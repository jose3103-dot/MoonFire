"""Free data layer: cached yfinance downloads + multi-year CSV loader (1m -> 5m resampling)."""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from strategy import NY, RTH_CLOSE_MIN, RTH_OPEN_MIN, prepare_bars

CACHE_DIR = Path(__file__).resolve().parent / "cache"


class DataError(RuntimeError):
    pass


def _log(msg: str) -> None:
    print(msg, file=sys.stderr)


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=lambda c: str(c).lower().replace(" ", "_"))
    keep = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
    return df[keep].dropna(subset=["open", "high", "low", "close"])


def cache_path(ticker: str, interval: str, key: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9]+", "_", ticker).strip("_")
    key = re.sub(r"[^A-Za-z0-9]+", "_", key).strip("_")
    return CACHE_DIR / f"{safe}_{interval}_{key}.pkl"


def yf_download(ticker: str, interval: str, period: Optional[str] = None, start=None, end=None,
                ttl_seconds: float = 3600, refresh: bool = False, retries: int = 3) -> pd.DataFrame:
    """Download OHLCV via yfinance with a local pickle cache under cache/.

    Fresh cache (younger than ttl_seconds) is returned without a network call. If Yahoo fails,
    a stale cache is used (with a warning) rather than crashing.
    """
    key = period if period else f"{pd.Timestamp(start).date()}_{pd.Timestamp(end).date() if end else 'now'}"
    path = cache_path(ticker, interval, key)
    if not refresh and path.exists() and (time.time() - path.stat().st_mtime) < ttl_seconds:
        return pd.read_pickle(path)
    err = None
    df = None
    for attempt in range(retries):
        try:
            import yfinance as yf
            df = yf.download(ticker, period=period, start=start, end=end, interval=interval,
                             auto_adjust=False, prepost=False, progress=False, threads=False,
                             multi_level_index=False)
            if df is not None and not df.empty:
                break
            err = DataError("empty response")
        except Exception as e:  # network / rate limit
            err = e
        time.sleep(1.5 * (attempt + 1))
    if df is None or df.empty:
        if path.exists():
            _log(f"[data] {ticker} {interval}: download failed ({err}); using stale cache {path.name}")
            return pd.read_pickle(path)
        raise DataError(f"{ticker} {interval}: download failed ({err})")
    df = _normalize(df)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_pickle(path)
    return df


def daily_close_series(df: pd.DataFrame) -> pd.Series:
    """Daily OHLC frame -> close series indexed by naive normalized dates."""
    s = df["close"].copy()
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is not None:
        idx = idx.tz_convert(NY).tz_localize(None)
    s.index = idx.normalize()
    return s[~s.index.duplicated(keep="last")].sort_index()


def session_closes(bars: pd.DataFrame) -> pd.Series:
    """Prepared RTH bars -> last RTH close per session (used for the 50-SMA in CSV mode)."""
    return bars.groupby("session")["close"].last()


def clean_bad_ticks(bars: pd.DataFrame, k: float = 15.0, min_pct: float = 0.005,
                    label: str = "") -> pd.DataFrame:
    """Repair isolated bad prints (Yahoo occasionally serves e.g. a +4% 5m open on NQ=F).

    Causal: each bar is judged only against the previous bar's close and the median bar range of
    the previous 20 bars. Threshold = max(k * median range, min_pct * price). The first bar of each
    session is never touched (real overnight gaps). A bad open is replaced by the previous close;
    a bad high/low wick is clipped to the bar's body.
    """
    b = prepare_bars(bars)
    if len(b) < 3:
        return b
    o, h, l, c = (b[x].to_numpy(float).copy() for x in ("open", "high", "low", "close"))
    med = (b["high"] - b["low"]).rolling(20, min_periods=5).median().shift(1).to_numpy()
    first = np.r_[True, b["session"].to_numpy()[1:] != b["session"].to_numpy()[:-1]]
    fixes = 0
    for i in range(1, len(b)):
        if first[i] or not np.isfinite(med[i]):
            continue
        thr = max(k * med[i], min_pct * c[i - 1])
        if abs(o[i] - c[i - 1]) > thr and abs(o[i] - c[i]) > thr:
            o[i] = c[i - 1]
            fixes += 1
        body_hi, body_lo = max(o[i], c[i]), min(o[i], c[i])
        if h[i] - body_hi > thr:
            h[i] = body_hi
            fixes += 1
        if body_lo - l[i] > thr:
            l[i] = body_lo
            fixes += 1
        h[i], l[i] = max(h[i], body_hi), min(l[i], body_lo)
    if fixes:
        _log(f"[data] {label or 'bars'}: repaired {fixes} bad tick value(s)")
        b = b.copy()
        b["open"], b["high"], b["low"] = o, h, l
    return b


def get_intraday(ticker: str, period: str = "60d", start=None, end=None, ttl_seconds: float = 3600,
                 refresh: bool = False, clean: bool = True) -> pd.DataFrame:
    raw = yf_download(ticker, "5m", period=None if start else period, start=start, end=end,
                      ttl_seconds=ttl_seconds, refresh=refresh)
    return clean_bad_ticks(raw, label=ticker) if clean else prepare_bars(raw)


def get_daily_close(ticker: str, period: str = "2y", ttl_seconds: float = 6 * 3600,
                    refresh: bool = False) -> pd.Series:
    return daily_close_series(yf_download(ticker, "1d", period=period, ttl_seconds=ttl_seconds, refresh=refresh))


def get_vix(period: str = "max", ttl_seconds: float = 6 * 3600, refresh: bool = False) -> Optional[pd.Series]:
    try:
        return get_daily_close("^VIX", period=period, ttl_seconds=ttl_seconds, refresh=refresh)
    except DataError as e:
        _log(f"[data] VIX unavailable: {e}")
        return None


# --------------------------------------------------------------------------- CSV

_DT_CANDIDATES = ("datetime", "timestamp", "date_time", "time_stamp", "dt", "date", "time")


def _parse_times(raw: pd.Series, tz: str) -> pd.DatetimeIndex:
    if pd.api.types.is_numeric_dtype(raw):
        unit = "ms" if raw.abs().max() > 1e11 else "s"
        return pd.DatetimeIndex(pd.to_datetime(raw, unit=unit, utc=True)).tz_convert(NY)
    s = raw.astype(str).str.strip()
    has_offset = s.str.contains(r"(?:[+-]\d{2}:?\d{2}|Z)$", regex=True).any()
    if has_offset:
        return pd.DatetimeIndex(pd.to_datetime(s, utc=True, format="mixed")).tz_convert(NY)
    idx = pd.DatetimeIndex(pd.to_datetime(s, format="mixed"))
    return idx.tz_localize(tz, ambiguous="NaT", nonexistent="NaT").tz_convert(NY)


def load_csv(path: str, tz: str = NY) -> pd.DataFrame:
    """Load a 1m or 5m OHLC CSV (any tz; naive timestamps are interpreted in ``tz``).

    Accepts a single datetime column (datetime/timestamp/date/...) or separate date + time
    columns. 1-minute (or any sub-5-minute) data is resampled to 5-minute RTH bars.
    Returns prepared RTH 5-minute bars.
    """
    df = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in df.columns}
    if "date" in cols and "time" in cols:
        raw = df[cols["date"]].astype(str) + " " + df[cols["time"]].astype(str)
    else:
        name = next((cols[c] for c in _DT_CANDIDATES if c in cols), df.columns[0])
        raw = df[name]
    idx = _parse_times(raw, tz)
    rename = {}
    for want, alts in {"open": ("open", "o"), "high": ("high", "h"), "low": ("low", "l"),
                       "close": ("close", "c", "last"), "volume": ("volume", "vol", "v")}.items():
        for a in alts:
            if a in cols:
                rename[cols[a]] = want
                break
    out = df.rename(columns=rename)
    keep = [c for c in ("open", "high", "low", "close", "volume") if c in out.columns]
    out = out[keep].apply(pd.to_numeric, errors="coerce")
    out.index = idx
    out = out[out.index.notna()]
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return clean_bad_ticks(resample_to_5m(out), label=str(path))


def resample_to_5m(df: pd.DataFrame) -> pd.DataFrame:
    """Resample tz-aware sub-5-minute bars to 5-minute RTH bars (label = bin start)."""
    idx = pd.DatetimeIndex(df.index).tz_convert(NY)
    df = df.copy()
    df.index = idx
    tod = idx.hour * 60 + idx.minute
    df = df[(tod >= RTH_OPEN_MIN) & (tod < RTH_CLOSE_MIN)]
    if len(df) < 2:
        return prepare_bars(df)
    day = df.index.tz_localize(None).normalize()
    diffs = pd.Series(df.index.asi8).diff()[pd.Series(day).duplicated().to_numpy()]
    step_min = float(np.median(diffs.dropna())) / 60e9 if len(diffs.dropna()) else 5.0
    if step_min > 5.0 + 1e-9:
        raise DataError(f"CSV bar size ~{step_min:.1f} min; need 1-5 minute bars")
    if step_min >= 5.0 - 1e-9:
        return prepare_bars(df)
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "volume" in df.columns:
        agg["volume"] = "sum"
    parts = []
    # resample per session so DST transitions and overnight gaps never create phantom bins
    for _, g in df.groupby(day):
        r = g.resample("5min", label="left", closed="left").agg(agg).dropna(subset=["open", "close"])
        parts.append(r)
    return prepare_bars(pd.concat(parts))
