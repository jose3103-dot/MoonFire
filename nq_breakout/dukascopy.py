#!/usr/bin/env python3
"""Free, keyless multi-year 1-minute Nasdaq-100 data from Dukascopy's public datafeed.

Instrument USATECHIDXUSD is Dukascopy's US Tech 100 CFD (tracks the Nasdaq-100 cash index).
It is NOT QQQ or NQ: it has no dividends or futures basis, volume is tick volume, and these are
BID candles. Use it to research the rules over many regimes, not to model exact QQQ/NQ fills.

  python dukascopy.py --start 2021-01-01 --end 2026-12-09 --out data/NDX_1m.csv
  python backtest.py --csv data/NDX_1m.csv --csv-symbol NDX --slippage 1.0

One file per UTC day is cached under cache/dukascopy/ (re-runs only fetch missing days).
Requests are paced and back off on HTTP 429.
"""
from __future__ import annotations

import argparse
import lzma
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from strategy import NY, RTH_CLOSE_MIN, RTH_OPEN_MIN

BASE = "https://datafeed.dukascopy.com/datafeed"
CACHE = Path(__file__).resolve().parent / "cache" / "dukascopy"
POINT = {"USATECHIDXUSD": 1000.0, "USA500IDXUSD": 1000.0}
STATS = {"requests": 0, "throttled": 0}


def day_url(instrument: str, day: pd.Timestamp, side: str = "BID") -> str:
    # months are 0-based in Dukascopy URLs
    return f"{BASE}/{instrument}/{day.year}/{day.month - 1:02d}/{day.day:02d}/{side}_candles_min_1.bi5"


def fetch_day(instrument: str, day: pd.Timestamp, delay: float = 2.0, max_tries: int = 10) -> bytes:
    """Return raw .bi5 bytes for one UTC day (b'' if the feed has no file). Cached on disk."""
    path = CACHE / instrument / f"{day:%Y-%m-%d}_BID.bi5"
    if path.exists():
        return path.read_bytes()
    url = day_url(instrument, day)
    wait = 10.0
    for _ in range(max_tries):
        time.sleep(delay)
        STATS["requests"] += 1
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                data = r.read()
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                data = b""
                break
            if e.code in (429, 500, 502, 503, 504):
                STATS["throttled"] += 1
                time.sleep(wait)
                wait = min(wait * 2, 120)
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            time.sleep(wait)
            wait = min(wait * 2, 120)
    else:
        raise RuntimeError(f"giving up on {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def decode_day(data: bytes, day: pd.Timestamp, point: float) -> pd.DataFrame:
    """bi5 candle records: >i4 seconds-from-midnight-UTC, open, close, low, high (int / point), >f4 volume."""
    if not data:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    raw = lzma.decompress(data)
    ints = np.frombuffer(raw, dtype=">i4").reshape(-1, 6)
    vol = np.frombuffer(raw, dtype=">f4").reshape(-1, 6)[:, 5]
    idx = pd.Timestamp(day.date(), tz="UTC") + pd.to_timedelta(ints[:, 0].astype(np.int64), unit="s")
    df = pd.DataFrame({"open": ints[:, 1] / point, "high": ints[:, 4] / point, "low": ints[:, 3] / point,
                       "close": ints[:, 2] / point, "volume": vol.astype(float)}, index=idx)
    return df


def nyse_sessions(start, end) -> tuple[pd.DatetimeIndex, pd.Series]:
    """NYSE trading days and early-close times (exchange_calendars, free, no key)."""
    import exchange_calendars as xcals
    cal = xcals.get_calendar("XNYS")
    sess = cal.sessions_in_range(pd.Timestamp(start), pd.Timestamp(end))
    closes = cal.schedule.loc[sess, "close"].dt.tz_convert(NY)
    return pd.DatetimeIndex(sess).tz_localize(None), closes


def build(instrument: str, start, end, delay: float) -> pd.DataFrame:
    sessions, closes = nyse_sessions(start, end)
    parts = []
    t0 = time.time()
    for k, day in enumerate(sessions):
        df = decode_day(fetch_day(instrument, day, delay), day, POINT.get(instrument, 1000.0))
        if len(df):
            df = df.tz_convert(NY)
            tod = df.index.hour * 60 + df.index.minute
            close_t = closes.iloc[k]
            close_min = close_t.hour * 60 + close_t.minute
            df = df[(tod >= RTH_OPEN_MIN) & (tod < min(RTH_CLOSE_MIN, close_min)) & (df["volume"] > 0)]
            parts.append(df)
        if (k + 1) % 10 == 0:
            rate = (k + 1) / (time.time() - t0)
            print(f"  {day:%Y-%m-%d}  {k + 1}/{len(sessions)} days  ({rate * 60:.1f}/min, "
                  f"{STATS['throttled']}/{STATS['requests']} requests throttled)", file=sys.stderr, flush=True)
    return pd.concat(parts).sort_index() if parts else pd.DataFrame()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instrument", default="USATECHIDXUSD")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default=str((pd.Timestamp.now(tz=NY) - pd.Timedelta(days=1)).date()))
    ap.add_argument("--out", default="data/NDX_1m.csv")
    ap.add_argument("--delay", type=float, default=2.0, help="seconds between requests")
    args = ap.parse_args(argv)
    df = build(args.instrument, args.start, args.end, args.delay)
    if df.empty:
        print("no data", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.rename_axis("datetime").to_csv(out, float_format="%.3f")
    print(f"wrote {out}: {len(df):,} 1m RTH bars, {df.index.normalize().nunique()} sessions "
          f"{df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
