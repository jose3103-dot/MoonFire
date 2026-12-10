"""Intraday Nasdaq-100 trend-breakout strategy: indicators, entry rules, trade simulation.

Zero-lookahead contract
-----------------------
* Every indicator value on bar ``i`` uses only bars ``<= i`` (completed bars).
* A signal on bar ``i`` is acted on at the OPEN of bar ``i + 1`` (plus slippage).
* Stop/trail levels used inside bar ``j`` are known before bar ``j`` opens.
* Daily context (VIX, 50-SMA) for session ``d`` uses only daily bars dated ``< d``.

Bars are timestamped by their START time (yfinance convention): the 09:30 bar covers
09:30:00-09:34:59 and is complete at 09:35.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

NY = "America/New_York"
BAR_MINUTES = 5
RTH_OPEN_MIN = 9 * 60 + 30
RTH_CLOSE_MIN = 16 * 60

DEFAULT_SLIPPAGE = {"QQQ": 0.02, "NQ=F": 0.25}


def default_slippage(ticker: str) -> float:
    t = ticker.upper()
    if t in DEFAULT_SLIPPAGE:
        return DEFAULT_SLIPPAGE[t]
    if t.startswith(("NQ", "MNQ")):
        return 0.25
    if t.startswith(("NDX", "NAS100", "USATECH")):
        return 1.0  # Nasdaq-100 index CFD points: ~1-2 pt spread, i.e. ~4 NQ ticks per side
    return 0.02


def hhmm(s: str) -> int:
    """'15:55' -> minutes after midnight."""
    h, m = s.strip().split(":")
    return int(h) * 60 + int(m)


def fmt_min(m: int) -> str:
    return f"{m // 60:02d}:{m % 60:02d}"


@dataclass(frozen=True)
class StrategyConfig:
    ema_len: int = 16
    channel_len: int = 8
    er_len: int = 20
    er_min: float = 0.40
    noise_sessions: int = 14
    atr_len: int = 14
    entry_start: str = "09:40"
    entry_cutoff: str = "15:00"
    exit_time: str = "15:55"
    exit_mode: str = "baseline"  # baseline | hold | scaleout
    stop_atr: float = 2.0
    trail_atr: float = 3.5
    partial_r: float = 1.5
    partial_frac: float = 1.0 / 3.0
    long_only: bool = False
    min_vix: Optional[float] = None
    trend_50dma: bool = False
    sma_len: int = 50
    skip_dates: frozenset = field(default_factory=frozenset)
    # research options (defaults = baseline rules)
    gap_mode: str = "none"  # none | neutralize | session
    band_gap_adjust: bool = False

    def __post_init__(self):
        if self.exit_mode not in ("baseline", "hold", "scaleout"):
            raise ValueError(f"unknown exit_mode {self.exit_mode!r}")
        if self.gap_mode not in ("none", "neutralize", "session"):
            raise ValueError(f"unknown gap_mode {self.gap_mode!r}")


# --------------------------------------------------------------------------- data prep

def prepare_bars(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize to tz-aware America/New_York RTH 5-minute bars with session/tod columns."""
    out = df.copy()
    out.columns = [str(c).lower().replace(" ", "_") for c in out.columns]
    missing = {"open", "high", "low", "close"} - set(out.columns)
    if missing:
        raise ValueError(f"bars missing columns: {sorted(missing)}")
    idx = pd.DatetimeIndex(out.index)
    if idx.tz is None:
        idx = idx.tz_localize(NY, ambiguous="NaT", nonexistent="NaT")
    else:
        idx = idx.tz_convert(NY)
    out.index = idx.rename("datetime")
    out = out[out.index.notna()]
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.dropna(subset=["open", "high", "low", "close"])
    tod = out.index.hour * 60 + out.index.minute
    keep = (tod >= RTH_OPEN_MIN) & (tod < RTH_CLOSE_MIN) & (out.index.dayofweek < 5)
    out = out[keep]
    out["tod"] = (out.index.hour * 60 + out.index.minute).astype(int)
    out["session"] = out.index.tz_localize(None).normalize()
    return out


def session_bounds(sessions: np.ndarray) -> list[tuple[int, int]]:
    """[(start, end_exclusive), ...] for consecutive equal session values."""
    n = len(sessions)
    if n == 0:
        return []
    change = np.flatnonzero(sessions[1:] != sessions[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [n]])
    return list(zip(starts.tolist(), ends.tolist()))


# --------------------------------------------------------------------------- indicators

def session_wilder_atr(high, low, close, sessions, length: int) -> np.ndarray:
    """Wilder ATR restarted every session (no overnight-gap true range).

    The first bar's TR is high-low. Until ``length`` bars exist in the session the ATR is
    the running mean of TRs so far (expanding seed); from then on Wilder smoothing:
    atr = (atr_prev * (length - 1) + tr) / length.
    """
    n = len(close)
    atr = np.full(n, np.nan)
    for s, e in session_bounds(sessions):
        prev_c = np.nan
        a = np.nan
        tr_sum = 0.0
        for k, i in enumerate(range(s, e)):
            hl = high[i] - low[i]
            tr = hl if np.isnan(prev_c) else max(hl, abs(high[i] - prev_c), abs(low[i] - prev_c))
            if k < length:
                tr_sum += tr
                a = tr_sum / (k + 1)
            else:
                a = (a * (length - 1) + tr) / length
            atr[i] = a
            prev_c = close[i]
    return atr


def noise_band_avg_move(bars: pd.DataFrame, n_sessions: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (open930, avg_move) per bar.

    avg_move for (session d, time-of-day t) = mean of |close - open930| / open930 at t over
    the prior ``n_sessions`` sessions that have a bar at t (session d itself excluded).
    """
    open930 = bars.groupby("session", sort=False)["open"].transform("first").to_numpy()
    move = np.abs(bars["close"].to_numpy() - open930) / open930
    tbl = pd.DataFrame({"session": bars["session"].to_numpy(), "tod": bars["tod"].to_numpy(), "move": move})
    piv = tbl.pivot_table(index="session", columns="tod", values="move", aggfunc="last").sort_index()
    avg = {}
    for col in piv.columns:
        s = piv[col].dropna()
        avg[col] = s.rolling(n_sessions, min_periods=n_sessions).mean().shift(1)
    avg_df = pd.DataFrame(avg).reindex(piv.index)
    long = avg_df.stack(future_stack=True)
    key = pd.MultiIndex.from_arrays([bars["session"].to_numpy(), bars["tod"].to_numpy()])
    return open930, long.reindex(key).to_numpy(dtype=float)


def session_gap_offsets(bars: pd.DataFrame) -> np.ndarray:
    """Cumulative overnight gap (session first open - previous session last close) per bar.

    Subtracting it from prices splices sessions together without their gaps (like a back-adjusted
    futures series). Causal: a session's offset is known at its first bar's open.
    """
    first_open = bars.groupby("session", sort=False)["open"].first()
    last_close = bars.groupby("session", sort=False)["close"].last()
    gap = (first_open - last_close.shift(1)).fillna(0.0)
    cum = gap.cumsum()
    return cum.reindex(bars["session"]).to_numpy(float)


def _er(c: pd.Series, n: int) -> pd.Series:
    change = (c - c.shift(n)).abs()
    vol = c.diff().abs().rolling(n, min_periods=n).sum()
    er = pd.Series(np.where(vol > 0, change / vol.where(vol > 0), 0.0), index=c.index)
    er[vol.isna()] = np.nan
    return er


def compute_indicators(bars: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    """bars: output of prepare_bars. Returns a copy with indicator columns added."""
    df = bars.copy()
    c = df["close"]
    if cfg.gap_mode == "neutralize":
        # indicators on a gap-free spliced series, then shifted into today's price frame
        g = pd.Series(session_gap_offsets(df), index=df.index)
        ca, ha, la = c - g, df["high"] - g, df["low"] - g
        ema_a = ca.ewm(span=cfg.ema_len, adjust=False).mean()
        df["ema"] = ema_a + g
        df["ema_prev"] = ema_a.shift(1) + g
        df["chan_hi"] = ha.rolling(cfg.channel_len, min_periods=cfg.channel_len).max().shift(1) + g
        df["chan_lo"] = la.rolling(cfg.channel_len, min_periods=cfg.channel_len).min().shift(1) + g
        df["er"] = _er(ca, cfg.er_len)
    else:
        df["ema"] = c.ewm(span=cfg.ema_len, adjust=False).mean()
        df["ema_prev"] = df["ema"].shift(1)
        if cfg.gap_mode == "session":
            grp = df.groupby("session", sort=False)
            df["chan_hi"] = grp["high"].transform(
                lambda x: x.rolling(cfg.channel_len, min_periods=cfg.channel_len).max().shift(1))
            df["chan_lo"] = grp["low"].transform(
                lambda x: x.rolling(cfg.channel_len, min_periods=cfg.channel_len).min().shift(1))
            df["er"] = grp["close"].transform(lambda x: _er(x, cfg.er_len))
        else:
            df["chan_hi"] = df["high"].rolling(cfg.channel_len, min_periods=cfg.channel_len).max().shift(1)
            df["chan_lo"] = df["low"].rolling(cfg.channel_len, min_periods=cfg.channel_len).min().shift(1)
            df["er"] = _er(c, cfg.er_len)
    open930, avg_move = noise_band_avg_move(df, cfg.noise_sessions)
    df["open930"] = open930
    df["avg_move"] = avg_move
    if cfg.band_gap_adjust:
        # Zarattini/Aziz/Barbon gap adjustment: band anchored at max/min(open, previous close)
        prev_close = df.groupby("session", sort=False)["close"].last().shift(1)
        pc = prev_close.reindex(df["session"]).to_numpy(float)
        pc = np.where(np.isnan(pc), open930, pc)
        df["upper"] = np.maximum(open930, pc) * (1.0 + avg_move)
        df["lower"] = np.minimum(open930, pc) * (1.0 - avg_move)
    else:
        df["upper"] = open930 * (1.0 + avg_move)
        df["lower"] = open930 * (1.0 - avg_move)
    df["atr"] = session_wilder_atr(
        df["high"].to_numpy(float), df["low"].to_numpy(float), c.to_numpy(float),
        df["session"].to_numpy(), cfg.atr_len,
    )
    return df


# --------------------------------------------------------------------------- daily context

def _prior_values(series: Optional[pd.Series], sessions: pd.DatetimeIndex) -> np.ndarray:
    """For each session date, the last value of ``series`` dated strictly before it."""
    if series is None or len(series) == 0:
        return np.full(len(sessions), np.nan)
    s = series.dropna()
    if len(s) == 0:
        return np.full(len(sessions), np.nan)
    s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize() if pd.DatetimeIndex(s.index).tz is not None \
        else pd.DatetimeIndex(s.index).normalize()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    pos = np.searchsorted(s.index.values, sessions.values, side="left") - 1
    vals = s.to_numpy(float)
    out = np.where(pos >= 0, vals[np.clip(pos, 0, None)], np.nan)
    return out


def daily_context(sessions, vix_close: Optional[pd.Series], daily_close: Optional[pd.Series],
                  cfg: StrategyConfig) -> pd.DataFrame:
    sessions = pd.DatetimeIndex(sorted(set(pd.DatetimeIndex(sessions))))
    ctx = pd.DataFrame(index=sessions)
    ctx["vix_prior"] = _prior_values(vix_close, sessions)
    if daily_close is not None and len(daily_close):
        dc = daily_close.dropna().sort_index()
        sma = dc.rolling(cfg.sma_len, min_periods=cfg.sma_len).mean()
        ctx["close_prior"] = _prior_values(dc, sessions)
        ctx["sma_prior"] = _prior_values(sma, sessions)
    else:
        ctx["close_prior"] = np.nan
        ctx["sma_prior"] = np.nan
    return ctx


# --------------------------------------------------------------------------- rules

RULE_COLS = ["r_window", "r_ema_long", "r_ema_short", "r_chan_long", "r_chan_short",
             "r_er", "r_band_long", "r_band_short"]
COMPARE_COLS = ["ema", "chan_hi", "chan_lo", "er", "upper", "lower", "atr",
                "long_raw", "short_raw", "long_entry", "short_entry"]


def apply_rules(ind: pd.DataFrame, cfg: StrategyConfig, vix_close=None, daily_close=None) -> pd.DataFrame:
    df = ind.copy()
    c = df["close"]
    tod = df["tod"]
    df["r_window"] = (tod >= hhmm(cfg.entry_start)) & (tod <= hhmm(cfg.entry_cutoff))
    df["r_ema_long"] = (df["ema"] > df["ema_prev"]) & (c > df["ema"])
    df["r_ema_short"] = (df["ema"] < df["ema_prev"]) & (c < df["ema"])
    df["r_chan_long"] = c > df["chan_hi"]
    df["r_chan_short"] = c < df["chan_lo"]
    df["r_er"] = df["er"] > cfg.er_min
    df["r_band_long"] = c > df["upper"]
    df["r_band_short"] = c < df["lower"]
    df["long_raw"] = df["r_window"] & df["r_ema_long"] & df["r_chan_long"] & df["r_er"] & df["r_band_long"]
    df["short_raw"] = df["r_window"] & df["r_ema_short"] & df["r_chan_short"] & df["r_er"] & df["r_band_short"]

    ctx = daily_context(df["session"].unique(), vix_close, daily_close, cfg)
    sess = pd.DatetimeIndex(df["session"])
    df["vix_prior"] = ctx["vix_prior"].reindex(sess).to_numpy()
    df["close_prior"] = ctx["close_prior"].reindex(sess).to_numpy()
    df["sma_prior"] = ctx["sma_prior"].reindex(sess).to_numpy()

    ok_long = pd.Series(True, index=df.index)
    ok_short = pd.Series(not cfg.long_only, index=df.index)
    if cfg.min_vix is not None:
        vix_ok = df["vix_prior"] >= cfg.min_vix  # NaN -> False
        ok_long &= vix_ok
        ok_short &= vix_ok
    if cfg.trend_50dma:
        ok_long &= df["close_prior"] > df["sma_prior"]
        ok_short &= df["close_prior"] < df["sma_prior"]
    if cfg.skip_dates:
        skip = pd.DatetimeIndex(sorted(pd.Timestamp(d) for d in cfg.skip_dates)).normalize()
        not_skip = ~sess.isin(skip)
        ok_long &= not_skip
        ok_short &= not_skip
    df["filter_long"] = ok_long.to_numpy()
    df["filter_short"] = ok_short.to_numpy()
    df["long_entry"] = df["long_raw"] & df["filter_long"]
    df["short_entry"] = df["short_raw"] & df["filter_short"]
    return df


def generate_signals(bars: pd.DataFrame, cfg: StrategyConfig, vix_close=None, daily_close=None,
                     prepared: bool = False) -> pd.DataFrame:
    b = bars if prepared else prepare_bars(bars)
    return apply_rules(compute_indicators(b, cfg), cfg, vix_close, daily_close)


# --------------------------------------------------------------------------- lookahead verification

def verify_no_lookahead(bars: pd.DataFrame, cfg: StrategyConfig, vix_close=None, daily_close=None,
                        cut_points=None, n_checks: int = 40, seed: int = 0):
    """Recompute signals on truncated prefixes and compare the last row with the full run.

    Returns (ok: bool, mismatches: list[str]).
    """
    b = prepare_bars(bars)
    full = generate_signals(b, cfg, vix_close, daily_close, prepared=True)
    n = len(b)
    if cut_points is None:
        rng = np.random.default_rng(seed)
        cut_points = sorted(set(rng.integers(0, n, size=min(n_checks, n)).tolist()) | {n - 1})
    mismatches = []
    for k in cut_points:
        part = generate_signals(b.iloc[: k + 1], cfg, vix_close, daily_close, prepared=True)
        a = part.iloc[-1]
        f = full.iloc[k]
        for col in COMPARE_COLS:
            x, y = a[col], f[col]
            if isinstance(x, (bool, np.bool_)) or isinstance(y, (bool, np.bool_)):
                same = bool(x) == bool(y)
            else:
                same = (pd.isna(x) and pd.isna(y)) or (not pd.isna(x) and not pd.isna(y) and x == y)
            if not same:
                mismatches.append(f"{b.index[k]} {col}: truncated={x} full={y}")
    return len(mismatches) == 0, mismatches


# --------------------------------------------------------------------------- trade simulation

@dataclass
class TradeResult:
    side: str
    entry_idx: int
    exit_idx: int
    entry_price: float
    stop_init: float
    target: float
    risk: float
    exit_price: float  # price of the final (remaining) exit fill
    avg_exit_price: float  # size-weighted average of all exit fills
    exit_reason: str
    r: float
    partial_idx: Optional[int] = None
    partial_price: Optional[float] = None
    stop_now: float = float("nan")  # active stop after the last processed bar


def simulate_trade(o, h, l, c, atr, tod, entry_idx: int, end_idx: int, side: str, atr_signal: float,
                   cfg: StrategyConfig, slippage: float, session_complete: bool = True) -> Optional[TradeResult]:
    """Manage one position from the open of ``entry_idx`` through session end (``end_idx`` exclusive).

    Intrabar ordering is conservative: within a bar the stop is checked before any target,
    and after a partial fill the breakeven stop is checked against the same bar's range.
    Hard exit at the OPEN of the first bar at/after cfg.exit_time; if the session has no such
    bar (half-day / missing data) the position is closed at the CLOSE of the session's last bar.

    ``session_complete=False`` (live use): the bars end at the latest completed bar of a session
    that is still trading, so no last-bar exit is forced. A position still open after the last bar
    is returned with exit_reason="open", exit_price = last close (mark) and r = unrealized R.
    """
    d = 1.0 if side == "long" else -1.0
    exit_min = hhmm(cfg.exit_time)
    if entry_idx >= end_idx or tod[entry_idx] >= exit_min:
        return None
    risk = cfg.stop_atr * float(atr_signal)
    if not np.isfinite(risk) or risk <= 0:
        return None
    entry = o[entry_idx] + d * slippage
    stop_init = entry - d * risk
    stop = stop_init
    target = entry + d * cfg.partial_r * risk
    peak = entry
    remaining = 1.0
    pnl = 0.0  # sum(frac * (fill - entry) * d)
    wsum = 0.0  # sum(frac * fill)
    partial_idx = partial_price = None
    stop_kind = "stop"

    def close_all(px, j, reason):
        pnl_total = pnl + remaining * (px - entry) * d
        avg = wsum + remaining * px
        return TradeResult(side, entry_idx, j, entry, stop_init, target, risk, px, avg, reason,
                           pnl_total / risk, partial_idx, partial_price, stop)

    for j in range(entry_idx, end_idx):
        if tod[j] >= exit_min:
            return close_all(o[j] - d * slippage, j, "time_exit")
        # 1) stop first
        hit = l[j] <= stop if d > 0 else h[j] >= stop
        if hit:
            raw = min(o[j], stop) if d > 0 else max(o[j], stop)
            return close_all(raw - d * slippage, j, stop_kind)
        # 2) scale-out partial
        if cfg.exit_mode == "scaleout" and partial_idx is None:
            tgt_hit = h[j] >= target if d > 0 else l[j] <= target
            if tgt_hit:
                raw = max(o[j], target) if d > 0 else min(o[j], target)
                px = raw - d * slippage
                frac = cfg.partial_frac
                pnl += frac * (px - entry) * d
                wsum += frac * px
                remaining -= frac
                partial_idx, partial_price = j, px
                stop = entry
                stop_kind = "breakeven_stop"
                be_hit = l[j] <= stop if d > 0 else h[j] >= stop
                if be_hit:
                    return close_all(stop - d * slippage, j, stop_kind)
        # 3) trailing stop update (applies from next bar on)
        if cfg.exit_mode == "baseline":
            peak = max(peak, h[j]) if d > 0 else min(peak, l[j])
            if np.isfinite(atr[j]):
                trail = peak - d * cfg.trail_atr * atr[j]
                if (d > 0 and trail > stop) or (d < 0 and trail < stop):
                    stop = trail
                    stop_kind = "trail_stop"
        # 4) half-day / last-bar forced exit
        if j == end_idx - 1 and session_complete:
            return close_all(c[j] - d * slippage, j, "session_end")
    return close_all(c[end_idx - 1], end_idx - 1, "open")  # live: still in the trade


# --------------------------------------------------------------------------- backtest

def run_backtest(sig: pd.DataFrame, cfg: StrategyConfig, ticker: str, slippage: float,
                 last_session_complete: bool = True) -> pd.DataFrame:
    """sig: output of generate_signals/apply_rules. Max one open position per ticker.

    ``last_session_complete=False`` is for live replay: the final session is still trading, so a
    trade alive at its last bar is reported with exit_reason="open" instead of being closed.
    """
    o = sig["open"].to_numpy(float)
    h = sig["high"].to_numpy(float)
    l = sig["low"].to_numpy(float)
    c = sig["close"].to_numpy(float)
    atr = sig["atr"].to_numpy(float)
    tod = sig["tod"].to_numpy(int)
    le = sig["long_entry"].to_numpy(bool)
    se = sig["short_entry"].to_numpy(bool)
    idx = sig.index
    exit_min = hhmm(cfg.exit_time)
    rows = []
    bounds = session_bounds(sig["session"].to_numpy())
    for k, (s, e) in enumerate(bounds):
        complete = last_session_complete or k < len(bounds) - 1
        i = s
        while i < e - 1:
            if le[i] or se[i]:
                if tod[i + 1] >= exit_min:
                    break
                side = "long" if le[i] else "short"
                tr = simulate_trade(o, h, l, c, atr, tod, i + 1, e, side, atr[i], cfg, slippage, complete)
                if tr is not None:
                    rows.append({
                        "ticker": ticker, "side": side,
                        "signal_time": idx[i], "entry_time": idx[tr.entry_idx], "exit_time": idx[tr.exit_idx],
                        "entry_price": tr.entry_price, "stop": tr.stop_init, "target": tr.target,
                        "risk": tr.risk, "partial_time": idx[tr.partial_idx] if tr.partial_idx is not None else pd.NaT,
                        "partial_price": tr.partial_price, "exit_price": tr.exit_price,
                        "avg_exit_price": tr.avg_exit_price, "exit_reason": tr.exit_reason, "r": tr.r,
                        "stop_now": tr.stop_now,
                    })
                    i = max(tr.exit_idx, i + 1)  # can re-arm on the close of the exit bar
                    continue
            i += 1
    cols = ["ticker", "side", "signal_time", "entry_time", "exit_time", "entry_price", "stop", "target", "risk",
            "partial_time", "partial_price", "exit_price", "avg_exit_price", "exit_reason", "r", "stop_now"]
    return pd.DataFrame(rows, columns=cols)


def compute_metrics(trades: pd.DataFrame) -> dict:
    r = trades["r"].to_numpy(float) if len(trades) else np.array([])
    if len(trades):
        r = trades.sort_values("exit_time")["r"].to_numpy(float)
    n = len(r)
    wins = r[r > 0]
    losses = r[r <= 0]
    gross_win = wins.sum()
    gross_loss = -losses.sum()
    eq = np.concatenate([[0.0], np.cumsum(r)])
    dd = float((np.maximum.accumulate(eq) - eq).max()) if n else 0.0
    streak = best = 0
    for x in r:
        streak = streak + 1 if x <= 0 else 0
        best = max(best, streak)
    pf = gross_win / gross_loss if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)
    lo, hi, p0 = bootstrap_mean_ci(r)
    return {
        "trades": int(n),
        "win_pct": round(100.0 * len(wins) / n, 1) if n else 0.0,
        "net_r": round(float(r.sum()), 2),
        "profit_factor": round(pf, 2) if np.isfinite(pf) else "inf",
        "max_dd_r": round(dd, 2),
        "max_losing_streak": int(best),
        "avg_win_r": round(float(wins.mean()), 2) if len(wins) else 0.0,
        "avg_loss_r": round(float(losses.mean()), 2) if len(losses) else 0.0,
        "mean_r": round(float(r.mean()), 3) if n else 0.0,
        "ci95_lo": lo, "ci95_hi": hi, "p_mean_le_0": p0,
    }


def bootstrap_mean_ci(r, n_boot: int = 5000, seed: int = 0):
    """95% bootstrap interval of mean R per trade and P(mean <= 0). Fixed seed => reproducible."""
    r = np.asarray(r, float)
    if len(r) < 2:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for k in range(0, n_boot, 500):  # chunked to bound memory on multi-year trade lists
        m = min(500, n_boot - k)
        means[k:k + m] = r[rng.integers(0, len(r), size=(m, len(r)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(lo), 3), round(float(hi), 3), round(float((means <= 0).mean()), 3)
