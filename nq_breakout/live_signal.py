#!/usr/bin/env python3
"""Live 5-minute signal scanner + paper-trade logger/grader for the Nasdaq-100 breakout.

Examples
  python live_signal.py                                   # QQQ + NQ=F, latest completed bar
  python live_signal.py --long-only --trend-50dma --min-vix 14 --cutoff 13:30
  python live_signal.py --asof "2026-11-20 10:45"          # historical replay (ET)
  python live_signal.py --paper-log                        # append new signals to paper_trades.csv
  python live_signal.py --grade                            # after the close: grade OPEN paper trades
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from data import DataError, get_daily_close, get_intraday, get_vix
from strategy import (NY, StrategyConfig, default_slippage, generate_signals, hhmm, prepare_bars,
                      run_backtest, simulate_trade, verify_no_lookahead)

PAPER_COLS = ["signal_id", "logged_at", "ticker", "side", "signal_bar", "entry_time", "entry_price",
              "entry_is_estimate", "stop", "target", "risk", "atr", "signal_close", "vix_prior",
              "status", "fill_price", "partial_time", "partial_price", "exit_time", "exit_price",
              "avg_exit_price", "exit_reason", "r_multiple", "graded_at"]

LOOKBACK_SESSIONS = 25
SILENT_MINUTES = 30  # no new bar for this long during RTH => treat the session as closed (early close / outage)


def fnum(x, nd=2) -> str:
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) or pd.isna(x) else f"{x:,.{nd}f}"


def mark(ok) -> str:
    return "PASS" if bool(ok) else "fail"


# --------------------------------------------------------------------------- paper log

def append_paper_log(path: Path, row: dict) -> bool:
    """Append ``row`` unless its signal_id already exists. Returns True if written."""
    path = Path(path)
    exists = path.exists() and path.stat().st_size > 0
    if exists:
        with path.open(newline="") as f:
            if any(r.get("signal_id") == row["signal_id"] for r in csv.DictReader(f)):
                return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PAPER_COLS, extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in PAPER_COLS})
    return True


def grade_row(row: dict, bars: pd.DataFrame, cfg: StrategyConfig, slippage: float) -> Optional[dict]:
    """Grade one paper trade on its session's 5m bars using the scale-out rules.

    Returns the updated fields, or None if the entry bar is not in ``bars``.
    """
    entry_time = pd.Timestamp(row["entry_time"])
    entry_time = entry_time.tz_localize(NY) if entry_time.tzinfo is None else entry_time.tz_convert(NY)
    if entry_time not in bars.index:
        return None
    sess = bars.loc[entry_time, "session"]
    day = bars[bars["session"] == sess]
    e = day.index.get_loc(entry_time)
    tr = simulate_trade(day["open"].to_numpy(float), day["high"].to_numpy(float), day["low"].to_numpy(float),
                        day["close"].to_numpy(float), np.full(len(day), np.nan), day["tod"].to_numpy(int),
                        e, len(day), row["side"], float(row["atr"]), replace(cfg, exit_mode="scaleout"), slippage)
    if tr is None:
        return None
    return {
        "status": "GRADED", "fill_price": round(tr.entry_price, 4),
        "stop": round(tr.stop_init, 4), "target": round(tr.target, 4),
        "partial_time": day.index[tr.partial_idx].isoformat() if tr.partial_idx is not None else "",
        "partial_price": round(tr.partial_price, 4) if tr.partial_price is not None else "",
        "exit_time": day.index[tr.exit_idx].isoformat(), "exit_price": round(tr.exit_price, 4),
        "avg_exit_price": round(tr.avg_exit_price, 4), "exit_reason": tr.exit_reason,
        "r_multiple": round(tr.r, 3),
    }


def grade_paper_log(path: Path, cfg: StrategyConfig, now: pd.Timestamp, refresh: bool = False,
                    bars_by_ticker: Optional[dict] = None) -> int:
    path = Path(path)
    if not path.exists():
        print(f"No paper log at {path}")
        return 0
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in PAPER_COLS:
        if c not in df.columns:
            df[c] = ""
    graded = 0
    cache = dict(bars_by_ticker or {})
    for i, row in df.iterrows():
        if row["status"] != "OPEN":
            continue
        et = pd.Timestamp(row["entry_time"])
        et = et.tz_localize(NY) if et.tzinfo is None else et.tz_convert(NY)
        session_done = et.normalize() < now.normalize() or (now.hour * 60 + now.minute) >= 16 * 60
        if not session_done:
            print(f"  {row['signal_id']}: session still open, skipped")
            continue
        t = row["ticker"]
        if t not in cache:
            cache[t] = get_intraday(t, period="60d", ttl_seconds=600, refresh=refresh)
        res = grade_row(row.to_dict(), cache[t], cfg, default_slippage(t))
        if res is None:
            df.at[i, "status"] = "NO_DATA"
            print(f"  {row['signal_id']}: entry bar not in data -> NO_DATA")
            continue
        res["graded_at"] = now.isoformat()
        for k, v in res.items():
            df.at[i, k] = str(v)
        graded += 1
        print(f"  {row['signal_id']}: {res['exit_reason']} exit {res['avg_exit_price']} -> {res['r_multiple']:+.3f}R")
    df[PAPER_COLS + [c for c in df.columns if c not in PAPER_COLS]].to_csv(path, index=False)
    print(f"Graded {graded} trade(s); wrote {path}")
    return graded


# --------------------------------------------------------------------------- scan

def evaluate(ticker: str, raw_bars: pd.DataFrame, now: pd.Timestamp, cfg: StrategyConfig, vix, daily,
             slippage: float, verify: bool = True) -> dict:
    bars = prepare_bars(raw_bars)
    bars = bars[bars.index <= now]  # nothing that starts after "now"
    end_time = bars.index + pd.Timedelta(minutes=5)
    completed = bars[end_time <= now]
    in_progress = bars[end_time > now]
    sessions = completed["session"].unique()
    completed = completed[completed["session"].isin(sessions[-LOOKBACK_SESSIONS:])]
    if completed.empty:
        raise DataError(f"{ticker}: no completed bars before {now}")
    sig = generate_signals(completed, cfg, vix, daily, prepared=True)
    last = sig.iloc[-1]
    t = sig.index[-1]
    out = {"ticker": ticker, "bar": t, "row": last, "sig": sig, "n_sessions": len(sessions[-LOOKBACK_SESSIONS:])}

    # Replay the latest session with the backtest engine: the strategy's position state is whatever
    # the backtest would hold right now. Every completed bar is checked, so a bar that a lagging feed
    # published late (and a 5-minute scan schedule never saw as "latest") is still traded.
    sess = last["session"]
    silent_min = (now - (t + pd.Timedelta(minutes=5))).total_seconds() / 60
    by_clock = sess < now.tz_localize(None).normalize() or (now.hour * 60 + now.minute) >= 16 * 60
    session_complete = by_clock or silent_min >= SILENT_MINUTES
    out["session_complete"] = session_complete
    out["closed_by_silence"] = session_complete and not by_clock
    today = sig[sig["session"] == sess]
    trades = run_backtest(today, cfg, ticker, slippage, last_session_complete=session_complete)
    out["trades_today"] = trades
    open_tr = trades[trades["exit_reason"] == "open"]
    out["open_trade"] = open_tr.iloc[-1] if len(open_tr) else None

    sig_side = "long" if last["long_entry"] else "short" if last["short_entry"] else None
    next_tod = t.hour * 60 + t.minute + 5
    side = sig_side if (sig_side and out["open_trade"] is None and not session_complete
                        and next_tod < hhmm(cfg.exit_time)) else None
    out["side"] = side
    out["suppressed_side"] = sig_side if sig_side and not side else None
    out["raw_side"] = "long" if last["long_raw"] else "short" if last["short_raw"] else None
    # next-bar open: known once that bar has started (live partial bar, or replay)
    nxt = t + pd.Timedelta(minutes=5)
    next_open = None
    if nxt in in_progress.index and in_progress.loc[nxt, "session"] == last["session"]:
        next_open = float(in_progress.loc[nxt, "open"])
    out["next_open"] = next_open
    if side:
        d = 1 if side == "long" else -1
        base = next_open if next_open is not None else float(last["close"])
        entry = base + d * slippage
        risk = cfg.stop_atr * float(last["atr"])
        out.update(entry=entry, entry_is_estimate=next_open is None, risk=risk, stop=entry - d * risk,
                   target=entry + d * cfg.partial_r * risk, entry_time=nxt)
    if verify:
        n = len(completed)
        cuts = list(range(max(0, n - 12), n))
        ok, mism = verify_no_lookahead(completed, cfg, vix, daily, cut_points=cuts)
        out["lookahead_ok"], out["lookahead_msgs"] = ok, mism
    return out


def print_report(r: dict, cfg: StrategyConfig, now: pd.Timestamp, live: bool) -> None:
    x = r["row"]
    t = r["bar"]
    c = x["close"]
    side = r["side"]
    ot = r.get("open_trade")
    if side:
        title = f"{side.upper()} SIGNAL"
    elif ot is not None:
        title = f"IN {ot['side'].upper()}"
    else:
        title = "NO SIGNAL"
    stale = t.normalize() != now.normalize()
    print("=" * 78)
    print(f"{r['ticker']:<6} {title:<13} bar {t:%Y-%m-%d %H:%M} ET (closed {t + pd.Timedelta(minutes=5):%H:%M})"
          f"   {'LIVE' if live else 'REPLAY'} as of {now:%Y-%m-%d %H:%M %Z}")
    if stale:
        print("  note: latest completed bar is from a prior session (market closed / pre-open)")
    elif live:
        expected = now.floor("5min") - pd.Timedelta(minutes=5)
        if t < expected and (expected.hour * 60 + expected.minute) < 16 * 60:
            print(f"  note: Yahoo feed lag - bar {expected:%H:%M} not published yet; evaluating {t:%H:%M}")
    print(f"  close {fnum(c)}   open930 {fnum(x['open930'])}   ATR(14) {fnum(x['atr'], 3)}   "
          f"sessions loaded {r['n_sessions']}")
    print("-" * 78)
    print(f"  {'Rule':<34}{'LONG':<6}{'SHORT':<7}Actual")
    rising = "rising" if x["ema"] > x["ema_prev"] else "falling" if x["ema"] < x["ema_prev"] else "flat"
    rows = [
        (f"1 Entry window {cfg.entry_start}-{cfg.entry_cutoff}", x["r_window"], x["r_window"], f"bar {t:%H:%M}"),
        ("2 EMA(16) trend & close vs EMA", x["r_ema_long"], x["r_ema_short"],
         f"EMA {fnum(x['ema'])} ({rising}, prev {fnum(x['ema_prev'])})"),
        ("3 8-bar channel breakout", x["r_chan_long"], x["r_chan_short"],
         f"hi {fnum(x['chan_hi'])} / lo {fnum(x['chan_lo'])}"),
        (f"4 ER(20) > {cfg.er_min:.2f}", x["r_er"], x["r_er"], f"ER {fnum(x['er'], 3)}"),
        ("5 Noise band (14-session)", x["r_band_long"], x["r_band_short"],
         f"up {fnum(x['upper'])} / lo {fnum(x['lower'])} (avg move {fnum(100 * x['avg_move'], 3)}%)"),
    ]
    for name, a, b, val in rows:
        print(f"  {name:<34}{mark(a):<6}{mark(b):<7}{val}")
    print("-" * 78)
    vix = x["vix_prior"]
    vix_note = f"prior-day VIX {fnum(vix)}"
    if cfg.min_vix is not None:
        vix_note += f"  (min {cfg.min_vix:g}: {mark(pd.notna(vix) and vix >= cfg.min_vix)})"
    trend = "n/a"
    if pd.notna(x["sma_prior"]):
        trend = "ABOVE" if x["close_prior"] > x["sma_prior"] else "BELOW"
    sma_note = f"prior close {fnum(x['close_prior'])} vs 50-DMA {fnum(x['sma_prior'])} -> {trend}"
    if cfg.trend_50dma:
        sma_note += " (filter ON)"
    print(f"  Context: {vix_note}")
    print(f"           {sma_note}")
    flags = []
    if cfg.long_only:
        flags.append("long-only")
    if x["session"] in {pd.Timestamp(d) for d in cfg.skip_dates}:
        flags.append("SKIP DATE (no entries today)")
    if flags:
        print(f"  Filters: {', '.join(flags)}")
    if r["raw_side"] and not r["row"]["long_entry"] and not r["row"]["short_entry"]:
        print(f"  Raw {r['raw_side'].upper()} setup present but blocked by filters")
    print_state(r, cfg)
    if side:
        est = " (est. from signal close; next bar not open yet)" if r["entry_is_estimate"] else " (next-bar open + slippage)"
        print("-" * 78)
        print(f"  ENTRY  {side.upper()} @ {fnum(r['entry'], 4)} at {r['entry_time']:%H:%M} ET{est}")
        print(f"  STOP   {fnum(r['stop'], 4)}   (2.0 x ATR = {fnum(r['risk'], 4)} = 1R)")
        print(f"  TARGET {fnum(r['target'], 4)}   (+{cfg.partial_r}R: sell 1/3, move stop to breakeven)")
        print(f"  EXIT   {cfg.exit_time} ET hard exit (last bar close on early-close days)")
    if "lookahead_ok" in r:
        print(f"  Zero-lookahead check (last 12 bars, truncated vs full): "
              f"{'PASS' if r['lookahead_ok'] else 'FAIL'}")
        for m in r["lookahead_msgs"][:5]:
            print(f"    {m}")


def print_state(r: dict, cfg: StrategyConfig) -> None:
    """Position state from replaying the latest session (max 1 position, same rules as backtest)."""
    print("-" * 78)
    if r.get("closed_by_silence"):
        print(f"  note: no new bar for {SILENT_MINUTES}+ min - treating session as closed "
              "(early close or feed outage); open trades closed at last bar")
    ot = r.get("open_trade")
    if ot is None:
        print("  STATE  FLAT")
    else:
        d = 1 if ot["side"] == "long" else -1
        mgmt = "initial stop"
        if pd.notna(ot["partial_time"]):
            mgmt = f"breakeven - 1/3 sold {ot['partial_time']:%H:%M} @ {fnum(ot['partial_price'], 4)}"
        elif cfg.exit_mode == "baseline" and d * (ot["stop_now"] - ot["stop"]) > 1e-12:
            mgmt = "trailing"
        print(f"  STATE  IN {ot['side'].upper()} since {ot['entry_time']:%H:%M} ET (signal bar "
              f"{ot['signal_time']:%H:%M}) @ {fnum(ot['entry_price'], 4)}")
        print(f"         stop now {fnum(ot['stop_now'], 4)} ({mgmt})   target {fnum(ot['target'], 4)}   "
              f"mark {fnum(ot['exit_price'], 4)} = {ot['r']:+.2f}R unrealized")
        print(f"         exit by {cfg.exit_time} ET")
    tr = r.get("trades_today")
    if tr is not None and len(tr):
        print(f"  Today (replay, {cfg.exit_mode}, max 1 position):")
        for _, x in tr.iterrows():
            res = "OPEN" if x["exit_reason"] == "open" else \
                f"{x['exit_reason']} {x['exit_time']:%H:%M} @ {fnum(x['avg_exit_price'], 4)} = {x['r']:+.2f}R"
            print(f"    {x['entry_time']:%H:%M} {x['side'].upper():<5} @ {fnum(x['entry_price'], 4)} -> {res}")
    if r.get("suppressed_side"):
        why = "already in a position (max 1)" if ot is not None else "session closed / too late to enter"
        print(f"  {r['suppressed_side'].upper()} signal on this bar not actionable: {why}")


def trade_paper_row(ticker: str, x: pd.Series, sig: pd.DataFrame, cfg: StrategyConfig, now: pd.Timestamp) -> dict:
    """Paper-log row for a trade found by the session replay (entry already filled)."""
    s = sig.loc[x["signal_time"]]
    return {
        "signal_id": f"{ticker}|{x['signal_time'].isoformat()}|{x['side']}",
        "logged_at": now.isoformat(), "ticker": ticker, "side": x["side"],
        "signal_bar": x["signal_time"].isoformat(), "entry_time": x["entry_time"].isoformat(),
        "entry_price": round(x["entry_price"], 4), "entry_is_estimate": False,
        "stop": round(x["stop"], 4), "target": round(x["target"], 4), "risk": round(x["risk"], 4),
        "atr": round(float(s["atr"]), 6), "signal_close": round(float(s["close"]), 4),
        "vix_prior": "" if pd.isna(s["vix_prior"]) else round(float(s["vix_prior"]), 2), "status": "OPEN",
    }


def paper_rows(r: dict, cfg: StrategyConfig, now: pd.Timestamp) -> list[dict]:
    rows = [trade_paper_row(r["ticker"], x, r["sig"], cfg, now) for _, x in r["trades_today"].iterrows()]
    if r["side"]:
        rows.append(paper_row(r, now))
    return rows


def paper_row(r: dict, now: pd.Timestamp) -> dict:
    x = r["row"]
    return {
        "signal_id": f"{r['ticker']}|{r['bar'].isoformat()}|{r['side']}",
        "logged_at": now.isoformat(), "ticker": r["ticker"], "side": r["side"],
        "signal_bar": r["bar"].isoformat(), "entry_time": r["entry_time"].isoformat(),
        "entry_price": round(r["entry"], 4), "entry_is_estimate": r["entry_is_estimate"],
        "stop": round(r["stop"], 4), "target": round(r["target"], 4), "risk": round(r["risk"], 4),
        "atr": round(float(x["atr"]), 6), "signal_close": round(float(x["close"]), 4),
        "vix_prior": "" if pd.isna(x["vix_prior"]) else round(float(x["vix_prior"]), 2), "status": "OPEN",
    }


def parse_asof(s: str) -> pd.Timestamp:
    t = pd.Timestamp(s)
    return t.tz_localize(NY) if t.tzinfo is None else t.tz_convert(NY)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="+", default=["QQQ", "NQ=F"])
    ap.add_argument("--long-only", action="store_true")
    ap.add_argument("--trend-50dma", action="store_true", help="longs only above / shorts only below prior 50-DMA")
    ap.add_argument("--min-vix", type=float, help="require prior-day VIX close >= this")
    ap.add_argument("--cutoff", default="15:00", help="last signal bar time HH:MM ET (default 15:00)")
    ap.add_argument("--asof", help="replay as of 'YYYY-MM-DD HH:MM' ET (within Yahoo's ~60-day 5m window)")
    ap.add_argument("--paper-log", nargs="?", const="paper_trades.csv", help="append signals to CSV (deduped)")
    ap.add_argument("--grade", action="store_true", help="grade OPEN rows of the paper log and exit")
    ap.add_argument("--skip-dates", help="YYYY-MM-DD,... no entries on these sessions")
    ap.add_argument("--refresh", action="store_true", help="ignore cache")
    ap.add_argument("--no-verify", action="store_true", help="skip the zero-lookahead self-check")
    args = ap.parse_args(argv)

    skip = frozenset(pd.Timestamp(d.strip()).normalize() for d in (args.skip_dates or "").split(",") if d.strip())
    cfg = StrategyConfig(exit_mode="scaleout", long_only=args.long_only, trend_50dma=args.trend_50dma,
                         min_vix=args.min_vix, entry_cutoff=args.cutoff, skip_dates=skip)
    hhmm(cfg.entry_cutoff)  # validate
    live = args.asof is None
    now = pd.Timestamp.now(tz=NY) if live else parse_asof(args.asof)

    if args.grade:
        grade_paper_log(Path(args.paper_log or "paper_trades.csv"), cfg, now, refresh=args.refresh)
        return 0

    vix = get_vix(period="1y")
    rc = 0
    for t in args.tickers:
        try:
            if live:
                start = (now - pd.Timedelta(days=40)).date()
                raw = get_intraday(t, start=str(start), end=None, ttl_seconds=60, refresh=args.refresh)
            else:
                raw = get_intraday(t, period="60d", ttl_seconds=1800, refresh=args.refresh)
            try:
                daily = get_daily_close(t, period="1y")
            except DataError as e:
                print(f"[data] {t} daily closes unavailable: {e}", file=sys.stderr)
                daily = None
            r = evaluate(t, raw, now, cfg, vix, daily, default_slippage(t), verify=not args.no_verify)
        except DataError as e:
            print(f"{t}: ERROR {e}")
            rc = 1
            continue
        print_report(r, cfg, now, live)
        if r.get("lookahead_ok") is False:
            rc = 3
        if args.paper_log:
            rows = paper_rows(r, cfg, now)
            if rows:
                new = sum(append_paper_log(Path(args.paper_log), row) for row in rows)
                print(f"  Paper log: {new} new, {len(rows) - new} already logged -> {args.paper_log}")
    print("=" * 78)
    return rc


if __name__ == "__main__":
    sys.exit(main())
