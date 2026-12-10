#!/usr/bin/env python3
"""Side-by-side backtest of the V1-V5 variants on free Yahoo data or your own 1m/5m CSVs.

Examples
  python backtest.py                                  # QQQ + NQ=F, max free 5m history (~60d)
  python backtest.py --skip-dates 2026-10-28,2026-11-13
  python backtest.py --csv data/QQQ_1m.csv --csv data/NQ_1m.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from data import DataError, get_daily_close, get_intraday, get_vix, load_csv, session_closes
from strategy import (StrategyConfig, apply_rules, compute_indicators, compute_metrics,
                      default_slippage, run_backtest)

VARIANTS = [
    ("V1", "Baseline: 2x ATR stop + 3.5x ATR trail, long+short", dict(exit_mode="baseline")),
    ("V2", "Hold-to-close: 2x ATR stop, no trail, long+short", dict(exit_mode="hold")),
    ("V3", "Hold-to-close + 13:30 cutoff + prior VIX >= 14", dict(exit_mode="hold", entry_cutoff="13:30", min_vix=14.0)),
    ("V4", "Scale-out: 1/3 at +1.5R, rest to breakeven", dict(exit_mode="scaleout")),
    ("V5", "Long-only + above daily 50-SMA + scale-out", dict(exit_mode="scaleout", long_only=True, trend_50dma=True)),
]

METRIC_COLS = [("trades", "Trades"), ("win_pct", "Win %"), ("net_r", "Net R"), ("profit_factor", "PF"),
               ("max_dd_r", "Max DD (R)"), ("max_losing_streak", "Max Lose Streak"),
               ("avg_win_r", "Avg Win (R)"), ("avg_loss_r", "Avg Loss (R)"),
               ("mean_r", "Mean R"), ("ci95_lo", "CI95 lo"), ("ci95_hi", "CI95 hi"), ("p_mean_le_0", "P(mean<=0)")]


def parse_skip_dates(s: str | None) -> frozenset:
    if not s:
        return frozenset()
    return frozenset(pd.Timestamp(x.strip()).normalize() for x in s.split(",") if x.strip())


def load_sources(args) -> list[dict]:
    sources = []
    if args.csv:
        for path in args.csv:
            name = args.csv_symbol or Path(path).stem
            bars = load_csv(path, tz=args.csv_tz)
            sources.append(dict(name=name, bars=bars, daily=session_closes(bars),
                                slippage=args.slippage if args.slippage is not None else default_slippage(
                                    "NQ=F" if "NQ" in name.upper() else name)))
            print(f"[csv] {path}: {len(bars):,} 5m RTH bars, {bars['session'].nunique()} sessions "
                  f"{bars.index[0]:%Y-%m-%d} -> {bars.index[-1]:%Y-%m-%d}", file=sys.stderr)
    else:
        for t in args.tickers:
            bars = get_intraday(t, period=args.period, ttl_seconds=args.cache_ttl, refresh=args.refresh)
            try:
                daily = get_daily_close(t, period="2y", refresh=args.refresh)
            except DataError as e:
                print(f"[data] {t} daily closes unavailable ({e}); 50-SMA filter will block trades", file=sys.stderr)
                daily = None
            sources.append(dict(name=t, bars=bars, daily=daily,
                                slippage=args.slippage if args.slippage is not None else default_slippage(t)))
            print(f"[yahoo] {t}: {len(bars):,} 5m RTH bars, {bars['session'].nunique()} sessions "
                  f"{bars.index[0]:%Y-%m-%d} -> {bars.index[-1]:%Y-%m-%d}", file=sys.stderr)
    return sources


def to_markdown(rows: list[dict], meta: dict) -> str:
    lines = [f"# Nasdaq-100 trend-breakout backtest", "",
             f"Data: {meta['data']}  ", f"Generated: {meta['generated']}  ",
             f"Skip dates: {', '.join(meta['skip_dates']) or 'none'}", "",
             "| Variant | Ticker | " + " | ".join(h for _, h in METRIC_COLS) + " |",
             "|---|---|" + "---:|" * len(METRIC_COLS)]
    for r in rows:
        lines.append(f"| {r['variant']} | {r['ticker']} | " + " | ".join(str(r[k]) for k, _ in METRIC_COLS) + " |")
    zero = sorted({r["variant"] for r in rows if r["ticker"] != "ALL"} -
                  {r["variant"] for r in rows if r["ticker"] != "ALL" and r["trades"] > 0})
    if zero:
        lines += ["", f"Note: {', '.join(zero)} took no trades on this data (filters never aligned with a "
                  "raw signal, or too few sessions for the 14-session noise-band warm-up)."]
    lines += ["", "## Variants", ""] + [f"- **{v}** — {d}" for v, d, _ in VARIANTS]
    lines += ["", "R = initial risk (2x ATR(14) at signal). Fills: next-bar open with slippage on every fill. "
              "Same-bar stop+target ⇒ stop first. Flat by 15:55 ET (last bar close on half-days).", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="+", default=["QQQ", "NQ=F"])
    ap.add_argument("--period", default="60d", help="yfinance 5m lookback (max ~60d)")
    ap.add_argument("--csv", action="append", help="1m/5m OHLC CSV (repeatable); replaces Yahoo intraday")
    ap.add_argument("--csv-symbol", help="symbol label for CSV runs (sets default slippage)")
    ap.add_argument("--csv-tz", default="America/New_York", help="timezone of naive CSV timestamps")
    ap.add_argument("--slippage", type=float, help="override per-side slippage (price units)")
    ap.add_argument("--skip-dates", help="YYYY-MM-DD,... sessions with no new entries (FOMC/CPI)")
    ap.add_argument("--out", default="results", help="output directory")
    ap.add_argument("--cache-ttl", type=float, default=3600, help="intraday cache freshness (s)")
    ap.add_argument("--refresh", action="store_true", help="ignore cache")
    args = ap.parse_args(argv)

    skip = parse_skip_dates(args.skip_dates)
    try:
        sources = load_sources(args)
    except (DataError, FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    vix = get_vix(refresh=args.refresh)

    base = StrategyConfig(skip_dates=skip)
    for s in sources:
        n = s["bars"]["session"].nunique()
        if n <= base.noise_sessions:
            print(f"[warn] {s['name']}: only {n} sessions; the 14-session noise band needs "
                  f"{base.noise_sessions + 1}+ before any signal can fire", file=sys.stderr)
    indicators = {s["name"]: compute_indicators(s["bars"], base) for s in sources}

    rows, all_trades = [], []
    for vname, _, overrides in VARIANTS:
        cfg = replace(base, **overrides)
        vtrades = []
        for s in sources:
            sig = apply_rules(indicators[s["name"]], cfg, vix, s["daily"])
            tr = run_backtest(sig, cfg, s["name"], s["slippage"])
            tr.insert(0, "variant", vname)
            vtrades.append(tr)
            rows.append({"variant": vname, "ticker": s["name"], **compute_metrics(tr)})
        combined = pd.concat(vtrades, ignore_index=True) if vtrades else pd.DataFrame()
        if len(sources) > 1:
            rows.append({"variant": vname, "ticker": "ALL", **compute_metrics(combined)})
        all_trades.append(combined)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "data": ("CSV: " + ", ".join(args.csv)) if args.csv else f"Yahoo 5m {args.period}: " + ", ".join(args.tickers),
        "generated": pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d %H:%M %Z"),
        "skip_dates": sorted(d.strftime("%Y-%m-%d") for d in skip),
        "sessions": {s["name"]: [s["bars"].index[0].isoformat(), s["bars"].index[-1].isoformat(),
                                 int(s["bars"]["session"].nunique())] for s in sources},
        "slippage": {s["name"]: s["slippage"] for s in sources},
        "vix_available": vix is not None,
    }
    md = to_markdown(rows, meta)
    (out / "comparison.md").write_text(md)
    (out / "comparison.json").write_text(json.dumps({"meta": meta, "results": rows,
                                                      "variants": {v: d for v, d, _ in VARIANTS}}, indent=2))
    pd.DataFrame(rows).to_csv(out / "comparison.csv", index=False)
    pd.concat(all_trades, ignore_index=True).to_csv(out / "trades.csv", index=False)
    print(md)
    print(f"Wrote {out}/comparison.md, comparison.json, comparison.csv, trades.csv", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
