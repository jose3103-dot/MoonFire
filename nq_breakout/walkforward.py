#!/usr/bin/env python3
"""Walk-forward validation of the V1-V5 variants and the G1-G4 opening-gap research variants.

For each fold: pick the variant with the best score on a TRAIN window (default 12 months), then
record how that pick did on the following unseen TEST window (default 3 months); step by the test
length. The out-of-sample (OOS) result of "pick the best on the past" is reported next to every
fixed variant over the exact same OOS span, with bootstrap 95% intervals and a per-year table.

Valid because indicators are causal and every trade is flat by the close: one full-history run per
variant, then trades are sliced by date with no state crossing a fold boundary.

  python dukascopy.py --start 2021-01-01 --out data/NDX_1m.csv      # free multi-year data
  python walkforward.py --csv data/NDX_1m.csv --csv-symbol NDX
  python walkforward.py --csv data/archive/QQQ_5m.csv --csv data/archive/NQ_F_5m.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import VARIANTS, load_sources, parse_skip_dates
from data import get_vix
from strategy import StrategyConfig, apply_rules, bootstrap_mean_ci, compute_indicators, compute_metrics, run_backtest

GAP_VARIANTS = [
    ("G1", "V2 + entries from 10:00 (skip the opening-gap window)", dict(exit_mode="hold", entry_start="10:00")),
    ("G2", "V2 + gap-neutralized EMA/channel/ER", dict(exit_mode="hold", gap_mode="neutralize")),
    ("G3", "V2 + channel/ER from today's bars only", dict(exit_mode="hold", gap_mode="session")),
    ("G4", "V2 + gap-adjusted noise band (max/min of open, prior close)", dict(exit_mode="hold", band_gap_adjust=True)),
]
ALL_VARIANTS = VARIANTS + GAP_VARIANTS


def score(r: np.ndarray, metric: str) -> float:
    if len(r) == 0:
        return -np.inf
    if metric == "net_r":
        return float(r.sum())
    if metric == "mean_r":
        return float(r.mean())
    if metric == "pf":
        loss = -r[r <= 0].sum()
        return float(r[r > 0].sum() / loss) if loss > 0 else np.inf
    sd = r.std(ddof=1) if len(r) > 1 else np.nan  # tstat: mean / standard error
    return float(r.mean() / (sd / np.sqrt(len(r)))) if sd and np.isfinite(sd) and sd > 0 else -np.inf


def run_variants(sources, variants, base, vix) -> dict[str, pd.DataFrame]:
    ind_cache = {}
    out = {}
    for name, _, overrides in variants:
        cfg = replace(base, **overrides)
        parts = []
        for s in sources:
            key = (s["name"], cfg.gap_mode, cfg.band_gap_adjust)
            if key not in ind_cache:
                ind_cache[key] = compute_indicators(s["bars"], cfg)
            sig = apply_rules(ind_cache[key], cfg, vix, s["daily"])
            parts.append(run_backtest(sig, cfg, s["name"], s["slippage"]))
        tr = pd.concat(parts, ignore_index=True)
        tr["date"] = tr["entry_time"].map(lambda t: t.tz_localize(None).normalize()) if len(tr) else pd.Series(dtype="datetime64[ns]")
        out[name] = tr.sort_values("entry_time").reset_index(drop=True)
        print(f"  {name}: {len(tr)} trades", file=sys.stderr)
    return out


def make_folds(first: pd.Timestamp, last: pd.Timestamp, train_m: int, test_m: int):
    start = first.normalize().replace(day=1) + pd.DateOffset(months=1)  # first full month
    folds = []
    t = start
    while True:
        tr_lo, tr_hi = t, t + pd.DateOffset(months=train_m)
        te_lo, te_hi = tr_hi, tr_hi + pd.DateOffset(months=test_m)
        if te_lo > last:
            break
        folds.append((tr_lo, tr_hi, te_lo, min(te_hi, last + pd.Timedelta(days=1))))
        t = t + pd.DateOffset(months=test_m)
    return folds


def walk_forward(trades: dict, folds, metric: str, min_trades: int):
    rows, picked = [], []
    for k, (a, b, c, d) in enumerate(folds):
        best, best_s = None, -np.inf
        train_scores = {}
        for v, tr in trades.items():
            r = tr.loc[(tr["date"] >= a) & (tr["date"] < b), "r"].to_numpy(float)
            sc = score(r, metric) if len(r) >= min_trades else -np.inf
            train_scores[v] = sc
            if sc > best_s:
                best, best_s = v, sc
        row = {"fold": k + 1, "train": f"{a:%Y-%m-%d}..{b - pd.Timedelta(days=1):%Y-%m-%d}",
               "test": f"{c:%Y-%m-%d}..{d - pd.Timedelta(days=1):%Y-%m-%d}", "chosen": best or "none",
               "train_score": round(best_s, 3) if np.isfinite(best_s) else None}
        if best:
            te = trades[best][(trades[best]["date"] >= c) & (trades[best]["date"] < d)].copy()
            te["fold"] = k + 1
            te["variant"] = best
            picked.append(te)
            row.update(test_trades=len(te), test_net_r=round(float(te["r"].sum()), 2),
                       test_mean_r=round(float(te["r"].mean()), 3) if len(te) else 0.0)
        else:
            row.update(test_trades=0, test_net_r=0.0, test_mean_r=0.0)
        rows.append(row)
    oos = pd.concat(picked, ignore_index=True) if picked else pd.DataFrame(columns=["r", "date"])
    return pd.DataFrame(rows), oos


def md_table(df: pd.DataFrame) -> list[str]:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if pd.isna(x) else str(x) for x in r.tolist()) + " |")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="+", default=["QQQ", "NQ=F"])
    ap.add_argument("--period", default="60d")
    ap.add_argument("--csv", action="append")
    ap.add_argument("--csv-symbol")
    ap.add_argument("--csv-tz", default="America/New_York")
    ap.add_argument("--slippage", type=float)
    ap.add_argument("--skip-dates")
    ap.add_argument("--train-months", type=int, default=12)
    ap.add_argument("--test-months", type=int, default=3)
    ap.add_argument("--metric", default="tstat", choices=["tstat", "net_r", "mean_r", "pf"],
                    help="train-window selection score (tstat = mean R / standard error)")
    ap.add_argument("--min-trades", type=int, default=30, help="min train trades for a variant to be eligible")
    ap.add_argument("--variants", help="comma list, default all (V1-V5, G1-G4)")
    ap.add_argument("--out", default="results_wf")
    ap.add_argument("--cache-ttl", type=float, default=3600)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args(argv)

    variants = ALL_VARIANTS
    if args.variants:
        want = [v.strip() for v in args.variants.split(",")]
        variants = [v for v in ALL_VARIANTS if v[0] in want]
    sources = load_sources(args)
    vix = get_vix(refresh=args.refresh)
    base = StrategyConfig(skip_dates=parse_skip_dates(args.skip_dates))
    trades = run_variants(sources, variants, base, vix)

    first = min(s["bars"]["session"].iloc[0] for s in sources)
    last = max(s["bars"]["session"].iloc[-1] for s in sources)
    folds = make_folds(first, last, args.train_months, args.test_months)
    if not folds:
        print(f"[warn] {first:%Y-%m-%d}..{last:%Y-%m-%d} is too short for {args.train_months}m train + "
              f"{args.test_months}m test; need multi-year data (see dukascopy.py / archive.py)", file=sys.stderr)
    fold_df, oos = walk_forward(trades, folds, args.metric, args.min_trades)

    # every variant on the SAME OOS span, plus the walk-forward pick
    oos_lo = folds[0][2] if folds else first
    oos_hi = folds[-1][3] if folds else last + pd.Timedelta(days=1)
    summary = []
    if folds:
        summary.append({"variant": "WF-selected", "span": "OOS", **compute_metrics(oos)})
    for v, tr in trades.items():
        span = tr[(tr["date"] >= oos_lo) & (tr["date"] < oos_hi)]
        summary.append({"variant": v, "span": "OOS" if folds else "full", **compute_metrics(span)})
    summary = pd.DataFrame(summary)

    years = {}
    for v, tr in trades.items():
        if len(tr):
            years[v] = tr.groupby(tr["date"].dt.year)["r"].sum().round(2)
    year_df = pd.DataFrame(years).T.fillna(0.0)
    year_df.columns = [str(c) for c in year_df.columns]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "data": ("CSV: " + ", ".join(args.csv)) if args.csv else f"Yahoo 5m {args.period}: " + ", ".join(args.tickers),
        "range": f"{first:%Y-%m-%d}..{last:%Y-%m-%d}", "train_months": args.train_months,
        "test_months": args.test_months, "metric": args.metric, "min_trades": args.min_trades,
        "oos_span": f"{oos_lo:%Y-%m-%d}..{(oos_hi - pd.Timedelta(days=1)):%Y-%m-%d}",
        "slippage": {s["name"]: s["slippage"] for s in sources},
    }
    keep = ["variant", "span", "trades", "win_pct", "net_r", "mean_r", "ci95_lo", "ci95_hi", "p_mean_le_0",
            "profit_factor", "max_dd_r", "max_losing_streak"]
    lines = ["# Walk-forward validation", "", *(f"- **{k}**: {v}" for k, v in meta.items()), "",
             "## Out-of-sample: walk-forward pick vs. every fixed variant (same span)", "",
             *md_table(summary[keep]), "", "## Folds", "",
             *(md_table(fold_df) if len(fold_df) else ["(none - history shorter than one train + test window)"]), "",
             "## Net R by calendar year (full history, each variant)", "",
             *md_table(year_df.reset_index().rename(columns={"index": "variant"})), "", "## Variants", "",
             *(f"- **{v}** — {d}" for v, d, _ in variants), "",
             "CI95 = bootstrap interval of mean R per trade. If it spans 0, the edge is not established.", ""]
    md = "\n".join(lines)
    (out / "walkforward.md").write_text(md)
    (out / "walkforward.json").write_text(json.dumps({
        "meta": meta, "summary": summary.to_dict("records"), "folds": fold_df.to_dict("records"),
        "by_year": year_df.to_dict("index")}, indent=2, default=str))
    fold_df.to_csv(out / "folds.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    oos.to_csv(out / "oos_trades.csv", index=False)
    pd.concat([tr.assign(variant=v) for v, tr in trades.items()], ignore_index=True).to_csv(
        out / "all_trades.csv", index=False)
    print(md)
    print(f"Wrote {out}/walkforward.md, walkforward.json, folds.csv, summary.csv, oos_trades.csv, all_trades.csv",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
