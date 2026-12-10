#!/usr/bin/env python3
"""Grow your own exact QQQ / NQ=F 5-minute history from Yahoo (free, no key).

Yahoo only serves the last ~60 days of 5m bars. Run this at least every ~4 weeks and the archive
keeps growing with no gaps; each run merges the new pull into data/archive/<ticker>_5m.csv.

  python archive.py                     # QQQ + NQ=F
  python backtest.py --csv data/archive/QQQ_5m.csv --csv data/archive/NQ_F_5m.csv
  python walkforward.py --csv data/archive/QQQ_5m.csv
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

from data import NY, yf_download


def archive_path(directory: Path, ticker: str) -> Path:
    return directory / f"{re.sub(r'[^A-Za-z0-9]+', '_', ticker).strip('_')}_5m.csv"


def merge(existing: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    """Union of bars; on overlap the newest pull wins."""
    new = new.copy()
    new.index = pd.DatetimeIndex(new.index).tz_convert(NY)
    if existing is None or existing.empty:
        out = new
    else:
        out = pd.concat([existing, new])
        out = out[~out.index.duplicated(keep="last")]
    return out.sort_index()


def read_archive(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path, index_col=0)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.index, utc=True)).tz_convert(NY)
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="+", default=["QQQ", "NQ=F"])
    ap.add_argument("--dir", default="data/archive")
    args = ap.parse_args(argv)
    d = Path(args.dir)
    d.mkdir(parents=True, exist_ok=True)
    for t in args.tickers:
        path = archive_path(d, t)
        old = read_archive(path)
        new = yf_download(t, "5m", period="60d", ttl_seconds=0, refresh=True)
        out = merge(old, new)
        if old is not None and len(old):
            gap_days = (new.index.min() - old.index.max()).days
            if gap_days > 1:
                print(f"[warn] {t}: {gap_days}-day hole between archive end {old.index.max():%Y-%m-%d} "
                      f"and new pull start {new.index.min():%Y-%m-%d}", file=sys.stderr)
        out.rename_axis("datetime").to_csv(path)
        added = len(out) - (len(old) if old is not None else 0)
        print(f"{t}: {len(out):,} bars {out.index.min():%Y-%m-%d} -> {out.index.max():%Y-%m-%d} "
              f"(+{added:,} new) -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
