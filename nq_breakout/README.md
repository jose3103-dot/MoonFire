# Nasdaq-100 Intraday Trend-Breakout (QQQ / NQ=F)

Free, zero-API-key backtester and live 5-minute signal scanner. Data: Yahoo Finance via `yfinance`.

```bash
cd nq_breakout
pip install -r requirements.txt
python -m pytest -q                 # 17 unit tests
python backtest.py                  # V1-V5 comparison on max free 5m history (~60 days)
python live_signal.py               # evaluate latest completed 5m bar for QQQ + NQ=F
```

## Files

| File | Purpose |
|---|---|
| `strategy.py` | Indicators, entry rules, filters, trade simulator, metrics, lookahead verifier |
| `data.py` | Cached yfinance downloads (`cache/`), bad-tick repair, CSV loader with 1m→5m resampling |
| `backtest.py` | V1–V5 side-by-side → `results/comparison.{md,json,csv}` + `results/trades.csv` |
| `live_signal.py` | Live/replay scanner, paper-trade logger (`--paper-log`), grader (`--grade`) |
| `tests/` | pytest suite |

## Rules (as implemented)

Bars are 5-minute RTH (09:30–15:55 bar labels, America/New_York; DST handled by tz-aware indexes). A bar labelled 10:00 covers 10:00–10:04:59 and is complete at 10:05.

| # | Rule | Long | Short |
|---|---|---|---|
| 1 | Entry window (signal-bar label) | 09:40 ≤ t ≤ cutoff (15:00 default) | same |
| 2 | EMA(16) of close | EMA rising and close > EMA | EMA falling and close < EMA |
| 3 | 8-bar channel (prior 8 bars, current excluded) | close > highest high | close < lowest low |
| 4 | Efficiency Ratio(20) | > 0.40 | > 0.40 |
| 5 | 14-session noise band | close > open930 × (1 + avg_move) | close < open930 × (1 − avg_move) |

- **Noise band**: `avg_move` at time-of-day HH:MM = mean of `|close − open930| / open930` at HH:MM over the prior 14 sessions that have that bar. The current session is never included. No signals until 14 prior sessions exist.
- **ATR(14)**: Wilder, restarted every session (first TR = high − low). Until 14 bars exist the ATR is the running mean of the session's TRs, then Wilder smoothing.
- EMA, channel and ER run continuously across sessions (RTH bars only) so they are valid from 09:40.
- **Fill**: next bar's open ± slippage (QQQ $0.02, NQ=F 0.25 pt). Slippage is applied to every fill: entry, stop, partial, time exit.
- **Risk (1R)**: 2.0 × ATR(14) of the signal bar, measured from the actual fill.
- **Exits**
  - `baseline` (V1): 2×ATR initial stop + 3.5×ATR trail behind the best high/low since entry (ratchets only, updated on bar close, active from the next bar).
  - `hold` (V2/V3): 2×ATR stop only.
  - `scaleout` (V4/V5): 1/3 off at +1.5R, remaining 2/3 stop to breakeven.
  - All modes: hard exit at the open of the 15:55 bar. If the session has no 15:55 bar (13:00 half-days, data gaps), exit at the close of the last bar.
- **Intrabar order is conservative**: stop is checked before target (same-bar stop + target = full stop loss). After a partial fill, a breakeven touch in the same bar counts as stopped. A bar that gaps through a stop fills at its open.
- **Filters**: `min_vix` uses the prior trading day's VIX close. `trend_50dma` uses the prior day's close vs. its 50-day SMA (longs above only, shorts below only). Skip dates block new entries that session.
- One position per ticker at a time. A new signal can fire on the close of the exit bar.

## Zero lookahead

- `verify_no_lookahead()` recomputes every indicator and signal on truncated prefixes of the data and requires the last row to equal the full-series value exactly. The live scanner runs it on the last 12 bars every time. It passes on real QQQ/NQ=F data at 150 random cut points.
- The tests also "poison" every future bar (prices ×3, VIX → 99) and assert past signals don't change.

## backtest.py

```bash
python backtest.py                                        # Yahoo QQQ + NQ=F, ~60 days
python backtest.py --skip-dates 2026-10-28,2026-11-13     # skip FOMC / CPI sessions
python backtest.py --csv data/QQQ_1m.csv --csv data/NQ_5m.csv
python backtest.py --csv data/qqq.csv --csv-symbol QQQ --csv-tz UTC
```

CSV input: one datetime column (`datetime`/`timestamp`/`date`/…) or separate `date` + `time` columns, plus `open, high, low, close[, volume]`. Timestamps with UTC offsets are converted. Naive timestamps are read in `--csv-tz` (default America/New_York). Sub-5-minute bars are resampled to 5-minute bars session by session. For CSV runs the 50-SMA is built from the CSV's own RTH session closes. VIX history comes from Yahoo daily `^VIX` (`period=max`).

## live_signal.py

```bash
python live_signal.py --tickers QQQ NQ=F
python live_signal.py --long-only --trend-50dma --min-vix 14 --cutoff 13:30
python live_signal.py --asof "2026-12-08 09:45"           # replay: bar 09:40 just closed
python live_signal.py --paper-log                         # log every replayed trade + new signal, deduped by ticker|bar|side
python live_signal.py --grade                             # after 16:00 ET: grade OPEN rows
python live_signal.py --skip-dates 2026-12-16             # FOMC day: show checklist, no entries
```

- The scanner loads about 40 calendar days of 5m bars and evaluates the last 25 sessions, so the 14-session band is exact. It only uses bars that have fully closed.
- **Position state = backtest state.** Each run replays today's session with the backtest engine (max 1 position, same exits). It prints `STATE FLAT` or `STATE IN LONG/SHORT` with the current stop, partial status and unrealized R, plus a list of today's trades. A new LONG/SHORT SIGNAL is shown only when the replay is flat. A repeat signal while in a position is reported as not actionable.
- **Lag-proof.** Every completed bar is replayed, not just the newest one. A signal on a bar that Yahoo published late, or that a skipped 5-minute run never saw, still becomes a trade in the replay and in the paper log.
- If no new bar arrives for 30+ minutes during RTH, the session is treated as closed (early close or feed outage), and any open replay trade is closed at the last bar.
- Entry price is the next bar's actual open once that bar has started. Otherwise it is estimated from the signal close and flagged as an estimate.
- `--grade` replays each OPEN paper trade with the scale-out rules (stop, +1.5R partial, breakeven, 15:55 or last-bar exit). It writes the fill, partial, final exit, average exit price, exit reason and R back to the CSV.

## Data notes

- Yahoo's free 5m history is about 60 days. NQ=F returns fewer RTH sessions (about 50) than QQQ.
- `cache/` holds pickled downloads. Intraday data is refreshed after 1 h in the backtest and 60 s in the live scanner; daily data after 6 h. Use `--refresh` to force a download. If Yahoo fails, the stale cache is used with a warning.
- Yahoo occasionally serves bad prints. Example: NQ=F on 2026-10-30, the 15:00 bar opened at 29,562 against a prior close of 28,234. `clean_bad_ticks()` repairs a value only when it is more than max(15× the median bar range of the prior 20 bars, 0.5% of price) away from both the prior close and the bar's own close. The check is causal, and the first bar of each session is never touched.
- NQ=F is a continuous front-month series, so quarterly rolls show up as session gaps. ATR and the noise band are per-session and unaffected. EMA, channel and ER can see the roll jump for a few bars.

## Research tools (branch `claude/research-gap-walkforward`)

Research tooling only. The baseline rules and the V1–V5 results are unchanged: with the same data, `backtest.py` gives byte-identical trades to the committed baseline. The backtest table now adds Mean R, a bootstrap CI95 and P(mean ≤ 0).

| File | Purpose |
|---|---|
| `dukascopy.py` | Free, keyless multi-year 1m Nasdaq-100 data (Dukascopy `USATECHIDXUSD` CFD, BID candles). Days are cached under `cache/dukascopy/`, requests are paced, and HTTP 429 triggers backoff. Sessions and early closes come from `exchange_calendars` (NYSE). |
| `archive.py` | Grows your own exact QQQ / NQ=F 5m history. Run it at least every 4 weeks, because Yahoo only keeps 60 days. |
| `walkforward.py` | 12-month train / 3-month test walk-forward over V1–V5 + G1–G4. It compares the walk-forward pick with every fixed variant on the same out-of-sample span, and adds bootstrap CIs and net R per calendar year. |

**Opening-gap research variants.** Each one changes only the opening-gap handling and keeps V2's hold-to-close exit:

| Variant | Change | Config flag |
|---|---|---|
| G1 | No entries before 10:00 | `entry_start="10:00"` |
| G2 | EMA, channel and ER computed on a gap-free spliced series, then shifted into today's prices | `gap_mode="neutralize"` |
| G3 | Channel and ER from today's bars only (earliest channel 10:10, earliest ER 11:10) | `gap_mode="session"` |
| G4 | Noise band anchored at max/min(open, prior close) | `band_gap_adjust=True` |

All four pass the truncated-vs-full zero-lookahead test.

```bash
python dukascopy.py --start 2021-01-01 --out data/NDX_1m.csv       # slow on first run (rate-limited); cached after
python walkforward.py --csv data/NDX_1m.csv --csv-symbol NDX        # 1.0 pt slippage per side by default
python archive.py                                                   # schedule every ~4 weeks
```

Caveat: the Dukascopy CFD tracks the Nasdaq-100 cash index. It is not QQQ or NQ: it has no dividends or futures basis, it uses bid prices, and its volume is tick volume. Use it to test whether the rules hold across regimes. Use the archive or paper log for exact-instrument results.
