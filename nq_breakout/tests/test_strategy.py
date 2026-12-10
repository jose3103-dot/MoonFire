import csv

import numpy as np
import pandas as pd
import pytest

from data import load_csv, resample_to_5m
from live_signal import PAPER_COLS, append_paper_log, grade_row
from strategy import (NY, StrategyConfig, generate_signals, hhmm, prepare_bars, run_backtest,
                      simulate_trade, verify_no_lookahead)


def make_bars(start="2026-10-01", end="2026-11-20", seed=7, half_days=(), freq_min=5, drift_days=True):
    """Synthetic trending RTH bars (tz-aware NY) spanning the Nov-1 DST change."""
    rng = np.random.default_rng(seed)
    rows, px = [], 600.0
    for day in pd.bdate_range(start, end):
        close_t = "12:59" if day.strftime("%Y-%m-%d") in half_days else "15:59"
        times = pd.date_range(f"{day:%Y-%m-%d} 09:30", f"{day:%Y-%m-%d} {close_t}", freq=f"{freq_min}min", tz=NY)
        drift = rng.choice([-1, 1]) * rng.uniform(0.0, 0.0006) if drift_days else 0.0
        px *= 1 + rng.normal(0, 0.004)  # overnight gap
        for t in times:
            o = px
            c = o * (1 + drift + rng.normal(0, 0.0012))
            h = max(o, c) * (1 + abs(rng.normal(0, 0.0005)))
            lo = min(o, c) * (1 - abs(rng.normal(0, 0.0005)))
            rows.append((t, o, h, lo, c, 1000))
            px = c
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"]).set_index("ts")
    return df


# --------------------------------------------------------------------------- zero lookahead

def test_truncated_signals_match_full_series():
    bars = make_bars()
    cfg = StrategyConfig()
    ok, mism = verify_no_lookahead(bars, cfg, n_checks=60, seed=1)
    assert ok, mism[:5]
    sig = generate_signals(bars, cfg)
    assert sig["long_entry"].sum() + sig["short_entry"].sum() > 0, "synthetic data should produce signals"


def test_future_bars_cannot_change_past_signals():
    bars = prepare_bars(make_bars())
    cfg = StrategyConfig(min_vix=10.0, trend_50dma=False)
    vix = pd.Series(15.0, index=pd.bdate_range("2026-09-01", "2026-12-31"))
    k = len(bars) // 2
    base = generate_signals(bars, cfg, vix, prepared=True).iloc[: k + 1]
    poisoned = bars.copy()
    poisoned.iloc[k + 1:, poisoned.columns.get_indexer(["open", "high", "low", "close"])] *= 3.0
    vix_p = vix.copy()
    vix_p[vix_p.index > bars["session"].iloc[k]] = 99.0
    after = generate_signals(poisoned, cfg, vix_p, prepared=True).iloc[: k + 1]
    cols = ["ema", "chan_hi", "chan_lo", "er", "upper", "lower", "atr", "long_entry", "short_entry", "vix_prior"]
    pd.testing.assert_frame_equal(base[cols], after[cols])


def test_noise_band_uses_only_prior_14_sessions():
    bars = prepare_bars(make_bars())
    sig = generate_signals(bars, StrategyConfig(), prepared=True)
    sessions = sig["session"].unique()
    assert sig.loc[sig["session"].isin(sessions[:14]), "avg_move"].isna().all()
    d = sessions[20]
    t = sig[(sig["session"] == d) & (sig["tod"] == hhmm("11:00"))].iloc[0]
    prior = sig[sig["session"].isin(sessions[6:20]) & (sig["tod"] == hhmm("11:00"))]
    expected = (abs(prior["close"] - prior["open930"]) / prior["open930"]).mean()
    assert t["avg_move"] == pytest.approx(expected, rel=1e-12)
    assert t["upper"] == pytest.approx(t["open930"] * (1 + expected), rel=1e-12)


def test_atr_resets_each_session():
    bars = prepare_bars(make_bars())
    sig = generate_signals(bars, StrategyConfig(), prepared=True)
    first = sig.groupby("session").head(1)
    assert np.allclose(first["atr"], first["high"] - first["low"])


# --------------------------------------------------------------------------- exits

def _session(prices, start="2026-11-27 09:30"):
    """prices: list of (o,h,l,c). Returns arrays for simulate_trade."""
    idx = pd.date_range(start, periods=len(prices), freq="5min", tz=NY)
    a = np.array(prices, dtype=float)
    tod = (idx.hour * 60 + idx.minute).to_numpy()
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3], np.full(len(a), 1.0), tod, idx


def test_same_bar_stop_and_target_assumes_stop_first():
    # entry bar 0 at 100 (+0.02 slip). ATR=1 -> risk 2, stop 98.02, target 103.02
    o, h, l, c, atr, tod, _ = _session([(100, 100.5, 99.5, 100.2), (100.2, 104.0, 97.0, 101.0), (101, 101, 101, 101)])
    cfg = StrategyConfig(exit_mode="scaleout")
    tr = simulate_trade(o, h, l, c, atr, tod, 0, len(o), "long", 1.0, cfg, 0.02)
    assert tr.exit_reason == "stop"
    assert tr.partial_idx is None
    assert tr.exit_idx == 1
    assert tr.exit_price == pytest.approx(98.02 - 0.02)
    assert tr.r == pytest.approx((98.0 - 100.02) / 2.0)


def test_scaleout_partial_then_breakeven():
    o, h, l, c, atr, tod, _ = _session([(100, 100.5, 99.8, 100.2), (100.2, 103.5, 100.1, 103.2),
                                        (103.2, 103.3, 99.9, 100.0), (100, 100, 100, 100)])
    tr = simulate_trade(o, h, l, c, atr, tod, 0, len(o), "long", 1.0, StrategyConfig(exit_mode="scaleout"), 0.0)
    assert tr.partial_idx == 1 and tr.partial_price == pytest.approx(103.0)
    assert tr.exit_reason == "breakeven_stop" and tr.exit_idx == 2
    assert tr.r == pytest.approx((1 / 3) * 1.5)


def test_half_day_forced_exit_on_last_bar():
    # 2026-11-27 (day after Thanksgiving) closes 13:00: last bar 12:55, no 15:55 bar
    bars = prepare_bars(make_bars("2026-11-27", "2026-11-27", half_days=("2026-11-27",)))
    assert bars.index[-1].strftime("%H:%M") == "12:55"
    o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    tod = bars["tod"].to_numpy(int)
    for mode in ("baseline", "hold", "scaleout"):
        tr = simulate_trade(o, h, l, c, np.full(len(o), 1e6), tod, 5, len(o), "long", 1e6,
                            StrategyConfig(exit_mode=mode), 0.02)
        assert tr.exit_reason == "session_end"
        assert tr.exit_idx == len(o) - 1
        assert tr.exit_price == pytest.approx(c[-1] - 0.02)


def test_normal_day_hard_exit_at_1555_open():
    bars = prepare_bars(make_bars("2026-11-23", "2026-11-23"))
    o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    tod = bars["tod"].to_numpy(int)
    tr = simulate_trade(o, h, l, c, np.full(len(o), 1e6), tod, 5, len(o), "short", 1e6,
                        StrategyConfig(exit_mode="hold"), 0.25)
    assert tr.exit_reason == "time_exit"
    assert bars.index[tr.exit_idx].strftime("%H:%M") == "15:55"
    assert tr.exit_price == pytest.approx(o[tr.exit_idx] + 0.25)


def test_backtest_trades_are_flat_by_close_and_never_overlap():
    bars = make_bars("2026-10-01", "2026-11-30", half_days=("2026-11-27",))
    for mode in ("baseline", "hold", "scaleout"):
        cfg = StrategyConfig(exit_mode=mode)
        sig = generate_signals(bars, cfg)
        tr = run_backtest(sig, cfg, "QQQ", 0.02)
        assert len(tr) > 0
        assert (tr["exit_time"].dt.hour * 60 + tr["exit_time"].dt.minute <= hhmm("15:55")).all()
        assert (tr["entry_time"] > tr["signal_time"]).all()
        assert (tr["entry_time"].iloc[1:].to_numpy() >= tr["exit_time"].iloc[:-1].to_numpy()).all()
        assert (tr["entry_time"].dt.date == tr["exit_time"].dt.date).all()


# --------------------------------------------------------------------------- DST / CSV

def test_dst_utc_csv_and_1m_resampling(tmp_path):
    one = make_bars("2026-10-29", "2026-11-03", freq_min=1)
    utc = one.copy()
    utc.index = utc.index.tz_convert("UTC").tz_localize(None)  # naive UTC timestamps
    p = tmp_path / "QQQ_1m.csv"
    utc.rename_axis("timestamp").to_csv(p)
    bars = load_csv(str(p), tz="UTC")
    per_day = bars.groupby("session").size()
    assert (per_day == 78).all()
    firsts = bars.groupby("session").head(1).index
    assert all(t.strftime("%H:%M") == "09:30" for t in firsts)  # both EDT and EST days
    direct = resample_to_5m(one)
    pd.testing.assert_frame_equal(bars[["open", "high", "low", "close"]], direct[["open", "high", "low", "close"]])
    first = one.loc["2026-11-02 09:30":"2026-11-02 09:34"]
    b = bars.loc[pd.Timestamp("2026-11-02 09:30", tz=NY)]
    assert b["open"] == first["open"].iloc[0] and b["close"] == first["close"].iloc[-1]
    assert b["high"] == first["high"].max() and b["low"] == first["low"].min()


# --------------------------------------------------------------------------- paper log

def test_paper_log_dedup(tmp_path):
    p = tmp_path / "paper_trades.csv"
    row = {"signal_id": "QQQ|2026-11-20T10:45:00-05:00|long", "ticker": "QQQ", "side": "long",
           "entry_time": "2026-11-20T10:50:00-05:00", "status": "OPEN", "atr": 0.5}
    assert append_paper_log(p, row) is True
    assert append_paper_log(p, dict(row)) is False
    other = dict(row, signal_id="QQQ|2026-11-20T11:00:00-05:00|long")
    assert append_paper_log(p, other) is True
    with p.open() as f:
        rows = list(csv.DictReader(f))
    assert [r["signal_id"] for r in rows] == [row["signal_id"], other["signal_id"]]
    assert list(rows[0].keys()) == PAPER_COLS


def test_grade_row_uses_scaleout_rules():
    bars = prepare_bars(make_bars("2026-11-23", "2026-11-23"))
    entry = bars.index[10]
    row = {"entry_time": entry.isoformat(), "side": "long", "atr": 1e6}
    res = grade_row(row, bars, StrategyConfig(), 0.02)
    assert res["status"] == "GRADED" and res["exit_reason"] == "time_exit"
    expected_r = ((bars["open"].iloc[-1] - 0.02) - (bars["open"].iloc[10] + 0.02)) / 2e6
    assert res["r_multiple"] == pytest.approx(round(expected_r, 3))


# --------------------------------------------------------------------------- filters

def test_skip_dates_and_short_daily_history():
    bars = make_bars()
    sig = generate_signals(bars, StrategyConfig())
    hit_days = sorted({d for d in sig.loc[sig["long_entry"] | sig["short_entry"], "session"]})
    skip = frozenset(hit_days[:2])
    sig2 = generate_signals(bars, StrategyConfig(skip_dates=skip))
    assert not (sig2.loc[sig2["session"].isin(skip), ["long_entry", "short_entry"]].any().any())
    others = ~sig2["session"].isin(skip)
    assert (sig2.loc[others, "long_entry"] == sig.loc[others, "long_entry"]).all()
    # fewer than 50 daily closes: 50-SMA filter blocks everything instead of crashing
    daily = pd.Series([600.0] * 10, index=pd.bdate_range("2026-09-01", periods=10))
    sig3 = generate_signals(bars, StrategyConfig(trend_50dma=True), daily_close=daily)
    assert not sig3["long_entry"].any() and not sig3["short_entry"].any()


def test_prior_day_vix_filter_uses_previous_close_only():
    bars = make_bars()
    sessions = prepare_bars(bars)["session"].unique()
    d = sessions[20]
    vix = pd.Series(20.0, index=pd.DatetimeIndex(sessions))
    vix[d] = 5.0  # same-day value must NOT be used for session d
    sig = generate_signals(bars, StrategyConfig(min_vix=14), vix_close=vix)
    assert (sig.loc[sig["session"] == d, "vix_prior"] == 20.0).all()
    nxt = sessions[21]
    assert (sig.loc[sig["session"] == nxt, "vix_prior"] == 5.0).all()
    assert not sig.loc[sig["session"] == nxt, ["long_entry", "short_entry"]].any().any()


# --------------------------------------------------------------------------- live scanner == backtest

def _day_with_trades(cfg, min_trades=2):
    """Synthetic data whose LAST session (of exactly 25) has >= min_trades backtest trades."""
    from live_signal import LOOKBACK_SESSIONS
    for seed in range(200):
        raw = make_bars("2026-10-01", "2026-11-30", seed=seed)
        bars = prepare_bars(raw)
        keep = bars["session"].unique()[-LOOKBACK_SESSIONS:]
        bars = bars[bars["session"].isin(keep)]
        sig = generate_signals(bars, cfg, prepared=True)
        tr = run_backtest(sig, cfg, "QQQ", 0.02)
        day = bars["session"].iloc[-1]
        today = tr[tr["entry_time"].dt.tz_localize(None).dt.normalize() == day]
        if len(today) >= min_trades:
            return raw, bars, today, day
    raise RuntimeError("no seed produced a multi-trade day")


def test_simulate_trade_left_open_when_session_incomplete():
    o, h, l, c, atr, tod, _ = _session([(100, 100.5, 99.8, 100.2), (100.2, 101.0, 100.0, 100.8)])
    tr = simulate_trade(o, h, l, c, atr, tod, 0, len(o), "long", 1.0, StrategyConfig(exit_mode="hold"), 0.0,
                        session_complete=False)
    assert tr.exit_reason == "open" and tr.exit_idx == 1
    assert tr.stop_now == pytest.approx(98.0)
    assert tr.r == pytest.approx((100.8 - 100.0) / 2.0)


def test_live_scanner_paper_log_matches_backtest_with_feed_lag(tmp_path):
    from live_signal import append_paper_log, evaluate, grade_row, paper_rows
    cfg = StrategyConfig(exit_mode="scaleout")
    raw, bars, bt, day = _day_with_trades(cfg)
    log = tmp_path / "paper.csv"
    times = pd.date_range(f"{day:%Y-%m-%d} 09:35", f"{day:%Y-%m-%d} 16:05", freq="5min", tz=NY)
    states = []
    for k, now in enumerate(times):
        if k % 3 == 1:  # skip every 3rd scan: simulates a lagging feed / missed cron run
            continue
        r = evaluate("QQQ", raw[raw.index < now], now, cfg, None, None, 0.02, verify=False)
        states.append((now, r))
        for row in paper_rows(r, cfg, now):
            append_paper_log(log, row)
    logged = pd.read_csv(log, dtype=str)
    expected = [f"QQQ|{t.isoformat()}|{s}" for t, s in zip(bt["signal_time"], bt["side"])]
    assert sorted(logged["signal_id"]) == sorted(expected)  # one row per backtest trade, nothing extra

    # while a backtest trade is open, the scanner reports IN POSITION and never an actionable signal
    for now, r in states:
        live_open = [x for _, x in bt.iterrows() if x["entry_time"] < now <= x["exit_time"]]
        if live_open:
            assert r["open_trade"] is not None and r["side"] is None
            assert r["open_trade"]["entry_time"] == live_open[0]["entry_time"]

    # grading the logged rows after the close reproduces backtest R exactly
    sess_bars = bars[bars["session"] == day]
    for _, x in bt.iterrows():
        row = logged[logged["signal_id"] == f"QQQ|{x['signal_time'].isoformat()}|{x['side']}"].iloc[0].to_dict()
        g = grade_row(row, sess_bars, cfg, 0.02)
        assert g["r_multiple"] == pytest.approx(round(x["r"], 3), abs=2e-3)
        assert g["exit_reason"] == x["exit_reason"]


def test_live_scanner_closes_session_after_silence():
    from live_signal import SILENT_MINUTES, evaluate
    cfg = StrategyConfig(exit_mode="hold")
    raw = make_bars("2026-10-01", "2026-11-27", half_days=("2026-11-27",))
    now = pd.Timestamp("2026-11-27 13:00", tz=NY) + pd.Timedelta(minutes=SILENT_MINUTES)
    r = evaluate("QQQ", raw, now, cfg, None, None, 0.02, verify=False)
    assert r["session_complete"] and r["closed_by_silence"] and r["open_trade"] is None
    assert r["side"] is None


# --------------------------------------------------------------------------- research: gap variants

@pytest.mark.parametrize("kw", [dict(gap_mode="neutralize"), dict(gap_mode="session"), dict(band_gap_adjust=True),
                                dict(gap_mode="neutralize", band_gap_adjust=True)])
def test_gap_variants_have_zero_lookahead(kw):
    ok, mism = verify_no_lookahead(make_bars(), StrategyConfig(**kw), n_checks=40, seed=2)
    assert ok, mism[:5]


def test_gap_neutralize_removes_overnight_gap_from_indicators():
    bars = prepare_bars(make_bars())
    base = generate_signals(bars, StrategyConfig(), prepared=True)
    neu = generate_signals(bars, StrategyConfig(gap_mode="neutralize"), prepared=True)
    # within a session after warm-up, neutralized indicators differ only by what crossed the gap
    first_bars = neu.groupby("session").head(1).iloc[1:]
    # at each session's first bar the neutral channel sits around the open (gap removed)...
    dist_neu = (first_bars["open"] - first_bars["chan_hi"]).abs().median()
    dist_base = (base.loc[first_bars.index, "open"] - base.loc[first_bars.index, "chan_hi"]).abs().median()
    assert dist_neu < dist_base
    # ...and a price series with zero intraday movement but big gaps has ER == 0 when neutralized
    flat = bars.copy()
    for k, (sess, g) in enumerate(flat.groupby("session")):
        flat.loc[g.index, ["open", "high", "low", "close"]] = 100.0 + 5.0 * k
    er_neu = generate_signals(flat, StrategyConfig(gap_mode="neutralize"), prepared=True)["er"].dropna()
    er_base = generate_signals(flat, StrategyConfig(), prepared=True)["er"].dropna()
    assert (er_neu == 0).all() and (er_base > 0.99).any()


def test_session_mode_needs_intraday_history():
    sig = generate_signals(make_bars(), StrategyConfig(gap_mode="session"), prepared=False)
    early = sig[sig["tod"] < hhmm("10:10")]
    assert early["chan_hi"].isna().all()
    assert sig.loc[sig["tod"] < hhmm("11:10"), "er"].isna().all()


def test_band_gap_adjust_widens_band_on_gap_days():
    sig = generate_signals(make_bars(), StrategyConfig(band_gap_adjust=True), prepared=False)
    base = generate_signals(make_bars(), StrategyConfig(), prepared=False)
    ok = sig["upper"].notna()
    assert (sig.loc[ok, "upper"] >= base.loc[ok, "upper"] - 1e-9).all()
    assert (sig.loc[ok, "lower"] <= base.loc[ok, "lower"] + 1e-9).all()


def test_bootstrap_ci_brackets_mean():
    from strategy import bootstrap_mean_ci
    r = np.r_[np.full(30, 1.5), np.full(30, -1.0)]
    lo, hi, p0 = bootstrap_mean_ci(r)
    assert lo < r.mean() < hi and 0 <= p0 <= 1


# --------------------------------------------------------------------------- research: walk-forward / archive

def test_walk_forward_picks_using_train_window_only():
    from walkforward import make_folds, walk_forward
    days = pd.bdate_range("2023-01-02", "2024-12-31")
    rng = np.random.default_rng(0)

    def trades(r_by_year):
        d = pd.DatetimeIndex(rng.choice(days, size=600)).sort_values()
        r = np.array([r_by_year[x.year] for x in d]) + rng.normal(0, 0.1, len(d))
        return pd.DataFrame({"date": d, "r": r, "entry_time": d.tz_localize(NY)})

    tr = {"A": trades({2023: 0.5, 2024: -0.5}), "B": trades({2023: -0.5, 2024: 0.5})}
    folds = make_folds(days[0], days[-1], 12, 3)
    assert folds[0][1] == folds[0][2] == pd.Timestamp("2024-02-01")  # test starts where train ends
    fd, oos = walk_forward(tr, folds, "mean_r", 10)
    # first fold trains on Feb-2023..Jan-2024 (A dominant) and must pick A even though A loses OOS
    assert fd.iloc[0]["chosen"] == "A" and fd.iloc[0]["test_net_r"] < 0
    assert oos["date"].min() >= folds[0][2]
    for (a, b, c, d), (_, row) in zip(folds, fd.iterrows()):
        sub = oos[oos["fold"] == row["fold"]]
        assert ((sub["date"] >= c) & (sub["date"] < d)).all()


def test_archive_merge_dedupes_and_keeps_newest(tmp_path):
    from archive import merge, read_archive
    idx = pd.date_range("2026-11-02 09:30", periods=4, freq="5min", tz=NY)
    old = pd.DataFrame({"open": [1, 2, 3, 4.0], "high": 5.0, "low": 0.0, "close": [1, 2, 3, 4.0]}, index=idx)
    new = pd.DataFrame({"open": [33, 4, 5.0], "high": 5.0, "low": 0.0, "close": [33, 4, 5.0]},
                       index=idx[2:].append(pd.DatetimeIndex([idx[-1] + pd.Timedelta(minutes=5)])))
    out = merge(old, new.tz_convert("UTC"))
    assert len(out) == 5 and out.loc[idx[2], "open"] == 33
    p = tmp_path / "a.csv"
    out.rename_axis("datetime").to_csv(p)
    back = read_archive(p)
    assert back.index.equals(out.index)


def test_dukascopy_decode_roundtrip():
    import lzma
    from dukascopy import decode_day
    day = pd.Timestamp("2024-01-16")
    rec = np.zeros(2, dtype=[("t", ">i4"), ("o", ">i4"), ("c", ">i4"), ("l", ">i4"), ("h", ">i4"), ("v", ">f4")])
    rec[0] = (52200, 16778620, 16794765, 16768386, 16797142, 1.5)  # 14:30 UTC = 09:30 ET
    rec[1] = (52260, 16794765, 16790000, 16785000, 16800000, 2.0)
    df = decode_day(lzma.compress(rec.tobytes(), format=lzma.FORMAT_ALONE), day, 1000.0)
    assert df.index[0] == pd.Timestamp("2024-01-16 14:30", tz="UTC")
    r = df.iloc[0]
    assert (r["open"], r["high"], r["low"], r["close"]) == (16778.62, 16797.142, 16768.386, 16794.765)
