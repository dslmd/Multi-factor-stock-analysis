#!/usr/bin/env python3
"""N8_macro_calendar_currents -- EXTERNAL CURRENTS: scheduled macro and calendar sources, and the
linear-response test across leverage.

Feynman dictionary
------------------
A scheduled event is an external source J(t) that couples linearly to the return field,
    E[r(t)] = mu + sum_tau chi(tau) J(t - tau),
where chi is the response kernel. The schedule is public in advance, so the response can come BEFORE
the source (pre-FOMC drift). A daily-rebalanced L-times ETF is a field with 'charge' L. At tree level its
response is L*chi. Its one-loop correction (volatility drag), -L(L-1)/2 sigma^2 per day in log terms,
shows up only in compounded returns, because the fund resets every day. An event-day excess of the LETF
over L x underlying, beyond fees and financing, would be a nonlinear, flow-amplified vertex.

PRE-REGISTERED DESIGN (written before any return was examined)
-------------------------------------------------------------
Windows, all taken from the literature (no other windows are examined):
  FOMC_d0   scheduled FOMC announcement day d: close d-1 -> close d      [Lucca-Moench 2015; Savor-Wilson 2013]
  FOMC_dm1  the trading day before: close d-2 -> close d-1                [Lucca-Moench 2015]
  FOMC_even even weeks of FOMC-cycle time, trading days [-1,3] U [9,13] U [19,23] U [29,33] relative to d
            (days -6..-2 before the next meeting are week -1)            [Cieslak-Morse-Vissing-Jorgensen 2019]
  TOM       last trading day of the month + first 3 trading days          [Lakonishok-Smidt 1988; McConnell-Xu 2008]
  OPEX      monthly option-expiration week: Monday .. third Friday (the prior trading day if Friday is closed)
                                                                          [Stivers-Sun 2013]
  PREHOL    last trading day before a scheduled NYSE holiday              [Ariel 1990; Lakonishok-Smidt 1988]
  NFP       Employment Situation release day, from the BLS scheduling rule: third Friday after the reference
            week (the Sun-Sat week containing the 12th); if that date is Jan 1-3 -> one week later; if it
            is July 3/4 (holiday) -> the Thursday before; known shutdown exceptions (1996-01, 2013-10/11,
            2025-11/12); a release on a market holiday (Good Friday) -> next trading day
                                                                          [Savor-Wilson 2013; Jones-Lamont-Lumsdaine 1998]
  NFP_ff    robustness only: first Friday of the month (the task's approximation)
  CPI       SKIPPED: www.bls.gov blocks robots that do not identify their owner (BLS pss.htm); not retried.
Instruments: SPY, QQQ (^NDX price index before 1999-03), IWM (^RUT before 2000-05), the 9 original
sector SPDRs, TLT, and the LETFs TQQQ UPRO SOXL TMF. Excess returns over the French daily RF (forward-filled
after 2026-10-30).
Periods: design 1993-02..2007, validation 2008-2026, recent 2015-2026, and post-publication (from the
publication year of the source paper). LETFs: design 2010-2016, validation 2017-2026.
Tests: (1) event-window means (in-window minus out-of-window daily mean, HAC t; per-event window return);
joint regression on all window dummies; overnight/intraday split; random-offset placebo (each event block
shifted by an independent +-5..15 trading days; CMVJ blocks by +-4..6, i.e. onto the odd weeks).
(2) Linear response: e_t = r_L - L r_U - (1-L) rf on event vs other days, for 34 LETFs in 8 families;
slope amplification (event x r_U); one-loop decomposition of multi-day windows.
(3) PRIMARY STRATEGY (single pre-registered test): windows whose SPY design-period (1993-2007)
in-minus-out HAC t > 2 with positive in-window mean are selected; hold QQQ, or TQQQ (synthetic 3x QQQ before
2010-02), on the union of the selected windows, T-bills otherwise, trading at the official closes.
Costs, one way: SPY 0.75 bp, QQQ 1 bp, TQQQ 2 bp. Evaluated on validation 2008-2026 (TQQQ actual: 2017-2026).
Secondary: each single window, the all-window union, 1-day implementation lag, placebo calendars.

POST-HOC ADDITIONS (added after the first run; labelled post hoc in the output)
  * The linear-response test first used Yahoo index prints as underlyings and found an excess proportional
    to -L on PREHOL/NFP days. This was traced to dividend timing: price index vs total return, with ex-dates
    clustering by weekday. Main spec now: ETF total returns + accrual/convexity controls; the index version
    is kept as a documented artifact.
  * FOMC night: the pre-registered overnight/intraday split showed that after 2008 the FOMC-day premium sits
    in the night before the announcement (close d-1 -> open d). Section fomc_night_posthoc() evaluates it
    as a strategy, with placebo, adjacent-night controls, breadth across ETFs, subperiods and costs.

Run: cd research/feynman_alpha && nice -n 10 timeout 1800 python3 experiments/N8_macro_calendar_currents.py
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402
from data_terms import private_figure  # noqa: E402

warnings.filterwarnings("ignore")
NAME = "N8_macro_calendar_currents"
CACHE = ROOT / "data" / "cache_N8"
CACHE.mkdir(exist_ok=True)
RES = core.RESULTS
T0 = time.time()
RNG = np.random.default_rng(20261230)
B_PLACEBO = 1000

START = "1993-02-01"
PERIODS = {"design": ("1993-02-01", "2007-12-31"), "validation": ("2008-01-01", "2026-12-31"),
           "recent": ("2015-01-01", "2026-12-31"), "full": ("1993-02-01", "2026-12-31")}
LETF_PERIODS = {"design": ("2010-01-01", "2016-12-31"), "validation": ("2017-01-01", "2026-12-31"),
                "recent": ("2015-01-01", "2026-12-31"), "full": ("2009-01-01", "2026-12-31")}
WINDOWS = ["FOMC_d0", "FOMC_dm1", "FOMC_even", "TOM", "OPEX", "PREHOL", "NFP"]
WIN_DESC = {
    "FOMC_d0": "scheduled FOMC announcement day, close d-1 -> close d (Lucca-Moench 2015; Savor-Wilson 2013)",
    "FOMC_dm1": "day before the FOMC announcement, close d-2 -> close d-1 (Lucca-Moench 2015)",
    "FOMC_even": "even weeks of FOMC cycle time, days [-1,3],[9,13],[19,23],[29,33] (Cieslak-Morse-Vissing-Jorgensen 2019)",
    "TOM": "last trading day of the month + first 3 trading days (Lakonishok-Smidt 1988; McConnell-Xu 2008)",
    "OPEX": "monthly option-expiration week, Monday..third Friday (Stivers-Sun 2013)",
    "PREHOL": "last trading day before a scheduled NYSE holiday (Ariel 1990; Lakonishok-Smidt 1988)",
    "NFP": "Employment Situation release day, BLS scheduling rule (Savor-Wilson 2013; Jones-Lamont-Lumsdaine 1998)",
    "NFP_ff": "first Friday of the month (task approximation; robustness)",
}
PUB_YEAR = {"FOMC_d0": 2015, "FOMC_dm1": 2015, "FOMC_even": 2019, "TOM": 2008, "OPEX": 2013, "PREHOL": 1990,
            "NFP": 2013, "NFP_ff": 2013}
COST_BP = {"SPY": 0.75, "QQQ": 1.0, "TQQQ": 2.0}
VARIANTS: dict[str, int] = {}


def count(family: str, n: int = 1):
    VARIANTS[family] = VARIANTS.get(family, 0) + n


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


# ============================================================================ data
def load_data():
    A = core.load("y3_daily_adjclose")
    C = core.load("y3_daily_close")
    O = core.load("y3_daily_open")
    cal = pd.DatetimeIndex(C["SPY"].dropna().index)  # NYSE trading days (SPY calendar)
    A, C, O = A.reindex(cal), C.reindex(cal), O.reindex(cal)
    A = A.where(A > 0)
    R = A.pct_change(fill_method=None)
    fac = (A / C).where(C > 0)
    RON = (O * fac) / A.shift(1) - 1
    RID = C / O - 1
    ok = lambda X: X.where((X > -0.95) & (X < 3.0))  # noqa: E731
    R, RON, RID = ok(R), ok(RON), ok(RID)
    # consistency with the project's return file
    Rp = core.load("y3_daily_ret").reindex(cal)
    chk = (R[["SPY", "QQQ", "TQQQ"]] - Rp[["SPY", "QQQ", "TQQQ"]]).abs().max().max()
    F = core.factors("d")
    rf = F["RF"].reindex(cal).ffill()
    R = R.loc[START:]
    RON, RID, rf = RON.loc[START:], RID.loc[START:], rf.loc[START:]
    cal = R.index
    # extended QQQ / IWM (index price returns before ETF inception)
    qqq = R["QQQ"].copy()
    qqq[qqq.isna() & (qqq.index < "1999-03-11")] = R["^NDX"]
    iwm = R["IWM"].copy()
    iwm[iwm.isna() & (iwm.index < "2000-05-30")] = R["^RUT"]
    R["QQQ_x"], R["IWM_x"] = qqq, iwm
    # synthetic 3x QQQ: 3 r - 2 (rf + 0.5%/yr) - 0.95%/yr fee, daily rebalanced
    syn = 3 * qqq - 2 * (rf + 0.005 / 252) - 0.0095 / 252
    R["TQQQ_syn"] = syn
    tq = R["TQQQ"].copy()
    tq[tq.isna() & (tq.index < "2010-02-12")] = syn
    R["TQQQ_x"] = tq
    info = {"calendar": [str(cal[0].date()), str(cal[-1].date()), int(len(cal))],
            "max_abs_diff_vs_y3_daily_ret": float(chk),
            "rf_last_french_date": str(F.index.max().date()),
            "qqq_vs_ndx_corr": float(R[["QQQ", "^NDX"]].dropna().corr().iloc[0, 1])}
    x = pd.concat([R["TQQQ"], syn], axis=1).dropna()
    d = x.iloc[:, 0] - x.iloc[:, 1]
    info["tqqq_minus_synthetic"] = {"mean_bp_day": float(d.mean() * 1e4), "sd_bp_day": float(d.std() * 1e4),
                                    "corr": float(x.corr().iloc[0, 1]), "n": int(len(x))}
    return cal, R, RON, RID, rf, info


# ============================================================================ calendars
def nth_weekday(y, m, wd, n):
    if n > 0:
        d = pd.Timestamp(y, m, 1)
        d = d + pd.Timedelta(days=(wd - d.dayofweek) % 7)
        return d + pd.Timedelta(weeks=n - 1)
    d = pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(0)
    return d - pd.Timedelta(days=(d.dayofweek - wd) % 7)


def easter(y):
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month = (h + l_ - 7 * m + 114) // 31
    day = ((h + l_ - 7 * m + 114) % 31) + 1
    return pd.Timestamp(y, month, day)


def observed(d):
    if d.dayofweek == 5:
        return d - pd.Timedelta(days=1)
    if d.dayofweek == 6:
        return d + pd.Timedelta(days=1)
    return d


def nyse_holidays(y):
    H = {}
    nyd = pd.Timestamp(y, 1, 1)
    if nyd.dayofweek == 6:
        H["NewYear"] = nyd + pd.Timedelta(days=1)
    elif nyd.dayofweek < 5:
        H["NewYear"] = nyd
    if y >= 1998:
        H["MLK"] = nth_weekday(y, 1, 0, 3)
    H["Presidents"] = nth_weekday(y, 2, 0, 3)
    H["GoodFriday"] = easter(y) - pd.Timedelta(days=2)
    H["Memorial"] = nth_weekday(y, 5, 0, -1)
    if y >= 2022:
        H["Juneteenth"] = observed(pd.Timestamp(y, 6, 19))
    H["July4"] = observed(pd.Timestamp(y, 7, 4))
    H["Labor"] = nth_weekday(y, 9, 0, 1)
    H["Thanksgiving"] = nth_weekday(y, 11, 3, 4)
    H["Christmas"] = observed(pd.Timestamp(y, 12, 25))
    return H


def next_trading(cal, d):
    i = cal.searchsorted(d)
    return cal[i] if i < len(cal) else None


def prev_trading(cal, d):
    i = cal.searchsorted(d) - 1
    return cal[i] if i >= 0 else None


def nfp_release_dates(cal, first_friday=False):
    """Employment Situation release dates (BLS rule) mapped to the first trading day on/after release."""
    out, notes = [], []
    exc = {(1995, 12): "1996-01-19", (2013, 9): "2013-10-22", (2013, 10): "2013-11-08",
           (2025, 9): "2025-11-20", (2025, 10): None, (2025, 11): "2025-12-16"}
    for y in range(1993, 2027):
        for m in range(1, 13):
            ry, rm = (y, m + 1) if m < 12 else (y + 1, 1)  # release month
            if first_friday:
                rel = nth_weekday(ry, rm, 4, 1)
            else:
                d12 = pd.Timestamp(y, m, 12)
                sat = d12 + pd.Timedelta(days=(5 - d12.dayofweek) % 7)
                rel = sat + pd.Timedelta(days=20)
                if rel.month == 1 and rel.day <= 3:
                    rel = rel + pd.Timedelta(days=7)
                if rel.month == 7 and rel.day in (3, 4):
                    rel = rel - pd.Timedelta(days=1)
                if (y, m) in exc:
                    if exc[(y, m)] is None:
                        notes.append(f"{y}-{m:02d} report: not released separately (2025 shutdown)")
                        continue
                    notes.append(f"{y}-{m:02d} report: exception {exc[(y, m)]} (rule gave {rel.date()})")
                    rel = pd.Timestamp(exc[(y, m)])
            if rel < cal[0] or rel > cal[-1]:
                continue
            t = next_trading(cal, rel)
            if t is None:
                continue
            if t != rel:
                notes.append(f"release {rel.date()} not a trading day -> {t.date()}")
            out.append(t)
    return pd.DatetimeIndex(sorted(set(out))), notes


def build_calendars(cal):
    """Boolean masks (Series on cal) for every pre-registered window + block ids + metadata."""
    T = len(cal)
    pos = pd.Series(np.arange(T), index=cal)
    M, meta = {}, {}
    # --- FOMC
    fo = pd.read_csv(core.CLEAN / "fomc_dates.csv", parse_dates=["date"])
    fdays = pd.DatetimeIndex(fo["date"])
    not_td = [str(d.date()) for d in fdays if d not in cal and cal[0] <= d <= cal[-1]]
    fdays = pd.DatetimeIndex([d for d in fdays if d in cal])
    fpos = np.sort(cal.get_indexer(fdays))
    d0 = np.zeros(T, bool)
    d0[fpos] = True
    dm1 = np.zeros(T, bool)
    dm1[fpos[fpos > 0] - 1] = True
    M["FOMC_d0"], M["FOMC_dm1"] = d0, dm1
    # CMVJ cycle time
    p = np.arange(T)
    j = np.searchsorted(fpos, p, side="left")
    nxt = np.where(j < len(fpos), fpos[np.minimum(j, len(fpos) - 1)], 10 ** 9)
    jp = np.searchsorted(fpos, p, side="right") - 1
    prv = np.where(jp >= 0, fpos[np.maximum(jp, 0)], -10 ** 9)
    k_next, k_prev = nxt - p, p - prv
    cyc = np.where((k_next >= 1) & (k_next <= 6), -k_next, k_prev).astype(float)
    cyc[(k_prev > 10 ** 8) & ~((k_next >= 1) & (k_next <= 6))] = np.nan
    even = np.isin(cyc, list(range(-1, 4)) + list(range(9, 14)) + list(range(19, 24)) + list(range(29, 34)))
    M["FOMC_even"] = even
    cmvj_week = np.full(T, np.nan)
    for w, (lo, hi) in {-1: (-6, -2), 0: (-1, 3), 1: (4, 8), 2: (9, 13), 3: (14, 18), 4: (19, 23), 5: (24, 28),
                        6: (29, 33)}.items():
        cmvj_week[(cyc >= lo) & (cyc <= hi)] = w
    meta["fomc"] = {"n_scheduled_in_sample": int(len(fdays)), "not_trading_days": not_td,
                    "first": str(fdays.min().date()), "last": str(fdays.max().date()),
                    "even_week_fraction_of_days_1994plus": float(even[cal >= "1994-01-01"].mean())}
    # --- TOM
    ym = cal.to_period("M")
    s = pd.Series(np.arange(T), index=cal)
    first_rank = s.groupby(ym).cumcount().values
    last_mask = s.groupby(ym).transform("max").values == np.arange(T)
    last_mask[ym == ym[-1]] = False  # final month incomplete in data (2026-12-31 missing)
    M["TOM"] = (first_rank <= 2) | last_mask
    M["TOM_first3"] = first_rank <= 2
    # --- OPEX week
    opex = np.zeros(T, bool)
    exp_days = []
    for y in range(1993, 2027):
        for m in range(1, 13):
            f3 = nth_weekday(y, m, 4, 3)
            if f3 < cal[0] or f3 > cal[-1]:
                continue
            exp = f3 if f3 in cal else prev_trading(cal, f3)
            mon = f3 - pd.Timedelta(days=4)
            opex[(cal >= mon) & (cal <= exp)] = True
            exp_days.append(exp)
    M["OPEX"] = opex
    # --- holidays / PREHOL
    hol = {}
    for y in range(1992, 2028):
        for k, v in nyse_holidays(y).items():
            hol[v] = k
    wk = pd.bdate_range(cal[0], cal[-1])
    closures = wk.difference(cal)
    sched = [d for d in closures if d in hol]
    unsched = [str(d.date()) for d in closures if d not in hol]
    rule_but_open = [str(d.date()) for d, k in hol.items() if cal[0] <= d <= cal[-1] and d in cal]
    pre = np.zeros(T, bool)
    pre_list = []
    for d in sched:
        t = prev_trading(cal, d)
        if t is not None:
            pre[cal.get_loc(t)] = True
            pre_list.append((str(t.date()), hol[d]))
    M["PREHOL"] = pre
    meta["holidays"] = {"n_scheduled_closures": len(sched), "unscheduled_closures_excluded": unsched,
                        "rule_holidays_on_which_market_traded": rule_but_open,
                        "n_prehol_days": int(pre.sum())}
    # --- NFP
    nfp, nfp_notes = nfp_release_dates(cal)
    nfpff, _ = nfp_release_dates(cal, first_friday=True)
    M["NFP"] = cal.isin(nfp)
    M["NFP_ff"] = cal.isin(nfpff)
    meta["nfp"] = {"n_rule": int(M["NFP"].sum()), "n_first_friday": int(M["NFP_ff"].sum()),
                   "n_rule_differs_from_first_friday": int((M["NFP"] != M["NFP_ff"]).sum() // 2),
                   "notes": nfp_notes[:40],
                   "dow_counts_rule": pd.Series(cal[M["NFP"]].dayofweek).value_counts().sort_index().to_dict()}
    masks = {k: pd.Series(v.astype(bool), index=cal) for k, v in M.items()}
    # block ids (contiguous runs) for per-event statistics and placebo shifts
    blocks = {}
    for k, D in masks.items():
        v = D.values
        start = v & ~np.r_[False, v[:-1]]
        bid = np.cumsum(start)
        bid = np.where(v, bid, 0)
        st = np.flatnonzero(start)
        ln = np.bincount(bid[v])[1:] if v.any() else np.array([], int)
        blocks[k] = {"bid": pd.Series(bid, index=cal), "start": st, "len": ln}
    meta["n_days"] = {k: int(v.sum()) for k, v in masks.items()}
    meta["frac_days"] = {k: float(v.mean()) for k, v in masks.items()}
    overl = {}
    for a in WINDOWS:
        overl[a] = {b: float((masks[a] & masks[b]).sum() / max(masks[a].sum(), 1)) for b in WINDOWS if b != a}
    meta["overlap_share"] = overl
    return masks, blocks, meta, pd.Series(cmvj_week, index=cal), pd.Series(cyc, index=cal)


# ============================================================================ statistics
def hac(y, X, lags=None):
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    if lags is None:
        lags = int(np.floor(4 * (len(y) / 100) ** (2 / 9)))
    return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})


def ev_stats(x, D, bid, a, b):
    s = x.loc[a:b].dropna()
    if len(s) < 100:
        return None
    d = D.reindex(s.index).fillna(False).values.astype(bool)
    nin = int(d.sum())
    if nin < 8:
        return None
    m = hac(s.values, np.column_stack([np.ones(len(s)), d.astype(float)]))
    ins, outs = s.values[d], s.values[~d]
    ev = pd.Series(ins).groupby(bid.reindex(s.index[d]).values).sum()
    n_ev = len(ev)
    strat = s.values * d
    tot = s.values.sum()
    return {"n_days": int(len(s)), "n_in": nin, "n_events": int(n_ev), "frac_in": nin / len(s),
            "in_bp": ins.mean() * 1e4, "out_bp": outs.mean() * 1e4, "diff_bp": m.params[1] * 1e4,
            "t_diff": float(m.tvalues[1]), "in_t": ins.mean() / (ins.std(ddof=1) / np.sqrt(nin)),
            "ev_mean_bp": ev.mean() * 1e4,
            "ev_t": float(ev.mean() / (ev.std(ddof=1) / np.sqrt(n_ev))) if n_ev > 2 else np.nan,
            "ev_median_bp": ev.median() * 1e4, "ev_pos_frac": float((ev > 0).mean()),
            "share_of_total_excess": float(ins.sum() / tot) if abs(tot) > 1e-9 else np.nan,
            "sr_in_only": float(strat.mean() / strat.std() * np.sqrt(252)) if strat.std() > 0 else np.nan,
            "sr_bh": float(s.mean() / s.std() * np.sqrt(252)),
            "in_sd_bp": ins.std() * 1e4, "out_sd_bp": outs.std() * 1e4}


def rnd(o, k=4):
    if isinstance(o, dict):
        return {kk: rnd(v, k) for kk, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [rnd(v, k) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else round(float(o), k)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def placebo(Xmat, cols, blk, offsets, periods, B=B_PLACEBO, period_index=None):
    """Random-offset placebo: shift every event block by an independent random offset.
    Statistic: in-window minus out-of-window mean daily excess return. Returns null draws (B x P x K)."""
    T = Xmat.shape[0]
    st, ln = blk["start"], blk["len"]
    nb = len(st)
    rep_st = np.repeat(st, ln)
    within = np.concatenate([np.arange(L) for L in ln]) if nb else np.array([], int)
    blk_idx = np.repeat(np.arange(nb), ln)
    fin = np.isfinite(Xmat)
    X0 = np.nan_to_num(Xmat)
    pmask = np.column_stack([period_index[p] for p in periods])  # T x P
    out = np.full((B, len(periods), len(cols)), np.nan)
    for bb in range(B):
        off = RNG.choice(offsets, size=nb)
        pos = rep_st + within + off[blk_idx]
        pos = pos[(pos >= 0) & (pos < T)]
        m = np.zeros(T, bool)
        m[pos] = True
        for pi in range(len(periods)):
            pm = pmask[:, pi]
            a = m & pm
            o = (~m) & pm
            na = (fin & a[:, None]).sum(0)
            no = (fin & o[:, None]).sum(0)
            mi = (X0 * a[:, None]).sum(0) / np.maximum(na, 1)
            mo = (X0 * o[:, None]).sum(0) / np.maximum(no, 1)
            out[bb, pi] = (mi - mo) * 1e4
    return out


# ============================================================================ (1) event windows
def event_windows(cal, R, RON, RID, rf, masks, blocks):
    res = {}
    inst = {"SPY": R["SPY"], "QQQ": R["QQQ_x"], "IWM": R["IWM_x"], "TLT": R["TLT"]}
    for s in ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]:
        inst[s] = R[s]
    letf = {"TQQQ": R["TQQQ"], "UPRO": R["UPRO"], "SOXL": R["SOXL"], "TMF": R["TMF"]}
    wins = WINDOWS + ["NFP_ff"]
    for w in wins:
        res[w] = {}
        per = dict(PERIODS)
        per["post_pub"] = (f"{PUB_YEAR[w]}-01-01", "2026-12-31")
        per["v2008_2014"] = ("2008-01-01", "2014-12-31")
        for name, r in inst.items():
            x = (r - rf).dropna()
            res[w][name] = {p: ev_stats(x, masks[w], blocks[w]["bid"], a, b) for p, (a, b) in per.items()}
            count("event_window_tests")
        lper = dict(LETF_PERIODS)
        for name, r in letf.items():
            x = (r - rf).dropna()
            res[w][name] = {p: ev_stats(x, masks[w], blocks[w]["bid"], a, b) for p, (a, b) in lper.items()}
            count("event_window_tests")
    # overnight / intraday decomposition (SPY, QQQ)
    dec = {}
    for w in WINDOWS:
        dec[w] = {}
        for name in ["SPY", "QQQ"]:
            dec[w][name] = {}
            for comp, X in [("overnight", RON[name]), ("intraday", RID[name])]:
                x = X.dropna()
                dec[w][name][comp] = {p: ev_stats(x, masks[w], blocks[w]["bid"], a, b)
                                      for p, (a, b) in PERIODS.items() if p != "full"}
                count("overnight_intraday_tests")
    # joint regression of daily excess returns on all window dummies
    joint = {}
    Dm = pd.DataFrame({w: masks[w].astype(float) for w in WINDOWS})
    for name, r, pers in [("SPY", R["SPY"], PERIODS), ("QQQ", R["QQQ_x"], PERIODS), ("TQQQ", R["TQQQ"], LETF_PERIODS)]:
        joint[name] = {}
        x = (r - rf).dropna()
        for p, (a, b) in pers.items():
            xs = x.loc[a:b]
            X = np.column_stack([np.ones(len(xs)), Dm.reindex(xs.index).values])
            m = hac(xs.values, X)
            joint[name][p] = {"const_bp": m.params[0] * 1e4, "n": int(len(xs)),
                              **{w: {"b_bp": m.params[i + 1] * 1e4, "t": float(m.tvalues[i + 1])}
                                 for i, w in enumerate(WINDOWS)}}
    return res, dec, joint


def sector_sml(cal, R, rf, masks):
    """'Tale of two days' (Savor-Wilson 2014): cross-sectional slope of sector in-window mean excess return on
    sector beta (betas from out-of-window days in the same period)."""
    secs = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
    out = {}
    mkt = (R["SPY"] - rf)
    for w in WINDOWS:
        out[w] = {}
        for p, (a, b) in [("design", ("1999-01-01", "2007-12-31")), ("validation", PERIODS["validation"]),
                          ("recent", PERIODS["recent"])]:
            X = R[secs].loc[a:b].sub(rf.loc[a:b], axis=0).dropna()
            mk = mkt.reindex(X.index)
            d = masks[w].reindex(X.index).values
            betas = np.array([np.polyfit(mk.values[~d], X[s].values[~d], 1)[0] for s in secs])
            inm = X.values[d].mean(0) * 1e4
            outm = X.values[~d].mean(0) * 1e4
            Z = sm.add_constant(betas)
            fi = sm.OLS(inm, Z).fit()
            fo = sm.OLS(outm, Z).fit()
            out[w][p] = {"slope_in_bp": fi.params[1], "t_slope_in": float(fi.tvalues[1]), "icpt_in_bp": fi.params[0],
                         "slope_out_bp": fo.params[1], "t_slope_out": float(fo.tvalues[1]),
                         "mkt_in_bp": float(mk.values[d].mean() * 1e4), "mkt_out_bp": float(mk.values[~d].mean() * 1e4),
                         "betas": dict(zip(secs, np.round(betas, 3).tolist())),
                         "sector_in_bp": dict(zip(secs, np.round(inm, 2).tolist()))}
            count("sml_tests")
    return out


def run_placebos(cal, R, rf, masks, blocks):
    cols = ["SPY", "QQQ", "IWM", "TLT"]
    X = pd.DataFrame({"SPY": R["SPY"], "QQQ": R["QQQ_x"], "IWM": R["IWM_x"], "TLT": R["TLT"]}).sub(rf, axis=0)
    Xm = X.values
    pidx = {p: ((cal >= a) & (cal <= b)) for p, (a, b) in PERIODS.items()}
    pers = ["design", "validation", "recent"]
    res = {}
    for w in WINDOWS:
        offs = np.r_[np.arange(-6, -3), np.arange(4, 7)] if w == "FOMC_even" else np.r_[np.arange(-15, -4), np.arange(5, 16)]
        null = placebo(Xm, cols, blocks[w], offs, pers, period_index=pidx)
        res[w] = {}
        for pi, p in enumerate(pers):
            a, b = PERIODS[p]
            res[w][p] = {}
            for ci, c in enumerate(cols):
                x = X[c].loc[a:b].dropna()
                d = masks[w].reindex(x.index).values
                act = (x.values[d].mean() - x.values[~d].mean()) * 1e4
                nl = null[:, pi, ci]
                nl = nl[np.isfinite(nl)]
                res[w][p][c] = {"actual_diff_bp": act, "null_mean_bp": float(nl.mean()), "null_sd_bp": float(nl.std()),
                                "p_one_sided": float((1 + (nl >= act).sum()) / (1 + len(nl))),
                                "z": float((act - nl.mean()) / nl.std()) if nl.std() > 0 else np.nan}
        log("placebo", w, {p: round(res[w][p]["SPY"]["p_one_sided"], 3) for p in pers})
    return res


# ============================================================================ (2) linear response
# Underlyings are the ETFs' TOTAL returns at the official close. LETF swaps pay total return, so a price
# index is the wrong benchmark: Yahoo's index prints omit dividends, whose ex-dates cluster by weekday
# (ETF minus index: Monday +0.8..2.1 bp, Friday -0.2..-0.7 bp). The first version of this script used the
# index prints and produced a spurious PREHOL/NFP 'excess' proportional to -L. It is kept as a documented
# robustness run (INDEX_FAMILIES).
FAMILIES = {
    "QQQ": ("QQQ", {"TQQQ": 3, "QLD": 2, "PSQ": -1, "QID": -2, "SQQQ": -3}),
    "SPY": ("SPY", {"UPRO": 3, "SPXL": 3, "SSO": 2, "SH": -1, "SDS": -2, "SPXU": -3, "SPXS": -3}),
    "IWM": ("IWM", {"TNA": 3, "UWM": 2, "RWM": -1, "TWM": -2, "TZA": -3}),
    "DIA": ("DIA", {"UDOW": 3, "DDM": 2, "DXD": -2, "SDOW": -3}),
    "SOXX": ("SOXX", {"SOXL": 3, "SOXS": -3}),
    "TLT": ("TLT", {"TMF": 3, "UBT": 2, "TBT": -2, "TMV": -3}),
    "XLF": ("XLF", {"FAS": 3, "UYG": 2, "SKF": -2, "FAZ": -3}),
    "XLK": ("XLK", {"TECL": 3, "ROM": 2, "TECS": -3}),
}
INDEX_FAMILIES = {"^NDX": FAMILIES["QQQ"][1], "^GSPC": FAMILIES["SPY"][1], "^RUT": FAMILIES["IWM"][1],
                  "^DJI": FAMILIES["DIA"][1]}


def calendar_gaps(cal, rf):
    cs = cal.to_series()
    nxt = cs.shift(-1)
    nxt.iloc[-1] = cal[-1] + pd.Timedelta(days=1)
    prv = cs.shift(1)
    prv.iloc[0] = cal[0] - pd.Timedelta(days=1)
    xf = (nxt - cs).dt.days - 1  # extra calendar days booked if accruals are forward-looking (Friday: 2)
    xb = (cs - prv).dt.days - 1  # extra calendar days since the previous session (Monday: 2)
    return pd.DataFrame({"xf": xf, "xb": xb, "xf_rf": xf * rf * 252, "xb_rf": xb * rf * 252}, index=cal)


def linear_response(cal, R, rf, masks):
    """e_t = r_L - L r_U - (1-L) rf. Specs: raw (event dummy only); controlled (adds u, u^2 and calendar-gap
    accrual terms xf, xb, xf*rf, xb*rf); slope amplification (event x u). Main spec: ETF total-return
    underlyings. Robustness: Yahoo index prints (documents the dividend-timing artifact)."""
    from scipy.stats import norm
    gaps = calendar_gaps(cal, rf)
    rows, per_prod = [], {}
    runs = [("etf", fam, und, prods) for fam, (und, prods) in FAMILIES.items()]
    runs += [("index", und, und, prods) for und, prods in INDEX_FAMILIES.items()]
    for spec, fam, und, prods in runs:
        u = R[und]
        for t, L in prods.items():
            df = pd.concat([R[t].rename("r"), u.rename("u"), rf.rename("rf"), gaps], axis=1).dropna()
            df = df.loc["2009-01-01":]  # skip the first weeks of 2008-launched funds (2008 crash, odd prints)
            e = df["r"] - L * df["u"] - (1 - L) * df["rf"]
            lo, hi = e.quantile([0.005, 0.995])
            ew = e.clip(lo, hi)
            if spec == "etf":
                Xc0 = np.column_stack([np.ones(len(df)), df["u"], df["u"] ** 2, df[["xf", "xf_rf", "xb", "xb_rf"]].values])
                mb = hac(ew.values, Xc0)
                per_prod[t] = {"family": fam, "L": L, "n": int(len(e)), "e_mean_bp_all": e.mean() * 1e4,
                               "e_sd_bp": e.std() * 1e4, "n_abs_dev_gt_5pct": int(((e - e.median()).abs() > 0.05).sum()),
                               "implied_annual_drag_pct": e.mean() * 252 * 100,
                               "beta_minus_L": float(mb.params[1]), "t_beta_minus_L": float(mb.tvalues[1]),
                               "convexity_u2": float(mb.params[2]), "t_convexity": float(mb.tvalues[2]),
                               "xf_bp": float(mb.params[3] * 1e4), "t_xf": float(mb.tvalues[3])}
            for w in WINDOWS:
                d = masks[w].reindex(df.index).values.astype(float)
                m1 = hac(ew.values, np.column_stack([np.ones(len(ew)), d]))
                row = {"spec": spec, "family": fam, "prod": t, "L": L, "window": w, "n_event": int(d.sum()),
                       "g_bp_raw": m1.params[1] * 1e4, "t_g_raw": float(m1.tvalues[1])}
                count("linear_response_tests")
                if spec == "etf":
                    mc = hac(ew.values, np.column_stack([Xc0, d]))
                    y = (df["r"] - (1 - L) * df["rf"]).values
                    m2 = hac(y, np.column_stack([np.ones(len(df)), df["u"].values, d, d * df["u"].values]))
                    row.update({"g_bp_ctrl": mc.params[-1] * 1e4, "t_g_ctrl": float(mc.tvalues[-1]),
                                "b": m2.params[1], "h": m2.params[3], "t_h": float(m2.tvalues[3]),
                                "h_over_L": m2.params[3] / L})
                    count("linear_response_tests", 2)
                rows.append(row)
    LR = pd.DataFrame(rows)
    summ = {}
    E = LR[LR.spec == "etf"]
    for w in WINDOWS:
        x = E[E.window == w]
        summ[w] = {"n_products": int(len(x)),
                   "n_abs_t_raw_gt2": int((x.t_g_raw.abs() > 2).sum()), "n_abs_t_ctrl_gt2": int((x.t_g_ctrl.abs() > 2).sum()),
                   "max_abs_t_ctrl": float(x.t_g_ctrl.abs().max()), "mean_g_ctrl_bp": float(x.g_bp_ctrl.mean()),
                   "mean_g_ctrl_bp_L_pos": float(x[x.L > 0].g_bp_ctrl.mean()),
                   "mean_g_ctrl_bp_L_neg": float(x[x.L < 0].g_bp_ctrl.mean()),
                   "slope_g_ctrl_on_L_bp": float(np.polyfit(x.L.values, x.g_bp_ctrl.values, 1)[0]),
                   "n_abs_t_h_gt2": int((x.t_h.abs() > 2).sum()), "max_abs_t_h": float(x.t_h.abs().max()),
                   "median_h_over_L": float(x.h_over_L.median())}

    def tally(t):
        t = np.abs(np.asarray(t, float))
        return {"n_tests": int(len(t)), "n_abs_t_gt2": int((t > 2).sum()), "expected_gt2_under_null": round(0.0455 * len(t), 1),
                "n_abs_t_gt3": int((t > 3).sum()), "max_abs_t": float(t.max()),
                "bonferroni_p_of_max": float(min(1.0, len(t) * 2 * (1 - norm.cdf(t.max()))))}
    I = LR[LR.spec == "index"]
    summ["_all"] = {"etf_raw": tally(E.t_g_raw), "etf_controlled": tally(E.t_g_ctrl), "etf_slope_h": tally(E.t_h),
                    "index_prints_raw_ARTIFACT": tally(I.t_g_raw),
                    "index_prints_raw_PREHOL_NFP_mean_g_bp_by_sign": {
                        "L_pos": float(I[I.window.isin(["PREHOL", "NFP"]) & (I.L > 0)].g_bp_raw.mean()),
                        "L_neg": float(I[I.window.isin(["PREHOL", "NFP"]) & (I.L < 0)].g_bp_raw.mean())},
                    "note": "products within a family share the underlying's closing noise: tests are not independent"}
    return LR, per_prod, summ


def closing_response(cal, R, rf):
    """Side check: is the LETF closing response sub-linear, and does it catch up the next day?
    e_t = a + c u_t + c1 u_{t-1} + phi e_{t-1}."""
    out = {}
    for t, u, L in [("TQQQ", "QQQ", 3), ("SQQQ", "QQQ", -3), ("UPRO", "SPY", 3), ("SPXU", "SPY", -3),
                    ("TNA", "IWM", 3), ("SOXL", "SOXX", 3)]:
        df = pd.concat([R[t].rename("r"), R[u].rename("u"), rf.rename("rf")], axis=1).dropna().loc["2010-03-01":]
        e = df["r"] - L * df["u"] - (1 - L) * df["rf"]
        X = pd.DataFrame({"c": 1.0, "u": df["u"], "u_lag": df["u"].shift(1), "e_lag": e.shift(1)}).dropna()
        m = hac(e.reindex(X.index).values, X.values)
        out[t] = {"L": L, "c_u": float(m.params[1]), "t_u": float(m.tvalues[1]), "c_u_lag": float(m.params[2]),
                  "t_u_lag": float(m.tvalues[2]), "phi_e_lag": float(m.params[3]), "t_phi": float(m.tvalues[3]),
                  "effective_beta": float(L + m.params[1])}
        count("closing_response_side_check")
    return out


def loop_decomposition(cal, R, rf, masks, blocks):
    """Multi-day windows: realised LETF window log return = tree (L x underlying window log return) + carry
    ((1-L) sum rf) + one-loop (-L(L-1)/2 sum u^2) + higher loops + tracking residual."""
    out = {}
    prods = [("TQQQ", "QQQ", 3), ("SQQQ", "QQQ", -3), ("UPRO", "SPY", 3), ("SPXU", "SPY", -3),
             ("SOXL", "SOXX", 3), ("TMF", "TLT", 3)]
    for w in ["TOM", "OPEX", "FOMC_even", "FOMC_d0", "NFP"]:
        out[w] = {}
        bid = blocks[w]["bid"]
        for t, und, L in prods:
            df = pd.concat([R[t].rename("r"), R[und].rename("u"), rf.rename("rf"), bid.rename("bid")], axis=1).dropna()
            df = df.loc["2010-03-01":]
            df["lr"] = np.log1p(df["r"])
            df["lu"] = np.log1p(df["u"])
            df["u2"] = df["u"] ** 2
            df["exact"] = np.log1p(L * df["u"] + (1 - L) * df["rf"])
            g = df[df.bid > 0].groupby("bid").agg(lr=("lr", "sum"), lu=("lu", "sum"), u2=("u2", "sum"),
                                                  rf=("rf", "sum"), exact=("exact", "sum"), n=("r", "size"))
            tree = L * g.lu
            carry = (1 - L) * g.rf
            loop1 = -L * (L - 1) / 2 * g.u2
            resid = g.lr - g.exact
            higher = g.exact - tree - carry - loop1
            dev = g.lr - tree - carry
            sl = np.polyfit(loop1.values, dev.values, 1)[0] if len(g) > 10 else np.nan
            out[w][t] = {"n_blocks": int(len(g)), "days_per_block": float(g.n.mean()),
                         "tree_bp": float(tree.mean() * 1e4), "carry_bp": float(carry.mean() * 1e4),
                         "one_loop_bp": float(loop1.mean() * 1e4), "higher_loops_bp": float(higher.mean() * 1e4),
                         "tracking_resid_bp": float(resid.mean() * 1e4),
                         "tracking_resid_t": float(resid.mean() / (resid.std(ddof=1) / np.sqrt(len(resid)))),
                         "slope_dev_on_one_loop": float(sl),
                         "corr_dev_one_loop": float(np.corrcoef(loop1.values, dev.values)[0, 1])}
    # all-days one-loop per day, event vs non-event (variance is what sets the drag)
    var = {}
    u = R["QQQ"].loc["2010-03-01":].dropna()
    for w in WINDOWS:
        d = masks[w].reindex(u.index).values
        var[w] = {"loop_bp_per_day_L3_event": float(-3 * (u.values[d] ** 2).mean() * 1e4),
                  "loop_bp_per_day_L3_other": float(-3 * (u.values[~d] ** 2).mean() * 1e4)}
    out["_qqq_loop_per_day"] = var
    return out


# ============================================================================ (3) strategies
def tstrat(r, rf, D, cost_bp, lag=0):
    df = pd.concat([r.rename("r"), rf.rename("rf")], axis=1).dropna()
    d = D.reindex(df.index).fillna(False).astype(float)
    if lag:
        d = D.astype(float).shift(lag).reindex(df.index).fillna(0.0)
    pos = d.values
    trade = np.abs(np.diff(np.r_[0.0, pos]))
    gross = pos * df["r"].values + (1 - pos) * df["rf"].values
    net = gross - trade * cost_bp / 1e4
    idx = df.index
    return (pd.Series(gross - df["rf"].values, idx), pd.Series(net - df["rf"].values, idx),
            pd.Series(trade, idx), pd.Series(pos, idx), df["r"] - df["rf"], df["rf"])


def tperf(gx, nx, tr, pos, ax, rf, a, b, base=None, first3=None):
    g, n, t, p, x, f = (s.loc[a:b] for s in (gx, nx, tr, pos, ax, rf))
    if len(g) < 100:
        return None
    ppy = 252
    out = {"start": str(g.index[0].date()), "end": str(g.index[-1].date()), "n": int(len(g)),
           "frac_in": float(p.mean()), "mean_ann_gross": g.mean() * ppy, "mean_ann_net": n.mean() * ppy,
           "vol_ann": n.std() * np.sqrt(ppy),
           "sr_gross": g.mean() / g.std() * np.sqrt(ppy), "sr_net": n.mean() / n.std() * np.sqrt(ppy),
           "t_nw_net": core.nw_tstat(n), "t_nw_gross": core.nw_tstat(g),
           "turnover_per_day": float(t.mean()), "trades_per_year": float(t.sum() / len(t) * ppy)}
    tot = (1 + n + f).cumprod()
    out["cagr_net"] = float(tot.iloc[-1] ** (ppy / len(tot)) - 1)
    out["max_dd_net"] = float((tot / tot.cummax() - 1).min())
    out["be_bps_mean"] = float(g.mean() / t.mean() * 1e4) if t.mean() > 0 else np.nan
    m = hac(g.values, np.column_stack([np.ones(len(g)), x.values]))
    out["alpha_vs_asset_ann_gross"] = m.params[0] * ppy
    out["alpha_vs_asset_t_gross"] = float(m.tvalues[0])
    out["beta_vs_asset"] = float(m.params[1])
    out["be_bps_alpha"] = float(m.params[0] / t.mean() * 1e4) if t.mean() > 0 else np.nan
    mn = hac(n.values, np.column_stack([np.ones(len(n)), x.values]))
    out["alpha_vs_asset_ann_net"] = mn.params[0] * ppy
    out["alpha_vs_asset_t_net"] = float(mn.tvalues[0])
    ff = core.factor_alpha(n, "d")
    out["ff_alpha_ann_net"] = ff.get("alpha_ann")
    out["ff_alpha_t_net"] = ff.get("alpha_t")
    if base is not None:
        bs = base.reindex(n.index).fillna(0.0)
        mi = hac(n.values, np.column_stack([np.ones(len(n)), x.values, bs.values]))
        out["incr_alpha_ann_vs_asset_TOM"] = mi.params[0] * ppy
        out["incr_alpha_t_vs_asset_TOM"] = float(mi.tvalues[0])
    out["bh_sr"] = x.mean() / x.std() * np.sqrt(ppy)
    bhm = (1 + out["frac_in"] * x + f).cumprod()
    out["bh_matched_cagr"] = float(bhm.iloc[-1] ** (ppy / len(bhm)) - 1)
    bhf = (1 + x + f).cumprod()
    out["bh_full_cagr"] = float(bhf.iloc[-1] ** (ppy / len(bhf)) - 1)
    out["bh_full_max_dd"] = float((bhf / bhf.cummax() - 1).min())
    if first3 is not None:
        f3 = first3.reindex(g.index).fillna(False).values
        out["share_gross_excess_first3_days_of_month"] = float(g.values[f3].sum() / g.values.sum()) if g.sum() != 0 else np.nan
    return out


def strategies(cal, R, rf, masks, blocks, sel_windows):
    assets = {"SPY": (R["SPY"], COST_BP["SPY"]), "QQQ": (R["QQQ_x"], COST_BP["QQQ"]),
              "TQQQ": (R["TQQQ_x"], COST_BP["TQQQ"])}
    U = lambda ws: np.logical_or.reduce([masks[w].values for w in ws]) if ws else np.zeros(len(cal), bool)  # noqa: E731
    specs = {"PRIMARY_selected_union": sel_windows, "ALL7_union": WINDOWS, "FOMC_2d_union": ["FOMC_dm1", "FOMC_d0"]}
    for w in WINDOWS:
        specs[f"single_{w}"] = [w]
    out, series = {}, {}
    tom_ex = {}
    for an, (r, c) in assets.items():
        g, n, t, p, x, f = tstrat(r, rf, masks["TOM"], c)
        tom_ex[an] = n
    for sname, ws in specs.items():
        D = pd.Series(U(ws), index=cal)
        out[sname] = {"windows": ws, "frac_days": float(D.mean())}
        for an, (r, c) in assets.items():
            g, n, t, p, x, f = tstrat(r, rf, D, c)
            base = None if ws == ["TOM"] else tom_ex[an]
            pers = dict(PERIODS)
            if an == "TQQQ":
                pers.update({"letf_design_2010_2016": LETF_PERIODS["design"], "letf_validation_2017_2026": LETF_PERIODS["validation"]})
            if sname.startswith("PRIMARY"):
                pers.update({"sub_1999_2007": ("1999-03-11", "2007-12-31"), "sub_2008_2014": ("2008-01-01", "2014-12-31"),
                             "sub_2015_2020": ("2015-01-01", "2020-12-31"), "sub_2021_2026": ("2021-01-01", "2026-12-31")})
            out[sname][an] = {pp: tperf(g, n, t, p, x, f, a, b, base=base, first3=masks["TOM_first3"])
                              for pp, (a, b) in pers.items()}
            count("strategy_variants")
            series[(sname, an)] = (g, n, x, f, p)
            if sname.startswith("PRIMARY"):
                g1, n1, t1, p1, x1, f1 = tstrat(r, rf, D, c, lag=1)
                out[sname][an + "_lag1"] = {pp: tperf(g1, n1, t1, p1, x1, f1, a, b) for pp, (a, b) in PERIODS.items()}
                count("strategy_variants")
                # cost sensitivity: 2x cost
                g2, n2, t2, p2, x2, f2 = tstrat(r, rf, D, 2 * c)
                out[sname][an + "_2xcost"] = {pp: tperf(g2, n2, t2, p2, x2, f2, a, b) for pp, (a, b) in
                                              [("validation", PERIODS["validation"]), ("recent", PERIODS["recent"])]}
    return out, series


def growth_vs_leverage(cal, R, rf, masks, windows_sets):
    """Descriptive one-loop illustration. Log growth of a daily-rebalanced L x QQQ (synthetic: L r - (L-1)(rf+0.5%/yr),
    no fee) held only inside the window, versus held every day. Tree level is L*mu; the loop is -L^2 sigma^2/2.
    Kelly L* = mu/sigma^2 is computed separately for window days and for all days."""
    q = R["QQQ_x"]
    out = {}
    for name, ws in windows_sets.items():
        D = pd.Series(np.logical_or.reduce([masks[w].values for w in ws]), index=cal)
        out[name] = {}
        for p in ["design", "validation", "recent"]:
            a, b = PERIODS[p]
            df = pd.concat([q.rename("q"), rf.rename("rf"), D.rename("d")], axis=1).loc[a:b].dropna()
            x = df["q"] - df["rf"]
            d = df["d"].values.astype(bool)
            o = {"kelly_L_window": float(x[d].mean() / x[d].var()), "kelly_L_all_days": float(x.mean() / x.var()),
                 "window_mu_bp": float(x[d].mean() * 1e4), "window_sd_bp": float(x[d].std() * 1e4),
                 "all_mu_bp": float(x.mean() * 1e4), "all_sd_bp": float(x.std() * 1e4)}
            for L in [1, 2, 3, 4]:
                rl = L * df["q"] - (L - 1) * (df["rf"] + 0.005 / 252)
                ev = np.where(d, rl, df["rf"])
                o[f"cagr_window_L{L}"] = float(np.exp(np.log1p(ev).mean() * 252) - 1)
                o[f"cagr_bh_L{L}"] = float(np.exp(np.log1p(rl).mean() * 252) - 1)
            out[name][p] = o
    count("growth_vs_leverage_descriptive")
    return out


def strategy_placebo(cal, R, rf, masks, blocks, sel_windows, B=500):
    """Shift every block of every selected window by an independent random offset; recompute the QQQ and
    TQQQ union strategy Sharpe (net)."""
    T = len(cal)
    res = {}
    for an, r, c in [("QQQ", R["QQQ_x"], COST_BP["QQQ"]), ("TQQQ", R["TQQQ_x"], COST_BP["TQQQ"])]:
        df = pd.concat([r.rename("r"), rf.rename("rf")], axis=1).reindex(cal)
        rv, fv = df["r"].values, df["rf"].values
        ok = np.isfinite(rv) & np.isfinite(fv)
        per = {p: ((cal >= a) & (cal <= b)) & ok for p, (a, b) in PERIODS.items() if p in ("design", "validation", "recent")}

        def sr_of(mask):
            pos = mask.astype(float)
            trade = np.abs(np.diff(np.r_[0.0, pos]))
            nx = pos * np.nan_to_num(rv - fv) - trade * c / 1e4
            o = {}
            for p, pm in per.items():
                z = nx[pm]
                o[p] = z.mean() / z.std() * np.sqrt(252)
            return o
        actual_mask = np.logical_or.reduce([masks[w].values for w in sel_windows])
        act = sr_of(actual_mask)
        draws = {p: [] for p in per}
        for _ in range(B):
            m = np.zeros(T, bool)
            for w in sel_windows:
                blk = blocks[w]
                offs = np.r_[np.arange(-6, -3), np.arange(4, 7)] if w == "FOMC_even" else np.r_[np.arange(-15, -4), np.arange(5, 16)]
                off = RNG.choice(offs, size=len(blk["start"]))
                pos = np.repeat(blk["start"] + off, blk["len"]) + np.concatenate([np.arange(L) for L in blk["len"]])
                pos = pos[(pos >= 0) & (pos < T)]
                m[pos] = True
            o = sr_of(m)
            for p in per:
                draws[p].append(o[p])
        res[an] = {p: {"actual_sr_net": act[p], "null_mean": float(np.mean(draws[p])), "null_sd": float(np.std(draws[p])),
                       "p_one_sided": float((1 + np.sum(np.array(draws[p]) >= act[p])) / (1 + B))} for p in per}
        res[an]["_draws_validation"] = np.round(np.array(draws["validation"]), 4).tolist()
    return res


# ============================================================================ POST HOC: the FOMC night
def fomc_night_posthoc(cal, R, RON, rf, masks):
    """POST HOC. Overnight return close(d-1) -> open(d) before scheduled FOMC announcements; buy at the closing
    auction of d-1 and sell at the opening auction of d (one-way cost each). Controls: the night before d-1 and
    the night after d. The strategy forgoes RF on day d (conservative) and holds T-bills (excess 0) otherwise."""
    pos = np.flatnonzero(masks["FOMC_d0"].values)

    def mk(shift):
        m = np.zeros(len(cal), bool)
        q = pos + shift
        m[q[(q >= 0) & (q < len(cal))]] = True
        return pd.Series(m, index=cal)
    nights = {"night_before_dm1": mk(-1), "night_before_d0": mk(0), "night_after_d0": mk(1)}
    pers = {"1994_2007": ("1994-01-01", "2007-12-31"), "2008_2014": ("2008-01-01", "2014-12-31"),
            "2015_2026": ("2015-01-01", "2026-12-31"), "2019_2026": ("2019-01-01", "2026-12-31"),
            "2008_2026": ("2008-01-01", "2026-12-31")}
    on = RON.copy()
    on["TQQQ_syn"] = 3 * RON["QQQ"]  # overnight exposure of a 3x fund is fixed at the prior close
    tq = on["TQQQ"].copy()
    tq[tq.isna() & (tq.index < "2010-02-12")] = on["TQQQ_syn"]
    on["TQQQ_x"] = tq
    breadth = {}
    for t in ["SPY", "QQQ", "IWM", "DIA", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "TLT",
              "TQQQ", "UPRO", "SOXL", "TMF"]:
        breadth[t] = {}
        for nm, m in nights.items():
            breadth[t][nm] = {}
            for pp, (a, b) in pers.items():
                x = on[t].loc[a:b].dropna()
                d = m.reindex(x.index).values
                if d.sum() < 8:
                    continue
                mm = hac(x.values, np.column_stack([np.ones(len(x)), d.astype(float)]), lags=5)
                breadth[t][nm][pp] = {"diff_bp": mm.params[1] * 1e4, "t": float(mm.tvalues[1]), "n": int(d.sum()),
                                      "night_mean_bp": float(x.values[d].mean() * 1e4)}
            count("fomc_night_posthoc_tests")
    # QQQ per-year profile
    x = on["QQQ"][masks["FOMC_d0"]].loc["2008":].dropna()
    prof = {"by_year_bp": (x.groupby(x.index.year).mean() * 1e4).round(1).to_dict(),
            "years_positive_frac": float((x.groupby(x.index.year).mean() > 0).mean()),
            "event_median_bp": float(x.median() * 1e4), "events_positive_frac": float((x > 0).mean()),
            "top5_share_of_total": float(x.sort_values(ascending=False).head(5).sum() / x.sum()), "n": int(len(x))}
    # strategy
    strat = {}
    for an, c in [("QQQ", 1.0), ("TQQQ_x", 2.0), ("SPY", 0.75)]:
        strat[an] = {}
        for lag_name, m in [("night_before_d0", nights["night_before_d0"]), ("lag_night_before_dm1", nights["night_before_dm1"])]:
            df = pd.concat([on[an].rename("on"), rf.rename("rf"), m.rename("d"),
                            (R[an] - rf).rename("asset_ex")], axis=1).dropna()
            d = df["d"].values
            ex = np.where(d, df["on"].values - df["rf"].values, 0.0)
            tr = np.where(d, 2.0, 0.0)  # buy at close d-1 + sell at open d
            gross = pd.Series(ex, df.index)
            res = {}
            for cm in [1.0, 2.0]:
                net = pd.Series(ex - tr * c * cm / 1e4, df.index)
                for pp, (a, b) in pers.items():
                    g, n_, ax, dd = gross.loc[a:b], net.loc[a:b], df["asset_ex"].loc[a:b], d[(df.index >= a) & (df.index <= b)]
                    if len(g) < 200 or dd.sum() < 8:
                        continue
                    ev_g, ev_n = g.values[dd], n_.values[dd]
                    o = {"n_events": int(dd.sum()), "event_mean_gross_bp": ev_g.mean() * 1e4, "event_mean_net_bp": ev_n.mean() * 1e4,
                         "event_t": float(ev_g.mean() / (ev_g.std(ddof=1) / np.sqrt(len(ev_g)))),
                         "event_sd_bp": ev_g.std() * 1e4,
                         "sr_gross": float(g.mean() / g.std() * np.sqrt(252)), "sr_net": float(n_.mean() / n_.std() * np.sqrt(252)),
                         "t_nw_net": core.nw_tstat(n_), "mean_ann_net_pct": float(n_.mean() * 252 * 100),
                         "be_bps_one_way": float(ev_g.mean() / 2 * 1e4), "turnover_per_day": float(tr[(df.index >= a) & (df.index <= b)].mean())}
                    cum = (1 + n_).cumprod()
                    o["max_dd_net"] = float((cum / cum.cummax() - 1).min())
                    mm = hac(n_.values, np.column_stack([np.ones(len(n_)), ax.values]))
                    o["alpha_vs_asset_ann_pct"] = float(mm.params[0] * 252 * 100)
                    o["alpha_vs_asset_t"] = float(mm.tvalues[0])
                    ff = core.factor_alpha(n_, "d")
                    o["ff_alpha_ann_pct"] = None if ff.get("alpha_ann") is None else float(ff["alpha_ann"] * 100)
                    o["ff_alpha_t"] = ff.get("alpha_t")
                    res[f"{pp}_cost{int(cm)}x"] = o
            strat[an][lag_name] = res
            count("fomc_night_posthoc_strategy")
    # random-offset placebo for the mean overnight excess return on FOMC nights (QQQ, SPY)
    plc = {}
    T = len(cal)
    offs = np.r_[np.arange(-15, -4), np.arange(5, 16)]
    for t in ["QQQ", "SPY"]:
        xo = (on[t] - rf).reindex(cal).values
        plc[t] = {}
        for pp, (a, b) in [("2008_2026", pers["2008_2026"]), ("2015_2026", pers["2015_2026"]), ("1994_2007", pers["1994_2007"])]:
            pm = (cal >= a) & (cal <= b) & np.isfinite(xo)
            act = np.nanmean(xo[pos[pm[pos]]]) * 1e4
            null = []
            for _ in range(2000):
                q = pos + RNG.choice(offs, size=len(pos))
                q = q[(q >= 0) & (q < T)]
                q = q[pm[q]]
                null.append(np.nanmean(xo[q]) * 1e4)
            null = np.array(null)
            plc[t][pp] = {"actual_bp": float(act), "null_mean_bp": float(null.mean()), "null_sd_bp": float(null.std()),
                          "p_one_sided": float((1 + (null >= act).sum()) / (1 + len(null)))}
    # robustness, added after the first post-hoc run (counted): (i) full sample, (ii) incremental alpha over the
    # asset AND the close-to-close FOMC-day strategy (the Lucca-Moench baseline), (iii) add the cancelled scheduled
    # 2020-03-18 meeting. Its night was NOT tradable ex ante: on Sunday 2020-03-15 the Fed announced that the
    # emergency meeting replaced the 17-18 March meeting, so at the 03-17 close there was no announcement ahead.
    rob = {}
    m_c = nights["night_before_d0"].copy()
    m_c.loc[m_c.index == pd.Timestamp("2020-03-18")] = True
    for an, c in [("QQQ", 1.0), ("TQQQ_x", 2.0), ("SPY", 0.75)]:
        rob[an] = {}
        df = pd.concat([on[an].rename("on"), rf.rename("rf"), nights["night_before_d0"].rename("d"), m_c.rename("dc"),
                        (R[an] - rf).rename("asset_ex")], axis=1).dropna()
        d, dc = df["d"].values.astype(bool), df["dc"].values.astype(bool)
        net = pd.Series(np.where(d, df["on"].values - df["rf"].values - 2 * c / 1e4, 0.0), df.index)
        gro = pd.Series(np.where(d, df["on"].values - df["rf"].values, 0.0), df.index)
        cc = pd.Series(np.where(d, df["asset_ex"].values, 0.0), df.index)   # close(d-1) -> close(d) on FOMC days
        netc = pd.Series(np.where(dc, df["on"].values - df["rf"].values - 2 * c / 1e4, 0.0), df.index)
        for pp, (a, b) in [("full", ("1994-01-01", "2026-12-31")), ("2008_2026", pers["2008_2026"]),
                           ("2015_2026", pers["2015_2026"])]:
            g_, n_, ax_, cc_, nc_ = (s.loc[a:b] for s in (gro, net, df["asset_ex"], cc, netc))
            mi = hac(n_.values, np.column_stack([np.ones(len(n_)), ax_.values, cc_.values]))
            evc = nc_.values[dc[(df.index >= a) & (df.index <= b)]]
            rob[an][pp] = {"start": str(n_.index[0].date()),
                           "sr_gross": float(g_.mean() / g_.std() * np.sqrt(252)),
                           "sr_net": float(n_.mean() / n_.std() * np.sqrt(252)),
                           "incr_alpha_ann_pct_vs_asset_and_fomc_day_cc": float(mi.params[0] * 252 * 100),
                           "incr_alpha_t_vs_asset_and_fomc_day_cc": float(mi.tvalues[0]),
                           "with_cancelled_2020_03_18": {"n_events": int(len(evc)), "event_mean_net_bp": float(evc.mean() * 1e4),
                                                         "event_t": float(evc.mean() / (evc.std(ddof=1) / np.sqrt(len(evc)))),
                                                         "sr_net": float(nc_.mean() / nc_.std() * np.sqrt(252))}}
            count("fomc_night_posthoc_robustness", 3)
    return {"breadth": breadth, "qqq_profile": prof, "strategy": strat, "placebo": plc, "robustness": rob}


# ============================================================================ exploratory: hourly FOMC split
def hourly_fomc(cal, masks):
    """Exploratory (2024-2026, ~23 events): close(d-1) -> open(d) [overnight], open -> 13:30 [morning, before
    the 14:00 statement], 13:30 -> close [statement + press conference]. Hourly bars are labelled by START time;
    the 13:30 bar's OPEN is the 13:30 price, the 15:30 bar's CLOSE is the 16:00 close."""
    try:
        H = core.load("y3_hourly_close")
        Ho = core.load("y3_hourly_open")
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}
    out = {}
    fdays = cal[masks["FOMC_d0"].values]
    for t in ["SPY", "QQQ", "TQQQ"]:
        c, o = H[t].dropna(), Ho[t].dropna()
        cd, od = c.index.strftime("%Y-%m-%d"), o.index.strftime("%Y-%m-%d")
        ch, oh = c.index.strftime("%H:%M"), o.index.strftime("%H:%M")
        rows = []
        for d in fdays:
            if d < pd.Timestamp("2024-02-05"):
                continue
            ds, ps = d.strftime("%Y-%m-%d"), prev_trading(cal, d).strftime("%Y-%m-%d")
            try:
                p_prev_close = c[(cd == ps) & (ch == "15:30")].iloc[0]
                p_open = o[(od == ds) & (oh == "09:30")].iloc[0]
                p_1330 = o[(od == ds) & (oh == "13:30")].iloc[0]
                p_close = c[(cd == ds) & (ch == "15:30")].iloc[0]
            except IndexError:
                continue
            rows.append({"date": ds, "overnight_bp": (p_open / p_prev_close - 1) * 1e4,
                         "morning_bp": (p_1330 / p_open - 1) * 1e4, "afternoon_bp": (p_close / p_1330 - 1) * 1e4})
        df = pd.DataFrame(rows)
        if len(df) < 5:
            continue
        cols = ["overnight_bp", "morning_bp", "afternoon_bp"]
        bs = np.array([df.sample(len(df), replace=True, random_state=i)[cols].mean().values for i in range(2000)])
        out[t] = {"n_events": int(len(df))}
        for k, cc in enumerate(cols):
            out[t][cc] = {"mean": float(df[cc].mean()), "t": float(df[cc].mean() / (df[cc].std(ddof=1) / np.sqrt(len(df)))),
                          "ci95": np.percentile(bs[:, k], [2.5, 97.5]).tolist()}
        count("hourly_exploratory", 3)
    return out


# ============================================================================ descriptive: TOM over 100 years
def tom_long_history():
    F = core.factors("d")
    x = F["MKT"].dropna()
    cal = x.index
    ym = cal.to_period("M")
    s = pd.Series(np.arange(len(cal)), index=cal)
    first = s.groupby(ym).cumcount().values <= 2
    last = s.groupby(ym).transform("max").values == np.arange(len(cal))
    last[ym == ym[-1]] = False
    tom = first | last
    out = {}
    dec = (cal.year // 10) * 10
    for dcd in sorted(set(dec)):
        msk = dec == dcd
        xi = x.values[msk]
        ti = tom[msk]
        m = hac(xi, np.column_stack([np.ones(msk.sum()), ti.astype(float)]))
        out[f"{dcd}s"] = {"tom_bp": xi[ti].mean() * 1e4, "other_bp": xi[~ti].mean() * 1e4, "diff_t": float(m.tvalues[1]),
                          "frac_days": float(ti.mean()), "share_of_excess": float(xi[ti].sum() / xi.sum()) if xi.sum() != 0 else np.nan}
    return out


# ============================================================================ figures
def figures(evw, LR, strat_series, sp, cmvj_week, R, rf, tomlh, sel):
    # 1. event means SPY/QQQ by period
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, inst in zip(axes, ["SPY", "QQQ"]):
        xs = np.arange(len(WINDOWS))
        for k, (p, col) in enumerate([("design", "#4c72b0"), ("validation", "#dd8452"), ("recent", "#55a868")]):
            v = [evw[w][inst][p]["diff_bp"] if evw[w][inst][p] else np.nan for w in WINDOWS]
            tt = [evw[w][inst][p]["t_diff"] if evw[w][inst][p] else np.nan for w in WINDOWS]
            ax.bar(xs + (k - 1) * 0.27, v, 0.27, color=col, label=p)
            for xi, vi, ti in zip(xs + (k - 1) * 0.27, v, tt):
                if np.isfinite(vi):
                    ax.text(xi, vi + (1 if vi >= 0 else -3), f"{ti:.1f}", ha="center", fontsize=6.5)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(xs)
        ax.set_xticklabels(WINDOWS, rotation=30, fontsize=8)
        ax.set_title(f"{inst}: in-window minus other-day mean excess return (bp/day); labels = HAC t")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("bp per day")
    fig.tight_layout()
    fig.savefig(RES / "fig_N8_event_means.png", dpi=130)
    plt.close(fig)
    # 2. linear response: g vs L per window
    fig, ax = plt.subplots(figsize=(8, 4.6))
    E = LR[LR.spec == "etf"]
    for w, mk in zip(WINDOWS, "osD^v<>"):
        x = E[E.window == w]
        ax.scatter(x.L + RNG.normal(0, 0.06, len(x)), x.g_bp_ctrl, s=14, marker=mk, label=w, alpha=0.7)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("leverage L")
    ax.set_ylabel("event-day tracking excess g (bp/day)")
    ax.set_title("Linear response across leverage (ETF total-return underlyings, controlled):\n"
                 "e = r_L - L r_U - (1-L) rf, event minus other days")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(RES / "fig_N8_linear_response.png", dpi=130)
    plt.close(fig)
    # 3. strategy cumulative log growth (validation)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, an in zip(axes, ["QQQ", "TQQQ"]):
        g, n, x, f, p = strat_series[("PRIMARY_selected_union", an)]
        a = "2008-01-01"
        n, x, f, p = n.loc[a:], x.loc[a:], f.loc[a:], p.loc[a:]
        frac = p.mean()
        ax.plot(np.log1p(n + f).cumsum(), label=f"event-window {an} (net)")
        ax.plot(np.log1p(frac * x + f).cumsum(), label=f"exposure-matched B&H ({frac:.2f} x {an})")
        ax.plot(np.log1p(x + f).cumsum(), label=f"B&H {an}", alpha=0.5)
        ax.set_title(f"Primary strategy {'+'.join(sel)} on {an}, 2008-2026")
        ax.set_ylabel("cumulative log growth")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(private_figure("fig_N8_strategy_cum.png"), dpi=130)  # withdrawn from results/ (data-terms audit)
    plt.close(fig)
    # 4. CMVJ week kernel + TOM long history
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    x = (R["SPY"] - rf)
    for p, col in [("design", "#4c72b0"), ("validation", "#dd8452"), ("recent", "#55a868")]:
        a, b = PERIODS[p]
        xx = x.loc[a:b]
        wk = cmvj_week.reindex(xx.index)
        m = xx.groupby(wk).mean() * 1e4
        axes[0].plot(m.index, m.values, "o-", color=col, label=p)
    axes[0].axhline(0, color="k", lw=0.6)
    axes[0].set_xlabel("FOMC-cycle week (CMVJ; week 0 = days -1..3)")
    axes[0].set_ylabel("SPY mean excess return, bp/day")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Response kernel to the FOMC source (CMVJ weeks)")
    dks = list(tomlh.keys())
    axes[1].bar(np.arange(len(dks)) - 0.2, [tomlh[k]["tom_bp"] for k in dks], 0.4, label="TOM days")
    axes[1].bar(np.arange(len(dks)) + 0.2, [tomlh[k]["other_bp"] for k in dks], 0.4, label="other days")
    axes[1].set_xticks(np.arange(len(dks)))
    axes[1].set_xticklabels(dks, rotation=45, fontsize=7)
    axes[1].set_ylabel("French MKT excess, bp/day")
    axes[1].set_title("Turn of the month by decade (descriptive, 1926-2026)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "fig_N8_kernel_tom_history.png", dpi=130)
    plt.close(fig)
    # 5. placebo
    if sp:
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        for ax, an in zip(axes, ["QQQ", "TQQQ"]):
            d = np.array(sp[an]["_draws_validation"])
            ax.hist(d, bins=40, color="0.6")
            ax.axvline(sp[an]["validation"]["actual_sr_net"], color="r", lw=2, label="actual")
            ax.set_title(f"{an} primary strategy: random-offset placebo, validation net SR")
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(RES / "fig_N8_placebo.png", dpi=130)
        plt.close(fig)


def fomc_night_figure(fn, R, RON, rf, masks):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    d0 = masks["FOMC_d0"]
    for comp, X, col in [("overnight close(d-1)->open(d)", RON["QQQ"], "#c44e52"),
                         ("intraday open(d)->close(d)", RON["QQQ"] * np.nan, "#4c72b0")]:
        pass
    x_on = (RON["QQQ"]).where(d0).dropna()
    x_id = (core.load("y3_daily_ret_id")["QQQ"].reindex(R.index)).where(d0).dropna()
    for x, lab, col in [(x_on, "overnight close(d-1)->open(d)", "#c44e52"), (x_id, "intraday open(d)->close(d)", "#4c72b0")]:
        axes[0].plot(x.index, x.cumsum() * 100, label=lab, color=col)
    axes[0].axvline(pd.Timestamp("2008-01-01"), color="k", ls=":", lw=0.8)
    axes[0].set_title("QQQ on scheduled FOMC days: cumulative return by session")
    axes[0].set_ylabel("cumulative sum of event returns, %")
    axes[0].legend(fontsize=8)
    br = fn["breadth"]
    names = [t for t in br if "2008_2026" in br[t].get("night_before_d0", {})]
    v = [br[t]["night_before_d0"]["2008_2026"]["diff_bp"] for t in names]
    v0 = [br[t]["night_before_d0"].get("1994_2007", {}).get("diff_bp", np.nan) for t in names]
    xs = np.arange(len(names))
    axes[1].bar(xs - 0.2, v0, 0.4, label="1994-2007", color="0.6")
    axes[1].bar(xs + 0.2, v, 0.4, label="2008-2026", color="#c44e52")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(names, rotation=60, fontsize=7)
    axes[1].axhline(0, color="k", lw=0.6)
    axes[1].set_ylabel("FOMC night minus other nights, bp")
    axes[1].set_title("Pre-FOMC overnight excess by instrument (POST HOC)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(private_figure("fig_N8_fomc_night.png"), dpi=130)  # withdrawn from results/ (data-terms audit)
    plt.close(fig)


# ============================================================================ main
def main():
    cal, R, RON, RID, rf, info = load_data()
    log("data", info["calendar"], "diff vs y3 ret", info["max_abs_diff_vs_y3_daily_ret"])
    masks, blocks, cmeta, cmvj_week, cyc = build_calendars(cal)
    log("calendars", cmeta["n_days"])
    log("unscheduled closures", cmeta["holidays"]["unscheduled_closures_excluded"])
    log("rule-holidays-but-open", cmeta["holidays"]["rule_holidays_on_which_market_traded"])

    evw, dec, joint = event_windows(cal, R, RON, RID, rf, masks, blocks)
    log("event windows done")
    for w in WINDOWS + ["NFP_ff"]:
        s = evw[w]["SPY"]
        log(f"{w:10s} SPY diff bp/t: " + " | ".join(
            f"{p} {s[p]['diff_bp']:.1f}/{s[p]['t_diff']:.2f}" for p in ["design", "validation", "recent", "post_pub"] if s[p]))
    # ---- design-period selection (SPY, 1993-2007), mechanical
    sel = [w for w in WINDOWS if evw[w]["SPY"]["design"]["t_diff"] > 2.0 and evw[w]["SPY"]["design"]["in_bp"] > 0]
    count("design_selection_rule")
    log("SELECTED windows (design SPY t>2):", sel)
    sml = sector_sml(cal, R, rf, masks)
    plc = run_placebos(cal, R, rf, masks, blocks)
    LR, per_prod, lrsum = linear_response(cal, R, rf, masks)
    log("linear response", lrsum["_all"])
    clr = closing_response(cal, R, rf)
    log("closing response", {k: (round(v["effective_beta"], 3), round(v["t_u"], 1), round(v["c_u_lag"], 4), round(v["t_u_lag"], 1)) for k, v in clr.items()})
    loops = loop_decomposition(cal, R, rf, masks, blocks)
    st, series = strategies(cal, R, rf, masks, blocks, sel)
    for an in ["QQQ", "TQQQ", "SPY"]:
        for p in ["design", "validation", "recent"]:
            o = st["PRIMARY_selected_union"][an][p]
            if o:
                log(f"PRIMARY {an} {p}: SRnet {o['sr_net']:.2f} (B&H {o['bh_sr']:.2f}) alpha_vs_asset {o['alpha_vs_asset_ann_net']*100:.2f}% "
                    f"t {o['alpha_vs_asset_t_net']:.2f} FF t {o['ff_alpha_t_net']:.2f} BE {o['be_bps_alpha']:.1f}bp f {o['frac_in']:.2f}")
    gvl = growth_vs_leverage(cal, R, rf, masks, {"PRIMARY": sel, "FOMC_2d": ["FOMC_dm1", "FOMC_d0"], "TOM": ["TOM"]})
    sp = strategy_placebo(cal, R, rf, masks, blocks, sel) if sel else {}
    log("strategy placebo", {an: sp[an]["validation"]["p_one_sided"] for an in sp})
    hf = hourly_fomc(cal, masks)
    fn = fomc_night_posthoc(cal, R, RON, rf, masks)
    for an in ["QQQ", "TQQQ_x", "SPY"]:
        for k in ["1994_2007_cost1x", "2008_2026_cost1x", "2015_2026_cost1x", "2019_2026_cost1x"]:
            o = fn["strategy"][an]["night_before_d0"].get(k)
            if o:
                log(f"FOMC-night {an} {k}: ev {o['event_mean_gross_bp']:.1f}bp t {o['event_t']:.2f} SRnet {o['sr_net']:.2f} "
                    f"BE {o['be_bps_one_way']:.1f}bp alpha_vs_asset t {o['alpha_vs_asset_t']:.2f}")
    log("FOMC-night placebo", {t: {p: round(v["p_one_sided"], 4) for p, v in fn["placebo"][t].items()} for t in fn["placebo"]})
    fomc_night_figure(fn, R, RON, rf, masks)
    tomlh = tom_long_history()
    figures(evw, LR, series, sp, cmvj_week, R, rf, tomlh, sel)
    LR.to_csv(RES / f"{NAME}_linear_response.csv", index=False)

    n_var = sum(VARIANTS.values())
    out = {"meta": {"description": __doc__.split("PRE-REGISTERED")[0].strip(),
                    "windows": {w: WIN_DESC[w] for w in WINDOWS + ["NFP_ff"]},
                    "cpi": "skipped: www.bls.gov blocks robots that do not identify their owner (BLS pss.htm); "
                           "not retried",
                    "periods": PERIODS, "letf_periods": LETF_PERIODS, "costs_one_way_bp": COST_BP,
                    "publication_year": PUB_YEAR, "data_info": info, "calendar_meta": cmeta,
                    "variants": VARIANTS, "n_variants_total": n_var, "runtime_s": time.time() - T0},
           "design_selection": {"rule": "SPY 1993-02..2007 in-minus-out HAC t > 2 and positive in-window mean",
                                "selected": sel,
                                "design_t": {w: evw[w]["SPY"]["design"]["t_diff"] for w in WINDOWS}},
           "event_windows": evw, "overnight_intraday": dec, "joint_regression": joint, "sector_sml": sml,
           "placebo_event_windows": plc, "linear_response_summary": lrsum, "linear_response_products": per_prod, "closing_response_side_check": clr,
           "loop_decomposition": loops, "growth_vs_leverage": gvl, "strategies": st,
           "strategy_placebo": {an: {k: v for k, v in sp[an].items() if not k.startswith("_")} for an in sp},
           "hourly_fomc_exploratory": hf, "POSTHOC_fomc_night": fn, "tom_long_history_french_mkt": tomlh}
    core.save_json(rnd(out), NAME)
    log("saved", RES / f"{NAME}.json", "n_variants", n_var)


if __name__ == "__main__":
    main()
