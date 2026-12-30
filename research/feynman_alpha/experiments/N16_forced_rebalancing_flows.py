#!/usr/bin/env python3
"""N16 -- Forced rebalancing flows as external currents (round 3).

Physics framing
---------------
A forced flow is an *external current* J(t) that couples linearly to the price field: dp(t) = sum_s chi(t-s) J(s) + noise.
Calendar rebalancing by 60/40-type funds is a source switched on at known times (month-end) with an amplitude fixed by
the month-to-date stock-bond drift; index reconstitutions are sources at known dates with known sign.  We measure the
linear-response kernel chi(tau) in event time and ask (i) is it non-zero, (ii) is it transient (impact that relaxes,
i.e. a damped retarded propagator), (iii) has it been arbitraged away (coupling shrinking after publication / 2015).

PRE-REGISTERED PRIMARY TEST (fixed a priori from Harvey-Mazzoleni-Melone 2025, NBER w33554: calendar signal = equity
weight drift of a 60/40 S&P/10y portfolio rebalanced on the last business day of each month; predictability "peaks in
the last four days of the month"):
  signal  D_m = drift of a 60/40 SPY/IEF portfolio rebalanced at each month-end, measured at the close of T_m-4
          (T_m = last trading day of month m).  sign(D_m) = sign(MTD R_SPY - MTD R_IEF).
  trade   position -sign(D_m) in (long $1 SPY, short $1 IEF) from the close of T_m-4 to the close of T_m
          (realised returns of the last four trading days T-3..T).  The MTD sign is computable minutes before the close.
  periods design <= 2012 (SPY/IEF from 2002-08), validation 2013-2026, recent 2015-2026, post-HMM-sample (2023-04+),
          post-publication (2025-02+).
  costs   one-way SPY 1 bp, IEF/TLT 1.5 bp, ES/ZN 1 bp, IWM/QQQ 1 bp, stocks 3 bp; borrow 0.3%/yr on short legs.
Variants, secondary tests and placebos are listed in the results JSON with a variant counter.

Part 2 (index reconstitution) uses: Russell June reconstitution dates (rule + small-cap volume check), the
fja05680/sp500 change history (effective dates; announcement dates parsed from S&P press-release URLs, mostly 2019+),
and the AveCeasar/nasdaq-100-removals list (annual December deletions 2015-2026).  Prices: Yahoo (survivorship-biased).
"""
from __future__ import annotations

import re
import sys
import time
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

NAME = "N16_forced_rebalancing_flows"
CACHE = ROOT / "data" / "cache_N16"
CACHE.mkdir(parents=True, exist_ok=True)
RES = core.RESULTS
END = pd.Timestamp("2026-12-29")          # 2026-12-30 bars may be intraday
COST = {"SPY": 1.0, "IEF": 1.5, "TLT": 1.5, "ES": 1.0, "ZN": 1.0, "IWM": 1.0, "QQQ": 1.0, "MKT": 1.0, "B10": 1.5}
COST_STOCK = 3.0
BORROW = 0.003
PERIODS = {"full": (None, None), "design_le2012": (None, "2012-12-31"), "valid_2013_2026": ("2013-01-01", None),
           "recent_2015_2026": ("2015-01-01", None), "post_HMM_sample_2023_04": ("2023-04-01", None),
           "post_publication_2025_02": ("2025-02-01", None)}
VARIANTS: list[str] = []
OUT: dict = {"meta": {"name": NAME, "end": str(END.date())}}
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.1f}s]", *a, flush=True)


# ============================================================================ helpers
def month_struct(idx: pd.DatetimeIndex):
    ym = np.asarray(idx.year * 12 + idx.month - 1)
    pos_start = pd.Series(1, index=idx).groupby(ym).cumcount().values
    cnt = pd.Series(ym).map(pd.Series(ym).value_counts()).values
    pos_end = cnt - 1 - pos_start
    # the data may end before the true last trading day of the final month: never treat it as a month-end
    last = idx[-1]
    if (last + pd.offsets.BDay(1)).month == last.month:
        pos_end = pos_end.copy()
        pos_end[ym == ym[-1]] = 99
    return ym, pos_start, pos_end


def drift(rS: np.ndarray, rB: np.ndarray, key: np.ndarray, w0: float = 0.6) -> np.ndarray:
    """Equity-weight drift (w - w0) of a w0/(1-w0) portfolio rebalanced at the end of each `key` period."""
    cS = pd.Series(np.log1p(rS)).groupby(key).cumsum().values
    cB = pd.Series(np.log1p(rB)).groupby(key).cumsum().values
    gS, gB = np.exp(cS), np.exp(cB)
    return w0 * gS / (w0 * gS + (1 - w0) * gB) - w0


def positions(idx, ym, pos_start, pos_end, sig_m: pd.Series, form_end=(), form_next=()):
    """Position (units of long-S / short-B) at FORMATION dates; applies to the next day's return.
    form_end: pos_end values in the reference month m; form_next: pos_start values in month m+1 (reference m)."""
    p = np.zeros(len(idx))
    if len(form_end):
        m = np.isin(pos_end, list(form_end))
        p[m] = sig_m.reindex(ym[m]).values
    if len(form_next):
        m2 = np.isin(pos_start, list(form_next))
        p[m2] = sig_m.reindex(ym[m2] - 1).values
    return pd.Series(np.nan_to_num(p), index=idx)


def net_series(W: pd.DataFrame, R: pd.DataFrame, costs: dict, borrow=BORROW):
    """Gross and net daily returns (labelled by realisation date) of formation-date weights W on returns R."""
    gross = core.portfolio_returns(W, R, skip=0)
    c = pd.Series([costs[k] for k in W.columns], index=W.columns) * 1e-4
    dW = W.diff().abs()
    dW.iloc[0] = W.iloc[0].abs()
    tc = (dW * c).sum(axis=1)
    bc = W.clip(upper=0).abs().sum(axis=1) * borrow / 252.0
    # cost incurred at formation t is charged to the realised return of the next date
    cost_real = (tc + bc).shift(1).reindex(gross.index).fillna(0.0)
    net = gross - cost_real
    return gross, net


def ann_sr(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(252)) if len(x) > 20 and x.std() > 0 else np.nan


def maxdd(x):
    cum = (1 + pd.Series(x).fillna(0)).cumprod()
    return float((cum / cum.cummax() - 1).min())


def stats_block(gross, net, W=None, R=None, periods=PERIODS):
    out = {}
    for k, (a, b) in periods.items():
        g, n = gross.loc[a:b], net.loc[a:b]
        if len(g) < 120:
            continue
        d = core.perf(g, "d", W=W, R=R)
        ff = d.get("ff", {})
        to_s, be_s = np.nan, np.nan
        if W is not None:
            # plain sum|w_t - w_{t-1}| on formation dates (core.turnover renormalises drifted weights to gross 2, which
            # overstates turnover for variable-size positions)
            tos = W.diff().abs().sum(axis=1)
            fdates = pd.Series(W.index, index=W.index).shift(-1)          # formation date -> realisation date
            tos = tos[fdates.between(g.index.min(), g.index.max())]
            to_s = float(tos.mean())
            be_s = float(g.mean() / to_s * 1e4) if to_s > 0 else np.nan
        out[k] = {"start": d["start"], "end": d["end"], "n_days": d["n"],
                  "sharpe_gross": d["sharpe"], "t_nw_gross": d["t_nw"], "mean_ann_gross_pct": d["mean_ann"] * 100,
                  "vol_ann_pct": d["vol_ann"] * 100, "maxdd_gross_pct": d["max_dd"] * 100,
                  "sharpe_net": ann_sr(n), "t_nw_net": core.nw_tstat(n), "mean_ann_net_pct": float(n.mean() * 252 * 100),
                  "maxdd_net_pct": maxdd(n) * 100,
                  "turnover_per_day": d.get("turnover_per_period"), "breakeven_bps": d.get("breakeven_bps"),
                  "turnover_simple_per_day": to_s, "breakeven_simple_bps": be_s,
                  "ff_alpha_ann_pct": (ff.get("alpha_ann", np.nan) or np.nan) * 100, "ff_alpha_t": ff.get("alpha_t"),
                  "ff_betas": ff.get("betas"), "ff_n": ff.get("n")}
    return out


def event_stats(ev: pd.Series, periods=PERIODS):
    out = {}
    for k, (a, b) in periods.items():
        x = ev.loc[a:b].dropna()
        if len(x) < 5:
            continue
        sd = x.std(ddof=1)
        out[k] = {"n": int(len(x)), "mean_bp": float(x.mean() * 1e4), "median_bp": float(x.median() * 1e4),
                  "t": float(x.mean() / sd * np.sqrt(len(x))) if sd > 0 else np.nan, "hit": float((x > 0).mean())}
    return out


def run_pair(R2: pd.DataFrame, p: pd.Series, costs: dict, ref: pd.Series | None = None, label: str = ""):
    """Evaluate a position series p (long S / short B units) on the 2-asset panel R2 (cols S, B)."""
    W = pd.DataFrame({R2.columns[0]: p, R2.columns[1]: -p}, index=R2.index)
    gross, net = net_series(W, R2, costs)
    res = {"daily": stats_block(gross, net, W=W, R=R2)}
    if ref is not None:
        spread_next = (R2.iloc[:, 0] - R2.iloc[:, 1]).shift(-1)
        contrib = (p * spread_next).where(p != 0)
        ev = contrib.groupby(ref.where(p != 0)).sum(min_count=1)
        # label events by the realised date of their last day
        last_day = pd.Series(R2.index, index=R2.index).shift(-1).where(p != 0).groupby(ref.where(p != 0)).max()
        ev.index = pd.DatetimeIndex(last_day.reindex(ev.index).values)
        ev = ev[ev.index.notna()].sort_index()
        res["events"] = event_stats(ev)
        res["_ev"] = ev
    res["_gross"], res["_net"], res["_W"] = gross, net, W
    return res


def strip(d):
    """Remove private (underscore) entries for JSON."""
    if isinstance(d, dict):
        return {k: strip(v) for k, v in d.items() if not str(k).startswith("_")}
    return d


def yearly_table(net: pd.Series):
    y = net.groupby(net.index.year).sum()
    return {int(k): round(float(v) * 100, 2) for k, v in y.items()}


# ============================================================================ data
log("loading data")
RET = core.load("y3_daily_ret").loc[:END]
RET_ON = core.load("y3_daily_ret_on").loc[:END]
CLOSE = core.load("y3_daily_close").loc[:END]
VOL = core.load("y3_daily_volume").loc[:END]


def clean_future(fut: pd.Series, etf: pd.Series, win=250, k=5.0):
    """Replace Yahoo continuous-futures roll/timing jumps by the ETF-implied return (rolling beta)."""
    df = pd.concat([fut.rename("f"), etf.rename("e")], axis=1).dropna()
    cov = df["f"].rolling(win, min_periods=60).cov(df["e"])
    var = df["e"].rolling(win, min_periods=60).var()
    beta = (cov / var).shift(1).bfill()
    res = df["f"] - beta * df["e"]
    sd = res.abs().rolling(win, min_periods=60).median().shift(1).bfill() * 1.4826
    bad = res.abs() > k * sd
    f = df["f"].where(~bad, beta * df["e"])
    return f, int(bad.sum())


# ============================================================================ PART 1: month-end (calendar) rebalancing
log("PART 1: calendar rebalancing")
P1 = {}


def pair_panel(s, b, rets=RET):
    return rets[[s, b]].dropna().rename(columns={s: s, b: b})


def month_end_suite(R2: pd.DataFrame, costs: dict, tag: str, full: bool = True):
    """Primary + timing variants on one stock/bond pair."""
    idx = R2.index
    ym, ps, pe = month_struct(idx)
    rS, rB = R2.iloc[:, 0].values, R2.iloc[:, 1].values
    D = drift(rS, rB, ym)
    Dser = pd.Series(D, index=idx)
    out, keep = {}, {}

    def sig_at(k, transform="sign"):
        m = pe == k
        s = pd.Series(D[m], index=ym[m])
        if transform == "sign":
            return -np.sign(s)
        return s

    ref_end = pd.Series(ym, index=idx)
    # PRIMARY: signal at T-4, hold T-3..T (formation pos_end 4,3,2,1)
    p = positions(idx, ym, ps, pe, sig_at(4), form_end=(4, 3, 2, 1))
    keep["primary"] = run_pair(R2, p, costs, ref=ref_end.where(p != 0))
    if not full:
        return keep
    # strict 1-day lag: signal at T-5, same holding
    p = positions(idx, ym, ps, pe, sig_at(5), form_end=(4, 3, 2, 1))
    keep["lag1_signalT-5_holdT-3..T"] = run_pair(R2, p, costs, ref=ref_end.where(p != 0))
    # last 3 days: signal T-3, hold T-2..T
    p = positions(idx, ym, ps, pe, sig_at(3), form_end=(3, 2, 1))
    keep["last3_signalT-3"] = run_pair(R2, p, costs, ref=ref_end.where(p != 0))
    # last 5 days: signal T-5, hold T-4..T
    p = positions(idx, ym, ps, pe, sig_at(5), form_end=(5, 4, 3, 2, 1))
    keep["last5_signalT-5"] = run_pair(R2, p, costs, ref=ref_end.where(p != 0))
    # HMM exact: daily-updated sign of drift at each t in last 5 days (incl. T), earning T-3..T+1
    wk4 = pe <= 4
    p = pd.Series(np.where(wk4, -np.sign(D), 0.0), index=idx)
    keep["HMM_exact_week4_daily_sign"] = run_pair(R2, p, costs, ref=ref_end.where(p != 0))
    # linear response: position = -D_m / sd(D at T-4, past months only), capped at +-3
    s_lin = sig_at(4, transform="raw")
    sd_past = s_lin.expanding(24).std().shift(1)
    lin = (-s_lin / sd_past).clip(-3, 3)
    p = positions(idx, ym, ps, pe, lin, form_end=(4, 3, 2, 1))
    keep["linear_drift_scaled"] = run_pair(R2, p, costs, ref=ref_end.where(p != 0))
    # quarter-end months only / other months only (subsets of the primary)
    q_months = pd.Series(sig_at(4).index % 12 % 3 == 2, index=sig_at(4).index)  # month index 2,5,8,11 = Mar,Jun,Sep,Dec
    s4 = sig_at(4)
    p = positions(idx, ym, ps, pe, s4.where(q_months, 0.0), form_end=(4, 3, 2, 1))
    keep["quarter_end_months_only"] = run_pair(R2, p, costs, ref=ref_end.where(p != 0))
    p = positions(idx, ym, ps, pe, s4.where(~q_months, 0.0), form_end=(4, 3, 2, 1))
    keep["non_quarter_end_months_only"] = run_pair(R2, p, costs, ref=ref_end.where(p != 0))
    # quarter-to-date drift signal (quarterly rebalancer) at quarter ends
    qkey = ym // 3
    Dq = drift(rS, rB, qkey)
    m = pe == 4
    sq = pd.Series(-np.sign(Dq[m]), index=ym[m])
    sq = sq.where(pd.Series(sq.index % 12 % 3 == 2, index=sq.index), 0.0)
    p = positions(idx, ym, ps, pe, sq, form_end=(4, 3, 2, 1))
    keep["QTD_signal_quarter_ends"] = run_pair(R2, p, costs, ref=ref_end.where(p != 0))
    # reversal in the first 3 days of next month: long sign(D_m at T-4) over T+1..T+3
    rev = -sig_at(4)
    p = positions(idx, ym, ps, pe, rev, form_end=(0,), form_next=(0, 1))
    ref_rev = pd.Series(np.where(pe == 0, ym, ym - 1), index=idx)
    keep["reversal_T+1..T+3"] = run_pair(R2, p, costs, ref=ref_rev.where(p != 0))
    # combined month-end + reversal
    p = positions(idx, ym, ps, pe, sig_at(4), form_end=(4, 3, 2, 1)) + \
        positions(idx, ym, ps, pe, rev, form_end=(0,), form_next=(0, 1))
    ref_c = pd.Series(np.where(ps <= 1, ym - 1, ym), index=idx)
    keep["combined_monthend_plus_reversal"] = run_pair(R2, p, costs, ref=ref_c.where(p != 0))
    # ---- placebos / baselines (not counted as variants)
    # P1 mid-month: drift through trading day 8 (pos_start 7), hold days 9..12
    m8 = ps == 7
    s8 = pd.Series(-np.sign(D[m8]), index=ym[m8])
    p = pd.Series(np.where(np.isin(ps, [7, 8, 9, 10]), s8.reindex(ym).values, 0.0), index=idx).fillna(0.0)
    keep["PLACEBO_midmonth_days9-12"] = run_pair(R2, p, costs, ref=ref_end.where(p != 0))
    # unconditional window: always long S / short B over T-3..T (turn-of-month baseline)
    one = pd.Series(1.0, index=sig_at(4).index)
    p = positions(idx, ym, ps, pe, one, form_end=(4, 3, 2, 1))
    keep["BASE_unconditional_longS_T-3..T"] = run_pair(R2, p, costs, ref=ref_end.where(p != 0))
    keep["_D"] = Dser
    keep["_struct"] = (ym, ps, pe)
    return keep


def response_kernel(R2: pd.DataFrame, k_sig=4, taus=range(-3, 6), periods=None):
    """chi(tau): mean over months of -sign(D_m at T-k) * spread return on day tau (tau=0 is T, 1 = first day of next month)."""
    idx = R2.index
    ym, ps, pe = month_struct(idx)
    D = drift(R2.iloc[:, 0].values, R2.iloc[:, 1].values, ym)
    m = pe == k_sig
    s = pd.Series(-np.sign(D[m]), index=ym[m])
    spread = (R2.iloc[:, 0] - R2.iloc[:, 1]).values
    rows = []
    for tau in taus:
        if tau <= 0:
            sel = pe == -tau
            refm = ym[sel]
        else:
            sel = ps == tau - 1
            refm = ym[sel] - 1
        v = s.reindex(refm).values * spread[sel]
        rows.append(pd.DataFrame({"tau": tau, "ref": refm, "date": idx[sel], "v": v}))
    df = pd.concat(rows).dropna().sort_values("date")
    out = {}
    periods = periods or {"design_le2012": (None, "2012-12-31"), "valid_2013_2026": ("2013-01-01", None)}
    for k, (a, b) in periods.items():
        dd = df.set_index("date").loc[a:b]
        g = dd.groupby("tau")["v"]
        out[k] = {int(t): {"mean_bp": float(x.mean() * 1e4), "t": float(x.mean() / x.std() * np.sqrt(len(x))), "n": int(len(x))}
                  for t, x in g}
    return out, df


# ---------------- (a) ETFs: SPY vs IEF (primary), SPY vs TLT
R_si = RET[["SPY", "IEF"]].dropna()
R_st = RET[["SPY", "TLT"]].dropna()
cost_si = {"SPY": COST["SPY"], "IEF": COST["IEF"]}
cost_st = {"SPY": COST["SPY"], "TLT": COST["TLT"]}
S_si = month_end_suite(R_si, cost_si, "SPY_IEF")
S_st = month_end_suite(R_st, cost_st, "SPY_TLT", full=True)
P1["SPY_IEF"] = {k: strip(v) for k, v in S_si.items() if not k.startswith("_")}
P1["SPY_TLT"] = {k: strip(v) for k, v in S_st.items() if not k.startswith("_")}
VARIANTS += ["primary SPY/IEF"] + [f"SPY/IEF {k}" for k in S_si if not k.startswith(("_", "primary", "PLACEBO", "BASE"))]
VARIANTS += [f"SPY/TLT {k}" for k in S_st if not k.startswith(("_", "PLACEBO", "BASE"))]
log("ETF suites done")

# permutation / sign-flip null for the primary (validation and full)
ev = S_si["primary"]["_ev"]
rng = np.random.default_rng(16)
perm = {}
for k, (a, b) in {"full": (None, None), "valid_2013_2026": ("2013-01-01", None), "design_le2012": (None, "2012-12-31")}.items():
    x = ev.loc[a:b].values
    obs = x.mean()
    flips = rng.choice([-1.0, 1.0], size=(20000, len(x)))
    null = (flips * np.abs(x)).mean(axis=1)   # random signal signs, same |event returns|
    perm[k] = {"obs_mean_bp": float(obs * 1e4), "p_one_sided": float((null >= obs).mean()), "n": int(len(x))}
P1["SPY_IEF"]["primary"]["sign_flip_permutation"] = perm

# HMM-style daily regression: spread_{t+1} on Cal_t, Cal_t*week4_t, week4_t, spread_t, momentum_t
def hmm_regression(R2, periods):
    idx = R2.index
    ym, ps, pe = month_struct(idx)
    D = drift(R2.iloc[:, 0].values, R2.iloc[:, 1].values, ym)
    spread = R2.iloc[:, 0] - R2.iloc[:, 1]
    wk4 = (pe <= 4).astype(float)
    lsp = np.log1p(R2.iloc[:, 0]) - np.log1p(R2.iloc[:, 1])
    mom = sum(np.sign(lsp.rolling(h).sum()) for h in [21, 42, 63, 126, 252]) / 5.0
    mom = 0.5 * mom + 0.5 * sum(np.sign(lsp.rolling(h).sum()) for h in range(11, 21)) / 10.0
    df = pd.DataFrame({"y": spread.shift(-1), "cal": D, "cal_wk4": D * wk4, "wk4": wk4, "ret": spread, "mom": mom},
                      index=idx).dropna()
    out = {}
    for k, (a, b) in periods.items():
        d = df.loc[a:b]
        if len(d) < 500:
            continue
        X = sm.add_constant(d[["cal", "cal_wk4", "wk4", "ret", "mom"]])
        m = sm.OLS(d["y"], X).fit(cov_type="HC1")
        sd_cal = d["cal"].std()
        out[k] = {"b_cal_wk4": float(m.params["cal_wk4"]), "t_cal_wk4": float(m.tvalues["cal_wk4"]),
                  "b_cal": float(m.params["cal"]), "t_cal": float(m.tvalues["cal"]),
                  "bp_per_sd_in_week4": float((m.params["cal"] + m.params["cal_wk4"]) * sd_cal * 1e4), "n": int(len(d))}
    return out


P1["SPY_IEF"]["HMM_regression"] = hmm_regression(R_si, PERIODS)

# response kernels (event-time linear response) for SPY/IEF
K4, K4df = response_kernel(R_si, k_sig=4, taus=range(-3, 6))
K8, _ = response_kernel(R_si, k_sig=8, taus=range(-7, 6))
P1["SPY_IEF"]["response_kernel_sigT-4"] = K4
P1["SPY_IEF"]["response_kernel_sigT-8"] = K8
# profit decomposition of the primary by day (tau)
dec = K4df[(K4df.tau >= -3) & (K4df.tau <= 0)].copy()
dec["year"] = pd.DatetimeIndex(dec["date"]).year
tot = {k: dec.set_index("date").sort_index().loc[a:b].groupby("tau")["v"].sum() for k, (a, b) in
       {"design": (None, "2012-12-31"), "valid": ("2013-01-01", None)}.items()}
P1["SPY_IEF"]["primary"]["profit_share_by_tau"] = {k: {int(t): float(v / tot[k].sum()) for t, v in tot[k].items()} for k in tot}

# ---------------- (b) futures ES vs ZN (roll-cleaned)
es, nb_es = clean_future(RET["ES=F"], RET["SPY"])
zn, nb_zn = clean_future(RET["ZN=F"], RET["IEF"])
R_fut = pd.concat([es.rename("ES"), zn.rename("ZN")], axis=1).dropna().loc[:END]
S_fut = month_end_suite(R_fut, {"ES": COST["ES"], "ZN": COST["ZN"]}, "ES_ZN", full=False)
P1["ES_ZN_futures"] = {k: strip(v) for k, v in S_fut.items() if not k.startswith("_")}
P1["ES_ZN_futures"]["roll_days_replaced"] = {"ES": nb_es, "ZN": nb_zn}
P1["ES_ZN_futures"]["HMM_regression"] = hmm_regression(R_fut, PERIODS)
VARIANTS += ["ES/ZN futures primary"]

# ---------------- (c) long history: French market (MKT+RF) vs synthetic 10y constant-maturity Treasury from ^TNX
F = core.factors("d")
mkt = (F["MKT"] + F["RF"]).rename("MKT")
tnx = CLOSE["^TNX"].dropna()
tnx = tnx[(tnx > 0.1) & (tnx < 25)]
cal = mkt.loc["1962-01-02":].index
y = (tnx.reindex(cal).ffill(limit=3) / 100.0)
c_ = y.shift(1)
v_ = (1 + y / 2) ** (-20)
price = c_ / y * (1 - v_) + v_
dt = pd.Series(cal, index=cal).diff().dt.days / 365.25
b10 = (price - 1 + c_ * dt).rename("B10")
R_long = pd.concat([mkt.loc[cal], b10], axis=1).dropna()
chk = pd.concat([b10, RET["IEF"]], axis=1).dropna()
P1["long_history_MKT_B10"] = {"synthetic_bond_check": {"corr_with_IEF_2002_2026": float(chk.corr().iloc[0, 1]),
                                                       "vol_ratio_B10_IEF": float(chk.iloc[:, 0].std() / chk.iloc[:, 1].std())}}
LONG_PERIODS = {"full_1962_2026": (None, None), "design_1962_2012": (None, "2012-12-31"), "pre1990": (None, "1989-12-31"),
                "1990_2001": ("1990-01-01", "2001-12-31"), "2002_2012": ("2002-01-01", "2012-12-31"),
                "valid_2013_2026": ("2013-01-01", None), "recent_2015_2026": ("2015-01-01", None)}
idx = R_long.index
ymL, psL, peL = month_struct(idx)
DL = drift(R_long["MKT"].values, R_long["B10"].values, ymL)
mL = peL == 4
sL = pd.Series(-np.sign(DL[mL]), index=ymL[mL])
pL = positions(idx, ymL, psL, peL, sL, form_end=(4, 3, 2, 1))
WL = pd.DataFrame({"MKT": pL, "B10": -pL}, index=idx)
gL, nL = net_series(WL, R_long, {"MKT": COST["MKT"], "B10": COST["B10"]})
P1["long_history_MKT_B10"]["primary"] = {"daily": stats_block(gL, nL, W=WL, R=R_long, periods=LONG_PERIODS)}
contrib = (pL * (R_long["MKT"] - R_long["B10"]).shift(-1)).where(pL != 0)
evL = contrib.groupby(pd.Series(ymL, index=idx).where(pL != 0)).sum(min_count=1)
lastd = pd.Series(idx, index=idx).shift(-1).where(pL != 0).groupby(pd.Series(ymL, index=idx).where(pL != 0)).max()
evL.index = pd.DatetimeIndex(lastd.reindex(evL.index).values)
P1["long_history_MKT_B10"]["primary"]["events"] = event_stats(evL.dropna(), LONG_PERIODS)
P1["long_history_MKT_B10"]["response_kernel_sigT-4"], _ = response_kernel(
    R_long, 4, range(-3, 6), {"1962_1989": ("1962-01-01", "1989-12-31"), "1990_2012": ("1990-01-01", "2012-12-31"),
                              "2013_2026": ("2013-01-01", None)})
VARIANTS += ["long-history MKT/B10 primary"]
log("long history done")

# ---------------- (d) Threshold signal (HMM's second signal) on SPY/IEF, with lower-order reversal baselines
def threshold_signal(rS, rB, deltas=np.arange(0.0, 0.02501, 0.0025), w0=0.6):
    w = np.full(len(deltas), w0)
    sig = np.zeros((len(rS), len(deltas)))
    for t in range(len(rS)):
        gS, gB = 1 + rS[t], 1 + rB[t]
        wp = w * gS / (w * gS + (1 - w) * gB)
        dev = wp - w0
        sig[t] = dev
        w = np.where(np.abs(dev) >= deltas, w0, wp)
    return sig


sig = threshold_signal(R_si["SPY"].values, R_si["IEF"].values)
thr = pd.Series(sig.mean(axis=1), index=R_si.index)
one_day = pd.Series(sig[:, 0], index=R_si.index)                # delta = 0: pure one-day drift (= 0.24 * spread_t)
spread_si = R_si["SPY"] - R_si["IEF"]
five_day = 0.24 * spread_si.rolling(5).sum()
P_thr = {}
for lag in [0, 1]:
    for nm, s in [("threshold_HMM", thr), ("BASE_reversal_1d", one_day), ("BASE_reversal_5d", five_day)]:
        p = (-s / 0.015).clip(-3, 3).shift(lag).fillna(0.0)
        r = run_pair(R_si, p, cost_si)
        P_thr[f"{nm}_lag{lag}"] = r
# incremental alpha of threshold over reversal baselines (lag 0 and 1), daily, by period
inc = {}
for lag in [0, 1]:
    y_ = P_thr[f"threshold_HMM_lag{lag}"]["_gross"]
    X_ = pd.concat([P_thr[f"BASE_reversal_1d_lag{lag}"]["_gross"].rename("rev1"),
                    P_thr[f"BASE_reversal_5d_lag{lag}"]["_gross"].rename("rev5"),
                    core.factors("d")[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]]], axis=1)
    for k, (a, b) in {"design_le2012": (None, "2012-12-31"), "valid_2013_2026": ("2013-01-01", None)}.items():
        df = pd.concat([y_.rename("y"), X_], axis=1, join="inner").dropna().loc[a:b]
        m = sm.OLS(df["y"], sm.add_constant(df.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        inc[f"lag{lag}_{k}"] = {"alpha_ann_pct": float(m.params["const"] * 252 * 100), "alpha_t": float(m.tvalues["const"]),
                                "b_rev1": float(m.params["rev1"]), "b_rev5": float(m.params["rev5"]), "r2": float(m.rsquared)}
P1["threshold_signal_SPY_IEF"] = {k: strip(v) for k, v in P_thr.items()}
P1["threshold_signal_SPY_IEF"]["incremental_over_reversal"] = inc
VARIANTS += ["threshold HMM lag0", "threshold HMM lag1"]
log("threshold done")

# ---------------- (e) incremental alpha of the month-end primary over lower-order baselines
def incremental(y: pd.Series, base: dict, periods):
    X0 = pd.concat([v.rename(k) for k, v in base.items()] +
                   [core.factors("d")[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]]], axis=1)
    out = {}
    for k, (a, b) in periods.items():
        df = pd.concat([y.rename("y"), X0], axis=1, join="inner").dropna().loc[a:b]
        if len(df) < 250:
            continue
        m = sm.OLS(df["y"], sm.add_constant(df.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        out[k] = {"alpha_ann_pct": float(m.params["const"] * 252 * 100), "alpha_t": float(m.tvalues["const"]),
                  "betas": {c: round(float(m.params[c]), 3) for c in base}}
    return out


# generic (every-day) short-term reversal of the stock-bond spread at the same lookback (~MTD length, 15 days):
p_rev = (-np.sign(spread_si.rolling(15).sum())).fillna(0.0)
gen_rev = run_pair(R_si, p_rev, cost_si)["_gross"]
p_tsm = np.sign(spread_si.rolling(252).sum()).fillna(0.0)
tsmom = run_pair(R_si, p_tsm, cost_si)["_gross"]
base = {"uncond_window": S_si["BASE_unconditional_longS_T-3..T"]["_gross"], "generic_rev15": gen_rev, "tsmom12m": tsmom,
        "threshold_lag0": P_thr["threshold_HMM_lag0"]["_gross"]}
P1["SPY_IEF"]["primary"]["incremental_alpha"] = incremental(S_si["primary"]["_gross"], base,
                                                            {"design_le2012": (None, "2012-12-31"),
                                                             "valid_2013_2026": ("2013-01-01", None),
                                                             "recent_2015_2026": ("2015-01-01", None)})
P1["SPY_IEF"]["primary"]["yearly_net_pct"] = yearly_table(S_si["primary"]["_net"])
spread_st = R_st["SPY"] - R_st["TLT"]
gen_rev_t = run_pair(R_st, (-np.sign(spread_st.rolling(15).sum())).fillna(0.0), cost_st)["_gross"]
tsmom_t = run_pair(R_st, np.sign(spread_st.rolling(252).sum()).fillna(0.0), cost_st)["_gross"]
base_t = {"uncond_window": S_st["BASE_unconditional_longS_T-3..T"]["_gross"], "generic_rev15": gen_rev_t, "tsmom12m": tsmom_t}
INC_PER = {"design_le2012": (None, "2012-12-31"), "valid_2013_2026": ("2013-01-01", None), "recent_2015_2026": ("2015-01-01", None)}
P1["SPY_TLT"]["primary"]["incremental_alpha"] = incremental(S_st["primary"]["_gross"], base_t, INC_PER)
P1["SPY_TLT"]["combined_monthend_plus_reversal"]["incremental_alpha"] = incremental(
    S_st["combined_monthend_plus_reversal"]["_gross"], base_t, INC_PER)
P1["SPY_TLT"]["primary"]["yearly_net_pct"] = yearly_table(S_st["primary"]["_net"])
P1["SPY_TLT"]["combined_monthend_plus_reversal"]["yearly_net_pct"] = yearly_table(S_st["combined_monthend_plus_reversal"]["_net"])
# POST-HOC (seen in the kernel): first-day-of-month relaxation, long sign(D_m at T-4) on T+1 only.  Counted as variants.
POSTHOC = {}
for nm, R2, cst, suite in [("SPY_IEF", R_si, cost_si, S_si), ("SPY_TLT", R_st, cost_st, S_st)]:
    ym_, ps_, pe_ = month_struct(R2.index)
    D_ = drift(R2.iloc[:, 0].values, R2.iloc[:, 1].values, ym_)
    m_ = pe_ == 4
    s_ = pd.Series(np.sign(D_[m_]), index=ym_[m_])
    p_ = positions(R2.index, ym_, ps_, pe_, s_, form_end=(0,))
    r_ = run_pair(R2, p_, cst, ref=pd.Series(ym_, index=R2.index).where(p_ != 0))
    POSTHOC[nm] = strip(r_)
P1["POSTHOC_first_day_relaxation_T+1"] = POSTHOC
VARIANTS += ["POSTHOC SPY/IEF T+1 relaxation", "POSTHOC SPY/TLT T+1 relaxation"]
OUT["part1_calendar_rebalancing"] = P1
log("part 1 done")

# ============================================================================ PART 2: index reconstitution
P2 = {}
cal_spy = RET["SPY"].dropna().index


def tpos(dates, cal=cal_spy):
    """Position of each date in the trading calendar (previous trading day if not a trading day)."""
    return np.searchsorted(cal.values, pd.DatetimeIndex(dates).values, side="right") - 1


# ---------------- (a) Russell reconstitution: IWM vs SPY (2000-2026), ^RUT vs ^GSPC (1989-2026)
def russell_dates():
    out = {}
    for yv in range(1989, 2027):
        jun = pd.date_range(f"{yv}-06-01", f"{yv}-06-30", freq="W-FRI")
        if yv <= 2003:
            d = pd.Timestamp(f"{yv}-06-30")      # last trading day of June (verified by small-cap volume 1998-2003)
        elif yv <= 2006:
            d = jun[-1]
        else:
            d = jun[-1] if jun[-1].day < 29 else jun[-2]
        out[yv] = d
    cal_all = CLOSE["^GSPC"].dropna().index
    return {yv: cal_all[cal_all <= d][-1] for yv, d in out.items()}


RD = russell_dates()
x_iwm = (RET["IWM"] - RET["SPY"]).dropna()
x_rut = (CLOSE["^RUT"].pct_change(fill_method=None) - CLOSE["^GSPC"].pct_change(fill_method=None)).dropna()
x_on = (RET_ON["IWM"] - RET_ON["SPY"]).dropna()


def event_windows(x: pd.Series, event_dates, windows):
    cal = x.index
    pos = np.searchsorted(cal.values, pd.DatetimeIndex(event_dates).values, side="right") - 1
    rows = []
    for d, p0 in zip(event_dates, pos):
        if p0 < 0 or cal[p0] != pd.Timestamp(d):
            continue
        row = {"date": pd.Timestamp(d)}
        for nm, (a, b) in windows.items():
            if p0 + a < 1 or p0 + b >= len(cal):
                row[nm] = np.nan
            else:
                row[nm] = float(x.iloc[p0 + a: p0 + b + 1].sum())
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")


WIN_R = {"pre_-4..0": (-4, 0), "post_+1..+5": (1, 5), "post_+1..+10": (1, 10), "day0": (0, 0)}
ev_iwm = event_windows(x_iwm, [d for yv, d in RD.items() if yv >= 2000], WIN_R)
ev_rut = event_windows(x_rut, list(RD.values()), WIN_R)
on_rows = []
for yv, d in RD.items():
    if yv < 2000:
        continue
    p0 = np.searchsorted(x_on.index.values, np.datetime64(d), side="right")  # first date after recon day
    if p0 < len(x_on):
        on_rows.append((pd.Timestamp(d), float(x_on.iloc[p0])))
ev_on = pd.Series(dict(on_rows))
# placebo: same windows around the analogous Friday of every other month (rule: last Friday unless 29/30th)
plc_dates = []
for yv in range(2000, 2027):
    for mo in range(1, 13):
        if mo == 6:
            continue
        mend = pd.Timestamp(yv, mo, 1) + pd.offsets.MonthEnd(0)
        fr = pd.date_range(pd.Timestamp(yv, mo, 1), mend, freq="W-FRI")
        d = fr[-1] if fr[-1].day < 29 else fr[-2]
        if d <= END - pd.Timedelta(days=20) and d in x_iwm.index:
            plc_dates.append(d)
ev_plc = event_windows(x_iwm, plc_dates, WIN_R)
RUS_PER = {"all": (None, None), "design_2000_2012": ("2000-01-01", "2012-12-31"), "valid_2013_2026": ("2013-01-01", None),
           "recent_2015_2026": ("2015-01-01", None)}
P2["russell"] = {"dates": {int(k): str(v.date()) for k, v in RD.items()}, "IWM_minus_SPY": {}, "RUT_minus_GSPC": {},
                 "PLACEBO_other_months_IWM": {}}
for nm in WIN_R:
    P2["russell"]["IWM_minus_SPY"][nm] = event_stats(ev_iwm[nm], RUS_PER)
    P2["russell"]["RUT_minus_GSPC"][nm] = event_stats(ev_rut[nm], {"1989_1999": ("1989-01-01", "1999-12-31"),
                                                                     "2000_2012": ("2000-01-01", "2012-12-31"),
                                                                     "2013_2026": ("2013-01-01", None), "all": (None, None)})
    P2["russell"]["PLACEBO_other_months_IWM"][nm] = event_stats(ev_plc[nm], RUS_PER)
P2["russell"]["IWM_minus_SPY"]["overnight_after_recon"] = event_stats(ev_on, RUS_PER)
# December 2026 semi-annual reconstitution (single event, effective after the close of 2026-12-11)
dec26 = event_windows(x_iwm, [pd.Timestamp("2026-12-11")], {"pre_-4..0": (-4, 0), "post_+1..+5": (1, 5), "day0": (0, 0)})
P2["russell"]["dec2026_semiannual_single_event_bp"] = {k: float(v * 1e4) for k, v in dec26.iloc[0].items()} if len(dec26) else {}
# design -> validation trading rule: sign of each window chosen on 2000-2012 events, traded 2013-2026
rus_trade = {}
for nm in ["pre_-4..0", "post_+1..+5"]:
    sgn = np.sign(ev_iwm[nm].loc[:"2012-12-31"].mean())
    v = sgn * ev_iwm[nm].loc["2013-01-01":]
    net = v - 2 * 2 * 1e-4  # 2 legs x in/out x 1 bp
    rus_trade[nm] = {"design_sign": float(sgn), "valid_mean_bp_gross": float(v.mean() * 1e4),
                     "valid_t": float(v.mean() / v.std() * np.sqrt(len(v))), "valid_mean_bp_net": float(net.mean() * 1e4),
                     "n_valid": int(len(v)), "hit": float((v > 0).mean())}
P2["russell"]["design_to_validation_rule"] = rus_trade
# daily-return version of the design-signed rule (long IWM/short SPY over days -4..0, reverse over +1..+5)
R_iw = RET[["IWM", "SPY"]].dropna()
cal_iw = R_iw.index
p_r = pd.Series(0.0, index=cal_iw)
for yv, d in RD.items():
    if yv < 2000 or d not in cal_iw:
        continue
    q0 = cal_iw.get_loc(d)
    p_r.iloc[q0 - 5:q0] = rus_trade["pre_-4..0"]["design_sign"]      # formation q0-5..q0-1 -> realised q0-4..q0
    p_r.iloc[q0:q0 + 5] = rus_trade["post_+1..+5"]["design_sign"]    # formation q0..q0+4 -> realised q0+1..q0+5
RUS_DAILY = run_pair(R_iw, p_r, {"IWM": COST["IWM"], "SPY": COST["SPY"]})
P2["russell"]["daily_strategy_design_signed"] = strip(RUS_DAILY)
VARIANTS += ["Russell pre-window", "Russell post-window", "Russell overnight"]
log("russell done")

# ---------------- (b) S&P 500 additions (announcement -> effective run-up; post-inclusion reversal)
SPC = pd.read_csv(CACHE / "dl_sp500" / "sp500_changes.csv", parse_dates=["date"])


def ann_date(row):
    s, n = str(row["source"]), str(row["note"])
    m = re.search(r"press\.spglobal\.com/(\d{4}-\d{2}-\d{2})", s)
    if m:
        return m.group(1)
    m = re.search(r"/announcements/(\d{8})-", s)
    if m:
        x = m.group(1)
        return f"{x[:4]}-{x[4:6]}-{x[6:]}"
    m = re.search(r"[Aa]nnounced (?:on )?(\d{4}-\d{2}-\d{2})", n)
    return m.group(1) if m else None


adds = SPC[(SPC.action == "add") & SPC.reason.isin(["replacement", "market cap"]) & (SPC.date >= "2000-01-01")].copy()
adds["ann"] = pd.to_datetime(adds.apply(ann_date, axis=1))
adds["ytk"] = adds["ticker"].str.replace(".", "-", regex=False)
STK = core.load("stk_ret_d").loc[:END]
STKDV = core.load("stk_dollarvol_d").loc[:END]


def yahoo_panel(tickers, name):
    """Daily total returns and dollar volume for tickers not in the local panels (cached)."""
    pr, pv = CACHE / f"{name}_ret.parquet", CACHE / f"{name}_dv.parquet"
    if pr.exists() and pv.exists():
        return pd.read_parquet(pr), pd.read_parquet(pv)
    if len(tickers) == 0:
        return pd.DataFrame(), pd.DataFrame()
    import yfinance as yf
    rets, dvs = [], []
    tickers = sorted(set(tickers))
    for i in range(0, len(tickers), 80):
        ch = tickers[i:i + 80]
        for attempt in range(3):
            try:
                d = yf.download(ch + ["SPY"], start="1999-01-01", end="2026-12-30", auto_adjust=False, progress=False,
                                threads=True, group_by="column")
                break
            except Exception as e:  # noqa: BLE001
                log("yahoo retry", attempt, e)
                time.sleep(10)
        else:
            continue
        d.index = pd.DatetimeIndex(d.index).tz_localize(None).normalize()
        adj = d["Adj Close"].astype(float)
        adj = adj.where(adj > 0)
        r = adj.pct_change(fill_method=None)
        r = r.where((r > -0.9) & (r < 3.0))
        dv = (d["Close"].astype(float) * d["Volume"].astype(float))
        rets.append(r.drop(columns=["SPY"], errors="ignore"))
        dvs.append(dv.drop(columns=["SPY"], errors="ignore"))
        time.sleep(2)
    R_ = pd.concat(rets, axis=1) if rets else pd.DataFrame()
    V_ = pd.concat(dvs, axis=1) if dvs else pd.DataFrame()
    R_ = R_.loc[:, R_.notna().sum() > 20]
    V_ = V_.reindex(columns=R_.columns)
    R_.columns = [str(c) for c in R_.columns]
    V_.columns = [str(c) for c in V_.columns]
    R_.to_parquet(pr)
    V_.to_parquet(pv)
    return R_, V_


missing = sorted(set(adds.ytk) - set(STK.columns))
YR, YV = yahoo_panel(missing, "sp500_adds_yahoo")
log("S&P add prices: panel", int(adds.ytk.isin(STK.columns).sum()), "yahoo", int(adds.ytk.isin(YR.columns).sum()))
spy = RET["SPY"].reindex(cal_spy)


def stock_series(t):
    if t in STK.columns:
        return STK[t].reindex(cal_spy), STKDV[t].reindex(cal_spy)
    if t in YR.columns:
        return YR[t].reindex(cal_spy), YV[t].reindex(cal_spy)
    return None, None


def index_event_study(events: pd.DataFrame, bench: pd.Series, getter, sign_runup=+1, sign_rev=-1,
                      vol_check=True, cost_stock=COST_STOCK, cost_bench=1.0, label=""):
    """events: columns E (effective date = first trading day after the index trade at close E-1), A (announcement, may be NaT).
    Returns per-event table and daily long-short strategy series for run-up (A+1 close -> E-1 close) and
    reversal (E-1 close -> E+4 close / E+19 close)."""
    rows, ex = [], {"no_price": 0, "no_volume_spike": 0, "bad_E": 0}
    n = len(cal_spy)
    xs = {}
    for _, ev in events.iterrows():
        r, dv = getter(ev["tk"])
        if r is None:
            ex["no_price"] += 1
            continue
        pE = int(tpos([ev["E"]])[0])
        if pE < 70 or pE + 21 >= n or cal_spy[pE] != ev["E"]:
            ex["bad_E"] += 1
            continue
        x = (r - bench)
        if x.iloc[pE - 25: pE + 21].isna().mean() > 0.2:
            ex["no_price"] += 1
            continue
        spike = np.nan
        if dv is not None:
            base_dv = dv.iloc[pE - 66: pE - 6].median()
            spike = float(dv.iloc[pE - 1] / base_dv) if base_dv and base_dv > 0 else np.nan
        if vol_check and not (spike >= 2.0):
            ex["no_volume_spike"] += 1
            continue
        row = {"tk": ev["tk"], "E": ev["E"], "A": ev.get("A", pd.NaT), "spike_Em1": spike}
        car = x.iloc[pE - 20: pE + 21].values
        row["car_path"] = car
        pa1 = np.nan
        if pd.notna(ev.get("A", pd.NaT)):
            pA = int(tpos([ev["A"]])[0])
            pa1 = pA + 1                                   # first trading day after the announcement date
            row["ann_ret"] = float(x.iloc[pa1])            # close of last trading day <= A  ->  close of A+1
            row["runup"] = float(x.iloc[pa1 + 1: pE].sum()) if pa1 + 1 <= pE - 1 else np.nan
            row["runup_days"] = int(pE - 1 - pa1)
        row["rev5"] = float(x.iloc[pE: pE + 5].sum())
        row["rev20"] = float(x.iloc[pE: pE + 20].sum())
        row["pa1"], row["pE"] = pa1, pE
        rows.append(row)
        xs[(ev["tk"], ev["E"])] = x
    tab = pd.DataFrame(rows)
    if tab.empty:
        return tab, {}, ex
    # daily strategy series: equal-weight across active events; W over event columns + benchmark
    strat = {}
    for nm, rng_fn, sgn in [("runup", lambda rw: (rw["pa1"] + 1, rw["pE"] - 1), sign_runup),
                            ("rev5", lambda rw: (rw["pE"], rw["pE"] + 4), sign_rev),
                            ("rev20", lambda rw: (rw["pE"], rw["pE"] + 19), sign_rev)]:
        act = np.zeros((n, len(tab)))
        Rm = np.full((n, len(tab)), np.nan)
        for j, rw in tab.reset_index(drop=True).iterrows():
            if nm == "runup" and (pd.isna(rw["pa1"]) or rw["pa1"] + 1 > rw["pE"] - 1):
                continue
            a, b = rng_fn(rw)
            a, b = int(a), int(b)
            act[a:b + 1, j] = 1.0          # realised days a..b  -> formation days a-1..b-1
            xx = xs[(rw["tk"], rw["E"])]
            Rm[:, j] = (xx + bench).values  # stock return
        nact = act.sum(axis=1)
        w_real = np.where(nact[:, None] > 0, act / np.maximum(nact[:, None], 1), 0.0) * sgn   # weight on realised day
        Wf = pd.DataFrame(np.roll(w_real, -1, axis=0), index=cal_spy)                         # formation-date weights
        Wf.iloc[-1] = 0.0
        Rdf = pd.DataFrame(Rm, index=cal_spy).fillna(0.0)
        Wf["BENCH"] = -Wf.sum(axis=1)
        Rdf["BENCH"] = bench.fillna(0.0).values
        costs = {c: cost_stock for c in Wf.columns if c != "BENCH"}
        costs["BENCH"] = cost_bench
        g, nt = net_series(Wf, Rdf, costs)
        strat[nm] = {"daily": stats_block(g, nt, W=Wf, R=Rdf,
                                          periods={"all": (None, None), "2000_2008": (None, "2008-12-31"),
                                                   "2009_2014": ("2009-01-01", "2014-12-31"),
                                                   "2015_2026": ("2015-01-01", None), "2019_2026": ("2019-01-01", None)}),
                     "_g": g, "_n": nt}
    return tab, strat, ex


ev_sp = pd.DataFrame({"tk": adds.ytk.values, "E": adds.date.values, "A": adds.ann.values})
tab_sp, strat_sp, ex_sp = index_event_study(ev_sp, spy, stock_series, label="sp500_adds")
SP_PER = {"all": (None, None), "2000_2008": ("2000-01-01", "2008-12-31"), "2009_2014": ("2009-01-01", "2014-12-31"),
          "2015_2026": ("2015-01-01", None), "2019_2026": ("2019-01-01", None)}
sp_out = {"n_events_input": int(len(ev_sp)), "excluded": ex_sp, "n_events_used": int(len(tab_sp))}
tsp = tab_sp.set_index("E").sort_index()
for nm in ["ann_ret", "runup", "rev5", "rev20"]:
    if nm in tsp:
        sp_out[nm] = event_stats(tsp[nm], SP_PER)
sp_out["strategies"] = {k: strip(v) for k, v in strat_sp.items()}
sp_out["median_runup_days"] = float(tsp["runup_days"].median()) if "runup_days" in tsp else None
P2["sp500_additions"] = sp_out
VARIANTS += ["S&P add run-up (long)", "S&P add reversal 5d (short)", "S&P add reversal 20d (short)"]
log("S&P adds done")

# ---------------- (c) Nasdaq-100 annual (December) deletions, 2015-2026: QQQ trackers sell at the close of E-1
NDR = pd.read_csv(CACHE / "dl_ndx" / "removals.csv", parse_dates=["effective_date", "last_index_day"])
ndr_all = NDR[NDR.reason == "annual"].copy()
ndr = ndr_all[ndr_all.yahoo_symbol.notna()].copy()          # rows the dataset author could price on Yahoo
ndr["ytk"] = ndr["yahoo_symbol"].astype(str).str.replace(".", "-", regex=False)
NY, NV = yahoo_panel(sorted(set(ndr.ytk) - set(STK.columns) - set(YR.columns)), "ndx_deletions_yahoo")


def stock_series_ndx(t):
    if t in STK.columns:
        return STK[t].reindex(cal_spy), STKDV[t].reindex(cal_spy)
    if t in YR.columns:
        return YR[t].reindex(cal_spy), YV[t].reindex(cal_spy)
    if t in NY.columns:
        return NY[t].reindex(cal_spy), NV[t].reindex(cal_spy)
    return None, None


# announcement: the Friday one week before the last index day (Nasdaq announces annual changes on the 2nd Friday of
# December after the close; the index trade is at the close of the 3rd Friday = last_index_day)
pl = tpos(ndr["last_index_day"])
ndr["A"] = [cal_spy[p - 5] for p in pl]
qqq = RET["QQQ"].reindex(cal_spy)
ev_nd = pd.DataFrame({"tk": ndr.ytk.values, "E": ndr.effective_date.values, "A": ndr.A.values})
tab_nd, strat_nd, ex_nd = index_event_study(ev_nd, qqq, stock_series_ndx, sign_runup=-1, sign_rev=+1, vol_check=True)
ND_PER = {"all_2015_2026": (None, None), "2015_2020": (None, "2020-12-31"), "2021_2026": ("2021-01-01", None)}
nd_out = {"n_annual_deletions_total": int(len(ndr_all)), "n_events_input": int(len(ev_nd)), "excluded": ex_nd, "n_events_used": int(len(tab_nd)),
          "announcement_weekday_check": pd.Series([pd.Timestamp(a).day_name() for a in ndr.A]).value_counts().to_dict()}
tnd = tab_nd.set_index("E").sort_index() if len(tab_nd) else pd.DataFrame()
for nm in ["ann_ret", "runup", "rev5", "rev20"]:
    if nm in tnd:
        nd_out[nm + "_vs_QQQ"] = event_stats(tnd[nm], ND_PER)
nd_out["strategies"] = {k: {"daily": stats_block(v["_g"], v["_n"], periods={"all": (None, None), "2021_2026": ("2021-01-01", None)})}
                        for k, v in strat_nd.items()}
P2["ndx_annual_deletions"] = nd_out
VARIANTS += ["NDX deletion run-down (short)", "NDX deletion rebound 5d", "NDX deletion rebound 20d"]
OUT["part2_index_reconstitution"] = P2
log("NDX done")

# ============================================================================ extra diagnostics
DIAG = {}


def connected_kernel(R2, k_sig=4, taus=range(-3, 6), periods=None):
    """Connected response <s r(tau)> - <s><r(tau)> (Wick-ordered: removes the unconditional calendar mean of each day)."""
    _, df = response_kernel(R2, k_sig, taus)
    idx = R2.index
    ym, ps, pe = month_struct(idx)
    D = drift(R2.iloc[:, 0].values, R2.iloc[:, 1].values, ym)
    m = pe == k_sig
    s = pd.Series(-np.sign(D[m]), index=ym[m])
    df = df.copy()
    df["s"] = s.reindex(df["ref"]).values
    df["r"] = df["v"] / df["s"]
    out = {}
    for k, (a, b) in (periods or {"design_le2012": (None, "2012-12-31"), "valid_2013_2026": ("2013-01-01", None),
                                  "post_HMM_sample_2023_04": ("2023-04-01", None)}).items():
        dd = df.set_index("date").sort_index().loc[a:b]
        res = {}
        for t, g in dd.groupby("tau"):
            vc = g["s"] * (g["r"] - g["r"].mean())          # connected part
            res[int(t)] = {"raw_bp": float(g["v"].mean() * 1e4), "raw_t": float(g["v"].mean() / g["v"].std() * np.sqrt(len(g))),
                           "conn_bp": float(vc.mean() * 1e4), "conn_t": float(vc.mean() / vc.std() * np.sqrt(len(g))),
                           "uncond_spread_bp": float(g["r"].mean() * 1e4), "mean_s": float(g["s"].mean()), "n": int(len(g))}
        out[k] = res
    return out


DIAG["connected_kernel_SPY_IEF_sigT-4"] = connected_kernel(R_si, 4, range(-3, 6))
DIAG["connected_kernel_SPY_TLT_sigT-4"] = connected_kernel(R_st, 4, range(-3, 6))
DIAG["note_tau_plus1"] = ("tau=+1 (first trading day of the next month) relaxation is a POST-HOC kernel feature (seen in the "
                          "validation kernel; the design kernel had it at t=-1.8 alongside tau=+4); it is not a pre-registered rule.")
# primary: design period without 2008 and per-event stats by year
ev_p = S_si["primary"]["_ev"]
DIAG["primary_design_ex2008"] = event_stats(ev_p[(ev_p.index.year != 2008)], {"design_ex2008": (None, "2012-12-31")})
DIAG["primary_events_by_year_mean_bp"] = {int(k): round(float(v) * 1e4, 1) for k, v in ev_p.groupby(ev_p.index.year).mean().items()}


def clustered(ev: pd.Series, key):
    g = ev.groupby(key).mean()
    return {"n_clusters": int(len(g)), "mean_bp": float(g.mean() * 1e4), "t_clustered": float(g.mean() / g.std() * np.sqrt(len(g)))}


if len(tab_nd):
    tt = tab_nd.set_index("E")
    DIAG["ndx_deletions_clustered_by_year"] = {nm: clustered(tt[nm].dropna(), tt[nm].dropna().index.year)
                                               for nm in ["ann_ret", "runup", "rev5", "rev20"]}
if len(tab_sp):
    tt = tab_sp.set_index("E")
    DIAG["sp500_adds_clustered_by_effective_date"] = {}
    for nm in ["ann_ret", "runup", "rev5", "rev20"]:
        x = tt[nm].dropna()
        for per, (a, b) in {"2000_2014": ("2000-01-01", "2014-12-31"), "2015_2026": ("2015-01-01", None)}.items():
            xx = x.sort_index().loc[a:b]
            if len(xx) > 5:
                DIAG["sp500_adds_clustered_by_effective_date"][f"{nm}_{per}"] = clustered(xx, xx.index)
# Russell: pre-minus-post per event, validation vs placebo distribution (other months, same windows)
comb = (ev_iwm["pre_-4..0"] - ev_iwm["post_+1..+5"]).dropna()
plc = (ev_plc["pre_-4..0"] - ev_plc["post_+1..+5"]).dropna()
rr = {}
for per, (a, b) in RUS_PER.items():
    x = comb.loc[a:b]
    pl_ = plc.loc[a:b].values
    boot = np.array([rng.choice(pl_, size=len(x), replace=True).mean() for _ in range(20000)])
    rr[per] = {"n": int(len(x)), "mean_bp": float(x.mean() * 1e4), "t": float(x.mean() / x.std() * np.sqrt(len(x))),
               "placebo_mean_bp": float(pl_.mean() * 1e4), "p_vs_placebo_one_sided": float((boot >= x.mean()).mean())}
DIAG["russell_pre_minus_post_vs_placebo"] = rr
OUT["diagnostics"] = DIAG
log("diagnostics done")

# ============================================================================ figures
fig, ax = plt.subplots(2, 2, figsize=(13, 9))
# (a) response kernel SPY/IEF
for k, c in [("design_le2012", "tab:blue"), ("valid_2013_2026", "tab:red")]:
    kk = K8[k]
    taus = sorted(kk)
    ax[0, 0].errorbar(taus, [kk[t]["mean_bp"] for t in taus],
                      yerr=[2 * kk[t]["mean_bp"] / kk[t]["t"] if kk[t]["t"] else 0 for t in taus],
                      marker="o", capsize=3, color=c, label=k)
ax[0, 0].axhline(0, color="k", lw=0.5)
ax[0, 0].axvspan(-3.5, 0.5, color="grey", alpha=0.15)
ax[0, 0].set_title("Response chi(tau): -sign(60/40 drift at T-8) x (SPY-IEF) on day tau\n(tau=0 last trading day; shaded = primary window)")
ax[0, 0].set_xlabel("trading day relative to month-end")
ax[0, 0].set_ylabel("bp per day (+-2 se)")
ax[0, 0].legend()
# (b) cumulative net returns
for nm, s, c in [("primary SPY/IEF (net)", S_si["primary"]["_net"], "k"),
                 ("SPY/TLT (net)", S_st["primary"]["_net"], "tab:green"),
                 ("ES/ZN (net)", S_fut["primary"]["_net"], "tab:orange"),
                 ("placebo mid-month (net)", S_si["PLACEBO_midmonth_days9-12"]["_net"], "tab:grey"),
                 ("reversal T+1..T+3 (net)", S_si["reversal_T+1..T+3"]["_net"], "tab:purple")]:
    ax[0, 1].plot(s.cumsum().index, s.cumsum().values * 100, label=nm, color=c, lw=1.2)
ax[0, 1].axvline(pd.Timestamp("2013-01-01"), color="r", ls="--", lw=0.8)
ax[0, 1].axvline(pd.Timestamp("2023-04-01"), color="m", ls=":", lw=0.8)
ax[0, 1].set_title("Month-end rebalancing front-run: cumulative net return (%, sum of daily)")
ax[0, 1].legend(fontsize=8)
# (c) long history yearly
cumL = nL.cumsum() * 100
ax[1, 0].plot(cumL.index, cumL.values, color="k", lw=1)
ax[1, 0].set_title("Long history: French MKT vs synthetic 10y CMT, primary rule (net, %)")
ax[1, 0].axvline(pd.Timestamp("2013-01-01"), color="r", ls="--", lw=0.8)
# (d) event-time CARs for S&P additions and NDX deletions
tau = np.arange(-20, 21)
for lab, tab_, c in [("S&P 500 adds 2000-2014", tab_sp[tab_sp.E < "2015-01-01"] if len(tab_sp) else tab_sp, "tab:blue"),
                     ("S&P 500 adds 2015-2026", tab_sp[tab_sp.E >= "2015-01-01"] if len(tab_sp) else tab_sp, "tab:red"),
                     ("NDX annual deletions 2015-2026", tab_nd, "tab:green")]:
    if len(tab_):
        paths = np.vstack(tab_["car_path"].values)
        car = np.nancumsum(np.nanmean(paths, axis=0)) * 100
        car = car - car[19]       # normalise to 0 at the close of E-1 (index trade)
        ax[1, 1].plot(tau, car, label=f"{lab} (n={len(tab_)})", color=c)
ax[1, 1].axvline(-0.5, color="k", lw=0.5)
ax[1, 1].axhline(0, color="k", lw=0.5)
ax[1, 1].set_title("Index events: mean cumulative return vs SPY/QQQ (%, 0 at close of E-1)")
ax[1, 1].set_xlabel("trading days relative to effective date E (index trade at close E-1)")
ax[1, 1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(RES / "fig_N16_forced_flows.png", dpi=120)
plt.close()

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for lab, ev_, c in [("IWM-SPY 2000-2012", ev_iwm.loc[:"2012-12-31"], "tab:blue"), ("IWM-SPY 2013-2026", ev_iwm.loc["2013-01-01":], "tab:red")]:
    paths = []
    for d in ev_.index:
        p0 = x_iwm.index.get_loc(d)
        if p0 + 10 < len(x_iwm):
            paths.append(x_iwm.iloc[p0 - 10: p0 + 11].values)
    paths = np.vstack(paths)
    ax[0].plot(range(-10, 11), np.cumsum(paths.mean(axis=0)) * 100, label=f"{lab} (n={len(paths)})", color=c, marker=".")
ax[0].axvline(0, color="k", lw=0.5)
ax[0].set_title("Russell reconstitution: cumulative IWM-SPY (%), day 0 = recon day")
ax[0].legend(fontsize=8)
for k, c in [("1962_1989", "tab:grey"), ("1990_2012", "tab:blue"), ("2013_2026", "tab:red")]:
    kk = P1["long_history_MKT_B10"]["response_kernel_sigT-4"][k]
    taus = sorted(kk)
    ax[1].plot(taus, [kk[t]["mean_bp"] for t in taus], marker="o", color=c, label=k)
ax[1].axhline(0, color="k", lw=0.5)
ax[1].set_title("Long-history response chi(tau) (MKT - synthetic 10y), signal at T-4")
ax[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(RES / "fig_N16_russell_longhistory.png", dpi=120)
plt.close()

OUT["n_variants_tried"] = len(VARIANTS)
OUT["variants"] = VARIANTS
OUT["meta"]["runtime_s"] = round(time.time() - t0, 1)
core.save_json(strip(OUT), NAME)
log("saved", RES / f"{NAME}.json", "variants:", len(VARIANTS))


# ============================================================================ console summary
def line(lab, d, per):
    x = d["daily"].get(per)
    if not x:
        return
    print(f"{lab:48s} {per:24s} SRg={x['sharpe_gross']:5.2f} SRn={x['sharpe_net']:5.2f} t={x['t_nw_gross']:5.2f} "
          f"a={x['ff_alpha_ann_pct']:6.2f}% ta={x['ff_alpha_t'] if x['ff_alpha_t'] is not None else np.nan:5.2f} "
          f"BE={x['breakeven_bps'] if x['breakeven_bps'] is not None else np.nan:6.1f}bp DD={x['maxdd_net_pct']:6.1f}%")


for nm, suite in [("SPY/IEF", S_si), ("SPY/TLT", S_st), ("ES/ZN", S_fut)]:
    for k, v in suite.items():
        if k.startswith("_"):
            continue
        for per in ["design_le2012", "valid_2013_2026", "recent_2015_2026", "post_HMM_sample_2023_04"]:
            line(f"{nm} {k}", v, per)
        if "events" in v and "valid_2013_2026" in v["events"]:
            e = v["events"]["valid_2013_2026"]
            print(f"{'':48s} events valid: n={e['n']} mean={e['mean_bp']:.1f}bp t={e['t']:.2f} hit={e['hit']:.2f}")
for k, v in P_thr.items():
    for per in ["design_le2012", "valid_2013_2026"]:
        line(f"thr {k}", v, per)
print("long history:", {k: (round(v["sharpe_net"], 2), round(v["t_nw_gross"], 2)) for k, v in
                        P1["long_history_MKT_B10"]["primary"]["daily"].items()})
print("perm:", perm)
print("HMM reg SPY/IEF:", P1["SPY_IEF"]["HMM_regression"])
print("incremental:", P1["SPY_IEF"]["primary"]["incremental_alpha"])
print("russell:", P2["russell"]["IWM_minus_SPY"])
print("russell rule:", rus_trade)
print("sp500:", {k: sp_out.get(k) for k in ["n_events_used", "excluded", "ann_ret", "runup", "rev5", "rev20"]})
print("ndx:", {k: nd_out.get(k) for k in nd_out if k != "strategies"})
print("connected kernel SPY/IEF:", {k: {t: (round(v["raw_bp"], 1), round(v["conn_bp"], 1), round(v["conn_t"], 2)) for t, v in kk.items()}
                                     for k, kk in DIAG["connected_kernel_SPY_IEF_sigT-4"].items()})
print("connected kernel SPY/TLT:", {k: {t: (round(v["raw_bp"], 1), round(v["conn_bp"], 1), round(v["conn_t"], 2)) for t, v in kk.items()}
                                     for k, kk in DIAG["connected_kernel_SPY_TLT_sigT-4"].items()})
print("diag:", {k: v for k, v in DIAG.items() if not k.startswith("connected")})
