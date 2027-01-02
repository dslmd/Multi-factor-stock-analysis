#!/usr/bin/env python3
"""N4 leverage_timing_kelly -- timing leverage with the one-loop (volatility-drag) correction in mind.

Physics framing ("loop expansion" of the growth rate)
-----------------------------------------------------
Daily log growth of a daily-rebalanced exposure L to an asset with excess return x_t (cash at rf):
    log(1 + rf + L x) = rf + L x  -  L^2 x^2 / 2  +  L^3 x^3 / 3  -  L^4 x^4 / 4 ...
                          tree       one loop       two loops       three loops
One-loop Kelly: g(L) = L mu - L^2 sigma^2 / 2  ->  L* = mu / sigma^2 ;  vol drag of a constant-L product = L^2 sigma^2 / 2.
For a TIMED leverage path h_t versus CONSTANT leverage hbar = <h_t> (same average leverage), to one loop:
    Delta g = Cov(h_t, x_t)                              tree: timing of the MEAN
            - Var(h_t) <x_t^2> / 2                       one loop, Jensen penalty of variable leverage (always <= 0)
            - Cov(h_t^2, x_t^2) / 2                      one loop, volatility timing (> 0 if leverage is low when x^2 is high)
            + higher loops - Delta(trading costs)
The script measures each term on data.

PRE-REGISTRATION (fixed from theory / literature before any validation-period number was computed)
--------------------------------------------------------------------------------------------------
Rules produce a target effective leverage L_t at the close of day t using data <= t:
 a1  vol target, 21-day RMS vol:    L_t = min(LMAX, sigma_bar / sigma21_t)
 a2  vol target, EWMA(0.94) vol:    L_t = min(LMAX, sigma_bar / sigmaE_t)          (RiskMetrics lambda)
 a2x2  same with target 2*sigma_bar (sensitivity: average leverage closer to a 2-3x holder's)
 b   Kelly with constant mean:      L_t = clip(mu_bar / sigmaE_t^2, 0, LMAX)       (Moreira-Muir 1/variance weights)
 c   trend filter (Gayed-Bilello 2016 'Leverage for the Long Run'): LMAX if index > 200-day SMA else T-bills
 d   VIX filter: LMAX if VIX < trailing 252-day median (incl. today) else T-bills
 e   a2 x c   : min(LMAX, sigma_bar/sigmaE_t) if index > SMA200 else 0
 e2  a2x2 x c
sigma_bar = std of daily index price returns, mu_bar = mean daily index total excess return, both on the design
period (index history up to 2007-12-31: ^GSPC 1928-2007, ^NDX 1985-2007, ^SOX 1994-2007). The same index parameters
are used for the actual LETFs (validation 2017-2026), so every validation result is out of sample.
LMAX = product leverage (3 for TQQQ/UPRO/SOXL/synthetic 3x, 2 for QLD/SSO). Position = h_t = L_t / LMAX of the product,
rest in T-bills (RF), rebalanced daily to target, cost charged on drift-adjusted turnover.
Execution: skip=1 (signal at close t, trade at close t+1) is PRIMARY; skip=0 (trade at close t, needs a 15:50 MOC
proxy of the close; VIX closes 16:15, so skip=0 is mildly optimistic for rule d) is reported for comparison.
Synthetic LETF: r_L = L*(r_price + dy/252) - (L-1)*(RF + 0.5%/252) - 0.9%/252 (dy: Shiller D/P for the S&P 500;
QQQ-implied for ^NDX; constant 1% for ^SOX). Costs per unit of product weight traded: TQQQ/UPRO/synthetic 2 bp,
SOXL/QLD/SSO 3 bp.
The honest test: timed vs CONSTANT leverage with the SAME AVERAGE leverage over the same window (ex-post matched),
plus a vol-matched constant and the alpha vs the 1x underlying (Moreira-Muir style).

DATA NOTE: y3_daily_ret / y3_daily_ret_on drop every Monday / post-holiday return since 2014-09 (the build computes
pct_change on a panel with crypto weekend rows). This script recomputes returns per ticker on its own calendar.
"""
from __future__ import annotations

import sys
import time
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402
from data_terms import private_figure  # noqa: E402

CACHE = ROOT / "data" / "cache_N4"
CACHE.mkdir(exist_ok=True)
RES = ROOT / "results"
T0 = time.time()

# ============================================================================ PRE-REGISTERED PARAMETERS
VOL_WIN = 21
EWMA_LAMBDA = 0.94
SMA_WIN = 200
VIX_WIN = 252
SPREAD = 0.005          # financing spread over RF on borrowed notional (per year)
FEE = 0.009             # synthetic LETF expense ratio (per year)
NDX_DY_PRE1999 = 0.005  # approximate ^NDX dividend yield before QQQ existed
SOX_DY = 0.010          # approximate ^SOX dividend yield (constant)
QQQ_ER = 0.0020
DESIGN_END = "2007-12-31"
RULES = ["a1_vt21", "a2_vtewma", "a2x2_vtewma_2sig", "b_kelly_ewma", "c_sma200", "d_vix_median",
         "e_vtewma_x_sma200", "e2_vtewma2sig_x_sma200"]
SKIPS = (1, 0)
N_BOOT = 500
N_PLACEBO = 200
BOOT_BLOCK = 63
CRASHES = [("2000-03-01", "2002-12-31"), ("2007-10-01", "2009-03-31"), ("2020-02-15", "2020-04-30"),
           ("2022-01-01", "2022-12-31"), ("1929-09-01", "1932-07-31"), ("1987-10-01", "1987-12-31")]

SERIES = {
    # synthetic daily-rebalanced 3x products built from index price returns + approximate dividend yield
    "SYN_SPX3": dict(kind="syn", index="^GSPC", lprod=3, cost_bp=2.0, start="1929-01-02",
                     design=("1929-01-01", "2007-12-31"), valid=("2008-01-01", "2026-12-31")),
    "SYN_NDX3": dict(kind="syn", index="^NDX", lprod=3, cost_bp=2.0, start="1986-08-01",
                     design=("1986-08-01", "2007-12-31"), valid=("2008-01-01", "2026-12-31")),
    "SYN_SOX3": dict(kind="syn", index="^SOX", lprod=3, cost_bp=2.0, start="1995-03-01",
                     design=("1995-03-01", "2007-12-31"), valid=("2008-01-01", "2026-12-31")),
    # actual leveraged ETFs (signals from the underlying index; parameters from the index design period <= 2007)
    "TQQQ": dict(kind="act", product="TQQQ", und="QQQ", index="^NDX", lprod=3, cost_bp=2.0, start="2010-03-01",
                 design=("2010-03-01", "2016-12-31"), valid=("2017-01-01", "2026-12-31")),
    "QLD": dict(kind="act", product="QLD", und="QQQ", index="^NDX", lprod=2, cost_bp=3.0, start="2006-07-03",
                design=("2006-07-03", "2016-12-31"), valid=("2017-01-01", "2026-12-31")),
    "UPRO": dict(kind="act", product="UPRO", und="SPY", index="^GSPC", lprod=3, cost_bp=2.0, start="2009-07-01",
                 design=("2009-07-01", "2016-12-31"), valid=("2017-01-01", "2026-12-31")),
    "SSO": dict(kind="act", product="SSO", und="SPY", index="^GSPC", lprod=2, cost_bp=3.0, start="2006-07-03",
                design=("2006-07-03", "2016-12-31"), valid=("2017-01-01", "2026-12-31")),
    "SOXL": dict(kind="act", product="SOXL", und="SOXX", index="^SOX", sig="SOXX", lprod=3, cost_bp=3.0,
                 start="2010-04-01", design=("2010-04-01", "2016-12-31"), valid=("2017-01-01", "2026-12-31")),
}
SUBPERIODS = {
    "SYN_SPX3": [("1929-01-01", "1949-12-31"), ("1950-01-01", "1989-12-31"), ("1990-01-01", "2007-12-31"),
                 ("2008-01-01", "2016-12-31"), ("2017-01-01", "2026-12-31")],
    "SYN_NDX3": [("1986-08-01", "1999-12-31"), ("2000-01-01", "2007-12-31"), ("2008-01-01", "2016-12-31"),
                 ("2017-01-01", "2026-12-31")],
    "SYN_SOX3": [("1995-03-01", "2007-12-31"), ("2008-01-01", "2016-12-31"), ("2017-01-01", "2026-12-31")],
}
for k in ["TQQQ", "QLD", "UPRO", "SSO", "SOXL"]:
    SUBPERIODS[k] = [(SERIES[k]["start"], "2016-12-31"), ("2017-01-01", "2020-12-31"), ("2021-01-01", "2026-12-31")]


# ============================================================================ data
C = core.load("y3_daily_close")
A = core.load("y3_daily_adjclose")


def price(t: str) -> pd.Series:
    s = C[t].dropna()
    return s[s > 0]


def total_ret(t: str) -> pd.Series:
    """Correct per-ticker calendar total return (y3_daily_ret drops post-weekend days since 2014)."""
    a = A[t].dropna()
    a = a[a > 0]
    r = a.pct_change().dropna()
    return r.where((r > -0.95) & (r < 3.0)).dropna()


def rf_series() -> pd.Series:
    rf = core.factors("d")["RF"].dropna()
    irx = price("^IRX") / 100.0 / 252.0
    ext = irx.loc[irx.index > rf.index.max()]
    return pd.concat([rf, ext]).sort_index()


RF_ALL = rf_series()
_RF_CUM = np.log1p(RF_ALL).cumsum()


def rf_on(dates: pd.DatetimeIndex) -> pd.Series:
    """RF compounded between consecutive dates of the given calendar (French daily RF has Saturdays until 1952)."""
    c = _RF_CUM.reindex(_RF_CUM.index.union(dates)).ffill().reindex(dates)
    r = np.expm1(c.diff())
    r.iloc[0] = RF_ALL.reindex([dates[0]], method="ffill").iloc[0]
    return r.ffill()


_F = core.factors("d")
_FCOLS = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]


_F_CUM = np.log1p(_F[_FCOLS].fillna(0.0)).cumsum()
_F_AVAIL = _F[_FCOLS].notna().cumsum()
_FX_CACHE: dict = {}


def _factors_on(idx: pd.DatetimeIndex):
    key = (str(idx[0]), str(idx[-1]), len(idx))
    if key not in _FX_CACHE:
        c = _F_CUM.reindex(_F_CUM.index.union(idx)).ffill().reindex(idx)
        a = _F_AVAIL.reindex(_F_AVAIL.index.union(idx)).ffill().reindex(idx)
        Fx = np.expm1(c.diff())
        da = a.diff()
        Fx = Fx[da["MKT"] > 0]
        rmw_ok = bool((da["RMW"].reindex(Fx.index) > 0).mean() > 0.95)
        _FX_CACHE[key] = (Fx, rmw_ok)
    return _FX_CACHE[key]


def ff_alpha_aligned(ex: pd.Series) -> dict:
    """FF5+UMD+STR alpha (FF3+UMD+STR before 1963) with daily factors compounded onto the strategy calendar."""
    ex = ex.loc[:_F.index.max()]
    Fx, rmw_ok = _factors_on(ex.index)
    cols = _FCOLS if rmw_ok else ["MKT", "SMB", "HML", "UMD", "STR"]
    df = pd.concat([ex.rename("y"), Fx[cols]], axis=1, join="inner").dropna()
    if len(df) < 60:
        return {"alpha_ann": np.nan, "alpha_t": np.nan, "n": len(df)}
    m = hac_reg(df["y"].values, df[cols].values)
    return {"alpha_ann": float(m.params[0] * 252), "alpha_t": float(m.tvalues[0]),
            "betas": {c_: round(float(b), 3) for c_, b in zip(cols, m.params[1:])}, "r2": float(m.rsquared),
            "n": int(len(df)), "model": "+".join(cols)}


def spx_dy(dates: pd.DatetimeIndex) -> pd.Series:
    sh = pd.read_csv(CACHE / "shiller_sp500_monthly.csv", parse_dates=["Date"])
    s = pd.Series((sh["Dividend"] / sh["SP500"]).values, index=sh["Date"].dt.to_period("M")).dropna()
    per = pd.period_range(s.index.min(), dates.max().to_period("M"), freq="M")
    s = s.reindex(per).ffill()
    return pd.Series(s.reindex(dates.to_period("M")).values, index=dates)


def ndx_dy(dates: pd.DatetimeIndex) -> pd.Series:
    """QQQ-implied yearly yield (QQQ total - NDX price + expense ratio), 3y centred mean, clipped to [0, 2%]."""
    q = total_ret("QQQ")
    n = price("^NDX").pct_change().dropna()
    d = pd.concat([q, n], axis=1, keys=["q", "n"], sort=True).dropna()
    g = (1 + d).groupby(d.index.year).prod() - 1
    cnt = d.groupby(d.index.year).size()
    y = (g["q"] - g["n"] + QQQ_ER).where(cnt > 150)
    y = y.rolling(3, center=True, min_periods=1).mean().clip(0, 0.02)
    years = pd.Index(sorted(set(dates.year)))
    out = y.reindex(years)
    out[years < 2000] = NDX_DY_PRE1999
    out = out.ffill().bfill()
    return pd.Series(out.reindex(dates.year).values, index=dates)


def vix_series() -> pd.Series:
    return core.vix().dropna()


VIX = vix_series()


# ============================================================================ signals
def ewma_var(r: pd.Series, lam: float = EWMA_LAMBDA, init: int = VOL_WIN) -> pd.Series:
    x = r.values.astype(float) ** 2
    out = np.full(len(x), np.nan)
    if len(x) > init:
        s = x[:init].mean()
        out[init - 1] = s
        for t in range(init, len(x)):
            s = lam * s + (1 - lam) * x[t]
            out[t] = s
    return pd.Series(out, index=r.index)


def rule_leverage(rule: str, P: pd.Series, r: pd.Series, sbar: float, mubar: float, lmax: float) -> pd.Series:
    """Target effective leverage at close t from data <= t (index level P, index price return r; signal calendar)."""
    r = r.reindex(P.index)
    s21 = np.sqrt((r ** 2).rolling(VOL_WIN, min_periods=VOL_WIN).mean())
    vE = ewma_var(r.fillna(0.0))
    sE = np.sqrt(vE)
    sma = P.rolling(SMA_WIN, min_periods=SMA_WIN).mean()
    trend = (P > sma).astype(float).where(sma.notna())
    v = VIX.reindex(P.index).ffill(limit=5)
    vmed = v.rolling(VIX_WIN, min_periods=VIX_WIN).median()
    vix_on = (v < vmed).astype(float).where(vmed.notna() & v.notna())
    if rule == "a1_vt21":
        L = np.minimum(lmax, sbar / s21)
    elif rule == "a2_vtewma":
        L = np.minimum(lmax, sbar / sE)
    elif rule == "a2x2_vtewma_2sig":
        L = np.minimum(lmax, 2 * sbar / sE)
    elif rule == "b_kelly_ewma":
        L = (mubar / vE).clip(0, lmax)
    elif rule == "c_sma200":
        L = lmax * trend
    elif rule == "d_vix_median":
        L = lmax * vix_on
    elif rule == "e_vtewma_x_sma200":
        L = np.minimum(lmax, sbar / sE) * trend
    elif rule == "e2_vtewma2sig_x_sma200":
        L = np.minimum(lmax, 2 * sbar / sE) * trend
    else:
        raise ValueError(rule)
    return L


# ============================================================================ simulation & statistics
def simulate(h: np.ndarray, rp: np.ndarray, rf: np.ndarray, cost: float):
    """h: weight in product held during each day (already lagged). Rebalance at each close to the next h."""
    Rg = h * rp + (1 - h) * rf
    drift = h * (1 + rp) / (1 + Rg)
    prev = np.r_[h[0], drift[:-1]]
    TO = np.abs(h - prev)
    Rn = Rg - cost * TO
    return Rn, Rg, TO


def years_of(idx: pd.DatetimeIndex) -> float:
    return max((idx[-1] - idx[0]).days / 365.25 + 1 / 252, 1 / 252)


def basic_stats(R: np.ndarray, rf: np.ndarray, idx: pd.DatetimeIndex) -> dict:
    ex = R - rf
    yrs = years_of(idx)
    lw = np.log1p(R).sum()
    cagr = float(np.exp(lw / yrs) - 1)
    wealth = np.exp(np.cumsum(np.log1p(R)))
    dd = wealth / np.maximum.accumulate(wealth) - 1
    mdd = float(dd.min())
    sd = ex.std(ddof=1)
    return {"cagr": cagr, "vol": float(R.std(ddof=1) * np.sqrt(252)),
            "sharpe": float(ex.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan,
            "max_dd": mdd, "calmar": float(cagr / abs(mdd)) if mdd < 0 else np.nan,
            "mean_ex_ann": float(ex.mean() * 252), "log_growth_ann": float(lw / yrs)}


def hac_reg(y: np.ndarray, X: np.ndarray):
    lags = int(np.floor(4 * (len(y) / 100) ** (2 / 9)))
    m = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return m


def alpha_vs(y_ex: np.ndarray, x_ex: np.ndarray) -> dict:
    m = hac_reg(y_ex, x_ex)
    return {"alpha_ann": float(m.params[0] * 252), "alpha_t": float(m.tvalues[0]), "beta": float(m.params[1]),
            "r2": float(m.rsquared)}


def stat_boot_idx(T: int, B: int, block: int, seed: int):
    rng = np.random.default_rng(seed)
    p = 1.0 / block
    for _ in range(B):
        idx = np.empty(T, dtype=np.int64)
        t = 0
        while t < T:
            s = rng.integers(T)
            n = min(int(rng.geometric(p)), T - t)
            idx[t:t + n] = (s + np.arange(n)) % T
            t += n
        yield idx


def boot_ci(dlog: np.ndarray, exT: np.ndarray, exC: np.ndarray, B: int = N_BOOT, seed: int = 0) -> dict:
    T = len(dlog)
    dg, dsr = np.empty(B), np.empty(B)
    for b, idx in enumerate(stat_boot_idx(T, B, BOOT_BLOCK, seed)):
        dg[b] = dlog[idx].mean() * 252
        a, c = exT[idx], exC[idx]
        dsr[b] = (a.mean() / a.std() - c.mean() / c.std()) * np.sqrt(252)
    return {"dg_ci95": [float(np.percentile(dg, 2.5)), float(np.percentile(dg, 97.5))],
            "dg_p_le0": float((dg <= 0).mean()),
            "dsharpe_ci95": [float(np.percentile(dsr, 2.5)), float(np.percentile(dsr, 97.5))],
            "dsharpe_p_le0": float((dsr <= 0).mean())}


def log_expansion_terms(y: np.ndarray):
    """log(1+y) = y - y^2/2 + rem."""
    return y, -0.5 * y ** 2, np.log1p(y) - y + 0.5 * y ** 2


def evaluate_window(name, rule, skip, S, d, a, b, full_detail: bool):
    """d: DataFrame with columns h, rp, rf, ru (1x underlying total return), Lx (product excess in leverage units)."""
    w = d.loc[a:b]
    if len(w) < 120:
        return None
    idx = w.index
    h, rp, rf, ru = w["h"].values, w["rp"].values, w["rf"].values, w["ru"].values
    cost = S["cost_bp"] * 1e-4
    Rn, Rg, TO = simulate(h, rp, rf, cost)
    hbar = float(h.mean())
    hc = np.full_like(h, hbar)
    Cn, Cg, CTO = simulate(hc, rp, rf, cost)
    # vol-matched constant
    exn = Rn - rf
    sd_prod = (rp - rf).std(ddof=1)
    hv = float(min(exn.std(ddof=1) / sd_prod, 1.0)) if sd_prod > 0 else np.nan
    Vn, _, _ = simulate(np.full_like(h, hv), rp, rf, cost)
    # buy-and-hold product (h = 1, no trading) and 1x underlying
    out = {"start": str(idx[0].date()), "end": str(idx[-1].date()), "n": int(len(w)),
           "avg_leverage": float(hbar * S["lprod"]), "frac_days_h_gt_0": float((h > 1e-9).mean()),
           "timed_net": basic_stats(Rn, rf, idx), "timed_gross": basic_stats(Rg, rf, idx),
           "matched_const_net": basic_stats(Cn, rf, idx), "volmatched_const_net": basic_stats(Vn, rf, idx),
           "volmatched_h": hv, "product_bh": basic_stats(rp, rf, idx), "underlying_1x": basic_stats(ru, rf, idx)}
    out["turnover_per_day"] = float(TO.mean())
    out["turnover_per_year"] = float(TO.mean() * 252)
    out["const_turnover_per_day"] = float(CTO.mean())
    # honest test: timed vs matched constant (same average leverage)
    dlog = np.log1p(Rn) - np.log1p(Cn)
    dlog_g = np.log1p(Rg) - np.log1p(Cg)
    yrs = years_of(idx)
    out["dg_vs_matched_net"] = float(dlog.sum() / yrs)
    out["dg_vs_matched_gross"] = float(dlog_g.sum() / yrs)
    out["dg_t_nw"] = core.nw_tstat(pd.Series(dlog))
    out["dg_vs_volmatched_net"] = float((np.log1p(Rn) - np.log1p(Vn)).sum() / yrs)
    dTO = TO.mean() - CTO.mean()
    out["breakeven_bps_vs_matched"] = float(dlog_g.mean() / dTO * 1e4) if dTO > 0 else np.nan
    # one-loop decomposition of Delta g (product units): y = (R - rf)/(1+rf)
    yT = (Rn - rf) / (1 + rf)
    yC = (Cn - rf) / (1 + rf)
    xP = (rp - rf) / (1 + rf)
    t1T, t2T, t3T = log_expansion_terms(yT)
    t1C, t2C, t3C = log_expansion_terms(yC)
    sc = 252.0
    tree_timing = float(((h - hbar) * xP).mean() * sc)
    cost_diff = float((-(cost * TO - cost * CTO) / (1 + rf)).mean() * sc)
    loop = float((t2T - t2C).mean() * sc)
    # split the loop into the Jensen penalty of variable leverage and the vol-timing (alignment) gain
    x2 = xP ** 2
    jensen = float(-0.5 * h.var() * x2.mean() * sc)
    voltiming = float(-0.5 * np.cov(h ** 2, x2, bias=True)[0, 1] * sc)
    higher = float((t3T - t3C).mean() * sc)
    t_tree = core.nw_tstat(pd.Series((h - hbar) * xP))
    t_loop = core.nw_tstat(pd.Series(t2T - t2C))
    out["decomp_dg_per_252d"] = {"tree_timing_cov": tree_timing, "trading_cost_diff": cost_diff,
                                 "one_loop_total": loop, "one_loop_jensen_penalty": jensen,
                                 "one_loop_vol_timing_gain": voltiming,
                                 "one_loop_cross_terms": loop - jensen - voltiming,
                                 "higher_loops": higher,
                                 "sum": tree_timing + cost_diff + loop + higher,
                                 "exact_dlog_per_252d": float(dlog.mean() * sc),
                                 "t_nw_tree_timing": t_tree, "t_nw_one_loop": t_loop}
    # alpha vs the 1x underlying (Moreira-Muir) and vs FF factors
    ex_u = ru - rf
    out["alpha_vs_underlying_net"] = alpha_vs(Rn - rf, ex_u)
    out["alpha_vs_underlying_gross"] = alpha_vs(Rg - rf, ex_u)
    a_g = out["alpha_vs_underlying_gross"]["alpha_ann"] / 252
    out["breakeven_bps_alpha"] = float(a_g / TO.mean() * 1e4) if TO.mean() > 0 else np.nan
    out["alpha_vs_matched_const_net"] = alpha_vs(Rn - rf, Cn - rf)
    out["ff_alpha_net"] = ff_alpha_aligned(pd.Series(Rn - rf, index=idx))
    # where does the advantage come from? crash windows and first trading days of the month
    s_dlog = pd.Series(dlog, index=idx)
    tot = s_dlog.sum()
    crash_mask = np.zeros(len(idx), bool)
    for ca, cb in CRASHES:
        crash_mask |= (idx >= ca) & (idx <= cb)
    out["share_dg_crash_windows"] = float(s_dlog[crash_mask].sum() / tot) if abs(tot) > 1e-12 else np.nan
    out["frac_days_in_crash_windows"] = float(crash_mask.mean())
    dom = pd.Series(1, index=idx).groupby(idx.to_period("M")).cumsum().values
    out["share_dg_first3_days_of_month"] = float(s_dlog[dom <= 3].sum() / tot) if abs(tot) > 1e-12 else np.nan
    yearly = s_dlog.groupby(idx.year).sum()
    out["dg_by_year_top3"] = {str(k): float(v) for k, v in yearly.sort_values(ascending=False).head(3).items()}
    out["dg_by_year_bottom3"] = {str(k): float(v) for k, v in yearly.sort_values().head(3).items()}
    out["dg_share_top3_years"] = float(yearly.sort_values(ascending=False).head(3).sum() / tot) if abs(tot) > 1e-12 else np.nan
    if full_detail:
        out["boot"] = boot_ci(dlog, Rn - rf, Cn - rf, seed=zlib.crc32(f"{name}|{rule}|{skip}|{a}".encode()))
        # placebo: circularly shift the leverage path (keeps its distribution and persistence, breaks alignment)
        rng = np.random.default_rng(12345)
        T = len(h)
        base = np.log1p(Cn).mean()
        pl = []
        for _ in range(N_PLACEBO):
            k = int(rng.integers(252, max(T - 252, 253)))
            hs = np.roll(h, k)
            Pn, _, _ = simulate(hs, rp, rf, cost)
            pl.append((np.log1p(Pn).mean() - base) * 252)
        pl = np.array(pl)
        actual = dlog.mean() * 252
        out["placebo_circshift"] = {"mean_dg": float(pl.mean()), "sd_dg": float(pl.std()),
                                    "p5": float(np.percentile(pl, 5)), "p95": float(np.percentile(pl, 95)),
                                    "actual_dg_per_252d": float(actual),
                                    "p_value_one_sided": float((pl >= actual).mean())}
    return out


# ============================================================================ build series
def build_series(name: str, S: dict):
    """Returns dict with product returns rp, 1x underlying ru, rf, signal frame (P, r) and design parameters."""
    idx_t = S["index"]
    P_idx = price(idx_t)
    r_idx = P_idx.pct_change().dropna()
    P_idx = P_idx.loc[r_idx.index]
    if idx_t == "^GSPC":
        dy = spx_dy(r_idx.index)
    elif idx_t == "^NDX":
        dy = ndx_dy(r_idx.index)
    else:
        dy = pd.Series(SOX_DY, index=r_idx.index)
    ru_idx = r_idx + dy / 252.0
    rf_idx = rf_on(r_idx.index)
    des = (r_idx.index <= DESIGN_END)
    sbar = float(r_idx[des].std(ddof=1))
    mubar = float((ru_idx - rf_idx)[des].mean())
    par = {"sigma_bar_daily": sbar, "sigma_bar_ann": sbar * np.sqrt(252), "mu_bar_daily": mubar,
           "mu_bar_ann": mubar * 252, "kelly_at_sigma_bar": mubar / sbar ** 2,
           "design_start": str(r_idx.index[0].date()), "design_end": DESIGN_END,
           "mean_dy_ann_design": float(dy[des].mean())}
    if S["kind"] == "syn":
        L = S["lprod"]
        rp = L * ru_idx - (L - 1) * (rf_idx + SPREAD / 252.0) - FEE / 252.0
        frame = pd.DataFrame({"rp": rp, "ru": ru_idx, "rf": rf_idx})
        sigP, sigr = P_idx, r_idx
    else:
        rp = total_ret(S["product"])
        ru = total_ret(S["und"]).reindex(rp.index)
        rf = rf_on(rp.index)
        frame = pd.DataFrame({"rp": rp, "ru": ru, "rf": rf}).dropna()
        if S.get("sig"):
            sigP = price(S["sig"])
            sigr = total_ret(S["sig"])
            sigP = sigP.loc[sigr.index]
        else:
            sigP, sigr = P_idx, r_idx
    return {"frame": frame, "sigP": sigP, "sigr": sigr, "par": par, "dy": dy, "ru_idx": ru_idx, "rf_idx": rf_idx}


def synthetic_tracking():
    """Validate the synthetic LETF construction against actual products (same dates)."""
    out = {}
    pairs = [("TQQQ", "^NDX", 3, None), ("QLD", "^NDX", 2, None), ("UPRO", "^GSPC", 3, None),
             ("SSO", "^GSPC", 2, None), ("SPXL", "^GSPC", 3, None), ("SOXL", "^SOX", 3, "2021-06-18")]
    for prod, ix, L, endd in pairs:
        P = price(ix)
        r = P.pct_change().dropna()
        dy = spx_dy(r.index) if ix == "^GSPC" else (ndx_dy(r.index) if ix == "^NDX" else pd.Series(SOX_DY, index=r.index))
        rf = rf_on(r.index)
        syn = L * (r + dy / 252) - (L - 1) * (rf + SPREAD / 252) - FEE / 252
        act = total_ret(prod)
        dd = pd.concat([act, syn], axis=1, keys=["act", "syn"], sort=True).dropna()
        dd = dd.loc[dd.index >= dd.index[0] + pd.Timedelta(days=30)]
        if endd:
            dd = dd.loc[:endd]
        yrs = years_of(dd.index)
        ca = float(np.exp(np.log1p(dd["act"]).sum() / yrs) - 1)
        cs = float(np.exp(np.log1p(dd["syn"]).sum() / yrs) - 1)
        out[prod] = {"start": str(dd.index[0].date()), "end": str(dd.index[-1].date()),
                     "cagr_actual": ca, "cagr_synthetic": cs,
                     "mean_diff_ann_act_minus_syn": float((dd["act"] - dd["syn"]).mean() * 252),
                     "tracking_error_ann": float((dd["act"] - dd["syn"]).std() * np.sqrt(252)),
                     "corr": float(dd.corr().iloc[0, 1])}
    return out


def safe_mean_log(z: np.ndarray) -> float:
    """mean log(1+z); a day with z <= -1 is ruin (log wealth -> -inf)."""
    return float(np.mean(np.log1p(z))) if np.all(z > -1) else -np.inf


def loop_expansion_table(name: str, B: dict, eras):
    """Accuracy of the loop expansion of log growth for constant leverage on the (synthetic) index."""
    x = (B["ru_idx"] - B["rf_idx"]).dropna()
    rf = B["rf_idx"].reindex(x.index)
    out = {}
    for a, b in eras:
        xs, rfs = x.loc[a:b].values, rf.loc[a:b].values
        if len(xs) < 250:
            continue
        m1, m2, m3, m4 = xs.mean(), (xs ** 2).mean(), (xs ** 3).mean(), (xs ** 4).mean()
        grid = np.linspace(0, 8, 801)
        g_exact = np.array([safe_mean_log(rfs + Lg * xs) - np.mean(np.log1p(rfs)) for Lg in grid]) * 252
        rowL = {}
        for Lc in (1.0, 2.0, 3.0):
            exact = float((safe_mean_log(rfs + Lc * xs) - np.mean(np.log1p(rfs))) * 252)
            tree = Lc * m1 * 252
            one = -0.5 * Lc ** 2 * m2 * 252
            two = Lc ** 3 * m3 / 3 * 252
            three = -Lc ** 4 * m4 / 4 * 252
            rowL[f"L{int(Lc)}"] = {"exact_excess_log_growth": exact, "tree": tree, "one_loop": one,
                                   "two_loop": two, "three_loop": three,
                                   "err_after_one_loop": exact - tree - one,
                                   "err_after_two_loop": exact - tree - one - two,
                                   "err_after_three_loop": exact - tree - one - two - three}
        out[f"{a[:4]}-{b[:4]}"] = {"mu_ann": m1 * 252, "sigma_ann": float(np.sqrt(m2 * 252)),
                                   "skew_m3_daily": m3, "kelly_one_loop_mu_over_sigma2": m1 / m2,
                                   "kelly_exact_grid": float(grid[np.argmax(g_exact)]),
                                   "growth_at_kelly_exact": float(g_exact.max()), "constant_L": rowL,
                                   "worst_day_excess": float(xs.min()), "worst_day": str(x.loc[a:b].idxmin().date()),
                                   "ruin_leverage_radius_of_convergence": float(1.0 / abs(xs.min()))}
    return out


# ============================================================================ main
def main():
    results = {"meta": {"experiment": "N4_leverage_timing_kelly", "rules": RULES, "skips": list(SKIPS),
                        "primary_skip": 1, "params": {"VOL_WIN": VOL_WIN, "EWMA_LAMBDA": EWMA_LAMBDA,
                                                      "SMA_WIN": SMA_WIN, "VIX_WIN": VIX_WIN, "SPREAD": SPREAD,
                                                      "FEE": FEE, "DESIGN_END": DESIGN_END},
                        "data_bug_note": "y3_daily_ret/ret_on drop post-weekend returns since 2014-09; recomputed here"}}
    results["synthetic_tracking"] = synthetic_tracking()
    print("tracking:", {k: (round(v['cagr_actual'], 4), round(v['cagr_synthetic'], 4), round(v['mean_diff_ann_act_minus_syn'], 4))
                        for k, v in results["synthetic_tracking"].items()}, flush=True)
    built = {}
    for name, S in SERIES.items():
        built[name] = build_series(name, S)
    results["design_parameters"] = {n: built[n]["par"] for n in SERIES if SERIES[n]["kind"] == "syn"}
    print("design params:", {n: {k: round(v, 5) if isinstance(v, float) else v for k, v in p.items()}
                             for n, p in results["design_parameters"].items()}, flush=True)
    par_by_index = {SERIES[n]["index"]: built[n]["par"] for n in SERIES if SERIES[n]["kind"] == "syn"}
    # loop-expansion table (descriptive physics)
    results["loop_expansion"] = {
        "SYN_SPX": loop_expansion_table("SYN_SPX3", built["SYN_SPX3"],
                                        [("1929-01-01", "2026-12-31")] + SUBPERIODS["SYN_SPX3"]),
        "SYN_NDX": loop_expansion_table("SYN_NDX3", built["SYN_NDX3"],
                                        [("1986-08-01", "2026-12-31")] + SUBPERIODS["SYN_NDX3"]),
        "SYN_SOX": loop_expansion_table("SYN_SOX3", built["SYN_SOX3"],
                                        [("1995-03-01", "2026-12-31")] + SUBPERIODS["SYN_SOX3"])}
    res = {}
    lev_paths = {}
    cum_store = {}
    for name, S in SERIES.items():
        B = built[name]
        par = par_by_index[S["index"]]
        frame = B["frame"]
        lmax = float(S["lprod"])
        res[name] = {"params_used": par}
        for rule in RULES:
            Lsig = rule_leverage(rule, B["sigP"], B["sigr"], par["sigma_bar_daily"], par["mu_bar_daily"], lmax)
            Lp = Lsig.reindex(frame.index.union(Lsig.index)).ffill(limit=5).reindex(frame.index)
            for skip in SKIPS:
                h = (Lp / lmax).shift(1 + skip)
                d = frame.assign(h=h)
                d = d.loc[d.index >= S["start"]]
                first = d["h"].first_valid_index()
                if first is None:
                    continue
                d = d.loc[first:]
                d["h"] = d["h"].ffill().clip(0, 1)
                d = d.dropna()
                key = f"{rule}|skip{skip}"
                rr = {}
                wins = {"full": (str(d.index[0].date()), "2026-12-31"), "design": S["design"],
                        "validation": S["valid"], "y2015_2026": ("2015-01-01", "2026-12-31"),
                        "post_pub_2016_2026": ("2016-01-01", "2026-12-31"),
                        "gayed_insample_to_2015": (str(d.index[0].date()), "2015-12-31")}
                for wn, (a, b) in wins.items():
                    detail = (wn in ("validation", "full")) and skip == 1
                    ev = evaluate_window(name, rule, skip, S, d, max(a, str(d.index[0].date())), b, detail)
                    if ev is not None:
                        rr[wn] = ev
                sub = {}
                for a, b in SUBPERIODS[name]:
                    ev = evaluate_window(name, rule, skip, S, d, max(a, str(d.index[0].date())), b, False)
                    if ev is not None:
                        sub[f"{a[:4]}-{b[:4]}"] = {k: ev[k] for k in ("start", "end", "avg_leverage", "dg_vs_matched_net",
                                                                      "dg_t_nw", "alpha_vs_underlying_net",
                                                                      "timed_net", "matched_const_net", "underlying_1x",
                                                                      "product_bh", "decomp_dg_per_252d")}
                rr["subperiods"] = sub
                res[name][key] = rr
                if skip == 1:
                    lev_paths[(name, rule)] = d["h"] * lmax
                    Rn, _, _ = simulate(d["h"].values, d["rp"].values, d["rf"].values, S["cost_bp"] * 1e-4)
                    cum_store[(name, rule)] = pd.Series(np.cumsum(np.log1p(Rn)), index=d.index)
                    cum_store[(name, "_product_bh")] = pd.Series(np.cumsum(np.log1p(d["rp"].values)), index=d.index)
                    cum_store[(name, "_und_1x")] = pd.Series(np.cumsum(np.log1p(d["ru"].values)), index=d.index)
                v = rr.get("validation", {})
                if v:
                    print(f"{name:9s} {rule:24s} s{skip} VAL avgL={v['avg_leverage']:.2f} "
                          f"SR={v['timed_net']['sharpe']:.2f} (const {v['matched_const_net']['sharpe']:.2f}, und {v['underlying_1x']['sharpe']:.2f}) "
                          f"CAGR={v['timed_net']['cagr']*100:.1f}% vs const {v['matched_const_net']['cagr']*100:.1f}% "
                          f"dg={v['dg_vs_matched_net']*100:.2f}%/yr t={v['dg_t_nw']:.2f} "
                          f"a_und={v['alpha_vs_underlying_net']['alpha_ann']*100:.2f}% t={v['alpha_vs_underlying_net']['alpha_t']:.2f} "
                          f"MDD={v['timed_net']['max_dd']*100:.0f}% (const {v['matched_const_net']['max_dd']*100:.0f}%) "
                          f"TO/yr={v['turnover_per_year']:.1f} [{time.time()-T0:.0f}s]", flush=True)
    results["series"] = res

    # ------------------------------------------------------------- incremental tests (skip=1, validation)
    inc = {}
    for name, S in SERIES.items():
        B = built[name]
        par = par_by_index[S["index"]]
        frame = B["frame"]
        lmax = float(S["lprod"])
        rets = {}
        for rule in ["a2_vtewma", "c_sma200", "e_vtewma_x_sma200", "b_kelly_ewma", "a1_vt21", "d_vix_median"]:
            Lsig = rule_leverage(rule, B["sigP"], B["sigr"], par["sigma_bar_daily"], par["mu_bar_daily"], lmax)
            Lp = Lsig.reindex(frame.index.union(Lsig.index)).ffill(limit=5).reindex(frame.index)
            h = (Lp / lmax).shift(2).ffill().clip(0, 1)
            d = frame.assign(h=h).dropna()
            d = d.loc[d.index >= S["start"]]
            Rn, _, _ = simulate(d["h"].values, d["rp"].values, d["rf"].values, S["cost_bp"] * 1e-4)
            rets[rule] = pd.Series(Rn - d["rf"].values, index=d.index)
        rets["und"] = (frame["ru"] - frame["rf"])
        df = pd.DataFrame(rets).dropna()
        out = {}
        for wn, (a, b) in {"validation": S["valid"], "full": (S["start"], "2026-12-31")}.items():
            w = df.loc[a:b]
            if len(w) < 250:
                continue
            o = {}
            for y, xs in [("e_vtewma_x_sma200", ["und", "a2_vtewma", "c_sma200"]),
                          ("c_sma200", ["und", "a2_vtewma"]), ("a2_vtewma", ["und", "c_sma200"]),
                          ("b_kelly_ewma", ["und", "a2_vtewma"]), ("a1_vt21", ["und", "a2_vtewma"])]:
                m = hac_reg(w[y].values, w[xs].values)
                o[f"{y}_on_{'+'.join(xs)}"] = {"alpha_ann": float(m.params[0] * 252), "alpha_t": float(m.tvalues[0]),
                                               "betas": [float(v) for v in m.params[1:]]}
            out[wn] = o
        inc[name] = out
    results["incremental"] = inc

    # ------------------------------------------------------------- leverage-scale scan (DESCRIPTIVE, not a selection)
    # one-loop prediction: for L_t = k f_t, Delta g(k) = k Cov(f, x) - k^2 [Var(f)<x^2> + Cov(f^2, x^2)]/2 + ...
    # -> tree term linear in the leverage scale, loop term quadratic: vol timing pays only above a crossover leverage.
    scan = {}
    for name in ["SYN_SPX3", "SYN_NDX3", "SYN_SOX3", "TQQQ", "UPRO", "SOXL"]:
        S = SERIES[name]
        B = built[name]
        par = par_by_index[S["index"]]
        frame = B["frame"]
        lmax = float(S["lprod"])
        sigr = B["sigr"].reindex(B["sigP"].index).fillna(0.0)
        sE = np.sqrt(ewma_var(sigr))
        sma = B["sigP"].rolling(SMA_WIN, min_periods=SMA_WIN).mean()
        trend = (B["sigP"] > sma).astype(float).where(sma.notna())
        fams = {f"vt_m{m}": np.minimum(lmax, m * par["sigma_bar_daily"] / sE) for m in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)}
        fams.update({f"trend_k{k}": k * trend for k in (1.0, 2.0, 3.0)})
        out = {}
        for fam, Lsig in fams.items():
            Lp = Lsig.reindex(frame.index.union(Lsig.index)).ffill(limit=5).reindex(frame.index)
            h = (Lp / lmax).shift(2)
            d = frame.assign(h=h)
            d = d.loc[d.index >= S["start"]]
            d = d.loc[d["h"].first_valid_index():]
            d["h"] = d["h"].ffill().clip(0, 1)
            d = d.dropna()
            o = {}
            for wn, (a, b) in {"full": (str(d.index[0].date()), "2026-12-31"), "validation": S["valid"]}.items():
                ev = evaluate_window(name, fam, 1, S, d, max(a, str(d.index[0].date())), b, False)
                if ev is None:
                    continue
                dc = ev["decomp_dg_per_252d"]
                o[wn] = {"avg_leverage": ev["avg_leverage"], "dg": ev["dg_vs_matched_net"], "dg_t": ev["dg_t_nw"],
                         "tree": dc["tree_timing_cov"], "t_tree": dc["t_nw_tree_timing"],
                         "loop": dc["one_loop_total"], "t_loop": dc["t_nw_one_loop"],
                         "jensen": dc["one_loop_jensen_penalty"], "vol_timing": dc["one_loop_vol_timing_gain"],
                         "higher": dc["higher_loops"], "sharpe_timed": ev["timed_net"]["sharpe"],
                         "sharpe_const": ev["matched_const_net"]["sharpe"], "cagr_timed": ev["timed_net"]["cagr"],
                         "cagr_const": ev["matched_const_net"]["cagr"], "mdd_timed": ev["timed_net"]["max_dd"],
                         "mdd_const": ev["matched_const_net"]["max_dd"]}
            out[fam] = o
        # fit tree = a * Lbar and loop = b * Lbar^2 across the vol-target scan (uncapped part dominates at small m)
        for wn in ("full", "validation"):
            Lb = np.array([out[f][wn]["avg_leverage"] for f in out if f.startswith("vt_") and wn in out[f]])
            tr = np.array([out[f][wn]["tree"] for f in out if f.startswith("vt_") and wn in out[f]])
            lp = np.array([out[f][wn]["loop"] for f in out if f.startswith("vt_") and wn in out[f]])
            if len(Lb) >= 3:
                a_hat = float((Lb * tr).sum() / (Lb ** 2).sum())
                b_hat = float((Lb ** 2 * lp).sum() / (Lb ** 4).sum())
                out[f"fit_{wn}"] = {"tree_per_unit_leverage": a_hat, "loop_per_unit_leverage_sq": b_hat,
                                    "crossover_leverage": float(-a_hat / b_hat) if (b_hat > 0 and a_hat < 0) else None}
        scan[name] = out
        print("scan", name, {f: (round(v.get("validation", {}).get("avg_leverage", np.nan), 2),
                                 round(v.get("validation", {}).get("dg", np.nan) * 100, 2),
                                 round(v.get("validation", {}).get("tree", np.nan) * 100, 2),
                                 round(v.get("validation", {}).get("loop", np.nan) * 100, 2))
                             for f, v in out.items() if not f.startswith("fit")},
              out.get("fit_full"), out.get("fit_validation"), flush=True)
    results["leverage_scan"] = scan

    # ------------------------------------------------------------- figures
    try:
        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        for ax, nm in zip(axes.ravel(), ["SYN_SPX3", "SYN_NDX3", "TQQQ", "SOXL"]):
            for key, lab, st in [("_und_1x", "1x underlying", "k-"), ("_product_bh", "constant 3x (buy & hold)", "k:"),
                                 ("a2_vtewma", "a2 EWMA vol target", "C0-"), ("b_kelly_ewma", "b Kelly const-mean", "C1-"),
                                 ("c_sma200", "c 200d SMA filter", "C2-"), ("e_vtewma_x_sma200", "e vol target x SMA", "C3-"),
                                 ("d_vix_median", "d VIX filter", "C4-")]:
                s = cum_store.get((nm, key))
                if s is not None:
                    base = cum_store[(nm, "_und_1x")]
                    s = s + float(base.reindex([s.index[0]]).iloc[0]) - float(s.iloc[0]) if s.index[0] > base.index[0] else s
                    ax.plot(s.index, s.values / np.log(10), st, lw=1.0, label=lab)
            ax.set_title(f"{nm}: log10 wealth (net, skip=1)")
            ax.grid(alpha=0.3)
        axes[0, 0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(private_figure("fig_N4_cum.png"), dpi=110)  # withdrawn from results/ (data-terms audit)
        plt.close(fig)

        fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), sharey=False)
        comps = ["tree_timing_cov", "one_loop_jensen_penalty", "one_loop_vol_timing_gain", "one_loop_cross_terms",
                 "higher_loops", "trading_cost_diff"]
        for ax, nm in zip(axes, ["SYN_SPX3", "SYN_NDX3", "TQQQ", "UPRO"]):
            mat = []
            for rule in RULES:
                v = res[nm].get(f"{rule}|skip1", {}).get("validation")
                mat.append([v["decomp_dg_per_252d"][c] * 100 if v else np.nan for c in comps])
            mat = np.array(mat)
            xx = np.arange(len(RULES))
            bottom_pos = np.zeros(len(RULES))
            bottom_neg = np.zeros(len(RULES))
            for j, c in enumerate(comps):
                vals = np.nan_to_num(mat[:, j])
                ax.bar(xx, np.where(vals > 0, vals, 0), bottom=bottom_pos, color=f"C{j}", label=c)
                ax.bar(xx, np.where(vals < 0, vals, 0), bottom=bottom_neg, color=f"C{j}")
                bottom_pos += np.where(vals > 0, vals, 0)
                bottom_neg += np.where(vals < 0, vals, 0)
            tot = [res[nm].get(f"{r}|skip1", {}).get("validation", {}).get("dg_vs_matched_net", np.nan) * 100 for r in RULES]
            ax.plot(xx, tot, "ko", label="exact Delta g (net)")
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xticks(xx)
            ax.set_xticklabels([r.split("_")[0] for r in RULES])
            ax.set_title(f"{nm} validation: timed - matched const (%/yr log)")
        axes[0].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(RES / "fig_N4_loop_decomposition.png", dpi=110)
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        for ax, (nm, key) in zip(axes, [("SYN_SPX3", "SYN_SPX"), ("SYN_NDX3", "SYN_NDX"), ("SYN_SOX3", "SYN_SOX")]):
            B = built[nm]
            x = (B["ru_idx"] - B["rf_idx"]).dropna()
            rf = B["rf_idx"].reindex(x.index)
            grid = np.linspace(0, 6, 121)
            for j, (a, b) in enumerate(SUBPERIODS[nm]):
                xs, rfs = x.loc[a:b].values, rf.loc[a:b].values
                ge = [(safe_mean_log(rfs + L * xs) - np.mean(np.log1p(rfs))) * 252 * 100 for L in grid]
                g1 = [(L * xs.mean() - 0.5 * L ** 2 * (xs ** 2).mean()) * 252 * 100 for L in grid]
                ax.plot(grid, ge, f"C{j}-", label=f"{a[:4]}-{b[:4]} exact")
                ax.plot(grid, g1, f"C{j}--", lw=0.8)
            ax.axhline(0, color="k", lw=0.5)
            ax.set_ylim(-40, 40)
            ax.set_xlabel("constant leverage L")
            ax.set_ylabel("excess log growth %/yr (solid exact, dashed one-loop)")
            ax.set_title(f"{key}: Kelly parabola by era")
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(RES / "fig_N4_kelly_parabola.png", dpi=110)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        for ax, wn in zip(axes, ["full", "validation"]):
            for j, nm in enumerate(scan):
                fams = [f for f in scan[nm] if f.startswith("vt_") and wn in scan[nm][f]]
                Lb = [scan[nm][f][wn]["avg_leverage"] for f in fams]
                ax.plot(Lb, [scan[nm][f][wn]["tree"] * 100 for f in fams], f"C{j}--", marker="v", ms=4)
                ax.plot(Lb, [scan[nm][f][wn]["loop"] * 100 for f in fams], f"C{j}:", marker="^", ms=4)
                ax.plot(Lb, [scan[nm][f][wn]["dg"] * 100 for f in fams], f"C{j}-", marker="o", ms=4, label=nm)
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xlabel("average leverage of the vol-target rule (target m * sigma_bar, cap 3)")
            ax.set_ylabel("%/yr vs matched constant")
            ax.set_title(f"{wn}: Delta g (solid) = tree (dashed, v) + one loop (dotted, ^) + ...")
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(RES / "fig_N4_leverage_scan.png", dpi=110)
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        print("figure error", e)

    results["runtime_sec"] = time.time() - T0
    p = core.save_json(results, "N4_leverage_timing_kelly")
    print("saved", p, f"{time.time()-T0:.0f}s")


if __name__ == "__main__":
    main()
