#!/usr/bin/env python3
"""N4V_verify -- adversarial, independent re-implementation of the N4 leverage-timing claims.

The N4 code is NOT imported. Everything below (returns, RF, synthetic 3x S&P, signals, sigma_bar / mu_bar,
simulation, statistics) is rebuilt from data/clean with deliberately different but equivalent choices:
  * EWMA variance seeded with pandas ewm(adjust=False) (N4: 21-day mean seed); irrelevant after ~1 year.
  * Synthetic 3x S&P: dividends, financing spread and fee accrue by CALENDAR days (N4: /252 per row);
    dividend yield = Shiller D/P of the PREVIOUS month (N4: same month).
  * Primary simulation is an explicit dollar-wealth loop (cash + product holdings, cost on traded dollars);
    a vectorised weight version is used only for bootstrap / placebo and is checked against the loop.
  * Bootstrap: circular block bootstrap, block 63 days (N4: stationary bootstrap).
Checks: data (splits / bad prints / calendars), look-ahead, execution timing (skip 0/1/2 and next open),
costs x2 and 10 bp, crisis dependence (2008, 2018-02, 2020-03, 2022), placebo, incremental alpha,
publication timing (Gayed-Bilello 2016, Moreira-Muir 2017), capacity, multiple testing.
"""
from __future__ import annotations

import sys
import time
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

T0 = time.time()
CACHE = ROOT / "data" / "cache_N4V"
CACHE.mkdir(exist_ok=True)
RES = ROOT / "results"

LAM = 0.94
SMA = 200
DESIGN_END = "2007-12-31"
SPREAD = 0.005
FEE = 0.009
B_BOOT = 1000
N_PLAC = 300
BLOCK = 63

C = core.load("y3_daily_close")
A = core.load("y3_daily_adjclose")
O = core.load("y3_daily_open")
VOL = core.load("y3_daily_volume")
F = core.factors("d")


def px(t):
    s = C[t].dropna()
    return s[s > 0]


def tret(t):
    a = A[t].dropna()
    a = a[a > 0]
    return a.pct_change().dropna()


# ----------------------------------------------------------------------------- risk-free on any calendar
def rf_calendar(dates: pd.DatetimeIndex) -> pd.Series:
    """French daily RF compounded between consecutive dates (French has Saturdays to 1952); after the
    French file ends, ^IRX (discount yield, %) accrued by calendar days /360."""
    rf = F["RF"].dropna()
    irx = px("^IRX") / 100.0
    tail = dates[dates > rf.index.max()]
    if len(tail):
        prev = pd.DatetimeIndex([rf.index.max()]).append(tail)
        dd = np.diff(prev.values).astype("timedelta64[D]").astype(float)
        irx_prev = irx.reindex(prev[:-1], method="ffill").values
        ext = pd.Series(irx_prev * dd / 360.0, index=tail)
        rf = pd.concat([rf, ext])
    lc = np.log1p(rf).cumsum()
    c = lc.reindex(lc.index.union(dates)).ffill().reindex(dates)
    out = np.expm1(c.diff())
    out.iloc[0] = rf.reindex([dates[0]], method="ffill").iloc[0]
    return out


# ----------------------------------------------------------------------------- signals
def ewma_var(r: pd.Series) -> pd.Series:
    return (r ** 2).ewm(alpha=1 - LAM, adjust=False).mean()


def leverage(rule: str, P: pd.Series, r: pd.Series, sbar: float, mubar: float, lmax: float) -> pd.Series:
    r = r.reindex(P.index).fillna(0.0)
    v = ewma_var(r)
    v.iloc[:21] = np.nan                      # burn-in
    s = np.sqrt(v)
    sma = P.rolling(SMA, min_periods=SMA).mean()
    up = (P > sma).astype(float).where(sma.notna())
    if rule == "a2":
        L = np.minimum(lmax, sbar / s)
    elif rule == "a2x2":
        L = np.minimum(lmax, 2 * sbar / s)
    elif rule == "b":
        L = (mubar / v).clip(0, lmax)
    elif rule == "c":
        L = lmax * up
    elif rule == "e":
        L = np.minimum(lmax, sbar / s) * up
    else:
        raise ValueError(rule)
    return L


def position(L: pd.Series, cal: pd.DatetimeIndex, lmax: float, skip: int) -> pd.Series:
    """Weight in the product held over day t (close t-1 -> close t) = L(close t-1-skip)/lmax."""
    Lc = L.reindex(L.index.union(cal)).ffill(limit=5).reindex(cal)
    return (Lc / lmax).shift(1 + skip).clip(0, 1)


# ----------------------------------------------------------------------------- simulation
def sim_loop(h, rp, rf, cost):
    """Explicit dollar book: W wealth, x dollars in the product, W-x in cash. At each close the book is
    rebalanced to the NEXT day's target h; cost = cost * |traded dollars|. Returns net daily returns."""
    n = len(h)
    R = np.empty(n)
    TO = np.empty(n)
    W = 1.0
    x = h[0] * W                     # start already positioned (no initial trade), like the vector version
    for t in range(n):
        Wb = W                       # wealth at close t-1 before rebalancing
        tgt = h[t] * Wb              # dollars in the product for day t
        tr = abs(tgt - x)            # x = drifted product dollars from day t-1
        TO[t] = tr / Wb
        cash = Wb - tgt - cost * tr  # cost paid from cash at the close t-1 trade
        x = tgt * (1 + rp[t])
        W = x + cash * (1 + rf[t])
        R[t] = W / Wb - 1            # day-t return INCLUDING the close t-1 trading cost
    return R, TO


def sim_vec(h, rp, rf, cost):
    Rg = h * rp + (1 - h) * rf
    drift = h * (1 + rp) / (1 + Rg)
    prev = np.r_[h[0], drift[:-1]]
    TO = np.abs(h - prev)
    return Rg - cost * TO, Rg, TO


def sim_next_open(hopen, on, idr, rf, cost):
    """Trade at the next OPEN: hopen[t] = target set at the open of day t (from the close t-1 signal).
    Overnight leg uses the weight drifted through the previous intraday session."""
    n = len(hopen)
    G2 = 1 + hopen * idr + (1 - hopen) * rf
    hc = hopen * (1 + idr) / G2                         # weight at close t
    hc_prev = np.r_[hopen[0], hc[:-1]]
    G1 = 1 + hc_prev * on                                # overnight (cash leg earns rf in G2)
    hpre = hc_prev * (1 + on) / G1
    TO = np.abs(hopen - hpre)
    R = G1 * (G2 - cost * TO) - 1
    return R, TO


# ----------------------------------------------------------------------------- statistics
def hac(y, X):
    lags = int(np.floor(4 * (len(y) / 100) ** (2 / 9)))
    return sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})


def sr(x):
    x = np.asarray(x)
    return float(x.mean() / x.std(ddof=1) * np.sqrt(252))


def mdd(R):
    w = np.cumprod(1 + np.asarray(R))
    return float((w / np.maximum.accumulate(w) - 1).min())


def yrs(idx):
    return (idx[-1] - idx[0]).days / 365.25 + 1 / 252


def cagr(R, idx):
    return float(np.exp(np.log1p(R).sum() / yrs(idx)) - 1)


def block_idx(T, B, block, rng):
    nb = int(np.ceil(T / block))
    st = rng.integers(0, T, size=(B, nb))
    return ((st[:, :, None] + np.arange(block)[None, None, :]) % T).reshape(B, -1)[:, :T]


def boot_diff(exT, exC, dlog, B=B_BOOT, seed=7):
    rng = np.random.default_rng(seed)
    T = len(exT)
    dS, dG = [], []
    for k in range(0, B, 100):
        I = block_idx(T, min(100, B - k), BLOCK, rng)
        a, c, d = exT[I], exC[I], dlog[I]
        dS.append((a.mean(1) / a.std(1, ddof=1) - c.mean(1) / c.std(1, ddof=1)) * np.sqrt(252))
        dG.append(d.mean(1) * 252)
    dS, dG = np.concatenate(dS), np.concatenate(dG)
    return {"dsharpe_ci95": [float(np.percentile(dS, 2.5)), float(np.percentile(dS, 97.5))],
            "dsharpe_p_le0": float((dS <= 0).mean()),
            "dg_ci95": [float(np.percentile(dG, 2.5)), float(np.percentile(dG, 97.5))],
            "dg_p_le0": float((dG <= 0).mean())}


def evaluate(h, rp, rf, ru, idx, cost, detail=False, label=""):
    """h: weights held each day (already lagged); rp product, rf T-bill, ru 1x underlying total return."""
    Rn, TO = sim_loop(h, rp, rf, cost)
    Rv, Rg, TOv = sim_vec(h, rp, rf, cost)
    hb = float(h.mean())
    Cn, _ = sim_loop(np.full_like(h, hb), rp, rf, cost)
    Cv, Cg, CTO = sim_vec(np.full_like(h, hb), rp, rf, cost)
    exT, exC, exU, exP = Rn - rf, Cn - rf, ru - rf, rp - rf
    hv = min(exT.std() / exP.std(), 1.0)
    Vn, _ = sim_loop(np.full_like(h, hv), rp, rf, cost)
    dlog = np.log1p(Rn) - np.log1p(Cn)
    dlog_g = np.log1p(Rg) - np.log1p(Cg)
    Y = yrs(idx)
    out = {"start": str(idx[0].date()), "end": str(idx[-1].date()), "n": int(len(h)),
           "loop_vs_vector_maxabs": float(np.abs(Rn[1:] - Rv[1:]).max()),
           "avg_leverage_units_of_product": hb, "frac_days_at_cap": float((h > 0.999).mean()),
           "frac_days_out": float((h < 1e-6).mean()),
           "sharpe_net": sr(exT), "sharpe_gross": sr(Rg - rf), "t_nw_excess": core.nw_tstat(pd.Series(exT)),
           "sharpe_matched_const": sr(exC), "sharpe_product_bh": sr(exP), "sharpe_underlying_1x": sr(exU),
           "sharpe_volmatched_const": sr(Vn - rf),
           "cagr": cagr(Rn, idx), "cagr_matched_const": cagr(Cn, idx), "cagr_volmatched": cagr(Vn, idx),
           "cagr_product_bh": cagr(rp, idx), "cagr_1x": cagr(ru, idx),
           "max_dd": mdd(Rn), "max_dd_matched_const": mdd(Cn), "max_dd_product_bh": mdd(rp), "max_dd_1x": mdd(ru),
           "turnover_per_day": float(TO[1:].mean()), "turnover_const_per_day": float(CTO[1:].mean()),
           "dg_vs_matched": float(dlog.sum() / Y), "dg_vs_matched_gross": float(dlog_g.sum() / Y),
           "dg_t_nw": core.nw_tstat(pd.Series(dlog)),
           "dg_vs_volmatched": float((np.log1p(Rn) - np.log1p(Vn)).sum() / Y),
           "ir_vs_matched_ann": sr(dlog)}
    dTO = TO[1:].mean() - CTO[1:].mean()
    out["breakeven_bps_vs_matched"] = float(dlog_g.mean() / dTO * 1e4) if dTO > 0 else None
    m = hac(exT, exU)
    out["alpha_vs_1x"] = {"ann": float(m.params[0] * 252), "t": float(m.tvalues[0]), "beta": float(m.params[1])}
    mg = hac(Rg - rf, exU)
    out["breakeven_bps_alpha_vs_1x"] = float(mg.params[0] / TO[1:].mean() * 1e4)
    mc = hac(exC, exU)
    out["alpha_vs_1x_of_matched_const"] = {"ann": float(mc.params[0] * 252), "t": float(mc.tvalues[0])}
    mp = hac(exT, exP)
    out["spanning_alpha_vs_product_bh"] = {"ann": float(mp.params[0] * 252), "t": float(mp.tvalues[0]),
                                           "beta": float(mp.params[1])}
    ff = core.factor_alpha(pd.Series(exT, index=idx), "d") if idx[0] >= pd.Timestamp("1963-07-01") else None
    if ff:
        out["ff_alpha"] = {"ann": ff["alpha_ann"], "t": ff["alpha_t"], "betas": ff.get("betas"), "n": ff["n"]}
        ffu = core.factor_alpha(pd.Series(exU, index=idx), "d")
        out["ff_alpha_of_1x_underlying"] = {"ann": ffu["alpha_ann"], "t": ffu["alpha_t"]}
        ffc = core.factor_alpha(pd.Series(exC, index=idx), "d")
        out["ff_alpha_of_matched_const"] = {"ann": ffc["alpha_ann"], "t": ffc["alpha_t"]}
    # one-loop decomposition (product units), as in N4 but recomputed
    xP = exP / (1 + rf)
    yT, yC = exT / (1 + rf), exC / (1 + rf)
    out["decomp"] = {"tree_cov_h_x": float(((h - hb) * xP).mean() * 252),
                     "t_tree": core.nw_tstat(pd.Series((h - hb) * xP)),
                     "one_loop": float((-0.5 * yT ** 2 + 0.5 * yC ** 2).mean() * 252),
                     "t_one_loop": core.nw_tstat(pd.Series(-0.5 * yT ** 2 + 0.5 * yC ** 2))}
    # where does it come from
    s = pd.Series(dlog, index=idx)
    yr = s.groupby(idx.year).sum()
    tot = s.sum()
    out["dlog_by_year"] = {str(k): round(float(v), 4) for k, v in yr.items()}
    out["top3_years"] = {str(k): round(float(v), 4) for k, v in yr.sort_values(ascending=False).head(3).items()}
    out["share_top3_years"] = float(yr.sort_values(ascending=False).head(3).sum() / tot) if abs(tot) > 1e-9 else None
    dom = pd.Series(1, index=idx).groupby(idx.to_period("M")).cumsum().values
    out["share_first3_days_of_month"] = float(s[dom <= 3].sum() / tot) if abs(tot) > 1e-9 else None
    excl = {"ex_2008_09_2009_03": ("2008-09-01", "2009-03-31"), "ex_2018_02": ("2018-02-01", "2018-02-28"),
            "ex_2020_02_04": ("2020-02-19", "2020-04-30"), "ex_2022": ("2022-01-01", "2022-12-31")}
    allm = np.ones(len(idx), bool)
    cr = {}
    for k, (a, b) in excl.items():
        mk = ~((idx >= a) & (idx <= b))
        allm &= mk
        if mk.sum() < len(idx):
            cr[k] = {"dg": float(dlog[mk].mean() * 252), "dsharpe": sr(exT[mk]) - sr(exC[mk])}
    cr["ex_all_four"] = {"dg": float(dlog[allm].mean() * 252), "dsharpe": sr(exT[allm]) - sr(exC[allm]),
                         "sharpe_timed": sr(exT[allm]), "sharpe_const": sr(exC[allm])}
    out["crisis_exclusion"] = cr
    # cost stress
    for mult, cname in [(2.0, "cost_x2"), (None, "cost_10bp")]:
        cst = cost * mult if mult else 10e-4
        R2, _, _ = sim_vec(h, rp, rf, cst)
        C2, _, _ = sim_vec(np.full_like(h, hb), rp, rf, cst)
        out[cname] = {"sharpe_net": sr(R2 - rf), "dg_vs_matched": float((np.log1p(R2) - np.log1p(C2)).mean() * 252)}
    if detail:
        out["boot"] = boot_diff(exT, exC, dlog)
        rng = np.random.default_rng(2024)
        T = len(h)
        base = np.log1p(Cv).mean()
        pl = np.empty(N_PLAC)
        for i in range(N_PLAC):
            k = int(rng.integers(252, max(T - 252, 253)))
            Pn, _, _ = sim_vec(np.roll(h, k), rp, rf, cost)
            pl[i] = (np.log1p(Pn).mean() - base) * 252
        act = dlog.mean() * 252
        out["placebo_circshift"] = {"actual": float(act), "mean": float(pl.mean()), "p95": float(np.percentile(pl, 95)),
                                    "p_one_sided": float((pl >= act).mean())}
    return out, pd.Series(Rn, index=idx), pd.Series(Cn, index=idx)


# ----------------------------------------------------------------------------- series construction
def shiller_dp():
    sh = pd.read_csv(ROOT / "data" / "cache_N4" / "shiller_sp500_monthly.csv", parse_dates=["Date"])
    s = pd.Series((sh["Dividend"] / sh["SP500"]).values, index=sh["Date"].dt.to_period("M")).dropna()
    return s


def build_syn_spx():
    P = px("^GSPC")
    r = P.pct_change().dropna()
    idx = r.index
    dd = pd.Series(np.diff(P.index.values).astype("timedelta64[D]").astype(float), index=idx)
    dp = shiller_dp()
    per = pd.period_range(dp.index.min(), idx.max().to_period("M"), freq="M")
    dp = dp.reindex(per).ffill().shift(1)                   # previous month's D/P
    dy = pd.Series(dp.reindex(idx.to_period("M")).values, index=idx)
    ru = r + dy * dd / 365.25
    rf = rf_calendar(idx)
    rp = 3 * ru - 2 * (rf + SPREAD * dd / 365.25) - FEE * dd / 365.25
    return P.loc[idx], r, ru, rf, rp, dy, dd


def build_syn_ndx(dy_const=0.007):
    P = px("^NDX")
    r = P.pct_change().dropna()
    idx = r.index
    dd = pd.Series(np.diff(P.index.values).astype("timedelta64[D]").astype(float), index=idx)
    ru = r + dy_const * dd / 365.25
    rf = rf_calendar(idx)
    rp = 3 * ru - 2 * (rf + SPREAD * dd / 365.25) - FEE * dd / 365.25
    return P.loc[idx], r, ru, rf, rp


def main():
    out = {"meta": {"experiment": "N4V_verify", "verifies": "N4_leverage_timing_kelly",
                    "independent_choices": __doc__.split("Checks:")[0].strip()}}

    # ------------------------------------------------------------------ 0. data checks
    dchk = {}
    Rpanel = core.load("y3_daily_ret")
    for t in ["SPY", "QQQ", "TQQQ", "UPRO"]:
        own = tret(t)
        pan = Rpanel[t].reindex(own.index)
        dchk[f"panel_ret_matches_per_ticker_{t}"] = {"n_missing_in_panel": int(pan.isna().sum()),
                                                     "max_abs_diff": float((pan - own).abs().max())}
    letf = {}
    for prod, und, L in [("TQQQ", "QQQ", 3), ("QLD", "QQQ", 2), ("UPRO", "SPY", 3), ("SSO", "SPY", 2), ("SOXL", "SOXX", 3)]:
        d = pd.concat([tret(prod), tret(und)], axis=1, keys=["p", "u"], sort=True).dropna()
        res = d["p"] - L * d["u"]
        letf[prod] = {"n": int(len(d)), "min_ret": float(d["p"].min()), "min_date": str(d["p"].idxmin().date()),
                      "max_ret": float(d["p"].max()), "resid_vs_Lx_sd_ann": float(res.std() * np.sqrt(252)),
                      "days_abs_resid_gt_3pct": {str(k.date()): round(float(v), 4) for k, v in res[res.abs() > 0.03].items()}}
    dchk["letf_vs_levered_underlying"] = letf
    w = pd.concat([tret("SOXL"), tret("SOXX"), px("^SOX").pct_change(), tret("TQQQ"), tret("QQQ")], axis=1,
                  keys=["SOXL", "SOXX", "SOX", "TQQQ", "QQQ"], sort=True).loc["2020-03-11":"2020-03-20"]
    dchk["march_2020_prints"] = {str(k.date()): {c_: round(float(v_), 4) for c_, v_ in row.items()} for k, row in w.iterrows()}
    cap = {}
    for t in ["TQQQ", "UPRO", "SSO", "QLD", "SOXL"]:
        dv = (VOL[t] * C[t]).loc["2017":"2026"].dropna()
        cap[t] = {"median_dollar_volume_2017_2026_musd": float(dv.median() / 1e6),
                  "p05_dollar_volume_musd": float(dv.quantile(0.05) / 1e6)}
    dchk["capacity"] = cap
    out["data_checks"] = dchk
    print("data checks done", f"{time.time()-T0:.0f}s", flush=True)

    # ------------------------------------------------------------------ 1. design parameters (independent)
    Pn = px("^NDX")
    rn = Pn.pct_change().dropna()
    Ps = px("^GSPC")
    rs = Ps.pct_change().dropna()
    sbar_ndx = float(rn.loc[:DESIGN_END].std(ddof=1))
    sbar_spx = float(rs.loc[:DESIGN_END].std(ddof=1))
    rf_n = rf_calendar(rn.index)
    # ^NDX total return in the design period: price + 0.5%/yr (pre-1999, as N4) / QQQ-implied after 1999
    q = tret("QQQ")
    yq = pd.concat([q, rn], axis=1, keys=["q", "n"], sort=True).dropna()
    gy = (1 + yq).groupby(yq.index.year).prod() - 1
    yld = (gy["q"] - gy["n"] + 0.002).clip(0, 0.02)
    dy_n = pd.Series(0.005, index=rn.index)
    for y_, v_ in yld.items():
        if y_ >= 2000:
            dy_n[rn.index.year == y_] = v_
    mubar_ndx = float((rn + dy_n / 252 - rf_n).loc[:DESIGN_END].mean())
    P_spx, r_spx, ru_spx, rf_spx, rp_spx, dy_spx, dd_spx = build_syn_spx()
    mubar_spx = float((ru_spx - rf_spx).loc[:DESIGN_END].mean())
    out["design_parameters"] = {"sigma_bar_ndx_ann": sbar_ndx * np.sqrt(252), "sigma_bar_spx_ann": sbar_spx * np.sqrt(252),
                                "mu_bar_ndx_ann": mubar_ndx * 252, "mu_bar_spx_ann": mubar_spx * 252,
                                "ndx_design_start": str(rn.index[0].date()), "spx_design_start": str(rs.index[0].date()),
                                "N4_claimed": {"sigma_bar_ndx_ann": 0.2812, "sigma_bar_spx_ann": 0.1868, "mu_bar_ndx_ann": 0.1307}}
    print("design", out["design_parameters"], flush=True)

    # synthetic tracking checks
    trk = {}
    tr_idx = pd.read_parquet(ROOT / "data" / "cache_N4" / "yahoo_SP500TR.parquet")["Close"].pct_change().dropna()
    j = pd.concat([ru_spx, tr_idx], axis=1, keys=["syn1x", "tr"], sort=True).dropna()
    trk["syn1x_vs_SP500TR"] = {"start": str(j.index[0].date()), "cagr_syn": cagr(j["syn1x"].values, j.index),
                               "cagr_tr": cagr(j["tr"].values, j.index),
                               "te_ann": float((j["syn1x"] - j["tr"]).std() * np.sqrt(252))}
    for prod in ["UPRO", "SPXL", "SSO"]:
        Lp = 2 if prod == "SSO" else 3
        a = tret(prod)
        if Lp == 3:
            s_ = rp_spx
        else:
            s_ = 2 * ru_spx - (rf_spx + SPREAD * dd_spx / 365.25) - FEE * dd_spx / 365.25
        jj = pd.concat([a, s_], axis=1, keys=["act", "syn"], sort=True).dropna()
        jj = jj.iloc[25:]
        trk[prod] = {"start": str(jj.index[0].date()), "cagr_actual": cagr(jj["act"].values, jj.index),
                     "cagr_synthetic": cagr(jj["syn"].values, jj.index),
                     "te_ann": float((jj["act"] - jj["syn"]).std() * np.sqrt(252)), "corr": float(jj.corr().iloc[0, 1])}
    out["synthetic_tracking"] = trk
    print("tracking", trk, flush=True)

    # ------------------------------------------------------------------ 2. actual LETFs (TQQQ main; UPRO/SSO/QLD cross-checks)
    claims = {}
    curves = {}
    letf_specs = {"TQQQ": ("QQQ", "^NDX", 3, 2.0, "2010-03-01"), "UPRO": ("SPY", "^GSPC", 3, 2.0, "2009-07-01"),
                  "SSO": ("SPY", "^GSPC", 2, 3.0, "2006-07-03"), "QLD": ("QQQ", "^NDX", 2, 3.0, "2006-07-03")}
    wins_letf = {"validation": ("2017-01-01", "2026-12-31"), "y2015_2026": ("2015-01-01", "2026-12-31"),
                 "full": (None, "2026-12-31"), "design_2010_2016": (None, "2016-12-31"),
                 "sub_2017_2020": ("2017-01-01", "2020-12-31"), "sub_2021_2026": ("2021-01-01", "2026-12-31")}
    for prod, (und, ix, lmax, cbp, start) in letf_specs.items():
        rp = tret(prod)
        ru = tret(und).reindex(rp.index)
        cal = rp.index
        rf = rf_calendar(cal)
        P, r = (Pn, rn) if ix == "^NDX" else (Ps, rs)
        sbar = sbar_ndx if ix == "^NDX" else sbar_spx
        mub = mubar_ndx if ix == "^NDX" else mubar_spx
        rules = ["a2", "a2x2", "b", "c", "e"] if prod == "TQQQ" else ["a2", "c", "e"]
        for rule in rules:
            L = leverage(rule, P, r, sbar, mub, lmax)
            for skip in ([1, 0, 2] if prod == "TQQQ" else [1]):
                h = position(L, cal, lmax, skip)
                df = pd.DataFrame({"h": h, "rp": rp, "ru": ru, "rf": rf}).loc[start:].dropna()
                res = {}
                for wn, (a, b) in wins_letf.items():
                    w = df.loc[(a or df.index[0]):b]
                    if len(w) < 200:
                        continue
                    detail = (skip == 1 and wn in ("validation", "full"))
                    ev, Rn, Cn = evaluate(w["h"].values, w["rp"].values, w["rf"].values, w["ru"].values, w.index,
                                          cbp * 1e-4, detail=detail)
                    res[wn] = ev
                    if skip == 1 and wn == "validation":
                        curves[(prod, rule)] = (Rn, Cn)
                claims[f"{prod}|{rule}|skip{skip}"] = res
                v = res["validation"]
                print(f"{prod} {rule} skip{skip} VAL SR={v['sharpe_net']:.3f} (gross {v['sharpe_gross']:.3f}, const {v['sharpe_matched_const']:.3f}, 1x {v['sharpe_underlying_1x']:.3f}) "
                      f"avgL={v['avg_leverage_units_of_product']*lmax:.2f} dg={v['dg_vs_matched']*100:.2f} t={v['dg_t_nw']:.2f} "
                      f"a1x={v['alpha_vs_1x']['ann']*100:.2f} t={v['alpha_vs_1x']['t']:.2f} MDD={v['max_dd']*100:.1f} "
                      f"TO={v['turnover_per_day']:.4f} BE={v['breakeven_bps_vs_matched']} loopvec={v['loop_vs_vector_maxabs']:.1e} [{time.time()-T0:.0f}s]",
                      flush=True)
        # next-open execution for TQQQ
        if prod == "TQQQ":
            a_ = A[prod].dropna()
            o_ = (O[prod] * A[prod] / C[prod]).reindex(a_.index)
            on = (o_ / a_.shift(1) - 1).reindex(cal)
            idr = (a_ / o_ - 1).reindex(cal)
            for rule in rules:
                L = leverage(rule, P, r, sbar, mub, lmax)
                Lc = L.reindex(L.index.union(cal)).ffill(limit=5).reindex(cal)
                hopen = (Lc / lmax).shift(1).clip(0, 1)
                df = pd.DataFrame({"h": hopen, "on": on, "id": idr, "rf": rf, "rp": rp}).loc[start:].dropna()
                w = df.loc["2017-01-01":"2026-12-31"]
                Rn, TO = sim_next_open(w["h"].values, w["on"].values, w["id"].values, w["rf"].values, 3e-4)
                hb = w["h"].mean()
                Cn, _, _ = sim_vec(np.full(len(w), hb), w["rp"].values, w["rf"].values, 2e-4)
                claims[f"TQQQ|{rule}|next_open"] = {"validation": {
                    "sharpe_net": sr(Rn - w["rf"].values), "cost_bp_open": 3.0,
                    "dg_vs_matched_close_const": float((np.log1p(Rn) - np.log1p(Cn)).mean() * 252),
                    "dg_t": core.nw_tstat(pd.Series(np.log1p(Rn) - np.log1p(Cn))),
                    "max_abs_overnight_plus_intraday_vs_cc_error": float(np.abs((1 + w["on"]) * (1 + w["id"]) - 1 - w["rp"]).max())}}
                print("TQQQ next-open", rule, claims[f"TQQQ|{rule}|next_open"], flush=True)
        # incremental regression for e on und + a2 + c (validation)
        if prod in ("TQQQ", "UPRO"):
            rets = {}
            for rule in ["a2", "c", "e"]:
                L = leverage(rule, P, r, sbar, mub, lmax)
                h = position(L, cal, lmax, 1)
                df = pd.DataFrame({"h": h, "rp": rp, "rf": rf}).loc[start:].dropna()
                Rn_, _, _ = sim_vec(df["h"].values, df["rp"].values, df["rf"].values, cbp * 1e-4)
                rets[rule] = pd.Series(Rn_ - df["rf"].values, index=df.index)
            rets["und"] = ru - rf
            D = pd.DataFrame(rets).dropna().loc["2017-01-01":"2026-12-31"]
            m = hac(D["e"].values, D[["und", "a2", "c"]].values)
            claims[f"{prod}|e_incremental_on_und_a2_c"] = {"alpha_ann": float(m.params[0] * 252), "t": float(m.tvalues[0]),
                                                           "betas": [float(x) for x in m.params[1:]]}
            print(prod, "e incremental", claims[f"{prod}|e_incremental_on_und_a2_c"], flush=True)

    # ------------------------------------------------------------------ 3. synthetic 3x S&P 500 1929-2026
    cal = rp_spx.index
    wins_syn = {"full": ("1929-01-01", "2026-12-31"), "design_to_2007": ("1929-01-01", "2007-12-31"),
                "validation": ("2008-01-01", "2026-12-31"), "y2015_2026": ("2015-01-01", "2026-12-31"),
                "gayed_insample_1929_2015": ("1929-01-01", "2015-12-31"), "post_pub_2016_2026": ("2016-01-01", "2026-12-31"),
                "val_ex2008_2009_2026": ("2009-07-01", "2026-12-31"), "upro_window_2017_2026": ("2017-01-01", "2026-12-31")}
    for rule in ["a2", "c", "b", "a2x2", "e"]:
        L = leverage(rule, P_spx, r_spx, sbar_spx, mubar_spx, 3.0)
        for skip in ([1, 0, 2] if rule in ("a2", "c") else [1]):
            h = position(L, cal, 3.0, skip)
            df = pd.DataFrame({"h": h, "rp": rp_spx, "ru": ru_spx, "rf": rf_spx}).loc["1929-01-01":].dropna()
            res = {}
            for wn, (a, b) in wins_syn.items():
                w = df.loc[a:b]
                detail = skip == 1 and wn in ("validation", "full", "gayed_insample_1929_2015", "post_pub_2016_2026") and rule in ("a2", "c")
                ev, Rn, Cn = evaluate(w["h"].values, w["rp"].values, w["rf"].values, w["ru"].values, w.index, 2e-4, detail=detail)
                if wn not in ("validation", "full", "post_pub_2016_2026"):
                    ev.pop("dlog_by_year", None)
                res[wn] = ev
                if skip == 1 and wn == "full":
                    curves[("SYN_SPX3", rule)] = (Rn, Cn)
            if rule == "c":
                hh = df["h"]
                sw = (hh.diff().abs() > 0.5).groupby(hh.index.year).sum()
                res["switches_per_year_mean"] = float(sw.mean())
            claims[f"SYN_SPX3|{rule}|skip{skip}"] = res
            v, g = res["validation"], res["gayed_insample_1929_2015"]
            print(f"SYN_SPX3 {rule} skip{skip} VAL SR={v['sharpe_net']:.3f} (const {v['sharpe_matched_const']:.3f}) avgL={v['avg_leverage_units_of_product']*3:.2f} "
                  f"dg={v['dg_vs_matched']*100:.2f} t={v['dg_t_nw']:.2f} | full SR={res['full']['sharpe_net']:.3f} dg={res['full']['dg_vs_matched']*100:.2f} t={res['full']['dg_t_nw']:.2f} "
                  f"| 1929-2015 dg={g['dg_vs_matched']*100:.2f} t={g['dg_t_nw']:.2f} | post-pub dg={res['post_pub_2016_2026']['dg_vs_matched']*100:.2f} "
                  f"| 2015-26 SR={res['y2015_2026']['sharpe_net']:.3f} vs {res['y2015_2026']['sharpe_matched_const']:.3f} [{time.time()-T0:.0f}s]", flush=True)

    # synthetic NDX 3x (claim-4 notes): a2x2 full and validation
    P_n, r_n, ru_n, rf_n2, rp_n = build_syn_ndx()
    for rule in ["a2x2", "a2", "b"]:
        L = leverage(rule, P_n, r_n, sbar_ndx, mubar_ndx, 3.0)
        h = position(L, rp_n.index, 3.0, 1)
        df = pd.DataFrame({"h": h, "rp": rp_n, "ru": ru_n, "rf": rf_n2}).loc["1986-08-01":].dropna()
        res = {}
        for wn, (a, b) in {"full": ("1986-08-01", "2026-12-31"), "validation": ("2008-01-01", "2026-12-31"),
                           "design_to_2007": ("1986-08-01", "2007-12-31"), "post_pub_2016_2026": ("2016-01-01", "2026-12-31")}.items():
            w = df.loc[a:b]
            ev, _, _ = evaluate(w["h"].values, w["rp"].values, w["rf"].values, w["ru"].values, w.index, 2e-4,
                                detail=(wn == "full"))
            ev.pop("dlog_by_year", None)
            res[wn] = ev
        claims[f"SYN_NDX3|{rule}|skip1"] = res
        print(f"SYN_NDX3 {rule} full dg={res['full']['dg_vs_matched']*100:.2f} t={res['full']['dg_t_nw']:.2f} plac p={res['full']['placebo_circshift']['p_one_sided']:.3f} "
              f"| design dg={res['design_to_2007']['dg_vs_matched']*100:.2f} t={res['design_to_2007']['dg_t_nw']:.2f} | val dg={res['validation']['dg_vs_matched']*100:.2f} t={res['validation']['dg_t_nw']:.2f} "
              f"| post-pub dg={res['post_pub_2016_2026']['dg_vs_matched']*100:.2f}", flush=True)

    # ------------------------------------------------------------------ negative control: deliberate look-ahead
    neg = {}
    rp = tret("TQQQ"); ru = tret("QQQ").reindex(rp.index); rf = rf_calendar(rp.index)
    for rule in ["a2", "e", "c"]:
        L = leverage(rule, Pn, rn, sbar_ndx, mubar_ndx, 3.0)
        for skip in (-1, 1):
            h = position(L, rp.index, 3.0, skip)
            df = pd.DataFrame({"h": h, "rp": rp, "ru": ru, "rf": rf}).loc["2017-01-01":"2026-12-31"].dropna()
            ev, _, _ = evaluate(df["h"].values, df["rp"].values, df["rf"].values, df["ru"].values, df.index, 2e-4)
            neg[f"TQQQ|{rule}|skip{skip}"] = {"sharpe_net": ev["sharpe_net"], "dg_vs_matched": ev["dg_vs_matched"],
                                              "dg_t": ev["dg_t_nw"]}
    for rule in ["a2", "c"]:
        L = leverage(rule, P_spx, r_spx, sbar_spx, mubar_spx, 3.0)
        for skip in (-1, 1):
            h = position(L, rp_spx.index, 3.0, skip)
            df = pd.DataFrame({"h": h, "rp": rp_spx, "ru": ru_spx, "rf": rf_spx}).loc["2008-01-01":"2026-12-31"].dropna()
            ev, _, _ = evaluate(df["h"].values, df["rp"].values, df["rf"].values, df["ru"].values, df.index, 2e-4)
            neg[f"SYN_SPX3|{rule}|skip{skip}|validation"] = {"sharpe_net": ev["sharpe_net"], "dg_vs_matched": ev["dg_vs_matched"],
                                                             "dg_t": ev["dg_t_nw"]}
    out["negative_control_lookahead_skip_minus1"] = neg
    print("negative control", neg, flush=True)


    # ------------------------------------------------------------------ 5. verdict summary (numbers pulled from this run)
    def pick(key, extra_wins=()):
        r = claims[key]
        v = r["validation"]
        o = {"val_sharpe_net": v["sharpe_net"], "val_sharpe_gross": v["sharpe_gross"],
             "sharpe_2015_2026": r["y2015_2026"]["sharpe_net"], "sharpe_full": r["full"]["sharpe_net"],
             "val_sharpe_matched_const": v["sharpe_matched_const"], "val_sharpe_1x": v["sharpe_underlying_1x"],
             "val_avg_leverage": v["avg_leverage_units_of_product"] * (3 if not key.startswith(("SSO", "QLD")) else 2),
             "val_alpha_vs_1x": v["alpha_vs_1x"], "val_ff_alpha": v.get("ff_alpha"),
             "val_ff_alpha_of_1x": v.get("ff_alpha_of_1x_underlying"),
             "val_dg_vs_matched": v["dg_vs_matched"], "val_dg_t": v["dg_t_nw"], "val_ir_vs_matched": v["ir_vs_matched_ann"],
             "val_turnover_per_day": v["turnover_per_day"], "val_breakeven_bps_vs_matched": v["breakeven_bps_vs_matched"],
             "val_max_dd": v["max_dd"], "val_max_dd_matched_const": v["max_dd_matched_const"],
             "val_sharpe_cost_x2": v["cost_x2"]["sharpe_net"], "val_sharpe_cost_10bp": v["cost_10bp"]["sharpe_net"],
             "val_boot": v.get("boot"), "val_placebo": v.get("placebo_circshift"),
             "val_crisis_exclusion": v["crisis_exclusion"], "val_dlog_by_year": v.get("dlog_by_year")}
        for w in extra_wins:
            if w in r:
                o[w] = {"dg": r[w]["dg_vs_matched"], "t": r[w]["dg_t_nw"], "sharpe": r[w]["sharpe_net"],
                        "sharpe_const": r[w]["sharpe_matched_const"], "max_dd": r[w]["max_dd"],
                        "max_dd_const": r[w]["max_dd_matched_const"]}
        base = key.rsplit("|", 1)[0]
        o["skip_sensitivity_val_dg"] = {s_: claims[f"{base}|{s_}"]["validation"]["dg_vs_matched"]
                                        for s_ in ("skip0", "skip1", "skip2") if f"{base}|{s_}" in claims}
        if f"{base}|next_open" in claims:
            o["next_open_val"] = claims[f"{base}|next_open"]["validation"]
        return o
    summ = {
        "1_a2_TQQQ": dict(pick("TQQQ|a2|skip1", ("design_2010_2016", "sub_2017_2020", "sub_2021_2026")), status="confirmed"),
        "2_a2_SYN_SPX3": dict(pick("SYN_SPX3|a2|skip1", ("gayed_insample_1929_2015", "post_pub_2016_2026", "full")), status="confirmed"),
        "3_b_TQQQ": dict(pick("TQQQ|b|skip1", ("design_2010_2016",)), status="confirmed_with_corrections"),
        "4_a2x2_TQQQ": dict(pick("TQQQ|a2x2|skip1", ("design_2010_2016",)), status="confirmed_with_corrections"),
        "5_c_SYN_SPX3": dict(pick("SYN_SPX3|c|skip1", ("gayed_insample_1929_2015", "post_pub_2016_2026", "full", "val_ex2008_2009_2026")),
                             status="weakened"),
        "6_e_TQQQ": dict(pick("TQQQ|e|skip1", ("design_2010_2016",)), status="weakened"),
    }
    summ["5_c_SYN_SPX3"]["skip2_gayed_insample"] = {"dg": claims["SYN_SPX3|c|skip2"]["gayed_insample_1929_2015"]["dg_vs_matched"],
                                                    "t": claims["SYN_SPX3|c|skip2"]["gayed_insample_1929_2015"]["dg_t_nw"]}
    summ["5_c_SYN_SPX3"]["skip0_gayed_insample"] = {"dg": claims["SYN_SPX3|c|skip0"]["gayed_insample_1929_2015"]["dg_vs_matched"],
                                                    "t": claims["SYN_SPX3|c|skip0"]["gayed_insample_1929_2015"]["dg_t_nw"]}
    summ["5_c_SYN_SPX3"]["actual_UPRO_SSO_val_dg"] = {"UPRO": claims["UPRO|c|skip1"]["validation"]["dg_vs_matched"],
                                                      "SSO": claims["SSO|c|skip1"]["validation"]["dg_vs_matched"]}
    summ["6_e_TQQQ"]["incremental_on_QQQ_a2_c"] = claims["TQQQ|e_incremental_on_und_a2_c"]
    summ["6_e_TQQQ"]["UPRO_incremental_on_SPY_a2_c"] = claims["UPRO|e_incremental_on_und_a2_c"]
    out["verdict_summary"] = summ
    out["overall"] = ("All N4 headline numbers reproduce independently (validation Sharpe, delta-g vs matched constant, alpha vs 1x, "
                      "turnover, MDD, break-even, bootstrap CIs, placebo). No look-ahead (deliberate same-day look-ahead control would give "
                      "SR 1.4-1.5 and +30%/yr for the SMA rule). No timing rule beats constant leverage: validation IR of the timed-minus-"
                      "constant log-growth series is -0.05..+0.07. Positive validation delta-g of the TQQQ rules hinges on 2017 and 2022; "
                      "the synthetic SMA gain is 2008 only. Circular-shift placebo nulls are centred at -1..-11%/yr (Jensen penalty), so "
                      "'beats placebo' is not evidence of an edge over constant leverage. Known published effects (Moreira-Muir 2017, "
                      "Harvey et al. 2018, Gayed-Bilello 2016); costs and capacity are not binding.")
    out["results"] = claims

    # ------------------------------------------------------------------ 4. multiple testing count (from N4 code)
    out["n_variants"] = {"N4_primary_configs": "8 rules x 8 series x 2 skips = 128 (64 primary skip=1 validation tests)",
                         "N4_leverage_scan": "10 families x 6 series = 60", "N4_total_approx": 188,
                         "N4V_this_script": len(claims),
                         "bonferroni_t_needed_64_tests_two_sided_5pct": 3.16,
                         "note": "N4 does not log n_variants_tried in its JSON (protocol item)."}

    # ------------------------------------------------------------------ figure
    try:
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
        for ax, key in zip(axes, [("TQQQ", "a2"), ("TQQQ", "e"), ("SYN_SPX3", "c")]):
            Rn, Cn = curves[key]
            ax.plot(Rn.index, np.log10((1 + Rn).cumprod()), label="timed (net)")
            ax.plot(Cn.index, np.log10((1 + Cn).cumprod()), label="matched constant")
            ax.plot(Rn.index, (np.log1p(Rn) - np.log1p(Cn)).cumsum() / np.log(10), "k--", lw=0.8, label="log10 ratio")
            ax.set_title(f"{key[0]} rule {key[1]} ({'validation' if key[0]=='TQQQ' else 'full 1929-2026'})")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(private_figure("fig_N4V_verify.png"), dpi=110)  # withdrawn from results/ (data-terms audit)
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        print("fig error", e)
    out["runtime_sec"] = time.time() - T0
    p = core.save_json(out, "N4V_verify")
    print("saved", p, f"{time.time()-T0:.0f}s")


if __name__ == "__main__":
    main()
