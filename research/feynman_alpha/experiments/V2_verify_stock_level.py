#!/usr/bin/env python3
"""V2 -- ADVERSARIAL VERIFICATION of the round-1 STOCK-LEVEL claims (Yahoo S&P1500 survivors panel).

Claims under test
  C1 (E8_self_energy)  market + GICS sub-industry residual weekly reversal (RES_w), skip = 1 trading day: validation
                       2008-2026 SR 0.84 vs 0.52 plain reversal (STR_w), incremental alpha 2.8%/yr t 3.0; 50% partial
                       rebalancing (RES_w_smooth50) SR 1.00, FF5+UMD+STR alpha 6.1% t 4.5; break-even 4.2 / 10.5 bp.
  C2 (E6_stock_propagators) sector-neutral leader->follower catch-up gap (lf_gap_secneu) weekly SR 1.22, alpha t 4.5,
                       break-even 7.4 bp; Fama-MacBeth peer slope t 0.8 => 'variance reduction, not prediction'.
  C3 (E7_stock_vertices_tadpoles) monthly Wick-ordered volume vertex :r*AV: (V_rAV), validation SR 0.59, alpha t 2.8,
                       break-even ~8 bp, half reproduced by an |r|-matched AV permutation, fades in PIT S&P500.

Checks (all hyper-parameters copied from the original scripts; nothing is tuned here)
  R   exact replication through the original code paths (E8 functions, E6_lib, the E7 recipe re-coded) plus an
      independent float64 re-implementation of the C1 decomposition (alignment / bug check)
  LA  look-ahead and data: betas lagged one week; window alignment; the shared panel's split-adjusted-$2 mask (a
      look-ahead filter that also turns crash days inside holding windows into 0 returns) vs returns rebuilt from
      adjusted close with data-error masks only
  SV  survivorship: S&P500 point-in-time subset (Wikipedia 'date added' <= formation date), current S&P500 at all dates,
      future-added S&P500 names before their addition, S&P400/600 names; coverage of the true S&P500 by the panel
  CR  crisis dependence: validation stats without 2008, 2009, 2020 (and without 2008-11 + 2020); long vs short leg
  TC  costs: flat grid; index-tier half-spreads (S&P500/400/600 = 2/5/10 bp and 3/8/15 bp); Abdi-Ranaldo (2017)
      close-high-low spread estimates (monthly, trailing-12m median, lagged one month) on the names actually traded
  OV  overlap of C1 and C2: return correlation, weight correlation, incremental alpha both ways; a Da-Liu-Schaumburg
      style industry-adjusted reversal (own minus EW sub-industry return) as the known-anomaly benchmark
  PL  placebo: C1 with randomly permuted GICS (sub-industry, sector) label pairs (3 seeds)

Run: cd research/feynman_alpha && timeout 1800 python3 experiments/V2_verify_stock_level.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
import core  # noqa: E402
import E8_self_energy as E8  # noqa: E402  (functions only; its main() is not executed)
import E6_lib as L6  # noqa: E402

warnings.filterwarnings("ignore")
T0 = time.time()
NAME = "V2_verify_stock_level"
PER = dict(E8.STOCK_PERIODS)   # full_2000_2026 / design_2000_2007 / valid_2008_2026 / recent_2015_2026
VAL, REC = "valid_2008_2026", "recent_2015_2026"
FCOLS = E8.FCOLS
SP_FILE = ROOT / "data" / "raw" / "other" / "sp500_date_added_wikipedia.csv"
COSTS_FLAT = (2, 5, 10, 15)
TIERS = {"tier_2_5_10": {"SP500": 2.0, "SP400": 5.0, "SP600": 10.0},
         "tier_3_8_15": {"SP500": 3.0, "SP400": 8.0, "SP600": 15.0}}
CRISIS = {"ex2008": [2008], "ex2009": [2009], "ex2020": [2020], "ex2008_09_20": [2008, 2009, 2020],
          "ex2008_11_20": [2008, 2009, 2010, 2011, 2020]}
VARIANTS: list[str] = []
OUT: dict = {"experiment": NAME,
             "claims": {"C1": "E8 RES_w skip1 valid SR 0.84 vs STR_w 0.52; incr alpha 2.8% t 3.0; RES_w_smooth50 SR 1.00 "
                              "alpha 6.1% t 4.5; BE 4.2 bp (raw) / 10.5 bp (smoothed)",
                        "C2": "E6 lf_gap_secneu weekly SR 1.22, alpha t 4.5, BE 7.4 bp; FM peer slope t 0.8",
                        "C3": "E7 monthly V_rAV skip1 valid SR 0.59, alpha t 2.8 (French monthly factors), BE ~8 bp; "
                              "|r|-matched AV placebo reproduces ~half; fades in PIT S&P500"}}


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def fl(x, nd=4):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(x) else round(x, nd)


def sr(x, ppy):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(ppy)) if len(x) > 5 and x.std() > 0 else np.nan


def cpt(d):
    """compact a perf dict from E8.evaluate (core.perf + falpha)"""
    if not d:
        return None
    ff = d.get("ff", {})
    out = {"sharpe": fl(d.get("sharpe"), 3), "t": fl(d.get("t_nw"), 2), "mean_ann": fl(d.get("mean_ann")),
           "alpha_ann": fl(ff.get("alpha_ann")), "alpha_t": fl(ff.get("alpha_t"), 2),
           "turnover": fl(d.get("turnover_per_period"), 3), "breakeven_bps": fl(d.get("breakeven_bps"), 2), "n": d.get("n")}
    for c in (5, 10, 15):
        if f"sharpe_net{c}" in d:
            out[f"sr_net{c}"] = fl(d[f"sharpe_net{c}"], 3)
    return out


def cpt6(d):
    """compact an E6_lib.summarize dict"""
    if not d:
        return None
    ff = d.get("ff", {})
    return {"sharpe": fl(d.get("sharpe"), 3), "t": fl(d.get("t_nw"), 2), "mean_ann": fl(d.get("mean_ann")),
            "alpha_ann": fl(ff.get("alpha_ann")), "alpha_t": fl(ff.get("alpha_t"), 2),
            "turnover": fl(d.get("turnover"), 3), "breakeven_bps": fl(d.get("breakeven_bps"), 2), "n": d.get("n")}


def line(tag, r, sk="skip1"):
    v, c = r[sk].get(VAL) or {}, r[sk].get(REC) or {}
    return (f"{tag:30s} {sk}: valid SR={v.get('sharpe')} t={v.get('t')} a={v.get('alpha_ann')} ta={v.get('alpha_t')} "
            f"BE={v.get('breakeven_bps')} | recent SR={c.get('sharpe')} ta={c.get('alpha_t')}")


# ============================================================================== data helpers
def clean_returns(cols, index):
    """E7 recipe: returns from Yahoo adjusted close with data-error masks only (|r|>75%, isolated spike-reversal).
    No split-adjusted '$2' mask (that mask uses FUTURE split history and zeroes crash days inside holding windows)."""
    ac = pd.read_parquet(core.CLEAN / "yahoo_adjclose.parquet")
    ac.columns = ac.columns.astype(str)
    ac = ac.reindex(columns=cols)
    r = ac.pct_change(fill_method=None)
    spike = (r.abs() > 0.4) & (r.shift(-1).abs() > 0.3) & (np.sign(r) != np.sign(r.shift(-1)))
    bad = (r.abs() > 0.75) | spike | spike.shift(1, fill_value=False)
    return r.mask(bad).reindex(index)


def ar_halfspread(cols):
    """Abdi-Ranaldo (2017) spread from daily close/high/low: S^2 = 4 E[(c_t - eta_t)(c_t - eta_{t+1})], eta = mid-range
    (logs).  Monthly mean of the 2-day terms (>=10 obs), S = sqrt(max(.,0)), half-spread = S/2; the value used in
    month m is the trailing 12-month median up to month m-1 (past-only).  Returns (raw monthly, used) DataFrames."""
    H, Lw, C = (core.load(n) for n in ("yahoo_high", "yahoo_low", "yahoo_close"))
    for X in (H, Lw, C):
        X.columns = X.columns.astype(str)
    idx = C.index
    H, Lw, C = (X.reindex(index=idx, columns=cols) for X in (H, Lw, C))
    h, l, c = (np.log(X.where(X > 0).values.astype(np.float64)) for X in (H, Lw, C))
    del H, Lw, C
    ok = np.isfinite(h) & np.isfinite(l) & np.isfinite(c) & (h >= l) & (c <= h + 1e-4) & (c >= l - 1e-4)
    eta = np.where(ok, 0.5 * (h + l), np.nan)
    cc = np.where(ok, c, np.nan)
    del h, l, c, ok
    eta_n = np.vstack([eta[1:], np.full((1, eta.shape[1]), np.nan)])
    s2 = pd.DataFrame(4.0 * (cc - eta) * (cc - eta_n), index=idx, columns=cols)
    del eta, cc, eta_n
    per = idx.to_period("M")
    m = s2.groupby(per).mean()
    n = s2.notna().groupby(per).sum()
    hs = np.sqrt(m.where(n >= 10).clip(lower=0.0)) / 2.0
    return hs, hs.rolling(12, min_periods=6).median().shift(1)


VIX = core.vix().sort_index()
VIX = VIX[~VIX.index.duplicated(keep="last")]
VIX_MED = float(VIX.loc["1990":].median())


def hs_matrix(hs_used, labels, cols, tag_index, model):
    """(K, N) one-way cost (half-spread, decimal) for formation labels under a cost model.
    'tier_vix': tier_2_5_10 scaled by clip(VIX_t / median VIX, 0.5, 3) (spreads widen with volatility)."""
    tiers = TIERS["tier_2_5_10"]
    tier_arr = np.array([tiers.get(t, 10.0) for t in tag_index], dtype=np.float64) / 1e4
    if model == "tier_vix":
        sc = (VIX.reindex(pd.DatetimeIndex(labels), method="ffill") / VIX_MED).clip(0.5, 3.0).fillna(1.0).values
        return sc[:, None] * tier_arr[None, :]
    if model in TIERS:
        t2 = np.array([TIERS[model].get(t, 15.0) for t in tag_index], dtype=np.float64) / 1e4
        return np.broadcast_to(t2, (len(labels), len(cols))).copy()
    H = hs_used.reindex(pd.DatetimeIndex(labels).to_period("M")).reindex(columns=cols).values
    H = np.clip(H, 0.5e-4, 0.02)
    return np.where(np.isfinite(H), H, tier_arr[None, :])


def dW_np(W, Rdrift):
    """per-name |w_t - drifted w_{t-1}| (core.turnover internals).  Rdrift row k = return over the period ending at k."""
    Wf = np.nan_to_num(np.asarray(W, dtype=np.float64))
    prev = np.vstack([np.zeros((1, Wf.shape[1])), Wf[:-1]])
    dr = prev * (1.0 + np.nan_to_num(np.asarray(Rdrift, dtype=np.float64)))
    sc = np.abs(dr).sum(1, keepdims=True) / 2.0
    dr = np.where(sc > 0, dr / np.where(sc > 0, sc, 1.0), 0.0)
    return np.abs(Wf - dr)


def cost_analysis(pr, D, labels, HS: dict, shift_to_realised=True, ppy=52):
    """pr: realised-date-indexed gross returns; D: (K,N) |dw| at formation labels; HS: model -> (K,N) half-spreads."""
    to = pd.Series(D.sum(1), index=labels)
    out = {}
    curves = {}
    models = {f"flat{c}": None for c in COSTS_FLAT}
    models.update(HS)
    for mname, H in models.items():
        if H is None:
            cst = to * (float(mname[4:]) / 1e4)
        else:
            cst = pd.Series(np.nansum(D * H, axis=1), index=labels)
        creal = (cst.shift(1) if shift_to_realised else cst).reindex(pr.index).fillna(0.0)
        toreal = (to.shift(1) if shift_to_realised else to).reindex(pr.index).fillna(0.0)
        d = {}
        for pn in (VAL, REC):
            a, b = PER[pn]
            x, cx, tx = pr.loc[a:b], creal.loc[a:b], toreal.loc[a:b]
            net = x - cx
            d[pn] = {"sr_gross": fl(sr(x, ppy), 3), "sr_net": fl(sr(net, ppy), 3), "mean_net_ann": fl(net.mean() * ppy),
                     "cost_ann": fl(cx.mean() * ppy), "eff_halfspread_bps": fl(cx.sum() / tx.sum() * 1e4, 2)
                     if tx.sum() > 0 else None}
        out[mname] = d
    # net Sharpe vs flat one-way cost curve (validation)
    a, b = PER[VAL]
    x = pr.loc[a:b]
    toreal = to.shift(1 if shift_to_realised else 0).reindex(pr.index).fillna(0.0).loc[a:b]
    for c in range(0, 21):
        curves[c] = fl(sr(x - c / 1e4 * toreal, ppy), 3)
    out["net_sr_curve_valid_bps0_20"] = curves
    return out


def crisis_tab(pr, F, ppy, base=None, a="2008-01-01", b="2026-12-31"):
    x0 = pr.loc[a:b].dropna()
    out = {}
    for lab, yrs in [("all", [])] + list(CRISIS.items()):
        x = x0[~x0.index.year.isin(yrs)]
        fa = L6.ols_alpha(x, F[FCOLS], ppy)
        d = {"n": int(len(x)), "sharpe": fl(sr(x, ppy), 3), "t": fl(core.nw_tstat(x), 2), "mean_ann": fl(x.mean() * ppy),
             "alpha_ann": fl(fa["alpha_ann"]), "alpha_t": fl(fa["alpha_t"], 2)}
        if base is not None:
            fb = L6.ols_alpha(x, pd.concat([base.rename("base"), F[FCOLS]], axis=1), ppy)
            d["incr_alpha_ann"], d["incr_alpha_t"] = fl(fb["alpha_ann"]), fl(fb["alpha_t"], 2)
        out[lab] = d
    x21 = x0.loc["2021-01-01":]
    out["since_2021"] = {"n": int(len(x21)), "sharpe": fl(sr(x21, ppy), 3), "t": fl(core.nw_tstat(x21), 2),
                         "mean_ann": fl(x21.mean() * ppy)}
    tot = x0.sum()
    out["annual_sum"] = {int(k): fl(v) for k, v in x0.groupby(x0.index.year).sum().items()}
    for lab, yrs in (("share_valid_pnl_2008_09_20", [2008, 2009, 2020]),
                     ("share_valid_pnl_2008_11_20", [2008, 2009, 2010, 2011, 2020])):
        out[lab] = fl(x0[x0.index.year.isin(yrs)].sum() / tot, 3) if tot != 0 else None
    return out


def alpha_reg(y, X, ppy):
    df = pd.concat([y.rename("y"), X], axis=1, join="inner").dropna()
    if len(df) < 30:
        return {"alpha_ann": np.nan, "alpha_t": np.nan, "n": len(df)}
    lags = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    m = sm.OLS(df["y"], sm.add_constant(df.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"alpha_ann": float(m.params["const"] * ppy), "alpha_t": float(m.tvalues["const"]), "n": int(len(df))}


def wlab(idx):
    """map any date index to its W-FRI week label (Friday 00:00)"""
    return pd.DatetimeIndex(idx).to_period("W-FRI").end_time.normalize()


# ============================================================================== C1 machinery
def my_decomp(Rv, sub, sec, pos, L=252, min_obs=200, beta_lag=0, clip=(-1.0, 4.0)):
    """Independent float64 re-implementation of the E8 (a) decomposition at weekly formation positions.
    own = sum of r_i over days with a peer return; r_s = ex-self sub-industry mean (sector if < 3 peers); r_m = EW mean;
    betas from moments over rows (p-L, p]; beta_lag > 0 uses the betas of formation row k - beta_lag."""
    T, N = Rv.shape
    V = np.isfinite(Rv)
    Vf = V.astype(np.float64)
    X0 = np.where(V, Rv, 0.0).astype(np.float64)

    def exself(codes):
        G = int(codes.max()) + 1
        M = np.zeros((N, G))
        M[np.arange(N), codes] = 1.0
        num = (X0 @ M)[:, codes] - X0
        cnt = (Vf @ M)[:, codes] - Vf
        with np.errstate(invalid="ignore", divide="ignore"):
            return num / cnt, cnt

    ms, cs = exself(sub)
    rs = np.where(cs >= 3, ms, np.nan)
    del ms, cs
    mc, cc = exself(sec)
    rs = np.where(np.isfinite(rs), rs, np.where(cc >= 3, mc, np.nan))
    del mc, cc
    rm = X0.sum(1) / np.maximum(Vf.sum(1), 1.0)
    v = V & np.isfinite(rs)
    y = np.where(v, X0, 0.0)
    z = np.where(v, rs, 0.0)
    x = np.where(v, rm[:, None], 0.0)
    n = v.astype(np.float64)
    del rs, X0, Vf, V

    def roll(A):
        C = np.vstack([np.zeros((1, N)), np.cumsum(A, axis=0)])
        return C[pos + 1] - C[np.maximum(pos + 1 - L, 0)]

    def wsum(A):
        C = np.vstack([np.zeros((1, N)), np.cumsum(A, axis=0)])
        o = np.full((len(pos), N), np.nan)
        o[1:] = C[pos[1:] + 1] - C[pos[:-1] + 1]
        return o

    nn, Sx, Sy, Sz = roll(n), roll(x), roll(y), roll(z)
    Sxx, Szz, Sxy, Sxz, Syz = roll(x * x), roll(z * z), roll(x * y), roll(x * z), roll(y * z)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, my, mz = Sx / nn, Sy / nn, Sz / nn
        vxx, cxy, cxz = Sxx / nn - mx * mx, Sxy / nn - mx * my, Sxz / nn - mx * mz
        vzz, cyz = Szz / nn - mz * mz, Syz / nn - my * mz
        bm, gm = cxy / vxx, cxz / vxx
        bs = (cyz - gm * cxy) / (vzz - gm * cxz)
    bad = (nn < min_obs) | ~np.isfinite(bm) | ~np.isfinite(gm) | ~np.isfinite(bs)
    bm, gm, bs = (np.where(bad, np.nan, np.clip(q, *clip)) for q in (bm, gm, bs))
    if beta_lag > 0:
        bm, gm, bs = (np.vstack([np.full((beta_lag, N), np.nan), q[:-beta_lag]]) for q in (bm, gm, bs))
    own, smk, ssb, nv = wsum(y), wsum(x), wsum(z), wsum(n)
    mkt = bm * smk
    ind = bs * (ssb - gm * smk)
    res = own - mkt - ind
    indadj = own - ssb
    for q in (own, mkt, ind, res, indadj):
        q[~np.isfinite(bm)] = np.nan
    return {"own": own, "mkt": mkt, "ind": ind, "res": res, "nv": nv, "indadj": indadj}


def c1_signals(P, dw, tick):
    for c in ("own", "mkt", "ind", "res", "indadj"):
        if c in P:
            P[c] = np.where(P["nv"] < 3, np.nan, P[c])
    ok = np.isfinite(P["res"]) & np.isfinite(P["ind"])

    def DF(x):
        return E8.mask_before(pd.DataFrame(x, index=dw, columns=tick), E8.SIG_START).where(ok)
    S = {"STR": DF(-P["own"]), "RES": DF(-P["res"])}
    if "indadj" in P:
        S["INDADJ"] = DF(-P["indadj"])
    return S


def ev(name, Rps, Fps, S=None, W=None, count=True):
    if count:
        VARIANTS.append(name)
    res = E8.evaluate(name, S, Rps, Fps, "w", PER, W=W, costs=(5, 10, 15), count=False)
    return {sk: {pn: cpt(d) for pn, d in r.items()} for sk, r in res.items()}


def holding(Rv, pw, dw, tick):
    T = Rv.shape[0]
    Clog = E8.csum0(np.log1p(Rv))
    Ccnt = E8.csum0(np.isfinite(Rv).astype(np.float32))
    return {s: pd.DataFrame(E8.hold_returns(Clog, Ccnt, pw, s, T), index=dw, columns=tick) for s in (0, 1)}


def inc_tab(name, base, Fps):
    r = E8.incremental(name, [base], Fps, "w", PER)
    return {sk: {pn: {"alpha_ann": fl(v.get("alpha_ann")), "alpha_t": fl(v.get("alpha_t"), 2)} for pn, v in d.items()}
            for sk, d in r.items()}


# ============================================================================== C1
def c1_block(C):
    log("C1: loading shared stk panel (E8 path)")
    R, uni, sec_codes, sub_codes = E8.load_stock_panel("stk", start="1998-01-01")
    dates, tick = R.index, R.columns
    T, N = R.shape
    Rv = R.values.astype(np.float32)
    pw = E8.period_end_pos(dates, "W-FRI")
    dw = dates[pw]
    K = len(pw)
    tags = uni["index"].fillna("SP600").values
    Fps = {s: E8.factor_periods(dates, pw, s) for s in (0, 1)}
    Rps = holding(Rv, pw, dw, tick)
    O = {}
    # ---------------------------------------------------------------- R: exact replication (E8 functions)
    parts, _, _, _ = E8.stock_decomposition(Rv, sub_codes, sec_codes, {"w": (pw, [("1w", 1, 0)])})
    S8 = c1_signals(parts[("w", "1w")], dw, tick)
    del parts
    rep = {}
    W_str = core.cs_rank_weights(S8["STR"])
    W_res = core.cs_rank_weights(S8["RES"])
    rep["STR_w"] = ev("C1_STR_w", Rps, Fps, W=W_str)
    rep["RES_w"] = ev("C1_RES_w", Rps, Fps, W=W_res)
    rep["STR_w_smooth50"] = ev("C1_STR_w_sm50", Rps, Fps, W=E8.smooth_weights(W_str, 0.5))
    rep["RES_w_smooth50"] = ev("C1_RES_w_sm50", Rps, Fps, W=E8.smooth_weights(W_res, 0.5))
    rep["incr_RES_over_STR"] = inc_tab("C1_RES_w", "C1_STR_w", Fps)
    rep["incr_RESsm_over_STRsm"] = inc_tab("C1_RES_w_sm50", "C1_STR_w_sm50", Fps)
    for k in ("STR_w", "RES_w", "STR_w_smooth50", "RES_w_smooth50"):
        log(line("replicate " + k, rep[k]))
    v = rep["incr_RES_over_STR"]["skip1"][VAL]
    log(f"replicate incr RES|STR skip1 valid a={v['alpha_ann']} t={v['alpha_t']}")
    O["replication"] = rep
    # smoothing sensitivity (alpha=0.5 was chosen after seeing lag-1-week predictability on the FULL sample)
    O["smoothing_sensitivity_RES"] = {}
    for al in (0.3, 0.7):
        r = ev(f"C1_RES_w_sm{int(al * 100)}", Rps, Fps, W=E8.smooth_weights(W_res, al))
        O["smoothing_sensitivity_RES"][str(al)] = {sk: {pn: r[sk][pn] for pn in (VAL, REC)} for sk in r}
        log(line(f"smooth alpha={al}", r))
    # ---------------------------------------------------------------- independent decomposition + beta lag
    Pm = my_decomp(Rv, sub_codes, sec_codes, pw, beta_lag=0)
    Sm = c1_signals(Pm, dw, tick)
    del Pm
    ind = {}
    ind["RES_w_indep"] = ev("C1_RES_w_indep", Rps, Fps, W=core.cs_rank_weights(Sm["RES"]))
    ind["INDADJ_w"] = ev("C1_INDADJ_w", Rps, Fps, W=core.cs_rank_weights(Sm["INDADJ"]))
    a8, am = E8.RET["C1_RES_w"][1], E8.RET["C1_RES_w_indep"][1]
    j = pd.concat([a8, am], axis=1, join="inner").dropna()
    ind["corr_series_E8_vs_indep_skip1"] = fl(j.corr().iloc[0, 1], 5)
    sig_corr = []
    for k in range(0, K, 13):
        x1, x2 = S8["RES"].values[k], Sm["RES"].values[k]
        m = np.isfinite(x1) & np.isfinite(x2)
        if m.sum() > 50:
            sig_corr.append(np.corrcoef(x1[m], x2[m])[0, 1])
    ind["mean_cs_corr_signal_E8_vs_indep"] = fl(np.mean(sig_corr), 5)
    j2 = pd.concat([E8.RET["C1_INDADJ_w"][1], a8], axis=1, join="inner").loc["2008":].dropna()
    ind["corr_INDADJ_vs_RES_skip1_valid"] = fl(j2.corr().iloc[0, 1], 3)
    ind["incr_RES_over_INDADJ"] = inc_tab("C1_RES_w", "C1_INDADJ_w", Fps)
    ind["incr_INDADJ_over_STR"] = inc_tab("C1_INDADJ_w", "C1_STR_w", Fps)
    log(line("independent RES_w", ind["RES_w_indep"]) + f" | corr(E8,indep)={ind['corr_series_E8_vs_indep_skip1']}")
    log(line("DLS industry-adj reversal", ind["INDADJ_w"]) + f" | corr with RES={ind['corr_INDADJ_vs_RES_skip1_valid']}")
    Pl = my_decomp(Rv, sub_codes, sec_codes, pw, beta_lag=1)
    Sl = c1_signals(Pl, dw, tick)
    del Pl
    ind["RES_w_betas_lagged_1wk"] = ev("C1_RES_w_betalag1", Rps, Fps, W=core.cs_rank_weights(Sl["RES"]))
    log(line("RES_w betas lagged 1 week", ind["RES_w_betas_lagged_1wk"]))
    del Sl
    O["independent_and_lookahead"] = ind
    # ---------------------------------------------------------------- shared-panel $2 mask vs clean returns
    log("C1: clean returns (no split-adjusted $2 mask)")
    Rc = C["R_clean"].reindex(index=dates, columns=tick).values.astype(np.float32)
    msk = np.isfinite(Rc) & ~np.isfinite(Rv)
    yrs = dates.year.values
    O["mask_stats"] = {"stockdays_valid_in_clean_but_masked_in_shared_2000_2026": int(msk[yrs >= 2000].sum()),
                       "of_which_2008_2009": int(msk[(yrs >= 2008) & (yrs <= 2009)].sum()),
                       "share_of_valid_stockdays_2008_2009": fl(msk[(yrs >= 2008) & (yrs <= 2009)].sum()
                                                                / max(np.isfinite(Rc[(yrs >= 2008) & (yrs <= 2009)]).sum(), 1), 5),
                       "stocks_affected": int(msk[yrs >= 2000].any(0).sum())}
    del msk
    Rps_c = holding(Rc, pw, dw, tick)
    cl = {}
    cl["RES_w_sharedsignal_cleanholding"] = ev("C1m_RES_w", Rps_c, Fps, W=W_res)
    cl["STR_w_sharedsignal_cleanholding"] = ev("C1m_STR_w", Rps_c, Fps, W=W_str)
    parts_c, _, _, _ = E8.stock_decomposition(Rc, sub_codes, sec_codes, {"w": (pw, [("1w", 1, 0)])})
    Sc = c1_signals(parts_c[("w", "1w")], dw, tick)
    del parts_c
    Wc_str, Wc_res = core.cs_rank_weights(Sc["STR"]), core.cs_rank_weights(Sc["RES"])
    cl["STR_w"] = ev("C1c_STR_w", Rps_c, Fps, W=Wc_str)
    cl["RES_w"] = ev("C1c_RES_w", Rps_c, Fps, W=Wc_res)
    cl["RES_w_smooth50"] = ev("C1c_RES_w_sm50", Rps_c, Fps, W=E8.smooth_weights(Wc_res, 0.5))
    cl["STR_w_smooth50"] = ev("C1c_STR_w_sm50", Rps_c, Fps, W=E8.smooth_weights(Wc_str, 0.5))
    cl["incr_RES_over_STR"] = inc_tab("C1c_RES_w", "C1c_STR_w", Fps)
    for k in ("RES_w_sharedsignal_cleanholding", "STR_w", "RES_w", "RES_w_smooth50"):
        log(line("clean " + k, cl[k]))
    O["clean_returns"] = cl
    # ---------------------------------------------------------------- survivorship: S&P500 point in time
    log("C1: survivorship subsets")
    added = pd.read_csv(SP_FILE, parse_dates=["date_added"]).drop_duplicates("yticker").set_index("yticker")["date_added"]
    add = added.reindex(tick).values.astype("datetime64[ns]")
    is500 = ~np.isnat(add)
    pit = (add[None, :] <= dw.values[:, None]) & is500[None, :]
    UN = {"sp500_alldates": np.broadcast_to(is500[None, :], (K, N)), "sp500_pit": pit,
          "sp500_future_added": is500[None, :] & ~pit, "sp400_600": np.broadcast_to(~is500[None, :], (K, N))}
    valid_any = np.isfinite(S8["RES"].values)
    cov = {}
    for y in (2000, 2004, 2008, 2012, 2016, 2020, 2024):
        k = int(dw.searchsorted(pd.Timestamp(f"{y}-01-15")))
        cov[str(y)] = {"sp500_pit_with_signal": int((pit[k] & valid_any[k]).sum()),
                       "coverage_of_true_sp500": fl((pit[k] & valid_any[k]).sum() / 500.0, 3),
                       "current_sp500_not_yet_members_with_signal": int((UN["sp500_future_added"][k] & valid_any[k]).sum()),
                       "panel_stocks_with_signal": int(valid_any[k].sum()),
                       "upper_bound_coverage_of_true_sp1500": fl(valid_any[k].sum() / 1500.0, 3)}
    O["coverage"] = cov
    log("coverage: " + "; ".join(f"{y}: PIT500={v['sp500_pit_with_signal']} ({v['coverage_of_true_sp500']}) "
                                 f"panel={v['panel_stocks_with_signal']}" for y, v in cov.items()))
    SVt = {}
    for uname, U in UN.items():
        d = {"avg_names_valid": fl(np.mean(np.sum(valid_any & U, 1)[dw >= pd.Timestamp("2008-01-01")]), 1)}
        Wu_str = core.cs_rank_weights(S8["STR"].where(U))
        Wu_res = core.cs_rank_weights(S8["RES"].where(U))
        d["STR_w"] = ev(f"C1u_{uname}_STR", Rps, Fps, W=Wu_str)
        d["RES_w"] = ev(f"C1u_{uname}_RES", Rps, Fps, W=Wu_res)
        d["RES_w_smooth50"] = ev(f"C1u_{uname}_RESsm", Rps, Fps, W=E8.smooth_weights(Wu_res, 0.5))
        d["incr_RES_over_STR"] = inc_tab(f"C1u_{uname}_RES", f"C1u_{uname}_STR", Fps)
        SVt[uname] = d
        log(line(f"{uname} RES_w", d["RES_w"]) + f" | STR SR={d['STR_w']['skip1'][VAL]['sharpe']} "
            f"| sm50 SR={d['RES_w_smooth50']['skip1'][VAL]['sharpe']} n={d['avg_names_valid']}")
        if uname == "sp500_pit":
            C["W_pit_res"], C["W_pit_ressm"] = Wu_res, E8.smooth_weights(Wu_res, 0.5)
    # clean returns + PIT
    Wcp = core.cs_rank_weights(Sc["RES"].where(pit))
    SVt["sp500_pit_clean_returns"] = {"RES_w": ev("C1cu_pit_RES", Rps_c, Fps, W=Wcp),
                                      "STR_w": ev("C1cu_pit_STR", Rps_c, Fps, W=core.cs_rank_weights(Sc["STR"].where(pit))),
                                      "RES_w_smooth50": ev("C1cu_pit_RESsm", Rps_c, Fps, W=E8.smooth_weights(Wcp, 0.5))}
    SVt["sp500_pit_clean_returns"]["incr_RES_over_STR"] = inc_tab("C1cu_pit_RES", "C1cu_pit_STR", Fps)
    log(line("PIT + clean RES_w", SVt["sp500_pit_clean_returns"]["RES_w"]))
    # weight share of future-added names in the full-panel strategy (look-ahead-selected names)
    Wv = W_res.values
    fa = UN["sp500_future_added"]
    sel = (dw >= pd.Timestamp("2008-01-01"))
    gl = np.nansum(np.where(Wv > 0, Wv, 0), 1)
    O_share = {"long_leg_weight_in_future_added_valid": fl(np.nanmean((np.nansum(np.where((Wv > 0) & fa, Wv, 0), 1) / gl)[sel]), 3),
               "long_leg_weight_in_sp400_600_valid": fl(np.nanmean((np.nansum(np.where((Wv > 0) & ~is500[None, :], Wv, 0), 1) / gl)[sel]), 3)}
    SVt["weight_shares"] = O_share
    O["survivorship"] = SVt
    # ---------------------------------------------------------------- distressed names (survivorship-prone segment)
    acl = pd.read_parquet(core.CLEAN / "yahoo_adjclose.parquet")
    acl.columns = acl.columns.astype(str)
    acl = acl.reindex(index=dates, columns=tick)
    ddn = (acl / acl.rolling(252, min_periods=120).max()).values[pw]
    del acl
    DIS = {}
    Rf1 = Rps[1].shift(-1).values                     # holding return earned by formation row k (skip 1)
    sel = (dw >= pd.Timestamp("2008-01-01"))
    Wv = W_res.values
    contrib = np.nan_to_num(Wv) * np.nan_to_num(Rf1)
    tot_pnl = contrib[sel].sum()
    for thr in (0.6, 0.4):
        dist = np.isfinite(ddn) & (ddn < thr)
        lab_ = f"drawdown_gt_{int(round((1 - thr) * 100))}pct"
        cs = contrib[sel][dist[sel]].sum()
        crisis_rows = sel & np.isin(dw.year, [2008, 2009, 2020])
        DIS[lab_] = {"share_of_stock_weeks_with_signal": fl(np.mean(dist[sel][np.isfinite(Wv[sel])]), 4),
                     "share_of_gross_weight": fl(np.nansum(np.abs(np.where(dist, Wv, 0))[sel]) / np.nansum(np.abs(Wv[sel])), 4),
                     "share_of_valid_pnl": fl(cs / tot_pnl, 3),
                     "share_of_2008_09_20_pnl": fl(contrib[crisis_rows][dist[crisis_rows]].sum()
                                                   / contrib[crisis_rows].sum(), 3)}
        Wx = core.cs_rank_weights(S8["RES"].where(~dist))
        r = ev(f"C1x_RES_ex{lab_}", Rps, Fps, W=Wx)
        DIS[lab_]["RES_w_ex_distressed"] = {sk: {pn: r[sk][pn] for pn in (VAL, REC)} for sk in r}
        log(f"distressed ({lab_}): weight share={DIS[lab_]['share_of_gross_weight']} pnl share valid="
            f"{DIS[lab_]['share_of_valid_pnl']} (2008/09/20: {DIS[lab_]['share_of_2008_09_20_pnl']}) | " +
            line("RES_w ex distressed", r))
    O["distressed_names"] = DIS
    # ---------------------------------------------------------------- legs
    LG = {}
    for nm, W in (("RES_w_full", W_res), ("RES_w_pit", C["W_pit_res"]), ("STR_w_full", W_str)):
        lp = E8.leg_perf(W, Rps[1], Fps[1], "w", PER)
        LG[nm] = {leg: {pn: {"sharpe": fl(d["sharpe"], 3), "alpha_ann": fl(d["ff"]["alpha_ann"]),
                             "alpha_t": fl(d["ff"]["alpha_t"], 2)} for pn, d in v.items() if pn in (VAL, REC)}
                  for leg, v in lp.items()}
    O["legs_skip1"] = LG
    log("legs skip1 valid: " + "; ".join(f"{k}: long-univ SR={v['long_minus_univ'][VAL]['sharpe']} "
                                         f"univ-short SR={v['univ_minus_short'][VAL]['sharpe']}" for k, v in LG.items()))
    # ---------------------------------------------------------------- crisis dependence
    CRt = {}
    for nm, base in (("C1_RES_w", "C1_STR_w"), ("C1_STR_w", None), ("C1_RES_w_sm50", "C1_STR_w_sm50"),
                     ("C1c_RES_w", "C1c_STR_w"), ("C1u_sp500_pit_RES", "C1u_sp500_pit_STR"),
                     ("C1u_sp500_pit_RESsm", None), ("C1_INDADJ_w", "C1_STR_w")):
        CRt[nm] = crisis_tab(E8.RET[nm][1], Fps[1], 52, base=None if base is None else E8.RET[base][1])
        x = CRt[nm]
        log(f"crisis {nm:22s} skip1 valid all SR={x['all']['sharpe']} ta={x['all']['alpha_t']} | ex08/09/20 SR="
            f"{x['ex2008_09_20']['sharpe']} ta={x['ex2008_09_20']['alpha_t']} incr_t={x['ex2008_09_20'].get('incr_alpha_t')}"
            f" | ex08-11/20 SR={x['ex2008_11_20']['sharpe']} | pnl share 08/09/20={x['share_valid_pnl_2008_09_20']}"
            f" | since2021 SR={x['since_2021']['sharpe']}")
    O["crisis_skip1"] = CRt
    # ---------------------------------------------------------------- costs
    log("C1: costs")
    HS = {"ar_spread": hs_matrix(C["hs_used"], dw, tick, tags, "ar"),
          "tier_2_5_10": hs_matrix(C["hs_used"], dw, tick, tags, "tier_2_5_10"),
          "tier_3_8_15": hs_matrix(C["hs_used"], dw, tick, tags, "tier_3_8_15"),
          "tier_vix": hs_matrix(C["hs_used"], dw, tick, tags, "tier_vix")}
    TC = {}
    for nm, W in (("C1_RES_w", W_res), ("C1_RES_w_sm50", E8.smooth_weights(W_res, 0.5)), ("C1_STR_w", W_str),
                  ("C1u_sp500_pit_RES", C["W_pit_res"]), ("C1u_sp500_pit_RESsm", C["W_pit_ressm"])):
        D = dW_np(W.reindex(dw).values, Rps[1].values)
        TC[nm] = cost_analysis(E8.RET[nm][1], D, dw, HS)
        x = TC[nm]
        log(f"cost {nm:20s} valid: gross SR={x['flat2'][VAL]['sr_gross']} | net SR flat5={x['flat5'][VAL]['sr_net']} "
            f"flat10={x['flat10'][VAL]['sr_net']} tier(2/5/10)={x['tier_2_5_10'][VAL]['sr_net']} "
            f"tierVIX={x['tier_vix'][VAL]['sr_net']} AR={x['ar_spread'][VAL]['sr_net']} (eff hs "
            f"{x['ar_spread'][VAL]['eff_halfspread_bps']}bp) | recent tier net SR={x['tier_2_5_10'][REC]['sr_net']}")
    O["costs_skip1"] = TC
    # ---------------------------------------------------------------- placebo: permuted GICS labels
    log("C1: placebo (permuted GICS label pairs, 3 seeds)")
    PLc = {}
    for seed in (11, 12, 13):
        perm = np.random.default_rng(seed).permutation(N)
        Pp = my_decomp(Rv, sub_codes[perm], sec_codes[perm], pw)
        Sp = c1_signals(Pp, dw, tick)
        del Pp
        nm = f"PL_RES_shuf{seed}"
        r = ev(nm, Rps, Fps, W=core.cs_rank_weights(Sp["RES"]), count=False)
        PLc[str(seed)] = {"RES_w": {sk: {pn: r[sk][pn] for pn in (VAL, REC)} for sk in r},
                          "incr_over_STR": inc_tab(nm, "C1_STR_w", Fps)}
        log(line(f"placebo shuffled labels {seed}", r) +
            f" | incr t={PLc[str(seed)]['incr_over_STR']['skip1'][VAL]['alpha_t']}")
        del Sp
    O["placebo_shuffled_labels"] = PLc
    C["c1_weights"] = {"RES": W_res, "STR": W_str, "INDADJ": core.cs_rank_weights(Sm["INDADJ"])}
    C["c1_dw"] = dw
    C["c1_Fps"] = Fps
    C["c1_names"] = ["C1_RES_w", "C1_STR_w", "C1_INDADJ_w", "C1_RES_w_sm50"]
    del Rv, Rc, Rps, Rps_c
    return O


# ============================================================================== C2 (E6 leader->follower gap)
def c2_setup(Rv6, dates6, cols6, dv60):
    T, N = Rv6.shape
    mkt = np.nanmean(Rv6, axis=1).astype(np.float64)
    beta = L6.shift_down(L6.rolling_beta(Rv6, mkt, 252, 126))
    base = np.isfinite(Rv6) & np.isfinite(dv60) & np.isfinite(beta)
    del beta
    s_pos = pd.Series(np.arange(T), index=dates6)
    last = s_pos.resample("W-FRI").last().dropna().astype(int)
    pos, lab = last.values, last.index
    H0 = pd.DataFrame(L6.window_agg(Rv6, pos, "compound"), index=lab, columns=cols6)
    p1 = np.minimum(pos + 1, T - 1)
    H1 = pd.DataFrame(L6.window_agg(Rv6, p1, "compound"), index=lab, columns=cols6)
    Fd = core.factors("d").reindex(dates6)[FCOLS]
    F0 = pd.DataFrame(L6.window_agg(Fd.values, pos, "compound", require_full=True), index=lab, columns=FCOLS)
    F1 = pd.DataFrame(L6.window_agg(Fd.values, p1, "compound", require_full=True), index=lab, columns=FCOLS)
    return {"pos": pos, "lab": lab, "H0": H0, "H1": H1, "F0": F0, "F1": F1, "BASEOK": base,
            "UNI": base & (dv60 >= 1e6), "Xraw": H0.values.astype(np.float32)}


C2RET, C2W = {}, {}
C2PER = {"full_2000_2026": ("2000-01-01", "2026-12-31"), "design_2000_2007": ("2000-01-01", "2007-12-31"),
         VAL: ("2008-01-01", "2026-12-31"), REC: ("2015-01-01", "2026-12-31")}


def c2_signals(st, U, dv60, sub6, sec6, Gs, Gc):
    pos = st["pos"]
    um = U[pos]
    X = np.where(um, st["Xraw"], np.nan).astype(np.float32)
    DVf = np.where(um, dv60[pos], np.nan).astype(np.float32)
    Lr = L6.leader_follower(X, DVf, sub6, Gs, sec6, Gc)
    return {"lf_gap": Lr - X, "own_rev": -X, "f_own_rev": np.where(np.isfinite(Lr), -X, np.nan)}


def c2_eval(name, S, st, sec6, neutral=True, count=True):
    if count:
        VARIANTS.append(name)
    Sdf = pd.DataFrame(S, index=st["lab"], columns=st["H0"].columns)
    W = L6.sector_rank_weights(Sdf, sec6) if neutral else core.cs_rank_weights(Sdf)
    to = core.turnover(W, st["H0"])
    to = to[W.notna().any(axis=1)]
    res = {}
    for spec, (Rp, F) in {"w": (st["H0"], st["F0"]), "w1": (st["H1"], st["F1"])}.items():
        pr = core.portfolio_returns(W, Rp, 0)
        C2RET[(name, spec)] = pr
        res[spec] = {p: cpt6(L6.summarize(pr.loc[a:b], 52, F, to.loc[a:b])) for p, (a, b) in C2PER.items()}
    C2W[name] = W
    return res


def line6(tag, r):
    s = []
    for sp in ("w", "w1"):
        v, c = r[sp][VAL] or {}, r[sp][REC] or {}
        s.append(f"{sp}: val SR={v.get('sharpe')} ta={v.get('alpha_t')} BE={v.get('breakeven_bps')} rec SR={c.get('sharpe')}")
    return f"{tag:28s} " + " | ".join(s)


def c2_block(C):
    log("C2: E6 path (full stk panel from 1995, $1M ADV floor, sub-industry leaders/followers)")
    R6 = core.load("stk_ret_d").astype(np.float32)
    R6.columns = R6.columns.astype(str)
    dates6, cols6 = R6.index, R6.columns
    DV = core.load("stk_dollarvol_d")
    DV.columns = DV.columns.astype(str)
    DV = DV.reindex(index=dates6, columns=cols6).astype(np.float32)
    dv60 = np.ascontiguousarray(DV.rolling(60, min_periods=20).mean().shift(1).astype(np.float32).values)
    del DV
    Rv6 = np.ascontiguousarray(R6.values)
    del R6
    UNIV = pd.read_csv(core.CLEAN / "stk_universe.csv", index_col=0)
    UNIV.index = UNIV.index.astype(str)
    UNIV = UNIV.reindex(cols6)
    UNIV["subindustry"] = UNIV["subindustry"].fillna("NA_sub")
    UNIV["sector"] = UNIV["sector"].fillna("NA_sec")
    sub6, sub_names = pd.factorize(UNIV["subindustry"])
    sec6, sec_names = pd.factorize(UNIV["sector"])
    Gs, Gc = len(sub_names), len(sec_names)
    tags = UNIV["index"].fillna("SP600").values
    st = c2_setup(Rv6, dates6, cols6, dv60)
    O = {}
    sg = c2_signals(st, st["UNI"], dv60, sub6, sec6, Gs, Gc)
    rep = {"lf_gap_secneu": c2_eval("C2_lf_gap_secneu", sg["lf_gap"], st, sec6, True),
           "lf_gap": c2_eval("C2_lf_gap", sg["lf_gap"], st, sec6, False),
           "own_rev_secneu": c2_eval("C2_own_rev_secneu", sg["own_rev"], st, sec6, True),
           "f_own_rev": c2_eval("C2_f_own_rev", sg["f_own_rev"], st, sec6, False),
           "f_own_rev_secneu": c2_eval("C2_f_own_rev_secneu", sg["f_own_rev"], st, sec6, True)}
    for k, v in rep.items():
        log(line6("replicate " + k, v))
    O["replication"] = rep
    # incremental: gap over followers' own reversal (same universe), both lags
    inc = {}
    for spec, F in (("w", st["F0"]), ("w1", st["F1"])):
        y = C2RET[("C2_lf_gap_secneu", spec)]
        for bname in ("C2_f_own_rev_secneu", "C2_own_rev_secneu"):
            x = C2RET[(bname, spec)]
            inc[f"{spec}|{bname}"] = {pn: {k2: fl(v2, 3) for k2, v2 in L6.incremental(y, [x], F, 52, a, b).items()
                                           if k2 in ("alpha_ann", "alpha_t")} for pn, (a, b) in C2PER.items() if pn in (VAL, REC)}
    O["incremental"] = inc
    log("C2 incr over followers' own reversal (secneu): " + "; ".join(
        f"{k}: valid a={v[VAL]['alpha_ann']} t={v[VAL]['alpha_t']}" for k, v in inc.items()))
    # ---------------------------------------------------------------- survivorship + clean returns
    added = pd.read_csv(SP_FILE, parse_dates=["date_added"]).drop_duplicates("yticker").set_index("yticker")["date_added"]
    add = added.reindex(cols6).values.astype("datetime64[ns]")
    is500 = ~np.isnat(add)
    pit_d = (add[None, :] <= dates6.values[:, None]) & is500[None, :]
    SV = {}
    for uname, U in (("sp500_alldates", st["UNI"] & is500[None, :]), ("sp500_pit", st["UNI"] & pit_d),
                     ("sp400_600", st["UNI"] & ~is500[None, :])):
        s2 = c2_signals(st, U, dv60, sub6, sec6, Gs, Gc)
        SV[uname] = {"lf_gap_secneu": c2_eval(f"C2u_{uname}_lf_gap_secneu", s2["lf_gap"], st, sec6, True),
                     "avg_followers_valid": fl(np.mean(np.isfinite(s2["lf_gap"]).sum(1)[st["lab"] >= "2008-01-01"]), 1)}
        log(line6(f"{uname} lf_gap_secneu", SV[uname]["lf_gap_secneu"]) + f" n_foll={SV[uname]['avg_followers_valid']}")
    del pit_d
    O["survivorship"] = SV
    log("C2: clean returns")
    Rc6 = C["R_clean"].reindex(index=dates6, columns=cols6).values.astype(np.float32)
    stc = c2_setup(Rc6, dates6, cols6, dv60)
    del Rc6
    sgc = c2_signals(stc, stc["UNI"], dv60, sub6, sec6, Gs, Gc)
    O["clean_returns"] = {"lf_gap_secneu": c2_eval("C2c_lf_gap_secneu", sgc["lf_gap"], stc, sec6, True)}
    log(line6("clean lf_gap_secneu", O["clean_returns"]["lf_gap_secneu"]))
    del sgc, stc
    # ---------------------------------------------------------------- crisis + costs
    CR = {}
    for spec, F in (("w", st["F0"]), ("w1", st["F1"])):
        for nm, base in (("C2_lf_gap_secneu", "C2_f_own_rev_secneu"), ("C2u_sp500_pit_lf_gap_secneu", None),
                         ("C2c_lf_gap_secneu", None)):
            CR[f"{nm}|{spec}"] = crisis_tab(C2RET[(nm, spec)], F, 52,
                                            base=None if base is None else C2RET[(base, spec)])
            x = CR[f"{nm}|{spec}"]
            log(f"crisis {nm}|{spec}: all SR={x['all']['sharpe']} ta={x['all']['alpha_t']} | ex08/09/20 SR="
                f"{x['ex2008_09_20']['sharpe']} ta={x['ex2008_09_20']['alpha_t']} | ex08-11/20 SR={x['ex2008_11_20']['sharpe']}"
                f" | pnl share 08/09/20={x['share_valid_pnl_2008_09_20']}")
    O["crisis"] = CR
    lab = st["lab"]
    HS = {"ar_spread": hs_matrix(C["hs_used"], lab, cols6, tags, "ar"),
          "tier_2_5_10": hs_matrix(C["hs_used"], lab, cols6, tags, "tier_2_5_10"),
          "tier_3_8_15": hs_matrix(C["hs_used"], lab, cols6, tags, "tier_3_8_15"),
          "tier_vix": hs_matrix(C["hs_used"], lab, cols6, tags, "tier_vix")}
    TC = {}
    for nm in ("C2_lf_gap_secneu", "C2u_sp500_pit_lf_gap_secneu"):
        for spec, Rp in (("w", st["H0"]), ("w1", st["H1"])):
            D = dW_np(C2W[nm].reindex(lab).values, Rp.values)
            TC[f"{nm}|{spec}"] = cost_analysis(C2RET[(nm, spec)], D, lab, HS)
            x = TC[f"{nm}|{spec}"]
            log(f"cost {nm}|{spec}: gross SR={x['flat2'][VAL]['sr_gross']} net flat5={x['flat5'][VAL]['sr_net']} "
                f"tier={x['tier_2_5_10'][VAL]['sr_net']} AR={x['ar_spread'][VAL]['sr_net']} "
                f"(eff hs {x['ar_spread'][VAL]['eff_halfspread_bps']}bp; tier eff {x['tier_2_5_10'][VAL]['eff_halfspread_bps']}bp)")
    O["costs"] = TC
    # traded-name liquidity profile: index tier share of turnover
    D = dW_np(C2W["C2_lf_gap_secneu"].reindex(lab).values, st["H1"].values)
    selv = (lab >= "2008-01-01")
    tot = D[selv].sum()
    O["turnover_share_by_index_tag_valid"] = {t: fl(D[selv][:, tags == t].sum() / tot, 3) for t in ("SP500", "SP400", "SP600")}
    # ---------------------------------------------------------------- overlap with C1
    if "c1_names" not in C:
        C["c2_series"] = {k: v for k, v in C2RET.items() if k[0] in ("C2_lf_gap_secneu",)}
        return O
    OV = {}
    c1 = {nm: E8.RET[nm] for nm in C["c1_names"]}
    for sk, spec in ((0, "w"), (1, "w1")):
        y = C2RET[("C2_lf_gap_secneu", spec)].copy()
        y.index = wlab(y.index)
        cols_ = {"C2_lf_gap_secneu": y}
        for nm in C["c1_names"]:
            s = c1[nm][sk].copy()
            s.index = wlab(s.index)
            cols_[nm] = s
        s = C2RET[("C2_f_own_rev_secneu", spec)].copy()
        s.index = wlab(s.index)
        cols_["C2_f_own_rev_secneu"] = s
        J = pd.concat(cols_, axis=1, join="inner").loc["2008-01-01":"2026-12-31"].dropna()
        OV[f"corr_valid_skip{sk}"] = J.corr().round(3).to_dict()
        F = (st["F0"] if sk == 0 else st["F1"]).copy()
        F.index = wlab(F.index)
        a2 = alpha_reg(J["C2_lf_gap_secneu"], pd.concat([J[["C1_RES_w"]], F[FCOLS]], axis=1), 52)
        b2 = alpha_reg(J["C1_RES_w"], pd.concat([J[["C2_lf_gap_secneu"]], F[FCOLS]], axis=1), 52)
        c2_ = alpha_reg(J["C2_lf_gap_secneu"], pd.concat([J[["C1_RES_w", "C1_STR_w", "C1_INDADJ_w"]], F[FCOLS]], axis=1), 52)
        OV[f"incr_skip{sk}_valid"] = {"C2_over_C1RES": {k: fl(v, 3) for k, v in a2.items()},
                                     "C1RES_over_C2": {k: fl(v, 3) for k, v in b2.items()},
                                     "C2_over_C1RES_STR_INDADJ": {k: fl(v, 3) for k, v in c2_.items()}}
        log(f"overlap skip{sk}: corr(C2,C1_RES)={OV[f'corr_valid_skip{sk}']['C2_lf_gap_secneu']['C1_RES_w']} "
            f"corr(C2,C1_INDADJ)={OV[f'corr_valid_skip{sk}']['C2_lf_gap_secneu']['C1_INDADJ_w']} | C2 over C1 a="
            f"{OV[f'incr_skip{sk}_valid']['C2_over_C1RES']['alpha_ann']} t={OV[f'incr_skip{sk}_valid']['C2_over_C1RES']['alpha_t']}"
            f" | C1 over C2 a={OV[f'incr_skip{sk}_valid']['C1RES_over_C2']['alpha_ann']} "
            f"t={OV[f'incr_skip{sk}_valid']['C1RES_over_C2']['alpha_t']}")
    # weight overlap
    W1 = C["c1_weights"]["RES"].copy()
    W1.index = wlab(W1.index)
    W2 = C2W["C2_lf_gap_secneu"].copy()
    W2.index = wlab(W2.index)
    common = W1.index.intersection(W2.index)
    common = common[(common >= "2008-01-01")]
    cc, agree = [], []
    for d in common[::4]:
        a_, b_ = W1.loc[d].values, W2.loc[d].reindex(W1.columns).values
        m = np.isfinite(a_) & np.isfinite(b_) & (b_ != 0)
        if m.sum() > 50:
            cc.append(np.corrcoef(a_[m], b_[m])[0, 1])
            agree.append(np.abs(b_[m])[np.sign(a_[m]) == np.sign(b_[m])].sum() / np.abs(b_[m]).sum())
    OV["weights_valid"] = {"mean_cs_corr_C1RES_vs_C2_on_C2_names": fl(np.mean(cc), 3),
                           "share_C2_gross_with_same_sign_in_C1RES": fl(np.mean(agree), 3), "n_weeks_sampled": len(cc)}
    log(f"weight overlap: {OV['weights_valid']}")
    O["overlap_with_C1"] = OV
    C["c2_series"] = {k: v for k, v in C2RET.items() if k[0] in ("C2_lf_gap_secneu",)}
    C["c2_cost"] = TC
    del Rv6, dv60, st
    return O


# ============================================================================== C3 (E7 monthly volume vertex)
def c3_block(C):
    log("C3: E7 monthly V_rAV recipe (clean returns, 10th-pct $vol floor)")
    START = "1998-01-01"
    ret_sh = core.load("stk_ret_d")
    COLS = ret_sh.columns.astype(str)
    r_d = C["R_clean"].reindex(index=ret_sh.index, columns=COLS).loc[START:]
    DATES = r_d.index
    T, N = r_d.shape
    R = r_d.values.astype(np.float64)
    del r_d, ret_sh
    DVd = core.load("stk_dollarvol_d")
    DVd.columns = DVd.columns.astype(str)
    DV = DVd.reindex(index=DATES, columns=COLS).values.astype(np.float64)
    del DVd
    HLd = core.load("stk_hlrange_d")
    HLd.columns = HLd.columns.astype(str)
    HL = HLd.reindex(index=DATES, columns=COLS).values.astype(np.float64)
    del HLd
    HL[HL <= 0] = np.nan
    UNIc = pd.read_csv(core.CLEAN / "stk_universe.csv", index_col=0)
    UNIc.index = UNIc.index.astype(str)
    UNIc = UNIc.reindex(COLS)
    tags = UNIc["index"].fillna("SP600").values
    FD = core.factors("d").reindex(DATES)[FCOLS].values.astype(np.float64)
    FMONTH = core.factors("m")[FCOLS]

    def wstat(X, a, b, fn, min_cnt):
        out = np.full((len(a), X.shape[1]), np.nan)
        for k in range(len(a)):
            i, j = int(a[k]), int(b[k])
            if j < 0 or j <= i or j >= X.shape[0]:
                continue
            blk = X[max(i + 1, 0):j + 1]
            cnt = np.isfinite(blk).sum(0)
            v = fn(blk)
            v[cnt < min_cnt] = np.nan
            out[k] = v
        return out

    def comp(blk):
        return np.prod(1.0 + np.nan_to_num(blk), axis=0) - 1.0

    def fwin(a, b):
        out = np.full((len(a), FD.shape[1]), np.nan)
        for k in range(len(a)):
            i, j = int(a[k]), int(b[k])
            if j < 0 or j <= i:
                continue
            blk = FD[i + 1:j + 1]
            if np.isfinite(blk).all():
                out[k] = np.prod(1.0 + blk, axis=0) - 1.0
        return out

    per = DATES.to_period("M").asi8
    pos = np.flatnonzero(per[1:] != per[:-1])
    prev = np.r_[-1, pos[:-1]]
    fd = DATES[pos]
    cal = {}
    for s in (0, 1):
        a = np.r_[pos[:-1] + s, -9]
        b = np.r_[pos[1:] + s, -9]
        cal[f"R{s}"] = wstat(R, a, b, comp, 1)
        cal[f"F{s}"] = fwin(a, b)
        cal[f"rd{s}"] = pd.DatetimeIndex([DATES[j] if j >= 0 else pd.NaT for j in b])
    Rform = wstat(R, prev, pos, comp, 1)
    rr = wstat(R, prev, pos, comp, 3)
    with np.errstate(all="ignore"):
        dvm = wstat(DV, prev, pos, lambda q: np.nanmean(q, 0), 3)
        base = pd.DataFrame(dvm).shift(1).rolling(12, min_periods=8).mean().values
        AV = np.log(dvm / base)
        lhl = np.log(wstat(HL, prev, pos, lambda q: np.nanmean(q, 0), 3))
        a21 = pos - 21
        RVv = wstat(R, a21, pos, lambda q: np.nanstd(q, 0, ddof=1), 15)
        MX = wstat(R, a21, pos, lambda q: np.nanmax(q, 0), 15)
        H21 = wstat(HL, a21, pos, lambda q: np.nanmean(q, 0), 15)
    ok = np.isfinite(base)
    for X_ in (rr, AV, lhl, RVv, MX, H21):
        ok &= np.isfinite(X_)
    q10 = np.nanquantile(np.where(ok, base, np.nan), 0.10, axis=1, keepdims=True)
    U = ok & (base >= q10)

    def zs(X, mask, w=0.01):
        X = np.where(mask & np.isfinite(X), X, np.nan)
        lo = np.nanquantile(X, w, axis=1, keepdims=True)
        hi = np.nanquantile(X, 1 - w, axis=1, keepdims=True)
        X = np.clip(X, lo, hi)
        mu = np.nanmean(X, axis=1, keepdims=True)
        sd = np.nanstd(X, axis=1, keepdims=True)
        return (X - mu) / np.where(sd > 0, sd, np.nan)

    def normal_order(y, basis, mask, min_n=50, w=0.01):
        out = np.full(y.shape, np.nan)
        for k in range(y.shape[0]):
            m = mask[k] & np.isfinite(y[k])
            for B in basis:
                m &= np.isfinite(B[k])
            if m.sum() < min_n:
                continue
            A = np.column_stack([np.ones(m.sum())] + [B[k, m] for B in basis])
            e = y[k, m] - A @ np.linalg.lstsq(A, y[k, m], rcond=None)[0]
            lo, hi = np.quantile(e, [w, 1 - w])
            e = np.clip(e, lo, hi)
            e = e - A @ np.linalg.lstsq(A, e, rcond=None)[0]
            sd = e.std()
            if sd > 0:
                out[k, m] = e / sd
        return out

    def signal(Um):
        zr, zAV = zs(rr, Um), zs(AV, Um)
        return zr, zAV, normal_order(zr * zAV, [zr, zAV], Um)

    def ffm_frame(idx, s):
        labm = (idx - pd.Timedelta(days=7 if s == 1 else 0)).to_period("M").end_time.normalize()
        F2 = FMONTH.reindex(labm)
        F2.index = idx
        return F2

    C3S = {}

    def evaluate(name, S, Um, count=True):
        if count:
            VARIANTS.append(name)
        Sx = np.where(Um & np.isfinite(S), S, np.nan)
        W = core.cs_rank_weights(pd.DataFrame(Sx), min_assets=20).values
        TO = core.turnover(pd.DataFrame(W, index=fd), pd.DataFrame(Rform, index=fd))
        res = {}
        for s in (0, 1):
            Rh, rd = cal[f"R{s}"], cal[f"rd{s}"]
            valid = np.isfinite(W).any(1) & np.isfinite(Rh).any(1) & np.asarray(rd.notna())
            pr = pd.Series((np.nan_to_num(W) * np.nan_to_num(Rh)).sum(1)[valid], index=rd[valid])
            F = pd.DataFrame(cal[f"F{s}"][valid], index=pr.index, columns=FCOLS)
            F2 = ffm_frame(pr.index, s)
            to_s = pd.Series(TO.values[valid], index=pr.index)
            C3S[(name, s)] = {"pr": pr, "F": F, "F2": F2, "to": to_s, "W": W, "valid": valid}
            d = {}
            for pn, (a_, b_) in PER.items():
                x = pr.loc[a_:b_]
                if len(x) < 30:
                    continue
                al = alpha_reg(x, F.loc[a_:b_], 12)
                al2 = alpha_reg(x, F2.loc[a_:b_], 12)
                tt = to_s.loc[a_:b_].mean()
                d[pn] = {"sharpe": fl(sr(x, 12), 3), "t": fl(core.nw_tstat(x), 2), "mean_ann": fl(x.mean() * 12),
                         "alpha_ann": fl(al["alpha_ann"]), "alpha_t": fl(al["alpha_t"], 2),
                         "alpha_ann_ffm": fl(al2["alpha_ann"]), "alpha_t_ffm": fl(al2["alpha_t"], 2),
                         "turnover": fl(tt, 3), "breakeven_bps": fl(x.mean() / tt * 1e4, 2) if tt > 0 else None}
            res[f"skip{s}"] = d
        return res

    O = {}
    zr, zAV, V = signal(U)
    O["replication"] = {"V_rAV": evaluate("C3_V_rAV", V, U), "REV": evaluate("C3_REV", -zr, U)}
    v = O["replication"]["V_rAV"]["skip1"][VAL]
    log(f"C3 replicate V_rAV skip1 valid: SR={v['sharpe']} ta={v['alpha_t']} ta_ffm={v['alpha_t_ffm']} BE={v['breakeven_bps']}"
        f" | design SR={O['replication']['V_rAV']['skip1']['design_2000_2007']['sharpe']}")
    # |r|-matched AV permutation placebo (E7 'perm_within_absr_decile'), 5 reps
    rng = np.random.default_rng(777)
    pl = []
    for rep in range(5):
        AVp = np.full(zAV.shape, np.nan)
        bins = np.abs(zr)
        for k in range(zAV.shape[0]):
            okk = U[k] & np.isfinite(zAV[k]) & np.isfinite(bins[k])
            ii = np.flatnonzero(okk)
            if len(ii) < 2:
                continue
            q = np.floor(pd.Series(bins[k, ii]).rank(method="first").values / (len(ii) + 1) * 10).astype(int)
            for g in np.unique(q):
                jj = ii[q == g]
                AVp[k, jj] = zAV[k, rng.permutation(jj)]
        Vp = normal_order(zr * AVp, [zr, AVp], U)
        r = evaluate(f"PL_C3_absr_perm{rep}", Vp, U, count=False)
        pl.append({"sr_valid_skip1": r["skip1"][VAL]["sharpe"], "ta_ffm_valid_skip1": r["skip1"][VAL]["alpha_t_ffm"]})
    O["placebo_absr_matched_AV_permutation"] = {"reps": pl, "mean_sr_valid": fl(np.mean([p["sr_valid_skip1"] for p in pl]), 3),
                                                "sd_sr_valid": fl(np.std([p["sr_valid_skip1"] for p in pl], ddof=1), 3)}
    # real minus mean-placebo return series: is the TRUE r x AV pairing significant beyond the |r|-matched placebo?
    a0, b0 = PER[VAL]
    real = C3S[("C3_V_rAV", 1)]["pr"]
    plm = pd.concat([C3S[(f"PL_C3_absr_perm{rep}", 1)]["pr"] for rep in range(5)], axis=1).mean(axis=1)
    dif = (real - plm.reindex(real.index)).dropna()
    xv = dif.loc[a0:b0]
    Fv = C3S[("C3_V_rAV", 1)]["F"].reindex(xv.index)
    aldf = alpha_reg(xv, Fv, 12)
    O["placebo_absr_matched_AV_permutation"]["real_minus_placebo_valid_skip1"] = {
        "corr_real_placebo": fl(real.loc[a0:b0].corr(plm.loc[a0:b0]), 3),
        "mean_ann": fl(xv.mean() * 12), "sharpe": fl(sr(xv, 12), 3), "t_nw": fl(core.nw_tstat(xv), 2),
        "alpha_ann": fl(aldf["alpha_ann"]), "alpha_t": fl(aldf["alpha_t"], 2)}
    log(f"C3 |r|-matched AV placebo: mean valid SR={O['placebo_absr_matched_AV_permutation']['mean_sr_valid']} "
        f"(sd {O['placebo_absr_matched_AV_permutation']['sd_sr_valid']}) | real-minus-placebo: "
        f"{O['placebo_absr_matched_AV_permutation']['real_minus_placebo_valid_skip1']}")
    # S&P500 subsets
    added = pd.read_csv(SP_FILE, parse_dates=["date_added"]).drop_duplicates("yticker").set_index("yticker")["date_added"]
    ADDED = added.reindex(COLS).values.astype("datetime64[ns]")
    is500 = ~np.isnat(ADDED)
    pit = (ADDED[None, :] <= fd.values[:, None]) & is500[None, :]
    SV = {}
    for uname, Usub in (("sp500_alldates", U & is500[None, :]), ("sp500_pit", U & pit), ("sp400_600", U & ~is500[None, :])):
        _, _, Vs = signal(Usub)
        SV[uname] = evaluate(f"C3u_{uname}_V_rAV", Vs, Usub)
        v = SV[uname]["skip1"][VAL]
        log(f"C3 {uname}: valid SR={v['sharpe']} ta={v['alpha_t']} ta_ffm={v['alpha_t_ffm']} BE={v['breakeven_bps']}")
    O["survivorship"] = SV
    # crisis + costs
    CR = {}
    for nm in ("C3_V_rAV", "C3u_sp500_pit_V_rAV"):
        d = C3S[(nm, 1)]
        CR[nm] = crisis_tab(d["pr"], d["F"], 12)
        CR[nm]["ffm_alpha_t_ex2008_09_20"] = fl(alpha_reg(d["pr"].loc["2008":][~d["pr"].loc["2008":].index.year.isin(
            [2008, 2009, 2020])], d["F2"], 12)["alpha_t"], 2)
        x = CR[nm]
        log(f"C3 crisis {nm}: all SR={x['all']['sharpe']} | ex08/09/20 SR={x['ex2008_09_20']['sharpe']} "
            f"ta={x['ex2008_09_20']['alpha_t']} ta_ffm={x['ffm_alpha_t_ex2008_09_20']}")
    O["crisis_skip1"] = CR
    TC = {}
    for nm in ("C3_V_rAV",):
        d = C3S[(nm, 1)]
        D = dW_np(d["W"], Rform)
        HS = {"ar_spread": hs_matrix(C["hs_used"], fd, COLS, tags, "ar"),
              "tier_2_5_10": hs_matrix(C["hs_used"], fd, COLS, tags, "tier_2_5_10"),
              "tier_3_8_15": hs_matrix(C["hs_used"], fd, COLS, tags, "tier_3_8_15"),
              "tier_vix": hs_matrix(C["hs_used"], fd, COLS, tags, "tier_vix")}
        valid = d["valid"]
        TC[nm] = cost_analysis(d["pr"], D[valid], d["pr"].index, {k: h[valid] for k, h in HS.items()},
                               shift_to_realised=False, ppy=12)
        x = TC[nm]
        log(f"C3 cost {nm}: gross SR={x['flat2'][VAL]['sr_gross']} net flat5={x['flat5'][VAL]['sr_net']} "
            f"flat10={x['flat10'][VAL]['sr_net']} tier={x['tier_2_5_10'][VAL]['sr_net']} AR={x['ar_spread'][VAL]['sr_net']}"
            f" (eff hs {x['ar_spread'][VAL]['eff_halfspread_bps']}bp)")
    O["costs_skip1"] = TC
    C["c3_series"] = C3S[("C3_V_rAV", 1)]["pr"]
    C["c3_cost"] = TC
    return O


# ============================================================================== figure
def make_figure(C, O):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
    COL = {"C1 full panel (shared returns)": "#257de0", "C1 S&P500 point-in-time": "#f47230",
           "C1 current S&P500, all dates": "#00b894", "C1 clean returns": "#f2a600",
           "C2 gap, skip 0": "#ee7fac", "C2 gap, skip 1 day": "#008a17", "C1 smoothed (50%)": "#6a4ce2",
           "C3 volume vertex (monthly)": "#ec4647"}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                         "ytick.color": TXT2, "text.color": TXT})
    fig, ax = plt.subplots(2, 2, figsize=(13.5, 8.6))
    a = ax[0, 0]
    for lab, nm in (("C1 full panel (shared returns)", "C1_RES_w"), ("C1 S&P500 point-in-time", "C1u_sp500_pit_RES"),
                    ("C1 current S&P500, all dates", "C1u_sp500_alldates_RES"), ("C1 clean returns", "C1c_RES_w")):
        x = E8.RET[nm][1].loc["2008-01-01":]
        a.plot(x.index, x.cumsum() * 100, color=COL[lab], lw=1.6, label=lab)
    a.set_title("C1 residual reversal, 1-day lag: cumulative return (% , sum)", color=TXT, fontsize=10)
    a.axvline(pd.Timestamp("2015-01-01"), color=TXT2, lw=0.6, ls=":")
    a.legend(fontsize=8, frameon=False)
    a = ax[0, 1]
    s1 = E8.RET["C1_RES_w"][1].loc["2008":]
    s2 = E8.RET["C1u_sp500_pit_RES"][1].loc["2008":]
    y1, y2 = s1.groupby(s1.index.year).sum() * 100, s2.groupby(s2.index.year).sum() * 100
    yrs = y1.index.values
    a.bar(yrs - 0.21, y1.values, width=0.4, color=COL["C1 full panel (shared returns)"], label="C1 full panel (shared returns)",
          edgecolor="white", linewidth=1)
    a.bar(yrs + 0.21, y2.reindex(yrs).values, width=0.4, color=COL["C1 S&P500 point-in-time"],
          label="C1 S&P500 point-in-time", edgecolor="white", linewidth=1)
    a.axhline(0, color=TXT2, lw=0.6)
    a.set_xticks(yrs[::2])
    a.set_xticklabels([str(int(q)) for q in yrs[::2]])
    a.set_title("C1 annual return by calendar year (%), 1-day lag", color=TXT, fontsize=10)
    a.legend(fontsize=8, frameon=False)
    a = ax[1, 0]
    for lab, key in (("C2 gap, skip 0", ("C2_lf_gap_secneu", "w")), ("C2 gap, skip 1 day", ("C2_lf_gap_secneu", "w1"))):
        x = C2RET[key].loc["2008-01-01":]
        a.plot(x.index, x.cumsum() * 100, color=COL[lab], lw=1.6, label=lab)
    x = E8.RET["C1_RES_w"][1].loc["2008-01-01":]
    a.plot(x.index, x.cumsum() * 100, color=COL["C1 full panel (shared returns)"], lw=1.6,
           label="C1 full panel (shared returns)")
    a.axvline(pd.Timestamp("2015-01-01"), color=TXT2, lw=0.6, ls=":")
    a.set_title("C2 leader->follower gap vs C1: cumulative return (%, sum)", color=TXT, fontsize=10)
    a.legend(fontsize=8, frameon=False)
    a = ax[1, 1]
    a.axvspan(2, 15, color="#f2f2f2", zorder=0)
    a.text(8.5, 0.02, "typical S&P1500 half-spread", ha="center", va="bottom", fontsize=8, color=TXT2,
           transform=a.get_xaxis_transform())
    cur = {"C1 full panel (shared returns)": O["C1"]["costs_skip1"]["C1_RES_w"]["net_sr_curve_valid_bps0_20"],
           "C1 smoothed (50%)": O["C1"]["costs_skip1"]["C1_RES_w_sm50"]["net_sr_curve_valid_bps0_20"],
           "C2 gap, skip 1 day": O["C2"]["costs"]["C2_lf_gap_secneu|w1"]["net_sr_curve_valid_bps0_20"],
           "C3 volume vertex (monthly)": O["C3"]["costs_skip1"]["C3_V_rAV"]["net_sr_curve_valid_bps0_20"]}
    for lab, cv in cur.items():
        xs = sorted(int(k) for k in cv)
        a.plot(xs, [cv[k] if k in cv else cv[str(k)] for k in xs], color=COL[lab], lw=1.6, label=lab)
    a.axhline(0, color=TXT2, lw=0.6)
    a.set_xlabel("one-way cost (bp per unit traded)")
    a.set_title("validation 2008-2026 net Sharpe vs one-way cost", color=TXT, fontsize=10)
    a.legend(fontsize=8, frameon=False)
    for a in ax.ravel():
        a.grid(True, color=GRID, lw=0.6)
        a.set_axisbelow(True)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.suptitle("V2 verification of stock-level claims (Yahoo S&P1500 survivors panel; exploratory)", color=TXT, fontsize=11)
    fig.tight_layout()
    p = core.RESULTS / "fig_V2_verify_stock_level.png"
    fig.savefig(p, dpi=115)
    plt.close(fig)
    log("figure", p)


# ============================================================================== main
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="1,2,3")
    parts = set(ap.parse_args().parts.split(","))
    C = {}
    log("loading clean returns (adjusted close, data-error masks only) and Abdi-Ranaldo spreads")
    ret_sh = core.load("stk_ret_d")
    cols = ret_sh.columns.astype(str)
    C["R_clean"] = clean_returns(cols, ret_sh.index)
    del ret_sh
    hs_raw, C["hs_used"] = ar_halfspread(cols)
    uni = pd.read_csv(core.CLEAN / "stk_universe.csv", index_col=0)
    uni.index = uni.index.astype(str)
    tg = uni.reindex(cols)["index"].values
    hsd = {}
    for lab_, (a, b) in (("2000_2007", ("2000-01", "2007-12")), ("2008_2014", ("2008-01", "2014-12")),
                         ("2015_2026", ("2015-01", "2026-12"))):
        blk = hs_raw.loc[pd.Period(a, "M"):pd.Period(b, "M")]
        hsd[lab_] = {t: fl(np.nanmedian(blk.loc[:, tg == t].values) * 1e4, 2) for t in ("SP500", "SP400", "SP600")}
    OUT["ar_halfspread_median_bps_by_index_tag"] = hsd
    log(f"Abdi-Ranaldo median half-spread (bp) by current index tag: {hsd}")
    nm_out = NAME if parts == {"1", "2", "3"} else NAME + "_partial_" + "".join(sorted(parts))
    if "1" in parts:
        OUT["C1"] = c1_block(C)
        core.save_json(OUT, nm_out)
    if "2" in parts:
        OUT["C2"] = c2_block(C)
        core.save_json(OUT, nm_out)
    if "3" in parts:
        OUT["C3"] = c3_block(C)
    OUT["n_variants_tried"] = len(VARIANTS)
    OUT["variants"] = VARIANTS
    OUT["runtime_sec"] = round(time.time() - T0, 1)
    try:
        hwm = [ln for ln in open("/proc/self/status") if ln.startswith("VmHWM")][0].split()[1]
        OUT["peak_rss_mb"] = int(hwm) // 1024
    except Exception:
        pass
    p = core.save_json(OUT, nm_out)
    log(f"saved {p}; variants {len(VARIANTS)}")
    if parts == {"1", "2", "3"}:
        try:
            make_figure(C, OUT)
        except Exception as e:  # pragma: no cover
            log(f"figure failed: {e!r}")


if __name__ == "__main__":
    main()
