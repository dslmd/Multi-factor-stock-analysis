"""R2: RG relevance filter on published anomalies (OSAP).

Hypothesis H01 ("relevant operators survive"): a predictor's long-short payoff decays with holding
horizon h roughly as m_k(h) ~ h^(-Delta_k).  In the diagram language m_k(h) is the propagator from
signal to return coarse-grained over a block of h months (the hold-h portfolio earns the average of
the lag-1..h propagators, because its signal is 0..h-1 months stale).  Small Delta = "relevant"
operator (slow, fundamental information, cumulative alpha h*m(h) ~ h^(1-Delta) keeps growing);
large Delta = "irrelevant" (fast, microstructure-like).  H01 says low-Delta predictors kept more of
their alpha after publication, beyond turnover / size / category / in-sample strength.

Steps
 (1) Delta_k from OSAP hold-{1,3,6,12} LS returns over the ORIGINAL in-sample years only.
     Estimators: power-law profile LS in levels (primary, handles m(h)<=0), log-log OLS (all m>0),
     exponential half-life, model-free ratio m12/m1, odd/even-year cross-fitted Delta,
     leave-base-horizon-out Delta.  Reliability: split-half and IS-vs-post-publication correlation.
 (2) Retention_k = post-publication mean / in-sample mean (base = original-method series).
     Cross-sectional OLS (HC3) on Delta rank + controls (in-sample t, liquidity-screen ratio,
     original rebalancing frequency, data category, publication year).  Because the in-sample mean
     enters both Delta and the retention denominator (with OPPOSITE sign for monthly vs annual base
     portfolios), the cross-fitted design (Delta from odd IS years, denominator from even years and
     vice versa) was pre-designated primary.  The simulation placebo showed that EVERY design carries
     a positive (anti-H01) bias of ~0.4-0.8 t-units (Delta correlates with in-sample strength, which
     interacts with the t>=2 selection and the convex ratio), so inference is made against each
     design's simulated null distribution (z_bias_adjusted, p_H01_one_sided).
     Verified from raw OSAP stock counts: hold-h = non-overlapping rebalancing every h months (from
     July), so m(h) is the block average of the lag-1..h propagator.
 (3) Strategy: each January Y (2000..2025) hold published anomalies (pub Year <= Y-1), weighted by
     low Delta estimated on data through Dec Y-1, vs EW of the same set; base and hold-12 versions.
     Alpha vs FF5+UMD (and core.factor_alpha with STR), incremental over lower-order tilts
     (in-sample-t tilt, 12m factor-momentum tilt).  Random-Delta permutation placebo.
 (4) Has Delta drifted in calendar time?  Decade windows, EW-anomaly decay exponent with block-
     bootstrap CIs, balanced panel, price vs accounting, and paired IS-vs-post-publication Delta.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402

T0 = time.time()
NAME = "R2_rg_relevance_filter"
RNG = np.random.default_rng(20261230)

# ----------------------------------------------------------------------------- fixed a-priori settings
HS = np.array([1, 3, 6, 12])
LH = np.log(HS)
DGRID = np.arange(-2.0, 4.0 + 1e-9, 0.0025)      # power-law exponent grid (bounds = censoring)
KGRID = np.arange(-0.30, 3.0 + 1e-9, 0.0005)     # exponential decay-rate grid (per month)
XP = HS[None, :] ** (-DGRID[:, None])            # (G, 4)
XE = np.exp(-KGRID[:, None] * (HS[None, :] - 1))
MIN_IS_MONTHS = 60       # common months with all four hold-h series in-sample
MIN_POST_MONTHS = 36
T_MIN = 2.0              # in-sample t of the base replication for the retention sample
WINS = (0.05, 0.95)      # cross-sectional winsorisation of retention ratios
FF6 = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD"]
N_VARIANTS = 0           # incremented by every regression / strategy variant actually run


def count(n=1):
    global N_VARIANTS
    N_VARIANTS += n


# ----------------------------------------------------------------------------- data
doc = pd.read_csv(core.CLEAN / "osap_signaldoc.csv").set_index("Acronym")
base = core.load("osap_ls_m")
K = list(base.columns)
doc = doc.loc[K]
H = {h: core.load(f"osap_ls_hold{h}_m").reindex(index=base.index, columns=K) for h in HS}
liq = core.load("osap_ls_liq20_m").reindex(index=base.index, columns=K)
F = core.factors("m")
idx = base.index
YRS = idx.year.values
HP = np.stack([H[h].values for h in HS], axis=2).astype(float)   # (T, K, 4)
VALID = np.isfinite(HP).all(2)                                    # (T, K)
BV = base.values.astype(float)
LV = liq.values.astype(float)
nK = len(K)

# which hold-h equals the base series (= original rebalancing period); infer if SignalDoc is NaN
base_h = {}
for j, k in enumerate(K):
    bh = np.nan
    for hi, h in enumerate(HS):
        both = np.isfinite(BV[:, j]) & np.isfinite(HP[:, j, hi])
        if both.sum() > 24 and np.allclose(BV[both, j], HP[both, j, hi], atol=1e-7):
            bh = h
            break
    base_h[k] = bh
pp = doc["Portfolio Period"].copy()
pp = pp.fillna(pd.Series(base_h)).astype(float)

cat_map = {"Accounting": "Accounting", "Price": "Price", "Analyst": "Analyst", "Trading": "TradOpt",
           "Options": "TradOpt", "13F": "Other", "Event": "Other", "Other": "Other"}
cat = doc["Cat.Data"].map(cat_map).fillna("Other")
pub = doc["Year"].astype(int)
s0 = doc["SampleStartYear"].astype(int)
s1 = doc["SampleEndYear"].astype(int)


# ----------------------------------------------------------------------------- estimators
def profile_fit(M: np.ndarray, X: np.ndarray, grid: np.ndarray):
    """Fit m_h = A * x_h(g), A > 0, by least squares in LEVELS for every row of M (n, 4).
    Profiling A out: SSE(g) = |m|^2 - (m.x)^2/|x|^2 subject to m.x > 0.  Returns g_hat, A_hat, ok."""
    M = np.atleast_2d(M)
    S1 = M @ X.T                                   # (n, G)
    S2 = (X ** 2).sum(1)
    sse = (M ** 2).sum(1)[:, None] - S1 ** 2 / S2[None, :]
    sse = np.where(S1 > 0, sse, np.inf)
    j = np.argmin(sse, axis=1)
    ok = np.isfinite(sse[np.arange(len(M)), j]) & np.isfinite(M).all(1)
    g = np.where(ok, grid[j], np.nan)
    A = np.where(ok, S1[np.arange(len(M)), j] / S2[j], np.nan)
    return g, A, ok


def delta_pow(M):
    return profile_fit(M, XP, DGRID)[0]


def kappa_exp(M):
    return profile_fit(M, XE, KGRID)[0]


def delta_logols(M):
    M = np.atleast_2d(M)
    out = np.full(len(M), np.nan)
    pos = (M > 0).all(1)
    if pos.any():
        L = np.log(M[pos])
        x = LH - LH.mean()
        out[pos] = -(L - L.mean(1, keepdims=True)) @ x / (x @ x)
    return out


def delta_lbo(m: np.ndarray, bh: float) -> float:
    """Leave-base-horizon-out power-law exponent (3 points) -- removes the selected horizon."""
    keep = HS != bh
    if keep.all():
        return float(delta_pow(m[None])[0])
    X = XP[:, keep]
    return float(profile_fit(m[None, keep], X, DGRID)[0][0])


def hold_means(j: int, tmask: np.ndarray):
    """Mean of the four hold-h series of predictor j over months in tmask (common months only)."""
    mm = tmask & VALID[:, j]
    if mm.sum() == 0:
        return np.full(4, np.nan), 0
    return HP[mm, j, :].mean(0), int(mm.sum())


def mean_t(x):
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan, np.nan, len(x)
    return x.mean(), x.mean() / x.std(ddof=1) * np.sqrt(len(x)), len(x)


def winsor(s: pd.Series, q=WINS):
    lo, hi = s.quantile(q[0]), s.quantile(q[1])
    return s.clip(lo, hi)


# ============================================================================= STEP 1: Delta in-sample
rows = []
for j, k in enumerate(K):
    is_m = (YRS >= s0[k]) & (YRS <= s1[k])
    odd, even = is_m & (YRS % 2 == 1), is_m & (YRS % 2 == 0)
    post_m = YRS > pub[k]
    oos_m = (YRS > s1[k]) & (YRS <= pub[k])
    m, n_is = hold_means(j, is_m)
    mo, n_o = hold_means(j, odd)
    me, n_e = hold_means(j, even)
    mp, n_p = hold_means(j, post_m)
    bIS, tIS, nbIS = mean_t(BV[is_m, j])
    bO, tO, _ = mean_t(BV[odd, j])
    bE, tE, _ = mean_t(BV[even, j])
    bP, tP, nP = mean_t(BV[post_m, j])
    bOOS, _, nOOS = mean_t(BV[oos_m, j])
    lIS, _, _ = mean_t(LV[is_m & np.isfinite(BV[:, j]), j])
    h12IS = m[3]
    h12P = mp[3]
    rows.append(dict(k=k, cat=cat[k], cat_raw=doc.loc[k, "Cat.Data"], pp=pp[k], base_h=base_h[k], pub=pub[k],
                     s0=s0[k], s1=s1[k], n_is=n_is, n_odd=n_o, n_even=n_e, n_post_h=n_p,
                     m1=m[0], m3=m[1], m6=m[2], m12=m[3], mp1=mp[0], mp3=mp[1], mp6=mp[2], mp12=mp[3],
                     mo1=mo[0], mo3=mo[1], mo6=mo[2], mo12=mo[3], me1=me[0], me3=me[1], me6=me[2], me12=me[3],
                     base_is=bIS, t_is=tIS, base_odd=bO, base_even=bE, t_odd=tO, t_even=tE, base_post=bP, t_post=tP, n_post=nP,
                     base_oos=bOOS, n_oos=nOOS, liq_is=lIS, h12_is=h12IS, h12_post=h12P,
                     t_orig=doc.loc[k, "T-Stat"]))
P = pd.DataFrame(rows).set_index("k")
Mis = P[["m1", "m3", "m6", "m12"]].values
P["d_pow"] = delta_pow(Mis)
P["d_ols"] = delta_logols(Mis)
P["kappa"] = kappa_exp(Mis)
P["halflife"] = np.where(P.kappa > 0, np.log(2) / P.kappa, np.inf)
P["rho12"] = P.m12 / P.m1
P["d_odd"] = delta_pow(P[["mo1", "mo3", "mo6", "mo12"]].values)
P["d_even"] = delta_pow(P[["me1", "me3", "me6", "me12"]].values)
P["d_post"] = delta_pow(P[["mp1", "mp3", "mp6", "mp12"]].values)
P["d_lbo"] = [delta_lbo(P.loc[k, ["m1", "m3", "m6", "m12"]].values.astype(float), P.loc[k, "base_h"]) for k in K]
# qualification
P["q_basic"] = (P.n_is >= MIN_IS_MONTHS) & (P.m1 > 0)
P.loc[~P.q_basic, ["d_pow", "kappa", "d_lbo", "d_odd", "d_even"]] = np.nan
P["liq_ratio"] = P.liq_is / P.base_is
P["ret"] = P.base_post / P.base_is
P["ret_oos"] = P.base_oos / P.base_is
P["ret_h12"] = P.h12_post / P.h12_is
P["ret_odd"] = P.base_post / P.base_odd     # retention with denominator from odd IS years
P["ret_even"] = P.base_post / P.base_even
count(6)  # Delta estimators

qual = {
    "n_predictors": int(nK),
    "n_m1_pos_and_60m": int(P.q_basic.sum()),
    "n_all_four_m_pos (log-OLS feasible)": int(((Mis > 0).all(1) & (P.n_is >= MIN_IS_MONTHS)).sum()),
    "n_m1_pos_but_some_m_le0": int((P.q_basic & ~(Mis > 0).all(1)).sum()),
    "n_pow_at_upper_bound(censored fast)": int((P.d_pow >= DGRID[-1] - 1e-9).sum()),
    "n_exp_kappa_pos": int((P.kappa > 0).sum()),
    "n_exp_kappa_le0 (no decay)": int((P.kappa <= 0).sum()),
}
qd = P[P.q_basic]
delta_summary = {
    "qualification": qual,
    "d_pow": qd.d_pow.describe(percentiles=[.1, .25, .5, .75, .9]).round(3).to_dict(),
    "d_ols": qd.d_ols.describe(percentiles=[.1, .25, .5, .75, .9]).round(3).to_dict(),
    "halflife_months_median": float(np.median(qd.halflife[np.isfinite(qd.halflife)])),
    "halflife_months_q25_q75": [float(np.percentile(qd.halflife[np.isfinite(qd.halflife)], q)) for q in (25, 75)],
    "rho12_median": float(qd.rho12.median()),
    "frac_delta_lt_0.5_relevant": float((qd.d_pow < 0.5).mean()),
    "frac_delta_gt_1_irrelevant": float((qd.d_pow > 1).mean()),
    "spearman_pow_vs_ols": float(stats.spearmanr(qd.d_pow, qd.d_ols, nan_policy="omit")[0]),
    "spearman_pow_vs_kappa": float(stats.spearmanr(qd.d_pow, qd.kappa, nan_policy="omit")[0]),
    "spearman_pow_vs_rho12": float(stats.spearmanr(qd.d_pow, qd.rho12, nan_policy="omit")[0]),
    "spearman_pow_vs_lbo": float(stats.spearmanr(qd.d_pow, qd.d_lbo, nan_policy="omit")[0]),
    "reliability_split_half_odd_vs_even_spearman": float(stats.spearmanr(qd.d_odd, qd.d_even, nan_policy="omit")[0]),
    "by_category_median_d_pow": qd.groupby("cat").d_pow.median().round(3).to_dict(),
    "by_original_period_median_d_pow": qd.groupby("pp").d_pow.median().round(3).to_dict(),
    "avg_curve_m_h_pct_per_month": [float(x) for x in (qd[["m1", "m3", "m6", "m12"]].mean() * 100).round(4)],
}
pq = qd[(qd.n_post_h >= 60)]
delta_summary["persistence_IS_vs_post_spearman"] = float(stats.spearmanr(pq.d_pow, pq.d_post, nan_policy="omit")[0])
delta_summary["n_persistence"] = int(len(pq))
print("STEP1", qual, f"median d_pow={qd.d_pow.median():.3f}", f"split-half rho={delta_summary['reliability_split_half_odd_vs_even_spearman']:.2f}",
      f"IS-post rho={delta_summary['persistence_IS_vs_post_spearman']:.2f}")


# ============================================================================= STEP 2: retention regressions
def design(df: pd.DataFrame, dcol: str, controls: bool = True, with_pp: bool = True, h1h12: bool = False):
    X = pd.DataFrame(index=df.index)
    X["d_rank"] = df[dcol].rank(pct=True)                    # 0..1, high = fast decay (irrelevant)
    if h1h12:   # task-suggested turnover proxy: hold1 - hold12 in-sample spread (%/month)
        X["h1_minus_h12"] = ((df["m1"] - df["m12"]) * 100).clip(-1, 2)
    if controls:
        X["t_is"] = df["t_is"].clip(1, 10)
        X["liq_ratio"] = df["liq_ratio"].clip(-1, 2)
        if with_pp:
            X["pp_monthly"] = (df["pp"] <= 1).astype(float)
        for c in ["Price", "Analyst", "TradOpt", "Other"]:
            if (df["cat"] == c).sum() >= 3:
                X[f"cat_{c}"] = (df["cat"] == c).astype(float)
        X["pubyr_dec"] = (df["pub"] - 2000) / 10.0
    return sm.add_constant(X)


def ols(y: pd.Series, X: pd.DataFrame, cluster=None):
    d = pd.concat([y.rename("y"), X], axis=1).dropna()
    if cluster is not None:
        g = cluster.reindex(d.index)
        m = sm.OLS(d["y"], d.drop(columns="y")).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g)[0]})
    else:
        m = sm.OLS(d["y"], d.drop(columns="y")).fit(cov_type="HC3")
    return {"coef_d_rank": float(m.params["d_rank"]), "t_d_rank": float(m.tvalues["d_rank"]), "n": int(m.nobs),
            "r2": float(m.rsquared), "params": {c: round(float(v), 4) for c, v in m.params.items()},
            "tvalues": {c: round(float(v), 2) for c, v in m.tvalues.items()}}


S = P[P.q_basic & (P.t_is >= T_MIN) & (P.n_post >= MIN_POST_MONTHS) & P.ret.notna()].copy()
S_all = P[P.q_basic & (P.base_is > 0) & (P.n_post >= MIN_POST_MONTHS) & P.ret.notna()].copy()
reg = {"sample_main_n": int(len(S)), "sample_all_pos_n": int(len(S_all)),
       "mean_retention_ratio_of_avgs_main": float(S.base_post.mean() / S.base_is.mean()),
       "median_retention_main": float(S.ret.median()),
       "mean_oos_prepub_retention_ratio_of_avgs": float(S.base_oos[S.n_oos >= 24].mean() / S.base_is[S.n_oos >= 24].mean())}
y = winsor(S.ret)
# univariate & tercile description
S["d_terc"] = pd.qcut(S.d_pow.rank(method="first"), 3, labels=["low_D", "mid_D", "high_D"])
terc = S.groupby("d_terc", observed=True).agg(n=("ret", "size"), d_pow_med=("d_pow", "median"),
                                              retention_median=("ret", "median"),
                                              retention_ratio_of_avgs=("base_post", "mean"),
                                              is_mean=("base_is", "mean"), t_is_med=("t_is", "median"),
                                              pubyear_med=("pub", "median"), frac_monthly=("pp", lambda x: float((x <= 1).mean())))
terc["retention_ratio_of_avgs"] = terc["retention_ratio_of_avgs"] / terc["is_mean"]
reg["terciles"] = terc.round(4).reset_index().astype({"d_terc": str}).to_dict(orient="records")
reg["spearman_dpow_ret"] = [float(v) for v in stats.spearmanr(S.d_pow, S.ret)]
reg["spearman_dpow_ret_pp_monthly"] = [float(v) for v in stats.spearmanr(S.d_pow[S.pp <= 1], S.ret[S.pp <= 1])]
reg["spearman_dpow_ret_pp_slow"] = [float(v) for v in stats.spearmanr(S.d_pow[S.pp > 1], S.ret[S.pp > 1])]
reg["spearman_dpow_controls"] = {c: float(stats.spearmanr(S.d_pow, S[c], nan_policy="omit")[0])
                                 for c in ["t_is", "liq_ratio", "pub", "base_is"]}
reg["spearman_dpow_pp_monthly"] = float(stats.spearmanr(S.d_pow, (S.pp <= 1).astype(float))[0])

R = {}
R["A_naive_univariate"] = ols(y, design(S, "d_pow", controls=False)); count()
R["B_naive_controls"] = ols(y, design(S, "d_pow")); count()
R["B_naive_controls_pp_monthly"] = ols(winsor(S.ret[S.pp <= 1]), design(S[S.pp <= 1], "d_pow", with_pp=False)); count()
R["B_naive_controls_pp_slow"] = ols(winsor(S.ret[S.pp > 1]), design(S[S.pp > 1], "d_pow", with_pp=False)); count()
R["B_naive_controls_kappa_exp"] = ols(y, design(S, "kappa")); count()
R["B_naive_controls_rho12_inverted"] = ols(y, design(S.assign(neg_rho=-S.rho12), "neg_rho")); count()
R["B_naive_controls_leave_base_out"] = ols(y, design(S, "d_lbo")); count()
R["B_naive_controls_all_pos_sample"] = ols(winsor(S_all.ret), design(S_all, "d_pow")); count()
R["B_naive_controls_plus_h1_minus_h12"] = ols(y, design(S, "d_pow", h1h12=True)); count()


# cross-fitted (primary): Delta from odd IS years -> denominator from even IS years, and vice versa
def crossfit_stack(df: pd.DataFrame, with_pp=True, controls=True, half_t=True):
    """Stack (Delta_odd -> retention with even-year denominator) and (Delta_even -> odd-year
    denominator); SEs clustered by predictor.  Noise in Delta is independent of the denominator."""
    ys, Xs, gs = [], [], []
    for tag, dcol, rcol, dencol, tcol in (("a", "d_odd", "ret_even", "base_even", "t_even"),
                                          ("b", "d_even", "ret_odd", "base_odd", "t_odd")):
        z = df[(df[dencol] > 0) & df[dcol].notna() & df[rcol].notna()].copy()
        if half_t:
            z["t_is"] = z[tcol]  # strength control from the DENOMINATOR half only (no shared noise with Delta)
        yz = winsor(z[rcol])
        Xz = design(z, dcol, controls=controls, with_pp=with_pp)
        new_idx = [f"{i}|{tag}" for i in z.index]
        yz.index = new_idx
        Xz.index = new_idx
        ys.append(yz); Xs.append(Xz); gs.append(pd.Series(list(z.index), index=new_idx))
    return ols(pd.concat(ys), pd.concat(Xs).fillna(0.0), cluster=pd.concat(gs))


def wls_levels(df: pd.DataFrame, dcol: str, with_pp=True):
    """Pooled-ratio design (McLean-Pontiff style): WLS of raw retention with weights n_post * IS_mean^2,
    i.e. the predictor-level equivalent of regressing post-pub monthly returns on IS_mean x (1, Delta, ...).
    No small-denominator blow-up, no winsorisation."""
    X = design(df, dcol, with_pp=with_pp)
    w = (df["n_post"] * df["base_is"] ** 2).reindex(X.index)
    d = pd.concat([df["ret"].rename("y"), X, w.rename("w")], axis=1).dropna()
    m = sm.WLS(d["y"], d.drop(columns=["y", "w"]), weights=d["w"]).fit(cov_type="HC3")
    return {"coef_d_rank": float(m.params["d_rank"]), "t_d_rank": float(m.tvalues["d_rank"]), "n": int(m.nobs),
            "params": {c: round(float(v), 4) for c, v in m.params.items()},
            "tvalues": {c: round(float(v), 2) for c, v in m.tvalues.items()}}


R["C_crossfit_univariate"] = crossfit_stack(S, controls=False); count()
R["C_crossfit_fullT_controls"] = crossfit_stack(S, half_t=False); count()
R["C_crossfit_halfT_controls_PRIMARY"] = crossfit_stack(S); count()
R["C_crossfit_controls_pp_monthly"] = crossfit_stack(S[S.pp <= 1], with_pp=False); count()
R["C_crossfit_controls_pp_slow"] = crossfit_stack(S[S.pp > 1], with_pp=False); count()
R["F_wls_levels_controls"] = wls_levels(S, "d_pow"); count()
R["F_wls_levels_controls_pp_monthly"] = wls_levels(S[S.pp <= 1], "d_pow", with_pp=False); count()
R["F_wls_levels_controls_pp_slow"] = wls_levels(S[S.pp > 1], "d_pow", with_pp=False); count()

# secondary outcomes (naive design, controls)
So = S[(S.n_oos >= 24)]
R["D_oos_prepub_retention"] = ols(winsor(So.ret_oos), design(So, "d_pow")); count()
Sh = S[(S.h12_is > 0) & S.ret_h12.notna()]
R["D_hold12_version_retention"] = ols(winsor(Sh.ret_h12), design(Sh, "d_pow")); count()


# Fama-MacBeth on normalised monthly post-publication returns y_kt = r_kt / IS mean_k
def fama_macbeth(df: pd.DataFrame, dcol: str, controls=True, min_cs=30):
    X = design(df, dcol, controls=controls)
    cols = list(X.columns)
    jj = [K.index(k) for k in df.index]
    Y = BV[:, jj] / df["base_is"].values[None, :]
    post = YRS[:, None] > df["pub"].values[None, :]
    Y = np.where(post, Y, np.nan)
    lo, hi = np.nanpercentile(Y, 1), np.nanpercentile(Y, 99)
    Y = np.clip(Y, lo, hi)
    Xv = X.values
    slopes, dates = [], []
    for t in range(len(idx)):
        ok = np.isfinite(Y[t])
        if ok.sum() < min_cs:
            continue
        Xt = Xv[ok]
        keep = Xt.std(0) > 0
        keep[0] = True
        b = np.full(len(cols), np.nan)
        bt, *_ = np.linalg.lstsq(Xt[:, keep], Y[t, ok], rcond=None)
        b[keep] = bt
        slopes.append(b)
        dates.append(idx[t])
    B = pd.DataFrame(slopes, index=dates, columns=cols)
    return {"coef_d_rank": float(B["d_rank"].mean()), "t_d_rank": core.nw_tstat(B["d_rank"]), "n_months": int(len(B)),
            "first_month": str(B.index.min().date()), "mean_intercept": float(B["const"].mean()),
            "coefs": {c: round(float(B[c].mean()), 4) for c in cols},
            "tvalues": {c: round(float(core.nw_tstat(B[c])), 2) for c in cols}}


R["E_famamacbeth_univariate"] = fama_macbeth(S, "d_pow", controls=False); count()
R["E_famamacbeth_controls"] = fama_macbeth(S, "d_pow"); count()
reg["regressions"] = R
for nm, v in R.items():
    print(f"  {nm:42s} coef(d_rank)={v['coef_d_rank']:+.3f} t={v['t_d_rank']:+.2f} n={v.get('n', v.get('n_months'))}")


# ----------------------------------------------------------------------------- simulation placebo (mechanical bias)
def sim_placebo(df: pd.DataFrame, B: int = 200, block: int = 12, c_true: float = 0.45, with_pp: bool = True):
    """Null world: each predictor's true hold-h means = its IS estimates; post-pub true mean =
    c_true * base IS mean for EVERY predictor (retention unrelated to Delta).  IS sample re-drawn by
    circular 12-month block bootstrap of the joint (4 hold-h + base) residuals; post sample drawn
    independently.  The retention filter t>=2 is re-applied (mimics selection).  Returns the
    distribution of the d_rank coefficient for the naive and the cross-fitted designs."""
    jj = [K.index(k) for k in df.index]
    data = []
    for k, j in zip(df.index, jj):
        is_m = (YRS >= df.loc[k, "s0"]) & (YRS <= df.loc[k, "s1"]) & VALID[:, j] & np.isfinite(BV[:, j])
        Z = np.column_stack([HP[is_m, j, :], BV[is_m, j]])    # (n, 5)
        data.append((Z - Z.mean(0), Z.mean(0), int(df.loc[k, "n_post"]), int(is_m.sum())))
    res_n, res_c, res_cf, res_w = [], [], [], []
    for b in range(B):
        rows_ = []
        for (E, mu, npost, n) in data:
            nb = int(np.ceil(n / block))
            st = RNG.integers(0, n, nb)
            ii = ((st[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]
            Zs = mu[None, :] + E[ii]
            nbp = int(np.ceil(npost / block))
            stp = RNG.integers(0, n, nbp)
            iip = ((stp[:, None] + np.arange(block)[None, :]) % n).ravel()[:npost]
            post = c_true * mu[4] + E[iip, 4]
            pseudo_year = np.arange(n) // 12
            odd = pseudo_year % 2 == 1
            m_all, m_o, m_e = Zs[:, :4].mean(0), Zs[odd, :4].mean(0), Zs[~odd, :4].mean(0)
            bis = Zs[:, 4].mean()
            tis = bis / Zs[:, 4].std(ddof=1) * np.sqrt(n)
            to_ = Zs[odd, 4].mean() / Zs[odd, 4].std(ddof=1) * np.sqrt(odd.sum())
            te_ = Zs[~odd, 4].mean() / Zs[~odd, 4].std(ddof=1) * np.sqrt((~odd).sum())
            rows_.append([m_all[0], *m_all, *m_o, *m_e, bis, tis, Zs[odd, 4].mean(), Zs[~odd, 4].mean(), post.mean(), to_, te_])
        A = np.array(rows_)
        sim = df[["pp", "cat", "pub", "liq_ratio"]].copy()
        sim["d_pow"] = delta_pow(A[:, 1:5]); sim["d_odd"] = delta_pow(A[:, 5:9]); sim["d_even"] = delta_pow(A[:, 9:13])
        sim["base_is"] = A[:, 13]; sim["t_is"] = A[:, 14]; sim["base_odd"] = A[:, 15]; sim["base_even"] = A[:, 16]
        sim["base_post"] = A[:, 17]; sim["t_odd"] = A[:, 18]; sim["t_even"] = A[:, 19]
        sim["ret"] = sim.base_post / sim.base_is
        sim["ret_odd"] = sim.base_post / sim.base_odd
        sim["ret_even"] = sim.base_post / sim.base_even
        sim["n_post"] = df["n_post"].values
        sim = sim[(sim.t_is >= T_MIN) & (A[:, 0] > 0) & sim.d_pow.notna()]
        try:
            r1 = ols(winsor(sim.ret), design(sim, "d_pow", with_pp=with_pp))["t_d_rank"]
            r2 = crossfit_stack(sim, with_pp=with_pp)["t_d_rank"]
            r3 = crossfit_stack(sim, with_pp=with_pp, half_t=False)["t_d_rank"]
            r4 = wls_levels(sim, "d_pow", with_pp=with_pp)["t_d_rank"]
        except Exception:
            continue
        res_n.append(r1); res_c.append(r2); res_cf.append(r3); res_w.append(r4)
    res_n, res_c, res_cf, res_w = map(np.array, (res_n, res_c, res_cf, res_w))
    return {"B": int(len(res_n)), "c_true": c_true,
            "null_t": {"naive": res_n, "crossfit_halfT": res_c, "crossfit_fullT": res_cf, "wls_levels": res_w},
            "naive_t_mean": float(res_n.mean()), "naive_t_sd": float(res_n.std()),
            "naive_frac_t_lt_-2": float((res_n < -2).mean()), "naive_frac_t_gt_2": float((res_n > 2).mean()),
            "crossfit_t_mean": float(res_c.mean()), "crossfit_t_sd": float(res_c.std()),
            "crossfit_frac_abs_t_gt_2": float((np.abs(res_c) > 2).mean()),
            "naive_t_q05_q95": [float(np.percentile(res_n, 5)), float(np.percentile(res_n, 95))],
            "crossfit_t_q05_q95": [float(np.percentile(res_c, 5)), float(np.percentile(res_c, 95))]}


def four_designs(df: pd.DataFrame, with_pp=True):
    return {"naive": ols(winsor(df.ret), design(df, "d_pow", with_pp=with_pp)),
            "crossfit_halfT": crossfit_stack(df, with_pp=with_pp),
            "crossfit_fullT": crossfit_stack(df, with_pp=with_pp, half_t=False),
            "wls_levels": wls_levels(df, "d_pow", with_pp=with_pp)}


def null_summary(ps: dict, obs: dict):
    """Compare observed d_rank t-stats with the simulated null (true retention independent of Delta).
    H01 predicts a NEGATIVE coefficient; p_H01 = share of null draws with t <= observed."""
    out = {}
    for d, arr in ps.pop("null_t").items():
        o = obs[d]["t_d_rank"]
        out[d] = {"coef_obs": round(obs[d]["coef_d_rank"], 4), "t_obs": round(o, 3), "null_mean_t": round(float(arr.mean()), 3),
                  "null_sd_t": round(float(arr.std()), 3), "z_bias_adjusted": round(float((o - arr.mean()) / arr.std()), 3),
                  "p_H01_one_sided": round(float((arr <= o).mean()), 3)}
    return out


placebo_sim = sim_placebo(S, B=200)
placebo_sim["designs"] = null_summary(placebo_sim, four_designs(S))
print("PLACEBO(sim)", placebo_sim)
# separately for monthly-rebalanced and slow (>=3m) original portfolios (the shared-noise bias has opposite sign)
placebo_sim_monthly = sim_placebo(S[S.pp <= 1], B=100, with_pp=False)
placebo_sim_monthly["designs"] = null_summary(placebo_sim_monthly, four_designs(S[S.pp <= 1], with_pp=False))
placebo_sim_slow = sim_placebo(S[S.pp > 1], B=100, with_pp=False)
placebo_sim_slow["designs"] = null_summary(placebo_sim_slow, four_designs(S[S.pp > 1], with_pp=False))
count(4)  # extra observed designs in the sub-groups
for nm_, ps_ in (("all", placebo_sim), ("monthly", placebo_sim_monthly), ("slow", placebo_sim_slow)):
    print("  null-calibrated", nm_, {d: (v["t_obs"], v["null_mean_t"], v["z_bias_adjusted"], v["p_H01_one_sided"]) for d, v in ps_["designs"].items()})


# ============================================================================= STEP 3: strategy
def ff_alpha(pr: pd.Series, cols=FF6, extra: pd.DataFrame | None = None):
    df = pd.concat([pr.rename("y"), F[cols]] + ([extra] if extra is not None else []), axis=1, join="inner").dropna()
    if len(df) < 24:
        return {"alpha_ann": np.nan, "alpha_t": np.nan, "n": len(df)}
    X = sm.add_constant(df.drop(columns="y"))
    lags = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    m = sm.OLS(df["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"alpha_ann": float(m.params["const"] * 12), "alpha_t": float(m.tvalues["const"]), "n": int(len(df)),
            "r2": float(m.rsquared), "betas": {c: round(float(m.params[c]), 3) for c in X.columns if c != "const"}}


def sstats(pr: pd.Series):
    pr = pr.dropna()
    return {"n": int(len(pr)), "mean_ann_pct": float(pr.mean() * 1200), "vol_ann_pct": float(pr.std() * np.sqrt(12) * 100),
            "sharpe": float(pr.mean() / pr.std() * np.sqrt(12)) if pr.std() > 0 else np.nan, "t_nw": core.nw_tstat(pr)}


RET = {"base": BV, "hold12": HP[:, :, 3]}
PP_RET = {"base": pp.reindex(K).fillna(12).values, "hold12": np.full(nK, 12.0)}
IS_T = P["t_is"].reindex(K).values
Y0, Y1 = 2000, 2025


def delta_asof(Y: int, mode: str) -> np.ndarray:
    """Delta for every predictor using data available at the start of year Y."""
    out = np.full(nK, np.nan)
    if mode == "IS":
        d = P["d_pow"].reindex(K).values
        return d
    M = np.full((nK, 4), np.nan)
    for j in range(nK):
        mm = (YRS <= Y - 1) & VALID[:, j]
        if mm.sum() >= MIN_IS_MONTHS:
            M[j] = HP[mm, j, :].mean(0)
    ok = M[:, 0] > 0
    out[ok] = delta_pow(M[ok])
    return out


DAS = {mode: {Y: delta_asof(Y, mode) for Y in range(Y0, Y1 + 1)} for mode in ("expanding", "IS")}


def run_strategy(version: str, mode: str, scheme: str, permute: bool = False, invvol: bool = False, rng=None):
    Rv = RET[version]
    out_t, out_e, out_d, dates = [], [], [], []
    to_ub_d, to_ub_t, meta_prev, meta_to = [], [], None, []
    for Y in range(Y0, Y1 + 1):
        D = DAS[mode][Y].copy()
        univ = (pub.reindex(K).values <= Y - 1) & np.isfinite(D)
        tm = np.where(YRS == Y)[0]
        if univ.sum() < 10 or len(tm) == 0:
            continue
        ju = np.where(univ)[0]
        d = D[ju]
        if permute:
            d = rng.permutation(d)
        if scheme in ("tilt", "terc", "spread"):
            u = (stats.rankdata(d) - 1) / max(len(d) - 1, 1)          # 0 = lowest Delta
        elif scheme == "t_tilt":                                       # lower-order: in-sample strength
            u = 1 - (stats.rankdata(IS_T[ju]) - 1) / max(len(ju) - 1, 1)
        elif scheme == "fmom_tilt":                                     # lower-order: factor momentum
            past = np.nanmean(BV[(YRS == Y - 1)][:, ju], axis=0)
            past = np.where(np.isfinite(past), past, np.nanmedian(past))
            u = 1 - (stats.rankdata(past) - 1) / max(len(ju) - 1, 1)
        else:
            raise ValueError(scheme)
        if scheme in ("tilt", "t_tilt", "fmom_tilt"):
            wt = 2 * (1 - u)
        elif scheme == "terc":
            wt = (u <= 1 / 3 + 1e-12).astype(float)
        elif scheme == "spread":
            wt = (u <= 1 / 3 + 1e-12).astype(float) - (u >= 2 / 3 - 1e-12).astype(float)
        we = np.ones(len(ju))
        if invvol:
            past = BV[(YRS >= Y - 5) & (YRS <= Y - 1)][:, ju]
            sd = np.nanstd(past, axis=0)
            sd = np.where(np.isfinite(sd) & (sd > 0), sd, np.nanmedian(sd))
            wt, we = wt / sd, we / sd
        Rm = Rv[np.ix_(tm, ju)]
        av = np.isfinite(Rm)
        Rz = np.nan_to_num(Rm)

        def port(w):
            if scheme == "spread" and w is wt:
                wl, ws = np.clip(w, 0, None), np.clip(-w, 0, None)
                rl = (Rz * wl).sum(1) / np.maximum((av * wl).sum(1), 1e-12)
                rs = (Rz * ws).sum(1) / np.maximum((av * ws).sum(1), 1e-12)
                return rl - rs
            return (Rz * w).sum(1) / np.maximum((av * w).sum(1), 1e-12)
        rt, re = port(wt), port(we)
        out_t.extend(rt); out_e.extend(re); out_d.extend(rt - re); dates.extend(idx[tm])
        # approximate UPPER bound on underlying stock turnover (sum|dw| per month, $1/$1 LS legs):
        # an anomaly rebalanced every p months turns over at most 4/p per month.
        wtn = wt / np.abs(wt).sum() if scheme != "spread" else wt / (np.abs(wt).sum() / 2)
        wen = we / we.sum()
        tob = 4.0 / PP_RET[version][ju]
        to_ub_t.append(float((np.abs(wtn) * tob).sum()))
        to_ub_d.append(float((np.abs(wtn - wen) * tob).sum()) if scheme != "spread" else float((np.abs(wtn) * tob).sum()))
        full = np.zeros(nK); full[ju] = wtn
        if meta_prev is not None:
            meta_to.append(float(np.abs(full - meta_prev).sum()) / 12.0)
        meta_prev = full
    it = pd.DatetimeIndex(dates)
    return (pd.Series(out_t, index=it), pd.Series(out_e, index=it), pd.Series(out_d, index=it),
            float(np.mean(to_ub_t)), float(np.mean(to_ub_d)), float(np.mean(meta_to)) if meta_to else np.nan)


PERIODS = {"full_2000_2025": ("2000", "2025"), "validation_2005_2025": ("2005", "2025"),
           "2005_2014": ("2005", "2014"), "recent_2015_2025": ("2015", "2025")}
strat = {}
SERIES = {}
for version in ("base", "hold12"):
    lower = {}
    for sch in ("t_tilt", "fmom_tilt"):
        lt, le, ld, *_ = run_strategy(version, "expanding", sch)
        lower[sch] = ld
        count()
    for mode in ("expanding", "IS"):
        for sch in ("tilt", "terc", "spread"):
            rt, re, rd, to_t, to_d, meta = run_strategy(version, mode, sch)
            count()
            key = f"{version}|{mode}|{sch}"
            SERIES[key] = (rt, re, rd)
            res = {"turnover_ub_tilt_per_month": to_t, "turnover_ub_diff_per_month": to_d, "meta_turnover_per_month": meta}
            for pn, (a, b) in PERIODS.items():
                xt, xe, xd = rt.loc[a:b], re.loc[a:b], rd.loc[a:b]
                ext = pd.concat([le.loc[a:b].rename("EW")] + [lower[s].loc[a:b].rename(s) for s in lower], axis=1)
                res[pn] = {"tilt": sstats(xt), "ew": sstats(xe), "diff": sstats(xd),
                           "alpha_tilt_ff6": ff_alpha(xt), "alpha_ew_ff6": ff_alpha(xe), "alpha_diff_ff6": ff_alpha(xd),
                           "alpha_diff_ff6_str_core": core.factor_alpha(xd, "m"),
                           "alpha_diff_incremental": ff_alpha(xd, extra=ext),
                           "breakeven_bps_diff_lowerbound": float(xd.mean() / to_d * 1e4) if to_d > 0 else np.nan}
            strat[key] = res
            v, r_ = res["validation_2005_2025"], res["recent_2015_2025"]
            print(f"  {key:26s} VAL diff mean={v['diff']['mean_ann_pct']:+.2f}%/yr SR={v['diff']['sharpe']:+.2f} "
                  f"a={v['alpha_diff_ff6']['alpha_ann']*100:+.2f}% t={v['alpha_diff_ff6']['alpha_t']:+.2f} inc_t={v['alpha_diff_incremental']['alpha_t']:+.2f}"
                  f" | 15-25 a={r_['alpha_diff_ff6']['alpha_ann']*100:+.2f}% t={r_['alpha_diff_ff6']['alpha_t']:+.2f} | EW SR={v['ew']['sharpe']:.2f} tilt SR={v['tilt']['sharpe']:.2f}")
    strat[f"{version}|lower_order_baselines_diff"] = {s: {pn: {"diff": sstats(lower[s].loc[a:b]), "alpha_ff6": ff_alpha(lower[s].loc[a:b])}
                                                          for pn, (a, b) in PERIODS.items()} for s in lower}

# inverse-vol robustness of the primary tilt
rt, re, rd, to_t, to_d, meta = run_strategy("base", "expanding", "tilt", invvol=True); count()
strat["base|expanding|tilt|invvol"] = {pn: {"tilt": sstats(rt.loc[a:b]), "ew": sstats(re.loc[a:b]), "diff": sstats(rd.loc[a:b]),
                                            "alpha_diff_ff6": ff_alpha(rd.loc[a:b])} for pn, (a, b) in PERIODS.items()}

# random-Delta permutation placebo on the primary strategy (base, expanding, tilt), validation period
prim_key = "base|expanding|tilt"
act_t = strat[prim_key]["validation_2005_2025"]["alpha_diff_ff6"]["alpha_t"]
perm_t = []
prng = np.random.default_rng(7)
for b in range(300):
    _, _, rdp, *_ = run_strategy("base", "expanding", "tilt", permute=True, rng=prng)
    perm_t.append(ff_alpha(rdp.loc["2005":"2025"])["alpha_t"])
perm_t = np.array(perm_t)
placebo_perm = {"B": 300, "actual_alpha_t": act_t, "perm_mean": float(np.nanmean(perm_t)), "perm_sd": float(np.nanstd(perm_t)),
                "p_two_sided": float(np.mean(np.abs(perm_t) >= abs(act_t))), "perm_q05_q95": [float(np.nanpercentile(perm_t, 5)), float(np.nanpercentile(perm_t, 95))]}
print("PLACEBO(perm strategy)", placebo_perm)
hk = "hold12|expanding|tilt"
act_t12 = strat[hk]["validation_2005_2025"]["alpha_diff_ff6"]["alpha_t"]


# ============================================================================= STEP 4: Delta drift in calendar time
WINDOWS = [(1956, 1965), (1966, 1975), (1976, 1985), (1986, 1995), (1996, 2005), (2006, 2015), (2016, 2025)]


def window_members(a, b, min_valid=96):
    tm = (YRS >= a) & (YRS <= b)
    return np.where(VALID[tm].sum(0) >= min_valid)[0], tm


def ew_decay(js, tm, B=400, block=12):
    """EW portfolio of predictors js at each holding horizon over months tm; power-law & log-OLS Delta,
    circular block bootstrap CI over months."""
    sub = HP[tm][:, js, :]                       # (n, k, 4)
    sub = np.where(VALID[tm][:, js][:, :, None], sub, np.nan)   # same predictor set at every h
    with np.errstate(invalid="ignore"):
        ew = np.nanmean(sub, axis=1)             # EW across predictors available that month (n, 4)
    ew = ew[np.isfinite(ew).all(1)]
    m = ew.mean(0)
    d = float(delta_pow(m[None])[0])
    dl = float(delta_logols(m[None])[0])
    n = len(ew)
    bs = []
    for _ in range(B):
        st = RNG.integers(0, n, int(np.ceil(n / block)))
        ii = ((st[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]
        bs.append(ew[ii].mean(0))
    bs = np.array(bs)
    bd = delta_pow(bs)
    uv = bs[:, 0] / bs[:, 1]
    return {"n_pred": int(len(js)), "m_h_pct": [round(float(x) * 100, 4) for x in m], "delta_pow": d, "delta_logols": dl,
            "uv_ratio_m1_over_m3": float(m[0] / m[1]), "uv_ratio_ci90": [float(np.percentile(uv, 5)), float(np.percentile(uv, 95))],
            "ci90": [float(np.nanpercentile(bd, 5)), float(np.nanpercentile(bd, 95))], "boot_sd": float(np.nanstd(bd)),
            "rho12": float(m[3] / m[0]) if m[0] > 0 else np.nan, "_boot": bd}


drift = {"windows": [f"{a}-{b}" for a, b in WINDOWS], "all": [], "balanced": [], "price": [], "accounting": [],
         "median_individual_delta": [], "n_individual": []}
bal = None
for a, b in WINDOWS[1:]:
    js, _ = window_members(a, b)
    bal = set(js) if bal is None else bal & set(js)
bal = np.array(sorted(bal))
drift["balanced_n"] = int(len(bal))
boots = {}
for a, b in WINDOWS:
    js, tm = window_members(a, b)
    if len(js) < 5:
        for g in ("all", "balanced", "price", "accounting"):
            drift[g].append(None)
        drift["median_individual_delta"].append(None); drift["n_individual"].append(0)
        continue
    r_all = ew_decay(js, tm); boots[(a, "all")] = r_all.pop("_boot"); drift["all"].append(r_all)
    if (a, b) != WINDOWS[0]:
        r_b = ew_decay(bal, tm); boots[(a, "bal")] = r_b.pop("_boot"); drift["balanced"].append(r_b)
    else:
        drift["balanced"].append(None)
    for g, cname in (("price", "Price"), ("accounting", "Accounting")):
        jg = np.array([j for j in js if cat[K[j]] == cname])
        if len(jg) >= 5:
            rg = ew_decay(jg, tm, B=200); rg.pop("_boot"); drift[g].append(rg)
        else:
            drift[g].append(None)
    M = np.array([HP[tm & VALID[:, j], j, :].mean(0) for j in js])
    dd = delta_pow(M[M[:, 0] > 0])
    drift["median_individual_delta"].append(float(np.nanmedian(dd)))
    drift["n_individual"].append(int(np.isfinite(dd).sum()))
# trend test on balanced panel: Delta(2016-25) - Delta(1966-75) with bootstrap SD
try:
    b_first, b_last = boots[(1966, "bal")], boots[(2016, "bal")]
    diff = drift["balanced"][-1]["delta_pow"] - drift["balanced"][1]["delta_pow"]
    sd = float(np.sqrt(np.nanvar(b_first) + np.nanvar(b_last)))
    drift["balanced_last_minus_first"] = {"diff": float(diff), "z": float(diff / sd) if sd > 0 else np.nan}
    # linear trend across balanced windows (weighted by 1/boot var)
    xs = np.array([i for i in range(1, len(WINDOWS))], float)
    ds = np.array([drift["balanced"][i]["delta_pow"] for i in range(1, len(WINDOWS))])
    ws = np.array([1 / max(drift["balanced"][i]["boot_sd"], 1e-6) ** 2 for i in range(1, len(WINDOWS))])
    wls = sm.WLS(ds, sm.add_constant(xs), weights=ws).fit()
    drift["balanced_wls_trend_per_decade"] = {"slope": float(wls.params[1]), "t": float(wls.tvalues[1])}
except Exception as e:  # noqa: BLE001
    drift["balanced_trend_error"] = str(e)

# paired IS vs post-publication Delta (event time)
pq2 = P[P.q_basic & (P.n_post_h >= 60) & P.d_post.notna()]
pair = {"n": int(len(pq2)), "median_d_IS": float(pq2.d_pow.median()), "median_d_post": float(pq2.d_post.median()),
        "median_change": float((pq2.d_post - pq2.d_pow).median()),
        "wilcoxon_p": float(stats.wilcoxon(pq2.d_post - pq2.d_pow)[1]),
        "frac_post_censored_upper": float((pq2.d_post >= DGRID[-1] - 1e-9).mean()),
        "frac_post_m1_le0": float((pq2.mp1 <= 0).mean()),
        "EW_IS_curve_pct": [round(float(x) * 100, 4) for x in pq2[["m1", "m3", "m6", "m12"]].mean()],
        "EW_post_curve_pct": [round(float(x) * 100, 4) for x in pq2[["mp1", "mp3", "mp6", "mp12"]].mean()]}
pair["EW_IS_delta"] = float(delta_pow(np.array(pair["EW_IS_curve_pct"])[None])[0])
pair["EW_post_delta"] = float(delta_pow(np.array(pair["EW_post_curve_pct"])[None])[0])
drift["paired_IS_vs_post"] = pair
print("DRIFT all:", [None if x is None else round(x["delta_pow"], 3) for x in drift["all"]])
print("DRIFT balanced:", [None if x is None else round(x["delta_pow"], 3) for x in drift["balanced"]], drift.get("balanced_wls_trend_per_decade"))
print("PAIRED", pair)


# ============================================================================= figures
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
qd = P[P.q_basic].copy()
qd["terc"] = pd.qcut(qd.d_pow.rank(method="first"), 3, labels=["low $\\Delta$ (relevant)", "mid", "high $\\Delta$ (irrelevant)"])
for lab, g in qd.groupby("terc", observed=True):
    curve = g[["m1", "m3", "m6", "m12"]].mean().values
    ax[0].plot(HS, curve / curve[0], "o-", label=f"{lab} (n={len(g)}, med $\\Delta$={g.d_pow.median():.2f})")
hh = np.linspace(1, 12, 50)
for dd_ in (0.0, 0.25, 0.5, 1.0):
    ax[0].plot(hh, hh ** -dd_, ":", color="grey", lw=0.8)
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xticks(HS); ax[0].set_xticklabels(HS)
ax[0].set_xlabel("holding period h (months)"); ax[0].set_ylabel("m(h)/m(1), in-sample"); ax[0].legend(fontsize=7)
ax[0].set_title("Coarse-grained propagator by $\\Delta$ tercile\n(dotted: $h^{-\\Delta}$, $\\Delta$=0,.25,.5,1)")
ax[1].hist(qd.d_pow.clip(-1, 2.5), bins=40, color="C0")
ax[1].axvline(qd.d_pow.median(), color="k", ls="--")
ax[1].set_xlabel("$\\Delta_k$ (power-law fit, in-sample; clipped to [-1, 2.5])"); ax[1].set_title("Distribution of scaling exponents")
c = np.where(S.pp <= 1, "C3", "C0")
ax[2].scatter(S.d_pow.rank(pct=True), winsor(S.ret), c=c, s=14, alpha=0.7)
ax[2].axhline(1, color="grey", lw=0.6); ax[2].axhline(S.base_post.mean() / S.base_is.mean(), color="k", ls="--", lw=0.8)
ax[2].set_xlabel("$\\Delta$ percentile rank (in-sample)"); ax[2].set_ylabel("post-pub / in-sample mean (winsorised)")
ax[2].set_title("Retention vs relevance (red: monthly-rebalanced originals)")
plt.tight_layout(); plt.savefig(core.RESULTS / "fig_R2_decay_retention.png", dpi=120); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
for key, lab in ((prim_key, "base"), (hk, "hold-12")):
    rt, re, rd = SERIES[key]
    ax[0].plot((1 + rt.loc["2005":]).cumprod(), label=f"low-$\\Delta$ tilt ({lab})")
    ax[0].plot((1 + re.loc["2005":]).cumprod(), ls="--", label=f"EW published ({lab})")
    ax[1].plot(rd.loc["2005":].cumsum(), label=f"tilt - EW ({lab})")
ax[0].set_yscale("log"); ax[0].legend(fontsize=8); ax[0].set_title("Published-anomaly portfolios, 2005-2025")
ax[1].axhline(0, color="grey", lw=0.6); ax[1].legend(fontsize=8); ax[1].set_title("Cumulative (sum) tilt minus EW")
plt.tight_layout(); plt.savefig(core.RESULTS / "fig_R2_strategy.png", dpi=120); plt.close()

fig, ax = plt.subplots(figsize=(8, 4.5))
xs = np.arange(len(WINDOWS))
for g, mk in (("all", "o-"), ("balanced", "s-"), ("price", "^--"), ("accounting", "v--")):
    vals = [np.nan if v is None else v["delta_pow"] for v in drift[g]]
    lo = [np.nan if v is None else v.get("ci90", [np.nan, np.nan])[0] for v in drift[g]]
    hi = [np.nan if v is None else v.get("ci90", [np.nan, np.nan])[1] for v in drift[g]]
    ax.plot(xs + {"all": -0.09, "balanced": -0.03, "price": 0.03, "accounting": 0.09}[g], vals, mk, label=g)
    if g in ("all", "balanced"):
        ax.vlines(xs + {"all": -0.09, "balanced": -0.03}[g], lo, hi, alpha=0.4)
ax.set_xticks(xs); ax.set_xticklabels(drift["windows"], rotation=20)
ax.set_ylabel("$\\Delta$ of EW anomaly portfolio (90% CI)"); ax.axhline(0, color="grey", lw=0.6)
ax.set_title("Running decay exponent of the anomaly zoo in calendar time"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(core.RESULTS / "fig_R2_delta_drift.png", dpi=120); plt.close()


# ============================================================================= save
P_out = P.drop(columns=[c for c in P.columns if c.startswith(("mo", "me")) and c[2:].isdigit()])
P_out.to_csv(core.RESULTS / f"{NAME}_predictors.csv")
out = {
    "id": "R2", "name": NAME, "runtime_sec": round(time.time() - T0, 1),
    "settings": {"HS": HS.tolist(), "delta_grid": [float(DGRID[0]), float(DGRID[-1])], "min_is_months": MIN_IS_MONTHS,
                 "min_post_months": MIN_POST_MONTHS, "t_min_retention_sample": T_MIN, "winsor": WINS,
                 "post_publication": "calendar years > SignalDoc Year", "in_sample": "SampleStartYear..SampleEndYear",
                 "strategy": "each Jan Y in 2000..2025: published (Year<=Y-1) anomalies, Delta on data through Dec Y-1; "
                             "tilt w ∝ 2(1-u), u = Delta pct rank; terc = lowest-Delta third EW; spread = low third - high third",
                 "factor_model": "FF5+UMD (custom), plus core.factor_alpha (FF5+UMD+STR)"},
    "n_variants_tried": N_VARIANTS + 2,  # +2 simulation-placebo designs
    "step1_delta": delta_summary,
    "step2_retention": reg,
    "placebo_simulation_mechanical": placebo_sim,
    "placebo_simulation_by_group": {"monthly_base": placebo_sim_monthly, "slow_base": placebo_sim_slow},
    "step3_strategy": strat,
    "placebo_permutation_strategy": placebo_perm,
    "step4_drift": drift,
}
core.save_json(out, NAME)
print(f"saved results/{NAME}.json  n_variants={out['n_variants_tried']}  runtime={time.time() - T0:.0f}s")
