"""P1_pubdecay: McLean-Pontiff publication decay on the 212 OSAP long-short anomalies.

Periods per signal k (calendar years, OSAP signaldoc):
  pre-sample   year <  SampleStartYear                      (Linnainmaa-Roberts back-cast; variant only)
  in-sample    SampleStartYear <= year <= SampleEndYear      (omitted category)
  post-sample  SampleEndYear   <  year <= Year               (out-of-sample, pre-publication; Year = publication year)
  post-pub     year > Year
Regressions: monthly LS return on the PS / PP dummies with signal fixed effects (within transformation), SEs
clustered by calendar month.  Variants: two-way FE (signal + month, alternating projections), returns scaled by
the signal's in-sample mean (signals with in-sample t >= 2), publication-cohort interactions (pub >= 2000),
pre-sample dummy, publication-decade cohorts.
Event time: e = year - Year in -10..25; profile(e) = sum_{k,t in e} r_kt / sum_{k,t in e} mu_IS,k (ratio of sums
over the same signal-months, robust to small mu_IS); 95% CI from a moving-block bootstrap of calendar months
(blocks of 6, all signals of a drawn month kept together).  Exponential with floor fitted to post-publication
years e = 1..25:  f(e) = F + (A - F) 2^(-(e-1)/HL), weighted by signal-months, grid over HL (0.05..400 yrs).
"""
from __future__ import annotations

import time

import P1_lib as L  # sets thread env vars first
import numpy as np
import pandas as pd
import statsmodels.api as sm

T0 = time.time()
NAME = "P1_pubdecay"
RNG = np.random.default_rng(20270101)
B = 2000
BLOCK = 6
EMIN, EMAX = -10, 25
N_VARIANTS = 0


def count(n=1):
    global N_VARIANTS
    N_VARIANTS += n


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


# ----------------------------------------------------------------------------- data
R = L.load_panel("osap_ls_m")
doc = L.load_doc().loc[R.columns]
long = R.stack().dropna().rename("r").reset_index()      # pandas 3: stack keeps NaN
long.columns = ["date", "sig", "r"]
long["year"] = long["date"].dt.year
for c_src, c_dst in (("Year", "pub"), ("SampleStartYear", "ss"), ("SampleEndYear", "se")):
    long[c_dst] = long["sig"].map(doc[c_src]).astype(int)
long["pre"] = (long["year"] < long["ss"]).astype(float)
long["is"] = ((long["year"] >= long["ss"]) & (long["year"] <= long["se"])).astype(float)
long["ps"] = ((long["year"] > long["se"]) & (long["year"] <= long["pub"])).astype(float)
long["pp"] = (long["year"] > long["pub"]).astype(float)
long["e"] = long["year"] - long["pub"]
long["g2000"] = (long["pub"] >= 2000).astype(float)
long["rbp"] = long["r"] * 1e4

isd = long[long["is"] == 1].groupby("sig")["r"].agg(["mean", "std", "count"])
isd["t"] = isd["mean"] / isd["std"] * np.sqrt(isd["count"])
long["mu_is"] = long["sig"].map(isd["mean"])
long["t_is"] = long["sig"].map(isd["t"])
log(f"panel {len(long):,} signal-months, {long.sig.nunique()} signals; in-sample t>=2: {(isd['t'] >= 2).sum()}")

month_codes_all = pd.factorize(long["date"])[0]
sig_codes_all = pd.factorize(long["sig"])[0]


# ----------------------------------------------------------------------------- regression helpers
def demean_groups(X: np.ndarray, groups: list[np.ndarray], iters: int = 200, tol: float = 1e-10) -> np.ndarray:
    """Within transformation for one or more sets of fixed effects (alternating projections)."""
    X = X.astype(np.float64).copy()
    for _ in range(iters if len(groups) > 1 else 1):
        delta = 0.0
        for g in groups:
            cnt = np.bincount(g)
            for j in range(X.shape[1]):
                m = np.bincount(g, weights=X[:, j]) / np.maximum(cnt, 1)
                adj = m[g]
                X[:, j] -= adj
                delta = max(delta, float(np.abs(adj).max()))
        if delta < tol:
            break
    return X


def fe_reg(df: pd.DataFrame, y: str, xs: list[str], twoway: bool = False) -> dict:
    count()
    sig = pd.factorize(df["sig"])[0]
    mon = pd.factorize(df["date"])[0]
    Z = df[[y] + xs].to_numpy(dtype=np.float64)
    groups = [sig, mon] if twoway else [sig]
    Zd = demean_groups(Z, groups)
    m = sm.OLS(Zd[:, 0], Zd[:, 1:]).fit(cov_type="cluster", cov_kwds={"groups": mon})
    out = {"n_obs": int(len(df)), "n_signals": int(df["sig"].nunique()), "n_months": int(df["date"].nunique()),
           "fe": "signal+month" if twoway else "signal", "se": "clustered by month"}
    for i, x in enumerate(xs):
        out[x] = {"coef": float(m.params[i]), "se": float(m.bse[i]), "t": float(m.tvalues[i])}
    return out


def add_rel(res: dict, base: float, keys=("ps", "pp")) -> dict:
    """Express coefficients as a fraction of the pooled in-sample mean."""
    for k in keys:
        if k in res:
            res[k]["frac_of_is_mean"] = res[k]["coef"] / base
            res[k]["frac_ci"] = [(res[k]["coef"] - 1.96 * res[k]["se"]) / base,
                                 (res[k]["coef"] + 1.96 * res[k]["se"]) / base]
    return res


# ----------------------------------------------------------------------------- 1. pooled regressions
main = long[long["pre"] == 0].copy()           # McLean-Pontiff sample: from SampleStartYear on
is_mean_bp = float(main.loc[main["is"] == 1, "rbp"].mean())
sig_level_is = float(isd["mean"].mean() * 1e4)
means = {p: {"pooled_bp": float(main.loc[main[p] == 1, "rbp"].mean()),
             "n_obs": int((main[p] == 1).sum())} for p in ("is", "ps", "pp")}
means["pre"] = {"pooled_bp": float(long.loc[long["pre"] == 1, "rbp"].mean()), "n_obs": int((long["pre"] == 1).sum())}
log("pooled means (bp/mo):", {k: round(v["pooled_bp"], 1) for k, v in means.items()})

reg = {}
reg["raw_all_signalFE"] = add_rel(fe_reg(main, "rbp", ["ps", "pp"]), is_mean_bp)
reg["raw_all_twowayFE"] = add_rel(fe_reg(main, "rbp", ["ps", "pp"], twoway=True), is_mean_bp)
good = main[(main["t_is"] >= 2) & (main["mu_is"] > 0)].copy()
good_is_bp = float(good.loc[good["is"] == 1, "rbp"].mean())
reg["raw_tIS2_signalFE"] = add_rel(fe_reg(good, "rbp", ["ps", "pp"]), good_is_bp)
good["rsc"] = good["r"] / good["mu_is"]
reg["scaled_tIS2_signalFE"] = fe_reg(good, "rsc", ["ps", "pp"])
reg["scaled_tIS2_twowayFE"] = fe_reg(good, "rsc", ["ps", "pp"], twoway=True)
for k in ("scaled_tIS2_signalFE", "scaled_tIS2_twowayFE"):
    for x in ("ps", "pp"):
        reg[k][x]["frac_of_is_mean"] = reg[k][x]["coef"]
        reg[k][x]["frac_ci"] = [reg[k][x]["coef"] - 1.96 * reg[k][x]["se"], reg[k][x]["coef"] + 1.96 * reg[k][x]["se"]]
# pre-sample dummy (all months)
allm = long.copy()
reg["raw_all_with_presample"] = add_rel(fe_reg(allm, "rbp", ["pre", "ps", "pp"]), is_mean_bp, keys=("pre", "ps", "pp"))
# cohort interactions
for df_, nm, yv in ((main, "raw_all", "rbp"), (good, "scaled_tIS2", "rsc")):
    d2 = df_.copy()
    d2["ps_x_g2000"] = d2["ps"] * d2["g2000"]
    d2["pp_x_g2000"] = d2["pp"] * d2["g2000"]
    for tw in (False, True):
        r_ = fe_reg(d2, yv, ["ps", "pp", "ps_x_g2000", "pp_x_g2000"], twoway=tw)
        reg[f"{nm}_cohort2000_{'twowayFE' if tw else 'signalFE'}"] = r_
# separate cohorts
cohorts = {"pub_pre2000": (1900, 1999), "pub_2000_later": (2000, 2100),
           "pub_1973_1995": (1900, 1995), "pub_1996_2003": (1996, 2003), "pub_2004_2008": (2004, 2008),
           "pub_2009_2016": (2009, 2100)}
coh = {}
for nm, (a, b) in cohorts.items():
    sub = main[(main["pub"] >= a) & (main["pub"] <= b)]
    subg = good[(good["pub"] >= a) & (good["pub"] <= b)]
    base_bp = float(sub.loc[sub["is"] == 1, "rbp"].mean())
    coh[nm] = {"n_signals": int(sub["sig"].nunique()), "is_mean_bp": base_bp,
               "raw": add_rel(fe_reg(sub, "rbp", ["ps", "pp"]), base_bp),
               "scaled_tIS2": fe_reg(subg, "rsc", ["ps", "pp"]),
               "mean_post_pub_years": float(sub.loc[sub["pp"] == 1].groupby("sig")["e"].max().mean())}
reg["cohorts"] = coh
log("regressions done:", {k: (round(v["pp"]["coef"], 3), round(v["pp"]["t"], 2)) for k, v in reg.items()
                          if isinstance(v, dict) and "pp" in v})

# ----------------------------------------------------------------------------- 2. event-time profile
dates = R.index
T = len(dates)
date_pos = pd.Series(np.arange(T), index=dates)
ev = main[(main["e"] >= EMIN) & (main["e"] <= EMAX)].copy()
ev["ti"] = ev["date"].map(date_pos).to_numpy()
ev["ei"] = (ev["e"] - EMIN).to_numpy()
NE = EMAX - EMIN + 1
E_AX = np.arange(EMIN, EMAX + 1)


def ev_arrays(df: pd.DataFrame):
    num = np.zeros((T, NE))
    den = np.zeros((T, NE))
    cnt = np.zeros((T, NE))
    np.add.at(num, (df["ti"].to_numpy(), df["ei"].to_numpy()), df["r"].to_numpy())
    np.add.at(den, (df["ti"].to_numpy(), df["ei"].to_numpy()), df["mu_is"].to_numpy())
    np.add.at(cnt, (df["ti"].to_numpy(), df["ei"].to_numpy()), 1.0)
    return num, den, cnt


groups = {"all": ev, "pub_pre2000": ev[ev["pub"] < 2000], "pub_2000_later": ev[ev["pub"] >= 2000],
          "all_tIS2": ev[(ev["t_is"] >= 2) & (ev["mu_is"] > 0)]}
idx = L.mbb_idx(T, BLOCK, B, RNG)
C = np.zeros((B, T))
np.add.at(C, (np.repeat(np.arange(B), T), idx.ravel()), 1.0)    # times each calendar month is drawn

post_mask = E_AX >= 1
xe = E_AX[post_mask].astype(float)
prof, fits, boot_fit = {}, {}, {}
for g, df in groups.items():
    num, den, cnt = ev_arrays(df)
    count()
    p = num.sum(0) / den.sum(0)
    pb = (C @ num) / (C @ den)                                   # B x NE
    lo, hi = np.nanpercentile(pb, [2.5, 97.5], axis=0)
    n_sig = df.groupby("ei")["sig"].nunique().reindex(range(NE)).fillna(0).to_numpy()
    prof[g] = {"e": E_AX, "ratio_to_is_mean": p, "lo": lo, "hi": hi, "n_signal_months": cnt.sum(0),
               "n_signals": n_sig,
               "mean_bp": num.sum(0) / np.maximum(cnt.sum(0), 1) * 1e4}
    # exponential with floor on post-publication years (weights = signal-months)
    w = cnt.sum(0)[post_mask]
    okm = w > 0
    A0, F0, HL0 = L.expfit_grid(xe[okm], p[post_mask][okm][None, :], w[okm])
    Ab, Fb, HLb = L.expfit_grid(xe[okm], pb[:, post_mask][:, okm], w[okm])
    count()
    boot_fit[g] = (Ab, Fb, HLb)
    fits[g] = {"A_level_e1": float(A0[0]), "floor": float(F0[0]), "half_life_years": float(HL0[0]),
               "A_ci": np.nanpercentile(Ab, [2.5, 97.5]), "floor_ci": np.nanpercentile(Fb, [2.5, 97.5]),
               "half_life_ci": np.nanpercentile(HLb, [2.5, 97.5]),
               "half_life_median_boot": float(np.median(HLb)),
               "frac_boot_at_grid_bounds": float(np.mean((HLb <= L.HL_GRID[0] * 1.0001) | (HLb >= L.HL_GRID[-1] * 0.9999))),
               "e_range": [int(xe[okm].min()), int(xe[okm].max())],
               "avg_ratio_e1_5": float(num.sum(0)[(E_AX >= 1) & (E_AX <= 5)].sum() / den.sum(0)[(E_AX >= 1) & (E_AX <= 5)].sum()),
               "avg_ratio_e6_15": float(num.sum(0)[(E_AX >= 6) & (E_AX <= 15)].sum() / den.sum(0)[(E_AX >= 6) & (E_AX <= 15)].sum()),
               "avg_ratio_e16_25": float(num.sum(0)[(E_AX >= 16) & (E_AX <= 25)].sum() / max(den.sum(0)[(E_AX >= 16) & (E_AX <= 25)].sum(), 1e-12)),
               "avg_ratio_pre_e_m10_m5": float(num.sum(0)[(E_AX >= -10) & (E_AX <= -5)].sum() / den.sum(0)[(E_AX >= -10) & (E_AX <= -5)].sum()),
               "avg_ratio_e_m4_0": float(num.sum(0)[(E_AX >= -4) & (E_AX <= 0)].sum() / den.sum(0)[(E_AX >= -4) & (E_AX <= 0)].sum())}
    # same windows, bootstrap CI
    for lab, (a, b) in {"e1_5": (1, 5), "e6_15": (6, 15), "e16_25": (16, 25)}.items():
        mk = (E_AX >= a) & (E_AX <= b)
        rb = (C @ num[:, mk]).sum(1) / np.maximum((C @ den[:, mk]).sum(1), 1e-12)
        fits[g][f"avg_ratio_{lab}_ci"] = np.nanpercentile(rb, [2.5, 97.5])
    log(f"profile {g}: A={A0[0]:.2f} F={F0[0]:.2f} HL={HL0[0]:.1f}y  e1-5 {fits[g]['avg_ratio_e1_5']:.2f} "
        f"e6-15 {fits[g]['avg_ratio_e6_15']:.2f} e16-25 {fits[g]['avg_ratio_e16_25']:.2f}")

# paired cohort comparison (same calendar-month draws)
A1, F1, H1 = boot_fit["pub_pre2000"]
A2, F2, H2 = boot_fit["pub_2000_later"]
cmp_ = {"half_life_diff_2000later_minus_pre2000": {
            "point": fits["pub_2000_later"]["half_life_years"] - fits["pub_pre2000"]["half_life_years"],
            "ci": np.nanpercentile(H2 - H1, [2.5, 97.5]), "p_boot_later_faster": float(np.mean(H2 < H1))},
        "floor_diff_2000later_minus_pre2000": {
            "point": fits["pub_2000_later"]["floor"] - fits["pub_pre2000"]["floor"],
            "ci": np.nanpercentile(F2 - F1, [2.5, 97.5])},
        "A_diff_2000later_minus_pre2000": {
            "point": fits["pub_2000_later"]["A_level_e1"] - fits["pub_pre2000"]["A_level_e1"],
            "ci": np.nanpercentile(A2 - A1, [2.5, 97.5])}}
count(3)
# paired difference of the average post-publication ratio over years 1-5 and 6-15 (model-free speed measure)
for lab, (a, b) in {"e1_5": (1, 5), "e6_15": (6, 15)}.items():
    mk = (E_AX >= a) & (E_AX <= b)
    rr = {}
    for g in ("pub_pre2000", "pub_2000_later"):
        num, den, cnt = ev_arrays(groups[g])
        rr[g] = ((C @ num[:, mk]).sum(1) / np.maximum((C @ den[:, mk]).sum(1), 1e-12),
                 num[:, mk].sum() / den[:, mk].sum())
    cmp_[f"avg_ratio_{lab}_diff_2000later_minus_pre2000"] = {
        "point": float(rr["pub_2000_later"][1] - rr["pub_pre2000"][1]),
        "ci": np.nanpercentile(rr["pub_2000_later"][0] - rr["pub_pre2000"][0], [2.5, 97.5])}
    count()

# ----------------------------------------------------------------------------- 2b. time since END of sample
# s = year - SampleEndYear (s >= 1 out-of-sample).  Anchored decay f(s) = F + (1 - F) 2^(-s/HL): starts at the
# in-sample level (1) at s = 0, two parameters (floor F, half-life HL), far better identified than the free fit.
SMIN, SMAX = -10, 30
evs = main.copy()
evs["s"] = (evs["year"] - evs["se"]).clip(upper=SMAX)
evs = evs[evs["s"] >= SMIN]
evs["ti"] = evs["date"].map(date_pos).to_numpy()
evs["si"] = (evs["s"] - SMIN).to_numpy()
NS = SMAX - SMIN + 1
S_AX = np.arange(SMIN, SMAX + 1)


def s_arrays(df):
    num = np.zeros((T, NS)); den = np.zeros((T, NS)); cnt = np.zeros((T, NS))
    np.add.at(num, (df["ti"].to_numpy(), df["si"].to_numpy()), df["r"].to_numpy())
    np.add.at(den, (df["ti"].to_numpy(), df["si"].to_numpy()), df["mu_is"].to_numpy())
    np.add.at(cnt, (df["ti"].to_numpy(), df["si"].to_numpy()), 1.0)
    return num, den, cnt


sgroups = {"all": evs, "pub_pre2000": evs[evs["pub"] < 2000], "pub_2000_later": evs[evs["pub"] >= 2000]}
s_prof, s_fit, s_boot = {}, {}, {}
oos = S_AX >= 1
for g, df in sgroups.items():
    num, den, cnt = s_arrays(df)
    p = num.sum(0) / den.sum(0)
    pb = (C @ num) / (C @ den)
    lo, hi = np.nanpercentile(pb, [2.5, 97.5], axis=0)
    s_prof[g] = {"s_years_since_sample_end": S_AX, "ratio_to_is_mean": p, "lo": lo, "hi": hi,
                 "n_signal_months": cnt.sum(0), "note": "s = 30 pools s >= 30"}
    w = cnt.sum(0)[oos]
    okm = w > 0
    F0, HL0 = L.expfit_anchored(S_AX[oos][okm].astype(float), p[oos][okm][None, :], w[okm])
    pbo = pb[:, oos][:, okm]
    good_rows = np.isfinite(pbo).all(axis=1)
    Fb, HLb = L.expfit_anchored(S_AX[oos][okm].astype(float), pbo[good_rows], w[okm])
    s_boot[g] = (Fb, HLb, good_rows)
    count()
    pub_lag = float((df.groupby("sig")["pub"].first() - df.groupby("sig")["se"].first()).mean())
    s_fit[g] = {"floor": float(F0[0]), "half_life_years": float(HL0[0]),
                "floor_ci": np.percentile(Fb, [2.5, 97.5]), "half_life_ci": np.percentile(HLb, [2.5, 97.5]),
                "half_life_median_boot": float(np.median(HLb)),
                "frac_boot_at_grid_bounds": float(np.mean((HLb <= L.HL_GRID[0] * 1.0001) | (HLb >= L.HL_GRID[-1] * 0.9999))),
                "mean_years_sample_end_to_publication": pub_lag,
                "model": "ratio(s) = F + (1 - F) * 2^(-s/HL), s = years since end of original sample (1..30)"}
    log(f"anchored fit {g}: F={F0[0]:.2f} {np.round(s_fit[g]['floor_ci'], 2)} HL={HL0[0]:.2f}y "
        f"{np.round(s_fit[g]['half_life_ci'], 2)}")
# paired cohort comparison on the anchored fit (same month draws; rows valid in both)
F1, H1, g1 = s_boot["pub_pre2000"]
F2, H2, g2 = s_boot["pub_2000_later"]
both = g1 & g2
F1f = np.full(B, np.nan); F1f[g1] = F1
F2f = np.full(B, np.nan); F2f[g2] = F2
H1f = np.full(B, np.nan); H1f[g1] = H1
H2f = np.full(B, np.nan); H2f[g2] = H2
cmp_["anchored_half_life_diff_2000later_minus_pre2000"] = {
    "point": s_fit["pub_2000_later"]["half_life_years"] - s_fit["pub_pre2000"]["half_life_years"],
    "ci": np.nanpercentile((H2f - H1f)[both], [2.5, 97.5]), "p_boot_later_faster": float(np.mean((H2f < H1f)[both]))}
cmp_["anchored_floor_diff_2000later_minus_pre2000"] = {
    "point": s_fit["pub_2000_later"]["floor"] - s_fit["pub_pre2000"]["floor"],
    "ci": np.nanpercentile((F2f - F1f)[both], [2.5, 97.5])}
count(2)

# two-way FE event profile (signal + calendar-month FE): removes the common calendar-time decline of anomaly
# returns, so the s-dummies measure decay relative to other anomalies in the same month.
tw = main.copy()
tw["s"] = (tw["year"] - tw["se"]).clip(upper=SMAX)
dcols = []
for s in range(1, SMAX + 1):
    c = f"s{s}"
    tw[c] = (tw["s"] == s).astype(float)
    dcols.append(c)
tw_res = {}
for lab, sub in {"all": tw, "pub_pre2000": tw[tw["pub"] < 2000], "pub_2000_later": tw[tw["pub"] >= 2000]}.items():
    cols = [c for c in dcols if sub[c].sum() > 0]
    rr = fe_reg(sub, "rbp", cols, twoway=True)
    base_bp = float(sub.loc[sub["is"] == 1, "rbp"].mean())
    coef = np.array([rr[c]["coef"] for c in cols])
    se = np.array([rr[c]["se"] for c in cols])
    ss = np.array([int(c[1:]) for c in cols], dtype=float)
    ratio = 1 + coef / base_bp
    nobs = np.array([sub[c].sum() for c in cols])
    F0, HL0 = L.expfit_anchored(ss, ratio[None, :], nobs)
    tw_res[lab] = {"s": ss, "ratio_to_is_mean": ratio, "lo": 1 + (coef - 1.96 * se) / base_bp,
                   "hi": 1 + (coef + 1.96 * se) / base_bp, "is_mean_bp": base_bp,
                   "anchored_fit": {"floor": float(F0[0]), "half_life_years": float(HL0[0])},
                   "avg_ratio_s1_5": float(np.average(ratio[(ss >= 1) & (ss <= 5)], weights=nobs[(ss >= 1) & (ss <= 5)])),
                   "avg_ratio_s6_15": float(np.average(ratio[(ss >= 6) & (ss <= 15)], weights=nobs[(ss >= 6) & (ss <= 15)]))}
    log(f"two-way FE s-profile {lab}: F={F0[0]:.2f} HL={HL0[0]:.2f}y s1-5 {tw_res[lab]['avg_ratio_s1_5']:.2f} "
        f"s6-15 {tw_res[lab]['avg_ratio_s6_15']:.2f}")

# monthly event-time version for the first 5 post-publication years (finer look at the drop)
evm = main.copy()
evm["m_since"] = (evm["date"].dt.year - (evm["pub"] + 1)) * 12 + evm["date"].dt.month - 1   # 0 = Jan of pub+1
sel = (evm["m_since"] >= -60) & (evm["m_since"] < 120)
mm = evm[sel].groupby("m_since").agg(num=("r", "sum"), den=("mu_is", "sum"), n=("r", "size"))
mm["ratio"] = mm["num"] / mm["den"]
mm_q = mm.groupby(mm.index // 6).agg(num=("num", "sum"), den=("den", "sum"), n=("n", "sum"))
semi = {"half_year_since_pub_start": (mm_q.index * 6).tolist(), "ratio": (mm_q["num"] / mm_q["den"]).to_numpy(),
        "n_signal_months": mm_q["n"].to_numpy()}

out = {
    "description": __doc__,
    "n_variants": N_VARIANTS,
    "sample": {"n_signals": int(R.shape[1]), "n_signal_months_from_sample_start": int(len(main)),
               "n_signal_months_all": int(len(long)), "in_sample_t_ge_2": int((isd["t"] >= 2).sum()),
               "pub_year_range": [int(doc["Year"].min()), int(doc["Year"].max())],
               "n_pub_pre2000": int((doc["Year"] < 2000).sum()), "n_pub_2000_later": int((doc["Year"] >= 2000).sum()),
               "returns_signed": "OSAP long-short returns are already signed (98.6% of in-sample means > 0)"},
    "period_means_bp_per_month": means,
    "is_mean_bp_pooled": is_mean_bp, "is_mean_bp_signal_avg": sig_level_is,
    "regressions": reg,
    "event_time_years": prof,
    "event_time_half_years_months_since_pub": semi,
    "exp_fit_post_publication": fits,
    "exp_fit_note": ("free 3-parameter fit on post-publication years is weakly identified (bootstrap half-life CIs hit "
                     "the 0.05-400 yr grid bounds); the anchored 2-parameter fit in years since the end of the "
                     "original sample (event_time_since_sample_end) is the preferred decay estimate"),
    "event_time_since_sample_end": s_prof,
    "anchored_fit_since_sample_end": s_fit,
    "twoway_fe_profile_since_sample_end": tw_res,
    "cohort_comparison": cmp_,
    "bootstrap": {"B": B, "block_months": BLOCK, "unit": "calendar months (all signals of a month kept together)"},
    "runtime_s": time.time() - T0,
}
p = L.save(out, NAME)
log("saved", p, "n_variants", N_VARIANTS)
