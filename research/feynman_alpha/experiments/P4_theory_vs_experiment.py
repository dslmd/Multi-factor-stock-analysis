#!/usr/bin/env python3
"""P4_theory_vs_experiment: does one (S_loc, tau) per data set explain the local-alpha persistence surface IC(W, h)?

Inputs (read only): results/P1_*.json, P2_*.json, P3_*.json and the verifiers P1V/P2V/P3V_verify.json; the P1 panels
(data/clean/osap_ls_m, jkp_m) and the P2 strategy library (data/cache_P2) to rebuild the realized surfaces per
formation month (needed for block-bootstrap standard errors; the rebuild is checked against the P1/P2 JSON).

(A) Parameters.  P3's acf_M1t fit per data set x era: lag-1 term theta1, persistent AR(1) amplitude A and lifetime tau
    (S_loc = sqrt(P A / (1 - A))), the noise-corrected dispersion of static Sharpe ratios (S0), commonality.  P3V
    corrections: REML fits, the common-tau fit (same tau in all eras) and LR p-values for A = 0.
(B) Theory.  Standardised returns z_it = m_i + mu_it + e_it with gamma(k) = theta1 1{k=1} + sum_c A_c exp(-k/tau_c)
    (+ A_y 1{k = 12, 24, ...} in the fitted models).  Cross-sectional Pearson IC of the trailing-W mean with the target
    period(s) h:
        IC_P = [s^2 + C(W,h)] / sqrt{[s^2 + V(W)] [s^2 + V_y]},   s^2 = (static Sharpe sd)^2 / P,
        C(W,h) = (1/(W t_w)) sum_{a<W} sum_{b in target} gamma(a+b),   V(W) = [W g0 + 2 sum_{k<W} (W-k) gamma(k)] / W^2,
    optionally with commonality (gamma(k>0) x (1 - kappa), g0 = 1 - rho_c).  Rank IC = (6/pi) asin(IC_P / 2).
    P1: monthly base, W months, target month t+h.  P2: daily base, W trading days, target = month h (21 days).
(C) Realized vs predicted: tables and residuals by (window group x horizon bucket) with moving-block-bootstrap SEs
    (6-month blocks over formation months) and a joint Wald test.  P1 predictors: trailing mean (raw target, as in P1),
    t-stat (raw target, as in P1) and 'tstat_zt' = t-stat predictor with target r(t+h) / sd24(t) (both vol-scaled, the
    theory's own units; sd24 is the trailing 24-month sd known at t, so no look-ahead).
(D) Optimal W and meta-strategy gross Sharpe.  Top-k mapping under joint normality:
        E[y_top - ybar] = IC_P x sd_cs(y) x E[mean of the top k of N standard normal order statistics].
(E) What is missing: WLS fits of nested models to the realized surface (static + lag-1; + one AR(1); + seasonal;
    + second AR(1) of free sign), 6-fold blocked cross-validation, block-bootstrap CIs, profile over tau.
(F) Plain answers per data set, cost verdict on tradable instruments, literature comparison (P0 claims).
Writes results/P4_theory_vs_experiment.json.
Run:  cd research/feynman_alpha && nice -n 10 python3 experiments/P4_theory_vs_experiment.py   (P4_QUICK=1: smoke test)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
import math  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import optimize  # noqa: E402
from scipy import stats as sst  # noqa: E402

EXP = Path(__file__).resolve().parent
ROOT = EXP.parent
RES = ROOT / "results"
sys.path.insert(0, str(EXP))
import P1_lib as L1  # noqa: E402
import P2_lib as L2  # noqa: E402
import P2_persistence as P2MOD  # noqa: E402  (constants + monthly_returns; main() is guarded)
import P3_lib as L3  # noqa: E402

warnings.filterwarnings("ignore")
np.seterr(all="ignore")
T0 = time.time()
NAME = "P4_theory_vs_experiment"
QUICK = os.environ.get("P4_QUICK", "0") == "1"
B_BOOT = 30 if QUICK else 200          # bootstrap replicates for surface SEs / bucket tests
B_FIT = 20 if QUICK else 150           # bootstrap refits for time-scale CIs
BLOCK = 6                              # months per bootstrap block (task rule: 3-6)
BLOCK_ALT = 24                         # sensitivity: long blocks (shared target months across formation months)
NFOLD = 6
SEED = 20270101
NV: dict = {}


def nv(key: str, n: int = 1) -> None:
    NV[key] = NV.get(key, 0) + int(n)


def log(*a) -> None:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"[{time.time() - T0:7.1f}s | {rss:6.0f} MB]", *a, flush=True)


def jload(name: str):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def r4(x, nd=4):
    """Round floats (recursively) for compact JSON; None for non-finite."""
    if isinstance(x, dict):
        return {str(k): r4(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r4(v, nd) for v in x]
    if isinstance(x, np.ndarray):
        return r4(x.tolist(), nd)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if not math.isfinite(v) else round(v, nd)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


# ============================================================================ constants
WS1 = [1, 3, 6, 12, 24, 36, 60, 120]                 # P1 windows (months)
HS1 = list(range(1, 37))                             # P1 horizons (months)
WS2 = list(L2.WINDOWS)                               # P2 windows (trading days)
HS2 = list(range(1, P2MOD.HMAX + 1))                 # P2 horizons (months)
ZCAP = P2MOD.ZCAP
FORM2 = P2MOD.FORM
P1PER = {"era_1963_1989": ("1963-01-01", "1989-12-31"), "era_1990_2007": ("1990-01-01", "2007-12-31"),
         "era_2008_2025": ("2008-01-01", "2025-12-31"), "eval_1990_2025": ("1990-01-01", "2025-12-31"),
         "full_1963_2025": ("1963-01-01", "2025-12-31")}
P1ERA = {"era_1963_1989": ["1963-1989"], "era_1990_2007": ["1990-2007"], "era_2008_2025": ["2008-2025"],
         "eval_1990_2025": ["1990-2007", "2008-2025"], "full_1963_2025": ["1963-1989", "1990-2007", "2008-2025"]}
P2ERA = {"eval_2008_2026": ["2008-2025"], "2008_2016": ["2008-2025"], "2017_2026": ["2008-2025"],
         "design_pre2008": ["1990-2007"]}
META_PER = {"design_1963_1989": "era_1963_1989", "eval_1990_2007": "era_1990_2007",
            "post_2008_2025": "era_2008_2025", "eval_1990_2025": "eval_1990_2025"}
HBUCKETS1 = {"h1": [1], "h2_11": list(range(2, 12)), "h12_24_36": [12, 24, 36],
             "h13_35_nonseasonal": [h for h in range(13, 36) if h != 24]}
WGROUPS1 = {"W1_3": [1, 3], "W6_12": [6, 12], "W24_36": [24, 36], "W60_120": [60, 120]}
HBUCKETS2 = {"h1": [1], "h2_6": list(range(2, 7)), "h7_12": list(range(7, 13)), "h13_24": list(range(13, 25))}
WGROUPS2 = {"W21_63": [21, 63], "W126_252": [126, 252], "W504_1260": [504, 756, 1260]}
TOPK = 10

# ============================================================================ (A) inputs and parameters
P3M = {ds: jload(f"P3_measure_{ds}.json") for ds in ("osap_m", "jkp_m", "p2lib_d")}
P3V = jload("P3V_verify.json")
P3PRED = jload("P3_predict.json")
P1K = jload("P1_persistence.json")["persistence_kernel"]
P1META = jload("P1_local_alpha.json")["meta"]
P1V = jload("P1V_verify.json")
P2K = jload("P2_persistence.json")["persistence_kernel"]
P2META = jload("P2_meta.json")
P2V = jload("P2V_verify.json")


def era_params(ds: str, era: str) -> dict:
    r = P3M[ds]["eras"][era]
    P = P3M[ds]["P"]
    f = r["fits"]["acf_M1t"]
    comps = [(c["A"], c["tau_months"]) for c in f["components"]]
    f2 = r["fits"].get("acf_M2")
    com = r["commonality"]
    so = [k for k in com if k.startswith("sum_own")][0]
    sc = [k for k in com if k.startswith("sum_cross")][0]
    kappa = com[sc] / com[so] if abs(com[so]) > 1e-12 else 0.0
    kappa = float(np.clip(kappa, 0.0, 0.9))
    c0 = f["components"][0]
    out = {"P": P, "theta1": f["theta1_lag1"], "comps": comps,
           "A": c0["A"], "tau_months": c0["tau_months"], "S_loc": c0["S_loc"],
           "S_loc_CI95": c0.get("S_loc_CI95"), "tau_CI95": c0.get("tau_months_CI95"),
           "s_true_ann": r["S0_raw"]["sd_true_noise_corrected"], "s_raw_ann": r["S0_raw"]["sd"],
           "S0_mean": r["S0_raw"]["mean"], "lrv": r["S0_raw"].get("lrv_factor"),
           "kappa": kappa, "rho_c": com["contemp_cross_corr_per_pair"], "N": r["N"],
           "N_eff": r.get("N_eff_returns_PR"), "mean_corr": r.get("mean_corr")}
    if f2:
        out["comps_M2"] = [(c["A"], c["tau_months"]) for c in f2["components"]]
        out["theta1_M2"] = f2["theta1_lag1"]
    b = P3V.get("B_estimate", {}).get(ds, {}).get(era, {})
    if b.get("REML_M1t"):
        rm = b["REML_M1t"]
        tau_m = rm["tau"] * (1.0 if P == 12 else 1.0 / 21.0)
        out["reml"] = {"A": rm["A"], "tau_months": tau_m, "theta1": rm["th1"], "S_loc": rm.get("S_loc")}
    ct = P3V.get("C_common_tau", {}).get(ds, {}).get("null_params", {}).get(era)
    if ct:
        out["common_tau"] = {"A": ct["A"], "tau_months": ct["tau"], "theta1": ct["th1"]}
    nl = P3V.get("C_null_A0", {}).get(ds, {}).get(era)
    if nl:
        out["p_LR_A0"] = nl.get("p_LR>=obs")
    return out


PAR = {ds: {era: era_params(ds, era) for era in P3M[ds]["eras"]} for ds in P3M}
log("P3 parameters loaded:", {ds: list(PAR[ds]) for ds in PAR})


# ============================================================================ (B) theory: IC surfaces
class Surf:
    """Analytic cross-sectional IC surface on a grid of windows (rows) and horizons (columns)."""

    def __init__(self, base: str, Ws, hs):
        self.base = base
        hs = np.asarray(hs, dtype=np.int64)
        if base == "m":
            self.P, self.ppm, self.tw = 12, 1, 1
            offs = hs.copy()
        else:
            self.P, self.ppm, self.tw = 252, 21, 21
            offs = (hs - 1) * 21 + 1
        self.Ws = np.asarray(Ws, dtype=np.int64)
        self.hs = hs
        self.K = int(offs.max() + self.tw - 1 + self.Ws.max() + 2)
        self.k = np.arange(self.K + 1, dtype=float)
        W = self.Ws[:, None]
        b0 = offs[None, :]
        b1 = b0 + self.tw - 1
        self.i1, self.i2, self.i3, self.i4 = b1 + W - 1, b0 + W - 2, b1 - 1, b0 - 2
        self.season = ((self.k >= 12) & (np.mod(self.k, 12) == 0)) if base == "m" else None

    def gamma(self, th1=0.0, comps=(), Ay=0.0):
        g = np.zeros(self.K + 1)
        for A, tau_m in comps:
            if A != 0.0 and tau_m > 0:
                g += A * np.exp(-self.k / (tau_m * self.ppm))
        if Ay and self.season is not None:
            g[self.season] += Ay
        g[0] = 1.0
        g[1] += th1
        return g

    def ic(self, s2, g, kappa=0.0, rho_c=0.0, spearman=True):
        ge = g * (1.0 - kappa)
        ge[0] = 1.0 - rho_c
        G2 = np.cumsum(np.cumsum(ge))
        K = self.K

        def f(n):
            n = np.asarray(n)
            return np.where(n >= 0, G2[np.clip(n, 0, K)], 0.0)

        W = self.Ws.astype(float)
        Vx = (2.0 * f(self.Ws - 1) - W * ge[0]) / W ** 2
        tw = self.tw
        Vy = (2.0 * f(np.array(tw - 1)) - tw * ge[0]) / tw ** 2
        C = (f(self.i1) - f(self.i2) - f(self.i3) + f(self.i4)) / (W[:, None] * tw)
        rp = (s2 + C) / np.sqrt((s2 + Vx[:, None]) * (s2 + Vy))
        rp = np.clip(rp, -0.999, 0.999)
        return (6.0 / np.pi) * np.arcsin(rp / 2.0) if spearman else rp


def pearson_from_rank(rs):
    return 2.0 * np.sin(np.pi * np.asarray(rs, dtype=float) / 6.0)


S1 = Surf("m", WS1, HS1)
S2 = Surf("d", WS2, HS2)


def theory_variants(ds: str, era: str, surf: Surf) -> dict:
    """Predicted rank-IC surfaces (W x h) from P3 / P3V parameters of one data set x era."""
    p = PAR[ds][era]
    s2 = p["s_true_ann"] ** 2 / p["P"]
    out = {}
    g = surf.gamma(p["theta1"], p["comps"])
    out["p3_M1t"] = surf.ic(s2, g)
    out["p3_M1t_commonality"] = surf.ic(s2, g, p["kappa"], p["rho_c"])
    out["static_only"] = surf.ic(s2, surf.gamma(0.0, ()))
    out["dynamic_only_no_static"] = surf.ic(0.0, g)
    if "comps_M2" in p:
        out["p3_M2"] = surf.ic(s2, surf.gamma(p["theta1_M2"], p["comps_M2"]))
    if "reml" in p:
        q = p["reml"]
        out["p3v_reml"] = surf.ic(s2, surf.gamma(q["theta1"], [(q["A"], q["tau_months"])]))
    if "common_tau" in p:
        q = p["common_tau"]
        out["p3v_common_tau"] = surf.ic(s2, surf.gamma(q["theta1"], [(q["A"], q["tau_months"])]))
    nv("theory_surfaces", len(out))
    return out


# ============================================================================ (C) realized surfaces, per formation month
def rank_rows(A: np.ndarray) -> np.ndarray:
    return pd.DataFrame(A).rank(axis=1).to_numpy()


def xs_kernel(Pv: np.ndarray, Rv: np.ndarray, hs, min_n: int = 10, k: int = TOPK, scale: np.ndarray | None = None):
    """Per formation row: rank IC of predictor vs target r(t+h); top-k / bottom-k mean target minus the mean of all
    (raw units); cross-sectional sd of the target and count (for the top-k mapping).  If `scale` (T x N, known at the
    formation date t) is given, the target is r(t+h) / scale(t): a standardised target without look-ahead."""
    T = Pv.shape[0]
    H = len(hs)
    ic = np.full((T, H), np.nan)
    top = np.full((T, H), np.nan)
    bot = np.full((T, H), np.nan)
    sdy = np.full((T, H), np.nan)
    nn = np.zeros((T, H))
    for j, h in enumerate(hs):
        Y = np.full_like(Rv, np.nan)
        Y[:-h] = Rv[h:] if scale is None else Rv[h:] / scale[:-h]
        m = np.isfinite(Pv) & np.isfinite(Y)
        a = np.where(m, Pv, np.nan)
        b = np.where(m, Y, np.nan)
        n = m.sum(1)
        ra = rank_rows(a)
        rb = rank_rows(b)
        rac = ra - np.nanmean(ra, 1, keepdims=True)
        rbc = rb - np.nanmean(rb, 1, keepdims=True)
        num = np.nansum(rac * rbc, 1)
        den = np.sqrt(np.nansum(rac * rac, 1) * np.nansum(rbc * rbc, 1))
        icj = np.where(den > 0, num / den, np.nan)
        ic[:, j] = np.where(n >= min_n, icj, np.nan)
        ybar = np.nanmean(b, 1)
        tm = np.nan_to_num(ra, nan=-1.0) > (n - k)[:, None]
        bm = (np.nan_to_num(ra, nan=1e9) <= k)
        yt = np.where(tm, b, 0.0).sum(1) / np.maximum(tm.sum(1), 1)
        yb = np.where(bm, b, 0.0).sum(1) / np.maximum(bm.sum(1), 1)
        ok2 = n >= 2 * k
        top[:, j] = np.where(ok2, yt - ybar, np.nan)
        bot[:, j] = np.where(ok2, yb - ybar, np.nan)
        sdy[:, j] = np.where(ok2, np.nanstd(b, 1, ddof=1), np.nan)
        nn[:, j] = n
    return ic, top, bot, sdy, nn


def period_rows(dates: pd.DatetimeIndex, a: str, b: str) -> np.ndarray:
    return np.where((dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b)))[0]


def boot_means(X: np.ndarray, idx_mat: np.ndarray, chunk: int = 20) -> np.ndarray:
    """NaN-aware column means of X (T x m) over block-bootstrap row draws idx_mat (B x T)."""
    fin = np.isfinite(X)
    X0 = np.where(fin, X, 0.0)
    B = idx_mat.shape[0]
    out = np.empty((B, X.shape[1]))
    for a in range(0, B, chunk):
        ii = idx_mat[a:a + chunk]
        S = X0[ii].sum(axis=1)
        n = fin[ii].sum(axis=1)
        out[a:a + chunk] = np.where(n > 0, S / np.maximum(n, 1), np.nan)
    return out


TOPZ_CACHE: dict = {}


def topk_z(N: int, k: int = TOPK) -> float:
    N = int(N)
    if N < 2 * k:
        return np.nan
    if N not in TOPZ_CACHE:
        TOPZ_CACHE[N] = L3.topk_mean_z(N, k)
    return TOPZ_CACHE[N]


# ----------------------------------------------------------------------------- P1 rebuild
def rebuild_p1() -> dict:
    """Per-formation IC / top-k surfaces for OSAP (LA, PIT) and JKP (LA), predictors trailing mean and t-stat."""
    doc = L1.load_doc()
    panels = {"osap": L1.load_panel("osap_ls_m").loc[:"2025-12-31"], "jkp": L1.load_panel("jkp_m").loc[:"2025-12-31"]}
    out = {}
    for set_name, R in panels.items():
        alive = R.notna()
        U = {"la": pd.DataFrame(True, index=R.index, columns=R.columns)}
        if set_name == "osap":
            pub = doc.loc[R.columns, "Year"].astype(int)
            yr = R.index.year.to_numpy()
            U["pit"] = pd.DataFrame(yr[:, None] >= (pub.to_numpy()[None, :] + 1), index=R.index, columns=R.columns)
        Rv = R.to_numpy(np.float64)
        # trailing 24-month sd known at t (the t-stat's own denominator for W <= 24): scale for the standardised target
        SDv = R.rolling(L1.SD_MIN["m"], min_periods=L1.min_periods(L1.SD_MIN["m"])).std().to_numpy(np.float64)
        SDv = np.where(SDv > 0, SDv, np.nan)
        for W in WS1:
            mean, tst = L1.trailing(R, W, "m")
            for pred, Pdf in (("mean", mean), ("tstat", tst)):
                for uni, Um in U.items():
                    if QUICK and pred != "mean":
                        continue
                    Pv = Pdf.where(alive).where(Um).to_numpy(np.float64)
                    ic, top, bot, sdy, nn = xs_kernel(Pv, Rv, HS1)
                    out[(set_name, uni, pred, W)] = {"ic": ic, "top": top, "bot": bot, "sdy": sdy, "n": nn}
                    nv("rebuild_p1_surfaces")
                    if pred == "tstat" and uni == "la":
                        # fully standardised version (the theory's own units): vol-scaled predictor and target
                        # r(t+h) / sd24(t); not in P1, so no rebuild check
                        ic, top, bot, sdy, nn = xs_kernel(Pv, Rv, HS1, scale=SDv)
                        out[(set_name, uni, "tstat_zt", W)] = {"ic": ic, "top": top, "bot": bot, "sdy": sdy, "n": nn}
                        nv("rebuild_p1_surfaces")
        out[(set_name, "dates")] = R.index
        log(f"P1 rebuild {set_name}: done")
    return out


def p1_json_ic(set_name, uni, pred, W, period):
    try:
        e = P1K[set_name][uni][f"W{W}"][pred][period]
    except KeyError:
        return None, None
    if not isinstance(e, dict) or "ic" not in e:
        return None, None
    ic = np.array([np.nan if v is None else v for v in e["ic"]], dtype=float)
    t = np.array([np.nan if v is None else v for v in e["ic_t"]], dtype=float)
    return ic, t


# ----------------------------------------------------------------------------- P2 rebuild
def monthly_compound(name: str, cal, me_idx, N, chunk=400):
    """(n_me, N) compounded monthly returns of library 'name' (lag 1); NaN unless live every day of the month."""
    nme = len(me_idx)
    out = np.full((nme, N), np.nan, dtype=np.float32)
    starts = np.r_[0, me_idx[:-1] + 1]
    mm = L2.lib(name, 1)
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        x = np.array(mm[a:b], dtype=np.float64)
        lx = np.log1p(np.where(np.isfinite(x), x, 0.0))
        fin = np.isfinite(x)
        cs = np.concatenate([np.zeros((b - a, 1)), np.cumsum(lx, axis=1)], axis=1)
        cn = np.concatenate([np.zeros((b - a, 1)), np.cumsum(fin, axis=1)], axis=1)
        s = cs[:, me_idx + 1] - cs[:, starts]
        nn = cn[:, me_idx + 1] - cn[:, starts]
        full = nn == (me_idx + 1 - starts)[None, :]
        out[:, a:b] = np.where(full, np.expm1(s), np.nan).T
    return out


def fast_spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = sst.rankdata(x)
    ry = sst.rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    d = math.sqrt(float(rx @ rx) * float(ry @ ry))
    return float(rx @ ry) / d if d > 0 else np.nan


def rebuild_p2() -> dict:
    cal = pd.DatetimeIndex(pd.read_parquet(L2.CACHE / "calendar_rf.parquet")["date"])
    T = len(cal)
    meta = pd.read_csv(L2.CLEAN / "p2_library_meta.csv")
    N = len(meta)
    me_idx = L2.month_end_idx(cal)
    nme = len(me_idx)
    me_dates = cal[me_idx]
    out = {"dates": me_dates}
    Mn = monthly_compound("net", cal, me_idx, N)
    Mg = monthly_compound("gross", cal, me_idx, N)
    log(f"P2 monthly returns: {Mn.shape}")
    tr = np.load(L2.CACHE / "trail_net1.npz")
    TSn = {W: {k: tr[f"{k}_{W}"] for k in ("mean", "std", "nvalid", "nnz")} for W in WS2}
    TSg = L2.trailing_stats(lambda a, b: np.array(L2.lib("gross", 1)[a:b], dtype=np.float64), N, T, me_idx,
                            windows=WS2)
    log("P2 trailing gross stats: done")
    H = len(HS2)
    for lib_name, M, TS in (("net", Mn, TSn), ("gross", Mg, TSg)):
        for W in WS2:
            el, sr, _ = L2.eligible_sr(TS[W], W)
            sdm = TS[W]["std"].astype(float) * np.sqrt(21)
            A = {k: np.full((nme, H), np.nan) for k in ("ic_raw", "ic_z", "top_z", "bot_z", "sd_z", "n")}
            for m in range(nme):
                if QUICK and (nme - 90 > m > 200):
                    continue
                e = np.where(el[m])[0]
                if len(e) < 50:
                    continue
                x = sr[m, e].astype(float)
                for h in HS2:
                    if m + h >= nme:
                        break
                    y = M[m + h, e].astype(float)
                    ok = np.isfinite(y)
                    if ok.sum() < 50:
                        continue
                    xo, yo = x[ok], y[ok]
                    z = np.clip(yo / sdm[m, e][ok], -ZCAP, ZCAP)
                    A["ic_raw"][m, h - 1] = fast_spearman(xo, yo)
                    A["ic_z"][m, h - 1] = fast_spearman(xo, z)
                    o = np.argsort(xo)
                    zb = z.mean()
                    A["top_z"][m, h - 1] = z[o[-TOPK:]].mean() - zb
                    A["bot_z"][m, h - 1] = z[o[:TOPK]].mean() - zb
                    A["sd_z"][m, h - 1] = z.std(ddof=1)
                    A["n"][m, h - 1] = len(z)
            out[(lib_name, W)] = A
            nv("rebuild_p2_surfaces")
        log(f"P2 rebuild {lib_name}: done")
    del Mn, Mg, TSn, TSg
    return out


def p2_json(W, period, key="mean_ic_z"):
    e = P2K.get(str(W), {}).get(period)
    if not e:
        return None, None
    v = np.array([np.nan if x is None else x for x in e[key]], dtype=float)
    tk = key.replace("mean", "t")
    t = np.array([np.nan if x is None else x for x in e.get(tk, [None] * len(v))], dtype=float)
    return v, t


# ============================================================================ (E) model fits to the realized surface
BOUNDS = {"s": (0.0, 3.0), "th1": (-0.3, 0.4), "Sf": (-4.0, 4.0), "tf": (0.25, 60.0), "Ss": (-4.0, 4.0),
          "ts": (6.0, 600.0), "Ay": (-0.1, 0.3)}
SEP = 3.0          # two-component models require tau_slow >= 3 x tau_fast (soft penalty), so the components are distinct
MODELS1 = {"M0_static_lag1": ["s", "th1"], "M1_one_AR": ["s", "th1", "Sf", "tf"],
           "M1y_one_AR_seasonal": ["s", "th1", "Sf", "tf", "Ay"], "M2_two_AR": ["s", "th1", "Sf", "tf", "Ss", "ts"],
           "M2y_two_AR_seasonal": ["s", "th1", "Sf", "tf", "Ss", "ts", "Ay"]}
MODELS2 = {"M0_static": ["s"], "M1_one_AR": ["s", "Sf", "tf"], "M2_two_AR": ["s", "Sf", "tf", "Ss", "ts"]}
DEFAULT_X = {"s": 0.4, "th1": 0.05, "Sf": 0.5, "tf": 3.0, "Ss": 0.3, "ts": 60.0, "Ay": 0.02}


def S_to_A(S, P):
    return float(np.sign(S) * S * S / (P + S * S))


def model_surface(surf: Surf, names, x, fixed=None, th1_fixed=0.0):
    p = dict(fixed or {})
    p.update(dict(zip(names, x)))
    comps = []
    if "Sf" in p:
        comps.append((S_to_A(p["Sf"], surf.P), p["tf"]))
    if "Ss" in p:
        comps.append((S_to_A(p["Ss"], surf.P), p["ts"]))
    g = surf.gamma(th1=p.get("th1", th1_fixed), comps=comps, Ay=p.get("Ay", 0.0))
    return surf.ic(p["s"] ** 2 / surf.P, g)


def starts_for(names, fixed=None, first=None):
    fixed = fixed or {}
    tfs = [1.0, 4.0, 12.0] if "tf" in names else [None]
    tss = [24.0, 120.0, 480.0] if "ts" in names else [None]
    sss = [0.3, -0.3] if "Ss" in names else [None]
    sfs = [0.5, -0.3] if ("Sf" in names and "Ss" not in names) else [None]
    out = [] if first is None else [list(first)]
    for tf in tfs:
        for ts in tss:
            if tf is not None and ts is not None and ts < SEP * tf:
                continue
            for ss in sss:
                for sf in sfs:
                    x = dict(DEFAULT_X)
                    if tf is not None:
                        x["tf"] = min(tf, fixed["ts"] / SEP * 0.9) if "ts" in fixed else tf
                    if ts is not None:
                        x["ts"] = ts
                    if ss is not None:
                        x["Ss"] = ss
                    if sf is not None:
                        x["Sf"] = sf
                    out.append([x[n] for n in names])
    return out


def fit_surface(surf: Surf, names, Y, SE, starts, fixed=None, th1_fixed=0.0, max_nfev=300):
    ok = np.isfinite(Y) & np.isfinite(SE) & (SE > 0)
    lb = np.array([BOUNDS[n][0] for n in names], dtype=float)
    ub = np.array([BOUNDS[n][1] for n in names], dtype=float)
    if fixed and "ts" in fixed and "tf" in names:
        ub[names.index("tf")] = max(fixed["ts"] / SEP, lb[names.index("tf")] + 0.1)
    sep_idx = (names.index("tf"), names.index("ts")) if ("tf" in names and "ts" in names) else None

    def res(x):
        r = ((model_surface(surf, names, x, fixed, th1_fixed) - Y) / SE)[ok]
        if sep_idx is not None:
            r = np.append(r, 50.0 * max(0.0, math.log(SEP * x[sep_idx[0]] / x[sep_idx[1]])))
        return r

    best = None
    for x0 in starts:
        x0 = np.clip(np.asarray(x0, dtype=float), lb + 1e-6, ub - 1e-6)
        try:
            r = optimize.least_squares(res, x0, bounds=(lb, ub), method="trf", x_scale="jac", max_nfev=max_nfev)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        return None
    return {"x": best.x, "chi2": 2.0 * best.cost, "n_cells": int(ok.sum()),
            "at_bound": [bool(abs(best.x[i] - lb[i]) < 1e-3 * max(1, abs(lb[i])) or
                              abs(best.x[i] - ub[i]) < 1e-3 * max(1, abs(ub[i]))) for i in range(len(names))]}


def describe_fit(names, x, fixed=None, surf: Surf | None = None):
    p = dict(fixed or {})
    p.update(dict(zip(names, [float(v) for v in x])))
    d = {"static_sharpe_sd_ann": p.get("s")}
    if "th1" in p:
        d["theta1_lag1"] = p["th1"]
    if "Sf" in p:
        d["fast_S_signed_ann"] = p["Sf"]
        d["fast_tau_months"] = p["tf"]
    if "Ss" in p:
        d["slow_S_signed_ann"] = p["Ss"]
        d["slow_tau_months"] = p["ts"]
    if "Ay" in p:
        d["seasonal_12m_autocorr"] = p["Ay"]
    return d


def fit_block(surf: Surf, models: dict, X: np.ndarray, rows: np.ndarray, rng, th1_fixed=0.0, label=""):
    """Fit nested models to the period-mean surface; 6-fold blocked CV; bootstrap CIs of the CV-selected model and
    of the richest model; profile of the fit over the slow / fast lifetime.  X: (T, nW*nH) per-formation surface."""
    nW, nH = len(surf.Ws), len(surf.hs)
    Xp = X[rows]
    Tp = len(rows)
    Y = np.nanmean(Xp, axis=0).reshape(nW, nH)
    idx = L1.mbb_idx(Tp, BLOCK, B_BOOT, rng)
    BM = boot_means(Xp, idx)
    SE = np.nanstd(BM, axis=0, ddof=1).reshape(nW, nH)
    SE = np.where(SE > 0, SE, np.nan)
    out = {"n_formations": int(Tp), "models": {}, "cv": {}}
    full = {}
    for mn, names in models.items():
        r = fit_surface(surf, names, Y, SE, starts_for(names), th1_fixed=th1_fixed)
        nv("surface_fits")
        if r is None:
            continue
        full[mn] = r
        pred = model_surface(surf, names, r["x"], th1_fixed=th1_fixed)
        out["models"][mn] = {"params": describe_fit(names, r["x"]), "chi2_diag": r["chi2"], "n_cells": r["n_cells"],
                             "n_params": len(names), "at_bound": dict(zip(names, r["at_bound"])),
                             "rmse": float(np.sqrt(np.nanmean((pred - Y) ** 2)))}
    # ---- 6-fold blocked CV (contiguous formation blocks)
    folds = np.array_split(np.arange(Tp), NFOLD)
    cv = {mn: 0.0 for mn in full}
    cvf = {mn: [] for mn in full}
    for f in folds:
        tr = np.setdiff1d(np.arange(Tp), f)
        Ytr = np.nanmean(Xp[tr], axis=0).reshape(nW, nH)
        Yte = np.nanmean(Xp[f], axis=0).reshape(nW, nH)
        for mn, names in models.items():
            if mn not in full:
                continue
            r = fit_surface(surf, names, Ytr, SE, starts_for(names, first=full[mn]["x"])[:3], th1_fixed=th1_fixed)
            nv("surface_fits_cv")
            pr = model_surface(surf, names, r["x"], th1_fixed=th1_fixed)
            okc = np.isfinite(Yte) & np.isfinite(SE)
            sc = float(np.nansum(((pr - Yte) / SE)[okc] ** 2))
            cv[mn] += sc
            cvf[mn].append(sc)
    best = min(cv, key=lambda m: cv[m])
    best_cv = cv[best]
    out["cv"] = {}
    for mn in cv:
        dfold = np.array(cvf[mn]) - np.array(cvf[best])
        se_d = float(np.std(dfold, ddof=1) * np.sqrt(len(dfold))) if len(dfold) > 1 else np.nan
        out["cv"][mn] = {"cv_chi2": cv[mn], "delta_vs_best": cv[mn] - best_cv, "se_delta": se_d,
                         "n_params": len(models[mn])}
    # one-standard-error rule: the smallest model whose CV loss is within one SE of the best
    sel = best
    for mn in sorted(cv, key=lambda m: len(models[m])):
        se_d = out["cv"][mn]["se_delta"]
        if mn == best or (np.isfinite(se_d) and cv[mn] - best_cv <= se_d):
            sel = mn
            break
    out["cv_best_raw"] = best
    out["cv_selected"] = sel
    # ---- bootstrap refits
    rich = list(models)[-1]
    boot = {}
    for mn in dict.fromkeys([sel, rich, list(models)[1]]):
        names = models[mn]
        P = []
        for b in range(min(B_FIT, BM.shape[0])):
            Yb = BM[b].reshape(nW, nH)
            r = fit_surface(surf, names, Yb, SE, [full[mn]["x"]], th1_fixed=th1_fixed, max_nfev=200)
            nv("surface_fits_boot")
            if r is not None:
                P.append(describe_fit(names, r["x"]))
        keys = P[0].keys() if P else []
        summ = {}
        for k in keys:
            v = np.array([p[k] for p in P if p.get(k) is not None], dtype=float)
            if len(v) == 0:
                continue
            summ[k] = {"median": float(np.median(v)), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
            if "tau" in k:
                lo_b, hi_b = BOUNDS["tf"] if k.startswith("fast") else BOUNDS["ts"]
                summ[k]["frac_at_lower_bound"] = float(np.mean(v <= lo_b * 1.05))
                summ[k]["frac_at_upper_bound"] = float(np.mean(v >= hi_b * 0.95))
                summ[k]["frac_ge_120m"] = float(np.mean(v >= 120.0))
            if k.endswith("S_signed_ann"):
                summ[k]["frac_positive"] = float(np.mean(v > 0))
        boot[mn] = {"n": len(P), "block_months": BLOCK, "params": summ}
    out["bootstrap"] = boot
    # ---- profile over lifetimes
    prof = {}
    if rich in full and "Ss" in models[rich]:
        names = [n for n in models[rich] if n != "ts"]
        grid = [12, 24, 48, 96, 192, 384, 600]
        rows_p = []
        for ts in grid:
            r = fit_surface(surf, names, Y, SE, starts_for(names, fixed={"ts": ts})[:6], fixed={"ts": ts},
                            th1_fixed=th1_fixed)
            nv("surface_fits_profile")
            if r is not None:
                rows_p.append({"slow_tau_months": ts, "chi2_diag": r["chi2"],
                               "params": describe_fit(names, r["x"], fixed={"ts": ts})})
        if rows_p:
            m0 = min(rp["chi2_diag"] for rp in rows_p)
            for rp in rows_p:
                rp["delta_chi2_diag"] = rp["chi2_diag"] - m0
        prof["slow_tau"] = rows_p
    one = list(models)[1]
    if one in full and "tf" in models[one]:
        names = [n for n in models[one] if n != "tf"]
        rows_p = []
        for tf in [0.5, 1, 2, 3, 6, 12, 24, 48]:
            r = fit_surface(surf, names, Y, SE, starts_for(names)[:2], fixed={"tf": tf}, th1_fixed=th1_fixed)
            nv("surface_fits_profile")
            if r is not None:
                rows_p.append({"fast_tau_months": tf, "chi2_diag": r["chi2"],
                               "params": describe_fit(names, r["x"], fixed={"tf": tf})})
        if rows_p:
            m0 = min(rp["chi2_diag"] for rp in rows_p)
            for rp in rows_p:
                rp["delta_chi2_diag"] = rp["chi2_diag"] - m0
        prof["one_AR_tau"] = rows_p
    out["profiles"] = prof
    out["realized_mean_surface"] = Y
    out["realized_se_surface"] = SE
    out["_BM"] = BM
    out["_full"] = {mn: full[mn]["x"] for mn in full}
    log(f"fit {label}: selected {sel}; " + ", ".join(f"{mn} cv {cv[mn]:.0f}" for mn in cv))
    return out


# ============================================================================ helpers for comparison tables
def bucket_matrix(Ws, hs, wgroups, hbuckets):
    """Averaging matrix (n_buckets x (nW*nH)) and labels."""
    Ws, hs = list(Ws), list(hs)
    rows, labels = [], []
    for wl, wv in wgroups.items():
        for hl, hv in hbuckets.items():
            v = np.zeros(len(Ws) * len(hs))
            for W in wv:
                for h in hv:
                    if W in Ws and h in hs:
                        v[Ws.index(W) * len(hs) + hs.index(h)] = 1.0
            if v.sum() > 0:
                rows.append(v / v.sum())
                labels.append(f"{wl}|{hl}")
    return np.array(rows), labels


def compare(Y, BM, preds: dict, Ws, hs, wgroups, hbuckets):
    """Residual table: realized - predicted by bucket, bootstrap SE and z; joint Wald on the bucket vector."""
    Bm, labels = bucket_matrix(Ws, hs, wgroups, hbuckets)
    y = Y.reshape(-1)
    fin = np.isfinite(y)
    Bm2 = Bm * fin[None, :]
    Bm2 = Bm2 / np.maximum(Bm2.sum(1, keepdims=True), 1e-12)
    yv = Bm2 @ np.nan_to_num(y)
    BMv = np.nan_to_num(BM) @ Bm2.T
    cov = np.cov(BMv, rowvar=False)
    cov_s = 0.8 * cov + 0.2 * np.diag(np.diag(cov))
    se = np.sqrt(np.diag(cov))
    out = {"bucket_labels": labels, "realized": yv, "realized_se": se, "variants": {}}
    for vn, S in preds.items():
        pv = Bm2 @ np.nan_to_num(S.reshape(-1))
        res = yv - pv
        try:
            wald = float(res @ np.linalg.solve(cov_s, res))
        except np.linalg.LinAlgError:
            wald = np.nan
        df = len(res)
        cell_res = (Y - S)
        out["variants"][vn] = {"predicted": pv, "residual": res, "z": res / se, "wald": wald, "df": df,
                               "p_wald": float(sst.chi2.sf(wald, df)) if np.isfinite(wald) else None,
                               "rmse_cells": float(np.sqrt(np.nanmean(cell_res ** 2))),
                               "mean_residual_cells": float(np.nanmean(cell_res)),
                               "share_realized_explained": float(1 - np.nansum(cell_res ** 2) / np.nansum(Y ** 2))}
        nv("comparison_tests")
    return out


def compact_surface(S, Ws, hs, hs_keep=None):
    hs_keep = hs_keep or hs
    return {f"W{W}": [S[i, hs.index(h)] for h in hs_keep] for i, W in enumerate(Ws)}


# ============================================================================ main
def main():
    rng = np.random.default_rng(SEED)
    res = {"what": "P4: theory (P3's measured static dispersion, lag-1 term, S_loc and tau per data set x era) versus "
                   "experiment (P1 and P2 persistence kernels IC(W,h), optimal window, meta-strategy gross Sharpe); "
                   "which time scales the realized surface needs; plain answers; literature comparison.",
           "settings": {"bootstrap": f"moving blocks of {BLOCK} formation months, B = {B_BOOT} (SEs), {B_FIT} refits",
                        "cv": f"{NFOLD}-fold contiguous blocks of formation months",
                        "topk": TOPK, "quick_mode": QUICK,
                        "units": "rank IC (Spearman) unless stated; S = annualised Sharpe; tau in months",
                        "theory_mapping": "rank IC = (6/pi) asin(IC_P/2); top-k mapping E[y_top - ybar] = IC_P x "
                                          "sd_cs(y) x E[top-k normal order-statistic mean]"}}
    res["parameters_P3"] = {ds: {era: {k: v for k, v in p.items() if k not in ("comps", "comps_M2")}
                                 for era, p in PAR[ds].items()} for ds in PAR}

    # ------------------------------------------------------------------ rebuild realized surfaces
    R1 = rebuild_p1()
    dates1 = {s: R1[(s, "dates")] for s in ("osap", "jkp")}
    check1 = []
    for key, v in R1.items():
        if len(key) != 4:
            continue
        s, u, p, W = key
        for per in ("eval_1990_2025", "era_2008_2025", "era_1963_1989"):
            ref, _ = p1_json_ic(s, u, p, W, per)
            if ref is None:
                continue
            a, b = P1PER[per]
            rows = period_rows(dates1[s], a, b)
            mine = np.nanmean(v["ic"][rows], axis=0)
            d = np.nanmax(np.abs(mine - ref))
            check1.append(float(d))
    res["rebuild_check_P1"] = {"n_curves": len(check1), "max_abs_diff_ic_vs_P1_json": max(check1) if check1 else None,
                               "max_abs_diff_ic_vs_P1_json_str": f"{max(check1):.2e}" if check1 else None}
    log("P1 rebuild check max abs diff:", res["rebuild_check_P1"])

    R2 = rebuild_p2()
    dates2 = R2["dates"]
    check2 = []
    for W in WS2:
        if ("net", W) not in R2:
            continue
        for per in FORM2:
            a, b = FORM2[per]
            rows = period_rows(dates2, a, b)
            for key, jk in (("ic_z", "mean_ic_z"), ("ic_raw", "mean_ic_raw")):
                ref, _ = p2_json(W, per, jk)
                if ref is None:
                    continue
                mine = np.nanmean(R2[("net", W)][key][rows], axis=0)
                check2.append(float(np.nanmax(np.abs(mine - ref))))
    g126 = None
    if ("gross", 126) in R2:
        rows = period_rows(dates2, *FORM2["eval_2008_2026"])
        mine = np.nanmean(R2[("gross", 126)]["ic_raw"][rows], axis=0)
        ref = np.array(P2V["persistence"]["rank_ic_W126"]["eval_2008_2026"]["gross_mean"], dtype=float)
        g126 = float(np.nanmax(np.abs(mine - ref)))
    res["rebuild_check_P2"] = {"n_curves": len(check2), "max_abs_diff_net_ic_vs_P2_json": max(check2) if check2 else None,
                               "max_abs_diff_gross_raw_ic_W126_vs_P2V": g126,
                               "max_abs_diff_str": [f"{max(check2):.2e}" if check2 else None,
                                                    f"{g126:.2e}" if g126 is not None else None]}
    log("P2 rebuild check:", res["rebuild_check_P2"])

    # ------------------------------------------------------------------ (B/C) theory vs realized, P1
    comp1 = {}
    fits_input = {}
    for (s, u, p) in (("osap", "la", "mean"), ("osap", "la", "tstat"), ("osap", "la", "tstat_zt"),
                      ("osap", "pit", "mean"), ("osap", "pit", "tstat"),
                      ("jkp", "la", "mean"), ("jkp", "la", "tstat"), ("jkp", "la", "tstat_zt")):
        if any((s, u, p, W) not in R1 for W in WS1):
            continue
        ds = f"{s}_m"
        X = np.concatenate([R1[(s, u, p, W)]["ic"] for W in WS1], axis=1)      # T x (nW*36)
        fits_input[(s, u, p)] = X
        pref = "tstat" if p == "tstat_zt" else p
        for per, (a, b) in P1PER.items():
            if p1_json_ic(s, u, pref, 1, per)[0] is None:
                continue                      # P1 does not report this cell (e.g. PIT before 1990)
            rows = period_rows(dates1[s], a, b)
            Xp = X[rows]
            if np.isfinite(Xp).sum() < 100:
                continue
            Y = np.nanmean(Xp, axis=0).reshape(len(WS1), len(HS1))
            if np.isfinite(Y[:, 0]).sum() < len(WS1):
                continue
            BM = boot_means(Xp, L1.mbb_idx(len(rows), BLOCK, B_BOOT, rng))
            # predictions: weight eras by number of formation months with a valid h=1 IC
            preds, wsum = {}, 0.0
            for era in P1ERA[per]:
                ea, eb = {"1963-1989": ("1963-01-01", "1989-12-31"), "1990-2007": ("1990-01-01", "2007-12-31"),
                          "2008-2025": ("2008-01-01", "2025-12-31")}[era]
                er = period_rows(dates1[s], ea, eb)
                wgt = float(np.isfinite(X[er, 0]).sum())
                if wgt == 0:
                    continue
                tv = theory_variants(ds, era, S1)
                for vn, S in tv.items():
                    preds[vn] = preds.get(vn, 0.0) + wgt * S
                wsum += wgt
            preds = {vn: S / wsum for vn, S in preds.items()}
            c = compare(Y, BM, preds, WS1, HS1, WGROUPS1, HBUCKETS1)
            se_cells = np.nanstd(BM, axis=0, ddof=1).reshape(len(WS1), len(HS1))
            hk = [1, 2, 3, 6, 9, 12, 18, 24, 36]
            c["table_realized"] = compact_surface(Y, WS1, HS1, hk)
            c["table_realized_se"] = compact_surface(se_cells, WS1, HS1, hk)
            c["table_pred_p3_M1t"] = compact_surface(preds["p3_M1t"], WS1, HS1, hk)
            c["table_pred_static_only"] = compact_surface(preds["static_only"], WS1, HS1, hk)
            c["table_horizons"] = hk
            c["n_formations"] = int(len(rows))
            # optimal window at h = 1 and for holding 1..6 months
            Bw = BM.reshape(-1, len(WS1), len(HS1))
            c["optimal_W"] = {
                "realized_argmax_h1": WS1[int(np.nanargmax(Y[:, 0]))],
                "realized_argmax_h1_boot_freq": {f"W{W}": float(np.mean(np.nanargmax(np.nan_to_num(Bw[:, :, 0], nan=-9), 1) == i))
                                                 for i, W in enumerate(WS1)},
                "realized_argmax_h1_6": WS1[int(np.nanargmax(np.nanmean(Y[:, :6], 1)))],
                "predicted_argmax_h1": {vn: WS1[int(np.nanargmax(S[:, 0]))] for vn, S in preds.items()},
                "predicted_argmax_h1_6": {vn: WS1[int(np.nanargmax(np.nanmean(S[:, :6], 1)))] for vn, S in preds.items()}}
            comp1[f"{s}|{u}|{p}|{per}"] = c
            nv("comparison_blocks")
        log(f"P1 comparisons {s}|{u}|{p}: done")
    res["C_P1_theory_vs_realized"] = comp1

    # ------------------------------------------------------------------ (B/C) theory vs realized, P2 (net z target)
    comp2 = {}
    for lib_name in ("net", "gross"):
        for key in ("ic_z", "ic_raw"):
            if any((lib_name, W) not in R2 for W in WS2):
                continue
            X = np.concatenate([R2[(lib_name, W)][key] for W in WS2], axis=1)
            fits_input[("p2", lib_name, key)] = X
            for per, (a, b) in FORM2.items():
                rows = period_rows(dates2, a, b)
                Xp = X[rows]
                if np.isfinite(Xp).sum() < 100:
                    continue
                Y = np.nanmean(Xp, axis=0).reshape(len(WS2), len(HS2))
                BM = boot_means(Xp, L1.mbb_idx(len(rows), BLOCK, B_BOOT, rng))
                preds = theory_variants("p2lib_d", P2ERA[per][0], S2)
                c = compare(Y, BM, preds, WS2, HS2, WGROUPS2, HBUCKETS2)
                hk = [1, 2, 3, 6, 9, 12, 18, 24]
                se_cells = np.nanstd(BM, axis=0, ddof=1).reshape(len(WS2), len(HS2))
                c["table_realized"] = compact_surface(Y, WS2, HS2, hk)
                c["table_realized_se"] = compact_surface(se_cells, WS2, HS2, hk)
                c["table_pred_p3_M1t"] = compact_surface(preds["p3_M1t"], WS2, HS2, hk)
                c["table_horizons"] = hk
                c["n_formations"] = int(len(rows))
                c["optimal_W"] = {"realized_argmax_h1": WS2[int(np.nanargmax(Y[:, 0]))],
                                  "predicted_argmax_h1": {vn: WS2[int(np.nanargmax(S[:, 0]))] for vn, S in preds.items()}}
                c["note"] = ("theory = P3 net-library parameters (A = 0: static dispersion + daily lag-1 only); "
                             "it applies to the standardised (z) target; raw and gross rows are shown for contrast")
                comp2[f"{lib_name}|{key}|{per}"] = c
                nv("comparison_blocks")
    res["C_P2_theory_vs_realized"] = comp2
    log("P2 comparisons: done")

    # ------------------------------------------------------------------ (D) meta-strategy gross Sharpe, P1 top-10 overlay
    metaP1 = {}
    for s, u in (("osap", "pit"), ("osap", "la"), ("jkp", "la")):
        ds = f"{s}_m"
        for W in WS1:
            if (s, u, "mean", W) not in R1:
                continue
            Rk = R1[(s, u, "mean", W)]
            ent = [e for e in P1META if e["set"] == s and e["universe"] == u and e["family"] == "topk_vs_ew"
                   and e["W"] == W and e["H"] == 1 and e["k"] == TOPK]
            ent = ent[0] if ent else None
            for mp, per in META_PER.items():
                pe = ent["periods"].get(mp) if ent else None
                if not pe:
                    continue
                a, b = pe["start"], pe["end"]
                rows = period_rows(dates1[s], a, b)
                sd1 = Rk["sdy"][rows, 0]
                n1 = Rk["n"][rows, 0]
                zk = np.array([topk_z(n) for n in n1])
                scale = np.nanmean(sd1 * zk)            # E[sd_cs(y) x topk order-stat mean], per month
                # predicted IC_P (Pearson) at (W, h=1): era-weighted p3_M1t
                preds, wsum = {}, 0.0
                for era in P1ERA[per]:
                    ea, eb = {"1963-1989": ("1963-01-01", "1989-12-31"), "1990-2007": ("1990-01-01", "2007-12-31"),
                              "2008-2025": ("2008-01-01", "2025-12-31")}[era]
                    er = np.intersect1d(period_rows(dates1[s], ea, eb), rows)
                    wgt = float(len(er))
                    if wgt == 0:
                        continue
                    pp = PAR[ds][era]
                    s2 = pp["s_true_ann"] ** 2 / 12
                    g = S1.gamma(pp["theta1"], pp["comps"])
                    for vn, (gg, ss2, kap, rc) in {"p3_M1t": (g, s2, 0, 0),
                                                    "p3_M1t_commonality": (g, s2, pp["kappa"], pp["rho_c"]),
                                                    "static_only": (S1.gamma(0, ()), s2, 0, 0)}.items():
                        icp = S1.ic(ss2, gg, kap, rc, spearman=False)[WS1.index(W), 0]
                        preds[vn] = preds.get(vn, 0.0) + wgt * icp
                    wsum += wgt
                preds = {vn: v / wsum for vn, v in preds.items()}
                ic_real = np.nanmean(Rk["ic"][rows, 0])
                top_real = np.nanmean(Rk["top"][rows, 0]) * 12
                bot_real = np.nanmean(Rk["bot"][rows, 0]) * 12
                diff_vol = (pe["diff_mean_ann_gross"] / pe["diff_sr_gross"]) if pe.get("diff_sr_gross") else np.nan
                d = {"months": [a, b, pe["n_months"]],
                     "realized_overlay_mean_ann_gross_P1": pe["diff_mean_ann_gross"],
                     "realized_overlay_sharpe_gross_P1": pe["diff_sr_gross"],
                     "realized_overlay_sharpe_net_P1": pe.get("diff_sr_net"),
                     "realized_strategy_sharpe_gross_P1": pe["sr_gross"],
                     "realized_strategy_sharpe_net_P1": pe["sr_net"],
                     "turnover_per_month": pe.get("turnover_per_month"),
                     "rebuild_top10_minus_all_ann": top_real, "rebuild_bottom10_minus_all_ann": bot_real,
                     "realized_rank_ic_h1": ic_real,
                     "mapping_scale_sd_x_topkz_monthly": scale,
                     "mapping_check_overlay_from_realized_ic_ann": 12 * pearson_from_rank(ic_real) * scale}
                for vn, icp in preds.items():
                    ov = 12 * icp * scale
                    d[f"pred_{vn}_ic_pearson_h1"] = icp
                    d[f"pred_{vn}_overlay_mean_ann"] = ov
                    d[f"pred_{vn}_overlay_sharpe"] = ov / diff_vol if np.isfinite(diff_vol) and diff_vol > 0 else None
                    d[f"pred_{vn}_strategy_sharpe_gross"] = (pe["bench_mean_ann_gross"] + ov) / pe["vol_ann"]
                    nv("meta_predictions")
                metaP1[f"{s}|{u}|W{W}|{mp}"] = d
    res["D_P1_meta_overlay_predicted_vs_realized"] = metaP1
    log("P1 meta predictions: done")

    # ------------------------------------------------------------------ (D) P2 meta: top-10 z excess and the primary
    metaP2 = {}
    for lib_name in ("net", "gross"):
        for W in WS2:
            if (lib_name, W) not in R2:
                continue
            A = R2[(lib_name, W)]
            for per in ("eval_2008_2026", "design_pre2008"):
                rows = period_rows(dates2, *FORM2[per])
                n1 = A["n"][rows, 0]
                sd1 = A["sd_z"][rows, 0]
                zk = np.array([topk_z(n) if np.isfinite(n) else np.nan for n in n1])
                scale = np.nanmean(sd1 * zk)
                pp = PAR["p2lib_d"][P2ERA[per][0]]
                s2 = pp["s_true_ann"] ** 2 / 252
                icp_pred = S2.ic(s2, S2.gamma(pp["theta1"], pp["comps"]), spearman=False)[WS2.index(W), 0]
                icp_pred_c = S2.ic(s2, S2.gamma(pp["theta1"], pp["comps"]), pp["kappa"], pp["rho_c"],
                                   spearman=False)[WS2.index(W), 0]
                ic_real = np.nanmean(A["ic_z"][rows, 0])
                tz = A["top_z"][rows, 0]
                bz = A["bot_z"][rows, 0]
                rt = L1.nw(tz)
                rb = L1.nw(bz)
                metaP2[f"{lib_name}|W{W}|{per}"] = {
                    "realized_rank_ic_z_h1": ic_real,
                    "realized_top10_z_excess_per_month": rt["mean"], "realized_top10_z_excess_t": rt["t"],
                    "realized_bottom10_z_excess_per_month": rb["mean"], "realized_bottom10_z_excess_t": rb["t"],
                    "realized_top10_sharpe_equiv_gain_ann": rt["mean"] * np.sqrt(12),
                    "mapping_check_top10_from_realized_ic": pearson_from_rank(ic_real) * scale,
                    "pred_p3_static_top10_z_excess": icp_pred * scale if lib_name == "net" else None,
                    "pred_p3_static_commonality_top10_z_excess": icp_pred_c * scale if lib_name == "net" else None,
                    "pred_p3_static_sharpe_equiv_gain_ann": icp_pred * scale * np.sqrt(12) if lib_name == "net" else None,
                    "asymmetry_top_over_minus_bottom": rt["mean"] / (-rb["mean"]) if rb["mean"] and rb["mean"] < 0 else None}
                nv("meta_predictions")
    prim = P2META["primary"]
    base = P2META["baselines"]
    metaP2["primary_realized"] = {
        "config": prim["config"], "sharpe_net": prim["sharpe"], "sharpe_gross": prim["sharpe_gross"],
        "random_top10_gross_mean": base["b_random_top10"]["sharpe_gross_mean"],
        "random_top10_net_mean": base["b_random_top10"]["sharpe_net_mean"],
        "equal_weight_all_gross": base["a_equal_weight_all"]["sharpe_gross"],
        "equal_weight_all_net": base["a_equal_weight_all"]["sharpe"],
        "expanding_top10_net": base["c_expanding_window_top10"]["sharpe"],
        "spy_net": base["d_spy_buy_hold"]["sharpe"], "sixty_forty_net": base["e_60_40_spy_ief"]["sharpe"],
        "realized_selection_gain_gross_vs_random": prim["sharpe_gross"] - base["b_random_top10"]["sharpe_gross_mean"],
        "cost_pct_per_year": prim["cost_pct_per_year"], "turnover_per_year": prim["turnover_per_year"],
        "P2V_primary_net_ci95_block6": P2V["attacks"]["inference_primary"]["block_6"]["primary_net_ci95"],
        "P2V_primary_gross_ci95_block6": P2V["attacks"]["inference_primary"]["block_6"]["primary_gross_ci95"]}
    gW = P2META["grid_summary"]["marginal"]["W"]
    metaP2["grid_mean_sharpe_by_W"] = {w: {"net": gW[w]["mean_sharpe_net"], "gross": gW[w]["mean_sharpe_gross"]}
                                       for w in gW}
    res["D_P2_meta_predicted_vs_realized"] = metaP2
    log("P2 meta predictions: done")

    # ------------------------------------------------------------------ (D) P3's own plug-in meta-IR vs realized
    p3m = {}
    for ds in ("osap_m", "jkp_m"):
        for era, e in P3PRED["realized"][ds].items():
            lin = e["linear"]
            p3m[f"{ds}|{era}"] = {
                "P3_predicted_same_era_IR_meta_gross": e["predicted_same_era"]["IR_meta_gross"],
                "P3_predicted_prev_era_IR_meta_gross": (e.get("predicted_from_previous_era") or {}).get("IR_meta_gross"),
                "P3_predicted_W_opt_months": e["predicted_same_era"]["W_opt_months"],
                "realized_W1_local_gross": lin.get("W1_local", {}).get("gross", {}).get("sharpe"),
                "realized_W1_local_gross_t": lin.get("W1_local", {}).get("gross", {}).get("t_nw"),
                "realized_W6_local_gross": lin.get("W6_local", {}).get("gross", {}).get("sharpe"),
                "realized_W12_local_gross": lin.get("W12_local", {}).get("gross", {}).get("sharpe"),
                "realized_W1_local_net": lin.get("W1_local", {}).get("net", {}).get("sharpe"),
                "ratio_realized_W1_over_predicted": (lin.get("W1_local", {}).get("gross", {}).get("sharpe") or np.nan)
                / e["predicted_same_era"]["IR_meta_gross"]}
    res["D_P3_plugin_meta_IR_vs_realized_linear"] = {"rows": p3m, "note": "P3V: plug-in meta-IRs are biased up "
                                                     "10-100% (small-sample bias); the 2008-25 gross figures come from "
                                                     "the one-month lag-1 term"}

    # ------------------------------------------------------------------ (E) what is missing: fits to realized surfaces
    fits = {}
    plan = [(("osap", "la", "mean"), ["era_1963_1989", "era_1990_2007", "era_2008_2025", "eval_1990_2025",
                                      "full_1963_2025"]),
            (("osap", "pit", "mean"), ["eval_1990_2025", "era_2008_2025"]),
            (("jkp", "la", "mean"), ["era_1963_1989", "era_1990_2007", "era_2008_2025", "eval_1990_2025"]),
            (("osap", "la", "tstat"), ["eval_1990_2025", "era_2008_2025"]),
            (("osap", "la", "tstat_zt"), ["era_1990_2007", "era_2008_2025", "eval_1990_2025"]),
            (("jkp", "la", "tstat_zt"), ["era_2008_2025", "eval_1990_2025"])]
    if QUICK:
        plan = [(("osap", "la", "mean"), ["era_2008_2025"]), (("jkp", "la", "mean"), ["era_2008_2025"])]
    for key, pers in plan:
        if key not in fits_input:
            continue
        s = key[0]
        for per in pers:
            rows = period_rows(dates1[s], *P1PER[per])
            fb = fit_block(S1, MODELS1, fits_input[key], rows, rng, label=f"{'|'.join(key)}|{per}")
            fits[f"{'|'.join(key)}|{per}"] = fb
    plan2 = [(("p2", "net", "ic_z"), ["eval_2008_2026", "design_pre2008"]),
             (("p2", "gross", "ic_z"), ["eval_2008_2026", "design_pre2008"])]
    if QUICK:
        plan2 = [(("p2", "gross", "ic_z"), ["eval_2008_2026"])]
    for key, pers in plan2:
        if key not in fits_input:
            continue
        for per in pers:
            rows = period_rows(dates2, *FORM2[per])
            th1 = PAR["p2lib_d"][P2ERA[per][0]]["theta1"]
            fb = fit_block(S2, MODELS2, fits_input[key], rows, rng, th1_fixed=th1, label=f"{'|'.join(key)}|{per}")
            fits[f"{'|'.join(key)}|{per}"] = fb

    # one (S_loc, tau) check: P3's tau inserted into the surface fit (M1 with tau fixed) vs free M1 and vs the CV best
    for fk, fb in fits.items():
        parts = fk.split("|")
        if parts[0] in ("osap", "jkp"):
            ds, per = f"{parts[0]}_m", parts[-1]
            eras = P1ERA[per]
            if len(eras) != 1:
                continue
            p = PAR[ds][eras[0]]
            Y, SE = fb["realized_mean_surface"], fb["realized_se_surface"]
            names = [n for n in MODELS1["M1_one_AR"] if n not in ("tf",)]
            fixed = {"tf": p["tau_months"]}
            r = fit_surface(S1, names, Y, SE, starts_for(names)[:2], fixed=fixed)
            # exact P3 prediction (no refit) chi2
            s2 = p["s_true_ann"] ** 2 / 12
            P3S = S1.ic(s2, S1.gamma(p["theta1"], p["comps"]))
            ok = np.isfinite(Y) & np.isfinite(SE)
            chi_p3 = float(np.nansum(((P3S - Y) / SE)[ok] ** 2))
            fb["one_S_tau_check"] = {"P3_tau_months": p["tau_months"], "P3_S_loc": p["S_loc"],
                                     "chi2_diag_P3_prediction_no_refit": chi_p3,
                                     "chi2_diag_M1_with_P3_tau_amplitudes_refit": r["chi2"] if r else None,
                                     "chi2_diag_M1_free": fb["models"].get("M1_one_AR", {}).get("chi2_diag"),
                                     "chi2_diag_cv_selected_model": fb["models"].get(fb["cv_selected"], {}).get("chi2_diag"),
                                     "params_M1_with_P3_tau": describe_fit(names, r["x"], fixed=fixed) if r else None}
            nv("surface_fits", 1)
        elif parts[0] == "p2" and parts[1] == "net":
            p = PAR["p2lib_d"][P2ERA[parts[-1]][0]]
            Y, SE = fb["realized_mean_surface"], fb["realized_se_surface"]
            P3S = S2.ic(p["s_true_ann"] ** 2 / 252, S2.gamma(p["theta1"], p["comps"]))
            ok = np.isfinite(Y) & np.isfinite(SE)
            fb["one_S_tau_check"] = {"P3_static_sd_ann": p["s_true_ann"], "P3_A": p["A"],
                                     "chi2_diag_P3_prediction_no_refit": float(np.nansum(((P3S - Y) / SE)[ok] ** 2)),
                                     "chi2_diag_M0_static_refit": fb["models"].get("M0_static", {}).get("chi2_diag"),
                                     "fitted_static_sd_M0": _g(fb, "models", "M0_static", "params", "static_sharpe_sd_ann"),
                                     "chi2_diag_cv_selected_model": fb["models"].get(fb["cv_selected"], {}).get("chi2_diag")}

    # era-straddle diagnostic for long windows (OSAP LA, trailing mean): does the long-W IC come from windows that
    # reach into the previous era?
    strad = {}
    if ("osap", "la", "mean", 120) in R1:
        d1 = dates1["osap"]
        for W in (60, 120):
            ic = R1[("osap", "la", "mean", W)]["ic"]
            for era, (a, b) in {"2008_2025": ("2008-01-01", "2025-12-31"), "1990_2007": ("1990-01-01", "2007-12-31")}.items():
                rows = period_rows(d1, a, b)
                cut = pd.Timestamp(a) + pd.DateOffset(months=W)
                straddle = rows[d1[rows] < cut]
                inside = rows[d1[rows] >= cut]
                out = {}
                for lab, rr in (("window_reaches_previous_era", straddle), ("window_inside_era", inside)):
                    if len(rr) < 24:
                        continue
                    out[lab] = {"n": int(len(rr)), "ic_h1": L1.nw(ic[rr, 0]),
                                "ic_mean_h1_12": L1.nw(np.nanmean(ic[rr, :12], 1), lags=12),
                                "ic_mean_h13_36": L1.nw(np.nanmean(ic[rr, 12:], 1), lags=24)}
                strad[f"W{W}|{era}"] = out
                nv("diagnostics")
    # seasonality: W=1 IC at h = 12, 24, 36 vs neighbouring non-seasonal horizons
    seas = {}
    for (s, u) in (("osap", "la"), ("osap", "pit"), ("jkp", "la")):
        if (s, u, "mean", 1) not in R1:
            continue
        ic = R1[(s, u, "mean", 1)]["ic"]
        for per in ("full_1963_2025", "eval_1990_2025", "era_2008_2025"):
            rows = period_rows(dates1[s], *P1PER[per])
            sea = np.nanmean(ic[rows][:, [11, 23, 35]], 1)
            non = np.nanmean(ic[rows][:, [h - 1 for h in range(10, 37) if h not in (12, 24, 36) and h not in (11, 13, 23, 25, 35)]], 1)
            dd = sea - non
            seas[f"{s}|{u}|{per}"] = {"seasonal_h12_24_36": L1.nw(sea, lags=12), "nonseasonal_h10_36": L1.nw(non, lags=12),
                                      "difference": L1.nw(dd, lags=12)}
            nv("diagnostics")
    # the one-month term: W = 1 rank IC at h = 1 versus h = 2..11 (same formation months)
    spike = {}
    for (s, u) in (("osap", "la"), ("osap", "pit"), ("jkp", "la")):
        if (s, u, "mean", 1) not in R1:
            continue
        ic = R1[(s, u, "mean", 1)]["ic"]
        for per in ("era_1963_1989", "era_1990_2007", "era_2008_2025", "eval_1990_2025"):
            if p1_json_ic(s, u, "mean", 1, per)[0] is None:
                continue
            rows = period_rows(dates1[s], *P1PER[per])
            h1 = ic[rows, 0]
            h211 = np.nanmean(ic[rows, 1:11], 1)
            spike[f"{s}|{u}|{per}"] = {"ic_W1_h1": L1.nw(h1), "ic_W1_h2_11": L1.nw(h211, lags=12),
                                       "spike_h1_minus_h2_11": L1.nw(h1 - h211, lags=12)}
            nv("diagnostics")
    # portfolio form: top-10 excess return by horizon (lagged selection profile), OSAP PIT and JKP LA, W = 1, 6, 12
    lagprof = {}
    for (s, u) in (("osap", "pit"), ("osap", "la"), ("jkp", "la")):
        for W in (1, 6, 12, 120):
            if (s, u, "mean", W) not in R1:
                continue
            top = R1[(s, u, "mean", W)]["top"]
            for per in ("eval_1990_2025", "era_2008_2025"):
                rows = period_rows(dates1[s], *P1PER[per])
                prof = []
                for j, h in enumerate(HS1[:24]):
                    r_ = L1.nw(top[rows, j] * 12)
                    prof.append({"h": h, "ann_mean": r_["mean"], "t": r_["t"]})
                # gated persistence: consecutive significant horizons from h = 1
                run = 0
                for q in prof:
                    if q["t"] is not None and np.isfinite(q["t"]) and q["t"] > 1.96:
                        run += 1
                    else:
                        break
                lagprof[f"{s}|{u}|W{W}|{per}"] = {"profile": prof[:13] + [prof[17], prof[23]],
                                                 "consecutive_significant_months_from_h1": run,
                                                 "mean_ann_h1": prof[0]["ann_mean"],
                                                 "mean_ann_h2_6": float(np.nanmean([q["ann_mean"] for q in prof[1:6]])),
                                                 "mean_ann_h7_12": float(np.nanmean([q["ann_mean"] for q in prof[6:12]])),
                                                 "mean_ann_h13_24": float(np.nanmean([q["ann_mean"] for q in prof[12:24]]))}
                nv("diagnostics")
    p2prof = {}
    for lib_name in ("net", "gross"):
        for W in (21, 126, 1260):
            if (lib_name, W) not in R2:
                continue
            A = R2[(lib_name, W)]
            rows = period_rows(dates2, *FORM2["eval_2008_2026"])
            p2prof[f"{lib_name}|W{W}"] = {
                "top10_z_excess_by_h": [L1.nw(A["top_z"][rows, j])["mean"] for j in range(len(HS2))],
                "top10_z_excess_t_by_h": [L1.nw(A["top_z"][rows, j])["t"] for j in range(len(HS2))],
                "bottom10_z_excess_by_h": [L1.nw(A["bot_z"][rows, j])["mean"] for j in range(len(HS2))],
                "rank_ic_z_by_h": [float(np.nanmean(A["ic_z"][rows, j])) for j in range(len(HS2))]}
            nv("diagnostics")
    tst = {fk: time_scale_row(fk, fb) for fk, fb in fits.items()}
    res["E_missing_pieces"] = {"time_scales_table": tst,
                               "units_check_standardised_target": units_check(res, fits),
                               "surface_fits": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                                                for k, v in fits.items()},
                               "one_month_spike_W1": spike,
                               "era_straddle_long_windows": strad, "seasonality_W1": seas,
                               "lagged_selection_top10_profiles": lagprof, "p2_top_bottom_profiles_eval": p2prof}
    for k, v in res["E_missing_pieces"]["surface_fits"].items():
        v["realized_mean_surface"] = None   # full surfaces already in section C tables
        v["realized_se_surface"] = None
    res["D_summary_predicted_vs_realized"] = meta_summary(res, metaP1)
    log("fits and diagnostics: done")

    # ------------------------------------------------------------------ assemble verdicts, answers, literature
    res["verdict_one_S_tau"] = build_verdicts(res, fits)
    res["F_answers"] = build_answers(res, fits, lagprof, metaP1, metaP2, tst, spike, seas)
    res["G_literature"] = literature(res, fits, tst, lagprof)
    res["verifier_corrections_applied"] = verifier_notes()
    res["n_variants"] = int(sum(NV.values()))
    res["n_variants_breakdown"] = dict(NV)
    res["runtime_s"] = time.time() - T0
    res["caveats"] = caveats()
    p = RES / f"{NAME}.json"
    p.write_text(json.dumps(r4(L3.clean_json(res)), indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    log(f"saved {p} ({p.stat().st_size / 1e6:.2f} MB); n_variants {res['n_variants']}")


# ============================================================================ verdict / answers / literature builders
def _g(d, *ks, default=None):
    for k in ks:
        if d is None:
            return default
        d = d.get(k) if isinstance(d, dict) else None
    return default if d is None else d


def build_verdicts(res, fits):
    out = {}
    c1 = res["C_P1_theory_vs_realized"]
    for key, c in c1.items():
        v = c["variants"]["p3_M1t"]
        labs = c["bucket_labels"]
        zz = dict(zip(labs, v["z"]))
        worst = sorted(zz.items(), key=lambda kv: -abs(kv[1]) if kv[1] is not None and np.isfinite(kv[1]) else 0)[:4]
        out[key] = {"p3_M1t_wald_p": v["p_wald"], "p3_M1t_rmse": v["rmse_cells"],
                    "p3_M1t_mean_residual": v["mean_residual_cells"],
                    "largest_bucket_z": [[k_, float(z_)] for k_, z_ in worst],
                    "best_variant_by_rmse": min(c["variants"], key=lambda vn: c["variants"][vn]["rmse_cells"]),
                    "explained": bool(v["p_wald"] is not None and v["p_wald"] > 0.05)}
    for key, c in res["C_P2_theory_vs_realized"].items():
        v = c["variants"]["p3_M1t"]
        out[f"p2|{key}"] = {"p3_M1t_wald_p": v["p_wald"], "p3_M1t_rmse": v["rmse_cells"],
                            "p3_M1t_mean_residual": v["mean_residual_cells"],
                            "explained": bool(v["p_wald"] is not None and v["p_wald"] > 0.05)}
    for fk, fb in fits.items():
        out[f"fit|{fk}"] = {"cv_selected": fb["cv_selected"],
                            "cv_delta_single_AR_vs_best": _g(fb, "cv", "M1_one_AR", "delta_vs_best")}
    return out


def _b(fb, mn, k):
    """Bootstrap median and 95% CI (plus sign share / bound shares) of one fitted parameter; None if absent."""
    b = _g(fb, "bootstrap", mn, "params", k)
    if not b:
        return None
    out = {"median": b["median"], "ci95": b["ci95"]}
    for kk in ("frac_positive", "frac_at_lower_bound", "frac_at_upper_bound"):
        if kk in b:
            out[kk] = b[kk]
    full = _g(fb, "models", mn, "params", k)
    if full is not None:
        out["full_sample_fit"] = full
    return out


def _fmt(b, nd=2):
    """'median [lo, hi]' for a bootstrap summary, 'n/a' if missing."""
    if not b or b.get("median") is None:
        return "n/a"
    lo, hi = b["ci95"]
    return f"{b['median']:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def _n(x, fmt=".3f"):
    """Format a number, 'n/a' if missing or not finite."""
    if x is None:
        return "n/a"
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return "n/a"
    return format(xf, fmt) if math.isfinite(xf) else "n/a"


def time_scale_row(fk, fb):
    """Which time scales the realized surface needs (one fit block): CV-selected model, bootstrap CIs of the lag-1
    term, static dispersion, one-AR lifetime, 12-month seasonal term and the (never CV-selected) two-AR model."""
    sel = fb["cv_selected"]
    boot = fb["bootstrap"]
    rich = next((m for m in boot if m.startswith("M2")), None)
    one = "M1_one_AR"
    selp = _g(fb, "models", sel, "params", default={})
    row = {"n_formations": fb["n_formations"], "cv_selected": sel, "cv_best_raw": fb["cv_best_raw"],
           "cv_delta_vs_best_and_se": {m: [c["delta_vs_best"], c["se_delta"]] for m, c in fb["cv"].items()},
           "static_S_sd_ann": _b(fb, sel, "static_sharpe_sd_ann"),
           "lag1_theta1": _b(fb, sel, "theta1_lag1")}
    fast_src = sel if "fast_tau_months" in selp else one
    prof = _g(fb, "profiles", "one_AR_tau", default=[])
    row["fast_AR"] = {"in_cv_selected_model": "fast_tau_months" in selp, "source_model": fast_src,
                      "S_signed_ann": _b(fb, fast_src, "fast_S_signed_ann"),
                      "tau_months": _b(fb, fast_src, "fast_tau_months"),
                      "profile_best_tau_months": (min(prof, key=lambda r: r["chi2_diag"])["fast_tau_months"]
                                                  if prof else None)}
    if rich:
        seas_src = sel if "seasonal_12m_autocorr" in selp else rich
        if _b(fb, seas_src, "seasonal_12m_autocorr"):
            row["seasonal_12m"] = {"in_cv_selected_model": "seasonal_12m_autocorr" in selp, "source_model": seas_src,
                                   "autocorr": _b(fb, seas_src, "seasonal_12m_autocorr")}
        profs = _g(fb, "profiles", "slow_tau", default=[])
        row["two_AR_model"] = {
            "model": rich, "cv_selected": sel == rich,
            "cv_chi2_minus_selected": _g(fb, "cv", rich, "cv_chi2", default=np.nan) - _g(fb, "cv", sel, "cv_chi2",
                                                                                        default=np.nan),
            "fast_S_signed_ann": _b(fb, rich, "fast_S_signed_ann"), "fast_tau_months": _b(fb, rich, "fast_tau_months"),
            "slow_S_signed_ann": _b(fb, rich, "slow_S_signed_ann"), "slow_tau_months": _b(fb, rich, "slow_tau_months"),
            "profile_best_slow_tau_months": (min(profs, key=lambda r: r["chi2_diag"])["slow_tau_months"]
                                             if profs else None)}
    parts = fk.split("|")
    if parts[0] in ("osap", "jkp") and len(P1ERA.get(parts[-1], [])) == 1:
        p = PAR[f"{parts[0]}_m"][P1ERA[parts[-1]][0]]
        row["P3_reference_same_era"] = {"theta1": p["theta1"], "tau_months": p["tau_months"], "tau_CI95": p["tau_CI95"],
                                        "S_loc": p["S_loc"], "S_loc_CI95": p["S_loc_CI95"],
                                        "static_sd_noise_corrected": p["s_true_ann"], "p_LR_A0_P3V": p.get("p_LR_A0")}
    if "one_S_tau_check" in fb:
        row["one_S_tau_check"] = fb["one_S_tau_check"]
    # one-line summary
    bits = [f"CV selects {sel}"]
    if row["lag1_theta1"]:
        bits.append(f"lag-1 theta1 {_fmt(row['lag1_theta1'], 3)}")
    bits.append(f"static Sharpe sd {_fmt(row['static_S_sd_ann'], 2)}")
    fa = row["fast_AR"]
    if fa["tau_months"]:
        bits.append(("" if fa["in_cv_selected_model"] else "[not selected] ") +
                    f"one AR: tau {_fmt(fa['tau_months'], 1)} m, S {_fmt(fa['S_signed_ann'], 2)}")
    if row.get("seasonal_12m"):
        bits.append(("" if row["seasonal_12m"]["in_cv_selected_model"] else "[not selected] ") +
                    f"12-month seasonal {_fmt(row['seasonal_12m']['autocorr'], 3)}")
    tw = row.get("two_AR_model")
    if tw and tw["slow_S_signed_ann"]:
        bits.append(("" if tw["cv_selected"] else "[not selected] ") +
                    f"two AR: fast tau {_fmt(tw['fast_tau_months'], 1)} m (S {_fmt(tw['fast_S_signed_ann'], 2)}), "
                    f"slow tau {_fmt(tw['slow_tau_months'], 0)} m (S {_fmt(tw['slow_S_signed_ann'], 2)})")
    row["summary"] = "; ".join(bits)
    return row


def units_check(res, fits):
    """Is the 2008-25 long-window excess a raw-unit effect (vol heterogeneity x positive mean premia)?  Same P3
    comparison for the trailing mean (raw target), the t-stat (raw target) and the fully standardised version (t-stat
    predictor, target r(t+h) / sd24(t))."""
    out = {}
    c1 = res["C_P1_theory_vs_realized"]
    lab = "W60_120|h13_35_nonseasonal"
    for s in ("osap", "jkp"):
        for per in ("era_1963_1989", "era_1990_2007", "era_2008_2025", "eval_1990_2025"):
            d = {}
            for p in ("mean", "tstat", "tstat_zt"):
                c = c1.get(f"{s}|la|{p}|{per}")
                if not c:
                    continue
                v = c["variants"]["p3_M1t"]
                zz = dict(zip(c["bucket_labels"], v["z"]))
                rr = dict(zip(c["bucket_labels"], c["realized"]))
                pp = dict(zip(c["bucket_labels"], v["predicted"]))
                fb = fits.get(f"{s}|la|{p}|{per}")
                d[p] = {"p3_M1t_wald_p": v["p_wald"], "share_explained": v["share_realized_explained"],
                        "long_W_realized": rr.get(lab), "long_W_predicted": pp.get(lab), "long_W_z": zz.get(lab),
                        "short_W_h1_z": zz.get("W1_3|h1"),
                        "fit_cv_selected": fb["cv_selected"] if fb else None,
                        "fit_static_S_sd_ann": _b(fb, fb["cv_selected"], "static_sharpe_sd_ann") if fb else None}
            if d:
                d["bucket"] = lab
                out[f"{s}|la|{per}"] = d
    return out


def meta_summary(res, metaP1):
    """Across windows W: realized vs predicted top-10 overlay (gross) and strategy Sharpe; best W by each."""
    out = {}
    groups = {}
    for k, d in metaP1.items():
        s, u, w, mp = k.split("|")
        groups.setdefault((s, u, mp), []).append((int(w[1:]), d))

    def arr(L, key):
        return np.array([np.nan if d.get(key) is None else d[key] for _, d in L], dtype=float)

    for (s, u, mp), L in groups.items():
        L.sort(key=lambda t: t[0])
        Ws = [w for w, _ in L]
        ro, mo, po = (arr(L, "realized_overlay_mean_ann_gross_P1"), arr(L, "mapping_check_overlay_from_realized_ic_ann"),
                      arr(L, "pred_p3_M1t_overlay_mean_ann"))
        rs, ps, rn = (arr(L, "realized_strategy_sharpe_gross_P1"), arr(L, "pred_p3_M1t_strategy_sharpe_gross"),
                      arr(L, "realized_strategy_sharpe_net_P1"))
        ok = np.isfinite(ro) & np.isfinite(po)
        out[f"{s}|{u}|{mp}"] = {
            "W": Ws, "overlay_gross_ann_realized": ro, "overlay_gross_ann_mapping_from_realized_ic": mo,
            "overlay_gross_ann_pred_p3_M1t": po,
            "ratio_mean_realized_over_pred_overlay": float(np.nanmean(ro) / np.nanmean(po)),
            "ratio_mean_realized_over_mapping_overlay": float(np.nanmean(ro) / np.nanmean(mo)),
            "corr_across_W_realized_vs_pred_overlay": (float(np.corrcoef(ro[ok], po[ok])[0, 1]) if ok.sum() > 2 else None),
            "strategy_sharpe_gross_realized": rs, "strategy_sharpe_gross_pred_p3_M1t": ps,
            "strategy_sharpe_net_realized": rn,
            "mean_err_strategy_sharpe_gross_realized_minus_pred": float(np.nanmean(rs - ps)),
            "mean_abs_err_strategy_sharpe_gross": float(np.nanmean(np.abs(rs - ps))),
            "best_W_realized_gross": Ws[int(np.nanargmax(rs))] if np.isfinite(rs).any() else None,
            "best_W_pred_gross": Ws[int(np.nanargmax(ps))] if np.isfinite(ps).any() else None,
            "best_W_realized_net": Ws[int(np.nanargmax(rn))] if np.isfinite(rn).any() else None}
        nv("meta_predictions")
    return out


def build_answers(res, fits, lagprof, metaP1, metaP2, tst, spike, seas):
    """Plain-language answers; every number is read from the results computed above."""
    A = {"time_scales_from_surface_fits": {k: v.get("summary") for k, v in tst.items()}}
    ts = lambda k, *p: _g(tst, k, *p)  # noqa: E731
    sp = lambda k, f="ic_W1_h1", g="mean": _g(spike, k, f, g)  # noqa: E731
    lp = lambda k, f: _g(lagprof, k, f)  # noqa: E731
    ver = res["verdict_one_S_tau"]
    c2 = res["C_P2_theory_vs_realized"]

    # ---- one (S_loc, tau)?
    lab = {"osap|la|mean": "OSAP LA", "osap|pit|mean": "OSAP PIT", "jkp|la|mean": "JKP LA"}
    ok_l, rej_l = [], []
    for k, v in ver.items():
        parts = k.split("|")
        if len(parts) != 4 or "|".join(parts[:3]) not in lab:
            continue
        txt = f"{lab['|'.join(parts[:3])]} {parts[3].split('_', 1)[1].replace('_', '-')} (p {_n(v['p3_M1t_wald_p'])})"
        (ok_l if v["explained"] else rej_l).append(txt)
    ok_z, rej_z = [], []
    for k, v in ver.items():
        parts = k.split("|")
        if len(parts) != 4 or parts[2] != "tstat_zt":
            continue
        txt = f"{parts[0].upper()} {parts[3].split('_', 1)[1].replace('_', '-')} (p {_n(v['p3_M1t_wald_p'])})"
        (ok_z if v["explained"] else rej_z).append(txt)
    uc = _g(res, "E_missing_pieces", "units_check_standardised_target", "osap|la|era_2008_2025", default={})
    st08 = ts("osap|la|mean|era_2008_2025", "static_S_sd_ann")
    p3s08 = PAR["osap_m"]["2008-2025"]["s_true_ann"]
    sel_models = sorted({v["cv_selected"] for v in tst.values()})
    two_sel = [k for k, v in tst.items() if _g(v, "two_AR_model", "cv_selected")]
    neg_slow = [k for k, v in tst.items() if k.startswith(("osap", "jkp")) and
                (_g(v, "two_AR_model", "slow_S_signed_ann", "ci95") or [0, 1])[1] < 0]
    n_p1 = sum(1 for k in tst if k.startswith(("osap", "jkp")))
    # P3's tau inserted, amplitudes (static, lag-1, AR) refit: how much of P3's misfit is amplitudes, not time scale?
    amp = {}
    for k, v in tst.items():
        oc = v.get("one_S_tau_check") or {}
        c0, c1_, cs = (oc.get("chi2_diag_P3_prediction_no_refit"), oc.get("chi2_diag_M1_with_P3_tau_amplitudes_refit"),
                       oc.get("chi2_diag_cv_selected_model"))
        if None in (c0, c1_, cs) or not k.startswith(("osap", "jkp")):
            continue
        pr_ = oc.get("params_M1_with_P3_tau") or {}
        ref = v.get("P3_reference_same_era") or {}
        den = c0 - min(cs, c1_)
        amp[k] = {"share_of_P3_misfit_removed_by_amplitudes_at_P3_tau": (c0 - c1_) / den if den > 0 else None,
                  "P3_tau_months": oc.get("P3_tau_months"),
                  "static_S_sd": [ref.get("static_sd_noise_corrected"), pr_.get("static_sharpe_sd_ann")],
                  "AR_S_loc": [ref.get("S_loc"), pr_.get("fast_S_signed_ann")],
                  "theta1": [ref.get("theta1"), pr_.get("theta1_lag1")]}
    A["amplitudes_vs_time_scale_P3_vs_surface"] = {"note": "pairs are [P3, surface fit with P3's tau fixed]", **amp}
    shares = [v["share_of_P3_misfit_removed_by_amplitudes_at_P3_tau"] for v in amp.values()
              if v["share_of_P3_misfit_removed_by_amplitudes_at_P3_tau"] is not None]
    z_zt = _g(uc, "tstat_zt", "long_W_z")
    if z_zt is None:
        unit_txt = "the fully standardised surface was not computed"
    elif z_zt > 2:
        unit_txt = (f"it survives vol-scaling of the predictor (z {_n(_g(uc, 'tstat', 'long_W_z'), '.1f')}) and of both "
                    f"predictor and target (z {_n(z_zt, '.1f')}), so it is not a raw-unit artifact")
    else:
        unit_txt = (f"vol-scaling the predictor leaves z {_n(_g(uc, 'tstat', 'long_W_z'), '.1f')}, but with both predictor "
                    f"and target vol-scaled it falls to z {_n(z_zt, '.1f')}, so much of it is a raw-unit effect")
    ucall = _g(res, "E_missing_pieces", "units_check_standardised_target", default={})
    zt_pos = [f"{k.split('|')[0].upper()} {k.split('|')[2].split('_', 1)[1].replace('_', '-')} "
              f"(z {_n(_g(v, 'tstat_zt', 'long_W_z'), '.1f')})" for k, v in ucall.items()
              if "1963" not in k and (_g(v, "tstat_zt", "long_W_z") or 0) > 2]
    zt_pre = [f"{k.split('|')[0].upper()} {k.split('|')[2].split('_', 1)[1].replace('_', '-')} z "
              f"{_n(_g(v, 'tstat', 'long_W_z'), '.1f')} -> {_n(_g(v, 'tstat_zt', 'long_W_z'), '.1f')}"
              for k, v in ucall.items() if (_g(v, "tstat", "long_W_z") or 0) < -2
              and _g(v, "tstat_zt", "long_W_z") is not None]
    zt_txt = (f" In the theory's own units (vol-scaled predictor and target) the long-window plateau is above P3's "
              f"prediction in {', '.join(zt_pos) if zt_pos else 'no block'}, while the pre-2008 long-window deficits seen "
              f"with the t-stat predictor and raw targets vanish when only the target is vol-scaled "
              f"({'; '.join(zt_pre) if zt_pre else 'n/a'}): after 1990 P3's noise-corrected static dispersion is too "
              f"small, and before 2008 the raw-unit deficit is target-vol noise.")
    a63 = amp.get("osap|la|mean|era_1963_1989", {})
    j63a = amp.get("jkp|la|mean|era_1963_1989", {})

    def pair(d, k, i):
        v = d.get(k) if d else None
        return v[i] if isinstance(v, (list, tuple)) and len(v) > i else None

    slow_taus = [_g(tst, k, "two_AR_model", "slow_tau_months", "median") for k in neg_slow]
    slow_taus = [x for x in slow_taus if x is not None]
    A["one_S_tau_explains_surface"] = (
        f"Partly. P3's single (S_loc, tau) per data set x era, with its static dispersion and lag-1 term, passes the "
        f"bucket Wald test for {', '.join(ok_l)}; it is rejected for {', '.join(rej_l)}. In the theory's own units "
        f"(vol-scaled predictor and target, LA universe) it passes only for {', '.join(ok_z) if ok_z else 'none'} and is "
        f"rejected for {', '.join(rej_z) if rej_z else 'none'}: in these units the realized surface lies above P3's "
        f"prediction almost everywhere, and some raw-unit passes happen because target-vol noise lowers the realized IC "
        f"across the surface, toward P3's lower prediction. "
        f"The time scale is not what is wrong: with P3's tau held fixed and only the amplitudes (static dispersion, "
        f"lag-1 term, AR amplitude) refit, {_n(min(shares) if shares else None, '.0%')}-"
        f"{_n(max(shares) if shares else None, '.0%')} of P3's misfit disappears in the single-era fits, and across "
        f"{len(tst)} surface fits the CV-selected models are {', '.join(sel_models)} (a two-AR model is selected in "
        f"{len(two_sel)}). What is missing: (1) the level of the long-window plateau after 2008: OSAP LA "
        f"W = 60-120, h = 13-35 realized {_n(_g(uc, 'mean', 'long_W_realized'))} vs predicted "
        f"{_n(_g(uc, 'mean', 'long_W_predicted'))} (z {_n(_g(uc, 'mean', 'long_W_z'), '.1f')}); {unit_txt}; the surface "
        f"wants a static Sharpe dispersion of {_fmt(st08, 2)} where P3's noise-corrected estimate is {p3s08:.2f}."
        f"{zt_txt} "
        f"(2) A 12-month seasonal term before 2008 (OSAP only). (3) Before 1990 larger local amplitudes at P3's own "
        f"lifetime: OSAP AR S_loc {_n(pair(a63, 'AR_S_loc', 1), '.2f')} vs P3 {_n(pair(a63, 'AR_S_loc', 0), '.2f')}, "
        f"JKP {_n(pair(j63a, 'AR_S_loc', 1), '.2f')} vs {_n(pair(j63a, 'AR_S_loc', 0), '.2f')} (with JKP static "
        f"dispersion {_n(pair(j63a, 'static_S_sd', 1), '.2f')} vs {_n(pair(j63a, 'static_S_sd', 0), '.2f')}). "
        f"A slow negative component (reversal with lifetime about "
        f"{_n(min(slow_taus) if slow_taus else None, '.0f')}-{_n(max(slow_taus) if slow_taus else None, '.0f')} months) "
        f"improves the in-sample fit and its amplitude CI is below zero in {len(neg_slow)} of {n_p1} P1 fits, but it "
        f"never survives blocked cross-validation. So the data support two clocks: a fast one (the one-month term, plus "
        f"a few-month AR component before 2008) and a slow one that is indistinguishable from static within 10 years.")
    A["slow_negative_component_fits"] = neg_slow

    # ---- optimal W and meta-strategy gross Sharpe: predicted vs realized
    cw = res["C_P1_theory_vs_realized"]
    msum = res.get("D_summary_predicted_vs_realized", {})

    def optw(k):
        o_ = _g(cw, k, "optimal_W") or {}
        W = o_.get("realized_argmax_h1")
        fr = _g(o_, "realized_argmax_h1_boot_freq", f"W{W}") if W else None
        return (f"{k.split('|')[0].upper()} {k.split('|')[1].upper()} {k.split('|')[3].split('_', 1)[1].replace('_', '-')}: "
                f"realized W = {W} (bootstrap share {_n(fr, '.0%')}), P3 W = {_g(o_, 'predicted_argmax_h1', 'p3_M1t')}")

    def msx(k):
        m = msum.get(k) or {}
        return (f"{k.split('|')[0].upper()} {k.split('|')[1].upper()} {k.split('|')[2].split('_', 1)[1].replace('_', '-')}: "
                f"mean error realized - P3 {_n(m.get('mean_err_strategy_sharpe_gross_realized_minus_pred'), '+.2f')}, "
                f"correlation across W {_n(m.get('corr_across_W_realized_vs_pred_overlay'), '.2f')}, best W realized "
                f"{m.get('best_W_realized_gross')} vs P3 {m.get('best_W_pred_gross')}")
    plr = [1.0 / v["ratio_realized_W1_over_predicted"] for k, v in
           _g(res, "D_P3_plugin_meta_IR_vs_realized_linear", "rows", default={}).items()
           if "2008" in k and v.get("ratio_realized_W1_over_predicted")]
    pl_txt = f"{min(plr):.1f}-{max(plr):.1f}x" if plr else "n/a x"
    A["optimal_W_and_meta_sharpe"] = (
        "Optimal window at h = 1 (argmax of the realized IC): " +
        "; ".join(optw(k) for k in ("osap|la|mean|eval_1990_2025", "osap|pit|mean|eval_1990_2025",
                                    "jkp|la|mean|eval_1990_2025", "osap|la|mean|era_2008_2025",
                                    "jkp|la|mean|era_2008_2025", "osap|la|mean|era_1963_1989") if k in cw) +
        ". Meta-strategy gross Sharpe (equal-weight book plus top-10 overlay, monthly), P3's prediction vs P1: " +
        "; ".join(msx(k) for k in ("osap|pit|eval_1990_2025", "jkp|la|eval_1990_2025", "osap|pit|post_2008_2025",
                                   "jkp|la|post_2008_2025") if k in msum) +
        f". P3's own plug-in meta-IRs (P3V: biased up) are {pl_txt} the realized W = 1 local gross Sharpe after 2008.")

    # ---- per data set: how long does a freshly found alpha keep working?
    o63, o90, o08, oev = ("osap|la|mean|era_1963_1989", "osap|la|mean|era_1990_2007", "osap|la|mean|era_2008_2025",
                          "osap|la|mean|eval_1990_2025")
    pw6e, pw608 = "osap|pit|W6|eval_1990_2025", "osap|pit|W6|era_2008_2025"
    A["plain"] = {}
    A["plain"]["OSAP_212_published_anomalies_gross"] = (
        f"Months, not years. The one-month term is the largest and most robust piece: rank IC(W=1, h=1) "
        f"{_n(sp('osap|la|era_1963_1989'))} / {_n(sp('osap|la|era_1990_2007'))} / {_n(sp('osap|la|era_2008_2025'))} "
        f"in 1963-89 / 1990-2007 / 2008-25. On top of it the surface needs one AR component with lifetime "
        f"{_fmt(ts(oev, 'fast_AR', 'tau_months'), 1)} months in 1990-2025 "
        f"({_fmt(ts(o90, 'fast_AR', 'tau_months'), 1)} in 1990-2007; {_fmt(ts(o63, 'fast_AR', 'tau_months'), 1)} in "
        f"1963-89, mostly the signals' in-sample years) and, before 2008, a 12-month seasonal term "
        f"({_fmt(ts(o63, 'seasonal_12m', 'autocorr'), 3)} in 1963-89, {_fmt(ts(o90, 'seasonal_12m', 'autocorr'), 3)} in "
        f"1990-2007). After 2008 the AR term is not CV-selected (lifetime {_fmt(ts(o08, 'fast_AR', 'tau_months'), 1)} "
        f"months): only the one-month term and the static premium remain. In portfolio form (OSAP PIT, last 6 months, "
        f"top-10 minus all, gross) the excess is {_n(lp(pw6e, 'mean_ann_h1'), '.1%')}/yr in month 1, "
        f"{_n(lp(pw6e, 'mean_ann_h2_6'), '.1%')} in months 2-6, {_n(lp(pw6e, 'mean_ann_h7_12'), '.1%')} in 7-12 and "
        f"{_n(lp(pw6e, 'mean_ann_h13_24'), '.1%')} in 13-24, significant for "
        f"{lp(pw6e, 'consecutive_significant_months_from_h1')} consecutive months in 1990-2025 and "
        f"{lp(pw608, 'consecutive_significant_months_from_h1')} after 2008. Long windows mostly re-find the static "
        f"premium (Sharpe dispersion {_fmt(st08, 2)} after 2008), which does not decay visibly within 10 years but "
        f"shrinks between eras (mean static Sharpe {PAR['osap_m']['1963-1989']['S0_mean']:.2f} / "
        f"{PAR['osap_m']['1990-2007']['S0_mean']:.2f} / {PAR['osap_m']['2008-2025']['S0_mean']:.2f}).")
    j63, jev, j08 = "jkp|la|mean|era_1963_1989", "jkp|la|mean|eval_1990_2025", "jkp|la|mean|era_2008_2025"
    jw1e, jw108 = "jkp|la|W1|eval_1990_2025", "jkp|la|W1|era_2008_2025"
    A["plain"]["JKP_153_factors_gross"] = (
        f"About one month. Rank IC(W=1, h=1) {_n(sp('jkp|la|era_1963_1989'))} / {_n(sp('jkp|la|era_1990_2007'))} / "
        f"{_n(sp('jkp|la|era_2008_2025'))} by era. Only 1963-89 needs an AR component (lifetime "
        f"{_fmt(ts(j63, 'fast_AR', 'tau_months'), 1)} months); from 1990 the CV-selected model is static + lag-1 "
        f"(theta1 {_fmt(ts(jev, 'lag1_theta1'), 3)} in 1990-2025, {_fmt(ts(j08, 'lag1_theta1'), 3)} in 2008-25; static "
        f"Sharpe sd {_fmt(ts(j08, 'static_S_sd_ann'), 2)} after 2008). In portfolio form last month's top-10 earns "
        f"{_n(lp(jw1e, 'mean_ann_h1'), '.1%')}/yr gross in the next month in 1990-2025 "
        f"({lp(jw1e, 'consecutive_significant_months_from_h1')} significant month) and "
        f"{_n(lp(jw108, 'mean_ann_h1'), '.1%')}/yr after 2008 ({lp(jw108, 'consecutive_significant_months_from_h1')} "
        f"significant months); 6-12-month winners slightly reverse at 13-24 months "
        f"({_n(lp('jkp|la|W6|eval_1990_2025', 'mean_ann_h13_24'), '.1%')} and "
        f"{_n(lp('jkp|la|W12|eval_1990_2025', 'mean_ann_h13_24'), '.1%')}/yr).")
    pn, pnd, pg, pgd = ("p2|net|ic_z|eval_2008_2026", "p2|net|ic_z|design_pre2008", "p2|gross|ic_z|eval_2008_2026",
                        "p2|gross|ic_z|design_pre2008")
    mn_ = metaP2.get("net|W126|eval_2008_2026", {})
    tg = _g(c2, "gross|ic_z|eval_2008_2026", "table_realized", default={})
    tgs = _g(c2, "gross|ic_z|eval_2008_2026", "table_realized_se", default={})
    hk = _g(c2, "gross|ic_z|eval_2008_2026", "table_horizons", default=[1, 2, 3, 6, 9, 12, 18, 24])
    j6 = hk.index(6) if 6 in hk else 3
    g126 = tg.get("W126", [np.nan] * len(hk))
    g126s = tgs.get("W126", [np.nan] * len(hk))
    A["plain"]["P2_tradable_ETF_strategy_library"] = (
        f"Net of HIGH costs the trailing-Sharpe ranking persists for years (static Sharpe sd "
        f"{_fmt(ts(pn, 'static_S_sd_ann'), 2)} plus an AR component with lifetime "
        f"{_fmt(ts(pn, 'fast_AR', 'tau_months'), 1)} months; P3 had found A = 0), but the persistence is in the "
        f"losers: at W = 6 months the bottom-10 lose {_n(abs(mn_.get('realized_bottom10_z_excess_per_month') or np.nan), '.2f')} "
        f"z-units per month (t {_n(mn_.get('realized_bottom10_z_excess_t'), '.1f')}) while the top-10 gain "
        f"{_n(mn_.get('realized_top10_z_excess_per_month'), '.2f')} (t {_n(mn_.get('realized_top10_z_excess_t'), '.1f')}). "
        f"Gross of costs the rank IC after 2008 is {_n(tg.get('W21', [np.nan])[0])} (W = 1 month) to "
        f"{_n(tg.get('W1260', [np.nan])[0])} (W = 5 years), rising with the window and flat in h: the CV-selected "
        f"model is {ts(pg, 'cv_selected')} (static Sharpe sd {_fmt(ts(pg, 'static_S_sd_ann'), 2)}). A 6-month ranking "
        f"peaks at h = 6 ({_n(g126[j6])}, t {_n(g126[j6] / g126s[j6] if g126s[j6] else np.nan, '.1f')}) and is gone "
        f"by h = 9-12; before 2008 the gross ranking had a slow component (lifetime "
        f"{_fmt(ts(pgd, 'fast_AR', 'tau_months'), 1)} months, static {_fmt(ts(pgd, 'static_S_sd_ann'), 2)}).")
    pr = metaP2.get("primary_realized", {})
    gW = metaP2.get("grid_mean_sharpe_by_W", {})
    ci = pr.get("P2V_primary_net_ci95_block6") or [np.nan, np.nan]
    m6e = metaP1.get("osap|pit|W6|eval_1990_2025", {})
    m6p = metaP1.get("osap|pit|W6|post_2008_2025", {})
    mj1 = metaP1.get("jkp|la|W1|eval_1990_2025", {})
    A["plain"]["does_periodic_rediscovery_pay_after_costs_on_tradable_instruments"] = (
        f"No. P2 primary (re-rank every month on the last 6 months, top-10, HIGH costs): net Sharpe "
        f"{_n(pr.get('sharpe_net'), '.2f')} (block-6 CI [{_n(ci[0], '.2f')}, {_n(ci[1], '.2f')}]) versus SPY "
        f"{_n(pr.get('spy_net'), '.2f')}, 60/40 {_n(pr.get('sixty_forty_net'), '.2f')}, equal-weight all "
        f"{_n(pr.get('equal_weight_all_net'), '.2f')} and an expanding-window top-10 {_n(pr.get('expanding_top10_net'), '.2f')}; "
        f"gross {_n(pr.get('sharpe_gross'), '.2f')} versus {_n(pr.get('random_top10_gross_mean'), '.2f')} for a random "
        f"top-10 (selection adds {_n(pr.get('realized_selection_gain_gross_vs_random'), '+.3f')}); costs "
        f"{_n(pr.get('cost_pct_per_year'), '.1f')}%/yr at {_n(pr.get('turnover_per_year'), '.0f')}x turnover. Across "
        f"the P2 grid the mean net Sharpe rises with the window, from {_n(_g(gW, '21', 'net'), '.2f')} (1 month) to "
        f"{_n(_g(gW, '1260', 'net'), '.2f')} (5 years): the least local rule is best. P1 factor overlays are not "
        f"directly tradable (factor-internal costs not charged): OSAP PIT W=6 top-10 overlay net Sharpe "
        f"{_n(m6e.get('realized_overlay_sharpe_net_P1'), '.2f')} (1990-2025) and "
        f"{_n(m6p.get('realized_overlay_sharpe_net_P1'), '.2f')} (2008-25); JKP W=1 "
        f"{_n(mj1.get('realized_overlay_sharpe_net_P1'), '.2f')}; P1V: a static expanding-mean top-10 overlay nets "
        f"0.73 and the trailing rule has no significant alpha over it.")
    A["plain"]["what_to_do"] = (
        "If alpha is re-found periodically, the cadence that the data support is monthly re-ranking with a short "
        "look-back (1-12 months), held 1-6 months; the gain is a one-month term plus, before 2008, a few-month "
        "component, and it is smaller than the costs of trading it on the tradable library. The part of a trailing "
        "window that lasts (years) is the static premium, which a long or expanding window finds more cheaply.")
    A["numbers"] = {
        "osap_pit_W6_top10_consecutive_significant_months_eval": lp(pw6e, "consecutive_significant_months_from_h1"),
        "osap_pit_W6_top10_consecutive_significant_months_post2008": lp(pw608, "consecutive_significant_months_from_h1"),
        "osap_pit_W1_top10_consecutive_significant_months_post2008": lp("osap|pit|W1|era_2008_2025",
                                                                       "consecutive_significant_months_from_h1"),
        "jkp_la_W1_top10_consecutive_significant_months_eval": lp(jw1e, "consecutive_significant_months_from_h1"),
        "jkp_la_W1_top10_consecutive_significant_months_post2008": lp(jw108, "consecutive_significant_months_from_h1"),
        "osap_pit_W6_top10_ann_h1_h2_6_h7_12_h13_24_eval": [lp(pw6e, f) for f in
                                                             ("mean_ann_h1", "mean_ann_h2_6", "mean_ann_h7_12",
                                                              "mean_ann_h13_24")],
        "rank_ic_W1_h1_by_era": {k: _g(v, "ic_W1_h1") for k, v in spike.items()},
        "P1V_lagged_selection_W6_k10_gross_pct": "L0 8.8 (t 2.9), L1 8.4, L3 8.9, L6 8.9 (t 3.5), L9 2.8 (t 1.0), "
                                                 "L12 -0.5: a 6-month-old ranking is as good as a fresh one; gone by "
                                                 "L = 9-12 (1990-2025)",
        "P1V_static_rule_overlay_net": "OSAP PIT 0.73 (t 4.12), liq20 0.63 (t 3.85), JKP 0.33; trailing-6 alpha over "
                                       "static + FF7: 2.7%/yr (t 1.13)",
        "P2_primary": {k: pr.get(k) for k in ("sharpe_net", "sharpe_gross", "random_top10_gross_mean", "spy_net",
                                              "sixty_forty_net", "expanding_top10_net", "P2V_primary_net_ci95_block6")},
        "P2V_notes": "60/40 gap CI [-1.16, -0.013]; advantage over random is cost avoidance (cheapest-10 nets 0.50); "
                     "without 2008 the primary's Sharpe is 0.00; DSR at N = 504 is 0.002"}
    return A


def literature(res, fits, tst, lagprof):
    """P0 claims (id, literature number) next to the P4 measurement."""
    ts = lambda k, *p: _g(tst, k, *p)  # noqa: E731
    sp = _g(res, "E_missing_pieces", "one_month_spike_W1", default={})
    m1 = res["D_P1_meta_overlay_predicted_vs_realized"]
    c2 = res["C_P2_theory_vs_realized"]
    g_eval = _g(c2, "gross|ic_z|eval_2008_2026", "table_realized", default={})
    n_eval = _g(c2, "net|ic_z|eval_2008_2026", "table_realized", default={})
    allv = lambda t: [x for row in t.values() for x in row if x is not None]  # noqa: E731
    neg_slow = {k: _fmt(_g(v, "two_AR_model", "slow_S_signed_ann"), 2) + " at tau " +
                _fmt(_g(v, "two_AR_model", "slow_tau_months"), 0) + " m"
                for k, v in tst.items() if k.startswith(("osap", "jkp")) and
                (_g(v, "two_AR_model", "slow_S_signed_ann", "ci95") or [0, 1])[1] < 0}
    rows = [
        {"claims": ["C20"], "literature": "Gupta-Kelly: average monthly AR(1) of factor returns 0.11 (59 of 65 "
                                          "positive); time-series factor momentum strongest with a 1-month lookback",
         "P4": {"P3_lag1_autocorr_theta1_plus_A_phi_by_era_osap": [PAR["osap_m"][e]["theta1"] + PAR["osap_m"][e]["A"] *
                                                                   math.exp(-1 / PAR["osap_m"][e]["tau_months"])
                                                                   for e in ("1963-1989", "1990-2007", "2008-2025")],
                "P3_lag1_autocorr_by_era_jkp": [PAR["jkp_m"][e]["theta1"] + PAR["jkp_m"][e]["A"] *
                                                math.exp(-1 / PAR["jkp_m"][e]["tau_months"])
                                                for e in ("1963-1989", "1990-2007", "2008-2025")],
                "rank_ic_W1_h1_by_era": {k: _g(v, "ic_W1_h1", "mean") for k, v in sp.items()},
                "surface_fit_theta1_cv_selected": {k: _g(v, "lag1_theta1", "median") for k, v in tst.items()
                                                   if _g(v, "lag1_theta1")}},
         "verdict": "consistent: a one-month term (lag-1 autocorrelation about 0.07-0.12) is the strongest and most "
                    "robust piece in both data sets"},
        {"claims": ["C22", "C55"], "literature": "Falck-Rej-Thesmar: only factor-momentum versions that include the last "
                                                 "month stay significant; Lewellen (verified note): Fama-MacBeth slope "
                                                 "AR(1) about 0.10 gone by lag 2, yet 12-month and longer windows "
                                                 "predict strongly (longer = less noisy)",
         "P4": "lag-1 spike plus a long-window plateau that does not decay within 3 years (static premia); after 2008 "
               "the CV-selected surface models are static + lag-1 (OSAP, JKP); P1V: after 2008 only W = 1 has a "
               "significant h = 1 spread",
         "verdict": "consistent"},
        {"claims": ["C19", "C24"], "literature": "Ehsani-Linnainmaa: 6 vs 51 bp/month after losing vs winning years; "
                                                 "Avramov et al.: prior-month top-3 minus bottom-3 anomalies 1.28%/month "
                                                 "gross (ex-post selected anomalies)",
         "P4": {"osap_pit_top10_minus_ew_gross_ann_1990_2025": {f"W{w}": _g(m1, f"osap|pit|W{w}|eval_1990_2025",
                                                                           "realized_overlay_mean_ann_gross_P1")
                                                                for w in (1, 6, 12, 120)},
                "P1V": "the W=1 overlay falls to 4.4%/yr when the ranking is one month old"},
         "verdict": "consistent in gross magnitude (about 1%/month); most of the one-month part is a one-month effect"},
        {"claims": ["C48", "C14"], "literature": "Di Mascio et al.: alpha of new institutional buys 37 bp in month 1, "
                                                 "about zero by month 12; Bowles et al.: anomaly returns concentrated in "
                                                 "the first 30 days after information release, all within 120 days",
         "P4": {"one_AR_lifetime_months_1990_2025_osap": _fmt(ts("osap|la|mean|eval_1990_2025", "fast_AR", "tau_months"), 1),
                "one_AR_lifetime_months_1990_2007_osap": _fmt(ts("osap|la|mean|era_1990_2007", "fast_AR", "tau_months"), 1),
                "osap_pit_W6_top10_consecutive_significant_months_1990_2025": _g(lagprof, "osap|pit|W6|eval_1990_2025",
                                                                                 "consecutive_significant_months_from_h1"),
                "P1V": "a W=6 ranking keeps its value to lag 6 and is gone by lag 9-12",
                "P2_gross_W126_rank_ic_by_h_eval": _g(g_eval, "W126")},
         "verdict": "consistent: the information clock is months, not years"},
        {"claims": ["C1", "C4", "C11", "C2"], "literature": "McLean-Pontiff -58% after publication (-26% out of sample "
                                                             "before publication); Falck-Rej-Thesmar OOS/IS Sharpe "
                                                             "slope 0.57; JKP -47%; decay plays out over 1-5 years",
         "P4": {"P3_static_premium_mean_S0_by_era_osap": [PAR["osap_m"][e]["S0_mean"] for e in
                                                          ("1963-1989", "1990-2007", "2008-2025")],
                "P3_static_premium_mean_S0_by_era_jkp": [PAR["jkp_m"][e]["S0_mean"] for e in
                                                         ("1963-1989", "1990-2007", "2008-2025")],
                "surface_static_S_sd_by_era_osap_la": {k: _fmt(_g(v, "static_S_sd_ann"), 2) for k, v in tst.items()
                                                       if k.startswith("osap|la|mean|era")},
                "P1V_post_publication_decline_signal_FE": "-55.6% (t -6.72); with month FE pp - ps = +0.1 bp"},
         "verdict": "consistent: the slow clock (years) shows up as the static component and its drift between eras, "
                    "not as a short lifetime"},
        {"claims": ["C9", "C17"], "literature": "Chen-Velikov: average anomaly about 4 bp/month net of spreads after "
                                                "2000; Novy-Marx-Velikov: only anomalies with < 50% monthly turnover "
                                                "survive costs",
         "P4": {"turnover_per_month_osap_pit_W6_top10": _g(m1, "osap|pit|W6|eval_1990_2025", "turnover_per_month"),
                "overlay_net_sharpe_osap_pit_W6": [_g(m1, "osap|pit|W6|eval_1990_2025", "realized_overlay_sharpe_net_P1"),
                                                   _g(m1, "osap|pit|W6|post_2008_2025", "realized_overlay_sharpe_net_P1")],
                "P2_primary_net_sharpe": _g(res, "D_P2_meta_predicted_vs_realized", "primary_realized", "sharpe_net")},
         "verdict": "consistent"},
        {"claims": ["C30", "P0-missed: Leippold-Yang"], "literature": "Huang et al.: TSMOM profit matched by historical "
                                                                      "sample means; Leippold-Yang: factor momentum is "
                                                                      "mostly high unconditional means",
         "P4": "P1V: a static expanding-mean top-10 beats the trailing-6 overlay (0.73 vs 0.33 net, OSAP PIT); P2V: "
               "expanding-window top-10 beats the P2 primary (Sharpe difference -0.66, CI [-1.17, -0.14]); every "
               "realized surface needs a non-decaying static component",
         "verdict": "consistent: local windows mostly re-discover long-run means"},
        {"claims": ["C33", "C34", "C36"], "literature": "Wiecki et al.: in-sample Sharpe R^2 about 0.02 for out-of-sample "
                                                        "Sharpe (0.05 with only the last year); Bailey et al.: expected "
                                                        "max Sharpe of zero-skill configurations",
         "P4": {"P2_net_rank_ic_z_range_eval": [min(allv(n_eval)), max(allv(n_eval))] if n_eval else None,
                "P2_gross_rank_ic_z_range_eval": [min(allv(g_eval)), max(allv(g_eval))] if g_eval else None,
                "P2V": "DSR of the P2 primary at N = 504 is 0.002"},
         "verdict": "consistent: gross predictability of trailing Sharpe is R^2 < 0.001 on the tradable library"},
        {"claims": ["C26", "C52"], "literature": "Moskowitz-Ooi-Pedersen: lags 1-12 predict positively, weaker reversal "
                                                 "over 4 years; Lou-Polk: crowded momentum reverses over 1-2 years",
         "P4": {"lag_2_12_continuation": "significant for OSAP before 2008 (P3V; one-AR lifetime in the surface fits)",
                "slow_negative_component_two_AR_fits_with_CI_below_zero": neg_slow,
                "jkp_top10_h13_24_ann": {f"W{w}": _g(lagprof, f"jkp|la|W{w}|eval_1990_2025", "mean_ann_h13_24")
                                         for w in (6, 12)},
                "note": "the two-AR model is never CV-selected"},
         "verdict": "partly: continuation yes (pre-2008); a 1-2-year reversal is suggestive in-sample but does not "
                    "survive blocked cross-validation"},
        {"claims": ["C41", "C45", "C57"], "literature": "Choi-Zhao: fund persistence gone in 1994-2018; Agarwal-Naik: "
                                                        "hedge-fund persistence quarterly; Kakushadze: practitioner "
                                                        "alphas hold days (a signal horizon)",
         "P4": "persistence shrinks by era; after 2008 only one month is established at monthly resolution; daily JKP "
               "W=5 h=1 spread 15.2/11.2/1.2 bp/day by era (P1V), insignificant after 2008",
         "verdict": "consistent"},
        {"claims": ["outside P0: Keloharju-Linnainmaa-Nyberg (2016) return seasonalities"],
         "literature": "anomaly returns recur in the same calendar month for up to 20 years",
         "P4": {"seasonal_minus_nonseasonal_W1_ic": {k: _g(v, "difference") for k, v in
                                                     _g(res, "E_missing_pieces", "seasonality_W1", default={}).items()},
                "fitted_12m_term": {k: _fmt(_g(v, "seasonal_12m", "autocorr"), 3) for k, v in tst.items()
                                    if v.get("seasonal_12m")}},
         "verdict": "present in OSAP before 2008 (not after, not in JKP); not in P0's list"},
    ]
    nv("literature_rows", len(rows))
    return {"rows": rows, "P0_synthesis_clocks": "information clock days-12 months; discovery/crowding clock 1-5 years; "
                                                 "regime clock months-years",
            "P0_verifier_corrections_used": ["C2 event-time numbers are levels relative to in-sample, not successive "
                                             "drops", "C22 taper refers to the factor average, not factor momentum",
                                             "C55 is undersold: 12-month windows still predict; slope AR(1) 0.10 gone "
                                             "by lag 2", "C57 is a signal horizon, not an alpha lifetime"]}


def verifier_notes():
    return {
        "P3V": ["persistent AR(1) component not significant after 1990 (LR p OSAP 0.13/0.13, JKP 0.21/0.48): P4 shows "
                "both the P3 fit and the P3V common-tau alternative against the realized surface",
                "common tau (12 m OSAP, 8.4 m JKP) fits as well as era-specific taus: included as variant "
                "p3v_common_tau", "REML fits included as variant p3v_reml",
                "plug-in meta-IRs biased up 10-100%: P3's predicted meta-IR is compared with realized linear local "
                "Sharpes, not used as a forecast"],
        "P1V": ["after 2008 only W = 1 has an established h = 1 spread (gated persistence)",
                "selection overlay is mostly static premia (static expanding-mean top-10 overlay net 0.73 OSAP PIT)",
                "pre-1990 persistence is largely in-sample (data-mined) signal-months"],
        "P2V": ["advantage over random is cost avoidance", "60/40 gap marginally significant (CI [-1.16, -0.013])",
                "gross top decile continues (z_gross h1 0.057 t 1.95; h6 0.099 t 3.67)",
                "without 2008 the primary's Sharpe is 0.00; DSR at N = 504 is 0.002"]}


def caveats():
    return [
        "The realized kernels are mean rank ICs over overlapping formation months; cells are strongly correlated across "
        "W and h. Bucket z-scores and the Wald test use the block-bootstrap covariance (6-month blocks), which does not "
        "fully capture dependence through target months shared by formation months more than 6 months apart; the fits "
        "use diagonal weights, so their chi2 values are descriptive and the bootstrap CIs are the inference.",
        "The theory is for standardised returns with Gaussian cross-sections; P1's trailing-mean predictor and raw "
        "targets add vol heterogeneity (compare the t-stat rows), and P2's net library has a long left tail (decaying "
        "levered products) that the Gaussian top-k mapping ignores.",
        "P3's parameters are within-era (per-era means removed); the realized long-window surfaces include windows that "
        "reach into the previous era, which the era-straddle diagnostic measures separately.",
        "P1 candidate lists are today's published lists (hindsight), factor returns are gross of their internal "
        "rebalancing costs, and only the P2 library is directly tradable.",
        "Static dispersion and a very slow AR component are nearly collinear on a 3-year horizon grid; 'static' means "
        "'does not decay visibly within about 10 years'.",
        "Two-AR models (fast positive + slow component of free sign) fit better in sample and often put a negative slow "
        "component at 13-27 months, but blocked 6-fold CV with the one-SE rule never selects them; cross-validation "
        "folds are contiguous blocks of 3-10 years, so a shape that changes between blocks is penalised.",
        "The amplitude comparison (P3's tau fixed, amplitudes refit) uses diagonal chi2 values, which are descriptive; "
        "the shares of misfit removed are indicative, not tests.",
        "The P1 meta comparison uses P1's own top-10 overlay returns (raw units); the Gaussian top-k mapping ignores "
        "cross-sectional vol heterogeneity: after 2008 the realized OSAP overlays are about 1.6x (W = 1) to 2.5x (W = 120) "
        "what the realized rank IC maps to, so raw-unit overlays are not a clean test of the IC surface.",
        "n_variants counts every theory surface, comparison, fit (full, CV, bootstrap, profile) and diagnostic computed "
        "here; the upstream counts (P1 2874, P2, P3 242, P3V 392) are not included."]


if __name__ == "__main__":
    main()
