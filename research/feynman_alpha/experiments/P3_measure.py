"""P3 measurement of local alpha: (S_0 distribution, S_loc, tau) in data, by era, with three estimators.

Model per candidate i (standardised by its era sd):  z_t = mu_t + eps_t (after removing the era mean),
    autocorrelation rho(k) = sum_c A_c phi_c^k  (k >= 1)  [+ theta1 at k = 1 for daily data: stale prices / bounce]
    A_c = s_c^2 / (total variance);  S_loc,c = sqrt(P A_c / (1 - sum A));  tau_c = -1/ln(phi_c) periods.
Estimators
  (i)  pooled sample autocorrelation at lags 1..K (T-weighted across candidates), fitted with the EXACT expectation
       of the demeaned sample ACF under the model (small-sample / Kendall bias included), least squares.
  (ii) Whittle: pooled, log-binned periodogram fitted with white (daily: MA(1)) noise + Lorentzian(s); the zero
       frequency is excluded, so the fit is invariant to the mean.
  (iii) variance-ratio curve VR(h) = 1 + 2 sum_{k<h} (1-k/h) rho_hat(k), fitted with its exact expectation
       (emphasises the low-frequency part; VR(inf) - 1 = 2 q for a single Lorentzian with A small).
CIs: (i),(iii) moving-block bootstrap over time of the pooled lag-product series (blocks of 6 months);
     (ii) frequency-domain bootstrap of standardised periodogram ratios (same frequency draw for all candidates).
Models: M1 = one component; M2 = two components (fast + slow).
Usage: python3 P3_measure.py <dataset> [<dataset> ...]      (writes results/P3_measure_<dataset>.json)
Datasets: osap_m jkp_m jkp_d ind49_m ind49_d ff_m ff_d etf_d etf_m ind49raw_m etfxs_d p2lib_d
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
import time

import numpy as np
import pandas as pd
from scipy import optimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import P3_lib as L  # noqa: E402

T0 = time.time()
ERAS = {"1963-1989": ("1963-07-01", "1989-12-31"), "1990-2007": ("1990-01-01", "2007-12-31"),
        "2008-2025": ("2008-01-01", "2025-12-31"), "1963-2025": ("1963-07-01", "2025-12-31")}
WINSOR = 6.0
MIN_COVER = 0.6
BLOCK_MONTHS = 6
B_M1, B_M2, B_WH = 300, 100, 200


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ============================================================================================ data
def load_dataset(name: str):
    """Return (panel DataFrame of decimal returns, periods per year, meta dict)."""
    C = L.CLEAN
    if name == "osap_m":
        X = pd.read_parquet(C / "osap_ls_m.parquet")
        return X.astype("float32"), 12, {"desc": "OSAP 212 long-short signals (original-paper method), gross"}
    if name == "jkp_m":
        return pd.read_parquet(C / "jkp_m.parquet").astype("float32"), 12, {"desc": "JKP 153 US factors, monthly"}
    if name == "jkp_d":
        return pd.read_parquet(C / "jkp_d.parquet").astype("float32"), 252, {"desc": "JKP 153 US factors, daily"}
    if name in ("ind49_m", "ind49raw_m"):
        R = pd.read_parquet(C / "ind49_vw_m.parquet")
        F = pd.read_parquet(C / "factors_m.parquet")
        R = R.loc[R.index.isin(F.index)]
        F = F.reindex(R.index)
        if name == "ind49_m":
            X = R.sub(F["MKT"] + F["RF"], axis=0)     # industry minus VW market (market-neutral rotation candidate)
            d = "French 49 VW industries minus VW market, monthly"
        else:
            X = R.sub(F["RF"], axis=0)
            d = "French 49 VW industries, excess of RF, monthly"
        return X.astype("float32"), 12, {"desc": d}
    if name == "ind49_d":
        R = pd.read_parquet(C / "ind49_vw_d.parquet")
        F = pd.read_parquet(C / "factors_d.parquet").reindex(R.index)
        X = R.sub(F["MKT"] + F["RF"], axis=0)
        return X.astype("float32"), 252, {"desc": "French 49 VW industries minus VW market, daily"}
    if name == "ff_m":
        F = pd.read_parquet(C / "factors_m.parquet")
        return F[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]].astype("float32"), 12, \
            {"desc": "French factors MKT SMB HML RMW CMA UMD STR, monthly"}
    if name == "ff_d":
        F = pd.read_parquet(C / "factors_d.parquet")
        return F[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR", "LTR"]].astype("float32"), 252, \
            {"desc": "French factors MKT SMB HML RMW CMA UMD STR LTR, daily"}
    if name in ("etf_d", "etfxs_d", "etf_m"):
        r = pd.read_parquet(C / "y3_daily_ret.parquet")
        meta = pd.read_csv(C / "y3_meta.csv")
        etf = meta.loc[meta["category"] == "etf", "ticker"].tolist()
        E = r[etf]
        E = E.loc[E["SPY"].notna()]                       # SPY trading calendar (file is on a union calendar)
        rf = pd.read_parquet(C / "factors_d.parquet")["RF"].reindex(E.index).fillna(0.0)
        if name == "etfxs_d":
            X = E.drop(columns=["SPY"]).sub(E["SPY"], axis=0)
            return X.astype("float32"), 252, {"desc": "71 ETFs (y3 category etf) minus SPY, daily"}
        X = E.sub(rf, axis=0)
        if name == "etf_m":
            X = L_compound_m(X)
            return X.astype("float32"), 12, {"desc": "71 ETFs (y3 category etf), excess of RF, monthly compounded"}
        return X.astype("float32"), 252, {"desc": "71 ETFs (y3 category etf), excess of RF, daily"}
    if name == "p2lib_d":
        p = C / "p2_library_net_d.parquet"
        if not p.exists():
            return None, None, {"desc": "missing"}
        X = pd.read_parquet(p)
        return X.astype("float32"), 252, {"desc": "P2 strategy library, net daily returns"}
    raise ValueError(name)


def L_compound_m(X: pd.DataFrame) -> pd.DataFrame:
    g = (1 + X).resample("ME")
    out = g.prod(min_count=1) - 1
    cnt = X.notna().resample("ME").sum()
    full = X.notna().groupby(X.index.to_period("M")).size().values  # days in month on SPY calendar
    out = out.where(cnt.values >= 0.8 * full[:, None])               # require >= 80% of the month's days
    return out


# ============================================================================================ preprocessing
def prep(X: pd.DataFrame, a: str, b: str, P: int):
    x = X.loc[a:b]
    T = len(x)
    if T < 24:
        return None
    cover = x.notna().mean()
    cols = [c for c in x.columns if cover[c] >= MIN_COVER]
    Z = np.zeros((T, len(cols)), dtype=np.float64)
    spans, info, keep = [], [], []
    for j, c in enumerate(cols):
        s = x[c].values.astype(np.float64)
        ok = np.isfinite(s)
        i0, i1 = np.argmax(ok), T - np.argmax(ok[::-1])      # span [i0, i1)
        seg = s[i0:i1]
        okseg = np.isfinite(seg)
        if (~okseg).mean() > 0.05:
            continue
        mu, sd = seg[okseg].mean(), seg[okseg].std()
        if not np.isfinite(sd) or sd <= 0:
            continue
        z = (seg - mu) / sd
        z = np.clip(z, -WINSOR, WINSOR)
        z[~okseg] = 0.0
        z = z - z.mean()                                   # re-center after winsorising/filling
        z = z / np.sqrt((z ** 2).mean())
        Z[i0:i1, j] = z
        spans.append((i0, i1))
        info.append({"name": c, "mean": mu, "sd": sd, "n": int(okseg.sum()),
                     "S0": mu / sd * np.sqrt(P)})
        keep.append(j)
    Z = Z[:, keep]
    return {"Z": Z, "spans": spans, "info": info, "dates": x.index, "T": T}


# ============================================================================================ (i) ACF
def lag_products(Z, K):
    """p[t, k] = sum_i Z[t,i] Z[t+k,i] (k = 0..K), rows t = 0..T-1 (zero where t+k >= T)."""
    T = Z.shape[0]
    p = np.zeros((T, K + 1))
    for k in range(K + 1):
        p[: T - k, k] = np.einsum("ij,ij->i", Z[: T - k], Z[k:])
    return p


def acf_from_products(p, idx=None):
    if idx is None:
        s = p.sum(axis=0)
    else:
        s = p[idx].sum(axis=0)
    return s[1:] / s[0]


class ModelSpec:
    """Parameter vector -> components.
    kind M1  : one AR(1) component, tau >= 0.2 periods (the spec gamma(k) = s^2 phi^k); daily adds theta1.
    kind M1t : one AR(1) component with tau >= 1 period + a free lag-1 term theta1 (sub-period effect);
    kind M2  : theta1 + two AR(1) components (fast tau1 >= 1 period, slow tau2 in (1.05, e^8) x tau1).
    All taus are capped at tau_max (half the median candidate length): a component that lives longer than the
    sample is indistinguishable from static alpha after the era mean is removed (it is in S_0, not in S_loc)."""

    def __init__(self, kind, daily, tau_max=5000.0):
        self.kind, self.daily = kind, daily
        self.tau_max = float(tau_max)          # identification cap (run_era: half the median sample length)
        self.has_theta = daily or kind in ("M1t", "M2")

    def bounds(self):
        tmin = 1.0 if self.kind in ("M1t", "M2") else 0.2
        lo, hi = [0.0, np.log(tmin)], [0.9, np.log(self.tau_max)]  # local-alpha variance A >= 0
        if self.kind == "M2":
            lo += [0.0, np.log(0.05)]
            hi += [0.9, np.log(8)]
        if self.has_theta:
            lo += [self.theta_lo]
            hi += [self.theta_hi]
        return np.array(lo), np.array(hi)

    theta_lo, theta_hi = -0.5, 0.5

    def comps(self, th):
        A1, lt1 = th[0], th[1]
        out = [(A1, float(np.exp(-1 / np.exp(lt1))))]
        if self.kind == "M2":
            A2, d = th[2], th[3]
            lt2 = min(lt1 + np.exp(d), np.log(self.tau_max))   # slow component also capped
            out.append((A2, float(np.exp(-1 / np.exp(lt2)))))
        return out

    def theta1(self, th):
        return th[-1] if self.has_theta else 0.0

    theta = theta1

    def starts(self, P):
        s = []
        taus = [1.0, 3.0, 12.0, 60.0] if P == 12 else [5.0, 21.0, 63.0, 252.0]
        for A in (0.01, 0.05):
            for t in taus:
                th = [A, np.log(t)]
                if self.kind == "M2":
                    th += [0.01, np.log(2.0)]                  # slow tau2 = e^2 tau1 at the start
                if self.has_theta:
                    th += [0.0]
                s.append(np.array(th))
        return s


def group_T(spans, T, frac=0.01):
    """Group candidate lengths (rounded to frac*T) -> (unique lengths, weights = total length)."""
    Ts = np.array([b - a for a, b in spans])
    q = max(1, int(round(T * frac)))
    Tr = np.maximum(12, (np.round(Ts / q) * q).astype(int))
    u, inv = np.unique(Tr, return_inverse=True)
    w = np.bincount(inv, weights=Ts)
    return u, w


def exp_acf(uT, wT, K, spec, th):
    comps = spec.comps(th)
    t1 = spec.theta1(th)
    out = np.zeros(K)
    for T, w in zip(uT, wT):
        out += w * L.expected_acf(int(T), K, comps, t1)
    return out / wT.sum()


def vr_from_acf(rho, hs):
    out = []
    for h in hs:
        k = np.arange(1, h)
        out.append(1 + 2 * np.sum((1 - k / h) * rho[: h - 1]))
    return np.array(out)


def fit_acf(rho_hat, uT, wT, K, spec, P, starts=None, mode="acf", hs=None):
    lo, hi = spec.bounds()

    def resid(th):
        e = exp_acf(uT, wT, max(K, max(hs) if hs is not None else 0), spec, th)
        if mode == "acf":
            return rho_hat[:K] - e[:K]
        v_hat = vr_from_acf(rho_hat, hs)
        v_mod = vr_from_acf(e, hs)
        return (v_hat - v_mod) / np.sqrt(np.asarray(hs, float))

    best = None
    for st in (starts if starts is not None else spec.starts(P)):
        st = np.clip(st, lo + 1e-9, hi - 1e-9)
        try:
            r = optimize.least_squares(resid, st, bounds=(lo, hi), method="trf", x_scale="jac", max_nfev=400)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    return best


def summarize_params(th, spec, P):
    comps = spec.comps(th)
    Atot = sum(max(A, 0) for A, _ in comps)
    out = []
    for A, phi in comps:
        tau_p = float(L.tau_of_phi(phi))
        S = float(np.sign(A) * np.sqrt(P * abs(A) / max(1 - Atot, 1e-6)))
        out.append({"A": float(A), "phi": float(phi), "tau_periods": tau_p, "tau_months": tau_p * 12 / P,
                    "S_loc": S, "q": float(np.sign(A) * S * S * tau_p / P)})
    d = {"components": out}
    if spec.has_theta:
        d["theta1_lag1"] = float(th[-1])
    for c in out:
        c["sub_period"] = bool(c["tau_periods"] < 1.0)
        c["lag1_contribution"] = float(c["A"] * c["phi"])
    return d


# ============================================================================================ (ii) Whittle
def periodograms(Z, spans):
    """List of (freqs, I) per candidate; I normalised so that mean over all frequencies ~ variance (=1)."""
    out = []
    for j, (a, b) in enumerate(spans):
        z = Z[a:b, j]
        n = len(z)
        F = np.fft.rfft(z)
        m = (n - 1) // 2
        I = (np.abs(F[1:m + 1]) ** 2) / n
        f = np.arange(1, m + 1) / n
        out.append((f, I))
    return out


def make_bins(pgs, nbins):
    fmin = min(f[0] for f, _ in pgs)
    edges = np.exp(np.linspace(np.log(fmin * 0.999), np.log(0.5 + 1e-9), nbins + 1))
    return edges


def bin_pgs(pgs, edges, Ilist=None):
    nb = len(edges) - 1
    S = np.zeros(nb)
    N = np.zeros(nb)
    Fs = np.zeros(nb)
    for j, (f, I) in enumerate(pgs):
        if Ilist is not None:
            I = Ilist[j]
        b = np.clip(np.searchsorted(edges, f) - 1, 0, nb - 1)
        S += np.bincount(b, weights=I, minlength=nb)
        N += np.bincount(b, minlength=nb)
        Fs += np.bincount(b, weights=f, minlength=nb)
    ok = N > 0
    return Fs[ok] / N[ok], S[ok] / N[ok], N[ok]


class SpecW(ModelSpec):
    """Whittle version: theta is the MA(1) coefficient of the noise (daily microstructure / sub-period effect)."""
    theta_lo, theta_hi = -0.9, 0.9


def whittle_fit(fb, Ib, nb, spec, P, starts=None):
    lo, hi = spec.bounds()

    def nll(th):
        f = L.model_spectrum(fb, spec.comps(th), spec.theta(th))
        if np.any(f <= 0):
            return 1e12
        c = np.sum(nb * Ib / f) / nb.sum()
        return float(np.sum(nb * (np.log(c * f) + Ib / (c * f))))

    best = None
    for st in (starts if starts is not None else spec.starts(P)):
        st = np.clip(st, lo + 1e-6, hi - 1e-6)
        try:
            r = optimize.minimize(nll, st, method="L-BFGS-B", bounds=list(zip(lo, hi)))
        except Exception:
            continue
        if best is None or r.fun < best.fun:
            best = r
    return best


def whittle_boot(pgs, edges, spec, th_hat, P, B, rng):
    """Frequency bootstrap: resample standardised ratios e = I/f_hat at a common set of relative frequency slots."""
    comps, thn = spec.comps(th_hat), spec.theta(th_hat)
    fhat = [L.model_spectrum(f, comps, thn) for f, _ in pgs]
    fb, Ib, nb = bin_pgs(pgs, edges)
    c = np.sum(nb * Ib / L.model_spectrum(fb, comps, thn)) / nb.sum()
    ratios = [I / (c * fh) for (f, I), fh in zip(pgs, fhat)]
    nref = max(len(f) for f, _ in pgs)
    reps = []
    for _ in range(B):
        draw = rng.integers(0, nref, nref)
        Ilist = []
        for (f, I), fh, e in zip(pgs, fhat, ratios):
            n = len(f)
            ref = (np.arange(n) * nref) // n
            jstar = np.minimum((draw[ref] * n) // nref, n - 1)
            Ilist.append(c * fh * e[jstar])
        fb_, Ib_, nb_ = bin_pgs(pgs, edges, Ilist)
        r = whittle_fit(fb_, Ib_, nb_, spec, P, starts=[th_hat])
        if r is not None:
            reps.append(r.x)
    return np.array(reps)


# ============================================================================================ main per dataset-era
def ci_from_reps(reps, spec, P, key_fn):
    vals = np.array([key_fn(summarize_params(th, spec, P)) for th in reps])
    vals = vals[np.isfinite(vals)]
    if len(vals) < 10:
        return None
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def comp_keys(spec):
    ks = []
    ncomp = 2 if spec.kind == "M2" else 1
    for c in range(ncomp):
        for nm in ("S_loc", "tau_months", "A", "q"):
            ks.append((c, nm))
    return ks


def attach_cis(summary, reps, spec, P):
    if reps is None or len(reps) < 10:
        return summary
    for c, nm in comp_keys(spec):
        summary["components"][c][f"{nm}_CI95"] = ci_from_reps(reps, spec, P, lambda s: s["components"][c][nm])
        vals = np.array([summarize_params(th, spec, P)["components"][c][nm] for th in reps])
        summary["components"][c][f"{nm}_boot_median"] = float(np.median(vals))
    summary["n_boot"] = int(len(reps))
    return summary


def neff_stats(Z):
    T, N = Z.shape
    C = (Z.T @ Z) / T
    d = np.sqrt(np.clip(np.diag(C), 1e-12, None))
    C = C / np.outer(d, d)
    pr_ret = N * N / np.sum(C ** 2)
    pr_pnl = N * N / np.sum(C ** 4)
    off = C[~np.eye(N, dtype=bool)]
    return {"N": int(N), "N_eff_returns_PR": float(pr_ret), "N_eff_pnl_PR_Csq": float(pr_pnl),
            "mean_abs_corr": float(np.mean(np.abs(off))) if N > 1 else None,
            "mean_corr": float(np.mean(off)) if N > 1 else None}


def run_era(X, P, a, b, rng, daily):
    pr = prep(X, a, b, P)
    if pr is None or pr["Z"].shape[1] < 3:
        return None
    Z, spans, info, T = pr["Z"], pr["spans"], pr["info"], pr["T"]
    N = Z.shape[1]
    K_fit = 60
    K = 60 if not daily else 250
    hs = [2, 3, 4, 6, 9, 12, 18, 24, 36, 48, 60] if not daily else [2, 3, 5, 10, 21, 42, 63, 126, 189, 250]
    hs = [h for h in hs if h <= K]
    uT, wT = group_T(spans, T, 0.01 if not daily else 0.05)
    bm1, bm2, bwh = (B_M1, B_M2, B_WH) if not daily else (100, 40, 100)
    res = {"period": [str(pr["dates"][0].date()), str(pr["dates"][-1].date())], "T_rows": int(T),
           "n_candidates": int(N), "T_median": float(np.median([b_ - a_ for a_, b_ in spans]))}
    res.update(neff_stats(Z))
    tau_cap = float(max(24.0, 0.5 * res["T_median"]))
    res["tau_cap_periods"] = tau_cap
    # ---- S0 distribution
    S0 = np.array([d["S0"] for d in info])
    Tyr = np.array([d["n"] for d in info]) / P
    res["S0_raw"] = {"mean": float(S0.mean()), "sd": float(S0.std()), "median": float(np.median(S0)),
                     "p10": float(np.percentile(S0, 10)), "p90": float(np.percentile(S0, 90)),
                     "frac_positive": float((S0 > 0).mean())}
    # ---- (i) ACF
    p = lag_products(Z, K)
    rho_hat = acf_from_products(p)
    nblk = BLOCK_MONTHS * P // 12
    boot_idx = [L.block_indices(T, nblk, rng) for _ in range(max(bm1, bm2))]
    rho_boot = np.array([acf_from_products(p, ix) for ix in boot_idx])
    res["acf"] = {"lags": list(range(1, K + 1)), "rho_hat": rho_hat, "se_boot": rho_boot.std(axis=0),
                  "white_noise_bias_approx": float(-1.0 / np.median([b_ - a_ for a_, b_ in spans]))}
    res["vr_acf"] = {"h": hs, "vr_hat": vr_from_acf(rho_hat, hs),
                     "se_boot": np.array([vr_from_acf(rb, hs) for rb in rho_boot]).std(axis=0)}
    # direct overlapping VR (check)
    vr_dir = []
    for h in hs:
        num, den = 0.0, 0.0
        for j, (a_, b_) in enumerate(spans):
            z = Z[a_:b_, j]
            if len(z) <= h + 5:
                continue
            cs = np.concatenate([[0.0], np.cumsum(z)])
            Sh = cs[h:] - cs[:-h]
            num += len(z) * np.mean(Sh ** 2) / h
            den += len(z) * np.mean(z ** 2)
        vr_dir.append(num / den)
    res["vr_direct"] = {"h": hs, "vr_hat": vr_dir}
    # ---- model-free summaries (white-noise Kendall bias removed) with block-bootstrap CIs
    rho_wn = np.zeros(K)
    for Tu, w in zip(uT, wT):
        rho_wn += w * L.expected_acf(int(Tu), K, [])
    rho_wn /= wT.sum()
    rho_bc = rho_hat - rho_wn
    rho_bc_boot = rho_boot - rho_wn
    bands = ([(1, 1), (2, 12), (13, 60)] if not daily else [(1, 1), (2, 5), (6, 21), (22, 63), (64, 250)])
    Wg = ([1, 2, 3, 4, 6, 9, 12, 18, 24, 36, 48, 60] if not daily else [1, 2, 3, 5, 10, 21, 42, 63, 126, 189, 250])

    def ic_curve(rb):
        out = []
        for W in Wg:
            k = np.arange(1, W)
            num = np.sum(rb[:W])
            den = W + 2 * np.sum((W - k) * rb[: W - 1])
            out.append(num / np.sqrt(den) if den > 0 else np.nan)   # IC = sum_{j<=W} rho_j / sqrt(W + 2 sum (W-k) rho_k)
        return np.array(out)

    def ci(v):
        v = np.asarray(v)
        return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]

    npar = {"rho_bias_wn": rho_wn[:12], "rho_bc_first12": rho_bc[:12], "bands": {}}
    for lo_, hi_ in bands:
        v = rho_bc[lo_ - 1: hi_].sum()
        vb = rho_bc_boot[:, lo_ - 1: hi_].sum(axis=1)
        npar["bands"][f"sum_rho_{lo_}_{hi_}"] = {"est": float(v), "se": float(vb.std()), "CI95": ci(vb)}
    vr_bc = vr_from_acf(rho_bc, hs)
    vr_bc_b = np.array([vr_from_acf(rb, hs) for rb in rho_bc_boot])
    npar["vr_bias_corrected"] = {"h": hs, "vr": vr_bc, "se": vr_bc_b.std(axis=0),
                                 "CI95_lo": np.percentile(vr_bc_b, 2.5, axis=0), "CI95_hi": np.percentile(vr_bc_b, 97.5, axis=0),
                                 "q_implied_(VRmax-1)/2": float((vr_bc[-1] - 1) / 2)}
    icc = ic_curve(rho_bc)
    icb = np.array([ic_curve(rb) for rb in rho_bc_boot])
    npar["ic_trailing_mean"] = {"W": Wg, "ic": icc, "CI95_lo": np.nanpercentile(icb, 2.5, axis=0),
                                "CI95_hi": np.nanpercentile(icb, 97.5, axis=0),
                                "W_opt": int(Wg[int(np.nanargmax(icc))]),
                                "W_opt_boot_dist": {str(w): float(np.mean(np.array(Wg)[np.nanargmax(icb, axis=1)] == w)) for w in Wg}}
    res["nonparam"] = npar
    # ---- commonality: average lagged cross-autocorrelation per pair vs own autocorrelation
    if N > 2:
        s = Z.sum(axis=1)
        Kc = 12 if not daily else 21
        own = np.array([p[:, k].sum() for k in range(Kc + 1)])
        tot = np.array([np.dot(s[: T - k], s[k:]) for k in range(Kc + 1)])
        cross = tot - own
        npairs = N * (N - 1)
        res["commonality"] = {"lags": list(range(1, Kc + 1)),
                              "own_acf": own[1:] / own[0],
                              "cross_acf_per_pair": cross[1:] / (npairs * own[0] / N),
                              "contemp_cross_corr_per_pair": float(cross[0] / (npairs * own[0] / N)),
                              "sum_own_1_%d" % Kc: float(own[1:].sum() / own[0]),
                              "sum_cross_1_%d" % Kc: float(cross[1:].sum() / (npairs * own[0] / N))}
    fits = {}
    for kind in (("M1", "M1t", "M2") if not daily else ("M1t", "M2")):
        spec = ModelSpec(kind, daily, tau_cap)
        for mode, Kf in (("acf", K_fit), ("vr", None)) if not daily else (("acf", 60), ("acf250", 250), ("vr", None)):
            md = "acf" if mode.startswith("acf") else "vr"
            Kuse = Kf if Kf is not None else max(hs)
            r = fit_acf(rho_hat, uT, wT, Kuse, spec, P, mode=md, hs=hs if md == "vr" else None)
            if r is None:
                continue
            summ = summarize_params(r.x, spec, P)
            summ["cost"] = float(r.cost)
            e = exp_acf(uT, wT, K, spec, r.x)
            if md == "acf":
                summ["fitted_acf_first12"] = e[:12]
                summ["expected_acf_all"] = e
            summ["fitted_vr"] = vr_from_acf(e, hs)
            Bn = bm1 if kind in ("M1", "M1t") else bm2
            if daily and mode == "acf250":
                Bn = 0
            reps = []
            for ib in range(Bn):
                rb = rho_boot[ib]
                rr = fit_acf(rb, uT, wT, Kuse, spec, P, starts=[r.x], mode=md, hs=hs if md == "vr" else None)
                if rr is not None:
                    reps.append(rr.x)
            summ = attach_cis(summ, np.array(reps), spec, P)
            summ["theta_hat"] = r.x
            if kind == "M1t" and len(reps):
                summ["boot_theta"] = np.round(np.array(reps), 6)
            fits[f"{mode}_{kind}"] = summ
        log(f"    {kind} acf/vr fits done")
    # ---- (ii) Whittle
    pgs = periodograms(Z, spans)
    edges = make_bins(pgs, 60 if not daily else 150)
    fb, Ib, nb = bin_pgs(pgs, edges)
    res["periodogram_binned"] = {"freq_cycles_per_period": fb, "I": Ib, "n": nb}
    for kind in (("M1", "M1t", "M2") if not daily else ("M1t", "M2")):
        spec = SpecW(kind, daily, tau_cap)
        r = whittle_fit(fb, Ib, nb, spec, P)
        if r is None:
            continue
        summ = summarize_params(r.x, spec, P)
        summ["nll"] = float(r.fun)
        summ["fitted_spectrum"] = L.model_spectrum(fb, spec.comps(r.x), spec.theta(r.x))
        reps = whittle_boot(pgs, edges, spec, r.x, P, bwh if kind in ("M1", "M1t") else bm2, rng)
        summ = attach_cis(summ, reps, spec, P)
        summ["theta_hat"] = r.x
        if kind == "M1t" and len(reps):
            summ["boot_theta"] = np.round(np.array(reps), 6)
        if spec.has_theta:
            summ["ma1_theta"] = float(r.x[-1])
        fits[f"whittle_{kind}"] = summ
    log("    whittle done")
    res["fits"] = fits
    # ---- noise-corrected S0 dispersion using the primary fit's long-run variance factor
    prim = fits.get("acf_M1t")
    if prim is not None:
        lrv = 1.0 + 2 * prim.get("theta1_lag1", 0.0)
        for c in prim["components"]:
            phi = c["phi"]
            lrv += 2 * c["A"] * phi / (1 - phi)
        se2 = lrv / Tyr
        sd_true2 = S0.var() - se2.mean()
        res["S0_raw"]["lrv_factor"] = float(lrv)
        res["S0_raw"]["mean_se2"] = float(se2.mean())
        res["S0_raw"]["sd_true_noise_corrected"] = float(np.sqrt(sd_true2)) if sd_true2 > 0 else 0.0
    res["candidates"] = [{"name": d["name"], "S0": d["S0"], "n": d["n"], "sd_ann": d["sd"] * np.sqrt(P)} for d in info]
    return res


def main(names):
    for name in names:
        X, P, meta = load_dataset(name)
        if X is None:
            log(f"{name}: not available, skipped")
            L.save_json({"dataset": name, "available": False}, f"P3_measure_{name}")
            continue
        daily = P == 252
        rng = np.random.default_rng(20270101 + sum(ord(ch) for ch in name))
        out = {"dataset": name, "available": True, "P": P, "meta": meta, "winsor_sd": WINSOR, "min_cover": MIN_COVER,
               "block_months": BLOCK_MONTHS, "eras": {}}
        log(f"{name}: shape {X.shape}, P={P}")
        for era, (a, b) in ERAS.items():
            if daily and era == "1963-2025":
                continue
            t0 = time.time()
            r = run_era(X, P, a, b, rng, daily)
            if r is None:
                log(f"  {era}: insufficient data")
                continue
            out["eras"][era] = r
            f = r["fits"].get("acf_M1t", {})
            c0 = f.get("components", [{}])[0]
            log(f"  {era}: N={r['n_candidates']} S0 mean={r['S0_raw']['mean']:.2f} sd={r['S0_raw']['sd']:.2f} "
                f"rho1={r['acf']['rho_hat'][0]:.3f} | M1t: A={c0.get('A', np.nan):.4f} tau={c0.get('tau_months', np.nan):.2f}m "
                f"S_loc={c0.get('S_loc', np.nan):.2f} CI={c0.get('S_loc_CI95')} tauCI={c0.get('tau_months_CI95')} "
                f"({time.time() - t0:.0f}s)")
        out["runtime_s"] = time.time() - T0
        p = L.save_json(out, f"P3_measure_{name}")
        log(f"saved {p}")


if __name__ == "__main__":
    main(sys.argv[1:] if len(sys.argv) > 1 else ["ff_m"])
