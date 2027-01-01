"""P3V: adversarial verification of P3 (local alpha: lifetime tau, local Sharpe S_loc, optimal trailing window).

Usage:  python3 experiments/P3V_verify.py <part> [<dataset> ...]
        parts: theory theory_a1 estimate boot null common realized netopt assemble
Each part updates its own key of results/P3V_verify.json (file-locked read-modify-write, so parts can run in parallel).

  theory    A. independent re-derivation + own Monte Carlo (own simulator, own seeds) of
               (a) predictive correlation of the trailing-W mean and the optimal W/tau,
               (b) the steady-state Kalman predictor (Riccati solved by iteration, not by P3's quadratic formula),
               (c) IR with N candidates, including correlated candidates, co-moving local alphas, common volatility,
                   correlation regimes and fat tails (tests P3's N_eff = N^2/sum C^2 and its explanation of the shortfall),
               (d) the detection / lifetime condition c = S_loc^2 tau_yr, continuum and annual-horizon IR,
               (e) the top-k winner's curse.
  estimate  B. a different estimator: pooled exact-Gaussian REML (restricted likelihood; identical to a state-space
               Kalman-filter likelihood with a diffuse mean, cross-checked below) for OSAP and JKP monthly, by era;
               profile likelihood in tau; LR test of 'no persistent component' with the composite-likelihood adjustment
               N_eff/N; reimplementation of P3's ACF estimator (must reproduce P3's acf_M1t fits exactly).
  boot      C1. parametric bootstrap at the fitted values: the fitted model is simulated with the empirical cross-sectional
               correlation (separable model) and the real spans, then re-estimated with P3's ACF estimator and with REML:
               small-sample bias and sampling distribution of A, tau, S_loc, q, the lag-1 term, band sums, W_opt, predicted IR.
  null      C2. null A = 0 (only the lag-1 term): how often the estimators 'find' a persistent component as strong as observed;
               parametric-bootstrap LR test.
  common    C3. null 'same tau in every era': parametric-bootstrap LR test and ratio/monotonicity tests of P3's claim that
               the lifetime shrinks era by era.
  realized  D. re-implementation of P3's realized local-alpha strategies, discover-then-use rule vs always-on, post-discovery
               event study, daily lag-1 autocorrelation by era, and predicted meta-IRs (closed form + Monte Carlo).
  theory_a1 A1 re-run after the low-SNR fix of the Riccati solver (iteration on D = a - P, relative stop).
  netopt    D2. simulation check of P3's net-optimal EWMA filters (memory, net meta-IR) with P3's parameters.
  assemble  E. verdicts on P3's key claims, problems, n_variants.
No look-ahead in any trading rule: positions formed at month-end t use returns through t and earn r_{t+1}.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import fcntl
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg, optimize, signal, stats

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
RESULTS = ROOT / "results"
OUTFILE = RESULTS / "P3V_verify.json"
T0 = time.time()
P = 12
ERAS = {"1963-1989": ("1963-07-01", "1989-12-31"), "1990-2007": ("1990-01-01", "2007-12-31"),
        "2008-2025": ("2008-01-01", "2025-12-31")}
ERA_FULL = ("1963-2025", ("1963-07-01", "2025-12-31"))
DATASETS = {"osap_m": "osap_ls_m", "jkp_m": "jkp_m"}
WINSOR, MIN_COVER = 6.0, 0.6
K_ACF = 60


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ===================================================================================================== JSON helpers
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        x = float(o)
        return None if not math.isfinite(x) else x
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def update_out(path_keys, obj):
    """Locked read-modify-write of OUTFILE: out[k1][k2]... = obj."""
    OUTFILE.touch(exist_ok=True)
    with open(OUTFILE, "r+", encoding="utf-8") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        txt = fh.read()
        out = json.loads(txt) if txt.strip() else {}
        d = out
        for k in path_keys[:-1]:
            d = d.setdefault(k, {})
        d[path_keys[-1]] = clean(obj)
        fh.seek(0)
        fh.truncate()
        fh.write(json.dumps(clean(out), indent=1, ensure_ascii=False, allow_nan=False))
        fh.flush()
        fcntl.flock(fh, fcntl.LOCK_UN)


def read_out():
    if not OUTFILE.exists():
        return {}
    txt = OUTFILE.read_text(encoding="utf-8")
    return json.loads(txt) if txt.strip() else {}


def r4(x, n=4):
    try:
        return None if x is None or not np.isfinite(x) else round(float(x), n)
    except TypeError:
        return None


# ===================================================================================================== model algebra (own)
def acf_vec(n, A, tau, th1=0.0):
    """Autocorrelation at lags 0..n-1 of a standardised series: rho(0)=1, rho(k)=A phi^k (+th1 at k=1), phi=e^{-1/tau}."""
    k = np.arange(n, dtype=float)
    r = A * np.exp(-k / tau) if tau > 0 else np.zeros(n)
    r[0] = 1.0
    if n > 1:
        r[1] += th1
    return r


def ic_rect_all(g, Wmax):
    """corr(trailing-W mean, next value) for W = 1..Wmax, for an autocovariance g[0..] (direct summation form)."""
    W = np.arange(1, Wmax + 1, dtype=float)
    gk = g[1:Wmax + 1]
    S1 = np.cumsum(gk)                                  # sum_{k=1}^{n} g(k)
    S2 = np.cumsum(np.arange(1, Wmax + 1) * gk)         # sum_{k=1}^{n} k g(k)
    C = S1 / W                                          # Cov(xbar_W, r_{t+1}) = (1/W) sum_{j=1}^{W} g(j)
    n = (W - 1).astype(int)
    S1m = np.concatenate([[0.0], S1])[n]
    S2m = np.concatenate([[0.0], S2])[n]
    V = (W * g[0] + 2 * (W * S1m - S2m)) / W ** 2       # (1/W^2)[W g0 + 2 sum_{k<W} (W-k) g(k)]
    return C / np.sqrt(V * g[0])


def kalman_riccati(a, phi, tol=1e-14, nmax=5_000_000):
    """Steady state of the one-step-ahead Kalman predictor for mu (AR(1), Var a) observed in unit white noise.
    Solved by iterating the Riccati recursion P <- phi^2 P/(P+1) + a(1-phi^2), written for D = a - P (the explained variance)
    to avoid cancellation at low SNR:  D <- phi^2 (a^2 + D(1-a)) / (1 + a - D), stopped on a RELATIVE change of D
    (independent of P3's closed form).  rho = sqrt(D/(1+a)).  The quadratic fixed point is returned as a cross-check."""
    D = 0.0
    for _ in range(nmax):
        Dn = phi * phi * (a * a + D * (1.0 - a)) / (1.0 + a - D)
        if abs(Dn - D) <= tol * Dn:
            D = Dn
            break
        D = Dn
    b = 1.0 + a - phi * phi * (1.0 - a)
    D_quad = 2.0 * phi * phi * a * a / (b + math.sqrt(max(b * b - 4.0 * phi * phi * a * a, 0.0)))
    Pv = a - D
    K = Pv / (Pv + 1.0)
    lam = phi * (1 - K)
    return {"P": Pv, "D": D, "K": K, "lam": lam, "g": phi * K, "rho": math.sqrt(max(D, 0.0) / (1 + a)),
            "rho_quadratic": math.sqrt(max(D_quad, 0.0) / (1 + a)), "memory": -1.0 / math.log(lam) if lam > 0 else 0.0}


def e_kalman(q):
    q = np.asarray(q, float)
    return np.sqrt(1.0 - (np.sqrt(1.0 + 2.0 * q) - 1.0) / q)


def x_star_low_snr():
    return optimize.brentq(lambda x: math.exp(x) - 1 - 2 * x, 0.5, 3.0)


# ===================================================================================================== data prep (P3 rules)
def load_panel(ds):
    if ds in DATASETS:
        return pd.read_parquet(CLEAN / f"{DATASETS[ds]}.parquet").astype("float64")
    return load_monthly(ds)[0]                     # ff_m, ind49_m (side check, estimate part only)


def prep(X, a, b):
    """Same rules as P3_measure.prep: cover >= 60% of the era, span = first..last finite, <= 5% internal NaN (set to the
    mean), standardise, winsorise at 6 sd, re-centre, re-scale."""
    x = X.loc[a:b]
    T = len(x)
    cover = x.notna().mean()
    Zs, spans, names = [], [], []
    for c in x.columns:
        if cover[c] < MIN_COVER:
            continue
        s = x[c].values.astype(float)
        ok = np.isfinite(s)
        i0, i1 = int(np.argmax(ok)), T - int(np.argmax(ok[::-1]))
        seg = s[i0:i1]
        okseg = np.isfinite(seg)
        if (~okseg).mean() > 0.05:
            continue
        mu, sd = seg[okseg].mean(), seg[okseg].std()
        if not np.isfinite(sd) or sd <= 0:
            continue
        z = np.clip((seg - mu) / sd, -WINSOR, WINSOR)
        z[~okseg] = 0.0
        z = z - z.mean()
        z = z / np.sqrt((z ** 2).mean())
        Zs.append(z)
        spans.append((i0, i1))
        names.append(c)
    Zf = np.zeros((T, len(Zs)))
    for j, ((i0, i1), z) in enumerate(zip(spans, Zs)):
        Zf[i0:i1, j] = z
    return {"Zs": Zs, "spans": spans, "names": names, "T": T, "Zf": Zf, "dates": x.index}


def corr_neff(Zf):
    """Cross-sectional correlation as in P3 (zero-filled Gram matrix) and N_eff = N^2 / sum C^2."""
    T, N = Zf.shape
    C = Zf.T @ Zf / T
    d = np.sqrt(np.clip(np.diag(C), 1e-12, None))
    C = C / np.outer(d, d)
    return C, float(N * N / np.sum(C ** 2))


def sqrt_psd(C, floor=1e-8):
    w, U = np.linalg.eigh(C)
    return U * np.sqrt(np.clip(w, floor, None))[None, :]


# ===================================================================================================== estimators
def exp_acf_ratio(T, rho_full, K):
    """E[sum_{t<=T-k} y_t y_{t+k}] / E[sum_t y_t^2] for y = x - mean(x), x stationary with autocorrelation rho_full.
    Own implementation (a_s = Cov(x_s, xbar) by FFT convolution); checked against the trace formula tr(D S_k D R)."""
    g = rho_full[:T]
    full = np.concatenate([g[:0:-1], g])
    a = signal.fftconvolve(full, np.ones(T))[T - 1:2 * T - 1] / T
    V = a.mean()
    cs = np.concatenate([[0.0], np.cumsum(a)])
    k = np.arange(1, K + 1)
    num = (T - k) * (g[1:K + 1] + V) - cs[T - k] - (cs[T] - cs[k])
    return num / (T * (1 - V))


class ACFLS:
    """P3's primary estimator (acf_M1t), reimplemented: pooled sample ACF (lags 1..60) fitted by least squares to its
    exact small-sample expectation (T-weighted over candidate lengths rounded to 1% of T); 8 starts as in P3."""

    def __init__(self, Zf, spans, T, K=K_ACF):
        self.K = K
        num = np.array([np.einsum("ij,ij->", Zf[:T - k], Zf[k:]) for k in range(K + 1)])
        self.rho_hat = num[1:] / num[0]
        Ts = np.array([b - a for a, b in spans])
        q = max(1, int(round(T * 0.01)))
        Tr = np.maximum(12, (np.round(Ts / q) * q).astype(int))
        self.uT, inv = np.unique(Tr, return_inverse=True)
        self.wT = np.bincount(inv, weights=Ts)
        self.Tm = int(max(self.uT.max(), K + 2))
        self.med_T = float(np.median(Ts))

    def expected(self, A, tau, th1):
        rho = acf_vec(self.Tm, A, tau, th1)
        out = np.zeros(self.K)
        for T, w in zip(self.uT, self.wT):
            out += w * exp_acf_ratio(int(T), rho, self.K)
        return out / self.wT.sum()

    def white_bias(self):
        return self.expected(0.0, 1.0, 0.0)

    def fit(self, cap, extra_starts=()):
        lo, hi = np.array([0.0, 0.0, -0.5]), np.array([0.9, math.log(cap), 0.5])
        starts = [np.array([A, math.log(t), 0.0]) for A in (0.01, 0.05) for t in (1.0, 3.0, 12.0, 60.0)]
        starts += [np.asarray(s, float) for s in extra_starts]
        best = None
        for st in starts:
            st = np.clip(st, lo + 1e-9, hi - 1e-9)
            try:
                r = optimize.least_squares(lambda p: self.rho_hat - self.expected(p[0], math.exp(p[1]), p[2]), st,
                                           bounds=(lo, hi), method="trf", x_scale="jac", max_nfev=400)
            except Exception:
                continue
            if best is None or r.cost < best.cost:
                best = r
        A, lt, th = best.x
        return {"A": float(A), "tau": float(math.exp(lt)), "th1": float(th), "cost": float(best.cost)}

    def bands(self):
        rb = self.rho_hat - self.white_bias()
        return {"sum_rho_1": float(rb[0]), "sum_rho_2_12": float(rb[1:12].sum()), "sum_rho_13_60": float(rb[12:60].sum())}


class REML:
    """Pooled restricted Gaussian likelihood: every candidate z_i ~ N(m_i 1, s_i^2 R(theta)), m_i integrated out (REML),
    s_i^2 profiled; candidates treated as independent (composite likelihood).  Series are left-aligned in a zero-padded
    (Tmax x N) matrix so one Cholesky of the Tmax-Toeplitz and one triangular solve serve all lengths (the Cholesky factor of
    a leading block is the leading block of the factor)."""

    def __init__(self, Zs):
        self.Ts = np.array([len(z) for z in Zs])
        self.Tmax = int(self.Ts.max())
        self.N = len(Zs)
        Y = np.zeros((self.Tmax, self.N))
        for j, z in enumerate(Zs):
            Y[:len(z), j] = z
        self.Y = Y
        self.mask = (np.arange(self.Tmax)[:, None] < self.Ts[None, :]).astype(float)
        self.idx = self.Ts - 1
        self.n1 = self.Ts - 1.0
        self.ones = np.ones(self.Tmax)

    def loglik(self, rho):
        R = linalg.toeplitz(rho[:self.Tmax])
        try:
            Lc = linalg.cholesky(R, lower=True, check_finite=False)
        except linalg.LinAlgError:
            return -1e12
        d = np.diag(Lc)
        if np.any(d <= 1e-9):
            return -1e12
        V = linalg.solve_triangular(Lc, self.Y, lower=True, check_finite=False) * self.mask
        u = linalg.solve_triangular(Lc, self.ones, lower=True, check_finite=False)
        logdet = 2 * np.cumsum(np.log(d))[self.idx]
        uu = np.cumsum(u * u)[self.idx]
        yy = np.einsum("ij,ij->j", V, V)
        uy = u @ V
        q = yy - uy * uy / uu
        q = np.maximum(q, 1e-300)
        return float(np.sum(-0.5 * (self.n1 * np.log(q / self.n1) + logdet + np.log(uu))))

    def nll(self, p, model, tau_fixed=None):
        if model == "M1t":
            A, lt, th = p
            tau = math.exp(lt) if tau_fixed is None else tau_fixed
        elif model == "M1":
            A, lt = p
            th, tau = 0.0, math.exp(lt)
        elif model == "M0t":
            A, tau, th = 0.0, 1.0, p[0]
        elif model == "M1t_tau":            # profile: tau fixed
            A, th = p
            tau = tau_fixed
        else:
            raise ValueError(model)
        return -self.loglik(acf_vec(self.Tmax, A, tau, th))

    def fit(self, model, cap=108.0, starts=None, tau_fixed=None, tmin=None):
        if model == "M1t":
            tmin = 1.0 if tmin is None else tmin
            bounds = [(0.0, 0.9), (math.log(tmin), math.log(cap)), (-0.45, 0.45)]
            starts = starts or [(0.02, math.log(3.0), 0.05), (0.03, math.log(12.0), 0.05), (0.01, math.log(40.0), 0.05)]
        elif model == "M1":
            tmin = 0.2 if tmin is None else tmin
            bounds = [(0.0, 0.9), (math.log(tmin), math.log(cap))]
            starts = starts or [(0.05, math.log(0.7)), (0.03, math.log(6.0)), (0.02, math.log(30.0))]
        elif model == "M0t":
            bounds = [(-0.45, 0.45)]
            starts = starts or [(0.05,)]
        elif model == "M1t_tau":
            bounds = [(0.0, 0.9), (-0.45, 0.45)]
            starts = starts or [(0.02, 0.05), (0.005, 0.08)]
        best = None
        for st in starts:
            st = [min(max(s, lo + 1e-7), hi - 1e-7) for s, (lo, hi) in zip(st, bounds)]
            r = optimize.minimize(self.nll, st, args=(model, tau_fixed), method="L-BFGS-B", bounds=bounds)
            if best is None or r.fun < best.fun:
                best = r
        p = best.x
        if model == "M1t":
            out = {"A": p[0], "tau": math.exp(p[1]), "th1": p[2]}
        elif model == "M1":
            out = {"A": p[0], "tau": math.exp(p[1]), "th1": 0.0}
        elif model == "M0t":
            out = {"A": 0.0, "tau": None, "th1": p[0]}
        else:
            out = {"A": p[0], "tau": tau_fixed, "th1": p[1]}
        out["loglik"] = -float(best.fun)
        out["x"] = [float(v) for v in p]
        return out


def s_loc(A):
    return math.sqrt(P * max(A, 0.0) / max(1 - A, 1e-9))


def derived(fit, n_eff):
    """S_loc, q, optimal trailing window and predicted meta-IR (per-period, persistent component only and with lag-1)."""
    A, tau, th1 = fit["A"], fit["tau"], fit.get("th1", 0.0)
    out = {"S_loc": s_loc(A), "q": s_loc(A) ** 2 * (tau or 0) / P if tau else 0.0}
    if tau is None or A <= 1e-8:
        out.update({"W_opt_persistent": None, "IC_persistent": 0.0, "IR_meta_pp_persistent": 0.0})
    else:
        g = acf_vec(241, A, tau, 0.0)
        ic = ic_rect_all(g, 240)
        j = int(np.argmax(ic))
        out.update({"W_opt_persistent": j + 1, "IC_persistent": float(ic[j]),
                    "IR_meta_pp_persistent": float(ic[j] / math.sqrt(1 + ic[j] ** 2) * math.sqrt(P * n_eff))})
        out["IC_W6_persistent"] = float(ic[5])
    g1 = acf_vec(241, A, tau if tau else 1.0, th1)
    ic1 = ic_rect_all(g1, 240)
    j1 = int(np.argmax(ic1))
    out.update({"W_opt_with_lag1": j1 + 1, "IC_with_lag1": float(ic1[j1]),
                "IR_meta_pp_with_lag1": float(ic1[j1] / math.sqrt(1 + ic1[j1] ** 2) * math.sqrt(P * n_eff))})
    return out


# ===================================================================================================== simulation
def simulate_panel(Lr, Lc, spans, T, rng):
    """Separable model: X = chol(R) E (T x N, iid columns with the target autocorrelation), Z = X Lc' so that
    Cov(Z_it, Z_j,t+k) = C_ij rho(k).  Each candidate keeps its real span; P3's standardisation is re-applied."""
    N = Lc.shape[0]
    X = Lr @ rng.standard_normal((T, N))
    Z = X @ Lc.T
    Zs = []
    Zf = np.zeros((T, N))
    for j, (i0, i1) in enumerate(spans):
        z = Z[i0:i1, j]
        z = np.clip((z - z.mean()) / z.std(), -WINSOR, WINSOR)
        z = z - z.mean()
        z = z / np.sqrt((z ** 2).mean())
        Zs.append(z)
        Zf[i0:i1, j] = z
    return Zs, Zf


def chol_toeplitz(rho, T):
    return linalg.cholesky(linalg.toeplitz(rho[:T]), lower=True)


def summarize(vals, truth=None, lo_bound=None, hi_bound=None):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return None
    out = {"n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)), "sd": float(v.std()),
           "p2.5": float(np.percentile(v, 2.5)), "p16": float(np.percentile(v, 16)),
           "p84": float(np.percentile(v, 84)), "p97.5": float(np.percentile(v, 97.5))}
    if truth is not None and np.isfinite(truth):
        out["truth"] = float(truth)
        out["bias_mean"] = float(v.mean() - truth)
        out["bias_median"] = float(np.median(v) - truth)
        if truth > 0 and np.all(v > 0):
            out["bias_median_log_ratio"] = float(np.median(np.log(v / truth)))
    if lo_bound is not None:
        out["frac_at_lower_bound"] = float(np.mean(v <= lo_bound))
    if hi_bound is not None:
        out["frac_at_upper_bound"] = float(np.mean(v >= hi_bound))
    return out


# ===================================================================================================== PART A: theory
def sim_local(n, T, a, phi, rng, mu0=None):
    """n independent series r = mu + eps (sd(eps) = 1), mu stationary AR(1) with variance a; explicit time loop."""
    s = math.sqrt(a * (1 - phi * phi))
    m = rng.standard_normal(n) * math.sqrt(a) if mu0 is None else mu0
    mu = np.empty((n, T))
    for t in range(T):
        m = phi * m + s * rng.standard_normal(n)
        mu[:, t] = m
    return mu + rng.standard_normal((n, T))


def trail_mean(r, W):
    cs = np.concatenate([np.zeros((r.shape[0], 1)), np.cumsum(r, axis=1)], axis=1)
    out = np.full(r.shape, np.nan)
    out[:, W - 1:] = (cs[:, W:] - cs[:, :-W]) / W
    return out


def theory_A1():
    """A1: closed forms (root of e^x = 1 + 2x, coefficient, exact discrete optimum, Kalman low-SNR limit, e_K and memory)."""
    xs = x_star_low_snr()
    fmax = (1 - math.exp(-xs)) / math.sqrt(xs)
    a_small, tau_big = 1e-7, 400.0
    g = acf_vec(4001, a_small / (1 + a_small), tau_big) * (1 + a_small)       # autocovariance g0 = 1 + a, g(k) = a phi^k
    g[0] = 1 + a_small
    ic = ic_rect_all(g, 4000)
    jst = int(np.argmax(ic))
    klim = {}
    for a_, tau_ in ((1e-6, 100.0), (1e-8, 1000.0), (1e-10, 10000.0)):
        kf_ = kalman_riccati(a_, math.exp(-1 / tau_))
        klim[f"kalman_low_snr_rho_over_a_sqrt_tau_(a={a_:.0e},tau={tau_:.0f})"] = kf_["rho"] / (a_ * math.sqrt(tau_))
        klim[f"kalman_low_snr_quadratic_check_(a={a_:.0e},tau={tau_:.0f})"] = kf_["rho_quadratic"] / (a_ * math.sqrt(tau_))
    A1 = {"x_star_root_e^x=1+2x": xs, "rho_max_coef": fmax,
          "discrete_check_a=1e-7_tau=400": {"W_star_over_tau": (jst + 1) / tau_big,
                                            "rho_max_over_a_sqrt_tau": float(ic[jst] / (a_small * math.sqrt(tau_big)))},
          **klim,
          "kalman_low_snr_limit_closed=1/sqrt(2)": 1 / math.sqrt(2.0),
          "rect_over_kalman_low_snr": fmax / math.sqrt(0.5)}
    rows = []
    for q in (0.25, 0.8889, 1.0, 4.0, 9.9, 45.0):
        tau = 2000.0
        a = q / tau
        kf = kalman_riccati(a, math.exp(-1 / tau))
        rows.append({"q": q, "e_K_closed": float(e_kalman(q)), "e_K_discrete_tau2000": kf["rho"] * math.sqrt(1 + a) / math.sqrt(a),
                     "memory_over_tau_discrete": kf["memory"] / tau, "memory_over_tau_closed": 1 / math.sqrt(1 + 2 * q)})
    A1["e_K_and_memory"] = rows
    log(f"A1 x*={xs:.5f} fmax={fmax:.5f} discrete W*/tau={(jst + 1) / tau_big:.4f} kalman coefs=" +
        ", ".join(f"{v:.5f}" for k, v in klim.items() if "quadratic" not in k))
    return A1, 3 + len(rows)


def part_theory_a1():
    """Re-run A1 after the low-SNR fix of kalman_riccati (iteration on D with a relative stop) and re-evaluate the deterministic
    Kalman quantities stored in A2/A4 with the fixed solver (the Monte Carlo numbers do not depend on it except through the
    filter gains, which are unchanged to the precision shown below)."""
    out = read_out()
    A = out["A_theory"]
    A1, _ = theory_A1()
    update_out(["A_theory", "A1_closed_forms"], A1)
    diffs = []
    A2 = A["A2_mc_trailing_window_and_kalman"]
    for r_ in A2:
        kf = kalman_riccati(r_["S_loc"] ** 2 / P, math.exp(-1 / r_["tau"]))
        diffs.append(abs(kf["rho"] - r_["kalman"]["analytic_riccati"]))
        diffs.append(abs(kf["rho"] - kf["rho_quadratic"]))
    for r_ in A["A4_condition"]["continuum_table"]:
        if r_.get("discrete_monthly_IR_pp_kalman") is not None:
            tau = r_["tau_months"]
            kf = kalman_riccati(r_["S_loc"] ** 2 / P, math.exp(-1 / tau))
            diffs.append(abs(kf["rho"] / math.sqrt(1 + kf["rho"] ** 2) * math.sqrt(P) - r_["discrete_monthly_IR_pp_kalman"]))
    for r_ in A["A4_condition"]["annual_horizon_mc"]:
        kf = kalman_riccati(r_["S_loc"] ** 2 / P, math.exp(-1 / r_["tau_months"]))
        diffs.append(abs(kf["rho"] / math.sqrt(1 + kf["rho"] ** 2) * math.sqrt(P) - r_["IR_pp_closed"]))
    update_out(["A_theory", "kalman_solver_fix_check"],
               {"note": "first version stopped the Riccati iteration on an absolute change of 1e-15, which at a = 1e-8 stopped after one "
                        "step; the solver now iterates on D = a - P with a relative stop and is cross-checked with the quadratic fixed point",
                "max_abs_diff_of_stored_A2_A4_kalman_quantities_vs_fixed_solver": max(diffs)})
    log(f"theory_a1 done; max diff of stored Kalman quantities vs fixed solver {max(diffs):.2e}")


def part_theory():
    rng = np.random.default_rng(777_2027)
    res = {}
    nv = 0
    A1, nA1 = theory_A1()
    res["A1_closed_forms"] = A1
    nv += nA1

    # ---------------- A2 Monte Carlo of the trailing-W correlation, W* and the Kalman correlation
    cases = [(0.5, 12), (1.0, 6), (1.0, 24), (0.7, 60), (0.59, 5.4), (0.64, 18.0)]
    Wg = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 22, 24, 30, 36, 48, 60, 90, 120]
    A2 = []
    n_grp, n_per, Tm = 20, 200, 2400
    for S, tau in cases:
        a, phi = S * S / P, math.exp(-1 / tau)
        g = np.concatenate([[1 + a], a * phi ** np.arange(1, 1001)])
        ic_an = ic_rect_all(g, 1000)
        kf = kalman_riccati(a, phi)
        Wstar = int(np.argmax(ic_an)) + 1
        Wset = sorted(set(Wg + [Wstar]))
        Wmax = max(Wset)
        corr_g = {w: [] for w in Wset}
        corr_k = []
        for gi in range(n_grp):
            r = sim_local(n_per, Tm + Wmax + 1, a, phi, rng)
            y = r[:, Wmax:]
            for w in Wset:
                x = trail_mean(r, w)[:, Wmax - 1:-1]
                corr_g[w].append(np.corrcoef(x.ravel(), y.ravel())[0, 1])
            f = signal.lfilter([kf["g"]], [1.0, -kf["lam"]], r, axis=1)[:, Wmax - 1:-1]
            corr_k.append(np.corrcoef(f.ravel(), y.ravel())[0, 1])
        curve = []
        for w in Wset:
            v = np.array(corr_g[w])
            curve.append({"W": w, "mc": float(v.mean()), "se": float(v.std(ddof=1) / math.sqrt(n_grp)),
                          "analytic": float(ic_an[w - 1]), "z": float((v.mean() - ic_an[w - 1]) / (v.std(ddof=1) / math.sqrt(n_grp)))})
        mcv = np.array([c["mc"] for c in curve])
        w95 = np.where(ic_an >= 0.95 * ic_an.max())[0] + 1
        w90 = np.where(ic_an >= 0.90 * ic_an.max())[0] + 1
        kv = np.array(corr_k)
        row = {"S_loc": S, "tau": tau, "q": a * tau, "W_star_analytic": Wstar, "W_star_over_tau": Wstar / tau,
               "W_star_mc_grid_argmax": int(Wset[int(np.argmax(mcv))]), "rho_max_analytic": float(ic_an.max()),
               "flat_optimum_W_range_95pct_of_max": [int(w95.min()), int(w95.max())],
               "flat_optimum_W_range_90pct_of_max": [int(w90.min()), int(w90.max())],
               "max_abs_z_curve": float(np.max(np.abs([c["z"] for c in curve]))), "curve": curve,
               "kalman": {"analytic_riccati": kf["rho"], "mc": float(kv.mean()), "se": float(kv.std(ddof=1) / math.sqrt(n_grp)),
                          "memory_periods": kf["memory"]},
               "rect_over_kalman": float(ic_an.max() / kf["rho"]),
               "n_series": n_grp * n_per, "T": Tm}
        A2.append(row)
        nv += len(Wset) + 1
        log(f"A2 S={S} tau={tau}: W* an={Wstar} mc={row['W_star_mc_grid_argmax']} 95%-range={row['flat_optimum_W_range_95pct_of_max']} "
            f"max|z|={row['max_abs_z_curve']:.2f} K an={kf['rho']:.4f} mc={kv.mean():.4f}+-{row['kalman']['se']:.4f}")
    res["A2_mc_trailing_window_and_kalman"] = A2
    # precision re-check of the one case where both P3's MC and ours sat ~3 SE above the closed form (S=1, tau=24)
    S, tau, W = 1.0, 24.0, 16
    a, phi = S * S / P, math.exp(-1 / tau)
    g = np.concatenate([[1 + a], a * phi ** np.arange(1, 400)])
    Cth = g[1:W + 1].sum() / W
    kk = np.arange(1, W)
    Vth = (W * g[0] + 2 * np.sum((W - kk) * g[1:W])) / W ** 2
    mom = []
    for gi in range(30):
        r = sim_local(300, 3000, a, phi, rng)
        x = trail_mean(r, W)[:, 199:-1]
        y = r[:, 200:]
        xm, ym = x - x.mean(), y - y.mean()
        mom.append([(ym * ym).mean(), (xm * ym).mean(), (xm * xm).mean(), (xm * ym).mean() / math.sqrt((xm * xm).mean() * (ym * ym).mean())])
    mom = np.array(mom)
    th = [1 + a, Cth, Vth, Cth / math.sqrt(Vth * (1 + a))]
    res["A2b_precision_check_S1_tau24_W16"] = {nm: {"mc": float(mom[:, i].mean()), "se": float(mom[:, i].std(ddof=1) / math.sqrt(30)),
                                                     "theory": float(th[i]),
                                                     "z": float((mom[:, i].mean() - th[i]) / (mom[:, i].std(ddof=1) / math.sqrt(30)))}
                                                for i, nm in enumerate(["Var(r)", "Cov(xbar,r_next)", "Var(xbar)", "rho"])}
    log(f"A2b precision check: {res['A2b_precision_check_S1_tau24_W16']['rho']}")
    nv += 1

    # ---------------- A3 IR with N candidates: independent, correlated, co-moving local alphas, common vol, regimes, fat tails
    def sim_multi(n_paths, N, T, a, phi, rho_noise=0.0, w_common=0.0, vol_sd=0.0, vol_phi=0.95, regime=None, t_df=None):
        burn = 60
        TT = T + burn
        out = np.empty((n_paths, T, N))
        s = math.sqrt(1 - phi * phi)
        for p_ in range(n_paths):
            # local alphas: independent part + common part (both AR(1) with the same phi)
            u = np.empty((TT, N))
            f = np.empty(TT)
            uu = rng.standard_normal(N)
            ff = rng.standard_normal()
            for t in range(TT):
                uu = phi * uu + s * rng.standard_normal(N)
                ff = phi * ff + s * rng.standard_normal()
                u[t] = uu
                f[t] = ff
            mu = math.sqrt(a) * (math.sqrt(1 - w_common) * u + math.sqrt(w_common) * f[:, None])
            if t_df is not None:
                e_id = rng.standard_t(t_df, (TT, N)) / math.sqrt(t_df / (t_df - 2))
                e_c = rng.standard_t(t_df, TT) / math.sqrt(t_df / (t_df - 2))
            else:
                e_id = rng.standard_normal((TT, N))
                e_c = rng.standard_normal(TT)
            if regime is not None:                      # correlation regimes: rho_noise_t in {lo, hi}, Markov, p(stay)=0.95
                lo, hi = regime
                st = np.empty(TT)
                cur = 0
                for t in range(TT):
                    if rng.random() > 0.95:
                        cur = 1 - cur
                    st[t] = hi if cur else lo
                eps = np.sqrt(st)[:, None] * e_c[:, None] + np.sqrt(1 - st)[:, None] * e_id
            else:
                eps = math.sqrt(rho_noise) * e_c[:, None] + math.sqrt(1 - rho_noise) * e_id
            if vol_sd > 0:
                h = np.empty(TT)
                hh = 0.0
                sv = vol_sd * math.sqrt(1 - vol_phi ** 2)
                for t in range(TT):
                    hh = vol_phi * hh + sv * rng.standard_normal()
                    h[t] = hh
                sig = np.exp(h - vol_sd ** 2)           # E[sig^2] = 1
                eps = eps * sig[:, None]
            out[p_] = (mu + eps)[burn:]
        return out

    A3 = []
    S, tau, W, N = 0.6, 6.0, 6, 40
    a, phi = S * S / P, math.exp(-1 / tau)
    designs = [("independent", {}), ("noise_corr_0.3", {"rho_noise": 0.3}),
               ("separable_0.3 (local alphas as correlated as noise)", {"rho_noise": 0.3, "w_common": 0.3}),
               ("common_local_alpha_50pct_noise_corr_0.05", {"rho_noise": 0.05, "w_common": 0.5}),
               ("common_stochastic_vol_noise_corr_0.2", {"rho_noise": 0.2, "vol_sd": 0.5}),
               ("correlation_regimes_0.0/0.4", {"regime": (0.0, 0.4)}),
               ("fat_tails_t4_noise_corr_0.2", {"rho_noise": 0.2, "t_df": 4}),
               ("data_calibrated_OSAP_2008-25_common_local_15pct_noise_corr_0.02", {"rho_noise": 0.02, "w_common": 0.15}),
               ("extreme_common_local_alpha_90pct_noise_corr_0.05", {"rho_noise": 0.05, "w_common": 0.9}),
               ("correlation_regimes_0.0/0.2", {"regime": (0.0, 0.2)})]
    for name, kw in designs:
        r = sim_multi(120, N, 480, a, phi, **kw)          # (paths, T, N)
        cs = np.cumsum(r, axis=1)
        tm = np.full(r.shape, np.nan)
        tm[:, W - 1:] = cs[:, W - 1:] - np.concatenate([np.zeros((r.shape[0], 1, N)), cs[:, :-W]], axis=1)
        tm /= W
        pnl = tm[:, W - 1:-1] * r[:, W:]                   # position at t earns r_{t+1}
        pn = pnl.reshape(-1, N)
        sr_single = float(np.mean(pn.mean(0) / pn.std(0)) * math.sqrt(P))
        port = pn.mean(1)
        sr_meta = float(port.mean() / port.std() * math.sqrt(P))
        rr = r.reshape(-1, N)
        C = np.corrcoef(rr.T)
        Cp = np.corrcoef(pn.T)
        row = {"design": name, "S_loc": S, "tau": tau, "W": W, "N": N, "IR_single_pp": sr_single, "IR_meta_pp": sr_meta,
               "N_eff_realized=(IR_meta/IR_single)^2": (sr_meta / sr_single) ** 2,
               "N_eff_model=N^2/sum(C^2)": float(N * N / np.sum(C ** 2)),
               "N_eff_from_pnl_corr=N^2/sum(Cpnl)": float(N * N / np.sum(Cp)),
               "mean_return_corr": float(C[~np.eye(N, dtype=bool)].mean()),
               "mean_pnl_corr": float(Cp[~np.eye(N, dtype=bool)].mean())}
        row["realized_over_model"] = row["N_eff_realized=(IR_meta/IR_single)^2"] / row["N_eff_model=N^2/sum(C^2)"]
        A3.append(row)
        nv += 1
        log(f"A3 {name}: IR1={sr_single:.3f} IRmeta={sr_meta:.3f} Neff real={row['N_eff_realized=(IR_meta/IR_single)^2']:.1f} "
            f"model={row['N_eff_model=N^2/sum(C^2)']:.1f} pnlcorr={row['N_eff_from_pnl_corr=N^2/sum(Cpnl)']:.1f} ratio={row['realized_over_model']:.2f}")
    res["A3_IR_with_N_candidates"] = A3

    # ---------------- A4 detection / lifetime condition
    def q_for(IR, S):
        if IR >= S:
            return None
        return optimize.brentq(lambda q: S * float(e_kalman(q)) - IR, 1e-9, 1e9)
    tab = []
    for IR, S in [(0.5, 1.0), (0.5, 0.75), (1.0, 1.5), (1.0, 2.0), (0.5, 1.12), (0.5, 0.6)]:
        q = q_for(IR, S)
        row = {"IR_target": IR, "S_loc": S, "c=q": q, "tau_months": None if q is None else q / S ** 2 * 12,
               "heuristic_c_z=2": 4.0}
        if q is not None:
            tau = q / S ** 2 * 12
            kf = kalman_riccati(S * S / P, math.exp(-1 / tau))
            row["discrete_monthly_IR_pp_kalman"] = kf["rho"] / math.sqrt(1 + kf["rho"] ** 2) * math.sqrt(P)
        tab.append(row)
        nv += 1
    # annual-horizon IR by Monte Carlo (steady-state Kalman/EWMA position, sum of 12 monthly P&Ls)
    pts = [(1.1211, 112.68, 0.5), (0.9871, 240.0, 0.4963), (0.9871, 480.0, None), (0.9871, 1200.0, None),
           (0.7654, 1200.0, None), (4.0, 2.746, 0.8454), (6.0, 2.0, None), (8.0, 1.5, None), (1.0, 6.0, None),
           (0.6, 6.0, None)]
    ann = []
    for S, tau, p3v in pts:
        a, phi = S * S / P, math.exp(-1 / tau)
        kf = kalman_riccati(a, phi)
        burn = int(min(6000, max(600, 12 * kf["memory"], 3 * tau)))
        years = 60
        n = 3000 if tau < 500 else 4000
        sums = []
        for chunk in range(4):
            r = sim_local(n // 4, burn + years * 12 + 1, a, phi, rng)
            f = signal.lfilter([kf["g"]], [1.0, -kf["lam"]], r, axis=1)
            pnl = f[:, burn:-1] * r[:, burn + 1:]
            sums.append(pnl[:, :years * 12].reshape(pnl.shape[0], years, 12).sum(axis=2).ravel())
        sm = np.concatenate(sums)
        ann.append({"S_loc": S, "tau_months": tau, "IR_annual_mc": float(sm.mean() / sm.std()),
                    "IR_pp_closed": kf["rho"] / math.sqrt(1 + kf["rho"] ** 2) * math.sqrt(P),
                    "IR_limit_tau_inf=S/sqrt(1+2S^2)": S / math.sqrt(1 + 2 * S * S), "P3_grid_value": p3v})
        nv += 1
        log(f"A4 annual IR S={S} tau={tau}: MC {ann[-1]['IR_annual_mc']:.3f} (P3 {p3v}) limit {ann[-1]['IR_limit_tau_inf=S/sqrt(1+2S^2)']:.3f}")
    res["A4_condition"] = {"continuum_table": tab, "annual_horizon_mc": ann}

    # ---------------- A5 top-k winner's curse (sd0 = 0): E[fwd - cs mean | top-k] = beta x (trailing - cs mean), beta = C/V
    S, tau, W, N, k = 1.0, 12.0, 12, 200, 5
    a, phi = S * S / P, math.exp(-1 / tau)
    g = np.concatenate([[1 + a], a * phi ** np.arange(1, 50)])
    Cw = g[1:W + 1].sum() / W
    kk = np.arange(1, W)
    Vw = (W * g[0] + 2 * np.sum((W - kk) * g[1:W])) / W ** 2
    beta = Cw / Vw
    fw, tr = [], []
    for rep in range(3):
        r = sim_local(N, 1500, a, phi, rng)
        xb = trail_mean(r, W)[:, W - 1:-1]
        y = r[:, W:]
        order = np.argsort(-xb, axis=0)[:k]
        sel_x = np.take_along_axis(xb, order, axis=0).mean(0) - xb.mean(0)
        sel_y = np.take_along_axis(y, order, axis=0).mean(0) - y.mean(0)
        fw.append(sel_y)
        tr.append(sel_x)
    fw, tr = np.concatenate(fw), np.concatenate(tr)
    res["A5_topk"] = {"S_loc": S, "tau": tau, "W": W, "N": N, "k": k, "beta_analytic": beta, "beta_mc": float(fw.mean() / tr.mean()),
                      "fraction_lost_analytic": 1 - beta, "P3_claim": {"analytic": 0.349, "mc": 0.357}}
    log(f"A5 beta analytic={beta:.4f} mc={fw.mean() / tr.mean():.4f}")
    nv += 1
    res["n_variants"] = nv
    update_out(["A_theory"], res)


# ===================================================================================================== PART B: estimate
def kalman_diffuse_loglik(y, A, tau, th1, kappa=1e8):
    """Exact state-space likelihood of y_t = m + mu_t + e_t + theta e_{t-1} (mu AR(1) var A, e white) with a diffuse
    prior on m (variance kappa), scale 1.  Returns loglik + 0.5 log(kappa) (the diffuse/REML form up to a constant)."""
    phi = math.exp(-1 / tau)
    c = th1 / (1 - A)
    theta = 0.0 if abs(c) < 1e-12 else (1 - math.sqrt(1 - 4 * c * c)) / (2 * c)
    s2e = (1 - A) / (1 + theta ** 2)
    Tm = np.array([[1, 0, 0, 0], [0, phi, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0]], float)
    Q = np.diag([0.0, A * (1 - phi ** 2), s2e, 0.0])
    Zv = np.array([1.0, 1.0, 1.0, theta])
    x = np.zeros(4)
    Pm = np.diag([kappa, A, s2e, s2e])
    ll = 0.0
    for t in range(len(y)):
        v = y[t] - Zv @ x
        F = Zv @ Pm @ Zv
        Kg = Pm @ Zv / F
        ll += -0.5 * (math.log(2 * math.pi) + math.log(F) + v * v / F)
        x = x + Kg * v
        Pm = Pm - np.outer(Kg, Zv @ Pm)
        x = Tm @ x
        Pm = Tm @ Pm @ Tm.T + Q
    return ll + 0.5 * math.log(kappa)


def reml_fixed_scale(y, A, tau, th1):
    T = len(y)
    R = linalg.toeplitz(acf_vec(T, A, tau, th1))
    Lc = linalg.cholesky(R, lower=True)
    v = linalg.solve_triangular(Lc, y, lower=True)
    u = linalg.solve_triangular(Lc, np.ones(T), lower=True)
    q = v @ v - (u @ v) ** 2 / (u @ u)
    return -0.5 * ((T - 1) * math.log(2 * math.pi) + 2 * np.sum(np.log(np.diag(Lc))) + math.log(u @ u) + q)


def part_estimate(dsets):
    P3 = {ds: json.loads((RESULTS / f"P3_measure_{ds}.json").read_text(encoding="utf-8")) for ds in dsets}
    nv = 0
    for ds in dsets:
        X = load_panel(ds)
        res = {}
        for era, (a, b) in list(ERAS.items()) + [ERA_FULL]:
            t0 = time.time()
            pr = prep(X, a, b)
            C, neff = corr_neff(pr["Zf"])
            N = len(pr["Zs"])
            medT = float(np.median([len(z) for z in pr["Zs"]]))
            cap = max(24.0, 0.5 * medT)
            # P3 estimator reimplemented
            acf = ACFLS(pr["Zf"], pr["spans"], pr["T"])
            fa = acf.fit(cap)
            p3f = P3[ds]["eras"][era]["fits"]["acf_M1t"]
            p3c = p3f["components"][0]
            # REML fits
            m = REML(pr["Zs"])
            f1t = m.fit("M1t", cap)
            f1 = m.fit("M1", cap)
            f0 = m.fit("M0t", cap)
            f1t_nc = m.fit("M1t", 5000.0, starts=[(f1t["A"], math.log(f1t["tau"]), f1t["th1"]), (0.01, math.log(300.0), 0.05)])
            # profile likelihood over tau
            grid = sorted(set([1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 18.0, 24.0, 30.0, 36.0, 48.0, 60.0,
                               80.0, cap]))
            grid = [t for t in grid if t <= cap]
            prof = []
            st = (f1t["A"], f1t["th1"])
            for tau in grid:
                fp = m.fit("M1t_tau", cap, starts=[st, (0.02, 0.05), (0.002, f0["th1"])], tau_fixed=tau)
                prof.append({"tau": tau, "dll_raw": fp["loglik"] - f1t["loglik"], "A": fp["A"], "th1": fp["th1"]})
            adj = neff / N                                     # composite-likelihood adjustment (pooled info ~ N_eff series)
            thr_raw = 1.92 / adj
            inside = [p_["tau"] for p_ in prof if p_["dll_raw"] >= -thr_raw]
            LR_raw = 2 * (f1t["loglik"] - f0["loglik"])
            LR_adj = LR_raw * adj
            # chi-bar-square boundary p-value (A >= 0, tau nuisance): 0.5 chi2_1 + 0.5 chi2_2 as a rough reference
            p_chibar = 0.5 * stats.chi2.sf(LR_adj, 1) + 0.5 * stats.chi2.sf(LR_adj, 2)
            # Kalman filter cross-check on 3 candidates at two parameter points
            kcheck = []
            for j in range(min(3, N)):
                y = pr["Zs"][j]
                for (A_, tau_, th_) in [(f1t["A"], f1t["tau"], f1t["th1"]), (0.08, 3.0, 0.0)]:
                    kl = kalman_diffuse_loglik(y, A_, tau_, th_)
                    rl = reml_fixed_scale(y, A_, tau_, th_)
                    kcheck.append({"cand": j, "A": A_, "tau": tau_, "th1": th_, "kalman_diffuse": kl, "toeplitz_reml": rl,
                                   "diff": kl - rl})
            diffs = np.array([c_["diff"] for c_ in kcheck])
            row = {"N": N, "T": pr["T"], "median_T": medT, "tau_cap": cap, "N_eff=N^2/sumC^2": neff,
                   "P3_N_eff": P3[ds]["eras"][era]["N_eff_returns_PR"],
                   "acf_estimator_reimplemented": {**fa, "S_loc": s_loc(fa["A"]), "q": s_loc(fa["A"]) ** 2 * fa["tau"] / P},
                   "P3_acf_M1t": {"A": p3c["A"], "tau": p3c["tau_months"], "th1": p3f["theta1_lag1"], "S_loc": p3c["S_loc"],
                                  "tau_CI95": p3c.get("tau_months_CI95"), "S_loc_CI95": p3c.get("S_loc_CI95")},
                   "reproduces_P3": bool(abs(fa["tau"] - p3c["tau_months"]) < 0.02 * p3c["tau_months"] + 1e-3
                                         and abs(fa["A"] - p3c["A"]) < 1e-3),
                   "REML_M1t": {**f1t, **derived(f1t, neff)}, "REML_M1": {**f1, **derived(f1, neff)},
                   "REML_M0t_lag1_only": f0, "REML_M1t_uncapped_tau": {**f1t_nc, "S_loc": s_loc(f1t_nc["A"])},
                   "profile_tau": prof, "composite_adjustment=N_eff/N": adj,
                   "profile_CI95_tau_adjusted": [min(inside), max(inside)] if inside else None,
                   "profile_CI95_tau_naive_(independent_candidates)": [min(p_["tau"] for p_ in prof if p_["dll_raw"] >= -1.92),
                                                                       max(p_["tau"] for p_ in prof if p_["dll_raw"] >= -1.92)],
                   "LR_persistent_vs_lag1_only": {"raw": LR_raw, "adjusted": LR_adj, "p_chibar_adjusted": p_chibar},
                   "band_sums_bias_corrected": acf.bands(),
                   "kalman_vs_toeplitz_check": {"max_abs_diff_minus_const": float(np.max(np.abs(diffs - diffs.mean()))),
                                                "const": float(diffs.mean()), "expected_const=-0.5*log(2pi)": -0.5 * math.log(2 * math.pi),
                                                "rows": kcheck}}
            res[era] = row
            nv += 6
            log(f"{ds} {era}: N={N} Neff={neff:.1f} | ACF(P3 reimpl) A={fa['A']:.4f} tau={fa['tau']:.2f} th1={fa['th1']:.4f} "
                f"(P3 tau {p3c['tau_months']:.2f}) | REML M1t A={f1t['A']:.4f} tau={f1t['tau']:.2f} th1={f1t['th1']:.4f} "
                f"S={s_loc(f1t['A']):.2f} | LRraw={LR_raw:.1f} adj={LR_adj:.2f} p={p_chibar:.3f} | prof CI adj={row['profile_CI95_tau_adjusted']} "
                f"naive={row['profile_CI95_tau_naive_(independent_candidates)']} | KF diff const={diffs.mean():.4f} "
                f"spread={row['kalman_vs_toeplitz_check']['max_abs_diff_minus_const']:.2e} ({time.time() - t0:.0f}s)")
        update_out(["B_estimate", ds], res)
    return nv


# ===================================================================================================== PART C: bootstrap designs
def era_setup(X, era):
    a, b = ERAS[era] if era in ERAS else ERA_FULL[1]
    pr = prep(X, a, b)
    C, neff = corr_neff(pr["Zf"])
    medT = float(np.median([len(z) for z in pr["Zs"]]))
    cap = max(24.0, 0.5 * medT)
    return pr, C, neff, cap


def one_replicate(Lr, Lc, pr, cap, neff, rng, truth_start, do_acf=True, do_m0=False):
    Zs, Zf = simulate_panel(Lr, Lc, pr["spans"], pr["T"], rng)
    out = {}
    if do_acf:
        acf = ACFLS(Zf, pr["spans"], pr["T"])
        fa = acf.fit(cap)
        out["acf"] = {**fa, **derived(fa, neff)}
        out["bands"] = acf.bands()
    m = REML(Zs)
    st = [truth_start, (0.02, math.log(3.0), 0.05), (0.01, math.log(40.0), 0.05)]
    fr = m.fit("M1t", cap, starts=st)
    out["reml"] = {**fr, **derived(fr, neff)}
    if do_m0:
        f0 = m.fit("M0t", cap)
        out["reml_m0"] = f0
        out["LR_raw"] = 2 * (fr["loglik"] - f0["loglik"])
    return out, m


def summarize_reps(reps, truth, cap, neff):
    S = {}
    for est in ("acf", "reml"):
        if est not in reps[0]:
            continue
        g = lambda k: [r_[est].get(k) for r_ in reps]
        S[est] = {"A": summarize(g("A"), truth["A"], lo_bound=1e-4),
                  "tau": summarize(g("tau"), truth["tau"], lo_bound=1.01, hi_bound=0.98 * cap),
                  "S_loc": summarize(g("S_loc"), s_loc(truth["A"]) if truth["A"] > 0 else 0.0),
                  "q": summarize(g("q"), s_loc(truth["A"]) ** 2 * truth["tau"] / P if truth["tau"] else 0.0),
                  "th1": summarize(g("th1"), truth["th1"]),
                  "W_opt_persistent": summarize(g("W_opt_persistent"), derived(truth, neff)["W_opt_persistent"] if truth["A"] > 0 else None),
                  "IR_meta_pp_persistent": summarize(g("IR_meta_pp_persistent"), derived(truth, neff)["IR_meta_pp_persistent"] if truth["A"] > 0 else 0.0),
                  "IR_meta_pp_with_lag1": summarize(g("IR_meta_pp_with_lag1"), derived(truth, neff)["IR_meta_pp_with_lag1"])}
    if "bands" in reps[0]:
        S["bands"] = {k: summarize([r_["bands"][k] for r_ in reps]) for k in reps[0]["bands"]}
    return S


def part_boot(dsets, B=200):
    for ds in dsets:
        X = load_panel(ds)
        est = read_out().get("B_estimate", {}).get(ds)
        res = {}
        for era in ERAS:
            t0 = time.time()
            rng = np.random.default_rng(91_000 + 7 * list(ERAS).index(era) + (0 if ds == "osap_m" else 1000))
            pr, C, neff, cap = era_setup(X, era)
            fr = est[era]["REML_M1t"]
            truth = {"A": fr["A"], "tau": fr["tau"], "th1": fr["th1"]}
            Lr = chol_toeplitz(acf_vec(pr["T"], truth["A"], truth["tau"], truth["th1"]), pr["T"])
            Lc = sqrt_psd(C)
            reps = []
            for ib in range(B):
                out, _ = one_replicate(Lr, Lc, pr, cap, neff, rng, (truth["A"], math.log(truth["tau"]), truth["th1"]))
                reps.append(out)
            S = summarize_reps(reps, truth, cap, neff)
            # true band sums under the model (white-noise-bias-corrected expectation -> compare with sampling mean)
            acf0 = ACFLS(pr["Zf"], pr["spans"], pr["T"])
            e_true = acf0.expected(truth["A"], truth["tau"], truth["th1"]) - acf0.white_bias()
            S["bands_truth_expected"] = {"sum_rho_1": float(e_true[0]), "sum_rho_2_12": float(e_true[1:12].sum()),
                                         "sum_rho_13_60": float(e_true[12:60].sum())}
            res[era] = {"truth_REML_M1t": truth, "tau_cap": cap, "N_eff": neff, "B": B, "summary": S,
                        "tau_acf_reps": [r_["acf"]["tau"] for r_ in reps], "tau_reml_reps": [r_["reml"]["tau"] for r_ in reps],
                        "S_acf_reps": [r_["acf"]["S_loc"] for r_ in reps], "S_reml_reps": [r_["reml"]["S_loc"] for r_ in reps]}
            sa, sr = S["acf"]["tau"], S["reml"]["tau"]
            log(f"boot {ds} {era}: truth tau={truth['tau']:.2f} S={s_loc(truth['A']):.2f} | ACF tau med={sa['median']:.2f} "
                f"[{sa['p2.5']:.2f},{sa['p97.5']:.2f}] atcap={sa['frac_at_upper_bound']:.2f} at1={sa['frac_at_lower_bound']:.2f} | "
                f"REML tau med={sr['median']:.2f} [{sr['p2.5']:.2f},{sr['p97.5']:.2f}] | S ACF med={S['acf']['S_loc']['median']:.2f} "
                f"[{S['acf']['S_loc']['p2.5']:.2f},{S['acf']['S_loc']['p97.5']:.2f}] ({time.time() - t0:.0f}s)")
            update_out(["C_boot", ds, era], res[era])


def part_null(dsets, B=150):
    for ds in dsets:
        X = load_panel(ds)
        est = read_out().get("B_estimate", {}).get(ds)
        for era in ERAS:
            t0 = time.time()
            rng = np.random.default_rng(55_000 + 11 * list(ERAS).index(era) + (0 if ds == "osap_m" else 1000))
            pr, C, neff, cap = era_setup(X, era)
            f0 = est[era]["REML_M0t_lag1_only"]
            obs = est[era]
            truth = {"A": 0.0, "tau": 1.0, "th1": f0["th1"]}
            Lr = chol_toeplitz(acf_vec(pr["T"], 0.0, 1.0, f0["th1"]), pr["T"])
            Lc = sqrt_psd(C)
            reps = []
            for ib in range(B):
                out, _ = one_replicate(Lr, Lc, pr, cap, neff, rng, (0.01, math.log(6.0), f0["th1"]), do_m0=True)
                reps.append(out)
            S_obs_acf = obs["acf_estimator_reimplemented"]["S_loc"]
            S_obs_reml = obs["REML_M1t"]["S_loc"]
            LR_obs = obs["LR_persistent_vs_lag1_only"]["raw"]
            b212_obs = obs["band_sums_bias_corrected"]["sum_rho_2_12"]
            res = {"null": "A = 0 (lag-1 term only, REML M0t fit), separable cross-correlation, real spans", "B": B,
                   "th1_null": f0["th1"],
                   "p_S_loc_acf>=obs": float(np.mean([r_["acf"]["S_loc"] >= S_obs_acf for r_ in reps])),
                   "p_S_loc_reml>=obs": float(np.mean([r_["reml"]["S_loc"] >= S_obs_reml for r_ in reps])),
                   "p_LR>=obs": float(np.mean([r_["LR_raw"] >= LR_obs for r_ in reps])),
                   "p_sum_rho_2_12>=obs": float(np.mean([r_["bands"]["sum_rho_2_12"] >= b212_obs for r_ in reps])),
                   "obs": {"S_loc_acf": S_obs_acf, "S_loc_reml": S_obs_reml, "LR_raw": LR_obs, "sum_rho_2_12": b212_obs},
                   "null_dist": {"S_loc_acf": summarize([r_["acf"]["S_loc"] for r_ in reps]),
                                 "S_loc_reml": summarize([r_["reml"]["S_loc"] for r_ in reps]),
                                 "tau_acf": summarize([r_["acf"]["tau"] for r_ in reps], lo_bound=1.01, hi_bound=0.98 * cap),
                                 "LR_raw": summarize([r_["LR_raw"] for r_ in reps]),
                                 "sum_rho_2_12": summarize([r_["bands"]["sum_rho_2_12"] for r_ in reps]),
                                 "W_opt_persistent_acf": summarize([r_["acf"]["W_opt_persistent"] for r_ in reps]),
                                 "IR_meta_pp_persistent_acf": summarize([r_["acf"]["IR_meta_pp_persistent"] for r_ in reps])},
                   "frac_null_reps_with_S_loc_acf>=0.4": float(np.mean([r_["acf"]["S_loc"] >= 0.4 for r_ in reps]))}
            log(f"null {ds} {era}: p(S_acf>=obs {S_obs_acf:.2f})={res['p_S_loc_acf>=obs']:.3f} p(S_reml>=obs)={res['p_S_loc_reml>=obs']:.3f} "
                f"p(LR>=obs {LR_obs:.1f})={res['p_LR>=obs']:.3f} p(sum2-12>=obs {b212_obs:.3f})={res['p_sum_rho_2_12>=obs']:.3f} "
                f"null S_acf med={res['null_dist']['S_loc_acf']['median']:.2f} ({time.time() - t0:.0f}s)")
            update_out(["C_null_A0", ds, era], res)


def part_common(dsets, B=100):
    for ds in dsets:
        t0 = time.time()
        X = load_panel(ds)
        est = read_out().get("B_estimate", {}).get(ds)
        setups = {era: era_setup(X, era) for era in ERAS}
        eras = list(ERAS)
        cap_c = min(s[3] for s in setups.values())
        models = {era: REML(setups[era][0]["Zs"]) for era in eras}

        def fit_joint(mods, start):
            def nll(p):
                tau = math.exp(p[0])
                return sum(m_.nll((p[1 + 2 * e], 0.0, p[2 + 2 * e]), "M1t", tau_fixed=tau) for e, m_ in enumerate(mods))
            bnds = [(0.0, math.log(cap_c))] + [(0.0, 0.9), (-0.45, 0.45)] * len(mods)
            best = None
            for st in start:
                st = [min(max(s, lo + 1e-7), hi - 1e-7) for s, (lo, hi) in zip(st, bnds)]
                r = optimize.minimize(nll, st, method="L-BFGS-B", bounds=bnds)
                if best is None or r.fun < best.fun:
                    best = r
            return best

        free = {era: est[era]["REML_M1t"] for era in eras}
        ll_free = sum(free[e]["loglik"] for e in eras)
        starts = []
        for t_ in (np.exp(np.mean([math.log(free[e]["tau"]) for e in eras])), 6.0, 15.0):
            st = [math.log(t_)]
            for e in eras:
                st += [free[e]["A"], free[e]["th1"]]
            starts.append(st)
        jb = fit_joint([models[e] for e in eras], starts)
        tau0 = math.exp(jb.x[0])
        null_par = {e: {"A": jb.x[1 + 2 * i], "tau": tau0, "th1": jb.x[2 + 2 * i]} for i, e in enumerate(eras)}
        LR_obs_raw = 2 * (ll_free - (-jb.fun))
        tau_obs_acf = {e: est[e]["acf_estimator_reimplemented"]["tau"] for e in eras}
        tau_obs_reml = {e: free[e]["tau"] for e in eras}
        ratio_obs_acf = tau_obs_acf[eras[0]] / tau_obs_acf[eras[2]]
        ratio_obs_reml = tau_obs_reml[eras[0]] / tau_obs_reml[eras[2]]
        log(f"common {ds}: joint tau0={tau0:.2f} LRraw={LR_obs_raw:.2f} obs ratio acf={ratio_obs_acf:.2f} reml={ratio_obs_reml:.2f}")
        rng = np.random.default_rng(33_000 + (0 if ds == "osap_m" else 1000))
        Lrs = {e: chol_toeplitz(acf_vec(setups[e][0]["T"], null_par[e]["A"], tau0, null_par[e]["th1"]), setups[e][0]["T"]) for e in eras}
        Lcs = {e: sqrt_psd(setups[e][1]) for e in eras}
        reps = []
        for ib in range(B):
            mods, fr, fa = [], {}, {}
            for e in eras:
                pr, C, neff, cap = setups[e]
                Zs, Zf = simulate_panel(Lrs[e], Lcs[e], pr["spans"], pr["T"], rng)
                acf = ACFLS(Zf, pr["spans"], pr["T"])
                fa[e] = acf.fit(cap)["tau"]
                m_ = REML(Zs)
                fr[e] = m_.fit("M1t", cap, starts=[(null_par[e]["A"], math.log(tau0), null_par[e]["th1"]),
                                                   (0.02, math.log(3.0), 0.05), (0.01, math.log(40.0), 0.05)])
                mods.append(m_)
            llf = sum(fr[e]["loglik"] for e in eras)
            st = [[math.log(tau0)] + sum([[null_par[e]["A"], null_par[e]["th1"]] for e in eras], [])]
            st.append([float(np.mean([math.log(fr[e]["tau"]) for e in eras]))] + sum([[fr[e]["A"], fr[e]["th1"]] for e in eras], []))
            jbr = fit_joint(mods, st)
            reps.append({"LR_raw": 2 * (llf - (-jbr.fun)), "tau_acf": [fa[e] for e in eras], "tau_reml": [fr[e]["tau"] for e in eras]})
            if ib % 20 == 19:
                log(f"  common {ds}: {ib + 1}/{B} reps ({time.time() - t0:.0f}s)")
        LR = np.array([r_["LR_raw"] for r_ in reps])
        ta = np.array([r_["tau_acf"] for r_ in reps])
        tr_ = np.array([r_["tau_reml"] for r_ in reps])
        res = {"null": f"common tau = {tau0:.2f} months in all three eras (era-specific A and lag-1 term, joint REML on real data)",
               "B": B, "tau0": tau0, "null_params": null_par, "tau_cap_common": cap_c,
               "LR_obs_raw": LR_obs_raw, "p_LR": float(np.mean(LR >= LR_obs_raw)),
               "LR_null_dist": summarize(LR),
               "obs_tau_acf": tau_obs_acf, "obs_tau_reml": tau_obs_reml,
               "ratio_first_over_last_obs": {"acf": ratio_obs_acf, "reml": ratio_obs_reml},
               "p_ratio_acf>=obs": float(np.mean(ta[:, 0] / ta[:, 2] >= ratio_obs_acf)),
               "p_ratio_reml>=obs": float(np.mean(tr_[:, 0] / tr_[:, 2] >= ratio_obs_reml)),
               "p_monotone_decline_acf": float(np.mean((ta[:, 0] > ta[:, 1]) & (ta[:, 1] > ta[:, 2]))),
               "p_monotone_decline_reml": float(np.mean((tr_[:, 0] > tr_[:, 1]) & (tr_[:, 1] > tr_[:, 2]))),
               "p_monotone_decline_and_ratio_acf": float(np.mean((ta[:, 0] > ta[:, 1]) & (ta[:, 1] > ta[:, 2]) & (ta[:, 0] / ta[:, 2] >= ratio_obs_acf))),
               "null_tau_acf_by_era": {e: summarize(ta[:, i], tau0, lo_bound=1.01, hi_bound=0.98 * setups[e][3]) for i, e in enumerate(eras)},
               "null_tau_reml_by_era": {e: summarize(tr_[:, i], tau0, lo_bound=1.01, hi_bound=0.98 * setups[e][3]) for i, e in enumerate(eras)}}
        log(f"common {ds}: p_LR={res['p_LR']:.3f} p_ratio acf={res['p_ratio_acf>=obs']:.3f} reml={res['p_ratio_reml>=obs']:.3f} "
            f"p_monotone acf={res['p_monotone_decline_acf']:.3f} ({time.time() - t0:.0f}s)")
        update_out(["C_common_tau", ds], res)


# ===================================================================================================== PART D: realized
IDX = ["SPY", "QQQ", "IWM", "DIA"]
SPDR = ["XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU", "XLRE", "XLC"]
MEGA = ["TSLA", "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "AVGO", "AMD", "NFLX"]


def table_cost(t: str) -> tuple[float, float]:
    """One-way cost (low, high) bp from the SHARED table, read literally (copied from experiments/N2V_verify.py)."""
    if t in IDX:
        return 0.5, 1.0
    if t in SPDR or t in ("TLT", "GLD", "IBIT"):
        return 1.0, 2.0
    if t in ("TQQQ", "SQQQ", "UPRO", "SOXL", "TNA"):
        return 1.0, 3.0
    if t in ("SMH", "SOXX", "KRE", "XBI", "GDX", "XOP", "USO", "HYG"):
        return 3.0, 5.0
    if t in MEGA:
        return 1.0, 2.0
    if t in ("COIN", "MSTR", "PLTR", "HOOD"):
        return 2.0, 5.0
    if t in ("TSLL", "TSLQ", "NVDL", "MSTU", "CONL", "AAPU"):
        return 2.0, 5.0
    return 3.0, 10.0


def load_monthly(name):
    """Monthly candidate panels as defined by P3 (decimal returns) + per-candidate one-way cost and borrow (per year)."""
    if name == "osap_m":
        X = pd.read_parquet(CLEAN / "osap_ls_m.parquet").astype("float64")
        return X, pd.Series(0.004, X.columns), pd.Series(0.0, X.columns)
    if name == "jkp_m":
        X = pd.read_parquet(CLEAN / "jkp_m.parquet").astype("float64")
        return X, pd.Series(0.004, X.columns), pd.Series(0.0, X.columns)
    if name == "ff_m":
        F = pd.read_parquet(CLEAN / "factors_m.parquet")
        X = F[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]].astype("float64")
        return X, pd.Series(0.004, X.columns), pd.Series(0.0, X.columns)
    if name == "ind49_m":
        R = pd.read_parquet(CLEAN / "ind49_vw_m.parquet")
        F = pd.read_parquet(CLEAN / "factors_m.parquet")
        R = R.loc[R.index.isin(F.index)]
        X = R.sub(F.reindex(R.index)["MKT"] + F.reindex(R.index)["RF"], axis=0).astype("float64")
        return X, pd.Series(0.0006, X.columns), pd.Series(0.0, X.columns)
    if name == "etf_m":
        r = pd.read_parquet(CLEAN / "y3_daily_ret.parquet")
        meta = pd.read_csv(CLEAN / "y3_meta.csv")
        etf = meta.loc[meta["category"] == "etf", "ticker"].tolist()
        E = r[etf]
        E = E.loc[E["SPY"].notna()]
        rf = pd.read_parquet(CLEAN / "factors_d.parquet")["RF"].reindex(E.index).fillna(0.0)
        Xd = E.sub(rf, axis=0)
        g = (1 + Xd).resample("ME")
        out = g.prod(min_count=1) - 1
        cnt = Xd.notna().resample("ME").sum()
        full = Xd.notna().groupby(Xd.index.to_period("M")).size().values
        out = out.where(cnt.values >= 0.8 * full[:, None])
        costs = pd.Series([table_cost(t)[1] / 1e4 for t in out.columns], out.columns)
        return out.astype("float64"), costs, pd.Series(0.01, out.columns)
    raise ValueError(name)


def perf_m(x, rng, B=500, block=6):
    x = pd.Series(x).dropna()
    if len(x) < 24 or x.std() == 0:
        return None
    v = x.values
    n = len(v)
    sr = v.mean() / v.std(ddof=1) * math.sqrt(P)
    lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    e = v - v.mean()
    s = e @ e / n
    for Lg in range(1, lags + 1):
        s += 2 * (1 - Lg / (lags + 1)) * (e[Lg:] @ e[:-Lg]) / n
    t = v.mean() / math.sqrt(s / n)
    bs = []
    nb = int(math.ceil(n / block))
    for _ in range(B):
        st = rng.integers(0, n - block + 1, nb)
        y = v[(st[:, None] + np.arange(block)[None, :]).ravel()[:n]]
        if y.std() > 0:
            bs.append(y.mean() / y.std(ddof=1) * math.sqrt(P))
    return {"n": n, "sharpe": float(sr), "t_nw": float(t), "CI95_block6": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "mean_ann": float(v.mean() * P), "vol_ann": float(v.std(ddof=1) * math.sqrt(P))}


def realized_linear(R, cost, borrow, W, a, b, mode="local"):
    """P3's linear local-alpha strategy, re-implemented with numpy: d_it = (trailing-W mean - expanding mean)/sigma^2
    (sigma: 60-month rolling sd, >= 24 obs; expanding mean >= 24 obs), all known at t; earns r_{t+1}; equal weight across
    valid candidates; cost |dd| x one-way cost; borrow on shorts; returns labelled by realisation month."""
    Rv = R.values
    Tn, N = Rv.shape
    sig = R.rolling(60, min_periods=24).std().values
    mexp = R.expanding(min_periods=24).mean().values
    tm = R.rolling(W, min_periods=W).mean().values
    f = tm - mexp if mode == "local" else tm
    d = f / sig ** 2
    Rf = np.vstack([Rv[1:], np.full((1, N), np.nan)])
    idx = R.index
    form = (idx >= pd.Timestamp(a) - pd.offsets.MonthEnd(1)) & (idx < pd.Timestamp(b))
    ii = np.where(form)[0]
    dd = d[ii]
    rf = Rf[ii]
    ok = np.isfinite(dd) & np.isfinite(rf)
    dd = np.where(ok, dd, np.nan)
    n_t = ok.sum(1).astype(float)
    n_t[n_t == 0] = np.nan
    gross = np.nansum(dd * rf, axis=1) / n_t
    d0 = np.nan_to_num(dd)
    turn = np.abs(np.diff(np.vstack([np.zeros((1, N)), d0]), axis=0))
    c = (turn * cost.values[None, :]).sum(1) / n_t
    br = (np.clip(-d0, 0, None) * borrow.values[None, :] / 12).sum(1) / n_t
    lab = idx[ii] + pd.offsets.MonthEnd(1)
    return (pd.Series(gross, lab), pd.Series(gross - c - br, lab), pd.Series(gross - 2 * c - 2 * br, lab))


def realized_rule(R, cost, W, z_out, a, b):
    """Discover-then-use: on when trailing-W t = mean/(sd_{max(W,24)}/sqrt(W)) > 2, off when t < z_out; position 1/sigma_60.
    Always-on benchmark: 1/sigma_60 in every candidate with a valid sigma."""
    Rv = R.values
    Tn, N = Rv.shape
    tm = R.rolling(W, min_periods=W).mean().values
    sdw = R.rolling(max(W, 24), min_periods=max(W, 24)).std().values
    ts = tm / (sdw / math.sqrt(W))
    pos = np.zeros((Tn, N))
    on = np.zeros(N, bool)
    for i in range(Tn):
        x = ts[i]
        fin = np.isfinite(x)
        on = np.where(~fin, False, np.where(~on & (x > 2.0), True, np.where(on & (x < z_out), False, on)))
        pos[i] = on
    sig = R.rolling(60, min_periods=24).std().values
    Rf = np.vstack([Rv[1:], np.full((1, N), np.nan)])
    idx = R.index
    ii = np.where((idx >= pd.Timestamp(a) - pd.offsets.MonthEnd(1)) & (idx < pd.Timestamp(b)))[0]
    dp = pos[ii] / sig[ii]
    ok = np.isfinite(dp) & np.isfinite(Rf[ii])
    dp = np.where(ok, dp, 0.0)
    n_all = ok.sum(1).astype(float)
    n_all[n_all == 0] = np.nan
    rr = np.where(ok, Rf[ii], 0.0)
    gross = (dp * rr).sum(1) / n_all
    turn = np.abs(np.diff(np.vstack([np.zeros((1, N)), dp]), axis=0))
    net = gross - (turn * cost.values[None, :]).sum(1) / n_all
    dall = np.where(ok, 1.0 / sig[ii], 0.0)
    gall = (dall * rr).sum(1) / n_all
    lab = idx[ii] + pd.offsets.MonthEnd(1)
    return pd.Series(gross, lab), pd.Series(net, lab), pd.Series(gall, lab), float(np.where(ok, pos[ii], np.nan)[ok].mean())


def discovery_rel(R, W, a, b, rng, H=36, B=300):
    """Event study: first month with trailing-W t > 2; standardised excess return (r_{t+h} - expanding mean_t)/sigma_t
    minus the same quantity averaged over all candidates at t; average over h = 1..12 and 13..36 (annualised)."""
    tm = R.rolling(W, min_periods=W).mean()
    sdw = R.rolling(max(W, 24), min_periods=max(W, 24)).std()
    ev = (tm / (sdw / math.sqrt(W))) > 2.0
    first = ev & ~ev.shift(1, fill_value=False)
    sig = R.rolling(60, min_periods=24).std()
    mexp = R.expanding(min_periods=24).mean()
    m = first.loc[a:b].values
    dates = first.loc[a:b].index
    sums = np.zeros((len(dates), H))
    cnts = np.zeros((len(dates), H))
    for h in range(1, H + 1):
        Fh = ((R.shift(-h) - mexp) / sig).loc[a:b].values
        base = np.nanmean(Fh, axis=1)
        Fv = np.where(m & np.isfinite(Fh), Fh, np.nan)
        cnts[:, h - 1] = np.isfinite(Fv).sum(1)
        sums[:, h - 1] = np.nansum(Fv, 1) - cnts[:, h - 1] * np.nan_to_num(base)
    def agg(ix):
        c = cnts[ix].sum(0)
        return np.where(c > 0, sums[ix].sum(0) / np.maximum(c, 1), np.nan)
    rel = agg(np.arange(len(dates)))
    bs = []
    nb = int(math.ceil(len(dates) / 12))
    for _ in range(B):
        st = rng.integers(0, len(dates) - 12 + 1, nb)
        ix = (st[:, None] + np.arange(12)[None, :]).ravel()[:len(dates)]
        v = agg(ix)
        bs.append([np.nanmean(v[:12]), np.nanmean(v[12:36])])
    bs = np.array(bs) * math.sqrt(12)
    return {"rel_avg_1_12": float(np.nanmean(rel[:12]) * math.sqrt(12)), "rel_avg_1_12_CI95": [float(np.percentile(bs[:, 0], 2.5)), float(np.percentile(bs[:, 0], 97.5))],
            "rel_avg_13_36": float(np.nanmean(rel[12:36]) * math.sqrt(12)), "rel_avg_13_36_CI95": [float(np.percentile(bs[:, 1], 2.5)), float(np.percentile(bs[:, 1], 97.5))],
            "n_events": float(cnts[:, 0].sum())}


def daily_lag1():
    """Pooled lag-1 autocorrelation of standardised daily series by era (own computation), minus the white-noise bias."""
    out = {}
    F = pd.read_parquet(CLEAN / "factors_d.parquet")
    sets = {"jkp_d": pd.read_parquet(CLEAN / "jkp_d.parquet").astype("float64"),
            "ff_d": F[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR", "LTR"]].astype("float64")}
    R = pd.read_parquet(CLEAN / "ind49_vw_d.parquet")
    sets["ind49_d"] = R.sub(F.reindex(R.index)["MKT"] + F.reindex(R.index)["RF"], axis=0).astype("float64")
    for nm, Xd in sets.items():
        out[nm] = {}
        for era, (a, b) in ERAS.items():
            pr = prep(Xd, a, b)
            Zf = pr["Zf"]
            T = pr["T"]
            num = [np.einsum("ij,ij->", Zf[:T - k], Zf[k:]) for k in range(0, 6)]
            medT = np.median([len(z) for z in pr["Zs"]])
            out[nm][era] = {"rho1": float(num[1] / num[0] + 1.0 / medT), "rho2_5_sum": float(sum(num[2:6]) / num[0] + 4.0 / medT),
                            "N": len(pr["Zs"])}
    return out


def mc_predicted_ir(A, tau, th1, W, kappa, n_eff, rng, n=4000, years=100):
    """Monte Carlo of the single-candidate annual-horizon IR of position = trailing-W mean of the standardised series
    (Var = 1: mu AR(1) with var A, noise var 1 - A with lag-1 autocorrelation th1 via MA(1)), gross and net of a cost of
    kappa*sqrt(12) per unit |dw| (kappa = one-way cost / annual vol); meta = x sqrt(N_eff)."""
    phi = math.exp(-1 / tau)
    c = th1 / (1 - A) if A < 1 else 0.0
    theta = 0.0 if abs(c) < 1e-12 else (1 - math.sqrt(1 - 4 * c * c)) / (2 * c)
    s2e = (1 - A) / (1 + theta ** 2)
    T = years * 12 + W + 1
    res_g, res_n, pnl_pp = [], [], []
    for ch in range(4):
        m = n // 4
        mu = np.empty((m, T))
        x = rng.standard_normal(m) * math.sqrt(A)
        s = math.sqrt(A * (1 - phi * phi))
        for t in range(T):
            x = phi * x + s * rng.standard_normal(m)
            mu[:, t] = x
        e = rng.standard_normal((m, T + 1)) * math.sqrt(s2e)
        z = mu + e[:, 1:] + theta * e[:, :-1]
        w = trail_mean(z, W)[:, W - 1:-1]
        y = z[:, W:]
        pnl = w * y
        dw = np.abs(np.diff(w, axis=1))
        net = pnl[:, 1:] - kappa * math.sqrt(P) * dw
        Y = (net.shape[1] // 12) * 12
        res_g.append(pnl[:, 1:Y + 1].reshape(m, -1, 12).sum(2).ravel())
        res_n.append(net[:, :Y].reshape(m, -1, 12).sum(2).ravel())
        pnl_pp.append(pnl.ravel())
    g = np.concatenate(res_g)
    nt = np.concatenate(res_n)
    pp = np.concatenate(pnl_pp)
    return {"IR_single_annual_gross": float(g.mean() / g.std()), "IR_single_annual_net": float(nt.mean() / g.std()),
            "IR_single_pp_gross": float(pp.mean() / pp.std() * math.sqrt(P)),
            "IR_meta_gross": float(g.mean() / g.std() * math.sqrt(n_eff)), "IR_meta_net": float(nt.mean() / g.std() * math.sqrt(n_eff))}


def mc_ewma_ir(A, tau, th1, memories, kappa, n_eff, rng, n=4000, years=100):
    """Monte Carlo (common random numbers across filters) of the annual-horizon single-candidate IR, gross and net, of an EWMA
    position w_t = (1-lam) sum_j lam^j z_{t-j}, lam = exp(-1/memory), on the standardised model series (A, tau, th1);
    net of kappa*sqrt(12)*|dw|; meta = max(net, 0) x sqrt(N_eff) as in P3."""
    phi = math.exp(-1 / tau)
    c = th1 / (1 - A) if A < 1 else 0.0
    theta = 0.0 if abs(c) < 1e-12 else (1 - math.sqrt(1 - 4 * c * c)) / (2 * c)
    s2e = (1 - A) / (1 + theta ** 2)
    burn = int(min(1200, 10 * max(memories) + 24))
    T = burn + years * 12 + 1
    acc = {m: ([], []) for m in memories}
    for ch in range(4):
        m_ = n // 4
        mu = np.empty((m_, T))
        x = rng.standard_normal(m_) * math.sqrt(A)
        sd = math.sqrt(A * (1 - phi * phi))
        for t in range(T):
            x = phi * x + sd * rng.standard_normal(m_)
            mu[:, t] = x
        e = rng.standard_normal((m_, T + 1)) * math.sqrt(s2e)
        z = mu + e[:, 1:] + theta * e[:, :-1]
        for mem in memories:
            lam = math.exp(-1.0 / mem)
            w = signal.lfilter([1 - lam], [1.0, -lam], z, axis=1)[:, burn:-1]
            y = z[:, burn + 1:]
            pnl = w * y
            dw = np.abs(np.diff(w, axis=1))
            net = pnl[:, 1:] - kappa * math.sqrt(P) * dw
            Y = (net.shape[1] // 12) * 12
            acc[mem][0].append(pnl[:, 1:Y + 1].reshape(m_, -1, 12).sum(2).ravel())
            acc[mem][1].append(net[:, :Y].reshape(m_, -1, 12).sum(2).ravel())
    out = {}
    for mem in memories:
        g = np.concatenate(acc[mem][0])
        nt = np.concatenate(acc[mem][1])
        ir_g, ir_n = float(g.mean() / g.std()), float(nt.mean() / g.std())
        out[f"{mem:.2f}"] = {"IR_single_annual_gross": ir_g, "IR_single_annual_net": ir_n,
                             "IR_meta_gross": ir_g * math.sqrt(n_eff), "IR_meta_net_P3_convention": max(ir_n, 0.0) * math.sqrt(n_eff),
                             "se_IR_single_approx": float(1.0 / math.sqrt(g.size))}
    return out


def part_netopt():
    """Check of P3's net-optimal EWMA filters (answer.net_optimal_window_months) for OSAP/JKP with P3's own parameters, kappa and
    N_eff, by simulation (P3 used the exact Isserlis P&L moments)."""
    rng = np.random.default_rng(99_2027)
    out = read_out()
    preds = out["D_realized"]["predictions"]
    p3 = json.loads((ROOT / "results" / "P3_local_alpha.json").read_text())["answer"]["net_optimal_window_months"]
    res, nv = {}, 0
    for ds in ("osap_m", "jkp_m"):
        res[ds] = {}
        for era in ("1990-2007", "2008-2025"):
            pr = preds[ds][era]
            par = pr["params_P3"]
            memP3 = p3[ds][era]["W"]
            mems = sorted(set([3.0, 6.0, 9.0, 14.05, 20.0, 28.72, 40.0] + ([round(memP3, 2)] if memP3 else [])))
            t0 = time.time()
            r = mc_ewma_ir(par["A"], par["tau"], par["th1"], mems, pr["kappa"], pr["N_eff"], rng)
            nv += len(mems)
            best = max(r.items(), key=lambda kv: kv[1]["IR_single_annual_net"])
            res[ds][era] = {"P3_net_opt": p3[ds][era], "mc_by_memory_months": r,
                            "mc_best_memory": float(best[0]), "mc_best_IR_meta_net": best[1]["IR_meta_net_P3_convention"],
                            "mc_at_P3_memory": r.get(f"{round(memP3, 2):.2f}") if memP3 else None}
            log(f"netopt {ds} {era}: P3 mem {memP3} IRnet_meta {p3[ds][era]['IR_net_meta']} | MC at P3 mem "
                f"{res[ds][era]['mc_at_P3_memory']['IR_meta_net_P3_convention'] if memP3 else None} | MC best mem {best[0]} "
                f"-> {best[1]['IR_meta_net_P3_convention']:.3f} ({time.time() - t0:.0f}s)")
    res["n_variants"] = nv
    update_out(["D_netopt_check"], res)


def part_realized():
    rng = np.random.default_rng(4242)
    res = {"linear_local": {}, "rule": {}, "discovery": {}, "daily_lag1": {}, "predictions": {}}
    nv = 0
    eras2 = {"1990-2007": ("1990-01-01", "2007-12-31"), "2008-2025": ("2008-01-01", "2025-12-31")}
    for name in ("osap_m", "jkp_m", "ff_m", "ind49_m", "etf_m"):
        R, cost, borrow = load_monthly(name)
        res["linear_local"][name] = {}
        for era, (a, b) in eras2.items():
            Ws = [1, 6, 12] + ([14] if name == "osap_m" and era == "1990-2007" else []) + ([8] if name == "ind49_m" and era == "2008-2025" else [])
            res["linear_local"][name][era] = {}
            for W in Ws:
                g, nt, n2 = realized_linear(R, cost, borrow, W, a, b)
                res["linear_local"][name][era][f"W{W}"] = {"gross": perf_m(g, rng), "net": perf_m(nt, rng), "net_stress2x": perf_m(n2, rng)}
                nv += 1
            log(f"realized {name} {era}: " + " | ".join(f"{k}: g {v['gross']['sharpe']:.3f} (t {v['gross']['t_nw']:.2f}) n {v['net']['sharpe']:.3f}"
                                                     for k, v in res["linear_local"][name][era].items() if v["gross"]))
        if name in ("osap_m", "jkp_m", "ff_m"):
            res["rule"][name] = {}
            for era, (a, b) in eras2.items():
                g, nt, gall, fon = realized_rule(R, cost, 12, 0.0, a, b)
                res["rule"][name][era] = {"W12_zout0": {"gross": perf_m(g, rng), "net": perf_m(nt, rng), "frac_on": fon},
                                          "always_on_gross": perf_m(gall, rng)}
                nv += 2
            log(f"rule {name} 2008-2025: gross {res['rule'][name]['2008-2025']['W12_zout0']['gross']['sharpe']:.3f} always-on "
                f"{res['rule'][name]['2008-2025']['always_on_gross']['sharpe']:.3f}")
    R, _, _ = load_monthly("osap_m")
    res["discovery"]["osap_m|W12|1963-2025"] = discovery_rel(R, 12, "1963-07-01", "2025-12-31", rng)
    res["discovery"]["osap_m|W12|2008-2025"] = discovery_rel(R, 12, "2008-01-01", "2025-12-31", rng)
    Rj, _, _ = load_monthly("jkp_m")
    res["discovery"]["jkp_m|W12|2008-2025"] = discovery_rel(Rj, 12, "2008-01-01", "2025-12-31", rng)
    nv += 3
    log(f"discovery osap W12 1963-2025: {res['discovery']['osap_m|W12|1963-2025']}")
    res["daily_lag1"] = daily_lag1()
    nv += 9
    log(f"daily lag1: {json.dumps(res['daily_lag1'])[:400]}")
    # predictions from fitted parameters: P3's acf_M1t and our REML, OSAP and JKP 2008-2025
    est = read_out().get("B_estimate", {})
    PR = json.loads((RESULTS / "P3_predict.json").read_text(encoding="utf-8"))["predictions"]
    for ds in ("osap_m", "jkp_m"):
        p3m = json.loads((RESULTS / f"P3_measure_{ds}.json").read_text(encoding="utf-8"))
        res["predictions"][ds] = {}
        for era in ("1990-2007", "2008-2025"):
            f = p3m["eras"][era]["fits"]["acf_M1t"]
            par = {"A": f["components"][0]["A"], "tau": f["components"][0]["tau_months"], "th1": f["theta1_lag1"]}
            neff = p3m["eras"][era]["N_eff_returns_PR"]
            sd_ann = np.array([c["sd_ann"] for c in p3m["eras"][era]["candidates"]])
            kappa = float(np.median(0.004 / sd_ann))
            dP3 = derived(par, neff)
            p3p = PR[ds][era]
            row = {"params_P3": par, "N_eff": neff, "kappa": kappa,
                   "closed_form_pp": dP3,
                   "P3_reported": {"IR_meta_gross_pp": p3p["acf_M1t"]["IR_meta_gross_pp"], "IR_meta_gross": p3p["acf_M1t"]["IR_meta_gross"],
                                   "W_opt": p3p["acf_M1t"]["W_opt_months"],
                                   "persistent_W_opt": p3p["acf_M1t_persistent_only"]["W_opt_months"],
                                   "persistent_IR_meta_gross": p3p["acf_M1t_persistent_only"]["IR_meta_gross"],
                                   "persistent_IR_meta_net_at_Wopt": p3p["acf_M1t_persistent_only"]["IR_meta_net"],
                                   "persistent_IR_meta_net_best": p3p["acf_M1t_persistent_only"]["IR_meta_net_best"]}}
            Wp = dP3["W_opt_persistent"]
            row["mc_persistent_only_Wopt"] = mc_predicted_ir(par["A"], par["tau"], 0.0, Wp, kappa, neff, rng)
            row["mc_with_lag1_W1"] = mc_predicted_ir(par["A"], par["tau"], par["th1"], 1, kappa, neff, rng)
            if ds in est and era in est[ds]:
                fr = est[ds][era]["REML_M1t"]
                row["params_REML"] = {"A": fr["A"], "tau": fr["tau"], "th1": fr["th1"]}
                row["closed_form_pp_REML"] = derived(fr, neff)
            res["predictions"][ds][era] = row
            nv += 3
            log(f"pred {ds} {era}: closed pp with lag1 {dP3['IR_meta_pp_with_lag1']:.3f} (P3 {row['P3_reported']['IR_meta_gross_pp']:.3f}); "
                f"persistent W={Wp} pp {dP3['IR_meta_pp_persistent']:.3f}; MC annual gross {row['mc_persistent_only_Wopt']['IR_meta_gross']:.3f} "
                f"net {row['mc_persistent_only_Wopt']['IR_meta_net']:.3f} (P3 {row['P3_reported']['persistent_IR_meta_gross']:.3f} / "
                f"{row['P3_reported']['persistent_IR_meta_net_at_Wopt']:.3f})")
    res["n_variants"] = nv
    update_out(["D_realized"], res)


# ===================================================================================================== PART E: assemble
def fmt_ci(v, n=2):
    return "[" + ", ".join("null" if x is None else f"{x:.{n}f}" for x in v) + "]"


def part_assemble():
    out = read_out()
    A, B, D = out["A_theory"], out["B_estimate"], out["D_realized"]
    CB, CN, CC = out.get("C_boot", {}), out.get("C_null_A0", {}), out.get("C_common_tau", {})
    NO = out.get("D_netopt_check", {})
    eras = list(ERAS)
    V = []

    def add(id_, verdict, own, note):
        V.append({"id": id_, "verdict": verdict, "own_value": own, "note": note})

    # ------------------------------------------------------------------------------------------------ theory
    A1 = A["A1_closed_forms"]
    A2 = A["A2_mc_trailing_window_and_kalman"]
    add("W*/tau = 1.26 at low SNR (root of e^x = 1 + 2x); rho_max = 0.638 (s/sigma)^2 sqrt(tau)", "confirmed",
        f"x* = {A1['x_star_root_e^x=1+2x']:.5f}, coefficient {A1['rho_max_coef']:.5f}; exact discrete optimum (a = 1e-7, tau = 400) "
        f"W*/tau = {A1['discrete_check_a=1e-7_tau=400']['W_star_over_tau']:.4f}; MC W* vs analytic: "
        + ", ".join(f"{r_['W_star_mc_grid_argmax']}/{r_['W_star_analytic']}" for r_ in A2),
        "Derived independently (d/dx log[(1-e^-x)/sqrt(x)] = 0 gives e^x = 1 + 2x). The optimum is flat: >= 95% of the maximum correlation "
        "for W in about [0.65, 1.6] x W* (e.g. " + str(A2[4]["flat_optimum_W_range_95pct_of_max"]) + " months at S_loc 0.59, tau 5.4), and "
        "at the measured q = 0.1-0.6 W*/tau is 0.95-1.2 rather than 1.26.")
    add("Optimal causal predictor = steady-state Kalman (EWMA) filter: rho_K = 0.707 (s/sigma)^2 sqrt(tau) at low SNR, best rectangle "
        "= 90% of it, memory tau/sqrt(1+2q), efficiency e_K(q) = sqrt(1 - (sqrt(1+2q)-1)/q)", "confirmed",
        "Riccati iteration: rho/(a sqrt(tau)) = " + ", ".join(f"{A1[k]:.4f}" for k in A1 if k.startswith("kalman_low_snr_rho_over"))
        + f" at tau = 100/1000/10000 -> 1/sqrt(2) = 0.7071; rectangle/Kalman {A1['rect_over_kalman_low_snr']:.4f}; e_K and memory at tau 2000 "
        "match the closed forms to 3e-4 and 1e-7 (" + "; ".join(f"q {r_['q']}: {r_['e_K_discrete_tau2000']:.4f} vs {r_['e_K_closed']:.4f}" for r_ in A1["e_K_and_memory"][:4]) + ")",
        "Independent solver (my first version stopped the iteration too early at a = 1e-8; fixed: iteration on D = a - P with a relative "
        "stop, cross-checked with the quadratic fixed point; A2/A4 values unchanged to "
        f"{A.get('kalman_solver_fix_check', {}).get('max_abs_diff_of_stored_A2_A4_kalman_quantities_vs_fixed_solver', float('nan')):.0e}).")
    add("Monte Carlo reproduces the closed forms (trailing-window correlation, Kalman correlation, top-k beta)", "confirmed",
        "own MC Kalman rho vs analytic: " + ", ".join(f"{r_['kalman']['mc']:.4f}/{r_['kalman']['analytic_riccati']:.4f}" for r_ in A2)
        + f"; S 1 tau 24 W 16 precision check z = {A['A2b_precision_check_S1_tau24_W16']['rho']['z']:.2f} (30 groups)",
        "Independent simulator and seeds. The ~3 se excess both MCs showed at (S 1, tau 24) is noise: a 30-group re-run gives |z| < 1.5.")
    tab = A["A4_condition"]["continuum_table"]
    add("Detection/lifetime condition is not c = z^2 = 4 but the continuum c = q: IR 0.5 needs q 0.89 at S_loc 1 (tau >= 10.7 m) and 2.88 at "
        "S_loc 0.75 (61 m); IR 1 needs 2.88 at S_loc 1.5 (15 m) and 0.89 at S_loc 2 (2.7 m)", "confirmed",
        "; ".join(f"IR {r_['IR_target']}, S {r_['S_loc']}: q {r_['c=q']:.3f}, tau {r_['tau_months']:.1f} m, exact monthly Kalman IR_pp "
                  f"{r_['discrete_monthly_IR_pp_kalman']:.3f}" for r_ in tab if r_["c=q"] is not None and r_["S_loc"] in (1.0, 0.75, 1.5, 2.0)),
        "Reproduced as a continuum result (P3 labels it so); the c = 4 heuristic is indeed wrong. Caveat: with monthly rebalancing the "
        "short-tau entries overstate what can be captured: at S_loc 2, tau 2.7 m the exact discrete Kalman IR is 0.69 (not 1.0); at S_loc 1, "
        "tau 10.7 m it is 0.45 (not 0.5).")
    ann = {(r_["S_loc"], r_["tau_months"]): r_["IR_annual_mc"] for r_ in A["A4_condition"]["annual_horizon_mc"]}
    add("Annual horizon: one candidate needs S_loc >= 1.12 (tau >= 113 m) for IR 0.5 and never reaches IR 1 (max 0.85 at S_loc 4); "
        "long-run IR with perfect knowledge = S_loc/sqrt(1+2q)", "confirmed",
        f"own MC annual IR: S 1.12/tau 113: {ann[(1.1211, 112.68)]:.3f}; S 0.99/tau 240: {ann[(0.9871, 240.0)]:.3f}, 480: {ann[(0.9871, 480.0)]:.3f}, "
        f"1200: {ann[(0.9871, 1200.0)]:.3f}; S 0.77/tau 1200: {ann[(0.7654, 1200.0)]:.3f}; S 4/tau 2.75: {ann[(4.0, 2.746)]:.3f}; S 6/tau 2: "
        f"{ann[(6.0, 2.0)]:.3f}; S 8/tau 1.5: {ann[(8.0, 1.5)]:.3f}; S 0.6/tau 6: {ann[(0.6, 6.0)]:.3f}",
        "P3's grid values are reproduced (P3 says 'on the grid' for the cap). Both thresholds are grid-bounded (tau <= 240 m, S_loc <= 4): "
        "S_loc 0.99 reaches 0.52-0.53 at tau 480-1200 m (annual-horizon limit for tau >> 12 m is S/sqrt(1+2S^2) = 0.575; >= 0.5 for "
        "S >= 0.71) and S_loc 8 reaches about 1.0. S/sqrt(1+2q) is right as the long-horizon (H >> tau) limit (own derivation). Practical "
        "message unchanged: at the measured S_loc 0.4-0.7 one candidate stays far below IR 0.5 (0.14 at S 0.6, tau 6).")

    # ------------------------------------------------------------------------------------------------ estimates
    def info(ds, era):
        b = B[ds][era]
        r = b["REML_M1t"]
        cb = CB.get(ds, {}).get(era, {}).get("summary", {})
        cn = CN.get(ds, {}).get(era, {})
        return b, r, cb, cn

    def txt_era(ds, era):
        b, r, cb, cn = info(ds, era)
        t = f"{era}: P3 {b['P3_acf_M1t']['tau']:.2f} (S_loc {b['P3_acf_M1t']['S_loc']:.2f}), reimpl. {b['acf_estimator_reimplemented']['tau']:.2f}, " \
            f"REML {r['tau']:.2f} (S_loc {r['S_loc']:.2f})"
        if cb:
            bt = cb["acf"]["tau"]
            t += f"; bootstrap 95% range [{bt['p2.5']:.1f}, {bt['p97.5']:.1f}], {100 * bt.get('frac_at_lower_bound', 0):.0f}%/{100 * bt.get('frac_at_upper_bound', 0):.0f}% at 1 m/cap"
        if cn:
            t += f"; LR test of persistent component p = {cn['p_LR>=obs']:.3f} (param. bootstrap), lag 2-12 sum p = {cn['p_sum_rho_2_12>=obs']:.3f}"
        else:
            t += f"; adjusted-LR p = {b['LR_persistent_vs_lag1_only']['p_chibar_adjusted']:.3f}"
        return t

    add("OSAP lifetime tau = 18.0 / 8.5 / 5.4 months (1963-89 / 1990-07 / 2008-25)", "partly",
        " | ".join(txt_era("osap_m", e) for e in eras),
        "Point estimates reproduced exactly (reimplementation) and within 1 month by pooled REML (exact Gaussian likelihood = diffuse "
        "Kalman filter). Only 1963-89 is identified (LR p < 0.01, tau range 4.5-78 m). After 1990 the AR(1) component is not "
        "significant (p = 0.13) and tau's sampling range is 1 month to the cap; only the model-free lag 2-12 sum is borderline (p 0.02-0.03, "
        "Gaussian null; P3's block-bootstrap CI includes 0).")
    add("JKP lifetime tau = 16.7 / 7.2 / 3.6 months", "partly",
        " | ".join(txt_era("jkp_m", e) for e in eras),
        "Reproduced, but the persistent component is not significant in any JKP era (LR p 0.21-0.48; lag 2-12 sum p 0.04 / 0.05 / 0.17): "
        "the JKP lifetimes are not identified.")
    ind, ff = B["ind49_m"], B["ff_m"]
    add("Industries tau 14.1 / 8.1 months / at cap; French 7 factors 8.9 / 7.8 months / no local component", "partly",
        "REML industries: " + "; ".join(f"{e} tau {ind[e]['REML_M1t']['tau']:.1f} (adj. LR p {ind[e]['LR_persistent_vs_lag1_only']['p_chibar_adjusted']:.3f}, "
                                         f"profile CI {ind[e]['profile_CI95_tau_adjusted']})" for e in eras)
        + " | French 7: " + "; ".join(f"{e} tau {ff[e]['REML_M1t']['tau']:.1f} (adj. LR p {ff[e]['LR_persistent_vs_lag1_only']['p_chibar_adjusted']:.3f})" for e in eras),
        "P3's fits reproduced exactly. Industries: detectable in 1963-89 and 1990-07 (composite-likelihood LR only), not in 2008-25. French "
        "7: never significant (N = 7), so 8.9 and 7.8 are not identified.")
    Sobs = {ds: [B[ds][e]["P3_acf_M1t"]["S_loc"] for e in eras] for ds in ("osap_m", "jkp_m")}
    add("Local-alpha strength S_loc about 0.6 in every era (OSAP 0.64/0.57/0.59, JKP 0.45/0.64/0.61)", "partly",
        "; ".join(f"{ds} {e}: bootstrap median/truth {CB[ds][e]['summary']['acf']['S_loc']['median'] / CB[ds][e]['summary']['acf']['S_loc']['truth']:.2f}, "
                  f"p(S_loc >= obs | A = 0) = {CN[ds][e]['p_S_loc_acf>=obs']:.2f}" for ds in ("osap_m", "jkp_m") for e in eras if ds in CN and e in CN[ds]),
        "Reproduced, but S_loc is biased upward (median +7% to +34%) and is not evidence of a local component: with no persistent component "
        "(A = 0, lag-1 term only) the same estimator returns S_loc >= the observed value in 21-42% of samples (it trades a short, strong "
        "component against the lag-1 term). P3 notes the S_loc-tau trade-off; q is also biased upward (median +10% to +150%).")
    cc_txt = []
    for ds in ("osap_m", "jkp_m"):
        c = CC.get(ds)
        if c:
            cc_txt.append(f"{ds}: common tau {c['tau0']:.1f} m; parametric-bootstrap LR p = {c['p_LR']:.3f}; P(first/last-era ratio >= observed "
                          f"{c['ratio_first_over_last_obs']['acf']:.2f}) = {c['p_ratio_acf>=obs']:.3f} (ACF), {c['p_ratio_reml>=obs']:.3f} (REML); "
                          f"P(monotone decline) = {c['p_monotone_decline_acf']:.2f}")
    alt = {}
    for ds in ("osap_m", "jkp_m"):
        if ds in CC:
            alt[ds] = {e: derived(CC[ds]["null_params"][e], B[ds][e]["N_eff=N^2/sumC^2"]) for e in eras}
            cc_txt.append(f"{ds} common-tau fit: A = " + "/".join(f"{CC[ds]['null_params'][e]['A']:.4f}" for e in eras)
                          + ", implied W* = " + "/".join(str(alt[ds][e]["W_opt_persistent"]) for e in eras) + " m")
    update_out(["C_common_tau_implied_windows"], {ds: {e: {"A": CC[ds]["null_params"][e]["A"], "tau": CC[ds]["null_params"][e]["tau"],
                                                          **alt[ds][e]} for e in eras} for ds in alt})
    pcs = [min(CC[ds]["p_LR"], CC[ds]["p_ratio_acf>=obs"]) for ds in CC]
    if not pcs:
        vd = "unverifiable"
    elif max(pcs) < 0.05:
        vd = "confirmed"
    else:
        vd = "partly"
    add("The lifetime roughly halves each era (18 -> 8.5 -> 5.4 m OSAP, 16.7 -> 7.2 -> 3.6 m JKP)", vd, " | ".join(cc_txt) or "not run",
        "The point estimates do fall, but one lifetime for all three eras (era-specific strength and lag-1 term, fitted jointly by REML) fits "
        "as well (LR p 0.49-0.59) and produces declines as large as the observed ones in 25-32% of samples. That fit, a constant 12 m (OSAP) "
        "or 8.4 m (JKP) lifetime whose strength falls 40-70% by 2008-25, implies a 10-13 month window today, not 4-6. The decline is not "
        "established; the robust change is weaker strength (and lower static alpha) after 1990.")
    wtxt = []
    for ds in ("osap_m", "jkp_m"):
        for e in eras:
            bw = CB.get(ds, {}).get(e, {}).get("summary", {}).get("acf", {}).get("W_opt_persistent")
            if bw:
                wtxt.append(f"{ds} {e}: W* {B[ds][e]['REML_M1t']['W_opt_persistent']} m (REML), sampling range [{bw['p2.5']:.0f}, {bw['p97.5']:.0f}]")
    L6 = D["linear_local"]
    add("Optimal trailing window (persistent component) 17/9/6 m OSAP, 18/8/4 m JKP; a 6-month window matches the 2008-25 lifetimes", "partly",
        " | ".join(wtxt) + f" | realized 2008-25 W6 gross SR: OSAP {L6['osap_m']['2008-2025']['W6']['gross']['sharpe']:.2f} "
        f"(t {L6['osap_m']['2008-2025']['W6']['gross']['t_nw']:.2f}), JKP {L6['jkp_m']['2008-2025']['W6']['gross']['sharpe']:.2f} (t {L6['jkp_m']['2008-2025']['W6']['gross']['t_nw']:.2f})",
        "Arithmetic reproduced, but after 1990 the window's sampling range is 1 to ~90 months and the IC curve is flat. The equally good "
        "common-lifetime fit implies 13 m (OSAP) and 10 m (JKP) for 2008-25, so 6 months is not distinguishable from 3 or 13. The realized "
        "6-month strategies are insignificant gross and negative net in 2008-25.")
    no_txt = []
    for ds in ("osap_m", "jkp_m"):
        for e in ("1990-2007", "2008-2025"):
            if ds in NO and e in NO[ds]:
                x = NO[ds][e]
                no_txt.append(f"{ds} {e}: P3 memory {x['P3_net_opt']['W']} m net meta {x['P3_net_opt']['IR_net_meta']}, MC {x['mc_at_P3_memory']['IR_meta_net_P3_convention']:.3f}")
    add("Gross optimum incl. the lag-1 term is W = 1 month but unprofitable at 40 bp; net-optimal EWMA filters are longer (memory 11-29 m; "
        "net meta-IR OSAP 0.32/0.22, JKP 0.16/0.03 in 1990-07/2008-25)", "confirmed",
        "; ".join(no_txt) + f"; realized W1 net 2008-25: OSAP {L6['osap_m']['2008-2025']['W1']['net']['sharpe']:.2f}, JKP {L6['jkp_m']['2008-2025']['W1']['net']['sharpe']:.2f}",
        "Independent simulation with P3's parameters, kappa and N_eff. These are in-sample model predictions (plug-in parameters are biased "
        "upward, see the bootstrap); realized rectangular W12 strategies in 2008-25 net -0.22 (OSAP) and -0.17 (JKP).")
    pr = D["predictions"]
    po, pj = pr["osap_m"]["2008-2025"], pr["jkp_m"]["2008-2025"]
    irb = CB["osap_m"]["2008-2025"]["summary"]["acf"]["IR_meta_pp_persistent"]
    irbj = CB["jkp_m"]["2008-2025"]["summary"]["acf"]["IR_meta_pp_persistent"]
    add("Predicted 2008-25 meta-IR: OSAP gross 1.01 (W = 1), persistent component only 0.44 gross at W = 6 and 0.06 net (best filter); "
        "JKP 0.86 / 0.26; N_eff 14.4 / 6.9", "confirmed",
        f"closed form with lag-1 (per period): OSAP {po['closed_form_pp']['IR_meta_pp_with_lag1']:.3f}, JKP {pj['closed_form_pp']['IR_meta_pp_with_lag1']:.3f}; "
        f"MC persistent only at W {po['closed_form_pp']['W_opt_persistent']}: gross {po['mc_persistent_only_Wopt']['IR_meta_gross']:.3f}, net "
        f"{po['mc_persistent_only_Wopt']['IR_meta_net']:.3f} (OSAP); W {pj['closed_form_pp']['W_opt_persistent']}: {pj['mc_persistent_only_Wopt']['IR_meta_gross']:.3f} / "
        f"{pj['mc_persistent_only_Wopt']['IR_meta_net']:.3f} (JKP); N_eff {po['N_eff']:.2f} / {pj['N_eff']:.2f}; plug-in bias of the persistent "
        f"meta-IR (bootstrap median/truth) {irb['median'] / irb['truth']:.2f} (OSAP), {irbj['median'] / irbj['truth']:.2f} (JKP)",
        "The machinery is right (own Isserlis-free MC). Caveats: the 6-month window itself nets -0.22 (0.06 is the net-optimal filter); the "
        "gross 1.01 comes from the one-month lag-1 term, not from a multi-month local alpha; and plug-in predictions of the persistent part "
        "are biased upward by 1.4-2x at these sample sizes.")
    add("Realized OOS local strategy OSAP: 1990-07 (W 14) gross SR 0.65, t 2.24, net 0.45; 2008-25 (W 1) gross 0.43, t 1.92, net -0.69", "confirmed",
        f"1990-07 W14 gross {L6['osap_m']['1990-2007']['W14']['gross']['sharpe']:.3f} (t {L6['osap_m']['1990-2007']['W14']['gross']['t_nw']:.2f}), net "
        f"{L6['osap_m']['1990-2007']['W14']['net']['sharpe']:.3f}, 2x-cost {L6['osap_m']['1990-2007']['W14']['net_stress2x']['sharpe']:.3f}; 2008-25 W1 gross "
        f"{L6['osap_m']['2008-2025']['W1']['gross']['sharpe']:.3f} (t {L6['osap_m']['2008-2025']['W1']['gross']['t_nw']:.2f}), net {L6['osap_m']['2008-2025']['W1']['net']['sharpe']:.3f}, "
        f"2x-cost {L6['osap_m']['2008-2025']['W1']['net_stress2x']['sharpe']:.3f}",
        "Independent re-implementation reproduces P3 to 3 decimals; weights use data through month t and earn month t+1.")
    add("Realized 6-month window 2008-25: OSAP 0.13 (t 0.59, net -0.36), JKP 0.21 (t 0.85, net -0.30), industries 0.07, French 7 -0.06, ETFs 0.10", "confirmed",
        "; ".join(f"{nm} gross {L6[nm]['2008-2025']['W6']['gross']['sharpe']:.3f} (t {L6[nm]['2008-2025']['W6']['gross']['t_nw']:.2f}), net {L6[nm]['2008-2025']['W6']['net']['sharpe']:.3f}"
                  for nm in ("osap_m", "jkp_m", "ind49_m", "ff_m", "etf_m")), "Reproduced exactly.")
    A3 = {r_["design"]: r_["realized_over_model"] for r_ in A["A3_IR_with_N_candidates"]}
    add("Realized/predicted: meta Sharpe 0.37x, realized N_eff 0.72x model, single-candidate Sharpe 0.46x, because local alphas co-move", "partly",
        "N-candidate MC, realized/model N_eff: " + "; ".join(f"{k} {v:.2f}" for k, v in A3.items()),
        "Ratios are arithmetic on P3's numbers (0.366 = mean of 9 ratios, some near zero or negative). The explanation is weak: at the "
        "co-movement implied by the cross-autocorrelations (~15% of own) N_eff is unchanged (0.99x) and even 90% common local alpha gives "
        "0.83x; time-varying correlation (regimes) gives 0.77-0.85x. The bigger factor is the single-candidate shortfall (0.46x): "
        "era-to-era decay and the upward plug-in bias of fitted parameters.")
    dd = D["discovery"]
    add("Post-discovery excess Sharpe (trailing t > 2) months 1-12 positive before 2008, none after; OSAP W12 1963-2025 +0.15 [0.03, 0.26], "
        "months 13-36 -0.10", "confirmed",
        f"OSAP W12 1963-2025 {dd['osap_m|W12|1963-2025']['rel_avg_1_12']:+.3f} {fmt_ci(dd['osap_m|W12|1963-2025']['rel_avg_1_12_CI95'])}, months 13-36 "
        f"{dd['osap_m|W12|1963-2025']['rel_avg_13_36']:+.3f} {fmt_ci(dd['osap_m|W12|1963-2025']['rel_avg_13_36_CI95'])}; 2008-25 OSAP {dd['osap_m|W12|2008-2025']['rel_avg_1_12']:+.3f} "
        f"{fmt_ci(dd['osap_m|W12|2008-2025']['rel_avg_1_12_CI95'])}, JKP {dd['jkp_m|W12|2008-2025']['rel_avg_1_12']:+.3f} {fmt_ci(dd['jkp_m|W12|2008-2025']['rel_avg_1_12_CI95'])}",
        "Re-implemented (W12, OSAP/JKP). Post-2008 CIs are wide: 'none' means not detectable, not zero.")
    add("Top-k winner's curse (N 200, k 5, S_loc 1, tau 12, W 12): beta 0.349 analytic vs 0.357 MC, about 64% of the trailing excess lost", "confirmed",
        f"beta = C(W)/V(W) = {A['A5_topk']['beta_analytic']:.4f}, own MC {A['A5_topk']['beta_mc']:.4f}",
        "With no static-alpha spread this is exact regression to the mean, independent of N and k.")
    ru = D["rule"]
    add("Discover-then-use rule (W 12, exit t < 0) vs always-on 2008-25: OSAP 0.60 vs 1.52, JKP 0.15 vs 0.60, French 7 0.06 vs 0.41", "confirmed",
        "; ".join(f"{nm} {ru[nm]['2008-2025']['W12_zout0']['gross']['sharpe']:.3f} vs {ru[nm]['2008-2025']['always_on_gross']['sharpe']:.3f}" for nm in ("osap_m", "jkp_m", "ff_m")),
        "Reproduced. The always-on benchmark holds every anomaly known today (hindsight list, gross of the factors' own costs), so its level "
        "is an upper bound; the rule still adds nothing over static exposure.")
    bt = []
    for ds in ("osap_m", "jkp_m"):
        for e in eras:
            ob = B[ds][e]["band_sums_bias_corrected"]
            cb = CB[ds][e]["summary"]
            z2 = (ob["sum_rho_2_12"] - cb["bands_truth_expected"]["sum_rho_2_12"]) / cb["bands"]["sum_rho_2_12"]["sd"]
            z3 = (ob["sum_rho_13_60"] - cb["bands_truth_expected"]["sum_rho_13_60"]) / cb["bands"]["sum_rho_13_60"]["sd"]
            bt.append(f"{ds} {e}: {ob['sum_rho_1']:+.3f}/{ob['sum_rho_2_12']:+.3f}/{ob['sum_rho_13_60']:+.3f} (13-60 sd {cb['bands']['sum_rho_13_60']['sd']:.2f}, "
                      f"z vs fitted AR(1) {z3:+.1f}; 2-12 z {z2:+.1f})")
    for ds in ("ind49_m", "ff_m"):
        for e in eras:
            ob = B[ds][e]["band_sums_bias_corrected"]
            bt.append(f"{ds} {e}: {ob['sum_rho_1']:+.3f}/{ob['sum_rho_2_12']:+.3f}/{ob['sum_rho_13_60']:+.3f}")
    add("Model-free: lag-1 autocorrelation 0.03-0.12, lags 2-12 sum +0.1 to +0.3, lags 13-60 sum -0.1 to -0.3 in most sets and eras "
        "(continuation, then partial reversal over 1-5 years)", "partly", " | ".join(bt),
        "Lag-1 range reproduced. Lags 2-12 are positive everywhere; in the Gaussian null bootstrap (OSAP/JKP only) they are significant for "
        "OSAP (p 0.000/0.02/0.03) and borderline for JKP before 2008 (0.04/0.05); P3's block-bootstrap CIs include 0 except OSAP 1963-89. No lag 13-60 sum is significant (sampling sd 0.11-0.24; each within 1.3 sd of the no-reversal AR(1) fit), and "
        "several are outside the stated range (OSAP 1963-89 -0.02, industries 2008-25 +0.09). The consistent sign pattern (2-12 above, "
        "13-60 below the AR(1) fit in all 6 OSAP/JKP eras) is suggestive, but the 1-5 year reversal is not established.")
    dl = D["daily_lag1"]
    add("Daily fast component in 1963-2007 (JKP, French factors, industries) = non-synchronous trading, vanishes in 2008-25", "partly",
        "; ".join(f"{nm} {e}: lag-1 {dl[nm][e]['rho1']:.3f}" for nm in dl for e in eras),
        "JKP and French factors confirmed (lag-1 0.15-0.25 before 2008, 0.01-0.03 after). Industries have only 0.11 (1963-89) and 0.03 "
        "(1990-07), and P3's own industries 1990-07 daily fit has no fast component (tau at the cap).")
    add("n_variants = 2843 (1392 theory + 3 x 327 fits + 228 predictions + 242 realized)", "confirmed", "1392 + 981 + 228 + 242 = 2843",
        "Arithmetic checked against n_variants_breakdown.")
    add("Periodically re-finding local alpha with a short trailing window does not pay after costs today (2008-25)", "confirmed",
        "2008-25 net SR: OSAP W1/W6/W12 " + "/".join(f"{L6['osap_m']['2008-2025'][w]['net']['sharpe']:.2f}" for w in ("W1", "W6", "W12"))
        + ", JKP " + "/".join(f"{L6['jkp_m']['2008-2025'][w]['net']['sharpe']:.2f}" for w in ("W1", "W6", "W12"))
        + ", French 7 " + "/".join(f"{L6['ff_m']['2008-2025'][w]['net']['sharpe']:.2f}" for w in ("W1", "W6", "W12")),
        "Supported, and more strongly than P3 says: after 1990 the persistent local component is not significant by the LR test in OSAP or JKP, "
        "so there is no identified lifetime to exploit; the only robust local effect is the one-month lag-1 term, which costs more than it earns.")
    add("Headline: theory holds; the lifetime shrinks each era to 3.6-5.4 months; a 6-month window suits today; the payoff is small and "
        "negative after costs", "partly",
        "theory and all arithmetic confirmed; realized numbers reproduced; era decline and post-1990 lifetimes not identified",
        "Theory, arithmetic, predictions and realized numbers check out. The empirical time-scale claims are point estimates that the data "
        "cannot tell apart from a constant lifetime or, after 1990, from no persistent component at all.")

    problems = [
        "The headline time scales rest on unidentified parameters. After 1990 the persistent AR(1) component is not significant by "
        "parametric-bootstrap LR tests (OSAP p = 0.13/0.13, JKP p = 0.21/0.48) and tau's sampling range runs from 1 month to the cap "
        "(10-23% of replicates at 1 month, 7-15% at the cap). P3 reports the wide CIs but still presents 'halves each era' and '3.6-5.4 "
        "months today' as findings.",
        "The era-to-era decline of tau is not statistically significant. A common tau fitted jointly to the three eras (12 m OSAP, 8.4 m JKP, "
        "with era-specific strength) fits as well (parametric-bootstrap LR p = 0.49 / 0.59) and gives first/last-era ratios >= the observed "
        "3.3 / 4.6 with p = 0.27 / 0.32. That equally good model implies a 10-13 month window for 2008-25, not 4-6.",
        "Pooled fits have the information of only N_eff = N^2/sum C^2 independent series (OSAP 10-15, JKP 4-7 out of 150-210 candidates). "
        "Treating candidates as independent gives ~4x too narrow CIs (naive REML profile CIs, e.g. [4, 8] vs [1, 108] months for OSAP "
        "2008-25). P3's time-block bootstrap handles this correctly.",
        "Small-sample bias at the fitted values (parametric bootstrap, B = 200): median tau biased down 4-35% (up 8% for JKP 2008-25), "
        "S_loc up 7-34%, q up 10-150%, plug-in persistent meta-IR up 10-100%. Bootstrap means of tau are 1.3-5.7x the truth because of "
        "cap hits.",
        "S_loc is not evidence of local alpha: with A = 0 (lag-1 term only) the estimator returns S_loc >= the observed 0.45-0.64 in 21-42% "
        "of samples.",
        "The AR(1) form fits the shape poorly: in all 6 OSAP/JKP eras the lag 2-12 sum is above, and the lag 13-60 sum below, what the "
        "fitted REML model implies (individually |z| <= 1.5). Continuation followed by reversal pulls tau down, so tau depends on the model.",
        "The trailing-window optimum is flat (>= 95% of the maximum over about [0.65, 1.6] x W*), so the recommended window is not pinned "
        "down. W*/tau = 1.26 is the low-SNR limit; it is 0.95-1.2 at the measured q.",
        "The gross predicted meta-IRs for 2008-25 (1.01 OSAP, 0.86 JKP) come from the one-month lag-1 term (turn-of-month factor momentum), "
        "not from multi-month local alpha. 'Net 0.06' is the net-optimal filter; the 6-month window nets -0.22.",
        "The N_eff shortfall (0.72x) is attributed to co-moving local alphas, but at the co-movement implied by the cross-autocorrelations "
        "simulation gives 0.99x. Time-varying correlation gives 0.77-0.85x.",
        "Minor: the continuum c table overstates what monthly rebalancing captures when tau is a few months (exact monthly IR 0.69 "
        "instead of 1.0 at S_loc 2, tau 2.7 m). The annual-horizon IR 0.5 thresholds are bounded by the grid (tau <= 240 m): S_loc 0.99 "
        "reaches 0.52 at tau 480 m.",
        "'Partial reversal over 1-5 years' (lags 13-60) is not significant anywhere. Lag 2-12 continuation is significant only for OSAP and "
        "borderline for JKP before 2008.",
        "The candidate lists (OSAP 212, JKP 153 factors) are today's published lists, so the early eras and the always-on benchmark use "
        "hindsight about which anomalies exist. Factor returns are gross of their own rebalancing costs (P3 notes this). The parametric "
        "bootstrap is Gaussian with a separable cross-section: fat tails or volatility clustering would widen its ranges further.",
    ]
    nb = out.get("n_variants_breakdown_parts", {})
    n_theory = A.get("n_variants", 0) + 1
    n_est = sum(6 for ds in B for era in B[ds])
    n_boot = sum(len(CB[ds]) for ds in CB) + sum(len(CN[ds]) for ds in CN) + len(CC)
    n_real = D.get("n_variants", 0)
    n_no = NO.get("n_variants", 0)
    nv = n_theory + n_est + n_boot + n_real + n_no
    update_out(["verdicts"], V)
    update_out(["problems"], problems)
    update_out(["n_variants"], nv)
    update_out(["n_variants_breakdown"], {"theory (A1-A5 cases, incl. extra Kalman limit point)": n_theory,
                                          "estimate model fits (6 per dataset-era: REML M1t/M1/M0t/uncapped, ACF reimplementation, Kalman check)": n_est,
                                          "bootstrap / null / common-tau designs": n_boot, "realized strategies, profiles, predictions": n_real,
                                          "net-optimal EWMA check (memories x cases)": n_no})
    update_out(["meta"], {"script": "experiments/P3V_verify.py",
                          "verifies": "P3 (P3_lib, P3_theory_mc, P3_measure, P3_predict, P3_local_alpha)",
                          "estimators": "pooled exact-Gaussian REML (diffuse-mean state-space likelihood, Kalman-filter cross-checked), "
                                        "reimplementation of P3's ACF estimator; parametric bootstrap with the empirical cross-correlation "
                                        "(separable), real spans and P3's standardisation",
                          "parts": "theory, theory_a1, estimate, boot, null, common, realized, netopt, assemble (each < 30 min, 1 thread)"})
    log(f"assembled {len(V)} verdicts, {len(problems)} problems, n_variants {nv}")


# ===================================================================================================== main
if __name__ == "__main__":
    args = sys.argv[1:] or ["theory"]
    part = args[0]
    EXTRA = ("ff_m", "ind49_m")
    dsets = [a for a in args[1:] if a in DATASETS or (part == "estimate" and a in EXTRA)] or list(DATASETS)
    if part == "theory":
        part_theory()
    elif part == "estimate":
        nv = part_estimate(dsets)
    elif part == "boot":
        part_boot(dsets)
    elif part == "null":
        part_null(dsets)
    elif part == "common":
        part_common(dsets)
    elif part == "realized":
        part_realized()
    elif part == "netopt":
        part_netopt()
    elif part == "theory_a1":
        part_theory_a1()
    elif part == "assemble":
        part_assemble()
    log("done", part, dsets)
