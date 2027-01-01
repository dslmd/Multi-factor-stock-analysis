"""P3 local-alpha theory: shared analytic functions.

Model (per period, noise SD sigma = 1 unless stated):
    r_t = m + mu_t + eps_t,   mu_t = phi mu_{t-1} + eta_t,   phi = exp(-1/tau),
    Var(mu) = a = (s/sigma)^2,  Var(eps) = 1.
    S_loc = sqrt(a P) (annualised local Sharpe),  S_0 = (m/sigma) sqrt(P),
    q = a tau = S_loc^2 * tau_years  (the one dimensionless number that matters in the continuum limit).
Autocovariance of r:  gamma(0) = 1 + a,  gamma(k) = a phi^k (k >= 1).
Spectrum of r: white noise + discrete Lorentzian  a(1-phi^2) / (1 - 2 phi cos w + phi^2)   (x 1/2pi).

Everything here is deterministic (no data).  Monte Carlo checks live in P3_theory_mc.py.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import math
from pathlib import Path

import numpy as np
from scipy import optimize, signal, stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CLEAN = ROOT / "data" / "clean"

X_STAR_LOW_SNR = None  # filled below (root of e^x = 1 + 2x)


# ============================================================================ helpers
def phi_of_tau(tau):
    return np.exp(-1.0 / np.asarray(tau, dtype=float))


def tau_of_phi(phi):
    return -1.0 / np.log(np.asarray(phi, dtype=float))


def clean_json(o):
    """Recursively convert numpy types and replace NaN/inf by None (JSON null)."""
    if isinstance(o, dict):
        return {str(k): clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean_json(o.tolist())
    if isinstance(o, (np.floating, float)):
        x = float(o)
        return None if not math.isfinite(x) else x
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def save_json(obj, name: str) -> Path:
    p = RESULTS / f"{name}.json"
    p.write_text(json.dumps(clean_json(obj), indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return p


# ============================================================================ (a) rectangular window
def rect_C(W, a, phi):
    """Cov(trailing-W mean at t, r_{t+1})."""
    W = np.asarray(W, dtype=float)
    return a * phi * (1.0 - phi ** W) / (W * (1.0 - phi))


def rect_V(W, a, phi):
    """Var(trailing-W mean)."""
    W = np.asarray(W, dtype=float)
    S = phi * (W * (1.0 - phi) - (1.0 - phi ** W)) / (1.0 - phi) ** 2   # sum_{k=1}^{W-1} (W-k) phi^k
    return (1.0 + a) / W + 2.0 * a * S / W ** 2


def rect_rho(W, a, phi):
    """Correlation between the trailing-W mean and the next-period return (exact, discrete)."""
    return rect_C(W, a, phi) / np.sqrt(rect_V(W, a, phi) * (1.0 + a))


def rect_dvar(W, a, phi):
    """Var of the one-period change of the trailing mean: (r_t - r_{t-W})/W."""
    W = np.asarray(W, dtype=float)
    return 2.0 * (1.0 + a - a * phi ** W) / W ** 2


def rect_opt(a, phi, Wmax=2000):
    W = np.arange(1, Wmax + 1)
    r = rect_rho(W, a, phi)
    i = int(np.nanargmax(r))
    return int(W[i]), float(r[i])


# continuum limit: rho = a sqrt(tau) (1-e^-x) / sqrt((1+a)(x + 2q(x-1+e^-x))),  x = W/tau, q = a tau
def _f_rect(x, q):
    x = np.asarray(x, dtype=float)
    return (1.0 - np.exp(-x)) / np.sqrt(x + 2.0 * q * (x - 1.0 + np.exp(-x)))


def x_star(q):
    """Optimal W/tau in the continuum limit, as a function of q = a tau."""
    res = optimize.minimize_scalar(lambda lx: -_f_rect(np.exp(lx), q), bounds=(-12, 6), method="bounded",
                                   options={"xatol": 1e-10})
    return float(np.exp(res.x))


def e_rect(q):
    """Capture efficiency of the best rectangular window: IR / S_loc in the continuum, low-a limit."""
    x = x_star(q)
    return float(np.sqrt(q) * _f_rect(x, q))


X_STAR_LOW_SNR = float(optimize.brentq(lambda x: np.exp(x) - 1 - 2 * x, 0.5, 3.0))
F_MAX_LOW_SNR = float((1 - np.exp(-X_STAR_LOW_SNR)) / np.sqrt(X_STAR_LOW_SNR))


# ============================================================================ (b) Kalman / Wiener
def kalman(a, phi):
    """Steady-state Kalman filter for mu given y = r - m (m known).  Returns the predictor
    mu_hat_{t+1|t} = lam * mu_hat_{t|t-1} + g * y_t  (an EWMA) and its statistics."""
    a = np.asarray(a, dtype=float)
    Q = a * (1.0 - phi ** 2)
    b = 1.0 - phi ** 2 - Q
    P = (-b + np.sqrt(b * b + 4.0 * Q)) / 2.0          # prior variance (MSE of the one-step predictor)
    K = P / (P + 1.0)
    lam = phi * (1.0 - K)
    g = phi * K
    varf = a - P                                       # Var(mu_hat_{t+1|t})
    rho = np.sqrt(np.maximum(varf, 0) / (1.0 + a))     # corr(mu_hat, r_{t+1})
    # turnover: dw = (lam-1) w_{t-1} + g y_t ;  Cov(w_{t-1}, y_t) = Var(w) = a - P
    dvar = (1 - lam) ** 2 * varf + g ** 2 * (1 + a) - 2 * (1 - lam) * g * varf
    return {"P": P, "K": K, "lam": lam, "g": g, "varf": varf, "rho": rho, "dvar": dvar,
            "tau_filter": -1.0 / np.log(lam)}


def e_kalman(q):
    """Continuum-limit capture efficiency of the Kalman predictor: IR / S_loc = sqrt(1 - (sqrt(1+2q)-1)/q)."""
    q = np.asarray(q, dtype=float)
    return np.sqrt(1.0 - (np.sqrt(1.0 + 2.0 * q) - 1.0) / q)


def ewma_stats(lam, a, phi):
    """Forecast w_t = sum_j lam^j y_{t-j} (unnormalised EWMA).  Exact correlation with r_{t+1} and turnover."""
    lam = float(lam)
    vw = (1.0 + a) / (1 - lam ** 2) + 2 * a * lam * phi / ((1 - lam ** 2) * (1 - lam * phi))
    # derivation: Var = sum_jl lam^{j+l} gamma(|j-l|) = (1+a)/(1-lam^2) + 2 sum_{k>=1} gamma(k) lam^k/(1-lam^2)
    cov = a * phi / (1 - lam * phi)
    rho = cov / np.sqrt(vw * (1 + a))
    # dw_t = w_t - w_{t-1} = y_t - (1-lam) w_{t-1};  Cov(w_{t-1}, y_t) = sum_j lam^j gamma(j+1) = a phi/(1-lam phi)
    dvar = (1 + a) + (1 - lam) ** 2 * vw - 2 * (1 - lam) * cov
    return {"rho": rho, "varw": vw, "dvar": dvar}


# ============================================================================ generic linear filter
def _toeplitz_ar_mult(h, phi):
    """(T h)_i = sum_j phi^|i-j| h_j via two first-order recursions."""
    f = signal.lfilter([1.0], [1.0, -phi], h)
    b = signal.lfilter([1.0], [1.0, -phi], h[::-1])[::-1]
    return f + b - h


def filter_stats(h, a, phi):
    """w_t = sum_j h_j y_{t-j}.  Returns corr(w_t, r_{t+1}), Var(w), Var(dw)."""
    h = np.asarray(h, dtype=float)
    vw = h @ h + a * h @ _toeplitz_ar_mult(h, phi)
    j = np.arange(len(h))
    cov = a * np.sum(h * phi ** (j + 1))
    dh = np.concatenate([h, [0.0]]) - np.concatenate([[0.0], h])
    dv = dh @ dh + a * dh @ _toeplitz_ar_mult(dh, phi)
    return {"rho": cov / np.sqrt(vw * (1 + a)), "varw": vw, "dvar": dv, "cov": cov}


# ============================================================================ (c) strategy IR
def ir_linear(rho, P):
    """Annualised IR of position = forecast (zero-mean Gaussian): per-period SR = rho/sqrt(1+rho^2)."""
    return rho / np.sqrt(1 + rho ** 2) * np.sqrt(P)


def ir_linear_net(rho, dvar_over_varw, cost_sigma, P):
    """Net IR for position proportional to forecast, with cost per unit |dw| of `cost_sigma`
    (in units of the per-period noise SD).  E|dw| = sqrt(2/pi) sd(dw) (Gaussian).
    Scale-free: mean = rho sd(w) sd(r); cost = c sqrt(2/pi) sd(dw); sd(pnl) = sd(w) sd(r) sqrt(1+rho^2).
    sd(r) ~ 1 (low SNR)."""
    net = rho - cost_sigma * np.sqrt(2 / np.pi) * np.sqrt(dvar_over_varw)
    return net / np.sqrt(1 + rho ** 2) * np.sqrt(P)


# ============================================================================ (d) order statistics
def topk_mean_z(N, k):
    """Expected mean of the top-k of N iid standard normals (numerical integration)."""
    z = np.linspace(-9, 9, 20001)
    dz = z[1] - z[0]
    p_above = stats.norm.sf(z)
    # Pr(point with value z is among top k | z) = Pr(Bin(N-1, p_above) <= k-1)
    pr = stats.binom.cdf(k - 1, N - 1, p_above)
    return float(np.sum(z * N * pr * stats.norm.pdf(z)) * dz / k)


# ============================================================================ measurement: expectations under the model
def gamma_model(K, comps, theta1=0.0):
    """Autocorrelation at lags 0..K for a standardised series: gamma(0)=1, gamma(k)=sum A_c phi_c^k (+theta1 at k=1)."""
    k = np.arange(K + 1, dtype=float)
    g = np.zeros(K + 1)
    for A, phi in comps:
        g += A * phi ** k
    g[0] = 1.0
    if K >= 1:
        g[1] += theta1
    return g


def _a_vec(T, comps, theta1=0.0):
    """a_t = Cov(x_t, xbar) for t = 1..T under gamma (gamma(0)=1)."""
    t = np.arange(1, T + 1, dtype=float)
    s = np.ones(T)  # j = t term, gamma(0)=1
    for A, phi in comps:
        if phi <= 0:
            continue
        s += A * (phi * (1 - phi ** (t - 1)) / (1 - phi) + phi * (1 - phi ** (T - t)) / (1 - phi))
    if theta1 != 0.0:
        nb = np.full(T, 2.0)
        nb[0] = nb[-1] = 1.0
        s += theta1 * nb
    return s / T


def expected_acf(T, K, comps, theta1=0.0):
    """E[sample autocorrelation at lags 1..K] for a series of length T demeaned by its own sample mean
    (ratio of expectations, divisor T at every lag).  Exact under the model up to the ratio approximation."""
    g = gamma_model(K, comps, theta1)
    av = _a_vec(T, comps, theta1)
    V = av.mean()
    cs = np.concatenate([[0.0], np.cumsum(av)])
    k = np.arange(1, K + 1)
    s_head = cs[T - k]                     # sum_{t=1}^{T-k} a_t
    s_tail = cs[T] - cs[k]                 # sum_{t=k+1}^{T} a_t
    num = (T - k) * (g[1:] + V) - s_head - s_tail
    den = T * (1.0 - V)
    return num / den


def expected_acf_pooled(Ts, weights, K, comps, theta1=0.0):
    """T-weighted pooled expectation over candidates with lengths Ts."""
    Ts = np.asarray(Ts)
    w = np.asarray(weights, dtype=float)
    out = np.zeros(K)
    for T in np.unique(Ts):
        m = Ts == T
        out += w[m].sum() * expected_acf(int(T), K, comps, theta1)
    return out / w.sum()


def expected_vr(T, hs, comps, theta1=0.0):
    """E[overlapping variance ratio VR(h)] for a series of length T demeaned by its sample mean.
    VR_hat(h) = [1/(T-h+1) sum_{t=h}^{T} (S_t - h xbar)^2] / [h * 1/T sum (x_t - xbar)^2]."""
    Kmax = int(max(hs))
    g = gamma_model(Kmax, comps, theta1)
    av = _a_vec(T, comps, theta1)
    V = av.mean()
    cs = np.concatenate([[0.0], np.cumsum(av)])
    den = 1.0 - V
    out = []
    for h in hs:
        k = np.arange(1, h)
        varS = h * g[0] + 2.0 * np.sum((h - k) * g[1:h])
        # sum over windows t=h..T of sum_{j=t-h+1}^{t} a_j
        t = np.arange(h, T + 1)
        win = cs[t] - cs[t - h]
        num = varS - 2.0 * h * win.mean() + h * h * V
        out.append(num / (h * den))
    return np.array(out)


def model_spectrum(freqs, comps, theta1_ma=0.0):
    """Shape of the spectrum (x 2pi) for a unit-variance series: white (or MA(1)) noise of variance 1-sum A
    plus sum of discrete Lorentzians.  freqs in cycles per period (0, 0.5]."""
    w = 2 * np.pi * np.asarray(freqs)
    Atot = sum(A for A, _ in comps)
    noise = (1.0 - Atot) * np.ones_like(w)
    if theta1_ma != 0.0:
        th = theta1_ma
        noise = noise * (1 + th * th + 2 * th * np.cos(w)) / (1 + th * th)
    f = noise
    for A, phi in comps:
        f = f + A * (1 - phi ** 2) / (1 - 2 * phi * np.cos(w) + phi ** 2)
    return f


# ============================================================================ costs (copied verbatim from N2V_verify.py)
IDX = ["SPY", "QQQ", "IWM", "DIA"]
SPDR = ["XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU", "XLRE", "XLC"]
MEGA = ["TSLA", "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "AVGO", "AMD", "NFLX"]


def table_cost(t: str) -> tuple[float, float]:
    """One-way cost (low, high) bp from the SHARED table, read literally (no re-bucketing)."""
    if t in IDX:
        return 0.5, 1.0
    if t in SPDR or t in ("TLT", "GLD", "IBIT"):
        return 1.0, 2.0
    if t in ("TQQQ", "SQQQ", "UPRO", "SOXL", "TNA"):
        return 1.0, 3.0
    if t in ("SMH", "SOXX", "KRE", "XBI", "GDX", "XOP", "USO", "HYG"):
        return 3.0, 5.0                     # 'smaller sector/industry ETFs'
    if t in MEGA:
        return 1.0, 2.0
    if t in ("COIN", "MSTR", "PLTR", "HOOD"):
        return 2.0, 5.0
    if t in ("TSLL", "TSLQ", "NVDL", "MSTU", "CONL", "AAPU"):
        return 2.0, 5.0
    return 3.0, 10.0                        # other LETFs (SOXS, SPXU, TZA, TECL, FAS, LABU, ...)


# ============================================================================ bootstrap
def block_indices(n, block, rng):
    """Moving-block bootstrap index vector of length n."""
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, nb)
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
    return idx


def nw_mean_t(x, lags=None):
    """Newey-West t-stat of the mean."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return float("nan")
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    e = x - x.mean()
    s = e @ e / n
    for L in range(1, lags + 1):
        s += 2 * (1 - L / (lags + 1)) * (e[L:] @ e[:-L]) / n
    return float(x.mean() / np.sqrt(s / n))


# ============================================================================ P&L autocorrelation (Isserlis)
def pnl_moments(h, a, phi, P, K=None, cost_sigma=0.0):
    """Linear strategy w_t = sum_j h_j r_{t-j} (m = 0), pnl_t = w_t r_{t+1} (Gaussian, zero means).
    Cov(pnl_t, pnl_{t+k}) = c_ww(k) g(k) + c_wr(k+1) d(k)   (Isserlis), with
      c_ww(k) = Cov(w_t, w_{t+k}),  c_wr(n) = Cov(w_t, r_{t+n}),  d(k) = Cov(r_{t+1}, w_{t+k}).
    Returns mean, per-period IR, annual-horizon IR (sum over P periods, i.e. Lo-corrected) and long-run IR.
    cost_sigma: cost per unit |dw| in noise-sd units (mean reduced by cost_sigma*E|dw|; variance unchanged)."""
    from scipy.signal import fftconvolve
    h = np.asarray(h, dtype=float)
    J = len(h)
    tau = -1.0 / np.log(phi)
    if K is None:
        K = int(min(J + 12 * tau + 4 * P, 60000))
    M = J + K + 2
    lags = np.arange(M + 1, dtype=float)
    g = a * phi ** lags
    g[0] += 1.0
    Gs = np.concatenate([g[:0:-1], g])                 # lags -M..M, Gs[M + l] = g[|l|]
    # c_wr(n) = sum_j h_j g(n+j), n = 1..K+1
    cwr_full = fftconvolve(g, h[::-1])                 # index n + J - 1
    cwr = cwr_full[J: J + K + 1]                       # n = 1..K+1
    # d(k) = sum_j h_j g(|k-1-j|), k = 1..K  -> conv(h, Gs)[k-1+M]
    dfull = fftconvolve(h, Gs)
    d = dfull[M: M + K]                                # k = 1..K
    # c_ww(k) = sum_d R_h(d) g(|k-d|), k = 0..K
    Rh = fftconvolve(h, h[::-1])                       # lags -(J-1)..(J-1), Rh[J-1+d]
    cww_full = fftconvolve(Rh, Gs)                     # index (J-1) + M + k
    cww = cww_full[J - 1 + M: J - 1 + M + K + 1]
    mean = cwr[0]
    var = cww[0] * g[0] + cwr[0] ** 2
    covk = cww[1:K + 1] * g[1:K + 1] + cwr[1:K + 1] * d[:K]
    # turnover
    dh = np.concatenate([h, [0.0]]) - np.concatenate([[0.0], h])
    Rdh = fftconvolve(dh, dh[::-1])
    Jd = len(dh)
    vdw = float(np.sum(Rdh * Gs[M - (Jd - 1): M + Jd]))
    mean_net = mean - cost_sigma * np.sqrt(2 / np.pi) * np.sqrt(vdw)
    k = np.arange(1, K + 1)
    var_ann = P * var + 2 * np.sum(np.clip(P - k, 0, None) * covk)
    lrv = var + 2 * np.sum(covk)
    return {"mean": float(mean), "mean_net": float(mean_net), "var": float(var), "lrv": float(lrv),
            "var_ann": float(var_ann), "sd_dw": float(np.sqrt(vdw)), "sd_w": float(np.sqrt(cww[0])),
            "IR_pp": float(mean / np.sqrt(var) * np.sqrt(P)), "IR_ann": float(mean * P / np.sqrt(var_ann)),
            "IR_lr": float(mean / np.sqrt(max(lrv, 1e-300)) * np.sqrt(P)),
            "IR_pp_net": float(mean_net / np.sqrt(var) * np.sqrt(P)),
            "IR_ann_net": float(mean_net * P / np.sqrt(var_ann)),
            "IR_lr_net": float(mean_net / np.sqrt(max(lrv, 1e-300)) * np.sqrt(P)),
            "lrv_ratio": float(lrv / var), "ann_ratio": float(var_ann / (P * var))}


def kalman_h(a, phi, tol=1e-9, Jmax=60000):
    kf = kalman(a, phi)
    J = int(min(Jmax, max(10, np.ceil(np.log(tol) / np.log(kf["lam"])))))
    return kf["g"] * kf["lam"] ** np.arange(J)


def ewma_h(lam, tol=1e-9, Jmax=60000):
    J = int(min(Jmax, max(10, np.ceil(np.log(tol) / np.log(lam)))))
    return lam ** np.arange(J)


def pnl_moments_gamma(h, gfun, P, K):
    """Same as pnl_moments but for an arbitrary stationary autocovariance: gfun(M) -> array g[0..M]
    (g[0] = variance).  K = number of P&L autocovariance lags to include."""
    from scipy.signal import fftconvolve
    h = np.asarray(h, dtype=float)
    J = len(h)
    M = J + K + 2
    g = np.asarray(gfun(M), dtype=float)
    Gs = np.concatenate([g[:0:-1], g])
    cwr = fftconvolve(g, h[::-1])[J: J + K + 1]
    d = fftconvolve(h, Gs)[M: M + K]
    Rh = fftconvolve(h, h[::-1])
    cww = fftconvolve(Rh, Gs)[J - 1 + M: J - 1 + M + K + 1]
    mean = cwr[0]
    var = cww[0] * g[0] + cwr[0] ** 2
    covk = cww[1:K + 1] * g[1:K + 1] + cwr[1:K + 1] * d[:K]
    dh = np.concatenate([h, [0.0]]) - np.concatenate([[0.0], h])
    Rdh = fftconvolve(dh, dh[::-1])
    Jd = len(dh)
    vdw = float(np.sum(Rdh * Gs[M - (Jd - 1): M + Jd]))
    k = np.arange(1, K + 1)
    var_ann = P * var + 2 * np.sum(np.clip(P - k, 0, None) * covk)
    lrv = var + 2 * np.sum(covk)
    return {"mean": float(mean), "var": float(var), "var_ann": float(var_ann), "lrv": float(lrv),
            "sd_dw": float(np.sqrt(max(vdw, 0))), "sd_w": float(np.sqrt(max(cww[0], 0))),
            "rho": float(mean / np.sqrt(cww[0] * g[0])),
            "IR_pp": float(mean / np.sqrt(var) * np.sqrt(P)), "IR_ann": float(mean * P / np.sqrt(max(var_ann, 1e-300))),
            "IR_lr": float(mean / np.sqrt(max(lrv, 1e-300)) * np.sqrt(P))}


def gamma_from_comps(comps, theta1=0.0, var_total=1.0):
    """gfun for a standardised series: gamma(0)=1, gamma(k)=sum A phi^k (+theta1 at lag 1)."""
    def gfun(M):
        k = np.arange(M + 1, dtype=float)
        g = np.zeros(M + 1)
        for A, phi in comps:
            g += A * phi ** k
        g[0] = 1.0
        if M >= 1:
            g[1] += theta1
        return g * var_total
    return gfun


def wiener_predictor(gfun, J):
    """Optimal linear one-step predictor from the last J observations for autocovariance g:
    solve Toeplitz(g[0..J-1]) h = g[1..J].  Returns h (weights on y_t, y_{t-1}, ...) and R^2."""
    from scipy.linalg import solve_toeplitz
    g = np.asarray(gfun(J + 1), dtype=float)
    h = solve_toeplitz(g[:J], g[1:J + 1])
    r2 = float(h @ g[1:J + 1] / g[0])
    return h, r2
