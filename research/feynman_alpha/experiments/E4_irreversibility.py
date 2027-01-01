"""E4 -- Broken detailed balance / entropy production (EP) of the US market at the industry level.

Feynman/stat-mech reading
-------------------------
A stationary Gaussian process is time-reversible ("detailed balance") iff every lagged covariance
C(tau) = E[x_{t+tau} x_t'] is symmetric.  The antisymmetric part A = (K - K')/2 of the *whitened* lag
matrix K = C0^{-1/2} C(1) C0^{-1/2} is the probability current; the entropy production per step is
KL(forward || time-reversed 2-time law) ~= 2 ||A||_F^2 (small-coupling limit).  A perfectly efficient
market with synchronous prices has no predictable lead-lag at all; a market with differential
information speeds has circulating currents (A != 0).  EP is therefore an "efficiency thermometer".

What this script does
---------------------
(a) Rolling EP (diagrams.gaussian_entropy_production; cross-fitted unbiased ||A||^2 = `anti_fro2_xfit`)
    for 12/30/49 VW industries (+ EW49, + size deciles as a staleness benchmark), daily (252-day windows,
    month-end steps, 1927-2026) and weekly (260-week windows, month-end steps; quarterly subsample
    reported), lag 1 and lag 2, plus de-staling controls (Dimson market lag-alignment; MA(1)
    "unsmoothing").  Finite-sample null: balanced random block time-reversal surrogates (TRB) that
    keep C0, every marginal, volatility clustering and the symmetric part of C(tau) but cancel the
    antisymmetric part exactly in expectation (and inside each cross-fit half).  Three alternative
    nulls are evaluated on an annual subsample to show why they are (in)appropriate.
(b) Timing: does trailing EP predict next-month returns of the antisymmetric / full lead-lag
    propagator strategies (monthly window 120 lam 10; daily skip=1 window 1260 lam 1 -> monthly)?
(c) Decade-by-decade EP (non-overlapping decade windows with their own TRB null).

Run:  cd research/feynman_alpha && timeout 1500 python3 experiments/E4_irreversibility.py
Optional env E4_CACHE=<dir> caches the expensive EP stage between runs.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402
import diagrams  # noqa: E402

T0 = time.time()
CACHE = Path(os.environ["E4_CACHE"]) if os.environ.get("E4_CACHE") else None
SEED = 20261230
N_VARIANTS = {"descriptive": 0, "predictive": 0}  # every evaluated EP configuration / strategy / timing test


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def count(k=1, kind="predictive"):
    N_VARIANTS[kind] += k


# =============================================================================================
# 1. Entropy-production machinery
# =============================================================================================
def whiten(X: np.ndarray):
    """Exactly the whitening used inside diagrams.gaussian_entropy_production."""
    X = X[np.isfinite(X).all(1)]
    T, N = X.shape
    X = X - X.mean(0)
    C0 = X.T @ X / T
    w, V = np.linalg.eigh(C0)
    w = np.clip(w, 1e-12, None)
    Wh = V @ np.diag(w ** -0.5) @ V.T
    return X @ Wh


def batched_stats(Zs: np.ndarray, lag: int, want_kl: bool) -> dict:
    """EP statistics for a batch of whitened panels Zs (B, T, N), same formulas as diagrams.*"""
    B, T, N = Zs.shape
    tr = lambda M: np.transpose(M, (0, 2, 1))
    K = tr(Zs[:, lag:]) @ Zs[:, :-lag] / (T - lag)
    A = 0.5 * (K - tr(K))
    S = 0.5 * (K + tr(K))
    out = {"anti_fro2": (A ** 2).sum((1, 2)),
           "anti_ratio": np.sqrt((A ** 2).sum((1, 2))) / np.maximum(np.sqrt((S ** 2).sum((1, 2))), 1e-12)}
    h = T // 2
    Z1, Z2 = Zs[:, :h], Zs[:, h:]
    K1 = tr(Z1[:, lag:]) @ Z1[:, :-lag] / (h - lag)
    K2 = tr(Z2[:, lag:]) @ Z2[:, :-lag] / (T - h - lag)
    A1, A2 = 0.5 * (K1 - tr(K1)), 0.5 * (K2 - tr(K2))
    S1, S2 = 0.5 * (K1 + tr(K1)), 0.5 * (K2 + tr(K2))
    out["anti_fro2_xfit"] = (A1 * A2).sum((1, 2))
    out["sym_fro2_xfit"] = (S1 * S2).sum((1, 2))
    if want_kl:
        I = np.broadcast_to(np.eye(N), (B, N, N))
        Sf = np.concatenate([np.concatenate([I, tr(K)], 2), np.concatenate([K, I], 2)], 1)
        Sb = np.concatenate([np.concatenate([I, K], 2), np.concatenate([tr(K), I], 2)], 1)
        try:
            M = np.linalg.solve(Sb, Sf)
            out["kl_plugin"] = 0.5 * (np.trace(M, axis1=1, axis2=2) - 2 * N)
        except np.linalg.LinAlgError:
            out["kl_plugin"] = np.full(B, np.nan)
    return out


def trb_perms(T: int, L: int, B: int, rng) -> np.ndarray:
    """Balanced random block time-reversal surrogates (row permutations).

    Each cross-fit half [0,T//2) and [T//2,T) is cut into blocks of length L; in each half exactly
    half of the blocks (random) are reversed in time, blocks stay in place.  A reversed block turns
    C(tau) into C(tau)' so the antisymmetric part cancels in expectation (exactly, if A is constant
    within the window) in the full sample AND in each half; C0, marginals, volatility clustering and
    the symmetric part of C(tau) (tau << L) are preserved.  Junction pairs (1 per L) are ~independent.
    """
    h = T // 2
    segs = []
    for a, b in ((0, h), (h, T)):
        segs.append([(s, min(s + L, b)) for s in range(a, b, L)])
    base = np.arange(T)
    P = np.empty((B, T), dtype=np.int64)
    for i in range(B):
        p = base.copy()
        for blocks in segs:
            nb = len(blocks)
            k = nb // 2 + (rng.integers(0, 2) if nb % 2 else 0)
            for r in rng.choice(nb, size=k, replace=False):
                s, e = blocks[r]
                p[s:e] = base[s:e][::-1]
        P[i] = p
    return P


def qss_surrogates(Z: np.ndarray, B: int, rng) -> np.ndarray:
    """Quadrature-sign surrogates: common random Fourier phases + random conjugation per frequency.

    Keeps every auto-periodogram and the full co-spectrum Re S(f) (=> C0 and the symmetric part of the
    circular C(tau) exactly), flips the sign of the quadrature spectrum Im S(f) (=> antisymmetric part
    of C(tau)) at random per frequency.  Gaussianises (destroys volatility clustering)."""
    T, N = Z.shape
    F = np.fft.rfft(Z, axis=0)
    nf = F.shape[0]
    kmax = nf - 1 if T % 2 == 0 else nf  # exclude DC and (even T) Nyquist
    out = np.empty((B, T, N))
    for i in range(B):
        G = F.copy()
        flip = rng.random(kmax - 1) < 0.5
        idx = np.arange(1, kmax)
        G[idx[flip]] = np.conj(G[idx[flip]])
        G[1:kmax] *= np.exp(1j * rng.uniform(0, 2 * np.pi, kmax - 1))[:, None]
        out[i] = np.fft.irfft(G, n=T, axis=0)
    return out


def sps_surrogates(Z: np.ndarray, B: int, rng) -> np.ndarray:
    """Same-phase multivariate phase randomisation (Prichard-Theiler).  Keeps the full cross-spectrum,
    INCLUDING the quadrature part -> preserves the antisymmetric part of C(tau): NOT a null for EP."""
    T, N = Z.shape
    F = np.fft.rfft(Z, axis=0)
    nf = F.shape[0]
    kmax = nf - 1 if T % 2 == 0 else nf
    out = np.empty((B, T, N))
    for i in range(B):
        G = F.copy()
        G[1:kmax] *= np.exp(1j * rng.uniform(0, 2 * np.pi, kmax - 1))[:, None]
        out[i] = np.fft.irfft(G, n=T, axis=0)
    return out


def ics_surrogate(X: np.ndarray, rng) -> np.ndarray:
    """Independent circular shift of each (raw) series: kills ALL cross-dependence incl. C0."""
    T, N = X.shape
    return np.column_stack([np.roll(X[:, j], rng.integers(1, T)) for j in range(N)])


# ---------------------------------------------------------------- de-staling transforms (in-window)
# Both transforms are fitted AND applied separately within each cross-fit half of the window, so the
# two halves stay independent and the cross-fitted EP remains (approximately) unbiased for the
# population EP of the de-staled process.  Two alternatives fail and were rejected after a first pass:
#  * fitting on the whole window forces the window's market-lag covariances to ~0 -> A1 ~ -A2 -> EP<0;
#  * cross-fitting (parameters from the other half) leaves residual = -(other half's noise) -> again A1,A2
#    anti-correlated -> EP biased negative.
# Within-half fitting removes a little genuine structure (shrinkage O(K/T_half)) -> conservative.
def _dimson_one(X: np.ndarray, m: np.ndarray, K: int) -> np.ndarray:
    T = len(m)
    M = np.column_stack([np.ones(T - K), m[K:]] + [m[K - k:T - k] for k in range(1, K + 1)])
    coef, *_ = np.linalg.lstsq(M, X[K:], rcond=None)
    blag = coef[2:]  # (K, N) lag coefficients
    return X[K:] - sum(np.outer(m[K - k:T - k], blag[k - 1]) for k in range(1, K + 1)) + np.outer(m[K:], blag.sum(0))


def dimson_align(X: np.ndarray, m: np.ndarray, K: int = 2) -> np.ndarray:
    """Dimson-style lag alignment on the market: x_j(t) - sum_k b_jk m(t-k) + (sum_k b_jk) m(t), with b_jk the
    slopes of x_j(t) on m(t-1..t-K) (controlling for m(t)).  Moves the delayed market response back to the
    day the market moved, i.e. removes one-factor (market) stale-price / slow-reaction lead-lag."""
    h = len(m) // 2
    return np.vstack([_dimson_one(X[:h], m[:h], K), _dimson_one(X[h:], m[h:], K)])


def _ma1_one(X: np.ndarray, burn: int) -> np.ndarray:
    Xc = X - X.mean(0)
    Y = np.empty_like(Xc)
    for j in range(X.shape[1]):
        x = Xc[:, j]
        rho = min(max(np.corrcoef(x[1:], x[:-1])[0, 1], 0.0), 0.45)
        th = 0.5 * (1 - np.sqrt(1 - 4 * rho / (1 + 2 * rho))) if rho > 0 else 0.0
        Y[:, j] = lfilter([1.0 / (1 - th)], [1.0, th / (1 - th)], x)
    return Y[burn:]


def ma1_unsmooth(X: np.ndarray, burn: int = 5) -> np.ndarray:
    """Getmansky-Lo-Makarov MA(1) unsmoothing per series: x_obs = (1-th) x + th x(-1), th from the own lag-1
    autocorrelation (rho>0, capped at 0.45), inverted recursively; within each half, burn-in rows dropped."""
    h = X.shape[0] // 2
    return np.vstack([_ma1_one(X[:h], burn), _ma1_one(X[h:], burn)])


def clean_window(Xw: np.ndarray, mw: np.ndarray | None = None):
    """Drop rows with no data (e.g. the 1933 bank-holiday week), then keep fully observed columns."""
    keep = np.isfinite(Xw).any(1)
    if mw is not None:
        keep &= np.isfinite(mw)
    Xw = Xw[keep]
    Xw = Xw[:, np.isfinite(Xw).all(0)]
    return Xw, (mw[keep] if mw is not None else None)


# ---------------------------------------------------------------- one window
def ep_window(Xw: np.ndarray, lag: int, B: int, L: int, rng, want_kl: bool) -> dict:
    d = diagrams.gaussian_entropy_production(Xw, lag=lag, crossfit=True)
    rec = {k: d[k] for k in ("kl_plugin", "anti_ratio", "anti_fro2", "anti_fro2_xfit", "sym_fro2_xfit", "T", "N")}
    if not want_kl:
        rec["kl_plugin"] = np.nan  # random-matrix blow-up for N~T/5: meaningless
    if B > 0:
        Z = whiten(Xw)
        P = trb_perms(Z.shape[0], L, B, rng)
        st = batched_stats(Z[P], lag, want_kl)
        for k in ("anti_fro2", "anti_fro2_xfit", "anti_ratio") + (("kl_plugin",) if want_kl else ()):
            rec[f"{k}_null_mean"] = float(np.mean(st[k]))
            rec[f"{k}_null_sd"] = float(np.std(st[k], ddof=1))
    return rec


def window_ends(index: pd.DatetimeIndex, step: str) -> np.ndarray:
    """Integer positions of the last observation of each month ('M') or quarter ('Q')."""
    per = index.to_period(step)
    s = pd.Series(np.arange(len(index)), index=index)
    return s.groupby(per).max().values


def rolling_ep(R: pd.DataFrame, W: int, lag: int, step: str, B: int, L: int, seed: int,
               transform: str | None = None, mkt: pd.Series | None = None) -> pd.DataFrame:
    X = R.values.astype(float)
    idx = R.index
    mv = mkt.reindex(idx).values.astype(float) if mkt is not None else None
    rng = np.random.default_rng(seed)
    rows = []
    for e in window_ends(idx, step):
        if e + 1 < W:
            continue
        Xw, mw = clean_window(X[e + 1 - W:e + 1], mv[e + 1 - W:e + 1] if transform == "dimson" else None)
        if Xw.shape[1] < 5:
            continue
        if transform == "dimson":
            Xw = dimson_align(Xw, mw, K=2)
        elif transform == "unsmooth":
            Xw = ma1_unsmooth(Xw)
        rec = ep_window(Xw, lag, B, L, rng, want_kl=Xw.shape[1] <= 30)
        rec["date"] = idx[e]
        rows.append(rec)
    df = pd.DataFrame(rows).set_index("date")
    N = df["N"]
    df["xfit"] = df["anti_fro2_xfit"]
    df["z"] = (df["anti_fro2_xfit"] - df.get("anti_fro2_xfit_null_mean", 0.0)) / df.get("anti_fro2_xfit_null_sd", np.nan)
    df["bc_plugin"] = df["anti_fro2"] - df.get("anti_fro2_null_mean", np.nan)  # bias-corrected plug-in
    df["pair"] = df["anti_fro2_xfit"] / (N * (N - 1))
    return df


def selfcheck():
    """The batched surrogate code must reproduce diagrams.gaussian_entropy_production exactly."""
    R = core.industries(12, "vw", "d").loc["1975":"1975"].values
    for lag in (1, 2):
        d = diagrams.gaussian_entropy_production(R, lag=lag)
        st = batched_stats(whiten(R)[None], lag, True)
        for k in ("anti_fro2", "anti_fro2_xfit", "sym_fro2_xfit", "kl_plugin", "anti_ratio"):
            assert abs(st[k][0] - d[k]) < 1e-9 * max(1, abs(d[k])), (k, st[k][0], d[k])
    log("selfcheck ok: batched EP == diagrams.gaussian_entropy_production")


# =============================================================================================
# 2. Data panels and EP configurations
# =============================================================================================
def size10(freq: str) -> pd.DataFrame:
    m = core.load("me_vw_d")
    cols = ["Lo 10", "Dec 2", "Dec 3", "Dec 4", "Dec 5", "Dec 6", "Dec 7", "Dec 8", "Dec 9", "Hi 10"]
    m = m[cols].sub(core.factors("d")["RF"].reindex(m.index), axis=0)
    return core.compound(m, "W-FRI") if freq == "w" else m


def panel(univ: str, freq: str) -> pd.DataFrame:
    if univ == "size10":
        return size10(freq)
    w, n = univ[:2], int(univ[2:])
    return core.industries(n, w, freq)


# name -> (universe, freq, lag, transform)
CONFIGS = {}
for _f in ("d", "w"):
    for _u in ("vw12", "vw30", "vw49", "ew49"):
        for _l in (1, 2):
            CONFIGS[f"{_f}_{_u}_l{_l}"] = (_u, _f, _l, None)
    CONFIGS[f"{_f}_size10_l1"] = ("size10", _f, 1, None)
for _u in ("vw12", "vw49", "ew49"):
    CONFIGS[f"d_{_u}_l1_dimson"] = (_u, "d", 1, "dimson")
for _u in ("vw12", "vw49"):
    CONFIGS[f"d_{_u}_l1_unsmooth"] = (_u, "d", 1, "unsmooth")
WIN = {"d": 252, "w": 260}
BLK = {"d": 21, "w": 13}
B_TRB = 50


def compute_rolling():
    out = {}
    if CACHE is not None and (CACHE / "rolling.pkl").exists():
        out = pickle.loads((CACHE / "rolling.pkl").read_bytes())
        out = {k: v for k, v in out.items() if k in CONFIGS}
        log(f"rolling EP: loaded {len(out)} configs from cache")
    mkt = {"d": core.factors("d")["MKT"], "w": core.factors("w")["MKT"]}
    panels = {}
    for i, (name, (u, f, lag, tr)) in enumerate(CONFIGS.items()):
        count(1, "descriptive")
        if name in out:
            continue
        if (u, f) not in panels:
            panels[(u, f)] = panel(u, f)
        out[name] = rolling_ep(panels[(u, f)], WIN[f], lag, "M", B_TRB, BLK[f], SEED + i, tr, mkt[f])
        log(f"rolling EP {name:22s} n_win={len(out[name])}")
    if CACHE is not None:
        CACHE.mkdir(parents=True, exist_ok=True)
        (CACHE / "rolling.pkl").write_bytes(pickle.dumps(out))
    return out


# =============================================================================================
# 3. Alternative nulls on an annual subsample (why TRB)
# =============================================================================================
def compare_nulls(rolling: dict, B: int = 20) -> dict:
    rng = np.random.default_rng(SEED + 777)
    res = {}
    for name in ("d_vw12_l1", "d_vw49_l1", "w_vw12_l1"):
        u, f, lag, _ = CONFIGS[name]
        R = panel(u, f)
        X = R.values.astype(float)
        ends = window_ends(R.index, "M")
        ends = [e for e in ends if e + 1 >= WIN[f]][::12 if f == "d" else 12]
        rows = []
        for e in ends:
            Xw, _ = clean_window(X[e + 1 - WIN[f]:e + 1])
            Z = whiten(Xw)
            dat = batched_stats(Z[None], lag, False)["anti_fro2_xfit"][0]
            trb = batched_stats(Z[trb_perms(len(Z), BLK[f], B, rng)], lag, False)["anti_fro2_xfit"]
            qss = batched_stats(qss_surrogates(Z, B, rng), lag, False)["anti_fro2_xfit"]
            sps = batched_stats(sps_surrogates(Z, B, rng), lag, False)["anti_fro2_xfit"]
            ics = np.array([diagrams.gaussian_entropy_production(ics_surrogate(Xw, rng), lag)["anti_fro2_xfit"]
                            for _ in range(B)])
            rows.append({"date": R.index[e], "data": dat, "trb_m": trb.mean(), "trb_s": trb.std(ddof=1),
                         "qss_m": qss.mean(), "qss_s": qss.std(ddof=1), "sps_m": sps.mean(), "sps_s": sps.std(ddof=1),
                         "ics_m": ics.mean(), "ics_s": ics.std(ddof=1)})
        df = pd.DataFrame(rows).set_index("date")
        summ = {"n_windows": len(df), "data_mean_xfit": df["data"].mean()}
        for k in ("trb", "qss", "sps", "ics"):
            summ[k] = {"null_mean_avg": df[f"{k}_m"].mean(), "null_sd_avg": df[f"{k}_s"].mean(),
                       "corr_nullmean_with_data": float(df[f"{k}_m"].corr(df["data"])),
                       "frac_data_gt_null95": float(((df["data"] - df[f"{k}_m"]) / df[f"{k}_s"] > 1.645).mean())}
        res[name] = summ
        count(4, "descriptive")
        log(f"nulls {name}: data {summ['data_mean_xfit']:.4f} | " + " | ".join(
            f"{k} m={summ[k]['null_mean_avg']:.4f} s={summ[k]['null_sd_avg']:.4f} c={summ[k]['corr_nullmean_with_data']:.2f}"
            for k in ("trb", "qss", "sps", "ics")))
    return res


# =============================================================================================
# 4. Non-overlapping decade windows (precise decade-by-decade thermometer)
# =============================================================================================
DECADE_CFGS = ["d_vw12_l1", "d_vw12_l2", "d_vw30_l1", "d_vw49_l1", "d_vw49_l2", "d_ew49_l1", "d_size10_l1",
               "d_vw12_l1_dimson", "d_vw49_l1_dimson", "d_vw12_l1_unsmooth", "w_vw12_l1", "w_vw12_l2",
               "w_vw49_l1", "w_ew49_l1", "w_size10_l1"]


def compute_decades(B: int = 100) -> dict:
    if CACHE is not None and (CACHE / "decades.pkl").exists():
        log("decade EP: loaded cache")
        count(len(DECADE_CFGS), "descriptive")
        return pickle.loads((CACHE / "decades.pkl").read_bytes())
    rng = np.random.default_rng(SEED + 999)
    mkt = {"d": core.factors("d")["MKT"], "w": core.factors("w")["MKT"]}
    out = {}
    for name in DECADE_CFGS:
        u, f, lag, tr = CONFIGS[name]
        R = panel(u, f)
        rows = {}
        for y in range(1920, 2030, 10):
            sl = slice(f"{max(y, 1926)}-01-01", f"{y + 9}-12-31")
            Xw, mw = clean_window(R.loc[sl].values.astype(float),
                                  mkt[f].reindex(R.loc[sl].index).values.astype(float) if tr == "dimson" else None)
            if tr == "dimson":
                Xw = dimson_align(Xw, mw, K=2)
            elif tr == "unsmooth":
                Xw = ma1_unsmooth(Xw)
            rec = ep_window(Xw, lag, B, BLK[f], rng, want_kl=Xw.shape[1] <= 30)
            rec["z"] = (rec["anti_fro2_xfit"] - rec["anti_fro2_xfit_null_mean"]) / rec["anti_fro2_xfit_null_sd"]
            rows[f"{y}s"] = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in rec.items()}
        out[name] = rows
        count(1, "descriptive")
        log(f"decades {name:20s} " + " ".join(f"{k}:{v['anti_fro2_xfit']:.3f}(z{v['z']:.1f})" for k, v in rows.items()))
    if CACHE is not None:
        CACHE.mkdir(parents=True, exist_ok=True)
        (CACHE / "decades.pkl").write_bytes(pickle.dumps(out))
    return out


# =============================================================================================
# 5. Finite-sample calibration of the estimator (simulated VAR(1) with known antisymmetric current)
# =============================================================================================
def calibrate(reps: int = 200) -> dict:
    rng = np.random.default_rng(SEED + 5)
    res = {}
    for N, T, L in ((12, 252, 21), (49, 252, 21), (12, 260, 13), (49, 260, 13), (12, 2520, 21), (49, 2520, 21)):
        M = np.zeros((N, N))
        for p in range(6):
            M[2 * p, 2 * p + 1], M[2 * p + 1, 2 * p] = 0.15, -0.15
        C0 = np.eye(N)
        for _ in range(300):
            C0 = M @ C0 @ M.T + np.eye(N)
        w, V = np.linalg.eigh(C0)
        Wh = V @ np.diag(w ** -0.5) @ V.T
        K = Wh @ (M @ C0) @ Wh
        true = float(((0.5 * (K - K.T)) ** 2).sum())
        xs, bcs, nulls = [], [], []
        for _ in range(reps if T < 1000 else max(reps // 8, 12)):
            e = rng.standard_normal((T + 50, N))
            X = np.zeros_like(e)
            for s in range(1, T + 50):
                X[s] = M @ X[s - 1] + e[s]
            rec = ep_window(X[50:], 1, 20, L, rng, False)
            xs.append(rec["anti_fro2_xfit"])
            bcs.append(rec["anti_fro2"] - rec["anti_fro2_null_mean"])
            nulls.append(rec["anti_fro2_xfit_null_mean"])
        res[f"N{N}_T{T}"] = {"true_anti_fro2": true, "mean_xfit": float(np.mean(xs)), "sd_xfit": float(np.std(xs)),
                             "attenuation_xfit": float(np.mean(xs) / true), "mean_bc_plugin": float(np.mean(bcs)),
                             "mean_trb_null_of_xfit": float(np.mean(nulls))}
    log("calibration: " + " ".join(f"{k}:x{v['attenuation_xfit']:.2f}" for k, v in res.items()))
    return res


# =============================================================================================
# 6. Lead-lag strategies to be timed (49 VW industries)
# =============================================================================================
def to_month_end(s: pd.Series) -> pd.Series:
    s = s.copy()
    s.index = s.index.to_timestamp(how="end").normalize()
    return s


def monthly_from_daily(pr: pd.Series) -> pd.Series:
    g = (1 + pr).groupby(pr.index.to_period("M"))
    out = g.prod() - 1
    return out[g.size() >= 15]


def compute_strategies() -> dict:
    if CACHE is not None and (CACHE / "strats.pkl").exists():
        log("strategies: loaded cache")
        count(6)
        return pickle.loads((CACHE / "strats.pkl").read_bytes())
    Rm = core.industries(49, "vw", "m")
    Rd = core.industries(49, "vw", "d")
    S = {}
    for part in ("anti", "full"):
        F = diagrams.rolling_propagator_forecast(Rm, window=120, refit=1, lam=10.0, part=part, min_obs=119)
        W = core.cs_rank_weights(F)
        pr = core.portfolio_returns(W, Rm, skip=0)
        S[f"M_{part}"] = {"pr": pr, "W": W, "R": Rm, "freq": "m"}
        count()
        F = diagrams.rolling_propagator_forecast(Rd, window=1260, refit=21, lam=1.0, part=part)
        W = core.cs_rank_weights(F)
        for skip in (0, 1):
            pr = core.portfolio_returns(W, Rd, skip=skip)
            S[f"D{skip}_{part}"] = {"pr": pr, "W": W, "R": Rd, "freq": "d"}
            count()
        log(f"strategies {part} done")
    if CACHE is not None:
        CACHE.mkdir(parents=True, exist_ok=True)
        (CACHE / "strats.pkl").write_bytes(pickle.dumps(S))
    return S


def strategy_table(S: dict) -> dict:
    out = {}
    for k, v in S.items():
        pr, W, R, f = v["pr"], v["W"], v["R"], v["freq"]
        rec = {"full": core.perf(pr, f, W=W, R=R)}
        for a, b, lab in (("1900", "1989-12-31", "design_le1989"), ("1990-01-01", "2026-12-31", "valid_1990_2026"),
                          ("2015-01-01", "2026-12-31", "recent_2015_2026")):
            rec[lab] = core.perf(pr.loc[a:b], f, W=W, R=R)
        out[k] = rec
        log(f"{k:8s} full {core.fmt(rec['full'])}")
        log(f"{'':8s} 1990+ {core.fmt(rec['valid_1990_2026'])}")
        log(f"{'':8s} 2015+ {core.fmt(rec['recent_2015_2026'])}")
    return out


# =============================================================================================
# 7. Timing: does trailing EP predict next-month lead-lag profits?
# =============================================================================================
def ols_nw(y: np.ndarray, X: np.ndarray, lags: int | None = None):
    n = len(y)
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    m = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return m


def spanning_alpha(y: pd.Series, base: pd.Series) -> dict:
    """alpha of y over [base strategy + FF factors (FF5+UMD+STR if available, else FF3+UMD+STR)], monthly."""
    F = core.factors("m")
    df = pd.concat([y.rename("y"), base.rename("base"), F], axis=1, join="inner").dropna(subset=["y", "base", "MKT"])
    cols = ["base", "MKT", "SMB", "HML", "UMD", "STR"]
    if df[["RMW", "CMA"]].notna().mean().min() > 0.95:
        cols += ["RMW", "CMA"]
    df = df.dropna(subset=cols)
    if len(df) < 36:
        return {"alpha_ann": np.nan, "alpha_t": np.nan, "n": len(df)}
    m = ols_nw(df["y"].values, df[cols].values)
    return {"alpha_ann": float(m.params[0] * 12), "alpha_t": float(m.tvalues[0]), "beta_base": float(m.params[1]),
            "n": int(len(df))}


def complete_monthly(x: pd.Series) -> pd.Series:
    """Reindex a PeriodIndex('M') series onto a gap-free monthly range so positional shift(1) == one month."""
    return x.reindex(pd.period_range(x.index.min(), x.index.max(), freq="M"))


def sharpe(x: pd.Series, ppy: int = 12) -> float:
    x = x.dropna()
    return float(x.mean() / x.std() * np.sqrt(ppy)) if len(x) > 12 and x.std() > 0 else np.nan


PERIODS = {"design_le1989": ("1900-01", "1989-12"), "valid_1990_2026": ("1990-01", "2026-12"),
           "recent_2015_2026": ("2015-01", "2026-12"), "full": ("1900-01", "2026-12")}


def past_rank_weight(x: pd.Series, win: int = 120, minp: int = 60) -> pd.Series:
    """w_m = 2 * percentile rank of x_m among x_{m-win+1..m} (past-only); mean ~1, range (0,2]."""
    return 2.0 * x.rolling(win, min_periods=minp).rank(pct=True)


def past_z(x: pd.Series, win: int = 120, minp: int = 60) -> pd.Series:
    mu = x.shift(1).rolling(win, min_periods=minp).mean()
    sd = x.shift(1).rolling(win, min_periods=minp).std()
    return (x - mu) / sd


def timing_analysis(S: dict, ROLL: dict, rv: pd.Series) -> dict:
    # monthly strategy return series (PeriodIndex of realisation month)
    Y = {}
    for k, v in S.items():
        if v["freq"] == "m":
            y = v["pr"].copy()
            y.index = y.index.to_period("M")
        else:
            y = monthly_from_daily(v["pr"])
        Y[k] = y
    # predictors known at the end of formation month (PeriodIndex of formation month)
    P = {"P1_d49_l1_xfit": ROLL["d_vw49_l1"]["xfit"], "P2_d49_l2_xfit": ROLL["d_vw49_l2"]["xfit"],
         "P3_w49_l1_xfit": ROLL["w_vw49_l1"]["xfit"], "P4_d12_l1_xfit": ROLL["d_vw12_l1"]["xfit"],
         "P5_d49_l1_bcplugin": ROLL["d_vw49_l1"]["bc_plugin"], "P6_d49_l1_dimson_xfit": ROLL["d_vw49_l1_dimson"]["xfit"]}
    P = {k: complete_monthly(pd.Series(v.values, index=v.index.to_period("M"))) for k, v in P.items()}
    rvm = complete_monthly(pd.Series(rv.values, index=rv.index.to_period("M")))
    Y = {k: complete_monthly(v) for k, v in Y.items()}
    res = {"regressions": {}, "managed": {}, "controls": {}}
    for sk, y in Y.items():
        res["regressions"][sk], res["managed"][sk] = {}, {}
        ytrail = y.rolling(12, min_periods=12).mean()
        for pk, x in P.items():
            for form in ("level", "past_z"):
                xx = x if form == "level" else past_z(x)
                df = pd.concat([y.rename("y"), xx.shift(1).rename("x")], axis=1).dropna()  # x_{m-1} -> y_m
                rr = {}
                for per, (a, b) in PERIODS.items():
                    d = df.loc[a:b]
                    if len(d) < 36:
                        continue
                    xs = (d["x"] - d["x"].mean()) / d["x"].std()
                    m = ols_nw(d["y"].values, xs.values)
                    rr[per] = {"b_per_sd_ann_pct": float(m.params[1] * 1200), "t": float(m.tvalues[1]), "n": len(d),
                               "corr": float(np.corrcoef(d["x"], d["y"])[0, 1])}
                res["regressions"][sk][f"{pk}|{form}"] = rr
                count()
            # managed version (pre-specified: past 120m percentile rank of the level)
            w = past_rank_weight(x).shift(1)  # weight decided at end of m-1, applied to y_m
            d = pd.concat([y.rename("y"), w.rename("w")], axis=1).dropna()
            man = d["w"] * d["y"]
            mr = {}
            for per, (a, b) in PERIODS.items():
                yy, mm = d["y"].loc[a:b], man.loc[a:b]
                if len(yy) < 36:
                    continue
                mr[per] = {"sharpe_unmanaged": sharpe(yy), "sharpe_managed": sharpe(mm),
                           "spanning": spanning_alpha(to_month_end(mm), to_month_end(yy)), "n": len(yy)}
            res["managed"][sk][pk] = mr
            count()
        # controls for the primary predictor: realized market vol and the strategy's own trailing mean
        x = P["P1_d49_l1_xfit"]
        df = pd.concat([y.rename("y"), x.shift(1).rename("x"), rvm.shift(1).rename("rv"),
                        ytrail.shift(1).rename("ytr")], axis=1).dropna()
        cr = {}
        for per, (a, b) in PERIODS.items():
            d = df.loc[a:b]
            if len(d) < 36:
                continue
            Z = (d[["x", "rv", "ytr"]] - d[["x", "rv", "ytr"]].mean()) / d[["x", "rv", "ytr"]].std()
            m = ols_nw(d["y"].values, Z.values)
            cr[per] = {"t_x": float(m.tvalues[1]), "t_rv": float(m.tvalues[2]), "t_ytrail": float(m.tvalues[3]),
                       "n": len(d)}
        res["controls"][sk] = cr
        count()
    # multiple-testing summary over every timing regression
    summ = {}
    for per in ("design_le1989", "valid_1990_2026", "recent_2015_2026"):
        ts = [rr[per]["t"] for sk in res["regressions"] for rr in res["regressions"][sk].values() if per in rr]
        ts = np.array(ts)
        summ[per] = {"n_tests": int(len(ts)), "n_abs_t_gt_2": int((np.abs(ts) > 2).sum()),
                     "n_abs_t_gt_3": int((np.abs(ts) > 3).sum()), "n_t_gt_2": int((ts > 2).sum()),
                     "expected_abs_t_gt_2_if_null": float(len(ts) * 0.0455)}
    agree = [np.sign(rr["design_le1989"]["t"]) == np.sign(rr["valid_1990_2026"]["t"])
             for sk in res["regressions"] for rr in res["regressions"][sk].values()
             if "design_le1989" in rr and "valid_1990_2026" in rr]
    summ["frac_sign_agree_design_vs_valid"] = float(np.mean(agree))
    tradeable = [(sk, pk, rr["design_le1989"]["t"], rr["valid_1990_2026"]["t"]) for sk in ("M_anti", "M_full", "D1_anti", "D1_full")
                 for pk, rr in res["regressions"][sk].items() if "design_le1989" in rr and "valid_1990_2026" in rr]
    summ["tradeable_design_t_gt_2_and_valid_t_gt_2"] = [f"{a}|{b}" for a, b, t1, t2 in tradeable if t1 > 2 and t2 > 2]
    res["summary"] = summ
    log(f"timing summary: {summ}")
    return res, Y, P


def ep_gate_analysis(S: dict, Y: dict, ROLL: dict, cost_bp: float = 5.0) -> dict:
    """Pre-specified slow 'efficiency gate': hold the lead-lag strategy in month m+1 only if the trailing 120-month
    mean of the daily VW12 cross-fitted EP (windows ending <= m) exceeds 1.645 * mean(TRB null sd)/sqrt(10)
    (~10 independent annual windows), i.e. the market is measurably irreversible.  Net returns charge cost_bp
    one-way on turnover (monthly strategies: monthly weights; daily: sum of daily turnover in the month)."""
    df = ROLL["d_vw12_l1"]
    mu = df["xfit"].rolling(120, min_periods=60).mean()
    thr = 1.645 * df["anti_fro2_xfit_null_sd"].rolling(120, min_periods=60).mean() / np.sqrt(10)
    gate = (mu > thr).astype(float).where(mu.notna())
    gate = complete_monthly(pd.Series(gate.values, index=gate.index.to_period("M")))
    out = {}
    for sk in ("M_anti", "M_full", "D1_anti", "D1_full"):
        v = S[sk]
        to = core.turnover(v["W"].reindex(v["R"].index), v["R"])
        to = to[v["W"].reindex(v["R"].index).notna().any(axis=1)]
        if v["freq"] == "m":
            tom = pd.Series(to.values, index=to.index.to_period("M")).shift(1)  # formed m-1, paid when realised in m
        else:
            tom = to.groupby(to.index.to_period("M")).sum()  # daily trades within month m (approx.)
        y = Y[sk]
        d = pd.concat([y.rename("y"), complete_monthly(tom).rename("to"), gate.shift(1).rename("g")], axis=1).dropna()
        net = d["y"] - cost_bp * 1e-4 * d["to"]
        g_gross = d["g"] * d["y"]
        g_net = d["g"] * net
        rec = {}
        for per, (a, b) in PERIODS.items():
            dd = d.loc[a:b]
            if len(dd) < 36:
                continue
            rec[per] = {"frac_gate_on": float(dd["g"].mean()), "sharpe_gross": sharpe(dd["y"]),
                        "sharpe_net": sharpe(net.loc[a:b]), "gated_sharpe_gross": sharpe(g_gross.loc[a:b]),
                        "gated_sharpe_net": sharpe(g_net.loc[a:b]), "mean_net_ann_pct": float(net.loc[a:b].mean() * 1200),
                        "gated_mean_net_ann_pct": float(g_net.loc[a:b].mean() * 1200),
                        "gated_spanning_gross": (spanning_alpha(to_month_end(g_gross.loc[a:b]), to_month_end(dd["y"]))
                                                 if 0.05 < dd["g"].mean() < 0.95 else None)}  # degenerate if gate constant
        out[sk] = rec
        count()
        log(f"gate {sk:8s} " + " ".join(f"{per}: on={r['frac_gate_on']:.2f} SRnet {r['sharpe_net']:.2f}->{r['gated_sharpe_net']:.2f}"
                                       for per, r in rec.items()))
    first_off = gate[gate == 0]
    out["gate_first_off_month"] = str(first_off.index[0]) if len(first_off) else None
    out["gate_last_on_month"] = str(gate[gate == 1].index[-1]) if (gate == 1).any() else None
    return out


def timing_placebo(Y: dict, P: dict, nperm: int = 500) -> dict:
    """Permutation placebo for the primary predictor: shuffle predictor months -> null distribution of the
    validation-period simple-OLS slope t and of managed-minus-unmanaged Sharpe."""
    rng = np.random.default_rng(SEED + 31)
    out = {}
    x0 = P["P1_d49_l1_xfit"]
    for sk, y in Y.items():
        def stats(x):
            df = pd.concat([y.rename("y"), x.shift(1).rename("x"), past_rank_weight(x).shift(1).rename("w")],
                           axis=1).dropna().loc["1990-01":"2026-12"]
            xc = df["x"] - df["x"].mean()
            yc = df["y"] - df["y"].mean()
            b = (xc * yc).sum() / (xc ** 2).sum()
            resid = yc - b * xc
            se = np.sqrt((resid ** 2).sum() / (len(df) - 2) / (xc ** 2).sum())
            return b / se, sharpe(df["w"] * df["y"]) - sharpe(df["y"])
        t0, d0 = stats(x0)
        ts, ds = [], []
        for _ in range(nperm):
            xp = pd.Series(rng.permutation(x0.values), index=x0.index)
            t, dsh = stats(xp)
            ts.append(t)
            ds.append(dsh)
        ts, ds = np.array(ts), np.array(ds)
        out[sk] = {"actual_t_valid": float(t0), "perm_t_sd": float(ts.std()), "p_two_sided_t": float((np.abs(ts) >= abs(t0)).mean()),
                   "actual_dSharpe_valid": float(d0), "perm_dSharpe_mean": float(ds.mean()), "perm_dSharpe_sd": float(ds.std()),
                   "p_dSharpe": float((ds >= d0).mean())}
    count()
    return out


def portfolio_placebo() -> dict:
    """Random signal through the identical portfolio pipeline (monthly 49 VW): Sharpe should be ~0."""
    rng = np.random.default_rng(SEED + 47)
    Rm = core.industries(49, "vw", "m")
    srs = []
    for _ in range(20):
        Sg = pd.DataFrame(rng.standard_normal(Rm.shape), index=Rm.index, columns=Rm.columns).where(Rm.notna())
        W = core.cs_rank_weights(Sg)
        srs.append(core.perf(core.portfolio_returns(W, Rm, 0).loc["1936":], "m", alpha=False)["sharpe"])
    # also: anti signal with one extra month of delay (should weaken, not strengthen)
    count()
    return {"random_signal_sharpe_mean": float(np.mean(srs)), "random_signal_sharpe_sd": float(np.std(srs)),
            "n_draws": len(srs)}


# =============================================================================================
# 8. Summaries: eras, decades, survival ratios, significance, correlations
# =============================================================================================
ERAS = [("1927", "1962"), ("1963", "1989"), ("1990", "2004"), ("2005", "2014"), ("2015", "2026")]


def nonoverlap(df: pd.DataFrame, f: str) -> pd.DataFrame:
    return df.iloc[::12] if f == "d" else df.iloc[::60]


def era_table(ROLL: dict) -> dict:
    out = {}
    for name, df in ROLL.items():
        f = CONFIGS[name][1]
        rec = {}
        for a, b in ERAS:
            d = df.loc[a:b]
            dn = nonoverlap(d, f)
            rec[f"{a}-{b}"] = {"xfit": float(d["xfit"].mean()),
                               "xfit_se": float(dn["xfit"].std(ddof=1) / np.sqrt(len(dn))) if len(dn) > 2 else np.nan,
                               "bc_plugin": float(d["bc_plugin"].mean()), "z_mean": float(d["z"].mean()),
                               "frac_sig5": float((d["z"] > 1.645).mean()), "N_mean": float(d["N"].mean()),
                               "anti_ratio": float(d["anti_ratio"].mean()),
                               "sym_xfit": float(d["sym_fro2_xfit"].mean()), "n_win": int(len(d))}
        dec = {}
        for y, d in df.groupby((df.index.year // 10) * 10):
            dec[f"{y}s"] = {"xfit": float(d["xfit"].mean()), "z_mean": float(d["z"].mean()),
                            "frac_sig5": float((d["z"] > 1.645).mean()), "sym_xfit": float(d["sym_fro2_xfit"].mean())}
        out[name] = {"eras": rec, "decades": dec,
                     "trb_null_mean_of_xfit_avg": float(df["anti_fro2_xfit_null_mean"].mean()),
                     "trb_null_sd_of_xfit_avg": float(df["anti_fro2_xfit_null_sd"].mean())}
    return out


def survival(DEC: dict, CAL: dict) -> dict:
    """Ratios of decade-window EP (T~2500 daily / ~520 weekly: attenuation small) between treatments."""
    pairs = {"weekly_over_daily_vw12": ("w_vw12_l1", "d_vw12_l1"), "weekly_over_daily_vw49": ("w_vw49_l1", "d_vw49_l1"),
             "weekly_over_daily_size10": ("w_size10_l1", "d_size10_l1"),
             "vw49_over_vw12_daily": ("d_vw49_l1", "d_vw12_l1"), "ew49_over_vw49_daily": ("d_ew49_l1", "d_vw49_l1"),
             "dimson_over_raw_vw12": ("d_vw12_l1_dimson", "d_vw12_l1"), "dimson_over_raw_vw49": ("d_vw49_l1_dimson", "d_vw49_l1"),
             "unsmooth_over_raw_vw12": ("d_vw12_l1_unsmooth", "d_vw12_l1"),
             "lag2_over_lag1_vw12_daily": ("d_vw12_l2", "d_vw12_l1"), "lag2_over_lag1_vw49_daily": ("d_vw49_l2", "d_vw49_l1"),
             "lag2_over_lag1_vw12_weekly": ("w_vw12_l2", "w_vw12_l1")}
    out = {}
    for k, (a, b) in pairs.items():
        ra, rb = DEC[a], DEC[b]
        rec = {}
        for grp, decs in (("1930s-1980s", ["1930s", "1940s", "1950s", "1960s", "1970s", "1980s"]),
                          ("1990s", ["1990s"]), ("2000s-2020s", ["2000s", "2010s", "2020s"])):
            num = np.mean([ra[d]["anti_fro2_xfit"] for d in decs])
            den = np.mean([rb[d]["anti_fro2_xfit"] for d in decs])
            rec[grp] = {"num": float(num), "den": float(den), "ratio": float(num / den) if den > 0 else np.nan}
        out[k] = rec
    out["staleness_benchmark_weekly_over_daily"] = 1 / 25
    return out


def correlations(ROLL: dict, rv: pd.Series) -> dict:
    out = {}
    v = core.vix().resample("ME").last()
    v.index = v.index.to_period("M")
    rvm = pd.Series(rv.values, index=rv.index.to_period("M"))
    for name in ("d_vw12_l1", "d_vw49_l1", "w_vw12_l1"):
        x = ROLL[name]["xfit"]
        x = pd.Series(x.values, index=x.index.to_period("M"))
        d = pd.concat([x.rename("x"), rvm.rename("rv"), v.rename("vix")], axis=1)
        out[name] = {"corr_rv_full": float(d[["x", "rv"]].dropna().corr().iloc[0, 1]),
                     "corr_rv_1990": float(d.loc["1990":, ["x", "rv"]].dropna().corr().iloc[0, 1]),
                     "corr_vix_1990": float(d.loc["1990":, ["x", "vix"]].dropna().corr().iloc[0, 1]),
                     "corr_rv_detrended": float(d[["x", "rv"]].dropna().diff(12).corr().iloc[0, 1])}
    return out


def trend_fit(DEC: dict) -> dict:
    """Log-linear decline of decade-window EP (decades with EP>0 only) -> e-folding time in years."""
    out = {}
    for name in ("d_vw12_l1", "d_vw49_l1", "w_vw12_l1", "w_vw49_l1", "d_size10_l1"):
        yrs, vals = [], []
        for k, r in DEC[name].items():
            y = int(k[:4]) + 5
            if y < 1930:
                continue
            yrs.append(y)
            vals.append(r["anti_fro2_xfit"])
        yrs, vals = np.array(yrs), np.array(vals)
        pos = vals > 0
        rec = {"decade_mid": yrs.tolist(), "ep": vals.tolist()}
        for lab, sel in (("1930_2026", pos), ("1960_2026", pos & (yrs >= 1960))):
            if sel.sum() >= 3:
                b = np.polyfit(yrs[sel], np.log(vals[sel]), 1)
                rec[f"slope_log_per_decade_{lab}"] = float(b[0] * 10)
                rec[f"efold_years_{lab}"] = float(-1 / b[0]) if b[0] < 0 else np.nan
        out[name] = rec
    return out


# =============================================================================================
# 9. Figure
# =============================================================================================
CRISES = {"1929-10-29": "1929 crash", "1933-03-06": "bank holiday", "1937-10-19": "1937", "1962-05-28": "1962 flash",
          "1974-10-01": "1973-74", "1987-10-19": "1987", "1998-08-31": "LTCM", "2000-03-10": "dot-com",
          "2008-09-15": "Lehman", "2010-05-06": "flash crash", "2020-03-16": "COVID", "2025-04-04": "2025 tariffs"}
MICRO = {"1975-05-01": "May Day (comm.)", "1997-06-02": "1/16 ticks", "2001-04-09": "decimal", "2007-07-09": "Reg NMS"}


def make_figure(ROLL: dict, DEC: dict, path: Path):
    """Static PNG.  Palette (validated with the dataviz skill's validator, --pairs all, light surface):
    VW12 #257de0 / size deciles #f47230 / VW49 #00b894 (+ EW49 in neutral gray as context);
    de-staling panel: raw #257de0 / Dimson #008a17 / MA(1) #ec4647 (+ lag 2 gray)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, GRID, GRAY = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
    BLUE, ORANGE, AQUA, GREEN, RED = "#257de0", "#f47230", "#00b894", "#008a17", "#ec4647"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    floor = 3e-3
    fig, axes = plt.subplots(5, 1, figsize=(12, 17.5), sharex=True,
                             gridspec_kw={"height_ratios": [1.25, 1, 1, 1, 0.85]})

    def style(ax, log=True):
        if log:
            ax.set_yscale("log")
            ax.set_ylim(floor * 0.8, 0.45)
            ax.axhline(floor, color=INK2, lw=0.8, ls=(0, (4, 3)))
        ax.grid(axis="y", color=GRID, lw=0.6, which="major")
        for d in CRISES:
            ax.axvline(pd.Timestamp(d), color=GRAY, lw=0.6, alpha=0.45, zorder=0)
        for d in MICRO:
            ax.axvline(pd.Timestamp(d), color=INK2, lw=0.9, ls=":", alpha=0.8, zorder=0)

    def smooth(name, k=60):
        return ROLL[name]["xfit"].rolling(k, min_periods=int(k * 0.6)).mean().clip(lower=floor)

    # A: decade windows (the 100-year thermometer)
    ax = axes[0]
    style(ax)
    ends = []
    for name, lab, c in (("d_vw12_l1", "12 VW industries", BLUE), ("d_size10_l1", "10 size deciles", ORANGE),
                         ("d_vw49_l1", "49 VW industries", AQUA)):
        xs, ys, sd, sig = [], [], [], []
        for k, v in DEC[name].items():
            y0 = max(int(k[:4]), 1926)
            y1 = min(int(k[:4]) + 9, 2026)
            xs.append(pd.Timestamp(f"{y0}-01-01") + (pd.Timestamp(f"{y1}-12-31") - pd.Timestamp(f"{y0}-01-01")) / 2)
            ys.append(max(v["anti_fro2_xfit"], floor))
            sd.append(v["anti_fro2_xfit_null_sd"])
            sig.append(v["z"] > 1.96)
        xs, ys, sd, sig = np.array(xs), np.array(ys), np.array(sd), np.array(sig)
        ax.plot(xs, ys, color=c, lw=1.6, zorder=3)
        lo = np.minimum(sd, ys - floor * 0.999)
        ax.errorbar(xs, ys, yerr=[lo, sd], fmt="none", ecolor=c, elinewidth=1.0, capsize=2.5, zorder=3)
        ax.scatter(xs[sig], ys[sig], s=42, color=c, edgecolor="white", linewidth=1.2, zorder=4, label=lab)
        ax.scatter(xs[~sig], ys[~sig], s=42, facecolor="white", edgecolor=c, linewidth=1.6, zorder=4)
        ends.append([np.log10(ys[-1]), lab, xs[-1]])
    ends.sort(key=lambda e: e[0])
    for i in range(1, len(ends)):  # nudge end labels at least 0.13 decades apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.13)
    for ly, lab, lx in ends:
        ax.text(lx + pd.Timedelta(days=500), 10 ** ly, lab, color=INK, fontsize=8, va="center")
    ax.set_ylim(floor * 0.8, 1.2)
    ax.set_ylabel("EP proxy  ||A||$_F^2$  (cross-fit)\nEP $\\approx$ 2||A||$^2$ nats / step")
    ax.set_title("A. A 100-year efficiency thermometer: daily lag-1 entropy production, non-overlapping decade windows")
    ax.legend(loc="upper left", fontsize=8, ncol=3, title="filled: significant vs TRB null (z>1.96); hollow: consistent "
              "with time-reversal symmetry; bars: +/-1 null sd", title_fontsize=7.5, alignment="left")

    # B: rolling daily
    ax = axes[1]
    style(ax)
    for name, lab, c, lw in (("d_vw12_l1", "VW12", BLUE, 1.6), ("d_size10_l1", "size deciles", ORANGE, 1.6),
                             ("d_vw49_l1", "VW49", AQUA, 1.6), ("d_ew49_l1", "EW49 (context)", GRAY, 1.1)):
        ax.plot(ROLL[name].index, smooth(name), color=c, lw=lw, label=lab)
    ax.set_ylabel("||A||$_F^2$, 5-yr mean of\n252-day windows")
    ax.set_title("B. Daily lag-1, rolling 252-day windows (month-end steps), 5-year trailing mean")
    ax.legend(loc="upper right", fontsize=8, ncol=4)

    # C: weekly
    ax = axes[2]
    style(ax)
    for name, lab, c, lw in (("w_vw12_l1", "VW12", BLUE, 1.6), ("w_size10_l1", "size deciles", ORANGE, 1.6),
                             ("w_vw49_l1", "VW49", AQUA, 1.6), ("w_ew49_l1", "EW49 (context)", GRAY, 1.1)):
        ax.plot(ROLL[name].index, smooth(name), color=c, lw=lw, label=lab)
    ax.set_ylabel("||A||$_F^2$, 5-yr mean of\n260-week windows")
    ax.set_title("C. Weekly lag-1 (pure 1-day stale-price lead-lag would shrink ~25x vs daily)")
    ax.legend(loc="upper right", fontsize=8, ncol=4)

    # D: de-staling controls for VW12
    ax = axes[3]
    style(ax)
    for name, lab, c, lw in (("d_vw12_l1", "VW12 raw", BLUE, 1.6), ("d_vw12_l1_dimson", "Dimson market lag-aligned", GREEN, 1.6),
                             ("d_vw12_l1_unsmooth", "MA(1)-unsmoothed", RED, 1.6), ("d_vw12_l2", "lag 2 (context)", GRAY, 1.1)):
        ax.plot(ROLL[name].index, smooth(name), color=c, lw=lw, label=lab)
    ax.set_ylabel("||A||$_F^2$, 5-yr mean")
    ax.set_title("D. De-staling controls, 12 VW industries daily (transforms fitted within each cross-fit half)")
    ax.legend(loc="upper right", fontsize=8, ncol=4)

    # E: z-scores
    ax = axes[4]
    style(ax, log=False)
    for name, lab, c in (("d_vw12_l1", "VW12 daily", BLUE), ("d_size10_l1", "size deciles daily", ORANGE),
                         ("d_vw49_l1", "VW49 daily", AQUA)):
        ax.plot(ROLL[name].index, ROLL[name]["z"].rolling(12, min_periods=6).mean(), color=c, lw=1.3, label=lab)
    ax.axhline(1.645, color=INK2, lw=0.8, ls=(0, (4, 3)))
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_ylabel("z vs TRB null\n(12-month mean)")
    ax.set_title("E. Significance of each 252-day window vs balanced block time-reversal surrogates (dashed: z = 1.645)")
    ax.set_ylim(-2.6, 10.5)
    ax.legend(loc="upper left", fontsize=8, ncol=3, bbox_to_anchor=(0.0, 0.80))
    for d, lab in CRISES.items():
        ax.text(pd.Timestamp(d), 10.4, lab, rotation=90, fontsize=6.5, va="top", ha="right", color=INK2)
    for d, lab in MICRO.items():
        ax.text(pd.Timestamp(d), -2.5, " " + lab, rotation=90, fontsize=6.5, va="bottom", ha="right", color=INK2)
    ax.set_xlim(pd.Timestamp("1926-01-01"), pd.Timestamp("2033-06-01"))
    fig.text(0.01, 0.003, "Gray hairlines: crises; dotted: microstructure events (both labelled in E). Dashed line in A-D: "
             "plotting floor (values <= floor, incl. negative cross-fit estimates, drawn on it).\nEstimator: "
             "diagrams.gaussian_entropy_production (whitened lag-1 matrix K, A=(K-K')/2, cross-fitted ||A||^2).",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.014, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def decade_corr(DEC: dict, CO: dict) -> dict:
    """Across decades (1930s-2020s): Spearman corr of decade-window EP with each strategy's decade Sharpe."""
    out = {}
    for ep_name in ("d_vw12_l1", "d_vw49_l1", "d_size10_l1"):
        out[ep_name] = {}
        for sk, sh in CO.items():
            ks = [k for k in sh if k in DEC[ep_name] and np.isfinite(sh[k]) and k != "1920s"]
            if len(ks) >= 6:
                a = pd.Series([DEC[ep_name][k]["anti_fro2_xfit"] for k in ks])
                b = pd.Series([sh[k] for k in ks])
                out[ep_name][sk] = {"spearman": float(a.corr(b, method="spearman")), "n_decades": len(ks)}
    return out


# =============================================================================================
# 10. Main
# =============================================================================================
def rnd(x, k=5):
    if isinstance(x, dict):
        return {kk: rnd(v, k) for kk, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v, k) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), k)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def series_json(ROLL: dict) -> dict:
    out = {}
    keep = ["N", "T", "anti_fro2_xfit", "anti_fro2", "anti_fro2_null_mean", "anti_fro2_xfit_null_mean",
            "anti_fro2_xfit_null_sd", "z", "kl_plugin", "kl_plugin_null_mean", "anti_ratio", "sym_fro2_xfit"]
    for name, df in ROLL.items():
        d = df if CONFIGS[name][1] == "d" else df[df.index.month.isin([3, 6, 9, 12])]  # weekly: quarterly steps
        d = d[[c for c in keep if c in d.columns]]
        out[name] = {"dates": [str(x.date()) for x in d.index]}
        for c in d.columns:
            out[name][c] = [None if not np.isfinite(v) else round(float(v), 5) for v in d[c].values]
    return out


def destale_validation(reps: int = 200) -> dict:
    """Synthetic one-factor market with heterogeneous stale prices (theta_j in [0,0.4]): raw EP must be >0,
    de-staled EP ~0; with synchronous prices all three must be ~0 (no bias from the transforms)."""
    rng = np.random.default_rng(SEED + 11)
    T, N = 252, 12
    theta = np.linspace(0, 0.4, N)
    beta = rng.uniform(0.7, 1.3, N)
    res = {k: [] for k in ("stale_raw", "stale_dimson", "stale_unsmooth", "sync_raw", "sync_dimson", "sync_unsmooth")}
    ep = lambda X: diagrams.gaussian_entropy_production(X, 1)["anti_fro2_xfit"]
    for _ in range(reps):
        m = rng.standard_normal(T + 1)
        true = m[:, None] * beta + 0.8 * rng.standard_normal((T + 1, N))
        for lab, obs in (("stale", (1 - theta) * true[1:] + theta * true[:-1]), ("sync", true[1:])):
            res[f"{lab}_raw"].append(ep(obs))
            res[f"{lab}_dimson"].append(ep(dimson_align(obs, obs.mean(1), 2)))
            res[f"{lab}_unsmooth"].append(ep(ma1_unsmooth(obs)))
    out = {k: {"mean": float(np.mean(v)), "se": float(np.std(v) / np.sqrt(len(v)))} for k, v in res.items()}
    log("de-staling validation: " + " ".join(f"{k}={v['mean']:+.4f}" for k, v in out.items()))
    return out


if __name__ == "__main__":
    selfcheck()
    CAL = calibrate()
    CAL["destale_validation"] = destale_validation()
    ROLL = compute_rolling()
    ERA = era_table(ROLL)
    for _n in ROLL:
        _e = ERA[_n]["eras"]
        log(f"{_n:20s} " + " ".join(f"{k}:{v['xfit']:.3f}({v['z_mean']:.1f})" for k, v in _e.items())
            + f" | TRB null mean {ERA[_n]['trb_null_mean_of_xfit_avg']:.4f} sd {ERA[_n]['trb_null_sd_of_xfit_avg']:.4f}")
    NULLS = compare_nulls(ROLL)
    DEC = compute_decades()
    SURV = survival(DEC, CAL)
    for _k, _v in SURV.items():
        if isinstance(_v, dict):
            log(f"survival {_k:28s} " + " ".join(f"{g}: {r['ratio']:.2f} ({r['num']:.3f}/{r['den']:.3f})" for g, r in _v.items()))
    TREND = trend_fit(DEC)
    for _k, _v in TREND.items():
        log(f"trend {_k}: " + ", ".join(f"{kk}={vv:.3g}" for kk, vv in _v.items() if not isinstance(vv, list)))
    mk = core.factors("d")["MKT"]
    RV = (mk.rolling(252, min_periods=200).std() * np.sqrt(252)).groupby(mk.index.to_period("M")).last()
    RV.index = RV.index.to_timestamp(how="end").normalize()
    CORR = correlations(ROLL, RV)
    log("corr EP vs vol: " + str({k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in CORR.items()}))
    make_figure(ROLL, DEC, core.RESULTS / "fig_E4_entropy_production.png")
    log("figure written")

    # ---------------- (b) timing
    S = compute_strategies()
    STAB = strategy_table(S)
    TIM, Y, P = timing_analysis(S, ROLL, RV)
    for sk in TIM["regressions"]:
        for pk, rr in TIM["regressions"][sk].items():
            if pk.startswith("P1") or pk.startswith("P3"):
                log(f"timing {sk:8s} {pk:28s} " + " ".join(f"{per}: b={r['b_per_sd_ann_pct']:.2f}%/yr t={r['t']:.2f}" for per, r in rr.items()))
        for pk, mr in TIM["managed"][sk].items():
            if pk.startswith("P1") or pk.startswith("P3"):
                log(f"managed {sk:8s} {pk:24s} " + " ".join(
                    f"{per}: SR {r['sharpe_unmanaged']:.2f}->{r['sharpe_managed']:.2f} (a_t={r['spanning']['alpha_t']:.2f})" for per, r in mr.items()))
        log(f"controls {sk}: " + str({k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in TIM['controls'][sk].items()}))
    GATE = ep_gate_analysis(S, Y, ROLL)
    log(f"gate first off {GATE['gate_first_off_month']}, last on {GATE['gate_last_on_month']}")
    PLAC_T = timing_placebo(Y, P)
    log("timing placebo: " + str({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in PLAC_T.items()}))
    PLAC_P = portfolio_placebo()
    log("portfolio placebo: " + str(PLAC_P))

    # decade co-movement of EP and lead-lag profits (descriptive)
    CO = {}
    for sk, y in Y.items():
        yd = y.groupby((y.index.year // 10) * 10).apply(lambda v: v.mean() / v.std() * np.sqrt(12) if len(v) > 24 else np.nan)
        CO[sk] = {f"{int(k)}s": float(v) for k, v in yd.items()}
    log("decade Sharpe of strategies: " + str({k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in CO.items()}))
    DCORR = decade_corr(DEC, CO)
    log("decade corr(EP, strategy Sharpe): " + str({k: {kk: round(vv["spearman"], 2) for kk, vv in v.items()} for k, v in DCORR.items()}))

    out = {"experiment": "E4_irreversibility", "n_variants_tried": N_VARIANTS,
           "settings": {"daily_window": 252, "weekly_window": 260, "step": "month-end (weekly series reported quarterly)",
                        "trb_block": BLK, "trb_surrogates_per_window": B_TRB, "decade_surrogates": 100,
                        "estimator": "diagrams.gaussian_entropy_production (anti_fro2_xfit = cross-fitted ||A||_F^2; EP~2||A||^2 nats/step)",
                        "strategies": "49 VW industries; monthly window=120 refit=1 lam=10 min_obs=119; daily window=1260 refit=21 lam=1; cs_rank_weights",
                        "managed_rule": "w_m = 2 * pct-rank of predictor among its trailing 120 monthly values (past-only), applied to month m+1"},
           "calibration_var1": CAL, "eras": ERA, "decade_windows": DEC, "survival_ratios": SURV, "trend": TREND,
           "null_comparison": NULLS, "corr_with_vol": CORR, "strategies": STAB, "timing": TIM, "ep_gate": GATE,
           "placebo": {"timing_permutation": PLAC_T, "portfolio_random_signal": PLAC_P},
           "decade_sharpe_of_strategies": CO, "decade_corr_ep_vs_strategy_sharpe": DCORR, "series": series_json(ROLL)}
    core.save_json(rnd(out), "E4_irreversibility")
    log(f"saved results/E4_irreversibility.json; n_variants_tried={N_VARIANTS}")
