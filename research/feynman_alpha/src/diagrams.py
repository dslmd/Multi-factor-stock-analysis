"""Diagrammatic building blocks: propagators, Dyson resummation, vertices, irreversibility.

All estimators are strictly *past-only*: a model refit at date t uses data with index < t
(for the propagator, pairs (x_s, y_{s+1}) with s+1 <= t-1 ... i.e. the target is observed by t).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- propagators
def lagged_moments(X: np.ndarray, lag: int = 1):
    """C0 = E[x x'], C1 = E[x_{t+lag} x_t'] on a (T x N) array with NaNs -> 0 after demeaning."""
    Xc = X - np.nanmean(X, axis=0)
    Xc = np.nan_to_num(Xc)
    T = Xc.shape[0]
    C0 = Xc.T @ Xc / T
    C1 = Xc[lag:].T @ Xc[:-lag] / (T - lag)
    return C0, C1


def ridge_propagator(X: np.ndarray, Y: np.ndarray, lam: float) -> np.ndarray:
    """Solve Y ~ X G' (rows = time).  Returns G (N_y x N_x) with ridge penalty lam * tr(C0)/N."""
    X = np.nan_to_num(X)
    Y = np.nan_to_num(Y)
    T, N = X.shape
    XtX = X.T @ X / T
    pen = lam * np.trace(XtX) / N
    G = np.linalg.solve(XtX + pen * np.eye(N), X.T @ Y / T).T
    return G


def rolling_propagator_forecast(R: pd.DataFrame, window: int = 1260, refit: int = 21, lam: float = 1.0,
                                lag: int = 1, part: str = "full", min_obs: int = 500,
                                standardize: bool = True, inputs: pd.DataFrame | None = None) -> pd.DataFrame:
    """Forecast f_t = G x_t where G is the lag-`lag` propagator estimated on the trailing window.

    part: 'full' | 'diag' | 'offdiag' | 'sym' | 'anti'
    inputs: optional input panel x_t (default: R itself, i.e. past returns).
    The model refit at position i uses pairs (x_s, r_{s+lag}) with s+lag < i  -> no look-ahead.
    """
    Xp = (R if inputs is None else inputs).reindex(R.index)
    cols = R.columns
    Rv = R.values.astype(float)
    Xv = Xp.values.astype(float)
    T, N = Rv.shape
    out = np.full((T, N), np.nan)
    for i in range(max(min_obs + lag, 1), T, refit):
        lo = max(0, i - window)
        Xw = Xv[lo:i - lag]
        Yw = Rv[lo + lag:i]
        ok_cols = (np.isfinite(Xw).mean(0) > 0.9) & (np.isfinite(Yw).mean(0) > 0.9)
        if ok_cols.sum() < 5 or Xw.shape[0] < min_obs:
            continue
        Xw = Xw[:, ok_cols]
        Yw = Yw[:, ok_cols]
        mu_x = np.nanmean(Xw, 0)
        sd_x = np.nanstd(Xw, 0) if standardize else np.ones(ok_cols.sum())
        mu_y = np.nanmean(Yw, 0)
        sd_y = np.nanstd(Yw, 0) if standardize else np.ones(ok_cols.sum())
        Zx = (Xw - mu_x) / sd_x
        Zy = (Yw - mu_y) / sd_y
        G = ridge_propagator(Zx, Zy, lam)
        G = select_part(G, part)
        j = min(T, i + refit)
        Xa = (Xv[i:j][:, ok_cols] - mu_x) / sd_x
        F = np.nan_to_num(Xa) @ G.T  # forecast in standardized units
        F = F * sd_y  # back to return units (cross-sectional demeaning removes mu)
        blk = np.full((j - i, N), np.nan)
        blk[:, ok_cols] = F
        blk[~np.isfinite(Xv[i:j])] = np.nan
        out[i:j] = blk
    return pd.DataFrame(out, index=R.index, columns=cols)


def select_part(G: np.ndarray, part: str) -> np.ndarray:
    if part == "full":
        return G
    if part == "diag":
        return np.diag(np.diag(G))
    if part == "offdiag":
        return G - np.diag(np.diag(G))
    if part == "sym":
        return 0.5 * (G + G.T)
    if part == "anti":
        return 0.5 * (G - G.T)
    raise ValueError(part)


# ----------------------------------------------------------------------------- Dyson resummation
def dyson(A: np.ndarray, lam: float, order: int | None = None) -> np.ndarray:
    """Sum_{n>=1}^{order} (lam A)^n ; order=None -> full resummation (I - lam A)^{-1} - I.
    A should be scaled to spectral radius 1 so |lam|<1 converges."""
    N = A.shape[0]
    if order is None:
        return np.linalg.inv(np.eye(N) - lam * A) - np.eye(N)
    S = np.zeros_like(A)
    P = np.eye(N)
    for _ in range(order):
        P = P @ (lam * A)
        S = S + P
    return S


def spectral_normalize(A: np.ndarray) -> np.ndarray:
    rho = np.max(np.abs(np.linalg.eigvals(A)))
    return A / rho if rho > 0 else A


def row_normalize(A: np.ndarray) -> np.ndarray:
    s = A.sum(1, keepdims=True)
    s[s == 0] = 1
    return A / s


# ----------------------------------------------------------------------------- irreversibility
def gaussian_entropy_production(X: np.ndarray, lag: int = 1, crossfit: bool = True) -> dict:
    """Entropy production per step of a stationary Gaussian process, from the asymmetry of the
    lagged covariance (KL between forward and time-reversed 2-time joint distributions).

    Works on whitened data z = C0^{-1/2} x so the measure is invariant to linear rescaling.
    Returns the plug-in KL, the antisymmetry ratio ||K - K'|| / ||K + K'|| of the whitened lag
    matrix K, and (if crossfit) an unbiased estimate of ||K_anti||_F^2 from two independent halves.
    """
    X = X[np.isfinite(X).all(1)]
    T, N = X.shape
    X = X - X.mean(0)
    C0 = X.T @ X / T
    w, V = np.linalg.eigh(C0)
    w = np.clip(w, 1e-12, None)
    Wh = V @ np.diag(w ** -0.5) @ V.T
    Z = X @ Wh
    K = Z[lag:].T @ Z[:-lag] / (T - lag)
    A = 0.5 * (K - K.T)
    S = 0.5 * (K + K.T)
    I = np.eye(N)
    Sf = np.block([[I, K.T], [K, I]])
    Sb = np.block([[I, K], [K.T, I]])
    try:
        kl = 0.5 * (np.trace(np.linalg.solve(Sb, Sf)) - 2 * N)
    except np.linalg.LinAlgError:
        kl = np.nan
    out = {"kl_plugin": float(kl), "anti_ratio": float(np.linalg.norm(A) / max(np.linalg.norm(S), 1e-12)),
           "anti_fro2": float(np.sum(A ** 2)), "T": int(T), "N": int(N)}
    if crossfit:
        h = T // 2
        Z1, Z2 = Z[:h], Z[h:]
        K1 = Z1[lag:].T @ Z1[:-lag] / (h - lag)
        K2 = Z2[lag:].T @ Z2[:-lag] / (len(Z2) - lag)
        A1, A2 = 0.5 * (K1 - K1.T), 0.5 * (K2 - K2.T)
        S1, S2 = 0.5 * (K1 + K1.T), 0.5 * (K2 + K2.T)
        out["anti_fro2_xfit"] = float(np.sum(A1 * A2))
        out["sym_fro2_xfit"] = float(np.sum(S1 * S2))
    return out
