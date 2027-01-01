"""Helpers for E6 (stock-level propagators).  Pure numpy/pandas; imports core read-only.

Conventions: daily panels are (T, N) float32 numpy arrays aligned with the stock calendar; NaN = not in the
investable universe / no data.  All estimators are past-only (see docstrings).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import core

FCOLS = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]
PERIODS = {"full": ("2000-01-01", "2026-12-31"), "design": ("2000-01-01", "2007-12-31"),
           "valid": ("2008-01-01", "2026-12-31"), "recent": ("2015-01-01", "2026-12-31")}


# ----------------------------------------------------------------------------- basic panel ops
def onehot(codes: np.ndarray, G: int, dtype=np.float64) -> np.ndarray:
    M = np.zeros((len(codes), G), dtype)
    M[np.arange(len(codes)), codes] = 1
    return M


def shift_down(A: np.ndarray, k: int = 1) -> np.ndarray:
    out = np.full_like(A, np.nan)
    out[k:] = A[:-k]
    return out


def rolling_beta(R: np.ndarray, m: np.ndarray, win: int = 252, minp: int = 126, chunk: int = 300) -> np.ndarray:
    """OLS beta of each column of R on m over the window of `win` rows ENDING at row t (inclusive).
    Shift by one row afterwards to make it strictly past-only.  Pairwise-complete (uses stock's valid days)."""
    T, N = R.shape
    out = np.full((T, N), np.nan, np.float32)
    mv = m.astype(np.float64)[:, None]

    def rs(a):
        c = np.cumsum(a, 0)
        c[win:] = c[win:] - c[:-win]
        return c

    for c0 in range(0, N, chunk):
        x = R[:, c0:c0 + chunk].astype(np.float64)
        v = np.isfinite(x)
        x0 = np.where(v, x, 0.0)
        mm = np.where(v, mv, 0.0)
        n = rs(v.astype(np.float64))
        sx, sm_, sxm, smm = rs(x0), rs(mm), rs(x0 * mv), rs(mm * mv)
        with np.errstate(invalid="ignore", divide="ignore"):
            cov = sxm / n - (sx / n) * (sm_ / n)
            var = smm / n - (sm_ / n) ** 2
            b = cov / var
        b[(n < minp) | ~np.isfinite(b)] = np.nan
        out[:, c0:c0 + chunk] = b
    return out


def window_agg(X: np.ndarray, end_pos: np.ndarray, how: str = "compound", require_full: bool = False,
               chunk: int = 400) -> np.ndarray:
    """Aggregate daily X over windows (end_pos[k-1], end_pos[k]] (row 0 = NaN).
    how='compound': prod(1+x)-1 ; how='sum': sum(x).  NaN days count as 0 unless require_full (then NaN
    if any day in the window is missing).  NaN if no valid day."""
    T, N = X.shape
    K = len(end_pos)
    out = np.full((K, N), np.nan, np.float64)
    lens = np.diff(end_pos)
    for c0 in range(0, N, chunk):
        x = X[:, c0:c0 + chunk].astype(np.float64)
        v = np.isfinite(x)
        z = np.where(v, x, 0.0)
        if how == "compound":
            z = np.log1p(z)
        C = np.cumsum(z, 0)[end_pos]
        Cn = np.cumsum(v, 0, dtype=np.int64)[end_pos]
        agg = C[1:] - C[:-1]
        cnt = Cn[1:] - Cn[:-1]
        if how == "compound":
            agg = np.expm1(agg)
        bad = (cnt == 0) | ((cnt < lens[:, None]) if require_full else False)
        agg[bad] = np.nan
        out[1:, c0:c0 + chunk] = agg
    return out


# ----------------------------------------------------------------------------- peer machinery
def loo_group_mean(X: np.ndarray, w: np.ndarray, codes: np.ndarray, G: int, chunk: int = 1500):
    """Leave-one-out weighted mean of X over each stock's group.
    X (T,N): NaN = not available; w (T,N) >= 0 weights (NaN/0 = excluded).
    Returns P (T,N) float32 [peer mean excluding self; NaN if no peer] and NV (T,N) int16 = number of valid
    members of the stock's group (including the stock itself if valid)."""
    T, N = X.shape
    OH = onehot(codes, G)
    P = np.full((T, N), np.nan, np.float32)
    NV = np.zeros((T, N), np.int16)
    for a in range(0, T, chunk):
        b = min(T, a + chunk)
        x = X[a:b].astype(np.float64)
        ww = w[a:b].astype(np.float64)
        valid = np.isfinite(x) & np.isfinite(ww) & (ww > 0)
        wv = np.where(valid, ww, 0.0)
        xw = np.where(valid, x, 0.0) * wv
        SX, SW, NC = xw @ OH, wv @ OH, valid.astype(np.float64) @ OH
        num = SX[:, codes] - xw
        den = SW[:, codes] - wv
        with np.errstate(invalid="ignore", divide="ignore"):
            p = num / den
        p[~(den > 0)] = np.nan
        P[a:b] = p
        NV[a:b] = NC[:, codes]
    return P, NV


def peer_signal(X, w, sub, Gs, sec, Gc, min_sub: int = 4):
    """Peer return: same GICS sub-industry (excluding self) if the sub-industry has >= min_sub valid members
    at t (incl. self), else same sector (excluding self).  Only defined for stocks with finite X."""
    Ps, ns = loo_group_mean(X, w, sub, Gs)
    Pc, _ = loo_group_mean(X, w, sec, Gc)
    P = np.where(ns >= min_sub, Ps, Pc)
    P[~np.isfinite(X)] = np.nan
    return P.astype(np.float32), ns


def _leader_follower_level(X, dvw, codes, G, n_lead=3, min_n=5):
    T, N = X.shape
    L = np.full((T, N), np.nan, np.float32)
    NV = np.zeros((T, N), np.int16)
    valid_all = np.isfinite(X) & np.isfinite(dvw) & (dvw > 0)
    for g in range(G):
        idx = np.where(codes == g)[0]
        if len(idx) == 0:
            continue
        v = valid_all[:, idx]
        D = np.where(v, dvw[:, idx], np.nan).astype(np.float64)
        n = v.sum(1)
        key = np.where(v, D, np.inf)
        order = np.argsort(key, axis=1, kind="stable")
        ranks = np.empty_like(order)
        np.put_along_axis(ranks, order, np.broadcast_to(np.arange(len(idx)), order.shape).copy(), axis=1)
        lead = v & (ranks >= (n - n_lead)[:, None])
        foll = v & (ranks < (n // 2)[:, None])
        wl = np.where(lead, D, 0.0)
        xl = np.where(lead, X[:, idx], 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            lr = (wl * xl).sum(1) / wl.sum(1)
        lr[n < min_n] = np.nan
        L[:, idx] = np.where(foll, lr[:, None], np.nan)
        NV[:, idx] = n[:, None]
    return L, NV


def leader_follower(X, dvw, sub, Gs, sec, Gc, n_lead=3, min_n=5):
    """Leader return (dollar-volume-weighted mean of the top-`n_lead` dollar-volume names of the group) assigned
    to FOLLOWERS only (bottom floor(n/2) by dollar volume).  Group = sub-industry if >= min_n valid members
    (min_n=5 makes leaders and followers disjoint), else sector.  NaN for non-followers."""
    Ls, ns = _leader_follower_level(X, dvw, sub, Gs, n_lead, min_n)
    Lc, _ = _leader_follower_level(X, dvw, sec, Gc, n_lead, min_n)
    Lout = np.where(ns >= min_n, Ls, Lc)
    Lout[~np.isfinite(X)] = np.nan
    return Lout.astype(np.float32)


def group_mean(X: np.ndarray, codes: np.ndarray, G: int, chunk: int = 2000) -> np.ndarray:
    """Equal-weight mean of valid members per group: (T,G), NaN if no member."""
    T = X.shape[0]
    OH = onehot(codes, G)
    out = np.full((T, G), np.nan)
    for a in range(0, T, chunk):
        b = min(T, a + chunk)
        x = X[a:b].astype(np.float64)
        v = np.isfinite(x)
        S = np.where(v, x, 0.0) @ OH
        C = v.astype(np.float64) @ OH
        with np.errstate(invalid="ignore", divide="ignore"):
            out[a:b] = np.where(C > 0, S / C, np.nan)
    return out


# ----------------------------------------------------------------------------- network (multi-hop)
def knn_networks(Xs: np.ndarray, refit_pos: np.ndarray, win: int = 252, min_obs: int = 200, k: int = 5,
                 rng: np.random.Generator | None = None) -> dict:
    """kNN graphs from trailing correlations of group returns Xs (T,G).  The graph used from refit position p
    onwards is estimated on rows [p-win, p-1] (strictly past).  A row-normalised (1/k per neighbour).
    rng given -> PLACEBO: k random neighbours among valid groups."""
    G = Xs.shape[1]
    nets = {}
    for p in refit_pos:
        if p < win:
            continue
        Wd = pd.DataFrame(Xs[p - win:p])
        ok = (Wd.notna().sum() >= min_obs).values
        gi = np.where(ok)[0]
        if len(gi) <= k + 1:
            continue
        if rng is None:
            C = Wd.iloc[:, gi].corr(min_periods=min_obs).values
            C = np.nan_to_num(C, nan=-np.inf)
            np.fill_diagonal(C, -np.inf)
            nbr = np.argsort(-C, axis=1)[:, :k]
        else:
            nbr = np.array([rng.choice(np.delete(np.arange(len(gi)), j), k, replace=False) for j in range(len(gi))])
        A = np.zeros((G, G))
        A[np.repeat(gi, k), gi[nbr.ravel()]] = 1.0 / k
        nets[int(p)] = (A, ok)
    return nets


def network_signals(Xs_form: np.ndarray, form_pos: np.ndarray, nets: dict, sub: np.ndarray, lam: float = 0.5,
                    diagrams_mod=None) -> dict:
    """Multi-hop signals at formation rows.  Xs_form (K,G) = group window returns at formation, form_pos (K,)
    = daily positions of the formation dates.  Uses the latest graph with refit position <= form_pos.
    Returns dict name -> (K,N) float32 stock-level signals (stock gets its sub-industry's value)."""
    keys = np.array(sorted(nets))
    which = np.searchsorted(keys, form_pos, side="right") - 1
    K, G = Xs_form.shape
    N = len(sub)
    names = ["net1", "net2", "netD", "net2_nd", "netD_nd"]
    out = {nm: np.full((K, N), np.nan, np.float32) for nm in names}
    for j in np.unique(which):
        if j < 0:
            continue
        rows = np.where(which == j)[0]
        A, ok = nets[int(keys[j])]
        A2 = A @ A
        D = diagrams_mod.dyson(A, lam) if diagrams_mod is not None else np.linalg.inv(np.eye(G) - lam * A) - np.eye(G)
        mats = {"net1": A, "net2": A2, "netD": D, "net2_nd": A2 - np.diag(np.diag(A2)),
                "netD_nd": D - np.diag(np.diag(D))}
        x = Xs_form[rows].copy()
        x[:, ~ok] = np.nan
        x = x - np.nanmean(x, axis=1, keepdims=True)
        x = np.nan_to_num(x)
        for nm, M in mats.items():
            s = x @ M.T
            s[:, ~ok] = np.nan
            out[nm][rows] = s[:, sub]
    return out


# ----------------------------------------------------------------------------- weights
def sector_rank_weights(S: pd.DataFrame, groups: np.ndarray, min_assets: int = 5, min_group: int = 3) -> pd.DataFrame:
    """Sector-neutral rank weights: uniform scores in [-0.5, 0.5] within each group (so each group is dollar
    neutral and group weight is proportional to its size), scaled to sum|w| = 2."""
    Sv = S.values
    W = np.zeros(Sv.shape, np.float64)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        Sg = Sv[:, idx]
        r = pd.DataFrame(Sg).rank(axis=1).values
        n = np.isfinite(Sg).sum(1, keepdims=True).astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            u = (r - 1.0) / np.maximum(n - 1.0, 1.0) - 0.5
        u[(n < min_group).ravel()] = 0.0
        W[:, idx] = np.nan_to_num(u)
    scale = np.abs(W).sum(1, keepdims=True) / 2.0
    with np.errstate(invalid="ignore", divide="ignore"):
        W = W / scale
    W[~np.isfinite(Sv)] = np.nan
    W[(np.isfinite(Sv).sum(1) < min_assets) | ~np.isfinite(scale.ravel()) | (scale.ravel() == 0)] = np.nan
    return pd.DataFrame(W, index=S.index, columns=S.columns)


# ----------------------------------------------------------------------------- statistics
# Fast numpy OLS with Newey-West (Bartlett) covariance.  Verified to reproduce statsmodels
# OLS(...).fit(cov_type="HAC", cov_kwds={"maxlags": L}) (no small-sample correction) and core.nw_tstat
# to machine precision; lag rule L = floor(4 (n/100)^(2/9)) as in core.
def nw_lags(n: int) -> int:
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def _hac_meat(Z: np.ndarray, L: int) -> np.ndarray:
    S = Z.T @ Z
    for l in range(1, L + 1):
        G = Z[l:].T @ Z[:-l]
        S += (1.0 - l / (L + 1.0)) * (G + G.T)
    return S


def nw_t(x) -> float:
    x = np.asarray(pd.Series(x).dropna(), dtype=np.float64)
    n = len(x)
    if n < 10:
        return np.nan
    u = (x - x.mean())[:, None]
    S = _hac_meat(u, nw_lags(n))[0, 0]
    return float(x.mean() / np.sqrt(S / n ** 2)) if S > 0 else np.nan


def ols_alpha(y: pd.Series, X: pd.DataFrame, ppy: int) -> dict:
    df = pd.concat([y.rename("y"), X], axis=1, join="inner").dropna()
    n = len(df)
    if n < 30:
        return {"alpha_ann": np.nan, "alpha_t": np.nan, "n": int(n)}
    cols = [c for c in df.columns if c != "y"]
    yy = df["y"].values.astype(np.float64)
    Xc = np.column_stack([np.ones(n), df[cols].values.astype(np.float64)])
    XtX_inv = np.linalg.inv(Xc.T @ Xc)
    b = XtX_inv @ (Xc.T @ yy)
    u = yy - Xc @ b
    V = XtX_inv @ _hac_meat(Xc * u[:, None], nw_lags(n)) @ XtX_inv
    t = b / np.sqrt(np.diag(V))
    r2 = 1.0 - (u @ u) / (((yy - yy.mean()) ** 2).sum())
    return {"alpha_ann": float(b[0] * ppy), "alpha_t": float(t[0]), "n": int(n), "r2": float(r2),
            "betas": {c: round(float(b[i + 1]), 3) for i, c in enumerate(cols)},
            "beta_t": {c: round(float(t[i + 1]), 2) for i, c in enumerate(cols)}}


def summarize(pr: pd.Series, ppy: int, F: pd.DataFrame, to: pd.Series | None = None) -> dict | None:
    pr = pr.dropna()
    if len(pr) < 20 or pr.std() == 0:
        return None
    sd = pr.std()
    out = {"start": str(pr.index.min().date()), "end": str(pr.index.max().date()), "n": int(len(pr)),
           "mean_ann": float(pr.mean() * ppy), "vol_ann": float(sd * np.sqrt(ppy)),
           "sharpe": float(pr.mean() / sd * np.sqrt(ppy)), "t_nw": nw_t(pr)}
    if to is not None and len(to.dropna()):
        tm = float(to.dropna().mean())
        out["turnover"] = tm
        out["breakeven_bps"] = float(pr.mean() / tm * 1e4) if tm > 0 else np.nan
    out["ff"] = ols_alpha(pr, F[FCOLS], ppy)
    return out


def incremental(y: pd.Series, bases: list, F: pd.DataFrame, ppy: int, a: str, b: str) -> dict:
    X = pd.concat([s.rename(f"base{i}") for i, s in enumerate(bases)] + [F[FCOLS]], axis=1)
    r = ols_alpha(y.loc[a:b], X, ppy)
    return {"alpha_ann": r["alpha_ann"], "alpha_t": r["alpha_t"], "n": r["n"],
            "base_betas": {k: v for k, v in r.get("betas", {}).items() if k.startswith("base")},
            "base_t": {k: v for k, v in r.get("beta_t", {}).items() if k.startswith("base")}}
