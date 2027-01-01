"""E2 helpers: economic networks, n-hop / retarded (light-cone) signals, Fama-MacBeth, incremental alpha.

Conventions (see src/core.py): panels are DataFrames (dates x industries); a signal at row t uses data
<= t only; its target is the return of row t+1 (+skip).  All network matrices are row-normalised with a
zero diagonal; A[i, j] = weight of source industry j in the signal of industry i.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402
import diagrams  # noqa: E402
from build_io_network import CROSSWALK  # noqa: E402  (read-only import of the crosswalk dict)

FCOLS7 = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]
FCOLS5 = ["MKT", "SMB", "HML", "UMD", "STR"]
PERIODS = {"full": (None, None), "design": (None, "1989-12-31"), "valid": ("1990-01-01", "2026-12-31"),
           "recent": ("2015-01-01", "2026-12-31")}


# ============================================================================ networks
class Net:
    """Time-varying network: mats[g] (N x N) used at panel rows where idx == g (idx = -1: none)."""

    def __init__(self, mats, idx, name, dates=None):
        self.mats, self.idx, self.name, self.dates = mats, np.asarray(idx), name, dates

    def groups(self):
        for g, A in enumerate(self.mats):
            rows = np.where(self.idx == g)[0]
            if len(rows):
                yield g, A, rows

    def permuted(self, perm):
        """Relabel nodes by a permutation (placebo: same topology, scrambled identities)."""
        return Net([A[np.ix_(perm, perm)] for A in self.mats], self.idx, self.name + "_perm", self.dates)


def io_tables(names: list[str], cross_sector_only: bool = False) -> dict[int, np.ndarray]:
    z = np.load(core.CLEAN / "io_ff49_flows.npz")
    inds = list(z["industries"])
    pos = [inds.index(n) for n in names]
    shared = np.array([[bool(set(CROSSWALK[a]) & set(CROSSWALK[b])) for b in names] for a in names])
    tabs = {}
    for y in range(1997, 2024):
        F = z[f"y{y}"].astype(float)[np.ix_(pos, pos)].copy()
        np.fill_diagonal(F, 0.0)
        if cross_sector_only:  # drop links created by FF industries sharing a BEA code (crosswalk artefact)
            F[shared] = 0.0
        tabs[y] = F
    return tabs


def io_net(dates: pd.DatetimeIndex, tabs: dict, kind: str, name: str | None = None) -> Net:
    """Signals formed in year Y use table min(max(Y-2, 1997), 2023)."""
    years = sorted(tabs)
    mats = []
    for y in years:
        F = tabs[y]
        M = {"cust": F, "supp": F.T, "both": F + F.T}[kind]
        A = diagrams.row_normalize(M.copy())
        np.fill_diagonal(A, 0.0)
        mats.append(A)
    ty = np.clip(np.asarray(dates.year) - 2, 1997, 2023)
    idx = np.array([years.index(y) for y in ty])
    return Net(mats, idx, name or f"io_{kind}")


def knn_mats(Rd: pd.DataFrame, mkt: pd.Series, at_dates: pd.DatetimeIndex, k: int = 5, window: int = 252,
             min_frac: float = 0.9):
    """k-NN network by correlation of market-residual daily returns over the trailing `window` days
    ending at (and including) each date in at_dates.  Returns (list of mats, list of dates)."""
    Rv = Rd.values.astype(float)
    mv = mkt.reindex(Rd.index).values.astype(float)
    N = Rv.shape[1]
    pos = Rd.index.searchsorted(at_dates, side="right")
    mats, dts = [], []
    for d, p in zip(at_dates, pos):
        lo = p - window
        if lo < 0:
            continue
        X, m = Rv[lo:p], mv[lo:p]
        okr = np.isfinite(m)
        X, m = X[okr], m[okr]
        ok = np.isfinite(X).mean(0) >= min_frac
        if ok.sum() < k + 5:
            continue
        Xo = X[:, ok]
        Xo = Xo - np.nanmean(Xo, 0)
        Xo = np.nan_to_num(Xo)
        mc = m - m.mean()
        beta = Xo.T @ mc / (mc @ mc)
        E = Xo - np.outer(mc, beta)
        sd = E.std(0)
        sd[sd == 0] = np.nan
        C = (E.T @ E / len(E)) / np.outer(sd, sd)
        np.fill_diagonal(C, -np.inf)
        C = np.nan_to_num(C, nan=-np.inf)
        nb = np.argsort(-C, axis=1)[:, :k]
        A_ok = np.zeros((ok.sum(), ok.sum()))
        np.put_along_axis(A_ok, nb, 1.0 / k, axis=1)
        A = np.zeros((N, N))
        A[np.ix_(ok, ok)] = A_ok
        mats.append(A)
        dts.append(d)
    return mats, pd.DatetimeIndex(dts)


def map_net(mats, net_dates: pd.DatetimeIndex, panel_dates: pd.DatetimeIndex, name: str,
            lookup_dates: pd.DatetimeIndex | None = None) -> Net:
    """Use, at each panel row, the latest network dated <= lookup date (default: the panel date)."""
    lk = panel_dates if lookup_dates is None else lookup_dates
    idx = net_dates.searchsorted(lk, side="right") - 1
    return Net(mats, idx, name, net_dates)


def ll_net(R: pd.DataFrame, window: int, refit: int, lam: float = 1.0, min_frac: float = 0.9,
           name: str = "leadlag") -> Net:
    """Empirical lead-lag network: trailing-window lag-1 ridge propagator (standardised), off-diagonal
    positive entries, row-normalised.  Fit at row i uses pairs (r_s, r_{s+1}) with s+1 <= i (known at i)."""
    Rv = R.values.astype(float)
    T, N = Rv.shape
    mats, idx = [], np.full(T, -1)
    for i in range(window, T, refit):
        lo = i - window
        Xw, Yw = Rv[lo:i], Rv[lo + 1:i + 1]
        ok = (np.isfinite(Xw).mean(0) > min_frac) & (np.isfinite(Yw).mean(0) > min_frac)
        if ok.sum() < 10:
            continue
        Xw, Yw = Xw[:, ok], Yw[:, ok]
        Zx = (Xw - np.nanmean(Xw, 0)) / np.nanstd(Xw, 0)
        Zy = (Yw - np.nanmean(Yw, 0)) / np.nanstd(Yw, 0)
        G = diagrams.ridge_propagator(Zx, Zy, lam)  # G[i, j]: effect of x_j(s) on y_i(s+1)
        np.fill_diagonal(G, 0.0)
        G[G < 0] = 0.0
        A = np.zeros((N, N))
        A[np.ix_(ok, ok)] = diagrams.row_normalize(G)
        mats.append(A)
        idx[i:min(T, i + refit)] = len(mats) - 1
    return Net(mats, idx, name)


# ============================================================================ signals
def shifted(Rv: np.ndarray, k: int) -> np.ndarray:
    if k == 0:
        return Rv
    out = np.full_like(Rv, np.nan)
    out[k:] = Rv[:-k]
    return out


def kernel_signals(R: pd.DataFrame, net: Net, kernels: dict, lags, normalize: bool = True) -> dict:
    """out[(name, k)][t] = (K_t (.) m_{t-k}) r(t-k) / (K_t m_{t-k})   with K_t = kernels[name](A_t).
    m = availability of the source return; normalize=False drops the denominator (raw weighted sum).
    Rows where the target industry has no return at t are NaN."""
    Rv = R.values.astype(float)
    T, N = Rv.shape
    sh = {k: shifted(Rv, k) for k in lags}
    msk = {k: np.isfinite(sh[k]).astype(float) for k in lags}
    val = {k: np.nan_to_num(sh[k]) for k in lags}
    out = {(nm, k): np.full((T, N), np.nan) for nm in kernels for k in lags}
    for g, A, rows in net.groups():
        for nm, fn in kernels.items():
            K = fn(A)
            for k in lags:
                num = val[k][rows] @ K.T
                if normalize:
                    den = msk[k][rows] @ np.abs(K).T
                    with np.errstate(invalid="ignore", divide="ignore"):
                        out[(nm, k)][rows] = np.where(den > 1e-12, num / den, np.nan)
                else:
                    has = (msk[k][rows] @ (np.abs(K) > 0).T) > 0
                    out[(nm, k)][rows] = np.where(has, num, np.nan)
    alive = np.isfinite(Rv)
    for key in out:
        out[key][~alive] = np.nan
    return out


def mpow(n: int, zero_diag: bool = False, diag_only: bool = False):
    def f(A):
        P = np.linalg.matrix_power(A, n)
        if zero_diag:
            P = P.copy()
            np.fill_diagonal(P, 0.0)
        if diag_only:
            P = np.diag(np.diag(P))
        return P
    return f


def dyson_kernel(lam: float):
    def f(A):
        return diagrams.dyson(A, lam, None)
    return f


def own_mom(R: pd.DataFrame, lookback: int, skip: int, min_frac: float = 0.8) -> pd.DataFrame:
    lr = np.log1p(R)
    s = lr.rolling(lookback, min_periods=int(np.ceil(min_frac * lookback))).sum()
    return np.expm1(s.shift(skip))


def to_df(a: np.ndarray, like: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(a, index=like.index, columns=like.columns)


# ============================================================================ Fama-MacBeth
def _masked_z(Xa: np.ndarray, valid: np.ndarray):
    """Cross-sectional z-score of each regressor on the valid set of each row. Xa: T x N x K."""
    V = valid[..., None]
    m = valid.sum(1).astype(float)
    msafe = np.where(m > 0, m, 1.0)
    mu = np.where(V, Xa, 0.0).sum(1) / msafe[:, None]
    Xc = np.where(V, Xa - mu[:, None, :], 0.0)
    sd = np.sqrt((Xc ** 2).sum(1) / msafe[:, None])
    ok = (sd > 1e-14).all(1)
    Z = Xc / np.where(sd > 1e-14, sd, 1.0)[:, None, :]
    return Z, m, ok


def _batched_resid(z: np.ndarray, B: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Residual of centred z (T x N) on centred bases B (T x N x J), re-standardised per row."""
    G = np.einsum("tnj,tnl->tjl", B, B)
    G = G + 1e-12 * np.eye(B.shape[2])[None]
    rhs = np.einsum("tnj,tn->tj", B, z)
    beta = np.linalg.solve(G, rhs[..., None])[..., 0]
    r = z - np.einsum("tnj,tj->tn", B, beta)
    s = np.sqrt((r ** 2).sum(1) / np.where(m > 0, m, 1.0))
    return r / np.where(s > 1e-12, s, np.inf)[:, None]


def fama_macbeth(y: np.ndarray, X: dict, dates: pd.DatetimeIndex, gs_groups=None, min_extra: int = 10):
    """Cross-sectional OLS of y[t] (target aligned at signal row t) on z-scored regressors, every row t.

    X: ordered dict name -> (T x N) array.  gs_groups: list of lists of names; within each list,
    regressors are Gram-Schmidt orthogonalised in order (cross-sectionally, per date) before the regression.
    Vectorised over dates (normal equations, batched solve).  Returns (coefficients indexed by the
    REALISATION date (row t+1), mean CS correlation matrix of the z-scored regressors, names)."""
    names = list(X)
    Xa = np.stack([X[n] for n in names], axis=2).astype(float)
    T, N, K = Xa.shape
    valid = np.isfinite(y) & np.isfinite(Xa).all(2)
    Z, m, ok = _masked_z(Xa, valid)
    ok &= m >= K + min_extra
    ok[-1] = False
    corr = np.einsum("tnk,tnl->kl", Z[ok], Z[ok]) / m[ok].sum() if ok.any() else np.full((K, K), np.nan)
    for grp in (gs_groups or []):
        gi = [names.index(n) for n in grp]
        for a_i in range(1, len(gi)):
            Z[:, :, gi[a_i]] = _batched_resid(Z[:, :, gi[a_i]], Z[:, :, gi[:a_i]], m)
    D = np.concatenate([valid[..., None].astype(float), Z], axis=2)
    yv = np.where(valid, y, 0.0)
    G = np.einsum("tnk,tnl->tkl", D[ok], D[ok]) + 1e-12 * np.eye(K + 1)[None]
    rhs = np.einsum("tnk,tn->tk", D[ok], yv[ok])
    coefs = np.full((T, K + 1), np.nan)
    coefs[ok] = np.linalg.solve(G, rhs[..., None])[..., 0]
    real = pd.Series(dates).shift(-1)
    df = pd.DataFrame(coefs, index=pd.DatetimeIndex(real.values), columns=["const"] + names)
    df = df[df.index.notna()].dropna(how="all")
    return df, corr, names


def gs_resid(target: np.ndarray, bases: list, min_n: int = 10) -> np.ndarray:
    """Per-row cross-sectional residual of target on [1, bases], z-scored; NaN where any input is missing."""
    Xa = np.stack([target] + bases, axis=2).astype(float)
    valid = np.isfinite(Xa).all(2)
    Z, m, ok = _masked_z(Xa, valid)
    r = _batched_resid(Z[:, :, 0], Z[:, :, 1:], m)
    out = np.where(valid & ok[:, None] & (m[:, None] >= min_n), r, np.nan)
    return out


def fm_table(coefs: pd.DataFrame, names, periods=PERIODS, scale: float = 100.0) -> dict:
    out = {}
    for p, (a, b) in periods.items():
        c = coefs.loc[a:b]
        if len(c) < 24:
            continue
        out[p] = {"n": int(len(c)), "start": str(c.index.min().date()), "end": str(c.index.max().date()),
                  "coef": {nm: float(c[nm].mean() * scale) for nm in names},
                  "t": {nm: float(core.nw_tstat(c[nm])) for nm in names}}
    return out


def nk_matrix(tab_p: dict, nmax: int, ks, prefix: str = "X") -> dict:
    """Arrange FM output into an n x k matrix (rows n=1..nmax, cols k in ks)."""
    co = [[tab_p["coef"].get(f"{prefix}{n}_{k}", np.nan) for k in ks] for n in range(1, nmax + 1)]
    tt = [[tab_p["t"].get(f"{prefix}{n}_{k}", np.nan) for k in ks] for n in range(1, nmax + 1)]
    return {"coef_pct": np.round(co, 4).tolist(), "t": np.round(tt, 2).tolist()}


# ============================================================================ strategies
def compact(d: dict) -> dict:
    ff = d.get("ff", {})
    keys = ["start", "end", "n", "mean_ann", "vol_ann", "sharpe", "t_nw", "max_dd", "turnover_per_period",
            "breakeven_bps"]
    out = {k: d.get(k) for k in keys if k in d}
    out["alpha_ann"] = ff.get("alpha_ann")
    out["alpha_t"] = ff.get("alpha_t")
    out["ff_model"] = ff.get("model")
    out["ff_betas"] = ff.get("betas")
    return out


def evaluate(S: pd.DataFrame, Rt: pd.DataFrame, freq: str, skip: int = 0, periods=PERIODS):
    W = core.cs_rank_weights(S)
    pr = core.portfolio_returns(W, Rt, skip=skip)
    res = {}
    for p, (a, b) in periods.items():
        x = pr.loc[a:b]
        if len(x) > 30:
            res[p] = compact(core.perf(x, freq, W=W, R=Rt))
    return pr, W, res


_FCACHE: dict = {}


def factors_cached(freq: str) -> pd.DataFrame:
    if freq not in _FCACHE:
        _FCACHE[freq] = core.factors(freq)
    return _FCACHE[freq]


def incr_alpha(y: pd.Series, bases: dict, freq: str, a=None, b=None) -> dict:
    """alpha of y over baseline strategy returns + FF5+UMD+STR (FF3+UMD+STR when RMW/CMA unavailable)."""
    F = factors_cached(freq)
    parts = [y.rename("y")] + [v.rename(k) for k, v in bases.items()] + [F]
    df = pd.concat(parts, axis=1, join="inner").loc[a:b]
    df = df.dropna(subset=["y"] + list(bases) + ["MKT", "SMB", "HML"])
    fcols = FCOLS7 if df[["RMW", "CMA"]].notna().mean().min() > 0.95 else FCOLS5
    cols = list(bases) + fcols
    df = df.dropna(subset=cols)
    if len(df) < 36:
        return {"n": int(len(df))}
    lags = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    m = sm.OLS(df["y"], sm.add_constant(df[cols])).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"alpha_ann": float(m.params["const"] * core.PPY[freq]), "alpha_t": float(m.tvalues["const"]),
            "base_betas": {k: [round(float(m.params[k]), 3), round(float(m.tvalues[k]), 2)] for k in bases},
            "r2": float(m.rsquared), "n": int(len(df)), "start": str(df.index.min().date()),
            "end": str(df.index.max().date())}


def sharpe(pr: pd.Series, freq: str) -> float:
    pr = pr.dropna()
    return float(pr.mean() / pr.std() * np.sqrt(core.PPY[freq])) if len(pr) > 10 and pr.std() > 0 else np.nan
