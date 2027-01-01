#!/usr/bin/env python3
"""E3 -- CONNECTED 3-POINT VERTICES at the industry level (FF49, value-weighted, excess returns).

Diagram dictionary used here
----------------------------
2-point (propagator) baselines  s_i(t):
    io   : IO supplier 1-hop signal  (A r(t))_i, A = row_normalize(F'), zero diagonal, BEA table year
           min(max(Y-2,1997),2023)  [pre-1999 uses the 1997 table = mild look-ahead on network structure]
    prop : rolling ridge lag-1 propagator, off-diagonal part (diagrams.rolling_propagator_forecast,
           window 120m / 260w / 1260d, lam = 10, refit 1 / 1 / 21)
    mom  : own 12-1 industry momentum (monthly t-11..t-1; weekly t-51..t-4)

(1) BACKGROUND-FIELD vertices  E[y_{t+1} | z_t] = a + b z_t  where y = payoff of a 2-point strategy and z a
    market-wide field (a cross-sectional long-short book is invariant to a scalar multiplier, so a
    market-state vertex can only show up as a time-varying PAYOFF).  z standardized past-only (expanding
    mean / std).  Managed strategy: exposure c_t = (fitted E_t[y|z_t]) / (ex-ante variance), coefficients
    fitted on an expanding window with pairs (z_s, y_s) REALISED <= t.  Lower-order baseline = unmanaged
    base and the vol-managed base (c_t = expanding mean / ex-ante variance, no z).
(2) ASSET-SPECIFIC vertices  s_it * x_it, Wick normal-ordered: cross-sectional z-scores, product residualized
    on [1, s, x] each month, so only the CONNECTED part is measured.  Monthly Fama-MacBeth + a strategy on
    the connected part alone (linear weights -> exposure-neutral to s and x at formation).
(3) OWN x PEER vertices  r_i(t) * r_peer(t)  (peer = IO-supplier weighted or correlation-kNN(5) average),
    normal-ordered; plus the 'agreement' form  r_i * sign(r_i r_peer)  residualized on
    [1, r_i, r_peer, sign(r_i r_peer)]  which directly asks: does an industry that moved WITH its peers
    continue and one that moved AGAINST them reverse?
States z: rv21, VIX (1990+), sign / magnitude of the past-21d market return, cross-sectional dispersion (21d),
average pairwise correlation (63d), irreversibility anti_ratio and its cross-fitted energy (252d, 49 industries),
Daniel-Moskowitz bear-market indicator (504d) and bear x rv21.
Diagnostics (own Bonferroni family): IO signal on market-AMPUTATED legs (r - beta r_m), weekly bases with a
ONE-DAY implementation lag (Thu-Thu signal, Fri-Fri holding), and a decomposition of the IO book payoff into
(book beta x r_m) + residual to test whether a state 'vertex' is really a disconnected lower-order diagram.
Protocol: past-only, hyper-parameters fixed a priori, design <= 1989, validation 1990-2026, recent 2015-2026,
daily only with skip=0 AND skip=1 (skip=1 = evidence).  Placebos: random signal, random z, random x, look-ahead
'cheat' positive controls, formation/realisation label assertion.

Run:  cd research/feynman_alpha && timeout 1500 python3 experiments/E3_vertices_industry.py
"""
from __future__ import annotations

import os
import sys
import time
import warnings
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # tiny matrices: threads only contend
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy.stats import norm  # noqa: E402

import core  # noqa: E402
import diagrams  # noqa: E402

warnings.filterwarnings("ignore")
np.seterr(all="ignore")
T0 = time.time()
RNG = np.random.default_rng(20261230)
NAME = "E3_vertices_industry"

PERIODS = {"full": (None, None), "design": (None, "1989-12-31"), "val": ("1990-01-01", "2026-12-31"),
           "recent": ("2015-01-01", "2026-12-31")}
PPY = core.PPY
Z_MINP = {"m": 24, "w": 104, "d": 504}      # burn-in of the past-only (expanding) standardization of z
FIT_MINP = {"m": 36, "w": 156, "d": 756}    # min obs for the expanding conditional-mean fit (managed books)
FACT = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]
STATES = ["rv21", "vix", "msign", "mabs", "disp", "avgcorr", "anti", "anti_xfit", "bear24", "bear_rv"]
JOINT_STATES = ["rv21", "msign", "mabs", "disp", "avgcorr", "anti"]   # no VIX (starts 1990), no duplicate irreversibility
VARIANTS: list[dict] = []
TESTS: list[dict] = []      # every hypothesis test (for the Bonferroni haircut)


def count(part, name, freq, kind):
    VARIANTS.append({"part": part, "name": name, "freq": freq, "kind": kind})


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def sl(x, period):
    a, b = PERIODS[period]
    return x.loc[a:b] if (a or b) else x


# ============================================================================ data
Rd = core.industries(49, "vw", "d")
Rw = core.industries(49, "vw", "w")
Rm = core.industries(49, "vw", "m")
RET = {"d": Rd, "w": Rw, "m": Rm}
COLS = list(Rm.columns)
assert list(Rd.columns) == COLS and list(Rw.columns) == COLS
DIDX = Rd.index
XD = Rd.values.astype(float)
FAC = {f: core.factors(f) for f in ("d", "w", "m")}

_io = np.load(core.CLEAN / "io_ff49_flows.npz", allow_pickle=True)
assert [str(c) for c in _io["industries"]] == COLS
A_BY_YEAR = {}
for _y in range(1997, 2024):
    _F = _io[f"y{_y}"].astype(float).copy()
    np.fill_diagonal(_F, 0.0)
    A_BY_YEAR[_y] = diagrams.row_normalize(_F.T)     # A[b, a] = share of b's (non-own) inputs bought from a
NO_SUPPLIER = A_BY_YEAR[2017].sum(1) == 0            # 'Other' has an empty crosswalk


# ============================================================================ 2-point signals
def io_signal(R: pd.DataFrame) -> pd.DataFrame:
    """Supplier-weighted average return (A r(t))_i; weights renormalized over suppliers with data."""
    X = R.values.astype(float)
    valid = np.isfinite(X)
    Xf = np.where(valid, X, 0.0)
    out = np.full(X.shape, np.nan)
    years = R.index.year.values
    for y in np.unique(years):
        rows = years == y
        A = A_BY_YEAR[min(max(int(y) - 2, 1997), 2023)]
        num = Xf[rows] @ A.T
        cov = valid[rows].astype(float) @ A.T
        out[rows] = np.where(cov >= 0.5, num / np.where(cov > 0, cov, 1.0), np.nan)
    out[:, NO_SUPPLIER] = np.nan
    out[~valid] = np.nan
    return pd.DataFrame(out, index=R.index, columns=R.columns)


def mom_signal(R: pd.DataFrame, freq: str) -> pd.DataFrame:
    L = np.log1p(R.clip(lower=-0.99))
    if freq == "m":
        S = L.shift(1).rolling(11, min_periods=10).sum()
    elif freq == "w":
        S = L.shift(4).rolling(48, min_periods=44).sum()
    else:
        raise ValueError(freq)
    return S.where(R.notna())


PROP_CFG = {"m": dict(window=120, refit=1, min_obs=119), "w": dict(window=260, refit=1, min_obs=259),
            "d": dict(window=1260, refit=21, min_obs=1259)}


def prop_signal(R: pd.DataFrame, freq: str) -> pd.DataFrame:
    c = PROP_CFG[freq]
    return diagrams.rolling_propagator_forecast(R, window=c["window"], refit=c["refit"], lam=10.0,
                                                part="offdiag", min_obs=c["min_obs"])


BETA_WIN = {"m": 60, "w": 156, "d": 252}


def amputate(R: pd.DataFrame, freq: str):
    """'Amputated legs': strip the market leg, eps_it = r_it - beta_i,t-1 r_mt (beta from the trailing
    BETA_WIN periods ending at t-1).  Returns (eps, beta_through_t) -- the latter for book-beta diagnostics."""
    rm = FAC[freq]["MKT"].reindex(R.index)
    win = BETA_WIN[freq]
    minp = int(0.8 * win)
    m_r = R.rolling(win, min_periods=minp).mean()
    m_m = rm.rolling(win, min_periods=minp).mean()
    m_rm = R.mul(rm, axis=0).rolling(win, min_periods=minp).mean()
    v_m = rm.rolling(win, min_periods=minp).var(ddof=0)
    beta = (m_rm - m_r.mul(m_m, axis=0)).div(v_m, axis=0)
    eps = R - beta.shift(1).mul(rm, axis=0)
    return eps, beta


def lag1d_weekly(signal_fn) -> pd.DataFrame:
    """Weekly signal with a ONE-DAY implementation lag: computed from Thursday-to-Thursday weekly returns
    (data through Thursday close), positions taken at Friday close, earning the next Fri-Fri week."""
    Rthu = core.compound(Rd, "W-THU")
    S = signal_fn(Rthu)
    S.index = S.index + pd.Timedelta(days=1)
    return S.reindex(Rw.index)


DIAG_BASES = {"io_amp", "io_lag1d", "prop_lag1d"}   # robustness / mechanism diagnostics of the base legs


def knn_peer(R: pd.DataFrame, k: int = 5, win: int = 252) -> pd.DataFrame:
    """Equal-weighted period-t return of the k industries most correlated with i over the trailing
    `win` daily returns ending at the last trading day <= t (past-only)."""
    pos = DIDX.searchsorted(R.index, side="right") - 1
    Rv = R.values.astype(float)
    out = np.full(Rv.shape, np.nan)
    for t, p in enumerate(pos):
        if p < win - 1:
            continue
        Xw = XD[p - win + 1:p + 1]
        ok = np.isfinite(Xw).all(0) & np.isfinite(Rv[t])
        if ok.sum() < k + 10:
            continue
        C = np.corrcoef(Xw[:, ok].T)
        np.fill_diagonal(C, -np.inf)
        nb = np.argpartition(-C, k, axis=1)[:, :k]
        rr = Rv[t, ok]
        out[t, np.flatnonzero(ok)] = rr[nb].mean(1)
    return pd.DataFrame(out, index=R.index, columns=R.columns)


# ============================================================================ market-wide fields z_t
def daily_states() -> pd.DataFrame:
    cache = os.environ.get("E3_CACHE")
    if cache and Path(cache).exists():
        return pd.read_parquet(cache)
    idx = DIDX
    mkt = FAC["d"]["MKT"].reindex(idx)
    st = pd.DataFrame(index=idx)
    st["rv21"] = mkt.rolling(21, min_periods=18).std() * np.sqrt(252)
    st["vix"] = core.vix().reindex(idx, method="ffill", limit=5)
    m21 = np.expm1(np.log1p(mkt).rolling(21, min_periods=18).sum())
    st["msign"] = np.sign(m21)
    st["mabs"] = m21.abs()
    c21 = np.expm1(np.log1p(Rd.clip(lower=-0.99)).rolling(21, min_periods=18).sum())
    st["disp"] = c21.std(axis=1)
    T = XD.shape[0]
    ac, an, ax = (np.full(T, np.nan) for _ in range(3))
    for d in range(62, T):
        W = XD[d - 62:d + 1]
        Z = W[:, np.isfinite(W).all(0)]
        Z = (Z - Z.mean(0)) / Z.std(0, ddof=1)
        n = Z.shape[1]
        u = Z.sum(1)
        ac[d] = (u @ u / (Z.shape[0] - 1) - n) / (n * (n - 1))
        if d >= 251:
            W2 = XD[d - 251:d + 1]
            ok2 = np.isfinite(W2).all(0)
            g = diagrams.gaussian_entropy_production(W2[:, ok2], 1, crossfit=True)
            n2 = int(ok2.sum())
            an[d] = g["anti_ratio"]
            ax[d] = g["anti_fro2_xfit"] / (n2 * (n2 - 1))   # unbiased ||K_anti||^2 per ordered pair
    st["avgcorr"], st["anti"], st["anti_xfit"] = ac, an, ax
    # Daniel-Moskowitz 'panic state' fields: bear market (trailing 504d market return < 0) and bear x vol
    m504 = np.expm1(np.log1p(mkt).rolling(504, min_periods=450).sum())
    st["bear24"] = (m504 < 0).astype(float).where(m504.notna())
    st["bear_rv"] = st["bear24"] * st["rv21"]
    if cache:
        st.to_parquet(cache)
    return st


def expanding_z(df: pd.DataFrame, minp: int) -> pd.DataFrame:
    m = df.expanding(min_periods=minp).mean()
    s = df.expanding(min_periods=minp).std()
    return (df - m) / s.where(s > 0)


# ============================================================================ evaluation helpers
def realize_index(obj, R: pd.DataFrame, skip: int):
    """Relabel a formation-indexed Series/DataFrame by the realisation date t+1+skip."""
    pos = R.index.get_indexer(obj.index)
    rp = pos + 1 + skip
    keep = (pos >= 0) & (rp < len(R.index))
    out = obj[keep].copy()
    out.index = R.index[rp[keep]]
    return out


def ols_nw(y: pd.Series, X: pd.DataFrame):
    df = pd.concat([y.rename("y"), X], axis=1).dropna()
    n = len(df)
    if n < 30:
        return None, n
    lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    m = sm.OLS(df["y"].values, sm.add_constant(df[list(X.columns)].values, has_constant="add")).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags})
    return m, n


def compact(d: dict) -> dict:
    ff = d.get("ff", {})
    out = {"n": d["n"], "sharpe": d["sharpe"], "t_nw": d["t_nw"], "mean_ann": d["mean_ann"],
           "vol_ann": d["vol_ann"], "alpha_ann": ff.get("alpha_ann", np.nan), "alpha_t": ff.get("alpha_t", np.nan)}
    if "turnover_per_period" in d:
        out["turnover"] = d["turnover_per_period"]
        out["breakeven_bps"] = d["breakeven_bps"]
    return out


def summarize(pr: pd.Series, freq: str, W=None, R=None, to_real: pd.Series | None = None) -> dict:
    """Per-period summary.  to_real: realisation-indexed turnover (for scaled / managed books)."""
    res = {}
    for nm in PERIODS:
        x = sl(pr, nm).dropna()
        if len(x) < 24 or x.std() == 0:
            continue
        d = core.perf(x, freq, W=W, R=R) if W is not None else core.perf(x, freq)
        c = compact(d)
        if to_real is not None:
            to = to_real.reindex(x.index)
            c["turnover"] = float(to.mean())
            c["breakeven_bps"] = float(x.mean() / to.mean() * 1e4) if to.mean() > 0 else np.nan
        res[nm] = c
    return res


def raw_turnover(Wc: pd.DataFrame, R: pd.DataFrame) -> pd.Series:
    """sum_i |w_t - w_{t-1}(1+r_t)| WITHOUT renormalizing (valid for time-varying gross exposure)."""
    Wf = Wc.reindex(R.index).fillna(0.0)
    drifted = (Wf.shift(1) * (1 + R.fillna(0.0))).fillna(0.0)
    return (Wf - drifted).abs().sum(axis=1)


def incr_alpha(pr: pd.Series, bases: list, freq: str, period: str = "val") -> dict:
    """Intercept of pr on [baseline strategy returns] + FF5 + UMD + STR (NW t)."""
    df = pd.concat([pr.rename("y")] + [b.rename(f"b{i}") for i, b in enumerate(bases)], axis=1, join="inner")
    df = df.join(FAC[freq][FACT], how="inner")
    df = sl(df, period)
    fcols = FACT if df[["RMW", "CMA"]].notna().mean().min() > 0.95 else ["MKT", "SMB", "HML", "UMD", "STR"]
    cols = [f"b{i}" for i in range(len(bases))] + fcols
    df = df.dropna(subset=["y"] + cols)
    if len(df) < 30:
        return {"alpha_ann": np.nan, "t": np.nan, "n": int(len(df))}
    lags = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    m = sm.OLS(df["y"], sm.add_constant(df[cols])).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"alpha_ann": float(m.params["const"] * PPY[freq]), "t": float(m.tvalues["const"]), "n": int(len(df)),
            "base_betas": [round(float(m.params[f"b{i}"]), 3) for i in range(len(bases))]}


def exante_var(W: pd.DataFrame, win: int = 63) -> pd.Series:
    """Ex-ante daily variance of the CURRENT book: var_s(w_t . r_s) over the trailing `win` trading days
    ending at the last trading day <= t (past-only)."""
    pos = DIDX.searchsorted(W.index, side="right") - 1
    Wv = W.values.astype(float)
    out = np.full(len(W), np.nan)
    Xd0 = np.nan_to_num(XD)
    for k in range(len(W)):
        p = pos[k]
        w = Wv[k]
        if p < win - 1 or not np.isfinite(w).any():
            continue
        out[k] = np.var(Xd0[p - win + 1:p + 1] @ np.nan_to_num(w), ddof=1)
    return pd.Series(out, index=W.index)


def expanding_predict(y_f: pd.Series, Z: pd.DataFrame | None, R: pd.DataFrame, skip: int, min_fit: int) -> pd.Series:
    """Past-only fitted conditional mean a_t + b_t'z_t; the OLS at formation t uses pairs (z_s, y_s) whose
    return was REALISED by t (s <= t-1-skip).  Z=None -> expanding mean."""
    idx = R.index
    y = y_f.reindex(idx).values
    T = len(idx)
    X = np.ones((T, 1)) if Z is None else np.column_stack([np.ones(T), Z.reindex(idx).values])
    k = X.shape[1]
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    Xo = np.where(ok[:, None], X, 0.0)
    yo = np.where(ok, y, 0.0)
    XtX = np.cumsum(Xo[:, :, None] * Xo[:, None, :], axis=0)
    Xty = np.cumsum(Xo * yo[:, None], axis=0)
    n = np.cumsum(ok)
    pred = np.full(T, np.nan)
    lag = 1 + skip
    Xfin = np.isfinite(X).all(1)
    ridge = 1e-8 * np.eye(k)
    for p in range(lag, T):
        q = p - lag
        if n[q] < min_fit or not Xfin[p]:
            continue
        beta = np.linalg.solve(XtX[q] + ridge, Xty[q])
        pred[p] = X[p] @ beta
    return pd.Series(pred, index=idx)


def tcrit_bonf(m: int, alpha: float = 0.05) -> float:
    return float(norm.ppf(1 - alpha / (2 * max(m, 1))))


# ============================================================================ normal-ordered Fama-MacBeth
def cs_z(M: np.ndarray) -> np.ndarray:
    mu = np.nanmean(M, 1, keepdims=True)
    sd = np.nanstd(M, 1, keepdims=True)
    return (M - mu) / np.where(sd > 0, sd, np.nan)


def fm_connected(mains: list, vertex_fn, R: pd.DataFrame, skip: int = 0, min_n: int = 20):
    """mains: DataFrames (masked to the common valid set, cross-sectionally z-scored).
    vertex_fn(z_list) -> (V, extra_list): raw vertex and extra normal-ordering regressors.
    Each period the vertex is residualized on [1, mains, extras] (Wick normal ordering) and the next-period
    return is regressed on [1, mains, extras, connected vertex].  Returns (gamma DataFrame formation-indexed,
    connected-vertex DataFrame)."""
    idx = R.index
    Ms = [m.reindex(idx).values.astype(float) for m in mains]
    ok = np.logical_and.reduce([np.isfinite(m) for m in Ms])
    Zs = [cs_z(np.where(ok, m, np.nan)) for m in Ms]
    V, extras = vertex_fn(Zs)
    Y = core.forward(R, skip).values
    T, N = V.shape
    nreg = 1 + len(Zs) + len(extras)
    E = np.full((T, N), np.nan)
    G = np.full((T, nreg + 1), np.nan)
    for t in range(T):
        o = ok[t] & np.isfinite(V[t])
        if o.sum() < min_n:
            continue
        B = np.column_stack([np.ones(o.sum())] + [z[t, o] for z in Zs] + [x[t, o] for x in extras])
        v = V[t, o]
        beta = np.linalg.lstsq(B, v, rcond=None)[0]
        e = v - B @ beta
        if np.sum(e ** 2) < 1e-10:
            continue
        E[t, o] = e
        y = Y[t, o]
        g = np.isfinite(y)
        if g.sum() < min_n:
            continue
        G[t] = np.linalg.lstsq(np.column_stack([B[g], e[g]]), y[g], rcond=None)[0]
    cols = ["const"] + [f"main{i}" for i in range(len(Zs))] + [f"extra{i}" for i in range(len(extras))] + ["vertex"]
    return pd.DataFrame(G, index=idx, columns=cols), pd.DataFrame(E, index=idx, columns=R.columns)


def fm_stats(gam: pd.DataFrame, R: pd.DataFrame, skip: int, freq: str) -> dict:
    g = realize_index(gam.dropna(), R, skip)
    out = {}
    for nm in PERIODS:
        x = sl(g, nm)
        if len(x) < 24:
            continue
        out[nm] = {c: {"mean_ann": float(x[c].mean() * PPY[freq]), "t": core.nw_tstat(x[c])} for c in x.columns
                   if c != "const"}
        out[nm]["n"] = int(len(x))
    return out


def strat(S: pd.DataFrame, R: pd.DataFrame, skip: int = 0, linear: bool = False):
    W = core.cs_linear_weights(S) if linear else core.cs_rank_weights(S)
    return W, core.portfolio_returns(W, R, skip)



# ============================================================================ figures (static PNG, Agg)
def make_figs(res: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    TXT, TXT2, GRID = "#191919", "#666666", "#e5e5e5"
    div = LinearSegmentedColormap.from_list("bgr", ["#1757ac", "#84b9f3", "#efefef", "#f39a9a", "#c92a2b"])
    rows = [("m", "io", "skip0"), ("m", "prop", "skip0"), ("m", "mom", "skip0"), ("w", "io", "skip0"),
            ("w", "prop", "skip0"), ("w", "mom", "skip0"), ("d", "io", "skip1"), ("d", "prop", "skip1"),
            ("w", "io_amp", "skip0"), ("w", "io_lag1d", "skip0"), ("w", "prop_lag1d", "skip0"), ("d", "io_amp", "skip1")]
    S = res["part1"]["slopes"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.2), sharey=True)
    for ax, nm, ttl in zip(axes, ("design", "val", "recent"), ("design <=1989", "validation 1990-2026", "recent 2015-2026")):
        M = np.array([[S[f][b][tag][z].get(nm, {}).get("t", np.nan) for z in STATES] for f, b, tag in rows])
        ax.imshow(np.clip(M, -4, 4), cmap=div, vmin=-4, vmax=4, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, "n/a" if not np.isfinite(M[i, j]) else f"{M[i, j]:+.1f}", ha="center", va="center",
                        fontsize=8, color=TXT if (not np.isfinite(M[i, j]) or abs(M[i, j]) < 3) else "#ffffff")
        ax.set_xticks(range(len(STATES)), STATES, rotation=45, ha="right", fontsize=9, color=TXT)
        ax.set_title(ttl, fontsize=11, color=TXT)
        ax.axhline(7.5, color=TXT2, lw=1)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_yticks(range(len(rows)), [f"{f}:{b}" + (" (skip1)" if tag == "skip1" else "") for f, b, tag in rows],
                       fontsize=9, color=TXT)
    fig.suptitle("E3 background-field vertices: NW t of slope b in y(t+1) = a + b z(t)  "
                 "(blue = payoff lower when z high; colour clipped at |t|=4; rows below line = diagnostics)",
                 fontsize=11, color=TXT)
    sm_ = plt.cm.ScalarMappable(cmap=div, norm=plt.Normalize(-4, 4))
    cb = fig.colorbar(sm_, ax=axes, fraction=0.02, pad=0.01)
    cb.set_label("NW t-stat", color=TXT2)
    fig.savefig(core.RESULTS / "fig_E3_background_slopes.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # FM connected-vertex t-stats (parts 2 and 3)
    names, vals = [], []
    for k, v in res["part2"].items():
        b_ = next(bb for bb in ("io", "prop", "mom") if k.startswith(bb))
        names.append(f"m: {b_} x {k[len(b_) + 1:]}")
        vals.append([v["fm"].get(nm, {}).get("vertex", {}).get("t", np.nan) for nm in ("design", "val", "recent")])
    for k, v in res["part3"].items():
        if "fm" not in v or k.endswith("skip0"):
            continue
        names.append(k.replace(":own x ", ": own x "))
        vals.append([v["fm"].get(nm, {}).get("vertex", {}).get("t", np.nan) for nm in ("design", "val", "recent")])
    V = np.array(vals)
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(names) + 1.6))
    y = np.arange(len(names))
    h = 0.26
    cols = ["#257de0", "#f47230", "#00b894"]
    for j, (lab, c) in enumerate(zip(("design <=1989", "validation 1990-2026", "recent 2015-2026"), cols)):
        ax.barh(y + (j - 1) * h, V[:, j], height=h * 0.9, color=c, label=lab, edgecolor="white", linewidth=1)
    tc = res["multiple_testing"]["P2_P3_fm"]["bonferroni_tcrit_5pct"]
    for x_, ls in ((1.96, ":"), (-1.96, ":"), (tc, "--"), (-tc, "--")):
        ax.axvline(x_, color=TXT2, lw=1, ls=ls)
    ax.axvline(0, color=TXT, lw=0.8)
    ax.set_yticks(y, names, fontsize=8, color=TXT)
    ax.invert_yaxis()
    ax.set_xlabel(f"NW t of the normal-ordered (connected) vertex coefficient   (dotted |t|=1.96, dashed Bonferroni "
                  f"{tc:.2f})", fontsize=9, color=TXT2)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.set_title("E3 asset-specific and own x peer vertices (Fama-MacBeth, Wick normal-ordered)", fontsize=10, color=TXT)
    fig.savefig(core.RESULTS / "fig_E3_fm_vertices.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

# ============================================================================ main
def main():
    res = {"meta": {"experiment": "E3 vertices_industry", "universe": "FF49 VW excess returns",
                    "periods": PERIODS, "z_minp": Z_MINP, "fit_minp": FIT_MINP, "states": STATES,
                    "notes": ["Managed books (c_t = fitted mean / ex-ante variance) are multiplied by ONE ex-post constant "
                              "so their full-sample vol equals the unmanaged book's (units of alpha/turnover only; Sharpe, "
                              "t-stats and break-even costs are invariant to it).",
                              "IO network: BEA tables 1997-2023; formation year Y uses table min(max(Y-2,1997),2023) "
                              "-> design period (<=1989) uses the 1997 table (look-ahead on network structure).",
                              "anti / anti_xfit computed on all industries with complete daily data in the trailing "
                              "252d window (40-43 industries before 1964, 49 from 1970)."]}}

    # ---------------------------------------------------------------- states
    stD = daily_states()
    ST = {"d": stD, "w": stD.resample("W-FRI").last().reindex(Rw.index),
          "m": stD.resample("ME").last().reindex(Rm.index)}
    ZS = {f: expanding_z(ST[f][STATES], Z_MINP[f]) for f in ST}
    res["state_corr_m_val"] = sl(ST["m"][STATES], "val").corr().round(2).to_dict()
    log("states ready")

    # ---------------------------------------------------------------- PART 0: 2-point baselines
    SIG, BETA = {}, {}
    for f in ("m", "w", "d"):
        R = RET[f]
        SIG[f] = {"io": io_signal(R), "prop": prop_signal(R, f)}
        if f != "d":
            SIG[f]["mom"] = mom_signal(R, f)
        eps, BETA[f] = amputate(R, f)
        SIG[f]["io_amp"] = io_signal(eps)            # diagnostic: IO signal on market-amputated legs
    SIG["w"]["io_lag1d"] = lag1d_weekly(io_signal)   # diagnostic: weekly with a 1-day implementation lag
    SIG["w"]["prop_lag1d"] = lag1d_weekly(lambda X: prop_signal(X, "w"))
    log("signals ready")
    BASE = {}          # BASE[f][b] = dict(W, skip -> (formation returns, realised returns))
    res["bases"] = {}
    for f in ("m", "w", "d"):
        R = RET[f]
        BASE[f], res["bases"][f] = {}, {}
        for b, S in SIG[f].items():
            W = core.cs_rank_weights(S)
            BASE[f][b] = {"W": W}
            res["bases"][f][b] = {}
            for skip in ((0, 1) if f == "d" else (0,)):
                yf = core.portfolio_returns(W, R, skip, index_by="formation")
                yr = core.portfolio_returns(W, R, skip)
                chk = realize_index(yf, R, skip)
                assert np.allclose(chk.values, yr.reindex(chk.index).values), "label alignment"
                BASE[f][b][skip] = (yf, yr)
                res["bases"][f][b][f"skip{skip}"] = summarize(yr, f, W=W, R=R)
            count("P0" if b not in DIAG_BASES else "P0_diag", f"base_{b}", f, "2-point baseline")
            s0 = res["bases"][f][b]["skip1" if f == "d" else "skip0"]
            log(f"base {f} {b:4s}", " | ".join(f"{k}:SR={v['sharpe']:.2f},t_a={v['alpha_t']:.2f}"
                                               for k, v in s0.items()))
            if f == "d":
                v0 = res["bases"][f][b]["skip0"]["val"]
                log(f"       (daily skip0 val SR={v0['sharpe']:.2f} -- stale-price contaminated)")

    # ---------------------------------------------------------------- PART 1: background-field vertices
    P1 = {"slopes": {}, "joint": {}, "managed": {}}
    SER = {}   # realised return series of unmanaged / vol-managed / z-managed books
    for f in ("m", "w", "d"):
        R = RET[f]
        P1["slopes"][f], P1["joint"][f], P1["managed"][f] = {}, {}, {}
        for b in BASE[f]:
            W = BASE[f][b]["W"]
            v = exante_var(W)
            P1["slopes"][f][b], P1["managed"][f][b] = {}, {}
            for skip in ((0, 1) if f == "d" else (0,)):
                yf, yr = BASE[f][b][skip]
                dfz = realize_index(pd.concat([yf.rename("y"), ZS[f]], axis=1), R, skip)
                tag = f"skip{skip}"
                P1["slopes"][f][b][tag] = {}
                for z in STATES:
                    row = {}
                    for nm in ("full", "design", "val", "recent"):
                        m, n = ols_nw(sl(dfz["y"], nm), sl(dfz[[z]], nm))
                        if m is None:
                            continue
                        row[nm] = {"a": float(m.params[0]), "b": float(m.params[1]), "t": float(m.tvalues[1]),
                                   "n": n, "b_over_mean": float(m.params[1] / abs(sl(dfz["y"], nm).mean()))}
                    P1["slopes"][f][b][tag][z] = row
                    evidence = (f != "d") or skip == 1
                    if evidence:
                        fam_ = "P1_slopes" if b not in DIAG_BASES else "P1_diag_slopes"
                        count("P1" if b not in DIAG_BASES else "P1_diag", f"slope_{b}_{z}", f,
                              "background-field slope")
                        TESTS.append({"family": fam_, "name": f"{f}:{b}x{z}",
                                      "t_design": row.get("design", {}).get("t", np.nan),
                                      "t_val": row.get("val", {}).get("t", np.nan),
                                      "t_recent": row.get("recent", {}).get("t", np.nan)})
                # joint
                jr = {}
                for nm in ("full", "design", "val", "recent"):
                    m, n = ols_nw(sl(dfz["y"], nm), sl(dfz[JOINT_STATES], nm))
                    if m is not None:
                        jr[nm] = {"t": dict(zip(JOINT_STATES, np.round(m.tvalues[1:], 2).tolist())),
                                  "r2": float(m.rsquared), "n": n}
                P1["joint"].setdefault(f, {}).setdefault(b, {})[tag] = jr
                if (f != "d") or skip == 1:
                    count("P1" if b not in DIAG_BASES else "P1_diag", f"joint_{b}", f,
                          "background-field joint regression")

                # managed books (vol-managed baseline + one per state + joint)
                if f == "d" and skip == 0:
                    continue   # managed daily books evaluated with skip=1 only (skip=0 slopes reported above)
                pred0 = expanding_predict(yf, None, R, skip, FIT_MINP[f])
                c0 = pred0 / v
                m0_f = (c0 * yf.reindex(R.index)).dropna()
                m0_r = realize_index(m0_f, R, skip)
                # units only: one ex-post constant matches the unmanaged book's volatility (Sharpe, t, BE unchanged)
                k0 = yr.reindex(m0_r.index).std() / m0_r.std()
                c0, m0_f, m0_r = c0 * k0, m0_f * k0, m0_r * k0
                count("P1" if b not in DIAG_BASES else "P1_diag", f"volmanaged_{b}", f, "vol-managed baseline")
                to0_r = realize_index(raw_turnover(W.mul(c0, axis=0), R), R, skip)
                unm_r = yr
                man = {}
                SER.setdefault(f, {}).setdefault(b, {})["unmanaged"] = unm_r
                SER[f][b]["volmanaged"] = m0_r
                for z in (STATES + ["joint"]) if b not in DIAG_BASES else ["joint"]:
                    Zin = ZS[f][JOINT_STATES] if z == "joint" else ZS[f][[z]]
                    pred = expanding_predict(yf, Zin, R, skip, FIT_MINP[f])
                    c = pred / v
                    mz_f = (c * yf.reindex(R.index)).dropna()
                    mz_r = realize_index(mz_f, R, skip)
                    kz = yr.reindex(mz_r.index).std() / mz_r.std()     # units only (see k0)
                    c, mz_f, mz_r = c * kz, mz_f * kz, mz_r * kz
                    common = mz_r.index.intersection(m0_r.index).intersection(unm_r.index)
                    mz_r, a0, u0 = mz_r.loc[common], m0_r.loc[common], unm_r.loc[common]
                    Wc = W.mul(c, axis=0)
                    to_r = realize_index(raw_turnover(Wc, R), R, skip)
                    entry = {"frac_short": float((c.loc[mz_f.index] < 0).mean())}
                    c_r = realize_index(c.abs(), R, skip)
                    for nm in ("full", "val", "recent"):
                        x, xa, xu = sl(mz_r, nm), sl(a0, nm), sl(u0, nm)
                        if len(x) < 24:
                            continue
                        to = to_r.reindex(x.index).mean()
                        entry[nm] = {"turnover_per_unit_gross": float(to / c_r.reindex(x.index).mean()),
                                     "turnover": float(to), "mean_ann": float(x.mean() * PPY[f]),
                                     "vol_ann": float(x.std() * np.sqrt(PPY[f])),
                                     "sr_managed": float(x.mean() / x.std() * np.sqrt(PPY[f])),
                                     "sr_volmanaged": float(xa.mean() / xa.std() * np.sqrt(PPY[f])),
                                     "sr_unmanaged": float(xu.mean() / xu.std() * np.sqrt(PPY[f])),
                                     "t_managed": core.nw_tstat(x),
                                     "breakeven_bps": float(x.mean() / to * 1e4) if to > 0 else np.nan,
                                     "n": int(len(x))}
                        if nm != "full":
                            entry[nm]["incr_vs_unm"] = incr_alpha(x, [xu], f, nm)
                            entry[nm]["incr_vs_unm_vol"] = incr_alpha(x, [xu, xa], f, nm)
                            entry[nm]["ff"] = core.factor_alpha(x, f)
                    man[z] = entry
                    SER[f][b][f"managed_{z}"] = mz_r
                    count("P1" if b not in DIAG_BASES else "P1_diag", f"managed_{b}_{z}", f,
                          "background-field managed book")
                # also the vol-managed baseline itself vs unmanaged
                common = m0_r.index.intersection(unm_r.index)
                vm = {}
                for nm in ("full", "val", "recent"):
                    xa, xu = sl(m0_r.loc[common], nm), sl(unm_r.loc[common], nm)
                    if len(xa) < 24:
                        continue
                    to = to0_r.reindex(xa.index).mean()
                    c0_r = realize_index(c0.abs(), R, skip)
                    vm[nm] = {"turnover": float(to), "mean_ann": float(xa.mean() * PPY[f]),
                              "vol_ann": float(xa.std() * np.sqrt(PPY[f])),
                              "sr_volmanaged": float(xa.mean() / xa.std() * np.sqrt(PPY[f])),
                              "sr_unmanaged": float(xu.mean() / xu.std() * np.sqrt(PPY[f])),
                              "t_volmanaged": core.nw_tstat(xa),
                              "turnover_per_unit_gross": float(to / c0_r.reindex(xa.index).mean()),
                              "breakeven_bps": float(xa.mean() / to * 1e4),
                              "ff": core.factor_alpha(xa, f) if nm != "full" else None,
                              "incr_vs_unm": incr_alpha(xa, [xu], f, nm) if nm != "full" else None}
                # robustness of the lower-order (vol-managed) dressing: drop the 2008-07..2009-12 crash/rebound
                xa = sl(m0_r.loc[common], "val")
                keep = (xa.index < "2008-07-01") | (xa.index > "2009-12-31")
                vm["val_ex_2008_09"] = {"incr_vs_unm": incr_alpha(xa[keep], [unm_r.loc[common]], f, "val"),
                                        "sr_volmanaged": float(xa[keep].mean() / xa[keep].std() * np.sqrt(PPY[f])),
                                        "sr_unmanaged": float(sl(unm_r.loc[common], "val")[keep].mean() /
                                                              sl(unm_r.loc[common], "val")[keep].std() * np.sqrt(PPY[f]))}
                cc = c0.dropna().abs()
                vm["leverage_dispersion"] = {"p50": float(cc.median()), "p95_over_p50": float(cc.quantile(.95) / cc.median()),
                                             "max_over_p50": float(cc.max() / cc.median())}
                man["_volmanaged_baseline"] = vm
                P1["managed"][f][b] = man
            log(f"P1 {f} {b}: val slope t = " + ", ".join(
                f"{z}:{P1['slopes'][f][b]['skip1' if f == 'd' else 'skip0'][z].get('val', {}).get('t', np.nan):+.1f}"
                for z in STATES))
    # ---- mechanism diagnostic: is the IO 'vertex' with |market move| a disconnected diagram
    #      (book beta x market autocorrelation)?  y = y_mkt + y_res, y_mkt = (sum_i w_i beta_i) r_m,t+1+skip
    MECH = {}
    for f, skip in (("w", 0), ("d", 1), ("m", 0)):
        R = RET[f]
        mk = FAC[f]["MKT"].reindex(R.index)
        ar = {nm: float(sl(pd.concat([mk, mk.shift(1)], axis=1).dropna(), nm).corr().iloc[0, 1])
              for nm in ("design", "val", "recent")}
        for b in ("io", "io_amp"):
            W = BASE[f][b]["W"]
            yf, _ = BASE[f][b][skip]
            bb = (W * BETA[f].reindex(W.index)).sum(axis=1, min_count=1)
            y_mkt = (bb * mk.shift(-(1 + skip))).reindex(yf.index)
            df = pd.concat([yf.rename("y"), y_mkt.rename("y_mkt"), (yf - y_mkt).rename("y_res"),
                            bb.rename("book_beta"), mk.rename("mkt_t"), ZS[f]["mabs"]], axis=1)
            df = realize_index(df, R, skip)
            out = {"mkt_autocorr": ar}
            for nm in ("design", "val", "recent"):
                d = sl(df, nm)
                row = {"corr(book_beta_t, r_m_t)": float(d[["book_beta", "mkt_t"]].corr().iloc[0, 1]),
                       "share_var_y_mkt": float(d["y_mkt"].var() / d["y"].var())}
                for col in ("y", "y_mkt", "y_res"):
                    m, n = ols_nw(d[col], d[["mabs"]])
                    row[f"t_{col}_on_mabs"] = float(m.tvalues[1]) if m is not None else np.nan
                    row[f"sr_{col}"] = float(d[col].mean() / d[col].std() * np.sqrt(PPY[f]))
                out[nm] = row
            MECH[f"{f}:{b}"] = out
        log(f"MECH {f}: mkt AR1 design/val/recent = {ar['design']:+.3f}/{ar['val']:+.3f}/{ar['recent']:+.3f}; "
            f"io: t(y_mkt~mabs) val={MECH[f + ':io']['val']['t_y_mkt_on_mabs']:+.2f}, "
            f"t(y_res~mabs) val={MECH[f + ':io']['val']['t_y_res_on_mabs']:+.2f}; "
            f"corr(bookbeta,r_m)={MECH[f + ':io']['val']['corr(book_beta_t, r_m_t)']:+.2f}")
    P1["mechanism_io_mabs"] = MECH
    res["part1"] = P1

    # ---------------------------------------------------------------- PART 2: asset-specific vertices (monthly FM)
    R = Rm
    nf = core.load("ind49_nfirms_m").reindex(R.index)
    nf = nf.where(nf > 0)
    sz = core.load("ind49_size_m").reindex(R.index)
    sz = sz.where(sz > 0)
    vol63 = Rd.rolling(63, min_periods=50).std().resample("ME").last().reindex(R.index)
    XCH = {"vol": vol63.where(R.notna()), "lsize": np.log(nf * sz).where(R.notna()),
           "lnfirms": np.log(nf).where(R.notna()), "ret1m": R}
    P2 = {}
    VSER = {}
    for b in ("io", "prop", "mom"):
        s = SIG["m"][b]
        for xn, x in XCH.items():
            gam, E = fm_connected([s, x], lambda Z: (Z[0] * Z[1], []), R, 0)
            st = fm_stats(gam, R, 0, "m")
            Wv, pv = strat(E, R, 0, linear=True)
            _, pb = strat(s, R)
            _, px = strat(x, R)
            perf_v = summarize(pv, "m", W=Wv, R=R)
            incr = {nm: incr_alpha(pv, [pb, px], "m", nm) for nm in ("design", "val", "recent")}
            P2[f"{b}x{xn}"] = {"fm": st, "strategy": perf_v, "incr": incr}
            VSER[f"{b}x{xn}"] = (Wv, pv)
            count("P2", f"fm_{b}x{xn}", "m", "asset-specific vertex FM")
            count("P2", f"strat_{b}x{xn}", "m", "asset-specific vertex strategy")
            TESTS.append({"family": "P2_P3_fm", "name": f"m:{b}x{xn}",
                          "t_design": st.get("design", {}).get("vertex", {}).get("t", np.nan),
                          "t_val": st.get("val", {}).get("vertex", {}).get("t", np.nan),
                          "t_recent": st.get("recent", {}).get("vertex", {}).get("t", np.nan)})
            log(f"P2 {b}x{xn:7s} FM vertex t: design={st.get('design', {}).get('vertex', {}).get('t', np.nan):+.2f} "
                f"val={st['val']['vertex']['t']:+.2f} recent={st['recent']['vertex']['t']:+.2f} | strat val SR="
                f"{perf_v['val']['sharpe']:.2f} incr_t(val)={incr['val']['t']:+.2f}")
    res["part2"] = P2

    # ---------------------------------------------------------------- PART 3: own x peer vertices
    P3 = {}
    for f, skip in (("m", 0), ("w", 0), ("d", 0), ("d", 1)):
        R = RET[f]
        if not (f == "d" and skip == 1):
            peers = {"io": SIG[f]["io"], "knn": knn_peer(R)}
        for pn, peer in peers.items():
            own = R.where(peer.notna())
            for form in ("product", "agree"):
                key = f"{f}:own x {pn}:{form}" + (f":skip{skip}" if f == "d" else "")
                if f == "m" and pn == "io" and form == "product":
                    # identical (symmetric normal-ordered product) to part-2 io x ret1m: not re-counted
                    P3[key] = {"same_as": "part2 io x ret1m"}
                    continue
                if form == "product":
                    vfn = lambda Z: (Z[0] * Z[1], [])  # noqa: E731
                else:
                    vfn = lambda Z: (Z[0] * np.sign(Z[0] * Z[1]), [np.sign(Z[0] * Z[1])])  # noqa: E731
                gam, E = fm_connected([own, peer], vfn, R, skip)
                st = fm_stats(gam, R, skip, f)
                Wv, pv = strat(E, R, skip, linear=True)
                _, po = strat(own, R, skip)
                _, pp = strat(peer, R, skip)
                perf_v = summarize(pv, f, W=Wv, R=R)
                incr = {nm: incr_alpha(pv, [po, pp], f, nm) for nm in ("design", "val", "recent")}
                P3[key] = {"fm": st, "strategy": perf_v, "incr": incr}
                if f == "d" and skip == 0:   # stale-price contaminated reference: reported, not a test
                    log(f"P3 {key:30s} (contaminated) FM vertex t val={st['val']['vertex']['t']:+.2f} "
                        f"strat val SR={perf_v['val']['sharpe']:.2f}")
                    continue
                VSER[key] = (Wv, pv)
                count("P3", f"fm_{key}", f, "own x peer vertex FM")
                count("P3", f"strat_{key}", f, "own x peer vertex strategy")
                TESTS.append({"family": "P2_P3_fm", "name": key,
                              "t_design": st.get("design", {}).get("vertex", {}).get("t", np.nan),
                              "t_val": st.get("val", {}).get("vertex", {}).get("t", np.nan),
                              "t_recent": st.get("recent", {}).get("vertex", {}).get("t", np.nan)})
                log(f"P3 {key:30s} FM vertex t: design={st['design']['vertex']['t']:+.2f} val="
                    f"{st['val']['vertex']['t']:+.2f} recent={st['recent']['vertex']['t']:+.2f} | main t(val) own="
                    f"{st['val']['main0']['t']:+.2f} peer={st['val']['main1']['t']:+.2f} | strat val SR="
                    f"{perf_v['val']['sharpe']:.2f} incr_t={incr['val']['t']:+.2f}")
    res["part3"] = P3

    # ---------------------------------------------------------------- PLACEBOS / sanity checks
    PL = {}
    # (a) random signal -> rank long-short (monthly & weekly)
    for f in ("m", "w"):
        R = RET[f]
        S = pd.DataFrame(RNG.standard_normal(R.shape), index=R.index, columns=R.columns).where(R.notna())
        W, pr = strat(S, R)
        PL[f"random_signal_{f}"] = summarize(pr, f, W=W, R=R)
    # (b) random z: distribution of slope t-stats for each base (full sample), 200 draws
    rz = {}
    for f in ("m", "w"):
        R = RET[f]
        for b in ("io", "prop", "mom"):
            yf, _ = BASE[f][b][0]
            ts = []
            for _ in range(200):
                zr = pd.Series(RNG.standard_normal(len(yf)), index=yf.index, name="z")
                m, _ = ols_nw(yf, zr.to_frame())
                ts.append(float(m.tvalues[1]))
            ts = np.array(ts)
            rz[f"{f}_{b}"] = {"mean_t": float(ts.mean()), "sd_t": float(ts.std()),
                              "frac_abs_t_gt_1.96": float((np.abs(ts) > 1.96).mean())}
    PL["random_z_slope_t"] = rz
    # (c) random characteristic x in the normal-ordered FM (s = monthly momentum), 100 draws
    ts = []
    for _ in range(100):
        xr = pd.DataFrame(RNG.standard_normal(Rm.shape), index=Rm.index, columns=Rm.columns).where(Rm.notna())
        gam, _ = fm_connected([SIG["m"]["mom"], xr], lambda Z: (Z[0] * Z[1], []), Rm, 0)
        g = realize_index(gam.dropna(), Rm, 0)["vertex"]
        ts.append(core.nw_tstat(g))
    ts = np.array(ts)
    PL["random_x_fm_vertex_t"] = {"mean_t": float(ts.mean()), "sd_t": float(ts.std()),
                                  "frac_abs_t_gt_1.96": float((np.abs(ts) > 1.96).mean())}
    # (d) positive control for alignment: the SAME regression with z_{t+1} (look-ahead by construction)
    pc = {}
    for b in ("mom", "io"):
        yf, _ = BASE["m"][b][0]
        dfz = realize_index(pd.concat([yf.rename("y"), ZS["m"]], axis=1), Rm, 0)
        zlead = ZS["m"].reindex(dfz.index)     # state measured at the realisation date (contemporaneous)
        for z in ("rv21", "msign"):
            m1, _ = ols_nw(dfz["y"], dfz[[z]])
            m2, _ = ols_nw(dfz["y"], zlead[[z]])
            pc[f"{b}_{z}"] = {"t_lagged_z(valid)": float(m1.tvalues[1]), "t_contemp_z(lookahead)": float(m2.tvalues[1])}
    # look-ahead 'cheat' controls: z = sign of the realised payoff (must be hugely significant) vs its lag
    yf, _ = BASE["m"]["mom"][0]
    yr_ = realize_index(yf, Rm, 0)
    m_c, _ = ols_nw(yr_, np.sign(yr_).rename("cheat").to_frame())
    m_l, _ = ols_nw(yr_, np.sign(yr_.shift(1)).rename("lag").to_frame())
    pc["cheat_sign_of_realised_payoff_t"] = float(m_c.tvalues[1])
    pc["lagged_sign_of_payoff_t"] = float(m_l.tvalues[1])
    Yf = core.forward(Rm, 0)
    cheat_V = np.sign(Yf.sub(Yf.mean(axis=1), axis=0))
    gam, _ = fm_connected([SIG["m"]["mom"], cheat_V], lambda Z: (Z[0] * Z[1], []), Rm, 0)
    pc["fm_cheat_main_t(x=sign of next return)"] = core.nw_tstat(realize_index(gam.dropna(), Rm, 0)["main1"])
    PL["alignment_positive_control"] = pc
    # (e) daily IO base with a 2-day-old signal (skip=1) vs same-day (skip=0) is reported in res['bases']['d']
    res["placebo"] = PL
    log("placebos:", {k: (round(v["full"]["sharpe"], 2) if "full" in v else None)
                      for k, v in PL.items() if k.startswith("random_signal")},
        "random-z sd(t):", {k: round(v["sd_t"], 2) for k, v in rz.items()},
        "random-x FM sd(t):", round(PL["random_x_fm_vertex_t"]["sd_t"], 2))

    # ---------------------------------------------------------------- multiple testing
    fam = {}
    for famname in ("P1_slopes", "P1_diag_slopes", "P2_P3_fm"):
        T_ = [t for t in TESTS if t["family"] == famname]
        m = len(T_)
        tc = tcrit_bonf(m)
        surv = [t for t in T_ if np.isfinite(t["t_val"]) and abs(t["t_val"]) > tc]
        consistent = [t for t in T_ if np.isfinite(t["t_val"]) and abs(t["t_val"]) > 2.0 and
                      (not np.isfinite(t["t_design"]) or np.sign(t["t_design"]) == np.sign(t["t_val"])) and
                      np.sign(t["t_recent"]) == np.sign(t["t_val"])]
        fam[famname] = {"m_tests": m, "bonferroni_tcrit_5pct": tc, "survivors_val": surv,
                        "val_t_gt2_sign_consistent": consistent,
                        "expected_false_|t|>2_under_null": round(m * 0.0455, 1)}
    mall = len(TESTS)
    fam["all_tests"] = {"m_tests": mall, "bonferroni_tcrit_5pct": tcrit_bonf(mall)}
    res["multiple_testing"] = fam
    res["tests"] = TESTS
    res["variants"] = {"n_variants_tried": len(VARIANTS),
                       "by_part": pd.Series([v["part"] for v in VARIANTS]).value_counts().to_dict()}
    res["runtime_sec"] = time.time() - T0
    core.save_json(res, NAME)
    try:
        make_figs(res)
    except Exception as exc:  # figures are optional
        log("figure error:", repr(exc))
    log(f"saved results/{NAME}.json; n_variants={len(VARIANTS)}; tests={mall}; "
        f"Bonferroni tcrit P1={fam['P1_slopes']['bonferroni_tcrit_5pct']:.2f} "
        f"FM={fam['P2_P3_fm']['bonferroni_tcrit_5pct']:.2f}")
    for famname in ("P1_slopes", "P1_diag_slopes", "P2_P3_fm"):
        log(famname, "survivors:", [(t["name"], round(t["t_val"], 2)) for t in fam[famname]["survivors_val"]])
        log(famname, "|t_val|>2 & sign-consistent:",
            [(t["name"], round(t["t_design"], 1) if np.isfinite(t["t_design"]) else None, round(t["t_val"], 1),
              round(t["t_recent"], 1)) for t in fam[famname]["val_t_gt2_sign_consistent"]])
    return res


if __name__ == "__main__":
    main()
