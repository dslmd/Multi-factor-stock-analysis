#!/usr/bin/env python3
"""E5 rg_flow -- renormalization-group flow of predictive couplings.

(a) TIME coarse-graining.  Non-overlapping h-day compounded excess returns, h in {1,2,5,10,21,63,126,252}
    trading days, for the 49 VW industries, the 10 VW size deciles and the 25 VW size-BM portfolios.
    'Running couplings' per subperiod (1926-62, 1963-89, 1990-2026, 2015-26):
      (i)   mean own lag-1 autocorrelation (raw and cross-sectionally demeaned = 'relative' returns),
      (ii)  cross lead-lag strength: Frobenius norm of the off-diagonal lag-1 correlation matrix vs a
            circular-shift null, split into symmetric / antisymmetric parts; Lo-MacKinlay decomposition of
            the linear relative-strength profit into own (self-propagator), cross (exchange) and
            mean-dispersion (tadpole) terms,
      (iii) variance ratios VR(h) of the market and of equal-weight portfolio averages (robust LM z),
      (iv)  OOS performance of the rolling ridge propagator (parts full/diag/offdiag/anti, window = 10y of
            h-periods, refit every period [every 5 days for h=1], ridge lam chosen on <=1989 by net Sharpe)
            and of own momentum (signal = last h-period return).  For h >= 21 every statistic is averaged
            over 4 phase offsets of the block grid.  skip0 = trade at the block-end close; skip1 = trade one
            DAY later (1-day implementation lag; guards against stale prices at every h).
(b) CROSS-SECTIONAL coarse-graining 49 -> 30 -> 17 -> 12 industries at h = 5, 21.
(c) Meshulam-Bialek phenomenological RG on S&P1500 stocks (rolling 2-year windows, 2000-2026).
(d) h* = argmax design-period (<=1989) net-of-cost Sharpe per strategy family, and its validation;
    cross-horizon incremental alpha on phase-averaged daily series.
(e) staleness diagnostics: Sharpe vs implementation lag (0,1,2,3,5,10 days) and re-runs without the most
    illiquid portfolios (size deciles 1-2, smallest-size row of the 5x5).
(p) placebo/equivalence: multi-lam propagator == diagrams.rolling_propagator_forecast, perf_block == core.perf
    at h=1, iid random signals at h = 1, 5, 21, 252.
Outputs: results/E5_rg_flow.json (without part_c windows[].vix_mean; the full copy with it is written to
         data/private_results/E5_rg_flow.json), fig_E5_running_couplings.png, fig_E5_lomac_decomposition.png,
         fig_E5_xs_coarse_graining.png, fig_E5_meshulam_bialek.png, fig_E5_hstar_net_sharpe.png
         (fig_E5_meshulam_bialek.png is written to data/private_results/figures/, not results/: it was
         withdrawn from the public tree by the data-terms audit of 2027-01-02)

Run:  cd research/feynman_alpha && timeout 1500 python3 experiments/E5_rg_flow.py [--parts p,a,b,c,d,e]
      [--force a,c] [--no-cache]      (intermediate pickles are cached in data/cache_E5/ or $E5_CACHE_DIR;
      ~5-8 min from scratch)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # small matrices + shared 4-core box: threaded BLAS only adds contention

import argparse  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message=".*Sorting by default when concatenating.*")
warnings.filterwarnings("ignore", category=FutureWarning)
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402
from data_terms import private_figure, private_path  # noqa: E402
import diagrams  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

H_GRID = [1, 2, 5, 10, 21, 63, 126, 252]
LAMS = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 1000.0]
PARTS = ["full", "diag", "offdiag", "anti"]
FAMILIES = ["PROP_full", "PROP_diag", "PROP_offdiag", "PROP_anti", "MOM"]
COST_BP = 10.0          # one-way cost used for lam / h* selection (industry & portfolio ETFs ~5-10bp)
N_NULL = 100            # circular-shift null replicates
PERIODS = {"full": ("1926-07-01", "2026-12-31"),
           "1926-1962": ("1926-07-01", "1962-12-31"),
           "1963-1989": ("1963-01-01", "1989-12-31"),
           "design": ("1926-07-01", "1989-12-31"),
           "1990-2026": ("1990-01-01", "2026-12-31"),
           "2015-2026": ("2015-01-01", "2026-12-31")}
DESC_PERIODS = ["1926-1962", "1963-1989", "1990-2026", "2015-2026"]
CACHE = Path(os.environ.get("E5_CACHE_DIR", ROOT / "data" / "cache_E5"))   # intermediate pickles; data/ is git-ignored
RNG_SEED = 20261230
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# ============================================================================ data
def load_universes() -> dict[str, pd.DataFrame]:
    rf = core.factors("d")["RF"]
    U = {"ind49": core.industries(49, "vw", "d")}
    for n in (30, 17, 12):
        U[f"ind{n}"] = core.industries(n, "vw", "d")
    me = core.load("me_vw_d")
    dec = ["Lo 10"] + [f"Dec {i}" for i in range(2, 10)] + ["Hi 10"]
    U["size10"] = me[dec].sub(rf.reindex(me.index), axis=0)
    sbm = core.load("sbm25_vw_d")
    U["sbm25"] = sbm.sub(rf.reindex(sbm.index), axis=0)
    return U


def make_blocks(D: np.ndarray, h: int, offset: int):
    """Non-overlapping h-day compounded returns starting at day `offset`.  NaN if any day missing."""
    T = D.shape[0]
    K = (T - offset) // h
    X = D[offset: offset + K * h].reshape(K, h, -1)
    B = np.prod(1.0 + X, axis=1) - 1.0
    end_idx = offset + (np.arange(K) + 1) * h - 1
    return B, end_idx


def aligned_shift_blocks(D, h, offset, K):
    """Blocks of phase offset+1 (= one-day-later holding windows), padded to K rows."""
    B1, e1 = make_blocks(D, h, offset + 1)
    out = np.full((K, D.shape[1]), np.nan)
    e = np.full(K, -1)
    k = min(K, B1.shape[0])
    out[:k] = B1[:k]
    e[:k] = e1[:k]
    return out, e


def phase_offsets(h):
    P = 1 if h <= 10 else 4
    return [int(round(p * h / P)) for p in range(P)]


# ============================================================================ statistics helpers
def nw_se(x, lags=None):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return np.nan
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    e = x - x.mean()
    s = e @ e / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return float(np.sqrt(max(s, 0) / n))


def ols_hac(y, X, lags=None):
    """OLS with Bartlett/Newey-West covariance (matches statsmodels cov_type='HAC', no df correction)."""
    n, k = X.shape
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ (X.T @ y)
    u = y - X @ b
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for l in range(1, lags + 1):
        G = Xu[l:].T @ Xu[:-l]
        S += (1 - l / (lags + 1)) * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.clip(np.diag(V), 1e-300, None))
    yc = y - y.mean()
    r2 = 1 - (u @ u) / (yc @ yc) if yc @ yc > 0 else np.nan
    return b, b / se, r2


def alpha_reg(y: pd.Series, F: pd.DataFrame, ppy: float, use_str: bool, extra: pd.DataFrame | None = None):
    """Factor alpha like core.factor_alpha (RMW/CMA only if >95% available), optional extra regressors."""
    df = pd.concat([y.rename("y"), F], axis=1, join="inner")
    if extra is not None:
        df = pd.concat([df, extra], axis=1, join="inner")
    df = df.dropna(subset=["y", "MKT", "SMB", "HML"])
    cols = ["MKT", "SMB", "HML"]
    if len(df) and df[["RMW", "CMA"]].notna().mean().min() > 0.95:
        cols += ["RMW", "CMA"]
    cols += ["UMD"] + (["STR"] if use_str else [])
    if extra is not None:
        cols += list(extra.columns)
    df = df.dropna(subset=cols)
    if len(df) < 30:
        return {"alpha_ann": np.nan, "alpha_t": np.nan, "n": int(len(df))}
    X = np.column_stack([np.ones(len(df)), df[cols].values])
    b, t, r2 = ols_hac(df["y"].values, X)
    out = {"alpha_ann": float(b[0] * ppy), "alpha_t": float(t[0]), "r2": float(r2), "n": int(len(df)),
           "model": "+".join(cols)}
    if extra is not None:
        for j, c in enumerate(extra.columns):
            out[f"beta_{c}"] = float(b[1 + cols.index(c)])
            out[f"t_{c}"] = float(t[1 + cols.index(c)])
    return out


def perf_block(pr: pd.Series, to: pd.Series, F: pd.DataFrame, h: int) -> dict:
    """core.perf analogue for h-day block returns (ppy = 252/h).  `to` = turnover of the trade that set up
    the position realised at each date.  Alpha: FF5(+RMW/CMA if available)+UMD(+STR for h<21; the daily
    STR factor is formed DAILY, so it is not a meaningful control for monthly+ holding periods) and a
    common 6-factor model without STR for all h."""
    pr = pr.dropna()
    ppy = 252.0 / h
    n = len(pr)
    if n < 8:
        return {"n": n}
    m, s = pr.mean(), pr.std()
    tom = float(to.reindex(pr.index).mean())
    out = {"start": str(pr.index.min().date()), "end": str(pr.index.max().date()), "n": int(n),
           "mean_ann": float(m * ppy), "vol_ann": float(s * np.sqrt(ppy)),
           "sharpe": float(m / s * np.sqrt(ppy)) if s > 0 else np.nan,
           "t_nw": float(m / nw_se(pr.values)) if n >= 10 else np.nan,
           "turnover_per_period": tom,
           "breakeven_bps": float(m / tom * 1e4) if tom > 0 else np.nan}
    cum = (1 + pr).cumprod()
    out["max_dd"] = float((cum / cum.cummax() - 1).min())
    for c in (5, 10, 20):
        out[f"sr_net{c}"] = float((m - c * 1e-4 * tom) / s * np.sqrt(ppy)) if s > 0 else np.nan
    a = alpha_reg(pr, F, ppy, use_str=(h < 21))
    out.update({"alpha_ann": a.get("alpha_ann"), "alpha_t": a.get("alpha_t"), "alpha_model": a.get("model"),
                "alpha_n": a.get("n")})
    a6 = alpha_reg(pr, F, ppy, use_str=False)
    out.update({"alpha6_ann": a6.get("alpha_ann"), "alpha6_t": a6.get("alpha_t")})
    return out


def avg_dicts(ds: list[dict]) -> dict:
    ds = [d for d in ds if d and d.get("n", 0) >= 8]
    if not ds:
        return {}
    out = {}
    for k, v in ds[0].items():
        if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool):
            vals = [d.get(k) for d in ds if d.get(k) is not None]
            vals = [float(x) for x in vals if np.isfinite(x)]
            out[k] = float(np.mean(vals)) if vals else np.nan
        else:
            out[k] = v
    out["n_phases"] = len(ds)
    if len(ds) > 1:
        out["sharpe_phase_min"] = float(np.nanmin([d["sharpe"] for d in ds]))
        out["sharpe_phase_max"] = float(np.nanmax([d["sharpe"] for d in ds]))
    return out


def rank_avg(S: np.ndarray) -> np.ndarray:
    """Row-wise average ranks (1..n_valid), NaN kept -- identical to DataFrame.rank(axis=1)."""
    K, N = S.shape
    valid = np.isfinite(S)
    Sx = np.where(valid, S, np.inf)
    order = np.argsort(Sx, axis=1, kind="stable")
    Ss = np.take_along_axis(Sx, order, axis=1)
    new = np.ones((K, N), bool)
    new[:, 1:] = Ss[:, 1:] != Ss[:, :-1]
    gid = np.cumsum(new, axis=1) - 1
    flat = (np.arange(K)[:, None] * N + gid).ravel()
    pos = np.broadcast_to(np.arange(1, N + 1, dtype=float), (K, N)).ravel()
    sums = np.bincount(flat, weights=pos, minlength=K * N)
    cnts = np.bincount(flat, minlength=K * N)
    avg = (sums / np.maximum(cnts, 1))[flat].reshape(K, N)
    out = np.empty((K, N))
    np.put_along_axis(out, order, avg, axis=1)
    out[~valid] = np.nan
    return out


def rank_weights_np(S: np.ndarray, min_assets: int = 5) -> np.ndarray:
    """numpy replica of core.cs_rank_weights."""
    r = rank_avg(S)
    nv = np.isfinite(S).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = r - (np.nansum(r, 1) / np.maximum(nv, 1))[:, None]
        scale = np.nansum(np.abs(r), 1) / 2.0
        W = r / np.where(scale > 0, scale, np.nan)[:, None]
    W[nv < min_assets] = np.nan
    return W


def block_portfolio(W: np.ndarray, Rn: np.ndarray) -> np.ndarray:
    """pr[k+1] = sum_i W[k,i] Rn[k+1,i] (pandas min_count=1 semantics); returns length-K array (pr[0]=NaN)."""
    K = W.shape[0]
    pr = np.full(K, np.nan)
    Wk, Rk = W[:-1], Rn[1:]
    prod = Wk * Rk
    has = np.isfinite(prod).any(1) & np.isfinite(Wk).any(1) & np.isfinite(Rk).any(1)
    pr[1:] = np.where(has, np.nansum(prod, axis=1), np.nan)
    return pr


def block_turnover(W: np.ndarray, R0: np.ndarray) -> np.ndarray:
    """numpy replica of core.turnover with drift (W formed at k-1 drifted by R0[k]); TO[k] = trade at k."""
    Wf = np.nan_to_num(W)
    Rr = np.nan_to_num(R0)
    dr = np.zeros_like(Wf)
    dr[1:] = Wf[:-1] * (1 + Rr[1:])
    sc = np.abs(dr).sum(1) / 2.0
    dr = np.where(sc[:, None] > 0, dr / np.where(sc > 0, sc, 1.0)[:, None], 0.0)
    return np.abs(Wf - dr).sum(1)


# ============================================================================ propagator (multi-lam)
def fast_propagator(R: np.ndarray, window: int, refit: int, lams, parts, min_obs: int,
                    lag: int = 1) -> np.ndarray:
    """Exact multi-(lam, part) replica of diagrams.rolling_propagator_forecast (standardize=True, inputs=R)
    using one eigendecomposition of X'X per refit.  Returns float32 array (n_lam, n_part, T, N)."""
    T, N = R.shape
    out = np.full((len(lams), len(parts), T, N), np.nan, dtype=np.float32)
    fin = np.isfinite(R)
    lam_arr = np.asarray(lams, float)
    for i in range(max(min_obs + lag, 1), T, refit):
        lo = max(0, i - window)
        Xw = R[lo:i - lag]
        Yw = R[lo + lag:i]
        ok = (fin[lo:i - lag].mean(0) > 0.9) & (fin[lo + lag:i].mean(0) > 0.9)
        if ok.sum() < 5 or Xw.shape[0] < min_obs:
            continue
        Xw = Xw[:, ok]
        Yw = Yw[:, ok]
        if np.isfinite(Xw).all() and np.isfinite(Yw).all():
            mu_x, sd_x = Xw.mean(0), Xw.std(0)
            mu_y, sd_y = Yw.mean(0), Yw.std(0)
        else:
            mu_x, sd_x = np.nanmean(Xw, 0), np.nanstd(Xw, 0)
            mu_y, sd_y = np.nanmean(Yw, 0), np.nanstd(Yw, 0)
        Zx = np.nan_to_num((Xw - mu_x) / sd_x)
        Zy = np.nan_to_num((Yw - mu_y) / sd_y)
        Tw, n = Zx.shape
        XtX = Zx.T @ Zx / Tw
        XtY = Zx.T @ Zy / Tw
        w, V = np.linalg.eigh(XtX)
        Bm = V.T @ XtY
        tr = np.trace(XtX) / n
        j = min(T, i + refit)
        Xa = np.nan_to_num((R[i:j][:, ok] - mu_x) / sd_x)
        # G_l = [(XtX + lam_l tr I)^-1 XtY]'  for all lams at once: (L, n, n)
        Gs = np.transpose(V[None] @ (Bm[None] / (w[None, :, None] + lam_arr[:, None, None] * tr)), (0, 2, 1))
        XG = np.einsum("rk,lik->lri", Xa, Gs)          # full:  sum_k G_ik x_k
        dg = np.diagonal(Gs, axis1=1, axis2=2)          # (L, n)
        Fdiag = Xa[None] * dg[:, None, :]
        comp = {"full": XG, "diag": Fdiag, "offdiag": XG - Fdiag}
        if "anti" in parts or "sym" in parts:
            XGt = np.einsum("rk,lki->lri", Xa, Gs)     # sum_k G_ki x_k
            comp["anti"] = 0.5 * (XG - XGt)
            comp["sym"] = 0.5 * (XG + XGt)
        Fall = np.stack([comp[p] for p in parts], axis=1) * sd_y   # (L, P, rows, n)
        view = out[:, :, i:j]
        view[..., ok] = Fall
        view[:, :, ~fin[i:j]] = np.nan
    return out


# ============================================================================ (a)(i)(ii) couplings
def frob_parts(M):
    off = M - np.diag(np.diag(M))
    S = 0.5 * (M + M.T)
    S = S - np.diag(np.diag(S))
    A = 0.5 * (M - M.T)
    return np.array([(off ** 2).sum(), (S ** 2).sum(), (A ** 2).sum()])


def lagcorr_stats(B: np.ndarray, rng, n_null: int = N_NULL) -> dict:
    """Running couplings of a complete K x N block-return panel."""
    K, N = B.shape
    res = {"K": int(K), "N": int(N)}
    if K < 8 or N < 3:
        return res
    for kind in ("raw", "rel"):
        X = B if kind == "raw" else B - B.mean(1, keepdims=True)
        sd = X.std(0)
        Z = (X - X.mean(0)) / np.where(sd > 0, sd, np.nan)
        Z = np.nan_to_num(Z)
        Zl, Zt = Z[:-1], Z[1:]
        rho1 = Zt.T @ Zl / (K - 1)                # [i, j] = corr(z_i(k+1), z_j(k))  (propagator convention)
        own = np.diag(rho1)
        ps = (Zt * Zl).mean(1)                     # cross-sectional mean of own lag products
        se = nw_se(ps)
        f = frob_parts(rho1)
        Lmin = max(2, K // 10)
        Lmax = K - Lmin
        npair = N * (N - 1)
        d = {"own_mean": float(own.mean()), "own_se": se, "own_t": float(own.mean() / se) if se > 0 else np.nan,
             "own_frac_pos": float((own > 0).mean())}
        if Lmax > Lmin:
            Ls = rng.integers(Lmin, Lmax + 1, n_null)
            nul = np.array([frob_parts(np.roll(Z, -(L - 1), axis=0)[1:].T @ Zl / (K - 1)) for L in Ls])
            for j, nm in enumerate(("off", "sym", "anti")):
                mu0, sd0 = nul[:, j].mean(), nul[:, j].std()
                npj = npair if nm != "anti" else npair  # all three are sums over N(N-1) off-diagonal cells
                exc = (f[j] - mu0) / npj
                d[f"{nm}_rms"] = float(np.sqrt(f[j] / npj))
                d[f"{nm}_rms_null"] = float(np.sqrt(mu0 / npj))
                d[f"{nm}_excess_rms"] = float(np.sign(exc) * np.sqrt(abs(exc)))
                d[f"{nm}_z"] = float((f[j] - mu0) / sd0) if sd0 > 0 else np.nan
                d[f"{nm}_p"] = float((nul[:, j] >= f[j]).mean())
        res[kind] = d
    # Lo-MacKinlay decomposition of the linear relative-strength strategy w_i = (r_i - rbar)/N (raw returns):
    #   E[profit] = own autocov term (self-propagator) - cross-serial cov term (exchange) + dispersion of means
    # (classic LM 1990 / Lewellen 2002).  The common-market autocovariance g_m enters BOTH own and cross terms
    # (beta_i beta_j g_m) and cancels up to g_m Var_cs(beta); the *_ex terms remove it (m = EW mean, beta on m).
    # (Residualising on the EW mean instead would force sum_i e_i = 0 and make -cross = own/(N-1) mechanically.)
    m_ew = B.mean(1)
    mc = m_ew - m_ew.mean()
    beta = (B - B.mean(0)).T @ mc / (mc @ mc)
    g_m = (mc[:-1] @ mc[1:]) / (K - 1)
    mu = B.mean(0)
    Bc = B - mu
    Gm = Bc[:-1].T @ Bc[1:] / (K - 1)               # Gm[i, j] = cov(r_i(k), r_j(k+1))
    own_t = (N - 1) / N ** 2 * np.trace(Gm)
    cross_t = (Gm.sum() - np.trace(Gm)) / N ** 2
    own_m = (N - 1) / N ** 2 * (beta ** 2).sum() * g_m
    cross_m = (beta.sum() ** 2 - (beta ** 2).sum()) / N ** 2 * g_m
    disp_t = mu.var()
    Wl = (B - B.mean(1, keepdims=True)) / N
    pi = (Wl[:-1] * B[1:]).sum(1)
    gross = np.abs(Wl).sum(1).mean() / 2.0
    se_pi = nw_se(pi)
    res["lomac"] = {"profit": float(pi.mean() / gross), "own": float(own_t / gross),
                    "minus_cross": float(-cross_t / gross), "disp": float(disp_t / gross),
                    "own_ex_mkt": float((own_t - own_m) / gross),
                    "minus_cross_ex_mkt": float(-(cross_t - cross_m) / gross),
                    "mkt_term": float((own_m - cross_m) / gross),
                    "mkt_autocorr": float(g_m / (mc @ mc / K)),
                    "profit_t": float(pi.mean() / se_pi) if se_pi > 0 else np.nan,
                    "units": "per $1 long, per h-period"}
    return res


def couplings_for(D: np.ndarray, dates: pd.DatetimeIndex, h: int, rng) -> dict:
    """Phase-averaged couplings per descriptive subperiod."""
    out = {}
    per_phase = {p: [] for p in DESC_PERIODS}
    for o in phase_offsets(h):
        B, e = make_blocks(D, h, o)
        ed = dates[e]
        for p in DESC_PERIODS:
            a, b = PERIODS[p]
            m = (ed >= a) & (ed <= b)
            Bp = B[m]
            keep = np.isfinite(Bp).all(0)
            per_phase[p].append(lagcorr_stats(Bp[:, keep], rng))
    for p in DESC_PERIODS:
        lst = [x for x in per_phase[p] if "raw" in x]
        if not lst:
            out[p] = {}
            continue
        agg = {"K": float(np.mean([x["K"] for x in lst])), "N": int(lst[0]["N"]), "n_phases": len(lst)}
        for kind in ("raw", "rel", "lomac"):
            keys = lst[0][kind].keys()
            agg[kind] = {k: (float(np.nanmean([x[kind][k] for x in lst])) if not isinstance(lst[0][kind][k], str)
                             else lst[0][kind][k]) for k in keys}
        out[p] = agg
    return out


# ============================================================================ (a)(iii) variance ratio
def variance_ratio(x: np.ndarray, q: int):
    """Lo-MacKinlay overlapping VR(q) with heteroskedasticity-robust z*."""
    x = x[np.isfinite(x)]
    n = len(x)
    if q == 1:
        return 1.0, 0.0
    if n < 4 * q:
        return np.nan, np.nan
    mu = x.mean()
    e = x - mu
    s1 = (e @ e) / (n - 1)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    xq = cs[q:] - cs[:-q]
    mq = q * (n - q + 1) * (1 - q / n)
    sq = ((xq - q * mu) ** 2).sum() / mq
    vr = sq / s1
    e2 = e ** 2
    den = (e2.sum()) ** 2
    theta = 0.0
    for j in range(1, q):
        theta += (2 * (q - j) / q) ** 2 * n * (e2[j:] @ e2[:-j]) / den
    z = (vr - 1) * np.sqrt(n) / np.sqrt(theta) if theta > 0 else np.nan
    return float(vr), float(z)


def vr_table(U: dict) -> dict:
    fd = core.factors("d")
    series = {"MKT": fd["MKT"], "EW_ind49": U["ind49"].mean(axis=1), "EW_size10": U["size10"].mean(axis=1),
              "EW_sbm25": U["sbm25"].mean(axis=1), "Lo10": U["size10"]["Lo 10"], "Hi10": U["size10"]["Hi 10"]}
    out = {}
    for nm, s in series.items():
        lx = np.log1p(s)
        out[nm] = {}
        for p in DESC_PERIODS:
            a, b = PERIODS[p]
            x = lx.loc[a:b].values
            out[nm][p] = {str(h): dict(zip(("vr", "z"), variance_ratio(x, h))) for h in H_GRID}
    return out


# ============================================================================ (a)(iv) strategies
def strategies_for(name: str, D: np.ndarray, dates: pd.DatetimeIndex, Fd: np.ndarray, fcols, h: int,
                   rng, random_placebo: bool = False) -> dict:
    """Run all strategy families at horizon h for one universe.  Returns summary dict (+ daily weights
    hooks for part d)."""
    window = int(round(2520 / h))
    min_obs = window - 1
    refit = refit_rule(h)
    offs = phase_offsets(h)
    T = D.shape[0]
    store = []   # per phase: dict combo -> (pr0, pr1, to) + dates + factors
    oos = {}
    for o in offs:
        R0, e0 = make_blocks(D, h, o)
        K = R0.shape[0]
        R1, e1 = aligned_shift_blocks(D, h, o, K)
        F0, _ = make_blocks(Fd, h, o)
        F1, _ = aligned_shift_blocks(Fd, h, o, K)
        d0 = dates[e0]
        d1 = pd.DatetimeIndex([dates[x] if x >= 0 else pd.NaT for x in e1])
        fc = fast_propagator(R0, window, refit, LAMS, PARTS, min_obs)
        combos = {}
        for a, lam in enumerate(LAMS):
            for b, part in enumerate(PARTS):
                Fab = fc[a, b].astype(float)
                W = rank_weights_np(Fab)
                combos[(part, lam)] = (W,)
                if o == offs[0]:
                    for p in ("design", "1990-2026", "2015-2026"):
                        oos.setdefault(part, {}).setdefault(p, []).append(oos_r2_np(Fab, R0, d0, *PERIODS[p]))
        combos[("MOM", None)] = (rank_weights_np(R0),)
        if random_placebo:
            S = rng.standard_normal(R0.shape)
            S[~np.isfinite(R0)] = np.nan
            combos[("RANDOM", None)] = (rank_weights_np(S),)
        del fc
        ph = {"R0": R0, "e0": e0, "d0": d0, "d1": d1, "F0": F0, "F1": F1, "o": o, "series": {}}
        for key, (W,) in combos.items():
            pr0 = block_portfolio(W, R0)
            pr1 = block_portfolio(W, R1)
            to = block_turnover(W, R0)
            to_real = np.full(K, np.nan)
            to_real[1:] = to[:-1]
            ph["series"][key] = {"pr0": pr0, "pr1": pr1, "to": to_real, "W": W}
        store.append(ph)
    # ---- lam selection on design period (skip1 net Sharpe at COST_BP, phase-averaged)
    a_, b_ = PERIODS["design"]
    va, vb = PERIODS["1990-2026"]
    ppy = 252.0 / h

    def quick_sr(key, skip, a, b, cost):
        srs = []
        for ph in store:
            s = ph["series"][key]
            pr = s["pr1"] if skip else s["pr0"]
            dd = ph["d1"] if skip else ph["d0"]
            m = np.isfinite(pr) & (dd >= a) & (dd <= b)
            if m.sum() < 8:
                continue
            x = pr[m]
            tom = np.nanmean(s["to"][m])
            srs.append((x.mean() - cost * 1e-4 * tom) / x.std() * np.sqrt(ppy))
        return float(np.mean(srs)) if srs else np.nan

    res = {"h": h, "window_periods": window, "refit": refit, "phases": offs, "lam_curve": {}, "selected_lam": {}}
    for part in PARTS:
        cur_d = [quick_sr((part, lam), 1, a_, b_, COST_BP) for lam in LAMS]
        cur_v = [quick_sr((part, lam), 1, va, vb, COST_BP) for lam in LAMS]
        cur_g = [quick_sr((part, lam), 1, a_, b_, 0.0) for lam in LAMS]
        best = int(np.nanargmax(cur_d)) if np.isfinite(cur_d).any() else 0
        res["lam_curve"][part] = {"design_net_sr_skip1": cur_d, "design_gross_sr_skip1": cur_g,
                                  "validation_net_sr_skip1(not used for selection)": cur_v}
        res["selected_lam"][part] = LAMS[best]
    fams = {f"PROP_{p}": (p, res["selected_lam"][p]) for p in PARTS}
    fams["MOM"] = ("MOM", None)
    if random_placebo:
        fams["RANDOM"] = ("RANDOM", None)
    # ---- full performance for selected configurations
    res["perf"] = {}
    sers = {}
    for fam, key in fams.items():
        res["perf"][fam] = {}
        for skip in (0, 1):
            per_period = {p: [] for p in PERIODS}
            for ph in store:
                s = ph["series"][key]
                pr = s["pr1"] if skip else s["pr0"]
                dd = ph["d1"] if skip else ph["d0"]
                Fb = ph["F1"] if skip else ph["F0"]
                ok = np.isfinite(pr) & ~pd.isna(dd)
                prs = pd.Series(pr[ok], index=dd[ok])
                tos = pd.Series(s["to"][ok], index=dd[ok])
                Fdf = pd.DataFrame(Fb[ok], index=dd[ok], columns=fcols)
                sers[(fam, skip, ph["o"])] = (prs, Fdf)
                for p, (a, b) in PERIODS.items():
                    x = prs.loc[a:b]
                    per_period[p].append(perf_block(x, tos.loc[a:b], Fdf.loc[a:b], h) if len(x) >= 8 else {})
            res["perf"][fam][f"skip{skip}"] = {p: avg_dicts(v) for p, v in per_period.items()}
    # ---- incremental alpha of propagator parts over own momentum (same h, same phase, same skip)
    res["incremental"] = {}
    for fam in ("PROP_full", "PROP_offdiag", "PROP_anti", "PROP_diag"):
        res["incremental"][fam + "_over_MOM"] = {}
        for skip in (0, 1):
            d = {}
            for p in ("full", "design", "1990-2026", "2015-2026"):
                a, b = PERIODS[p]
                vals, corrs = [], []
                for ph in store:
                    y, Fdf = sers[(fam, skip, ph["o"])]
                    xm, _ = sers[("MOM", skip, ph["o"])]
                    y, xm, Fdf = y.loc[a:b], xm.loc[a:b], Fdf.loc[a:b]
                    if len(y) < 30:
                        continue
                    r = alpha_reg(y, Fdf, ppy, use_str=(h < 21), extra=xm.rename("MOMh").to_frame())
                    vals.append(r)
                    corrs.append(float(pd.concat([y, xm], axis=1).dropna().corr().iloc[0, 1]))
                if vals:
                    d[p] = {"alpha_ann": float(np.nanmean([v["alpha_ann"] for v in vals])),
                            "alpha_t": float(np.nanmean([v["alpha_t"] for v in vals])),
                            "beta_MOM": float(np.nanmean([v.get("beta_MOMh", np.nan) for v in vals])),
                            "corr_with_MOM": float(np.nanmean(corrs))}
            res["incremental"][fam + "_over_MOM"][f"skip{skip}"] = d
    # ---- OOS R2 (cross-sectionally demeaned, phase 0) at the selected lam
    res["oos_r2_cs"] = {part: {p: oos[part][p][LAMS.index(res["selected_lam"][part])] for p in oos[part]}
                        for part in PARTS}
    # keep a light handle for part (d): block weights + end idx per phase for selected families
    res["_handles"] = {fam: [(ph["series"][key]["W"], ph["e0"]) for ph in store] for fam, key in fams.items()}
    return res


def refit_rule(h):
    """Refit every period, except h=1 (every 5 days) and h=2 (every 2 periods) to save compute."""
    return {1: 5, 2: 2}.get(h, 1)


def oos_r2_np(F: np.ndarray, R0: np.ndarray, d0, a, b) -> float:
    """core.oos_r2 analogue (demean_cs=True) for forecast F[k] of R0[k+1], realised dates in [a, b]."""
    P, Y = F[:-1], R0[1:]
    dd = d0[1:]
    m = (dd >= a) & (dd <= b)
    P, Y = P[m], Y[m]
    mask = np.isfinite(P) & np.isfinite(Y)
    if mask.sum() < 50:
        return np.nan
    P = np.where(mask, P, np.nan)
    Y = np.where(mask, Y, np.nan)
    P = P - np.nanmean(P, 1, keepdims=True)
    Y = Y - np.nanmean(Y, 1, keepdims=True)
    return float(1 - np.nansum((Y - P) ** 2) / np.nansum(Y ** 2))


# ============================================================================ daily expansion (part d)
def daily_from_blocks(handles, h, D, skip_days):
    """Phase-averaged DAILY return series of a block strategy: weights W[k] (formed at day e[k]) held over
    days e[k]+1+skip .. e[k]+h+skip (daily rebalanced to constant weights)."""
    T, N = D.shape
    acc = np.zeros(T)
    cnt = np.zeros(T)
    for W, e in handles:
        Wd = np.full((T, N), np.nan)
        for k in range(len(e) - 1):
            if not np.isfinite(W[k]).any():
                continue
            s0 = e[k] + 1 + skip_days
            s1 = min(T, e[k] + h + 1 + skip_days)
            if s0 >= T:
                break
            Wd[s0:s1] = W[k]
        prod = Wd * D
        has = np.isfinite(prod).any(1)
        r = np.where(has, np.nansum(prod, 1), np.nan)
        m = np.isfinite(r)
        acc[m] += r[m]
        cnt[m] += 1
    out = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    return out


# ============================================================================ (e) staleness diagnostics
def daily_stats(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 50 or r.std() == 0:
        return {"n": int(len(r))}
    se = nw_se(r.values)
    return {"sharpe": float(r.mean() / r.std() * np.sqrt(252)), "t_nw": float(r.mean() / se) if se > 0 else np.nan,
            "mean_ann": float(r.mean() * 252), "n": int(len(r))}


def part_e(res_a, U, D_by_u, dates, Fd, fcols):
    """(1) implementation-lag decay: Sharpe of the phase-averaged DAILY series of each selected block strategy
    when trading 0,1,2,3,5,10 days after the signal; stale prices make Sharpe collapse within a few days,
    slow information diffusion decays smoothly.  (2) drop the most illiquid portfolios (size deciles 1-2,
    the smallest-size row of the 5x5) and re-run the full pipeline at h = 1, 5, 21."""
    rng = np.random.default_rng(RNG_SEED + 5)
    per = {p: PERIODS[p] for p in ("design", "1990-2026", "2015-2026")}
    out = {"lag_decay": {}, "drop_illiquid": {}}
    for u in ("ind49", "size10", "sbm25"):
        out["lag_decay"][u] = {}
        for h in (1, 2, 5, 10, 21):
            st = res_a[u]["strategies"][str(h)]
            out["lag_decay"][u][str(h)] = {}
            for fam in ("PROP_full", "PROP_offdiag", "PROP_diag", "MOM"):
                d = {}
                for sd in (0, 1, 2, 3, 5, 10):
                    r = pd.Series(daily_from_blocks(st["_handles"][fam], h, D_by_u[u], sd), index=dates)
                    d[str(sd)] = {p: daily_stats(r.loc[a:b]) for p, (a, b) in per.items()}
                out["lag_decay"][u][str(h)][fam] = d
        log(f"   lag decay {u} done")
    subs = {"size8_noLo10Dec2": U["size10"].iloc[:, 2:], "sbm20_noME1": U["sbm25"].iloc[:, 5:]}
    for nm, df in subs.items():
        out["drop_illiquid"][nm] = {"columns": list(df.columns)}
        for h in (1, 5, 21):
            st = strip_handles(strategies_for(nm, df.values.astype(float), dates, Fd, fcols, h, rng))
            out["drop_illiquid"][nm][str(h)] = {
                "selected_lam": st["selected_lam"], "incremental": st["incremental"],
                "perf": {fam: {s: {p: st["perf"][fam][s].get(p, {}) for p in ("full", "design", "1990-2026", "2015-2026")}
                               for s in ("skip0", "skip1")} for fam in FAMILIES}}
            v = st["perf"]["PROP_full"]["skip1"]
            log(f"   {nm} h={h}: PROP_full skip1 SR design={v['design'].get('sharpe', np.nan):+.2f} "
                f"val={v['1990-2026'].get('sharpe', np.nan):+.2f} recent={v['2015-2026'].get('sharpe', np.nan):+.2f} "
                f"BE val={v['1990-2026'].get('breakeven_bps', np.nan):.1f}bp")
    return out


# ============================================================================ (c) Meshulam-Bialek
def greedy_pairs(C: np.ndarray):
    n = C.shape[0]
    iu, ju = np.triu_indices(n, 1)
    order = np.argsort(-C[iu, ju], kind="stable")
    used = np.zeros(n, bool)
    pairs = []
    need = n // 2
    for a, b in zip(iu[order], ju[order]):
        if not used[a] and not used[b]:
            used[a] = used[b] = True
            pairs.append((a, b))
            if len(pairs) == need:
                break
    return pairs


def mb_coarse_grain(Z: np.ndarray, levels: int = 9, eig_K=(16, 32, 64, 128, 256)):
    T, n = Z.shape
    X = Z.copy()
    members = [[j] for j in range(n)]
    var_K, kurt_K, eig = [], [], {}
    for lev in range(levels):
        K = 2 ** lev
        var_K.append(float(X.var(0).mean()))
        Xn = (X - X.mean(0)) / X.std(0)
        kurt_K.append(float((Xn ** 4).mean(0).mean() - 3))
        if K in eig_K:
            specs = []
            for mbr in members:
                Zm = Z[:, mbr]
                specs.append(np.sort(np.linalg.eigvalsh(Zm.T @ Zm / T))[::-1])
            eig[K] = np.mean(specs, 0)
        if lev == levels - 1:
            break
        C = np.corrcoef(X.T)
        pairs = greedy_pairs(C)
        X = np.stack([X[:, a] + X[:, b] for a, b in pairs], 1)
        members = [members[a] + members[b] for a, b in pairs]
    return np.array(var_K), np.array(kurt_K), eig


def fit_slope(x, y):
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 2:
        return np.nan
    return float(np.polyfit(x[m], y[m], 1)[0])


def eig_exponent(lam, K):
    r = np.arange(1, K + 1)
    sel = (r >= 2) & (r <= K // 2)
    return -fit_slope(r[sel] / K, lam[sel])


def standardize_window(X):
    mu = np.nanmean(X, 0)
    sd = np.nanstd(X, 0)
    Z = (X - mu) / sd
    Z = np.clip(np.nan_to_num(Z), -8, 8)
    Z = (Z - Z.mean(0)) / Z.std(0)
    return Z


def part_c(rng, n_draws=2, N0=512, win=504, step=63):
    log("(c) Meshulam-Bialek RG on stocks")
    R = core.load("stk_ret_d")
    dates = R.index
    Rv = R.values.astype(np.float32)
    del R
    ew = np.nanmean(Rv, 1)
    vix = core.vix()
    start = dates.searchsorted(pd.Timestamp("2000-01-03"))
    ends = list(range(start + win, len(dates) + 1, step))
    if ends[-1] != len(dates):
        ends.append(len(dates))
    Ks = 2 ** np.arange(9)
    rows = []
    spec_acc = {kind: {K: [] for K in (16, 32, 64, 128, 256)} for kind in ("raw", "resid", "null")}
    var_acc = {kind: [] for kind in ("raw", "resid", "null")}
    kurt_acc = {kind: [] for kind in ("raw", "resid", "null")}
    for wi, e in enumerate(ends):
        s = e - win
        X = Rv[s:e].astype(float)
        cov = np.isfinite(X).mean(0)
        good = np.where(cov >= 0.99)[0]
        if len(good) < N0:
            continue
        Xg = X[:, good]
        Zraw = standardize_window(Xg)
        m = ew[s:e].astype(float)
        mc = (m - m.mean()) / m.std()
        beta = Zraw.T @ mc / len(mc)
        Zres = standardize_window(Zraw - np.outer(mc, beta))
        rho_bar = float((np.corrcoef(Zraw[:, rng.choice(len(good), 300, replace=False)].T).sum() - 300)
                        / (300 * 299))
        row = {"end": str(dates[e - 1].date()), "start": str(dates[s].date()), "n_avail": int(len(good)),
               "rho_bar": rho_bar}
        vv = vix.loc[dates[s]:dates[e - 1]]
        row["vix_mean"] = float(vv.mean()) if len(vv) else np.nan
        for kind, Zk in (("raw", Zraw), ("resid", Zres)):
            al, al_s, al_l, mus, vk_all, kt_all = [], [], [], {K: [] for K in (32, 64, 128, 256)}, [], []
            for d in range(n_draws):
                idx = rng.choice(len(good), N0, replace=False)
                vK, kK, eig = mb_coarse_grain(Zk[:, idx])
                al.append(fit_slope(Ks, vK))
                al_s.append(fit_slope(Ks[:5], vK[:5]))
                al_l.append(fit_slope(Ks[4:], vK[4:]))
                for K in mus:
                    mus[K].append(eig_exponent(eig[K], K))
                for K in spec_acc[kind]:
                    spec_acc[kind][K].append(eig[K])
                vk_all.append(vK)
                kt_all.append(kK)
            row[f"alpha_{kind}"] = float(np.mean(al))
            row[f"alpha_small_{kind}"] = float(np.mean(al_s))
            row[f"alpha_large_{kind}"] = float(np.mean(al_l))
            for K in mus:
                row[f"mu{K}_{kind}"] = float(np.mean(mus[K]))
            row[f"var_K_{kind}"] = list(np.mean(vk_all, 0))
            row[f"kurt_K_{kind}"] = list(np.mean(kt_all, 0))
            var_acc[kind].append(np.mean(vk_all, 0))
            kurt_acc[kind].append(np.mean(kt_all, 0))
        # equicorrelated benchmark with the same average correlation
        veq = Ks + Ks * (Ks - 1) * max(rho_bar, 0)
        row["alpha_equicorr"] = fit_slope(Ks, veq)
        # placebo: time-shuffle each column independently (destroys cross-correlation) every 4th window
        if wi % 4 == 0:
            idx = rng.choice(len(good), N0, replace=False)
            Zs = Zraw[:, idx].copy()
            for j in range(N0):
                Zs[:, j] = Zs[rng.permutation(win), j]
            vK, kK, eig = mb_coarse_grain(Zs)
            row["alpha_null"] = fit_slope(Ks, vK)
            row["mu64_null"] = eig_exponent(eig[64], 64)
            for K in spec_acc["null"]:
                spec_acc["null"][K].append(eig[K])
            var_acc["null"].append(vK)
            kurt_acc["null"].append(kK)
        rows.append(row)
        if wi % 20 == 0:
            log(f"   window {row['start']}..{row['end']}: alpha_raw={row['alpha_raw']:.3f} "
                f"alpha_resid={row['alpha_resid']:.3f} rho_bar={rho_bar:.3f} VIX={row['vix_mean']:.1f}")
    df = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, list)} for r in rows])
    summ = {"n_windows": int(len(df)), "N0": N0, "window_days": win, "step_days": step, "n_draws": n_draws,
            "K_grid": [int(k) for k in Ks]}
    for kind in ("raw", "resid"):
        summ[f"alpha_{kind}_mean"] = float(df[f"alpha_{kind}"].mean())
        summ[f"alpha_{kind}_min"] = float(df[f"alpha_{kind}"].min())
        summ[f"alpha_{kind}_max"] = float(df[f"alpha_{kind}"].max())
        summ[f"alpha_{kind}_argmax_end"] = str(df.loc[df[f"alpha_{kind}"].idxmax(), "end"])
        summ[f"alpha_{kind}_argmin_end"] = str(df.loc[df[f"alpha_{kind}"].idxmin(), "end"])
        summ[f"corr_alpha_{kind}_vix"] = float(df[[f"alpha_{kind}", "vix_mean"]].corr().iloc[0, 1])
        summ[f"corr_alpha_{kind}_rhobar"] = float(df[[f"alpha_{kind}", "rho_bar"]].corr().iloc[0, 1])
        summ[f"alpha_small_{kind}_mean"] = float(df[f"alpha_small_{kind}"].mean())
        summ[f"alpha_large_{kind}_mean"] = float(df[f"alpha_large_{kind}"].mean())
        for K in (32, 64, 128, 256):
            summ[f"mu{K}_{kind}_mean"] = float(df[f"mu{K}_{kind}"].mean())
        summ[f"var_K_{kind}_mean"] = list(np.mean(var_acc[kind], 0))
        summ[f"kurt_K_{kind}_mean"] = list(np.mean(kurt_acc[kind], 0))
    summ["alpha_equicorr_mean"] = float(df["alpha_equicorr"].mean())
    summ["alpha_minus_equicorr_mean"] = float((df["alpha_raw"] - df["alpha_equicorr"]).mean())
    summ["alpha_null_mean"] = float(df["alpha_null"].mean())
    summ["mu64_null_mean"] = float(df["mu64_null"].mean())
    summ["var_K_null_mean"] = list(np.mean(var_acc["null"], 0))
    summ["kurt_K_null_mean"] = list(np.mean(kurt_acc["null"], 0))
    summ["rho_bar_mean"] = float(df["rho_bar"].mean())
    spectra = {kind: {str(K): list(np.mean(v, 0)) for K, v in d.items() if v} for kind, d in spec_acc.items()}
    # crisis vs calm
    hi = df["vix_mean"] >= df["vix_mean"].quantile(0.75)
    lo = df["vix_mean"] <= df["vix_mean"].quantile(0.25)
    summ["alpha_raw_highvix_q4"] = float(df.loc[hi, "alpha_raw"].mean())
    summ["alpha_raw_lowvix_q1"] = float(df.loc[lo, "alpha_raw"].mean())
    summ["alpha_resid_highvix_q4"] = float(df.loc[hi, "alpha_resid"].mean())
    summ["alpha_resid_lowvix_q1"] = float(df.loc[lo, "alpha_resid"].mean())
    return {"summary": summ, "windows": rows, "spectra": spectra}


# ============================================================================ figures
def fig_running(res_a, path):
    """3 universes x 4 couplings vs log h, by subperiod.  Filled markers = significant (|t| or |z| > 2)."""
    unis = ["ind49", "size10", "sbm25"]
    cols = {"1926-1962": "#1f77b4", "1963-1989": "#ff7f0e", "1990-2026": "#2ca02c", "2015-2026": "#d62728"}
    H = np.array(H_GRID)

    def mark(ax, x, y, sig, col, mk, ls, lab):
        ax.plot(x, y, color=col, ls=ls, lw=1.4, label=lab)
        y, sig = np.asarray(y, float), np.asarray(sig, bool)
        ax.scatter(x[sig], y[sig], color=col, marker=mk, s=28, zorder=3)
        ax.scatter(x[~sig], y[~sig], facecolors="white", edgecolors=col, marker=mk, s=28, zorder=3)

    fig, axes = plt.subplots(3, 4, figsize=(21, 13))
    for r, u in enumerate(unis):
        C = res_a[u]["couplings"]
        S = res_a[u]["strategies"]
        ax = axes[r, 0]
        for p, c in cols.items():
            y = [C[str(h)][p].get("rel", {}).get("own_mean", np.nan) for h in H_GRID]
            t = [abs(C[str(h)][p].get("rel", {}).get("own_t", 0)) > 2 for h in H_GRID]
            mark(ax, H, y, t, c, "o", "-", p)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xscale("log")
        ax.set_title(f"{u}: own lag-1 autocorr, relative returns", fontsize=10)
        ax.legend(fontsize=7)
        ax = axes[r, 1]
        for p, c in cols.items():
            ys = [C[str(h)][p].get("rel", {}).get("sym_excess_rms", np.nan) for h in H_GRID]
            zs = [abs(C[str(h)][p].get("rel", {}).get("sym_z", 0)) > 2 for h in H_GRID]
            ya = [C[str(h)][p].get("rel", {}).get("anti_excess_rms", np.nan) for h in H_GRID]
            za = [abs(C[str(h)][p].get("rel", {}).get("anti_z", 0)) > 2 for h in H_GRID]
            mark(ax, H, ys, zs, c, "o", "-", f"{p} sym")
            mark(ax, H, ya, za, c, "^", "--", f"{p} anti")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xscale("log")
        ax.set_title(f"{u}: cross lead-lag, excess RMS corr over\ncircular-shift null (o-sym, ^--anti)", fontsize=10)
        ax.legend(fontsize=6, ncol=2)
        ax = axes[r, 2]
        for p, c in cols.items():
            yp = [S[str(h)]["perf"]["PROP_full"]["skip1"].get(p, {}).get("sharpe", np.nan) for h in H_GRID]
            tp = [abs(S[str(h)]["perf"]["PROP_full"]["skip1"].get(p, {}).get("t_nw", 0)) > 2 for h in H_GRID]
            ym = [S[str(h)]["perf"]["MOM"]["skip1"].get(p, {}).get("sharpe", np.nan) for h in H_GRID]
            tm = [abs(S[str(h)]["perf"]["MOM"]["skip1"].get(p, {}).get("t_nw", 0)) > 2 for h in H_GRID]
            mark(ax, H, yp, tp, c, "o", "-", f"{p} PROP_full")
            mark(ax, H, ym, tm, c, "s", "--", f"{p} MOM")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xscale("log")
        ax.set_title(f"{u}: OOS gross Sharpe, 1-day lag\n(o-propagator, s--own momentum)", fontsize=10)
        ax.legend(fontsize=6, ncol=2)
        ax = axes[r, 3]
        V = res_a["vr"]
        ew = {"ind49": "EW_ind49", "size10": "Lo10", "sbm25": "EW_sbm25"}[u]
        for p, c in cols.items():
            mark(ax, H, [V["MKT"][p][str(h)]["vr"] for h in H_GRID],
                 [abs(V["MKT"][p][str(h)]["z"] or 0) > 2 for h in H_GRID], c, "o", "-", f"{p} MKT")
            mark(ax, H, [V[ew][p][str(h)]["vr"] for h in H_GRID],
                 [abs(V[ew][p][str(h)]["z"] or 0) > 2 for h in H_GRID], c, "^", "--", f"{p} {ew}")
        ax.axhline(1, color="k", lw=0.6)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"variance ratio VR(h): o-MKT, ^--{ew}", fontsize=10)
        ax.legend(fontsize=6, ncol=2)
        for ax in axes[r]:
            ax.set_xlabel("h (trading days, log)")
    fig.suptitle("E5 running couplings under time coarse-graining (filled = |t| or |z| > 2; open = insignificant)",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=105)
    plt.close(fig)


def fig_lomac(res_a, path):
    """Lo-MacKinlay decomposition vs h: own (self-propagator), -cross (exchange), dispersion (tadpole)."""
    unis = ["ind49", "size10", "sbm25"]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), sharex=True)
    rows = (("own", "minus_cross", "classic raw-return terms: own (dashed) / -cross (dotted)"),
            ("mkt_term", "disp", "market term g_m Var(beta) (dashed) / mean dispersion (dotted)"))
    for r, (k_own, k_cross, ttl) in enumerate(rows):
        for c, u in enumerate(unis):
            ax = axes[r, c]
            C = res_a[u]["couplings"]
            for p, col in (("1926-1962", "#1f77b4"), ("1963-1989", "#ff7f0e"), ("1990-2026", "#2ca02c"),
                           ("2015-2026", "#d62728")):
                ann = np.array([252.0 / h for h in H_GRID]) * 100
                g = lambda k: np.array([C[str(h)][p].get("lomac", {}).get(k, np.nan) for h in H_GRID]) * ann  # noqa
                ax.plot(H_GRID, g("profit"), color=col, marker="o", lw=2, label=f"{p} total")
                ax.plot(H_GRID, g(k_own), color=col, ls="--")
                ax.plot(H_GRID, g(k_cross), color=col, ls=":")
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xscale("log")
            ax.set_yscale("symlog", linthresh=5)
            ax.set_title(f"{u} Lo-MacKinlay, %/yr per $1 long\nsolid=total (= own autocov of RELATIVE returns); "
                         f"\n{ttl}", fontsize=8)
            ax.set_xlabel("h (trading days)")
            if r == 0 and c == 0:
                ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_hstar(res_a, path):
    """Practical RG output: net-of-cost (10bp) Sharpe and break-even cost vs horizon h, design vs validation."""
    unis = ["ind49", "size10", "sbm25"]
    fams = {"PROP_full": "C0", "PROP_offdiag": "C1", "PROP_diag": "C2", "PROP_anti": "C4", "MOM": "C3"}
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    for c, u in enumerate(unis):
        S = res_a[u]["strategies"]
        for fam, col in fams.items():
            g = lambda per, key: [S[str(h)]["perf"][fam]["skip1"].get(per, {}).get(key, np.nan) for h in H_GRID]  # noqa
            axes[0, c].plot(H_GRID, g("design", "sr_net10"), color=col, marker="o", label=f"{fam} design")
            axes[0, c].plot(H_GRID, g("1990-2026", "sr_net10"), color=col, marker="s", ls="--", label=f"{fam} 1990-2026")
            axes[0, c].plot(H_GRID, g("2015-2026", "sr_net10"), color=col, marker=".", ls=":", alpha=0.7)
            be = np.array(g("1990-2026", "breakeven_bps"), float)
            axes[1, c].plot(H_GRID, np.where(be > 0, be, np.nan), color=col, marker="s", ls="--", label=fam)
        axes[0, c].axhline(0, color="k", lw=0.6)
        axes[0, c].set_ylim(-1.6, 1.0)
        axes[0, c].set_title(f"{u}: Sharpe net of 10bp one-way, 1-day lag\n(o design <=1989, s-- 1990-2026, : 2015-2026)",
                             fontsize=10)
        axes[1, c].axhline(10, color="k", lw=0.8, ls="-.")
        axes[1, c].set_yscale("log")
        axes[1, c].set_title(f"{u}: break-even one-way cost 1990-2026 (bp; >0 only)", fontsize=10)
        for r in (0, 1):
            axes[r, c].set_xscale("log")
            axes[r, c].set_xlabel("h (trading days)")
        if c == 0:
            axes[0, c].legend(fontsize=6, ncol=2)
            axes[1, c].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=105)
    plt.close(fig)


def fig_mb(res_c, path):
    W = res_c["windows"]
    df = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, list)} for r in W])
    df["end"] = pd.to_datetime(df["end"])
    S = res_c["summary"]
    Ks = np.array(S["K_grid"])
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax = axes[0, 0]
    for kind, c in (("raw", "C0"), ("resid", "C1"), ("null", "C7")):
        v = np.array(S[f"var_K_{kind}_mean"])
        ax.loglog(Ks, v, marker="o", color=c, label=f"{kind}: slope={fit_slope(Ks, v):.2f}")
    ax.loglog(Ks, Ks, "k:", label="K^1 (independent)")
    ax.loglog(Ks, Ks ** 2, "k--", label="K^2 (fully correlated)")
    # selected windows
    for tag in ("2008", "2017", "2020"):
        sel = [r for r in W if r["end"].startswith(tag)]
        if sel:
            ax.loglog(Ks, sel[-1]["var_K_raw"], color="C3", alpha=0.35, lw=1)
    ax.set_xlabel("cluster size K")
    ax.set_ylabel("variance of coarse-grained variable")
    ax.set_title("Meshulam-Bialek: Var(K) ~ K^alpha (mean over windows; faint red = 2008/2017/2020 raw)")
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    ax.plot(df["end"], df["alpha_raw"], label="alpha raw", color="C0")
    ax.plot(df["end"], df["alpha_resid"], label="alpha market-residual", color="C1")
    ax.plot(df["end"], df["alpha_equicorr"], label="equicorrelated benchmark (same rho_bar)", color="C0", ls=":")
    ax.set_ylabel("alpha")
    ax2 = ax.twinx()
    ax2.plot(df["end"], df["vix_mean"], color="C3", alpha=0.5, label="VIX (window mean)")
    ax2.set_ylabel("VIX")
    ax.set_title("scaling exponent over time (2y windows, quarterly step)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
    ax = axes[1, 0]
    for kind, ls in (("raw", "-"), ("resid", "--"), ("null", ":")):
        for K, c in zip((16, 32, 64, 128, 256), ("C0", "C1", "C2", "C3", "C4")):
            sp = res_c["spectra"].get(kind, {}).get(str(K))
            if sp is None:
                continue
            r = np.arange(1, K + 1)
            ax.loglog(r / K, sp, color=c, ls=ls, label=f"K={K} {kind}" if kind != "null" or K == 64 else None)
    ax.set_xlabel("rank / K")
    ax.set_ylabel("eigenvalue of within-cluster correlation")
    ax.set_title("within-cluster spectra (solid=raw, dashed=residual, dotted=shuffled null)")
    ax.legend(fontsize=6, ncol=2)
    ax = axes[1, 1]
    for kind, c in (("raw", "C0"), ("resid", "C1"), ("null", "C7")):
        ax.semilogx(Ks, S[f"kurt_K_{kind}_mean"], marker="o", color=c, label=kind)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("cluster size K")
    ax.set_ylabel("excess kurtosis of normalized coarse variable")
    ax.set_title("distribution flow: Gaussian fixed point (0) vs fat-tailed fixed point")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_xs(res_b, path):
    Ns = [49, 30, 17, 12]
    cols = {"1926-1962": "#1f77b4", "1963-1989": "#ff7f0e", "1990-2026": "#2ca02c", "2015-2026": "#d62728"}
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for r, h in enumerate((5, 21)):
        for p, c in cols.items():
            own = [res_b[f"ind{n}"][str(h)]["couplings"][p].get("rel", {}).get("own_mean", np.nan) for n in Ns]
            exc = [res_b[f"ind{n}"][str(h)]["couplings"][p].get("rel", {}).get("off_excess_rms", np.nan) for n in Ns]
            sp = [res_b[f"ind{n}"][str(h)]["strategies"]["perf"]["PROP_full"]["skip1"].get(p, {}).get("sharpe", np.nan)
                  for n in Ns]
            sm_ = [res_b[f"ind{n}"][str(h)]["strategies"]["perf"]["MOM"]["skip1"].get(p, {}).get("sharpe", np.nan)
                   for n in Ns]
            axes[r, 0].plot(Ns, own, marker="o", color=c, label=p)
            axes[r, 1].plot(Ns, exc, marker="o", color=c, label=p)
            axes[r, 2].plot(Ns, sp, marker="o", color=c, label=f"{p} PROP_full")
            axes[r, 2].plot(Ns, sm_, marker="s", ls="--", color=c, label=f"{p} MOM")
        for j, t in enumerate(("own lag-1 autocorr (relative)", "cross lead-lag excess RMS (relative)",
                               "OOS Sharpe skip1 (solid=PROP_full, dashed=MOM)")):
            axes[r, j].set_title(f"h={h}: {t}")
            axes[r, j].set_xscale("log")
            axes[r, j].set_xticks(Ns)
            axes[r, j].set_xticklabels([str(n) for n in Ns])
            axes[r, j].invert_xaxis()
            axes[r, j].axhline(0, color="k", lw=0.6)
            axes[r, j].set_xlabel("number of industries (coarse-graining ->)")
        axes[r, 0].legend(fontsize=7)
        axes[r, 2].legend(fontsize=6, ncol=2)
    fig.suptitle("E5(b): cross-sectional coarse-graining 49 -> 30 -> 17 -> 12 industries")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ============================================================================ helpers for summaries
def strip_handles(d):
    if isinstance(d, dict):
        return {k: strip_handles(v) for k, v in d.items() if k != "_handles"}
    return d


def zero_crossing(hs, ys):
    """log-h interpolated sign changes of ys(h)."""
    out = []
    for i in range(len(hs) - 1):
        a, b = ys[i], ys[i + 1]
        if np.isfinite(a) and np.isfinite(b) and a * b < 0:
            la, lb = np.log(hs[i]), np.log(hs[i + 1])
            x = la + (0 - a) * (lb - la) / (b - a)
            out.append({"between": [hs[i], hs[i + 1]], "h_cross": float(np.exp(x)),
                        "direction": "neg->pos" if a < 0 else "pos->neg"})
    return out


def flow_summary(res_a):
    """Relevant / irrelevant classification of each coupling: change from h=1 to 21 and 21 to 252."""
    out = {}
    for u in ("ind49", "size10", "sbm25"):
        C = res_a[u]["couplings"]
        S = res_a[u]["strategies"]
        out[u] = {}
        for p in DESC_PERIODS:
            g = lambda kind, key: [C[str(h)][p].get(kind, {}).get(key, np.nan) for h in H_GRID]  # noqa: E731
            own_rel = g("rel", "own_mean")
            own_raw = g("raw", "own_mean")
            off = g("rel", "off_excess_rms")
            sym = g("rel", "sym_excess_rms")
            anti = g("rel", "anti_excess_rms")
            offraw = g("raw", "off_excess_rms")
            sp = [S[str(h)]["perf"]["PROP_full"]["skip1"].get(p, {}).get("sharpe", np.nan) for h in H_GRID]
            sm_ = [S[str(h)]["perf"]["MOM"]["skip1"].get(p, {}).get("sharpe", np.nan) for h in H_GRID]
            i1, i21, i252 = 0, H_GRID.index(21), H_GRID.index(252)

            def tr(y):
                return {"h1": y[i1], "h21": y[i21], "h252": y[i252],
                        "slope_logh_1_21": float((y[i21] - y[i1]) / np.log(21)),
                        "slope_logh_21_252": float((y[i252] - y[i21]) / np.log(12)),
                        "zero_crossings": zero_crossing(H_GRID, y), "values": y}
            out[u][p] = {"own_rel": tr(own_rel), "own_raw": tr(own_raw), "cross_off_rel_excess": tr(off),
                         "cross_off_raw_excess": tr(offraw), "cross_sym_rel_excess": tr(sym),
                         "cross_anti_rel_excess": tr(anti), "sharpe_prop_full_skip1": tr(sp),
                         "sharpe_mom_skip1": tr(sm_)}
    return out


def hstar_table(res_strat: dict, universes, D_by_u, fd_daily, dates):
    """(d) h* per family = argmax design net Sharpe (skip1, COST_BP); validation performance at h*."""
    out = {}
    daily = {}
    for u in universes:
        out[u] = {}
        for fam in FAMILIES:
            curve = {}
            for h in H_GRID:
                pf = res_strat[u][str(h)]["perf"][fam]["skip1"]
                curve[str(h)] = {"design_net10": pf.get("design", {}).get("sr_net10", np.nan),
                                 "design_gross": pf.get("design", {}).get("sharpe", np.nan),
                                 "val_net10": pf.get("1990-2026", {}).get("sr_net10", np.nan),
                                 "val_gross": pf.get("1990-2026", {}).get("sharpe", np.nan),
                                 "recent_net10": pf.get("2015-2026", {}).get("sr_net10", np.nan),
                                 "val_breakeven": pf.get("1990-2026", {}).get("breakeven_bps", np.nan)}
            dn = np.array([curve[str(h)]["design_net10"] for h in H_GRID])
            hs = H_GRID[int(np.nanargmax(dn))]
            res_h = res_strat[u][str(hs)]
            out[u][fam] = {"h_star": hs, "lam": res_h["selected_lam"].get(fam.replace("PROP_", ""), None),
                           "curve": curve,
                           "at_h_star": {f"skip{s}": {p: res_h["perf"][fam][f"skip{s}"].get(p, {})
                                                      for p in ("full", "design", "1990-2026", "2015-2026")}
                                         for s in (0, 1)}}
            # daily expansion (skip1 = one-day lag) for cross-horizon incremental tests
            D = D_by_u[u]
            daily[(u, fam)] = daily_from_blocks(res_h["_handles"][fam], hs, D, skip_days=1)
    # cross-horizon incremental alpha (daily data): PROP families at their h* vs MOM at its h* and vs
    # standard 1-month / 12-month own momentum at the same universe
    fdd = fd_daily
    inc = {}
    for u in universes:
        inc[u] = {}
        mom_star = pd.Series(daily[(u, "MOM")], index=dates, name="MOM_hstar")
        base = {"MOM_hstar": mom_star}
        for h_b in (21, 252):
            if h_b != out[u]["MOM"]["h_star"]:
                base[f"MOM_h{h_b}"] = pd.Series(daily_from_blocks(res_strat[u][str(h_b)]["_handles"]["MOM"], h_b,
                                                                  D_by_u[u], 1), index=dates, name=f"MOM_h{h_b}")
        Xb = pd.concat(base.values(), axis=1)
        for fam in FAMILIES:
            if fam == "MOM":
                continue
            y = pd.Series(daily[(u, fam)], index=dates)
            inc[u][fam] = {}
            for p in ("full", "1990-2026", "2015-2026"):
                a, b = PERIODS[p]
                r = alpha_reg(y.loc[a:b], fdd.loc[a:b], 252.0, use_str=False, extra=Xb.loc[a:b])
                inc[u][fam][p] = {k: v for k, v in r.items() if k != "model"}
                inc[u][fam][p]["baselines"] = list(Xb.columns)
    return out, inc


# ============================================================================ compact summary
def build_summary(results):
    S = {}
    if "part_d" in results:
        tab = []
        for u, fams in results["part_d"]["h_star"].items():
            for fam, x in fams.items():
                v = x["at_h_star"]["skip1"].get("1990-2026", {})
                r = x["at_h_star"]["skip1"].get("2015-2026", {})
                f = x["at_h_star"]["skip1"].get("full", {})
                dsg = x["at_h_star"]["skip1"].get("design", {})
                v0 = x["at_h_star"]["skip0"].get("1990-2026", {})
                inc = results["part_a"][u]["strategies"][str(x["h_star"])]["incremental"].get(
                    f"{fam}_over_MOM", {}).get("skip1", {}).get("1990-2026", {})
                tab.append({"universe": u, "family": fam, "h_star": x["h_star"], "lam": x["lam"],
                            "design_sr_net10": dsg.get("sr_net10"), "design_sr": dsg.get("sharpe"),
                            "full_sr": f.get("sharpe"), "val_sr": v.get("sharpe"), "val_sr_skip0": v0.get("sharpe"),
                            "val_sr_net10": v.get("sr_net10"), "val_t": v.get("t_nw"),
                            "val_alpha_ann": v.get("alpha_ann"), "val_alpha_t": v.get("alpha_t"),
                            "val_turnover": v.get("turnover_per_period"), "val_breakeven_bps": v.get("breakeven_bps"),
                            "recent_sr": r.get("sharpe"), "recent_sr_net10": r.get("sr_net10"),
                            "inc_alpha_t_over_MOM_same_h_val": inc.get("alpha_t")})
        S["h_star_table"] = tab
    if "part_a" in results:
        fs = results["part_a"]["flow_summary"]
        S["own_rel_zero_crossings"] = {u: {p: fs[u][p]["own_rel"]["zero_crossings"] for p in fs[u]} for u in fs}
        S["mom_sharpe_zero_crossings"] = {u: {p: fs[u][p]["sharpe_mom_skip1"]["zero_crossings"] for p in fs[u]}
                                          for u in fs}
        S["cross_off_rel_excess_by_h_1990_2026"] = {u: dict(zip(map(str, H_GRID),
                                                               fs[u]["1990-2026"]["cross_off_rel_excess"]["values"]))
                                                    for u in fs}
        S["own_rel_by_h"] = {u: {p: dict(zip(map(str, H_GRID), fs[u][p]["own_rel"]["values"])) for p in fs[u]}
                             for u in fs}
    if "part_c" in results:
        S["meshulam_bialek"] = {k: v for k, v in results["part_c"]["summary"].items() if not isinstance(v, list)}
    return S


# ============================================================================ main
def cached(name: str, fn, force: set, no_cache: bool):
    """Run fn() or load its pickled result from CACHE/<name>.pkl."""
    f = CACHE / f"{name}.pkl"
    if f.exists() and not no_cache and name not in force and name.replace("part_", "") not in force:
        log(f"   loaded cached {name}")
        return pickle.loads(f.read_bytes())
    out = fn()
    f.write_bytes(pickle.dumps(out))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="p,a,b,c,d,e")
    ap.add_argument("--force", default="", help="comma list of cached parts to recompute (p,a,b,c)")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    parts = set(args.parts.split(","))
    force = set(x for x in args.force.split(",") if x)
    CACHE.mkdir(parents=True, exist_ok=True)

    U = load_universes()
    dates = U["ind49"].index
    for k in U:
        assert U[k].index.equals(dates)
    fd = core.factors("d").reindex(dates)
    fcols = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]
    Fd = fd[fcols].values
    D_by_u = {k: v.values.astype(float) for k, v in U.items()}
    n_var = {}
    results = {"meta": {"experiment": "E5_rg_flow", "h_grid": H_GRID, "lams": LAMS, "parts": PARTS,
                        "cost_bp_selection": COST_BP, "n_null": N_NULL, "periods": PERIODS,
                        "phase_rule": "P=1 phase for h<=10, P=4 phase offsets (0,h/4,h/2,3h/4) for h>=21; "
                                      "all strategy/coupling statistics are phase averages",
                        "window_rule": "propagator window = round(2520/h) periods (10y), min_obs=window-1, "
                                       "refit every period (every 5 days for h=1, every 2 periods for h=2)",
                        "lam_rule": "lam per (universe, h, part) = argmax design-period (<=1989) phase-averaged "
                                    f"net Sharpe (skip1, {COST_BP:.0f}bp one-way)",
                        "skip_rule": "skip0 = hold from block-end close; skip1 = one-DAY implementation lag",
                        "alpha_rule": "alpha: FF3(+RMW,CMA if >95% avail)+UMD(+STR only for h<21; daily STR is "
                                      "daily-formed); alpha6 = same without STR for all h",
                        "turnover_rule": "turnover_per_period = sum|w_k - drifted w_{k-1}| per h-period "
                                         "rebalance (max 4); breakeven_bps = mean h-period return / turnover",
                        "lomac_note": "classic LM terms on RAW returns are dominated by the market autocovariance "
                                      "(enters own and cross, cancels up to g_m*Var_cs(beta)). The linear relative-"
                                      "strength profit equals the own autocovariance of RELATIVE returns (+ mean "
                                      "dispersion); own_ex_mkt/minus_cross_ex_mkt use m = EW mean of the same assets, "
                                      "for which minus_cross_ex_mkt is mechanically O(1/N) -- not evidence about "
                                      "lead-lag. Use couplings[rel][off/sym/anti_*] for genuine cross lead-lag."}}

    # ------------------------------------------------------------------ placebo / equivalence checks
    if "p" in parts:
        log("placebo & equivalence checks")

        def run_p():
            rng = np.random.default_rng(RNG_SEED + 1)
            pl = {}
            R0, e0 = make_blocks(D_by_u["ind49"], 5, 0)
            ref = diagrams.rolling_propagator_forecast(pd.DataFrame(R0[1500:2600]), window=300, refit=3, lam=3.0,
                                                       part="offdiag", min_obs=299).values
            mine = fast_propagator(R0[1500:2600], 300, 3, [3.0], ["offdiag"], 299)[0, 0].astype(float)
            m = np.isfinite(ref) & np.isfinite(mine)
            pl["fast_propagator_vs_library"] = {
                "test": "ind49 5-day blocks rows 1500-2600 (incl. NaN industries), window 300, refit 3, lam 3, offdiag",
                "max_abs_diff": float(np.nanmax(np.abs(ref[m] - mine[m]))),
                "max_abs_ref": float(np.nanmax(np.abs(ref[m]))),
                "nan_pattern_equal": bool((np.isfinite(ref) == np.isfinite(mine)).all())}
            # perf_block at h=1 vs core.perf (daily, skip 0 and 1) for own 1-day momentum on ind49, 1990+
            Rd = U["ind49"]
            Wd = core.cs_rank_weights(Rd)
            cmp = {}
            for skip in (0, 1):
                prc = core.portfolio_returns(Wd, Rd, skip=skip)
                pc = core.perf(prc.loc["1990":], "d", W=Wd, R=Rd)
                Wn = Wd.values
                R1, e1 = aligned_shift_blocks(D_by_u["ind49"], 1, 0, len(dates))
                pr = block_portfolio(Wn, D_by_u["ind49"] if skip == 0 else R1)
                dd = dates if skip == 0 else pd.DatetimeIndex([dates[x] if x >= 0 else pd.NaT for x in e1])
                to = block_turnover(Wn, D_by_u["ind49"])
                tor = np.full(len(to), np.nan)
                tor[1:] = to[:-1]
                ok = np.isfinite(pr) & ~pd.isna(dd)
                prs = pd.Series(pr[ok], index=dd[ok]).loc["1990":]
                Fdf = pd.DataFrame(aligned_shift_blocks(Fd, 1, 0, len(dates))[0][ok], index=dd[ok],
                                   columns=fcols) if skip else fd[fcols]
                pm = perf_block(prs, pd.Series(tor[ok], index=dd[ok]), Fdf, 1)
                cmp[f"skip{skip}"] = {"core": {"sharpe": pc["sharpe"], "t": pc["t_nw"], "alpha_t": pc["ff"]["alpha_t"],
                                               "to": pc["turnover_per_period"], "be": pc["breakeven_bps"]},
                                      "mine": {"sharpe": pm["sharpe"], "t": pm["t_nw"], "alpha_t": pm["alpha_t"],
                                               "to": pm["turnover_per_period"], "be": pm["breakeven_bps"]}}
            pl["perf_block_vs_core_perf_h1_MOM_1990+"] = cmp
            # random-signal placebo at several horizons (same pipeline, iid N(0,1) signal)
            rp = {}
            for h in (1, 5, 21, 252):
                st = strategies_for("ind49", D_by_u["ind49"], dates, Fd, fcols, h, rng, random_placebo=True)
                rp[str(h)] = {s: {p: {k: st["perf"]["RANDOM"][s].get(p, {}).get(k) for k in
                                      ("sharpe", "t_nw", "alpha_t", "breakeven_bps", "n")}
                                  for p in ("full", "design", "1990-2026", "2015-2026")} for s in ("skip0", "skip1")}
            pl["random_signal_ind49"] = rp
            return pl

        pl = cached("part_p", run_p, force, args.no_cache)
        log(f"   fast vs library propagator: {pl['fast_propagator_vs_library']}")
        for s, v in pl["perf_block_vs_core_perf_h1_MOM_1990+"].items():
            log(f"   perf_block vs core.perf {s}: core={v['core']}  mine={v['mine']}")
        for h, v in pl["random_signal_ind49"].items():
            log(f"   RANDOM h={h}: full SR skip1={v['skip1']['full']['sharpe']:+.2f} t={v['skip1']['full']['t_nw']:+.2f}"
                f" | val SR={v['skip1']['1990-2026']['sharpe']:+.2f}")
        results["placebo"] = pl
        n_var["placebo_random"] = 4

    # ------------------------------------------------------------------ (a) time coarse-graining
    res_a = None
    if "a" in parts or "b" in parts or "d" in parts or "e" in parts:
        def run_a():
            log("(a) time coarse-graining")
            rng = np.random.default_rng(RNG_SEED + 2)
            ra = {"vr": vr_table(U)}
            for u in ("ind49", "size10", "sbm25"):
                ra[u] = {"couplings": {}, "strategies": {}}
                for h in H_GRID:
                    ra[u]["couplings"][str(h)] = couplings_for(D_by_u[u], dates, h, rng)
                    st = strategies_for(u, D_by_u[u], dates, Fd, fcols, h, rng)
                    ra[u]["strategies"][str(h)] = st
                    pf = st["perf"]
                    c = ra[u]["couplings"][str(h)]["1990-2026"]
                    log(f"   {u} h={h:3d}: own_rel(90-26)={c['rel']['own_mean']:+.3f} "
                        f"off_exc={c['rel'].get('off_excess_rms', np.nan):+.3f} | PROP_full SR val skip1="
                        f"{pf['PROP_full']['skip1']['1990-2026'].get('sharpe', np.nan):+.2f} "
                        f"(lam={st['selected_lam']['full']}) MOM={pf['MOM']['skip1']['1990-2026'].get('sharpe', np.nan):+.2f}")
            return ra

        res_a = cached("part_a", run_a, force, args.no_cache)
        n_var["part_a"] = 3 * len(H_GRID) * (len(LAMS) * len(PARTS) + 1)
        results["part_a"] = {"vr": res_a["vr"]}
        for u in ("ind49", "size10", "sbm25"):
            results["part_a"][u] = {"couplings": res_a[u]["couplings"],
                                    "strategies": strip_handles(res_a[u]["strategies"])}
        results["part_a"]["flow_summary"] = flow_summary(res_a)
        fig_running(res_a, core.RESULTS / "fig_E5_running_couplings.png")
        fig_lomac(res_a, core.RESULTS / "fig_E5_lomac_decomposition.png")
        log("   saved fig_E5_running_couplings.png, fig_E5_lomac_decomposition.png")

    # ------------------------------------------------------------------ (b) cross-sectional coarse-graining
    if "b" in parts:
        def run_b():
            log("(b) cross-sectional coarse-graining")
            rng = np.random.default_rng(RNG_SEED + 3)
            rb = {}
            for n in (30, 17, 12):
                u = f"ind{n}"
                rb[u] = {}
                for h in (5, 21):
                    cpl = couplings_for(D_by_u[u], dates, h, rng)
                    st = strip_handles(strategies_for(u, D_by_u[u], dates, Fd, fcols, h, rng))
                    rb[u][str(h)] = {"couplings": cpl, "strategies": st}
                    log(f"   {u} h={h}: own_rel(90-26)={cpl['1990-2026']['rel']['own_mean']:+.3f} "
                        f"off_exc={cpl['1990-2026']['rel'].get('off_excess_rms', np.nan):+.3f} PROP_full SR val "
                        f"skip1={st['perf']['PROP_full']['skip1']['1990-2026'].get('sharpe', np.nan):+.2f} "
                        f"MOM={st['perf']['MOM']['skip1']['1990-2026'].get('sharpe', np.nan):+.2f}")
            return rb

        res_b = cached("part_b", run_b, force, args.no_cache)
        res_b["ind49"] = {str(h): {"couplings": res_a["ind49"]["couplings"][str(h)],
                                   "strategies": strip_handles(res_a["ind49"]["strategies"][str(h)])} for h in (5, 21)}
        n_var["part_b"] = 3 * 2 * (len(LAMS) * len(PARTS) + 1)
        results["part_b"] = res_b
        fig_xs(res_b, core.RESULTS / "fig_E5_xs_coarse_graining.png")
        log("   saved fig_E5_xs_coarse_graining.png")

    # ------------------------------------------------------------------ (c) Meshulam-Bialek
    if "c" in parts:
        res_c = cached("part_c", lambda: part_c(np.random.default_rng(RNG_SEED + 4)), force, args.no_cache)
        results["part_c"] = res_c
        fig_mb(res_c, private_figure("fig_E5_meshulam_bialek.png"))  # withdrawn from results/ (data-terms audit)
        S = res_c["summary"]
        log(f"   MB: alpha_raw mean={S['alpha_raw_mean']:.3f} [{S['alpha_raw_min']:.3f},{S['alpha_raw_max']:.3f}] "
            f"alpha_resid={S['alpha_resid_mean']:.3f} null={S['alpha_null_mean']:.3f} "
            f"corr(alpha_raw,VIX)={S['corr_alpha_raw_vix']:.2f}; saved fig_E5_meshulam_bialek.png")

    # ------------------------------------------------------------------ (d) h*
    if "d" in parts and res_a is not None:
        log("(d) h* selection")
        res_strat = {u: res_a[u]["strategies"] for u in ("ind49", "size10", "sbm25")}
        hs, inc = hstar_table(res_strat, ("ind49", "size10", "sbm25"), D_by_u, fd, dates)
        results["part_d"] = {"h_star": hs, "cross_horizon_incremental_daily": inc}
        fig_hstar(res_a, core.RESULTS / "fig_E5_hstar_net_sharpe.png")
        for u in hs:
            for fam in FAMILIES:
                x = hs[u][fam]
                v = x["at_h_star"]["skip1"]["1990-2026"]
                r = x["at_h_star"]["skip1"]["2015-2026"]
                log(f"   {u:6s} {fam:12s} h*={x['h_star']:3d} lam={x['lam']} | val SR={v.get('sharpe', np.nan):+.2f} "
                    f"net10={v.get('sr_net10', np.nan):+.2f} a_t={v.get('alpha_t', np.nan):+.2f} "
                    f"BE={v.get('breakeven_bps', np.nan):.1f}bp | recent SR={r.get('sharpe', np.nan):+.2f}")

    # ------------------------------------------------------------------ (e) staleness diagnostics
    if "e" in parts and res_a is not None:
        log("(e) staleness diagnostics")
        res_e = cached("part_e", lambda: part_e(res_a, U, D_by_u, dates, Fd, fcols), force, args.no_cache)
        results["part_e"] = res_e
        n_var["part_e_drop_illiquid"] = 2 * 3 * (len(LAMS) * len(PARTS) + 1)
        n_var["part_e_lag_decay_evaluations"] = 3 * 5 * 4 * 4
        for u in ("ind49", "size10", "sbm25"):
            for h in ("1", "5", "21"):
                d = res_e["lag_decay"][u][h]["PROP_full"]
                log(f"   lag decay {u} h={h} PROP_full val SR by lag(days) " +
                    " ".join(f"{sd}:{d[sd]['1990-2026'].get('sharpe', np.nan):+.2f}" for sd in d))

    results["summary"] = build_summary(results)
    results["meta"]["n_variants_by_part"] = n_var
    results["meta"]["n_variants_tried"] = int(sum(n_var.values()))
    results["meta"]["runtime_sec"] = time.time() - T0
    out_name = "E5_rg_flow" if parts >= {"p", "a", "b", "c", "d", "e"} else "E5_rg_flow_partial"
    # Data terms (DATA_LICENSES.md, Cboe): part_c windows[].vix_mean is a rolling mean of the daily Cboe VIX close,
    # i.e. a derived index path. The full results go to data/private_results/ (git-ignored); the public copy in
    # results/ keeps the aggregate VIX statistics of part_c.summary but drops the per-window VIX means.
    core.save_json(results, out_name, directory=private_path(f"{out_name}.json").parent)
    public = dict(results)
    if isinstance(results.get("part_c"), dict) and "windows" in results["part_c"]:
        win = results["part_c"]["windows"]
        public["part_c"] = {**results["part_c"], "windows": [{k: v for k, v in w.items() if k != "vix_mean"} for w in win]}
        public["data_terms_redaction"] = {
            "date": "2027-01-02",
            "removed": f"part_c.windows[*].vix_mean: the mean of the Cboe VIX index over each of the {len(win)} rolling "
                       f"two-year windows ({win[0]['start'][:4]}-{win[-1]['end'][:4]}), a dated series derived from the "
                       f"VIX index path." if win else "part_c.windows[*].vix_mean",
            "reason": "Cboe allows one private copy of its index data; publishing daily-derived series or charts of "
                      "index paths is not allowed.",
            "kept": "part_c.summary correlations and VIX-quartile averages (aggregates); all other window statistics.",
            "full_copy": f"data/private_results/{out_name}.json (git-ignored; private use only)"}
    p = core.save_json(public, out_name)
    log(f"saved {p}  n_variants={results['meta']['n_variants_tried']}")


if __name__ == "__main__":
    main()
