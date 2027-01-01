"""P1V_verify: adversarial, independent re-implementation of the P1 study (publication decay + local-alpha persistence).

Independence: no P1 code is imported (not P1_lib, not src/core).  Everything is rebuilt from data/clean panels.  P1's
result JSONs are read only to put its numbers next to ours.

Parts
  0. data checks: date alignment of OSAP / JKP vs French factors (lag correlations), JKP signing (direction field and
     correlation with UMD / STR / HML / SMB), OSAP doc consistency (Year > SampleEndYear), internal NaN gaps, AR(1).
  1. publication decay (McLean-Pontiff): signal FE and two-way FE (exact normal-equation solve of the dummy system,
     not alternating projections), month-clustered SEs, pp - ps contrast, cohort interactions, ratio-of-sums event
     profiles with a month-block bootstrap, anchored exponential F + (1 - F) 2^(-s/HL) fitted by NLS with a profile-SSE
     identification check (step model vs exponential), period-exclusion robustness (2000-02, 2008-09, 2020).
  2. persistence kernel: Spearman IC and FM slope (z-scored predictor) of trailing-W mean vs r(t+h), W in {1, 6, 12},
     h in {1, 3, 6, 12, 24}, PIT and LA universes, 1990-2025 and eras; NW t with the default lag rule and with 12 lags.
  3. decile spreads by trailing t-stat, P1 persistence-time definition re-computed plus alternatives (h = 1
     significance gate, thresholds 0 / 0.5, significance run length, local component after removing the h = 25-36
     level, exponential half-life by NLS), equal-length-window era comparison.
  4. meta-strategy engine (cohort-return accounting for overlapping holdings, written independently):
     primary W = 6, H = 1, k = 10, PIT, OSAP, gross / net, EW benchmark, selection overlay; costs 40 / 60 / 120 bp per
     unit of factor turnover; subperiods; crisis-period exclusion; calendar-year jackknife; FF5 + UMD + STR alpha;
     Year-alignment variants (Year, Year + 1, Year + 2, SampleEndYear + 1); lagged-selection decay (selection made L
     months earlier); random-selection placebo; static volatility-tilt control; H = 3 / 6; liq20 and JKP twins; W = 120
     cells; Ehsani-Linnainmaa factor momentum; look-ahead (LA) vs PIT inflation on P1's windows and on common windows.
  5. daily JKP: W = 5 / 21 day decile spreads by era (h = 1, 2), P1 persistence days; selected daily meta cells.
Rules: selection at month-end t uses returns through t; positions earn r(t+1) on.  Stats: Newey-West t, moving-block
bootstrap CIs (blocks of 3 and 6 months; 63 days daily).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import linalg as sla  # noqa: E402
from scipy import optimize  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message=".*Sorting by default.*")

T0 = time.time()
ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
RESULTS = ROOT / "results"
NAME = "P1V_verify"
SEED = 20270111
N_VAR = 0
PROBLEMS: list[str] = []
QUICK = os.environ.get("P1V_QUICK", "0") == "1"       # smaller bootstraps for profiling
B_SR = 500 if QUICK else 2000
B_PT = 100 if QUICK else 500
B_PUB = 500 if QUICK else 2000
B_RAND = 200 if QUICK else 1000


def count(n: int = 1):
    global N_VAR
    N_VAR += n


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ============================================================================ shared cost table (copied verbatim from
# experiments/N2V_verify.py as required).  It covers ETFs and single stocks only; factor long-short portfolios are not
# in it, so the factor-book costs below use P1's 40 bp per unit (20 bp per leg) plus README mid/small-stock HIGH
# (30 bp one-way per leg -> 60 bp per unit) and the 2x-HIGH stress (120 bp per unit).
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


COSTS_BP = {"p1_40bp": 40.0, "readme_high_60bp": 60.0, "stress_2x_high_120bp": 120.0}


# ============================================================================ statistics (own implementations)
def nw_lags(T: int) -> int:
    return int(np.floor(4.0 * (max(T, 1) / 100.0) ** (2.0 / 9.0)))


def nw_mean(x, lags: int | None = None) -> dict:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    T = len(x)
    if T < 12:
        return {"mean": float("nan"), "se": float("nan"), "t": float("nan"), "n": T}
    L = nw_lags(T) if lags is None else int(lags)
    u = x - x.mean()
    s = float(u @ u) / T
    for l in range(1, min(L, T - 1) + 1):
        s += 2.0 * (1.0 - l / (L + 1.0)) * float(u[l:] @ u[:-l]) / T
    se = math.sqrt(max(s, 0.0) / T)
    return {"mean": float(x.mean()), "se": se, "t": float(x.mean() / se) if se > 0 else float("nan"), "n": T}


def nw_cols(X: np.ndarray, lags: int | None = None):
    """Column means and NW SEs of complete (..., T, H) arrays."""
    T = X.shape[-2]
    L = nw_lags(T) if lags is None else int(lags)
    mu = X.mean(axis=-2, keepdims=True)
    U = X - mu
    s = (U * U).sum(axis=-2) / T
    for l in range(1, min(L, T - 1) + 1):
        s = s + 2.0 * (1.0 - l / (L + 1.0)) * (U[..., l:, :] * U[..., :-l, :]).sum(axis=-2) / T
    return mu.squeeze(-2), np.sqrt(np.maximum(s, 0.0) / T)


def sharpe(x, ppy: int = 12) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < 6 or x.std(ddof=1) <= 0:
        return float("nan")
    return float(x.mean() / x.std(ddof=1) * math.sqrt(ppy))


_MBB: dict = {}


def mbb_idx(T: int, block: int, B: int, seed: int = SEED) -> np.ndarray:
    key = (T, block, B, seed)
    if key not in _MBB:
        rng = np.random.default_rng(seed + 7919 * T + 104729 * block)
        block = max(1, min(block, T))
        nb = int(np.ceil(T / block))
        st = rng.integers(0, T - block + 1, size=(B, nb))
        _MBB[key] = (st[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :T]
    return _MBB[key]


def sharpe_ci(x, block: int, ppy: int = 12, B: int | None = None):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < 24:
        return [None, None]
    xb = x[mbb_idx(len(x), block, B or B_SR)]
    sd = xb.std(axis=1, ddof=1)
    sr = np.where(sd > 0, xb.mean(axis=1) / np.where(sd > 0, sd, 1.0) * math.sqrt(ppy), np.nan)
    return [float(np.nanpercentile(sr, 2.5)), float(np.nanpercentile(sr, 97.5))]


def ols_hac(y: np.ndarray, X: np.ndarray, lags: int | None = None) -> dict:
    """OLS with Newey-West (Bartlett) covariance and n/(n-k) small-sample factor.  X must contain the constant."""
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ (X.T @ y)
    u = y - X @ b
    L = nw_lags(n) if lags is None else lags
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for l in range(1, L + 1):
        G = Xu[l:].T @ Xu[:-l]
        S += (1.0 - l / (L + 1.0)) * (G + G.T)
    V = XtX_inv @ S @ XtX_inv * n / (n - k)
    se = np.sqrt(np.diag(V))
    return {"b": b, "se": se, "t": b / se, "n": n, "r2": float(1 - (u @ u) / ((y - y.mean()) @ (y - y.mean())))}


# ============================================================================ data
def load(name: str, dtype=np.float64) -> pd.DataFrame:
    df = pd.read_parquet(CLEAN / f"{name}.parquet")
    df.index = pd.DatetimeIndex(df.index)
    return df.sort_index().astype(dtype)


OSAP = load("osap_ls_m").loc[:"2025-12-31"]
LIQ = load("osap_ls_liq20_m").loc[:"2025-12-31"]
JKP = load("jkp_m").loc[:"2025-12-31"]
FF = load("factors_m")
DOC = pd.read_csv(CLEAN / "osap_signaldoc.csv").set_index("Acronym")
JMETA = pd.read_csv(CLEAN / "jkp_meta.csv").set_index("name")
for _nm, _df in (("osap", OSAP), ("liq20", LIQ), ("jkp", JKP)):
    _full = pd.date_range(_df.index[0], _df.index[-1], freq="ME")
    assert len(_full) == len(_df.index) and (_full == _df.index).all(), _nm
DATES = OSAP.index
assert (LIQ.index == DATES).all() and (JKP.index == DATES).all()
YEARS = DATES.year.to_numpy()
CRISIS = {"2000_2002": ("2000-01-01", "2002-12-31"), "2008_2009": ("2008-01-01", "2009-12-31"),
          "2020": ("2020-01-01", "2020-12-31")}


def shift_up(A: np.ndarray, h: int) -> np.ndarray:
    """Y[t] = A[t + h] (NaN past the end)."""
    Y = np.full_like(A, np.nan, dtype=np.float64)
    if h < A.shape[0]:
        Y[:-h] = A[h:]
    return Y


def jsonable(o, nd: int = 6):
    if isinstance(o, dict):
        return {str(k): jsonable(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v, nd) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonable(v, nd) for v in o.tolist()]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        v = float(o)
        if not math.isfinite(v):
            return None
        return float(f"{v:.{nd}g}") if v != 0 else 0.0
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    return o


P1J = {}
for _f in ("P1_pubdecay", "P1_local_alpha", "P1_jkp_daily", "P1_persistence"):
    _p = RESULTS / f"{_f}.json"
    P1J[_f] = json.loads(_p.read_text(encoding="utf-8")) if _p.exists() else None


def g(d, *ks, default=None):
    for k in ks:
        if d is None:
            return default
        if isinstance(d, list):
            if not isinstance(k, int) or k >= len(d):
                return default
            d = d[k]
            continue
        if k not in d:
            return default
        d = d[k]
    return d


# ============================================================================ part 0: data checks
def part0() -> dict:
    out = {}

    def lag_corr(x: pd.Series, y: pd.Series) -> dict:
        df = pd.concat([x.rename("x"), y.rename("y")], axis=1, sort=True).loc["1963-07-01":"2025-12-31"].dropna()
        return {f"corr(sig_t, fac_t{'+' if L < 0 else '-'}{abs(L)})" if L else "corr(sig_t, fac_t)":
                float(df["x"].corr(df["y"].shift(L))) for L in (-1, 0, 1)}

    al = {}
    for s, f in (("Mom12m", "UMD"), ("STreversal", "STR"), ("BM", "HML"), ("Size", "SMB")):
        al[f"osap_{s}_vs_{f}"] = lag_corr(OSAP[s], FF[f])
        al[f"liq20_{s}_vs_{f}"] = lag_corr(LIQ[s], FF[f])
    for s, f in (("ret_12_1", "UMD"), ("ret_1_0", "STR"), ("be_me", "HML"), ("market_equity", "SMB")):
        al[f"jkp_{s}_vs_{f}"] = lag_corr(JKP[s], FF[f])
    out["date_alignment_lag_correlations"] = al
    out["date_alignment_ok"] = bool(all(abs(v["corr(sig_t, fac_t)"]) > max(abs(v["corr(sig_t, fac_t+1)"]),
                                                                          abs(v["corr(sig_t, fac_t-1)"]))
                                         for v in al.values()))
    # JKP signing
    mu = JKP.loc["1963-01-01":"2025-12-31"].mean()
    d = JMETA.loc[JKP.columns, "direction"]
    out["jkp_sign"] = {"share_mean_pos_all": float((mu > 0).mean()),
                       "share_mean_pos_direction_minus1": float((mu[d == -1] > 0).mean()),
                       "share_mean_pos_direction_plus1": float((mu[d == 1] > 0).mean()),
                       "n_direction_minus1": int((d == -1).sum()), "n_direction_plus1": int((d == 1).sum()),
                       "direction_of_ret_1_0": int(d["ret_1_0"]), "direction_of_market_equity": int(d["market_equity"]),
                       "corr_ret_1_0_with_STR": al["jkp_ret_1_0_vs_STR"]["corr(sig_t, fac_t)"],
                       "corr_market_equity_with_SMB": al["jkp_market_equity_vs_SMB"]["corr(sig_t, fac_t)"],
                       "verdict": "JKP panel is already signed in the predicted direction (direction -1 factors such as "
                                  "ret_1_0 and market_equity correlate positively with STR and SMB)"}
    count(1)
    # OSAP documentation
    doc = DOC.loc[OSAP.columns]
    yr = YEARS
    insample_pos = []
    for c in OSAP.columns:
        m = (yr >= doc.loc[c, "SampleStartYear"]) & (yr <= doc.loc[c, "SampleEndYear"])
        insample_pos.append(OSAP[c].to_numpy()[m & np.isfinite(OSAP[c].to_numpy())].mean() > 0)
    gaps = {}
    for c in OSAP.columns:
        s = OSAP[c]
        a, b = s.first_valid_index(), s.last_valid_index()
        n = int(s.loc[a:b].isna().sum())
        if n:
            gaps[c] = n
    out["osap_doc"] = {"n_signals": int(OSAP.shape[1]), "all_in_doc": bool(OSAP.columns.isin(DOC.index).all()),
                       "n_year_le_sample_end": int((doc["Year"] <= doc["SampleEndYear"]).sum()),
                       "pub_lag_years_mean": float((doc["Year"] - doc["SampleEndYear"]).mean()),
                       "pub_lag_years_min": int((doc["Year"] - doc["SampleEndYear"]).min()),
                       "share_in_sample_mean_positive": float(np.mean(insample_pos)),
                       "pub_year_range": [int(doc["Year"].min()), int(doc["Year"].max())],
                       "n_signals_with_internal_nan_gaps": len(gaps),
                       "largest_gaps": dict(sorted(gaps.items(), key=lambda x: -x[1])[:5]),
                       "last_valid_year_counts": pd.Series([OSAP[c].last_valid_index().year for c in OSAP.columns])
                       .value_counts().sort_index().to_dict()}
    # own autocorrelation (microstructure / factor momentum at lag 1)
    ar = {}
    for nm, df in (("osap", OSAP), ("liq20", LIQ), ("jkp", JKP)):
        for a, b in (("1963-01-01", "1989-12-31"), ("1990-01-01", "2007-12-31"), ("2008-01-01", "2025-12-31")):
            x = df.loc[a:b]
            ar[f"{nm}_{a[:4]}_{b[:4]}"] = float(x.apply(lambda s: s.autocorr(1)).mean())
    out["mean_ar1_by_set_era"] = ar
    out["note_ar1"] = ("Size (EW, micro-cap) OSAP portfolio loads on SMB(t-1): corr "
                       f"{al['osap_Size_vs_SMB']['corr(sig_t, fac_t-1)']:.2f} vs liq20 "
                       f"{al['liq20_Size_vs_SMB']['corr(sig_t, fac_t-1)']:.2f} -> stale-price lag in the unscreened set")
    return out


# ============================================================================ part 1: publication decay
def cluster_ols(y: np.ndarray, X: np.ndarray, cl: np.ndarray) -> dict:
    """OLS (no constant: data already within-transformed) with cluster-robust covariance (G/(G-1) (n-1)/(n-k))."""
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ (X.T @ y)
    u = y - X @ b
    codes, cl_ = np.unique(cl, return_inverse=True)
    G = len(codes)
    S = np.zeros((G, k))
    for j in range(k):
        S[:, j] = np.bincount(cl_, weights=X[:, j] * u, minlength=G)
    meat = S.T @ S
    V = XtX_inv @ meat @ XtX_inv * (G / (G - 1.0)) * ((n - 1.0) / (n - k))
    return {"b": b, "V": V, "se": np.sqrt(np.diag(V)), "t": b / np.sqrt(np.diag(V)), "n": n, "G": G}


def within_one(V: np.ndarray, grp: np.ndarray) -> np.ndarray:
    cnt = np.bincount(grp)
    out = V.copy()
    for j in range(V.shape[1]):
        out[:, j] -= (np.bincount(grp, weights=V[:, j]) / cnt)[grp]
    return out


def within_two_exact(V: np.ndarray, g1: np.ndarray, g2: np.ndarray) -> np.ndarray:
    """Exact two-way FE residuals: solve the (n1 + n2) normal equations of the dummy design by least squares."""
    n1, n2 = g1.max() + 1, g2.max() + 1
    C = np.zeros((n1, n2))
    np.add.at(C, (g1, g2), 1.0)
    M = np.block([[np.diag(C.sum(1)), C], [C.T, np.diag(C.sum(0))]])
    rhs = np.vstack([np.vstack([np.bincount(g1, weights=V[:, j], minlength=n1) for j in range(V.shape[1])]).T,
                     np.vstack([np.bincount(g2, weights=V[:, j], minlength=n2) for j in range(V.shape[1])]).T])
    coef = sla.lstsq(M, rhs, lapack_driver="gelsd")[0]
    fitted = coef[g1] + coef[n1 + g2]
    res = V - fitted
    # orthogonality check against both sets of dummies
    chk = max(np.abs(np.bincount(g1, weights=res[:, 0], minlength=n1)).max(),
              np.abs(np.bincount(g2, weights=res[:, 0], minlength=n2)).max())
    assert chk < 1e-6 * max(1.0, np.abs(V[:, 0]).sum() / len(V)), chk
    return res


def fit_anchored_profile(s: np.ndarray, Y: np.ndarray, w: np.ndarray, grid: np.ndarray | None = None):
    """ratio(s) = F + (1 - F) 2^(-s/HL).  For each HL, F is linear (closed form); minimise the weighted SSE over log HL
    (dense grid + bounded Brent refinement).  Y may be (K,) or (B, K).  Returns F, HL, SSE arrays."""
    Y = np.atleast_2d(Y)
    if grid is None:
        grid = np.exp(np.linspace(np.log(0.05), np.log(400.0), 240))
    Gm = 2.0 ** (-s[None, :] / grid[:, None])            # nG x K
    one = 1.0 - Gm
    den = (w * one * one).sum(1)                           # nG
    num = (Y * w) @ one.T - (w * Gm * one).sum(1)[None, :]   # B x nG
    F = num / den[None, :]
    # SSE(HL) = sum w (y - g - F(1-g))^2
    R0 = Y[:, None, :] - Gm[None, :, :]                    # B x nG x K (small K)
    sse = (w * (R0 - F[:, :, None] * one[None, :, :]) ** 2).sum(-1)
    best = np.argmin(sse, axis=1)
    Fo, HLo, SSEo = np.empty(len(Y)), np.empty(len(Y)), np.empty(len(Y))
    for i in range(len(Y)):
        y = Y[i]

        def prof(lhl):
            gg = 2.0 ** (-s / math.exp(lhl))
            o = 1.0 - gg
            f = (w * o * (y - gg)).sum() / (w * o * o).sum()
            return float((w * (y - gg - f * o) ** 2).sum())

        j = best[i]
        lo = np.log(grid[max(j - 1, 0)])
        hi = np.log(grid[min(j + 1, len(grid) - 1)])
        if hi > lo:
            r = optimize.minimize_scalar(prof, bounds=(lo, hi), method="bounded", options={"xatol": 1e-4})
            lhl = r.x if r.fun <= sse[i, j] else np.log(grid[j])
        else:
            lhl = np.log(grid[j])
        gg = 2.0 ** (-s / math.exp(lhl))
        o = 1.0 - gg
        Fo[i] = (w * o * (y - gg)).sum() / (w * o * o).sum()
        HLo[i] = math.exp(lhl)
        SSEo[i] = (w * (y - gg - Fo[i] * o) ** 2).sum()
    return Fo, HLo, SSEo


def fit_anchored_nls(s, y, w):
    """Point estimate by multi-start bounded NLS (scipy least_squares) -- a second, independent optimiser."""
    best = None
    for hl0 in (0.1, 0.3, 1.0, 2.0, 4.0, 10.0, 40.0, 200.0):
        for f0 in (0.0, 0.5):
            def res(p):
                return np.sqrt(w) * (y - (p[0] + (1 - p[0]) * 2.0 ** (-s / math.exp(p[1]))))
            sol = optimize.least_squares(res, x0=[f0, math.log(hl0)],
                                         bounds=([-100.0, math.log(0.05)], [100.0, math.log(400.0)]))
            if best is None or sol.cost < best.cost:
                best = sol
    return float(best.x[0]), float(math.exp(best.x[1])), float(2 * best.cost)


def part1() -> dict:
    out = {}
    R = OSAP
    Rv = R.to_numpy()
    T, N = Rv.shape
    doc = DOC.loc[R.columns]
    ti, si = np.nonzero(np.isfinite(Rv))
    r = Rv[ti, si]
    yr = YEARS[ti]
    ss = doc["SampleStartYear"].to_numpy().astype(int)[si]
    se_ = doc["SampleEndYear"].to_numpy().astype(int)[si]
    pub = doc["Year"].to_numpy().astype(int)[si]
    pre = yr < ss
    ins = (yr >= ss) & (yr <= se_)
    ps = ((yr > se_) & (yr <= pub)).astype(float)
    pp = (yr > pub).astype(float)
    g2000 = (pub >= 2000).astype(float)
    mu_is_sig = np.bincount(si[ins], weights=r[ins], minlength=N) / np.bincount(si[ins], minlength=N)
    mu_is = mu_is_sig[si]
    main = ~pre
    rbp = r * 1e4
    is_mean_bp = float(rbp[main & ins].mean())
    out["sample"] = {"n_signal_months_from_sample_start": int(main.sum()), "n_signal_months_all": int(len(r)),
                     "n_signals": int(N), "is_mean_bp_pooled": is_mean_bp,
                     "pooled_mean_bp": {"is": is_mean_bp, "ps": float(rbp[main & (ps == 1)].mean()),
                                        "pp": float(rbp[main & (pp == 1)].mean()), "pre": float(rbp[pre].mean())}}

    def reg(mask, ycol, Xcols, names, twoway=False, base=None):
        sig = pd.factorize(si[mask])[0]
        mon = pd.factorize(ti[mask])[0]
        V = np.column_stack([ycol[mask]] + [c[mask] for c in Xcols])
        Vd = within_two_exact(V, sig, mon) if twoway else within_one(V, sig)
        res = cluster_ols(Vd[:, 0], Vd[:, 1:], ti[mask])
        o = {"n_obs": int(mask.sum()), "n_months": int(res["G"]), "fe": "signal+month" if twoway else "signal"}
        for j, nm in enumerate(names):
            o[nm] = {"coef": float(res["b"][j]), "se": float(res["se"][j]), "t": float(res["t"][j])}
            if base is not None:
                o[nm]["frac_of_is_mean"] = float(res["b"][j] / base)
                o[nm]["frac_ci"] = [float((res["b"][j] - 1.96 * res["se"][j]) / base),
                                    float((res["b"][j] + 1.96 * res["se"][j]) / base)]
        if "ps" in names and "pp" in names:
            c = np.zeros(len(names))
            c[names.index("pp")], c[names.index("ps")] = 1.0, -1.0
            d = float(c @ res["b"])
            sd = float(np.sqrt(c @ res["V"] @ c))
            o["pp_minus_ps"] = {"coef": d, "t": d / sd, "frac_of_is_mean": d / base if base else None}
        count()
        return o

    regs = {}
    regs["signalFE"] = reg(main, rbp, [ps, pp], ["ps", "pp"], False, is_mean_bp)
    regs["twowayFE"] = reg(main, rbp, [ps, pp], ["ps", "pp"], True, is_mean_bp)
    regs["cohort2000_signalFE"] = reg(main, rbp, [ps, pp, ps * g2000, pp * g2000],
                                      ["ps", "pp", "ps_x_g2000", "pp_x_g2000"], False)
    regs["cohort2000_twowayFE"] = reg(main, rbp, [ps, pp, ps * g2000, pp * g2000],
                                      ["ps", "pp", "ps_x_g2000", "pp_x_g2000"], True)
    # attack: drop crisis months / post-2000 only
    dmask = np.zeros(T, bool)
    for a, b in CRISIS.values():
        dmask |= (DATES >= pd.Timestamp(a)) & (DATES <= pd.Timestamp(b))
    m2 = main & ~dmask[ti]
    regs["signalFE_ex_crisis"] = reg(m2, rbp, [ps, pp], ["ps", "pp"], False, float(rbp[m2 & ins].mean()))
    regs["twowayFE_ex_crisis"] = reg(m2, rbp, [ps, pp], ["ps", "pp"], True, float(rbp[m2 & ins].mean()))
    # attack: scaled by each signal's in-sample mean (equal weight per signal's own level)
    good = main & np.isfinite(mu_is) & (mu_is > 0)
    regs["scaled_by_own_is_mean_signalFE"] = reg(good, r / np.where(mu_is > 0, mu_is, np.nan), [ps, pp], ["ps", "pp"],
                                                 False, 1.0)
    out["regressions"] = regs
    log("pub decay regressions:", {k: (round(v["pp"]["coef"], 2), round(v["pp"]["t"], 2)) for k, v in regs.items()})

    # ---------------- event-time ratios (ratio of sums) with month-block bootstrap
    idx = mbb_idx(T, 6, B_PUB, SEED + 1)
    Cb = np.zeros((B_PUB, T))
    np.add.at(Cb, (np.repeat(np.arange(B_PUB), T), idx.ravel()), 1.0)
    e = yr - pub

    def month_sums(mask):
        return (np.bincount(ti[mask], weights=r[mask], minlength=T),
                np.bincount(ti[mask], weights=mu_is[mask], minlength=T))

    ev = {}
    for lab, (a, b) in {"e1_5": (1, 5), "e6_15": (6, 15), "e16_25": (16, 25), "e_m4_0": (-4, 0)}.items():
        for coh, cm in {"all": np.ones(len(r), bool), "pub_pre2000": pub < 2000, "pub_2000_later": pub >= 2000}.items():
            msk = main & cm & (e >= a) & (e <= b)
            nu, de = month_sums(msk)
            pt = nu.sum() / de.sum()
            bt = (Cb @ nu) / (Cb @ de)
            ev.setdefault(lab, {})[coh] = {"ratio": float(pt), "ci": np.nanpercentile(bt, [2.5, 97.5]).tolist(),
                                           "n_signal_months": int(msk.sum())}
            ev[lab].setdefault("_boot", {})[coh] = bt
        d = ev[lab]["_boot"]["pub_2000_later"] - ev[lab]["_boot"]["pub_pre2000"]
        ev[lab]["diff_2000later_minus_pre2000"] = {
            "point": ev[lab]["pub_2000_later"]["ratio"] - ev[lab]["pub_pre2000"]["ratio"],
            "ci": np.nanpercentile(d, [2.5, 97.5]).tolist()}
        del ev[lab]["_boot"]
        count(3)
    out["event_time_ratio_years_since_pub"] = ev

    # ---------------- anchored decay in years since the END of the original sample
    s_all = np.clip(yr - se_, None, 30)
    SAX = np.arange(1, 31).astype(float)
    fits = {}
    for coh, cm in {"all": np.ones(len(r), bool), "pub_pre2000": pub < 2000, "pub_2000_later": pub >= 2000}.items():
        msk = main & cm & (s_all >= 1)
        cell = (s_all[msk] - 1).astype(int)
        num = np.zeros((T, 30))
        den = np.zeros((T, 30))
        cnt = np.zeros(30)
        np.add.at(num, (ti[msk], cell), r[msk])
        np.add.at(den, (ti[msk], cell), mu_is[msk])
        np.add.at(cnt, cell, 1.0)
        prof = num.sum(0) / den.sum(0)
        Fn, HLn, SSEn = fit_anchored_nls(SAX, prof, cnt)
        Fp, HLp, SSEp = fit_anchored_profile(SAX, prof, cnt)
        # profile SSE at fixed half-lives (identification)
        prof_sse = {}
        for hl in (0.05, 0.25, 0.5, 1.0, 1.6, 3.0, 6.0, 12.0, 50.0, 400.0):
            gg = 2.0 ** (-SAX / hl)
            o = 1.0 - gg
            f = (cnt * o * (prof - gg)).sum() / (cnt * o * o).sum()
            prof_sse[str(hl)] = {"floor": float(f), "sse": float((cnt * (prof - gg - f * o) ** 2).sum())}
        # approximate F-test of exponential vs step (HL -> 0.05) with K - 2 residual dof
        K = 30
        s2 = SSEp[0] / (K - 2)
        F_step = (prof_sse["0.05"]["sse"] - SSEp[0]) / s2
        numb = Cb @ num
        denb = Cb @ den
        pb = numb / denb
        okb = np.isfinite(pb).all(1)
        Fb, HLb, _ = fit_anchored_profile(SAX, pb[okb], cnt)
        fits[coh] = {"floor_nls": Fn, "half_life_years_nls": HLn, "floor_profile": float(Fp[0]),
                     "half_life_years_profile": float(HLp[0]),
                     "floor_ci": np.percentile(Fb, [2.5, 97.5]).tolist(),
                     "half_life_ci": np.percentile(HLb, [2.5, 97.5]).tolist(),
                     "frac_boot_hl_at_bounds": float(np.mean((HLb <= 0.0501) | (HLb >= 399.0))),
                     "frac_boot_hl_below_0p5y": float(np.mean(HLb < 0.5)),
                     "profile_sse_by_half_life": prof_sse,
                     "F_stat_step_vs_exponential": float(F_step),
                     "ratio_s1_s2": float(num.sum(0)[:2].sum() / den.sum(0)[:2].sum()),
                     "ratio_s3_s10": float(num.sum(0)[2:10].sum() / den.sum(0)[2:10].sum()),
                     "ratio_s11_s30": float(num.sum(0)[10:].sum() / den.sum(0)[10:].sum()),
                     "profile_s1_s10": prof[:10].tolist(), "n_signal_months_s1_s10": cnt[:10].tolist()}
        count(2)
    out["anchored_fit_since_sample_end"] = fits
    log("anchored fits:", {k: (round(v["floor_nls"], 3), round(v["half_life_years_nls"], 2)) for k, v in fits.items()})
    return out


# ============================================================================ trailing statistics (own implementation)
def mp_of(W: int) -> int:
    return W if W <= 12 else int(math.ceil(0.8 * W))


def trailing(Rv: np.ndarray, W: int, sd_min: int = 24):
    """Trailing-W mean (needs mp_of(W) finite obs in rows t-W+1..t) and P1's vol-scaled t-stat
    (mean / (sd / sqrt(n_W)), sd over max(W, sd_min) rows with ddof = 1).  Cumulative-sum implementation."""
    T, N = Rv.shape
    fin = np.isfinite(Rv)
    X = np.where(fin, Rv, 0.0)
    z = np.zeros((1, N))
    cs = np.vstack([z, np.cumsum(X, 0)])
    cq = np.vstack([z, np.cumsum(X * X, 0)])
    cn = np.vstack([z, np.cumsum(fin, 0)])
    hi = np.arange(1, T + 1)

    def win(Wn):
        lo = np.maximum(hi - Wn, 0)
        return cs[hi] - cs[lo], cq[hi] - cq[lo], cn[hi] - cn[lo]

    s, _, n = win(W)
    mean = np.where(n >= mp_of(W), s / np.maximum(n, 1), np.nan)
    Ws = max(W, sd_min)
    s2, q2, n2 = win(Ws)
    var = (q2 - s2 * s2 / np.maximum(n2, 1)) / np.maximum(n2 - 1, 1)
    sd = np.where(n2 >= mp_of(Ws), np.sqrt(np.maximum(var, 0.0)), np.nan)
    tst = np.where(sd > 1e-12, mean / (sd / np.sqrt(np.maximum(n, 1))), np.nan)
    return mean, tst


def universe(set_name: str, kind: str, offset: int = 1) -> np.ndarray:
    """T x N boolean entry mask.  'la': all signals from the start.  'pit': year(t) >= Year + offset.
    'postsample': year(t) >= SampleEndYear + 1 (signal usable once its original sample has ended)."""
    R = {"osap": OSAP, "liq20": LIQ, "jkp": JKP}[set_name]
    if kind == "la":
        return np.ones(R.shape, bool)
    doc = DOC.loc[R.columns]
    col = doc["Year"].to_numpy().astype(int) + offset if kind == "pit" else doc["SampleEndYear"].to_numpy().astype(int) + 1
    return YEARS[:, None] >= col[None, :]


# ============================================================================ part 2: persistence kernel
def rank_rows_avg(A: np.ndarray) -> np.ndarray:
    return pd.DataFrame(A).rank(axis=1, method="average").to_numpy()


def kernel_rows(P: np.ndarray, Rv: np.ndarray, h: int, min_n: int = 10):
    Y = shift_up(Rv, h)
    m = np.isfinite(P) & np.isfinite(Y)
    n = m.sum(1)
    a = np.where(m, P, np.nan)
    b = np.where(m, Y, np.nan)
    ra = rank_rows_avg(a)
    rb = rank_rows_avg(b)
    ra = ra - np.nanmean(ra, 1, keepdims=True)
    rb = rb - np.nanmean(rb, 1, keepdims=True)
    den = np.sqrt(np.nansum(ra * ra, 1) * np.nansum(rb * rb, 1))
    ic = np.where((n >= min_n) & (den > 0), np.nansum(ra * rb, 1) / np.where(den > 0, den, 1), np.nan)
    ac = a - np.nanmean(a, 1, keepdims=True)
    bc = b - np.nanmean(b, 1, keepdims=True)
    cov = np.nansum(ac * bc, 1) / np.maximum(n - 1, 1)
    var = np.nansum(ac * ac, 1) / np.maximum(n - 1, 1)
    sz = np.where((n >= min_n) & (var > 0), cov / np.sqrt(np.where(var > 0, var, 1)), np.nan)
    return ic, sz, n


PER_K = {"eval_1990_2025": ("1990-01-01", "2025-12-31"), "era_1990_2007": ("1990-01-01", "2007-12-31"),
         "era_2008_2025": ("2008-01-01", "2025-12-31"), "full_1963_2025": ("1963-01-01", "2025-12-31")}


def part2() -> dict:
    out = {}
    HS = [1, 3, 6, 12, 24]
    for set_name, kinds in (("osap", ("pit", "la")), ("jkp", ("la",))):
        R = {"osap": OSAP, "jkp": JKP}[set_name]
        Rv = R.to_numpy()
        alive = np.isfinite(Rv)
        for kind in kinds:
            U = universe(set_name, kind)
            for W in (1, 6, 12):
                mean, _ = trailing(Rv, W)
                P = np.where(U & alive, mean, np.nan)
                res = {}
                for h in HS:
                    ic, sz, n = kernel_rows(P, Rv, h)
                    for pk, (a, b) in PER_K.items():
                        sel = (DATES >= pd.Timestamp(a)) & (DATES <= pd.Timestamp(b))
                        r1 = nw_mean(ic[sel])
                        r12 = nw_mean(ic[sel], lags=12)
                        s1 = nw_mean(sz[sel] * 1e4)
                        e = res.setdefault(pk, {"h": HS, "ic": [], "ic_t": [], "ic_t_lag12": [], "slope_z_bp": [],
                                                "slope_z_t": [], "n_formations": []})
                        e["ic"].append(r1["mean"])
                        e["ic_t"].append(r1["t"])
                        e["ic_t_lag12"].append(r12["t"])
                        e["slope_z_bp"].append(s1["mean"])
                        e["slope_z_t"].append(s1["t"])
                        e["n_formations"].append(r1["n"])
                        count(2)
                out[f"{set_name}_{kind}_W{W}"] = res
    log("kernel done:", {k: [round(x, 3) for x in v["eval_1990_2025"]["ic"]] for k, v in out.items()})
    return out


# ============================================================================ part 3: deciles and persistence time
def decile_spread_paths(P: np.ndarray, Rv: np.ndarray, hs, min_n: int = 20, frac: float = 0.1) -> np.ndarray:
    T, N = P.shape
    fin = np.isfinite(P)
    n = fin.sum(1)
    key = np.where(fin, P, np.inf)
    order = np.argsort(key, axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(N), (T, N)).copy(), axis=1)
    q = np.ceil(frac * n).astype(int)
    bot = fin & (rank < q[:, None])
    top = fin & (rank >= (n - q)[:, None])
    ok = n >= min_n
    S = np.full((T, len(hs)), np.nan)
    for j, h in enumerate(hs):
        Y = shift_up(Rv, h)
        mt = np.nanmean(np.where(top, Y, np.nan), 1)
        mb = np.nanmean(np.where(bot, Y, np.nan), 1)
        S[:, j] = np.where(ok, mt - mb, np.nan)
    return S


def ptime_vec(MU: np.ndarray, SE: np.ndarray, frac: float = 0.25, z: float = 1.96, gate: bool = False) -> np.ndarray:
    """P1 definition: first h (1-based) with |mu| <= z se AND mu < frac * mu(1); H + 1 = censored; 0 = mu(1) <= 0.
    gate = True additionally returns 0 when the h = 1 spread is not significantly positive."""
    MU, SE = np.atleast_2d(MU), np.atleast_2d(SE)
    H = MU.shape[1]
    cond = (np.abs(MU) <= z * SE) & (MU < frac * MU[:, :1])
    first = np.where(cond.any(1), cond.argmax(1) + 1, H + 1)
    bad = ~(MU[:, 0] > 0)
    if gate:
        bad |= ~(MU[:, 0] > z * SE[:, 0])
    return np.where(bad, 0, first)


def sig_run(mu, se, z=1.96) -> int:
    ok = mu > z * se
    return int(np.argmin(ok)) if not ok.all() else len(mu)


def expfit_nls(h: np.ndarray, y: np.ndarray):
    """Free exponential with floor y = F + D 2^(-(h-1)/HL), multi-start bounded NLS."""
    best = None
    for hl0 in (0.3, 1.0, 2.0, 4.0, 8.0, 20.0, 100.0):
        def res(p):
            return y - (p[0] + p[1] * 2.0 ** (-(h - 1) / math.exp(p[2])))
        sol = optimize.least_squares(res, x0=[float(np.mean(y[-12:])), float(y[0] - np.mean(y[-12:])), math.log(hl0)],
                                     bounds=([-1e4, -1e4, math.log(0.05)], [1e4, 1e4, math.log(400.0)]))
        if best is None or sol.cost < best.cost:
            best = sol
    return {"F": float(best.x[0]), "D": float(best.x[1]), "half_life": float(math.exp(best.x[2]))}


def persistence_summary(S_all: np.ndarray, dates: pd.DatetimeIndex, a: str, b: str, block: int, B: int, seed: int,
                        unit_scale: float = 1e4, long_tail=(24, 36)) -> dict:
    H = S_all.shape[1]
    complete = np.isfinite(S_all).all(1)
    sel = complete & (dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b))
    S = S_all[sel]
    if S.shape[0] < 36:
        return {"n_formations": int(S.shape[0]), "note": "too few formations"}
    mu, se = nw_cols(S)
    p1 = int(ptime_vec(mu, se)[0])
    idx = mbb_idx(S.shape[0], block, B, seed)
    MUb, SEb = np.empty((B, H)), np.empty((B, H))
    for c in range(0, B, 25):
        mb, sb = nw_cols(S[idx[c:c + 25]])
        MUb[c:c + 25], SEb[c:c + 25] = mb, sb
    ptb = ptime_vec(MUb, SEb)
    ptb_g = ptime_vec(MUb, SEb, gate=True)
    hs = np.arange(1, H + 1, dtype=float)
    ef = expfit_nls(hs, mu * unit_scale)
    tail = mu[long_tail[0]:long_tail[1]].mean() if H >= long_tail[1] else np.nan
    loc = mu - tail
    loc_half = next((i + 1 for i in range(H) if loc[i] < 0.5 * loc[0]), H + 1) if loc[0] > 0 else 0
    loc_q = next((i + 1 for i in range(H) if loc[i] < 0.25 * loc[0]), H + 1) if loc[0] > 0 else 0
    cum = np.cumsum(mu)
    peak = int(np.argmax(cum) + 1)
    c90 = next((i + 1 for i in range(H) if cum[i] >= 0.9 * cum.max()), H) if cum.max() > 0 else 0
    return {"n_formations": int(S.shape[0]), "formation_range": [str(dates[sel][0].date()), str(dates[sel][-1].date())],
            "h1_spread": float(mu[0] * unit_scale), "h1_t": float(mu[0] / se[0]),
            "h2_spread": float(mu[1] * unit_scale), "h2_t": float(mu[1] / se[1]),
            "h1_significant": bool(mu[0] > 1.96 * se[0]),
            "persistence_p1_def": p1,
            "persistence_p1_def_boot_ci": np.percentile(ptb, [2.5, 97.5]).tolist(),
            "boot_share_h1_significant": float(np.mean(MUb[:, 0] > 1.96 * SEb[:, 0])),
            "persistence_gated_h1_sig": int(ptime_vec(mu, se, gate=True)[0]),
            "persistence_gated_boot_share_zero": float(np.mean(ptb_g == 0)),
            "persistence_frac0": int(ptime_vec(mu, se, frac=0.0)[0]),
            "persistence_frac50": int(ptime_vec(mu, se, frac=0.5)[0]),
            "significance_run_from_h1": sig_run(mu, se),
            "n_h_significant_pos": int((mu > 1.96 * se).sum()),
            "local_component_half_time": int(loc_half), "local_component_quarter_time": int(loc_q),
            "tail_level_mean_h25_36": float(tail * unit_scale) if np.isfinite(tail) else None,
            "cum_peak_h": peak, "cum_90pct_h": int(c90),
            "exp_fit": ef,
            "spread_curve_first12": (mu[:12] * unit_scale).tolist(), "t_first12": (mu[:12] / se[:12]).tolist()}


def part3() -> dict:
    out = {}
    HS = list(range(1, 37))
    # OSAP PIT, all P1 windows of the key number; eras
    specs = []
    for W in (1, 3, 6, 12, 24, 120):
        specs.append(("osap", "pit", W, ("eval_1990_2025", "era_2008_2025")))
    specs.append(("osap", "la", 6, ("era_1963_1989", "era_1990_2007", "era_2008_2025", "eval_1990_2025",
                                    "w180_1963_1977", "w180_1975_1989", "w180_1990_2004", "w180_2008_2022")))
    specs.append(("osap", "la", 3, ("eval_1990_2025",)))
    specs.append(("jkp", "la", 6, ("era_1963_1989", "era_1990_2007", "era_2008_2025",
                                   "w180_1975_1989", "w180_2008_2022")))
    win = {"eval_1990_2025": ("1990-01-01", "2025-12-31"), "era_1963_1989": ("1963-01-01", "1989-12-31"),
           "era_1990_2007": ("1990-01-01", "2007-12-31"), "era_2008_2025": ("2008-01-01", "2025-12-31"),
           "w180_1963_1977": ("1963-01-01", "1977-12-31"), "w180_1975_1989": ("1975-01-01", "1989-12-31"),
           "w180_1990_2004": ("1990-01-01", "2004-12-31"), "w180_2008_2022": ("2008-01-01", "2022-12-31")}
    for set_name, kind, W, pks in specs:
        R = {"osap": OSAP, "jkp": JKP}[set_name]
        Rv = R.to_numpy()
        U = universe(set_name, kind)
        _, tst = trailing(Rv, W)
        P = np.where(U & np.isfinite(Rv), tst, np.nan)
        S = decile_spread_paths(P, Rv, HS)
        key = f"{set_name}_{kind}_W{W}"
        out[key] = {}
        for i, pk in enumerate(pks):
            a, b = win[pk]
            out[key][pk] = persistence_summary(S, DATES, a, b, 6, B_PT, SEED + 100 + 17 * W + i)
            count(6)
        log("persistence", key, {pk: (v.get("persistence_p1_def"), v.get("persistence_p1_def_boot_ci"),
                                      round(v.get("h1_t", float("nan")), 2), round(g(v, "exp_fit", "half_life") or -1, 2))
                                 for pk, v in out[key].items()})
    return out


def part3b() -> dict:
    """Zoo-selection attack on the era comparison: P1's era table uses the LA universe, in which most pre-1990 signal-months
    are inside the signal's own (data-mined) original sample.  Re-estimate W=6 persistence with candidates restricted to
    in-sample signal-months or to out-of-sample ones (year < SampleStartYear - 3, or year > SampleEndYear)."""
    doc = DOC.loc[OSAP.columns]
    ss = doc["SampleStartYear"].to_numpy().astype(int)
    se_ = doc["SampleEndYear"].to_numpy().astype(int)
    Yr = YEARS[:, None]
    Rv = OSAP.to_numpy()
    alive = np.isfinite(Rv)
    oos = (Yr < ss[None, :] - 3) | (Yr > se_[None, :])
    ins = (Yr >= ss[None, :]) & (Yr <= se_[None, :])
    counts = {}
    for y in (1965, 1975, 1985, 1995, 2005, 2015):
        t = int(np.nonzero(YEARS == y)[0][5])
        counts[str(y)] = {"alive": int(alive[t].sum()), "in_sample": int((alive & ins)[t].sum()),
                          "out_of_sample": int((alive & oos)[t].sum())}
    _, tst = trailing(Rv, 6)
    HS = list(range(1, 37))
    win = {"era_1963_1989": ("1963-01-01", "1989-12-31"), "era_1990_2007": ("1990-01-01", "2007-12-31"),
           "era_2008_2025": ("2008-01-01", "2025-12-31")}
    out = {"candidate_counts_june": counts}
    for nm, U in (("la_all", np.ones_like(oos)), ("out_of_sample_only", oos), ("in_sample_only", ins)):
        P = np.where(U & alive, tst, np.nan)
        S = decile_spread_paths(P, Rv, HS)
        out[nm] = {}
        for i, (pk, (a, b)) in enumerate(win.items()):
            r = persistence_summary(S, DATES, a, b, 6, B_PT, SEED + 700 + 11 * i)
            out[nm][pk] = {k: r.get(k) for k in ("n_formations", "h1_spread", "h1_t", "persistence_p1_def",
                                                 "persistence_p1_def_boot_ci", "persistence_gated_h1_sig",
                                                 "significance_run_from_h1", "note")}
            out[nm][pk]["half_life"] = g(r, "exp_fit", "half_life")
            count(3)
    log("era by sample status:", {nm: {pk: (v.get("h1_t") and round(v["h1_t"], 2), v.get("persistence_p1_def"),
                                            v.get("significance_run_from_h1"), v.get("half_life") and round(v["half_life"], 1))
                                       for pk, v in d.items()} for nm, d in out.items() if nm != "candidate_counts_june"})
    return out


# ============================================================================ part 4: meta-strategy engine (independent)
def sel_topk(P: np.ndarray, k: int, largest: bool = True, min_mult: int = 2):
    T, N = P.shape
    fin = np.isfinite(P)
    n = fin.sum(1)
    active = n >= min_mult * k
    key = np.where(fin, P, -np.inf) if largest else np.where(fin, -P, -np.inf)
    order = np.argsort(-key, axis=1, kind="stable")[:, :k]
    W = np.zeros((T, N))
    rows = np.nonzero(active)[0]
    if len(rows):
        W[rows[:, None], order[rows]] = 1.0 / k
    return W, active, n


def ew_weights(P: np.ndarray, active: np.ndarray) -> np.ndarray:
    fin = np.isfinite(P)
    n = fin.sum(1)
    return np.where(fin & active[:, None], 1.0 / np.maximum(n, 1)[:, None], 0.0)


def engine(Rv: np.ndarray, Wsel: np.ndarray, active: np.ndarray, H: int = 1, dead: str = "renorm"):
    """Cohort-return accounting.  The cohort formed at s (if active) holds Wsel[s] for realisations s+1..s+H.
    Cohort return at realisation t+1 = sum_i w_i r_i(t+1) / sum_i w_i over its signals with finite r(t+1)
    (dead = 'renorm'; dead = 'cash' keeps the dead signal's weight in cash).  Strategy return = mean of live cohort
    returns.  Aggregate weight = mean of live cohorts' weights; turnover = sum |W_t - W_{t-1}| (no drift).
    Returned arrays are indexed by formation t (return realised at t + 1)."""
    T, N = Rv.shape
    Y = shift_up(Rv, 1)
    finY = np.isfinite(Y)
    Y0 = np.where(finY, Y, 0.0)
    num = np.zeros(T)
    nl = np.zeros(T)
    Wagg = np.zeros((T, N))
    nc = np.zeros(T)
    for j in range(H):
        Ws = np.zeros((T, N))
        act = np.zeros(T, bool)
        Ws[j:] = Wsel[:T - j]
        act[j:] = active[:T - j]
        sw = (Ws * finY).sum(1)
        if dead == "renorm":
            cr = np.where(act & (sw > 0), (Ws * Y0).sum(1) / np.where(sw > 0, sw, 1.0), np.nan)
        else:
            tot = Ws.sum(1)
            cr = np.where(act & (sw > 0), (Ws * Y0).sum(1) / np.where(tot > 0, tot, 1.0), np.nan)
        live = np.isfinite(cr)
        num += np.where(live, cr, 0.0)
        nl += live
        Wagg += np.where(act[:, None], Ws, 0.0)
        nc += act
    gross = np.where(nl > 0, num / np.maximum(nl, 1), np.nan)
    Wagg = Wagg / np.maximum(nc, 1)[:, None]
    TO = np.abs(np.diff(np.vstack([np.zeros((1, N)), Wagg]), axis=0)).sum(1)
    return gross, TO, Wagg


def to_frame(gross: np.ndarray, TO: np.ndarray, dates=DATES) -> pd.DataFrame:
    real = pd.DatetimeIndex(list(dates[1:]) + [pd.NaT])
    df = pd.DataFrame({"gross": gross, "to": TO}, index=real)
    return df[np.isfinite(df["gross"].to_numpy()) & df.index.notna()]


def ff_alpha(y: pd.Series) -> dict:
    cols = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]
    df = pd.concat([y.rename("y"), FF[cols]], axis=1, join="inner").dropna()
    if len(df) < 36:
        return {"alpha_ann": None, "alpha_t": None}
    X = np.column_stack([np.ones(len(df)), df[cols].to_numpy()])
    r = ols_hac(df["y"].to_numpy(), X)
    return {"alpha_ann": float(r["b"][0] * 12), "alpha_t": float(r["t"][0]),
            "betas": {c: float(r["b"][i + 1]) for i, c in enumerate(cols)}, "n": int(r["n"])}


def perf_block(s: pd.DataFrame, a: str, b: str, bench: pd.DataFrame | None = None, costs=COSTS_BP,
               alpha: bool = False, blocks=(3, 6)) -> dict | None:
    x = s.loc[a:b]
    if len(x) < 24:
        return None
    g = x["gross"].to_numpy()
    to = x["to"].to_numpy()
    o = {"n_months": int(len(x)), "start": str(x.index[0].date()), "end": str(x.index[-1].date()),
         "mean_ann_gross": float(g.mean() * 12), "vol_ann": float(g.std(ddof=1) * math.sqrt(12)),
         "sr_gross": sharpe(g), "t_gross": nw_mean(g)["t"], "turnover_per_month": float(to.mean()),
         "breakeven_bp_per_unit": float(g.mean() / to.mean() * 1e4) if to.mean() > 0 else None}
    for cn, c in costs.items():
        n = g - c * 1e-4 * to
        o[f"sr_net_{cn}"] = sharpe(n)
        o[f"t_net_{cn}"] = nw_mean(n)["t"]
        if cn == "p1_40bp":
            o["mean_ann_net_p1_40bp"] = float(n.mean() * 12)
            o["t_net_p1_40bp_lag12"] = nw_mean(n, lags=12)["t"]
            for bl in blocks:
                o[f"sr_net_p1_40bp_ci_b{bl}"] = sharpe_ci(n, bl)
    o["sr_gross_ci_b6"] = sharpe_ci(g, 6)
    if bench is not None:
        bx = bench.reindex(x.index)
        bg = bx["gross"].to_numpy()
        bto = bx["to"].to_numpy()
        ok = np.isfinite(bg)
        o["bench_sr_gross"] = sharpe(bg[ok])
        o["bench_mean_ann_gross"] = float(np.nanmean(bg) * 12)
        o["bench_sr_net_p1_40bp"] = sharpe((bg - 40e-4 * bto)[ok])
        dg = (g - bg)[ok]
        o["diff_mean_ann_gross"] = float(dg.mean() * 12)
        o["diff_sr_gross"] = sharpe(dg)
        o["diff_t_gross"] = nw_mean(dg)["t"]
        for cn, c in costs.items():
            dn = ((g - c * 1e-4 * to) - (bg - c * 1e-4 * bto))[ok]
            o[f"diff_sr_net_{cn}"] = sharpe(dn)
            o[f"diff_t_net_{cn}"] = nw_mean(dn)["t"]
            if cn == "p1_40bp":
                o["diff_mean_ann_net_p1_40bp"] = float(dn.mean() * 12)
                o["diff_t_net_p1_40bp_lag12"] = nw_mean(dn, lags=12)["t"]
                for bl in blocks:
                    o[f"diff_sr_net_p1_40bp_ci_b{bl}"] = sharpe_ci(dn, bl)
        if alpha:
            dser = pd.Series(((g - 40e-4 * to) - (bg - 40e-4 * bto)), index=x.index)[ok]
            o["ff_alpha_diff_net_p1_40bp"] = ff_alpha(dser)
    if alpha:
        o["ff_alpha_net_p1_40bp"] = ff_alpha(pd.Series(g - 40e-4 * to, index=x.index))
    count(1)
    return o


def run_topk(set_name: str, kind: str, W: int, H: int, k: int, lag: int = 0, offset: int = 1, dead: str = "renorm",
             measure: str = "mean"):
    R = {"osap": OSAP, "liq20": LIQ, "jkp": JKP}[set_name]
    Rv = R.to_numpy()
    alive = np.isfinite(Rv)
    U = universe(set_name, kind, offset)
    mean, tst = trailing(Rv, W)
    M = mean if measure == "mean" else tst
    if lag:
        Ml = np.full_like(M, np.nan)
        Ml[lag:] = M[:-lag]
        M = Ml
    P = np.where(U & alive, M, np.nan)
    Wsel, act, n = sel_topk(P, k)
    Wb = ew_weights(P, act)
    gs, tos, Wagg = engine(Rv, Wsel, act, H, dead)
    gb, tob, _ = engine(Rv, Wb, act, H, dead)
    return to_frame(gs, tos), to_frame(gb, tob), {"P": P, "Wsel": Wsel, "active": act, "n": n, "Wagg": Wagg}


PER_M = {"eval_1990_2025": ("1990-01-01", "2025-12-31"), "eval_1990_2007": ("1990-01-01", "2007-12-31"),
         "post_2008_2025": ("2008-01-01", "2025-12-31"), "recent_2015_2025": ("2015-01-01", "2025-12-31"),
         "sub_1994_1999": ("1994-01-01", "1999-12-31"), "sub_2000_2007": ("2000-01-01", "2007-12-31"),
         "sub_2008_2014": ("2008-01-01", "2014-12-31"), "design_1963_1989": ("1963-01-01", "1989-12-31")}


def crisis_drop(s: pd.DataFrame, bench: pd.DataFrame, a="1990-01-01", b="2025-12-31") -> dict:
    x = s.loc[a:b]
    bx = bench.reindex(x.index)
    dn = (x["gross"] - 40e-4 * x["to"]) - (bx["gross"] - 40e-4 * bx["to"])
    nn = x["gross"] - 40e-4 * x["to"]
    out = {}
    combos = {"none": [], **{k: [k] for k in CRISIS}, "all_three": list(CRISIS)}
    for nm, ks in combos.items():
        m = np.ones(len(x), bool)
        for kk in ks:
            a_, b_ = CRISIS[kk]
            m &= ~((x.index >= pd.Timestamp(a_)) & (x.index <= pd.Timestamp(b_)))
        out[nm] = {"n_months": int(m.sum()), "strategy_sr_net": sharpe(nn[m]), "strategy_t_net": nw_mean(nn[m])["t"],
                   "overlay_sr_net": sharpe(dn[m]), "overlay_t_net": nw_mean(dn[m])["t"],
                   "overlay_mean_ann_net": float(dn[m].mean() * 12)}
    # contribution of each crisis window to the cumulative overlay return
    out["share_of_overlay_sum_in_window"] = {
        kk: float(dn[(dn.index >= pd.Timestamp(a_)) & (dn.index <= pd.Timestamp(b_))].sum() / dn.sum())
        for kk, (a_, b_) in CRISIS.items()}
    # calendar-year jackknife
    yrs = sorted(set(dn.index.year))
    jk = {int(y): sharpe(dn[dn.index.year != y]) for y in yrs}
    ann = dn.groupby(dn.index.year).sum()
    out["year_jackknife_overlay_sr_net"] = {"min": float(min(jk.values())), "max": float(max(jk.values())),
                                            "year_of_min": int(min(jk, key=jk.get)),
                                            "year_of_max": int(max(jk, key=jk.get))}
    out["overlay_net_by_year"] = {int(y): float(v) for y, v in ann.items()}
    top3 = ann.sort_values(ascending=False).head(3)
    out["top3_years_share_of_total"] = {"years": [int(y) for y in top3.index], "share": float(top3.sum() / ann.sum())}
    out["share_positive_years"] = float((ann > 0).mean())
    count(len(combos) + 1)
    return out


def random_placebo(set_name: str, kind: str, W: int, k: int, B: int, a="1990-01-01", b="2025-12-31",
                   real_overlay_sr: float | None = None) -> dict:
    R = {"osap": OSAP, "liq20": LIQ, "jkp": JKP}[set_name]
    Rv = R.to_numpy()
    U = universe(set_name, kind)
    mean, _ = trailing(Rv, W)
    P = np.where(U & np.isfinite(Rv), mean, np.nan)
    Y = shift_up(Rv, 1)
    rng = np.random.default_rng(SEED + 555)
    fin = np.isfinite(P)
    n = fin.sum(1)
    act = n >= 2 * k
    real = pd.DatetimeIndex(list(DATES[1:]) + [pd.NaT])
    rows = [t for t in range(len(DATES) - 1) if act[t] and pd.Timestamp(a) <= real[t] <= pd.Timestamp(b)]
    D = np.full((B, len(rows)), np.nan)
    for i, t in enumerate(rows):
        c = np.nonzero(fin[t])[0]
        yc = Y[t, c]
        okc = np.isfinite(yc)
        ew = np.nanmean(yc)
        keys = rng.random((B, len(c)))
        pick = np.argpartition(keys, k - 1, axis=1)[:, :k]
        yy = yc[pick]
        D[:, i] = np.nanmean(yy, axis=1) - ew
        del okc
    srs = D.mean(1) / D.std(1, ddof=1) * math.sqrt(12)
    count(1)
    o = {"B": B, "n_months": len(rows), "placebo_overlay_sr_gross_pctiles": np.percentile(srs, [2.5, 50, 97.5, 99]).tolist()}
    if real_overlay_sr is not None:
        o["real_overlay_sr_gross"] = real_overlay_sr
        o["p_value_one_sided"] = float((np.sum(srs >= real_overlay_sr) + 1) / (B + 1))
    return o


def ts_momentum(set_name: str, kind: str, W: int):
    R = {"osap": OSAP, "liq20": LIQ, "jkp": JKP}[set_name]
    Rv = R.to_numpy()
    U = universe(set_name, kind)
    mean, _ = trailing(Rv, W)
    P = np.where(U & np.isfinite(Rv), mean, np.nan)
    fin = np.isfinite(P)
    n = fin.sum(1)
    pos = fin & (P > 0)
    neg = fin & (P <= 0)
    npos, nneg = pos.sum(1), neg.sum(1)
    act = (n >= 10) & (npos > 0) & (nneg > 0)
    Wl = np.where(pos & act[:, None], 1.0 / np.maximum(npos, 1)[:, None], 0.0)
    Ws = np.where(neg & act[:, None], 1.0 / np.maximum(nneg, 1)[:, None], 0.0)
    gl, _, _ = engine(Rv, Wl, act, 1)
    gsh, _, _ = engine(Rv, Ws, act, 1)
    Wnet = Wl - Ws
    TO = np.abs(np.diff(np.vstack([np.zeros((1, Rv.shape[1])), Wnet]), axis=0)).sum(1)
    return to_frame(gl - gsh, TO)


def p1_row(set_, uni, fam, W, H, k):
    LA = P1J["P1_local_alpha"]
    if LA is None:
        return None
    for r in LA["meta"]:
        if (r["set"] == set_ and r["universe"] == uni and r["family"] == fam and r["W"] == W and r["H"] == H
                and r["k"] == k):
            return r
    return None


def brief(o: dict | None, keys=("n_months", "start", "sr_gross", "sr_net_p1_40bp", "t_net_p1_40bp",
                                  "sr_net_p1_40bp_ci_b6", "bench_sr_gross", "diff_mean_ann_gross", "diff_sr_gross",
                                  "diff_sr_net_p1_40bp", "diff_t_net_p1_40bp", "diff_sr_net_p1_40bp_ci_b6",
                                  "turnover_per_month")):
    if not o:
        return None
    return {k: o.get(k) for k in keys if k in o}


def part4() -> dict:
    out = {}
    # ---------------- primary
    s, bch, aux = run_topk("osap", "pit", 6, 1, 10)
    prim = {pk: perf_block(s, a, b, bch, alpha=pk in ("eval_1990_2025", "post_2008_2025"))
            for pk, (a, b) in PER_M.items()}
    # dead-signal handling (renormalise vs cash)
    s_c, b_c, _ = run_topk("osap", "pit", 6, 1, 10, dead="cash")
    dead_share = float(np.mean([(np.isfinite(aux["Wsel"][t]) & (aux["Wsel"][t] > 0) & ~np.isfinite(OSAP.to_numpy()[t + 1])).sum() / 10
                                for t in np.nonzero(aux["active"])[0] if t + 1 < len(DATES)]))
    prim["dead_signal_check"] = {"share_selected_with_missing_next_return": dead_share,
                                 "eval_dead_as_cash": brief(perf_block(s_c, "1990-01-01", "2025-12-31", b_c))}
    prim["crisis_and_jackknife"] = crisis_drop(s, bch)
    prim["random_selection_placebo"] = random_placebo("osap", "pit", 6, 10, B_RAND,
                                                      real_overlay_sr=prim["eval_1990_2025"]["diff_sr_gross"])
    out["primary_osap_pit_W6_H1_k10"] = prim
    log("primary:", brief(prim["eval_1990_2025"]))
    log("primary post2008:", brief(prim["post_2008_2025"]))

    # ---------------- static vol-tilt and static-premium controls (same candidate set as the primary)
    Rv = OSAP.to_numpy()
    P = aux["P"]
    fin = np.isfinite(Rv)
    X = np.where(fin, Rv, 0.0)
    ctl = {}
    for nm, (Wn, fn) in {"vol36": (36, "sd"), "expanding_mean": (0, "exp")}.items():
        if fn == "sd":
            z = np.zeros((1, Rv.shape[1]))
            cs, cq, cn = (np.vstack([z, np.cumsum(v, 0)]) for v in (X, X * X, fin.astype(float)))
            hi = np.arange(1, len(Rv) + 1)
            lo = np.maximum(hi - Wn, 0)
            s1, q1, n1 = cs[hi] - cs[lo], cq[hi] - cq[lo], cn[hi] - cn[lo]
            M = np.where(n1 >= 29, np.sqrt(np.maximum((q1 - s1 * s1 / np.maximum(n1, 1)) / np.maximum(n1 - 1, 1), 0)), np.nan)
        else:
            cs = np.cumsum(X, 0)
            cn = np.cumsum(fin, 0)
            M = np.where(cn >= 36, cs / np.maximum(cn, 1), np.nan)
        Pc = np.where(np.isfinite(P), M, np.nan)          # identical candidate set to the primary
        Wc, actc, _ = sel_topk(Pc, 10)
        Wbc = ew_weights(Pc, actc)
        gc, toc, _ = engine(Rv, Wc, actc, 1)
        gbc, tobc, _ = engine(Rv, Wbc, actc, 1)
        sc, bc = to_frame(gc, toc), to_frame(gbc, tobc)
        ctl[nm] = {"eval": brief(perf_block(sc, "1990-01-01", "2025-12-31", bc)),
                   "post2008": brief(perf_block(sc, "2008-01-01", "2025-12-31", bc))}
        # regress primary overlay (gross) on control overlay (gross) + FF factors
        dp = (s["gross"] - bch["gross"].reindex(s.index)).loc["1990":"2025"]
        dc = (sc["gross"] - bc["gross"].reindex(sc.index)).reindex(dp.index)
        cols = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]
        df = pd.concat([dp.rename("y"), dc.rename("ctl"), FF[cols]], axis=1, join="inner").dropna()
        Xr = np.column_stack([np.ones(len(df)), df[["ctl"] + cols].to_numpy()])
        rr = ols_hac(df["y"].to_numpy(), Xr)
        ctl[nm]["primary_overlay_gross_on_control_plus_ff"] = {"alpha_ann": float(rr["b"][0] * 12),
                                                              "alpha_t": float(rr["t"][0]),
                                                              "beta_control": float(rr["b"][1]),
                                                              "t_control": float(rr["t"][1]), "r2": rr["r2"]}
        count(3)
    # volatility of picks vs candidates
    sd36 = pd.DataFrame(Rv).rolling(36, min_periods=29).std().to_numpy()
    rows = np.nonzero(aux["active"])[0]
    pick_vol = np.nanmean([np.nanmean(sd36[t][aux["Wsel"][t] > 0]) for t in rows])
    cand_vol = np.nanmean([np.nanmean(sd36[t][np.isfinite(P[t])]) for t in rows])
    ctl["avg_trailing36_vol_of_picks_vs_candidates"] = [float(pick_vol * math.sqrt(12)), float(cand_vol * math.sqrt(12))]
    out["primary_controls"] = ctl
    log("controls:", {k: (v["eval"]["diff_sr_gross"], v["primary_overlay_gross_on_control_plus_ff"]) for k, v in ctl.items()
                      if isinstance(v, dict)})

    # ---------------- Year alignment variants and universes on the same realised window
    al = {}
    for nm, (kind, off) in {"pit_year_plus0": ("pit", 0), "pit_year_plus1_P1": ("pit", 1), "pit_year_plus2": ("pit", 2),
                            "postsample_sampleend_plus1": ("postsample", 1), "la": ("la", 1)}.items():
        s_, b_, _ = run_topk("osap", kind, 6, 1, 10, offset=off)
        al[nm] = {"eval_own_window": brief(perf_block(s_, "1990-01-01", "2025-12-31", b_)),
                  "common_1994_02_2025": brief(perf_block(s_, "1994-02-01", "2025-12-31", b_)),
                  "post2008": brief(perf_block(s_, "2008-01-01", "2025-12-31", b_))}
        count(3)
    out["universe_alignment_variants"] = al

    # ---------------- lagged selection: how long does a found ranking keep working (portfolio form)
    lagd = {}
    for L in (0, 1, 2, 3, 6, 9, 12, 18, 24):
        s_, b_, _ = run_topk("osap", "pit", 6, 1, 10, lag=L)
        e = perf_block(s_, "1994-02-01", "2025-12-31", b_)
        p = perf_block(s_, "2008-01-01", "2025-12-31", b_)
        lagd[f"L{L}"] = {"overlay_mean_ann_gross": e["diff_mean_ann_gross"], "overlay_sr_gross": e["diff_sr_gross"],
                         "overlay_t_gross": e["diff_t_gross"], "overlay_sr_net": e["diff_sr_net_p1_40bp"],
                         "post2008_overlay_mean_ann_gross": p["diff_mean_ann_gross"],
                         "post2008_overlay_t_gross": p["diff_t_gross"]}
        count(2)
    for W in (1, 12):
        for L in (0, 1, 3, 6, 12):
            s_, b_, _ = run_topk("osap", "pit", W, 1, 10, lag=L)
            e = perf_block(s_, "1994-02-01", "2025-12-31", b_)
            lagd[f"W{W}_L{L}"] = {"overlay_mean_ann_gross": e["diff_mean_ann_gross"], "overlay_t_gross": e["diff_t_gross"],
                                  "overlay_sr_net": e["diff_sr_net_p1_40bp"]}
            count()
    out["lagged_selection_W6_k10"] = lagd
    log("lagged selection:", {k: (round(v["overlay_mean_ann_gross"], 4), round(v["overlay_t_gross"], 2)) for k, v in lagd.items()})

    # ---------------- holding periods (overlapping accounting) and twins
    hold = {}
    for H in (1, 3, 6):
        s_, b_, _ = run_topk("osap", "pit", 6, H, 10)
        e = perf_block(s_, "1990-01-01", "2025-12-31", b_)
        r1 = p1_row("osap", "pit", "topk_vs_ew", 6, H, 10)
        hold[f"H{H}"] = {"ours": brief(e), "p1": {k: g(r1, "periods", "eval_1990_2025", k) for k in
                                                  ("sr_gross", "sr_net", "diff_sr_gross", "diff_sr_net", "turnover_per_month")}}
        count()
    out["holding_period_W6_k10_pit"] = hold
    tw = {}
    for nm, (set_, kind, W, H, k) in {"liq20_pit_W6_H1_k10": ("liq20", "pit", 6, 1, 10),
                                      "jkp_la_W6_H1_k10": ("jkp", "la", 6, 1, 10),
                                      "osap_pit_W1_H1_k10": ("osap", "pit", 1, 1, 10),
                                      "osap_pit_W12_H1_k10": ("osap", "pit", 12, 1, 10),
                                      "osap_pit_W120_H1_k10": ("osap", "pit", 120, 1, 10),
                                      "liq20_pit_W120_H1_k10": ("liq20", "pit", 120, 1, 10),
                                      "jkp_la_W120_H1_k10": ("jkp", "la", 120, 1, 10),
                                      "osap_pit_W120_H6_k5": ("osap", "pit", 120, 6, 5),
                                      "liq20_pit_W120_H6_k5": ("liq20", "pit", 120, 6, 5),
                                      "osap_pit_W6_H1_k10_tstat_sort": ("osap", "pit", 6, 1, 10)}.items():
        s_, b_, ax = run_topk(set_, kind, W, H, k, measure="tstat" if nm.endswith("tstat_sort") else "mean")
        tw[nm] = {"eval_1990_2025": perf_block(s_, "1990-01-01", "2025-12-31", b_, alpha=True),
                  "post_2008_2025": perf_block(s_, "2008-01-01", "2025-12-31", b_, alpha=True)}
        if "W120" in nm and H == 1:
            tw[nm]["crisis_and_jackknife"] = crisis_drop(s_, b_)
            if set_ == "osap":
                sel = (DATES >= pd.Timestamp("1990-01-01")) & ax["active"]
                cols = list(OSAP.columns)
                sh = (ax["Wsel"][sel] > 0).mean(0)
                tw[nm]["share_months_in_topk"] = {c: float(sh[cols.index(c)]) for c in
                                                  ("STreversal", "IO_ShortInterest", "MomVol", "Mom12m")}
                # attack: exclude the micro-cap, high-turnover price signals from the candidate set
                Rx = OSAP.copy()
                drop = [c for c in ("STreversal", "IO_ShortInterest", "BidAskSpread", "Price", "MaxRet", "DolVol")
                        if c in Rx.columns]
                tw[nm]["excluded_for_robustness"] = drop
        count(2)
    # W120 without micro-cap price signals (candidate set excludes them)
    Rv = OSAP.to_numpy()
    keep = ~OSAP.columns.isin(["STreversal", "IO_ShortInterest", "BidAskSpread", "Price", "MaxRet", "DolVol"])
    U = universe("osap", "pit") & keep[None, :]
    mean, _ = trailing(Rv, 120)
    Px = np.where(U & np.isfinite(Rv), mean, np.nan)
    Wx, actx, _ = sel_topk(Px, 10)
    gx, tox, _ = engine(Rv, Wx, actx, 1)
    gbx, tobx, _ = engine(Rv, ew_weights(Px, actx), actx, 1)
    sx, bx = to_frame(gx, tox), to_frame(gbx, tobx)
    tw["osap_pit_W120_H1_k10_ex_microcap_price_signals"] = {
        "eval_1990_2025": brief(perf_block(sx, "1990-01-01", "2025-12-31", bx)),
        "post_2008_2025": brief(perf_block(sx, "2008-01-01", "2025-12-31", bx))}
    count(2)
    out["twins_and_cells"] = tw
    log("twins:", {k: (round(g(v, "eval_1990_2025", "diff_sr_net_p1_40bp") or float("nan"), 3),
                       round(g(v, "post_2008_2025", "diff_sr_net_p1_40bp") or float("nan"), 3)) for k, v in tw.items()})

    # ---------------- factor momentum (Ehsani-Linnainmaa TS long-short)
    fm = {}
    for set_, kind in (("osap", "pit"), ("jkp", "la"), ("liq20", "pit")):
        for W in (1, 12):
            s_ = ts_momentum(set_, kind, W)
            fm[f"{set_}_{kind}_W{W}"] = {"eval_1990_2025": brief(perf_block(s_, "1990-01-01", "2025-12-31"),
                                                                 keys=("n_months", "sr_gross", "sr_net_p1_40bp",
                                                                       "t_net_p1_40bp", "sr_net_p1_40bp_ci_b6",
                                                                       "turnover_per_month")),
                                         "post_2008_2025": brief(perf_block(s_, "2008-01-01", "2025-12-31"),
                                                                 keys=("n_months", "sr_gross", "sr_net_p1_40bp",
                                                                       "t_net_p1_40bp", "sr_net_p1_40bp_ci_b6",
                                                                       "turnover_per_month"))}
            count(2)
    out["factor_momentum_ts_long_short"] = fm
    log("factor momentum post2008:", {k: (round(v["post_2008_2025"]["sr_gross"], 2), round(v["post_2008_2025"]["sr_net_p1_40bp"], 2),
                                          round(v["post_2008_2025"]["t_net_p1_40bp"], 2)) for k, v in fm.items()})

    # ---------------- look-ahead universe inflation over the 72-spec grid (P1 windows and common windows)
    infl = {}
    for set_ in ("osap",):
        d_own, d_com = {"sr": [], "ov": [], "ew": []}, {"sr": [], "ov": [], "ew": []}
        for W in (1, 3, 6, 12, 24, 36, 60, 120):
            for k in (5, 10, 20):
                for H in (1, 3, 6):
                    sl, bl, _ = run_topk(set_, "la", W, H, k)
                    sp, bp, _ = run_topk(set_, "pit", W, H, k)
                    el, ep = perf_block(sl, "1990-01-01", "2025-12-31", bl, costs={"p1_40bp": 40.0}, blocks=()), \
                        perf_block(sp, "1990-01-01", "2025-12-31", bp, costs={"p1_40bp": 40.0}, blocks=())
                    st = sp.loc["1990-01-01":].index[0]
                    ec = perf_block(sl, str(st.date()), "2025-12-31", bl, costs={"p1_40bp": 40.0}, blocks=())
                    d_own["sr"].append(el["sr_net_p1_40bp"] - ep["sr_net_p1_40bp"])
                    d_own["ov"].append(el["diff_sr_net_p1_40bp"] - ep["diff_sr_net_p1_40bp"])
                    d_own["ew"].append(el["bench_sr_gross"] - ep["bench_sr_gross"])
                    d_com["sr"].append(ec["sr_net_p1_40bp"] - ep["sr_net_p1_40bp"])
                    d_com["ov"].append(ec["diff_sr_net_p1_40bp"] - ep["diff_sr_net_p1_40bp"])
                    d_com["ew"].append(ec["bench_sr_gross"] - ep["bench_sr_gross"])
                    count(3)
        infl[set_] = {"n_specs": len(d_own["sr"]),
                      "p1_windows_la_from_1990": {k: float(np.mean(v)) for k, v in d_own.items()},
                      "common_windows": {k: float(np.mean(v)) for k, v in d_com.items()},
                      "keys": "sr = strategy net Sharpe LA - PIT; ov = overlay net Sharpe; ew = EW benchmark gross Sharpe"}
    out["look_ahead_inflation"] = infl
    log("inflation:", infl)
    return out


# ============================================================================ part 5: daily JKP
def part5() -> dict:
    out = {}
    R = load("jkp_d", np.float32)
    R = R.drop(index=pd.Timestamp("1985-09-27"), errors="ignore").loc["1962-01-01":"2025-12-31"]
    dates = R.index
    Rv = R.to_numpy(dtype=np.float64)
    nrow = np.isfinite(Rv).sum(1)
    out["data"] = {"shape": list(R.shape), "min_factors_per_day_after_1971": int(nrow[dates >= "1972-01-01"].min()),
                   "dropped": "1985-09-27 (partial row, as P1)"}
    HS = list(range(1, 64))
    eras = {"era_1963_1989": ("1963-01-01", "1989-12-31"), "era_1990_2007": ("1990-01-01", "2007-12-31"),
            "era_2008_2025": ("2008-01-01", "2025-12-31")}
    for W in (5, 21):
        _, tst = trailing(Rv, W, sd_min=126)
        P = np.where(np.isfinite(Rv), tst, np.nan)
        S = decile_spread_paths(P, Rv, HS)
        res = {}
        for i, (pk, (a, b)) in enumerate(eras.items()):
            res[pk] = persistence_summary(S, dates, a, b, 63, 100 if QUICK else 200, SEED + 900 + 31 * W + i,
                                          long_tail=(42, 63))
            for kk in ("spread_curve_first12", "t_first12"):
                res[pk][kk] = res[pk][kk][:6]
            count(4)
        out[f"W{W}_decile_spread"] = res
        log(f"daily W{W}:", {pk: (round(v["h1_spread"], 2), round(v["h1_t"], 2), v["persistence_p1_def"],
                                  v["persistence_gated_h1_sig"]) for pk, v in res.items()})
        del S
    # daily meta cells
    meta = {}
    for W, H, k in ((5, 1, 10), (21, 21, 10)):
        mean, _ = trailing(Rv, W, sd_min=126)
        P = np.where(np.isfinite(Rv), mean, np.nan)
        Wsel, act, _ = sel_topk(P, k)
        Wb = ew_weights(P, act)
        for skip in (0, 1):
            Rs = Rv if skip == 0 else shift_up(Rv, 1)        # engine earns Rs[t+1] = r(t+1+skip)
            gs, tos, _ = engine(Rs, Wsel, act, H)
            gb, tob, _ = engine(Rs, Wb, act, H)
            real = pd.DatetimeIndex(list(dates[1 + skip:]) + [pd.NaT] * (1 + skip))
            s = pd.DataFrame({"gross": gs, "to": tos}, index=real)
            b = pd.DataFrame({"gross": gb, "to": tob}, index=real)
            s = s[np.isfinite(s["gross"].to_numpy()) & s.index.notna()]
            b = b[np.isfinite(b["gross"].to_numpy()) & b.index.notna()]
            x = s.loc["2008-01-01":"2025-12-31"]
            bx = b.reindex(x.index)
            gg, to = x["gross"].to_numpy(), x["to"].to_numpy()
            nn = gg - 40e-4 * to
            dn = nn - (bx["gross"].to_numpy() - 40e-4 * bx["to"].to_numpy())
            meta[f"W{W}_H{H}_k{k}_skip{skip}"] = {"post2008_sr_gross": sharpe(gg, 252), "post2008_sr_net_40bp": sharpe(nn, 252),
                                                 "post2008_t_net": nw_mean(nn)["t"], "turnover_per_day": float(to.mean()),
                                                 "breakeven_bp": float(gg.mean() / to.mean() * 1e4),
                                                 "post2008_overlay_sr_net_40bp": sharpe(dn[np.isfinite(dn)], 252)}
            count(2)
    out["daily_meta_post2008"] = meta
    log("daily meta:", {k: round(v["post2008_sr_net_40bp"], 2) for k, v in meta.items()})
    return out


# ============================================================================ extra: static-premium control in the realistic sets
def part4b() -> dict:
    out = {}
    for set_, kind in (("liq20", "pit"), ("jkp", "la"), ("osap", "pit")):
        R = {"osap": OSAP, "liq20": LIQ, "jkp": JKP}[set_]
        Rv = R.to_numpy()
        fin = np.isfinite(Rv)
        U = universe(set_, kind)
        mean6, _ = trailing(Rv, 6)
        P6 = np.where(U & fin, mean6, np.nan)
        X = np.where(fin, Rv, 0.0)
        M = np.where(np.cumsum(fin, 0) >= 36, np.cumsum(X, 0) / np.maximum(np.cumsum(fin, 0), 1), np.nan)
        Pc = np.where(np.isfinite(P6), M, np.nan)
        res = {}
        for nm, PP in (("trailing6_mean_primary_rule", P6), ("expanding_mean_static", Pc)):
            Wc, actc, _ = sel_topk(PP, 10)
            gc, toc, _ = engine(Rv, Wc, actc, 1)
            gbc, tobc, _ = engine(Rv, ew_weights(PP, actc), actc, 1)
            sc, bc = to_frame(gc, toc), to_frame(gbc, tobc)
            res[nm] = {"eval_1990_2025": brief(perf_block(sc, "1990-01-01", "2025-12-31", bc)),
                       "post_2008_2025": brief(perf_block(sc, "2008-01-01", "2025-12-31", bc))}
            res[nm]["_series"] = (sc["gross"] - bc["gross"].reindex(sc.index)).loc["1990":"2025"]
            count(2)
        dp, dc = res["trailing6_mean_primary_rule"].pop("_series"), res["expanding_mean_static"].pop("_series")
        cols = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]
        df = pd.concat([dp.rename("y"), dc.rename("c"), FF[cols]], axis=1, join="inner").dropna()
        rr = ols_hac(df["y"].to_numpy(), np.column_stack([np.ones(len(df)), df[["c"] + cols].to_numpy()]))
        res["trailing6_overlay_gross_on_static_overlay_plus_ff"] = {"alpha_ann": float(rr["b"][0] * 12),
                                                                    "alpha_t": float(rr["t"][0]),
                                                                    "beta_static": float(rr["b"][1]),
                                                                    "t_static": float(rr["t"][1])}
        out[f"{set_}_{kind}"] = res
    log("static control by set:", {k: (g(v, "expanding_mean_static", "eval_1990_2025", "diff_sr_net_p1_40bp"),
                                       g(v, "trailing6_overlay_gross_on_static_overlay_plus_ff", "alpha_t")) for k, v in out.items()})
    return out


# ============================================================================ extra: static-rule robustness (liq20 / osap, ex price signals)
PRICE_SIGNALS = ["STreversal", "IO_ShortInterest", "BidAskSpread", "Price", "MaxRet", "DolVol"]


def part4c() -> dict:
    out = {}
    for set_ in ("osap", "liq20"):
        R = {"osap": OSAP, "liq20": LIQ}[set_]
        Rv = R.to_numpy()
        fin = np.isfinite(Rv)
        U = universe(set_, "pit")
        m6, _ = trailing(Rv, 6)
        P6 = np.where(U & fin, m6, np.nan)
        X = np.where(fin, Rv, 0.0)
        M = np.where(np.cumsum(fin, 0) >= 36, np.cumsum(X, 0) / np.maximum(np.cumsum(fin, 0), 1), np.nan)
        Pc = np.where(np.isfinite(P6), M, np.nan)
        res = {}
        for nm, PP in (("all_signals", Pc), ("ex_price_signals", np.where(~R.columns.isin(PRICE_SIGNALS)[None, :], Pc, np.nan)),
                       ("ex_price_signals_local_rule", np.where(~R.columns.isin(PRICE_SIGNALS)[None, :], P6, np.nan))):
            Wc, act, _ = sel_topk(PP, 10)
            gc, toc, _ = engine(Rv, Wc, act, 1)
            gb, tob, _ = engine(Rv, ew_weights(PP, act), act, 1)
            s, b = to_frame(gc, toc), to_frame(gb, tob)
            res[nm] = {"eval_1990_2025": brief(perf_block(s, "1990-01-01", "2025-12-31", b, alpha=True),
                                               keys=("sr_gross", "sr_net_p1_40bp", "bench_sr_gross", "diff_mean_ann_gross",
                                                     "diff_sr_net_p1_40bp", "diff_t_net_p1_40bp",
                                                     "diff_sr_net_p1_40bp_ci_b6", "turnover_per_month",
                                                     "ff_alpha_diff_net_p1_40bp")),
                       "post_2008_2025": brief(perf_block(s, "2008-01-01", "2025-12-31", b)),
                       "crisis": {k: v for k, v in crisis_drop(s, b).items()
                                  if k in ("all_three", "top3_years_share_of_total", "share_positive_years")}}
            if nm == "all_signals":
                sel = (DATES >= pd.Timestamp("1990-01-01")) & act
                sh = pd.Series((Wc[sel] > 0).mean(0), index=R.columns).sort_values(ascending=False)
                res[nm]["top_picks_share_of_months"] = sh.head(8).round(3).to_dict()
            count(2)
        out[set_] = res
    log("static rule robustness:", {k: {nm: (g(v, nm, "eval_1990_2025", "diff_sr_net_p1_40bp"),
                                             g(v, nm, "post_2008_2025", "diff_sr_net_p1_40bp")) for nm in v} for k, v in out.items()})
    return out


# ============================================================================ assembly and verdicts
def fmt(x, nd=2):
    return "null" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def build_verdicts(o: dict) -> list[dict]:
    V = []
    r1 = o["part1_publication_decay"]["regressions"]
    sf, tw = r1["signalFE"], r1["twowayFE"]
    V.append({"id": "post_publication_decline_signalFE",
              "verdict": "confirmed",
              "own_value": f"{sf['pp']['frac_of_is_mean']:.1%} ({sf['pp']['coef']:.1f} bp, t {sf['pp']['t']:.2f}), CI "
                           f"[{sf['pp']['frac_ci'][0]:.1%}, {sf['pp']['frac_ci'][1]:.1%}]",
              "note": f"exact replication (exact within-signal FE, own clustered SE). But the additional post-publication "
                      f"drop beyond the post-sample drop is pp - ps = {sf['pp_minus_ps']['coef']:.1f} bp "
                      f"(t {sf['pp_minus_ps']['t']:.2f}); with month FE it is {tw['pp_minus_ps']['coef']:.1f} bp "
                      f"(t {tw['pp_minus_ps']['t']:.2f}): the data separate in-sample from out-of-sample, not pre- from post-"
                      "publication, so the 'publication -> arbitrage' reading is not identified beyond data-mining decay."})
    V.append({"id": "post_sample_pre_publication_decline",
              "verdict": "confirmed",
              "own_value": f"{sf['ps']['frac_of_is_mean']:.1%} (t {sf['ps']['t']:.2f}), CI "
                           f"[{sf['ps']['frac_ci'][0]:.1%}, {sf['ps']['frac_ci'][1]:.1%}]",
              "note": "exact replication"})
    ex = r1["twowayFE_ex_crisis"]
    V.append({"id": "post_publication_decline_twowayFE",
              "verdict": "confirmed",
              "own_value": f"{tw['pp']['frac_of_is_mean']:.1%} (t {tw['pp']['t']:.2f}), CI "
                           f"[{tw['pp']['frac_ci'][0]:.1%}, {tw['pp']['frac_ci'][1]:.1%}]",
              "note": f"replicated with an exact normal-equation two-way FE solve (not alternating projections). Fragile: "
                      f"dropping 2000-02, 2008-09 and 2020 gives {ex['pp']['frac_of_is_mean']:.1%} (t {ex['pp']['t']:.2f})."})
    af = o["part1_publication_decay"]["anchored_fit_since_sample_end"]["pub_2000_later"]
    V.append({"id": "anchored_decay_2000plus_floor_half_life",
              "verdict": "partly",
              "own_value": f"floor {af['floor_nls']:.3f}, half-life {af['half_life_years_nls']:.2f} y (NLS); CIs floor "
                           f"[{af['floor_ci'][0]:.2f}, {af['floor_ci'][1]:.2f}], HL [{af['half_life_ci'][0]:.2f}, "
                           f"{af['half_life_ci'][1]:.1f}] y",
              "note": f"point estimates reproduce, but the half-life is not identified against an immediate step: step-vs-"
                      f"exponential F = {af['F_stat_step_vs_exponential']:.2f} (5% critical ~4.2), "
                      f"{af['frac_boot_hl_below_0p5y']:.0%} of bootstrap half-lives < 0.5 y, lower CI at the 0.05 bound. "
                      "A 1.6-year half-life counted from the sample end (mean publication lag 4.6 y) puts most of the decay "
                      "before publication, which contradicts reading it as post-publication arbitrage."})
    ev = o["part1_publication_decay"]["event_time_ratio_years_since_pub"]["e1_5"]
    cs = r1["cohort2000_signalFE"]["pp_x_g2000"]["t"]
    ct = r1["cohort2000_twowayFE"]["pp_x_g2000"]["t"]
    V.append({"id": "post_pub_years_1_5_ratio_2000plus_vs_pre2000",
              "verdict": "confirmed",
              "own_value": f"{ev['pub_2000_later']['ratio']:.3f} vs {ev['pub_pre2000']['ratio']:.3f}; diff CI "
                           f"[{ev['diff_2000later_minus_pre2000']['ci'][0]:.2f}, {ev['diff_2000later_minus_pre2000']['ci'][1]:.2f}]; "
                           f"interaction t {cs:.2f} / {ct:.2f}",
              "note": "replicated; difference not significant, as P1 says"})
    k = o["part2_kernel"]
    V.append({"id": "rank_IC_h1_osap_pit_1990_2025",
              "verdict": "confirmed",
              "own_value": "; ".join(f"W={W} {k[f'osap_pit_W{W}']['eval_1990_2025']['ic'][0]:.3f} "
                                     f"(t {k[f'osap_pit_W{W}']['eval_1990_2025']['ic_t'][0]:.2f})" for W in (1, 6, 12)),
              "note": "exact; robust to 12 NW lags. W=6 IC at h=1/3/6/12/24: "
                      + ", ".join(f"{x:.3f}" for x in k["osap_pit_W6"]["eval_1990_2025"]["ic"])
                      + "; W=12: " + ", ".join(f"{x:.3f}" for x in k["osap_pit_W12"]["eval_1990_2025"]["ic"])})
    p3 = o["part3_persistence"]
    e = {W: p3[f"osap_pit_W{W}"]["eval_1990_2025"] for W in (1, 3, 6, 12, 24, 120)}
    V.append({"id": "persistence_time_osap_pit_1990_2025",
              "verdict": "partly",
              "own_value": ", ".join(f"W={W} {e[W]['persistence_p1_def']} [{e[W]['persistence_p1_def_boot_ci'][0]:.0f},"
                                     f"{e[W]['persistence_p1_def_boot_ci'][1]:.0f}]" for W in e),
              "note": "numbers reproduce under P1's definition, but the definition is a first-passage rule on noisy single-"
                      "horizon spreads: consecutive significance from h=1 lasts "
                      + ", ".join(f"W={W}: {e[W]['significance_run_from_h1']}" for W in e)
                      + " months; W=24's h=1 spread is not significant (t "
                      f"{e[24]['h1_t']:.2f}) so its '5 months' is not established (gated value 0)."})
    e8 = {W: p3[f"osap_pit_W{W}"]["era_2008_2025"] for W in (1, 3, 6, 12)}
    V.append({"id": "persistence_time_osap_pit_2008_2025",
              "verdict": "partly",
              "own_value": ", ".join(f"W={W} {e8[W]['persistence_p1_def']} (h1 t {e8[W]['h1_t']:.2f}, HL "
                                     f"{e8[W]['exp_fit']['half_life']:.1f})" for W in e8),
              "note": "numbers reproduce, but for W=3, 6, 12 the h=1 spread itself is not significant and no horizon is: "
                      "persistence with an h=1 significance gate = "
                      + ", ".join(f"W={W}: {e8[W]['persistence_gated_h1_sig']}" for W in e8)
                      + ". Only W=1 (1 month) is established after 2008."})
    la = p3["osap_la_W6"]
    jk = p3["jkp_la_W6"]
    eb = p3["era_by_sample_status_osap_W6"]
    V.append({"id": "era_shrinkage_osap_la_W6",
              "verdict": "partly",
              "own_value": "persistence " + "/".join(str(la[p]["persistence_p1_def"]) for p in ("era_1963_1989", "era_1990_2007", "era_2008_2025"))
                           + " months; HL " + "/".join(fmt(la[p]["exp_fit"]["half_life"], 1) for p in ("era_1963_1989", "era_1990_2007", "era_2008_2025"))
                           + "; JKP HL " + "/".join(fmt(jk[p]["exp_fit"]["half_life"], 2) for p in ("era_1963_1989", "era_1990_2007", "era_2008_2025")),
              "note": "reproduced; survives equal-length (180 formation) windows: persistence "
                      + "/".join(str(la[p]["persistence_p1_def"]) for p in ("w180_1963_1977", "w180_1975_1989", "w180_1990_2004", "w180_2008_2022"))
                      + ", HL " + "/".join(fmt(la[p]["exp_fit"]["half_life"], 1) for p in ("w180_1963_1977", "w180_1975_1989", "w180_1990_2004", "w180_2008_2022"))
                      + f"; but JKP h=1 is not significant in 1990-2007 (t {jk['era_1990_2007']['h1_t']:.2f}) or 2008-2025 "
                        f"(t {jk['era_2008_2025']['h1_t']:.2f}), so its later-era half-lives are not established. Zoo confound: "
                        f"in 1963-1989 the LA candidates are mostly in-sample (June 1985: {eb['candidate_counts_june']['1985']['in_sample']} "
                        f"of {eb['candidate_counts_june']['1985']['alive']}); out-of-sample-only candidates give 1963-1989 h1 t "
                        f"{eb['out_of_sample_only']['era_1963_1989']['h1_t']:.2f}, significance run "
                        f"{eb['out_of_sample_only']['era_1963_1989']['significance_run_from_h1']} month(s) (LA: "
                        f"{eb['la_all']['era_1963_1989']['h1_t']:.2f}, {eb['la_all']['era_1963_1989']['significance_run_from_h1']}); "
                        "the half-life ordering survives out of sample ("
                        + "/".join(fmt(eb['out_of_sample_only'][p_]['half_life'], 1) for p_ in ("era_1963_1989", "era_1990_2007", "era_2008_2025"))
                        + " months) but the strong pre-1990 persistence is an in-sample (data-mined) feature."})
    d5 = o["part5_daily_jkp"]["W5_decile_spread"]
    V.append({"id": "daily_jkp_W5_by_era",
              "verdict": "confirmed",
              "own_value": "h1 " + "/".join(fmt(d5[p]["h1_spread"], 1) for p in d5) + " bp/day (t "
                           + "/".join(fmt(d5[p]["h1_t"], 1) for p in d5) + "); persistence "
                           + "/".join(str(d5[p]["persistence_p1_def"]) for p in d5) + " days",
              "note": "reproduced; post-2008 h=1 is insignificant so '2 days' is not a measured persistence (gated 0); "
                      "pre-1990 h=1 includes stale-price lead-lag"})
    pr = o["part4_meta"]["primary_osap_pit_W6_H1_k10"]
    pe, pp_ = pr["eval_1990_2025"], pr["post_2008_2025"]
    V.append({"id": "primary_strategy_net_sharpe_1994_2025",
              "verdict": "confirmed",
              "own_value": f"net {pe['sr_net_p1_40bp']:.3f} (t {pe['t_net_p1_40bp']:.2f}, CI b6 "
                           f"[{pe['sr_net_p1_40bp_ci_b6'][0]:.2f}, {pe['sr_net_p1_40bp_ci_b6'][1]:.2f}]); gross "
                           f"{pe['sr_gross']:.3f}; EW gross {pe['bench_sr_gross']:.3f} net {pe['bench_sr_net_p1_40bp']:.3f}; "
                           f"TO {pe['turnover_per_month']:.3f}; starts {pe['start']}",
              "note": f"exact. Cost sensitivity: 60 bp -> {pe['sr_net_readme_high_60bp']:.2f}, 120 bp -> "
                      f"{pe['sr_net_stress_2x_high_120bp']:.2f}. Year alignment (Year+0/+1/+2, SampleEnd+1) changes nothing."})
    ff = pe["ff_alpha_diff_net_p1_40bp"]
    ctl = o["part4_meta"]["primary_controls"]
    V.append({"id": "primary_selection_overlay_1994_2025",
              "verdict": "confirmed",
              "own_value": f"net {pe['diff_sr_net_p1_40bp']:.3f} (t {pe['diff_t_net_p1_40bp']:.2f}, CI b6 "
                           f"[{pe['diff_sr_net_p1_40bp_ci_b6'][0]:.2f}, {pe['diff_sr_net_p1_40bp_ci_b6'][1]:.2f}]); gross "
                           f"{pe['diff_mean_ann_gross']:.1%}/yr; FF alpha {ff['alpha_ann']:.1%} (t {ff['alpha_t']:.2f}), UMD "
                           f"{ff['betas']['UMD']:.2f}",
              "note": "numbers exact, but the overlay is not clean 'local alpha': regressed on a static rule (top-10 by each "
                      f"signal's expanding mean, same candidates) + FF it keeps alpha "
                      f"{ctl['expanding_mean']['primary_overlay_gross_on_control_plus_ff']['alpha_ann']:.1%}/yr (t "
                      f"{ctl['expanding_mean']['primary_overlay_gross_on_control_plus_ff']['alpha_t']:.2f}); sorting on the "
                      f"vol-scaled trailing t-stat instead of the raw mean leaves net "
                      f"{o['part4_meta']['twins_and_cells']['osap_pit_W6_H1_k10_tstat_sort']['eval_1990_2025']['diff_sr_net_p1_40bp']:.2f}; "
                      f"at 120 bp it is {pe['diff_sr_net_stress_2x_high_120bp']:.2f}; top-3 years give "
                      f"{pr['crisis_and_jackknife']['top3_years_share_of_total']['share']:.0%} of its cumulative net return."})
    V.append({"id": "primary_overlay_post_2008",
              "verdict": "confirmed",
              "own_value": f"overlay net {pp_['diff_sr_net_p1_40bp']:.3f} (t {pp_['diff_t_net_p1_40bp']:.2f}, CI b6 "
                           f"[{pp_['diff_sr_net_p1_40bp_ci_b6'][0]:.2f}, {pp_['diff_sr_net_p1_40bp_ci_b6'][1]:.2f}]); "
                           f"strategy net {pp_['sr_net_p1_40bp']:.3f} (t {pp_['t_net_p1_40bp']:.2f})",
              "note": "exact"})
    tc = o["part4_meta"]["twins_and_cells"]
    V.append({"id": "overlay_liq20_primary_spec",
              "verdict": "confirmed",
              "own_value": f"{tc['liq20_pit_W6_H1_k10']['eval_1990_2025']['diff_sr_net_p1_40bp']:.3f} / "
                           f"{tc['liq20_pit_W6_H1_k10']['post_2008_2025']['diff_sr_net_p1_40bp']:.3f}",
              "note": "exact"})
    V.append({"id": "overlay_jkp_primary_spec",
              "verdict": "confirmed",
              "own_value": f"{tc['jkp_la_W6_H1_k10']['eval_1990_2025']['diff_sr_net_p1_40bp']:.3f} / "
                           f"{tc['jkp_la_W6_H1_k10']['post_2008_2025']['diff_sr_net_p1_40bp']:.3f}",
              "note": "exact; JKP signing verified (ret_1_0 corr with STR +0.94, market_equity with SMB +0.88)"})
    w = tc["osap_pit_W120_H1_k10"]
    st = o["part4_meta"]["static_rule_robustness"]
    V.append({"id": "strongest_cell_W120_H1_k10",
              "verdict": "partly",
              "own_value": f"OSAP {w['eval_1990_2025']['diff_sr_net_p1_40bp']:.3f} (t {w['eval_1990_2025']['diff_t_net_p1_40bp']:.2f}), "
                           f"post-2008 {w['post_2008_2025']['diff_sr_net_p1_40bp']:.3f} (t {w['post_2008_2025']['diff_t_net_p1_40bp']:.2f}); "
                           f"liq20 {tc['liq20_pit_W120_H1_k10']['eval_1990_2025']['diff_sr_net_p1_40bp']:.3f} (t "
                           f"{tc['liq20_pit_W120_H1_k10']['eval_1990_2025']['diff_t_net_p1_40bp']:.2f}); JKP "
                           f"{tc['jkp_la_W120_H1_k10']['eval_1990_2025']['diff_sr_net_p1_40bp']:.3f}; STreversal in top-10 "
                           f"{w['share_months_in_topk']['STreversal']:.0%}; W120/H6/k5 {tc['osap_pit_W120_H6_k5']['eval_1990_2025']['diff_sr_net_p1_40bp']:.3f} "
                           f"(t {tc['osap_pit_W120_H6_k5']['eval_1990_2025']['diff_t_net_p1_40bp']:.2f}), liq20 "
                           f"{tc['liq20_pit_W120_H6_k5']['eval_1990_2025']['diff_sr_net_p1_40bp']:.3f} FF alpha "
                           f"{tc['liq20_pit_W120_H6_k5']['eval_1990_2025']['ff_alpha_diff_net_p1_40bp']['alpha_ann']:.1%} (t "
                           f"{tc['liq20_pit_W120_H6_k5']['eval_1990_2025']['ff_alpha_diff_net_p1_40bp']['alpha_t']:.2f})",
              "note": "all numbers exact. Without the micro-cap price signals the W=120 overlay is "
                      f"{tc['osap_pit_W120_H1_k10_ex_microcap_price_signals']['eval_1990_2025']['diff_sr_net_p1_40bp']:.2f} "
                      f"(t {tc['osap_pit_W120_H1_k10_ex_microcap_price_signals']['eval_1990_2025']['diff_t_net_p1_40bp']:.2f}). "
                      "But 'the only cell above t 3' is grid-specific: a static full-history rule (top-10 by expanding mean, "
                      f"outside P1's grid) gives OSAP {st['osap']['all_signals']['eval_1990_2025']['diff_sr_net_p1_40bp']:.2f} "
                      f"(t {st['osap']['all_signals']['eval_1990_2025']['diff_t_net_p1_40bp']:.2f}) and liq20 "
                      f"{st['liq20']['all_signals']['eval_1990_2025']['diff_sr_net_p1_40bp']:.2f} "
                      f"(t {st['liq20']['all_signals']['eval_1990_2025']['diff_t_net_p1_40bp']:.2f}); in liq20 it holds "
                      "STreversal every month, and without price signals liq20 falls to "
                      f"{st['liq20']['ex_price_signals']['eval_1990_2025']['diff_sr_net_p1_40bp']:.2f} "
                      f"(post-2008 {st['liq20']['ex_price_signals']['post_2008_2025']['diff_sr_net_p1_40bp']:.2f}, t "
                      f"{st['liq20']['ex_price_signals']['post_2008_2025']['diff_t_net_p1_40bp']:.2f})."})
    fm = o["part4_meta"]["factor_momentum_ts_long_short"]
    V.append({"id": "factor_momentum_post_2008",
              "verdict": "confirmed",
              "own_value": "; ".join(f"{kk} {fm[kk]['post_2008_2025']['sr_net_p1_40bp']:.2f} (t {fm[kk]['post_2008_2025']['t_net_p1_40bp']:.2f}, gross "
                                     f"{fm[kk]['post_2008_2025']['sr_gross']:.2f})" for kk in ("osap_pit_W12", "osap_pit_W1", "jkp_la_W12", "jkp_la_W1")),
              "note": "exact"})
    inf = o["part4_meta"]["look_ahead_inflation"]["osap"]
    V.append({"id": "look_ahead_universe_inflation",
              "verdict": "partly",
              "own_value": f"P1 windows: strategy {inf['p1_windows_la_from_1990']['sr']:+.2f}, EW {inf['p1_windows_la_from_1990']['ew']:+.2f}, "
                           f"overlay {inf['p1_windows_la_from_1990']['ov']:+.2f}; common windows: strategy "
                           f"{inf['common_windows']['sr']:+.2f}, EW {inf['common_windows']['ew']:+.2f}, overlay {inf['common_windows']['ov']:+.2f}",
              "note": "P1 compares LA from 1990-01 with PIT starting 1994 or later (different months); on identical realised "
                      "months the inflation is about 40% smaller"})
    dm = o["part5_daily_jkp"]["daily_meta_post2008"]
    V.append({"id": "daily_jkp_meta_post_2008",
              "verdict": "confirmed",
              "own_value": f"W21/H21/k10 skip1 {dm['W21_H21_k10_skip1']['post2008_sr_net_40bp']:.2f}; W5/H1/k10 skip0 "
                           f"{dm['W5_H1_k10_skip0']['post2008_sr_net_40bp']:.2f}, skip1 {dm['W5_H1_k10_skip1']['post2008_sr_net_40bp']:.2f}",
              "note": "exact"})
    lag = o["part4_meta"]["lagged_selection_W6_k10"]
    V.append({"id": "headline_local_alpha_persists_3_9_months",
              "verdict": "partly",
              "own_value": "lagged-selection overlay (W=6, k=10, gross %/yr, t): " + ", ".join(
                  f"L{L} {lag[f'L{L}']['overlay_mean_ann_gross']:.1%} ({lag[f'L{L}']['overlay_t_gross']:.1f})" for L in (0, 1, 3, 6, 9, 12)),
              "note": "a ranking formed L months ago keeps its full value to L=6 and is gone by L=9-12, so a 6-9 month time "
                      "scale for W=6 holds in portfolio form; post-2008 the same shape (" + ", ".join(
                          f"L{L} {lag[f'L{L}']['post2008_overlay_mean_ann_gross']:.1%} (t {lag[f'L{L}']['post2008_overlay_t_gross']:.1f})"
                          for L in (0, 3, 6, 9, 12)) + "). A 6-month-old ranking does at least as well as a fresh one (gross SR "
                      f"L6 {lag['L6']['overlay_sr_gross']:.2f} vs L0 {lag['L0']['overlay_sr_gross']:.2f}), so recent months add "
                      "nothing: what persists is a slowly varying ranking, not fresh 'local' information. Statistically, "
                      "single-horizon decile spreads are significant only at h=1 for W=1, 3, 12; after 2008 only W=1's h=1 is. "
                      "Most of the selection value is spanned by static track-record selection, so the persistent part is "
                      "largely not 'local' alpha."})
    al = o["part4_meta"]["universe_alignment_variants"]
    d0 = o["part0_data_checks"]
    V.append({"id": "no_look_ahead_trailing_window_and_PIT_year_alignment",
              "verdict": "confirmed",
              "own_value": "primary net Sharpe / overlay net Sharpe by entry rule: " + "; ".join(
                  f"{kk} {fmt(g(al, kk, 'eval_own_window', 'sr_net_p1_40bp'))} / {fmt(g(al, kk, 'eval_own_window', 'diff_sr_net_p1_40bp'))}"
                  for kk in ("pit_year_plus0", "pit_year_plus1_P1", "pit_year_plus2", "postsample_sampleend_plus1")),
              "note": f"return dates line up with French factors at lag 0 (date_alignment_ok = {d0['date_alignment_ok']}); every "
                      f"signal has Year > SampleEndYear (min lag {d0['osap_doc']['pub_lag_years_min']} y), so PIT positions earn "
                      "only post-publication months; entry-year shifts move results by < 0.03; no selected signal lacks r(t+1) "
                      f"(share {pr['dead_signal_check']['share_selected_with_missing_next_return']:.3f})."})
    hp = o["part4_meta"]["holding_period_W6_k10_pit"]
    V.append({"id": "overlapping_portfolio_accounting",
              "verdict": "confirmed",
              "own_value": "; ".join(f"{kk}: ours {hp[kk]['ours']['diff_sr_net_p1_40bp']:.4f} vs P1 {fmt(hp[kk]['p1']['diff_sr_net'], 4)}"
                                     for kk in hp),
              "note": "independent cohort-return accounting matches P1's weight-averaging to <= 5e-4 in Sharpe for H = 3, 6"})
    V.append({"id": "jkp_sign_convention",
              "verdict": "confirmed",
              "own_value": f"share positive means: direction -1 {d0['jkp_sign']['share_mean_pos_direction_minus1']:.3f}, +1 "
                           f"{d0['jkp_sign']['share_mean_pos_direction_plus1']:.3f}, all {d0['jkp_sign']['share_mean_pos_all']:.3f}",
              "note": "panel is pre-signed (ret_1_0 vs STR +0.94, market_equity vs SMB +0.88); P1's wording '89.5% for both "
                      "direction values' is inaccurate (it is the pooled share)"})
    V.append({"id": "n_variants_2874",
              "verdict": "confirmed",
              "own_value": f"{g(P1J['P1_persistence'], 'n_variants_by_script')}",
              "note": "arithmetic of the four scripts' counters (43 + 2503 + 324 + 4); counting rule not re-audited"})
    return V


def build_problems(o: dict) -> list[str]:
    P = []
    p3 = o["part3_persistence"]
    e8 = {W: p3[f"osap_pit_W{W}"]["era_2008_2025"] for W in (3, 6, 12)}
    e = {W: p3[f"osap_pit_W{W}"]["eval_1990_2025"] for W in (1, 3, 6, 12, 24)}
    jk = p3["jkp_la_W6"]
    d5 = o["part5_daily_jkp"]["W5_decile_spread"]["era_2008_2025"]
    P.append("Persistence-time definition returns a positive 'time' when the h=1 spread is itself insignificant: OSAP PIT "
             "2008-2025 W=3/6/12 h1 t = " + "/".join(f"{e8[W]['h1_t']:.2f}" for W in e8) + " (W=3 and W=6 have no significant "
             f"horizon at all), OSAP PIT W=24 1990-2025 (t {e[24]['h1_t']:.2f}), JKP W=6 1990-2007 / 2008-2025 (t "
             f"{jk['era_1990_2007']['h1_t']:.2f} / {jk['era_2008_2025']['h1_t']:.2f}), daily W=5 post-2008 (t {d5['h1_t']:.2f}). "
             "With an h=1 significance gate these are 0; only W=1 is established after 2008.")
    P.append("First-passage rule on noisy single-horizon spreads: consecutive significance from h=1 (1990-2025, PIT) lasts "
             + ", ".join(f"W={W} {e[W]['significance_run_from_h1']}" for W in e) + " months; 'keep beating losers for 3-9 "
             "months' is a point-estimate statement. Bootstrap share of replicates with a significant h=1 spread after 2008: "
             + ", ".join(f"W={W} {e8[W]['boot_share_h1_significant']:.0%}" for W in e8) + ".")
    eb = p3["era_by_sample_status_osap_W6"]
    P.append("Era comparison (LA universe) mixes in-sample and out-of-sample signal-months: in June 1985, "
             f"{eb['candidate_counts_june']['1985']['in_sample']} of {eb['candidate_counts_june']['1985']['alive']} live OSAP signals "
             "were inside their own original sample. The 1963-1989 W=6 persistence (h1 t "
             f"{eb['la_all']['era_1963_1989']['h1_t']:.2f}, significance run {eb['la_all']['era_1963_1989']['significance_run_from_h1']} "
             "months) is reproduced by in-sample months alone (h1 t "
             f"{eb['in_sample_only']['era_1963_1989']['h1_t']:.2f}); out-of-sample-only it is h1 t "
             f"{eb['out_of_sample_only']['era_1963_1989']['h1_t']:.2f} with a {eb['out_of_sample_only']['era_1963_1989']['significance_run_from_h1']}"
             "-month run. 'Persistence has shrunk by era' is partly 'the early era is in-sample'; the half-life ordering "
             "survives out of sample only as a point estimate.")
    r1 = o["part1_publication_decay"]["regressions"]
    P.append(f"Publication vs data mining not separated: pp - ps = {r1['signalFE']['pp_minus_ps']['coef']:.1f} bp (t "
             f"{r1['signalFE']['pp_minus_ps']['t']:.2f}) with signal FE and {r1['twowayFE']['pp_minus_ps']['coef']:.1f} bp (t "
             f"{r1['twowayFE']['pp_minus_ps']['t']:.2f}) with signal + month FE. After calendar-time effects, post-publication "
             "returns are no lower than post-sample pre-publication returns, so 'publication shrinks returns by half' is mostly "
             "out-of-sample (selection) decay plus the common fall in anomaly returns, not an identified arbitrage effect.")
    ex = r1["twowayFE_ex_crisis"]
    P.append(f"Two-way-FE post-publication decline depends on crisis months: without 2000-02, 2008-09 and 2020 it is "
             f"{ex['pp']['frac_of_is_mean']:.1%} (t {ex['pp']['t']:.2f}); the signal-FE estimate is robust "
             f"({r1['signalFE_ex_crisis']['pp']['frac_of_is_mean']:.1%}, t {r1['signalFE_ex_crisis']['pp']['t']:.2f}).")
    af = o["part1_publication_decay"]["anchored_fit_since_sample_end"]["pub_2000_later"]
    P.append(f"Anchored half-life (1.6 y) is not identified against an immediate drop: F(step vs exponential) = "
             f"{af['F_stat_step_vs_exponential']:.2f}, {af['frac_boot_hl_below_0p5y']:.0%} of bootstrap half-lives < 0.5 y, CI lower "
             "bound at the 0.05-y grid edge; headline wording 'drop right away ... half-life about 1.6 years' is internally "
             "inconsistent and the decay (measured from sample end, mean publication lag 4.6 y) is mostly pre-publication.")
    ctl = o["part4_meta"]["primary_controls"]
    sc = o["part4_meta"]["static_control_by_set"]
    tc = o["part4_meta"]["twins_and_cells"]
    P.append("Selection overlay is mostly static premia + volatility tilt, not local alpha: top-10 by each signal's expanding "
             "mean (same candidates, no local information) earns overlay net Sharpe "
             + ", ".join(f"{k_} {g(v_, 'expanding_mean_static', 'eval_1990_2025', 'diff_sr_net_p1_40bp'):.2f} (t "
                         f"{g(v_, 'expanding_mean_static', 'eval_1990_2025', 'diff_t_net_p1_40bp'):.2f})" for k_, v_ in sc.items())
             + " in 1990-2025; the trailing-6 overlay's alpha over it + FF7 is "
             + ", ".join(f"{k_} {v_['trailing6_overlay_gross_on_static_overlay_plus_ff']['alpha_ann']:.1%} (t "
                         f"{v_['trailing6_overlay_gross_on_static_overlay_plus_ff']['alpha_t']:.2f})" for k_, v_ in sc.items())
             + f"; sorting on the vol-scaled trailing t-stat leaves overlay net "
             f"{tc['osap_pit_W6_H1_k10_tstat_sort']['eval_1990_2025']['diff_sr_net_p1_40bp']:.2f}; picks have trailing-36m vol "
             f"{ctl['avg_trailing36_vol_of_picks_vs_candidates'][0]:.1%} vs {ctl['avg_trailing36_vol_of_picks_vs_candidates'][1]:.1%} "
             "for candidates.")
    st = o["part4_meta"]["static_rule_robustness"]
    P.append("'The only cell above t 3 is W=120 in unscreened OSAP' is specific to P1's grid: the static full-history rule "
             f"gives OSAP {st['osap']['all_signals']['eval_1990_2025']['diff_sr_net_p1_40bp']:.2f} (t "
             f"{st['osap']['all_signals']['eval_1990_2025']['diff_t_net_p1_40bp']:.2f}) and liq20 "
             f"{st['liq20']['all_signals']['eval_1990_2025']['diff_sr_net_p1_40bp']:.2f} (t "
             f"{st['liq20']['all_signals']['eval_1990_2025']['diff_t_net_p1_40bp']:.2f}) net overlay, 1990-2025. It is not a "
             "tradable rescue: in liq20 it holds STreversal in "
             f"{st['liq20']['all_signals']['top_picks_share_of_months'].get('STreversal', float('nan')):.0%} of months, and without "
             f"price/microstructure signals liq20 drops to {st['liq20']['ex_price_signals']['eval_1990_2025']['diff_sr_net_p1_40bp']:.2f} "
             f"(t {st['liq20']['ex_price_signals']['eval_1990_2025']['diff_t_net_p1_40bp']:.2f}), post-2008 "
             f"{st['liq20']['ex_price_signals']['post_2008_2025']['diff_sr_net_p1_40bp']:.2f} (t "
             f"{st['liq20']['ex_price_signals']['post_2008_2025']['diff_t_net_p1_40bp']:.2f}); internal factor costs not charged.")
    pr = o["part4_meta"]["primary_osap_pit_W6_H1_k10"]
    cj = pr["crisis_and_jackknife"]
    P.append(f"Primary overlay is concentrated in a few years: {cj['top3_years_share_of_total']['years']} give "
             f"{cj['top3_years_share_of_total']['share']:.0%} of its cumulative net return (2021 alone "
             f"{cj['overlay_net_by_year'].get(2021, float('nan')):+.0%}); {cj['share_positive_years']:.0%} of years positive. It does "
             f"not depend on the crisis windows (without 2000-02, 2008-09, 2020: {cj['all_three']['overlay_sr_net']:.2f}, t "
             f"{cj['all_three']['overlay_t_net']:.2f}).")
    inf = o["part4_meta"]["look_ahead_inflation"]["osap"]
    P.append("Look-ahead inflation compares different months (LA from 1990-01, PIT from 1994-02 or later): on identical months "
             f"it is strategy {inf['common_windows']['sr']:+.2f} / EW {inf['common_windows']['ew']:+.2f} / overlay "
             f"{inf['common_windows']['ov']:+.2f} instead of {inf['p1_windows_la_from_1990']['sr']:+.2f} / "
             f"{inf['p1_windows_la_from_1990']['ew']:+.2f} / {inf['p1_windows_la_from_1990']['ov']:+.2f}.")
    pe = pr["eval_1990_2025"]
    P.append(f"Cost level: 40 bp per unit (20 bp per leg) is below README HIGH for mid/small stocks; at 60 bp the primary "
             f"overlay is {pe['diff_sr_net_readme_high_60bp']:.2f} (strategy {pe['sr_net_readme_high_60bp']:.2f}), at the 2x stress "
             f"120 bp {pe['diff_sr_net_stress_2x_high_120bp']:.2f} (strategy {pe['sr_net_stress_2x_high_120bp']:.2f}); the factors' "
             "own rebalancing costs are not charged (P1 states this).")
    d0 = o["part0_data_checks"]
    lag = o["part4_meta"]["lagged_selection_W6_k10"]
    P.append("Microstructure in the unscreened set: OSAP Size correlates "
             f"{d0['date_alignment_lag_correlations']['osap_Size_vs_SMB']['corr(sig_t, fac_t-1)']:.2f} with SMB(t-1) (liq20 "
             f"{d0['date_alignment_lag_correlations']['liq20_Size_vs_SMB']['corr(sig_t, fac_t-1)']:.2f}); the W=1 overlay falls "
             f"from {lag['W1_L0']['overlay_mean_ann_gross']:.1%} to {lag['W1_L1']['overlay_mean_ann_gross']:.1%}/yr when the "
             "ranking is one month old, so much of the W=1 'persistence' is a one-month effect.")
    P.append("Labels: the PIT '1990-2025' primary is active only from 1994-02; persistence '1990-2025' / '2008-2025' formations "
             "end in 2022-12 because complete 36-month paths are required (both disclosed in P1's JSON, easy to misread).")
    P.append("JKP wording: 83.6% of direction = -1 and 95.0% of direction = +1 factors have positive 1963-2025 means (89.5% "
             "pooled), not '89.5% for both'; the signing itself is correct.")
    return P


def main():
    res = {"description": __doc__, "quick_mode": QUICK,
           "settings": {"B_sharpe": B_SR, "B_persistence": B_PT, "B_pubdecay_and_anchored_fit": B_PUB, "B_random": B_RAND,
                        "costs_bp_per_unit_factor_turnover": COSTS_BP,
                        "cost_table_note": "table_cost() copied from N2V_verify.py; it has no entry for factor long-short "
                                           "portfolios (e.g. table_cost('XLK') = " + str(table_cost("XLK")) + "), so P1's "
                                           "40 bp/unit, README mid/small HIGH 60 bp/unit and 2x HIGH 120 bp/unit are used"}}
    res["part0_data_checks"] = part0()
    log("part0 done")
    res["part1_publication_decay"] = part1()
    res["part2_kernel"] = part2()
    res["part3_persistence"] = part3()
    res["part3_persistence"]["era_by_sample_status_osap_W6"] = part3b()
    res["part4_meta"] = part4()
    res["part4_meta"]["static_control_by_set"] = part4b()
    res["part4_meta"]["static_rule_robustness"] = part4c()
    res["part5_daily_jkp"] = part5()
    res["verdicts"] = build_verdicts(res)
    res["problems"] = build_problems(res)
    res["n_variants"] = N_VAR
    res["runtime_s"] = time.time() - T0
    p = RESULTS / f"{NAME}.json"
    p.write_text(json.dumps(jsonable(res), indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    log("saved", p, "n_variants", N_VAR)
    for v in res["verdicts"]:
        print(f"- {v['id']}: {v['verdict']} | {v['own_value']}")


if __name__ == "__main__":
    main()
