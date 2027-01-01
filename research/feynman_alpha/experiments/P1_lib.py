"""P1 shared helpers: how long does anomaly alpha persist?  (publication decay + local-alpha persistence)

Conventions
-----------
* Return panels: DataFrame, index = month-end (or trading day), columns = signals, decimal long-short returns,
  already signed so the predicted direction is long (checked: 98.6% of OSAP in-sample means > 0; JKP signed by
  jkp_meta.direction, 89.5% of 1963-2025 means > 0 for both direction = +1 and -1).
* A trailing statistic at date t uses returns r(t-W+1..t) only.  A position chosen at t earns r(t+1) onward
  (daily: optional extra skip day).  Kernel/event-time targets are r(t+h), h >= 1.
* Trailing "t-stat" = trailing mean / (sd / sqrt(n)), with sd estimated over max(W, SD_MIN) periods ending at t
  (SD_MIN = 24 months / 126 days), so that W = 1 and W = 3 have a defined, vol-scaled t-stat.
* Factor-book cost convention (same as R1): 1 unit of factor weight = $1 long leg + $1 short leg; changing a
  weight by |dw| trades |dw| in each leg; 20 bp one-way per leg -> 40 bp per unit of sum|dw|.  NOT charged: the
  factors' own internal rebalancing (OSAP/JKP returns are gross) -- charged equally to nothing, so both the
  meta-strategy and the EW benchmark are gross of it; cross-factor netting is ignored (overstates cost).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402

CLEAN = ROOT / "data" / "clean"
RESULTS = ROOT / "results"
PPY = {"m": 12, "d": 252}
COST_BP = 40.0
SD_MIN = {"m": 24, "d": 126}

PERIODS_M = {
    "full_1963_2025": ("1963-01-01", "2025-12-31"),
    "design_1963_1989": ("1963-01-01", "1989-12-31"),
    "eval_1990_2025": ("1990-01-01", "2025-12-31"),
    "eval_1990_2007": ("1990-01-01", "2007-12-31"),
    "post_2008_2025": ("2008-01-01", "2025-12-31"),
    "recent_2015_2025": ("2015-01-01", "2025-12-31"),
}
ERAS = {
    "1963_1989": ("1963-01-01", "1989-12-31"),
    "1990_2007": ("1990-01-01", "2007-12-31"),
    "2008_2025": ("2008-01-01", "2025-12-31"),
}


# ----------------------------------------------------------------------------- data
def load_panel(name: str, dtype=np.float64) -> pd.DataFrame:
    df = pd.read_parquet(CLEAN / f"{name}.parquet").astype(dtype)
    df.index = pd.DatetimeIndex(df.index)
    return df.sort_index()


def load_doc() -> pd.DataFrame:
    d = pd.read_csv(CLEAN / "osap_signaldoc.csv").set_index("Acronym")
    return d


# ----------------------------------------------------------------------------- statistics
def nw_lags(T: int) -> int:
    return int(np.floor(4 * (max(T, 1) / 100) ** (2 / 9)))


def nw(x, lags: int | None = None) -> dict:
    """Mean, Newey-West (Bartlett) SE and t of a 1-D series (NaN dropped)."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    T = len(x)
    if T < 10:
        return {"mean": np.nan, "se": np.nan, "t": np.nan, "n": T}
    L = nw_lags(T) if lags is None else int(lags)
    u = x - x.mean()
    s = u @ u / T
    for lag in range(1, min(L, T - 1) + 1):
        s += 2.0 * (1.0 - lag / (L + 1.0)) * (u[lag:] @ u[:-lag]) / T
    se = math.sqrt(max(s, 0.0) / T)
    return {"mean": float(x.mean()), "se": se, "t": float(x.mean() / se) if se > 0 else np.nan, "n": T}


def nw_cols(X: np.ndarray, lags: int | None = None):
    """Column means and NW SEs of a complete (no-NaN) T x m matrix (or B x T x m batch on axis -2)."""
    X = np.asarray(X, dtype=np.float64)
    T = X.shape[-2]
    L = nw_lags(T) if lags is None else int(lags)
    mu = X.mean(axis=-2, keepdims=True)
    U = X - mu
    s = (U * U).sum(axis=-2) / T
    for lag in range(1, min(L, T - 1) + 1):
        s = s + 2.0 * (1.0 - lag / (L + 1.0)) * (U[..., lag:, :] * U[..., :-lag, :]).sum(axis=-2) / T
    return mu.squeeze(-2), np.sqrt(np.maximum(s, 0.0) / T)


def mbb_idx(T: int, block: int, B: int, rng: np.random.Generator) -> np.ndarray:
    """Moving-block bootstrap index matrix (B x T)."""
    block = max(1, min(block, T))
    nb = int(np.ceil(T / block))
    starts = rng.integers(0, T - block + 1, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :T]
    return idx


def sharpe(x, ppy: int) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < 3 or x.std(ddof=1) <= 0:
        return np.nan
    return float(x.mean() / x.std(ddof=1) * np.sqrt(ppy))


class Boot:
    """Cache of moving-block bootstrap index matrices keyed by series length."""

    def __init__(self, block: int, B: int, seed: int):
        self.block, self.B = block, B
        self.rng = np.random.default_rng(seed)
        self.cache: dict[int, np.ndarray] = {}

    def idx(self, T: int) -> np.ndarray:
        if T not in self.cache:
            self.cache[T] = mbb_idx(T, self.block, self.B, self.rng)
        return self.cache[T]

    def sharpe_ci(self, x, ppy: int, q=(2.5, 97.5)):
        x = np.asarray(x, dtype=np.float64)
        x = x[np.isfinite(x)]
        if len(x) < 24:
            return [np.nan, np.nan]
        xb = x[self.idx(len(x))]
        sd = xb.std(axis=1, ddof=1)
        sr = np.where(sd > 0, xb.mean(axis=1) / np.where(sd > 0, sd, 1) * np.sqrt(ppy), np.nan)
        return [float(np.nanpercentile(sr, q[0])), float(np.nanpercentile(sr, q[1]))]

    def mean_ci(self, x, scale: float = 1.0, q=(2.5, 97.5)):
        x = np.asarray(x, dtype=np.float64)
        x = x[np.isfinite(x)]
        if len(x) < 24:
            return [np.nan, np.nan]
        m = x[self.idx(len(x))].mean(axis=1) * scale
        return [float(np.percentile(m, q[0])), float(np.percentile(m, q[1]))]


# ----------------------------------------------------------------------------- trailing performance
def min_periods(W: int) -> int:
    return W if W <= 12 else int(math.ceil(0.8 * W))


def trailing(R: pd.DataFrame, W: int, freq: str = "m"):
    """Trailing-W mean and vol-scaled t-stat, known at the close of each date (uses r(t-W+1..t))."""
    mp = min_periods(W)
    mean = R.rolling(W, min_periods=mp).mean()
    cnt = R.rolling(W, min_periods=mp).count()
    Ws = max(W, SD_MIN[freq])
    sd = R.rolling(Ws, min_periods=min_periods(Ws)).std()
    t = mean / (sd / np.sqrt(cnt))
    t = t.where(sd > 0)
    return mean, t


# ----------------------------------------------------------------------------- cross-sectional kernels
def _rowcorr(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    a = A - np.nanmean(A, axis=1, keepdims=True)
    b = B - np.nanmean(B, axis=1, keepdims=True)
    num = np.nansum(a * b, axis=1)
    den = np.sqrt(np.nansum(a * a, axis=1) * np.nansum(b * b, axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def _rank_rows(A: np.ndarray) -> np.ndarray:
    return pd.DataFrame(A).rank(axis=1).to_numpy()


def kernel_series(P: pd.DataFrame, R: pd.DataFrame, U: pd.DataFrame, hs, min_n: int = 10,
                  L: pd.DataFrame | None = None) -> dict:
    """Per-formation-date cross-sectional statistics between predictor P(t) (masked by universe U) and r(t+h).

    Returns dict of T x len(hs) arrays: ic (Spearman), slope_z (FM slope of r(t+h) on cross-sectionally
    z-scored P, i.e. return per 1 cs-sd of P), slope_raw (FM slope on raw P: 'retention' when P is a trailing
    mean), slope_local (partial slope on P controlling for L = long-run expanding mean, if L given), n.
    """
    Pv = P.where(U).to_numpy(dtype=np.float64)
    Rv = R.to_numpy(dtype=np.float64)
    Lv = None if L is None else L.where(U).to_numpy(dtype=np.float64)
    T = Pv.shape[0]
    out = {k: np.full((T, len(hs)), np.nan) for k in ("ic", "slope_z", "slope_raw", "slope_local", "n")}
    for j, h in enumerate(hs):
        Y = np.full_like(Rv, np.nan)
        if h < T:
            Y[:-h] = Rv[h:]
        m = np.isfinite(Pv) & np.isfinite(Y)
        if Lv is not None:
            mL = m & np.isfinite(Lv)
        a = np.where(m, Pv, np.nan)
        b = np.where(m, Y, np.nan)
        n = m.sum(axis=1)
        ok = n >= min_n
        ra, rb = _rank_rows(a), _rank_rows(b)
        ic = _rowcorr(ra, rb)
        ac = a - np.nanmean(a, axis=1, keepdims=True)
        bc = b - np.nanmean(b, axis=1, keepdims=True)
        cov = np.nansum(ac * bc, axis=1) / np.maximum(n - 1, 1)
        var = np.nansum(ac * ac, axis=1) / np.maximum(n - 1, 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["slope_z"][:, j] = np.where(ok & (var > 0), cov / np.sqrt(var), np.nan)
            out["slope_raw"][:, j] = np.where(ok & (var > 0), cov / var, np.nan)
        out["ic"][:, j] = np.where(ok, ic, np.nan)
        out["n"][:, j] = n
        if Lv is not None:
            nL = mL.sum(axis=1)
            aa = np.where(mL, Pv, np.nan)
            ll = np.where(mL, Lv, np.nan)
            yy = np.where(mL, Y, np.nan)
            aa = aa - np.nanmean(aa, axis=1, keepdims=True)
            ll = ll - np.nanmean(ll, axis=1, keepdims=True)
            yy = yy - np.nanmean(yy, axis=1, keepdims=True)
            Spp = np.nansum(aa * aa, axis=1)
            Sll = np.nansum(ll * ll, axis=1)
            Spl = np.nansum(aa * ll, axis=1)
            Spy = np.nansum(aa * yy, axis=1)
            Sly = np.nansum(ll * yy, axis=1)
            det = Spp * Sll - Spl ** 2
            with np.errstate(invalid="ignore", divide="ignore"):
                bp = (Sll * Spy - Spl * Sly) / det
            out["slope_local"][:, j] = np.where((nL >= min_n) & (det > 1e-18), bp, np.nan)
    return out


def decile_series(P: pd.DataFrame, R: pd.DataFrame, U: pd.DataFrame, hs, min_n: int = 20, frac: float = 0.1) -> dict:
    """Top/bottom-decile (by P at t, within universe U) mean returns at t+h relative to the candidate-set mean.

    Returns dict of T x len(hs) arrays: top_rel, bot_rel, spread (top - bottom), all (candidate-set mean), n.
    """
    Pv = P.where(U).to_numpy(dtype=np.float64)
    Rv = R.to_numpy(dtype=np.float64)
    T, N = Pv.shape
    cand = np.isfinite(Pv)
    n = cand.sum(axis=1)
    ranks = pd.DataFrame(Pv).rank(axis=1, method="first").to_numpy()
    q = np.ceil(frac * n)
    top = cand & (ranks > (n - q)[:, None])
    bot = cand & (ranks <= q[:, None])
    ok = n >= min_n
    res = {k: np.full((T, len(hs)), np.nan) for k in ("top_rel", "bot_rel", "spread", "all")}
    for j, h in enumerate(hs):
        Y = np.full_like(Rv, np.nan)
        if h < T:
            Y[:-h] = Rv[h:]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mt = np.nanmean(np.where(top, Y, np.nan), axis=1)
            mb = np.nanmean(np.where(bot, Y, np.nan), axis=1)
            ma = np.nanmean(np.where(cand, Y, np.nan), axis=1)
        res["top_rel"][:, j] = np.where(ok, mt - ma, np.nan)
        res["bot_rel"][:, j] = np.where(ok, mb - ma, np.nan)
        res["spread"][:, j] = np.where(ok, mt - mb, np.nan)
        res["all"][:, j] = np.where(ok, ma, np.nan)
    res["n"] = n
    return res


def summarize_paths(M: np.ndarray, dates: pd.DatetimeIndex, a: str, b: str, scale: float = 1.0,
                    lags: int | None = None) -> dict:
    """Mean across formation dates in [a, b] (per column), NW SE, t, 95% CI, count."""
    sel = (dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b))
    X = M[sel]
    mean, se, t, n = [], [], [], []
    for j in range(X.shape[1]):
        r = nw(X[:, j], lags)
        mean.append(r["mean"] * scale)
        se.append(r["se"] * scale)
        t.append(r["t"])
        n.append(r["n"])
    mean, se = np.array(mean), np.array(se)
    return {"mean": mean, "se": se, "t": np.array(t), "lo": mean - 1.96 * se, "hi": mean + 1.96 * se,
            "n": np.array(n)}


# ----------------------------------------------------------------------------- persistence time
def persistence_time(mean: np.ndarray, se: np.ndarray, frac: float = 0.25, z: float = 1.96) -> dict:
    """First h (1-based) where the 95% CI includes 0 AND mean(h) < frac * mean(1).  len+1 = censored (> max h)."""
    H = len(mean)
    if not np.isfinite(mean[0]) or mean[0] <= 0:
        return {"h": 0, "censored": False, "h1_positive": False, "h1_significant": False}
    inc0 = np.abs(mean) <= z * se
    below = mean < frac * mean[0]
    hit = np.where(inc0 & below)[0]
    h = int(hit[0] + 1) if len(hit) else H + 1
    return {"h": h, "censored": bool(len(hit) == 0), "h1_positive": True,
            "h1_significant": bool(mean[0] > z * se[0])}


def persistence_time_vec(MU: np.ndarray, SE: np.ndarray, frac: float = 0.25, z: float = 1.96) -> np.ndarray:
    """Vectorised persistence time over bootstrap replicates: MU, SE are B x H.  0 = no positive h=1 spread."""
    B, H = MU.shape
    inc0 = np.abs(MU) <= z * SE
    below = MU < frac * MU[:, :1]
    cond = inc0 & below
    first = np.where(cond.any(axis=1), cond.argmax(axis=1) + 1, H + 1)
    return np.where(MU[:, 0] > 0, first, 0)


def boot_persistence(S: np.ndarray, block: int, B: int, rng: np.random.Generator, lags: int | None = None,
                     chunk: int = 50) -> np.ndarray:
    """Moving-block bootstrap distribution of the persistence time of a complete T x H spread matrix."""
    T, H = S.shape
    idx = mbb_idx(T, block, B, rng)
    out = np.empty(B, dtype=int)
    for s in range(0, B, chunk):
        Xb = S[idx[s:s + chunk]]              # c x T x H
        mu, se = nw_cols(Xb, lags)
        out[s:s + chunk] = persistence_time_vec(mu, se)
    return out


# ----------------------------------------------------------------------------- exponential-with-floor fit
HL_GRID = np.exp(np.linspace(np.log(0.05), np.log(400.0), 600))


def expfit_grid(x: np.ndarray, Y: np.ndarray, w: np.ndarray | None = None, x0: float = 1.0):
    """Weighted LS fit of y = F + D * 2^(-(x - x0)/HL) for every row of Y (B x K) over a half-life grid.

    For each HL the model is linear in (F, D); pick the HL with the smallest weighted SSE.
    Returns arrays (A = F + D = level at x0, F = floor, HL) of length B.
    """
    Y = np.atleast_2d(np.asarray(Y, dtype=np.float64))
    x = np.asarray(x, dtype=np.float64)
    w = np.ones_like(x) if w is None else np.asarray(w, dtype=np.float64)
    G = 2.0 ** (-(x[None, :] - x0) / HL_GRID[:, None])       # nG x K
    sw = w.sum()
    # weighted normal equations for y = F + D g
    gbar = (G * w).sum(axis=1) / sw                            # nG
    gc = G - gbar[:, None]
    Sgg = (gc * gc * w).sum(axis=1)                            # nG
    ybar = (Y * w).sum(axis=1) / sw                            # B
    yc = Y - ybar[:, None]                                     # B x K
    Sgy = (yc * w) @ gc.T                                      # B x nG
    D = Sgy / Sgg[None, :]
    Syy = (yc * yc * w).sum(axis=1)                            # B
    sse = Syy[:, None] - D * Sgy                               # B x nG
    best = np.argmin(sse, axis=1)
    Db = D[np.arange(len(best)), best]
    Fb = ybar - Db * gbar[best]
    return Fb + Db, Fb, HL_GRID[best]


def expfit_anchored(x: np.ndarray, Y: np.ndarray, w: np.ndarray | None = None, anchor: float = 1.0):
    """Weighted LS fit of y = F + (anchor - F) 2^(-x/HL) (level = anchor at x = 0) for each row of Y.

    For fixed HL the model is linear in F:  y - anchor*g = F (1 - g).  Grid over HL; returns (F, HL) arrays.
    """
    Y = np.atleast_2d(np.asarray(Y, dtype=np.float64))
    x = np.asarray(x, dtype=np.float64)
    w = np.ones_like(x) if w is None else np.asarray(w, dtype=np.float64)
    G = 2.0 ** (-x[None, :] / HL_GRID[:, None])                 # nG x K
    one_g = 1.0 - G
    den = (one_g * one_g * w).sum(axis=1)                       # nG
    # F(HL) = sum w (1-g)(y - anchor g) / den
    num = (Y * w) @ one_g.T - anchor * (G * one_g * w).sum(axis=1)[None, :]   # B x nG
    F = num / den[None, :]
    # SSE(HL) = sum w (y - anchor g - F (1-g))^2, expanded so no B x nG x K tensor is needed:
    # sum w y^2 - 2 sum w y (a g + F(1-g)) + sum w (a g + F (1-g))^2
    Syy = (Y * Y * w).sum(axis=1)[:, None]                      # B x 1
    Syg = (Y * w) @ G.T                                         # B x nG
    Sy1g = (Y * w) @ one_g.T                                    # B x nG
    Sgg = (G * G * w).sum(axis=1)[None, :]
    Sg1g = (G * one_g * w).sum(axis=1)[None, :]
    S1g1g = den[None, :]
    sse = (Syy - 2 * (anchor * Syg + F * Sy1g)
           + anchor ** 2 * Sgg + 2 * anchor * F * Sg1g + F ** 2 * S1g1g)
    best = np.argmin(sse, axis=1)
    return F[np.arange(len(best)), best], HL_GRID[best]


# ----------------------------------------------------------------------------- JSON
def clean(o, nd: int = 6):
    if isinstance(o, dict):
        return {str(k): clean(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v, nd) for v in o]
    if isinstance(o, np.ndarray):
        return [clean(v, nd) for v in o.tolist()]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        v = float(o)
        if not math.isfinite(v):
            return None
        if v == 0:
            return 0.0
        return float(f"{v:.{nd}g}")
    if isinstance(o, (pd.Timestamp,)):
        return str(o.date())
    return o


def save(obj, name: str) -> Path:
    p = RESULTS / f"{name}.json"
    p.write_text(json.dumps(clean(obj), indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return p
