#!/usr/bin/env python3
"""R1 -- Factor-space propagator / principal alpha portfolios on the 153 JKP US factors.

Fields = the 153 JKP US factor long-short returns (capped value-weighted, signed so that the original
paper's predicted direction is long).  We expand E[f_k(t+1) | past of all factors] order by order:

  * lower-order baselines (1-point / self-propagator in factor space)
      TSFM12 / TSFM1 : time-series factor momentum (Ehsani-Linnainmaa 2022): long factors with positive
                       trailing 12m (1m) return, short negative ones (equal |weight|).
      CSFM12 / CSFM1 : cross-sectional factor momentum (demeaned ranks of trailing 12m / 1m return).
      FREV           : factor long-term reversal (rank of -r[t-59..t-12]).
      EWF            : passive equal-weight long of all factors (reference only, not a variant).
  * tree-level propagator G_kl(1) across factors: rolling ridge lag-1 propagator (window 120m, monthly refit,
    diagrams.rolling_propagator_forecast), parts full / sym / anti / diag / offdiag, ridge lam chosen on the
    design period 1963-1999 (realised returns) only.
  * Kelly-Malamud-Pedersen (2023) principal portfolios: Pi = (1/120) sum_s R_s S_{s-1}' with S = cross-
    sectional rank of trailing 1m (primary, = KMP's 20-day signal) or 12m return.  PAP = top-3 antisymmetric
    eigen-pairs of Pi_a (zero exposure to the own-signal factor: a test of detailed balance / no-arbitrage
    symmetry), PEP = top-3 symmetric eigenvectors, simple = own-signal factor; PAP-clean keeps only pairs whose
    eigenvalue beats the 95% quantile of a circular-shift null (RMT-type cleaning); PAP-vs = vol-scaled assets.
  * whitened PCA-K propagator (K = 10, 20 PCs of the trailing window): w = Wh A Wh'(x - mu), the strategy of
    the identity SR*_anti = ||A||_F = sqrt(EP/2).
  * thermodynamic identity: rolling 10-year windows; cross-fitted EP (diagrams.gaussian_entropy_production) on
    PCA-K factor panels (monthly, weekly-from-daily; K = 10, 20) and on the 13 JKP themes; compare sqrt(EP/2)
    and the noise-corrected forecast ||A||^2/||A_hat|| with the realised next-window Sharpe of w = A_hat z.
  * daily version (skip = 1, i.e. signal at close t, earn t+2) aggregated to monthly.
  * robustness: monthly strategies with a 1-day implementation lag (target = month return excluding the first
    trading day, compounded from jkp_d), placebo = circular shift of the signal panel vs returns.

Costs: factor weights are notional units of each factor's long-short book (1 unit = $1 long leg + $1 short leg).
Changing a factor weight by |dw| trades |dw| in EACH leg; at ~20 bp one-way per leg that is 40 bp per unit of
factor-book turnover sum|dw|.  break-even (bp) = mean return / mean turnover per unit of factor-book turnover;
`net_sharpe` charges 40 bp x turnover.  NOT included: the factors' own internal rebalancing costs (JKP returns
are gross; a passive factor holder pays them too), and netting of trades across factors that share stocks.

Run:  cd research/feynman_alpha && timeout 1800 python3 experiments/R1_factor_space_propagator.py [stage ...]
Stages: base prop kmp pca ep daily robust placebo report (default: all; expensive stages are cached in
data/cache_R1).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402
import diagrams  # noqa: E402

warnings.filterwarnings("ignore")
T0 = time.time()
NAME = "R1_factor_space_propagator"
CACHE = ROOT / "data" / "cache_R1"
CACHE.mkdir(parents=True, exist_ok=True)
SEED = 20261230

DESIGN = ("1963-01-01", "1999-12-31")
PERIODS = {"design": DESIGN, "full": ("1963-01-01", "2025-12-31"), "val1990": ("1990-01-01", "2025-12-31"),
           "val": ("2000-01-01", "2025-12-31"), "recent": ("2015-01-01", "2025-12-31"),
           "post2019": ("2020-01-01", "2025-12-31")}
FAC7 = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]
COST_BP = 40.0          # bp per unit of factor-book turnover (2 legs x 20 bp one-way)
LAMS = [1.0, 10.0, 100.0, 1000.0]
PARTS = ["full", "sym", "anti", "diag", "offdiag"]
WIN_M = 120
WIN_D = 1260
REFIT_D = 21
BASE_FM = ["TSFM12", "TSFM1", "CSFM12", "CSFM1"]
NV: dict = {}           # variants tried, by family (placebos / diagnostics not counted)


def count(fam: str, k: int = 1):
    NV[fam] = NV.get(fam, 0) + k


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def cache_save(obj, name):
    with open(CACHE / f"{name}.pkl", "wb") as fh:
        pickle.dump(obj, fh)


def cache_load(name):
    p = CACHE / f"{name}.pkl"
    if not p.exists():
        return None
    with open(p, "rb") as fh:
        return pickle.load(fh)


# =============================================================================================
# data
# =============================================================================================
def load_m() -> pd.DataFrame:
    R = core.load("jkp_m").astype("float64")
    R.index = pd.DatetimeIndex(R.index)
    return R.loc["1952-01-01":]


def load_d() -> pd.DataFrame:
    R = core.load("jkp_d").astype("float64")
    R.index = pd.DatetimeIndex(R.index)
    return R.loc["1952-01-01":]


def compound_skip_first(Rd: pd.DataFrame, rule: str, nskip: int) -> pd.DataFrame:
    """Compound daily returns to `rule` periods, excluding the first `nskip` trading days of each period
    (1-day implementation lag for a signal formed at the previous period's close)."""
    if nskip <= 0:
        return core.compound(Rd, rule)
    per = Rd.index.to_period("W-FRI" if rule == "W-FRI" else "M")
    first = pd.Series(np.ones(len(per)), index=per).groupby(level=0).cumcount().values < nskip
    v = Rd.values.copy()
    v[first] = np.where(np.isnan(v[first]), np.nan, 0.0)
    return core.compound(pd.DataFrame(v, index=Rd.index, columns=Rd.columns), rule)


def trailing(R: pd.DataFrame, n: int) -> pd.DataFrame:
    """Compounded return over rows t-n+1..t (requires all n)."""
    return np.expm1(np.log1p(R).rolling(n, min_periods=n).sum())


# =============================================================================================
# weights / evaluation helpers
# =============================================================================================
def gross2(Wv: np.ndarray) -> np.ndarray:
    """Scale each row to sum|w| = 2; all-zero finite rows stay 0 (flat), all-NaN rows stay NaN."""
    g = np.nansum(np.abs(Wv), axis=1, keepdims=True)
    out = np.where(g > 0, 2.0 * Wv / np.where(g > 0, g, 1.0), Wv)
    return out


def ts_sign_weights(S: pd.DataFrame, min_assets: int = 5) -> pd.DataFrame:
    n = S.notna().sum(axis=1)
    W = np.sign(S).mul(2.0 / n.replace(0, np.nan), axis=0)
    W[n < min_assets] = np.nan
    return W


def sharpe(x: pd.Series, ppy: int) -> float:
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(ppy)) if len(x) > 2 and x.std() > 0 else np.nan


def realized_turnover(W: pd.DataFrame, index: pd.DatetimeIndex, skip: int = 0) -> pd.Series:
    """Turnover sum|w_t - w_{t-1}| (no drift: factor weights are notional units), labelled by the realisation
    date of the return earned by w_t (same convention as core.portfolio_returns)."""
    to = core.turnover(W.reindex(index))
    real = pd.Series(index, index=index).shift(-(1 + skip))
    s = pd.Series(to.values, index=pd.DatetimeIndex(real.values))
    return s[s.index.notna()]


def evaluate(W: pd.DataFrame, R: pd.DataFrame, freq: str = "m", skip: int = 0, target: pd.DataFrame | None = None,
             periods: dict = PERIODS, alpha: bool = True) -> tuple[pd.Series, dict]:
    Rt = R if target is None else target
    Wr = W.reindex(Rt.index)
    pr = core.portfolio_returns(Wr, Rt, skip=skip)
    to_r = realized_turnover(Wr, Rt.index, skip)
    ppy = core.PPY[freq]
    out = {}
    for k, (a, b) in periods.items():
        x = pr.loc[a:b]
        if len(x) < 24:
            continue
        d = core.perf(x, freq, W=Wr, R=None, alpha=alpha)
        tox = to_r.reindex(x.index).fillna(0.0)
        d["net_sharpe"] = sharpe(x - COST_BP * 1e-4 * tox, ppy)
        out[k] = d
    return pr, out


def incr_alpha(pr: pd.Series, base: pd.DataFrame, freq: str, a: str, b: str, with_fac: bool = True) -> dict:
    """Alpha of pr over baseline strategy returns (+ the 7 FF/UMD/STR factors), NW t."""
    parts = [pr.rename("y"), base]
    if with_fac:
        parts.append(core.factors(freq)[FAC7])
    df = pd.concat(parts, axis=1, join="inner").loc[a:b].dropna()
    if len(df) < 30:
        return {"alpha_ann": np.nan, "alpha_t": np.nan, "n": int(len(df))}
    lags = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    X = sm.add_constant(df.drop(columns="y"))
    m = sm.OLS(df["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"alpha_ann": float(m.params["const"] * core.PPY[freq]), "alpha_t": float(m.tvalues["const"]),
            "betas": {c: round(float(m.params[c]), 3) for c in X.columns if c != "const"},
            "tstats": {c: round(float(m.tvalues[c]), 2) for c in X.columns if c != "const"},
            "r2": float(m.rsquared), "n": int(len(df))}


def short(d: dict) -> str:
    if not d:
        return "n/a"
    ff = d.get("ff", {})
    s = f"SR={d['sharpe']:5.2f} t={d['t_nw']:5.2f} a={ff.get('alpha_ann', np.nan) * 100:5.2f}% ta={ff.get('alpha_t', np.nan):5.2f}"
    if "turnover_per_period" in d:
        s += f" TO={d['turnover_per_period']:.2f} BE={d['breakeven_bps']:6.1f}bp netSR={d['net_sharpe']:5.2f}"
    return s


def rank_rows(M: np.ndarray) -> np.ndarray:
    """Row-wise ranks normalised to [-0.5, 0.5] (finite input)."""
    r = M.argsort(1).argsort(1).astype(float)
    n = M.shape[1]
    return r / max(n - 1, 1) - 0.5


def rank_rows_nan(M: np.ndarray) -> np.ndarray:
    out = np.full(M.shape, np.nan)
    for i in range(M.shape[0]):
        ok = np.isfinite(M[i])
        if ok.sum() > 1:
            out[i, ok] = rank_rows(M[i, ok][None, :])[0]
    return out


# =============================================================================================
# (a) baselines
# =============================================================================================
def build_baselines(R: pd.DataFrame) -> dict:
    mom12 = trailing(R, 12)
    rev = -trailing(R, 48).shift(12)
    W = {"TSFM12": ts_sign_weights(mom12), "TSFM1": ts_sign_weights(R),
         "CSFM12": core.cs_rank_weights(mom12), "CSFM1": core.cs_rank_weights(R),
         "FREV": core.cs_rank_weights(rev)}
    count("baseline", len(W))
    n = R.notna().sum(axis=1)
    W["EWF"] = R.notna().astype(float).div(n / 2.0, axis=0).where(R.notna())     # reference, not counted
    return W


# =============================================================================================
# (b1) ridge propagator across factors (library engine, monthly)
# =============================================================================================
def run_propagator_m(R: pd.DataFrame) -> dict:
    cached = cache_load("prop_m")
    if cached is not None:
        return cached
    out = {}
    for lam in LAMS:
        for part in PARTS:
            F = diagrams.rolling_propagator_forecast(R, window=WIN_M, refit=1, lam=lam, part=part, min_obs=100)
            out[(lam, part)] = core.cs_rank_weights(F)
        log(f"  propagator lam={lam:g} done")
    cache_save(out, "prop_m")
    return out


def propagator_multi(R: pd.DataFrame, window: int, refit: int, lams, parts, lag: int = 1, min_obs: int = 500,
                     inputs: pd.DataFrame | None = None) -> dict:
    """Same estimator as diagrams.rolling_propagator_forecast (identical standardisation, ridge penalty
    lam*tr(XtX)/N, past-only windows) but one eigen-decomposition of XtX serves all lam and all parts.
    Verified against the library in stage `prop` (max abs difference reported)."""
    Xp = (R if inputs is None else inputs).reindex(R.index)
    Rv = R.values.astype(float)
    Xv = Xp.values.astype(float)
    T, N = Rv.shape
    outs = {(l, p): np.full((T, N), np.nan, dtype=np.float32) for l in lams for p in parts}
    for i in range(max(min_obs + lag, 1), T, refit):
        lo = max(0, i - window)
        Xw = Xv[lo:i - lag]
        Yw = Rv[lo + lag:i]
        ok = (np.isfinite(Xw).mean(0) > 0.9) & (np.isfinite(Yw).mean(0) > 0.9)
        if ok.sum() < 5 or Xw.shape[0] < min_obs:
            continue
        Xw, Yw = Xw[:, ok], Yw[:, ok]
        mu_x, sd_x = np.nanmean(Xw, 0), np.nanstd(Xw, 0)
        mu_y, sd_y = np.nanmean(Yw, 0), np.nanstd(Yw, 0)
        Zx = np.nan_to_num((Xw - mu_x) / sd_x)
        Zy = np.nan_to_num((Yw - mu_y) / sd_y)
        Tn = Zx.shape[0]
        XtX = Zx.T @ Zx / Tn
        XtY = Zx.T @ Zy / Tn
        d, V = np.linalg.eigh(XtX)
        VtXY = V.T @ XtY
        j = min(T, i + refit)
        Xa = np.nan_to_num((Xv[i:j][:, ok] - mu_x) / sd_x)
        bad = ~np.isfinite(Xv[i:j])
        for l in lams:
            pen = l * np.trace(XtX) / ok.sum()
            G = (V @ (VtXY / (d + pen)[:, None])).T
            for p in parts:
                F = (Xa @ diagrams.select_part(G, p).T) * sd_y
                blk = np.full((j - i, N), np.nan)
                blk[:, ok] = F
                blk[bad] = np.nan
                outs[(l, p)][i:j] = blk
    return outs


# =============================================================================================
# (b2) Kelly-Malamud-Pedersen principal portfolios
# =============================================================================================
def kmp_engine(R: pd.DataFrame, Sig: pd.DataFrame, window: int = WIN_M, npairs: int = 3, vol_scale: bool = False,
               clean: bool = False, null_B: int = 40, null_every: int = 6, t_start_date: str | None = None,
               sig_shift: int = 0, seed: int = SEED, keys=("simple", "pep3", "pap1", "pap3")) -> tuple[dict, pd.DataFrame]:
    """Rolling KMP principal portfolios.  Formation at row t uses pairs (S_{s-1}, R_s), s = t-window+1..t
    (all observed at the close of t); positions w_t = L S_t earn R_{t+1}.  Universe: factors with complete
    returns and signals over the window.  Signals: ranks within the universe, uniform on [-0.5, 0.5]."""
    rng = np.random.default_rng(seed)
    Rv = R.values
    Sv = Sig.reindex(R.index).values
    if sig_shift:
        Sv = np.roll(Sv, sig_shift, axis=0)
    T, N = Rv.shape
    keys = list(keys) + (["pap3c"] if clean else [])
    W = {k: np.full((T, N), np.nan) for k in keys}
    diag = []
    thr, t_null = None, -10 ** 9
    t0 = window if t_start_date is None else max(window, int(np.searchsorted(R.index, pd.Timestamp(t_start_date))))
    for t in range(t0, T):
        Rw = Rv[t - window + 1:t + 1]
        Sw = Sv[t - window:t + 1]
        ok = np.isfinite(Rw).all(0) & np.isfinite(Sw).all(0)
        n = int(ok.sum())
        if n < 20:
            continue
        Rw = Rw[:, ok]
        Srk = rank_rows(Sw[:, ok])
        S_tr, S_now = Srk[:-1], Srk[-1]
        sd = Rw.std(0) if vol_scale else np.ones(n)
        Rz = Rw / sd
        Pi = Rz.T @ S_tr / window
        Pa = 0.5 * (Pi - Pi.T)
        Ps = 0.5 * (Pi + Pi.T)
        mu_a, Va = np.linalg.eigh(1j * Pa)              # ascending; mu = -lambda for A v = i lambda v
        lam = -mu_a[:npairs]
        Ls = [-2.0 * np.imag(np.outer(Va[:, j], Va[:, j].conj())) for j in range(npairs)]   # x y' - y x'
        pos = {}
        if "simple" in keys:
            pos["simple"] = S_now
        if "pep3" in keys:
            mu_s, Vs = np.linalg.eigh(Ps)
            top = np.argsort(-np.abs(mu_s))[:3]
            Lpep = sum(np.sign(mu_s[k]) * np.outer(Vs[:, k], Vs[:, k]) for k in top)
            pos["pep3"] = Lpep @ S_now
        if "pap1" in keys:
            pos["pap1"] = Ls[0] @ S_now
        if "pap3" in keys:
            pos["pap3"] = sum(Ls) @ S_now
        row = {"date": R.index[t], "n": n, "lam1": lam[0], "lam2": lam[1], "lam3": lam[2],
               "anti_share": float((Pa ** 2).sum() / max((Pi ** 2).sum(), 1e-30)),
               "pap3_insample_mean": float(2 * lam.sum())}
        if clean:
            if thr is None or (t - t_null) >= null_every:
                nulls, shares = [], []
                for _ in range(null_B):
                    k = int(rng.integers(12, window - 12))
                    Pb = Rz.T @ np.roll(S_tr, k, axis=0) / window
                    Pab = 0.5 * (Pb - Pb.T)
                    ev = np.linalg.eigvalsh(1j * Pab)
                    nulls.append(-ev[:npairs])
                    shares.append((Pab ** 2).sum() / max((Pb ** 2).sum(), 1e-30))
                thr = np.quantile(np.array(nulls), 0.95, axis=0)
                share_null = float(np.mean(shares))
                t_null = t
            sig = lam > thr
            Lc = sum((L for L, s in zip(Ls, sig) if s), np.zeros((n, n)))
            pos["pap3c"] = Lc @ S_now
            row.update({"thr1": thr[0], "thr2": thr[1], "thr3": thr[2], "n_sig": int(sig.sum()),
                        "anti_share_null": share_null})
        for k, p in pos.items():
            W[k][t, ok] = p / sd
        diag.append(row)
    Wd = {k: pd.DataFrame(gross2(v), index=R.index, columns=R.columns) for k, v in W.items()}
    return Wd, pd.DataFrame(diag).set_index("date") if diag else pd.DataFrame()


def kmp_daily(Rd: pd.DataFrame, window: int = WIN_D, refit: int = REFIT_D, npairs: int = 3) -> dict:
    """Daily KMP with 1-day-return rank signal; Pi re-estimated every `refit` days on the trailing window."""
    Rv = Rd.values
    T, N = Rv.shape
    W = {k: np.full((T, N), np.nan, dtype=np.float32) for k in ("simple", "pep3", "pap3")}
    for t in range(window, T, refit):
        j = min(T, t + refit)
        Rw = Rv[t - window + 1:t + 1]
        Sw = Rv[t - window:t]
        ok = np.isfinite(Rw).all(0) & np.isfinite(Sw).all(0)
        n = int(ok.sum())
        if n < 20:
            continue
        S_tr = rank_rows(Sw[:, ok])
        Pi = Rw[:, ok].T @ S_tr / window
        Pa, Ps = 0.5 * (Pi - Pi.T), 0.5 * (Pi + Pi.T)
        mu_a, Va = np.linalg.eigh(1j * Pa)
        Lpap = sum(-2.0 * np.imag(np.outer(Va[:, q], Va[:, q].conj())) for q in range(npairs))
        mu_s, Vs = np.linalg.eigh(Ps)
        top = np.argsort(-np.abs(mu_s))[:3]
        Lpep = sum(np.sign(mu_s[k]) * np.outer(Vs[:, k], Vs[:, k]) for k in top)
        Sb = rank_rows_nan(Rv[t:j][:, ok])
        Sb0 = np.nan_to_num(Sb)
        for k, L in (("simple", None), ("pep3", Lpep), ("pap3", Lpap)):
            P = Sb if L is None else Sb0 @ L.T
            blk = np.full((j - t, N), np.nan)
            blk[:, ok] = P
            blk[~np.isfinite(Rv[t:j])] = np.nan
            W[k][t:j] = blk
    return {k: pd.DataFrame(gross2(v.astype(float)), index=Rd.index, columns=Rd.columns) for k, v in W.items()}


# =============================================================================================
# (b3) whitened PCA-K propagator (the strategy of the EP identity)
# =============================================================================================
def pca_basis(Xe: np.ndarray, K: int | None):
    """Demeaned window -> (mu, Wh) with z = (x - mu) @ Wh whitened (top-K PCs, or full C0^{-1/2} if K None)."""
    mu = Xe.mean(0)
    Xc = Xe - mu
    C0 = Xc.T @ Xc / len(Xc)
    ev, V = np.linalg.eigh(C0)
    if K is None:
        ev = np.clip(ev, 1e-12, None)
        return mu, V @ np.diag(ev ** -0.5) @ V.T, Xc @ V          # full whitening (symmetric)
    idx = np.argsort(ev)[::-1][:K]
    P, d = V[:, idx], ev[idx]
    return mu, P / np.sqrt(d), Xc @ P


def lag_matrices(Z: np.ndarray):
    Kh = Z[1:].T @ Z[:-1] / (len(Z) - 1)
    return Kh, 0.5 * (Kh - Kh.T), 0.5 * (Kh + Kh.T)


def pca_rolling(R: pd.DataFrame, window: int = WIN_M, Ks=(10, 20), mats=("anti", "full", "sym"),
                inputs: pd.DataFrame | None = None) -> dict:
    """Rolling whitened PCA-K propagator.  `inputs` (placebo only): replace the predictor x_s by another panel
    (e.g. a circularly shifted copy) in BOTH estimation (K_hat = E[z_{s+1} zin_s']) and trading."""
    Rv = R.values
    Iv = Rv if inputs is None else inputs.reindex(R.index).values
    T, N = Rv.shape
    out = {(K, m): np.full((T, N), np.nan) for K in Ks for m in mats}
    for t in range(window - 1, T):
        Xw = Rv[t - window + 1:t + 1]
        Iw = Iv[t - window + 1:t + 1]
        ok = np.isfinite(Xw).all(0) & np.isfinite(Iw).all(0)
        if ok.sum() < 30:
            continue
        Xe = Xw[:, ok]
        for K in Ks:
            mu, Wh, _ = pca_basis(Xe, K)
            Z = (Xe - mu) @ Wh
            if inputs is None:
                Kh, Ah, Sh = lag_matrices(Z)
                z_now = Z[-1]
            else:
                Zi = (Iw[:, ok] - mu) @ Wh
                Kh = Z[1:].T @ Zi[:-1] / (len(Z) - 1)
                Ah, Sh = 0.5 * (Kh - Kh.T), 0.5 * (Kh + Kh.T)
                z_now = Zi[-1]
            for m in mats:
                M = {"anti": Ah, "full": Kh, "sym": Sh}[m]
                out[(K, m)][t, ok] = Wh @ (M @ z_now)
    return out


# =============================================================================================
# (c) entropy-production identity in factor space
# =============================================================================================
def ep_identity(X: pd.DataFrame, Xtgt: pd.DataFrame, ppy: int, K: int | None, years=range(1973, 2017)) -> pd.DataFrame:
    """For each estimation window [Y-10, Y): cross-fitted EP of the (PCA-K) panel; antisymmetric / full
    strategies w = Wh M Wh'(x - mu) with M = A_hat (K_hat) applied unchanged over the next window [Y, Y+10)
    (realised on Xtgt, e.g. weekly returns excluding the first trading day)."""
    rows = []
    for Y in years:
        est = X.loc[f"{Y - 10}-01-01":f"{Y - 1}-12-31"]
        ok = est.notna().all(0).values
        Xe = est.values[:, ok]
        T = len(Xe)
        mu, Wh, Ypc = pca_basis(Xe, K)
        ep = diagrams.gaussian_entropy_production(Ypc if K is not None else Xe, lag=1, crossfit=True)
        Z = (Xe - mu) @ Wh
        Kh, Ah, Sh = lag_matrices(Z)
        r_in_a = np.einsum("ti,ij,tj->t", Z[1:], Ah, Z[:-1])
        r_in_k = np.einsum("ti,ij,tj->t", Z[1:], Kh, Z[:-1])
        # next window: signals = last estimation row + next-window rows (but the last), targets = next rows
        nxt = X.loc[f"{Y}-01-01":f"{Y + 9}-12-31"]
        tgt = Xtgt.reindex(nxt.index).values[:, ok]
        sig = np.vstack([Xe[-1:], nxt.values[:-1, ok]])
        sig = np.where(np.isfinite(sig), sig, mu)            # (rare) missing factor -> neutral
        tgt = np.nan_to_num(tgt)
        zs = (sig - mu) @ Wh
        w_a = zs @ Ah.T @ Wh.T                                # rows: (Wh A z_t)'
        w_k = zs @ Kh.T @ Wh.T
        r_a = (w_a * tgt).sum(1)
        r_k = (w_k * tgt).sum(1)
        a2 = ep["anti_fro2_xfit"]
        s2 = ep["sym_fro2_xfit"]
        Kd = Z.shape[1]
        h = T // 2
        rows.append({"Y": Y, "N": int(ok.sum()), "K": Kd, "T": T, "kl_plugin": ep["kl_plugin"],
                     "gauss_ratio_anti": float(np.std(r_in_a) / np.linalg.norm(Ah)),     # =1 for Gaussian iid z
                     "kurt_z": float(pd.DataFrame(Z).kurt().mean()),
                     "anti_fro2_plugin": ep["anti_fro2"], "anti_fro2_xfit": a2, "sym_fro2_xfit": s2,
                     "xfit_null_sd": float(np.sqrt(Kd * (Kd - 1) / 2) / h),
                     "pred_sr_anti_ep": float(np.sqrt(max(a2, 0)) * np.sqrt(ppy)),            # sqrt(EP/2)
                     "pred_sr_anti_plugin": float(np.sqrt(max(ep["kl_plugin"], 0) / 2) * np.sqrt(ppy)),
                     "pred_sr_anti_oos": float(max(a2, 0) / np.linalg.norm(Ah) * np.sqrt(ppy)),   # ||A||^2/||A_hat||
                     "pred_sr_full_ep": float(np.sqrt(max(a2 + s2, 0)) * np.sqrt(ppy)),
                     "pred_sr_full_oos": float(max(a2 + s2, 0) / np.linalg.norm(Kh) * np.sqrt(ppy)),
                     "insample_sr_anti": sharpe(pd.Series(r_in_a), ppy),
                     "insample_sr_full": sharpe(pd.Series(r_in_k), ppy),
                     "plugin_normA_ann": float(np.linalg.norm(Ah) * np.sqrt(ppy)),
                     "next_sr_anti": sharpe(pd.Series(r_a), ppy), "next_sr_full": sharpe(pd.Series(r_k), ppy),
                     "next_n": int(len(r_a))})
    return pd.DataFrame(rows).set_index("Y")


def ep_sim(K: int, T: int, ppy: int, nsim: int = 300, A_norm: float = 0.0, seed: int = SEED) -> dict:
    """Gaussian calibration of the window statistics.  z_t = K z_{t-1} + e_t with a FIXED antisymmetric
    K = A (||A||_F = A_norm per period; A_norm = 0 -> iid null), stationary cov ~ I.  Same estimators as
    ep_identity (in-window EP / in-sample strategy; A_hat applied unchanged in an independent next window).
    Shows (i) the null level of sqrt(EP/2) after flooring, (ii) that Gaussian data give gauss_ratio ~ 1, and
    (iii) the cross-window correlation of predicted vs realised Sharpe when the true A does NOT vary (-> ~0)."""
    rng = np.random.default_rng(seed + 31 * K + T)
    A = rng.standard_normal((K, K))
    A = 0.5 * (A - A.T)
    A = A / np.linalg.norm(A) * A_norm if A_norm > 0 else np.zeros((K, K))
    L = np.linalg.cholesky(np.eye(K) - A @ A.T)
    rows = []
    for _ in range(nsim):
        e = rng.standard_normal((2 * T + 50, K)) @ L.T
        z = np.zeros_like(e)
        for t in range(1, len(e)):
            z[t] = A @ z[t - 1] + e[t]
        z = z[50:]
        Xe, Xn = z[:T], z[T:]
        ep = diagrams.gaussian_entropy_production(Xe, lag=1, crossfit=True)
        mu, Wh, _ = pca_basis(Xe, None)
        Zi = (Xe - mu) @ Wh
        Kh, Ah, _ = lag_matrices(Zi)
        r_in = np.einsum("ti,ij,tj->t", Zi[1:], Ah, Zi[:-1])
        zs = (np.vstack([Xe[-1:], Xn[:-1]]) - mu) @ Wh
        r_n = ((zs @ Ah.T @ Wh.T) * Xn).sum(1)
        a2 = ep["anti_fro2_xfit"]
        rows.append({"pred_ep": np.sqrt(max(a2, 0)) * np.sqrt(ppy), "pred_oos": max(a2, 0) / np.linalg.norm(Ah) * np.sqrt(ppy),
                     "next": sharpe(pd.Series(r_n), ppy), "gauss_ratio": np.std(r_in) / np.linalg.norm(Ah),
                     "insample_over_plugin": sharpe(pd.Series(r_in), ppy) / (np.linalg.norm(Ah) * np.sqrt(ppy)), "xfit": a2})
    df = pd.DataFrame(rows)
    return {"K": K, "T": T, "true_sr_anti_ann": float(A_norm * np.sqrt(ppy)), "nsim": nsim,
            "mean_pred_sr_anti_ep": float(df.pred_ep.mean()), "mean_pred_sr_anti_oos": float(df.pred_oos.mean()),
            "mean_next_sr": float(df.next.mean()), "sd_next_sr": float(df.next.std()),
            "corr_pred_ep_next": float(df.pred_ep.corr(df.next)), "mean_gauss_ratio": float(df.gauss_ratio.mean()),
            "mean_insample_over_plugin": float(df.insample_over_plugin.mean()), "sd_xfit": float(df.xfit.std())}


def corr_summary(df: pd.DataFrame, pred: str, real: str) -> dict:
    x = df[[pred, real]].dropna()
    nonov = x.loc[[y for y in (1973, 1983, 1993, 2003, 2013) if y in x.index]]
    return {"pearson": float(x[pred].corr(x[real])), "spearman": float(x[pred].corr(x[real], method="spearman")),
            "n_windows": int(len(x)), "pearson_nonoverlap": float(nonov[pred].corr(nonov[real])) if len(nonov) > 2 else np.nan,
            "n_nonoverlap": int(len(nonov)), "mean_pred": float(x[pred].mean()), "mean_real": float(x[real].mean())}


# =============================================================================================
# stages
# =============================================================================================
STATE: dict = {}


def stage_base():
    R = load_m()
    STATE["R"] = R
    W = build_baselines(R)
    res, prs = {}, {}
    for k, w in W.items():
        prs[k], res[k] = evaluate(w, R)
        log(f"  {k:7s} val {short(res[k].get('val'))} | post19 SR={res[k].get('post2019', {}).get('sharpe', np.nan):.2f}")
    STATE["base_W"], STATE["base_res"], STATE["base_pr"] = W, res, prs


def stage_prop():
    R = STATE["R"]
    allW = run_propagator_m(R)
    count("prop_m", len(allW))
    # equivalence check of the fast multi-lam engine against the library (monthly, one config)
    F_lib = diagrams.rolling_propagator_forecast(R, window=WIN_M, refit=1, lam=10.0, part="anti", min_obs=100)
    F_fast = propagator_multi(R, WIN_M, 1, [10.0], ["anti"], min_obs=100)[(10.0, "anti")]
    STATE["engine_check_maxabs"] = float(np.nanmax(np.abs(F_lib.values - F_fast)))
    log(f"  engine check max|F_lib - F_fast| = {STATE['engine_check_maxabs']:.2e}")
    grid, prs = {}, {}
    for (lam, part), W in allW.items():
        pr = core.portfolio_returns(W, R)
        prs[(lam, part)] = pr
        grid[f"{part}_lam{lam:g}"] = {"lam": lam, "part": part, "design_sr": sharpe(pr.loc[DESIGN[0]:DESIGN[1]], 12),
                                      "val_sr": sharpe(pr.loc["2000":"2025"], 12), "recent_sr": sharpe(pr.loc["2015":"2025"], 12),
                                      "post19_sr": sharpe(pr.loc["2020":"2025"], 12)}
    sel = {}
    for part in PARTS:
        best = max(LAMS, key=lambda l: grid[f"{part}_lam{l:g}"]["design_sr"])
        sel[part] = best
        log(f"  prop {part:7s}: design-selected lam={best:g} " +
            " ".join(f"[{l:g}: d={grid[f'{part}_lam{l:g}']['design_sr']:.2f} v={grid[f'{part}_lam{l:g}']['val_sr']:.2f}]" for l in LAMS))
    res, W_sel, pr_sel = {}, {}, {}
    for part, lam in sel.items():
        name = f"PROP_{part}"
        W_sel[name] = allW[(lam, part)]
        pr_sel[name], res[name] = evaluate(W_sel[name], R)
        res[name]["lam"] = lam
        log(f"  {name:13s} val {short(res[name].get('val'))} | post19 SR={res[name].get('post2019', {}).get('sharpe', np.nan):.2f}")
    STATE.update(prop_grid=grid, prop_sel=sel, prop_W=W_sel, prop_res=res, prop_pr=pr_sel)


def stage_kmp():
    R = STATE["R"]
    cached = cache_load("kmp_m")
    if cached is None:
        sig1 = R
        sig12 = trailing(R, 12)
        W1, D1 = kmp_engine(R, sig1, clean=True)
        log("  KMP 1m done")
        W12, D12 = kmp_engine(R, sig12, clean=True)
        log("  KMP 12m done")
        Wvs, Dvs = kmp_engine(R, sig1, vol_scale=True, keys=("pap3",))
        log("  KMP 1m vol-scaled done")
        cached = {"W1": W1, "D1": D1, "W12": W12, "D12": D12, "Wvs": Wvs, "Dvs": Dvs}
        cache_save(cached, "kmp_m")
    Wk = {}
    for k in ("simple", "pep3", "pap1", "pap3", "pap3c"):
        Wk[f"KMP1_{k}"] = cached["W1"][k]
        Wk[f"KMP12_{k}"] = cached["W12"][k]
    Wk["KMP1_pap3_vs"] = cached["Wvs"]["pap3"]
    count("kmp_m", len(Wk))
    res, prs = {}, {}
    for k, W in Wk.items():
        prs[k], res[k] = evaluate(W, R)
        log(f"  {k:14s} val {short(res[k].get('val'))} | post19 SR={res[k].get('post2019', {}).get('sharpe', np.nan):.2f}")
    # descriptive: eigenvalues vs null, antisymmetric share of Pi
    D1 = cached["D1"]
    dsum = {}
    for lab, (a, b) in PERIODS.items():
        x = D1.loc[a:b]
        if len(x):
            dsum[lab] = {"mean_lam1_over_thr1": float((x["lam1"] / x["thr1"]).mean()),
                         "frac_lam1_sig": float((x["lam1"] > x["thr1"]).mean()),
                         "mean_n_sig": float(x["n_sig"].mean()),
                         "anti_share": float(x["anti_share"].mean()), "anti_share_null": float(x["anti_share_null"].mean()),
                         "pap3_insample_mean_ann": float(x["pap3_insample_mean"].mean() * 12)}
    STATE.update(kmp_W=Wk, kmp_res=res, kmp_pr=prs, kmp_diag=dsum, kmp_D1=D1, kmp_D12=cached["D12"])
    log("  KMP diag (1m): " + "; ".join(f"{k}: lam1/thr={v['mean_lam1_over_thr1']:.2f} sig={v['frac_lam1_sig']:.2f} "
                                         f"anti_share={v['anti_share']:.3f} (null {v['anti_share_null']:.3f})" for k, v in dsum.items()))


def stage_pca():
    R = STATE["R"]
    cached = cache_load("pca_m")
    if cached is None:
        cached = pca_rolling(R)
        cache_save(cached, "pca_m")
    res, prs, Wd, Wlin = {}, {}, {}, {}
    for (K, m), Wv in cached.items():
        name = f"PCA{K}_{m}"
        Wd[name] = pd.DataFrame(gross2(Wv), index=R.index, columns=R.columns)
        Wlin[name] = pd.DataFrame(Wv, index=R.index, columns=R.columns)
        prs[name], res[name] = evaluate(Wd[name], R)
        log(f"  {name:12s} val {short(res[name].get('val'))} | post19 SR={res[name].get('post2019', {}).get('sharpe', np.nan):.2f}")
    count("pca_m", len(Wd))
    # POST-HOC turnover-reduction variants (added after seeing that PCA10_anti survives a 5-day lag):
    # 3-month moving average of the linear positions, then gross-normalised.  Counted as variants; flagged.
    for base in ("PCA10_anti", "PCA10_full"):
        name = f"{base}_ma3"
        Wd[name] = pd.DataFrame(gross2(Wlin[base].rolling(3, min_periods=3).mean().values), index=R.index, columns=R.columns)
        prs[name], res[name] = evaluate(Wd[name], R)
        res[name]["post_hoc"] = True
        log(f"  {name:16s} val {short(res[name].get('val'))} | design SR={res[name].get('design', {}).get('sharpe', np.nan):.2f} "
            f"post19 SR={res[name].get('post2019', {}).get('sharpe', np.nan):.2f}")
    count("pca_m_posthoc", 2)
    # linear (un-normalised) version of the antisymmetric strategy, used by the identity test
    lin = {name: core.portfolio_returns(W, R) for name, W in Wlin.items()}
    STATE.update(pca_W=Wd, pca_res=res, pca_pr=prs, pca_lin_pr=lin)


def stage_ep():
    R = STATE["R"]
    Rd = load_d()
    Xw = core.compound(Rd, "W-FRI")
    Xw1 = compound_skip_first(Rd, "W-FRI", 1).reindex(Xw.index)
    th = core.load("jkp_themes_m").astype("float64")
    th.index = pd.DatetimeIndex(th.index)
    cfgs = {"m_K10": (R, R, 12, 10), "m_K20": (R, R, 12, 20), "w_K10": (Xw, Xw1, 52, 10), "w_K20": (Xw, Xw1, 52, 20),
            "w_K10_skip0": (Xw, Xw, 52, 10), "themes_m": (th, th, 12, None)}
    out, tabs = {}, {}
    for lab, (X, Xt, ppy, K) in cfgs.items():
        df = ep_identity(X, Xt, ppy, K)
        if lab.startswith("m_K"):
            # also: realised next-window Sharpe of the ROLLING (monthly refit) PCA-K antisymmetric strategy
            lin = STATE["pca_lin_pr"][f"PCA{K}_anti"]
            df["next_sr_anti_rolling"] = [sharpe(lin.loc[f"{Y}-01-01":f"{Y + 9}-12-31"], 12) for Y in df.index]
        tabs[lab] = df
        o = {"anti_ep_vs_next": corr_summary(df, "pred_sr_anti_ep", "next_sr_anti"),
             "anti_oos_vs_next": corr_summary(df, "pred_sr_anti_oos", "next_sr_anti"),
             "full_ep_vs_next": corr_summary(df, "pred_sr_full_ep", "next_sr_full"),
             "full_oos_vs_next": corr_summary(df, "pred_sr_full_oos", "next_sr_full"),
             "insample_vs_plugin": corr_summary(df, "plugin_normA_ann", "insample_sr_anti"),
             "mean_xfit_z": float((df["anti_fro2_xfit"] / df["xfit_null_sd"]).mean()),
             "frac_xfit_z_gt2": float(((df["anti_fro2_xfit"] / df["xfit_null_sd"]) > 2).mean()),
             "mean_gauss_ratio_anti": float(df["gauss_ratio_anti"].mean()),
             "mean_insample_over_plugin": float((df["insample_sr_anti"] / df["plugin_normA_ann"]).mean()),
             "mean_kurt_z": float(df["kurt_z"].mean())}
        # Gaussian calibration at the same (K, T): iid null, and a stationary model with a FIXED true A whose
        # ||A||_F^2 equals the across-window mean of the (unbiased) cross-fitted estimate
        Kd, Td = int(df["K"].iloc[0]), int(df["T"].median())
        a_true = float(np.sqrt(max(df["anti_fro2_xfit"].mean(), 0.0)))
        o["stationary_true_sr_anti_ann"] = a_true * np.sqrt(ppy)
        o["gauss_sim_null"] = ep_sim(Kd, Td, ppy, A_norm=0.0)
        o["gauss_sim_fixedA"] = ep_sim(Kd, Td, ppy, A_norm=a_true)
        if "next_sr_anti_rolling" in df:
            o["anti_ep_vs_next_rolling"] = corr_summary(df, "pred_sr_anti_ep", "next_sr_anti_rolling")
            o["anti_oos_vs_next_rolling"] = corr_summary(df, "pred_sr_anti_oos", "next_sr_anti_rolling")
        out[lab] = o
        c = o["anti_ep_vs_next"]
        g0, g1 = o["gauss_sim_null"], o["gauss_sim_fixedA"]
        log(f"  EP {lab:12s}: corr(sqrt(EP/2), next SR_anti) = {c['pearson']:.2f} (spearman {c['spearman']:.2f}, "
            f"non-overlap {c['pearson_nonoverlap']:.2f}); mean pred {c['mean_pred']:.2f} vs mean realised {c['mean_real']:.2f}; "
            f"OOS-pred mean {o['anti_oos_vs_next']['mean_pred']:.2f}; xfit z mean {o['mean_xfit_z']:.2f}; "
            f"gauss_ratio {o['mean_gauss_ratio_anti']:.2f} (sim {g0['mean_gauss_ratio']:.2f}), kurt {o['mean_kurt_z']:.1f}")
        log(f"      Gaussian null: mean sqrt(EP/2)={g0['mean_pred_sr_anti_ep']:.2f}, OOS-pred={g0['mean_pred_sr_anti_oos']:.2f}, "
            f"next={g0['mean_next_sr']:.2f}+-{g0['sd_next_sr']:.2f} | stationary fixed A (SR*={o['stationary_true_sr_anti_ann']:.2f}): "
            f"sqrt(EP/2)={g1['mean_pred_sr_anti_ep']:.2f}, OOS-pred={g1['mean_pred_sr_anti_oos']:.2f}, next={g1['mean_next_sr']:.2f}, "
            f"corr(pred,next)={g1['corr_pred_ep_next']:.2f}")
    STATE.update(ep_summary=out, ep_tabs=tabs)


def stage_daily():
    Rd = load_d().loc["1957-01-01":]
    cached = cache_load("daily")
    if cached is None:
        parts_d = ["full", "sym", "anti", "diag"]
        outs = propagator_multi(Rd, WIN_D, REFIT_D, LAMS, parts_d, min_obs=1000)
        log("  daily propagator forecasts done")
        prs, tos, Wkeep = {}, {}, {}
        for key, F in outs.items():
            W = core.cs_rank_weights(pd.DataFrame(F.astype(float), index=Rd.index, columns=Rd.columns))
            prs[(key, 1)] = core.portfolio_returns(W, Rd, skip=1)
            prs[(key, 0)] = core.portfolio_returns(W, Rd, skip=0)
            tos[key] = core.turnover(W)
        del outs
        log("  daily propagator portfolios done")
        Wk = kmp_daily(Rd)
        log("  daily KMP done")
        Wb = {"TSFM1d": ts_sign_weights(Rd), "CSFM1d": core.cs_rank_weights(Rd)}
        for k, W in list(Wk.items()) + list(Wb.items()):
            name = k if k.endswith("1d") else f"KMPd_{k}"
            prs[(name, 1)] = core.portfolio_returns(W, Rd, skip=1)
            prs[(name, 0)] = core.portfolio_returns(W, Rd, skip=0)
            tos[name] = core.turnover(W)
        cached = {"prs": prs, "tos": tos}
        cache_save(cached, "daily")
    prs, tos = cached["prs"], cached["tos"]
    count("daily", len(tos))
    # design selection of lam per part (daily skip=1 Sharpe, realised 1963-1999)
    sel = {}
    for part in ["full", "sym", "anti", "diag"]:
        sel[part] = max(LAMS, key=lambda l: sharpe(prs[((l, part), 1)].loc[DESIGN[0]:DESIGN[1]], 252))
    names = {f"DPROP_{p}": (sel[p], p) for p in sel}
    names.update({k: k for k in ("KMPd_simple", "KMPd_pep3", "KMPd_pap3", "TSFM1d", "CSFM1d")})
    Rd_idx = Rd.index
    res, prm = {}, {}
    for name, key in names.items():
        out = {}
        for skip in (1, 0):
            pr = prs[(key, skip)]
            to = tos[key]
            real = pd.Series(Rd_idx, index=Rd_idx).shift(-(1 + skip))
            to_r = pd.Series(to.values, index=pd.DatetimeIndex(real.values))
            to_r = to_r[to_r.index.notna()].reindex(pr.index).fillna(0.0)
            pm = (1 + pr).resample("ME").prod(min_count=1) - 1
            pm = pm[pr.resample("ME").count() > 0]
            netm = (1 + (pr - COST_BP * 1e-4 * to_r)).resample("ME").prod(min_count=1) - 1
            netm = netm.reindex(pm.index)
            o = {}
            for lab, (a, b) in PERIODS.items():
                x = pm.loc[a:b]
                if len(x) < 24:
                    continue
                d = core.perf(x, "m")
                xd = pr.loc[a:b]
                d["daily_sharpe"] = sharpe(xd, 252)
                d["daily_ff"] = core.factor_alpha(xd, "d") if skip == 1 else None
                d["turnover_per_day"] = float(to_r.loc[a:b].mean())
                d["breakeven_bps"] = float(xd.mean() / to_r.loc[a:b].mean() * 1e4)
                d["net_sharpe"] = sharpe(netm.loc[a:b], 12)
                o[lab] = d
            out[f"skip{skip}"] = o
            if skip == 1:
                prm[name] = pm
        out["design_lam"] = key[0] if isinstance(key, tuple) else None
        # incremental alpha of the monthly-aggregated skip=1 returns over monthly factor momentum + EWF + FF7
        base = pd.concat({k: STATE["base_pr"][k] for k in BASE_FM + ["EWF"]}, axis=1)
        out["incr_val"] = incr_alpha(prm[name], base, "m", *PERIODS["val"])
        out["incr_full"] = incr_alpha(prm[name], base, "m", *PERIODS["full"])
        res[name] = out
        v1, v0 = out["skip1"].get("val", {}), out["skip0"].get("val", {})
        log(f"  {name:12s} skip1 val {short(v1)} BE={v1.get('breakeven_bps', np.nan):.2f}bp/day-TO | skip0 val SR={v0.get('sharpe', np.nan):.2f} "
            f"| design skip1 SR={out['skip1'].get('design', {}).get('sharpe', np.nan):.2f}")
    STATE.update(daily_res=res, daily_prm=prm, daily_sel=sel)


def main_strategies() -> dict:
    W = {}
    for k in ("TSFM12", "TSFM1", "CSFM12", "CSFM1", "FREV"):
        W[k] = STATE["base_W"][k]
    W.update(STATE["prop_W"])
    for k in ("KMP1_simple", "KMP1_pep3", "KMP1_pap1", "KMP1_pap3", "KMP1_pap3c", "KMP12_pap3", "KMP12_pep3", "KMP1_pap3_vs"):
        W[k] = STATE["kmp_W"][k]
    for k in ("PCA10_anti", "PCA20_anti", "PCA10_full", "PCA20_full", "PCA10_anti_ma3", "PCA10_full_ma3"):
        W[k] = STATE["pca_W"][k]
    return W


def stage_robust():
    """(i) 1-day implementation lag for monthly strategies; (ii) incremental alpha over factor momentum + 7 factors."""
    R = STATE["R"]
    Rd = load_d()
    tgt0 = core.compound(Rd, "ME").reindex(R.index)              # full month, compounded daily
    tgt1 = compound_skip_first(Rd, "ME", 1).reindex(R.index)     # excluding the first trading day
    tgt5 = compound_skip_first(Rd, "ME", 5).reindex(R.index)     # excluding the first week
    # first 5 trading days only: (1+d0) = (1+f5)(1+d5)
    tgtf5 = ((1 + tgt0) / (1 + tgt5) - 1).where(tgt0.notna() & tgt5.notna())
    W = main_strategies()
    prs = {}
    for src in ("base_pr", "prop_pr", "kmp_pr", "pca_pr"):
        prs.update(STATE[src])
    lagres = {}
    for k, w in W.items():
        o = {}
        for lab, tg in (("d0", tgt0), ("d1", tgt1), ("d5", tgt5), ("f5", tgtf5)):
            pr = core.portfolio_returns(w, tg)
            o[lab] = {p: sharpe(pr.loc[a:b], 12) for p, (a, b) in PERIODS.items()}
            o[lab + "_mean_ann"] = {p: float(pr.loc[a:b].mean() * 12) for p, (a, b) in PERIODS.items()}
            if lab == "d1":
                o["d1_val_alpha"] = core.factor_alpha(pr.loc[PERIODS["val"][0]:PERIODS["val"][1]], "m")
                o["d1_post2019"] = core.perf(pr.loc[PERIODS["post2019"][0]:PERIODS["post2019"][1]], "m", alpha=False)
        # persistence: the same weights earning month t+2 (one full month of implementation lag)
        pr2 = core.portfolio_returns(w, R, skip=1)
        o["m2"] = {p: sharpe(pr2.loc[a:b], 12) for p, (a, b) in PERIODS.items()}
        lagres[k] = o
        log(f"  lag {k:15s} val SR: file={STATE_res(k).get('val', {}).get('sharpe', np.nan):.2f} d0={o['d0']['val']:.2f} "
            f"d1={o['d1']['val']:.2f} d5={o['d5']['val']:.2f} first5={o['f5']['val']:.2f} m+2={o['m2']['val']:.2f} | "
            f"full d0={o['d0']['full']:.2f} d1={o['d1']['full']:.2f} m+2={o['m2']['full']:.2f}")
    # incremental alpha: over factor momentum (TSFM12, TSFM1, CSFM12, CSFM1) + the passive factor-zoo premium (EWF)
    # + FF7.  Baselines that are near-duplicates of the tested strategy (|corr| > 0.95, e.g. KMP1_simple = CSFM1,
    # TSFM1 ~ CSFM1) are dropped to avoid a degenerate regression.
    base = pd.concat({k: prs[k] for k in BASE_FM + ["EWF"]}, axis=1)
    prs["EWF"] = STATE["base_pr"]["EWF"]
    incr = {}
    for k in W:
        c = pd.concat([prs[k].rename("y"), base], axis=1, join="inner").corr()["y"].drop("y")
        drop = [b for b in base.columns if b == k or abs(c[b]) > 0.95]
        bk = base.drop(columns=drop)
        incr[k] = {lab: {"over_fm_ewf_ff7": incr_alpha(prs[k], bk, "m", *PERIODS[lab]),
                         "over_ff7": core.factor_alpha(prs[k].loc[PERIODS[lab][0]:PERIODS[lab][1]], "m"),
                         "over_fm_ewf_only": incr_alpha(prs[k], bk, "m", *PERIODS[lab], with_fac=False),
                         "dropped_near_duplicates": drop}
                   for lab in ("full", "val", "recent", "post2019")}
        v = incr[k]["val"]
        log(f"  incr {k:15s} val: a_ff7 t={v['over_ff7']['alpha_t']:.2f} | a_fm+ewf+ff7={v['over_fm_ewf_ff7']['alpha_ann'] * 100:.2f}% "
            f"t={v['over_fm_ewf_ff7']['alpha_t']:.2f} | full t={incr[k]['full']['over_fm_ewf_ff7']['alpha_t']:.2f} (dropped {drop})")
    # pairwise correlations of main strategies (validation)
    M = pd.concat({k: prs[k] for k in W}, axis=1).loc["2000":"2025"]
    STATE.update(lag_res=lagres, incr=incr, corr_val=M.corr().round(2))


def STATE_res(k):
    for src in ("base_res", "prop_res", "kmp_res", "pca_res"):
        if k in STATE.get(src, {}):
            return STATE[src][k]
    return {}


def stage_placebo(B: int = 16):
    """Circular shift of the SIGNAL panel relative to returns (shift k months, |k| in [24, T-24], k mod 12 not in
    {11, 0, 1} to avoid annual seasonality), applied consistently in estimation and trading."""
    R = STATE["R"]
    cached = cache_load(f"placebo_B{B}")
    if cached is None:
        rng = np.random.default_rng(SEED + 7)
        T = len(R)
        ks = []
        while len(ks) < B:
            k = int(rng.integers(24, T - 24))
            if k % 12 not in (11, 0, 1):
                ks.append(k)
        lam_full = STATE["prop_sel"]["full"]
        lam_anti = STATE["prop_sel"]["anti"]
        rows = []
        for k in ks:
            Wd, _ = kmp_engine(R, R, sig_shift=k, keys=("pap3",))
            pr = core.portfolio_returns(Wd["pap3"], R)
            Xs = pd.DataFrame(np.roll(R.values, k, axis=0), index=R.index, columns=R.columns)
            F = propagator_multi(R, WIN_M, 1, sorted({lam_full, lam_anti}), ["full", "anti"], min_obs=100, inputs=Xs)
            prf = core.portfolio_returns(core.cs_rank_weights(pd.DataFrame(F[(lam_full, "full")].astype(float), index=R.index,
                                                                           columns=R.columns)), R)
            pra = core.portfolio_returns(core.cs_rank_weights(pd.DataFrame(F[(lam_anti, "anti")].astype(float), index=R.index,
                                                                           columns=R.columns)), R)
            row = {"k": k}
            for lab in ("full", "val", "design"):
                a, b = PERIODS[lab]
                row[f"pap3_{lab}"] = sharpe(pr.loc[a:b], 12)
                row[f"propfull_{lab}"] = sharpe(prf.loc[a:b], 12)
                row[f"propanti_{lab}"] = sharpe(pra.loc[a:b], 12)
            rows.append(row)
            log(f"  placebo k={k}: PAP3 full SR={row['pap3_full']:.2f} val={row['pap3_val']:.2f} | prop full {row['propfull_full']:.2f} "
                f"anti {row['propanti_full']:.2f}")
        cached = pd.DataFrame(rows)
        cache_save(cached, f"placebo_B{B}")
    df = cached
    # same shifts for the whitened PCA-10 antisymmetric strategy (best candidate of the run)
    pc = cache_load(f"placebo_pca_B{B}")
    if pc is None:
        rows = []
        for k in df["k"].astype(int):
            Xs = pd.DataFrame(np.roll(R.values, k, axis=0), index=R.index, columns=R.columns)
            Wv = pca_rolling(R, Ks=(10,), mats=("anti",), inputs=Xs)[(10, "anti")]
            pr = core.portfolio_returns(pd.DataFrame(gross2(Wv), index=R.index, columns=R.columns), R)
            rows.append({"k": k, **{f"pca10anti_{lab}": sharpe(pr.loc[PERIODS[lab][0]:PERIODS[lab][1]], 12)
                                    for lab in ("full", "val", "design")}})
            log(f"  placebo k={k}: PCA10_anti full SR={rows[-1]['pca10anti_full']:.2f} val={rows[-1]['pca10anti_val']:.2f}")
        pc = pd.DataFrame(rows)
        cache_save(pc, f"placebo_pca_B{B}")
    df = df.merge(pc, on="k")
    real = {"pap3": STATE["kmp_res"]["KMP1_pap3"], "propfull": STATE["prop_res"]["PROP_full"],
            "propanti": STATE["prop_res"]["PROP_anti"], "pca10anti": STATE["pca_res"]["PCA10_anti"]}
    summ = {}
    for s, rres in real.items():
        summ[s] = {}
        for lab in ("full", "val", "design"):
            x = df[f"{s}_{lab}"]
            rv = rres.get(lab, {}).get("sharpe", np.nan)
            summ[s][lab] = {"placebo_mean": float(x.mean()), "placebo_sd": float(x.std()), "placebo_max": float(x.max()),
                            "real": rv, "frac_placebo_ge_real": float((x >= rv).mean())}
    log("  placebo: " + "; ".join(f"{s}: real full {v['full']['real']:.2f} vs placebo {v['full']['placebo_mean']:.2f}+-{v['full']['placebo_sd']:.2f}"
                                    for s, v in summ.items()))
    STATE.update(placebo=summ, placebo_draws=df.to_dict(orient="list"))


# =============================================================================================
# report
# =============================================================================================
def figures():
    W = main_strategies()
    prs = {}
    for src in ("base_pr", "prop_pr", "kmp_pr", "pca_pr"):
        prs.update(STATE[src])
    show = ["TSFM12", "CSFM1", "PROP_full", "PROP_sym", "PROP_anti", "KMP1_pap3", "KMP1_pep3", "KMP12_pap3", "PCA10_anti"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, (a, b) in zip(axes, (("1963", "2025"), ("2000", "2025"))):
        for k in show:
            x = prs[k].loc[a:b]
            x = x / x.std() * (0.10 / np.sqrt(12))
            ax.plot(np.log((1 + x).cumprod()), label=k, lw=1.2)
        if "DPROP_full" in STATE.get("daily_prm", {}):
            x = STATE["daily_prm"]["DPROP_full"].loc[a:b]
            x = x / x.std() * (0.10 / np.sqrt(12))
            ax.plot(np.log((1 + x).cumprod()), label="DPROP_full (skip1)", lw=1.2, ls="--")
        ax.axvline(pd.Timestamp("2020-01-01"), color="k", lw=0.8, ls=":")
        ax.set_title(f"JKP factor-space strategies {a}-{b} (scaled to 10% vol), log cum")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_R1_cumret.png", dpi=110)
    plt.close(fig)

    tabs = STATE["ep_tabs"]
    labs = ["m_K10", "m_K20", "w_K10", "w_K20", "themes_m"]
    fig, axes = plt.subplots(2, len(labs), figsize=(4.2 * len(labs), 8))
    for j, lab in enumerate(labs):
        df = tabs[lab]
        ax = axes[0, j]
        ax.plot(df.index, df["pred_sr_anti_ep"], "o-", ms=3, label="sqrt(EP/2) (xfit, window k)")
        ax.plot(df.index, df["pred_sr_anti_oos"], "s-", ms=3, label="||A||^2/||A_hat|| (noise-corr.)")
        ax.plot(df.index, df["next_sr_anti"], "^-", ms=3, label="realised SR_anti window k+1")
        if "next_sr_anti_rolling" in df:
            ax.plot(df.index, df["next_sr_anti_rolling"], "v-", ms=3, label="realised, rolling refit")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(f"{lab}: annualised Sharpe")
        ax.set_xlabel("start of next window Y")
        ax.grid(alpha=0.3)
        if j == 0:
            ax.legend(fontsize=7)
        ax = axes[1, j]
        ax.scatter(df["pred_sr_anti_ep"], df["next_sr_anti"], s=12, c=df.index, cmap="viridis")
        c = STATE["ep_summary"][lab]["anti_ep_vs_next"]
        ax.set_title(f"corr={c['pearson']:.2f} (non-overlap {c['pearson_nonoverlap']:.2f})")
        ax.set_xlabel("sqrt(EP/2), window k (ann.)")
        ax.set_ylabel("realised SR_anti, window k+1")
        lim = [min(df[["pred_sr_anti_ep", "next_sr_anti"]].min().min(), 0) - 0.1,
               df[["pred_sr_anti_ep", "next_sr_anti"]].max().max() + 0.1]
        ax.plot(lim, lim, "k:", lw=0.8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_R1_ep_identity.png", dpi=110)
    plt.close(fig)

    lag = STATE["lag_res"]
    names = ["TSFM12", "TSFM1", "CSFM1", "PROP_full", "PROP_anti", "KMP1_pap3", "KMP12_pap3", "PCA10_anti", "PCA10_full"]
    tg = [("file", None), ("d0", "d0"), ("d1", "d1"), ("d5", "d5"), ("first5", "f5"), ("month t+2", "m2")]
    fig, ax = plt.subplots(figsize=(14, 4.8))
    wbar = 0.13
    for j, (lab, key) in enumerate(tg):
        vals = [STATE_res(n).get("val", {}).get("sharpe", np.nan) if key is None else lag[n][key]["val"] for n in names]
        ax.bar(np.arange(len(names)) + (j - 2.5) * wbar, vals, wbar, label=lab)
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=20, fontsize=8)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("Sharpe 2000-2025")
    ax.set_title("Implementation-lag profile (d0 = month compounded from daily, d1/d5 = skip first 1/5 days, "
                 "first5 = first 5 days only, t+2 = one-month lag)")
    ax.legend(fontsize=8, ncol=6)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_R1_lag_profile.png", dpi=110)
    plt.close(fig)

    D1 = STATE["kmp_D1"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    axes[0].plot(D1.index, D1["lam1"] * 12 * 2, label="2*lambda_1 (in-sample PAP1 mean, ann.)")
    axes[0].plot(D1.index, D1["thr1"] * 12 * 2, label="circular-shift null 95% of 2*lambda_1")
    axes[0].legend(fontsize=8)
    axes[0].set_title("KMP (1m signal): leading antisymmetric eigenvalue vs null")
    axes[1].plot(D1.index, D1["anti_share"].rolling(12).mean(), label="||Pi_a||^2/||Pi||^2")
    axes[1].plot(D1.index, D1["anti_share_null"].rolling(12).mean(), label="null")
    axes[1].legend(fontsize=8)
    axes[1].set_title("broken detailed balance share of the prediction matrix")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_R1_kmp_eigen.png", dpi=110)
    plt.close(fig)


def stage_report():
    figures()
    allres = {}
    for src in ("base_res", "prop_res", "kmp_res", "pca_res"):
        allres.update(STATE[src])
    prs = {}
    for src in ("base_pr", "prop_pr", "kmp_pr", "pca_pr"):
        prs.update(STATE[src])
    retm = pd.concat(prs, axis=1)
    for k, v in STATE["daily_prm"].items():
        retm[f"{k}_skip1"] = v
    retm.to_csv(core.RESULTS / f"{NAME}_returns_m.csv")
    out = {
        "experiment": NAME,
        "description": __doc__,
        "protocol": {"design": DESIGN, "periods": PERIODS, "window_m": WIN_M, "window_d": WIN_D, "refit_d": REFIT_D,
                     "lams": LAMS, "parts": PARTS, "cost_bp_per_unit_factor_turnover": COST_BP,
                     "cost_note": "1 unit of factor weight = $1 long leg + $1 short leg; 20 bp one-way per leg -> 40 bp per unit "
                                  "sum|dw|. Internal factor rebalancing costs (JKP returns are gross) and cross-factor netting "
                                  "are NOT included.",
                     "weights": "baselines/propagator: core.cs_rank_weights (sum|w|=2); TSFM: sign/N*2; KMP/PCA: linear "
                                "positions rescaled to sum|w|=2 each month; turnover = sum|w_t-w_{t-1}| (no drift).",
                     "kmp": "Pi = mean_s R_s S_{s-1}' over 120 months (s<=t), S = uniform ranks in [-0.5,0.5], raw (not "
                            "demeaned) factor returns; PAP3 = sum of top-3 antisymmetric pairs L_j = x_j y_j' - y_j x_j'; "
                            "PEP3 = top-3 |eig| symmetric; clean = pairs with lambda_j > 95% circular-shift null (B=40, "
                            "refreshed every 6 months)."},
        "engine_check_maxabs": STATE.get("engine_check_maxabs"),
        "n_variants_tried": int(sum(NV.values())), "n_variants_by_family": NV,
        "baselines": STATE["base_res"], "propagator_grid": STATE["prop_grid"], "propagator_selected_lam": STATE["prop_sel"],
        "propagator": STATE["prop_res"], "kmp": STATE["kmp_res"], "kmp_eigen_diagnostics": STATE["kmp_diag"],
        "pca_whitened": STATE["pca_res"],
        "ep_identity": {"summary": STATE["ep_summary"],
                        "tables": {k: v.reset_index().to_dict(orient="list") for k, v in STATE["ep_tabs"].items()}},
        "daily": STATE["daily_res"], "daily_selected_lam": STATE["daily_sel"],
        "implementation_lag": STATE["lag_res"], "incremental_alpha": STATE["incr"],
        "corr_validation": STATE["corr_val"].to_dict(), "placebo": STATE["placebo"], "placebo_draws": STATE["placebo_draws"],
        "runtime_s": time.time() - T0,
    }
    p = core.save_json(out, NAME)
    log(f"saved {p}")


STAGES = ["base", "prop", "kmp", "pca", "ep", "daily", "robust", "placebo", "report"]
FUNCS = {"base": stage_base, "prop": stage_prop, "kmp": stage_kmp, "pca": stage_pca, "ep": stage_ep,
         "daily": stage_daily, "robust": stage_robust, "placebo": stage_placebo, "report": stage_report}

if __name__ == "__main__":
    req = sys.argv[1:] or STAGES
    for s in STAGES:
        if s in req:
            log(f"== stage {s}")
            FUNCS[s]()
    log("done")
