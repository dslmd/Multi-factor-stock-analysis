#!/usr/bin/env python3
"""V3 -- adversarial verification of the round-1 PHYSICS claims and of the EP <-> Sharpe identity on real data.

(a) Independent re-implementation (does NOT import diagrams.py) of the decade-window daily lag-1 entropy
    production proxy ||A||_F^2, A = antisym part of the whitened lag-1 matrix K = C0^-1/2 C1 C0^-1/2:
      * Cholesky whitening (E4 uses the symmetric inverse square root; ||A||_F is invariant -> exact check),
      * four cross-fit splits: E4's first/second half; half-specific whitening; odd/even days; alternating
        63-day blocks,
      * my own surrogate null: balanced block SIGN-FLIP of the per-block antisymmetric contributions (a reversed
        block maps sum z_t z_{t-1}' -> its transpose, so flipping the sign of a block's antisymmetric sum is the
        algebraic form of block time reversal; implemented independently of E4's TRB permutation code), plus
        the Gaussian analytic null sd sqrt(N(N-1)/(2 n1 n2)),
      * robustness: drop pairs touching the 1% most extreme days,
      * exact orthogonal decomposition A = A_mkt + A_neutral (A_mkt = P A + A P, P = projector on the whitened
        market direction) -> share of cross-fitted EP that involves the market direction ('~84%' claim).
(b) Identity test.  For each decade window x portfolio set (VW12, size deciles, VW49): estimate A_hat (and C0)
    on odd days, trade w_t = C0^-1/2 A_hat C0^-1/2 x_t on even days (and vice versa).  Compare the realised
    per-day Sharpe with
      P1 = sqrt(EP_xfit/2) = sqrt(||A||^2_xfit)                      (oracle / in-sample identity)
      P2 = ||A||^2 / sqrt(||A||^2 + N(N-1)/(2 T_train))              (Gaussian OOS identity)
      P3 = ||A||^2 / (kappa sqrt(||A||^2 + kappa^2 N(N-1)/(2 T_train)))  (heteroskedastic correction, NEW:
           kappa^2 = E[v_t v_{t-1}], v_t = |z_t|^2/N, the vol-clustering factor measured on training days)
    with ||A||^2_xfit = E4's estimator (first/second-half cross-fit) recomputed by my code.  Repeated on
    vol-scaled returns y_t = x_t / s_{t|t-1} (EWMA lambda=0.94 forecast made at t-1).  Placebos: time-reversed
    test pairs (expected SR ~ -realised) and random antisymmetric matrices of equal norm (expected SR ~ 0).
    THIS IS NOT A TRADABLE BACKTEST (in-window cross-validation, skip=0, stale-price lead-lag): it tests the
    physics.  Supplement: previous-decade A traded in the next decade, skip=0 / skip=1, core.perf vs daily factors.
(c) Spot checks of E2 (closed walks / light cone, monthly BEA IO network) and E5 (crossover horizon of the
    FF49 relative self-propagator with a chunk bootstrap; market variance ratios, two estimators).

Run:  cd research/feynman_alpha && timeout 1800 python3 experiments/V3_verify_thermometer_identity.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402

T0 = time.time()
SEED = 20261231
RNG = np.random.default_rng(SEED)
NVAR = {"ep_estimator_variants": 0, "identity_variants": 0, "prevdecade_strategies": 0, "c2_specs": 0,
        "c3_specs": 0, "placebos": 0}
B_NULL = 2000          # sign-flip surrogates per window
L_BLK = 21             # surrogate block length (days), same as E4's TRB block
N_PLAC = 200           # random-antisymmetric placebo draws per fold
SETS = ["vw12", "size10", "vw49"]
E4KEY = {"vw12": "d_vw12_l1", "size10": "d_size10_l1", "vw49": "d_vw49_l1"}


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


# ============================================================================ data
def load_sets() -> dict:
    rf = core.factors("d")["RF"]
    me = core.load("me_vw_d")
    dec = ["Lo 10"] + [f"Dec {i}" for i in range(2, 10)] + ["Hi 10"]
    return {"vw12": core.industries(12, "vw", "d"),
            "size10": me[dec].sub(rf.reindex(me.index), axis=0),
            "vw49": core.industries(49, "vw", "d")}


def decade_windows(R: pd.DataFrame) -> dict:
    """Same windows as E4: [max(y,1926)-01-01, y+9-12-31]; drop empty rows; keep fully observed columns."""
    out = {}
    for y in range(1920, 2030, 10):
        W = R.loc[f"{max(y, 1926)}-01-01":f"{y + 9}-12-31"]
        W = W[W.notna().any(axis=1)]
        W = W.loc[:, W.notna().all(axis=0)]
        W = W[W.notna().all(axis=1)]
        if len(W) > 250 and W.shape[1] >= 5:
            out[f"{y}s"] = W
    return out


def vol_scale(R: pd.DataFrame, lam: float = 0.94) -> pd.DataFrame:
    """y_t = x_t / s_{t|t-1}: EWMA of the cross-sectional mean square, using data through t-1 only."""
    q = (R ** 2).mean(axis=1, skipna=True)
    s2 = q.ewm(alpha=1 - lam, adjust=False).mean().shift(1)
    return R.div(np.sqrt(s2), axis=0)


# ============================================================================ linear algebra
def inv_sqrt_sym(C: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(C)
    return (V * np.clip(w, 1e-14, None) ** -0.5) @ V.T


def lagK(Z: np.ndarray, t: np.ndarray) -> np.ndarray:
    """mean over target indices t of z_t z_{t-1}'  ([i, j] = E z_i(t) z_j(t-1), propagator convention)."""
    return Z[t].T @ Z[t - 1] / len(t)


def anti(K):
    return 0.5 * (K - K.T)


def fro(A, B=None) -> float:
    return float((A * (A if B is None else B)).sum())


def balanced_signs(B: int, nb: int, rng) -> np.ndarray:
    """B x nb matrix of +-1 with exactly floor/ceil(nb/2) minus signs per row (random positions)."""
    r = rng.random((B, nb)).argsort(1).argsort(1)
    k = nb // 2 + (rng.integers(0, 2, size=(B, 1)) if nb % 2 else 0)
    return np.where(r < k, -1.0, 1.0)


# ============================================================================ (a) EP estimator
def ep_window(X: np.ndarray, m: np.ndarray | None = None, rng=RNG) -> dict:
    X = np.asarray(X, float)
    T, N = X.shape
    Xc = X - X.mean(0)
    C0 = Xc.T @ Xc / T
    Lc = np.linalg.cholesky(C0)
    Z = np.linalg.solve(Lc, Xc.T).T                       # z_t = L^-1 x_t (Cholesky whitening)
    ta = np.arange(1, T)
    K = lagK(Z, ta)
    A = anti(K)
    S = 0.5 * (K + K.T)
    h = T // 2
    t1, t2 = np.arange(1, h), np.arange(h + 1, T)         # E4's halves (junction pair dropped)
    K1, K2 = lagK(Z, t1), lagK(Z, t2)
    A1, A2 = anti(K1), anti(K2)
    xfit = fro(A1, A2)
    rec = {"T": int(T), "N": int(N), "plugin": fro(A), "sym_plugin": fro(S), "xfit_half": xfit,
           "sym_xfit_half": fro(0.5 * (K1 + K1.T), 0.5 * (K2 + K2.T)), "n1": int(len(t1)), "n2": int(len(t2))}
    # --- alternative cross-fit splits
    odd, even = ta[ta % 2 == 1], ta[ta % 2 == 0]
    rec["xfit_oddeven"] = fro(anti(lagK(Z, odd)), anti(lagK(Z, even)))
    # mod-4 splits: training and test pairs share NO day ((4k,4k+1) vs (4k+2,4k+3)); average of the 2 designs
    m4 = ta % 4
    rec["xfit_mod4"] = 0.5 * (fro(anti(lagK(Z, ta[m4 == 1])), anti(lagK(Z, ta[m4 == 3])))
                              + fro(anti(lagK(Z, ta[m4 == 0])), anti(lagK(Z, ta[m4 == 2]))))
    b63 = (ta // 63) % 2
    rec["xfit_block63"] = fro(anti(lagK(Z, ta[b63 == 0])), anti(lagK(Z, ta[b63 == 1])))
    # block-63 sign-flip null: time-reverse whole 63-day blocks independently (statistic only multiplies
    # contributions of DIFFERENT blocks, so independent block signs give a valid null)
    P63 = np.einsum("ti,tj->tij", Z[ta], Z[ta - 1])
    P63 = 0.5 * (P63 - P63.transpose(0, 2, 1))
    bid = ta // 63
    Ab = np.zeros((bid.max() + 1, N, N))
    np.add.at(Ab, bid, P63)
    ev = np.unique(bid[b63 == 0])
    od = np.unique(bid[b63 == 1])
    aE = Ab[ev].reshape(len(ev), -1) / (b63 == 0).sum()
    aO = Ab[od].reshape(len(od), -1) / (b63 == 1).sum()
    st63 = ((balanced_signs(B_NULL, len(ev), rng) @ aE) * (balanced_signs(B_NULL, len(od), rng) @ aO)).sum(1)
    rec["block63_null_sd"] = float(st63.std(ddof=1))
    rec["z_block63"] = (rec["xfit_block63"] - st63.mean()) / rec["block63_null_sd"]
    rec["p_block63"] = float((1 + (st63 >= rec["xfit_block63"]).sum()) / (B_NULL + 1))

    def own_white(Xh):
        Xh = Xh - Xh.mean(0)
        Zh = Xh @ inv_sqrt_sym(Xh.T @ Xh / len(Xh))
        return anti(lagK(Zh, np.arange(1, len(Zh))))
    rec["xfit_halfown"] = fro(own_white(X[:h]), own_white(X[h:]))

    # --- sign-flip surrogate null for the half split
    def block_contrib(t, start):
        P = np.einsum("ti,tj->tij", Z[t], Z[t - 1])
        P = 0.5 * (P - P.transpose(0, 2, 1))
        bid = (t - start) // L_BLK
        Ab = np.zeros((bid.max() + 1, N, N))
        np.add.at(Ab, bid, P)
        return Ab.reshape(len(Ab), -1) / len(t)
    a1, a2 = block_contrib(t1, 1), block_contrib(t2, h + 1)
    assert np.allclose(a1.sum(0).reshape(N, N), A1) and np.allclose(a2.sum(0).reshape(N, N), A2)
    st = ((balanced_signs(B_NULL, len(a1), rng) @ a1) * (balanced_signs(B_NULL, len(a2), rng) @ a2)).sum(1)
    rec["null_mean"], rec["null_sd"] = float(st.mean()), float(st.std(ddof=1))
    rec["z_signflip"] = (xfit - rec["null_mean"]) / rec["null_sd"]
    rec["p_signflip"] = float((1 + (st >= xfit).sum()) / (B_NULL + 1))
    rec["sd_gauss"] = float(np.sqrt(N * (N - 1) / (2.0 * len(t1) * len(t2))))
    rec["z_gauss"] = xfit / rec["sd_gauss"]
    rec["upper95"] = xfit + 1.645 * rec["null_sd"]
    # --- robustness: drop pairs touching the 1% most extreme days (|z_t|^2)
    v = (Z ** 2).sum(1)
    bad = v > np.quantile(v, 0.99)
    okp = ~(bad[1:] | bad[:-1])                            # okp[t-1] for pair t
    t1k, t2k = t1[okp[t1 - 1]], t2[okp[t2 - 1]]
    rec["xfit_trim1pct"] = fro(anti(lagK(Z, t1k)), anti(lagK(Z, t2k)))
    # --- market decomposition (exact, orthogonal)
    if m is not None and np.isfinite(m).all():
        mc = m - m.mean()
        c = Xc.T @ mc / T
        u = np.linalg.solve(Lc, c)
        rec["mkt_R2_on_span"] = float(c @ np.linalg.solve(C0, c) / (mc @ mc / T))
        u /= np.linalg.norm(u)
        P = np.outer(u, u)
        A1m, A2m = P @ A1 + A1 @ P, P @ A2 + A2 @ P
        rec["xfit_mkt"] = fro(A1m, A2m)
        rec["xfit_neutral"] = fro(A1 - A1m, A2 - A2m)
        assert abs(rec["xfit_mkt"] + rec["xfit_neutral"] - xfit) < 1e-10
        # market-direction lag response asymmetry: K u (response of all directions to lagged market) vs K'u
        rec["plugin_mkt"] = fro(P @ A + A @ P)
    return rec


def e4_symmetric_replica(X: np.ndarray) -> float:
    """E4's exact formula (symmetric whitening, full-window demeaning) re-typed, to separate data/estimator."""
    X = X - X.mean(0)
    T = len(X)
    Z = X @ inv_sqrt_sym(X.T @ X / T)
    h = T // 2
    Z1, Z2 = Z[:h], Z[h:]
    K1 = Z1[1:].T @ Z1[:-1] / (h - 1)
    K2 = Z2[1:].T @ Z2[:-1] / (len(Z2) - 1)
    return fro(anti(K1), anti(K2))


# ============================================================================ (b) identity test
def identity_window(X: np.ndarray, split: str, rng=RNG, placebo: bool = False) -> dict:
    X = np.asarray(X, float)
    T, N = X.shape
    ta = np.arange(1, T)
    if split == "oddeven":
        o, e = ta[ta % 2 == 1], ta[ta % 2 == 0]
        folds = [(o, e, o), (e, o, e)]          # (training pairs, test pairs, days used for mean/C0)
    elif split == "mod4":                       # disjoint days: pairs (4k,4k+1) <-> (4k+2,4k+3), both designs
        m4 = ta % 4
        folds = []
        for a_, b_ in ((1, 3), (3, 1), (0, 2), (2, 0)):
            tr_, te_ = ta[m4 == a_], ta[m4 == b_]
            folds.append((tr_, te_, np.unique(np.concatenate([tr_, tr_ - 1]))))
    else:
        h = T // 2
        a, b = np.arange(1, h), np.arange(h + 1, T)
        folds = [(a, b, np.arange(0, h)), (b, a, np.arange(h, T))]
    F = []
    for tr, te, days in folds:
        mu = X[days].mean(0)
        Xc = X - mu
        C0 = Xc[days].T @ Xc[days] / len(days)
        Wm = inv_sqrt_sym(C0)                    # C0^-1/2 from training days only
        Z = Xc @ Wm                              # demeaned, training-whitened (signal side)
        Zr = X @ Wm                              # raw excess returns, whitened (realised side)
        Atr = anti(lagK(Z, tr))
        nA2 = fro(Atr)
        O = Zr[te][:, :, None] * Z[te - 1][:, None, :]          # profit_t = z_t' A z_{t-1} = <A, O_t>
        pi = O.reshape(len(te), -1) @ Atr.ravel()
        Orev = Zr[te - 1][:, :, None] * Z[te][:, None, :]      # time-reversed placebo: predict yesterday
        pi_rev = Orev.reshape(len(te), -1) @ Atr.ravel()
        v = (Z ** 2).sum(1) / N
        kappa2 = float(np.mean(v[tr] * v[tr - 1]) / np.mean(v[days]) ** 2)
        Wraw = Wm @ Atr @ Wm                      # w_t = C0^-1/2 A C0^-1/2 x_t (raw-money weights)
        f = {"n_train": int(len(tr)), "n_test": int(len(te)), "normA2_train": nA2, "kappa2_train": kappa2,
             "mean": float(pi.mean()), "sd": float(pi.std(ddof=1)), "sr": float(pi.mean() / pi.std(ddof=1)),
             "sr_rev": float(pi_rev.mean() / pi_rev.std(ddof=1)), "kappa_emp": float(pi.std(ddof=1) / np.sqrt(nA2)),
             "gross_lev_mean": float(np.abs((X[te - 1] - mu) @ Wraw.T).sum(1).mean()),
             "pi_unit": pi / np.sqrt(nA2)}
        # check that the raw-money strategy is the same object: w_{t-1}' x_t == profit
        chk = ((X[te - 1] - mu) @ Wraw.T * X[te]).sum(1)
        assert np.allclose(chk, pi, rtol=1e-8, atol=1e-12)
        if placebo:
            G = rng.standard_normal((N_PLAC, N, N))
            G = 0.5 * (G - G.transpose(0, 2, 1))
            G *= np.sqrt(nA2 / (G ** 2).sum((1, 2)))[:, None, None]
            pp = G.reshape(N_PLAC, -1) @ O.reshape(len(te), -1).T
            f["sr_rand"] = (pp.mean(1) / pp.std(1, ddof=1)).tolist()
        F.append(f)
    pu = np.concatenate([f.pop("pi_unit") for f in F])
    out = {"split": split, "N": int(N), "T": int(T),
           "n_train": float(np.mean([f["n_train"] for f in F])),
           "sr_avg": float(np.mean([f["sr"] for f in F])), "sr_pooled": float(pu.mean() / pu.std(ddof=1)),
           "se_sr": float(1 / np.sqrt(len(pu))), "t_nw_pooled": core.nw_tstat(pd.Series(pu)),
           "sr_rev_avg": float(np.mean([f["sr_rev"] for f in F])),
           "mean_avg": float(np.mean([f["mean"] for f in F])), "sd_avg": float(np.mean([f["sd"] for f in F])),
           "normA2_train_avg": float(np.mean([f["normA2_train"] for f in F])),
           "kappa2_train_avg": float(np.mean([f["kappa2_train"] for f in F])),
           "kappa_emp_avg": float(np.mean([f["kappa_emp"] for f in F])),
           "gross_lev_mean": float(np.mean([f["gross_lev_mean"] for f in F])), "folds": F}
    if placebo:
        r = np.concatenate([np.asarray(f.pop("sr_rand")) for f in F])
        out["sr_rand_mean"], out["sr_rand_sd"] = float(r.mean()), float(r.std(ddof=1))
    return out


def predictions(a2: float, N: int, n: float, kappa2: float) -> dict:
    noise = N * (N - 1) / (2.0 * n)
    ap = max(a2, 0.0)
    k = np.sqrt(kappa2)
    return {"P1_sqrt_EPhalf": float(np.sign(a2) * np.sqrt(abs(a2))),
            "P2_gauss_oos": float(a2 / np.sqrt(ap + noise)),
            "P3_kappa_oos": float(a2 / (k * np.sqrt(ap + kappa2 * noise))),
            "P1k_oracle_kappa": float(np.sign(a2) * np.sqrt(abs(a2)) / k),
            "noise_term": float(noise), "pred_normA2_gauss": float(ap + noise),
            "pred_normA2_kappa": float(ap + kappa2 * noise)}


def agreement(df: pd.DataFrame, ycol: str, xcols: list) -> dict:
    out = {"n_windows": int(len(df))}
    y = df[ycol].values
    se = df["se_sr"].values
    for c in xcols:
        x = df[c].values
        b0 = float((x * y).sum() / (x * x).sum())
        lr = stats.linregress(x, y)
        zz = (y - x) / se
        out[c] = {"pearson": float(np.corrcoef(x, y)[0, 1]), "spearman": float(stats.spearmanr(x, y)[0]),
                  "slope_through_origin": b0, "ols_slope": float(lr.slope), "ols_intercept": float(lr.intercept),
                  "rmse": float(np.sqrt(np.mean((y - x) ** 2))), "mean_z_realised_minus_pred": float(zz.mean()),
                  "chi2": float((zz ** 2).sum()), "chi2_p": float(stats.chi2.sf((zz ** 2).sum(), len(zz))),
                  "frac_within_2se": float((np.abs(zz) < 2).mean())}
    return out


# ============================================================================ supplement: previous-decade A
def prevdecade_strategy(R: pd.DataFrame, wins: dict) -> dict:
    keys = list(wins)
    parts = []
    for kp, k in zip(keys[:-1], keys[1:]):
        Xp = wins[kp].values
        mu = Xp.mean(0)
        Xc = Xp - mu
        Wm = inv_sqrt_sym(Xc.T @ Xc / len(Xc))
        A = anti(lagK(Xc @ Wm, np.arange(1, len(Xc))))
        M = Wm @ A @ Wm
        Wt = (wins[k].values - mu) @ M.T
        Wt = Wt / (np.abs(Wt).sum(1, keepdims=True) / 2.0)
        parts.append(pd.DataFrame(Wt, index=wins[k].index, columns=wins[k].columns))
    W = pd.concat(parts)
    Rr = R.loc[W.index.min():, W.columns]
    out = {}
    for skip in (0, 1):
        pr = core.portfolio_returns(W, Rr, skip=skip)
        out[f"skip{skip}"] = {lab: core.perf(pr.loc[a:b], "d", W=W, R=Rr)
                              for lab, (a, b) in {"1936_1989": ("1936-01-01", "1989-12-31"),
                                                  "valid_1990_2026": ("1990-01-01", "2026-12-31"),
                                                  "recent_2015_2026": ("2015-01-01", "2026-12-31")}.items()}
        NVAR["prevdecade_strategies"] += 1
    return out


def rolling_anti_strategy(R: pd.DataFrame, start: str, window: int, refit: int = 21) -> dict:
    """Real-time antisymmetric strategy: A and C0 from the trailing `window` days ending at day i-1 (pairs inside
    the window), refit every `refit` days; w_t = C0^-1/2 A C0^-1/2 (x_t - mu), scaled to sum|w| = 2."""
    R = R.loc[:, R.loc[start:].notna().all(axis=0)]
    X = R.values.astype(float)
    T, N = X.shape
    i0 = max(int(R.index.searchsorted(pd.Timestamp(start))), window)
    Wt = np.full((T, N), np.nan)
    for i in range(i0, T, refit):
        Xw = X[i - window:i]
        Xw = Xw[np.isfinite(Xw).all(1)]
        mu = Xw.mean(0)
        Xc = Xw - mu
        Wm = inv_sqrt_sym(Xc.T @ Xc / len(Xc))
        M = Wm @ anti(lagK(Xc @ Wm, np.arange(1, len(Xc)))) @ Wm
        j = min(T, i + refit)
        Wt[i:j] = (X[i:j] - mu) @ M.T
    Wt = Wt / (np.abs(Wt).sum(1, keepdims=True) / 2.0)
    W = pd.DataFrame(Wt, index=R.index, columns=R.columns).dropna(how="all")
    out = {}
    for skip in (0, 1):
        pr = core.portfolio_returns(W, R, skip=skip)
        out[f"skip{skip}"] = {lab: core.perf(pr.loc[a:b], "d", W=W, R=R) for lab, (a, b) in
                              {"1990s": ("1990-01-01", "1999-12-31"), "2000s": ("2000-01-01", "2009-12-31"),
                               "2010s": ("2010-01-01", "2019-12-31"), "2020s": ("2020-01-01", "2026-12-31"),
                               "valid_1990_2026": ("1990-01-01", "2026-12-31"),
                               "recent_2015_2026": ("2015-01-01", "2026-12-31")}.items()}
        NVAR["prevdecade_strategies"] += 1
    return out


# ============================================================================ (c) spot check E2
FAC_M = None


def span_alpha(y: pd.Series, bases: dict, a=None, b=None) -> dict:
    df = pd.concat([y.rename("y")] + [v.rename(k) for k, v in bases.items()] + [FAC_M], axis=1, join="inner")
    df = df.loc[a:b].dropna(subset=["y", "MKT", "SMB", "HML", "UMD", "STR"] + list(bases))
    fc = ["MKT", "SMB", "HML", "UMD", "STR"]
    if df[["RMW", "CMA"]].notna().mean().min() > 0.95:
        fc += ["RMW", "CMA"]
    df = df.dropna(subset=fc)
    lags = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    m = sm.OLS(df["y"], sm.add_constant(df[list(bases) + fc])).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    NVAR["c2_specs"] += 1
    return {"alpha_ann_pct": float(m.params["const"] * 1200), "alpha_t": float(m.tvalues["const"]),
            "base_betas": {k: [round(float(m.params[k]), 3), round(float(m.tvalues[k]), 2)] for k in bases},
            "beta_STR": [round(float(m.params["STR"]), 3), round(float(m.tvalues["STR"]), 2)], "n": int(len(df))}


def cs_resid(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Row-wise cross-sectional residual of y on [1, x]."""
    out = np.full_like(y, np.nan)
    for t in range(len(y)):
        ok = np.isfinite(y[t]) & np.isfinite(x[t])
        if ok.sum() < 10:
            continue
        D = np.column_stack([np.ones(ok.sum()), x[t, ok]])
        b = np.linalg.lstsq(D, y[t, ok], rcond=None)[0]
        out[t, ok] = y[t, ok] - D @ b
    return out


def fama_macbeth(ynext: np.ndarray, X: dict, dates: pd.DatetimeIndex) -> pd.DataFrame:
    names = list(X)
    Xa = np.stack([X[n] for n in names], 2)
    T, N, K = Xa.shape
    co = np.full((T, K), np.nan)
    for t in range(T - 1):
        y, M = ynext[t], Xa[t]
        ok = np.isfinite(y) & np.isfinite(M).all(1)
        if ok.sum() < K + 10:
            continue
        Mo = M[ok]
        sd = Mo.std(0)
        if (sd < 1e-14).any():
            continue
        D = np.column_stack([np.ones(ok.sum()), (Mo - Mo.mean(0)) / sd])
        co[t] = np.linalg.lstsq(D, y[ok], rcond=None)[0][1:]
    idx = pd.DatetimeIndex(pd.Series(dates).shift(-1).values)
    df = pd.DataFrame(co, index=idx, columns=names)
    return df[df.index.notna()].dropna(how="all")


PER_M = {"full": (None, None), "design": (None, "1989-12-31"), "valid": ("1990-01-01", "2026-12-31"),
         "recent": ("2015-01-01", "2026-12-31")}


def spot_c2() -> dict:
    global FAC_M
    FAC_M = core.factors("m")
    z = np.load(core.CLEAN / "io_ff49_flows.npz")
    inds = [str(s) for s in z["industries"]]
    Rm = core.industries(49, "vw", "m").drop(columns="Other")
    names = list(Rm.columns)
    pos = [inds.index(n) for n in names]
    Fy = {}
    for y in range(1997, 2024):
        F = z[f"y{y}"].astype(float)[np.ix_(pos, pos)].copy()
        np.fill_diagonal(F, 0.0)
        Fy[y] = F
    r = Rm.values.astype(float)
    T, N = r.shape
    avail = np.isfinite(r).astype(float)
    rv = np.nan_to_num(r)
    yrs = np.clip(np.asarray(Rm.index.year) - 2, 1997, 2023)
    lr = np.log1p(Rm)
    mom = np.expm1(lr.rolling(11, min_periods=9).sum().shift(1)).values      # months t-11..t-1
    res = {"universe": "FF49 VW minus Other (48), monthly excess", "network_rule": "BEA table clip(Y-2,1997,2023)"}
    for kind in ("cust", "both"):
        sig = {k: np.full((T, N), np.nan) for k in ("hop1", "hop2", "hop2o", "w_own")}
        for y in np.unique(yrs):
            rows = np.where(yrs == y)[0]
            M = Fy[y] if kind == "cust" else Fy[y] + Fy[y].T
            s = M.sum(1, keepdims=True)
            A = M / np.where(s > 0, s, 1.0)
            np.fill_diagonal(A, 0.0)
            A2 = A @ A
            A2o = A2.copy()
            np.fill_diagonal(A2o, 0.0)
            for nm, Kmat in (("hop1", A), ("hop2", A2), ("hop2o", A2o)):
                num = rv[rows] @ Kmat.T
                den = avail[rows] @ np.abs(Kmat).T
                with np.errstate(invalid="ignore", divide="ignore"):
                    sig[nm][rows] = np.where(den > 1e-12, num / den, np.nan)
            den2 = avail[rows] @ A2.T
            with np.errstate(invalid="ignore", divide="ignore"):
                sig["w_own"][rows] = np.where(den2 > 1e-12, np.diag(A2)[None, :] / den2, np.nan)
        for k in sig:
            sig[k][~np.isfinite(r)] = np.nan
        # identity check: hop2 = w_own * r_own + (1 - w_own) * hop2o  (closed walks == own return)
        mix = sig["w_own"] * r + (1 - sig["w_own"]) * sig["hop2o"]
        ok = np.isfinite(mix) & np.isfinite(sig["hop2"])
        mix_err = float(np.nanmax(np.abs(mix[ok] - sig["hop2"][ok])))
        sig["own1m"] = r.copy()
        sig["mom"] = mom
        sig["hop2_minus_own"] = cs_resid(sig["hop2"], r)
        prs, perf = {}, {}
        for nm in ("hop1", "hop2", "hop2o", "own1m", "mom", "hop2_minus_own"):
            S = pd.DataFrame(sig[nm], index=Rm.index, columns=names)
            W = core.cs_rank_weights(S)
            pr = core.portfolio_returns(W, Rm, skip=0)
            prs[nm] = pr
            perf[nm] = {p: {"sharpe": round(core.perf(pr.loc[a:b], "m", alpha=False)["sharpe"], 3)}
                        for p, (a, b) in PER_M.items()}
            NVAR["c2_specs"] += 1
        spans = {}
        for p, (a, b) in PER_M.items():
            spans[p] = {
                "hop2|hop1": span_alpha(prs["hop2"], {"hop1": prs["hop1"]}, a, b),
                "hop2|hop1+own1m": span_alpha(prs["hop2"], {"hop1": prs["hop1"], "own1m": prs["own1m"]}, a, b),
                "hop2|hop1+mom": span_alpha(prs["hop2"], {"hop1": prs["hop1"], "mom": prs["mom"]}, a, b),
                "hop2|hop1+own1m+mom": span_alpha(prs["hop2"], {"hop1": prs["hop1"], "own1m": prs["own1m"],
                                                               "mom": prs["mom"]}, a, b),
                "hop2o|hop1": span_alpha(prs["hop2o"], {"hop1": prs["hop1"]}, a, b),
                "hop2_minus_own|hop1": span_alpha(prs["hop2_minus_own"], {"hop1": prs["hop1"]}, a, b),
                "own1m|factors": span_alpha(prs["own1m"], {}, a, b)}
        cc = lambda x, y: float(np.nanmean([np.corrcoef(x[t][np.isfinite(x[t]) & np.isfinite(y[t])],  # noqa: E731
                                                       y[t][np.isfinite(x[t]) & np.isfinite(y[t])])[0, 1]
                                           for t in range(12, T) if (np.isfinite(x[t]) & np.isfinite(y[t])).sum() > 10]))
        # light cone: joint FM with 1-hop and pure (1-hop-orthogonalised) open 2-hop at lags 0..2
        sh = lambda a, k: np.vstack([np.full((k, N), np.nan), a[:-k]]) if k else a  # noqa: E731
        X = {}
        for k in (0, 1, 2):
            h1k = sh(sig["hop1"], k)
            X[f"h1_k{k}"] = h1k
            X[f"h2pure_k{k}"] = cs_resid(sh(sig["hop2o"], k), h1k)
        for k in (0, 1, 2):
            X[f"own_k{k}"] = sh(r, k)
        X["mom"] = mom
        ynext = Rm.shift(-1).values
        co = fama_macbeth(ynext, X, Rm.index)
        NVAR["c2_specs"] += 1
        fm = {}
        for p, (a, b) in PER_M.items():
            c = co.loc[a:b]
            fm[p] = {nm: [round(float(c[nm].mean() * 100), 4), round(core.nw_tstat(c[nm]), 2)] for nm in X}
        res[kind] = {"max_abs_err_hop2_equals_mix_of_own_and_open": mix_err,
                     "mean_weight_on_own_in_hop2": float(np.nanmean(sig["w_own"])),
                     "cs_corr": {"hop2_own": cc(sig["hop2"], r), "hop2o_own": cc(sig["hop2o"], r),
                                 "hop1_hop2": cc(sig["hop1"], sig["hop2"])},
                     "sharpe": perf, "spanning": spans, "lightcone_fm_coef_pct_t": fm}
        log(f"C2 {kind}: SR full hop1 {perf['hop1']['full']['sharpe']} hop2 {perf['hop2']['full']['sharpe']} "
            f"hop2o {perf['hop2o']['full']['sharpe']} own1m {perf['own1m']['full']['sharpe']} | "
            f"alpha_t hop2|hop1 {spans['full']['hop2|hop1']['alpha_t']:.2f} "
            f"hop2|hop1+own1m {spans['full']['hop2|hop1+own1m']['alpha_t']:.2f} "
            f"hop2|hop1+mom {spans['full']['hop2|hop1+mom']['alpha_t']:.2f}")
        log(f"   lightcone FM full: " + " ".join(f"{k}={v[1]}" for k, v in fm["full"].items() if k.startswith("h")))
    return res


# ============================================================================ (c) spot check E5
H_GRID = [1, 2, 5, 10, 21, 63, 126, 252]
PER_D = {"1926-1962": ("1926-07-01", "1962-12-31"), "1963-1989": ("1963-01-01", "1989-12-31"),
         "1990-2026": ("1990-01-01", "2026-12-31"), "2015-2026": ("2015-01-01", "2026-12-31")}


def offsets(h):
    P = 1 if h <= 10 else 4
    return sorted({int(round(p * h / P)) for p in range(P)})


def own_rel_point(D: np.ndarray, h: int) -> tuple:
    ms, ses = [], []
    for o in offsets(h):
        K = (len(D) - o) // h
        B = np.prod(1 + D[o:o + K * h].reshape(K, h, -1), axis=1) - 1
        Xr = B - B.mean(1, keepdims=True)
        Zs = (Xr - Xr.mean(0)) / Xr.std(0)
        ps = (Zs[1:] * Zs[:-1]).mean(1)
        m = ps.sum() / (K - 1)
        t = core.nw_tstat(pd.Series(ps)) if len(ps) >= 10 else np.nan
        ms.append(m)
        ses.append(abs(ps.mean() / t) if np.isfinite(t) and t != 0 else np.nan)
    m, se = float(np.mean(ms)), float(np.nanmean(ses))
    return m, se, (m / se if se > 0 else np.nan)


def own_rel_chunks(Dc: np.ndarray, h: int) -> float:
    C, Lc, N = Dc.shape
    vals = []
    for o in offsets(h):
        K = (Lc - o) // h
        if K < 2:
            continue
        B = np.prod(1 + Dc[:, o:o + K * h].reshape(C, K, h, N), axis=2) - 1
        Xr = B - B.mean(2, keepdims=True)
        flat = Xr.reshape(-1, N)
        Zs = (Xr - flat.mean(0)) / flat.std(0)
        vals.append(float((Zs[:, 1:] * Zs[:, :-1]).mean()))
    return float(np.mean(vals)) if vals else np.nan


def first_cross(vals) -> float:
    """First neg->pos crossing (log-h interpolation) after the first negative value; -1 = never negative,
    nan = never crosses back within the grid."""
    vals = np.asarray(vals)
    neg = np.where(vals < 0)[0]
    if len(neg) == 0:
        return -1.0
    for i in range(neg[0] + 1, len(vals)):
        if vals[i] > 0:
            a, b = vals[i - 1], vals[i]
            la, lb = np.log(H_GRID[i - 1]), np.log(H_GRID[i])
            return float(np.exp(la + (0 - a) * (lb - la) / (b - a)))
    return float("nan")


def vr_lm(x: np.ndarray, q: int):
    x = x[np.isfinite(x)]
    n = len(x)
    e = x - x.mean()
    s1 = e @ e / (n - 1)
    cs = np.concatenate([[0.0], np.cumsum(e)])
    xq = cs[q:] - cs[:-q]
    vr = (xq @ xq) / (q * (n - q + 1) * (1 - q / n)) / s1
    e2 = e ** 2
    den = e2.sum() ** 2
    theta = sum((2 * (q - j) / q) ** 2 * n * (e2[j:] @ e2[:-j]) / den for j in range(1, q))
    return float(vr), float((vr - 1) * np.sqrt(n) / np.sqrt(theta))


def vr_acf(x: np.ndarray, q: int) -> float:
    x = x[np.isfinite(x)]
    e = x - x.mean()
    g0 = e @ e
    return float(1 + 2 * sum((1 - j / q) * (e[j:] @ e[:-j]) / g0 for j in range(1, q)))


def spot_c3(n_boot: int = 200, chunk: int = 756) -> dict:
    rng = np.random.default_rng(SEED + 3)
    R = core.industries(49, "vw", "d")
    out = {"own_rel": {}, "bootstrap": {}}
    for p, (a, b) in PER_D.items():
        D = R.loc[a:b]
        D = D.loc[:, D.notna().all(axis=0)].values.astype(float)
        pts = {h: own_rel_point(D, h) for h in H_GRID}
        vals = [pts[h][0] for h in H_GRID]
        out["own_rel"][p] = {"N": int(D.shape[1]), "T": int(D.shape[0]),
                             "by_h": {str(h): {"own_rel": round(pts[h][0], 5), "t": round(pts[h][2], 2)}
                                      for h in H_GRID},
                             "first_neg_to_pos_crossing_days": first_cross(vals)}
        T = len(D)
        C = int(np.ceil(T / chunk))
        hs = []
        for _ in range(n_boot):
            st = rng.integers(0, T - chunk + 1, size=C)
            Dc = np.stack([D[s:s + chunk] for s in st])
            hs.append(first_cross([own_rel_chunks(Dc, h) for h in H_GRID]))
        hs = np.array(hs)
        fin = hs[np.isfinite(hs) & (hs > 0)]
        out["bootstrap"][p] = {"n_boot": n_boot, "chunk_days": chunk,
                               "frac_no_reversal": float((hs == -1).mean()),
                               "frac_no_crossing_le_252d": float(np.isnan(hs).mean()),
                               "frac_crossing_found": float(len(fin) / n_boot),
                               "crossing_q05_q50_q95": [float(np.quantile(fin, q)) for q in (0.05, 0.5, 0.95)]
                               if len(fin) > 10 else None, "draws": [None if not np.isfinite(x) else round(float(x), 2)
                                                                     for x in hs]}
        NVAR["c3_specs"] += 1
        log(f"C3 {p}: crossing {out['own_rel'][p]['first_neg_to_pos_crossing_days']:.1f}d | boot: found "
            f"{out['bootstrap'][p]['frac_crossing_found']:.2f}, none {out['bootstrap'][p]['frac_no_crossing_le_252d']:.2f},"
            f" no-reversal {out['bootstrap'][p]['frac_no_reversal']:.2f}, q05/50/95 {out['bootstrap'][p]['crossing_q05_q50_q95']}")
    # probability of the claimed monotone drift h(1926-62) < h(1990-2026) < h(2015-2026) across bootstrap draws
    d = {p: np.array([np.nan if x is None else x for x in out["bootstrap"][p]["draws"]], float) for p in PER_D}
    ok = (d["1926-1962"] > 0) & (d["1990-2026"] > 0) & (d["2015-2026"] > 0)
    mono = ok & (d["1926-1962"] < d["1990-2026"]) & (d["1990-2026"] < d["2015-2026"])
    out["bootstrap"]["P_monotone_drift_all_three_found"] = float(mono.mean())
    # variance ratios of the market
    mk = np.log1p(core.factors("d")["MKT"])
    vr = {}
    for p, (a, b) in PER_D.items():
        x = mk.loc[a:b].values
        vr[p] = {str(q): {"vr_lm": round(vr_lm(x, q)[0], 3), "z_robust": round(vr_lm(x, q)[1], 2),
                          "vr_acf": round(vr_acf(x, q), 3)} for q in (2, 5, 10, 21, 63)}
    out["vr_mkt"] = vr
    NVAR["c3_specs"] += 2
    log("C3 VR(MKT): " + " | ".join(f"{p}: " + ",".join(f"{q}:{v['vr_lm']}({v['z_robust']})" for q, v in vr[p].items())
                                    for p in vr))
    return out


# ============================================================================ figure
def make_figure(ep: dict, ident: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    COL = {"vw12": "#257de0", "size10": "#f47230", "vw49": "#00b894"}
    MK = {"vw12": "o", "size10": "s", "vw49": "^"}
    LAB = {"vw12": "12 VW industries", "size10": "10 size deciles", "vw49": "49 VW industries"}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlesize": 10, "axes.titleweight": "bold",
                         "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False})
    fig, axes = plt.subplots(2, 3, figsize=(19, 11.5))
    ax = axes[0, 0]
    for s in ("vw12", "size10"):
        ks = list(ep[s])
        x = np.array([int(k[:4]) + 5 for k in ks])
        mine = np.array([ep[s][k]["xfit_half"] for k in ks])
        e4 = np.array([ep[s][k]["E4_xfit"] for k in ks])
        sd = np.array([ep[s][k]["null_sd"] for k in ks])
        off = -0.8 if s == "vw12" else 0.8
        ax.errorbar(x + off, mine, yerr=1.96 * sd, fmt="none", ecolor=COL[s], elinewidth=1.0, capsize=2.5)
        ax.plot(x + off, mine, color=COL[s], lw=2, marker=MK[s], ms=7, mec="white", mew=1.0,
                label=f"{LAB[s]}: V3 re-implementation (bars: 1.96 x sign-flip null sd)")
        ax.plot(x + off, e4, ls="none", marker=MK[s], ms=11, mfc="none", mec=INK2, mew=1.0)
    ax.plot([], [], ls="none", marker="o", ms=11, mfc="none", mec=INK2, label="E4 published value (hollow)")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_xlabel("decade")
    ax.set_ylabel("cross-fitted ||A||$_F^2$  (EP $\\approx$ 2||A||$^2$ nats/day)")
    ax.set_title("A. Daily lag-1 entropy production by decade: independent re-implementation vs E4")
    ax.legend(fontsize=7.5, loc="upper left")

    def scatter(ax, df, xcol, title, xl):
        lim = [min(-0.05, df[[xcol, "sr_pooled"]].min().min() - 0.02), max(df[[xcol, "sr_pooled"]].max().max() + 0.03, 0.4)]
        ax.plot(lim, lim, color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=1)
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
        ax.axvline(0, color=GRID, lw=0.8, zorder=0)
        for s in SETS:
            d = df[df["set"] == s]
            ax.errorbar(d[xcol], d["sr_pooled"], yerr=d["se_sr"], fmt="none", ecolor=COL[s], elinewidth=0.8,
                        alpha=0.6, zorder=2)
            ax.scatter(d[xcol], d["sr_pooled"], s=46, marker=MK[s], color=COL[s], edgecolor="white",
                       linewidth=0.8, zorder=3, label=LAB[s])
        for _, rr in df.iterrows():
            if rr["sr_pooled"] > 0.28 or (rr["set"] == "vw49" and rr[xcol] > 0.17):
                ax.annotate(rr["decade"], (rr[xcol], rr["sr_pooled"]), xytext=(4, 3), textcoords="offset points",
                            fontsize=7, color=INK2)
        r = np.corrcoef(df[xcol], df["sr_pooled"])[0, 1]
        b = float((df[xcol] * df["sr_pooled"]).sum() / (df[xcol] ** 2).sum())
        ax.text(0.98, 0.04, f"corr = {r:.2f}   slope through origin = {b:.2f}\n{len(df)} windows; dashed: 45-degree line",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel(xl)
        ax.set_ylabel("realised per-day Sharpe (out-of-fold)")
        ax.set_title(title)
        ax.grid(color=GRID, lw=0.5)
        ax.legend(fontsize=8, loc="upper left")

    sel = lambda ser, sp: ident[(ident["series"] == ser) & (ident["split"] == sp)]  # noqa: E731
    scatter(axes[0, 1], sel("raw", "oddeven"), "P2_gauss_oos", "B. Raw, odd/even (task design): realised vs P2",
            "P2 = ||A||$^2$/sqrt(||A||$^2$ + N(N-1)/(2T)),  ||A||$^2$ = half-split cross-fit")
    scatter(axes[0, 2], sel("raw", "oddeven"), "P3_kappa_oos", "C. Raw, odd/even: realised vs vol-clustering-corrected P3",
            "P3 = ||A||$^2$/($\\kappa$ sqrt(||A||$^2$ + $\\kappa^2$N(N-1)/(2T))),  $\\kappa^2$ = E[v$_t$v$_{t-1}$]")
    scatter(axes[1, 0], sel("raw", "mod4"), "P3_kappa_oos", "D. Raw, mod-4 split (train/test share no day): vs P3",
            "P3 (half-split ||A||$^2$, T = n_train = T/4)")
    scatter(axes[1, 1], sel("raw", "half"), "P3_kappa_oos", "E. Raw, first/second-half split: realised vs P3",
            "P3 (half-split ||A||$^2$)")
    scatter(axes[1, 2], sel("volscaled", "half"), "P2_gauss_oos", "F. Vol-scaled x/s(t|t-1), half split: realised vs P2",
            "P2 computed on the vol-scaled series")
    fig.text(0.01, 0.005, "Not a tradable backtest: in-window odd/even cross-validation, skip = 0, daily portfolio data with "
             "stale-price lead-lag. Bars on B-F: +/-1 s.e. (1/sqrt(n)).", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ============================================================================ main
def rnd(x, k=5):
    if isinstance(x, dict):
        return {kk: rnd(v, k) for kk, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v, k) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), k)
    if isinstance(x, np.integer):
        return int(x)
    return x


def main():
    sets = load_sets()
    mkt = core.factors("d")["MKT"]
    e4 = json.load(open(core.RESULTS / "E4_irreversibility.json"))["decade_windows"]
    # ------------------------------------------------------------------ (a)
    EP, EPV = {}, {}
    wins_all = {}
    for s in SETS:
        R = sets[s]
        wins = decade_windows(R)
        wins_all[s] = wins
        winv = decade_windows(vol_scale(R))
        EP[s], EPV[s] = {}, {}
        for dk, W in wins.items():
            rec = ep_window(W.values, mkt.reindex(W.index).values)
            rec["E4_symmetric_replica"] = e4_symmetric_replica(W.values)
            ref = e4[E4KEY[s]].get(dk, {})
            rec["E4_xfit"], rec["E4_z"] = ref.get("anti_fro2_xfit"), ref.get("z")
            rec["E4_null_sd"] = ref.get("anti_fro2_xfit_null_sd")
            EP[s][dk] = rec
            Wv = winv[dk]
            EPV[s][dk] = ep_window(Wv.values, None)
        NVAR["ep_estimator_variants"] += 8
        log(f"EP {s}: " + " ".join(f"{k}:{v['xfit_half']:.4f}(z{v['z_signflip']:.1f}|E4 {v['E4_xfit']})"
                                   for k, v in EP[s].items()))
    maxdiff = max(abs(EP[s][k]["xfit_half"] - EP[s][k]["E4_xfit"]) for s in SETS for k in EP[s])
    maxdiff_rep = max(abs(EP[s][k]["xfit_half"] - EP[s][k]["E4_symmetric_replica"]) for s in SETS for k in EP[s])
    log(f"max |V3 - E4 published| = {maxdiff:.2e} ; max |Cholesky - symmetric whitening| = {maxdiff_rep:.2e}")
    pre = ["1930s", "1940s", "1950s", "1960s", "1970s", "1980s"]
    mshare = {}
    for s in SETS:
        g = {"1930s-1980s": pre, "1990s": ["1990s"], "2000s-2020s": ["2000s", "2010s", "2020s"]}
        mshare[s] = {}
        for lab, ds in g.items():
            num = sum(EP[s][d]["xfit_mkt"] for d in ds)
            den = sum(EP[s][d]["xfit_half"] for d in ds)
            mshare[s][lab] = {"xfit_mkt_sum": num, "xfit_sum": den, "share_mkt": num / den if den > 0 else None,
                              "share_neutral": (den - num) / den if den > 0 else None}
        mshare[s]["by_decade"] = {d: EP[s][d]["xfit_mkt"] / EP[s][d]["xfit_half"] if EP[s][d]["xfit_half"] > 0.01
                                  else None for d in EP[s]}
        mshare[s]["mkt_R2_on_span_mean"] = float(np.mean([EP[s][d]["mkt_R2_on_span"] for d in EP[s]]))
    log("market-direction share of cross-fitted EP: " + str({s: {k: round(v["share_mkt"], 3) if v["share_mkt"] else None
                                                              for k, v in mshare[s].items() if isinstance(v, dict) and "share_mkt" in v}
                                                          for s in SETS}))
    # ------------------------------------------------------------------ (b)
    rows = []
    for series, EPx, mk in (("raw", EP, lambda s: wins_all[s]), ("volscaled", EPV, None)):
        for s in SETS:
            wins = wins_all[s] if series == "raw" else decade_windows(vol_scale(sets[s]))
            for dk, W in wins.items():
                X = W.values
                for split in ("oddeven", "mod4", "half"):
                    plac = series == "raw" and split in ("oddeven", "mod4")
                    idr = identity_window(X, split, placebo=plac)
                    if plac:
                        NVAR["placebos"] += 2
                    a2 = EPx[s][dk]["xfit_half"]
                    pr = predictions(a2, idr["N"], idr["n_train"], idr["kappa2_train_avg"])
                    pr_b63 = predictions(EPx[s][dk]["xfit_block63"], idr["N"], idr["n_train"], idr["kappa2_train_avg"])
                    pr_m4 = predictions(EPx[s][dk]["xfit_mod4"], idr["N"], idr["n_train"], idr["kappa2_train_avg"])
                    row = {"series": series, "set": s, "decade": dk, "split": split, "N": idr["N"], "T": idr["T"],
                           "n_train": idr["n_train"], "A2_xfit_half": a2, "EP_xfit_half": 2 * a2,
                           "A2_xfit_oddeven": EPx[s][dk]["xfit_oddeven"], "A2_xfit_block63": EPx[s][dk]["xfit_block63"],
                           "A2_xfit_mod4": EPx[s][dk]["xfit_mod4"],
                           "z_signflip": EPx[s][dk]["z_signflip"], "z_block63": EPx[s][dk]["z_block63"], **pr,
                           "P2_gauss_oos_block63input": pr_b63["P2_gauss_oos"],
                           "P3_kappa_oos_block63input": pr_b63["P3_kappa_oos"],
                           "P2_gauss_oos_mod4input": pr_m4["P2_gauss_oos"], "P3_kappa_oos_mod4input": pr_m4["P3_kappa_oos"],
                           "kappa2": idr["kappa2_train_avg"], "kappa_emp": idr["kappa_emp_avg"],
                           "sr_avg": idr["sr_avg"], "sr_pooled": idr["sr_pooled"], "se_sr": idr["se_sr"],
                           "t_nw_pooled": idr["t_nw_pooled"],
                           "sr_pooled_ann": idr["sr_pooled"] * np.sqrt(252), "sr_rev_placebo": idr["sr_rev_avg"],
                           "sr_rand_placebo_mean": idr.get("sr_rand_mean"), "sr_rand_placebo_sd": idr.get("sr_rand_sd"),
                           "mean_profit_whitened": idr["mean_avg"], "sd_profit_whitened": idr["sd_avg"],
                           "mean_over_A2xfit": idr["mean_avg"] / a2 if abs(a2) > 1e-3 else None,
                           "normA2_train_realised": idr["normA2_train_avg"],
                           "sd_over_gauss_pred": idr["sd_avg"] / np.sqrt(pr["pred_normA2_gauss"]),
                           "sd_over_kappa_pred": idr["sd_avg"] / (np.sqrt(idr["kappa2_train_avg"]) * np.sqrt(pr["pred_normA2_kappa"])),
                           "gross_leverage_mean": idr["gross_lev_mean"]}
                    rows.append(row)
            NVAR["identity_variants"] += 3
        log(f"identity {series} done")
    ident = pd.DataFrame(rows)
    prim = ident[(ident["series"] == "raw") & (ident["split"] == "oddeven")]
    show = ["set", "decade", "N", "A2_xfit_half", "P1_sqrt_EPhalf", "P2_gauss_oos", "P3_kappa_oos", "kappa2",
            "sr_pooled", "se_sr", "sr_rev_placebo", "sr_rand_placebo_mean", "mean_over_A2xfit", "sd_over_gauss_pred",
            "sd_over_kappa_pred"]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 3):
        print(prim[show].to_string(index=False))
        vsp = ident[(ident["series"] == "volscaled") & (ident["split"] == "oddeven")]
        print(vsp[show].to_string(index=False))
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 3):
        m4 = ident[(ident["series"] == "raw") & (ident["split"] == "mod4")]
        print(m4[["set", "decade", "N", "A2_xfit_half", "A2_xfit_mod4", "A2_xfit_oddeven", "A2_xfit_block63", "z_block63",
                  "P3_kappa_oos", "P3_kappa_oos_mod4input", "sr_pooled", "t_nw_pooled", "sr_rand_placebo_mean"]].to_string(index=False))
        oe = ident[(ident["series"] == "raw") & (ident["split"] == "oddeven")]
        print("odd/even minus mod-4 realised SR (shared-observation bias):",
              np.round(oe["sr_pooled"].values - m4["sr_pooled"].values, 3).tolist())
    AG = {}
    for series in ("raw", "volscaled"):
        for split in ("oddeven", "mod4", "half"):
            d = ident[(ident["series"] == series) & (ident["split"] == split)]
            key = f"{series}|{split}"
            AG[key] = {"all": agreement(d, "sr_pooled", ["P1_sqrt_EPhalf", "P2_gauss_oos", "P3_kappa_oos",
                                                          "P2_gauss_oos_block63input", "P3_kappa_oos_block63input",
                                                          "P2_gauss_oos_mod4input", "P3_kappa_oos_mod4input"])}
            for s in SETS:
                AG[key][s] = agreement(d[d["set"] == s], "sr_pooled", ["P1_sqrt_EPhalf", "P2_gauss_oos", "P3_kappa_oos"])
            sig = d[d["z_signflip"] > 3]
            AG[key]["significant_EP_windows_only"] = agreement(sig, "sr_pooled", ["P1_sqrt_EPhalf", "P2_gauss_oos",
                                                                                 "P3_kappa_oos"])
            AG[key]["ratios_median"] = {"realised_over_P1": float(np.median((d["sr_pooled"] / d["P1_sqrt_EPhalf"])[d["z_signflip"] > 3])),
                                        "realised_over_P2": float(np.median((d["sr_pooled"] / d["P2_gauss_oos"])[d["z_signflip"] > 3])),
                                        "realised_over_P3": float(np.median((d["sr_pooled"] / d["P3_kappa_oos"])[d["z_signflip"] > 3])),
                                        "mean_over_A2xfit": float(np.nanmedian(d.loc[d["z_signflip"] > 3, "mean_over_A2xfit"].astype(float))),
                                        "sd_over_gauss_pred": float(np.median(d.loc[d["z_signflip"] > 3, "sd_over_gauss_pred"])),
                                        "sd_over_kappa_pred": float(np.median(d.loc[d["z_signflip"] > 3, "sd_over_kappa_pred"])),
                                        "kappa2": float(np.median(d.loc[d["z_signflip"] > 3, "kappa2"]))}
            log(f"agreement {key}: " + " ".join(f"{c}: r={AG[key]['all'][c]['pearson']:.2f} b0={AG[key]['all'][c]['slope_through_origin']:.2f} "
                                                f"chi2p={AG[key]['all'][c]['chi2_p']:.3f}" for c in ("P1_sqrt_EPhalf", "P2_gauss_oos", "P3_kappa_oos")))
            log(f"   median ratios (EP z>3 windows): {AG[key]['ratios_median']}")
    plac = {"time_reversal": {"corr_sr_rev_vs_sr": float(np.corrcoef(prim["sr_rev_placebo"], prim["sr_pooled"])[0, 1]),
                              "mean_sr_rev_plus_sr": float((prim["sr_rev_placebo"] + prim["sr_pooled"]).mean()),
                              "slope_sr_rev_on_sr": float(stats.linregress(prim["sr_pooled"], prim["sr_rev_placebo"]).slope)},
            "random_antisymmetric": {"mean_of_window_means": float(prim["sr_rand_placebo_mean"].mean()),
                                     "mean_of_window_sds": float(prim["sr_rand_placebo_sd"].mean()),
                                     "mean_theoretical_se": float(prim["se_sr"].mean() * np.sqrt(2)),
                                     "max_abs_window_mean": float(prim["sr_rand_placebo_mean"].abs().max())}}
    m4p = ident[(ident["series"] == "raw") & (ident["split"] == "mod4")]
    plac["random_antisymmetric_mod4"] = {"mean_of_window_means": float(m4p["sr_rand_placebo_mean"].mean()),
                                         "mean_of_window_sds": float(m4p["sr_rand_placebo_sd"].mean()),
                                         "max_abs_window_mean": float(m4p["sr_rand_placebo_mean"].abs().max())}
    plac["note"] = ("time reversal is an algebraic sanity check (z_{t-1}'A z_t = -z_t'A z_{t-1} for antisymmetric A), "
                    "not an independent placebo; the random-antisymmetric-matrix placebo is the informative one")
    log(f"placebos: {plac}")
    # supplement: previous-decade A traded in the next decade (real time), vw12 and size10
    PREV = {}
    for s in ("vw12", "size10"):
        PREV[s] = prevdecade_strategy(sets[s], wins_all[s])
        for sk in ("skip0", "skip1"):
            for lab in ("1936_1989", "valid_1990_2026", "recent_2015_2026"):
                log(f"prev-decade anti {s} {sk} {lab}: {core.fmt(PREV[s][sk][lab])}")
    ROLL = {}
    for s in SETS:
        for win in (252, 1260):
            ROLL[f"{s}_w{win}"] = rolling_anti_strategy(sets[s], "1990-01-01", win)
            for sk in ("skip0", "skip1"):
                log(f"rolling anti {s} w{win} {sk}: " + " | ".join(
                    f"{lab} SR {v['sharpe']:.2f} t {v['t_nw']:.1f} a_t {v['ff']['alpha_t']:.1f} BE {v['breakeven_bps']:.1f}"
                    for lab, v in ROLL[f"{s}_w{win}"][sk].items()))
    # ------------------------------------------------------------------ (c)
    C2 = spot_c2()
    C3 = spot_c3()
    # ------------------------------------------------------------------ outputs
    make_figure(EP, ident, core.RESULTS / "fig_V3_identity.png")
    log("figure written")
    ep_tab = {s: {k: {kk: v[kk] for kk in ("N", "T", "xfit_half", "E4_xfit", "E4_symmetric_replica", "z_signflip",
                                         "E4_z", "p_signflip", "null_sd", "E4_null_sd", "sd_gauss", "z_gauss", "upper95",
                                         "xfit_halfown", "xfit_oddeven", "xfit_mod4", "xfit_block63", "z_block63", "p_block63",
                                         "block63_null_sd", "xfit_trim1pct", "xfit_mkt",
                                         "xfit_neutral", "mkt_R2_on_span", "plugin", "sym_xfit_half")}
                  for k, v in EP[s].items()} for s in SETS}
    epv_tab = {s: {k: {kk: v[kk] for kk in ("xfit_half", "z_signflip", "null_sd", "xfit_mod4", "xfit_block63",
                                            "z_block63", "xfit_trim1pct")}
                   for k, v in EPV[s].items()} for s in SETS}
    table_cols = ["series", "split", "set", "decade", "N", "T", "n_train", "EP_xfit_half", "A2_xfit_half",
                  "A2_xfit_oddeven", "A2_xfit_mod4", "A2_xfit_block63", "z_signflip", "z_block63", "P1_sqrt_EPhalf",
                  "P2_gauss_oos", "P3_kappa_oos", "P2_gauss_oos_mod4input", "P3_kappa_oos_mod4input",
                  "P1k_oracle_kappa", "P2_gauss_oos_block63input", "P3_kappa_oos_block63input", "noise_term", "kappa2",
                  "kappa_emp", "sr_pooled", "sr_avg", "se_sr", "t_nw_pooled", "sr_pooled_ann", "sr_rev_placebo", "sr_rand_placebo_mean",
                  "sr_rand_placebo_sd", "mean_profit_whitened", "mean_over_A2xfit", "sd_profit_whitened",
                  "sd_over_gauss_pred", "sd_over_kappa_pred", "normA2_train_realised", "pred_normA2_gauss",
                  "pred_normA2_kappa", "gross_leverage_mean"]
    idt = {"description": "Identity test table. sr_* are PER-DAY Sharpe ratios of the antisymmetric strategy "
                          "w_t = C0^-1/2 A_hat C0^-1/2 x_t estimated on one half of the pairs (odd/even days, or first/second "
                          "half) and evaluated on the other (both directions pooled; positions scaled to unit ex-ante risk). "
                          "P1 = sqrt(EP_xfit/2); P2 = ||A||^2/sqrt(||A||^2 + N(N-1)/(2 n_train)); P3 = heteroskedastic "
                          "correction with kappa^2 = E[v_t v_{t-1}], v_t = |z_t|^2/N; ||A||^2 = cross-fitted (first/second "
                          "half, E4's estimator).  series=volscaled uses x_t/s_{t|t-1} (EWMA 0.94).  NOT tradable: in-window, "
                          "skip=0, stale prices.",
           "primary": "series=raw, split=oddeven", "rows": rnd(ident[table_cols].to_dict(orient="records")),
           "agreement": rnd(AG), "placebos": rnd(plac)}
    core.save_json(idt, "V3_identity_table")
    out = {"experiment": "V3_verify_thermometer_identity", "n_variants_tried": NVAR,
           "settings": {"decade_windows": "E4's: [max(y,1926)-01-01, y+9-12-31]", "signflip_surrogates": B_NULL,
                        "signflip_block_days": L_BLK, "placebo_draws_per_fold": N_PLAC, "vol_scale": "EWMA lambda=0.94 of "
                        "cross-sectional mean square, forecast made at t-1", "c3_bootstrap": "200 x chunk bootstrap, 756-day chunks"},
           "a_ep_replication": {"max_abs_diff_vs_E4_published": maxdiff, "max_abs_diff_cholesky_vs_symmetric": maxdiff_rep,
                                "decades": rnd(ep_tab), "volscaled_decades": rnd(epv_tab), "market_share": rnd(mshare)},
           "b_identity": {"agreement": rnd(AG), "placebos": rnd(plac), "table_file": "results/V3_identity_table.json"},
           "b_supplement_prevdecade_antisym_strategy": rnd(PREV),
           "b_supplement_rolling_antisym_strategy_1990_2026": rnd(ROLL),
           "c2_spot_check": rnd(C2), "c3_spot_check": rnd(C3), "runtime_sec": round(time.time() - T0, 1)}
    core.save_json(out, "V3_verify_thermometer_identity")
    log(f"saved; n_variants={NVAR}")


if __name__ == "__main__":
    main()
