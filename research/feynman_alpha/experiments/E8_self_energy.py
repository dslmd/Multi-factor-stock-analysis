"""E8 -- SELF-ENERGY: 'dressed' vs 'bare' own propagators.

Physics picture
---------------
The observed own-autocorrelation of a stock (short-term reversal) is a *dressed* propagator
G = G0 + G0 Sigma G: the bare idiosyncratic dynamics G0 is dressed by the bath (market, industry).
Split the own past return into bath channels (market part, sub-industry part) and an amputated
residual and estimate each channel's propagator separately.  Exact per-period identity used below:
    G_dressed = sum_c w_c G_c ,   w_c = Cov_cs(part_c, own) / Var_cs(own)   (sum_c w_c = 1)
so the 'self-energy correction' is G_dressed - G_residual.

Parts
-----
(a) Stock level (Yahoo S&P1500, CURRENT constituents => survivorship-biased; 2000-2026).
    own = mkt + ind + res over the formation window, with betas from the trailing 252 trading days:
       mkt = b_m * sum r_m                                  (r_m = equal-weighted universe return)
       ind = b_s * sum (r_s - gamma r_m)                    (r_s = GICS sub-industry ex-self mean;
                                                             sector ex-self if < 3 valid peers)
       res = own - mkt - ind                                (intercept stays in the residual)
    (b_m = beta on r_m, gamma = beta of r_s on r_m, b_s = partial beta on the market-orthogonal
     peer return; Frisch-Waugh => b_s equals the coefficient on r_s in the joint regression.)
    Fama-MacBeth of next-period return on the parts; portfolios STR (-own), RES (-res),
    RES+IND (-res + ind), SE-FM (expanding past-only FM-coefficient forecast); 12-1 momentum split.
(b) PCA 'IR-mode removal' (Avellaneda-Lee style): residualize daily returns on the top-k PCs of the
    trailing-252d correlation matrix (refit monthly, past-only), weekly reversal on the residual's
    weekly sum, k in {0,1,3,5,10,15,25}; k chosen on the 2000-2007 design period (skip=1 Sharpe).
(c) Industry level (French 49 VW daily, 1963-2026): market-beta residual reversal (1w, 1m) vs
    industry momentum (12-1), plain vs residualized.
(d) Long/short legs, sector neutrality, large-cap subset, turnover, break-even and net Sharpe.

Propagator estimates are reported three ways: raw Fama-MacBeth means, standardised FM (per cs-SD) and
a pooled period-fixed-effect (variance-weighted) slope with Driscoll-Kraay t.  Raw FM slopes on the
market part are ill-conditioned (beta premium divided by a near-zero formation-window market return),
so the pooled estimator is the one used for the 'self-energy' identity and the SEFMpool forecast.
Extra variants: sector ex-self 'large bath' decomposition; partial rebalancing (w_t = 0.5 target_t +
0.5 w_{t-1}; added after the first run showed the residual signal still predicts at lag 1 week,
alpha=0.5 not tuned); top-500 dollar-volume subset; shuffled-GICS-label and random-signal placebos.

A-priori fixed choices: beta window 252d (>=200 valid obs), betas clipped to [-1, 4]; FM
regressors/targets winsorised 1/99%; rank weights ($1 long/$1 short); weekly = W-FRI weeks,
monthly = calendar months; skip in {0, 1 trading day}; stock design 2000-2007 / validation
2008-2026 / recent 2015-2026; industry design 1963-1989 / validation 1990-2026 / recent 2015-2026.

Run: cd research/feynman_alpha && timeout 1500 python3 experiments/E8_self_energy.py
     (~100 s, ~2.2 GB peak on the Yahoo panel; single-threaded BLAS)
CRSP re-run (survivorship-free, after src/build_crsp.py):
     python3 experiments/E8_self_energy.py --parts a,b --prefix crsp --stock-start 1993-01-01
     (needs roughly 10x the memory of the Yahoo run for a ~15k-column panel)
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"   # threaded BLAS thrashes on the shared 4-core box (eigh 252x252: 1.7 s vs 14 ms)
import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402

T0 = time.time()
FCOLS = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]
PPY = {"w": 52, "m": 12, "d": 252}
STOCK_PERIODS = {"full_2000_2026": ("2000-01-01", "2026-12-31"),
                 "design_2000_2007": ("2000-01-01", "2007-12-31"),
                 "valid_2008_2026": ("2008-01-01", "2026-12-31"),
                 "recent_2015_2026": ("2015-01-01", "2026-12-31")}
IND_PERIODS = {"full_1963_2026": ("1963-07-01", "2026-12-31"),
               "design_1963_1989": ("1963-07-01", "1989-12-31"),
               "valid_1990_2026": ("1990-01-01", "2026-12-31"),
               "recent_2015_2026": ("2015-01-01", "2026-12-31")}
VARIANTS = []      # every evaluated strategy definition (skip=0/1 are reporting variants, not counted twice)
RET = {}           # name -> {skip: realised-date-indexed return series}
BETA_CLIP = (-1.0, 4.0)
SIG_START = "2000-01-01"   # first stock-level formation date (set by --stock-start)


def pkey(prefix: str) -> str:
    """Name of the stock subperiod starting with `prefix` ('full' / 'design')."""
    return next(k for k in STOCK_PERIODS if k.startswith(prefix))
RNG = np.random.default_rng(20261230)


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


# ============================================================================ generic helpers
def period_end_pos(dates: pd.DatetimeIndex, rule: str) -> np.ndarray:
    """Integer positions of the last trading day of each W-FRI week / calendar month."""
    s = pd.Series(np.arange(len(dates)), index=dates)
    return s.resample(rule).last().dropna().astype(int).values


def csum0(X) -> np.ndarray:
    """Cumulative sum (float64) with a leading zero row; NaN -> 0.  Window (a, b] = C[b+1]-C[a+1]."""
    X = np.asarray(X)
    C = np.empty((X.shape[0] + 1,) + X.shape[1:], dtype=np.float64)
    C[0] = 0.0
    np.cumsum(np.nan_to_num(X, nan=0.0), axis=0, dtype=np.float64, out=C[1:])
    return C


def win(C, a, b):
    """Sum over the window of positions (a, b]  (a >= -1 enforced)."""
    a = np.maximum(np.asarray(a), -1)
    return C[np.asarray(b) + 1] - C[a + 1]


def hold_returns(Clog, Ccnt, pos, skip, T, full_window=False):
    """Rp[k] = compounded return over positions (pos[k-1]+skip, pos[k]+skip]; Rp[0] = NaN."""
    K = len(pos)
    out = np.full((K,) + Clog.shape[1:], np.nan)
    b = pos + skip
    a = np.r_[pos[0] - 1, pos[:-1]] + skip
    kk = np.where((np.arange(K) > 0) & (b < T))[0]
    lr = Clog[b[kk] + 1] - Clog[a[kk] + 1]
    n = Ccnt[b[kk] + 1] - Ccnt[a[kk] + 1]
    if full_window:
        need = (b[kk] - a[kk]).reshape((-1,) + (1,) * (lr.ndim - 1))
        okm = n >= need - 0.5
    else:
        okm = n > 0.5
    out[kk] = np.where(okm, np.expm1(lr), np.nan)
    return out


def factor_periods(dates, pos, skip):
    """Daily FF factors compounded over exactly the same holding windows as hold_returns."""
    F = core.factors("d").reindex(dates)[FCOLS]
    Fv = F.values
    Fp = hold_returns(csum0(np.log1p(Fv)), csum0(np.isfinite(Fv).astype(float)), pos, skip, len(dates),
                      full_window=True)
    return pd.DataFrame(Fp, index=dates[pos], columns=FCOLS)


def falpha(pr, Fp, ppy, extra=None):
    """FF5+UMD+STR alpha (NW t) on custom-window factors; `extra` = baseline strategy returns."""
    parts = [pr.rename("y"), Fp[FCOLS]]
    if extra is not None:
        parts.append(extra)
    df = pd.concat(parts, axis=1, join="inner").dropna()
    if len(df) < 30:
        return {"alpha_ann": np.nan, "alpha_t": np.nan, "n": int(len(df))}
    lags = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    X = sm.add_constant(df.drop(columns="y"))
    m = sm.OLS(df["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    out = {"alpha_ann": float(m.params["const"] * ppy), "alpha_t": float(m.tvalues["const"]),
           "r2": float(m.rsquared), "n": int(len(df))}
    if extra is None:
        out["betas"] = {c: round(float(m.params[c]), 3) for c in FCOLS}
    else:
        out["betas_baseline"] = {c: round(float(m.params[c]), 3) for c in extra.columns}
        out["t_baseline"] = {c: round(float(m.tvalues[c]), 2) for c in extra.columns}
    return out


def neutral_rank_weights(S: pd.DataFrame, codes: np.ndarray, min_group: int = 5) -> pd.DataFrame:
    """Ranks demeaned and divided by group size within each group (sector), scaled to sum|w|=2."""
    Sv = S.values
    W = np.full(Sv.shape, np.nan)
    for g in np.unique(codes):
        cols = np.where(codes == g)[0]
        Sg = Sv[:, cols]
        r = pd.DataFrame(Sg).rank(axis=1).values
        n = np.isfinite(Sg).sum(1, keepdims=True).astype(float)
        mu = np.nanmean(np.where(np.isfinite(r), r, np.nan), axis=1, keepdims=True) if n.max() > 0 else 0
        with np.errstate(invalid="ignore", divide="ignore"):
            rn = (r - mu) / n
        rn[(n < min_group).ravel()] = 0.0
        rn[~np.isfinite(Sg)] = np.nan
        W[:, cols] = rn
    W = pd.DataFrame(W, index=S.index, columns=S.columns)
    scale = W.abs().sum(axis=1) / 2.0
    W = W.div(scale.replace(0, np.nan), axis=0)
    W[S.notna().sum(axis=1) < 20] = np.nan
    return W


def evaluate(name, S, Rps, Fps, freq, periods, W=None, costs=(5, 10, 20), count=True):
    """Rank-weighted (unless W given) L/S on holding-return panels Rps[skip]; perf by subperiod."""
    if count:
        VARIANTS.append(name)
    if W is None:
        W = core.cs_rank_weights(S)
    out, RET[name] = {}, {}
    for skip, Rp in Rps.items():
        pr = core.portfolio_returns(W, Rp, skip=0)
        to = core.turnover(W.reindex(Rp.index), Rp)
        to_real = to.shift(1).reindex(pr.index)
        res = {}
        for pn, (a, b) in periods.items():
            x = pr.loc[a:b]
            if len(x) < 24:
                continue
            d = core.perf(x, freq, W=W, R=Rp, alpha=False)
            d["ff"] = falpha(x, Fps[skip], PPY[freq])
            for c in costs:
                net = x - c / 1e4 * to_real.loc[x.index].fillna(0)
                d[f"sharpe_net{c}"] = float(net.mean() / net.std() * np.sqrt(PPY[freq]))
            res[pn] = d
        out[f"skip{skip}"] = res
        RET[name][skip] = pr
    return out


def short_line(name, res, pkey):
    s = []
    for sk, r in res.items():
        d = r.get(pkey)
        if d is None:
            continue
        s.append(f"{sk}: SR={d['sharpe']:.2f} t={d['t_nw']:.2f} a={d['ff']['alpha_ann'] * 100:.2f}% "
                 f"ta={d['ff']['alpha_t']:.2f} TO={d.get('turnover_per_period', np.nan):.2f} "
                 f"BE={d.get('breakeven_bps', np.nan):.1f}bp SRn10={d.get('sharpe_net10', np.nan):.2f}")
    print(f"  {name:26s} [{pkey}] " + " | ".join(s), flush=True)


def incremental(name, base_names, Fps, freq, periods, skips=(0, 1)):
    """Alpha of strategy `name` after regressing on baseline strategies' returns + factors."""
    out = {}
    for sk in skips:
        if sk not in RET.get(name, {}):
            continue
        y = RET[name][sk]
        ex = pd.concat({b: RET[b][sk] for b in base_names}, axis=1)
        out[f"skip{sk}"] = {pn: falpha(y.loc[a:b], Fps[sk], PPY[freq], extra=ex.loc[a:b])
                            for pn, (a, b) in periods.items() if len(y.loc[a:b]) > 30}
    return out


def leg_perf(W, Rp, Fp, freq, periods):
    """Long leg minus EW universe and EW universe minus short leg (both legs renormalised to $1)."""
    Wn = W.reindex(Rp.index)
    Rf = Rp.shift(-1)
    mask = Wn.notna() & Rf.notna()
    univ = Rf.where(mask).mean(axis=1)
    Wl = Wn.clip(lower=0).where(mask)
    Ws = (-Wn.clip(upper=0)).where(mask)
    lw, sw = Wl.sum(axis=1), Ws.sum(axis=1)
    longx = (Wl * Rf).sum(axis=1, min_count=1) / lw.replace(0, np.nan) - univ
    shortx = univ - (Ws * Rf).sum(axis=1, min_count=1) / sw.replace(0, np.nan)
    out = {}
    for lab, s in (("long_minus_univ", longx), ("univ_minus_short", shortx)):
        s = s.iloc[:-1]
        s.index = Rp.index[1:]
        s = s.dropna()
        out[lab] = {}
        for pn, (a, b) in periods.items():
            x = s.loc[a:b]
            if len(x) < 24:
                continue
            d = core.perf(x, freq, alpha=False)
            d["ff"] = falpha(x, Fp, PPY[freq])
            out[lab][pn] = d
    return out


def winsor(x, q=0.01):
    lo, hi = np.quantile(x, [q, 1 - q])
    return np.clip(x, lo, hi)


def fama_macbeth(Y, Xs, names, labels, min_n=30, q=0.01):
    """Per-period cross-sectional OLS of Y[k] on [1, Xs[k]] (winsorised); returns coef DataFrame."""
    return fm_all(Y, Xs, names, labels, min_n=min_n, q=q)["raw"]


def fm_all(Y, Xs, names, labels, min_n=30, q=0.01):
    """One pass over periods: raw FM slopes, standardised FM slopes (per 1 cs-SD of each regressor)
    and the per-period moment matrices of within-period-demeaned data for the pooled (period fixed
    effects, variance-weighted) propagator estimator  beta = (sum_t X_t'X_t)^-1 sum_t X_t'y_t."""
    K, P = Y.shape[0], len(Xs)
    Braw = np.full((K, P + 1), np.nan)
    Bstd = np.full((K, P + 1), np.nan)
    XtX = np.zeros((K, P, P))
    Xty = np.zeros((K, P))
    ok = np.zeros(K, bool)
    for k in range(K):
        m = np.isfinite(Y[k])
        for X in Xs:
            m &= np.isfinite(X[k])
        n = int(m.sum())
        if n < min_n:
            continue
        y = winsor(Y[k][m], q) if q > 0 else Y[k][m]
        Xk = np.column_stack([winsor(X[k][m], q) if q > 0 else X[k][m] for X in Xs])
        one = np.ones((n, 1))
        Braw[k] = np.linalg.lstsq(np.hstack([one, Xk]), y, rcond=None)[0]
        Xc = Xk - Xk.mean(0)
        sd = Xc.std(0)
        if np.all(sd > 0):
            Bstd[k] = np.linalg.lstsq(np.hstack([one, Xc / sd]), y, rcond=None)[0]
        yc = y - y.mean()
        XtX[k] = Xc.T @ Xc
        Xty[k] = Xc.T @ yc
        ok[k] = True
    cols = ["const"] + list(names)
    return {"raw": pd.DataFrame(Braw, index=labels, columns=cols).dropna(),
            "std": pd.DataFrame(Bstd, index=labels, columns=cols).dropna(),
            "XtX": XtX, "Xty": Xty, "ok": ok, "labels": pd.DatetimeIndex(labels), "names": list(names)}


def _nw_cov(s):
    """Bartlett-kernel long-run covariance (sum, not mean) of the rows of s (T x P)."""
    T = len(s)
    L = int(np.floor(4 * (T / 100) ** (2 / 9)))
    S = s.T @ s
    for lag in range(1, L + 1):
        G = s[lag:].T @ s[:-lag]
        S = S + (1 - lag / (L + 1)) * (G + G.T)
    return S


def pooled_summary(F, periods, identity=True):
    """Pooled period-FE slopes with Driscoll-Kraay (NW over period scores) t-stats.  With
    identity=True also the pooled dressed slope on own = sum(parts) and the exact decomposition
    G_dressed = sum_c wbar_c G_c with variance-weighted shares wbar_c."""
    out = {}
    names = F["names"]
    for pn, (a, b) in periods.items():
        sel = F["ok"] & (F["labels"] >= pd.Timestamp(a)) & (F["labels"] <= pd.Timestamp(b))
        if sel.sum() < 20:
            continue
        XtX, Xty = F["XtX"][sel], F["Xty"][sel]
        H, g = XtX.sum(0), Xty.sum(0)
        beta = np.linalg.solve(H, g)
        sc = Xty - XtX @ beta
        Hi = np.linalg.inv(H)
        se = np.sqrt(np.diag(Hi @ _nw_cov(sc) @ Hi))
        d = {nm: {"coef": float(beta[j]), "t": float(beta[j] / se[j])} for j, nm in enumerate(names)}
        if identity and len(names) > 1:
            one = np.ones(len(names))
            h1 = np.einsum("i,tij,j->t", one, XtX, one)
            g1 = Xty @ one
            G = g1.sum() / h1.sum()
            s1 = (g1 - h1 * G)[:, None]
            tG = G / np.sqrt(_nw_cov(s1)[0, 0] / h1.sum() ** 2)
            w = (H @ one) / (one @ H @ one)
            d["identity"] = {"G_dressed": float(G), "G_dressed_t": float(tG),
                             **{f"w_{nm}": float(w[j]) for j, nm in enumerate(names)},
                             "gap": float(G - w @ beta)}
            if "res" in names:
                d["identity"]["self_energy_shift_G_dressed_minus_G_res"] = float(G - beta[names.index("res")])
        d["n_periods"] = int(sel.sum())
        out[pn] = d
    return out


def fm_report(F, periods, identity=True):
    return {"fm_raw": fm_summary(F["raw"], periods), "fm_std": fm_summary(F["std"], periods),
            "pooled_fe": pooled_summary(F, periods, identity=identity)}


def sefm_pooled(F, parts, minp):
    """Past-only forecast sum_c beta_c(t) part_c(t), beta = expanding pooled-FE slopes using only
    regressions whose target was realised by the formation date (regression k-1 for formation k)."""
    cX, cy, cn = np.cumsum(F["XtX"], 0), np.cumsum(F["Xty"], 0), np.cumsum(F["ok"])
    S = np.full(parts[0].shape, np.nan)
    for k in range(1, len(cn)):
        if cn[k - 1] < minp:
            continue
        beta = np.linalg.solve(cX[k - 1], cy[k - 1])
        S[k] = sum(beta[c] * parts[c][k] for c in range(len(parts)))
    return S


def smooth_weights(W: pd.DataFrame, alpha: float = 0.5) -> pd.DataFrame:
    """Partial rebalancing: w_t = alpha * target_t + (1 - alpha) * w_{t-1}, renormalised to sum|w|=2."""
    Wv = W.fillna(0.0).values
    live = W.notna().any(axis=1).values
    out = np.full(Wv.shape, np.nan)
    prev = np.zeros(Wv.shape[1])
    for t in range(len(Wv)):
        if not live[t]:
            prev = np.zeros(Wv.shape[1])
            continue
        cur = alpha * Wv[t] + (1 - alpha) * prev
        sc = np.abs(cur).sum() / 2
        cur = cur / sc if sc > 0 else cur
        out[t] = cur
        prev = cur
    return pd.DataFrame(out, index=W.index, columns=W.columns)


def annual_returns(name, skip=1):
    pr = RET[name][skip]
    return {str(y): round(float(v), 4) for y, v in pr.groupby(pr.index.year).sum().items()}


def fm_summary(B, periods):
    out = {}
    for pn, (a, b) in periods.items():
        x = B.loc[a:b]
        if len(x) < 20:
            continue
        out[pn] = {c: {"mean": float(x[c].mean()), "t": float(core.nw_tstat(x[c]))} for c in B.columns}
        out[pn]["n_periods"] = int(len(x))
    return out


def dressed_identity(Y, parts, names, labels, periods, min_n=30, q=0.01):
    """Per period: G_dressed (univariate slope on own = sum of winsorised parts), channel slopes
    G_c (joint regression) and shares w_c = cov(part_c, own)/var(own); identity G = sum w_c G_c."""
    rows = []
    for k in range(Y.shape[0]):
        m = np.isfinite(Y[k])
        for p in parts:
            m &= np.isfinite(p[k])
        if m.sum() < min_n:
            rows.append([np.nan] * (2 + 2 * len(parts)))
            continue
        y = winsor(Y[k][m], q)
        P = np.column_stack([winsor(p[k][m], q) for p in parts])
        own = P.sum(1)
        oc, Pc, yc = own - own.mean(), P - P.mean(0), y - y.mean()
        vo = oc @ oc
        G = (oc @ yc) / vo
        w = Pc.T @ oc / vo
        beta = np.linalg.lstsq(np.column_stack([np.ones(len(y)), P]), y, rcond=None)[0][1:]
        rows.append([G, *beta, *w, G - w @ beta])
    cols = ["G_dressed"] + [f"G_{n}" for n in names] + [f"w_{n}" for n in names] + ["identity_gap"]
    D = pd.DataFrame(rows, index=labels, columns=cols).dropna()
    out = {}
    for pn, (a, b) in periods.items():
        x = D.loc[a:b]
        if len(x) < 20:
            continue
        out[pn] = {c: {"mean": float(x[c].mean()), "t": float(core.nw_tstat(x[c]))} for c in cols}
        out[pn]["self_energy_shift_G_dressed_minus_G_res"] = float(x["G_dressed"].mean() - x["G_res"].mean())
    return out, D


def ic_stats(S, Rp, periods):
    ic = core.ic_series(S, Rp, skip=0)
    ic.index = pd.DatetimeIndex(pd.Series(Rp.index, index=Rp.index).shift(-1).reindex(ic.index).values)
    return {pn: {"mean_ic": float(ic.loc[a:b].mean()), "t": float(core.nw_tstat(ic.loc[a:b]))}
            for pn, (a, b) in periods.items() if len(ic.loc[a:b]) > 20}


def mask_before(S: pd.DataFrame, start: str) -> pd.DataFrame:
    S = S.copy()
    S.loc[:pd.Timestamp(start) - pd.Timedelta(days=1)] = np.nan
    return S


# ============================================================================ (a) stock decomposition
def ex_self_group_mean(X0, V, codes):
    G = np.zeros((len(codes), codes.max() + 1), np.float32)
    G[np.arange(len(codes)), codes] = 1.0
    S, C = X0 @ G, V @ G
    ps = S[:, codes] - X0
    pc = C[:, codes] - V
    with np.errstate(invalid="ignore", divide="ignore"):
        m = ps / pc
    return m.astype(np.float32), pc


def stock_decomposition(Rv, sub_codes, sec_codes, pos_sets, L=252, min_obs=200, shuffle_groups=False):
    """Peer returns, rolling betas at formation positions and window parts.

    pos_sets: dict name -> (positions of formation dates, list of (label, a_offset, b_offset)) where the
    formation window for row k is (pos[k - a_offset], pos[k - b_offset]].
    Returns betas per position set and parts dict[(set, label)] -> (own, mkt, ind, res, nvalid)."""
    T, N = Rv.shape
    V = np.isfinite(Rv).astype(np.float32)
    X0 = np.nan_to_num(Rv, nan=0.0).astype(np.float32)
    if shuffle_groups:     # placebo: random peer groups with the same size distribution
        sub_codes = RNG.permutation(sub_codes)
        sec_codes = RNG.permutation(sec_codes)
    ms, pcs = ex_self_group_mean(X0, V, sub_codes)
    mc, pcc = ex_self_group_mean(X0, V, sec_codes)
    rs = np.where(pcs >= 3, ms, np.where(pcc >= 3, mc, np.nan)).astype(np.float32)
    frac_sub = float(np.nanmean(np.where(V > 0, (pcs >= 3), np.nan)))
    del ms, mc, pcs, pcc
    rm = (X0.sum(1, dtype=np.float64) / np.maximum(V.sum(1, dtype=np.float64), 1)).astype(np.float32)
    v = (V > 0) & np.isfinite(rs)
    vf = v.astype(np.float32)
    ri0 = np.where(v, X0, 0).astype(np.float32)
    rs0 = np.where(v, np.nan_to_num(rs), 0).astype(np.float32)
    del rs
    rmb = rm[:, None]
    pa = np.unique(np.concatenate([p for p, _ in pos_sets.values()]))
    mom = {}
    for key, fn in (("n", lambda: vf), ("Sx", lambda: vf * rmb), ("Sxx", lambda: vf * rmb * rmb),
                    ("Sy", lambda: ri0), ("Sxy", lambda: ri0 * rmb), ("Sz", lambda: rs0),
                    ("Szz", lambda: rs0 * rs0), ("Sxz", lambda: rs0 * rmb), ("Syz", lambda: ri0 * rs0)):
        C = csum0(fn())
        mom[key] = C[pa + 1] - C[np.maximum(pa + 1 - L, 0)]
        del C
    n = mom["n"]
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, my, mz = mom["Sx"] / n, mom["Sy"] / n, mom["Sz"] / n
        var_m = mom["Sxx"] / n - mx * mx
        cov_im = mom["Sxy"] / n - mx * my
        cov_sm = mom["Sxz"] / n - mx * mz
        var_s = mom["Szz"] / n - mz * mz
        cov_is = mom["Syz"] / n - my * mz
        b_m = cov_im / var_m
        gam = cov_sm / var_m
        b_s = (cov_is - gam * cov_im) / (var_s - gam * cov_sm)
    bad = (n < min_obs) | ~np.isfinite(b_m) | ~np.isfinite(b_s) | ~np.isfinite(gam)
    b_m, gam, b_s = (np.where(bad, np.nan, np.clip(x, *BETA_CLIP)) for x in (b_m, gam, b_s))
    del mom
    # window sums
    Cr, Cm, Cs, Cn = csum0(ri0), csum0(vf * rmb), csum0(rs0), csum0(vf)
    parts = {}
    betas = {}
    for sname, (pos, windows) in pos_sets.items():
        rows = np.searchsorted(pa, pos)
        bm, gm, bs = b_m[rows], gam[rows], b_s[rows]
        betas[sname] = (bm, gm, bs)
        K = len(pos)
        for lab, ao, bo in windows:
            ka = np.arange(K) - ao
            kb = np.arange(K) - bo
            okr = (ka >= 0) & (kb >= 0)
            a_pos = np.where(okr, pos[np.clip(ka, 0, K - 1)], 0)
            b_pos = np.where(okr, pos[np.clip(kb, 0, K - 1)], 0)
            own = win(Cr, a_pos, b_pos)
            sm_ = win(Cm, a_pos, b_pos)
            ss_ = win(Cs, a_pos, b_pos)
            nv = win(Cn, a_pos, b_pos)
            mkt = bm * sm_
            ind = bs * (ss_ - gm * sm_)
            res = own - mkt - ind
            for X in (own, mkt, ind, res):
                X[~okr] = np.nan
                X[~np.isfinite(bm)] = np.nan
            parts[(sname, lab)] = {"own": own, "mkt": mkt, "ind": ind, "res": res, "nv": nv}
    del Cr, Cm, Cs, Cn
    return parts, betas, rm, frac_sub


def load_stock_panel(prefix="stk", start="1998-01-01"):
    """Daily return panel + universe (GICS sector / sub-industry for Yahoo 'stk'; FF12 / FF49 for 'crsp')."""
    R = core.load(f"{prefix}_ret_d").loc[start:]
    R.columns = R.columns.astype(str)
    uni = pd.read_csv(core.CLEAN / f"{prefix}_universe.csv", index_col=0)
    uni.index = uni.index.astype(str)
    uni = uni.reindex(R.columns)

    def codes(col):
        c = pd.factorize(uni[col])[0]
        miss = c < 0                       # unknown group -> singleton groups (no peers)
        c[miss] = c.max() + 1 + np.arange(miss.sum())
        return c
    return R, uni, codes("sector"), codes("subindustry")


def stock_part(out, run_placebo=True, prefix="stk"):
    log(f"(a) loading {prefix} panel")
    R, uni, sec_codes, sub_codes = load_stock_panel(
        prefix, start=str((pd.Timestamp(SIG_START) - pd.DateOffset(years=2)).date()))
    dates, tick = R.index, R.columns
    T, N = R.shape
    Rv = R.values.astype(np.float32)
    del R
    pw = period_end_pos(dates, "W-FRI")
    pm = period_end_pos(dates, "ME")
    dw, dm = dates[pw], dates[pm]
    pos_sets = {"w": (pw, [("1w", 1, 0)]),
                "m": (pm, [("1m", 1, 0), ("12_1", 12, 1)])}
    parts, betas, rm, frac_sub = stock_decomposition(Rv, sub_codes, sec_codes, pos_sets)
    log(f"(a) decomposition done; share of stock-days with sub-industry peers (>=3): {frac_sub:.3f}")

    # holding returns and factor windows
    Clog = csum0(np.log1p(Rv))
    Ccnt = csum0(np.isfinite(Rv).astype(np.float32))
    Rps_w = {s: pd.DataFrame(hold_returns(Clog, Ccnt, pw, s, T), index=dw, columns=tick) for s in (0, 1)}
    Rps_m = {s: pd.DataFrame(hold_returns(Clog, Ccnt, pm, s, T), index=dm, columns=tick) for s in (0, 1)}
    del Clog, Ccnt
    Fps_w = {s: factor_periods(dates, pw, s) for s in (0, 1)}
    Fps_m = {s: factor_periods(dates, pm, s) for s in (0, 1)}

    # trailing 63d dollar volume for a large-cap (top-500 liquidity) subset
    dv = core.load(f"{prefix}_dollarvol_d")
    dv.columns = dv.columns.astype(str)
    dv = dv.reindex(index=dates, columns=tick).values.astype(np.float32)
    Cdv, Cdn = csum0(dv), csum0(np.isfinite(dv).astype(np.float32))
    del dv
    adv_w = win(Cdv, pw - 63, pw) / np.maximum(win(Cdn, pw - 63, pw), 1)
    del Cdv, Cdn
    adv_rank_w = pd.DataFrame(adv_w, index=dw, columns=tick).rank(axis=1, ascending=False)

    A = {}
    A["universe"] = {"prefix": prefix, "n_stocks_total": int(N), "share_stockdays_subindustry_peer": frac_sub,
                     "note": ("Current S&P1500 constituents only (survivorship + look-ahead membership)."
                              if prefix == "stk" else "CRSP panel")}
    pw1, pm1, pm12 = parts[("w", "1w")], parts[("m", "1m")], parts[("m", "12_1")]
    for P, nmin in ((pw1, 3), (pm1, 15), (pm12, 200)):
        bad = P["nv"] < nmin
        for c in ("own", "mkt", "ind", "res"):
            P[c][bad] = np.nan
    cnt = pd.Series(np.isfinite(pw1["res"]).sum(1), index=dw).loc[SIG_START:]
    A["universe"]["avg_stocks_with_signal_by_year"] = {str(y): int(v) for y, v in cnt.groupby(cnt.index.year).mean().items()}

    def cs_std(P, d):
        sel = d >= SIG_START
        return {c: float(np.nanmean(np.nanstd(P[c][sel], axis=1))) for c in ("own", "mkt", "ind", "res")}
    A["cs_std_parts"] = {"w_1w": cs_std(pw1, dw), "m_1m": cs_std(pm1, dm), "m_12_1": cs_std(pm12, dm)}

    # ---------------------------------------------------------------- Fama-MacBeth / pooled propagators
    lab_w = dw[1:].append(pd.DatetimeIndex([dw[-1] + pd.Timedelta(days=7)]))
    lab_m = dm[1:].append(pd.DatetimeIndex([dm[-1] + pd.offsets.MonthEnd(1)]))
    sel_w, sel_m = (dw >= SIG_START)[:, None], (dm >= SIG_START)[:, None]
    FM, Facc = {}, {}
    for sk in (0, 1):
        Ywn = np.where(sel_w, Rps_w[sk].shift(-1).values, np.nan)
        Ymn = np.where(sel_m, Rps_m[sk].shift(-1).values, np.nan)
        f = {}
        f["w_dressed_own"] = fm_report(fm_all(Ywn, [pw1["own"]], ["own"], lab_w), STOCK_PERIODS, identity=False)
        Fw = fm_all(Ywn, [pw1["mkt"], pw1["ind"], pw1["res"]], ["mkt", "ind", "res"], lab_w)
        f["w_joint_parts"] = fm_report(Fw, STOCK_PERIODS)
        f["w_identity_rawFM"], _ = dressed_identity(Ywn, [pw1["mkt"], pw1["ind"], pw1["res"]],
                                                    ["mkt", "ind", "res"], lab_w, STOCK_PERIODS)
        f["m_dressed_own"] = fm_report(fm_all(Ymn, [pm1["own"]], ["own"], lab_m), STOCK_PERIODS, identity=False)
        Fm = fm_all(Ymn, [pm1["mkt"], pm1["ind"], pm1["res"]], ["mkt", "ind", "res"], lab_m)
        f["m_joint_parts_1m"] = fm_report(Fm, STOCK_PERIODS)
        f["m_identity_1m_rawFM"], _ = dressed_identity(Ymn, [pm1["mkt"], pm1["ind"], pm1["res"]],
                                                       ["mkt", "ind", "res"], lab_m, STOCK_PERIODS)
        f["m_dressed_own12"] = fm_report(fm_all(Ymn, [pm12["own"]], ["own12"], lab_m), STOCK_PERIODS,
                                         identity=False)
        f["m_joint_parts_12_1"] = fm_report(fm_all(Ymn, [pm12["mkt"], pm12["ind"], pm12["res"]],
                                                   ["mkt", "ind", "res"], lab_m), STOCK_PERIODS)
        f["m_joint_all6"] = fm_report(fm_all(Ymn, [pm1["mkt"], pm1["ind"], pm1["res"], pm12["mkt"], pm12["ind"],
                                                   pm12["res"]], ["mkt", "ind", "res", "mkt12", "ind12", "res12"],
                                             lab_m), STOCK_PERIODS, identity=False)
        FM[f"skip{sk}"] = f
        Facc[sk] = (Fw, Fm)
    A["fama_macbeth"] = FM
    for key in ("w_joint_parts", "m_joint_parts_1m", "m_joint_parts_12_1"):
        for est in ("pooled_fe", "fm_std"):
            x = FM["skip1"][key][est]["valid_2008_2026"]
            log(f"(a) {est} skip1 {key} valid: " + " ".join(
                f"{c}={x[c].get('coef', x[c].get('mean')):.4f}(t={x[c]['t']:.1f})" for c in ("mkt", "ind", "res")))
        idn = FM["skip1"][key]["pooled_fe"]["valid_2008_2026"].get("identity")
        if idn:
            log(f"    pooled identity: G_dressed={idn['G_dressed']:.4f}(t={idn['G_dressed_t']:.1f}) "
                + " ".join(f"{c}={idn[c]:.2f}" for c in idn if c.startswith("w_")) + f" gap={idn['gap']:.1e}")

    # ---------------------------------------------------------------- signals
    def DFw(x):
        return mask_before(pd.DataFrame(x, index=dw, columns=tick), SIG_START)

    def DFm(x):
        return mask_before(pd.DataFrame(x, index=dm, columns=tick), SIG_START)

    def se_fm_raw(Bf, P, dates_f, names=("mkt", "ind", "res"), minp=52):
        """(first attempt, kept for honesty) expanding mean of RAW FM slopes x current parts."""
        Bexp = Bf[list(names)].expanding(min_periods=minp).mean().reindex(dates_f)
        S = np.zeros_like(P["own"])
        for c in names:
            S = S + Bexp[c].values[:, None] * P[c]
        return S

    Fw0, Fm0 = Facc[0]
    sig_w = {"STR_w": DFw(-pw1["own"]), "RES_w": DFw(-pw1["res"]), "RESIND_w": DFw(-pw1["res"] + pw1["ind"]),
             "IND_w": DFw(pw1["ind"]), "SEFM_w": DFw(se_fm_raw(Fw0["raw"], pw1, dw, minp=104)),
             "SEFMpool_w": DFw(sefm_pooled(Fw0, [pw1["mkt"], pw1["ind"], pw1["res"]], minp=104))}
    sig_m = {"STR_m": DFm(-pm1["own"]), "RES_m": DFm(-pm1["res"]), "RESIND_m": DFm(-pm1["res"] + pm1["ind"]),
             "IND_m": DFm(pm1["ind"]), "SEFM_m": DFm(se_fm_raw(Fm0["raw"], pm1, dm, minp=24)),
             "SEFMpool_m": DFm(sefm_pooled(Fm0, [pm1["mkt"], pm1["ind"], pm1["res"]], minp=24)),
             "MOM12_m": DFm(pm12["own"]), "RESMOM12_m": DFm(pm12["res"]), "INDMOM12_m": DFm(pm12["ind"])}
    okw = np.isfinite(pw1["res"]) & np.isfinite(pw1["ind"])
    okm = np.isfinite(pm1["res"]) & np.isfinite(pm1["ind"])
    ok12 = np.isfinite(pm12["res"]) & np.isfinite(pm12["ind"])
    for k in sig_w:
        sig_w[k] = sig_w[k].where(okw)
    for k in sig_m:
        sig_m[k] = sig_m[k].where(ok12 if k.endswith("12_m") else okm)

    PORT, IC = {}, {}
    log("(a) weekly portfolios (validation 2008-2026 lines)")
    for k, S in sig_w.items():
        PORT[k] = evaluate(k, S, Rps_w, Fps_w, "w", STOCK_PERIODS)
        IC[k] = ic_stats(S, Rps_w[1], STOCK_PERIODS)
        short_line(k, PORT[k], "valid_2008_2026")
    log("(a) monthly portfolios")
    for k, S in sig_m.items():
        PORT[k] = evaluate(k, S, Rps_m, Fps_m, "m", STOCK_PERIODS)
        IC[k] = ic_stats(S, Rps_m[1], STOCK_PERIODS)
        short_line(k, PORT[k], "valid_2008_2026")

    # ---------------------------------------------------------------- large bath: sector ex-self peers
    log("(a) large-bath variant: GICS sector ex-self as the industry channel")
    parts_s, _, _, _ = stock_decomposition(Rv, sec_codes, sec_codes, {"w": (pw, [("1w", 1, 0)]),
                                                                     "m": (pm, [("1m", 1, 0)])})
    ps_w, ps_m = parts_s[("w", "1w")], parts_s[("m", "1m")]
    for P, nmin in ((ps_w, 3), (ps_m, 15)):
        for c in ("own", "mkt", "ind", "res"):
            P[c][P["nv"] < nmin] = np.nan
    SB = {}
    for sk in (0, 1):
        Ywn = np.where(sel_w, Rps_w[sk].shift(-1).values, np.nan)
        Ymn = np.where(sel_m, Rps_m[sk].shift(-1).values, np.nan)
        SB[f"skip{sk}"] = {
            "w_joint_parts": fm_report(fm_all(Ywn, [ps_w["mkt"], ps_w["ind"], ps_w["res"]], ["mkt", "ind", "res"],
                                              lab_w), STOCK_PERIODS),
            "m_joint_parts_1m": fm_report(fm_all(Ymn, [ps_m["mkt"], ps_m["ind"], ps_m["res"]],
                                                 ["mkt", "ind", "res"], lab_m), STOCK_PERIODS)}
    for key in ("w_joint_parts", "m_joint_parts_1m"):
        x = SB["skip1"][key]["pooled_fe"]["valid_2008_2026"]
        log(f"(a) sector-bath pooled skip1 {key} valid: " + " ".join(
            f"{c}={x[c]['coef']:.4f}(t={x[c]['t']:.1f})" for c in ("mkt", "ind", "res")))
    oks = np.isfinite(ps_w["res"]) & np.isfinite(ps_w["ind"])
    sig_sb = {"INDSEC_w": DFw(ps_w["ind"]).where(oks), "RESSEC_w": DFw(-ps_w["res"]).where(oks),
              "RESINDSEC_w": DFw(-ps_w["res"] + ps_w["ind"]).where(oks)}
    for k, S in sig_sb.items():
        PORT[k] = evaluate(k, S, Rps_w, Fps_w, "w", STOCK_PERIODS)
        short_line(k, PORT[k], "valid_2008_2026")
    oksm = np.isfinite(ps_m["ind"])
    PORT["INDSEC_m"] = evaluate("INDSEC_m", DFm(ps_m["ind"]).where(oksm), Rps_m, Fps_m, "m", STOCK_PERIODS)
    short_line("INDSEC_m", PORT["INDSEC_m"], "valid_2008_2026")
    A["sector_bath"] = SB
    del parts_s, ps_w, ps_m

    # ---------------------------------------------------------------- (d) neutrality, large caps, legs, smoothing
    log("(d) sector-neutral, large-cap (top-500 ADV), partial rebalancing, legs")
    for k in ("STR_w", "RES_w", "RESIND_w"):
        nm = k + "_secneu"
        PORT[nm] = evaluate(nm, sig_w[k], Rps_w, Fps_w, "w", STOCK_PERIODS,
                            W=neutral_rank_weights(sig_w[k], sec_codes))
        short_line(nm, PORT[nm], "valid_2008_2026")
        nm = k + "_top500"
        PORT[nm] = evaluate(nm, sig_w[k].where(adv_rank_w <= 500), Rps_w, Fps_w, "w", STOCK_PERIODS)
        short_line(nm, PORT[nm], "valid_2008_2026")
    nm = "RES_w_top500_smooth50"
    PORT[nm] = evaluate(nm, None, Rps_w, Fps_w, "w", STOCK_PERIODS,
                        W=smooth_weights(core.cs_rank_weights(sig_w["RES_w"].where(adv_rank_w <= 500)), 0.5))
    short_line(nm, PORT[nm], "valid_2008_2026")
    for k in ("STR_w", "RES_w"):
        nm = k + "_smooth50"
        PORT[nm] = evaluate(nm, None, Rps_w, Fps_w, "w", STOCK_PERIODS,
                            W=smooth_weights(core.cs_rank_weights(sig_w[k]), 0.5))
        short_line(nm, PORT[nm], "valid_2008_2026")
    for k in ("STR_m", "RES_m", "RESIND_m"):
        nm = k + "_secneu"
        PORT[nm] = evaluate(nm, sig_m[k], Rps_m, Fps_m, "m", STOCK_PERIODS,
                            W=neutral_rank_weights(sig_m[k], sec_codes))
        short_line(nm, PORT[nm], "valid_2008_2026")
    LEGS = {}
    for k in ("STR_w", "RES_w", "RESIND_w"):
        LEGS[k] = {f"skip{s}": leg_perf(core.cs_rank_weights(sig_w[k]), Rps_w[s], Fps_w[s], "w", STOCK_PERIODS)
                   for s in (0, 1)}
    for k in ("STR_m", "RES_m", "RESIND_m", "RESMOM12_m", "INDMOM12_m"):
        LEGS[k] = {f"skip{s}": leg_perf(core.cs_rank_weights(sig_m[k]), Rps_m[s], Fps_m[s], "m", STOCK_PERIODS)
                   for s in (0, 1)}
    for k in ("STR_w", "RES_w", "RESIND_w", "RES_m"):
        x = LEGS[k]["skip1"]
        lu, us = x["long_minus_univ"]["valid_2008_2026"], x["univ_minus_short"]["valid_2008_2026"]
        print(f"  legs {k:9s} skip1 valid: long-univ SR={lu['sharpe']:.2f} a={lu['ff']['alpha_ann'] * 100:.2f}% "
              f"(t={lu['ff']['alpha_t']:.1f}) | univ-short SR={us['sharpe']:.2f} a={us['ff']['alpha_ann'] * 100:.2f}% "
              f"(t={us['ff']['alpha_t']:.1f})", flush=True)

    # ---------------------------------------------------------------- incremental alpha
    pairs_w = [("RES_w", ["STR_w"]), ("RESIND_w", ["STR_w"]), ("RESIND_w", ["RES_w"]), ("IND_w", ["RES_w"]),
               ("SEFMpool_w", ["RES_w"]), ("SEFMpool_w", ["RESIND_w"]), ("STR_w", ["RES_w"]),
               ("RES_w", ["STR_w_secneu"]), ("RESSEC_w", ["STR_w"]), ("RES_w", ["RESSEC_w"]),
               ("RESINDSEC_w", ["RESSEC_w"]), ("INDSEC_w", ["RESSEC_w"])]
    pairs_m = [("RES_m", ["STR_m"]), ("RESIND_m", ["RES_m"]), ("RESIND_m", ["STR_m"]), ("SEFMpool_m", ["RES_m"]),
               ("RESMOM12_m", ["MOM12_m"]), ("INDMOM12_m", ["MOM12_m"]), ("MOM12_m", ["RESMOM12_m"]),
               ("INDMOM12_m", ["RESMOM12_m"])]
    INC = {}
    for nm, base in pairs_w:
        INC[f"{nm}|{'+'.join(base)}"] = incremental(nm, base, Fps_w, "w", STOCK_PERIODS)
    for nm, base in pairs_m:
        INC[f"{nm}|{'+'.join(base)}"] = incremental(nm, base, Fps_m, "m", STOCK_PERIODS)
    for k, v in INC.items():
        x = v.get("skip1", {}).get("valid_2008_2026", {})
        print(f"  incr {k:24s} skip1 valid: a={x.get('alpha_ann', np.nan) * 100:.2f}% t={x.get('alpha_t', np.nan):.2f}",
              flush=True)

    # ---------------------------------------------------------------- placebos
    PLA = {}
    Srand = pd.DataFrame(RNG.standard_normal(sig_w["STR_w"].shape), index=dw, columns=tick).where(sig_w["STR_w"].notna())
    PLA["random_signal_w"] = evaluate("PLACEBO_random_w", Srand, Rps_w, Fps_w, "w", STOCK_PERIODS, count=False)
    short_line("PLACEBO_random_w", PLA["random_signal_w"], pkey("full"))
    PLA["STR_w_lagged_1wk"] = evaluate("PLACEBO_STR_w_lag1", sig_w["STR_w"].shift(1), Rps_w, Fps_w, "w",
                                       STOCK_PERIODS, count=False)
    short_line("PLACEBO_STR_w_lag1wk", PLA["STR_w_lagged_1wk"], pkey("full"))
    PLA["RES_w_lagged_1wk"] = evaluate("PLACEBO_RES_w_lag1", sig_w["RES_w"].shift(1), Rps_w, Fps_w, "w",
                                       STOCK_PERIODS, count=False)
    short_line("PLACEBO_RES_w_lag1wk", PLA["RES_w_lagged_1wk"], pkey("full"))
    if run_placebo:
        log("(a) placebo: random peer groups (shuffled GICS labels)")
        parts_p, _, _, _ = stock_decomposition(Rv, sub_codes, sec_codes, {"w": (pw, [("1w", 1, 0)])},
                                               shuffle_groups=True)
        pp = parts_p[("w", "1w")]
        for c in ("own", "mkt", "ind", "res"):
            pp[c][pp["nv"] < 3] = np.nan
        Ywn = np.where(sel_w, Rps_w[1].shift(-1).values, np.nan)
        PLA["shuffled_groups_fm_w_skip1"] = fm_report(fm_all(Ywn, [pp["mkt"], pp["ind"], pp["res"]],
                                                             ["mkt", "ind", "res"], lab_w), STOCK_PERIODS)
        okp = np.isfinite(pp["res"]) & np.isfinite(pp["ind"])
        PLA["shuffled_groups_RES_w"] = evaluate("PLACEBO_shuffled_RES_w", DFw(-pp["res"]).where(okp), Rps_w, Fps_w,
                                                "w", STOCK_PERIODS, count=False)
        PLA["shuffled_groups_IND_w"] = evaluate("PLACEBO_shuffled_IND_w", DFw(pp["ind"]).where(okp), Rps_w, Fps_w,
                                                "w", STOCK_PERIODS, count=False)
        x = PLA["shuffled_groups_fm_w_skip1"]["pooled_fe"]["valid_2008_2026"]
        log("(a) shuffled-groups pooled skip1 valid: " + " ".join(f"{c}={x[c]['coef']:.4f}(t={x[c]['t']:.1f})"
                                                                  for c in ("mkt", "ind", "res")))
        short_line("PLACEBO_shuffled_RES_w", PLA["shuffled_groups_RES_w"], "valid_2008_2026")
        short_line("PLACEBO_shuffled_IND_w", PLA["shuffled_groups_IND_w"], "valid_2008_2026")
        del parts_p, pp
    A.update({"portfolios": PORT, "ic": IC, "legs": LEGS, "incremental": INC, "placebo": PLA})
    out["a_stock"] = A
    return {"Rv": Rv, "dates": dates, "tick": tick, "pw": pw, "pm": pm, "Rps_w": Rps_w, "Fps_w": Fps_w,
            "sec_codes": sec_codes}


# ============================================================================ (b) PCA IR-mode removal
def pca_weekly_residual_sums(Rv, pm, pw, ks, window=252, min_frac=0.9, start_pos=0):
    """Rolling (monthly refit) PCA of the trailing correlation matrix; out-of-sample residual returns
    r - sum_j beta_ij F_j (F = eigen-portfolio returns, beta_i = sigma_i v_i) summed within weeks."""
    T, N = Rv.shape
    kmax = max(ks)
    pid = np.searchsorted(pw, np.arange(T), side="left")
    sums = {k: np.zeros((len(pw), N), np.float32) for k in ks}
    cnt = np.zeros((len(pw), N), np.int16)
    var_expl = {k: [] for k in ks}
    nstocks = []
    for j in range(len(pm)):
        m = pm[j]
        if m - window + 1 < 0 or m < start_pos:
            continue
        m_next = pm[j + 1] if j + 1 < len(pm) else T - 1
        if m_next <= m:
            continue
        Xw = Rv[m - window + 1:m + 1]
        ok = np.isfinite(Xw).mean(0) >= min_frac
        okidx = np.where(ok)[0]
        Xw = Xw[:, ok].astype(np.float64)
        mu = np.nanmean(Xw, 0)
        sd = np.nanstd(Xw, 0)
        sd[sd <= 0] = np.nan
        Z = np.nan_to_num((Xw - mu) / sd)
        G = Z @ Z.T
        lam, U = np.linalg.eigh(G)
        lam, U = lam[::-1][:kmax], U[:, ::-1][:, :kmax]
        Vk = Z.T @ U / np.sqrt(np.maximum(lam, 1e-12))
        tr = float(np.sum(Z * Z))
        for k in ks:
            var_expl[k].append(float(lam[:k].sum() / tr) if k > 0 else 0.0)
        nstocks.append(int(ok.sum()))
        days = np.arange(m + 1, m_next + 1)
        Ro = Rv[days][:, ok].astype(np.float64)
        valid = np.isfinite(Ro)
        Zo = np.nan_to_num(Ro / sd)
        P = Zo @ Vk
        pids = pid[days]
        for u in np.unique(pids):
            sel = pids == u
            cnt[u, okidx] += valid[sel].sum(0).astype(np.int16)
        for k in ks:
            E = Zo - P[:, :k] @ Vk[:, :k].T if k > 0 else Zo.copy()
            E = np.where(valid, E * np.nan_to_num(sd), 0.0)
            for u in np.unique(pids):
                sel = pids == u
                sums[k][u, okidx] += E[sel].sum(0).astype(np.float32)
    for k in ks:
        sums[k][cnt < 3] = np.nan
    return sums, cnt, {k: float(np.mean(v)) for k, v in var_expl.items()}, float(np.mean(nstocks))


def pca_part(out, S):
    Rv, dates, tick, pw, pm = S["Rv"], S["dates"], S["tick"], S["pw"], S["pm"]
    Rps_w, Fps_w = S["Rps_w"], S["Fps_w"]
    dw = dates[pw]
    ks = [0, 1, 3, 5, 10, 15, 25]
    log("(b) rolling PCA residuals")
    start_pos = int(np.searchsorted(dates, pd.Timestamp(SIG_START) - pd.DateOffset(months=13)))
    sums, cnt, vexpl, nst = pca_weekly_residual_sums(Rv, pm, pw, ks, start_pos=start_pos)
    log(f"(b) PCA done: avg stocks per refit {nst:.0f}; var explained by k: "
        + " ".join(f"{k}:{v:.2f}" for k, v in vexpl.items()))
    B = {"ks": ks, "var_explained": vexpl, "avg_stocks_per_refit": nst, "by_k": {}}
    common = np.isfinite(sums[0])
    for k in ks:
        common &= np.isfinite(sums[k])
    own = sums[0]
    lab_w = dw[1:].append(pd.DatetimeIndex([dw[-1] + pd.Timedelta(days=7)]))
    for k in ks:
        nm = f"PCA{k}_w"
        Sk = mask_before(pd.DataFrame(-sums[k], index=dw, columns=tick), SIG_START).where(common)
        res = evaluate(nm, Sk, Rps_w, Fps_w, "w", STOCK_PERIODS)
        fm = {}
        for sk in (0, 1):
            Y = np.where((dw >= SIG_START)[:, None], Rps_w[sk].shift(-1).values, np.nan)
            Y = np.where(common, Y, np.nan)
            if k == 0:
                Fk = fm_all(Y, [own], ["res"], lab_w)
            else:
                Fk = fm_all(Y, [own - sums[k], sums[k]], ["ir_modes", "res"], lab_w)
            fm[f"skip{sk}"] = fm_report(Fk, STOCK_PERIODS, identity=(k > 0))
        csd = float(np.nanmean(np.nanstd(np.where(common, sums[k], np.nan)[dw >= SIG_START], axis=1)))
        B["by_k"][str(k)] = {"perf": res, "fm": fm, "cs_std_signal": csd,
                             "ic": ic_stats(Sk, Rps_w[1], STOCK_PERIODS)}
        short_line(nm, res, "valid_2008_2026")
        x = fm["skip1"]["pooled_fe"]["valid_2008_2026"]
        print(f"      pooled skip1 valid: G0(res)={x['res']['coef']:.4f}(t={x['res']['t']:.1f})"
              + (f" G(IR modes)={x['ir_modes']['coef']:.4f}(t={x['ir_modes']['t']:.1f})" if k > 0 else ""),
              flush=True)
    # choose k on the design period (formation 2000-2007): skip=1 Sharpe
    des = {k: B["by_k"][str(k)]["perf"]["skip1"][pkey("design")]["sharpe"] for k in ks if k > 0}
    kstar = max(des, key=des.get)
    B["design_sharpe_skip1"] = des
    B["k_star"] = int(kstar)
    log(f"(b) design-chosen k* = {kstar} (design skip1 Sharpe {des[kstar]:.2f})")
    # (d) for k*: sector neutral, top-500 liquidity, legs, vol-scaled s-score variant, incremental
    nm = f"PCA{kstar}_w"
    Sk = mask_before(pd.DataFrame(-sums[kstar], index=dw, columns=tick), SIG_START).where(common)
    B["kstar_secneu"] = evaluate(nm + "_secneu", Sk, Rps_w, Fps_w, "w", STOCK_PERIODS,
                                 W=neutral_rank_weights(Sk, S["sec_codes"]))
    short_line(nm + "_secneu", B["kstar_secneu"], "valid_2008_2026")
    B["kstar_legs"] = {f"skip{s}": leg_perf(core.cs_rank_weights(Sk), Rps_w[s], Fps_w[s], "w", STOCK_PERIODS)
                       for s in (0, 1)}
    B["kstar_smooth50"] = evaluate(nm + "_smooth50", None, Rps_w, Fps_w, "w", STOCK_PERIODS,
                                   W=smooth_weights(core.cs_rank_weights(Sk), 0.5))
    short_line(nm + "_smooth50", B["kstar_smooth50"], "valid_2008_2026")
    B["incremental"] = {f"{nm}|STR_w": incremental(nm, ["STR_w"], Fps_w, "w", STOCK_PERIODS),
                        f"{nm}|RES_w": incremental(nm, ["RES_w"], Fps_w, "w", STOCK_PERIODS),
                        f"{nm}|PCA0_w": incremental(nm, ["PCA0_w"], Fps_w, "w", STOCK_PERIODS),
                        f"RES_w|{nm}": incremental("RES_w", [nm], Fps_w, "w", STOCK_PERIODS),
                        f"RESIND_w|{nm}": incremental("RESIND_w", [nm], Fps_w, "w", STOCK_PERIODS),
                        f"PCA3_w|PCA0_w": incremental("PCA3_w", ["PCA0_w"], Fps_w, "w", STOCK_PERIODS),
                        f"PCA25_w|PCA3_w": incremental("PCA25_w", ["PCA3_w"], Fps_w, "w", STOCK_PERIODS),
                        # like-for-like under partial rebalancing (same turnover budget)
                        "RES_w_smooth50|STR_w_smooth50": incremental("RES_w_smooth50", ["STR_w_smooth50"], Fps_w, "w",
                                                                     STOCK_PERIODS),
                        "RES_w_smooth50|RES_w": incremental("RES_w_smooth50", ["RES_w"], Fps_w, "w", STOCK_PERIODS),
                        f"{nm}_smooth50|RES_w_smooth50": incremental(nm + "_smooth50", ["RES_w_smooth50"], Fps_w, "w",
                                                                     STOCK_PERIODS),
                        f"{nm}_smooth50|STR_w_smooth50": incremental(nm + "_smooth50", ["STR_w_smooth50"], Fps_w, "w",
                                                                     STOCK_PERIODS)}
    for kk, v in B["incremental"].items():
        x = v.get("skip1", {}).get("valid_2008_2026", {})
        print(f"  incr {kk:22s} skip1 valid: a={x.get('alpha_ann', np.nan) * 100:.2f}% t={x.get('alpha_t', np.nan):.2f}",
              flush=True)
    B["annual_returns_skip1"] = {n: annual_returns(n, 1) for n in
                                 ("STR_w", "RES_w", "RESIND_w", nm, nm + "_smooth50", "RES_w_smooth50", "RES_m")
                                 if n in RET}
    out["b_pca"] = B
    return B


# ============================================================================ (c) industries
def industry_part(out):
    log("(c) French 49 VW industries")
    I = core.industries(49, "vw", "d").loc["1961-01-01":]
    F = core.factors("d")
    dates = I.index
    T, N = I.shape
    mk = F["MKT"].reindex(dates).values
    X = I.values.astype(np.float64)
    V = np.isfinite(X)
    X0 = np.where(V, X, 0.0)
    vf = V.astype(float)
    mkb = np.nan_to_num(mk)[:, None]
    pw = period_end_pos(dates, "W-FRI")
    pm = period_end_pos(dates, "ME")
    dw, dm = dates[pw], dates[pm]
    pa = np.unique(np.r_[pw, pm])
    L = 252
    mom = {}
    for key, A_ in (("n", vf), ("Sx", vf * mkb), ("Sxx", vf * mkb ** 2), ("Sy", X0), ("Sxy", X0 * mkb)):
        C = csum0(A_)
        mom[key] = C[pa + 1] - C[np.maximum(pa + 1 - L, 0)]
    n = mom["n"]
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, my = mom["Sx"] / n, mom["Sy"] / n
        beta = (mom["Sxy"] / n - mx * my) / (mom["Sxx"] / n - mx * mx)
    beta = np.where((n >= 200) & np.isfinite(beta), np.clip(beta, *BETA_CLIP), np.nan)
    Cr, Cm, Cn = csum0(X0), csum0(vf * mkb), csum0(vf)

    def parts_for(pos, ao, bo, nmin):
        rows = np.searchsorted(pa, pos)
        b = beta[rows]
        K = len(pos)
        ka, kb = np.arange(K) - ao, np.arange(K) - bo
        okr = (ka >= 0) & (kb >= 0)
        a_pos = np.where(okr, pos[np.clip(ka, 0, K - 1)], 0)
        b_pos = np.where(okr, pos[np.clip(kb, 0, K - 1)], 0)
        own, smk, nv = win(Cr, a_pos, b_pos), win(Cm, a_pos, b_pos), win(Cn, a_pos, b_pos)
        mkt = b * smk
        res = own - mkt
        bad = (~okr)[:, None] | (nv < nmin) | ~np.isfinite(b)
        for Z in (own, mkt, res):
            Z[bad] = np.nan
        return {"own": own, "mkt": mkt, "res": res}

    P1w = parts_for(pw, 1, 0, 3)
    P1m = parts_for(pm, 1, 0, 15)
    P12 = parts_for(pm, 12, 1, 200)
    Clog, Ccnt = csum0(np.log1p(X)), csum0(V.astype(float))
    cols = I.columns
    Rps_w = {s: pd.DataFrame(hold_returns(Clog, Ccnt, pw, s, T), index=dw, columns=cols) for s in (0, 1)}
    Rps_m = {s: pd.DataFrame(hold_returns(Clog, Ccnt, pm, s, T), index=dm, columns=cols) for s in (0, 1)}
    Fps_w = {s: factor_periods(dates, pw, s) for s in (0, 1)}
    Fps_m = {s: factor_periods(dates, pm, s) for s in (0, 1)}
    st = "1963-07-01"

    def DF(x, d):
        return mask_before(pd.DataFrame(x, index=d, columns=cols), st)

    sigs_w = {"IND49_STR_1w": DF(-P1w["own"], dw), "IND49_RESREV_1w": DF(-P1w["res"], dw)}
    sigs_m = {"IND49_STR_1m": DF(-P1m["own"], dm), "IND49_RESREV_1m": DF(-P1m["res"], dm),
              "IND49_MOM_12_1": DF(P12["own"], dm), "IND49_RESMOM_12_1": DF(P12["res"], dm)}
    okw = np.isfinite(P1w["res"])
    for k in sigs_w:
        sigs_w[k] = sigs_w[k].where(okw)
    for k in ("IND49_STR_1m", "IND49_RESREV_1m"):
        sigs_m[k] = sigs_m[k].where(np.isfinite(P1m["res"]))
    for k in ("IND49_MOM_12_1", "IND49_RESMOM_12_1"):
        sigs_m[k] = sigs_m[k].where(np.isfinite(P12["res"]))
    C_ = {"portfolios": {}, "ic": {}}
    for k, S in sigs_w.items():
        C_["portfolios"][k] = evaluate(k, S, Rps_w, Fps_w, "w", IND_PERIODS)
        C_["ic"][k] = ic_stats(S, Rps_w[1], IND_PERIODS)
        short_line(k, C_["portfolios"][k], "valid_1990_2026")
    for k, S in sigs_m.items():
        C_["portfolios"][k] = evaluate(k, S, Rps_m, Fps_m, "m", IND_PERIODS)
        C_["ic"][k] = ic_stats(S, Rps_m[1], IND_PERIODS)
        short_line(k, C_["portfolios"][k], "valid_1990_2026")
    # design-period sign (<=1989), applied unchanged to validation
    C_["design_sign"] = {k: int(np.sign(C_["portfolios"][k]["skip1"]["design_1963_1989"]["mean_ann"]))
                         for k in C_["portfolios"]}
    # combined residual reversal + residual momentum (a-priori equal-rank blend), monthly
    comb = (core.cs_rank_weights(sigs_m["IND49_RESREV_1m"]).fillna(0) +
            core.cs_rank_weights(sigs_m["IND49_RESMOM_12_1"]).fillna(0)) / 2
    comb = comb.where(sigs_m["IND49_RESMOM_12_1"].notna() & sigs_m["IND49_RESREV_1m"].notna())
    comb = comb.div(comb.abs().sum(axis=1).replace(0, np.nan) / 2, axis=0)
    C_["portfolios"]["IND49_RESREV1m+RESMOM"] = evaluate("IND49_RESREV1m+RESMOM", None, Rps_m, Fps_m, "m",
                                                         IND_PERIODS, W=comb)
    short_line("IND49_RESREV1m+RESMOM", C_["portfolios"]["IND49_RESREV1m+RESMOM"], "valid_1990_2026")
    # design-sign (momentum) versions of the 1-month signals, as chosen on 1963-1989
    for k, base in (("IND49_MOM_1m", "IND49_STR_1m"), ("IND49_RESMOM_1m", "IND49_RESREV_1m")):
        C_["portfolios"][k] = evaluate(k, -sigs_m[base], Rps_m, Fps_m, "m", IND_PERIODS)
        short_line(k, C_["portfolios"][k], "valid_1990_2026")
    # FM / pooled propagators and identity
    lab_w = dw[1:].append(pd.DatetimeIndex([dw[-1] + pd.Timedelta(days=7)]))
    lab_m = dm[1:].append(pd.DatetimeIndex([dm[-1] + pd.offsets.MonthEnd(1)]))
    FMr = {}
    for sk in (0, 1):
        Yw = np.where((dw >= st)[:, None], Rps_w[sk].shift(-1).values, np.nan)
        Ym = np.where((dm >= st)[:, None], Rps_m[sk].shift(-1).values, np.nan)
        kw = dict(min_n=20, q=0.0)
        f = {"w_dressed_own": fm_report(fm_all(Yw, [P1w["own"]], ["own"], lab_w, **kw), IND_PERIODS, identity=False),
             "w_joint": fm_report(fm_all(Yw, [P1w["mkt"], P1w["res"]], ["mkt", "res"], lab_w, **kw), IND_PERIODS),
             "m_dressed_own": fm_report(fm_all(Ym, [P1m["own"]], ["own"], lab_m, **kw), IND_PERIODS, identity=False),
             "m_joint_1m": fm_report(fm_all(Ym, [P1m["mkt"], P1m["res"]], ["mkt", "res"], lab_m, **kw), IND_PERIODS),
             "m_joint_12_1": fm_report(fm_all(Ym, [P12["mkt"], P12["res"]], ["mkt", "res"], lab_m, **kw),
                                       IND_PERIODS)}
        f["w_identity_rawFM"], _ = dressed_identity(Yw, [P1w["mkt"], P1w["res"]], ["mkt", "res"], lab_w,
                                                    IND_PERIODS, min_n=20, q=0.0)
        f["m_identity_1m_rawFM"], _ = dressed_identity(Ym, [P1m["mkt"], P1m["res"]], ["mkt", "res"], lab_m,
                                                       IND_PERIODS, min_n=20, q=0.0)
        FMr[f"skip{sk}"] = f
    C_["fama_macbeth"] = FMr
    for key in ("w_joint", "m_joint_1m", "m_joint_12_1"):
        for pn in ("design_1963_1989", "valid_1990_2026"):
            x = FMr["skip1"][key]["pooled_fe"][pn]
            idn = x.get("identity", {})
            log(f"(c) pooled skip1 {key} {pn}: " + " ".join(f"{c}={x[c]['coef']:.4f}(t={x[c]['t']:.1f})"
                                                            for c in ("mkt", "res"))
                + f" | G_dressed={idn.get('G_dressed', np.nan):.4f}(t={idn.get('G_dressed_t', np.nan):.1f})")
    C_["incremental"] = {
        "IND49_RESREV_1w|IND49_STR_1w": incremental("IND49_RESREV_1w", ["IND49_STR_1w"], Fps_w, "w", IND_PERIODS),
        "IND49_RESREV_1m|IND49_STR_1m": incremental("IND49_RESREV_1m", ["IND49_STR_1m"], Fps_m, "m", IND_PERIODS),
        "IND49_RESMOM_12_1|IND49_MOM_12_1": incremental("IND49_RESMOM_12_1", ["IND49_MOM_12_1"], Fps_m, "m",
                                                        IND_PERIODS),
        "IND49_MOM_12_1|IND49_RESMOM_12_1": incremental("IND49_MOM_12_1", ["IND49_RESMOM_12_1"], Fps_m, "m",
                                                        IND_PERIODS)}
    for kk, v in C_["incremental"].items():
        x = v.get("skip1", {}).get("valid_1990_2026", {})
        print(f"  incr {kk:34s} skip1 valid: a={x.get('alpha_ann', np.nan) * 100:.2f}% "
              f"t={x.get('alpha_t', np.nan):.2f}", flush=True)
    Srand = pd.DataFrame(RNG.standard_normal(sigs_m["IND49_STR_1m"].shape), index=dm,
                         columns=cols).where(sigs_m["IND49_STR_1m"].notna())
    C_["placebo_random_m"] = evaluate("PLACEBO_IND_random_m", Srand, Rps_m, Fps_m, "m", IND_PERIODS, count=False)
    short_line("PLACEBO_IND_random_m", C_["placebo_random_m"], "full_1963_2026")
    out["c_industry"] = C_


# ============================================================================ figure
def make_figure(out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        log("no matplotlib", e)
        return
    B = out.get("b_pca")
    if B is None:
        return
    ks = B["ks"]
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.9))
    for sk, ls in (("skip0", "--"), ("skip1", "-")):
        for pn, col in ((pkey("design"), "#888888"), ("valid_2008_2026", "#1f4e79"),
                        ("recent_2015_2026", "#c55a11")):
            sr = [B["by_k"][str(k)]["perf"][sk][pn]["sharpe"] for k in ks]
            be = [B["by_k"][str(k)]["perf"][sk][pn]["breakeven_bps"] for k in ks]
            g0 = [B["by_k"][str(k)]["fm"][sk]["pooled_fe"][pn]["res"]["coef"] for k in ks]
            lab = f"{pn.split('_')[0]} {sk}"
            ax[0].plot(ks, sr, ls, color=col, marker="o", ms=3, label=lab)
            ax[1].plot(ks, be, ls, color=col, marker="o", ms=3, label=lab)
            ax[2].plot(ks, g0, ls, color=col, marker="o", ms=3, label=lab)
    ax[0].set_title("weekly residual reversal: Sharpe vs k")
    ax[1].set_title("break-even one-way cost (bp)")
    ax[2].set_title("pooled slope on residual (bare G0(k))")
    for a in ax[:3]:
        a.set_xlabel("k removed PCA (IR) modes")
        a.axhline(0, color="k", lw=0.5)
    ax[1].axhline(10, color="r", lw=0.7, ls=":")
    ax[0].legend(fontsize=7)
    ks_ = B.get("k_star")
    names = [("STR_w", "#888888"), ("RES_w", "#1f4e79"), ("RESIND_w", "#2e8b57"), (f"PCA{ks_}_w", "#c55a11"),
             ("RES_w_smooth50", "#7b3294")]
    for nm, col in names:
        if nm in RET and 1 in RET[nm]:
            pr = RET[nm][1].loc[SIG_START:]
            ax[3].plot(pr.index, pr.cumsum(), color=col, lw=1, label=nm)
    ax[3].set_title("cumulative gross return, skip=1 day (sum)")
    ax[3].legend(fontsize=7)
    ax[3].axvline(pd.Timestamp("2008-01-01"), color="k", lw=0.5, ls=":")
    fig.tight_layout()
    p = core.RESULTS / "fig_E8_pca_k.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    log("figure", p)


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="a,b,c")
    ap.add_argument("--no-shuffle-placebo", action="store_true")
    ap.add_argument("--prefix", default="stk", help="stock panel prefix: 'stk' (Yahoo) or 'crsp' (WRDS build)")
    ap.add_argument("--stock-start", default="2000-01-01",
                    help="first stock formation date; design = start..2007, validation 2008-2026")
    args = ap.parse_args()
    parts = set(args.parts.split(","))
    global SIG_START
    SIG_START = args.stock_start
    y0 = SIG_START[:4]
    STOCK_PERIODS.clear()
    STOCK_PERIODS.update({f"full_{y0}_2026": (SIG_START, "2026-12-31"), f"design_{y0}_2007": (SIG_START, "2007-12-31"),
                          "valid_2008_2026": ("2008-01-01", "2026-12-31"),
                          "recent_2015_2026": ("2015-01-01", "2026-12-31")})
    out = {"experiment": "E8_self_energy",
           "conventions": {"stock_periods": STOCK_PERIODS, "industry_periods": IND_PERIODS,
                           "beta_window": 252, "beta_clip": BETA_CLIP, "fm_winsor": 0.01,
                           "weights": "cross-sectional rank, $1 long / $1 short",
                           "skip": "0 or 1 trading day between signal close and start of holding period",
                           "factor_alpha": "FF5+UMD+STR on factor returns compounded over the same windows"}}
    if "c" in parts:
        industry_part(out)
    if "a" in parts or "b" in parts:
        S = stock_part(out, run_placebo=not args.no_shuffle_placebo, prefix=args.prefix)
        if "b" in parts:
            pca_part(out, S)
        del S
    out["n_variants_tried"] = len(VARIANTS)
    out["variants"] = VARIANTS
    name = "E8_self_energy" if parts == {"a", "b", "c"} else "E8_self_energy_partial_" + "".join(sorted(parts))
    if args.prefix != "stk":
        name += f"_{args.prefix}"
    if SIG_START != "2000-01-01":
        name += f"_from{SIG_START[:4]}"
    try:
        hwm = [l for l in open("/proc/self/status") if l.startswith("VmHWM")][0].split()[1]
        out["peak_rss_mb"] = int(hwm) // 1024
    except Exception:
        pass
    out["runtime_sec"] = round(time.time() - T0, 1)
    p = core.save_json(out, name)
    make_figure(out)
    log(f"saved {p}; variants evaluated: {len(VARIANTS)}; peak RSS {out.get('peak_rss_mb')} MB")


if __name__ == "__main__":
    main()
