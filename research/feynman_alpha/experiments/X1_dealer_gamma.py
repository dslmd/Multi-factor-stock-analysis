#!/usr/bin/env python3
"""X1: dealer gamma as a restoring force (round 4, group X1).

Pre-registered tests (report/PREREG_round4.md, with the clarifications 1-15 of 2027-01-02):
  M1  expanding percentile rank of GEX(t-1) and log realized variance over t+1..t+21 (S&P 500 close from
      gex_dix_d), controls log VIX(t-1) and log RV over 1, 5 and 21 sessions ending at t; Newey-West 21 lags
  M2  r(t+1) = a + b r(t) + c r(t) H(t-1) + e, H = GEX above its expanding median; Newey-West 5 lags
  M3  log(RV of the 5 sessions after the monthly expiry / RV of the 5 sessions up to it), months 2011-06..2026-12
  T1  gamma sign rule on SPY (fade if GEX(t-1) > 0, follow if GEX(t-1) < 0); net Sharpe, Newey-West t (5 lags);
      delayed version (hold from close t+1 to close t+2) as a lower bound
  T2  DIX timing: at each month-end close hold SPY next month if the 20-session mean of DIX up to t-1 is above
      the median of all earlier values of that mean; alpha on SPY, Newey-West 3 lags
  T3  volatility-managed SPY with predicted variance from the M1 regression without (a) and with (b) the GEX
      term; Sharpe(b) - Sharpe(a), centred stationary bootstrap and Ledoit-Wolf (2008) HAC test; delayed version
Exploratory (labelled, no claims): T1 on SSO and UPRO; T1 with H instead of the sign of GEX; DIX at 60 sessions
for T2; VIX1D / VIX and next-day realized variance from 2022-05.

Inputs (data/clean, git-ignored, allowed round-4 panels only): gex_dix_d, cboe_indices_d (VIX, VIX1D),
etf_nav_d (SPY, SSO, UPRO; returns only), factors_d and factors_m (RF).
Outputs: results/X1_dealer_gamma.json (statistics only); private daily and monthly series in
data/private_results/X1_dealer_gamma_series.parquet and X1_dealer_gamma_monthly.parquet.
Since 2027-01-02 the public JSON gives worst-day and worst-month values to 3 significant digits
(public_rounding below); the private series keep full precision.

Run: python3 -B experiments/X1_dealer_gamma.py   (no network; a few seconds to a minute)
"""
from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.data_terms import private_path, rel  # noqa: E402

CLEAN = ROOT / "data" / "clean"
OUT_JSON = ROOT / "results" / "X1_dealer_gamma.json"
PRIV_DAILY = "X1_dealer_gamma_series.parquet"
PRIV_MONTHLY = "X1_dealer_gamma_monthly.parquet"

SEED = 20270102
N_BOOT = 5000
BOOT_CHUNK = 500
BLOCK = 21
FLOOR = 1e-8            # realized variances are floored before logs (clarification 3)
ANN_D, ANN_M = 252, 12
MIN_GEX_HIST = 250      # rank and median of GEX need at least 250 values (prereg, clarification 3)
MIN_DIX_HIST = 252      # T2 threshold needs at least 252 values of the rolling DIX mean (clarification 7)
COST = {"SPY": 1e-4, "SSO": 3e-4, "UPRO": 3e-4}          # per side, decimal (prereg cost table)
BORROW = {"SPY": 0.0025, "SSO": 0.05, "UPRO": 0.05}      # annual borrow on short notional
BE_CMAX = 0.10          # break-even search up to 1000 bp per side

ATTRIBUTION = [
    "DIX and GEX: SqueezeMetrics public DIX.csv (squeezemetrics.com), used for research and not redistributed.",
    "Source: Cboe. VIX\u00ae is a registered trademark of Cboe Exchange, Inc.",
    "Daily NAV, shares outstanding and AUM from the issuers' public fund files (State Street SPDR, VanEck, "
    "ProShares, Direxion), used for non-commercial research and not redistributed.",
    "ProShares daily NAV/AUM files (proshares.com Data Downloads), used for non-commercial research and not "
    "redistributed.",
    "Portfolio and factor returns: Ken French Data Library "
    "(https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), used under the library's "
    "academic-use permission; not redistributed.",
]

LITERATURE = [
    "Does option trading have a pervasive impact on underlying stock prices? Review of Financial Studies 34(4), "
    "1952-1986, 2021 (option market maker hedge rebalancing and stock volatility; M1, M2).",
    "Hedging demand and market intraday momentum. Journal of Financial Economics 142(1), 377-403, 2021 (gamma "
    "hedging demand and momentum when net gamma is negative; T1, M2).",
    "Gamma fragility. University of St. Gallen, School of Finance working paper, 2020 (dealer gamma imbalance, "
    "momentum and reversal; T1, M2).",
    "Stock price clustering on option expiration dates. Journal of Financial Economics 78(1), 49-87, 2005 "
    "(hedging around expiry; M3).",
    "Pinning in the S&P 500 futures. Journal of Financial Economics 106(3), 566-585, 2012 (expiry effects in the "
    "index; M3).",
    "Volatility-managed portfolios. Journal of Finance 72(4), 1611-1644, 2017 (weights proportional to 1 / "
    "predicted variance; T3).",
    "A simple approximate long-memory model of realized volatility. Journal of Financial Econometrics 7(2), "
    "174-196, 2009 (1, 5 and 21 day realized variance regressors; M1, T3).",
    "Robust performance hypothesis testing with the Sharpe ratio. Journal of Empirical Finance 15(5), 850-859, "
    "2008 (HAC test of a Sharpe ratio difference; T3).",
    "The stationary bootstrap. Journal of the American Statistical Association 89(428), 1303-1313, 1994.",
    "A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. "
    "Econometrica 55(3), 703-708, 1987.",
    "Heteroskedasticity and autocorrelation consistent covariance matrix estimation. Econometrica 59(3), "
    "817-858, 1991; and An improved heteroskedasticity and autocorrelation consistent covariance matrix "
    "estimator. Econometrica 60(4), 953-966, 1992 (prewhitened QS kernel used in the Ledoit-Wolf HAC test).",
    "SqueezeMetrics white papers on GEX (2017) and DIX ('Short is long'); not peer reviewed (GEX and DIX "
    "definitions; T2).",
]


# ============================================================================ statistics helpers
def nw_mean(x, lags):
    """Mean, Newey-West (Bartlett) standard error and t of a series (no small-sample correction)."""
    x = np.asarray(x, float)
    T = len(x)
    m = x.mean()
    u = x - m
    s = u @ u / T
    for j in range(1, lags + 1):
        s += 2.0 * (1.0 - j / (lags + 1.0)) * (u[j:] @ u[:-j]) / T
    se = math.sqrt(s / T)
    return float(m), float(se), float(m / se)


def ols_nw(y, X, lags):
    """OLS with Newey-West (Bartlett) covariance, no small-sample correction."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    T = X.shape[0]
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ (X.T @ y)
    e = y - X @ b
    U = X * e[:, None]
    S = U.T @ U
    for j in range(1, lags + 1):
        G = U[j:].T @ U[:-j]
        S += (1.0 - j / (lags + 1.0)) * (G + G.T)
    V = XtXi @ S @ XtXi
    se = np.sqrt(np.diag(V))
    yc = y - y.mean()
    r2 = 1.0 - (e @ e) / (yc @ yc)
    return {"b": b, "se": se, "t": b / se, "V": V, "r2": float(r2), "n": int(T)}


def p_one(t, sign):
    """One-sided p in the predicted direction (normal approximation). sign = +1 or -1."""
    if t is None or not np.isfinite(t):
        return None
    return float(stats.norm.sf(t)) if sign > 0 else float(stats.norm.cdf(t))


def p_two(t):
    return float(2.0 * stats.norm.sf(abs(t)))


def sharpe(x, ann):
    x = np.asarray(x, float)
    sd = x.std(ddof=1)
    return float(x.mean() / sd * math.sqrt(ann)) if sd > 0 else float("nan")


def max_drawdown(x):
    w = np.concatenate([[1.0], np.cumprod(1.0 + np.asarray(x, float))])
    return float(np.min(w / np.maximum.accumulate(w) - 1.0))


def skew(x):
    return float(stats.skew(np.asarray(x, float), bias=False))


def welch(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1) / na, b.var(ddof=1) / nb
    diff = a.mean() - b.mean()
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
    return float(diff), float(se), float(diff / se), float(df)


def half_slices(n):
    h = n // 2
    return slice(0, h), slice(h, n)


def crit2(full, parts, sign=1):
    """Predicted sign with at least half the full-sample size in every part."""
    if full is None or not np.isfinite(full):
        return None
    if sign * full <= 0:
        return False
    return bool(all(p is not None and np.isfinite(p) and sign * p >= 0.5 * sign * full for p in parts))


def ds(ts):
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


def sb_indices(rng, B, T, mean_block=BLOCK):
    """Stationary bootstrap indices (B x T), circular, geometric block lengths with mean mean_block."""
    p = 1.0 / mean_block
    starts = rng.integers(0, T, size=(B, T))
    newb = rng.random((B, T)) < p
    newb[:, 0] = True
    pos = np.arange(T)
    last = np.where(newb, pos[None, :], 0)
    np.maximum.accumulate(last, axis=1, out=last)
    return (np.take_along_axis(starts, last, axis=1) + (pos[None, :] - last)) % T


def boot_sharpe_diff(ra, rb, ann=ANN_D):
    """Paired stationary bootstrap of Sharpe(b) - Sharpe(a); centred one-sided p (clarification 14)."""
    ra = np.asarray(ra, float)
    rb = np.asarray(rb, float)
    T = len(ra)
    d_hat = sharpe(rb, ann) - sharpe(ra, ann)
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(N_BOOT // BOOT_CHUNK):
        idx = sb_indices(rng, BOOT_CHUNK, T)
        a = ra[idx]
        b = rb[idx]
        sa = a.mean(1) / a.std(1, ddof=1)
        sb = b.mean(1) / b.std(1, ddof=1)
        draws.append((sb - sa) * math.sqrt(ann))
    d = np.concatenate(draws)
    p = float(np.mean(d - d_hat >= d_hat))
    return {"estimate": float(d_hat), "p_one_sided_centred": p, "boot_se": float(d.std(ddof=1)),
            "n_draws": int(len(d)), "mean_block": BLOCK, "seed": SEED}


# ---------------------------------------------------------------------------- Ledoit-Wolf (2008) HAC test
def _qs_kernel(x):
    x = np.asarray(x, float)
    out = np.ones_like(x)
    nz = x != 0
    z = 6.0 * np.pi * x[nz] / 5.0
    out[nz] = 25.0 / (12.0 * np.pi ** 2 * x[nz] ** 2) * (np.sin(z) / z - np.cos(z))
    return out


def _andrews_alpha2(E):
    num = den = 0.0
    for a in range(E.shape[1]):
        e = E[:, a]
        y, x = e[1:], e[:-1]
        rho = float(x @ y / (x @ x))
        u = y - rho * x
        s2 = float(u @ u / len(u))
        num += 4.0 * rho ** 2 * s2 ** 2 / (1.0 - rho) ** 8
        den += s2 ** 2 / (1.0 - rho) ** 4
    return num / den


def _autocov(E, j):
    T = E.shape[0]
    return E[j:].T @ E[:-j] / T if j > 0 else E.T @ E / T


def hac_qs_prewhitened(V):
    """VAR(1)-prewhitened QS kernel HAC with the AR(1) plug-in automatic bandwidth (Econometrica 59(3), 1991;
    prewhitening as in Econometrica 60(4), 1992), the estimator recommended for the Ledoit-Wolf (2008) test."""
    T, p = V.shape
    Y, X = V[1:], V[:-1]
    A = np.linalg.solve(X.T @ X, X.T @ Y).T
    U_, s_, Vt_ = np.linalg.svd(A)
    if s_.max() > 0.97:                       # cap singular values of a near-unit-root VAR at 0.97 (1992 paper)
        A = U_ @ np.diag(np.minimum(s_, 0.97)) @ Vt_
    E = Y - X @ A.T
    Te = E.shape[0]
    bw = 1.3221 * (_andrews_alpha2(E) * Te) ** 0.2
    w = _qs_kernel(np.arange(1, Te) / bw)
    Om = _autocov(E, 0)
    for j in range(1, Te):
        G = _autocov(E, j)
        Om = Om + w[j - 1] * (G + G.T)
    IA = np.linalg.inv(np.eye(p) - A)
    return IA @ Om @ IA.T, float(bw)


def hac_parzen(V):
    """Parzen kernel HAC with the AR(1) plug-in automatic bandwidth, no prewhitening, times T / (T - 4)."""
    T = V.shape[0]
    bw = 2.6614 * (_andrews_alpha2(V) * T) ** 0.2
    Psi = _autocov(V, 0)
    j = 1
    while j < bw:
        x = j / bw
        k = 1.0 - 6.0 * x ** 2 + 6.0 * x ** 3 if x <= 0.5 else 2.0 * (1.0 - x) ** 3
        G = _autocov(V, j)
        Psi = Psi + k * (G + G.T)
        j += 1
    return Psi * T / (T - 4.0), float(bw)


def lw_hac_test(ra, rb):
    """Ledoit-Wolf (2008) HAC inference on Sharpe(b) - Sharpe(a) (per-period Sharpe ratios)."""
    ra = np.asarray(ra, float)
    rb = np.asarray(rb, float)
    T = len(ra)
    mu_a, mu_b = ra.mean(), rb.mean()
    g_a, g_b = (ra ** 2).mean(), (rb ** 2).mean()
    va, vb = g_a - mu_a ** 2, g_b - mu_b ** 2
    diff = mu_b / math.sqrt(vb) - mu_a / math.sqrt(va)
    grad = np.array([-g_a / va ** 1.5, g_b / vb ** 1.5, 0.5 * mu_a / va ** 1.5, -0.5 * mu_b / vb ** 1.5])
    V = np.column_stack([ra - mu_a, rb - mu_b, ra ** 2 - g_a, rb ** 2 - g_b])
    out = {"diff_per_period": float(diff), "diff_annualized": float(diff * math.sqrt(ANN_D))}
    for name, fn in (("qs_prewhitened", hac_qs_prewhitened), ("parzen_no_prewhitening", hac_parzen)):
        Psi, bw = fn(V)
        se = math.sqrt(float(grad @ Psi @ grad) / T)
        z = diff / se
        out[name] = {"se_per_period": se, "z": float(z), "p_one_sided": p_one(z, 1), "p_two_sided": p_two(z),
                     "bandwidth": bw}
    return out


# ============================================================================ data
def load():
    gd = pd.read_parquet(CLEAN / "gex_dix_d.parquet")
    cb = pd.read_parquet(CLEAN / "cboe_indices_d.parquet", columns=["VIX", "VIX1D"])
    nav = pd.read_parquet(CLEAN / "etf_nav_d.parquet", columns=["SPY", "SSO", "UPRO"])
    fd = pd.read_parquet(CLEAN / "factors_d.parquet", columns=["RF"])
    fm = pd.read_parquet(CLEAN / "factors_m.parquet", columns=["RF"])
    sessions = nav.index                                     # NYSE sessions (D1 calendar)
    span = sessions[(sessions >= gd.index.min()) & (sessions <= gd.index.max())]
    if not span.equals(gd.index):
        raise SystemExit("gex_dix_d rows are not the NYSE sessions of its span")
    d = pd.DataFrame(index=span)
    d["price"] = gd["price"]
    d["gex"] = gd["gex"]
    d["dix"] = gd["dix"]
    d["vix"] = cb["VIX"].reindex(span)
    d["vix1d"] = cb["VIX1D"].reindex(span)
    for k in ("SPY", "SSO", "UPRO"):
        d["nav_" + k] = nav[k].reindex(span)
    rf = fd["RF"].reindex(span)
    rf_last = fd.index.max()
    info = {"rf_daily_last_date": ds(rf_last),
            "rf_daily_missing_sessions_before_last_date": int(rf.loc[:rf_last].isna().sum()),
            "rf_daily_sessions_carried_forward": int((span > rf_last).sum())}
    d["rf"] = rf.ffill()
    rfm = fm["RF"].copy()
    rfm.index = rfm.index.to_period("M")
    info["rf_monthly_last_month"] = str(rfm.index.max())
    # returns: simple close-to-close returns
    d["r_spx"] = d["price"] / d["price"].shift(1) - 1.0
    for k in ("SPY", "SSO", "UPRO"):
        d["r_" + k] = d["nav_" + k] / d["nav_" + k].shift(1) - 1.0
    return d, rfm, info, sessions


def expanding_rank_and_median(x, min_n):
    """Percentile rank (share of values <= x_i) and median among all values dated up to i (used), and, for a
    sensitivity count only, the median of the values dated strictly before i."""
    n = len(x)
    rank = np.full(n, np.nan)
    med = np.full(n, np.nan)
    med_excl = np.full(n, np.nan)
    for i in range(min_n - 1, n):
        w = x[: i + 1]
        rank[i] = np.mean(w <= x[i])
        med[i] = np.median(w)
        if i >= min_n:
            med_excl[i] = np.median(x[:i])
    return rank, med, med_excl


def rolling_mean_expanding_median(x, window, min_n):
    m = pd.Series(x).rolling(window).mean().to_numpy()
    thr = np.full(len(x), np.nan)
    valid = np.flatnonzero(np.isfinite(m))
    for j, i in enumerate(valid):
        if j + 1 >= min_n:
            thr[i] = np.median(m[valid[: j + 1]])
    return m, thr


def lag(x, k=1):
    out = np.full(len(x), np.nan)
    out[k:] = x[:-k]
    return out


def logf(x):
    return np.log(np.maximum(x, FLOOR))


def build_features(d):
    f = {}
    n = len(d)
    f["n"] = n
    f["dates"] = d.index
    r = d["r_spx"].to_numpy()
    sq = r ** 2
    f["r_spx"] = r
    f["sq"] = sq
    f["logrv1"] = logf(sq)
    f["logrv5"] = logf(pd.Series(sq).rolling(5).sum().to_numpy())
    f["logrv21"] = logf(pd.Series(sq).rolling(21).sum().to_numpy())
    f["y_fwd21"] = logf(pd.Series(sq).rolling(21).sum().shift(-21).to_numpy())   # sum of sq[t+1..t+21]
    gex = d["gex"].to_numpy()
    rank, med, med_excl = expanding_rank_and_median(gex, MIN_GEX_HIST)
    H = np.where(np.isfinite(med), (gex > med).astype(float), np.nan)
    f["gex"] = gex
    f["rank"] = rank
    f["H"] = H
    f["rank_lag"] = lag(rank)
    f["H_lag"] = lag(H)
    f["H_excl"] = np.where(np.isfinite(med_excl), (gex > med_excl).astype(float), np.nan)
    f["gex_lag"] = lag(gex)
    f["logvix_lag"] = lag(np.log(d["vix"].to_numpy()))
    f["vix_lag"] = lag(d["vix"].to_numpy())
    f["vix1d_lag"] = lag(d["vix1d"].to_numpy())
    dix = d["dix"].to_numpy()
    f["m20"], f["thr20"] = rolling_mean_expanding_median(dix, 20, MIN_DIX_HIST)
    f["m60"], f["thr60"] = rolling_mean_expanding_median(dix, 60, MIN_DIX_HIST)
    for k in ("SPY", "SSO", "UPRO"):
        f["r_" + k] = d["r_" + k].to_numpy()
    f["rf"] = d["rf"].to_numpy()
    return f


def idx_on_or_after(dates, s):
    return int(dates.searchsorted(pd.Timestamp(s), side="left"))


# ============================================================================ strategy helpers
def strat_parts(w, r, rf, borrow_ann, delay=1):
    """w[i] is set at the close of i and earns r on return day i + delay (delay 2 = one-day-delayed version).
    Returns arrays indexed by return day: gross excess return, |change in weight| traded, borrow charge."""
    n = len(w)
    dw = np.abs(np.diff(np.concatenate([[0.0], w])))
    gross = np.full(n, np.nan)
    turn = np.full(n, np.nan)
    borrow = np.full(n, np.nan)
    gross[delay:] = w[:-delay] * (r[delay:] - rf[delay:])
    turn[delay:] = dw[:-delay]
    borrow[delay:] = np.maximum(-w[:-delay], 0.0) * borrow_ann / ANN_D
    return gross, turn, borrow


def daily_block(gross, turn, borrow, cost, bench_x, nw_lags=5):
    """Statistics of a daily strategy (all arrays already restricted to the evaluation sample)."""
    net = gross - cost * turn - borrow
    net2 = gross - 2.0 * cost * turn - borrow
    m, se, t = nw_mean(net, nw_lags)
    al = ols_nw(net, np.column_stack([np.ones(len(net)), bench_x]), nw_lags)
    base = gross - borrow
    be = float(base.mean() / turn.mean() * 1e4) if base.mean() > 0 and turn.mean() > 0 else None
    h1, h2 = half_slices(len(net))
    out = {
        "n_obs": int(len(net)),
        "net_sharpe": sharpe(net, ANN_D),
        "net_mean_ann": float(m * ANN_D),
        "nw_t_mean": t,
        "p_one_sided": p_one(t, 1),
        "gross_sharpe": sharpe(gross, ANN_D),
        "net_sharpe_2x_costs": sharpe(net2, ANN_D),
        "breakeven_cost_bp_per_side": be,
        "alpha_on_spy_ann": float(al["b"][0] * ANN_D),
        "alpha_on_spy_t": float(al["t"][0]),
        "beta_on_spy": float(al["b"][1]),
        "turnover_mean_abs_dw_per_day": float(turn.mean()),
        "turnover_per_year": float(turn.mean() * ANN_D),
        "max_drawdown": max_drawdown(net),
        "worst_day": float(net.min()),
        "skewness": skew(net),
        "half1_net_sharpe": sharpe(net[h1], ANN_D),
        "half2_net_sharpe": sharpe(net[h2], ANN_D),
    }
    return out, net, net2


# ============================================================================ M1
def run_m1(f):
    dates = f["dates"]
    n = f["n"]
    i0 = idx_on_or_after(dates, "2012-05-01")
    Xb = np.column_stack([np.ones(n), f["rank_lag"], f["logvix_lag"], f["logrv1"], f["logrv5"], f["logrv21"]])
    y = f["y_fwd21"]
    rows = np.zeros(n, bool)
    rows[i0:] = True
    rows &= np.isfinite(y) & np.all(np.isfinite(Xb), axis=1)
    ii = np.flatnonzero(rows)
    res = ols_nw(y[ii], Xb[ii], 21)
    res_a = ols_nw(y[ii], np.delete(Xb[ii], 1, axis=1), 21)
    b1, se1, t1 = float(res["b"][1]), float(res["se"][1]), float(res["t"][1])
    q25, q75 = np.percentile(f["rank_lag"][ii], [25, 75])
    iqr = float(q75 - q25)
    eff = 100.0 * (math.exp(b1 * iqr) - 1.0)
    eff_lo = 100.0 * (math.exp((b1 - 1.96 * se1) * iqr) - 1.0)
    eff_hi = 100.0 * (math.exp((b1 + 1.96 * se1) * iqr) - 1.0)
    h1, h2 = half_slices(len(ii))
    halves = {}
    for name, sl in (("half1", h1), ("half2", h2)):
        jj = ii[sl]
        rh = ols_nw(y[jj], Xb[jj], 21)
        halves[name] = {"start": ds(dates[jj[0]]), "end": ds(dates[jj[-1]]), "n_obs": int(len(jj)),
                        "coef_gex_rank": float(rh["b"][1]), "nw_t": float(rh["t"][1]),
                        "p_one_sided": p_one(float(rh["t"][1]), -1)}
    names = ["const", "gex_rank_lag1", "log_vix_lag1", "log_rv1", "log_rv5", "log_rv21"]
    out = {
        "id": "M1", "family": "M",
        "hypothesis": "Dealer gamma damps volatility beyond what VIX and recent realized variance predict",
        "statistic_name": "coefficient on the expanding percentile rank of GEX(t-1) in the regression of log RV "
                          "over t+1..t+21 on log VIX(t-1) and log RV over 1, 5 and 21 sessions ending at t; "
                          "Newey-West t, 21 lags",
        "predicted_sign": "negative",
        "estimate": b1, "se": se1, "t_stat": t1, "p_one_sided": p_one(t1, -1),
        "sign_as_predicted": bool(b1 < 0),
        "sample_start": ds(dates[ii[0]]), "sample_end": ds(dates[ii[-1]]), "n_obs": int(len(ii)),
        "nw_lags": 21,
        "coefficients": {k: {"b": float(res["b"][j]), "t": float(res["t"][j])} for j, k in enumerate(names)},
        "r2": res["r2"], "r2_without_gex_term": res_a["r2"],
        "standardized_size": {
            "rank_iqr_in_sample": iqr,
            "rv_change_pct_from_rank_q25_to_q75": eff,
            "rv_change_pct_95ci": [eff_lo, eff_hi],
            "note": "effect on 21-day realized variance of moving the GEX rank from its sample 25th to 75th "
                    "percentile: 100 x (exp(coef x IQR) - 1)",
        },
        "halves": halves,
    }
    return out, ii


# ============================================================================ M2
def run_m2(f):
    dates = f["dates"]
    n = f["n"]
    r = f["r_spx"]
    i0 = idx_on_or_after(dates, "2012-05-01")
    y = np.full(n, np.nan)
    y[:-1] = r[1:]
    X = np.column_stack([np.ones(n), r, r * f["H_lag"]])
    rows = np.zeros(n, bool)
    rows[i0:] = True
    rows &= np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    ii = np.flatnonzero(rows)
    res = ols_nw(y[ii], X[ii], 5)
    b, c = float(res["b"][1]), float(res["b"][2])
    V = res["V"]
    se_bc = math.sqrt(V[1, 1] + V[2, 2] + 2.0 * V[1, 2])
    tc = float(res["t"][2])
    h1, h2 = half_slices(len(ii))
    halves = {}
    for name, sl in (("half1", h1), ("half2", h2)):
        jj = ii[sl]
        rh = ols_nw(y[jj], X[jj], 5)
        halves[name] = {"start": ds(dates[jj[0]]), "end": ds(dates[jj[-1]]), "n_obs": int(len(jj)),
                        "c": float(rh["b"][2]), "nw_t_c": float(rh["t"][2]),
                        "p_one_sided": p_one(float(rh["t"][2]), -1)}
    out = {
        "id": "M2", "family": "M",
        "hypothesis": "Return autocorrelation is more negative when dealer gamma is high",
        "statistic_name": "c in r(t+1) = a + b r(t) + c r(t) H(t-1) + e (S&P 500 close); Newey-West t, 5 lags",
        "predicted_sign": "negative",
        "estimate": c, "se": float(res["se"][2]), "t_stat": tc, "p_one_sided": p_one(tc, -1),
        "sign_as_predicted": bool(c < 0),
        "sample_start": ds(dates[ii[0]]), "sample_end": ds(dates[ii[-1]]), "n_obs": int(len(ii)),
        "nw_lags": 5,
        "a": float(res["b"][0]), "a_t": float(res["t"][0]),
        "b": b, "b_t": float(res["t"][1]), "b_p_two_sided": p_two(float(res["t"][1])),
        "b_plus_c": b + c, "b_plus_c_t": (b + c) / se_bc, "b_plus_c_p_two_sided": p_two((b + c) / se_bc),
        "share_days_H1": float(np.mean(f["H_lag"][ii])),
        "r2": res["r2"],
        "note_sample_dates": "dates are decision dates t (the date of r(t)); the target r(t+1) runs to the next "
                             "session",
        "halves": halves,
    }
    return out, ii


# ============================================================================ M3
def expiry_index(sessions_span, per):
    first = pd.Timestamp(per.start_time.date())
    first_fri = first + pd.Timedelta(days=(4 - first.weekday()) % 7)
    third_fri = first_fri + pd.Timedelta(days=14)
    k = int(sessions_span.searchsorted(third_fri, side="right")) - 1
    if k < 0 or sessions_span[k] <= third_fri - pd.Timedelta(days=7):
        raise SystemExit(f"no expiry session found for {per}")
    return k, bool(sessions_span[k] != third_fri)


def run_m3(f):
    dates = f["dates"]
    sq = f["sq"]
    rows = []
    for per in pd.period_range("2011-06", "2026-12", freq="M"):
        E, moved = expiry_index(dates, per)
        if E - 4 < 1 or E + 5 > f["n"] - 1:
            raise SystemExit(f"expiry window outside data for {per}")
        pre = float(sq[E - 4: E + 1].sum())
        post = float(sq[E + 1: E + 6].sum())
        v = math.log(max(post, FLOOR) / max(pre, FLOOR))
        rows.append({"month": str(per), "expiry": dates[E], "expiry_moved_to_thursday_or_earlier": moved,
                     "log_rv_ratio": v, "H_before_expiry": f["H"][E - 1],
                     "quarterly": per.month in (3, 6, 9, 12)})
    mt = pd.DataFrame(rows)
    v = mt["log_rv_ratio"].to_numpy()
    nm = len(v)
    mean = float(v.mean())
    se = float(v.std(ddof=1) / math.sqrt(nm))
    t = mean / se
    h1, h2 = half_slices(nm)
    halves = {}
    for name, sl in (("half1", h1), ("half2", h2)):
        vv = v[sl]
        th = float(vv.mean() / (vv.std(ddof=1) / math.sqrt(len(vv))))
        halves[name] = {"start": mt["month"].iloc[sl].iloc[0], "end": mt["month"].iloc[sl].iloc[-1],
                        "n_months": int(len(vv)), "mean": float(vv.mean()), "t": th, "p_one_sided": p_one(th, 1)}
    hs = mt.dropna(subset=["H_before_expiry"])
    hi = hs.loc[hs["H_before_expiry"] == 1, "log_rv_ratio"].to_numpy()
    lo = hs.loc[hs["H_before_expiry"] == 0, "log_rv_ratio"].to_numpy()
    diff, dse, dt, ddf = welch(hi, lo)
    q = mt.loc[mt["quarterly"], "log_rv_ratio"].to_numpy()
    o = mt.loc[~mt["quarterly"], "log_rv_ratio"].to_numpy()
    qd, _, qt, qdf = welch(q, o)
    out = {
        "id": "M3", "family": "M",
        "hypothesis": "Volatility rises when the monthly option expiry removes gamma",
        "statistic_name": "mean over months of log(RV of the 5 sessions after the monthly expiry / RV of the 5 "
                          "sessions up to and including it), S&P 500 close; t from the monthly values",
        "predicted_sign": "positive",
        "estimate": mean, "se": se, "t_stat": t, "p_one_sided": p_one(t, 1),
        "sign_as_predicted": bool(mean > 0),
        "sample_start": mt["month"].iloc[0], "sample_end": mt["month"].iloc[-1], "n_obs": int(nm),
        "ratio_of_rv_implied_by_mean": math.exp(mean),
        "share_months_positive": float(np.mean(v > 0)),
        "n_expiries_moved_off_friday": int(mt["expiry_moved_to_thursday_or_earlier"].sum()),
        "halves": halves,
        "secondary_high_vs_low_gex": {
            "statistic": "mean(log ratio | GEX of the session before expiry above its expanding median) minus "
                         "mean(log ratio | below); Welch t; predicted positive",
            "months_with_H": int(len(hs)), "first_month": hs["month"].iloc[0], "last_month": hs["month"].iloc[-1],
            "n_high": int(len(hi)), "n_low": int(len(lo)),
            "mean_high": float(hi.mean()), "mean_low": float(lo.mean()),
            "difference": diff, "se": dse, "welch_t": dt, "welch_df": ddf,
            "p_one_sided": p_one(dt, 1),
            "p_one_sided_student_welch_df": float(stats.t.sf(dt, ddf)),
        },
        "exploratory_quarterly_vs_other": {
            "label": "exploratory, no claim",
            "n_quarterly": int(len(q)), "n_other": int(len(o)),
            "mean_quarterly": float(q.mean()), "mean_other": float(o.mean()),
            "difference": qd, "welch_t": qt, "welch_df": qdf, "p_two_sided": p_two(qt),
        },
    }
    return out, mt


# ============================================================================ T1
def t1_positions(r_sig, cond_lag, mode="sign"):
    """mode 'sign': fade if GEX(t-1) > 0, follow if GEX(t-1) < 0; mode 'H': fade if H(t-1) = 1, follow if 0."""
    n = len(r_sig)
    p = np.zeros(n)
    s = np.sign(np.nan_to_num(r_sig))
    ok = np.isfinite(r_sig) & np.isfinite(cond_lag) & (np.nan_to_num(r_sig) != 0)
    if mode == "sign":
        ok &= np.nan_to_num(cond_lag) != 0
        fade = ok & (np.nan_to_num(cond_lag) > 0)
        follow = ok & (np.nan_to_num(cond_lag) < 0)
    else:
        fade = ok & (np.nan_to_num(cond_lag) == 1)
        follow = ok & (np.nan_to_num(cond_lag) == 0)
    p[fade] = -s[fade]
    p[follow] = s[follow]
    return p, fade, follow


def eval_window(f, first_decision, delay, r_traded):
    """Return-day index range: from first_decision + delay to the last day with a traded return."""
    fin = np.flatnonzero(np.isfinite(r_traded))
    return first_decision + delay, int(fin[-1])


def run_t1(f):
    dates = f["dates"]
    r = f["r_SPY"]
    rf = f["rf"]
    pos, fade, follow = t1_positions(r, f["gex_lag"], "sign")
    first_dec = int(np.flatnonzero(np.isfinite(r) & np.isfinite(f["gex_lag"]))[0])
    res = {}
    series = {}
    for label, delay in (("primary", 1), ("delayed", 2)):
        g, tu, bo = strat_parts(pos, r, rf, BORROW["SPY"], delay)
        a, b = eval_window(f, first_dec, delay, r)
        sl = slice(a, b + 1)
        bench = r[sl] - rf[sl]
        blk, net, net2 = daily_block(g[sl], tu[sl], bo[sl], COST["SPY"], bench, nw_lags=5)
        blk["sample_start"], blk["sample_end"] = ds(dates[a]), ds(dates[b])
        h1, h2 = half_slices(b - a + 1)
        blk["half1_range"] = [ds(dates[a + h1.start]), ds(dates[a + h1.stop - 1])]
        blk["half2_range"] = [ds(dates[a + h2.start]), ds(dates[b])]
        if label == "primary":
            net_2b = g[sl] - 2.0 * COST["SPY"] * tu[sl] - 2.0 * bo[sl]
            blk["net_sharpe_2x_costs_and_2x_borrow"] = sharpe(net_2b, ANN_D)
            blk["share_return_days_long"] = float(np.mean(pos[a - 1: b] > 0))
            blk["share_return_days_short"] = float(np.mean(pos[a - 1: b] < 0))
            blk["share_return_days_flat"] = float(np.mean(pos[a - 1: b] == 0))
            blk["share_decisions_follow_regime_gex_negative"] = float(np.mean(follow[a - 1: b]))
            blk["share_decisions_fade_regime_gex_positive"] = float(np.mean(fade[a - 1: b]))
            fade_days = fade[a - 1: b]
            foll_days = follow[a - 1: b]
            blk["net_mean_ann_on_fade_days"] = float(net[fade_days].mean() * ANN_D)
            blk["net_mean_ann_on_follow_days"] = float(net[foll_days].mean() * ANN_D) if foll_days.any() else None
            blk["n_follow_days"] = int(foll_days.sum())
        res[label] = blk
        full_net = np.full(f["n"], np.nan)
        full_net[sl] = net
        full_gross = np.full(f["n"], np.nan)
        full_gross[sl] = g[sl]
        series[label] = (full_net, full_gross)
    p = res["primary"]
    crit = {
        "criterion2_halves_ok": crit2(p["net_sharpe"], [p["half1_net_sharpe"], p["half2_net_sharpe"]]),
        "criterion3_2x_costs_ok": bool(p["net_sharpe_2x_costs"] > 0),
        "criterion4_alpha_ok": bool(p["alpha_on_spy_ann"] > 0),
    }
    out = {
        "id": "T1", "family": "T",
        "rule": "at the close of t hold -sign(r(t)) if GEX(t-1) > 0 and +sign(r(t)) if GEX(t-1) < 0 (0 if r(t) "
                "or GEX(t-1) is zero or missing), r(t) the SPY NAV return; held to the close of t+1; SPY cost "
                "1 bp per side, borrow 0.25% a year on shorts",
        "statistic_name": "net Sharpe ratio (annualized, sqrt(252)) of daily net excess returns; Newey-West t of "
                          "the mean, 5 lags",
        "predicted_sign": "positive",
        "estimate": p["net_sharpe"], "t_stat": p["nw_t_mean"], "p_one_sided": p["p_one_sided"],
        "sign_as_predicted": bool(p["net_sharpe"] > 0),
        "sample_start": p["sample_start"], "sample_end": p["sample_end"], "n_obs": p["n_obs"],
        "primary": p,
        "delayed_lower_bound": res["delayed"],
        "criteria": crit,
        "postpub_part": None,
    }
    return out, pos, series


# ============================================================================ T2
def month_tables(f):
    dates = f["dates"]
    per = dates.to_period("M")
    idx = pd.Series(np.arange(f["n"]), index=per)
    last_any = idx.groupby(level=0).max()
    fin = np.isfinite(f["r_SPY"]) | (np.arange(f["n"]) == 0)
    last_spy = pd.Series(np.where(fin, np.arange(f["n"]), -1), index=per).groupby(level=0).max()
    return last_any, last_spy


def dix_timing(f, rfm, m_arr, thr_arr, first_hold, last_hold="2026-12"):
    """Monthly DIX timing. Decision at the last session k of month m-1: hold SPY in month m if
    mean DIX(k-1) > threshold(k-1). Returns a monthly table and the daily weight array."""
    last_any, last_spy = month_tables(f)
    nav_r = f["r_SPY"]
    rows = []
    w_daily = np.zeros(f["n"])
    rf_last = rfm.iloc[-1]
    for per in pd.period_range(first_hold, last_hold, freq="M"):
        k_prev = int(last_any[per - 1])
        k_end = int(last_spy[per])
        mval, tval = m_arr[k_prev - 1], thr_arr[k_prev - 1]
        if not (np.isfinite(mval) and np.isfinite(tval)):
            raise SystemExit(f"DIX threshold undefined at the decision for {per}")
        w = 1.0 if mval > tval else 0.0
        R = float(np.prod(1.0 + nav_r[k_prev + 1: k_end + 1]) - 1.0)
        rfm_v = float(rfm[per]) if per in rfm.index else float(rf_last)
        rows.append({"month": str(per), "decision_date": f["dates"][k_prev], "last_return_date": f["dates"][k_end],
                     "w": w, "spy_ret": R, "rf": rfm_v, "rf_carried_forward": per not in rfm.index,
                     "n_sessions_held": int(k_end - k_prev)})
        w_daily[k_prev: k_end] = w
    mt = pd.DataFrame(rows)
    mt["dw"] = np.abs(np.diff(np.concatenate([[0.0], mt["w"].to_numpy()])))
    mt["x"] = mt["spy_ret"] - mt["rf"]
    mt["gross"] = mt["w"] * mt["x"]
    return mt, w_daily


def monthly_block(mt, cost, nw_lags=3):
    x = mt["x"].to_numpy()
    g = mt["gross"].to_numpy()
    tu = mt["dw"].to_numpy()
    X = np.column_stack([np.ones(len(x)), x])
    net = g - cost * tu
    net2 = g - 2.0 * cost * tu
    r1 = ols_nw(net, X, nw_lags)
    r2 = ols_nw(net2, X, nw_lags)
    rg = ols_nw(g, X, nw_lags)
    rt = ols_nw(tu, X, nw_lags)
    a_g, a_t = float(rg["b"][0]), float(rt["b"][0])
    be = float(a_g / a_t * 1e4) if (a_g > 0 and a_t > 0) else None
    h1, h2 = half_slices(len(x))
    halves = {}
    for name, sl in (("half1", h1), ("half2", h2)):
        rh = ols_nw(net[sl], X[sl], nw_lags)
        halves[name] = {"start": mt["month"].iloc[sl].iloc[0], "end": mt["month"].iloc[sl].iloc[-1],
                        "n_months": int(len(net[sl])), "alpha_ann": float(rh["b"][0] * ANN_M),
                        "alpha_t": float(rh["t"][0]), "net_sharpe": sharpe(net[sl], ANN_M)}
    out = {
        "n_obs": int(len(x)),
        "alpha_ann": float(r1["b"][0] * ANN_M), "alpha_t": float(r1["t"][0]),
        "p_one_sided": p_one(float(r1["t"][0]), 1),
        "beta": float(r1["b"][1]), "beta_t": float(r1["t"][1]), "r2": r1["r2"],
        "alpha_ann_2x_costs": float(r2["b"][0] * ANN_M), "alpha_t_2x_costs": float(r2["t"][0]),
        "alpha_ann_gross": float(a_g * ANN_M), "alpha_t_gross": float(rg["t"][0]),
        "breakeven_cost_bp_per_side": be,
        "net_sharpe": sharpe(net, ANN_M), "net_sharpe_2x_costs": sharpe(net2, ANN_M),
        "gross_sharpe": sharpe(g, ANN_M), "spy_sharpe_same_months": sharpe(x, ANN_M),
        "share_months_invested": float(mt["w"].mean()),
        "n_switches": int(mt["dw"].sum()),
        "turnover_per_year": float(tu.mean() * ANN_M),
        "skewness_monthly": skew(net),
        "worst_month": float(net.min()),
        "halves": halves,
    }
    return out, net


def run_t2(f, rfm, m_arr, thr_arr, first_hold, label):
    mt, w_daily = dix_timing(f, rfm, m_arr, thr_arr, first_hold)
    blk, net_m = monthly_block(mt, COST["SPY"])
    mt["net"] = net_m
    # daily version of the same positions (for the worst day and the drawdown)
    g, tu, bo = strat_parts(w_daily, f["r_SPY"], f["rf"], 0.0, 1)
    k0 = idx_on_or_after(f["dates"], mt["decision_date"].iloc[0]) + 1
    k1 = idx_on_or_after(f["dates"], mt["last_return_date"].iloc[-1])
    sl = slice(k0, k1 + 1)
    net_d = g[sl] - COST["SPY"] * tu[sl]
    blk["worst_day"] = float(net_d.min())
    blk["max_drawdown_daily_compounded"] = max_drawdown(net_d)
    blk["skewness_daily"] = skew(net_d)
    blk["n_days"] = int(len(net_d))
    full_net_d = np.full(f["n"], np.nan)
    full_net_d[sl] = net_d
    blk["sample_start"], blk["sample_end"] = mt["month"].iloc[0], mt["month"].iloc[-1]
    blk["label"] = label
    return blk, mt, w_daily, full_net_d


# ============================================================================ T3
def run_t3(f):
    dates = f["dates"]
    n = f["n"]
    i0 = idx_on_or_after(dates, "2012-05-01")
    y = f["y_fwd21"]
    Xb = np.column_stack([np.ones(n), f["rank_lag"], f["logvix_lag"], f["logrv1"], f["logrv5"], f["logrv21"]])
    Xa = np.delete(Xb, 1, axis=1)
    valid = np.isfinite(y) & np.all(np.isfinite(Xb), axis=1)
    valid[:i0] = False
    r = f["r_SPY"]
    rf = f["rf"]
    last_ret = int(np.flatnonzero(np.isfinite(r))[-1])
    last_any, _ = month_tables(f)
    # refits at each month end from 2013-04-30 whose weights earn a return inside the sample
    K = [int(k) for k in last_any.to_numpy() if dates[int(k)] >= pd.Timestamp("2013-04-30") and int(k) < last_ret]
    pred = {"a": np.full(n, np.nan), "b": np.full(n, np.nan)}
    fit_rows, gex_coefs = [], []
    idx = np.arange(n)
    for j, k in enumerate(K):
        rows = valid & (idx + 21 <= k)
        ba = np.linalg.lstsq(Xa[rows], y[rows], rcond=None)[0]
        bb = np.linalg.lstsq(Xb[rows], y[rows], rcond=None)[0]
        stop = K[j + 1] if j + 1 < len(K) else n
        pred["a"][k:stop] = Xa[k:stop] @ ba
        pred["b"][k:stop] = Xb[k:stop] @ bb
        fit_rows.append(int(rows.sum()))
        gex_coefs.append(float(bb[1]))
    k0 = K[0]
    W, PV, parts = {}, {}, {}
    for m in ("a", "b"):
        pv = np.exp(pred[m]) / 21.0
        if not np.all(np.isfinite(pv[k0: last_ret])):
            raise SystemExit("missing predicted variance inside the T3 sample")
        inv = np.zeros(n)
        inv[k0:] = 1.0 / pv[k0:]
        c = np.full(n, np.nan)
        cnt = np.arange(1, n - k0 + 1)
        c[k0:] = 1.0 / (np.cumsum(inv[k0:]) / cnt)
        w = np.zeros(n)
        w[k0:] = np.minimum(2.0, c[k0:] / pv[k0:])
        w = np.nan_to_num(w)
        W[m], PV[m] = w, pv
        parts[m] = {dl: strat_parts(w, r, rf, 0.0, dl) for dl in (1, 2)}
    res = {}
    nets = {}
    for label, dl in (("primary", 1), ("delayed", 2)):
        a, b = k0 + dl, last_ret
        sl = slice(a, b + 1)
        ga, ta, _ = (z[sl] for z in parts["a"][dl])
        gb, tb, _ = (z[sl] for z in parts["b"][dl])
        cost = COST["SPY"]
        na, nb = ga - cost * ta, gb - cost * tb
        na2, nb2 = ga - 2 * cost * ta, gb - 2 * cost * tb
        d1 = sharpe(nb, ANN_D) - sharpe(na, ANN_D)
        d2 = sharpe(nb2, ANN_D) - sharpe(na2, ANN_D)
        dg = sharpe(gb, ANN_D) - sharpe(ga, ANN_D)
        boot = boot_sharpe_diff(na, nb)
        blk = {"sample_start": ds(dates[a]), "sample_end": ds(dates[b]), "n_obs": int(b - a + 1),
               "sharpe_diff_net": d1, "sharpe_diff_net_2x_costs": d2, "sharpe_diff_gross": dg,
               "bootstrap": boot,
               "net_sharpe_a": sharpe(na, ANN_D), "net_sharpe_b": sharpe(nb, ANN_D),
               "gross_sharpe_a": sharpe(ga, ANN_D), "gross_sharpe_b": sharpe(gb, ANN_D),
               "net_sharpe_2x_costs_a": sharpe(na2, ANN_D), "net_sharpe_2x_costs_b": sharpe(nb2, ANN_D),
               "spy_sharpe_same_days": sharpe(r[sl] - rf[sl], ANN_D)}

        def diff_at(cst, ga=ga, ta=ta, gb=gb, tb=tb):
            return sharpe(gb - cst * tb, ANN_D) - sharpe(ga - cst * ta, ANN_D)

        if diff_at(0.0) <= 0:
            be, be_note = None, "difference not positive at zero cost"
        elif diff_at(BE_CMAX) > 0:
            be, be_note = None, "difference stays positive up to 1000 bp per side"
        else:
            be, be_note = float(brentq(diff_at, 0.0, BE_CMAX, xtol=1e-9) * 1e4), None
        blk["breakeven_cost_bp_per_side"] = be
        blk["breakeven_note"] = be_note
        for m, nn, tt in (("a", na, ta), ("b", nb, tb)):
            blk["max_drawdown_" + m] = max_drawdown(nn)
            blk["worst_day_" + m] = float(nn.min())
            blk["skewness_" + m] = skew(nn)
            blk["turnover_mean_abs_dw_per_day_" + m] = float(tt.mean())
        if label == "primary":
            blk["ledoit_wolf_2008_hac"] = lw_hac_test(na, nb)
            bench = r[sl] - rf[sl]
            alb = ols_nw(nb, np.column_stack([np.ones(len(nb)), bench]), 5)
            ala = ols_nw(na, np.column_stack([np.ones(len(na)), bench]), 5)
            abx = ols_nw(nb, np.column_stack([np.ones(len(nb)), na]), 5)
            blk["alpha_b_on_spy_ann"] = float(alb["b"][0] * ANN_D)
            blk["alpha_b_on_spy_t"] = float(alb["t"][0])
            blk["beta_b_on_spy"] = float(alb["b"][1])
            blk["alpha_a_on_spy_ann"] = float(ala["b"][0] * ANN_D)
            blk["alpha_a_on_spy_t"] = float(ala["t"][0])
            blk["alpha_b_on_a_ann"] = float(abx["b"][0] * ANN_D)
            blk["alpha_b_on_a_t"] = float(abx["t"][0])
            blk["beta_b_on_a"] = float(abx["b"][1])
            blk["alpha_nw_lags"] = 5
            h1, h2 = half_slices(len(nb))
            blk["half1"] = {"start": ds(dates[a]), "end": ds(dates[a + h1.stop - 1]),
                            "sharpe_diff_net": sharpe(nb[h1], ANN_D) - sharpe(na[h1], ANN_D),
                            "net_sharpe_a": sharpe(na[h1], ANN_D), "net_sharpe_b": sharpe(nb[h1], ANN_D)}
            blk["half2"] = {"start": ds(dates[a + h2.start]), "end": ds(dates[b]),
                            "sharpe_diff_net": sharpe(nb[h2], ANN_D) - sharpe(na[h2], ANN_D),
                            "net_sharpe_a": sharpe(na[h2], ANN_D), "net_sharpe_b": sharpe(nb[h2], ANN_D)}
            for m in ("a", "b"):
                wv = W[m][a - 1: b]
                blk["mean_weight_" + m] = float(wv.mean())
                blk["share_days_weight_capped_" + m] = float(np.mean(wv >= 2.0 - 1e-12))
            blk["corr_weights_a_b"] = float(np.corrcoef(W["a"][a - 1: b], W["b"][a - 1: b])[0, 1])
            blk["corr_net_a_b"] = float(np.corrcoef(na, nb)[0, 1])
            nets["a"], nets["b"] = na, nb
            nets["sl"] = sl
        else:
            nets["a_d"], nets["b_d"], nets["sl_d"] = na, nb, sl
        res[label] = blk
    gc = np.array(gex_coefs)
    p = res["primary"]
    lw = p["ledoit_wolf_2008_hac"]["qs_prewhitened"]
    crit = {
        "criterion2_halves_ok": crit2(p["sharpe_diff_net"], [p["half1"]["sharpe_diff_net"],
                                                              p["half2"]["sharpe_diff_net"]]),
        "criterion3_2x_costs_ok": bool(p["sharpe_diff_net_2x_costs"] > 0),
        "criterion4_alpha_ok": bool(p["alpha_b_on_spy_ann"] > 0),
    }
    out = {
        "id": "T3", "family": "T",
        "rule": "volatility-managed SPY: weight(t) = min(2, c(t) / predicted variance(t)), predicted daily "
                "variance = exp(fitted log RV over t+1..t+21) / 21 from the M1 regression refitted at each month "
                "end on rows whose 21-day target has ended, (a) without and (b) with the GEX rank term; "
                "c(t) = 1 / mean of 1 / predicted variance over all days up to t; SPY cost 1 bp per side",
        "statistic_name": "net Sharpe(b) minus net Sharpe(a), annualized, daily net excess returns; centred "
                          "stationary bootstrap p (paired, mean block 21, 5000 draws); t_stat field holds the "
                          "Ledoit-Wolf (2008) HAC z (prewhitened QS kernel)",
        "predicted_sign": "positive",
        "estimate": p["sharpe_diff_net"], "t_stat": lw["z"],
        "p_one_sided": p["bootstrap"]["p_one_sided_centred"],
        "sign_as_predicted": bool(p["sharpe_diff_net"] > 0),
        "sample_start": p["sample_start"], "sample_end": p["sample_end"], "n_obs": p["n_obs"],
        "primary": p,
        "delayed_lower_bound": res["delayed"],
        "refits": {"n_refits": int(len(K)), "first_refit": ds(dates[K[0]]), "last_refit": ds(dates[K[-1]]),
                   "rows_in_first_fit": fit_rows[0], "rows_in_last_fit": fit_rows[-1],
                   "gex_coef_mean": float(gc.mean()), "gex_coef_min": float(gc.min()),
                   "gex_coef_max": float(gc.max()), "share_refits_gex_coef_negative": float(np.mean(gc < 0))},
        "criteria": crit,
        "postpub_part": None,
    }
    return out, W, PV, nets


# ============================================================================ exploratory
def run_exploratory(f, t1_pos, rfm):
    dates = f["dates"]
    rf = f["rf"]
    out = {"label": "exploratory analyses named in the prereg; labelled, no claims, not part of the Holm "
                    "families"}
    # (1) T1 on SSO and UPRO: same positions (SPY NAV sign, GEX(t-1)), traded in the leveraged fund
    first_dec = int(np.flatnonzero(np.isfinite(f["r_SPY"]) & np.isfinite(f["gex_lag"]))[0])
    lev = {}
    series = {}
    for k in ("SSO", "UPRO"):
        lev[k] = {}
        for label, dl in (("same_day", 1), ("delayed", 2)):
            g, tu, bo = strat_parts(t1_pos, f["r_" + k], rf, BORROW[k], dl)
            a, b = eval_window(f, first_dec, dl, f["r_SPY"])      # same return days as T1 on SPY
            sl = slice(a, b + 1)
            bench = f["r_SPY"][sl] - rf[sl]
            blk, net, _ = daily_block(g[sl], tu[sl], bo[sl], COST[k], bench, nw_lags=5)
            lev[k][label] = {kk: blk[kk] for kk in ("n_obs", "net_sharpe", "nw_t_mean", "p_one_sided",
                                                    "gross_sharpe", "net_sharpe_2x_costs",
                                                    "breakeven_cost_bp_per_side", "alpha_on_spy_ann",
                                                    "alpha_on_spy_t", "max_drawdown", "worst_day", "skewness")}
            lev[k][label]["sample_start"], lev[k][label]["sample_end"] = ds(dates[a]), ds(dates[b])
            if label == "same_day":
                full = np.full(f["n"], np.nan)
                full[sl] = net
                series["X_T1_" + k + "_net"] = full
    lev["costs"] = "SSO and UPRO: 3 bp per side, borrow 5% a year on shorts; signal identical to T1 (SPY NAV)"
    out["T1_on_SSO_UPRO"] = lev
    # (2) T1 with H(t-1) instead of the sign of GEX(t-1)
    posH, fadeH, _ = t1_positions(f["r_SPY"], f["H_lag"], "H")
    first_H = int(np.flatnonzero(np.isfinite(f["r_SPY"]) & np.isfinite(f["H_lag"]))[0])
    th = {}
    for label, dl in (("same_day", 1), ("delayed", 2)):
        g, tu, bo = strat_parts(posH, f["r_SPY"], rf, BORROW["SPY"], dl)
        a, b = eval_window(f, first_H, dl, f["r_SPY"])
        sl = slice(a, b + 1)
        bench = f["r_SPY"][sl] - rf[sl]
        blk, net, _ = daily_block(g[sl], tu[sl], bo[sl], COST["SPY"], bench, nw_lags=5)
        th[label] = {kk: blk[kk] for kk in ("n_obs", "net_sharpe", "nw_t_mean", "p_one_sided", "gross_sharpe",
                                            "net_sharpe_2x_costs", "breakeven_cost_bp_per_side",
                                            "alpha_on_spy_ann", "alpha_on_spy_t", "half1_net_sharpe",
                                            "half2_net_sharpe")}
        th[label]["sample_start"], th[label]["sample_end"] = ds(dates[a]), ds(dates[b])
        if label == "same_day":
            full = np.full(f["n"], np.nan)
            full[sl] = net
            series["X_T1H_net"] = full
            series["X_T1H_pos"] = posH
            # T1 sign rule on the same return days, for comparison
            g1, tu1, bo1 = strat_parts(t1_pos, f["r_SPY"], rf, BORROW["SPY"], 1)
            b1, _, _ = daily_block(g1[sl], tu1[sl], bo1[sl], COST["SPY"], bench, nw_lags=5)
            th["T1_sign_rule_same_days_net_sharpe"] = b1["net_sharpe"]
            th["T1_sign_rule_same_days_nw_t"] = b1["nw_t_mean"]
            th["share_decisions_fade"] = float(np.mean(fadeH[a - 1: b]))
    out["T1_with_H"] = th
    # (3) DIX at a 60-session horizon for T2
    thr_ok = np.flatnonzero(np.isfinite(f["thr60"]))
    last_any, _ = month_tables(f)
    first_hold = None
    for per, k in last_any.items():
        if int(k) - 1 >= thr_ok[0]:
            first_hold = per + 1
            break
    blk60, mt60, _, _ = run_t2(f, rfm, f["m60"], f["thr60"], first_hold, "DIX 60-session mean")
    out["T2_DIX_60"] = {kk: blk60[kk] for kk in ("sample_start", "sample_end", "n_obs", "alpha_ann", "alpha_t",
                                                  "p_one_sided", "net_sharpe", "gross_sharpe",
                                                  "share_months_invested", "alpha_ann_2x_costs",
                                                  "breakeven_cost_bp_per_side", "spy_sharpe_same_months")}
    # (4) VIX1D / VIX and next-day realized variance (S&P 500 close), decision date t, inputs dated t-1
    n = f["n"]
    yv = np.full(n, np.nan)
    yv[:-1] = logf(f["sq"][1:])
    ratio = np.log(f["vix1d_lag"] / f["vix_lag"])
    Xc = np.column_stack([np.ones(n), ratio, f["logvix_lag"], f["logrv1"], f["logrv5"], f["logrv21"]])
    ok = np.isfinite(yv) & np.all(np.isfinite(Xc), axis=1)
    ii = np.flatnonzero(ok)
    rc = ols_nw(yv[ii], Xc[ii], 5)
    r0 = ols_nw(yv[ii], Xc[ii][:, :2], 5)
    out["VIX1D_over_VIX_next_day_rv"] = {
        "target": "log of the squared S&P 500 return of t+1 (floored at 1e-8); predictor log(VIX1D(t-1) / VIX(t-1))",
        "sample_start": ds(dates[ii[0]]), "sample_end": ds(dates[ii[-1]]), "n_obs": int(len(ii)), "nw_lags": 5,
        "coef_no_controls": float(r0["b"][1]), "t_no_controls": float(r0["t"][1]), "r2_no_controls": r0["r2"],
        "coef_with_m1_controls": float(rc["b"][1]), "t_with_m1_controls": float(rc["t"][1]),
        "r2_with_controls": rc["r2"],
        "controls": "log VIX(t-1), log RV over 1, 5 and 21 sessions ending at t",
    }
    return out, series, mt60


# ============================================================================ output helpers
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, (pd.Timestamp,)):
        return ds(o)
    return o


# ---------------------------------------------------------------------------- public rounding (2027-01-02)
PUBLIC_ROUNDING = ("Worst-day, worst-week and worst-month values are given to 3 significant digits in this public "
                   "copy. Full values are in the private copy or can be recomputed from the private series.")


def round3(x):
    """3 significant digits for a finite float; ints, bools, None and strings are returned unchanged."""
    return float(format(x, ".3g")) if isinstance(x, float) and math.isfinite(x) else x


def public_rounding(doc):
    """Public copy only (rule of 2027-01-02). A worst day, week or month can be a single issuer NAV observation, so
    the public copy gives it to 3 significant digits (round3): every float under a key that starts with 'worst_' (at
    any depth), every float in a comparison row whose first element (list) or 'name' (dict) starts with 'worst_',
    and every decimal number with 4 or more significant digits in a text on a worst day, week or month. Adds the
    top-level key 'public_rounding'. Nothing is recomputed; the private copies are written without this step."""

    def text3(s):
        low = s.lower().replace("_", " ").replace("-", " ")
        if not any("worst " + w in low for w in ("day", "week", "month")):
            return s
        words = s.split(" ")
        for i, w in enumerate(words):
            core = w.strip("([{'\"").rstrip(")]}'\",;:.%")
            digits = core.lstrip("+-").replace(".", "", 1)
            if core.count(".") == 1 and digits.isascii() and digits.isdigit() and len(digits.lstrip("0")) >= 4:
                words[i] = w.replace(core, format(float(core), ".3g"), 1)
        return " ".join(words)

    def walk(o, worst=False):
        if isinstance(o, dict):
            worst = worst or str(o.get("name", "")).startswith("worst_")
            return {k: walk(v, worst or str(k).startswith("worst_")) for k, v in o.items()}
        if isinstance(o, list):
            worst = worst or (bool(o) and isinstance(o[0], str) and o[0].startswith("worst_"))
            return [walk(v, worst) for v in o]
        if isinstance(o, str):
            return text3(o)
        return round3(o) if worst else o

    out = walk(doc)
    out["public_rounding"] = PUBLIC_ROUNDING
    return out


def main():
    t_start = time.time()
    d, rfm, rf_info, sessions = load()
    f = build_features(d)
    dates = f["dates"]
    print("data", ds(dates[0]), ds(dates[-1]), len(dates))

    m1, m1_rows = run_m1(f)
    print("M1", round(m1["estimate"], 4), round(m1["t_stat"], 2), m1["p_one_sided"])
    m2, m2_rows = run_m2(f)
    print("M2", round(m2["estimate"], 4), round(m2["t_stat"], 2), m2["p_one_sided"])
    m3, m3_tab = run_m3(f)
    print("M3", round(m3["estimate"], 4), round(m3["t_stat"], 2), m3["p_one_sided"])
    t1, t1_pos, t1_series = run_t1(f)
    print("T1", round(t1["estimate"], 3), round(t1["t_stat"], 2), t1["p_one_sided"],
          "delayed", round(t1["delayed_lower_bound"]["net_sharpe"], 3))
    t2_blk, t2_tab, t2_w, t2_net_d = run_t2(f, rfm, f["m20"], f["thr20"], "2012-06", "DIX 20-session mean")
    t2_crit = {
        "criterion2_halves_ok": crit2(t2_blk["alpha_ann"], [t2_blk["halves"]["half1"]["alpha_ann"],
                                                            t2_blk["halves"]["half2"]["alpha_ann"]]),
        "criterion3_2x_costs_ok": bool(t2_blk["alpha_ann_2x_costs"] > 0),
        "criterion4_alpha_ok": bool(t2_blk["alpha_ann"] > 0),
    }
    t2 = {
        "id": "T2", "family": "T",
        "rule": "at each month-end close t hold SPY for the next month if the mean of DIX over the 20 sessions "
                "ending t-1 is above the median of all values of that 20-session mean dated up to t-1 (at least "
                "252), else cash; SPY cost 1 bp per side",
        "statistic_name": "alpha (annualized, x12) of monthly net excess returns on SPY monthly excess returns; "
                          "Newey-West t, 3 lags",
        "predicted_sign": "positive",
        "estimate": t2_blk["alpha_ann"], "t_stat": t2_blk["alpha_t"], "p_one_sided": t2_blk["p_one_sided"],
        "sign_as_predicted": bool(t2_blk["alpha_ann"] > 0),
        "sample_start": t2_blk["sample_start"], "sample_end": t2_blk["sample_end"], "n_obs": t2_blk["n_obs"],
        "primary": t2_blk,
        "criteria": t2_crit,
        "postpub_part": None,
        "note_last_month": "the last SPY NAV is 2026-12-30, so the 2026-12 holding month ends at that close",
    }
    print("T2", round(t2["estimate"], 4), round(t2["t_stat"], 2), t2["p_one_sided"])
    t3, t3_W, t3_PV, t3_nets = run_t3(f)
    print("T3", round(t3["estimate"], 4), "LW z", round(t3["t_stat"], 2), "boot p", t3["p_one_sided"])
    expl, expl_series, mt60 = run_exploratory(f, t1_pos, rfm)

    # ------------------------------------------------------------------ checks (statistics only)
    rs, rx = f["r_SPY"], f["r_spx"]
    both = np.isfinite(rs) & np.isfinite(rx)
    h_in, h_ex = f["H_lag"][m2_rows], lag(f["H_excl"])[m2_rows]
    e_idx = np.array([dates.get_loc(pd.Timestamp(e)) for e in m3_tab["expiry"]])
    h3_in, h3_ex = f["H"][e_idx - 1], f["H_excl"][e_idx - 1]
    ok3 = np.isfinite(h3_in) & np.isfinite(h3_ex)
    checks = {
        "H_convention_sensitivity": {
            "used": "median of all GEX values dated up to t-1, GEX(t-1) included (as clarifications 3 and 7)",
            "m2_decision_days_where_H_changes_if_GEX_t_minus_1_excluded_from_median": int(np.sum(h_in != h_ex)),
            "m2_decision_days": int(len(h_in)),
            "m3_months_where_H_changes_if_excluded": int(np.sum(h3_in[ok3] != h3_ex[ok3])),
        },
        "sessions_in_span": int(f["n"]),
        "span": [ds(dates[0]), ds(dates[-1])],
        "spy_nav_last_date": ds(dates[np.flatnonzero(np.isfinite(d["nav_SPY"].to_numpy()))[-1]]),
        "corr_spy_nav_return_vs_spx_close_return": float(np.corrcoef(rs[both], rx[both])[0, 1]),
        "days_abs_diff_spy_vs_spx_return_gt_20bp": int(np.sum(np.abs(rs[both] - rx[both]) > 0.002)),
        "gex_rows_exactly_zero": int(np.sum(f["gex"] == 0)),
        "share_sessions_gex_negative_in_T1_decisions": float(np.mean(f["gex_lag"][1:-1] < 0)),
        "spx_zero_return_days": int(np.sum(rx[np.isfinite(rx)] == 0)),
        "rf": rf_info,
        "rf_daily_resolution": "the daily French RF in factors_d is rounded to whole basis points per day",
    }

    # ------------------------------------------------------------------ private outputs
    daily = pd.DataFrame(index=dates)
    daily["r_spx"] = f["r_spx"]
    daily["r_spy"] = f["r_SPY"]
    daily["rf"] = f["rf"]
    daily["gex_rank_lag1"] = f["rank_lag"]
    daily["H_lag1"] = f["H_lag"]
    daily["dix20_signal_lag1"] = np.where(np.isfinite(f["thr20"]), (f["m20"] > f["thr20"]).astype(float),
                                          np.nan)
    daily["dix20_signal_lag1"] = lag(daily["dix20_signal_lag1"].to_numpy())
    daily["m1_target_log_rv_fwd21"] = f["y_fwd21"]
    daily["log_vix_lag1"] = f["logvix_lag"]
    daily["log_rv1"] = f["logrv1"]
    daily["log_rv5"] = f["logrv5"]
    daily["log_rv21"] = f["logrv21"]
    daily["m1_sample"] = np.isin(np.arange(f["n"]), m1_rows)
    daily["m2_sample"] = np.isin(np.arange(f["n"]), m2_rows)
    daily["T1_pos_set_at_close"] = t1_pos
    daily["T1_net_ret"] = t1_series["primary"][0]
    daily["T1_gross_ret"] = t1_series["primary"][1]
    daily["T1_delayed_net_ret"] = t1_series["delayed"][0]
    daily["T2_w_set_at_close"] = t2_w
    daily["T2_net_ret_daily"] = t2_net_d
    for m in ("a", "b"):
        daily["T3" + m + "_pred_var"] = t3_PV[m]
        daily["T3" + m + "_w_set_at_close"] = t3_W[m]
        col = np.full(f["n"], np.nan)
        col[t3_nets["sl"]] = t3_nets[m]
        daily["T3" + m + "_net_ret"] = col
        col = np.full(f["n"], np.nan)
        col[t3_nets["sl_d"]] = t3_nets[m + "_d"]
        daily["T3" + m + "_delayed_net_ret"] = col
    for k, v in expl_series.items():
        daily[k] = v
    daily.to_parquet(private_path(PRIV_DAILY))
    t2_tab = t2_tab.assign(kind="T2")
    mt60 = mt60.assign(kind="X_T2_DIX60")
    m3_out = m3_tab.assign(kind="M3")
    monthly = pd.concat([t2_tab, mt60, m3_out], ignore_index=True, sort=False)
    monthly.to_parquet(private_path(PRIV_MONTHLY))

    conventions = [
        "Returns are simple close-to-close returns: S&P 500 close from gex_dix_d for M1-M3 and for the T3 "
        "variance forecast; NAV of the fund traded (etf_nav_d, current split basis, price returns without "
        "distributions) for strategy and benchmark returns.",
        "Timing: GEX, DIX and Cboe values dated t-1 are used for a decision at the close of t; realized variance "
        "windows end at the close of t; a weight set at the close of t earns the return of t+1.",
        "Percentile rank of GEX(t-1): share of all GEX values dated up to t-1 that are <= GEX(t-1), at least 250 "
        "values. H(t-1) = 1 if GEX(t-1) is above the median of all GEX values dated up to t-1 (at least 250).",
        "Realized variances are sums of squared daily returns, floored at 1e-8 before logs.",
        "Newey-West: Bartlett kernel, no small-sample correction. One-sided p-values use the normal "
        "approximation in the predicted direction.",
        "Excess return of a strategy on day t+1 = w(t) (r(t+1) - RF(t+1)) - cost x |w(t) - w(t-1)| - borrow; "
        "the cost of the trade at the close of t is charged on day t+1; borrow = annual rate / 252 per day on "
        "short notional. Gross = before costs and borrow. 2x costs doubles the per-side cost (borrow unchanged; "
        "T1 also shows 2x costs and 2x borrow).",
        "RF: French daily RF for daily returns and French monthly RF for the monthly T2 returns; the last value "
        "is carried forward after 2026-10-30 (daily) and 2026-10 (monthly).",
        "Sharpe ratios: mean / sample standard deviation of net excess returns, x sqrt(252) daily, x sqrt(12) "
        "monthly. Maximum drawdown of compounded net excess returns. Skewness bias-corrected.",
        "Halves: the evaluation sample is split at its middle observation (first n // 2 observations, then the "
        "rest).",
        "Break-even cost: per-side cost at which the primary net statistic reaches zero; null if the statistic "
        "is not positive at zero cost.",
        "T3: regressions (a) and (b) are fitted on the same rows (M1 rows from 2012-05 whose 21-day target ended "
        "by the refit close); the refit at the last session of month m sets the weights from that close until the "
        "next refit; predictions start at the 2013-04-30 refit, so c(t) averages from that day.",
    ]
    deviations = [
        "T3 alpha regressions (b on SPY, b on a): Newey-West lags are not given in the prereg; 5 lags are used, "
        "as for the other daily tests (T1 and the T5 alpha in clarification 8). Detail filled in, no test changed.",
        "T2 monthly excess returns use the French monthly RF (carried forward for 2026-11 and 2026-12); the prereg "
        "says only 'French RF'. The daily RF is rounded to 1 bp per day, which compounds to errors of up to about "
        "11 bp a month. Detail filled in, no test changed.",
        "H(t-1) uses the median of all GEX values dated up to t-1 including GEX(t-1) itself, the convention of "
        "clarifications 3 and 7; the prereg wording '250 prior days' could also be read as excluding it. The "
        "number of days whose H would change is reported in checks. Interpretation, no test changed.",
    ]
    data_issues = [
        "The last SPY NAV is 2026-12-30: T1 and T3 end on that day and the 2026-12 holding month of T2 ends at "
        "the 2026-12-30 close, one session short (the monthly RF of the month is carried forward in full).",
        "The daily French RF is rounded to whole basis points per day; compounded over a month it differs from the "
        "monthly French RF by up to about 11 bp. Daily tests use the daily RF as registered; T2 uses the monthly "
        "RF.",
        "SPY NAV returns are price returns: the NAV drops on SPY ex-dividend days (63 days with |SPY NAV return "
        "minus S&P 500 close return| > 20 bp). Strategy and benchmark returns both omit distributions "
        "(clarification 1). The T1 signal sign(r(t)) is biased negative on ex-dividend days.",
        "GEX is exactly zero on one session; T1 holds no position on the next day (clarification 6); the M1 rank "
        "and H keep the value as printed.",
        "The S&P 500 close is unchanged on one session, so the 1-day realized variance of that row is floored at "
        "1e-8 (clarification 3).",
        "D2 notes GEX spikes on monthly expiration Fridays in 2011-2014; values are used as printed.",
    ]
    out = {
        "prefix": "X1",
        "title": "Dealer gamma as a restoring force: M1, M2, M3, T1, T2, T3 (round 4, group X1)",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script": rel(Path(__file__)),
        "how_to_run": "python3 -B experiments/X1_dealer_gamma.py",
        "prereg": "report/PREREG_round4.md (tables and clarifications 1-8, 14, 15)",
        "inputs": [rel(CLEAN / "gex_dix_d.parquet"), rel(CLEAN / "cboe_indices_d.parquet") + " (VIX, VIX1D)",
                   rel(CLEAN / "etf_nav_d.parquet") + " (SPY, SSO, UPRO; returns only)",
                   rel(CLEAN / "factors_d.parquet") + " (RF)", rel(CLEAN / "factors_m.parquet") + " (RF)"],
        "attribution": ATTRIBUTION,
        "public_content": "statistics only: no daily or monthly series, no values keyed by date, no levels of GEX, "
                          "DIX, VIX, NAV or prices; series are in the private outputs",
        "conventions": conventions,
        "tests": {"M1": m1, "M2": m2, "M3": m3, "T1": t1, "T2": t2, "T3": t3},
        "holm_note": "Holm's correction within each family is applied later by the audit; raw one-sided p-values "
                     "are reported here",
        "exploratory": expl,
        "checks": checks,
        "deviations": deviations,
        "data_issues": data_issues,
        "literature": LITERATURE,
        "private_outputs": [rel(private_path(PRIV_DAILY)), rel(private_path(PRIV_MONTHLY))],
        "run_seconds": round(time.time() - t_start, 1),
    }
    txt = json.dumps(public_rounding(clean(out)), indent=1, allow_nan=False)   # worst_* to 3 digits
    OUT_JSON.write_text(txt + "\n")
    print("wrote", rel(OUT_JSON), "and", rel(private_path(PRIV_DAILY)), rel(private_path(PRIV_MONTHLY)))
    print("seconds", out["run_seconds"])


if __name__ == "__main__":
    main()
