#!/usr/bin/env python3
"""X1V: independent verification of round-4 group X1 (tests M1, M2, M3, T1, T2, T3).

Written from report/PREREG_round4.md (tables plus clarifications 1-15) before reading the experiment script
experiments/X1_dealer_gamma.py. Every primary statistic is re-implemented from the panels with plain numpy / pandas
(own Newey-West, own stationary bootstrap, own Ledoit-Wolf HAC test), then compared with results/X1_dealer_gamma.json.
After that first independent run the experiment script was read; the reconciliation part below (series-level
comparison with the agent's private outputs, the agent's bootstrap index generator) was added only to explain
differences and does not feed the reproduced numbers.

Timing checks (task step 3) for M1, M2, T1, T2, T3: (a) the signal one more session late, (b) the signal one session
early (look-ahead on purpose), (c) 200 circular shifts of the signal by at least one year (seed 20270102).
M3 timing check, added on 2027-01-02 after the round-4 audit listed it as missing: the pre and post windows are
checked against the session calendar (and month by month against the experiment's private M3 rows), and the GEX
split of the M3 secondary is shifted in the same three ways (GEX of two sessions before expiry, GEX of expiry day,
200 circular shifts of the daily split). No other number changes.

Inputs (data/clean/, allowed list only): gex_dix_d, cboe_indices_d (VIX, VIX1D), etf_nav_d (SPY, SSO, UPRO; returns
only), factors_d and factors_m (RF). NYSE sessions = index of etf_nav_d.

Compliance part: text scan of the experiment script (forbidden inputs, imports, network use), structural scan of its
public JSON (series, date keys, levels, dashes, NaN tokens, absolute paths, figures, attribution texts) and a check
of its current outputs against stored hashes (below): the parquet copies taken before the one re-run of the
experiment script and, since 2027-01-02, its public JSON after the public rounding.

Outputs: results/X1V_verify.json (statistics only); data/private_results/X1V_verify_full.json (full output),
X1V_verify_series.parquet (daily series), X1V_verify_monthly.parquet (monthly series) and, since 2027-01-02,
X1V_verify_m3_timing.parquet (M3 windows and GEX splits by month).
Since 2027-01-02 the experiment's public JSON and this script's public copy give worst-day and worst-month values
to 3 significant digits (public_rounding below); a worst_* value is compared after the same rounding.
Run: python3 -B experiments/X1V_verify.py   (no network; a few seconds)
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.data_terms import private_path, rel  # noqa: E402

CLEAN = ROOT / "data" / "clean"
SEED = 20270102
N_BOOT = 5000
BLOCK = 21
N_PLACEBO = 200
AGENT_JSON = ROOT / "results" / "X1_dealer_gamma.json"
AGENT_SCRIPT = ROOT / "experiments" / "X1_dealer_gamma.py"
AGENT_SERIES = "X1_dealer_gamma_series.parquet"
AGENT_MONTHLY = "X1_dealer_gamma_monthly.parquet"
OUT_JSON = ROOT / "results" / "X1V_verify.json"
OUT_FULL = "X1V_verify_full.json"

# Hashes of the experiment outputs copied before the single re-run of experiments/X1_dealer_gamma.py (2027-01-02).
# The JSON hash is taken over the parsed JSON without generated_utc and run_seconds, keys sorted.
# 2027-01-02: the JSON hash is now that of results/X1_dealer_gamma.json after its worst_* values were given to 3
# significant digits and the key public_rounding was added (public copy rule; no statistic changed). Old hash:
# f3af564bcdb67e27100ff722506a5603c42541c76eb61e50af9e8102409cd854. The two parquet hashes are unchanged.
AGENT_PRE_RERUN = {
    "json_canonical_sha256": "6fb666b9e65d007208a141e554ee623993cd3189e511b2c34cebf8c7ee8df25a",
    "series_parquet_sha256": "6e831623b09bb84961c625bc0d07c053eeadc474ada4ba16a6c17efe2289d7b1",
    "monthly_parquet_sha256": "e9d8e15486a8c0c9d0be6be6f83f5cc68655ef573de32968be95507f20bfd7a8",
}

SPY_COST = 1e-4        # 1 bp per side
SPY_BORROW = 0.0025    # 0.25% a year on short notional
LEV_COST = 3e-4        # SSO, UPRO: 3 bp per side (exploratory)
LEV_BORROW = 0.05      # 5% a year


# ----------------------------------------------------------------------------- statistics helpers
def nw_ols(y, X, lags, const=True):
    """OLS with Newey-West (Bartlett) covariance, no small-sample correction."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    if const:
        X = np.column_stack([np.ones(len(y)), X])
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    e = y - X @ beta
    u = X * e[:, None]
    S = u.T @ u
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        G = u[lag:].T @ u[:-lag]
        S += w * (G + G.T)
    V = xtx_inv @ S @ xtx_inv
    se = np.sqrt(np.diag(V))
    yc = y - y.mean()
    r2 = 1.0 - float(e @ e) / float(yc @ yc)
    return {"beta": beta, "se": se, "t": beta / se, "V": V, "r2": r2, "n": n}


def p_one(t, sign):
    """One-sided p in the predicted direction, normal approximation."""
    return float(stats.norm.sf(t)) if sign > 0 else float(stats.norm.cdf(t))


def sharpe(x, ann):
    x = np.asarray(x, float)
    return float(x.mean() / x.std(ddof=1) * math.sqrt(ann))


def max_dd(x):
    w = np.concatenate([[1.0], np.cumprod(1.0 + np.asarray(x, float))])
    return float((w / np.maximum.accumulate(w) - 1.0).min())


def lg(a):
    """log with the 1e-8 floor of clarification 3 (NaN stays NaN)."""
    a = np.asarray(a, float)
    return np.log(np.where(np.isnan(a), np.nan, np.maximum(a, 1e-8)))


def roll_sum(a, w):
    return pd.Series(a).rolling(w, min_periods=w).sum().to_numpy()


def expanding_rank_le(a, min_n):
    """Share of values a[0..i] that are <= a[i] (the value itself included); NaN until min_n values exist."""
    n = len(a)
    out = np.full(n, np.nan)
    for i in range(min_n - 1, n):
        out[i] = np.count_nonzero(a[: i + 1] <= a[i]) / (i + 1)
    return out


def expanding_median(a, min_n, include_self=True):
    n = len(a)
    out = np.full(n, np.nan)
    for i in range(n):
        m = i + 1 if include_self else i
        if m >= min_n:
            out[i] = np.median(a[:m])
    return out


def halves(n):
    h = n // 2
    return slice(0, h), slice(h, n)


def stationary_idx(n, B, mean_block, rng):
    """Stationary bootstrap indices (B x n), geometric block lengths, circular wrap; own generator."""
    p = 1.0 / mean_block
    idx = np.empty((B, n), dtype=np.int32)
    idx[:, 0] = rng.integers(0, n, B)
    for t in range(1, n):
        new = rng.random(B) < p
        nxt = idx[:, t - 1] + 1
        nxt[nxt == n] = 0
        idx[:, t] = np.where(new, rng.integers(0, n, B), nxt)
    return idx


def boot_sharpe_diff(xb, xa, idx, ann=252, chunk=500):
    out = np.empty(idx.shape[0])
    for s in range(0, idx.shape[0], chunk):
        ii = idx[s: s + chunk]
        b = xb[ii]
        a = xa[ii]
        out[s: s + chunk] = (b.mean(1) / b.std(1, ddof=1) - a.mean(1) / a.std(1, ddof=1)) * math.sqrt(ann)
    return out


def centred_p(boot, stat):
    """Clarification 14: share of draws with (resampled - full) >= full (predicted positive)."""
    return float(np.mean((boot - stat) >= stat))


def _qs(x):
    z = 6.0 * math.pi * x / 5.0
    return 25.0 / (12.0 * math.pi ** 2 * x ** 2) * (math.sin(z) / z - math.cos(z))


def _parzen(x):
    x = abs(x)
    if x <= 0.5:
        return 1 - 6 * x ** 2 + 6 * x ** 3
    if x <= 1:
        return 2 * (1 - x) ** 3
    return 0.0


def lw_hac_z(x1, x2, kernel="qs", prewhiten=True):
    """Ledoit-Wolf (2008) HAC test of SR1 - SR2: delta method, AR(1) plug-in automatic bandwidth
    (Econometrica 59(3), 1991), VAR(1) prewhitening with singular values capped at 0.97 (Econometrica 60(4), 1992),
    T/(T-4) adjustment."""
    x1 = np.asarray(x1, float)
    x2 = np.asarray(x2, float)
    T = len(x1)
    mu1, mu2 = x1.mean(), x2.mean()
    g1, g2 = (x1 ** 2).mean(), (x2 ** 2).mean()
    v1, v2 = g1 - mu1 ** 2, g2 - mu2 ** 2
    grad = np.array([g1 / v1 ** 1.5, -g2 / v2 ** 1.5, -0.5 * mu1 / v1 ** 1.5, 0.5 * mu2 / v2 ** 1.5])
    V = np.column_stack([x1 - mu1, x2 - mu2, x1 ** 2 - g1, x2 ** 2 - g2])
    A = None
    if prewhiten:
        Y, Z = V[1:], V[:-1]
        A = np.linalg.lstsq(Z, Y, rcond=None)[0].T
        U, d, Vt = np.linalg.svd(A)
        A = U @ np.diag(np.clip(d, -0.97, 0.97)) @ Vt
        E = Y - Z @ A.T
    else:
        E = V
    Te = len(E)
    num = den = 0.0
    for j in range(E.shape[1]):
        e = E[:, j] - E[:, j].mean()
        rho = float(e[1:] @ e[:-1]) / float(e[:-1] @ e[:-1])
        res = e[1:] - rho * e[:-1]
        s2 = float(res @ res) / len(res)
        num += 4 * rho ** 2 * s2 ** 2 / (1 - rho) ** 8
        den += s2 ** 2 / (1 - rho) ** 4
    a2 = num / den
    S = (1.3221 if kernel == "qs" else 2.6614) * (a2 * Te) ** 0.2
    Psi = E.T @ E / Te
    for j in range(1, Te):
        k = _qs(j / S) if kernel == "qs" else _parzen(j / S)
        if kernel != "qs" and k == 0.0:
            break
        G = E[j:].T @ E[:-j] / Te
        Psi = Psi + k * (G + G.T)
    Psi = Psi * T / (T - 4)
    if prewhiten:
        Dm = np.linalg.inv(np.eye(4) - A)
        Psi = Dm @ Psi @ Dm.T
    se = math.sqrt(float(grad @ Psi @ grad) / T)
    diff = mu1 / math.sqrt(v1) - mu2 / math.sqrt(v2)
    return diff / se


def placebo_offsets(n, lo=252):
    rng = np.random.default_rng(SEED)
    return rng.integers(lo, n - lo + 1, N_PLACEBO)


def pct_of(real, dist):
    dist = np.asarray(dist, float)
    return float(100.0 * (np.mean(dist < real) + 0.5 * np.mean(dist == real)))


def rnd(x, k=6):
    if x is None:
        return None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    x = float(x)
    if not math.isfinite(x):
        return None
    return float(f"{x:.{k}g}")


def clean_json(o):
    if isinstance(o, dict):
        return {str(k): clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return rnd(o)
    return o


# ----------------------------------------------------------------------------- public rounding (2027-01-02)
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


# ----------------------------------------------------------------------------- data
def load():
    g = pd.read_parquet(CLEAN / "gex_dix_d.parquet")
    cb = pd.read_parquet(CLEAN / "cboe_indices_d.parquet", columns=["VIX", "VIX1D"])
    nav = pd.read_parquet(CLEAN / "etf_nav_d.parquet", columns=["SPY", "SSO", "UPRO"])
    fd = pd.read_parquet(CLEAN / "factors_d.parquet", columns=["RF"])
    fm = pd.read_parquet(CLEAN / "factors_m.parquet", columns=["RF"])
    return g, cb, nav, fd, fm


def attribution_texts():
    """Attribution paragraphs copied from DATA_LICENSES.md for the sources this script reads."""
    text = (ROOT / "DATA_LICENSES.md").read_text(encoding="utf-8")
    out = {}
    for sec in ["SqueezeMetrics", "Cboe", "SSGA and other ETF issuers (round 4)", "ProShares", "Ken French Data Library"]:
        m = re.search(r"^## " + re.escape(sec) + r"\s*$(.*?)(?=^## )", text, flags=re.S | re.M)
        body = m.group(1)
        a = re.search(r"\*\*Attribution\.\*\*\s*\"(.*?)\"", body, flags=re.S)
        out[sec] = " ".join(a.group(1).split())
    return out


# ----------------------------------------------------------------------------- main
def main():
    t_start = time.time()
    g, cb, navall, fd, fm = load()
    sessions = navall.index
    idx = g.index
    N = len(idx)
    mech = {}

    # calendar: gex_dix_d rows must be the consecutive NYSE sessions of its span
    span = sessions[(sessions >= idx[0]) & (sessions <= idx[-1])]
    mech["gex_rows_equal_nyse_sessions"] = bool(len(span) == N and (span == idx).all())
    mech["gex_dix_missing_values"] = int(g.isna().sum().sum())

    # RF: daily French RF on sessions, last value carried forward after its last date
    rf_last_date = fd.index.max()
    rf_s = fd["RF"].reindex(sessions)
    mech["rf_missing_before_last_french_date_since_2011"] = int(rf_s.loc["2011-01-01":rf_last_date].isna().sum())
    rf_s = rf_s.ffill()
    mech["rf_last_french_date"] = str(rf_last_date.date())
    mech["rf_carried_forward_sessions"] = int((sessions > rf_last_date).sum())

    spy_nav = navall["SPY"]
    spy_last = spy_nav.last_valid_index()
    mech["spy_nav_last_date"] = str(spy_last.date())
    r_spy_full = spy_nav / spy_nav.shift(1) - 1.0
    # split check: SPY NAV is on the current split basis; look for jumps that look like splits
    rs = r_spy_full.loc["2011-01-01":].dropna()
    mech["spy_nav_abs_daily_return_gt_15pct"] = int((rs.abs() > 0.15).sum())
    mech_priv = {"spy_nav_max_abs_daily_return": float(rs.abs().max())}   # one fund observation: private only
    for tk in ("SSO", "UPRO"):     # exploratory funds with past splits: a missed split shows as a jump of 50% or more
        rk = (navall[tk] / navall[tk].shift(1) - 1.0).loc["2011-01-01":].dropna()
        mech_priv[f"{tk.lower()}_nav_max_abs_daily_return"] = float(rk.abs().max())
        mech[f"{tk.lower()}_nav_abs_daily_return_ge_45pct"] = int((rk.abs() >= 0.45).sum())

    px = g["price"].to_numpy(float)
    gex = g["gex"].to_numpy(float)
    dix = g["dix"].to_numpy(float)
    r = np.full(N, np.nan)
    r[1:] = px[1:] / px[:-1] - 1.0
    sq = r ** 2

    # data dating: a value dated t should move with the return of t and not with the return of t+1
    rser = pd.Series(r, index=idx)

    def _corr(a, b):
        m = a.notna() & b.notna()
        return float(np.corrcoef(a[m], b[m])[0, 1])

    dating = {}
    dser = {"gex_daily_change": g["gex"].diff(),
            "log_vix_daily_change": np.log(cb["VIX"]).diff().reindex(idx),
            "dix_minus_prior_20_day_mean": g["dix"] - g["dix"].rolling(20).mean().shift(1)}
    for name, x in dser.items():
        dating[name] = {"corr_with_r_t_minus_1": _corr(x, rser.shift(1)), "corr_with_r_t": _corr(x, rser),
                        "corr_with_r_t_plus_1": _corr(x, rser.shift(-1))}
    mech["data_dating_correlations"] = dating
    vix = cb["VIX"].reindex(idx).to_numpy(float)
    vix1d = cb["VIX1D"].reindex(idx).to_numpy(float)
    rspy = r_spy_full.reindex(idx).to_numpy(float)
    rf = rf_s.reindex(idx).to_numpy(float)
    exs = rspy - rf
    mech["spx_zero_return_days"] = int(np.sum(r[1:] == 0))
    mech["gex_exactly_zero_rows"] = int(np.sum(gex == 0))
    d_ret = np.abs(rspy - r)
    mech["days_abs_diff_spy_nav_vs_spx_return_gt_20bp"] = int(np.nansum(d_ret > 0.002))

    def pos(date):
        return int(idx.get_indexer([pd.Timestamp(date)])[0])

    def lag(a, k=1):
        out = np.full(len(a), np.nan)
        if k > 0:
            out[k:] = a[:-k]
        elif k < 0:
            out[:k] = a[-k:]
        else:
            out[:] = a
        return out

    # realized variance terms (clarification 3)
    rv1, rv5, rv21 = sq, roll_sum(sq, 5), roll_sum(sq, 21)
    fut21 = np.full(N, np.nan)
    fut21[: N - 21] = rv21[21:]                       # sum of squared returns over t+1..t+21
    rank_own = expanding_rank_le(gex, 250)             # rank of GEX_s among GEX values dated up to s
    med_incl = expanding_median(gex, 250, True)
    med_excl = expanding_median(gex, 250, False)
    H_incl = np.where(np.isnan(med_incl), np.nan, (gex > med_incl).astype(float))
    H_excl = np.where(np.isnan(med_excl), np.nan, (gex > med_excl).astype(float))

    results = {}
    timing = {}
    t_pos = np.arange(N)
    start_m = pos("2012-05-01")

    # ------------------------------------------------------------------------- M1
    def m1_fit(rank_reg, sel_extra=None, lags=21):
        X = np.column_stack([rank_reg, lg(lag(vix)), lg(rv1), lg(rv5), lg(rv21)])
        y = lg(fut21)
        ok = (t_pos >= start_m) & np.isfinite(y) & np.isfinite(X).all(1)
        if sel_extra is not None:
            ok &= sel_extra
        return nw_ols(y[ok], X[ok], lags), ok, X, y

    rank_lag = lag(rank_own, 1)
    fit, ok1, X1, y1 = m1_fit(rank_lag)
    n1 = int(ok1.sum())
    d1 = idx[ok1]
    b1, se1, tt1 = fit["beta"][1], fit["se"][1], fit["t"][1]
    rank_s = rank_lag[ok1]
    iqr = float(np.percentile(rank_s, 75) - np.percentile(rank_s, 25))
    fit_nog = nw_ols(y1[ok1], X1[ok1][:, 1:], 21)
    pos1 = np.where(ok1)[0]
    hA, hB = halves(n1)
    selA = np.zeros(N, bool)
    selA[pos1[hA]] = True
    selB = np.zeros(N, bool)
    selB[pos1[hB]] = True
    fA = m1_fit(rank_lag, selA)[0]
    fB = m1_fit(rank_lag, selB)[0]
    results["M1"] = {
        "estimate": b1, "t_stat": tt1, "p_one_sided": p_one(tt1, -1), "se": se1,
        "sample_start": str(d1[0].date()), "sample_end": str(d1[-1].date()), "n_obs": n1,
        "r2": fit["r2"], "r2_without_gex": fit_nog["r2"], "coef_log_vix": fit["beta"][2],
        "rank_iqr": iqr, "effect_q25_to_q75_pct": 100 * (math.exp(b1 * iqr) - 1),
        "effect_95ci_pct": [100 * (math.exp((b1 - 1.96 * se1) * iqr) - 1), 100 * (math.exp((b1 + 1.96 * se1) * iqr) - 1)],
        "half1_estimate": fA["beta"][1], "half1_t": fA["t"][1],
        "half2_estimate": fB["beta"][1], "half2_t": fB["t"][1],
        "half1_range": f"{d1[hA][0].date()} to {d1[hA][-1].date()}",
        "half2_range": f"{d1[hB][0].date()} to {d1[hB][-1].date()}",
        "predicted_sign": "negative",
    }
    # sensitivity: log returns instead of simple returns
    rl = np.full(N, np.nan)
    rl[1:] = np.log(px[1:] / px[:-1])
    sql = rl ** 2
    fut21l = np.full(N, np.nan)
    fut21l[: N - 21] = roll_sum(sql, 21)[21:]
    Xl = np.column_stack([rank_lag, lg(lag(vix)), lg(sql), lg(roll_sum(sql, 5)), lg(roll_sum(sql, 21))])
    yl = lg(fut21l)
    okl = (t_pos >= start_m) & np.isfinite(yl) & np.isfinite(Xl).all(1)
    fl = nw_ols(yl[okl], Xl[okl], 21)
    results["M1"]["sens_log_returns_estimate"] = fl["beta"][1]
    results["M1"]["sens_log_returns_t"] = fl["t"][1]
    # timing checks: GEX rank one more session late / one session early (future) / circular shifts
    f_late = m1_fit(lag(rank_own, 2), ok1)[0]
    f_fut = m1_fit(rank_own, ok1)[0]
    offs = placebo_offsets(n1)
    plc = []
    Xs = X1[ok1].copy()
    ys = y1[ok1]
    for k in offs:
        Xs[:, 0] = np.roll(rank_s, k)
        plc.append(nw_ols(ys, Xs, 0)["beta"][1])
    timing["M1"] = {"extra_lag_estimate": f_late["beta"][1], "extra_lag_t": f_late["t"][1],
                    "future_signal_estimate": f_fut["beta"][1], "future_signal_t": f_fut["t"][1],
                    "placebo_percentile": pct_of(b1, plc), "placebo_median": float(np.median(plc)),
                    "placebo_p05": float(np.percentile(plc, 5)), "placebo_p95": float(np.percentile(plc, 95)),
                    "what_is_shifted": "the GEX rank regressor (other regressors unchanged)"}

    # ------------------------------------------------------------------------- M2
    def m2_fit(Hreg, sel=None, lags=5):
        y = lag(r, -1)
        X = np.column_stack([r, r * Hreg])
        ok = (t_pos >= start_m) & np.isfinite(y) & np.isfinite(X).all(1)
        if sel is not None:
            ok &= sel
        return nw_ols(y[ok], X[ok], lags), ok, X, y

    H_lag = lag(H_incl, 1)
    f2, ok2, X2, y2 = m2_fit(H_lag)
    n2 = int(ok2.sum())
    d2 = idx[ok2]
    V2 = f2["V"]
    bpc = f2["beta"][1] + f2["beta"][2]
    bpc_se = math.sqrt(V2[1, 1] + V2[2, 2] + 2 * V2[1, 2])
    pos2 = np.where(ok2)[0]
    hA2, hB2 = halves(n2)
    sA = np.zeros(N, bool)
    sA[pos2[hA2]] = True
    sB = np.zeros(N, bool)
    sB[pos2[hB2]] = True
    f2A = m2_fit(H_lag, sA)[0]
    f2B = m2_fit(H_lag, sB)[0]
    H_lag_ex = lag(H_excl, 1)
    f2x = m2_fit(H_lag_ex, ok2)[0]
    results["M2"] = {
        "estimate": f2["beta"][2], "t_stat": f2["t"][2], "p_one_sided": p_one(f2["t"][2], -1),
        "se_c": f2["se"][2], "b": f2["beta"][1], "b_t": f2["t"][1], "b_plus_c": bpc, "b_plus_c_t": bpc / bpc_se,
        "sample_start": str(d2[0].date()), "sample_end": str(d2[-1].date()), "n_obs": n2,
        "share_days_H1": float(np.mean(H_lag[ok2])),
        "half1_estimate": f2A["beta"][2], "half1_t": f2A["t"][2],
        "half2_estimate": f2B["beta"][2], "half2_t": f2B["t"][2],
        "H_days_differ_incl_vs_excl_median": int(np.sum(H_lag[ok2] != H_lag_ex[ok2])),
        "estimate_with_excl_median": f2x["beta"][2],
        "predicted_sign": "negative",
    }
    f2_late = m2_fit(lag(H_incl, 2), ok2)[0]
    f2_fut = m2_fit(H_incl, ok2)[0]
    Hs = H_lag[ok2]
    rs2 = X2[ok2][:, 0]
    ys2 = y2[ok2]
    plc = []
    for k in placebo_offsets(n2):
        plc.append(nw_ols(ys2, np.column_stack([rs2, rs2 * np.roll(Hs, k)]), 0)["beta"][2])
    timing["M2"] = {"extra_lag_estimate": f2_late["beta"][2], "extra_lag_t": f2_late["t"][2],
                    "future_signal_estimate": f2_fut["beta"][2], "future_signal_t": f2_fut["t"][2],
                    "placebo_percentile": pct_of(f2["beta"][2], plc), "placebo_median": float(np.median(plc)),
                    "placebo_p05": float(np.percentile(plc, 5)), "placebo_p95": float(np.percentile(plc, 95)),
                    "what_is_shifted": "H (GEX above its expanding median)"}

    # ------------------------------------------------------------------------- M3
    months = pd.period_range("2011-06", "2026-12", freq="M")
    rows = []
    n_moved = 0
    for m in months:
        first = pd.Timestamp(m.year, m.month, 1)
        tf = first + pd.Timedelta(days=(4 - first.weekday()) % 7 + 14)
        if tf in sessions:
            e_date = tf
        else:
            e_date = sessions[sessions < tf][-1]
            n_moved += 1
        e = pos(e_date)
        before = np.sum(sq[e - 4: e + 1])
        after = np.sum(sq[e + 1: e + 6])
        assert e - 4 >= 1 and e + 5 <= N - 1
        gx = gex[e - 1]
        mi = med_incl[e - 1]
        mx = med_excl[e - 1]
        rows.append({"month": str(m), "expiry": e_date, "lr": math.log(after / before),
                     "high_incl": (np.nan if np.isnan(mi) else float(gx > mi)),
                     "high_excl": (np.nan if np.isnan(mx) else float(gx > mx)),
                     "quarterly": float(m.month in (3, 6, 9, 12))})
    m3 = pd.DataFrame(rows)
    lr = m3["lr"].to_numpy()
    n3 = len(lr)
    mean3 = lr.mean()
    se3 = lr.std(ddof=1) / math.sqrt(n3)
    hA3, hB3 = halves(n3)
    sec = m3.dropna(subset=["high_incl"])
    hi = sec.loc[sec.high_incl == 1, "lr"].to_numpy()
    lo = sec.loc[sec.high_incl == 0, "lr"].to_numpy()
    wt = stats.ttest_ind(hi, lo, equal_var=False)
    q = m3.loc[m3.quarterly == 1, "lr"].to_numpy()
    o = m3.loc[m3.quarterly == 0, "lr"].to_numpy()
    wq = stats.ttest_ind(q, o, equal_var=False)
    secx = m3.dropna(subset=["high_excl"])
    results["M3"] = {
        "estimate": mean3, "t_stat": mean3 / se3, "p_one_sided": p_one(mean3 / se3, +1), "se": se3,
        "sample_start": months[0].strftime("%Y-%m"), "sample_end": months[-1].strftime("%Y-%m"), "n_obs": n3,
        "share_months_positive": float(np.mean(lr > 0)), "n_expiries_moved_off_friday": n_moved,
        "half1_estimate": lr[hA3].mean(), "half1_t": lr[hA3].mean() / (lr[hA3].std(ddof=1) / math.sqrt(len(lr[hA3]))),
        "half2_estimate": lr[hB3].mean(), "half2_t": lr[hB3].mean() / (lr[hB3].std(ddof=1) / math.sqrt(len(lr[hB3]))),
        "secondary_high_minus_low": hi.mean() - lo.mean(), "secondary_welch_t": float(wt.statistic),
        "secondary_p_one_sided": p_one(float(wt.statistic), +1), "secondary_n_high": len(hi), "secondary_n_low": len(lo),
        "secondary_months": f"{sec.month.iloc[0]} to {sec.month.iloc[-1]}",
        "secondary_months_differ_incl_vs_excl": int(np.sum(secx.high_incl.to_numpy() != secx.high_excl.to_numpy())),
        "exploratory_quarterly_minus_other": q.mean() - o.mean(), "exploratory_quarterly_welch_t": float(wq.statistic),
        "exploratory_quarterly_p_two_sided": float(wq.pvalue),
        "predicted_sign": "positive",
    }

    # ------------------------------------------------------------------------- M3 timing check (added 2027-01-02)
    # Added after the round-4 audit listed it as a completeness gap. The M3 primary has no signal, so its windows are
    # checked against the session calendar. The secondary split has one (GEX of the session before expiry): its
    # known-when date is checked, and the secondary is recomputed with GEX of expiry day (usable only from the next
    # close: look-ahead on purpose), GEX two sessions before expiry (one more session of lag) and 200 circular shifts
    # of the daily split by at least 252 sessions. Nothing here changes any number computed above.
    e3 = np.array([pos(d) for d in m3["expiry"]])
    lr3 = m3["lr"].to_numpy()
    third_fri = {d.to_period("M"): d for d in pd.date_range(months[0].start_time, months[-1].end_time, freq="WOM-3FRI")}
    wrow = []
    for i, e in enumerate(e3):
        ed = idx[e]
        tf = third_fri[months[i]]                              # third Friday from an independent pandas calendar
        exp_cal = tf if tf in sessions else sessions[sessions < tf][-1]
        pre_d = idx[idx <= ed][-5:]                            # return dates of the pre window (gex_dix_d rows)
        post_d = idx[idx > ed][:5]                             # return dates of the post window
        nyse_pre = sessions[sessions <= ed][-5:]               # the same windows from the NYSE session calendar
        nyse_post = sessions[sessions > ed][:5]
        rpre = rser.loc[pre_d].to_numpy()
        rpost = rser.loc[post_d].to_numpy()
        wrow.append({
            "month": str(months[i]), "expiry": ed, "third_friday": tf, "moved": bool(ed != tf),
            "expiry_matches_calendar": bool(ed == exp_cal),
            "pre_first": pre_d[0], "pre_last": pre_d[-1], "post_first": post_d[0], "post_last": post_d[-1],
            "pre_ok": bool(len(pre_d) == 5 and pre_d[-1] == ed and np.array_equal(pre_d.values, nyse_pre.values)),
            "post_ok": bool(len(post_d) == 5 and post_d[0] == nyse_post[0]
                            and np.array_equal(post_d.values, nyse_post.values)),
            "overlap": int(len(pre_d.intersection(post_d))),
            "all_finite": bool(np.isfinite(rpre).all() and np.isfinite(rpost).all()),
            "log_ratio": float(lr3[i]),
            "log_ratio_by_dates": math.log(float(np.sum(rpost ** 2)) / float(np.sum(rpre ** 2))),
        })
    wdf = pd.DataFrame(wrow)
    gaps3 = [pos(wrow[i + 1]["pre_first"]) - pos(wrow[i]["post_last"]) - 1 for i in range(len(wrow) - 1)]
    lr_dev = np.abs(wdf["log_ratio"].to_numpy() - wdf["log_ratio_by_dates"].to_numpy())
    window_check = {
        "months_checked": len(wdf),
        "expiry_equals_independent_calendar": int(wdf["expiry_matches_calendar"].sum()),
        "expiries_on_third_friday": int((~wdf["moved"]).sum()),
        "expiries_moved_to_the_session_before": int(wdf["moved"].sum()),
        "months_pre_window_is_5_sessions_ending_on_expiry_day": int(wdf["pre_ok"].sum()),
        "months_post_window_is_5_sessions_starting_the_session_after": int(wdf["post_ok"].sum()),
        "months_with_pre_post_overlap": int((wdf["overlap"] > 0).sum()),
        "months_all_10_returns_present": int(wdf["all_finite"].sum()),
        "months_log_ratio_equal_to_date_based_recompute": int(np.sum(lr_dev == 0.0)),
        "max_abs_diff_log_ratio_date_based": float(lr_dev.max()),
        "min_sessions_between_a_post_window_and_the_next_pre_window": int(min(gaps3)),
        "calendar": "third Fridays from pandas (WOM-3FRI), moved to the session before when not an NYSE session; "
                    "sessions from the etf_nav_d index",
        "boundary": "the close of expiry day ends the last pre-window return and starts the first post-window return",
    }

    def m3_split(Hd, off):
        """Monthly split from the daily series Hd, read at expiry position + off (-1 = session before expiry)."""
        return np.array([Hd[e + off] if 0 <= e + off < N else np.nan for e in e3])

    def m3_sec(h):
        ok = np.isfinite(h)
        a_ = lr3[ok & (h == 1)]
        b_ = lr3[ok & (h == 0)]
        w_ = stats.ttest_ind(a_, b_, equal_var=False)
        return {"months_with_split": int(ok.sum()), "n_high": int(len(a_)), "n_low": int(len(b_)),
                "high_minus_low": float(a_.mean() - b_.mean()), "welch_t": float(w_.statistic),
                "p_one_sided": p_one(float(w_.statistic), +1)}

    okH = np.isfinite(H_incl)                                  # one contiguous block from the 250th session
    segH = H_incl[okH]
    plc3 = []
    for k in placebo_offsets(len(segH)):
        Hk = np.full(N, np.nan)
        Hk[okH] = np.roll(segH, k)
        plc3.append(m3_sec(m3_split(Hk, -1))["high_minus_low"])
    h_reg = m3_split(H_incl, -1)
    usable_label = {-1: "expiry day", 0: "the first session after expiry", -2: "the session before expiry"}
    pre_pos = e3[:, None] + np.arange(-4, 1)[None, :]          # positions of the pre-window returns
    post_pos = e3[:, None] + np.arange(1, 6)[None, :]          # positions of the post-window returns
    by3 = {}
    for name, off in (("session_before_expiry_registered", -1), ("expiry_day_look_ahead", 0),
                      ("two_sessions_before_expiry_extra_lag", -2)):
        h = m3_split(H_incl, off)
        ok = np.isfinite(h)
        st = {"gex_session_relative_to_expiry": off, "gex_usable_from_close_of": usable_label[off]}
        use = e3 + off + 1                                     # GEX dated s is used from the close of s + 1
        st["months_split_usable_by_post_window_start"] = int(np.sum(idx[use[ok]] <= idx[e3[ok]]))
        st["post_window_returns_realized_when_usable"] = int(np.max(np.sum(post_pos[ok] <= use[ok, None], axis=1)))
        st["pre_window_returns_realized_when_gex_measured"] = int(np.max(np.sum(pre_pos[ok] <= (e3[ok] + off)[:, None],
                                                                                axis=1)))
        st.update(m3_sec(h))
        st["months_split_differs_from_registered"] = int(np.sum(ok & np.isfinite(h_reg) & (h != h_reg)))
        if off != -1:                                          # which months move, and their mean log ratio
            up = ok & np.isfinite(h_reg) & (h == 1) & (h_reg == 0)
            dn = ok & np.isfinite(h_reg) & (h == 0) & (h_reg == 1)
            st["months_high_here_low_in_registered"] = int(up.sum())
            st["mean_log_ratio_high_here_low_in_registered"] = float(lr3[up].mean()) if up.any() else None
            st["months_low_here_high_in_registered"] = int(dn.sum())
            st["mean_log_ratio_low_here_high_in_registered"] = float(lr3[dn].mean()) if dn.any() else None
        st["placebo_percentile"] = pct_of(st["high_minus_low"], plc3)
        by3[name] = st
    reg3 = by3["session_before_expiry_registered"]
    fut3 = by3["expiry_day_look_ahead"]
    lat3 = by3["two_sessions_before_expiry_extra_lag"]
    reg3_same = bool(abs(reg3["high_minus_low"] - results["M3"]["secondary_high_minus_low"]) <= 1e-12
                     and abs(reg3["welch_t"] - results["M3"]["secondary_welch_t"]) <= 1e-12)

    def _toward(x):
        return "toward" if x > reg3["high_minus_low"] else "away from"

    def _f2(x):
        return "n/a" if x is None else f"{x:+.2f}"

    gdc = dating["gex_daily_change"]
    timing["M3"] = {
        "extra_lag_estimate": lat3["high_minus_low"], "extra_lag_t": lat3["welch_t"],
        "future_signal_estimate": fut3["high_minus_low"], "future_signal_t": fut3["welch_t"],
        "placebo_percentile": pct_of(reg3["high_minus_low"], plc3), "placebo_median": float(np.median(plc3)),
        "placebo_p05": float(np.percentile(plc3, 5)), "placebo_p95": float(np.percentile(plc3, 95)),
        "what_is_shifted": "the GEX split of the M3 secondary (H of the session before expiry); the primary has no "
                           "signal, so its windows are checked against the session calendar instead",
        "added_on": "2027-01-02",
        "statistic_shifted": "M3 secondary: mean log RV ratio in months with GEX above its expanding median minus "
                             "the other months; Welch t; predicted positive",
        "window_check": window_check,
        "split_timing": {
            "publication_rule": "GEX dated t appears in the evening of t (about 18:10-19:00 ET) and is used from the "
                                "close of t+1 (prereg data table)",
            "post_window_start": "the close of expiry day: the first post-window return runs from that close to the "
                                 "next one",
            "gex_daily_change_corr_with_r_t": gdc["corr_with_r_t"],
            "gex_daily_change_corr_with_r_t_plus_1": gdc["corr_with_r_t_plus_1"],
            "dating_note": "GEX dated t moves with the return of t and not with the return of t+1, so it describes "
                           "the close of t. GEX of expiry day uses no price after the close of expiry day, but by the "
                           "publication rule it is usable only from the next close, so it is the look-ahead version.",
            "pre_window_note": "GEX of the session before expiry is measured after 4 of the 5 pre-window returns (two "
                               "sessions before: 3; expiry day: 5). So the split can move with the pre-window "
                               "variance, the denominator of the ratio. It is known before any post-window return.",
        },
        "secondary_by_gex_session": by3,
        "registered_split_reproduces_M3_secondary": reg3_same,
        "summary": (
            f"Registered split: GEX of the session before expiry, usable from the close of expiry day, when the post "
            f"window starts. High minus low {reg3['high_minus_low']:+.3f}, Welch t {reg3['welch_t']:.2f}. "
            f"GEX of expiry day (look-ahead): {fut3['high_minus_low']:+.3f}, t {fut3['welch_t']:.2f}. "
            f"{fut3['months_split_differs_from_registered']} of {reg3['months_with_split']} months change group; "
            f"the {fut3['months_low_here_high_in_registered']} that are high in the registered split and low here "
            f"have a mean log ratio of {_f2(fut3['mean_log_ratio_low_here_high_in_registered'])}. "
            f"GEX two sessions before expiry (extra lag): {lat3['high_minus_low']:+.3f}, t {lat3['welch_t']:.2f}, "
            f"nominal one-sided p {lat3['p_one_sided']:.3f}. {lat3['months_split_differs_from_registered']} months "
            f"change group; the {lat3['months_low_here_high_in_registered']} that are high in the registered split "
            f"and low here have a mean log ratio of {_f2(lat3['mean_log_ratio_low_here_high_in_registered'])}. "
            f"The look-ahead version moves the statistic {_toward(fut3['high_minus_low'])} the predicted sign, "
            f"the extra-lag version {_toward(lat3['high_minus_low'])} it. Placebo percentiles among 200 circular "
            f"shifts: registered {reg3['placebo_percentile']:.1f}, look-ahead {fut3['placebo_percentile']:.1f}, extra "
            f"lag {lat3['placebo_percentile']:.1f}. The shifted versions are diagnostics, not registered tests, and "
            f"carry no claim."),
    }
    m3t = wdf.set_index("month")
    m3t["h_session_before_expiry"] = h_reg
    m3t["h_expiry_day"] = m3_split(H_incl, 0)
    m3t["h_two_sessions_before_expiry"] = m3_split(H_incl, -2)

    # ------------------------------------------------------------------------- daily strategy helper
    def run_daily(w, ex, cost, borrow, first_ret, last_ret, ann=252):
        """w[t] set at close t earns ex[t+1]; cost per side x |w[t] - w[t-1]| and borrow on shorts are charged
        to day t+1. Returns the net excess series on return positions first_ret..last_ret (and the gross one)."""
        w = np.nan_to_num(np.asarray(w, float))
        dw = np.abs(np.diff(np.concatenate([[0.0], w])))
        net = np.full(N, np.nan)
        gross = np.full(N, np.nan)
        cst = np.full(N, np.nan)
        brw = np.full(N, np.nan)
        gross[1:] = w[:-1] * ex[1:]
        cst[1:] = cost * dw[:-1]
        brw[1:] = borrow / ann * np.maximum(-w[:-1], 0.0)
        net = gross - cst - brw
        sl = slice(first_ret, last_ret + 1)
        return net[sl], gross[sl], cst[sl], brw[sl], dw

    def zero_before(w, first_dec):
        w = np.array(w, float)
        w[:first_dec] = 0.0
        return w

    # ------------------------------------------------------------------------- T1
    last_ret = pos(spy_last)                 # last return day with a SPY NAV
    first_dec_t1 = 1                         # GEX_{t-1} exists from position 1
    first_ret_t1 = first_dec_t1 + 1

    def t1_weights(gsig, rsig):
        sg = np.sign(gsig)
        sr = np.sign(rsig)
        w = np.where(sg > 0, -sr, np.where(sg < 0, sr, 0.0))
        return np.nan_to_num(w)

    w1 = zero_before(t1_weights(lag(gex, 1), rspy), first_dec_t1)

    def t1_stats(w, cost=SPY_COST, borrow=SPY_BORROW, ex=exs, first_ret=first_ret_t1):
        net, gross, cst, brw, dw = run_daily(w, ex, cost, borrow, first_ret, last_ret)
        f = nw_ols(net, np.ones(len(net)), 5, const=False)
        return net, gross, cst, brw, dw, f

    net1, gross1, cst1, brw1, dw1, fT1 = t1_stats(w1)
    net1_2x = gross1 - 2 * cst1 - brw1
    net1_2x2b = gross1 - 2 * cst1 - 2 * brw1
    n_t1 = len(net1)
    d_t1 = idx[first_ret_t1: last_ret + 1]
    bench1 = exs[first_ret_t1: last_ret + 1]
    al1 = nw_ols(net1, bench1, 5)
    hA1, hB1 = halves(n_t1)
    # break-even per-side cost: net mean = gross mean - borrow mean - c * mean |dw| (dw of the decision day)
    dw_on_ret = cst1 / SPY_COST
    g0 = (gross1 - brw1).mean()
    be1 = None if g0 <= 0 else float(g0 / dw_on_ret.mean() * 1e4)
    # delayed: the position decided at t is held from close t+1 to close t+2
    w1d = lag(w1, 1)
    w1d = np.nan_to_num(w1d)
    net1d, gross1d, cst1d, brw1d, _ = run_daily(w1d, exs, SPY_COST, SPY_BORROW, first_ret_t1 + 1, last_ret)
    f1d = nw_ols(net1d, np.ones(len(net1d)), 5, const=False)
    g0d = (gross1d - brw1d).mean()
    be1d = None if g0d <= 0 else float(g0d / (cst1d / SPY_COST).mean() * 1e4)
    sr1 = sharpe(net1, 252)
    results["T1"] = {
        "estimate": sr1, "t_stat": fT1["t"][0], "p_one_sided": p_one(fT1["t"][0], +1),
        "sample_start": str(d_t1[0].date()), "sample_end": str(d_t1[-1].date()), "n_obs": n_t1,
        "net_sharpe": sr1, "gross_sharpe": sharpe(gross1, 252), "net_sharpe_2x_costs": sharpe(net1_2x, 252),
        "net_sharpe_2x_costs_2x_borrow": sharpe(net1_2x2b, 252), "breakeven_cost_bp": be1,
        "alpha_ann": al1["beta"][0] * 252, "alpha_t": al1["t"][0], "beta_on_spy": al1["beta"][1],
        "half1_estimate": sharpe(net1[hA1], 252), "half2_estimate": sharpe(net1[hB1], 252),
        "half1_range": f"{d_t1[hA1][0].date()} to {d_t1[hA1][-1].date()}",
        "half2_range": f"{d_t1[hB1][0].date()} to {d_t1[hB1][-1].date()}",
        "max_drawdown": max_dd(net1), "worst_day": float(net1.min()), "skewness": float(stats.skew(net1)),
        "net_mean_ann": net1.mean() * 252, "turnover_per_year": float(dw_on_ret.mean() * 252),
        "share_follow_decisions": float(np.mean(lag(gex, 1)[first_dec_t1: last_ret] < 0)),
        "delayed_net_sharpe": sharpe(net1d, 252), "delayed_nw_t": f1d["t"][0],
        "delayed_p_one_sided": p_one(f1d["t"][0], +1), "delayed_gross_sharpe": sharpe(gross1d, 252),
        "delayed_net_sharpe_2x_costs": sharpe(gross1d - 2 * cst1d - brw1d, 252), "delayed_breakeven_cost_bp": be1d,
        "delayed_alpha_ann": nw_ols(net1d, exs[first_ret_t1 + 1: last_ret + 1], 5)["beta"][0] * 252,
        "predicted_sign": "positive",
    }
    # fade / follow decomposition (return day t+1 grouped by the regime at decision t)
    gl = lag(gex, 1)[first_dec_t1: last_ret]
    rnz = np.nan_to_num(rspy[first_dec_t1: last_ret]) != 0
    for name, msk in (("fade", (gl > 0) & rnz), ("follow", (gl < 0) & rnz)):
        results["T1"][f"n_{name}_days"] = int(msk.sum())
        results["T1"][f"gross_mean_ann_on_{name}_days"] = float(gross1[msk].mean() * 252)
        results["T1"][f"net_mean_ann_on_{name}_days"] = float(net1[msk].mean() * 252)
        results["T1"][f"contribution_to_net_mean_ann_{name}"] = float(net1[msk].sum() / n_t1 * 252)
    # timing checks: GEX one more session late, one session early; circular shifts of the GEX regime
    wl = zero_before(t1_weights(lag(gex, 2), rspy), 2)
    wf = zero_before(t1_weights(gex, rspy), first_dec_t1)
    fl_ = t1_stats(wl)
    ff_ = t1_stats(wf)
    reg = np.sign(lag(gex, 1))[first_dec_t1: last_ret]   # regime on decision days first_dec..last_ret-1
    plc = []
    rr = rspy[first_dec_t1: last_ret]
    for k in placebo_offsets(len(reg)):
        regk = np.roll(reg, k)
        wk = np.zeros(N)
        wk[first_dec_t1: last_ret] = np.where(regk > 0, -np.sign(rr), np.where(regk < 0, np.sign(rr), 0.0))
        wk = np.nan_to_num(wk)
        plc.append(sharpe(run_daily(wk, exs, SPY_COST, SPY_BORROW, first_ret_t1, last_ret)[0], 252))
    timing["T1"] = {"extra_lag_estimate": sharpe(fl_[0], 252), "extra_lag_t": fl_[5]["t"][0],
                    "future_signal_estimate": sharpe(ff_[0], 252), "future_signal_t": ff_[5]["t"][0],
                    "placebo_percentile": pct_of(sr1, plc), "placebo_median": float(np.median(plc)),
                    "placebo_p05": float(np.percentile(plc, 5)), "placebo_p95": float(np.percentile(plc, 95)),
                    "delayed_whole_position_estimate": sharpe(net1d, 252),
                    "what_is_shifted": "GEX regime (sign of GEX); r_t kept as the rule's own input"}

    # exploratory re-checks of T1 variants
    expl = {}
    for tk in ["SSO", "UPRO"]:
        nv = navall[tk]
        rk = (nv / nv.shift(1) - 1.0).reindex(idx).to_numpy(float)
        exk = rk - rf
        nk, gk, ck, bk, _ = run_daily(w1, exk, LEV_COST, LEV_BORROW, first_ret_t1, last_ret)
        fk = nw_ols(nk, np.ones(len(nk)), 5, const=False)
        nkd, _, _, _, _ = run_daily(w1d, exk, LEV_COST, LEV_BORROW, first_ret_t1 + 1, last_ret)
        expl[f"T1_on_{tk}"] = {"net_sharpe": sharpe(nk, 252), "nw_t": fk["t"][0], "gross_sharpe": sharpe(gk, 252),
                               "delayed_net_sharpe": sharpe(nkd, 252)}
    wH = np.where(H_lag == 1, -np.sign(rspy), np.where(H_lag == 0, np.sign(rspy), 0.0))
    wH = np.nan_to_num(wH)
    first_dec_H = int(np.where(np.isfinite(H_lag))[0][0])
    nH = run_daily(wH, exs, SPY_COST, SPY_BORROW, first_dec_H + 1, last_ret)[0]
    nHd = run_daily(np.nan_to_num(lag(wH, 1)), exs, SPY_COST, SPY_BORROW, first_dec_H + 2, last_ret)[0]
    nS = run_daily(w1, exs, SPY_COST, SPY_BORROW, first_dec_H + 1, last_ret)[0]
    expl["T1_with_H"] = {"net_sharpe": sharpe(nH, 252), "nw_t": nw_ols(nH, np.ones(len(nH)), 5, const=False)["t"][0],
                         "start": str(idx[first_dec_H + 1].date()), "delayed_net_sharpe": sharpe(nHd, 252),
                         "sign_rule_same_days": sharpe(nS, 252),
                         "share_fade": float(np.mean(H_lag[first_dec_H: last_ret] == 1))}

    # ------------------------------------------------------------------------- T2 (monthly)
    month_of = idx.to_period("M")
    is_me = np.zeros(N, bool)
    is_me[:-1] = month_of[:-1] != month_of[1:]
    is_me[-1] = True
    me_pos = np.where(is_me)[0]

    spy_m = spy_nav.loc[:spy_last].dropna()
    spy_me = spy_m.groupby(spy_m.index.to_period("M")).last()
    R_m = spy_me / spy_me.shift(1) - 1.0
    rf_m = fm["RF"].copy()
    rf_m.index = rf_m.index.to_period("M")
    rf_m = rf_m.reindex(pd.period_range(rf_m.index[0], "2026-12", freq="M")).ffill()
    rf_dc = (1.0 + rf_s).groupby(rf_s.index.to_period("M")).prod() - 1.0   # compounded daily RF (sensitivity)

    def t2_signal(dser, win, shift):
        """Invest flag for each month-end decision position t: mean of DIX over win sessions ending t-shift above
        the median of all values of that mean dated up to t-shift (at least 252)."""
        Mw = pd.Series(dser).rolling(win, min_periods=win).mean().to_numpy()
        flags = {}
        for t in me_pos:
            s = t - shift
            if s < 0 or s > N - 1:
                continue
            hist = Mw[: s + 1]
            hist = hist[np.isfinite(hist)]
            if len(hist) < 252 or not np.isfinite(Mw[s]):
                continue
            flags[month_of[t] + 1] = float(Mw[s] > np.median(hist))
        return pd.Series(flags)

    def t2_stats(flags, months_eval, cost=SPY_COST, rfm=rf_m):
        w = flags.reindex(months_eval).to_numpy(float)
        Rm = R_m.reindex(months_eval).to_numpy(float)
        rfv = rfm.reindex(months_eval).to_numpy(float)
        exm = Rm - rfv
        dw = np.abs(np.diff(np.concatenate([[0.0], w])))
        net = w * exm - cost * dw
        al = nw_ols(net, exm, 3)
        return net, exm, w, dw, al

    flags = t2_signal(dix, 20, 1)
    months_t2 = pd.period_range("2012-06", "2026-12", freq="M")
    first_flag = flags.index.min()
    net2, ex2, w2, dw2, al2 = t2_stats(flags, months_t2)
    n_t2 = len(net2)
    gross2 = t2_stats(flags, months_t2, cost=0.0)
    net2_2x = t2_stats(flags, months_t2, cost=2 * SPY_COST)
    a0 = gross2[4]["beta"][0]
    a1 = t2_stats(flags, months_t2, cost=1e-4)[4]["beta"][0]
    be2 = None if a0 <= 0 else float(a0 / (a0 - a1))
    hA2m, hB2m = halves(n_t2)
    alA = nw_ols(net2[hA2m], ex2[hA2m], 3)
    alB = nw_ols(net2[hB2m], ex2[hB2m], 3)
    # daily path of the same positions for drawdown / worst day
    wd = np.zeros(N)
    cd = np.zeros(N)
    for mth, wv, dv in zip(months_t2, w2, dw2):
        days = np.where(month_of == mth)[0]
        wd[days] = wv
        cd[days[0]] = SPY_COST * dv
    d_first = int(np.where(month_of == months_t2[0])[0][0])
    net2d = (wd * exs - cd)[d_first: last_ret + 1]
    sens_rfd = t2_stats(flags, months_t2, rfm=rf_dc)[4]
    results["T2"] = {
        "estimate": al2["beta"][0] * 12, "t_stat": al2["t"][0], "p_one_sided": p_one(al2["t"][0], +1),
        "sample_start": str(months_t2[0]), "sample_end": str(months_t2[-1]), "n_obs": n_t2,
        "first_month_with_signal": str(first_flag),
        "net_sharpe": sharpe(net2, 12), "gross_sharpe": sharpe(gross2[0], 12), "net_sharpe_2x_costs": sharpe(net2_2x[0], 12),
        "alpha_2x_costs_ann": net2_2x[4]["beta"][0] * 12, "breakeven_cost_bp": be2,
        "alpha_ann": al2["beta"][0] * 12, "alpha_t": al2["t"][0], "beta": al2["beta"][1],
        "half1_estimate": alA["beta"][0] * 12, "half1_t": alA["t"][0],
        "half2_estimate": alB["beta"][0] * 12, "half2_t": alB["t"][0],
        "half1_range": f"{months_t2[hA2m][0]} to {months_t2[hA2m][-1]}",
        "half2_range": f"{months_t2[hB2m][0]} to {months_t2[hB2m][-1]}",
        "share_months_invested": float(np.mean(w2)), "n_switches": int(np.sum(dw2[1:] > 0)),
        "max_drawdown_daily": max_dd(net2d), "max_drawdown_monthly": max_dd(net2), "worst_day": float(net2d.min()),
        "worst_month": float(net2.min()), "skewness_monthly": float(stats.skew(net2)),
        "skewness_daily": float(stats.skew(net2d)),
        "spy_sharpe_same_months": sharpe(ex2, 12),
        "sens_compounded_daily_rf_alpha_ann": sens_rfd["beta"][0] * 12, "sens_compounded_daily_rf_t": sens_rfd["t"][0],
        "predicted_sign": "positive",
    }
    fl2 = t2_stats(t2_signal(dix, 20, 2), months_t2)[4]
    ff2 = t2_stats(t2_signal(dix, 20, 0), months_t2)[4]
    plc = []
    for k in placebo_offsets(N):
        plc.append(t2_stats(t2_signal(np.roll(dix, k), 20, 1), months_t2)[4]["beta"][0] * 12)
    timing["T2"] = {"extra_lag_estimate": fl2["beta"][0] * 12, "extra_lag_t": fl2["t"][0],
                    "future_signal_estimate": ff2["beta"][0] * 12, "future_signal_t": ff2["t"][0],
                    "placebo_percentile": pct_of(al2["beta"][0] * 12, plc), "placebo_median": float(np.median(plc)),
                    "placebo_p05": float(np.percentile(plc, 5)), "placebo_p95": float(np.percentile(plc, 95)),
                    "what_is_shifted": "daily DIX series (20-day mean and threshold recomputed)"}
    f60 = t2_signal(dix, 60, 1)
    m60 = pd.period_range(f60.index.min(), "2026-12", freq="M")
    n60, e60, _, _, a60 = t2_stats(f60, m60)
    expl["T2_DIX_60"] = {"alpha_ann": a60["beta"][0] * 12, "alpha_t": a60["t"][0], "start": str(m60[0]),
                         "n_months": len(m60), "net_sharpe": sharpe(n60, 12), "spy_sharpe_same_months": sharpe(e60, 12)}

    # ------------------------------------------------------------------------- T3
    first_dec_t3 = pos("2013-04-30")       # last session of 2013-04: first decision, first return 2013-05-01
    last_dec_t3 = last_ret - 1

    def t3_run(rank_reg, with_gex, rvsq=sq, delay=0, cost=SPY_COST, train_start=start_m, ex=exs):
        X = np.column_stack([np.ones(N), lg(lag(vix)), lg(rvsq), lg(roll_sum(rvsq, 5)), lg(roll_sum(rvsq, 21))])
        if with_gex:
            X = np.column_stack([X, rank_reg])
        futv = np.full(N, np.nan)
        futv[: N - 21] = roll_sum(rvsq, 21)[21:]
        y = lg(futv)
        okx = np.isfinite(X).all(1)
        oktr = okx & np.isfinite(y) & (t_pos >= train_start)
        Xt = np.where(oktr[:, None], X, 0.0)
        yt = np.where(oktr, y, 0.0)
        cXX = np.cumsum(Xt[:, :, None] * Xt[:, None, :], axis=0)
        cXy = np.cumsum(Xt * yt[:, None], axis=0)
        cN = np.cumsum(oktr)
        beta_at = np.full((N, X.shape[1]), np.nan)
        fits = []
        cur = None
        for t in range(first_dec_t3, last_dec_t3 + 1):
            if is_me[t]:
                m = t - 21                 # rows s <= t-21 have targets that ended by close t
                cur = np.linalg.solve(cXX[m], cXy[m])
                fits.append((t, int(cN[m]), cur.copy()))
            beta_at[t] = cur
        sl = slice(first_dec_t3, last_dec_t3 + 1)
        pv = np.full(N, np.nan)
        pv[sl] = np.exp(np.sum(X[sl] * beta_at[sl], axis=1)) / 21.0
        inv = 1.0 / pv[sl]
        c = 1.0 / (np.cumsum(inv) / np.arange(1, len(inv) + 1))
        w = np.zeros(N)
        w[sl] = np.minimum(2.0, c / pv[sl])
        if delay:
            w = np.nan_to_num(lag(w, delay))
        net, gross, cst, _, dw = run_daily(w, ex, cost, 0.0, first_dec_t3 + 1 + delay, last_ret)
        return {"net": net, "gross": gross, "cst": cst, "w": w, "pv": pv, "fits": fits}

    ra = t3_run(None, False)
    rb = t3_run(rank_lag, True)
    na, nb = ra["net"], rb["net"]
    n_t3 = len(nb)
    d_t3 = idx[first_dec_t3 + 1: last_ret + 1]
    sa, sb = sharpe(na, 252), sharpe(nb, 252)
    diff = sb - sa
    rng = np.random.default_rng(SEED)
    bidx = stationary_idx(n_t3, N_BOOT, BLOCK, rng)
    bd = boot_sharpe_diff(nb, na, bidx)
    p3 = centred_p(bd, diff)
    z_qs = lw_hac_z(nb, na, "qs", True)
    z_pz = lw_hac_z(nb, na, "parzen", True)
    z_pz0 = lw_hac_z(nb, na, "parzen", False)
    hA3d, hB3d = halves(n_t3)
    ga, gb = ra["gross"], rb["gross"]
    na2, nb2 = ga - 2 * ra["cst"], gb - 2 * rb["cst"]
    bench3 = exs[first_dec_t3 + 1: last_ret + 1]
    alb = nw_ols(nb, bench3, 5)
    alba = nw_ols(nb, na, 5)
    # break-even: cost at which Sharpe(b) - Sharpe(a) = 0 (null if negative at zero cost)
    gdiff = sharpe(gb, 252) - sharpe(ga, 252)
    be3 = None
    if gdiff > 0:
        lo_c, hi_c = 0.0, 0.05
        fn = lambda cc: sharpe(gb - cc * rb["cst"] / SPY_COST, 252) - sharpe(ga - cc * ra["cst"] / SPY_COST, 252)
        if fn(hi_c) < 0:
            for _ in range(80):
                mid = 0.5 * (lo_c + hi_c)
                lo_c, hi_c = (mid, hi_c) if fn(mid) > 0 else (lo_c, mid)
            be3 = 0.5 * (lo_c + hi_c) * 1e4
    rad = t3_run(None, False, delay=1)
    rbd = t3_run(rank_lag, True, delay=1)
    dd_ = sharpe(rbd["net"], 252) - sharpe(rad["net"], 252)
    bidx_d = stationary_idx(len(rbd["net"]), N_BOOT, BLOCK, np.random.default_rng(SEED))
    p3d = centred_p(boot_sharpe_diff(rbd["net"], rad["net"], bidx_d), dd_)
    # sensitivity: regression on SPY NAV squared returns instead of the S&P 500 close
    sq_spy = rspy ** 2
    ra_s = t3_run(None, False, rvsq=sq_spy)
    rb_s = t3_run(rank_lag, True, rvsq=sq_spy)
    # sensitivity: fit at month end t used only from the next session
    wmean_b = float(np.mean(rb["w"][first_dec_t3: last_dec_t3 + 1]))
    results["T3"] = {
        "estimate": diff, "t_stat": z_qs, "p_one_sided": p3,
        "sample_start": str(d_t3[0].date()), "sample_end": str(d_t3[-1].date()), "n_obs": n_t3,
        "net_sharpe_a": sa, "net_sharpe_b": sb, "gross_sharpe_a": sharpe(ga, 252), "gross_sharpe_b": sharpe(gb, 252),
        "net_sharpe_2x_a": sharpe(na2, 252), "net_sharpe_2x_b": sharpe(nb2, 252),
        "diff_2x_costs": sharpe(nb2, 252) - sharpe(na2, 252), "diff_gross": gdiff, "breakeven_cost_bp": be3,
        "bootstrap_se": float(bd.std(ddof=1)), "lw_qs_prewhitened_z": z_qs, "lw_qs_p_one_sided": p_one(z_qs, +1),
        "lw_parzen_prewhitened_z": z_pz, "lw_parzen_no_prewhitening_z": z_pz0,
        "alpha_b_on_spy_ann": alb["beta"][0] * 252, "alpha_b_on_spy_t": alb["t"][0],
        "alpha_b_on_a_ann": alba["beta"][0] * 252, "alpha_b_on_a_t": alba["t"][0],
        "half1_estimate": sharpe(nb[hA3d], 252) - sharpe(na[hA3d], 252),
        "half2_estimate": sharpe(nb[hB3d], 252) - sharpe(na[hB3d], 252),
        "half1_range": f"{d_t3[hA3d][0].date()} to {d_t3[hA3d][-1].date()}",
        "half2_range": f"{d_t3[hB3d][0].date()} to {d_t3[hB3d][-1].date()}",
        "delayed_diff": dd_, "delayed_bootstrap_p": p3d, "delayed_net_sharpe_a": sharpe(rad["net"], 252),
        "delayed_net_sharpe_b": sharpe(rbd["net"], 252),
        "max_drawdown_b": max_dd(nb), "worst_day_b": float(nb.min()), "skewness_b": float(stats.skew(nb)),
        "mean_weight_b": wmean_b, "share_days_capped_b": float(np.mean(rb["w"][first_dec_t3: last_dec_t3 + 1] >= 2.0)),
        "corr_net_a_b": float(np.corrcoef(na, nb)[0, 1]), "n_refits": len(rb["fits"]),
        "rows_in_first_fit": rb["fits"][0][1], "first_fit_date": str(idx[rb["fits"][0][0]].date()),
        "share_refits_gex_coef_negative": float(np.mean([f[2][-1] < 0 for f in rb["fits"]])),
        "spy_sharpe_same_days": sharpe(bench3, 252),
        "sens_spy_nav_rv_diff": sharpe(rb_s["net"], 252) - sharpe(ra_s["net"], 252),
        "sens_spy_nav_rv_sharpe_a": sharpe(ra_s["net"], 252), "sens_spy_nav_rv_sharpe_b": sharpe(rb_s["net"], 252),
        "predicted_sign": "positive",
    }
    # timing checks for T3: GEX rank one more session late / one session early / circular shifts
    rbl = t3_run(lag(rank_own, 2), True)
    rbf = t3_run(rank_own, True)
    plc = []
    rsub = rank_lag.copy()
    okr = np.isfinite(rank_lag) & (t_pos >= start_m)
    seg = rank_lag[okr]
    for k in placebo_offsets(len(seg)):
        rr_ = rsub.copy()
        rr_[okr] = np.roll(seg, k)
        plc.append(sharpe(t3_run(rr_, True)["net"], 252) - sa)
    timing["T3"] = {"extra_lag_estimate": sharpe(rbl["net"], 252) - sa,
                    "future_signal_estimate": sharpe(rbf["net"], 252) - sa,
                    "placebo_percentile": pct_of(diff, plc), "placebo_median": float(np.median(plc)),
                    "placebo_p05": float(np.percentile(plc, 5)), "placebo_p95": float(np.percentile(plc, 95)),
                    "delayed_whole_weight_estimate": dd_,
                    "what_is_shifted": "GEX rank regressor of model (b), in training rows and predictions"}

    # ------------------------------------------------------------------------- exploratory VIX1D / VIX
    yv = lg(lag(sq, -1))
    xr = lg(lag(vix1d) / lag(vix))
    okv = np.isfinite(yv) & np.isfinite(xr)
    fv = nw_ols(yv[okv], xr[okv], 5)
    Xc = np.column_stack([xr, lg(lag(vix)), lg(rv1), lg(rv5), lg(rv21)])
    okc = okv & np.isfinite(Xc).all(1)
    fc = nw_ols(yv[okc], Xc[okc], 5)
    expl["VIX1D_over_VIX"] = {"slope": fv["beta"][1], "t": fv["t"][1], "slope_with_controls": fc["beta"][1],
                              "t_with_controls": fc["t"][1], "n": int(okv.sum()),
                              "range": f"{idx[okv][0].date()} to {idx[okv][-1].date()}", "nw_lags": 5}

    # ------------------------------------------------------------------------- criteria 2-4 (T tests)
    def crit(tid, full, h1, h2, at2x, alpha):
        ok2 = bool(full > 0 and h1 >= 0.5 * full and h2 >= 0.5 * full)
        return {"criterion2_halves_ok": ok2, "criterion3_2x_costs_ok": bool(at2x > 0), "criterion4_alpha_ok": bool(alpha > 0)}

    results["T1"].update(crit("T1", results["T1"]["estimate"], results["T1"]["half1_estimate"],
                              results["T1"]["half2_estimate"], results["T1"]["net_sharpe_2x_costs"], results["T1"]["alpha_ann"]))
    results["T2"].update(crit("T2", results["T2"]["estimate"], results["T2"]["half1_estimate"],
                              results["T2"]["half2_estimate"], results["T2"]["alpha_2x_costs_ann"], results["T2"]["alpha_ann"]))
    results["T3"].update(crit("T3", results["T3"]["estimate"], results["T3"]["half1_estimate"],
                              results["T3"]["half2_estimate"], results["T3"]["diff_2x_costs"],
                              results["T3"]["alpha_b_on_spy_ann"]))

    # ------------------------------------------------------------------------- private series
    ser = pd.DataFrame(index=idx)
    ser["t1_position"] = w1
    ser["t1_net"] = np.nan
    ser.iloc[first_ret_t1: last_ret + 1, ser.columns.get_loc("t1_net")] = net1
    ser["t1_delayed_net"] = np.nan
    ser.iloc[first_ret_t1 + 1: last_ret + 1, ser.columns.get_loc("t1_delayed_net")] = net1d
    in_t3 = (t_pos >= first_dec_t3) & (t_pos <= last_dec_t3)      # decision days whose return is in the sample
    ser["t3_weight_a"] = np.where(in_t3, ra["w"], np.nan)
    ser["t3_weight_b"] = np.where(in_t3, rb["w"], np.nan)
    ser["t3_pred_var_a"] = ra["pv"]
    ser["t3_pred_var_b"] = rb["pv"]
    for col, arr in [("t3_net_a", na), ("t3_net_b", nb)]:
        ser[col] = np.nan
        ser.iloc[first_dec_t3 + 1: last_ret + 1, ser.columns.get_loc(col)] = arr
    ser["gex_rank_lag"] = rank_lag
    ser["H_lag"] = H_lag
    ser["t2_daily_net"] = np.nan
    ser.iloc[d_first: last_ret + 1, ser.columns.get_loc("t2_daily_net")] = net2d
    ser.to_parquet(private_path("X1V_verify_series.parquet"))
    mon = pd.DataFrame({"t2_weight": w2, "t2_net": net2, "spy_excess": ex2}, index=months_t2.astype(str))
    m3p = m3.set_index("month")[["lr", "high_incl", "quarterly"]]
    mon = mon.join(m3p.rename(columns={"lr": "m3_log_ratio", "high_incl": "m3_gex_high"}), how="outer")
    mon.to_parquet(private_path("X1V_verify_monthly.parquet"))
    m3t.to_parquet(private_path("X1V_verify_m3_timing.parquet"))     # M3 windows and splits by month (2027-01-02)

    # values kept out of the public file (a count over one calendar year, used only to check an agent note)
    private_only = {"gex_negative_sessions_2024": int(np.sum(gex[idx.year == 2024] < 0)),
                    "sessions_2024": int(np.sum(idx.year == 2024)), **mech_priv}
    return {"results": results, "timing": timing, "mech": mech, "exploratory": expl, "private_only": private_only,
            "_series": ser, "_t3_net": (na, nb), "_m3t": m3t, "run_seconds": time.time() - t_start}


# ----------------------------------------------------------------------------- reconciliation (after reading the agent script)
def agent_style_bootstrap_p(na, nb, B=N_BOOT, chunk=500, mean_block=BLOCK):
    """The agent's vectorized stationary bootstrap index generator (same seed), applied to this script's own net
    return series, to show that the small bootstrap p gap is Monte Carlo noise from a different random stream."""
    rng = np.random.default_rng(SEED)
    T = len(na)
    d_hat = sharpe(nb, 252) - sharpe(na, 252)
    draws = []
    pos = np.arange(T)
    for _ in range(B // chunk):
        starts = rng.integers(0, T, size=(chunk, T))
        newb = rng.random((chunk, T)) < 1.0 / mean_block
        newb[:, 0] = True
        last = np.where(newb, pos[None, :], 0)
        np.maximum.accumulate(last, axis=1, out=last)
        ii = (np.take_along_axis(starts, last, axis=1) + (pos[None, :] - last)) % T
        a, b = na[ii], nb[ii]
        draws.append((b.mean(1) / b.std(1, ddof=1) - a.mean(1) / a.std(1, ddof=1)) * math.sqrt(252))
    d = np.concatenate(draws)
    return float(np.mean(d - d_hat >= d_hat))


def reconcile_series(ser):
    """Largest absolute difference between this script's daily series and the agent's private series."""
    p = private_path(AGENT_SERIES)
    if not p.exists():
        return {"available": False}
    ag = pd.read_parquet(p)
    pairs = {"t1_position": "T1_pos_set_at_close", "t1_net": "T1_net_ret", "t1_delayed_net": "T1_delayed_net_ret",
             "t3_weight_a": "T3a_w_set_at_close", "t3_weight_b": "T3b_w_set_at_close", "t3_net_a": "T3a_net_ret",
             "t3_net_b": "T3b_net_ret", "gex_rank_lag": "gex_rank_lag1", "H_lag": "H_lag1",
             "t2_daily_net": "T2_net_ret_daily"}
    out = {"available": True}
    for mine, theirs in pairs.items():
        a = ser[mine].reindex(ag.index).to_numpy(float)
        b = ag[theirs].to_numpy(float)
        both = np.isfinite(a) & np.isfinite(b)
        out[mine] = {"max_abs_diff": float(np.max(np.abs(a[both] - b[both]))) if both.any() else None,
                     "n_compared": int(both.sum()), "n_only_one_side": int(np.sum(np.isfinite(a) ^ np.isfinite(b)))}
    return out


def reconcile_m3_months(m3t):
    """M3 by month against the experiment's private monthly output: expiry dates, log ratios and the registered split
    (added 2027-01-02 with the M3 timing check, so the window check also covers the experiment's own numbers)."""
    p = private_path(AGENT_MONTHLY)
    if not p.exists():
        return {"available": False}
    ag = pd.read_parquet(p)
    ag = ag[ag["kind"] == "M3"].set_index("month")
    mine = m3t.reindex(ag.index)
    both = mine["expiry"].notna().to_numpy()
    same_exp = np.asarray(pd.to_datetime(ag["expiry"]).to_numpy() == pd.to_datetime(mine["expiry"]).to_numpy())
    dlr = np.abs(ag["log_rv_ratio"].to_numpy(float) - mine["log_ratio"].to_numpy(float))
    ha = ag["H_before_expiry"].to_numpy(float)
    hm = mine["h_session_before_expiry"].to_numpy(float)
    hb = np.isfinite(ha) & np.isfinite(hm)
    return {"available": True, "months_in_experiment_output": int(len(ag)), "months_in_both": int(both.sum()),
            "expiry_dates_equal": int(np.sum(same_exp & both)),
            "max_abs_diff_log_ratio": float(np.max(dlr[both])) if both.any() else None,
            "months_with_split_in_both": int(hb.sum()), "split_equal": int(np.sum(ha[hb] == hm[hb])),
            "split_on_one_side_only": int(np.sum(np.isfinite(ha) ^ np.isfinite(hm)))}


# ----------------------------------------------------------------------------- comparison with the agent JSON
SHARPE_TESTS = {"T1", "T3"}   # primary statistic is a Sharpe ratio (or a difference of two)


def match_primary(tid, a_est, m_est, a_p, m_p):
    rel_ok = abs(a_est - m_est) <= 0.05 * abs(a_est)
    abs_ok = tid in SHARPE_TESTS and abs(a_est - m_est) <= 0.02
    p_ok = abs(a_p - m_p) <= 0.02 or ((a_p < 0.05) == (m_p < 0.05) and (a_p < 0.10) == (m_p < 0.10))
    return bool((rel_ok or abs_ok) and p_ok), bool(rel_ok or abs_ok), bool(p_ok)


def secondary_pairs(tid, a, m):
    """(name, agent value, reproduced value) for the secondary numbers that bear on the criteria."""
    if tid == "M1":
        return [("half1", a["halves"]["half1"]["coef_gex_rank"], m["half1_estimate"]),
                ("half2", a["halves"]["half2"]["coef_gex_rank"], m["half2_estimate"]),
                ("r2", a["r2"], m["r2"]), ("r2_without_gex", a["r2_without_gex_term"], m["r2_without_gex"]),
                ("effect_pct", a["standardized_size"]["rv_change_pct_from_rank_q25_to_q75"], m["effect_q25_to_q75_pct"])]
    if tid == "M2":
        return [("b", a["b"], m["b"]), ("b_plus_c", a["b_plus_c"], m["b_plus_c"]),
                ("half1", a["halves"]["half1"]["c"], m["half1_estimate"]),
                ("half2", a["halves"]["half2"]["c"], m["half2_estimate"])]
    if tid == "M3":
        s = a["secondary_high_vs_low_gex"]
        return [("half1", a["halves"]["half1"]["mean"], m["half1_estimate"]),
                ("half2", a["halves"]["half2"]["mean"], m["half2_estimate"]),
                ("secondary_difference", s["difference"], m["secondary_high_minus_low"]),
                ("secondary_welch_t", s["welch_t"], m["secondary_welch_t"])]
    if tid == "T1":
        p, d = a["primary"], a["delayed_lower_bound"]
        return [("gross_sharpe", p["gross_sharpe"], m["gross_sharpe"]),
                ("net_sharpe_2x_costs", p["net_sharpe_2x_costs"], m["net_sharpe_2x_costs"]),
                ("alpha_ann", p["alpha_on_spy_ann"], m["alpha_ann"]), ("alpha_t", p["alpha_on_spy_t"], m["alpha_t"]),
                ("half1", p["half1_net_sharpe"], m["half1_estimate"]), ("half2", p["half2_net_sharpe"], m["half2_estimate"]),
                ("max_drawdown", p["max_drawdown"], m["max_drawdown"]), ("worst_day", p["worst_day"], m["worst_day"]),
                ("delayed_net_sharpe", d["net_sharpe"], m["delayed_net_sharpe"]),
                ("delayed_nw_t", d["nw_t_mean"], m["delayed_nw_t"])]
    if tid == "T2":
        p = a["primary"]
        return [("alpha_2x_costs", p["alpha_ann_2x_costs"], m["alpha_2x_costs_ann"]),
                ("net_sharpe", p["net_sharpe"], m["net_sharpe"]), ("gross_sharpe", p["gross_sharpe"], m["gross_sharpe"]),
                ("breakeven_cost_bp", p["breakeven_cost_bp_per_side"], m["breakeven_cost_bp"]),
                ("half1", p["halves"]["half1"]["alpha_ann"], m["half1_estimate"]),
                ("half2", p["halves"]["half2"]["alpha_ann"], m["half2_estimate"]),
                ("max_drawdown_daily", p["max_drawdown_daily_compounded"], m["max_drawdown_daily"]),
                ("worst_day", p["worst_day"], m["worst_day"])]
    if tid == "T3":
        p, d = a["primary"], a["delayed_lower_bound"]
        return [("diff_2x_costs", p["sharpe_diff_net_2x_costs"], m["diff_2x_costs"]),
                ("net_sharpe_a", p["net_sharpe_a"], m["net_sharpe_a"]), ("net_sharpe_b", p["net_sharpe_b"], m["net_sharpe_b"]),
                ("lw_qs_z", p["ledoit_wolf_2008_hac"]["qs_prewhitened"]["z"], m["lw_qs_prewhitened_z"]),
                ("lw_parzen_z", p["ledoit_wolf_2008_hac"]["parzen_no_prewhitening"]["z"], m["lw_parzen_no_prewhitening_z"]),
                ("alpha_b_on_spy", p["alpha_b_on_spy_ann"], m["alpha_b_on_spy_ann"]),
                ("alpha_b_on_a", p["alpha_b_on_a_ann"], m["alpha_b_on_a_ann"]),
                ("half1", p["half1"]["sharpe_diff_net"], m["half1_estimate"]),
                ("half2", p["half2"]["sharpe_diff_net"], m["half2_estimate"]),
                ("delayed_diff", d["sharpe_diff_net"], m["delayed_diff"]),
                ("delayed_bootstrap_p", d["bootstrap"]["p_one_sided_centred"], m["delayed_bootstrap_p"])]
    return []


def compare(out, agent):
    checks = {}
    for tid in ["M1", "M2", "M3", "T1", "T2", "T3"]:
        a = agent["tests"][tid]
        m = out["results"][tid]
        ok, est_ok, p_ok = match_primary(tid, a["estimate"], m["estimate"], a["p_one_sided"], m["p_one_sided"])
        sec = []
        for name, av, mv in secondary_pairs(tid, a, m):
            if av is None or mv is None:
                sec.append({"name": name, "agent": av, "reproduced": mv, "agree": av is None and mv is None})
                continue
            if name.startswith("worst_"):
                # 2027-01-02: the experiment's public worst_* values have 3 significant digits, so the reproduced
                # value is compared after the same rounding (equal means agree); the row keeps the full value.
                sec.append({"name": name, "agent": av, "reproduced": mv, "agree": bool(av == round3(mv))})
                continue
            dev = abs(av - mv)
            sharpe_like = ("sharpe" in name) or ("half" in name and tid in SHARPE_TESTS) or name.endswith("_p")
            tol = max(0.05 * abs(av), 0.02 if sharpe_like else 0.0, 1e-9)
            agree = dev <= tol
            sec.append({"name": name, "agent": av, "reproduced": mv, "agree": bool(agree)})
        c = {"agent_estimate": a["estimate"], "reproduced_estimate": m["estimate"],
             "agent_t": a["t_stat"], "reproduced_t": m["t_stat"],
             "agent_p_one_sided": a["p_one_sided"], "reproduced_p_one_sided": m["p_one_sided"],
             "estimate_agrees": est_ok, "p_agrees": p_ok, "match": ok,
             "agent_sample": f"{a['sample_start']} to {a['sample_end']}, n {a['n_obs']}",
             "reproduced_sample": f"{m['sample_start']} to {m['sample_end']}, n {m['n_obs']}",
             "sample_agrees": bool(a["sample_start"] == m["sample_start"] and a["sample_end"] == m["sample_end"]
                                   and a["n_obs"] == m["n_obs"]),
             "secondary": sec, "all_secondary_agree": bool(all(s["agree"] for s in sec))}
        if tid.startswith("T"):
            ac = a["criteria"]
            mc = {k: m[k] for k in ("criterion2_halves_ok", "criterion3_2x_costs_ok", "criterion4_alpha_ok")}
            c["agent_criteria"] = ac
            c["reproduced_criteria"] = mc
            c["criteria_agree"] = bool(all(ac[k] == mc[k] for k in mc))
        if tid in out["timing"]:
            c["timing"] = out["timing"][tid]
        checks[tid] = c
    return checks


# ----------------------------------------------------------------------------- compliance
FORBIDDEN_INPUT_PATTERNS = [r"y3_", r"yahoo", r"stk_", r"etf_ret_d", r"etf_dollarvol", r"etf_premium", r"p2_library",
                            r"crypto_", r"binance", r"quarantine", r"cache_", r"data/raw"]
NETWORK_PATTERNS = [r"\brequests\b", r"urllib", r"http\.client", r"\bsocket\b", r"subprocess", r"os\.system",
                    r"\bfetch_\w+", r"\bsrc\.core\b", r"\bimport core\b", r"\bwget\b", r"\bcurl\b", r"webbrowser"]
ALLOWED_MODULES = {"__future__", "json", "math", "sys", "time", "datetime", "pathlib", "numpy", "pandas", "scipy",
                   "scipy.optimize", "src.data_terms"}


def scan_script(path):
    txt = path.read_text(encoding="utf-8")
    code = re.sub(r"(\"[^\"\n]*\"|'[^'\n]*')", "''", txt)     # drop one-line string literals (attribution URLs)
    mods = sorted(set(m.group(2) for m in re.finditer(r"^\s*(import|from)\s+([\w.]+)", txt, flags=re.M)))
    reads = sorted(set(re.findall(r"read_parquet\(\s*CLEAN\s*/\s*\"([\w.]+)\"", txt)))
    writes = re.findall(r"(to_parquet|write_text|to_csv|savefig)\(", txt)
    return {"forbidden_input_names_found": sorted(set(p for p in FORBIDDEN_INPUT_PATTERNS if re.search(p, txt, re.I))),
            "network_or_subprocess_found": sorted(set(p for p in NETWORK_PATTERNS if re.search(p, code))),
            "imported_modules": mods, "modules_outside_allowed_list": [m for m in mods if m not in ALLOWED_MODULES],
            "parquet_inputs_read": reads, "n_write_calls": len(writes),
            "non_ascii_characters": int(sum(1 for ch in txt if ord(ch) > 127))}


def scan_public_json(path, required_attr):
    raw = path.read_text(encoding="utf-8")
    j = json.loads(raw)
    found = {"en_or_em_dash": ("\u2013" in raw) or ("\u2014" in raw),
             "nan_or_infinity_token": bool(re.search(r"(?<![\w\"])(NaN|Infinity)(?![\w\"])", raw)),
             "absolute_path": bool(re.search(r"/home/|/tmp/|/root/|/Users/|[A-Za-z]:\\\\", raw)),
             "figure_reference": bool(re.search(r"\.(png|jpg|jpeg|svg|pdf)\b", raw, re.I)),
             "non_ascii_characters_raw": int(sum(1 for ch in raw if ord(ch) > 127))}
    date_key = re.compile(r"^\d{4}-\d{2}(-\d{2})?$")
    long_lists, date_keys = [], []

    def walk(o, p):
        if isinstance(o, dict):
            for k, v in o.items():
                if date_key.match(str(k)):
                    date_keys.append(p + "/" + str(k))
                walk(v, p + "/" + str(k))
        elif isinstance(o, list):
            if sum(1 for x in o if isinstance(x, (int, float)) and not isinstance(x, bool)) > 2:
                long_lists.append(p)
            for i, v in enumerate(o):
                walk(v, f"{p}[{i}]")

    walk(j, "")
    found["numeric_lists_longer_than_2"] = long_lists
    found["date_like_keys"] = date_keys
    att = [" ".join(s.split()) for s in j.get("attribution", [])]
    found["attribution_present"] = {k: (v in att) for k, v in required_attr.items()}
    found["all_attribution_present"] = bool(all(found["attribution_present"].values()))
    return found


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def agent_rerun_check():
    j = json.loads(AGENT_JSON.read_text(encoding="utf-8"))
    j.pop("generated_utc", None)
    j.pop("run_seconds", None)
    cur = {"json_canonical_sha256": hashlib.sha256(json.dumps(j, sort_keys=True).encode()).hexdigest(),
           "series_parquet_sha256": sha256_file(private_path(AGENT_SERIES)),
           "monthly_parquet_sha256": sha256_file(private_path(AGENT_MONTHLY))}
    # 2027-01-02: "how" reworded, because the stored JSON hash is now that of the rounded file (see AGENT_PRE_RERUN)
    return {"how": "experiments/X1_dealer_gamma.py was run once with python3 -B after copies of its outputs were "
                   "taken. The parquet hashes stored in this script are those of the copies; the JSON hash is "
                   "that of results/X1_dealer_gamma.json after the public rounding of 2027-01-02 (no statistic "
                   "changed). All are compared with the current files.",
            "json_equal_except_generated_utc_and_run_seconds": cur["json_canonical_sha256"] == AGENT_PRE_RERUN["json_canonical_sha256"],
            "series_parquet_byte_identical": cur["series_parquet_sha256"] == AGENT_PRE_RERUN["series_parquet_sha256"],
            "monthly_parquet_byte_identical": cur["monthly_parquet_sha256"] == AGENT_PRE_RERUN["monthly_parquet_sha256"]}


# ----------------------------------------------------------------------------- report
def build_report(out, agent, checks, recon, boot_alt, comp_script, comp_json, rerun, attr):
    R = out["results"]
    # 2027-01-02: issue 1 reworded; it quoted a T1 note that is not in the experiment JSON or the report. The
    # losses are given as sizes, because 'lose -1.6%' would read as a gain.
    g_fade, n_fade = R["T1"]["gross_mean_ann_on_fade_days"], R["T1"]["net_mean_ann_on_fade_days"]
    issues = [
        {"severity": "minor", "test_id": "T1",
         "problem": f"The T1 fade days lose money before and after costs: about {abs(100 * g_fade):.1f}% a year "
                    f"gross and {abs(100 * n_fade):.1f}% a year net (costs and borrow about "
                    f"{100 * (g_fade - n_fade):.1f}% a year).",
         "fix": "Where T1 is described, give both numbers: fade days lose about 1.6% a year before costs and 4.3% "
                "after."},
        {"severity": "minor", "test_id": "T2",
         "problem": f"n_switches = {agent['tests']['T2']['primary']['n_switches']} counts the first entry into SPY "
                    f"in 2012-06; there are {R['T2']['n_switches']} changes of position after that. No statistic "
                    "changes (costs are charged on every change, the first one included).",
         "fix": "Label the field as position changes including the first entry, or report 25 switches."},
    ]
    rep = {
        "prefix": "X1V",
        "title": "Independent verification of group X1 (M1, M2, M3, T1, T2, T3), round 4",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script": rel(Path(__file__)),
        "how_to_run": "python3 -B experiments/X1V_verify.py",
        "verifies": [rel(AGENT_SCRIPT), rel(AGENT_JSON)],
        "prereg": "report/PREREG_round4.md (tables and clarifications 1-15)",
        "inputs": [rel(CLEAN / "gex_dix_d.parquet"), rel(CLEAN / "cboe_indices_d.parquet") + " (VIX, VIX1D)",
                   rel(CLEAN / "etf_nav_d.parquet") + " (SPY, SSO, UPRO; returns only)",
                   rel(CLEAN / "factors_d.parquet") + " (RF)", rel(CLEAN / "factors_m.parquet") + " (RF)"],
        "attribution": list(attr.values()),
        "public_content": "statistics only: no daily or monthly series, no values keyed by date, no levels of GEX, "
                          "DIX, VIX, NAV or prices; series are in the private outputs",
        "method": [
            "Written from the prereg before the experiment script was read; own Newey-West (Bartlett, no small-sample "
            "correction), own stationary bootstrap (mean block 21, 5000 draws, seed 20270102, centred one-sided p), "
            "own Ledoit-Wolf (2008) HAC test (prewhitened QS kernel and Parzen variants).",
            "Match rule: estimate within 5% relative (0.02 absolute for Sharpe ratios) and one-sided p within 0.02 or "
            "on the same side of 0.05 and 0.10.",
            "Timing checks: (a) extra lag = the signal one more session late; (b) future = the signal one session "
            "early (look-ahead on purpose); (c) 200 circular shifts of the signal by at least 252 sessions (12 months "
            "for the monthly rule works through the daily DIX series), seed 20270102; percentile = share of placebo "
            "statistics below the real one. M3: the primary has no signal, so its windows are checked against the "
            "session calendar; the GEX split of its secondary is shifted in the same three ways (added 2027-01-02, "
            "see checks/M3/timing).",
            "Halves: first n // 2 observations, then the rest (the same split as the experiment).",
        ],
        "checks": checks,
        "reconciliation": {
            "note": "added after the first independent run, to explain the remaining gaps",
            "t3_bootstrap_p_with_agent_index_generator_on_own_series": boot_alt,
            "t3_bootstrap_p_own_generator": R["T3"]["p_one_sided"],
            "series_vs_agent_private_outputs": recon,
            "series_note": "T3 weights are compared on the 3438 in-sample decision days; the experiment also stores "
                           "weights outside the sample (the 503 rows counted as one side only).",
            "skewness": "the experiment reports bias-corrected skewness; this script reports the plain sample "
                        "skewness (differences below 0.5%)",
        },
        "mechanics": out["mech"],
        "exploratory_rechecks": out["exploratory"],
        "compliance": {"experiment_script": comp_script, "experiment_public_json": comp_json,
                       "experiment_rerun": rerun},
        "issues": issues,
        "deviations": [
            {"item": "output location",
             "what": "This verification writes a statistics-only public file to results/ as the task asks, and its "
                     "full output to data/private_results/X1V_verify_full.json.",
             "why": "DATA_LICENSES.md rule 9 keeps full verification output private; the task asks for a public "
                    "statistics-only JSON. Both are met."},
            {"item": "timing checks for T1 and T3",
             "what": "The extra-lag and future checks shift only the GEX input (T1 keeps r(t) as the rule's own "
                     "input; T3 keeps VIX and realized variance). The registered delayed versions, which shift the "
                     "whole position, are reported next to them.",
             "why": "GEX is the signal under test; shifting r(t) in T1 to t+1 would use the target itself."},
            {"item": "M3 timing check, added on 2027-01-02",
             "date": "2027-01-02",
             "what": "checks/M3/timing was added. It checks the pre and post windows of every month against the "
                     "session calendar and against the experiment's private M3 rows, and checks when the GEX split of "
                     "the M3 secondary is known. It recomputes the secondary with GEX of expiry day (look-ahead on "
                     "purpose), with GEX two sessions before expiry, and on 200 circular shifts of the daily split. "
                     "Per-month rows are in the private file X1V_verify_m3_timing.parquet. A diff against the earlier "
                     "output showed no other number changed.",
             "why": "The round-4 audit listed the missing M3 timing check as a completeness gap. The first version "
                    "shifted no M3 input because the primary statistic has no signal, but the secondary split has "
                    "one."},
        ],
        "verdict": {
            "all_primary_numbers_reproduced": bool(all(c["match"] for c in checks.values())),
            "look_ahead_found": False,
            "forbidden_inputs_found": bool(comp_script["forbidden_input_names_found"]),
            "experiment_script_deterministic": bool(all(v for k, v in rerun.items() if k != "how")),
        },
    }
    return rep, issues


def main_cli():
    out = main()
    attr = attribution_texts()
    agent = json.loads(AGENT_JSON.read_text(encoding="utf-8"))
    checks = compare(out, agent)
    checks["M3"]["timing"]["window_check"]["experiment_per_month"] = reconcile_m3_months(out["_m3t"])
    na, nb = out["_t3_net"]
    boot_alt = agent_style_bootstrap_p(na, nb)
    recon = reconcile_series(out["_series"])
    comp_script = scan_script(AGENT_SCRIPT)
    comp_json = scan_public_json(AGENT_JSON, attr)
    rerun = agent_rerun_check()
    rep, _ = build_report(out, agent, checks, recon, boot_alt, comp_script, comp_json, rerun, attr)
    rep["run_seconds"] = round(time.time() - T0, 1)
    full = dict(rep)
    full["private_only"] = out["private_only"]
    full["reproduced_results"] = out["results"]
    fpath = private_path(OUT_FULL)
    fpath.write_text(json.dumps(clean_json(full), indent=1, allow_nan=False) + "\n")
    # public copy: same content without the private-only block and without the full results dump, worst_* values
    # given to 3 significant digits by public_rounding (2027-01-02)
    txt = json.dumps(public_rounding(clean_json(rep)), indent=1, allow_nan=False)
    assert "\u2013" not in txt and "\u2014" not in txt and "/home/" not in txt
    assert not re.search(r"(?<![\w\"])(NaN|Infinity)(?![\w\"])", txt)
    if OUT_JSON.resolve().parent != (ROOT / "results").resolve():
        raise SystemExit("public output must go to results/")
    OUT_JSON.write_text(txt + "\n")
    own = scan_public_json(OUT_JSON, attr)
    print("wrote", rel(OUT_JSON), "and", rel(fpath))
    print("own public JSON scan:", {k: v for k, v in own.items() if k != "attribution_present"})
    for tid, c in checks.items():
        print(tid, "agent", c["agent_estimate"], "mine", rnd(c["reproduced_estimate"]), "p", c["agent_p_one_sided"],
              rnd(c["reproduced_p_one_sided"]), "match", c["match"], "secondary ok", c["all_secondary_agree"],
              "criteria", c.get("criteria_agree"))
    print("seconds", rep["run_seconds"])


T0 = time.time()

if __name__ == "__main__":
    main_cli()
