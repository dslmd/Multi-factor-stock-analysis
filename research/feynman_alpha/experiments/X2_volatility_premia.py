#!/usr/bin/env python3
"""Round 4, group X2: effective temperature (implied versus realized variance) and implied correlation.

Pre-registered tests T4, T5 and T6 of report/PREREG_round4.md (family T), run once, with clarifications 1, 8, 9, 14
and 15 of that file.

  T4  Variance risk premium timing of the market. At the last session of each month, VRP = (VIX/100)^2/12 minus the
      sum of the 21 squared French daily MKT returns, both dated at the session before. Expanding OLS of the next
      calendar month's French MKT excess return on VRP, first forecast for 1995-01. Weight = forecast / (2 x expanding
      variance of monthly MKT), clipped to [0, 1.5]. Primary: out-of-sample R2 against the prevailing mean
      (Campbell-Thompson), Clark-West p with Newey-West 3 lags. "Expanding" (prereg notation: estimated only on data
      before the decision date; clarification 9): the regression, the prevailing mean and the variance of the
      weight rule use only pairs whose target month ended before the decision date.
  T5  Term-structure timing of short volatility. Hold SVXY from the close of t to the close of t+1 if
      VIX3M(t-1) / VIX(t-1) > 1, else cash. Primary: net Sharpe of the rule minus net Sharpe of buy-and-hold SVXY,
      centred paired stationary bootstrap p (mean block 21, 5,000 draws, seed 20270102).
  T6  Implied correlation timing. As T4 with COR3M of the session before the month's last session as the predictor;
      first 36 months training, first forecast for 2009-01.

Exploratory, no claims: VIX term-structure level, slope and curvature and SVXY; VVIX/VIX and SKEW for SVXY and for
next-month MKT; an SVXY rule that holds only in monthly expiry weeks; T4 with VIX of the month's last session.

Revision after the independent verification (experiments/X2V_verify.py): the first run's T4 and T6 training window
also held the pair whose target month ends at the decision close (59 and 35 pairs at the first forecast). The prereg
defines "expanding" as estimated only on data before the decision date, so that pair is now left out (58 and 34
pairs); this applies to the regression, the prevailing mean and the weight variance, and to the exploratory monthly
analyses. The first run's window is kept only as a labelled sensitivity (window="inclusive"). T5 is unchanged.

Additions after the round-4 audit (2027-01-02; results/X_round4_summary.json, completeness gaps). Nothing that was
computed before changed; these fields were added (listed in the JSON under "added_after_audit"):
  * T5: the centred one-sided stationary-bootstrap p of the Sharpe difference in each leverage regime, with the
    primary settings (paired time indices, mean block 21, 5,000 draws, seed 20270102). Each regime has its own
    generator with that seed and resamples only its own days. Reported, not scored.
  * The five exploratory net results that lacked them (the SVXY rules "VIX6M > VIX9D" and "expiry weeks", and the
    monthly weight rules with last-session VIX, VVIX/VIX and SKEW): results at 2x costs and break-even costs, with
    the definitions of T5 and T4. No X2 rule holds a short position, so there is no borrow to double.

Public-copy rounding (round-4 review, 2027-01-02): the worst day of a rule that holds one fund is one issuer NAV
observation. So public_copy() gives every worst_* value of the public JSON to 3 significant digits and adds the key
"public_rounding". Nothing is computed differently, and the private series keep full precision.

Inputs (data/clean, git-ignored, read only): cboe_indices_d.parquet, factors_d.parquet, factors_m.parquet and
etf_nav_d.parquet (SVXY NAV for returns; UVXY NAV only for a NAV consistency check). NYSE sessions come from
nyse_sessions() in src/fetch_cboe_indices.py: only that calendar function is used; nothing is downloaded.

Outputs:
  results/X2_volatility_premia.json                          statistics only (public)
  data/private_results/X2_volatility_premia_series.parquet   daily and monthly series (private)
  data/private_results/figures/X2_*.png                      figures (private)

Run: python3 -B experiments/X2_volatility_premia.py
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.data_terms import private_figure, private_path, rel  # noqa: E402
from src.fetch_cboe_indices import nyse_sessions  # noqa: E402  (calendar function only; nothing is fetched)

CLEAN = ROOT / "data" / "clean"
OUT_JSON = ROOT / "results" / "X2_volatility_premia.json"
SERIES_NAME = "X2_volatility_premia_series.parquet"

SEED = 20270102
N_BOOT = 5000
MEAN_BLOCK = 21
BOOT_CHUNK = 250
GAMMA = 2.0                 # risk aversion of the weight rule and of the certainty-equivalent return
W_MIN, W_MAX = 0.0, 1.5
COST_MKT = 1e-4             # T4, T6: 1 bp per side per unit weight change
COST_SVXY = 5e-4            # T5: 5 bp per side (SVXY row of the cost table)
NW_CW = 3                   # clarification 8: Clark-West statistics of T4 and T6 (monthly)
NW_ALPHA_M = 3              # monthly alpha regressions of T4 and T6 (not fixed in the prereg; same as the CW lag)
NW_T5_ALPHA = 5             # clarification 8
NW_DAILY = 5                # exploratory daily regressions
ANN_D, ANN_M = 252, 12

T4_FIRST, T4_LAST, T4_POST = "1995-01", "2026-10", "2009-07"
T6_FIRST, T6_LAST = "2009-01", "2026-10"
T5_FIRST_RET, T5_LAST_RET = "2011-10-01", "2026-12-31"
SVXY_HALF_LEVERAGE_FROM = pd.Timestamp("2018-02-28")   # SVXY -1x until 2018-02-27, -0.5x from 2018-02-28
FRENCH_DAILY_END = pd.Timestamp("2026-10-30")

ATTRIBUTION = [
    "Source: Cboe. VIX® is a registered trademark of Cboe Exchange, Inc.",
    "ProShares daily NAV/AUM files (proshares.com Data Downloads), used for non-commercial research and not "
    "redistributed.",
    "Daily NAV, shares outstanding and AUM from the issuers' public fund files (State Street SPDR, VanEck, ProShares, "
    "Direxion), used for non-commercial research and not redistributed.",
    "Portfolio and factor returns: Ken French Data Library "
    "(https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), used under the library's "
    "academic-use permission; not redistributed.",
]

LITERATURE = [
    "Expected stock returns and variance risk premia. Review of Financial Studies 22(11), 4463-4492, 2009 (T4 "
    "hypothesis; publication date behind the 2009-07 split).",
    "Variance risk premiums. Review of Financial Studies 22(3), 1311-1341, 2009.",
    "The VIX, the variance premium and stock market volatility. Journal of Econometrics 183(2), 181-192, 2014.",
    "Predicting excess stock returns out of sample: can anything beat the historical average? Review of Financial "
    "Studies 21(4), 1509-1531, 2008 (out-of-sample R2, certainty-equivalent gain).",
    "Approximately normal tests for equal predictive accuracy in nested models. Journal of Econometrics 138(1), "
    "291-311, 2007 (Clark-West test).",
    "A comprehensive look at the empirical performance of equity premium prediction. Review of Financial Studies "
    "21(4), 1455-1508, 2008.",
    "Out-of-sample equity premium prediction: combination forecasts and links to the real economy. Review of "
    "Financial Studies 23(2), 821-862, 2010 (weight rule with bounds 0 and 1.5).",
    "The VIX futures basis: evidence and trading strategies. Journal of Derivatives 21(3), 54-69, 2014 (T5 "
    "hypothesis).",
    "Risk premia and the VIX term structure. Journal of Financial and Quantitative Analysis 52(6), 2461-2490, 2017.",
    "Explaining the negative returns to volatility claims: an equilibrium approach. Journal of Financial Economics "
    "125(1), 72-98, 2017.",
    "The price of correlation risk: evidence from equity options. Journal of Finance 64(3), 1377-1406, 2009 (T6).",
    "Average correlation and stock market returns. Journal of Financial Economics 96(3), 364-380, 2010 (T6).",
    "Expected correlation and future market returns. CEPR Discussion Paper 12760, 2018, working paper (T6).",
    "The stationary bootstrap. Journal of the American Statistical Association 89(428), 1303-1313, 1994.",
    "A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. "
    "Econometrica 55(3), 703-708, 1987.",
]


# ----------------------------------------------------------------------------- statistics helpers
def nw_cov(X: np.ndarray, e: np.ndarray, lags: int) -> np.ndarray:
    """Newey-West (Bartlett kernel) covariance of OLS coefficients; no small-sample correction."""
    u = X * e[:, None]
    S = u.T @ u
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        G = u[lag:].T @ u[:-lag]
        S += w * (G + G.T)
    xtx_inv = np.linalg.inv(X.T @ X)
    return xtx_inv @ S @ xtx_inv


def nw_ols(y, X, lags: int):
    """OLS with Newey-West standard errors: (beta, se, t, r2)."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    se = np.sqrt(np.diag(nw_cov(X, e, lags)))
    r2 = 1.0 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return beta, se, beta / se, r2


def nw_mean(x, lags: int):
    b, se, t, _ = nw_ols(x, np.ones((len(x), 1)), lags)
    return float(b[0]), float(se[0]), float(t[0])


def p_up(t: float) -> float:
    """One-sided p-value for a positive predicted sign, normal approximation."""
    return float(stats.norm.sf(t))


def sharpe(x, ann: int) -> float:
    x = np.asarray(x, float)
    sd = x.std(ddof=1)
    return float(np.sqrt(ann) * x.mean() / sd) if sd > 0 else float("nan")


def cer(x, ann: int = ANN_M) -> float:
    """Annualized certainty-equivalent return, mean - (gamma/2) var, on excess returns."""
    x = np.asarray(x, float)
    return float(ann * (x.mean() - 0.5 * GAMMA * x.var(ddof=1)))


def max_drawdown(x) -> float:
    w = np.cumprod(1.0 + np.asarray(x, float))
    peak = np.maximum.accumulate(np.concatenate([[1.0], w]))[1:]
    return float((w / peak - 1.0).min())


def skew(x) -> float:
    return float(stats.skew(np.asarray(x, float), bias=False))


def alpha_reg(strat, bench, ann: int, lags: int) -> dict:
    X = np.column_stack([np.ones(len(bench)), np.asarray(bench, float)])
    b, se, t, r2 = nw_ols(strat, X, lags)
    return {"alpha_ann": float(b[0] * ann), "alpha_t": float(t[0]), "p_one_sided": p_up(float(t[0])),
            "beta": float(b[1]), "beta_t": float(t[1]), "r2": float(r2), "nw_lags": lags, "n_obs": int(len(bench))}


def breakeven_bp(fun, hi: float = 0.5):
    """Per-side cost (bp) at which fun(cost) = 0; None if fun(0) <= 0 or fun stays positive up to `hi`."""
    f0 = fun(0.0)
    if not np.isfinite(f0) or f0 <= 0:
        return None
    if fun(hi) > 0:
        return None
    return float(optimize.brentq(fun, 0.0, hi, xtol=1e-12) * 1e4)


BREAKEVEN_DEFINITION = ("per-side cost in bp at which the net statistic reaches zero (root search from 0 to the top of "
                        "the search range: 5,000 bp, or 50,000 bp for the monthly Sharpe ratio and alpha); null when "
                        "the statistic is not positive before costs or stays positive over the whole range, with the "
                        "reason")


def breakeven_with_reason(fun, hi: float = 0.5) -> tuple:
    """breakeven_bp(fun, hi) and, when it is null, the reason (added after the audit)."""
    bp = breakeven_bp(fun, hi)
    if bp is not None:
        return bp, None
    f0 = float(fun(0.0))
    if not np.isfinite(f0):
        return None, "not defined at zero cost"
    if f0 <= 0:
        return None, (f"the gross value ({f0:.4g}) is already at or below zero, so no per-side cost brings the net "
                      "value to zero")
    return None, f"still positive at {hi * 1e4:.0f} bp per side, the top of the search range"


def breakeven_block(funs: dict) -> dict:
    """Break-even costs of several net statistics: funs maps a name to (function of the per-side cost, top of the
    search range). Added after the audit."""
    vals, why = {}, {}
    for name, (fun, hi) in funs.items():
        vals[name], reason = breakeven_with_reason(fun, hi)
        if reason is not None:
            why[name] = reason
    return {"breakeven_cost_bp": vals, "breakeven_null_reasons": why, "breakeven_definition": BREAKEVEN_DEFINITION}


def sb_index(rng: np.random.Generator, n: int, size: int, mean_block: float) -> np.ndarray:
    """Stationary bootstrap (Politis-Romano) index draws, shape (size, n), circular blocks with mean length
    mean_block."""
    start = rng.integers(0, n, size=(size, n))
    new = rng.random((size, n)) < 1.0 / mean_block
    new[:, 0] = True
    t = np.arange(n)
    last = np.maximum.accumulate(np.where(new, t, 0), axis=1)
    return (np.take_along_axis(start, last, axis=1) + (t - last)) % n


def boot_sharpe_diff(a: np.ndarray, b: np.ndarray, ann: int, rng: np.random.Generator) -> np.ndarray:
    """Sharpe(a) - Sharpe(b) on N_BOOT paired stationary-bootstrap resamples (the same time indices for both)."""
    n = len(a)
    out = np.empty(N_BOOT)
    done = 0
    while done < N_BOOT:
        k = min(BOOT_CHUNK, N_BOOT - done)
        idx = sb_index(rng, n, k, MEAN_BLOCK)
        A, B = a[idx], b[idx]
        out[done:done + k] = np.sqrt(ann) * (A.mean(1) / A.std(1, ddof=1) - B.mean(1) / B.std(1, ddof=1))
        done += k
    return out


def regime_bootstrap(net: np.ndarray, bh: np.ndarray, msk: np.ndarray, est: float) -> dict:
    """Added after the audit: centred one-sided p (clarification 14) of the Sharpe difference in one T5 leverage
    regime, with the primary settings (paired stationary bootstrap, mean block 21, 5,000 draws, seed 20270102). The
    regime's own days are resampled (circular blocks within the regime). Each regime gets a new generator seeded with
    SEED, so its draws do not depend on the order of computation and the primary's draws are unchanged."""
    a, b = net[msk], bh[msk]
    if abs((sharpe(a, ANN_D) - sharpe(b, ANN_D)) - est) > 1e-12:
        raise RuntimeError("regime Sharpe difference differs from the reported one")
    boot = boot_sharpe_diff(a, b, ANN_D, np.random.default_rng(SEED))
    sd = float(boot.std(ddof=1))
    return {"p_one_sided_bootstrap_centred": float(np.mean(boot - est >= est)),
            "t_stat_estimate_over_bootstrap_sd": est / sd, "bootstrap_sd": sd,
            "bootstrap": {"method": "stationary (Politis-Romano), paired time indices, resampled within the regime",
                          "mean_block": MEAN_BLOCK, "draws": N_BOOT, "seed": SEED, "chunk": BOOT_CHUNK,
                          "generator": "a new generator seeded with the seed for each regime",
                          "share_draws_below_zero": float(np.mean(boot < 0)), "added_after_audit": "2027-01-02"}}


def halves_masks(n: int) -> dict:
    """Clarification 15: split at the middle observation (first floor(n/2) observations, then the rest)."""
    mid = n // 2
    i = np.arange(n)
    return {"first_half": i < mid, "second_half": i >= mid}


def span(idx) -> list:
    return [str(idx[0]), str(idx[-1])] if isinstance(idx[0], pd.Period) else \
        [pd.Timestamp(idx[0]).strftime("%Y-%m-%d"), pd.Timestamp(idx[-1]).strftime("%Y-%m-%d")]


# ----------------------------------------------------------------------------- data
def dt_index(idx) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(idx).as_unit("ns")


def load_inputs():
    c = pd.read_parquet(CLEAN / "cboe_indices_d.parquet",
                        columns=["VIX", "VIX9D", "VIX3M", "VIX6M", "VVIX", "SKEW", "COR3M"])
    c.index = dt_index(c.index)
    fd = pd.read_parquet(CLEAN / "factors_d.parquet", columns=["MKT", "RF"])
    fd.index = dt_index(fd.index)
    fm = pd.read_parquet(CLEAN / "factors_m.parquet", columns=["MKT", "RF"])
    fm.index = pd.DatetimeIndex(fm.index).to_period("M")
    nav = pd.read_parquet(CLEAN / "etf_nav_d.parquet", columns=["SVXY", "UVXY"])
    nav.index = dt_index(nav.index)
    cal = dt_index(nyse_sessions("1990-01-01", "2026-12-31"))
    return c, fd, fm, nav, cal


def calendar_checks(c, fd, nav, cal) -> dict:
    fr = fd.index[(fd.index >= cal[0]) & (fd.index <= FRENCH_DAILY_END)]
    return {
        "cboe_index_equals_nyse_sessions_1990_2026": bool(c.index.equals(cal)),
        "etf_nav_index_equals_nyse_sessions_from_its_start": bool(nav.index.equals(cal[cal >= nav.index[0]])),
        "french_daily_dates_equal_nyse_sessions_to_2026_10_30": bool(fr.equals(cal[cal <= FRENCH_DAILY_END])),
        "french_daily_last_date": FRENCH_DAILY_END.strftime("%Y-%m-%d"),
        "french_monthly_last_month": "2026-10",
    }


def month_sessions(cal: pd.DatetimeIndex):
    """Last NYSE session of each month (L) and the session before it (P), indexed by month."""
    s = pd.Series(cal, index=cal)
    last = s.groupby(cal.to_period("M")).max()
    pos = cal.get_indexer(pd.DatetimeIndex(last.to_numpy()))
    prev = pd.Series(cal[pos - 1], index=last.index)
    return last, prev


def monthly_inputs(c, fd, fm, cal):
    """Decision-month panel: predictors dated at P (session before the month's last session L), target next month."""
    last, prev = month_sessions(cal)
    L, P = dt_index(last.to_numpy()), dt_index(prev.to_numpy())
    raw = c.reindex(cal)
    asof = raw.ffill()                                   # last earlier close where a close is missing
    rv21 = (fd["MKT"] ** 2).rolling(21, min_periods=21).sum()
    m = pd.DataFrame(index=last.index)
    m["L"], m["P"] = L, P
    m["vix_P"] = asof["VIX"].reindex(P).to_numpy()
    m["vix_P_asof_used"] = raw["VIX"].reindex(P).isna().to_numpy()
    m["vix_L"] = asof["VIX"].reindex(L).to_numpy()
    m["vix_L_asof_used"] = raw["VIX"].reindex(L).isna().to_numpy()
    m["rv21_P"] = rv21.reindex(P).to_numpy()
    m["vrp"] = (m["vix_P"] / 100.0) ** 2 / 12.0 - m["rv21_P"]
    m["vrp_vix_L"] = (m["vix_L"] / 100.0) ** 2 / 12.0 - m["rv21_P"]
    m["cor3m_P"] = asof["COR3M"].reindex(P).to_numpy()
    m["cor3m_P_asof_used"] = (raw["COR3M"].reindex(P).isna() & asof["COR3M"].reindex(P).notna()).to_numpy()
    m["vvix_vix_P"] = (asof["VVIX"] / asof["VIX"]).reindex(P).to_numpy()
    m["skew_P"] = asof["SKEW"].reindex(P).to_numpy()
    y = fm["MKT"].astype(float)
    return m, y


# ----------------------------------------------------------------------------- T4 / T6 machinery
TRAIN_WINDOWS = {
    "strict": "pairs whose target month ended before the decision date (target month <= decision month - 1); the "
              "prereg's 'expanding' (estimated only on data before the decision date) and clarification 9",
    "inclusive": "the first run's window: also the pair whose target month is the decision month itself, whose "
                 "return ends at the decision close; kept only as a labelled sensitivity, not the registered reading",
}


def expanding_oos(x: pd.Series, y: pd.Series, first: str, last: str, window: str = "strict") -> pd.DataFrame:
    """Forecast of y[T] for target months T in [first, last] from x[m], m = T-1 the decision month (decision at the
    last session of m, inputs dated at the session before it). OLS on the pairs (x[k], y[k+1]) in the training
    window: window="strict" (registered reading) keeps pairs whose target month k+1 ended before the decision date,
    i.e. k+1 <= m-1; window="inclusive" (the first run, sensitivity only) also keeps k+1 = m, whose return ends at
    the decision close. The prevailing mean and the variance of the weight rule use the same window."""
    if window not in TRAIN_WINDOWS:
        raise ValueError(f"unknown training window {window!r}")
    gap = 2 if window == "strict" else 1
    d = pd.DataFrame({"x": x.astype(float)})
    d["y1"] = y.reindex(d.index + 1).to_numpy()
    d = d[d["x"].notna()]
    rows = []
    for T in pd.period_range(first, last, freq="M"):
        m = T - 1
        tr = d[(d.index <= m - gap) & d["y1"].notna()]
        if window == "strict" and len(tr) and not (tr.index.max() + 1 <= m - 1):
            raise RuntimeError("strict window holds a target month that has not ended before the decision date")
        X = np.column_stack([np.ones(len(tr)), tr["x"].to_numpy()])
        yy = tr["y1"].to_numpy()
        a, b = np.linalg.lstsq(X, yy, rcond=None)[0]
        xm = float(d.at[m, "x"])
        f = a + b * xm
        pm = float(yy.mean())
        var = float(yy.var(ddof=1))
        rows.append({"target": T, "x": xm, "forecast": f, "prevailing_mean": pm, "var_train": var,
                     "weight": float(np.clip(f / (GAMMA * var), W_MIN, W_MAX)), "intercept": a, "slope": b,
                     "n_train": len(tr), "y": float(y.get(T, np.nan))})
    res = pd.DataFrame(rows).set_index("target")
    if res["y"].isna().any():
        raise RuntimeError("missing target returns in the evaluation window")
    return res


def oos_stats(res: pd.DataFrame) -> dict:
    y, f, pm = res["y"].to_numpy(), res["forecast"].to_numpy(), res["prevailing_mean"].to_numpy()
    em, eb = y - f, y - pm
    cw = eb ** 2 - (em ** 2 - (pm - f) ** 2)
    _, _, t = nw_mean(cw, NW_CW)
    return {"r2_os": float(1.0 - (em @ em) / (eb @ eb)), "clark_west_t": t, "clark_west_p_one_sided": p_up(t),
            "n_months": int(len(res)), "sample": span(res.index)}


def monthly_strategy(res: pd.DataFrame):
    y = res["y"].to_numpy()
    w = res["weight"].to_numpy()
    dw = np.abs(np.diff(np.concatenate([[0.0], w])))      # first month: entry from cash

    def strat(cost):
        return w * y - cost * dw

    def bh(cost):                                          # buy-and-hold MKT pays one entry cost
        b = y.copy()
        b[0] -= cost
        return b
    return strat, bh, dw


def daily_version(res: pd.DataFrame, mkt_d: pd.Series, cost: float) -> np.ndarray:
    """Daily returns of the monthly weight rule with a constant weight inside each month (approximation used only
    for the worst day and an intra-month drawdown); cost charged on the month's first session."""
    months = mkt_d.index.to_period("M")
    sel = months.isin(res.index)
    md, mm = mkt_d[sel].to_numpy(), months[sel]
    w = res["weight"].reindex(mm).to_numpy()
    dw = pd.Series(np.abs(np.diff(np.concatenate([[0.0], res["weight"].to_numpy()]))), index=res.index)
    first = ~pd.Series(mm).duplicated().to_numpy()
    return w * md - np.where(first, cost * dw.reindex(mm).to_numpy(), 0.0)


def predictive_test(res: pd.DataFrame, mkt_d: pd.Series, post_start: str | None, full: bool = True) -> dict:
    n = len(res)
    masks = {"full": np.ones(n, bool), **halves_masks(n)}
    if post_start:
        masks["post_publication"] = np.asarray(res.index >= pd.Period(post_start, "M"))
    strat, bh, dw = monthly_strategy(res)
    y = res["y"].to_numpy()
    out = {"oos": {k: oos_stats(res[msk]) for k, msk in masks.items()}}
    costs = {"gross": 0.0, "net_1x": COST_MKT, "net_2x": 2 * COST_MKT}
    perf = {}
    for k, msk in masks.items():
        blk = {"n_months": int(msk.sum()), "sample": span(res.index[msk]),
               "buy_and_hold_mkt_sharpe": sharpe(bh(COST_MKT)[msk], ANN_M)}
        for ck, cv in costs.items():
            s = strat(cv)[msk]
            b = bh(cv)[msk]
            blk[ck] = {"sharpe": sharpe(s, ANN_M), "mean_excess_ann": float(s.mean() * ANN_M),
                       "cer_ann": cer(s), "cer_gain_ann_vs_buy_and_hold": cer(s) - cer(b)}
            if full or k == "full":
                a = alpha_reg(s, y[msk], ANN_M, NW_ALPHA_M)
                blk[ck]["alpha_on_mkt_ann"] = a["alpha_ann"]
                blk[ck]["alpha_t"] = a["alpha_t"]
        perf[k] = blk
    out["strategy"] = perf
    net = strat(COST_MKT)
    out["alpha_on_mkt_net_1x"] = alpha_reg(net, y, ANN_M, NW_ALPHA_M)
    out["alpha_on_mkt_net_2x"] = alpha_reg(strat(2 * COST_MKT), y, ANN_M, NW_ALPHA_M)
    out["breakeven_cost_bp_cer_gain"] = breakeven_bp(lambda cst: cer(strat(cst)) - cer(bh(cst)))
    out["breakeven_cost_bp_sharpe"] = breakeven_bp(lambda cst: sharpe(strat(cst), ANN_M), hi=5.0)
    w = res["weight"].to_numpy()
    out["weights"] = {"mean": float(w.mean()), "share_at_0": float(np.mean(w <= W_MIN + 1e-12)),
                      "share_at_1_5": float(np.mean(w >= W_MAX - 1e-12)),
                      "share_between": float(np.mean((w > W_MIN + 1e-12) & (w < W_MAX - 1e-12))),
                      "turnover_per_year": float(dw.sum() / (n / ANN_M))}
    contrib = (y - res["forecast"].to_numpy()) ** 2 - (y - res["prevailing_mean"].to_numpy()) ** 2
    out["sse_difference"] = {"sse_model_minus_sse_prevailing_mean": float(contrib.sum()),
                             "largest_single_month_share": float(contrib.max() / contrib.sum())
                             if contrib.sum() > 0 else None,
                             "note": "share of the model's excess squared error that comes from its worst single "
                                     "month (null when the model has the lower SSE)"}
    sl = res["slope"].to_numpy()
    out["expanding_slope"] = {"share_months_positive": float(np.mean(sl > 0)),
                              "share_positive_first_half": float(np.mean(sl[masks["first_half"]] > 0)),
                              "share_positive_second_half": float(np.mean(sl[masks["second_half"]] > 0)),
                              "last_slope_positive": bool(sl[-1] > 0),
                              "n_train_pairs_at_first_forecast": int(res["n_train"].iloc[0])}
    if full:
        dly = daily_version(res, mkt_d, COST_MKT)
        out["risk_net_1x"] = {"max_drawdown_monthly": max_drawdown(net), "skewness_monthly": skew(net),
                              "worst_month": float(net.min()), "worst_day_daily_approx": float(dly.min()),
                              "max_drawdown_daily_approx": max_drawdown(dly), "n_days_daily_approx": int(len(dly))}
        out["risk_buy_and_hold_mkt"] = {"max_drawdown_monthly": max_drawdown(bh(COST_MKT)),
                                        "skewness_monthly": skew(bh(COST_MKT))}
    return out


def criteria_predictive(t: dict, has_post: bool) -> dict:
    full = t["oos"]["full"]["r2_os"]
    need = [t["oos"]["first_half"]["r2_os"], t["oos"]["second_half"]["r2_os"]]
    if has_post:
        need.append(t["oos"]["post_publication"]["r2_os"])
    c2 = bool(full > 0 and all(v >= 0.5 * full for v in need))
    s2 = t["strategy"]["full"]["net_2x"]
    c3_cer = bool(s2["cer_gain_ann_vs_buy_and_hold"] > 0)
    c3_sharpe = bool(s2["sharpe"] > 0)
    c4 = bool(t["alpha_on_mkt_net_1x"]["alpha_ann"] > 0)
    return {"criterion2_halves_ok": c2, "criterion3_2x_costs_ok": bool(c3_cer and c3_sharpe),
            "criterion3_literal_sharpe_2x_positive": c3_sharpe, "criterion3_cer_gain_2x_positive": c3_cer,
            "criterion3_alpha_2x_positive": bool(t["alpha_on_mkt_net_2x"]["alpha_ann"] > 0),
            "criterion4_alpha_ok": c4,
            "rules": "c2: R2_OS > 0 and R2_OS of each half (and of the post-publication part for T4) at least half the "
                     "full-sample R2_OS. c3: the out-of-sample R2 has no cost dimension, so c3 requires both the CER "
                     "gain over buy-and-hold MKT and the net Sharpe ratio to stay positive at 2x costs (the literal "
                     "Sharpe-only reading is reported separately). c4: alpha on French MKT (the traded series, "
                     "clarification 2) net of 1x costs > 0."}


def window_sensitivity(res_incl: pd.DataFrame, res_strict: pd.DataFrame, mkt_d: pd.Series,
                       post_start: str | None) -> tuple[dict, pd.Series]:
    """The first run's inclusive training window, kept after the verification as a labelled sensitivity (not the
    registered reading), and an exact split of the R2 gap between the two windows by target month:
    R2_strict - R2_inclusive = sum over months of (e_incl^2 / D_incl - e_strict^2 / D_strict), where e is the model
    forecast error and D the window's prevailing-mean SSE. Returns (public dict, per-month contributions for the
    private series)."""
    if not res_incl.index.equals(res_strict.index):
        raise RuntimeError("the two training windows cover different target months")
    t = predictive_test(res_incl, mkt_d, post_start, full=False)
    o, s = t["oos"], t["strategy"]["full"]
    crit = criteria_predictive(t, has_post=post_start is not None)
    crit.pop("rules")
    y = res_strict["y"]
    d_s = float(((y - res_strict["prevailing_mean"]) ** 2).sum())
    d_i = float(((y - res_incl["prevailing_mean"]) ** 2).sum())
    contrib = (y - res_incl["forecast"]) ** 2 / d_i - (y - res_strict["forecast"]) ** 2 / d_s
    gap = float(contrib.sum())
    top = contrib.abs().idxmax()
    out = {
        "what": TRAIN_WINDOWS["inclusive"],
        "n_train_pairs_at_first_forecast": int(res_incl["n_train"].iloc[0]),
        "r2_os": o["full"]["r2_os"], "clark_west_t": o["full"]["clark_west_t"],
        "clark_west_p_one_sided": o["full"]["clark_west_p_one_sided"],
        "r2_os_first_half": o["first_half"]["r2_os"], "r2_os_second_half": o["second_half"]["r2_os"],
        "r2_os_post_publication": o["post_publication"]["r2_os"] if post_start else None,
        "net_sharpe_1x": s["net_1x"]["sharpe"], "net_sharpe_2x": s["net_2x"]["sharpe"],
        "cer_gain_net_1x": s["net_1x"]["cer_gain_ann_vs_buy_and_hold"],
        "cer_gain_net_2x": s["net_2x"]["cer_gain_ann_vs_buy_and_hold"],
        "alpha_on_mkt_net_1x_ann": t["alpha_on_mkt_net_1x"]["alpha_ann"],
        "alpha_on_mkt_net_1x_t": t["alpha_on_mkt_net_1x"]["alpha_t"],
        "mean_weight": t["weights"]["mean"],
        "share_months_positive_expanding_slope": t["expanding_slope"]["share_months_positive"],
        "criteria": crit,
        "r2_gap_strict_minus_inclusive": gap,
        "largest_single_month_contribution_to_gap": float(contrib[top]),
        "largest_single_month_share_of_gap": float(contrib[top] / gap) if gap != 0 else None,
        "n_months_forecast_differs": int((res_incl["forecast"] - res_strict["forecast"]).abs().gt(1e-15).sum()),
    }
    contrib.attrs["largest_contribution_target_month"] = str(top)
    return out, contrib


# ----------------------------------------------------------------------------- T5 and daily SVXY rules
def svxy_panel(c, fd, nav, cal):
    svxy = nav["SVXY"].dropna()
    r = svxy.pct_change().dropna().loc[T5_FIRST_RET:T5_LAST_RET]
    days = r.index
    rf_d = fd["RF"].reindex(cal).ffill()                  # carry the last French RF forward after 2026-10-30
    ex = (r - rf_d.reindex(days)).to_numpy()
    asof = c.reindex(cal).ffill()
    lag2 = asof.shift(2).reindex(days)                     # close of s-2: known at the close of s-1 (decision)
    return days, ex, lag2, r, rf_d


def rule_returns(pos: np.ndarray, ex: np.ndarray, cost: float):
    dpos = np.abs(np.diff(np.concatenate([[0.0], pos])))  # first return day: entry from cash
    return pos * ex - cost * dpos, dpos


def bh_returns(ex: np.ndarray, cost: float) -> np.ndarray:
    b = ex.copy()
    b[0] -= cost                                           # buy-and-hold pays one entry cost
    return b


def daily_block(pos, ex, days, msk, cost) -> dict:
    net, dpos = rule_returns(pos, ex, cost)
    bh = bh_returns(ex, cost)
    a = alpha_reg(net[msk], bh[msk], ANN_D, NW_T5_ALPHA)
    return {"n_days": int(msk.sum()), "sample": span(days[msk]),
            "sharpe_rule_net": sharpe(net[msk], ANN_D), "sharpe_buy_and_hold_net": sharpe(bh[msk], ANN_D),
            "sharpe_diff_net": sharpe(net[msk], ANN_D) - sharpe(bh[msk], ANN_D),
            "alpha_on_svxy_ann": a["alpha_ann"], "alpha_t": a["alpha_t"], "beta_on_svxy": a["beta"],
            "share_days_invested": float(pos[msk].mean()),
            "max_drawdown_rule": max_drawdown(net[msk]), "max_drawdown_buy_and_hold": max_drawdown(bh[msk])}


def t5_test(c, fd, nav, cal, rng) -> tuple[dict, pd.DataFrame]:
    days, ex, lag2, r, rf_d = svxy_panel(c, fd, nav, cal)
    ratio = (lag2["VIX3M"] / lag2["VIX"])
    if ratio.isna().any():
        raise RuntimeError("missing VIX3M/VIX signal")
    pos = (ratio > 1.0).astype(float).to_numpy()
    n = len(days)
    net, dpos = rule_returns(pos, ex, COST_SVXY)
    bh = bh_returns(ex, COST_SVXY)
    est = sharpe(net, ANN_D) - sharpe(bh, ANN_D)
    boot = boot_sharpe_diff(net, bh, ANN_D, rng)
    p_boot = float(np.mean(boot - est >= est))            # clarification 14
    se_boot = float(boot.std(ddof=1))
    costs = {"gross": 0.0, "net_1x": COST_SVXY, "net_2x": 2 * COST_SVXY}
    by_cost = {}
    for k, cv in costs.items():
        rn, _ = rule_returns(pos, ex, cv)
        bn = bh_returns(ex, cv)
        by_cost[k] = {"sharpe_rule": sharpe(rn, ANN_D), "sharpe_buy_and_hold": sharpe(bn, ANN_D),
                      "sharpe_diff": sharpe(rn, ANN_D) - sharpe(bn, ANN_D),
                      "mean_excess_ann_rule": float(rn.mean() * ANN_D),
                      "mean_excess_ann_buy_and_hold": float(bn.mean() * ANN_D),
                      "alpha_on_svxy": alpha_reg(rn, bn, ANN_D, NW_T5_ALPHA)}
    full = np.ones(n, bool)
    hm = halves_masks(n)
    regimes = {"minus_1x_2011_10_04_to_2018_02_27": np.asarray(days < SVXY_HALF_LEVERAGE_FROM),
               "minus_0_5x_from_2018_02_28": np.asarray(days >= SVXY_HALF_LEVERAGE_FROM)}
    sub = {k: daily_block(pos, ex, days, m, COST_SVXY) for k, m in {**hm, **regimes}.items()}
    for k, m in regimes.items():                           # added after the audit: bootstrap p per leverage regime
        sub[k].update(regime_bootstrap(net, bh, m, sub[k]["sharpe_diff_net"]))

    def diff_at(cost):
        rn, _ = rule_returns(pos, ex, cost)
        return sharpe(rn, ANN_D) - sharpe(bh_returns(ex, cost), ANN_D)

    years = n / ANN_D
    out = {
        "primary": {"statistic": "net Sharpe ratio of the rule minus net Sharpe ratio of buy-and-hold SVXY (5 bp per "
                                 "side), annualized with sqrt(252)",
                    "estimate": est, "p_one_sided_bootstrap_centred": p_boot,
                    "t_stat_estimate_over_bootstrap_sd": est / se_boot, "bootstrap_sd": se_boot,
                    "bootstrap": {"method": "stationary (Politis-Romano), paired time indices", "mean_block": MEAN_BLOCK,
                                  "draws": N_BOOT, "seed": SEED, "chunk": BOOT_CHUNK,
                                  "share_draws_below_zero": float(np.mean(boot < 0))},
                    "n_days": n, "sample": span(days)},
        "by_cost": by_cost,
        "halves": {k: sub[k] for k in hm},
        "leverage_regimes": {k: sub[k] for k in regimes},
        "full_sample_block_net_1x": daily_block(pos, ex, days, full, COST_SVXY),
        "breakeven_cost_bp_sharpe_diff": breakeven_bp(diff_at),
        "breakeven_cost_bp_rule_sharpe": breakeven_bp(lambda cst: sharpe(rule_returns(pos, ex, cst)[0], ANN_D)),
        "risk_rule_net_1x": {"max_drawdown": max_drawdown(net), "worst_day": float(net.min()), "skewness": skew(net)},
        "risk_buy_and_hold_net": {"max_drawdown": max_drawdown(bh), "skewness": skew(bh)},
        "trading": {"share_days_invested": float(pos.mean()), "switches": int(dpos.sum()),
                    "switches_per_year": float(dpos.sum() / years), "turnover_per_year": float(dpos.sum() / years)},
        "rf_carried_forward_days": int(np.sum(days > FRENCH_DAILY_END)),
    }
    s2 = by_cost["net_2x"]
    c2 = bool(est > 0 and all(sub[k]["sharpe_diff_net"] >= 0.5 * est for k in hm))
    out["criteria"] = {
        "criterion2_halves_ok": c2,
        "criterion3_2x_costs_ok": bool(s2["sharpe_diff"] > 0 and s2["sharpe_rule"] > 0),
        "criterion3_literal_rule_sharpe_2x_positive": bool(s2["sharpe_rule"] > 0),
        "criterion3_sharpe_diff_2x_positive": bool(s2["sharpe_diff"] > 0),
        "criterion4_alpha_ok": bool(by_cost["net_1x"]["alpha_on_svxy"]["alpha_ann"] > 0),
        "rules": "c2: Sharpe difference > 0 and at least half its full-sample size in each half (no post-publication "
                 "part is named for T5; the two leverage regimes are reported, not scored). c3: both the Sharpe "
                 "difference and the rule's own net Sharpe positive at 2x costs (10 bp per side). c4: alpha of the "
                 "rule on buy-and-hold SVXY net of 1x costs > 0.",
    }
    ser = pd.DataFrame({"T5_signal_vix3m_over_vix_lag2": ratio.to_numpy(), "T5_position": pos,
                        "T5_svxy_return": r.to_numpy(), "T5_svxy_excess": ex, "T5_rule_net_1x": net,
                        "T5_rule_gross": pos * ex, "T5_buy_and_hold_net": bh}, index=days)
    return out, ser


def svxy_consistency(nav) -> dict:
    """SVXY NAV returns against the return implied by UVXY (the long sister fund on the same futures index):
    SVXY -1x / UVXY 2x until 2018-02-27, then -0.5x / 1.5x."""
    r = nav[["SVXY", "UVXY"]].pct_change().loc[T5_FIRST_RET:T5_LAST_RET].dropna()
    early = r.index < SVXY_HALF_LEVERAGE_FROM
    implied = r["UVXY"] / np.where(early, 2.0, 1.5) * np.where(early, -1.0, -0.5)
    dev = (r["SVXY"] - implied).abs()
    big = dev > 0.05
    return {"n_days": int(len(r)), "abs_deviation_quantiles": {q: float(dev.quantile(q)) for q in (0.5, 0.9, 0.99)},
            "n_days_abs_deviation_gt_5pct": int(big.sum()),
            "dates_abs_deviation_gt_5pct": [d.strftime("%Y-%m-%d") for d in r.index[big]],
            "max_abs_deviation_other_days": float(dev[~big].max()),
            "corr_excluding_those_days": float(np.corrcoef(r["SVXY"][~big], implied[~big])[0, 1])}


def t5_influence(t5ser: pd.DataFrame, dates: list) -> dict:
    """Diagnostic for flagged NAV prints, not a test: the T5 primary statistic with those return days left out of
    both series."""
    keep = ~t5ser.index.isin(pd.DatetimeIndex(dates))
    a, b = t5ser["T5_rule_net_1x"].to_numpy(), t5ser["T5_buy_and_hold_net"].to_numpy()
    d = sharpe(a[keep], ANN_D) - sharpe(b[keep], ANN_D)
    return {"what": "diagnostic only, not a test and no claim: T5 Sharpe difference (net, 1x costs) without the "
                    "return days listed in svxy_nav_vs_uvxy_implied", "days_left_out": int((~keep).sum()),
            "sharpe_diff_net": d, "sharpe_rule_net": sharpe(a[keep], ANN_D),
            "sharpe_buy_and_hold_net": sharpe(b[keep], ANN_D),
            "sign_same_as_primary": bool(np.sign(d) == np.sign(sharpe(a, ANN_D) - sharpe(b, ANN_D)))}


def implied_label(p: float) -> str:
    """Prereg rule: nominal p >= 0.05 means 'not effective' whatever Holm gives; otherwise the audit decides."""
    if p is None or not np.isfinite(p) or p >= 0.05:
        return "not effective (nominal one-sided p >= 0.05, so Holm cannot change the label)"
    return "nominal p < 0.05: weak or promising depending on Holm (applied by the audit) and criteria 2 to 4"


def expiry_week_days(days: pd.DatetimeIndex, cal: pd.DatetimeIndex) -> np.ndarray:
    """True for sessions in the Monday-to-Friday week of the monthly option expiry (third Friday of the month, or the
    session before it when that Friday is not a session; clarification 5)."""
    cal_set = set(cal)
    weeks = set()
    for per in pd.period_range(days[0].to_period("M"), days[-1].to_period("M"), freq="M"):
        first = per.to_timestamp(how="start")
        fridays = pd.date_range(first, per.to_timestamp(how="end").normalize(), freq="W-FRI")
        e = fridays[2]
        if e not in cal_set:                              # holiday Friday: the session before it
            e = cal[cal.get_indexer([e], method="pad")[0]]
        weeks.add(tuple(e.isocalendar()[:2]))
    return np.array([tuple(d.isocalendar()[:2]) in weeks for d in days])


SVXY_COSTS_TEXT = ("1x: 5 bp per side (SVXY row of the cost table); 2x: 10 bp per side. The rule pays it on every "
                   "switch and buy-and-hold SVXY once on entry, as in tests.T5.by_cost. Borrow: none at 1x or at 2x; "
                   "the rule is long SVXY or in cash and never short, so there is no borrow to double.")
MONTHLY_COSTS_TEXT = ("1x: 1 bp per side per unit change in weight (as T4); 2x: 2 bp. Buy-and-hold MKT pays one entry "
                      "cost, as in tests.T4.strategy. Borrow: none at 1x or at 2x; the weights stay in [0, 1.5], so "
                      "the rule is never short (weight above 1 is financed at RF, as in T4), and there is no borrow "
                      "to double.")


def _same(a, b) -> bool:
    if a is None or b is None:
        return a is b
    return abs(a - b) <= 1e-12 * max(1.0, abs(a))


def svxy_rule_costs(pos: np.ndarray, ex: np.ndarray, summary: dict) -> dict:
    """Added after the audit: an exploratory SVXY rule before costs, at 1x and at 2x costs, with the definitions of
    tests.T5.by_cost (plus the rule's max drawdown), and the break-even costs of its Sharpe difference against
    buy-and-hold SVXY (the T5 statistic), of its own Sharpe ratio and of its alpha on buy-and-hold SVXY."""
    def at(cost):
        rn, _ = rule_returns(pos, ex, cost)
        bn = bh_returns(ex, cost)
        return {"sharpe_rule": sharpe(rn, ANN_D), "sharpe_buy_and_hold": sharpe(bn, ANN_D),
                "sharpe_diff": sharpe(rn, ANN_D) - sharpe(bn, ANN_D),
                "mean_excess_ann_rule": float(rn.mean() * ANN_D),
                "mean_excess_ann_buy_and_hold": float(bn.mean() * ANN_D),
                "alpha_on_svxy": alpha_reg(rn, bn, ANN_D, NW_T5_ALPHA), "max_drawdown_rule": max_drawdown(rn)}

    def diff(cost):                                        # as diff_at in t5_test
        return sharpe(rule_returns(pos, ex, cost)[0], ANN_D) - sharpe(bh_returns(ex, cost), ANN_D)

    def own(cost):
        return sharpe(rule_returns(pos, ex, cost)[0], ANN_D)

    def alpha(cost):
        return alpha_reg(rule_returns(pos, ex, cost)[0], bh_returns(ex, cost), ANN_D, NW_T5_ALPHA)["alpha_ann"]
    by_cost = {"gross": at(0.0), "net_1x": at(COST_SVXY), "net_2x": at(2 * COST_SVXY)}
    n1 = by_cost["net_1x"]
    if not (_same(n1["sharpe_rule"], summary["sharpe_net"])
            and _same(by_cost["gross"]["sharpe_rule"], summary["sharpe_gross"])
            and _same(n1["sharpe_diff"], summary["sharpe_diff_vs_buy_and_hold_net"])
            and _same(n1["alpha_on_svxy"]["alpha_ann"], summary["alpha_on_svxy_ann"])):
        raise RuntimeError("1x block differs from the rule summary")
    return {"added_after_audit": "2027-01-02", "costs": SVXY_COSTS_TEXT, "by_cost": by_cost,
            **breakeven_block({"sharpe_diff_vs_buy_and_hold": (diff, 0.5), "rule_sharpe": (own, 0.5),
                               "alpha_on_svxy": (alpha, 0.5)})}


def monthly_rule_costs(res: pd.DataFrame, t: dict) -> dict:
    """Added after the audit: an exploratory monthly weight rule before costs, at 1x and at 2x costs (the blocks of
    tests.T4.strategy.full and tests.T4.alpha_on_mkt_net_2x), and the break-even costs of its CER gain over
    buy-and-hold MKT (as tests.T4.breakeven_cost_bp), of its Sharpe ratio (as tests.T4.breakeven_cost_bp_sharpe) and
    of its alpha on MKT."""
    strat, bh, _ = monthly_strategy(res)
    y = res["y"].to_numpy()

    def cer_gain(cost):                                    # as in predictive_test
        return cer(strat(cost)) - cer(bh(cost))

    def own(cost):
        return sharpe(strat(cost), ANN_M)

    def alpha(cost):
        return alpha_reg(strat(cost), y, ANN_M, NW_ALPHA_M)["alpha_ann"]
    blk = breakeven_block({"cer_gain_vs_buy_and_hold": (cer_gain, 0.5), "sharpe": (own, 5.0),
                           "alpha_on_mkt": (alpha, 5.0)})
    if not (_same(blk["breakeven_cost_bp"]["cer_gain_vs_buy_and_hold"], t["breakeven_cost_bp_cer_gain"])
            and _same(blk["breakeven_cost_bp"]["sharpe"], t["breakeven_cost_bp_sharpe"])):
        raise RuntimeError("break-even costs differ from predictive_test")
    return {"added_after_audit": "2027-01-02", "costs": MONTHLY_COSTS_TEXT,
            "strategy_full_sample": t["strategy"]["full"], "alpha_on_mkt_net_2x": t["alpha_on_mkt_net_2x"], **blk}


def exploratory_svxy(c, fd, nav, cal) -> tuple[dict, pd.DataFrame]:
    days, ex, lag2, _, _ = svxy_panel(c, fd, nav, cal)
    bh = bh_returns(ex, COST_SVXY)
    sh_bh = sharpe(bh, ANN_D)
    out = {}
    ser = pd.DataFrame(index=days)

    def rule_summary(pos):
        net, dpos = rule_returns(pos, ex, COST_SVXY)
        gross, _ = rule_returns(pos, ex, 0.0)
        a = alpha_reg(net, bh, ANN_D, NW_T5_ALPHA)
        return {"sharpe_net": sharpe(net, ANN_D), "sharpe_gross": sharpe(gross, ANN_D),
                "sharpe_diff_vs_buy_and_hold_net": sharpe(net, ANN_D) - sh_bh,
                "alpha_on_svxy_ann": a["alpha_ann"], "alpha_t": a["alpha_t"],
                "share_days_invested": float(pos.mean()), "switches_per_year": float(dpos.sum() / (len(pos) / ANN_D)),
                "max_drawdown": max_drawdown(net), "n_days": int(len(pos))}, net

    # 1) VIX term structure: level, slope, curvature of (VIX9D, VIX, VIX3M, VIX6M) at the close of s-2
    ts = lag2[["VIX9D", "VIX", "VIX3M", "VIX6M"]]
    lvl = ts.mean(axis=1)
    slope = ts["VIX6M"] - ts["VIX9D"]
    curv = (ts["VIX"] + ts["VIX3M"]) - (ts["VIX9D"] + ts["VIX6M"])
    Z = pd.concat([lvl, slope, curv], axis=1)
    Z = (Z - Z.mean()) / Z.std(ddof=1)
    X = np.column_stack([np.ones(len(days)), Z.to_numpy()])
    b, se, t, r2 = nw_ols(ex, X, NW_DAILY)
    out["term_structure_regression"] = {
        "what": "SVXY excess return of day s on z-scored level (mean of VIX9D, VIX, VIX3M, VIX6M), slope (VIX6M - "
                "VIX9D) and curvature (VIX + VIX3M - VIX9D - VIX6M) at the close of s-2; in-sample, full-sample "
                "z-scores, NW 5 lags",
        "coef_daily_per_sd": {"ts_level_factor": float(b[1]), "ts_slope_factor": float(b[2]),
                              "ts_curvature_factor": float(b[3])},
        "t": {"ts_level_factor": float(t[1]), "ts_slope_factor": float(t[2]), "ts_curvature_factor": float(t[3])},
        "r2": float(r2),
        "n_days": int(len(days)), "sample": span(days)}
    pos_slope = (slope > 0).astype(float).to_numpy()
    out["rule_hold_if_vix6m_above_vix9d"], net_slope = rule_summary(pos_slope)
    out["rule_hold_if_vix6m_above_vix9d"]["costs_2x_and_breakeven"] = svxy_rule_costs(
        pos_slope, ex, out["rule_hold_if_vix6m_above_vix9d"])
    ser["EXP_pos_vix6m_gt_vix9d"], ser["EXP_net_vix6m_gt_vix9d"] = pos_slope, net_slope

    # 2) VVIX/VIX and SKEW for SVXY (univariate daily regressions, in-sample)
    for name, z in {"vvix_over_vix": lag2["VVIX"] / lag2["VIX"], "skew": lag2["SKEW"]}.items():
        zz = ((z - z.mean()) / z.std(ddof=1)).to_numpy()
        b, se, t, r2 = nw_ols(ex, np.column_stack([np.ones(len(zz)), zz]), NW_DAILY)
        out[f"{name}_regression_svxy"] = {"what": f"SVXY excess return of day s on z-scored {name} at the close of "
                                                  "s-2; in-sample, NW 5 lags",
                                          "coef_daily_per_sd": float(b[1]), "t": float(t[1]), "r2": float(r2),
                                          "n_days": int(len(zz))}

    # 3) expiry-week rule
    pos_exp = expiry_week_days(days, cal).astype(float)
    out["rule_hold_only_in_monthly_expiry_weeks"], net_exp = rule_summary(pos_exp)
    out["rule_hold_only_in_monthly_expiry_weeks"]["what"] = (
        "hold SVXY over the sessions of the Monday-to-Friday week that contains the monthly SPX option expiry (third "
        "Friday, or the session before it), else cash; 5 bp per side")
    out["rule_hold_only_in_monthly_expiry_weeks"]["costs_2x_and_breakeven"] = svxy_rule_costs(
        pos_exp, ex, out["rule_hold_only_in_monthly_expiry_weeks"])
    ser["EXP_pos_expiry_week"], ser["EXP_net_expiry_week"] = pos_exp, net_exp
    out["buy_and_hold_svxy_sharpe_net"] = sh_bh
    return out, ser


def exploratory_monthly(m, y, mkt_d) -> tuple[dict, dict]:
    specs = {
        "t4_with_vix_of_last_session": (m["vrp_vix_L"].loc["1990-01":"2026-09"], T4_FIRST, T4_LAST, T4_POST,
                                        "T4 with VIX of the month's last session (16:15 ET close, after the 16:00 "
                                        "equity close, posted in the evening: not tradable at that close); RV as T4"),
        "vvix_over_vix_next_month_mkt": (m["vvix_vix_P"].loc["2006-03":"2026-09"], T6_FIRST, T6_LAST, None,
                                         "VVIX/VIX at the session before the month's last session; expanding OLS from "
                                         "2006-03, evaluation as T6"),
        "skew_next_month_mkt": (m["skew_P"].loc["1990-01":"2026-09"], T4_FIRST, T4_LAST, None,
                                "SKEW at the session before the month's last session; expanding OLS from 1990-01, "
                                "evaluation as T4"),
    }
    out, frames = {}, {}
    for k, (x, first, last, post, what) in specs.items():
        res = expanding_oos(x, y, first, last)
        t = predictive_test(res, mkt_d, post, full=False)
        d = pd.DataFrame({"x": x.astype(float)})
        d["y1"] = y.reindex(d.index + 1).to_numpy()
        d = d.dropna()
        d = d[d.index + 1 <= pd.Period(last, "M")]
        b, se, tt, r2 = nw_ols(d["y1"].to_numpy(), np.column_stack([np.ones(len(d)), d["x"].to_numpy()]), NW_CW)
        s = t["strategy"]["full"]
        out[k] = {"what": what, "oos": t["oos"],
                  "in_sample_slope_t_nw3": float(tt[1]), "in_sample_r2": float(r2), "in_sample_n_pairs": int(len(d)),
                  "share_months_positive_expanding_slope": t["expanding_slope"]["share_months_positive"],
                  "cer_gain_net_1x": s["net_1x"]["cer_gain_ann_vs_buy_and_hold"], "sharpe_net_1x": s["net_1x"]["sharpe"],
                  "alpha_on_mkt_net_1x": t["alpha_on_mkt_net_1x"]["alpha_ann"],
                  "alpha_t": t["alpha_on_mkt_net_1x"]["alpha_t"],
                  "costs_2x_and_breakeven": monthly_rule_costs(res, t)}        # added after the audit
        frames[k] = res
    return out, frames


# ----------------------------------------------------------------------------- output helpers
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        x = float(o)
        return float(f"{x:.6g}") if np.isfinite(x) else None
    if isinstance(o, pd.Period):
        return str(o)
    if isinstance(o, pd.Timestamp):
        return o.strftime("%Y-%m-%d")
    return o


PUBLIC_ROUNDING = ("Worst-day, worst-week and worst-month values are given to 3 significant digits in this public "
                   "copy. Full values are in the private copy or can be recomputed from the private series.")


def round3(x):
    """3 significant digits for a finite float, float(format(x, '.3g')); ints, bools, None and strings unchanged."""
    return float(format(x, ".3g")) if isinstance(x, float) and np.isfinite(x) else x


def public_copy(doc: dict) -> dict:
    """The document as written to results/ (round-4 review, 2027-01-02). round3 is applied to every float under a key
    that starts with 'worst_' (also inside a dict or list under that key) and to the floats of a list whose first
    element is a string that starts with 'worst_'. No text of this document states a worst value, so texts are left
    as they are. The fixed key 'public_rounding' is added after 'public_content'. Returns a new document."""
    def every(o):
        if isinstance(o, dict):
            return {k: every(v) for k, v in o.items()}
        if isinstance(o, list):
            return [every(v) for v in o]
        return round3(o)

    def walk(o):
        if isinstance(o, dict):
            return {k: every(v) if str(k).startswith("worst_") else walk(v) for k, v in o.items()}
        if isinstance(o, list):
            row = bool(o) and isinstance(o[0], str) and o[0].startswith("worst_")
            return [round3(v) if row and isinstance(v, float) else walk(v) for v in o]
        return o
    out = {}
    for k, v in walk(doc).items():
        if k != "public_rounding":
            out[k] = v
        if k == "public_content":
            out["public_rounding"] = PUBLIC_ROUNDING
    out.setdefault("public_rounding", PUBLIC_ROUNDING)
    return out


def monthly_to_frame(res: pd.DataFrame, m: pd.DataFrame, prefix: str, cost: float) -> pd.DataFrame:
    """Monthly series placed on the last session of the target month (when the month's return is realized)."""
    strat, bh, dw = monthly_strategy(res)
    idx = dt_index(m["L"].reindex(res.index).to_numpy())
    return pd.DataFrame({f"{prefix}_x_decision": res["x"].to_numpy(), f"{prefix}_forecast": res["forecast"].to_numpy(),
                         f"{prefix}_prevailing_mean": res["prevailing_mean"].to_numpy(),
                         f"{prefix}_slope": res["slope"].to_numpy(), f"{prefix}_weight": res["weight"].to_numpy(),
                         f"{prefix}_mkt_excess": res["y"].to_numpy(), f"{prefix}_net_1x": strat(cost),
                         f"{prefix}_gross": strat(0.0), f"{prefix}_buy_and_hold": bh(cost)}, index=idx)


def gap_to_frame(contrib: pd.Series, m: pd.DataFrame, name: str) -> pd.DataFrame:
    """Per-target-month contribution to the strict-minus-inclusive R2 gap, placed on the last session of the target
    month (private series)."""
    idx = dt_index(m["L"].reindex(contrib.index).to_numpy())
    return pd.DataFrame({name: contrib.to_numpy()}, index=idx)


def training_window_check(r4, r4_incl, r6, r6_incl) -> dict:
    """Mechanical check of the training windows: at every forecast the strict window holds exactly one pair fewer
    than the inclusive one (the pair whose target month ends at the decision close)."""
    out = {"rule": TRAIN_WINDOWS["strict"], "sensitivity": TRAIN_WINDOWS["inclusive"]}
    for tid, s, i in (("T4", r4, r4_incl), ("T6", r6, r6_incl)):
        out[tid] = {"n_train_pairs_at_first_forecast_strict": int(s["n_train"].iloc[0]),
                    "n_train_pairs_at_first_forecast_inclusive": int(i["n_train"].iloc[0]),
                    "n_train_pairs_at_last_forecast_strict": int(s["n_train"].iloc[-1]),
                    "strict_is_inclusive_minus_one_pair_at_every_forecast":
                        bool(((i["n_train"] - s["n_train"]) == 1).all()),
                    "n_forecasts": int(len(s))}
    return out


def figures(t4res, t6res, t5ser, t4incl=None, t6incl=None) -> list:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    paths = []
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=False)
    for ax, (name, res, inc) in zip(axes, [("T4 VRP", t4res, t4incl), ("T6 COR3M", t6res, t6incl)]):
        y, f, pm = res["y"], res["forecast"], res["prevailing_mean"]
        cum = ((y - pm) ** 2 - (y - f) ** 2).cumsum()
        ax.plot(res.index.to_timestamp(how="end"), cum.to_numpy(), lw=1.2, label="registered (strict) window")
        if inc is not None:
            ci = ((inc["y"] - inc["prevailing_mean"]) ** 2 - (inc["y"] - inc["forecast"]) ** 2).cumsum()
            ax.plot(inc.index.to_timestamp(how="end"), ci.to_numpy(), lw=0.9, ls="--",
                    label="first run (inclusive) window, sensitivity")
            ax.legend(fontsize=7, loc="lower left")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_title(f"{name}: cumulative SSE(prevailing mean) minus SSE(model)")
    fig.tight_layout()
    p = private_figure("X2_T4_T6_cum_sse_diff.png")
    fig.savefig(p, dpi=110)
    plt.close(fig)
    paths.append(p)
    fig, ax = plt.subplots(figsize=(8, 4))
    for col, lab in [("T5_rule_net_1x", "rule, net"), ("T5_buy_and_hold_net", "buy-and-hold SVXY")]:
        ax.plot(t5ser.index, np.log10(np.cumprod(1 + t5ser[col].to_numpy())), lw=1.0, label=lab)
    ax.axvline(SVXY_HALF_LEVERAGE_FROM, color="grey", lw=0.8, ls=":")
    ax.set_title("T5: log10 growth of 1 (net excess returns)")
    ax.legend()
    fig.tight_layout()
    p = private_figure("X2_T5_wealth.png")
    fig.savefig(p, dpi=110)
    plt.close(fig)
    paths.append(p)
    return paths


# ----------------------------------------------------------------------------- main
def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    c, fd, fm, nav, cal = load_inputs()
    checks = {"calendar": calendar_checks(c, fd, nav, cal)}
    m, y = monthly_inputs(c, fd, fm, cal)
    mkt_d = fd["MKT"]

    # T4
    x4 = m["vrp"].loc["1990-01":"2026-09"]
    if x4.isna().any():
        raise RuntimeError("missing VRP input")
    r4 = expanding_oos(x4, y, T4_FIRST, T4_LAST, window="strict")
    t4 = predictive_test(r4, mkt_d, T4_POST)
    t4["criteria"] = criteria_predictive(t4, has_post=True)
    t4["inputs"] = {"decision_months_with_vix_asof_fill": [str(p) for p in m.loc["1990-01":"2026-09"].index[
                        m.loc["1990-01":"2026-09", "vix_P_asof_used"].to_numpy()]],
                    "first_pair_decision_month": "1990-01", "rv_window": "21 French daily MKT returns ending at the "
                    "session before the month's last session", "target": "French monthly MKT excess return of the "
                    "next calendar month", "training_window": TRAIN_WINDOWS["strict"]}
    r4_incl = expanding_oos(x4, y, T4_FIRST, T4_LAST, window="inclusive")
    t4["sensitivity_inclusive_window"], gap4 = window_sensitivity(r4_incl, r4, mkt_d, T4_POST)

    # T6
    x6 = m["cor3m_P"].loc["2006-01":"2026-09"]
    if x6.isna().any():
        raise RuntimeError("missing COR3M input")
    r6 = expanding_oos(x6, y, T6_FIRST, T6_LAST, window="strict")
    t6 = predictive_test(r6, mkt_d, None)
    t6["criteria"] = criteria_predictive(t6, has_post=False)
    t6["inputs"] = {"decision_months_with_cor3m_asof_fill": [str(p) for p in m.loc["2006-01":"2026-09"].index[
                        m.loc["2006-01":"2026-09", "cor3m_P_asof_used"].to_numpy()]],
                    "first_pair_decision_month": "2006-01",
                    "target": "French monthly MKT excess return of the next calendar month",
                    "training_window": TRAIN_WINDOWS["strict"]}
    r6_incl = expanding_oos(x6, y, T6_FIRST, T6_LAST, window="inclusive")
    t6["sensitivity_inclusive_window"], gap6 = window_sensitivity(r6_incl, r6, mkt_d, None)
    checks["training_window"] = training_window_check(r4, r4_incl, r6, r6_incl)
    if (int(r4["n_train"].iloc[0]), int(r6["n_train"].iloc[0])) != (58, 34):     # the counts quoted in the texts
        raise RuntimeError("first-forecast pair counts differ from the documented 58 (T4) and 34 (T6)")

    # T5
    t5, t5ser = t5_test(c, fd, nav, cal, rng)
    checks["svxy_nav_vs_uvxy_implied"] = svxy_consistency(nav)
    checks["t5_influence_of_flagged_nav_days"] = t5_influence(
        t5ser, checks["svxy_nav_vs_uvxy_implied"]["dates_abs_deviation_gt_5pct"])

    # exploratory
    exp_d, exp_ser = exploratory_svxy(c, fd, nav, cal)
    exp_m, exp_frames = exploratory_monthly(m, y, mkt_d)

    # private series
    daily = pd.concat([t5ser, exp_ser], axis=1)
    monthly = pd.concat([monthly_to_frame(r4, m, "T4", COST_MKT), monthly_to_frame(r6, m, "T6", COST_MKT),
                         monthly_to_frame(exp_frames["t4_with_vix_of_last_session"], m, "EXP_T4_vixL", COST_MKT),
                         monthly_to_frame(r4_incl, m, "SENS_T4_inclusive_window", COST_MKT),
                         monthly_to_frame(r6_incl, m, "SENS_T6_inclusive_window", COST_MKT),
                         gap_to_frame(gap4, m, "SENS_T4_r2_gap_contribution_strict_minus_inclusive"),
                         gap_to_frame(gap6, m, "SENS_T6_r2_gap_contribution_strict_minus_inclusive")],
                        axis=1)
    series = daily.join(monthly, how="outer").sort_index()
    series.index.name = "date"
    sp = private_path(SERIES_NAME)
    series.to_parquet(sp)
    figs = figures(r4, r6, t5ser, r4_incl, r6_incl)

    doc = build_json(t4, t5, t6, exp_d, exp_m, checks, r4, r6, sp, figs, time.time() - t0)
    txt = json.dumps(public_copy(clean(doc)), indent=1, allow_nan=False, ensure_ascii=False)
    if chr(0x2013) in txt or chr(0x2014) in txt:
        raise RuntimeError("en or em dash in the public JSON")
    OUT_JSON.write_text(txt + "\n")
    print_summary(t4, t5, t6)
    print_exploratory_costs(exp_d, exp_m)
    print(f"largest contribution to the strict-minus-inclusive R2 gap (private detail): T4 "
          f"{gap4.attrs['largest_contribution_target_month']}, T6 {gap6.attrs['largest_contribution_target_month']}")
    print(f"wrote {rel(OUT_JSON)} and {rel(sp)} in {time.time() - t0:.1f} s")


def build_json(t4, t5, t6, exp_d, exp_m, checks, r4, r6, sp, figs, secs) -> dict:
    def entry(tid, t, res, post):
        o = t["oos"]
        return {"id": tid, "family": "T", "predicted_sign": "positive",
                "primary_statistic": "Campbell-Thompson out-of-sample R2 against the prevailing mean (unrestricted "
                                     "forecasts), Clark-West one-sided p with Newey-West 3 lags",
                "estimate": o["full"]["r2_os"], "t_stat": o["full"]["clark_west_t"],
                "p_one_sided": o["full"]["clark_west_p_one_sided"], "n_obs": o["full"]["n_months"],
                "sample": o["full"]["sample"], "halves": {k: o[k] for k in ("first_half", "second_half")},
                "post_publication": o.get("post_publication") if post else None,
                "strategy": t["strategy"], "alpha_on_mkt_net_1x": t["alpha_on_mkt_net_1x"],
                "alpha_on_mkt_net_2x": t["alpha_on_mkt_net_2x"],
                "breakeven_cost_bp": t["breakeven_cost_bp_cer_gain"],
                "breakeven_cost_bp_note": "per-side cost at which the CER gain over buy-and-hold MKT reaches zero "
                                          "(null if negative at zero cost); the R2_OS itself has no cost dimension",
                "breakeven_cost_bp_sharpe": t["breakeven_cost_bp_sharpe"],
                "weights": t["weights"], "expanding_slope": t["expanding_slope"], "sse_difference": t["sse_difference"],
                "risk_net_1x": t["risk_net_1x"], "risk_buy_and_hold_mkt": t["risk_buy_and_hold_mkt"],
                "criteria": t["criteria"], "inputs": t["inputs"],
                "training_window": TRAIN_WINDOWS["strict"],
                "sensitivity_inclusive_window": t["sensitivity_inclusive_window"],
                "label_implied_by_prereg": implied_label(o["full"]["clark_west_p_one_sided"]),
                "notes": predictive_note(t, post)}

    n4, n6 = int(r4["n_train"].iloc[0]), int(r6["n_train"].iloc[0])
    k4, k6 = pd.Period(T4_FIRST, "M") - 3, pd.Period(T6_FIRST, "M") - 3   # last training decision month (strict)
    e4 = entry("T4", t4, r4, True)
    e4["rule"] = ("At the last session of each month: VRP = (VIX/100)^2/12 minus the sum of the 21 squared French daily "
                  "MKT returns, both dated at the session before. Expanding OLS of next-month French MKT excess return "
                  "on VRP, on the pairs whose target month ended before the decision date (pairs from 1990-01; first "
                  f"forecast {T4_FIRST} from {n4} pairs, decision months 1990-01 to {k4}). Weight = forecast / (2 x "
                  "expanding variance of monthly MKT excess returns over the same window), clipped to [0, 1.5]. "
                  "Costs 1 bp per side per unit weight change; leverage financed at RF.")
    e6 = entry("T6", t6, r6, False)
    e6["rule"] = ("At the last session of each month: COR3M of the session before. Expanding OLS of next-month French "
                  "MKT excess return on COR3M, on the pairs whose target month ended before the decision date (pairs "
                  f"from 2006-01; first forecast {T6_FIRST} from {n6} pairs, decision months 2006-01 to {k6}, within "
                  "the first 36 months of data). Weight rule and costs as T4.")
    p = t5["primary"]
    e5 = {"id": "T5", "family": "T", "predicted_sign": "positive",
          "rule": "Hold SVXY (NAV return) from the close of t to the close of t+1 if VIX3M(t-1)/VIX(t-1) > 1, else cash "
                  "at the French RF. 5 bp per side; buy-and-hold SVXY pays one entry cost.",
          "primary_statistic": p["statistic"], "estimate": p["estimate"],
          "t_stat": p["t_stat_estimate_over_bootstrap_sd"], "p_one_sided": p["p_one_sided_bootstrap_centred"],
          "n_obs": p["n_days"], "sample": p["sample"], "bootstrap": p["bootstrap"], "bootstrap_sd": p["bootstrap_sd"],
          "by_cost": t5["by_cost"], "halves": t5["halves"], "leverage_regimes": t5["leverage_regimes"],
          "leverage_regimes_note": T5_REGIME_NOTE,
          "breakeven_cost_bp": t5["breakeven_cost_bp_sharpe_diff"],
          "breakeven_cost_bp_rule_sharpe": t5["breakeven_cost_bp_rule_sharpe"],
          "risk_rule_net_1x": t5["risk_rule_net_1x"], "risk_buy_and_hold_net": t5["risk_buy_and_hold_net"],
          "trading": t5["trading"], "criteria": t5["criteria"],
          "rf_carried_forward_days": t5["rf_carried_forward_days"],
          "label_implied_by_prereg": implied_label(p["p_one_sided_bootstrap_centred"]),
          "notes": t5_note(t5)}
    return {
        "prefix": "X2",
        "title": "Round 4 group X2: effective temperature (implied versus realized variance) and implied correlation",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime_seconds": secs,
        "prereg": "report/PREREG_round4.md (tests T4, T5, T6; clarifications 1, 8, 9, 14, 15)",
        "script": rel(Path(__file__)),
        "private_outputs": [rel(sp)] + [rel(f) for f in figs],
        "inputs": ["data/clean/cboe_indices_d.parquet (VIX, VIX9D, VIX3M, VIX6M, VVIX, SKEW, COR3M)",
                   "data/clean/factors_d.parquet (MKT, RF)", "data/clean/factors_m.parquet (MKT)",
                   "data/clean/etf_nav_d.parquet (SVXY for returns; UVXY only for a NAV consistency check)",
                   "NYSE sessions: nyse_sessions() in src/fetch_cboe_indices.py (calendar only)"],
        "attribution": ATTRIBUTION,
        "public_content": "statistics only: no series, no values keyed by date, no index, NAV or price levels",
        "conventions": {
            "timing": "Cboe closes of t-1 for a decision at the close of t; monthly decisions at the last session of the "
                      "month with inputs of the session before (clarification 9)",
            "training_window": "T4, T6 and the exploratory monthly analyses: " + TRAIN_WINDOWS["strict"],
            "returns": "strategy excess return of period t+1 = w_t (r_{t+1} - RF_{t+1}) - costs; MKT is already an "
                       "excess return; SVXY NAV price returns (no distributions); RF carried forward after 2026-10-30",
            "costs": "per-side cost x |change in weight| at each rebalance, first entry from cash included; buy-and-hold "
                     "pays one entry cost",
            "borrow": "none of the X2 rules holds a short position (T4 and T6 weights are in [0, 1.5], T5 is long SVXY "
                      "or cash), so no borrow cost applies",
            "sharpe": "mean / sd (ddof 1) of net excess returns x sqrt(252) daily, sqrt(12) monthly",
            "cer": "12 x (mean - (gamma/2) var) of monthly excess returns, gamma 2, var ddof 1; gain = strategy minus "
                   "buy-and-hold MKT over the same months",
            "newey_west": "Bartlett kernel, no small-sample correction; lags: Clark-West 3, monthly alpha 3, T5 alpha 5",
            "p_values": "one-sided in the predicted (positive) direction; normal approximation for t; T5 from the "
                        "centred bootstrap (share of draws with resampled minus full-sample statistic >= full-sample "
                        "statistic)",
            "halves": "first floor(n/2) observations, then the rest",
            "max_drawdown": "compounded net excess returns (daily for T5, monthly for T4 and T6)",
            "holm": "not applied here (criterion 1 is applied by the audit); raw one-sided p reported",
        },
        "revision_after_verification": revision_block(e4, e6),
        "added_after_audit": ADDED_AFTER_AUDIT,
        "tests": {"T4": e4, "T5": e5, "T6": e6},
        "exploratory_no_claims": {"note": "exploratory, no claims, not part of any family; the monthly analyses use "
                                          "the registered (strict) training window", **exp_d, **exp_m},
        "checks": checks,
        "interpretations": INTERPRETATIONS,
        "deviations": DEVIATIONS,
        "data_issues": DATA_ISSUES,
        "literature": LITERATURE,
    }


def revision_block(e4: dict, e6: dict) -> dict:
    """What changed after the independent verification, with the first run's numbers next to the new primary."""
    def pair(e):
        s = e["sensitivity_inclusive_window"]
        return {"registered_strict_window": {"n_train_pairs_at_first_forecast":
                                             e["expanding_slope"]["n_train_pairs_at_first_forecast"],
                                             "r2_os": e["estimate"], "clark_west_t": e["t_stat"],
                                             "clark_west_p_one_sided": e["p_one_sided"]},
                "first_run_inclusive_window": {"n_train_pairs_at_first_forecast": s["n_train_pairs_at_first_forecast"],
                                               "r2_os": s["r2_os"], "clark_west_t": s["clark_west_t"],
                                               "clark_west_p_one_sided": s["clark_west_p_one_sided"]}}
    return {
        "date": "2027-01-02",
        "trigger": "independent verification (experiments/X2V_verify.py, results/X2V_verify.json), two major issues",
        "change": "T4 and T6 (and the exploratory monthly analyses): the expanding regression, the prevailing mean and "
                  "the variance of the weight rule now leave out the pair whose target month is the decision month "
                  "itself (its return ends at the decision close). T5 and all costs, samples and thresholds are "
                  "unchanged.",
        "why": "the prereg defines 'expanding' as estimated only on data before the decision date, and clarification 9 "
               "dates every input at the session before the decision; the first run's window used a return that ends "
               "at the decision close. The test table's 'first 60 (36) months training' fixes where the evaluation "
               "starts (1995-01, 2009-01), which is unchanged. The reading was decided on the prereg text; it lowers "
               "both R2_OS and changes no label.",
        "first_run_numbers": "kept in tests.T4.sensitivity_inclusive_window and tests.T6.sensitivity_inclusive_window",
        "T4": pair(e4),
        "T6": pair(e6),
        "not_changed": "minor verification issues (criterion 3 reading, criterion 4 on French MKT, CER and skewness "
                       "conventions, forecast-restriction and weight-variance sensitivities): no change was asked for; "
                       "both criterion-3 readings stay in the output",
    }


T5_REGIME_NOTE = ("Added after the audit (2027-01-02): each leverage regime now has the centred one-sided bootstrap p "
                  "of its Sharpe difference, with the primary settings (paired stationary bootstrap, mean block 21, "
                  "5,000 draws, seed 20270102; each regime has its own generator with that seed and resamples only its "
                  "own days). Reported, not scored: criterion 2 uses the halves.")

ADDED_AFTER_AUDIT = {
    "date": "2027-01-02",
    "trigger": "round-4 audit (results/X_round4_summary.json, completeness_gaps): the prereg asks that every net "
               "result is also shown at twice the costs, with its break-even cost, and it reports T5 separately for "
               "its two leverage regimes",
    "added": [
        "tests.T5.leverage_regimes: for each regime the centred one-sided bootstrap p of its Sharpe difference "
        "(p_one_sided_bootstrap_centred, with bootstrap_sd, t_stat_estimate_over_bootstrap_sd and bootstrap), with the "
        "primary settings: paired stationary bootstrap, mean block 21, 5,000 draws, seed 20270102. Each regime has "
        "its own generator with that seed and resamples only its own days. tests.T5.leverage_regimes_note says so.",
        "exploratory_no_claims: a costs_2x_and_breakeven block for each of the five net results that had neither "
        "(rule_hold_if_vix6m_above_vix9d, rule_hold_only_in_monthly_expiry_weeks, t4_with_vix_of_last_session, "
        "vvix_over_vix_next_month_mkt, skew_next_month_mkt): results before costs, at 1x and at 2x costs with the "
        "definitions of tests.T5.by_cost (SVXY rules) and tests.T4.strategy (monthly weight rules), and break-even "
        "costs, with the reason for each null.",
    ],
    "borrow": "no X2 rule holds a short position, so there is no borrow at 1x or at 2x; doubling the costs doubles the "
              "per-side trading cost only, as in the primary tests",
    "not_changed": "every field that was in this file before is unchanged (compared by script after the offline "
                   "re-run; only generated_utc and runtime_seconds differ). No test, sample, cost, criterion or label "
                   "changed. The regime p-values are reported, not scored: criterion 2 of T5 uses the halves.",
    "verification": "experiments/X2V_verify.py is unchanged and does not check these fields. A one-off cross-check "
                    "with its functions (not kept in the repository) agreed: regime p 0.874 and 0.677 with its own "
                    "bootstrap generator, the same up to Monte Carlo noise; every other added number to rounding.",
}

INTERPRETATIONS = [
    "T4, T6: the expanding variance in the weight rule is the sample variance (ddof 1) of the monthly MKT excess "
    "returns of the regression's own training window (target months from the first pair to the last month that ended "
    "before the decision date), as for the prevailing mean (clarification 9).",
    "T4, T6: the Campbell-Thompson out-of-sample R2 is computed on unrestricted forecasts (no truncation of negative "
    "forecasts and no sign restriction on the slope), since the prereg names none; the weight rule clips at 0 anyway.",
    "T4, T6: 'expanding' follows the prereg notation (estimated only on data before the decision date) and "
    "clarification 9 (inputs dated at the session before the decision): at the decision close of month m the window "
    "holds the pairs whose target month ended before the decision date (target months up to m-1). The pair whose "
    "target month is m itself ends at the decision close and is left out. The first forecast uses 58 pairs for T4 "
    "(decision months 1990-01 to 1994-10) and 34 for T6 (2006-01 to 2008-10); the test table's 'first 60 (36) months "
    "training' are the data months before the first evaluation month. The first run also held the pair that ends at "
    "the decision close (59 and 35 pairs); that window is reported only as a sensitivity.",
    "T4, T6: certainty-equivalent returns use excess returns; buy-and-hold MKT has weight 1 and one entry cost.",
    "T4, T6: monthly alpha regressions use Newey-West with 3 lags (the prereg fixes no lag for them).",
    "T4, T6: break-even cost is computed on the CER gain over buy-and-hold MKT, the cost-dependent statistic the "
    "prereg reports with the primary; the Sharpe-based break-even is also given.",
    "T4, T6: the worst day comes from a daily version with the month's weight held constant inside the month (an "
    "approximation); max drawdown and skewness use the monthly net returns.",
    "T5: the t-statistic is the estimate divided by the standard deviation of the bootstrap distribution "
    "(descriptive); the p-value is the centred bootstrap p of clarification 14.",
    "T5: the leverage regimes split by return date: returns dated 2011-10-04 to 2018-02-27 and from 2018-02-28.",
    "Exploratory expiry-week rule: the monthly SPX option expiry of clarification 5 (third Friday, or the session "
    "before it) defines the week.",
]

DEVIATIONS = [
    {"item": "T4 and T6 computed twice",
     "what": "the first run's training window also held the pair whose target month ends at the decision close (59 "
             "and 35 pairs at the first forecast). After the independent verification flagged it, the primary "
             "statistics were recomputed once with the window the prereg defines (58 and 34 pairs); the first run's "
             "numbers stay in the output as a labelled sensitivity (tests.T4.sensitivity_inclusive_window, "
             "tests.T6.sensitivity_inclusive_window, revision_after_verification)",
     "why": "the prereg says each test is run once; the second computation corrects an implementation error against "
            "the prereg's own definition of 'expanding' (data before the decision date) and clarification 9. The "
            "reading was decided on the prereg text, not on the results: it lowers both R2_OS and changes no label. "
            "Nothing else (samples, costs, thresholds, T5) was changed"},
    {"item": "criterion 4 for T4 and T6",
     "what": "alpha is measured on French MKT, not on SPY",
     "why": "clarification 2 makes French MKT the traded series of T4 and T6; SPY NAV starts in 2003-12, after the T4 "
            "evaluation start; the group task also asks for alpha on MKT"},
    {"item": "criterion 3 for T4, T5 and T6",
     "what": "scored as: the primary-type statistic and the rule's own net Sharpe both positive at 2x costs (T4, T6: "
             "CER gain over buy-and-hold MKT and net Sharpe; T5: Sharpe difference and rule Sharpe); the literal "
             "Sharpe-only reading is reported next to it",
     "why": "the T4 and T6 primary (out-of-sample R2) has no cost dimension and a long-only timing rule has a positive "
            "Sharpe ratio almost by construction, so the literal reading alone says little; both readings are given"},
    {"item": "missing index closes on a decision date",
     "what": "the last earlier close is used: VIX for the T4 decision of 1997-11 (the close of the session before the "
             "month's last session is missing) and COR3M for one decision month in the T6 training window (2008-09)",
     "why": "the value dated at the session before is missing in the clean Cboe panel; the last earlier close is the "
            "value known at the decision time"},
    {"item": "added diagnostic (no test, no claim)",
     "what": "checks.svxy_nav_vs_uvxy_implied compares SVXY NAV returns with UVXY-implied returns, and "
             "checks.t5_influence_of_flagged_nav_days recomputes the T5 statistic without the one flagged day",
     "why": "a data check made before any T5 statistic was computed found one SVXY NAV print that the fund's -1x "
            "mandate cannot explain; the one-day influence diagnostic was added after the T5 result had been seen, "
            "only to show whether that print drives it. The primary statistic, sample and costs are unchanged"},
]

DATA_ISSUES = [
    "SVXY NAV: on one day (2018-02-06) the NAV return is far from the return implied by UVXY, the 2x long fund on the "
    "same futures index; every other day agrees closely (checks.svxy_nav_vs_uvxy_implied). It follows the 2018-02-05 "
    "volatility spike, when both funds had to rebalance very large positions, so it may be a real fund return; it is "
    "left as printed. The T5 rule is in cash that day, so it lifts buy-and-hold SVXY only; leaving the day out does not "
    "change the sign of the T5 primary statistic (checks.t5_influence_of_flagged_nav_days, a diagnostic).",
    "SVXY changed from -1x to -0.5x on 2018-02-28; the two regimes are reported separately.",
    "Issuer NAV files carry no distributions, so SVXY returns are price returns (clarification 1).",
    "French daily MKT and RF in the clean file have a precision of 0.0001 (RF is 0.0000, 0.0001 or 0.0002 per day "
    "since 2011); this adds rounding noise to daily excess returns and to the 21-day realized variance.",
    "French daily data end on 2026-10-30; T5 carries the last daily RF forward for 2026-11 and 2026-12.",
    "COR3M before its 2021 launch is a Cboe back-calculation (close-only rows until 2021-04); most of the T6 "
    "evaluation uses back-calculated values, whose index design post-dates the data.",
    "VIX9D and VIX6M are back-calculated and close-only before late 2013; VVIX is back-calculated before 2012 with many "
    "missing days in 2006 (exploratory only).",
    "The research cleaning of cboe_indices_d removes spike-and-revert prints using the next day (not real time). No VIX, "
    "VIX3M or COR3M close was removed by that rule; one VIX9D close (2019-09-23) and two VVIX closes in 2006 were, which "
    "touches the exploratory analyses only.",
    "Cboe index closes are 16:15 ET values posted in the evening; all primary tests use closes of t-1, so this does not "
    "matter for them. The exploratory T4 variant with VIX of the month's last session is not tradable at that close.",
]


def predictive_note(t: dict, post: bool) -> str:
    o, s = t["oos"], t["strategy"]["full"]
    a = t["alpha_on_mkt_net_1x"]
    txt = (f"Out-of-sample R2 {o['full']['r2_os']:.4f} (Clark-West t {o['full']['clark_west_t']:.2f}, one-sided p "
           f"{o['full']['clark_west_p_one_sided']:.3f}); halves {o['first_half']['r2_os']:.4f} and "
           f"{o['second_half']['r2_os']:.4f}")
    if post:
        txt += f"; post-publication part {o['post_publication']['r2_os']:.4f}"
    txt += (f". Weight rule: mean weight {t['weights']['mean']:.2f}, net Sharpe {s['net_1x']['sharpe']:.3f} against "
            f"{s['buy_and_hold_mkt_sharpe']:.3f} for buy-and-hold MKT, CER gain net "
            f"{s['net_1x']['cer_gain_ann_vs_buy_and_hold']:.4f} a year, alpha on MKT {a['alpha_ann']:.4f} a year "
            f"(t {a['alpha_t']:.2f}, beta {a['beta']:.2f}).")
    share = t["sse_difference"]["largest_single_month_share"]
    if share is not None:
        txt += f" The worst single month supplies {share:.2f} of the model's excess squared error."
    si = t.get("sensitivity_inclusive_window")
    if si:
        txt += (f" Registered (strict) training window, {t['expanding_slope']['n_train_pairs_at_first_forecast']} pairs "
                f"at the first forecast. Sensitivity with the first run's inclusive window "
                f"({si['n_train_pairs_at_first_forecast']} pairs): R2_OS {si['r2_os']:.4f} (Clark-West t "
                f"{si['clark_west_t']:.2f}, p {si['clark_west_p_one_sided']:.3f}), halves {si['r2_os_first_half']:.4f} "
                f"and {si['r2_os_second_half']:.4f}")
        if post:
            txt += f", post-publication part {si['r2_os_post_publication']:.4f}"
        txt += "; same label."
    return txt


def t5_note(t5: dict) -> str:
    p, bc, tr = t5["primary"], t5["by_cost"]["net_1x"], t5["trading"]
    return (f"Net Sharpe {bc['sharpe_rule']:.3f} for the rule against {bc['sharpe_buy_and_hold']:.3f} for buy-and-hold "
            f"SVXY: difference {p['estimate']:.3f} (centred bootstrap one-sided p {p['p_one_sided_bootstrap_centred']:.3f})."
            f" The rule is invested on {tr['share_days_invested']:.2f} of days and switches {tr['switches_per_year']:.1f} "
            f"times a year; its alpha on buy-and-hold SVXY is {bc['alpha_on_svxy']['alpha_ann']:.4f} a year (t "
            f"{bc['alpha_on_svxy']['alpha_t']:.2f}). The difference is negative in both halves and both leverage "
            f"regimes." if all(v["sharpe_diff_net"] < 0 for v in list(t5["halves"].values())
                               + list(t5["leverage_regimes"].values())) else
            f"Net Sharpe {bc['sharpe_rule']:.3f} for the rule against {bc['sharpe_buy_and_hold']:.3f} for buy-and-hold "
            f"SVXY: difference {p['estimate']:.3f} (centred bootstrap one-sided p {p['p_one_sided_bootstrap_centred']:.3f}).")


def print_summary(t4, t5, t6) -> None:
    for tid, t in (("T4", t4), ("T6", t6)):
        o = t["oos"]
        s = t["strategy"]["full"]
        print(f"{tid}: R2_OS {o['full']['r2_os']:.4f} CW t {o['full']['clark_west_t']:.2f} "
              f"p {o['full']['clark_west_p_one_sided']:.3f} | halves {o['first_half']['r2_os']:.4f} "
              f"{o['second_half']['r2_os']:.4f}"
              + (f" | post {o['post_publication']['r2_os']:.4f}" if "post_publication" in o else "")
              + f" | CER gain net {s['net_1x']['cer_gain_ann_vs_buy_and_hold']:.4f} Sharpe net {s['net_1x']['sharpe']:.3f}"
              f" BH {s['buy_and_hold_mkt_sharpe']:.3f} | alpha {t['alpha_on_mkt_net_1x']['alpha_ann']:.4f} "
              f"t {t['alpha_on_mkt_net_1x']['alpha_t']:.2f} | criteria {t['criteria']['criterion2_halves_ok']} "
              f"{t['criteria']['criterion3_2x_costs_ok']} {t['criteria']['criterion4_alpha_ok']}")
        si = t["sensitivity_inclusive_window"]
        print(f"    n_train first forecast {t['expanding_slope']['n_train_pairs_at_first_forecast']} (strict) | "
              f"inclusive-window sensitivity ({si['n_train_pairs_at_first_forecast']} pairs): R2_OS {si['r2_os']:.4f} "
              f"CW t {si['clark_west_t']:.2f} p {si['clark_west_p_one_sided']:.3f} | gap {si['r2_gap_strict_minus_inclusive']:.4f}"
              f" largest month share {si['largest_single_month_share_of_gap']:.2f}")
    p = t5["primary"]
    print(f"T5: Sharpe diff {p['estimate']:.3f} p_boot {p['p_one_sided_bootstrap_centred']:.3f} "
          f"t {p['t_stat_estimate_over_bootstrap_sd']:.2f} | rule {t5['by_cost']['net_1x']['sharpe_rule']:.3f} "
          f"BH {t5['by_cost']['net_1x']['sharpe_buy_and_hold']:.3f} | halves "
          f"{t5['halves']['first_half']['sharpe_diff_net']:.3f} {t5['halves']['second_half']['sharpe_diff_net']:.3f} | "
          f"criteria {t5['criteria']}")
    print("T5 leverage regimes (added after the audit): " + " | ".join(
        f"{k} diff {v['sharpe_diff_net']:.3f} p_boot {v['p_one_sided_bootstrap_centred']:.4f}"
        for k, v in t5["leverage_regimes"].items()))


def print_exploratory_costs(exp_d: dict, exp_m: dict) -> None:
    """Console summary of the blocks added after the audit (2x costs and break-even costs)."""
    for k, v in {**exp_d, **exp_m}.items():
        blk = v.get("costs_2x_and_breakeven") if isinstance(v, dict) else None
        if blk is None:
            continue
        if "by_cost" in blk:
            n2 = blk["by_cost"]["net_2x"]
            at2 = (f"2x: Sharpe {n2['sharpe_rule']:.3f} diff {n2['sharpe_diff']:.3f} "
                   f"alpha {n2['alpha_on_svxy']['alpha_ann']:.4f}")
        else:
            n2 = blk["strategy_full_sample"]["net_2x"]
            at2 = (f"2x: Sharpe {n2['sharpe']:.3f} CER gain {n2['cer_gain_ann_vs_buy_and_hold']:.4f} "
                   f"alpha {n2['alpha_on_mkt_ann']:.4f}")
        be = {n: (None if x is None else round(x, 1)) for n, x in blk["breakeven_cost_bp"].items()}
        print(f"exploratory {k}: {at2} | break-even bp {be}")


if __name__ == "__main__":
    main()
