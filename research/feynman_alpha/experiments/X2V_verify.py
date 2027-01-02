#!/usr/bin/env python3
"""X2V: independent verification of group X2 of round 4 (tests T4, T5, T6).

Written from the clean panels and the text of report/PREREG_round4.md (clarifications 1-15), before the
experiment script experiments/X2_volatility_premia.py was read. It re-implements every primary statistic,
runs the timing checks (one more session of lag, a signal one session too late, circular-shift placebos),
checks the mechanics, and scans the experiment's script and public JSON for compliance.

Inputs (data/clean/ only): cboe_indices_d (VIX, VIX3M, COR3M; VVIX and SKEW only for exploratory spot checks),
factors_d and factors_m (French MKT, RF),
etf_nav_d (SVXY NAV, used for returns only). NYSE sessions: nyse_sessions() in src/fetch_cboe_indices.py
(checked against the Cboe and French calendars).

Re-verification after the repair (2027-01-02): the experiment now uses the strict training window for T4 and T6
(pairs whose target month ended before the decision date) and keeps its first-run window as a labelled sensitivity.
This script was brought in line with that result: the agent's numbers it checks are the repaired ones
(AGENT_STRUCTURED); the strict window is compared with the agent's primary and the inclusive window with the agent's
sensitivity block; the exploratory monthly spot checks use the strict window (and now also cover VVIX/VIX and SKEW);
the record of the agent's re-run was refreshed. No statistic's implementation changed, and the T5 bootstrap draws
are the same (same seed and code). The list of changes is in the public JSON under "revision".

Public-copy rounding (round-4 review, 2027-01-02): the experiment's public JSON gives worst_* values to 3 significant
digits. So this script compares them after round3() of its reproduced value (equal means a match), and the expected
T5 worst day in AGENT_STRUCTURED is given to 3 significant digits. public_copy() applies the same rule to
results/X2V_verify.json and adds the key "public_rounding"; the private full copy is not rounded.

Outputs:
  results/X2V_verify.json                          statistics only
  data/private_results/X2V_verify_monthly.parquet  monthly series of this re-implementation (T4, T6; both windows)
  data/private_results/X2V_verify_daily.parquet    daily T5 series of this re-implementation
  data/private_results/X2V_verify_full.json        the same statistics plus private diagnostics

Run: python3 -B experiments/X2V_verify.py
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_terms import private_path, rel  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
from fetch_cboe_indices import nyse_sessions  # noqa: E402  (pure calendar function; nothing is fetched)

SEED = 20270102
CLEAN = ROOT / "data" / "clean"
T0 = time.time()

# ----------------------------------------------------------------------------- settings from the prereg
COST_MKT = 1e-4      # T4, T6: French MKT traded like SPY, 1 bp per side per unit of weight change
COST_SVXY = 5e-4     # T5: 5 bp per side
GAMMA = 2.0          # risk aversion of the weight rule and of the CER gain
W_MAX = 1.5
NW_CW = 3            # clarification 8: Clark-West statistics of T4 and T6, monthly
NW_ALPHA_M = 3       # monthly alpha regressions (same monthly lag)
NW_ALPHA_T5 = 5      # clarification 8: T5 alpha
B_BOOT = 5000
BLOCK = 21
N_PLACEBO = 200


# ----------------------------------------------------------------------------- generic statistics
def nw_ols(y: np.ndarray, X: np.ndarray, lags: int):
    """OLS with Newey-West (Bartlett) covariance, no small-sample correction. Returns (beta, se)."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    n = len(y)
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    u = y - X @ beta
    g = X * u[:, None]
    S = g.T @ g
    for j in range(1, lags + 1):
        w = 1.0 - j / (lags + 1.0)
        G = g[j:].T @ g[:-j]
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    return beta, np.sqrt(np.diag(V))


def nw_mean_t(f: np.ndarray, lags: int) -> float:
    """t-statistic of the mean of f with a Newey-West standard error."""
    f = np.asarray(f, float)
    b, se = nw_ols(f, np.ones((len(f), 1)), lags)
    return float(b[0] / se[0])


def p_upper(t: float) -> float:
    """One-sided p-value for a predicted positive statistic (normal approximation)."""
    return float(stats.norm.sf(t))


def sharpe(x: np.ndarray, periods: int) -> float:
    x = np.asarray(x, float)
    return float(np.mean(x) / np.std(x, ddof=1) * math.sqrt(periods))


def max_drawdown(x: np.ndarray) -> float:
    w = np.concatenate([[1.0], np.cumprod(1.0 + np.asarray(x, float))])
    return float(np.min(w / np.maximum.accumulate(w) - 1.0))


def skew(x: np.ndarray) -> float:
    return float(stats.skew(np.asarray(x, float), bias=True))


def stationary_indices(n: int, B: int, mean_block: int, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano stationary bootstrap indices (B x n), wrapping around the end of the sample."""
    p = 1.0 / mean_block
    idx = np.empty((B, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, size=B)
    for t in range(1, n):
        jump = rng.random(B) < p
        nxt = idx[:, t - 1] + 1
        nxt[nxt == n] = 0
        idx[:, t] = np.where(jump, rng.integers(0, n, size=B), nxt)
    return idx


def js(v):
    """JSON-safe scalar: NaN/inf -> None, numpy -> python."""
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        v = float(v)
        return None if not math.isfinite(v) else round(v, 6)
    return v


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return js(o)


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


# ----------------------------------------------------------------------------- data
def load():
    # VVIX and SKEW only for the exploratory spot checks
    cboe = pd.read_parquet(CLEAN / "cboe_indices_d.parquet", columns=["VIX", "VIX3M", "COR3M", "VVIX", "SKEW"])
    fd = pd.read_parquet(CLEAN / "factors_d.parquet", columns=["MKT", "RF"])
    fm = pd.read_parquet(CLEAN / "factors_m.parquet", columns=["MKT", "RF"])
    nav = pd.read_parquet(CLEAN / "etf_nav_d.parquet", columns=["SVXY"])
    ses = nyse_sessions("1989-01-01", "2026-12-31")
    # calendar checks: the Cboe panel and French daily file must sit on NYSE sessions
    cal = {
        "cboe_rows_not_sessions": int(len(cboe.index.difference(ses))),
        "sessions_without_cboe_row_1990_on": int(len(ses[ses >= cboe.index[0]].difference(cboe.index))),
        "french_rows_not_sessions_1989_on": int(len(fd.index[fd.index >= ses[0]].difference(ses))),
        "sessions_without_french_row": int(len(ses[(ses <= fd.index[-1])].difference(fd.index))),
        "etf_calendar_rows_not_sessions": int(len(nav.index.difference(ses))),
        "french_daily_last": str(fd.index[-1].date()),
        "french_monthly_last": str(fm.index[-1].to_period("M")),
    }
    return cboe, fd, fm, nav, ses, cal


# ----------------------------------------------------------------------------- T4 / T6 monthly machinery
def month_table(ses: pd.DatetimeIndex, lag: int) -> pd.DataFrame:
    """One row per calendar month: L = last session of the month (decision), S = the session `lag` sessions
    before L (input date). lag = 1 is the registered timing; 2 = one more session of lag; 0 = the decision
    session itself (too late)."""
    s = pd.Series(ses, index=ses)
    last = s.groupby(ses.to_period("M")).max()
    pos = ses.get_indexer(pd.DatetimeIndex(last.values))
    out = pd.DataFrame({"L": pd.DatetimeIndex(last.values), "S": ses[pos - lag]}, index=last.index)
    return out


def signal_t4(cboe, fd, ses, lag: int) -> pd.DataFrame:
    mt = month_table(ses, lag)
    vix_raw = cboe["VIX"].reindex(ses)
    vix = vix_raw.ffill()                            # last earlier close if the input date has none
    mkt = fd["MKT"].reindex(ses)
    rv21 = (mkt ** 2).rolling(21, min_periods=21).sum()
    S = pd.DatetimeIndex(mt["S"])
    mt["vix"] = vix.reindex(S).to_numpy()
    mt["vix_missing"] = vix_raw.reindex(S).isna().to_numpy()
    mt["rv21"] = rv21.reindex(S).to_numpy()
    mt["x"] = (mt["vix"] / 100.0) ** 2 / 12.0 - mt["rv21"]
    return mt


def signal_t6(cboe, ses, lag: int) -> pd.DataFrame:
    mt = month_table(ses, lag)
    raw = cboe["COR3M"].reindex(ses)
    first = raw.first_valid_index()
    ff = raw.ffill()
    ff[ff.index < first] = np.nan
    S = pd.DatetimeIndex(mt["S"])
    mt["x"] = ff.reindex(S).to_numpy()
    mt["x_missing"] = (raw.reindex(S).isna() & (S >= first)).to_numpy()
    return mt


def expanding_oos(x: pd.Series, y_next: pd.Series, first_dec: pd.Period, eval_start: pd.Period,
                  eval_end: pd.Period, inclusive: bool = False) -> pd.DataFrame:
    """x: signal by decision month k; y_next: target MKT excess return of month k+1, indexed by k.
    For target month T (decision month m = T-1) the regression uses pairs (x_k, y_{k+1}) with
    first_dec <= k and target month k+1 <= m-1 (strict: the target month ended before the decision date)
    or k+1 <= m (inclusive: the target month ends at the decision close)."""
    pairs = pd.DataFrame({"x": x, "y": y_next}).loc[first_dec:]
    rows = []
    T = eval_start
    while T <= eval_end:
        m = T - 1
        last_k = m - (1 if inclusive else 2)
        tr = pairs.loc[:last_k].dropna()
        xs, ys = tr["x"].to_numpy(), tr["y"].to_numpy()
        xb, yb = xs.mean(), ys.mean()
        dx = xs - xb
        b = float(dx @ (ys - yb) / (dx @ dx))
        a = yb - b * xb
        xm = pairs.at[m, "x"] if m in pairs.index else np.nan
        rows.append({"T": T, "m": m, "n_train": len(tr), "a": a, "b": b, "x_m": xm,
                     "fc": a + b * xm, "pm": yb, "var_y": float(np.var(ys, ddof=1)),
                     "y": pairs.at[m, "y"] if m in pairs.index else np.nan})
        T = T + 1
    return pd.DataFrame(rows).set_index("T")


def r2_os(df: pd.DataFrame) -> float:
    e1 = df["y"] - df["fc"]
    e0 = df["y"] - df["pm"]
    return float(1.0 - (e1 ** 2).sum() / (e0 ** 2).sum())


def clark_west(df: pd.DataFrame, lags: int = NW_CW):
    f = (df["y"] - df["pm"]) ** 2 - ((df["y"] - df["fc"]) ** 2 - (df["pm"] - df["fc"]) ** 2)
    t = nw_mean_t(f.to_numpy(), lags)
    return t, p_upper(t)


def weight_rule(df: pd.DataFrame) -> pd.Series:
    return (df["fc"] / (GAMMA * df["var_y"])).clip(lower=0.0, upper=W_MAX)


def strategy_monthly(df: pd.DataFrame, w: pd.Series, cost: float) -> pd.DataFrame:
    turn = (w - w.shift(1).fillna(0.0)).abs()        # first month pays the entry from cash
    gross = w * df["y"]
    return pd.DataFrame({"w": w, "turn": turn, "gross": gross, "net": gross - cost * turn,
                         "net2": gross - 2 * cost * turn, "bh": df["y"]})


def cer(x: np.ndarray, ddof: int = 0) -> float:
    x = np.asarray(x, float)
    return float(12.0 * (np.mean(x) - GAMMA / 2.0 * np.var(x, ddof=ddof)))


def cer_gain_at(st: pd.DataFrame, c: float) -> float:
    return cer((st["gross"] - c * st["turn"]).to_numpy()) - cer(st["bh"].to_numpy())


def breakeven_cer(st: pd.DataFrame):
    if cer_gain_at(st, 0.0) <= 0:
        return None
    hi = 1e-4
    while cer_gain_at(st, hi) > 0 and hi < 10:
        hi *= 2
    return 1e4 * optimize.brentq(lambda c: cer_gain_at(st, c), 0.0, hi, xtol=1e-12)


def breakeven_mean(gross: np.ndarray, turn: np.ndarray):
    """Per-side cost (bp) at which the mean net excess return (so the Sharpe ratio) is zero."""
    mg, mt = float(np.mean(gross)), float(np.mean(turn))
    if mg <= 0 or mt <= 0:
        return None
    return 1e4 * mg / mt


def daily_version(df: pd.DataFrame, w: pd.Series, fd: pd.DataFrame, cost: float) -> pd.Series:
    """Daily net excess returns with the month's weight held inside the month; cost on the month's first day."""
    mk = fd["MKT"]
    per = mk.index.to_period("M")
    wd = pd.Series(w.reindex(per).to_numpy(), index=mk.index)
    turn = (w - w.shift(1).fillna(0.0)).abs()
    first_day = ~pd.Series(per, index=mk.index).duplicated()
    cd = pd.Series(np.where(first_day, turn.reindex(per).to_numpy(), 0.0), index=mk.index)
    out = (wd * mk - cost * cd).dropna()
    return out[out.index.to_period("M").isin(df.index)]


def monthly_test(name, sig, fm, fd, first_dec, eval_start, eval_end, postpub=None, inclusive=False,
                 full=True):
    y_next = fm["MKT"].copy()
    y_next.index = y_next.index.to_period("M") - 1              # y_{k+1} indexed by decision month k
    x = sig["x"]
    df = expanding_oos(x, y_next, first_dec, eval_start, eval_end, inclusive=inclusive)
    assert df[["fc", "pm", "y"]].notna().all().all(), name
    out = {"r2_os": r2_os(df)}
    if not full:
        return out, df
    t, p = clark_west(df)
    n = len(df)
    h = n // 2
    halves = {"first": df.iloc[:h], "second": df.iloc[h:]}
    out.update({"cw_t": t, "cw_p": p, "n_obs": n, "sample": f"{df.index[0]} to {df.index[-1]}",
                "n_train_first_forecast": int(df["n_train"].iloc[0]),
                "half_split": f"{h} months ({df.index[0]} to {df.index[h - 1]}) and {n - h} months "
                              f"({df.index[h]} to {df.index[-1]})"})
    for k, d in halves.items():
        out[f"r2_os_{k}_half"] = r2_os(d)
        out[f"cw_t_{k}_half"], out[f"cw_p_{k}_half"] = clark_west(d)
    if postpub is not None:
        d = df.loc[postpub:]
        out["r2_os_postpub"] = r2_os(d)
        out["cw_t_postpub"], out["cw_p_postpub"] = clark_west(d)
        out["n_postpub"] = len(d)
    # weight rule
    w = weight_rule(df)
    st = strategy_monthly(df, w, COST_MKT)
    out["sharpe_gross"] = sharpe(st["gross"], 12)
    out["sharpe_net"] = sharpe(st["net"], 12)
    out["sharpe_net_2x"] = sharpe(st["net2"], 12)
    out["sharpe_bh_mkt"] = sharpe(st["bh"], 12)
    out["cer_gain_gross"] = cer_gain_at(st, 0.0)
    out["cer_gain_net"] = cer_gain_at(st, COST_MKT)
    out["cer_gain_net_2x"] = cer_gain_at(st, 2 * COST_MKT)
    out["cer_gain_net_ddof1"] = (cer((st["net"]).to_numpy(), 1) - cer(st["bh"].to_numpy(), 1))
    # CER on total returns (RF added to both): a sensitivity of the reading "CER on excess returns"
    rf_next = fm["RF"].copy()
    rf_next.index = rf_next.index.to_period("M")
    rfT = rf_next.reindex(df.index).to_numpy()
    out["cer_gain_net_total_returns"] = cer(st["net"].to_numpy() + rfT) - cer(st["bh"].to_numpy() + rfT)
    for k, d in halves.items():
        s2 = st.loc[d.index]
        out[f"cer_gain_net_{k}_half"] = cer(s2["net"].to_numpy()) - cer(s2["bh"].to_numpy())
        out[f"sharpe_net_{k}_half"] = sharpe(s2["net"], 12)
    if postpub is not None:
        s2 = st.loc[postpub:]
        out["cer_gain_net_postpub"] = cer(s2["net"].to_numpy()) - cer(s2["bh"].to_numpy())
    X = np.column_stack([np.ones(n), st["bh"].to_numpy()])
    for lab, col in (("", "net"), ("_2x", "net2")):
        b, se = nw_ols(st[col].to_numpy(), X, NW_ALPHA_M)
        out[f"alpha_ann{lab}"] = 12 * b[0]
        out[f"alpha_t{lab}"] = b[0] / se[0]
        if lab == "":
            out["beta"] = b[1]
            out["alpha_p"] = p_upper(b[0] / se[0])
    out["breakeven_bp_cer"] = breakeven_cer(st)
    out["breakeven_bp_sharpe"] = breakeven_mean(st["gross"].to_numpy(), st["turn"].to_numpy())
    out["max_drawdown_monthly"] = max_drawdown(st["net"])
    out["skewness_monthly"] = skew(st["net"])
    out["worst_month"] = float(st["net"].min())
    dd = daily_version(df, w, fd, COST_MKT)
    out["worst_day_daily_version"] = float(dd.min())
    out["max_drawdown_daily_version"] = max_drawdown(dd)
    out["n_days_daily_version"] = len(dd)
    out["mean_weight"] = float(w.mean())
    out["share_w0"] = float((w == 0).mean())
    out["share_w_max"] = float((w == W_MAX).mean())
    out["turnover_per_year"] = float(st["turn"].iloc[1:].sum() / (n / 12.0))
    out["share_positive_slope"] = float((df["b"] > 0).mean())
    out["share_positive_slope_first_half"] = float((df["b"].iloc[:h] > 0).mean())
    out["share_positive_slope_second_half"] = float((df["b"].iloc[h:] > 0).mean())
    # influence: single month with the largest contribution to the excess SSE
    d_sse = (df["y"] - df["fc"]) ** 2 - (df["y"] - df["pm"]) ** 2
    out["largest_month_share_of_excess_sse"] = float(d_sse.max() / d_sse.sum()) if d_sse.sum() > 0 else None
    # criteria 2-4 (criterion 1, Holm, is left to the audit)
    full_r2 = out["r2_os"]
    subs = [out["r2_os_first_half"], out["r2_os_second_half"]]
    if postpub is not None:
        subs.append(out["r2_os_postpub"])
    out["criterion2"] = bool(full_r2 > 0 and all(s >= 0.5 * full_r2 for s in subs))
    out["criterion3_literal_sharpe_2x"] = bool(out["sharpe_net_2x"] > 0)
    out["criterion3_cer_gain_2x"] = bool(out["cer_gain_net_2x"] > 0)
    out["criterion4_alpha_mkt"] = bool(out["alpha_ann"] > 0)
    df = df.join(st)
    return out, df


# ----------------------------------------------------------------------------- T5
def t5_frame(cboe, fd, nav, ses, lag: int = 1) -> pd.DataFrame:
    """Daily T5 rows indexed by the return date t+1: w_t = 1{VIX3M/VIX > 1} with the ratio taken `lag`
    sessions before the decision close t (lag = 1 registered, 2 extra lag, 0 same-day close)."""
    sv = nav["SVXY"].dropna()
    r = sv.pct_change().dropna()
    pos = ses.get_indexer(r.index)
    assert (pos >= 0).all()
    dec = ses[pos - 1]
    sig_d = ses[pos - 1 - lag]
    ratio = (cboe["VIX3M"].reindex(sig_d) / cboe["VIX"].reindex(sig_d)).to_numpy()
    rf_s = fd["RF"].reindex(ses).ffill()               # last RF carried forward after the French file ends
    rf = rf_s.reindex(r.index).to_numpy()
    rf_carried = (~r.index.isin(fd.index)).sum()
    w = np.where(np.isfinite(ratio) & (ratio > 1.0), 1.0, 0.0)
    df = pd.DataFrame({"dec": dec, "sig_date": sig_d, "ratio": ratio, "w": w, "r": r.to_numpy(), "rf": rf},
                      index=r.index)
    df.attrs["rf_carried"] = int(rf_carried)
    df.attrs["ratio_missing"] = int((~np.isfinite(ratio)).sum())
    return df


def t5_returns(df: pd.DataFrame, cost: float, w: np.ndarray | None = None):
    w = df["w"].to_numpy() if w is None else w
    ex = df["r"].to_numpy() - df["rf"].to_numpy()
    turn = np.abs(np.diff(np.concatenate([[0.0], w])))
    rule = w * ex - cost * turn
    bh = ex.copy()
    bh[0] -= cost                                     # buy-and-hold pays one entry
    return rule, bh, turn, ex


def t5_stat(df, cost, w=None) -> float:
    rule, bh, _, _ = t5_returns(df, cost, w)
    return sharpe(rule, 252) - sharpe(bh, 252)


def boot_sharpe_diff(a: np.ndarray, b: np.ndarray, B: int, seed: int, chunk: int = 500):
    rng = np.random.default_rng(seed)
    idx = stationary_indices(len(a), B, BLOCK, rng)
    out = np.empty(B)
    for i in range(0, B, chunk):
        ia = a[idx[i:i + chunk]]
        ib = b[idx[i:i + chunk]]
        sa = ia.mean(1) / ia.std(1, ddof=1)
        sb = ib.mean(1) / ib.std(1, ddof=1)
        out[i:i + chunk] = (sa - sb) * math.sqrt(252)
    return out


def t5_test(df: pd.DataFrame, full: bool = True):
    rule, bh, turn, ex = t5_returns(df, COST_SVXY)
    est = sharpe(rule, 252) - sharpe(bh, 252)
    out = {"estimate": est}
    if not full:
        return out
    n = len(df)
    h = n // 2
    out.update({"n_obs": n, "sample": f"{df.index[0].date()} to {df.index[-1].date()}",
                "sharpe_rule_net": sharpe(rule, 252), "sharpe_bh_net": sharpe(bh, 252)})
    rule0, bh0, _, _ = t5_returns(df, 0.0)
    rule2, bh2, _, _ = t5_returns(df, 2 * COST_SVXY)
    out["sharpe_rule_gross"] = sharpe(rule0, 252)
    out["sharpe_rule_net_2x"] = sharpe(rule2, 252)
    out["estimate_gross"] = sharpe(rule0, 252) - sharpe(bh0, 252)
    out["estimate_net_2x"] = sharpe(rule2, 252) - sharpe(bh2, 252)
    boots = boot_sharpe_diff(rule, bh, B_BOOT, SEED)
    out["boot_p_centred"] = float(np.mean(boots - est >= est))
    out["boot_sd"] = float(np.std(boots, ddof=1))
    out["t_boot"] = est / out["boot_sd"]
    out["boot_share_below_zero"] = float(np.mean(boots < 0))
    X = np.column_stack([np.ones(n), ex])
    for lab, y in (("", rule), ("_2x", rule2)):
        b, se = nw_ols(y, X, NW_ALPHA_T5)
        out[f"alpha_ann{lab}"] = 252 * b[0]
        out[f"alpha_t{lab}"] = b[0] / se[0]
        if lab == "":
            out["beta"] = b[1]
    out["max_drawdown"] = max_drawdown(rule)
    out["worst_day"] = float(rule.min())
    out["skewness"] = skew(rule)
    out["bh_max_drawdown"] = max_drawdown(bh)
    out["bh_skewness"] = skew(bh)
    out["share_days_invested"] = float(df["w"].mean())
    out["switches_per_year"] = float(turn[1:].sum() / (n / 252.0))
    out["half_split"] = (f"{h} days ({df.index[0].date()} to {df.index[h - 1].date()}) and {n - h} days "
                         f"({df.index[h].date()} to {df.index[-1].date()})")
    out["half1_estimate"] = sharpe(rule[:h], 252) - sharpe(bh[:h], 252)
    out["half2_estimate"] = sharpe(rule[h:], 252) - sharpe(bh[h:], 252)
    # middle observation given to the first half instead (n is odd)
    h2 = n - h
    out["half1_estimate_alt_split"] = sharpe(rule[:h2], 252) - sharpe(bh[:h2], 252)
    out["half2_estimate_alt_split"] = sharpe(rule[h2:], 252) - sharpe(bh[h2:], 252)
    cut = pd.Timestamp("2018-02-28")
    for lab, m in (("regime_minus_1x", df.index < cut), ("regime_minus_0_5x", df.index >= cut)):
        rr, bb = rule[m], bh[m]
        # each regime is evaluated on its own returns (buy-and-hold entry cost only in the first regime)
        Xr = np.column_stack([np.ones(m.sum()), ex[m]])
        b, se = nw_ols(rr, Xr, NW_ALPHA_T5)
        out[lab] = {"n_days": int(m.sum()), "first": str(df.index[m][0].date()), "last": str(df.index[m][-1].date()),
                    "sharpe_diff_net": sharpe(rr, 252) - sharpe(bb, 252), "sharpe_rule_net": sharpe(rr, 252),
                    "sharpe_bh_net": sharpe(bb, 252), "alpha_ann": 252 * b[0], "alpha_t": b[0] / se[0],
                    "share_days_invested": float(df["w"].to_numpy()[m].mean())}
    # break-even: the Sharpe difference at zero cost
    out["breakeven_bp"] = None if out["estimate_gross"] <= 0 else None
    if out["estimate_gross"] > 0:
        out["breakeven_bp"] = 1e4 * optimize.brentq(lambda c: t5_stat(df, c), 0.0, 0.05)
    g, tr = rule0, turn
    out["breakeven_bp_rule_sharpe"] = breakeven_mean(g, tr)
    # influence of the 2018-02-06 NAV print (diagnostic only)
    keep = df.index != pd.Timestamp("2018-02-06")
    out["diag_estimate_without_2018_02_06"] = sharpe(rule[keep], 252) - sharpe(bh[keep], 252)
    out["criterion2"] = bool(est > 0 and out["half1_estimate"] >= 0.5 * est and out["half2_estimate"] >= 0.5 * est)
    out["criterion3_literal_rule_sharpe_2x"] = bool(out["sharpe_rule_net_2x"] > 0)
    out["criterion3_sharpe_diff_2x"] = bool(out["estimate_net_2x"] > 0)
    out["criterion4_alpha_svxy"] = bool(out["alpha_ann"] > 0)
    out["rf_carried_forward_days"] = df.attrs["rf_carried"]
    out["ratio_missing"] = df.attrs["ratio_missing"]
    return out, boots


def fast_r2_os(x: np.ndarray, y: np.ndarray, eval_pos: np.ndarray, inclusive: bool) -> float:
    """Numpy version of expanding_oos + r2_os for the placebos. x[k], y[k] = signal of decision month k and
    target of month k+1 (positions from the first training month); eval_pos = decision positions m."""
    sse1 = sse0 = 0.0
    for m in eval_pos:
        last = m - (1 if inclusive else 2)
        xs, ys = x[:last + 1], y[:last + 1]
        ok = np.isfinite(xs) & np.isfinite(ys)
        xs, ys = xs[ok], ys[ok]
        xb, yb = xs.mean(), ys.mean()
        dx = xs - xb
        b = dx @ (ys - yb) / (dx @ dx)
        fc = yb + b * (x[m] - xb)
        sse1 += (y[m] - fc) ** 2
        sse0 += (y[m] - yb) ** 2
    return 1.0 - sse1 / sse0


def monthly_arrays(sig: pd.DataFrame, fm: pd.DataFrame, first_dec, eval_start, eval_end):
    y_next = fm["MKT"].copy()
    y_next.index = y_next.index.to_period("M") - 1
    pr = pd.DataFrame({"x": sig["x"], "y": y_next}).loc[first_dec:eval_end - 1]
    eval_pos = np.arange(pr.index.get_loc(eval_start - 1), len(pr))
    return pr["x"].to_numpy(float), pr["y"].to_numpy(float), eval_pos


def placebo_monthly(sig, fm, first_dec, eval_start, eval_end, inclusive, real, rng_offsets):
    x, y, ev = monthly_arrays(sig, fm, first_dec, eval_start, eval_end)
    vals = np.array([fast_r2_os(np.roll(x, int(s)), y, ev, inclusive) for s in rng_offsets])
    return vals, float(100.0 * np.mean(vals <= real))


def timing_monthly(name, sigfun, fm, fd, first_dec, eval_start, eval_end, postpub):
    """Registered timing (lag 1), one more session (lag 2), one session too late (lag 0), both training
    conventions; and the circular-shift placebo."""
    res = {}
    for inclusive in (False, True):
        lab = "inclusive" if inclusive else "strict"
        for lag, key in ((1, "registered"), (2, "extra_lag"), (0, "future_signal")):
            o, _ = monthly_test(name, sigfun(lag), fm, fd, first_dec, eval_start, eval_end, postpub=postpub,
                                inclusive=inclusive, full=False)
            res[f"{key}_{lab}"] = o["r2_os"]
        # cross-check of the fast placebo engine on the real signal
        x, y, ev = monthly_arrays(sigfun(1), fm, first_dec, eval_start, eval_end)
        res[f"fast_engine_check_{lab}"] = fast_r2_os(x, y, ev, inclusive) - res[f"registered_{lab}"]
    n_sig = len(monthly_arrays(sigfun(1), fm, first_dec, eval_start, eval_end)[0])
    rng = np.random.default_rng(SEED)
    offs = rng.integers(12, n_sig - 12 + 1, size=N_PLACEBO)
    for inclusive in (False, True):
        lab = "inclusive" if inclusive else "strict"
        vals, pct = placebo_monthly(sigfun(1), fm, first_dec, eval_start, eval_end, inclusive,
                                    res[f"registered_{lab}"], offs)
        res[f"placebo_percentile_{lab}"] = pct
        res[f"placebo_median_{lab}"] = float(np.median(vals))
        res[f"placebo_p95_{lab}"] = float(np.quantile(vals, 0.95))
        res[f"placebo_share_positive_{lab}"] = float(np.mean(vals > 0))
    res["placebo_offsets_months_min_max"] = [int(offs.min()), int(offs.max())]
    res["placebo_signal_months"] = n_sig
    return res


def timing_t5(cboe, fd, nav, ses, real):
    res = {"registered": real}
    for lag, key in ((2, "extra_lag"), (0, "future_signal"), (3, "two_extra_lags")):
        d = t5_frame(cboe, fd, nav, ses, lag)
        res[key] = t5_test(d, full=False)["estimate"]
        rule, _, _, _ = t5_returns(d, COST_SVXY)
        res[key + "_rule_sharpe"] = sharpe(rule, 252)
    d = t5_frame(cboe, fd, nav, ses, 1)
    n = len(d)
    rng = np.random.default_rng(SEED)
    offs = rng.integers(252, n - 252 + 1, size=N_PLACEBO)
    w = d["w"].to_numpy()
    vals = np.array([t5_stat(d, COST_SVXY, np.roll(w, int(s))) for s in offs])
    res["placebo_percentile"] = float(100.0 * np.mean(vals <= real))
    res["placebo_median"] = float(np.median(vals))
    res["placebo_p95"] = float(np.quantile(vals, 0.95))
    res["placebo_offsets_days_min_max"] = [int(offs.min()), int(offs.max())]
    return res


# ----------------------------------------------------------------------------- sensitivities (no claims)
def ct_restricted(df: pd.DataFrame) -> dict:
    """Campbell-Thompson restrictions (not named in the prereg; sensitivity only): forecast = prevailing mean if the
    expanding slope has the wrong (negative) sign; negative forecasts set to zero. Reports R2_OS, the Clark-West
    statistic (whose adjustment is built for unrestricted nested forecasts) and the unadjusted Diebold-Mariano
    statistic, both Newey-West 3 lags, one-sided."""
    fc = np.maximum(np.where(df["b"] > 0, df["fc"], df["pm"]), 0.0)
    y, pm = df["y"].to_numpy(), df["pm"].to_numpy()
    n = len(y)
    h = n // 2

    def r2(sl):
        e1, e0 = y[sl] - fc[sl], y[sl] - pm[sl]
        return float(1.0 - (e1 @ e1) / (e0 @ e0))
    t_cw = nw_mean_t((y - pm) ** 2 - ((y - fc) ** 2 - (pm - fc) ** 2), NW_CW)
    t_dm = nw_mean_t((y - pm) ** 2 - (y - fc) ** 2, NW_CW)
    return {"r2_os": r2(slice(None)), "r2_os_first_half": r2(slice(0, h)), "r2_os_second_half": r2(slice(h, n)),
            "clark_west_t": t_cw, "clark_west_p": p_upper(t_cw), "diebold_mariano_t": t_dm,
            "diebold_mariano_p": p_upper(t_dm), "share_forecasts_truncated": float(np.mean(df["fc"] < 0)),
            "share_wrong_sign_slope": float(np.mean(df["b"] <= 0))}


def variance_from_1926(df: pd.DataFrame, fm: pd.DataFrame, inclusive: bool) -> dict:
    """Weight rule with the expanding variance of all French monthly MKT excess returns since 1926 (same last month
    as the regression window) instead of the regression window only."""
    y = fm["MKT"].copy()
    y.index = y.index.to_period("M")
    var = []
    for T in df.index:
        last_target = (T - 1) if inclusive else (T - 2)
        var.append(float(np.var(y.loc[:last_target].to_numpy(), ddof=1)))
    w = (df["fc"] / (GAMMA * np.array(var))).clip(0.0, W_MAX)
    st = strategy_monthly(df, w, COST_MKT)
    X = np.column_stack([np.ones(len(st)), st["bh"].to_numpy()])
    b, se = nw_ols(st["net"].to_numpy(), X, NW_ALPHA_M)
    return {"mean_weight": float(w.mean()), "sharpe_net": sharpe(st["net"], 12),
            "cer_gain_net": cer_gain_at(st, COST_MKT), "alpha_ann": 12 * b[0], "alpha_t": b[0] / se[0]}


# ----------------------------------------------------------------------------- agent outputs and compliance
AGENT_JSON = ROOT / "results" / "X2_volatility_premia.json"
AGENT_SCRIPT = ROOT / "experiments" / "X2_volatility_premia.py"
OUT_JSON = ROOT / "results" / "X2V_verify.json"

# Primary numbers of the agent's repaired structured result (as handed to this re-verification), to check against its
# JSON. T4 and T6 now use the strict (registered) training window; T5 is unchanged. worst_day is given to 3
# significant digits, as in the agent's public JSON (public-copy rounding, 2027-01-02).
AGENT_STRUCTURED = {
    "T4": {"estimate": -0.089393, "t_stat": -0.482913, "p_one_sided": 0.685421, "half1": 0.0205062,
           "half2": -0.226856, "postpub": -0.19133, "gross_sharpe": 0.628484, "net_sharpe": 0.626637,
           "net_sharpe_2x": 0.62479, "alpha_ann": 0.0139175, "alpha_t": 0.765375, "breakeven_bp": 40.1061,
           "max_drawdown": -0.598513, "skewness": -0.495226, "worst_day": -0.18, "n_obs": 382,
           "c2": False, "c3": True, "c4": True},
    "T5": {"estimate": -0.207392, "t_stat": -1.48101, "p_one_sided": 0.9134, "half1": -0.295248,
           "half2": -0.0762458, "postpub": None, "gross_sharpe": 0.393273, "net_sharpe": 0.38162,
           "net_sharpe_2x": 0.369964, "alpha_ann": -0.0173104, "alpha_t": -0.22328, "breakeven_bp": None,
           "max_drawdown": -0.978959, "skewness": -7.02909, "worst_day": -0.962, "n_obs": 3833,
           "c2": False, "c3": False, "c4": False},
    "T6": {"estimate": -0.0278014, "t_stat": 0.463301, "p_one_sided": 0.321574, "half1": -0.0590823,
           "half2": -0.00455143, "postpub": None, "gross_sharpe": 0.763758, "net_sharpe": 0.761085,
           "net_sharpe_2x": 0.758411, "alpha_ann": 0.0130488, "alpha_t": 0.505062, "breakeven_bp": None,
           "max_drawdown": -0.255005, "skewness": 0.559628, "worst_day": -0.18, "n_obs": 214,
           "c2": False, "c3": False, "c4": True},
}
# The agent's first-run window, now reported as a labelled sensitivity (extra fields of the repaired structured result).
AGENT_STRUCTURED_SENSITIVITY = {
    "T4": {"n_train_first_forecast": 59, "estimate": -0.0657841, "t_stat": -0.355835, "p_one_sided": 0.639018,
           "half1": 0.0139199, "half2": -0.165292, "postpub": -0.136826, "net_sharpe": 0.633456,
           "cer_gain_net": 0.0155816, "alpha_ann": 0.0163474, "alpha_t": 0.850647},
    "T6": {"n_train_first_forecast": 35, "estimate": -0.0175705, "t_stat": 0.777409, "p_one_sided": 0.218459,
           "half1": -0.0359448, "half2": -0.00399608, "postpub": None, "net_sharpe": 0.75975,
           "cer_gain_net": -0.0147506, "alpha_ann": 0.0125885, "alpha_t": 0.488624},
}
# The first run's structured primary numbers (checked in the first verification, reproduced exactly with the inclusive
# window). Kept to show that the agent's sensitivity block carries them unchanged.
AGENT_STRUCTURED_FIRST_RUN = {
    "T4": {"estimate": -0.0657841, "t_stat": -0.355835, "p_one_sided": 0.639018, "half1": 0.0139199,
           "half2": -0.165292, "postpub": -0.136826, "net_sharpe": 0.633456, "alpha_ann": 0.0163474,
           "alpha_t": 0.850647},
    "T6": {"estimate": -0.0175705, "t_stat": 0.777409, "p_one_sided": 0.218459, "half1": -0.0359448,
           "half2": -0.00399608, "postpub": None, "net_sharpe": 0.75975, "alpha_ann": 0.0125885,
           "alpha_t": 0.488624},
}


def agent_json_numbers() -> dict:
    a = json.loads(AGENT_JSON.read_text(encoding="utf-8"))["tests"]
    out = {}
    for tid in ("T4", "T6"):
        t = a[tid]
        s = t["strategy"]["full"]
        out[tid] = {"estimate": t["estimate"], "t_stat": t["t_stat"], "p_one_sided": t["p_one_sided"],
                    "half1": t["halves"]["first_half"]["r2_os"], "half2": t["halves"]["second_half"]["r2_os"],
                    "postpub": (t.get("post_publication") or {}).get("r2_os"),
                    "gross_sharpe": s["gross"]["sharpe"], "net_sharpe": s["net_1x"]["sharpe"],
                    "net_sharpe_2x": s["net_2x"]["sharpe"], "alpha_ann": t["alpha_on_mkt_net_1x"]["alpha_ann"],
                    "alpha_t": t["alpha_on_mkt_net_1x"]["alpha_t"], "breakeven_bp": t["breakeven_cost_bp"],
                    "max_drawdown": t["risk_net_1x"]["max_drawdown_monthly"],
                    "skewness": t["risk_net_1x"]["skewness_monthly"],
                    "worst_day": t["risk_net_1x"]["worst_day_daily_approx"], "n_obs": t["n_obs"],
                    "cer_gain_net": s["net_1x"]["cer_gain_ann_vs_buy_and_hold"],
                    "c2": t["criteria"]["criterion2_halves_ok"], "c3": t["criteria"]["criterion3_2x_costs_ok"],
                    "c4": t["criteria"]["criterion4_alpha_ok"],
                    "training_window": t.get("training_window")}
        si = t["sensitivity_inclusive_window"]
        sc = si["criteria"]
        out[tid]["sens"] = {"n_train_first_forecast": si["n_train_pairs_at_first_forecast"], "estimate": si["r2_os"],
                            "t_stat": si["clark_west_t"], "p_one_sided": si["clark_west_p_one_sided"],
                            "half1": si["r2_os_first_half"], "half2": si["r2_os_second_half"],
                            "postpub": si["r2_os_post_publication"], "net_sharpe": si["net_sharpe_1x"],
                            "net_sharpe_2x": si["net_sharpe_2x"], "cer_gain_net": si["cer_gain_net_1x"],
                            "alpha_ann": si["alpha_on_mkt_net_1x_ann"], "alpha_t": si["alpha_on_mkt_net_1x_t"],
                            "mean_weight": si["mean_weight"], "gap_strict_minus_inclusive": si["r2_gap_strict_minus_inclusive"],
                            "gap_largest_month_share": si["largest_single_month_share_of_gap"],
                            "c2": sc["criterion2_halves_ok"], "c3": sc["criterion3_2x_costs_ok"],
                            "c4": sc["criterion4_alpha_ok"]}
        out[tid]["n_train_first_forecast"] = t["expanding_slope"]["n_train_pairs_at_first_forecast"]
        out[tid]["largest_month_share_of_excess_sse"] = t["sse_difference"]["largest_single_month_share"]
        out[tid]["breakeven_bp_sharpe"] = t["breakeven_cost_bp_sharpe"]
        out[tid]["cer_gain_net_2x"] = s["net_2x"]["cer_gain_ann_vs_buy_and_hold"]
        out[tid]["mean_weight"] = t["weights"]["mean"]
        out[tid]["beta"] = t["alpha_on_mkt_net_1x"]["beta"]
        out[tid]["worst_month"] = t["risk_net_1x"]["worst_month"]
        out[tid]["max_drawdown_daily"] = t["risk_net_1x"]["max_drawdown_daily_approx"]
        out[tid]["turnover_per_year"] = t["weights"]["turnover_per_year"]
    t = a["T5"]
    out["T5"] = {"estimate": t["estimate"], "t_stat": t["t_stat"], "p_one_sided": t["p_one_sided"],
                 "half1": t["halves"]["first_half"]["sharpe_diff_net"],
                 "half2": t["halves"]["second_half"]["sharpe_diff_net"], "postpub": None,
                 "gross_sharpe": t["by_cost"]["gross"]["sharpe_rule"], "net_sharpe": t["by_cost"]["net_1x"]["sharpe_rule"],
                 "net_sharpe_2x": t["by_cost"]["net_2x"]["sharpe_rule"],
                 "alpha_ann": t["by_cost"]["net_1x"]["alpha_on_svxy"]["alpha_ann"],
                 "alpha_t": t["by_cost"]["net_1x"]["alpha_on_svxy"]["alpha_t"], "breakeven_bp": t["breakeven_cost_bp"],
                 "max_drawdown": t["risk_rule_net_1x"]["max_drawdown"], "skewness": t["risk_rule_net_1x"]["skewness"],
                 "worst_day": t["risk_rule_net_1x"]["worst_day"], "n_obs": t["n_obs"],
                 "c2": t["criteria"]["criterion2_halves_ok"], "c3": t["criteria"]["criterion3_2x_costs_ok"],
                 "c4": t["criteria"]["criterion4_alpha_ok"]}
    return out


def _same(v, w) -> bool:
    if v is None or w is None or isinstance(v, bool):
        return v == w
    return abs(float(v) - float(w)) <= 1e-6 * max(1.0, abs(float(v)))


def structured_vs_json(aj: dict) -> dict:
    """Every number of the structured result must equal the agent's JSON (6 significant digits): the repaired primary
    numbers, the sensitivity numbers (first-run window), and the first run's primary numbers against that sensitivity
    block (the first run must be carried over unchanged)."""
    bad, n = [], 0
    for tid, d in AGENT_STRUCTURED.items():
        for k, v in d.items():
            n += 1
            if not _same(v, aj[tid].get(k)):
                bad.append(f"{tid}.{k}")
    for tid, d in AGENT_STRUCTURED_SENSITIVITY.items():
        for k, v in d.items():
            n += 1
            if not _same(v, aj[tid]["sens"].get(k)):
                bad.append(f"{tid}.sensitivity.{k}")
    bad_fr, n_fr = [], 0
    for tid, d in AGENT_STRUCTURED_FIRST_RUN.items():
        for k, v in d.items():
            n_fr += 1
            if not _same(v, aj[tid]["sens"].get(k)):
                bad_fr.append(f"{tid}.{k}")
    return {"n_fields_compared": n, "mismatches": bad,
            "first_run_primary_vs_sensitivity_block": {"n_fields_compared": n_fr, "mismatches": bad_fr}}


def match_rule(agent_est, rep_est, agent_p, rep_p, kind: str) -> dict:
    """Task rule: estimate within 5% relative (or 0.02 absolute for Sharpe ratios; R2 in percent within 0.1), and
    p within 0.02 or both on the same side of 0.05 and 0.10."""
    if kind == "r2":
        est_ok = abs(100 * agent_est - 100 * rep_est) <= 0.1 or abs(agent_est - rep_est) <= 0.05 * abs(agent_est)
    else:
        est_ok = abs(agent_est - rep_est) <= 0.02 or abs(agent_est - rep_est) <= 0.05 * abs(agent_est)
    p_ok = abs(agent_p - rep_p) <= 0.02 or ((agent_p < 0.05) == (rep_p < 0.05) and (agent_p < 0.10) == (rep_p < 0.10))
    return {"estimate_ok": bool(est_ok), "p_ok": bool(p_ok), "match": bool(est_ok and p_ok)}


FORBIDDEN_PATTERNS = [r"y3_", r"yahoo", r"stk_", r"etf_ret_d", r"etf_dollarvol", r"etf_premium", r"p2_library",
                      r"crypto_", r"binance", r"quarantine", r"cache_", r"\bcore\b", r"import requests",
                      r"urllib", r"http\.client", r"socket", r"yfinance", r"subprocess", r"os\.system"]


def licence_attributions() -> dict:
    """Attribution texts of the sources X2 uses, read from DATA_LICENSES.md."""
    txt = (ROOT / "DATA_LICENSES.md").read_text(encoding="utf-8")
    out = {}
    for sec in ("Cboe", "ProShares", "SSGA and other ETF issuers (round 4)", "Ken French Data Library"):
        i = txt.index(f"## {sec}")
        j = txt.find("\n## ", i + 5)
        body = txt[i:j]
        k = body.index("**Attribution.**")
        m = re.search(r'"(.+?)"', body[k:].replace("\n", " "), re.S)
        out[sec] = m.group(1)
    return out


def scan_public_json(path: Path, attributions: dict) -> dict:
    return scan_json_text(path.read_text(encoding="utf-8"), attributions)


def scan_json_text(raw: str, attributions: dict) -> dict:
    doc = json.loads(raw)
    lists, datekeys, levels, long_text_dates = [], [], [], []

    def walk(o, p=""):
        if isinstance(o, dict):
            for k, v in o.items():
                if re.fullmatch(r"\d{4}-\d{2}(-\d{2})?", str(k)):
                    datekeys.append(p + "/" + k)
                if (re.search(r"(^|_)(vix|vix3m|cor3m|nav|aum|flow|price|close|gex|dix|putcall)(_|$)", str(k).lower())
                        and isinstance(v, (int, float)) and not isinstance(v, bool)):
                    levels.append(p + "/" + k)
                walk(v, p + "/" + k)
        elif isinstance(o, list):
            if len(o) > 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in o):
                lists.append(p)
            for i, v in enumerate(o):
                walk(v, f"{p}[{i}]")

    walk(doc)
    return {
        "numeric_lists_longer_than_2": lists,
        "date_keys": datekeys,
        "level_like_numeric_keys": levels,
        "en_or_em_dashes": raw.count(chr(0x2013)) + raw.count(chr(0x2014)),
        "nan_or_inf_tokens": len(re.findall(r"\bNaN\b|\bInfinity\b", raw)),
        "absolute_paths": len(re.findall(r"/home/|/tmp/|/root/|[A-Z]:\\\\", raw)),
        "png_or_image_refs_outside_private": [s for s in re.findall(r'"([^"]+\.png)"', raw)
                                              if not s.startswith("data/private_results/")],
        "attribution_present": {k: (v in raw) for k, v in attributions.items()},
    }


def scan_script(path: Path) -> dict:
    src = path.read_text(encoding="utf-8")
    hits = {pat: len(re.findall(pat, src)) for pat in FORBIDDEN_PATTERNS}
    reads = re.findall(r'read_parquet\(CLEAN / "([^"]+)"', src)
    imports = sorted(set(re.findall(r"^\s*(?:from|import)\s+([\w\.]+)", src, re.M)))
    return {"forbidden_pattern_hits": {k: v for k, v in hits.items() if v}, "clean_files_read": reads,
            "imports": imports, "en_or_em_dashes": src.count(chr(0x2013)) + src.count(chr(0x2014))}


# Result of the re-run of the repaired agent script (python3 -B experiments/X2_volatility_premia.py, 2027-01-02, after
# the repair), compared with a copy of its outputs taken just before the run (scratch copy, not kept in the
# repository). The first verification's re-run of the first-run script gave the same result (deterministic, identical
# outputs).
AGENT_RERUN = {
    "command": "python3 -B experiments/X2_volatility_premia.py",
    "script_version": "repaired (strict training window for T4 and T6, inclusive window as a sensitivity)",
    "runtime_seconds_approx": 3,
    "json_identical_except_generated_utc_and_runtime": True,
    "n_json_differences": 0,
    "private_series_parquet_identical": True,
    "private_figures_identical_md5": True,
    "deterministic": True,
    "code_change_against_first_run": "one computational change: the training window of expanding_oos ends at target "
                                     "month m-1 (strict) instead of m; the rest of the diff adds the inclusive-window "
                                     "sensitivity, the window checks, figure labels and texts. T5 and the daily "
                                     "exploratory outputs are identical to the first run.",
}


def cer_agent_convention(st: pd.DataFrame, col: str, cost: float) -> float:
    """CER gain with sample variance (ddof 1) and buy-and-hold paying one entry cost (the agent's convention)."""
    bh = st["bh"].to_numpy().copy()
    bh[0] -= cost
    return cer(st[col].to_numpy(), 1) - cer(bh, 1)


def pick_monthly(o: dict) -> dict:
    keys = ["r2_os", "cw_t", "cw_p", "n_obs", "sample", "n_train_first_forecast", "half_split", "r2_os_first_half",
            "cw_t_first_half", "cw_p_first_half", "r2_os_second_half", "cw_t_second_half", "cw_p_second_half",
            "r2_os_postpub", "cw_t_postpub", "cw_p_postpub", "n_postpub", "sharpe_gross", "sharpe_net",
            "sharpe_net_2x", "sharpe_bh_mkt", "cer_gain_gross", "cer_gain_net", "cer_gain_net_2x",
            "cer_gain_net_total_returns", "cer_gain_net_first_half", "cer_gain_net_second_half",
            "cer_gain_net_postpub", "alpha_ann", "alpha_t", "alpha_p", "beta", "alpha_ann_2x", "alpha_t_2x",
            "breakeven_bp_cer", "breakeven_bp_sharpe", "max_drawdown_monthly", "skewness_monthly", "worst_month",
            "worst_day_daily_version", "max_drawdown_daily_version", "mean_weight", "share_w0", "share_w_max",
            "turnover_per_year", "share_positive_slope", "share_positive_slope_first_half",
            "share_positive_slope_second_half", "largest_month_share_of_excess_sse", "criterion2",
            "criterion3_literal_sharpe_2x", "criterion3_cer_gain_2x", "criterion4_alpha_mkt"]
    return {k: o[k] for k in keys if k in o}


def breakeven_cer_agent_convention(st: pd.DataFrame):
    """Per-side cost (bp) at which the CER gain reaches zero, with the agent's CER convention (sample variance,
    buy-and-hold pays one entry cost); None if the gain is not positive at zero cost."""
    def gain(c):
        bh = st["bh"].to_numpy().copy()
        bh[0] -= c
        return cer((st["gross"] - c * st["turn"]).to_numpy(), 1) - cer(bh, 1)
    if gain(0.0) <= 0:
        return None
    hi = 1e-4
    while gain(hi) > 0 and hi < 10:
        hi *= 2
    return 1e4 * optimize.brentq(gain, 0.0, hi, xtol=1e-12)


def agent_conventions(df: pd.DataFrame) -> dict:
    """The agent's secondary conventions applied to this script's own monthly frame: CER with ddof 1 and a buy-and-hold
    entry cost, bias-corrected skewness, turnover per year counting the first entry."""
    st = df[["w", "turn", "gross", "net", "net2", "bh"]]
    return {"cer_gain_net_agent_convention": cer_agent_convention(st, "net", COST_MKT),
            "cer_gain_net_2x_agent_convention": cer_agent_convention(st, "net2", 2 * COST_MKT),
            "breakeven_bp_cer_agent_convention": breakeven_cer_agent_convention(st),
            "skewness_monthly_bias_corrected": float(stats.skew(st["net"].to_numpy(), bias=False)),
            "turnover_per_year_incl_first_entry": float(st["turn"].sum() / (len(st) / 12.0))}


def _cmp(agent_val, mine, key: str = ""):
    """A worst_* value is compared after round3 of the reproduced value: the agent's public JSON gives it to 3
    significant digits (public-copy rounding). The reproduced value itself is kept as computed."""
    if agent_val is None or mine is None:
        return {"agent": agent_val, "reproduced": mine, "both_null": agent_val is None and mine is None}
    ref = round3(float(mine)) if key.startswith("worst_") else float(mine)
    return {"agent": agent_val, "reproduced": mine, "abs_diff": abs(float(agent_val) - ref)}


def monthly_check(tid, o_s, o_i, df_s, df_i, tim, sens, ag, gap_exact):
    """Agent's repaired primary (strict window) against this script's strict window; the agent's sensitivity block
    (first-run inclusive window) against this script's inclusive window."""
    conv_s, conv_i = agent_conventions(df_s), agent_conventions(df_i)
    m_s = match_rule(ag["estimate"], o_s["r2_os"], ag["p_one_sided"], o_s["cw_p"], "r2")
    sa = ag["sens"]
    m_i = match_rule(sa["estimate"], o_i["r2_os"], sa["p_one_sided"], o_i["cw_p"], "r2")
    secondary = {}
    for k_ag, k_me in (("t_stat", "cw_t"), ("half1", "r2_os_first_half"), ("half2", "r2_os_second_half"),
                       ("postpub", "r2_os_postpub"), ("gross_sharpe", "sharpe_gross"), ("net_sharpe", "sharpe_net"),
                       ("net_sharpe_2x", "sharpe_net_2x"), ("alpha_ann", "alpha_ann"), ("alpha_t", "alpha_t"),
                       ("beta", "beta"), ("max_drawdown", "max_drawdown_monthly"), ("worst_month", "worst_month"),
                       ("worst_day", "worst_day_daily_version"), ("max_drawdown_daily", "max_drawdown_daily_version"),
                       ("mean_weight", "mean_weight"), ("breakeven_bp_sharpe", "breakeven_bp_sharpe"),
                       ("largest_month_share_of_excess_sse", "largest_month_share_of_excess_sse"),
                       ("n_train_first_forecast", "n_train_first_forecast")):
        if k_ag in ag:
            secondary[k_ag] = _cmp(ag[k_ag], o_s.get(k_me), k_ag)
    for k_ag, k_me in (("cer_gain_net", "cer_gain_net_agent_convention"),
                       ("cer_gain_net_2x", "cer_gain_net_2x_agent_convention"),
                       ("breakeven_bp", "breakeven_bp_cer_agent_convention"),
                       ("skewness", "skewness_monthly_bias_corrected"),
                       ("turnover_per_year", "turnover_per_year_incl_first_entry")):
        secondary[k_ag] = _cmp(ag[k_ag], conv_s[k_me])
    worst = max((v.get("abs_diff", 0.0) for k, v in secondary.items() if k != "n_train_first_forecast"), default=0.0)
    sensitivity = {}
    for k_ag, k_me in (("n_train_first_forecast", "n_train_first_forecast"), ("estimate", "r2_os"), ("t_stat", "cw_t"),
                       ("p_one_sided", "cw_p"), ("half1", "r2_os_first_half"), ("half2", "r2_os_second_half"),
                       ("postpub", "r2_os_postpub"), ("net_sharpe", "sharpe_net"), ("net_sharpe_2x", "sharpe_net_2x"),
                       ("alpha_ann", "alpha_ann"), ("alpha_t", "alpha_t"), ("mean_weight", "mean_weight")):
        sensitivity[k_ag] = _cmp(sa[k_ag], o_i.get(k_me))
    sensitivity["cer_gain_net"] = _cmp(sa["cer_gain_net"], conv_i["cer_gain_net_agent_convention"])
    sensitivity["gap_strict_minus_inclusive"] = _cmp(sa["gap_strict_minus_inclusive"], o_s["r2_os"] - o_i["r2_os"])
    sensitivity["gap_largest_month_share"] = _cmp(sa["gap_largest_month_share"], gap_exact["largest_single_month_share"])
    worst_sens = max((v.get("abs_diff", 0.0) for k, v in sensitivity.items() if k != "n_train_first_forecast"),
                     default=0.0)

    def crit(o):
        return {"criterion2": o["criterion2"],
                "criterion3_agent_rule": bool(o["criterion3_cer_gain_2x"] and o["criterion3_literal_sharpe_2x"]),
                "criterion3_literal_sharpe_2x": o["criterion3_literal_sharpe_2x"],
                "criterion3_cer_gain_2x": o["criterion3_cer_gain_2x"],
                "criterion4_alpha_mkt": o["criterion4_alpha_mkt"]}
    crit_s, crit_i = crit(o_s), crit(o_i)
    agree = bool(crit_s["criterion2"] == ag["c2"] and crit_s["criterion3_agent_rule"] == ag["c3"]
                 and crit_s["criterion4_alpha_mkt"] == ag["c4"])
    agree_sens = bool(crit_i["criterion2"] == sa["c2"] and crit_i["criterion3_agent_rule"] == sa["c3"]
                      and crit_i["criterion4_alpha_mkt"] == sa["c4"])
    ag_pub = {k: v for k, v in ag.items() if k != "sens"}
    return {"id": tid, "agent_primary": ag_pub, "agent_sensitivity_inclusive_window": sa,
            "reproduced_strict_window": {**pick_monthly(o_s), **conv_s},
            "reproduced_inclusive_window": {**pick_monthly(o_i), **conv_i},
            "match_primary_strict_window": m_s, "match_sensitivity_inclusive_window": m_i,
            "secondary_strict_window_vs_agent_primary": secondary,
            "secondary_largest_abs_diff": worst,
            "sensitivity_inclusive_window_vs_agent_block": sensitivity,
            "sensitivity_largest_abs_diff": worst_sens,
            "window_gap_exact_decomposition": gap_exact,
            "timing": tim, "sensitivities": sens, "criteria_strict_window": crit_s,
            "criteria_inclusive_window": crit_i, "criteria_agree_with_agent": agree,
            "criteria_agree_with_agent_sensitivity": agree_sens}


def main():
    cboe, fd, fm, nav, ses, cal = load()
    P = pd.Period
    M = lambda s: P(s, "M")  # noqa: E731
    sig4 = signal_t4(cboe, fd, ses, 1)
    sig6 = signal_t6(cboe, ses, 1)
    t4s, df4s = monthly_test("T4", sig4, fm, fd, M("1990-01"), M("1995-01"), M("2026-10"), postpub=M("2009-07"))
    t4i, df4i = monthly_test("T4", sig4, fm, fd, M("1990-01"), M("1995-01"), M("2026-10"), postpub=M("2009-07"),
                             inclusive=True)
    t6s, df6s = monthly_test("T6", sig6, fm, fd, M("2006-01"), M("2009-01"), M("2026-10"))
    t6i, df6i = monthly_test("T6", sig6, fm, fd, M("2006-01"), M("2009-01"), M("2026-10"), inclusive=True)
    d5 = t5_frame(cboe, fd, nav, ses, 1)
    t5, boots = t5_test(d5)
    tim4 = timing_monthly("T4", lambda lag: signal_t4(cboe, fd, ses, lag), fm, fd, M("1990-01"), M("1995-01"),
                          M("2026-10"), M("2009-07"))
    tim6 = timing_monthly("T6", lambda lag: signal_t6(cboe, ses, lag), fm, fd, M("2006-01"), M("2009-01"),
                          M("2026-10"), None)
    tim5 = timing_t5(cboe, fd, nav, ses, t5["estimate"])

    sens4 = {"ct_restricted_strict": ct_restricted(df4s), "ct_restricted_inclusive_window": ct_restricted(df4i),
             "weight_variance_from_1926_strict": variance_from_1926(df4s, fm, False),
             "weight_variance_from_1926_inclusive_window": variance_from_1926(df4i, fm, True)}
    sens6 = {"ct_restricted_strict": ct_restricted(df6s), "ct_restricted_inclusive_window": ct_restricted(df6i),
             "weight_variance_from_1926_strict": variance_from_1926(df6s, fm, False),
             "weight_variance_from_1926_inclusive_window": variance_from_1926(df6i, fm, True)}

    # Exact split of the R2 gap between the two training windows by target month:
    # R2_strict - R2_inclusive = sum_T (e_incl(T)^2 / D_incl - e_strict(T)^2 / D_strict), D = prevailing-mean SSE of
    # each window. Public: only the total and the largest single month's share; the months stay private.
    def window_gap(s_, i_):
        d_s = float(((s_["y"] - s_["pm"]) ** 2).sum())
        d_i = float(((i_["y"] - i_["pm"]) ** 2).sum())
        c = (i_["y"] - i_["fc"]) ** 2 / d_i - (s_["y"] - s_["fc"]) ** 2 / d_s
        top = c.abs().idxmax()
        pub = {"r2_gap_strict_minus_inclusive": float(c.sum()),
               "check_equals_r2_difference": float(c.sum() - (r2_os(s_) - r2_os(i_))),
               "largest_single_month_contribution": float(c[top]),
               "largest_single_month_share": float(c[top] / c.sum()) if c.sum() != 0 else None,
               "n_months_forecast_differs": int((s_["fc"] - i_["fc"]).abs().gt(1e-15).sum())}
        priv = {str(k): float(c[k]) for k in c.abs().sort_values(ascending=False).index[:5]}
        return pub, priv
    gapx4, gap4 = window_gap(df4s, df4i)
    gapx6, gap6 = window_gap(df6s, df6i)
    excl = ~df4s.index.isin(pd.period_range("2020-03", "2020-06", freq="M"))
    sens4["r2_without_targets_2020_03_to_2020_06_strict"] = r2_os(df4s[excl])
    sens4["r2_without_targets_2020_03_to_2020_06_inclusive_window"] = r2_os(df4i[excl])

    # T5 extra diagnostics (named subsamples; no claims)
    rule, bh, turn, ex = t5_returns(d5, COST_SVXY)
    idx = d5.index
    def diff_without(mask):
        return sharpe(rule[mask], 252) - sharpe(bh[mask], 252)
    t5_diag = {"without_2018_02_05_and_2018_02_06": diff_without(~idx.isin(pd.DatetimeIndex(["2018-02-05",
                                                                                               "2018-02-06"]))),
               "without_2018_02_06": t5["diag_estimate_without_2018_02_06"],
               "without_all_of_2018_02": diff_without(~((idx >= "2018-02-01") & (idx <= "2018-02-28"))),
               "boot_p_centred_this_seed_stream": t5["boot_p_centred"]}
    t5_conv = {"alpha_on_bh_net_incl_entry_cost": None, "skewness_bias_corrected": float(stats.skew(rule, bias=False))}
    Xb = np.column_stack([np.ones(len(bh)), bh])
    b, se = nw_ols(rule, Xb, NW_ALPHA_T5)
    t5_conv["alpha_on_bh_net_incl_entry_cost"] = {"alpha_ann": 252 * b[0], "alpha_t": b[0] / se[0]}

    # spot checks of exploratory results of the agent (no claims). The monthly ones use the strict window, as the
    # repaired experiment does; the agent's values are read from its public JSON.
    aexp = json.loads(AGENT_JSON.read_text(encoding="utf-8"))["exploratory_no_claims"]
    s0 = signal_t4(cboe, fd, ses, 0)
    sig_vl = sig4.copy()
    sig_vl["x"] = (s0["vix"] / 100.0) ** 2 / 12.0 - sig4["rv21"]
    mt1 = month_table(ses, 1)
    S1 = pd.DatetimeIndex(mt1["S"])
    asof = cboe.reindex(ses).ffill()                    # last earlier close where a close is missing
    sig_vv = mt1.copy()
    sig_vv["x"] = (asof["VVIX"] / asof["VIX"]).reindex(S1).to_numpy()
    sig_sk = mt1.copy()
    sig_sk["x"] = asof["SKEW"].reindex(S1).to_numpy()
    spot_specs = {
        "t4_with_vix_of_last_session": (sig_vl, M("1990-01"), M("1995-01"), M("2009-07")),
        "vvix_over_vix_next_month_mkt": (sig_vv, M("2006-03"), M("2009-01"), None),
        "skew_next_month_mkt": (sig_sk, M("1990-01"), M("1995-01"), None),
    }
    exploratory_spot = {}
    for key, (sg, f0, e0, pp) in spot_specs.items():
        o_x, _ = monthly_test("X", sg, fm, fd, f0, e0, M("2026-10"), postpub=pp)
        ax = aexp[key]
        pairs = {"r2_os": (ax["oos"]["full"]["r2_os"], o_x["r2_os"]),
                 "cw_p": (ax["oos"]["full"]["clark_west_p_one_sided"], o_x["cw_p"]),
                 "r2_os_first_half": (ax["oos"]["first_half"]["r2_os"], o_x["r2_os_first_half"]),
                 "r2_os_second_half": (ax["oos"]["second_half"]["r2_os"], o_x["r2_os_second_half"]),
                 "sharpe_net": (ax["sharpe_net_1x"], o_x["sharpe_net"]),
                 "alpha_ann": (ax["alpha_on_mkt_net_1x"], o_x["alpha_ann"]),
                 "alpha_t": (ax["alpha_t"], o_x["alpha_t"]),
                 "share_positive_slope": (ax["share_months_positive_expanding_slope"], o_x["share_positive_slope"])}
        if pp is not None:
            pairs["r2_os_postpub"] = (ax["oos"]["post_publication"]["r2_os"], o_x["r2_os_postpub"])
        exploratory_spot[key] = {k: {"agent": a_, "reproduced": r_, "abs_diff": abs(a_ - r_)}
                                 for k, (a_, r_) in pairs.items()}
        exploratory_spot[key]["cer_gain_net"] = {"agent": ax["cer_gain_net_1x"], "reproduced_population_variance":
                                                 o_x["cer_gain_net"], "note": "the agent uses ddof 1 and a buy-and-hold "
                                                 "entry cost; small differences are that convention"}
        exploratory_spot[key]["n_train_first_forecast"] = o_x["n_train_first_forecast"]
    sset = set(ses)
    weeks = set()
    for per in pd.period_range(d5.index[0].to_period("M"), d5.index[-1].to_period("M"), freq="M"):
        fri = pd.date_range(per.start_time, per.end_time.normalize(), freq="W-FRI")[2]
        if fri not in sset:
            fri = ses[ses < fri][-1]
        weeks.add((fri - pd.Timedelta(days=fri.weekday())).normalize())
    monday = (d5.index - pd.to_timedelta(d5.index.weekday, unit="D")).normalize()
    w_exp = np.array([m_ in weeks for m_ in monday], float)
    r_exp, b_exp, _, _ = t5_returns(d5, COST_SVXY, w_exp)
    be, sb = nw_ols(r_exp, np.column_stack([np.ones(len(b_exp)), b_exp]), NW_ALPHA_T5)
    ae = aexp["rule_hold_only_in_monthly_expiry_weeks"]
    exploratory_spot["svxy_expiry_week_rule"] = {
        "share_days_invested": {"agent": ae["share_days_invested"], "reproduced": float(w_exp.mean())},
        "sharpe_net": {"agent": ae["sharpe_net"], "reproduced": sharpe(r_exp, 252)},
        "sharpe_diff_vs_buy_and_hold": {"agent": ae["sharpe_diff_vs_buy_and_hold_net"],
                                        "reproduced": sharpe(r_exp, 252) - sharpe(b_exp, 252)},
        "alpha_ann": {"agent": ae["alpha_on_svxy_ann"], "reproduced": 252 * be[0]},
        "alpha_t": {"agent": ae["alpha_t"], "reproduced": be[0] / sb[0]},
        "max_drawdown": {"agent": ae["max_drawdown"], "reproduced": max_drawdown(r_exp)}}
    for v in exploratory_spot["svxy_expiry_week_rule"].values():
        v["abs_diff"] = abs(v["agent"] - v["reproduced"])
    exploratory_spot["largest_abs_diff_excluding_cer"] = max(
        v["abs_diff"] for blk in exploratory_spot.values() if isinstance(blk, dict)
        for v in blk.values() if isinstance(v, dict) and "abs_diff" in v)
    exploratory_spot["note"] = ("exploratory, no claims; reproduced with this script's own code; monthly analyses on the "
                                "strict training window (as the repaired experiment)")

    aj = agent_json_numbers()
    svj = structured_vs_json(aj)
    c4 = monthly_check("T4", t4s, t4i, df4s, df4i, tim4, sens4, aj["T4"], gapx4)
    c6 = monthly_check("T6", t6s, t6i, df6s, df6i, tim6, sens6, aj["T6"], gapx6)
    a5 = aj["T5"]
    m5 = match_rule(a5["estimate"], t5["estimate"], a5["p_one_sided"], t5["boot_p_centred"], "sharpe")
    sec5 = {}
    for k_ag, v_me in (("half1", t5["half1_estimate"]), ("half2", t5["half2_estimate"]),
                       ("gross_sharpe", t5["sharpe_rule_gross"]), ("net_sharpe", t5["sharpe_rule_net"]),
                       ("net_sharpe_2x", t5["sharpe_rule_net_2x"]),
                       ("alpha_ann", t5_conv["alpha_on_bh_net_incl_entry_cost"]["alpha_ann"]),
                       ("alpha_t", t5_conv["alpha_on_bh_net_incl_entry_cost"]["alpha_t"]),
                       ("max_drawdown", t5["max_drawdown"]), ("worst_day", t5["worst_day"]),
                       ("skewness", t5_conv["skewness_bias_corrected"]), ("t_stat", t5["t_boot"])):
        ref = round3(v_me) if k_ag.startswith("worst_") else v_me    # worst_*: 3 significant digits in the agent JSON
        sec5[k_ag] = {"agent": a5[k_ag], "reproduced": v_me, "abs_diff": abs(a5[k_ag] - ref)}
    crit5 = {"criterion2": t5["criterion2"],
             "criterion3_agent_rule": bool(t5["criterion3_literal_rule_sharpe_2x"] and t5["criterion3_sharpe_diff_2x"]),
             "criterion3_literal_rule_sharpe_2x": t5["criterion3_literal_rule_sharpe_2x"],
             "criterion3_sharpe_diff_2x": t5["criterion3_sharpe_diff_2x"],
             "criterion4_alpha_svxy": t5["criterion4_alpha_svxy"]}
    agree5 = bool(crit5["criterion2"] == a5["c2"] and crit5["criterion3_agent_rule"] == a5["c3"]
                  and crit5["criterion4_alpha_svxy"] == a5["c4"])
    t5_pub = {k: v for k, v in t5.items()}
    c5 = {"id": "T5", "agent": a5, "reproduced": t5_pub, "match": m5, "secondary_vs_agent": sec5,
          "timing": tim5, "diagnostics_named_subsamples": t5_diag, "criteria": crit5, "criteria_agree_with_agent": agree5}

    def sec_count(c):
        return sum(1 for k, v in c["secondary_strict_window_vs_agent_primary"].items() if "abs_diff" in v or
                   v.get("both_null"))
    a4, a6 = aj["T4"], aj["T6"]
    c4["notes"] = (
        f"Agent primary (strict window, {t4s['n_train_first_forecast']} pairs at the first forecast) reproduced exactly: "
        f"R2_OS {t4s['r2_os']:.4f} (agent {a4['estimate']:.4f}), Clark-West t {t4s['cw_t']:.2f}, p {t4s['cw_p']:.3f} "
        f"(agent {a4['p_one_sided']:.3f}); halves {t4s['r2_os_first_half']:.4f} and {t4s['r2_os_second_half']:.4f}; "
        f"post-publication {t4s['r2_os_postpub']:.4f}. {sec_count(c4)} secondary numbers agree to the agent's 6 "
        f"significant digits (largest absolute difference {c4['secondary_largest_abs_diff']:.1e}, rounding). The "
        f"agent's sensitivity block (first-run inclusive window, {t4i['n_train_first_forecast']} pairs) equals this "
        f"script's inclusive window (R2_OS {t4i['r2_os']:.4f}, p {t4i['cw_p']:.3f}) and the first run's numbers. "
        f"Timing, strict window: one more session of lag {tim4['extra_lag_strict']:.4f}, signal one session late "
        f"{tim4['future_signal_strict']:.4f}, registered {tim4['registered_strict']:.4f}: the later signal does not help, "
        f"so there is no look-ahead signature. Placebo percentile {tim4['placebo_percentile_strict']:.1f} (median "
        f"placebo R2_OS {tim4['placebo_median_strict']:.4f}): the VRP forecasts do worse than most circular shifts, "
        f"mainly because of 2020 (without target months 2020-03 to 2020-06: "
        f"{sens4['r2_without_targets_2020_03_to_2020_06_strict']:.4f}).")
    c6["notes"] = (
        f"Agent primary (strict window, {t6s['n_train_first_forecast']} pairs) reproduced exactly: R2_OS "
        f"{t6s['r2_os']:.4f} (agent {a6['estimate']:.4f}), Clark-West t {t6s['cw_t']:.2f}, p {t6s['cw_p']:.3f} (agent "
        f"{a6['p_one_sided']:.3f}); halves {t6s['r2_os_first_half']:.4f} and {t6s['r2_os_second_half']:.4f}. "
        f"{sec_count(c6)} secondary numbers agree to 6 significant digits (largest absolute difference "
        f"{c6['secondary_largest_abs_diff']:.1e}). Sensitivity block (inclusive window, {t6i['n_train_first_forecast']} "
        f"pairs) reproduced exactly (R2_OS {t6i['r2_os']:.4f}, p {t6i['cw_p']:.3f}). Timing, strict window: one more "
        f"session of lag {tim6['extra_lag_strict']:.4f}, one session late {tim6['future_signal_strict']:.4f}, registered "
        f"{tim6['registered_strict']:.4f}; placebo percentile {tim6['placebo_percentile_strict']:.1f}. No look-ahead "
        "signature. Campbell-Thompson forecast restrictions (not registered) would make R2_OS positive; see issues.")
    c5["notes"] = (
        f"Unchanged by the repair: the agent's T5 block is identical to its first run. Exact reproduction of the "
        f"estimate ({t5['estimate']:.4f}), halves, regimes, alpha, drawdown, worst day and skewness; centred bootstrap p "
        f"{t5['boot_p_centred']:.4f} with this script's own draws (agent {a5['p_one_sided']:.4f}, Monte Carlo noise). "
        f"Timing: one more session of lag {tim5['extra_lag']:.4f}, same-day signal {tim5['future_signal']:.4f}, placebo "
        f"percentile {tim5['placebo_percentile']:.1f}. The registered alignment follows the prereg; the rule goes to cash "
        "right after volatility spikes and misses the rebounds, which is why it sits below every placebo.")

    attributions = licence_attributions()
    comp = {"agent_public_json": scan_public_json(AGENT_JSON, attributions), "agent_script": scan_script(AGENT_SCRIPT),
            "agent_script_rerun": AGENT_RERUN, "structured_result_vs_agent_json": svj}

    mechanics = {
        "calendar": cal,
        "t4_sample": f"{t4s['sample']} ({t4s['n_obs']} months); post-publication part 2009-07 to 2026-10 "
                     f"({t4s['n_postpub']} months); {t4s['half_split']}",
        "t6_sample": f"{t6s['sample']} ({t6s['n_obs']} months); {t6s['half_split']}",
        "t5_sample": f"{t5['sample']} ({t5['n_obs']} return days); {t5['half_split']}",
        "t5_regimes": {k: {"n_days": t5[k]["n_days"], "first": t5[k]["first"], "last": t5[k]["last"]}
                       for k in ("regime_minus_1x", "regime_minus_0_5x")},
        "costs": "T4, T6: 1 bp per side x |change in weight| each month, first entry included; T5: 5 bp per side x "
                 "|change in position|, buy-and-hold pays one entry; 2x costs double both",
        "borrow": "no short positions (T4, T6 weights in [0, 1.5]; T5 long SVXY or cash), so no borrow applies",
        "leverage_financing": "weights above 1 earn w x MKT excess return, i.e. financed at RF (clarification 1)",
        "rf_carried_forward_sessions_t5": t5["rf_carried_forward_days"],
        "svxy_splits": "etf_nav_d is on the current split basis; SVXY returns on and around its five split dates "
                       "(2012-10-05, 2014-01-24, 2017-07-17, 2018-09-18, 2024-04-11) show no split-sized jumps",
        "missing_input_closes": {"T4_decision_months_last_earlier_close_used":
                                 sig4.loc["1990-01":"2026-09"].query("vix_missing").index.astype(str).tolist(),
                                 "T6_decision_months_last_earlier_close_used":
                                 sig6.loc["2006-01":"2026-09"].query("x_missing").index.astype(str).tolist()},
        "t5_signal_missing_days": t5["ratio_missing"],
        "alpha_regressions": "T4, T6: monthly net excess return on French MKT excess return, NW 3 lags, x12; T5: daily "
                             "rule net excess return on SVXY excess return, NW 5 lags, x252",
        "bootstrap": f"stationary, mean block {BLOCK}, {B_BOOT} draws, seed {SEED}, paired, centred one-sided p "
                     "(clarification 14); this seed stream differs from the agent's, so p differs by Monte Carlo noise",
    }

    resolved_issues = [
        {"severity": "major", "test_id": "T4", "status": "resolved",
         "problem": "First verification: the agent's expanding regression, prevailing mean and weight variance at the "
                    "decision close of month m included the pair whose target is month m itself (59 pairs at the first "
                    "forecast), while the prereg's 'expanding' (estimated only on data before the decision date) and "
                    "clarification 9 give 58.",
         "evidence": f"The repaired primary uses the strict window for the regression, the prevailing mean and the weight "
                     f"variance ({a4['n_train_first_forecast']} pairs at the first forecast; the agent's code asserts the "
                     f"window at every forecast). R2_OS {a4['estimate']:.4f}, Clark-West t {a4['t_stat']:.2f}, p "
                     f"{a4['p_one_sided']:.3f}, halves {a4['half1']:.4f} and {a4['half2']:.4f}, post-publication "
                     f"{a4['postpub']:.4f}: equal to this script's strict window to every reported digit. The first-run "
                     "window is kept as a labelled sensitivity (tests.T4.sensitivity_inclusive_window), which equals this "
                     "script's inclusive window, and the recomputation is listed under deviations. The exploratory "
                     "monthly analyses use the same strict window (spot checks match). Label unchanged: not effective "
                     "(nominal p far above 0.05; criterion 2 fails)."},
        {"severity": "major", "test_id": "T6", "status": "resolved",
         "problem": "First verification: same training-window convention as T4 (35 pairs at the first forecast; the "
                    "prereg's reading gives 34).",
         "evidence": f"The repaired primary uses the strict window ({a6['n_train_first_forecast']} pairs). R2_OS "
                     f"{a6['estimate']:.4f}, Clark-West t {a6['t_stat']:.2f}, p {a6['p_one_sided']:.3f}, halves "
                     f"{a6['half1']:.4f} and {a6['half2']:.4f}: equal to this script's strict window to every reported "
                     "digit. The first-run window is kept as a labelled sensitivity (tests.T6.sensitivity_inclusive_window) "
                     "and equals this script's inclusive window; the recomputation is listed under deviations. Label "
                     "unchanged: not effective."},
    ]
    issues = [
        {"severity": "minor", "test_id": "T6",
         "problem": "Criterion 3 scored false by requiring the CER gain over buy-and-hold MKT to stay positive at 2x "
                    "costs as well as the Sharpe ratio. The prereg text ('net of twice the costs its Sharpe ratio (or "
                    f"alpha) is still positive') is met literally: net Sharpe at 2x costs {t6s['sharpe_net_2x']:.3f} "
                    f"(alpha at 2x {t6s['alpha_ann_2x']:.4f}). The agent reports both readings and lists the choice as "
                    "a deviation; the label is unchanged because criterion 2 fails and p >= 0.05.",
         "fix": "Let the audit score criterion 3 on the literal reading (true) or keep the stricter reading with the "
                "deviation note; either way the test is not effective."},
        {"severity": "minor", "test_id": "T5",
         "problem": "Criterion 3 scored false by requiring the Sharpe difference (not only the rule's own Sharpe) to be "
                    f"positive at 2x costs; the rule's own net Sharpe at 2x costs is {t5['sharpe_rule_net_2x']:.3f}. "
                    "Reported both ways by the agent; no effect on the label.",
         "fix": "None needed beyond keeping both readings visible."},
        {"severity": "minor", "test_id": "T4",
         "problem": "Criterion 4 uses alpha on French MKT instead of SPY (T4 and T6 trade French MKT per clarification 2; "
                    "SPY NAV starts in 2003-12 and carries no distributions). Listed as a deviation by the agent; "
                    f"sensible. The positive alpha ({t4s['alpha_ann']:.4f} a year, t {t4s['alpha_t']:.2f}) comes with beta "
                    f"{t4s['beta']:.2f}, so the weight rule's gain over buy-and-hold is mostly leverage.",
         "fix": "None."},
        {"severity": "minor", "test_id": "T5",
         "problem": "The T5 statistic is sensitive to the signal timing around volatility spikes: one more session of "
                    f"lag gives {tim5['extra_lag']:.4f}, the same-day (too late) signal gives {tim5['future_signal']:.4f}, "
                    f"against {t5['estimate']:.4f} registered; the registered statistic lies below all 200 circular-shift "
                    "placebos. The registered timing matches the prereg exactly (VIX3M/VIX of close t-1, held from close t "
                    "to t+1); the rule goes to cash just after spikes and misses short-volatility rebounds. Without the "
                    f"two spike days of 2018-02-05 and 2018-02-06 the difference stays negative "
                    f"({t5_diag['without_2018_02_05_and_2018_02_06']:.4f}). No look-ahead. Unchanged by the repair.",
         "fix": "None for the primary; the audit may mention the timing sensitivity when reporting T5."},
        {"severity": "minor", "test_id": "T4",
         "problem": "Small secondary convention differences, all explained: CER uses sample variance (ddof 1) and a "
                    "buy-and-hold entry cost in the agent's code (this verification reproduces its CER gain exactly "
                    "with those conventions); skewness is bias-corrected in the agent's code; turnover per year counts "
                    f"the first entry. The CER-based break-even ({a4['breakeven_bp']:.1f} bp agent, "
                    f"{t4s['breakeven_bp_cer']:.1f} bp with population variance and no entry cost for buy-and-hold) is a "
                    "documented choice because R2_OS has no cost dimension.",
         "fix": "None."},
        {"severity": "minor", "test_id": "T6",
         "problem": "Sensitivity outside the registered statistic: with Campbell-Thompson forecast restrictions (negative "
                    "forecasts set to zero, prevailing mean when the slope is negative; the prereg names none) T6 gives "
                    f"R2_OS {sens6['ct_restricted_strict']['r2_os']:.4f} (strict window) and "
                    f"{sens6['ct_restricted_inclusive_window']['r2_os']:.4f} (inclusive). The Clark-West p of those "
                    f"truncated forecasts is {sens6['ct_restricted_strict']['clark_west_p']:.3f} and "
                    f"{sens6['ct_restricted_inclusive_window']['clark_west_p']:.3f}, but its adjustment term is built for "
                    "unrestricted nested forecasts and is inflated by truncation; the unadjusted Diebold-Mariano p is "
                    f"{sens6['ct_restricted_strict']['diebold_mariano_p']:.3f} and "
                    f"{sens6['ct_restricted_inclusive_window']['diebold_mariano_p']:.3f}. The second half "
                    f"({sens6['ct_restricted_strict']['r2_os_second_half']:.4f}, strict) is below half the full-sample "
                    "value, so criterion 2 would fail too, and the weight rule (which already clips at zero) loses CER "
                    "against buy-and-hold. The unrestricted reading is the standard meaning of the statistic and was "
                    "in the agent's first-run script; switching now would be re-tuning after seeing results.",
         "fix": "None for the primary; the audit may note the sensitivity. For T4 the restricted variant stays negative "
                f"({sens4['ct_restricted_strict']['r2_os']:.4f}, strict)."},
        {"severity": "minor", "test_id": "T4",
         "problem": "The weight rule's CER gain depends on the window of the 'expanding variance of monthly MKT'. The "
                    f"agent uses the regression window (from 1990); with all French monthly data since 1926 (strict "
                    f"window) the mean weight falls from {t4s['mean_weight']:.2f} to "
                    f"{sens4['weight_variance_from_1926_strict']['mean_weight']:.2f} and the net CER gain over "
                    f"buy-and-hold becomes {sens4['weight_variance_from_1926_strict']['cer_gain_net']:.4f} (alpha "
                    f"{sens4['weight_variance_from_1926_strict']['alpha_ann']:.4f}, t "
                    f"{sens4['weight_variance_from_1926_strict']['alpha_t']:.2f}), so the agent's stricter criterion-3 "
                    "reading (CER gain at 2x costs > 0) would flip to false; the literal Sharpe reading and criterion 4 "
                    "stay true. Both windows are defensible; the verdict is unchanged.",
         "fix": "None; documented interpretation. Shows that T4's CER gain is leverage, not timing."},
    ]

    # ------------------------------------------------------------------ public JSON
    runtime = time.time() - T0
    ser_m = private_path("X2V_verify_monthly.parquet")
    ser_d = private_path("X2V_verify_daily.parquet")
    full_p = private_path("X2V_verify_full.json")
    doc = {
        "prefix": "X2V",
        "title": "Round 4 group X2 verification: independent re-implementation of T4, T5 and T6",
        "generated_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime_seconds": runtime,
        "prereg": "report/PREREG_round4.md (T4, T5, T6; clarifications 1, 8, 9, 14, 15)",
        "verified": {"script": rel(AGENT_SCRIPT), "public_json": rel(AGENT_JSON)},
        "script": rel(Path(__file__)),
        "private_outputs": [rel(ser_m), rel(ser_d), rel(full_p)],
        "inputs": ["data/clean/cboe_indices_d.parquet (VIX, VIX3M, COR3M; VVIX and SKEW for exploratory spot checks)",
                   "data/clean/factors_d.parquet (MKT, RF)",
                   "data/clean/factors_m.parquet (MKT, RF)", "data/clean/etf_nav_d.parquet (SVXY, returns only)",
                   "NYSE sessions: nyse_sessions() in src/fetch_cboe_indices.py (calendar only)"],
        "attribution": list(attributions.values()),
        "public_content": "statistics only: no series, no values keyed by date, no index, NAV or price levels",
        "method": {
            "written_before_reading_agent_script": True,
            "t4": "decision at each month's last session L; VRP = (VIX/100)^2/12 minus the sum of 21 squared French "
                  "daily MKT returns ending at the session before L; VIX of that session (last earlier close if "
                  "missing); target French monthly MKT excess return of the next month",
            "t6": "as T4 with COR3M of the session before L; pairs from 2006-01",
            "training_window": "strict (primary reading of this verification from the start, and now the agent's "
                               "primary): pairs whose target month ended before the decision date; inclusive (the "
                               "agent's first run, now its labelled sensitivity): also the pair whose target month "
                               "ends at the decision close",
            "r2_os": "1 - SSE(model) / SSE(prevailing mean), unrestricted forecasts, prevailing mean on the same window",
            "clark_west": "adjusted loss differential, Newey-West 3 lags (no small-sample correction), one-sided p",
            "weight_rule": "forecast / (2 x sample variance of the window's monthly MKT excess returns), clipped to "
                           "[0, 1.5]; net = w x MKT excess - cost x |change in w|",
            "cer": "12 x (mean - var) of monthly excess returns (gamma 2, population variance), strategy minus "
                   "buy-and-hold MKT",
            "t5": "position at close t = 1 if VIX3M/VIX of close t-1 > 1, held to close t+1; excess return = position x "
                  "(SVXY NAV return - RF) - 5 bp x |change in position|; RF carried forward after 2026-10-30",
            "halves": "first floor(n/2) observations, then the rest (T5 also with the middle day in the first half)",
        },
        "checks": {"T4": c4, "T5": c5, "T6": c6},
        "exploratory_spot_checks": exploratory_spot,
        "mechanics": mechanics,
        "compliance": comp,
        "m1_m2_timing": "M1 and M2 belong to group X1; not part of this verification",
        "resolved_issues": resolved_issues,
        "issues": issues,
        "revision": {
            "date": "2027-01-02",
            "why": "re-verification after the repair of the two major issues (T4 and T6 training window)",
            "script_changes": [
                "AGENT_STRUCTURED holds the repaired structured numbers; the first-run numbers are kept "
                "(AGENT_STRUCTURED_FIRST_RUN) and checked against the agent's sensitivity block",
                "monthly_check compares the agent's primary with this script's strict window and the agent's "
                "sensitivity block with this script's inclusive window; the label 'agent window' became 'inclusive "
                "window'; secondary numbers are compared on the strict window with the agent's conventions",
                "the R2 gap between the windows is split exactly by target month (each window's own prevailing-mean SSE "
                "as denominator), as in the agent's sensitivity block; the months stay in the private output",
                "exploratory spot checks: monthly analyses on the strict window with the agent's values read from its "
                "JSON; VVIX/VIX and SKEW next-month analyses added (VVIX and SKEW are read only for them)",
                "AGENT_RERUN refreshed with the re-run of the repaired script; docstring and output list corrected",
            ],
            "not_changed": "no statistic's implementation changed. Checked once against the first verification's "
                           "public JSON: the strict and inclusive reproductions of T4 and T6, the T5 reproduction "
                           "(same seed and code, so the same bootstrap draws) and all timing blocks are identical.",
        },
        "deviations": [
            {"item": "output location",
             "what": "This verification writes a statistics-only public file to results/ as the task asks, and its "
                     "full output to data/private_results/X2V_verify_full.json.",
             "why": "DATA_LICENSES.md rule 9 keeps full verification output private; the task asks for a public "
                    "statistics-only JSON. Both are met."},
            {"item": "verification script edited after its first run",
             "what": "see revision.script_changes",
             "why": "the task allows bringing the verifier in line with the repaired result and asks to note each "
                    "change; the re-implementation of every statistic is unchanged"},
        ],
        "verdict": {
            "T4": "reproduced (strict window, exact); not effective: R2_OS negative, p far above 0.05, criterion 2 fails",
            "T5": "reproduced (exact estimate; bootstrap p within Monte Carlo noise); not effective",
            "T6": "reproduced (strict window, exact); not effective: R2_OS negative, p above 0.3, criterion 2 fails",
        },
        "summary": (
            "Both major issues are resolved as the prereg asks: the repaired T4 and T6 primaries use the strict expanding "
            "window (pairs whose target month ended before the decision date; "
            f"{t4s['n_train_first_forecast']} and {t6s['n_train_first_forecast']} pairs at the first forecast) for the "
            "regression, the prevailing mean and the weight variance, and equal this script's strict window to every "
            f"reported digit (T4 R2_OS {t4s['r2_os']:.4f}, p {t4s['cw_p']:.3f}; T6 {t6s['r2_os']:.4f}, p "
            f"{t6s['cw_p']:.3f}). The first-run window is kept as a labelled sensitivity that also matches exactly "
            f"(T4 {t4i['r2_os']:.4f}, T6 {t6i['r2_os']:.4f}), and the recomputation is listed as a deviation. T5 is "
            f"unchanged and reproduced exactly (bootstrap p {t5['boot_p_centred']:.3f} here, {a5['p_one_sided']:.3f} "
            "agent). The extra-lag and late-signal checks show no look-ahead. All three stay not effective (every "
            f"one-sided p at least {min(t4s['cw_p'], t6s['cw_p'], t5['boot_p_centred'], a5['p_one_sided']):.2f}; "
            "criterion 2 fails). The agent's script is deterministic, reads only allowed inputs, and its "
            "public JSON is statistics only with the required attributions. The remaining issues are minor and "
            "change no label."),
    }
    doc = clean(doc)
    txt = json.dumps(public_copy(doc), indent=1, allow_nan=False, ensure_ascii=False)
    assert chr(0x2013) not in txt and chr(0x2014) not in txt
    own = scan_json_text(txt, {})
    assert not own["numeric_lists_longer_than_2"] and not own["date_keys"], own
    OUT_JSON.write_text(txt + "\n", encoding="utf-8")

    # ------------------------------------------------------------------ private outputs
    def mframe(df, pre):
        out = df[["x_m", "n_train", "a", "b", "fc", "pm", "var_y", "y", "w", "turn", "gross", "net", "bh"]].copy()
        out.columns = [f"{pre}_{c}" for c in out.columns]
        out.index = out.index.astype(str)
        return out
    monthly = pd.concat([mframe(df4s, "T4_strict"), mframe(df4i, "T4_inclusive"), mframe(df6s, "T6_strict"),
                         mframe(df6i, "T6_inclusive")], axis=1)
    monthly.index.name = "target_month"
    monthly.to_parquet(ser_m)
    daily = d5[["ratio", "w", "r", "rf"]].copy()
    daily["rule_net"], daily["bh_net"], daily["turn"] = rule, bh, turn
    daily.index.name = "return_date"
    daily.to_parquet(ser_d)
    full = dict(doc)
    full["private_detail"] = clean({"t5_bootstrap_quantiles": {q: float(np.quantile(boots, q))
                                                               for q in (0.01, 0.05, 0.5, 0.95, 0.99)},
                                    "t4_window_gap_by_target_month_r2_points": gap4,
                                    "t6_window_gap_by_target_month_r2_points": gap6})
    full_p.write_text(json.dumps(full, indent=1, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"T4 strict R2 {t4s['r2_os']:.4f} p {t4s['cw_p']:.3f} (agent primary {a4['estimate']:.4f} p "
          f"{a4['p_one_sided']:.3f}, match {c4['match_primary_strict_window']['match']}) | inclusive {t4i['r2_os']:.4f} "
          f"p {t4i['cw_p']:.3f} (agent sensitivity match {c4['match_sensitivity_inclusive_window']['match']})")
    print(f"T6 strict R2 {t6s['r2_os']:.4f} p {t6s['cw_p']:.3f} (agent primary {a6['estimate']:.4f} p "
          f"{a6['p_one_sided']:.3f}, match {c6['match_primary_strict_window']['match']}) | inclusive {t6i['r2_os']:.4f} "
          f"p {t6i['cw_p']:.3f} (agent sensitivity match {c6['match_sensitivity_inclusive_window']['match']})")
    print(f"secondary largest abs diff T4 {c4['secondary_largest_abs_diff']:.2e} T6 {c6['secondary_largest_abs_diff']:.2e}; "
          f"sensitivity T4 {c4['sensitivity_largest_abs_diff']:.2e} T6 {c6['sensitivity_largest_abs_diff']:.2e}; "
          f"exploratory {exploratory_spot['largest_abs_diff_excluding_cer']:.2e}; criteria agree "
          f"{c4['criteria_agree_with_agent']} {c5['criteria_agree_with_agent']} {c6['criteria_agree_with_agent']}")
    print(f"T5 diff {t5['estimate']:.4f} p {t5['boot_p_centred']:.4f} t {t5['t_boot']:.2f}")
    print("timing T4", {k: round(v, 4) if isinstance(v, float) else v for k, v in tim4.items()})
    print("timing T6", {k: round(v, 4) if isinstance(v, float) else v for k, v in tim6.items()})
    print("timing T5", {k: round(v, 4) if isinstance(v, float) else v for k, v in tim5.items()})
    print("structured vs agent JSON:", svj)
    print("compliance:", json.dumps(clean(comp), indent=None)[:1500])
    print(f"wrote {rel(OUT_JSON)}, {rel(ser_m)}, {rel(ser_d)}, {rel(full_p)} in {time.time() - T0:.1f} s")


if __name__ == "__main__":
    main()
