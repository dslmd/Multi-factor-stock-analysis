#!/usr/bin/env python3
"""X3 (round 4, family T): external fields that should reverse.

Runs T7 (ETF flow reversal across SPDR sector and industry funds), T8 (COT contrarian on SPY) and T9 (put/call
contrarian on SPY) once, as pre-registered in report/PREREG_round4.md (tables, and clarifications 1, 8 and 10-15),
plus the exploratory analyses that the pre-registration lists for these data (labelled exploratory, no claims).

Inputs (data/clean/, allowed round-4 panels only): etf_nav_d, etf_flow_known_d, etf_aum_known_d, etf_flow_flags_d,
etf_flow_meta.csv, cftc_cot_net_w, cboe_putcall_d, factors_d. The NYSE session calendar is the index of etf_nav_d.
Nothing else is read and no network request is made.

Outputs:
  results/X3_flows_positioning.json                          statistics only (public; worst_* to 3 significant digits)
  data/private_results/X3_flows_positioning_series.parquet   weekly, window and daily series (private, long format)
  data/private_results/figures/X3_cumulative_net.png         cumulative net excess returns (private)

Conventions (binding ones from the pre-registration and the task; choices for details it leaves open are marked *):
  * Returns are NAV price returns from etf_nav_d (current split basis, no distributions; clarification 1). Cash earns
    the French daily RF; RF after 2026-10-30 is the last value carried forward.
  * Strategy excess return over a period = w (r - RF) - costs - borrow, w set at the close that starts the period.
  * Costs = per-side cost x |change in target weight| at each rebalance, charged to the period that starts there (*
    target weights, not drifted weights). Borrow = annual rate / 52 per week on short notional (T7).
  * "2x costs" doubles the trading cost and the borrow (* the table is headed "Costs and borrow"); the T7 number with
    only the trading cost doubled is also reported. Break-even = the uniform per-side cost in bp at which the primary
    net statistic is zero, borrow kept at its table rate; null if the statistic is negative at zero trading cost.
  * Newey-West (Bartlett kernel, no small-sample correction). One-sided p-values in the predicted direction from the
    normal distribution. Sharpe ratios: sqrt(52) weekly (T7, T8 windows), sqrt(252) daily.
  * Halves split the evaluation sample at its middle observation: first n // 2 observations, then the rest.
  * Positions decided before the sample start are carried into it (continuing strategy), so the first period's cost
    is measured against the position held before the sample (*).
  * Periods run to the last NAV in the data (2026-12-30): the last T7 week and the last T8 window end there (*).
  * T7 ties at a quintile boundary (mostly funds with exactly zero 5-day flow): the tied funds share the remaining
    slots of that side equally (*). A fund needs a NAV at the rebalance close to be traded (*; binds only on
    2026-12-31, after the last evaluated rebalance).
  * T8 daily-frequency check uses 5 Newey-West lags (* not given in the pre-registration; same as the other daily
    tests). Window alphas are annualized with 52.
  * z-scores use the sample standard deviation (ddof 1). Skewness is the bias-corrected sample skewness. Maximum
    drawdown is measured on compounded net excess returns.

Run: python3 -B experiments/X3_flows_positioning.py
"""
from __future__ import annotations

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
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from data_terms import private_figure, private_path, rel  # noqa: E402

T0 = time.time()
SEED = 20270102            # fixed seed of round 4; X3 needs no random draws (no bootstrap in T7-T9)
CLEAN = ROOT / "data" / "clean"
OUT_JSON = ROOT / "results" / "X3_flows_positioning.json"
SERIES_FILE = "X3_flows_positioning_series.parquet"
FIG_FILE = "X3_cumulative_net.png"

# ----------------------------------------------------------------------------- universe and costs (clarification 10)
XL = ["XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY"]
IND = ["KBE", "KCE", "KIE", "KRE", "XAR", "XBI", "XES", "XHB", "XHE", "XHS", "XME", "XOP", "XPH", "XRT", "XSD", "XSW",
       "XTL", "XTN"]
UNIV = XL + IND
COST = np.array([2e-4 if t in XL else 5e-4 for t in UNIV])          # per side
BORROW = np.array([0.005 if t in XL else 0.01 for t in UNIV])       # per year on short notional
SPY_COST = 1e-4
SVXY_COST = 5e-4

T7_START, T7_END, T7_POSTPUB = "2006-01-01", "2026-12-31", "2021-07-01"
T8_START, T8_END = "2007-06-01", "2026-12-31"
T9_START, T9_END = "2004-11-01", "2026-12-31"
SVXY_SWITCH = "2018-02-28"          # SVXY -1x until 2018-02-27, -0.5x from 2018-02-28

# flag bits (results/D1_data.json); exploratory mask = every flag except GAP (bridged multi-day flow) and FIRST_OBS
FLAG_BITS = {"GAP": 1, "ROUND_TRIP": 2, "NAV_MISMATCH": 4, "SPLIT_DAY": 8, "AUM_MISMATCH": 16, "STALE": 32,
             "EXTREME_FLOW": 64, "NONPOSITIVE": 128, "FIRST_OBS": 256, "PREMIUM_GT10": 512, "SNAPSHOT": 1024,
             "BAD_OBS": 2048, "PREMIUM_BASIS": 4096}
MASK_BITS = sum(v for k, v in FLAG_BITS.items() if k not in ("GAP", "FIRST_OBS"))

# attribution texts, copied from DATA_LICENSES.md (checked verbatim below)
ATTRIBUTION = {
    "SSGA and other ETF issuers": "Daily NAV, shares outstanding and AUM from the issuers' public fund files (State "
                                  "Street SPDR, VanEck, ProShares, Direxion), used for non-commercial research and "
                                  "not redistributed.",
    "ProShares": "ProShares daily NAV/AUM files (proshares.com Data Downloads), used for non-commercial research and "
                 "not redistributed.",
    "Cboe": "Source: Cboe. VIX\u00ae is a registered trademark of Cboe Exchange, Inc.",
    "CFTC": "Source: CFTC Commitments of Traders.",
    "Ken French Data Library": "Portfolio and factor returns: Ken French Data Library "
                               "(https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), used "
                               "under the library's academic-use permission; not redistributed.",
}

# cited by title, journal and link (project convention in DATA_LICENSES.md; the linked pages name the authors)
LITERATURE = [
    "\"ETF Arbitrage, Non-Fundamental Demand, and Return Predictability\", Review of Finance 25(4): 937-972 (2021), "
    "doi:10.1093/rof/rfaa027. Short high-flow, long low-flow ETFs; the T7 hypothesis and its post-publication date "
    "2021-07.",
    "\"The behavior and performance of major types of futures traders\", Journal of Futures Markets 23(1): 1-31 "
    "(2003), https://ideas.repec.org/a/wly/jfutmk/v23y2003i1p1-31.html. COT positions of speculators and hedgers (T8).",
    "\"Investor sentiment, market timing, and futures returns\", Applied Financial Economics 13(12): 891-898 (2003), "
    "doi:10.1080/0960310032000129653. COT-based sentiment in S&P 500 index futures (T8).",
    "\"S&P futures returns and contrary sentiment indicators\", Journal of Futures Markets 21(5): 447-462 (2001), "
    "https://ideas.repec.org/a/wly/jfutmk/v21y2001i5p447-462.html. Put/call ratio and VIX as contrarian indicators "
    "(T9).",
    "\"The Information in Option Volume for Future Stock Prices\", Review of Financial Studies 19(3): 871-908 (2006), "
    "https://ideas.repec.org/a/oup/rfinst/v19y2006i3p871-908.html. Stock-level put/call information with the "
    "opposite sign to the contrarian market-level reading (T9 context).",
]


# ============================================================================= statistics helpers
def nw_ols(y, X, lags):
    """OLS with Newey-West (Bartlett) covariance, no small-sample correction. Returns coef, se, t, residuals."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    xtx_inv = np.linalg.inv(X.T @ X)
    b = xtx_inv @ (X.T @ y)
    e = y - X @ b
    u = X * e[:, None]
    s = u.T @ u
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        g = u[lag:].T @ u[:-lag]
        s = s + w * (g + g.T)
    v = xtx_inv @ s @ xtx_inv
    se = np.sqrt(np.diag(v))
    return b, se, b / se, e


def nw_mean_t(x, lags):
    x = np.asarray(x, float)
    b, se, t, _ = nw_ols(x, np.ones((len(x), 1)), lags)
    return float(b[0]), float(se[0]), float(t[0])


def p_one_sided(t, sign=+1):
    if t is None or not np.isfinite(t):
        return None
    return float(stats.norm.sf(t)) if sign > 0 else float(stats.norm.cdf(t))


def sharpe(x, ann):
    x = np.asarray(x, float)
    sd = x.std(ddof=1)
    return float(x.mean() / sd * math.sqrt(ann)) if sd > 0 else None


def max_drawdown(x):
    w = np.cumprod(1.0 + np.asarray(x, float))
    peak = np.maximum.accumulate(np.concatenate([[1.0], w]))[1:]
    return float((w / peak - 1.0).min())


def skewness(x):
    return float(stats.skew(np.asarray(x, float), bias=False))


def alpha_reg(y, x, lags, ann):
    """Intercept (annualized) and slope of y on x with Newey-West t."""
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    X = np.column_stack([np.ones(len(x)), x])
    b, se, t, e = nw_ols(y, X, lags)
    sst = ((y - y.mean()) ** 2).sum()
    return {"alpha_ann": float(b[0] * ann), "alpha_t": float(t[0]), "p_one_sided": p_one_sided(float(t[0]), +1),
            "beta": float(b[1]), "beta_t": float(t[1]), "r2": float(1.0 - (e ** 2).sum() / sst) if sst > 0 else None,
            "n": int(len(y))}


def perf(x, ann, lags):
    """Sharpe ratio with the Newey-West t of the mean (one-sided p for a positive mean) and related numbers."""
    x = np.asarray(x, float)
    m, se, t = nw_mean_t(x, lags)
    return {"sharpe": sharpe(x, ann), "nw_t_mean": t, "p_one_sided": p_one_sided(t, +1),
            "mean_ann": float(m * ann), "vol_ann": float(x.std(ddof=1) * math.sqrt(ann)), "n": int(len(x))}


def halves(n):
    h = n // 2
    return slice(0, h), slice(h, n)


def crit2(full, parts):
    """Pre-registered criterion 2: predicted (positive) sign and at least half the full-sample size in every part."""
    if full is None or not np.isfinite(full) or full <= 0:
        return False
    return bool(all(p is not None and np.isfinite(p) and p > 0 and p >= 0.5 * full for p in parts))


def clean_json(o):
    """NaN / inf -> None, numpy scalars -> Python scalars, recursively."""
    if isinstance(o, dict):
        return {str(k): clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(o).date())
    return o


def d2s(d):
    return None if d is None or pd.isna(d) else str(pd.Timestamp(d).date())


def rnd(v, k=6):
    return None if v is None or not np.isfinite(v) else round(float(v), k)


def sig(v, k=2):
    """Round to k significant digits (None for a missing value)."""
    return None if v is None or not np.isfinite(v) else float(f"{float(v):.{k}g}")


# ============================================================================= data
def load_data():
    nav = pd.read_parquet(CLEAN / "etf_nav_d.parquet", columns=UNIV + ["SPY", "SVXY"])
    sessions = pd.DatetimeIndex(nav.index)
    flow = pd.read_parquet(CLEAN / "etf_flow_known_d.parquet", columns=UNIV + ["SPY"])
    aum = pd.read_parquet(CLEAN / "etf_aum_known_d.parquet", columns=UNIV + ["SPY"])
    flags = pd.read_parquet(CLEAN / "etf_flow_flags_d.parquet", columns=UNIV)
    meta = pd.read_csv(CLEAN / "etf_flow_meta.csv").set_index("ticker")
    cot = pd.read_parquet(CLEAN / "cftc_cot_net_w.parquet",
                          columns=["report_date", "release_date", "release_rule", "avail_close",
                                   "SP500_lev_net_oi", "VIX_lev_net_oi", "VIX_nc_net_oi"])
    pc = pd.read_parquet(CLEAN / "cboe_putcall_d.parquet",
                         columns=["equity_pc", "total_pc", "source_equity", "source_total"])
    ff = pd.read_parquet(CLEAN / "factors_d.parquet", columns=["MKT", "RF"])
    return nav, sessions, flow, aum, flags, meta, cot, pc, ff


def check_attribution():
    text = " ".join((ROOT / "DATA_LICENSES.md").read_text(encoding="utf-8").split())
    missing = [k for k, v in ATTRIBUTION.items() if " ".join(v.split()) not in text]
    if missing:
        raise SystemExit(f"attribution text not found verbatim in DATA_LICENSES.md: {missing}")


# ============================================================================= T7 machinery
def week_last_sessions(sessions):
    s = pd.Series(sessions, index=sessions)
    return pd.DatetimeIndex(s.groupby(sessions.to_period("W-SUN")).max().to_numpy())


def flow_signal(flow, aum, nav_on_rows, h, mask=None, min_rows=60):
    """Signal of clarification 11: sum of the h rows of etf_flow_known_d ending at the row, divided by
    etf_aum_known_d h rows earlier; all h flows present, AUM positive, 60 rows with a known flow, NAV at the row."""
    f = flow if mask is None else flow.mask(mask & flow.notna(), 0.0)
    fsum = f.rolling(h, min_periods=h).sum()
    a = aum.shift(h)
    sig = fsum / a.where(a > 0)
    n_known = f.notna().cumsum()
    elig = sig.notna() & (n_known >= min_rows) & nav_on_rows
    return sig.where(elig)


def side_membership(vals, k):
    """Fractional membership of the k lowest values; ties at the boundary share the remaining slots."""
    order = np.argsort(vals, kind="mergesort")
    b = vals[order[k - 1]]
    below = vals < b
    tied = vals == b
    m = np.zeros(len(vals))
    m[below] = 1.0
    slots = k - int(below.sum())
    m[tied] = slots / float(tied.sum())
    return m / k, bool(tied.sum() > slots)


def side_by_ticker(vals, names, k):
    """Robustness variant: the k lowest values, ties broken by ticker (alphabetical); exactly k funds."""
    m = np.zeros(len(vals))
    m[np.lexsort((names, vals))[:k]] = 1.0 / k
    return m, False


def run_t7(sig, nav_u, nav_spy, rf, sessions, reb, last_nav, cost, borrow, want_daily=False, tie="share"):
    """Weekly long-short (bottom quintile long, top quintile short) from the rebalance close to the next one."""
    n_u = nav_u.shape[1]
    nav_np = nav_u.to_numpy(float)
    spy_np = nav_spy.to_numpy(float)
    rf_np = rf.to_numpy(float)
    pos_of = {d: i for i, d in enumerate(sessions)}
    sig_np = sig.reindex(reb).to_numpy(float)
    w_prev = np.zeros(n_u)
    rows, daily = [], []
    n_nan_fill = 0
    for i in range(len(reb) - 1):
        d, e = reb[i], reb[i + 1]
        s = sig_np[i]
        ok = ~np.isnan(s)
        n_elig = int(ok.sum())
        w = np.zeros(n_u)
        k = 0
        ties = 0
        if n_elig >= 10:
            k = n_elig // 5
            vals = s[ok]
            if tie == "ticker":
                names = np.array(nav_u.columns)[ok]
                lw, tl = side_by_ticker(vals, names, k)
                sw, ts = side_by_ticker(-vals, names, k)
            else:
                lw, tl = side_membership(vals, k)
                sw, ts = side_membership(-vals, k)
            w[ok] = lw - sw
            ties = int(tl) + int(ts)
        dw = np.abs(w - w_prev)
        turnover = float(dw.sum())
        cost1 = float((dw * cost).sum())
        borrow1 = float((np.clip(-w, 0.0, None) * borrow).sum() / 52.0)
        w_prev = w
        e_eff = min(e, last_nav)
        i0, i1 = pos_of[d], pos_of[e_eff]
        if i1 <= i0:
            continue
        days = sessions[i0 + 1:i1 + 1]
        held = w != 0
        if held.any():
            block = nav_np[i0:i1 + 1][:, held]
            if np.isnan(block).any():
                n_nan_fill += int(np.isnan(block).sum())
                block = pd.DataFrame(block).ffill().to_numpy()
            relv = block / block[0]
            vpath = relv @ w[held]                  # value of long minus short, 0 at the rebalance close
            pnl = np.diff(vpath)
        else:
            pnl = np.zeros(len(days))
        gross = float(pnl.sum())
        spy_ex = float(spy_np[i1] / spy_np[i0] - 1.0 - (np.prod(1.0 + rf_np[i0 + 1:i1 + 1]) - 1.0))
        rows.append({"end": e, "start": d, "n_days": len(days), "N": n_elig, "k": k, "ties": ties,
                     "gross": gross, "cost1": cost1, "borrow1": borrow1, "turnover": turnover,
                     "short_notional": float(np.clip(-w, 0.0, None).sum()), "spy_ex": spy_ex})
        if want_daily:
            alloc_b = borrow1 / len(days)
            for j, day in enumerate(days):
                daily.append({"date": day, "end": e, "gross": float(pnl[j]), "cost1": cost1 if j == 0 else 0.0,
                              "borrow1": alloc_b})
    wk = pd.DataFrame(rows).set_index("end")
    dl = pd.DataFrame(daily).set_index("date") if want_daily else None
    return wk, dl, n_nan_fill


def t7_summary(wk, label, primary=False, dl=None):
    """Statistics of a weekly long-short series over the T7 sample (weeks ending 2006-01 to 2026-12)."""
    s = wk.loc[T7_START:T7_END].copy()
    net = (s.gross - s.cost1 - s.borrow1).to_numpy()
    net2 = (s.gross - 2 * s.cost1 - 2 * s.borrow1).to_numpy()
    net2_tc = (s.gross - 2 * s.cost1 - s.borrow1).to_numpy()
    gross = s.gross.to_numpy()
    x = s.spy_ex.to_numpy()
    p_net = perf(net, 52, 4)
    out = {"label": label, "sample_start": d2s(s.index[0]), "sample_end": d2s(s.index[-1]), "n_weeks": int(len(s)),
           "net": p_net, "gross": perf(gross, 52, 4), "net_2x_costs": perf(net2, 52, 4),
           "net_2x_trading_cost_only": perf(net2_tc, 52, 4),
           "alpha_spy_net": alpha_reg(net, x, 4, 52)}
    # break-even: uniform per-side cost c with borrow at the table rate: mean(gross - borrow - c * turnover) = 0
    m_gb = float((s.gross - s.borrow1).mean())
    m_to = float(s.turnover.mean())
    m_c1 = float(s.cost1.mean())
    out["breakeven_cost_bp"] = (m_gb / m_to * 1e4) if (m_gb > 0 and m_to > 0) else None
    out["breakeven_cost_multiple_of_table"] = (m_gb / m_c1) if (m_gb > 0 and m_c1 > 0) else None
    active = s[s.k > 0]
    out["n_active_weeks"] = int(len(active))
    out["n_flat_weeks"] = int((s.k == 0).sum())
    out["active_weeks_start"] = d2s(active.index[0]) if len(active) else None
    out["mean_N_active_weeks"] = float(active.N.mean()) if len(active) else None
    out["mean_funds_per_side_active_weeks"] = float(active.k.mean()) if len(active) else None
    out["min_N_active_weeks"] = int(active.N.min()) if len(active) else None
    out["max_N_active_weeks"] = int(active.N.max()) if len(active) else None
    out["turnover_mean_per_week"] = float(s.turnover.mean())
    out["turnover_ann"] = float(s.turnover.mean() * 52)
    out["cost_drag_ann_1x"] = float(s.cost1.mean() * 52)
    out["borrow_drag_ann_1x"] = float(s.borrow1.mean() * 52)
    out["weeks_with_boundary_ties"] = int((s.ties > 0).sum())
    h1, h2 = halves(len(s))
    out["half1"] = {"start": d2s(s.index[h1][0]), "end": d2s(s.index[h1][-1]), **perf(net[h1], 52, 4)}
    out["half2"] = {"start": d2s(s.index[h2][0]), "end": d2s(s.index[h2][-1]), **perf(net[h2], 52, 4)}
    pp = s.index >= pd.Timestamp(T7_POSTPUB)
    out["postpub"] = {"start": d2s(s.index[pp][0]), "end": d2s(s.index[pp][-1]), **perf(net[pp], 52, 4)}
    out["max_drawdown_weekly_net"] = max_drawdown(net)
    out["skewness_weekly_net"] = skewness(net)
    out["worst_week_net"] = float(net.min())
    if primary:
        out["alpha_spy_gross"] = alpha_reg(gross, x, 4, 52)
        out["alpha_spy_net_2x_costs"] = alpha_reg(net2, x, 4, 52)
        out["alpha_half1"] = alpha_reg(net[h1], x[h1], 4, 52)
        out["alpha_half2"] = alpha_reg(net[h2], x[h2], 4, 52)
        out["alpha_postpub"] = alpha_reg(net[pp], x[pp], 4, 52)
        out["mean_short_notional"] = float(active.short_notional.mean()) if len(active) else None
        out["flat_weeks_after_first_active"] = int(((s.k == 0) & (s.index > active.index[0])).sum())
        if dl is not None:
            dd = dl[(dl.end >= pd.Timestamp(T7_START)) & (dl.end <= pd.Timestamp(T7_END))]
            dnet = (dd.gross - dd.cost1 - dd.borrow1).to_numpy()
            out["worst_day_net"] = float(dnet.min())
            out["skewness_daily_net"] = skewness(dnet)
            out["n_days"] = int(len(dnet))
            wk_check = float(np.abs(dd.groupby("end")[["gross"]].sum().gross.reindex(s.index).fillna(0).to_numpy()
                                    - s.gross.to_numpy()).max())
            out["check_daily_sums_equal_weekly_gross_max_abs_diff"] = wk_check
    return out


# ============================================================================= COT machinery (T8 and exploratory)
def cot_z(cot, col, window_days=364, min_reports=40):
    """z of one report column over the reports of the 364 days up to and including the report date (clar. 12)."""
    d = cot[["report_date", "release_date", "avail_close", col]].dropna(subset=[col]).copy()
    d = d.sort_values("report_date")
    rd = d["report_date"].to_numpy("datetime64[ns]")
    x = d[col].to_numpy(float)
    z = np.full(len(d), np.nan)
    nwin = np.zeros(len(d), dtype=int)
    span = np.timedelta64(window_days, "D")
    for j in range(len(d)):
        m = (rd > rd[j] - span) & (rd <= rd[j])
        nwin[j] = int(m.sum())
        if nwin[j] >= min_reports:
            sd = x[m].std(ddof=1)
            if sd > 0:
                z[j] = (x[j] - x[m].mean()) / sd
    d["z"] = z
    d["n_window"] = nwin
    return d


def add_entries(d, sessions):
    """Entry = close of the first NYSE session strictly after avail_close."""
    ac = pd.DatetimeIndex(d["avail_close"])
    not_session = int((~ac.isin(sessions)).sum())
    idx = sessions.searchsorted(ac.to_numpy(), side="right")
    ent = [sessions[i] if i < len(sessions) else pd.NaT for i in idx]
    d = d.copy()
    d["entry"] = pd.DatetimeIndex(ent)
    d = d.dropna(subset=["entry"])
    # if two reports share an entry close, the later report decides (none expected)
    n_dup = int(d["entry"].duplicated(keep="last").sum())
    d = d[~d["entry"].duplicated(keep="last")]
    return d, not_session, n_dup


def window_strategy(entries, pos, nav_asset, rf, sessions, last_date, cost, start):
    """Hold the asset when pos = 1 from the close of entries[j] to the close of entries[j+1] (or the data end).
    Returns the window table (compounded returns) and the daily series over the same sample."""
    sess_pos = {d: i for i, d in enumerate(sessions)}
    i_last = sess_pos[last_date]
    a = nav_asset.to_numpy(float)
    r = np.full(len(sessions), np.nan)
    r[1:] = a[1:] / a[:-1] - 1.0
    rf_np = rf.to_numpy(float)
    ent_i = np.array([sess_pos[e] for e in entries])
    pos = np.asarray(pos, float)
    rows = []
    for j in range(len(ent_i)):
        i0 = ent_i[j]
        i1 = min(ent_i[j + 1], i_last) if j + 1 < len(ent_i) else i_last
        if i1 <= i0:
            continue
        ra = r[i0 + 1:i1 + 1]
        if np.isnan(ra).any():
            raise RuntimeError("missing asset return inside a holding window")
        big_r = float(np.prod(1.0 + ra) - 1.0)
        big_f = float(np.prod(1.0 + rf_np[i0 + 1:i1 + 1]) - 1.0)
        prev = pos[j - 1] if j > 0 else 0.0
        rows.append({"entry": entries[j], "exit": sessions[i1], "n_days": int(i1 - i0), "pos": pos[j],
                     "switch": abs(pos[j] - prev), "x": big_r - big_f,
                     "gross": pos[j] * (big_r - big_f)})
    win = pd.DataFrame(rows).set_index("entry")
    win = win[win.index >= pd.Timestamp(start)]
    win["net"] = win["gross"] - cost * win["switch"]
    win["net2"] = win["gross"] - 2 * cost * win["switch"]
    # daily: w_t set at the close of t applies to the return of t+1
    wser = pd.Series(pos, index=pd.DatetimeIndex(entries)).reindex(sessions).ffill().fillna(0.0)
    wv = wser.to_numpy()
    first_day = sess_pos[win.index[0]] + 1
    idx = np.arange(first_day, i_last + 1)
    w_prev = wv[idx - 1]
    w_prev2 = wv[idx - 2]
    x_d = r[idx] - rf_np[idx]
    day = pd.DataFrame({"w": w_prev, "x": x_d, "gross": w_prev * x_d, "turn": np.abs(w_prev - w_prev2)},
                       index=sessions[idx])
    day["net"] = day["gross"] - cost * day["turn"]
    day["net2"] = day["gross"] - 2 * cost * day["turn"]
    return win, day


def breakeven_alpha(gross, turn, x, lags, ann):
    """Per-side cost (bp) at which the net alpha is zero: alpha(c) = alpha(gross) - c * alpha(turnover)."""
    ag = alpha_reg(gross, x, lags, ann)["alpha_ann"]
    at = alpha_reg(turn, x, lags, ann)["alpha_ann"]
    if ag is None or ag <= 0 or at <= 0:
        return None
    return float(ag / at * 1e4)


def expl_costs(gross, turn, x, cost, lags, ann, perf_key, alpha_key, bench):
    """Gross and 2x-cost results and break-even costs of an exploratory long-or-cash rule (added after the audit),
    with the definitions of the primary tests. Net at per-side cost c = gross - c x turnover, so the net mean and
    the net alpha fall linearly in c. '2x costs' doubles the per-side cost (no shorts, so no borrow).
    breakeven_cost_bp_alpha: c at which the net alpha on the benchmark is zero (as T8 and T9).
    breakeven_cost_bp_net_sharpe: c at which the mean net excess return, and so the net Sharpe ratio, is zero (as
    T7). A break-even is null, with the reason in breakeven_note, if its statistic is not positive at zero cost."""
    gross = np.asarray(gross, float)
    turn = np.asarray(turn, float)
    x = np.asarray(x, float)
    net2 = gross - 2.0 * cost * turn
    a_gross = alpha_reg(gross, x, lags, ann)
    out = {"cost_per_side_bp": cost * 1e4,
           perf_key.format("gross"): perf(gross, ann, lags),
           perf_key.format("net_2x_costs"): perf(net2, ann, lags),
           alpha_key.format("gross"): a_gross,
           alpha_key.format("net_2x_costs"): alpha_reg(net2, x, lags, ann)}
    reasons = []
    be_alpha = breakeven_alpha(gross, turn, x, lags, ann)
    if be_alpha is None:
        if a_gross["alpha_ann"] <= 0:
            reasons.append(f"breakeven_cost_bp_alpha is null: the gross alpha on {bench} is already negative, so no "
                           "cost level gives a positive net alpha.")
        else:
            reasons.append("breakeven_cost_bp_alpha is null: turnover has no positive alpha, so costs do not lower "
                           "the net alpha.")
    m_gross, m_turn = float(gross.mean()), float(turn.mean())
    be_mean = m_gross / m_turn * 1e4 if (m_gross > 0 and m_turn > 0) else None
    if be_mean is None:
        reasons.append("breakeven_cost_bp_net_sharpe is null: the gross mean excess return is already negative, so "
                       "no cost level gives a positive net Sharpe ratio." if m_gross <= 0 else
                       "breakeven_cost_bp_net_sharpe is null: the rule never trades.")
    out["breakeven_cost_bp_alpha"] = be_alpha
    out["breakeven_cost_bp_net_sharpe"] = be_mean
    if reasons:
        out["breakeven_note"] = " ".join(reasons)
    return out


# ============================================================================= put/call machinery (T9 and exploratory)
def putcall_z(series_on_sessions):
    """10-value mean of the last 10 available values; z over the last 252 sessions (at least 200 values)."""
    avail = series_on_sessions.dropna()
    ma = avail.rolling(10, min_periods=10).mean().reindex(series_on_sessions.index).ffill()
    mu = ma.rolling(252, min_periods=200).mean()
    sd = ma.rolling(252, min_periods=200).std(ddof=1)
    return (ma - mu) / sd


def overlapping_weights(z):
    """Entry signal at close t = 1 if z dated t-1 > 0; weight on the return t -> t+1 = mean of the last five entry
    signals (overlapping 5-day holds averaged)."""
    s = (z.shift(1) > 0).astype(float)
    return s, s.rolling(5, min_periods=1).sum() / 5.0


def daily_overlay(w, r_excess, cost):
    """Daily net excess returns of weight w_t (set at close t) on the return of t+1, cost per side on |dw|."""
    wv = w.to_numpy(float)
    rv = r_excess.to_numpy(float)
    idx = np.arange(2, len(wv))
    out = pd.DataFrame({"w": wv[idx - 1], "x": rv[idx], "turn": np.abs(wv[idx - 1] - wv[idx - 2])},
                       index=w.index[idx])
    out["gross"] = out["w"] * out["x"]
    out["net"] = out["gross"] - cost * out["turn"]
    out["net2"] = out["gross"] - 2 * cost * out["turn"]
    return out


def splice_check(series, source, z=None, s_entry=None, windows=(20, 60, 120)):
    """Level of a put/call ratio just before vs just after each change of its source file. These statistics are
    keyed by a date, so they are rounded (after the audit): relative changes to 2 significant digits, t-statistics
    to 1 decimal, p-values to 2 decimals (so the p-value does not give back a more precise t-statistic)."""
    src = source.reindex(series.index)
    v = series.dropna()
    so = src.reindex(v.index)
    chg = [d for d, a, b in zip(v.index[1:], so.iloc[:-1], so.iloc[1:]) if isinstance(a, str) and isinstance(b, str)
           and a != b]
    res = []
    for c in chg:
        i = v.index.get_loc(c)
        ent = {"boundary_first_date_of_new_source": d2s(c), "from_source": str(so.iloc[i - 1]),
               "to_source": str(so.iloc[i])}
        for W in windows:
            b = v.iloc[max(0, i - W):i].to_numpy()
            a = v.iloc[i:i + W].to_numpy()
            t, p = stats.ttest_ind(a, b, equal_var=False)
            ent[f"w{W}"] = {"n_before": int(len(b)), "n_after": int(len(a)),
                            "relative_change_of_mean": sig(a.mean() / b.mean() - 1.0, 2),
                            "welch_t": rnd(t, 1), "welch_p_two_sided": rnd(p, 2)}
        # how unusual is the 60-session relative change at the splice, among all dates of the series?
        W = 60
        m_before = v.rolling(W, min_periods=W).mean().shift(1)
        m_after = v[::-1].rolling(W, min_periods=W).mean()[::-1]
        relchg = (m_after / m_before - 1.0).dropna()
        at = float(m_after.loc[c] / m_before.loc[c] - 1.0)
        ent["w60_abs_relative_change_percentile_among_all_dates"] = rnd(float((relchg.abs() < abs(at)).mean()), 4)
        if s_entry is not None:
            after = s_entry.loc[c:].iloc[:252]
            ent["share_of_entry_signals_z_pos_in_252_sessions_after"] = rnd(float(after.mean()), 4)
        res.append(ent)
    return res


# ============================================================================= notes added after the round-4 audit
EXPL_COSTS_NOTE = (
    "Added after the audit. The four exploratory long-or-cash rules (SPY own flows, the two VIX-positioning SVXY "
    "rules and total put/call on French MKT) also show gross and 2x-cost results and break-even costs, with the "
    "definitions of the primary tests. 2x costs doubles the per-side cost (these rules hold no shorts, so there is "
    "no borrow). breakeven_cost_bp_alpha is the per-side cost in bp at which the net alpha on the rule's benchmark "
    "is zero (as T8 and T9); breakeven_cost_bp_net_sharpe is the per-side cost at which the mean net excess return, "
    "and so the net Sharpe ratio, is zero (as T7). A break-even is null when its statistic is not positive at zero "
    "cost; breakeven_note then gives the reason.")
ADDED_AFTER_AUDIT = {
    "date": "2027-01-02",
    "note": "Added after the round-4 audit (results/X_round4_summary.json). T7, T8 and T9 are unchanged.",
    "changes": [
        "Four exploratory net results now also show gross and 2x-cost results and break-even costs, as the "
        "pre-registration asks for every net result: the SPY own-flow rule, the two VIX-positioning SVXY rules and "
        "the total put/call rule on French MKT (definitions in exploratory.costs_note).",
        "deviations[0] and implementation_choices[4] no longer give the formation date of the T7 cash week or the "
        "size of the cost-only return in that week and the next one.",
        "The put/call source-change statistics (detail.T9 and the exploratory total put/call block) are rounded: "
        "relative changes to 2 significant digits, t-statistics to 1 decimal and p-values to 2 decimals (so a "
        "p-value does not give back a more precise t-statistic).",
    ],
}


# ============================================================================= main
def main():
    check_attribution()
    nav, sessions, flow, aum, flags, meta, cot, pc, ff = load_data()
    data_issues = []

    # ---- calendar, RF and returns
    last_session = sessions[-1]
    known_idx = flow.index
    assert known_idx[:-1].equals(sessions) and known_idx[-1] > last_session, "known panels are not on the calendar"
    flow = flow.loc[:last_session]
    aum = aum.loc[:last_session]
    rf = ff["RF"].reindex(sessions)
    rf_missing_inside = int(rf.loc[:ff.index[-1]].isna().sum())
    rf = rf.ffill()
    last_rf_date = ff.index[-1]
    if rf_missing_inside:
        data_issues.append(f"{rf_missing_inside} NYSE sessions up to {d2s(last_rf_date)} have no French RF; the "
                           "previous RF is used.")
    spy = nav["SPY"]
    last_nav_ssga = spy.last_valid_index()
    spy_r = spy / spy.shift(1) - 1.0
    spy_ex = spy_r - rf

    # ============================================================ T7
    nav_u = nav[UNIV]
    nav_rows = nav_u.notna()
    reb = week_last_sessions(sessions)
    sig5 = flow_signal(flow[UNIV], aum[UNIV], nav_rows, 5)
    wk7, dl7, nanfill7 = run_t7(sig5, nav_u, spy, rf, sessions, reb, last_nav_ssga, COST, BORROW, want_daily=True)
    t7 = t7_summary(wk7, "T7 primary: 5-day flow / AUM, no flags masked", primary=True, dl=dl7)
    t7["nav_cells_forward_filled_inside_holding_weeks"] = int(nanfill7)
    wk7t, _, _ = run_t7(sig5, nav_u, spy, rf, sessions, reb, last_nav_ssga, COST, BORROW, tie="ticker")
    s7t = wk7t.loc[T7_START:T7_END]
    t7["robustness_tie_break_by_ticker"] = {
        "note": "same rule with boundary ties broken by ticker order (exactly floor(N/5) funds per side); the "
                "primary shares tied slots equally",
        "net": perf((s7t.gross - s7t.cost1 - s7t.borrow1).to_numpy(), 52, 4),
        "gross_sharpe": sharpe(s7t.gross.to_numpy(), 52),
        "weeks_that_differ_from_primary": int((np.abs(s7t.gross - wk7.loc[T7_START:T7_END].gross) > 1e-12).sum())}
    # a fund with a signal but no NAV at the rebalance close (the NAV rule) inside the sample
    f_all = flow_signal(flow[UNIV], aum[UNIV], pd.DataFrame(True, index=flow.index, columns=UNIV), 5)
    rb_in = reb[(reb >= pd.Timestamp("2005-12-30")) & (reb < pd.Timestamp("2026-12-31"))]
    t7["fund_weeks_excluded_by_nav_rule_in_sample"] = int((f_all.reindex(rb_in).notna()
                                                          & ~nav_rows.reindex(rb_in)).sum().sum())

    # ============================================================ T8
    z8 = cot_z(cot, "SP500_lev_net_oi")
    z8, n_ac_not_session, n_dup_entry = add_entries(z8, sessions)
    z8["pos"] = (z8["z"] < 0).astype(float)          # NaN z -> cash
    win8, day8 = window_strategy(pd.DatetimeIndex(z8["entry"]), z8["pos"].to_numpy(), spy, rf, sessions,
                                 last_nav_ssga, SPY_COST, T8_START)
    win8 = win8.loc[:T8_END]
    t8_alpha = alpha_reg(win8.net, win8.x, 4, 52)
    t8_alpha_gross = alpha_reg(win8.gross, win8.x, 4, 52)
    t8_alpha_2x = alpha_reg(win8.net2, win8.x, 4, 52)
    h1, h2 = halves(len(win8))
    t8_h1 = alpha_reg(win8.net.iloc[h1], win8.x.iloc[h1], 4, 52)
    t8_h2 = alpha_reg(win8.net.iloc[h2], win8.x.iloc[h2], 4, 52)
    t8_daily_alpha = alpha_reg(day8.net, day8.x, 5, 252)
    t8_be = breakeven_alpha(win8.gross, win8.switch, win8.x, 4, 52)
    rep_in = z8[(z8["entry"] >= pd.Timestamp(T8_START)) & (z8["entry"] <= pd.Timestamp(T8_END))]
    gaps = rep_in["report_date"].diff().dt.days
    t8 = {
        "statistic": "alpha (annualized x52) of holding-window net excess returns on holding-window SPY excess returns,"
                     " Newey-West t with 4 lags",
        "sample_start": d2s(win8.index[0]), "sample_end": d2s(win8["exit"].iloc[-1]), "n_windows": int(len(win8)),
        "alpha_net": t8_alpha, "alpha_gross": t8_alpha_gross, "alpha_net_2x_costs": t8_alpha_2x,
        "breakeven_cost_bp": t8_be,
        "half1": {"start": d2s(win8.index[h1][0]), "end": d2s(win8["exit"].iloc[h1].iloc[-1]), **t8_h1},
        "half2": {"start": d2s(win8.index[h2][0]), "end": d2s(win8["exit"].iloc[h2].iloc[-1]), **t8_h2},
        "window_net": perf(win8.net.to_numpy(), 52, 4), "window_gross": perf(win8.gross.to_numpy(), 52, 4),
        "window_net_2x_costs": perf(win8.net2.to_numpy(), 52, 4),
        "daily_check_alpha_net_nw5": t8_daily_alpha,
        "daily_net": perf(day8.net.to_numpy(), 252, 5), "daily_net_2x_costs": perf(day8.net2.to_numpy(), 252, 5),
        "daily_sample_start": d2s(day8.index[0]), "daily_sample_end": d2s(day8.index[-1]), "n_days": int(len(day8)),
        "share_of_days_invested": float(day8.w.mean()), "share_of_windows_invested": float(win8.pos.mean()),
        "switches_per_year": float(win8.switch.sum() / (len(day8) / 252.0)),
        "mean_window_length_sessions": float(win8.n_days.mean()),
        "max_drawdown_daily_net": max_drawdown(day8.net.to_numpy()),
        "skewness_daily_net": skewness(day8.net.to_numpy()), "skewness_window_net": skewness(win8.net.to_numpy()),
        "worst_day_net": float(day8.net.min()),
        "first_report_with_z": d2s(z8.loc[z8["z"].notna(), "report_date"].iloc[0]),
        "min_reports_in_z_window_in_sample": int(rep_in["n_window"].min()),
        "max_reports_in_z_window_in_sample": int(rep_in["n_window"].max()),
        "report_gaps_longer_than_7_days_in_sample": int((gaps > 7).sum()),
        "avail_close_not_a_session": n_ac_not_session, "reports_sharing_an_entry_close": n_dup_entry,
        "entries_later_than_avail_date": int((z8["entry"] > z8.index.to_series()).sum()),
        "share_z_negative_in_sample": float((rep_in["z"] < 0).mean()),
    }

    # ============================================================ T9
    pc_s = pc.reindex(sessions)
    non_session_rows = [d2s(d) for d in pc.index.difference(sessions) if d >= sessions[0]]
    z9 = putcall_z(pc_s["equity_pc"])
    s9, w9 = overlapping_weights(z9)
    d9 = daily_overlay(w9, spy_ex, SPY_COST).loc[T9_START:T9_END].dropna(subset=["x"])
    t9_alpha = alpha_reg(d9.net, d9.x, 5, 252)
    t9_alpha_gross = alpha_reg(d9.gross, d9.x, 5, 252)
    t9_alpha_2x = alpha_reg(d9.net2, d9.x, 5, 252)
    h1, h2 = halves(len(d9))
    t9_h1 = alpha_reg(d9.net.iloc[h1], d9.x.iloc[h1], 5, 252)
    t9_h2 = alpha_reg(d9.net.iloc[h2], d9.x.iloc[h2], 5, 252)
    t9_be = breakeven_alpha(d9.gross, d9.turn, d9.x, 5, 252)
    splices9 = splice_check(pc_s["equity_pc"], pc_s["source_equity"], s_entry=s9)
    t9 = {
        "statistic": "alpha (annualized x252) of daily net excess returns on SPY daily excess returns, Newey-West t "
                     "with 5 lags",
        "sample_start": d2s(d9.index[0]), "sample_end": d2s(d9.index[-1]), "n_days": int(len(d9)),
        "alpha_net": t9_alpha, "alpha_gross": t9_alpha_gross, "alpha_net_2x_costs": t9_alpha_2x,
        "breakeven_cost_bp": t9_be,
        "half1": {"start": d2s(d9.index[h1][0]), "end": d2s(d9.index[h1][-1]), **t9_h1},
        "half2": {"start": d2s(d9.index[h2][0]), "end": d2s(d9.index[h2][-1]), **t9_h2},
        "daily_net": perf(d9.net.to_numpy(), 252, 5), "daily_gross": perf(d9.gross.to_numpy(), 252, 5),
        "daily_net_2x_costs": perf(d9.net2.to_numpy(), 252, 5),
        "mean_weight_invested": float(d9.w.mean()), "share_of_days_with_position": float((d9.w > 0).mean()),
        "share_of_entry_signals_z_pos": float(s9.loc[T9_START:T9_END].mean()),
        "turnover_ann": float(d9.turn.mean() * 252),
        "max_drawdown_daily_net": max_drawdown(d9.net.to_numpy()), "skewness_daily_net": skewness(d9.net.to_numpy()),
        "worst_day_net": float(d9.net.min()),
        "source_changes_equity_pc": splices9,
        "first_session_with_z": d2s(z9.first_valid_index()),
        "putcall_rows_not_nyse_sessions_dropped": non_session_rows,
    }

    # ============================================================ exploratory
    expl = {}
    # E1: T7 with 1-, 10- and 20-day flows
    for h in (1, 10, 20):
        sg = flow_signal(flow[UNIV], aum[UNIV], nav_rows, h)
        wk, _, _ = run_t7(sg, nav_u, spy, rf, sessions, reb, last_nav_ssga, COST, BORROW)
        expl[f"T7_flow_{h}d"] = t7_summary(wk, f"exploratory: T7 with {h}-day flow / AUM")
        expl[f"T7_flow_{h}d"]["_weekly"] = wk
    # E2: T7 with flagged cells masked (flows of flagged cells set to zero; flags are as-of, so shifted one row)
    fk = flags.reindex(flow.index).shift(1).fillna(0).astype(np.int64)
    mask = (fk & MASK_BITS) != 0
    sgm = flow_signal(flow[UNIV], aum[UNIV], nav_rows, 5, mask=mask)
    wkm, _, _ = run_t7(sgm, nav_u, spy, rf, sessions, reb, last_nav_ssga, COST, BORROW)
    expl["T7_flags_masked"] = t7_summary(wkm, "exploratory: T7 5-day flow with flagged flow cells set to zero "
                                              "(every flag except GAP and FIRST_OBS; ROUND_TRIP uses later data)")
    expl["T7_flags_masked"]["masked_flow_cells_in_universe"] = int((mask & flow[UNIV].notna()).sum().sum())
    expl["T7_flags_masked"]["_weekly"] = wkm

    # E3: SPY's own 5-day flows and next-week SPY excess returns
    f_spy = flow["SPY"].rolling(5, min_periods=5).sum() / aum["SPY"].shift(5).where(aum["SPY"].shift(5) > 0)
    pos_of = {d: i for i, d in enumerate(sessions)}
    rows = []
    for i in range(len(reb) - 1):
        d, e = reb[i], reb[i + 1]
        e_eff = min(e, last_nav_ssga)
        if pos_of[e_eff] <= pos_of[d]:
            continue
        sv = f_spy.loc[d]
        if not np.isfinite(sv):
            continue
        i0, i1 = pos_of[d], pos_of[e_eff]
        rows.append({"end": e, "sig": sv, "x": float(spy.iloc[i1] / spy.iloc[i0] - 1.0
                                                      - (np.prod(1.0 + rf.iloc[i0 + 1:i1 + 1].to_numpy()) - 1.0))})
    e3 = pd.DataFrame(rows).set_index("end").loc[T7_START:T7_END]
    zsig = (e3.sig - e3.sig.mean()) / e3.sig.std(ddof=1)
    reg = alpha_reg(e3.x, zsig, 4, 1)
    pos3 = (e3.sig < 0).astype(float)
    sw3 = pos3.diff().abs().fillna(pos3.iloc[0])
    net3 = pos3 * e3.x - SPY_COST * sw3
    expl["SPY_own_flows_next_week"] = {
        "label": "exploratory: SPY 5-day flow / AUM at the last session of each week vs SPY excess return over the "
                 "next week",
        "sample_start": d2s(e3.index[0]), "sample_end": d2s(e3.index[-1]), "n_weeks": int(len(e3)),
        "slope_per_1sd_of_signal_weekly_return": reg["beta"], "slope_nw4_t": reg["beta_t"],
        "slope_p_one_sided_negative": p_one_sided(reg["beta_t"], -1),
        "rule_hold_spy_next_week_if_outflow": {"net": perf(net3.to_numpy(), 52, 4),
                                               "alpha_spy": alpha_reg(net3, e3.x, 4, 52),
                                               "share_of_weeks_invested": float(pos3.mean()),
                                               **expl_costs(pos3 * e3.x, sw3, e3.x, SPY_COST, 4, 52, "{}",
                                                            "alpha_spy_{}", "SPY")},
    }

    # E4: VIX futures positioning and next-window SVXY
    svxy = nav["SVXY"]
    last_svxy = svxy.last_valid_index()
    first_svxy = svxy.first_valid_index()
    e4 = {"label": "exploratory: z of VIX futures net positioning / OI (364-day window as T8) vs the SVXY excess "
                   "return over the next holding window (entry at the close of the first session after "
                   "avail_close); positive slope = less crowded short volatility, better SVXY",
          "svxy_eras": "SVXY -1x until 2018-02-27, -0.5x from 2018-02-28 (ProShares)"}
    e4_series = {}
    for col in ("VIX_lev_net_oi", "VIX_nc_net_oi"):
        zz = cot_z(cot, col)
        zz, _, _ = add_entries(zz, sessions)
        zz = zz[zz["z"].notna()]
        start = max(pd.Timestamp(first_svxy) + pd.Timedelta(days=1), zz["entry"].iloc[0])
        zz = zz[zz["entry"] > pd.Timestamp(first_svxy)]
        win, day = window_strategy(pd.DatetimeIndex(zz["entry"]), (zz["z"] > 0).astype(float).to_numpy(), svxy, rf,
                                   sessions, last_svxy, SVXY_COST, start)
        zmap = pd.Series(zz["z"].to_numpy(), index=pd.DatetimeIndex(zz["entry"]))
        win["z"] = zmap.reindex(win.index).to_numpy()
        ent = {"sample_start": d2s(win.index[0]), "sample_end": d2s(win["exit"].iloc[-1]), "n_windows": int(len(win))}
        r_all = alpha_reg(win.x, win.z, 4, 1)
        ent["slope_all"] = {"slope": r_all["beta"], "nw4_t": r_all["beta_t"],
                            "p_one_sided_positive": p_one_sided(r_all["beta_t"], +1)}
        for nm, sel in (("era_minus1x", win.index < pd.Timestamp(SVXY_SWITCH)),
                        ("era_minus0p5x", win.index >= pd.Timestamp(SVXY_SWITCH))):
            rr = alpha_reg(win.x[sel], win.z[sel], 4, 1)
            ent[f"slope_{nm}"] = {"slope": rr["beta"], "nw4_t": rr["beta_t"], "n": rr["n"],
                                  "p_one_sided_positive": p_one_sided(rr["beta_t"], +1)}
        ent["rule_hold_svxy_if_z_pos"] = {"net": perf(win.net.to_numpy(), 52, 4),
                                          "buy_and_hold_svxy": perf(win.x.to_numpy(), 52, 4),
                                          "alpha_on_svxy": alpha_reg(win.net, win.x, 4, 52),
                                          "share_of_windows_invested": float(win.pos.mean()),
                                          "max_drawdown_daily_net": max_drawdown(day.net.to_numpy()),
                                          **expl_costs(win.gross, win.switch, win.x, SVXY_COST, 4, 52, "{}",
                                                       "alpha_on_svxy_{}", "buy-and-hold SVXY")}
        e4[col] = ent
        e4_series[col] = (win, day)
    expl["VIX_positioning_next_window_SVXY"] = e4

    # E5: put/call test on French MKT from 1995 with total_pc
    fsess = ff.index[ff.index >= pc.index[0]]
    pc_f = pc["total_pc"].reindex(fsess)
    z5 = putcall_z(pc_f)
    s5, w5 = overlapping_weights(z5)
    first_full = z5.first_valid_index()
    d5 = daily_overlay(w5, ff["MKT"].reindex(fsess), SPY_COST)
    d5 = d5.loc[fsess[fsess.get_loc(first_full) + 6]:]
    e5 = {"label": "exploratory: T9 construction with total_pc on French daily MKT (excess return), 1 bp per side",
          "sample_start": d2s(d5.index[0]), "sample_end": d2s(d5.index[-1]), "n_days": int(len(d5)),
          "alpha_mkt_net_nw5": alpha_reg(d5.net, d5.x, 5, 252), "daily_net": perf(d5.net.to_numpy(), 252, 5),
          "mean_weight_invested": float(d5.w.mean()),
          **expl_costs(d5.gross, d5.turn, d5.x, SPY_COST, 5, 252, "daily_{}", "alpha_mkt_{}_nw5", "French MKT")}
    pre = d5.loc[:"2004-10-31"]
    post = d5.loc["2004-11-01":]
    e5["part_before_2004_11"] = {"start": d2s(pre.index[0]), "end": d2s(pre.index[-1]),
                                 **alpha_reg(pre.net, pre.x, 5, 252)}
    e5["part_from_2004_11"] = {"start": d2s(post.index[0]), "end": d2s(post.index[-1]),
                               **alpha_reg(post.net, post.x, 5, 252)}
    e5["putcall_dates_not_in_french_calendar"] = int(len(pc.index[pc.index <= ff.index[-1]].difference(fsess)))
    e5["source_changes_total_pc"] = splice_check(pc_f, pc["source_total"].reindex(fsess), s_entry=s5)
    expl["putcall_total_on_french_MKT"] = e5

    # ============================================================ assemble tests
    n7 = t7
    t7_alpha = n7["alpha_spy_net"]
    tests = []
    tests.append({
        "id": "T7", "family": "T", "predicted_sign": "+",
        "statistic_name": "net Sharpe ratio (sqrt 52) of weekly long-short net returns; Newey-West t (4 lags) of the "
                          "mean weekly net return",
        "estimate": n7["net"]["sharpe"], "t_stat": n7["net"]["nw_t_mean"], "p_one_sided": n7["net"]["p_one_sided"],
        "sample_start": n7["sample_start"], "sample_end": n7["sample_end"], "n_obs": n7["n_weeks"],
        "net_sharpe": n7["net"]["sharpe"], "gross_sharpe": n7["gross"]["sharpe"],
        "net_sharpe_2x_costs": n7["net_2x_costs"]["sharpe"], "primary_net_at_2x_costs": n7["net_2x_costs"]["sharpe"],
        "alpha_ann": t7_alpha["alpha_ann"], "alpha_t": t7_alpha["alpha_t"],
        "breakeven_cost_bp": n7["breakeven_cost_bp"],
        "half1_estimate": n7["half1"]["sharpe"], "half2_estimate": n7["half2"]["sharpe"],
        "postpub_estimate": n7["postpub"]["sharpe"],
        "max_drawdown": n7["max_drawdown_weekly_net"], "skewness": n7["skewness_weekly_net"],
        "worst_day": n7.get("worst_day_net"),
    })
    tests.append({
        "id": "T8", "family": "T", "predicted_sign": "+",
        "statistic_name": t8["statistic"],
        "estimate": t8_alpha["alpha_ann"], "t_stat": t8_alpha["alpha_t"], "p_one_sided": t8_alpha["p_one_sided"],
        "sample_start": t8["sample_start"], "sample_end": t8["sample_end"], "n_obs": t8["n_windows"],
        "net_sharpe": t8["window_net"]["sharpe"], "gross_sharpe": t8["window_gross"]["sharpe"],
        "net_sharpe_2x_costs": t8["window_net_2x_costs"]["sharpe"],
        "primary_net_at_2x_costs": t8_alpha_2x["alpha_ann"],
        "alpha_ann": t8_alpha["alpha_ann"], "alpha_t": t8_alpha["alpha_t"], "breakeven_cost_bp": t8_be,
        "half1_estimate": t8_h1["alpha_ann"], "half2_estimate": t8_h2["alpha_ann"], "postpub_estimate": None,
        "max_drawdown": t8["max_drawdown_daily_net"], "skewness": t8["skewness_window_net"],
        "worst_day": t8["worst_day_net"],
    })
    tests.append({
        "id": "T9", "family": "T", "predicted_sign": "+",
        "statistic_name": t9["statistic"],
        "estimate": t9_alpha["alpha_ann"], "t_stat": t9_alpha["alpha_t"], "p_one_sided": t9_alpha["p_one_sided"],
        "sample_start": t9["sample_start"], "sample_end": t9["sample_end"], "n_obs": t9["n_days"],
        "net_sharpe": t9["daily_net"]["sharpe"], "gross_sharpe": t9["daily_gross"]["sharpe"],
        "net_sharpe_2x_costs": t9["daily_net_2x_costs"]["sharpe"],
        "primary_net_at_2x_costs": t9_alpha_2x["alpha_ann"],
        "alpha_ann": t9_alpha["alpha_ann"], "alpha_t": t9_alpha["alpha_t"], "breakeven_cost_bp": t9_be,
        "half1_estimate": t9_h1["alpha_ann"], "half2_estimate": t9_h2["alpha_ann"], "postpub_estimate": None,
        "max_drawdown": t9["max_drawdown_daily_net"], "skewness": t9["skewness_daily_net"],
        "worst_day": t9["worst_day_net"],
    })
    notes = {
        "T7": "29 funds of clarification 10 (XL* 2 bp and 0.5% borrow, others 5 bp and 1%). At the last session of "
              "each week: signal = sum of the 5 rows of etf_flow_known_d ending at that row / etf_aum_known_d 5 rows "
              "earlier (all 5 flows present, AUM > 0, at least 60 rows with a known flow); long the floor(N/5) "
              "lowest, short the floor(N/5) highest, equal weights, held to the next rebalance close; N < 10 is "
              "cash. Weekly net = long-leg NAV return - short-leg NAV return - costs - borrow. Post-publication "
              "part: weeks ending from 2021-07-01. Survivorship bias: today's funds only.",
        "T8": "z of SP500_lev_net_oi (TFF leveraged funds, futures only, net / OI) over the reports of the 364 days "
              "up to and including the report date (at least 40). If z < 0 hold SPY from the close of the first "
              "session after avail_close of the report to the close of the first session after avail_close of the "
              "next report, else cash; 1 bp per side. Alpha of compounded window net excess returns on compounded "
              "window SPY excess returns, Newey-West 4 lags, annualized x52.",
        "T9": "equity_pc on NYSE sessions; 10-value mean of the last 10 available values; z over the last 252 "
              "sessions (at least 200 values), dated t-1 for the decision at close t; weight on close t to t+1 = "
              "mean of the last five entry signals (1 if z > 0); 1 bp per side. Alpha of daily net excess returns "
              "on SPY daily excess returns, Newey-West 5 lags, annualized x252.",
    }
    for t in tests:
        t["notes"] = notes[t["id"]]
        est = t["estimate"]
        t["sign_as_predicted"] = bool(est is not None and est > 0)
        parts = [t["half1_estimate"], t["half2_estimate"]] + ([t["postpub_estimate"]] if t["id"] == "T7" else [])
        t["criterion2_halves_ok"] = crit2(est, parts)
        t["criterion3_2x_costs_ok"] = bool(t["primary_net_at_2x_costs"] is not None
                                           and t["primary_net_at_2x_costs"] > 0)
        t["criterion4_alpha_ok"] = bool(t["alpha_ann"] is not None and t["alpha_ann"] > 0)
        t["nominal_p_below_0_05"] = bool(t["p_one_sided"] is not None and t["p_one_sided"] < 0.05)

    fsd = pd.to_datetime(meta.loc[UNIV, "first_shares_date"])
    later = sorted(f"{t} ({fsd[t].strftime('%Y-%m')})" for t in UNIV if fsd[t] > pd.Timestamp("2006-12-31"))
    surv = {"n_funds_in_universe": len(UNIV),
            "n_funds_with_shares_data_by_2006": int((fsd <= pd.Timestamp("2006-12-31")).sum()),
            "later_entrants_first_shares_month": later,
            "note": "The universe (clarification 10) holds only SPDR sector and industry funds that exist today; "
                    "funds that closed before 2027 are not in the issuer files, so the cross-section has "
                    "survivorship bias (a closed fund is missing in the weeks it would have been ranked). A fund "
                    "enters once it has 60 rows of known flows."}
    t7["survivorship"] = surv

    # ============================================================ data issues
    flat_after = wk7.loc[T7_START:T7_END]
    first_active = flat_after.index[flat_after.k > 0][0]
    flat_after = flat_after[(flat_after.k == 0) & (flat_after.index > first_active)]
    flat_txt = "; ".join(f"week formed {d2s(r.start)} (N = {int(r.N)})" for _, r in flat_after.iterrows())
    # deviations and implementation choices name only the year of such a week and no cost sizes (audit, 2027-01-02)
    if len(flat_after) == 1:
        flat_year = flat_after.start.iloc[0].year
        flat_what = (f"One week in {flat_year} had fewer than 10 eligible funds after an issuer-wide error day was "
                     "removed, so it is a cash week; the cost of closing and reopening the positions is charged.")
        flat_once = f"this happens once, in {flat_year} (see deviations); the effect is negligible."
    else:
        flat_what = (f"{len(flat_after)} weeks after trading began had fewer than 10 eligible funds and are cash "
                     "weeks; the cost of closing and reopening the positions is charged.")
        flat_once = f"this happens {len(flat_after)} times (see deviations); the effect is negligible."
    data_issues += [
        "French daily RF is printed with 4 decimals (steps of 0.0001 per day), so daily cash returns and SPY excess "
        "returns carry a rounding error of up to 0.00005 per day; RF after 2026-10-30 is the last value carried "
        "forward (clarification 1).",
        "SSGA issuer-wide error day (as-of 2014-10-07, D1): the flow of that day is removed for most funds (BAD_OBS; "
        "the next flow bridges it), so under clarification 11 (all five flows present) the T7 rebalance after it has "
        f"N < 10 and its week is cash, with exit and re-entry costs. Cash weeks after trading began: {flat_txt}.",
        f"State Street NAVs end {d2s(last_nav_ssga)}: the last T7 week (formed {d2s(reb[-2])}) and the last T8 "
        f"window end there, and T9 ends there. SVXY (ProShares) NAVs end {d2s(last_svxy)}.",
        "Issuer files carry no distributions: strategy and benchmark returns are NAV price returns (clarification 1), "
        "so SPY excess returns and long-only alphas exclude dividends on both sides.",
        "Cboe put/call panel: the row dated 2025-01-09 (NYSE closed, national day of mourning) has zero volume and a "
        "ratio of 0; it is not an NYSE session and is dropped. equity_pc and total_pc are missing on 2003-10-20 "
        "(the 10-value mean carries the previous value).",
        "equity_pc comes from three Cboe files (2003-2012 archive, 2006-2019 CSV, daily JSON from 2019-10-07); the "
        "level changes at the splices are in T9 source_changes_equity_pc. The 252-session z absorbs a level shift "
        "only after about a year.",
        "cftc_cot_net_w keeps one report per avail_date (the later one when two reports become known before the same "
        f"session); in the T8 sample {t8['report_gaps_longer_than_7_days_in_sample']} gaps between consecutive "
        "report dates are longer than 7 days (shutdown catch-ups and holidays). From 2026-12-14 the COT is "
        "semiweekly, so the last z windows hold a few more reports and the last windows are about half a week.",
        "CFTC files hold the latest revised values, not the first release (D3 known issue).",
        "ETF flows are dated by the issuer's as-of date, not by the date of the AP orders (the SSGA order lag is not "
        "estimated without a price reference; D1 known issue). The known panels are used as given (row d = as-of "
        "value of d-1, usable at the close of d); this alignment was checked: etf_nav_known_d row d equals etf_nav_d "
        "row d-1 for every cell.",
        "T7 survivorship: the 29 funds are today's funds; closed SPDR industry funds are missing (clarification 10).",
    ]

    # ============================================================ deviations (small, listed for transparency)
    rt = t7["robustness_tie_break_by_ticker"]
    deviations = [
        {"item": "T7 cash week after trading began",
         "what": flat_what,
         "why": "Cash means the positions are closed, and costs on weight changes are charged at every rebalance "
                "(clarification 1 and the cost rule). Effect on the statistics is negligible."},
        {"item": "2x costs (T7)",
         "what": "'2x costs' doubles both the per-side trading cost and the borrow rate; the variant with only the "
                 f"trading cost doubled is also reported (T7 net Sharpe {t7['net_2x_trading_cost_only']['sharpe']:.2f}"
                 f" vs {t7['net_2x_costs']['sharpe']:.2f}).",
         "why": "The pre-registration shows net results 'at twice these costs' under a table headed 'Costs and "
                "borrow', while the task text separates costs from borrow. Both readings are reported; T8 and T9 "
                "have no short positions, so only T7 is affected."},
        {"item": "T7 boundary ties",
         "what": f"In {t7['weeks_with_boundary_ties']} of {t7['n_weeks']} weeks signals tie at a quintile boundary "
                 "(mostly funds with zero 5-day flow); the tied funds share the remaining slots equally, so a side "
                 "then holds floor(N/5) fund-equivalents rather than exactly floor(N/5) funds.",
         "why": "Ties have no natural order; sharing is symmetric and deterministic. Robustness with ties broken by "
                f"ticker order: net Sharpe {rt['net']['sharpe']:.3f}, NW t {rt['net']['nw_t_mean']:.2f} "
                f"({rt['weeks_that_differ_from_primary']} weeks differ)."},
        {"item": "Exploratory VIX positioning and SVXY",
         "what": "'Next-week SVXY' is measured over the next COT holding window (from the close of the first session "
                 "after avail_close to the next such close; about one week, half a week at the very end).",
         "why": "Keeps the positioning information point-in-time with the same timing as T8."},
    ]

    # ============================================================ private series
    rec = []

    def add(series_name, s):
        s = pd.Series(s).dropna()
        rec.append(pd.DataFrame({"date": pd.DatetimeIndex(s.index), "series": series_name,
                                 "value": s.to_numpy(float)}))

    w7 = wk7.loc[T7_START:T7_END]
    add("T7_week_net", w7.gross - w7.cost1 - w7.borrow1)
    add("T7_week_gross", w7.gross)
    add("T7_week_net_2x", w7.gross - 2 * w7.cost1 - 2 * w7.borrow1)
    add("T7_week_spy_excess", w7.spy_ex)
    add("T7_week_N", w7.N)
    add("T7_week_funds_per_side", w7.k)
    add("T7_week_turnover", w7.turnover)
    dd7 = dl7[(dl7.end >= pd.Timestamp(T7_START)) & (dl7.end <= pd.Timestamp(T7_END))]
    add("T7_day_net", dd7.gross - dd7.cost1 - dd7.borrow1)
    add("T8_window_net_by_entry", win8.net)
    add("T8_window_spy_excess_by_entry", win8.x)
    add("T8_window_position_by_entry", win8.pos)
    add("T8_z_by_entry", pd.Series(z8["z"].to_numpy(), index=pd.DatetimeIndex(z8["entry"])))
    add("T8_day_net", day8.net)
    add("T8_day_weight_prev_close", day8.w)
    add("T9_day_net", d9.net)
    add("T9_day_weight_prev_close", d9.w)
    add("T9_z_equity_pc", z9)
    add("SPY_day_excess", spy_ex.loc[T9_START:T9_END])
    for h in (1, 10, 20):
        wk = expl[f"T7_flow_{h}d"].pop("_weekly").loc[T7_START:T7_END]
        add(f"EXPL_T7_flow_{h}d_week_net", wk.gross - wk.cost1 - wk.borrow1)
    wk = expl["T7_flags_masked"].pop("_weekly").loc[T7_START:T7_END]
    add("EXPL_T7_flags_masked_week_net", wk.gross - wk.cost1 - wk.borrow1)
    add("EXPL_SPY_flow5_signal_by_week_end", e3.sig)
    add("EXPL_SPY_rule_week_net", net3)
    for col, (win, day) in e4_series.items():
        add(f"EXPL_{col}_z_by_entry", win.z)
        add(f"EXPL_{col}_SVXY_rule_window_net", win.net)
    add("EXPL_total_pc_MKT_day_net", d5.net)
    series = pd.concat(rec, ignore_index=True)
    series_path = private_path(SERIES_FILE)
    series.to_parquet(series_path, index=False)

    # ============================================================ private figure
    fig_path = private_figure(FIG_FILE)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(3, 1, figsize=(9, 10))
        nw7 = w7.gross - w7.cost1 - w7.borrow1
        axes[0].plot(nw7.index, np.cumsum(np.log1p(nw7.to_numpy())), label="T7 net (weekly long-short)")
        axes[0].set_title("T7 ETF flow reversal, cumulative log net return")
        axes[1].plot(day8.index, np.cumsum(np.log1p(day8.net.to_numpy())), label="T8 net excess")
        axes[1].plot(day8.index, np.cumsum(np.log1p(day8.x.to_numpy())), label="SPY excess", alpha=0.6)
        axes[1].set_title("T8 COT contrarian")
        axes[2].plot(d9.index, np.cumsum(np.log1p(d9.net.to_numpy())), label="T9 net excess")
        axes[2].plot(d9.index, np.cumsum(np.log1p(d9.x.to_numpy())), label="SPY excess", alpha=0.6)
        axes[2].set_title("T9 put/call contrarian")
        for ax in axes:
            ax.legend(loc="upper left")
            ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_path, dpi=110)
        plt.close(fig)
        fig_written = True
    except Exception as exc:   # figure is optional
        fig_written = False
        data_issues.append(f"private figure not written: {type(exc).__name__}")

    # ============================================================ public JSON
    implementation_choices = [
        "Costs are charged on |change in target weight| at each rebalance (weights not drifted within the week), to "
        "the period that starts at that rebalance; the first entry is charged, no final exit.",
        "2x costs doubles both the per-side trading cost and the borrow rate; T7 also reports trading cost doubled "
        "with borrow at 1x (net_2x_trading_cost_only).",
        "Break-even cost: the uniform per-side cost (bp, the same for all funds in T7) at which the primary net "
        "statistic is zero, with borrow at its table rate; T7 also reports it as a multiple of the cost table.",
        "T7 boundary ties (equal signals, in practice funds with zero 5-day flow) share the remaining slots of the "
        "side equally, so each side always carries floor(N/5) fund-equivalents of equal weight.",
        "T7 requires a NAV at the rebalance close (binds only on 2026-12-31, after the last evaluated rebalance); "
        "weeks are labelled by their end date and the sample holds weeks ending 2006-01-01 to 2026-12-31, "
        "including the early weeks with N < 10 as zero-return (cash) weeks. A cash week that follows an active "
        "week carries the cost of closing the positions, and the next active week the cost of reopening them; "
        + flat_once,
        "Exploratory VIX positioning: 'next week' is the next COT holding window as in T8 (about one week); SVXY "
        "buy-and-hold over the same windows is the benchmark of the rule's alpha.",
        "T7 weekly return = equal-weight buy-and-hold legs from rebalance close to rebalance close (mean of fund NAV "
        "returns per leg); the daily P&L used for the worst day sums exactly to the weekly return (cost on the "
        "first day of the week, borrow spread over its days).",
        "T8 windows are selected by entry close (2007-06-01 onward); the window return is compounded; net = position x "
        "(SPY window return - RF window return) - 1 bp x |change of position|. Alphas at window frequency are "
        "annualized with 52; the daily check uses 5 Newey-West lags.",
        "T8 and T9 carry positions decided before the sample start into it (continuing strategy).",
        "T9: the 10-value mean uses the last 10 available equity_pc values on NYSE sessions; z = (mean - its mean "
        "over the last 252 sessions) / its standard deviation there (ddof 1, at least 200 values); entry signal at "
        "close t = 1 if z dated t-1 > 0; weight on t -> t+1 = mean of the entry signals of t-4..t.",
        "z-scores use ddof 1; skewness is bias-corrected; maximum drawdown is on compounded net excess returns "
        "(weekly for T7, daily for T8 and T9); the worst day of T7 is from its daily P&L.",
        "Newey-West without small-sample correction (equal to statsmodels HAC with its default settings).",
    ]
    public = {
        "prefix": "X3",
        "title": "Round 4 group X3: external fields that should reverse (ETF flows, futures positioning, option "
                 "demand); tests T7, T8, T9",
        "family": "T",
        "prereg": "report/PREREG_round4.md (tables T7-T9; clarifications 1, 8, 10-15)",
        "script": rel(Path(__file__)),
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_seconds": None,
        "holm_note": "Raw one-sided p-values; Holm's correction (criterion 1) is applied later by the audit.",
        "added_after_audit": ADDED_AFTER_AUDIT,
        "inputs": ["data/clean/etf_nav_d.parquet", "data/clean/etf_flow_known_d.parquet",
                   "data/clean/etf_aum_known_d.parquet", "data/clean/etf_flow_flags_d.parquet",
                   "data/clean/etf_flow_meta.csv", "data/clean/cftc_cot_net_w.parquet",
                   "data/clean/cboe_putcall_d.parquet", "data/clean/factors_d.parquet"],
        "attribution": ATTRIBUTION,
        "terms_note": "Statistics only. No series, no values keyed by date, no levels of NAV, AUM, flows, put/call "
                      "ratios or positions; series and figures are in data/private_results/.",
        "implementation_choices": implementation_choices,
        "tests": tests,
        "detail": {"T7": t7, "T8": t8, "T9": t9},
        "exploratory": {"note": "Exploratory, no claims (pre-registration section 'Secondary and exploratory "
                                "analyses').", "costs_note": EXPL_COSTS_NOTE, **expl},
        "deviations": deviations,
        "data_issues": data_issues,
        "literature": LITERATURE,
        "private_outputs": [rel(series_path)] + ([rel(fig_path)] if fig_written else []),
        "seed": SEED,
    }
    public["run_seconds"] = round(time.time() - T0, 1)
    public = clean_json(public)
    public = public_copy(public)        # worst_* values to 3 significant digits, plus the public_rounding note
    txt = json.dumps(public, indent=1, allow_nan=False, ensure_ascii=False)
    self_check(txt)
    OUT_JSON.write_text(txt + "\n", encoding="utf-8")
    print(f"wrote {rel(OUT_JSON)}, {rel(series_path)} ({len(series)} rows)"
          + (f", {rel(fig_path)}" if fig_written else ""))
    for t in tests:
        print(f"{t['id']}: estimate {t['estimate']:.4f}  t {t['t_stat']:.2f}  p {t['p_one_sided']:.4f}  "
              f"n {t['n_obs']}  c2 {t['criterion2_halves_ok']} c3 {t['criterion3_2x_costs_ok']} "
              f"c4 {t['criterion4_alpha_ok']}")
    print(f"run {public['run_seconds']} s")


def self_check(txt):
    """Refuse to write a public file with dashes, absolute paths, date-keyed values or long numeric lists."""
    bad = []
    if "\u2014" in txt or "\u2013" in txt:
        bad.append("em or en dash")
    if re.search(r"(/home/|/tmp/|/root/|[A-Za-z]:\\\\)", txt):
        bad.append("absolute path")
    if re.search(r'"\d{4}-\d{2}-\d{2}"\s*:', txt):
        bad.append("date used as a key")
    obj = json.loads(txt)

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            if sum(isinstance(v, (int, float)) and not isinstance(v, bool) for v in o) > 12:
                bad.append("long numeric list")
            for v in o:
                walk(v)
    walk(obj)
    if bad:
        raise SystemExit(f"public JSON failed the self-check: {sorted(set(bad))}")


# ============================================================================= public copy
PUBLIC_ROUNDING = ("Worst-day, worst-week and worst-month values are given to 3 significant digits in this public "
                   "copy. Full values are in the private copy or can be recomputed from the private series.")


def round3(x):
    """3 significant digits for a finite float; ints, bools, None and strings are returned unchanged."""
    return float(format(x, ".3g")) if isinstance(x, float) and math.isfinite(x) else x


def public_copy(doc):
    """The document as written to results/ (added after the round-4 audit). The worst day, week or month of a rule
    that holds one fund is a single issuer NAV observation, so every value under a key that starts with 'worst_'
    (every float inside a dict or list there too) and the floats of a list whose first element is a 'worst_...'
    string get 3 significant digits (round3), and a text that states a worst day, week or month prints its numbers
    of 4 or more significant digits with 3. Adds the fixed public_rounding note. Nothing is recomputed and the input
    is not changed."""
    def num(m):
        tok = m.group()
        digits = re.split("[eE]", tok.lstrip("+-"))[0].replace(".", "").lstrip("0")
        return format(float(tok), ".3g") if len(digits) >= 4 else tok

    def walk(o, worst=False):
        if isinstance(o, dict):
            return {k: walk(v, worst or str(k).startswith("worst_")) for k, v in o.items()}
        if isinstance(o, list):
            row = bool(o) and isinstance(o[0], str) and o[0].startswith("worst_")
            return [walk(v, worst or row) for v in o]
        if isinstance(o, str):
            if re.search(r"worst[\s_-]*(day|daily|week|month)", o, flags=re.I):
                return re.sub(r"(?<![\w.])[-+]?\d+\.\d+(?:[eE][-+]?\d+)?", num, o)
            return o
        return round3(o) if worst else o

    out = walk(doc)
    out["public_rounding"] = PUBLIC_ROUNDING
    return out


if __name__ == "__main__":
    main()
