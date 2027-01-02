#!/usr/bin/env python3
"""X3V: independent verification of round-4 group X3 (tests T7, T8, T9).

Written from report/PREREG_round4.md (including clarifications 1-15) and the data reports, without reading the
experiment script first. Every primary statistic is rebuilt from the clean panels with separate code:

  T7  weekly long-short ETF flow reversal across 29 SPDR sector and industry funds (clarifications 10, 11)
  T8  COT leveraged-fund contrarian rule on SPY (clarification 12)
  T9  equity put/call contrarian rule on SPY (clarification 13)

Then the script runs timing checks (one more session of lag, one session of look-ahead, 200 random circular
shifts of at least one year), mechanics checks (samples, costs, borrow, RF carry-forward, splits, halves, 2x costs,
alpha regressions, criteria 2-4) and compliance checks of the experiment files.

Inputs (allowed list only): etf_nav_d, etf_flow_known_d, etf_aum_known_d, etf_flow_meta.csv, cftc_cot_net_w,
cboe_putcall_d, factors_d. Outputs: data/private_results/X3V_verify_full.json (statistics only, full precision),
results/X3V_verify.json (the same document with worst_* values to 3 significant digits and a public_rounding note)
and data/private_results/X3V_verify_series.parquet (private series).

Run:  python3 -B experiments/X3V_verify.py            (verification only)
      python3 -B experiments/X3V_verify.py --run-agent (also re-runs experiments/X3_flows_positioning.py once and
                                                        compares the JSON it writes with the previous copy)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_terms import private_path, private_figure, rel  # noqa: E402

SEED = 20270102
CLEAN = ROOT / "data" / "clean"
PUBLIC_JSON = ROOT / "results" / "X3V_verify.json"
AGENT_SCRIPT = ROOT / "experiments" / "X3_flows_positioning.py"
AGENT_JSON = ROOT / "results" / "X3_flows_positioning.json"

XL = ["XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY"]
IND = ["KBE", "KCE", "KIE", "KRE", "XAR", "XBI", "XES", "XHB", "XHE", "XHS", "XME", "XOP", "XPH", "XRT", "XSD",
       "XSW", "XTL", "XTN"]
UNIV = sorted(XL + IND)                      # alphabetical order (used for the deterministic tie-break)
COST = np.array([2e-4 if t in XL else 5e-4 for t in UNIV])     # per side, per unit of notional
BORROW = np.array([0.005 if t in XL else 0.01 for t in UNIV])  # a year, on short notional
SPY_COST = 1e-4


# ----------------------------------------------------------------------------- statistics
def nw_cov(X: np.ndarray, e: np.ndarray, lags: int) -> np.ndarray:
    """Newey-West (Bartlett) covariance of OLS coefficients, no small-sample correction."""
    n = X.shape[0]
    g = X * e[:, None]
    S = g.T @ g
    for l in range(1, lags + 1):
        w = 1.0 - l / (lags + 1.0)
        G = g[l:].T @ g[:-l]
        S += w * (G + G.T)
    B = np.linalg.inv(X.T @ X)
    return B @ S @ B


def ols_nw(y, x=None, lags=4):
    """OLS of y on a constant (and x). Returns (coef, t) with Newey-West t-statistics."""
    y = np.asarray(y, float)
    X = np.ones((len(y), 1)) if x is None else np.column_stack([np.ones(len(y)), np.asarray(x, float)])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    cov = nw_cov(X, e, lags)
    return b, b / np.sqrt(np.diag(cov))


def p_up(t):
    """One-sided p-value for a predicted positive effect (normal approximation)."""
    return float(1.0 - stats.norm.cdf(t)) if t is not None and np.isfinite(t) else None


def sharpe(x, ann):
    x = np.asarray(x, float)
    sd = x.std(ddof=1)
    return float(x.mean() / sd * math.sqrt(ann)) if sd > 0 else float("nan")


def max_dd(x):
    w = np.cumprod(1.0 + np.asarray(x, float))
    return float(np.min(w / np.maximum.accumulate(w) - 1.0))


def skew(x):
    return float(stats.skew(np.asarray(x, float), bias=False))


def halves(n):
    m = n // 2
    return slice(0, m), slice(m, n)


def rel_diff(a, b):
    if a is None or b is None or not np.isfinite(a) or not np.isfinite(b):
        return None
    return abs(a - b) / max(abs(b), 1e-12)


# ----------------------------------------------------------------------------- data
def load():
    nav = pd.read_parquet(CLEAN / "etf_nav_d.parquet")
    S = nav.index                               # NYSE sessions (French trading days where they overlap)
    fk = pd.read_parquet(CLEAN / "etf_flow_known_d.parquet")
    ak = pd.read_parquet(CLEAN / "etf_aum_known_d.parquet")
    ff = pd.read_parquet(CLEAN / "factors_d.parquet")
    rf = ff["RF"].reindex(S)
    rf_last_date = ff.index.max()
    rf = rf.ffill()                             # clarification 1: carry the last RF forward after 2026-10-30
    cot = pd.read_parquet(CLEAN / "cftc_cot_net_w.parquet")
    pc = pd.read_parquet(CLEAN / "cboe_putcall_d.parquet")
    meta = pd.read_csv(CLEAN / "etf_flow_meta.csv")
    return dict(nav=nav, S=S, fk=fk, ak=ak, rf=rf, rf_last_date=rf_last_date, ff=ff, cot=cot, pc=pc, meta=meta)


# ----------------------------------------------------------------------------- T7
def t7_setup(D):
    S = D["S"]
    fk = D["fk"][UNIV]
    ak = D["ak"][UNIV]
    # known panels carry one appended future row; the session part must equal S
    assert fk.index[: len(S)].equals(S) and ak.index[: len(S)].equals(S)
    F = fk.iloc[: len(S)].to_numpy(float)       # row p = as-of flow of session p-1
    A = ak.iloc[: len(S)].to_numpy(float)
    nav = D["nav"][UNIV].to_numpy(float)
    spy = D["nav"]["SPY"].to_numpy(float)
    rf = D["rf"].to_numpy(float)
    # rebalance: last session of each calendar week (Monday-Sunday)
    monday = S - pd.to_timedelta(S.weekday, unit="D")
    s = pd.Series(np.arange(len(S)), index=S)
    reb_pos = s.groupby(monday.values).max().to_numpy()
    reb_dates = S[reb_pos]
    # the last State Street NAV (2026-12-30): NAV rows after it are empty for the SPDR funds
    last_ssga = int(np.max(np.where(np.isfinite(nav).any(axis=1) & np.isfinite(spy))[0]))
    return dict(F=F, A=A, nav=nav, spy=spy, rf=rf, reb_pos=reb_pos, reb_dates=reb_dates, S=S, last_ssga=last_ssga)


def t7_signal(T, shift=0, window=5):
    """Signal at every rebalance row p: the sum of `window` flow rows ending at row q = p - shift, divided by the
    AUM row q - window (the row just before the first flow row; clarification 11 with window 5). shift=1 uses
    information one session older, shift=-1 one session newer (look-ahead)."""
    F, A = T["F"], T["A"]
    n, m = F.shape
    known = np.isfinite(F)
    cnt = np.cumsum(known, axis=0)              # rows with a known flow up to and including row p
    Fz = np.where(known, F, 0.0)
    cs = np.vstack([np.zeros((1, m)), np.cumsum(Fz, axis=0)])
    kcs = np.vstack([np.zeros((1, m), int), np.cumsum(known, axis=0)])
    out = np.full((len(T["reb_pos"]), m), np.nan)
    for k, p in enumerate(T["reb_pos"]):
        q = p - shift                           # last flow row used
        if q - window < 0 or q >= n:
            continue
        fsum = cs[q + 1] - cs[q + 1 - window]
        nknown = kcs[q + 1] - kcs[q + 1 - window]
        a = A[q - window]
        ok = (nknown == window) & np.isfinite(a) & (a > 0) & (cnt[q] >= 60)
        out[k, ok] = fsum[ok] / a[ok]
    return out


def t7_weights(sig, tie="ticker"):
    """Long the floor(N/5) lowest, short the floor(N/5) highest; N < 10 -> no position."""
    W = np.zeros_like(sig)
    Ns = np.zeros(sig.shape[0], int)
    ties = 0
    for k in range(sig.shape[0]):
        ok = np.where(np.isfinite(sig[k]))[0]
        N = len(ok)
        Ns[k] = N
        if N < 10:
            continue
        q = N // 5
        v = sig[k, ok]
        if tie == "ticker":
            order = ok[np.lexsort((ok, v))]     # by signal, then alphabetical ticker
            W[k, order[:q]] = 1.0 / q
            W[k, order[-q:]] = -1.0 / q
            vs = np.sort(v)
            if vs[q - 1] == vs[q] or vs[N - q - 1] == vs[N - q]:
                ties += 1
        else:                                   # tied funds at a boundary share the remaining slots
            # long and short memberships are built separately and netted, so a tied group that straddles both
            # boundaries (possible with 1-day flows, many exact zeros) keeps each side at a total weight of 1
            for side in (1, -1):
                vv = v if side == 1 else -v
                srt = np.sort(vv)
                thr = srt[q - 1]
                below = ok[vv < thr]
                at = ok[vv == thr]
                rem = q - len(below)
                W[k, below] += side / q
                W[k, at] += side * rem / len(at) / q
    return W, Ns, ties


def t7_returns(T, W, cost_mult=1.0, borrow_mult=1.0, first=None, last=None):
    """Weekly net excess returns of the long-short book for weeks formed at rebalance k and ending at k+1."""
    reb = T["reb_pos"]
    nav, spy, rf = T["nav"], T["spy"], T["rf"]
    K = len(reb) - 1
    out = []
    prev = np.zeros(W.shape[1])
    for k in range(K):
        p0, p1 = reb[k], min(reb[k + 1], T["last_ssga"])
        if p1 <= p0:
            break
        w = W[k]
        r = nav[p1] / nav[p0] - 1.0
        gross = float(np.nansum(w * np.where(np.isfinite(r), r, 0.0)))
        if np.any((w != 0) & ~np.isfinite(r)):
            raise RuntimeError("missing NAV for a held fund")
        dw = np.abs(w - prev)
        turn = float(dw.sum())
        cost = float((dw * COST).sum()) * cost_mult
        brw = float((np.abs(np.minimum(w, 0)) * BORROW).sum()) / 52.0 * borrow_mult
        rfw = float(np.prod(1.0 + rf[p0 + 1:p1 + 1]) - 1.0)
        spyx = float(spy[p1] / spy[p0] - 1.0 - rfw)
        out.append(dict(form=T["S"][p0], end=T["S"][p1], label_end=T["S"][reb[k + 1]], gross=gross,
                        cost=cost, borrow=brw, net=gross - cost - brw, turn=turn, spyx=spyx,
                        active=bool(np.any(w != 0)), n_side=int((w > 0).sum())))
        prev = w
    df = pd.DataFrame(out)
    return df


def t7_eval(df, first="2006-01-01", last="2026-12-31"):
    d = df[(df.label_end >= pd.Timestamp(first)) & (df.label_end <= pd.Timestamp(last))].reset_index(drop=True)
    return d


def t7_stats(d, T=None, W=None, Ns=None, postpub="2021-07-01"):
    x = d.net.to_numpy()
    b, t = ols_nw(x, None, 4)
    res = dict(n_obs=len(d), sample_start=str(d.label_end.iloc[0].date()), sample_end=str(d.label_end.iloc[-1].date()),
               net_sharpe=sharpe(x, 52), nw_t=float(t[0]), p_one_sided=p_up(float(t[0])),
               gross_sharpe=sharpe(d.gross, 52), gross_nw_t=float(ols_nw(d.gross.to_numpy(), None, 4)[1][0]))
    ba, ta = ols_nw(x, d.spyx.to_numpy(), 4)
    res.update(alpha_ann=float(ba[0] * 52), alpha_t=float(ta[0]), beta=float(ba[1]))
    h1, h2 = halves(len(d))
    res.update(half1=sharpe(x[h1], 52), half2=sharpe(x[h2], 52),
               half1_t=float(ols_nw(x[h1], None, 4)[1][0]), half2_t=float(ols_nw(x[h2], None, 4)[1][0]),
               half1_range=f"{d.label_end.iloc[h1].iloc[0].date()} to {d.label_end.iloc[h1].iloc[-1].date()}",
               half2_range=f"{d.label_end.iloc[h2].iloc[0].date()} to {d.label_end.iloc[h2].iloc[-1].date()}")
    pp = d.label_end >= pd.Timestamp(postpub)
    res.update(postpub=sharpe(x[pp.to_numpy()], 52), postpub_t=float(ols_nw(x[pp.to_numpy()], None, 4)[1][0]),
               postpub_n=int(pp.sum()))
    res.update(max_drawdown=max_dd(x), skewness=skew(x), worst_week=float(x.min()),
               turnover_per_week=float(d.turn.mean()), cost_drag_ann=float(d.cost.mean() * 52),
               borrow_drag_ann=float(d.borrow.mean() * 52), net_mean_ann=float(x.mean() * 52),
               n_active=int(d.active.sum()), n_flat=int((~d.active).sum()),
               first_active_week=str(d.label_end[d.active].iloc[0].date()))
    # break-even: uniform per-side cost at which the mean (and so the Sharpe) of net returns is zero, borrow kept
    g, brw, tu = d.gross.mean(), d.borrow.mean(), d.turn.mean()
    c_star = (g - brw) / tu
    res["breakeven_cost_bp_uniform_borrow_kept"] = float(c_star * 1e4) if (g - brw) > 0 else None
    m_star = (g - brw) / d.cost.mean()
    res["breakeven_multiple_of_cost_table_borrow_kept"] = float(m_star) if (g - brw) > 0 else None
    res["breakeven_multiple_cost_and_borrow"] = float(g / (d.cost.mean() + brw)) if g > 0 else None
    return res


def t7_daily_worst(T, W, d_eval):
    """Daily returns of the weekly book (weights drift inside the week): worst day and daily max drawdown."""
    reb = T["reb_pos"]
    nav = T["nav"]
    rets = []
    prev = np.zeros(W.shape[1])
    for k in range(len(reb) - 1):
        p0, p1 = reb[k], min(reb[k + 1], T["last_ssga"])
        if p1 <= p0:
            break
        w = W[k]
        dw = np.abs(w - prev)
        cost = float((dw * COST).sum())
        brw_day = float((np.abs(np.minimum(w, 0)) * BORROW).sum()) / 52.0
        held = w != 0
        lab = T["S"][reb[k + 1]]
        if lab < pd.Timestamp("2006-01-01") or lab > pd.Timestamp("2026-12-31"):
            prev = w
            continue
        days = np.arange(p0 + 1, p1 + 1)
        if held.any():
            rel_v = nav[p0:p1 + 1][:, held] / nav[p0][held]          # value paths from the formation close
            val = rel_v @ w[held]                                    # long minus short P&L path per unit
            pnl = np.diff(val)
        else:
            pnl = np.zeros(len(days))
        pnl = pnl - brw_day / len(days)
        pnl[0] -= cost
        rets.extend(pnl.tolist())
        prev = w
    r = np.array(rets)
    return dict(worst_day=float(r.min()), n_days=len(r), daily_max_drawdown=max_dd(r))


# ----------------------------------------------------------------------------- T8
def t8_setup(D, entry_offset=1):
    """Reports with their first usable session. entry_offset=1: close of the first session after avail_close
    (registered); 2: one session later (extra lag); 0: avail_close itself (one session earlier)."""
    cot = D["cot"]
    S = D["S"]
    c = cot[["report_date", "avail_close", "SP500_lev_net_oi"]].dropna(subset=["SP500_lev_net_oi"]).copy()
    c = c.sort_values("report_date").reset_index(drop=True)
    x = c.SP500_lev_net_oi.to_numpy(float)
    rd = c.report_date.to_numpy("datetime64[ns]")
    # z over the reports of the 364 days up to and including the report date (>= 40 reports)
    z = np.full(len(c), np.nan)
    nwin = np.zeros(len(c), int)
    for j in range(len(c)):
        m = (rd > rd[j] - np.timedelta64(364, "D")) & (rd <= rd[j])
        nwin[j] = m.sum()
        if m.sum() >= 40:
            xs = x[m]
            z[j] = (x[j] - xs.mean()) / xs.std(ddof=1)
    c["z"] = z
    c["nwin"] = nwin
    Sv = S.values
    ac_pos = np.searchsorted(Sv, c.avail_close.to_numpy("datetime64[us]"))
    ok_session = np.all(Sv[np.minimum(ac_pos, len(Sv) - 1)] == c.avail_close.to_numpy("datetime64[us]"))
    c["entry_pos"] = ac_pos + entry_offset
    c["avail_close_is_session"] = ok_session
    return c


def t8_daily_weights(c, n_sessions, pos_override=None):
    """w[t] = SPY weight held from close t to close t+1."""
    w = np.full(n_sessions, np.nan)
    pos = (c.z < 0).astype(float).to_numpy() if pos_override is None else pos_override
    pos = np.where(np.isfinite(c.z.to_numpy()) | (pos_override is not None), pos, 0.0)
    ep = c.entry_pos.to_numpy()
    for j in range(len(c)):
        if ep[j] < n_sessions:
            w[ep[j]:] = pos[j]
    return w


def t8_windows(D, c, pos=None, cost=SPY_COST, first="2007-06-01"):
    S = D["S"]
    spy = D["nav"]["SPY"].to_numpy(float)
    rf = D["rf"].to_numpy(float)
    last = int(np.max(np.where(np.isfinite(spy))[0]))
    ep = c.entry_pos.to_numpy()
    if pos is None:
        pos = np.where(np.isfinite(c.z.to_numpy()), (c.z.to_numpy() < 0).astype(float), 0.0)
    rows = []
    for j in range(len(c) - 1):
        p0 = ep[j]
        p1 = min(ep[j + 1], last)
        if p0 >= last or p1 <= p0:
            continue
        rows.append(dict(j=j, entry=S[p0], exit=S[p1], p0=p0, p1=p1,
                         spy_tot=float(spy[p1] / spy[p0] - 1.0),
                         rf_tot=float(np.prod(1.0 + rf[p0 + 1:p1 + 1]) - 1.0),
                         spyx_comp=float(np.prod(1.0 + (spy[p0 + 1:p1 + 1] / spy[p0:p1] - 1.0) - rf[p0 + 1:p1 + 1]) - 1.0),
                         pos=pos[j], prev_pos=pos[j - 1] if j > 0 else 0.0, ndays=p1 - p0))
    wd = pd.DataFrame(rows)
    wd["spyx"] = wd.spy_tot - wd.rf_tot
    wd["cost"] = cost * np.abs(wd.pos - wd.prev_pos)
    wd["gross"] = wd.pos * wd.spyx
    wd["net"] = wd.gross - wd.cost
    wd["net_comp"] = wd.pos * wd.spyx_comp - wd.cost
    wd = wd[wd.entry >= pd.Timestamp(first)].reset_index(drop=True)
    return wd


def t8_stats(D, c, wd, cost=SPY_COST):
    y = wd.net.to_numpy()
    x = wd.spyx.to_numpy()
    b, t = ols_nw(y, x, 4)
    res = dict(n_obs=len(wd), sample_start=str(wd.entry.iloc[0].date()), sample_end=str(wd.exit.iloc[-1].date()),
               alpha_ann=float(b[0] * 52), alpha_t=float(t[0]), p_one_sided=p_up(float(t[0])), beta=float(b[1]),
               net_sharpe=sharpe(y, 52), net_sharpe_t=float(ols_nw(y, None, 4)[1][0]),
               gross_sharpe=sharpe(wd.gross, 52))
    bg, tg = ols_nw(wd.gross.to_numpy(), x, 4)
    res.update(alpha_gross_ann=float(bg[0] * 52), alpha_gross_t=float(tg[0]))
    y2 = wd.gross.to_numpy() - 2 * wd.cost.to_numpy()
    b2, t2 = ols_nw(y2, x, 4)
    res.update(alpha_2x_ann=float(b2[0] * 52), alpha_2x_t=float(t2[0]), net_sharpe_2x=sharpe(y2, 52))
    # break-even per-side cost: alpha is linear in the cost
    bt, _ = ols_nw(np.abs(wd.pos - wd.prev_pos).to_numpy(), x, 4)
    res["breakeven_cost_bp"] = float(bg[0] / bt[0] * 1e4) if bg[0] > 0 and bt[0] > 0 else None
    bc, tc = ols_nw(wd.net_comp.to_numpy(), wd.spyx_comp.to_numpy(), 4)
    res.update(alpha_ann_compounded_excess=float(bc[0] * 52), alpha_t_compounded_excess=float(tc[0]))
    h1, h2 = halves(len(wd))
    bh1, th1 = ols_nw(y[h1], x[h1], 4)
    bh2, th2 = ols_nw(y[h2], x[h2], 4)
    res.update(half1=float(bh1[0] * 52), half1_t=float(th1[0]), half2=float(bh2[0] * 52), half2_t=float(th2[0]),
               half1_range=f"{wd.entry.iloc[h1].iloc[0].date()} to {wd.exit.iloc[h1].iloc[-1].date()}",
               half2_range=f"{wd.entry.iloc[h2].iloc[0].date()} to {wd.exit.iloc[h2].iloc[-1].date()}")
    res.update(max_drawdown_window=max_dd(y), skewness_window=skew(y), share_windows_invested=float(wd.pos.mean()),
               mean_window_sessions=float(wd.ndays.mean()))
    # daily version: weight set at close t applies to the return of t+1
    S = D["S"]
    spy = D["nav"]["SPY"].to_numpy(float)
    rf = D["rf"].to_numpy(float)
    w = t8_daily_weights(c, len(S))
    r = np.r_[np.nan, spy[1:] / spy[:-1] - 1.0]
    p_first, p_last = int(wd.p0.iloc[0]), int(wd.p1.iloc[-1])
    idx = np.arange(p_first + 1, p_last + 1)    # return days t+1
    wt = w[idx - 1]
    wprev = w[idx - 2]
    wprev = np.where(np.isfinite(wprev), wprev, 0.0)
    dn = wt * (r[idx] - rf[idx]) - cost * np.abs(wt - wprev)
    dx = r[idx] - rf[idx]
    bd, td = ols_nw(dn, dx, 5)
    res.update(daily_alpha_ann=float(bd[0] * 252), daily_alpha_t=float(td[0]), daily_net_sharpe=sharpe(dn, 252),
               share_days_invested=float(wt.mean()), worst_day=float(dn.min()), skewness_daily=skew(dn),
               max_drawdown_daily=max_dd(dn), switches_per_year=float(np.abs(np.diff(wt)).sum() / (len(idx) / 252)),
               daily_n=len(idx))
    return res


# ----------------------------------------------------------------------------- T9
def t9_setup(D, col="equity_pc"):
    S = D["S"]
    pc = D["pc"]
    v = pc[col]
    v = v[v.index.isin(S)].dropna()             # the 2025-01-09 row (NYSE closed, zero volume) is not a session
    m10 = v.rolling(10, min_periods=10).mean()  # mean of the last 10 available values
    m10s = m10.reindex(S).ffill()               # on a session without a new value the last mean stands
    # z over the last 252 sessions (at least 200 values)
    first_val = v.index.min()
    m10s[S < first_val] = np.nan
    mu = m10s.rolling(252, min_periods=200).mean()
    sd = m10s.rolling(252, min_periods=200).std(ddof=1)
    z = (m10s - mu) / sd
    return z


def t9_run(D, z, lag=1, first="2004-11-01", last="2026-12-31", cost=SPY_COST, shift_signal=None):
    """z dated t-lag is used for the entry signal at close t (lag=1 registered). Weight on the return of t+1 is the
    mean of the entry signals of t-4..t."""
    S = D["S"]
    spy = D["nav"]["SPY"].to_numpy(float)
    rf = D["rf"].to_numpy(float)
    zz = z.to_numpy(float)
    n = len(S)
    zl = np.full(n, np.nan)
    if lag >= 0:
        zl[lag:] = zz[: n - lag]
    else:
        zl[: n + lag] = zz[-lag:]
    s = np.where(np.isfinite(zl), (zl > 0).astype(float), 0.0)
    if shift_signal is not None:
        s = shift_signal(s)
    w = pd.Series(s).rolling(5, min_periods=5).mean().to_numpy()
    r = np.r_[np.nan, spy[1:] / spy[:-1] - 1.0]
    lastp = int(np.max(np.where(np.isfinite(spy))[0]))
    idx = np.where((S >= pd.Timestamp(first)) & (S <= pd.Timestamp(last)))[0]
    idx = idx[idx <= lastp]
    wt = w[idx - 1]
    wprev = w[idx - 2]
    net = wt * (r[idx] - rf[idx]) - cost * np.abs(wt - wprev)
    gross = wt * (r[idx] - rf[idx])
    dx = r[idx] - rf[idx]
    return dict(idx=idx, w=wt, net=net, gross=gross, spyx=dx, turn=np.abs(wt - wprev), s=s)


def t9_stats(D, R):
    S = D["S"]
    y, x = R["net"], R["spyx"]
    b, t = ols_nw(y, x, 5)
    res = dict(n_obs=len(y), sample_start=str(S[R["idx"][0]].date()), sample_end=str(S[R["idx"][-1]].date()),
               alpha_ann=float(b[0] * 252), alpha_t=float(t[0]), p_one_sided=p_up(float(t[0])), beta=float(b[1]),
               net_sharpe=sharpe(y, 252), net_sharpe_t=float(ols_nw(y, None, 5)[1][0]),
               gross_sharpe=sharpe(R["gross"], 252))
    bg, tg = ols_nw(R["gross"], x, 5)
    res.update(alpha_gross_ann=float(bg[0] * 252), alpha_gross_t=float(tg[0]))
    y2 = R["gross"] - 2 * SPY_COST * R["turn"]
    b2, t2 = ols_nw(y2, x, 5)
    res.update(alpha_2x_ann=float(b2[0] * 252), alpha_2x_t=float(t2[0]), net_sharpe_2x=sharpe(y2, 252))
    bt, _ = ols_nw(R["turn"], x, 5)
    res["breakeven_cost_bp"] = float(bg[0] / bt[0] * 1e4) if bg[0] > 0 and bt[0] > 0 else None
    h1, h2 = halves(len(y))
    bh1, th1 = ols_nw(y[h1], x[h1], 5)
    bh2, th2 = ols_nw(y[h2], x[h2], 5)
    res.update(half1=float(bh1[0] * 252), half1_t=float(th1[0]), half2=float(bh2[0] * 252), half2_t=float(th2[0]),
               half1_range=f"{S[R['idx'][h1][0]].date()} to {S[R['idx'][h1][-1]].date()}",
               half2_range=f"{S[R['idx'][h2][0]].date()} to {S[R['idx'][h2][-1]].date()}")
    res.update(max_drawdown=max_dd(y), skewness=skew(y), worst_day=float(y.min()),
               mean_weight=float(R["w"].mean()), share_days_with_position=float((R["w"] > 0).mean()),
               turnover_ann=float(R["turn"].mean() * 252))
    return res


# ----------------------------------------------------------------------------- timing checks
def pct_rank(real, draws):
    draws = np.asarray(draws, float)
    draws = draws[np.isfinite(draws)]
    return float(100.0 * (np.sum(draws < real) + 0.5 * np.sum(draws == real)) / len(draws))


def offsets(rng, n, min_off, k=200):
    return rng.integers(min_off, n - min_off + 1, size=k)


def t7_timing(T, tie, real_stat):
    out = {}
    # future_signal_5_sessions: flows of the holding week itself (a deliberate leak, to show it would be visible)
    for name, sh in (("extra_lag", 1), ("future_signal", -1), ("future_signal_5_sessions", -5)):
        W, _, _ = t7_weights(t7_signal(T, shift=sh), tie)
        r = t7_stats(t7_eval(t7_returns(T, W)))
        out[name] = dict(net_sharpe=r["net_sharpe"], nw_t=r["nw_t"], gross_sharpe=r["gross_sharpe"],
                         alpha_ann=r["alpha_ann"], alpha_t=r["alpha_t"])
    # random circular shifts of the weekly signal matrix (at least 52 weeks), inside the span with signals
    sig = t7_signal(T)
    ncount = np.isfinite(sig).sum(axis=1)
    a = int(np.where(ncount >= 10)[0][0])
    last_row = len(T["reb_pos"]) - 2            # last formation row with a measurable week
    span = np.arange(a, last_row + 1)
    reb, nav = T["reb_pos"], T["nav"]
    tradable = np.zeros_like(sig, bool)         # fund has a NAV at the formation close and at the end of the week
    for k in range(len(reb) - 1):
        p0, p1 = reb[k], min(reb[k + 1], T["last_ssga"])
        tradable[k] = np.isfinite(nav[p0]) & np.isfinite(nav[p1])
    rng = np.random.default_rng(SEED)
    offs = offsets(rng, len(span), 52)
    draws, gdraws = [], []
    for k in offs:
        s2 = sig.copy()
        s2[span] = np.roll(sig[span], int(k), axis=0)
        s2[~tradable] = np.nan
        W, _, _ = t7_weights(s2, tie)
        d = t7_eval(t7_returns(T, W))
        draws.append(sharpe(d.net, 52))
        gdraws.append(sharpe(d.gross, 52))
    out["random_shift"] = dict(n_draws=len(draws), min_offset_weeks=52, percentile_of_real_net_sharpe=pct_rank(real_stat, draws),
                               placebo_net_sharpe_mean=float(np.mean(draws)), placebo_net_sharpe_sd=float(np.std(draws, ddof=1)),
                               placebo_net_sharpe_p05=float(np.percentile(draws, 5)), placebo_net_sharpe_p95=float(np.percentile(draws, 95)),
                               placebo_gross_sharpe_mean=float(np.mean(gdraws)))
    return out


def t8_timing(D, real_alpha):
    out = {}
    for name, off in (("extra_lag", 2), ("future_signal", 0)):
        c = t8_setup(D, entry_offset=off)
        wd = t8_windows(D, c)
        y, x = wd.net.to_numpy(), wd.spyx.to_numpy()
        b, t = ols_nw(y, x, 4)
        out[name] = dict(alpha_ann=float(b[0] * 52), alpha_t=float(t[0]), net_sharpe=sharpe(y, 52), n_windows=len(wd))
    c = t8_setup(D)
    # deliberate leak: each window uses the position of the next report (known only at the window's end)
    pos_all = np.where(np.isfinite(c.z.to_numpy()), (c.z.to_numpy() < 0).astype(float), 0.0)
    wdl = t8_windows(D, c, pos=np.r_[pos_all[1:], 0.0])
    b, t = ols_nw(wdl.net.to_numpy(), wdl.spyx.to_numpy(), 4)
    out["next_report_leak"] = dict(alpha_ann=float(b[0] * 52), alpha_t=float(t[0]))
    wd = t8_windows(D, c)
    pos = wd.pos.to_numpy()
    x = wd.spyx.to_numpy()
    rng = np.random.default_rng(SEED)
    offs = offsets(rng, len(pos), 52)
    draws = []
    for k in offs:
        p2 = np.roll(pos, int(k))
        prev = np.r_[0.0, p2[:-1]]
        y = p2 * x - SPY_COST * np.abs(p2 - prev)
        draws.append(float(ols_nw(y, x, 4)[0][0] * 52))
    out["random_shift"] = dict(n_draws=len(draws), min_offset_reports=52, percentile_of_real_alpha=pct_rank(real_alpha, draws),
                               placebo_alpha_mean=float(np.mean(draws)), placebo_alpha_sd=float(np.std(draws, ddof=1)),
                               placebo_alpha_p05=float(np.percentile(draws, 5)), placebo_alpha_p95=float(np.percentile(draws, 95)))
    return out


def t9_timing(D, z, real_alpha):
    out = {}
    # future_signal_5_sessions: z dated t+5, i.e. put/call of the holding period itself (a deliberate leak)
    for name, lag in (("extra_lag", 2), ("future_signal", 0), ("future_signal_5_sessions", -5)):
        R = t9_run(D, z, lag=lag)
        b, t = ols_nw(R["net"], R["spyx"], 5)
        out[name] = dict(alpha_ann=float(b[0] * 252), alpha_t=float(t[0]), net_sharpe=sharpe(R["net"], 252))
    R0 = t9_run(D, z)
    a, bnd = int(R0["idx"][0]) - 6, int(R0["idx"][-1])
    n = bnd - a + 1
    rng = np.random.default_rng(SEED)
    offs = offsets(rng, n, 252)
    draws = []
    for k in offs:
        def roll(s, k=int(k)):
            s = s.copy()
            s[a:bnd + 1] = np.roll(s[a:bnd + 1], k)
            return s
        R = t9_run(D, z, shift_signal=roll)
        draws.append(float(ols_nw(R["net"], R["spyx"], 5)[0][0] * 252))
    out["random_shift"] = dict(n_draws=len(draws), min_offset_sessions=252, percentile_of_real_alpha=pct_rank(real_alpha, draws),
                               placebo_alpha_mean=float(np.mean(draws)), placebo_alpha_sd=float(np.std(draws, ddof=1)),
                               placebo_alpha_p05=float(np.percentile(draws, 5)), placebo_alpha_p95=float(np.percentile(draws, 95)))
    return out


# ----------------------------------------------------------------------------- extra mechanics checks
def statsmodels_crosscheck(y, x, lags):
    import statsmodels.api as sm
    X = np.ones((len(y), 1)) if x is None else sm.add_constant(np.asarray(x, float))
    r = sm.OLS(np.asarray(y, float), X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(r.params[0]), float(r.tvalues[0])


def t7_variants(T, tie):
    """Sensitivity of T7 to choices the pre-registration leaves open."""
    out = {}
    sig = t7_signal(T)
    W, Ns, ties = t7_weights(sig, tie)
    df = t7_returns(T, W)
    # (1) costs on drifted weights instead of last week's target weights
    reb, nav = T["reb_pos"], T["nav"]
    net_drift = []
    prev_drift = np.zeros(W.shape[1])
    for k in range(len(df)):
        p0, p1 = reb[k], min(reb[k + 1], T["last_ssga"])
        w = W[k]
        dw = np.abs(w - prev_drift)
        cost = float((dw * COST).sum())
        r = nav[p1] / nav[p0] - 1.0
        r = np.where(np.isfinite(r), r, 0.0)
        gross = float((w * r).sum())
        brw = float((np.abs(np.minimum(w, 0)) * BORROW).sum()) / 52.0
        net_drift.append(gross - cost - brw)
        # value of each position at the end of the week, per unit of starting capital of the book
        prev_drift = w * (1.0 + r)
    dfd = df.copy()
    dfd["net"] = net_drift
    d = t7_eval(dfd)
    out["costs_on_drifted_weights"] = dict(net_sharpe=sharpe(d.net, 52), nw_t=float(ols_nw(d.net.to_numpy(), None, 4)[1][0]))
    # (2) sample by formation date (formed 2006-01-02 .. 2026-12-31) instead of end date
    d2 = df[(df.form >= pd.Timestamp("2006-01-01")) & (df.form <= pd.Timestamp("2026-12-31"))]
    out["sample_by_formation_date"] = dict(n=len(d2), net_sharpe=sharpe(d2.net, 52),
                                           nw_t=float(ols_nw(d2.net.to_numpy(), None, 4)[1][0]))
    # (3) drop the last, truncated week
    d3 = t7_eval(df).iloc[:-1]
    out["drop_last_truncated_week"] = dict(n=len(d3), net_sharpe=sharpe(d3.net, 52),
                                           nw_t=float(ols_nw(d3.net.to_numpy(), None, 4)[1][0]))
    # (4) only active weeks (flat weeks at the start removed)
    d4 = t7_eval(df)
    d4 = d4[d4.active]
    out["active_weeks_only"] = dict(n=len(d4), net_sharpe=sharpe(d4.net, 52),
                                    nw_t=float(ols_nw(d4.net.to_numpy(), None, 4)[1][0]))
    # (5) 60-row eligibility counted before the rebalance row
    F = T["F"]
    known = np.isfinite(F)
    cnt_prev = np.vstack([np.zeros((1, F.shape[1]), int), np.cumsum(known, axis=0)[:-1]])
    sig5 = sig.copy()
    for k, p in enumerate(T["reb_pos"]):
        sig5[k, cnt_prev[p] < 60] = np.nan
    W5, _, _ = t7_weights(sig5, tie)
    d5 = t7_eval(t7_returns(T, W5))
    out["eligibility_before_rebalance_row"] = dict(net_sharpe=sharpe(d5.net, 52),
                                                   nw_t=float(ols_nw(d5.net.to_numpy(), None, 4)[1][0]))
    return out


def t8_variants(D):
    out = {}
    c = t8_setup(D)
    # z window [report - 364 days, report] inclusive of both ends (53 weekly reports)
    x = c.SP500_lev_net_oi.to_numpy(float)
    rd = c.report_date.to_numpy("datetime64[ns]")
    z2 = np.full(len(c), np.nan)
    for j in range(len(c)):
        m = (rd >= rd[j] - np.timedelta64(364, "D")) & (rd <= rd[j])
        if m.sum() >= 40:
            z2[j] = (x[j] - x[m].mean()) / x[m].std(ddof=1)
    pos2 = np.where(np.isfinite(z2), (z2 < 0).astype(float), 0.0)
    wd2 = t8_windows(D, c, pos=pos2)
    b, t = ols_nw(wd2.net.to_numpy(), wd2.spyx.to_numpy(), 4)
    out["z_window_both_ends_inclusive"] = dict(alpha_ann=float(b[0] * 52), alpha_t=float(t[0]),
                                               n_sign_changes_vs_registered=int(np.sum(pos2 != np.where(np.isfinite(c.z), (c.z < 0).astype(float), 0.0))))
    # sample by windows that end in 2007-06 or later
    wd = t8_windows(D, c, first="2000-01-01")
    wd3 = wd[wd.exit >= pd.Timestamp("2007-06-01")]
    b, t = ols_nw(wd3.net.to_numpy(), wd3.spyx.to_numpy(), 4)
    out["windows_ending_from_2007_06"] = dict(n=len(wd3), alpha_ann=float(b[0] * 52), alpha_t=float(t[0]))
    # entries one session after avail_date (the conservative availability column) instead of after avail_close
    cot = D["cot"]
    S = D["S"]
    cc = cot[["report_date", "avail_close", "SP500_lev_net_oi"]].dropna(subset=["SP500_lev_net_oi"])
    ad = cc.index.to_numpy("datetime64[us]")
    ad_pos = np.searchsorted(S.values, ad)
    c["avail_date_pos"] = ad_pos
    out["entry_later_than_avail_date"] = int(np.sum(c.entry_pos.to_numpy() > ad_pos))
    out["entry_earlier_than_avail_date"] = int(np.sum(c.entry_pos.to_numpy() < ad_pos))
    wsub = wd[wd.entry >= pd.Timestamp("2007-06-01")]
    sub = c.loc[wsub.j.to_numpy()]
    out["entry_later_than_avail_date_in_sample"] = int(np.sum(sub.entry_pos.to_numpy() > sub.avail_date_pos.to_numpy()))
    rdg = np.diff(sub.report_date.to_numpy("datetime64[ns]")).astype("timedelta64[D]").astype(int)
    out["report_gaps_longer_than_7_days_in_sample"] = int(np.sum(rdg > 7))
    out["reports_in_z_window_min_max_in_sample"] = f"{int(sub.nwin.min())} to {int(sub.nwin.max())}"
    out["first_report_with_z"] = str(c.report_date[c.z.notna()].iloc[0].date())
    return out


def t9_source_check(D, col="equity_pc"):
    pc = D["pc"]
    S = D["S"]
    src = pc["source_" + col.replace("_pc", "")]
    v = pc[col][pc.index.isin(S)]
    src = src[pc.index.isin(S)]
    vv = v.dropna()
    s2 = src.reindex(vv.index)
    changes = vv.index[(s2 != s2.shift()) & s2.shift().notna() & s2.notna()]
    res = []
    lm = np.log(vv)
    all_rel = []
    vals = vv.to_numpy()
    for i in range(60, len(vals) - 60 + 1):
        all_rel.append(abs(vals[i:i + 60].mean() / vals[i - 60:i].mean() - 1.0))
    all_rel = np.array(all_rel)
    for d in changes:
        i = vv.index.get_loc(d)
        if i < 60 or i + 60 > len(vv):
            continue
        before, after = vals[i - 60:i], vals[i:i + 60]
        relc = after.mean() / before.mean() - 1.0
        tt = stats.ttest_ind(after, before, equal_var=False)
        # keyed by a date, so printed rounded (after the audit): relative change to 2 significant digits, t to 1 decimal
        res.append(dict(switch_date=str(d.date()), from_source=str(s2.iloc[i - 1]), to_source=str(s2.iloc[i]),
                        w60_relative_change=float(f"{relc:.2g}"), welch_t=round(float(tt.statistic), 1),
                        percentile_among_all_60_session_changes=float(np.mean(all_rel <= abs(relc)))))
    return res


# ----------------------------------------------------------------------------- compliance
FORBIDDEN = ["y3_", "yahoo_", "stk_", "etf_ret_d", "etf_dollarvol_d", "etf_premium_d", "p2_library", "crypto_",
             "binance", "quarantine", "cache_"]
NETWORK = [r"\bimport requests\b", r"\bfrom requests\b", r"\burllib\b", r"\bhttp\.client\b", r"\bsocket\b",
           r"\bhttpx\b", r"\baiohttp\b", r"\bwget\b", r"\bcurl\b", r"https?://"]
ROUND13 = [r"\bimport core\b", r"\bfrom core\b", r"src\.core", r"\bfetch_", r"\bN\d+_", r"\bE\d_", r"\bP\d_", r"\bR\d_"]


def scan_script(path: Path):
    txt = path.read_text()
    lines = txt.splitlines()
    hits = {}
    for pat in FORBIDDEN:
        h = [i + 1 for i, l in enumerate(lines) if pat in l]
        if h:
            hits[pat] = h
    net = {}
    for pat in NETWORK:
        h = [i + 1 for i, l in enumerate(lines) if re.search(pat, l)]
        if h:
            net[pat] = h
    r13 = {}
    for pat in ROUND13:
        h = [i + 1 for i, l in enumerate(lines) if re.search(pat, l)]
        if h:
            r13[pat] = h
    reads = sorted(set(re.findall(r"[\"']([A-Za-z0-9_./-]+\.(?:parquet|csv|json))[\"']", txt)))
    imports = sorted(set(re.findall(r"^\s*(?:import|from)\s+([A-Za-z0-9_.]+)", txt, flags=re.M)))
    return dict(forbidden_name_hits=hits, network_pattern_hits=net, round13_pattern_hits=r13, file_literals=reads,
                imports=imports, n_lines=len(lines))


def attribution_texts():
    txt = (ROOT / "DATA_LICENSES.md").read_text()
    out = {}
    for sec in ("Cboe", "ProShares", "SSGA and other ETF issuers (round 4)", "SqueezeMetrics", "CFTC",
                "Ken French Data Library"):
        m = re.search(r"^## " + re.escape(sec) + r"\s*$(.*?)(?=^## )", txt, flags=re.M | re.S)
        body = m.group(1)
        a = re.search(r"\*\*Attribution\.\*\*\s*\"(.*?)\"\s*$", body, flags=re.M | re.S)
        out[sec] = " ".join(a.group(1).split())
    return out


def walk(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from walk(v, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from walk(v, f"{path}[{i}]")
    else:
        yield path, o


def scan_public_json(path: Path, needed_sources):
    raw = path.read_text()
    obj = json.loads(raw)
    issues = []
    if re.search(r"\bNaN\b|\bInfinity\b", raw):
        issues.append("NaN or Infinity token")
    if "\u2014" in raw or "\u2013" in raw:
        issues.append("em or en dash")
    if re.search(r"(/home/|/tmp/|/root/|[A-Za-z]:\\\\)", raw):
        issues.append("absolute path")
    pngs = re.findall(r"[\"']([^\"']*\.png)[\"']", raw)
    if any(not p.startswith("data/private_results/") for p in pngs):
        issues.append("names a png outside data/private_results/")
    # long numeric lists (series)
    longest = 0

    def lists(o):
        nonlocal longest
        if isinstance(o, list):
            nums = sum(isinstance(v, (int, float)) and not isinstance(v, bool) for v in o)
            longest = max(longest, nums)
            for v in o:
                lists(v)
        elif isinstance(o, dict):
            for v in o.values():
                lists(v)
    lists(obj)
    date_keys = [p for p, _ in walk(obj) if re.search(r"/\d{4}-\d{2}(-\d{2})?(/|$)", p)]
    # numbers keyed by date-like keys anywhere (dict keys that look like dates)
    date_like_keys = []

    def keys(o, path=""):
        if isinstance(o, dict):
            for k, v in o.items():
                if re.fullmatch(r"\d{4}(-\d{2}){0,2}", str(k)):
                    date_like_keys.append(f"{path}/{k}")
                keys(v, f"{path}/{k}")
        elif isinstance(o, list):
            for i, v in enumerate(o):
                keys(v, f"{path}[{i}]")
    keys(obj)
    texts = attribution_texts()
    flat = " ".join(" ".join(str(v).split()) for _, v in walk(obj) if isinstance(v, str))
    present = {k: (texts[k] in flat) for k in needed_sources}
    # numeric leaves whose own key names a level (NAV, AUM, price, index level, put/call ratio, flow in dollars)
    level_words = [p for p, v in walk(obj) if isinstance(v, (int, float)) and not isinstance(v, bool) and
                   re.search(r"^(nav|aum|price|close|level|gex|dix|vix|vix3m|cor3m|equity_pc|total_pc|flow|flow_usd|"
                             r"shares|net_position)(_mean|_median|_last|_first|_max|_min)?$|_level$",
                             p.rsplit("/", 1)[-1].split("[")[0].lower())]
    return dict(issues=issues, longest_numeric_list=longest, date_like_keys=date_like_keys[:20],
                n_date_like_keys=len(date_like_keys), attribution_present=present,
                suspicious_level_fields=level_words[:20], non_ascii=sorted(set(ch for ch in raw if ord(ch) > 127)))


def compare_json(a, b, tol=1e-9, skip=("generated_utc", "run_seconds")):
    """Leaf-by-leaf comparison; only leaves whose own key is in `skip` (run time stamps) are ignored."""
    diffs = []
    fa = dict(walk(a))
    fb = dict(walk(b))
    for k in sorted(set(fa) | set(fb)):
        if k.rsplit("/", 1)[-1] in skip:
            continue
        va, vb = fa.get(k, "<missing>"), fb.get(k, "<missing>")
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and not isinstance(va, bool):
            if not (abs(va - vb) <= tol * max(1.0, abs(va), abs(vb))):
                diffs.append(k)
        elif va != vb:
            diffs.append(k)
    return diffs


# ----------------------------------------------------------------------------- sensitivity and exploratory spot checks
def dividend_sensitivity(D, c8, z9, annual_yield=0.02):
    """NAV returns carry no distributions (clarification 1). Add an assumed constant SPY dividend yield to SPY's
    return on both sides (strategy when invested and benchmark) and recompute the T8 and T9 alphas."""
    dd = annual_yield / 252.0
    S = D["S"]
    nav = D["nav"].copy()
    spy = nav["SPY"].to_numpy(float)
    r = np.r_[np.nan, spy[1:] / spy[:-1] - 1.0] + dd
    tr = np.r_[1.0, np.cumprod(1.0 + np.nan_to_num(r[1:], nan=0.0))]
    tr = np.where(np.isfinite(spy), tr, np.nan)
    nav2 = nav.copy()
    nav2["SPY"] = tr
    D2 = dict(D)
    D2["nav"] = nav2
    wd = t8_windows(D2, c8)
    b8, t8 = ols_nw(wd.net.to_numpy(), wd.spyx.to_numpy(), 4)
    R = t9_run(D2, z9)
    b9, t9 = ols_nw(R["net"], R["spyx"], 5)
    return dict(assumed_spy_dividend_yield=annual_yield, T8_alpha_ann=float(b8[0] * 52), T8_alpha_t=float(t8[0]),
                T8_p_one_sided=p_up(float(t8[0])), T9_alpha_ann=float(b9[0] * 252), T9_alpha_t=float(t9[0]),
                T9_p_one_sided=p_up(float(t9[0])))


def spy_own_flows(D, T):
    fk = D["fk"]["SPY"].iloc[: len(D["S"])].to_numpy(float)
    ak = D["ak"]["SPY"].iloc[: len(D["S"])].to_numpy(float)
    spy, rf = T["spy"], T["rf"]
    reb = T["reb_pos"]
    rows = []
    for k in range(len(reb) - 1):
        p0, p1 = reb[k], min(reb[k + 1], T["last_ssga"])
        if p1 <= p0 or p0 < 5:
            continue
        f = fk[p0 - 4:p0 + 1]
        a = ak[p0 - 5]
        if not (np.all(np.isfinite(f)) and np.isfinite(a) and a > 0):
            continue
        rfw = float(np.prod(1.0 + rf[p0 + 1:p1 + 1]) - 1.0)
        rows.append(dict(end=T["S"][reb[k + 1]], sig=f.sum() / a, x=float(spy[p1] / spy[p0] - 1.0 - rfw)))
    e = pd.DataFrame(rows)
    e = e[(e.end >= pd.Timestamp("2006-01-01")) & (e.end <= pd.Timestamp("2026-12-31"))].reset_index(drop=True)
    zs = (e.sig - e.sig.mean()) / e.sig.std(ddof=1)
    b, t = ols_nw(e.x.to_numpy(), zs.to_numpy(), 4)
    pos = (e.sig < 0).astype(float).to_numpy()
    prev = np.r_[pos[0], pos[:-1]]
    prev[0] = 0.0
    net = pos * e.x.to_numpy() - SPY_COST * np.abs(pos - prev)
    ba, ta = ols_nw(net, e.x.to_numpy(), 4)
    return dict(n_weeks=len(e), sample=f"{e.end.iloc[0].date()} to {e.end.iloc[-1].date()}", slope_per_sd=float(b[1]),
                slope_t=float(t[1]), rule_net_sharpe=sharpe(net, 52), rule_alpha_ann=float(ba[0] * 52),
                rule_alpha_t=float(ta[0]), share_invested=float(pos.mean()))


def putcall_total_french(D):
    ff = D["ff"]
    pc = D["pc"]
    fs = ff.index[ff.index >= pc.index[0]]
    v = pc["total_pc"]
    v = v[v.index.isin(fs)].dropna()
    m10 = v.rolling(10, min_periods=10).mean().reindex(fs).ffill()
    z = (m10 - m10.rolling(252, min_periods=200).mean()) / m10.rolling(252, min_periods=200).std(ddof=1)
    zz = z.to_numpy()
    s = np.r_[0.0, np.where(np.isfinite(zz[:-1]), (zz[:-1] > 0).astype(float), 0.0)]
    w = pd.Series(s).rolling(5, min_periods=5).mean().to_numpy()
    mkt = ff["MKT"].reindex(fs).to_numpy(float)
    first = int(np.where(np.isfinite(zz))[0][0]) + 6
    idx = np.arange(first, len(fs))
    net = w[idx - 1] * mkt[idx] - SPY_COST * np.abs(w[idx - 1] - w[idx - 2])
    b, t = ols_nw(net, mkt[idx], 5)
    return dict(sample=f"{fs[idx[0]].date()} to {fs[idx[-1]].date()}", n_days=len(idx), alpha_ann=float(b[0] * 252),
                alpha_t=float(t[0]), net_sharpe=sharpe(net, 252), beta=float(b[1]))


# ----------------------------------------------------------------------------- JSON helpers
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(o).date())
    return o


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


def check_match(agent_est, rep_est, agent_p, rep_p, sharpe_like):
    if agent_est is None or rep_est is None:
        return False
    est_ok = (abs(agent_est - rep_est) <= 0.02) if sharpe_like else (rel_diff(rep_est, agent_est) <= 0.05)
    if agent_p is None or rep_p is None:
        p_ok = False
    else:
        p_ok = abs(agent_p - rep_p) <= 0.02 or ((agent_p < 0.05) == (rep_p < 0.05) and (agent_p < 0.10) == (rep_p < 0.10))
    return bool(est_ok and p_ok)


def crit2(full, parts):
    if full is None or not np.isfinite(full) or full <= 0:
        return False
    return bool(all(p is not None and np.isfinite(p) and p > 0 and p >= 0.5 * full for p in parts))


def public_guard(txt):
    bad = []
    if "\u2014" in txt or "\u2013" in txt:
        bad.append("em or en dash")
    if re.search(r"(/home/|/tmp/|/root/|[A-Za-z]:\\\\)", txt):
        bad.append("absolute path")
    if re.search(r'"\d{4}-\d{2}(-\d{2})?"\s*:', txt):
        bad.append("date used as a key")
    if re.search(r"\bNaN\b|\bInfinity\b", txt):
        bad.append("NaN token")
    obj = json.loads(txt)

    def lists(o):
        if isinstance(o, dict):
            for v in o.values():
                lists(v)
        elif isinstance(o, list):
            if sum(isinstance(v, (int, float)) and not isinstance(v, bool) for v in o) > 12:
                bad.append("long numeric list")
            for v in o:
                lists(v)
    lists(obj)
    if bad:
        raise SystemExit(f"public JSON refused: {sorted(set(bad))}")


# ----------------------------------------------------------------------------- main
def split_check(D):
    """etf_nav_d is on the current split basis: no split-sized NAV jump or flow spike on the split dates."""
    meta = D["meta"].set_index("ticker")
    nav = D["nav"]
    fk, ak = D["fk"], D["ak"]
    rows = []
    for t in UNIV + ["SPY"]:
        sp = meta.loc[t, "splits"]
        if not isinstance(sp, str):
            continue
        for item in sp.split(";"):
            dstr, ratio = item.strip().split(":")
            d = pd.Timestamp(dstr)
            if d not in nav.index:
                continue
            i = nav.index.get_loc(d)
            r = float(nav[t].iloc[i] / nav[t].iloc[i - 1] - 1.0)
            # the flow of the split day sits in the known row of the next session
            fr = float(fk[t].iloc[i + 1] / ak[t].iloc[i + 1]) if np.isfinite(ak[t].iloc[i + 1]) else float("nan")
            rows.append(dict(fund=t, ratio=float(ratio), nav_return_on_split_day=r, flow_over_aum_split_day=fr))
    df = pd.DataFrame(rows)
    # pass/fail flags only (no single-fund daily observations in the public file); a missed 2:1 split would show a
    # NAV move near -50% and a flow of 50% to 100% of AUM on the split day. (XRT has daily flows above 10% of AUM on
    # more than a third of its days, so a 10% bound would not separate errors from ordinary flows.)
    return dict(n_split_events=len(df), funds_with_splits=sorted(df.fund.unique().tolist()),
                no_nav_move_above_10pct_on_split_days=bool(df.nav_return_on_split_day.abs().max() < 0.10),
                no_flow_above_30pct_of_aum_on_split_days=bool(df.flow_over_aum_split_day.abs().max() < 0.30),
                n_split_days_with_flow_above_10pct_of_aum=int((df.flow_over_aum_split_day.abs() > 0.10).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-agent", action="store_true", help="re-run the experiment script once and compare its JSON")
    args = ap.parse_args()
    t0 = time.time()
    D = load()
    agent_txt = AGENT_JSON.read_text(encoding="utf-8")
    agent = json.loads(agent_txt)
    AT = {t["id"]: t for t in agent["tests"]}
    AD = agent["detail"]
    private_rec = []

    def keep(name, idx, vals):
        private_rec.append(pd.DataFrame({"date": pd.DatetimeIndex(idx), "series": name, "value": np.asarray(vals, float)}))

    # ================================================================== T7
    T = t7_setup(D)
    sig = t7_signal(T)
    W_s, Ns, _ = t7_weights(sig, "share")
    W_t, _, ties_t = t7_weights(sig, "ticker")
    df_s = t7_returns(T, W_s)
    d_s, d_t = t7_eval(df_s), t7_eval(t7_returns(T, W_t))
    r7, r7t = t7_stats(d_s), t7_stats(d_t)
    sp = d_s.spyx.to_numpy()
    n2 = (d_s.gross - 2 * d_s.cost - 2 * d_s.borrow).to_numpy()
    n2tc = (d_s.gross - 2 * d_s.cost - d_s.borrow).to_numpy()
    r7.update(net_sharpe_2x_costs=sharpe(n2, 52), net_sharpe_2x_trading_cost_only=sharpe(n2tc, 52),
              alpha_2x_ann=float(ols_nw(n2, sp, 4)[0][0] * 52),
              alpha_gross_ann=float(ols_nw(d_s.gross.to_numpy(), sp, 4)[0][0] * 52),
              alpha_gross_t=float(ols_nw(d_s.gross.to_numpy(), sp, 4)[1][0]))
    pp = (d_s.label_end >= pd.Timestamp("2021-07-01")).to_numpy()
    r7["alpha_postpub_ann"] = float(ols_nw(d_s.net.to_numpy()[pp], sp[pp], 4)[0][0] * 52)
    r7.update(t7_daily_worst(T, W_s, d_s))
    lab = T["S"][T["reb_pos"][1:len(df_s) + 1]]
    ins = (lab >= pd.Timestamp("2006-01-01")) & (lab <= pd.Timestamp("2026-12-31"))
    Nk = Ns[:len(df_s)][ins]
    r7.update(mean_N_active=float(Nk[Nk >= 10].mean()), mean_funds_per_side_active=float((Nk[Nk >= 10] // 5).mean()),
              weeks_with_boundary_ties=int(ties_t))
    meta = D["meta"].set_index("ticker")
    fsd = pd.to_datetime(meta.loc[UNIV, "first_shares_date"])
    r7["survivorship"] = dict(n_funds=len(UNIV), n_with_shares_data_by_2006=int((fsd <= pd.Timestamp("2006-12-31")).sum()),
                              n_later_entrants=int((fsd > pd.Timestamp("2006-12-31")).sum()))
    tim7 = t7_timing(T, "share", r7["net_sharpe"])
    tim7t = t7_timing(T, "ticker", r7t["net_sharpe"])
    var7 = t7_variants(T, "share")
    keep("T7_week_net_share_ties", d_s.label_end, d_s.net)
    keep("T7_week_net_ticker_ties", d_t.label_end, d_t.net)
    keep("T7_week_spy_excess", d_s.label_end, d_s.spyx)

    # ================================================================== T8
    c8 = t8_setup(D)
    wd8 = t8_windows(D, c8)
    r8 = t8_stats(D, c8, wd8)
    tim8 = t8_timing(D, r8["alpha_ann"])
    var8 = t8_variants(D)
    keep("T8_window_net_by_entry", wd8.entry, wd8.net)
    keep("T8_window_spy_excess_by_entry", wd8.entry, wd8.spyx)

    # ================================================================== T9
    z9 = t9_setup(D)
    R9 = t9_run(D, z9)
    r9 = t9_stats(D, R9)
    tim9 = t9_timing(D, z9, r9["alpha_ann"])
    src9 = t9_source_check(D)
    s9 = pd.Series(R9["s"], index=D["S"])
    r9["share_entry_signals_z_pos"] = float(s9.loc["2004-11-01":"2026-12-31"].mean())
    for sw in src9:
        sw["share_entry_signals_z_pos_252_after"] = float(s9.loc[sw["switch_date"]:].iloc[:252].mean())
    keep("T9_day_net", D["S"][R9["idx"]], R9["net"])

    # ================================================================== mechanics
    nk = pd.read_parquet(CLEAN / "etf_nav_known_d.parquet")
    A_ = nk.iloc[1:len(D["nav"]) + 1].to_numpy()
    B_ = D["nav"].to_numpy()
    align_ok = bool(((A_ == B_) | (np.isnan(A_) & np.isnan(B_))).all())
    rf = D["rf"]
    after = rf[rf.index > D["rf_last_date"]]
    mech = dict(
        known_panel_alignment_nav_known_row_d_equals_nav_row_d_minus_1=align_ok,
        rf_last_french_date=str(D["rf_last_date"].date()), rf_sessions_carried_forward=int(len(after)),
        rf_carried_value_equals_last_french_rf=bool(np.allclose(after.to_numpy(), D["ff"]["RF"].iloc[-1])),
        last_state_street_nav=str(T["S"][T["last_ssga"]].date()),
        splits=split_check(D),
        nw_vs_statsmodels_hac=dict(
            T7=dict(mine_t=r7["nw_t"], statsmodels_t=statsmodels_crosscheck(d_s.net.to_numpy(), None, 4)[1]),
            T8=dict(mine_t=r8["alpha_t"], statsmodels_t=statsmodels_crosscheck(wd8.net.to_numpy(), wd8.spyx.to_numpy(), 4)[1]),
            T9=dict(mine_t=r9["alpha_t"], statsmodels_t=statsmodels_crosscheck(R9["net"], R9["spyx"], 5)[1])),
        dividend_sensitivity=dividend_sensitivity(D, c8, z9),
    )

    # ================================================================== exploratory spot checks
    expl = dict(SPY_own_5day_flows=spy_own_flows(D, T), total_pc_on_french_MKT=putcall_total_french(D))
    ae = agent["exploratory"]
    a_spy = ae["SPY_own_flows_next_week"]
    a_tot = ae["putcall_total_on_french_MKT"]
    expl["agent_values"] = dict(
        SPY_own_flows_slope_t=a_spy["slope_nw4_t"],
        SPY_own_flows_rule_alpha_ann=a_spy["rule_hold_spy_next_week_if_outflow"]["alpha_spy"]["alpha_ann"],
        SPY_own_flows_rule_alpha_t=a_spy["rule_hold_spy_next_week_if_outflow"]["alpha_spy"]["alpha_t"],
        total_pc_alpha_ann=a_tot["alpha_mkt_net_nw5"]["alpha_ann"], total_pc_alpha_t=a_tot["alpha_mkt_net_nw5"]["alpha_t"])
    t7h = {}
    for h in (1, 10, 20):
        Wh, _, _ = t7_weights(t7_signal(T, window=h), "share")
        dh = t7_eval(t7_returns(T, Wh))
        t7h[f"T7_flow_{h}d"] = dict(net_sharpe=sharpe(dh.net, 52), nw_t=float(ols_nw(dh.net.to_numpy(), None, 4)[1][0]),
                                    agent_net_sharpe=ae[f"T7_flow_{h}d"]["net"]["sharpe"],
                                    agent_nw_t=ae[f"T7_flow_{h}d"]["net"]["nw_t_mean"])
    expl["T7_flow_windows"] = t7h
    expl["match"] = bool(abs(expl["SPY_own_5day_flows"]["rule_alpha_t"] - expl["agent_values"]["SPY_own_flows_rule_alpha_t"]) < 0.01
                         and abs(expl["total_pc_on_french_MKT"]["alpha_t"] - expl["agent_values"]["total_pc_alpha_t"]) < 0.01
                         and all(abs(v["net_sharpe"] - v["agent_net_sharpe"]) < 0.01 for v in t7h.values()))

    # ================================================================== compliance
    scan = scan_script(AGENT_SCRIPT)
    needed = ["SSGA and other ETF issuers (round 4)", "ProShares", "Cboe", "CFTC", "Ken French Data Library"]
    jscan = scan_public_json(AGENT_JSON, needed)
    rerun = None
    if args.run_agent:
        ser_path = private_path("X3_flows_positioning_series.parquet")
        before_ser = pd.read_parquet(ser_path) if ser_path.exists() else None
        t1 = time.time()
        proc = subprocess.run([sys.executable, "-B", str(AGENT_SCRIPT)], cwd=str(ROOT), capture_output=True,
                              text=True, timeout=900)
        new_txt = AGENT_JSON.read_text(encoding="utf-8")
        diffs = compare_json(agent, json.loads(new_txt))
        stamp = re.compile(r'^\s*"(generated_utc|run_seconds)":.*$', flags=re.M)
        text_identical = stamp.sub("", agent_txt) == stamp.sub("", new_txt)
        after_ser = pd.read_parquet(ser_path) if ser_path.exists() else None
        rerun = dict(returncode=proc.returncode, seconds=round(time.time() - t1, 1), n_differing_fields=len(diffs),
                     differing_fields=diffs[:10], text_identical_except_time_stamps=bool(text_identical),
                     private_series_identical=bool(before_ser is not None and after_ser is not None
                                                   and before_ser.equals(after_ser)),
                     reproduces_json=bool(proc.returncode == 0 and len(diffs) == 0))

    # ================================================================== checks per test
    def crit_block(est, h1, h2, post, at2x, alpha):
        parts = [h1, h2] + ([post] if post is not None else [])
        return dict(sign_as_predicted=bool(est > 0), criterion2=crit2(est, parts), criterion3=bool(at2x > 0),
                    criterion4=bool(alpha > 0))

    cr7 = crit_block(r7["net_sharpe"], r7["half1"], r7["half2"], r7["postpub"], r7["net_sharpe_2x_costs"], r7["alpha_ann"])
    cr8 = crit_block(r8["alpha_ann"], r8["half1"], r8["half2"], None, r8["alpha_2x_ann"], r8["alpha_ann"])
    cr9 = crit_block(r9["alpha_ann"], r9["half1"], r9["half2"], None, r9["alpha_2x_ann"], r9["alpha_ann"])

    def agent_crit(a):
        return dict(sign_as_predicted=a["sign_as_predicted"], criterion2=a["criterion2_halves_ok"],
                    criterion3=a["criterion3_2x_costs_ok"], criterion4=a["criterion4_alpha_ok"])

    checks = []
    secondary7 = dict(
        gross_sharpe=(AT["T7"]["gross_sharpe"], r7["gross_sharpe"]), net_sharpe_2x=(AT["T7"]["net_sharpe_2x_costs"], r7["net_sharpe_2x_costs"]),
        alpha_ann=(AT["T7"]["alpha_ann"], r7["alpha_ann"]), alpha_t=(AT["T7"]["alpha_t"], r7["alpha_t"]),
        breakeven_cost_bp=(AT["T7"]["breakeven_cost_bp"], r7["breakeven_cost_bp_uniform_borrow_kept"]),
        half1=(AT["T7"]["half1_estimate"], r7["half1"]), half2=(AT["T7"]["half2_estimate"], r7["half2"]),
        postpub=(AT["T7"]["postpub_estimate"], r7["postpub"]), max_drawdown=(AT["T7"]["max_drawdown"], r7["max_drawdown"]),
        skewness=(AT["T7"]["skewness"], r7["skewness"]), worst_day=(AT["T7"]["worst_day"], r7["worst_day"]),
        mean_N_active=(AD["T7"]["mean_N_active_weeks"], r7["mean_N_active"]),
        turnover_per_week=(AD["T7"]["turnover_mean_per_week"], r7["turnover_per_week"]))
    secondary8 = dict(
        net_sharpe=(AT["T8"]["net_sharpe"], r8["net_sharpe"]), gross_sharpe=(AT["T8"]["gross_sharpe"], r8["gross_sharpe"]),
        alpha_2x=(AT["T8"]["primary_net_at_2x_costs"], r8["alpha_2x_ann"]),
        breakeven_cost_bp=(AT["T8"]["breakeven_cost_bp"], r8["breakeven_cost_bp"]),
        half1=(AT["T8"]["half1_estimate"], r8["half1"]), half2=(AT["T8"]["half2_estimate"], r8["half2"]),
        max_drawdown_daily=(AT["T8"]["max_drawdown"], r8["max_drawdown_daily"]),
        skewness_window=(AT["T8"]["skewness"], r8["skewness_window"]), worst_day=(AT["T8"]["worst_day"], r8["worst_day"]),
        daily_alpha_ann=(AD["T8"]["daily_check_alpha_net_nw5"]["alpha_ann"], r8["daily_alpha_ann"]),
        share_days_invested=(AD["T8"]["share_of_days_invested"], r8["share_days_invested"]))
    secondary9 = dict(
        net_sharpe=(AT["T9"]["net_sharpe"], r9["net_sharpe"]), gross_sharpe=(AT["T9"]["gross_sharpe"], r9["gross_sharpe"]),
        alpha_2x=(AT["T9"]["primary_net_at_2x_costs"], r9["alpha_2x_ann"]),
        half1=(AT["T9"]["half1_estimate"], r9["half1"]), half2=(AT["T9"]["half2_estimate"], r9["half2"]),
        max_drawdown=(AT["T9"]["max_drawdown"], r9["max_drawdown"]), skewness=(AT["T9"]["skewness"], r9["skewness"]),
        worst_day=(AT["T9"]["worst_day"], r9["worst_day"]), mean_weight=(AD["T9"]["mean_weight_invested"], r9["mean_weight"]),
        turnover_ann=(AD["T9"]["turnover_ann"], r9["turnover_ann"]))

    def max_sec_diff(sec):
        m = 0.0
        for k, (a, b) in sec.items():
            if a is None and b is None:
                continue
            if a is None or b is None:
                return float("inf")
            if k.startswith("worst_"):      # the experiment gives worst_* values to 3 significant digits
                b = round3(b)               # compare after round3; equal means pass
            m = max(m, abs(a - b))
        return m

    for tid, r, est_key, p_key, sharpe_like, cr, tim, sec in (
            ("T7", r7, "net_sharpe", "p_one_sided", True, cr7, tim7, secondary7),
            ("T8", r8, "alpha_ann", "p_one_sided", False, cr8, tim8, secondary8),
            ("T9", r9, "alpha_ann", "p_one_sided", False, cr9, tim9, secondary9)):
        a = AT[tid]
        est_name = "net_sharpe" if tid == "T7" else "alpha_ann"
        t_key = "nw_t" if tid == "T7" else "alpha_t"
        pct_key = "percentile_of_real_net_sharpe" if tid == "T7" else "percentile_of_real_alpha"
        checks.append(dict(
            id=tid, agent_estimate=a["estimate"], agent_t=a["t_stat"], agent_p=a["p_one_sided"],
            reproduced_estimate=r[est_key], reproduced_t=r[t_key], reproduced_p_one_sided=r[p_key],
            abs_diff_estimate=abs(a["estimate"] - r[est_key]), abs_diff_p=abs(a["p_one_sided"] - r[p_key]),
            match=check_match(a["estimate"], r[est_key], a["p_one_sided"], r[p_key], sharpe_like),
            n_obs_agent=a["n_obs"], n_obs_reproduced=r["n_obs"],
            sample_agent=f"{a['sample_start']} to {a['sample_end']}", sample_reproduced=f"{r['sample_start']} to {r['sample_end']}",
            criteria_reproduced=cr, criteria_agent=agent_crit(a), criteria_agree=bool(cr == agent_crit(a)),
            extra_lag_estimate=tim["extra_lag"][est_name], extra_lag_t=tim["extra_lag"]["nw_t" if tid == "T7" else "alpha_t"],
            future_signal_estimate=tim["future_signal"][est_name],
            future_signal_t=tim["future_signal"]["nw_t" if tid == "T7" else "alpha_t"],
            random_shift_placebo_percentile=tim["random_shift"][pct_key],
            random_shift_placebo=tim["random_shift"],
            secondary_max_abs_diff=max_sec_diff(sec),
            secondary_pairs_agent_vs_reproduced={k: dict(agent=v[0], reproduced=v[1]) for k, v in sec.items()}))

    # ================================================================== issues (none found that change a verdict)
    issues = [
        dict(severity="minor", test_id="T7",
             problem="The pre-registration does not say how to break ties at a quintile boundary (24 of 1,096 weeks, "
                     "mostly funds with zero 5-day flow). The primary shares tied slots; breaking ties by ticker gives "
                     f"net Sharpe {r7t['net_sharpe']:.3f} (t {r7t['nw_t']:.2f}) against {r7['net_sharpe']:.3f} "
                     f"(t {r7['nw_t']:.2f}).",
             fix="None needed; the choice is disclosed and the verdict is the same under both rules."),
        dict(severity="minor", test_id="T8",
             problem="Data note says 21 entries fall one session after avail_date; that count covers all reports from "
                     f"2006. Inside the T8 sample it is {var8['entry_later_than_avail_date_in_sample']}.",
             fix="Say 'from 2006' or give the in-sample count; no effect on any statistic."),
        dict(severity="minor", test_id="T8",
             problem="NAV price returns omit dividends on both sides (registered in clarification 1). With an assumed "
                     f"constant 2% SPY dividend yield the T8 alpha is {mech['dividend_sensitivity']['T8_alpha_ann']:.4f} "
                     f"(t {mech['dividend_sensitivity']['T8_alpha_t']:.2f}) and the T9 alpha "
                     f"{mech['dividend_sensitivity']['T9_alpha_ann']:.4f} (t {mech['dividend_sensitivity']['T9_alpha_t']:.2f}), "
                     "because the omission shifts alpha by about yield x (mean weight - beta).",
             fix="None needed for the verdict; mention the direction of the bias next to the T8 and T9 alphas."),
    ]

    # ================================================================== assemble and write
    texts = attribution_texts()
    public = dict(
        prefix="X3V", title="Independent verification of round 4 group X3 (T7, T8, T9)",
        verifies=dict(script=rel(AGENT_SCRIPT), public_json=rel(AGENT_JSON)),
        prereg="report/PREREG_round4.md (tables T7-T9; clarifications 1, 8, 10-15)",
        script=rel(Path(__file__)), generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        inputs=["data/clean/etf_nav_d.parquet", "data/clean/etf_nav_known_d.parquet", "data/clean/etf_flow_known_d.parquet",
                "data/clean/etf_aum_known_d.parquet", "data/clean/etf_flow_meta.csv", "data/clean/cftc_cot_net_w.parquet",
                "data/clean/cboe_putcall_d.parquet", "data/clean/factors_d.parquet"],
        attribution={k: texts[k] for k in ("SSGA and other ETF issuers (round 4)", "Cboe", "CFTC", "Ken French Data Library")},
        terms_note="Statistics only; series are in data/private_results/ (prefix X3V_).",
        added_after_audit=dict(
            date="2027-01-02",
            note="Added after the round-4 audit (results/X_round4_summary.json): the put/call source-change "
                 "statistics in T9.source_changes_equity_pc are rounded (relative change to 2 significant digits, "
                 "t-statistic to 1 decimal). No check changed."),
        method_notes=[
            "Own code written from the pre-registration before reading the experiment script; Newey-West with the "
            "Bartlett kernel and no small-sample correction; one-sided normal p-values; seed 20270102 for the "
            "random-shift placebos (200 offsets of at least 52 weeks, 52 reports or 252 sessions).",
            "T7 is reproduced with both tie rules at a quintile boundary: shared slots (the experiment's choice) and "
            "ticker order (exactly floor(N/5) funds per side). The check numbers use shared slots.",
            "Timing checks: extra lag = information one session older (T7 flow rows end one row earlier; T8 entry one "
            "session later; T9 z dated t-2); future signal = one session newer than allowed (T7 flow rows end one row "
            "later; T8 entry at avail_close; T9 z dated t).",
        ],
        checks=checks,
        T7=dict(reproduced_share_ties=r7, reproduced_ticker_ties=r7t, timing_share_ties=tim7, timing_ticker_ties=tim7t,
                sensitivity=var7),
        T8=dict(reproduced=r8, timing=tim8, sensitivity=var8),
        T9=dict(reproduced=r9, timing=tim9, source_changes_equity_pc=src9),
        mechanics=mech,
        exploratory_spot_checks=expl,
        compliance=dict(agent_script_scan=scan, agent_public_json_scan=jscan, agent_rerun=rerun),
        issues=issues,
        seed=SEED,
    )
    public["run_seconds"] = round(time.time() - t0, 1)
    public = clean(public)
    txt = json.dumps(public, indent=1, allow_nan=False, ensure_ascii=False)
    public_guard(txt)
    # full output first to data/private_results/ (full precision), then the statistics-only copy to results/ with
    # worst_* values to 3 significant digits and the public_rounding note (public_copy), so the two files differ
    private_path("X3V_verify_full.json").write_text(txt + "\n", encoding="utf-8")
    ser = pd.concat(private_rec, ignore_index=True)
    ser.to_parquet(private_path("X3V_verify_series.parquet"), index=False)
    assert PUBLIC_JSON.parent.name == "results" and PUBLIC_JSON.name.startswith("X3V_")
    pub_txt = json.dumps(public_copy(public), indent=1, allow_nan=False, ensure_ascii=False)
    public_guard(pub_txt)
    PUBLIC_JSON.write_text(pub_txt + "\n", encoding="utf-8")
    for c in checks:
        print(f"{c['id']}: agent {c['agent_estimate']:.6f} (p {c['agent_p']:.4f})  reproduced {c['reproduced_estimate']:.6f} "
              f"(t {c['reproduced_t']:.3f}, p {c['reproduced_p_one_sided']:.4f})  match {c['match']}  "
              f"extra lag {c['extra_lag_estimate']:.4f}  future {c['future_signal_estimate']:.4f}  "
              f"placebo pct {c['random_shift_placebo_percentile']:.1f}  secondary max diff {c['secondary_max_abs_diff']:.2e}")
    if rerun is not None:
        print("agent rerun:", rerun)
    print(f"wrote {rel(PUBLIC_JSON)}, {rel(private_path('X3V_verify_full.json'))}, "
          f"{rel(private_path('X3V_verify_series.parquet'))} in {public['run_seconds']} s")


if __name__ == "__main__":
    main()
