#!/usr/bin/env python3
"""N16V -- adversarial verification of N16 (forced rebalancing flows).

Independent re-implementation (no code shared with N16 beyond src/core.py helpers) of the three tradable claims:
  A. SPY/TLT month-end (short MTD stock-bond winner over T-3..T, signal at close T-4) + reversal (long it over T+1..T+3).
  B. Russell reconstitution: long IWM / short SPY over days -4..0, short IWM / long SPY over +1..+5.
  C. S&P 500 additions: long added stock from close A+1 to close E-1, short SPY.
Checks: exact reproduction, timing / look-ahead (1-day-lag signal, next-open entry), dividend (ex-date) alignment,
connected vs disconnected (turn-of-month) decomposition, placebo calendars, family-wise multiple-testing (sign-flip and
shuffle permutation max-t over the variant family), crisis / few-event dependence, cost stress (2x), event-date checks.
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402

NAME = "N16V_verify"
END = pd.Timestamp("2026-12-29")
CACHE16 = ROOT / "data" / "cache_N16"
OUT: dict = {"meta": {"name": NAME, "verifies": "N16_forced_rebalancing_flows"}}
t0 = time.time()
rng = np.random.default_rng(20261230)


def log(*a):
    print(f"[{time.time() - t0:6.1f}s]", *a, flush=True)


PER = {"full": (None, None), "design_le2012": (None, "2012-12-31"), "valid_2013_2026": ("2013-01-01", None),
       "recent_2015_2026": ("2015-01-01", None), "post_HMM_2023_04": ("2023-04-01", None),
       "post_pub_2025_02": ("2025-02-01", None)}


def sr(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(252)) if len(x) > 20 and x.std() > 0 else np.nan


def mdd(x):
    c = (1 + pd.Series(x).fillna(0)).cumprod()
    return float((c / c.cummax() - 1).min())


def tt(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else np.nan


def daily_stats(g: pd.Series, n: pd.Series, to: pd.Series, periods=PER, alpha=True):
    """g, n: gross / net daily returns by realisation date; to: one-way turnover (sum |dw| over legs) by realisation date."""
    out = {}
    for k, (a, b) in periods.items():
        gg, nn, tto = g.loc[a:b], n.loc[a:b], to.loc[a:b]
        if len(gg) < 120:
            continue
        d = {"start": str(gg.index.min().date()), "end": str(gg.index.max().date()), "n_days": int(len(gg)),
             "sharpe_gross": sr(gg), "t_nw_gross": core.nw_tstat(gg), "mean_ann_gross_pct": float(gg.mean() * 252 * 100),
             "vol_ann_pct": float(gg.std() * np.sqrt(252) * 100), "sharpe_net": sr(nn), "t_nw_net": core.nw_tstat(nn),
             "mean_ann_net_pct": float(nn.mean() * 252 * 100), "maxdd_net_pct": mdd(nn) * 100,
             "turnover_per_day": float(tto.mean()),
             "breakeven_bps": float(gg.mean() / tto.mean() * 1e4) if tto.mean() > 0 else np.nan}
        if alpha:
            ff = core.factor_alpha(gg, "d")
            d["ff_alpha_ann_pct"] = float(ff.get("alpha_ann", np.nan) * 100)
            d["ff_alpha_t"] = ff.get("alpha_t")
        out[k] = d
    return out


def ev_stats(ev: pd.Series, periods=PER):
    out = {}
    for k, (a, b) in periods.items():
        x = ev.loc[a:b].dropna()
        if len(x) < 4:
            continue
        out[k] = {"n": int(len(x)), "mean_bp": float(x.mean() * 1e4), "median_bp": float(x.median() * 1e4),
                  "t": tt(x), "hit": float((x > 0).mean())}
    return out


# ============================================================================ data
log("loading")
ADJ = core.load("y3_daily_adjclose").loc[:END]
OPN = core.load("y3_daily_open").loc[:END]
CLS = core.load("y3_daily_close").loc[:END]
VOLU = core.load("y3_daily_volume").loc[:END]
FAC = core.factors("d")

# ============================================================================ PART A: SPY/TLT month-end + reversal
log("PART A")
A: dict = {}


def pair_frame(s, b):
    """Total returns from adjusted closes; adjusted opens for next-open execution. Calendar = both trade."""
    px = ADJ[[s, b]].dropna()
    r = px.pct_change(fill_method=None).iloc[1:]
    # adjusted open = open * adjclose / close (split-adjusted open, dividend-adjusted like adjclose)
    aop = (OPN[[s, b]] * ADJ[[s, b]] / CLS[[s, b]]).reindex(r.index)
    r_on = aop / px.shift(1).reindex(r.index) - 1          # close(t-1) -> open(t)
    r_id = px.reindex(r.index) / aop - 1                     # open(t) -> close(t)
    return r, r_on, r_id


def month_table(idx: pd.DatetimeIndex):
    """For each COMPLETE month: integer position (in idx) of its last trading day T. The final month is dropped if the
    data end before the true last business day (NYSE: 2026-12-31 is a trading day; data end 2026-12-29)."""
    s = pd.Series(np.arange(len(idx)), index=idx)
    last = s.groupby([idx.year, idx.month]).max()
    lastd = idx[last.values]
    keep = np.ones(len(last), bool)
    if (idx[-1] + pd.offsets.BDay(1)).month == idx[-1].month:
        keep[-1] = False
    return pd.Series(last.values[keep], index=pd.DatetimeIndex(lastd[keep]))


def mtd_sign(r: pd.DataFrame, iT: int, k: int, idx_month_start: int):
    """sign(MTD R_S - MTD R_B) through the close of T-k (month m's own trading days)."""
    seg = r.iloc[idx_month_start: iT - k + 1]
    g = (1 + seg).prod()
    return float(np.sign(g.iloc[0] - g.iloc[1]))


def build_events(r: pd.DataFrame, ks=(3, 4, 5, 6)):
    """Per month m: T position, signals at T-k, window returns of the spread (sum of daily simple spread returns)."""
    idx = r.index
    mt = month_table(idx)
    sp = (r.iloc[:, 0] - r.iloc[:, 1]).values
    # month starts
    s = pd.Series(np.arange(len(idx)), index=idx)
    first = s.groupby([idx.year, idx.month]).min()
    first_map = {(d.year, d.month): int(v) for d, v in zip(idx[first.values], first.values)}
    rows = []
    for dT, iT in mt.items():
        i0 = first_map[(dT.year, dT.month)]
        if iT - i0 < 8 or iT + 5 >= len(idx):
            continue
        row = {"T": dT, "iT": int(iT), "q": dT.month in (3, 6, 9, 12)}
        for k in ks:
            row[f"s{k}"] = mtd_sign(r, iT, k, i0)
        for tau in range(-7, 6):
            row[f"x{tau}"] = sp[iT + tau]
        rows.append(row)
    return pd.DataFrame(rows).set_index("T")


def positions_from_rule(r: pd.DataFrame, ev: pd.DataFrame, legs):
    """legs: list of (sig_col, sign, tau_from, tau_to) on REALISED days T+tau. Returns position series by realised date."""
    pos = np.zeros(len(r))
    for _, e in ev.iterrows():
        for col, sgn, a, b in legs:
            pos[int(e["iT"]) + a: int(e["iT"]) + b + 1] += sgn * e[col]
    return pd.Series(pos, index=r.index)


def pnl(r: pd.DataFrame, pos: pd.Series, c_s=1.0, c_b=1.5, bor_s=0.003, bor_b=0.005, r_entry_adj=None):
    """pos = units long S / short B held over realised day t (traded at close t-1).  Costs: |dpos| per leg at the close
    of t-1, charged on day t; borrow on the short leg.  r_entry_adj: optional per-day return override (next-open entry)."""
    sp = r.iloc[:, 0] - r.iloc[:, 1]
    if r_entry_adj is not None:
        sp = sp.where(r_entry_adj.isna(), r_entry_adj)
    g = pos * sp
    dpos = pos.diff().abs().fillna(pos.abs())
    # exit trade after the last held day is the dpos on the following day (pos -> 0): already in dpos
    to = 2 * dpos                                   # one-way turnover summed over the two legs
    tc = dpos * (c_s + c_b) * 1e-4
    bc = (pos.clip(lower=0) * bor_b + (-pos).clip(lower=0) * bor_s) / 252
    n = g - tc - bc
    return g, n, to


R_st, RON_st, RID_st = pair_frame("SPY", "TLT")
R_si, RON_si, RID_si = pair_frame("SPY", "IEF")
EV_st = build_events(R_st)
EV_si = build_events(R_si)
log("events", len(EV_st), len(EV_si))

COMB = [("s4", -1, -3, 0), ("s4", +1, 1, 3)]
P_comb = positions_from_rule(R_st, EV_st, COMB)
g, n, to = pnl(R_st, P_comb)
A["reproduction_combined_SPY_TLT_base_costs"] = daily_stats(g, n, to)
g2, n2, _ = pnl(R_st, P_comb, c_s=2.0, c_b=3.0, bor_s=0.006, bor_b=0.01)
A["combined_SPY_TLT_2x_costs"] = {k: {"sharpe_net": sr(n2.loc[a:b]), "t_nw_net": core.nw_tstat(n2.loc[a:b]),
                                      "mean_ann_net_pct": float(n2.loc[a:b].mean() * 252 * 100)}
                                  for k, (a, b) in PER.items()}
A["combined_SPY_TLT_yearly_net_pct"] = {int(y): round(float(v) * 100, 2) for y, v in n.groupby(n.index.year).sum().items()}
G_COMB, N_COMB = g, n

# event-level returns (one per month): sum of position x spread over its 7 days, labelled by T
def event_returns(ev, legs):
    out = pd.Series(0.0, index=ev.index)
    for col, sgn, a, b in legs:
        out += sgn * ev[col] * ev[[f"x{t}" for t in range(a, b + 1)]].sum(axis=1)
    return out


e_comb = event_returns(EV_st, COMB)
A["combined_event_level"] = ev_stats(e_comb)
# top months share
v = e_comb.loc["2013-01-01":]
A["combined_valid_top_months"] = {"top5_share_of_total": float(v.nlargest(5).sum() / v.sum()),
                                  "top10_share_of_total": float(v.nlargest(10).sum() / v.sum()),
                                  "worst5_bp": [round(float(x) * 1e4, 1) for x in v.nsmallest(5).values],
                                  "best5": {str(k.date()): round(float(x) * 1e4, 1) for k, x in v.nlargest(5).items()}}

# ---------- A2: leg / day decomposition and connected (signal-dependent) vs disconnected (turn-of-month) parts
dec = {}
for per, (a, b) in {"design_le2012": (None, "2012-12-31"), "valid_2013_2026": ("2013-01-01", None),
                    "post_pub_2025_02": ("2025-02-01", None)}.items():
    E = EV_st.loc[a:b]
    rows = {}
    tot = 0.0
    for tau in range(-3, 4):
        sgn = -1 if tau <= 0 else +1
        s_ = sgn * E["s4"]
        x_ = E[f"x{tau}"]
        raw = (s_ * x_).mean()
        disc = s_.mean() * x_.mean()
        conn = raw - disc
        vc = s_ * (x_ - x_.mean())
        rows[tau] = {"raw_bp": float(raw * 1e4), "disconnected_bp": float(disc * 1e4), "connected_bp": float(conn * 1e4),
                     "connected_t": tt(vc), "mean_pos": float(s_.mean()), "uncond_spread_bp": float(x_.mean() * 1e4)}
        tot += raw
    me = sum(rows[t]["raw_bp"] for t in range(-3, 1))
    rv = sum(rows[t]["raw_bp"] for t in range(1, 4))
    dsum = sum(rows[t]["disconnected_bp"] for t in range(-3, 4))
    dec[per] = {"by_tau": rows, "monthend_leg_bp": me, "reversal_leg_bp": rv,
                "share_first_days_T+1..T+3": float(rv / (me + rv)) if (me + rv) != 0 else np.nan,
                "share_T+1_only": float(rows[1]["raw_bp"] / (me + rv)) if (me + rv) != 0 else np.nan,
                "disconnected_total_bp": dsum, "disconnected_share": float(dsum / (me + rv)) if (me + rv) else np.nan}
A["decomposition_SPY_TLT_combined"] = dec

# ---------- A3: timing / look-ahead robustness
tim = {}
# (i) strict one-day lag: signal from the close of T-5 (known a full day before the T-4 close entry), same holding
P_lag = positions_from_rule(R_st, EV_st, [("s5", -1, -3, 0), ("s5", +1, 1, 3)])
gl, nl, tol = pnl(R_st, P_lag)
tim["signal_T-5_same_holding"] = daily_stats(gl, nl, tol, alpha=False)
# (ii) two-day lag: signal at T-6
P_lag2 = positions_from_rule(R_st, EV_st, [("s6", -1, -3, 0), ("s6", +1, 1, 3)])
gl2, nl2, tol2 = pnl(R_st, P_lag2)
tim["signal_T-6_same_holding"] = daily_stats(gl2, nl2, tol2, alpha=False)
# (iii) next-open entry: signal at close T-4, enter at the OPEN of T-3 (lose close->open of T-3); flip at close T; exit close T+3
sp_id = RID_st.iloc[:, 0] - RID_st.iloc[:, 1]
override = pd.Series(np.nan, index=R_st.index)
for _, e in EV_st.iterrows():
    override.iloc[int(e["iT"]) - 3] = sp_id.iloc[int(e["iT"]) - 3]
gx, nx, tox = pnl(R_st, P_comb, r_entry_adj=override)
tim["entry_next_open_T-3"] = daily_stats(gx, nx, tox, alpha=False)
# how often does the T-4 sign differ from T-5 sign (proxy for sign instability near the close)
tim["share_months_sign_T4_ne_T5"] = float((EV_st["s4"] != EV_st["s5"]).mean())
SUBP = {"2013_2018": ("2013-01-01", "2018-12-31"), "2019_2026": ("2019-01-01", None), "2021_2026": ("2021-01-01", None)}
tim["subperiods_base_rule"] = {k: {"sharpe_gross": sr(G_COMB.loc[a:b]), "sharpe_net": sr(N_COMB.loc[a:b]),
                                   "t_nw_gross": core.nw_tstat(G_COMB.loc[a:b])} for k, (a, b) in SUBP.items()}
tim["subperiods_signal_T-5"] = {k: {"sharpe_gross": sr(gl.loc[a:b]), "sharpe_net": sr(nl.loc[a:b]),
                                    "t_nw_gross": core.nw_tstat(gl.loc[a:b])} for k, (a, b) in SUBP.items()}
A["timing_robustness"] = tim

# ---------- A4: incremental alpha including the turn-of-month (T+1..T+3) unconditional window
def uncond_pos(r, ev, a, b):
    pos = np.zeros(len(r))
    for _, e in ev.iterrows():
        pos[int(e["iT"]) + a: int(e["iT"]) + b + 1] = 1.0
    return pd.Series(pos, index=r.index)


sp_st = R_st["SPY"] - R_st["TLT"]
base = {"uncond_T-3..T": uncond_pos(R_st, EV_st, -3, 0) * sp_st, "uncond_T+1..T+3": uncond_pos(R_st, EV_st, 1, 3) * sp_st,
        "generic_rev15": (-np.sign(sp_st.rolling(15).sum())).shift(1).fillna(0) * sp_st,
        "tsmom12m": np.sign(sp_st.rolling(252).sum()).shift(1).fillna(0) * sp_st}
inc = {}
X0 = pd.concat([v.rename(k) for k, v in base.items()] + [FAC[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]]], axis=1)
for per, (a, b) in {"design_le2012": (None, "2012-12-31"), "valid_2013_2026": ("2013-01-01", None),
                    "recent_2015_2026": ("2015-01-01", None)}.items():
    for nm, cols in [("with_TOM_window", list(X0.columns)),
                     ("N16_baselines_only", [c for c in X0.columns if c != "uncond_T+1..T+3"])]:
        df = pd.concat([G_COMB.rename("y"), X0[cols]], axis=1, join="inner").dropna().loc[a:b]
        m = sm.OLS(df["y"], sm.add_constant(df.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        inc[f"{per}_{nm}"] = {"alpha_ann_pct": float(m.params["const"] * 252 * 100), "alpha_t": float(m.tvalues["const"]),
                              "b_TOM": float(m.params.get("uncond_T+1..T+3", np.nan))}
A["incremental_alpha"] = inc

# ---------- A5: placebo calendars (the identical combined rule around pseudo month-ends)
def pseudo_events(r: pd.DataFrame, offset: int):
    """Pseudo month m ends at trading day (offset) of calendar month m+1 ... i.e. shift every T by +offset trading days."""
    ev = EV_st if r is R_st else EV_si
    idx = r.index
    sp = (r.iloc[:, 0] - r.iloc[:, 1]).values
    iTs = (ev["iT"].values + offset).astype(int)
    rows = []
    for j in range(1, len(iTs)):
        iT, i0 = iTs[j], iTs[j - 1] + 1
        if iT + 4 >= len(idx) or iT - 5 < i0:
            continue
        seg = r.iloc[i0: iT - 4 + 1]
        g_ = (1 + seg).prod()
        s4 = float(np.sign(g_.iloc[0] - g_.iloc[1]))
        e_ = -s4 * sp[iT - 3: iT + 1].sum() + s4 * sp[iT + 1: iT + 4].sum()
        rows.append((idx[iT], e_))
    return pd.Series(dict(rows))


plc = {}
for off in [-10, -7, 5, 8, 11]:
    e_p = pseudo_events(R_st, off)
    plc[f"shift_{off:+d}_tradingdays"] = ev_stats(e_p, {"design_le2012": (None, "2012-12-31"),
                                                         "valid_2013_2026": ("2013-01-01", None)})
# full distribution: every shift whose windows do not overlap the true T-3..T+3 windows (|shift| >= 7)
dist = {}
for off in [o for o in range(-13, 14) if abs(o) >= 7]:
    e_p = pseudo_events(R_st, off).loc["2013-01-01":]
    dist[off] = tt(e_p)
real_t = tt(e_comb.loc["2013-01-01":])
plc["distribution_valid_t_by_shift"] = {int(k): round(float(v), 2) for k, v in dist.items()}
plc["real_valid_t"] = real_t
plc["share_placebo_shifts_with_t_ge_real"] = float(np.mean([v >= real_t for v in dist.values()]))
plc["share_placebo_shifts_with_abs_t_ge_2"] = float(np.mean([abs(v) >= 2 for v in dist.values()]))
A["placebo_pseudo_month_ends_combined_rule"] = plc

# ---------- A6: family-wise multiple testing over the month-end variant family (both bond legs)
FAMILY = {
    "primary_s4_T-3..T": [("s4", -1, -3, 0)], "lag1_s5_T-3..T": [("s5", -1, -3, 0)], "last3_s3_T-2..T": [("s3", -1, -2, 0)],
    "last5_s5_T-4..T": [("s5", -1, -4, 0)], "reversal_s4_T+1..T+3": [("s4", +1, 1, 3)],
    "combined_s4": [("s4", -1, -3, 0), ("s4", +1, 1, 3)], "posthoc_T+1_only": [("s4", +1, 1, 1)],
}
Y = {}
for pname, ev in [("TLT", EV_st), ("IEF", EV_si)]:
    for vn, legs in FAMILY.items():
        Y[f"{pname}:{vn}"] = event_returns(ev, legs)
        q = ev["q"]
        if vn == "primary_s4_T-3..T":
            Y[f"{pname}:qtr_only"] = Y[f"{pname}:{vn}"].where(q, 0.0)
            Y[f"{pname}:nonqtr_only"] = Y[f"{pname}:{vn}"].where(~q, 0.0)
Ydf = pd.DataFrame(Y).dropna()
Yv = Ydf.loc["2013-01-01":]
Yd = Ydf.loc[:"2012-12-31"]
obs_t = Yv.apply(tt)
obs_td = Yd.apply(tt)
# signals matrix for the shuffle null: every variant is linear in the month's signal; shuffle the signal vector jointly
NP = 20000
Ym = Yv.values
n_m = Ym.shape[0]
eps = rng.choice([-1.0, 1.0], size=(NP, n_m))
mean_ = eps @ Ym / n_m
sq = (eps ** 2) @ (Ym ** 2) / n_m
sd_ = np.sqrt(np.maximum(sq - mean_ ** 2, 1e-18) * n_m / (n_m - 1))
tnull = mean_ / sd_ * np.sqrt(n_m)
maxnull = tnull.max(axis=1)
fam = {"n_variants_in_family": int(Ydf.shape[1]), "n_months_valid": int(n_m),
       "valid_t_by_variant": {k: round(float(v), 2) for k, v in obs_t.sort_values(ascending=False).items()},
       "design_t_by_variant": {k: round(float(v), 2) for k, v in obs_td.sort_values(ascending=False).items()},
       "variant_with_best_design_t": str(obs_td.idxmax()), "its_valid_t": float(obs_t[obs_td.idxmax()]),
       "signflip_null_max_t_quantiles": {q: float(np.quantile(maxnull, q)) for q in [0.5, 0.9, 0.95, 0.99]},
       "fwer_p_combined_TLT": float((maxnull >= obs_t["TLT:combined_s4"]).mean()),
       "fwer_p_best_variant": float((maxnull >= obs_t.max()).mean()),
       "single_test_p_combined_TLT_one_sided": float((tnull[:, list(Yv.columns).index("TLT:combined_s4")] >= obs_t["TLT:combined_s4"]).mean())}
# shuffle null (preserves the mean of the signal, i.e. keeps the disconnected turn-of-month part in the null)
def shuffled_t(ev_st, ev_si, nperm=4000):
    cols = list(Yv.columns)
    E1, E2 = ev_st.loc["2013-01-01":], ev_si.loc["2013-01-01":]
    common = E1.index.intersection(E2.index)
    E1, E2 = E1.loc[common], E2.loc[common]
    out = np.empty((nperm, len(cols)))
    S1 = E1[["s3", "s4", "s5"]].values
    S2 = E2[["s3", "s4", "s5"]].values
    for p in range(nperm):
        perm = rng.permutation(len(common))
        e1, e2 = E1.copy(), E2.copy()
        e1[["s3", "s4", "s5"]] = S1[perm]
        e2[["s3", "s4", "s5"]] = S2[perm]
        vals = {}
        for pname, ev in [("TLT", e1), ("IEF", e2)]:
            for vn, legs in FAMILY.items():
                vals[f"{pname}:{vn}"] = event_returns(ev, legs)
                if vn == "primary_s4_T-3..T":
                    vals[f"{pname}:qtr_only"] = vals[f"{pname}:{vn}"].where(ev["q"], 0.0)
                    vals[f"{pname}:nonqtr_only"] = vals[f"{pname}:{vn}"].where(~ev["q"], 0.0)
        out[p] = [tt(vals[c]) for c in cols]
    return out


tsh = shuffled_t(EV_st, EV_si, nperm=1500)
mx = np.nanmax(tsh, axis=1)
ci = list(Yv.columns).index("TLT:combined_s4")
fam["shuffle_null_max_t_quantiles"] = {q: float(np.nanquantile(mx, q)) for q in [0.5, 0.9, 0.95, 0.99]}
fam["shuffle_fwer_p_combined_TLT"] = float((mx >= obs_t["TLT:combined_s4"]).mean())
fam["shuffle_single_p_combined_TLT"] = float((tsh[:, ci] >= obs_t["TLT:combined_s4"]).mean())
fam["shuffle_null_mean_t_combined_TLT"] = float(np.nanmean(tsh[:, ci]))
A["family_wise_multiple_testing"] = fam
log("family-wise done")

# ---------- A7: crisis / few-period dependence (event level, validation)
ex = {}
for nm, mask in {"ex_2020": e_comb.index.year != 2020, "ex_2024": e_comb.index.year != 2024,
                 "ex_2022": e_comb.index.year != 2022, "ex_2008_2009": ~e_comb.index.year.isin([2008, 2009])}.items():
    ex[nm] = ev_stats(e_comb[mask], {"full": (None, None), "valid_2013_2026": ("2013-01-01", None)})
e_v = e_comb.loc["2013-01-01":]
ex["valid_trimmed_5pct_each_side_mean_bp"] = float(e_v[(e_v > e_v.quantile(0.05)) & (e_v < e_v.quantile(0.95))].mean() * 1e4)
ex["valid_2013_2018_vs_2019_2026"] = {"2013_2018": ev_stats(e_comb.loc["2013":"2018"], {"x": (None, None)})["x"],
                                     "2019_2026": ev_stats(e_comb.loc["2019":"2026"], {"x": (None, None)})["x"]}
A["dependence"] = ex

# ---------- A8: dividend alignment check (TLT ex-dates fall on T+1; adjclose must compensate on the same day)
_a = ADJ["TLT"].dropna()                      # the panel contains non-trading (crypto) days: drop them first
ra = _a.pct_change(fill_method=None)
rc = CLS["TLT"].reindex(_a.index).pct_change(fill_method=None)
dd = (ra - rc).dropna()
exd = dd[dd > 2e-5]
pos_in_month = pd.Series(np.arange(len(R_st)), index=R_st.index).groupby([R_st.index.year, R_st.index.month]).rank().reindex(exd.index)
A["dividend_check_TLT"] = {"n_exdates": int(len(exd)), "share_on_first_trading_day": float((pos_in_month == 1).mean()),
                           "mean_div_bp": float(exd.mean() * 1e4),
                           "mean_TLT_total_return_on_T+1_valid_bp": float(R_st["TLT"].iloc[EV_st.loc["2013":, "iT"].values + 1].mean() * 1e4),
                           "mean_TLT_total_return_all_days_valid_bp": float(R_st["TLT"].loc["2013":].mean() * 1e4)}
OUT["A_SPY_TLT_combined"] = A
log("PART A done")

# ============================================================================ PART B: Russell reconstitution IWM vs SPY
log("PART B")
B: dict = {}
pxr = ADJ[["IWM", "SPY"]].dropna()
R_iw = pxr.pct_change(fill_method=None).iloc[1:]
cal = R_iw.index
x_iw = R_iw["IWM"] - R_iw["SPY"]


def recon_rule(yv):
    """4th Friday of June (= last Friday unless it falls on the 29th/30th) from 2004; before: last trading day of June."""
    fr = pd.date_range(f"{yv}-06-01", f"{yv}-06-30", freq="W-FRI")
    if yv <= 2003:
        d = pd.Timestamp(f"{yv}-06-30")
    elif yv <= 2006:
        d = fr[-1]                      # last Friday of June (2006: June 30; checked against IWM volume below)
    else:
        d = fr[3]
    return cal[cal <= d][-1]


RD = {yv: recon_rule(yv) for yv in range(2000, 2027)}
# volume check: the recon day should be the highest-volume June day for IWM (closing-auction rebalancing)
volI = VOLU["IWM"].reindex(cal)
vchk = {}
for yv, d in RD.items():
    j = volI.loc[f"{yv}-06-01":f"{yv}-06-30"]
    if len(j) < 5 or j.isna().all():
        continue
    vchk[int(yv)] = {"rule_date": str(d.date()), "max_vol_day": str(j.idxmax().date()),
                     "rule_vol_over_june_median": float(volI.loc[d] / j.median())}
B["recon_date_volume_check"] = vchk
B["n_years_rule_date_is_max_volume_day"] = int(sum(v["rule_date"] == v["max_vol_day"] for v in vchk.values()))


def ev_windows(x, dates, a, b):
    out = {}
    for d in dates:
        q0 = cal.get_loc(d)
        if q0 + a < 1 or q0 + b >= len(cal):
            continue
        out[d] = float(x.iloc[q0 + a: q0 + b + 1].sum())
    return pd.Series(out)


dates = list(RD.values())
pre = ev_windows(x_iw, dates, -4, 0)
post = ev_windows(x_iw, dates, 1, 5)
comb_r = (pre - post).dropna()
RP = {"all": (None, None), "design_2000_2012": (None, "2012-12-31"), "valid_2013_2026": ("2013-01-01", None),
      "recent_2015_2026": ("2015-01-01", None)}
B["per_event_pre_-4..0"] = ev_stats(pre, RP)
B["per_event_post_+1..+5"] = ev_stats(post, RP)
B["per_event_pre_minus_post"] = ev_stats(comb_r, RP)
B["valid_events_bp"] = {str(k.date()): round(float(v) * 1e4, 1) for k, v in comb_r.loc["2013":].items()}
# leave-one-out on validation
cv = comb_r.loc["2013":]
loo = [tt(cv.drop(k)) for k in cv.index]
B["valid_leave_one_out_t_min_max"] = [float(np.min(loo)), float(np.max(loo))]
B["valid_drop_best_event_t"] = tt(cv.drop(cv.idxmax()))
B["valid_median_bp"] = float(cv.median() * 1e4)
B["valid_sign_test_p_one_sided"] = float(1 - __import__("scipy.stats", fromlist=["binom"]).binom.cdf((cv > 0).sum() - 1, len(cv), 0.5))
# daily strategy (signs as in N16: + pre, - post), costs 1 bp per leg one-way, borrow 0.3%/yr
pos = pd.Series(0.0, index=cal)
for d in dates:
    q0 = cal.get_loc(d)
    pos.iloc[q0 - 4: q0 + 1] = 1.0
    pos.iloc[q0 + 1: q0 + 6] = -1.0
gR, nR, toR = pnl(R_iw, pos, c_s=1.0, c_b=1.0, bor_s=0.003, bor_b=0.003)
B["daily_strategy_base_costs"] = daily_stats(gR, nR, toR, periods={"full": (None, None), "design_le2012": (None, "2012-12-31"),
                                                                   "valid_2013_2026": ("2013-01-01", None),
                                                                   "recent_2015_2026": ("2015-01-01", None)})
gR2, nR2, _ = pnl(R_iw, pos, c_s=2.0, c_b=2.0, bor_s=0.006, bor_b=0.006)
B["daily_strategy_2x_costs_valid"] = {"sharpe_net": sr(nR2.loc["2013":]), "t_nw_net": core.nw_tstat(nR2.loc["2013":])}
# window-sensitivity grid: sign of each window fixed on 2000-2012 (as N16), evaluated 2013-2026
grid = {}
for pa in [(-4, 0), (-5, 0), (-3, 0), (-2, 0), (-4, -1), (-9, 0)]:
    for pb in [(1, 5), (1, 3), (1, 2), (2, 6), (1, 10)]:
        e1 = ev_windows(x_iw, dates, *pa)
        e2 = ev_windows(x_iw, dates, *pb)
        s1 = np.sign(e1.loc[:"2012"].mean())
        s2 = np.sign(e2.loc[:"2012"].mean())
        ev_ = (s1 * e1 + s2 * e2).dropna()
        grid[f"pre{pa}_post{pb}"] = {"design_signs": [float(s1), float(s2)], "design_t": tt(ev_.loc[:"2012"]),
                                     "valid_mean_bp": float(ev_.loc["2013":].mean() * 1e4), "valid_t": tt(ev_.loc["2013":])}
vts = np.array([v["valid_t"] for v in grid.values()])
B["window_grid"] = grid
B["window_grid_summary"] = {"n": int(len(vts)), "median_valid_t": float(np.median(vts)), "min": float(vts.min()),
                            "max": float(vts.max()), "share_valid_t_gt_2": float((vts > 2).mean()),
                            "N16_choice_valid_t": grid["pre(-4, 0)_post(1, 5)"]["valid_t"]}
# placebos: (a) same windows around the 4th Friday of the other 11 months; (b) June dates shifted by +-10..20 days
plc_dates = []
for yv in range(2000, 2027):
    for mo in [m for m in range(1, 13) if m != 6]:
        fr = pd.date_range(pd.Timestamp(yv, mo, 1), pd.Timestamp(yv, mo, 1) + pd.offsets.MonthEnd(0), freq="W-FRI")
        dd_ = cal[cal <= fr[3]]
        if len(dd_) and dd_[-1] < cal[-12]:
            plc_dates.append(dd_[-1])
pl_ev = (ev_windows(x_iw, plc_dates, -4, 0) - ev_windows(x_iw, plc_dates, 1, 5)).dropna()
B["placebo_4th_friday_other_months"] = ev_stats(pl_ev, RP)
B["placebo_4th_friday_other_months_valid_sd_bp"] = float(pl_ev.loc["2013":].std() * 1e4)
B["june_event_valid_sd_bp"] = float(cv.std() * 1e4)
shift = {}
for off in [-20, -15, -10, 10, 15, 20]:
    ds = [cal[cal.get_loc(d) + off] for d in dates if 0 <= cal.get_loc(d) + off < len(cal) - 6]
    e_ = (ev_windows(x_iw, ds, -4, 0) - ev_windows(x_iw, ds, 1, 5)).dropna()
    shift[off] = {"valid_mean_bp": float(e_.loc["2013":].mean() * 1e4), "valid_t": tt(e_.loc["2013":])}
B["placebo_june_shifted_dates"] = shift
# December 2026 (first semi-annual recon); FTSE Russell effective after the close of the 2nd Friday of December 2026 (as N16)
d26 = pd.Timestamp("2026-12-11")
if d26 in cal:
    q0 = cal.get_loc(d26)
    B["dec2026_single_event_bp"] = {"pre_-4..0": float(x_iw.iloc[q0 - 4:q0 + 1].sum() * 1e4),
                                    "post_+1..+5": float(x_iw.iloc[q0 + 1:q0 + 6].sum() * 1e4),
                                    "strategy_pre_minus_post": float((x_iw.iloc[q0 - 4:q0 + 1].sum() - x_iw.iloc[q0 + 1:q0 + 6].sum()) * 1e4)}
ix = ADJ[["^RUT", "^GSPC"]].dropna()
xi = (ix["^RUT"].pct_change(fill_method=None) - ix["^GSPC"].pct_change(fill_method=None)).dropna()
d0 = {}
for yv in range(1989, 2027):
    fr = pd.date_range(f"{yv}-06-01", f"{yv}-06-30", freq="W-FRI")
    d = pd.Timestamp(f"{yv}-06-30") if yv <= 2003 else (fr[-1] if yv <= 2006 else fr[3])
    d = xi.index[xi.index <= d][-1]
    d0[d] = float(xi.loc[d])
d0 = pd.Series(d0)
B["index_level_day0_RUT_minus_GSPC"] = ev_stats(d0, {"1989_2012": (None, "2012-12-31"), "2013_2026": ("2013-01-01", None)})
OUT["B_russell"] = B
log("PART B done")

# ============================================================================ PART C: S&P 500 additions run-up
log("PART C")
C: dict = {}
SPC = pd.read_csv(CACHE16 / "dl_sp500" / "sp500_changes.csv", parse_dates=["date"])


def parse_ann(src, note):
    src, note = str(src), str(note)
    for pat, f in [(r"press\.spglobal\.com/(\d{4})-(\d{2})-(\d{2})", None), (r"/announcements/(\d{4})(\d{2})(\d{2})-", None),
                   (r"[Aa]nnounced (?:on )?(\d{4})-(\d{2})-(\d{2})", None)]:
        m = re.search(pat, src if "announced" not in pat.lower() else note)
        if m:
            return pd.Timestamp(f"{m.group(1)}-{m.group(2)}-{m.group(3)}")
    return pd.NaT


adds = SPC[(SPC.action == "add") & SPC.reason.isin(["replacement", "market cap"]) & (SPC.date >= "2000-01-01")].copy()
adds["A"] = [parse_ann(s, n) for s, n in zip(adds.source, adds.note)]
adds["tk"] = adds.ticker.str.replace(".", "-", regex=False)
STK = core.load("stk_ret_d").loc[:END]
STKDV = core.load("stk_dollarvol_d").loc[:END]
YR = pd.read_parquet(CACHE16 / "sp500_adds_yahoo_ret.parquet")
YV = pd.read_parquet(CACHE16 / "sp500_adds_yahoo_dv.parquet")
spyp = ADJ["SPY"].dropna()
spy_r = spyp.pct_change(fill_method=None).iloc[1:]
calS = spy_r.index


def get_stock(t):
    if t in STK.columns:
        return STK[t].reindex(calS), STKDV[t].reindex(calS), "local_panel"
    if t in YR.columns:
        return YR[t].reindex(calS), YV[t].reindex(calS), "yahoo_cache"
    return None, None, None


rows, excl = [], {"no_ann_date": 0, "no_price": 0, "bad_E": 0, "no_spike": 0, "empty_window": 0}
for _, ev in adds.iterrows():
    if pd.isna(ev["A"]):
        excl["no_ann_date"] += 1
        continue
    r, dv, srcp = get_stock(ev["tk"])
    if r is None:
        excl["no_price"] += 1
        continue
    E = pd.Timestamp(ev["date"])
    if E not in calS:
        excl["bad_E"] += 1
        continue
    pE = calS.get_loc(E)
    pA = int(np.searchsorted(calS.values, np.datetime64(ev["A"]), side="right") - 1)
    if pA < 70 or pE + 6 >= len(calS):
        excl["bad_E"] += 1
        continue
    x = (r - spy_r).values
    if np.isnan(x[pA - 1: pE + 1]).mean() > 0.2:
        excl["no_price"] += 1
        continue
    base = np.nanmedian(dv.values[pA - 65: pA - 5]) if dv is not None else np.nan
    spike = dv.values[pE - 1] / base if base and base > 0 else np.nan
    if not (spike >= 2.0):
        excl["no_spike"] += 1
        continue
    if pA + 2 > pE - 1:
        excl["empty_window"] += 1
        continue
    rows.append({"tk": ev["tk"], "E": E, "A": ev["A"], "src": srcp, "pA": pA, "pE": pE,
                 "ar_A": x[pA], "ar_A1": x[pA + 1], "ar_A2": x[pA + 2],
                 "dv_A": dv.values[pA] / base, "dv_A1": dv.values[pA + 1] / base, "dv_A2": dv.values[pA + 2] / base,
                 "runup": float(np.nansum(x[pA + 2: pE])), "days": int(pE - 1 - (pA + 1)), "spike_Em1": spike})
T = pd.DataFrame(rows).sort_values("E").set_index("E")
C["excluded"] = excl
C["n_events"] = int(len(T))
C["n_by_year"] = {int(k): int(v) for k, v in T.groupby(T.index.year).size().items()}
SPP = {"all": (None, None), "2009_2014": (None, "2014-12-31"), "valid_2015_2026": ("2015-01-01", None),
       "2019_2026": ("2019-01-01", None)}
C["runup_per_event"] = ev_stats(T["runup"], SPP)
C["announcement_day_alignment"] = {
    "median_abs_ar_bp": {"A": float(T["ar_A"].abs().median() * 1e4), "A+1": float(T["ar_A1"].abs().median() * 1e4),
                         "A+2": float(T["ar_A2"].abs().median() * 1e4)},
    "median_dv_ratio": {"A": float(T["dv_A"].median()), "A+1": float(T["dv_A1"].median()), "A+2": float(T["dv_A2"].median())},
    "share_events_dv_A2_gt_dv_A1": float((T["dv_A2"] > T["dv_A1"]).mean()),
    "share_events_dv_A_gt_dv_A1": float((T["dv_A"] > T["dv_A1"]).mean()),
    "suspect_late_dates (dv_A2>dv_A1 & dv_A2>3)": [f"{r.tk} {str(i.date())}" for i, r in T[(T.dv_A2 > T.dv_A1) & (T.dv_A2 > 3)].iterrows()]}
# runup excluding events whose announcement may be later than parsed (would put the jump inside the run-up window)
ok = ~((T.dv_A2 > T.dv_A1) & (T.dv_A2 > 3))
C["runup_excluding_suspect_dates"] = ev_stats(T.loc[ok, "runup"], SPP)
v = T.loc["2015":, "runup"]
C["valid_top_events"] = {f"{T.loc['2015':].iloc[i]['tk']} {str(v.index[i].date())}": round(float(v.iloc[i]) * 1e4, 1)
                         for i in np.argsort(-v.values)[:8]}
C["valid_bottom_events"] = {f"{T.loc['2015':].iloc[i]['tk']} {str(v.index[i].date())}": round(float(v.iloc[i]) * 1e4, 1)
                            for i in np.argsort(v.values)[:5]}
C["valid_trimmed"] = {"drop_top3_mean_bp": float(v.drop(v.nlargest(3).index).mean() * 1e4) if len(v) > 5 else np.nan,
                      "drop_top3_t": tt(v.sort_values().iloc[:-3]),
                      "winsor_5pct_mean_bp": float(v.clip(v.quantile(0.05), v.quantile(0.95)).mean() * 1e4),
                      "winsor_5pct_t": tt(v.clip(v.quantile(0.05), v.quantile(0.95)))}
# cluster by announcement date (stocks announced together are one decision)
cl_ = T.loc["2015":].groupby("A")["runup"].mean()
C["valid_clustered_by_announcement"] = {"n_clusters": int(len(cl_)), "mean_bp": float(cl_.mean() * 1e4), "t": tt(cl_)}


def daily_book(T_, c_stock=3.0, c_spy=1.0):
    """Equal weight across active events (realised days pA+2..pE-1), short SPY with equal notional."""
    n = len(calS)
    act = np.zeros((n, len(T_)))
    Rm = np.zeros((n, len(T_)))
    for j, (E, rw) in enumerate(T_.iterrows()):
        a, b = int(rw["pA"]) + 2, int(rw["pE"]) - 1
        act[a:b + 1, j] = 1.0
        r_, _, _ = get_stock(rw["tk"])
        Rm[:, j] = np.nan_to_num(r_.values)
    nact = act.sum(axis=1)
    w = np.where(nact[:, None] > 0, act / np.maximum(nact[:, None], 1), 0.0)     # weights held over realised day t
    g = (w * Rm).sum(axis=1) - w.sum(axis=1) * spy_r.values
    dw = np.abs(np.diff(np.vstack([np.zeros((1, w.shape[1])), w]), axis=0)).sum(axis=1)
    dspy = np.abs(np.diff(np.concatenate([[0.0], w.sum(axis=1)])))
    cost = dw * c_stock * 1e-4 + dspy * c_spy * 1e-4 + w.sum(axis=1) * 0.003 / 252   # borrow on SPY short
    g = pd.Series(g, index=calS)
    to = pd.Series(dw + dspy, index=calS)
    return g, g - pd.Series(cost, index=calS), to


gS, nS, toS = daily_book(T)
C["daily_strategy_3bp"] = daily_stats(gS, nS, toS, periods={k: v for k, v in SPP.items() if k != "all"} | {"all": ("2009-01-01", None)})
for cst in [6.0, 10.0]:
    _, nn_, _ = daily_book(T, c_stock=cst, c_spy=2.0)
    C[f"daily_net_sharpe_{int(cst)}bp"] = {k: sr(nn_.loc[a:b]) for k, (a, b) in SPP.items() if k != "all"}
# drop the single best validation event and recompute the daily book
Tdrop = T.drop(index=v.idxmax()) if len(v) else T
gD, nD, toD = daily_book(Tdrop)
C["daily_strategy_drop_best_event"] = {k: {"sharpe_gross": sr(gD.loc[a:b]), "sharpe_net": sr(nD.loc[a:b]),
                                           "t_nw": core.nw_tstat(gD.loc[a:b])} for k, (a, b) in SPP.items() if k != "all"}
# placebo: same holding windows, but for stocks that were already in the index? -> use the SAME stocks shifted 30 trading
# days earlier (no index demand): run-up over pA-28..pE-31
pl_rows = []
for E, rw in T.iterrows():
    r_, _, _ = get_stock(rw["tk"])
    x = (r_ - spy_r).values
    a, b = int(rw["pA"]) + 2 - 30, int(rw["pE"]) - 1 - 30
    if a > 0:
        pl_rows.append((E, float(np.nansum(x[a:b + 1]))))
pl = pd.Series(dict(pl_rows))
C["placebo_same_stocks_30d_earlier"] = ev_stats(pl, SPP)
pl2, ba = [], []
for E, rw in T.iterrows():
    r_, _, _ = get_stock(rw["tk"])
    x = (r_ - spy_r).values
    L = int(rw["pE"]) - 1 - (int(rw["pA"]) + 2) + 1
    a = int(rw["pE"]) + 20
    if a + L < len(calS):
        pl2.append((E, float(np.nansum(x[a:a + L]))))
    # beta-adjusted run-up: beta of stock on SPY over [pA-260, pA-10]
    rr = r_.values[int(rw["pA"]) - 260: int(rw["pA"]) - 10]
    mm = spy_r.values[int(rw["pA"]) - 260: int(rw["pA"]) - 10]
    ok_ = ~np.isnan(rr)
    if ok_.sum() > 100:
        beta = np.cov(rr[ok_], mm[ok_])[0, 1] / np.var(mm[ok_], ddof=1)
        w_ = slice(int(rw["pA"]) + 2, int(rw["pE"]))
        ba.append((E, float(np.nansum(r_.values[w_] - beta * spy_r.values[w_])), beta))
C["placebo_same_stocks_post_inclusion_E+20"] = ev_stats(pd.Series(dict(pl2)), SPP)
bdf = pd.DataFrame(ba, columns=["E", "runup_beta_adj", "beta"]).set_index("E")
C["runup_beta_adjusted"] = ev_stats(bdf["runup_beta_adj"], SPP)
C["median_beta_valid"] = float(bdf.loc["2015":, "beta"].median())
C["median_window_days"] = float(T["days"].median())
OUT["C_sp500_adds"] = C
log("PART C done")

# ============================================================================ figure
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for nm, s, c in [("SPY/TLT combined (net, N16 rule)", N_COMB, "k"), ("signal T-5 (net)", nl, "tab:blue"),
                 ("next-open entry (net)", nx, "tab:orange")]:
    ax[0].plot(s.cumsum().index, s.cumsum().values * 100, label=nm, color=c, lw=1)
ax[0].axvline(pd.Timestamp("2013-01-01"), color="r", ls="--", lw=0.8)
ax[0].axvline(pd.Timestamp("2025-02-01"), color="m", ls=":", lw=0.8)
ax[0].set_title("A. SPY/TLT month-end + reversal: cum. net return (%)")
ax[0].legend(fontsize=7)
dist = OUT["A_SPY_TLT_combined"]["placebo_pseudo_month_ends_combined_rule"]["distribution_valid_t_by_shift"]
ax[1].bar(list(dist.keys()), list(dist.values()), color="grey", label="placebo calendars (shift, trading days)")
ax[1].bar([0], [OUT["A_SPY_TLT_combined"]["placebo_pseudo_month_ends_combined_rule"]["real_valid_t"]], color="r", label="true month-end")
ax[1].axhline(2, color="k", lw=0.5, ls="--")
ax[1].set_title("A. Validation t (2013-2026) of the same rule on shifted calendars")
ax[1].legend(fontsize=7)
ax[2].bar(range(len(cv)), cv.values * 1e4, color=["tab:green" if x > 0 else "tab:red" for x in cv.values])
ax[2].set_xticks(range(len(cv)))
ax[2].set_xticklabels([str(d.year) for d in cv.index], rotation=90, fontsize=7)
ax[2].set_title("B. Russell: validation events, pre(-4..0) minus post(+1..+5), bp")
plt.tight_layout()
plt.savefig(core.RESULTS / "fig_N16V_verify.png", dpi=110)
plt.close()

Av = OUT["A_SPY_TLT_combined"]
Bv = OUT["B_russell"]
Cv = OUT["C_sp500_adds"]
OUT["verdicts"] = {
    "SPY_TLT_monthend_plus_reversal": {
        "status": "weakened",
        "reproduced": {k: round(Av["reproduction_combined_SPY_TLT_base_costs"]["valid_2013_2026"][k], 3)
                       for k in ["sharpe_gross", "sharpe_net", "t_nw_gross", "ff_alpha_ann_pct", "ff_alpha_t", "breakeven_bps"]},
        "no_lookahead": "signal T-5 / T-6 and next-open entry keep validation t 2.6-3.3; TLT ex-dates (day 1) compensated",
        "net_sharpe_valid_2x_costs": round(Av["combined_SPY_TLT_2x_costs"]["valid_2013_2026"]["sharpe_net"], 3),
        "fwer_p_signflip_18_variants": Av["family_wise_multiple_testing"]["fwer_p_combined_TLT"],
        "fwer_p_shuffle_18_variants": Av["family_wise_multiple_testing"]["shuffle_fwer_p_combined_TLT"],
        "design_selected_variant_valid_t": Av["family_wise_multiple_testing"]["its_valid_t"],
        "share_valid_profit_from_T+1": Av["decomposition_SPY_TLT_combined"]["valid_2013_2026"]["share_T+1_only"],
        "placebo_calendar_share_t_ge_real": Av["placebo_pseudo_month_ends_combined_rule"]["share_placebo_shifts_with_t_ge_real"],
        "valid_2019_2026_net_sharpe": Av["timing_robustness"]["subperiods_base_rule"]["2019_2026"]["sharpe_net"],
        "best_estimate_valid_net_sharpe": 0.3},
    "Russell_IWM_SPY_recon": {
        "status": "weakened",
        "reproduced_event_t": Bv["per_event_pre_minus_post"]["valid_2013_2026"]["t"],
        "window_grid_median_valid_t": Bv["window_grid_summary"]["median_valid_t"],
        "leave_one_out_min_t": Bv["valid_leave_one_out_t_min_max"][0],
        "sign_test_p": Bv["valid_sign_test_p_one_sided"],
        "best_estimate_valid_net_sharpe": 0.3},
    "SP500_adds_runup": {
        "status": "weakened",
        "reproduced_valid_sharpe_net": Cv["daily_strategy_3bp"]["valid_2015_2026"]["sharpe_net"],
        "drop_top3_t": Cv["valid_trimmed"]["drop_top3_t"],
        "drop_best_event_net_sharpe": Cv["daily_strategy_drop_best_event"]["valid_2015_2026"]["sharpe_net"],
        "same_stocks_post_inclusion_drift_bp": Cv["placebo_same_stocks_post_inclusion_E+20"]["valid_2015_2026"]["mean_bp"],
        "best_estimate_valid_net_sharpe": 0.15},
    "n_variants_N16": 37, "n_variants_this_verifier": 18 + 30 + 6 + 4,
}
OUT["meta"]["runtime_s"] = round(time.time() - t0, 1)
core.save_json(OUT, NAME)
log("saved")
