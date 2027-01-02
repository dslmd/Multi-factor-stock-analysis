"""N5_vix_term_structure_propagator: the VIX term structure as a propagator in maturity space, and volatility ETPs.

Physics picture.  The VIX futures / implied-vol curve F(tau) = E^Q[VIX_{t+tau}] is the propagator of the variance
field in maturity space: for a mean-reverting variance F(tau) ~ theta + (VIX - theta) e^{-kappa tau} + RP(tau).
Selling the short end earns the roll-down, i.e. the variance risk premium (a one-loop, second-moment object),
and the slope VIX/VIX3M measures how far the system sits from its equilibrium curve.  We ask
  (1) roll yield / VRP: does a pre-registered contango filter (hold short-VIX only when VIX/VIX3M < 1) survive
      post-2018 net of costs, borrow and tail risk?  Variants: VIX/VIX3M < 0.95, VIX9D/VIX < 1 and the published
      Simon-Campasano (2014) futures-basis rule; baseline = always short.
  (2) VRP timing of SPY/QQQ: does the slope predict 1-21 day index returns beyond the VIX level?
  (3) maturity-space propagator: lag-1 lead-lag among VIX9D/VIX/VIX3M changes and among tradable constant-maturity
      VX futures; entropy production (broken detailed balance) in maturity space and the SR*_anti bound.
  (4) forced-flow coupling: leveraged / inverse VIX ETPs must buy VIX futures after VIX rises (L(L-1) > 0 for
      both -1x and 2x products), at the 4:15pm settlement.  Measure the 4:00->4:15pm continuation (futures
      settlement vs ETP 4pm close) before / after the Feb-2018 de-leveraging of SVXY / UVXY.

Data.  CBOE index closes (4:15pm ET) VIX/VIX3M/VIX9D/VVIX; ETP prices (4:00pm close) VIXY VXX VIXM SVXY UVXY SVIX
UVIX SPY QQQ from the y3 panel (returns RECOMPUTED per ticker: y3_daily_ret has NaNs after every weekend/holiday);
CBOE CFE daily settlements of all monthly VX futures 2006-2027 (downloaded, cached in data/cache_N5/).  From the
futures: a replication of the S&P 500 VIX Short-Term Futures Index ER (corr 0.95 with VIXY daily, +96.1% on
2018-02-05 = the XIV event), tradable constant-maturity futures returns CM30..CM180, and the SC daily roll.

Synthetic short-vol instruments (so that 2018-02-05 is included):
  SYN_MKT : -1x VIXY, rebalanced daily at the 4pm close (what a short-VIXY-shares account earns at market prices).
            Excess return = -(r_VIXY - rf) - borrow; daily rebalancing trades 2|r_VIXY| of equity.
  SYN_FUT : -1x short-term VX futures index rebalanced at the 4:15pm settlement (= the NAV of a -1x inverse ETP:
            XIV / SVXY before 2018-02-27 / SVIX).  Costs: VX futures ~15 bp one-way on roll + rebalance turnover.
  SVXY    : the actual ETP (-1x until 2018-02-27, -0.5x after); SVXY_1X = 2x SVXY after 2018-02-27, financed at
            rf + 0.5%; SVIX: actual -1x ETP since 2022-03-30.
Execution: decision at the 4:15pm index close of day t; ETPs traded at the next open (primary), or the next 4pm
close (skip 1); 'same close' (15-min look-ahead for 4pm instruments) shown for reference only.  Futures: next
open (approx., VIXY overnight as proxy), next settlement (skip 1) or same settlement (reference only).
VX daily settlement moved from 3:15pm CT (4:15 ET) to 3:00pm CT (4:00 ET) in late Oct 2020 (CFE SR-CFE-2020-028;
detected in the data as a 3.2x drop of the vol-normalised settlement-vs-ETP-close gap at ~2020-10-26..11-01), so
after that date 'same settlement' is also a 15-min look-ahead and the 4:00->4:15 window of Part 4 is unobservable.
Periods: pre-sample 2007-04..2010 (futures only), design 2011-2017, validation 2018-2026, recent 2015-2026.
Costs: ETPs 4 bp one-way (3-5); borrow for shorting VIXY 1 / 5 / 10 %/yr (break-even reported); SPY/QQQ 1 bp.
Output: results/N5_vix_term_structure_propagator.json (summary statistics). The daily strategy returns and the
VIX/VIX3M path (Cboe data, Yahoo ETP prices) go to data/private_results/N5_vix_term_structure_propagator_returns_d.csv
and are not published (Cboe terms allow a private copy, not republished daily series; DATA_LICENSES.md).
The overview figure fig_N5_overview.png (daily index paths) is written to data/private_results/figures/.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
import core  # noqa: E402
import diagrams  # noqa: E402
import N5_lib as L  # noqa: E402
from data_terms import private_figure, private_path, rel  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
EXP = "N5_vix_term_structure_propagator"
T0 = time.time()
RNG = np.random.default_rng(20261230)

# ----------------------------------------------------------------------------- a-priori settings
PERIODS = {"presample_2007_2010": ("2007-04-01", "2010-12-31"), "design_2011_2017": ("2011-01-01", "2017-12-31"),
           "validation_2018_2026": ("2018-01-01", "2026-12-31"), "recent_2015_2026": ("2015-01-01", "2026-12-31"),
           "full_2011_2026": ("2011-01-01", "2026-12-31")}
C_ETP = 4e-4          # one-way cost, VIX ETPs
C_FUT = 15e-4         # one-way cost, VX futures (half a 0.05 tick on a ~17 price)
C_IDX = 1e-4          # SPY / QQQ
BORROW = {"b1": 0.01, "b5": 0.05, "b10": 0.10}
PRIMARY_BORROW = "b5"
FIN_SPREAD = 0.005    # synthetic leverage financing spread over rf
SIGNALS = ["always", "ts_vix_vix3m_lt1", "ts_vix_vix3m_lt095", "ts_vix9d_vix_lt1", "sc_basis_gt010"]
N_VARIANTS = 0
LOG = []


def log(msg):
    s = f"[{time.time() - T0:6.1f}s] {msg}"
    print(s, flush=True)
    LOG.append(s)


# ----------------------------------------------------------------------------- data
TICK = ["SPY", "QQQ", "VIXY", "VXX", "VIXM", "SVXY", "UVXY", "SVIX", "UVIX"]
T = L.ticker_returns(TICK)
R, RON, RID = T["r"], T["on"], T["id"]
NYSE = R["SPY"].dropna().index
NYSE = NYSE[NYSE >= "2006-07-17"]
R, RON, RID = R.reindex(NYSE), RON.reindex(NYSE), RID.reindex(NYSE)

VF = L.vix_family()
Y = core.load("y3_daily_close")
for nm, ytk in [("VIX", "^VIX"), ("VIX3M", "^VIX3M"), ("VIX9D", "^VIX9D"), ("VVIX", "^VVIX")]:
    VF[nm] = VF[nm].combine_first(Y[ytk].dropna())
V = VF.reindex(NYSE).ffill(limit=3)

F = core.factors("d")
irx = Y["^IRX"].reindex(NYSE).ffill() / 100 / 252
RF = F["RF"].reindex(NYSE).combine_first(irx).ffill().fillna(0.0)

vx = L.fetch_vx()
S = L.vx_panel(vx)
cfe_cal = S.index
st_cache = L.CACHE / "st_cm.pkl"
if st_cache.exists():
    r_st_cfe, fw, CMR_cfe, CMP_cfe, sc_cfe, basis_cfe = pd.read_pickle(st_cache)
else:
    r_st_cfe, fw = L.st_index_er(S)
    CMR_cfe, CMP_cfe = L.cm_returns(S)
    sc_cfe, basis_cfe = L.sc_daily_roll(S, VF["VIX"])
    pd.to_pickle((r_st_cfe, fw, CMR_cfe, CMP_cfe, sc_cfe, basis_cfe), st_cache)


def cfe_to_nyse(x):
    """Compound CFE-day returns into NYSE days (3 CFE-only days get folded into the next NYSE day)."""
    x = x.dropna(how="all") if isinstance(x, pd.DataFrame) else x.dropna()
    nxt = NYSE[np.searchsorted(NYSE, x.index)[np.searchsorted(NYSE, x.index) < len(NYSE)]]
    x = x.iloc[:len(nxt)]
    lg = np.log1p(x)
    lg.index = nxt
    out = np.expm1(lg.groupby(level=0).sum(min_count=1))
    return out.reindex(NYSE)


R_ST = cfe_to_nyse(r_st_cfe)
CMR = cfe_to_nyse(CMR_cfe)
CMP = CMP_cfe.reindex(NYSE)
SC = sc_cfe.reindex(NYSE)
log(f"data ready: NYSE {NYSE.min().date()}..{NYSE.max().date()}  VX contracts {S.shape[1]}  "
    f"ST-index corr with VIXY {R_ST.corr(R['VIXY']):.3f}")

# ----------------------------------------------------------------------------- signals (known at 4:15pm close t)
ratio = V["VIX"] / V["VIX3M"]
ratio9 = V["VIX9D"] / V["VIX"]
SIG = pd.DataFrame(index=NYSE)
SIG["always"] = 1.0
SIG["ts_vix_vix3m_lt1"] = (ratio < 1).astype(float).where(ratio.notna())
SIG["ts_vix_vix3m_lt095"] = (ratio < 0.95).astype(float).where(ratio.notna())
SIG["ts_vix9d_vix_lt1"] = (ratio9 < 1).astype(float).where(ratio9.notna())
SIG["sc_basis_gt010"] = (SC > 0.10).astype(float).where(SC.notna())


# ----------------------------------------------------------------------------- strategy engine
def execute(d, a_r, a_on=None, a_id=None, mode="open1"):
    """d: exposure decided at the close of t (NaN -> flat).  Returns (gross excess return, switch turnover,
    exposure carried through the close of the realisation day, exposure during the day)."""
    d = d.reindex(NYSE).fillna(0.0)
    if mode == "close0":
        e = d.shift(1).fillna(0.0)
        ret = e * a_r
        sw = (e - e.shift(1).fillna(0.0)).abs()
        return ret, sw, e, e
    if mode == "close1":
        e = d.shift(2).fillna(0.0)
        ret = e * a_r
        sw = (e - e.shift(1).fillna(0.0)).abs()
        return ret, sw, e, e
    if mode == "open1":
        e_on = d.shift(2).fillna(0.0)
        e_id = d.shift(1).fillna(0.0)
        ret = (1 + e_on * a_on.fillna(0.0)) * (1 + e_id * a_id.fillna(0.0)) - 1
        ret = ret.where(a_r.notna())
        sw = (e_id - e_on).abs()
        return ret, sw, e_id, e_id
    raise ValueError(mode)


def instrument(name):
    """Excess-return components of a +1 unit of the short-vol instrument and its rebalance-turnover rule."""
    rf = RF
    if name == "SYN_MKT":
        live = R["VIXY"].notna()
        a_r = -(R["VIXY"] - rf)
        a_on = -RON["VIXY"] + rf
        a_id = -RID["VIXY"]
        reb = 2 * R["VIXY"].abs()                # daily re-hedge of a -1x short, fraction of equity
        cost, borrow = C_ETP, True
        modes = ["open1", "close1", "close0"]
    elif name == "SYN_FUT":
        live = R_ST.notna() & (R["VIXY"].notna() | (NYSE < pd.Timestamp("2011-01-04")))
        a_r = -R_ST                              # futures: excess return directly
        # roll turnover: the index moves 1/dt of notional from 1st to 2nd month each day (2 legs)
        reb = 2 * R_ST.abs() + 1.0 / 21.0       # rebalance + roll (calendar-spread order, ~1/dt of notional/day)
        # approximate next-open fills: overnight piece proxied by VIXY's 4pm->9:30am return, rest = open->4:15pm
        a_on = -RON["VIXY"].where(R_ST.notna())
        a_id = -((1 + R_ST) / (1 + RON["VIXY"]) - 1)
        cost, borrow = C_FUT, False
        modes = ["open1", "close1", "close0"]
    elif name == "SVXY":
        live = R["SVXY"].notna()
        a_r = R["SVXY"] - rf
        a_on = RON["SVXY"] - rf
        a_id = RID["SVXY"]
        reb = pd.Series(0.0, index=NYSE)
        cost, borrow = C_ETP, False
        modes = ["open1", "close1"]
    elif name == "SVXY_1X":
        live = R["SVXY"].notna()
        k = pd.Series(np.where(NYSE >= pd.Timestamp("2018-02-27"), 2.0, 1.0), index=NYSE)
        fin = (k - 1) * FIN_SPREAD / 252
        a_r = k * (R["SVXY"] - rf) - fin
        a_on = k * (RON["SVXY"] - rf) - fin
        a_id = k * RID["SVXY"]
        reb = (k - 1) * 2 * R["SVXY"].abs()       # keeping 2x requires daily re-levering
        cost, borrow = C_ETP, False
        modes = ["open1", "close1"]
    elif name == "SVIX":
        live = R["SVIX"].notna()
        a_r = R["SVIX"] - rf
        a_on = RON["SVIX"] - rf
        a_id = RID["SVIX"]
        reb = pd.Series(0.0, index=NYSE)
        cost, borrow = C_ETP, False
        modes = ["open1", "close1"]
    else:
        raise ValueError(name)
    return dict(live=live, a_r=a_r.where(live), a_on=None if a_on is None else a_on.where(live),
                a_id=None if a_id is None else a_id.where(live), reb=reb.where(live).fillna(0.0), cost=cost,
                borrow=borrow, modes=modes)


def run_strategy(inst, sig, mode, borrow_rate=BORROW[PRIMARY_BORROW], cost=None):
    I = instrument(inst) if isinstance(inst, str) else inst
    cost = I["cost"] if cost is None else cost
    d = SIG[sig] if isinstance(sig, str) else sig
    d = d.where(I["live"].reindex(NYSE).fillna(False))
    gross, sw, e_close, e_day = execute(d, I["a_r"], I["a_on"], I["a_id"], mode)
    gross = gross.where(I["live"])
    if mode == "open1":
        gross = gross.where(I["a_on"].notna())   # open fills need an open price (SYN_FUT: VIXY proxy, 2011+)
    to = sw + e_close * I["reb"]
    bor = e_day * borrow_rate / 252 if I["borrow"] else 0.0 * e_day
    net = gross - cost * to - bor
    return pd.DataFrame({"gross": gross, "net": net, "to": to.where(gross.notna()), "expo": e_day.where(gross.notna()),
                         "borrow": bor.where(gross.notna())})


def tail_stats(x):
    x = x.dropna()
    if len(x) < 20:
        return {}
    wk = (1 + x).resample("W-FRI").prod() - 1
    wk = wk[(1 + x).resample("W-FRI").count() > 0]
    cum = (1 + x).cumprod()
    dd = cum / cum.cummax() - 1
    return {"worst_day": float(x.min()), "worst_day_date": str(x.idxmin().date()), "best_day": float(x.max()),
            "worst_week": float(wk.min()), "worst_week_date": str(wk.idxmin().date()), "skew": float(x.skew()),
            "kurt": float(x.kurt()), "max_dd": float(dd.min()), "max_dd_trough": str(dd.idxmin().date()),
            "var1pct_daily": float(x.quantile(0.01))}


def summarize(df, a, b, alpha=True):
    x = df.loc[a:b]
    g, n = x["gross"].dropna(), x["net"].dropna()
    if len(g) < 60:
        return None
    out = {"start": str(g.index.min().date()), "end": str(g.index.max().date()), "n": int(len(g)),
           "time_in_market": float(x["expo"].mean()),
           "gross_mean_ann": float(g.mean() * 252), "vol_ann": float(g.std() * np.sqrt(252)),
           "sharpe_gross": float(g.mean() / g.std() * np.sqrt(252)), "t_gross": core.nw_tstat(g),
           "net_mean_ann": float(n.mean() * 252), "sharpe_net": float(n.mean() / n.std() * np.sqrt(252)),
           "t_net": core.nw_tstat(n), "turnover_per_day": float(x["to"].mean()),
           "borrow_ann": float(x["borrow"].mean() * 252)}
    gb = g.mean() + x["borrow"].mean()  # gross before borrow
    out["breakeven_bps_oneway"] = float((g.mean()) / x["to"].mean() * 1e4) if x["to"].mean() > 0 else np.nan
    out["tail_net"] = tail_stats(n)
    yrs = len(n) / 252
    out["cagr_net"] = float(np.exp(np.log1p(n.clip(lower=-0.999)).sum() / yrs) - 1)
    out["vol_drag_ann"] = float(0.5 * n.var() * 252)          # one-loop (tadpole) correction mu_g ~ mu - sigma^2/2
    out["kelly_fraction"] = float(n.mean() / n.var()) if n.var() > 0 else np.nan
    if alpha:
        fa = core.factor_alpha(n, "d")
        out["ff_alpha_ann_net"] = fa.get("alpha_ann")
        out["ff_alpha_t_net"] = fa.get("alpha_t")
        out["ff_betas"] = fa.get("betas")
    return out


def hac_reg(y, X, lags=None):
    df = pd.concat([y.rename("y"), X], axis=1).dropna()
    if len(df) < 60:
        return None
    lags = lags if lags is not None else int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    m = sm.OLS(df["y"], sm.add_constant(df.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return m


def incremental_alpha(y, base_list, a, b):
    """Alpha of y over baseline strategy returns + FF5+UMD+STR (daily), HAC t."""
    Fd = F[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]]
    X = pd.concat([*base_list, Fd], axis=1).loc[a:b]
    m = hac_reg(y.loc[a:b], X)
    if m is None:
        return None
    return {"alpha_ann": float(m.params["const"] * 252), "alpha_t": float(m.tvalues["const"]),
            "betas_baselines": {str(k): round(float(m.params[k]), 3) for k in X.columns[:len(base_list)]},
            "n": int(m.nobs)}


# ============================================================================= PART 1: short-vol timing
log("PART 1: short-vol term-structure timing")
P1 = {}
STRATS = {}
INSTS = ["SYN_MKT", "SYN_FUT", "SVXY", "SVXY_1X", "SVIX"]
for inst in INSTS:
    I = instrument(inst)
    for sig in SIGNALS:
        for mode in I["modes"]:
            key = f"{inst}|{sig}|{mode}"
            df = run_strategy(I, sig, mode)
            STRATS[key] = df
            N_VARIANTS += 1
            res = {}
            for pn, (a, b) in PERIODS.items():
                if inst != "SYN_FUT" and pn == "presample_2007_2010":
                    continue
                s_ = summarize(df, a, b)
                if s_ is not None:
                    res[pn] = s_
            P1[key] = res
log(f"  {len(P1)} strategy variants evaluated")

# borrow sensitivity + break-even borrow for the primary
PRIMARY = "SYN_MKT|ts_vix_vix3m_lt1|open1"
borrow_sens = {}
for bn, br in BORROW.items():
    df = run_strategy("SYN_MKT", "ts_vix_vix3m_lt1", "open1", borrow_rate=br)
    dfa = run_strategy("SYN_MKT", "always", "open1", borrow_rate=br)
    borrow_sens[bn] = {pn: {"timed_sharpe_net": summarize(df, a, b, alpha=False)["sharpe_net"],
                            "always_sharpe_net": summarize(dfa, a, b, alpha=False)["sharpe_net"]}
                       for pn, (a, b) in PERIODS.items() if pn != "presample_2007_2010"}
prim0 = run_strategy("SYN_MKT", "ts_vix_vix3m_lt1", "open1", borrow_rate=0.0)
be_borrow = {}
for pn, (a, b) in PERIODS.items():
    if pn == "presample_2007_2010":
        continue
    x = prim0.loc[a:b]
    # borrow rate (annual, charged while short) that sets the net mean (after 4 bp costs) to zero
    be_borrow[pn] = float(x["net"].mean() / x["expo"].mean() * 252) if x["expo"].mean() > 0 else np.nan

# incremental alpha of timed over always-short (same instrument, mode) and over the published SC rule
INCR = {}
for inst, mode in [("SYN_MKT", "open1"), ("SYN_FUT", "close1"), ("SYN_FUT", "open1"), ("SVXY", "open1"), ("SVXY_1X", "open1")]:
    base = STRATS[f"{inst}|always|{mode}"]["net"].rename("always")
    scb = STRATS[f"{inst}|sc_basis_gt010|{mode}"]["net"].rename("sc_rule")
    for sig in ["ts_vix_vix3m_lt1", "ts_vix_vix3m_lt095", "ts_vix9d_vix_lt1", "sc_basis_gt010"]:
        y = STRATS[f"{inst}|{sig}|{mode}"]["net"]
        for pn in ["design_2011_2017", "validation_2018_2026", "recent_2015_2026", "presample_2007_2010"]:
            a, b = PERIODS[pn]
            if inst != "SYN_FUT" and pn == "presample_2007_2010":
                continue
            INCR[f"{inst}|{sig}|{mode}|{pn}|vs_always"] = incremental_alpha(y, [base], a, b)
            if sig != "sc_basis_gt010":
                INCR[f"{inst}|{sig}|{mode}|{pn}|vs_always_and_sc"] = incremental_alpha(y, [base, scb], a, b)

# placebo: circularly shifted signal (same persistence, same time-in-market), validation, primary config
log("  placebo: circular shifts of the VIX/VIX3M regime signal")
I_m = instrument("SYN_MKT")
sig0 = SIG["ts_vix_vix3m_lt1"]
live_idx = sig0.dropna().index
live_idx = live_idx[live_idx >= "2011-01-04"]
s_vals = sig0.loc[live_idx].values
a_v, b_v = PERIODS["validation_2018_2026"]
act = summarize(STRATS[PRIMARY], a_v, b_v, alpha=False)["sharpe_net"]
act_d = summarize(STRATS[PRIMARY], *PERIODS["design_2011_2017"], alpha=False)["sharpe_net"]
plc, plc_d = [], []
for k in range(400):
    sh = int(RNG.integers(126, len(s_vals) - 126))
    dsh = pd.Series(np.roll(s_vals, sh), index=live_idx)
    df = run_strategy(I_m, dsh, "open1")
    plc.append(summarize(df, a_v, b_v, alpha=False)["sharpe_net"])
    plc_d.append(summarize(df, *PERIODS["design_2011_2017"], alpha=False)["sharpe_net"])
plc, plc_d = np.array(plc), np.array(plc_d)
PLACEBO = {"actual_val_sharpe_net": act, "placebo_val_mean": float(plc.mean()), "placebo_val_p95": float(np.quantile(plc, 0.95)),
           "p_value_val": float((plc >= act).mean()), "actual_design_sharpe_net": act_d,
           "placebo_design_mean": float(plc_d.mean()), "p_value_design": float((plc_d >= act_d).mean()), "n": len(plc)}
log(f"  placebo val: actual {act:.2f} vs placebo mean {plc.mean():.2f} p95 {np.quantile(plc, .95):.2f} p={PLACEBO['p_value_val']:.3f}")

# eve-of-crash diagnostics: ratio at the close before the worst short-vol days
worst = {}
for nm, ser in [("SYN_MKT_always", -(R["VIXY"])), ("SYN_FUT_always", -R_ST)]:
    x = ser.loc["2007-04-01":].dropna().sort_values().head(12)
    rows = []
    for d in x.index:
        i = NYSE.get_loc(d)
        prev = NYSE[i - 1]
        rows.append({"date": str(d.date()), "ret": float(x[d]), "vix_vix3m_prev_close": float(ratio.get(prev, np.nan)),
                     "vix9d_vix_prev_close": float(ratio9.get(prev, np.nan)), "sc_roll_prev": float(SC.get(prev, np.nan)),
                     "primary_exposure_overnight": float(SIG["ts_vix_vix3m_lt1"].get(NYSE[i - 2], np.nan)),
                     "primary_exposure_intraday": float(SIG["ts_vix_vix3m_lt1"].get(prev, np.nan))})
    worst[nm] = rows

# threshold sensitivity (descriptive only; NOT used for selection)
thr_curve = []
for th in [0.85, 0.90, 0.95, 0.975, 1.0, 1.025, 1.05, 1.10]:
    dth = (ratio < th).astype(float).where(ratio.notna())
    N_VARIANTS += 2  # descriptive sweep, counted anyway (2 instruments)
    for inst, mode in [("SYN_MKT", "open1"), ("SYN_FUT", "close1")]:
        df = run_strategy(inst, dth, mode)
        rr = {"threshold": th, "inst": inst}
        for pn in ["design_2011_2017", "validation_2018_2026"]:
            s_ = summarize(df, *PERIODS[pn], alpha=False)
            rr[pn] = {"sharpe_net": s_["sharpe_net"], "worst_day": s_["tail_net"]["worst_day"],
                      "max_dd": s_["tail_net"]["max_dd"], "time_in_market": s_["time_in_market"]}
        thr_curve.append(rr)

# profit share in first 3 trading days of the month and in VX-expiry week (lesson from rounds 1-2)
def calendar_share(x):
    x = x.dropna()
    tdm = x.groupby([x.index.year, x.index.month]).cumcount()
    first3 = x[tdm.values < 3].sum() / x.sum() if x.sum() != 0 else np.nan
    return {"share_profit_first3_tdays": float(first3), "share_days_first3": float((tdm.values < 3).mean())}


CAL = {k: calendar_share(STRATS[k]["net"].loc["2011":]) for k in [PRIMARY, "SYN_MKT|always|open1"]}

# annual returns table, primary vs always
yr = pd.DataFrame({"primary_net": STRATS[PRIMARY]["net"], "always_net": STRATS["SYN_MKT|always|open1"]["net"],
                   "SYN_FUT_timed_net": STRATS["SYN_FUT|ts_vix_vix3m_lt1|close1"]["net"],
                   "SYN_FUT_always_net": STRATS["SYN_FUT|always|close1"]["net"]})
ANNUAL = (np.expm1(np.log1p(yr).groupby(yr.index.year).sum(min_count=1))).round(4)
ANNUAL = {str(k): v for k, v in ANNUAL.to_dict(orient="index").items()}

# tracking check: SVXY beta on VIXY before / after the leverage change; SYN_MKT vs SVXY on Feb 5-6 2018
track = {}
for a, b in [("2011-10-05", "2018-02-02"), ("2018-03-01", "2026-12-31")]:
    m = hac_reg(R["SVXY"].loc[a:b], R[["VIXY"]].loc[a:b])
    track[f"{a}..{b}"] = {"beta_SVXY_on_VIXY": float(m.params["VIXY"]), "r2": float(m.rsquared)}
feb18 = {"VIXY_4pm_0205": float(R["VIXY"].get(pd.Timestamp("2018-02-05"))),
         "STindex_415pm_0205": float(R_ST.get(pd.Timestamp("2018-02-05"))),
         "SVXY_0205": float(R["SVXY"].get(pd.Timestamp("2018-02-05"))),
         "SVXY_0206": float(R["SVXY"].get(pd.Timestamp("2018-02-06"))),
         "SYN_MKT_0205_0206_cum": float((1 - R["VIXY"].loc["2018-02-05":"2018-02-06"]).prod() - 1),
         "SYN_FUT_0205_0206_cum": float((1 - R_ST.loc["2018-02-05":"2018-02-06"]).prod() - 1),
         "SVXY_0205_0206_cum": float((1 + R["SVXY"].loc["2018-02-05":"2018-02-06"]).prod() - 1),
         "ratio_close_0202": float(ratio.get(pd.Timestamp("2018-02-02"))),
         "ratio9_close_0201": float(ratio9.get(pd.Timestamp("2018-02-01")))}
log(f"  Feb-2018: {feb18}")

# VIX-ETP return predictability: slope vs level (regression, the 'beyond level' test for the vol trade)
REG_VOL = {}
y_next = -(R["VIXY"] - RF)  # short-VIXY excess return
xs = pd.DataFrame({"slope": np.log(ratio), "level": np.log(V["VIX"]), "slope9": np.log(ratio9),
                   "vvix": np.log(V["VVIX"])})
for h in [1, 5, 21]:
    # forward h-day short-VIXY return from the next open (avoids 4:00-4:15 overlap): open t+1 -> close t+h
    lp = np.log1p(y_next.fillna(0.0)).where(R["VIXY"].notna())
    fwd = lp.rolling(h).sum().shift(-h) - np.log1p(-RON["VIXY"].fillna(0)).shift(-1)
    for pn in ["design_2011_2017", "validation_2018_2026"]:
        a, b = PERIODS[pn]
        for spec in [["slope"], ["slope", "level"], ["slope9", "level"], ["level"], ["slope", "level", "vvix"]]:
            m = hac_reg(fwd.loc[a:b], xs[spec].loc[a:b], lags=max(h, 5))
            if m is None:
                continue
            N_VARIANTS += 1 if pn == "validation_2018_2026" else 0
            REG_VOL[f"h{h}|{pn}|{'+'.join(spec)}"] = {c: [round(float(m.params[c]), 5), round(float(m.tvalues[c]), 2)]
                                                     for c in spec} | {"r2": float(m.rsquared), "n": int(m.nobs)}

# ============================================================================= PART 2: SPY / QQQ VRP timing
log("PART 2: SPY/QQQ timing by the term-structure slope")
P2 = {"regressions": {}, "strategies": {}}
lvl = np.log(V["VIX"])
preds = {"slope": np.log(ratio), "slope9": np.log(ratio9)}
P2_PERIODS = {"presample_2006_2010": ("2006-07-17", "2010-12-31"), "design_2011_2017": PERIODS["design_2011_2017"],
              "validation_2018_2026": PERIODS["validation_2018_2026"], "full_2006_2026": ("2006-07-17", "2026-12-31"),
              "recent_2015_2026": PERIODS["recent_2015_2026"], "full_2011_2026": PERIODS["full_2011_2026"]}
for asset in ["SPY", "QQQ"]:
    lr = np.log1p(R[asset] - RF)
    lon = np.log1p(RON[asset])
    for h in [1, 5, 10, 21]:
        fwd = lr.rolling(h).sum().shift(-h) - lon.shift(-1)   # open t+1 -> close t+h, excess (approx)
        for pname, pser in preds.items():
            for pn, (a, b) in P2_PERIODS.items():
                if pname == "slope9" and pn == "presample_2006_2010":
                    continue
                for ctrl in [False, True]:
                    X = pd.concat([pser.rename(pname)] + ([lvl.rename("level")] if ctrl else []), axis=1).loc[a:b]
                    m = hac_reg(fwd.loc[a:b], X, lags=max(h, 5))
                    if m is None:
                        continue
                    N_VARIANTS += 1 if pn == "validation_2018_2026" else 0
                    P2["regressions"][f"{asset}|h{h}|{pname}|{'ctrl_level' if ctrl else 'alone'}|{pn}"] = {
                        "b": float(m.params[pname]), "t": float(m.tvalues[pname]), "r2": float(m.rsquared),
                        "b_level": float(m.params["level"]) if ctrl else None,
                        "t_level": float(m.tvalues["level"]) if ctrl else None, "n": int(m.nobs)}
    # expanding-window OOS R2 (h=21, slope + level; refit monthly, h-day gap), validation
    h = 21
    fwd = lr.rolling(h).sum().shift(-h) - lon.shift(-1)
    X = pd.concat([preds["slope"].rename("slope"), lvl.rename("level")], axis=1)
    dfo = pd.concat([fwd.rename("y"), X], axis=1).dropna()
    fc, fm = pd.Series(np.nan, index=dfo.index), pd.Series(np.nan, index=dfo.index)
    idx = dfo.index
    for i0 in range(np.searchsorted(idx, pd.Timestamp("2011-01-03")), len(idx), 21):
        tr = dfo.iloc[: max(i0 - h, 0)]
        if len(tr) < 500:
            continue
        mm = sm.OLS(tr["y"], sm.add_constant(tr[["slope", "level"]])).fit()
        blk = dfo.iloc[i0:i0 + 21]
        fc.iloc[i0:i0 + 21] = mm.predict(sm.add_constant(blk[["slope", "level"]], has_constant="add")).values
        fm.iloc[i0:i0 + 21] = tr["y"].mean()
    for pn in ["design_2011_2017", "validation_2018_2026"]:
        a, b = PERIODS[pn]
        yy, f1, f0 = dfo["y"].loc[a:b], fc.loc[a:b], fm.loc[a:b]
        ok = f1.notna() & f0.notna()
        P2["regressions"][f"{asset}|h21|oos_r2_slope_level_vs_hist_mean|{pn}"] = float(
            1 - ((yy[ok] - f1[ok]) ** 2).sum() / ((yy[ok] - f0[ok]) ** 2).sum())

    # strategies: long asset when contango (risk-on) / when backwardation (buy fear); next-open execution
    a_r = R[asset] - RF
    a_on, a_id = RON[asset] - RF, RID[asset]
    inst_eq = dict(live=R[asset].notna(), a_r=a_r, a_on=a_on, a_id=a_id, reb=pd.Series(0.0, index=NYSE), cost=C_IDX,
                   borrow=False, modes=["open1"])
    # vol-managed baseline (Moreira-Muir): w = median_past(VIX^2) / VIX^2, capped at 2, past-only
    v2 = VF["VIX"].dropna() ** 2
    w_vm = (v2.expanding(252).median() / v2).clip(upper=2.0).reindex(NYSE).ffill(limit=3)
    eq_strats = {"buy_hold": pd.Series(1.0, index=NYSE), "long_if_contango": SIG["ts_vix_vix3m_lt1"],
                 "long_if_backwardation": 1 - SIG["ts_vix_vix3m_lt1"], "long_if_vix9d_lt_vix": SIG["ts_vix9d_vix_lt1"],
                 "vol_managed_1overVIX2": w_vm}
    out_eq = {}
    sdfs = {}
    for nm, dd in eq_strats.items():
        df = run_strategy(inst_eq, dd, "open1")
        sdfs[nm] = df
        if nm not in ("buy_hold",):
            N_VARIANTS += 1
        out_eq[nm] = {pn: summarize(df, *P2_PERIODS[pn]) for pn in ["presample_2006_2010", "design_2011_2017",
                                                                     "validation_2018_2026", "full_2006_2026",
                                                                     "recent_2015_2026", "full_2011_2026"]}
    for nm in ["long_if_contango", "long_if_backwardation", "long_if_vix9d_lt_vix"]:
        for pn in ["design_2011_2017", "validation_2018_2026"]:
            out_eq[nm][pn]["incr_alpha_vs_buyhold_and_volmanaged"] = incremental_alpha(
                sdfs[nm]["net"], [sdfs["buy_hold"]["net"].rename("bh"), sdfs["vol_managed_1overVIX2"]["net"].rename("vm")],
                *PERIODS[pn])
    P2["strategies"][asset] = out_eq
    if asset == "SPY":
        SPY_STRATS = sdfs

# ============================================================================= PART 3: maturity-space propagator
log("PART 3: maturity-space propagator and entropy production")
P3 = {}
dl = np.log(V[["VIX9D", "VIX", "VIX3M"]]).diff()
dl = dl.where(V[["VIX9D", "VIX", "VIX3M"]].notna())
cm_cols = ["CM30", "CM60", "CM90", "CM150"]
Xf = CMR[cm_cols]


def ep_block(X, a, b):
    Z = X.loc[a:b].dropna().values
    if len(Z) < 200:
        return None
    e = diagrams.gaussian_entropy_production(Z, lag=1, crossfit=True)
    e["SR_anti_bound_daily"] = float(np.sqrt(max(e["anti_fro2_xfit"], 0.0)))
    e["SR_anti_bound_ann"] = float(np.sqrt(max(e["anti_fro2_xfit"], 0.0)) * np.sqrt(252))
    # whitened lag matrix K and its antisymmetric part on the whole block (for direction of circulation)
    Zc = Z - Z.mean(0)
    C0 = Zc.T @ Zc / len(Zc)
    w, Vv = np.linalg.eigh(C0)
    Wh = Vv @ np.diag(w ** -0.5) @ Vv.T
    Zw = Zc @ Wh
    K = Zw[1:].T @ Zw[:-1] / (len(Zw) - 1)
    e["K"] = np.round(K, 4).tolist()
    e["A"] = np.round(0.5 * (K - K.T), 4).tolist()
    # vol-scaled version (GARCH-free: divide each series by its trailing 63d std, past-only)
    Xs = X.loc[:b] / X.loc[:b].rolling(63, min_periods=40).std().shift(1)
    Zs = Xs.loc[a:b].replace([np.inf, -np.inf], np.nan).dropna().values
    if len(Zs) > 200:
        es = diagrams.gaussian_entropy_production(Zs, lag=1, crossfit=True)
        e["volscaled_anti_fro2_xfit"] = es["anti_fro2_xfit"]
        e["volscaled_SR_anti_bound_ann"] = float(np.sqrt(max(es["anti_fro2_xfit"], 0)) * np.sqrt(252))
    return e


for nm, X in [("index_VIX9D_VIX_VIX3M", dl), ("futures_CM30_60_90_150", Xf),
              ("index_plus_futures", pd.concat([dl, Xf[["CM30", "CM90"]]], axis=1))]:
    P3[nm] = {}
    for pn, (a, b) in PERIODS.items():
        if nm != "futures_CM30_60_90_150" and pn == "presample_2007_2010":
            continue
        P3[nm][pn] = ep_block(X, a, b)
# by-year EP (crossfit) for indices and futures
ep_year = {}
for yv in range(2008, 2027):
    a, b = f"{yv}-01-01", f"{yv}-12-31"
    row = {}
    for nm, X in [("index", dl), ("futures", Xf)]:
        Z = X.loc[a:b].dropna().values
        if len(Z) > 150:
            e = diagrams.gaussian_entropy_production(Z, lag=1, crossfit=True)
            row[nm + "_anti_fro2_xfit"] = e["anti_fro2_xfit"]
            row[nm + "_sym_fro2_xfit"] = e["sym_fro2_xfit"]
    ep_year[yv] = row
P3["ep_by_year"] = ep_year

# VAR(1) coefficient table for index changes (which maturity leads?), design and validation
var_tab = {}
for pn in ["design_2011_2017", "validation_2018_2026"]:
    a, b = PERIODS[pn]
    for tgt in dl.columns:
        m = hac_reg(dl[tgt].shift(-1).loc[a:b], dl.loc[a:b].add_suffix("_lag"))
        var_tab[f"{pn}|d{tgt}(t+1)"] = {c: [round(float(m.params[c]), 4), round(float(m.tvalues[c]), 2)]
                                        for c in m.params.index if c != "const"}
P3["var1_index_changes"] = var_tab

# realized lead-lag across tradable CM futures maturities (beta-neutral cross-sectional book), skip 0 / 1
P3["cm_propagator_strategy"] = {}
X6 = CMR[["CM30", "CM60", "CM90", "CM120", "CM150", "CM180"]].loc["2007-04-01":].dropna()
P3["futures_CM30_to_CM180_6"] = {pn: ep_block(X6, *PERIODS[pn]) for pn in ["presample_2007_2010", "design_2011_2017",
                                                                            "validation_2018_2026"]}
for part in ["full", "anti"]:
    fc = diagrams.rolling_propagator_forecast(X6, window=756, refit=21, lam=1.0, part=part, min_obs=500)
    W = core.cs_linear_weights(fc, min_assets=3)
    for skip in [0, 1]:
        N_VARIANTS += 1
        pr = core.portfolio_returns(W, X6, skip=skip)
        res = {}
        for pn in ["presample_2007_2010", "design_2011_2017", "validation_2018_2026", "recent_2015_2026", "full_2011_2026"]:
            x = pr.loc[PERIODS[pn][0]:PERIODS[pn][1]]
            if len(x) > 100:
                d_ = core.perf(x, "d", W=W, R=X6, alpha=False)
                res[pn] = {k: d_[k] for k in ["sharpe", "t_nw", "mean_ann", "turnover_per_period", "breakeven_bps", "max_dd"]}
        P3["cm_propagator_strategy"][f"{part}|skip{skip}"] = res

# do index term-structure shocks predict the NEXT tradable VIXY return (open t+1 -> open t+2)?
yv_oo = (np.log1p(RID["VIXY"]) + np.log1p(RON["VIXY"]).shift(-1)).shift(-1)  # realised over (open t+1, open t+2]
Xp = pd.concat([dl.add_prefix("d_"), np.log1p(R_ST).rename("r_ST"), np.log1p(R["VIXY"]).rename("r_VIXY")], axis=1)
pred_tab = {}
for pn in ["design_2011_2017", "validation_2018_2026"]:
    a, b = PERIODS[pn]
    m = hac_reg(yv_oo.loc[a:b], Xp.loc[a:b])
    pred_tab[pn] = {c: [round(float(m.params[c]), 4), round(float(m.tvalues[c]), 2)] for c in m.params.index} | {
        "r2": float(m.rsquared), "n": int(m.nobs)}
    N_VARIANTS += 1
# OOS: design-fit coefficients applied to validation -> timing book on VIXY around its rolling mean forecast
a, b = PERIODS["design_2011_2017"]
dfp = pd.concat([yv_oo.rename("y"), Xp], axis=1).dropna()
mm = sm.OLS(dfp.loc[a:b, "y"], sm.add_constant(dfp.loc[a:b].drop(columns="y"))).fit()
fval = pd.Series(mm.predict(sm.add_constant(dfp.drop(columns="y"), has_constant="add")), index=dfp.index)
a2, b2 = PERIODS["validation_2018_2026"]
yy, ff_ = dfp.loc[a2:b2, "y"], fval.loc[a2:b2]
ic = float(np.corrcoef(yy, ff_)[0, 1])
oos_r2_zero = float(1 - ((yy - ff_) ** 2).sum() / (yy ** 2).sum())
# demeaned timing book: position = sign(f - design mean f) in VIXY, held open->open, 4 bp per switch
pos = np.sign(ff_ - fval.loc[a:b].mean())
bk = pos * (np.expm1(yy)) - C_ETP * pos.diff().abs().fillna(0)
pred_tab["oos_validation"] = {"ic": ic, "oos_r2_vs_zero": oos_r2_zero, "timing_book_sharpe_net": float(bk.mean() / bk.std() * np.sqrt(252)),
                              "timing_book_t": core.nw_tstat(bk), "corr_book_with_VIXY": float(np.corrcoef(bk, np.expm1(yy))[0, 1])}
P3["index_shock_predicts_next_VIXY_open_to_open"] = pred_tab

# ============================================================================= PART 4: forced-flow coupling 4:00 -> 4:15pm
log("PART 4: VIX-ETP rebalancing flow (4:00pm ETP close vs 4:15pm futures settlement)")
P4 = {}
g = (np.log1p(R_ST) - np.log1p(R["VIXY"])).rename("g")     # = u_t - u_{t-1} + tracking noise
rv = np.log1p(R["VIXY"]).rename("r_t")
Xg = pd.concat([rv, rv.shift(1).rename("r_tm1")], axis=1)
excl = ~g.index.isin(pd.to_datetime(["2018-02-05", "2018-02-06"]))
# break detection: the |g| level falls ~3x in late 2020 (VX daily settlement aligned with the 4pm ETP close)
ag = (g.abs() / R["VIXY"].abs().rolling(63, min_periods=40).median()).dropna()   # vol-normalised |gap|
brk = max(((d0, ag.loc[d0 - pd.Timedelta(days=365):d0].median() / ag.loc[d0:d0 + pd.Timedelta(days=365)].median())
           for d0 in pd.date_range("2012-01-01", "2025-12-01", freq="7D")), key=lambda z: z[1])
P4["settlement_gap_break"] = {"date": str(brk[0].date()), "ratio_median_norm_abs_gap_before_after": float(brk[1]),
                              "median_norm_gap_before": float(ag.loc[:brk[0]].median()),
                              "median_norm_gap_after": float(ag.loc[brk[0]:].median())}
log(f"  4:00/4:15 gap break detected at {brk[0].date()} (median |g| ratio {brk[1]:.2f})")
BRK = brk[0]
for pn, (a, b) in [("2011_2018feb_high_inverse_AUM", ("2011-01-04", "2018-02-26")),
                   ("2018mar_to_break_delevered", ("2018-03-01", str((BRK - pd.Timedelta(days=1)).date()))),
                   ("after_break_uninformative", (str(BRK.date()), "2026-12-31"))]:
    N_VARIANTS += 1
    for ex in [False, True]:
        gg = g[excl] if ex else g
        m = hac_reg(gg.loc[a:b], Xg.loc[a:b])
        P4[f"{pn}|{'ex_feb5_6_2018' if ex else 'all'}"] = {
            "b_r_t": float(m.params["r_t"]), "t_r_t": float(m.tvalues["r_t"]), "b_r_tm1": float(m.params["r_tm1"]),
            "t_r_tm1": float(m.tvalues["r_tm1"]), "r2": float(m.rsquared), "sd_g_daily": float(gg.loc[a:b].std()), "n": int(m.nobs)}
g_year = {}
for yv in range(2011, 2027):
    a, b = f"{yv}-01-01", f"{yv}-12-31"
    gg = g[excl].loc[a:b]
    m = hac_reg(gg, Xg.loc[a:b])
    if m is not None:
        g_year[yv] = {"b_r_t": round(float(m.params["r_t"]), 4), "t": round(float(m.tvalues["r_t"]), 2),
                      "sd_g": round(float(gg.std()), 5)}
P4["by_year_ex_feb2018"] = g_year
# next-day reversal of the 4:00-4:15 move?  r_ST(t+1) on g_t and r_VIXY_t
m = hac_reg(np.log1p(R_ST).shift(-1).loc["2011":"2026"], pd.concat([g.rename("g_t"), rv], axis=1).loc["2011":"2026"])
P4["next_day_STindex_on_g_and_r"] = {c: [round(float(m.params[c]), 4), round(float(m.tvalues[c]), 2)] for c in m.params.index}

# ============================================================================= figures
log("figures")
fig, ax = plt.subplots(2, 2, figsize=(14, 9))
for k, lab in [("SYN_MKT|always|open1", "short VIXY (4pm), always"), (PRIMARY, "short VIXY, VIX/VIX3M<1 (next open)"),
               ("SYN_FUT|always|close1", "-1x VX futures index (4:15), always"),
               ("SYN_FUT|ts_vix_vix3m_lt1|close1", "-1x VX fut. index, VIX/VIX3M<1 (next settle)"),
               ("SVXY|ts_vix_vix3m_lt1|open1", "SVXY actual, VIX/VIX3M<1")]:
    x = STRATS[k]["net"].loc["2011":].fillna(0)
    ax[0, 0].plot(np.log1p(x.clip(lower=-0.99)).cumsum(), label=lab, lw=1)
ax[0, 0].axvline(pd.Timestamp("2018-02-05"), color="k", ls=":", lw=0.8)
ax[0, 0].axvline(pd.Timestamp("2018-01-01"), color="grey", ls="--", lw=0.8)
ax[0, 0].set_title("Short-vol, net cumulative log excess return (design | validation)")
ax[0, 0].legend(fontsize=7)
tc = pd.DataFrame([{"th": r_["threshold"], "inst": r_["inst"], "val_sr": r_["validation_2018_2026"]["sharpe_net"],
                    "des_sr": r_["design_2011_2017"]["sharpe_net"], "val_worst": r_["validation_2018_2026"]["worst_day"]}
                   for r_ in thr_curve])
for inst in ["SYN_MKT", "SYN_FUT"]:
    q = tc[tc.inst == inst]
    ax[0, 1].plot(q.th, q.des_sr, "o--", label=f"{inst} design")
    ax[0, 1].plot(q.th, q.val_sr, "o-", label=f"{inst} validation")
ax[0, 1].axvline(1.0, color="k", lw=0.5)
ax[0, 1].set_xlabel("hold short-vol if VIX/VIX3M < threshold")
ax[0, 1].set_ylabel("net Sharpe")
ax[0, 1].set_title("Threshold sensitivity (descriptive)")
ax[0, 1].legend(fontsize=7)
ey = pd.DataFrame(ep_year).T
ax[1, 0].plot(ey.index, ey.get("index_anti_fro2_xfit"), "o-", label="index ||A||^2 (VIX9D,VIX,VIX3M)")
ax[1, 0].plot(ey.index, ey.get("futures_anti_fro2_xfit"), "s-", label="futures ||A||^2 (CM30..CM150)")
ax[1, 0].plot(ey.index, ey.get("index_sym_fro2_xfit"), "o:", label="index ||S||^2", alpha=0.6)
ax[1, 0].axhline(0, color="k", lw=0.5)
ax[1, 0].set_yscale("symlog", linthresh=1e-3)
ax[1, 0].set_title("Maturity-space irreversibility by year (cross-fitted)")
ax[1, 0].legend(fontsize=7)
gy = pd.DataFrame(g_year).T
ax[1, 1].bar(gy.index, gy["b_r_t"], color=["C3" if y_ < 2018 else "C0" for y_ in gy.index])
ax[1, 1].set_title("4:00->4:15pm continuation: b in g_t = a + b r_VIXY,t + c r_VIXY,t-1")
ax[1, 1].axhline(0, color="k", lw=0.5)
plt.tight_layout()
plt.savefig(private_figure(f"fig_{EXP.split('_')[0]}_overview.png"), dpi=120)  # withdrawn from results/ (data-terms audit)
plt.close()

# ============================================================================= save
def slim(d):
    return d


RESULT = {
    "experiment": EXP,
    "data_bug": ("y3_daily_ret and y3_daily_ret_on are NaN on the first trading day after every weekend/holiday for "
                 "non-crypto tickers (panel index includes crypto weekend rows); ~17-20% of equity days incl. the crash "
                 "Mondays are missing. All returns here are recomputed per ticker from y3_daily_adjclose/open/close."),
    "settings": {"C_ETP": C_ETP, "C_FUT": C_FUT, "C_IDX": C_IDX, "borrow": BORROW, "primary_borrow": PRIMARY_BORROW,
                 "periods": PERIODS, "primary": PRIMARY, "signals": SIGNALS},
    "replication": {"corr_ST_index_vs_VIXY_daily": float(R_ST.corr(R["VIXY"])), "feb2018": feb18, "svxy_tracking": track},
    "part1_shortvol": P1, "part1_borrow_sensitivity": borrow_sens, "part1_breakeven_borrow_ann": be_borrow,
    "part1_incremental_alpha": INCR, "part1_placebo_circular_shift": PLACEBO, "part1_worst_days_eve": worst,
    "part1_threshold_curve": thr_curve, "part1_calendar_share": CAL, "part1_annual": ANNUAL,
    "part1_vol_return_predictability": REG_VOL,
    "part2_spy_qqq": P2, "part3_maturity_propagator": P3, "part4_flow_coupling": P4,
    "settlement_change_note": ("VX daily settlement time moved to 3:00pm CT (= 4:00pm ET, the ETP close) in late Oct 2020 "
                               "(CFE rule filing SR-CFE-2020-028, certified 2020-10-07); before that it was 3:15pm CT."),
    "headline": {
        "primary": PRIMARY,
        "primary_val_net_sharpe": P1[PRIMARY]["validation_2018_2026"]["sharpe_net"],
        "primary_val_t": P1[PRIMARY]["validation_2018_2026"]["t_net"],
        "primary_val_cagr": P1[PRIMARY]["validation_2018_2026"]["cagr_net"],
        "primary_val_maxdd": P1[PRIMARY]["validation_2018_2026"]["tail_net"]["max_dd"],
        "always_short_val_net_sharpe": P1["SYN_MKT|always|open1"]["validation_2018_2026"]["sharpe_net"],
        "always_short_val_cagr": P1["SYN_MKT|always|open1"]["validation_2018_2026"]["cagr_net"],
        "incr_alpha_t_vs_always_val": INCR[f"{PRIMARY}|validation_2018_2026|vs_always"]["alpha_t"],
        "placebo_p_val": PLACEBO["p_value_val"],
        "sc_rule_val_net_sharpe": P1["SYN_MKT|sc_basis_gt010|open1"]["validation_2018_2026"]["sharpe_net"]},
    "n_variants_tried": N_VARIANTS, "log": LOG, "runtime_s": time.time() - T0}
keep = [PRIMARY, "SYN_MKT|always|open1", "SYN_MKT|ts_vix9d_vix_lt1|open1", "SYN_MKT|sc_basis_gt010|open1",
        "SYN_FUT|always|close1", "SYN_FUT|ts_vix_vix3m_lt1|close1", "SYN_FUT|ts_vix_vix3m_lt1|open1",
        "SVXY|always|open1", "SVXY|ts_vix_vix3m_lt1|open1", "SVIX|always|open1"]
csv = pd.DataFrame({k: STRATS[k]["net"] for k in keep})
csv["R_ST_index_ER"] = R_ST
csv["VIX_VIX3M"] = ratio
f_csv = private_path(f"{EXP}_returns_d.csv")   # daily series incl. VIX/VIX3M: private copy only, not published
csv.loc["2007-03-26":].to_csv(f_csv, float_format="%.6g")
RESULT["daily_return_series"] = f"{rel(f_csv)} (private, not published: daily series from Cboe and Yahoo data)"
core.save_json(RESULT, EXP)
log(f"saved results/{EXP}.json  n_variants={N_VARIANTS}")
