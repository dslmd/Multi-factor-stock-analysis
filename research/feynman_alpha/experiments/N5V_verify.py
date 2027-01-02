"""N5V_verify: adversarial verification of N5 (VIX term-structure filter on short VIX ETPs).

Independent re-implementation (does NOT import N5_lib):
  * returns recomputed per ticker on its own trading days from y3_daily_{adjclose,open,close};
  * CBOE VIX / VIX3M / VIX9D closes read directly from data/raw/cboe_indices (4:15pm ET), checked against Yahoo;
  * an EXACT short-ETP account: -1x short of VIXY re-hedged at each 4pm close, decision taken at the 4:15pm index
    close of day t, switch executed at the next open (no implicit re-hedge at the open, unlike N5's compounding),
    costs on every share traded, borrow on the overnight short at calendar-day accrual, short rebate at rf;
  * stress (costs x2, switch-day spread, borrow, no rebate, fill timing, signal source, VXX instead of VIXY),
    episode dependence, placebos (circular shift, lagged signal, reversed signal), lower-order baselines
    (always short, VIX<20 level rule, VRP>0 rule), paired stationary bootstrap, capacity.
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
import core  # noqa: E402
from data_terms import private_figure  # noqa: E402

warnings.filterwarnings("ignore")
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXP = "N5V_verify"
T0 = time.time()
RNG = np.random.default_rng(20261230)
N_VARIANTS = 0
PER = {"design_2011_2017": ("2011-01-01", "2017-12-31"), "validation_2018_2026": ("2018-01-01", "2026-12-31"),
       "recent_2015_2026": ("2015-01-01", "2026-12-31"), "full_2011_2026": ("2011-01-01", "2026-12-31")}
VA, VB = PER["validation_2018_2026"]
LOG = []


def log(m):
    s = f"[{time.time() - T0:6.1f}s] {m}"
    print(s, flush=True)
    LOG.append(s)


# ============================================================================ data (independent)
TK = ["SPY", "VIXY", "VXX", "SVXY", "SVIX"]
A = core.load("y3_daily_adjclose")[TK]
CL = core.load("y3_daily_close")[TK]
OP = core.load("y3_daily_open")[TK]
VO = core.load("y3_daily_volume")[TK]
YC = core.load("y3_daily_close")[["^VIX", "^VIX3M", "^VIX9D", "^IRX"]]

NYSE = A["SPY"].dropna().index
NYSE = NYSE[NYSE >= "2010-06-01"]


def own(t):
    a = A[t].dropna()
    a = a[a > 0]
    f = a / CL[t].reindex(a.index)
    ao = OP[t].reindex(a.index) * f
    r = a.pct_change()
    on = ao / a.shift(1) - 1
    idr = a / ao - 1
    ok = (ao > 0) & on.notna()
    on = on.where(ok, r)
    idr = idr.where(ok, 0.0)
    return r.reindex(NYSE), on.reindex(NYSE), idr.reindex(NYSE)


RET = {t: own(t) for t in TK}


def cboe(nm):
    v = core.cboe_csv(nm)  # data/raw/cboe_indices, cut at core.CBOE_ROUND3_END
    v.index = pd.to_datetime(v["DATE"], format="%m/%d/%Y")
    s = pd.to_numeric(v["CLOSE"], errors="coerce")
    return s[s > 0].sort_index()


CB = pd.DataFrame({"VIX": cboe("VIX"), "VIX3M": cboe("VIX3M"), "VIX9D": cboe("VIX9D")})
CBn = CB.reindex(NYSE).ffill(limit=3)
YH = YC.rename(columns={"^VIX": "VIX", "^VIX3M": "VIX3M", "^VIX9D": "VIX9D"}).reindex(NYSE)

F = core.factors("d")
RF = F["RF"].reindex(NYSE).combine_first(YC["^IRX"].reindex(NYSE).ffill() / 100 / 252).ffill().fillna(0.0)
CD = pd.Series(np.r_[1, np.diff(NYSE.values).astype("timedelta64[D]").astype(int)], index=NYSE)  # calendar days

# ---------------------------------------------------------------------------- data checks
CHK = {}
both = pd.concat([CB, YH.add_suffix("_y")], axis=1).reindex(NYSE).loc["2011":]
for nm in ["VIX", "VIX3M", "VIX9D"]:
    d = (both[nm] - both[nm + "_y"]).dropna()
    CHK[f"cboe_vs_yahoo_{nm}"] = {"n": int(len(d)), "share_absdiff_gt_0.02": float((d.abs() > 0.02).mean()),
                                  "max_absdiff": float(d.abs().max()), "max_date": str(d.abs().idxmax().date())}
dv = np.log(CBn["VIX"]).diff()
rv = RET["VIXY"][0]
CHK["date_alignment_corr"] = {"dlnVIX_t_vs_rVIXY_t": float(dv.corr(rv)),
                              "dlnVIX_t_vs_rVIXY_t+1": float(dv.corr(rv.shift(-1))),
                              "dlnVIX_t+1_vs_rVIXY_t": float(dv.shift(-1).corr(rv))}
on_v, id_v = RET["VIXY"][1], RET["VIXY"][2]
CHK["last_row_volume_vs_prev20_median"] = {t: float(VO[t].iloc[-1] / VO[t].iloc[-21:-1].median()) for t in ["SPY", "VIXY"]}
log(f"data checks: {CHK}")

# ============================================================================ signals (known after 4:15pm close of t)
ratio = CBn["VIX"] / CBn["VIX3M"]
ratio9 = CBn["VIX9D"] / CBn["VIX"]
ratio_y = YH["VIX"] / YH["VIX3M"]
spy_rv21 = RET["SPY"][0].rolling(21).std() * np.sqrt(252) * 100
SIG = pd.DataFrame(index=NYSE)
SIG["always"] = 1.0
SIG["vix_vix3m_lt1"] = (ratio < 1).astype(float).where(ratio.notna())
SIG["vix9d_vix_lt1"] = (ratio9 < 1).astype(float).where(ratio9.notna())
SIG["vix_vix3m_lt1_yahoo"] = (ratio_y < 1).astype(float).where(ratio_y.notna())
SIG["reverse_vix_vix3m_ge1"] = 1 - SIG["vix_vix3m_lt1"]
SIG["level_vix_lt20"] = (CBn["VIX"] < 20).astype(float).where(CBn["VIX"].notna())      # a-priori practitioner rule
SIG["vrp_vix_gt_rv21"] = (CBn["VIX"] > spy_rv21).astype(float).where(spy_rv21.notna())  # a-priori VRP>0 rule


def sh(a, k):
    out = np.zeros_like(a)
    if k == 0:
        return a.copy()
    out[k:] = a[:-k]
    return out


# ============================================================================ exact account engine
def simulate(sig, tk="VIXY", side="short", mode="open1", c_open=4e-4, c_close=4e-4, fee=0.05, rebate=True,
             start=None, switch_extra=0.0):
    """Daily excess returns of a -1x short (side='short', re-hedged at each 4pm close) or a 1x long ETP position.
    sig: decision at the 4:15pm close of day t. Returns DataFrame labelled by realisation date."""
    r, on, idr = RET[tk]
    live = r.notna() & on.notna()
    if start is not None:
        live &= (NYSE >= pd.Timestamp(start))
    s = sig.reindex(NYSE).where(live).fillna(0.0).values
    if mode == "open1":
        x, z = sh(s, 2), sh(s, 1)
        tgt = z
    elif mode == "open2":
        x, z = sh(s, 3), sh(s, 2)
        tgt = z
    elif mode == "close0":                     # 15-minute look-ahead (4:15 signal, 4:00 fill): reference only
        x = z = sh(s, 1)
        tgt = s
    elif mode == "close1":
        x = z = sh(s, 2)
        tgt = sh(s, 1)
    else:
        raise ValueError(mode)
    lv = live.values
    # positions can only be held on live days
    x, z, tgt = x * lv, z * lv, tgt * lv
    o = on.fillna(0.0).values
    i_ = idr.fillna(0.0).values
    rf = RF.values
    sgn = -1.0 if side == "short" else 1.0
    E_o = 1 + sgn * x * o
    P_o = x * (1 + o)
    same = (z == x)
    P = np.where(same, P_o, z * E_o)
    TO_o = np.where(same, 0.0, np.abs(z * E_o - P_o))
    E_c = E_o + sgn * P * i_
    P_c = P * (1 + i_)
    TO_c = np.abs(tgt * E_c - P_c)
    if side == "short":
        gross = E_c - 1 + (x * rf if rebate else 0.0)
        bor = x * fee * CD.values / 365.0
    else:
        gross = E_c - 1 - x * rf
        bor = np.zeros_like(gross)
    cost = (c_open + switch_extra) * TO_o + c_close * TO_c
    net = gross - cost - bor
    df = pd.DataFrame({"gross": gross, "net": net, "to": TO_o + TO_c, "to_open": TO_o, "x": x, "z": z,
                       "borrow": bor}, index=NYSE)
    return df[lv]


def summ(df, a, b, alpha=True):
    x = df.loc[a:b]
    n, g = x["net"], x["gross"]
    if len(n) < 60:
        return None
    cum = (1 + n).cumprod()
    dd = cum / cum.cummax() - 1
    out = {"start": str(n.index.min().date()), "end": str(n.index.max().date()), "n": int(len(n)),
           "time_in_market": float(x["z"].mean()),
           "sharpe_gross": float(g.mean() / g.std() * np.sqrt(252)), "t_gross": core.nw_tstat(g),
           "sharpe_net": float(n.mean() / n.std() * np.sqrt(252)), "t_net": core.nw_tstat(n),
           "mean_net_ann": float(n.mean() * 252), "vol_ann": float(n.std() * np.sqrt(252)),
           "cagr_net": float(np.exp(np.log1p(n.clip(lower=-0.999)).sum() / (len(n) / 252)) - 1),
           "max_dd": float(dd.min()), "worst_day": float(n.min()), "worst_day_date": str(n.idxmin().date()),
           "skew": float(n.skew()), "kurt_excess": float(n.kurt()),
           "turnover_per_day": float(x["to"].mean()),
           "breakeven_bps": float(g.mean() / x["to"].mean() * 1e4) if x["to"].mean() > 0 else np.nan,
           "breakeven_bps_after_borrow": float((g.mean() - x["borrow"].mean()) / x["to"].mean() * 1e4)
           if x["to"].mean() > 0 else np.nan}
    if alpha:
        fa = core.factor_alpha(n, "d")
        out["ff_alpha_ann"] = fa.get("alpha_ann")
        out["ff_alpha_t"] = fa.get("alpha_t")
        out["beta_mkt"] = (fa.get("betas") or {}).get("MKT")
    return out


def allper(df, alpha=True):
    return {pn: summ(df, a, b, alpha) for pn, (a, b) in PER.items() if summ(df, a, b, False) is not None}


def hac(y, X, lags=None):
    d = pd.concat([y.rename("y"), X], axis=1).dropna()
    lags = lags if lags is not None else int(np.floor(4 * (len(d) / 100) ** (2 / 9)))
    return sm.OLS(d["y"], sm.add_constant(d.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})


FF7 = F[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]]


def incr(y, bases, a, b):
    X = pd.concat([*bases, FF7], axis=1).loc[a:b]
    m = hac(y.loc[a:b], X)
    return {"alpha_ann": float(m.params["const"] * 252), "alpha_t": float(m.tvalues["const"]),
            "betas": {k: round(float(m.params[k]), 3) for k in [bb.name for bb in bases]}, "n": int(m.nobs)}


def psr(n):
    """Probabilistic Sharpe ratio P(SR_true > 0) (Bailey & Lopez de Prado), daily, using skew and kurtosis."""
    n = n.dropna()
    sr = n.mean() / n.std()
    g3, g4 = n.skew(), n.kurt() + 3
    se = np.sqrt((1 - g3 * sr + (g4 - 1) / 4 * sr ** 2) / (len(n) - 1))
    from scipy.stats import norm
    return float(norm.cdf(sr / se))


# ============================================================================ 1. replication of the two claims
log("1. replication")
RES = {"data_checks": CHK}
PRIM = simulate(SIG["vix_vix3m_lt1"])
ALW = simulate(SIG["always"])
VAR9 = simulate(SIG["vix9d_vix_lt1"])
N_VARIANTS += 3
RES["primary"] = allper(PRIM)
RES["always_short"] = allper(ALW)
RES["variant_vix9d"] = allper(VAR9)
RES["primary_psr_validation"] = psr(PRIM["net"].loc[VA:VB])
# N5's (1+e_on*a_on)(1+e_id*a_id) compounding implies a free re-hedge to -1x at the open on held-through days;
# exact buy-and-hold short minus N5 formula = -2*on*id on those days (positive on/id on spike days -> N5 understates losses)
for nm_, df_ in [("primary", PRIM), ("variant_vix9d", VAR9), ("always", ALW)]:
    hold = (df_["x"] * df_["z"]).reindex(NYSE).fillna(0.0)
    RES["data_checks"][f"n5_formula_minus_exact_ann_val_{nm_}"] = float((2 * on_v * id_v * hold).loc[VA:VB].mean() * 252)
# weekly Sharpe (robustness to daily non-normality / autocorrelation) and month-start share of profit
for nm_, df_ in [("primary", PRIM), ("variant_vix9d", VAR9), ("always", ALW)]:
    x_ = df_["net"].loc[VA:VB]
    wk = (1 + x_).resample("W-FRI").prod() - 1
    tdm = x_.groupby([x_.index.year, x_.index.month]).cumcount()
    RES[f"{nm_}_validation_weekly_sharpe"] = float(wk.mean() / wk.std() * np.sqrt(52))
    RES[f"{nm_}_validation_share_profit_first3_tdays"] = float(x_[tdm.values < 3].sum() / x_.sum())
RES["variant_psr_validation"] = psr(VAR9["net"].loc[VA:VB])
# compare with N5's own series
# N5's daily series are kept privately (data/private_results/, not published; DATA_LICENSES.md)
n5 = pd.read_csv(ROOT / "data" / "private_results" / "N5_vix_term_structure_propagator_returns_d.csv", index_col=0,
                 parse_dates=True)
cmpr = {}
for mine, col in [(PRIM, "SYN_MKT|ts_vix_vix3m_lt1|open1"), (ALW, "SYN_MKT|always|open1"),
                  (VAR9, "SYN_MKT|ts_vix9d_vix_lt1|open1")]:
    j = pd.concat([mine["net"], n5[col]], axis=1).dropna().loc["2011":]
    cmpr[col] = {"corr": float(j.corr().iloc[0, 1]), "mean_diff_ann": float((j.iloc[:, 0] - j.iloc[:, 1]).mean() * 252),
                 "max_abs_diff": float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max())}
RES["agreement_with_N5_series"] = cmpr
p = RES["primary"]["validation_2018_2026"]
log(f"  primary val: SRg {p['sharpe_gross']:.3f} SRn {p['sharpe_net']:.3f} t {p['t_net']:.2f} cagr {p['cagr_net']:.3f} "
    f"mdd {p['max_dd']:.3f} worst {p['worst_day']:.3f} {p['worst_day_date']} alpha_t {p['ff_alpha_t']:.2f}")
log(f"  agreement with N5: {cmpr}")

# signal statistics
s0 = SIG["vix_vix3m_lt1"].loc["2011":]
flips = (s0.diff().abs() > 0).astype(int)
spells = (s0 != s0.shift()).cumsum()
spl = s0.groupby(spells).agg(["first", "size"])
RES["signal_stats"] = {"switches_per_year": float(flips.groupby(flips.index.year).sum().mean()),
                       "share_out_spells_le_2days": float((spl[spl["first"] == 0]["size"] <= 2).mean()),
                       "n_out_spells": int((spl["first"] == 0).sum()),
                       "ratio_close_2018_02_02": float(ratio.get(pd.Timestamp("2018-02-02"))),
                       "ratio_close_2024_08_02": float(ratio.get(pd.Timestamp("2024-08-02"))),
                       "ratio_close_2025_04_02": float(ratio.get(pd.Timestamp("2025-04-02")))}
# stale opens on the days a switch is executed at the open
sw_days = PRIM.index[PRIM["to_open"] > 0]
opn, prv = OP["VIXY"].reindex(NYSE), CL["VIXY"].reindex(NYSE).shift(1)
RES["data_checks"]["vixy_open_eq_prev_close_all"] = float((opn == prv).loc["2011":].mean())
RES["data_checks"]["vixy_open_eq_prev_close_on_switch_days"] = float((opn == prv).reindex(sw_days).mean())

# ============================================================================ 2. stress tests (primary and variant)
log("2. stress")
STRESS = {}
cfgs = {
    "base_4bp_b5": {},
    "cost_8bp_x2": dict(c_open=8e-4, c_close=8e-4),
    "cost_4bp_plus_20bp_on_switches": dict(switch_extra=20e-4),
    "cost_8bp_b10_x2_both": dict(c_open=8e-4, c_close=8e-4, fee=0.10),
    "borrow_1pct": dict(fee=0.01), "borrow_10pct": dict(fee=0.10), "borrow_20pct": dict(fee=0.20),
    "no_short_rebate": dict(rebate=False),
    "fill_next_close_1day_lag": dict(mode="close1"),
    "fill_open_t+2_1day_lag": dict(mode="open2"),
    "same_close_15min_lookahead_REFERENCE": dict(mode="close0"),
}
for sname, sigcol in [("primary", "vix_vix3m_lt1"), ("variant_vix9d", "vix9d_vix_lt1"), ("always", "always")]:
    STRESS[sname] = {}
    for cn, kw in cfgs.items():
        df = simulate(SIG[sigcol], **kw)
        N_VARIANTS += 1
        v = summ(df, VA, VB, alpha=False)
        r_ = summ(df, *PER["recent_2015_2026"], alpha=False)
        STRESS[sname][cn] = {"val_sharpe_net": v["sharpe_net"], "val_t": v["t_net"], "val_cagr": v["cagr_net"],
                             "recent_sharpe_net": r_["sharpe_net"]}
# signal from Yahoo closes instead of CBOE
dfy = simulate(SIG["vix_vix3m_lt1_yahoo"])
N_VARIANTS += 1
STRESS["primary"]["signal_from_yahoo_closes"] = {"val_sharpe_net": summ(dfy, VA, VB, False)["sharpe_net"]}
# VXX instead of VIXY (relaunched VXX liquid from 2019-02)
for sname, sigcol in [("primary", "vix_vix3m_lt1"), ("variant_vix9d", "vix9d_vix_lt1"), ("always", "always")]:
    d1 = simulate(SIG[sigcol], tk="VXX", start="2019-02-01")
    d2 = simulate(SIG[sigcol], start="2019-02-01")
    N_VARIANTS += 1
    STRESS[sname]["VXX_vs_VIXY_2019_02_2026"] = {"VXX_sharpe_net": summ(d1, "2019-02-01", VB, False)["sharpe_net"],
                                                "VIXY_sharpe_net": summ(d2, "2019-02-01", VB, False)["sharpe_net"]}
# break-even borrow (annual, charged on the overnight short) after 4 bp costs
z0 = simulate(SIG["vix_vix3m_lt1"], fee=0.0).loc[VA:VB]
STRESS["primary"]["breakeven_borrow_ann"] = float(z0["net"].mean() / (z0["x"] * CD.reindex(z0.index) / 365).mean())
RES["stress"] = STRESS
log(f"  primary stress: { {k: round(v['val_sharpe_net'], 3) for k, v in STRESS['primary'].items() if isinstance(v, dict) and 'val_sharpe_net' in v} }")

# ============================================================================ 3. episode dependence
log("3. episode dependence")
EPIS = {"2018_02_03_volmageddon": ("2018-02-01", "2018-03-31"), "2020_02_04_covid": ("2020-02-15", "2020-04-30"),
        "2022_full_year": ("2022-01-01", "2022-12-31"), "2024_07_09_yen_carry": ("2024-07-15", "2024-09-15"),
        "2025_03_05_tariffs": ("2025-03-15", "2025-05-15")}
DEP = {}
pv, av, v9 = PRIM["net"].loc[VA:VB], ALW["net"].loc[VA:VB], VAR9["net"].loc[VA:VB]


def srr(x):
    return float(x.mean() / x.std() * np.sqrt(252))


for en, (a, b) in EPIS.items():
    m = ~((pv.index >= a) & (pv.index <= b))
    DEP[f"excl_{en}"] = {"primary_sr": srr(pv[m]), "always_sr": srr(av[m]), "variant9d_sr": srr(v9[m]),
                         "primary_minus_always_ann": float((pv[m] - av[m]).mean() * 252),
                         "incr_alpha_t_vs_always": incr(pv[m], [av[m].rename("always")], VA, VB)["alpha_t"],
                         "inside_window_primary_minus_always_cum": float((1 + pv[~m]).prod() / (1 + av[~m]).prod() - 1)}
m_all = np.ones(len(pv), bool)
for en, (a, b) in EPIS.items():
    m_all &= ~((pv.index >= a) & (pv.index <= b))
DEP["excl_all_five_windows"] = {"primary_sr": srr(pv[m_all]), "always_sr": srr(av[m_all]), "variant9d_sr": srr(v9[m_all]),
                                "incr_alpha_t_vs_always": incr(pv[m_all], [av[m_all].rename("always")], VA, VB)["alpha_t"]}
for k in [5, 10, 20]:
    best = pv.sort_values().index[-k:]
    worst = pv.sort_values().index[:k]
    DEP[f"drop_top{k}_best_days_primary_sr"] = srr(pv.drop(best))
    DEP[f"drop_top{k}_worst_days_primary_sr"] = srr(pv.drop(worst))
# where does the timing value (primary - always) come from? days on which the rule is out of the market
out_days = PRIM.loc[VA:VB]
diff = pv - av
DEP["timing_value_decomposition"] = {
    "total_primary_minus_always_ann": float(diff.mean() * 252),
    "from_days_flat_intraday_ann": float(diff[out_days["z"] == 0].sum() / len(diff) * 252),
    "from_days_short_ann": float(diff[out_days["z"] == 1].sum() / len(diff) * 252),
    "top10_days_share_of_total_diff": float(diff.sort_values().iloc[-10:].sum() / diff.sum()),
    "top10_dates": [str(d.date()) for d in diff.sort_values().index[-10:]]}
yrs = pd.DataFrame({"primary": pv, "always": av, "variant9d": v9})
RES["annual_validation"] = {str(k): {c: round(float(v), 4) for c, v in row.items()} for k, row in
                            np.expm1(np.log1p(yrs).groupby(yrs.index.year).sum()).iterrows()}
blocks = {"2018_2020": ("2018-01-01", "2020-12-31"), "2021_2023": ("2021-01-01", "2023-12-31"),
          "2024_2026": ("2024-01-01", "2026-12-31")}
DEP["subperiod_sharpe_net"] = {bn: {"primary": srr(pv.loc[a:b]), "always": srr(av.loc[a:b]), "variant9d": srr(v9.loc[a:b]),
                                    "primary_t": core.nw_tstat(pv.loc[a:b])} for bn, (a, b) in blocks.items()}
RES["episode_dependence"] = DEP
log(f"  {DEP['subperiod_sharpe_net']}")

# ============================================================================ 4. placebos
log("4. placebos")
PL = {}
live_idx = SIG["vix_vix3m_lt1"].dropna().loc["2011-01-03":].index
for nm, col, act_df in [("primary", "vix_vix3m_lt1", PRIM), ("variant_vix9d", "vix9d_vix_lt1", VAR9)]:
    vals = SIG[col].loc[live_idx].values
    act = summ(act_df, VA, VB, False)["sharpe_net"]
    sims = []
    for k in range(500):
        shf = int(RNG.integers(126, len(vals) - 126))
        df = simulate(pd.Series(np.roll(vals, shf), index=live_idx))
        x = df["net"].loc[VA:VB]
        sims.append(srr(x))
    sims = np.array(sims)
    PL[f"{nm}_circular_shift"] = {"actual": act, "placebo_mean": float(sims.mean()), "placebo_p95": float(np.quantile(sims, 0.95)),
                                  "p_value": float((sims >= act).mean()), "n": int(len(sims))}
for lag in [5, 10, 21, 63]:
    df = simulate(SIG["vix_vix3m_lt1"].shift(lag))
    N_VARIANTS += 1
    PL[f"primary_signal_lagged_{lag}d_val_sr"] = summ(df, VA, VB, False)["sharpe_net"]
dfr = simulate(SIG["reverse_vix_vix3m_ge1"])
PL["reverse_rule_short_only_in_backwardation"] = summ(dfr, VA, VB, False)
RES["placebos"] = PL
log(f"  placebo: { {k: (v if not isinstance(v, dict) else {kk: round(vv, 3) for kk, vv in v.items() if isinstance(vv, float)}) for k, v in PL.items() if 'reverse' not in k} }")

# ============================================================================ 5. lower-order baselines and incremental alpha
log("5. baselines / incremental alpha")
LEV = simulate(SIG["level_vix_lt20"])
VRP = simulate(SIG["vrp_vix_gt_rv21"])
N_VARIANTS += 2
BASE = {"level_vix_lt20": allper(LEV, alpha=False), "vrp_vix_gt_rv21": allper(VRP, alpha=False)}
inc = {}
for nm, y in [("primary", PRIM["net"]), ("variant_vix9d", VAR9["net"])]:
    for pn in ["design_2011_2017", "validation_2018_2026", "recent_2015_2026"]:
        a, b = PER[pn]
        inc[f"{nm}|{pn}|vs_always"] = incr(y, [ALW["net"].rename("always")], a, b)
        inc[f"{nm}|{pn}|vs_always_level"] = incr(y, [ALW["net"].rename("always"), LEV["net"].rename("level")], a, b)
        inc[f"{nm}|{pn}|vs_always_vrp"] = incr(y, [ALW["net"].rename("always"), VRP["net"].rename("vrp")], a, b)
        inc[f"{nm}|{pn}|vs_level_only"] = incr(y, [LEV["net"].rename("level")], a, b)
BASE["incremental_alpha"] = inc
RES["baselines"] = BASE
log(f"  level val SR {BASE['level_vix_lt20']['validation_2018_2026']['sharpe_net']:.3f}  vrp val SR "
    f"{BASE['vrp_vix_gt_rv21']['validation_2018_2026']['sharpe_net']:.3f}  primary vs always+level t "
    f"{inc['primary|validation_2018_2026|vs_always_level']['alpha_t']:.2f}")

# ============================================================================ 6. paired stationary bootstrap (validation)
log("6. bootstrap")
M = pd.concat([pv.rename("p"), av.rename("a"), v9.rename("v")], axis=1).dropna().values
nn = len(M)
B, pblk = 2000, 1 / 21.0
srs = np.empty((B, 3))
for bi in range(B):
    idx = np.empty(nn, dtype=np.int64)
    newb = RNG.random(nn) < pblk
    newb[0] = True
    starts = RNG.integers(0, nn, nn)
    cur = 0
    # vectorised construction: block id per position, offset within block
    bid = np.cumsum(newb) - 1
    bstart = starts[np.flatnonzero(newb)]
    pos0 = np.flatnonzero(newb)
    idx = (bstart[bid] + (np.arange(nn) - pos0[bid])) % nn
    X = M[idx]
    srs[bi] = X.mean(0) / X.std(0) * np.sqrt(252)
RES["bootstrap_validation"] = {
    "primary_sr_ci90": [float(np.quantile(srs[:, 0], 0.05)), float(np.quantile(srs[:, 0], 0.95))],
    "primary_p_sr_le_0": float((srs[:, 0] <= 0).mean()),
    "primary_p_sr_lt_0.3": float((srs[:, 0] < 0.3).mean()),
    "always_sr_ci90": [float(np.quantile(srs[:, 1], 0.05)), float(np.quantile(srs[:, 1], 0.95))],
    "primary_minus_always_sr_ci90": [float(np.quantile(srs[:, 0] - srs[:, 1], 0.05)),
                                     float(np.quantile(srs[:, 0] - srs[:, 1], 0.95))],
    "p_primary_le_always": float((srs[:, 0] <= srs[:, 1]).mean()),
    "variant_sr_ci90": [float(np.quantile(srs[:, 2], 0.05)), float(np.quantile(srs[:, 2], 0.95))],
    "variant_p_sr_le_0": float((srs[:, 2] <= 0).mean()), "B": B, "mean_block": 21}
log(f"  {RES['bootstrap_validation']}")

# ============================================================================ 7. actual products (no borrow): SVXY, SVIX
log("7. actual short-vol ETPs")
PROD = {}
for tk, st in [("SVXY", "2011-10-05"), ("SVIX", "2022-04-01")]:
    for sg in ["always", "vix_vix3m_lt1", "vix9d_vix_lt1"]:
        df = simulate(SIG[sg], tk=tk, side="long", start=st)
        N_VARIANTS += 1
        a0 = VA if tk == "SVXY" else st
        s_ = summ(df, a0, VB, alpha=False)
        PROD[f"{tk}|{sg}|validation"] = {k: s_[k] for k in ["start", "sharpe_net", "t_net", "cagr_net", "max_dd", "worst_day",
                                                             "worst_day_date", "time_in_market"]}
RES["actual_products"] = PROD
log(f"  { {k: round(v['sharpe_net'], 3) for k, v in PROD.items()} }")

# ============================================================================ 8. capacity
log("8. capacity")
dvol = (CL["VIXY"] * VO["VIXY"]).reindex(NYSE)
sigma_d = RET["VIXY"][0].rolling(63).std()
val = PRIM.loc[VA:VB]
cap = {"vixy_dollar_volume_median_val_musd": float(dvol.loc[VA:VB].median() / 1e6),
       "vixy_dollar_volume_p10_val_musd": float(dvol.loc[VA:VB].quantile(0.1) / 1e6),
       "vixy_dollar_volume_median_on_switch_days_musd": float(dvol.reindex(sw_days).loc[VA:VB].median() / 1e6),
       "switch_legs_per_year_val": float((val["to_open"] > 0).sum() / (len(val) / 252))}
for aum in [1e6, 1e7, 5e7]:
    # square-root impact with k=0.5 on every share traded (participation vs that day's ETP dollar volume)
    q = val["to"] * aum
    part = (q / dvol.reindex(val.index)).clip(upper=1.0)
    imp = 0.5 * sigma_d.reindex(val.index) * np.sqrt(part)
    extra = (imp * val["to"]).fillna(0.0)
    adj = val["net"] - extra
    cap[f"aum_{int(aum / 1e6)}M"] = {"median_participation_switch_days": float(part[val["to_open"] > 0].median()),
                                    "impact_cost_ann": float(extra.mean() * 252),
                                    "val_sharpe_net_after_impact": srr(adj)}
RES["capacity_sqrt_impact_k0.5_ETP_volume_only"] = cap
log(f"  {cap}")

# ============================================================================ figure
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for df, lab in [(PRIM, "VIX/VIX3M<1 (primary)"), (ALW, "always short"), (VAR9, "VIX9D/VIX<1"), (LEV, "VIX<20 (level)"),
                (VRP, "VIX>RV21 (VRP)")]:
    x = df["net"].loc["2011":]
    ax[0].plot(np.log1p(x.clip(lower=-0.99)).cumsum(), lw=1, label=lab)
ax[0].axvline(pd.Timestamp("2018-01-01"), color="grey", ls="--", lw=0.8)
ax[0].set_title("Short VIXY (-1x, next-open fills, 4bp, 5% borrow): cum. log net excess return")
ax[0].legend(fontsize=8)
ax[1].hist(srs[:, 0], bins=60, alpha=0.6, label="primary")
ax[1].hist(srs[:, 1], bins=60, alpha=0.6, label="always short")
ax[1].axvline(0.3, color="k", ls=":", lw=0.8)
ax[1].set_title("Validation 2018-2026 net Sharpe, paired stationary bootstrap")
ax[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(private_figure(f"fig_{EXP}_overview.png"), dpi=110)  # withdrawn from results/ (data-terms audit)
plt.close()

pv_ = RES["primary"]["validation_2018_2026"]
vv_ = RES["variant_vix9d"]["validation_2018_2026"]
RES["verdicts"] = {
    "primary_vix_vix3m_lt1_short_vixy_next_open": {
        "status": "weakened",
        "reproduced_val_net_sharpe_exact_account": pv_["sharpe_net"], "reproduced_val_t": pv_["t_net"],
        "reproduced_val_gross_sharpe": pv_["sharpe_gross"], "reproduced_val_cagr": pv_["cagr_net"],
        "reproduced_val_maxdd": pv_["max_dd"], "ff_alpha_t": pv_["ff_alpha_t"],
        "stress_val_net_sharpe": {k: v["val_sharpe_net"] for k, v in RES["stress"]["primary"].items()
                                  if isinstance(v, dict) and "val_sharpe_net" in v},
        "placebo_p_circular": RES["placebos"]["primary_circular_shift"]["p_value"],
        "incr_alpha_t_vs_always": RES["baselines"]["incremental_alpha"]["primary|validation_2018_2026|vs_always"]["alpha_t"],
        "incr_alpha_t_vs_always_excl_covid_2020": RES["episode_dependence"]["excl_2020_02_04_covid"]["incr_alpha_t_vs_always"],
        "subperiod_2024_2026_sharpe": RES["episode_dependence"]["subperiod_sharpe_net"]["2024_2026"]["primary"],
        "bootstrap_ci90": RES["bootstrap_validation"]["primary_sr_ci90"],
        "best_estimate_val_net_sharpe": 0.37,
        "notes": ("Numbers reproduce (corr 0.999 with N5's daily series); N5's compounding (1-on)(1-id) assumes a free "
                  "re-hedge at the open and flatters the primary by ~0.6%/yr and penalises always-short by ~2%/yr. "
                  "The timing value is one episode (COVID 2020): excluding 2020-02-15..04-30 the filter underperforms "
                  "always-short. 2024-2026 negative. Not promising: pre-registered t 1.3 < 2.5.")},
    "variant_vix9d_vix_lt1": {
        "status": "weakened",
        "reproduced_val_net_sharpe_exact_account": vv_["sharpe_net"], "reproduced_val_t": vv_["t_net"],
        "reproduced_val_maxdd": vv_["max_dd"], "worst_day_exact": vv_["worst_day"], "worst_day_date": vv_["worst_day_date"],
        "stress_val_net_sharpe": {k: v["val_sharpe_net"] for k, v in RES["stress"]["variant_vix9d"].items()
                                  if isinstance(v, dict) and "val_sharpe_net" in v},
        "placebo_p_circular": RES["placebos"]["variant_vix9d_circular_shift"]["p_value"],
        "design_incr_alpha_t_vs_always": RES["baselines"]["incremental_alpha"]["variant_vix9d|design_2011_2017|vs_always"]["alpha_t"],
        "best_estimate_val_net_sharpe": 0.32,
        "notes": ("Reproduces (0.39, t 1.29) but timing is not robust: placebo p 0.19, no incremental value in design "
                  "(t 0.38), non-monotone in execution lag (same close 0.14, next open 0.39, open t+2 0.53), "
                  "turnover 0.175/day so +20 bp on switches gives 0.26; exact worst day -33.6% (2020-06-11), not -29.1%.")}}
RES["n_variants_tried_this_verifier"] = N_VARIANTS
RES["n_variants_N5"] = 140
RES["log"] = LOG
RES["runtime_s"] = time.time() - T0
core.save_json(RES, EXP)
log(f"saved results/{EXP}.json  n_variants={N_VARIANTS}")
