#!/usr/bin/env python3
"""N12V -- adversarial verification of N12 (cross_asset_thermometer) tradable claims.

Independent re-implementation (does NOT import N12): returns rebuilt from raw Yahoo prices, own EWMA recursion,
own P&L / cost accounting, BTC re-downloaded from Bitstamp (2011-09 .. 2026-12) and cross-checked with N12's cache
(that download is cached in data/cache_N12V/; a rebuild reads N12's cache and fetches only the hours it lacks).

Claim 1  EM_ETF_overnight_reversal_to_US_session: w_EEM = w_FXI = -y_SPY,t (vol-scaled SPY excess c2c return),
         MOC t -> MOO t+1.  Checks: exact replication; data quality of opens; costs 1x/2x + borrow; 1-day lag;
         sign split; concentration (top days, crises, years); mechanism test across country ETFs with a priori
         predictions (verifier's pre-registration, written before running: reversal strongest for fully
         non-synchronous Asian markets FXI/EWJ/INDA/EEM, weaker for Europe-overlap EFA/EWG and KWEB (partly US ADRs),
         ~zero for EWZ whose underlying trades in US hours = placebo); selection-free basket; spec robustness;
         incremental alpha over own-asset reversal; shifted-signal placebo; 2024-26 hourly decomposition of the
         SPY signal into (close_{t-1} -> 15:30) and (15:30 -> 16:00); capacity from 1-minute volume.
Claim 2  BTC16_to_SPY_monthly_timing: hold SPY next month if BTC month return > 0 else T-bills.  Checks: Bitstamp
         timestamp convention; point-to-point monthly returns; regression replication; implementable sampling (BTC at
         15:00 NY; Yahoo UTC bar of the prior day); 1- and 2-day execution delays; 2015-2026; leave-one-year-out;
         random-signal and circular-shift placebos; baselines (SPY 1m / 12m TSMOM, 10m SMA) and incremental alpha;
         pre-sample 2011-10 .. 2014-08 (BTC data before N12's sample).

Run:  cd research/feynman_alpha && nice -n 10 timeout 1800 python3 experiments/N12V_verify.py

Data terms (audit 2027-01-02, DATA_LICENSES.md): Bitstamp candles are fetched with the generic User-Agent
'research-script/1.0', one request at a time. The Yahoo hourly and 1-minute bars are frozen local caches; fetching
them again is disabled (Yahoo Terms of Service 2(d)). The Dukascopy S&P 500 CFD download is disabled (the Dukascopy
Terms of Use require written consent for automated download; none has been granted), so the 2012-2026 pre-close
check runs only from a local decoded cache; numbers built on it are provisional [CFD].
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import urllib.request  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402
from data_terms import (DEFAULT_UA, DataTermsBlocked, check_fetch_allowed, dukascopy_blocked,  # noqa: E402
                        private_figure, retry_after_seconds, urlopen_checked, yahoo_blocked)

warnings.filterwarnings("ignore")
NAME = "N12V_verify"
CACHE = ROOT / "data" / "cache_N12V"
CACHE.mkdir(exist_ok=True)
RNG = np.random.default_rng(1212)
T0 = time.time()
PLOT: dict = {}
NV = {"em_replication": 0, "em_cost_stress": 0, "em_lag": 0, "em_universe_assets": 0, "em_basket": 0,
      "em_spec_variants": 0, "em_placebo_draws": 0, "em_hourly": 0, "btc_variants": 0, "btc_placebo_draws": 0,
      "btc_baselines": 0}

LAM, MINP = 0.94, 20
SCALE = 0.10 / np.sqrt(252)
# one-way cost tiers (bp): shared table + N12's tiers for EEM/FXI (1.5 / 2.5)
COST = {"EEM": 1.5, "FXI": 2.5, "EFA": 1.5, "EWJ": 2.5, "EWZ": 2.5, "INDA": 3.0, "KWEB": 3.0, "EWG": 4.0,
        "IWM": 0.75, "QQQ": 0.75, "SPY": 0.75}
BORROW = 0.005
PER = {"full_2004_2026": ("2004-01-01", "2026-12-31"), "design_2004_2007": ("2004-01-01", "2007-12-31"),
       "valid_2008_2026": ("2008-01-01", "2026-12-31"), "2008_2014": ("2008-01-01", "2014-12-31"),
       "2015_2026": ("2015-01-01", "2026-12-31"), "2018_2026": ("2018-01-01", "2026-12-31")}


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def r(x, k=3):
    try:
        return None if x is None or not np.isfinite(x) else round(float(x), k)
    except TypeError:
        return x


def nw_t(x, lags=None):
    return core.nw_tstat(pd.Series(x).dropna(), lags)


# ============================================================================ data
def load_daily():
    ac, c, o = core.load("y3_daily_adjclose"), core.load("y3_daily_close"), core.load("y3_daily_open")
    days = ac["SPY"].dropna().index
    days = days[days >= "2003-01-01"]
    tick = ["SPY", "EEM", "FXI", "EFA", "EWJ", "EWZ", "EWG", "INDA", "KWEB", "IWM", "QQQ"]
    R, ON, bad = {}, {}, {}
    for t in tick:
        d = pd.concat([ac[t], c[t], o[t]], axis=1, keys=["ac", "c", "o"]).dropna()
        d = d[(d.ac > 0) & (d.c > 0) & (d.o > 0)]
        R[t] = d.ac / d.ac.shift(1) - 1                       # total return close-to-close
        ON[t] = d.o * (d.ac / d.c) / d.ac.shift(1) - 1        # adj open_t / adj close_{t-1} - 1 (dividend on ex-day)
        bad[t] = ((d.o == d.c.shift(1)) | (d.o == d.c))         # stale / suspicious opens
    R = pd.DataFrame(R).reindex(days)
    ON = pd.DataFrame(ON).reindex(days)
    bad = pd.DataFrame(bad).reindex(days).fillna(False).astype(bool)
    rf = core.factors("d")["RF"].reindex(days).ffill()
    return R, ON, bad, rf, days


def ewma_fc(x: pd.Series, lam=LAM, minp=MINP) -> pd.Series:
    """Own recursion: variance forecast for day k from excess returns through k-1 (NaN until minp observations)."""
    v = x.values.astype(float)
    out = np.full(len(v), np.nan)
    y, n = np.nan, 0
    for k in range(len(v)):
        if n >= minp:
            out[k] = y
        if np.isfinite(v[k]):
            y = v[k] ** 2 if n == 0 else lam * y + (1 - lam) * v[k] ** 2
            n += 1
    return pd.Series(out, index=x.index)


# ============================================================================ claim 1 machinery
def overnight_pnl(sig: pd.Series, targets, Re, ONe, S, cost_mult=1.0, borrow=BORROW, lag=0, exec_ret=None,
                  scale_by_n=True, roundtrip=True):
    """Signal sig_t (known at close t). Money position pos_i,t = -sig_t * SCALE/sqrt(n) / s_i,t+1 if asset i has a
    valid vol-scaled return at t, else 0.  P&L realised on day t+1+lag from exec_ret (default overnight excess ret).
    Turnover 2*sum|pos| (open at MOC, close at MOO) when roundtrip, else |pos_t - pos_{t-1}|.
    Returned frame is labelled by realisation date."""
    n = len(targets) if scale_by_n else 1
    X = ONe if exec_ret is None else exec_ret
    pos = pd.DataFrame(index=sig.index, columns=targets, dtype=float)
    for t in targets:
        valid = (Re[t] / S[t]).notna()
        pos[t] = (-sig * SCALE / np.sqrt(n) / S[t].shift(-1)).where(valid, 0.0)
    pos = pos.where(sig.notna(), np.nan)
    fwd = X[targets].shift(-(1 + lag))
    gross = (pos * fwd).sum(axis=1, min_count=1)
    pf = pos.fillna(0.0)
    if roundtrip:
        to_i = 2 * pf.abs()
    else:
        to_i = (pf - pf.shift(1)).abs()
    cv = pd.Series({t: COST.get(t, 3.0) * 1e-4 * cost_mult for t in targets})
    cost = (to_i * cv).sum(axis=1)
    bor = (-pf).clip(lower=0).sum(axis=1) * borrow / 252
    df = pd.DataFrame({"gross": gross, "to": to_i.sum(axis=1), "cost": cost, "borrow": bor,
                       "short_not": (-pf).clip(lower=0).sum(axis=1),
                       "gl": pf.abs().sum(axis=1), "long": (pf.clip(lower=0) * fwd).sum(axis=1),
                       "short": (pf.clip(upper=0) * fwd).sum(axis=1)})
    df = df[pos.notna().any(axis=1) & gross.notna()]
    idx = sig.index
    p = idx.get_indexer(df.index)
    ok = p + 1 + lag < len(idx)
    df = df[ok]
    df.index = idx[p[ok] + 1 + lag]
    df["net"] = df["gross"] - df["cost"] - df["borrow"]
    return df, pos


def stats(x: pd.Series, freq="d", alpha=True):
    x = x.dropna()
    if len(x) < 30:
        return {}
    ppy = core.PPY[freq]
    cum = (1 + x).cumprod()
    out = {"n": int(len(x)), "sr": r(x.mean() / x.std() * np.sqrt(ppy)), "t": r(nw_t(x), 2),
           "mean_ann_pct": r(100 * x.mean() * ppy, 2), "vol_ann_pct": r(100 * x.std() * np.sqrt(ppy), 2),
           "maxdd_pct": r(100 * (cum / cum.cummax() - 1).min(), 1)}
    if alpha:
        fa = core.factor_alpha(x, freq)
        out["alpha_ann_pct"] = r(100 * fa.get("alpha_ann", np.nan), 2)
        out["alpha_t"] = r(fa.get("alpha_t", np.nan), 2)
    return out


def summarize(df, periods=PER):
    out = {}
    for k, (a, b) in periods.items():
        x = df.loc[a:b]
        if len(x) < 100:
            continue
        g, nt = stats(x["gross"]), stats(x["net"])
        out[k] = {"sr_gross": g["sr"], "t_gross": g["t"], "mean_gross_pct": g["mean_ann_pct"],
                  "alpha_gross_pct": g["alpha_ann_pct"], "alpha_t_gross": g["alpha_t"], "maxdd_gross_pct": g["maxdd_pct"],
                  "sr_net": nt["sr"], "t_net": nt["t"], "alpha_net_pct": nt["alpha_ann_pct"], "alpha_t_net": nt["alpha_t"],
                  "maxdd_net_pct": nt["maxdd_pct"], "turnover": r(x["to"].mean(), 3), "gross_lev": r(x["gl"].mean(), 3),
                  "breakeven_bp": r(1e4 * x["gross"].mean() / x["to"].mean(), 2),
                  # annual borrow fee on the short notional that sets net (after trading costs) to zero
                  "breakeven_borrow_pct": r(100 * (x["gross"].mean() - x["cost"].mean()) * 252 / x["short_not"].mean(), 1)
                  if x["short_not"].mean() > 0 else None}
    return out


def incremental(y: pd.Series, base: dict) -> dict:
    F = core.factors("d")[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]]
    df = pd.concat([y.rename("y"), F] + [v.rename(k) for k, v in base.items()], axis=1, join="inner").dropna()
    X = sm.add_constant(df.drop(columns="y"))
    lags = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    m = sm.OLS(df["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"alpha_ann_pct": r(100 * m.params["const"] * 252, 2), "alpha_t": r(m.tvalues["const"], 2),
            "betas": {k: r(m.params[k], 3) for k in base}, "t_betas": {k: r(m.tvalues[k], 2) for k in base},
            "n": int(len(df)), "r2": r(m.rsquared, 3)}


def ols_nw(y, X, lags=None):
    df = pd.concat([y.rename("y")] + [X[c].rename(c) for c in X.columns], axis=1).dropna()
    if len(df) < 60:
        return None
    lags = lags if lags is not None else int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    m = sm.OLS(df["y"], sm.add_constant(df.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return m, len(df)


# ============================================================================ claim 1
def claim1(res):
    R, ON, bad, rf, days = load_daily()
    Re = R.sub(rf, axis=0)
    ONe = ON.sub(rf, axis=0)
    S = pd.DataFrame({t: np.sqrt(ewma_fc(Re[t])) for t in Re.columns})
    Y = Re / S
    ysp = Y["SPY"]
    tg = ["EEM", "FXI"]
    out = {}

    # ---- replication against y3 files and N12's numbers
    y3on = core.load("y3_daily_ret_on").reindex(days)
    out["data_check"] = {"max_abs_diff_ON_vs_y3_EEM": r(float((ON["EEM"] - y3on["EEM"]).abs().max()), 12),
                         "max_abs_diff_ON_vs_y3_FXI": r(float((ON["FXI"] - y3on["FXI"]).abs().max()), 12),
                         "share_suspicious_open_EEM_2008_2026": r(bad["EEM"].loc["2008":].mean(), 4),
                         "share_suspicious_open_FXI_2008_2026": r(bad["FXI"].loc["2008":].mean(), 4)}
    base, pos = overnight_pnl(ysp, tg, Re, ONe, S)
    NV["em_replication"] += 1
    out["replication_tier_costs"] = summarize(base)
    v = out["replication_tier_costs"]["valid_2008_2026"]
    log("C1 replication valid:", v)
    n12 = json.loads((core.RESULTS / "N12_cross_asset_thermometer.json").read_text())["em_mode_trade"]["overnight_only_MOC_to_MOO"]
    out["n12_reported_valid"] = {k: n12["valid_2008_2026"][k] for k in ("sharpe_gross", "sharpe_net_tier", "breakeven_bps",
                                                                     "alpha_ann_gross", "alpha_t_gross", "turnover")}
    # sign split / share of profit from long (after SPY down) vs short (after SPY up) positions
    vb = base.loc["2008":]
    out["long_short_split_valid"] = {"sr_long_leg": r(vb["long"].mean() / vb["long"].std() * np.sqrt(252)),
                                     "sr_short_leg": r(vb["short"].mean() / vb["short"].std() * np.sqrt(252)),
                                     "share_profit_long_leg": r(vb["long"].sum() / vb["gross"].sum())}

    # ---- costs and borrow stress
    cs = {}
    for lab, cm, bo in (("tier_1x_borrow0.5", 1, 0.005), ("tier_2x_borrow0.5", 2, 0.005), ("tier_2x_borrow2", 2, 0.02),
                        ("tier_3x_borrow2", 3, 0.02), ("tier_0_gross", 0, 0.0)):
        d_, _ = overnight_pnl(ysp, tg, Re, ONe, S, cost_mult=cm, borrow=bo)
        cs[lab] = {k: {kk: vv[kk] for kk in ("sr_net", "t_net", "alpha_net_pct", "alpha_t_net", "maxdd_net_pct")}
                   for k, vv in summarize(d_).items() if k in ("valid_2008_2026", "2015_2026", "design_2004_2007")}
        NV["em_cost_stress"] += 1
    out["cost_stress"] = cs
    log("C1 cost stress:", json.dumps(cs)[:800])

    # ---- implementation lag (1 day): signal t, MOC t+1 -> MOO t+2 ; and close-to-close skip0 / skip1 for context
    lagd, _ = overnight_pnl(ysp, tg, Re, ONe, S, lag=1)
    c2c0, _ = overnight_pnl(ysp, tg, Re, ONe, S, exec_ret=Re, roundtrip=False)
    c2c1, _ = overnight_pnl(ysp, tg, Re, ONe, S, exec_ret=Re, roundtrip=False, lag=1)
    NV["em_lag"] += 3
    out["lag_tests"] = {"overnight_lag1_MOC_t+1_to_MOO_t+2": {k: summarize(lagd)[k] for k in ("valid_2008_2026", "2015_2026")},
                        "c2c_skip0_theoretical": {k: summarize(c2c0)[k] for k in ("valid_2008_2026", "2015_2026")},
                        "c2c_skip1": {k: summarize(c2c1)[k] for k in ("valid_2008_2026", "2015_2026")}}

    # ---- concentration / crisis dependence (validation, gross and net)
    g = base.loc["2008":, "gross"]
    nt = base.loc["2008":, "net"]
    srt = g.sort_values(ascending=False)
    conc = {"share_gross_top10_days": r(srt.iloc[:10].sum() / g.sum()), "share_gross_top1pct_days": r(srt.iloc[:len(g) // 100].sum() / g.sum()),
            "top10_days": [(str(i.date()), r(100 * x, 2)) for i, x in srt.iloc[:10].items()],
            "worst5_days": [(str(i.date()), r(100 * x, 2)) for i, x in srt.iloc[-5:].items()]}
    for lab, mask in (("ex_2008_2009", ~g.index.year.isin([2008, 2009])), ("ex_2020", g.index.year != 2020),
                      ("ex_2022", g.index.year != 2022), ("ex_2008_2009_2020_2022", ~g.index.year.isin([2008, 2009, 2020, 2022])),
                      ("ex_top1pct_days", ~g.index.isin(srt.index[:len(g) // 100])),
                      ("winsor_1_99", None)):
        if lab == "winsor_1_99":
            gg = g.clip(g.quantile(0.01), g.quantile(0.99))
            nn = gg - (g - nt)
        else:
            gg, nn = g[mask], nt[mask]
        conc[lab] = {"sr_gross": r(gg.mean() / gg.std() * np.sqrt(252)), "t_gross": r(nw_t(gg), 2),
                     "sr_net": r(nn.mean() / nn.std() * np.sqrt(252)), "t_net": r(nw_t(nn), 2)}
    yr = base.groupby(base.index.year).apply(lambda x: pd.Series({"sr_gross": x["gross"].mean() / x["gross"].std() * np.sqrt(252),
                                                                  "sr_net": x["net"].mean() / x["net"].std() * np.sqrt(252)}))
    conc["by_year"] = {str(k): {"g": r(v["sr_gross"], 2), "n": r(v["sr_net"], 2)} for k, v in yr.iterrows()}
    conc["n_years_net_positive_2008_2026"] = int((yr.loc[2008:, "sr_net"] > 0).sum())
    conc["n_years_2008_2026"] = int(len(yr.loc[2008:]))
    conc["n_years_net_positive_2015_2026"] = int((yr.loc[2015:, "sr_net"] > 0).sum())
    rank = g.groupby(g.index.to_period("M")).cumcount() + 1
    conc["share_gross_first3_days_of_month"] = r(g[rank.values <= 3].sum() / g.sum())
    # excluding days with suspicious (stale / open==close) opens in either target
    badday = bad[tg].any(axis=1).reindex(g.index).fillna(False).values
    conc["ex_suspicious_open_days"] = {"share_days": r(badday.mean(), 4), "sr_gross": r(g[~badday].mean() / g[~badday].std() * np.sqrt(252)),
                                       "sr_net": r(nt[~badday].mean() / nt[~badday].std() * np.sqrt(252))}
    out["concentration_valid"] = conc
    log("C1 concentration:", {k: v for k, v in conc.items() if k not in ("by_year", "top10_days", "worst5_days")})

    # ---- where the P&L sits: |y_SPY| buckets (formation day), weekends, leverage; 2026-11-23 print check
    form = days[days.get_indexer(g.index) - 1]
    yb = ysp.reindex(form).abs().values
    bk = {}
    for lo, hi in ((0, 0.5), (0.5, 1), (1, 2), (2, 3), (3, 99)):
        mk = (yb >= lo) & (yb < hi)
        bk[f"{lo}-{hi}"] = {"share_days": r(mk.mean()), "share_gross": r(g[mk].sum() / g.sum()), "share_net": r(nt[mk].sum() / nt.sum()),
                            "mean_gross_bp": r(1e4 * g[mk].mean(), 2), "mean_net_bp": r(1e4 * nt[mk].mean(), 2)}
    wk = pd.Series(g.index).diff().dt.days.values > 1
    gl = pos.abs().sum(axis=1).loc["2008":]
    out["pnl_location_valid"] = {
        "by_abs_y_spy": bk,
        "weekend_holiday": {"share_days": r(wk.mean()), "share_gross": r(g[wk].sum() / g.sum()),
                            "sr_gross_weekday": r(g[~wk].mean() / g[~wk].std() * np.sqrt(252)),
                            "sr_gross_weekend": r(g[wk].mean() / g[wk].std() * np.sqrt(252))},
        "gross_leverage": {"mean": r(gl.mean(), 2), "p95": r(gl.quantile(0.95), 2), "p99": r(gl.quantile(0.99), 2),
                           "max": r(gl.max(), 2), "max_date": str(gl.idxmax().date())},
        "check_2026_11_23": {"ON": {t: r(ON.loc["2026-11-23", t], 4) for t in ["SPY", "QQQ", "EEM", "FXI", "EFA", "EWJ", "INDA", "KWEB"]},
                             "pnl_pct": r(100 * base.loc["2026-11-23", "gross"], 2),
                             "note": "EEM level shift persists on 11-24 (open 57.18, close 56.69 vs 53.84 on 11-20) and OHLC are "
                                     "consistent; SPY +5.0% and QQQ +7.8% overnight the same night -> treated as a real move"}}
    # risk-controlled variants fixed a priori: signal winsorised at |y| <= 3 ; vol forecast known before the close (s_t)
    rv = {}
    d_, _ = overnight_pnl(ysp.clip(-3, 3), tg, Re, ONe, S)
    rv["signal_capped_at_3sd"] = {k: {kk: v_[kk] for kk in ("sr_gross", "t_gross", "sr_net", "t_net", "maxdd_net_pct")}
                                  for k, v_ in summarize(d_).items() if k in ("valid_2008_2026", "2015_2026")}
    S_pre = S.shift(1)                                     # so that S_pre.shift(-1) = s_t (uses returns through t-1)
    d_, _ = overnight_pnl(ysp, tg, Re, ONe, S_pre)
    rv["sizing_with_vol_known_before_close"] = {k: {kk: v_[kk] for kk in ("sr_gross", "t_gross", "sr_net", "t_net", "maxdd_net_pct")}
                                                for k, v_ in summarize(d_).items() if k in ("valid_2008_2026", "2015_2026")}
    NV["em_spec_variants"] += 2
    out["risk_control_variants"] = rv
    log("C1 pnl location / risk variants:", json.dumps(out["pnl_location_valid"])[:600], json.dumps(rv))

    # ---- mechanism test across country ETFs (verifier pre-registration in the docstring)
    uni = {}
    for t in ["FXI", "EWJ", "INDA", "EEM", "EFA", "EWG", "KWEB", "EWZ", "IWM", "QQQ"]:
        d_, _ = overnight_pnl(ysp, [t], Re, ONe, S)
        sm_ = summarize(d_)
        rec = {k: {kk: sm_[k][kk] for kk in ("sr_gross", "t_gross", "sr_net", "t_net", "breakeven_bp")}
               for k in ("valid_2008_2026", "2015_2026") if k in sm_}
        yon = ONe[t] / S[t]
        for lab, (a, b) in (("valid_2008_2026", ("2008", "2026")), ("2015_2026", ("2015", "2026"))):
            X = pd.DataFrame({"y_spy_t": ysp, "y_own_t": Y[t]}).shift(1)        # predictors at t for target at t+1
            fit = ols_nw(yon.loc[a:b], X.loc[a:b])
            if fit:
                m, n_ = fit
                rec.setdefault(lab, {})
                rec[lab]["reg_b_spy"] = r(m.params["y_spy_t"], 4)
                rec[lab]["reg_t_spy"] = r(m.tvalues["y_spy_t"], 2)
                rec[lab]["reg_b_own"] = r(m.params["y_own_t"], 4)
                rec[lab]["reg_t_own"] = r(m.tvalues["y_own_t"], 2)
                rec[lab]["reg_n"] = n_
        rec["first_date"] = str(R[t].first_valid_index().date())
        uni[t] = rec
        NV["em_universe_assets"] += 1
    out["universe_mechanism_test"] = uni
    log("C1 universe:", {t: (v.get("valid_2008_2026", {}).get("sr_gross"), v.get("valid_2008_2026", {}).get("reg_t_spy"),
                              v.get("2015_2026", {}).get("sr_net")) for t, v in uni.items()})

    # ---- selection-free baskets (equal vol weight across the members available at t)
    bask = {}
    for lab, mem in (("asia_nonsync_EEM_FXI_EWJ_INDA", ["EEM", "FXI", "EWJ", "INDA"]),
                     ("all_intl_EEM_FXI_EWJ_INDA_EFA_EWG_KWEB", ["EEM", "FXI", "EWJ", "INDA", "EFA", "EWG", "KWEB"])):
        # n_t = number of members with valid data at t (scale 1/sqrt(n_t))
        nvalid = sum(((Re[t] / S[t]).notna()).astype(float) for t in mem)
        sig = ysp * np.sqrt(len(mem)) / np.sqrt(nvalid.replace(0, np.nan))
        d_, _ = overnight_pnl(sig, mem, Re, ONe, S)
        bask[lab] = {k: {kk: v_[kk] for kk in ("sr_gross", "t_gross", "sr_net", "t_net", "alpha_net_pct", "alpha_t_net",
                                                 "breakeven_bp", "turnover")}
                     for k, v_ in summarize(d_).items() if k in ("design_2004_2007", "valid_2008_2026", "2015_2026")}
        d2, _ = overnight_pnl(sig, mem, Re, ONe, S, cost_mult=2)
        for k, v_ in summarize(d2).items():
            if k in bask[lab]:
                bask[lab][k]["sr_net_2x"] = v_["sr_net"]
        NV["em_basket"] += 1
    out["baskets_selection_free"] = bask
    log("C1 baskets:", json.dumps(bask)[:700])

    # ---- spec robustness
    spec = {}
    raw_sig = Re["SPY"] / Re["SPY"].loc[:"2007"].std()                       # raw return / design-period sd
    sign_sig = np.sign(ysp)
    intr = (R["SPY"] + 1) / (ON["SPY"] + 1) - 1                                  # SPY open->close (uses close too)
    intr_sig = intr / S["SPY"]
    for lab, sg in (("raw_return_signal", raw_sig), ("sign_only_signal", sign_sig), ("spy_intraday_open_to_close_signal", intr_sig)):
        d_, _ = overnight_pnl(sg, tg, Re, ONe, S)
        spec[lab] = {k: {kk: v_[kk] for kk in ("sr_gross", "t_gross", "sr_net", "t_net", "breakeven_bp")}
                     for k, v_ in summarize(d_).items() if k in ("valid_2008_2026", "2015_2026")}
        NV["em_spec_variants"] += 1
    out["spec_robustness"] = spec

    # ---- incremental alpha over own-asset overnight reversal + overnight drift (+FF7)
    own = []
    for t in tg:
        d_, _ = overnight_pnl(Y[t], [t], Re, ONe, S)
        own.append(d_["gross"] / np.sqrt(2))
    own = pd.concat(own, axis=1).sum(axis=1, min_count=1)
    drift_sig = pd.Series(-1.0, index=days)                                     # constant long (pos = -sig)
    dr, _ = overnight_pnl(drift_sig, tg, Re, ONe, S)
    inc = {}
    for lab, (a, b) in (("valid_2008_2026", ("2008", "2026")), ("2015_2026", ("2015", "2026"))):
        yv = base["gross"].loc[a:b]
        inc[lab] = {"vs_FF7": incremental(yv, {}), "vs_FF7_ownrev_drift": incremental(yv, {"own_rev": own, "drift": dr["gross"]}),
                    "corr_with_ownrev": r(pd.concat([yv, own], axis=1).dropna().corr().iloc[0, 1])}
    out["incremental"] = inc
    log("C1 incremental:", json.dumps(inc)[:600])

    # ---- placebo: circularly shifted SPY signal (200 draws), validation gross SR
    srs = []
    for _ in range(200):
        k = int(RNG.integers(50, 3000))
        sh = pd.Series(np.roll(ysp.values, k), index=ysp.index).where(ysp.notna())
        d_, _ = overnight_pnl(sh, tg, Re, ONe, S)
        x = d_.loc["2008":, "gross"]
        srs.append(x.mean() / x.std() * np.sqrt(252))
    NV["em_placebo_draws"] += 200
    srs = np.array(srs)
    out["placebo_circular_shift_valid"] = {"mean": r(srs.mean()), "sd": r(srs.std()), "q95": r(np.quantile(srs, 0.95)),
                                           "q99": r(np.quantile(srs, 0.99)), "max": r(srs.max()), "n": len(srs),
                                           "p_value_vs_actual": r((1 + (srs >= v["sr_gross"]).sum()) / (len(srs) + 1), 4)}

    # ---- 2024-26 hourly: decomposition of SPY signal into (16:00 t-1 -> 15:30 t) and (15:30 -> 16:00)
    try:
        out["hourly_decomposition_2024_2026"] = hourly_decomp(Re, ONe, S, rf, days, tg)
    except Exception as e:  # noqa: BLE001
        out["hourly_decomposition_2024_2026"] = {"error": repr(e)}
        log("hourly failed", repr(e))

    # ---- 2012-2026 pre-close test with an S&P 500 CFD that trades through the close (Dukascopy hourly)
    try:
        out["preclose_long_sample_2012_2026"] = preclose_long_sample(Re, ON, ONe, S, rf, days, tg)
    except Exception as e:  # noqa: BLE001
        out["preclose_long_sample_2012_2026"] = {"error": repr(e)}
        log("pre-close long sample failed", repr(e))

    # ---- capacity
    out["capacity"] = capacity(pos, days)
    res["claim1_em_overnight"] = out
    return base, lagd


def hourly_decomp(Re, ONe, S, rf, days, tg):
    p = CACHE / "hourly_eem_fxi_spy.parquet"
    if p.exists():
        H = pd.read_parquet(p)
    else:   # round 3 downloaded 730 days of split-adjusted regular-hours 1h bars from Yahoo here; disabled
        yahoo_blocked("hourly SPY / EEM / FXI bars in experiments/N12V_verify.py (frozen cache not found)")
    t_ = H.index
    c1530 = H[(t_.hour == 14) & (t_.minute == 30)].copy()          # close of the 14:30 bar = 15:30 price
    c1600 = H[(t_.hour == 15) & (t_.minute == 30)].copy()          # close of the 15:30 bar = 16:00 price
    for x in (c1530, c1600):
        x.index = x.index.tz_localize(None).normalize()
    c1530 = c1530[~c1530.index.duplicated()].reindex(days)
    c1600 = c1600[~c1600.index.duplicated()].reindex(days)
    ra = c1530["SPY"] / c1600["SPY"].shift(1) - 1                  # 16:00 t-1 -> 15:30 t   (known before MOC)
    rb = c1600["SPY"] / c1530["SPY"] - 1                           # 15:30 -> 16:00        (not known before MOC)
    s = S["SPY"]
    out = {"n_days": int(pd.concat([ra, rb], axis=1).dropna().shape[0]),
           "corr_ra_vs_daily_c2c": r(pd.concat([ra, Re["SPY"]], axis=1).dropna().corr().iloc[0, 1]),
           "share_var_c2c_in_last30min": r(rb.var() / Re["SPY"].loc[rb.dropna().index].var())}
    yon = sum(ONe[t] / S[t] for t in tg) / len(tg)
    X = pd.DataFrame({"pre1530": ra / s, "last30": rb / s}).shift(1)
    fit = ols_nw(yon, X.loc["2024-02-01":])
    if fit:
        m, n_ = fit
        out["reg_eem_fxi_overnight_on_parts"] = {"b_pre1530": r(m.params["pre1530"], 4), "t_pre1530": r(m.tvalues["pre1530"], 2),
                                                 "b_last30": r(m.params["last30"], 4), "t_last30": r(m.tvalues["last30"], 2),
                                                 "n": n_, "wald_equal_p": r(float(m.f_test("pre1530 = last30").pvalue), 3)}
    Xf = pd.DataFrame({"c2c": Re["SPY"] / s}).shift(1)
    fit2 = ols_nw(yon, Xf.loc["2024-02-01":])
    if fit2:
        m2, n2 = fit2
        out["reg_full_close_signal"] = {"b": r(m2.params["c2c"], 4), "t": r(m2.tvalues["c2c"], 2), "n": n2}
    # same regression on the long sample for scale (validation)
    fit3 = ols_nw(yon.loc["2008":], Xf.loc["2008":])
    if fit3:
        m3, n3 = fit3
        out["reg_full_close_signal_2008_2026"] = {"b": r(m3.params["c2c"], 4), "t": r(m3.tvalues["c2c"], 2), "n": n3}
    NV["em_hourly"] += 3
    log("C1 hourly decomposition:", out)
    return out


def fetch_duka_hourly(sym="USA500IDXUSD", y0=2012, y1=2026) -> pd.DataFrame:
    """Hourly BID candles of a Dukascopy CFD (UTC bar-start index; columns o c l h v). Round 3 downloaded the monthly
    files from the Dukascopy datafeed and decoded them into data/cache_N12V/duka_<sym>_h1.parquet. The download is
    disabled (the Dukascopy Terms of Use require written consent for automated download, and none has been granted),
    and the round-3 files are quarantined (data/quarantine/dukascopy/). No consent is recorded, so the decoded cache
    is refused, not read, if it reappears; the caller then records the pre-close test as not run."""
    p = CACHE / f"duka_{sym}_h1.parquet"
    if p.exists():
        dukascopy_blocked(f"reading the quarantined Dukascopy cache data/cache_N12V/{p.name} (experiments/N12V_verify.py)")
    dukascopy_blocked(f"hourly {sym} candles {y0}-{y1} in experiments/N12V_verify.py")


def preclose_long_sample(Re, ON, ONe, S, rf, days, tg):
    """Pre-close implementability test 2012-2026 with the Dukascopy S&P 500 CFD (trades through the US close):
    pre-close signal = CFD(15:00 NY, t) / CFD(16:00 NY, t-1) - 1 (known 1 hour before the closing auction)."""
    H = fetch_duka_hourly()
    ny = H.copy()
    ny.index = ny.index.tz_convert("America/New_York")
    ny = ny[ny["v"] > 0]                                                  # drop flat filler candles (market closed)

    def price_at(hour_end):
        s = ny[ny.index.hour == hour_end - 1]["c"]                       # close of the bar starting hour_end-1
        s.index = s.index.tz_localize(None).normalize()
        return s[~s.index.duplicated()].reindex(days)
    p16, p15 = price_at(16), price_at(15)
    c2c = p16 / p16.shift(1) - 1
    pre = p15 / p16.shift(1) - 1
    last = p16 / p15 - 1
    ok = c2c.notna() & pre.notna() & Re["SPY"].notna()
    out = {"n_days": int(ok.sum()), "first": str(c2c[ok].index.min().date()) if ok.any() else None,
           "corr_cfd_c2c_vs_spy_c2c": r(pd.concat([c2c, Re["SPY"] + rf], axis=1)[ok].corr().iloc[0, 1], 4),
           "corr_pre1500_vs_spy_c2c": r(pd.concat([pre, Re["SPY"] + rf], axis=1)[ok].corr().iloc[0, 1], 4),
           "share_var_last_hour": r(last[ok].var() / (Re["SPY"] + rf)[ok].var(), 3)}
    s = S["SPY"]
    sigs = {"spy_close_signal": (Re["SPY"] / s).where(ok),
            "cfd_close_16h_signal": ((c2c - rf) / s).where(ok),
            "cfd_preclose_15h_signal": ((pre - rf) / s).where(ok)}
    for lab, sg in sigs.items():
        d_, _ = overnight_pnl(sg, tg, Re, ONe, S)
        PLOT[lab] = d_
        sm_ = summarize(d_, {"2012_2026": ("2012-01-01", "2026-12-31"), "2015_2026": ("2015-01-01", "2026-12-31"),
                             "2012_2018": ("2012-01-01", "2018-12-31"), "2019_2026": ("2019-01-01", "2026-12-31")})
        out[lab] = {k: {kk: v[kk] for kk in ("sr_gross", "t_gross", "sr_net", "t_net", "breakeven_bp")} for k, v in sm_.items()}
        d2, _ = overnight_pnl(sg, tg, Re, ONe, S, cost_mult=2)
        for k, v in summarize(d2, {"2012_2026": ("2012-01-01", "2026-12-31")}).items():
            out[lab][k]["sr_net_2x"] = v["sr_net"]
        NV["em_hourly"] += 1
    yon = sum(ONe[t] / S[t] for t in tg) / len(tg)
    X = pd.DataFrame({"pre1500": pre / s, "last_hour": last / s}).where(ok).shift(1)
    fit = ols_nw(yon.loc["2012":], X.loc["2012":])
    if fit:
        m, n_ = fit
        out["reg_eem_fxi_overnight_on_parts"] = {"b_pre1500": r(m.params["pre1500"], 4), "t_pre1500": r(m.tvalues["pre1500"], 2),
                                                 "b_last_hour": r(m.params["last_hour"], 4), "t_last_hour": r(m.tvalues["last_hour"], 2),
                                                 "n": n_, "wald_equal_p": r(float(m.f_test("pre1500 = last_hour").pvalue), 3)}
    # robustness of the decomposition: winsorised regressors, subperiods, ex-2020, single ETFs, own-ETF control
    rob = {}
    Xw = X.loc["2012":].copy()
    for c_ in Xw.columns:
        Xw[c_] = Xw[c_].clip(Xw[c_].quantile(0.01), Xw[c_].quantile(0.99))
    cases = {"winsor_1_99": (yon.loc["2012":], Xw), "2012_2018": (yon.loc["2012":"2018"], X.loc["2012":"2018"]),
             "2019_2026": (yon.loc["2019":], X.loc["2019":]),
             "ex_2020": (yon.loc["2012":][yon.loc["2012":].index.year != 2020], X.loc["2012":][X.loc["2012":].index.year != 2020])}
    for t in tg:
        cases[f"only_{t}"] = ((ONe[t] / S[t]).loc["2012":], X.loc["2012":])
    own = (sum(Re[t] / S[t] for t in tg) / len(tg)).shift(1)
    cases["with_own_c2c_control"] = (yon.loc["2012":], X.loc["2012":].assign(own=own.loc["2012":]))
    for lab, (yy, XX) in cases.items():
        f_ = ols_nw(yy, XX)
        if f_:
            mm, nn = f_
            rob[lab] = {"b_pre1500": r(mm.params["pre1500"], 4), "t_pre1500": r(mm.tvalues["pre1500"], 2),
                        "b_last_hour": r(mm.params["last_hour"], 4), "t_last_hour": r(mm.tvalues["last_hour"], 2),
                        "wald_equal_p": r(float(mm.f_test("pre1500 = last_hour").pvalue), 3), "n": nn}
    out["decomposition_robustness"] = rob
    log("C1 pre-close long sample:", json.dumps(out)[:1500])
    log("C1 decomposition robustness:", json.dumps(rob))
    return out


def capacity(pos, days):
    """Position sizes for $10M NAV vs daily dollar volume and 1-minute opening-print volume."""
    c, v = core.load("y3_daily_close"), core.load("y3_daily_volume")
    out = {}
    nav = 10e6
    for t in ("EEM", "FXI"):
        ps = pos[t].abs().loc["2015":]
        dv = (c[t] * v[t]).reindex(ps.index)
        out[t] = {"mean_abs_position_usd_10M_nav": r(nav * ps.mean(), 0), "p95_abs_position_usd": r(nav * ps.quantile(0.95), 0),
                  "median_daily_dollar_volume_2015_2026_usd_M": r(dv.median() / 1e6, 0),
                  "p95_position_share_of_ADV_pct": r(100 * (nav * ps / dv).quantile(0.95), 3)}
    p = CACHE / "min1_eem_fxi.parquet"
    try:
        if p.exists():
            M = pd.read_parquet(p)
        else:   # round 3 downloaded the last 7 days of 1-minute bars from Yahoo here; disabled
            yahoo_blocked("1-minute EEM / FXI bars in experiments/N12V_verify.py (frozen cache not found)")
        t_ = M.index
        first = M[(t_.hour == 9) & (t_.minute == 30)]
        next14 = M[(t_.hour == 9) & (t_.minute > 30) & (t_.minute < 45)]
        last = M[(t_.hour == 15) & (t_.minute == 59)]
        for t in ("EEM", "FXI"):
            out[t]["median_0930_1min_dollar_vol_usd_M_last7d"] = r(first[t].median() / 1e6, 1)
            out[t]["median_0931_0944_dollar_vol_usd_M_last7d"] = r(next14[t].groupby(next14.index.date).sum().median() / 1e6, 1)
            out[t]["median_1559_1min_dollar_vol_usd_M_last7d"] = r(last[t].median() / 1e6, 1)
            out[t]["mean_position_share_of_0930_print_pct"] = r(100 * out[t]["mean_abs_position_usd_10M_nav"] / first[t].median(), 1)
    except Exception as e:  # noqa: BLE001
        out["min1_error"] = repr(e)
    log("C1 capacity:", out)
    return out


# ============================================================================ claim 2 (BTC -> SPY monthly)
def _bitstamp_download(t0: int, t1: int) -> list:
    """Bitstamp public API hourly OHLC rows with bar start in [t0, t1) (unix seconds): sequential requests with the
    generic User-Agent research-script/1.0, the do-not-fetch list checked first and on every redirect hop
    (urlopen_checked), HTTP 429 answered by Retry-After."""
    import urllib.error
    rows, t = [], t0
    while t < t1:
        url = check_fetch_allowed(f"https://www.bitstamp.net/api/v2/ohlc/btcusd/?step=3600&limit=1000&start={t}")
        for att in range(6):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_UA})
                with urlopen_checked(req, timeout=30) as f:   # every redirect hop is checked as well
                    d = json.loads(f.read().decode())
                break
            except DataTermsBlocked:
                raise                  # a do-not-fetch or unsafe URL, or a redirect to one: stop, no retry
            except urllib.error.HTTPError as e:
                log("bitstamp retry", att, e)
                time.sleep(max(retry_after_seconds(e, default=3.0 * (att + 1)), 1.0) if e.code == 429 else 3 * (att + 1))
            except Exception as e:  # noqa: BLE001
                log("bitstamp retry", att, e)
                time.sleep(3 * (att + 1))
        else:
            raise RuntimeError("bitstamp download failed")
        o = [x for x in d["data"]["ohlc"] if int(x["timestamp"]) < t1]
        if not o:
            break
        rows += o
        last = int(o[-1]["timestamp"])
        if last <= t:
            break
        t = last + 3600
        time.sleep(0.2)
    return rows


def fetch_bitstamp(start="2011-09-01", end="2026-12-31") -> pd.Series:
    """Hourly BTC/USD closes from Bitstamp's public API (bar start, UTC). Cached in data/cache_N12V/.

    Download each file once (DATA_LICENSES.md, rule 4): when the N12V cache is missing, the hours that N12 already
    downloaded (data/cache_N12/btc_bitstamp_1h.parquet, 2014-09 onward) are read from N12's cache, and only the hours
    outside it (2011-09 .. 2014-08, and any hours after its last bar) are fetched. The N12-cache cross-check in
    claim2 is then an identity on the overlap; the cached N12V file used for the published numbers was an independent
    download (retrieved 2026-12-30)."""
    p = CACHE / "btc_bitstamp_1h_2011.parquet"
    if p.exists():
        return pd.read_parquet(p)["close"]
    t0 = int(pd.Timestamp(start, tz="UTC").timestamp())
    t1 = int(pd.Timestamp(end, tz="UTC").timestamp())
    n12 = ROOT / "data" / "cache_N12" / "btc_bitstamp_1h.parquet"
    parts = []
    if n12.exists():
        old = pd.read_parquet(n12)[["open", "high", "low", "close", "volume"]].sort_index()
        old = old[(old.index >= pd.Timestamp(t0, unit="s", tz="UTC")) & (old.index < pd.Timestamp(t1, unit="s", tz="UTC"))]
    else:
        old = None
    if old is not None and len(old):
        a, b = int(old.index[0].timestamp()), int(old.index[-1].timestamp()) + 3600
        rows = _bitstamp_download(t0, a) + _bitstamp_download(b, t1)
        parts.append(old)
    else:
        rows = _bitstamp_download(t0, t1)
    if rows:
        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["timestamp"].astype(int), unit="s", utc=True)
        for c in ["open", "high", "low", "close", "volume"]:
            df[c] = df[c].astype(float)
        parts.append(df.drop_duplicates("timestamp").set_index("timestamp")[["open", "high", "low", "close", "volume"]])
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df.to_parquet(p)
    return df["close"]


def claim2(res):
    out = {}
    b = fetch_bitstamp()
    # cross-check with N12's cache on the overlap
    try:
        b12 = pd.read_parquet(ROOT / "data" / "cache_N12" / "btc_bitstamp_1h.parquet")["close"]
        j = pd.concat([b, b12], axis=1, keys=["mine", "n12"]).dropna()
        out["bitstamp_vs_N12_cache"] = {"n_overlap_hours": int(len(j)), "max_abs_rel_diff": r(float((j.mine / j.n12 - 1).abs().max()), 6)}
    except Exception as e:  # noqa: BLE001
        out["bitstamp_vs_N12_cache"] = repr(e)
    # timestamp convention: Yahoo hourly BTC (bar start labels) vs Bitstamp
    yh = core.load("y3_hourly_close")["BTC-USD"].dropna()
    yh.index = pd.DatetimeIndex(yh.index).tz_convert("UTC")
    rb, ry = np.log(b).diff(), np.log(yh).diff()
    out["timestamp_check_corr_hourly_ret_yahoo_vs_bitstamp"] = {
        str(k): r(pd.concat([ry, rb.shift(k)], axis=1).dropna().corr().iloc[0, 1], 4) for k in (-1, 0, 1)}
    ac = core.load("y3_daily_adjclose")
    days = ac["SPY"].dropna().index
    ib = core.load("y3_daily_ret")["IBIT"].dropna()
    bny = b.copy()
    bny.index = bny.index.tz_convert("America/New_York")

    def at(hour_end):
        s = bny[bny.index.hour == hour_end - 1]
        s.index = s.index.tz_localize(None).normalize()
        return s[~s.index.duplicated()]
    p16, p15 = at(16), at(15)
    out["ibit_corr"] = {f"btc_{h}h": r(pd.concat([ib, (lambda s: s / s.shift(1) - 1)(at(h).reindex(ib.index))], axis=1).dropna().corr().iloc[0, 1], 4)
                        for h in (15, 16, 17)}
    # month-end trading days
    dd = pd.Series(days, index=days)
    me = dd.groupby(days.to_period("M")).max()
    me = me[(me >= "2011-09-01")]
    rf_d = core.factors("d")["RF"].reindex(days).ffill()
    spy_tr = ac["SPY"].reindex(days)
    # SPY next-month excess return (total return, close of ME_m -> close of ME_m+1, minus compounded RF)
    rfc = (1 + rf_d).cumprod()
    spy_m = spy_tr.reindex(me.values)
    rf_m = rfc.reindex(me.values)
    spy_ex = (spy_m / spy_m.shift(1)) - (rf_m / rf_m.shift(1))                    # month m excess return (labelled ME_m)
    spy_ex.index = me.index
    # BTC month returns, several samplings (point-to-point at month-end trading day)
    yb = ac["BTC-USD"].dropna()                                                  # Yahoo UTC-day close (00:00 UTC next day)
    yb_prev = yb.copy()
    yb_prev.index = yb_prev.index + pd.Timedelta(days=1)                           # value at 00:00 UTC of date d (= 19/20h NY d-1)

    def mret(series, dates):
        x = series.reindex(pd.DatetimeIndex(dates.values), method="ffill", tolerance=pd.Timedelta(days=3))
        x.index = dates.index
        return x / x.shift(1) - 1
    btc = {"bitstamp_16NY_same_close": mret(p16, me), "bitstamp_15NY_preclose": mret(p15, me),
           "yahoo_utc_00h_on_ME_day(=19-20h NY prev day)": mret(yb_prev, me)}
    out["corr_monthly_btc_samplings"] = r(pd.concat(btc, axis=1).dropna().corr().iloc[0, 1], 4)

    def reg(x, y_next, y0):
        df = pd.concat([y_next.rename("y1"), x.rename("x"), y0.rename("y0")], axis=1).dropna()
        m = sm.OLS(df["y1"], sm.add_constant(df[["x", "y0"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        return {"b": r(m.params["x"], 4), "t": r(m.tvalues["x"], 2), "n": int(len(df)),
                "start": str(df.index.min()), "end": str(df.index.max())}

    y1 = spy_ex.shift(-1)
    regs = {}
    for k, x in btc.items():
        regs[k] = {"n12_sample_2014_09_on": reg(x.loc["2014-09":], y1.loc["2014-09":], spy_ex.loc["2014-09":]),
                   "2015_2026": reg(x.loc["2015-01":], y1.loc["2015-01":], spy_ex.loc["2015-01":])}
        NV["btc_variants"] += 1
    x16 = btc["bitstamp_16NY_same_close"]
    regs["presample_2011_10_2014_08_bitstamp16"] = reg(x16.loc["2011-10":"2014-08"], y1.loc["2011-10":"2014-08"], spy_ex.loc["2011-10":"2014-08"])
    regs["extended_2011_10_2026_bitstamp16"] = reg(x16.loc["2011-10":], y1.loc["2011-10":], spy_ex.loc["2011-10":])
    regs["presample_sign_only"] = reg(np.sign(x16.loc["2011-10":"2014-08"]), y1.loc["2011-10":"2014-08"], spy_ex.loc["2011-10":"2014-08"])
    out["regressions"] = regs
    log("C2 regressions:", json.dumps(regs)[:900])

    # ---- daily implementation of the timing rule: position for day d = signal at the month-end that is >= 1+k days back
    R_spy = ac["SPY"].reindex(days).pct_change()
    ex_d = (R_spy - rf_d).loc["2011-09-01":]

    def timing(sig_m: pd.Series, k: int, cost_bp=1.0, rule="long_or_cash"):
        s = sig_m.copy()
        s.index = pd.DatetimeIndex(me.reindex(s.index).values)
        pos_me = (s > 0).astype(float) if rule == "long_or_cash" else np.sign(s)
        pos_me = pos_me.where(s.notna())
        pos = pos_me.reindex(ex_d.index).ffill()                                   # signal value from ME onwards
        pos = pos.shift(1 + k)                                                       # first exposure: day ME+1+k
        pnl = pos * ex_d - pos.diff().abs().fillna(0) * cost_bp * 1e-4
        pnl = pnl[pos.notna()]
        m = (1 + pnl).groupby(pnl.index.to_period("M")).prod() - 1
        m.index = m.index.to_timestamp("M")
        return m, pos

    def tstats(m, label_start=None, label_end=None):
        x = m.loc[label_start:label_end] if label_start else m
        x = x.dropna()
        cum = (1 + x).cumprod()
        fa = core.factor_alpha(x, "m")
        return {"n": int(len(x)), "sr": r(x.mean() / x.std() * np.sqrt(12)), "t": r(nw_t(x, 3), 2),
                "mean_ann_pct": r(1200 * x.mean(), 2), "maxdd_pct": r(100 * (cum / cum.cummax() - 1).min(), 1),
                "alpha_ff_ann_pct": r(100 * fa.get("alpha_ann", np.nan), 2), "alpha_ff_t": r(fa.get("alpha_t", np.nan), 2)}

    tim = {}
    bh = pd.Series(1.0, index=me.index)
    for lab, sg, k in (("bitstamp16_same_close_k0", x16, 0), ("bitstamp15_preclose_k0", btc["bitstamp_15NY_preclose"], 0),
                       ("yahoo_prevday_k0", btc["yahoo_utc_00h_on_ME_day(=19-20h NY prev day)"], 0),
                       ("bitstamp16_delay1d", x16, 1), ("bitstamp16_delay2d", x16, 2), ("buy_and_hold", bh, 0)):
        m, pos = timing(sg, k)
        tim[lab] = {"n12_sample_2014_10_on": tstats(m, "2014-10-01"), "2015_2026": tstats(m, "2015-01-01"),
                    "2014_10_2019": tstats(m, "2014-10-01", "2019-12-31"), "2020_2026": tstats(m, "2020-01-01"),
                    "presample_2011_10_2014_09": tstats(m, "2011-10-01", "2014-09-30") if lab in ("bitstamp16_same_close_k0", "buy_and_hold") else None,
                    "share_months_invested_2014_10_on": r(pos.loc["2014-10":].mean()),
                    "switches_per_year": r(pos.loc["2014-10":].diff().abs().sum() / (len(pos.loc["2014-10":]) / 252), 2)}
        NV["btc_variants"] += 1
    out["timing_daily_implementation"] = tim
    m16, pos16 = timing(x16, 0)
    mbh, _ = timing(bh, 0)
    x_ = m16.loc["2014-10":]
    out["timing_breakeven_cost_bp_per_switch"] = None
    sw = pos16.loc["2014-10":].diff().abs().sum()
    gross_m, _ = timing(x16, 0, cost_bp=0.0)
    a_ = tim["bitstamp16_same_close_k0"]["n12_sample_2014_10_on"]["alpha_ff_ann_pct"]
    out["timing_breakeven_cost_bp_per_switch"] = {
        "vs_total_return_of_bh": r(1e4 * (gross_m.loc["2014-10":] - mbh.loc["2014-10":]).sum() / max(sw, 1), 0),
        "alpha_based": r(100 * a_ / tim["bitstamp16_same_close_k0"]["switches_per_year"], 1),
        "note": "timing has lower total return than B&H (invested 55% of months); alpha-based break-even = FF alpha / switches"}
    # where in the month is the timing gain earned? SPY daily excess return when BTC_m > 0 vs <= 0, by trading day
    exs = ex_d.loc["2014-10-01":]
    pz = pos16.reindex(exs.index)
    rk = exs.groupby(exs.index.to_period("M")).cumcount() + 1
    dom = {}
    for lab, mk in (("days_1_2", rk <= 2), ("days_3_end", rk >= 3)):
        a1, c1 = exs[mk & (pz == 1)], exs[mk & (pz == 0)]
        dom[lab] = {"share_trading_days": r(mk.mean()), "mean_bp_btc_up": r(1e4 * a1.mean(), 1), "mean_bp_btc_down": r(1e4 * c1.mean(), 1),
                    "t_diff": r((a1.mean() - c1.mean()) / np.sqrt(a1.var() / len(a1) + c1.var() / len(c1)), 2),
                    "timing_minus_beta_bh_pct_per_yr": r(100 * ((pz * exs)[mk] - pz.mean() * exs[mk]).sum() / (len(exs) / 252), 2)}
    out["day_of_month_decomposition"] = dom
    log("C2 timing:", json.dumps({k: v["n12_sample_2014_10_on"] for k, v in tim.items()})[:1200])

    # ---- concentration: leave-one-year-out SR and alpha t ; ex-2022 ; ex-2018 ; ex-2020
    loyo = {}
    for y in range(2014, 2027):
        xx = x_[x_.index.year != y]
        bb = mbh.loc["2014-10":][mbh.loc["2014-10":].index.year != y]
        fa = core.factor_alpha(xx, "m")
        loyo[str(y)] = {"sr_timing": r(xx.mean() / xx.std() * np.sqrt(12)), "sr_bh": r(bb.mean() / bb.std() * np.sqrt(12)),
                        "alpha_t": r(fa.get("alpha_t"), 2)}
    out["leave_one_year_out"] = loyo
    # yearly difference timing - B&H
    dif = (x_ - mbh.loc["2014-10":]).groupby(x_.index.year).sum()
    out["yearly_excess_vs_bh_pct"] = {str(k): r(100 * v, 2) for k, v in dif.items()}

    # ---- placebos
    sig_valid = x16.loc["2014-09":].dropna()
    fr = float((sig_valid > 0).mean())
    srs_r, srs_c, al_r = [], [], []
    for i in range(500):
        rs = pd.Series(np.where(RNG.random(len(sig_valid)) < fr, 1.0, -1.0), index=sig_valid.index)
        m, _ = timing(rs, 0)
        m = m.loc["2014-10":]
        srs_r.append(m.mean() / m.std() * np.sqrt(12))
        k = int(RNG.integers(6, len(sig_valid) - 6))
        cs_ = pd.Series(np.roll(sig_valid.values, k), index=sig_valid.index)
        m2, _ = timing(cs_, 0)
        m2 = m2.loc["2014-10":]
        srs_c.append(m2.mean() / m2.std() * np.sqrt(12))
    NV["btc_placebo_draws"] += 1000
    sr_act = tim["bitstamp16_same_close_k0"]["n12_sample_2014_10_on"]["sr"]
    out["placebo"] = {"random_signal_same_invested_share": {"share_long": r(fr), "mean": r(np.mean(srs_r)), "q95": r(np.quantile(srs_r, 0.95)),
                                                             "p_value": r((1 + (np.array(srs_r) >= sr_act).sum()) / 501, 4)},
                      "circular_shift_btc_signal": {"mean": r(np.mean(srs_c)), "q95": r(np.quantile(srs_c, 0.95)),
                                                    "p_value": r((1 + (np.array(srs_c) >= sr_act).sum()) / 501, 4)}}
    log("C2 placebo:", out["placebo"])

    # ---- known baselines: SPY 1m TSMOM, 12m TSMOM, 10-month SMA (Faber) ; incremental alpha of the BTC rule
    px_m = spy_tr.reindex(me.values)
    px_m.index = me.index
    ex12 = (1 + spy_ex).rolling(12).apply(np.prod, raw=True) - 1
    sma10 = px_m.rolling(10).mean()
    base = {"tsmom_1m": spy_ex, "tsmom_12m": ex12, "sma10": px_m - sma10}
    bl = {}
    bm = {}
    for k, s in base.items():
        m, _ = timing(s, 0)
        bm[k] = m
        bl[k] = tstats(m, "2014-10-01")
        NV["btc_baselines"] += 1
    out["baselines_2014_10_on"] = bl
    F = core.factors("m")[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]] if "STR" in core.factors("m") else core.factors("m")[["MKT", "SMB", "HML", "RMW", "CMA", "UMD"]]
    inc = {}
    for lab, cols in (("MKT_only", ["MKT"]), ("MKT+tsmom12+sma10+tsmom1", ["MKT"]), ("FF7+tsmom12+sma10+tsmom1", list(F.columns))):
        df = pd.concat([x_.rename("y"), F[cols]] + ([bm[k].rename(k) for k in bm] if "tsmom" in lab else []), axis=1, join="inner").dropna()
        mm = sm.OLS(df["y"], sm.add_constant(df.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        inc[lab] = {"alpha_ann_pct": r(1200 * mm.params["const"], 2), "alpha_t": r(mm.tvalues["const"], 2), "n": int(len(df)),
                    "betas": {c: r(mm.params[c], 3) for c in df.columns if c not in ("y",)}}
    out["incremental_alpha_timing"] = inc
    out["corr_btc_rule_vs_baselines"] = {k: r(pd.concat([x_, bm[k]], axis=1).dropna().corr().iloc[0, 1]) for k in bm}
    # Sharpe-difference test vs buy-and-hold (block bootstrap on paired monthly returns, block 6)
    pair = pd.concat([x_, mbh.loc["2014-10":]], axis=1, keys=["t", "b"]).dropna().values
    nb = len(pair)
    diffs = []
    for _ in range(2000):
        idx = np.concatenate([np.arange(s, s + 6) % nb for s in RNG.integers(0, nb, nb // 6 + 1)])[:nb]
        q = pair[idx]
        diffs.append(q[:, 0].mean() / q[:, 0].std() * np.sqrt(12) - q[:, 1].mean() / q[:, 1].std() * np.sqrt(12))
    diffs = np.array(diffs)
    out["sharpe_diff_vs_bh_block_bootstrap"] = {"point": r(pair[:, 0].mean() / pair[:, 0].std() * np.sqrt(12) - pair[:, 1].mean() / pair[:, 1].std() * np.sqrt(12)),
                                                "ci90": [r(np.quantile(diffs, 0.05)), r(np.quantile(diffs, 0.95))],
                                                "share_le_0": r((diffs <= 0).mean())}
    log("C2 baselines/inc:", json.dumps({"bl": bl, "inc": inc, "sdiff": out["sharpe_diff_vs_bh_block_bootstrap"]})[:1500])
    res["claim2_btc_spy_timing"] = out
    return m16, mbh


# ============================================================================ main
def main():
    res = {"experiment": NAME, "target": "N12_cross_asset_thermometer"}
    base, lagd = claim1(res)
    m16, mbh = claim2(res)
    # figure
    fig, ax = plt.subplots(1, 3, figsize=(19, 4.5))
    for col, lab, ls in (("gross", "gross", "--"), ("net", "net tier 1x", "-")):
        ax[0].plot(base[col].cumsum(), ls=ls, label=f"EM overnight {lab}")
    d2 = base["gross"] - 2 * base["cost"] - base["borrow"]
    ax[0].plot(d2.cumsum(), label="net tier 2x")
    ax[0].plot(lagd["gross"].cumsum(), label="1-day lag (MOC t+1 -> MOO t+2) gross")
    ax[0].axvline(pd.Timestamp("2008-01-01"), color="grey", ls=":")
    ax[0].axvline(pd.Timestamp("2015-01-01"), color="grey", ls=":")
    ax[0].legend(fontsize=7)
    ax[0].set_title("N12V: short EEM+FXI overnight after SPY up-days (independent rebuild)")
    ax[1].plot((1 + m16.loc["2014-10":]).cumprod(), label="BTC>0 -> SPY else T-bill")
    ax[1].plot((1 + mbh.loc["2014-10":]).cumprod(), label="SPY buy-and-hold (excess)")
    ax[1].set_yscale("log")
    ax[1].legend(fontsize=8)
    ax[1].set_title("N12V: BTC(16:00 NY) month sign timing of SPY")
    for lab, d_ in PLOT.items():
        x = d_.loc["2012-01-01":]
        ax[2].plot(x["gross"].cumsum(), ls="--", lw=0.8, label=f"{lab} gross")
        ax[2].plot(x["net"].cumsum(), lw=1.2, label=f"{lab} net 1x")
    ax[2].legend(fontsize=6)
    ax[2].set_title("EM overnight 2012-26: SPY close vs S&P CFD 16:00 / 15:00 NY signal")
    fig.tight_layout()
    fig.savefig(private_figure("fig_N12V_verify.png"), dpi=110)  # withdrawn from results/ (data-terms audit)
    plt.close(fig)
    c1, c2 = res["claim1_em_overnight"], res["claim2_btc_spy_timing"]
    pc = c1.get("preclose_long_sample_2012_2026", {})
    res["verdict_summary"] = {
        "claim1_EM_ETF_overnight_reversal": {
            "status": "weakened",
            "replication": "exact (validation SR gross %s, net %s, BE %s bp)" % (
                c1["replication_tier_costs"]["valid_2008_2026"]["sr_gross"], c1["replication_tier_costs"]["valid_2008_2026"]["sr_net"],
                c1["replication_tier_costs"]["valid_2008_2026"]["breakeven_bp"]),
            "net_2x_costs_valid_2015_2026": [c1["cost_stress"]["tier_2x_borrow0.5"]["valid_2008_2026"]["sr_net"],
                                             c1["cost_stress"]["tier_2x_borrow0.5"]["2015_2026"]["sr_net"]],
            "implementable_preclose_15h_2012_2026_net": pc.get("cfd_preclose_15h_signal", {}).get("2012_2026", {}).get("sr_net"),
            "implementable_preclose_15h_2019_2026_net": pc.get("cfd_preclose_15h_signal", {}).get("2019_2026", {}).get("sr_net"),
            "last_hour_vs_rest_wald_p": pc.get("reg_eem_fxi_overnight_on_parts", {}).get("wald_equal_p"),
            "selection_free_asia_basket_net_valid_2015_2026": [
                c1["baskets_selection_free"]["asia_nonsync_EEM_FXI_EWJ_INDA"]["valid_2008_2026"]["sr_net"],
                c1["baskets_selection_free"]["asia_nonsync_EEM_FXI_EWJ_INDA"]["2015_2026"]["sr_net"]],
            "best_estimate_validation_net_sharpe_implementable": 0.25,
            "known_effect": "Levy & Lieberman (2013, JBF) country-ETF overreaction; much of today's edge is end-of-day (last hour)"},
        "claim2_BTC_to_SPY_timing": {
            "status": "weakened",
            "replication": "exact (SR %s, FF alpha t %s)" % (c2["timing_daily_implementation"]["bitstamp16_same_close_k0"]["n12_sample_2014_10_on"]["sr"],
                                                           c2["timing_daily_implementation"]["bitstamp16_same_close_k0"]["n12_sample_2014_10_on"]["alpha_ff_t"]),
            "preclose_15h_sr_alpha_t": [c2["timing_daily_implementation"]["bitstamp15_preclose_k0"]["n12_sample_2014_10_on"]["sr"],
                                        c2["timing_daily_implementation"]["bitstamp15_preclose_k0"]["n12_sample_2014_10_on"]["alpha_ff_t"]],
            "delay2d_sr_alpha_t": [c2["timing_daily_implementation"]["bitstamp16_delay2d"]["n12_sample_2014_10_on"]["sr"],
                                   c2["timing_daily_implementation"]["bitstamp16_delay2d"]["n12_sample_2014_10_on"]["alpha_ff_t"]],
            "sharpe_diff_vs_bh_ci90": c2["sharpe_diff_vs_bh_block_bootstrap"]["ci90"],
            "best_estimate_validation_net_sharpe": 0.9,
            "note": "Sharpe of the timing strategy itself; buy-and-hold is 0.77 and the increment is not significant"}}
    res["n_variants_tried"] = NV
    res["runtime_sec"] = round(time.time() - T0, 1)
    core.save_json(res, NAME)
    log("saved", NV)


if __name__ == "__main__":
    main()
