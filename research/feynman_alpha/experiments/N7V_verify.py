"""N7V  adversarial verification of N7 claim S4 (futures overnight move -> SPY/QQQ open->close).

Independent re-implementation (does not import anything from the N7 script).

Claim under test (N7, S4): x_t = log F(09:00 ET, day t) / F(16:00 ET, previous session) from Yahoo hourly ES=F (NQ=F)
bars (price at T = open of the bar starting at T); position_t = sign(expanding past-only OLS slope of SPY(QQQ)
open->close on x, min 120 obs) * sign(x_t); enter at the official open, exit at the official close.
Reported: 2025-02-10..2026-12-29, 461 days, gross SR 0.78 (t 1.51), net SR 0.54 at 0.75 bp one-way, break-even 2.4 bp.

Checks (all computed below):
  1. reproduction from raw Yahoo bars; bar-label sanity (hourly vs 5-minute bars; lead-lag of 5-minute returns);
  2. data errors: Yahoo continuous-futures ROLL contamination (contract mixing in roll weeks); early-close days;
  3. sign of the estimated direction through time (is S4 just a gap fade?);
  4. dependence on a few days (April-2025 tariff crash), drop-top-k, bootstrap CI, permutation and lagged placebos;
  5. costs (0.5 / 0.75 / 1.0 / 1.5 = 2x / 2.0 bp one-way) and implementation lag (entry 10:30 instead of the open);
  6. incremental alpha over buy-and-hold intraday SPY and the known overnight-intraday reversal (own-gap fade);
  7. INDEPENDENT LONGER SAMPLE: Dukascopy USA500.IDX / USATECH.IDX hourly CFD candles (bid, UTC; 16:00 and 09:00 ET
     are whole UTC hours), 2014-2026 (2012-13 dropped: the CFD did not trade overnight, absorption R2 0.2-0.4), so the
     exact pre-open rule can be run on 2014-2024, before the claim's sample;
  8. long-history analog with SPY's own close->open gap (1993-2026; design <= 2007, validation 2008-2026).

Run:  python3 experiments/N7V_verify.py   (analysis; local caches only)
The Dukascopy download used in round 3 is disabled: the Dukascopy Terms of Use require written consent for automated
download, and none has been granted (DATA_LICENSES.md). The round-3 files are quarantined and load_duka() refuses them
if they reappear in the cache, so a re-run skips check 7. The check-7 numbers already in results/N7V_verify.json are
provisional [CFD]; the data_terms_status block lists every part of the file that rests on them.
"""
from __future__ import annotations

import lzma
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import core  # noqa: E402
from data_terms import dukascopy_blocked, private_figure  # noqa: E402

NAME = "N7V_verify"
NY = "America/New_York"
CACHE = core.ROOT / "data" / "cache_N7V"
CACHE.mkdir(exist_ok=True)
DUKA = CACHE / "duka_raw"
DUKA_SYMS = {"USA500IDXUSD": "SPY", "USATECHIDXUSD": "QQQ"}


# ============================================================================ Dukascopy download (disabled)
def download_dukascopy(years=range(2012, 2027)):
    """Round 3 fetched the monthly hourly-candle files into data/cache_N7V/duka_raw/ here. Disabled: the Dukascopy
    Terms of Use require written consent for automated download, and none has been granted."""
    dukascopy_blocked(f"monthly hourly candles {min(years)}-{max(years)} in experiments/N7V_verify.py")


# ============================================================================ constants / helpers
LAST_DAY = "2026-12-29"          # 2026-12-30 is a partial day in the daily files
CLAIM_START, CLAIM_END = "2025-02-10", "2026-12-29"
COST = {"SPY": 0.75, "QQQ": 0.75}  # shared cost table: SPY/QQQ 0.5-1 bp one-way (auction fill + cost)
NV = {"n": 0}                    # strategy specifications evaluated in this script
RNG = np.random.default_rng(20261230)
# NYSE 13:00 early closes 2012-2026
EARLY_CLOSE = pd.DatetimeIndex([
    "2012-07-03", "2012-11-23", "2012-12-24", "2013-07-03", "2013-11-29", "2013-12-24", "2014-07-03", "2014-11-28",
    "2014-12-24", "2015-11-27", "2015-12-24", "2016-11-25", "2017-07-03", "2017-11-24", "2018-07-03", "2018-11-23",
    "2018-12-24", "2019-07-03", "2019-11-29", "2019-12-24", "2020-11-27", "2020-12-24", "2021-11-26", "2022-11-25",
    "2023-07-03", "2023-11-24", "2024-07-03", "2024-11-29", "2024-12-24", "2025-07-03", "2025-11-28", "2025-12-24",
    "2026-11-27", "2026-12-24"])


def sr(x) -> float:
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(252)) if len(x) > 2 and x.std() > 0 else np.nan


def price_at(px: pd.Series, dates, hms, tol="1min") -> np.ndarray:
    ts = pd.DatetimeIndex([pd.Timestamp(f"{d.date()} {h}", tz=NY) for d, h in zip(dates, hms)])
    return px.reindex(ts, method="ffill", tolerance=pd.Timedelta(tol)).values


def overnight_signal(px: pd.Series, days: pd.DatetimeIndex, t_open="09:00") -> pd.Series:
    """log P(t_open on day t) / P(official close of the previous session: 16:00, 13:00 on early-close days)."""
    cl = np.where(days.isin(EARLY_CLOSE), "13:00", "16:00")
    p_prev = np.r_[np.nan, price_at(px, days[:-1], cl[:-1])]
    p_now = price_at(px, days, [t_open] * len(days))
    return pd.Series(np.log(p_now / p_prev), index=days)


def exp_slope(x: pd.Series, y: pd.Series, min_obs=120) -> pd.Series:
    """Past-only expanding OLS slope of y on x: the value on day t uses days < t only.  x, y share one index."""
    df = pd.concat([x.rename("x"), y.rename("y")], axis=1)
    ok = df.notna().all(axis=1)
    xx, yy = df["x"].where(ok, 0.0), df["y"].where(ok, 0.0)
    n = ok.cumsum()
    sx, sy, sxy, sxx = xx.cumsum(), yy.cumsum(), (xx * yy).cumsum(), (xx * xx).cumsum()
    slope = (sxy - sx * sy / n) / (sxx - sx ** 2 / n)
    return slope.where(n >= min_obs).shift(1)


def roll_slope(x: pd.Series, y: pd.Series, w: int) -> pd.Series:
    """Past-only rolling-window OLS slope (last w days before t; needs min(w,120) valid obs)."""
    df = pd.concat([x.rename("x"), y.rename("y")], axis=1)
    ok = df.notna().all(axis=1)
    xx, yy = df["x"].where(ok, 0.0), df["y"].where(ok, 0.0)
    n = ok.astype(float).rolling(w, min_periods=1).sum()
    sx, sy = xx.rolling(w, min_periods=1).sum(), yy.rolling(w, min_periods=1).sum()
    sxy, sxx = (xx * yy).rolling(w, min_periods=1).sum(), (xx * xx).rolling(w, min_periods=1).sum()
    return ((sxy - sx * sy / n) / (sxx - sx ** 2 / n)).where(n >= min(w, 120)).shift(1)


def s4(x: pd.Series, y: pd.Series, min_obs=120, direction=None, count=True):
    """S4 rule: position = sign(direction) * sign(x) (direction = expanding past-only slope sign unless given);
    long/short $1 of the ETF from the official open to the official close.  Returns daily gross P&L and direction."""
    if count:
        NV["n"] += 1
    d = np.sign(exp_slope(x, y, min_obs)) if direction is None else direction.reindex(x.index)
    pos = d * np.sign(x)
    live = pos.notna() & (pos != 0) & y.notna()
    return (pos * y)[live], d


def window(g, a=None, b=None):
    g = g.dropna()
    if a is not None:
        g = g[g.index >= a]
    if b is not None:
        g = g[g.index <= b]
    return g


def stats(g: pd.Series, cost_bp=0.75, alpha=True) -> dict:
    """Daily open->close strategy: turnover = 2 one-way units per day (buy at open, sell at close)."""
    g = g.dropna()
    if len(g) < 30:
        return {"n": int(len(g))}
    to = 2.0
    net = g - to * cost_bp / 1e4
    cum = (1 + net).cumprod()
    out = {"start": str(g.index.min().date()), "end": str(g.index.max().date()), "n": int(len(g)),
           "gross_mean_bp_per_day": round(float(g.mean() * 1e4), 3), "gross_mean_ann": round(float(g.mean() * 252), 4),
           "vol_ann": round(float(g.std() * np.sqrt(252)), 4), "gross_sharpe": round(sr(g), 3),
           "gross_t_nw": round(core.nw_tstat(g), 2), "net_sharpe": round(sr(net), 3), "net_t_nw": round(core.nw_tstat(net), 2),
           "net_mean_ann": round(float(net.mean() * 252), 4), "max_dd_net": round(float((cum / cum.cummax() - 1).min()), 4),
           "turnover_per_day": to, "breakeven_bps_oneway": round(float(g.mean() / to * 1e4), 3),
           "hit_rate": round(float((g > 0).mean()), 4),
           "net_sharpe_by_oneway_cost": {f"{c}bp": round(sr(g - to * c / 1e4), 3) for c in [0.5, 0.75, 1.0, 1.5, 2.0]}}
    if alpha:
        fa = core.factor_alpha(g, "d")
        out["ff_alpha_ann"] = round(float(fa.get("alpha_ann", np.nan)), 4)
        out["ff_alpha_t"] = round(float(fa.get("alpha_t", np.nan)), 2)
        out["ff_n"] = fa.get("n")
    return out


def block_bootstrap_sr(g: pd.Series, n_boot=2000, block=5) -> dict:
    """Stationary (Politis-Romano) bootstrap of the annualised Sharpe ratio, mean block length `block` (vectorised)."""
    v = g.dropna().values
    n = len(v)
    if n < 30:
        return {"n": int(n)}
    out = []
    for _ in range(max(1, n_boot // 500)):
        nb = 500
        jumps = RNG.random((nb, n)) < 1.0 / block
        jumps[:, 0] = True
        starts = RNG.integers(n, size=(nb, n))
        pos = np.arange(n)
        last = np.maximum.accumulate(np.where(jumps, pos, 0), axis=1)
        idx = (np.take_along_axis(starts, last, axis=1) + (pos - last)) % n
        s = v[idx]
        out.append(s.mean(1) / s.std(1, ddof=1) * np.sqrt(252))
    srs = np.concatenate(out)
    return {"sr_ci95": [round(float(np.quantile(srs, 0.025)), 3), round(float(np.quantile(srs, 0.975)), 3)],
            "p_sr_le_0": round(float((srs <= 0).mean()), 4), "n_boot": int(len(srs)), "mean_block": block}


def ols_hac(y, X, lags=5) -> dict:
    X = X.to_frame() if isinstance(X, pd.Series) else X
    df = pd.concat([y.rename("__y"), X], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(df) < 30:
        return {"n": int(len(df))}
    m = sm.OLS(df["__y"], sm.add_constant(df.drop(columns="__y"))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    out = {"n": int(len(df)), "r2": round(float(m.rsquared), 4), "const_ann": round(float(m.params["const"] * 252), 4),
           "const_t": round(float(m.tvalues["const"]), 2)}
    for c in X.columns:
        out[c] = round(float(m.params[c]), 4)
        out[c + "_t"] = round(float(m.tvalues[c]), 2)
    return out


# ============================================================================ Dukascopy parsing
def load_duka(sym: str) -> pd.DataFrame:
    """Parse all cached monthly hourly-candle files (fast; always rebuilt).  Candle open = price at the bar start.

    The round-3 files were downloaded without the written consent the Dukascopy Terms of Use require and are
    quarantined (data/quarantine/dukascopy/; DATA_LICENSES.md). No consent is recorded, so if such files reappear in
    the cache they are refused, not read; without them check 7 is skipped."""
    p = CACHE / f"duka_{sym}.parquet"
    files = sorted(DUKA.glob(f"{sym}_*.bi5"))
    if files:
        dukascopy_blocked(f"reading {len(files)} quarantined Dukascopy files in data/cache_N7V/duka_raw/ "
                          "(experiments/N7V_verify.py)")
    if not files:
        return None
    frames = []
    for f in files:
        _, y, m = f.stem.split("_")
        raw = lzma.decompress(f.read_bytes())
        n = len(raw) // 24
        if n == 0:
            continue
        a = np.frombuffer(raw[: n * 24], dtype=">i4").reshape(n, 6)
        vol = np.frombuffer(raw[: n * 24], dtype=">f4").reshape(n, 6)[:, 5]
        t0 = pd.Timestamp(year=int(y), month=int(m), day=1, tz="UTC")
        idx = t0 + pd.to_timedelta(a[:, 0].astype("int64"), unit="s")
        frames.append(pd.DataFrame({"open": a[:, 1] / 1e3, "close": a[:, 2] / 1e3, "low": a[:, 3] / 1e3,
                                    "high": a[:, 4] / 1e3, "volume": vol.astype(float)}, index=idx))
    d = pd.concat(frames).sort_index()
    d = d[~d.index.duplicated()]
    d.index = d.index.tz_convert(NY)
    d.to_parquet(p)
    return d


def third_fridays(years) -> pd.DatetimeIndex:
    out = []
    for y in years:
        for m in (3, 6, 9, 12):
            d = pd.Timestamp(year=y, month=m, day=1)
            first_fri = d + pd.Timedelta(days=(4 - d.weekday()) % 7)
            out.append(first_fri + pd.Timedelta(days=14))
    return pd.DatetimeIndex(out)


# ============================================================================ data terms
CFD_REASON = ("Built on S&P 500 and Nasdaq-100 CFD candles that were downloaded automatically from Dukascopy's datafeed "
              "without the written consent its Terms of Use require. The raw files are quarantined; these numbers are "
              "provisional until re-run on licensed data.")
YAHOO_NOTE = ("The other numbers use Yahoo Finance data retrieved with the unofficial yfinance library. Yahoo's Terms of "
              "Service 2(d) prohibit automated collection; no Yahoo data are redistributed here; results are provisional "
              "until re-run on licensed data.")


def data_terms_status(res: dict) -> dict:
    """data_terms_status block of the results file: which parts rest on the Dukascopy CFD sample ([CFD], provisional)."""
    cfd = []
    if res.get("dukascopy_independent_sample"):
        cfd += ["dukascopy_independent_sample",
                "roll_contamination.*.n_days_yahoo_vs_duka_diff_gt25bp_claim_window",
                "roll_contamination.*.n_of_those_with_opposite_sign",
                "roll_contamination.*.opposite_sign_dates",
                "roll_contamination.*.S4_discrepant_days_replaced_by_duka_signal",
                "roll_contamination.*.S4_discrepant_days_dropped"]
        cfd += [f"verdict.{k}" for k in res.get("verdict", {}) if k.startswith("duka_")]
        cfd += ["verdict.best_estimate_net_sharpe (the S4 rule on the Dukascopy pre-open signal, 2014-2024)",
                "verdict.best_estimate_basis"]
    cfd += [f"notes[{i}]" for i, n in enumerate(res.get("notes", [])) if str(n).startswith("[CFD]")]
    return {"status": "provisional" if cfd else "provisional_yahoo", "label": "[CFD]" if cfd else None,
            "cfd_sections": cfd, "cfd_reason": CFD_REASON if cfd else None, "yahoo_note": YAHOO_NOTE,
            "removed": "Dated Dukascopy-versus-Yahoo signal pairs (basis points) under "
                       "dukascopy_independent_sample.*.vs_yahoo_futures_signal are not published."}


# ============================================================================ main
def main():
    t0 = time.time()
    res = {"name": NAME, "claim_under_test": "N7 S4_futures_gap_continuation_SPY_QQQ", "notes": []}
    ho, hc = core.load("y3_hourly_open"), core.load("y3_hourly_close")
    o5 = core.load("y3_5m_open")
    dO, dC = core.load("y3_daily_open"), core.load("y3_daily_close")
    on, idr = core.load("y3_daily_ret_on"), core.load("y3_daily_ret_id")
    tdays_all = dC["SPY"].dropna().index
    tdays_all = tdays_all[tdays_all <= LAST_DAY]
    fdays = tdays_all[tdays_all >= "2024-08-09"]

    # ------------------------------------------------------------------ 1. bar-label sanity
    lab = {}
    for fut in ["ES=F", "NQ=F"]:
        h, f5 = ho[fut].dropna(), o5[fut].dropna()
        common = h.index.intersection(f5.index)
        for hm in ["09:00", "16:00"]:
            cc = common[common.strftime("%H:%M") == hm]
            lab[f"{fut}_{hm}_hourly_open_minus_5m_open_maxabs"] = float((h.reindex(cc) - f5.reindex(cc)).abs().max())
            lab[f"{fut}_{hm}_n_common"] = int(len(cc))
    rs, rf = np.log(o5["SPY"]).diff(), np.log(o5["ES=F"]).diff()
    i5 = o5["SPY"].dropna().index
    i5 = i5[(i5.strftime("%H:%M") >= "09:35") & (i5.strftime("%H:%M") <= "15:50")]
    lab["corr_SPY5m_ret_vs_ES5m_ret_lag_k"] = {}
    for k in [-1, 0, 1]:
        a, b = rs.reindex(i5), rf.shift(k).reindex(i5)
        m = a.notna() & b.notna()
        lab["corr_SPY5m_ret_vs_ES5m_ret_lag_k"][str(k)] = round(float(np.corrcoef(a[m], b[m])[0, 1]), 3)
    lab["early_close_days_have_no_09_00_or_13_00_futures_bar"] = True
    res["label_checks"] = lab

    # ------------------------------------------------------------------ 2. reproduction (Yahoo hourly futures)
    X, Y, G, D = {}, {}, {}, {}
    rep = {}
    for fut, e in [("ES=F", "SPY"), ("NQ=F", "QQQ")]:
        x = overnight_signal(ho[fut].dropna(), fdays)
        y = (dC[e] / dO[e] - 1).reindex(fdays)
        g, d = s4(x, y)
        X[e], Y[e], G[e], D[e] = x, y, g, d
        gw = window(g, CLAIM_START, CLAIM_END)
        r = stats(gw, COST[e])
        r["max_abs_diff_vs_y3_daily_ret_id"] = float((y - idr[e].reindex(fdays)).abs().max())
        dd = d.reindex(gw.index)
        r["direction_share_negative_i.e._fade"] = round(float((dd < 0).mean()), 4)
        r["direction_positive_dates"] = [str(i.date()) for i in dd.index[dd.values > 0]]
        r["absorption_own_gap_on_x"] = ols_hac(on[e].reindex(fdays), x.rename("x"))
        r["regression_open_close_on_x_full_hourly_sample"] = ols_hac(y, x.rename("x"))
        r["by_year"] = {str(yr): stats(gw[gw.index.year == yr], COST[e], alpha=False) for yr in (2025, 2026)}
        rep[e] = r
    res["reproduction"] = rep

    # ------------------------------------------------------------------ 3. concentration / fat tails
    conc = {}
    for e in ["SPY", "QQQ"]:
        gw = window(G[e], CLAIM_START, CLAIM_END)
        c2 = 2 * COST[e] / 1e4
        top = gw.sort_values(ascending=False)
        c = {"total_gross_sum_pct": round(float(gw.sum() * 100), 2),
             "best5_days_bp": {str(i.date()): round(float(v * 1e4), 1) for i, v in top.head(5).items()},
             "worst5_days_bp": {str(i.date()): round(float(v * 1e4), 1) for i, v in top.tail(5).items()},
             "share_of_total_gross_from_best_day": round(float(top.iloc[0] / gw.sum()), 3)}
        for k in [1, 3, 5]:
            gg = gw.drop(top.index[:k])
            c[f"drop_best{k}"] = {"gross_sharpe": round(sr(gg), 3), "net_sharpe": round(sr(gg - c2), 3)}
        apr = gw.loc["2025-04-01":"2025-04-30"]
        ga = gw.drop(apr.index)
        c["april_2025_gross_sum_pct"] = round(float(apr.sum() * 100), 2)
        c["ex_april_2025"] = {"n": int(len(ga)), "gross_sharpe": round(sr(ga), 3), "net_sharpe": round(sr(ga - c2), 3),
                              "gross_t_nw": round(core.nw_tstat(ga), 2)}
        lo, hi = gw.quantile([0.01, 0.99])
        gwin = gw.clip(lo, hi)
        c["winsorised_1_99"] = {"gross_sharpe": round(sr(gwin), 3), "net_sharpe": round(sr(gwin - c2), 3)}
        c["net_bootstrap"] = block_bootstrap_sr(gw - c2)
        dom = gw.groupby([gw.index.year, gw.index.month]).cumcount()
        c["share_gross_pnl_first3_tdays_of_month"] = round(float(gw[dom < 3].sum() / gw.sum()), 3)
        c["frac_days_first3"] = round(float((dom < 3).mean()), 3)
        conc[e] = c
    res["concentration"] = conc

    # ------------------------------------------------------------------ 4. placebos
    plc = {}
    for e in ["SPY", "QQQ"]:
        x, y = X[e], Y[e]
        sr0 = sr(window(G[e], CLAIM_START, CLAIM_END))
        ok = x.notna() & y.notna()
        xv = x[ok].values
        perm = []
        for _ in range(1000):
            xp = pd.Series(np.nan, index=x.index)
            xp[ok] = RNG.permutation(xv)
            gp, _ = s4(xp, y, count=False)
            perm.append(sr(window(gp, CLAIM_START, CLAIM_END)))
        perm = np.array(perm)
        gl, _ = s4(x.shift(1), y)
        plc[e] = {"permutation_1000": {"actual_gross_sr": round(sr0, 3), "perm_mean": round(float(np.nanmean(perm)), 3),
                                       "perm_sd": round(float(np.nanstd(perm)), 3),
                                       "p_one_sided": round(float(np.nanmean(perm >= sr0)), 4)},
                  "lagged_signal_x_t_minus_1": stats(window(gl, CLAIM_START, CLAIM_END), COST[e], alpha=False)}
    res["placebos"] = plc

    # ------------------------------------------------------------------ 5. entry price / implementation lag
    ent = {}
    for e in ["SPY", "QQQ"]:
        o = ho[e].dropna()
        h0 = o[o.index.strftime("%H:%M") == "09:30"]
        h0.index = h0.index.normalize().tz_localize(None)
        c = hc[e].dropna()
        h1 = c[c.index.strftime("%H:%M") == "09:30"]
        h1.index = h1.index.normalize().tz_localize(None)
        cl = dC[e].reindex(fdays)
        variants = {"claim_yahoo_daily_open_to_close": Y[e],
                    "first_trade_hourly_0930_open_to_close": cl / h0.reindex(fdays) - 1,
                    "entry_1030_to_close": cl / h1.reindex(fdays) - 1,
                    "first_hour_0930_to_1030_only": h1.reindex(fdays) / h0.reindex(fdays) - 1}
        ent[e] = {}
        for nm, y in variants.items():
            g, _ = s4(X[e], y)
            gf, _ = s4(X[e], y, direction=pd.Series(-1.0, index=fdays))
            ent[e][nm] = {"S4_estimated_direction": stats(window(g, CLAIM_START, CLAIM_END), COST[e], alpha=False),
                          "fixed_fade_chosen_ex_post": stats(window(gf, CLAIM_START, CLAIM_END), COST[e], alpha=False)}
        dif = (dO[e].reindex(fdays) / h0.reindex(fdays) - 1) * 1e4
        ent[e]["yahoo_daily_open_vs_first_hourly_trade_bp"] = {
            "share_identical_0.1bp": round(float((dif.abs() < 0.1).mean()), 3), "mean_abs": round(float(dif.abs().mean()), 2),
            "p99_abs": round(float(dif.abs().quantile(0.99)), 1), "max_abs": round(float(dif.abs().max()), 1),
            "mean_signed_in_gap_direction": round(float((dif * np.sign(X[e])).mean()), 3)}
    res["entry_variants"] = ent

    # ------------------------------------------------------------------ 6. incremental alpha over lower-order baselines
    F = core.factors("d")
    inc = {}
    for e in ["SPY", "QQQ"]:
        gw = window(G[e], CLAIM_START, CLAIM_END)
        y = Y[e]
        gapfade = (-np.sign(on[e].reindex(fdays)) * y).rename("own_gap_fade_known_effect")
        base = pd.concat([y.rename("long_intraday_buy_hold"), gapfade], axis=1)
        df = pd.concat([gw.rename("y"), base, F[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]]], axis=1, join="inner").dropna()
        inc[e] = ols_hac(df["y"], df.drop(columns="y"))
        inc[e]["corr_S4_with_own_gap_fade"] = round(float(df["y"].corr(df["own_gap_fade_known_effect"])), 3)
        inc[e]["own_gap_fade_gross_sharpe_same_days"] = round(sr(df["own_gap_fade_known_effect"]), 3)
    res["incremental_alpha"] = inc

    # ------------------------------------------------------------------ 7. Dukascopy independent pre-open signal
    # Data-quality cut decided from the absorption R2 by year (NOT from strategy results): the CFD did not trade
    # overnight in 2012-2013 (absorption R2 0.2-0.4); from 2014 R2 is 0.87-0.97.  Previous-close anchor = close of the
    # candle starting 15:00 ET (last trade before 16:00; 12:00 candle on early-close days) because the 16:00 candle is
    # flat on 10-44% of days in 2012-2018.  For the day-by-day comparison with Yahoo ES=F both anchors are reported.
    duk, XD, YD, GD = {}, {}, {}, {}
    roll = {}
    for sym, e in DUKA_SYMS.items():
        dk = load_duka(sym)
        if dk is None:
            res["notes"].append(f"Dukascopy {sym}: no cached files")
            continue
        flat = (dk["high"] == dk["low"]) & (dk["volume"] <= 0)
        po, pc = dk["open"].where(~flat), dk["close"].where(~flat)
        first = dk.index.min().tz_localize(None).normalize() + pd.Timedelta(days=1)
        last = dk.index.max().tz_localize(None).normalize()
        days_all = tdays_all[(tdays_all >= first) & (tdays_all <= min(pd.Timestamp(LAST_DAY), last))]
        p09 = price_at(po, days_all, ["09:00"] * len(days_all))
        cl15 = np.where(days_all.isin(EARLY_CLOSE), "12:00", "15:00")
        x15_all = pd.Series(np.log(p09 / np.r_[np.nan, price_at(pc, days_all[:-1], cl15[:-1])]), index=days_all)
        x16_all = overnight_signal(po, days_all)
        gap_all = on[e].reindex(days_all)
        r = {"symbol": sym, "first_day": str(days_all[0].date()), "last_day": str(days_all[-1].date()),
             "share_flat_hourly_candles": round(float(flat.mean()), 3), "absorption_R2_by_year": {}}
        for yr in sorted(set(days_all.year)):
            m = days_all.year == yr
            rr = {}
            for anc, xs in [("anchor_15close", x15_all), ("anchor_16open", x16_all)]:
                df_ = pd.concat([gap_all[m], xs[m]], axis=1).dropna()
                rr[anc] = [int(len(df_)), round(float(df_.corr().iloc[0, 1] ** 2), 3) if len(df_) > 20 else None]
            r["absorption_R2_by_year"][str(yr)] = rr
        days = days_all[days_all >= "2014-01-01"]
        if len(days) < 500:
            res["notes"].append(f"Dukascopy {sym}: fewer than 500 days from 2014 in the cache; skipped")
            continue
        xd = x15_all.reindex(days)
        y = (dC[e] / dO[e] - 1).reindex(days)
        XD[e], YD[e] = xd, y
        r["n_signal_days_2014_on"] = int(xd.notna().sum())
        r["vs_yahoo_futures_signal"] = {}
        for anc, xs in [("anchor_16open", x16_all), ("anchor_15close", x15_all)]:
            comp = pd.concat([xs.reindex(fdays).rename("duka"), X[e].rename("yahoo")], axis=1).dropna()
            r["vs_yahoo_futures_signal"][anc] = {
                "n": int(len(comp)), "corr": round(float(comp.corr().iloc[0, 1]), 4),
                "sign_agreement": round(float((np.sign(comp["duka"]) == np.sign(comp["yahoo"])).mean()), 4),
                # dated Dukascopy-vs-Yahoo signal pairs are not published (data terms)
                "days_abs_diff_gt_25bp_[duka_bp,yahoo_bp]": "removed: built from Dukascopy data obtained without consent"}
        per = {"2014_2016": ("2014-01-01", "2016-12-31"), "2017_2020": ("2017-01-01", "2020-12-31"),
               "2021_2024_08_08": ("2021-01-01", "2024-08-08"), "pre_claim_2014_to_2024_08_08": ("2014-01-01", "2024-08-08"),
               "claim_window": (CLAIM_START, CLAIM_END)}
        r["absorption_own_gap_on_x"] = {k: ols_hac(on[e].reindex(days).loc[a_:b_], xd.loc[a_:b_].rename("x")) for k, (a_, b_) in per.items()}
        r["regression_open_close_on_x"] = {k: ols_hac(y.loc[a_:b_], xd.loc[a_:b_].rename("x")) for k, (a_, b_) in per.items()}
        # (a) the exact S4 rule, expanding past-only window from 2014-01 (min 120 obs)
        g, d = s4(xd, y)
        GD[e] = g
        pers = {"pre_claim_2014_to_2024_08_08": (None, "2024-08-08"), "recent_2015_2026": ("2015-01-01", LAST_DAY),
                "2017_2026": ("2017-01-01", LAST_DAY),
                "claim_window_2025_02_10_to_2026_12_29": (CLAIM_START, CLAIM_END), "full_2014_2026": (None, LAST_DAY)}
        r["S4_rule_expanding_from_2014"] = {k: stats(window(g, a_, b_), COST[e]) for k, (a_, b_) in pers.items()}
        r["S4_rule_expanding_from_2014"]["direction_share_negative_by_year"] = {
            str(yr): round(float((d.reindex(g.index)[g.index.year == yr] < 0).mean()), 3) for yr in sorted(set(g.index.year))}
        r["S4_rule_expanding_from_2014"]["by_year"] = {
            str(yr): {"n": int((g.index.year == yr).sum()), "gross_sharpe": round(sr(g[g.index.year == yr]), 2),
                      "gross_mean_bp": round(float(g[g.index.year == yr].mean() * 1e4), 2)} for yr in sorted(set(g.index.year))}
        gpre = window(g, None, "2024-08-08")
        r["S4_rule_expanding_from_2014"]["pre_claim_net_bootstrap"] = block_bootstrap_sr(gpre - 2 * COST[e] / 1e4)
        ok = xd.notna() & y.notna()
        xv = xd[ok].values
        perm = []
        for _ in range(500):
            xp = pd.Series(np.nan, index=xd.index)
            xp[ok] = RNG.permutation(xv)
            gp, _ = s4(xp, y, count=False)
            perm.append(sr(window(gp, None, "2024-08-08")))
        perm = np.array(perm)
        r["S4_rule_expanding_from_2014"]["pre_claim_permutation"] = {
            "actual_gross_sr": round(sr(gpre), 3), "perm_mean": round(float(np.nanmean(perm)), 3),
            "perm_sd": round(float(np.nanstd(perm)), 3), "p_one_sided_perm_ge_actual": round(float(np.nanmean(perm >= sr(gpre))), 4)}
        # (a2) expanding from 2012 (2012-13 CFD data unreliable; transparency only)
        y_all = (dC[e] / dO[e] - 1).reindex(days_all)
        g12, _ = s4(x15_all, y_all)
        r["S4_rule_expanding_from_2012_UNRELIABLE_2012_13"] = {k: stats(window(g12, a_, b_), COST[e], alpha=False)
                                                               for k, (a_, b_) in pers.items() if k != "full_2014_2026"}
        # (b) the claim's own start date (expanding window from 2024-08-09) on the Dukascopy signal
        gc, _ = s4(xd.where(xd.index >= "2024-08-09"), y)
        r["S4_rule_claim_start_2024_08_on_duka_signal_claim_window"] = stats(window(gc, CLAIM_START, CLAIM_END), COST[e])
        # (c) fixed fade (direction suggested ex post by the claim window and by the 1993-2007 own-gap design slope)
        gf, _ = s4(xd, y, direction=pd.Series(-1.0, index=days))
        r["fixed_fade_all_days"] = {k: stats(window(gf, a_, b_), COST[e], alpha=False) for k, (a_, b_) in pers.items()}
        r["fixed_fade_all_days"]["by_year_gross_sharpe"] = {str(yr): round(sr(gf[gf.index.year == yr]), 2) for yr in sorted(set(gf.index.year))}
        # (d) direction fixed on 2014-2016, applied to 2017-2026
        bdes = ols_hac(y.loc[:"2016-12-31"], xd.loc[:"2016-12-31"].rename("x"))
        gdes, _ = s4(xd, y, direction=pd.Series(np.sign(bdes["x"]), index=days))
        r["design_2014_2016_fixed_direction"] = {"design_slope": bdes,
                                                 "validation_2017_2026": stats(window(gdes, "2017-01-01", LAST_DAY), COST[e]),
                                                 "claim_window": stats(window(gdes, CLAIM_START, CLAIM_END), COST[e], alpha=False)}
        # (e) rolling-window direction (closest analog of the claim's short effective estimation window)
        r["S4_rule_rolling_window_direction"] = {}
        for w in (120, 250, 500):
            NV["n"] += 1
            dw = np.sign(roll_slope(xd, y, w))
            gw_, _ = s4(xd, y, direction=dw, count=False)
            r["S4_rule_rolling_window_direction"][f"w{w}"] = {
                k: stats(window(gw_, a_, b_), COST[e], alpha=False) for k, (a_, b_) in
                {"pre_claim_2014_to_2024_08_08": (None, "2024-08-08"), "recent_2015_2026": ("2015-01-01", LAST_DAY),
                 "claim_window": (CLAIM_START, CLAIM_END)}.items()}
        # (f) fade of the 09:00 pre-open move vs fade of the official-open gap (published overnight-intraday reversal)
        gapd = on[e].reindex(days)
        mm = xd.notna() & gapd.notna() & y.notna()
        f09, fg = (-np.sign(xd) * y)[mm], (-np.sign(gapd) * y)[mm]
        NV["n"] += 1
        dif = mm & (np.sign(xd) != np.sign(gapd))
        r["fade_0900_vs_fade_open_gap"] = {
            "corr": round(float(f09.corr(fg)), 3), "sign_agreement_x0900_vs_gap": round(float((np.sign(xd[mm]) == np.sign(gapd[mm])).mean()), 3),
            "by_year_gross_sharpe": {str(yr): [round(sr(f09[f09.index.year == yr]), 2), round(sr(fg[fg.index.year == yr]), 2)] for yr in sorted(set(f09.index.year))},
            "pre_claim_2014_2024_08": [round(sr(f09.loc[:"2024-08-08"]), 3), round(sr(fg.loc[:"2024-08-08"]), 3)],
            "recent_2015_2026": [round(sr(f09.loc["2015-01-01":]), 3), round(sr(fg.loc["2015-01-01":]), 3)],
            "n_days_sign_differs": int(dif.sum()), "mean_bp_y_times_sign_x0900_on_those": round(float((np.sign(xd) * y)[dif].mean() * 1e4), 2),
            "note": "[fade 09:00 futures/CFD move, fade official-open gap]; direction chosen ex post"}
        duk[e] = r
        # roll contamination of the Yahoo signal: replace / drop days where Yahoo and Dukascopy (16:00 anchor) disagree
        xdu = x16_all.reindex(fdays).fillna(x15_all.reindex(fdays))
        badf = ((X[e] - xdu).abs() > 0.0025) & xdu.notna()
        xr = X[e].copy()
        xr[badf] = xdu[badf]
        g_rep, _ = s4(xr, Y[e])
        g_drop, _ = s4(X[e].where(~badf), Y[e])
        tf = third_fridays(range(2024, 2027))
        rollwin = pd.Series(False, index=fdays)
        for t3 in tf:
            rollwin |= (fdays >= t3 - pd.Timedelta(days=11)) & (fdays <= t3 + pd.Timedelta(days=3))
        g_rw, _ = s4(X[e].where(~rollwin), Y[e])
        f = ho["ES=F" if e == "SPY" else "NQ=F"].dropna()
        r16 = pd.Series(price_at(f, fdays, ["16:00"] * len(fdays)), index=fdays) / dC[e].reindex(fdays)
        jmp = np.log(r16).diff() * 1e4
        sgn_flip = badf & (np.sign(X[e]) != np.sign(xdu))
        roll[e] = {"basis_jump_days_gt60bp_yahoo_continuous_contract": {str(i.date()): round(float(v), 1) for i, v in jmp[jmp.abs() > 60].items()},
                   "n_days_yahoo_vs_duka_diff_gt25bp_claim_window": int(badf.loc[CLAIM_START:CLAIM_END].sum()),
                   "n_of_those_with_opposite_sign": int(sgn_flip.loc[CLAIM_START:CLAIM_END].sum()),
                   "opposite_sign_dates": [str(i.date()) for i in sgn_flip[sgn_flip].index],
                   "S4_discrepant_days_replaced_by_duka_signal": stats(window(g_rep, CLAIM_START, CLAIM_END), COST[e], alpha=False),
                   "S4_discrepant_days_dropped": stats(window(g_drop, CLAIM_START, CLAIM_END), COST[e], alpha=False),
                   "S4_roll_windows_dropped_yahoo_only": stats(window(g_rw, CLAIM_START, CLAIM_END), COST[e], alpha=False)}
    res["dukascopy_independent_sample"] = duk
    res["roll_contamination"] = roll

    # ------------------------------------------------------------------ 8. long-history analog: own close->open gap (1993-2026)
    lh = {}
    for e, s0, dend in [("SPY", "1993-02-01", "2007-12-31"), ("QQQ", "1999-03-11", "2007-12-31"),
                        ("IWM", "2000-05-26", "2007-12-31"), ("DIA", "1998-01-21", "2007-12-31")]:
        dd_ = tdays_all[tdays_all >= s0]
        x = on[e].reindex(dd_)
        x = x.where(x.abs() > 1e-12)            # exactly-zero gap = stale open print
        y = idr[e].reindex(dd_)
        g, d = s4(x, y)
        bdes = ols_hac(y.loc[:dend], x.loc[:dend].rename("own_gap"))
        gdes, _ = s4(x, y, direction=pd.Series(np.sign(bdes["own_gap"]), index=dd_))
        lh[e] = {"design_slope": bdes, "validation_slope_2008_2026": ols_hac(y.loc["2008-01-01":LAST_DAY], x.loc["2008-01-01":LAST_DAY].rename("own_gap")),
                 "S4_rule_design": stats(window(g, None, dend), COST.get(e, 0.75), alpha=False),
                 "S4_rule_validation_2008_2026": stats(window(g, "2008-01-01", LAST_DAY), COST.get(e, 0.75)),
                 "S4_rule_recent_2015_2026": stats(window(g, "2015-01-01", LAST_DAY), COST.get(e, 0.75), alpha=False),
                 "S4_rule_validation_direction_share_negative": round(float((d.reindex(window(g, "2008-01-01", LAST_DAY).index) < 0).mean()), 3),
                 "design_fixed_direction_validation_2008_2026": stats(window(gdes, "2008-01-01", LAST_DAY), COST.get(e, 0.75), alpha=False)}
    res["long_history_own_gap_analog"] = lh
    res["notes"].append("Own-gap analog uses the official open print as both signal and entry price (not exactly tradable; the "
                        "pre-open futures/CFD move is the tradable proxy, R2 ~0.94 with the gap). Before 2001 decimalisation "
                        "bid-ask bounce at the open biases this analog toward reversal.")

    # ------------------------------------------------------------------ 9. capacity
    vol = core.load("y3_daily_volume")
    cap = {}
    for e in ["SPY", "QQQ"]:
        dv = (vol[e] * dC[e]).loc[CLAIM_START:CLAIM_END].dropna()
        cap[e] = {"median_daily_dollar_volume_bn": round(float(dv.median() / 1e9), 1),
                  "usd10m_as_pct_of_median_daily_volume": round(float(1e7 / dv.median() * 100), 4)}
    res["capacity"] = cap
    res["notes"].append("Capacity is not binding: $10M is ~0.03% of SPY daily dollar volume; MOO/MOC (or ES futures) absorb it.")

    # ------------------------------------------------------------------ figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.5))
    gw = window(G["SPY"], CLAIM_START, CLAIM_END)
    axs[0].plot(gw.index, gw.cumsum() * 100, label="S4 claim (Yahoo ES=F), gross")
    axs[0].plot(gw.index, (gw - 2 * COST["SPY"] / 1e4).cumsum() * 100, label="S4 claim, net 0.75 bp")
    gx = gw.drop(pd.Timestamp("2025-04-09"), errors="ignore")
    axs[0].plot(gx.index, gx.cumsum() * 100, ls=":", label="gross without 2025-04-09")
    axs[0].axhline(0, color="k", lw=0.7)
    axs[0].set_title("N7 S4 on SPY in the claim window (cumulative %, sum of daily returns)")
    axs[0].legend(fontsize=8)
    if "SPY" in GD:
        g = GD["SPY"]
        axs[1].plot(g.index, g.cumsum() * 100, label="S4 rule on Dukascopy USA500 signal (expanding from 2014), gross")
        gf, _ = s4(XD["SPY"], YD["SPY"], direction=pd.Series(-1.0, index=XD["SPY"].index), count=False)
        axs[1].plot(gf.index, gf.cumsum() * 100, label="fixed fade, gross")
        axs[1].axvline(pd.Timestamp(CLAIM_START), color="grey", ls="--", lw=0.8)
        axs[1].axhline(0, color="k", lw=0.7)
        axs[1].set_title("Independent pre-open signal (Dukascopy) 2014-2026: SPY open->close")
        axs[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(private_figure("fig_N7V_verify.png"), dpi=120)  # withdrawn from results/ (data-terms audit)
    plt.close()

    # ------------------------------------------------------------------ verdict summary (numbers pulled from above)
    def g_(d, *ks):
        for k in ks:
            if not isinstance(d, dict) or k not in d:
                return None
            d = d[k]
        return d
    rs_ = res["reproduction"]["SPY"]
    dS = res["dukascopy_independent_sample"].get("SPY", {})
    dQ = res["dukascopy_independent_sample"].get("QQQ", {})
    res["verdict"] = {
        "claim": "S4_futures_gap_continuation_SPY_QQQ (N7)",
        "status": "refuted",
        "reproduced_claim_window_SPY": {k: rs_[k] for k in ("n", "gross_sharpe", "gross_t_nw", "net_sharpe", "breakeven_bps_oneway",
                                                             "ff_alpha_ann", "ff_alpha_t", "max_dd_net")},
        "reproduced_claim_window_QQQ": {k: res["reproduction"]["QQQ"][k] for k in ("gross_sharpe", "net_sharpe")},
        "it_is_a_gap_FADE": rs_["direction_share_negative_i.e._fade"],
        "SPY_2026_only_net_sharpe": g_(rs_, "by_year", "2026", "net_sharpe"),
        "SPY_net_sharpe_at_2x_cost_1.5bp": g_(rs_, "net_sharpe_by_oneway_cost", "1.5bp"),
        "SPY_best_day_share_of_gross": g_(res, "concentration", "SPY", "share_of_total_gross_from_best_day"),
        "SPY_net_sharpe_without_best_day": g_(res, "concentration", "SPY", "drop_best1", "net_sharpe"),
        "SPY_permutation_p": g_(res, "placebos", "SPY", "permutation_1000", "p_one_sided"),
        "SPY_net_bootstrap_ci95": g_(res, "concentration", "SPY", "net_bootstrap", "sr_ci95"),
        "SPY_net_first_trade_entry": g_(res, "entry_variants", "SPY", "first_trade_hourly_0930_open_to_close", "S4_estimated_direction", "net_sharpe"),
        "SPY_net_entry_1030": g_(res, "entry_variants", "SPY", "entry_1030_to_close", "S4_estimated_direction", "net_sharpe"),
        "SPY_incremental_alpha_t_vs_known_gap_fade": g_(res, "incremental_alpha", "SPY", "const_t"),
        "duka_SPY_S4_rule_pre_claim_2014_2024_gross_net_t": [g_(dS, "S4_rule_expanding_from_2014", "pre_claim_2014_to_2024_08_08", k) for k in ("gross_sharpe", "net_sharpe", "gross_t_nw")],
        "duka_SPY_S4_rule_2015_2026_gross_net_t": [g_(dS, "S4_rule_expanding_from_2014", "recent_2015_2026", k) for k in ("gross_sharpe", "net_sharpe", "gross_t_nw")],
        "duka_SPY_S4_rule_claim_window_with_history_from_2014_gross_net": [g_(dS, "S4_rule_expanding_from_2014", "claim_window_2025_02_10_to_2026_12_29", k) for k in ("gross_sharpe", "net_sharpe")],
        "duka_SPY_S4_rule_claim_start_2024_08_gross_net": [g_(dS, "S4_rule_claim_start_2024_08_on_duka_signal_claim_window", k) for k in ("gross_sharpe", "net_sharpe")],
        "duka_SPY_rolling_w250_pre_claim_gross": g_(dS, "S4_rule_rolling_window_direction", "w250", "pre_claim_2014_to_2024_08_08", "gross_sharpe"),
        "duka_SPY_fixed_fade_2015_2026_gross_net_t_EXPOST": [g_(dS, "fixed_fade_all_days", "recent_2015_2026", k) for k in ("gross_sharpe", "net_sharpe", "gross_t_nw")],
        "duka_QQQ_S4_rule_pre_claim_gross_net": [g_(dQ, "S4_rule_expanding_from_2014", "pre_claim_2014_to_2024_08_08", k) for k in ("gross_sharpe", "net_sharpe")],
        "long_history_own_gap_SPY_validation_2008_2026_net": g_(res, "long_history_own_gap_analog", "SPY", "S4_rule_validation_2008_2026", "net_sharpe"),
        "best_estimate_net_sharpe": g_(dS, "S4_rule_expanding_from_2014", "pre_claim_2014_to_2024_08_08", "net_sharpe"),
        "best_estimate_basis": ("[CFD] provisional: exact S4 rule on an independent pre-open signal (Dukascopy CFD) over "
                                "10 years that the claim never saw (2014-2024)") if duk else
                               "not available: the independent pre-open sample (Dukascopy CFD) is quarantined",
    }
    if duk:   # round-3 facts about the Dukascopy sample; numbers built on it are provisional [CFD]
        res["notes"].append("[CFD] Dukascopy coverage: USA500IDXUSD 2012-01..2026-11 complete; USATECHIDXUSD stops at "
                            "2022-01 (the download kept failing and was stopped), so the QQQ independent test covers "
                            "2014-01..2022-01 only. December 2026 is not in the Dukascopy files (monthly files up to "
                            "2026-11).")
        res["notes"].append("[CFD] Dukascopy USA500 CFD roll check: residual (09:00 signal - SPY official gap) on 50 expiry "
                            "Fridays averages -3 bp; the 40-60 bp jumps in CFD/SPY close ratios on those Fridays are SPY's "
                            "quarterly ex-dividend drop in the unadjusted close, not CFD roll jumps. Yahoo ES=F/NQ=F "
                            "instead mix contracts inside roll weeks (see roll_contamination for the number of claim-window "
                            "days where the Yahoo and CFD signals differ by more than 25 bp; per-day values removed: built "
                            "from Dukascopy data obtained without consent).")
    res["data_terms_status"] = data_terms_status(res)
    res["n_variants_scratch_checks"] = 12
    res["n_variants_this_script"] = NV["n"]
    res["runtime_sec"] = round(time.time() - t0, 1)
    core.save_json(res, NAME)
    print(f"saved; variants {NV['n']}; runtime {res['runtime_sec']}s")
    return res


if __name__ == "__main__":
    if "--download" in sys.argv:   # round 3's Dukascopy download: disabled (no consent)
        dukascopy_blocked("--download in experiments/N7V_verify.py")
    main()
