#!/usr/bin/env python3
"""N8V_verify -- ADVERSARIAL VERIFICATION of the tradable claims of N8_macro_calendar_currents.

Independent re-implementation: no N8 code is imported; returns are rebuilt from the raw Yahoo OHLC/adjclose panels.
Claims checked
  1. FOMC_night_QQQ  (POST HOC in N8): long QQQ from the close of d-1 to the open of a scheduled FOMC announcement day d.
  2. FOMC_night_TQQQ (POST HOC in N8): the same in TQQQ (3 x QQQ overnight before 2010-02-12).
  3. LuccaMoench FOMC day close-to-close (QQQ, SPY, TQQQ).
  4. PREHOL pre-holiday day (SPY, QQQ, IWM, TQQQ).
Checks
  * data integrity: overnight total return O_t*(A_t/C_t)/A_{t-1}-1 vs the project's y3_daily_ret_on; bad open prints
    (Open == same-day Close, i.e. a stale open that silently turns the 'overnight' return into the full FOMC-day return);
    daily open vs the hourly 09:30 bar open (2024-2026); TQQQ vs 3 x QQQ overnight on event nights.
  * placebos: N8-style random offsets (+-5..15 days), WEEKDAY-MATCHED random nights (overnight returns differ by weekday),
    whole-calendar shifts by +-1..4 weeks.
  * lower-order baselines / controls: generic overnight drift (Cliff-Cooper-Gulen 2008; Lou-Polk-Skouras 2019;
    Boyarchenko-Larsen-Whelan 2023), overnight reversal (prior intraday return), weekday, VIX, QQQ buy-and-hold and the
    close-to-close FOMC-day strategy.
  * confounds: mega-cap earnings released on the FOMC eve (late Jan/Apr/Jul/Oct meetings), 2020/2024 post-election
    Thursday meetings, crisis years, top events, the cancelled 2020-03-18 meeting (tail risk).
  * costs (shared table, x2, x3), capacity ($10M vs dollar volume), multiple testing, published literature.
Literature found during verification (not cited by N8):
  * Hu, Pan, Wang, Zhu, 'Premium for heightened uncertainty: explaining pre-announcement market returns', NBER w25817
    (2019), JFE 2022: pre-announcement returns (NFP/ISM/GDP and FOMC, measured from the 4 pm close) are realized mostly
    overnight; pre-FOMC 4pm->2pm return 27.1 bp (1994-2018).
  * Knox, Vissing-Jorgensen, 'The effect of the Federal Reserve on the stock market', FEDS 2026-023 (Aug 2025): 'a
    substantial average overnight return of about 20 bps the night before the FOMC' and 'the 20 bps per meeting overnight
    drift since March 2011'.
Run: cd research/feynman_alpha && nice -n 10 timeout 1800 python3 experiments/N8V_verify.py
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402
from data_terms import private_figure  # noqa: E402

warnings.filterwarnings("ignore")
NAME = "N8V_verify"
CACHE = ROOT / "data" / "cache_N8V"
CACHE.mkdir(exist_ok=True)
RES = core.RESULTS
T0 = time.time()
RNG = np.random.default_rng(8_2026_1230)
VAR: dict[str, int] = {}
NULLS: dict = {}
COST = {"QQQ": 1.0, "SPY": 0.75, "IWM": 1.0, "DIA": 1.0, "TQQQ": 2.0}  # one-way bp (shared table; auctions)
PER = {"design_1999_2007": ("1999-03-11", "2007-12-31"), "validation_2008_2026": ("2008-01-01", "2026-12-31"),
       "v2008_2014": ("2008-01-01", "2014-12-31"), "recent_2015_2026": ("2015-01-01", "2026-12-31"),
       "s2015_2019": ("2015-01-01", "2019-12-31"), "s2020_2026": ("2020-01-01", "2026-12-31"),
       "post_HPWZ_2019_06_2026": ("2019-06-01", "2026-12-31"), "letf_design_2010_2016": ("2010-03-01", "2016-12-31"),
       "letf_validation_2017_2026": ("2017-01-01", "2026-12-31")}
UNSCHEDULED_CLOSURES = ["1994-04-27", "2001-09-11", "2001-09-12", "2001-09-13", "2001-09-14", "2004-06-11",
                        "2007-01-02", "2012-10-29", "2012-10-30", "2018-12-05", "2025-01-09"]


def count(k, n=1):
    VAR[k] = VAR.get(k, 0) + n


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def hac(y, X, lags=None):
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    if lags is None:
        lags = int(np.floor(4 * (len(y) / 100) ** (2 / 9)))
    return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})


def rnd(o, k=4):
    if isinstance(o, dict):
        return {str(kk): rnd(v, k) for kk, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [rnd(v, k) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else round(float(o), k)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


# =============================================================================== data
def load():
    O, C, A, V = (core.load(f"y3_daily_{k}") for k in ("open", "close", "adjclose", "volume"))
    cal = pd.DatetimeIndex(C["SPY"].dropna().index)
    cal = cal[cal >= "1993-02-01"]
    O, C, A, V = (X.reindex(cal) for X in (O, C, A, V))
    O, C, A = O.where(O > 0), C.where(C > 0), A.where(A > 0)
    RON = (O * (A / C)) / A.shift(1) - 1          # close(t-1) -> open(t), total return (dividend via adj factor)
    RCC = A / A.shift(1) - 1                       # close-to-close total return
    RID = C / O - 1                                # open -> close
    bad = (O == C) & O.notna()                     # suspect: open equals same-day close
    rf = core.factors("d")["RF"].reindex(cal).ffill()
    Rp = core.load("y3_daily_ret_on").reindex(cal)
    chk = float((RON[["SPY", "QQQ", "TQQQ"]] - Rp[["SPY", "QQQ", "TQQQ"]]).abs().max().max())
    vix = core.vix().reindex(cal).ffill()
    return cal, O, C, A, V, RON, RCC, RID, bad, rf, chk, vix


def fomc(cal):
    fo = pd.read_csv(core.CLEAN / "fomc_dates.csv", parse_dates=["date"])
    fd = pd.DatetimeIndex(fo["date"])
    notd = [str(d.date()) for d in fd if d not in cal and cal[0] <= d <= cal[-1]]
    fd = fd[fd.isin(cal)]
    return fd, pd.Series(cal.isin(fd), index=cal), notd


def ev_stats(s):
    v = np.asarray(s.dropna().values, float)
    n = len(v)
    if n < 5:
        return None
    m, sd, k = v.mean(), v.std(ddof=1), int((v > 0).sum())
    return {"n": n, "mean_bp": m * 1e4, "t": m / (sd / np.sqrt(n)), "sd_bp": sd * 1e4, "median_bp": float(np.median(v)) * 1e4,
            "pos_frac": k / n, "sign_test_p_one_sided": float(stats.binom.sf(k - 1, n, 0.5)),
            "min_bp": v.min() * 1e4, "max_bp": v.max() * 1e4}


def strat(x, rf, mask, cost_bp, a, b, drop=(), hold_cost_mult=2.0):
    """x: per-day return of the held leg (overnight or close-to-close) on event days; T-bills otherwise.
    Excess return series (0 off-event). Events without data or in `drop` are skipped (flat)."""
    df = pd.concat([x.rename("x"), rf.rename("rf"), mask.rename("m")], axis=1).loc[a:b]
    m = df["m"].fillna(False).values.astype(bool) & np.isfinite(df["x"].values)
    for d in drop:
        d = pd.Timestamp(d)
        if d in df.index:
            m[df.index.get_loc(d)] = False
    g = np.where(m, df["x"].values - df["rf"].values, 0.0)
    n = g - m * hold_cost_mult * cost_bp / 1e4
    return pd.Series(g, df.index), pd.Series(n, df.index), pd.Series(m, df.index)


def sperf(g, n, m, asset_ex=None, extra=None):
    ppy = 252
    ev = g[m.values]
    o = {"start": str(g.index[0].date()), "end": str(g.index[-1].date()), "n_days": int(len(g)), "n_events": int(m.sum()),
         "event_mean_gross_bp": float(ev.mean() * 1e4) if len(ev) else np.nan,
         "event_t": float(ev.mean() / (ev.std(ddof=1) / np.sqrt(len(ev)))) if len(ev) > 2 else np.nan,
         "mean_ann_net_pct": n.mean() * ppy * 100, "vol_ann_pct": n.std() * np.sqrt(ppy) * 100,
         "sr_gross": g.mean() / g.std() * np.sqrt(ppy), "sr_net": n.mean() / n.std() * np.sqrt(ppy),
         "t_nw_net": core.nw_tstat(n), "turnover_per_day": float(2 * m.mean()),
         "be_bps_one_way": float(ev.mean() / 2 * 1e4) if len(ev) else np.nan}
    cum = (1 + n).cumprod()
    o["max_dd_net_pct"] = float((cum / cum.cummax() - 1).min() * 100)
    ff = core.factor_alpha(n, "d")
    o["ff_alpha_ann_pct"] = ff.get("alpha_ann", np.nan) * 100
    o["ff_alpha_t"] = ff.get("alpha_t")
    o["ff_n_days"] = ff.get("n")
    if asset_ex is not None:
        ax = asset_ex.reindex(n.index).fillna(0.0)
        r = hac(n.values, np.column_stack([np.ones(len(n)), ax.values]))
        o["alpha_vs_asset_ann_pct"] = r.params[0] * ppy * 100
        o["alpha_vs_asset_t"] = float(r.tvalues[0])
    if extra:
        X = [np.ones(len(n))] + [e.reindex(n.index).fillna(0.0).values for e in extra.values()]
        r = hac(n.values, np.column_stack(X))
        o["incr_alpha_ann_pct"] = r.params[0] * ppy * 100
        o["incr_alpha_t"] = float(r.tvalues[0])
        o["incr_baselines"] = list(extra.keys())
        o["incr_betas"] = [round(float(v), 4) for v in r.params[1:]]
    return o


# =============================================================================== placebos
def placebo_random_offset(xo, pos, pm, B=4000):
    offs = np.r_[np.arange(-15, -4), np.arange(5, 16)]
    T = len(xo)
    sel = pos[pm[pos] & np.isfinite(xo[pos])]
    act = float(np.mean(xo[sel]))
    Q = np.clip(sel[None, :] + RNG.choice(offs, size=(B, len(sel))), 0, T - 1)
    vals = xo[Q]
    ok = pm[Q] & np.isfinite(vals)
    null = np.where(ok, vals, 0.0).sum(1) / np.maximum(ok.sum(1), 1)
    return act, null


def placebo_weekday(xo, pos, pm, wd, B=4000, lo=5, hi=45):
    """Each event night is replaced by a random night with the SAME weekday, 5..45 trading days away, not within
    +-2 days of any FOMC day, inside the same period."""
    T = len(xo)
    near = np.zeros(T, bool)
    for k in (-2, -1, 0, 1, 2):
        q = pos + k
        near[q[(q >= 0) & (q < T)]] = True
    sel = pos[pm[pos] & np.isfinite(xo[pos])]
    act = float(np.mean(xo[sel]))
    draws = np.empty((B, len(sel)))
    pool_means = []
    for j, p in enumerate(sel):
        c = np.arange(max(p - hi, 0), min(p + hi + 1, T))
        c = c[(np.abs(c - p) >= lo) & (wd[c] == wd[p]) & ~near[c] & np.isfinite(xo[c]) & pm[c]]
        if len(c) == 0:  # no same-weekday candidate: fall back to any non-FOMC night nearby
            c = np.arange(max(p - hi, 0), min(p + hi + 1, T))
            c = c[(np.abs(c - p) >= lo) & ~near[c] & np.isfinite(xo[c]) & pm[c]]
        draws[:, j] = xo[RNG.choice(c, size=B)]
        pool_means.append(xo[c].mean())
    return act, draws.mean(1), float(np.mean(pool_means))


def calendar_shift(xo, fd, cal, pm, ks=(-4, -3, -2, -1, 1, 2, 3, 4)):
    out = {}
    for k in ks:
        idx = cal.searchsorted(fd + pd.Timedelta(weeks=k))
        idx = idx[idx < len(cal)]
        idx = idx[pm[idx] & np.isfinite(xo[idx])]
        out[f"{k:+d}w"] = float(np.mean(xo[idx]) * 1e4)
    return out


def pl_summary(act, null):
    return {"actual_bp": act * 1e4, "null_mean_bp": float(null.mean() * 1e4), "null_sd_bp": float(null.std() * 1e4),
            "excess_over_null_bp": float((act - null.mean()) * 1e4),
            "p_one_sided": float((1 + (null >= act).sum()) / (1 + len(null)))}


# =============================================================================== main checks
def data_integrity(cal, O, C, RON, bad, fd, chk):
    out = {"max_abs_diff_vs_project_ret_on": chk}
    ticks = ["SPY", "QQQ", "IWM", "DIA", "XLF", "XLK", "XLU", "XLI", "TLT", "TQQQ"]
    out["open_equals_close_on_fomc_days_2008_2026"] = {
        t: [str(d.date()) for d in fd[(fd >= "2008-01-01")] if bool(bad[t].get(d, False))] for t in ticks}
    out["open_equals_close_frac_all_days_2008_2026_pct"] = {t: float(bad[t].loc["2008":].mean() * 100) for t in ticks}
    d = pd.Timestamp("2008-12-16")
    i = cal.get_loc(d)
    out["example_bad_print_SPY_2008_12_16"] = {
        "SPY_prev_close": float(C["SPY"].iloc[i - 1]), "SPY_open": float(O["SPY"].iloc[i]), "SPY_close": float(C["SPY"].iloc[i]),
        "SPY_overnight_bp_as_computed": float(RON["SPY"].iloc[i] * 1e4), "QQQ_overnight_bp": float(RON["QQQ"].iloc[i] * 1e4),
        "IWM_overnight_bp": float(RON["IWM"].iloc[i] * 1e4),
        "note": "Open == Close: the 'overnight' return includes the 14:15 cut to 0-0.25% (look-ahead via bad print)"}
    # daily open vs hourly 09:30 bar open
    try:
        Ho = core.load("y3_hourly_open")
        hv = {}
        for t in ["SPY", "QQQ", "TQQQ"]:
            h = Ho[t].dropna()
            h = h[h.index.strftime("%H:%M") == "09:30"]
            h.index = pd.DatetimeIndex(h.index.strftime("%Y-%m-%d"))
            dd = (h / O[t].reindex(h.index) - 1).dropna() * 1e4
            fdd = dd.reindex(fd).dropna()
            hv[t] = {"n_days": int(len(dd)), "mean_bp": float(dd.mean()), "sd_bp": float(dd.std()),
                     "max_abs_bp": float(dd.abs().max()), "fomc_days_n": int(len(fdd)),
                     "fomc_days_mean_bp": float(fdd.mean()) if len(fdd) else None}
        out["daily_open_vs_hourly_0930_open"] = hv
    except Exception as e:  # noqa: BLE001
        out["daily_open_vs_hourly_0930_open"] = {"error": str(e)}
    # TQQQ vs 3x QQQ overnight on event nights
    x = pd.concat([RON["TQQQ"], 3 * RON["QQQ"]], axis=1).reindex(fd).dropna()
    te = (x.iloc[:, 0] - x.iloc[:, 1]) * 1e4
    out["tqqq_minus_3x_qqq_overnight_on_fomc_nights_bp"] = {"n": int(len(te)), "mean": float(te.mean()), "sd": float(te.std()),
                                                            "max_abs": float(te.abs().max())}
    count("integrity_checks", 4)
    return out


def fomc_night(cal, O, C, V, RON, RCC, RID, bad, rf, vix, fd, fmask):
    res = {}
    pos = np.flatnonzero(fmask.values)
    wd = cal.dayofweek.values
    # ---------------- TQQQ_x overnight: actual TQQQ from first valid overnight, 3 x QQQ before
    tq = RON["TQQQ"].copy()
    syn = 3 * RON["QQQ"]
    tq[tq.isna() & (tq.index < "2010-02-12")] = syn
    on = {"QQQ": RON["QQQ"], "SPY": RON["SPY"], "TQQQ_x": tq, "TQQQ_actual": RON["TQQQ"], "IWM": RON["IWM"], "DIA": RON["DIA"]}
    asset = {"QQQ": RCC["QQQ"], "SPY": RCC["SPY"], "TQQQ_x": RCC["TQQQ"].fillna(3 * RCC["QQQ"] - 2 * (rf + 0.005 / 252)),
             "TQQQ_actual": RCC["TQQQ"], "IWM": RCC["IWM"], "DIA": RCC["DIA"]}
    costk = {"QQQ": "QQQ", "SPY": "SPY", "TQQQ_x": "TQQQ", "TQQQ_actual": "TQQQ", "IWM": "IWM", "DIA": "DIA"}
    bad_drop = {k: [d for d in fd if bool(bad[costk[k] if k != "TQQQ_x" and k != "TQQQ_actual" else "TQQQ"].get(d, False))]
                for k in on}
    bad_drop["TQQQ_x"] = [d for d in fd if (d >= pd.Timestamp("2010-02-12") and bool(bad["TQQQ"].get(d, False)))
                          or (d < pd.Timestamp("2010-02-12") and bool(bad["QQQ"].get(d, False)))]
    res["bad_print_events_dropped_in_corrected_spec"] = {k: [str(d.date()) for d in v] for k, v in bad_drop.items()}

    # ---------------- (1) replication of the strategy (as N8) and corrected versions
    rep = {}
    for an in ["QQQ", "TQQQ_x", "TQQQ_actual", "SPY", "IWM", "DIA"]:
        rep[an] = {}
        c = COST[costk[an]]
        ax = (asset[an] - rf)
        cc_d0 = strat(RCC[an if an in RCC else "QQQ"] if an in ("QQQ", "SPY", "IWM", "DIA") else asset[an], rf, fmask, 0, "1993", "2027")[0]
        on_all = (on[an] - rf).where(on[an].notna(), 0.0)   # always-overnight baseline (generic overnight drift)
        for pp, (a, b) in PER.items():
            if an.startswith("TQQQ_actual") and a < "2010-03-01":
                continue
            for spec, drop in [("as_N8", ()), ("bad_prints_dropped", bad_drop[an])]:
                for cm in [1, 2, 3]:
                    if spec == "bad_prints_dropped" and cm > 1:
                        continue
                    g, n, m = strat(on[an], rf, fmask, c * cm, a, b, drop=drop)
                    if m.sum() < 8:
                        continue
                    extra = {"asset_bh": ax, "fomc_day_close_to_close": cc_d0, "all_nights_overnight": on_all} if cm == 1 else None
                    rep[an][f"{pp}|{spec}|cost{cm}x"] = sperf(g, n, m, asset_ex=ax, extra=extra)
                    count("strategy_replications")
    res["strategy"] = rep
    log("strategy replication done")

    # ---------------- (2) event-level distribution, robustness (QQQ, validation)
    xo_q = (RON["QQQ"] - rf)
    ev = xo_q.reindex(fd).loc["2008":"2026"].dropna()
    rob = {"all": ev_stats(ev)}
    srt = ev.sort_values(ascending=False)
    for k in [1, 3, 5, 10]:
        rob[f"drop_top{k}"] = ev_stats(ev.drop(srt.index[:k]))
    rob["drop_top5_and_bottom5"] = ev_stats(ev.drop(srt.index[:5]).drop(srt.index[-5:]))
    allnights = xo_q.loc["2008":"2026"].dropna()
    lo_q, hi_q = allnights.quantile([0.01, 0.99])
    rob["winsorized_1_99_of_all_nights"] = ev_stats(ev.clip(lo_q, hi_q))
    yrs = ev.index.year
    rob["ex_2008_2009"] = ev_stats(ev[(yrs != 2008) & (yrs != 2009)])
    rob["ex_2008_2009_2020_2022"] = ev_stats(ev[~np.isin(yrs, [2008, 2009, 2020, 2022])])
    rob["ex_election_thursdays_2020_11_05_2024_11_07"] = ev_stats(ev.drop([pd.Timestamp("2020-11-05"), pd.Timestamp("2024-11-07")], errors="ignore"))
    rob["ex_bad_print_2013_03_20"] = ev_stats(ev.drop([pd.Timestamp("2013-03-20")], errors="ignore"))
    rob["wednesday_events_only"] = ev_stats(ev[ev.index.dayofweek == 2])
    with_c = pd.concat([ev, xo_q.reindex([pd.Timestamp("2020-03-18")])]).sort_index()
    rob["with_cancelled_2020_03_18"] = ev_stats(with_c)
    rob["with_cancelled_2020_03_18_recent"] = ev_stats(with_c.loc["2015":])
    bs = np.array([RNG.choice(ev.values, size=len(ev)).mean() for _ in range(10000)]) * 1e4
    rob["bootstrap_mean_bp_ci95"] = np.percentile(bs, [2.5, 97.5]).tolist()
    rob["bootstrap_p_mean_le_0"] = float((bs <= 0).mean())
    rob["top5_events"] = {str(d.date()): float(v * 1e4) for d, v in srt.head(5).items()}
    rob["bottom5_events"] = {str(d.date()): float(v * 1e4) for d, v in srt.tail(5).items()}
    rob["by_year_mean_bp"] = (ev.groupby(yrs).mean() * 1e4).round(1).to_dict()
    rob["cvar5_event_bp"] = float(ev[ev <= ev.quantile(0.05)].mean() * 1e4)
    nets = ev.mean() * 8 - 2 * COST["QQQ"] / 1e4 * 8
    rob["years_of_edge_lost_to_one_minus_5_8pct_night"] = float(0.058 / nets)
    res["qqq_event_robustness_2008_2026"] = rob
    count("robustness_variants", 14)

    # ---------------- (3) placebos (QQQ, SPY): random-offset, weekday-matched, calendar shifts
    plc = {}
    for t in ["QQQ", "SPY", "IWM"]:
        xo = (RON[t] - rf).values.copy()
        # remove bad prints (set NaN) for the placebo/control analysis
        xo[bad[t].values] = np.nan
        plc[t] = {}
        for pp in ["design_1999_2007", "validation_2008_2026", "recent_2015_2026"]:
            a, b = PER[pp]
            if t == "SPY" and pp == "design_1999_2007":
                a = "1994-01-01"
            pm = np.asarray((cal >= a) & (cal <= b))
            if np.isfinite(xo[pos[pm[pos]]]).sum() < 20:
                continue
            act, null = placebo_random_offset(xo, pos, pm)
            act2, null2, poolm = placebo_weekday(xo, pos, pm, wd)
            NULLS[(t, pp)] = (act, null, null2)
            plc[t][pp] = {"random_offset_N8_style": pl_summary(act, null),
                          "weekday_matched": pl_summary(act2, null2) | {"same_weekday_pool_mean_bp": poolm * 1e4},
                          "calendar_shift_weeks_mean_bp": calendar_shift(xo, fd, cal, pm)}
            count("placebos", 3)
    res["placebos_bad_prints_removed"] = plc
    log("placebos done")

    # ---------------- (4) all-night regressions with controls (2008-2026 and 2015-2026)
    stocks = [s for s in ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA"] if s in RON.columns]
    idio = RON[stocks].sub(RON["QQQ"], axis=0)
    jump = (idio.abs() > 0.04).any(axis=1)
    md = cal.month * 100 + cal.day
    earn = pd.Series(((md >= 120) & (md <= 208)) | ((md >= 420) & (md <= 508)) | ((md >= 720) & (md <= 808)) | ((md >= 1020) & (md <= 1108)), index=cal)
    regs = {}
    for t in ["QQQ", "SPY", "IWM"]:
        y = (RON[t] - rf).where(~bad[t]) * 1e4
        df = pd.DataFrame({"y": y, "fomc": fmask.astype(float), "rid_prev": RID[t].shift(1) * 1e4, "ron_prev": RON[t].shift(1) * 1e4,
                           "vix_prev": vix.shift(1), "jump": jump.astype(float)})
        for k, nm in [(0, "Mon"), (1, "Tue"), (3, "Thu"), (4, "Fri")]:
            df[nm] = (cal.dayofweek == k).astype(float)
        df["fomc_x_jump"] = df["fomc"] * df["jump"]
        regs[t] = {}
        for pp in ["validation_2008_2026", "recent_2015_2026"]:
            a, b = PER[pp]
            d = df.loc[a:b].dropna()
            out = {}
            for spec, cols in [("fomc_only", ["fomc"]), ("weekday", ["fomc", "Mon", "Tue", "Thu", "Fri"]),
                               ("weekday_reversal_vix", ["fomc", "Mon", "Tue", "Thu", "Fri", "rid_prev", "ron_prev", "vix_prev"]),
                               ("plus_megacap_jump_interaction", ["fomc", "Mon", "Tue", "Thu", "Fri", "rid_prev", "ron_prev", "vix_prev", "jump", "fomc_x_jump"])]:
                r = hac(d["y"].values, sm.add_constant(d[cols]).values, lags=5)
                out[spec] = {"fomc_bp": float(r.params[1]), "fomc_t": float(r.tvalues[1]), "n": int(len(d))}
                if "fomc_x_jump" in cols:
                    out[spec]["jump_bp"] = float(r.params[cols.index("jump") + 1])
                    out[spec]["fomc_x_jump_bp"] = float(r.params[cols.index("fomc_x_jump") + 1])
                    out[spec]["fomc_x_jump_t"] = float(r.tvalues[cols.index("fomc_x_jump") + 1])
                count("control_regressions")
            regs[t][pp] = out
    res["control_regressions_all_nights_bp"] = regs

    # ---------------- (5) earnings-season / mega-cap jump split of FOMC nights
    split = {}
    for t in ["QQQ", "SPY", "IWM", "XLU", "XLI", "RSP"]:
        if t not in RON.columns:
            continue
        x = (RON[t] - rf).where(~bad[t])
        e = x.reindex(fd).loc["2008":"2026"].dropna()
        ein = earn.reindex(e.index).values
        jin = jump.reindex(e.index).values
        split[t] = {"earnings_season_meetings": ev_stats(e[ein]), "other_meetings": ev_stats(e[~ein]),
                    "nights_with_megacap_jump": ev_stats(e[jin]), "nights_without_megacap_jump": ev_stats(e[~jin])}
        count("confound_splits", 4)
    sp = (RON["QQQ"] - RON["SPY"]).where(~bad["SPY"] & ~bad["QQQ"]).reindex(fd).loc["2008":"2026"].dropna()
    split["QQQ_minus_SPY"] = {"all": ev_stats(sp), "earnings_season_meetings": ev_stats(sp[earn.reindex(sp.index).values]),
                              "other_meetings": ev_stats(sp[~earn.reindex(sp.index).values])}
    # baseline: average overnight of the same weekday in earnings-season vs other windows (non-FOMC nights)
    base = {}
    xq = (RON["QQQ"] - rf).loc["2008":"2026"]
    nf = ~fmask.loc["2008":"2026"].values
    for nm, msk in [("earn_window", earn.loc["2008":"2026"].values), ("other", ~earn.loc["2008":"2026"].values)]:
        sel = nf & msk & (xq.index.dayofweek == 2)
        base[nm] = float(xq[sel].mean() * 1e4)
    split["QQQ_nonFOMC_wednesday_open_nights_mean_bp"] = base
    split["n_fomc_nights_with_megacap_jump_2008_2026"] = int(jump.reindex(fd).loc["2008":"2026"].sum())
    split["megacap_jump_definition"] = f"|r_on(stock) - r_on(QQQ)| > 4% for any of {stocks}"
    res["confounds"] = split
    log("confounds done")

    # ---------------- (5b) all-night regression: FOMC x earnings window, weekday dummies (2008-2026, 2015-2026)
    fx = {}
    for t in ["QQQ", "SPY", "IWM", "RSP", "XLU", "XLI"]:
        if t not in RON.columns:
            continue
        y = (RON[t] - rf).where(~bad[t]) * 1e4
        df = pd.DataFrame({"y": y, "fomc": fmask.astype(float), "earn": earn.astype(float)})
        df["fomc_x_earn"] = df["fomc"] * df["earn"]
        for k, nm in [(0, "Mon"), (1, "Tue"), (3, "Thu"), (4, "Fri")]:
            df[nm] = (cal.dayofweek == k).astype(float)
        fx[t] = {}
        for pp in ["validation_2008_2026", "recent_2015_2026"]:
            a, b = PER[pp]
            d = df.loc[a:b].dropna()
            cols = ["fomc", "earn", "fomc_x_earn", "Mon", "Tue", "Thu", "Fri"]
            r = hac(d["y"].values, sm.add_constant(d[cols]).values, lags=5)
            V_ = r.cov_params()
            b_sum = r.params[1] + r.params[3]
            se_sum = float(np.sqrt(V_[1, 1] + V_[3, 3] + 2 * V_[1, 3]))
            fx[t][pp] = {"fomc_outside_earn_bp": float(r.params[1]), "t": float(r.tvalues[1]),
                         "earn_window_nonfomc_bp": float(r.params[2]), "earn_t": float(r.tvalues[2]),
                         "fomc_x_earn_bp": float(r.params[3]), "fomc_x_earn_t": float(r.tvalues[3]),
                         "fomc_inside_earn_total_bp": float(b_sum), "fomc_inside_earn_t": float(b_sum / se_sum), "n": int(len(d))}
            count("fomc_x_earn_regressions")
    res["fomc_x_earnings_window_regression_bp"] = fx
    # strategy split by meeting type (QQQ, TQQQ actual)
    ssplit = {}
    for an, ck in [("QQQ", "QQQ"), ("TQQQ_actual", "TQQQ"), ("SPY", "SPY")]:
        ssplit[an] = {}
        for lab, keep in [("earnings_season_meetings_only", True), ("other_meetings_only", False)]:
            mk = fmask & (earn == keep)
            for pp in ["validation_2008_2026", "recent_2015_2026", "letf_validation_2017_2026"]:
                a, b = PER[pp]
                if an == "TQQQ_actual" and a < "2010-03-01":
                    continue
                g, n, m = strat(on[an], rf, mk, COST[ck], a, b, drop=bad_drop[an])
                o = sperf(g, n, m)
                ssplit[an][f"{lab}|{pp}"] = {k: o[k] for k in ["n_events", "event_mean_gross_bp", "event_t", "sr_gross", "sr_net",
                                                               "ff_alpha_ann_pct", "ff_alpha_t"]}
                count("strategy_split_variants")
    res["strategy_split_by_meeting_type"] = ssplit
    # breadth with bad prints removed (FOMC night minus other nights)
    br = {}
    for t in ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLI", "XLU", "XLF", "XLP", "XLV", "TLT", "RSP"]:
        if t not in RON.columns:
            continue
        br[t] = {}
        for spec, msk in [("as_N8", pd.Series(False, index=cal)), ("bad_prints_removed", bad[t])]:
            x = RON[t].where(~msk)
            for pp in ["validation_2008_2026", "recent_2015_2026"]:
                a, b = PER[pp]
                xx = x.loc[a:b].dropna()
                d = fmask.reindex(xx.index).values.astype(float)
                r = hac(xx.values * 1e4, np.column_stack([np.ones(len(xx)), d]), lags=5)
                br[t][f"{spec}|{pp}"] = {"diff_bp": float(r.params[1]), "t": float(r.tvalues[1]), "n_events": int(d.sum())}
        count("breadth_tests", 2)
    res["breadth_fomc_night_minus_other_nights"] = br

    # ---------------- (6) hourly exploratory (2024-2026): overnight vs first hour
    try:
        Ho, Hc = core.load("y3_hourly_open"), core.load("y3_hourly_close")
        hr = {}
        for t in ["QQQ", "TQQQ", "SPY"]:
            o, c = Ho[t].dropna(), Hc[t].dropna()
            od, oh, cd, ch = o.index.strftime("%Y-%m-%d"), o.index.strftime("%H:%M"), c.index.strftime("%Y-%m-%d"), c.index.strftime("%H:%M")
            rows = []
            for d in fd[fd >= "2024-02-05"]:
                pv = cal[cal.get_loc(d) - 1].strftime("%Y-%m-%d")
                ds = d.strftime("%Y-%m-%d")
                try:
                    pc = c[(cd == pv) & (ch == "15:30")].iloc[0]
                    po = o[(od == ds) & (oh == "09:30")].iloc[0]
                    p1 = c[(cd == ds) & (ch == "09:30")].iloc[0]
                except IndexError:
                    continue
                rows.append({"overnight": (po / pc - 1) * 1e4, "first_hour": (p1 / po - 1) * 1e4})
            df = pd.DataFrame(rows)
            hr[t] = {"n": int(len(df))}
            for k in ["overnight", "first_hour"]:
                hr[t][k + "_mean_bp"] = float(df[k].mean())
                hr[t][k + "_t"] = float(df[k].mean() / (df[k].std(ddof=1) / np.sqrt(len(df))))
            count("hourly_exploratory", 2)
        res["hourly_2024_2026_exploratory"] = hr
    except Exception as e:  # noqa: BLE001
        res["hourly_2024_2026_exploratory"] = {"error": str(e)}

    # ---------------- (7) capacity
    cap = {}
    for t in ["QQQ", "TQQQ", "SPY"]:
        dv = (V[t] * C[t])
        cap[t] = {}
        for pp, (a, b) in [("2008_2014", ("2008", "2014")), ("2010_2013", ("2010", "2013")), ("2015_2019", ("2015", "2019")),
                           ("2020_2026", ("2020", "2026"))]:
            x = dv.loc[a:b].dropna()
            if len(x) < 50:
                continue
            fdm = dv.reindex(fd).loc[a:b].dropna()
            cap[t][pp] = {"median_adv_musd": float(x.median() / 1e6), "fomc_day_median_dv_musd": float(fdm.median() / 1e6),
                          "10musd_as_pct_of_adv": float(1e7 / x.median() * 100),
                          "10musd_as_pct_of_open_auction_if_2pct_of_adv": float(1e7 / (0.02 * x.median()) * 100)}
    res["capacity"] = cap
    return res, on, (RON["QQQ"] - rf), earn, jump


def lucca_moench(cal, RCC, RON, RID, rf, fd, fmask):
    out = {}
    wd = cal.dayofweek.values
    pos = np.flatnonzero(fmask.values)
    for t, c in [("QQQ", 1.0), ("SPY", 0.75), ("TQQQ", 2.0)]:
        out[t] = {}
        x = RCC[t]
        ax = x - rf
        for pp, (a, b) in [("design", ("1994-01-01" if t == "SPY" else "1999-03-11", "2007-12-31")),
                           ("validation_2008_2026", PER["validation_2008_2026"]), ("recent_2015_2026", PER["recent_2015_2026"]),
                           ("letf_validation_2017_2026", PER["letf_validation_2017_2026"])]:
            if t == "TQQQ" and a < "2010-03-01":
                continue
            g, n, m = strat(x, rf, fmask, c, a, b)
            if m.sum() < 8:
                continue
            o = sperf(g, n, m, asset_ex=ax)
            s = (x - rf).loc[a:b].dropna()
            d = fmask.reindex(s.index).values.astype(float)
            r = hac(s.values * 1e4, np.column_stack([np.ones(len(s)), d]))
            o["in_minus_out_bp"] = float(r.params[1])
            o["in_minus_out_t"] = float(r.tvalues[1])
            if t != "TQQQ":
                xo = (x - rf).values
                pm = np.asarray((cal >= a) & (cal <= b))
                act, null, _ = placebo_weekday(xo, pos, pm, wd, B=2000)
                o["weekday_matched_placebo"] = pl_summary(act, null)
                # decomposition of the d0 close-to-close into overnight and intraday parts
                e_on = (RON[t] - rf).reindex(fd).loc[a:b].dropna()
                e_id = RID[t].reindex(fd).loc[a:b].dropna()
                o["d0_overnight_mean_bp"] = float(e_on.mean() * 1e4)
                o["d0_intraday_mean_bp"] = float(e_id.mean() * 1e4)
            out[t][pp] = o
            count("lucca_moench_variants")
    return out


def prehol(cal, RCC, rf):
    wk = pd.bdate_range(cal[0], cal[-1])
    closures = wk.difference(cal)
    unsched = pd.DatetimeIndex(UNSCHEDULED_CLOSURES)
    sched = closures.difference(unsched)
    pre_idx = np.unique(cal.searchsorted(sched) - 1)
    pre_idx = pre_idx[pre_idx >= 0]
    mask = pd.Series(False, index=cal)
    mask.iloc[pre_idx] = True
    out = {"n_closures": int(len(closures)), "n_scheduled_closures": int(len(sched)), "n_prehol_days": int(mask.sum()),
           "unscheduled_excluded": [str(d.date()) for d in unsched if d in closures],
           "closure_month_counts": pd.Series(sched.month).value_counts().sort_index().to_dict()}
    for t, c in [("SPY", 0.75), ("QQQ", 1.0), ("IWM", 1.0), ("TQQQ", 2.0)]:
        out[t] = {}
        x = RCC[t]
        ax = x - rf
        for pp, (a, b) in [("design_1993_2007", ("1993-02-01", "2007-12-31")), ("validation_2008_2026", PER["validation_2008_2026"]),
                           ("recent_2015_2026", PER["recent_2015_2026"]), ("letf_validation_2017_2026", PER["letf_validation_2017_2026"])]:
            if t == "TQQQ" and a < "2010-03-01":
                continue
            g, n, m = strat(x, rf, mask, c, a, b)
            if m.sum() < 8:
                continue
            o = sperf(g, n, m, asset_ex=ax)
            s = (x - rf).loc[a:b].dropna()
            d = mask.reindex(s.index).values.astype(float)
            r = hac(s.values * 1e4, np.column_stack([np.ones(len(s)), d]))
            o["in_minus_out_bp"] = float(r.params[1])
            o["in_minus_out_t"] = float(r.tvalues[1])
            out[t][pp] = o
            count("prehol_variants")
    return out


def figure(qx, fd, fmask, rf, earn, plc, rob):
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    ev = qx.reindex(fd).loc["2008":"2026"].dropna()
    s = pd.Series(np.where(fmask, qx, 0.0), index=qx.index).loc["2008":"2026"].fillna(0.0) - fmask.loc["2008":"2026"] * 2e-4
    s2 = s.copy()
    s2.loc[pd.Timestamp("2020-03-18")] = float(qx.loc[pd.Timestamp("2020-03-18")]) - 2e-4
    ax[0, 0].plot((1 + s).cumprod().index, (1 + s).cumprod().values, label="FOMC night QQQ, net 1bp (as N8)")
    ax[0, 0].plot((1 + s2).cumprod().index, (1 + s2).cumprod().values, label="incl. cancelled 2020-03-18 night", alpha=0.8)
    ax[0, 0].set_title("Cumulative net excess return, 2008-2026")
    ax[0, 0].legend(fontsize=8)
    cols = np.where(earn.reindex(ev.index).values, "tab:orange", "tab:blue")
    ax[0, 1].bar(range(len(ev)), ev.values * 1e4, color=cols)
    ax[0, 1].set_title("QQQ FOMC-eve overnight excess (bp); orange = earnings-season meeting")
    if ("QQQ", "validation_2008_2026") in NULLS:
        act, n1, n2 = NULLS[("QQQ", "validation_2008_2026")]
        ax[1, 0].hist(n1 * 1e4, bins=50, alpha=0.5, color="tab:red", label="random offset +-5..15d (N8 style)")
        ax[1, 0].hist(n2 * 1e4, bins=50, alpha=0.5, color="tab:green", label="weekday-matched nights")
        ax[1, 0].axvline(act * 1e4, color="k", lw=2, label="actual FOMC eve (bad print removed)")
        ax[1, 0].set_title("QQQ 2008-2026 placebo nulls (mean bp per night)")
        ax[1, 0].legend(fontsize=8)
    by = pd.Series(rob["by_year_mean_bp"])
    ax[1, 1].bar(by.index.astype(str), by.values)
    ax[1, 1].tick_params(axis="x", rotation=90)
    ax[1, 1].set_title("QQQ FOMC-eve overnight mean by year (bp)")
    fig.tight_layout()
    fig.savefig(private_figure("fig_N8V_fomc_night_verify.png"), dpi=120)  # withdrawn from results/ (data-terms audit)
    plt.close(fig)


def main():
    cal, O, C, A, V, RON, RCC, RID, bad, rf, chk, vix = load()
    fd, fmask, notd = fomc(cal)
    log("data", cal[0].date(), cal[-1].date(), len(cal), "FOMC days", len(fd), "not trading days", notd, "chk", chk)
    integ = data_integrity(cal, O, C, RON, bad, fd, chk)
    log("integrity", integ["open_equals_close_on_fomc_days_2008_2026"])
    fn, on, qx, earn, jump = fomc_night(cal, O, C, V, RON, RCC, RID, bad, rf, vix, fd, fmask)
    for an in ["QQQ", "TQQQ_x", "TQQQ_actual", "SPY"]:
        for k, o in fn["strategy"][an].items():
            if ("validation" in k or "recent" in k or "design" in k) and "cost1x" in k:
                log(f"{an:11s} {k:55s} ev {o['event_mean_gross_bp']:6.1f}bp t {o['event_t']:5.2f} SRg {o['sr_gross']:.2f} SRn {o['sr_net']:.2f} "
                    f"FF {o['ff_alpha_ann_pct']:.2f}% t {o['ff_alpha_t']:.2f} incr t {o.get('incr_alpha_t', np.nan):.2f} DD {o['max_dd_net_pct']:.1f}%")
    log("placebos", {t: {p: (round(v['random_offset_N8_style']['p_one_sided'], 4), round(v['weekday_matched']['p_one_sided'], 4),
                             round(v['weekday_matched']['null_mean_bp'], 1)) for p, v in d.items()} for t, d in fn["placebos_bad_prints_removed"].items()})
    log("controls", {t: {p: {s: (round(v['fomc_bp'], 1), round(v['fomc_t'], 2)) for s, v in d.items()} for p, d in dd.items()}
                     for t, dd in fn["control_regressions_all_nights_bp"].items()})
    log("confounds", {t: {k: (round(v['mean_bp'], 1), round(v['t'], 2), v['n']) for k, v in d.items() if isinstance(v, dict) and v and 'mean_bp' in v}
                      for t, d in fn["confounds"].items() if isinstance(d, dict)})
    lm = lucca_moench(cal, RCC, RON, RID, rf, fd, fmask)
    log("LM", {t: {p: (round(v['sr_net'], 2), round(v['ff_alpha_t'], 2), round(v['in_minus_out_t'], 2)) for p, v in d.items()} for t, d in lm.items()})
    ph = prehol(cal, RCC, rf)
    log("PREHOL n", ph["n_prehol_days"], {t: {p: (round(v['sr_gross'], 2), round(v['sr_net'], 2), round(v['ff_alpha_t'], 2), round(v['in_minus_out_t'], 2))
                                              for p, v in ph[t].items()} for t in ["SPY", "QQQ", "IWM", "TQQQ"]})
    figure(qx, fd, fmask, rf, earn, fn["placebos_bad_prints_removed"], fn["qqq_event_robustness_2008_2026"])

    n_mine = sum(VAR.values())
    t_val = fn["strategy"]["QQQ"]["validation_2008_2026|as_N8|cost1x"]["event_t"]
    p1 = float(stats.norm.sf(t_val))
    mt = {"N8_n_variants": 1183, "N8V_n_variants": n_mine, "qqq_validation_event_t": t_val, "p_one_sided": p1,
          "bonferroni_p_over_N8_variants": min(1.0, p1 * 1183), "bonferroni_p_over_N8_plus_N8V": min(1.0, p1 * (1183 + n_mine)),
          "note": "Post hoc: found by splitting the published Lucca-Moench window inside the validation sample. In-sample t survives "
                  "Bonferroni, but there is no untouched out-of-sample period; 1999-2007 shows no effect."}
    lit = {"Hu_Pan_Wang_Zhu": "NBER w25817 (2019), JFE 2022 (doi 10.1016/j.jfineco.2021.09.015): pre-announcement returns measured from the "
                              "4pm close, realized mostly overnight for NFP/ISM/GDP; pre-FOMC 4pm->2pm 27.1 bp, 1994-2018.",
           "Knox_Vissing_Jorgensen": "FEDS 2026-023 (dated 2025-08-25): 'a substantial average overnight return of about 20 bps the night "
                                     "before the FOMC'; 'the 20 bps per meeting overnight drift since March 2011'.",
           "Lucca_Moench": "JF 2015 (NY Fed SR 512, 2011): 2pm(d-1)->2pm(d) S&P 500 drift 49 bp, 1994-2011.",
           "verdict": "The FOMC-night effect is a sub-window of a published effect, and its overnight location after 2011 is itself "
                      "documented (Knox and Vissing-Jorgensen 2025). It is not a new survivor."}
    S = fn["strategy"]
    q = S["QQQ"]
    tq = S["TQQQ_x"]
    fx = fn["fomc_x_earnings_window_regression_bp"]["QQQ"]["validation_2008_2026"]
    verdicts = {
        "FOMC_night_QQQ": {
            "status": "weakened",
            "best_estimate_validation_net_sharpe": q["validation_2008_2026|bad_prints_dropped|cost1x"]["sr_net"],
            "reproduced": {k: q[k]["sr_net"] for k in ["validation_2008_2026|as_N8|cost1x", "validation_2008_2026|as_N8|cost2x",
                                                        "validation_2008_2026|bad_prints_dropped|cost1x", "recent_2015_2026|as_N8|cost1x",
                                                        "post_HPWZ_2019_06_2026|as_N8|cost1x", "letf_design_2010_2016|as_N8|cost1x"]},
            "incremental_alpha_t_vs_bh_fomcday_allnights": q["validation_2008_2026|as_N8|cost1x"]["incr_alpha_t"],
            "fomc_eve_excess_outside_earnings_windows_bp_t": [fx["fomc_outside_earn_bp"], fx["t"]],
            "fomc_eve_excess_inside_earnings_windows_bp_t": [fx["fomc_inside_earn_total_bp"], fx["fomc_inside_earn_t"]],
            "reasons": ["published effect (Knox-Vissing-Jorgensen 2025: ~20 bp overnight pre-FOMC drift since 2011; Hu-Pan-Wang-Zhu 2019/2022)",
                        "post hoc in the validation sample; absent 1999-2007; weak 2010-2016 (t 1.8, incremental t 0.6)",
                        "incremental t over B&H + FOMC-day close-to-close + all-nights overnight is below 3",
                        "concentrated in earnings-season meetings; outside them the excess over other nights is insignificant",
                        "one crash night (cancelled 2020-03-18, -5.8%) erases ~3 years of edge"]},
        "FOMC_night_TQQQ": {
            "status": "weakened",
            "best_estimate_validation_net_sharpe": tq["validation_2008_2026|bad_prints_dropped|cost1x"]["sr_net"],
            "letf_protocol_validation_2017_2026_net_sharpe": S["TQQQ_actual"]["letf_validation_2017_2026|as_N8|cost1x"]["sr_net"],
            "letf_protocol_design_2010_2016": {k: S["TQQQ_actual"]["letf_design_2010_2016|as_N8|cost1x"][k] for k in ["event_t", "sr_net", "ff_alpha_t"]},
            "reasons": ["same signal as QQQ x3 (not independent)", "TQQQ median ADV ~$72-87M in 2008-2014: $10M not executable at auctions",
                        "LETF-protocol design 2010-2016 fails (t 1.7)"]},
        "LuccaMoench_FOMC_day_close_to_close": {
            "status": "confirmed", "best_estimate_validation_net_sharpe": lm["QQQ"]["validation_2008_2026"]["sr_net"],
            "note": "weak verdict reproduced; dead in 2015-2026 for SPY; the remaining drift is the overnight part"},
        "PREHOL_pre_holiday": {
            "status": "confirmed", "best_estimate_validation_net_sharpe": ph["SPY"]["validation_2008_2026"]["sr_net"],
            "note": "weak verdict reproduced; design negative; no instrument reaches t 3"}}
    out = {"verdicts": verdicts,
           "meta": {"description": __doc__.strip(), "costs_one_way_bp": COST, "periods": PER, "variants": VAR,
                    "n_variants_N8V": n_mine, "runtime_s": time.time() - T0, "fomc_days_in_sample": int(len(fd))},
           "data_integrity": integ, "fomc_night": fn, "lucca_moench_close_to_close": lm, "prehol": ph,
           "multiple_testing": mt, "literature": lit}
    core.save_json(rnd(out), NAME)
    log("saved", RES / f"{NAME}.json", "n_variants", n_mine)


if __name__ == "__main__":
    main()
