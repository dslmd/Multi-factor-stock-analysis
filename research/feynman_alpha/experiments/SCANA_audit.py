"""SCANA audit: calendar (union-index) and leverage errors in the round-3 scripts (N1-N16 and verifiers).

Each part recomputes one affected number with corrected inputs and compares it with the reported value.
Originals are imported (never edited) where that is the cleanest way to rerun them.

  n16   N16 Russell event study ^RUT - ^GSPC: x_rut was differenced on the union calendar (crypto weekend rows,
        holiday rows of other assets) with pct_change(fill_method=None) -> every post-gap day dropped and the event
        windows shifted.  Recomputed on the indices' own (joint) trading days.
  n14   N14 LETF forced-flow features.  The panel (built 19:20 UTC) used y3_meta leverage as of then (current
        leverage, TSLQ -1, changed to -2 at 20:47) plus a hand-coded 'before 2020-04-01' override.  Rebuilt with
        (a) the 20:47 y3_leverage_history.csv ('history_file_2047', part_n14_asrun_history_file.json) and (b) the
        best-known regimes ('true_leverage' = history file + Direxion March-2020 press releases); pooled + FE
        regressions and drill-down strategies rerun.  Run:  python3 experiments/SCANA_audit.py n14 asrun,true_leverage
  n2    N2 time-varying LETF intensity Gamma_t (2024-02..2026-12) with the true regimes (TSLL/AAPU/AMZU/MSFU/GGLL/
        NVDU 1.5x to 2024-04-01, TSLQ -2x from 2024-07-16, MSTX 1.75x to 2024-10-29).
  n15   N15 single-stock LETF opening-print check with the true regimes.
  misc  leverage-table inventory per script; N5 SVXY_1X one-day check; N13 hourly-day shift count; N16 IWM check.
  n13   N13 closing-print regressions with next-trading-day alignment.
  n3v   N3V NUGT/DUST March-2020 'theory' with the press-release leverage; hedge-ratio days affected.
  assemble  merge the parts into results/SCANA_audit.json

Run:  OMP_NUM_THREADS=1 python3 experiments/SCANA_audit.py <part>
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXPD = ROOT / "experiments"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(EXPD))
import core  # noqa: E402

warnings.filterwarnings("ignore")
CACHE = ROOT / "data" / "cache_SCANA"
CACHE.mkdir(exist_ok=True)
RES = ROOT / "results"
CLEAN = ROOT / "data" / "clean"
END = pd.Timestamp("2026-12-29")
T0 = time.time()
N14_VERSIONS = ["asrun", "true_leverage"]
NVAR: dict = {}

HIST = pd.read_csv(CLEAN / "y3_leverage_history.csv", parse_dates=["start", "end"])
META = pd.read_csv(CLEAN / "y3_meta.csv", index_col=0)


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def nvar(name, n=1):
    NVAR[name] = NVAR.get(name, 0) + n


def rj(path):
    return json.load(open(path))


def clean(o, nd=6):
    """JSON-safe: NaN/inf -> None, numpy -> python, floats rounded to nd significant digits."""
    if isinstance(o, dict):
        return {str(k): clean(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v, nd) for v in o]
    if isinstance(o, (np.floating, float)):
        x = float(o)
        if not np.isfinite(x):
            return None
        return float(f"{x:.{nd}g}")
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    if isinstance(o, np.ndarray):
        return clean(o.tolist(), nd)
    return o


def save_part(name, obj):
    obj["_n_variants"] = dict(NVAR)
    obj["_runtime_s"] = time.time() - T0
    with open(CACHE / f"part_{name}.json", "w") as f:
        json.dump(clean(obj), f, indent=1)
    log("saved part", name)


def lev_hist(k, idx):
    """Daily leverage of ticker k on index idx as in y3_leverage_history.csv (pre-launch: first regime)."""
    g = HIST[HIST.ticker == k].sort_values("start")
    if len(g) == 0:
        return pd.Series(float(META.loc[k, "leverage"]) if k in META.index else np.nan, index=idx)
    s = pd.Series(np.nan, index=idx)
    for _, row in g.iterrows():
        s[idx >= row.start] = float(row.leverage)
    return s.bfill()


# Direxion press releases of 2020-03-27 ("Direxion Expedites the Change in Investment Objectives ... of Ten ... Funds")
# and 2020-03-31 ("Ten Funds Underexposed at Market Open"): BRZU RUSL NUGT DUST JNUG JDST ERX ERY GUSH DRIP went from
# +-300% to +-200% "effective after market close on March 31, 2020" (first 2x day 2020-04-01); on 2020-03-31 only they
# opened at the exposures below.  The 20:47 build of y3_leverage_history.csv put the switch on 2020-03-09 (GUSH), 03-10
# (DRIP), 03-17 (JNUG) and 03-18 (NUGT, DUST, JDST): those dates were wrong (change points fitted to noisy March-2020
# prints); the 21:22 rebuild moved them to 2020-04-01.  lev_true adds the one-day 2020-03-31 exposures.
FIX_2020 = {"NUGT": 2.1, "DUST": -2.3, "JNUG": 2.2, "JDST": -2.3, "ERX": 2.3, "ERY": -2.3, "GUSH": 2.3, "DRIP": -2.3}


# The 20:47 build of y3_leverage_history.csv (git 8ab626d, the version the audit brief quotes) switched these funds on
# the dates below; the 21:22 rebuild moved them to 2020-04-01 with an 'unreliable' flag for 2020-03-09..03-31.
OLD_2020_DATES = {"GUSH": "2020-03-09", "DRIP": "2020-03-10", "JNUG": "2020-03-17", "NUGT": "2020-03-18",
                  "DUST": "2020-03-18", "JDST": "2020-03-18"}


def lev_hist2047(k, idx):
    s = lev_hist(k, idx)
    if k in OLD_2020_DATES:
        sg = float(np.sign(s.dropna().iloc[-1]))
        s[(idx >= pd.Timestamp(OLD_2020_DATES[k])) & (idx < pd.Timestamp("2020-04-01"))] = 2.0 * sg
    return s


def lev_true(k, idx):
    """Best-known daily leverage: y3_leverage_history.csv with the March-2020 Direxion dates corrected."""
    s = lev_hist(k, idx)
    if k in FIX_2020:
        sg = float(np.sign(FIX_2020[k]))
        s[(idx >= pd.Timestamp("2020-03-01")) & (idx <= pd.Timestamp("2020-03-30"))] = 3.0 * sg
        s[idx == pd.Timestamp("2020-03-31")] = FIX_2020[k]
        s[idx >= pd.Timestamp("2020-04-01")] = 2.0 * sg
    return s


# ============================================================================================ N16
def part_n16():
    log("N16: Russell event study, union vs own calendar")
    out = {}
    CLOSE = core.load("y3_daily_close").loc[:END]
    RET = core.load("y3_daily_ret").loc[:END]

    def russell_dates():  # verbatim from N16
        o = {}
        for yv in range(1989, 2027):
            jun = pd.date_range(f"{yv}-06-01", f"{yv}-06-30", freq="W-FRI")
            if yv <= 2003:
                d = pd.Timestamp(f"{yv}-06-30")
            elif yv <= 2006:
                d = jun[-1]
            else:
                d = jun[-1] if jun[-1].day < 29 else jun[-2]
            o[yv] = d
        cal_all = CLOSE["^GSPC"].dropna().index
        return {yv: cal_all[cal_all <= d][-1] for yv, d in o.items()}

    def event_windows(x, event_dates, windows):  # verbatim from N16
        cal = x.index
        pos = np.searchsorted(cal.values, pd.DatetimeIndex(event_dates).values, side="right") - 1
        rows = []
        for d, p0 in zip(event_dates, pos):
            if p0 < 0 or cal[p0] != pd.Timestamp(d):
                continue
            row = {"date": pd.Timestamp(d)}
            for nm, (a, b) in windows.items():
                if p0 + a < 1 or p0 + b >= len(cal):
                    row[nm] = np.nan
                else:
                    row[nm] = float(x.iloc[p0 + a: p0 + b + 1].sum())
            rows.append(row)
        return pd.DataFrame(rows).set_index("date")

    def event_stats(ev, periods):  # verbatim from N16
        o = {}
        for k, (a, b) in periods.items():
            x = ev.loc[a:b].dropna()
            if len(x) < 5:
                continue
            sd = x.std(ddof=1)
            o[k] = {"n": int(len(x)), "mean_bp": float(x.mean() * 1e4), "median_bp": float(x.median() * 1e4),
                    "t": float(x.mean() / sd * np.sqrt(len(x))) if sd > 0 else np.nan, "hit": float((x > 0).mean())}
        return o

    RD = russell_dates()
    WIN_R = {"pre_-4..0": (-4, 0), "post_+1..+5": (1, 5), "post_+1..+10": (1, 10), "day0": (0, 0)}
    PER_R = {"1989_1999": ("1989-01-01", "1999-12-31"), "2000_2012": ("2000-01-01", "2012-12-31"),
             "2013_2026": ("2013-01-01", None), "all": (None, None)}
    x_orig = (CLOSE["^RUT"].pct_change(fill_method=None) - CLOSE["^GSPC"].pct_change(fill_method=None)).dropna()
    px = CLOSE[["^RUT", "^GSPC"]].dropna()
    x_joint = (px["^RUT"].pct_change() - px["^GSPC"].pct_change()).dropna()
    x_own = (CLOSE["^RUT"].dropna().pct_change() - CLOSE["^GSPC"].dropna().pct_change()).dropna()
    variants = {"as_reported_union_calendar": x_orig, "corrected_joint_calendar": x_joint,
                "corrected_own_calendars": x_own}
    rep_all = rj(RES / "N16_forced_rebalancing_flows.json")["part2_index_reconstitution"]["russell"]
    rep = rep_all["RUT_minus_GSPC"]
    tabs, evs = {}, {}
    for nm, x in variants.items():
        ev = event_windows(x, list(RD.values()), WIN_R)
        evs[nm] = ev
        tabs[nm] = {w: event_stats(ev[w], PER_R) for w in WIN_R}
        nvar("n16_rut_event_tables")
    out["reported_RUT_minus_GSPC"] = rep
    out["recomputed"] = tabs
    # combined trade per event: long RUT/short SPX over -4..0, then the reverse over +1..+5 (pre minus post)
    out["pre_minus_post_+1..+5"] = {nm: event_stats(evs[nm]["pre_-4..0"] - evs[nm]["post_+1..+5"], PER_R) for nm in variants}
    nvar("n16_rut_event_tables", len(variants))
    # reproduction check of the reported (buggy) table
    diffs = []
    for w in WIN_R:
        for pk in PER_R:
            if pk in rep.get(w, {}) and pk in tabs["as_reported_union_calendar"][w]:
                diffs.append(abs(rep[w][pk]["mean_bp"] - tabs["as_reported_union_calendar"][w][pk]["mean_bp"]))
    out["reproduction_max_abs_diff_mean_bp"] = float(max(diffs)) if diffs else None
    # calendar damage
    lost = x_joint.index.difference(x_orig.index)
    lost89 = lost[lost >= "1989-01-01"]
    out["calendar_damage"] = {
        "joint_trading_days_1989_2026": int(len(x_joint.loc["1989":])),
        "days_kept_by_union_version_1989_2026": int(len(x_orig.loc["1989":])),
        "days_lost_1989_2026": int(len(lost89)),
        "days_lost_before_2014_09": int((lost89 < "2014-09-01").sum()),
        "days_lost_since_2014_09": int((lost89 >= "2014-09-01").sum()),
        "share_of_lost_days_that_are_mondays_since_2014_09": float((lost89[lost89 >= "2014-09-01"].dayofweek == 0).mean()),
        "share_of_trading_days_lost_2015_2026": float(len(lost[lost >= "2015-01-01"]) / len(x_joint.loc["2015":])),
        "union_days_not_joint_trading_days": int(len(x_orig.index.difference(x_joint.index))),
        "joint_vs_own_calendar_days_differ": int(len(x_joint.index.symmetric_difference(x_own.index))),
    }
    d = (evs["corrected_joint_calendar"] - evs["as_reported_union_calendar"]) * 1e4
    out["per_event_change_bp"] = {w: {"median_abs": float(d[w].abs().median()), "max_abs": float(d[w].abs().max()),
                                      "n_events_changed_gt_1bp": int((d[w].abs() > 1).sum()),
                                      "n_events": int(d[w].notna().sum())} for w in WIN_R}
    out["per_event_bp"] = {str(k.date()): {"orig": {w: float(evs["as_reported_union_calendar"].loc[k, w] * 1e4) for w in WIN_R},
                                           "corrected": {w: float(evs["corrected_joint_calendar"].loc[k, w] * 1e4) for w in WIN_R}}
                           for k in evs["corrected_joint_calendar"].index}
    # sanity: the IWM-SPY event table N16 used for its claim (own-calendar returns) is reproduced by this code
    RUS_PER = {"all": (None, None), "design_2000_2012": ("2000-01-01", "2012-12-31"),
               "valid_2013_2026": ("2013-01-01", None), "recent_2015_2026": ("2015-01-01", None)}
    x_iwm = (RET["IWM"] - RET["SPY"]).dropna()
    ev_iwm = event_windows(x_iwm, [dd for yv, dd in RD.items() if yv >= 2000], WIN_R)
    iwm = {w: event_stats(ev_iwm[w], RUS_PER) for w in WIN_R}
    nvar("n16_iwm_event_table_check")
    dmax = 0.0
    for w in WIN_R:
        for pk in RUS_PER:
            if pk in rep_all["IWM_minus_SPY"].get(w, {}) and pk in iwm[w]:
                dmax = max(dmax, abs(rep_all["IWM_minus_SPY"][w][pk]["mean_bp"] - iwm[w][pk]["mean_bp"]))
    out["iwm_minus_spy_check_max_abs_diff_mean_bp"] = dmax
    # IWM-SPY computed from adjclose on the joint calendar (independent of y3_daily_ret)
    A = core.load("y3_daily_adjclose").loc[:END]
    pa = A[["IWM", "SPY"]].dropna()
    x_iwm2 = (pa["IWM"].pct_change() - pa["SPY"].pct_change()).dropna()
    ev2 = event_windows(x_iwm2, [dd for yv, dd in RD.items() if yv >= 2000], WIN_R)
    out["iwm_minus_spy_adjclose_joint_calendar"] = {w: event_stats(ev2[w], RUS_PER) for w in ["pre_-4..0", "post_+1..+5", "day0"]}
    nvar("n16_iwm_event_table_check")
    save_part("n16", out)


# ============================================================================================ N14
def part_n14():
    import statsmodels.api as sm
    import N14_ml_benchmark_kitchen_sink as n14
    log("N14: LETF forced-flow features with true leverage regimes")
    out = {}
    D = {k: core.load(f"y3_daily_{k}") for k in ["adjclose", "close", "volume"]}
    spy = D["adjclose"]["SPY"]
    cal = spy.index[spy.notna() & (spy.index <= n14.END)]
    A = D["adjclose"].reindex(cal)
    C = D["close"].reindex(cal)
    V = D["volume"].reindex(cal)
    del D
    A, C = A.where(A > 0), C.where(C > 0)
    R = A.pct_change(fill_method=None)
    R = R.where((R > -0.95) & (R < 3.0))
    DV = (C * V).where(V > 0)
    DV21 = DV.rolling(21, min_periods=5).mean()
    U = n14.UNIV

    def lev_asrun(k):
        """What N14 used: y3_meta leverage at 19:20 UTC (= current meta except TSLQ, which was -1 until the 20:47
        rebuild) and its LEV_BEFORE_2020_04 override."""
        L = -1.0 if k == "TSLQ" else float(META.loc[k, "leverage"])
        s = pd.Series(L, index=cal)
        if k in n14.LEV_BEFORE_2020_04:
            s[cal < pd.Timestamp("2020-04-01")] = n14.LEV_BEFORE_2020_04[k]
        return s

    def lev_corr(k):
        return lev_true(k, cal)

    def build(levfun):
        share = pd.DataFrame(0.0, index=cal, columns=U)
        flow = pd.DataFrame(0.0, index=cal, columns=U)
        for u in U:
            base = n14.LETF_PROXY_OF.get(u, u)
            ks = [k for k in n14.LETF_ON.get(base, []) if k in DV21.columns]
            if not ks:
                continue
            num = pd.Series(0.0, index=cal)
            for k in ks:
                Lk = levfun(k)
                num = num + (Lk * (Lk - 1)) * DV21[k].fillna(0.0)
            sh = (num / (num + DV21[base])).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            share[u] = sh
            sb_ = R[base].rolling(63, min_periods=40).std().clip(lower=0.0015)
            flow[u] = (sh * R[base] / sb_).fillna(0.0)
        return share, flow

    sh_a, fl_a = build(lev_asrun)
    sh_c, fl_c = build(lev_corr)
    panel = pd.read_parquet(n14.CACHE / "panel.parquet")
    wide = n14.load_wide()
    calw = wide["r"].index
    assert calw.equals(cal), "calendar mismatch with the N14 cache"
    tp, npo = panel["tpos"].to_numpy(), panel["npos"].to_numpy()
    sa = sh_a.to_numpy()[tp, npo]
    sc = sh_c.to_numpy()[tp, npo]
    out["reproduction"] = {
        "max_abs_diff_share_asrun_vs_cached_panel": float(np.nanmax(np.abs(sa - panel["letf_share"].to_numpy(np.float64)))),
        "max_abs_diff_flow_asrun_vs_cached_panel": float(np.nanmax(np.abs(fl_a.to_numpy()[tp, npo] - panel["letf_flow"].to_numpy(np.float64)))),
    }
    log("reproduction", out["reproduction"])
    # where the share changes
    chg = {}
    for u in ["TSLA", "NVDA", "AAPL", "AMZN", "MSFT", "GOOGL", "META", "AVGO", "COIN", "MSTR", "XOP", "GDX", "XLE"]:
        if u not in U:
            continue
        a_, c_ = sh_a[u], sh_c[u]
        dd = (c_ - a_)
        m = dd.abs() > 1e-9
        rec = {"days_changed": int(m.sum())}
        if m.any():
            rec.update({"first": str(dd.index[m][0].date()), "last": str(dd.index[m][-1].date()),
                        "mean_share_asrun_on_changed_days": float(a_[m].mean()),
                        "mean_share_true_on_changed_days": float(c_[m].mean()),
                        "max_abs_change": float(dd.abs().max())})
        for a, b in [("2022-08-01", "2024-04-01"), ("2024-07-16", "2026-12-29")]:
            rec[f"mean_share_asrun_{a[:7]}_{b[:7]}"] = float(a_.loc[a:b].mean())
            rec[f"mean_share_true_{a[:7]}_{b[:7]}"] = float(c_.loc[a:b].mean())
        chg[u] = rec
    out["share_changes_by_asset"] = chg
    out["panel_rows_with_share_change"] = {"n": int((np.abs(sc - sa) > 1e-7).sum()), "of": int(len(sa)),
                                           "n_eval_2015_2026": int(((np.abs(sc - sa) > 1e-7) & (panel["date"] >= "2015-01-01").to_numpy()).sum())}

    pan_c = panel.copy()
    pan_c["letf_share"] = sc.astype(np.float32)
    pan_c["letf_flow"] = fl_c.to_numpy()[tp, npo].astype(np.float32)
    sh_h, fl_h = build(lambda k: lev_hist2047(k, cal))
    pan_h = panel.copy()
    pan_h["letf_share"] = sh_h.to_numpy()[tp, npo].astype(np.float32)
    pan_h["letf_flow"] = fl_h.to_numpy()[tp, npo].astype(np.float32)
    allv = {"asrun": panel, "history_file_2047": pan_h, "true_leverage": pan_c}
    versions = {k: allv[k] for k in N14_VERSIONS}
    out["share_diff_true_vs_history_file"] = {"panel_rows_differing": int((np.abs(sc - sh_h.to_numpy()[tp, npo]) > 1e-7).sum())}

    # ---------------- regressions (verbatim N14 logic; placebo RNG re-seeded so both versions use the same draws)
    def regressions(pnl):
        pooled = {}
        for tg in n14.TARGETS:
            for pk in ["oos_2008_2026", "eval_2015_2026"]:
                a, b = n14.PERIODS[pk]
                d = pnl[(pnl["date"] >= a) & (pnl["date"] <= b)][["date", "r0", "letf_flow", "letf_share", f"y_{tg}"]].dropna()
                d = d[d["letf_share"] > 0]
                yv = d[f"y_{tg}"].clip(-n14.WINSOR, n14.WINSOR)
                X = sm.add_constant(d[["r0", "letf_flow", "letf_share"]].astype(float))
                mfit = sm.OLS(yv.astype(float), X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["date"])[0]})
                pooled[f"{tg}_{pk}"] = {"coef_flow": float(mfit.params["letf_flow"]), "t_flow": float(mfit.tvalues["letf_flow"]),
                                        "coef_share": float(mfit.params["letf_share"]), "t_share": float(mfit.tvalues["letf_share"]),
                                        "n": int(len(d))}
                nvar("n14_pooled_regressions")
        shares_w = n14.wide_from_long(pnl, pnl["letf_share"].to_numpy(np.float64), cal, U)
        cov_cols = [j for j, u in enumerate(U) if (shares_w[u] > 0).any()]
        rng_pl = np.random.default_rng(7)

        def letf_fe_reg(d, tg, share_vals):
            yv = d[f"y_{tg}"].clip(-n14.WINSOR, n14.WINSOR).to_numpy(float)
            r0v = d["r0"].to_numpy(float)
            flow = share_vals * r0v
            codes, uniq = pd.factorize(d["ticker"])
            cols = [flow, share_vals]
            for j in range(len(uniq)):
                mj = (codes == j).astype(float)
                cols.append(mj * r0v)
                cols.append(mj)
            X = np.column_stack(cols)
            mfit = sm.OLS(yv, X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["date"])[0]})
            return float(mfit.params[0]), float(mfit.tvalues[0])

        fe = {}
        for tg in n14.TARGETS:
            for pk, (a, b) in {"oos_2008_2026": n14.PERIODS["oos_2008_2026"], "2008_2014": n14.PERIODS["2008_2014"],
                               "eval_2015_2026": n14.PERIODS["eval_2015_2026"], "2020_2026": n14.PERIODS["2020_2026"]}.items():
                d = pnl[(pnl["date"] >= a) & (pnl["date"] <= b)][["date", "ticker", "tpos", "npos", "r0", "letf_share",
                                                                  f"y_{tg}"]].dropna()
                d = d[d["letf_share"] > 0]
                c_act, t_act = letf_fe_reg(d, tg, d["letf_share"].to_numpy(float))
                nvar("n14_fe_regressions")
                rec = {"flow_coef": c_act, "flow_t": t_act, "n": int(len(d))}
                if tg == "ID" or pk == "eval_2015_2026":
                    tpl = []
                    for _ in range(40 if tg == "ID" else 20):
                        while True:
                            perm = rng_pl.permutation(cov_cols)
                            if not np.any(perm == np.array(cov_cols)):
                                break
                        mp = np.arange(len(U))
                        mp[cov_cols] = perm
                        sh_pl = shares_w.to_numpy()[d["tpos"].to_numpy(), mp[d["npos"].to_numpy()]]
                        tpl.append(letf_fe_reg(d, tg, np.nan_to_num(sh_pl))[1])
                    tpl = np.array(tpl)
                    nvar("n14_fe_placebo_fits", len(tpl))
                    rec.update({"placebo_t_mean": float(tpl.mean()), "placebo_t_sd": float(tpl.std()),
                                "placebo_frac_t_below_actual": float(np.mean(tpl <= t_act)), "n_placebo": int(len(tpl))})
                fe[f"{tg}_{pk}"] = rec
                log("FE", tg, pk, round(c_act, 4), round(t_act, 2))
        return pooled, fe

    # ---------------- drill-down strategies (verbatim N14 weights / evaluator / incremental alpha vs B_ baselines)
    sig = wide["sig"]
    ev = n14.Evaluator(wide, cal)
    pan = {f: n14.wide_from_long(panel, panel[f].to_numpy(np.float64), cal, U) for f in ["m12_1", "r0", "m5", "m252"]}
    elig = pan["r0"].notna()
    bW = {"B_XSmom12_1": n14.xs_weights(pan["m12_1"], sig), "B_XSrev1d": n14.xs_weights(-pan["r0"], sig),
          "B_XSrev5d": n14.xs_weights(-pan["m5"], sig), "B_TSmom12": n14.ts_weights(pan["m252"], sig),
          "B_RPlong": n14.ts_weights(pan["r0"].where(elig, np.nan) * 0 + 1, sig, kind="long")}
    b_impls = {"B_XSmom12_1": ["CC_s0", "CC_s1"], "B_XSrev1d": ["CC_s0", "CC_s1", "ON_s0", "ID_s0"],
               "B_XSrev5d": ["CC_s0", "CC_s1"], "B_TSmom12": ["CC_s0", "CC_s1"],
               "B_RPlong": ["CC_s0", "CC_s1", "ON_s0", "ON_s1", "ID_s0", "ID_s1"]}
    dfs = {}
    for b, W in bW.items():
        for impl in b_impls[b]:
            dfs[f"{b}|{impl}"] = ev.run(W, impl)
    W_spy = pd.DataFrame(np.nan, index=cal, columns=U)
    W_spy["SPY"] = 1.0
    for impl in ["ON_s0", "ID_s0"]:
        dfs[f"B_SPY|{impl}"] = ev.run(W_spy[["SPY"]], impl)
    s2 = wide["r"]["SPY"].rolling(63, min_periods=40).var()
    W_vm = W_spy[["SPY"]].copy()
    W_vm["SPY"] = (s2.expanding(252).mean() / s2).clip(upper=3.0)
    dfs["B_SPYvolman|CC_s1"] = ev.run(W_vm, "CC_s1")
    base_for = {"CC_s0": ["B_XSmom12_1|CC_s0", "B_XSrev1d|CC_s0", "B_XSrev5d|CC_s0", "B_TSmom12|CC_s0", "B_RPlong|CC_s0"],
                "CC_s1": ["B_XSmom12_1|CC_s1", "B_XSrev1d|CC_s1", "B_XSrev5d|CC_s1", "B_TSmom12|CC_s1", "B_RPlong|CC_s1",
                          "B_SPYvolman|CC_s1"],
                "ON_s0": ["B_RPlong|ON_s0", "B_XSrev1d|ON_s0", "B_SPY|ON_s0"], "ON_s1": ["B_RPlong|ON_s1"],
                "ID_s0": ["B_RPlong|ID_s0", "B_XSrev1d|ID_s0", "B_SPY|ID_s0"], "ID_s1": ["B_RPlong|ID_s1"]}

    def drill(pnl):
        sh_w = n14.wide_from_long(pnl, pnl["letf_share"].to_numpy(np.float64), cal, U)
        fl_w = n14.wide_from_long(pnl, pnl["letf_flow"].to_numpy(np.float64), cal, U)
        covered = sh_w > 0
        specs = {"D_XSletf_share": (n14.xs_weights(sh_w, sig), ["CC_s1", "ON_s0", "ON_s1", "ID_s0", "ID_s1"]),
                 "D_XSletf_flow_rev": (n14.xs_weights(-fl_w, sig), ["CC_s0", "CC_s1", "ON_s0", "ON_s1", "ID_s0", "ID_s1"]),
                 "D_TSletf_flow_rev": (n14.ts_weights(-fl_w.where(covered), sig), ["CC_s0", "CC_s1", "ON_s0", "ON_s1", "ID_s0"])}
        o = {}
        for nm, (W, impls) in specs.items():
            for impl in impls:
                df = ev.run(W, impl)
                rec = {}
                for pk in ["oos_2008_2026", "eval_2015_2026"]:
                    a, b = n14.PERIODS[pk]
                    s_ = n14.summarize(df, a, b, alpha=True)
                    bases = {k: dfs[k] for k in base_for[impl]}
                    inc = n14.incremental(df, bases, a, b)
                    rec[pk] = {"sr_gross": s_["sr_gross"], "sr_net": s_["sr_net"], "t_gross": s_["t_gross"],
                               "alpha_t": s_["alpha_t"], "incremental_alpha_t": inc["alpha_t"],
                               "breakeven_bps": s_["breakeven_bps"]}
                o[f"{nm}|{impl}"] = rec
                nvar("n14_drilldown_strategies")
        return o

    rep = rj(RES / "N14_ml_benchmark_kitchen_sink.json")
    out["reported"] = {"letf_pooled_regression": rep["letf_pooled_regression"], "letf_fe_regression": rep["letf_fe_regression"],
                       "strategies": {k: {pk: {kk: rep["strategies"][k][pk].get(kk) for kk in ["sr_gross", "sr_net", "t_gross", "alpha_t"]}
                                          for pk in ["oos_2008_2026", "eval_2015_2026"]}
                                      for k in rep["strategies"] if k.startswith("D_XSletf") or k.startswith("D_TSletf")},
                       "incremental_alpha_t": {k: {pk: v[pk].get("alpha_t") for pk in v} for k, v in rep["incremental_alpha"].items()
                                               if k.startswith("D_XSletf") or k.startswith("D_TSletf")}}
    tag = "n14_" + "_".join(N14_VERSIONS)
    for vn, pnl in versions.items():
        log("version", vn)
        o = {}
        o["drilldown"] = drill(pnl)
        log("drill done")
        o["letf_pooled_regression"], o["letf_fe_regression"] = regressions(pnl)
        out[vn] = o
        save_part(tag, out)
    save_part(tag, out)


# ============================================================================================ N2
def part_n2():
    import N2_intraday_momentum_last_half_hour as n2
    log("N2: time-varying Gamma with true leverage regimes")
    out = {}
    D = n2.daily_inputs()
    HP = n2.build_hourly_panel(D)
    days, R, sig = HP["days"], HP["R"], HP["sig"]
    T = len(days)
    IDXB = n2.block_idx(T)            # same draws as N2's main (first use of the module RNG)
    zS, zY = R["s1530"] / sig, R["r_last"] / sig
    rep = rj(RES / "N2_intraday_momentum_last_half_hour.json")
    aum = json.load(open(n2.CACHE / "letf_aum_snapshot.json"))["aum_usd"]
    UND = n2.STK_X + ["QQQ", "SPY", "IWM", "DIA", "SOXX", "XLK", "XLF", "XLE", "XLV", "XLRE", "XLY", "XLU"]

    def intensity(mode):
        lev = META[META.category.str.startswith("letf")].copy()
        lev["aum"] = pd.Series(aum)
        lev = lev[~lev.index.str.endswith(".L")]
        if mode == "asrun":
            lev.loc["TSLQ", "leverage"] = -1.0       # y3_meta before the 20:47 rebuild
        dvol = (D["close"] * D["vol"]).reindex(days)
        adv_window = dvol.loc[days.min():days.max()]
        rows = []
        for und in UND:
            ks = lev.index[lev.underlying == und].tolist()
            mult = sum(lev.loc[k, "leverage"] * (lev.loc[k, "leverage"] - 1) * (lev.loc[k, "aum"] or 0) for k in ks)
            adv = float(adv_window[und].mean()) if und in adv_window else np.nan
            rows.append({"underlying": und, "rebal_mult_usd": float(mult), "adv_usd": adv,
                         "gamma_aum_snapshot": float(mult / adv) if adv and adv > 0 else np.nan})
        tab = pd.DataFrame(rows).set_index("underlying")
        dv60 = (D["close"] * D["vol"]).rolling(60, min_periods=20).mean().shift(1)
        gam_t = {}
        for und in n2.STK_X:
            ks = [k for k in lev.index[lev.underlying == und] if k in dv60.columns]
            acc = None
            for k in ks:
                a_now = lev.loc[k, "aum"] or 0.0
                dvn = dv60[k].loc[:days.max()].dropna()
                if len(dvn) == 0 or a_now <= 0:
                    continue
                ratio = a_now / dvn.iloc[-1]
                L = lev.loc[k, "leverage"] if mode == "asrun" else lev_true(k, dv60.index)
                term = L * (L - 1) * dv60[k] * ratio
                acc = term.fillna(0.0) if acc is None else acc + term.fillna(0.0)
            gam_t[und] = pd.Series(0.0, index=dv60.index) if acc is None else acc / dv60[und]
        G = pd.DataFrame(gam_t).reindex(days)
        tab["gamma_tv_mean"] = G.mean().reindex(tab.index)
        return tab, G

    xs_rep = pd.DataFrame(rep["letf_xsection"]["table"]).set_index("ticker")
    rng = np.random.default_rng(20261230)
    for mode in ["asrun", "true_leverage"]:
        tab, G = intensity(mode)
        nvar("n2_gamma_builds")
        o = {"gamma_table": tab[["gamma_aum_snapshot", "gamma_tv_mean"]].loc[n2.STK_X].to_dict(orient="index")}
        xs = pd.DataFrame({"beta": xs_rep["beta"], "beta_own": xs_rep["beta_own"],
                           "g_snap": tab.loc[n2.STK_X, "gamma_aum_snapshot"], "g_tv": tab.loc[n2.STK_X, "gamma_tv_mean"]})
        rc = {}
        for gcol in ["g_snap", "g_tv"]:
            for bcol in ["beta", "beta_own"]:
                rho = xs[[bcol, gcol]].corr(method="spearman").iloc[0, 1]
                perm = np.array([pd.Series(rng.permutation(xs[bcol].values)).corr(xs[gcol].reset_index(drop=True), method="spearman")
                                 for _ in range(5000)])
                rc[f"{bcol}_vs_{gcol}"] = {"spearman": float(rho), "perm_p_one_sided": float((perm >= rho).mean())}
                nvar("n2_spearman")
        o["rank_corr"] = rc
        o["rank_g_tv"] = xs["g_tv"].rank(ascending=False).to_dict()
        Gz = np.log1p(G[n2.STK_X].clip(lower=0))
        Gz = (Gz - np.nanmean(Gz.values)) / np.nanstd(Gz.values)
        pr = n2.pooled_ols(zY[n2.STK_X], [zS[n2.STK_X], zS[n2.STK_X] * Gz, Gz], days, IDXB, ["sofar", "sofar_x_gamma", "gamma"])
        pr.pop("_boot", None)
        o["panel_gamma_interaction"] = pr
        nvar("n2_panel_interaction")
        pre = days < pd.Timestamp("2024-08-15")
        o["mstr_gamma_tv_mean"] = {"pre_2024-08-15": float(G["MSTR"][pre].mean()), "post": float(G["MSTR"][~pre].mean())}
        out[mode] = o
        log(mode, "g_tv TSLA", o["gamma_table"]["TSLA"], "panel x", pr.get("sofar_x_gamma"))
    out["reported"] = {"panel_gamma_interaction": rep["panel_gamma_interaction"], "rank_corr": rep["letf_xsection"]["rank_corr"],
                       "g_tv": xs_rep["g_tv"].to_dict(), "g_snap": xs_rep["g_snap"].to_dict(),
                       "mstr": rep["mstr_letf_launch"]}
    save_part("n2", out)


# ============================================================================================ N15
def part_n15():
    import statsmodels.api as sm
    import N15_liquid_single_names as n15
    log("N15: single-stock LETF opening-print check with true leverage regimes")
    A0 = core.load("y3_daily_adjclose")
    cal = A0["SPY"].dropna().index
    cal = cal[cal >= "1993-02-01"]
    ld = lambda f: core.load(f"y3_daily_{f}").reindex(cal)  # noqa: E731
    A, C, O, V = A0.reindex(cal), ld("close"), ld("open"), ld("volume")
    A, C, O = A.where(A > 0), C.where(C > 0), O.where(O > 0)
    AO = O * A / C
    ret = A.pct_change(fill_method=None)
    on = AO / A.shift(1) - 1
    idr = C / O - 1
    out = {}
    for mode in ["hardcoded", "true_leverage"]:
        rows = []
        for L_, U_, lev in n15.LETF_PAIRS:
            if L_ not in A.columns:
                continue
            df = pd.DataFrame({"idL": idr[L_], "idU": idr[U_], "onL": on[L_], "onU": on[U_], "rL": ret[L_], "rU": ret[U_],
                               "dvL": (C[L_] * V[L_]), "dvU": (C[U_] * V[U_])}).dropna()
            df = df[(df.index >= "2022-01-01")]
            df = df[(df["dvL"] > 0)]
            if len(df) < 120:
                continue
            df = df.iloc[20:]
            if mode == "hardcoded" or L_ not in set(HIST.ticker):
                levs = pd.Series(float(lev), index=df.index)
            else:
                levs = lev_true(L_, df.index)
            b_id = sm.OLS(df["idL"], sm.add_constant(df["idU"])).fit()
            b_sc = sm.OLS(df["idL"] / levs, sm.add_constant(df["idU"])).fit()
            u_on = df["onL"] - levs * df["onU"]
            u_id = df["idL"] - levs * df["idU"]
            m = sm.OLS(u_id, sm.add_constant(u_on)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
            rows.append({"letf": L_, "und": U_, "lev_hardcoded": lev, "lev_used_mean": float(levs.mean()),
                         "n": int(len(df)), "beta_id": float(b_id.params["idU"]),
                         "beta_id_over_lev": float(b_id.params["idU"] / lev) if mode == "hardcoded" else float(b_sc.params["idU"]),
                         "sd_open_dev_bp": float(u_on.std() * 1e4), "slope_catchup": float(m.params.iloc[1]),
                         "t_catchup": float(m.tvalues.iloc[1])})
            nvar("n15_letf_pairs")
        tab = pd.DataFrame(rows).set_index("letf")
        out[mode] = {"median_beta_id_over_lev": float(tab["beta_id_over_lev"].median()),
                     "median_open_deviation_sd_bp": float(tab["sd_open_dev_bp"].median()),
                     "median_catchup_slope": float(tab["slope_catchup"].median()),
                     "n_pairs": int(len(tab)),
                     "affected_pairs": tab.loc[[t for t in ["TSLL", "TSLR", "TSLQ", "NVDL", "NVDU", "NVD", "AAPU", "AMZU",
                                                            "MSFU", "GGLL", "CONL", "MSTX"] if t in tab.index]].to_dict(orient="index")}
    rep = rj(RES / "N15_liquid_single_names.json")

    def find(o, key):
        if isinstance(o, dict):
            if key in o:
                return o
            for v in o.values():
                r = find(v, key)
                if r is not None:
                    return r
        return None
    rr = find(rep, "median_beta_id_over_lev")
    out["reported"] = {k: rr.get(k) for k in ["median_beta_id_over_lev", "median_r2_id", "median_open_deviation_sd_bp",
                                              "median_catchup_slope"]} if rr else None
    if rr:
        out["reported_affected_pairs"] = {p["letf"]: {k: p.get(k) for k in ["lev", "beta_id", "sd_open_dev_bp", "slope_catchup", "t_catchup"]}
                                          for p in rr["pairs"] if p["letf"] in out["hardcoded"]["affected_pairs"]}
    save_part("n15", out)


# ============================================================================================ misc
def part_misc():
    log("misc: leverage inventory, N5 SVXY day, N13 hourly-day shifts")
    out = {}
    C = core.load("y3_daily_close")
    tdays = C["SPY"].dropna().index
    tdays = tdays[tdays <= END]

    def mismatches(assumed: dict, label: str, lo="1900-01-01", hi=END):
        """assumed: ticker -> function(idx) -> Series of the leverage the script used (inside [lo, hi])."""
        rows = []
        for k, f in assumed.items():
            if k not in C.columns:
                continue
            idx = C[k].dropna().index
            idx = idx[(idx <= hi) & (idx >= pd.Timestamp(lo))]
            if len(idx) == 0:
                continue
            a = f(idx)
            t = lev_true(k, idx)
            bad = (a - t).abs() > 1e-9
            if bad.any():
                bi = idx[bad.to_numpy()]
                la, lt = float(a[bad].iloc[0]), float(t[bad].iloc[0])
                rows.append({"ticker": k, "assumed": la, "true": lt, "first_day": str(bi[0].date()), "last_day": str(bi[-1].date()),
                             "n_days": int(bad.sum()), "share_of_fund_days": float(bad.mean()),
                             "L(L-1)_assumed": la * (la - 1), "L(L-1)_true": lt * (lt - 1)})
        nvar("misc_inventory_scripts")
        return rows

    const = lambda L: (lambda idx: pd.Series(float(L), index=idx))  # noqa: E731

    # N14 as run (y3_meta at 19:20 + LEV_BEFORE_2020_04)
    import N14_ml_benchmark_kitchen_sink as n14
    n14_t = sorted({k for v in n14.LETF_ON.values() for k in v if k in META.index})

    def n14_f(k):
        def f(idx):
            s = pd.Series(-1.0 if k == "TSLQ" else float(META.loc[k, "leverage"]), index=idx)
            if k in n14.LEV_BEFORE_2020_04:
                s[idx < pd.Timestamp("2020-04-01")] = n14.LEV_BEFORE_2020_04[k]
            return s
        return f
    out["N14_letf_forced_flow"] = mismatches({k: n14_f(k) for k in n14_t}, "N14")
    # N2 and N11: y3_meta current leverage as of their runs (TSLQ -1), no regime changes
    import N2_intraday_momentum_last_half_hour as n2
    as_run = lambda k: const(-1.0 if k == "TSLQ" else META.loc[k, "leverage"])  # noqa: E731
    n2_t = [k for k in META.index if META.loc[k, "underlying"] in n2.STK_X and str(META.loc[k, "category"]).startswith("letf")
            and not k.endswith(".L")]
    out["N2_gamma_tv_hourly_sample"] = mismatches({k: as_run(k) for k in n2_t}, "N2", lo="2024-02-06", hi=pd.Timestamp("2026-12-29"))
    n11_t = [k for k in META.index if str(META.loc[k, "category"]) == "letf_stock" and not k.endswith(".L")]
    out["N11_letf_stock_2016_2026"] = mismatches({k: as_run(k) for k in n11_t}, "N11", lo="2016-01-01")
    # N15 hard-coded LETF_PAIRS
    import N15_liquid_single_names as n15
    out["N15_LETF_PAIRS"] = mismatches({L_: const(lev) for L_, _, lev in n15.LETF_PAIRS if L_ in META.index}, "N15")
    # N1 cached meta (one change date per fund)
    m1 = pd.read_csv(ROOT / "data" / "cache_N1" / "letf_meta_n1.csv")

    def n1_f(row):
        def f(idx):
            s = pd.Series(float(row.leverage), index=idx)
            if isinstance(row.lev_change_date, str) and row.lev_change_date:
                s[idx >= pd.Timestamp(row.lev_change_date)] = float(row.lev_after)
            return s
        return f
    out["N1_letf_meta_n1"] = mismatches({row.ticker: n1_f(row) for row in m1.itertuples() if row.ticker in META.index}, "N1")
    # N3V / N13V read the 19:30 history (git 0900bbf): NUGT/DUST 3x from launch (2x until 2011-12-01 in truth)
    out["N3V_N13V_history_19_30_version"] = mismatches(
        {k: (lambda idx, k=k: lev_hist2047(k, idx).where(idx >= "2011-12-02", 3.0 if k == "NUGT" else -3.0) if k in ("NUGT", "DUST")
             else lev_hist2047(k, idx)) for k in FIX_2020}, "N3V")
    R = core.load("y3_daily_ret")
    # 2020 regime-change windows that N1/N3/N14 placed on 2020-04-01: actual fund return vs L x underlying
    chk = {}
    for f, u, a, b in [("GUSH", "XOP", "2020-03-09", "2020-03-31"), ("DRIP", "XOP", "2020-03-10", "2020-03-31"),
                       ("NUGT", "GDX", "2020-03-18", "2020-03-31"), ("DUST", "GDX", "2020-03-18", "2020-03-31"),
                       ("NUGT", "GDX", "2010-12-09", "2011-12-01"), ("DUST", "GDX", "2010-12-09", "2011-12-01")]:
        z = pd.concat([R[f].dropna(), R[u].dropna()], axis=1, keys=["f", "u"]).dropna().loc[a:b]
        Lt = float(lev_hist2047(f, z.index).iloc[0])
        Lw = 3.0 if Lt > 0 else -3.0
        chk[f"{f}_{a}_{b}"] = {"n_days": int(len(z)), "history_file_L": Lt, "three_x_L": Lw,
                               "ols_beta_on_underlying": float(np.polyfit(z.u, z.f, 1)[0]),
                               "fund_cum_ret_pct": float(((1 + z.f).prod() - 1) * 100),
                               "history_L_x_underlying_cum_pct": float(((1 + Lt * z.u).prod() - 1) * 100),
                               "three_x_underlying_cum_pct": float(((1 + Lw * z.u).clip(lower=0).prod() - 1) * 100),
                               "rmse_daily_history_L_bp": float(np.sqrt(((z.f - Lt * z.u) ** 2).mean()) * 1e4),
                               "rmse_daily_three_x_bp": float(np.sqrt(((z.f - Lw * z.u) ** 2).mean()) * 1e4)}
        nvar("misc_regime_window_checks")
    out["regime_window_checks"] = chk
    # March 2020: history-file regime vs the press-release regime, from the history's switch date to 2020-03-30
    pr = {}
    for f, u, a in [("GUSH", "XOP", "2020-03-09"), ("DRIP", "XOP", "2020-03-10"), ("NUGT", "GDX", "2020-03-18"),
                    ("DUST", "GDX", "2020-03-18"), ("JNUG", "GDXJ", "2020-03-17"), ("JDST", "GDXJ", "2020-03-18")]:
        z = pd.concat([R[f].dropna(), R[u].dropna()], axis=1, keys=["f", "u"]).dropna().loc[a:"2020-03-30"]
        Lh, Lp = float(lev_hist2047(f, z.index).iloc[0]), float(lev_true(f, z.index).iloc[0])
        b = float(np.polyfit(z.u, z.f, 1)[0])
        med = float((z.f / z.u)[z.u.abs() > 0.01].median())
        pr[f"{f}_{a}_2020-03-30"] = {"n_days": int(len(z)), "history_file_L": Lh, "press_release_L": Lp,
                                     "ols_beta": b, "median_daily_ratio_abs_u_gt_1pct": med,
                                     "fund_cum_pct": float(((1 + z.f).prod() - 1) * 100),
                                     "history_L_cum_pct": float(((1 + Lh * z.u).clip(lower=0).prod() - 1) * 100),
                                     "press_release_L_cum_pct": float(((1 + Lp * z.u).clip(lower=0).prod() - 1) * 100)}
        nvar("misc_regime_window_checks")
    out["march2020_history_vs_press_release"] = pr
    # rows of y3_leverage_history.csv contradicted by the press releases
    he = []
    for k in FIX_2020:
        idx = C[k].dropna().index
        idx = idx[idx <= END]
        h, t = lev_hist2047(k, idx), lev_true(k, idx)
        bad = (h - t).abs() > 1e-9
        if bad.any():
            bi = idx[bad.to_numpy()]
            he.append({"ticker": k, "history_L": float(h[bad].iloc[0]), "true_L": float(t[bad].iloc[0]),
                       "first_day": str(bi[0].date()), "last_day": str(bi[-1].date()), "n_days": int(bad.sum())})
    out["y3_leverage_history_errors"] = he
    # N5: SVXY_1X doubles SVXY from 2018-02-27; the fund switched to -0.5x on 2018-02-28
    sv = R["SVXY"].dropna()
    out["N5_SVXY_1X_extra_day"] = {"svxy_ret_2018_02_27_pct": float(sv.loc["2018-02-27"] * 100),
                                   "svxy_ret_2018_02_28_pct": float(sv.loc["2018-02-28"] * 100),
                                   "error_in_SVXY_1X_on_that_day_pct": float(sv.loc["2018-02-27"] * 100),
                                   "share_of_2008_2026_days": float(1 / len(sv.loc["2011-10-04":"2026-12-29"]))}
    # N13: hourly session days whose next trading day is not an hourly session day (shift(-1) jumps a day)
    H = core.load("y3_hourly_close")["SPY"].dropna()
    tod = H.index.strftime("%H:%M")
    dd = pd.DatetimeIndex(H.index.tz_localize(None).normalize())
    full = pd.DatetimeIndex(sorted(set(dd[tod == "15:30"]) & set(dd[tod == "09:30"])))
    full = full[full <= END]
    nxt_td = pd.Series(tdays[1:], index=tdays[:-1])
    jumps = [d for d in full[:-1] if d in nxt_td.index and nxt_td[d] not in set(full)]
    out["N13_hourly_days_next_day_skipped"] = {"n_hourly_days": int(len(full)), "n_jumps": int(len(jumps)),
                                               "dates": [str(d.date()) for d in jumps]}
    save_part("misc", out)


# ============================================================================================ N13
def part_n13():
    """N13 closing-print regressions: te_next = shift(-1) and lt = diff() were taken on the hourly-session index, which
    skips early-close days, so 9 of 719 'next day' values jump a trading day.  Recomputed on the trading calendar."""
    import N13_intraday_arrow_of_time as n13
    log("N13: closing-print regressions on the trading calendar")
    out = {}
    bh = n13.load_bars("hourly")
    names = ["SPY", "QQQ", "IWM", "TQQQ"]
    dclose = core.load("y3_daily_close")[names]
    dret = core.load("y3_daily_ret")
    hdays = pd.DatetimeIndex(bh["days"])
    hidx = [bh["cols"].index(c) for c in names]
    Clt = pd.DataFrame(bh["C"][:, -1, hidx], index=hdays, columns=names)
    tdays = dclose["SPY"].dropna().index
    nxt = pd.Series(tdays[1:], index=tdays[:-1]).reindex(hdays)
    prv = pd.Series(tdays[:-1], index=tdays[1:]).reindex(hdays)
    hset = set(hdays)
    next_ok = pd.Series([d in hset for d in nxt], index=hdays)
    prev_ok = pd.Series([d in hset for d in prv], index=hdays)

    def ols_t(y, X):  # verbatim N13
        X = np.column_stack([np.ones(len(y))] + list(X))
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        e = y - X @ b
        se = np.sqrt(np.diag(np.linalg.inv(X.T @ X) * e.var(ddof=X.shape[1])))
        return [float(v) for v in b[1:]], [float(v) for v in (b[1:] / se[1:])]

    bq = 2.977
    dprint = np.log(dclose[names].reindex(hdays) / Clt)
    rcc = np.log1p(dret[names]).reindex(hdays)
    te_print = dprint["TQQQ"] - 3 * dprint["QQQ"]
    te_full = (np.log1p(dret["TQQQ"]) - bq * np.log1p(dret["QQQ"])).dropna()
    variants = {"as_reported_hourly_index": (rcc["TQQQ"] - bq * rcc["QQQ"]).shift(-1),
                "corrected_next_trading_day": te_full.shift(-1).reindex(hdays)}
    for vn, te_next in variants.items():
        o = {}
        ok_ = te_print.notna() & te_next.notna() & rcc["QQQ"].notna()
        o["te_next_on_r_QQQ"] = ols_t(te_next[ok_].values, [rcc["QQQ"][ok_].values])
        o["te_next_on_te_print_and_r_QQQ"] = ols_t(te_next[ok_].values, [te_print[ok_].values, rcc["QQQ"][ok_].values])
        o["n"] = int(ok_.sum())
        out[vn] = o
        nvar("n13_closing_print_regressions", 2)
    lt = np.log(Clt[["QQQ", "TQQQ"]]).diff()
    te_lt_next = (lt["TQQQ"] - bq * lt["QQQ"]).shift(-1)
    ok_ = te_lt_next.notna() & lt["QQQ"].notna()
    out["as_reported_hourly_index"]["lasttrade_te_next_on_lasttrade_r_QQQ"] = ols_t(te_lt_next[ok_].values, [lt["QQQ"][ok_].values])
    out["as_reported_hourly_index"]["n_lasttrade"] = int(ok_.sum())
    lt_c = lt.where(prev_ok, axis=0)
    te_lt_c = (lt_c["TQQQ"] - bq * lt_c["QQQ"])
    te_lt_next_c = te_lt_c.shift(-1).where(next_ok)
    ok_ = te_lt_next_c.notna() & lt_c["QQQ"].notna()
    out["corrected_next_trading_day"]["lasttrade_te_next_on_lasttrade_r_QQQ"] = ols_t(te_lt_next_c[ok_].values, [lt_c["QQQ"][ok_].values])
    out["corrected_next_trading_day"]["n_lasttrade"] = int(ok_.sum())
    nvar("n13_closing_print_regressions", 2)
    out["reported"] = rj(RES / "N13_intraday_arrow_of_time.json")["closing_print_mechanism"]
    out["n_hourly_days_whose_next_trading_day_is_missing"] = int((~next_ok).sum())
    save_part("n13", out)


# ============================================================================================ N3V
def part_n3v():
    """N3V data-audit check 'nugt_dust_march2020' used 3x to 2020-03-17 and 2x from 03-18 (the history file's wrong
    switch date) for the NUGT/DUST March-2020 'theory'.  Recomputed with the press-release regime (3x through 03-30,
    2.1/-2.3 on 03-31).  Same inputs as N3V (y3_daily_ret on SPY days, French RF filled with ^IRX)."""
    log("N3V: NUGT/DUST March-2020 theory with the press-release leverage")
    out = {}
    R_ALL = core.load("y3_daily_ret")
    C_ALL = core.load("y3_daily_close")
    CAL = R_ALL["SPY"].dropna().index
    R = R_ALL.reindex(CAL)
    FAC = core.factors("d")
    IRX = C_ALL["^IRX"].ffill() / 100 / 252
    RF = FAC["RF"].reindex(CAL).fillna(IRX.reindex(CAL).ffill().shift(1)).fillna(0.0)
    res = {}
    for f_, u_, a_ in [("NUGT", "GDX", "2020-03-02"), ("DUST", "GDX", "2020-03-02"), ("JNUG", "GDXJ", "2020-03-02"),
                       ("JDST", "GDXJ", "2020-03-02"), ("GUSH", "XOP", "2020-03-02"), ("DRIP", "XOP", "2020-03-02")]:
        z = pd.concat([R[f_], R[u_], RF], axis=1, keys=["f", "u", "rf"]).loc[a_:"2020-03-31"].dropna()
        sg = 1.0 if f_ in ("NUGT", "JNUG", "GUSH") else -1.0
        old = pd.Timestamp(OLD_2020_DATES[f_])
        Ls = {"N3V_as_reported_3x_then_2x_from_history_date": np.where(z.index < old, 3.0, 2.0) * sg,
              "press_release_3x_to_0330_partial_0331": lev_true(f_, z.index).to_numpy(),
              "three_x_whole_month": np.full(len(z), 3.0 * sg)}
        o = {"n_days": int(len(z)), "actual_pct": float(((1 + z.f).prod() - 1) * 100)}
        for vn, L in Ls.items():
            th = float(((1 + z.rf + L * (z.u - z.rf)).clip(lower=0).prod() - 1) * 100)
            o[vn] = {"theory_pct": th, "actual_minus_theory_pp": o["actual_pct"] - th}
            nvar("n3v_march2020_theory")
        res[f_] = o
    out["march2020_month_actual_vs_theory"] = res
    # what a short of both legs earned in March 2020, per unit of gross short (before costs and borrow):
    # monthly reset = -0.5 (R_bull + R_bear) - rf; daily reset = sum of -0.5 (r_bull + r_bear - 2 rf)
    pr = {}
    for b_, s_ in [("NUGT", "DUST"), ("JNUG", "JDST"), ("GUSH", "DRIP")]:
        rb, rs = res[b_], res[s_]
        o = {"monthly_reset_actual_pct": -0.5 * (rb["actual_pct"] + rs["actual_pct"])}
        for vn in ["N3V_as_reported_3x_then_2x_from_history_date", "press_release_3x_to_0330_partial_0331"]:
            o[f"monthly_reset_theory_{vn}_pct"] = -0.5 * (rb[vn]["theory_pct"] + rs[vn]["theory_pct"])
        z = pd.concat([R[b_], R[s_], RF], axis=1, keys=["b", "s", "rf"]).loc["2020-03-02":"2020-03-31"].dropna()
        o["daily_reset_sum_pct"] = float((-0.5 * (z.b + z.s - 2 * z.rf)).sum() * 100)
        o["daily_reset_sum_excl_0331_pct"] = float((-0.5 * (z.b + z.s - 2 * z.rf)).loc[:"2020-03-30"].sum() * 100)
        dp = -0.5 * (z.b + z.s - 2 * z.rf)
        o["daily_reset_top5_days"] = {str(d.date()): {"pair_pnl_pct": float(dp[d] * 100), "bull_ret_pct": float(z.b[d] * 100),
                                                      "bear_ret_pct": float(z.s[d] * 100)}
                                      for d in dp.abs().nlargest(5).index}
        pr[f"{b_}/{s_}"] = o
        nvar("n3v_march2020_pair_pnl")
    out["march2020_short_both_legs_pnl"] = pr
    out["reported"] = rj(RES / "N3V_verify.json")["part1_data_audit"]["nugt_dust_march2020"]
    # pair hedge ratios |Ls|/(|Lb|+|Ls|) that differ between the 19:30 history N3V read and the true regimes
    hd = []
    C = C_ALL
    for b_, s_ in [("NUGT", "DUST"), ("JNUG", "JDST"), ("GUSH", "DRIP"), ("ERX", "ERY")]:
        idx = C[[b_, s_]].dropna().index
        idx = idx[idx <= END]

        def v1930(k, ix):
            s = lev_hist2047(k, ix)
            if k in ("NUGT", "DUST"):
                s = s.where(ix >= pd.Timestamp("2011-12-02"), 3.0 if k == "NUGT" else -3.0)
            return s
        hb = v1930(s_, idx).abs() / (v1930(b_, idx).abs() + v1930(s_, idx).abs())
        tb = lev_true(s_, idx).abs() / (lev_true(b_, idx).abs() + lev_true(s_, idx).abs())
        bad = (hb - tb).abs() > 1e-9
        hd.append({"pair": f"{b_}/{s_}", "n_days_hedge_ratio_differs": int(bad.sum()),
                   "days": {str(d.date()): [float(hb[d]), float(tb[d])] for d in idx[bad.to_numpy()]}})
        nvar("n3v_hedge_ratio_checks")
    out["hedge_ratio_days_differing_19_30_history_vs_true"] = hd
    save_part("n3v", out)


# ============================================================================================ assemble
def summary(parts):
    """Reported vs corrected headline numbers, pulled from the part files (no new computation)."""
    S = {}
    if "n16" in parts:
        p = parts["n16"]
        rep, cor = p["recomputed"]["as_reported_union_calendar"], p["recomputed"]["corrected_joint_calendar"]
        S["N16_RUT_minus_GSPC_event_table_bp_t"] = {
            w: {per: {"reported": [rep[w][per]["mean_bp"], rep[w][per]["t"]],
                      "corrected": [cor[w][per]["mean_bp"], cor[w][per]["t"]]}
                for per in ["1989_1999", "2000_2012", "2013_2026", "all"]}
            for w in ["pre_-4..0", "post_+1..+5", "post_+1..+10", "day0"]}
        pm = p["pre_minus_post_+1..+5"]
        S["N16_RUT_pre_minus_post_bp_t"] = {per: {"reported": [pm["as_reported_union_calendar"][per]["mean_bp"],
                                                               pm["as_reported_union_calendar"][per]["t"]],
                                                  "corrected": [pm["corrected_joint_calendar"][per]["mean_bp"],
                                                                pm["corrected_joint_calendar"][per]["t"]]}
                                            for per in ["1989_1999", "2000_2012", "2013_2026", "all"]}
        S["N16_calendar_damage"] = p["calendar_damage"]
    if "n14_true_leverage" in parts:
        h, t = parts.get("n14_asrun_history_file", {}), parts["n14_true_leverage"]
        rep = t["reported"]
        o = {"panel_rows_with_share_change_true": t["panel_rows_with_share_change"], "pooled_flow_t": {}, "fe_flow_t": {},
             "drilldown_eval_2015_2026": {}}
        for k, r in rep["letf_pooled_regression"].items():
            o["pooled_flow_t"][k] = {"reported": r["t"]["letf_flow"],
                                     "history_file_2047": h.get("history_file_2047", {}).get("letf_pooled_regression", {}).get(k, {}).get("t_flow"),
                                     "true_leverage": t["true_leverage"]["letf_pooled_regression"][k]["t_flow"]}
        for k, r in rep["letf_fe_regression"].items():
            o["fe_flow_t"][k] = {"reported": r["flow_t"],
                                 "history_file_2047": h.get("history_file_2047", {}).get("letf_fe_regression", {}).get(k, {}).get("flow_t"),
                                 "true_leverage": t["true_leverage"]["letf_fe_regression"][k]["flow_t"]}
        for k in ["D_XSletf_flow_rev|ID_s0", "D_XSletf_share|ON_s0", "D_XSletf_share|ON_s1", "D_XSletf_flow_rev|CC_s0"]:
            r = rep["strategies"][k]["eval_2015_2026"]
            x = t["true_leverage"]["drilldown"][k]["eval_2015_2026"]
            o["drilldown_eval_2015_2026"][k] = {
                "reported": {"sr_gross": r["sr_gross"], "t_gross": r["t_gross"], "sr_net": r["sr_net"],
                             "incremental_alpha_t": rep["incremental_alpha_t"][k]["eval_2015_2026"]},
                "true_leverage": {"sr_gross": x["sr_gross"], "t_gross": x["t_gross"], "sr_net": x["sr_net"],
                                  "incremental_alpha_t": x["incremental_alpha_t"]}}
        S["N14_letf"] = o
    if "n2" in parts:
        p = parts["n2"]
        S["N2_gamma"] = {v: {"TSLA_g_tv": p[v]["gamma_table"]["TSLA"]["gamma_tv_mean"],
                             "TSLA_g_snap": p[v]["gamma_table"]["TSLA"]["gamma_aum_snapshot"],
                             "MSTR_post_g_tv": p[v]["mstr_gamma_tv_mean"]["post"],
                             "spearman_beta_vs_g_tv": p[v]["rank_corr"]["beta_vs_g_tv"]["spearman"],
                             "panel_sofar_x_gamma_t": p[v]["panel_gamma_interaction"]["sofar_x_gamma"]["t_boot"]}
                         for v in ["asrun", "true_leverage"]}
    if "n15" in parts:
        p = parts["n15"]
        S["N15_letf_open_check"] = {v: {k: p[v][k] for k in ["median_beta_id_over_lev", "median_open_deviation_sd_bp",
                                                             "median_catchup_slope"]}
                                    for v in ["hardcoded", "true_leverage"]}
        S["N15_letf_open_check"]["pairs_sd_bp_slope_t"] = {
            k: {"hardcoded": [p["hardcoded"]["affected_pairs"][k][f] for f in ["sd_open_dev_bp", "slope_catchup", "t_catchup"]],
                "true_leverage": [p["true_leverage"]["affected_pairs"][k][f] for f in ["sd_open_dev_bp", "slope_catchup", "t_catchup"]]}
            for k in p["hardcoded"]["affected_pairs"]}
    if "n13" in parts:
        p = parts["n13"]
        S["N13_closing_print"] = {v: {"te_next_on_te_print_coef_t": [p[v]["te_next_on_te_print_and_r_QQQ"][0][0],
                                                                     p[v]["te_next_on_te_print_and_r_QQQ"][1][0]],
                                      "te_next_on_r_QQQ_coef_t": [p[v]["te_next_on_r_QQQ"][0][0], p[v]["te_next_on_r_QQQ"][1][0]],
                                      "lasttrade_coef_t": [p[v]["lasttrade_te_next_on_lasttrade_r_QQQ"][0][0],
                                                           p[v]["lasttrade_te_next_on_lasttrade_r_QQQ"][1][0]]}
                                  for v in ["as_reported_hourly_index", "corrected_next_trading_day"]}
    if "n3v" in parts:
        p = parts["n3v"]["march2020_month_actual_vs_theory"]
        S["N3V_march2020_actual_vs_theory_pct"] = {
            f: {"actual": p[f]["actual_pct"],
                "theory_as_reported": p[f]["N3V_as_reported_3x_then_2x_from_history_date"]["theory_pct"],
                "theory_press_release": p[f]["press_release_3x_to_0330_partial_0331"]["theory_pct"]} for f in p}
    if "misc" in parts:
        m = parts["misc"]
        S["leverage_mismatch_fund_days_by_script"] = {
            k: int(sum(r["n_days"] for r in m[k])) for k in ["N14_letf_forced_flow", "N2_gamma_tv_hourly_sample",
                                                             "N11_letf_stock_2016_2026", "N15_LETF_PAIRS", "N1_letf_meta_n1",
                                                             "N3V_N13V_history_19_30_version"]}
        S["N5_SVXY_1X_extra_day"] = m["N5_SVXY_1X_extra_day"]
    return S


def assemble():
    parts = {}
    for p in ["n16", "n14_asrun_history_file", "n14_true_leverage", "n14", "n2", "n15", "n13", "misc", "n3v"]:
        f = CACHE / f"part_{p}.json"
        if f.exists():
            parts[p] = rj(f)
    nv = {}
    for p, v in parts.items():
        for k, n in v.get("_n_variants", {}).items():
            nv[k] = nv.get(k, 0) + n
    res = {"id": "SCANA", "summary": summary(parts), "parts": parts, "n_variants_by_kind": nv,
           "n_variants_total": int(sum(nv.values())),
           "n_variants_excluding_placebo_refits": int(sum(v for k, v in nv.items() if "placebo" not in k))}
    with open(RES / "SCANA_audit.json", "w") as f:
        json.dump(clean(res), f, indent=1)
    log("wrote", RES / "SCANA_audit.json", "variants", res["n_variants_total"])


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what == "n14" and len(sys.argv) > 2:
        N14_VERSIONS[:] = sys.argv[2].split(",")
    fns = {"n16": part_n16, "n14": part_n14, "n2": part_n2, "n15": part_n15, "n13": part_n13, "misc": part_misc,
           "n3v": part_n3v, "assemble": assemble}
    if what == "all":
        for k in ["n16", "n2", "n15", "n13", "misc", "n3v", "n14"]:
            NVAR.clear()
            fns[k]()
        assemble()
    else:
        fns[what]()
