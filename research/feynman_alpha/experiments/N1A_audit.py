"""N1A: audit of N1 (leveraged-ETF rebalancing vertex).

Stages (run in order; each caches to data/cache_N1A/; `python N1A_audit.py all` runs everything, ~2.5 min):
  python N1A_audit.py main_orig    rerun N1.main() logic with N1's own Gamma  -> exact-reproduction check vs N1's JSON
  python N1A_audit.py main_corr    rerun N1.main() logic with Gamma rebuilt from data/clean/y3_leverage_history.csv
                                   (N1's AUM kept unchanged)
  python N1A_audit.py adversarial  calendar / look-ahead checks, independent re-implementation of the primary strategy,
                                   LETF dollar-volume proxy for AUM, drop-2020, 15:30-signal version, non-interpolated
                                   (real-time) AUM, ProShares interpolation-error check, protocol low-end costs
  python N1A_audit.py extra        slow dose-response under the alternative footprints; 15:30 strategy with lagged vol;
                                   design-period overnight/intraday vertex without the 2010-03-19 open==close glitch day
  python N1A_audit.py extra2       what drives the post-hoc ADV250 vertex (GDX March 2020 leverage)
  python N1A_audit.py assemble     original vs corrected table + verdicts -> results/N1A_audit.json
Needs data/cache_N1A/proshares_extra_{close,volume}.parquet (Yahoo daily close/volume for DOG URTY SRTY DIG DUG TTT
REW, the 7 N1 ProShares funds absent from y3; fetched once in round 3 with the unofficial yfinance client, full
history, unadjusted). That fetch is not repeated: section 2(d) of the Yahoo Terms of Service forbids automated
collection (DATA_LICENSES.md); the cached files are frozen local data and results built on them are provisional.

N1's files are never modified: N1.main() is called in-process with core.save_json and N1.FIG redirected
(nothing is written to results/ by those runs; the md5 of N1's JSON is checked before and after).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402
import N1_letf_rebalancing_vertex as N1  # noqa: E402

warnings.filterwarnings("ignore")
CACHE_A = ROOT / "data" / "cache_N1A"
CACHE_A.mkdir(parents=True, exist_ok=True)
CACHE_N1 = ROOT / "data" / "cache_N1"
CLEAN = ROOT / "data" / "clean"
ORIG_JSON = ROOT / "results" / "N1_letf_rebalancing_vertex.json"
OUT_NAME = "N1A_audit"
LAST = N1.LAST_DAY
MAIN_U, STOCK_U, CTRL = N1.MAIN_U, N1.STOCK_U, N1.CTRL_STOCKS
PERIODS = {"full": ("2010-02-11", LAST), "design": N1.DESIGN, "validation": (N1.VALID[0], LAST),
           "recent_2015_2026": (N1.RECENT[0], LAST)}
NV = {"n": 0}


def count(k=1):
    NV["n"] += k


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def conv(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def dump(obj, path: Path):
    path.write_text(json.dumps(obj, indent=1, default=conv))


def jl(path: Path):
    return json.loads(path.read_text())


# ============================================================================ leverage and Gamma
LH = pd.read_csv(CLEAN / "y3_leverage_history.csv", parse_dates=["start", "end"])


def lev_frame(D, mode="corr") -> pd.DataFrame:
    """Daily leverage per N1 LETF. 'orig' = N1's table (+LEV_CHANGES); 'corr' = y3_leverage_history.csv.
    The 7 N1 ProShares funds absent from the history (DOG URTY SRTY DIG DUG TTT REW) have one constant leverage
    and keep N1's value."""
    meta, days = D["meta"], D["days"]
    out = {}
    for t, row in meta.iterrows():
        if mode == "orig":
            L = pd.Series(float(row.leverage), index=days)
            if isinstance(row.lev_change_date, str):
                L[days >= row.lev_change_date] = float(row.lev_after)
        else:
            sub = LH[LH.ticker == t].sort_values("start")
            if sub.empty:
                L = pd.Series(float(row.leverage), index=days)
            else:
                L = pd.Series(np.nan, index=days)
                for _, r in sub.iterrows():
                    L[(days >= r.start) & (days <= r.end)] = float(r.leverage)
                L[days < sub.start.iloc[0]] = float(sub.leverage.iloc[0])
                L[days > sub.end.iloc[-1]] = float(sub.leverage.iloc[-1])
                L = L.ffill().bfill()
        out[t] = L
    return pd.DataFrame(out)


def build_gamma_L(D, Lf: pd.DataFrame, aum: pd.DataFrame | None = None):
    """Same as N1.build_gamma but with a daily leverage path L_i(t) (and optionally another AUM-like frame)."""
    aum = D["aum"] if aum is None else aum.reindex(D["days"])
    meta, days = D["meta"], D["days"]
    G, Gb, Gs, At = {}, {}, {}, {}
    for u in meta.underlying.unique():
        g = pd.Series(0.0, index=days)
        gb, gs, at = g.copy(), g.copy(), g.copy()
        for t, row in meta[meta.underlying == u].iterrows():
            if t not in aum.columns:
                continue
            a_prev = N1.clean_aum(aum[t]).shift(1).fillna(0.0)
            L = Lf[t]
            k = L * (L - 1) * a_prev
            g += k
            if row.leverage > 0:
                gb += k
            else:
                gs += k
            at += a_prev
        G[u], Gb[u], Gs[u], At[u] = g, gb, gs, at
    return pd.DataFrame(G), pd.DataFrame(Gb), pd.DataFrame(Gs), pd.DataFrame(At)


# ============================================================================ stage 1/2: rerun N1.main()
def run_main(tag: str):
    assert N1.core is core
    h0 = md5(ORIG_JSON)
    figdir = CACHE_A / f"fig_{tag}"
    figdir.mkdir(exist_ok=True)
    captured = {}
    o_save, o_build, o_fig = core.save_json, N1.build_gamma, N1.FIG

    def _capture(obj, name):
        captured[name] = obj
        return None

    def _builder(D):
        return build_gamma_L(D, lev_frame(D, "orig" if tag == "orig" else "corr"))

    core.save_json = _capture
    N1.build_gamma = _builder
    N1.FIG = figdir
    N1.N_VARIANTS = 0
    t0 = time.time()
    try:
        res = N1.main()
    finally:
        core.save_json, N1.build_gamma, N1.FIG = o_save, o_build, o_fig
    assert md5(ORIG_JSON) == h0, "N1 JSON changed!"
    res["_runtime_s"] = time.time() - t0
    dump(res, CACHE_A / f"main_{tag}.json")
    print("saved main", tag, round(time.time() - t0, 1), "s")


def verify_builder_equivalence():
    """build_gamma_L with N1's leverage must equal N1.build_gamma exactly."""
    D = N1.load_data()
    G0 = N1.build_gamma(D)[0]
    G1 = build_gamma_L(D, lev_frame(D, "orig"))[0]
    return float((G0 - G1).abs().max().max())


def compare_trees(a, b, path="", out=None, tol=1e-8):
    """Leaf-by-leaf comparison of two JSON trees. Returns list of (path, a, b) mismatches."""
    if out is None:
        out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) | set(b):
            if k.startswith("_"):
                continue
            if k not in a or k not in b:
                out.append((path + "/" + str(k), "missing" if k not in a else "present",
                            "missing" if k not in b else "present"))
                continue
            compare_trees(a[k], b[k], path + "/" + str(k), out, tol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path, f"len {len(a)}", f"len {len(b)}"))
        for i, (x, y) in enumerate(zip(a, b)):
            compare_trees(x, y, f"{path}[{i}]", out, tol)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if (a != a) and (b != b):  # both NaN
            return out
        if abs(a - b) > tol * max(1.0, abs(a), abs(b)):
            out.append((path, a, b))
    elif a != b:
        out.append((path, a, b))
    return out


# ============================================================================ helpers for the adversarial stage
def slim(summ: dict) -> dict:
    keep = ["n", "sharpe_gross", "sharpe_net", "t_gross", "t_net", "alpha_ann_gross", "alpha_t_gross", "turnover",
            "breakeven_bps", "max_dd_net"]
    return {p: {k: v.get(k) for k in keep} for p, v in summ.items()}


def sr(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() / x.std() * np.sqrt(252)) if len(x) > 20 and x.std() > 0 else np.nan


def renorm(P: pd.DataFrame) -> pd.DataFrame:
    P = P.copy()
    P["ft"] = P.f / P.groupby("unit").f.transform("mean")
    P["rf"] = P.r * P.ft
    return P


def eval_G(D, G, drop_years=(), units=None, label=""):
    """Vertex panel (pooled DK t, per-unit NW t) and the pre-registered strategy for an alternative Gamma."""
    units = units or MAIN_U
    res = {}
    for nm, (a, b) in PERIODS.items():
        P = N1.make_panel(D, G, units, a, b)
        if drop_years:
            P = renorm(P[~pd.to_datetime(P.date).dt.year.isin(drop_years)])
        o = N1.panel_regs(P, ys=("cc1", "on1"))
        res[f"panel_{nm}"] = {y: {"b": o[y]["b_vertex"], "t": o[y]["t_vertex"], "n": o[y]["n"]} for y in o}
        count(2)
        if nm in ("full", "validation"):
            o2 = N1.panel_regs(P, ys=("cc1",), scaled=True)
            res[f"panel_{nm}_volscaled"] = {"b": o2["cc1"]["b_vertex"], "t": o2["cc1"]["t_vertex"]}
            count(1)
        if nm == "full":
            pu = N1.per_unit_regs(P, ys=("cc1",))
            res["per_unit_full_cc1"] = {u: {"b": v["cc1"]["b_vertex"], "t": v["cc1"]["t_vertex"]}
                                        for u, v in pu.items() if "cc1" in v}
            count(1)
    s_f, _ = N1.strategy(D, G, units, sizing="f_design", exit_="close")
    s_p, _ = N1.strategy(D, G, units, sizing="plain", exit_="close")
    if drop_years:
        s_f = s_f[~s_f.index.year.isin(drop_years)]
        s_p = s_p[~s_p.index.year.isin(drop_years)]
    res["strategy_f_design"] = slim(N1.summarize(s_f))
    res["strategy_plain"] = slim(N1.summarize(s_p))
    res["incremental_f_vs_plain"] = {nm: N1.incremental(s_f, s_p, a, b) for nm, (a, b) in
                                     {"design": N1.DESIGN, "validation": N1.VALID, "recent_2015_2026": N1.RECENT}.items()}
    count(2)
    if label:
        print("eval_G", label, "panel full t=%.2f val t=%.2f | strat val gross %.2f net %.2f inc t %.2f" % (
            res["panel_full"]["cc1"]["t"], res["panel_validation"]["cc1"]["t"],
            res["strategy_f_design"]["validation"]["sharpe_gross"], res["strategy_f_design"]["validation"]["sharpe_net"],
            res["incremental_f_vs_plain"]["validation"]["alpha_t"]))
    return res


# ---------------------------------------------------------------------------- calendar / look-ahead checks
def calendar_checks(D):
    days = D["days"]
    AC = core.load("y3_daily_adjclose")
    Ru = core.load("y3_daily_ret")
    out = {}
    for u in MAIN_U + N1.EXTRA_U + STOCK_U + CTRL:
        ac = AC[u].dropna()
        r_own = ac.pct_change()
        r_own = r_own[r_own.index <= LAST]
        diff = (r_own.reindex(days) - D["R"][u]).abs()
        comp = ((1 + D["ON"][u]) * (1 + D["ID"][u]) - 1 - D["R"][u]).abs()
        first = D["R"][u].first_valid_index()
        gaps = int(D["R"][u].loc[first:].isna().sum())
        ru = Ru[u].dropna()
        ru = ru[ru.index <= LAST]
        off_cal = int((~ru.index.isin(days)).sum())
        out[u] = {"max_abs_diff_vs_own_calendar_adjclose_ret": float(diff.max()),
                  "max_abs_err_on_x_id_vs_cc": float(comp.loc["2010-01-01":].max()),
                  "n_on_x_id_err_gt_1e-6_2010plus": int((comp.loc["2010-01-01":] > 1e-6).sum()),
                  "spy_day_gaps_after_first_obs": gaps, "obs_off_spy_calendar": off_cal}
    count(1)
    return out


def indep_strategy(D, G, units=None, cost_mult=1.0):
    """Independent re-implementation of N1's primary MOC strategy on each ticker's OWN calendar
    (returns from y3_daily_adjclose, ADV from y3 close*volume), to catch calendar/alignment errors."""
    units = units or MAIN_U
    AC, C, V = core.load("y3_daily_adjclose"), core.load("y3_daily_close"), core.load("y3_daily_volume")
    rf = core.factors("d")["RF"]
    gross_all, net_all = {}, {}
    for u in units:
        ac = AC[u].dropna()
        ac = ac[ac.index <= LAST]
        r = ac.pct_change()
        dv = (C[u] * V[u]).reindex(ac.index)
        adv = dv.rolling(20, min_periods=10).mean().shift(1)
        g = G[u].reindex(ac.index)
        f = (g / adv).replace([np.inf, -np.inf], np.nan)
        sig = np.sqrt((r ** 2).ewm(halflife=20, min_periods=20).mean())
        fd = f.loc[N1.DESIGN[0]:N1.DESIGN[1]]
        fd = fd[fd > 0]
        fbar = fd.mean() if len(fd) > 100 else f[f > 0].iloc[:250].mean()
        w = -np.sign(r) * np.minimum(f / fbar, 3.0) * 0.01 / sig
        w = w.where((f > 0) & r.notna() & sig.notna()).fillna(0.0)
        rnext = (r - rf.reindex(ac.index).fillna(0.0)).shift(-1)
        gross = w * rnext
        to = (w - w.shift(1).fillna(0.0) * (1 + r)).abs()
        net = gross - to * N1.COST_BP[u] * 1e-4 * cost_mult - (-w).clip(lower=0) * N1.BORROW.get(u, 0.01) / 252
        # relabel to realisation date (next own-calendar day)
        nxt = pd.Series(ac.index, index=ac.index).shift(-1)
        live = (w != 0)
        gross_all[u] = pd.Series(gross[live].values, index=pd.DatetimeIndex(nxt[live].values))
        net_all[u] = pd.Series(net[live].values, index=pd.DatetimeIndex(nxt[live].values))
    Gr = pd.DataFrame(gross_all)
    Nt = pd.DataFrame(net_all)
    n = Gr.notna().sum(axis=1).replace(0, np.nan)
    out = pd.DataFrame({"gross": Gr.sum(axis=1) / n, "net": Nt.sum(axis=1) / n}).dropna()
    out = out[out.index.notna()]
    return out.loc["2010-02-12":]


def letf_dollar_volume(D, med_win=20):
    """LETF dollar volume (close x volume), rolling median (robust to single-day volume glitches of heavily
    reverse-split LETFs). 7 ProShares funds absent from y3 come from Yahoo (cached in data/cache_N1A/)."""
    C, V = core.load("y3_daily_close"), core.load("y3_daily_volume")
    Ce = pd.read_parquet(CACHE_A / "proshares_extra_close.parquet")
    Ve = pd.read_parquet(CACHE_A / "proshares_extra_volume.parquet")
    out = {}
    for t in D["meta"].index:
        if t in C.columns:
            dv = (C[t] * V[t]).dropna()
        elif t in Ce.columns:
            dv = (Ce[t] * Ve[t]).dropna()
        else:
            continue
        dv = dv[dv > 0]
        out[t] = dv.rolling(med_win, min_periods=max(5, med_win // 2)).median().reindex(D["days"])
    return pd.DataFrame(out)


def aum_realtime(D):
    """Non-interpolated AUM: implied shares from the LAST anchor at or before t (step function), times close_t.
    Removes any look-ahead from interpolating towards future quarterly anchors. ProShares = exact daily AUM."""
    anc = pd.read_csv(CACHE_N1 / "letf_aum_anchors.csv", parse_dates=["date"])
    close = core.load("y3_daily_close")
    tdays = D["days"]
    out = {}
    for t, row in D["meta"].iterrows():
        if row.source == "ps":
            if t in D["aum"].columns:
                out[t] = D["aum"][t]
            continue
        if t not in close.columns:
            continue
        px = close[t].reindex(tdays)
        live = px.dropna()
        a = anc[anc.ticker == t]
        if live.empty or a.empty:
            continue
        sh = {}
        for _, r in a.iterrows():
            d = tdays[tdays <= r.date]
            if len(d) == 0:
                continue
            d = d[-1]
            if d < live.index[0] or not np.isfinite(px.get(d, np.nan)):
                continue
            sh[d] = r.net_assets / px[d]
        if not sh:
            continue
        sh = pd.Series(sh).sort_index()
        inc = live.index[0]
        if inc not in sh.index:
            sh.loc[inc] = 2.5e6 / px[inc]
            sh = sh.sort_index()
        s = pd.Series(np.nan, index=live.index)
        s.loc[sh.index] = sh.values
        out[t] = (s.ffill() * live).reindex(tdays)
    return pd.DataFrame(out)


def proshares_interp(D, mode="interp"):
    """Replace ProShares' exact daily AUM by N1's Direxion-style reconstruction from quarter-end anchors
    (log-linear interpolation of shares, or step 'ffill'), to measure what interpolation error does to the vertex."""
    A = D["aum"].copy()
    days = D["days"]
    for t, row in D["meta"].iterrows():
        if row.source != "ps":
            continue
        p = CACHE_N1 / "proshares" / f"{t}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        d["Date"] = pd.to_datetime(d["Date"], format="%m/%d/%Y")
        d = d.set_index("Date").sort_index()
        d = d[~d.index.duplicated(keep="last")]
        nav = pd.to_numeric(d["NAV"], errors="coerce").reindex(days)
        a = A[t]
        sh = (a / nav).where((a > 0) & (nav > 0))
        live = sh.dropna()
        if live.empty:
            continue
        qe = live.groupby(live.index.to_period("Q")).tail(1)  # last available day of each quarter
        s = pd.Series(np.nan, index=live.index)
        s.loc[qe.index] = np.log(qe.values)
        s.iloc[0] = np.log(live.iloc[0])  # inception anchor
        if mode == "interp":
            s = s.interpolate(method="time", limit_area="inside").ffill().bfill()
        else:
            s = s.ffill()
        A[t] = (np.exp(s) * nav.reindex(live.index)).reindex(days)
    return A


# ---------------------------------------------------------------------------- 15:30-signal version
def dk_panel(Q, ycol, x_pooled, x_unit, units_col="unit"):
    Q = Q.copy()
    cols = list(x_pooled)
    for u in Q[units_col].unique():
        d = (Q[units_col] == u).astype(float)
        for c in x_unit:
            Q[f"{c}_{u}"] = Q[c] * d
            cols.append(f"{c}_{u}")
        Q[f"c_{u}"] = d
        cols.append(f"c_{u}")
    o = N1.ols_dk(Q, ycol, cols)
    return {k: {"b": o["b"][k], "t": o["t"][k]} for k in x_pooled} | {"n": o["n"], "T": o["T"]}


def check_1530(D, G):
    units_h = MAIN_U + STOCK_U + CTRL
    hres, HP = N1.hourly_analysis(D, G, units_h)
    count(6)
    out = {"hourly_pooled_cc1": hres["pooled_cc1"], "hourly_pooled_on1": hres["pooled_on1"],
           "impact_lambda_pooled": hres["impact_lambda_pooled"],
           "per_unit_mean_f": {u: v["mean_f"] for u, v in hres["per_unit"].items()},
           "per_unit_cc1_b_lh": {u: v["cc1_b_lh"] for u, v in hres["per_unit"].items()}}
    xs = pd.DataFrame({u: {"b": v["cc1_b_lh"], "f": v["mean_f"]} for u, v in hres["per_unit"].items()}).T
    out["spearman_b_lh_vs_f"] = {"all": float(xs.b.corr(xs.f, method="spearman")),
                                 "stocks": float(xs.loc[[u for u in STOCK_U + CTRL if u in xs.index]].b.corr(
                                     xs.loc[[u for u in STOCK_U + CTRL if u in xs.index]].f, method="spearman"))}
    sig_pre = {u: HP[HP.unit == u].set_index("date").r_pre.reindex(D["days"]) for u in MAIN_U + STOCK_U}
    sig_cc = {u: D["R"][u].where(sig_pre[u].notna()) for u in sig_pre}
    strat = {}
    for grp, units, sizings in [("etf10", MAIN_U, ["f_design", "plain"]), ("stocks4", STOCK_U, ["f_trailing", "plain"])]:
        for sizing in sizings:
            for nm, sg in {"signal_close_to_close": sig_cc, "signal_to_1530": sig_pre}.items():
                s, _ = N1.strategy(D, G, units, sizing=sizing, exit_="close", start="2024-02-02", signal=sg)
                x = s.loc["2024-02-02":]
                strat[f"{grp}|{sizing}|{nm}"] = {"sharpe_gross": sr(x.gross), "sharpe_net": sr(x.net),
                                                 "t_gross": core.nw_tstat(x.gross), "n": int(len(x)),
                                                 "boot95_gross": N1.boot_sharpe(x.gross)}
                count(1)
    out["strategy_2024_2026"] = strat
    # vertex panel on the hourly sample: forced flow known at 15:30 = f * r_pre
    vix = D["vix"] / 100.0
    pan = {}
    for grp, units in [("etf10", MAIN_U), ("stocks13", STOCK_U + CTRL)]:
        Q = HP[HP.unit.isin(units)].copy()
        Q["ft"] = Q.f / Q.groupby("unit").f.transform("mean")
        Q["vix"] = vix.reindex(pd.DatetimeIndex(Q.date)).values
        Q["vixn"] = Q.vix / Q.groupby("unit").vix.transform("mean")
        Q["y_from1530"] = (1 + Q.r_lh) * (1 + Q.cc1) - 1
        for sname, scol in [("pre1530", "r_pre"), ("close", "r_cc")]:
            Q["x"] = Q[scol]
            Q["xf"] = Q.x * Q.ft
            Q["absx"] = Q.x.abs()
            Q["xvix"] = Q.x * Q.vixn
            for y in ["cc1", "on1", "y_from1530"]:
                if sname == "close" and y == "y_from1530":
                    continue
                pan[f"{grp}|signal_{sname}|{y}"] = dk_panel(Q, y, ["xf"], ["x", "absx", "vix", "xvix", "ft"])
                count(1)
    out["vertex_panel_2024_2026"] = pan
    return out


# ============================================================================ stage 3: adversarial
def adversarial():
    NV["n"] = 0
    t0 = time.time()
    D = N1.load_data()
    out = {"builder_equivalence_max_abs_diff": verify_builder_equivalence()}
    Lc = lev_frame(D, "corr")
    Lo = lev_frame(D, "orig")
    G, Gb, Gs, At = build_gamma_L(D, Lc)
    G0 = build_gamma_L(D, Lo)[0]
    # where does the leverage fix change Gamma?
    ratio = (G / G0.replace(0, np.nan))
    chg = {}
    for u in G.columns:
        r = ratio[u].dropna()
        c = r[(r - 1).abs() > 1e-9]
        if len(c):
            chg[u] = {"n_days": int(len(c)), "first": str(c.index.min().date()), "last": str(c.index.max().date()),
                      "mean_ratio_corr_over_orig_by_year": {int(k): round(float(v), 3) for k, v in
                                                            c.groupby(c.index.year).mean().items()}}
    out["gamma_change_corr_vs_orig"] = chg
    print("gamma diffs done", round(time.time() - t0, 1))

    # (a) calendar / return construction
    out["calendar_checks"] = calendar_checks(D)
    # clean_aum uses the NEXT day's AUM to drop one-day spikes: how many values does that touch?
    nbad = {}
    for t in D["aum"].columns:
        a = D["aum"][t].where(D["aum"][t] > 0)
        la = np.log(a)
        d = la.diff()
        bad = (d.abs() > np.log(4)) & ((d + d.shift(-1)).abs() < np.log(1.5))
        if bad.sum():
            nbad[t] = [str(x.date()) for x in bad[bad].index]
    out["clean_aum_spike_removals_using_next_day"] = nbad
    # (b) independent re-implementation of the primary strategy (own calendars)
    s_n1, _ = N1.strategy(D, G, MAIN_U, sizing="f_design", exit_="close")
    s_ind = indep_strategy(D, G)
    j = pd.concat([s_n1.gross.rename("n1"), s_ind.gross.rename("ind")], axis=1)
    out["independent_strategy_check"] = {
        "n_n1": int(s_n1.gross.notna().sum()), "n_indep": int(s_ind.gross.notna().sum()),
        "n_common": int(j.dropna().shape[0]), "max_abs_diff_gross": float((j.n1 - j.ind).abs().max()),
        "corr": float(j.corr().iloc[0, 1]),
        "sharpe_validation_n1": sr(s_n1.gross.loc[N1.VALID[0]:]), "sharpe_validation_indep": sr(s_ind.gross.loc[N1.VALID[0]:]),
        "sharpe_net_validation_indep": sr(s_ind.net.loc[N1.VALID[0]:])}
    count(1)
    print("calendar + indep done", round(time.time() - t0, 1))

    # (c) corrected Gamma, issuer AUM: baseline for the adversarial comparisons (+ drop 2020)
    out["aum_issuer"] = eval_G(D, G, label="aum_issuer")
    out["aum_issuer_ex2020"] = eval_G(D, G, drop_years=(2020,), label="aum_issuer_ex2020")
    # (d) dollar-volume proxy for AUM
    for win in (20, 60):
        DVL = letf_dollar_volume(D, med_win=win)
        Gdv = build_gamma_L(D, Lc, aum=DVL)[0]
        out[f"dv_proxy_med{win}"] = eval_G(D, Gdv, label=f"dv_proxy_med{win}")
        if win == 20:
            out["dv_proxy_med20_ex2020"] = eval_G(D, Gdv, drop_years=(2020,), label="dv_proxy_med20_ex2020")
            # how similar are the two forcing measures?
            sim = {}
            for u in MAIN_U:
                adv = D["DV"][u].rolling(20, min_periods=10).mean().shift(1)
                fa, fd_ = (G[u] / adv).where(G[u] > 0), (Gdv[u] / adv).where(Gdv[u] > 0)
                x = pd.concat([fa, fd_], axis=1).loc["2010-02-11":LAST].dropna()
                lx = np.log(x)
                # within-year (daily) component
                wy = lx - lx.groupby(lx.index.year).transform("mean")
                sim[u] = {"corr_log_levels": float(lx.corr().iloc[0, 1]),
                          "corr_within_year": float(wy.corr().iloc[0, 1]),
                          "corr_daily_changes": float(lx.diff().corr().iloc[0, 1])}
            out["f_aum_vs_f_dv_similarity"] = sim
    print("dv proxy done", round(time.time() - t0, 1))
    # (e) real-time (non-interpolated) AUM and ProShares interpolation-error check
    Art = aum_realtime(D)
    out["aum_realtime_ffill"] = eval_G(D, build_gamma_L(D, Lc, aum=Art)[0], label="aum_realtime_ffill")
    Api = proshares_interp(D, "interp")
    out["proshares_quarterly_interp"] = eval_G(D, build_gamma_L(D, Lc, aum=Api)[0], label="proshares_quarterly_interp")
    Apf = proshares_interp(D, "ffill")
    out["proshares_quarterly_ffill"] = eval_G(D, build_gamma_L(D, Lc, aum=Apf)[0], label="proshares_quarterly_ffill")
    print("aum variants done", round(time.time() - t0, 1))
    # (f) 15:30-signal version (corrected Gamma; ETFs and single stocks)
    out["signal_1530"] = check_1530(D, G)
    print("1530 done", round(time.time() - t0, 1))
    # (g) protocol low-end costs (SPY/QQQ/IWM/DIA 0.5 bp, sectors ~0.75-1 bp, smaller ETFs 1.5-2 bp)
    low = {}
    for sizing in ["f_design", "plain"]:
        s, _ = N1.strategy(D, G, MAIN_U, sizing=sizing, exit_="close", cost_mult=0.5)
        sm_ = N1.summarize(s)
        low[sizing] = {p: {"sharpe_gross": sm_[p]["sharpe_gross"], "sharpe_net": sm_[p]["sharpe_net"]}
                       for p in ["design", "validation", "recent_2015_2026"]}
        count(1)
    out["low_end_costs_half"] = low
    # (h) single-stock section re-run pieces that the leverage fix touches most: per stock f series ratio
    st = {}
    for u in STOCK_U + ["AAPL", "AMZN", "MSFT", "GOOGL"]:
        adv = D["DV"][u].rolling(20, min_periods=10).mean().shift(1)
        f1, f0 = (G[u] / adv).where(G[u] > 0), (G0[u] / adv).where(G0[u] > 0)
        st[u] = {"mean_f_orig_2022plus": float(f0.loc["2022-08-01":].mean()),
                 "mean_f_corr_2022plus": float(f1.loc["2022-08-01":].mean()),
                 "mean_f_orig_2023": float(f0.loc["2023"].mean()) if f0.loc["2023"].notna().any() else None,
                 "mean_f_corr_2023": float(f1.loc["2023"].mean()) if f1.loc["2023"].notna().any() else None}
    out["single_stock_f_orig_vs_corr"] = st
    out["n_variants_adversarial"] = NV["n"]
    out["_runtime_s"] = time.time() - t0
    dump(out, CACHE_A / "adversarial.json")
    print("saved adversarial", round(time.time() - t0, 1), "variants", NV["n"])


# ============================================================================ stage 3b: extra checks
def dose_response_alt(D, G):
    """Re-run N1's slow-footprint dose-response block (cells + post-hoc block) for an alternative Gamma."""
    C, grow, _ = N1.growth_analysis(D, G)
    hres, _ = N1.hourly_analysis(D, G, MAIN_U + STOCK_U + CTRL)
    P = N1.make_panel(D, G, MAIN_U, "2010-02-11", LAST)
    stub = {"panel": {"full": N1.panel_regs(P, ys=("cc1",))}, "growth_cells": C.round(4).to_dict("records"),
            "fdt_hourly": hres}
    s_plain, _ = N1.strategy(D, G, MAIN_U, sizing="plain", exit_="close")
    rp = N1.robustness_posthoc(D, G, stub, s_plain)
    count(12)
    keep = ["growth_letf_era_2010plus", "growth_letf_era_detrended", "growth_letf_era_gamma_vs_adv_detrended",
            "growth_all_cells_detrended"]
    out = {"growth_test_all_cells": grow} | {k: rp[k] for k in keep}
    out["annual_mean_f_vertex"] = {p: rp["f_annual_mean"][p]["cc1"]["t_vertex"] for p in rp["f_annual_mean"]}
    out["prev_year_f_vertex"] = {p: rp["f_prev_year_mean"][p]["cc1"]["t_vertex"] for p in rp["f_prev_year_mean"]}
    out["strategy_prev_year_f"] = {p: {k: rp["strategy_prev_year_f"][p][k] for k in ["sharpe_gross", "sharpe_net"]}
                                   for p in ["design", "validation", "recent_2015_2026"]}
    out["strategy_prev_year_f_incremental_vs_plain"] = {p: rp["strategy_prev_year_f_incremental_vs_plain"][p]["alpha_t"]
                                                        for p in rp["strategy_prev_year_f_incremental_vs_plain"]}
    return out


def strat_1530_lagged_vol(D, G, HP, units, sizing="f_design"):
    """15:30-signal strategy with the vol scaling lagged one day (N1's version sizes with EWMA vol that includes
    r_t, i.e. the last half hour, which is not known at 15:30). Same costs/borrow as N1."""
    R, DV, rf = D["R"], D["DV"], D["rf"]
    out = {}
    for nm in ["signal_close_to_close", "signal_to_1530"]:
        gross_u, net_u = {}, {}
        for u in units:
            r = R[u]
            pre = HP[HP.unit == u].set_index("date").r_pre.reindex(D["days"])
            sgnl = pre if nm == "signal_to_1530" else r.where(pre.notna())
            adv = DV[u].rolling(20, min_periods=10).mean().shift(1)
            f = (G[u] / adv).replace([np.inf, -np.inf], np.nan)
            sig = N1.ewma_vol(r).shift(1)
            fd = f.loc[N1.DESIGN[0]:N1.DESIGN[1]]
            fd = fd[fd > 0]
            fbar = fd.mean() if len(fd) > 100 else f[f > 0].iloc[:250].mean()
            if sizing == "f_design":
                w = -np.sign(sgnl) * np.minimum(f / fbar, 3.0)
            else:
                w = -np.sign(sgnl)
            w = (w * 0.01 / sig).where((f > 0) & sgnl.notna() & sig.notna()).fillna(0.0)
            gross = w * (r - rf).shift(-1)
            to = (w - w.shift(1).fillna(0.0) * (1 + r)).abs()
            net = gross - to * N1.COST_BP[u] * 1e-4 - (-w).clip(lower=0) * N1.BORROW.get(u, 0.01) / 252
            gross_u[u], net_u[u] = gross.where(w != 0), net.where(w != 0)
        Gr, Nt = pd.DataFrame(gross_u).loc["2024-02-02":LAST], pd.DataFrame(net_u).loc["2024-02-02":LAST]
        n = Gr.notna().sum(axis=1).replace(0, np.nan)
        g, ne = (Gr.sum(axis=1) / n).dropna(), (Nt.sum(axis=1) / n).dropna()
        out[nm] = {"sharpe_gross": sr(g), "sharpe_net": sr(ne), "n": int(len(g))}
        count(1)
    return out


def extra():
    NV["n"] = 0
    t0 = time.time()
    D = N1.load_data()
    Lc = lev_frame(D, "corr")
    G = build_gamma_L(D, Lc)[0]
    out = {}
    out["dose_response_corrected_issuer_aum"] = dose_response_alt(D, G)
    print("dose corr", round(time.time() - t0, 1))
    Gdv = build_gamma_L(D, Lc, aum=letf_dollar_volume(D, 20))[0]
    out["dose_response_dv_proxy_med20"] = dose_response_alt(D, Gdv)
    print("dose dv", round(time.time() - t0, 1))
    Grt = build_gamma_L(D, Lc, aum=aum_realtime(D))[0]
    out["dose_response_aum_realtime_ffill"] = dose_response_alt(D, Grt)
    print("dose rt", round(time.time() - t0, 1))
    _, HP = N1.hourly_analysis(D, G, MAIN_U + STOCK_U + CTRL)
    out["strategy_1530_lagged_vol_etf10_fdesign"] = strat_1530_lagged_vol(D, G, HP, MAIN_U, "f_design")
    out["strategy_1530_lagged_vol_etf10_plain"] = strat_1530_lagged_vol(D, G, HP, MAIN_U, "plain")
    # glitch day: Yahoo open == close in 8 of 10 underlyings on 2010-03-19 -> rerun design-period on1/id1 panel without it
    P = N1.make_panel(D, G, MAIN_U, *N1.DESIGN)
    P2 = renorm(P[~pd.to_datetime(P.date).isin([pd.Timestamp("2010-03-18"), pd.Timestamp("2010-03-19")])])
    o = N1.panel_regs(P2, ys=("on1", "id1"))
    out["design_on1_id1_without_2010_03_19_glitch"] = {y: {"b": o[y]["b_vertex"], "t": o[y]["t_vertex"]} for y in o}
    count(2)
    out["n_variants_extra"] = NV["n"]
    out["_runtime_s"] = time.time() - t0
    dump(out, CACHE_A / "extra.json")
    print("saved extra", round(time.time() - t0, 1), "variants", NV["n"])


def extra2():
    """What drives the shift of N1's post-hoc ADV250-normalised vertex (t -2.06 -> -1.78 after the leverage fix)?"""
    NV["n"] = 0
    D = N1.load_data()
    Go = build_gamma_L(D, lev_frame(D, "orig"))[0]
    Gc = build_gamma_L(D, lev_frame(D, "corr"))[0]
    out = {}
    for tag, G in {"orig": Go, "corr": Gc}.items():
        P = N1.make_panel(D, G, MAIN_U, "2010-02-11", LAST, adv_win=250)
        dts = pd.to_datetime(P.date)
        variants = {"all": P,
                    "drop_GDX_2020_03_16_to_04_03": P[~((P.unit == "GDX") & (dts >= "2020-03-16") & (dts <= "2020-04-03"))],
                    "drop_all_2020_03_09_to_04_09": P[~((dts >= "2020-03-09") & (dts <= "2020-04-09"))],
                    "drop_GDX_unit": P[P.unit != "GDX"]}
        for nm, Q in variants.items():
            o = N1.panel_regs(Q, ys=("cc1",))
            out[f"{tag}|{nm}"] = {"b": o["cc1"]["b_vertex"], "t": o["cc1"]["t_vertex"], "n": o["cc1"]["n"]}
            count(1)
        pu = N1.per_unit_regs(P, ys=("cc1",))
        out[f"{tag}|per_unit_t"] = {u: v["cc1"]["t_vertex"] for u, v in pu.items() if "cc1" in v}
        count(1)
    out["n_variants_extra2"] = NV["n"]
    dump(out, CACHE_A / "extra2.json")
    for k, v in out.items():
        print(k, v)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("main_orig", "all"):
        run_main("orig")
    if stage in ("main_corr", "all"):
        run_main("corr")
    if stage in ("adversarial", "all"):
        adversarial()
    if stage in ("extra", "all"):
        extra()
    if stage in ("extra2", "all"):
        extra2()
    if stage in ("assemble", "all"):
        import N1A_assemble  # noqa: F401  (helper file with the same prefix)
        N1A_assemble.main()
