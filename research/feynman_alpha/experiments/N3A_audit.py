"""N3A audit of N3 (volatility_drag_harvest) and its verifier N3V: leverage-regime corrections.

Known input error: N3's lev_series() dates every 2020 Direxion 3x->2x change at 2020-04-01, while
data/clean/y3_leverage_history.csv has GUSH 2020-03-09, DRIP 03-10, JNUG 03-17, NUGT/DUST/JDST 03-18 (ERX/ERY 04-01),
and N3 located the 2024 single-stock change dates by its own change-point search.

Parts
  A  leverage dating diagnostics: which dating fits the March-2020 daily data (N3 / file / data best-fit change point);
     single-stock 2024 change dates (N3 search vs file); NUGT/DUST 2010-12..2011-12 (2x vs 3x)
  B  fund-year one-loop drag check (realized log V_L - L log V_U - (1-L) log(1+rf) vs -L(L-1)/2 sum x^2, + cubic, exact)
     for several leverage specs: orig (N3, must reproduce N3's CSV), file, bestfit, file with the March-2020 weeks
     removed; pooled and by category; residual lists
  C  N3's claim 'the cubic term matters only in crash years, e.g. GUSH 2020': 2020 windows (Jan-Mar 6, Mar 9-31,
     Apr-Dec) for GUSH DRIP NUGT DUST JNUG JDST (+ ERX ERY as controls, dated identically by N3 and the file)
  D  pair-short strategies: N3 engine (orig vs file leverage, plus a weight-timing variant) and the N3V engine rerun
     with the current leverage file vs N3V's saved numbers
Run: cd research/feynman_alpha && OMP_NUM_THREADS=1 nice -n 10 python3 experiments/N3A_audit.py [A|B|C|D|all]
Writes only results/N3A_audit.json and data/cache_N3A/*.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

warnings.simplefilter("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
import core  # noqa: E402
import N3_volatility_drag_harvest as N3  # noqa: E402  (module import only loads data; main() is guarded)

NAME = "N3A_audit"
CACHE = ROOT / "data" / "cache_N3A"
CACHE.mkdir(exist_ok=True)
RES = ROOT / "results"
T0 = time.time()
NV = {"A": 0, "B": 0, "C": 0, "D": 0}

R, RF, META = N3.R, N3.RF, N3.META
LEVH = pd.read_csv(core.CLEAN / "y3_leverage_history.csv", parse_dates=["start", "end"]).sort_values(["ticker", "start"])
LEV_ORIG = N3.lev_series
PAIR_TARGETS_ORIG = N3.pair_targets
J3 = json.load(open(RES / "N3_volatility_drag_harvest.json"))
J3V = json.load(open(RES / "N3V_verify.json"))
CSV3 = RES / "N3_volatility_drag_harvest_theory_fund_years.csv"

DIREX = [("GUSH", "XOP"), ("DRIP", "XOP"), ("NUGT", "GDX"), ("DUST", "GDX"), ("JNUG", "GDXJ"), ("JDST", "GDXJ"),
         ("ERX", "XLE"), ("ERY", "XLE")]
DIREX_F = [f for f, _ in DIREX]
MARCH = ("2020-03-09", "2020-03-31")


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def rnd(x, k=3):
    if x is None:
        return None
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), k)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, dict):
        return {str(kk): rnd(v, k) for kk, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v, k) for v in x]
    return x


def save_part(name: str, obj):
    with open(CACHE / f"{name}.json", "w") as fh:
        json.dump(rnd(obj, 4), fh, indent=1, default=str)


def load_part(name: str):
    p = CACHE / f"{name}.json"
    return json.load(open(p)) if p.exists() else None


# ============================================================================================ leverage specs
def lev_file(t: str, idx: pd.DatetimeIndex) -> pd.Series:
    """Leverage by date from y3_leverage_history.csv (first regime back-filled before launch)."""
    rows = LEVH[LEVH.ticker == t]
    if rows.empty:
        return pd.Series(float(META.loc[t, "leverage"]), index=idx)
    s = pd.Series(np.nan, index=idx, dtype=float)
    for _, r in rows.iterrows():
        s[idx >= r.start] = float(r.leverage)
    return s.bfill().ffill()


def lev_official(t: str, idx: pd.DatetimeIndex) -> pd.Series:
    """Issuer dating for the 2020 Direxion funds (3x through 2020-03-31, 2x from 2020-04-01 = N3's dating, per the
    SEC 497 supplement dated 2020-03-27); every other fund from the leverage file."""
    return LEV_ORIG(t, idx) if t in DIREX_F else lev_file(t, idx)


BESTFIT_DATES: dict = {}


def lev_bestfit(t: str, idx: pd.DatetimeIndex) -> pd.Series:
    """File leverage, but the 2020 Direxion 3x->2x date replaced by the data best-fit (min SSE) change point."""
    s = lev_file(t, idx)
    if t in BESTFIT_DATES:
        sg = np.sign(float(META.loc[t, "leverage"]))
        c = pd.Timestamp(BESTFIT_DATES[t])
        m = (idx >= "2011-12-02") & (idx <= "2020-12-31") if t in ("NUGT", "DUST") else (idx <= "2020-12-31")
        s[m & (idx < c)] = 3 * sg
        s[m & (idx >= c)] = 2 * sg
    return s


def ensure_bestfit():
    if BESTFIT_DATES:
        return
    a = load_part("partA")
    if a is None:
        partA()
        a = load_part("partA")
    for f in DIREX_F:
        BESTFIT_DATES[f] = a["direxion_2020"][f]["bestfit_change_sse"]


# ============================================================================================ part A: leverage dating
def fund_frame(f: str, u: str, a: str, b: str) -> pd.DataFrame:
    d = pd.concat([R[f], R[u], RF], axis=1, keys=["f", "u", "rf"]).dropna().loc[a:b]
    d["x"] = d.u - d.rf
    d["y"] = d.f - d.rf
    return d


def fit_err(d: pd.DataFrame, L: pd.Series) -> dict:
    e = d.y - L.reindex(d.index) * d.x
    return {"sse": float((e ** 2).sum()), "sae": float(e.abs().sum())}


def partA() -> dict:
    out = {"direxion_2020": {}, "single_stock_2024": {}, "nugt_dust_2010_2012": {}}
    wins = {"feb03_mar06": ("2020-02-03", "2020-03-06"), "mar09": ("2020-03-09", "2020-03-09"),
            "mar10_mar17": ("2020-03-10", "2020-03-17"), "mar18_mar31": ("2020-03-18", "2020-03-31"),
            "apr01_apr30": ("2020-04-01", "2020-04-30"), "may01_jun30": ("2020-05-01", "2020-06-30")}
    for f, u in DIREX:
        d = fund_frame(f, u, "2020-01-02", "2020-06-30")
        sg = np.sign(float(META.loc[f, "leverage"]))
        Ln3, Lfi = LEV_ORIG(f, d.index), lev_file(f, d.index)
        cands = d.loc["2020-02-18":"2020-04-30"].index
        sse, sae = {}, {}
        for c in cands:
            L = pd.Series(np.where(d.index < c, 3 * sg, 2 * sg), index=d.index)
            e = fit_err(d, L)
            sse[c], sae[c] = e["sse"], e["sae"]
        c_sse, c_sae = min(sse, key=sse.get), min(sae, key=sae.get)
        Lbf = pd.Series(np.where(d.index < c_sse, 3 * sg, 2 * sg), index=d.index)
        NV["A"] += 3                                   # three datings compared (N3, file, best fit)
        res = {"proxy": u, "file_change": str(LEVH[(LEVH.ticker == f) & (LEVH.start >= "2020-01-01")].start.min().date()),
               "n3_change": "2020-04-01", "bestfit_change_sse": str(c_sse.date()), "bestfit_change_sae": str(c_sae.date())}
        for wn, (a, b) in {"jan_jun_2020": ("2020-01-02", "2020-06-30"), "mar09_mar31": MARCH,
                           "mar11_mar31_ex_mar09_10": ("2020-03-11", "2020-03-31")}.items():
            z = d.loc[a:b]
            res[f"fit_{wn}"] = {"n3": fit_err(z, Ln3), "file": fit_err(z, Lfi), "bestfit": fit_err(z, Lbf)}
        # disputed days only: from the file's change date to 2020-03-31 (N3 says 3x, the file says 2x)
        z = d.loc[res["file_change"]:"2020-03-31"]
        e3, e2 = (z.y - 3 * sg * z.x).abs(), (z.y - 2 * sg * z.x).abs()
        big = z.x.abs() > 0.03
        res["disputed_window"] = f"{res['file_change']}..2020-03-31"
        res["disputed_n_days"] = int(len(z))
        res["disputed_days_3x_fits_better"] = int((e3 < e2).sum())
        res["disputed_days_2x_fits_better"] = int((e2 < e3).sum())
        res["disputed_bigmove_days_3x_better"] = int(((e3 < e2) & big).sum())
        res["disputed_bigmove_days_2x_better"] = int(((e2 < e3) & big).sum())
        if len(z):
            res["disputed_ols_beta_no_const"] = float((z.x * z.y).sum() / (z.x ** 2).sum())
            res["disputed_median_ratio_absx_gt_2pct"] = float((z.y / z.x)[z.x.abs() > 0.02].median())
            res["disputed_fit"] = {"n3_3x": {"sse": float(((z.y - 3 * sg * z.x) ** 2).sum()), "sae": float(e3.sum())},
                                   "file_2x": {"sse": float(((z.y - 2 * sg * z.x) ** 2).sum()), "sae": float(e2.sum())}}
            # cumulative compounding over the disputed window: actual vs L x daily-compounded proxy; L* matches it
            def cum_model(L):
                v = 1 + z.rf + L * z.x
                return float(np.log(v).sum()) if (v > 0).all() else float("nan")
            act = float(np.log1p(z.f).sum())
            grid = np.arange(1.0, 3.51, 0.01) * sg
            gaps = np.array([abs(cum_model(L) - act) if np.isfinite(cum_model(L)) else np.inf for L in grid])
            res["disputed_cumulative_log_pct"] = {"actual": act * 100, "model_2x": cum_model(2 * sg) * 100,
                                                  "model_3x": cum_model(3 * sg) * 100,
                                                  "L_star_matching_cumulative": float(grid[int(np.argmin(gaps))])}
            zz = z.iloc[2:] if f in ("GUSH", "DRIP") else z          # GUSH/DRIP without their first two disputed days
            res["disputed_fit_ex_first2days"] = {
                "n3_3x": {"sse": float(((zz.y - 3 * sg * zz.x) ** 2).sum()), "sae": float((zz.y - 3 * sg * zz.x).abs().sum())},
                "file_2x": {"sse": float(((zz.y - 2 * sg * zz.x) ** 2).sum()), "sae": float((zz.y - 2 * sg * zz.x).abs().sum())}}
        res["window_beta"] = {}
        for k, (a, b) in wins.items():
            zz = d.loc[a:b]
            bb = float((zz.x * zz.y).sum() / (zz.x ** 2).sum())
            mr = (zz.y / zz.x)[zz.x.abs() > 0.02]
            res["window_beta"][k] = {"ols_beta_no_const": bb, "n": int(len(zz)),
                                     "median_ratio_absx_gt_2pct": float(mr.median()) if len(mr) else None}
        res["march_daily"] = {str(k.date()): {"x_pct": round(float(v.x * 100), 2), "fund_excess_pct": round(float(v.y * 100), 2),
                                              "ratio": round(float(v.y / v.x), 2) if abs(v.x) > 1e-4 else None,
                                              "L_n3": float(Ln3[k]), "L_file": float(Lfi[k])}
                              for k, v in d.loc["2020-03-05":"2020-04-03"].iterrows()}
        out["direxion_2020"][f] = res
    # single-stock 2024 change dates: N3's own change-point search vs the file
    for t in ("TSLL", "TSLQ", "NVDL", "NVD", "AAPU", "AMZU", "MSFU", "GGLL", "NVDU", "CONL"):
        c3 = N3.change_date(t)
        cf = LEVH[(LEVH.ticker == t)].sort_values("start").start.iloc[-1]
        u = META.loc[t, "underlying"]
        d = fund_frame(t, u, "2023-10-01", "2024-09-30")
        L3, Lf = LEV_ORIG(t, d.index), lev_file(t, d.index)
        diff = d.index[(L3 != Lf).values]
        out["single_stock_2024"][t] = {"n3_change": str(c3.date()), "file_change": str(cf.date()), "n_days_differ": int(len(diff)),
                                       "days_differ": [str(x.date()) for x in diff],
                                       "used_in_N3_pairs_or_fund_years": t not in ("NVDU", "CONL"),
                                       "sse_on_differing_days": {"n3": fit_err(d.loc[diff], L3)["sse"] if len(diff) else 0.0,
                                                                 "file": fit_err(d.loc[diff], Lf)["sse"] if len(diff) else 0.0},
                                       "differing_days_detail": {str(k.date()): {"x_pct": round(float(v.x * 100), 2),
                                                                                 "fund_excess_pct": round(float(v.y * 100), 2),
                                                                                 "L_n3": float(L3[k]), "L_file": float(Lf[k])}
                                                                 for k, v in d.loc[diff].iterrows()}}
        NV["A"] += 1
    # NUGT/DUST launch year: N3 used 2x before 2011-12-02 (= current file); N3V's run used an older file (3x)
    for t in ("NUGT", "DUST"):
        d = fund_frame(t, "GDX", "2010-12-09", "2012-12-31")
        for k, (a, b) in {"2010-12-09_2011-12-01": ("2010-12-09", "2011-12-01"),
                          "2011-12-02_2012-12-31": ("2011-12-02", "2012-12-31")}.items():
            z = d.loc[a:b]
            out["nugt_dust_2010_2012"][f"{t}_{k}"] = {
                "ols_beta_no_const": float((z.x * z.y).sum() / (z.x ** 2).sum()),
                "L_n3": float(LEV_ORIG(t, z.index).mean()), "L_file": float(lev_file(t, z.index).mean())}
    out["tslr_mstx"] = "TSLR and MSTX are not in N3's pair lists or fund-year panel; their mis-dated leverage has no effect on N3."
    save_part("partA", out)
    return out


# ============================================================================================ part B: theory check
def drag_daily(x: pd.Series, rL: pd.Series, rfv: pd.Series, L: pd.Series) -> pd.DataFrame:
    """Same daily terms as N3.drag_rows (kept daily so windows can be cut)."""
    d = pd.concat([rL.rename("rL"), x.rename("x"), rfv.rename("rf"), L.rename("L")], axis=1).dropna()
    rU = d.rf + d.x
    o = pd.DataFrame(index=d.index)
    o["real"] = np.log1p(d.rL) - d.L * np.log1p(rU) - (1 - d.L) * np.log1p(d.rf)
    o["d2"] = -d.L * (d.L - 1) / 2 * d.x ** 2
    o["d3"] = d.L * (d.L ** 2 - 1) / 3 * d.x ** 3
    o["d4"] = -d.L * (d.L ** 3 - 1) / 4 * d.x ** 4
    o["exact"] = np.log1p(d.rf + d.L * d.x) - d.L * np.log1p(rU) - (1 - d.L) * np.log1p(d.rf)
    o["x2"] = d.x ** 2
    o["L"] = d.L
    o["x"] = d.x
    o["rL"] = d.rL
    return o


def agg_rows(leg: str, o: pd.DataFrame, source: str, pair: str) -> list:
    g = o.groupby(o.index.year)
    agg = g.agg(real=("real", "sum"), d2=("d2", "sum"), d3=("d3", "sum"), d4=("d4", "sum"), exact=("exact", "sum"),
                x2=("x2", "sum"), L=("L", "mean"))
    agg["n"] = g.size()
    agg["n_exact_nan"] = g["exact"].apply(lambda s: int(s.isna().sum()))
    rows = []
    for yr, a in agg.iterrows():
        rows.append({"fund": leg, "source": source, "year": int(yr), "n": int(a.n), "L": round(float(a.L), 2),
                     "realized_drag_pct": float(a.real * 100), "theory_d2_pct": float(a.d2 * 100),
                     "theory_d2d3_pct": float((a.d2 + a.d3) * 100), "cubic_d3_pct": float(a.d3 * 100),
                     "quartic_d4_pct": float(a.d4 * 100), "exact_pct": float(a.exact * 100),
                     "fees_tracking_pct": float((a.real - a.exact) * 100),
                     "realized_var_ann": float(a.x2 / a.n * 252), "n_exact_nan": int(a.n_exact_nan), "pair": pair})
    return rows


DIVERGENT: list = []


def _divergent(o: pd.DataFrame, leg: str, source: str):
    """Fund-days where |L x| >= 1: the log expansion of log(1 + L x) diverges and the exact term may be undefined."""
    m = (o.L * o.x).abs() >= 1.0
    for k, v in o[m].iterrows():
        DIVERGENT.append({"fund": leg, "source": source, "date": str(k.date()), "L": float(v.L), "x_pct": round(float(v.x * 100), 2),
                          "Lx": round(float(v.L * v.x), 3), "exact_is_nan": bool(not np.isfinite(v.exact)),
                          "d2_pct": round(float(v.d2 * 100), 1), "d3_pct": round(float(v.d3 * 100), 1),
                          "real_pct": round(float(v.real * 100), 1)})


def theory_df(levfun, drop_days: dict | None = None, keep_daily: set | None = None):
    """Replicates N3.part1_theory row by row (same loop order, so duplicated legs TSLL/NVDL stay duplicated).
    drop_days: {fund: (a, b)} removes those days from that fund's rows (both sources)."""
    rows, daily = [], {}
    DIVERGENT.clear()
    for b, s, u in N3.CORE + N3.EXTRA + N3.SINGLE:
        rb, rs = R[b], R[s]
        both = pd.concat([rb, rs], axis=1).dropna().index
        Lb, Ls = levfun(b, both), levfun(s, both)
        x_pair = (rb.reindex(both) - rs.reindex(both)) / (Lb - Ls)
        for leg in (b, s):
            o = drag_daily(x_pair, R[leg].reindex(both), RF.reindex(both), levfun(leg, both))
            if drop_days and leg in drop_days:
                a_, b_ = drop_days[leg]
                o = o[~((o.index >= a_) & (o.index <= b_))]
            if len(o) >= 50:
                _divergent(o, leg, "pair")
                rows += agg_rows(leg, o, "pair", f"{b}/{s}")
                if keep_daily and leg in keep_daily:
                    daily[(leg, "pair")] = o
            if leg in N3.PROXY_OK:
                idx = R[leg].dropna().index
                idx = idx[idx >= N3.PROXY_FROM.get(leg, "1900-01-01")]
                x = R[u].reindex(idx) - RF.reindex(idx)
                o = drag_daily(x, R[leg].reindex(idx), RF.reindex(idx), levfun(leg, idx))
                if drop_days and leg in drop_days:
                    a_, b_ = drop_days[leg]
                    o = o[~((o.index >= a_) & (o.index <= b_))]
                if len(o) >= 50:
                    _divergent(o, leg, "proxy")
                    rows += agg_rows(leg, o, "proxy", f"{b}/{s}")
                    if keep_daily and leg in keep_daily:
                        daily[(leg, "proxy")] = o
    return pd.DataFrame(rows), daily


def ols_fit(y: pd.Series, X: pd.DataFrame | pd.Series) -> dict:
    m = sm.OLS(y, sm.add_constant(X)).fit()
    mh = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HC3")
    out = {"intercept_pct": float(m.params.iloc[0]), "r2": float(m.rsquared), "n": int(len(y))}
    names = list(X.columns) if isinstance(X, pd.DataFrame) else [X.name]
    for i, nm in enumerate(names, start=1):
        out[f"b_{nm}"] = float(m.params.iloc[i])
        out[f"se_{nm}"] = float(m.bse.iloc[i])
        out[f"t_hc3_{nm}"] = float(mh.tvalues.iloc[i])
    return out


def fit_block(z: pd.DataFrame) -> dict:
    out = {}
    for th in ("theory_d2_pct", "theory_d2d3_pct", "exact_pct"):
        f = ols_fit(z.realized_drag_pct, z[th])
        out[th] = {"slope": f[f"b_{th}"], "slope_se": f[f"se_{th}"], "intercept_pct": f["intercept_pct"], "r2": f["r2"],
                   "n_fund_years": f["n"]}
    f = ols_fit(z.realized_drag_pct, z[["theory_d2_pct", "cubic_d3_pct"]])
    out["two_regressor_d2_plus_d3"] = {"b_d2": f["b_theory_d2_pct"], "b_d3": f["b_cubic_d3_pct"], "se_d3": f["se_cubic_d3_pct"],
                                       "t_hc3_d3": f["t_hc3_cubic_d3_pct"], "r2": f["r2"]}
    out["exact_on_d2_slope"] = ols_fit(z.exact_pct, z.theory_d2_pct)["b_theory_d2_pct"]
    out["median_abs_cubic_over_quadratic"] = float((z.cubic_d3_pct.abs() / z.theory_d2_pct.abs()).median())
    out["n_fund_years_cubic_gt_1pct"] = int((z.cubic_d3_pct.abs() > 1).sum())
    top = z.reindex(z.cubic_d3_pct.abs().sort_values(ascending=False).index[:6])
    out["largest_cubic_terms"] = [{"fund": r.fund, "year": int(r.year), "cubic_pct": float(r.cubic_d3_pct),
                                   "quadratic_pct": float(r.theory_d2_pct)} for r in top.itertuples()]
    out["n_exact_nan_days_total"] = int(z.n_exact_nan.sum())
    return out


def category_block(z: pd.DataFrame) -> dict:
    z = z.copy()
    z["cat"] = z.fund.map(META.category)
    out = {}
    for cat, zz in z.groupby("cat"):
        if len(zz) < 8:
            continue
        m2 = ols_fit(zz.realized_drag_pct, zz.theory_d2_pct)
        m23 = ols_fit(zz.realized_drag_pct, zz.theory_d2d3_pct)
        mx = ols_fit(zz.realized_drag_pct, zz.exact_pct)
        out[cat] = {"n_fund_years": int(len(zz)), "slope_d2": m2["b_theory_d2_pct"], "slope_d2_se": m2["se_theory_d2_pct"],
                    "intercept_d2_pct": m2["intercept_pct"], "r2_d2": m2["r2"],
                    "slope_d2d3": m23["b_theory_d2d3_pct"], "intercept_d2d3_pct": m23["intercept_pct"], "r2_d2d3": m23["r2"],
                    "slope_exact": mx["b_exact_pct"], "intercept_exact_pct": mx["intercept_pct"], "r2_exact": mx["r2"],
                    "mean_fees_tracking_pct": float(zz.fees_tracking_pct.mean()),
                    "max_abs_cubic_pct": float(zz.cubic_d3_pct.abs().max()),
                    "fund_year_max_abs_cubic": f"{zz.loc[zz.cubic_d3_pct.abs().idxmax(), 'fund']} "
                                               f"{int(zz.loc[zz.cubic_d3_pct.abs().idxmax(), 'year'])}"}
    return out


def residual_list(z: pd.DataFrame, k: int = 12) -> dict:
    m = sm.OLS(z.realized_drag_pct, sm.add_constant(z.theory_d2_pct)).fit()
    zz = z.assign(resid_d2_fit=m.resid, resid_vs_exact=z.realized_drag_pct - z.exact_pct)
    cols = ["fund", "year", "L", "realized_drag_pct", "theory_d2_pct", "cubic_d3_pct", "exact_pct", "resid_d2_fit",
            "resid_vs_exact", "n_exact_nan"]

    def rec(df):
        return [{c: (rnd(v, 2) if c not in ("fund", "year", "n_exact_nan") else (int(v) if c != "fund" else v))
                 for c, v in zip(cols, r)} for r in df[cols].itertuples(index=False)]
    return {"top_abs_resid_vs_pooled_d2_fit": rec(zz.reindex(zz.resid_d2_fit.abs().sort_values(ascending=False).index[:k])),
            "top_abs_resid_vs_exact": rec(zz.reindex(zz.resid_vs_exact.abs().sort_values(ascending=False).index[:k])),
            "direxion_2020_rows": rec(zz[(zz.fund.isin(DIREX_F)) & (zz.year == 2020)])}


def cubic_by_fund_year(z: pd.DataFrame, thr: float = 2.0) -> dict:
    """For fund-years with |d3| > thr %, does adding the cubic term (coefficient fixed at 1, as N3 did) bring the
    pooled fit closer to the realized drag?"""
    m2 = sm.OLS(z.realized_drag_pct, sm.add_constant(z.theory_d2_pct)).fit()
    m23 = sm.OLS(z.realized_drag_pct, sm.add_constant(z.theory_d2d3_pct)).fit()
    zz = z.assign(r2=m2.resid, r23=m23.resid)
    big = zz[zz.cubic_d3_pct.abs() > thr]
    rows = [{"fund": r.fund, "year": int(r.year), "cubic_pct": round(float(r.cubic_d3_pct), 2),
             "resid_d2_fit": round(float(r.r2), 2), "resid_d2d3_fit": round(float(r.r23), 2),
             "resid_vs_exact": round(float(r.realized_drag_pct - r.exact_pct), 2)} for r in big.itertuples()]
    helps = int((big.r23.abs() < big.r2.abs()).sum())
    return {"threshold_pct": thr, "n_fund_years": int(len(big)), "n_cubic_helps": helps,
            "mean_abs_resid_d2_fit": float(big.r2.abs().mean()) if len(big) else None,
            "mean_abs_resid_d2d3_fit": float(big.r23.abs().mean()) if len(big) else None, "rows": rows}


def slope_split(z: pd.DataFrame) -> dict:
    """realized-on-d2 slope ~ (exact-on-d2 slope: higher-order drag terms) x (realized-on-exact slope: costs ~ drag)."""
    a = ols_fit(z.exact_pct, z.theory_d2_pct)["b_theory_d2_pct"]
    b = ols_fit(z.realized_drag_pct, z.exact_pct)["b_exact_pct"]
    c = ols_fit(z.realized_drag_pct, z.theory_d2_pct)["b_theory_d2_pct"]
    return {"realized_on_d2": c, "exact_on_d2_higher_orders": a, "realized_on_exact_costs": b, "product": a * b}


def summarize_theory(df: pd.DataFrame) -> dict:
    out = {}
    for src in ("proxy", "pair"):
        z = df[(df.source == src) & (df.n >= 200)].reset_index(drop=True)
        out[src] = {"pooled": fit_block(z), "residuals": residual_list(z), "cubic_by_fund_year": cubic_by_fund_year(z),
                    "slope_split": slope_split(z)}
        zd = z.drop_duplicates(subset=["fund", "year"]) if src == "proxy" else z
        out[src]["pooled_dedup_legs"] = {"n": int(len(zd)), "d2": fit_block(zd)["theory_d2_pct"]}
        zr = z[z.theory_d2_pct.abs() <= 50]
        out[src]["pooled_abs_d2_le_50pct"] = {k: fit_block(zr)[k] for k in ("theory_d2_pct", "theory_d2d3_pct", "exact_pct")}
        zx = z[~((z.fund.isin(DIREX_F)) & (z.year == 2020))]
        out[src]["pooled_ex_direxion_2020"] = {k: fit_block(zx)[k] for k in ("theory_d2_pct", "theory_d2d3_pct", "exact_pct",
                                                                             "two_regressor_d2_plus_d3")}
        if src == "proxy":
            out[src]["by_category"] = category_block(z)
    return out


def partB() -> dict:
    ensure_bestfit()
    out = {}
    specs = {"orig_n3": (LEV_ORIG, None), "file": (lev_file, None), "bestfit": (lev_bestfit, None),
             "file_ex_march2020_weeks": (lev_file, {f: MARCH for f in DIREX_F}),
             "orig_ex_march2020_weeks": (LEV_ORIG, {f: MARCH for f in DIREX_F})}
    dfs = {}
    for nm, (lf, dd) in specs.items():
        df, _ = theory_df(lf, dd)
        NV["B"] += 1
        dfs[nm] = df
        df.to_csv(CACHE / f"theory_fund_years_{nm}.csv", index=False)
        out[nm] = summarize_theory(df)
        out[nm]["divergent_fund_days_abs_Lx_ge_1"] = list(DIVERGENT)
        log("B", nm, "proxy d2 slope", round(out[nm]["proxy"]["pooled"]["theory_d2_pct"]["slope"], 4),
            "R2", round(out[nm]["proxy"]["pooled"]["theory_d2_pct"]["r2"], 4))
    # reproduction check against N3's saved CSV (orig spec must match exactly, row by row)
    csv = pd.read_csv(CSV3)
    mine = dfs["orig_n3"][csv.columns]
    same_shape = mine.shape == csv.shape
    num = [c for c in csv.columns if c not in ("fund", "source")]
    maxdiff = float(np.nanmax(np.abs(mine[num].astype(float).values - csv[num].astype(float).values))) if same_shape else None
    out["reproduction_vs_N3_csv"] = {"same_shape": bool(same_shape), "rows": int(len(csv)),
                                     "max_abs_diff_numeric": maxdiff,
                                     "key_order_identical": bool(same_shape and (mine[["fund", "source", "year"]].values ==
                                                                                csv[["fund", "source", "year"]].values).all())}
    # which fund-years change between orig and file
    a, b = dfs["orig_n3"], dfs["file"]
    if len(a) == len(b):
        dlt = pd.DataFrame({"fund": a.fund, "source": a.source, "year": a.year, "n": a.n,
                            "d_real": b.realized_drag_pct - a.realized_drag_pct, "d_d2": b.theory_d2_pct - a.theory_d2_pct,
                            "d_d3": b.cubic_d3_pct - a.cubic_d3_pct, "d_exact": b.exact_pct - a.exact_pct,
                            "L_orig": a.L, "L_file": b.L})
        ch = dlt[(dlt[["d_real", "d_d2", "d_d3", "d_exact"]].abs() > 0.01).any(axis=1)]
        out["fund_years_changed_orig_to_file"] = ch.round(3).to_dict("records")
    # duplicated legs in N3's panel
    z = csv[(csv.source == "proxy") & (csv.n >= 200)]
    dup = z[z.duplicated(subset=["fund", "year"], keep=False)]
    out["duplicated_proxy_fund_years_in_N3_panel"] = {"n_rows": int(len(dup)), "funds": sorted(dup.fund.unique().tolist())}
    save_part("partB", out)
    return out


# ============================================================================================ part C: cubic claim, 2020 windows
WIN = {"full_2020": ("2020-01-01", "2020-12-31"), "jan01_mar06": ("2020-01-01", "2020-03-06"),
       "mar09_mar31": MARCH, "apr01_dec31": ("2020-04-01", "2020-12-31")}


def win_stats(o: pd.DataFrame, a: str, b: str, excl: tuple | None = None) -> dict:
    z = o.loc[a:b]
    if excl:
        z = z[~((z.index >= excl[0]) & (z.index <= excl[1]))]
    s = z[["real", "d2", "d3", "d4", "exact"]].sum() * 100
    return {"n": int(len(z)), "n_exact_nan": int(z.exact.isna().sum()), "realized": float(s.real), "d2": float(s.d2),
            "d3": float(s.d3), "d4": float(s.d4), "exact": float(s.exact), "resid_vs_d2": float(s.real - s.d2),
            "resid_vs_d2d3": float(s.real - s.d2 - s.d3), "resid_vs_exact": float(s.real - s.exact),
            "cubic_helps": bool(abs(s.real - s.d2 - s.d3) < abs(s.real - s.d2)),
            "mean_L": float(z.L.mean()) if len(z) else None}


def partC() -> dict:
    ensure_bestfit()
    B = load_part("partB")
    out = {"specs": {}}
    for nm, lf in (("orig_n3", LEV_ORIG), ("file", lev_file), ("bestfit", lev_bestfit)):
        _, daily = theory_df(lf, None, keep_daily=set(DIREX_F))
        NV["C"] += 1
        fit = B[nm]["proxy"]["pooled"]["theory_d2_pct"] if B else None
        fitp = B[nm]["pair"]["pooled"]["theory_d2_pct"] if B else None
        res = {}
        for f in DIREX_F:
            for src in ("proxy", "pair"):
                o = daily.get((f, src))
                if o is None:
                    continue
                w = {k: win_stats(o, a, b) for k, (a, b) in WIN.items()}
                w["2020_ex_mar09_31"] = win_stats(o, "2020-01-01", "2020-12-31", MARCH)
                fl = fit if src == "proxy" else fitp
                if fl:
                    w["full_2020"]["resid_vs_pooled_d2_fit"] = float(w["full_2020"]["realized"] -
                                                                     (fl["intercept_pct"] + fl["slope"] * w["full_2020"]["d2"]))
                res[f"{f}_{src}"] = w
        out["specs"][nm] = res
        if nm in ("orig_n3", "file"):
            for f in ("GUSH", "DRIP", "NUGT", "JNUG"):
                o = daily[(f, "proxy")].loc["2020-03-05":"2020-04-02"]
                out.setdefault("daily_proxy_march", {}).setdefault(f, {})[nm] = {
                    str(k.date()): {"x_pct": round(float(v.x * 100), 2), "rL_pct": round(float(v.rL * 100), 2), "L": float(v.L),
                                    "real_pct": round(float(v.real * 100), 2), "d2_pct": round(float(v.d2 * 100), 2),
                                    "d3_pct": round(float(v.d3 * 100), 2),
                                    "exact_pct": None if not np.isfinite(v.exact) else round(float(v.exact * 100), 2)}
                    for k, v in o.iterrows()}
    # does the cubic term help in the pooled fit: for each spec, R2 d2 vs d2+d3 (fixed coef 1) and free d3 coefficient
    if B:
        cub = {}
        for nm in ("orig_n3", "file", "bestfit", "file_ex_march2020_weeks", "orig_ex_march2020_weeks"):
            p = B[nm]["proxy"]["pooled"]
            q = B[nm]["proxy"]["pooled_ex_direxion_2020"]
            cub[nm] = {"r2_d2": p["theory_d2_pct"]["r2"], "r2_d2d3": p["theory_d2d3_pct"]["r2"], "r2_exact": p["exact_pct"]["r2"],
                       "free_b_d3": p["two_regressor_d2_plus_d3"]["b_d3"], "t_hc3_d3": p["two_regressor_d2_plus_d3"]["t_hc3_d3"],
                       "n_cubic_gt_1pct": p["n_fund_years_cubic_gt_1pct"],
                       "largest_cubic": p["largest_cubic_terms"][0],
                       "ex_direxion_2020_r2_d2": q["theory_d2_pct"]["r2"], "ex_direxion_2020_r2_d2d3": q["theory_d2d3_pct"]["r2"],
                       "ex_direxion_2020_free_b_d3": q["two_regressor_d2_plus_d3"]["b_d3"],
                       "ex_direxion_2020_t_hc3_d3": q["two_regressor_d2_plus_d3"]["t_hc3_d3"]}
        out["pooled_cubic_effect"] = cub
    save_part("partC", out)
    return out


# ============================================================================================ part D: pair strategies
def pair_targets_next(LV, avail):
    """Weight-timing variant: positions set at the close of t use the leverage that applies on t+1."""
    LVn = np.vstack([LV[1:], LV[-1:]])
    return PAIR_TARGETS_ORIG(LVn, avail)


KEYS = ("sharpe_full_b0", "mean_full_b0_pct", "sharpe_val_b0", "mean_val_b0_pct", "t_val_b0", "max_dd_pct", "worst_month_pct",
        "breakeven_borrow_val_pct", "sharpe_val_realistic", "n_ruin_periods")


def cmp_compact(c: dict) -> dict:
    d = {k: c.get(k) for k in KEYS}
    d["covid_0219_0331_pct"] = c.get("episodes_pct", {}).get("covid_2020-02-19_03-31")
    return d


def n3_engine(levfun, timing: str = "same") -> tuple[dict, dict]:
    N3.lev_series = levfun
    N3.pair_targets = pair_targets_next if timing == "next" else PAIR_TARGETS_ORIG
    res, ser = {}, {}
    try:
        sets = {"core11": N3.CORE, "index4": [N3.CORE[0], N3.CORE[1], N3.CORE[2], N3.CORE[4]],
                "other7": [N3.CORE[i] for i in (3, 5, 6, 7, 8, 9, 10)], "single10": N3.SINGLE}
        for sname, pl in sets.items():
            for fq in ("D", "W", "M"):
                out = N3.eval_pairs(pl, fq)
                r, r0, _ = N3.summarize(out, f"{sname}_{fq}")
                NV["D"] += 1
                res[f"{sname}_{fq}"] = cmp_compact(N3.compact(r))
                ser[f"{sname}_{fq}"] = r0
        for fq in ("W", "M"):
            out = N3.eval_pairs(N3.CORE, fq, offset=1)
            r, r0, _ = N3.summarize(out, f"core11_{fq}_lag1")
            NV["D"] += 1
            res[f"core11_{fq}_lag1"] = cmp_compact(N3.compact(r))
            ser[f"core11_{fq}_lag1"] = r0
        out = N3.eval_pairs(N3.CORE, "M", band=1.5)
        r, r0, _ = N3.summarize(out, "core11_M_band1.5")
        NV["D"] += 1
        res["core11_M_band1.5"] = cmp_compact(N3.compact(r))
        ser["core11_M_band1.5"] = r0
        changed = [("NUGT", "DUST", "GDX"), ("ERX", "ERY", "XLE"), ("GUSH", "DRIP", "XOP"), ("JNUG", "JDST", "GDXJ")] + N3.SINGLE
        for p in changed:
            for fq in ("D", "W", "M"):
                out = N3.eval_pairs([p], fq)
                r, r0, _ = N3.summarize(out, f"{p[0]}/{p[1]}_{fq}")
                NV["D"] += 1
                res[f"{p[0]}/{p[1]}_{fq}"] = cmp_compact(N3.compact(r))
                ser[f"{p[0]}/{p[1]}_{fq}"] = r0
    finally:
        N3.lev_series = LEV_ORIG
        N3.pair_targets = PAIR_TARGETS_ORIG
    return res, ser


def orig_from_json(label: str) -> dict | None:
    if label in J3["part2_strategies"]:
        return cmp_compact(N3.compact(J3["part2_strategies"][label]))
    if label in J3["part2_per_pair"]:
        return cmp_compact(J3["part2_per_pair"][label])
    return None


def series_diff(a: pd.Series, b: pd.Series) -> dict:
    z = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    d = (z.b - z.a).abs()
    nz = d[d > 1e-10]
    return {"n_days_differ": int(len(nz)), "max_abs_daily_diff_pct": float(d.max() * 100) if len(d) else 0.0,
            "dates_differ_first10": [str(x.date()) for x in nz.index[:10]],
            "sum_diff_pct": float((z.b - z.a).sum() * 100)}


def n3v_rerun() -> dict:
    """Rerun the N3V engine (which reads the CURRENT leverage file at import) for every N3V number that involves a
    leverage-changed fund, and compare with N3V's saved JSON (produced with the older file)."""
    import N3V_verify as V  # noqa: E402
    out = {}
    VAL = V.VAL
    # (1) cross-check configs (b0)
    xc = {}
    for lab, pl, kd in (("core11_D", V.CORE, "D"), ("core11_W", V.CORE, "W"), ("core11_M", V.CORE, "M"),
                        ("index4_D", V.INDEX4, "D"), ("index4_M", V.INDEX4, "M"), ("other7_M", V.OTHER7, "M")):
        o = V.run_pairs(pl, kd)
        NV["D"] += 1
        v = o["net0"].loc[VAL[0]:VAL[1]]
        old = J3V["crosscheck_vs_N3_b0"][lab]
        xc[lab] = {"n3v_saved_val_mean_pct": old["mine_val_mean_pct"], "rerun_val_mean_pct": float(v.mean() * 25200),
                   "n3v_saved_val_sharpe": old["mine_val_sharpe"], "rerun_val_sharpe": float(v.mean() / v.std() * np.sqrt(252))}
    out["crosscheck_b0"] = xc
    # (2) headline mid-borrow numbers
    hd = {}
    for lab, pl, kd in (("core11_D", V.CORE, "D"), ("core11_M", V.CORE, "M"), ("other7_M", V.OTHER7, "M"),
                        ("other7_W", V.OTHER7, "W")):
        h, _ = V.headline(pl, kd, lab)
        NV["D"] += 6
        old = J3V["part2_headline"][lab]
        hd[lab] = {"n3v_saved_val_sharpe_mid": old["borrow_mid"]["validation_2017_2026"].get("sharpe"),
                   "rerun_val_sharpe_mid": h["borrow_mid"]["validation_2017_2026"].get("sharpe"),
                   "n3v_saved_be_borrow_val": old["breakeven_borrow_pct"]["validation_2017_2026"],
                   "rerun_be_borrow_val": h["breakeven_borrow_pct"]["validation_2017_2026"],
                   "n3v_saved_val_sharpe_b0": old["b0"]["validation_2017_2026"].get("sharpe"),
                   "rerun_val_sharpe_b0": h["b0"]["validation_2017_2026"].get("sharpe"),
                   "n3v_saved_fills": old.get("fills"), "rerun_fills": h.get("fills")}
    out["headline"] = hd
    # (3) per-pair (D, M) for the pairs whose leverage dating changed, plus a control
    pp = {}
    for p in [V.CORE[8], V.EXTRA3X[1], V.EXTRA3X[2], V.EXTRA3X[3], V.CORE[0]]:
        for kd in ("D", "M"):
            o = V.run_pairs([p], kd, bwhich=1)
            NV["D"] += 1
            v0, vm = o["net0"].loc[VAL[0]:VAL[1]], o["net"].loc[VAL[0]:VAL[1]]
            lab = f"{p[0]}/{p[1]}_{kd}"
            cum = (1 + o["net0"]).cumprod()
            new = {"val_mean_b0_pct": float(v0.mean() * 25200), "val_sharpe_b0": float(v0.mean() / v0.std() * np.sqrt(252)),
                   "val_sharpe_mid": float(vm.mean() / vm.std() * np.sqrt(252)), "be_borrow_val_pct": V.be_borrow(o, *VAL),
                   "max_dd_full_pct": float((cum / cum.cummax() - 1).min() * 100), "n_stopouts": o["n_ruin"],
                   "full_mean_b0_pct": float(o["net0"].mean() * 25200)}
            pp[lab] = {"n3v_saved": J3V["part2_per_pair"].get(lab), "rerun_current_file": new}
    out["per_pair"] = pp
    # (4) broader baskets (contain GUSH/DRIP, JNUG/JDST, ERX/ERY)
    bk = {}
    for lab, pl in (("core16_3x", V.CORE + V.EXTRA3X), ("all25", V.CORE + V.EXTRA3X + V.EXTRA2X)):
        for kd in ("D", "W", "M"):
            o = V.run_pairs(pl, kd, bwhich=1)
            NV["D"] += 1
            v0, vm = o["net0"].loc[VAL[0]:VAL[1]], o["net"].loc[VAL[0]:VAL[1]]
            old = J3V["part3_selection_survivorship"]["broader_actual_baskets"][f"{lab}_{kd}"]
            bk[f"{lab}_{kd}"] = {"n3v_saved_val_sharpe_b0": old["b0"]["validation_2017_2026"].get("sharpe"),
                                 "rerun_val_sharpe_b0": float(v0.mean() / v0.std() * np.sqrt(252)),
                                 "n3v_saved_val_sharpe_mid": old["mid"]["validation_2017_2026"].get("sharpe"),
                                 "rerun_val_sharpe_mid": float(vm.mean() / vm.std() * np.sqrt(252)),
                                 "n3v_saved_be_borrow_val": old["be_borrow_val_pct"], "rerun_be_borrow_val": V.be_borrow(o, *VAL),
                                 "n3v_saved_covid_b0_pct": old["covid_window_b0_pct"],
                                 "rerun_covid_b0_pct": float(((1 + o["net0"].loc["2020-02-15":"2020-04-30"]).prod() - 1) * 100),
                                 "n3v_saved_stopouts": old["n_stopouts"], "rerun_stopouts": o["n_ruin"]}
    out["broader_baskets"] = bk
    # (5) single-stock exploratory
    ss = {}
    for kd in ("D", "M"):
        o = V.run_pairs(V.SINGLE, kd, bwhich=1)
        NV["D"] += 1
        old = J3V["part5_single_stock_exploratory"][kd]
        ss[kd] = {"n3v_saved_mean_b0_pct": old["b0"]["mean_pct"], "rerun_mean_b0_pct": float(o["net0"].mean() * 25200),
                  "n3v_saved_be_borrow": old["be_borrow_pct"], "rerun_be_borrow": V.be_borrow(o),
                  "n3v_saved_sharpe_b0": old["b0"]["sharpe"],
                  "rerun_sharpe_b0": float(o["net0"].mean() / o["net0"].std() * np.sqrt(252))}
    out["single_stock"] = ss
    # (6) data-audit pair sums for the March-2020 funds
    au = V.data_audit()
    NV["D"] += 1
    ps = {}
    for k in ("NUGT/DUST", "GUSH/DRIP", "JNUG/JDST", "ERX/ERY"):
        old = J3V["part1_data_audit"]["pair_sum_per_unit_gross"][k]
        new = au["pair_sum_per_unit_gross"][k]
        ps[k] = {"n3v_saved_mean_pair_sum_pct_yr": old["mean_pair_sum_pct_yr"], "rerun_mean_pair_sum_pct_yr": new["mean_pair_sum_pct_yr"],
                 "n3v_saved_worst3": old["worst3"], "rerun_worst3": new["worst3"],
                 "n3v_saved_n_abs_gt_5pct": old["n_abs_gt_5pct"], "rerun_n_abs_gt_5pct": new["n_abs_gt_5pct"]}
    out["data_audit_pair_sums"] = ps
    # (7) the same N3V numbers with the issuer (official) dating for the 2020 Direxion funds
    lev_v_saved = V.lev_series
    V.lev_series = lev_official
    try:
        off = {}
        for p in [V.EXTRA3X[2], V.EXTRA3X[3], V.CORE[8]]:
            for kd in ("D", "M"):
                o = V.run_pairs([p], kd, bwhich=1)
                NV["D"] += 1
                v0, vm = o["net0"].loc[VAL[0]:VAL[1]], o["net"].loc[VAL[0]:VAL[1]]
                off[f"{p[0]}/{p[1]}_{kd}"] = {"val_mean_b0_pct": float(v0.mean() * 25200),
                                             "val_sharpe_b0": float(v0.mean() / v0.std() * np.sqrt(252)),
                                             "val_sharpe_mid": float(vm.mean() / vm.std() * np.sqrt(252)),
                                             "be_borrow_val_pct": V.be_borrow(o, *VAL), "n_stopouts": o["n_ruin"]}
        for lab, pl in (("core16_3x", V.CORE + V.EXTRA3X), ("all25", V.CORE + V.EXTRA3X + V.EXTRA2X)):
            for kd in ("D", "W", "M"):
                o = V.run_pairs(pl, kd, bwhich=1)
                NV["D"] += 1
                v0, vm = o["net0"].loc[VAL[0]:VAL[1]], o["net"].loc[VAL[0]:VAL[1]]
                off[f"{lab}_{kd}"] = {"val_sharpe_b0": float(v0.mean() / v0.std() * np.sqrt(252)),
                                      "val_sharpe_mid": float(vm.mean() / vm.std() * np.sqrt(252)),
                                      "be_borrow_val_pct": V.be_borrow(o, *VAL), "n_stopouts": o["n_ruin"],
                                      "covid_b0_pct": float(((1 + o["net0"].loc["2020-02-15":"2020-04-30"]).prod() - 1) * 100)}
        out["official_dating_rerun"] = off
    finally:
        V.lev_series = lev_v_saved
    return out


def partD() -> dict:
    out = {}
    o_res, o_ser = n3_engine(LEV_ORIG)
    log("D orig done")
    f_res, f_ser = n3_engine(lev_file)
    log("D file done")
    t_res, t_ser = n3_engine(lev_file, timing="next")
    log("D file+next-day-timing done")
    comp = {}
    for lab in o_res:
        comp[lab] = {"n3_saved_json": orig_from_json(lab), "rerun_orig_lev": o_res[lab], "rerun_file_lev": f_res[lab],
                     "rerun_file_lev_nextday_timing": t_res[lab],
                     "daily_diff_file_vs_orig": series_diff(o_ser[lab], f_ser[lab]),
                     "daily_diff_timing_vs_orig": series_diff(o_ser[lab], t_ser[lab])}
    out["n3_engine"] = comp
    # reproduction: rerun with N3's own leverage vs N3's saved JSON
    rep = {}
    for lab, v in comp.items():
        a, b = v["n3_saved_json"], v["rerun_orig_lev"]
        if a:
            rep[lab] = max(abs((a[k] or 0) - (b[k] or 0)) for k in ("sharpe_full_b0", "sharpe_val_b0", "mean_val_b0_pct",
                                                                     "sharpe_val_realistic"))
    out["n3_reproduction_max_abs_diff"] = {"max_over_labels": max(rep.values()) if rep else None, "by_label": rep}
    # materiality: largest change file vs orig on the key metrics
    mat = {}
    for lab, v in comp.items():
        a, b = v["rerun_orig_lev"], v["rerun_file_lev"]
        mat[lab] = {k: (None if a[k] is None or b[k] is None else round(b[k] - a[k], 4))
                    for k in ("sharpe_val_b0", "mean_val_b0_pct", "sharpe_val_realistic", "breakeven_borrow_val_pct", "max_dd_pct")}
    out["n3_change_file_minus_orig"] = mat
    out["n3v_engine"] = n3v_rerun()
    log("D N3V rerun done")
    save_part("partD", out)
    return out


# ============================================================================================ part E: assemble
SOURCES = {
    "sec_497_supplement_2020-03-27": "https://www.sec.gov/Archives/edgar/data/1424958/000119312520088772/d904715d497.htm "
                                     "('Effective after market close on March 31, 2020' for BRZU RUSL ERX ERY NUGT DUST JNUG JDST GUSH DRIP)",
    "direxion_press_release_2020-03-20": "https://www.direxion.com/uploads/Direxion-Changes-Objectives-Of-Ten-Leveraged-Funds-To-Address-"
                                         "Extreme-Market-Conditions.pdf (announced 300% -> 200%, originally effective May 19, 2020)",
    "direxion_press_release_2020-03-27": "https://www.direxion.com/uploads/Direxion-Expedites-the-Change-in-Investment-Objectives-and-"
                                         "Strategies-of-Ten-Daily-Leveraged-and-Daily-Inverse-Leveraged-Funds.pdf (accelerated to after the "
                                         "close of March 31, 2020; not fetched, cited via search result)",
    "benzinga_2020-03-31_underexposed": "https://www.benzinga.com/node/15705493 (search snippet: on March 31 several funds ran below full "
                                        "exposure at the open, e.g. NUGT 210%, JNUG 220%; page itself returned 403)"}


def g(d, *ks):
    for k in ks:
        d = d[k]
    return d


def partE() -> dict:
    A, B, C, D = (load_part(k) for k in ("partA", "partB", "partC", "partD"))
    nv = load_part("nv") or {}
    pb = lambda nm, src="proxy": g(B, nm, src, "pooled")  # noqa: E731
    head = {}
    for nm in ("orig_n3", "file", "file_ex_march2020_weeks"):
        p = pb(nm)
        head[f"pooled_proxy_{nm}"] = {
            "d2": {k: p["theory_d2_pct"][k] for k in ("slope", "slope_se", "intercept_pct", "r2", "n_fund_years")},
            "d2_plus_d3": {k: p["theory_d2d3_pct"][k] for k in ("slope", "intercept_pct", "r2")},
            "exact": {k: p["exact_pct"][k] for k in ("slope", "intercept_pct", "r2")},
            "free_cubic_coef": p["two_regressor_d2_plus_d3"], "largest_cubic": p["largest_cubic_terms"][:3],
            "n_fund_years_abs_cubic_gt_1pct": p["n_fund_years_cubic_gt_1pct"],
            "slope_split": g(B, nm, "proxy", "slope_split")}
        q = pb(nm, "pair")
        head[f"pooled_pair_{nm}"] = {"d2": {k: q["theory_d2_pct"][k] for k in ("slope", "intercept_pct", "r2", "n_fund_years")},
                                     "exact": {k: q["exact_pct"][k] for k in ("slope", "intercept_pct", "r2")}}
        head[f"by_category_proxy_{nm}"] = {c: {k: v[k] for k in ("n_fund_years", "slope_d2", "intercept_d2_pct", "r2_d2", "r2_d2d3",
                                                               "slope_exact", "r2_exact", "mean_fees_tracking_pct",
                                                               "max_abs_cubic_pct", "fund_year_max_abs_cubic")}
                                           for c, v in g(B, nm, "proxy", "by_category").items()}
    win = {}
    for nm in ("orig_n3", "file"):
        for f in ("GUSH", "DRIP", "NUGT", "DUST", "JNUG", "JDST", "ERX", "ERY"):
            for src in ("proxy", "pair"):
                w = C["specs"][nm][f"{f}_{src}"]
                win[f"{nm}|{f}|{src}"] = {wn: {k: w[wn][k] for k in ("realized", "d2", "d3", "exact", "resid_vs_d2", "resid_vs_d2d3",
                                                                      "resid_vs_exact", "cubic_helps", "n_exact_nan")}
                                          for wn in ("full_2020", "mar09_mar31", "2020_ex_mar09_31")}
    dat = {f: {k: A["direxion_2020"][f].get(k) for k in ("file_change", "n3_change", "bestfit_change_sse", "bestfit_change_sae",
                                                         "disputed_window", "disputed_ols_beta_no_const",
                                                         "disputed_median_ratio_absx_gt_2pct", "disputed_days_3x_fits_better",
                                                         "disputed_days_2x_fits_better", "disputed_fit", "disputed_fit_ex_first2days",
                                                         "disputed_cumulative_log_pct", "window_beta")}
           for f in DIREX_F}
    # extra checks computed from the cached N3-dating fund-year table (proxy source, n >= 200 days, as in N3's pooled fit)
    fy = pd.read_csv(CACHE / "theory_fund_years_orig_n3.csv")
    fy = fy[(fy["source"] == "proxy") & (fy["n"] >= 200)]
    gu = fy[fy["fund"] == "GUSH"]
    extra = {"gush_mean_fees_tracking_pct_n3_all_years": float(gu["fees_tracking_pct"].mean()),
             "gush_mean_fees_tracking_pct_ex_2020": float(gu.loc[gu["year"] != 2020, "fees_tracking_pct"].mean()),
             "gush_2020_n_exact_nan_days": int(gu.loc[gu["year"] == 2020, "n_exact_nan"].sum()),
             "proxy_rows_in_pooled_fit": int(len(fy)),
             "distinct_proxy_fund_years": int(fy.drop_duplicates(["fund", "year"]).shape[0]),
             "duplicated_fund_years": int(fy.duplicated(["fund", "year"]).sum())}
    strat = {lab: {k: v[k] for k in ("n3_saved_json", "rerun_orig_lev", "rerun_file_lev", "rerun_file_lev_nextday_timing")}
             | {"n_days_differ_file": v["daily_diff_file_vs_orig"]["n_days_differ"],
                "max_abs_daily_diff_file_pct": v["daily_diff_file_vs_orig"]["max_abs_daily_diff_pct"]}
             for lab, v in D["n3_engine"].items()}
    J = {"id": "N3A", "audits": ["N3_volatility_drag_harvest", "N3V_verify"],
         "script": "experiments/N3A_audit.py", "caches": "data/cache_N3A/",
         "n_variants_tried": int(sum(nv.values())), "n_variants_by_part": nv,
         "variant_note": "A: 3 datings x 8 funds + 10 single-stock date checks; B: 5 leverage specs; C: 3 specs (240 window "
                         "slices not counted); D: 171 N3-engine runs (57 configs x orig/file/file+timing) + 61 N3V-engine runs.",
         "leverage_sources": SOURCES,
         "reproduction": {"theory_csv": B["reproduction_vs_N3_csv"],
                          "n3_strategies_max_abs_diff": D["n3_reproduction_max_abs_diff"]["max_over_labels"]},
         "A_leverage_dating": {"direxion_2020": dat, "single_stock_2024": {t: {k: v[k] for k in ("n3_change", "file_change",
                                                                                                "n_days_differ", "days_differ",
                                                                                                "used_in_N3_pairs_or_fund_years")}
                                                                          for t, v in A["single_stock_2024"].items()},
                               "nugt_dust_2010_2012": A["nugt_dust_2010_2012"], "tslr_mstx": A["tslr_mstx"]},
         "B_theory_headline": head,
         "B_residual_lists_proxy": {nm: B[nm]["proxy"]["residuals"] for nm in ("orig_n3", "file", "file_ex_march2020_weeks")},
         "B_cubic_by_fund_year_proxy": {nm: B[nm]["proxy"]["cubic_by_fund_year"] for nm in ("orig_n3", "file", "file_ex_march2020_weeks")},
         "B_divergent_fund_days": {nm: B[nm]["divergent_fund_days_abs_Lx_ge_1"] for nm in ("orig_n3", "file")},
         "B_fund_years_changed_orig_to_file": B["fund_years_changed_orig_to_file"],
         "B_duplicated_rows_in_N3_panel": B["duplicated_proxy_fund_years_in_N3_panel"],
         "B_extra_checks": extra,
         "B_robustness": {nm: {"dedup": B[nm]["proxy"]["pooled_dedup_legs"], "abs_d2_le_50": B[nm]["proxy"]["pooled_abs_d2_le_50pct"],
                               "ex_direxion_2020": B[nm]["proxy"]["pooled_ex_direxion_2020"]}
                          for nm in ("orig_n3", "file", "file_ex_march2020_weeks")},
         "C_direxion_2020_windows": win, "C_pooled_cubic_effect": C["pooled_cubic_effect"],
         "C_daily_proxy_march": C.get("daily_proxy_march"),
         "D_n3_engine": strat, "D_n3_change_file_minus_orig": D["n3_change_file_minus_orig"],
         "D_n3v_engine": D["n3v_engine"],
         "conclusions": CONCLUSIONS, "verdicts": VERDICTS, "data_issues": DATA_ISSUES}
    core.save_json(rnd(J, 4), NAME)
    return J


CONCLUSIONS = [
    "Reproduction: rerunning N3's own theory code gives its CSV exactly (1663 rows, max difference 0). Rerunning its pair engine "
    "with its own leverage gives its saved strategy numbers exactly.",
    "Leverage dating: the 'known input error' is not an error in N3's official dating. The SEC 497 supplement dated 2020-03-27 "
    "makes 2x effective after the 2020-03-31 close for GUSH, DRIP, NUGT, DUST, JNUG, JDST, ERX and ERY, which is N3's 2020-04-01. "
    "The file's earlier dates (GUSH 03-09, DRIP 03-10, JNUG 03-17, NUGT/DUST/JDST 03-18) are the least-squares change points: "
    "in those windows the daily OLS beta is about 2 (1.89-2.36). But the leverage that matches each fund's cumulative return "
    "over the same window is 2.4-3.5x, and median daily ratios are 2.3-2.9. Neither constant 2x nor 3x tracks these closes.",
    "Fund-year fit, pooled proxy (638 fund-years): N3 dating slope 1.077 (se 0.006), intercept -1.32%/yr, R2 0.981. File dating "
    "slope 1.108 (se 0.010), intercept -0.96%/yr, R2 0.952. Without the 2020-03-09..03-31 weeks (any dating): slope 1.068 "
    "(se 0.004), intercept -1.36%/yr, R2 0.989. The exact drag gives 1.030/0.982 (N3), 1.076/0.972 (file), 1.039/0.990 (ex-March).",
    "By category (d2 slope / intercept / R2): index 1.084 / -0.78 / 0.989, rates 1.079 / -1.17 / 0.925, commodities "
    "0.944 / -2.54 / 0.912 and single-stock 1.115 / -3.24 / 0.993 do not change (the single-stock intercept moves to -3.23). Sector moves from 1.062 / -1.45 / 0.972 (N3) "
    "to 1.106 / -0.79 / 0.918 (file) and is 1.038 / -1.76 / 0.989 without the March weeks.",
    "Residuals: with the file's dating the six 2020 Direxion fund-years get worse, not better. Realized minus exact (proxy): "
    "GUSH -116.7% (N3 -90.9%), JNUG -66.0% (-16.8%), NUGT -54.1% (-8.7%), JDST -32.9% (-9.8%), DRIP -32.5% (+27.6%), "
    "DUST -16.2% (+0.9%). Almost all of it is in the March weeks. Outside them the six residuals are -6.7% to +0.2%.",
    "Cubic claim: 'the cubic term matters only in crash years, e.g. GUSH 2020' is an artifact. GUSH's -29.7% (and DRIP's +29.7%) "
    "comes from one day, 2020-03-09 (-40.1% / +40.1% that day alone), when XOP fell 36.9%: |L x| = 1.11 for a 3x fund, outside "
    "the radius of convergence of log(1+Lx). "
    "The exact term is undefined there (1+3x<0) and N3's code silently dropped it, which also corrupts GUSH 2020's exact drag "
    "(-77.0%) and fees+tracking (-90.9%). With the file's dating GUSH 2020's cubic is -6.7% against a -117% residual. "
    "Without the March weeks every one of the six funds has |cubic| < 1%. Adding the cubic term moves pooled R2 from 0.9891 "
    "to 0.9892, and its free coefficient is 0.60 (classical t 3.8, HC3 t 1.6) against the 1.0 that theory predicts.",
    "Slope above 1: without the March weeks, 1.068 = 1.027 (higher-order drag terms, exact on d2) x 1.039 (costs that scale "
    "with the drag, realized on exact). N3's 'because fund costs scale with sigma^2' explains a bit more than half of the excess.",
    "Pair shorts, N3 engine, file vs N3 leverage: every basket (core11, index4, other7 at D/W/M, lag-1, band) is identical, "
    "with 0 days different. The NUGT/DUST and ERX/ERY pairs are identical too. Only GUSH/DRIP daily (validation Sharpe 0.499 to 0.481, "
    "mean 4.97 to 4.67%/yr) and JNUG/JDST daily (0.698 to 0.676, 7.87 to 8.71%/yr) change, each on 2 days. single10 daily "
    "goes from 8.05 to 8.00 (break-even borrow 5.77 to 5.74%/yr). MSFU/MSFD monthly goes from 1.21 to 1.32. No stop-out count changes.",
    "N3V: rerunning its engine with the current file reproduces every saved number to rounding, so its older file already had "
    "these regimes (its NUGT/DUST 3x in 2010-11 is symmetric and has no effect). With the official dating, the changes are "
    "GUSH/DRIP daily 4.52 to 4.81%/yr, JNUG/JDST daily 8.55 to 7.70%/yr, 16-pair daily mid-borrow Sharpe -1.95 to -2.03 and "
    "25-pair -2.91 to -3.02. Weekly and monthly numbers do not change. No verdict changes.",
]

VERDICTS = {
    "one-loop drag check (fund-years)": ("descriptive", "Holds as a description once the March-2020 crash weeks are set aside: "
                                         "R2 0.989, slope 1.068. With the file's dating R2 is 0.952. The cubic sub-claim is an artifact."),
    "cubic (third-cumulant) term matters in crash years, e.g. GUSH 2020": ("artifact", "One divergent day (2020-03-09, |L x| = 1.11) "
                                                                           "plus a NaN that pandas dropped. With the file's dating "
                                                                           "GUSH 2020's cubic is -6.7% against a -117% residual. "
                                                                           "Without the March weeks the cubic adds 0.0001 to R2 "
                                                                           "(free coefficient 0.60, HC3 t 1.6)."),
    "core11 daily-reset pair short (fee/swap carry)": ("untradable", "Unchanged by leverage (identical series). The carry is real "
                                                       "(2.9%/yr, t 4.6) but equals break-even borrow; net Sharpe -2.2 (N3), -2.65 (N3V)."),
    "index4 daily-reset pair short (cheapest-borrow carry)": ("untradable", "Unchanged. Break-even borrow 2.2-2.3%/yr (validation, "
                                                              "2015-2026) vs 1-5% index borrow; net Sharpe -0.8 to -1.0 at 3%."),
    "core11 weekly-reset pair short": ("dead", "Unchanged. Net Sharpe about 0 at realistic borrow (-0.04 N3; -0.09 to -0.14 N3V); "
                                       "the gamma part is the known lag-1 reversal."),
    "core11 monthly-reset pair short": ("weak", "Unchanged. Net Sharpe 0.36 (N3) / 0.22-0.31 (N3V), t about 1.1-1.3, carried by "
                                        "the COVID window; STR and lag-1 reversal."),
    "index4 monthly-reset pair short": ("weak", "Unchanged. Net Sharpe 0.35 / 0.27, t below 1.5."),
    "other7 monthly-reset pair short (sector/rates/China)": ("weak", "Unchanged, including NUGT/DUST. Net Sharpe 0.34 (N3) / 0.15 "
                                                             "(N3V median reset), zero without COVID."),
    "single-stock LETF pairs (single10)": ("untradable", "Corrected dates move daily val Sharpe 8.05 to 8.00 and break-even borrow "
                                           "5.77 to 5.74%/yr, far below 10-50% borrow."),
    "underlying-only replication of the weekly pair gamma (10 underlyings)": ("known", "Not leverage-dependent. It is the lag-1 "
                                                                              "index reversal and needs same-close execution (N3V)."),
    "S&P 500 synthetic \u00b13x pair short, monthly reset, 1928-2026": ("descriptive", "Synthetic, no fund leverage involved."),
    "DIY 3x vs fund (long synthetic, short LETF)": ("descriptive", "Constant-leverage funds only; unaffected."),
    "baseline: short VIXY (variance risk premium) and option-index proxies": ("descriptive", "Baseline; unaffected."),
    "lower-order baseline: lag-1 reversal (rev1)": ("known", "Published lag-1 index reversal used as a baseline; unaffected."),
}

DATA_ISSUES = [
    "y3_leverage_history.csv dates the 2020 Direxion change earlier than the issuer did: GUSH 03-09, DRIP 03-10, JNUG 03-17, "
    "NUGT/DUST/JDST 03-18. The SEC 497 supplement says after the 2020-03-31 close. The file's dates track days of "
    "under-exposure (GUSH 2.2x on 03-09, when 3x would have meant -110%), not the official regime. "
    "Suggest a separate 'effective exposure' flag and treating 2020-03-09..03-31 as unreliable for these funds.",
    "N3 drag_rows: log1p(rf + L x) is NaN when 1 + L x <= 0 (GUSH 2020-03-09 at 3x) and pandas sum() silently skips it. "
    "GUSH 2020's exact drag (-77.0%) and fees+tracking (-90.9%) in N3's CSV and JSON are wrong. They also inflate GUSH's "
    "mean fees+tracking in N3's per-fund table: -9.76%/yr with 2020, -1.65%/yr without it (B_extra_checks).",
    "The loop expansion diverges when |L x| >= 1: GUSH and DRIP on 2020-03-09 under N3 (DRIP also under the file). Those days "
    "alone give +-40% cubic terms.",
    "TSLL and NVDL proxy fund-years (2023-2026) are counted twice in N3's pooled fit: 16 rows are 8 fund-years, so 638 rows "
    "hold 630 distinct fund-years. The slope is 1.0773 either way.",
    "N3's pair_targets uses L[t] for weights set at the close of t, not L[t+1]. This is harmless under the official dating, "
    "but under the file's asymmetric GUSH/DRIP dates it moves 2020-03-09's pair P&L by up to 18%.",
    "The largest residuals outside 2020 are TECL/TECS 2009 (+17.7% / -35.3% vs exact; likely a first-year proxy mismatch) "
    "and MSTU/MSTZ 2025-26 (-15% to -31%/yr). They are unrelated to leverage.",
    "TSLR and MSTX (mis-dated in N3's assumptions) are not in N3's panel; NVDU and CONL appear only in N3's change-date table.",
]


# ============================================================================================ main
def main(parts):
    if "A" in parts:
        partA()
        log("A done")
    ensure_bestfit()
    if "B" in parts:
        partB()
        log("B done")
    if "C" in parts:
        partC()
        log("C done")
    if "D" in parts:
        partD()
        log("D done")
    nv_prev = load_part("nv") or {}
    for k, v in NV.items():
        if v:
            nv_prev[k] = v
    save_part("nv", nv_prev)
    if "E" in parts:
        partE()
        log("E done: saved", RES / f"{NAME}.json")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    main(["A", "B", "C", "D", "E"] if arg == "all" else list(arg))
