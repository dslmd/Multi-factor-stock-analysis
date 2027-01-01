#!/usr/bin/env python3
"""E1  Tree-level propagator + RG-block propagator (industry level).

Diagram dictionary used here
  * tree-level propagator G_ij(1): lag-1 ridge regression of r_{t+1} on r_t (standardised), parts
    full / diag (self-propagator) / offdiag (cross lead-lag) / sym / anti (broken detailed balance)
  * principal-portfolio truncations: rank-k SVD of G ('lr{k}') and leading +/- i sigma pairs of the
    antisymmetric part ('ap{p}')
  * RG block-spin propagator: Ward clustering (past-only correlation) into K blocks, K x K propagator on
    block returns ('blk{K}'); 'iruv{K}' = block + shrunken fine-scale offdiag correction fitted on the
    block model's residuals; 'pir{K}'/'puv{K}' = IR projection Pi G Pi of the same full G and its UV rest.

Protocol: hyper-parameters (window, ridge lam, lam_uv) are chosen per variant family on the design period
(<= 1989) using an engine run on data TRUNCATED at 1989-12-31 (selection never sees later data);
criterion = design Sharpe of the rank long-short portfolio (daily: skip=1).  Then the selected configs are
run on the full sample and reported for 1990-2026 (validation) and 2015-2026 (recent).

Stages (default: all, in order):  design_m design_w design_d val_m val_w val_d robust placebo stability
        sbm_diag report
Usage: python3 experiments/E1_tree_propagator.py [stage ...]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import math
import pickle
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

import core  # noqa: E402
from E1_engine import BASIC, all_variant_names, run_engine  # noqa: E402

warnings.filterwarnings("ignore")

CACHE = ROOT / "data" / "cache_E1"          # data/ is git-ignored
CACHE.mkdir(parents=True, exist_ok=True)
LAMS = [0.1, 1.0, 10.0, 100.0]
KS = (4, 8, 16)
LRK = (1, 3, 5, 10)
APP = (1, 3, 5)
LUV = (10, 100)
DESIGN_END = "1989-12-31"
PERIODS = {"val": ("1990-01-01", "2026-12-31"), "recent": ("2015-01-01", "2026-12-31")}
FREQ = {
    "d": dict(windows=[252, 504, 1260, 2520], refit=21, design_start="1937-01-01"),
    "w": dict(windows=[104, 260, 520], refit=4, design_start="1937-01-01"),
    "m": dict(windows=[60, 120, 240], refit=1, design_start="1947-01-01"),
}
FAC_ALL = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]


def log(*a):
    print(*a, flush=True)


def cache_save(obj, name):
    with open(CACHE / f"{name}.pkl", "wb") as fh:
        pickle.dump(obj, fh)


def cache_load(name):
    p = CACHE / f"{name}.pkl"
    if not p.exists():
        return None
    with open(p, "rb") as fh:
        return pickle.load(fh)


# ----------------------------------------------------------------------------- data
def load_universe(univ: str, freq: str) -> pd.DataFrame:
    if univ == "ind49":
        return core.industries(49, "vw", freq)
    name = {"ind30": "ind30_vw_d", "ind12": "ind12_vw_d", "sbm25": "sbm25_vw_d", "sbm100": "sbm100_vw_d"}[univ]
    Rd = core.load(name)
    if freq == "m":
        Rm = core.compound(Rd, "ME")
        rf = core.factors("m")["RF"]
        rf.index = pd.DatetimeIndex(rf.index)
        Rm.index = pd.DatetimeIndex(Rm.index).as_unit(rf.index.unit)
        return Rm.sub(rf.reindex(Rm.index), axis=0)
    rf = core.factors("d")["RF"].reindex(Rd.index)
    Rd = Rd.sub(rf, axis=0)
    return core.compound(Rd, "W-FRI") if freq == "w" else Rd


def skip_first_day_target(univ: str, freq: str, index: pd.DatetimeIndex, nskip: int = 1) -> pd.DataFrame:
    """Period returns that EXCLUDE the first trading day of each week/month (1-day implementation lag
    for weekly/monthly strategies: signal at period end t, trade at close of first day of t+1)."""
    if univ == "ind49":
        Rd = core.industries(49, "vw", "d")
    else:
        Rd = core.load({"ind30": "ind30_vw_d", "ind12": "ind12_vw_d", "sbm25": "sbm25_vw_d",
                        "sbm100": "sbm100_vw_d"}[univ])
        Rd = Rd.sub(core.factors("d")["RF"].reindex(Rd.index), axis=0)
    rule = "W-FRI" if freq == "w" else "ME"
    per = Rd.index.to_period("W-FRI" if freq == "w" else "M")
    first = (pd.Series(np.ones(len(per)), index=per).groupby(level=0).cumcount() < nskip).values
    Rd2 = Rd.copy()
    Rd2.loc[first] = Rd2.loc[first].where(Rd2.loc[first].isna(), 0.0)
    out = core.compound(Rd2, rule)
    out.index = pd.DatetimeIndex(out.index).as_unit(index.unit)
    return out.reindex(index)


def family(v: str) -> str:
    return v.split("_")[0] if v.startswith("iruv") else v


def k_of(fam: str):
    for pre in ("blk", "pir", "puv", "iruv"):
        if fam.startswith(pre):
            return int(fam[len(pre):].split("_")[0])
    return None


def sharpe(x: pd.Series, ppy: int) -> float:
    x = x.dropna()
    return float(x.mean() / x.std() * np.sqrt(ppy)) if len(x) > 10 and x.std() > 0 else np.nan


def skips_for(freq: str, lag: int):
    if freq != "d":
        return (0,)
    return (0, 1) if lag == 1 else (1,)


def perf_to(pr: pd.Series, freq: str, to: pd.Series, idx: pd.DatetimeIndex) -> dict:
    """core.perf with turnover/break-even computed from a precomputed turnover series (same logic)."""
    pr = pr.dropna()
    if len(pr) < 24:
        return {"n": int(len(pr))}
    out = core.perf(pr, freq)
    pos = idx.get_indexer([pr.index.min()])
    first_form = idx[max(pos[0] - 1, 0)] if pos[0] >= 0 else pr.index.min()
    t = to.loc[first_form:pr.index.max()]
    out["turnover_per_period"] = float(t.mean())
    out["breakeven_bps"] = float(pr.mean() / t.mean() * 1e4) if t.mean() > 0 else np.nan
    return out


def incr_alpha(y: pd.Series, base: dict, freq: str, a: str, b: str) -> dict:
    """Alpha of y over baseline strategy returns + FF5 + UMD + STR (NW t)."""
    F = core.factors(freq)
    parts = [y.rename("y")] + [s.rename(k) for k, s in base.items()] + [F]
    df = pd.concat(parts, axis=1, join="inner").loc[a:b]
    df = df.dropna(subset=["y"] + list(base) + ["MKT", "SMB", "HML"])
    cols = ["MKT", "SMB", "HML", "UMD", "STR"]
    if len(df) and df[["RMW", "CMA"]].notna().mean().min() > 0.95:
        cols = FAC_ALL
    df = df.dropna(subset=cols)
    if len(df) < 36:
        return {"n": int(len(df))}
    X = sm.add_constant(df[list(base) + cols])
    lags = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    m = sm.OLS(df["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    ppy = core.PPY[freq]
    resid_sr = float(m.params["const"] / np.std(m.resid) * np.sqrt(ppy))
    return {"alpha_ann": float(m.params["const"] * ppy), "alpha_t": float(m.tvalues["const"]),
            "betas": {k: round(float(m.params[k]), 3) for k in base},
            "beta_t": {k: round(float(m.tvalues[k]), 2) for k in base},
            "info_ratio": resid_sr, "r2": float(m.rsquared), "n": int(len(df))}


# ----------------------------------------------------------------------------- stage: design grid
def stage_design(freq: str):
    cfg = FREQ[freq]
    ppy = core.PPY[freq]
    R = load_universe("ind49", freq).loc[:DESIGN_END]       # selection never sees post-1989 data
    rows = []
    t_all = time.time()
    for window in cfg["windows"]:
        for lag in ((1, 2) if freq == "d" else (1,)):
            want = all_variant_names(KS, LRK, APP, LUV) if lag == 1 else list(BASIC)
            t0 = time.time()
            outs = run_engine(R, window, cfg["refit"], LAMS, lag=lag, want=want, Ks=KS, ks=LRK,
                              pairs=APP, lam_uvs=LUV)          # one pass, all ridge penalties
            sel_sk = 1 if freq == "d" else 0
            for (lam, v) in list(outs.keys()):
                F = outs.pop((lam, v))
                S = pd.DataFrame(F, index=R.index, columns=R.columns)
                W = core.cs_rank_weights(S)
                name = v if lag == 1 else f"{v}_L2"
                row = {"variant": name, "family": family(name), "window": window, "lam": lam, "lag": lag,
                       "lam_uv": int(v.split("_")[1]) if v.startswith("iruv") else None}
                for sk in skips_for(freq, lag):
                    pr = core.portfolio_returns(W, R, skip=sk).loc[cfg["design_start"]:DESIGN_END]
                    row[f"sr{sk}"] = sharpe(pr, ppy)
                row["r2"] = core.oos_r2(S.loc[cfg["design_start"]:], R, skip=sel_sk)
                row["sel"] = row[f"sr{sel_sk}"]
                rows.append(row)
                del F, S, W
            del outs
            log(f"[design {freq}] window={window} lag={lag}: {time.time() - t0:.1f}s")
    df = pd.DataFrame(rows)
    cache_save(df, f"design_{freq}")
    log(f"[design {freq}] {len(df)} variants evaluated in {time.time() - t_all:.0f}s")
    sel = select(df)
    for fam in ["full", "diag", "offdiag", "sym", "anti", "blk4", "blk8", "blk16", "lr3", "ap1"]:
        if fam in sel:
            s = sel[fam]
            log(f"   {fam:8s} window={s['window']:5d} lam={s['lam']:6.1f} design SR={s['design_sr']:.2f} R2={s['design_r2']:.5f}")
    return df


def select(df: pd.DataFrame, crit: str = "sel") -> dict:
    sel = {}
    for fam, g in df.groupby("family"):
        g = g.dropna(subset=[crit])
        if not len(g):
            continue
        b = g.loc[g[crit].idxmax()]
        sel[fam] = {"variant": b["variant"], "window": int(b["window"]), "lam": float(b["lam"]), "lag": int(b["lag"]),
                    "lam_uv": (None if pd.isna(b["lam_uv"]) else int(b["lam_uv"])),
                    "design_sr": float(b["sel"]), "design_r2": float(b["r2"])}
    return sel


def best_of(sel: dict, fams: list) -> str:
    fams = [f for f in fams if f in sel]
    return max(fams, key=lambda f: sel[f]["design_sr"])


# ----------------------------------------------------------------------------- stage: validation of selected configs
def eval_selected(univ: str, freq: str, sel: dict, fams=None, extra_target=None, keep_signals=(), add_mom1=False):
    R = load_universe(univ, freq)
    n = R.shape[1]
    cfg = FREQ[freq]
    groups = {}
    for fam, s in sel.items():
        if fams is not None and fam not in fams:
            continue
        K = k_of(fam)
        if K is not None and K >= n:
            continue
        bv = s["variant"].replace("_L2", "")
        groups.setdefault((s["window"], s["lam"], s["lag"]), []).append((fam, bv))
    res, series, signals = {}, {}, {}
    if add_mom1:
        # zeroth-order propagator G = identity: rank on the current period's return (1-period momentum)
        S = R.copy()
        W = core.cs_rank_weights(S)
        Wr = W.reindex(R.index)
        to = core.turnover(Wr, R)
        to = to[Wr.notna().any(axis=1)]
        entry = {"config": {"variant": "mom1 (G = identity)"}, "skips": {}}
        for sk in skips_for(freq, 1):
            pr = core.portfolio_returns(W, R, skip=sk)
            d = {"full": perf_to(pr, freq, to, R.index),
                 "design": perf_to(pr.loc[cfg["design_start"]:DESIGN_END], freq, to, R.index)}
            for p_, (a, b) in PERIODS.items():
                d[p_] = perf_to(pr.loc[a:b], freq, to, R.index)
            d["sub"] = {f"{a[:4]}-{b[:4]}": perf_to(pr.loc[a:b], freq, to, R.index)
                        for a, b in core.SUBPERIODS if len(pr.loc[a:b]) > 50}
            entry["skips"][f"skip{sk}"] = d
            series[("mom1", sk)] = pr
        if extra_target is not None:
            pr1d = core.portfolio_returns(W, extra_target)
            entry["skip1d"] = {"full": perf_to(pr1d, freq, to, R.index)}
            for p_, (a, b) in PERIODS.items():
                entry["skip1d"][p_] = perf_to(pr1d.loc[a:b], freq, to, R.index)
        res["mom1"] = entry
    for (window, lam, lag), lst in groups.items():
        t0 = time.time()
        outs = run_engine(R, window, cfg["refit"], lam, lag=lag, want=sorted({b for _, b in lst}), Ks=KS,
                          ks=LRK, pairs=APP, lam_uvs=LUV)
        for fam, bv in lst:
            S = pd.DataFrame(outs[bv], index=R.index, columns=R.columns)
            W = core.cs_rank_weights(S)
            Wr = W.reindex(R.index)
            to = core.turnover(Wr, R)
            to = to[Wr.notna().any(axis=1)]
            entry = {"config": sel[fam], "skips": {}}
            for sk in skips_for(freq, lag):
                pr = core.portfolio_returns(W, R, skip=sk)
                d = {"full": perf_to(pr, freq, to, R.index),
                     "design": perf_to(pr.loc[cfg["design_start"]:DESIGN_END], freq, to, R.index)}
                for p, (a, b) in PERIODS.items():
                    d[p] = perf_to(pr.loc[a:b], freq, to, R.index)
                d["sub"] = {f"{a[:4]}-{b[:4]}": perf_to(pr.loc[a:b], freq, to, R.index)
                            for a, b in core.SUBPERIODS if len(pr.loc[a:b]) > 50}
                d["oos_r2"] = {p: core.oos_r2(S.loc[a:b], R, skip=sk) for p, (a, b) in PERIODS.items()}
                entry["skips"][f"skip{sk}"] = d
                series[(fam, sk)] = pr
            if extra_target is not None:
                pr1d = core.portfolio_returns(W, extra_target)
                entry["skip1d"] = {"full": perf_to(pr1d, freq, to, R.index)}
                for p, (a, b) in PERIODS.items():
                    entry["skip1d"][p] = perf_to(pr1d.loc[a:b], freq, to, R.index)
                series[(fam, "1d")] = pr1d
            if fam in keep_signals:
                signals[fam] = S
            res[fam] = entry
        del outs
        log(f"[val {univ} {freq}] window={window} lam={lam} lag={lag} ({len(lst)} variants): {time.time() - t0:.1f}s")
    return res, series, signals


def incr_tests(sel: dict, series: dict, freq: str, n_assets: int):
    sk = 1 if freq == "d" else 0
    Kfams = [f"blk{K}" for K in KS if K < n_assets]
    Kb = k_of(best_of(sel, Kfams))
    kb = best_of(sel, [f"lr{k}" for k in LRK])
    pb = best_of(sel, [f"ap{p}" for p in APP])
    tests = [("anti", ["sym"]), ("sym", ["anti"]), ("offdiag", ["diag"]), ("full", ["diag"]),
             (f"blk{Kb}", ["full"]), ("full", [f"blk{Kb}"]), (f"iruv{Kb}", [f"blk{Kb}"]),
             (f"pir{Kb}", ["full"]), (f"puv{Kb}", [f"pir{Kb}"]), (kb, ["full"]), (pb, ["full"]), (pb, ["anti"])]
    tests += [("full", ["mom1"]), ("offdiag", ["mom1"]), ("sym", ["mom1"]), ("anti", ["mom1"]),
              (f"blk{Kb}", ["mom1"]), ("full", ["mom1", "diag"]), ("mom1", ["full"])]
    if freq == "d":
        tests += [("anti_L2", ["sym_L2"]), ("offdiag_L2", ["diag_L2"])]
    out = []
    for tgt, bases in tests:
        if (tgt, sk) not in series or any((b, sk) not in series for b in bases):
            continue
        y = series[(tgt, sk)]
        base = {b: series[(b, sk)] for b in bases}
        rec = {"target": tgt, "baseline": bases, "skip": sk}
        rec["full"] = incr_alpha(y, base, freq, "1900-01-01", "2026-12-31")
        for p, (a, b) in PERIODS.items():
            rec[p] = incr_alpha(y, base, freq, a, b)
        out.append(rec)
    return out, {"K_best": Kb, "lr_best": kb, "ap_best": pb}


def stage_val(freq: str):
    df = cache_load(f"design_{freq}")
    if df is None:
        df = stage_design(freq)
    sel = select(df)
    sel_r2 = select(df, "r2")
    extra = None
    if freq in ("w", "m"):
        R = load_universe("ind49", freq)
        extra = skip_first_day_target("ind49", freq, R.index)
    res, series, _ = eval_selected("ind49", freq, sel, extra_target=extra, add_mom1=True)
    incr, bests = incr_tests(sel, series, freq, 49)
    # selection-criterion robustness: configs chosen by design-period OOS R2 instead of Sharpe (basic parts + blocks)
    fams_r2 = [f for f in list(BASIC) + [f"{b}_L2" for b in BASIC] + [f"blk{K}" for K in KS] if f in sel_r2]
    res_r2, _, _ = eval_selected("ind49", freq, {f: sel_r2[f] for f in fams_r2})
    cache_save({"sel": sel, "sel_r2": sel_r2, "res": res, "incr": incr, "bests": bests, "res_r2": res_r2}, f"val_{freq}")
    skr = "skip1" if freq == "d" else "skip0"
    log("  R2-selected: " + ", ".join(f"{f}({res_r2[f]['config']['window']},{res_r2[f]['config']['lam']:g}) val SR "
                                      f"{(res_r2[f]['skips'].get(skr) or res_r2[f]['skips']['skip1'])['val']['sharpe']:.2f}"
                                      for f in res_r2))
    cache_save(series, f"series_{freq}")
    # concise print
    sk = "skip1" if freq == "d" else "skip0"
    log(f"== {freq}: family | win lam | design SR | val SR t alpha_t | recent SR | TO BE")
    for fam in sorted(res, key=lambda f: (len(f), f)):
        e = res[fam]["skips"].get(sk) or res[fam]["skips"].get("skip1")
        v, r = e["val"], e["recent"]
        c = res[fam]["config"]
        if fam == "mom1":
            c = {"window": 0, "lam": 0.0, "design_sr": e["design"]["sharpe"]}
        s0 = ""
        if freq == "d" and "skip0" in res[fam]["skips"]:
            s0 = f" | skip0 val SR {res[fam]['skips']['skip0']['val']['sharpe']:.2f}"
        log(f"  {fam:11s} {c['window']:5d} {c['lam']:6.1f} | {c['design_sr']:5.2f} | {v['sharpe']:5.2f} {v['t_nw']:5.2f} "
            f"{v['ff']['alpha_t']:5.2f} | {r['sharpe']:5.2f} | {v['turnover_per_period']:.2f} {v['breakeven_bps']:6.1f}{s0}")
    for rec in incr:
        log(f"  INCR {rec['target']:9s} | {'+'.join(rec['baseline']):10s}: val a_t={rec['val'].get('alpha_t', np.nan):5.2f} "
            f"IR={rec['val'].get('info_ratio', np.nan):5.2f}  recent a_t={rec['recent'].get('alpha_t', np.nan):5.2f}")
    return res


# ----------------------------------------------------------------------------- stage: robustness universes
def stage_robust():
    vm = cache_load("val_m")
    sel = vm["sel"]
    out = {}
    for univ in ("ind30", "ind12", "sbm25", "sbm100"):
        R = load_universe(univ, "m")
        n = R.shape[1]
        extra = skip_first_day_target(univ, "m", R.index)
        res, series, _ = eval_selected(univ, "m", sel, extra_target=extra, add_mom1=True)
        incr, bests = incr_tests(sel, series, "m", n)
        out[univ] = {"res": res, "incr": incr, "bests": bests, "n_assets": n}
        log(f"== robust {univ} (n={n}): family | val SR alpha_t | recent SR")
        for fam in ["mom1", "full", "diag", "offdiag", "sym", "anti", bests["lr_best"], bests["ap_best"],
                    f"blk{bests['K_best']}", f"iruv{bests['K_best']}"]:
            if fam in res:
                e = res[fam]["skips"]["skip0"]
                e1 = res[fam]["skip1d"]
                log(f"  {fam:9s} {e['val']['sharpe']:5.2f} {e['val']['ff']['alpha_t']:5.2f} | {e['recent']['sharpe']:5.2f}"
                    f" || skip1d val SR {e1['val']['sharpe']:5.2f} a_t {e1['val']['ff']['alpha_t']:5.2f} recent {e1['recent']['sharpe']:5.2f}")
        for rec in incr:
            log(f"  INCR {rec['target']:9s} | {'+'.join(rec['baseline']):9s}: val a_t={rec['val'].get('alpha_t', np.nan):5.2f}"
                f" recent a_t={rec['recent'].get('alpha_t', np.nan):5.2f}")
    cache_save(out, "robust")


# ----------------------------------------------------------------------------- stage: placebo / controls
def _permute_rows(F: np.ndarray, rng) -> np.ndarray:
    out = np.full_like(F, np.nan)
    for t in range(F.shape[0]):
        fin = np.isfinite(F[t])
        if fin.sum() > 1:
            out[t, fin] = rng.permutation(F[t, fin])
    return out


def stage_placebo():
    vm = cache_load("val_m")
    s = vm["sel"]["full"]
    R = load_universe("ind49", "m")
    ppy = 12
    a, b = PERIODS["val"]
    S = pd.DataFrame(run_engine(R, s["window"], 1, s["lam"], want=["full"])["full"], index=R.index, columns=R.columns)
    mask = S.notna()
    base_pr = core.portfolio_returns(core.cs_rank_weights(S), R)
    rng = np.random.default_rng(12345)
    rand_sr, perm_sr = [], []
    for _ in range(100):
        Z = pd.DataFrame(rng.standard_normal(S.shape), index=S.index, columns=S.columns).where(mask)
        rand_sr.append(sharpe(core.portfolio_returns(core.cs_rank_weights(Z), R).loc[a:b], ppy))
        P = pd.DataFrame(_permute_rows(S.values.astype(float), rng), index=S.index, columns=S.columns)
        perm_sr.append(sharpe(core.portfolio_returns(core.cs_rank_weights(P), R).loc[a:b], ppy))
    # lagged information: forecast made with data up to t-1 only (signal shifted one month)
    lag_pr = core.portfolio_returns(core.cs_rank_weights(S.shift(1)), R)
    # look-ahead positive control: G estimated in-sample on 1947-2026 (uses future data!)
    Rs = R.loc["1947":]
    X = Rs.values[:-1]
    Y = Rs.values[1:]
    ok = np.isfinite(X).mean(0) > 0.9
    mu, sd = np.nanmean(X[:, ok], 0), np.nanstd(X[:, ok], 0)
    Zx = np.nan_to_num((X[:, ok] - mu) / sd)
    Zy = np.nan_to_num((Y[:, ok] - np.nanmean(Y[:, ok], 0)) / np.nanstd(Y[:, ok], 0))
    XtX = Zx.T @ Zx / len(Zx)
    G = np.linalg.solve(XtX + s["lam"] * np.trace(XtX) / ok.sum() * np.eye(ok.sum()), Zx.T @ Zy / len(Zx)).T
    Fis = np.full(Rs.shape, np.nan)
    Fis[:, ok] = (np.nan_to_num((Rs.values[:, ok] - mu) / sd) @ G.T) * sd
    Fis[~np.isfinite(Rs.values)] = np.nan
    is_pr = core.portfolio_returns(core.cs_rank_weights(pd.DataFrame(Fis, index=Rs.index, columns=R.columns)), Rs)
    # daily: random signal through the skip=1 pipeline
    vd = cache_load("val_d")
    d_rand = []
    if vd is not None:
        Rd = load_universe("ind49", "d")
        maskd = Rd.notna()
        for _ in range(10):
            Z = pd.DataFrame(rng.standard_normal(Rd.shape).astype(np.float32), index=Rd.index, columns=Rd.columns).where(maskd)
            d_rand.append(sharpe(core.portfolio_returns(core.cs_rank_weights(Z), Rd, skip=1).loc[a:b], 252))
    out = {"monthly_full_config": s,
           "baseline_val_sr": sharpe(base_pr.loc[a:b], ppy), "baseline_recent_sr": sharpe(base_pr.loc["2015":], ppy),
           "random_signal_val_sr": {"mean": float(np.mean(rand_sr)), "sd": float(np.std(rand_sr)),
                                    "p95": float(np.percentile(rand_sr, 95)), "n": len(rand_sr)},
           "permuted_forecast_val_sr": {"mean": float(np.mean(perm_sr)), "sd": float(np.std(perm_sr)),
                                        "p95": float(np.percentile(perm_sr, 95)), "n": len(perm_sr),
                                        "frac_above_actual": float(np.mean(np.array(perm_sr) >= sharpe(base_pr.loc[a:b], ppy)))},
           "signal_lagged_1m_val_sr": sharpe(lag_pr.loc[a:b], ppy), "signal_lagged_1m_recent_sr": sharpe(lag_pr.loc["2015":], ppy),
           "insample_G_lookahead_val_sr": sharpe(is_pr.loc[a:b], ppy),
           "insample_G_lookahead_recent_sr": sharpe(is_pr.loc["2015":], ppy),
           "daily_random_skip1_val_sr": ({"mean": float(np.mean(d_rand)), "sd": float(np.std(d_rand)), "n": len(d_rand)}
                                         if d_rand else None)}
    cache_save(out, "placebo")
    log("[placebo]", {k: (v if not isinstance(v, dict) else {kk: (round(vv, 3) if isinstance(vv, float) else vv)
                                                             for kk, vv in v.items()}) for k, v in out.items()})


# ----------------------------------------------------------------------------- stage: RG stability diagnostics
def _embed(G, ok, N):
    M = np.full((N, N), np.nan)
    idx = np.where(ok)[0]
    M[np.ix_(idx, idx)] = G
    return M


def _corr_masked(A, B, mask):
    m = mask & np.isfinite(A) & np.isfinite(B)
    a, b = A[m], B[m]
    if len(a) < 10 or a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def stability(freq: str, sel: dict, rng):
    s = sel["full"]
    R = load_universe("ind49", freq)
    N = R.shape[1]
    refit = FREQ[freq]["refit"]
    want = ["full"] + [f"pir{K}" for K in KS]
    _, Gs = run_engine(R, s["window"], refit, s["lam"], want=want, Ks=KS, keep_G=True)
    # (1) IR share of propagator 'energy' vs random partitions with identical block sizes
    share = {K: [] for K in KS}
    share_rand = {K: [] for K in KS}
    step = max(1, len(Gs) // 60)
    for (i, ok, G, labs) in Gs[::step]:
        n = ok.sum()
        Go = G - np.diag(np.diag(G))
        e = np.sum(Go ** 2)
        for K in KS:
            if K not in labs:
                continue
            lab = labs[K]
            for perm in [False] + [True] * 20:
                lb = rng.permutation(lab) if perm else lab
                P = np.zeros((n, lb.max() + 1))
                P[np.arange(n), lb] = 1
                Pi = (P / P.sum(0)) @ P.T
                GIR = Pi @ Go @ Pi
                val = float(np.sum(GIR ** 2) / e)
                if perm:
                    share_rand[K].append(val)
                else:
                    share[K].append(val)
    # (2) cross-window stability: corr of entries between G estimated on non-overlapping windows
    off = s["window"] // refit
    offmask = ~np.eye(N, dtype=bool)
    st = {k: [] for k in ["full_off", "diag", "sym_off", "anti_off"] + [f"pir{K}" for K in KS] + [f"puv{K}" for K in KS]}
    for k in range(0, len(Gs) - off, max(1, off // 4)):
        i1, ok1, G1, l1 = Gs[k]
        i2, ok2, G2, l2 = Gs[k + off]
        A1, A2 = _embed(G1, ok1, N), _embed(G2, ok2, N)
        st["full_off"].append(_corr_masked(A1, A2, offmask))
        st["diag"].append(_corr_masked(A1, A2, np.eye(N, dtype=bool)))
        st["sym_off"].append(_corr_masked(0.5 * (A1 + A1.T), 0.5 * (A2 + A2.T), offmask))
        st["anti_off"].append(_corr_masked(0.5 * (A1 - A1.T), 0.5 * (A2 - A2.T), offmask))
        for K in KS:
            if K not in l1 or K not in l2:
                continue
            mats = []
            for (G, ok, lab) in ((G1, ok1, l1[K]), (G2, ok2, l2[K])):
                n = ok.sum()
                P = np.zeros((n, lab.max() + 1))
                P[np.arange(n), lab] = 1
                Pi = (P / P.sum(0)) @ P.T
                GIR = Pi @ G @ Pi
                mats.append((_embed(GIR, ok, N), _embed(G - GIR, ok, N)))
            st[f"pir{K}"].append(_corr_masked(mats[0][0], mats[1][0], offmask))
            st[f"puv{K}"].append(_corr_masked(mats[0][1], mats[1][1], offmask))
    return {"config": s,
            "ir_energy_share": {str(K): {"actual": float(np.mean(share[K])), "random_partition": float(np.mean(share_rand[K]))}
                                for K in KS if share[K]},
            "cross_window_corr": {k: {"mean": float(np.nanmean(v)), "n": int(np.isfinite(v).sum())}
                                  for k, v in st.items() if len(v)}}


def stage_stability():
    rng = np.random.default_rng(7)
    out = {}
    for freq in ("m", "w", "d"):
        v = cache_load(f"val_{freq}")
        if v is None:
            continue
        t0 = time.time()
        out[freq] = stability(freq, v["sel"], rng)
        log(f"[stability {freq}] {time.time() - t0:.0f}s", out[freq]["ir_energy_share"],
            {k: round(x["mean"], 3) for k, x in out[freq]["cross_window_corr"].items()})
    cache_save(out, "stability")



# ----------------------------------------------------------------------------- stage: size-BM diagnostics
def stage_sbm_diag():
    """Is the size-BM propagator alpha just factor momentum?  (i) regress on FF5+UMD+STR + 1-month factor
    time-series momentum returns sign(f_t) f_{t+1}; (ii) average standardized G by size / BM quintile."""
    sel = cache_load("val_m")["sel"]
    s = sel["full"]
    F = core.factors("m")
    fm = {}
    for k in ["MKT", "SMB", "HML", "RMW", "CMA", "UMD"]:
        fm[f"FM_{k}"] = np.sign(F[k].shift(1)) * F[k]          # realised at t+1, labelled t+1
    FM = pd.DataFrame(fm)
    FM["FM_avg"] = FM.mean(axis=1, skipna=True)
    out = {}
    for univ in ("sbm25", "sbm100", "ind49"):
        R = load_universe(univ, "m")
        o, Gs = run_engine(R, s["window"], 1, s["lam"], want=["full"], keep_G=True)
        S = pd.DataFrame(o["full"], index=R.index, columns=R.columns)
        pr = core.portfolio_returns(core.cs_rank_weights(S), R)
        rec = {"sr_2015_2025": sharpe(pr.loc["2015":"2025"], 12), "sr_2015_2026": sharpe(pr.loc["2015":], 12),
               "sr_1990_2026": sharpe(pr.loc["1990":], 12), "mean_2026_pct_per_month": float(pr.loc["2026"].mean() * 100)}
        tgt5 = skip_first_day_target(univ, "m", R.index, nskip=5)
        W = core.cs_rank_weights(S)
        pr5 = core.portfolio_returns(W, tgt5)
        Wo = core.cs_rank_weights(pd.DataFrame(run_engine(R, sel["offdiag"]["window"], 1, sel["offdiag"]["lam"],
                                                          want=["offdiag"])["offdiag"], index=R.index, columns=R.columns))
        pr5o = core.portfolio_returns(Wo, tgt5)
        Wsy = core.cs_rank_weights(pd.DataFrame(run_engine(R, sel["sym"]["window"], 1, sel["sym"]["lam"],
                                                           want=["sym"])["sym"], index=R.index, columns=R.columns))
        pr5s = core.portfolio_returns(Wsy, tgt5)
        rec["skip5d"] = {"full": {p_: perf_to(pr5.loc[a:b], "m", pd.Series(dtype=float), R.index) for p_, (a, b) in PERIODS.items()},
                         "offdiag": {p_: perf_to(pr5o.loc[a:b], "m", pd.Series(dtype=float), R.index) for p_, (a, b) in PERIODS.items()},
                         "sym": {p_: perf_to(pr5s.loc[a:b], "m", pd.Series(dtype=float), R.index) for p_, (a, b) in PERIODS.items()}}
        if univ.startswith("sbm"):
            nq = 5 if univ == "sbm25" else 10
            per_q = R.shape[1] // nq
            contrib = (W.reindex(R.index) * core.forward(R, 0)).loc["1989-12":"2026-09"]
            absw = W.reindex(R.index).abs().loc["1989-12":"2026-09"]
            rec["size_group_contrib_val_pct_per_yr"] = [float(contrib.iloc[:, q * per_q:(q + 1) * per_q].sum(axis=1).mean() * 1200)
                                                        for q in range(nq)]
            rec["size_group_mean_abs_weight"] = [float(absw.iloc[:, q * per_q:(q + 1) * per_q].sum(axis=1).mean()) for q in range(nq)]
        for fam2 in ("offdiag", "sym", "diag"):
            o2 = run_engine(R, sel[fam2]["window"], 1, sel[fam2]["lam"], want=[fam2])
            pr2 = core.portfolio_returns(core.cs_rank_weights(pd.DataFrame(o2[fam2], index=R.index, columns=R.columns)), R)
            rec[f"{fam2}_sr_2015_2025"] = sharpe(pr2.loc["2015":"2025"], 12)
            rec[f"{fam2}_sr_2015_2026"] = sharpe(pr2.loc["2015":], 12)
        log(f"[sbm_diag] {univ}: full SR 1990-2026 {rec['sr_1990_2026']:.2f}, 2015-2026 {rec['sr_2015_2026']:.2f}, "
            f"2015-2025 {rec['sr_2015_2025']:.2f}; offdiag 2015-25 {rec['offdiag_sr_2015_2025']:.2f}, "
            f"sym 2015-25 {rec['sym_sr_2015_2025']:.2f}, diag 2015-25 {rec['diag_sr_2015_2025']:.2f}")
        log(f"[sbm_diag] {univ}: skip-5-trading-days full val SR {rec['skip5d']['full']['val']['sharpe']:.2f} "
            f"(a_t {rec['skip5d']['full']['val']['ff']['alpha_t']:.2f}) recent {rec['skip5d']['full']['recent']['sharpe']:.2f}; "
            f"offdiag val {rec['skip5d']['offdiag']['val']['sharpe']:.2f} (a_t {rec['skip5d']['offdiag']['val']['ff']['alpha_t']:.2f}) "
            f"recent {rec['skip5d']['offdiag']['recent']['sharpe']:.2f}; sym val {rec['skip5d']['sym']['val']['sharpe']:.2f} "
            f"(a_t {rec['skip5d']['sym']['val']['ff']['alpha_t']:.2f}) recent {rec['skip5d']['sym']['recent']['sharpe']:.2f}")
        if "size_group_contrib_val_pct_per_yr" in rec:
            log(f"[sbm_diag] {univ}: return contribution by size group (small->big, %/yr, 1990-2026): "
                + " ".join(f"{x:5.2f}" for x in rec["size_group_contrib_val_pct_per_yr"])
                + " | mean |w|: " + " ".join(f"{x:.2f}" for x in rec["size_group_mean_abs_weight"]))
        for per, (a, b) in PERIODS.items():
            rec[per] = {"vs_fm_individual": incr_alpha(pr, {c: FM[c] for c in FM.columns if c != "FM_avg"}, "m", a, b),
                        "vs_fm_avg": incr_alpha(pr, {"FM_avg": FM["FM_avg"]}, "m", a, b)}
        out[univ] = rec
        if univ == "sbm25":
            # average standardized propagator over validation refits, aggregated to size x size and BM x BM
            Gsum = np.zeros((25, 25))
            cnt = 0
            for (i, ok, G, _) in Gs:
                if R.index[i] < pd.Timestamp("1990-01-01") or ok.sum() < 25:
                    continue
                Gsum += G
                cnt += 1
            Gbar = Gsum / max(cnt, 1)
            size = np.repeat(np.arange(5), 5)    # French order: ME1 BM1..BM5, ME2 ...
            bm = np.tile(np.arange(5), 5)
            agg_size = np.array([[Gbar[np.ix_(size == a, size == b)].mean() for b in range(5)] for a in range(5)])
            agg_bm = np.array([[Gbar[np.ix_(bm == a, bm == b)].mean() for b in range(5)] for a in range(5)])
            out["sbm25_Gbar_size_rows_target_cols_source"] = np.round(agg_size, 4).tolist()
            out["sbm25_Gbar_bm_rows_target_cols_source"] = np.round(agg_bm, 4).tolist()
            out["sbm25_Gbar_anti_fraction"] = float(np.sum((0.5 * (Gbar - Gbar.T)) ** 2) / np.sum(Gbar ** 2))
        log(f"[sbm_diag] {univ}: val alpha_t vs FF+FM(indiv) {rec['val']['vs_fm_individual'].get('alpha_t', np.nan):.2f} "
            f"vs FF+FM_avg {rec['val']['vs_fm_avg'].get('alpha_t', np.nan):.2f} | recent "
            f"{rec['recent']['vs_fm_individual'].get('alpha_t', np.nan):.2f} / {rec['recent']['vs_fm_avg'].get('alpha_t', np.nan):.2f}"
            f" | betas {rec['val']['vs_fm_individual'].get('betas')}")
    if "sbm25_Gbar_size_rows_target_cols_source" in out:
        log("[sbm_diag] sbm25 mean G (validation refits), size quintile target(row) x source(col):")
        for row in out["sbm25_Gbar_size_rows_target_cols_source"]:
            log("    " + " ".join(f"{x:7.3f}" for x in row))
        log("[sbm_diag] BM quintile target(row) x source(col):")
        for row in out["sbm25_Gbar_bm_rows_target_cols_source"]:
            log("    " + " ".join(f"{x:7.3f}" for x in row))
    cache_save(out, "sbm_diag")

# ----------------------------------------------------------------------------- stage: report
def stage_report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = {"experiment": "E1_tree_propagator",
           "protocol": {"lams": LAMS, "freq_cfg": FREQ, "Ks": KS, "lowrank_k": LRK, "anti_pairs": APP, "lam_uv": LUV,
                        "selection": "per variant family, max design-period (<=1989, engine run on truncated data) Sharpe "
                                     "of rank long-short; daily uses skip=1", "weights": "core.cs_rank_weights",
                        "design_start": {f: FREQ[f]["design_start"] for f in FREQ}}}
    nvar = 0
    out["design_grid"], out["validation"], out["incremental"], out["selection"] = {}, {}, {}, {}
    for freq in ("m", "w", "d"):
        df = cache_load(f"design_{freq}")
        v = cache_load(f"val_{freq}")
        if df is None or v is None:
            continue
        nvar += len(df)
        out["design_grid"][freq] = df.replace({np.nan: None}).to_dict(orient="records")
        out["selection"][freq] = {"by_sharpe": v["sel"], "by_oos_r2": v["sel_r2"], "bests": v["bests"]}
        out["validation"][freq] = v["res"]
        out["incremental"][freq] = v["incr"]
        nvar += sum(1 for f in v["res"] if "skip1d" in v["res"][f]) + len(v.get("res_r2", {})) + 1   # +1: mom1
    rob = cache_load("robust")
    if rob is not None:
        out["robustness_monthly"] = rob
        nvar += sum(len(r["res"]) + sum(1 for f in r["res"] if "skip1d" in r["res"][f]) for r in rob.values())
    out["placebo"] = cache_load("placebo")
    out["stability"] = cache_load("stability")
    out["sbm_diag"] = cache_load("sbm_diag")
    if out["sbm_diag"] is not None:
        nvar += 9                                   # 5-trading-day-skip checks (3 universes x full/offdiag/sym)
    out["n_variants_tried"] = nvar
    # compact headline table: (freq, family, skip) -> val / recent Sharpe, alpha t, break-even
    summ = {}
    for freq, sk in (("m", "skip0"), ("w", "skip0"), ("d", "skip1"), ("d", "skip0")):
        for fam, e in out["validation"].get(freq, {}).items():
            d = e["skips"].get(sk)
            if d is None:
                continue
            summ[f"ind49|{freq}|{fam}|{sk}"] = {k: round(d[p_][m_], 3) if isinstance(d[p_].get(m_), float) else None
                                                for k, (p_, m_) in {"sr_full": ("full", "sharpe"), "sr_val": ("val", "sharpe"),
                                                                    "t_val": ("val", "t_nw"), "sr_recent": ("recent", "sharpe"),
                                                                    "be_bps_val": ("val", "breakeven_bps")}.items()}
            summ[f"ind49|{freq}|{fam}|{sk}"]["alpha_t_val"] = round(d["val"]["ff"]["alpha_t"], 3)
    for u, r in (rob or {}).items():
        for fam, e in r["res"].items():
            d = e["skips"]["skip0"]
            summ[f"{u}|m|{fam}|skip0"] = {"sr_full": round(d["full"]["sharpe"], 3), "sr_val": round(d["val"]["sharpe"], 3),
                                          "t_val": round(d["val"]["t_nw"], 3), "sr_recent": round(d["recent"]["sharpe"], 3),
                                          "be_bps_val": round(d["val"]["breakeven_bps"], 3),
                                          "alpha_t_val": round(d["val"]["ff"]["alpha_t"], 3)}
    out["summary"] = summ
    p = core.save_json(out, "E1_tree_propagator")
    log("saved", p, "n_variants_tried =", nvar)

    # figure 1: cumulative validation returns of selected monthly / weekly / daily-skip1 strategies
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, freq, sk in zip(axes, ("m", "w", "d"), (0, 0, 1)):
        ser = cache_load(f"series_{freq}")
        v = cache_load(f"val_{freq}")
        if ser is None:
            continue
        Kb = v["bests"]["K_best"]
        for fam in ["full", "diag", "offdiag", "sym", "anti", f"blk{Kb}", f"iruv{Kb}", v["bests"]["lr_best"]]:
            if (fam, sk) in ser:
                x = ser[(fam, sk)].loc["1990":]
                x = x / x.std() * (0.10 / np.sqrt(core.PPY[freq]))     # scale to 10% vol for comparability
                ax.plot(x.cumsum().index, x.cumsum().values, label=f"{fam} (SR {sharpe(ser[(fam, sk)].loc['1990':], core.PPY[freq]):.2f})", lw=1)
        ax.axvline(pd.Timestamp("2015-01-01"), color="k", ls=":", lw=0.8)
        ax.set_title({"m": "monthly", "w": "weekly", "d": "daily (skip=1)"}[freq] + " 49 VW ind., 1990-2026 (10% vol)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_E1_cumret.png", dpi=110)
    plt.close(fig)

    # figure 2: design vs validation Sharpe for every selected family
    fig, ax = plt.subplots(figsize=(7, 6))
    for freq, mk in (("m", "o"), ("w", "s"), ("d", "^")):
        v = cache_load(f"val_{freq}")
        if v is None:
            continue
        sk = "skip1" if freq == "d" else "skip0"
        xs, ys = [], []
        for fam, e in v["res"].items():
            if "design_sr" not in e["config"]:
                continue
            ee = e["skips"].get(sk) or e["skips"].get("skip1")
            xs.append(e["config"]["design_sr"])
            ys.append(ee["val"]["sharpe"])
        ax.scatter(xs, ys, marker=mk, label=freq, alpha=0.7)
    lim = ax.get_xlim()
    ax.plot([0, 3], [0, 3], "k:", lw=0.8)
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xlabel("design-period Sharpe (<=1989, selected config)")
    ax.set_ylabel("validation Sharpe 1990-2026")
    ax.set_title("E1: design vs validation Sharpe, all variant families")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_E1_design_vs_val.png", dpi=110)
    plt.close(fig)


STAGES = {"design_m": lambda: stage_design("m"), "design_w": lambda: stage_design("w"),
          "design_d": lambda: stage_design("d"), "val_m": lambda: stage_val("m"), "val_w": lambda: stage_val("w"),
          "val_d": lambda: stage_val("d"), "robust": stage_robust, "placebo": stage_placebo,
          "stability": stage_stability, "sbm_diag": stage_sbm_diag, "report": stage_report}

if __name__ == "__main__":
    todo = sys.argv[1:] or list(STAGES)
    for st in todo:
        t0 = time.time()
        log(f"===== stage {st}")
        STAGES[st]()
        log(f"===== stage {st} done in {time.time() - t0:.0f}s")
