"""N11A: audit + adversarial verification of N11 (single-stock LETF launches as a perturbation of the underlying).

Run part by part (each part caches its output under data/cache_N11A/parts/):
    python N11A_audit.py lev        # time-varying leverage (y3 history + change-point regimes for extra funds)
    python N11A_audit.py primary    # N11 primary / quarter / kappa / DiD / placebos: original vs corrected I_gam
    python N11A_audit.py confounds  # vol, abnormal volume, |gap|, size rank, index inclusion, earnings, BTC, FE variants
    python N11A_audit.py loo        # leave-one-name-out, leave-one-quarter-out
    python N11A_audit.py matched    # pseudo-launch placebo on matched never-LETF S&P1500 stocks
    python N11A_audit.py mech       # identity linking the four observables + simulations
    python N11A_audit.py opens      # bad-open checks
    python N11A_audit.py trade      # tradability re-check
    python N11A_audit.py final      # assemble results/N11A_audit.json
Never modifies N11's files: N11 functions are imported and fed corrected inputs.

The Yahoo metadata (earnings dates, shares outstanding, splits) used by the confounds part come from a frozen local
cache (data/cache_N11A/yf_meta.pkl). Fetching them again is disabled: section 2(d) of the Yahoo Terms of Service
forbids automated collection (DATA_LICENSES.md). `python N11A_audit.py fetch` only reports the cache.
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
import core  # noqa: E402
import N11_letf_launch_perturbation as n11  # noqa: E402
from data_terms import yahoo_blocked  # noqa: E402
import N11A_leverage as LV  # noqa: E402

CLEAN = ROOT / "data" / "clean"
C11 = ROOT / "data" / "cache_N11"
CACHE = ROOT / "data" / "cache_N11A"
PARTS = CACHE / "parts"
PARTS.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results"
T0 = time.time()
NV = {}   # variant counter per part


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def count(tag, n=1):
    NV[tag] = NV.get(tag, 0) + n


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o.date())
    return o


def save_part(name, obj):
    obj = dict(obj)
    obj["_n_variants"] = int(sum(NV.values()))
    obj["_variant_breakdown"] = dict(NV)
    obj["_runtime_s"] = round(time.time() - T0, 1)
    with open(PARTS / f"{name}.json", "w") as f:
        json.dump(jsonable(obj), f, indent=1)
    log("saved part", name)


def load_part(name):
    p = PARTS / f"{name}.json"
    return json.load(open(p)) if p.exists() else None


def rr(d, keys=("coef", "t_date", "t_stock")):
    return {k: (round(float(d[k]), 4) if d.get(k) is not None and np.isfinite(d[k]) else None) for k in keys if k in d}


# ============================================================================ part: leverage
def part_lev():
    extra, val, roll = LV.estimate_all()
    extra.to_csv(CACHE / "extra_leverage_regimes.csv", index=False)
    orig = LV.n11_original_leverage()
    changes = []
    for k, d in extra.groupby("ticker"):
        d = d.sort_values("start")
        lev_n11 = float(orig.loc[k, "leverage"])
        if len(d) > 1 or abs(d.leverage.iloc[0] - lev_n11) > 1e-9:
            changes.append({"ticker": k, "underlying": d.underlying.iloc[0], "n11_leverage": lev_n11,
                            "regimes": d[["start", "end", "leverage", "beta", "n"]].to_dict("records")})
    hist = pd.read_csv(CLEAN / "y3_leverage_history.csv")
    y3_changed = []
    for k in orig[orig.source == "y3"].index:
        h = hist[hist.ticker == k]
        if len(h) > 1 or abs(h.leverage.iloc[0] - orig.loc[k, "leverage"]) > 1e-9:
            y3_changed.append({"ticker": k, "n11_leverage": float(orig.loc[k, "leverage"]),
                               "history": h[["start", "end", "leverage"]].to_dict("records")})
    out = {"method": "binary segmentation, sup-F break in r_letf = a + b r_und (min segment 30 days, F > 30, rounded "
                     "leverage must differ), segment beta rounded to 0.25; residual outliers > 10 MAD dropped; rolling "
                     "63-day betas reported",
           "validation_on_y3_funds": {"n_funds": len(val), "n_leverage_match": int(sum(v["leverage_match"] for v in val)),
                                      "max_break_date_error_days": int(max([max(v["break_date_error_days"] or [0]) for v in val])),
                                      "detail": val},
           "extra_funds_regime_or_level_changes_vs_N11": changes,
           "y3_funds_where_N11_constant_leverage_was_wrong": y3_changed,
           "extra_rolling63_beta_summary": roll,
           "n_extra_funds": int(extra.ticker.nunique())}
    count("leverage_estimation", 1)
    save_part("leverage", out)
    return out


# ============================================================================ corrected daily panel
def corrected_D():
    p = CACHE / "daily_panel_corrected.pkl"
    if p.exists():
        return pd.read_pickle(p)
    D = n11.build_daily()
    M = D["map"]
    extra = pd.read_csv(CACHE / "extra_leverage_regimes.csv")
    C = core.load("y3_daily_close")
    V = core.load("y3_daily_volume")
    ex = pd.read_pickle(C11 / "extra_letf_raw.pkl")
    exC, exV = ex["Close"], ex["Volume"]
    idx = D["stocks"][n11.ALL[0]].index
    Lo = LV.leverage_frame(idx, M.index, "original")
    Lc = LV.leverage_frame(idx, M.index, "corrected", extra)
    # sanity: the 'original' constants equal N11's map
    assert np.allclose(Lo.iloc[0].values, M.leverage.values), "original leverage does not match N11 map"

    def dv_of(t):
        if t in C.columns:
            return (C[t] * V[t]).reindex(idx)
        return (exC[t] * exV[t]).reindex(idx)

    Dc = copy.deepcopy(D)
    maxdiff = 0.0
    for s in n11.ALL:
        df = Dc["stocks"][s]
        dv_s = (C[s] * V[s]).reindex(idx)
        ks = M.index[M.underlying == s]
        if len(ks):
            dvk = pd.DataFrame({k: dv_of(k) for k in ks}, index=idx).fillna(0.0)
            go = ((dvk * (Lo[ks] * (Lo[ks] - 1))).sum(axis=1) / dv_s).clip(upper=3.0).fillna(0.0)
            gc = ((dvk * (Lc[ks] * (Lc[ks] - 1))).sum(axis=1) / dv_s).clip(upper=3.0).fillna(0.0)
        else:
            go = gc = pd.Series(0.0, index=idx)
        maxdiff = max(maxdiff, float((go - D["stocks"][s].I_gam_raw).abs().max()))
        df["I_gam_raw_orig"] = df["I_gam_raw"]
        df["I_gam_orig"] = df["I_gam"]
        df["I_gam_raw"] = gc
        df["I_gam"] = gc.rolling(20, min_periods=1).mean().shift(1).fillna(0.0)
    Dc["lev_corrected"] = Lc
    Dc["repro_max_abs_diff_I_gam_raw_original"] = maxdiff
    log("I_gam original reproduction max abs diff", maxdiff)
    pd.to_pickle(Dc, p)
    return Dc


def panel(D):
    P = n11.long_panel(D)
    P = P[(P.date >= "2016-03-01") & (P.date <= n11.END)]
    return P.dropna(subset=["x", "m"]).copy()


def spec(I):
    return {"IX": lambda q, i=I: q[i] * q.x, "Ilev": lambda q, i=I: q[i]}


def joint_kappa(Q: pd.DataFrame, Icol: str):
    """Stacked two-way-FE regressions of the four observables on Icol, common sample, stock-clustered joint
    covariance; Wald test that the four implied kappas are equal (slope: -c, ac1: -c, lvr: c/2, vr5: -c/1.6)."""
    ys = ["slope_on", "ac1", "lvr_cc_oo", "vr5"]
    scale = np.array([-1.0, -1.0, 0.5, -1 / 1.6])
    d = Q.dropna(subset=ys + [Icol]).copy()
    Z = d[ys + [Icol]].astype(float).copy()
    for _ in range(100):
        Z0 = Z.copy()
        Z = Z - Z.groupby(d.stock.values).transform("mean")
        Z = Z - Z.groupby(d.q.values).transform("mean")
        if (Z - Z0).abs().max().max() < 1e-12:
            break
    x = Z[Icol].values
    sxx = (x ** 2).sum()
    b = np.array([(x * Z[y].values).sum() / sxx for y in ys])
    E = np.column_stack([Z[y].values - b[j] * x for j, y in enumerate(ys)])
    S = pd.DataFrame(E * x[:, None]).groupby(d.stock.values).sum().values
    G, n = S.shape[0], len(x)
    n_fe = d.stock.nunique() + d.q.nunique() - 1
    Vb = (S.T @ S) / sxx ** 2 * (G / (G - 1)) * ((n - 1) / max(n - 1 - n_fe, 1))
    k = scale * b
    Vk = np.outer(scale, scale) * Vb
    R = np.array([[1, -1, 0, 0], [1, 0, -1, 0], [1, 0, 0, -1]], float)
    rk = R @ k
    W = float(rk @ np.linalg.pinv(R @ Vk @ R.T) @ rk)
    from scipy import stats
    corr = Vk / np.sqrt(np.outer(np.diag(Vk), np.diag(Vk)))
    return {"n": int(n), "kappa": dict(zip(ys, k.round(4).tolist())), "se": dict(zip(ys, np.sqrt(np.diag(Vk)).round(4).tolist())),
            "corr_of_kappa_estimates": np.round(corr, 3).tolist(),
            "wald_equal_kappas_chi2_3": round(W, 3), "p_value": round(float(1 - stats.chi2.cdf(W, 3)), 4)}


# ============================================================================ part: primary
def part_primary():
    D = n11.build_daily()
    Dc = corrected_D()
    orig = json.load(open(RES / "N11_letf_launch_perturbation.json"))
    Po, Pc = panel(D), panel(Dc)
    assert Po.index.equals(Pc.index) and (Po[["date", "stock"]].values == Pc[["date", "stock"]].values).all()
    assert np.allclose(Po.I_dv.values, Pc.I_dv.values)
    out = {"repro_max_abs_diff_I_gam_raw_original": Dc["repro_max_abs_diff_I_gam_raw_original"]}
    # ---- intensity profile: original vs corrected I_gam, yearly means (high-intensity names)
    prof = {}
    for s in n11.HIGH + ["SMCI", "PLTR", "MU", "AMD", "HOOD", "AAPL", "META"]:
        df = Dc["stocks"][s]
        yr = df.groupby(df.index.year)[["I_dv_raw", "I_gam_raw_orig", "I_gam_raw"]].mean().loc[2022:]
        prof[s] = {int(y): {"I_dv": round(float(a), 4), "I_gam_orig": round(float(b), 4), "I_gam_corr": round(float(c), 4)}
                   for y, (a, b, c) in yr.iterrows()}
    out["intensity_by_year"] = prof
    # correlation of the smoothed series
    allI = pd.concat([Dc["stocks"][s][["I_dv", "I_gam_orig", "I_gam"]] for s in n11.ALL])
    out["corr_smoothed_I"] = allI.corr().round(4).to_dict()
    # ---- daily pooled dose-response
    daily = {}
    for yname in ["y_on", "y_cc", "y_id"]:
        r = n11.run_reg(Po, yname, "x", spec("I_dv"))
        daily[f"{yname}|I_dv"] = {"reproduced": rr(r["IX"]), "original": rr(orig["daily_pooled"][f"{yname}|I_dv"]["IX"])}
        ro = n11.run_reg(Po, yname, "x", spec("I_gam"))
        rc = n11.run_reg(Pc, yname, "x", spec("I_gam"))
        daily[f"{yname}|I_gam"] = {"original_json": rr(orig["daily_pooled"][f"{yname}|I_gam"]["IX"]),
                                   "reproduced_original": rr(ro["IX"]), "corrected": rr(rc["IX"]),
                                   "se_date_corrected": round(rc["IX"]["se_date"], 4)}
        count("primary_daily", 3)
        log(yname, "I_dv", rr(r["IX"]), "| I_gam orig", rr(ro["IX"]), "corr", rr(rc["IX"]))
    # robustness of the corrected I_gam coefficient (same list as N11 for I_dv)
    rob = {}
    for lab, Q, fe, yn in [("sector_x_date_FE", Pc, "sector_date", "y_on"),
                           ("drop_MSTR", Pc[Pc.stock != "MSTR"], True, "y_on"),
                           ("drop_crypto_group", Pc[Pc.stock.map(n11.SECTOR) != "crypto"], True, "y_on"),
                           ("drop_MSTR_COIN_TSLA", Pc[~Pc.stock.isin(["MSTR", "COIN", "TSLA"])], True, "y_on"),
                           ("only_2022-07_2024-01", Pc[(Pc.date >= "2022-07-01") & (Pc.date < "2024-02-01")], True, "y_on"),
                           ("only_2024-02_2026-12", Pc[Pc.date >= "2024-02-01"], True, "y_on"),
                           ("only_2024-02_2026-12_y_cc", Pc[Pc.date >= "2024-02-01"], True, "y_cc")]:
        r = n11.run_reg(Q, yn, "x", spec("I_gam"), date_fe=fe)
        ro = n11.run_reg(Po.loc[Q.index], yn, "x", spec("I_gam"), date_fe=fe)
        rob[lab] = {"I_gam_orig": rr(ro["IX"]), "I_gam_corr": rr(r["IX"])}
        count("primary_daily_robust", 2)
    daily["robustness_I_gam"] = rob
    # DiD (does not use leverage): reproduce
    PD = Pc[Pc.group.isin(["treated", "control"])]
    did = {}
    for yname in ["y_on", "y_cc"]:
        r = n11.run_reg(PD, yname, "x", {"DiD_high": lambda q: q.high * q.post * q.x,
                                         "DiD_low": lambda q: (q.treated - q.high) * q.post * q.x,
                                         "TPh": lambda q: q.high * q.post, "TPl": lambda q: (q.treated - q.high) * q.post})
        did[yname] = {"reproduced": {"high": rr(r["DiD_high"]), "low": rr(r["DiD_low"])},
                      "original": {"high": rr(orig["daily_pooled"][f"{yname}|DiD_split"]["DiD_high"]),
                                   "low": rr(orig["daily_pooled"][f"{yname}|DiD_split"]["DiD_low"])}}
        count("primary_did")
    daily["DiD_split"] = did
    out["daily_pooled"] = daily
    # ---- stock-quarter four observables
    Qo = n11.quarter_outcomes(D)
    Qo = Qo[(Qo.q >= "2016Q2") & (Qo.q <= "2026Q4")]
    Qc = n11.quarter_outcomes(Dc)
    Qc = Qc[(Qc.q >= "2016Q2") & (Qc.q <= "2026Q4")]
    Qc.to_pickle(CACHE / "quarter_outcomes_corrected.pkl")
    q = {}
    for y in ["slope_on", "ac1", "lvr_cc_oo", "vr5"]:
        a = n11.twfe(Qo, y, ["I_dv"])["I_dv"]
        bo = n11.twfe(Qo, y, ["I_gam"])["I_gam"]
        bc = n11.twfe(Qc, y, ["I_gam"])["I_gam"]
        Qdd = Qc[Qc.stock.isin(n11.TREATED + n11.CONTROLS)].copy()
        Qdd["DiD_high"] = Qdd.high * Qdd.post
        Qdd["DiD_low"] = (Qdd.treated - Qdd.high) * Qdd.post
        dd = n11.twfe(Qdd, y, ["DiD_high", "DiD_low"])
        q[y] = {"I_dv": {"reproduced": rr(a, ("coef", "t_stock", "t_quarter")),
                         "original": rr(orig["quarter_twfe"][f"{y}|I_dv"]["I_dv"], ("coef", "t_stock", "t_quarter"))},
                "I_gam": {"original_json": rr(orig["quarter_twfe"][f"{y}|I_gam"]["I_gam"], ("coef", "t_stock", "t_quarter")),
                          "reproduced_original": rr(bo, ("coef", "t_stock", "t_quarter")),
                          "corrected": rr(bc, ("coef", "t_stock", "t_quarter", "se_stock"))},
                "DiD": {"reproduced_high": rr(dd["DiD_high"], ("coef", "t_stock", "t_quarter")),
                        "reproduced_low": rr(dd["DiD_low"], ("coef", "t_stock", "t_quarter")),
                        "original_high": rr(orig["quarter_twfe"][f"{y}|DiD"]["DiD_high"], ("coef", "t_stock", "t_quarter"))}}
        # robustness subsets with corrected I_gam
        for lab, sub in [("drop_MSTR", Qc[Qc.stock != "MSTR"]), ("drop_crypto", Qc[Qc.stock.map(n11.SECTOR) != "crypto"]),
                         ("pre_2024_quarters_only", Qc[Qc.q < "2024Q1"]), ("2024Q1_on_only", Qc[Qc.q >= "2024Q1"])]:
            q[y][f"I_gam_corr_{lab}"] = rr(n11.twfe(sub, y, ["I_gam"])["I_gam"], ("coef", "t_stock", "t_quarter"))
            q[y][f"I_dv_{lab}"] = rr(n11.twfe(sub, y, ["I_dv"])["I_dv"], ("coef", "t_stock", "t_quarter"))
        count("primary_quarter", 4 + 8)
        log("Q", y, q[y]["I_gam"])
    out["quarter_twfe"] = q
    # ---- implied kappa per observable (original vs corrected) + joint Wald test of equality
    kap = {}
    for lab, Qx, dd_ in [("original", Qo, Po), ("corrected", Qc, Pc)]:
        k = {}
        for y, sc in [("slope_on", -1), ("ac1", -1), ("lvr_cc_oo", 0.5), ("vr5", -1 / 1.6)]:
            t = n11.twfe(Qx, y, ["I_gam"])["I_gam"]
            k[y] = {"kappa": round(sc * t["coef"], 4), "se": round(abs(sc) * t["se_stock"], 4)}
        for yn in ["y_on", "y_cc"]:
            r = n11.run_reg(dd_, yn, "x", spec("I_gam"))["IX"]
            k[f"daily_pooled_{yn}"] = {"kappa": round(-r["coef"], 4), "se": round(r["se_date"], 4)}
        k["joint_test_quarter"] = joint_kappa(Qx, "I_gam")
        kap[lab] = k
        count("primary_kappa", 6)
    kap["original_json"] = orig["kappa_consistency_per_unit_I_gam"]
    out["kappa_per_unit_I_gam"] = kap
    # ---- placebos with corrected I_gam (pseudo-launch -3y; label permutation; circular time shift)
    plc = {}
    Pp = Pc[Pc.date < "2022-07-01"].copy()
    sh = pd.concat([pd.DataFrame({"date": Dc["stocks"][s].index, "stock": s,
                                  "I_fake": Dc["stocks"][s].I_gam.shift(-756).values}) for s in n11.ALL])
    Pp = Pp.merge(sh, on=["date", "stock"], how="left")
    Pp["I_fake"] = Pp.I_fake.fillna(0.0)
    for yn in ["y_on", "y_cc"]:
        plc[f"pseudo_launch_minus3y_{yn}_I_gam_corr"] = rr(n11.run_reg(Pp, yn, "x", spec("I_fake"))["IX"])
        count("primary_placebo")
    Dg = copy.deepcopy(Dc)
    for s in n11.ALL:
        Dg["stocks"][s]["I_dv"] = Dg["stocks"][s]["I_gam"]
    Pg = Pc.copy()
    Pg["I_dv"] = Pg["I_gam"]
    for yn in ["y_on", "y_cc"]:
        for mode in ["label", "shift"]:
            plc[f"null_{mode}_{yn}_I_gam_corr"] = n11.fwl_null(Pg, Dg, yn, mode=mode, n=200, seed=11)
            count("primary_placebo")
            log("null", mode, yn, plc[f"null_{mode}_{yn}_I_gam_corr"]["z"])
    out["placebos_I_gam_corrected"] = plc
    save_part("primary", out)
    return out


# ============================================================================ part: fetch (Yahoo meta: frozen cache)
def part_fetch():
    """Report the frozen Yahoo metadata cache (earnings dates, shares outstanding, splits per N11 name). Round 3
    filled it from Yahoo; fetching is disabled (Yahoo Terms of Service 2(d)), so a missing name raises."""
    p = CACHE / "yf_meta.pkl"
    meta = pd.read_pickle(p) if p.exists() else {}
    missing = [s for s in n11.ALL if not (s in meta and meta[s].get("ok"))]
    if missing:
        yahoo_blocked(f"earnings-date / shares-outstanding / split lookup for {len(missing)} names "
                      f"({', '.join(missing[:10])}{' ...' if len(missing) > 10 else ''}) in experiments/N11A_audit.py")
    save_part("fetch", {"n_ok": sum(v.get("ok", False) for v in meta.values()), "n": len(meta),
                        "failed": [k for k, v in meta.items() if not v.get("ok")]})


# index inclusions in 2016-2026 that we can date with confidence (effective dates); first event per stock used
INDEX_EVENTS = {"TSLA": ["2020-12-21"], "UBER": ["2023-12-18"], "SMCI": ["2024-03-18"], "CRWD": ["2024-06-24"],
                "ARM": ["2024-06-24"], "PLTR": ["2024-09-23", "2024-12-23"], "MSTR": ["2024-12-23"],
                "COIN": ["2025-05-19"], "HOOD": ["2025-09-22"]}


def earnings_reaction_days(idx: pd.DatetimeIndex, stamps: list[str]) -> pd.DatetimeIndex:
    """First trading day whose OPEN follows the announcement (after-close -> next day; pre-open -> same day)."""
    out = []
    for st in stamps:
        ts = pd.Timestamp(st)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("America/New_York").tz_localize(None)
        d = ts.normalize()
        after_open = ts.hour * 60 + ts.minute >= 9 * 60 + 30
        pos = idx.searchsorted(d + (pd.Timedelta(days=1) if after_open else pd.Timedelta(0)))
        if pos < len(idx):
            out.append(idx[pos])
    return pd.DatetimeIndex(sorted(set(out)))


def build_controls(Dc) -> pd.DataFrame:
    """Per stock-date controls, all measured through t-1 (like I)."""
    p = CACHE / "controls.pkl"
    if p.exists():
        return pd.read_pickle(p)
    V = core.load("y3_daily_volume")
    C = core.load("y3_daily_close")
    ym = pd.read_pickle(CACHE / "yf_meta.pkl")
    idx = Dc["stocks"][n11.ALL[0]].index
    dv_all = pd.DataFrame({s: Dc["stocks"][s].dv for s in n11.ALL}).reindex(idx)
    tot = dv_all.sum(axis=1).rolling(20, min_periods=5).mean().shift(1)
    # market cap: split-adjusted close x split-adjusted shares (Yahoo shares are raw counts)
    mc = {}
    lpx = {}
    for s in n11.ALL:
        close = C[s].reindex(idx)
        spl = ym[s].get("splits", pd.Series(dtype=float)) if ym.get(s, {}).get("ok") else pd.Series(dtype=float)
        spl = spl.copy()
        if len(spl):
            spl.index = pd.DatetimeIndex(spl.index).tz_localize(None).normalize()
        # factor to convert a raw (as-traded) quantity at date d to today's split basis: prod of splits after d
        fac = pd.Series(1.0, index=idx)
        for d, r in spl.items():
            fac[idx < d] *= r
        lpx[s] = np.log(close * fac).shift(1)            # log as-traded price
        sh = ym[s].get("shares") if ym.get(s, {}).get("ok") else None
        if sh is not None and len(sh):
            sh = sh.copy()
            sh.index = pd.DatetimeIndex(sh.index).tz_localize(None).normalize()
            sh = sh.groupby(level=0).last().reindex(idx, method="ffill")
            sh_adj = sh * fac                              # raw shares x later splits = today's basis
            mc[s] = (close * sh_adj).shift(1)
        else:
            mc[s] = pd.Series(np.nan, index=idx)
    MC = pd.DataFrame(mc)
    MCr = MC.rank(axis=1, pct=True)
    rows = []
    for s in n11.ALL:
        df = Dc["stocks"][s]
        v = V[s].reindex(idx)
        x = pd.DataFrame(index=idx)
        x["stock"] = s
        x["lvol"] = np.log(df.sig)
        x["abvol"] = np.log(v.rolling(20, min_periods=10).mean().shift(1) / v.rolling(250, min_periods=120).mean().shift(1))
        on2 = (df.r_on ** 2).rolling(60, min_periods=40).sum()
        id2 = (df.r_id ** 2).rolling(60, min_periods=40).sum()
        x["gapsh"] = (on2 / (on2 + id2)).shift(1)
        x["absgap"] = (df.r_on.abs().rolling(20, min_periods=10).mean().shift(1) / df.sig)
        x["ldvsh"] = np.log(df.dv.rolling(20, min_periods=5).mean().shift(1) / tot)
        x["mcrank"] = MCr[s]
        x["lmcap"] = np.log(MC[s])
        x["lprice"] = lpx[s]
        ev = INDEX_EVENTS.get(s, [])
        x["idx_post"] = (idx >= pd.Timestamp(ev[0])).astype(float) if ev else 0.0
        x["idx_n"] = sum((idx >= pd.Timestamp(e)).astype(float) for e in ev) if ev else 0.0
        R = earnings_reaction_days(idx, ym[s].get("earnings", [])) if ym.get(s, {}).get("ok") else pd.DatetimeIndex([])
        isR = pd.Series(idx.isin(R), index=idx)
        # drop row t if the earnings reaction overnight is at t (x contains it), t+1 (y contains it) or t-1
        x["earn_win"] = (isR | isR.shift(-1, fill_value=False) | isR.shift(1, fill_value=False)).astype(float)
        x["n_earn"] = len(R)
        rows.append(x.reset_index().rename(columns={"index": "date"}))
    Cs = pd.concat(rows, ignore_index=True)
    Cs = Cs.rename(columns={Cs.columns[0]: "date"}) if "date" not in Cs.columns else Cs
    pd.to_pickle(Cs, p)
    return Cs


def btc_legs():
    """BTC 16:00 -> 09:00 (next session) 'overnight' and 09:00 -> 16:00 'day' returns from hourly bars (2024-02..)."""
    H = core.load("y3_hourly_close")["BTC-USD"].dropna()
    Ho = core.load("y3_hourly_open")["BTC-USD"].reindex(H.index)
    ix = H.index.tz_convert("America/New_York")
    s_close = pd.Series(H.values, index=ix)
    s_open = pd.Series(Ho.values, index=ix)
    p16 = s_close[s_close.index.strftime("%H:%M") == "15:00"]        # bar 15:00-16:00 close = 16:00 price
    p09 = s_open[s_open.index.strftime("%H:%M") == "09:00"]          # bar 09:00-10:00 open = 09:00 price
    p16.index = p16.index.tz_localize(None).normalize()
    p09.index = p09.index.tz_localize(None).normalize()
    return p16.groupby(level=0).last(), p09.groupby(level=0).last()


def part_confounds():
    Dc = corrected_D()
    Pc = panel(Dc)
    Cs = build_controls(Dc)
    P = Pc.merge(Cs, on=["date", "stock"], how="left")
    assert len(P) == len(Pc)
    out = {"n_rows": int(len(P)), "control_coverage": {c: float(P[c].notna().mean()) for c in
                                                       ["lvol", "abvol", "gapsh", "absgap", "ldvsh", "mcrank", "lprice"]},
           "n_earnings_days_by_stock": {s: int(Cs[Cs.stock == s].n_earn.iloc[0]) for s in n11.ALL},
           "index_events_used": INDEX_EVENTS}
    ctrl_list = ["lvol", "abvol", "gapsh", "absgap", "ldvsh", "mcrank", "lmcap", "lprice", "idx_post"]
    # fill controls' rare NaNs with stock means so the sample stays identical across specs
    for c in ctrl_list:
        P[c] = P[c].replace([np.inf, -np.inf], np.nan)
        P[c] = P[c].fillna(P.groupby("stock")[c].transform("mean")).fillna(P[c].mean())
        if c not in ("idx_post",):
            P[c] = P[c] - P.groupby("stock")[c].transform("mean")   # within-stock deviations (levels absorbed anyway)

    def specs_with(I, ctrls):
        sp = spec(I)
        for c in ctrls:
            sp[f"{c}X"] = (lambda q, cc=c: q[cc] * q.x)
            sp[f"{c}L"] = (lambda q, cc=c: q[cc])
        return sp

    res = {}
    for I in ["I_dv", "I_gam"]:
        r0 = n11.run_reg(P, "y_on", "x", spec(I))
        res[f"{I}|base"] = rr(r0["IX"])
        for c in ctrl_list:
            r = n11.run_reg(P, "y_on", "x", specs_with(I, [c]))
            res[f"{I}|+{c}"] = {**rr(r["IX"]), "ctrl_coef": round(r[f"{c}X"]["coef"], 4), "ctrl_t_date": round(r[f"{c}X"]["t_date"], 2)}
            count("confound_daily")
        r = n11.run_reg(P, "y_on", "x", specs_with(I, ctrl_list))
        res[f"{I}|+all_controls"] = {**rr(r["IX"]), "controls": {c: [round(r[f"{c}X"]["coef"], 4), round(r[f"{c}X"]["t_date"], 2)] for c in ctrl_list}}
        r = n11.run_reg(P, "y_cc", "x", specs_with(I, ctrl_list))
        res[f"{I}|+all_controls|y_cc"] = rr(r["IX"])
        # earnings windows excluded
        Pe = P[P.earn_win == 0]
        res[f"{I}|ex_earnings"] = {**rr(n11.run_reg(Pe, "y_on", "x", spec(I))["IX"]), "n": int(len(Pe))}
        res[f"{I}|ex_earnings+all_controls"] = rr(n11.run_reg(Pe, "y_on", "x", specs_with(I, ctrl_list))["IX"])
        count("confound_daily", 5)
        log(I, "base", res[f"{I}|base"], "all", res[f"{I}|+all_controls"]["coef"], res[f"{I}|+all_controls"]["t_date"],
            "exE", res[f"{I}|ex_earnings"])
    # fixed-effect variants: sector x half-year slopes; stock x year slopes; z clip at 3
    for I in ["I_dv", "I_gam"]:
        sp = spec(I)
        P["sector"] = P.stock.map(n11.SECTOR)
        for sec in sorted(P.sector.unique()):
            for h in sorted(P.half.unique()):
                sp[f"sh_{sec}_{h}"] = (lambda q, a=sec, b=h: ((q.sector == a) & (q.half == b)).astype(float) * q.x)
        r = n11.run_reg(P, "y_on", "x", sp)
        res[f"{I}|sector_x_half_slopes"] = rr(r["IX"])
        sp = specs_with(I, ctrl_list)
        for sec in sorted(P.sector.unique()):
            for h in sorted(P.half.unique()):
                sp[f"sh_{sec}_{h}"] = (lambda q, a=sec, b=h: ((q.sector == a) & (q.half == b)).astype(float) * q.x)
        r = n11.run_reg(P, "y_on", "x", sp)
        res[f"{I}|sector_x_half_slopes+all_controls"] = rr(r["IX"])
        count("confound_fe", 2)
        log(I, "sector x half", res[f"{I}|sector_x_half_slopes"], res[f"{I}|sector_x_half_slopes+all_controls"])
    P["year"] = P.date.dt.year
    for I in ["I_dv", "I_gam"]:
        sp = spec(I)
        for s in sorted(P.stock.unique()):
            for y in range(2017, 2027):
                sp[f"sy_{s}_{y}"] = (lambda q, a=s, b=y: ((q.stock == a) & (q.year == b)).astype(float) * q.x)
        r = n11.run_reg(P, "y_on", "x", sp)
        res[f"{I}|stock_x_year_slopes"] = rr(r["IX"])
        count("confound_fe")
        log(I, "stock x year", res[f"{I}|stock_x_year_slopes"])
    # z clipped at 3 (and both sides winsorised)
    Pz = P.copy()
    for c in ["x", "y_on", "y_cc"]:
        Pz[c] = Pz[c].clip(-3, 3)
    for I in ["I_dv", "I_gam"]:
        res[f"{I}|zclip3"] = rr(n11.run_reg(Pz, "y_on", "x", spec(I))["IX"])
        count("confound_fe")
    # BTC overnight/day legs for crypto-linked names (2024-02 .. ; hourly BTC)
    p16, p09 = btc_legs()
    btc_day = (p16 / p09 - 1)
    nxt09 = p09.reindex(p16.index, method=None)
    # overnight from 16:00 at t to 09:00 at next stock trading day
    cal = Dc["stocks"][n11.ALL[0]].index
    cal = cal[cal >= "2024-02-01"]
    b16 = p16.reindex(cal)
    b09n = p09.reindex(cal).shift(-1)
    btc_on1 = (b09n / b16 - 1)
    btc_d = btc_day.reindex(cal)
    Pb = P[P.date >= "2025-01-02"].copy()   # hourly BTC-USD starts 2024-12-31
    bs = pd.DataFrame({"date": cal, "btc_on1": btc_on1.values, "btc_day": btc_d.values})
    Pb = Pb.merge(bs, on="date", how="left").dropna(subset=["btc_on1", "btc_day"])
    sdv = Pb.groupby("stock").x.transform("std")
    Pb["zb_on1"] = (Pb.btc_on1 / Pb.btc_on1.std()).clip(-5, 5)
    Pb["zb_day"] = (Pb.btc_day / Pb.btc_day.std()).clip(-5, 5)
    for I in ["I_dv", "I_gam"]:
        base = n11.run_reg(Pb, "y_on", "x", spec(I))
        sp = spec(I)
        for s in sorted(Pb.stock.unique()):
            sp[f"bo_{s}"] = (lambda q, a=s: (q.stock == a).astype(float) * q.zb_on1)
            sp[f"bd_{s}"] = (lambda q, a=s: (q.stock == a).astype(float) * q.zb_day)
        r = n11.run_reg(Pb, "y_on", "x", sp)
        res[f"{I}|2025-01on_base(hourly BTC coverage)"] = rr(base["IX"])
        res[f"{I}|2025-01on_+BTC_overnight_and_day_by_stock"] = rr(r["IX"])
        res[f"{I}|BTC_loadings_MSTR_COIN"] = {s: [round(r[f"bo_{s}"]["coef"], 3), round(r[f"bd_{s}"]["coef"], 3)] for s in ["MSTR", "COIN", "MARA"]}
        count("confound_btc", 2)
        log(I, "BTC", res[f"{I}|2025-01on_base(hourly BTC coverage)"], res[f"{I}|2025-01on_+BTC_overnight_and_day_by_stock"])
    out["daily_y_on"] = res
    # ---- stock-quarter four observables with quarter-level controls
    Qc = pd.read_pickle(CACHE / "quarter_outcomes_corrected.pkl")
    Pq = P.copy()
    Pq["q"] = Pq.date.dt.to_period("Q").astype(str)
    agg = Pq.groupby(["stock", "q"]).agg(q_abvol=("abvol", "mean"), q_gapsh=("gapsh", "mean"), q_ldvsh=("ldvsh", "mean"),
                                         q_mcrank=("mcrank", "mean"), q_lprice=("lprice", "mean"), q_idx=("idx_post", "mean")).reset_index()
    rv = []
    for s in n11.ALL:
        df = Dc["stocks"][s]
        g = np.log1p(df.r_cc).groupby(df.index.to_period("Q")).std()
        rv.append(pd.DataFrame({"stock": s, "q": g.index.astype(str), "q_lrv": np.log(g.values)}))
    agg = agg.merge(pd.concat(rv), on=["stock", "q"], how="left")
    Q = Qc.merge(agg, on=["stock", "q"], how="left")
    qctrl = ["q_lrv", "q_abvol", "q_gapsh", "q_ldvsh", "q_mcrank", "q_lprice", "q_idx"]
    for c in qctrl:
        Q[c] = Q[c].fillna(Q.groupby("stock")[c].transform("mean"))
    qres = {}
    for y in ["slope_on", "ac1", "lvr_cc_oo", "vr5"]:
        for I in ["I_dv", "I_gam"]:
            b0 = n11.twfe(Q, y, [I])[I]
            b1 = n11.twfe(Q, y, [I, "q_lrv"])
            b2 = n11.twfe(Q, y, [I] + qctrl)
            qres[f"{y}|{I}"] = {"base": rr(b0, ("coef", "t_stock", "t_quarter")),
                                "+log_realised_vol": rr(b1[I], ("coef", "t_stock", "t_quarter")),
                                "+all_quarter_controls": rr(b2[I], ("coef", "t_stock", "t_quarter")),
                                "controls_t_stock": {c: round(b2[c]["t_stock"], 2) for c in qctrl}}
            count("confound_quarter", 3)
        log("Q", y, qres[f"{y}|I_gam"]["base"], qres[f"{y}|I_gam"]["+all_quarter_controls"])
    out["quarter_four_observables"] = qres
    save_part("confounds", out)
    return out


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "final"
    fn = globals().get(f"part_{part}")
    if fn is None:
        import N11A_parts
        fn = getattr(N11A_parts, f"part_{part}")
    fn()
