"""OPENA audit, N6: rerun N6's own functions on its own cached returns (data/cache_N6/returns.pkl) with suspect opens
removed.  The overnight return (close t-1 -> open t), the intraday return (open t -> close t) and the underlying's
overnight price return on_px of a flagged (ticker, date) are set to NaN; close-to-close returns are untouched.
Variants: mask = none (reproduction check), primary (task definition: bits a|b|c|d), broad (also every exact open==close
or open==previous close).  N6 is imported, never edited; no N6 output file is written (only parts 1-4 are called,
not main()/figures()).  Output: data/cache_OPENA/n6_<mask>.pkl (full part outputs) and data/cache_OPENA/n6_summary.json.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import N6_overnight_intraday_channels as n6  # noqa: E402
from OPENA_audit_mask import load_mask  # noqa: E402

CACHE = HERE.parent / "data" / "cache_OPENA"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def masked_D(D, kind):
    if kind == "none":
        return D, {}
    M = load_mask(kind).reindex(D["cal"]).reindex(columns=D["on"].columns).fillna(False).astype(bool)
    D2 = dict(D)
    info = {}
    for k in ("on", "id", "on_px"):
        X = D[k]
        before = int(X.notna().values.sum())
        D2[k] = X.mask(M)
        info[f"{k}_removed"] = before - int(D2[k].notna().values.sum())
    return D2, info


def g(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def r3(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 3)


def summarize(out):
    p1, p2, p2b, p3, p3c, p4 = (out[k] for k in ("p1", "p2", "p2b", "p3", "p3c", "p4"))
    S = {"part1": {}, "part2b": {}, "part3_pooled": {}, "part3_strategies": {}, "part3c": {}, "part4": {}, "part2": {}}
    for t in ["SPY", "QQQ", "IWM", "DIA", "TQQQ", "UPRO", "SQQQ", "EW_IDX4", "EW_SPDR", "EW_MEGA8", "XLK", "XLF", "XLU",
              "AAPL", "NVDA"]:
        if t not in p1:
            continue
        o = {}
        for p in ["full", "design", "validation", "recent", "letf_design", "letf_validation"]:
            q = g(p1[t], "periods", p)
            if not q:
                continue
            o[p] = {"n": g(q, "ON", "n"), "ON_sr": r3(g(q, "ON", "sharpe")), "BH_sr": r3(g(q, "BH", "sharpe")),
                    "ID_sr": r3(g(q, "ID", "sharpe")), "ON_net_sr": r3(g(q, "ON_net", "sharpe")),
                    "ON_net_lo_sr": r3(g(q, "ON_net_lo", "sharpe")),
                    "ON_mean_pct": r3(100 * g(q, "ON", "mean_ann", default=np.nan)),
                    "ID_mean_pct": r3(100 * g(q, "ID", "mean_ann", default=np.nan)),
                    "breakeven_bp": r3(q.get("breakeven_bp_one_way")),
                    "inc_vs_BH_t": r3(g(q, "inc_ON_net_vs_BH", "alpha_t")),
                    "inc_vs_BH_FF7_t": r3(g(q, "inc_ON_net_vs_BH_FF7", "alpha_t")),
                    "ON_ff7_alpha_t": r3(g(q, "ON", "alpha_t"))}
        o["signflip_p"] = {k: r3(g(p1[t], f"placebo_signflip_{k}", "p_one_sided")) for k in ("full", "validation", "recent")}
        S["part1"][t] = o
    for u in ["ETF_ALL", "ETF_ALL_exGold", "SPDR", "SPDR_IND", "STK38", "MEGA8"]:
        if u not in p2b:
            continue
        o = {}
        for p in ["full", "design", "validation", "recent", "post2020"]:
            q = g(p2b[u], "periods", p)
            if not q:
                continue
            o[p] = {"TOP_ON_gross_sr": r3(g(q, "TOP_ON", "gross", "sharpe")), "TOP_ON_net_sr": r3(g(q, "TOP_ON", "net", "sharpe")),
                    "EW_ON_net_sr": r3(g(q, "EW_ON", "net", "sharpe")), "BH_EW_sr": r3(g(q, "BH_EW", "gross", "sharpe")),
                    "TOP_minus_EW_pct": r3(100 * g(q, "TOP_minus_EW_ON", "mean_ann", default=np.nan)),
                    "TOP_minus_EW_t": r3(g(q, "TOP_minus_EW_ON", "t_nw")),
                    "inc_vs_BH_FF7_t": r3(g(q, "TOP_ON_net_incremental_vs_BH_FF7", "alpha_t")),
                    "inc_vs_EWON_BH_FF7_t": r3(g(q, "TOP_ON_net_incremental_vs_EWON_BH_FF7", "alpha_t")),
                    "breakeven_bp": r3(q.get("TOP_ON_breakeven_bp"))}
        o["placebo_p"] = r3(g(p2b[u], "placebo_random_terciles_validation", "p_one_sided"))
        S["part2b"][u] = o
    for grp in ["index", "spdr", "industry", "stocks"]:
        S["part3_pooled"][grp] = {p: {k: [r3(g(p3, "pooled", grp, p, k, "mean")), r3(g(p3, "pooled", grp, p, k, "t_nw"))]
                                      for k in ("ND", "DN", "ND_minus_DN", "DD", "NN")}
                                  for p in ("design", "validation", "recent")}
    for t in ["SPY", "QQQ", "IWM", "DIA", "TQQQ"]:
        st = g(p3, "strategies", t) or {}
        S["part3_strategies"][t] = {nm: {p: [r3(g(st, nm, p, "gross", "sharpe")), r3(g(st, nm, p, "net", "sharpe"))]
                                         for p in ("design", "validation", "recent")}
                                    for nm in ("DN_cond", "DN_cond_after_up_placebo", "ON_always", "DD_rev_exploratory", "ND_lin")}
        S["part3_strategies"][t]["cond_means_validation_diff_t"] = r3(g(st, "conditional_means", "validation", "t_diff"))
    for p in ("full", "design", "validation", "recent", "post2020"):
        S["part3c"][f"EW4_{p}"] = {"gross_sr": r3(g(p3c, "EW4", p, "gross", "sharpe")), "gross_t": r3(g(p3c, "EW4", p, "gross", "t_nw")),
                                   "net_sr": r3(g(p3c, "EW4", p, "net", "sharpe")), "ff7_alpha_t": r3(g(p3c, "EW4", p, "gross", "alpha_t"))}
    for t in ["SPY", "QQQ", "IWM", "DIA"]:
        S["part3c"][f"{t}_validation_inc_vs_CCrev_t"] = r3(g(p3c, t, "validation", "incremental_vs_CCrev_FF7", "alpha_t"))
    for t in ["TQQQ", "SQQQ", "UPRO", "SPXU", "SOXL", "SOXS", "TNA", "TZA", "QLD", "QID", "PSQ", "SH", "FAS", "FAZ"]:
        S["part4"][t] = {}
        for p in ("full", "validation", "recent"):
            q = g(p4, t, p)
            if not q:
                continue
            S["part4"][t][p] = {"e_on_pct": r3(100 * q["mean_e_on_ann"]), "t_e_on": r3(q["t_e_on"]),
                                "e_id_pct": r3(100 * q["mean_e_id_ann"]), "t_e_id": r3(q["t_e_id"]),
                                "corr_e_on_e_id": r3(q.get("corr_e_on_e_id")),
                                "sd_e_on_bp": r3(q.get("sd_e_on_bp")), "sd_e_id_bp": r3(q.get("sd_e_id_bp")),
                                "slope_on": r3(q["slope_on"]), "slope_id": r3(q["slope_id_Leff"]),
                                "e_on_rf_slope": r3(q["e_on_on_rf_slope"]), "e_id_rf_slope": r3(q["e_id_on_rf_slope"]),
                                "drag_on_pct": r3(100 * q["drag_on_log_ann"]), "drag_id_pct": r3(100 * q["drag_id_log_ann"]),
                                "share_overnight_L": r3(q["share_overnight_L"]), "share_overnight_U": r3(q["share_overnight_U"])}
        S["part4"][t]["n"] = g(p4, t, "n")
    if p2:
        for u in ["SPDR", "SPDR_IND", "STK38"]:
            for key in ("ON21_persist_M", "ID21_reversal_M", "TOW_on_minus_id_M"):
                q = g(p2, u, key, "periods") or {}
                S["part2"][f"{u}|{key}"] = {p: {"cc_gross_sr": r3(g(q, p, "gross", "sharpe")), "on_leg_sr": r3(g(q, p, "sharpe_on_component")),
                                                 "id_leg_sr": r3(g(q, p, "sharpe_id_component"))}
                                             for p in ("full", "design", "validation", "recent")}
    return S


def run(kind, D, with_part2=True):
    D2, info = masked_D(D, kind)
    log(kind, info)
    out = {"mask": kind, "removed": info}
    out["p1"], _ = n6.part1(D2)
    log(kind, "part1 done")
    out["p2b"], _ = n6.part2b(D2)
    log(kind, "part2b done")
    out["p3"], _ = n6.part3(D2)
    log(kind, "part3 done")
    out["p3c"] = n6.part3c(D2)
    out["p4"] = n6.part4(D2)
    log(kind, "part3c/4 done")
    out["p2"] = None
    if with_part2:
        out["p2"], _ = n6.part2(D2)
        log(kind, "part2 done")
    pd.to_pickle(out, CACHE / f"n6_{kind}.pkl")
    return summarize(out), info


def main():
    kinds = sys.argv[1:] or ["none", "primary", "broad"]
    n6.N_PERM = 40          # permutation placebos are not the object of this audit (original: 200)
    D = n6.build_returns()   # N6's own cache (read only)
    log("N6 returns loaded", D["on"].shape)
    sfile = CACHE / "n6_summary.json"
    allS = json.loads(sfile.read_text()) if sfile.exists() else {}
    for k in kinds:
        pk = CACHE / f"n6_{k}.pkl"
        if os.environ.get("OPENA_REUSE") == "1" and pk.exists():
            out = pd.read_pickle(pk)
            S, info = summarize(out), out["removed"]
            log("reused", pk.name)
        else:
            S, info = run(k, D, with_part2=True)
        allS[k] = {"removed": info, "summary": S}
        sfile.write_text(json.dumps(allS, indent=1, default=lambda o: None))
        log("saved", k)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
