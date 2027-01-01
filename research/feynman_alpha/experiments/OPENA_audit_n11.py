"""OPENA audit, N11: rerun N11's open-dependent regressions (pooled daily dose-response with date FE, DiD, stock-quarter
TWFE of the four observables) on N11's own cached daily panel (data/cache_N11/daily_panel.pkl, read only) with suspect
opens removed.  For a flagged (stock, date): r_on and r_id of that date are set to NaN (so y_on / y_id of the previous
signal date drop out) and r_oo of that date and of the next date (open-to-open uses two opens) are set to NaN.
Close-to-close inputs (x, y_cc, sig, intensities) are untouched.  N11 is imported, never edited; main() is not called.
Output: data/cache_OPENA/n11_summary.json
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import N11_letf_launch_perturbation as n11  # noqa: E402
from OPENA_audit_mask import load_mask  # noqa: E402

CACHE = HERE.parent / "data" / "cache_OPENA"
T0 = time.time()


def r3(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, 3) if np.isfinite(x) else None


def masked_D(D, kind):
    if kind == "none":
        return D, {}
    M = load_mask(kind)
    D2 = {"mkt": D["mkt"], "map": D["map"], "stocks": {}}
    info = {}
    for s, df in D["stocks"].items():
        d = df.copy()
        m = M[s].reindex(d.index).fillna(False).astype(bool) if s in M.columns else pd.Series(False, index=d.index)
        info[s] = int((m & d.r_on.notna()).sum())
        d.loc[m, ["r_on", "r_id"]] = np.nan
        m_oo = m | m.shift(1, fill_value=False)
        d.loc[m_oo, "r_oo"] = np.nan
        D2["stocks"][s] = d
    return D2, info


def reg_summary(r, keys):
    return {k: {"coef": r3(r[k]["coef"]), "t_date": r3(r[k]["t_date"]), "t_stock": r3(r[k]["t_stock"])} for k in keys} | {"n": r["n"]}


def run(kind, D):
    D2, info = masked_D(D, kind)
    out = {"removed_on_obs_by_stock": {k: v for k, v in info.items() if v}, "removed_total": int(sum(info.values()))}
    P = n11.long_panel(D2)
    P = P[(P.date >= "2016-03-01") & (P.date <= n11.END)]
    P = P.dropna(subset=["x", "m"])
    daily = {}
    for yname in ["y_on", "y_id"]:
        for iname in ["I_dv", "I_gam"]:
            r = n11.run_reg(P, yname, "x", {"IX": lambda q, i=iname: q[i] * q.x, "Ilev": lambda q, i=iname: q[i]})
            daily[f"{yname}|{iname}"] = reg_summary(r, ["IX"])
    r = n11.run_reg(P, "y_on", "x_id", {"IX": lambda q: q.I_dv * q.x_id, "Ilev": lambda q: q.I_dv})
    daily["y_on|I_dv|x=intraday"] = reg_summary(r, ["IX"])
    PD = P[P.group.isin(["treated", "control"])]
    r = n11.run_reg(PD, "y_on", "x", {"DiD_all": lambda q: q.treated * q.post * q.x, "TP": lambda q: q.treated * q.post})
    daily["y_on|DiD_all"] = reg_summary(r, ["DiD_all"])
    r = n11.run_reg(PD, "y_on", "x", {"DiD_high": lambda q: q.high * q.post * q.x,
                                      "DiD_low": lambda q: (q.treated - q.high) * q.post * q.x,
                                      "TPh": lambda q: q.high * q.post, "TPl": lambda q: (q.treated - q.high) * q.post})
    daily["y_on|DiD_split"] = reg_summary(r, ["DiD_high", "DiD_low"])
    r = n11.run_reg(P[P.stock.map(n11.SECTOR) != "crypto"], "y_on", "x", {"IX": lambda q: q.I_dv * q.x, "Ilev": lambda q: q.I_dv})
    daily["y_on|I_dv|drop_crypto_group"] = reg_summary(r, ["IX"])
    out["daily"] = daily
    Qd = n11.quarter_outcomes(D2)
    Qd = Qd[(Qd.q >= "2016Q2") & (Qd.q <= "2026Q4")]
    # masking can leave a degenerate quarter (CLSK 2017Q1: every remaining close-to-close return is 0 -> log(0) = -inf);
    # N11's twfe drops NaN but not inf, so non-finite outcomes are set to NaN here
    out["quarters_nonfinite"] = Qd[~np.isfinite(Qd[["lvr_cc_oo", "vr5"]]).all(axis=1)][["stock", "q"]].astype(str).values.tolist()
    Qd = Qd.replace([np.inf, -np.inf], np.nan)
    qres = {}
    for yname in ["slope_on", "ac1", "lvr_cc_oo", "vr5"]:
        for iname in ["I_dv", "I_gam"]:
            t = n11.twfe(Qd, yname, [iname])
            qres[f"{yname}|{iname}"] = {"coef": r3(t[iname]["coef"]), "t_stock": r3(t[iname]["t_stock"]),
                                        "t_quarter": r3(t[iname]["t_quarter"]), "n": t["n"]}
        Qdd = Qd[Qd.stock.isin(n11.TREATED + n11.CONTROLS)].copy()
        Qdd["DiD_high"] = Qdd.high * Qdd.post
        Qdd["DiD_low"] = (Qdd.treated - Qdd.high) * Qdd.post
        t = n11.twfe(Qdd, yname, ["DiD_high", "DiD_low"])
        qres[f"{yname}|DiD"] = {k: {"coef": r3(t[k]["coef"]), "t_stock": r3(t[k]["t_stock"])} for k in ("DiD_high", "DiD_low")}
    out["quarter_twfe"] = qres
    return out


def main():
    kinds = sys.argv[1:] or ["none", "primary", "broad"]
    D = n11.build_daily()   # N11's own cache (read only)
    sfile = CACHE / "n11_summary.json"
    allS = json.loads(sfile.read_text()) if sfile.exists() else {}
    for kind in kinds:
        allS[kind] = run(kind, D)
        sfile.write_text(json.dumps(allS, indent=1))
        print(f"[{time.time() - T0:6.1f}s] {kind}: y_on|I_dv", allS[kind]["daily"]["y_on|I_dv"], "removed",
              allS[kind]["removed_total"], flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
