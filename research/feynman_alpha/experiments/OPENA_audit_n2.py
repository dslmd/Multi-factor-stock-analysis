"""OPENA audit, N2: N2's headline (last-half-hour momentum) uses hourly 15:30 prices and the official close, no daily
open.  Its P3 'next-day overnight reversal' (pooled slope of the next official overnight return on the last-half-hour
return, hourly sample 2024-2026) uses the daily official open.  This reruns that regression with N2's own functions
(daily_inputs, build_hourly_panel, block_idx, pooled_ols; N2 is imported, never edited, main() is not called) after
setting the daily overnight return of flagged (ticker, date) to NaN.  Also reruns N2's long-history context
(next overnight on today's close-to-close, 5 tickers x 4 eras).
Output: data/cache_OPENA/n2_summary.json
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
import N2_intraday_momentum_last_half_hour as n2  # noqa: E402
from OPENA_audit_mask import load_mask  # noqa: E402

CACHE = HERE.parent / "data" / "cache_OPENA"
T0 = time.time()


def r3(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, 3) if np.isfinite(x) else None


def main():
    kinds = sys.argv[1:] or ["none", "primary", "broad"]
    D0 = n2.daily_inputs()
    out = {}
    for kind in kinds:
        n2.RNG = np.random.default_rng(n2.SEED)          # same bootstrap draws as N2's own run
        D = dict(D0)
        info = {}
        if kind != "none":
            M = load_mask(kind).reindex(D0["cal"]).reindex(columns=D0["ret_on"].columns).fillna(False).astype(bool)
            D["ret_on"] = D0["ret_on"].mask(M)
        HP = n2.build_hourly_panel(D)
        days, R, sig = HP["days"], HP["R"], HP["sig"]
        IDXB = n2.block_idx(len(days))
        zs = lambda x: x / sig  # noqa: E731
        zY = zs(R["r_last"])
        res = {}
        for g in ["IDX4", "STK_HI4", "STK_LO6", "ALL"]:
            mem = n2.GROUPS[g]
            if kind != "none":
                Mm = M.reindex(index=days, columns=mem).shift(-1).fillna(False)
                info[g] = int(Mm.values.sum())
            o = n2.pooled_ols(zs(R["r_on_next"])[mem], [zY[mem], zs(R["s1530"])[mem]], days, IDXB, ["r_last", "r_sofar"])
            res[f"next_overnight_{g}"] = {k: {"beta": r3(o[k]["beta"]), "t_boot": r3(o[k]["t_boot"]), "n_obs": o["n_obs"]} for k in ("r_last", "r_sofar")}
        lh = {}
        for t in ["SPY", "QQQ", "IWM", "TSLA", "NVDA"]:
            rc_ = D["ret"][t]
            on_n = D["ret_on"][t].shift(-1)
            lh[t] = {}
            for a, b in [("1994", "2005"), ("2006", "2014"), ("2015", "2023"), ("2024", "2026")]:
                df_ = pd.concat([on_n.rename("y"), rc_.rename("x")], axis=1).loc[a:b].dropna()
                if len(df_) > 200:
                    r = n2.ts_reg(df_["y"], df_["x"])
                    lh[t][f"{a}-{b}"] = {"beta": r3(r["x"]["beta"]), "t_nw": r3(r["x"]["t_nw"]), "n": r["n"]}
        out[kind] = {"flagged_next_day_member_obs": info, "days": [str(days.min().date()), str(days.max().date())],
                     "next_overnight": res, "daily_context_next_overnight_on_cc": lh}
        print(f"[{time.time() - T0:6.1f}s] {kind}:", {g: res[f"next_overnight_{g}"]["r_last"] for g in ["IDX4", "ALL"]}, flush=True)
    (CACHE / "n2_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
