"""OPENA audit, N12: rerun N12's EM_ETF_overnight_reversal (short EEM+FXI from the closing auction to the next
opening auction after US up-days, w = -y_SPY,t) with suspect opens removed.  Uses N12's own functions (load_data,
ewma_var, em_mode_weights, overnight_only, summarize; N12 is imported, never edited, main() is not called) and N12's
cache (BTC candles, read only).  A flagged (ETF, date) gets a NaN overnight return, so that night is not traded.
Output: data/cache_OPENA/n12_summary.json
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
import N12_cross_asset_thermometer as n12  # noqa: E402
from OPENA_audit_mask import load_mask  # noqa: E402

CACHE = HERE.parent / "data" / "cache_OPENA"
T0 = time.time()


def r3(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, 3) if np.isfinite(x) else None


def pick(summ):
    out = {}
    for p in ("valid_2008_2026", "2015_2026", "post_pub_2014_2026"):
        q = summ.get(p) or {}
        if q:
            out[p] = {k: r3(q.get(k)) for k in ("sharpe_gross", "t_nw_gross", "sharpe_net_tier", "breakeven_bps", "n")}
    return out


def main():
    kinds = sys.argv[1:] or ["none", "primary", "broad"]
    D = n12.load_data()
    Re, rf = D["Re"], D["rf"]
    S = np.sqrt(n12.ewma_var(Re))
    Y = Re / S
    tg = ["EEM", "FXI"]
    per = dict(n12.SPERIODS)
    per["2015_2026"] = ("2015-01-01", "2026-12-31")
    out = {}
    for kind in kinds:
        ON = D["ON"]
        info = {}
        if kind != "none":
            M = load_mask(kind).reindex(ON.index).reindex(columns=ON.columns).fillna(False).astype(bool)
            info = {t: int((M[t] & ON[t].notna()).loc["2008":].sum()) for t in tg}
            ON = ON.mask(M)
        ONe = ON.sub(rf, axis=0)
        Wem = n12.em_mode_weights(Y, Y["SPY"], tg)
        evo = n12.overnight_only(Wem, S[tg], ONe)
        Wown = pd.concat([n12.em_mode_weights(Y, Y[t_], [t_]) / np.sqrt(len(tg)) for t_ in tg], axis=1)
        evown = n12.overnight_only(Wown, S[tg], ONe)
        res = {"flagged_2008_2026": info, "em_overnight_MOC_to_MOO": pick(n12.summarize(evo, "d", per)),
               "own_reversal_overnight": pick(n12.summarize(evown, "d", per))}
        out[kind] = res
        print(f"[{time.time() - T0:6.1f}s] {kind}:", res["em_overnight_MOC_to_MOO"].get("valid_2008_2026"),
              res["em_overnight_MOC_to_MOO"].get("2015_2026"), flush=True)
    (CACHE / "n12_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
