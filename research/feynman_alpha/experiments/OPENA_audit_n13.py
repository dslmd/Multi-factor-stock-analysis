"""OPENA audit, N13: the QQQ/TQQQ market-on-close claim (15:30 hourly signal, close-to-close panel) uses no daily
open, so it cannot be affected.  N13's two daily transition strategies do use official opens (interleaved
[overnight_t, intraday_t] panel, 2018-06-20..2026-12-29): open transition (MOO->MOC) and close transition (MOC->MOO).
They are rerun here with N13's own functions (onid_panel, scale_panel, realtime_bt; N13 is imported, never edited,
main() is not called) after removing suspect opens in two ways:
  drop: flagged on/id set to NaN -> N13's onid_panel drops the whole session (its own missing-data rule);
  zero: flagged on/id set to 0 (asset contributes no signal and no P&L that session; session kept).
Output: data/cache_OPENA/n13_summary.json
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
import N13_intraday_arrow_of_time as n13  # noqa: E402
from OPENA_audit_mask import load_mask  # noqa: E402

core = n13.core
CACHE = HERE.parent / "data" / "cache_OPENA"
T0 = time.time()
SPECS = (("open_transition", 1, [0], ("core21", "spy+spdr11", "mega7", "idx3")),
         ("close_transition", 0, [1], ("qqq_tqqq", "idx3", "core21", "core21+TQQQ")))


def r3(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, 3) if np.isfinite(x) else None


def main():
    variants = sys.argv[1:] or ["none", "primary_drop", "primary_zero", "broad_zero"]
    loc_names = n13.CORE + ["TQQQ"]
    on_off = np.log1p(core.load("y3_daily_ret_on")[loc_names])
    id_off = np.log1p(core.load("y3_daily_ret_id")[loc_names])
    tdays = core.load("y3_daily_close")["SPY"].dropna().index
    a, b = "2018-06-20", "2026-12-29"
    on0, id0 = on_off.loc[a:b], id_off.loc[a:b]
    out = {}
    for v in variants:
        on1, id1 = on0, id0
        info = {}
        if v != "none":
            kind, how = v.split("_")
            M = load_mask(kind).reindex(on0.index).reindex(columns=loc_names).fillna(False).astype(bool)
            M = M & on0.notna()
            info = {"flagged_asset_sessions": int(M.values.sum()), "sessions_with_any_flag": int(M.any(axis=1).sum()),
                    "by_asset": {k: int(x) for k, x in M.sum().items() if x}}
            if how == "drop":
                on1, id1 = on0.mask(M), id0.mask(M)
            else:
                on1, id1 = on0.mask(M, 0.0), id0.mask(M, 0.0)
        LP = n13.onid_panel(on1, id1, f"official 2018-2026 [{v}]", tdays)
        n13.scale_panel(LP)
        res = {"n_sessions": LP["D"], "mask_info": info}
        for lab, tslot, sslot, snames in SPECS:
            for sname in snames:
                r = n13.realtime_bt(LP, n13.SYSTEMS[sname], window=24, min_blocks=24, execs=("close",), refit_by="block",
                                    train_slot=tslot, signal_slots=sslot)
                c = r["close"]
                res[f"{lab}|{sname}"] = {k: r3(c.get(k)) for k in ("sr_gross_ann", "t_gross_nw", "breakeven_bps",
                                                                    "sr_net_lo_ann", "sr_net_hi_ann")}
        out[v] = res
        print(f"[{time.time() - T0:6.1f}s] {v}: sessions {LP['D']}", res.get("close_transition|qqq_tqqq"),
              res.get("open_transition|core21"), flush=True)
    sfile = CACHE / "n13_summary.json"
    sfile.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
