"""OPENA audit, N8: rerun N8's FOMC-night section (fomc_night_posthoc) and its overnight/intraday event-window
decomposition with suspect opens removed.  N8 is imported, never edited; only load_data / build_calendars /
event_windows / fomc_night_posthoc are called (no N8 output is written).  A flagged (ticker, date) gets NaN overnight
and intraday returns, so an FOMC night whose open is suspect is dropped from the event strategy.
Output: data/cache_OPENA/n8_summary.json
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
import N8_macro_calendar_currents as n8  # noqa: E402
from OPENA_audit_mask import load_mask  # noqa: E402

CACHE = HERE.parent / "data" / "cache_OPENA"
T0 = time.time()


def r3(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, 3) if np.isfinite(x) else None


def summarize(fn, dec, flagged_nights):
    S = {"strategy": {}, "breadth_2008_2026": {}, "breadth_1994_2007": {}, "breadth_2015_2026": {}, "placebo_p": {},
         "robustness": {}, "dec_FOMC_d0": {}, "flagged_fomc_nights": flagged_nights}
    for an in ["QQQ", "TQQQ_x", "SPY"]:
        o = {}
        for k, v in fn["strategy"][an]["night_before_d0"].items():
            o[k] = {kk: r3(v.get(kk)) for kk in ("n_events", "event_mean_gross_bp", "event_t", "sr_gross", "sr_net",
                                                 "alpha_vs_asset_t", "ff_alpha_t", "max_dd_net", "be_bps_one_way")}
        S["strategy"][an] = o
        S["robustness"][an] = {pp: {"sr_net": r3(v["sr_net"]), "incr_t_vs_asset_and_fomc_cc": r3(v["incr_alpha_t_vs_asset_and_fomc_day_cc"]),
                                    "with_cancelled_sr_net": r3(v["with_cancelled_2020_03_18"]["sr_net"]),
                                    "with_cancelled_event_t": r3(v["with_cancelled_2020_03_18"]["event_t"])}
                               for pp, v in fn["robustness"][an].items()}
    for t, v in fn["breadth"].items():
        for pp in ("2008_2026", "1994_2007", "2015_2026"):
            q = v.get("night_before_d0", {}).get(pp)
            if q:
                S[f"breadth_{pp}"][t] = {"diff_bp": r3(q["diff_bp"]), "t": r3(q["t"]), "n": q["n"], "night_mean_bp": r3(q["night_mean_bp"])}
    for t, v in fn["placebo"].items():
        S["placebo_p"][t] = {pp: r3(q["p_one_sided"]) for pp, q in v.items()}
    for name in ["SPY", "QQQ"]:
        S["dec_FOMC_d0"][name] = {comp: {p: (None if q is None else {"diff_bp": r3(q["diff_bp"]), "t": r3(q["t_diff"]),
                                                                     "ev_mean_bp": r3(q["ev_mean_bp"]), "n_events": q["n_events"]})
                                         for p, q in dec["FOMC_d0"][name][comp].items()}
                                  for comp in ("overnight", "intraday")}
    return S


def main():
    kinds = sys.argv[1:] or ["none", "primary", "broad"]
    cal, R, RON, RID, rf, info = n8.load_data()
    masks, blocks, cmeta, cmvj_week, cyc = n8.build_calendars(cal)
    fomc = masks["FOMC_d0"]
    out = {}
    for kind in kinds:
        if kind == "none":
            RON2, RID2, flagged = RON, RID, {}
        else:
            M = load_mask(kind).reindex(cal).reindex(columns=RON.columns).fillna(False).astype(bool)
            RON2, RID2 = RON.mask(M), RID.mask(M)
            fd = fomc[fomc].index
            flagged = {t: [str(d.date()) for d in fd if M.loc[d, t]] for t in
                       ["QQQ", "SPY", "TQQQ", "IWM", "DIA", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY",
                        "TLT", "UPRO", "SOXL", "TMF"]}
            flagged = {t: v for t, v in flagged.items() if v}
        evw, dec, joint = n8.event_windows(cal, R, RON2, RID2, rf, masks, blocks)
        fn = n8.fomc_night_posthoc(cal, R, RON2, rf, masks)
        out[kind] = summarize(fn, dec, flagged)
        print(f"[{time.time() - T0:5.1f}s] {kind}: QQQ 2008-26", out[kind]["strategy"]["QQQ"].get("2008_2026_cost1x"), flush=True)
    sfile = CACHE / "n8_summary.json"
    old = json.loads(sfile.read_text()) if sfile.exists() else {}
    old.update(out)
    sfile.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
