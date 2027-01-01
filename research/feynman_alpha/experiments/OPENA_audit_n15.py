"""OPENA audit, N15: rerun N15's open-based tests (test_overnight_channel and test_attention_robustness) on N15's own
cached panel (data/cache_N15/panel.pkl, read only) with suspect opens removed.  A flagged (stock, date) gets NaN overnight
and intraday returns, which also drops that stock from that day's open-to-close book (N15 builds every open-based
universe as U.shift(1) & on.notna() & id.notna()).  Features are rebuilt from the masked panel and cached under
data/cache_OPENA/n15_<mask>/ (N15's CACHE constant is redirected; N15 itself is never edited and main() is not called).
Output: data/cache_OPENA/n15_summary.json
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
import N15_liquid_single_names as n15  # noqa: E402
from OPENA_audit_mask import load_mask  # noqa: E402

CACHE = HERE.parent / "data" / "cache_OPENA"
T0 = time.time()
STRATS = ["XS_ATT_id", "XS_ATT_id_U10", "XS_GAPF", "XS_GAPF_U10", "XS_GAPF_largegap", "TS_GAPF", "XS_NIGHT_LPS",
          "XS_NIGHT_LPS_U10", "XS_DAY_LPS", "XS_DAY_LPS_U10", "EW_NIGHT_only", "EW_DAY_only", "SPY_GAPF", "SPY_NIGHT_only"]


def r3(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, 3) if np.isfinite(x) else None


def summarize(res, st, rob, P2):
    S = {"strategies": {}, "fm": {}, "attention": {}}
    for k in STRATS:
        if k not in st:
            continue
        S["strategies"][k] = {}
        for pn, (a, b) in n15.PERIODS_OPEN.items():
            q = st[k].stats(a, b)
            if q:
                S["strategies"][k][pn] = {kk: r3(q.get(kk)) for kk in ("sharpe_gross", "sharpe_net", "t_nw_gross", "alpha_t",
                                                                       "mean_ann_pct", "breakeven_bps", "n")}
    for key in ("FM_gap_to_id", "FM_AVl_to_id", "FM_AVl_to_on", "FM_trailing_means_to_on"):
        q = res["U20"].get(key, {})
        S["fm"][key] = {pn: {c: [r3(v["mean"]), r3(v["t_nw"])] for c, v in d.items() if isinstance(v, dict)}
                        for pn, d in q.items()}
    S["fm"]["propagator_2x2_amputated"] = {nm: {pn: [r3(d["b"]["mean"]), r3(d["b"]["t_nw"])] for pn, d in q.items()}
                                           for nm, q in res["U20"]["propagator_2x2_amputated"].items()}
    S["fm"]["SPY_gap_to_id"] = {pn: [r3(v["b"]), r3(v["t"])] for pn, v in res["SPY_gap_to_id"].items()}
    S["placebo_gap_permuted_mean"] = {k: r3(v) for k, v in res["placebo_gap_permuted"]["mean"].items()}
    for u in ("U20", "U10"):
        r = rob[u]
        S["attention"][u] = {"incremental_over_DAY_LPS_and_GAPF_t": {pn: r3(r[f"incremental_over_DAY_LPS_and_GAPF_{pn}"]["alpha_t"])
                                                                    for pn in n15.PERIODS_OPEN},
                             "net_sharpe_validation_at_1bp": r3(r["net_sharpe_validation_at_1.0bp"]),
                             "net_sharpe_validation_at_2bp": r3(r["net_sharpe_validation_at_2.0bp"]),
                             "placebo_p_validation": r3(r["placebo_AVl_permuted"]["p_validation"]),
                             "ex_crypto_validation_sharpe": r3((r["ex_crypto_proxies"].get("validation") or {}).get("sharpe_gross")),
                             "leave_one_out_validation_sharpe": {k: r3(v) for k, v in r["leave_one_out_validation_sharpe"].items()},
                             "t_weekly_aggregated": {k: r3(v) for k, v in r["t_weekly_aggregated"].items()}}
    on, idr = P2["on"][n15.STOCKS], P2["id"][n15.STOCKS]
    S["n_on_obs_2000_2017"] = int(on.loc["2000":"2017"].notna().values.sum())
    S["n_on_obs_2018_2026"] = int(on.loc["2018":].notna().values.sum())
    return S


def main():
    kinds = sys.argv[1:] or ["none", "primary", "broad"]
    P = n15.build_panel()     # N15's own cache (read only)
    out = {}
    sfile = CACHE / "n15_summary.json"
    allS = json.loads(sfile.read_text()) if sfile.exists() else {}
    for kind in kinds:
        P2 = dict(P)
        if kind != "none":
            M = load_mask(kind).reindex(P["cal"]).reindex(columns=P["on"].columns).fillna(False).astype(bool)
            P2["on"] = P["on"].mask(M)
            P2["id"] = P["id"].mask(M)
        d = CACHE / f"n15_{kind}"
        d.mkdir(exist_ok=True)
        n15.CACHE = d          # features are rebuilt from the masked panel and cached in the audit folder
        F2 = n15.build_features(P2)
        res, st = n15.test_overnight_channel(P2, F2)
        rob = n15.test_attention_robustness(P2, F2, st)
        allS[kind] = summarize(res, st, rob, P2)
        sfile.write_text(json.dumps(allS, indent=1))
        q = allS[kind]["strategies"]
        print(f"[{time.time() - T0:6.1f}s] {kind}: U10 val", q["XS_ATT_id_U10"].get("validation"), "GAPF design",
              q["XS_GAPF"].get("design"), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
