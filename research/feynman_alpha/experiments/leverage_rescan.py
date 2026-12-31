"""Rescan every leveraged / inverse product for days where its realised beta is far from its nominal leverage.

For each product with an underlying, the joint trading days of fund and underlying are cut into consecutive,
non-overlapping blocks of 63 days. In each block: OLS beta of the fund's daily return on the underlying's
(with intercept) and their correlation. A block is flagged when |beta - L| > 0.3 and |corr| > 0.8, where L is
the nominal leverage from data/clean/y3_leverage_history.csv. Each flagged block is then matched to a known
cause, in this order:
  1. it straddles a leverage change (beta must lie between the two leverages, +-0.3),
  2. it overlaps a day flagged as under-exposed (unreliable_start..unreliable_end),
  3. it falls in the window of a documented proxy caveat (CAVEAT_WINDOWS, transcribed from PROXY_CAVEATS in
     src/build_round3.py; caveats without dates cover the whole history).
Anything left is reported as unexplained.

    python3 experiments/leverage_rescan.py      # writes results/leverage_rescan.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
BLOCK, TOL, MINCORR = 63, 0.3, 0.8

# (start, end) per ticker; None = open-ended. From PROXY_CAVEATS in src/build_round3.py.
ALL = (None, None)
CAVEAT_WINDOWS = {
    "FAS": (None, "2020-12-31"), "FAZ": (None, "2020-12-31"), "UYG": ALL, "SKF": ALL, "USD": ALL, "SSG": ALL,
    "BOIL": ALL, "KOLD": ALL, "UCO": ALL, "SCO": ALL, "RETL": (None, "2016-11-30"),
    "YINN": (None, "2013-12-31"), "YANG": (None, "2013-12-31"), "CURE": ("2011-06-01", "2013-01-31"),
    "DRN": ("2015-10-01", "2020-06-30"), "DRV": ("2015-10-01", "2020-06-30"), "ROM": ALL,
    "TECL": ("2012-03-01", "2012-06-30"), "TECS": ("2012-03-01", "2012-06-30"),
    "TMF": ("2009-01-01", "2009-12-31"), "TMV": ("2009-01-01", "2009-12-31"),
    "MIDU": ("2011-03-01", "2012-05-31"), "DPST": ("2016-01-01", "2016-12-31"), "NAIL": ("2016-01-01", "2020-12-31"),
    "AGQ": ("2020-04-01", None), "ZSL": ("2020-04-01", None), "VXX": ("2022-02-01", "2022-07-31"),
    "DDM": ("2008-09-01", "2008-12-31"), "DXD": ("2008-09-01", "2008-11-30"), "SPXL": ("2008-11-01", "2009-06-30"),
    "TBT": ("2020-01-01", "2020-05-31"), "ERX": ("2020-01-01", "2020-03-31"), "ERY": ("2020-01-01", "2020-03-31"),
    "3TSL.L": ALL, "3NVD.L": ALL,
}


def in_window(t, a, b):
    if t not in CAVEAT_WINDOWS:
        return False
    s, e = CAVEAT_WINDOWS[t]
    return (s is None or b >= pd.Timestamp(s)) and (e is None or a <= pd.Timestamp(e))


def main():
    ret = pd.read_parquet(CLEAN / "y3_daily_ret.parquet")
    ret.index = pd.to_datetime(ret.index)
    hist = pd.read_csv(CLEAN / "y3_leverage_history.csv", parse_dates=["start", "end", "unreliable_start", "unreliable_end"])
    flagged, n_blocks, skipped = [], 0, []
    for t, h in hist.groupby("ticker"):
        u = h.underlying.iloc[0]
        if t == u or t not in ret or u not in ret:
            skipped.append({"ticker": t, "underlying": u, "why": "self" if t == u else "no returns"})
            continue
        xy = ret[[u, t]].dropna()
        for i in range(0, len(xy) - BLOCK + 1, BLOCK):
            blk = xy.iloc[i:i + BLOCK]
            a, b = blk.index[0], blk.index[-1]
            n_blocks += 1
            x, y = blk[u].to_numpy(), blk[t].to_numpy()
            if x.std() == 0 or y.std() == 0:
                continue
            beta = float(np.polyfit(x, y, 1)[0])
            corr = float(np.corrcoef(x, y)[0, 1])
            regs = h[(h.start <= b) & (h.end >= a)]
            levs = sorted(regs.leverage.unique())
            straddle = len(levs) > 1
            if straddle:
                far = not (min(levs) - TOL <= beta <= max(levs) + TOL)
            else:
                far = abs(beta - levs[0]) > TOL
            if not (far and abs(corr) > MINCORR):
                continue
            unrel = regs.dropna(subset=["unreliable_start"])
            exposure = any((r.unreliable_start <= b) and (r.unreliable_end >= a) for r in unrel.itertuples())
            if straddle:
                cause = "straddles_change"
            elif exposure:
                cause = "exposure_flag"
            elif in_window(t, a, b):
                cause = "proxy_caveat"
            else:
                cause = "unexplained"
            flagged.append({"ticker": t, "underlying": u, "start": str(a.date()), "end": str(b.date()),
                            "nominal": levs if straddle else levs[0], "beta": round(beta, 3), "corr": round(corr, 3),
                            "cause": cause})
    # straddling blocks are only flagged when beta lies outside both leverages, so a straddle cause means the
    # block is far from both; re-label those as unexplained unless a caveat or exposure flag also covers them
    for f in flagged:
        if f["cause"] == "straddles_change":
            a, b = pd.Timestamp(f["start"]), pd.Timestamp(f["end"])
            regs = hist[(hist.ticker == f["ticker"]) & (hist.start <= b) & (hist.end >= a)].dropna(subset=["unreliable_start"])
            if any((r.unreliable_start <= b) and (r.unreliable_end >= a) for r in regs.itertuples()):
                f["cause"] = "exposure_flag"
            elif in_window(f["ticker"], a, b):
                f["cause"] = "proxy_caveat"
            else:
                f["cause"] = "unexplained_straddle"
    df = pd.DataFrame(flagged)
    counts = df.cause.value_counts().to_dict() if len(df) else {}
    out = {
        "method": __doc__.strip().splitlines()[0],
        "block_days": BLOCK, "tolerance": TOL, "min_abs_corr": MINCORR,
        "n_products": int(hist.ticker.nunique()), "n_regimes": int(len(hist)),
        "n_products_scanned": int(hist.ticker.nunique() - len(skipped)), "skipped": skipped,
        "n_blocks": n_blocks, "n_flagged": int(len(df)), "flagged_by_cause": counts,
        "unexplained": [f for f in flagged if f["cause"].startswith("unexplained")],
        "flagged": flagged,
        "script": "experiments/leverage_rescan.py",
    }
    (ROOT / "results" / "leverage_rescan.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("n_products", "n_regimes", "n_products_scanned", "n_blocks", "n_flagged",
                                          "flagged_by_cause")}, indent=1))
    for f in out["unexplained"]:
        print("UNEXPLAINED", f)


if __name__ == "__main__":
    main()
