"""OPENA audit, N7: recompute N7's open-dependent basket numbers (Part A basket continuation / absorption, S1 PRIMARY,
S1b, S1e) and the long-history own-gap analog with suspect opens removed, on N7's own cached BTC table
(data/cache_N7/btc_ny_times.parquet, read only).  The S1 code below is a line-by-line copy of N7's main() logic (N7's
main() is one function that also writes N7's result file, so it cannot be called); helper functions (cost_bp, ols,
strat_stats, raw_prev_close) are imported from N7, which is never edited.
Mask handling: N7 already drops name-days with an exactly zero overnight return (stale open).  On top of that a
flagged (name, date) gets NaN overnight/intraday returns.  S4 (ES=F/NQ=F -> SPY/QQQ, 2025-02..2026-12) is checked by
counting flagged SPY/QQQ days in its window.
Output: data/cache_OPENA/n7_summary.json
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
import N7_crypto_to_gated_equities as n7  # noqa: E402
from OPENA_audit_mask import load_mask  # noqa: E402

core = n7.core
CACHE = HERE.parent / "data" / "cache_OPENA"
T0 = time.time()
LAST_DAY = n7.LAST_DAY
BASKET = n7.BASKET


def r3(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, 3) if np.isfinite(x) else None


def expanding_sign(y: pd.Series, xs: pd.Series, min_obs=250) -> pd.Series:   # copy of N7 main() helper
    df = pd.concat([y.rename("y"), xs.rename("x")], axis=1)
    ok = df.notna().all(axis=1)
    xy = (df["x"] * df["y"]).where(ok).fillna(0).cumsum()
    xx = (df["x"] ** 2).where(ok).fillna(0).cumsum()
    sx = df["x"].where(ok).fillna(0).cumsum()
    sy = df["y"].where(ok).fillna(0).cumsum()
    n = ok.cumsum()
    slope = (xy - sx * sy / n) / (xx - sx ** 2 / n)
    slope = slope.where(n >= min_obs).shift(1)
    return np.sign(slope)


def make_basket_strategy(B, COSTS):
    def basket_strategy(sig, names, direction, R, start="2018-01-01"):            # copy of N7 main() helper
        idx = B.index[B.index >= start]
        avail = pd.DataFrame({t: R[t].reindex(idx).notna() & (idx >= s) for t, s in names.items()})
        n_av = avail.sum(axis=1).replace(0, np.nan)
        pos = (direction.reindex(idx) * np.sign(sig.reindex(idx))).fillna(0)
        W = avail.astype(float).div(n_av, axis=0).mul(pos, axis=0).fillna(0)
        Rr = pd.DataFrame({t: R[t].reindex(idx) for t in names}).fillna(0)
        gross = (W * Rr).sum(axis=1)
        to = 2 * W.abs().sum(axis=1)
        key = (tuple(names), str(idx[0]), len(idx))
        if key not in COSTS:
            COSTS[key] = pd.DataFrame({t: [n7.cost_bp(t, d) for d in idx] for t in names}, index=idx) / 1e4
        cst = COSTS[key]
        cost_ret = 2 * (W.abs() * cst).sum(axis=1)
        live = W.abs().sum(axis=1) > 0
        return gross[live], to[live], cost_ret[live], W
    return basket_strategy


def sstats(q):
    sub = {k: {"n": v["n"], "gross_sharpe": r3(v["gross_sharpe"]), "net_sharpe": r3(v["net_sharpe"]), "gross_t": r3(v["gross_t"])}
           for k, v in q["subperiods"].items()}
    return {"gross_sharpe": r3(q["gross"]["sharpe"]), "gross_t": r3(q["gross"]["t_nw"]), "net_sharpe": r3(q["net"]["sharpe"]),
            "n": q["gross"]["n"], "incremental_alpha_t": r3(q.get("incremental_alpha_t")), "breakeven_bps": r3(q["breakeven_bps"]),
            "subperiods": sub}


def main():
    kinds = sys.argv[1:] or ["none", "primary", "broad"]
    B = n7.btc_table(None)        # N7 cache (read only); px unused when the cache exists
    on = core.load("y3_daily_ret_on").loc[:LAST_DAY]
    idr = core.load("y3_daily_ret_id").loc[:LAST_DAY]
    dC = core.load("y3_daily_close").loc[:LAST_DAY]
    n7.RAWPX.update(n7.raw_prev_close(dC, list(BASKET) + ["CLSK", "HOOD"]))
    L = lambda a, b: np.log(B[b] / B[a])  # noqa: E731
    x = L("c_prev", "b0925").rename("x")
    x_open = L("c_prev", "b0930").rename("x_open")
    stale = (on.abs() < 1e-12)
    COSTS = {}
    basket_strategy = make_basket_strategy(B, COSTS)
    sfile = CACHE / "n7_summary.json"
    allS = json.loads(sfile.read_text()) if sfile.exists() else {}
    for kind in kinds:
        if kind == "none":
            M = pd.DataFrame(False, index=on.index, columns=on.columns)
        else:
            M = load_mask(kind).reindex(on.index).reindex(columns=on.columns).fillna(False).astype(bool)
        bad = stale | M
        ON, ID = on.where(~bad), idr.where(~bad)
        out = {"extra_removed_basket_namedays": {t: {"2018-21": int((M[t] & ~stale[t] & on[t].notna()).loc[max(s, "2018-01-01"):"2021-12-31"].sum()),
                                                     "2022-26": int((M[t] & ~stale[t] & on[t].notna()).loc["2022-01-01":LAST_DAY].sum())}
                                                 for t, s in BASKET.items()}}
        YI = pd.DataFrame({t: ID[t].reindex(B.index).where(B.index >= s) for t, s in BASKET.items()})
        YO = pd.DataFrame({t: ON[t].reindex(B.index).where(B.index >= s) for t, s in BASKET.items()})
        yb, yob = YI.mean(axis=1), YO.mean(axis=1)
        PB = {}
        for per, (a, b) in {"2018-26": ("2018-01-01", LAST_DAY), "2018-21": ("2018-01-01", "2021-12-31"),
                            "2022-26": ("2022-01-01", LAST_DAY), "2024-26": ("2024-01-01", LAST_DAY)}.items():
            sel = (B.index >= a) & (B.index <= b)
            c = n7.ols(yb[sel], x[sel])
            ab = n7.ols(yob[sel], x_open[sel])
            PB[per] = {"cont_slope": c.get("x"), "cont_t": c.get("x_t"), "n": c.get("n"),
                       "absorb_beta": ab.get("x_open"), "absorb_t": ab.get("x_open_t")}
        out["A_basket"] = PB
        idx = B.index[B.index >= "2018-01-01"]
        avail = pd.DataFrame({t: ID[t].reindex(idx).notna() & (idx >= s) for t, s in BASKET.items()})
        Wl = avail.astype(float).div(avail.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
        long_basket = (Wl * pd.DataFrame({t: ID[t].reindex(idx) for t in BASKET}).fillna(0)).sum(axis=1).rename("long_basket_id")
        gapfade = (Wl * (-np.sign(pd.DataFrame({t: ON[t].reindex(idx) for t in BASKET}))).fillna(0) *
                   pd.DataFrame({t: ID[t].reindex(idx) for t in BASKET}).fillna(0)).sum(axis=1).rename("gap_fade_known")
        base = pd.concat([long_basket, gapfade], axis=1)
        dirS1 = expanding_sign(yb, x)
        g, to, cr, _ = basket_strategy(x, BASKET, dirS1, ID)
        out["S1_PRIMARY"] = sstats(n7.strat_stats(g, to, cr, base))
        out["S1_PRIMARY"]["net_sharpe_flat_2bp"] = r3((g - to * 2 / 1e4).mean() / (g - to * 2 / 1e4).std() * np.sqrt(252))
        d_design = np.sign(n7.ols(yb[(B.index >= "2018-01-01") & (B.index <= "2021-12-31")],
                                  x[(B.index >= "2018-01-01") & (B.index <= "2021-12-31")])["x"])
        g2, to2, cr2, _ = basket_strategy(x, BASKET, pd.Series(d_design, index=B.index), ID, start="2022-01-01")
        out["S1b_design_direction_2022_26"] = sstats(n7.strat_stats(g2, to2, cr2, base))
        # S1e analog: N7's own stale filter off, OPENA mask on (isolates the mask from N7's exact-zero filter)
        ID_e = idr.where(~M)
        YIe = pd.DataFrame({t: ID_e[t].reindex(B.index).where(B.index >= s_) for t, s_ in BASKET.items()}).mean(axis=1)
        ge, toe, cre, _ = basket_strategy(x, BASKET, expanding_sign(YIe, x), ID_e)
        out["S1e_no_N7_stale_filter_mask_only"] = sstats(n7.strat_stats(ge, toe, cre, base))
        # long-history analog (raw on/id as in N7, then masked)
        LH = {}
        for e, s0, design_end in [("SPY", "1993-02-01", "2007-12-31"), ("QQQ", "1999-03-11", "2007-12-31"),
                                  ("IWM", "2000-06-01", "2007-12-31"), ("DIA", "1998-02-01", "2007-12-31"),
                                  ("TQQQ", "2010-02-12", "2016-12-31")]:
            yo, yi = on[e].where(~M[e]), idr[e].where(~M[e])
            LH[e] = {}
            for nm, (a, b) in {"design": (s0, design_end),
                               "validation": (str((pd.Timestamp(design_end) + pd.Timedelta(days=1)).date()), LAST_DAY)}.items():
                sel = (yo.index >= a) & (yo.index <= b)
                r = n7.ols(yi[sel], yo[sel].rename("own_gap"))
                LH[e][nm] = {"slope": r.get("own_gap"), "t": r.get("own_gap_t"), "n": r.get("n")}
        out["D_long_history_gap_to_intraday"] = LH
        win = (on.index >= "2025-02-01") & (on.index <= LAST_DAY)
        out["S4_window_flagged_days"] = {t: int(M[t][win].sum()) for t in ("SPY", "QQQ")}
        allS[kind] = out
        sfile.write_text(json.dumps(allS, indent=1))
        print(f"[{time.time() - T0:6.1f}s] {kind}: S1", {k: out["S1_PRIMARY"][k] for k in ("gross_sharpe", "gross_t", "net_sharpe")},
              "cont 2018-21", PB["2018-21"], flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
