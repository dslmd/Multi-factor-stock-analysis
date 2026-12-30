"""OPENA audit, step 1: suspect-open mask for every ticker in data/clean/y3_daily_open.parquet.

Flags (computed on each ticker's OWN calendar = rows with a valid open and close; the date of a flag is the date of
the open, so the overnight return close(t-1)->open(t) and the intraday return open(t)->close(t) of that date are both
suspect):
  bit 1  (a) open == same-day close (|o/c-1| < 1e-6) while |close-to-close adj return| > 1%   (filled open, e.g. 2008-12-16)
  bit 2  (b) open outside [low, high] by more than 0.2%
  bit 4  (c) open == previous close (|o/c_prev-1| < 1e-6, non-crypto) while the day's range (high-low)/c_prev > 1%
  bit 8  (d) known-unreliable era: ^GSPC/^DJI < 2013, ^VIX < 2009, ^RUT/^SOX < 2006, futures (=F, DX-Y.NYB) < 2012,
             single stocks < 1998, leveraged products (letf_* categories + UVXY/SVXY/UVIX/SVIX) in their first 60 trading days
  bit 16 (broad) any exact open == close (any return size)
  bit 32 (broad) any exact open == previous close (any range, non-crypto)
  bit 64 (ext, data-driven era extension, informational) ^GSPC/^DJI in 2013, ^VIX 2009, ^RUT 2006, ^SOX 2006-08, ^NDX < 2001
PRIMARY mask = bits 1|2|4|8 (the task definition).  BROAD mask = PRIMARY | 16 | 32 (sensitivity: every exact stale/fill
print, including quiet days, at the cost of also dropping some genuine zero moves in low-priced names).

Writes data/cache_OPENA/suspect_open.parquet (uint8 bit codes, union calendar x tickers) and
data/cache_OPENA/mask_counts.json.  Read-only on data/clean.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
CACHE = ROOT / "data" / "cache_OPENA"
CACHE.mkdir(exist_ok=True)
TOL = 1e-6
BIT = {"a_open_eq_close_bigmove": 1, "b_open_outside_range": 2, "c_open_eq_prevclose_bigrange": 4, "d_unreliable_era": 8,
       "broad_open_eq_close_any": 16, "broad_open_eq_prevclose_any": 32, "ext_era_data_driven": 64}
PRIMARY_BITS = 1 | 2 | 4 | 8
BROAD_BITS = PRIMARY_BITS | 16 | 32
ERA_INDEX = {"^GSPC": "2013-01-01", "^DJI": "2013-01-01", "^VIX": "2009-01-01", "^RUT": "2006-01-01", "^SOX": "2006-01-01"}
ERA_EXT = {"^GSPC": ("2013-01-01", "2014-01-01"), "^DJI": ("2013-01-01", "2014-01-01"), "^VIX": ("2009-01-01", "2010-01-01"),
           "^RUT": ("2006-01-01", "2007-01-01"), "^SOX": ("2006-01-01", "2009-01-01"), "^NDX": ("1900-01-01", "2001-01-01")}
FUT_END = "2012-01-01"
STOCK_END = "1998-01-01"
LEV_VOL = ["UVXY", "SVXY", "UVIX", "SVIX"]
LETF_DAYS = 60


def build():
    op, cl, hi, lo, ad = (pd.read_parquet(CLEAN / f"y3_daily_{k}.parquet") for k in ("open", "close", "high", "low", "adjclose"))
    meta = pd.read_csv(CLEAN / "y3_meta.csv", index_col=0)
    codes = pd.DataFrame(np.zeros(op.shape, dtype=np.uint8), index=op.index, columns=op.columns)
    info = {}
    for t in op.columns:
        cat = meta.loc[t, "category"] if t in meta.index else "unknown"
        ok = op[t].notna() & cl[t].notna() & (op[t] > 0) & (cl[t] > 0)
        if ok.sum() < 2:
            continue
        o, c, h, l, a = op[t][ok], cl[t][ok], hi[t][ok], lo[t][ok], ad[t][ok]
        cp = c.shift(1)
        r = a / a.shift(1) - 1
        eqc = (o / c - 1).abs() < TOL
        eqp = ((o / cp - 1).abs() < TOL) & cp.notna()
        rng = (h - l) / cp
        crypto = cat == "crypto"
        fa = eqc & (r.abs() > 0.01)
        fb = (o > h * 1.002) | (o < l * 0.998)
        fc = eqp & (rng > 0.01) & (not crypto)
        idx = o.index
        fd = pd.Series(False, index=idx)
        if t in ERA_INDEX:
            fd |= idx < pd.Timestamp(ERA_INDEX[t])
        if t.endswith("=F") or t == "DX-Y.NYB":
            fd |= idx < pd.Timestamp(FUT_END)
        if cat == "stock":
            fd |= idx < pd.Timestamp(STOCK_END)
        is_lev = str(cat).startswith("letf") or t in LEV_VOL
        if is_lev:
            first = np.zeros(len(idx), bool)
            first[:LETF_DAYS] = True
            fd |= first
        fe = pd.Series(False, index=idx)
        if t in ERA_EXT:
            s, e = ERA_EXT[t]
            fe |= (idx >= pd.Timestamp(s)) & (idx < pd.Timestamp(e))
        f_eqc = eqc
        f_eqp = eqp & (not crypto)
        code = (fa.astype(np.uint8) * 1 + fb.astype(np.uint8) * 2 + fc.astype(np.uint8) * 4 + fd.astype(np.uint8) * 8
                + f_eqc.astype(np.uint8) * 16 + f_eqp.astype(np.uint8) * 32 + fe.astype(np.uint8) * 64)
        codes.loc[idx, t] = code.values
        info[t] = {"category": cat, "n_days_with_open": int(ok.sum()), "leveraged": bool(is_lev)}
    return codes, info


def counts(codes: pd.DataFrame, info: dict) -> dict:
    out = {"bits": BIT, "primary_bits": PRIMARY_BITS, "broad_bits": BROAD_BITS, "by_ticker": {}, "by_ticker_year_primary": {},
           "by_category": {}}
    yrs = codes.index.year
    for t in codes.columns:
        if t not in info:
            continue
        c = codes[t]
        d = {k: int(((c & b) > 0).sum()) for k, b in BIT.items()}
        d["primary_any"] = int(((c & PRIMARY_BITS) > 0).sum())
        d["primary_excl_era"] = int(((c & (1 | 2 | 4)) > 0).sum())
        d["broad_any"] = int(((c & BROAD_BITS) > 0).sum())
        d.update(info[t])
        out["by_ticker"][t] = d
        p = ((c & PRIMARY_BITS) > 0)
        if p.any():
            g = p.groupby(yrs).sum()
            out["by_ticker_year_primary"][t] = {int(y): int(v) for y, v in g.items() if v > 0}
    bt = pd.DataFrame(out["by_ticker"]).T
    for cat, g in bt.groupby("category"):
        out["by_category"][cat] = {k: int(g[k].sum()) for k in list(BIT) + ["primary_any", "primary_excl_era", "broad_any",
                                                                              "n_days_with_open"]}
    return out


def load_mask(kind: str = "primary") -> pd.DataFrame:
    """Boolean suspect mask (union calendar x tickers). kind: primary | broad | primary_excl_era | a | c."""
    codes = pd.read_parquet(CACHE / "suspect_open.parquet")
    bits = {"primary": PRIMARY_BITS, "broad": BROAD_BITS, "primary_excl_era": 1 | 2 | 4, "a": 1, "c": 4, "d": 8,
            "a_or_broad_eqc": 1 | 16}[kind]
    return (codes & bits) > 0


def main():
    codes, info = build()
    codes.to_parquet(CACHE / "suspect_open.parquet")
    cnt = counts(codes, info)
    (CACHE / "mask_counts.json").write_text(json.dumps(cnt, indent=1))
    bt = pd.DataFrame(cnt["by_ticker"]).T
    print(bt.sort_values("primary_any", ascending=False)[["category", "n_days_with_open", "a_open_eq_close_bigmove",
                                                          "b_open_outside_range", "c_open_eq_prevclose_bigrange",
                                                          "d_unreliable_era", "primary_any", "broad_any"]].head(60).to_string())
    print(pd.DataFrame(cnt["by_category"]).T.to_string())


if __name__ == "__main__":
    sys.exit(main())
