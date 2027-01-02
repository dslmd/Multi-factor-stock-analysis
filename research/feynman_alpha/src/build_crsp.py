"""Convert the WRDS pull (src/wrds_pull.py output) into the same panel format as the Yahoo build,
so the stock-level experiments (E6-E8) can be re-run survivorship-bias-free by switching prefix
'stk' -> 'crsp'.

    python3 src/build_crsp.py --start 1990-01-01      # reads the WRDS pull from data/wrds/ (git-ignored)

Writes data/clean/crsp_ret_d.parquet (date x permno, decimal returns incl. delisting returns),
crsp_dollarvol_d.parquet, crsp_close_d.parquet, crsp_mcap_d.parquet, crsp_universe.csv
(index = permno; columns sector = FF12 name, subindustry = FF49 name, siccd).
Panels are float32; columns are permnos as strings.  A daily panel from 1990 is ~9k x 15k cells.
"""
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
SIC = ROOT / "data" / "raw" / "french" / "unz"


def sic_map(n: int) -> list[tuple[int, int, str]]:
    """Parse Siccodes{n}.txt into (lo, hi, short_name) ranges."""
    txt = (SIC / f"Siccodes{n}.txt").read_text(errors="ignore").splitlines()
    out, cur = [], None
    for line in txt:
        m = re.match(r"^\s*(\d+)\s+(\S+)\s+", line)
        if m:
            cur = m.group(2)
            continue
        m = re.match(r"^\s*(\d{4})-(\d{4})", line)
        if m and cur:
            out.append((int(m.group(1)), int(m.group(2)), cur))
    return out


def assign(sic: pd.Series, ranges) -> pd.Series:
    res = pd.Series("Other", index=sic.index, dtype=object)
    s = pd.to_numeric(sic, errors="coerce")
    for lo, hi, name in ranges:
        res[(s >= lo) & (s <= hi)] = name
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "data" / "wrds"), help="WRDS pull folder (default: data/wrds/)")
    ap.add_argument("--start", default="1990-01-01")
    a = ap.parse_args()
    files = sorted(glob.glob(str(Path(a.src) / "crsp_dsf_*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if "dlycaldt" in df.columns:  # CIZ
        df = df.rename(columns={"dlycaldt": "date", "dlyret": "ret", "dlyprc": "prc", "dlyvol": "vol"})
    else:  # legacy: merge delisting returns
        dl = pd.read_parquet(Path(a.src) / "crsp_dsedelist.parquet").rename(columns={"dlstdt": "date"})
        df = df.merge(dl[["permno", "date", "dlret"]], on=["permno", "date"], how="left")
        df["ret"] = (1 + df["ret"].fillna(0)) * (1 + df["dlret"].fillna(0)) - 1
        names = pd.read_parquet(Path(a.src) / "crsp_dsenames.parquet")
        last = names.sort_values("nameendt").groupby("permno").last()
        df["siccd"] = df["permno"].map(last["siccd"])
    df = df[df["date"] >= a.start]
    df["prc"] = df["prc"].abs()
    df["permno"] = df["permno"].astype(int).astype(str)
    piv = lambda col: df.pivot_table(index="date", columns="permno", values=col, aggfunc="last").astype("float32")
    ret = piv("ret")
    close = piv("prc")
    dvol = (close * piv("vol")).astype("float32")
    mcap = (close * piv("shrout") * 1e3).astype("float32")
    for name, x in [("ret", ret), ("close", close), ("dollarvol", dvol), ("mcap", mcap)]:
        x.index.name = "date"
        x.to_parquet(CLEAN / f"crsp_{name}_d.parquet")
        print(name, x.shape)
    sic = df.sort_values("date").groupby("permno")["siccd"].last()
    uni = pd.DataFrame({"siccd": sic})
    uni["subindustry"] = assign(uni["siccd"], sic_map(49))
    uni["sector"] = assign(uni["siccd"], sic_map(12))
    uni.index.name = "yticker"  # same index name as stk_universe.csv for drop-in use
    uni.to_csv(CLEAN / "crsp_universe.csv")
    print("universe", uni.shape, uni["sector"].value_counts().head(12).to_dict())


if __name__ == "__main__":
    main()
