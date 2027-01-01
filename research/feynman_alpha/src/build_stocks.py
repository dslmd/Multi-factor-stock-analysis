"""Clean Yahoo S&P1500 panels -> data/clean/stk_*.parquet (SURVIVORSHIP-BIASED: current constituents only)."""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / "data/clean"
ac = pd.read_parquet(C / "yahoo_adjclose.parquet")
cl = pd.read_parquet(C / "yahoo_close.parquet")
vo = pd.read_parquet(C / "yahoo_volume.parquet")
hi = pd.read_parquet(C / "yahoo_high.parquet")
lo = pd.read_parquet(C / "yahoo_low.parquet")
keep = ac.columns[ac.notna().sum() > 252]
ac, cl, vo, hi, lo = (x[keep] for x in (ac, cl, vo, hi, lo))
r = ac.pct_change(fill_method=None)
bad = (r.abs() > 0.75) | (cl.shift(1) < 2.0) | (cl < 2.0)
# isolated spike-and-revert errors
spike = (r.abs() > 0.4) & (r.shift(-1).abs() > 0.3) & (np.sign(r) != np.sign(r.shift(-1)))
bad = bad | spike | spike.shift(1, fill_value=False)
r = r.mask(bad)
r = r.loc["1995-01-04":]
dv = (cl * vo).reindex(r.index)
dv = dv.where(dv > 0)
uni = pd.read_csv(C / "universe_sp1500.csv").set_index("yticker").reindex(keep)
r.index.name = dv.index.name = "date"
r.to_parquet(C / "stk_ret_d.parquet")
dv.to_parquet(C / "stk_dollarvol_d.parquet")
cl.reindex(r.index).to_parquet(C / "stk_close_d.parquet")
((hi - lo) / cl).reindex(r.index).to_parquet(C / "stk_hlrange_d.parquet")
uni.to_csv(C / "stk_universe.csv")
print("returns", r.shape, "masked", int(bad.sum().sum()), "frac zero", float((r == 0).sum().sum() / r.notna().sum().sum()))
print(uni["sector"].value_counts().to_string())
print("subindustries", uni["subindustry"].nunique())
