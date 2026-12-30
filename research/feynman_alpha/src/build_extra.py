"""Build JKP factor panels, OSAP anomaly panels, French momentum deciles and sector-ETF returns."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from french import parse_french_csv, pick
ROOT = Path(__file__).resolve().parents[1]; RAW = ROOT / "data/raw"; C = ROOT / "data/clean"

# JKP (capped value-weighted long-short factor returns, US)
for freq in ["monthly", "daily"]:
    j = pd.read_parquet(RAW / f"jkp/usa_all_factors_{freq}_vw_cap.parquet")
    w = j.pivot_table(index="date", columns="name", values="ret", aggfunc="last")
    w.index = pd.to_datetime(w.index); w.index.name = "date"
    w.astype("float32").to_parquet(C / f"jkp_{freq[0]}.parquet")
    print("jkp", freq, w.shape, w.index.min().date(), w.index.max().date())
    if freq == "monthly":
        meta = j.groupby("name")[["direction"]].first()
        meta.to_csv(C / "jkp_meta.csv")
th = pd.read_parquet(RAW / "jkp/usa_all_themes_monthly_vw_cap.parquet")
tw = th.pivot_table(index="date", columns="name", values="ret", aggfunc="last"); tw.index = pd.to_datetime(tw.index); tw.index.name = "date"
tw.to_parquet(C / "jkp_themes_m.parquet"); print("jkp themes", tw.shape)

# OSAP
w = pd.read_parquet(RAW / "osap/PredictorLSretWide.parquet")
w["date"] = pd.to_datetime(w["date"]) + pd.offsets.MonthEnd(0)
w = w.set_index("date") / 100.0  # OSAP returns are in percent
w.to_parquet(C / "osap_ls_m.parquet"); print("osap LS", w.shape)
doc = pd.read_csv(RAW / "osap/SignalDoc.csv"); doc.to_csv(C / "osap_signaldoc.csv", index=False)
for hp in [1, 3, 6, 12]:
    h = pd.read_parquet(RAW / f"osap/PredictorAltPorts_HoldPer_{hp}.parquet")
    h = h[h["port"] == "LS"] if "LS" in set(h["port"]) else h
    p = h.pivot_table(index="date", columns="signalname", values="ret", aggfunc="last") / 100.0
    p.index = pd.to_datetime(p.index) + pd.offsets.MonthEnd(0); p.index.name = "date"
    p.to_parquet(C / f"osap_ls_hold{hp}_m.parquet"); print("osap hold", hp, p.shape)
liq = pd.read_parquet(RAW / "osap/PredictorAltPorts_LiqScreen_ME_gt_NYSE20pct.parquet")
liq = liq[liq["port"] == "LS"]
p = liq.pivot_table(index="date", columns="signalname", values="ret", aggfunc="last") / 100.0
p.index = pd.to_datetime(p.index) + pd.offsets.MonthEnd(0); p.index.name = "date"
p.to_parquet(C / "osap_ls_liq20_m.parquet"); print("osap liq-screen", p.shape)

# French momentum deciles
for f, name in [("10_Portfolios_Prior_12_2_Daily.csv", "mom10_vw_d"), ("10_Portfolios_Prior_12_2.csv", "mom10_vw_m")]:
    s = parse_french_csv(RAW / "french/unz" / f)
    df = pick(s, "Value Weight") * 0.01; df.index.name = "date"
    df.to_parquet(C / f"{name}.parquet"); print(name, df.shape)
