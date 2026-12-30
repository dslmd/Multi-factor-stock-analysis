"""Build clean parquet files from raw French data."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from french import parse_french_csv, pick

RAW = Path(__file__).resolve().parents[1] / "data/raw/french/unz"
OUT = Path(__file__).resolve().parents[1] / "data/clean"
OUT.mkdir(parents=True, exist_ok=True)

def show(name, sec):
    print(f"== {name}: sections:")
    for k, v in sec.items():
        print(f"   {k[:70]!r:75s} shape={v.shape} {v.index.min()}..{v.index.max()}")

files = {
 "ind49_d": "49_Industry_Portfolios_Daily.csv",
 "ind49_m": "49_Industry_Portfolios.csv",
 "ind30_d": "30_Industry_Portfolios_Daily.csv",
 "ind17_d": "17_Industry_Portfolios_Daily.csv",
 "ind12_d": "12_Industry_Portfolios_Daily.csv",
 "me_d": "Portfolios_Formed_on_ME_daily.csv",
 "sbm25_d": "25_Portfolios_5x5_Daily.csv",
 "sbm100_d": "100_Portfolios_10x10_Daily.csv",
 "ff5_d": "F-F_Research_Data_5_Factors_2x3_daily.csv",
 "ff3_d": "F-F_Research_Data_Factors_daily.csv",
 "mom_d": "F-F_Momentum_Factor_daily.csv",
 "str_d": "F-F_ST_Reversal_Factor_daily.csv",
 "ltr_d": "F-F_LT_Reversal_Factor_Daily.csv",
 "ff5_m": "F-F_Research_Data_5_Factors_2x3.csv",
 "ff3_m": "F-F_Research_Data_Factors.csv",
 "mom_m": "F-F_Momentum_Factor.csv",
 "str_m": "F-F_ST_Reversal_Factor.csv",
}
secs = {k: parse_french_csv(RAW / f) for k, f in files.items()}
for k, s in secs.items():
    show(k, s)

# ---------- save clean (decimal returns) ----------
def save(df, name, scale=0.01):
    df = df.copy() * scale if scale else df.copy()
    df.index.name = "date"
    df.to_parquet(OUT / f"{name}.parquet")
    print(f"saved {name}: {df.shape} {df.index.min()}..{df.index.max()}")

save(pick(secs["ind49_d"], "Value Weighted"), "ind49_vw_d")
save(pick(secs["ind49_d"], "Equal Weighted"), "ind49_ew_d")
save(pick(secs["ind49_m"], "Value Weighted Returns -- Monthly"), "ind49_vw_m")
save(pick(secs["ind49_m"], "Equal Weighted Returns -- Monthly"), "ind49_ew_m")
save(pick(secs["ind49_m"], "Number of Firms"), "ind49_nfirms_m", scale=None)
save(pick(secs["ind49_m"], "Average Firm Size"), "ind49_size_m", scale=None)
for k in ["ind30_d", "ind17_d", "ind12_d"]:
    save(pick(secs[k], "Value Weighted"), k.replace("_d", "_vw_d"))
save(pick(secs["me_d"], "Value Weighted"), "me_vw_d")
save(pick(secs["me_d"], "Equal Weighted"), "me_ew_d")
save(pick(secs["sbm25_d"], "Value Weighted"), "sbm25_vw_d")
save(pick(secs["sbm25_d"], "Number of Firms"), "sbm25_nfirms_d", scale=None)
save(pick(secs["sbm25_d"], "Average Firm Size"), "sbm25_size_d", scale=None)
save(pick(secs["sbm100_d"], "Value Weighted"), "sbm100_vw_d")

# factors daily
ff3d = list(secs["ff3_d"].values())[0]
ff5d = list(secs["ff5_d"].values())[0]
momd = list(secs["mom_d"].values())[0]; momd.columns = ["UMD"]
strd = list(secs["str_d"].values())[0]; strd.columns = ["STR"]
ltrd = list(secs["ltr_d"].values())[0]; ltrd.columns = ["LTR"]
fd = ff3d.rename(columns={"Mkt-RF": "MKT"}).join(ff5d[["RMW", "CMA"]], how="left").join(momd, how="left").join(strd, how="left").join(ltrd, how="left")
fd = fd[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR", "LTR", "RF"]]
save(fd, "factors_d")
ff3m = list(secs["ff3_m"].values())[0]
ff5m = list(secs["ff5_m"].values())[0]
momm = list(secs["mom_m"].values())[0]; momm.columns = ["UMD"]
strm = list(secs["str_m"].values())[0]; strm.columns = ["STR"]
fm = ff3m.rename(columns={"Mkt-RF": "MKT"}).join(ff5m[["RMW", "CMA"]], how="left").join(momm, how="left").join(strm, how="left")
fm = fm[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR", "RF"]]
save(fm, "factors_m")
