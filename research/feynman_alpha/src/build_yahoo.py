"""Download daily OHLCV for current S&P 1500 constituents (survivorship-biased!) from Yahoo."""
import io, time, sys
from pathlib import Path
import pandas as pd, requests, yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/yahoo"; RAW.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "data/clean"
H = {"User-Agent": "Mozilla/5.0"}
rows = []
for name, url in [("SP500", "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"),
                  ("SP400", "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies"),
                  ("SP600", "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies")]:
    t = pd.read_html(io.StringIO(requests.get(url, headers=H, timeout=30).text))[0]
    t = t.rename(columns={"Symbol": "ticker", "Security": "name", "GICS Sector": "sector", "GICS Sub-Industry": "subindustry"})
    t["index"] = name
    rows.append(t[["ticker", "name", "sector", "subindustry", "index"]])
uni = pd.concat(rows).drop_duplicates("ticker")
uni["yticker"] = uni["ticker"].str.replace(".", "-", regex=False)
uni.to_csv(OUT / "universe_sp1500.csv", index=False)
print("universe", len(uni), uni["index"].value_counts().to_dict(), flush=True)

tick = uni["yticker"].tolist()
frames = []
B = 80
for i in range(0, len(tick), B):
    batch = tick[i:i + B]
    for attempt in range(4):
        try:
            df = yf.download(batch, start="1995-01-01", end="2026-12-30", auto_adjust=False, progress=False, threads=True, group_by="column")
            break
        except Exception as e:
            print("retry", i, e, flush=True); time.sleep(10 * (attempt + 1))
    frames.append(df)
    print(f"batch {i}-{i+len(batch)} shape {df.shape}", flush=True)
    time.sleep(1.5)
full = pd.concat(frames, axis=1)
for fld in ["Adj Close", "Close", "High", "Low", "Open", "Volume"]:
    w = full[fld].copy()
    w = w.loc[:, ~w.columns.duplicated()]
    w.index.name = "date"
    w.to_parquet(OUT / f"yahoo_{fld.replace(' ', '').lower()}.parquet")
    print("saved", fld, w.shape, "non-null cols:", int(w.notna().any().sum()), flush=True)
