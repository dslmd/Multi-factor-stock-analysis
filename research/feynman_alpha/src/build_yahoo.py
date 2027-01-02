"""S&P 1500 universe list from Wikipedia. The Yahoo Finance price download of round 1 is disabled.

Round 1 built data/clean/yahoo_{adjclose,close,high,low,open,volume}.parquet here (daily OHLCV 1995-2026 for the
current S&P 1500 constituents, so survivorship-biased) with the unofficial Yahoo Finance client. Section 2(d) of the
Yahoo Terms of Service forbids automated collection, so that download is disabled (src/data_terms.py,
DATA_LICENSES.md). The parquet files already on disk stay frozen where they are; later scripts read them as before.

  python3 src/build_yahoo.py                  refuses: the Yahoo Finance price download is disabled
  python3 src/build_yahoo.py --universe-only  rebuilds data/clean/universe_sp1500.csv from the three Wikipedia lists

The constituent lists are Wikipedia content (CC BY-SA 4.0: attribute Wikipedia, share derived lists under the same
licence). --universe-only needs WIKI_USER_AGENT='<tool name>/1.0 (<contact URL or e-mail>)' in the environment
(Wikimedia User-Agent policy); requests are at least 1 s apart and HTTP 429 Retry-After is honoured.
"""
import argparse
import io
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_terms import wiki_get, wiki_user_agent, yahoo_blocked  # noqa: E402

OUT = ROOT / "data/clean"
LISTS = [("SP500", "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"),
         ("SP400", "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies"),
         ("SP600", "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies")]


def build_universe(ua: str) -> pd.DataFrame:
    rows = []
    for name, url in LISTS:
        t = pd.read_html(io.StringIO(wiki_get(url, ua)))[0]
        t = t.rename(columns={"Symbol": "ticker", "Security": "name", "GICS Sector": "sector",
                              "GICS Sub-Industry": "subindustry"})
        t["index"] = name
        rows.append(t[["ticker", "name", "sector", "subindustry", "index"]])
    uni = pd.concat(rows).drop_duplicates("ticker")
    uni["yticker"] = uni["ticker"].str.replace(".", "-", regex=False)   # symbol format of the frozen price files
    OUT.mkdir(parents=True, exist_ok=True)
    uni.to_csv(OUT / "universe_sp1500.csv", index=False)
    print("universe", len(uni), uni["index"].value_counts().to_dict(), flush=True)
    return uni


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--universe-only", action="store_true",
                    help="rebuild data/clean/universe_sp1500.csv from Wikipedia (the only thing this script still does)")
    a = ap.parse_args()
    if not a.universe_only:
        yahoo_blocked("S&P 1500 daily OHLCV download in src/build_yahoo.py; the frozen data/clean/yahoo_*.parquet "
                      "files are unchanged; use --universe-only for the Wikipedia constituent list")
    build_universe(wiki_user_agent())


if __name__ == "__main__":
    main()
