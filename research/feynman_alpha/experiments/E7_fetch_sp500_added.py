#!/usr/bin/env python3
"""E7 helper: S&P 500 'Date added' (Wikipedia) -> data/raw/other/sp500_date_added_wikipedia.csv.

Used only for a survivorship diagnostic: restricting current S&P 500 members to dates AFTER they joined the index
removes the 'future-inclusion' look-ahead (stocks enter the index after strong run-ups) but NOT the 'future-deletion'
bias (firms removed/delisted before 2026 are absent from the Yahoo panel).  'Date added' is the latest addition date
as reported on Wikipedia (approximate for re-added firms and spin-offs).

Source: Wikipedia, 'List of S&P 500 companies' (CC BY-SA 4.0; attribute Wikipedia, share derived lists alike).
Needs WIKI_USER_AGENT='<tool name>/1.0 (<contact URL or e-mail>)' in the environment (Wikimedia User-Agent policy);
the script refuses to run without it. One request; HTTP 429 Retry-After is honoured.
"""
import io
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_terms import wiki_get, wiki_user_agent  # noqa: E402

OUT = ROOT / "data" / "raw" / "other" / "sp500_date_added_wikipedia.csv"

if __name__ == "__main__":
    html = wiki_get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", wiki_user_agent())
    t = pd.read_html(io.StringIO(html))[0].rename(columns={"Symbol": "ticker", "Date added": "date_added"})
    t["yticker"] = t["ticker"].astype(str).str.replace(".", "-", regex=False)
    t["date_added"] = pd.to_datetime(t["date_added"], errors="coerce")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    t[["yticker", "ticker", "date_added"]].to_csv(OUT, index=False)
    print("saved", OUT, t.shape, "missing dates", int(t["date_added"].isna().sum()))
