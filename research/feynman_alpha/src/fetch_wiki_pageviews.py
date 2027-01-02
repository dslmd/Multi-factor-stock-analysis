#!/usr/bin/env python3
"""Wikipedia daily pageviews (Wikimedia Analytics/AQS REST API) -> data/clean/wiki_pageviews_d.parquet.

CONSENT-GATED: NOT RUN.  When this script was written (2027-01-01) the API answered HTTP 429 to the generic
User-Agent "research-script/1.0" (the "unidentified" tier, 10 requests/min, was used up on the shared egress IP).
Wikimedia's rules require an identifying User-Agent with contact details:
  * User-Agent policy: "Scripts should use an informative User-Agent string with contact information, or they may
    be blocked without notice."  https://foundation.wikimedia.org/wiki/Policy:Wikimedia_Foundation_User-Agent_Policy
  * Rate limits: "User-Agent only: Unauthenticated bot requests with a compliant User-Agent header - 200 req/min";
    "Unidentified ... - 10 req/min".  https://www.mediawiki.org/wiki/Wikimedia_APIs/Rate_limits
  * Analytics API access policy: a User-Agent "helps identify your app and ensures that system administrators can
    contact you".  https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/documentation/access-policy.html
Putting a personal contact into requests needs the user's permission, so the contact is never stored in the
repository: the User-Agent is read at run time from the environment variable WIKI_USER_AGENT (through
data_terms.wiki_user_agent(), the same rule as every other Wikipedia request of the project), and the script refuses
to download if it is unset, imitates a browser or has no contact URL or e-mail, e.g.
    WIKI_USER_AGENT='<tool name>/1.0 (<contact URL or e-mail>)' python3 src/fetch_wiki_pageviews.py
There is no command-line override.
Data licence: pageview data are CC0 1.0 (https://dumps.wikimedia.org/legal.html).

What it does: one request per article title for the whole history (daily, en.wikipedia, all-access, agent=user,
from 2015-07-01), <= 1 request per second (limit 200/min), retries with backoff, honours Retry-After, keeps one raw
JSON per title under data/raw/wikimedia/pageviews/ and only fetches the missing tail on re-runs (update mode).
Every request goes through data_terms.get_checked(): the URL and every redirect hop pass check_fetch_allowed().

Timing: a value is the number of views during UTC day t (00:00-24:00 UTC, i.e. 19:00/20:00 ET on t-1 to t).  The
API normally has day t within ~24 h after the UTC day ends; treat it as known no earlier than the US session of
t+2 (conservative) unless you record the actual publication times.

Caveats: renamed articles keep their views under each title (old titles become redirects whose later views are
counted separately), so several titles can be listed per key and are summed; 'agent=user' still contains some
automated traffic; the article list is today's list (survivorship), chosen by hand for the round-4 universe.
    python3 src/fetch_wiki_pageviews.py --selftest      # offline test of parsing / merging / building
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import datetime as dt
import json
import re
import sys
import tempfile
import time
import urllib.parse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "wikimedia" / "pageviews"
CLEAN = ROOT / "data" / "clean"
API = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/{project}/all-access/user/{title}/daily/{start}/{end}"
PROJECT = "en.wikipedia.org"
FIRST = "2015-07-01"
MIN_INTERVAL = 1.0
MAX_TRIES = 6

# key -> article titles on en.wikipedia (summed).  Stocks follow data/clean/y3_meta.csv (category 'stock').
ARTICLES: dict[str, list[str]] = {
    # stocks
    "AAPL": ["Apple_Inc."], "ADBE": ["Adobe_Inc.", "Adobe_Systems"], "AMD": ["AMD"], "AMZN": ["Amazon_(company)"],
    "ARM": ["Arm_Holdings"], "AVGO": ["Broadcom", "Broadcom_Inc."], "BA": ["Boeing"], "BRK-B": ["Berkshire_Hathaway"],
    "CLSK": ["CleanSpark"], "COIN": ["Coinbase"], "COST": ["Costco"], "CRM": ["Salesforce"], "CRWD": ["CrowdStrike"],
    "GOOGL": ["Google", "Alphabet_Inc."], "HOOD": ["Robinhood_Markets", "Robinhood_(company)"], "INTC": ["Intel"],
    "JPM": ["JPMorgan_Chase"], "LLY": ["Eli_Lilly_and_Company"], "MARA": ["MARA_Holdings", "Marathon_Digital_Holdings"],
    "META": ["Meta_Platforms", "Facebook,_Inc."], "MSFT": ["Microsoft"], "MSTR": ["Strategy_(company)", "MicroStrategy"],
    "MU": ["Micron_Technology"], "NFLX": ["Netflix"], "NVDA": ["Nvidia"], "ORCL": ["Oracle_Corporation"],
    "PLTR": ["Palantir_Technologies"], "QCOM": ["Qualcomm"], "RIOT": ["Riot_Platforms", "Riot_Blockchain"],
    "SHOP": ["Shopify"], "SMCI": ["Supermicro", "Super_Micro_Computer"], "TSLA": ["Tesla,_Inc.", "Tesla_Motors"],
    "TSM": ["TSMC"], "TXN": ["Texas_Instruments"], "UBER": ["Uber"], "UNH": ["UnitedHealth_Group"], "WMT": ["Walmart"],
    "XOM": ["ExxonMobil"],
    # crypto
    "BTC": ["Bitcoin"], "ETH": ["Ethereum"], "SOL": ["Solana_(blockchain_platform)"],
    # index / ETF / macro attention themes
    "T_SP500": ["S&P_500"], "T_NASDAQ100": ["Nasdaq-100"], "T_DJIA": ["Dow_Jones_Industrial_Average"],
    "T_RUSSELL2000": ["Russell_2000_Index"], "T_VIX": ["VIX"], "T_ETF": ["Exchange-traded_fund"],
    "T_LEVERAGED_ETF": ["Leveraged_exchange-traded_fund"], "T_STOCK_MARKET_CRASH": ["Stock_market_crash"],
    "T_BEAR_MARKET": ["Market_trend"], "T_RECESSION": ["Recession"], "T_INFLATION": ["Inflation"],
    "T_FED": ["Federal_Reserve"], "T_GOLD": ["Gold_as_an_investment"], "T_OIL": ["Price_of_oil"],
    "T_SEMICONDUCTOR": ["Semiconductor_industry"], "T_AI": ["Artificial_intelligence"],
    "T_SHORT_SQUEEZE": ["Short_squeeze"], "T_BITCOIN_ETF": ["Bitcoin_exchange-traded_fund"],
    "T_CRYPTO": ["Cryptocurrency"], "T_TREASURY": ["United_States_Treasury_security"],
}


def safe_name(title: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", title) + ".json"


def check_user_agent(ua: str | None) -> str:
    """Wikimedia User-Agent rule for this fetcher (also applied by data_terms.wiki_user_agent())."""
    if not ua:
        sys.exit("refusing to run: set WIKI_USER_AGENT to an identifying User-Agent with contact details "
                 "(see module docstring)")
    if ua.strip().lower().startswith("research-script/") or not re.search(r"@|https?://", ua):
        sys.exit("refusing to run: the User-Agent must identify the tool and include a contact URL or e-mail, "
                 "as Wikimedia's User-Agent policy requires")
    return ua


def parse_items(payload: dict) -> pd.Series:
    """AQS per-article JSON -> Series of daily views indexed by UTC date."""
    items = payload.get("items", [])
    if not items:
        return pd.Series(dtype="float64")
    idx = pd.to_datetime([it["timestamp"][:8] for it in items], format="%Y%m%d")
    return pd.Series([float(it["views"]) for it in items], index=idx).sort_index()


def merge_raw(path: Path, new: pd.Series) -> pd.Series:
    old = load_raw(path)
    s = new.combine_first(old) if len(old) else new     # newly fetched values win (late corrections)
    path.write_text(json.dumps({"views": {d.strftime("%Y-%m-%d"): v for d, v in s.items()},
                                "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}))
    return s


def load_raw(path: Path) -> pd.Series:
    if not path.exists():
        return pd.Series(dtype="float64")
    d = json.loads(path.read_text())["views"]
    return pd.Series(d, dtype="float64").rename(index=pd.Timestamp).sort_index()


def _data_terms():
    """src/data_terms.py, imported on first use (data_terms imports check_user_agent from this module)."""
    for name in ("data_terms", "src.data_terms"):
        m = sys.modules.get(name)
        if m is not None:
            return m
    src = str(Path(__file__).resolve().parent)
    if src not in sys.path:
        sys.path.insert(0, src)
    import data_terms
    return data_terms


def fetch(ua: str, end: str, keys: list[str] | None = None) -> list[dict]:
    import requests
    get_checked = _data_terms().get_checked     # every hop passes check_fetch_allowed(); the checked URL is sent
    s = requests.Session()
    s.headers.update({"User-Agent": ua, "Accept": "application/json"})
    RAW.mkdir(parents=True, exist_ok=True)
    last_t, log = 0.0, []
    for key in keys or list(ARTICLES):
        for title in ARTICLES[key]:
            path = RAW / safe_name(title)
            have = load_raw(path)
            start = FIRST if have.empty else (have.index.max() - pd.Timedelta(days=3)).strftime("%Y-%m-%d")
            if not have.empty and have.index.max() >= pd.Timestamp(end):
                log.append({"title": title, "status": "up_to_date"})
                continue
            url = API.format(project=PROJECT, title=urllib.parse.quote(title, safe=""),
                             start=start.replace("-", ""), end=end.replace("-", ""))
            status = "failed"
            for k in range(MAX_TRIES):
                wait = MIN_INTERVAL - (time.monotonic() - last_t)
                if wait > 0:
                    time.sleep(wait)
                last_t = time.monotonic()
                try:
                    r = get_checked(s, url, timeout=(20, 60))
                except requests.RequestException:
                    time.sleep(min(2 ** (k + 1), 60))
                    continue
                if r.status_code == 429 or r.status_code >= 500:
                    ra = r.headers.get("Retry-After", "")
                    time.sleep(int(ra) if ra.isdigit() else min(2 ** (k + 1), 60))
                    continue
                if r.status_code == 404:
                    status = "http_404 (no data / bad title)"
                    break
                r.raise_for_status()
                merge_raw(path, parse_items(r.json()))
                status = "ok"
                break
            log.append({"title": title, "key": key, "status": status})
            print(f"  {status:8s} {key:18s} {title}", flush=True)
    return log


def build(raw_dir: Path = RAW, out: Path = CLEAN / "wiki_pageviews_d.parquet") -> pd.DataFrame:
    cols = {}
    for key, titles in ARTICLES.items():
        parts = [load_raw(raw_dir / safe_name(t)) for t in titles]
        parts = [p for p in parts if len(p)]
        if parts:
            cols[key] = pd.concat(parts, axis=1).sum(axis=1, min_count=1)
    df = pd.DataFrame(cols).sort_index()
    df.index.name = "date_utc"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    print(f"  wrote {out} {df.shape}", flush=True)
    return df


def selftest() -> None:
    """Offline: synthetic API payloads -> raw merge -> build.  No network."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        def payload(days, base):
            return {"items": [{"project": PROJECT, "article": "X", "granularity": "daily", "access": "all-access",
                               "agent": "user", "timestamp": d.strftime("%Y%m%d00"), "views": base + i}
                              for i, d in enumerate(days)]}
        d1 = pd.date_range("2015-07-01", "2015-07-10")
        d2 = pd.date_range("2015-07-08", "2015-07-15")           # overlapping tail fetch (update mode)
        for t in ("Tesla,_Inc.", "Tesla_Motors", "Bitcoin"):
            merge_raw(td / safe_name(t), parse_items(payload(d1, 100)))
            merge_raw(td / safe_name(t), parse_items(payload(d2, 1000)))
        df = build(td, td / "out.parquet")
        assert list(df.index) == list(pd.date_range("2015-07-01", "2015-07-15")), "dates"
        assert df.loc["2015-07-01", "TSLA"] == 200 and df.loc["2015-07-08", "TSLA"] == 2000, "sum of titles / merge"
        assert df.loc["2015-07-15", "BTC"] == 1007, "tail"
        check_ok = False
        try:
            check_user_agent("research-script/1.0")
        except SystemExit:
            check_ok = True
        assert check_ok, "generic UA must be refused"
        print("selftest ok:", df.shape)


def user_agent() -> str:
    """The identifying User-Agent from WIKI_USER_AGENT (data_terms.wiki_user_agent()); exits if it is not usable."""
    wiki_user_agent = _data_terms().wiki_user_agent   # imported here: data_terms imports check_user_agent from here
    try:
        return wiki_user_agent()
    except RuntimeError as err:
        sys.exit(f"refusing to run: {err}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--end", default=(dt.date.today() - dt.timedelta(days=1)).isoformat())
    ap.add_argument("--keys", nargs="*", help="subset of ARTICLES keys")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        selftest()
        return
    if not a.build_only:
        log = fetch(user_agent(), a.end, a.keys)
        (RAW / "fetch_log.json").write_text(json.dumps(log, indent=1))
    build()


if __name__ == "__main__":
    main()
