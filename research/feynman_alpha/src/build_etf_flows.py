#!/usr/bin/env python
"""Build daily ETF shares outstanding / NAV / AUM / primary-market flow panels (prefix D1).

Run after src/fetch_etf_issuers.py (which calls this script by itself):
    python -I src/build_etf_flows.py [--start YYYY-MM-DD] [--end YYYY-MM-DD]
        [--out-dir DIR] [--compare-dir DIR] [--report-dir DIR] [--public-dir DIR]
The script reads only local files: raw issuer downloads under data/raw/etf_issuers/, the round-3
ProShares per-fund files in data/cache_N1/proshares/ (cross-check) and the previous build (revision
check). It reads no Yahoo Finance file (data-terms audit 2027-01-02, see DATA_LICENSES.md):
  * trading calendar = the rules-based NYSE calendar nyse_sessions() of src/fetch_cboe_indices.py;
    the dates on which most ProShares funds print a value are kept as a cross-check;
  * premium, NAV-vs-price and price-confirmed split checks use the issuer's own closing price where
    the issuer file has one (VanEck 'Last Trade'; manual files with a close column). ProShares, SSGA
    and Direxion files have no price, so these checks are skipped for their funds (noted per fund in
    etf_flow_meta.csv, column price_reference). Splits of SSGA funds are found from NAV, shares
    and net assets alone.
Single process, light memory (< 1 GB).

Time convention of every output panel
  Index: tz-naive DatetimeIndex = trading date on the NYSE calendar (US/Eastern).
  etf_*_d.parquet (no "_known"): value AS OF the official NAV of date t (4:00 pm ET for most
      funds; earlier for some commodity funds, for example AGQ 1:25 pm ET, UCO and BOIL 2:30 pm
      ET, GLD and GLDM the LBMA Gold Price PM, about 10:00 am ET), i.e. the issuer's own date
      stamp (Direxion: the trading day before the file's TradeDate). NOT usable at the close of
      t: issuers publish it in the evening of t (ProShares about 21:40 ET) or the night after
      (SSGA about 01:00 ET on t+1). etf_flow_meta.csv has no per-fund strike-time column yet.
  etf_*_known_d.parquet: the same numbers moved to the first trading date d on which they
      were public: d = t+1 for every issuer. ProShares / SSGA / VanEck files are posted in the
      evening of t or the night after, i.e. before the open of d; the Direxion holdings file
      stamped d is posted about 10:10 ET on d and carries shares / net assets as of the close
      of d-1. So a value in row d may be used for a decision at the close of d (all issuers)
      and at the open of d (all but Direxion); with the project convention (signal at the
      close of d, skip=1) that is look-ahead free. The last row is the next NYSE trading day
      after the newest as-of date.
  Shares and NAV are on the CURRENT split basis (like split-adjusted prices). Raw numbers
  as printed at the time: shares_raw = shares / F, nav_raw = nav * F with
  F = etf_split_factor_d. Adjusted levels embed later split decisions, so level signals
  should use AUM (dollars, basis free) or F-adjusted raw values.
  Flow (USD) on date t = (shares_t - shares_prev) * nav_t; shares_prev is the previous
  valid observation (gaps are flagged). Dividends do not create flows.

Outputs (--out-dir, default data/clean/): etf_shares_d, etf_nav_d, etf_aum_d, etf_flow_d
  (recommended: erroneous observations removed, flows bridge them), etf_flow_raw_d (every printed
  value), etf_flow_flags_d, etf_split_factor_d, etf_premium_d, the *_known_d versions of shares /
  nav / aum / flow, etf_flow_meta.csv, etf_splits.csv.
Reports: the full report goes to data/private_results/D1_data.json (--report-dir; git-ignored).
  results/D1_data.json (--public-dir) is the copy made by public_report(): raw prices, NAVs, AUM,
  share counts and index levels are dropped, and so are lists that tie a fund or a date to a
  return, a change or a raw level, and addresses on the ProShares site and on accounts.profunds.com
  (the host of the ProShares bulk files); counts, date ranges, summary statistics and check results
  are kept (other numbers rounded to 4 significant digits), and paths are relative to the project
  root. Both copies carry the attribution texts of DATA_LICENSES.md. For a test run, point
  --out-dir, --report-dir and --public-dir at a scratch folder and --compare-dir at data/clean (the
  current build).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import gc
import gzip
import io
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:          # python -I does not put the script folder on sys.path
    sys.path.insert(0, str(SRC))
from data_terms import private_path, rel as rel_path  # noqa: E402
from fetch_cboe_indices import nyse_sessions  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "etf_issuers"
CLEAN = ROOT / "data" / "clean"
RESULTS = ROOT / "results"
CACHE_N1 = ROOT / "data" / "cache_N1"

# ---------------------------------------------------------------- flags (bitmask)
FLAGS = {
    "GAP": 1,             # previous valid observation is more than one trading day earlier (flow covers the gap)
    "ROUND_TRIP": 2,      # share change > 20 % undone within <= 5 days (heartbeat / AP inventory trade or error); both legs
    "NAV_MISMATCH": 4,    # NAV daily log return differs from the issuer's close return by > 0.15 (not a split day)
    "SPLIT_DAY": 8,       # split / reverse split effective this day (values already adjusted)
    "AUM_MISMATCH": 16,   # printed TNA differs from printed shares * NAV by > 5 % (SSGA) -> BAD_OBS
    "STALE": 32,          # NAV and shares identical to the previous observation
    "EXTREME_FLOW": 64,   # |flow| > AUM of the previous observation (young funds, round trips)
    "NONPOSITIVE": 128,   # shares or NAV missing / <= 0 inside the fund's life
    "FIRST_OBS": 256,     # first valid observation of the fund (no flow)
    "PREMIUM_GT10": 512,  # |close/NAV - 1| > 10 %
    "SNAPSHOT": 1024,     # forward snapshot source (Direxion holdings file)
    "BAD_OBS": 2048,      # observation judged erroneous (AUM_MISMATCH, or round trip on an issuer-wide error day);
                          # removed from shares/aum/flow panels (flows bridge it), kept in etf_flow_raw_d
    "PREMIUM_BASIS": 4096,  # issuer close on a different basis than NAV (41-day median premium > 5 %); premium set NaN
}
# NAV_MISMATCH, PREMIUM_GT10 and PREMIUM_BASIS need a market price. Only the issuer's own close is used (VanEck,
# manual files with a close column); the round-4 build of 2027-01-01 also used Yahoo closes, no longer read.
SEVERE = FLAGS["BAD_OBS"] | FLAGS["NONPOSITIVE"]

# ---------------------------------------------------------------- static provenance
SOURCES = {
    "proshares": {
        "issuer": "ProShares (ProShare Advisors LLC)",
        "urls": ["https://accounts.profunds.com/etfdata/historical_nav.csv",
                 "https://accounts.profunds.com/etfdata/etf_splits.csv"],
        "landing_page": "https://www.proshares.com/resources/data-downloads",
        "robots": "https://accounts.profunds.com/robots.txt returns 404 (no rules). www.proshares.com/robots.txt "
                  "disallows /funds/, /product-data/, /api/ (not used).",
        "terms_url": "https://www.proshares.com/legal/terms-and-conditions",
        "terms_quotes": [
            "The content on the ProShares website is provided for information, education and non-commercial purposes only",
            "No permission is granted to sell, copy, publish, reproduce, distribute, modify, post, \"mirror\" on any server, "
            "transfer or frame, in whole or in part, any of the contents ... without the advance, express, written permission of ProShares.",
        ],
        "terms_assessment": "No clause on automated access; the files are offered on a public 'Data Downloads' page. "
                            "Personal, non-commercial research use; data must not be redistributed (data/ is not committed).",
        "content": "All current ProShares ETFs (about 165): daily NAV, prior NAV, shares outstanding (thousands), "
                   "AUM (USD), restated to the current split basis; official split list.",
        "publication": "Bulk file for date t observed with Last-Modified about 02:38 GMT on t+1 = 21:38 ET on t "
                       "(2026-12-31 data, Last-Modified Fri 01 Jan 2027 02:38:45 GMT).",
        "known_shift_trading_days": 1,
    },
    "ssga": {
        "issuer": "State Street Investment Management (SPDR ETFs)",
        "urls": ["https://www.ssga.com/library-content/products/fund-data/etfs/us/navhist-us-en-<ticker>.xlsx",
                 "https://www.ssga.com/library-content/products/fund-data/etfs/us/spdr-product-data-us-en.xlsx"],
        "landing_page": "https://www.ssga.com/us/en/intermediary/etfs/spdr-sp-500-etf-trust-spy (Fund 'NAV History' download)",
        "robots": "https://www.ssga.com/robots.txt does not disallow /library-content/products/fund-data/.",
        "terms_url": "https://www.ssga.com/us/en/footer/terms-and-conditions",
        "terms_quotes": [
            "You may not copy, reproduce, duplicate, modify, adopt or lend, sell, disseminate or otherwise transfer, in whole or "
            "in part, any of the information contained in this Site, except for the purpose of accessing the Site and producing "
            "print-outs for your own personal use",
            "(iv) allow or cause any information transmitted from State Street Investment Management's databases ... to be "
            "published, redistributed or retransmitted for other than use for or on behalf of yourself",
        ],
        "terms_assessment": "No clause on automated access; personal use only, no redistribution (data/ is not committed).",
        "content": "Current SPDR ETFs (190 files, incl. GLD and GLDM whose ssga.com fund pages link the same navhist "
                   "file): daily NAV (from inception or 2003), shares outstanding and total net assets (from 2006-05-31 "
                   "for SPY and the sector SPDRs), as printed at the time (not split-restated).",
        "publication": "navhist file for date t observed with Last-Modified 06:01 GMT on t+1 = 01:01 ET on t+1 "
                       "(SPY file with data through 2026-12-30, Last-Modified Thu 31 Dec 2026 06:01:08 GMT).",
        "known_shift_trading_days": 1,
    },
    "vaneck": {
        "issuer": "VanEck",
        "urls": ["https://www.vaneck.com/us/en/investments/<slug>/downloads/fundhistoprices/"],
        "landing_page": "https://www.vaneck.com/us/en/investments/semiconductor-etf-smh/ (Prices / 'Download' history)",
        "robots": "https://www.vaneck.com/robots.txt: 'Crawl-delay: 25' (honoured: one request per 25 s); download path not disallowed.",
        "terms_url": "https://www.vaneck.com/us/en/legal/",
        "terms_quotes": [
            "No information contained on this site may be reproduced, transmitted, displayed, distributed, published or otherwise "
            "used for commercial purposes without the prior consent of VanEck. You may, however, print or electronically store "
            "copies of the information for your own personal use.",
        ],
        "terms_assessment": "Personal storage allowed; no automated-access clause.",
        "content": "SMH, GDX, GDXJ, OIH: daily NAV, closing price, premium/discount, AUM (USD), index level; NAV restated "
                   "to the current split basis; no shares column (shares = AUM/NAV).",
        "publication": "File name carries the as-of date (e.g. SMH_asof_12_31_26); Last-Modified is recorded in manifest.jsonl. "
                       "Assumed public before the open of t+1.",
        "known_shift_trading_days": 1,
    },
    "direxion": {
        "issuer": "Direxion",
        "urls": ["https://www.direxion.com/holdings/<TICKER>.csv"],
        "landing_page": "https://www.direxion.com/ (fund page 'Holdings' download)",
        "robots": "https://www.direxion.com/robots.txt allows / for generic agents (blocks archive crawlers only).",
        "terms_url": "https://www.direxion.com/legal",
        "terms_quotes": [
            "Information contained in this website is for informational, educational and non-commercial purposes only",
        ],
        "terms_assessment": "No automated-access clause; no redistribution.",
        "content": "Daily holdings file with a 'Shares Outstanding:' header line; net assets implied by "
                   "MarketValue/HoldingsPercent. No history: forward snapshots only.",
        "publication": "File stamped TradeDate d posted about 15:10 GMT (10:10 ET) on d (SOXL 2026-12-31: Last-Modified "
                       "Thu 31 Dec 2026 15:10:37 GMT). Its net assets are those of the close of d-1: for 5 of 5 funds "
                       "checked (files stamped 2026-12-31), the implied NAV agrees within 0.02% with the NAV that the "
                       "Direxion product page shows for 2026-12-30 (the pages print 2 decimals). As-of date = d-1, "
                       "known date = d.",
        "known_shift_trading_days": 1,
    },
    "manual": {
        "issuer": "files downloaded by a person in a web browser (e.g. iShares fund 'Download' spreadsheet)",
        "urls": ["data/raw/etf_issuers/manual/ishares/<TICKER>*.xls", "data/raw/etf_issuers/manual/generic/<TICKER>.csv"],
        "terms_assessment": "BlackRock allows use of 'generally available third-party web browsers'; the script never "
                            "downloads these files itself.",
        "publication": "Not verified; assumed public before the open of t+1.",
        "known_shift_trading_days": 1,
    },
}

# etf_flow_meta.csv column publication_rule. Round-4 experiments read data/clean while this note is written
# (2027-01-02), so the file must stay byte-identical: while FREEZE_META_PUBLICATION_RULE is True, the column keeps
# the text of the previous build (read from etf_flow_meta.csv in --compare-dir) for every issuer that has one there.
# Set it to False at the next full rebuild; the column then takes SOURCES[issuer]["publication"], as the reports do.
FREEZE_META_PUBLICATION_RULE = True

# Attribution texts of DATA_LICENSES.md (sections ProShares, Direxion, "SSGA and other ETF issuers"), by issuer.
_ATTR_ISSUERS = ("Daily NAV, shares outstanding and AUM from the issuers' public fund files (State Street SPDR, "
                 "VanEck, ProShares, Direxion), used for non-commercial research and not redistributed.")
ATTRIBUTION = {
    "proshares": ("ProShares", "ProShares daily NAV/AUM files (proshares.com Data Downloads), used for non-commercial "
                               "research and not redistributed."),
    "direxion": ("Direxion", "Direxion daily holdings files, used for non-commercial research."),
    "ssga": ("SSGA and other ETF issuers", _ATTR_ISSUERS),
    "vaneck": ("SSGA and other ETF issuers", _ATTR_ISSUERS),
}

SKIPPED = [
    {"source": "iShares / BlackRock", "funds": "IWM TLT IEF EEM FXI HYG SOXX IBB IGV IJR ITA ITB EFA EWJ EWZ EWG INDA LQD SHY TIP EMB MTUM QUAL USMV VLUE IBIT ETHA SLV IYR IYT",
     "url": "https://www.blackrock.com/corporate/compliance/terms-and-conditions",
     "reason": "Terms forbid automated access: 'Use any robot, spider, intelligent agent, other automatic device, or manual "
               "process to search, monitor or copy this Website or the reports, data, information... without BlackRock's "
               "permission, provided that generally available third-party web browsers may be used without such permission'. "
               "Files downloaded by hand in a browser can be dropped in data/raw/etf_issuers/manual/ishares/."},
    {"source": "Invesco", "funds": "QQQ RSP SPLV SPHB DBC UUP FXE FXY FXB",
     "url": "https://www.invesco.com/us/en/resources/terms-of-use.html",
     "reason": "Terms forbid 'devices (including software) that are designed to provide repeated automated access to the "
               "Website' and 'any data mining, robots, or similar data gathering and extraction tools'. Invesco also "
               "publishes no shares-outstanding history file."},
    {"source": "SPDR Gold Shares (World Gold Trust Services)", "funds": "GLD (and GLDM on that site)",
     "url": "https://www.spdrgoldshares.com/terms-and-conditions/",
     "reason": "api.spdrgoldshares.com/robots.txt is 'User-agent: * Disallow: /'; terms prohibit access 'other than using "
               "the Website's navigational structure'. Not used. GLD and GLDM are nevertheless covered from ssga.com "
               "(https://www.ssga.com/us/en/intermediary/etfs/spdr-gold-shares-gld links navhist-us-en-gld.xlsx), "
               "under the ssga.com terms."},
    {"source": "GraniteShares", "funds": "NVDL CONL TSLR NVD AMDL", "url": "https://graniteshares.com/terms-and-conditions/",
     "reason": "'The use of automated tools or systems to collect data from the Website is strictly prohibited. This includes "
               "spiders, bots, web crawlers, screen scrapers...'"},
    {"source": "REX Shares / T-Rex", "funds": "MSTU MSTZ NVDX NVDQ TSLT TSLZ", "url": "https://www.rexshares.com/terms-and-conditions/",
     "reason": "Robot/spider clause ('Use any robot, spider, ... or other automatic device ... to ... copy') ; robots.txt Crawl-delay 10."},
    {"source": "Tradr ETFs", "funds": "TSLQ", "url": "https://www.tradretfs.com/termsandconditions",
     "reason": "'Systematic retrieval of content from this Website to create or compile, directly or indirectly, a collection, "
               "compilation, database or directory (whether through robots, spiders, automatic devices or manual processes)... "
               "is strictly prohibited'"},
    {"source": "USCF", "funds": "USO UNG", "url": "https://www.uscfinvestments.com/terms-of-use",
     "reason": "'You agree not to (i) use or launch any automated system, including without limitation, \"robots,\" \"spiders,\" "
               "\"offline readers,\"...'"},
    {"source": "KraneShares", "funds": "KWEB", "url": "https://kraneshares.com/robots.txt",
     "reason": "The data API path /product-json/ is disallowed in robots.txt."},
    {"source": "Grayscale", "funds": "GBTC", "url": "https://www.grayscale.com/",
     "reason": "Site answers automated clients with a bot check (HTTP 429 security checkpoint)."},
    {"source": "Defiance ETFs", "funds": "MSTX", "url": "https://www.defianceetfs.com/",
     "reason": "No downloadable NAV/shares history found (only daily premium/discount PDFs) and no terms page found."},
    {"source": "Volatility Shares", "funds": "UVIX SVIX", "url": "https://www.volatilityshares.com/",
     "reason": "No downloadable NAV/shares history file found."},
    {"source": "ARK, Vanguard, Fidelity, iPath (Barclays), Leverage Shares", "funds": "ARKK VNQ FBTC VXX 3NVD.L 3TSL.L",
     "url": "https://ark-funds.com/robots.txt (disallows /wp-content/)",
     "reason": "Not pursued: ARK data files sit under a robots-disallowed path; no shares history files located for the "
               "others within this round."},
    {"source": "SEC EDGAR (N-PORT, N-CEN, 24F-2)", "funds": "all", "url": "https://www.sec.gov/os/accessing-edgar-data",
     "reason": "EDGAR requires a User-Agent with a personal contact e-mail; skipped, needs the user's permission."},
]
# tickers of the task's priority list that belong to a skipped issuer
SKIPPED_ISSUER_OF = {}
for _s in SKIPPED:
    for _t in _s["funds"].replace("(", " ").replace(")", " ").split():
        if _t.isupper() and len(_t) <= 6:
            SKIPPED_ISSUER_OF.setdefault(_t, _s["source"])

PRIORITY = {
    "core": ["SPY", "XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY", "QQQ", "IWM", "TLT",
             "IEF", "GLD", "EEM", "FXI", "HYG", "SMH", "SOXX", "XBI", "KRE", "XOP", "GDX"],
    "leveraged": ["TQQQ", "SQQQ", "UPRO", "SPXU", "SSO", "SDS", "QLD", "QID", "SOXL", "SOXS", "TNA", "TZA", "FAS", "FAZ",
                  "TECL", "TECS", "LABU", "LABD", "SPXL", "SPXS", "NUGT", "DUST", "GUSH", "DRIP", "ERX", "ERY", "TMF",
                  "TMV", "YINN", "YANG", "UVXY", "SVXY"],
    "single_stock": ["TSLL", "TSLQ", "NVDL", "NVDU", "CONL", "MSTU", "MSTX", "AAPU"],
}

NICE_Q = np.array([2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 30, 40, 50, 100, 1.5] +
                  [1 / x for x in (2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 30, 40, 50, 100, 1.5)], dtype=float)


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg: str) -> None:
    print(f"[build_etf_flows {datetime.now(timezone.utc):%H:%M:%S}] {msg}", flush=True)


def _num(x):
    if x is None:
        return np.nan
    if isinstance(x, (int, float, np.floating)):
        return float(x)
    s = str(x).strip().replace(",", "").replace("$", "").replace("%", "")
    if s in ("", "-", "--", "N/A", "NA", "nan"):
        return np.nan
    m = re.fullmatch(r"(-?[0-9.]+)\s*([MBK]?)", s)
    if not m:
        return np.nan
    v = float(m.group(1))
    return v * {"": 1, "K": 1e3, "M": 1e6, "B": 1e9}[m.group(2)]


# ================================================================ parsers
def parse_proshares():
    p = RAW / "proshares" / "historical_nav.csv.gz"
    if not p.exists():
        return pd.DataFrame(), pd.DataFrame(), {}
    cols = ["Date", "ProShares Name", "Ticker", "NAV", "Shares Outstanding (000)", "Assets Under Management"]
    df = pd.read_csv(p, usecols=cols, dtype={"Ticker": str, "ProShares Name": str})
    arch = RAW / "proshares" / "delisted_rows.csv.gz"
    n_arch = 0
    if arch.exists():
        a = pd.read_csv(arch, usecols=cols, dtype={"Ticker": str, "ProShares Name": str})
        a = a[~a["Ticker"].isin(set(df["Ticker"]))]
        n_arch = a["Ticker"].nunique()
        for c in cols[3:]:
            a[c] = pd.to_numeric(a[c], errors="coerce")
        df = pd.concat([df, a], ignore_index=True)
    df["date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    names = df.sort_values("date").groupby("Ticker")["ProShares Name"].last().to_dict()
    nav = df["NAV"].astype(float)
    aum = df["Assets Under Management"].astype(float)
    so_rep = df["Shares Outstanding (000)"].astype(float) * 1000.0
    implied = np.where((aum > 0) & (nav > 0), aum / nav, np.nan)
    # printed shares (10-share precision on the current basis) where large and consistent with AUM/NAV,
    # otherwise AUM/NAV (printed value rounds to 0 for heavy reverse splitters)
    use_rep = (so_rep >= 1e5) & (np.abs(implied / so_rep - 1) < 1e-3)
    shares = np.where(use_rep, so_rep, np.where(np.isfinite(implied), implied, so_rep))
    out = pd.DataFrame({"date": df["date"], "ticker": df["Ticker"].str.strip().str.upper(), "issuer": "proshares",
                        "nav": nav, "shares": shares, "aum": aum, "shares_reported": so_rep, "aum_reported": aum,
                        "implied": ~use_rep})
    # official split list (ratio semantics: Forward k -> 1 old = k new; Reverse k -> k old = 1 new)
    sp = pd.DataFrame()
    spp = RAW / "proshares" / "etf_splits.csv"
    if spp.exists():
        sp = pd.read_csv(spp, dtype=str)
        sp["date"] = pd.to_datetime(sp["Date of Split"], format="%m/%d/%Y", errors="coerce")
        sp["ratio"] = pd.to_numeric(sp["Ratio"], errors="coerce")
        sp["q"] = np.where(sp["Split Type"].str.lower().str.startswith("rev"), 1.0 / sp["ratio"], sp["ratio"])
        sp["ticker"] = sp["Symbol"].str.strip().str.upper()
        sp = sp.dropna(subset=["date", "q"])[["ticker", "date", "q", "Split Type", "Ratio"]]
    return out, sp, {"names": names, "n_archived_funds": n_arch}


def _iter_xlsx_rows(p: Path):
    import warnings
    import openpyxl
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
    try:
        ws = wb[wb.sheetnames[0]]
        for row in ws.iter_rows(values_only=True):
            yield row
    finally:
        wb.close()


def _parse_date(x, fmts):
    if isinstance(x, datetime):
        return pd.Timestamp(x).normalize()
    if x is None:
        return None
    s = str(x).strip()
    for f in fmts:
        try:
            return pd.Timestamp(datetime.strptime(s, f))
        except ValueError:
            pass
    return None


def parse_ssga():
    d = RAW / "ssga" / "navhist"
    recs, names = [], {}
    for p in sorted(d.glob("*.xlsx")):
        t = p.stem.upper()
        hdr = None
        try:
            for row in _iter_xlsx_rows(p):
                if not row:
                    continue
                if hdr is None:
                    if row[0] == "Fund Name:" and len(row) > 1:
                        names[t] = str(row[1])
                    if row[0] == "Date" and "NAV" in row:
                        hdr = {k: row.index(k) for k in ("Date", "NAV", "Shares Outstanding", "Total Net Assets") if k in row}
                    continue
                dt = _parse_date(row[hdr["Date"]], ("%d-%b-%Y", "%m/%d/%Y", "%Y-%m-%d"))
                if dt is None:
                    continue
                recs.append((dt, t, _num(row[hdr["NAV"]]),
                             _num(row[hdr["Shares Outstanding"]]) if "Shares Outstanding" in hdr else np.nan,
                             _num(row[hdr["Total Net Assets"]]) if "Total Net Assets" in hdr else np.nan))
        except Exception as e:  # corrupt file: skip, reported in meta
            log(f"ssga {t}: parse error {e!r}")
    df = pd.DataFrame(recs, columns=["date", "ticker", "nav", "shares", "aum_reported"])
    df["issuer"] = "ssga"
    df["shares_reported"] = df["shares"]
    df = df.drop_duplicates(["date", "ticker"], keep="first")
    return df, {"names": names}


def parse_vaneck():
    d = RAW / "vaneck"
    recs, names, asof = [], {}, {}
    for p in sorted(d.glob("*_fundhistoprices.xlsx")):
        t = p.name.split("_")[0].upper()
        hdr = None
        for i, row in enumerate(_iter_xlsx_rows(p)):
            if not row:
                continue
            if i == 0 and row[0]:
                names[t] = str(row[0])
            if hdr is None:
                if row[0] == "Date":
                    hdr = {k: row.index(k) for k in ("Date", "NAV", "Last Trade", "AUM", "% Premium/Discount") if k in row}
                continue
            dt = _parse_date(row[hdr["Date"]], ("%m/%d/%Y", "%Y-%m-%d"))
            if dt is None:
                continue
            recs.append((dt, t, _num(row[hdr["NAV"]]), _num(row[hdr["AUM"]]),
                         _num(row[hdr["Last Trade"]]) if "Last Trade" in hdr else np.nan))
    df = pd.DataFrame(recs, columns=["date", "ticker", "nav", "aum_reported", "close_issuer"])
    df = df.drop_duplicates(["date", "ticker"], keep="first")
    df["issuer"] = "vaneck"
    df["shares"] = np.where((df["aum_reported"] > 0) & (df["nav"] > 0), df["aum_reported"] / df["nav"], np.nan)
    df["shares_reported"] = np.nan
    df["implied"] = True
    return df, {"names": names}


def parse_direxion(cal: pd.DatetimeIndex):
    base = RAW / "direxion" / "holdings"
    recs, names = [], {}
    if not base.exists():
        return pd.DataFrame(), {"names": names}
    for td_file in sorted(base.glob("*/*.csv.gz")):
        t = td_file.parent.name.upper()
        parts = td_file.name.split(".")
        if len(parts) != 3:  # intraday revision copies (TradeDate.<stamp>.csv.gz) are kept raw only
            continue
        td = pd.Timestamp(parts[0])
        with gzip.open(td_file, "rt", encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
        names[t] = lines[0].strip()
        so = _num(lines[2].split(":", 1)[1]) if lines[2].startswith("Shares Outstanding") else np.nan
        try:
            h = pd.read_csv(io.StringIO("\n".join(lines[5:])))
            mv, pct = pd.to_numeric(h["MarketValue"], errors="coerce"), pd.to_numeric(h["HoldingsPercent"], errors="coerce")
            ok = (pct.abs() > 0.5) & mv.notna()
            net = float(np.median(mv[ok] * 100.0 / pct[ok])) if ok.any() else np.nan
        except Exception:
            net = np.nan
        prev = cal[cal < td]
        if len(prev) == 0:
            continue
        asof = prev[-1]
        recs.append((asof, t, net / so if so and so > 0 else np.nan, so, net, td))
    df = pd.DataFrame(recs, columns=["date", "ticker", "nav", "shares", "aum_reported", "trade_date"])
    df["issuer"] = "direxion"
    df["shares_reported"] = df["shares"]
    return df, {"names": names}


def _parse_spreadsheetml_historical(p: Path):
    """iShares 'Download' file (SpreadsheetML 2003 XML). Returns DataFrame(date, nav, shares, close_issuer);
    close_issuer is NaN unless the sheet has a column starting with 'closing price' or 'market price'."""
    txt = p.read_bytes().decode("utf-8-sig", errors="replace")
    m = re.search(r'<(?:ss:)?Worksheet[^>]*?(?:ss:)?Name="Historical"[^>]*>(.*?)</(?:ss:)?Worksheet>', txt, re.S)
    if not m:
        return pd.DataFrame()
    rows = []
    for rm in re.finditer(r"<(?:ss:)?Row[^>]*>(.*?)</(?:ss:)?Row>", m.group(1), re.S):
        cells = [re.sub(r"<[^>]+>", "", c).strip() for c in
                 re.findall(r"<(?:ss:)?Data[^>]*>(.*?)</(?:ss:)?Data>", rm.group(1), re.S)]
        rows.append(cells)
    hdr_i = next((i for i, r in enumerate(rows) if r and r[0].strip().lower() == "as of"), None)
    if hdr_i is None:
        return pd.DataFrame()
    hdr = [h.strip().lower() for h in rows[hdr_i]]
    c_nav = next((i for i, h in enumerate(hdr) if h.startswith("nav")), None)
    c_sh = next((i for i, h in enumerate(hdr) if h.startswith("shares outstanding")), None)
    c_px = next((i for i, h in enumerate(hdr) if h.startswith(("closing price", "market price"))), None)
    recs = []
    for r in rows[hdr_i + 1:]:
        if not r:
            continue
        dt = _parse_date(r[0], ("%b %d, %Y", "%m/%d/%Y", "%Y-%m-%d", "%d-%b-%Y"))
        if dt is None:
            continue
        recs.append((dt, _num(r[c_nav]) if c_nav is not None and c_nav < len(r) else np.nan,
                     _num(r[c_sh]) if c_sh is not None and c_sh < len(r) else np.nan,
                     _num(r[c_px]) if c_px is not None and c_px < len(r) else np.nan))
    return pd.DataFrame(recs, columns=["date", "nav", "shares", "close_issuer"])


def parse_manual():
    base = RAW / "manual"
    frames = []
    for p in sorted((base / "ishares").glob("*.xls")) if (base / "ishares").exists() else []:
        t = re.match(r"[A-Za-z]+", p.name).group(0).upper()
        try:
            f = _parse_spreadsheetml_historical(p)
        except Exception as e:
            log(f"manual ishares {p.name}: {e!r}")
            continue
        if len(f):
            f["ticker"], f["issuer"] = t, "manual_ishares"
            frames.append(f)
    for p in sorted((base / "generic").glob("*.csv")) if (base / "generic").exists() else []:
        try:
            f = pd.read_csv(p)
            f.columns = [c.strip().lower() for c in f.columns]
            f = f.rename(columns={"shares_outstanding": "shares"})
            f["date"] = pd.to_datetime(f["date"])
            f["ticker"] = p.stem.upper()
            f["issuer"] = ("manual_" + f["issuer"].astype(str)) if "issuer" in f else "manual"
            if "aum" in f:
                f = f.rename(columns={"aum": "aum_reported"})
            px = next((c for c in ("close", "closing_price", "market_price") if c in f), None)
            if px:   # the issuer's own closing / market price, if the file has one (premium and price checks)
                f = f.rename(columns={px: "close_issuer"})
            frames.append(f[[c for c in ("date", "ticker", "issuer", "nav", "shares", "aum_reported", "close_issuer")
                             if c in f]])
        except Exception as e:
            log(f"manual generic {p.name}: {e!r}")
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["shares_reported"] = df["shares"]
    return df.drop_duplicates(["date", "ticker"], keep="last")


# ================================================================ calendar and issuer price reference
def direxion_last_trade_date():
    """Newest TradeDate among the saved Direxion holdings files (from the file names), or None."""
    base = RAW / "direxion" / "holdings"
    days = [p.name.split(".")[0] for p in base.glob("*/*.csv.gz") if len(p.name.split(".")) == 3] if base.exists() else []
    return pd.Timestamp(max(days)) if days else None


def trading_calendar(long_df: pd.DataFrame, extend_to=None):
    """NYSE sessions from the rules-based calendar nyse_sessions() in src/fetch_cboe_indices.py, from the first to
    the last issuer date, or to `extend_to` if later (the newest Direxion TradeDate, so that a Direxion-only daily
    run maps TradeDate d to the session before d). The ProShares consensus dates (>= 60 % of the trailing 20-day
    maximum fund count) are a cross-check only. Until 2027-01-02 the calendar was the Yahoo SPY dates (no longer
    read, Yahoo Finance terms) plus consensus dates after them."""
    ps = long_df[long_df["issuer"] == "proshares"]
    cnt = ps.groupby("date").size()
    cons = cnt.index[cnt >= 0.6 * cnt.rolling(20, min_periods=1).max()] if len(cnt) else pd.DatetimeIndex([])
    cons = cons[cons.dayofweek < 5]
    start, end = pd.Timestamp(long_df["date"].min()), pd.Timestamp(long_df["date"].max())
    if extend_to is not None and pd.Timestamp(extend_to) > end:
        end = pd.Timestamp(extend_to)
    cal = pd.DatetimeIndex(nyse_sessions(start, end)).astype(long_df["date"].dtype)
    diag = {"source": "nyse_sessions() in src/fetch_cboe_indices.py (rules-based NYSE holidays plus the special "
                      "closures listed there; add new unscheduled closures there)",
            "first": str(cal.min().date()), "last": str(cal.max().date()), "n_sessions": int(len(cal)),
            "issuer_consensus_last": str(cons.max().date()) if len(cons) else None,
            "issuer_consensus_dates_not_nyse_sessions": [str(x.date()) for x in cons.difference(cal)],
            "nyse_sessions_missing_in_proshares_after_2007": [str(x.date()) for x in
                                                             cal[(cal >= "2007-01-01") & (cal <= cnt.index.max())].difference(cnt.index)][:50] if len(cnt) else [],
            "note": "both cross-check lists should be empty; a consensus date that is not a session means a closure "
                    "missing from the calendar rules, a session without ProShares values means an unscheduled closure "
                    "or a gap in the ProShares file"}
    return cal, diag


def issuer_close_returns(close_iss: pd.DataFrame) -> pd.DataFrame:
    """Log return of the issuer's own closing price between consecutive printed closes (NaN across gaps)."""
    c = close_iss.where(close_iss > 0)
    return np.log(c / c.shift(1))


# ================================================================ split detection (issuers that print raw values)
def detect_splits(nav: pd.Series, shares: pd.Series, aum: pd.Series, ref: pd.Series | None, unlevered: bool = True):
    """Return list of (date, q, how) with q = new shares per old share (2 = 2-for-1, 0.25 = 1-for-4).
    A NAV move of more than 40 % must sit within 0.15 (log) of a round split ratio and be confirmed by
    (a) the return of the issuer's own closing price (`ref`; None when the issuer prints no price): a raw
    close that moved with NAV or a split-adjusted close that did not jump, or (b) a share jump of the
    same ratio with continuous net assets, or (c) for unlevered funds only, a move of more than 80 %
    within 0.06 of the ratio (an unlevered ETF cannot move that much in a day). (b) and (c) use NAV,
    shares and net assets only. Until 2027-01-02 `ref` was the Yahoo split-adjusted return (no longer read)."""
    v = pd.DataFrame({"nav": nav, "sh": shares, "aum": aum}).dropna(subset=["nav"])
    v = v[v["nav"] > 0]
    if len(v) < 3:
        return []
    rn = np.log(v["nav"] / v["nav"].shift(1))
    rs = np.log(v["sh"] / v["sh"].shift(1))
    ra = np.log(v["aum"] / v["aum"].shift(1))
    out = []
    for dt in rn.index[rn.abs() > np.log(1.4)]:
        k = float(np.exp(-rn[dt]))
        j = int(np.argmin(np.abs(np.log(NICE_Q) - np.log(k))))
        q = float(NICE_Q[j])
        dev = abs(np.log(k / q))
        if dev > 0.15:
            continue
        # issuer close on either basis: raw close moved with NAV, or split-adjusted close did not jump
        ok_ref = ref is not None and dt in ref.index and np.isfinite(ref.get(dt, np.nan)) and \
            min(abs(rn[dt] - ref[dt]), abs(rn[dt] + np.log(q) - ref[dt])) < 0.12
        ok_sh = np.isfinite(rs.get(dt, np.nan)) and abs(rs[dt] - np.log(q)) < 0.2 and \
            (not np.isfinite(ra.get(dt, np.nan)) or abs(ra[dt]) < 0.2)
        ok_big = unlevered and abs(rn[dt]) > np.log(1.8) and dev < 0.06
        if ok_ref or ok_sh or ok_big:
            out.append((dt, q, "issuer_close_return" if ok_ref else ("share_jump" if ok_sh else "round_ratio_unlevered")))
    return out


def factor_from_splits(index: pd.DatetimeIndex, splits) -> pd.Series:
    """F_t = prod of q over splits effective after t (shares_adj = shares_raw * F)."""
    f = pd.Series(1.0, index=index)
    for dt, q, *_ in splits:
        f[index < dt] *= q
    return f


def next_trading_day(d: pd.Timestamp) -> pd.Timestamp:
    """First NYSE session after d (same rules-based calendar as trading_calendar; special closures that are not
    yet listed in src/fetch_cboe_indices.py cannot be foreseen)."""
    nxt = nyse_sessions(d + pd.Timedelta(days=1), d + pd.Timedelta(days=20))
    return pd.Timestamp(nxt[0]).as_unit(pd.Timestamp(d).unit)


def snap_implied_shares(S: pd.DataFrame, NAV: pd.DataFrame, implied: pd.DataFrame, F: pd.DataFrame) -> pd.DataFrame:
    """Shares derived as AUM/NAV carry rounding noise from the printed NAV (4 decimals on the basis of the
    day, i.e. relative 5e-5 / NAV_raw with NAV_raw = NAV * F) and the printed AUM (<= 0.5 USD). Where the
    change from the previous observation is below 3x that bound the previous value is carried (no flow).
    The bound is a few shares for large funds and tiny fractions of a restated share for heavy reverse
    splitters, far below any creation unit."""
    out = S.copy()
    for c in S.columns:
        m = implied[c].fillna(False).to_numpy() if c in implied.columns else np.zeros(len(S), bool)
        if not m.any():
            continue
        s = S[c].to_numpy(dtype=float).copy()
        nv = NAV[c].to_numpy(dtype=float)
        nv_raw = nv * F[c].to_numpy(dtype=float)
        prev = np.nan
        for i in range(len(s)):
            if not np.isfinite(s[i]) or s[i] <= 0:
                continue
            if m[i] and np.isfinite(prev) and nv[i] > 0 and nv_raw[i] > 0:
                rel = max(5e-5 / nv_raw[i], 1e-9) + 0.5 / (s[i] * nv[i])
                if abs(s[i] - prev) < 3.0 * s[i] * rel:
                    s[i] = prev
            prev = s[i]
        out[c] = s
    return out


# ================================================================ flags
def spike_reversal_mask(ls: pd.DataFrame, thr: float = 0.2, maxlag: int = 5) -> dict:
    """Round trips in log shares: a change |d| > thr undone (to within 25 %) within j <= maxlag valid
    observations with little change in between. Returns boolean frames 'all' (jump day .. return
    day) and 'start' (jump day), and 'interior_rows' = {ticker: {jump date: positional rows of the
    shifted observations (jump day .. day before the return)}}."""
    allm = np.zeros(ls.shape, dtype=bool)
    start = np.zeros(ls.shape, dtype=bool)
    interior = {}
    for jc, c in enumerate(ls.columns):
        interior[c] = {}
        col = ls[c].to_numpy()
        ok = np.where(np.isfinite(col))[0]
        if len(ok) < 3:
            continue
        d = np.diff(col[ok])  # d[k] arrives at observation ok[k+1]
        k, n = 0, len(d)
        while k < n:
            hit = False
            if abs(d[k]) > thr:
                for j in range(1, maxlag + 1):
                    if k + j >= n:
                        break
                    if abs(d[k + j]) > thr and abs(d[k] + d[k + j]) < 0.25 * abs(d[k]) and \
                            abs(np.sum(d[k + 1:k + j])) < 0.25 * abs(d[k]):
                        allm[ok[k + 1:k + j + 2], jc] = True
                        start[ok[k + 1], jc] = True
                        interior[c][ls.index[ok[k + 1]]] = ok[k + 1:k + j + 1]
                        k += j + 1
                        hit = True
                        break
            if not hit:
                k += 1
    return {"all": pd.DataFrame(allm, index=ls.index, columns=ls.columns),
            "start": pd.DataFrame(start, index=ls.index, columns=ls.columns), "interior_rows": interior}


# ================================================================ main build
def build(args):
    t0 = datetime.now(timezone.utc)
    ps, ps_splits, ps_info = parse_proshares()
    ss, ss_info = parse_ssga()
    ve, ve_info = parse_vaneck()
    man = parse_manual()
    pre = pd.concat([x for x in (ps, ss, ve, man) if len(x)], ignore_index=True)
    cal, cal_diag = trading_calendar(pre, extend_to=direxion_last_trade_date())
    dx, dx_info = parse_direxion(cal)
    long = pd.concat([x for x in (pre, dx) if len(x)], ignore_index=True)
    long["ticker"] = long["ticker"].astype(str).str.upper()
    names = {**ss_info["names"], **ve_info["names"], **dx_info.get("names", {}), **ps_info.get("names", {})}
    log(f"parsed rows: proshares={len(ps)} ssga={len(ss)} vaneck={len(ve)} direxion={len(dx)} manual={len(man)}")

    if "implied" in long.columns:
        long["implied"] = long["implied"].map({True: 1.0, False: 0.0})
    # ---- one issuer per ticker (ProShares > SSGA > VanEck > manual > Direxion snapshots)
    pri = {"proshares": 0, "ssga": 1, "vaneck": 2, "direxion": 4}
    long["pri"] = long["issuer"].map(pri).fillna(3)
    first_iss = long.sort_values("pri").groupby("ticker")["issuer"].first()
    long = long[long["issuer"] == long["ticker"].map(first_iss)]
    # ---- drop non-trading days (weekend / holiday carry-forward rows)
    nontrading = long[~long["date"].isin(cal)]
    nontrading_stats = nontrading.groupby("issuer").size().to_dict()
    long = long[long["date"].isin(cal)]

    long = long.drop_duplicates(["date", "ticker"], keep="first").set_index(["date", "ticker"]).sort_index()
    cal_w = cal[(cal >= long.index.get_level_values(0).min()) & (cal <= long.index.get_level_values(0).max())]

    def wide(col, tick_=None):
        if col not in long.columns:
            return pd.DataFrame(np.nan, index=cal_w, columns=tick_ if tick_ is not None else [])
        w = pd.to_numeric(long[col], errors="coerce").unstack("ticker").reindex(cal_w)
        return w if tick_ is None else w.reindex(columns=tick_)

    NAV0 = wide("nav")
    idx, tick = NAV0.index, NAV0.columns
    SH0, AUMR, SHR = wide("shares", tick), wide("aum_reported", tick), wide("shares_reported", tick)
    IMPL = wide("implied", tick).fillna(0) > 0
    CLOSE_ISS = wide("close_issuer", tick)
    del long, pre, ps, ss, man, dx
    gc.collect()
    issuer = first_iss.reindex(tick)
    # price reference = the issuer's own closing price only (VanEck 'Last Trade', manual files with a close column);
    # funds without one skip the premium, NAV-vs-price and price-confirmed split checks
    close_all = CLOSE_ISS.where(CLOSE_ISS > 0)
    ref_ret = issuer_close_returns(CLOSE_ISS)
    price_funds = [t for t in tick if close_all[t].notna().any()]

    # ---- split factors
    F = pd.DataFrame(1.0, index=idx, columns=tick)
    split_rows = []
    for t in tick:
        if issuer[t] == "proshares":
            sp = ps_splits[ps_splits["ticker"] == t] if len(ps_splits) else pd.DataFrame()
            for _, r in sp.iterrows():
                split_rows.append({"ticker": t, "date": r["date"], "q": r["q"], "source": "proshares_official",
                                   "note": f"{r['Split Type']} {r['Ratio']}; history already restated by ProShares"})
                F.loc[idx < r["date"], t] *= r["q"]
        elif issuer[t] in ("ssga",) or str(issuer[t]).startswith("manual"):
            ref = ref_ret[t] if t in price_funds else None
            sps = detect_splits(NAV0[t], SH0[t], AUMR[t], ref, unlevered=True)
            for dt, q, how in sps:
                split_rows.append({"ticker": t, "date": dt, "q": q, "source": "detected",
                                   "note": f"NAV ratio matched a round split ratio; confirmed by {how}"})
            if sps:
                F[t] = factor_from_splits(idx, sps)
        # vaneck: history already restated by VanEck to the current split basis; direxion: raw snapshots (F=1)
    SH0 = snap_implied_shares(SH0, NAV0, IMPL, F)
    restated = issuer.isin(["proshares", "vaneck"])
    NAV = NAV0.copy()
    SH = SH0.copy()
    raw_cols = [t for t in tick if not restated[t]]
    NAV[raw_cols] = NAV0[raw_cols] / F[raw_cols]
    SH[raw_cols] = SH0[raw_cols] * F[raw_cols]

    # ---- flags (numpy bitmask, aligned to idx x tick)
    fl = np.zeros((len(idx), len(tick)), dtype=np.int32)

    def setf(mask, bit):
        m = mask.reindex(index=idx, columns=tick).fillna(False).to_numpy(dtype=bool)
        fl[m] |= bit

    def hasf(bit):
        return pd.DataFrame((fl & bit) > 0, index=idx, columns=tick)

    nav_ok = (NAV > 0) & NAV.notna()
    valid_raw = (SH > 0) & nav_ok & SH.notna()
    life_first = valid_raw.apply(lambda s: s.idxmax() if s.any() else None)
    life_last = valid_raw.apply(lambda s: s[::-1].idxmax() if s.any() else None)
    in_life = pd.DataFrame(False, index=idx, columns=tick)
    for t in tick:
        if life_first[t] is not None:
            in_life.loc[life_first[t]:life_last[t], t] = True
    setf(in_life & ~valid_raw, FLAGS["NONPOSITIVE"])
    ls_raw = np.log(SH.where(valid_raw))
    rt = spike_reversal_mask(ls_raw)          # ROUND_TRIP: jump + return (both legs), interior = shifted obs
    setf(rt["all"], FLAGS["ROUND_TRIP"])
    aum_rep_ratio = (AUMR / (SH0 * NAV0)).where(valid_raw & (AUMR > 0))
    aum_check_cols = [t for t in tick if issuer[t] in ("ssga",) or str(issuer[t]).startswith("manual")]
    aum_mis = ((aum_rep_ratio[aum_check_cols] - 1).abs() > 0.05).reindex(columns=tick, fill_value=False)
    setf(aum_mis, FLAGS["AUM_MISMATCH"])
    # issuer-wide error days: on one date many funds of an issuer print inconsistent TNA and/or share
    # counts that jump and return (e.g. SSGA 2014-10-07). Needs >= 3 TNA inconsistencies where TNA is
    # printed, or >= 30 % of the issuer's funds with simultaneous round trips where it is not.
    err_days = {}
    start_rt = rt["start"]
    for iss in sorted(set(issuer.dropna())):
        cols = [t for t in tick if issuer[t] == iss]
        n_act = valid_raw[cols].sum(axis=1)
        n_rt = start_rt[cols].sum(axis=1)
        n_am = aum_mis[cols].sum(axis=1)
        has_tna = iss == "ssga" or (str(iss).startswith("manual") and bool(AUMR[cols].notna().values.any()))
        if has_tna:
            days = n_act.index[(n_rt + n_am >= 5) & (n_rt + n_am >= 0.15 * n_act) & (n_am >= 3)]
        else:
            days = n_act.index[(n_rt >= 5) & (n_rt >= 0.30 * n_act)]
        err_days[iss] = [str(d.date()) for d in days]
        for d in days:
            for t in cols:
                if start_rt.at[d, t]:
                    fl[rt["interior_rows"][t][d], tick.get_loc(t)] |= FLAGS["BAD_OBS"]
    setf(aum_mis, FLAGS["BAD_OBS"])
    bad = hasf(FLAGS["BAD_OBS"]) | hasf(FLAGS["NONPOSITIVE"])
    valid = valid_raw & ~bad
    AUM = SH * NAV
    # previous valid observation and gap length (in trading days)
    pos = pd.DataFrame(np.arange(len(idx))[:, None].repeat(len(tick), 1).astype(float), index=idx, columns=tick).where(valid)
    prev_pos = pos.ffill().shift(1)
    setf(((pos - prev_pos) > 1) & valid, FLAGS["GAP"])
    first_obs = valid & prev_pos.isna()
    setf(first_obs, FLAGS["FIRST_OBS"])
    ls = np.log(SH.where(valid))
    dls = (ls - ls.ffill().shift(1)).where(valid)
    SHp = SH.where(valid).ffill().shift(1)
    NAVp = NAV.where(valid).ffill().shift(1)
    flow = ((SH - SHp) * NAV).where(valid & ~first_obs)
    SHp_raw = SH.where(valid_raw).ffill().shift(1)
    flow_raw = ((SH - SHp_raw) * NAV).where(valid_raw & SHp_raw.notna())
    setf(valid & (SH == SHp) & (NAV == NAVp), FLAGS["STALE"])
    aum_prev = AUM.where(valid).ffill().shift(1)
    setf((flow.abs() > aum_prev) & flow.notna(), FLAGS["EXTREME_FLOW"])
    col_pos = {t: j for j, t in enumerate(tick)}
    for r in split_rows:
        if r["date"] in idx:
            fl[idx.get_loc(r["date"]), col_pos[r["ticker"]]] |= FLAGS["SPLIT_DAY"]
    dx_cols = [t for t in tick if issuer[t] == "direxion"]
    setf(valid_raw[dx_cols], FLAGS["SNAPSHOT"])
    # premium vs the issuer's own close and NAV-vs-price return mismatch. The issuer close is taken to be on
    # the basis of the issuer's NAV: restated for VanEck, raw for SSGA / manual files (scaled by F like NAV).
    close_b = close_all.copy()
    close_b[raw_cols] = close_all[raw_cols] / F[raw_cols]
    prem = (close_b / NAV - 1).where(nav_ok)
    # close on another basis than NAV (e.g. a split-adjusted close in a manual file, or a spin-off treated as a
    # price adjustment): a 41-day centred median premium beyond 5 % -> premium unusable there
    basis = prem.rolling(41, center=True, min_periods=10).median().abs() > 0.05
    setf(basis & prem.notna(), FLAGS["PREMIUM_BASIS"])
    prem_basis_days = basis.sum()
    prem = prem.where(~basis)
    setf((prem.abs() > 0.10) & prem.notna(), FLAGS["PREMIUM_GT10"])
    NAVp_any = NAV.where(nav_ok).ffill().shift(1)
    rn = np.log(NAV.where(nav_ok) / NAVp_any)
    rc = np.log(close_b / close_b.ffill().shift(1))
    split_day = hasf(FLAGS["SPLIT_DAY"])
    setf(((rn - rc).abs() > 0.15) & rn.notna() & rc.notna() & ~split_day & ~hasf(FLAGS["PREMIUM_BASIS"]),
         FLAGS["NAV_MISMATCH"])
    flags = pd.DataFrame(fl, index=idx, columns=tick)
    severe = (flags & SEVERE) > 0

    # ---- trim window
    st = pd.Timestamp(args.start) if args.start else idx.min()
    en = pd.Timestamp(args.end) if args.end else idx.max()
    win = (idx >= st) & (idx <= en)

    panels = {"etf_shares_d": SH.where(valid), "etf_nav_d": NAV.where(nav_ok), "etf_aum_d": AUM.where(valid),
              "etf_flow_d": flow, "etf_flow_raw_d": flow_raw, "etf_flow_flags_d": flags,
              "etf_split_factor_d": F.where(in_life | nav_ok), "etf_premium_d": prem}
    # known panels: move each value to the next NYSE trading day; one extra row (the next
    # trading day after the last as-of date) so the newest values are usable live.
    nxt = next_trading_day(idx[win][-1]) if win.any() else None
    known = {}
    for k in ("etf_shares_d", "etf_nav_d", "etf_aum_d", "etf_flow_d"):
        v = panels[k]
        if nxt is not None and idx[win][-1] == idx[-1]:
            v = v.reindex(idx.append(pd.DatetimeIndex([nxt])))
        known[k[:-2] + "_known_d"] = v.shift(1)

    # ---- revision check vs previous build (basis-free: AUM and flow)
    out_dir = Path(args.out_dir) if args.out_dir else CLEAN
    cmp_dir = Path(args.compare_dir) if args.compare_dir else out_dir
    revisions = {}
    for k in ("etf_aum_d", "etf_flow_d"):
        p = cmp_dir / f"{k}.parquet"
        if p.exists():
            old = pd.read_parquet(p)
            new = panels[k]
            ci = old.index.intersection(new.index)
            cc = old.columns.intersection(new.columns)
            a, b = old.loc[ci, cc], new.loc[ci, cc]
            both = a.notna() & b.notna()
            tol = 1e-6 * np.maximum(a.abs(), 1.0) + (1.0 if k == "etf_flow_d" else 0.0)
            changed = both & ((a - b).abs() > tol)
            appeared = a.isna() & b.notna()
            vanished = a.notna() & b.isna()
            top = changed.sum().sort_values(ascending=False)
            revisions[k] = {"cells_compared": int(both.values.sum()), "cells_changed": int(changed.values.sum()),
                            "cells_new_in_overlap": int(appeared.values.sum()), "cells_removed": int(vanished.values.sum()),
                            "top_changed_tickers": {t: int(v) for t, v in top[top > 0].head(10).items()},
                            "last_dates_changed": [str(x.date()) for x in changed.index[changed.any(axis=1)][-5:]]}
    # ---- write panels
    out_dir.mkdir(parents=True, exist_ok=True)

    def wparq(df, name):
        keep = (df.index >= st) & (df.index <= (nxt if (name.endswith("_known_d") and nxt is not None and en >= idx[-1]) else en))
        df = df.loc[keep].copy()
        df = df.loc[:, df.notna().any()] if name != "etf_flow_flags_d" else df.loc[:, (df != 0).any()]
        df.index.name = "date"
        df.columns.name = "ticker"
        tmp = out_dir / f".{name}.parquet.tmp"
        df.to_parquet(tmp)
        tmp.replace(out_dir / f"{name}.parquet")
        nn = df.notna().sum() if name != "etf_flow_flags_d" else (df != 0).sum()
        return {"n_instruments": int((nn > 0).sum()), "start": str(df.index.min().date()) if len(df) else None,
                "end": str(df.index.max().date()) if len(df) else None, "non_missing_cells": int(nn.sum()),
                "shape": list(df.shape)}

    written = {}
    for k, v in {**panels, **known}.items():
        written[k] = wparq(v, k)
    del known
    gc.collect()
    sp_df = pd.DataFrame(split_rows)
    if len(sp_df):
        sp_df = sp_df.sort_values(["ticker", "date"])
    tmp = out_dir / ".etf_splits.csv.tmp"
    sp_df.to_csv(tmp, index=False)
    tmp.replace(out_dir / "etf_splits.csv")
    log(f"panels written: {len(tick)} funds, {idx.min().date()}..{idx.max().date()}")

    # ================================================================ checks and tests
    checks = {}
    checks["calendar"] = cal_diag
    issuers_all = sorted(set(issuer.dropna()))
    checks["price_reference"] = {
        "source": "the issuer's own closing price only (VanEck 'Last Trade'; manual files with a close column)",
        "funds_with_issuer_price": len(price_funds),
        "funds_with_issuer_price_by_issuer": {i: sum(1 for t in price_funds if issuer[t] == i) for i in issuers_all},
        "funds_without_price_by_issuer": {i: sum(1 for t in tick if issuer[t] == i and t not in price_funds)
                                          for i in issuers_all},
        "skipped_for_funds_without_price": ["premium (etf_premium_d)", "flags PREMIUM_GT10, PREMIUM_BASIS, NAV_MISMATCH",
                                            "price-confirmed split check (share-jump and round-ratio checks still run)",
                                            "order-lag tests on premia"],
        "note": "ProShares, SSGA and Direxion files print no market price, so these checks are skipped for their "
                "funds (column price_reference in etf_flow_meta.csv). Until 2027-01-02 Yahoo closes filled this "
                "role; they are no longer read (Yahoo Finance terms, see DATA_LICENSES.md)."}
    checks["nontrading_rows_dropped"] = {k: int(v) for k, v in nontrading_stats.items()}
    # ProShares: shares from AUM/NAV vs reported (000) column
    ps_cols = [t for t in tick if issuer[t] == "proshares"]
    rep = SHR[ps_cols]
    big = rep > 1e5
    rel = ((SH0[ps_cols] - rep).abs() / rep).where(big & valid[ps_cols])
    checks["proshares_shares_aum_over_nav_vs_reported"] = {
        "cells_with_reported_gt_100k": int(big.values.sum()),
        "median_abs_rel_diff": float(np.nanmedian(rel.values)) if big.values.any() else None,
        "share_of_cells_rel_diff_gt_1pct": float(np.nanmean((rel > 0.01).values[big.values])) if big.values.any() else None,
        "note": "ProShares prints shares in thousands (restated to the current split basis, tiny for heavy reverse "
                "splitters); shares = AUM/NAV is used instead."}
    # split continuity: no residual jumps on official split days
    resid = []
    for r in split_rows:
        t, dt = r["ticker"], r["date"]
        if dt in idx and t in tick and valid.loc[dt, t]:
            resid.append({"ticker": t, "date": str(dt.date()), "q": r["q"],
                          "dlog_shares_adj": None if pd.isna(dls.loc[dt, t]) else round(float(dls.loc[dt, t]), 4),
                          "dlog_nav_adj": None if pd.isna(rn.loc[dt, t]) else round(float(rn.loc[dt, t]), 4),
                          "issuer_close_dlog": None if pd.isna(rc.loc[dt, t]) else round(float(rc.loc[dt, t]), 4)})
    rdf = pd.DataFrame(resid)

    def abs_buckets(col):
        """Number of split events by bucket of |col| (the public copy shows these counts, not the events)."""
        a = pd.to_numeric(rdf[col], errors="coerce").abs() if len(rdf) else pd.Series(dtype=float)
        edges = [(0.0, 0.01, "< 0.01"), (0.01, 0.05, "0.01-0.05"), (0.05, 0.1, "0.05-0.1"), (0.1, 0.35, "0.1-0.35"),
                 (0.35, np.inf, ">= 0.35")]
        out = {lab: int(((a >= lo) & (a < hi)).sum()) for lo, hi, lab in edges}
        out["missing"] = int(a.isna().sum())
        return out

    checks["split_days"] = {
        "n_split_events_in_data": int(len(rdf)),
        "n_with_abs_dlog_shares_gt_0.35": int((rdf["dlog_shares_adj"].abs() > 0.35).sum()) if len(rdf) else 0,
        "n_with_abs_dlog_nav_minus_issuer_close_gt_0.1": int(((rdf["dlog_nav_adj"] - rdf["issuer_close_dlog"]).abs() > 0.1).sum()) if len(rdf) else 0,
        "n_by_abs_dlog_shares_adj": abs_buckets("dlog_shares_adj"),
        "n_by_abs_dlog_nav_adj": abs_buckets("dlog_nav_adj"),
        # private copy only: public_report() drops this list (one-day changes of single funds)
        "worst": rdf.assign(a=rdf["dlog_shares_adj"].abs()).sort_values("a", ascending=False).head(8).drop(columns="a").to_dict("records") if len(rdf) else [],
    }
    # residual unexplained jumps anywhere (possible missed splits)
    jump = (dls.abs() > np.log(1.8)) & ((rn.abs() > np.log(1.8)) | rn.isna())
    jl = []
    for i, j in zip(*np.where(jump.to_numpy())):
        d, t = idx[i], tick[j]
        jl.append((str(d.date()), t, round(float(dls.iat[i, j]), 3), None if pd.isna(rn.iat[i, j]) else round(float(rn.iat[i, j]), 3)))
    checks["unexplained_joint_share_nav_jumps_gt_log1.8"] = {"n": len(jl), "examples": jl[:15]}
    # premium consistency (issuer NAV vs the issuer's own close on the same split basis)
    pm = prem.abs().median()
    roll = prem.abs().rolling(20, min_periods=10).median()
    bad_windows = (roll > 0.05).sum()
    checks["premium_vs_issuer_close"] = {
        "n_funds_with_price": int(prem.notna().any().sum()),
        "median_abs_premium_by_issuer": {i: float(pm[[t for t in tick if issuer[t] == i and t in pm.index]].median())
                                         for i in issuer.unique() if any(issuer == i)},
        "funds_with_20d_median_abs_premium_gt_5pct_days_after_basis_fix": {t: int(v) for t, v in bad_windows[bad_windows > 0].sort_values(ascending=False).head(20).items()},
        "premium_basis_mismatch_days": {t: int(v) for t, v in prem_basis_days[prem_basis_days > 0].sort_values(ascending=False).items()},
        "note": "Close = the issuer's own closing price (VanEck; manual files with a close column); funds without "
                "one have no premium. Large persistent premia reveal basis differences (PREMIUM_BASIS cells are set "
                "to NaN)."}
    checks["issuer_wide_error_days"] = err_days
    if aum_check_cols:
        rr = aum_rep_ratio[aum_check_cols]
        checks["ssga_tna_vs_nav_times_shares"] = {
            "cells": int(rr.notna().values.sum()), "share_abs_dev_gt_0.5pct": float(np.nanmean((rr - 1).abs().values > 0.005)),
            "share_abs_dev_gt_5pct": float(np.nanmean((rr - 1).abs().values > 0.05)),
            "max_ratio": float(np.nanmax(rr.values)), "min_ratio": float(np.nanmin(rr.values))}
    # flags summary
    fsum = {k: int(((flags & v) > 0).values.sum()) for k, v in FLAGS.items()}
    checks["flag_counts"] = fsum
    # creation-unit granularity of raw share changes
    cu = {}
    for t in tick:
        if issuer[t] == "proshares":
            raw = SHR[t] / F[t]
        elif issuer[t] in ("ssga", "direxion") or str(issuer[t]).startswith("manual"):
            raw = SH0[t]
        else:
            raw = SH0[t]  # vaneck implied
        d = raw.where(valid[t]).dropna().diff().dropna()
        d = d[d.abs() > 50]
        if len(d) < 30:
            continue
        best = None
        for u in (100000, 50000, 25000, 20000, 10000, 5000, 2500, 1000):
            share = float(np.mean(np.abs(d / u - np.round(d / u)) * u < 11))
            if share >= 0.9:
                best = (u, share)
                break
        cu[t] = {"unit": best[0] if best else None, "share_multiple": round(best[1], 3) if best else None, "n_changes": int(len(d))}
    checks["creation_unit_granularity"] = {
        "by_issuer": {i: pd.Series({t: v["unit"] for t, v in cu.items() if issuer[t] == i}).value_counts(dropna=False).to_dict()
                      for i in issuer.unique()},
        "examples": {t: cu[t] for t in ("SPY", "XLK", "XLF", "TQQQ", "SQQQ", "SMH", "GDX", "UVXY") if t in cu},
        "note": "largest unit u such that >= 90 % of non-zero raw share changes are multiples of u (tolerance 10 shares); "
                "VanEck shares are AUM/NAV so only approximately integer."}
    checks["cu_table"] = {str(k): v for k, v in cu.items()}
    # cross-check vs round-3 cache of per-fund ProShares files (downloaded 2026-12-30)
    xc = {}
    for p in sorted((CACHE_N1 / "proshares").glob("*.csv")) if (CACHE_N1 / "proshares").exists() else []:
        t = p.stem.upper()
        if t not in tick:
            continue
        o = pd.read_csv(p)
        o["date"] = pd.to_datetime(o["Date"], format="%m/%d/%Y")
        o = o.set_index("date")
        ci = o.index.intersection(idx)
        a_old, a_new = o.loc[ci, "Assets Under Management"].astype(float), AUMR.loc[ci, t]
        n_old, n_new = o.loc[ci, "NAV"].astype(float), NAV0.loc[ci, t]
        s_old, s_new = o.loc[ci, "Shares Outstanding (000)"].astype(float), SHR.loc[ci, t] / 1000
        xc[t] = {"overlap_days": int(len(ci)), "last_old": str(o.index.max().date()),
                 "aum_cells_differ": int(((a_old - a_new).abs() > 1.0).sum()),
                 "nav_cells_differ": int(((n_old - n_new).abs() > 1e-6).sum()),
                 "shares000_cells_differ": int(((s_old - s_new).abs() > 1e-6).sum())}
        diffd = ci[((a_old - a_new).abs() > 1.0).to_numpy() | ((s_old - s_new).abs() > 1e-6).to_numpy()]
        xc[t]["dates_differ"] = [str(x.date()) for x in diffd[-5:]]
    if xc:
        checks["proshares_vs_round3_cache_2026_12_30"] = {
            "funds": len(xc), "funds_with_any_difference": [t for t, v in xc.items() if v["aum_cells_differ"] or v["nav_cells_differ"] or v["shares000_cells_differ"]],
            "detail": xc,
            "note": "Same ProShares data downloaded 2 days apart (per-fund CSV on 2026-12-30 vs bulk CSV on 2027-01-01): "
                    "differences would mean revisions of already published values."}
    checks["dropped_checks"] = {
        "yahoo_reference": "Yahoo closes (y3_daily_close) as price reference for premia, NAV-vs-price and split "
                           "checks: no longer read since 2027-01-02 (data-terms audit); see price_reference.",
        "vs_round3_N1_letf_aum_daily": "comparison with data/cache_N1/letf_aum_daily.parquet: dropped, that panel "
                                       "was built with Yahoo closes. The ProShares overlap is still checked against "
                                       "the issuer's own files (proshares_vs_round3_cache_2026_12_30)."}

    # ================================================================ timing (lag) tests
    timing = lag_tests(SH, NAV, prem, rn, valid, severe | hasf(FLAGS["ROUND_TRIP"]), issuer, tick)

    # ================================================================ meta CSV
    # the columns in_y3_meta, y3_category, leverage_now and underlying (from the Yahoo-based y3_meta.csv and
    # y3_leverage_history.csv) were dropped on 2027-01-02; price_reference says which checks could run
    pub_rule = {k: v.get("publication", "") for k, v in SOURCES.items()}
    prev_meta = cmp_dir / "etf_flow_meta.csv"
    if FREEZE_META_PUBLICATION_RULE and prev_meta.exists():    # see the note at FREEZE_META_PUBLICATION_RULE
        try:
            pm_ = pd.read_csv(prev_meta, usecols=["issuer", "publication_rule"], dtype=str, keep_default_na=False)
            for iss_, txt in pm_.drop_duplicates("issuer").itertuples(index=False):
                if iss_ in pub_rule and txt:
                    pub_rule[iss_] = txt
        except (ValueError, KeyError, OSError):    # no such column or unreadable: the current texts
            pass
    rows = []
    for t in tick:
        v = valid[t]
        fi, la = life_first[t], life_last[t]
        life = in_life[t]
        nlife = int(life.sum())
        iss = issuer[t]
        rows.append({
            "ticker": t, "issuer": iss, "name": names.get(t, ""),
            "source_url": {"proshares": "https://accounts.profunds.com/etfdata/historical_nav.csv",
                           "ssga": f"https://www.ssga.com/library-content/products/fund-data/etfs/us/navhist-us-en-{t.lower()}.xlsx",
                           "vaneck": "https://www.vaneck.com/us/en/investments/<slug>/downloads/fundhistoprices/",
                           "direxion": f"https://www.direxion.com/holdings/{t}.csv"}.get(iss, "manual file"),
            "first_date": str(fi.date()) if fi is not None else "", "last_date": str(la.date()) if la is not None else "",
            "n_obs": int(v.sum()), "n_trading_days_in_life": nlife,
            "pct_missing_in_life": round(100 * (1 - v[life].mean()), 3) if nlife else None,
            "first_shares_date": str(SH0[t].first_valid_index().date()) if SH0[t].first_valid_index() is not None else "",
            "n_flows": int(flow[t].notna().sum()), "n_severe_flags": int(severe[t].sum()),
            "n_round_trip_cells": int(((flags[t] & FLAGS["ROUND_TRIP"]) > 0).sum()),
            "n_bad_obs": int(((flags[t] & FLAGS["BAD_OBS"]) > 0).sum()),
            "first_nav_date": str(NAV[t].first_valid_index().date()) if NAV[t].first_valid_index() is not None else "",
            "n_gap": int(((flags[t] & FLAGS["GAP"]) > 0).sum()),
            "splits": ";".join(f"{r['date'].date()}:{r['q']:g}" for r in split_rows if r["ticker"] == t),
            "shares_basis": "current (restated by issuer)" if restated[t] else ("current (adjusted here)" if (F[t] != 1).any() else "as printed (no split found)"),
            "shares_source": {"proshares": "AUM/NAV (printed thousands as check)", "vaneck": "AUM/NAV (no shares column)",
                              "ssga": "printed shares outstanding", "direxion": "printed 'Shares Outstanding' line"}.get(iss, "printed"),
            "known_shift_trading_days": 1,
            "publication_rule": pub_rule.get(iss if iss in SOURCES else "manual", ""),
            "order_lag_L_issuer_estimate": timing.get("issuer_L", {}).get(iss),
            "median_abs_premium": round(float(prem[t].abs().median()), 5) if prem[t].notna().any() else None,
            "cu_unit": cu.get(t, {}).get("unit"),
            "price_reference": "issuer close" if t in price_funds else
                               "none: premium, NAV-vs-price and price-confirmed split checks skipped",
        })
    meta = pd.DataFrame(rows).sort_values(["issuer", "ticker"])
    tmp = out_dir / ".etf_flow_meta.csv.tmp"
    meta.to_csv(tmp, index=False)
    tmp.replace(out_dir / "etf_flow_meta.csv")

    # ================================================================ JSON reports
    report = make_report(args, t0, meta, written, checks, timing, revisions, issuer, tick, flags, valid, in_life,
                         ps_info, idx, win)
    write_reports(report, args)
    return report


def lag_tests(SH, NAV, prem, rn, valid, severe, issuer, tick):
    """Which day's AP orders are in the shares printed for date t?
    Share growth f_t is correlated with the ETF premium p_{t-k} (close vs NAV) and with NAV
    returns r_{t-k}. Arbitrage creations follow premia, so the k with the largest positive
    correlation is the order lag L: shares printed for t include orders placed on t-L."""
    ls = np.log(SH.where(valid))
    f = (ls - ls.ffill().shift(1)).where(valid & ~severe)
    f = f.where(f.abs() < 0.5)
    p = prem.where(prem.abs() < 0.05)
    periods = {"all": (None, None), "2006-2012": ("2006-01-01", "2012-12-31"), "2013-2019": ("2013-01-01", "2019-12-31"),
               "2020-2026": ("2020-01-01", "2026-12-31")}
    ks = [-1, 0, 1, 2, 3]
    out = {"method": lag_tests.__doc__.strip(), "by_issuer": {}, "issuer_L": {}}
    for iss in sorted(set(issuer.dropna())):
        cols = [t for t in tick if issuer[t] == iss]
        res = {}
        for pname, (a, b) in periods.items():
            fi = f[cols].loc[a:b] if a else f[cols]
            pi = p[cols].loc[a:b] if a else p[cols]
            ri = rn[cols].loc[a:b] if a else rn[cols]
            rowp, rowr = {}, {}
            for k in ks:
                cp, cr, npairs = [], [], 0
                for t in cols:
                    x = fi[t]
                    y = pi[t].shift(k)
                    m = x.notna() & y.notna()
                    if m.sum() >= 120 and x[m].std() > 0 and y[m].std() > 0:
                        cp.append(np.corrcoef(x[m], y[m])[0, 1])
                        npairs += int(m.sum())
                    z = ri[t].shift(k)
                    m2 = x.notna() & z.notna()
                    if m2.sum() >= 120 and x[m2].std() > 0 and z[m2].std() > 0:
                        cr.append(np.corrcoef(x[m2], z[m2])[0, 1])
                rowp[str(k)] = {"median_corr": round(float(np.nanmedian(cp)), 4) if cp else None,
                                "share_positive": round(float(np.mean(np.array(cp) > 0)), 3) if cp else None,
                                "n_funds": len(cp), "n_pairs": npairs}
                rowr[str(k)] = {"median_corr": round(float(np.nanmedian(cr)), 4) if cr else None, "n_funds": len(cr)}
            res[pname] = {"corr_f_t_with_premium_t_minus_k": rowp, "corr_f_t_with_navret_t_minus_k": rowr}
            res[pname]["pooled_regression_f_on_premium_lags"] = pooled_lag_regression(fi, pi, ks)
        reg = res["all"]["pooled_regression_f_on_premium_lags"]
        cand = {int(k): v["t"] for k, v in reg.get("coef", {}).items() if int(k) >= 0 and v["t"] is not None}
        L = max(cand, key=cand.get) if cand else None
        out["by_issuer"][iss] = res
        out["issuer_L"][iss] = L
        if cand:
            srt = sorted(cand.items(), key=lambda kv: -kv[1])
            rec = res["2020-2026"]["pooled_regression_f_on_premium_lags"].get("coef", {})
            rec_t = {int(k): v["t"] for k, v in rec.items() if int(k) >= 0}
            L_rec = max(rec_t, key=rec_t.get) if rec_t else None
            amb = len(srt) > 1 and srt[1][1] > 0.85 * srt[0][1]
            out.setdefault("interpretation", {})[iss] = (
                f"largest clustered t-stat at k={srt[0][0]} (t={srt[0][1]}), next k={srt[1][0]} (t={srt[1][1]})"
                + ("; ambiguous between these lags" if amb else "") + f"; 2020-2026 peak at k={L_rec}. "
                f"Shares printed for date t mostly contain creations/redemptions ordered on t-{srt[0][0]}"
                + (f" and t-{srt[1][0]}" if amb else "") + ".")
    return out


def pooled_lag_regression(f: pd.DataFrame, p: pd.DataFrame, ks) -> dict:
    """Stack funds; z-score share growth f and premium p per fund; OLS of z(f_t) on z(p_{t-k}) for all k
    jointly (premia are autocorrelated, so single correlations leak across lags); standard errors
    clustered by date."""
    Xs, ys, gs = [], [], []
    for t in f.columns:
        x = f[t]
        if x.notna().sum() < 120 or not p[t].notna().any():
            continue
        lags = pd.concat({k: p[t].shift(k) for k in ks}, axis=1)
        m = x.notna() & lags.notna().all(axis=1)
        if m.sum() < 120:
            continue
        xv = x[m]
        lv = lags[m]
        if xv.std() == 0 or (lv.std() == 0).any():
            continue
        ys.append(((xv - xv.mean()) / xv.std()).to_numpy())
        Xs.append(((lv - lv.mean()) / lv.std()).to_numpy())
        gs.append(xv.index.asi8)
    if not ys:
        return {}
    y = np.concatenate(ys)
    X = np.vstack(Xs)
    g = np.concatenate(gs)
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    u = y - X @ b
    order = np.argsort(g, kind="stable")
    gs_sorted, Xu = g[order], X[order] * u[order, None]
    _, starts = np.unique(gs_sorted, return_index=True)
    S = np.add.reduceat(Xu, starts, axis=0)
    V = XtX_inv @ (S.T @ S) @ XtX_inv
    se = np.sqrt(np.diag(V))
    return {"coef": {str(k): {"b": round(float(b[i]), 4), "t": round(float(b[i] / se[i]), 2)} for i, k in enumerate(ks)},
            "n_obs": int(len(y)), "n_funds": len(ys), "n_dates": int(len(starts))}


def _disp(p: Path) -> str:
    """Path for the reports: relative to the project root, or '<outside project>/<name>' (scratch runs)."""
    r = rel_path(p)
    return r if not Path(r).is_absolute() else "<outside project>/" + Path(p).name


def make_report(args, t0, meta, written, checks, timing, revisions, issuer, tick, flags, valid, in_life, ps_info, idx, win):
    out_dir = Path(args.out_dir) if args.out_dir else CLEAN
    man_p = RAW / "manifest.jsonl"
    last_by_key, n_requests = {}, 0
    if man_p.exists():
        for ln in man_p.read_text().splitlines():
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            n_requests += 1
            if r.get("status") == 200:
                last_by_key[(r.get("source"), r.get("item"), r.get("ticker"))] = r
    mi_last = meta.set_index("ticker")["last_date"].to_dict()
    evidence = []
    for key in [("proshares", "historical_nav", None), ("proshares", "etf_splits", None), ("ssga", "navhist", "SPY"),
                ("ssga", "navhist", "XLK"), ("ssga", "product_list", None), ("vaneck", "fundhistoprices", "SMH"),
                ("vaneck", "fundhistoprices", "GDX"), ("direxion", "holdings", "SOXL"), ("direxion", "holdings", "TQQQ")]:
        r = last_by_key.get(key)
        if not r:
            continue
        tk = key[2]
        last_data = mi_last.get(tk) if tk else (meta.loc[meta["issuer"] == key[0], "last_date"].max() if key[1] == "historical_nav" else None)
        evidence.append({"source": key[0], "item": key[1], "ticker": tk, "fetched_utc": r.get("utc"),
                         "http_last_modified": r.get("last_modified"), "content_disposition": r.get("content_disposition"),
                         "trade_date_in_file": r.get("trade_date"), "last_data_date_in_file": last_data, "url": r.get("url")})
    manifest_tail = {"manifest": _disp(man_p), "n_requests_logged": n_requests, "publication_evidence": evidence}
    # coverage of the task's priority lists
    cov = {}
    mi = meta.set_index("ticker")
    for grp, lst in PRIORITY.items():
        cov[grp] = {}
        for t in lst:
            if t in mi.index:
                r = mi.loc[t]
                cov[grp][t] = {"issuer": r["issuer"], "first": r["first_date"], "last": r["last_date"], "n_obs": int(r["n_obs"]),
                               "pct_missing_in_life": r["pct_missing_in_life"]}
            else:
                cov[grp][t] = {"issuer": None, "status": "not covered",
                               "reason": SKIPPED_ISSUER_OF.get(t, "no allowed issuer source found")}
    series = []
    asof_nav = ("as of the official NAV of t (4:00 pm ET for most funds; earlier for some commodity funds, for example "
                "AGQ 1:25 pm ET, UCO and BOIL 2:30 pm ET, GLD and GLDM the LBMA Gold Price PM, about 10:00 am ET); "
                "public in the evening of t or the night after (Direxion: about 10:10 ET on t+1)")
    desc = {
        "etf_shares_d": ("shares outstanding, current split basis", "shares", asof_nav),
        "etf_nav_d": ("NAV per share, current split basis", "USD", asof_nav),
        "etf_aum_d": ("net assets = shares * NAV", "USD", asof_nav),
        "etf_flow_d": ("primary-market flow (shares_t - shares_prev) * NAV_t, BAD_OBS removed (flow bridges them, GAP flag)", "USD", "as of t (issuer date stamp); not known at close of t"),
        "etf_flow_raw_d": ("flow from every printed value (no BAD_OBS removal)", "USD", "as of t (issuer date stamp)"),
        "etf_flow_flags_d": ("bitmask of data-quality flags, see flag_bits", "int", "as of t"),
        "etf_split_factor_d": ("F_t: shares_raw = shares / F, nav_raw = nav * F (1 where no split)", "ratio", "as of t; F uses later splits (do not use as signal)"),
        "etf_premium_d": ("close / NAV - 1 with the issuer's own closing price (VanEck; manual files with a close column); "
                          "no premium for funds whose issuer prints no price", "fraction", "close of t and NAV of t; NAV part public after t"),
    }
    for k, st_ in written.items():
        base = k.replace("_known_d", "_d")
        d = desc.get(base, ("", "", ""))
        kn = k.endswith("_known_d")
        series.append({
            "name": k, "path": _disp(out_dir / f"{k}.parquet"), "description": d[0] + (" -- shifted to first trading day public" if kn else ""),
            "units": d[1], "timezone": "tz-naive dates = NYSE trading days (US/Eastern)",
            "timestamp_meaning": ("value in row d is the as-of value of the previous trading day d-1; public before the open "
                                  "of d for ProShares/SSGA/VanEck and about 10:10 ET on d for Direxion; usable at the close "
                                  "of d for all issuers (project convention: signal at close of d, skip=1)" if kn else d[2]),
            **st_})
    by_iss = meta.groupby("issuer").agg(n_funds=("ticker", "size"), first=("first_date", "min"), last=("last_date", "max"),
                                        median_pct_missing=("pct_missing_in_life", "median"),
                                        n_obs=("n_obs", "sum"), n_severe=("n_severe_flags", "sum")).reset_index().to_dict("records")
    known_issues = [
        "Survivorship: every universe is the issuer's CURRENT fund list (ProShares bulk file and SSGA product list contain "
        "only live funds; funds closed before 2027-01-01 are missing). The fetcher archives rows of funds that disappear "
        "from the ProShares file from now on (proshares/delisted_rows.csv.gz).",
        "Coverage gaps by terms of use: no data from iShares (IWM, TLT, IEF, EEM, FXI, HYG, SOXX ...), Invesco (QQQ), "
        "GraniteShares, REX, Tradr, USCF, KraneShares or Grayscale, and none from the SPDR Gold Shares site "
        "(spdrgoldshares.com), because automated download is forbidden or blocked there. GLD and GLDM are covered from "
        "ssga.com. iShares files downloaded by hand can be dropped into data/raw/etf_issuers/manual/ishares/.",
        "Direxion publishes no history: only forward daily snapshots (first snapshot 2026-12-31). No Direxion flows until the "
        "collector has run on consecutive trading days (run fetch_etf_issuers.py --sources direxion every trading day after 11:00 ET).",
        "SSGA shares outstanding / TNA start 2006-05-31 for the old funds (NAV earlier). Some SPDR funds have gaps; see "
        "etf_flow_meta.csv pct_missing_in_life.",
        "ProShares and VanEck restate NAV and shares to the current split basis; every new split restates the whole history "
        "of that fund (AUM and USD flows are unaffected). Adjusted levels embed later split decisions (look-ahead in levels).",
        "VanEck and ProShares shares = AUM/NAV (VanEck prints no shares; ProShares prints thousands restated to the current "
        "basis, which rounds to 0 for heavy reverse splitters). Implied shares are exact to about 1e-5 relative.",
        "Publication times are verified on one or two recent days only (HTTP Last-Modified); historical publication delays "
        "are unknown. manifest.jsonl accumulates Last-Modified evidence on every run.",
        "NAV strike times differ by fund: 4:00 pm ET for most, earlier for some commodity funds (for example AGQ 1:25 pm "
        "ET, UCO and BOIL 2:30 pm ET, GLD and GLDM the LBMA Gold Price PM, about 10:00 am ET). For these funds a "
        "close-versus-NAV comparison mixes in the price move after the strike. etf_flow_meta.csv has no per-fund "
        "strike-time column yet.",
        "Which day's orders a printed share count contains (order lag L) is estimated statistically (timing tests); issuers "
        "differ. Flows in the as-of panels are not aligned to order dates. The tests need a premium, so they run only for "
        "issuers that print a close (VanEck); the ProShares and SSGA estimates of the 2027-01-01 build used Yahoo closes.",
        "Calendar = the rules-based NYSE calendar nyse_sessions() in src/fetch_cboe_indices.py (holiday rules plus listed "
        "special closures); dates on which most ProShares funds print a value are a cross-check (checks.calendar). Until "
        "2027-01-02 the calendar came from Yahoo SPY dates.",
        "No Yahoo data is read (data-terms audit 2027-01-02). Premium, NAV-vs-price and price-confirmed split checks use "
        "the issuer's own close and run only where the issuer prints one (VanEck, manual files with a close column); "
        "they are skipped for ProShares, SSGA and Direxion funds (etf_flow_meta.csv column price_reference). Splits of "
        "SSGA funds are confirmed by share jumps and round ratios (NAV, shares and net assets only).",
        "Direxion snapshot NAV/AUM are implied from the holdings file (net assets = MarketValue*100/HoldingsPercent, "
        "consistent across lines) and the printed 'Shares Outstanding'; not an official NAV print. Which day's orders "
        "the printed shares contain is unknown until several snapshots exist.",
        "VanEck files carry no Last-Modified header; their as-of date comes from the file name. Publication before the "
        "next open is assumed, not verified.",
        "SSGA prints a few odd share counts (e.g. GLD in 2004-2005: a count 3 shares above a round number, then the "
        "round number), giving flows of a few hundred dollars; left as printed.",
        "Outliers: only observations with independent evidence of error (BAD_OBS: printed TNA inconsistent with "
        "shares*NAV, or round trips on an issuer-wide error day such as SSGA 2014-10-07) are removed; everything else is flagged in etf_flow_flags_d. ROUND_TRIP marks share "
        "jumps undone within 5 days: mostly real heartbeat/AP inventory trades (tax-motivated in-kind round trips, "
        "frequent around index rebalances and December) that carry no investor demand; mask them for flow-demand "
        "signals. Young funds have huge relative flows (EXTREME_FLOW) that are real.",
    ]
    signals = [
        "ETF flow reversal (paper 'ETF arbitrage, non-fundamental demand and return predictability', Review of Finance "
        "2021): sort ETFs on past 1-20 day flow/AUM from the *_known_d panels; cross-section of ~190 SPDR + 165 ProShares + 4 VanEck funds.",
        "Leveraged-ETF rebalancing demand with exact daily AUM: demand_t = sum_i AUM_{i,t-1} * L_i (L_i - 1) * r_t (ProShares "
        "UltraPro/Ultra/Short families, daily since 2006; AUM_{t-1} is public the evening before, so the imbalance estimate is "
        "available intraday on t for MOC trading). Direxion AUM accumulates forward.",
        "Leveraged/inverse ETF flow sentiment: contrarian retail flows into bull vs bear pairs (TQQQ/SQQQ, UPRO/SPXU, SSO/SDS, "
        "QLD/QID, UVXY/SVXY) as a market-timing signal.",
        "Sector rotation flows: daily creations/redemptions in the 11 Select Sector SPDRs and SPDR industry ETFs (XBI, KRE, KBE, "
        "XOP, XME, XRT, XHB, XAR, XSD ...) -> sector momentum/reversal and flow-pressure signals.",
        "Flow-induced pressure on underlying stocks: dollar flow_t * index weights (SPY, sector SPDRs, SMH, GDX, XBI) mapped "
        "to constituents; needs weights (not in this dataset).",
        "ETF premium/discount mean reversion and AP arbitrage timing (etf_premium_d; only funds whose issuer prints a "
        "close, at present VanEck).",
        "Volatility ETP (UVXY, SVXY, VIXY, VIXM) AUM and flows vs VIX futures roll demand.",
    ]
    attribution = {}                      # DATA_LICENSES.md texts for every issuer whose files are used
    for i in sorted(set(issuer.dropna())):
        lab, txt = ATTRIBUTION.get(i, (str(i), "no attribution text in DATA_LICENSES.md yet: add one before "
                                               "results from these files are published"))
        attribution.setdefault(lab, txt)
    rep = {
        "prefix": "D1",
        "title": "Daily ETF shares outstanding, NAV, AUM and primary-market flows from official issuer files",
        "generated_utc": utcnow(), "build_seconds": round((datetime.now(timezone.utc) - t0).total_seconds(), 1),
        "scripts": {"fetch": "src/fetch_etf_issuers.py", "build": "src/build_etf_flows.py"},
        "attribution": attribution,
        "how_to_update": "python -I src/fetch_etf_issuers.py  (downloads what is older than 12 h, then rebuilds). Daily "
                         "Direxion snapshots: python -I src/fetch_etf_issuers.py --sources direxion (after 11:00 ET). "
                         "Offline rebuild from data/raw: python -I src/build_etf_flows.py (--out-dir, --report-dir, "
                         "--public-dir send the outputs to a scratch folder for a test).",
        "window": {"start": str(idx[win].min().date()), "end": str(idx[win].max().date())},
        "sources": SOURCES, "skipped_sources": SKIPPED,
        "latest_downloads": manifest_tail,
        "series": series,
        "flag_bits": FLAGS, "severe_mask": SEVERE,
        "coverage_by_issuer": by_iss,
        "coverage_priority_lists": cov,
        "per_fund_coverage_file": _disp(out_dir / "etf_flow_meta.csv"),
        "missing_data": {
            "cells_in_fund_life": int(in_life.values.sum()), "valid_cells": int(valid.values.sum()),
            "pct_missing_in_life_overall": round(100 * (1 - valid.values.sum() / max(1, in_life.values.sum())), 3),
            "funds_with_pct_missing_gt_5": meta.loc[meta["pct_missing_in_life"] > 5, "ticker"].tolist(),
        },
        "checks": {k: v for k, v in checks.items() if k != "cu_table"},
        "timing": {
            "publication": {k: SOURCES[k]["publication"] for k in SOURCES},
            "known_panels_rule": "value as of trading date t is placed on the next NYSE trading date (t+1) in *_known_d; "
                                 "public before the open of t+1 for ProShares (about 21:40 ET on t), SSGA (about 01:00 ET "
                                 "on t+1) and VanEck (assumed); for Direxion the as-of date is the trading day before the "
                                 "file's TradeDate and the known date is the TradeDate (posted about 10:10 ET, i.e. after "
                                 "the open: usable at the close only). A next-trading-day row is appended so the newest "
                                 "values are usable live (NYSE holiday rules; special closures cannot be foreseen).",
            "order_lag_tests": timing,
        },
        "revisions_vs_previous_build": revisions or "first build (no previous panels)",
        "known_issues": known_issues,
        "signals_enabled_round4": signals,
        "archived_proshares_funds": ps_info.get("n_archived_funds", 0),
    }
    return rep


# ================================================================ reports: full (private) and public copy
# keys whose values are raw third-party numbers (prices, NAVs, AUM, share counts, index levels); dropped from the
# public copy wherever they appear. Exact, case-sensitive match: upper-case keys are tickers (TNA is a fund).
# The current report has none of these keys: this guards later additions.
RAW_VALUE_KEYS = {"nav", "nav_raw", "aum", "aum_reported", "tna", "shares", "shares_raw", "shares_reported", "close",
                  "close_issuer", "price", "market_price", "level", "index_level"}
_ABS_PATH = re.compile(r"(?<![\w.])/(?:home|tmp|root|Users|mnt|var|private)/[^\s\"',;)]*")


# A list of records (dicts or tuples) that ties a fund or a date to a return, a change or a raw level holds
# per-fund, per-date values (for example one-day returns on split days); the public copy keeps only its length.
# The same holds for a dict keyed by dates with such values.
_ID_KEYS = {"ticker", "fund", "symbol", "stock", "date"}
_DATE_STR = re.compile(r"^\d{4}-\d{2}-\d{2}")
_TICKER_STR = re.compile(r"^[A-Z][A-Z0-9]{0,5}(?:\.[A-Z]{1,2})?$")
_CHANGE_KEY = re.compile(r"(^|_)dlog|^ret|return|(^|_)change$|_chg$|rel_dev|rel_diff|premium|_minus_1$", re.I)
_LEVEL_KEY = re.compile(r"(^|_)(nav|aum|tna|shares|close|price|level|flow|assets)(_|$)|_usd$", re.I)
# Addresses on the ProShares site: its terms ask for permission before linking, so the public copy names the page
# only. "proshares.com Data Downloads" in the attribution text has no scheme and no host prefix and is kept.
_PROSHARES_URL = re.compile(r"(?:https?://(?:[\w-]+\.)*|(?<![\w./@-])(?:[\w-]+\.)+)proshares\.com(?:/[^\s\"'<>),;\]]*)?",
                            re.I)
# Addresses on accounts.profunds.com, the host of the ProShares bulk files (historical_nav.csv, etf_splits.csv). The
# files are ProShares data, so the public copy names the file there too (since 2027-01-02). A host name without a
# scheme ('accounts.profunds.com/robots.txt is 404') counts as an address; key names such as profunds_robots do not.
# An address on another profunds.com host (www.profunds.com is the ProFunds mutual-fund site) becomes 'ProFunds
# site'. A closing ']' ends an address in both patterns, as ')' does.
_PROFUNDS_URL = re.compile(r"(?:https?://)?(?<![\w.-])(?:[\w-]+\.)*profunds\.com(?::\d+)?(?:/[^\s\"'<>),;\]]*)?", re.I)


def _is_num(v) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))


def _is_fund_date_record(r) -> bool:
    """True for a record that names a fund or a date and carries a return-like, change-like or level-like number."""
    if isinstance(r, dict):
        ident = any(k in _ID_KEYS for k in r) or any(isinstance(v, str) and _DATE_STR.match(v) for v in r.values())
        value = any(isinstance(k, str) and _is_num(v) and (k in RAW_VALUE_KEYS or _CHANGE_KEY.search(k) or
                                                           _LEVEL_KEY.search(k)) for k, v in r.items())
        return bool(ident and value)
    if isinstance(r, (list, tuple)):
        ident = any(isinstance(v, str) and (_DATE_STR.match(v) or _TICKER_STR.match(v)) for v in r)
        return bool(ident and any(isinstance(v, (float, np.floating)) for v in r))
    return False


def _is_dated_values(d: dict) -> bool:
    """True for a dict keyed by dates whose values are fractional numbers or records with such numbers."""
    if not d or not all(isinstance(k, str) and _DATE_STR.match(k) for k in d):
        return False
    return any((isinstance(v, (float, np.floating)) and np.isfinite(v) and not float(v).is_integer()) or
               (isinstance(v, dict) and _is_fund_date_record({"date": k, **v})) or
               (isinstance(v, (list, tuple)) and any(_is_fund_date_record(x) for x in v)) for k, v in d.items())


def _dropped(n: int) -> dict:
    return {"n_records": int(n), "values": "private copy only (values per fund and date)"}


def _proshares_page(m) -> str:
    u, tail = m.group(0), ""
    while u and u[-1] in ".:":                    # sentence punctuation after the address
        u, tail = u[:-1], u[-1] + tail
    low = u.lower()
    kind = ("robots.txt" if "robots.txt" in low else "terms page" if ("terms" in low or "/legal" in low) else
            "Data Downloads page" if "data-downloads" in low else "sitemap" if "sitemap" in low else
            "fund page" if ("/our-etfs/" in low or "/funds/" in low) else "site")
    return f"ProShares {kind} (address in the private copy)" + tail


def _profunds_page(m) -> str:
    u, tail = m.group(0), ""
    while u and u[-1] in ".:":                    # sentence punctuation after the address
        u, tail = u[:-1], u[-1] + tail
    low = u.lower()
    if re.match(r"(?:https?://)?([^/:]*)", low).group(1) != "accounts.profunds.com":
        return "ProFunds site (address in the private copy)" + tail     # not the bulk-file host
    name = ("robots.txt of the ProShares bulk-file host" if "robots.txt" in low else
            "ProShares per-fund NAV file" if "/byfund/" in low else
            "ProShares bulk NAV file" if "historical_nav" in low else
            "ProShares bulk splits file" if "split" in low else "ProShares bulk-file host")
    return f"{name} (address in the private copy)" + tail


def _scrub_str(x: str) -> str:
    x = x.replace(str(ROOT) + "/", "")
    x = _ABS_PATH.sub(lambda m: "<outside project>/" + m.group(0).rstrip("/").rsplit("/", 1)[-1], x)
    x = _PROFUNDS_URL.sub(_profunds_page, x)
    return _PROSHARES_URL.sub(_proshares_page, x)


def _round_sig(x, sig: int = 4):
    x = float(x)
    return float(f"{x:.{sig}g}") if np.isfinite(x) else x


def _scrub(x):
    """Public copy of one report node: keys in RAW_VALUE_KEYS dropped, per-fund per-date record lists reduced to
    their length, ProShares addresses (the site and the bulk-file host) replaced by the page name (keys too; when
    two keys get the same name, the later one gets ' (2)' added, as in experiments/D1V_data_check.py), paths made
    relative to the project root, floats rounded to 4 significant digits."""
    if isinstance(x, dict):
        if _is_dated_values(x):
            return _dropped(len(x))
        out = {}
        for k, v in x.items():
            if k in RAW_VALUE_KEYS:
                continue
            k2 = _scrub_str(k) if isinstance(k, str) else k
            while isinstance(k2, str) and k2 in out:     # two addresses named by the same placeholder
                k2 = k2 + " (2)"
            out[k2] = _scrub(v)
        return out
    if isinstance(x, (list, tuple)):
        if any(_is_fund_date_record(v) for v in x):
            return _dropped(len(x))
        return [_scrub(v) for v in x]
    if isinstance(x, str):
        return _scrub_str(x)
    if isinstance(x, (float, np.floating)):
        return _round_sig(x)
    return x


def public_report(rep: dict, full_copy: Path) -> dict:
    """The copy for results/ (public repository), made in code on every run (first done by hand on 2027-01-02).
    checks.split_days keeps the event counts and the counts by bucket; its list of events stays in the full copy."""
    pub = _scrub(rep)
    sd = pub.get("checks", {}).get("split_days")
    if isinstance(sd, dict):
        sd.pop("worst", None)
        sd["largest_events"] = "private copy only"
    pub["data_terms_redaction"] = {
        "date": "2027-01-02",
        "applied": "in code on every run: public_report() in src/build_etf_flows.py",
        "reason": "Single observations of third-party market data (prices, closes, NAVs, AUM, shares outstanding, "
                  "index levels, one-day changes) may not be republished under the issuers' terms, so the public copy "
                  "carries none. The ProShares terms ask for permission before linking to their site.",
        "removed": ["keys holding raw values (" + ", ".join(sorted(RAW_VALUE_KEYS)) + ")",
                    "lists and date-keyed tables that tie a fund or a date to a return, a change or a raw level (only "
                    "their length is kept), for example checks.split_days.worst",
                    "addresses on the ProShares site (the text names the page; the address is in the private copy)",
                    "absolute paths",
                    "2027-01-02 (second change): addresses on the ProShares bulk-file host (bulk NAV file, bulk "
                    "splits file, robots.txt); the files are ProShares data, so the text names the file and the "
                    "address is in the private copy"],
        "kept": "counts, date ranges, file names, other URLs, pass/fail flags, aggregate percent, bp and relative "
                "differences, correlations, t-statistics, aggregates over many observations, terms quotes and the "
                "attribution texts; other numbers are rounded to 4 significant digits",
        "full_copy": _disp(full_copy) + " (git-ignored; private use only)"}
    return pub


def _json_key(k):
    """A non-finite float key as json.dumps wrote it before ('NaN', 'Infinity')."""
    if isinstance(k, (float, np.floating)) and not np.isfinite(k):
        return "NaN" if k != k else ("Infinity" if k > 0 else "-Infinity")
    return k


def _json_safe(x):
    """NaN and inf values -> null, so that the files are valid JSON (json.dumps would write NaN)."""
    if isinstance(x, dict):
        return {_json_key(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


def _write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(_json_safe(obj), indent=1, default=str, allow_nan=False))
    tmp.replace(path)


def write_reports(report: dict, args) -> None:
    """Full report -> data/private_results/D1_data.json (or --report-dir); public copy -> results/D1_data.json
    (or --public-dir)."""
    full = Path(args.report_dir) / "D1_data.json" if args.report_dir else private_path("D1_data.json")
    _write_json(report, full)
    pub_path = (Path(args.public_dir) if args.public_dir else RESULTS) / "D1_data.json"
    _write_json(public_report(report, full), pub_path)
    log(f"reports written: {_disp(full)} (full), {_disp(pub_path)} (public)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--out-dir", default=None, help="folder for the panels, etf_splits.csv, etf_flow_meta.csv "
                                                    "(default data/clean)")
    ap.add_argument("--compare-dir", default=None, help="previous build for the revision check (default: --out-dir)")
    ap.add_argument("--report-dir", default=None, help="folder for the full D1_data.json (default data/private_results)")
    ap.add_argument("--public-dir", default=None, help="folder for the public D1_data.json (default results)")
    args = ap.parse_args(argv)
    build(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
