#!/usr/bin/env python3
"""CFTC Commitments of Traders (COT) -> data/clean/cftc_cot_w.parquet (+ cftc_cot_net_w.parquet).

Source: CFTC "Historical Compressed" files, https://www.cftc.gov/MarketReports/CommitmentsofTraders/HistoricalCompressed/index.htm
        (US government work, public domain: "Government information at the CFTC website is in the public domain",
        https://www.cftc.gov/WebPolicy/index.htm; robots.txt allows "/" for generic agents; content signal ai-train=no,
        so these data must not be used to train AI models).

Six report families are downloaded (text/CSV versions):
    legacy_fut   Legacy, futures only                         1986 -   deacot1986_2016.zip, deacot{Y}.zip
    legacy_comb  Legacy, futures-and-options combined         1995 -   deahistfo_1995_2016.zip, deahistfo{Y}.zip
    disagg_fut   Disaggregated, futures only                  2006 -   fut_disagg_txt_hist_2006_2016.zip, fut_disagg_txt_{Y}.zip
    disagg_comb  Disaggregated, futures-and-options combined  2006 -   com_disagg_txt_hist_2006_2016.zip, com_disagg_txt_{Y}.zip
    tff_fut      Traders in Financial Futures, futures only   2006 -   fin_fut_txt_2006_2016.zip, fut_fin_txt_{Y}.zip
    tff_comb     Traders in Financial Futures, combined       2006 -   fin_com_txt_2006_2016.zip, com_fin_txt_{Y}.zip

Usage
    python3 src/fetch_cftc_cot.py                  # download missing files, refresh the current/previous year, build
    python3 src/fetch_cftc_cot.py --update         # same (explicit update mode; closed years are never re-downloaded)
    python3 src/fetch_cftc_cot.py --start 2006 --end 2026
    python3 src/fetch_cftc_cot.py --download-only | --build-only
    python3 src/fetch_cftc_cot.py --refresh-all    # conditional GET for every file (the CFTC regenerates old years)
    python3 src/fetch_cftc_cot.py --discover       # list every contract code/name matching the market patterns

Outputs
    data/clean/cftc_cot_w.parquet      long table indexed by report_date, one row per (report family, contract code,
                                       date): open interest, positions, trader counts, concentration ('_All' columns)
                                       + release_date, release_dt_et (tz America/New_York), release_rule, avail_close,
                                       avail_date, market, group.  Values exactly as published (latest CFTC vintage).
    data/clean/cftc_cot_net_w.parquet  headline panel indexed by avail_date: net/open-interest ratios per trader
                                       category for 31 markets (index futures spliced across contract sizes/venues).
    data/raw/cftc/build_summary.json   all checks (identities, release-date tests, coverage).

Timing (see release_calendar()): positions are as of the close of business on report_date (a Tuesday until
2026-12-08; Mondays and Wednesdays from 2026-12-14, when the CFTC went semiweekly).  Reports are released at
15:30 ET on release_date: normally the 3rd federal business day after report_date (Tuesday -> Friday) and, from
2026-12-14, the 2nd (Monday -> Wednesday, Wednesday -> Friday); federal holidays and closures push it back, and the
2013, 2018-19 and 2025 government shutdowns and the 2023 ION cyber incident delayed it by weeks (explicit tables
below, from CFTC announcements).  Before 2001 publication was monthly (to 1989) and semi-monthly/biweekly (to 2000)
while the files hold semi-monthly/weekly rows, so the release dates used there are deliberately late approximations.
Use `avail_date` (first NYSE session strictly after release_date) for signals traded at the open/close;
`avail_close` (first NYSE close after 15:30 ET on release_date) is the aggressive version.
NYSE sessions come from the rules-based calendar nyse_sessions() in src/fetch_cboe_indices.py (holiday rules plus
the special closures listed there). Until 2027-01-02 they came from the Ken French daily factor dates and the Yahoo
SPY dates (no longer read, data-terms audit 2027-01-02, see DATA_LICENSES.md).

Offline test build: python3 -I src/fetch_cftc_cot.py --build-only --out-dir DIR writes the two parquet files and
build_summary.json to DIR instead of data/clean/ and data/raw/cftc/.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import datetime as dt
import hashlib
import json
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(Path(__file__).resolve().parent) not in sys.path:   # python -I does not put the script folder on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_terms import get_checked  # noqa: E402
RAW = ROOT / "data" / "raw" / "cftc"
CLEAN = ROOT / "data" / "clean"
BASE = "https://www.cftc.gov/files/dea/history/"
UA = "research-script/1.0"
MIN_INTERVAL = 1.0          # seconds between requests (<= 1 request / second)
MAX_TRIES = 6

FAMILIES = {
    "legacy_fut": {"hist": ("deacot1986_2016.zip", 1986, 2016), "year": "deacot{y}.zip"},
    "legacy_comb": {"hist": ("deahistfo_1995_2016.zip", 1995, 2016), "year": "deahistfo{y}.zip"},
    "disagg_fut": {"hist": ("fut_disagg_txt_hist_2006_2016.zip", 2006, 2016), "year": "fut_disagg_txt_{y}.zip"},
    "disagg_comb": {"hist": ("com_disagg_txt_hist_2006_2016.zip", 2006, 2016), "year": "com_disagg_txt_{y}.zip"},
    "tff_fut": {"hist": ("fin_fut_txt_2006_2016.zip", 2006, 2016), "year": "fut_fin_txt_{y}.zip"},
    "tff_comb": {"hist": ("fin_com_txt_2006_2016.zip", 2006, 2016), "year": "com_fin_txt_{y}.zip"},
}
FIRST_YEARLY = 2017


# ============================================================================ download
class Fetcher:
    def __init__(self, min_interval: float = MIN_INTERVAL):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": UA, "Accept-Encoding": "gzip, deflate"})
        self.min_interval = min_interval
        self._last = 0.0
        self.log: list[dict] = []

    def _wait(self):
        d = time.monotonic() - self._last
        if d < self.min_interval:
            time.sleep(self.min_interval - d)
        self._last = time.monotonic()

    def get(self, url: str, headers: dict | None = None) -> requests.Response | None:
        for k in range(MAX_TRIES):
            self._wait()
            try:
                # redirects followed by hand: every hop passes data_terms.check_fetch_allowed(), which returns
                # the URL that is sent
                r = get_checked(self.s, url, headers=headers or {}, timeout=(20, 300))
            except requests.RequestException as e:
                wait = min(2 ** (k + 1), 60)
                print(f"  ! {type(e).__name__} on {url}; retry in {wait}s", flush=True)
                time.sleep(wait)
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                ra = r.headers.get("Retry-After")
                wait = int(ra) if (ra and ra.isdigit()) else min(2 ** (k + 1), 60)
                print(f"  ! HTTP {r.status_code} on {url}; retry in {wait}s", flush=True)
                time.sleep(wait)
                continue
            return r
        return None


def plan_files(start: int, end: int) -> list[tuple[str, str, int, int]]:
    """(family, filename, first_year, last_year) for the requested year range."""
    out = []
    for fam, spec in FAMILIES.items():
        fn, y0, y1 = spec["hist"]
        if start <= y1 and end >= y0:
            out.append((fam, fn, y0, y1))
        for y in range(max(FIRST_YEARLY, start), end + 1):
            out.append((fam, spec["year"].format(y=y), y, y))
    return out


def download(start: int, end: int, refresh_all: bool = False) -> list[dict]:
    today = dt.date.today()
    f = Fetcher()
    report = []
    for fam, fn, y0, y1 in plan_files(start, end):
        d = RAW / fam
        d.mkdir(parents=True, exist_ok=True)
        path, meta_p = d / fn, d / (fn + ".meta.json")
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        # a year is "closed" once its last report has been released (early January of the next year) -> never refetch
        closed = y1 < today.year - 1 or (y1 == today.year - 1 and today > dt.date(today.year, 1, 20))
        if path.exists() and closed and not refresh_all:
            report.append({"file": f"{fam}/{fn}", "status": "skip_exists"})
            continue
        if y0 > today.year:
            continue
        hdr = {}
        if path.exists():
            if meta.get("last_modified"):
                hdr["If-Modified-Since"] = meta["last_modified"]
            if meta.get("etag"):
                hdr["If-None-Match"] = meta["etag"]
        url = BASE + fn
        r = f.get(url, hdr)
        if r is None:
            print(f"  FAILED {url}", flush=True)
            report.append({"file": f"{fam}/{fn}", "status": "failed"})
            continue
        if r.status_code == 304:
            report.append({"file": f"{fam}/{fn}", "status": "not_modified"})
            print(f"  304 {fn}", flush=True)
            continue
        if r.status_code == 404:
            report.append({"file": f"{fam}/{fn}", "status": "http_404"})
            print(f"  404 {fn} (not published yet?)", flush=True)
            continue
        if r.status_code != 200:
            report.append({"file": f"{fam}/{fn}", "status": f"http_{r.status_code}"})
            print(f"  HTTP {r.status_code} {fn}", flush=True)
            continue
        tmp = path.with_suffix(".zip.part")
        tmp.write_bytes(r.content)
        try:
            with zipfile.ZipFile(tmp) as z:
                bad = z.testzip()
            if bad:
                raise zipfile.BadZipFile(bad)
        except zipfile.BadZipFile as e:
            tmp.unlink(missing_ok=True)
            report.append({"file": f"{fam}/{fn}", "status": f"bad_zip {e}"})
            print(f"  BAD ZIP {fn}", flush=True)
            continue
        tmp.replace(path)
        meta = {"url": url, "last_modified": r.headers.get("Last-Modified"), "etag": r.headers.get("ETag"),
                "downloaded_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "bytes": len(r.content), "sha256": hashlib.sha256(r.content).hexdigest()}
        meta_p.write_text(json.dumps(meta, indent=1))
        report.append({"file": f"{fam}/{fn}", "status": "downloaded", "bytes": len(r.content),
                       "last_modified": meta["last_modified"]})
        print(f"  200 {fn} {len(r.content)/1e6:.1f} MB (Last-Modified {meta['last_modified']})", flush=True)
    return report


# ============================================================================ market universe
# CFTC contract market code -> (market key, group, note).  Every code is kept separately in the long table;
# HEADLINE (below) defines the spliced/aggregated series of the wide convenience panel.
# The list was chosen in 2027 from codes that exist in the files (see --discover); contracts that were listed
# and delisted in between (e.g. the CME big S&P, the ICE Russell) are included, so the market list is not
# survivorship-biased within these asset classes, but it is a hand-picked list of the markets that matter for
# the tradable ETF/LETF/crypto universe of round 4.
MARKETS: dict[str, tuple[str, str, str]] = {
    # ---- equity index
    "138741": ("ES_big", "equity_index", "S&P 500 big contract (CME); $500 x index until 1997-10-28, $250 from 1997-11-04; last report 2021-09-14"),
    "13874A": ("ES", "equity_index", "E-mini S&P 500 (CME, $50 x index)"),
    "13874U": ("ES_micro", "equity_index", "Micro E-mini S&P 500 (CME, $5 x index), from 2020"),
    "13874+": ("ES_cons", "equity_index", "CFTC S&P 500 Consolidated: big-contract equivalents until 2023-04-25, E-mini equivalents incl. micros from 2023-05-02"),
    "33874A": ("EMD", "equity_index", "E-mini S&P MidCap 400 (CME)"),
    "209741": ("NQ_big", "equity_index", "Nasdaq-100 big contract (CME, $100 x index); last report 2015-06-16"),
    "209742": ("NQ", "equity_index", "E-mini Nasdaq-100 (CME, $20 x index)"),
    "209747": ("NQ_micro", "equity_index", "Micro E-mini Nasdaq-100 (CME), from 2020"),
    "20974+": ("NQ_cons", "equity_index", "CFTC Nasdaq-100 Consolidated: big equivalents until 2023-04-25, E-mini equivalents incl. micros after"),
    "239741": ("RTY_big_cme", "equity_index", "Russell 2000 big contract (CME, $500 x index), 1993-2008-09"),
    "239742": ("RTY", "equity_index", "E-mini Russell 2000 (CME): $100 x index 2002-2008-09, relaunched $50 x index from 2017-08"),
    "23977A": ("RTY_mini_ice", "equity_index", "Russell 2000 mini (ICE US): $100 x index to 2016-11-29, $50 from 2016-12-06; 2008-07..2018-06"),
    "239777": ("RTY_big_ice", "equity_index", "Russell 2000 big (ICE US, $500 x index), 2008-09..2008-12 only"),
    "239747": ("RTY_micro", "equity_index", "Micro E-mini Russell 2000 (CME), from 2021-11"),
    "124601": ("DJ_big", "equity_index", "DJIA $10 x index (CBOT); last report 2014-12-16"),
    "124603": ("YM", "equity_index", "E-mini (mini-sized) DJIA $5 x index (CBOT)"),
    "124608": ("YM_micro", "equity_index", "Micro E-mini DJIA $0.5 x index (CBOT), from 2022"),
    "12460+": ("DJ_cons", "equity_index", "CFTC DJIA Consolidated: $10 equivalents until 2023-04-25, $5 equivalents incl. micros after"),
    # ---- S&P select-sector E-minis (thin; often below the reporting threshold -> intermittent)
    "138748": ("XAP", "equity_sector", "E-mini S&P Consumer Staples Select Sector"),
    "138747": ("XAY", "equity_sector", "E-mini S&P Consumer Discretionary Select Sector (6 reports only)"),
    "138749": ("XAE", "equity_sector", "E-mini S&P Energy Select Sector"),
    "13874C": ("XAF", "equity_sector", "E-mini S&P Financial Select Sector"),
    "13874E": ("XAV", "equity_sector", "E-mini S&P Health Care Select Sector"),
    "13874F": ("XAI", "equity_sector", "E-mini S&P Industrial Select Sector"),
    "13874H": ("XAB", "equity_sector", "E-mini S&P Materials Select Sector"),
    "13874R": ("XAR", "equity_sector", "E-mini S&P Real Estate Select Sector"),
    "13874I": ("XAK", "equity_sector", "E-mini S&P Technology Select Sector"),
    "13874J": ("XAU", "equity_sector", "E-mini S&P Utilities Select Sector"),
    "13874P": ("XAZ", "equity_sector", "E-mini S&P Communication Services Select Sector"),
    # ---- volatility
    "1170E1": ("VX", "volatility", "Cboe VIX futures (CFE); $100 x VBI until 2007-03-20, $1000 x VIX from 2007-03-27"),
    # ---- Treasuries
    "042601": ("ZT", "rates", "2-year US Treasury note (CBOT)"),
    "044601": ("ZF", "rates", "5-year US Treasury note (CBOT)"),
    "043602": ("ZN", "rates", "10-year US Treasury note (CBOT)"),
    "043607": ("TN", "rates", "Ultra 10-year US Treasury note (CBOT), from 2016"),
    "020601": ("ZB", "rates", "US Treasury bond (CBOT)"),
    "020604": ("UB", "rates", "Ultra US Treasury bond (CBOT), from 2010"),
    # ---- metals
    "088691": ("GC", "metals", "Gold (COMEX)"),
    "088695": ("MGC", "metals", "Micro gold (COMEX), from 2020-12"),
    "084691": ("SI", "metals", "Silver (COMEX)"),
    "085692": ("HG", "metals", "Copper grade #1 (COMEX), from 1989-07"),
    "085691": ("HG_old", "metals", "Copper (COMEX) old contract, 1986-1989"),
    # ---- energy
    "067651": ("CL", "energy", "WTI light sweet crude (NYMEX)"),
    "067411": ("CL_ice", "energy", "WTI light sweet crude (ICE Futures Europe), from 2009"),
    "023651": ("NG", "energy", "Henry Hub natural gas (NYMEX)"),
    "023391": ("NG_ice", "energy", "Henry Hub natural gas (ICE), from 2010"),
    # ---- currencies
    "099741": ("6E", "fx", "Euro FX (CME) from 1999; 1986 rows of this code are the ECU (market key ECU)"),
    "094741": ("DEM", "fx", "Deutsche mark (CME), to 2000-03"),
    "097741": ("6J", "fx", "Japanese yen (CME)"),
    "096742": ("6B", "fx", "British pound (CME), from 1988-04"),
    "096741": ("6B_old", "fx", "British pound (IMM) old code, 1986-1988"),
    "092741": ("6S", "fx", "Swiss franc (CME)"),
    "090741": ("6C", "fx", "Canadian dollar (CME)"),
    "232741": ("6A", "fx", "Australian dollar (CME), from 1987"),
    "095741": ("6M", "fx", "Mexican peso (CME), from 1995"),
    "112741": ("6N", "fx", "New Zealand dollar (CME), from 1999"),
    "098662": ("DX", "fx", "US dollar index (ICE US), from 1992-05"),
    "098661": ("DX_old", "fx", "US dollar index (NYCE) old code, 1986-1992"),
    # ---- crypto
    "133741": ("BTC", "crypto", "Bitcoin (CME, 5 BTC); COT from 2018-04-10"),
    "133742": ("BTC_micro", "crypto", "Micro bitcoin (CME, 0.1 BTC), from 2021-05"),
    "1330E1": ("BTC_cboe", "crypto", "Bitcoin XBT (Cboe CFE), 2017-12..2019-05"),
    "133LM1": ("BTC_nano_cb", "crypto", "Nano bitcoin (Coinbase Derivatives), from 2023-11"),
    "133LM4": ("BTC_nano_perp_cb", "crypto", "Nano bitcoin perp-style (Coinbase Derivatives), from 2025-07"),
    "146021": ("ETH", "crypto", "Ether cash-settled (CME, 50 ETH), from 2021-04"),
    "146022": ("ETH_micro", "crypto", "Micro ether (CME), from 2021-12"),
    "146LM1": ("ETH_nano_cb", "crypto", "Nano ether (Coinbase Derivatives), from 2023-11"),
    "146LM3": ("ETH_nano_perp_cb", "crypto", "Nano ether perp-style (Coinbase Derivatives), from 2025-07"),
    "177741": ("SOL", "crypto", "Solana (CME, 500 SOL), from 2025-07"),
    "177742": ("SOL_micro", "crypto", "Micro Solana (CME), from 2025-08"),
    "177LM1": ("SOL_nano_cb", "crypto", "Nano Solana (Coinbase Derivatives), from 2025-02"),
    "177LM3": ("SOL_nano_perp_cb", "crypto", "Nano Solana perp-style (Coinbase Derivatives), from 2025-08"),
    "176740": ("XRP", "crypto", "XRP (CME, 50,000 XRP), from 2025-07"),
}
DISCOVER_PATTERNS = (r"S&P|NASDAQ|RUSSEL|DOW JONES|DJIA|VIX|TREASURY|UST |GOLD|SILVER|COPPER|CRUDE|WTI|NATURAL GAS|NAT GAS|"
                     r"EURO FX|YEN|POUND|FRANC|CANADIAN|AUSTRALIAN|PESO|ZEALAND|DOLLAR INDEX|USD INDEX|BITCOIN|ETHER|SOL|XRP")


# ============================================================================ column maps
def _legacy_map() -> dict[str, str]:
    """raw legacy header with all whitespace removed -> canonical name."""
    m = {"MarketandExchangeNames": "cftc_name", "AsofDateinFormYYMMDD": "yymmdd", "AsofDateinFormYYYY-MM-DD": "date_str",
         "CFTCContractMarketCode": "code", "ContractUnits": "contract_units", "OpenInterest(All)": "oi"}
    for raw, can, sides in (("Noncommercial", "nc", ("Long", "Short", "Spreading")), ("Commercial", "comm", ("Long", "Short")),
                            ("TotalReportable", "totrept", ("Long", "Short")), ("Nonreportable", "nonrept", ("Long", "Short"))):
        for side in sides:
            s = "spread" if side == "Spreading" else side.lower()
            m[f"{raw}Positions-{side}(All)"] = f"{can}_{s}"
            if raw != "Nonreportable":
                m[f"Traders-{raw}-{side}(All)"] = f"tr_{can}_{s}"
    m["Traders-Total(All)"] = "tr_total"
    for g in ("Gross", "Net"):
        for n in ("4", "8"):
            for side in ("Long", "Short"):
                m[f"Concentration-{g}LT={n}TDR-{side}(All)"] = f"conc_{g.lower()}{n}_{side.lower()}"
    return m


def _new_map(kind: str) -> dict[str, str]:
    """raw disaggregated / TFF header -> canonical name."""
    m = {"Market_and_Exchange_Names": "cftc_name", "As_of_Date_In_Form_YYMMDD": "yymmdd",
         "Report_Date_as_YYYY-MM-DD": "date_str", "CFTC_Contract_Market_Code": "code", "Contract_Units": "contract_units",
         "Open_Interest_All": "oi", "Traders_Tot_All": "tr_total"}
    cats = ([("Prod_Merc", "pm", False), ("Swap", "swap", True), ("M_Money", "mm", True)] if kind == "disagg" else
            [("Dealer", "dealer", True), ("Asset_Mgr", "am", True), ("Lev_Money", "lev", True)])
    cats += [("Other_Rept", "oth", True), ("Tot_Rept", "totrept", False), ("NonRept", "nonrept", False)]
    for raw, can, has_spread in cats:
        for side in ("Long", "Short") + (("Spread",) if has_spread else ()):
            pos = f"{raw}_Positions_{side}_All"
            if raw == "Swap" and side != "Long":
                pos = f"Swap__Positions_{side}_All"          # the CFTC header really has a double underscore here
            m[pos] = f"{can}_{side.lower()}"
            if raw != "NonRept":
                m[f"Traders_{raw}_{side}_All"] = f"tr_{can}_{side.lower()}"
    for g in ("Gross", "Net"):
        for n in ("4", "8"):
            for side in ("Long", "Short"):
                m[f"Conc_{g}_LE_{n}_TDR_{side}_All"] = f"conc_{g.lower()}{n}_{side.lower()}"
    return m


COLMAPS = {"legacy": _legacy_map(), "disagg": _new_map("disagg"), "tff": _new_map("tff")}
TEXT_COLS = ("cftc_name", "yymmdd", "date_str", "code", "contract_units")


def _key(fam: str, raw: str) -> str:
    return re.sub(r"\s+", "", raw) if fam.startswith("legacy") else raw.strip()


def read_family(fam: str, codes: set[str], chunksize: int = 50_000) -> tuple[pd.DataFrame, dict]:
    """Stream every zip of one family, keep rows whose contract code is in `codes`."""
    kind = fam.split("_")[0]
    cmap = COLMAPS[kind]
    spec = FAMILIES[fam]
    files = sorted((RAW / fam).glob("*.zip"), key=lambda p: (p.name != spec["hist"][0], p.name))  # history first
    parts, stats = [], {"files": [], "rows_read": 0, "rows_kept": 0, "date_mismatch_yymmdd": 0, "unparsed_dates": 0}
    for order, zp in enumerate(files):
        with zipfile.ZipFile(zp) as z:
            members = [n for n in z.namelist() if n.lower().endswith(".txt")]
            if len(members) != 1:
                raise RuntimeError(f"{zp}: expected one .txt member, got {members}")
            with z.open(members[0]) as fh:
                hdr = fh.readline().decode("latin-1").rstrip("\r\n")
            raw_cols = next(csv.reader([hdr]))
            use = {c: cmap[_key(fam, c)] for c in raw_cols if _key(fam, c) in cmap}
            missing = sorted(set(cmap.values()) - set(use.values()))
            if missing:
                raise RuntimeError(f"{zp.name}: columns not found {missing}")
            dtypes = {c: str for c, v in use.items() if v in TEXT_COLS}
            n_read = 0
            with z.open(members[0]) as fh:
                for ch in pd.read_csv(fh, usecols=list(use), dtype=dtypes, chunksize=chunksize, encoding="latin-1",
                                      low_memory=False):
                    n_read += len(ch)
                    ch = ch.rename(columns=use)
                    ch["code"] = ch["code"].str.strip()
                    ch = ch[ch["code"].isin(codes)]
                    if ch.empty:
                        continue
                    ch = ch.copy()
                    d1 = pd.to_datetime(ch["date_str"].str.strip(), format="mixed", errors="coerce")
                    d2 = pd.to_datetime(ch["yymmdd"].str.strip().str.zfill(6), format="%y%m%d", errors="coerce")
                    stats["date_mismatch_yymmdd"] += int(((d1 != d2) & d1.notna() & d2.notna()).sum())
                    ch["report_date"] = d1.fillna(d2).dt.normalize().astype("datetime64[ns]")
                    stats["unparsed_dates"] += int(ch["report_date"].isna().sum())
                    for c in ch.columns:
                        if c not in TEXT_COLS and c != "report_date":
                            ch[c] = pd.to_numeric(ch[c], errors="coerce").astype("float64")
                    ch["cftc_name"] = ch["cftc_name"].str.strip()
                    ch["contract_units"] = ch["contract_units"].str.strip()
                    ch["_file_order"] = order
                    ch["source_file"] = f"{fam}/{zp.name}"
                    parts.append(ch.drop(columns=["date_str", "yymmdd"]))
            stats["rows_read"] += n_read
            stats["files"].append({"file": f"{fam}/{zp.name}", "member": members[0], "rows": n_read,
                                   "sha256": json.loads((zp.parent / (zp.name + ".meta.json")).read_text()).get("sha256")
                                   if (zp.parent / (zp.name + ".meta.json")).exists() else None})
    df = pd.concat(parts, ignore_index=True)
    df = df.dropna(subset=["report_date"])
    n0 = len(df)
    # later files (yearly, newer years) win over the compressed history file
    df = df.sort_values(["code", "report_date", "_file_order"]).drop_duplicates(["code", "report_date"], keep="last")
    stats["duplicates_dropped"] = n0 - len(df)
    stats["rows_kept"] = len(df)
    df.insert(0, "report", fam)
    return df.drop(columns=["_file_order"]), stats


# ============================================================================ release calendar
# Federal closures on top of pandas' USFederalHolidayCalendar (which has MLK from 1986 and Juneteenth from 2021).
EO_CLOSURES = ["2001-12-24", "2003-12-26", "2007-12-24", "2008-12-26", "2012-12-24", "2014-12-26", "2015-12-24",
               "2018-12-24", "2019-12-24", "2020-12-24", "2024-12-24", "2025-12-24", "2025-12-26"]   # executive orders
MOURNING = ["1994-04-27", "2004-06-11", "2007-01-02", "2018-12-05", "2025-01-09"]   # national days of mourning
WEATHER = ["2003-02-18", "2010-02-08", "2010-02-09", "2010-02-10", "2010-02-11", "2012-10-29", "2012-10-30",
           "2016-01-25", "2016-01-26"]   # OPM closures of DC federal offices (conservative: treated as non-working)

# As-of date -> (release date, how we know).  "announced": CFTC press release / special announcement;
# "bound": exact date not published, a conservative upper bound (no earlier than the true release).
OVERRIDES: dict[str, tuple[str, str]] = {
    # 2013 shutdown (PR 6745-13): first catch-up report 2013-10-25 (10-01 data), two more the week of Oct 28,
    # at least two more the week of Nov 4, normal schedule with the Nov 8 release.
    "2013-10-01": ("2013-10-25", "announced"), "2013-10-08": ("2013-11-01", "bound"),
    "2013-10-15": ("2013-11-01", "bound"), "2013-10-22": ("2013-11-08", "bound"),
    "2013-10-29": ("2013-11-08", "bound"), "2013-11-05": ("2013-11-08", "announced"),
    # 2018-19 shutdown (PR 7864-19): one catch-up report every Tuesday and Friday from 2019-02-01.
    "2018-12-24": ("2019-02-01", "announced"), "2018-12-31": ("2019-02-05", "announced"),
    "2019-01-08": ("2019-02-08", "announced"), "2019-01-15": ("2019-02-12", "announced"),
    "2019-01-22": ("2019-02-15", "announced"), "2019-01-29": ("2019-02-19", "announced"),
    "2019-02-05": ("2019-02-22", "announced"), "2019-02-12": ("2019-02-26", "announced"),
    "2019-02-19": ("2019-03-01", "announced"), "2019-02-26": ("2019-03-05", "announced"),
    "2019-03-05": ("2019-03-08", "announced"),
    # 2023 ION cyber incident (special announcements Feb 24 - Mar 21, 2023)
    "2023-01-31": ("2023-02-24", "announced"), "2023-02-07": ("2023-03-03", "announced"),
    "2023-02-14": ("2023-03-08", "announced"), "2023-02-21": ("2023-03-10", "announced"),
    "2023-02-28": ("2023-03-14", "announced"), "2023-03-07": ("2023-03-16", "announced"),
    "2023-03-14": ("2023-03-21", "announced"),
    # 2025 shutdown (special announcement of Dec 9, 2025: "New Publish Date")
    "2025-09-30": ("2025-11-19", "announced"), "2025-10-07": ("2025-11-21", "announced"),
    "2025-10-14": ("2025-11-25", "announced"), "2025-10-21": ("2025-12-02", "announced"),
    "2025-10-28": ("2025-12-05", "announced"), "2025-11-04": ("2025-12-09", "announced"),
    "2025-11-10": ("2025-12-10", "announced"), "2025-11-18": ("2025-12-12", "announced"),
    "2025-11-25": ("2025-12-15", "announced"), "2025-12-02": ("2025-12-17", "announced"),
    "2025-12-09": ("2025-12-19", "announced"), "2025-12-16": ("2025-12-23", "announced"),
    "2025-12-23": ("2025-12-29", "announced"),
    # 2014-07-07 reports were "inadvertently published on Friday, July 4, 2014 at 3:30 pm" (special announcement)
    "2014-07-01": ("2014-07-04", "announced"),
}
SEMIWEEKLY_FROM = pd.Timestamp("2026-12-14")   # PR 9336-26: Monday data -> Wednesday, Wednesday data -> Friday


def cftc_holidays(start="1985-01-01", end="2030-12-31") -> np.ndarray:
    from pandas.tseries.holiday import USFederalHolidayCalendar
    hol = USFederalHolidayCalendar().holidays(start, end)
    extra = pd.to_datetime(EO_CLOSURES + MOURNING + WEATHER)
    return np.array(sorted(set(hol) | set(extra)), dtype="datetime64[D]")


def release_calendar(dates) -> pd.DataFrame:
    """as-of dates -> release_date (15:30 ET) and the rule used.  Conservative wherever the history is unclear."""
    d = pd.DatetimeIndex(pd.to_datetime(dates)).unique().sort_values()
    hol = cftc_holidays(end=str(max(pd.Timestamp("2030-12-31"), d.max() + pd.Timedelta(days=120)).date()))
    dd = d.values.astype("datetime64[D]")

    def nth_bday_after(x: np.ndarray, n: int) -> np.ndarray:
        # roll back to a working day first, so the count starts strictly after x even when x is a holiday
        return np.busday_offset(np.busday_offset(x, 0, roll="backward", holidays=hol), n, holidays=hol)

    rel = np.empty(len(d), dtype="datetime64[D]")
    rule = np.empty(len(d), dtype=object)
    # 1986-1989: monthly report "published on the 11th or 12th calendar day of the following month"
    m0 = d < "1990-01-01"
    nxt12 = (d[m0].to_period("M") + 1).to_timestamp() + pd.Timedelta(days=11)
    rel[m0] = np.busday_offset(nxt12.values.astype("datetime64[D]"), 0, roll="forward", holidays=hol)
    rule[m0] = "approx_monthly_pre1990"
    # 1990-2000: semi-monthly (1990), every two weeks (1992) on the 6th (1990) / 3rd (1992) business day; weekly
    # only "in 2000".  The files hold weekly rows from 1993, so a row may have been published with the next
    # report: conservative release = 3rd business day after (as-of + 7 days).
    m1 = (d >= "1990-01-01") & (d < "2001-01-01")
    rel[m1] = nth_bday_after(dd[m1] + np.timedelta64(7, "D"), 3)
    rule[m1] = "approx_biweekly_1990_2000"
    m2 = (d >= "2001-01-01") & (d < SEMIWEEKLY_FROM)
    rel[m2] = nth_bday_after(dd[m2], 3)
    rule[m2] = "rule_3rd_business_day"
    m3 = d >= SEMIWEEKLY_FROM
    rel[m3] = nth_bday_after(dd[m3], 2)
    rule[m3] = "rule_2nd_business_day_semiweekly"
    out = pd.DataFrame({"release_date": pd.to_datetime(rel).astype("datetime64[ns]"), "release_rule": rule},
                       index=d.rename("report_date"))
    out["release_date_rule_only"] = out["release_date"]
    for k, (v, how) in OVERRIDES.items():
        k = pd.Timestamp(k)
        if k in out.index:
            out.loc[k, "release_date"] = pd.Timestamp(v)
            out.loc[k, "release_rule"] = f"override_{how}"
    out["release_dt_et"] = (out["release_date"] + pd.Timedelta(hours=15, minutes=30)).dt.tz_localize("America/New_York")
    return out


# ============================================================================ NYSE calendar
def nyse_sessions(until: str = "2030-12-31", start: str = "1980-01-01") -> pd.DatetimeIndex:
    """NYSE sessions in [start, until] from the rules-based calendar nyse_sessions() in src/fetch_cboe_indices.py
    (holiday rules plus the special closures listed there; add new unscheduled closures there). Until 2027-01-02
    this read the Ken French daily factor dates and the Yahoo SPY dates (no longer read, data-terms audit)."""
    src = str(Path(__file__).resolve().parent)
    if src not in sys.path:               # python -I does not put the script folder on sys.path
        sys.path.insert(0, src)
    from fetch_cboe_indices import nyse_sessions as nyse_rule_sessions
    return pd.DatetimeIndex(nyse_rule_sessions(start, until)).astype("datetime64[ns]")


def early_closes(sessions: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Approximate 13:00 ET early closes: day after Thanksgiving, Dec 24 and Jul 3 when they are sessions."""
    s = pd.Series(sessions, index=sessions)
    thx = s[(s.dt.month == 11) & (s.dt.dayofweek == 4) & (s.dt.day >= 23) & (s.dt.day <= 29)]
    e = [d for d in thx if (d - pd.Timedelta(days=1)) not in sessions]          # Friday after a Thursday holiday
    e += [d for d in sessions if (d.month, d.day) in ((12, 24), (7, 3)) and d.year >= 1993]
    return pd.DatetimeIndex(sorted(set(e)))


def availability(cal: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    rel = pd.DatetimeIndex(cal["release_date"])
    pos_after = sessions.searchsorted(rel, side="right")           # first session strictly after release_date
    ec = early_closes(sessions)
    same_day_ok = rel.isin(sessions) & ~rel.isin(ec)             # 15:30 release before the 16:00 close
    pos_close = np.where(same_day_ok, sessions.searchsorted(rel, side="left"), pos_after)
    out = cal.copy()
    out["avail_close"] = sessions[np.minimum(pos_close, len(sessions) - 1)]
    out["avail_date"] = sessions[np.minimum(pos_after, len(sessions) - 1)]
    return out


# ============================================================================ headline (wide) panel
POS_COLS = {"legacy": ["oi", "nc_long", "nc_short", "nc_spread", "comm_long", "comm_short", "nonrept_long", "nonrept_short"],
            "tff": ["oi", "dealer_long", "dealer_short", "am_long", "am_short", "lev_long", "lev_short", "oth_long",
                    "oth_short", "nonrept_long", "nonrept_short"],
            "disagg": ["oi", "pm_long", "pm_short", "swap_long", "swap_short", "mm_long", "mm_short", "oth_long",
                       "oth_short", "nonrept_long", "nonrept_short"]}
NETS = {"legacy": {"nc": ("nc_long", "nc_short"), "comm": ("comm_long", "comm_short"),
                   "smallspec": ("nonrept_long", "nonrept_short")},
        "tff": {"lev": ("lev_long", "lev_short"), "am": ("am_long", "am_short"), "dealer": ("dealer_long", "dealer_short"),
                "othrept": ("oth_long", "oth_short")},
        "disagg": {"mm": ("mm_long", "mm_short"), "pm": ("pm_long", "pm_short"), "swap": ("swap_long", "swap_short"),
                   "othrept": ("oth_long", "oth_short")}}


def _w_const(k):
    return lambda dates: np.full(len(dates), float(k))


def _w_es_big(dates):        # S&P big contract in E-mini ($50) equivalents: $500 until the Nov-1997 split, then $250
    return np.where(dates < pd.Timestamp("1997-11-01"), 10.0, 5.0)


def _w_rty_cme_mini(dates):  # CME E-mini Russell: $100 (2002-2008) then $50 (2017-) -> in $50 units
    return np.where(dates < pd.Timestamp("2010-01-01"), 2.0, 1.0)


def _w_rty_ice_mini(dates):  # ICE Russell mini: $100 until 2016-11-29, $50 from 2016-12-06
    return np.where(dates < pd.Timestamp("2016-12-01"), 2.0, 1.0)


# market -> dict(kind, official consolidated code (optional), synthetic components {code: weight fn}, splice codes)
HEADLINE = {
    "SP500": {"kind": "fin", "official": "13874+", "base": "13874A", "cons_factor": 5.0,
              "synthetic": {"138741": _w_es_big, "13874A": _w_const(1)}},
    "NDX": {"kind": "fin", "official": "20974+", "base": "209742", "cons_factor": 5.0,
            "synthetic": {"209741": _w_const(5), "209742": _w_const(1)}},
    "DJIA": {"kind": "fin", "official": "12460+", "base": "124603", "cons_factor": 2.0,
             "synthetic": {"124601": _w_const(2), "124603": _w_const(1)}},
    "RUT": {"kind": "fin", "synthetic": {"239741": _w_const(10), "239742": _w_rty_cme_mini, "23977A": _w_rty_ice_mini,
                                          "239777": _w_const(10)}},
    "SP400": {"kind": "fin", "codes": ["33874A"]},
    "VIX": {"kind": "fin", "codes": ["1170E1"]},
    "UST2Y": {"kind": "fin", "codes": ["042601"]}, "UST5Y": {"kind": "fin", "codes": ["044601"]},
    "UST10Y": {"kind": "fin", "codes": ["043602"]}, "ULTRA10Y": {"kind": "fin", "codes": ["043607"]},
    "USTBOND": {"kind": "fin", "codes": ["020601"]}, "ULTRABOND": {"kind": "fin", "codes": ["020604"]},
    "EUR": {"kind": "fin", "codes": ["099741"], "start": "1999-01-01"},
    "JPY": {"kind": "fin", "codes": ["097741"]}, "GBP": {"kind": "fin", "codes": ["096742", "096741"]},
    "CHF": {"kind": "fin", "codes": ["092741"]}, "CAD": {"kind": "fin", "codes": ["090741"]},
    "AUD": {"kind": "fin", "codes": ["232741"]}, "MXN": {"kind": "fin", "codes": ["095741"]},
    "NZD": {"kind": "fin", "codes": ["112741"]}, "DXY": {"kind": "fin", "codes": ["098662", "098661"]},
    "BTC": {"kind": "fin", "codes": ["133741"]}, "ETH": {"kind": "fin", "codes": ["146021"]},
    "SOL": {"kind": "fin", "codes": ["177741"]}, "XRP": {"kind": "fin", "codes": ["176740"]},
    "GOLD": {"kind": "com", "codes": ["088691"]}, "SILVER": {"kind": "com", "codes": ["084691"]},
    "COPPER": {"kind": "com", "codes": ["085692", "085691"]}, "WTI": {"kind": "com", "codes": ["067651"]},
    "NATGAS": {"kind": "com", "codes": ["023651"]},
}
CONS_START = pd.Timestamp("2010-06-15")


def _family_positions(long: pd.DataFrame, fam: str, spec: dict) -> pd.DataFrame:
    """Per report_date positions for one headline market and one report family (weighted sums / splices)."""
    kind = fam.split("_")[0]
    cols = POS_COLS[kind]
    x = long[long["report"] == fam]
    if "codes" in spec:                                   # priority splice: first code available on each date wins
        out = None
        for c in spec["codes"]:
            y = x[x["code"] == c].set_index("report_date")[cols]
            out = y if out is None else out.combine_first(y)
        if out is not None and "start" in spec:
            out = out[out.index >= pd.Timestamp(spec["start"])]
        return out if out is not None else pd.DataFrame(columns=cols)
    comp = []
    for c, wfn in spec["synthetic"].items():
        y = x[x["code"] == c].set_index("report_date")[cols]
        if len(y):
            comp.append(y.mul(wfn(y.index), axis=0))
    syn = pd.concat(comp).groupby(level=0).sum(min_count=1) if comp else pd.DataFrame(columns=cols)
    if "official" not in spec:
        return syn
    off = _official_scaled(x, spec, cols)
    return pd.concat([syn[syn.index < CONS_START], off[off.index >= CONS_START]]).sort_index()


def _official_scaled(x: pd.DataFrame, spec: dict, cols: list[str]) -> pd.DataFrame:
    """Official consolidated positions in E-mini equivalents.  The CFTC series is in big-contract equivalents until
    2023-04-25 and in E-mini equivalents (incl. micros) from 2023-05-02; the units text in the files is unreliable,
    so detect: in E-mini units the consolidated OI can never be below the E-mini's own OI."""
    off = x[x["code"] == spec["official"]].set_index("report_date")[cols]
    if not len(off):
        return off
    b = x[x["code"] == spec["base"]].set_index("report_date")["oi"].reindex(off.index)
    big_units = (off["oi"] < 0.999 * b) | (b.isna() & (off.index < pd.Timestamp("2023-05-01")))
    return off.mul(np.where(big_units, spec["cons_factor"], 1.0), axis=0)


def build_headline(long: pd.DataFrame, cal: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    cols, checks = {}, {}
    for mkt, spec in HEADLINE.items():
        fams = ["legacy_fut", "tff_fut"] if spec["kind"] == "fin" else ["legacy_fut", "disagg_fut"]
        for fam in fams:
            kind = fam.split("_")[0]
            p = _family_positions(long, fam, spec)
            if p is None or len(p) == 0:
                continue
            oi = p["oi"].where(p["oi"] > 0)
            for nm, (lc, sc) in NETS[kind].items():
                cols[f"{mkt}_{nm}_net_oi"] = (p[lc] - p[sc]) / oi
            if kind == "legacy":
                cols[f"{mkt}_oi"] = p["oi"]
        if "official" in spec:                              # check the synthetic splice against the official series
            for fam, nm in (("tff_fut", "lev"), ("legacy_fut", "nc")):
                kind = fam.split("_")[0]
                x = long[long["report"] == fam]
                comp = []
                for c, wfn in spec["synthetic"].items():
                    y = x[x["code"] == c].set_index("report_date")[POS_COLS[kind]]
                    if len(y):
                        comp.append(y.mul(wfn(y.index), axis=0))
                syn = pd.concat(comp).groupby(level=0).sum(min_count=1)
                off = _official_scaled(x, spec, POS_COLS[kind])
                big = list(spec["synthetic"])[0]
                bigdates = x[x["code"] == big]["report_date"]
                j = syn.join(off, lsuffix="_s", rsuffix="_o", how="inner")
                j = j[j.index.isin(bigdates)]                 # only dates when the big contract still reported
                lc, sc = NETS[kind][nm]
                rs = (j[f"{lc}_s"] - j[f"{sc}_s"]) / j["oi_s"]
                ro = (j[f"{lc}_o"] - j[f"{sc}_o"]) / j["oi_o"]
                if len(j):
                    oir = j["oi_o"] / j["oi_s"]
                    checks[f"{mkt}_{fam}_{nm}_net_oi_synthetic_vs_official"] = {
                        "n_dates": int(len(j)), "first": str(j.index.min().date()), "last": str(j.index.max().date()),
                        "corr": round(float(rs.corr(ro)), 6), "max_abs_diff": round(float((rs - ro).abs().max()), 6),
                        "median_abs_diff": round(float((rs - ro).abs().median()), 6),
                        "oi_official_scaled_over_synthetic_min": round(float(oir.min()), 6),
                        "oi_official_scaled_over_synthetic_max": round(float(oir.max()), 6)}
    wide = pd.DataFrame(cols).sort_index()
    wide.index.name = "report_date"
    wide = wide.join(cal[["release_date", "release_rule", "avail_close", "avail_date"]], how="left")
    wide = wide.reset_index().sort_values(["avail_date", "report_date"])
    n0 = len(wide)
    wide = wide.drop_duplicates("avail_date", keep="last").set_index("avail_date")   # latest as-of per session
    checks["wide_rows_dropped_same_avail_date"] = int(n0 - len(wide))
    front = ["report_date", "release_date", "release_rule", "avail_close"]
    wide = wide[front + [c for c in wide.columns if c not in front]]
    return wide, checks


# ============================================================================ checks
def quality_checks(long: pd.DataFrame, cal: pd.DataFrame) -> dict:
    q: dict = {}
    # identities: long side and short side sum to open interest
    ident = {"legacy": (["nc_long", "nc_spread", "comm_long", "nonrept_long"], ["nc_short", "nc_spread", "comm_short", "nonrept_short"]),
             "tff": (["dealer_long", "dealer_spread", "am_long", "am_spread", "lev_long", "lev_spread", "oth_long", "oth_spread", "nonrept_long"],
                     ["dealer_short", "dealer_spread", "am_short", "am_spread", "lev_short", "lev_spread", "oth_short", "oth_spread", "nonrept_short"]),
             "disagg": (["pm_long", "swap_long", "swap_spread", "mm_long", "mm_spread", "oth_long", "oth_spread", "nonrept_long"],
                        ["pm_short", "swap_short", "swap_spread", "mm_short", "mm_spread", "oth_short", "oth_spread", "nonrept_short"])}
    for fam in FAMILIES:
        x = long[long["report"] == fam]
        kind = fam.split("_")[0]
        L, S = ident[kind]
        tol = np.maximum(2.0, 1e-6 * x["oi"].abs())
        okL = ((x[L].sum(axis=1, min_count=len(L)) - x["oi"]).abs() <= tol)
        okS = ((x[S].sum(axis=1, min_count=len(S)) - x["oi"]).abs() <= tol)
        okT = ((x["totrept_long"] + x["nonrept_long"] - x["oi"]).abs() <= tol)
        num = x.select_dtypes("number")
        q[fam] = {"rows": int(len(x)), "codes": int(x["code"].nunique()), "report_dates": int(x["report_date"].nunique()),
                  "first": str(x["report_date"].min().date()), "last": str(x["report_date"].max().date()),
                  "identity_long_side_eq_oi_share": round(float(okL.mean()), 5),
                  "identity_short_side_eq_oi_share": round(float(okS.mean()), 5),
                  "identity_totrept_plus_nonrept_eq_oi_share": round(float(okT.mean()), 5),
                  "negative_values": int((num < 0).sum().sum()),
                  "oi_zero_rows": int((x["oi"] == 0).sum()),
                  "missing_share_by_column": {c: round(float(v), 4) for c, v in x[num.columns].isna().mean().items() if v > 0}}
    # cross-family: legacy and TFF/disaggregated open interest of the same code/date must agree
    leg = long[long["report"] == "legacy_fut"].set_index(["code", "report_date"])["oi"]
    for fam in ("tff_fut", "disagg_fut"):
        o = long[long["report"] == fam].set_index(["code", "report_date"])["oi"]
        j = pd.concat([leg, o], axis=1, keys=["a", "b"], join="inner")
        q[f"oi_legacy_fut_vs_{fam}_equal_share"] = round(float((j["a"] - j["b"]).abs().le(0.5).mean()), 5) if len(j) else None
    # gaps between consecutive report dates (weekly era)
    rd = pd.DatetimeIndex(sorted(long.loc[long["report"] == "legacy_fut", "report_date"].unique()))
    gaps = pd.Series(rd[1:] - rd[:-1], index=rd[1:])
    wk = gaps[gaps.index >= "1994-01-01"]
    q["report_date_gaps_over_8_days_since_1994"] = [{"after": str((d - g).date()), "next": str(d.date()), "days": int(g.days)}
                                                   for d, g in wk[wk > pd.Timedelta(days=8)].items()]
    q["report_weekday_counts"] = {str(k): int(v) for k, v in pd.Series(rd.day_name()).value_counts().items()}
    lat = (pd.DatetimeIndex(cal["release_date"]) - cal.index).days
    q["release_latency_days_by_rule"] = {r: {"n": int((cal["release_rule"] == r).sum()),
                                             "min": int(lat[cal["release_rule"] == r].min()),
                                             "median": float(np.median(lat[cal["release_rule"] == r])),
                                             "max": int(lat[cal["release_rule"] == r].max())}
                                         for r in sorted(cal["release_rule"].unique())}
    return q


# Dated examples from CFTC announcements / schedules: as-of date -> documented release date.
RELEASE_TESTS = [
    ("2008-12-22", "2008-12-29", "special announcement Dec 2008: releases Monday Dec 29 (Monday data) and Monday Jan 5"),
    ("2008-12-30", "2009-01-05", "same announcement"),
    ("2009-12-29", "2010-01-04", "special announcement: 'COT data published on January 4 (as of December 29)'"),
    ("2010-04-20", "2010-04-23", "special announcement: 'reports published on April 23, 2010 for trade date April 20, 2010'"),
    ("2010-05-18", "2010-05-21", "special announcement: trade date May 18, 2010, reports published on May 21, 2010"),
    ("2010-08-17", "2010-08-20", "special announcement: trade date August 17, 2010, report published on August 20, 2010"),
    ("2011-11-08", "2011-11-14", "special announcement: 'scheduled to publish on Monday, November 14, for the week of Tuesday, November 8'"),
    ("2014-07-01", "2014-07-04", "special announcement: reports 'inadvertently published on Friday, July 4, 2014 at 3:30 pm'"),
    ("2015-06-30", "2015-07-06", "special announcement: complete report released Monday July 6 (premature incomplete release on July 3)"),
    ("2018-09-18", "2018-09-21", "special announcement: 'published on September 21, 2018 for records dated September 18, 2018'"),
    ("2018-12-24", "2019-02-01", "PR 7864-19 catch-up schedule"),
    ("2019-03-05", "2019-03-08", "PR 7864-19: back on schedule"),
    ("2019-03-26", "2019-03-29", "special announcement: trade date March 26, 2019, reports published on March 29, 2019"),
    ("2019-10-15", "2019-10-18", "special announcement: trade date October 15, 2019, reports published on October 18, 2019"),
    ("2021-06-15", "2021-06-21", "special announcement: Juneteenth, data from Tuesday June 15 published Monday June 21, 2021"),
    ("2023-01-31", "2023-02-24", "ION special announcement Feb 24, 2023"),
    ("2023-03-14", "2023-03-21", "ION special announcement Mar 21, 2023"),
    ("2025-01-07", "2025-01-13", "special announcement: Carter day of mourning, released Monday January 13, 2025"),
    ("2025-09-30", "2025-11-19", "special announcement Dec 9, 2025 (shutdown catch-up)"),
    ("2025-12-23", "2025-12-29", "special announcement Dec 9, 2025: publication returns to normal schedule"),
    ("2026-12-08", "2026-12-11", "2026 release schedule page"),
    ("2026-12-14", "2026-12-16", "PR 9336-26: first semiweekly report Dec 16 with data as of Dec 14"),
    ("2026-12-16", "2026-12-18", "2026 release schedule page"),
    ("2026-12-21", "2026-12-23", "2026 release schedule page"),
    ("2026-12-28", "2026-12-30", "2026 release schedule page"),
]
# the 'Original Publish Date' column of the Dec 9, 2025 table is an independent test of the plain 3-business-day rule
RULE_ONLY_TESTS = [("2025-09-30", "2025-10-03"), ("2025-10-07", "2025-10-10"), ("2025-10-14", "2025-10-17"),
                   ("2025-10-21", "2025-10-24"), ("2025-10-28", "2025-10-31"), ("2025-11-04", "2025-11-07"),
                   ("2025-11-10", "2025-11-14"), ("2025-11-18", "2025-11-21"), ("2025-11-25", "2025-12-01"),
                   ("2025-12-02", "2025-12-05"), ("2025-12-09", "2025-12-12"), ("2025-12-16", "2025-12-19"),
                   ("2025-12-23", "2025-12-29")]


def release_tests(cal: pd.DataFrame) -> dict:
    res = []
    for a, r, src in RELEASE_TESTS:
        a = pd.Timestamp(a)
        got = cal["release_date"].get(a)
        res.append({"as_of": str(a.date()), "expected": r, "got": None if got is None else str(got.date()),
                    "in_data": got is not None, "pass": (got is not None and str(got.date()) == r), "source": src})
    alt = release_calendar(pd.DatetimeIndex([pd.Timestamp(a) for a, _ in RULE_ONLY_TESTS]))
    ro = [{"as_of": a, "expected_original": r, "rule": str(alt.loc[pd.Timestamp(a), "release_date_rule_only"].date()),
           "pass": str(alt.loc[pd.Timestamp(a), "release_date_rule_only"].date()) == r} for a, r in RULE_ONLY_TESTS]
    return {"documented_examples": res, "n_pass": sum(x["pass"] for x in res), "n_tests": len(res),
            "rule_only_vs_2025_original_schedule": ro, "rule_only_n_pass": sum(x["pass"] for x in ro)}


# ============================================================================ build
def build(out_dir=None) -> dict:
    """Build from the raw zips. out_dir: folder for the two parquet files and build_summary.json (default:
    data/clean/ for the parquet files and data/raw/cftc/ for build_summary.json)."""
    t0 = time.time()
    clean = Path(out_dir) if out_dir else CLEAN
    summary_path = (Path(out_dir) if out_dir else RAW) / "build_summary.json"
    codes = set(MARKETS)
    parts, stats = [], {}
    for fam in FAMILIES:
        if not any((RAW / fam).glob("*.zip")):
            print(f"  no raw files for {fam}; skipped", flush=True)
            continue
        df, st = read_family(fam, codes)
        parts.append(df)
        stats[fam] = st
        print(f"  {fam}: read {st['rows_read']:,} rows, kept {st['rows_kept']:,} ({df['code'].nunique()} codes), "
              f"dups dropped {st['duplicates_dropped']}, yymmdd mismatches {st['date_mismatch_yymmdd']}", flush=True)
    long = pd.concat(parts, ignore_index=True)
    del parts
    long["market"] = long["code"].map(lambda c: MARKETS[c][0])
    long.loc[(long["code"] == "099741") & (long["report_date"] < "1999-01-01"), "market"] = "ECU"
    long["group"] = long["code"].map(lambda c: MARKETS[c][1])
    cal = release_calendar(long["report_date"].unique())
    sessions = nyse_sessions(until=str(max(pd.Timestamp("2030-12-31"),
                                           cal["release_date"].max() + pd.Timedelta(days=60)).date()))
    cal = availability(cal, sessions)
    long = long.merge(cal[["release_date", "release_dt_et", "release_rule", "avail_close", "avail_date"]],
                      left_on="report_date", right_index=True, how="left")
    front = ["report", "code", "market", "group", "cftc_name", "contract_units", "release_date", "release_dt_et",
             "release_rule", "avail_close", "avail_date", "source_file"]
    num = [c for c in long.columns if c not in front and c != "report_date"]
    long = long.sort_values(["report_date", "report", "code"]).set_index("report_date")
    long = long[front + num]
    for c in ("report", "code", "market", "group", "release_rule", "source_file", "contract_units", "cftc_name"):
        long[c] = long[c].astype("category")
    clean.mkdir(parents=True, exist_ok=True)
    long.to_parquet(clean / "cftc_cot_w.parquet")
    lr = long.reset_index()
    wide, hchecks = build_headline(lr, cal)
    wide.to_parquet(clean / "cftc_cot_net_w.parquet")
    q = quality_checks(lr, cal)
    rt = release_tests(cal)
    cov = (lr.groupby(["report", "market", "code"], observed=True)["report_date"]
             .agg(first="min", last="max", n="nunique").reset_index())
    cov["first"] = cov["first"].dt.strftime("%Y-%m-%d")
    cov["last"] = cov["last"].dt.strftime("%Y-%m-%d")
    wide_cov = {c: {"first": str(wide[c].first_valid_index().date()), "last": str(wide[c].last_valid_index().date()),
                    "n": int(wide[c].notna().sum())}
                for c in wide.columns if c.endswith("_net_oi") or c.endswith("_oi")
                if wide[c].notna().any()}
    import resource
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    summary = {"built_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
               "seconds": round(time.time() - t0, 1), "peak_rss_mb": round(peak_mb, 1),
               "long_shape": list(long.shape), "wide_shape": list(wide.shape), "read_stats": stats,
               "quality": q, "release_tests": rt, "headline_checks": hchecks,
               "coverage_long": cov.to_dict(orient="records"), "coverage_wide": wide_cov,
               "calendar_rules": {r: int(v) for r, v in cal["release_rule"].value_counts().items()}}
    summary["calendar"] = ("NYSE sessions: nyse_sessions() in src/fetch_cboe_indices.py (rules plus listed special "
                           "closures); avail_close / avail_date use it")
    summary_path.write_text(json.dumps(summary, indent=1, default=str))
    print(f"  wrote cftc_cot_w.parquet {long.shape} and cftc_cot_net_w.parquet {wide.shape} to {clean.name}/; "
          f"release tests {rt['n_pass']}/{rt['n_tests']}, rule-only {rt['rule_only_n_pass']}/{len(RULE_ONLY_TESTS)}; "
          f"peak RSS {peak_mb:.0f} MB; {time.time()-t0:.0f}s", flush=True)
    return summary


def discover() -> None:
    """Print every contract in the newest legacy files whose name matches DISCOVER_PATTERNS."""
    rx = re.compile(DISCOVER_PATTERNS, re.I)
    for fam in ("legacy_fut", "legacy_comb"):
        files = sorted((RAW / fam).glob("*.zip"))
        if not files:
            continue
        zp = files[-1] if files[-1].name != FAMILIES[fam]["hist"][0] else files[0]
        with zipfile.ZipFile(zp) as z:
            m = z.namelist()[0]
            x = pd.read_csv(z.open(m), usecols=[0, 2, 3], dtype=str, encoding="latin-1")
        x.columns = ["name", "date", "code"]
        x["code"] = x["code"].str.strip()
        g = x.groupby("code").agg(name=("name", "last"), last=("date", "max"), n=("date", "size")).reset_index()
        g = g[g["name"].str.contains(rx)]
        print(f"== {zp.name}: {len(g)} matching contracts (* = in MARKETS)")
        for r in g.itertuples():
            print(f"  {'*' if r.code in MARKETS else ' '} {r.code:7s} {r.last}  n={r.n:3d}  {r.name.strip()}")


# ============================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=int, default=1986)
    ap.add_argument("--end", type=int, default=dt.date.today().year)
    ap.add_argument("--update", action="store_true", help="update mode (default behaviour; kept for clarity)")
    ap.add_argument("--refresh-all", action="store_true", help="re-request every file (conditional GET)")
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--discover", action="store_true")
    ap.add_argument("--out-dir", default=None, help="write the parquet files and build_summary.json here (offline "
                                                    "test; default data/clean and data/raw/cftc)")
    a = ap.parse_args(argv)
    if a.discover:
        discover()
        return
    if not a.build_only:
        rep = download(a.start, a.end, a.refresh_all)
        (RAW / "download_log.json").write_text(json.dumps(rep, indent=1))
    if a.download_only:
        return
    build(a.out_dir)


if __name__ == "__main__":
    main()
