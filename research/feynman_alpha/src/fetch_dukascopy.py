#!/usr/bin/env python3
"""D5 -- Dukascopy 1-minute BID/ASK candles -> US/Eastern 1-minute files and a 5-minute panel (re-runnable).

STATUS (checked 2027-01-01): NOTHING WAS DOWNLOADED FOR D5.
Dukascopy's website Terms of Use (https://www.dukascopy.com/swiss/english/legal-pages/terms-of-use/) forbid using any
"scraper", "robot", "bot" or other automated tool "to access, acquire, copy, or monitor ... any data or content found on
or accessed through the WEBSITE ... without the prior express written consent of DUKASCOPY", say that the information
"may not be used to construct a database of any kind", and license downloads "ONLY for your own personal,
non-commercial use" (full quotes: TERMS_QUOTES below and results/D5_data.json). The historical datafeed
(datafeed.dukascopy.com) is the back end of the website's historical-data tool, so:

  * `download` / `update` are DISABLED. They raise DataTermsBlocked before any request, whatever the command line
    says: dukascopy_blocked() is called unconditionally, and check_fetch_allowed() refuses every datafeed URL because
    datafeed.dukascopy.com is on the do-not-fetch list in src/data_terms.py (data-terms audit, 2027-01-02; no written
    consent is on file). No command-line flag or consent string opens them. If Dukascopy ever grants prior express
    written consent, the block is lifted in one reviewed change: record the consent reference in src/data_terms.py,
    remove datafeed.dukascopy.com from DO_NOT_FETCH there, and remove the dukascopy_blocked() calls in download() and
    main() below.
  * `build` works on files the user obtained legitimately and never touches the network:
      - datafeed files  data/raw/dukascopy/bi5/<INST>/<YYYY>/<YYYYMMDD>_<BID|ASK>.bi5   (written by `download`)
      - CSV exports from Dukascopy's own tools (web Historical Data Export, JForex Historical Data Manager) saved in
        data/raw/dukascopy/csv/ ; the file name must contain the instrument (e.g. USA500.IDX or USA500IDXUSD) and
        BID or ASK, e.g. USA500.IDXUSD_Candlestick_1_M_BID_01.01.2014-31.12.2014.csv (time column in GMT/UTC, or with
        a GMT+hhmm suffix, or pass --csv-tz)
      - --use-legacy-caches (the round-3 BID-only caches data/cache_N2/duka_raw and data/cache_N2V/duka_raw) is
        disabled: those files were fetched by automated download without Dukascopy's consent, so the flag raises
        (data-terms audit, 2027-01-02; DATA_LICENSES.md).

Commands
  python3 src/fetch_dukascopy.py status                  # terms decision + inventory of local files; no network
  python3 src/fetch_dukascopy.py report                  # (re)write data/private_results/D5_data.json (full) and
                                                         # its public copy results/D5_data.json (public_report())
  python3 src/fetch_dukascopy.py build [--inst ...] [--start 2014] [--end 2026] [--force] [--ref-close FILE]
  python3 src/fetch_dukascopy.py download                # DISABLED: exits with code 2 before any request
  python3 src/fetch_dukascopy.py update                  # DISABLED: exits with code 2 before any request
  python3 src/fetch_dukascopy.py selftest                # synthetic-data test (temp dir only, no network)

Outputs of `build` (timestamps are bar STARTS in America/New_York; DST from the IANA tz database):
  data/clean/duka_1m/duka_1m_<INST>_<YYYY>.parquet  (one file per instrument per ET calendar year)
      index ts_et = minute start; bid_o bid_h bid_l bid_c bid_v ask_o ask_h ask_l ask_c ask_v rth.
      Only minutes with quote activity are kept (Dukascopy fills closed minutes with flat zero-volume candles).
      The close of the candle starting at ts_et is the last quote before ts_et + 1 min: known at ts_et + 1 min.
  data/clean/duka_5m.parquet  long panel, index ts_et = 5-minute bar start, column inst; mid_o mid_h mid_l mid_c
      (mid = (bid + ask) / 2 component-wise per 1-minute candle), bid_c, ask_c, spread_bp (at the bar close),
      spread_bp_mean, vol_bid, vol_ask (Dukascopy's own volume units), n_min (active 1-minute candles in the bar),
      rth (NYSE regular session 09:30-16:00 ET, 13:00 on early-close days), trade_date, adj (multiply a stock CFD
      price by adj to put it on the latest share basis; 1 elsewhere). Values of bar ts_et are known at ts_et + 5 min.
  data/private_results/D5_data.json 'build' section (change with --report; never under results/ or report/):
      coverage, missing days, spreads, price-scale detection, DST and split checks. This full copy holds price levels
      of the source (price_median_by_year, scale.median_price, scale.raw_median_integer), so it stays private; the
      `report` command writes the public copy results/D5_data.json without them and without machine paths.
      The 16:00 CFD-versus-official-close basis / drift / timing check needs a licensed daily close series (pass it
      with --ref-close). None is in the project, so the check is skipped. The frozen round-3 Yahoo panels are never
      read (data-terms audit, 2027-01-02: Yahoo data are frozen and not used for new analysis).
Resource use: single process, BLAS threads = 1, one instrument-year in memory at a time (< 0.5 GB).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import email.utils  # noqa: E402
import json  # noqa: E402
import lzma  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_terms import (DataTermsBlocked, PRIVATE_RESULTS, check_fetch_allowed, dukascopy_blocked,  # noqa: E402
                        get_checked, private_path, rel)

RAW_DIR = ROOT / "data" / "raw" / "dukascopy"
CLEAN_DIR = ROOT / "data" / "clean"
REPORT_NAME = "D5_data.json"
REPORT_PATH = PRIVATE_RESULTS / REPORT_NAME      # full report (git-ignored): default --report of build and update
PUBLIC_REPORT = ROOT / "results" / REPORT_NAME   # public copy: written only by `report`, through public_report()
PUBLIC_DIRS = (ROOT / "results", ROOT / "report")
# The frozen Yahoo panels in data/clean (round 1 stk_*, etf_ret_d, etf_dollarvol_d; round 3 y3_*) are never read here.
# build() ignores any reference file with one of these names and skips the basis check instead.
FROZEN_YAHOO_NAMES = ("y3_", "stk_", "etf_ret_d", "etf_dollarvol_d", "yahoo")
BASIS_SKIPPED = ("skipped: the 16:00 CFD-versus-official-close basis check needs a licensed close series "
                 "(none in the project; the frozen round-3 Yahoo files are not used)")
LEGACY_DIRS = (ROOT / "data" / "cache_N2" / "duka_raw", ROOT / "data" / "cache_N2V" / "duka_raw")
ROUND3_LEGACY_DIRS = LEGACY_DIRS   # the real round-3 caches: reading them is refused (see _refuse_round3_legacy)
LEGACY_DERIVED = (ROOT / "data" / "cache_N2" / "cfd_USA500IDXUSD_prices.parquet",
                  ROOT / "data" / "cache_N2V" / "cfd_USA500IDXUSD.parquet",
                  ROOT / "data" / "cache_N2V" / "cfd_USATECHIDXUSD.parquet")
ET = "America/New_York"
UA = "research-script/1.0"
# used only by download(), which raises DataTermsBlocked before any request (no written consent from Dukascopy)
URL = "https://datafeed.dukascopy.com/datafeed/{inst}/{y:04d}/{m0:02d}/{d:02d}/{side}_candles_min_1.bi5"
SIDES = ("BID", "ASK")
MAX_RATE = 2.0           # hard cap, requests per second (single connection)
DEFAULT_RATE = 0.5       # one request every 2 s (relevant only if the block is ever lifted)
BUILD_VERSION = 1
PROJECT_START = 2014

# ----------------------------------------------------------------------------- terms of use (checked 2027-01-01)
TERMS_URL = "https://www.dukascopy.com/swiss/english/legal-pages/terms-of-use/"
TERMS_CHECKED = "2027-01-01"
TERMS_QUOTES = {
    "automated_access": ('You shall not use or attempt to use any "scraper," "robot," "bot," "spider," "data mining," '
                         '"computer code," or any other automate device, program, tool, algorithm, process or methodology '
                         'to access, acquire, copy, or monitor any portion of the WEBSITE, any data or content found on or '
                         'accessed through the WEBSITE, or any other WEBSITE information without the prior express written '
                         'consent of DUKASCOPY.'),
    "database": ('The WEBSITE and the information contained therein may not be used to construct a database of any kind. '
                 'Nor may the WEBSITE be stored (in its entirety or in any part) in databases for access by you or any '
                 'third party or to distribute any database WEBSITEs containing all or part of the WEBSITE.'),
    "licence": ('Such download is licensed to you by DUKASCOPY ONLY for your own personal, non-commercial use in '
                'accordance with the TCU and does not transfer any other rights to you.'),
    "non_commercial": ('you agree to use the WEBSITE solely for your own non-commercial use and benefit, and not for '
                       'resale or other transfer or disposition to, or use by or for the benefit of, any other person or '
                       'entity.'),
    "headers": ('You may not forge headers or otherwise manipulate identifiers in order to disguise the origin of any '
                'other content.'),
    "load": ('You may neither take nor attempt any action that, in the sole discretion of DUKASCOPY, imposes or may impose '
             'an unreasonable or disproportionately large load or burden on the WEBSITE or the infrastructure of the '
             'WEBSITE.'),
}
LLMS_URL = "https://www.dukascopy.com/llms.txt"
LLMS_QUOTES = [
    "We do not mind being read. We mind the speed: the same servers show these pages to people, and heavy parallel "
    "traffic makes the site slow for them.",
    "Open one page at a time and wait at least 10 seconds between requests. Count all your workers and IP addresses "
    "together.",
    "After a 429 or 503 response, wait for the number of seconds in Retry-After.",
]


def _I(name, label, cls, group, minute_start, tick_start, decimals, prange, refs=(), check_time="16:00", splits=None,
       default=True, note=""):
    eff = minute_start if (minute_start and minute_start > "2000-01-01") else tick_start
    return dict(name=name, label=label, cls=cls, group=group, minute_start=minute_start, tick_start=tick_start,
                effective_start=eff, decimals=decimals, prange=prange, refs=list(refs), check_time=check_time,
                splits=dict(splits or {}), default=default, note=note)


# Codes, names and history start dates: Dukascopy's instrument list as recorded in the open-source (unaffiliated)
# dukascopy-node metadata file src/utils/instrument-meta-data/generated/instrument-meta-data.json (read 2027-01-01).
# decimals = default price decimals of the datafeed integers (verified / overridden by detect_scale at build time).
# splits = known share splits (effective date: ratio) used to test whether Dukascopy's stock CFD history is adjusted.
INSTRUMENTS: dict[str, dict] = {
    "USA500IDXUSD": _I("USA500.IDX/USD", "SPX500", "index_cfd", "us_equity", "2011-09-18", "2012-01-16", 3,
                       (500, 20000), ("^GSPC", "SPY")),
    "USATECHIDXUSD": _I("USATECH.IDX/USD", "NDX100", "index_cfd", "us_equity", "2011-09-18", "2013-01-01", 3,
                        (1000, 80000), ("^NDX", "QQQ")),
    "USA30IDXUSD": _I("USA30.IDX/USD", "DJI30", "index_cfd", "us_equity", "2013-09-30", "2013-01-01", 3,
                      (5000, 150000), ("^DJI", "DIA")),
    "USSC2000IDXUSD": _I("USSC2000.IDX/USD", "RUT2000", "index_cfd", "us_equity", "2018-08-08", None, 3,
                         (300, 8000), ("^RUT", "IWM"), note="'US Small Cap 2000' CFD (Russell 2000 proxy)"),
    "TSLAUSUSD": _I("TSLA.US/USD", "TSLA", "stock_cfd", "us_equity", None, "2017-01-26", 3, (1, 20000), ("TSLA",),
                    splits={"2020-08-31": 5, "2022-08-25": 3}),
    "NVDAUSUSD": _I("NVDA.US/USD", "NVDA", "stock_cfd", "us_equity", None, "2017-01-26", 3, (1, 20000), ("NVDA",),
                    splits={"2021-07-20": 4, "2024-06-10": 10}),
    "AAPLUSUSD": _I("AAPL.US/USD", "AAPL", "stock_cfd", "us_equity", None, "2017-01-26", 3, (1, 20000), ("AAPL",),
                    splits={"2020-08-31": 4}),
    "MSFTUSUSD": _I("MSFT.US/USD", "MSFT", "stock_cfd", "us_equity", "2015-08-26", "2017-01-26", 3, (1, 20000),
                    ("MSFT",)),
    "AMZNUSUSD": _I("AMZN.US/USD", "AMZN", "stock_cfd", "us_equity", None, "2017-01-26", 3, (1, 20000), ("AMZN",),
                    splits={"2022-06-06": 20}),
    "FBUSUSD": _I("FB.US/USD", "META", "stock_cfd", "us_equity", None, "2017-01-26", 3, (1, 20000), ("META",),
                  note="Meta Platforms is still listed under the old code FB.US/USD"),
    "GOOGLUSUSD": _I("GOOGL.US/USD", "GOOGL", "stock_cfd", "us_equity", None, "2017-01-26", 3, (1, 20000),
                     ("GOOGL",), splits={"2022-07-18": 20}),
    "XAUUSD": _I("XAU/USD", "XAUUSD", "metal", "global", "2003-05-05", "2003-05-05", 3, (500, 10000),
                 ("GC=F", "GLD"), check_time="13:30", note="spot gold; compared with COMEX GC=F (settles 13:30 ET)"),
    "LIGHTCMDUSD": _I("LIGHT.CMD/USD", "WTI", "energy", "global", "2011-09-23", "2013-01-01", 3, (-60, 250),
                      ("CL=F",), check_time="14:30", note="futures-based WTI CFD; compared with NYMEX CL=F (14:30 ET)"),
    "BRENTCMDUSD": _I("BRENT.CMD/USD", "BRENT", "energy", "global", "2010-12-02", "2010-12-02", 3, (5, 250), (),
                      check_time="14:30"),
    "EURUSD": _I("EUR/USD", "EURUSD", "fx", "global", "2003-05-04", "2003-05-04", 5, (0.6, 2.0)),
    "USDJPY": _I("USD/JPY", "USDJPY", "fx", "global", "2003-05-04", "2003-05-04", 3, (60, 250)),
    # 2 decimals as in the dukascopy-node metadata: without a reference series the price-range rule decides, and a
    # default of 3 would make it pick 1 decimal (prices 10x too high) whenever VIX is below 20
    "VOLIDXUSD": _I("VOL.IDX/USD", "VOLIDX", "vol_cfd", "us_equity", "2022-10-05", None, 2, (5, 200), ("^VIX",),
                    check_time="16:15", note="Dukascopy 'Volatility Index' CFD; its link to VIX futures is unverified"),
    # optional (not in the default set): ETF CFDs and the dollar index
    "SPYUSUSD": _I("SPY.US/USD", "SPY", "etf_cfd", "us_equity", None, "2017-02-16", 3, (50, 5000), ("SPY",),
                   default=False),
    "QQQUSUSD": _I("QQQ.US/USD", "QQQ", "etf_cfd", "us_equity", None, "2017-01-26", 3, (50, 5000), ("QQQ",),
                   default=False),
    "IWMUSUSD": _I("IWM.US/USD", "IWM", "etf_cfd", "us_equity", None, "2017-01-26", 3, (30, 2000), ("IWM",),
                   default=False),
    "DOLLARIDXUSD": _I("DOLLAR.IDX/USD", "DXY", "fx_index", "global", None, "2017-12-01", 3, (60, 150), (),
                       default=False),
}
DEFAULT_INSTS = [k for k, v in INSTRUMENTS.items() if v["default"]]
ANCHORS = ["09:31", "10:00", "12:00", "13:30", "14:30", "15:30", "16:00", "16:15", "17:00"]


def _mins(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- NYSE calendar (rule based)
SPECIAL_CLOSURES = {dt.date(2001, 9, 11), dt.date(2001, 9, 12), dt.date(2001, 9, 13), dt.date(2001, 9, 14),
                    dt.date(2004, 6, 11), dt.date(2007, 1, 2), dt.date(2012, 10, 29), dt.date(2012, 10, 30),
                    dt.date(2018, 12, 5), dt.date(2025, 1, 9)}


def _easter(y: int) -> dt.date:
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    return dt.date(y, (h + l_ - 7 * m + 114) // 31, (h + l_ - 7 * m + 114) % 31 + 1)


def _nth_weekday(y: int, month: int, wd: int, n: int) -> dt.date:
    d = dt.date(y, month, 1)
    d += dt.timedelta(days=(wd - d.weekday()) % 7)
    return d + dt.timedelta(weeks=n - 1)


def _last_weekday(y: int, month: int, wd: int) -> dt.date:
    d = dt.date(y + (month == 12), month % 12 + 1, 1) - dt.timedelta(days=1)
    return d - dt.timedelta(days=(d.weekday() - wd) % 7)


def _observed(d: dt.date) -> dt.date:
    return d - dt.timedelta(days=1) if d.weekday() == 5 else d + dt.timedelta(days=1) if d.weekday() == 6 else d


def nyse_holidays(y: int) -> set:
    h = set()
    nyd = dt.date(y, 1, 1)
    if nyd.weekday() == 6:
        h.add(nyd + dt.timedelta(days=1))
    elif nyd.weekday() < 5:
        h.add(nyd)                       # Saturday New Year: NYSE does not close the Friday before
    h |= {_nth_weekday(y, 1, 0, 3), _nth_weekday(y, 2, 0, 3), _easter(y) - dt.timedelta(days=2),
          _last_weekday(y, 5, 0), _observed(dt.date(y, 7, 4)), _nth_weekday(y, 9, 0, 1), _nth_weekday(y, 11, 3, 4),
          _observed(dt.date(y, 12, 25))}
    if y >= 2022:
        h.add(_observed(dt.date(y, 6, 19)))
    return h


def nyse_calendar(start, end) -> pd.DataFrame:
    """Trading days with session close (minutes after midnight ET): 960 = 16:00, 780 = 13:00 early close."""
    days = pd.bdate_range(start, end)
    hol = set()
    for y in range(days.min().year, days.max().year + 1):
        hol |= nyse_holidays(y)
    hol |= SPECIAL_CLOSURES
    keep = [d for d in days if d.date() not in hol]
    out = pd.DataFrame(index=pd.DatetimeIndex(keep, name="date"))
    early = [(d.month == 7 and d.day == 3 and d.weekday() < 4) or (d.month == 12 and d.day == 24 and d.weekday() < 4)
             or (d.month == 11 and d.weekday() == 4 and 23 <= d.day <= 29) for d in out.index]
    out["close_min"] = np.where(early, 780, 960).astype(np.int16)
    return out


def calendar_crosscheck(cal: pd.DataFrame, refs: pd.DataFrame | None) -> dict:
    if refs is None or "SPY" not in refs:
        return {"status": "skipped: needs SPY in a licensed close series (Yahoo data are frozen and not used for new "
                          "analysis)"}
    spy = refs["SPY"].dropna()
    lo, hi = max(cal.index.min(), spy.index.min()), min(cal.index.max(), spy.index.max())
    a = set(cal.index[(cal.index >= lo) & (cal.index <= hi)])
    b = set(spy.index[(spy.index >= lo) & (spy.index <= hi)])
    return {"range": [str(lo.date()), str(hi.date())], "rule_days": len(a), "spy_days": len(b),
            "in_rules_not_spy": sorted(str(d.date()) for d in a - b)[:30],
            "in_spy_not_rules": sorted(str(d.date()) for d in b - a)[:30]}


# ----------------------------------------------------------------------------- datafeed file format
# one LZMA file per UTC day and side; 24-byte big-endian records: seconds since 00:00 UTC of the file date, open,
# close, low, high (integers in units of 10**-decimals), volume (float32, Dukascopy's own volume units)
REC = np.dtype([("t", ">i4"), ("o", ">i4"), ("c", ">i4"), ("l", ">i4"), ("h", ">i4"), ("v", ">f4")])


def decode_bi5(data: bytes):
    if not data:
        return None
    raw = lzma.decompress(data, format=lzma.FORMAT_AUTO)
    n = len(raw) // REC.itemsize
    return np.frombuffer(raw[:n * REC.itemsize], dtype=REC) if n else None


def encode_bi5(arr: np.ndarray) -> bytes:        # used by selftest only
    return lzma.compress(np.asarray(arr, dtype=REC).tobytes(), format=lzma.FORMAT_ALONE)


def raw_path(raw_dir: Path, inst: str, side: str, d) -> Path:
    d = pd.Timestamp(d)
    return raw_dir / "bi5" / inst / f"{d:%Y}" / f"{d:%Y%m%d}_{side}.bi5"


# ----------------------------------------------------------------------------- CSV exports from Dukascopy tools
def _norm(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def parse_csv_name(name: str):
    side = None
    if re.search(r"(?i)(^|[^a-z])bid([^a-z]|$)", name):
        side = "BID"
    elif re.search(r"(?i)(^|[^a-z])ask([^a-z]|$)", name):
        side = "ASK"
    up, best = _norm(name), None
    for code, meta in INSTRUMENTS.items():
        for k in {code, _norm(meta["name"])}:
            if up.startswith(k) and (best is None or len(k) > len(best[1])):
                best = (code, k)
    return (best[0] if best else None), side


def read_dukascopy_csv(path: Path, csv_tz: str | None = None) -> pd.DataFrame:
    """-> DataFrame indexed by naive UTC minute start with columns o h l c v (prices already in price units)."""
    df = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in df.columns}
    tcol = next((c for k, c in cols.items() if "time" in k or "date" in k or k == "timestamp"), None)
    if tcol is None:
        raise ValueError(f"{path.name}: no time column")
    s = df[tcol].astype(str).str.strip()
    first = s.iloc[0]
    if re.fullmatch(r"\d{12,13}", first):
        ts = pd.to_datetime(s.astype("int64"), unit="ms")
    else:
        off = s.str.extract(r"(?:GMT|UTC)\s*([+-])(\d{2}):?(\d{2})$")
        base = s.str.replace(r"\s*(?:GMT|UTC)\s*[+-]\d{2}:?\d{2}$", "", regex=True)
        t = None
        for fmt in ("%d.%m.%Y %H:%M:%S.%f", "%d.%m.%Y %H:%M:%S", "%Y.%m.%d %H:%M:%S", "%Y.%m.%d %H:%M",
                    "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                t = pd.to_datetime(base, format=fmt)
                break
            except (ValueError, TypeError):
                continue
        if t is None:
            t = pd.to_datetime(base, dayfirst=bool(re.match(r"\d{2}\.\d{2}\.\d{4}", first)))
        if off[0].notna().all():
            sign = np.where(off[0] == "-", -1, 1)
            t = t - pd.to_timedelta(sign * (off[1].astype(int) * 60 + off[2].astype(int)), unit="min")
            ts = t
        elif any(x in tcol.lower() for x in ("gmt", "utc")):
            ts = t
        elif csv_tz:
            ts = t.dt.tz_localize(csv_tz, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC").dt.tz_localize(None)
        else:
            raise ValueError(f"{path.name}: time column '{tcol}' has no time zone; pass --csv-tz")
    get = lambda k: pd.to_numeric(df[cols[k]], errors="coerce").to_numpy(np.float64)  # noqa: E731
    vol = get("volume") if "volume" in cols else np.zeros(len(df))
    out = pd.DataFrame({"o": get("open"), "h": get("high"), "l": get("low"), "c": get("close"), "v": vol},
                       index=pd.DatetimeIndex(ts, name="ts_utc"))
    out = out[out.index.notna()]
    out = out[~out.index.duplicated()].sort_index()
    out.index = out.index.as_unit("s")
    if len(out) > 2:
        step_s = float(np.median(np.diff(out.index.asi8[:5000])))
        if step_s != 60:
            raise ValueError(f"{path.name}: not 1-minute candles (median step {step_s:.0f} s)")
    return out


class CsvIndex:
    NAME_RANGE = re.compile(r"(\d{2})\.(\d{2})\.(\d{4})\s*-\s*(\d{2})\.(\d{2})\.(\d{4})")

    def __init__(self, folder: Path, csv_tz: str | None):
        self.csv_tz, self.files, self.unmatched, self._cache = csv_tz, {}, [], (None, None)
        if not folder.exists():
            return
        for p in sorted(list(folder.glob("*.csv")) + list(folder.glob("*.csv.gz"))):
            inst, side = parse_csv_name(p.name)
            if inst is None or side is None:
                self.unmatched.append(p.name)
                continue
            m = self.NAME_RANGE.search(p.name)
            if m:
                a = dt.date(int(m[3]), int(m[2]), int(m[1]))
                b = dt.date(int(m[6]), int(m[5]), int(m[4]))
            else:
                idx = self._read(p).index
                a, b = idx.min().date(), idx.max().date()
            self.files.setdefault((inst, side), []).append((p, a, b))

    def _read(self, p: Path) -> pd.DataFrame:
        if self._cache[0] != p:
            self._cache = (p, read_dukascopy_csv(p, self.csv_tz))
        return self._cache[1]

    def years(self, inst: str) -> set:
        out = set()
        for side in SIDES:
            for _, a, b in self.files.get((inst, side), []):
                out |= set(range(a.year, b.year + 1))
        return out

    def signature(self, inst: str, d0: dt.date, d1: dt.date) -> list:
        sig = []
        for side in SIDES:
            for p, a, b in self.files.get((inst, side), []):
                if b >= d0 and a <= d1:
                    st = p.stat()
                    sig.append([p.name, st.st_size, int(st.st_mtime)])
        return sig

    def load(self, inst: str, side: str, d0: dt.date, d1: dt.date) -> pd.DataFrame | None:
        parts = []
        for p, a, b in self.files.get((inst, side), []):
            if b < d0 or a > d1:
                continue
            df = self._read(p)
            parts.append(df[(df.index >= pd.Timestamp(d0)) & (df.index < pd.Timestamp(d1) + pd.Timedelta(days=1))])
        if not parts:
            return None
        out = pd.concat(parts)
        return out[~out.index.duplicated()].sort_index()


# ----------------------------------------------------------------------------- local sources
def _refuse_round3_legacy(what: str):
    """The round-3 caches were fetched by automated download without Dukascopy's written consent; building from them
    is refused (data-terms audit, 2027-01-02). The selftest points LEGACY_DIRS at synthetic files, which still works."""
    src = str(Path(__file__).resolve().parent)
    if src not in sys.path:
        sys.path.insert(0, src)
    from data_terms import dukascopy_blocked
    dukascopy_blocked(what)


class Sources:
    def __init__(self, raw_dir: Path = RAW_DIR, use_legacy: bool = False, csv_tz: str | None = None):
        if use_legacy and tuple(LEGACY_DIRS) == tuple(ROUND3_LEGACY_DIRS):
            _refuse_round3_legacy("reading the round-3 caches (--use-legacy-caches) in src/fetch_dukascopy.py")
        self.raw_dir, self.use_legacy = Path(raw_dir), use_legacy
        self.csv = CsvIndex(self.raw_dir / "csv", csv_tz)

    def bi5(self, inst: str, side: str, d) -> Path | None:
        p = raw_path(self.raw_dir, inst, side, d)
        if p.exists():
            return p
        if self.use_legacy and side == "BID":
            for L in LEGACY_DIRS:
                q = L / inst / f"{pd.Timestamp(d):%Y%m%d}.bi5"
                if q.exists():
                    return q
        return None

    def bi5_days(self, inst: str) -> dict:
        """{date: {side: path}} over every local datafeed file of the instrument."""
        out: dict = {}
        base = self.raw_dir / "bi5" / inst
        if base.exists():
            for p in base.glob("*/*.bi5"):
                m = re.fullmatch(r"(\d{8})_(BID|ASK)\.bi5", p.name)
                if m:
                    out.setdefault(pd.Timestamp(m[1]).date(), {})[m[2]] = p
        if self.use_legacy:
            for L in LEGACY_DIRS:
                for p in (L / inst).glob("*.bi5") if (L / inst).exists() else []:
                    if re.fullmatch(r"\d{8}", p.stem):
                        out.setdefault(pd.Timestamp(p.stem).date(), {}).setdefault("BID", p)
        return out

    def years(self, inst: str, days_map: dict) -> list:
        ys = {d.year for d in days_map} | self.csv.years(inst)
        # a UTC file of Jan 1 holds the last ET hours of Dec 31 of the previous year
        return sorted(ys | {y - 1 for y in ys if dt.date(y, 1, 1) in days_map})

    def signature(self, inst: str, y: int, days_map: dict) -> dict:
        d0, d1 = dt.date(y, 1, 1), dt.date(y + 1, 1, 1)
        n = size = mt = 0
        for d, sides in days_map.items():
            if d0 <= d <= d1:
                for p in sides.values():
                    st = p.stat()
                    n, size, mt = n + 1, size + st.st_size, max(mt, int(st.st_mtime))
        return {"bi5_files": n, "bi5_bytes": size, "bi5_mtime": mt, "legacy": self.use_legacy,
                "csv": self.csv.signature(inst, d0, d1)}


def _load_side(src: Sources, inst: str, side: str, days: list, scale: float, days_map: dict, st: dict):
    ts_l, cols = [], {k: [] for k in "ohlcv"}
    covered = set()
    for d in days:
        p = days_map.get(d, {}).get(side)
        if p is None:
            continue
        st["files"] += 1
        try:
            a = decode_bi5(p.read_bytes())
        except (lzma.LZMAError, EOFError, ValueError):
            st["corrupt"] += 1
            continue
        if a is None:
            st["empty"] += 1
            continue
        covered.add(d)
        ts_l.append(np.datetime64(d, "s") + a["t"].astype(np.int64).astype("timedelta64[s]"))
        for k in "ohlc":
            cols[k].append(a[k].astype(np.float64) * scale)
        cols["v"].append(a["v"].astype(np.float32))
    parts = []
    if ts_l:
        parts.append(pd.DataFrame({k: np.concatenate(v) for k, v in cols.items()},
                                  index=pd.DatetimeIndex(np.concatenate(ts_l), name="ts_utc")))
    csv = src.csv.load(inst, side, days[0], days[-1])
    if csv is not None and len(csv):
        csv = csv[~np.isin(csv.index.normalize().date, list(covered))] if covered else csv
        st["csv_rows"] += int(len(csv))
        parts.append(csv.astype({"v": np.float32}))
    if not parts:
        return None
    out = pd.concat(parts)
    out.index = out.index.as_unit("s")
    out = out[~out.index.duplicated()].sort_index()
    return out.add_prefix(side.lower() + "_")


def build_1m_year(src: Sources, inst: str, y: int, scale: float, cal: pd.DataFrame, days_map: dict):
    """1-minute BID/ASK frame of ET calendar year y (UTC files Jan 1 y .. Jan 1 y+1) + input statistics."""
    days = [d.date() for d in pd.date_range(f"{y}-01-01", f"{y + 1}-01-01")]
    st = {s: {"files": 0, "empty": 0, "corrupt": 0, "csv_rows": 0} for s in SIDES}
    sides = {s: _load_side(src, inst, s, days, scale, days_map, st[s]) for s in SIDES}
    frames = [v for v in sides.values() if v is not None]
    if not frames:
        return None, st
    m = pd.concat(frames, axis=1, join="outer").sort_index()
    for s in SIDES:
        for k in "ohlcv":
            c = f"{s.lower()}_{k}"
            if c not in m:
                m[c] = np.nan
    act = np.zeros(len(m), bool)
    for s in ("bid", "ask"):
        act |= (m[f"{s}_v"].to_numpy() > 0) | (m[f"{s}_h"].to_numpy() != m[f"{s}_l"].to_numpy()) & \
               m[f"{s}_h"].notna().to_numpy()
    m = m[act]
    m.index = m.index.tz_localize("UTC").tz_convert(ET).as_unit("us")
    m.index.name = "ts_et"
    m = m[m.index.year == y]
    m = m[[f"{s}_{k}" for s in ("bid", "ask") for k in "ohlcv"]]
    m = m.astype({"bid_v": np.float32, "ask_v": np.float32})
    m["rth"] = rth_flag(m.index, cal)
    return m, st


def rth_flag(idx_et: pd.DatetimeIndex, cal: pd.DataFrame) -> np.ndarray:
    local = idx_et.tz_localize(None)
    close = pd.Series(cal["close_min"].to_numpy(), index=cal.index).reindex(local.normalize()).to_numpy()
    mod = local.hour * 60 + local.minute
    return (mod >= 570) & (mod < np.nan_to_num(close, nan=0))


def trade_date(idx_et: pd.DatetimeIndex, group: str) -> np.ndarray:
    """Session date: US equity-linked CFDs roll at 18:00 ET (CME Globex convention), FX/metals/energy at 17:00 ET."""
    local = idx_et.tz_localize(None)
    roll = 18 if group == "us_equity" else 17
    return (local.normalize() + pd.to_timedelta((local.hour >= roll).astype(int), unit="D")).to_numpy()


# ----------------------------------------------------------------------------- price scale
def detect_scale(src: Sources, inst: str, meta: dict, refs: pd.DataFrame | None, days_map: dict) -> tuple:
    days = sorted(d for d, s in days_map.items() if s)
    if not days:
        return 1.0, {"method": "csv only: prices are already in price units", "decimals": None}
    pick = sorted(set(days[-15:] + days[:: max(1, len(days) // 15)]))
    vals, when = [], []
    for d in pick:
        side = "BID" if "BID" in days_map[d] else "ASK"
        try:
            a = decode_bi5(days_map[d][side].read_bytes())
        except (lzma.LZMAError, EOFError, ValueError):
            continue
        if a is None:
            continue
        act = a[a["v"] > 0] if (a["v"] > 0).any() else a
        vals.append(float(np.median(act["c"])))
        when.append(pd.Timestamp(d))
    if not vals:
        return 10.0 ** -meta["decimals"], {"method": "no decodable sample; default decimals", "decimals": meta["decimals"]}
    raw = float(np.median(vals))
    cands = {k: raw / 10 ** k for k in range(0, 8)}
    info = {"raw_median_integer": raw, "n_sample_files": len(vals), "default_decimals": meta["decimals"]}
    best = None
    r0 = meta["refs"][0] if meta["refs"] else None          # refs[0] is always quoted in the same units as the CFD
    if r0 and refs is not None and r0 in refs and refs[r0].notna().any():
        hyps = [("raw", ref_raw(refs[r0], meta)), ("adjusted", refs[r0])] if meta["splits"] else [("raw", refs[r0])]
        for hyp, ser in hyps:
            sr = ser.dropna().reindex(pd.DatetimeIndex(when).as_unit("ns"), method="ffill").to_numpy()
            with np.errstate(invalid="ignore", divide="ignore"):
                lr = np.log10(np.asarray(vals) / sr)
            lr = lr[np.isfinite(lr)]
            if len(lr):
                med = float(np.median(lr))
                kk, resid = int(round(med)), abs(med - round(med))
                if best is None or resid < best[2]:
                    best = (hyp, kk, resid, float(10 ** (med - kk)))
    if best is not None and best[2] < 0.3 and 0 <= best[1] <= 7:
        k = best[1]
        info.update(method=f"per-sample ratio to same-unit reference {r0} ({best[0]} prices)",
                    ratio_to_ref=best[3], ref_hypothesis=best[0])
    else:
        ok = [j for j, v in cands.items() if meta["prange"][0] <= v <= meta["prange"][1]]
        k = meta["decimals"] if (meta["decimals"] in ok or not ok) else ok[0]
        info.update(method="price-range rule" + (" (reference ratio not close to a power of ten)" if best else ""),
                    candidates_in_range=ok)
    info.update(decimals=int(k), agrees_with_default=bool(k == meta["decimals"]),
                median_price=cands[k], in_expected_range=bool(meta["prange"][0] <= cands[k] <= meta["prange"][1]))
    return 10.0 ** -k, info


def split_factor_after(index: pd.DatetimeIndex, splits: dict) -> pd.Series:
    """prod of split ratios with effective date > t (1 when none)."""
    f = np.ones(len(index))
    for d, k in splits.items():
        f = np.where(index < pd.Timestamp(d), f * k, f)
    return pd.Series(f, index=index)


def ref_raw(ref: pd.Series, meta: dict) -> pd.Series:
    """Reference closes are taken as split-adjusted; convert a stock reference to the raw (as-traded) price level."""
    if not meta["splits"]:
        return ref
    return ref * split_factor_after(ref.index, meta["splits"])


# ----------------------------------------------------------------------------- daily snapshots (small) for checks
def daily_snapshot(m1: pd.DataFrame, meta: dict, cal: pd.DataFrame) -> dict:
    """Per ET date: mid price at anchor times and at check_time +-30 min (price at tau = close of the last active
    candle that STARTS at or before tau - 1 min, looking back <= 60 min), activity by ET hour, spreads."""
    local = m1.index.tz_localize(None)
    date = local.normalize().as_unit("ns")
    mod_close = (local.hour * 60 + local.minute + 1).to_numpy()
    mid = ((m1["bid_c"] + m1["ask_c"]) / 2).to_numpy()
    mid = np.where(np.isnan(mid), m1["bid_c"].to_numpy(), mid)      # BID-only data: fall back to bid
    c0 = _mins(meta["check_time"])
    targets = sorted(set([_mins(a) for a in ANCHORS] + list(range(c0 - 30, c0 + 31))))
    lo, hi = min(targets) - 60, max(targets)
    sel = (mod_close >= lo) & (mod_close <= hi)
    piv = pd.DataFrame({"date": date[sel], "m": mod_close[sel], "p": mid[sel]}).pivot_table(
        index="date", columns="m", values="p", aggfunc="last")
    piv = piv.reindex(columns=range(lo, hi + 1)).ffill(axis=1, limit=60)[targets]
    hours = pd.crosstab(date, local.hour).reindex(columns=range(24), fill_value=0)
    spr = 1e4 * (m1["ask_c"] - m1["bid_c"]).to_numpy() / mid
    rth = m1["rth"].to_numpy()
    d = pd.DataFrame({"date": date, "rth": rth, "spr": spr})
    hspr = (pd.DataFrame({"date": date, "h": local.hour, "spr": spr}).groupby(["date", "h"])["spr"].median()
            .unstack().reindex(columns=range(24)))
    stats = pd.DataFrame({
        "n_active": d.groupby("date").size(),
        "n_rth": d.groupby("date")["rth"].sum(),
        "spr_rth_med": d[d.rth].groupby("date")["spr"].median(),
        "spr_out_med": d[~d.rth].groupby("date")["spr"].median(),
        "neg_spread": d.assign(neg=d.spr < 0).groupby("date")["neg"].sum(),
        "zero_spread": d.assign(z=d.spr == 0).groupby("date")["z"].sum(),
    })
    # 1-minute mid returns for outlier screening (within day, consecutive active minutes)
    r = np.diff(np.log(np.where(mid > 0, mid, np.nan)))
    same = date[1:] == date[:-1]
    r = np.where(same, r, np.nan)
    med = np.nanmedian(np.abs(r)) if np.isfinite(r).any() else np.nan
    big = np.abs(r) > max(50 * med, 0.01) if np.isfinite(med) else np.zeros(len(r), bool)
    spikes = big[:-1] & big[1:] & (np.sign(r[:-1]) != np.sign(r[1:]))
    top = np.argsort(-np.nan_to_num(np.abs(r)))[:5]
    return {"snap": piv, "hours": hours, "hspr": hspr, "stats": stats,
            "outliers": {"n_min_returns": int(np.isfinite(r).sum()), "median_abs_ret_bp": float(med * 1e4),
                         "n_big": int(big.sum()), "n_spike_reversal": int(spikes.sum()),
                         "top": [[str(m1.index[i + 1]), float(r[i] * 1e4)] for i in top if np.isfinite(r[i])]}}


# ----------------------------------------------------------------------------- checks
def _q(x, q):
    return float(np.nanquantile(x, q)) if len(x) else None


def basis_check(snap: pd.DataFrame, ref: pd.Series, c0: int, exdiv: pd.Series | None = None) -> dict:
    p = snap[c0]
    df = pd.concat([p.rename("cfd"), ref.rename("ref")], axis=1).dropna()
    df = df[(df.cfd > 0) & (df.ref > 0)]
    if len(df) < 20:
        return {"n": int(len(df)), "status": "too few overlapping days"}
    b = 1e4 * np.log(df.cfd / df.ref)
    out = {"n": int(len(b)), "start": str(b.index.min().date()), "end": str(b.index.max().date()),
           "basis_bp_median": float(b.median()), "basis_bp_mean": float(b.mean()), "basis_bp_std": float(b.std()),
           "basis_bp_p05": _q(b, .05), "basis_bp_p95": _q(b, .95),
           "basis_bp_mad": float((b - b.median()).abs().median()),
           "basis_bp_median_by_year": {str(k): float(v) for k, v in b.groupby(b.index.year).median().items()}}
    db = b.diff()
    if exdiv is not None:
        db = db[~exdiv.reindex(db.index).fillna(False).astype(bool)]
    out["daily_change_bp_std"] = float(db.std())
    out["daily_change_bp_mad"] = float(db.abs().median())
    bd = b - b.rolling(60, min_periods=20).median()
    out["ar1_of_basis"] = float(b.autocorr(1)) if len(b) > 30 else None
    out["share_abs_dev_from_60d_median_gt_10bp"] = float((bd.abs() > 10).mean())
    # timing scan: which CFD minute best matches the official close-to-close return?
    rref = np.log(df.ref).diff()
    scan = {}
    for k in range(-30, 31):
        col = c0 + k
        if col not in snap:
            continue
        rc = np.log(snap[col].reindex(df.index)).diff()
        e = (rc - rref).dropna()
        if len(e) > 20:
            scan[k] = (float(e.abs().median() * 1e4), float(pd.concat([rc, rref], axis=1).dropna().corr().iloc[0, 1]))
    anch = {}
    for a in ANCHORS:
        col = _mins(a)
        if col in snap:
            rc = np.log(snap[col].reindex(df.index)).diff()
            e = (rc - rref).dropna()
            if len(e) > 20:
                anch[a] = {"med_abs_ret_diff_bp": float(e.abs().median() * 1e4),
                           "ret_corr": float(pd.concat([rc, rref], axis=1).dropna().corr().iloc[0, 1])}
    if anch:
        out["anchor_scan"] = anch
        out["anchor_best"] = min(anch, key=lambda a: anch[a]["med_abs_ret_diff_bp"])
    if scan:
        best = min(scan, key=lambda j: scan[j][0])
        out["timing_scan_best_offset_min"] = int(best)
        out["timing_scan"] = {str(k): {"med_abs_ret_diff_bp": v[0], "ret_corr": v[1]} for k, v in scan.items()
                              if k in (-30, -15, -10, -5, -2, -1, 0, 1, 2, 5, 10, 15, 30) or k == best}
        out["best_offset_at_scan_edge"] = bool(abs(best) == 30)
        out["ret_corr_at_check_time"] = scan.get(0, (None, None))[1]
        out["med_abs_ret_diff_bp_at_check_time"] = scan.get(0, (None, None))[0]
    return out


def us_dst_transitions(y0: int, y1: int) -> list:
    out = []
    for y in range(y0, y1 + 1):
        out += [("start", pd.Timestamp(_nth_weekday(y, 3, 6, 2))), ("end", pd.Timestamp(_nth_weekday(y, 11, 6, 1)))]
    return out


def _profile_test(bef: pd.DataFrame, aft: pd.DataFrame, peak: str) -> dict | None:
    mb, ma = bef.mean(), aft.mean()
    if mb.isna().any() or ma.isna().any() or mb.std() == 0 or ma.std() == 0:
        mb, ma = mb.fillna(mb.mean()), ma.fillna(ma.mean())
        if mb.std() == 0 or ma.std() == 0 or mb.isna().any() or ma.isna().any():
            return None
    c0 = float(np.corrcoef(mb, ma)[0, 1])
    cp = float(np.corrcoef(mb, np.roll(ma.to_numpy(), 1))[0, 1])
    cm = float(np.corrcoef(mb, np.roll(ma.to_numpy(), -1))[0, 1])
    f = (lambda x: int(x.idxmax())) if peak == "max" else (lambda x: int(x.idxmin()))
    return {"extreme_hour_before": f(mb), "extreme_hour_after": f(ma), "profile_corr": c0,
            "profile_corr_shift_plus1h": cp, "profile_corr_shift_minus1h": cm, "flag_shift": bool(max(cp, cm) > c0 + 0.02)}


def dst_check(hours: pd.DataFrame, hspr: pd.DataFrame, meta: dict, basis: pd.Series | None) -> dict:
    """The ET clock position of the market's daily pattern must not move at US DST switches; a UTC/ET mapping error
    would shift it by one hour. US equity-linked CFDs: profile of active minutes per ET hour (quiet 17:00-18:00 ET
    break, busy RTH). FX / metals / energy trade nearly every minute, so the test uses the profile of the median
    spread per ET hour (spreads widen around the 17:00 ET rollover). London/Tokyo sessions change DST on other
    dates, so for those instruments the test is indicative only."""
    if hours.empty:
        return {"status": "no data"}
    use_spread = meta["group"] != "us_equity"
    prof = hspr if use_spread else hours
    res, flags = [], 0
    for kind, T in us_dst_transitions(prof.index.min().year, prof.index.max().year):
        bef = prof[(prof.index >= T - pd.Timedelta(days=21)) & (prof.index < T)]
        aft = prof[(prof.index >= T) & (prof.index < T + pd.Timedelta(days=21))]
        if len(bef) < 5 or len(aft) < 5:
            continue
        t = _profile_test(bef, aft, "max" if use_spread else "min")
        if t is None:
            continue
        flags += t["flag_shift"]
        rec = {"transition": kind, "date": str(T.date()), "profile": "median spread by ET hour" if use_spread
               else "active minutes by ET hour", **t}
        if basis is not None and len(basis):
            bb = basis[(basis.index >= T - pd.Timedelta(days=21)) & (basis.index < T)]
            ba = basis[(basis.index >= T) & (basis.index < T + pd.Timedelta(days=21))]
            if len(bb) > 3 and len(ba) > 3:
                rec["basis_bp_median_before"], rec["basis_bp_median_after"] = float(bb.median()), float(ba.median())
        res.append(rec)
    return {"n_transitions_checked": len(res), "n_flagged": int(flags), "transitions": res}


def split_check(snap: pd.DataFrame, meta: dict) -> dict:
    """Is Dukascopy's stock CFD history split-adjusted?  Compare the 16:00 price before each split with the 09:31
    price on the split day: ratio ~ k -> raw (unadjusted) prices; ratio ~ 1 -> already adjusted."""
    out, verdicts = {}, []
    c16, o931 = _mins("16:00"), _mins("09:31")
    for d, k in meta["splits"].items():
        T = pd.Timestamp(d)
        before = snap.loc[snap.index < T, c16].dropna()
        after = snap.loc[snap.index >= T, o931].dropna()
        if before.empty or after.empty or (after.index[0] - T).days > 5 or (T - before.index[-1]).days > 5:
            out[d] = {"ratio": k, "status": "no data around the split"}
            continue
        jump = float(before.iloc[-1] / after.iloc[0])
        v = ("unadjusted" if abs(np.log(jump / k)) < 0.2 else "adjusted" if abs(np.log(jump)) < 0.2 else "unclear")
        verdicts.append(v)
        out[d] = {"ratio": k, "price_jump_ratio": jump, "verdict": v}
    overall = (verdicts[0] if verdicts and len(set(verdicts)) == 1 else "mixed" if verdicts else "no evidence")
    out["overall"] = overall
    # generic screen: overnight moves that look like unrecorded splits or bad data
    if c16 in snap and o931 in snap:
        on = np.log(snap[o931] / snap[c16].shift(1)).dropna()
        big = on[on.abs() > 0.5]
        out["overnight_abs_log_gt_0.5_count"] = int(len(big))          # all of them, counted before the list is cut
        out["overnight_abs_log_gt_0.5"] = [[str(i.date()), float(v)] for i, v in big.iloc[:20].items()]   # first 20
    return out


def adj_factor(index_et: pd.DatetimeIndex, meta: dict, verdict: str) -> np.ndarray:
    if not meta["splits"] or verdict.startswith("adjusted"):      # mixed / unclear: assume raw, flagged in report
        return np.ones(len(index_et), np.float32)
    local = index_et.tz_localize(None).normalize()
    return (1.0 / split_factor_after(local, meta["splits"]).to_numpy()).astype(np.float32)


# ----------------------------------------------------------------------------- 5-minute aggregation
def to_5m(m1: pd.DataFrame, inst: str, meta: dict, cal: pd.DataFrame, verdict: str) -> pd.DataFrame:
    key = m1.index.tz_convert("UTC").floor("5min")     # 5-min boundaries coincide in UTC and ET (whole-hour offsets)
    bid = m1[["bid_o", "bid_h", "bid_l", "bid_c"]].to_numpy()
    ask = m1[["ask_o", "ask_h", "ask_l", "ask_c"]].to_numpy()
    mid = (bid + ask) / 2
    spr = 1e4 * (m1["ask_c"].to_numpy() - m1["bid_c"].to_numpy()) / mid[:, 3]
    d = pd.DataFrame({"mo": mid[:, 0], "mh": mid[:, 1], "ml": mid[:, 2], "mc": mid[:, 3], "bc": bid[:, 3],
                      "ac": ask[:, 3], "vb": m1["bid_v"].to_numpy(np.float64), "va": m1["ask_v"].to_numpy(np.float64),
                      "spr": spr}, index=key)
    g = d.groupby(level=0, sort=True)
    out = pd.DataFrame({"mid_o": g["mo"].first(), "mid_h": g["mh"].max(), "mid_l": g["ml"].min(),
                        "mid_c": g["mc"].last(), "bid_c": g["bc"].last(), "ask_c": g["ac"].last(),
                        "spread_bp_mean": g["spr"].mean().astype(np.float32),
                        "vol_bid": g["vb"].sum(min_count=1).astype(np.float32),
                        "vol_ask": g["va"].sum(min_count=1).astype(np.float32),
                        "n_min": g.size().astype(np.int8)})
    out["spread_bp"] = (1e4 * (out["ask_c"] - out["bid_c"]) / ((out["ask_c"] + out["bid_c"]) / 2)).astype(np.float32)
    out.index = out.index.tz_convert(ET).as_unit("us")
    out.index.name = "ts_et"
    out.insert(0, "inst", inst)
    out["rth"] = rth_flag(out.index, cal)
    out["trade_date"] = trade_date(out.index, meta["group"])
    out["adj"] = adj_factor(out.index, meta, verdict)
    cols = ["inst", "mid_o", "mid_h", "mid_l", "mid_c", "bid_c", "ask_c", "spread_bp", "spread_bp_mean", "vol_bid",
            "vol_ask", "n_min", "rth", "trade_date", "adj"]
    return out[cols]


class PanelWriter:
    """Streams instrument-year tables into one parquet file (row group per instrument-year)."""

    def __init__(self, path: Path):
        import pyarrow.parquet as pq
        self.pq, self.path, self.tmp = pq, path, path.with_name(path.name + ".tmp")
        self.w = self.schema = None
        self.rows = 0

    def write(self, df: pd.DataFrame):
        import pyarrow as pa
        t = pa.Table.from_pandas(df, preserve_index=True)
        if self.w is None:
            self.schema = t.schema
            self.w = self.pq.ParquetWriter(self.tmp, self.schema, compression="zstd")
        else:
            t = t.cast(self.schema)
        self.w.write_table(t)
        self.rows += len(df)

    def close(self):
        if self.w is not None:
            self.w.close()
            self.tmp.replace(self.path)


# ----------------------------------------------------------------------------- build
def licensed_ref(path: Path | None) -> Path | None:
    """Reference closes for the basis check must be a licensed series the caller passes in. The frozen Yahoo panels
    are never read: their names are ignored here, and the check is then skipped."""
    if path is None:
        return None
    p = Path(path)
    # the name as given and the name it resolves to (a link or '..' path to a frozen file is refused too)
    if any(n.lower().startswith(FROZEN_YAHOO_NAMES) for n in (p.name, p.resolve().name)):
        log("NOTE: frozen Yahoo file not used as a reference (Yahoo data are frozen and not used for new analysis):",
            p.name)
        return None
    return p


def load_refs(path: Path | None) -> pd.DataFrame | None:
    path = licensed_ref(path)
    if path is None or not Path(path).exists():
        return None
    r = pd.read_parquet(path)
    r.index = pd.DatetimeIndex(r.index).as_unit("ns").normalize()
    return r


def exdiv_days(ref_path: Path | None, adj_path: Path | None, tkr: str) -> pd.Series | None:
    """Ex-dividend days from the ratio of adjusted to unadjusted licensed closes (None without both files)."""
    ref_path, adj_path = licensed_ref(ref_path), licensed_ref(adj_path)
    if ref_path is None or adj_path is None or not Path(adj_path).exists() or not Path(ref_path).exists():
        return None
    try:
        a = pd.read_parquet(adj_path, columns=[tkr])[tkr]
        c = pd.read_parquet(ref_path, columns=[tkr])[tkr]
    except (KeyError, ValueError):
        return None
    ratio = (a / c).dropna()
    ratio.index = pd.DatetimeIndex(ratio.index).as_unit("ns")
    return ratio.pct_change().abs() > 1e-5


def build(insts=None, start_year=PROJECT_START, end_year=None, raw_dir=RAW_DIR, clean_dir=CLEAN_DIR,
          report_path=REPORT_PATH, use_legacy=False, force=False, csv_tz=None, ref_path=None,
          adj_path=None, extra_refs: dict | None = None) -> dict:
    """ref_path / adj_path: licensed daily closes (columns = reference tickers) for the 16:00 basis check. None (the
    default) skips that check; the frozen Yahoo panels are refused (licensed_ref). report_path: the full report
    (default data/private_results/D5_data.json); a path under results/ or report/ is refused before any work."""
    if report_path is not None and is_public_path(report_path):    # second guard (main() refuses first)
        raise SystemExit(f"REFUSED: {_disp(report_path)} is under results/ or report/; the build report holds "
                         "price levels. Nothing built; run the `report` command for the public copy.")
    insts = insts or DEFAULT_INSTS
    end_year = end_year or dt.date.today().year
    clean_dir, raw_dir = Path(clean_dir), Path(raw_dir)
    src = Sources(raw_dir, use_legacy, csv_tz)
    ref_path, adj_path = licensed_ref(ref_path), licensed_ref(adj_path)
    refs = load_refs(ref_path)
    cal = nyse_calendar("2000-01-01", f"{max(end_year, dt.date.today().year) + 1}-12-31")
    out1m = clean_dir / "duka_1m"
    out1m.mkdir(parents=True, exist_ok=True)
    man_p = out1m / "_manifest.json"
    manifest = json.loads(man_p.read_text()) if man_p.exists() else {}
    res = {"built_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "use_legacy_caches": use_legacy,
           "raw_dir": rel(raw_dir), "csv_files_unmatched": src.csv.unmatched,   # ROOT-relative in the report
           "calendar_check_vs_SPY": calendar_crosscheck(cal, refs), "instruments": {}}
    if use_legacy:   # reachable only with test directories: Sources() refuses the real round-3 caches
        log("NOTE: legacy-cache code path on test directories (the round-3 caches themselves are refused).")
    for inst in insts:
        meta = INSTRUMENTS[inst]
        days_map = src.bi5_days(inst)
        years = [y for y in src.years(inst, days_map) if start_year <= y <= end_year]
        if not years:
            res["instruments"][inst] = {"status": "no local files"}
            continue
        scale, sinfo = detect_scale(src, inst, meta, refs, days_map)
        log(inst, "years", years[0], "-", years[-1], "scale", sinfo.get("decimals"), sinfo.get("method"))
        snaps, hours, hsprs, stats, ystats, outl, files_1m = [], [], [], [], {}, {}, []
        for y in years:
            f1 = out1m / f"duka_1m_{inst}_{y}.parquet"
            sig = src.signature(inst, y, days_map)
            sig.update(scale=scale, version=BUILD_VERSION)
            key = f"{inst}_{y}"
            if not force and f1.exists() and manifest.get(key, {}).get("sig") == sig:
                m1 = pd.read_parquet(f1)
                ystats[y] = manifest[key].get("inputs", {})
            else:
                m1, st = build_1m_year(src, inst, y, scale, cal, days_map)
                ystats[y] = st
                if m1 is None or m1.empty:
                    manifest.pop(key, None)
                    if f1.exists():
                        f1.unlink()
                    continue
                tmp = f1.with_name(f1.name + ".tmp")
                m1.to_parquet(tmp, compression="zstd")
                tmp.replace(f1)
                manifest[key] = {"sig": sig, "inputs": st, "rows": int(len(m1))}
                man_p.write_text(json.dumps(manifest, indent=1, default=str))
            files_1m.append(f1)
            ds = daily_snapshot(m1, meta, cal)
            snaps.append(ds["snap"])
            hours.append(ds["hours"])
            hsprs.append(ds["hspr"])
            stats.append(ds["stats"])
            outl[y] = ds["outliers"]
            del m1
        if not files_1m:
            res["instruments"][inst] = {"status": "files present but no decodable data", "inputs_by_year": ystats}
            continue
        snap = pd.concat(snaps).sort_index()
        snap = snap[~snap.index.duplicated()]
        hrs = pd.concat(hours).groupby(level=0).sum()
        hsp = pd.concat(hsprs).groupby(level=0).median()
        sts = pd.concat(stats).groupby(level=0).sum(min_count=1)
        r = {"status": "built", "scale": sinfo, "inputs_by_year": ystats, "outliers_by_year": outl,
             "first_date": str(snap.index.min().date()), "last_date": str(snap.index.max().date())}
        # coverage
        lo = max(snap.index.min(), pd.Timestamp(meta["effective_start"] or "1900-01-01"))
        hi = snap.index.max()
        if meta["group"] == "us_equity":
            exp = cal.index[(cal.index >= lo) & (cal.index <= hi)]
        else:
            exp = pd.bdate_range(lo, hi)
            exp = exp[~((exp.month == 12) & (exp.day == 25) | (exp.month == 1) & (exp.day == 1))]
        have = sts.index[sts["n_active"] > 0]
        miss = exp.difference(have)
        r["coverage"] = {"expected_days": int(len(exp)), "days_with_data": int(len(exp.intersection(have))),
                         "missing_days": int(len(miss)), "missing_share": float(len(miss) / max(1, len(exp))),
                         "missing_first30": [str(d.date()) for d in miss[:30]],
                         "missing_by_year": {str(k): int(v) for k, v in pd.Series(1, index=miss).groupby(
                             miss.year).sum().items()} if len(miss) else {}}
        if meta["group"] == "us_equity":
            full = cal.reindex(exp)["close_min"] == 960
            nr = sts["n_rth"].reindex(exp).fillna(0)
            r["coverage"]["rth_minutes_active_median_full_days"] = float(nr[full.values].median()) if full.any() else None
            r["coverage"]["days_rth_active_lt_50pct"] = int((nr[full.values] < 195).sum())
        # spreads and price sanity
        r["spreads"] = {"median_bp_rth": float(sts["spr_rth_med"].median()) if sts["spr_rth_med"].notna().any() else None,
                        "median_bp_outside_rth": float(sts["spr_out_med"].median())
                        if sts["spr_out_med"].notna().any() else None,
                        "median_bp_rth_by_year": {str(k): float(v) for k, v in
                                                  sts["spr_rth_med"].groupby(sts.index.year).median().items()},
                        "n_negative_spread_minutes": int(sts["neg_spread"].sum()),
                        "n_zero_spread_minutes": int(sts["zero_spread"].sum())}
        c16 = _mins("16:00")
        px = snap[c16].dropna() if c16 in snap else pd.Series(dtype=float)
        r["price_median_by_year"] = {str(k): float(v) for k, v in px.groupby(px.index.year).median().items()}
        # splits
        sc = split_check(snap, meta) if meta["splits"] else {"overall": "no splits listed"}
        verdict = sc.get("overall", "no splits listed")
        if verdict == "no evidence":          # no data straddles a split: use the scale test's raw/adjusted hypothesis
            verdict = ("unadjusted (assumed from scale test)" if sinfo.get("ref_hypothesis", "raw") == "raw"
                       else "adjusted (assumed from scale test)")
        sc["verdict_used"] = verdict
        r["split_check"] = sc
        # basis against official closes: only with a licensed close series (none in the project, so skipped)
        c0 = _mins(meta["check_time"])
        r["basis"] = {}
        first_basis = None
        for tkr in meta["refs"] + list((extra_refs or {}).get(inst, [])):
            if refs is None:
                r["basis"][tkr] = {"status": BASIS_SKIPPED}
                continue
            if tkr not in refs:
                r["basis"][tkr] = {"status": "reference not in the licensed close series"}
                continue
            ref = refs[tkr].dropna()
            if meta["splits"] and not verdict.startswith("adjusted"):
                ref = ref_raw(ref, meta)
            ex = exdiv_days(ref_path, adj_path, tkr) if tkr in ("SPY", "QQQ", "DIA", "IWM", "GLD") else None
            bc = basis_check(snap, ref, c0, ex)
            bc["reference_time_et"] = meta["check_time"]
            r["basis"][tkr] = bc
            if first_basis is None and bc.get("n", 0) >= 20:
                p = snap[c0]
                jj = pd.concat([p, ref], axis=1).dropna()
                first_basis = 1e4 * np.log(jj.iloc[:, 0] / jj.iloc[:, 1])
        r["dst_check"] = dst_check(hrs, hsp, meta, first_basis)
        res["instruments"][inst] = r
        manifest.setdefault("_inst", {})[inst] = {"verdict": verdict, "files": sorted(f.name for f in files_1m)}
        man_p.write_text(json.dumps(manifest, indent=1, default=str))
    # second pass: 5-minute panel (streamed) over EVERY instrument built so far, not only this call's
    writer = PanelWriter(clean_dir / "duka_5m.parquet")
    in_panel = []
    for inst, info in sorted(manifest.get("_inst", {}).items()):
        files = [out1m / f for f in info["files"] if (out1m / f).exists()]
        if inst not in INSTRUMENTS or not files:
            continue
        in_panel.append(inst)
        for f1 in files:
            m1 = pd.read_parquet(f1)
            writer.write(to_5m(m1, inst, INSTRUMENTS[inst], cal, info["verdict"]))
            del m1
    writer.close()
    res["panel_5m"] = {"path": rel(clean_dir / "duka_5m.parquet"), "rows": writer.rows, "instruments": in_panel}
    if report_path is not None:
        rep = json.loads(Path(report_path).read_text()) if Path(report_path).exists() else {}
        old = rep.get("build", {}).get("instruments", {})
        rep["build"] = res | {"instruments": old | res["instruments"]}
        _write_json(rep, Path(report_path))
    return res


# ----------------------------------------------------------------------------- reports: full (private), public copy
# Price levels of the source, left out of the public copy wherever they appear (the full copy keeps them).
PRICE_LEVEL_KEYS = {"price_median_by_year", "median_price", "raw_median_integer"}
# single-event values of one instrument (DATA_LICENSES rule 6): dropped from the public copy, counts kept
EVENT_KEYS = {"top", "price_jump_ratio"}
# lists of single events: the public copy keeps only their number, as <key>_count. An explicit <key>_count next to
# the list wins over the list length (split_check writes the full count there; its list keeps at most 20 events).
EVENT_LIST_KEYS = {"overnight_abs_log_gt_0.5"}
PATH_KEYS = {"raw_dir", "path"}
GENERIC_PATHS = {"/dev/null", "/dev/stdin", "/dev/stdout", "/dev/stderr"}   # the same on every machine: kept
# Absolute paths in text: '/'-rooted, drive-letter ('C:\', 'C:/') or UNC ('//server/share/...', '\\server\share\...'),
# under any top folder. A path segment may hold single spaces: every directory segment (one followed by a separator)
# and a last segment that ends in a file extension ('.../My Drive/run 1/out file.json'). A match becomes
# '<outside project>/<last segment>' (a UNC server name alone becomes '<outside project>'). The project
# root and the home folder are replaced before this rule runs (_scrub_text). Not matched: URLs (skipped whole),
# relative paths ('data/x', './x', '~/x', 'cache_*/x'), '<...>' placeholders, and a '/' after a closing bracket, '%'
# or a glob character or before a digit. Kept as written: GENERIC_PATHS and a path with a single folder below the
# root, which holds nothing machine-specific. A site path written without its host and with two or more folders
# looks like a machine path and is replaced: write site paths as full URLs.
_PSEG = r"[^\s\"'`<>|,;()\[\]{}\\/]+"                 # a run of path characters without spaces or separators
_PSEG_SP = rf"{_PSEG}(?: {_PSEG})*"                   # the same with single spaces inside
_NOT_AFTER = r"(?<![\w.~/\\<>)\]}*?%-])"              # a root never follows a word, a path, a tag, a glob or ')'
_UNC_ROOT = r"\\\\(?=[A-Za-z0-9])|(?<!:)//(?=[A-Za-z0-9])"   # '\\server' or '//server' (not after 'scheme:')
_ABS_PATH = re.compile(rf"{_NOT_AFTER}(?:[A-Za-z]:[\\/]|{_UNC_ROOT}|/(?=[A-Za-z_.~$]))(?:{_PSEG_SP}[\\/])*"
                       rf"(?:{_PSEG_SP}\.[A-Za-z0-9]{{1,8}}(?![\w-]|\.[\w-])|{_PSEG}[\\/]?)")
_URL = re.compile(r"\b[A-Za-z][A-Za-z0-9+.-]*://[^\s\"'<>]*")
_NOT_IN_PATH = r"(?<![\w.~/\\-])"                     # project root / home folder: not inside a longer path
_END = r"(?![\w-]|\.[\w-])"                           # end of a folder name ('.' counts only before a space or end)


def _path_forms(p) -> tuple:
    """Spellings of one folder (as given and with links resolved), longest first; never '/' itself."""
    forms = {str(p), os.path.realpath(p), os.path.abspath(p)}
    return tuple(sorted((f for f in forms if len(Path(f).parts) >= 2), key=len, reverse=True))


def _home_forms() -> tuple:
    try:
        return _path_forms(Path.home())
    except (RuntimeError, KeyError):     # no home folder known
        return ()


_ROOT_FORMS = tuple(sorted(set(_path_forms(ROOT)) | set(_path_forms(Path(os.path.abspath(__file__)).parents[1])),
                           key=len, reverse=True))
_HOME_FORMS = _home_forms()


def is_public_path(path) -> bool:
    """True if path lies under results/ or report/ (the public tree)."""
    rp = Path(path).resolve()
    return any(rp == d.resolve() or d.resolve() in rp.parents for d in PUBLIC_DIRS)


def _disp(p) -> str:
    """Path for a report: relative to the project root, or '<outside project>/<name>' (no machine paths)."""
    q = Path(p)
    if not q.is_absolute():
        return str(p)
    try:
        return str(q.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return "<outside project>/" + q.name


def _abs_repl(m) -> str:
    p = m.group(0)
    tail = re.search(r"[.,:;!?]*$", p).group(0)    # sentence punctuation after the path stays outside it
    core = p[:len(p) - len(tail)].rstrip("/\\")
    parts = [x for x in re.split(r"[\\/]", core) if x]
    if p.startswith(("//", "\\\\")) and parts:              # UNC: the server name is machine-specific too
        return "<outside project>" + ("/" + parts[-1] if len(parts) >= 2 else "") + tail
    if not parts or core in GENERIC_PATHS or (p.startswith("/") and len(parts) == 1 and parts[0] != "~"):
        return p                                   # generic, or one folder below '/': nothing machine-specific
    return ("~" if parts == ["~"] else "<outside project>/" + parts[-1]) + tail


def _scrub_text(s: str) -> str:
    """Machine paths out of one string. In this order: 'file://' before a path is dropped ('file://server/...' becomes
    the UNC path '//server/...'); the project root becomes a
    relative path ('<project root>' for the root itself); the home folder becomes '~' and a path below it
    '<outside project>/<last segment>' (the home folder goes first, so that a space in it cannot cut the match); then
    every other absolute path outside a URL becomes '<outside project>/<last segment>' (see _ABS_PATH)."""
    s = re.sub(r"(?i)\bfile://(?=/|[A-Za-z]:[\\/])", "", s)
    s = re.sub(r"(?i)\bfile:(?=//[A-Za-z0-9])", "", s)          # a file URL with a host: a UNC path
    for r in _ROOT_FORMS:
        s = re.sub(_NOT_IN_PATH + re.escape(r) + r"[\\/]", "", s)
        s = re.sub(_NOT_IN_PATH + re.escape(r) + _END, "<project root>", s)
    for h in _HOME_FORMS:
        s = re.sub(_NOT_IN_PATH + re.escape(h) + _END, "/~", s)   # '/~...' is then matched as one absolute path
    out, i = [], 0
    for u in _URL.finditer(s):                                    # URLs are kept whole
        out += [_ABS_PATH.sub(_abs_repl, s[i:u.start()]), u.group(0)]
        i = u.end()
    return "".join(out) + _ABS_PATH.sub(_abs_repl, s[i:])


def _scrub_key(k) -> str:
    """A dict key as JSON writes it (text), scrubbed like any other text; NaN / inf keys become 'null'."""
    if isinstance(k, str):
        return _scrub_text(k)
    if k is None or isinstance(k, (bool, np.bool_)):
        return json.dumps(None if k is None else bool(k))
    if isinstance(k, (int, np.integer)):
        return str(int(k))
    if isinstance(k, (float, np.floating)):
        return json.dumps(float(k)) if np.isfinite(k) else "null"
    return _scrub_text(str(k))                                     # tuples, paths, dates: as text


def _scrub(x, key=None):
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            if k in PRICE_LEVEL_KEYS or k in EVENT_KEYS:
                continue
            if k in EVENT_LIST_KEYS:
                if f"{k}_count" in x:            # an explicit (full) count is copied under its own key
                    continue
                k, v = f"{k}_count", (len(v) if isinstance(v, (list, tuple)) else None)
            base = kk = _scrub_key(k)
            n = 2
            while kk in out:                     # two keys scrub to the same text: keep both
                kk, n = f"{base} #{n}", n + 1
            out[kk] = _scrub(v, k)
        return out
    if isinstance(x, (list, tuple, set, frozenset, np.ndarray)):
        items = (x.tolist() if isinstance(x, np.ndarray) else sorted(x, key=repr) if isinstance(x, (set, frozenset))
                 else x)
        return [_scrub(v, key) for v in items]
    if x is None or isinstance(x, (bool, np.bool_)):
        return None if x is None else bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None          # NaN / inf -> null (valid JSON)
    if x is pd.NaT or x is pd.NA:
        return None
    if isinstance(x, os.PathLike):
        return _scrub(str(os.fspath(x)), "path")
    if isinstance(x, str):
        if key in PATH_KEYS and x.startswith("/") and x.rstrip("/") not in GENERIC_PATHS:
            return _disp(x)
        return _scrub_text(x)
    return _scrub_text(str(x))               # any other object is written as text (as json default=str would do)


def public_report(rep: dict) -> dict:
    """Copy for results/ (public repository): no price levels of the source (PRICE_LEVEL_KEYS), no single-event
    returns (EVENT_KEYS; lists in EVENT_LIST_KEYS become counts), no machine paths in keys or values (_scrub_text),
    NaN and inf written as null at any depth. Tuples and sets are written as lists, other objects as scrubbed text."""
    return _scrub(rep)


def _write_json(obj, path: Path, public: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str, allow_nan=not public))
    tmp.replace(path)


def write_reports(rep: dict, full_path: Path | None = None, public_path: Path | None = None) -> tuple:
    """`report`: merge rep into the full private copy, then write the public copy from it. Keys that only the old
    public copy has (e.g. data_terms_status, added by hand) are kept there."""
    full_path = Path(full_path) if full_path is not None else private_path(REPORT_NAME)
    public_path = Path(public_path) if public_path is not None else PUBLIC_REPORT
    if is_public_path(full_path):
        raise SystemExit(f"REFUSED: the full report may not go under results/ or report/ ({_disp(full_path)})")
    old = json.loads(full_path.read_text()) if full_path.exists() else {}
    full = {k: v for k, v in old.items() if k not in rep} | rep
    _write_json(full, full_path)
    old_pub = json.loads(public_path.read_text()) if public_path.exists() else {}
    # keys kept from the old public copy go through the same scrub (an old 'build' section may hold price levels)
    pub = public_report({k: v for k, v in old_pub.items() if k not in full} | full)
    _write_json(pub, public_path, public=True)
    return full_path, public_path


# ----------------------------------------------------------------------------- download (disabled)
def refusal_message(err: Exception) -> str:
    """Text printed when `download` / `update` stop at the data-terms guard."""
    return ("\nREFUSED: " + str(err) + "\nDukascopy's Terms of Use (" + TERMS_URL + ", checked " + TERMS_CHECKED
            + ") say:\n  \"" + TERMS_QUOTES["automated_access"] + "\"\n  \"" + TERMS_QUOTES["database"].split(". ")[0]
            + ".\"\n`download` and `update` are disabled and no command-line flag opens them (data-terms audit, "
            "2027-01-02; DATA_LICENSES.md). If Dukascopy ever grants\nwritten consent, the block is lifted in one "
            "reviewed change: record the consent reference in src/data_terms.py, remove\ndatafeed.dukascopy.com from "
            "DO_NOT_FETCH there, and remove the dukascopy_blocked() calls in download() and main() of this script.\n"
            "Personal-use route: export 1-minute BID and ASK CSVs with Dukascopy's own tools (web Historical Data "
            "Export\nor JForex) into data/raw/dukascopy/csv/ and run the `build` command.\n")


def _wanted_days(meta: dict, start: dt.date, end: dt.date) -> list:
    days = pd.date_range(start, end, freq="D")
    if meta["cls"] in ("stock_cfd", "etf_cfd"):
        days = days[days.weekday < 5]
    else:
        days = days[days.weekday != 5]              # keep Sunday: the week opens Sunday evening New York time
    return [d.date() for d in days]


def download(insts, start, end, consent_ref: str | None = None, rate: float = DEFAULT_RATE, sides=SIDES,
             raw_dir=RAW_DIR, max_consecutive_fail: int = 20):
    """Disabled. Raises DataTermsBlocked before any request: no written consent from Dukascopy is on file and
    datafeed.dukascopy.com is on the do-not-fetch list (src/data_terms.py). consent_ref does not open the gate; it is
    only the reference logged with every file if the block is ever lifted (see refusal_message)."""
    dukascopy_blocked("src/fetch_dukascopy.py download/update")      # unconditional: raises, nothing below runs
    import requests
    rate = min(max(rate, 0.01), MAX_RATE)
    gap = 1.0 / rate
    yday = (pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1)).date()
    end = min(pd.Timestamp(end).date(), yday)
    sess = requests.Session()
    sess.headers["User-Agent"] = UA
    logf = Path(raw_dir) / "_download_log.jsonl"
    logf.parent.mkdir(parents=True, exist_ok=True)
    last = [0.0]
    cnt = {"ok": 0, "skip": 0, "404": 0, "fail": 0}
    consec = 0

    def wait():
        dtw = last[0] + gap - time.monotonic()
        if dtw > 0:
            time.sleep(dtw)
        last[0] = time.monotonic()

    for inst in insts:
        meta = INSTRUMENTS[inst]
        s0 = max(pd.Timestamp(start).date(), pd.Timestamp(meta["effective_start"]).date())
        for d in _wanted_days(meta, s0, end):
            for side in sides:
                f = raw_path(Path(raw_dir), inst, side, d)
                if f.exists():
                    cnt["skip"] += 1
                    continue
                url = URL.format(inst=inst, y=d.year, m0=d.month - 1, d=d.day, side=side)
                check_fetch_allowed(url)              # raises DataTermsBlocked while the host is on DO_NOT_FETCH
                f.parent.mkdir(parents=True, exist_ok=True)
                status, nbytes = "fail", 0
                for attempt in range(6):
                    wait()
                    try:
                        r = get_checked(sess, url, timeout=60)   # URL and every redirect hop checked before sending
                    except requests.RequestException:
                        time.sleep(min(300, 5 * 2 ** attempt))
                        continue
                    if r.status_code == 200:
                        tmp = f.with_name(f.name + ".tmp")
                        tmp.write_bytes(r.content)
                        tmp.replace(f)
                        status, nbytes = "ok", len(r.content)
                        break
                    if r.status_code == 404:
                        if (yday - d).days > 10:            # old days: 404 is final -> empty marker (resume skips it)
                            f.write_bytes(b"")
                        status = "404"
                        break
                    if r.status_code in (429, 503):
                        ra = r.headers.get("Retry-After", "")
                        try:
                            secs = float(ra)
                        except ValueError:
                            try:
                                secs = (email.utils.parsedate_to_datetime(ra) -
                                        dt.datetime.now(dt.timezone.utc)).total_seconds()
                            except (TypeError, ValueError):
                                secs = 60 * (attempt + 1)
                        time.sleep(min(900, max(5, secs)))
                        continue
                    time.sleep(min(300, 5 * 2 ** attempt))
                cnt[status] += 1
                consec = consec + 1 if status == "fail" else 0
                with logf.open("a") as fh:
                    fh.write(json.dumps({"utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                         "inst": inst, "date": str(d), "side": side, "status": status,
                                         "bytes": nbytes, "consent": consent_ref}) + "\n")
                if consec >= max_consecutive_fail:
                    log("stopping: too many consecutive failures (server refusing or down)", cnt)
                    return cnt
                if sum(cnt.values()) % 200 == 0:
                    log(inst, d, cnt)
    log("download done", cnt)
    return cnt


def last_on_disk(raw_dir: Path, inst: str):
    base = Path(raw_dir) / "bi5" / inst
    ds = [pd.Timestamp(p.name[:8]).date() for p in base.glob("*/*.bi5") if p.stat().st_size > 0] if base.exists() else []
    return max(ds) if ds else None


# ----------------------------------------------------------------------------- inventory / report
def legacy_inventory() -> dict:
    out = {}
    for L in LEGACY_DIRS:
        if not L.exists():
            continue
        for d in sorted(L.iterdir()):
            fs = sorted(p for p in d.glob("*.bi5"))
            ne = [p for p in fs if p.stat().st_size > 0]
            yrs: dict = {}
            for p in ne:
                yrs[p.stem[:4]] = yrs.get(p.stem[:4], 0) + 1
            out[str(d.relative_to(ROOT))] = {
                "instrument": d.name, "side": "BID only (file name YYYYMMDD.bi5 = BID_candles_min_1)",
                "files": len(fs), "nonempty": len(ne), "bytes": int(sum(p.stat().st_size for p in fs)),
                "first": ne[0].stem if ne else None, "last": ne[-1].stem if ne else None, "nonempty_by_year": yrs}
    for p in LEGACY_DERIVED:
        if p.exists():
            out[str(p.relative_to(ROOT))] = {"derived_from_legacy_raw": True, "bytes": p.stat().st_size}
    return out


def local_inventory(raw_dir: Path = RAW_DIR, csv_tz=None) -> dict:
    src = Sources(raw_dir, False, csv_tz)
    out = {}
    for inst in INSTRUMENTS:
        dm = src.bi5_days(inst)
        n = {s: sum(1 for v in dm.values() if s in v) for s in SIDES}
        csvf = {s: [p.name for p, _, _ in src.csv.files.get((inst, s), [])] for s in SIDES}
        if any(n.values()) or any(csvf.values()):
            out[inst] = {"bi5_files": n, "first": str(min(dm)) if dm else None, "last": str(max(dm)) if dm else None,
                         "csv_files": csvf}
    return {"instruments": out, "csv_unmatched": src.csv.unmatched}


ROBOTS_NOTE = {"https://www.dukascopy.com/robots.txt": "'User-agent: *' with an empty 'Disallow:' (no path disallowed "
                                                       "for generic agents); two named AI crawlers get Crawl-delay: 10",
               "https://datafeed.dukascopy.com/robots.txt": "none (HTTP 503 at 21:30 UTC, HTTP 404 at 21:55 UTC)"}

SOURCES = [
    {"name": "Dukascopy historical datafeed: 1-minute BID/ASK candles", "host": "datafeed.dukascopy.com",
     "url_pattern": URL.replace("{inst}", "<INST>").replace("{y:04d}", "<YYYY>").replace("{m0:02d}", "<MM-1, 00=Jan>")
     .replace("{d:02d}", "<DD>").replace("{side}", "<BID|ASK>"),
     "used_by_D5": False,
     "note": "back end of the website's historical-data tool and of the JForex platform; one LZMA file per UTC day and "
             "side, 24-byte big-endian records (seconds since 00:00 UTC, open, close, low, high as integers, volume "
             "float32)"},
    {"name": "Dukascopy website Terms of Use", "url": TERMS_URL, "retrieved_utc": "2027-01-01T21:3x",
     "local_copy": "data/raw/dukascopy/tou/terms_of_use_extracted_2027-01-01.txt (extracted text, sha256 7ada40f6...)"},
    {"name": "Dukascopy llms.txt (guidance for crawlers and AI agents)", "url": LLMS_URL,
     "local_copy": "data/raw/dukascopy/tou/llms_www.dukascopy.com_2027-01-01.txt"},
    {"name": "Dukascopy robots.txt", "url": "https://www.dukascopy.com/robots.txt",
     "local_copy": "data/raw/dukascopy/tou/robots_www.dukascopy.com_2027-01-01.txt"},
    {"name": "Dukascopy Historical Data Export page (manual, user-driven export route)",
     "url": "https://www.dukascopy.com/swiss/english/marketwatch/historical/"},
    {"name": "dukascopy-node instrument metadata (third party, not affiliated with Dukascopy)",
     "url": "https://github.com/Leo4815162342/dukascopy-node/blob/master/src/utils/instrument-meta-data/generated/"
            "instrument-meta-data.json",
     "used_for": "instrument codes and first-history dates only (facts); the package was not installed or run. Its "
                 "README: 'dukascopy-node is not affiliated, endorsed, or vetted by Dukascopy Bank SA.'"},
    {"name": "official closes for the build's 16:00 basis check",
     "path": "none: the check needs a licensed daily close series (build --ref-close); the frozen round-3 Yahoo "
             "panels are not read"},
]

# Recounted on 2027-01-02 from the D5 session log (private): 17 requests. An earlier text said robots.txt x3 on www.
REQUESTS_MADE = {
    "summary": "D5 sent 17 requests to Dukascopy hosts on 2027-01-01: robots.txt x2 on www, x2 on datafeed and x1 on "
               "freeserv; llms.txt x2; the Terms of Use, the disclaimer, the historical-data page x3, the widget page "
               "x2, one forum thread (HTTP 410); and 2 datafeed candle files. Fourteen were sent with curl and the "
               "generic 'research-script/1.0' user agent, one at a time. Three (the disclaimer, the first "
               "historical-data page read and the forum thread) went through a page-fetch tool that sets its own user "
               "agent; the disclaimer and that page read were sent in the same step, so they may have overlapped. "
               "Recounted on 2027-01-02 from the D5 session log, one request per page fetched (the log does not show "
               "redirect hops).",
    "itemised": [
        {"what": "robots.txt", "host": "www.dukascopy.com", "n": 2, "client": "curl", "http": [200, 200]},
        {"what": "robots.txt", "host": "datafeed.dukascopy.com", "n": 2, "client": "curl", "http": [503, 404]},
        {"what": "robots.txt", "host": "freeserv.dukascopy.com", "n": 1, "client": "curl", "http": [404]},
        {"what": "llms.txt", "host": "www.dukascopy.com", "n": 2, "client": "curl", "http": [200, 200]},
        {"what": "Terms of Use page", "host": "www.dukascopy.com", "n": 1, "client": "curl", "http": [200]},
        {"what": "disclaimer page", "host": "www.dukascopy.com", "n": 1, "client": "page-fetch tool",
         "http": ["content returned"]},
        {"what": "historical-data page", "host": "www.dukascopy.com", "n": 3,
         "client": "page-fetch tool x1, then curl x2", "http": ["content returned", 200, 200]},
        {"what": "widget page", "host": "www.dukascopy.com", "n": 2, "client": "curl", "http": [200, 200]},
        {"what": "forum thread", "host": "www.dukascopy.com", "n": 1, "client": "page-fetch tool", "http": [410]},
        {"what": "datafeed candle file", "host": "datafeed.dukascopy.com", "n": 2, "client": "curl",
         "http": [503, 200]}],
    "datafeed_candle_requests": [
        {"url": "https://datafeed.dukascopy.com/datafeed/USA500IDXUSD/2024/00/02/BID_candles_min_1.bi5",
         "status": 503, "stored": False},
        {"url": "https://datafeed.dukascopy.com/datafeed/USA500IDXUSD/2024/00/02/ASK_candles_min_1.bi5",
         "status": 200, "bytes": 12372, "stored": False,
         "note": "connectivity probe sent BEFORE the Terms of Use were read; the body went to /dev/null"}],
    "third_party": "raw.githubusercontent.com (dukascopy-node metadata, LICENSE, README, a few 404 path probes), "
                   "api.github.com (403), support.tickstory.com (one thread), web search",
}

PUBLICATION_TIMING = {
    "duka_1m (per candle)": "OHLC of the quotes in [ts_et, ts_et + 1 min). The close is the last quote before ts_et + 1 "
                            "min. A trader watching a live Dukascopy feed knows it at ts_et + 1 min. Dukascopy serves "
                            "the daily historical file only after the UTC day ends.",
    "duka_5m (per bar)": "Aggregate of the 1-minute candles starting in [ts_et, ts_et + 5 min); known at ts_et + 5 min. "
                         "mid_c of the bar starting 15:55 ET is the CFD mid at 16:00:00 ET.",
    "rth, trade_date": "Deterministic exchange calendar, known in advance. Rule-based NYSE holidays, early closes at "
                       "13:00 (July 3 Mon-Thu, the day after Thanksgiving, Dec 24 Mon-Thu) and special closures "
                       "(2001-09-11..14, 2004-06-11, 2007-01-02, 2012-10-29/30, 2018-12-05, 2025-01-09). A round-4 "
                       "comparison with SPY trading days from the frozen round-3 Yahoo files found them identical "
                       "over 2000-2026 (provisional; not recomputed).",
    "adj (stock CFDs)": "Back-adjustment to the latest share basis: adj(t) = 1 / product of split ratios that take "
                        "effect after t. It uses future split dates. That is harmless for returns and signals scaled "
                        "by returns, but it is look-ahead in price levels. Use raw prices (adj = 1) for level-based "
                        "signals such as round-number effects.",
    "reference closes used in checks": "Official index close known about 16:00-16:05 ET; SPY/QQQ closing-auction "
                                       "print about 16:00 ET; COMEX gold settlement 13:30 ET; NYMEX WTI 14:30 ET; VIX "
                                       "close 16:15 ET.",
}

PLANNED_OUTPUTS = [
    {"name": "duka_1m_<INST>_<YYYY>", "path": "data/clean/duka_1m/duka_1m_<INST>_<YYYY>.parquet", "built": False,
     "frequency": "1 minute (active minutes only)",
     "index": "ts_et = minute START, tz America/New_York (DST from the IANA database)",
     "columns": "bid_o bid_h bid_l bid_c bid_v ask_o ask_h ask_l ask_c ask_v rth"},
    {"name": "duka_5m", "path": "data/clean/duka_5m.parquet", "built": False, "frequency": "5 minutes",
     "index": "ts_et = 5-minute bar START, tz America/New_York; long format, one row per (ts_et, inst)",
     "columns": "inst mid_o mid_h mid_l mid_c bid_c ask_c spread_bp spread_bp_mean vol_bid vol_ask n_min rth "
                "trade_date adj"},
]

KNOWN_ISSUES = [
    "NOT DOWNLOADED. The Dukascopy Terms of Use forbid using any scraper, robot, bot or other automated tool to "
    "access, acquire or copy data 'found on or accessed through the WEBSITE' without Dukascopy's prior express written "
    "consent. They also forbid using the information 'to construct a database of any kind' and license downloads "
    "'ONLY for your own personal, non-commercial use'. The historical datafeed serves the website's own "
    "historical-data tool, so a script that pulls it is automated acquisition. No consent is on file, so D5 ran no "
    "bulk download. datafeed.dukascopy.com has no robots.txt and www.dukascopy.com/robots.txt disallows nothing; "
    "neither grants a data licence. The llms.txt asks for one request at a time and at least 10 s between page "
    "requests.",
    "Round-3 legacy caches (data/cache_N2/duka_raw, data/cache_N2V/duka_raw). experiments/N2_intraday_momentum_last_"
    "half_hour.py (download_cfd: 6 threads) and experiments/N2V_download.py (4 threads) fetched them automatically with "
    "a browser-like 'Mozilla/5.0' user agent. The Terms of Use also say 'You may not forge headers or otherwise "
    "manipulate identifiers in order to disguise the origin'. The caches hold BID candles only: USA500IDXUSD on 2,670 "
    "UTC days and USATECHIDXUSD on 2,121 UTC days, 2014-01-02..2024-03-29. D5 opened none of these files; it only "
    "listed their names and sizes. The derived parquet caches and the round-3 CFD results (N2 cfd_long_history, N2V C1) "
    "carry the same caveat. Decision (data-terms audit, 2027-01-02): no Dukascopy download without written consent, "
    "so `download` and `update` raise DataTermsBlocked before any request; the round-3 raw files are quarantined "
    "(moved, not deleted); `build --use-legacy-caches` raises; numbers built on those files are labelled provisional "
    "[CFD].",
    "D5 sent two datafeed candle requests as a connectivity probe before it read the Terms of Use: BID returned 503, "
    "ASK returned 200 (12,372 bytes). Nothing was stored.",
    "Once data are obtained legitimately, these properties of the source still apply. CFD quotes are Dukascopy's own "
    "prices, not exchange trades. Index CFDs follow the futures with a basis adjustment to the cash index, so the "
    "16:00 ET mid differs from the official close. Round 3 measured this on BID data: median |CFD 16:00 - official "
    "close| was 1.8 bp for the S&P 500 and 2.0 bp for the Nasdaq-100, with the best match at the close of the 15:59 "
    "candle. Volumes are Dukascopy's internal units, not exchange volume. Spreads are Dukascopy CFD spreads; do not "
    "use them as cost estimates for ETFs or stocks.",
    "History is shorter than 2014 for some instruments. Stock CFDs have ticks from 2017-01-26 (MSFT minute candles are "
    "listed from 2015-08-26). USSC2000IDXUSD (Russell 2000 proxy) starts 2018-08-08 and VOLIDXUSD starts 2022-10-05. "
    "Meta is listed under the old code FBUSUSD. What VOL.IDX/USD is built from (VIX futures or spot) is unverified.",
    "Stock CFD split handling is unknown: the build tests every listed split (TSLA 2020-08-31 5:1 and 2022-08-25 3:1; "
    "NVDA 2021-07-20 4:1 and 2024-06-10 10:1; AAPL 2020-08-31 4:1; AMZN 2022-06-06 20:1; GOOGL 2022-07-18 20:1) and "
    "sets adj accordingly; overnight moves over 50 % are listed for review. WTI had a negative front-month "
    "settlement on 2020-04-20; check what LIGHT.CMD/USD did that week before using it.",
    "No licensed reference close series is in the project, so the build runs coverage, spread, outlier, split and "
    "DST checks but skips the 16:00 basis check (it needs a licensed close series; the frozen round-3 Yahoo files "
    "are not read). EURUSD, USDJPY and Brent would have no reference even then. For FX and metals the DST test uses "
    "the spread-by-hour profile. London and Tokyo change DST on other dates, so for these instruments the test is "
    "indicative only.",
    "The single-stock list (TSLA, NVDA, AAPL, MSFT, AMZN, META, GOOGL) is today's mega caps, chosen with hindsight: "
    "a survivorship and selection bias for any cross-sectional use. Dukascopy's US stock CFD list is itself a "
    "current list.",
    "The 5-minute mid high and low are (bid_h + ask_h) / 2 and (bid_l + ask_l) / 2, an approximation of the true mid "
    "extremes. Minutes without quotes are absent, not NaN-filled, so as-of lookups must allow gaps; the daily checks "
    "look back up to 60 minutes.",
    "The price scale is detected at build time: the per-sample ratio to a same-unit reference, or the price-range rule "
    "when no reference exists (the normal case now). A disagreement with the default decimals is reported, not "
    "hidden.",
    "The only verification so far is synthetic (selftest). Real-data basis, drift and timing checks against the "
    "official SPY/QQQ and index closes will exist only after `build` runs on legitimately obtained files with a "
    "licensed close series.",
    "Interpretation aid for a future SPY/QQQ basis check: the index/ETF close ratio drifts on its own, so any "
    "CFD-vs-ETF basis inherits that drift and the ex-dividend steps. A round-4 measurement on the frozen round-3 "
    "Yahoo files put the daily noise at about 2.5 bp MAD (provisional; no longer computed).",
]

SIGNALS_IF_ENABLED = [
    "Intraday momentum and reversal over 12 years, where round 3 had 730 days of hourly bars: first half hour -> last "
    "half hour and r_sofar(15:30) -> r_last on SPX, NDX, DJI and RUT CFDs (2014-2026; RUT from 2018-08) and on the "
    "mega-cap CFDs (2017-2026).",
    "Gamma-conditioned closing behaviour: last-30-minute return and post-close drift (16:00-17:00 ET from the 23-hour "
    "index CFD) conditioned on D2's GEX/DIX.",
    "Overnight and opening effects: close-to-open split into post-close, Asia, Europe and US pre-market segments; "
    "opening gap vs the pre-open drift; weekend gaps from the Sunday 18:00 ET reopen.",
    "Intraday lead-lag at 1-5 minutes between the index CFDs, the mega-cap CFDs, gold, WTI/Brent, EURUSD and USDJPY, "
    "estimated on past data only.",
    "Event responses at minute resolution: FOMC (data/clean/fomc_dates.csv), 08:30 ET macro releases, and the "
    "half-hour around the close on LETF-heavy days.",
    "Spread and liquidity state as a conditioning variable (spread_bp, n_min); intraday VOL.IDX vs VIX from 2022-10.",
]

HOW_TO_ENABLE = [
    "Option A (automated datafeed download): closed by the data-terms audit, 2027-01-02. `download` and `update` "
    "raise DataTermsBlocked before any request, whatever the command line says: dukascopy_blocked() is called "
    "unconditionally and check_fetch_allowed() refuses datafeed.dukascopy.com, which is on the do-not-fetch list in "
    "src/data_terms.py. No command-line flag or consent string opens them. Written consent can be requested through "
    "https://www.dukascopy.com/swiss/english/about/contact/. If Dukascopy grants it, the block is lifted in one "
    "reviewed change: record the consent reference in src/data_terms.py, remove datafeed.dukascopy.com from "
    "DO_NOT_FETCH there, and remove the dukascopy_blocked() calls in download() and main() of this script. The default "
    "set 2014-2026 is about 110k files (BID+ASK), about 61 h at 0.5 req/s; use only the rate the consent allows.",
    "Option B (manual, personal use): export 1-minute BID and ASK CSVs with Dukascopy's own tools (website Historical "
    "Data Export, or JForex Historical Data Manager with a free demo account; read the licence text JForex shows). Save "
    "them in data/raw/dukascopy/csv/ keeping the instrument and BID/ASK in the file name, then run python3 "
    "src/fetch_dukascopy.py build. If the time column has no GMT/UTC marker, add --csv-tz. The build report goes to "
    "data/private_results/D5_data.json (git-ignored), because it holds price levels of the source; python3 "
    "src/fetch_dukascopy.py report then writes the public copy results/D5_data.json without them "
    "(public_report()). The data stay for personal, non-commercial use, as the licence says.",
    "Option C (closed by the data-terms audit, 2027-01-02): building from the round-3 caches is refused, because "
    "they were fetched by automated download without Dukascopy's consent; --use-legacy-caches raises.",
]


def round3_prior_checks() -> dict:
    out = {"caveat": "computed in round 3 from the BID-only legacy caches (see known_issues); not re-run by D5"}
    p = ROOT / "results" / "N2_intraday_momentum_last_half_hour.json"
    if p.exists():
        c = json.loads(p.read_text()).get("cfd_long_history", {})
        out["N2"] = {k: {kk: vv for kk, vv in v.items() if not isinstance(vv, (dict, list))} for k, v in c.items()}
    p = ROOT / "results" / "N2V_verify.json"
    if p.exists():
        c = json.loads(p.read_text()).get("C1_cfd", {})
        out["N2V_alignment_median_abs_bp_vs_official_close"] = {
            k: {t: v2.get("median_abs_bp_vs_official_close") for t, v2 in v.get("alignment_check", {}).items()}
            for k, v in c.items()}
        out["N2V_note"] = ("c16:00 = close of the candle STARTING 15:59 ET (price at 16:00:00); c16:00_minus1h / "
                           "_plus1h = the same minute one hour off (DST-error test). The best match is at c16:00.")
    return out


# The report used to compute these two sections from the frozen round-3 Yahoo panels. They are not computed any more.
YAHOO_SKIP_NOTE = "Yahoo data are frozen and not used for new analysis"
CALENDAR_CHECK_SKIPPED = {
    "status": "skipped: comparing the rule-based NYSE calendar with SPY trading days needs a licensed close series "
              f"({YAHOO_SKIP_NOTE})"}
RATIO_DRIFT_SKIPPED = {
    "status": "skipped: the index/ETF close ratio drift needs a licensed close series "
              f"({YAHOO_SKIP_NOTE})"}


def static_report(selftest_results: list | None = None) -> dict:
    series_avail = []
    for k, v in INSTRUMENTS.items():
        series_avail.append({"instrument": k, "name": v["name"], "label": v["label"], "class": v["cls"],
                             "default_set": v["default"], "minute_history_start": v["minute_start"],
                             "tick_history_start": v["tick_start"], "effective_start": v["effective_start"],
                             "window_requested": f"{max(PROJECT_START, int((v['effective_start'] or '2014')[:4]))}-01"
                                                 " .. latest available",
                             "references_for_basis_check": v["refs"], "check_time_et": v["check_time"],
                             "listed_splits": v["splits"], "note": v["note"], "built": False})
    return {
        "prefix": "D5",
        "title": "Dukascopy 1-minute BID/ASK CFD candles (long-history intraday): terms review, disabled fetcher, "
                 "local builder",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "status": "NOT_DOWNLOADED - Dukascopy's Terms of Use forbid automated access/acquisition of data accessed "
                  "through the website without prior express written consent, and database construction; no consent "
                  "on file. No clean Dukascopy panel was built.",
        "decision_basis": "Task rule: 'If automated download is forbidden, do not download; report it.'",
        "fetcher": {"script": "src/fetch_dukascopy.py",
                    "commands": ["status", "report", "build", "selftest",
                                 "download (disabled)", "update (disabled)"],
                    "download_gate": "download/update raise DataTermsBlocked before any request and exit with code "
                                     "2: dukascopy_blocked() is called unconditionally and check_fetch_allowed() "
                                     "refuses datafeed.dukascopy.com (src/data_terms.py); no command-line flag opens "
                                     "them",
                    "politeness_if_enabled": f"single connection, default {DEFAULT_RATE} req/s, hard cap {MAX_RATE} "
                                             "req/s, Retry-After honoured on 429/503, exponential back-off, resume "
                                             "(existing files skipped, 404 markers for old days), stop after 20 "
                                             f"consecutive failures, User-Agent '{UA}'",
                    "resources": "single process, BLAS threads = 1, one instrument-year in memory (selftest peak RSS "
                                 "about 0.25 GB)"},
        "sources": SOURCES,
        "terms_of_use": {"url": TERMS_URL, "checked": TERMS_CHECKED, "quotes": TERMS_QUOTES,
                         "llms_txt": {"url": LLMS_URL, "quotes": LLMS_QUOTES}, "robots": ROBOTS_NOTE,
                         "conclusion": "automated download forbidden without prior express written consent -> not "
                                       "downloaded"},
        "requests_made_to_dukascopy": REQUESTS_MADE,
        "legacy_caches_round3": {"inventory": legacy_inventory(),
                                 "acquisition": "automated (N2 download_cfd 6 threads; N2V_download.py 4 threads), "
                                                "User-Agent 'Mozilla/5.0', BID side only",
                                 "D5_usage": "not opened; listing only"},
        "local_raw_inventory": local_inventory(),
        "series": series_avail,
        "outputs_planned": PLANNED_OUTPUTS,
        "outputs_built": [],
        "coverage_and_missing": "none built; `build` writes coverage, missing days (NYSE calendar for US-linked "
                                "instruments, weekdays for FX/metals/energy), RTH activity, spreads and outliers into "
                                "the 'build' section of data/private_results/D5_data.json; `report` copies a redacted "
                                "version (no price levels, no single-event returns) into results/D5_data.json",
        "publication_timing": PUBLICATION_TIMING,
        "checks_done": [
            "Terms of Use, robots.txt (www, datafeed, freeserv) and llms.txt read and archived under "
            "data/raw/dukascopy/tou/.",
            "Searched for any Dukascopy statement that permits automated datafeed use; none found. The only published "
            "terms are the website TCU. A third-party vendor (Tickstory) tells its users they are bound by Dukascopy's "
            "licence terms, and its forum reports the JForex download prompt reads 'PERSONAL USE'.",
            "Builder verified on synthetic data, run by `python3 src/fetch_dukascopy.py selftest` and embedded below: "
            "UTC->ET mapping exact across both 2023 DST switches; RTH flags (390 minutes, 210 on the 2023-11-24 early "
            "close); 5-minute aggregation; spread; price-scale detection; basis (+2.0 bp recovered); timing-offset "
            "scan (0 min, and -5 min for a reference taken at 15:55); split detection and adjustment; trade_date roll; "
            "CSV import in both GMT and local+offset formats identical to the bi5 path; the BID-only legacy path is "
            "used only with the flag; a time base that ignores DST is flagged at both switches (activity profile and "
            "spread profile); download and update refuse before any request (exit 2, nothing written).",
            "Rule-based NYSE calendar (holidays, 13:00 early closes, special closures). The comparison with SPY "
            "trading days (calendar_check_vs_SPY) and the index/ETF close ratio drift (etf_index_ratio_drift) are "
            "skipped: both need a licensed close series (" + YAHOO_SKIP_NOTE + ").",
            "Every quoted Terms of Use and llms.txt sentence checked verbatim against the archived copies.",
        ],
        "selftest_results": selftest_results,
        "calendar_check_vs_SPY": CALENDAR_CHECK_SKIPPED,
        "round3_prior_real_data_checks": round3_prior_checks(),
        "etf_index_ratio_drift": RATIO_DRIFT_SKIPPED,
        "known_issues": KNOWN_ISSUES,
        "signals_enabled_for_round4": {"now": [], "if_data_obtained_legitimately": SIGNALS_IF_ENABLED},
        "how_to_enable": HOW_TO_ENABLE,
        "instruments_table_source": "codes and history starts: dukascopy-node metadata (see sources); decimals are "
                                    "defaults verified at build time",
    }


# ----------------------------------------------------------------------------- selftest (synthetic data, temp dir)
def _synthetic(tmp: Path) -> dict:
    """Synthetic index CFD (23 h/day, quiet 17:00-18:00 ET, busy RTH), synthetic stock CFD (RTH only, raw prices with
    a 10:1 split), written as datafeed files in UTC; a reference-close file with a +2 bp basis, a lagged reference
    (official close = 15:55 price) and split-adjusted stock closes. Covers both 2023 US DST switches and the
    2023-11-24 early close."""
    rng = np.random.default_rng(7)
    raw = tmp / "raw"
    cal = nyse_calendar("2023-01-01", "2023-12-31")
    days = pd.date_range("2023-02-19", "2023-04-14").append(pd.date_range("2023-10-22", "2023-12-01"))
    truth = {}
    closes, lag, stock_close = {}, {}, {}
    level, slevel = 4000.0, 300.0
    split_day = pd.Timestamp("2023-03-15")
    sspl = "2023-03-15"
    for inst, kind in (("USA500IDXUSD", "index"), ("NVDAUSUSD", "stock")):
        lvl = level if kind == "index" else slevel
        rows = []                                        # (utc datetime64, mid, spread, vol)
        for d in days:
            dd = d.date()
            local_minutes = pd.date_range(d, d + pd.Timedelta(hours=23, minutes=59), freq="1min", tz=ET)
            mod = local_minutes.hour * 60 + local_minutes.minute
            trading = d.normalize() in cal.index
            cm = int(cal.loc[d.normalize(), "close_min"]) if trading else 0
            if kind == "index":
                # Globex-like: Sun-Fri 18:00 .. next day 17:00 ET; quiet hour 17:00-18:00
                wd = d.weekday()
                act = ~((mod >= 17 * 60) & (mod < 18 * 60))
                act &= ~((wd == 5) | ((wd == 6) & (mod < 18 * 60)) | ((wd == 4) & (mod >= 17 * 60)))
                p_act = np.where((mod >= 570) & (mod < 960) & trading, 0.98, 0.35)
            else:
                act = (mod >= 570) & (mod < cm) if trading else np.zeros(len(mod), bool)
                p_act = np.full(len(mod), 0.95)
            act &= rng.random(len(mod)) < p_act
            n = len(mod)
            steps = rng.normal(0, 0.0002, n)
            path = lvl * np.exp(np.cumsum(steps))
            lvl = float(path[-1])
            if kind == "stock" and d.normalize() == split_day:
                path = path / 10.0
                lvl = float(path[-1])
            spread = np.where((mod >= 570) & (mod < 960), 0.0001, 0.0002) * path
            vol = np.where(act, rng.uniform(1, 5, n), 0.0)
            for i in np.flatnonzero(act):
                rows.append((local_minutes[i].tz_convert("UTC").tz_localize(None).to_datetime64(), path[i],
                             spread[i], vol[i]))
            if trading:
                # official close = mid of last active candle starting <= 15:59 (price at 16:00)
                sel = np.flatnonzero(act & (mod <= cm - 1))
                if len(sel):
                    p16 = path[sel[-1]]
                    if kind == "index":
                        closes[d.normalize()] = p16 * np.exp(-2e-4)       # CFD is 2 bp rich vs official close
                        sel5 = np.flatnonzero(act & (mod <= cm - 6))
                        lag[d.normalize()] = path[sel5[-1]]              # 'official' close taken at 15:55
                    else:
                        stock_close[d.normalize()] = p16
        df = pd.DataFrame(rows, columns=["ts", "mid", "spr", "vol"]).set_index("ts")
        if kind == "index":
            level = lvl
        truth[inst] = df
        # write datafeed files per UTC day and side (integers, 3 decimals), flat candles for closed minutes omitted
        for uday, g in df.groupby(df.index.normalize()):
            t = ((g.index - uday).total_seconds()).astype(np.int64)
            for side, sgn in (("BID", -0.5), ("ASK", 0.5)):
                px = np.round((g["mid"] + sgn * g["spr"]).to_numpy() * 1000).astype(np.int64)
                arr = np.zeros(len(g), REC)
                arr["t"], arr["o"], arr["c"], arr["l"], arr["h"] = t, px, px, px, px
                arr["v"] = g["vol"].to_numpy(np.float32)
                p = raw_path(raw, inst, side, uday)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(encode_bi5(arr))
    idx = pd.DatetimeIndex(sorted(closes))
    ref = pd.DataFrame({"^GSPC": pd.Series(closes), "SPY": pd.Series(closes) / 10.0, "LAG": pd.Series(lag)}).reindex(idx)
    sc = pd.Series(stock_close)
    # split-adjusted reference closes (the usual vendor convention): divide pre-split closes by 10
    sc = sc.where(sc.index >= split_day, sc / 10.0)
    ref["NVDA"] = sc.reindex(idx)
    ref.index.name = "Date"
    ref_p = tmp / "ref_close.parquet"
    ref.to_parquet(ref_p)
    return {"raw": raw, "ref": ref_p, "truth": truth, "split": sspl}


def _write_bi5(df: pd.DataFrame, raw: Path, inst: str):
    """df indexed by naive UTC minute with columns mid, spr, vol -> datafeed files (3-decimal integers)."""
    for uday, g in df.groupby(df.index.normalize()):
        t = ((g.index - uday).total_seconds()).astype(np.int64)
        for side, sgn in (("BID", -0.5), ("ASK", 0.5)):
            px = np.round((g["mid"] + sgn * g["spr"]).to_numpy() * 1000).astype(np.int64)
            arr = np.zeros(len(g), REC)
            arr["t"], arr["o"], arr["c"], arr["l"], arr["h"] = t, px, px, px, px
            arr["v"] = g["vol"].to_numpy(np.float32)
            p = raw_path(raw, inst, side, uday)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(encode_bi5(arr))


def selftest(verbose: bool = True) -> tuple:
    global LEGACY_DIRS, _HOME_FORMS
    tmp = Path(tempfile.mkdtemp(prefix="d5_selftest_"))
    results = []
    saved = dict(INSTRUMENTS["NVDAUSUSD"])
    saved_legacy, saved_home = LEGACY_DIRS, _HOME_FORMS
    INSTRUMENTS["NVDAUSUSD"]["splits"] = {"2023-03-15": 10}

    def check(name, cond, detail=""):
        results.append({"check": name, "pass": bool(cond), "detail": str(detail)[:300]})
        if verbose:
            print(("PASS " if cond else "FAIL ") + name, str(detail)[:200])

    try:
        syn = _synthetic(tmp)
        kw = dict(ref_path=syn["ref"], adj_path=None)
        res = build(["USA500IDXUSD", "NVDAUSUSD"], 2023, 2023, raw_dir=syn["raw"], clean_dir=tmp / "clean",
                    report_path=tmp / "report.json", extra_refs={"USA500IDXUSD": ["LAG"]}, **kw)
        r, rs = res["instruments"]["USA500IDXUSD"], res["instruments"]["NVDAUSUSD"]
        check("scale detected (3 decimals)", r["scale"]["decimals"] == 3, r["scale"].get("method"))
        b = r["basis"]["^GSPC"]
        check("basis vs ^GSPC = +2 bp", abs(b["basis_bp_median"] - 2.0) < 0.3, round(b["basis_bp_median"], 3))
        check("timing offset vs ^GSPC = 0 min", b["timing_scan_best_offset_min"] == 0, b["timing_scan_best_offset_min"])
        bl = r["basis"]["LAG"]
        check("timing offset vs a 15:55 reference = -5 min", bl["timing_scan_best_offset_min"] == -5,
              bl["timing_scan_best_offset_min"])
        bs = r["basis"]["SPY"]
        check("basis vs SPY = 1e4*log(10) + 2 bp", abs(bs["basis_bp_median"] - 1e4 * np.log(10) - 2.0) < 0.5,
              round(bs["basis_bp_median"], 2))
        dc = r["dst_check"]
        check("DST: both 2023 switches checked, none flagged", dc["n_transitions_checked"] == 2 and dc["n_flagged"] == 0,
              [(t["date"], t["extreme_hour_before"], t["extreme_hour_after"]) for t in dc["transitions"]])
        check("DST: quiet hour stays 17:00 ET", all(t["extreme_hour_before"] == 17 and t["extreme_hour_after"] == 17
                                                    for t in dc["transitions"]))
        check("split verdict = unadjusted", rs["split_check"]["overall"] == "unadjusted",
              rs["split_check"].get("2023-03-15"))
        check("stock basis vs split-converted reference = 0", abs(rs["basis"]["NVDA"]["basis_bp_median"]) < 0.3,
              round(rs["basis"]["NVDA"]["basis_bp_median"], 4))
        m1 = pd.concat(pd.read_parquet(p) for p in sorted((tmp / "clean" / "duka_1m").glob("duka_1m_USA500*.parquet")))
        loc = m1.index.tz_localize(None)
        check("1m: no quotes 17:00-18:00 ET in either DST regime", int((loc.hour == 17).sum()) == 0)
        full = m1[m1.rth].groupby(loc[m1.rth.to_numpy()].normalize()).size()
        check("1m: <= 390 RTH minutes per day, <= 210 on the 2023-11-24 early close",
              full.max() <= 390 and full.get(pd.Timestamp("2023-11-24"), 0) <= 210,
              (int(full.max()), int(full.get(pd.Timestamp("2023-11-24"), 0))))
        tr_et = syn["truth"]["USA500IDXUSD"].copy()
        tr_et.index = tr_et.index.tz_localize("UTC").tz_convert(ET)
        j = pd.concat([(m1["bid_c"] + m1["ask_c"]) / 2, tr_et["mid"]], axis=1, join="inner").dropna()
        check("1m: mid equals the synthetic truth at the same ET minute", len(j) > 1000 and
              float((j.iloc[:, 0] / j.iloc[:, 1] - 1).abs().max()) < 2e-6, f"{len(j)} minutes")
        p5 = pd.read_parquet(tmp / "clean" / "duka_5m.parquet")
        check("5m: DatetimeIndex with tz America/New_York", isinstance(p5.index, pd.DatetimeIndex) and
              str(p5.index.tz) == ET)
        s5 = p5[p5.inst == "USA500IDXUSD"]
        t5 = tr_et["mid"].groupby(tr_et.index.tz_convert("UTC").floor("5min").tz_convert(ET)).last()
        jj = pd.concat([s5["mid_c"], t5], axis=1, join="inner").dropna()
        check("5m: mid_c equals the last 1-minute truth in the bar", len(jj) > 500 and
              float((jj.iloc[:, 0] / jj.iloc[:, 1] - 1).abs().max()) < 2e-6, f"{len(jj)} bars")
        sp = float(s5[s5.rth]["spread_bp"].median())
        check("5m: RTH spread = 1 bp", abs(sp - 1.0) < 0.05, round(sp, 4))
        n5 = s5[s5.rth].groupby(s5[s5.rth].index.tz_localize(None).normalize()).size()
        check("5m: <= 78 RTH bars per day", n5.max() <= 78, int(n5.max()))
        ns = p5[p5.inst == "NVDAUSUSD"]
        dj = (ns["mid_c"] * ns["adj"]).groupby(ns.index.tz_localize(None).normalize()).last()
        on = float(np.log(dj).diff().abs().max())
        check("5m: split-adjusted stock series has no split jump", on < 0.2, round(on, 4))
        td = s5.loc[s5.index.tz_localize(None).hour == 18, "trade_date"]
        check("5m: 18:00 ET bars belong to the next trade date", bool(len(td)) and bool(
            (pd.DatetimeIndex(td.to_numpy()) == td.index.tz_localize(None).normalize() + pd.Timedelta(days=1)).all()))
        t0 = time.time()
        r2 = build(["USA500IDXUSD"], 2023, 2023, raw_dir=syn["raw"], clean_dir=tmp / "clean", report_path=None, **kw)
        check("incremental rebuild reuses 1m files and keeps all instruments in the 5m panel",
              sorted(r2["panel_5m"]["instruments"]) == ["NVDAUSUSD", "USA500IDXUSD"], f"{time.time() - t0:.1f}s")
        # CSV exports: BID as 'Gmt time', ASK as 'Local time' with a GMT+hhmm suffix (Europe/Zurich, DST changes)
        tr = syn["truth"]["USA500IDXUSD"]
        cdir = tmp / "rawcsv" / "csv"
        cdir.mkdir(parents=True)
        for side, sgn in (("BID", -0.5), ("ASK", 0.5)):
            px = np.round((tr["mid"] + sgn * tr["spr"]).to_numpy() * 1000) / 1000
            df = pd.DataFrame({"Open": px, "High": px, "Low": px, "Close": px, "Volume": tr["vol"].to_numpy()})
            if side == "BID":
                df.insert(0, "Gmt time", tr.index.strftime("%d.%m.%Y %H:%M:%S.000"))
            else:
                lz = tr.index.tz_localize("UTC").tz_convert("Europe/Zurich")
                df.insert(0, "Local time", [t.strftime("%d.%m.%Y %H:%M:%S.000 GMT%z") for t in lz])
            df.to_csv(cdir / f"USA500.IDXUSD_Candlestick_1_M_{side}_19.02.2023-01.12.2023.csv", index=False)
        build(["USA500IDXUSD"], 2023, 2023, raw_dir=tmp / "rawcsv", clean_dir=tmp / "clean_csv", report_path=None, **kw)
        mc = pd.concat(pd.read_parquet(p) for p in sorted((tmp / "clean_csv" / "duka_1m").glob("*.parquet")))
        jc = m1[["bid_c", "ask_c"]].join(mc[["bid_c", "ask_c"]], rsuffix="_csv", how="outer")
        dmax = float(np.nanmax(np.abs(jc[["bid_c", "ask_c"]].to_numpy() - jc[["bid_c_csv", "ask_c_csv"]].to_numpy())))
        check("CSV import (GMT and local+offset) identical to the bi5 path", len(mc) == len(m1) and dmax < 1e-9,
              f"rows {len(mc)} vs {len(m1)}, max diff {dmax:.2e}")
        # BID-only legacy layout (YYYYMMDD.bi5), used only with use_legacy=True
        leg = tmp / "legacy" / "USA500IDXUSD"
        leg.mkdir(parents=True)
        for p in (syn["raw"] / "bi5" / "USA500IDXUSD").glob("*/*_BID.bi5"):
            shutil.copy(p, leg / (p.name[:8] + ".bi5"))
        LEGACY_DIRS = (tmp / "legacy",)
        r_off = build(["USA500IDXUSD"], 2023, 2023, raw_dir=tmp / "none", clean_dir=tmp / "c_leg0", report_path=None, **kw)
        check("legacy caches ignored without the flag", r_off["instruments"]["USA500IDXUSD"]["status"] == "no local files")
        r_on = build(["USA500IDXUSD"], 2023, 2023, raw_dir=tmp / "none", clean_dir=tmp / "c_leg1", report_path=None,
                     use_legacy=True, **kw)
        pl = pd.read_parquet(tmp / "c_leg1" / "duka_5m.parquet")
        bb = r_on["instruments"]["USA500IDXUSD"]["basis"]["^GSPC"]["basis_bp_median"]
        check("BID-only input: mid NaN, bid kept, basis on bid = 2 bp - half spread", bool(pl.mid_c.isna().all()) and
              bool(pl.bid_c.notna().all()) and abs(bb - 1.5) < 0.3, round(bb, 3))
        LEGACY_DIRS = saved_legacy
        # negative test: a time base that ignores DST (fixed UTC-5) must be flagged at both switches
        wall = tr.index.tz_localize("UTC").tz_convert(ET).tz_localize(None)
        bad = tr.copy()
        bad.index = wall + pd.Timedelta(hours=5)
        _write_bi5(bad[~bad.index.duplicated()], tmp / "raw_bad", "USA500IDXUSD")
        rb = build(["USA500IDXUSD"], 2023, 2023, raw_dir=tmp / "raw_bad", clean_dir=tmp / "c_bad", report_path=None, **kw)
        dcb = rb["instruments"]["USA500IDXUSD"]["dst_check"]
        check("DST error (time base ignores DST) is flagged at both switches", dcb["n_flagged"] == 2,
              [(t["date"], t["extreme_hour_before"], t["extreme_hour_after"]) for t in dcb["transitions"]])
        # FX-like instrument (every minute quoted, spread peak 17:00 ET): spread-profile DST test, price-range scale
        rng = np.random.default_rng(3)
        lfx = pd.date_range("2023-02-19", "2023-04-14 23:59", freq="1min", tz=ET).append(
            pd.date_range("2023-10-22", "2023-12-01 23:59", freq="1min", tz=ET))
        lfx = lfx[lfx.weekday != 5]
        mid = 108.0 * np.exp(np.cumsum(rng.normal(0, 5e-5, len(lfx))))     # 1.08 EURUSD written as 3-decimal ints *100
        fx = pd.DataFrame({"mid": mid, "spr": np.where(lfx.hour == 17, 8e-4, 1e-4) * mid,
                           "vol": rng.uniform(1, 3, len(lfx))}, index=lfx.tz_convert("UTC").tz_localize(None))
        _write_bi5(fx, tmp / "raw_fx", "EURUSD")
        fxb = fx.copy()
        fxb.index = lfx.tz_localize(None) + pd.Timedelta(hours=5)
        _write_bi5(fxb[~fxb.index.duplicated()], tmp / "raw_fxbad", "EURUSD")
        rf = build(["EURUSD"], 2023, 2023, raw_dir=tmp / "raw_fx", clean_dir=tmp / "c_fx", report_path=None, **kw)
        rfb = build(["EURUSD"], 2023, 2023, raw_dir=tmp / "raw_fxbad", clean_dir=tmp / "c_fxb", report_path=None, **kw)
        x, xb = rf["instruments"]["EURUSD"], rfb["instruments"]["EURUSD"]
        check("FX: price-range rule picks 5 decimals", x["scale"]["decimals"] == 5 and abs(x["scale"]["median_price"] - 1.08)
              < 0.1, round(x["scale"]["median_price"], 4))
        check("FX: spread-profile DST test clean on correct data, flags the DST error",
              x["dst_check"]["n_flagged"] == 0 and xb["dst_check"]["n_flagged"] == 2,
              (x["dst_check"]["n_flagged"], xb["dst_check"]["n_flagged"]))
        # public copy (public_report): keys and values scrubbed, tuples recursed, absolute paths under any root, with
        # drive letters or spaces (project root and home folder first), NaN / inf -> null, event lists -> counts.
        # The machine paths below are made up (no real folder); they are built from their parts.
        def ap(*parts, root="/", sep="/"):
            return root + sep.join(parts)
        fake_home = ap("Users", "some user")                      # a home folder with a space
        _HOME_FORMS = saved_home + (fake_home,)                   # restored below
        probe = {
            str(ROOT / "data" / "clean" / "x.parquet"): 1, ap("opt", "vendor", "feeds", "a.csv"): 2,
            ("a", ap("srv", "t", "u.txt")): 3, float("nan"): 4,
            "nested": ({"top": [[1, 2]], "price_jump_ratio": 9.9, "ok": float("nan"), "raw_dir": ap("mnt", "x", "raw")},
                       (np.float32("nan"), float("inf"), -float("inf"), np.float64(1.5))),
            "paths": [ap("Volumes", "My Drive", "sub dir", "file name.json"),
                      ap("Users", "some user", "data", "q.csv", root="C:\\", sep="\\"),
                      ap("Users", "some user", "data", "q2.csv", root="C:/"), "file://" + ap("data", "share", "z.bin"),
                      "see " + fake_home + ".", fake_home + "/notes", str(ROOT / "results" / "D5_data.json"),
                      "in " + str(ROOT), ap("fileserver", "teamshare", "run 1", "u1.csv", root="//"),
                      ap("fileserver", "teamshare", "u2.csv", root="\\\\", sep="\\"),
                      "file://" + ap("fileserver", "teamshare", "u3.csv", root=""),
                      "on " + ap("fileserver", root="//")],
            "kept": ["https://www.dukascopy.com/robots.txt", "data/raw/dukascopy/csv/", "./x", "~/.pgpass",
                     "the body went to /dev/null", "bid/ask 17:00/18:00 ET", "3 / 4", "<INST>/<YYYY>",
                     "data/cache_N2*/duka_raw", "/funds/", "x = 7//2"],
            "overnight_abs_log_gt_0.5": [["2023-01-03", 0.7]] * 20, "overnight_abs_log_gt_0.5_count": 25,
            "split": {"overnight_abs_log_gt_0.5": (["2023-01-04", 0.6], ["2023-01-05", -0.9])}}
        try:
            pub = public_report(probe)
            txt, strict = json.dumps(pub, allow_nan=False), True
        except (ValueError, TypeError):
            pub, txt, strict = {}, "", False
        _HOME_FORMS = saved_home
        keys = list(pub)[:4]
        check("public copy: dict keys scrubbed (project key made relative, outside and tuple keys cut to a name)",
              strict and keys == ["data/clean/x.parquet", "<outside project>/a.csv", "('a', '<outside project>/u.txt')",
                                  "null"], keys)
        nest = pub.get("nested")
        check("public copy: tuples recursed (event keys dropped inside, NaN / inf -> null, strict JSON dump passes)",
              strict and nest == [{"ok": None, "raw_dir": "<outside project>/raw"}, [None, None, None, 1.5]], nest)
        want = ["<outside project>/file name.json", "<outside project>/q.csv", "<outside project>/q2.csv",
                "<outside project>/z.bin", "see ~.", "<outside project>/notes", "results/D5_data.json",
                "in <project root>", "<outside project>/u1.csv", "<outside project>/u2.csv", "<outside project>/u3.csv",
                "on <outside project>"]
        check("public copy: absolute paths under any root, with a drive letter, UNC or with spaces replaced (project "
              "root and home folder first)", pub.get("paths") == want and str(ROOT) not in txt and not re.search(
                  r"some user|My Drive|sub dir|Users|Volumes|/opt|/srv|/mnt|/data/|fileserver|teamshare", txt),
              pub.get("paths"))
        check("public copy: URLs, relative paths, placeholders, /dev/null and one-folder paths kept; scrub idempotent",
              pub.get("kept") == probe["kept"] and public_report(pub) == pub)
        check("public copy: event lists become counts; an explicit full count wins over the list length",
              pub.get("overnight_abs_log_gt_0.5_count") == 25 and "overnight_abs_log_gt_0.5" not in pub
              and pub.get("split") == {"overnight_abs_log_gt_0.5_count": 2},
              (pub.get("overnight_abs_log_gt_0.5_count"), pub.get("split")))
        # split check: the overnight-move count is taken before the event list is cut to 20
        sd = pd.bdate_range("2023-01-02", periods=60)
        o931 = np.where((np.arange(60) >= 1) & (np.arange(60) <= 25), 250.0, 100.0)   # 25 jumps of log(2.5)
        sc = split_check(pd.DataFrame({_mins("16:00"): 100.0, _mins("09:31"): o931}, index=sd), {"splits": {}})
        sc_pub = public_report({"split_check": sc})["split_check"]
        check("split check: overnight-move count not capped at 20 (25 moves; list keeps 20; public count 25)",
              sc.get("overnight_abs_log_gt_0.5_count") == 25 and len(sc.get("overnight_abs_log_gt_0.5", [])) == 20
              and sc_pub.get("overnight_abs_log_gt_0.5_count") == 25 and "overnight_abs_log_gt_0.5" not in sc_pub,
              (sc.get("overnight_abs_log_gt_0.5_count"), len(sc.get("overnight_abs_log_gt_0.5", [])),
               sc_pub.get("overnight_abs_log_gt_0.5_count")))
        # download gate: disabled whatever the arguments (CLI and in-process); no request is ever sent
        import subprocess
        pr = subprocess.run([sys.executable, str(Path(__file__).resolve()), "download", "--inst", "USA500IDXUSD",
                             "--start", "2024-01-02", "--end", "2024-01-03", "--raw-dir", str(tmp / "gate")],
                            capture_output=True, text=True)
        try:
            download(["USA500IDXUSD"], "2024-01-02", "2024-01-03", "any consent string", raw_dir=tmp / "gate2")
            blocked = False
        except DataTermsBlocked:
            blocked = True
        try:
            check_fetch_allowed(URL.format(inst="USA500IDXUSD", y=2024, m0=0, d=2, side="BID"))
            refused = False
        except DataTermsBlocked:
            refused = True
        check("download disabled: CLI exits 2 with the data-terms message, download() raises DataTermsBlocked even "
              "with a consent string, check_fetch_allowed() refuses datafeed URLs; nothing written",
              pr.returncode == 2 and "Blocked call" in pr.stderr and blocked and refused
              and not (tmp / "gate").exists() and not (tmp / "gate2").exists(), (pr.returncode, blocked, refused))
    finally:
        INSTRUMENTS["NVDAUSUSD"].clear()
        INSTRUMENTS["NVDAUSUSD"].update(saved)
        LEGACY_DIRS, _HOME_FORMS = saved_legacy, saved_home
        shutil.rmtree(tmp, ignore_errors=True)
    ok = bool(results) and all(c["pass"] for c in results)
    if verbose:
        print("SELFTEST", "OK" if ok else "FAILED", f"({sum(c['pass'] for c in results)}/{len(results)})")
    return (0 if ok else 1), results


# ----------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    for name in ("status", "report", "build", "download", "update", "selftest"):
        p = sub.add_parser(name)
        if name in ("build", "download", "update"):
            p.add_argument("--inst", nargs="+", default=None, help="instrument codes (default: the default set)")
            p.add_argument("--raw-dir", default=str(RAW_DIR))
        if name in ("build", "update"):
            p.add_argument("--clean-dir", default=str(CLEAN_DIR))
            p.add_argument("--use-legacy-caches", action="store_true",
                           help="disabled: reading the round-3 caches is refused (fetched without Dukascopy's consent)")
            p.add_argument("--force", action="store_true")
            p.add_argument("--csv-tz", default=None, help="time zone of CSV exports without GMT/UTC marker")
            p.add_argument("--report", default=None,
                           help="full build report (default data/private_results/D5_data.json); never under "
                                "results/ or report/: the `report` command writes the public copy")
        if name == "build":
            p.add_argument("--start", type=int, default=PROJECT_START, help="first ET year")
            p.add_argument("--end", type=int, default=None, help="last ET year")
            p.add_argument("--ref-close", default=None,
                           help="licensed daily close parquet (columns = reference tickers) for the 16:00 basis "
                                "check; without it the check is skipped. The frozen Yahoo panels are refused.")
        if name in ("download", "update"):     # both disabled: they raise DataTermsBlocked before any request
            p.add_argument("--rate", type=float, default=DEFAULT_RATE, help=f"requests/s (cap {MAX_RATE})")
            # accepted only so that old command lines get the refusal message instead of a usage error; opens nothing
            p.add_argument("--written-consent", default=None, help=argparse.SUPPRESS)
        if name == "download":
            p.add_argument("--start", default=f"{PROJECT_START}-01-01")
            p.add_argument("--end", default=str(dt.date.today()))
            p.add_argument("--sides", nargs="+", default=list(SIDES))
    a = ap.parse_args(argv)
    cmd = a.cmd or "status"
    if getattr(a, "use_legacy_caches", False):
        _refuse_round3_legacy("--use-legacy-caches in src/fetch_dukascopy.py")
    if cmd == "status":
        print(f"Dukascopy terms ({TERMS_URL}, checked {TERMS_CHECKED}): automated access needs prior express written "
              "consent; none is on file -> download and update are disabled (DataTermsBlocked before any request); "
              "build works on local files.")
        print(json.dumps({"local_raw": local_inventory(), "legacy_caches_round3": legacy_inventory()}, indent=1))
        return 0
    if cmd == "report":
        rc, st = selftest(verbose=False)
        full_p, pub_p = write_reports(static_report(st))
        print("wrote", _disp(full_p), "(full, private) and", _disp(pub_p), "(public copy, no price levels)")
        return 0
    if cmd == "selftest":
        return selftest()[0]
    if cmd in ("build", "update"):
        a.report = a.report or str(private_path(REPORT_NAME))
        if is_public_path(a.report):
            print(f"REFUSED: --report {_disp(a.report)} is under results/ or report/. The build report holds price "
                  "levels of the source and goes to data/private_results/D5_data.json; the `report` command writes "
                  "the public copy. Nothing was built.", file=sys.stderr)
            return 2
    insts = a.inst or DEFAULT_INSTS
    bad = [i for i in insts if i not in INSTRUMENTS]
    if bad:
        ap.error(f"unknown instrument(s) {bad}; known: {sorted(INSTRUMENTS)}")
    if cmd == "download":
        try:
            dukascopy_blocked("src/fetch_dukascopy.py download")     # unconditional: no flag opens the download
            download(insts, a.start, a.end, None, a.rate, tuple(a.sides), Path(a.raw_dir))
        except DataTermsBlocked as err:
            print(refusal_message(err), file=sys.stderr)
            return 2
        return 0
    if cmd == "update":
        try:
            dukascopy_blocked("src/fetch_dukascopy.py update")       # unconditional: no flag opens the update
            for inst in insts:
                last = last_on_disk(Path(a.raw_dir), inst)
                s = (last - dt.timedelta(days=3)) if last else dt.date(PROJECT_START, 1, 1)
                download([inst], s, dt.date.today(), None, a.rate, SIDES, Path(a.raw_dir))
        except DataTermsBlocked as err:
            print(refusal_message(err), file=sys.stderr)
            return 2
        build(insts, PROJECT_START, None, Path(a.raw_dir), Path(a.clean_dir), Path(a.report), a.use_legacy_caches,
              a.force, a.csv_tz)
        return 0
    if cmd == "build":
        res = build(insts, a.start, a.end, Path(a.raw_dir), Path(a.clean_dir), Path(a.report), a.use_legacy_caches,
                    a.force, a.csv_tz, ref_path=a.ref_close)
        print(json.dumps({k: v.get("status") for k, v in res["instruments"].items()}, indent=1))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
