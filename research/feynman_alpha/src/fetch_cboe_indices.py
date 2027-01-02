"""Cboe index histories (VIX term structure, VVIX, SKEW, VXN/RVX/VXD, OVX/GVZ, implied correlation, dispersion, ETF and
single-stock VIXes, option-selling benchmarks) -> data/clean/cboe_indices_d.parquet (+ OHLC panel, meta, flags).

    python3 src/fetch_cboe_indices.py                      # update every symbol (conditional GET), rebuild panels
    python3 src/fetch_cboe_indices.py --symbols VIX VIX1D  # update a subset (panels are always rebuilt from all raw)
    python3 src/fetch_cboe_indices.py --build-only         # no network
    python3 src/fetch_cboe_indices.py --start 2006-01-01 --end 2026-12-31   # restrict the date range of the panels

Source: https://cdn-api.cboe.com/api/global/us_indices/daily_prices/<SYMBOL>_History.csv (the links on
https://www.cboe.com/tradable_products/vix/vix_historical_data/; the old host cdn.cboe.com/api/... now 307-redirects
here). Each file is the full daily history; re-running replaces it (ETag / If-Modified-Since, 304 when unchanged).

Terms (https://www.cboe.com/terms/, "Terms and Conditions for Use of Cboe Websites", section 2): "You may view, print
and download one copy of the Materials for your personal non-commercial use [...] You may not otherwise copy,
reproduce, alter, store [...], publish, rent, sublicense, distribute, or otherwise use in whole or in part [...] the
Materials without Cboe's prior written consent". robots.txt (https://www.cboe.com/robots.txt) disallows only /book/ and
/*market_statistics/volume_reports/. => one private copy for personal, non-commercial research; never redistribute
data/raw/cboe_indices or the clean panels (data/ is not committed). Cboe also states the Materials "are not intended
for trading purposes".

Outputs (index = session date, tz-naive calendar date of the U.S. session, America/New_York):
  data/clean/cboe_indices_d.parquet       date x symbol, daily CLOSE, research-cleaned (see flags)
  data/clean/cboe_indices_ohlc_d.parquet  columns MultiIndex (field in OPEN/HIGH/LOW/CLOSE, symbol), AS PUBLISHED
                                          except: weekend rows dropped, non-positive values -> NaN, and OPEN/HIGH/LOW
                                          -> NaN where the row is close-only (O=H=L=C) or internally inconsistent
  data/clean/cboe_indices_meta.csv        symbol, group, description, option class, close time, first/last date,
                                          close-only (O=H=L=C) period, launch / back-fill notes
  data/clean/cboe_indices_flags.csv       every value changed in cboe_indices_d vs the as-published close, with reason

Research cleaning of cboe_indices_d (each change is listed in cboe_indices_flags.csv):
  * spike-and-revert prints: |log change| > 0.4 into day t, > 0.3 back out on t+1, opposite sign, while a peer index
    (VIX; COR3M for the correlation family; COR1M for COR3M; VXN for VIX) moved < 0.15 in log on t -> NaN. This rule
    uses day t+1, so it is NOT real-time: for strict real-time replication use the as-published CLOSE in the OHLC file.
    VIX1D, SKEW and the strategy indices are not filtered (VIX1D legitimately jumps around events).
  * stale runs: 4 or more identical consecutive closes -> repeats set to NaN (index stopped updating).
  * non-positive values -> NaN.

Timing (what a trader knew when): CLOSE(t) is the last index value of the regular session of t. Indices computed from
SPX / NDX / RUT / DJX / VIX options end their calculation at 16:15 ET (those options trade to 16:15 ET); ETF and
single-stock option indices use option markets that close at 16:00-16:15 ET. The history CSVs for t are posted after
the close (Last-Modified seen on 2026-12-31: 22:31 UTC = 17:31 ET for most files, 02:11-02:31 UTC = 21:11-21:31 ET for
VIX, SKEW, DSPX, VIXEQ). So CLOSE(t) is not known at the 16:00 ET equity close of t: use CLOSE(t-1) for anything traded
during or at the close of t; CLOSE(t) is usable from the open of t+1. OPEN/HIGH/LOW are regular-session values where
present. Values before an index's launch date are Cboe back-calculations from historical option prices (no future
data in a value, but the index design itself post-dates the back-fill; many back-filled years are close-only).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import io
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dateutil.relativedelta import MO
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMemorialDay,
                                    USPresidentsDay, USThanksgivingDay, nearest_workday, sunday_to_monday)
from pandas.tseries.offsets import DateOffset

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "cboe_indices"
CLEAN = ROOT / "data" / "clean"
BASE = "https://cdn-api.cboe.com/api/global/us_indices/daily_prices/{sym}_History.csv"
UA = "research-script/1.0"

# symbol: (group, description, option class, close time ET, launch / history note)
SYMBOLS = {
    "VIX": ("spx_vol_term", "30-day SPX implied volatility (Cboe Volatility Index)", "SPX", "16:15",
            "current method since 2003-09-22; history recomputed back to 1990"),
    "VIX9D": ("spx_vol_term", "9-day SPX implied volatility", "SPX", "16:15", "launched 2013 as VXST; history from 2011"),
    "VIX3M": ("spx_vol_term", "3-month SPX implied volatility (formerly VXV)", "SPX", "16:15", ""),
    "VIX6M": ("spx_vol_term", "6-month SPX implied volatility (formerly VXMT)", "SPX", "16:15", ""),
    "VIX1Y": ("spx_vol_term", "1-year SPX implied volatility", "SPX", "16:15", ""),
    "VIX1D": ("spx_vol_term", "1-day SPX implied volatility (same-day expiries)", "SPX", "16:15",
              "launched 2023-04-24; earlier rows are back-calculated"),
    "VVIX": ("vol_of_vol", "30-day implied volatility of VIX (from VIX options)", "VIX", "16:15",
             "launched 2012; earlier rows back-calculated"),
    "SKEW": ("spx_tail", "SPX 30-day risk-neutral skewness index, 100 - 10*skewness", "SPX", "16:15",
             "launched 2011; history back-calculated to 1990"),
    "VXN": ("index_vol", "30-day Nasdaq-100 implied volatility", "NDX", "16:15", ""),
    "RVX": ("index_vol", "30-day Russell 2000 implied volatility", "RUT", "16:15", ""),
    "VXD": ("index_vol", "30-day DJIA implied volatility", "DJX", "16:15", ""),
    "OVX": ("etf_vol", "30-day crude-oil ETF (USO) implied volatility", "USO", "16:00-16:15", ""),
    "GVZ": ("etf_vol", "30-day gold ETF (GLD) implied volatility", "GLD", "16:00-16:15", ""),
    "COR1M": ("implied_corr", "S&P 500 1-month implied correlation (50-delta vols of SPX and top-50 members)",
              "SPX + members", "16:15", "COR3M launched 2021-07, rest of family 2022-07; back-calculated to 2006"),
    "COR3M": ("implied_corr", "S&P 500 3-month implied correlation", "SPX + members", "16:15", "launched 2021-07"),
    "COR6M": ("implied_corr", "S&P 500 6-month implied correlation", "SPX + members", "16:15", "launched 2022-07"),
    "COR9M": ("implied_corr", "S&P 500 9-month implied correlation", "SPX + members", "16:15", "launched 2022-07"),
    "COR1Y": ("implied_corr", "S&P 500 1-year implied correlation", "SPX + members", "16:15", "launched 2022-07"),
    "COR10D": ("implied_corr_skew", "S&P 500 implied correlation from 3-month 10-delta vols (delta-skew index)",
               "SPX + members", "16:15", "launched 2022-07"),
    "COR30D": ("implied_corr_skew", "S&P 500 implied correlation from 3-month 30-delta vols", "SPX + members", "16:15",
               "launched 2022-07"),
    "COR90D": ("implied_corr_skew", "S&P 500 implied correlation from 3-month 90-delta vols", "SPX + members", "16:15",
               "launched 2022-07"),
    "DSPX": ("dispersion", "Cboe S&P 500 Dispersion Index (30-day expected dispersion of members)", "SPX + members",
             "16:15", "launched 2023-09-27; 2014-06-19..2023-09-26 is back-tested hypothetical data"),
    "VIXEQ": ("dispersion", "Cboe S&P 500 Constituent Volatility Index (cap-weighted 30-day member implied vol)",
              "members", "16:15", "launch announced for 2024-11-04; earlier rows back-calculated"),
    "VXTLT": ("etf_vol", "30-day TLT implied volatility", "TLT", "16:00-16:15", ""),
    "VXEEM": ("etf_vol", "30-day EEM implied volatility", "EEM", "16:00-16:15", ""),
    "VXEFA": ("etf_vol", "30-day EFA implied volatility", "EFA", "16:00-16:15", ""),
    "VXEWZ": ("etf_vol", "30-day EWZ implied volatility", "EWZ", "16:00-16:15", ""),
    "VXFXI": ("etf_vol", "30-day FXI implied volatility", "FXI", "16:00-16:15", ""),
    "VXGDX": ("etf_vol", "30-day GDX implied volatility", "GDX", "16:00-16:15", ""),
    "VXSLV": ("etf_vol", "30-day SLV implied volatility", "SLV", "16:00-16:15", ""),
    "VXAPL": ("stock_vol", "30-day AAPL implied volatility", "AAPL", "16:00", ""),
    "VXAZN": ("stock_vol", "30-day AMZN implied volatility", "AMZN", "16:00", ""),
    "VXGOG": ("stock_vol", "30-day GOOG implied volatility", "GOOG", "16:00", ""),
    "VXGS": ("stock_vol", "30-day GS implied volatility", "GS", "16:00", ""),
    "VXIBM": ("stock_vol", "30-day IBM implied volatility", "IBM", "16:00", ""),
    "PUT": ("option_strategy", "Cboe S&P 500 PutWrite Index (monthly ATM SPX puts sold, T-bill collateral)", "SPX",
            "16:00-16:15", "total-return strategy benchmark"),
    "BXM": ("option_strategy", "Cboe S&P 500 BuyWrite Index (S&P 500 + monthly ATM calls sold)", "SPX", "16:00-16:15",
            "total-return strategy benchmark"),
    "VXTH": ("option_strategy", "Cboe VIX Tail Hedge Index (S&P 500 + VIX calls)", "SPX, VIX", "16:00-16:15",
             "total-return strategy benchmark"),
}
PEER = {s: "VIX" for s in SYMBOLS}
PEER.update({s: "COR3M" for s in ("COR1M", "COR6M", "COR9M", "COR1Y", "COR10D", "COR30D", "COR90D")})
PEER.update({"COR3M": "COR1M", "VIX": "VXN"})
NO_SPIKE_FILTER = {"VIX1D", "SKEW", "PUT", "BXM", "VXTH"}
SPIKE_IN, SPIKE_OUT, PEER_MAX = 0.4, 0.3, 0.15
STALE_RUN = 4


# ----------------------------------------------------------------------------- NYSE session calendar
# Rules-based (holiday rules plus SPECIAL_CLOSURES). Not checked against another source since 2027-01-02
# (results/D2_data.json, checks.dropped_checks).
SPECIAL_CLOSURES = ["1994-04-27", "2001-09-11", "2001-09-12", "2001-09-13", "2001-09-14", "2004-06-11",
                    "2007-01-02", "2012-10-29", "2012-10-30", "2018-12-05", "2025-01-09"]


class NYSEHolidays(AbstractHolidayCalendar):
    rules = [
        Holiday("NewYear", month=1, day=1, observance=sunday_to_monday),  # no Friday closure for a Saturday Jan 1
        Holiday("MLK", month=1, day=1, offset=DateOffset(weekday=MO(3)), start_date="1998-01-01"),
        USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("July4", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


def nyse_sessions(start, end) -> pd.DatetimeIndex:
    """NYSE full or early-close session dates in [start, end] (update SPECIAL_CLOSURES for new unscheduled closures)."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    hol = NYSEHolidays().holidays(start=start - pd.Timedelta(days=7), end=end + pd.Timedelta(days=7))
    hol = hol.union(pd.DatetimeIndex(SPECIAL_CLOSURES))
    return pd.bdate_range(start, end).difference(hol)


# ----------------------------------------------------------------------------- polite HTTP
def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _data_terms():
    """src/data_terms.py (the data-terms guard), imported on first use. This module is also imported as
    src.fetch_cboe_indices with only the project root on sys.path, where a top-level import of data_terms
    would fail."""
    for name in ("data_terms", "src.data_terms"):
        m = sys.modules.get(name)
        if m is not None:
            return m
    try:
        import data_terms
    except ImportError:
        try:
            from src import data_terms
        except ImportError:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import data_terms
    return data_terms


class PoliteSession:
    """requests.Session with a minimum interval between requests, retries with exponential backoff (honours
    Retry-After on 429/503), and a JSONL request log. 403/404 are returned to the caller (treated as 'absent').
    Every request goes through data_terms.get_checked(): the URL and every redirect hop pass check_fetch_allowed()
    and the checked URL is the one sent. DataTermsBlocked is raised to the caller, not retried."""

    def __init__(self, log_path: Path, min_interval: float = 0.5, max_retries: int = 5, timeout: float = 60):
        self.s = requests.Session()
        self.s.headers["User-Agent"] = UA
        self.log_path, self.min_interval, self.max_retries, self.timeout = log_path, min_interval, max_retries, timeout
        self._last = 0.0

    def _log(self, url, r, t0, error=None):
        rec = {"t_utc": _now_utc(), "url": url, "status": None if r is None else r.status_code,
               "bytes": 0 if r is None else len(r.content), "elapsed_s": round(time.time() - t0, 3)}
        if r is not None:
            for h in ("ETag", "Last-Modified", "Retry-After"):
                if r.headers.get(h):
                    rec[h.lower()] = r.headers[h]
        if error:
            rec["error"] = error
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def get(self, url: str, headers: dict | None = None) -> requests.Response:
        for attempt in range(self.max_retries + 1):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            t0 = time.time()
            try:
                r = _data_terms().get_checked(self.s, url, headers=headers or {}, timeout=self.timeout)
            except requests.RequestException as e:
                self._log(url, None, t0, error=repr(e)[:300])
                if attempt == self.max_retries:
                    raise
                time.sleep(min(120, 2 ** (attempt + 1)) + random.random())
                continue
            self._log(url, r, t0)
            if r.status_code in (200, 304, 403, 404):
                return r
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                ra = r.headers.get("Retry-After", "")
                delay = float(ra) if ra.strip().isdigit() else min(300, 2 ** (attempt + 2)) + random.random()
                time.sleep(delay)
                continue
            r.raise_for_status()
            return r
        raise RuntimeError("unreachable")


def atomic_write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- parse
def parse_history(content: bytes, sym: str) -> pd.DataFrame:
    """Cboe history CSV -> DataFrame indexed by date with OPEN/HIGH/LOW/CLOSE (single-value files -> CLOSE only)."""
    df = pd.read_csv(io.BytesIO(content), dtype=str)
    df.columns = [c.strip().upper() for c in df.columns]
    if "DATE" not in df.columns:
        raise ValueError(f"{sym}: no DATE column in {list(df.columns)}")
    df["DATE"] = pd.to_datetime(df["DATE"].str.strip(), format="%m/%d/%Y", errors="coerce")
    df = df.dropna(subset=["DATE"]).set_index("DATE").sort_index()
    df.index.name = "date"
    if "CLOSE" not in df.columns:
        vals = [c for c in df.columns if c not in ("OPEN", "HIGH", "LOW")]
        if len(vals) != 1:
            raise ValueError(f"{sym}: cannot identify the value column in {list(df.columns)}")
        df = df.rename(columns={vals[0]: "CLOSE"})
    cols = [c for c in ("OPEN", "HIGH", "LOW", "CLOSE") if c in df.columns]
    return df[cols].apply(lambda s: pd.to_numeric(s.str.strip(), errors="coerce"))


# ----------------------------------------------------------------------------- fetch
def load_state() -> dict:
    p = RAW / "state.json"
    return json.loads(p.read_text()) if p.exists() else {}


def log_revisions(sym: str, old: pd.DataFrame, new: pd.DataFrame, old_tag: str, new_tag: str) -> int:
    common = old.index.intersection(new.index)
    common = common[~common.duplicated()]
    rows = []
    for c in [c for c in old.columns if c in new.columns]:
        a = old[c][~old.index.duplicated(keep="last")].reindex(common)
        b = new[c][~new.index.duplicated(keep="last")].reindex(common)
        diff = ~np.isclose(a.values, b.values, rtol=0, atol=1e-9, equal_nan=True)
        rows += [{"symbol": sym, "date": d.date().isoformat(), "field": c, "old": a[d], "new": b[d],
                  "old_version": old_tag, "new_version": new_tag} for d in common[diff]]
    rows += [{"symbol": sym, "date": d.date().isoformat(), "field": "<row removed>", "old": np.nan, "new": np.nan,
              "old_version": old_tag, "new_version": new_tag} for d in old.index.difference(new.index)]
    if rows:
        p = RAW / "revisions.csv"
        pd.DataFrame(rows).to_csv(p, mode="a", header=not p.exists(), index=False)
    return len(rows)


def fetch(symbols: list[str], refresh: bool = False) -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    st = load_state()
    sess = PoliteSession(RAW / "download_log.jsonl", min_interval=0.5)
    summary = {}
    for sym in symbols:
        url = BASE.format(sym=sym)
        path = RAW / f"{sym}_History.csv"
        s = st.get(sym, {})
        headers = {}
        if path.exists() and not refresh:
            if s.get("etag"):
                headers["If-None-Match"] = s["etag"]
            if s.get("last_modified"):
                headers["If-Modified-Since"] = s["last_modified"]
        r = sess.get(url, headers=headers)
        s["last_check_utc"] = _now_utc()
        if r.status_code == 304:
            summary[sym] = "304"
        elif r.status_code in (403, 404):
            summary[sym] = f"absent ({r.status_code})"
        else:
            content = r.content
            new = parse_history(content, sym)  # validate before overwriting
            sha = hashlib.sha256(content).hexdigest()
            tag = f"{_now_utc().replace(':', '').replace('-', '')}_{sha[:8]}"
            nrev = 0
            if path.exists() and sha != s.get("sha256"):
                old_bytes = path.read_bytes()
                nrev = log_revisions(sym, parse_history(old_bytes, sym), new, s.get("version_tag", "previous"), tag)
                if nrev:  # keep the superseded file only when already-published history changed
                    atomic_write(RAW / "versions" / f"{sym}_History_{s.get('version_tag', 'previous')}.csv", old_bytes)
            if sha != s.get("sha256"):
                atomic_write(path, content)
            s.update({"sha256": sha, "version_tag": tag if sha != s.get("sha256") else s.get("version_tag", tag),
                      "etag": r.headers.get("ETag"), "last_modified": r.headers.get("Last-Modified"),
                      "rows": int(len(new)), "first_date": str(new.index.min().date()),
                      "last_date": str(new.index.max().date())})
            summary[sym] = f"200 rows={len(new)} last={new.index.max().date()} revised_cells={nrev}"
        st[sym] = s
        atomic_write(RAW / "state.json", json.dumps(st, indent=1).encode())
        print(f"[cboe-idx] {sym:7s} {summary[sym]}")
    return summary


# ----------------------------------------------------------------------------- build
def clean_symbol(sym: str, df: pd.DataFrame):
    """Structural cleaning shared by both panels. Returns (ohlc_as_published, flags)."""
    flags = []
    d = df[~df.index.duplicated(keep="last")].copy()
    for t in df.index[df.index.duplicated(keep="last")]:
        flags.append((sym, t, "CLOSE", np.nan, np.nan, "duplicate date (kept last)"))
    wk = d.index.weekday >= 5
    for t in d.index[wk]:
        flags.append((sym, t, "ALL", d.loc[t, "CLOSE"], np.nan, "weekend date dropped"))
    d = d[~wk]
    if len(d):
        sess = nyse_sessions(d.index.min(), d.index.max())
        hol = ~d.index.isin(sess)
        for t in d.index[hol]:
            flags.append((sym, t, "ALL", d.loc[t, "CLOSE"], np.nan,
                          "not an NYSE session (U.S. market holiday / closure; value from Cboe global trading hours "
                          "or a stale row) dropped"))
        d = d[~hol]
    for c in d.columns:
        bad = d[c] <= 0
        for t in d.index[bad]:
            flags.append((sym, t, c, d.loc[t, c], np.nan, "non-positive value -> NaN"))
        d.loc[bad, c] = np.nan
    if {"OPEN", "HIGH", "LOW"}.issubset(d.columns):
        o, h, l, c = d["OPEN"], d["HIGH"], d["LOW"], d["CLOSE"]
        flat = (o == h) & (h == l) & (l == c)
        tol = 1e-9
        incons = ~flat & ((h < l - tol) | (c > h + tol) | (c < l - tol) | (o > h + tol) | (o < l - tol))
        for t in d.index[incons]:
            flags.append((sym, t, "OPEN/HIGH/LOW", np.nan, np.nan, "OHLC inconsistent (close outside range or "
                                                                   "open outside range) -> O/H/L NaN, close kept"))
        d.loc[flat | incons, ["OPEN", "HIGH", "LOW"]] = np.nan
    return d, flags


def research_filter(closes: pd.DataFrame, flags: list):
    """Spike-and-revert (peer-confirmed) and stale-run filters on the close panel; appends to flags.
    Changes are measured between a symbol's own consecutive observations (early histories have gaps); the peer's
    change is measured over the same pair of dates (peer forward-filled onto those dates)."""
    out = closes.copy()
    for sym in closes.columns:
        x = closes[sym]
        if sym not in NO_SPIKE_FILTER and PEER.get(sym) in closes.columns:
            xs = x.dropna()
            xs = xs[xs > 0]
            l1 = np.log(xs).diff()
            l2 = l1.shift(-1)
            peer = closes[PEER[sym]].where(closes[PEER[sym]] > 0).ffill().reindex(xs.index)
            p = np.log(peer).diff()
            m = ((l1.abs() > SPIKE_IN) & (l2.abs() > SPIKE_OUT) & (np.sign(l1) != np.sign(l2))
                 & (p.abs() < PEER_MAX)).fillna(False)
            for t in xs.index[m]:
                flags.append((sym, t, "CLOSE", xs[t], np.nan,
                              f"spike-and-revert vs peer {PEER[sym]} (uses t+1; not real-time)"))
            out.loc[xs.index[m], sym] = np.nan
        xs = x.dropna()
        same = xs.diff() == 0
        run_id = (~same).cumsum()
        run_len = same.groupby(run_id).transform("sum") + 1  # length of the run each value belongs to
        rep = same & (run_len >= STALE_RUN)
        for t in xs.index[rep]:
            flags.append((sym, t, "CLOSE", xs[t], np.nan, f"stale run of >= {STALE_RUN} identical closes -> repeats NaN"))
        out.loc[xs.index[rep], sym] = np.nan
    return out


def build(start: str | None = None, end: str | None = None):
    frames, flags, meta = {}, [], []
    for sym, (group, desc, opt, close_t, note) in SYMBOLS.items():
        p = RAW / f"{sym}_History.csv"
        if not p.exists():
            print(f"[cboe-idx] {sym}: no raw file, skipped")
            continue
        raw = parse_history(p.read_bytes(), sym)
        d, fl = clean_symbol(sym, raw)
        frames[sym] = d
        flags += fl
        flat_last = None
        if "OPEN" in raw.columns:
            r = raw[raw.index.weekday < 5]
            fl_rows = (r["OPEN"] == r["HIGH"]) & (r["HIGH"] == r["LOW"]) & (r["LOW"] == r["CLOSE"])
            flat_last = str(r.index[fl_rows].max().date()) if fl_rows.any() else None
        meta.append({"symbol": sym, "group": group, "description": desc, "option_class": opt,
                     "close_time_et": close_t, "launch_or_history_note": note,
                     "first_date": str(d.index.min().date()), "last_date": str(d.index.max().date()),
                     "n_obs": int(d["CLOSE"].notna().sum()), "has_ohlc": "OPEN" in d.columns,
                     "close_only_rows_until": flat_last, "source_url": BASE.format(sym=sym)})
    if not frames:
        raise SystemExit("no raw files: run without --build-only first")
    closes = pd.DataFrame({s: f["CLOSE"] for s, f in frames.items()}).sort_index()
    clean = research_filter(closes, flags)
    fields = {}
    for fld in ("OPEN", "HIGH", "LOW", "CLOSE"):
        fields[fld] = pd.DataFrame({s: f[fld] for s, f in frames.items() if fld in f.columns}).reindex(closes.index)
    ohlc = pd.concat(fields, axis=1, names=["field", "symbol"])
    if start or end:
        clean, ohlc = clean.loc[start:end], ohlc.loc[start:end]
    clean.index.name = ohlc.index.name = "date"
    notes = {"index": "session date t (tz-naive calendar date of the U.S. session, America/New_York)",
             "values": "index points (vol indices in annualised %, SKEW index points, COR in correlation points x100, "
                       "PUT/BXM/VXTH total-return index levels)",
             "timing": "CLOSE(t) = last value of the regular session of t (calculation ends 16:15 ET for SPX/NDX/RUT/"
                       "DJX/VIX-option indices); history files updated ~17:30-21:30 ET on t. Use CLOSE(t-1) for "
                       "decisions at or before the 16:00 ET close of t; CLOSE(t) from the open of t+1.",
             "cleaning": "see cboe_indices_flags.csv; spike filter uses t+1 (not real-time); as-published values are "
                         "in cboe_indices_ohlc_d.parquet",
             "terms": "Cboe website terms: one copy for personal non-commercial use; do not redistribute"}
    clean.attrs["notes"] = json.dumps(notes)
    ohlc.attrs["notes"] = json.dumps({**notes, "cleaning": "as published except weekend rows dropped, non-positive "
                                      "-> NaN, O/H/L NaN on close-only or inconsistent rows"})
    CLEAN.mkdir(parents=True, exist_ok=True)
    clean.astype("float64").to_parquet(CLEAN / "cboe_indices_d.parquet")
    ohlc.astype("float64").to_parquet(CLEAN / "cboe_indices_ohlc_d.parquet")
    pd.DataFrame(meta).to_csv(CLEAN / "cboe_indices_meta.csv", index=False)
    fl = pd.DataFrame(flags, columns=["symbol", "date", "field", "value", "new_value", "reason"])
    fl["date"] = pd.to_datetime(fl["date"]).dt.date
    fl.sort_values(["symbol", "date"]).to_csv(CLEAN / "cboe_indices_flags.csv", index=False)
    print(f"[cboe-idx] wrote cboe_indices_d {clean.shape} {clean.index.min().date()}..{clean.index.max().date()}, "
          f"ohlc {ohlc.shape}, flags {len(fl)}")
    return clean, ohlc, fl


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--symbols", nargs="*", default=None, help="subset to download (default: all)")
    ap.add_argument("--build-only", action="store_true", help="no network")
    ap.add_argument("--refresh", action="store_true", help="unconditional GET (ignore ETag / Last-Modified)")
    ap.add_argument("--start", default=None, help="first date kept in the clean panels (YYYY-MM-DD)")
    ap.add_argument("--end", default=None, help="last date kept in the clean panels (YYYY-MM-DD)")
    a = ap.parse_args(argv)
    if not a.build_only:
        syms = a.symbols or list(SYMBOLS)
        unknown = [s for s in syms if s not in SYMBOLS]
        if unknown:
            raise SystemExit(f"unknown symbols {unknown}; add them to SYMBOLS first")
        fetch(syms, refresh=a.refresh)
    build(a.start, a.end)


if __name__ == "__main__":
    sys.exit(main())
