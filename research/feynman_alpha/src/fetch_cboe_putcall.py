"""Cboe put/call ratios, option volume and open interest by product -> data/clean/cboe_putcall_d.parquet.

    python3 src/fetch_cboe_putcall.py                          # archives (conditional GET) + daily files, resume/update
    python3 src/fetch_cboe_putcall.py --start 2024-01-01 --end 2024-03-31   # daily files for a date range only
    python3 src/fetch_cboe_putcall.py --build-only             # no network
    python3 src/fetch_cboe_putcall.py --recheck-missing        # re-request dates previously recorded as absent

Sources
  1. Historical CSVs linked from https://www.cboe.com/us/options/market_statistics/historical_data/ (static since
     2020-10-30, i.e. they stop on 2019-10-04):
       https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/<name>.csv
       pcratioarchive (2-decimal ratios only: total 1995-09-27..2003-12-31; index and equity only for Oct-Dec 2003,
       so the total ratio is the only pre-2003-10-17 series), totalpcarchive / equitypcarchive / indexpcarchive
       (2003-10-17..2012-06-07), totalpc / equitypc / indexpc / etppc (2006-11-01..2019-10-04),
       spxpc (2010-07-06..2019-10-04), vixpc (2006-02-24..2019-10-04).
  2. Daily market statistics, one JSON per session from 2019-10-07 (the "minDate" of
     https://www.cboe.com/markets/us/options/market-statistics/daily/, which loads the same data):
       https://cdn.cboe.com/data/us/options/market_statistics/daily/<YYYY-MM-DD>_daily_options
     Contains put/call ratios and call / put / total VOLUME and OPEN INTEREST for: all products, index options,
     exchange-traded products, equity options, VIX, SPX+SPXW(+SPXO) and smaller index classes.
  All figures are for the Cboe Options Exchange (C1) only ("EXCHANGE: Cboe" in the CSV headers), not for all U.S.
  options exchanges. The JSON totals are consistent in level with the CSV totals at the 2019-10-04/07 splice.

Terms: Cboe website terms (https://www.cboe.com/terms/, section 2): one copy for "personal non-commercial use"; no
redistribution without consent. The CSV files state: "Volume and Put/Call Ratio data is compiled for the convenience
of site visitors and is furnished without responsibility for accuracy and is accepted by the site visitor on the
condition that transmission or omissions shall not be made the basis for any claim, demand or cause for action."
robots.txt (https://www.cboe.com/robots.txt) disallows only /book/ and /*market_statistics/volume_reports/ (not used).

Clean panel: data/clean/cboe_putcall_d.parquet, index = session date (tz-naive, America/New_York), columns
  {p}_pc                      put/call volume ratio, p in total, index, index_etp, equity, etp, vix, spx (computed
                              from volumes when they exist, otherwise the published 2-decimal ratio)
                              Scope: in the 1995-2012 archive files "index" includes options on exchange-traded
                              products (total = index + equity there); from 2006-11-01 ETP options are separate
                              (total = index + etp + equity). Hence "index" and "etp" start 2006-11-01 and
                              "index_etp" (= index + etp) is the consistent long index series from 1995.
  {p}_call_vol, {p}_put_vol, {p}_total_vol      contracts traded on session t (Cboe Options Exchange)
  {p}_call_oi, {p}_put_oi, {p}_total_oi         open interest (daily JSON only, 2019-10-07 onward)
  total (JSON era) = index + etp + equity; Cboe's "SUM OF ALL PRODUCTS" also counts KPI binary options from
  2026-11-11, which are excluded to keep the series consistent.
  xsp_pc (mini-SPX, ratio only, from 2026-10-26); source_<product>: which file each row uses;
  spx_label: product composition of the SPX line ("SPX + SPXW" in 2019-2025; "SPX + SPXW + SPXO" later;
  the 2010-2019 CSV says "SPX").
Timing: volumes / ratios for session t are final after the 16:15 ET option close; the daily JSON for t is written in
the evening of t (Last-Modified 21:24-21:28 ET on 2026-12-30/31; older files were regenerated in Aug 2024, so their
Last-Modified says nothing). Use values of t from the open of t+1. The open interest in the JSON for t is the open
interest as of the close of t-1 (start of day t): tested in results/D2_data.json (monthly and weekly expiration
drops appear in the next session's row; on clean Tue-Thu rows dOI(t) follows the volume of t-1, not of t).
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
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "cboe_putcall"
CLEAN = ROOT / "data" / "clean"
UA = "research-script/1.0"
ET = ZoneInfo("America/New_York")
ARCHIVE_URL = "https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/{name}.csv"
ARCHIVES = ["pcratioarchive", "totalpcarchive", "equitypcarchive", "indexpcarchive", "totalpc", "equitypc", "indexpc",
            "etppc", "spxpc", "vixpc"]
DAILY_URL = "https://cdn.cboe.com/data/us/options/market_statistics/daily/{d}_daily_options"
DAILY_START = date(2019, 10, 7)
RECENT_REVALIDATE = 5      # re-validate the newest saved daily files (conditional GET) on every run
ABSENT_RECHECK_DAYS = 10   # absent dates younger than this are re-requested on later runs

# JSON section name -> product key (names vary over time; unknown sections are kept in raw only)
SECTION = {"SUM OF ALL PRODUCTS": "total", "INDEX OPTIONS": "index", "EXCHANGE TRADED PRODUCTS": "etp",
           "EQUITY OPTIONS": "equity", "CBOE VOLATILITY INDEX (VIX)": "vix", "XSP": "xsp"}
CORE = ["total", "index", "equity", "etp", "vix", "spx", "xsp"]


# ----------------------------------------------------------------------------- polite HTTP
def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _data_terms():
    """src/data_terms.py (the data-terms guard), imported on first use. This module is also imported as
    src.fetch_cboe_putcall with only the project root on sys.path, where a top-level import of data_terms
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


def load_json(p: Path, default):
    return json.loads(p.read_text()) if p.exists() else default


# ----------------------------------------------------------------------------- fetch
def fetch_archives(sess: PoliteSession, refresh: bool = False):
    st = load_json(RAW / "archive_state.json", {})
    for name in ARCHIVES:
        path = RAW / "archive" / f"{name}.csv"
        s = st.get(name, {})
        headers = {}
        if path.exists() and not refresh:
            if s.get("etag"):
                headers["If-None-Match"] = s["etag"]
            if s.get("last_modified"):
                headers["If-Modified-Since"] = s["last_modified"]
        r = sess.get(ARCHIVE_URL.format(name=name), headers=headers)
        if r.status_code == 200:
            sha = hashlib.sha256(r.content).hexdigest()
            if path.exists() and sha != s.get("sha256"):  # keep the superseded copy
                atomic_write(RAW / "archive" / "versions" / f"{name}_{s.get('sha256', 'old')[:8]}.csv", path.read_bytes())
            atomic_write(path, r.content)
            s.update({"sha256": sha, "etag": r.headers.get("ETag"), "last_modified": r.headers.get("Last-Modified"),
                      "bytes": len(r.content), "fetched_utc": _now_utc()})
        s["last_status"] = r.status_code
        st[name] = s
        print(f"[cboe-pc] archive {name:16s} HTTP {r.status_code}")
    atomic_write(RAW / "archive_state.json", json.dumps(st, indent=1).encode())


def daily_path(d: date) -> Path:
    return RAW / "daily" / f"{d.year}" / f"{d.isoformat()}.json"


def default_end() -> date:
    """Last session whose daily file should be final: today after 23:00 ET, otherwise yesterday."""
    now = datetime.now(ET)
    return now.date() if now.hour >= 23 else now.date() - timedelta(days=1)


def fetch_daily(sess: PoliteSession, start: date, end: date, recheck_missing: bool = False):
    man_p = RAW / "daily_manifest.json"
    man = load_json(man_p, {})  # date -> {status, etag, last_modified, sha256, fetched_utc}
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    days = [d for d in days if d.weekday() < 5]
    saved = sorted(d for d in days if daily_path(d).exists())
    revalidate = set(saved[-RECENT_REVALIDATE:]) if saved else set()
    today = datetime.now(ET).date()
    todo = []
    for d in days:
        k = d.isoformat()
        if daily_path(d).exists():
            if d in revalidate:
                todo.append(d)
            continue
        m = man.get(k)
        if m and m.get("status") == "absent" and not recheck_missing and (today - d).days > ABSENT_RECHECK_DAYS:
            continue
        todo.append(d)
    print(f"[cboe-pc] daily: {len(days)} weekdays {start}..{end}, {len(saved)} on disk, {len(todo)} to request")
    n_new = n_abs = n_304 = 0
    for i, d in enumerate(todo):
        k = d.isoformat()
        m = man.get(k, {})
        headers = {}
        if daily_path(d).exists() and m.get("etag"):
            headers["If-None-Match"] = m["etag"]
        r = sess.get(DAILY_URL.format(d=k), headers=headers)
        if r.status_code == 304:
            n_304 += 1
        elif r.status_code in (403, 404):
            man[k] = {"status": "absent", "http": r.status_code, "checked_utc": _now_utc()}
            n_abs += 1
        else:
            try:
                js = r.json()
            except ValueError:
                raise RuntimeError(f"{k}: response is not JSON")
            if "ratios" not in js:
                raise RuntimeError(f"{k}: unexpected JSON keys {list(js)[:5]}")
            sha = hashlib.sha256(r.content).hexdigest()
            if daily_path(d).exists() and sha != m.get("sha256"):  # revised file: keep the old one
                atomic_write(RAW / "daily" / "versions" / f"{k}_{m.get('sha256', 'old')[:8]}.json",
                             daily_path(d).read_bytes())
            atomic_write(daily_path(d), r.content)
            man[k] = {"status": "ok", "etag": r.headers.get("ETag"), "last_modified": r.headers.get("Last-Modified"),
                      "sha256": sha, "fetched_utc": _now_utc()}
            n_new += 1
        if (i + 1) % 50 == 0 or i + 1 == len(todo):
            atomic_write(man_p, json.dumps(man, indent=0, sort_keys=True).encode())
            print(f"[cboe-pc]   {i + 1}/{len(todo)} (new {n_new}, absent {n_abs}, 304 {n_304}) last {k}", flush=True)
    atomic_write(man_p, json.dumps(man, indent=0, sort_keys=True).encode())
    return {"new": n_new, "absent": n_abs, "not_modified": n_304}


# ----------------------------------------------------------------------------- parse
def _read_archive(name: str) -> pd.DataFrame:
    """Parse a Cboe put/call CSV: skip the disclaimer lines, find the header row, return numeric columns by date."""
    text = (RAW / "archive" / f"{name}.csv").read_bytes().decode("latin-1")
    lines = text.splitlines()
    hdr = next(i for i, l in enumerate(lines) if re.match(r"\s*(DATE|Date|Trade_date)\s*,", l))
    df = pd.read_csv(io.StringIO("\n".join(lines[hdr:])), dtype=str, skipinitialspace=True)
    df = df.loc[:, [c for c in df.columns if not c.startswith("Unnamed")]]
    dcol = df.columns[0]
    df[dcol] = pd.to_datetime(df[dcol].str.strip(), format="%m/%d/%Y", errors="coerce")
    df = df.dropna(subset=[dcol]).set_index(dcol).sort_index()
    df.index.name = "date"
    df.columns = [re.sub(r"\s+", " ", c.strip().lower()) for c in df.columns]
    return df.apply(lambda s: pd.to_numeric(s.str.replace(",", "").str.strip(), errors="coerce"))


def parse_archives() -> dict[str, pd.DataFrame]:
    """Return product -> DataFrame[call_vol, put_vol, total_vol, pc_reported, source]."""
    out = {}
    def std(df, call, put, total, pc, source):
        g = pd.DataFrame({"call_vol": df[call], "put_vol": df[put], "total_vol": df[total], "pc_reported": df[pc]})
        g["source"] = source
        return g[~g.index.duplicated(keep="last")]
    for prod, new_name, old_name in [("total", "totalpc", "totalpcarchive"), ("equity", "equitypc", "equitypcarchive"),
                                     ("index", "indexpc", "indexpcarchive")]:
        new = _read_archive(new_name)
        old = _read_archive(old_name)
        c = lambda df, key: next(x for x in df.columns if key in x)
        a = std(new, c(new, "call"), c(new, "put"), c(new, "total"), c(new, "p/c"), f"csv_{new_name}_2006_2019")
        b = std(old, c(old, "call"), c(old, "put"), c(old, "total"), c(old, "p/c"), f"csv_{old_name}_2003_2012")
        if prod == "index":
            # Scope break: in the 2003-2012 archive (and the 1995-2003 ratio archive) "index" INCLUDES options on
            # exchange-traded products (there total = index + equity); from 2006-11 the files report ETP options
            # separately (total = index + etp + equity). Checked in results/D2_data.json. So "index" (pure) starts
            # 2006-11-01, and the old archive is used only for the combined series "index_etp".
            out["index"] = a
            out["_index_etp_archive"] = b.assign(source=f"csv_{old_name}_2003_2012 (index incl. ETP options)")
        else:
            out[prod] = pd.concat([b[b.index < a.index.min()], a]).sort_index()
        out[f"_{prod}_overlap"] = (a, b)
    e = _read_archive("etppc")
    out["etp"] = std(e, "call", "put", "total", "p/c ratio", "csv_etppc_2006_2019")
    i = out["index"]
    com = i.index.intersection(out["etp"].index)
    ie = pd.DataFrame({k: i.loc[com, k] + out["etp"].loc[com, k] for k in ("call_vol", "put_vol", "total_vol")})
    ie["pc_reported"] = np.nan
    ie["source"] = "csv_indexpc+etppc_2006_2019"
    b = out["_index_etp_archive"]
    out["index_etp"] = pd.concat([b[b.index < ie.index.min()], ie]).sort_index()
    for prod in ("spx", "vix"):
        s = _read_archive(f"{prod}pc")
        cols = {k: next(x for x in s.columns if k in x) for k in ("put/call ratio", "put volume", "call volume", "total")}
        out[prod] = std(s, cols["call volume"], cols["put volume"], cols["total"], cols["put/call ratio"],
                        f"csv_{prod}pc_{s.index.min().year}_2019")
    r = _read_archive("pcratioarchive")
    rat = {}
    for prod, key in (("total", "total"), ("index_etp", "index"), ("equity", "equity")):
        col = next(x for x in r.columns if x.startswith(key))
        g = pd.DataFrame({"pc_reported": r[col]})
        g["source"] = "csv_pcratioarchive_1995_2003"
        rat[prod] = g[~g.index.duplicated(keep="last")]
    out["_ratio_archive"] = rat
    return out


def parse_daily() -> tuple[pd.DataFrame, pd.DataFrame]:
    """All saved daily JSON files -> (wide numeric frame, long frame of every product incl. minor ones)."""
    rows, longrows = [], []
    for p in sorted((RAW / "daily").glob("[0-9][0-9][0-9][0-9]/*.json")):
        d = pd.Timestamp(p.stem)
        js = json.loads(p.read_text())
        row = {"date": d}
        for sec, vals in js.items():
            if sec == "ratios":
                for rr in vals:
                    name = rr["name"].upper().replace(" PUT/CALL RATIO", "").strip()
                    key = {"TOTAL": "total", "INDEX": "index", "EXCHANGE TRADED PRODUCTS": "etp", "EQUITY": "equity",
                           "CBOE VOLATILITY INDEX (VIX)": "vix"}.get(name)
                    if key is None and name.startswith("SPX + SPXW"):
                        key = "spx"
                    if key is None:
                        key = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
                    try:
                        row[f"{key}_pc_reported"] = float(rr["value"])
                    except (TypeError, ValueError):
                        row[f"{key}_pc_reported"] = np.nan
                continue
            key = SECTION.get(sec.upper())
            if key is None and sec.upper().startswith("SPX + SPXW"):
                key = "spx"
                row["spx_label"] = sec
            if key is None:
                key = re.sub(r"[^a-z0-9]+", "_", sec.lower()).strip("_")
            for rec in vals:
                kind = {"VOLUME": "vol", "OPEN INTEREST": "oi"}.get(str(rec.get("name", "")).upper())
                if kind is None:
                    continue
                for side in ("call", "put", "total"):
                    v = rec.get(side)
                    row[f"{key}_{side}_{kind}"] = float(v) if v is not None else np.nan
                    longrows.append((d, key, side, kind, row[f"{key}_{side}_{kind}"]))
        rows.append(row)
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    wide = pd.DataFrame(rows).set_index("date").sort_index()
    long = pd.DataFrame(longrows, columns=["date", "product", "side", "kind", "value"])
    return wide, long


# ----------------------------------------------------------------------------- build
def build(start: str | None = None, end: str | None = None):
    arch = parse_archives()
    daily, _ = parse_daily()
    panel = {}
    src = {}
    def dcol(prod, k):
        if prod == "index_etp":   # combined series = index options + options on exchange-traded products
            a_, b_ = daily.get(f"index_{k}"), daily.get(f"etp_{k}")
            return None if a_ is None or b_ is None else a_ + b_
        if prod == "total":
            # total = index + etp + equity, as in the 2006-2019 files. Identical to the JSON "SUM OF ALL PRODUCTS"
            # until 2026-11-10; from 2026-11-11 that sum also counts "KPI BINARY OPTIONS" (event contracts), which
            # are excluded here to keep the series consistent.
            parts_ = [daily.get(f"{q}_{k}") for q in ("index", "etp", "equity")]
            if all(p_ is not None for p_ in parts_):
                return parts_[0] + parts_[1] + parts_[2]
        return daily.get(f"{prod}_{k}")

    for prod in ("total", "index", "index_etp", "equity", "etp", "vix", "spx"):
        a = arch[prod].copy()
        parts = []
        if prod in arch["_ratio_archive"]:
            r = arch["_ratio_archive"][prod]
            parts.append(r[r.index < a.index.min()])
        parts.append(a)
        if not daily.empty and dcol(prod, "total_vol") is not None:
            j = pd.DataFrame({"call_vol": dcol(prod, "call_vol"), "put_vol": dcol(prod, "put_vol"),
                              "total_vol": dcol(prod, "total_vol"),
                              "pc_reported": daily.get(f"{prod}_pc_reported")})
            for k in ("call_oi", "put_oi", "total_oi"):
                j[k] = dcol(prod, k)
            j["source"] = "json_daily_2019_"
            j = j[j.index > a.index.max()]
            parts.append(j)
        g = pd.concat(parts).sort_index()
        g = g[~g.index.duplicated(keep="last")]
        pc = g["put_vol"] / g["call_vol"].replace(0, np.nan)
        g["pc"] = pc.where(pc.notna(), g["pc_reported"])
        for k in ("pc", "call_vol", "put_vol", "total_vol", "call_oi", "put_oi", "total_oi"):
            if k in g.columns:
                panel[f"{prod}_{k}"] = g[k]
        src[f"source_{prod}"] = g["source"]
    if not daily.empty:
        for k in ("xsp_call_vol", "xsp_put_vol", "xsp_total_vol", "xsp_call_oi", "xsp_put_oi", "xsp_total_oi"):
            if k in daily.columns:
                panel[k] = daily[k]
        if "xsp_call_vol" in daily.columns:
            panel["xsp_pc"] = daily["xsp_put_vol"] / daily["xsp_call_vol"].replace(0, np.nan)
        elif "xsp_pc_reported" in daily.columns:   # ratio only (published from 2026-10-26)
            panel["xsp_pc"] = daily["xsp_pc_reported"]
    df = pd.DataFrame(panel).sort_index()
    df = df.astype("float64")
    for k, v in src.items():
        df[k] = v.reindex(df.index)
    if not daily.empty and "spx_label" in daily.columns:
        lab = daily["spx_label"].reindex(df.index)
        lab = lab.where(lab.notna(), np.where(df["source_spx"].astype(str).str.startswith("csv_spxpc"), "SPX", None))
        df["spx_label"] = lab
    df = df[df.index.weekday < 5]
    if start or end:
        df = df.loc[start:end]
    df.index.name = "date"
    df.attrs["notes"] = json.dumps({
        "index": "session date t (tz-naive calendar date of the U.S. session, America/New_York)",
        "scope": "Cboe Options Exchange (C1) only, not all U.S. options exchanges",
        "pc": "put volume / call volume of session t (computed from volumes; published 2-decimal ratio where no "
              "volumes exist, i.e. the 1995-2003 ratio archive)",
        "vol": "contracts traded in session t", "oi": "open interest reported with session t (2019-10-07 onward) = "
        "open interest as of the close of t-1 (start of day t); tested in results/D2_data.json (expiration drops "
        "appear in the next session's row; dOI(t) follows volume of t-1). oi.shift(-1) dates it by the close it "
        "describes",
        "products": "total = index + etp + equity (the JSON 'SUM OF ALL PRODUCTS' also counts KPI binary options from 2026-11-11; excluded here); index = index options only (from 2006-11-01); etp = options on "
                    "ETFs/ETNs (from 2006-11-01); index_etp = index + etp, the only index series consistent back to "
                    "1995 (the 1995-2012 archives counted ETP options inside 'index'); equity = single-stock options; "
                    "vix = VIX options; spx = SPX (+SPXW, later +SPXO) options",
        "timing": "final after the 16:15 ET option close; daily JSON for t written ~21:25 ET on t; use from the open of "
                  "t+1", "terms": "Cboe website terms: personal non-commercial use; do not redistribute"})
    CLEAN.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CLEAN / "cboe_putcall_d.parquet")
    print(f"[cboe-pc] wrote cboe_putcall_d {df.shape} {df.index.min().date()}..{df.index.max().date()}")
    return df, arch, daily


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--start", default=None, help="first date (YYYY-MM-DD) of daily files to request / keep")
    ap.add_argument("--end", default=None, help="last date (YYYY-MM-DD); default: last final session")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--recheck-missing", action="store_true")
    ap.add_argument("--refresh-archives", action="store_true", help="unconditional GET of the archive CSVs")
    ap.add_argument("--min-interval", type=float, default=0.5, help="seconds between requests (default 0.5)")
    a = ap.parse_args(argv)
    if not a.build_only:
        sess = PoliteSession(RAW / "download_log.jsonl", min_interval=max(0.25, a.min_interval))
        fetch_archives(sess, refresh=a.refresh_archives)
        s = max(DAILY_START, date.fromisoformat(a.start)) if a.start else DAILY_START
        e = date.fromisoformat(a.end) if a.end else default_end()
        fetch_daily(sess, s, e, recheck_missing=a.recheck_missing)
    build()


if __name__ == "__main__":
    sys.exit(main())
