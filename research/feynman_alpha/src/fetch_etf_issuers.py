#!/usr/bin/env python
"""Fetch official ETF issuer histories (NAV, shares outstanding, AUM) -- prefix D1.

Only issuers whose terms of use and robots.txt do not forbid automated download
are fetched (checked 2027-01-01; quotes and URLs are in results/D1_data.json):

  proshares  https://accounts.profunds.com/etfdata/historical_nav.csv
             (every current ProShares ETF, daily since 2006; NAV and shares are
             restated to the current split basis, AUM is exact dollars)
             https://accounts.profunds.com/etfdata/etf_splits.csv  (official split list)
  ssga       https://www.ssga.com/library-content/products/fund-data/etfs/us/spdr-product-data-us-en.xlsx
             (list of current SPDR ETFs) and, per fund,
             https://www.ssga.com/library-content/products/fund-data/etfs/us/navhist-us-en-<ticker>.xlsx
             (daily NAV since inception or 2003, shares outstanding and total net assets since 2006)
  vaneck     https://www.vaneck.com/us/en/investments/<slug>/downloads/fundhistoprices/
             (daily NAV, closing price, premium, AUM since inception; robots.txt asks
             for "Crawl-delay: 25", which is honoured: one request per 25 s)
  direxion   https://www.direxion.com/holdings/<TICKER>.csv
             (today's holdings file with a "Shares Outstanding:" line; Direxion publishes
             no history, so this is a forward-only collector: run it every trading day
             after about 11:00 ET to build a history)

Not fetched because their terms forbid automated access or robots.txt blocks
the data (details in results/D1_data.json): iShares/BlackRock, Invesco,
spdrgoldshares.com (its API host disallows all robots; GLD and GLDM are taken only
from the ssga.com NAV-history files that the ssga.com fund pages link), GraniteShares,
REX/T-Rex, Tradr, USCF, KraneShares API, Grayscale. SEC EDGAR needs a personal contact
e-mail and is skipped.

Manual drop folder: files that a person downloads with a normal web browser can be
placed in data/raw/etf_issuers/manual/ and are parsed by build_etf_flows.py:
  manual/ishares/<TICKER>*.xls   iShares "Download" spreadsheet (sheet "Historical")
  manual/generic/<TICKER>.csv    columns: date, nav, shares_outstanding[, aum][, issuer][, close]
                                 (close = the issuer's own closing price; enables the premium checks)

Raw layout (data/raw/etf_issuers/):
  manifest.jsonl                       one JSON line per HTTP request: UTC time, URL, status,
                                       bytes, sha256, Last-Modified, ETag (publication-time evidence)
  proshares/historical_nav.csv.gz      latest bulk file (gzip of the original bytes)
  proshares/historical_nav.prev.csv.gz previous bulk file (for revision checks)
  proshares/delisted_rows.csv.gz       rows of funds that disappeared from the bulk file
                                       between runs (keeps closed funds: survivorship)
  proshares/etf_splits.csv
  ssga/spdr-product-data-us-en.xlsx, ssga/navhist/<TICKER>.xlsx
  vaneck/<TICKER>_fundhistoprices.xlsx
  direxion/holdings/<TICKER>/<YYYY-MM-DD>.csv.gz   (YYYY-MM-DD = TradeDate inside the file)

Usage (run with -I because the downloaded files are untrusted input):
  python -I src/fetch_etf_issuers.py                      # update all sources, then build panels
  python -I src/fetch_etf_issuers.py --sources direxion   # daily forward snapshot only
  python -I src/fetch_etf_issuers.py --sources ssga --tickers SPY,XLK --force
  python -I src/fetch_etf_issuers.py --no-build
  python -I src/fetch_etf_issuers.py --start 2010-01-01 --end 2026-12-31   # passed to the builder
Files younger than --max-age-hours (default 12) are not downloaded again (resume).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import gzip
import hashlib
import io
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_terms import check_fetch_allowed, guard_session, redirect_target  # noqa: E402
RAW = ROOT / "data" / "raw" / "etf_issuers"
CLEAN = ROOT / "data" / "clean"
MANIFEST = RAW / "manifest.jsonl"
UA = "research-script/1.0"

PROSHARES_NAV_URL = "https://accounts.profunds.com/etfdata/historical_nav.csv"
PROSHARES_SPLITS_URL = "https://accounts.profunds.com/etfdata/etf_splits.csv"
PROSHARES_NAV_COLS = ["Date", "ProShares Name", "Ticker", "NAV", "Prior NAV", "NAV Change (%)",
                      "NAV Change ($)", "Shares Outstanding (000)", "Assets Under Management"]
SSGA_BASE = "https://www.ssga.com/library-content/products/fund-data/etfs/us/"
SSGA_LIST_URL = SSGA_BASE + "spdr-product-data-us-en.xlsx"
VANECK_BASE = "https://www.vaneck.com/us/en/investments/"
DIREXION_URL = "https://www.direxion.com/holdings/{t}.csv"

# SPDR funds the project uses; always tried even if the product list cannot be read. Static list:
# picked on 2027-01-01 from the priority list and the round-3 Yahoo files (y3_meta, etf_ret_d);
# no data file is read to make it.
SSGA_PRIORITY = ["SPY", "XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY",
                 "XBI", "KRE", "XOP", "KBE", "XRT", "XHB", "JNK", "DIA", "MDY", "XAR", "XES", "XHE",
                 "XME", "XPH", "XSD", "XSW", "XTL", "XTN"]
# VanEck fund page slugs (from https://www.vaneck.com sitemap, 2027-01-01)
VANECK_SLUGS = {"SMH": "semiconductor-etf-smh", "GDX": "gold-miners-etf-gdx",
                "GDXJ": "junior-gold-miners-etf-gdxj", "OIH": "oil-services-etf-oih"}
VANECK_CRAWL_DELAY = 25.0  # robots.txt: "Crawl-delay: 25"
# Direxion funds for the forward collector. Static list: picked on 2027-01-01 from the round-3
# leveraged-ETF lists (y3_meta) plus a broad Direxion range; no data file is read to make it.
# Tickers that are not Direxion funds simply return 404 and are recorded as missing.
DIREXION_TICKERS = [
    "SOXL", "SOXS", "TNA", "TZA", "FAS", "FAZ", "TECL", "TECS", "LABU", "LABD", "SPXL", "SPXS",
    "NUGT", "DUST", "JNUG", "JDST", "GUSH", "DRIP", "ERX", "ERY", "TMF", "TMV", "TYD", "TYO",
    "YINN", "YANG", "MIDU", "CURE", "DFEN", "DPST", "DRN", "DRV", "NAIL", "RETL", "UTSL", "WANT",
    "HIBL", "HIBS", "WEBL", "WEBS", "KORU", "EDC", "EDZ", "BRZU", "INDL", "CHAU", "MEXX", "EURL",
    "SPDN", "QQQE",
    "TSLL", "TSLS", "NVDU", "NVDD", "AAPU", "AAPD", "AMZU", "AMZD", "MSFU", "MSFD", "GGLL", "GGLS",
    "METU", "METD", "AVL", "PLTU", "NFXL",
]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def log(msg: str) -> None:
    print(f"[{utcnow():%H:%M:%S}] {msg}", flush=True)


class Http:
    """Polite HTTP client: per-host minimum spacing, manual redirects (each hop is
    throttled and passes data_terms.check_fetch_allowed(), and the URL it returns is the one
    sent; redirect targets are built by data_terms.redirect_target()), retries with exponential
    backoff, generic User-Agent, cookie jar. The session carries the data_terms.guard_session()
    hook, so requests never reads a Location that the guard refuses (DataTermsBlocked instead)."""

    def __init__(self, min_interval: float = 1.0, per_host: dict | None = None, timeout: int = 90):
        self.s = guard_session(requests.Session())
        self.s.headers.update({"User-Agent": UA, "Accept": "*/*"})
        self.min_interval = min_interval
        self.per_host = per_host or {}
        self.last: dict[str, float] = {}
        self.timeout = timeout

    def _wait(self, host: str) -> None:
        iv = self.per_host.get(host, self.min_interval)
        dt = time.monotonic() - self.last.get(host, -1e12)
        if dt < iv:
            time.sleep(iv - dt)
        self.last[host] = time.monotonic()

    def get(self, url: str, stream_to: Path | None = None, tries: int = 4, max_hops: int = 6):
        """Return (response, final_url, path_or_None). Body is streamed to `stream_to` if given
        (written as `stream_to` + '.part'); the caller moves it into place."""
        err = None
        for attempt in range(tries):
            if attempt:
                time.sleep(min(60.0, 4.0 * 2 ** (attempt - 1)))
            try:
                u = url
                for _hop in range(max_hops + 1):
                    u = check_fetch_allowed(u)   # every hop, redirects included: the checked URL is the one sent
                    host = urlparse(u).hostname or ""
                    self._wait(host)
                    r = self.s.get(u, allow_redirects=False, timeout=self.timeout, stream=True)
                    try:
                        nxt = redirect_target(r)     # DataTermsBlocked for an unsafe Location header
                    except Exception:
                        r.close()
                        raise
                    if nxt:
                        r.close()
                        u = nxt
                        continue
                    break
                if r.status_code == 429 or r.status_code >= 500:
                    ra = r.headers.get("Retry-After", "")
                    r.close()
                    err = f"HTTP {r.status_code}"
                    if ra.isdigit():
                        time.sleep(min(120, int(ra)))
                    continue
                if stream_to is not None and r.status_code == 200:
                    part = Path(str(stream_to) + ".part")
                    part.parent.mkdir(parents=True, exist_ok=True)
                    with open(part, "wb") as fh:
                        for chunk in r.iter_content(1 << 20):
                            fh.write(chunk)
                    r.close()
                    return r, u, part
                r._content = r.content  # read small bodies
                return r, u, None
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as e:
                err = repr(e)
        raise RuntimeError(f"GET failed after {tries} tries: {url} ({err})")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest(rec: dict) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    rec = {"utc": utcnow().isoformat(timespec="seconds"), **rec}
    with open(MANIFEST, "a") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")


def resp_meta(r, final_url: str) -> dict:
    h = r.headers
    return {"status": r.status_code, "final_url": final_url, "last_modified": h.get("Last-Modified"),
            "etag": h.get("ETag"), "content_type": h.get("Content-Type"),
            "content_disposition": h.get("Content-Disposition"), "server_date": h.get("Date")}


def fresh(p: Path, max_age_h: float) -> bool:
    return p.exists() and (time.time() - p.stat().st_mtime) < max_age_h * 3600


# --------------------------------------------------------------------------- ProShares
def fetch_proshares(http: Http, args) -> dict:
    d = RAW / "proshares"
    d.mkdir(parents=True, exist_ok=True)
    out = {"source": "proshares", "downloaded": [], "skipped": [], "errors": []}
    # official split list (small)
    sp = d / "etf_splits.csv"
    if fresh(sp, args.max_age_hours) and not args.force:
        out["skipped"].append(str(sp))
    else:
        r, fu, part = http.get(PROSHARES_SPLITS_URL, stream_to=sp)
        meta = resp_meta(r, fu)
        if part is None:
            out["errors"].append(f"splits HTTP {r.status_code}")
            manifest({"source": "proshares", "item": "etf_splits", "url": PROSHARES_SPLITS_URL, **meta})
        else:
            head = part.read_bytes()[:200].decode("utf-8", "replace")
            if not head.startswith("Symbol,Name"):
                out["errors"].append("splits file has unexpected header")
                part.unlink()
            else:
                part.replace(sp)
                out["downloaded"].append(str(sp))
            manifest({"source": "proshares", "item": "etf_splits", "url": PROSHARES_SPLITS_URL,
                      "path": str(sp.relative_to(ROOT)), "bytes": sp.stat().st_size if sp.exists() else 0,
                      "sha256": sha256_file(sp) if sp.exists() else None, **meta})
    # bulk NAV history (about 53 MB uncompressed)
    dest = d / "historical_nav.csv.gz"
    if fresh(dest, args.max_age_hours) and not args.force:
        out["skipped"].append(str(dest))
        return out
    tmp_plain = d / "historical_nav.download.csv"
    r, fu, part = http.get(PROSHARES_NAV_URL, stream_to=tmp_plain)
    meta = resp_meta(r, fu)
    if part is None:
        out["errors"].append(f"historical_nav HTTP {r.status_code}")
        manifest({"source": "proshares", "item": "historical_nav", "url": PROSHARES_NAV_URL, **meta})
        return out
    with open(part, "rb") as fh:
        header = fh.readline().decode("utf-8-sig", "replace").strip().split(",")
    if header != PROSHARES_NAV_COLS:
        out["errors"].append(f"historical_nav unexpected header {header}")
        part.unlink()
        return out
    raw_sha = sha256_file(part)
    nbytes = part.stat().st_size
    gz_tmp = d / "historical_nav.csv.gz.tmp"
    with open(part, "rb") as src, gzip.open(gz_tmp, "wb", compresslevel=6) as dst:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            dst.write(chunk)
    part.unlink()
    if dest.exists():
        _archive_delisted_proshares(dest, gz_tmp, d / "delisted_rows.csv.gz")
        dest.replace(d / "historical_nav.prev.csv.gz")
    gz_tmp.replace(dest)
    out["downloaded"].append(str(dest))
    manifest({"source": "proshares", "item": "historical_nav", "url": PROSHARES_NAV_URL,
              "path": str(dest.relative_to(ROOT)), "bytes": nbytes, "sha256": raw_sha, **meta})
    return out


def _tickers_in(gz: Path) -> set:
    import pandas as pd
    s = set()
    for ch in pd.read_csv(gz, usecols=["Ticker"], dtype=str, chunksize=200_000):
        s.update(ch["Ticker"].dropna().unique())
    return s


def _archive_delisted_proshares(old_gz: Path, new_gz: Path, arch: Path) -> None:
    """Keep the history of funds that vanish from the bulk file (fund closures)."""
    import pandas as pd
    gone = _tickers_in(old_gz) - _tickers_in(new_gz)
    if not gone:
        return
    log(f"proshares: funds no longer in bulk file, archiving their rows: {sorted(gone)}")
    parts = [ch[ch["Ticker"].isin(gone)] for ch in pd.read_csv(old_gz, dtype=str, chunksize=200_000)]
    new = pd.concat(parts, ignore_index=True)
    new["archived_utc"] = utcnow().isoformat(timespec="seconds")
    if arch.exists():
        new = pd.concat([pd.read_csv(arch, dtype=str), new], ignore_index=True)
        new = new.drop_duplicates(subset=["Date", "Ticker"], keep="last")
    tmp = arch.with_suffix(".tmp")
    new.to_csv(tmp, index=False, compression="gzip")
    tmp.replace(arch)


# --------------------------------------------------------------------------- SSGA
def _clean_ticker(x) -> str:
    return re.sub(r"[^A-Z0-9.]", "", str(x).upper())


def ssga_fund_list(http: Http, args) -> list[str]:
    import openpyxl
    d = RAW / "ssga"
    d.mkdir(parents=True, exist_ok=True)
    p = d / "spdr-product-data-us-en.xlsx"
    if not (fresh(p, args.max_age_hours) and not args.force):
        r, fu, part = http.get(SSGA_LIST_URL, stream_to=p)
        meta = resp_meta(r, fu)
        if part is not None and part.read_bytes()[:2] == b"PK":
            part.replace(p)
        elif part is not None:
            part.unlink()
            meta["note"] = "not an xlsx"
        manifest({"source": "ssga", "item": "product_list", "url": SSGA_LIST_URL,
                  "path": str(p.relative_to(ROOT)) if p.exists() else None,
                  "sha256": sha256_file(p) if p.exists() else None, **meta})
    tickers = []
    if p.exists():
        wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
        ws = wb[wb.sheetnames[0]]
        col = None
        for row in ws.iter_rows(values_only=True):
            if col is None:
                if row and "Ticker" in row:
                    col = row.index("Ticker")
                continue
            if row and len(row) > col and row[col]:
                t = _clean_ticker(row[col])
                if 1 <= len(t) <= 6:
                    tickers.append(t)
        wb.close()
    seen, outl = set(), []
    for t in SSGA_PRIORITY + tickers:
        if t not in seen:
            seen.add(t)
            outl.append(t)
    return outl


def fetch_ssga(http: Http, args) -> dict:
    out = {"source": "ssga", "downloaded": [], "skipped": [], "errors": [], "missing": []}
    tickers = ssga_fund_list(http, args)
    if args.tickers:
        tickers = [t for t in tickers if t in args.tickers] + [t for t in args.tickers if t not in tickers]
    d = RAW / "ssga" / "navhist"
    d.mkdir(parents=True, exist_ok=True)
    log(f"ssga: {len(tickers)} funds")
    for i, t in enumerate(tickers):
        p = d / f"{t}.xlsx"
        if fresh(p, args.max_age_hours) and not args.force:
            out["skipped"].append(t)
            continue
        url = f"{SSGA_BASE}navhist-us-en-{t.lower()}.xlsx"
        try:
            r, fu, part = http.get(url, stream_to=p)
        except RuntimeError as e:
            out["errors"].append(f"{t}: {e}")
            continue
        meta = resp_meta(r, fu)
        ok = part is not None and part.read_bytes()[:2] == b"PK"
        if ok:
            part.replace(p)
            out["downloaded"].append(t)
        else:
            if part is not None:
                part.unlink()
            out["missing"].append(t)
        manifest({"source": "ssga", "item": "navhist", "ticker": t, "url": url,
                  "path": str(p.relative_to(ROOT)) if ok else None,
                  "bytes": p.stat().st_size if ok else 0, "sha256": sha256_file(p) if ok else None, **meta})
        if (i + 1) % 25 == 0:
            log(f"ssga: {i + 1}/{len(tickers)}")
    return out


# --------------------------------------------------------------------------- VanEck
def fetch_vaneck(http: Http, args) -> dict:
    out = {"source": "vaneck", "downloaded": [], "skipped": [], "errors": [], "missing": []}
    d = RAW / "vaneck"
    d.mkdir(parents=True, exist_ok=True)
    tick = [t for t in VANECK_SLUGS if not args.tickers or t in args.tickers]
    for t in tick:
        p = d / f"{t}_fundhistoprices.xlsx"
        if fresh(p, args.max_age_hours) and not args.force:
            out["skipped"].append(t)
            continue
        url = f"{VANECK_BASE}{VANECK_SLUGS[t]}/downloads/fundhistoprices/"
        try:
            r, fu, part = http.get(url, stream_to=p)
            if part is None or part.read_bytes()[:2] != b"PK":
                # first contact may only set the cookie; retry once (still throttled at 25 s)
                if part is not None:
                    part.unlink()
                r, fu, part = http.get(url, stream_to=p)
        except RuntimeError as e:
            out["errors"].append(f"{t}: {e}")
            continue
        meta = resp_meta(r, fu)
        ok = part is not None and part.read_bytes()[:2] == b"PK"
        if ok:
            part.replace(p)
            out["downloaded"].append(t)
        else:
            if part is not None:
                part.unlink()
            out["missing"].append(t)
        manifest({"source": "vaneck", "item": "fundhistoprices", "ticker": t, "url": url,
                  "path": str(p.relative_to(ROOT)) if ok else None,
                  "bytes": p.stat().st_size if ok else 0, "sha256": sha256_file(p) if ok else None, **meta})
    return out


# --------------------------------------------------------------------------- Direxion
_TD_RE = re.compile(rb'^"?(\d{1,2})/(\d{1,2})/(\d{4})')


def fetch_direxion(http: Http, args) -> dict:
    out = {"source": "direxion", "downloaded": [], "unchanged": [], "skipped": [], "errors": [], "missing": []}
    base = RAW / "direxion" / "holdings"
    base.mkdir(parents=True, exist_ok=True)
    state_p = RAW / "direxion" / "last_fetch.json"
    state = json.loads(state_p.read_text()) if state_p.exists() else {}
    tick = [t for t in DIREXION_TICKERS if not args.tickers or t in args.tickers]
    # Direxion posts the file for trade date t during the morning of t; do not re-poll
    # more often than every --direxion-min-hours (default 3) per fund.
    for t in tick:
        last = state.get(t)
        if last and not args.force and (time.time() - last) < args.direxion_min_hours * 3600:
            out["skipped"].append(t)
            continue
        url = DIREXION_URL.format(t=t)
        try:
            r, fu, _ = http.get(url)
        except RuntimeError as e:
            out["errors"].append(f"{t}: {e}")
            continue
        meta = resp_meta(r, fu)
        body = r.content if r.status_code == 200 else b""
        lines = body.splitlines()
        so_line = next((ln for ln in lines[:6] if ln.startswith(b"Shares Outstanding")), None)
        if r.status_code != 200 or so_line is None or len(lines) < 7:
            out["missing"].append(t)
            manifest({"source": "direxion", "item": "holdings", "ticker": t, "url": url, **meta,
                      "note": "no holdings file / not a Direxion fund"})
            state[t] = time.time()
            continue
        td = None
        for ln in lines[5:12]:
            m = _TD_RE.match(ln)
            if m:
                td = f"{int(m.group(3)):04d}-{int(m.group(1)):02d}-{int(m.group(2)):02d}"
                break
        if td is None:
            out["errors"].append(f"{t}: TradeDate not found")
            continue
        p = base / t / f"{td}.csv.gz"
        sha = hashlib.sha256(body).hexdigest()
        if p.exists():
            with gzip.open(p, "rb") as fh:
                same = hashlib.sha256(fh.read()).hexdigest() == sha
            if same:
                out["unchanged"].append(t)
            else:  # intraday re-post of the same trade date: keep both versions
                alt = base / t / f"{td}.{utcnow():%Y%m%dT%H%M%SZ}.csv.gz"
                with gzip.open(alt, "wb") as fh:
                    fh.write(body)
                out["downloaded"].append(f"{t}:{td}:revised")
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            with gzip.open(tmp, "wb") as fh:
                fh.write(body)
            tmp.replace(p)
            out["downloaded"].append(f"{t}:{td}")
        manifest({"source": "direxion", "item": "holdings", "ticker": t, "url": url, "trade_date": td,
                  "shares_line": so_line.decode("ascii", "replace"), "path": str(p.relative_to(ROOT)),
                  "bytes": len(body), "sha256": sha, **meta})
        state[t] = time.time()
    tmp = state_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=0, sort_keys=True))
    tmp.replace(state_p)
    return out


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", default="proshares,ssga,vaneck,direxion",
                    help="comma list from proshares,ssga,vaneck,direxion")
    ap.add_argument("--tickers", default="", help="optional comma list to restrict per-fund sources")
    ap.add_argument("--max-age-hours", type=float, default=12.0,
                    help="do not re-download a file younger than this (resume)")
    ap.add_argument("--direxion-min-hours", type=float, default=3.0)
    ap.add_argument("--force", action="store_true", help="download even if a fresh file exists")
    ap.add_argument("--min-interval", type=float, default=1.0, help="seconds between requests per host")
    ap.add_argument("--no-build", action="store_true", help="only download; do not rebuild panels")
    ap.add_argument("--start", default=None, help="builder: first date kept in the panels")
    ap.add_argument("--end", default=None, help="builder: last date kept in the panels")
    args = ap.parse_args(argv)
    args.tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    srcs = [s.strip().lower() for s in args.sources.split(",") if s.strip()]
    http = Http(min_interval=max(0.5, args.min_interval),
                per_host={"www.vaneck.com": VANECK_CRAWL_DELAY, "vaneck.com": VANECK_CRAWL_DELAY})
    RAW.mkdir(parents=True, exist_ok=True)
    fns = {"proshares": fetch_proshares, "ssga": fetch_ssga, "vaneck": fetch_vaneck, "direxion": fetch_direxion}
    summary = {"run_utc": utcnow().isoformat(timespec="seconds"), "sources": {}}
    for s in srcs:
        if s not in fns:
            log(f"unknown source {s}")
            continue
        log(f"--- {s}")
        try:
            res = fns[s](http, args)
        except Exception as e:  # keep other sources going
            res = {"source": s, "errors": [repr(e)]}
        summary["sources"][s] = {k: (v if not isinstance(v, list) or len(v) <= 40 else v[:40] + [f"... {len(v)} total"])
                                 for k, v in res.items()}
        log(f"{s}: " + ", ".join(f"{k}={len(v)}" for k, v in res.items() if isinstance(v, list)))
    (RAW / f"last_run_{'_'.join(srcs)}.json").write_text(json.dumps(summary, indent=1))
    if not args.no_build:
        cmd = [sys.executable, "-I", str(Path(__file__).with_name("build_etf_flows.py"))]
        if args.start:
            cmd += ["--start", args.start]
        if args.end:
            cmd += ["--end", args.end]
        log("building panels: " + " ".join(cmd[1:]))
        return subprocess.call(cmd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
