"""SqueezeMetrics public DIX / GEX history -> data/clean/gex_dix_d.parquet (re-runnable, update mode by default).

    python3 src/fetch_squeezemetrics.py              # conditional GET (ETag / Last-Modified), then rebuild the panel
    python3 src/fetch_squeezemetrics.py --build-only # no network; rebuild the panel from data/raw/squeezemetrics/DIX.csv
    python3 src/fetch_squeezemetrics.py --force      # check even if the last check was < 15 minutes ago

Source file: https://squeezemetrics.com/monitor/static/DIX.csv   (columns: date, price, dix, gex)

Terms (https://squeezemetrics.com/monitor/terms, "Public DIX and GEX CSV"): "We give you written permission, without any
need to contact us, to download and retain the public DIX.csv, including through automated requests, and to use its
data in your own research, analysis, software, and business activities. [...] You may not republish, mirror, sell, or
offer the complete or substantially complete file as a download, API, or substitute data feed."
=> keep data/raw/squeezemetrics and data/clean/gex_dix_d.parquet private (data/ is not committed); charts and
   limited excerpts may be published with credit to SqueezeMetrics and a link to the source file.

Refresh guidance (https://squeezemetrics.com/monitor/docs#public-dix-gex-csv), implemented here:
  * first check on a U.S. session day between 18:10 and 18:40 ET; if the newest date is still an earlier session, wait
    >= 15 minutes; after 19:00 ET check at most hourly -> this script refuses to re-check within 15 minutes (MIN_RECHECK)
    and prints a note when it is run before 18:10 ET on a weekday;
  * conditional requests with If-None-Match (ETag) / If-Modified-Since (Last-Modified); 304 = saved file still current;
  * back off on 429/503 honouring Retry-After; no cache-busting query parameters.

Definitions (SqueezeMetrics docs + white papers "Short is Long" (2018) and "Gamma Exposure" (2016/2017)):
  price  S&P 500 index close of session t.
  dix    DIX ("Dark Index"): dollar-weighted average, over S&P 500 members, of the off-exchange ("dark pool") short-sale
         volume ratio = FINRA TRF short volume / TRF total volume, session t (decimal fraction, ~0.35-0.50).
  gex    GEX ("Gamma Exposure"): model estimate of S&P 500 option dealers' aggregate gamma in US dollars, summed over all
         SPX option strikes/expiries as gamma * open interest * 100 with calls counted + and puts - (assumes dealers
         are long the calls investors sell and short the puts investors buy). Positive = dealers' hedging leans
         against moves (buy dips / sell rallies); negative = hedging pushes with moves. A model, not observed books.

Timing (what a trader knew when):
  * The row for session t appears in the file in the evening of t: the docs tell automated clients to start checking
    at 18:10-18:40 ET, and the file served on 2027-01-01 had Last-Modified 2026-12-31 23:24:39 UTC = 18:24:39 ET on
    the day of its newest row. So dix(t), gex(t) are NOT known at the 16:00 ET close of t (nor in its last half hour);
    they are known before the open of t+1.  Use gex(t-1), dix(t-1) for anything traded during or at the close of t.
  * DIX(t) needs FINRA's daily short-volume files for t (published after the close of t).
  * GEX(t) needs open interest; OCC reports open interest as of the previous close each morning, so GEX(t) published
    ~18:25 ET on t can only contain open interest through the close of t-1 combined with t's prices (inference from
    the publication time; SqueezeMetrics does not document the exact snapshot).
  * Upstream corrections can revise historical rows. Every distinct version of the file is kept in
    data/raw/squeezemetrics/versions/ and cell-level changes are logged in revisions.csv; first_seen.csv records, from
    the first run of this script onward, the UTC time each date was first seen (point-in-time record).

Raw layout (data/raw/squeezemetrics/): DIX.csv (latest), versions/, state.json, download_log.jsonl, revisions.csv,
first_seen.csv.
Clean panel: data/clean/gex_dix_d.parquet, index = session date (tz-naive calendar date of the U.S. equity session,
America/New_York), columns price, dix, gex; df.attrs['notes'] repeats the timing rules.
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
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "squeezemetrics"
CLEAN = ROOT / "data" / "clean"
URL = "https://squeezemetrics.com/monitor/static/DIX.csv"
UA = "research-script/1.0"
MIN_RECHECK = 15 * 60  # seconds, per the SqueezeMetrics refresh guidance
ET = ZoneInfo("America/New_York")


# ----------------------------------------------------------------------------- polite HTTP
def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _data_terms():
    """src/data_terms.py (the data-terms guard), imported on first use. This module is also imported as
    src.fetch_squeezemetrics with only the project root on sys.path, where a top-level import of data_terms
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

    def __init__(self, log_path: Path, min_interval: float = 1.0, max_retries: int = 5, timeout: float = 60):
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


# ----------------------------------------------------------------------------- fetch
def load_state() -> dict:
    p = RAW / "state.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_state(st: dict):
    atomic_write(RAW / "state.json", json.dumps(st, indent=1).encode())


def parse_csv(content: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(content))
    df.columns = [c.strip().lower() for c in df.columns]
    need = {"date", "price", "dix", "gex"}
    if not need.issubset(df.columns):
        raise ValueError(f"unexpected DIX.csv columns {list(df.columns)}")
    df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(), format="%Y-%m-%d")
    return df.set_index("date").sort_index()


def log_revisions(old: pd.DataFrame, new: pd.DataFrame, old_tag: str, new_tag: str) -> int:
    """Append cell-level changes of rows present in both versions to revisions.csv; return the number of changes."""
    common = old.index.intersection(new.index)
    cols = [c for c in ("price", "dix", "gex") if c in old.columns and c in new.columns]
    rows = []
    for c in cols:
        a, b = old.loc[common, c], new.loc[common, c]
        a = a[~a.index.duplicated(keep="last")]
        b = b[~b.index.duplicated(keep="last")]
        a, b = a.align(b, join="inner")
        diff = ~(np.isclose(a.values.astype(float), b.values.astype(float), rtol=1e-9, atol=0, equal_nan=True))
        for d in a.index[diff]:
            rows.append({"date": d.date().isoformat(), "column": c, "old": a.loc[d], "new": b.loc[d],
                         "old_version": old_tag, "new_version": new_tag})
    dropped = old.index.difference(new.index)
    for d in dropped:
        rows.append({"date": d.date().isoformat(), "column": "<row removed>", "old": np.nan, "new": np.nan,
                     "old_version": old_tag, "new_version": new_tag})
    if rows:
        p = RAW / "revisions.csv"
        pd.DataFrame(rows).to_csv(p, mode="a", header=not p.exists(), index=False)
    return len(rows)


def update_first_seen(df: pd.DataFrame, when: str):
    p = RAW / "first_seen.csv"
    fs = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["date", "first_seen_utc", "initial_download"])
    known = set(fs["date"].astype(str))
    new_dates = [d.date().isoformat() for d in df.index if d.date().isoformat() not in known]
    if new_dates:
        initial = len(fs) == 0  # rows present at the very first download were not observed in real time
        add = pd.DataFrame({"date": new_dates, "first_seen_utc": when, "initial_download": initial})
        fs = pd.concat([fs, add], ignore_index=True)
        atomic_write(p, fs.to_csv(index=False).encode())
    return len(new_dates)


def fetch(force: bool = False) -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    st = load_state()
    now = time.time()
    if not force and st.get("last_check_epoch") and now - st["last_check_epoch"] < MIN_RECHECK:
        mins = (now - st["last_check_epoch"]) / 60
        print(f"[sqz] last check {mins:.1f} min ago (< 15 min, per SqueezeMetrics guidance); skipping network. "
              f"Use --force to override.")
        return {"checked": False}
    et_now = datetime.now(ET)
    if et_now.weekday() < 5 and (16, 0) <= (et_now.hour, et_now.minute) < (18, 10):
        print("[sqz] note: today's row is normally published after ~18:10 ET; this check may return yesterday's file.")
    headers = {}
    if (RAW / "DIX.csv").exists():
        if st.get("etag"):
            headers["If-None-Match"] = st["etag"]
        if st.get("last_modified"):
            headers["If-Modified-Since"] = st["last_modified"]
    sess = PoliteSession(RAW / "download_log.jsonl", min_interval=1.0)
    r = sess.get(URL, headers=headers)
    st["last_check_utc"], st["last_check_epoch"] = _now_utc(), now
    out = {"checked": True, "status": r.status_code}
    if r.status_code == 304:
        print("[sqz] 304 Not Modified: saved DIX.csv is current")
        save_state(st)
        return out
    if r.status_code != 200:
        save_state(st)
        raise RuntimeError(f"DIX.csv: HTTP {r.status_code}")
    content = r.content
    new = parse_csv(content)  # validates columns before anything is overwritten
    sha = hashlib.sha256(content).hexdigest()
    tag = f"{_now_utc().replace(':', '').replace('-', '')}_{sha[:8]}"
    if sha != st.get("sha256"):
        atomic_write(RAW / "versions" / f"DIX_{tag}.csv", content)
        if (RAW / "DIX.csv").exists():
            old = parse_csv((RAW / "DIX.csv").read_bytes())
            n = log_revisions(old, new, st.get("version_tag", "previous"), tag)
            out["revised_cells"] = n
            if n:
                print(f"[sqz] {n} changed cells / removed rows in already-published history (see revisions.csv)")
        atomic_write(RAW / "DIX.csv", content)
        st.update({"sha256": sha, "version_tag": tag})
    st.update({"etag": r.headers.get("ETag"), "last_modified": r.headers.get("Last-Modified"),
               "last_200_utc": _now_utc(), "newest_date": str(new.index.max().date()), "rows": int(len(new))})
    out["new_dates"] = update_first_seen(new, _now_utc())
    save_state(st)
    print(f"[sqz] 200 OK: {len(new)} rows {new.index.min().date()}..{new.index.max().date()}, "
          f"Last-Modified {r.headers.get('Last-Modified')}, {out['new_dates']} newly seen dates")
    return out


# ----------------------------------------------------------------------------- build
NOTES = {
    "source": URL + " (public file; SqueezeMetrics terms allow download/automated use for own research; no "
              "republication of the complete file)",
    "index": "session date t (tz-naive calendar date of the U.S. equity session, America/New_York)",
    "price": "S&P 500 index close of session t (16:00 ET)",
    "dix": "SqueezeMetrics DIX for session t: dollar-weighted (S&P 500 members) off-exchange short-volume ratio from "
           "FINRA TRF daily short-sale files; decimal fraction",
    "gex": "SqueezeMetrics GEX estimate for session t, US dollars: sum over SPX options of gamma*OI*100, calls +, "
           "puts - (dealer long calls / short puts assumption)",
    "timing": "row t is published in the evening of t (checks start 18:10-18:40 ET per SqueezeMetrics docs; "
              "Last-Modified 18:24:39 ET observed for the 2026-12-31 row). Not known at the 16:00 ET close of t: use "
              "values of t-1 for decisions during or at the close of t; values of t are usable from the open of t+1.",
    "gex_oi_snapshot": "inferred: open interest through the close of t-1 (OCC publishes OI the next morning), "
                       "priced with session-t data; not documented by SqueezeMetrics",
    "revisions": "historical rows can be revised upstream; versions kept in data/raw/squeezemetrics/versions",
}


def build() -> pd.DataFrame:
    p = RAW / "DIX.csv"
    if not p.exists():
        raise SystemExit(f"{p} missing: run without --build-only first")
    df = parse_csv(p.read_bytes())
    n_dup = int(df.index.duplicated().sum())
    df = df[~df.index.duplicated(keep="last")]
    df = df[["price", "dix", "gex"]].astype("float64")
    df.index.name = "date"
    df.attrs["notes"] = json.dumps(NOTES)
    CLEAN.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CLEAN / "gex_dix_d.parquet")
    print(f"[sqz] wrote gex_dix_d.parquet {df.shape} {df.index.min().date()}..{df.index.max().date()} "
          f"(duplicate dates dropped: {n_dup})")
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--build-only", action="store_true", help="no network; rebuild the clean panel from raw")
    ap.add_argument("--force", action="store_true", help="ignore the 15-minute minimum re-check interval")
    a = ap.parse_args(argv)
    if not a.build_only:
        fetch(force=a.force)
    build()


if __name__ == "__main__":
    sys.exit(main())
