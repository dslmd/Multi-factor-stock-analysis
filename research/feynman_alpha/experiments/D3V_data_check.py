#!/usr/bin/env python3
"""D3V: independent, adversarial check of the D3 data set (CFTC Commitments of Traders).

Inputs (read only): data/clean/cftc_cot_w.parquet, data/clean/cftc_cot_net_w.parquet, data/raw/cftc/*,
                    src/fetch_cftc_cot.py, results/D3_data.json, the French factor dates in data/clean/factors_d.parquet
                    (session calendar). The frozen Yahoo panels are not read: Yahoo data are frozen and not used for
                    new analysis (data-terms audit, 2027-01-02).
Output:             data/private_results/D3V_data_check.json (change with --out). The public results/ copy is a
                    hand-redacted snapshot: the script refuses to write anywhere under results/ or report/.
Offline by default: only cached web responses are used and no request is sent. --online allows requests.
Web responses are cached in --cache-dir (default: <system temp>/d3v_cache) so a re-run sends no new requests;
the update-mode test of the fetcher runs in --work-dir (default: a new temp dir), never in data/.

Independent sources used
  * CFTC Public Reporting Environment (Socrata API, publicreporting.cftc.gov; robots: Crawl-delay 1) - values
  * CFTC weekly report archive (www.cftc.gov/files/dea/cotarchives/...): fixed-width HTML reports - values,
    and their HTTP Last-Modified time stamps (true posting times since the Jan-2018 site migration) - timing
  * CFTC special announcements, press releases, explanatory notes - timing, revisions, back-filled history
Politeness: one process, <= 1 request / 1.1 s per host, generic User-Agent, retries with back-off, cache. Every URL
passes data_terms.check_fetch_allowed() (FINRA is on its do-not-fetch list and is also checked here); refused hosts are
skipped with a note. Wikimedia pages are requested only with the identifying User-Agent from WIKI_USER_AGENT
(data_terms.wiki_user_agent()); without it they are skipped with a note.

    python3 experiments/D3V_data_check.py [--online] [--cache-dir DIR] [--work-dir DIR] [--out FILE] [--skip-update-test]
"""
from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.dont_write_bytecode = True          # importing src/fetch_cftc_cot.py must not create a .pyc in the project

import argparse
import datetime as dt
import email.utils
import hashlib
import html as htmlmod
import importlib.util
import json
import re
import shutil
import tempfile
import time
import traceback
import urllib.parse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
import data_terms  # noqa: E402
from data_terms import DataTermsBlocked, check_fetch_allowed  # noqa: E402

CLEAN = ROOT / "data" / "clean"
RAW = ROOT / "data" / "raw" / "cftc"
RESULTS = ROOT / "results"
OUT_NAME = "D3V_data_check.json"
PUBLIC_DIRS = (ROOT / "results", ROOT / "report")      # hand-redacted public snapshots: never written by this script
# FINRA (finra.org, cdn.finra.org) is do-not-fetch (DATA_LICENSES.md). data_terms.DO_NOT_FETCH lists it since
# 2027-01-02; this copy is a second guard for this script
EXTRA_DO_NOT_FETCH = ("finra.org",)
WIKI_HOSTS = ("wikimedia.org", "wikipedia.org", "mediawiki.org", "wikidata.org")
UA = "research-script/1.0"
SEED = 20270101
ET = "America/New_York"
SOCRATA = "https://publicreporting.cftc.gov/resource/{ds}.json"
DATASETS = {"legacy_fut": "6dca-aqww", "legacy_comb": "jun7-fc8e", "disagg_fut": "72hh-3qpy",
            "disagg_comb": "kh3c-gbw2", "tff_fut": "gpe5-46if", "tff_comb": "yw9f-hn96"}
ARCH = "https://www.cftc.gov/sites/default/files/files/dea/cotarchives/{y}/futures/{stem}{mmddyy}.htm"


# ============================================================================ polite cached web client
def _host_in(host: str, suffixes) -> bool:
    return any(host == s or host.endswith("." + s) for s in suffixes)


def _host_of(url: str) -> str:
    """Host name for the host rules: lower case, without a trailing dot ('en.wikipedia.org.' is en.wikipedia.org)."""
    return (urllib.parse.urlsplit(url).hostname or "").lower().rstrip(".")


def fetch_refusal(url: str) -> str | None:
    """None if the URL may be fetched; otherwise the note recorded instead of a request. The host rules of this script
    apply to the host of the URL that check_fetch_allowed() returns, which is the URL that is sent."""
    try:
        host = _host_of(check_fetch_allowed(url))
    except DataTermsBlocked as e:
        try:
            host = _host_of(url)
        except ValueError:
            host = "?"
        if isinstance(e, data_terms.DataTermsUnsafeURL):
            return f"skipped: URL refused by the data-terms guard ({host})"
        return f"skipped: do-not-fetch host ({host})"
    if _host_in(host, EXTRA_DO_NOT_FETCH):
        return f"skipped: do-not-fetch host ({host}; DATA_LICENSES.md)"
    return None


def _unsafe_location_hook(resp, *args, **kwargs):
    """Session response hook. requests reads the Location of a redirect right after the response hooks, even with
    allow_redirects=False, and raises ValueError or UnicodeDecodeError on one it cannot read (a bracketed host that is
    not an IP address, bytes that are not UTF-8, a bad port). Here data_terms.redirect_target() and
    check_fetch_allowed() read it first: an unsafe Location raises DataTermsBlocked (the response is closed first). A
    do-not-fetch target is left to Web._send, which refuses it with its own note before any request."""
    try:
        nxt = data_terms.redirect_target(resp)
        if nxt:
            try:
                check_fetch_allowed(nxt)
            except data_terms.DataTermsUnsafeURL:
                raise
            except DataTermsBlocked:
                pass
    except DataTermsBlocked:
        resp.close()
        raise
    return resp


class Web:
    def __init__(self, cache_dir: Path, offline: bool = True, min_interval: float = 1.1):
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.offline = offline
        self.min_interval = min_interval
        self.s = requests.Session()
        self.s.hooks["response"].append(_unsafe_location_hook)
        self.s.headers.update({"User-Agent": UA, "Accept-Encoding": "gzip, deflate"})
        self.last: dict[str, float] = {}
        self.n_requests = 0
        self.n_cached = 0
        self.errors: list[dict] = []
        self.skipped: list[dict] = []

    def _key(self, method, url, params):
        return hashlib.sha1(json.dumps([method, url, params], sort_keys=True).encode()).hexdigest()

    def _skip(self, url: str, note: str) -> dict:
        if len(self.skipped) < 200:
            self.skipped.append({"url": url, "note": note})
        return {"url": url, "status": None, "error": note, "skipped": note, "body": b"", "headers": {}}

    def _headers_for(self, url: str):
        """(headers, skip note) for one request: Wikimedia hosts need the identifying User-Agent from WIKI_USER_AGENT."""
        host = _host_of(url)
        if not _host_in(host, WIKI_HOSTS):
            return None, None
        try:
            return {"User-Agent": data_terms.wiki_user_agent()}, None
        except (RuntimeError, SystemExit):
            return None, ("skipped: WIKI_USER_AGENT is not set or not acceptable (the Wikimedia User-Agent policy needs "
                          "an identifying User-Agent with contact details); no request sent")

    def _send(self, method: str, url: str, params, headers):
        """One request. Redirects are followed by hand: every hop passes fetch_refusal(), and the URL that
        check_fetch_allowed() returns is the one sent (query parameters are encoded into it first). A Location that
        cannot be read safely is refused by the session hook (_unsafe_location_hook)."""
        loc_note = "skipped: redirect Location refused by the data-terms guard (redirect target)"
        try:
            u = check_fetch_allowed(data_terms.url_with_params(url, params))
        except DataTermsBlocked:
            return None, "skipped: URL refused by the data-terms guard"
        try:
            r = self.s.request(method, u, headers=headers, timeout=(20, 180), allow_redirects=False)
        except DataTermsBlocked:                          # from the hook: the request was sent, the Location refused
            self.n_requests += 1
            return None, loc_note
        self.n_requests += 1
        for _ in range(5):
            try:
                nxt = data_terms.redirect_target(r)      # built as requests builds it
            except DataTermsBlocked:
                return None, loc_note
            if not nxt:
                return r, None
            note = fetch_refusal(nxt)
            h2, note2 = self._headers_for(nxt)
            if note or note2:
                return None, (note or note2) + " (redirect target)"
            u = check_fetch_allowed(nxt)
            try:
                r = self.s.request("GET" if r.status_code == 303 else method, u, headers=h2, timeout=(20, 180),
                                   allow_redirects=False)
            except DataTermsBlocked:
                self.n_requests += 1
                return None, loc_note
            self.n_requests += 1
        return r, None

    def fetch(self, url: str, method: str = "GET", params: dict | None = None, refresh: bool = False) -> dict:
        refusal = fetch_refusal(url)                     # every URL, before the cache and before any request
        if refusal:
            return self._skip(url, refusal)
        k = self._key(method, url, params)
        mp, bp = self.cache / f"{k}.json", self.cache / f"{k}.body"
        if mp.exists() and not refresh:                  # a cached response sends no request
            m = json.loads(mp.read_text())
            m["body"] = bp.read_bytes() if bp.exists() else b""
            self.n_cached += 1
            return m
        if self.offline:
            return {"url": url, "status": None, "error": "offline and not cached", "body": b"", "headers": {}}
        headers, note = self._headers_for(url)
        if note:
            return self._skip(url, note)
        host = _host_of(url)
        err = None
        for k2 in range(5):
            wait = self.min_interval - (time.monotonic() - self.last.get(host, 0.0))
            if wait > 0:
                time.sleep(wait)
            self.last[host] = time.monotonic()
            try:
                r, note = self._send(method, url, params, headers)
            except requests.exceptions.ProxyError as e:      # egress-proxy policy denial (403/407): never retried
                err = repr(e)
                break
            except requests.RequestException as e:
                err = repr(e)
                time.sleep(min(2 ** (k2 + 1), 30))
                continue
            if note:
                return self._skip(url, note)
            if r.status_code in (429, 500, 502, 503, 504):
                ra = r.headers.get("Retry-After", "")
                err = f"HTTP {r.status_code}"
                time.sleep(int(ra) if ra.isdigit() else min(2 ** (k2 + 1), 30))
                continue
            m = {"url": url, "final_url": r.url, "method": method, "params": params, "status": r.status_code,
                 "headers": {h: r.headers.get(h) for h in ("Last-Modified", "ETag", "Content-Type", "Date")},
                 "fetched_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
            mp.write_text(json.dumps(m))
            if method == "GET":
                bp.write_bytes(r.content)
            m["body"] = r.content if method == "GET" else b""
            return m
        self.errors.append({"url": url, "error": err})
        return {"url": url, "status": None, "error": err, "body": b"", "headers": {}}

    def text(self, url: str, **kw) -> str:
        r = self.fetch(url, **kw)
        return r["body"].decode("utf-8", errors="replace") if r.get("status") == 200 else ""


def html_text(s: str) -> str:
    s = re.sub(r"(?s)<script.*?</script>|<style.*?</style>", " ", s)
    s = htmlmod.unescape(re.sub(r"<[^>]+>", " ", s))
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2014", "-").replace("\u2013", "-").replace("\xa0", " ")
    return re.sub(r"\s+", " ", s)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\u2019", "'").replace("\u2014", "-").replace("\u2013", "-")).strip().lower()


def check(cid: str, what: str, verdict: str, detail: str, **extra) -> dict:
    d = {"id": cid, "what": what, "verdict": verdict, "detail": detail}
    d.update(extra)
    return d


# ============================================================================ load
def load():
    L = pd.read_parquet(CLEAN / "cftc_cot_w.parquet")
    W = pd.read_parquet(CLEAN / "cftc_cot_net_w.parquet")
    d3 = json.loads((RESULTS / "D3_data.json").read_text())
    return L, W, d3


def _easter(y: int) -> dt.date:
    """Gregorian Easter Sunday (anonymous Gregorian algorithm)."""
    a, b, c = y % 19, y // 100, y % 100
    d, e = divmod(b, 4)
    g = (b - (b + 8) // 25 + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month, day = divmod(h + l_ - 7 * m + 114, 31)
    return dt.date(y, month, day + 1)


def nyse_rule_sessions(start, end) -> pd.DatetimeIndex:
    """Weekdays minus the regular NYSE holidays (rules only, no special closures). Used only after the last date of
    the French factor file."""
    def nth(y, m, wd, n):
        d = dt.date(y, m, 1)
        while d.weekday() != wd:
            d += dt.timedelta(days=1)
        return d + dt.timedelta(days=7 * (n - 1))

    def last(y, m, wd):
        d = dt.date(y, m + 1, 1) - dt.timedelta(days=1)
        while d.weekday() != wd:
            d -= dt.timedelta(days=1)
        return d

    start, end = pd.Timestamp(start), pd.Timestamp(end)
    hol = set()
    for y in range(start.year - 1, end.year + 2):
        fixed = [dt.date(y, 1, 1), dt.date(y, 7, 4), dt.date(y, 12, 25)] + ([dt.date(y, 6, 19)] if y >= 2022 else [])
        for d in fixed:
            if d.weekday() == 6:
                hol.add(d + dt.timedelta(days=1))
            elif d.weekday() == 5:
                if (d.month, d.day) != (1, 1):       # a Saturday New Year's Day is not made up on Friday
                    hol.add(d - dt.timedelta(days=1))
            else:
                hol.add(d)
        hol |= {nth(y, 1, 0, 3), nth(y, 2, 0, 3), _easter(y) - dt.timedelta(days=2), last(y, 5, 0), nth(y, 9, 0, 1),
                nth(y, 11, 3, 4)}
    days = pd.bdate_range(start, end)
    return days[~days.isin(pd.DatetimeIndex(sorted(hol)))]


def sessions_independent() -> pd.DatetimeIndex:
    """NYSE sessions: the French daily factor file (CRSP dates), then NYSE holiday rules after its last date. The Yahoo
    panels used for this before 2027-01-02 are not read: Yahoo data are frozen and not used for new analysis."""
    idx = pd.DatetimeIndex([])
    p = CLEAN / "factors_d.parquet"
    if p.exists():
        s = pd.read_parquet(p, columns=["MKT"])["MKT"].dropna()
        idx = idx.union(pd.DatetimeIndex(s.index).normalize())
    start = (idx.max() + pd.Timedelta(days=1)) if len(idx) else pd.Timestamp("1980-01-01")
    idx = idx.union(nyse_rule_sessions(start, "2027-12-31"))
    return idx[(idx.dayofweek < 5) & (idx >= "1980-01-01")]


# ============================================================================ A. structure
def structural_checks(L: pd.DataFrame, W: pd.DataFrame, sess: pd.DatetimeIndex) -> tuple[list, dict]:
    out, det = [], {}
    Lr = L.reset_index()
    dup = int(Lr.duplicated(["report", "code", "report_date"]).sum())
    tz = str(L["release_dt_et"].dt.tz)
    hm = L["release_dt_et"].dt.strftime("%H:%M").value_counts().to_dict()
    same_day = bool((L["release_dt_et"].dt.tz_localize(None).dt.normalize() == L["release_date"]).all())
    rel_after = bool((L["release_date"] > L.index).all())
    av_after = bool((L["avail_date"] > L["release_date"]).all())
    avc_ge = bool((L["avail_close"] >= L["release_date"]).all())
    cal = Lr.drop_duplicates("report_date").set_index("report_date")[["release_date", "avail_close", "avail_date"]]
    s_max = sess.max()
    inside = cal[cal["avail_date"] <= s_max]
    not_sess = inside[~inside["avail_date"].isin(sess)]
    # no session strictly between release_date and avail_date
    pos_rel = sess.searchsorted(inside["release_date"], side="right")
    pos_av = sess.searchsorted(inside["avail_date"], side="left")
    skipped = inside[pos_av > pos_rel]
    det["long"] = {"shape": list(L.shape), "duplicate_keys": dup, "release_dt_tz": tz, "release_time_counts": hm,
                   "release_dt_date_eq_release_date": same_day, "release_after_report": rel_after,
                   "avail_after_release": av_after, "avail_close_ge_release": avc_ge,
                   "avail_date_not_a_session": [str(d.date()) for d in not_sess["avail_date"]][:20],
                   "avail_date_skips_a_session": [str(d.date()) for d in skipped.index][:20],
                   "independent_session_calendar_last": str(s_max.date())}
    ok = dup == 0 and tz == ET and list(hm) == ["15:30"] and same_day and rel_after and av_after and avc_ge \
        and len(not_sess) == 0 and len(skipped) == 0
    out.append(check("A1_long_structure", "long table keys, time zone, release/availability ordering, session calendar",
                     "pass" if ok else "fail",
                     f"{L.shape[0]:,} rows, duplicate (report, code, report_date) keys: {dup}; release_dt_et tz {tz}, "
                     f"all at {list(hm)}; release > report_date: {rel_after}; avail_date > release_date: {av_after}; "
                     f"avail_date is an NYSE session on an independent calendar (French/CRSP factor dates, then NYSE holiday rules; to {s_max.date()}; "
                     "the Yahoo session dates are not read: Yahoo data are frozen and not used for new analysis) "
                     f"for all but {len(not_sess)} dates; no session skipped between release and avail_date: "
                     f"{len(skipped) == 0}."))
    # wide
    wcols = [c for c in W.columns if c.endswith("_net_oi")]
    ocols = [c for c in W.columns if c.endswith("_oi") and not c.endswith("_net_oi")]
    vals = W[wcols].stack()
    rng = (float(vals.min()), float(vals.max()))
    neg_oi = int((W[ocols] <= 0).sum().sum())
    j = W.reset_index()[["avail_date", "report_date", "release_date"]].merge(
        cal.reset_index(), on="report_date", how="left", suffixes=("", "_long"))
    cons = bool((j["release_date"] == j["release_date_long"]).all() and (j["avail_date"] == j["avail_date_long"]).all())
    det["wide"] = {"shape": list(W.shape), "index_unique": bool(W.index.is_unique),
                   "index_monotonic": bool(W.index.is_monotonic_increasing), "net_oi_range": rng,
                   "oi_nonpositive_cells": neg_oi, "consistent_with_long_calendar": cons,
                   "n_net_oi_columns": len(wcols)}
    ok = W.index.is_unique and W.index.is_monotonic_increasing and -1 <= rng[0] and rng[1] <= 1 and neg_oi == 0 and cons
    out.append(check("A2_wide_structure", "headline panel index, value ranges, consistency with the long-table calendar",
                     "pass" if ok else "fail",
                     f"{W.shape}; avail_date index unique and increasing; net/OI range [{rng[0]:.4f}, {rng[1]:.4f}]; "
                     f"OI columns all > 0: {neg_oi == 0}; every row's report_date/release_date/avail_date equals the long "
                     f"table calendar: {cons}."))
    return out, det


# ============================================================================ B. Socrata spot checks
FIELDMAP = {
    "legacy": {"oi": "open_interest_all", "nc_long": "noncomm_positions_long_all", "nc_short": "noncomm_positions_short_all",
               "nc_spread": "noncomm_postions_spread_all", "comm_long": "comm_positions_long_all",
               "comm_short": "comm_positions_short_all", "totrept_long": "tot_rept_positions_long_all",
               "totrept_short": "tot_rept_positions_short", "nonrept_long": "nonrept_positions_long_all",
               "nonrept_short": "nonrept_positions_short_all", "tr_total": "traders_tot_all",
               "tr_nc_long": "traders_noncomm_long_all", "tr_nc_short": "traders_noncomm_short_all",
               "tr_nc_spread": "traders_noncomm_spread_all", "tr_comm_long": "traders_comm_long_all",
               "tr_comm_short": "traders_comm_short_all", "tr_totrept_long": "traders_tot_rept_long_all",
               "tr_totrept_short": "traders_tot_rept_short_all"},
    "disagg": {"oi": "open_interest_all", "pm_long": "prod_merc_positions_long", "pm_short": "prod_merc_positions_short",
               "swap_long": "swap_positions_long_all", "swap_short": "swap__positions_short_all",
               "swap_spread": "swap__positions_spread_all", "mm_long": "m_money_positions_long_all",
               "mm_short": "m_money_positions_short_all", "mm_spread": "m_money_positions_spread",
               "oth_long": "other_rept_positions_long", "oth_short": "other_rept_positions_short",
               "oth_spread": "other_rept_positions_spread", "totrept_long": "tot_rept_positions_long_all",
               "totrept_short": "tot_rept_positions_short", "nonrept_long": "nonrept_positions_long_all",
               "nonrept_short": "nonrept_positions_short_all", "tr_total": "traders_tot_all",
               "tr_pm_long": "traders_prod_merc_long_all", "tr_pm_short": "traders_prod_merc_short_all",
               "tr_swap_long": "traders_swap_long_all", "tr_swap_short": "traders_swap_short_all",
               "tr_swap_spread": "traders_swap_spread_all", "tr_mm_long": "traders_m_money_long_all",
               "tr_mm_short": "traders_m_money_short_all", "tr_mm_spread": "traders_m_money_spread_all",
               "tr_oth_long": "traders_other_rept_long_all", "tr_oth_short": "traders_other_rept_short",
               "tr_oth_spread": "traders_other_rept_spread"},
    "tff": {"oi": "open_interest_all", "dealer_long": "dealer_positions_long_all", "dealer_short": "dealer_positions_short_all",
            "dealer_spread": "dealer_positions_spread_all", "am_long": "asset_mgr_positions_long",
            "am_short": "asset_mgr_positions_short", "am_spread": "asset_mgr_positions_spread",
            "lev_long": "lev_money_positions_long", "lev_short": "lev_money_positions_short",
            "lev_spread": "lev_money_positions_spread", "oth_long": "other_rept_positions_long",
            "oth_short": "other_rept_positions_short", "oth_spread": "other_rept_positions_spread",
            "totrept_long": "tot_rept_positions_long_all", "totrept_short": "tot_rept_positions_short",
            "nonrept_long": "nonrept_positions_long_all", "nonrept_short": "nonrept_positions_short_all",
            "tr_total": "traders_tot_all", "tr_dealer_long": "traders_dealer_long_all",
            "tr_dealer_short": "traders_dealer_short_all", "tr_dealer_spread": "traders_dealer_spread_all",
            "tr_am_long": "traders_asset_mgr_long_all", "tr_am_short": "traders_asset_mgr_short_all",
            "tr_am_spread": "traders_asset_mgr_spread", "tr_lev_long": "traders_lev_money_long_all",
            "tr_lev_short": "traders_lev_money_short_all", "tr_lev_spread": "traders_lev_money_spread",
            "tr_oth_long": "traders_other_rept_long_all", "tr_oth_short": "traders_other_rept_short",
            "tr_oth_spread": "traders_other_rept_spread"},
}
CONC = {"conc_gross4_long": "conc_gross_le_4_tdr_long", "conc_gross4_short": "conc_gross_le_4_tdr_short",
        "conc_gross8_long": "conc_gross_le_8_tdr_long", "conc_gross8_short": "conc_gross_le_8_tdr_short",
        "conc_net4_long": "conc_net_le_4_tdr_long_all", "conc_net4_short": "conc_net_le_4_tdr_short_all",
        "conc_net8_long": "conc_net_le_8_tdr_long_all", "conc_net8_short": "conc_net_le_8_tdr_short_all"}


def socrata_rows(web: Web, fam: str, pairs: list[tuple[str, pd.Timestamp]]) -> pd.DataFrame:
    """Rows of the family's PRE dataset for the given (code, date) pairs (queried as code-set x date-set)."""
    codes = sorted({c for c, _ in pairs})
    dates = sorted({d for _, d in pairs})
    out = []
    for i in range(0, len(dates), 40):
        ds = dates[i:i + 40]
        where = ("cftc_contract_market_code in (" + ",".join(f"'{c}'" for c in codes) + ") AND "
                 "report_date_as_yyyy_mm_dd in (" + ",".join(f"'{d:%Y-%m-%d}T00:00:00.000'" for d in ds) + ")")
        r = web.fetch(SOCRATA.format(ds=DATASETS[fam]), params={"$where": where, "$limit": "50000"})
        if r.get("status") != 200:
            raise RuntimeError(f"Socrata {fam}: {r.get('status')} {r.get('error')} {r['body'][:200]!r}")
        out += json.loads(r["body"])
    df = pd.DataFrame(out)
    if len(df):
        df["code"] = df["cftc_contract_market_code"].str.strip()
        df["report_date"] = pd.to_datetime(df["report_date_as_yyyy_mm_dd"].str[:10])
    return df


def compare_rows(L: pd.DataFrame, fam: str, pairs, soc: pd.DataFrame) -> dict:
    kind = fam.split("_")[0]
    fmap = dict(FIELDMAP[kind])
    fmap.update(CONC)
    Lr = L[L["report"] == fam].reset_index().set_index(["code", "report_date"])
    S = soc.set_index(["code", "report_date"]) if len(soc) else pd.DataFrame()
    n_val = n_eq = 0
    mism, missing = [], []
    for c, d in pairs:
        if (c, d) not in S.index:
            missing.append(f"{c}@{d.date()}")
            continue
        a = Lr.loc[(c, d)]
        b = S.loc[(c, d)]
        if isinstance(b, pd.DataFrame):
            b = b.iloc[0]
        for ours, theirs in fmap.items():
            x = a.get(ours)
            y = pd.to_numeric(b.get(theirs), errors="coerce") if theirs in b.index else np.nan
            n_val += 1
            tol = 0.051 if ours.startswith("conc") else 1e-9
            if (pd.isna(x) and pd.isna(y)) or (pd.notna(x) and pd.notna(y) and abs(float(x) - float(y)) <= tol):
                n_eq += 1
            else:
                mism.append({"code": c, "date": str(d.date()), "field": ours, "ours": None if pd.isna(x) else float(x),
                             "pre": None if pd.isna(y) else float(y)})
    return {"rows_sampled": len(pairs), "rows_found_in_pre": len(pairs) - len(missing), "rows_missing_in_pre": missing,
            "values_compared": n_val, "values_equal": n_eq, "mismatches": mism[:40], "n_mismatches": len(mism)}


def sample_pairs(L: pd.DataFrame, fam: str, n: int, rng: np.random.Generator) -> list:
    x = L[L["report"] == fam].reset_index()[["code", "report_date"]].drop_duplicates()
    x = x.sort_values("report_date").reset_index(drop=True)
    buckets = np.array_split(np.arange(len(x)), 5)              # stratify over time
    take = []
    for b in buckets:
        k = int(np.ceil(n / 5))
        take += list(rng.choice(b, size=min(k, len(b)), replace=False))
    x = x.loc[sorted(take)[:n] if len(take) > n else sorted(take)]
    return [(r.code, r.report_date) for r in x.itertuples()]


def spot_checks_pre(web: Web, L: pd.DataFrame, rng) -> tuple[list, dict]:
    det, out = {}, []
    for fam in DATASETS:
        pairs = sample_pairs(L, fam, 25, rng)
        soc = socrata_rows(web, fam, pairs)
        det[fam] = compare_rows(L, fam, pairs, soc)
    tot_v = sum(v["values_compared"] for v in det.values())
    tot_e = sum(v["values_equal"] for v in det.values())
    rows = sum(v["rows_found_in_pre"] for v in det.values())
    miss = sum(len(v["rows_missing_in_pre"]) for v in det.values())
    verdict = "pass" if tot_v and tot_e == tot_v and miss == 0 else ("minor_issue" if tot_e / max(tot_v, 1) > 0.995 else "fail")
    out.append(check("B1_values_vs_CFTC_PRE_api", "25 random rows per report family (150 rows, all position, trader-count "
                     "and concentration fields) vs the CFTC Public Reporting Environment (Socrata API)", verdict,
                     f"{rows}/150 rows found, {tot_e:,}/{tot_v:,} values identical "
                     + "; ".join(f"{f}: {v['values_equal']}/{v['values_compared']}" for f, v in det.items())
                     + ". The PRE is a separately built CFTC database (same agency, same latest vintage), so this checks "
                       "download, parsing, column mapping and date handling, not the CFTC's own numbers."))
    return out, det


def coverage_vs_pre(web: Web, L: pd.DataFrame) -> tuple[list, dict]:
    """Per code: row count / first / last in the long table vs the PRE (one grouped query per family)."""
    det, bad = {}, []
    codes = sorted(L["code"].astype(str).unique())
    for fam, ds in DATASETS.items():
        where = "cftc_contract_market_code in (" + ",".join(f"'{c}'" for c in codes) + ")"
        r = web.fetch(SOCRATA.format(ds=ds), params={
            "$select": "cftc_contract_market_code, count(*) as n, min(report_date_as_yyyy_mm_dd) as first, "
                       "max(report_date_as_yyyy_mm_dd) as last",
            "$where": where, "$group": "cftc_contract_market_code", "$limit": "1000"})
        pre = pd.DataFrame(json.loads(r["body"])) if r.get("status") == 200 else pd.DataFrame()
        ours = (L[L["report"] == fam].reset_index().groupby("code", observed=True)["report_date"]
                .agg(n="nunique", first="min", last="max"))
        rows = []
        if len(pre):
            pre["code"] = pre["cftc_contract_market_code"].str.strip()
            pre = pre.set_index("code")
            for c in sorted(set(ours.index) | set(pre.index)):
                a = ours.loc[c] if c in ours.index else None
                b = pre.loc[c] if c in pre.index else None
                row = {"code": c, "n_ours": None if a is None else int(a["n"]),
                       "n_pre": None if b is None else int(b["n"]),
                       "first_ours": None if a is None else str(a["first"].date()),
                       "first_pre": None if b is None else str(b["first"])[:10],
                       "last_ours": None if a is None else str(a["last"].date()),
                       "last_pre": None if b is None else str(b["last"])[:10]}
                row["match"] = (row["n_ours"] == row["n_pre"] and row["first_ours"] == row["first_pre"]
                                and row["last_ours"] == row["last_pre"])
                rows.append(row)
                if not row["match"]:
                    bad.append({"report": fam, **row})
        det[fam] = {"codes_compared": len(rows), "codes_matching": sum(r["match"] for r in rows)}
    tot = sum(v["codes_compared"] for v in det.values())
    ok = sum(v["codes_matching"] for v in det.values())
    out = [check("B2_coverage_vs_CFTC_PRE", "per contract code and report family: number of report dates, first and last "
                 "date vs the CFTC PRE (completeness, gaps, truncation)", "pass" if ok == tot and tot else
                 ("minor_issue" if tot and ok / tot > 0.97 else "fail"),
                 f"{ok}/{tot} (family, code) series have the same row count and first/last date as the PRE."
                 + (f" Differences: {bad[:8]}" if bad else ""))]
    det["differences"] = bad
    return out, det


# ---------------------------------------------------------------------------- headline panel recomputation
def spec_components(mkt: str, d: pd.Timestamp):
    """Independent re-statement of which contracts make up each headline market and their E-mini-unit weights.
    Returns (list of (code, weight)), 'priority' list for plain markets, or None."""
    if mkt == "SP500":
        return [("13874+", 1.0)] if d >= pd.Timestamp("2010-06-15") else \
            [("138741", 10.0 if d < pd.Timestamp("1997-11-01") else 5.0), ("13874A", 1.0)]
    if mkt == "NDX":
        return [("20974+", 1.0)] if d >= pd.Timestamp("2010-06-15") else [("209741", 5.0), ("209742", 1.0)]
    if mkt == "DJIA":
        return [("12460+", 1.0)] if d >= pd.Timestamp("2010-06-15") else [("124601", 2.0), ("124603", 1.0)]
    if mkt == "RUT":
        return [("239741", 10.0), ("239742", 2.0 if d < pd.Timestamp("2010-01-01") else 1.0),
                ("23977A", 2.0 if d < pd.Timestamp("2016-12-01") else 1.0), ("239777", 10.0)]
    return None


PLAIN = {"SP400": ["33874A"], "VIX": ["1170E1"], "UST2Y": ["042601"], "UST5Y": ["044601"], "UST10Y": ["043602"],
         "ULTRA10Y": ["043607"], "USTBOND": ["020601"], "ULTRABOND": ["020604"], "EUR": ["099741"], "JPY": ["097741"],
         "GBP": ["096742", "096741"], "CHF": ["092741"], "CAD": ["090741"], "AUD": ["232741"], "MXN": ["095741"],
         "NZD": ["112741"], "DXY": ["098662", "098661"], "BTC": ["133741"], "ETH": ["146021"], "SOL": ["177741"],
         "XRP": ["176740"], "GOLD": ["088691"], "SILVER": ["084691"], "COPPER": ["085692", "085691"], "WTI": ["067651"],
         "NATGAS": ["023651"]}
CAT = {"nc": ("legacy_fut", "nc"), "comm": ("legacy_fut", "comm"), "smallspec": ("legacy_fut", "nonrept"),
       "lev": ("tff_fut", "lev"), "am": ("tff_fut", "am"), "dealer": ("tff_fut", "dealer"),
       "mm": ("disagg_fut", "mm"), "pm": ("disagg_fut", "pm"), "swap": ("disagg_fut", "swap")}
FIN_MKTS = {"SP500", "NDX", "DJIA", "RUT", "SP400", "VIX", "UST2Y", "UST5Y", "UST10Y", "ULTRA10Y", "USTBOND", "ULTRABOND",
            "EUR", "JPY", "GBP", "CHF", "CAD", "AUD", "MXN", "NZD", "DXY", "BTC", "ETH", "SOL", "XRP"}
PER_MARKET = 20


def cat_of(mkt: str, cat: str) -> tuple[str, str]:
    if cat == "othrept":                                  # 'other reportables': TFF for financials, disaggregated otherwise
        return ("tff_fut", "oth") if mkt in FIN_MKTS else ("disagg_fut", "oth")
    return CAT[cat]


def recompute_headline(web: Web, L: pd.DataFrame, W: pd.DataFrame, rng) -> tuple[list, dict]:
    """PER_MARKET random cells for every market of the headline panel (random category column, random date), plus the
    cells behind the 6 largest week-on-week jumps, recomputed from PRE positions."""
    cells = []
    cols = [c for c in W.columns if c.endswith("_net_oi")]
    by_mkt: dict[str, list] = {}
    for c in cols:
        by_mkt.setdefault(c[:-len("_net_oi")].rsplit("_", 1)[0], []).append(c)
    for mkt in sorted(by_mkt):
        mc = by_mkt[mkt]
        stacked = W[mc].stack().dropna()                  # (avail_date, column) -> value (pandas 3 keeps NaN in stack)
        take = rng.choice(len(stacked), size=min(PER_MARKET, len(stacked)), replace=False)
        for i in sorted(take):
            (ad, c), v = stacked.index[i], stacked.iloc[i]
            cat = c[:-len("_net_oi")].rsplit("_", 1)[1]
            cells.append((c, mkt, cat, ad, pd.Timestamp(W.loc[ad, "report_date"]), float(v)))
    # plus the cells behind the 6 largest week-on-week jumps (outliers must be as published, not parsing errors)
    dd = W[cols].diff().abs().stack().dropna().sort_values(ascending=False)
    for (ad, c), _ in dd.head(6).items():
        mkt, cat = c[:-len("_net_oi")].rsplit("_", 1)
        cells.append((c, mkt, cat, ad, pd.Timestamp(W.loc[ad, "report_date"]), float(W.loc[ad, c])))
    # which (family, code, date) are needed
    need: dict[str, set] = {}
    plan = []
    for c, mkt, cat, ad, rd, v in cells:
        fam, pfx = cat_of(mkt, cat)
        comps = spec_components(mkt, rd)
        if comps is None:
            comps = [(code, 1.0) for code in PLAIN[mkt]]
            mode = "priority"
        else:
            mode = "sum"
        for code, _ in comps:
            need.setdefault(fam, set()).add((code, rd))
        plan.append((c, mkt, cat, ad, rd, v, fam, pfx, comps, mode))
    soc = {fam: socrata_rows(web, fam, sorted(pairs)) for fam, pairs in need.items()}
    res = []
    for c, mkt, cat, ad, rd, v, fam, pfx, comps, mode in plan:
        S = soc[fam].set_index(["code", "report_date"]) if len(soc[fam]) else pd.DataFrame()
        kind = fam.split("_")[0]
        fl = FIELDMAP[kind][f"{pfx}_long"]
        fs = FIELDMAP[kind][f"{pfx}_short"]
        tot_l = tot_s = tot_oi = 0.0
        found = False
        for code, w in comps:
            if (code, rd) in S.index:
                b = S.loc[(code, rd)]
                b = b.iloc[0] if isinstance(b, pd.DataFrame) else b
                tot_l += w * float(b[fl])
                tot_s += w * float(b[fs])
                tot_oi += w * float(b["open_interest_all"])
                found = True
                if mode == "priority":
                    break
        mine = (tot_l - tot_s) / tot_oi if found and tot_oi > 0 else np.nan
        res.append({"column": c, "avail_date": str(ad.date()), "report_date": str(rd.date()), "panel": round(v, 8),
                    "recomputed_from_pre": None if pd.isna(mine) else round(mine, 8),
                    "abs_diff": None if pd.isna(mine) else float(abs(mine - v)), "components": [x for x, _ in comps]})
    ok = [r for r in res if r["abs_diff"] is not None and r["abs_diff"] < 1e-6]
    per = pd.DataFrame(res).assign(ok=lambda x: x["abs_diff"].fillna(1) < 1e-6,
                                   mkt=lambda x: x["column"].str.rsplit("_", n=3).str[0])
    per_m = per.groupby("mkt")["ok"].agg(["sum", "count"])
    bad = [r for r in res if not (r["abs_diff"] is not None and r["abs_diff"] < 1e-6)]
    out = [check("B3_headline_panel_recomputed", f"{PER_MARKET} random cells per market of cftc_cot_net_w ({len(per_m)} markets, "
                 "all category columns incl. other-reportables) + the cells behind the 6 largest weekly jumps, recomputed from "
                 "PRE (Socrata) positions with an independently written splice/weight specification",
                 "pass" if len(ok) == len(res) else ("minor_issue" if len(ok) >= 0.99 * len(res) else "fail"),
                 f"{len(ok)}/{len(res)} cells agree to < 1e-6 (max diff {max((r['abs_diff'] or 0) for r in res):.2e}); "
                 f"min cells per market {int(per_m['count'].min())}; markets with any disagreement: "
                 f"{sorted(per_m.index[per_m['sum'] < per_m['count']])}." + (f" Examples: {bad[:4]}" if bad else ""))]
    return out, {"n_cells": len(res), "per_market": {k: f"{int(v['sum'])}/{int(v['count'])}" for k, v in per_m.iterrows()},
                 "disagreements": bad[:30], "cells_sample": res[:40] + res[-6:]}


def oi_units_check_wrapped(web: Web, W: pd.DataFrame) -> tuple[list, dict]:
    det = oi_units_check(web, W)
    out = [check("B4_headline_oi_units", "SP500_oi / NDX_oi / DJIA_oi (E-mini units) vs the PRE's consolidated open "
                 "interest, which is in big-contract units until 2023-04-25 (x5 / x5 / x2) and in E-mini units afterwards",
                 "pass" if det["all_match"] else "fail",
                 f"{sum(abs(r['ratio'] - r['expected_factor']) < 1e-6 for r in det['rows'])}/{len(det['rows'])} dates have "
                 "exactly the expected ratio (unit switch between 2023-04-25 and 2023-05-02 confirmed).")]
    return out, det


def oi_units_check(web: Web, W: pd.DataFrame) -> dict:
    """SP500_oi / NDX_oi / DJIA_oi in E-mini units vs PRE consolidated OI (x5 / x5 / x2 until 2023-04-25)."""
    dates = [pd.Timestamp(x) for x in ("2012-03-06", "2016-09-13", "2020-03-17", "2023-04-25", "2023-05-02", "2026-12-21")]
    rows = socrata_rows(web, "legacy_fut", [(c, d) for c in ("13874+", "20974+", "12460+") for d in dates])
    S = rows.set_index(["code", "report_date"])
    res = []
    for mkt, code, f in (("SP500", "13874+", 5.0), ("NDX", "20974+", 5.0), ("DJIA", "12460+", 2.0)):
        for d in dates:
            wv = W[W["report_date"] == d][f"{mkt}_oi"]
            if not len(wv) or (code, d) not in S.index:
                continue
            pre_oi = float(S.loc[(code, d), "open_interest_all"])
            factor = f if d < pd.Timestamp("2023-05-01") else 1.0
            res.append({"market": mkt, "report_date": str(d.date()), "panel_oi": float(wv.iloc[0]), "pre_oi": pre_oi,
                        "expected_factor": factor, "ratio": round(float(wv.iloc[0]) / pre_oi, 6)})
    return {"rows": res, "all_match": all(abs(r["ratio"] - r["expected_factor"]) < 1e-6 for r in res)}


# ============================================================================ C. weekly archive reports (official documents)
def parse_tff_html(txt: str) -> dict:
    out = {}
    for m in re.finditer(r"CFTC Code #(\S+)\s+Open Interest is\s+([\d,]+)\s*\n\s*Positions\s*\n([^\n]*)", txt):
        nums = [float(x.replace(",", "")) for x in re.findall(r"-?[\d,]+", m.group(3))]
        if len(nums) == 14:
            keys = ["dealer_long", "dealer_short", "dealer_spread", "am_long", "am_short", "am_spread", "lev_long",
                    "lev_short", "lev_spread", "oth_long", "oth_short", "oth_spread", "nonrept_long", "nonrept_short"]
            d = dict(zip(keys, nums))
            d["oi"] = float(m.group(2).replace(",", ""))
            out[m.group(1).strip()] = d
    return out


def parse_legacy_html(txt: str) -> dict:
    out = {}
    for m in re.finditer(r"Code-(\S+)\s*\n(?:.*\n){1,12}?All\s*:\s*([\d,]+):([^:\n]*):([^\n]*)", txt):
        nums = [float(x.replace(",", "")) for x in re.findall(r"-?[\d,]+", m.group(3))]
        nr = [float(x.replace(",", "")) for x in re.findall(r"-?[\d,]+", m.group(4))]
        if len(nums) == 7 and len(nr) == 2:
            keys = ["nc_long", "nc_short", "nc_spread", "comm_long", "comm_short", "totrept_long", "totrept_short"]
            d = dict(zip(keys, nums))
            d.update({"oi": float(m.group(2).replace(",", "")), "nonrept_long": nr[0], "nonrept_short": nr[1]})
            out[m.group(1).strip()] = d
    return out


def archive_checks(web: Web, L: pd.DataFrame, rng) -> tuple[list, dict]:
    Lr = L.reset_index()
    tff_dates = sorted(Lr.loc[(Lr["report"] == "tff_fut") & (Lr["report_date"] >= "2011-01-01"), "report_date"].unique())
    leg_old = sorted(Lr.loc[(Lr["report"] == "legacy_fut") & (Lr["report_date"] >= "2004-01-01")
                            & (Lr["report_date"] < "2011-01-01"), "report_date"].unique())
    pick = sorted(set(pd.Timestamp(x) for x in rng.choice(tff_dates, size=10, replace=False)) |
                  {pd.Timestamp("2026-12-16"), pd.Timestamp("2019-03-26")})
    pick_old = sorted(pd.Timestamp(x) for x in rng.choice(leg_old, size=3, replace=False))
    res, n_val, n_eq, mism = [], 0, 0, []
    codes = set(L["code"].astype(str))
    for d in pick + pick_old:
        for stem, fam, parser in (("financial_lf", "tff_fut", parse_tff_html), ("deacmelf", "legacy_fut", parse_legacy_html)):
            if fam == "tff_fut" and d < pd.Timestamp("2011-01-01"):
                continue
            url = ARCH.format(y=d.year, stem=stem, mmddyy=d.strftime("%m%d%y"))
            r = web.fetch(url)
            if r.get("status") != 200:
                res.append({"url": url, "status": r.get("status")})
                continue
            txt = htmlmod.unescape(r["body"].decode("latin-1"))
            parsed = parser(txt)
            ours = Lr[(Lr["report"] == fam) & (Lr["report_date"] == d)].set_index("code")
            k = 0
            for code, vals in parsed.items():
                if code not in codes or code not in ours.index:
                    continue
                k += 1
                for f, v in vals.items():
                    n_val += 1
                    x = ours.loc[code, f]
                    if pd.notna(x) and abs(float(x) - v) < 0.5:
                        n_eq += 1
                    else:
                        mism.append({"date": str(d.date()), "report": fam, "code": code, "field": f, "ours": x, "archive": v})
            res.append({"url": url, "status": 200, "codes_compared": k, "last_modified": r["headers"].get("Last-Modified")})
    out = [check("C1_values_vs_weekly_archive_reports", "positions of every data-set contract found in the official weekly "
                 "HTML reports (TFF futures-only and legacy CME futures-only long format) for 15 random report dates",
                 "pass" if n_val and n_eq == n_val else ("minor_issue" if n_val and n_eq / n_val > 0.995 else "fail"),
                 f"{n_eq:,}/{n_val:,} values identical over {sum(1 for x in res if x.get('status') == 200)} report pages "
                 f"({sum(x.get('codes_compared', 0) for x in res)} contract blocks)."
                 + (f" Mismatches: {mism[:6]}" if mism else ""))]
    return out, {"pages": res, "values_compared": n_val, "values_equal": n_eq, "mismatches": mism[:30]}


# ============================================================================ D. timing
def lm_et(s: str | None):
    if not s:
        return None
    t = email.utils.parsedate_to_datetime(s)
    return pd.Timestamp(t).tz_convert(ET)


def last_modified_scan(web: Web, L: pd.DataFrame) -> tuple[list, dict]:
    """HTTP Last-Modified of the weekly TFF archive page of every report date since the Jan-2018 site migration
    (files older than that carry the migration time stamp 2018-01-17) vs the D3 release_dt_et."""
    cal = (L.reset_index().drop_duplicates("report_date").set_index("report_date")
           [["release_date", "release_dt_et", "release_rule", "avail_close", "avail_date"]])
    dates = cal.index[cal.index >= "2018-01-16"]
    rows = []
    for d in dates:
        url = ARCH.format(y=d.year, stem="financial_lf", mmddyy=d.strftime("%m%d%y"))
        r = web.fetch(url, method="HEAD")
        status = r.get("status")
        if status != 200:                       # look for the real file name on the viewable page of that date
            vw = web.fetch(f"https://www.cftc.gov/MarketReports/CommitmentsofTraders/HistoricalViewable/cot{d:%m%d%y}")
            m = re.search(r'href="([^"]*futures/financial_lf\d{6}\.htm)"', vw["body"].decode("utf-8", "replace")) \
                if vw.get("status") == 200 else None
            if m:
                u2 = urllib.parse.urljoin("https://www.cftc.gov/", m.group(1))
                u2 = u2.replace("https://www.cftc.gov/files/dea/", "https://www.cftc.gov/sites/default/files/files/dea/")
                r = web.fetch(u2, method="HEAD")
                status, url = r.get("status"), u2
        t = lm_et(r["headers"].get("Last-Modified")) if status == 200 else None
        rel = cal.loc[d, "release_dt_et"]
        if t is None:
            cls = "no_file"
        elif t.normalize().tz_localize(None) == cal.loc[d, "release_date"]:
            cls = "match" if 15 <= t.hour < 16 else ("same_day_after_16:00" if t.hour >= 16 else "same_day_before_15:00")
        elif t.tz_localize(None).normalize() > cal.loc[d, "release_date"]:
            cls = "posted_after_d3_release_date"
        else:
            cls = "posted_before_d3_release_date"
        rows.append({"report_date": str(d.date()), "d3_release": str(rel), "d3_rule": str(cal.loc[d, "release_rule"]),
                     "archive_last_modified_et": None if t is None else str(t), "class": cls, "url": url})
    df = pd.DataFrame(rows)
    counts = df["class"].value_counts().to_dict()
    # follow up: other report families for every non-matching date
    follow = []
    for r in df[df["class"] != "match"].to_dict(orient="records"):
        d = pd.Timestamp(r["report_date"])
        fam_lm = {}
        for stem in ("deacmelf", "other_lf"):
            u = ARCH.format(y=d.year, stem=stem, mmddyy=d.strftime("%m%d%y"))
            h = web.fetch(u, method="HEAD")
            fam_lm[stem] = str(lm_et(h["headers"].get("Last-Modified"))) if h.get("status") == 200 else None
        follow.append({"report_date": r["report_date"], "class": r["class"], "tff": r["archive_last_modified_et"],
                       **fam_lm})
    tmin = df.loc[df["class"] == "match", "archive_last_modified_et"].map(lambda s: pd.Timestamp(s).strftime("%H:%M"))
    det = {"n_dates": int(len(df)), "class_counts": counts, "match_time_range_et": [tmin.min(), tmin.max()] if len(tmin) else None,
           "non_matching": df[df["class"] != "match"].to_dict(orient="records"), "other_families_for_non_matching": follow,
           "rows": df[["report_date", "archive_last_modified_et", "class"]].to_dict(orient="records")}
    return [], det


ANNOUNCEMENTS = [
    # (announcement date, quote that must be on the page, as-of dates affected, codes in the data set, families, nature,
    #  date the value in the files became public)
    ("July 25, 2008", "the Commission has now revised Commitments reports for markets affected by reclassified positions, "
     "for reports as of July 3, 2007, to date", ("2007-07-03", "2008-07-08"), ["067651", "023651"], ["legacy_fut", "legacy_comb"],
     "energy commercial -> noncommercial reclassification applied retroactively to the NYMEX energy markets (legacy; the "
     "announcement removed the NYMEX weekly reports of July 3, 2007 - July 8, 2008 for re-posting); revised history "
     "published", "2008-07-25"),
    ("December 8, 2009", "corrections to the VIX COT reports have been made for the 2009 as-of dates November 17, November 24, "
     "and December 1", ("2009-11-17", "2009-12-01"), ["1170E1"], ["legacy_fut", "legacy_comb"], "revision", "2009-12-08"),
    ("April 28, 2010", "The reports published on April 23, 2010 for trade date April 20, 2010 now include ICE OTC Henry Hub "
     "Natural Gas (CFTC ID 023391)", ("2010-04-20", "2010-04-20"), ["023391"],
     ["legacy_fut", "legacy_comb", "disagg_fut", "disagg_comb"], "late publication of one contract", "2010-04-28"),
    ("May 27, 2010", "additional positions have been added to the following contracts in the reports published on May 21, 2010",
     ("2010-05-18", "2010-05-18"), ["090741", "092741", "095741", "096742", "097741", "099741", "112741", "232741"],
     ["legacy_fut", "legacy_comb"], "revision (FX)", "2010-05-27"),
    ("June 8, 2011", "the Legacy and the Disaggregated Futures and Options Combined Reports with a trade date of May 31, 2011 "
     "contained incorrect information", ("2011-05-31", "2011-05-31"), ["023651"], ["legacy_comb", "disagg_comb"], "revision",
     "2011-06-08"),
    ("November 9, 2012", "Corrections for the options and futures combined commitment reports dated 10/30/2012 for contract "
     "market CFTC ID #067411", ("2012-10-30", "2012-10-30"), ["067411"], ["legacy_comb", "disagg_comb"], "revision",
     "2012-11-09"),
    ("December 4, 2012", "we will publish updated commitments reports for 11/27/2012 on 12/05/2012 at 15:30 Eastern Time",
     ("2012-11-27", "2012-11-27"), ["ALL"], ["ALL"], "revision (account transfers; markets not named)", "2012-12-05"),
    ("April 28, 2014", "The Traders in Financial Futures - Futures and Options Combined Reports - for reports dated April 22, "
     "2014 are now available", ("2014-04-22", "2014-04-22"), ["ALL"], ["tff_comb"], "late publication", "2014-04-28"),
    ("April 4, 2017", "today we have published updated commitment reports for as of date March 28, 2017",
     ("2017-03-28", "2017-03-28"), ["020601", "042601", "043602", "044601", "098662", "13874+", "13874A"], ["ALL"],
     "revision", "2017-04-04"),
    ("September 26, 2018", "Corrections for the concentration ratios in the Legacy commitment reports dated September 18, 2018",
     ("2018-09-18", "2018-09-18"), ["ALL"], ["legacy_fut", "legacy_comb"], "revision (concentration ratios only)",
     "2018-09-26"),
    ("April 3, 2019", "additional reportable positions have been added to the following contracts in the reports published on "
     "March 29, 2019", ("2019-03-26", "2019-03-26"),
     ["043602", "1170E1", "095741", "13874A", "209742", "084691", "088691", "13874+", "20974+"], ["ALL"],
     "revision (listed: ZN, VIX, MXN, E-mini S&P, E-mini Nasdaq, SI, GC; the consolidated 13874+/20974+ contain the "
     "E-minis; archive files re-posted 2019-04-03 19:56 GMT)", "2019-04-03"),
    ("October 24, 2019", "Due to a reporting firm problem for trade date October 15, 2019", ("2019-10-15", "2019-10-15"), [],
     [], "revision of agricultural markets only (none in the data set)", "2019-10-24"),
]


def announcements_check(web: Web, L: pd.DataFrame) -> tuple[list, dict]:
    url = "https://www.cftc.gov/MarketReports/CommitmentsofTraders/HistoricalSpecialAnnouncements/index.htm"
    page = norm(html_text(web.text(url)))
    Lr = L.reset_index()
    rows = []
    for ann, quote, (a0, a1), codes, fams, nature, public in ANNOUNCEMENTS:
        sel = (Lr["report_date"] >= a0) & (Lr["report_date"] <= a1)
        if codes and codes != ["ALL"]:
            sel &= Lr["code"].astype(str).isin(codes)
        if fams and fams != ["ALL"]:
            sel &= Lr["report"].astype(str).isin(fams)
        if not codes:
            sel &= False
        x = Lr[sel]
        lag = [(pd.Timestamp(public) - d).days for d in x["release_date"]]
        rows.append({"announcement": ann, "quote_found_on_page": norm(quote) in page, "quote": quote,
                     "as_of": [a0, a1], "codes_in_data_set": codes, "families": fams, "nature": nature,
                     "values_public_on": public, "rows_affected": int(len(x)),
                     "d3_release_dates": sorted({str(d.date()) for d in x["release_date"]})[:6],
                     "max_days_before_public": int(max(lag)) if lag else 0})
    return [], {"url": url, "items": rows}


BACKFILL = [
    ("https://www.cftc.gov/MarketReports/CommitmentsofTraders/DisaggregatedExplanatoryNotes/index.htm",
     "began publishing a Disaggregated Commitments of Traders (Disaggregated COT) report on September 4, 2009. The first "
     "iteration of the report covered 22 major physical commodity markets; on December 4, 2009, the remaining physical "
     "commodity markets were included."),
    ("https://www.cftc.gov/MarketReports/CommitmentsofTraders/DisaggregatedExplanatoryNotes/index.htm",
     "On October 20, 2009, CFTC made available more than three years of historical disaggregated data included in the weekly "
     "Commitments of Traders (COT) reports dated back to June 13, 2006."),
    ("https://www.cftc.gov/MarketReports/CommitmentsofTraders/HistoricalSpecialAnnouncements/index.htm",
     "CFTC is publishing the historical Disaggregated-COT (D-COT) data, back to June 2006, for the remaining physical commodity "
     "markets. CFTC began publishing Disaggregated-COT data for these markets in December 2009."),
    ("https://www.cftc.gov/MarketReports/CommitmentsofTraders/HistoricalSpecialAnnouncements/index.htm",
     "The CFTC is publishing the historical Traders in Financial Futures-COT data, back to June 2006, for the financial "
     "commodity markets."),
    ("https://www.cftc.gov/idc/groups/public/@commitmentsoftraders/documents/file/tfmexplanatorynotes.pdf",
     "announced by the Commodity Futures Trading Commission (CFTC) on July 22, 2010"),
    ("https://www.cftc.gov/idc/groups/public/@commitmentsoftraders/documents/file/tfmexplanatorynotes.pdf",
     "the CFTC does not maintain a history of large-trader classifications, so, recent classifications had to be used to "
     "classify the historical positions of each reportable trader."),
    ("https://www.cftc.gov/MarketReports/CommitmentsofTraders/DisaggregatedExplanatoryNotes/index.htm",
     "CFTC does not maintain a history of large-trader classifications, so, recent classifications had to be used to classify "
     "the historical positions of each reportable trader."),
    ("https://www.cftc.gov/PressRoom/PressReleases/5857-10",
     "The TFF report will be published concurrently with the legacy COT."),
    ("https://www.cftc.gov/PressRoom/PressReleases/5857-10",
     "The CFTC also plans to soon release four years of historical data for the new report."),
]
FIRST_DISAGG_PAGES = [ARCH.format(y=2009, stem=s, mmddyy="090109") for s in ("energy_lf", "other_lf", "ag_lf")]


def pdf_text(web: Web, url: str) -> str:
    r = web.fetch(url)
    if r.get("status") != 200:
        return ""
    try:
        import subprocess
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "x.pdf"
            p.write_bytes(r["body"])
            subprocess.run(["pdftotext", "-layout", str(p), str(p.with_suffix(".txt"))], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return p.with_suffix(".txt").read_text(errors="replace")
    except Exception:
        return ""


def backfill_check(web: Web, L: pd.DataFrame, W: pd.DataFrame) -> tuple[list, dict]:
    quotes = []
    for url, q in BACKFILL:
        t = pdf_text(web, url) if url.endswith(".pdf") else html_text(web.text(url))
        quotes.append({"url": url, "quote": q, "found": norm(q) in norm(t)})
    # which data-set codes were in the first (Sept 1, 2009) disaggregated report = the '22 major markets'
    first22 = set()
    for u in FIRST_DISAGG_PAGES:
        r = web.fetch(u)
        if r.get("status") == 200:
            first22 |= set(re.findall(r"Code-([0-9A-Z+]{6})", r["body"].decode("latin-1")))
    Lr = L.reset_index()
    dis_codes = sorted(set(Lr.loc[Lr["report"].astype(str).str.startswith("disagg"), "code"].astype(str)))
    tff_hist = Lr[Lr["report"].astype(str).str.startswith("tff") & (Lr["report_date"] < "2010-07-20")]
    dis_hist = Lr[Lr["report"].astype(str).str.startswith("disagg") & (Lr["report_date"] < "2009-09-01")]
    wt = [c for c in W.columns if any(c.endswith(f"_{k}_net_oi") for k in ("lev", "am", "dealer"))]
    wd = [c for c in W.columns if any(c.endswith(f"_{k}_net_oi") for k in ("mm", "pm", "swap"))]
    # othrept exists in both; assign by market kind
    fin = FIN_MKTS
    wt += [c for c in W.columns if c.endswith("_othrept_net_oi") and c.split("_")[0] in fin]
    wd += [c for c in W.columns if c.endswith("_othrept_net_oi") and c.split("_")[0] not in fin]
    rd = pd.to_datetime(W["report_date"])
    cells_t = int(W.loc[rd < "2010-07-20", wt].notna().sum().sum())
    cells_d = int(W.loc[rd < "2009-09-01", wd].notna().sum().sum())
    det = {"quotes": quotes,
           "first_disaggregated_report_2009-09-01": {"pages": FIRST_DISAGG_PAGES, "n_codes": len(first22),
                                                     "data_set_disagg_codes_in_it": [c for c in dis_codes if c in first22],
                                                     "data_set_disagg_codes_not_in_it": [c for c in dis_codes if c not in first22]},
           "tff_rows_before_2010-07-20": int(len(tff_hist)),
           "tff_rows_release_date_range_assigned_by_d3": [str(tff_hist["release_date"].min().date()),
                                                          str(tff_hist["release_date"].max().date())],
           "disagg_rows_before_2009-09-01": int(len(dis_hist)),
           "disagg_rows_release_date_range_assigned_by_d3": [str(dis_hist["release_date"].min().date()),
                                                             str(dis_hist["release_date"].max().date())],
           "headline_cells_tff_backfilled": cells_t, "headline_cells_disagg_backfilled": cells_d,
           "headline_rows_affected_avail_date_range": [str(W.index[rd < "2006-06-14"].max().date()) if (rd < "2006-06-14").any()
                                                       else None, str(W.index[rd < "2010-07-20"].max().date())],
           "earliest_true_public_dates": {"tff_history_2006-06-13_to_2010-07-13": "2010-12-03",
                                          "disagg_history_22_markets_2006-06-13_to_2009-08-25": "2009-10-20",
                                          "disagg_history_remaining_markets": "2010-05-07"}}
    return [], det


def holiday_rule_reimplementation(L: pd.DataFrame) -> dict:
    """Independent federal-holiday list (hand-coded rules) + the plain 3rd/2nd-business-day rule, compared with D3's
    release dates for 2001+ (where D3 uses the rule).  Differences point at closures the two calendars treat differently."""
    def nth_weekday(y, m, wd, n):
        d = dt.date(y, m, 1)
        while d.weekday() != wd:
            d += dt.timedelta(days=1)
        return d + dt.timedelta(days=7 * (n - 1))

    def last_weekday(y, m, wd):
        d = dt.date(y, m + 1, 1) - dt.timedelta(days=1) if m < 12 else dt.date(y, 12, 31)
        while d.weekday() != wd:
            d -= dt.timedelta(days=1)
        return d

    def observed(d):
        return d - dt.timedelta(days=1) if d.weekday() == 5 else (d + dt.timedelta(days=1) if d.weekday() == 6 else d)

    hol = set()
    for y in range(1999, 2029):
        for d in (dt.date(y, 1, 1), dt.date(y, 7, 4), dt.date(y, 11, 11), dt.date(y, 12, 25)):
            hol.add(observed(d))
        if y >= 2021:
            hol.add(observed(dt.date(y, 6, 19)))
        hol |= {nth_weekday(y, 1, 0, 3), nth_weekday(y, 2, 0, 3), last_weekday(y, 5, 0), nth_weekday(y, 9, 0, 1),
                nth_weekday(y, 10, 0, 2), nth_weekday(y, 11, 3, 4)}
    hol_arr = np.array(sorted(hol), dtype="datetime64[D]")
    cal = L.reset_index().drop_duplicates("report_date").set_index("report_date")[["release_date", "release_rule"]]
    x = cal[cal["release_rule"].astype(str).str.startswith("rule")]
    rel = []
    for d, r in x.iterrows():
        n = 2 if d >= pd.Timestamp("2026-12-14") else 3
        b = np.busday_offset(np.datetime64(d.date()), 0, roll="backward", holidays=hol_arr)
        rel.append(pd.Timestamp(np.busday_offset(b, n, holidays=hol_arr)))
    x = x.assign(mine=rel)
    diff = x[x["mine"] != x["release_date"]]
    return {"n_rule_dates_compared": int(len(x)), "n_equal": int((x["mine"] == x["release_date"]).sum()),
            "differences": [{"as_of": str(d.date()), "d3": str(r.release_date.date()), "plain_federal_calendar": str(r.mine.date())}
                            for d, r in diff.iterrows()],
            "note": "differences are dates where D3 counts an executive-order closure, a day of mourning or an OPM weather "
                    "closure as a non-business day (D3 then releases later = conservative) or where the plain calendar is "
                    "wrong; both agree on all other dates."}


# ============================================================================ E. quality
def quality_checks(L: pd.DataFrame, W: pd.DataFrame) -> tuple[list, dict]:
    out, det = [], {}
    Lr = L.reset_index()
    poscols = [c for c in L.columns if re.match(r"^(oi|nc_|comm_|nonrept_|totrept_|pm_|swap_|mm_|oth_|dealer_|am_|lev_)", c)]
    # stale: identical position vector to the previous report of the same (report, code)
    Lr = Lr.sort_values(["report", "code", "report_date"])
    X = Lr[poscols]
    prev = X.groupby([Lr["report"], Lr["code"]], observed=True).shift(1)
    same = ((X == prev) | (X.isna() & prev.isna())).all(axis=1) & prev.notna().any(axis=1)
    stale = Lr.loc[same, ["report", "code", "report_date"]]
    det["stale_identical_to_previous_report"] = {"n": int(len(stale)),
                                                 "examples": [f"{r.report}/{r.code}@{r.report_date.date()}"
                                                              for r in stale.head(15).itertuples()]}
    # negative values
    neg = {c: int((Lr[c] < 0).sum()) for c in poscols if (Lr[c] < 0).any()}
    det["negative_position_values"] = neg
    # OI identity (recomputed)
    ident = {}
    for fam, (Ls, Ss) in {"legacy_fut": (["nc_long", "nc_spread", "comm_long", "nonrept_long"],
                                         ["nc_short", "nc_spread", "comm_short", "nonrept_short"]),
                          "tff_fut": (["dealer_long", "dealer_spread", "am_long", "am_spread", "lev_long", "lev_spread",
                                       "oth_long", "oth_spread", "nonrept_long"],
                                      ["dealer_short", "dealer_spread", "am_short", "am_spread", "lev_short", "lev_spread",
                                       "oth_short", "oth_spread", "nonrept_short"]),
                          "disagg_fut": (["pm_long", "swap_long", "swap_spread", "mm_long", "mm_spread", "oth_long",
                                          "oth_spread", "nonrept_long"],
                                         ["pm_short", "swap_short", "swap_spread", "mm_short", "mm_spread", "oth_short",
                                          "oth_spread", "nonrept_short"])}.items():
        x = Lr[Lr["report"] == fam]
        dl = (x[Ls].sum(axis=1) - x["oi"]).abs()
        ds = (x[Ss].sum(axis=1) - x["oi"]).abs()
        ident[fam] = {"max_abs_dev_long": float(dl.max()), "max_abs_dev_short": float(ds.max()),
                      "share_exact": round(float(((dl < 0.5) & (ds < 0.5)).mean()), 5)}
    det["oi_identity_recomputed"] = ident
    # weekly gaps in headline markets (weekly era 2001-2026-12-08)
    wk = W[(pd.to_datetime(W["report_date"]) >= "2001-01-01") & (pd.to_datetime(W["report_date"]) <= "2026-12-08")]
    gaps = {}
    for mkt in ("SP500", "NDX", "RUT", "DJIA", "VIX", "UST10Y", "EUR", "JPY", "GOLD", "WTI", "NATGAS"):
        c = f"{mkt}_nc_net_oi"
        s = wk[c]
        first = s.first_valid_index()
        gaps[mkt] = int(s.loc[first:].isna().sum()) if first is not None else None
    det["headline_missing_rows_weekly_era"] = gaps
    # big week-on-week jumps in headline net/OI, and OI jumps at contract-size changes
    cols = [c for c in W.columns if c.endswith("_net_oi")]
    d = W[cols].diff().abs()
    st = d.stack().dropna()
    top = st.sort_values(ascending=False).head(12)
    det["largest_weekly_net_oi_changes"] = [{"avail_date": str(a.date()), "column": c, "abs_change": round(float(v), 4)}
                                           for (a, c), v in top.items()]
    jumps = {}
    for mkt, when in (("SP500", "1997-11-04"), ("SP500", "2010-06-15"), ("SP500", "2023-05-02"), ("NDX", "2010-06-15"),
                      ("NDX", "2023-05-02"), ("DJIA", "2010-06-15"), ("DJIA", "2023-05-02"), ("RUT", "2016-12-06"),
                      ("RUT", "2008-09-16"), ("RUT", "2017-07-11"), ("VIX", "2007-03-27")):
        s = W.set_index("report_date")[f"{mkt}_oi"].dropna()
        s.index = pd.to_datetime(s.index)
        i = s.index.searchsorted(pd.Timestamp(when))
        if 0 < i < len(s):
            lr = np.log(s).diff().dropna()
            jumps[f"{mkt}@{when}"] = {"log_oi_change": round(float(np.log(s.iloc[i] / s.iloc[i - 1])), 4),
                                      "p99_abs_weekly_log_change": round(float(lr.abs().quantile(0.99)), 4)}
    det["oi_change_at_contract_size_events"] = jumps
    # S&P big-contract split date check from raw OI (138741)
    es = Lr[(Lr["report"] == "legacy_fut") & (Lr["code"] == "138741")].set_index("report_date")["oi"]
    seg = es.loc["1997-09-01":"1998-01-31"]
    det["sp_big_contract_oi_1997"] = {str(k.date()): float(v) for k, v in seg.items()}
    # dropped wide rows (same avail_date)
    cal = Lr.drop_duplicates("report_date").set_index("report_date")
    in_wide = set(pd.to_datetime(W["report_date"]))
    dropped = [d for d in cal.index if d not in in_wide]
    # values lost by 'drop_duplicates(avail_date, keep=last)': a market reported on the dropped as-of date but not on
    # the kept one (e.g. NYMEX/COMEX as of 2003-02-14 vs other markets as of 2003-02-18)
    lost = []
    fut = Lr[Lr["report"].isin(["legacy_fut", "tff_fut", "disagg_fut"])]
    have = fut.groupby("report_date")["code"].apply(lambda s: set(s.astype(str)))
    for d in dropped:
        kept = W.index[W.index == cal.loc[d, "avail_date"]]
        if not len(kept):
            continue
        kd = pd.Timestamp(W.loc[kept[0], "report_date"])
        only = sorted(have.get(d, set()) - have.get(kd, set()))
        if only:
            lost.append({"dropped_as_of": str(d.date()), "kept_as_of": str(kd.date()), "codes_only_on_dropped_date": only})
    det["report_dates_not_in_headline_panel"] = {"n": len(dropped),
                                                 "after_1990": [str(d.date()) for d in dropped if d >= pd.Timestamp("1990-01-01")],
                                                 "codes_lost_by_drop_duplicates": lost}
    # GBP priority splice in 1988: which contract feeds the panel while both codes report
    g = Lr[(Lr["report"] == "legacy_fut") & Lr["code"].astype(str).isin(["096741", "096742"])]
    g = g[(g["report_date"] >= "1988-03-01") & (g["report_date"] <= "1988-08-31")].pivot_table(
        index="report_date", columns="code", values="oi", observed=True)
    det["gbp_1988_overlap_oi"] = {str(k.date()): {c: (None if pd.isna(v) else float(v)) for c, v in r.items()}
                                  for k, r in g.iterrows()}
    both = g.dropna()
    gbp_small = [str(k.date()) for k, r in both.iterrows() if r.get("096742", 0) < 0.5 * r.get("096741", 0)]
    det["gbp_1988_dates_panel_uses_smaller_new_contract"] = gbp_small
    # RUT: cross-venue migration weeks
    rut = {k: v for k, v in jumps.items() if k.startswith("RUT")}
    big_jumps = {k: v for k, v in jumps.items() if abs(v["log_oi_change"]) > v["p99_abs_weekly_log_change"]}
    vix_gap = gaps.get("VIX")
    out.append(check("E1_duplicates_gaps_outliers_stale", "duplicates, gaps, outliers, stale values, negative values and OI "
                     "identities in the long table and the headline panel",
                     "pass" if len(stale) < 50 else "minor_issue",
                     f"no duplicate keys (A1); {len(stale)} rows identical to the previous report of the same contract; negative "
                     f"values only in {neg} (1987-89, as published and disclosed by D3); long+spread side = OI within 0.5 "
                     f"contract in legacy {ident['legacy_fut']['share_exact']}, TFF {ident['tff_fut']['share_exact']}, disagg "
                     f"{ident['disagg_fut']['share_exact']} of rows, all deviations <= "
                     f"{max(v['max_abs_dev_long'] for v in ident.values()):.0f} contracts (consistent with D3's 2-contract "
                     f"tolerance and its note); headline weekly-era missing rows {gaps} (VIX {vix_gap}: genuine gaps in the CFTC "
                     "file 2006-05/08 and 2008-11..2009-05, B2 confirms the same row counts as the PRE; GOLD/WTI/NATGAS "
                     "2001-09-10 and 2003-02-14: see E2); the largest weekly net/OI jumps (GBP/AUD/MXN/CAD 1986-2000) are "
                     "identical in the PRE (B3), i.e. as published, not parsing errors."))
    out.append(check("E2_contract_size_changes_and_splices", "contract-size changes (the futures analogue of splits), unit "
                     "switches, venue migrations and splices of the headline panel",
                     "minor_issue",
                     "S&P big contract: OI " + " -> ".join(f"{v:,.0f}" for k, v in list(det["sp_big_contract_oi_1997"].items())
                                                               if k in ("1997-10-28", "1997-11-04")) +
                     " from 1997-10-28 to 1997-11-04 confirms D3's $500->$250 weight switch at 1997-11-01; consolidated units "
                     "switch between 2023-04-25 and 2023-05-02 confirmed (B4); OI log changes at the other contract-size / "
                     "consolidation events are inside the 99th percentile of weekly changes, except "
                     + ", ".join(f"{k} ({v['log_oi_change']:+.3f} vs p99 {v['p99_abs_weekly_log_change']:.3f})" for k, v in big_jumps.items())
                     + " (CME->ICE Russell migration week: expiring CME contract and new ICE contracts both open, D3 only "
                       "mentions the 2017 migration week); GBP priority splice uses the new contract 096742 from its first "
                       f"report although it was still much smaller than 096741 on {gbp_small} (net/OI of a thin contract); "
                       "drop_duplicates(avail_date, keep='last') in the headline panel silently discards markets that reported "
                       "only on the dropped as-of date: " + "; ".join(f"{x['dropped_as_of']} ({len(x['codes_only_on_dropped_date'])} codes)" for x in lost)
                     + " (2003-02-14: the NYMEX/COMEX/NYBOT markets GOLD, SILVER, COPPER, WTI, NATGAS, DXY lose that week)."))
    return out, det


# ============================================================================ S. survivorship / universe
UNIVERSE_GROUPS = {          # first match wins; applied to every name a code ever had
    "equity_index": r"S&P|NASDAQ|DOW JONES|DJIA|RUSSEL|NIKKEI|VALUE LINE|NYSE COMPOSITE|MAJOR MARKET|MSCI|STOCK INDEX",
    "volatility": r"\bVIX\b|VOLATILITY",
    "rates": r"TREASURY|T-NOTE|T-BOND|\bUST\b|US T BOND|EURODOLLAR|FED FUNDS|FEDERAL FUNDS|\bSOFR\b|LIBOR|MUNICIPAL|"
             r"T-BILL|INTEREST RATE SWAP|\bERIS\b|SWAP RATE",
    "fx": r"EURO FX|JAPANESE YEN|POUND|SWISS FRANC|CANADIAN DOLLAR|AUSTRALIAN DOLLAR|MEXICAN PESO|NEW ZEALAND|NZ DOLLAR|"
          r"DOLLAR INDEX|U\.S\. \$ INDEX|USD INDEX|BRAZILIAN|RUSSIAN RUBLE|SOUTH AFRICAN|DEUTSCHE MARK|FRENCH FRANC|"
          r"EUROPEAN CURRENCY|EURO/|YEN/|CHINESE|RUPEE|KOREAN WON|SWEDISH|NORWEGIAN|ISRAELI|CZECH|POLISH|HUNGARIAN|TURKISH",
    "crypto": r"BITCOIN|\bETHER\b|SOLANA|\bSOL\b|\bXRP\b|CRYPTO",
    "metals": r"GOLD|SILVER|COPPER|PLATINUM|PALLADIUM|ALUMINUM|ALUMINIUM|ZINC|NICKEL|COBALT|LITHIUM|IRON ORE|STEEL",
    "power_gas_basis": r"ELECTRICITY|POWER|PJM|ISO NEW|NYISO|ERCOT|MISO|CAISO|BASIS|CITYGATE|HENRY|\bHUB\b|OFF.PEAK|"
                       r"ON.PEAK|\bMW\b|\bLMP\b",
    "energy": r"CRUDE|NATURAL GAS|NAT GAS|HEATING OIL|GASOLINE|BRENT|\bWTI\b|UNLEADED|PROPANE|ETHANOL|DIESEL|GASOIL|"
              r"FUEL OIL|\bJET\b|COAL",
}


def universe_checks(L: pd.DataFrame) -> tuple[list, dict]:
    """Point-in-time view of the universe: every contract in the legacy futures-only history files (streamed from the raw
    zips already on disk), grouped by asset class, vs the hand-picked D3 code list."""
    agg, names, mid = [], {}, []
    for z in sorted((RAW / "legacy_fut").glob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            with zf.open(zf.namelist()[0]) as f:
                for ch in pd.read_csv(f, usecols=[0, 2, 3, 7], chunksize=200_000, dtype=str):
                    ch.columns = ["name", "date", "code", "oi"]
                    ch["code"] = ch["code"].str.strip()
                    ch["name"] = ch["name"].str.strip()
                    ch["oi"] = pd.to_numeric(ch["oi"].str.replace(",", ""), errors="coerce")
                    agg.append(ch.groupby("code").agg(first=("date", "min"), last=("date", "max"), n=("date", "nunique"),
                                                      max_oi=("oi", "max")))
                    for c, nm in ch.groupby("code")["name"].unique().items():
                        names.setdefault(c, set()).update(nm)
                    mid.append(ch[ch["code"].isin(["338741", "33874A"])][["date", "code", "oi"]])
    a = pd.concat(agg).groupby(level=0).agg(first=("first", "min"), last=("last", "max"), n=("n", "sum"),
                                            max_oi=("max_oi", "max"))
    a["name"] = [" | ".join(sorted(names[c]))[:120] for c in a.index]
    codes_in = set(L["code"].astype(str))
    a["in_d3"] = a.index.isin(codes_in)
    a["group"] = None
    allnames = pd.Series({c: " | ".join(names[c]).upper() for c in a.index})
    for g, pat in UNIVERSE_GROUPS.items():
        m = a["group"].isna() & allnames.reindex(a.index).str.contains(pat, regex=True)
        a.loc[m, "group"] = g
    last_all = a["last"].max()
    a["alive"] = a["last"] >= str((pd.Timestamp(last_all) - pd.Timedelta(days=60)).date())
    rel = a[a["group"].notna()]
    excl = rel[~rel["in_d3"] & (rel["group"] != "power_gas_basis")].sort_values("max_oi", ascending=False)
    top_excl = [{"code": c, "name": r["name"][:60], "group": r["group"], "first": r["first"], "last": r["last"],
                 "alive": bool(r["alive"]), "max_oi": None if pd.isna(r["max_oi"]) else int(r["max_oi"])}
                for c, r in excl.groupby("group", group_keys=False).head(4).sort_values(["group", "max_oi"],
                                                                                        ascending=[True, False]).iterrows()]
    by_group = {g: {"codes_in_history": int((rel["group"] == g).sum()), "codes_in_d3": int(((rel["group"] == g) & rel["in_d3"]).sum()),
                    "dead_codes_in_history": int(((rel["group"] == g) & ~rel["alive"]).sum()),
                    "dead_codes_in_d3": int(((rel["group"] == g) & ~rel["alive"] & rel["in_d3"]).sum())}
                for g in UNIVERSE_GROUPS}
    # specific gaps in the headline splices
    def pick(pat):
        x = a[a["name"].str.upper().str.contains(pat, regex=True)]
        return [{"code": c, "name": r["name"][:60], "first": r["first"], "last": r["last"], "in_d3": bool(r["in_d3"]),
                 "max_oi": None if pd.isna(r["max_oi"]) else int(r["max_oi"])} for c, r in x.sort_values("first").iterrows()]
    m = pd.concat(mid).drop_duplicates(["date", "code"]).pivot(index="date", columns="code", values="oi")
    m.index = pd.to_datetime(m.index)
    yr = m.groupby(m.index.year).mean()
    sp400 = {str(y): {"big_338741_in_emini_units": None if pd.isna(r.get("338741")) else round(5 * float(r["338741"])),
                      "emini_33874A": None if pd.isna(r.get("33874A")) else round(float(r["33874A"]))}
             for y, r in yr.loc[1992:2009].iterrows()}
    det = {"sp400_mean_oi_by_year_big_vs_emini": sp400,
           "legacy_history_codes": int(len(a)), "codes_in_groups_like_d3": int(len(rel)), "d3_codes": len(codes_in),
           "by_group": by_group, "largest_excluded_contracts_same_asset_groups": top_excl,
           "midcap_400_contracts": pick(r"MIDCAP|MID-CAP|S&P 400"), "vix_contracts": pick(r"\bVIX\b"),
           "d3_market_list_chosen": "2027 (results/D3_data.json: 'the market list itself was chosen in 2027 for the current "
                                    "tradable universe')"}
    dead_excl = sorted([r for r in top_excl if not r["alive"]], key=lambda r: -(r["max_oi"] or 0))
    rel = rel[rel["group"] != "power_gas_basis"]
    out = [check("S1_survivorship_universe", "point-in-time universe: all contracts in the CFTC legacy history files vs the "
                 "hand-picked D3 code list (survivorship across instruments, splice completeness)", "minor_issue",
                 f"The D3 universe is a today's (2027) hand-picked list of {len(codes_in)} codes. Within each selected market "
                 "the history is complete (delisted predecessor contracts such as the big S&P, Nasdaq, DJIA and CME Russell "
                 "contracts are included, and B2 shows no truncation), so per-market time-series signals are not "
                 "survivorship-biased. Across instruments it is a today's-list universe: of the "
                 f"{len(rel)} contracts in the same asset groups in the legacy history (electricity / gas-basis swaps not "
                 f"counted), {int(rel['in_d3'].sum())} are in D3; {len(dead_excl)} of the {len(top_excl)} largest excluded "
                 "ones (top 4 per asset group) are dead (e.g. "
                 + "; ".join(f"{r['name'].split(' | ')[0][:45]} {r['first'][:4]}-{r['last'][:4]}" for r in dead_excl[:5])
                 + "). Cross-market signals (ranking markets, 'average positioning across markets') must use a point-in-time "
                   "market list; D3 discloses this in known_issues. See details for the S&P 400 big contract, which is not in "
                   "the SP400 splice.")]
    return out, det


# ============================================================================ F. update mode
def import_fetcher():
    spec = importlib.util.spec_from_file_location("d3v_fetch_cftc_cot", ROOT / "src" / "fetch_cftc_cot.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fresh_dir(d: Path, work: Path) -> Path:
    """Empty directory inside the work dir (left-overs of an earlier run removed; symlinks are unlinked, not followed)."""
    d = d.resolve()
    assert work.resolve() in d.parents, d
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def stage_raw(dst_raw: Path, copy_meta: bool = True):
    """Mirror data/raw/cftc into dst_raw: zips as symlinks (the fetcher replaces files atomically, never writes into an
    existing zip), meta sidecars as copies (the fetcher rewrites them in place)."""
    for fam_dir in RAW.iterdir():
        if not fam_dir.is_dir():
            continue
        d = dst_raw / fam_dir.name
        d.mkdir(parents=True, exist_ok=True)
        for f in fam_dir.iterdir():
            if f.suffix == ".zip":
                (d / f.name).symlink_to(f.resolve())
            elif f.name.endswith(".meta.json") and copy_meta:
                shutil.copy2(f, d / f.name)


def update_mode_tests(work: Path, do_network: bool, rerun: bool = False) -> tuple[list, dict]:
    det, out = {}, []
    mod = import_fetcher()
    real_raw, real_clean = mod.RAW, mod.CLEAN
    assert real_raw.resolve() == RAW.resolve()

    # ---- (1) offline simulation of the year-closure rule: which files would an update on a later date request?
    class FakeResp:
        status_code = 304
        headers = {}
        content = b""

    sim = {}
    for fake_today in ("2027-01-10", "2027-01-25", "2027-03-01"):
        sdir = fresh_dir(work / f"sim_{fake_today}", work)
        stage_raw(sdir / "raw")
        mod.RAW = sdir / "raw"
        requested = []

        class FakeDate(dt.date):
            @classmethod
            def today(cls, _d=fake_today):
                return dt.date.fromisoformat(_d)

        class FakeDT:
            date = FakeDate
            datetime = dt.datetime
            timezone = dt.timezone

        orig_dt, orig_get = mod.dt, mod.Fetcher.get
        mod.dt = FakeDT
        mod.Fetcher.get = lambda self, url, headers=None, _r=requested: (_r.append(url), FakeResp())[1]
        try:
            rep = mod.download(1986, int(fake_today[:4]))
        finally:
            mod.dt, mod.Fetcher.get = orig_dt, orig_get
            mod.RAW = real_raw
        y26 = [r for r in rep if "2026" in r["file"]]
        sim[fake_today] = {"requests_planned": [u.rsplit("/", 1)[-1] for u in requested],
                           "status_of_2026_files": sorted({r["status"] for r in y26})}
    det["closure_rule_simulation"] = sim
    meta26 = json.loads((RAW / "legacy_fut" / "deacot2026.zip.meta.json").read_text())
    bug = sim["2027-03-01"]["status_of_2026_files"] == ["skip_exists"]
    det["closure_rule_note"] = (
        f"deacot2026.zip on disk was downloaded {meta26.get('downloaded_utc')} (Last-Modified {meta26.get('last_modified')}), "
        "before the final 2026 report (as of 2026-12-30, due 2027-01-04). An update run after 2027-01-20 treats 2026 as "
        "closed and skips the file because it exists, so the 2026-12-30 rows would never be fetched without --refresh-all.")
    out.append(check("F1_update_year_closure_rule", "does update mode pick up late additions to the previous year's file?",
                     "fail" if bug else "pass",
                     ("Offline simulation (fetcher imported, network stubbed): on 2027-01-10 the six 2026 files are "
                      "re-requested, but on 2027-01-25 and 2027-03-01 they are skipped as 'closed' because they exist. "
                      + det["closure_rule_note"] + " Fix: decide 'closed' from the file's own download time / Last-Modified "
                      "(e.g. closed only if downloaded after Jan 20 of the next year), or always send a conditional GET "
                      "for the previous year (cheap: 304).") if bug else "closure rule re-requests the previous year."))

    if not do_network:
        return out, det
    keep = work / "F_network_result.json"
    if keep.exists() and not rerun:                     # the network part is not repeated on every run of this script
        kept = json.loads(keep.read_text())
        det.update(kept["det"])
        det["network_part_from"] = f"{keep} ({kept['ran_utc']}); pass --rerun-update-test to repeat it"
        out.append(kept["check"])
        return out, det
    ran_utc = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    # every URL the fetcher requests passes check_fetch_allowed() first (CFTC hosts are allowed)
    orig_get = mod.Fetcher.get

    def checked_get(self, url, headers=None, _orig=orig_get):
        check_fetch_allowed(url)
        return _orig(self, url, headers=headers)
    # only the French factor dates are staged: the frozen Yahoo panels are not used (the fetcher's session calendar
    # then comes from factors_d plus its holiday rules)
    det["staged_session_files"] = ["factors_d.parquet"]

    # ---- (2) real update run into a temp copy, then build, then compare with the main outputs
    u = fresh_dir(work / "update_run", work)
    stage_raw(u / "raw" / "cftc")
    (u / "clean").mkdir(parents=True, exist_ok=True)
    for f in ("factors_d.parquet",):
        (u / "clean" / f).symlink_to((CLEAN / f).resolve())
    mod.RAW, mod.CLEAN = u / "raw" / "cftc", u / "clean"
    t0 = time.time()
    mod.Fetcher.get = checked_get
    try:
        rep = mod.download(2026, 2027)
        summ = mod.build()
    finally:
        mod.RAW, mod.CLEAN = real_raw, real_clean
        mod.Fetcher.get = orig_get
    st = pd.Series([r["status"] for r in rep]).value_counts().to_dict()
    same = {}
    for f in ("cftc_cot_w.parquet", "cftc_cot_net_w.parquet"):
        a = pd.read_parquet(CLEAN / f)
        b = pd.read_parquet(u / "clean" / f)
        same[f] = {"equal": bool(a.equals(b)), "shape_main": list(a.shape), "shape_rerun": list(b.shape)}
    det["update_run"] = {"download_status_counts": st, "build_seconds": summ.get("seconds"),
                         "peak_rss_mb_build": summ.get("peak_rss_mb"), "outputs_identical_to_main_files": same,
                         "release_tests": f"{summ['release_tests']['n_pass']}/{summ['release_tests']['n_tests']}",
                         "wall_seconds": round(time.time() - t0, 1),
                         "main_files_untouched_sha256": {f: hashlib.sha256((CLEAN / f).read_bytes()).hexdigest()[:16]
                                                         for f in ("cftc_cot_w.parquet", "cftc_cot_net_w.parquet")}}
    # ---- (3) fresh install of one year into an empty folder (re-download 2026, build from partial history)
    fr = fresh_dir(work / "fresh_2026", work)
    (fr / "raw" / "cftc").mkdir(parents=True, exist_ok=True)
    (fr / "clean").mkdir(parents=True, exist_ok=True)
    for f in ("factors_d.parquet",):
        (fr / "clean" / f).symlink_to((CLEAN / f).resolve())
    mod.RAW, mod.CLEAN = fr / "raw" / "cftc", fr / "clean"
    err = None
    mod.Fetcher.get = checked_get
    try:
        rep2 = mod.download(2026, 2026)
        try:
            mod.build()
        except Exception as e:                          # partial history may break the headline splice checks
            err = f"{type(e).__name__}: {e}"
    finally:
        mod.RAW, mod.CLEAN = real_raw, real_clean
        mod.Fetcher.get = orig_get
    sha = {}
    for fam_dir in (fr / "raw" / "cftc").iterdir():
        if fam_dir.is_dir():
            for z in fam_dir.glob("*.zip"):
                m_main = json.loads((RAW / fam_dir.name / (z.name + ".meta.json")).read_text())
                sha[f"{fam_dir.name}/{z.name}"] = hashlib.sha256(z.read_bytes()).hexdigest() == m_main["sha256"]
    rows_equal = None
    if err is None and (fr / "clean" / "cftc_cot_w.parquet").exists():
        a = pd.read_parquet(CLEAN / "cftc_cot_w.parquet")
        b = pd.read_parquet(fr / "clean" / "cftc_cot_w.parquet")
        a = a[a.index >= "2026-01-01"].drop(columns=["source_file"])
        b = b[b.index >= "2026-01-01"].drop(columns=["source_file"])
        num = [c for c in a.columns if a[c].dtype.kind == "f"]
        rows_equal = bool(len(a) == len(b) and np.allclose(a[num].fillna(-9e9).values, b[num].fillna(-9e9).values))
    det["fresh_install_2026"] = {"download_status": [r["status"] for r in rep2], "sha256_equal_to_stored": sha,
                                 "build_error": err, "rows_2026_equal_to_main": rows_equal}
    ok = all(v["equal"] for v in same.values()) and st.get("failed", 0) == 0
    out.append(check("F2_update_rerun_temp_folder", "re-run of the fetcher in update mode (2026-2027 window) into a temporary "
                     "copy, rebuild, compare with the main files; fresh one-year install",
                     "pass" if ok and err is None and all(sha.values()) else ("minor_issue" if ok else "fail"),
                     f"update run: download statuses {st}; rebuilt parquet files identical to the main files: "
                     f"{ {k: v['equal'] for k, v in same.items()} }; build {summ.get('seconds')} s, peak RSS "
                     f"{summ.get('peak_rss_mb')} MB. Fresh 2026-only install: re-downloaded zips byte-identical to the "
                     f"stored ones: {all(sha.values()) if sha else None}; build from partial history: "
                     f"{'OK' if err is None else 'FAILED - ' + err}; 2026 rows equal to main: {rows_equal}."))
    keep.write_text(json.dumps({"ran_utc": ran_utc, "check": out[-1],
                                "det": {k: det[k] for k in ("update_run", "fresh_install_2026")}}, indent=1, default=str))
    return out, det


# ============================================================================ G. terms of use
# The CFTC robots.txt disallows four named AI training crawlers ('User-agent: <name>' groups with 'Disallow: /' under
# '# Training crawlers'). Public files do not name AI products, so the names are kept as SHA-256 hashes of their
# lower-case form; terms_check() compares the hashes of the names it finds in the file, and the public output gives
# the finding in words.
ROBOTS_AI_AGENTS_SHA256 = frozenset({
    "561241e9a2171da4b0f14e674483fa0241b391c9b874db2755b08d846d292b54",
    "6165b860e1132185e587a90a850c4a78e5407733c183079fb9bfb6be0c27b942",
    "79dc3b06bcce5bd682b17bfe0ffc59ed4ad319d9c5e633198674266c9adaaf34",
    "f55bfdf4fe881b7e2e6a988392ab13a7a17587119355f5930ceac03818c9f126"})
ROBOTS_AI_CRAWLERS_QUOTE = {
    "text": "four named AI training crawlers get 'Disallow: /' in their own 'User-agent' groups (names not quoted)",
    "agents_sha256": ROBOTS_AI_AGENTS_SHA256}


def _sha_name(name: str) -> str:
    return hashlib.sha256(name.strip().lower().encode()).hexdigest()


def _robots_full_disallow_agents(body: str) -> set:
    """Lower-case user-agent names of the robots.txt groups that hold 'Disallow: /' (the whole site)."""
    out, group, in_rules = set(), [], False
    for line in body.splitlines():
        line = line.split("#", 1)[0].strip()
        if ":" not in line:
            continue
        k, v = (x.strip() for x in line.split(":", 1))
        if k.lower() == "user-agent":
            if in_rules:
                group, in_rules = [], False
            group.append(v.lower())
        else:
            in_rules = True
            if k.lower() == "disallow" and v == "/":
                out.update(group)
    return out


TERMS = [
    ("CFTC web policy", "https://www.cftc.gov/WebPolicy/index.htm",
     ["Government information at the CFTC website is in the public domain. Public domain information may be freely "
      "distributed and copied, but it is requested that in any subsequent use the CFTC be given appropriate acknowledgement."]),
    ("CFTC robots.txt", "https://www.cftc.gov/robots.txt",
     ["User-agent: * Content-Signal: search=yes,ai-train=no,use=reference Allow: /",
      "As a condition of accessing this website, you agree to abide by the following content signals:",
      "ai-train: training or fine-tuning AI models.",
      "ai-input: inputting content into one or more AI models",
      "use: how AI systems may consume the content (immediate, reference, or full).",
      "If the website operator does not include a Content-Signal for a corresponding use, the website operator neither "
      "grants nor restricts permission via Content-Signal with respect to the corresponding use.",
      "ANY RESTRICTIONS EXPRESSED VIA CONTENT SIGNALS ARE EXPRESS RESERVATIONS OF RIGHTS UNDER ARTICLE 4 OF THE EUROPEAN "
      "UNION DIRECTIVE 2019/790",
      "# Training crawlers", ROBOTS_AI_CRAWLERS_QUOTE]),
    ("CFTC PRE robots.txt", "https://publicreporting.cftc.gov/robots.txt", ["Crawl-delay: 1"]),
    ("FINRA terms of use", "https://www.finra.org/terms-of-use",
     ["the content and material provided through the FINRA Website shall be used ONLY for your own non-commercial personal "
      "or professional use.", "develop or create a database of data using the FINRA Website",
      "use any process to monitor or copy the FINRA Website in bulk, or use any data mining, scraping or harvesting tools "
      "(including robots)", "in conjunction with any machine learning, neural network, deep learning, predictive analytics",
      "designed to predict trades for or within an individual portfolio, fund, or other investment vehicle",
      "Last modified: November 9, 2023"]),
    ("FINRA daily short sale volume page",
     "https://www.finra.org/finra-data/browse-catalog/short-sale-volume-data/daily-short-sale-volume-files",
     ["FINRA posts the Daily Short Sale Volume Files to this", "no later than 6:00:00pm ET", "The earliest date for the "
      "Consolidated NMS files is August 1, 2018."]),
    ("FINRA API terms of service", "https://developer.finra.org/finra-api-terms-service",
     ["use any process other than the Licensed APIs to monitor or copy the Licensed Materials in bulk"]),
    ("FINRA API equity data terms", "https://developer.finra.org/specific-terms-equity-data",
     ["may access and use the Equity Data only for Developer's non-commercial personal or professional use."]),
    ("FINRA API docs", "https://developer.finra.org/docs", ["It is not intended for commercial purposes at this time."]),
    ("Wikimedia Analytics API access policy",
     "https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/documentation/access-policy.html",
     ["The API requires an HTTP User-Agent header for all requests.", "ensures that system administrators can contact you"]),
    ("Wikimedia User-Agent policy", "https://foundation.wikimedia.org/wiki/Policy:Wikimedia_Foundation_User-Agent_Policy",
     ["Scripts should use an informative User-Agent string with contact information, or they may be blocked without notice."]),
    ("Wikimedia API rate limits", "https://www.mediawiki.org/wiki/Wikimedia_APIs/Rate_limits",
     ["Unidentified Requests with no identifying characteristics other than IP address 10",
      "User-Agent only Unauthenticated bot requests with a compliant User-Agent header 200",
      "limit the number of concurrent requests to 3 or fewer.",
      "respect the Retry-After header provided with a 429 Too Many Requests status code."]),
    ("Wikimedia robot policy", "https://wikitech.wikimedia.org/wiki/Robot_policy",
     ["Always identify your bot clearly", "Consider if dumps are more efficient than live requests"]),
    ("Wikimedia dumps legal", "https://dumps.wikimedia.org/legal.html",
     ["All Analytics datasets are available under the Creative Commons Zero (CC0) public domain dedication"]),
]


def terms_check(web: Web) -> tuple[list, dict]:
    rows = []
    for name, url, quotes in TERMS:
        r = web.fetch(url)
        body = r["body"].decode("utf-8", errors="replace") if r.get("status") == 200 else ""
        if url.endswith(".txt"):                          # robots.txt: compare with and without the '#' comment marks
            t = norm(re.sub(r"\s+", " ", re.sub(r"(?m)^#[ \t]?", "", body)))
            tl = norm(re.sub(r"\s+", " ", body))
        else:
            t = tl = norm(html_text(body))
        hashes = {_sha_name(a) for a in _robots_full_disallow_agents(body)}
        row = {"source": name, "url": url, "http_status": r.get("status"),
               "quotes": [{"text": q["text"], "found": bool(body) and q["agents_sha256"] <= hashes}
                          if isinstance(q, dict) else {"text": q, "found": norm(q) in tl or norm(q) in t}
                          for q in quotes]}
        if r.get("skipped"):                              # do-not-fetch host or no WIKI_USER_AGENT: not re-opened
            row["skipped"] = r["skipped"]
        rows.append(row)
    return [], {"pages": rows}


# ============================================================================ H. synthesis (offline, from the details)
TIMING_EVIDENCE = {
    "2025-12-23": ("late_release",
                   "All three report families (TFF, legacy CME, disaggregated metals) are stamped Wed 2025-12-31 ~15:30 ET, "
                   "the normal release time, and the plain 3rd-business-day rule with the executive-order closures of "
                   "Dec 24 and Dec 26, 2025 gives exactly 2025-12-31. D3's override (2025-12-29, 'announced') copies the "
                   "CFTC's Dec 9, 2025 catch-up table, which predates the closures; D3's statement that the EO days were "
                   "not honoured by the CFTC is contradicted by the archive and by the CFTC's own Dec 19, 2025 schedule "
                   "update ('COT reports data for December 23 will be released on December 31, 2025.'; see "
                   "EXTERNAL_CONFIRMATION)."),
    "2019-01-08": ("unresolved",
                   "All three families are stamped Tue 2019-02-12 15:19 ET, 2 s from the 2019-01-15 TFF file released "
                   "that day. The Jan 29, 2019 schedule (PR 7864-19) implied Fri 2019-02-08 (D3), and from 2019-02-01 on "
                   "every other archive file carries its own release time, so either the 01-08 report slipped to 02-12 "
                   "or it was re-posted then; no announcement either way."),
    "2025-12-16": ("unannounced_repost",
                   "Stamped Fri 2025-12-26 11:21 ET in all families: an executive-order closure day and not the release "
                   "time; the catch-up table gives 2025-12-23 (D3). Re-post, reason unknown."),
}
# Independent confirmation found after the archive scan: one manual page fetch (not made by this script). The host's
# robots.txt (https://mondovisione.com/robots.txt, read first) has 'User-agent: *' groups with 'Disallow: /edit/',
# 'crawl-delay: 10' and 'Disallow: /media-and-resources/news/?page=*' - single article pages are not disallowed.
EXTERNAL_CONFIRMATION = {
    "2025-12-23": {
        "url": "https://mondovisione.com/media-and-resources/news/cftc-commitments-of-traders-release-schedule-update-20251219/",
        "published": "2025-12-19",
        "quote": "Due to the federal holiday on December 25, and the closure of Federal executive offices on December 24 "
                 "and December 26 [...] COT reports data for December 23 will be released on December 31, 2025.",
        "source_note": "CFTC 'Special Announcement' (COT release schedule update) as reproduced by Mondo Visione, a "
                       "financial news aggregator; the CFTC's Historical Special Announcements page lists only the "
                       "Dec 9, 2025 catch-up table (12/23 -> 12/29), which is what D3 copied.",
        "retrieved_utc": "2027-01-01",
        "robots_url": "https://mondovisione.com/robots.txt",
        "robots_quote": "User-agent: * / Disallow: /edit/ / crawl-delay: 10 / Disallow: /media-and-resources/news/?page=*",
        "access": "one manual page fetch after reading robots.txt (article pages are not disallowed); not fetched by "
                  "this script",
    },
}
ARCHIVE_REGIME_CHANGE = pd.Timestamp("2018-12-24")   # before: a week's file was written when the next report came out


def first_usable_session(t: pd.Timestamp, sess: pd.DatetimeIndex, at: str):
    """First NYSE session at whose open ('open', 09:30 ET) or close ('close', 16:00 ET) information posted at t was public."""
    tn = t.tz_convert(ET).tz_localize(None)
    d = tn.normalize()
    cut = pd.Timedelta(hours=9, minutes=30) if at == "open" else pd.Timedelta(hours=16)
    i = sess.searchsorted(d)
    if i < len(sess) and sess[i] == d and tn - d <= cut:
        return sess[i]
    j = sess.searchsorted(d, side="right")
    return sess[j] if j < len(sess) else None


def n_sessions(sess: pd.DatetimeIndex, a, b) -> int:
    if a is None or b is None or pd.isna(a) or pd.isna(b) or b <= a:
        return 0
    return int(((sess >= a) & (sess < b)).sum())


def classify_postings(L: pd.DataFrame, sess: pd.DatetimeIndex, scan: dict) -> pd.DataFrame:
    cal = (L.reset_index().drop_duplicates("report_date").set_index("report_date").sort_index()
           [["release_date", "release_dt_et", "release_rule", "avail_close", "avail_date"]])
    cal["next_release"] = cal["release_date"].shift(-1)
    ann = {(a0, pub) for _, _, (a0, a1), *_rest, pub in ANNOUNCEMENTS if a0 == a1}
    rows = pd.DataFrame(scan["rows"])
    rows["report_date"] = pd.to_datetime(rows["report_date"])
    rows = rows.join(cal, on="report_date")
    rows["t"] = [pd.Timestamp(x).tz_convert(ET) if isinstance(x, str) and x not in ("", "None") else pd.NaT
                 for x in rows["archive_last_modified_et"]]
    day = rows["t"].map(lambda t: t.tz_localize(None).normalize() if pd.notna(t) else pd.NaT)
    rows["stamp_day"] = day
    nonmatch = rows["class"] != "match"
    batch_n = day[nonmatch].map(day[nonmatch].value_counts())
    cats, note, la_o, la_c = [], [], [], []
    for i, r in rows.iterrows():
        rd = str(r["report_date"].date())
        sd = None if pd.isna(r["stamp_day"]) else str(r["stamp_day"].date())
        if r["class"] == "match":
            c = "on_time"
        elif r["class"] == "no_file":
            c = "no_file"
        elif r["class"] == "same_day_before_15:00":
            c = "early"
        elif rd in TIMING_EVIDENCE:
            c = TIMING_EVIDENCE[rd][0]
        elif (rd, sd) in ann:
            c = "announced_revision_repost"
        elif r["report_date"] < ARCHIVE_REGIME_CHANGE and r["stamp_day"] == r["next_release"]:
            c = "archived_at_next_release"
        elif batch_n.get(i, 0) >= 2:
            c = "batch_restamp"
        elif r["class"] == "same_day_after_16:00":
            c = "posted_after_close"
        else:
            c = "unannounced_repost"
        o = c_ = 0
        if c in ("late_release", "unresolved", "posted_after_close") and pd.notna(r["t"]):
            o = n_sessions(sess, r["avail_date"], first_usable_session(r["t"], sess, "open"))
            c_ = n_sessions(sess, r["avail_close"], first_usable_session(r["t"], sess, "close"))
        cats.append(c)
        la_o.append(o)
        la_c.append(c_)
        note.append(TIMING_EVIDENCE.get(rd, (None, None))[1])
    rows["category"] = cats
    rows["lookahead_sessions_avail_date"] = la_o
    rows["lookahead_sessions_avail_close"] = la_c
    rows["evidence"] = note
    return rows


def timing_synthesis(L: pd.DataFrame, W: pd.DataFrame, sess: pd.DatetimeIndex, det: dict) -> tuple[list, dict, list]:
    out, inv, syn = [], [], {}
    Lr = L.reset_index()
    # ---------------- D1 archive posting times 2018-2026
    scan = det.get("last_modified_scan")
    if scan and "rows" in scan:
        rows = classify_postings(L, sess, scan)
        ont = rows[rows["category"] == "on_time"]
        dst = ont["t"].map(lambda t: bool(t.dst()))
        hhmm = ont["t"].map(lambda t: t.strftime("%H:%M"))
        tz_note = (f"on-time postings {hhmm[~dst].min()}-{hhmm[~dst].max()} ET on EST dates (n={int((~dst).sum())}) and "
                   f"{hhmm[dst].min()}-{hhmm[dst].max()} ET on EDT dates (n={int(dst.sum())})")
        cnt = rows["category"].value_counts().to_dict()
        show = rows[rows["category"] != "on_time"]
        syn["archive_postings"] = {
            "n_report_dates": int(len(rows)), "category_counts": cnt, "dst_check": tz_note,
            "categories_explained": {
                "on_time": "file stamped on D3's release date between 15:00 and 16:00 ET",
                "archived_at_next_release": "2018 archive regime: a week's file was written when the next report came out "
                                            "(stamp = next release); the report itself was on the 'current' page before; "
                                            "not evidence of late publication",
                "batch_restamp": "several files re-stamped at the same time (2018-03-17/19 after the site migration, 42 files "
                                 "of 2024 on 2024-10-22); first posting time not observable",
                "announced_revision_repost": "re-posted on the date of an announced revision (see D3_revisions)",
                "unannounced_repost": "single re-post at a non-release time, no announcement; first posting not observable, "
                                      "values may have been revised",
                "posted_after_close": "first posting on D3's release date but after 16:00 ET",
                "late_release": "first posting later than D3's release date (look-ahead)",
                "unresolved": "stamp later than D3's release date, cause unclear",
                "early": "posted before 15:00 ET on D3's release date (D3 conservative)"},
            "non_on_time_dates": [{"report_date": str(r.report_date.date()), "d3_release": str(r.release_dt_et),
                                   "d3_rule": str(r.release_rule), "archive_stamp_et": None if pd.isna(r.t) else str(r.t),
                                   "category": r.category,
                                   "lookahead_sessions_avail_date": int(r.lookahead_sessions_avail_date),
                                   "lookahead_sessions_avail_close": int(r.lookahead_sessions_avail_close),
                                   "evidence": r.evidence} for r in show.itertuples()]}
        late = rows[rows["category"] == "late_release"]
        after = rows[rows["category"] == "posted_after_close"]
        unres = rows[rows["category"] == "unresolved"]
        rep = rows[rows["category"].isin(["unannounced_repost"])]
        for r in late.itertuples():
            inv.append({"issue": f"wrong release date for the {r.report_date.date()} report (all markets, all families)",
                        "d3": str(r.release_dt_et), "evidence_first_public": str(r.t),
                        "lookahead_sessions_avail_date": int(r.lookahead_sessions_avail_date),
                        "lookahead_sessions_avail_close": int(r.lookahead_sessions_avail_close),
                        "rows_long_table": int((Lr["report_date"] == r.report_date).sum()), "status": "confirmed",
                        "independent_confirmation": EXTERNAL_CONFIRMATION.get(str(r.report_date.date()))})
        for r in after.itertuples():
            inv.append({"issue": f"{r.report_date.date()} report posted after the close on D3's release date",
                        "d3": str(r.release_dt_et), "evidence_first_public": str(r.t),
                        "lookahead_sessions_avail_date": int(r.lookahead_sessions_avail_date),
                        "lookahead_sessions_avail_close": int(r.lookahead_sessions_avail_close),
                        "rows_long_table": int((Lr["report_date"] == r.report_date).sum()), "status": "confirmed"})
        for r in unres.itertuples():
            inv.append({"issue": f"{r.report_date.date()} report: archive stamp later than D3's release date",
                        "d3": str(r.release_dt_et), "evidence_first_public": str(r.t) + " (upper bound)",
                        "lookahead_sessions_avail_date": int(r.lookahead_sessions_avail_date),
                        "lookahead_sessions_avail_close": int(r.lookahead_sessions_avail_close),
                        "rows_long_table": int((Lr["report_date"] == r.report_date).sum()), "status": "possible"})
        ok_n = cnt.get("on_time", 0)
        expl = sum(cnt.get(k, 0) for k in ("on_time", "archived_at_next_release", "batch_restamp", "announced_revision_repost",
                                             "early"))
        out.append(check(
            "D1_release_times_vs_archive_postings", "D3 release_dt_et vs the HTTP Last-Modified of the weekly archive files "
            "(TFF futures-only for every report date since the 2018 site migration; legacy CME and disaggregated metals files "
            "for every date that does not match)", "minor_issue" if len(late) <= 2 else "fail",
            f"{len(rows)} report dates 2018-01-16..{rows['report_date'].max().date()}: {ok_n} posted on D3's release date at "
            f"the stated time ({tz_note}: the 15:30 America/New_York convention and DST are right); "
            f"{expl - ok_n} more are explained by archive mechanics or announced revisions (no evidence of late release). "
            f"Look-ahead found: " + "; ".join(f"{r.report_date.date()} report first posted {r.t:%Y-%m-%d %H:%M} ET, D3 says "
                                             f"{r.release_date:%Y-%m-%d} ({r.release_rule}) -> avail_date "
                                             f"{int(r.lookahead_sessions_avail_date)} and avail_close "
                                             f"{int(r.lookahead_sessions_avail_close)} sessions too early"
                                             + (f" (confirmed by the CFTC schedule update of "
                                                f"{EXTERNAL_CONFIRMATION[str(r.report_date.date())]['published']}: "
                                                "'COT reports data for December 23 will be released on December 31, "
                                                "2025.')" if str(r.report_date.date()) in EXTERNAL_CONFIRMATION else "")
                                             for r in late.itertuples())
            + ". Posted after the 16:00 close on D3's release day (avail_close one session too early, avail_date fine): "
            + ", ".join(f"{r.report_date.date()} ({r.t:%Y-%m-%d %H:%M})" for r in after.itertuples())
            + ". Unresolved: " + ", ".join(f"{r.report_date.date()} (stamp {r.t:%Y-%m-%d %H:%M}; D3 {r.release_date:%Y-%m-%d}; "
                                          f"<= {int(r.lookahead_sessions_avail_date)} sessions)" for r in unres.itertuples())
            + f". Unannounced re-posts (first posting not observable, possibly revised values): "
            + ", ".join(f"{r.report_date.date()}->{r.t:%Y-%m-%d}" for r in rep.itertuples())
            + " and the batch re-stamp of the Jan-Oct 2024 files on 2024-10-22."))
        out.append(check("D5_time_zone_dst", "time zone and DST of release_dt_et / avail_date / avail_close",
                         "pass", f"release_dt_et is tz-aware America/New_York at 15:30 (A1); {tz_note}; avail_date is always "
                         "the first NYSE session after the release on an independent calendar (A1); avail_close is the "
                         "release-day close only if the release day is a session. No UTC/ET or DST shift found."))
    # ---------------- D2 back-filled history
    bf = det.get("backfill")
    if bf:
        t_rows = Lr[Lr["report"].astype(str).str.startswith("tff") & (Lr["report_date"] < "2010-07-20")]
        d_rows = Lr[Lr["report"].astype(str).str.startswith("disagg") & (Lr["report_date"] < "2009-09-01")]
        t_lag = (pd.Timestamp("2010-12-03") - t_rows["release_date"]).dt.days
        d_lag = (pd.Timestamp("2009-10-20") - d_rows["release_date"]).dt.days
        t_pub = first_usable_session(pd.Timestamp("2010-12-03 15:30", tz=ET), sess, "open")
        d_pub = first_usable_session(pd.Timestamp("2009-10-20 15:30", tz=ET), sess, "open")
        allq = all(q["found"] for q in bf["quotes"])
        fd = bf.get("first_disaggregated_report_2009-09-01", {})
        syn["backfill"] = {"tff": {"rows": int(len(t_rows)), "d3_release_dates": [str(t_rows["release_date"].min().date()),
                                                                                  str(t_rows["release_date"].max().date())],
                                   "first_public": "2010-12-03 (special announcement)", "first_usable_session": str(t_pub.date()),
                                   "lookahead_days_min_max": [int(t_lag.min()), int(t_lag.max())],
                                   "headline_cells": bf["headline_cells_tff_backfilled"]},
                           "disagg": {"rows": int(len(d_rows)), "d3_release_dates": [str(d_rows["release_date"].min().date()),
                                                                                     str(d_rows["release_date"].max().date())],
                                      "first_public": "2009-10-20 (explanatory notes; all data-set disaggregated codes were "
                                                      "in the first Sept 2009 report: " + str(fd.get("data_set_disagg_codes_in_it")) + ")",
                                      "first_usable_session": str(d_pub.date()),
                                      "lookahead_days_min_max": [int(d_lag.min()), int(d_lag.max())],
                                      "headline_cells": bf["headline_cells_disagg_backfilled"]}}
        inv.append({"issue": "TFF history 2006-06-13..2010-07-13 published only on 2010-12-03, back-cast with 2010 trader "
                             "classifications; D3 gives it the normal weekly release dates",
                    "rows_long_table": int(len(t_rows)), "headline_cells": bf["headline_cells_tff_backfilled"],
                    "lookahead_days_min_max": [int(t_lag.min()), int(t_lag.max())], "status": "confirmed"})
        inv.append({"issue": "Disaggregated history 2006-06-13..2009-08-25 published only on 2009-10-20, back-cast with 2009 "
                             "classifications; D3 gives it the normal weekly release dates",
                    "rows_long_table": int(len(d_rows)), "headline_cells": bf["headline_cells_disagg_backfilled"],
                    "lookahead_days_min_max": [int(d_lag.min()), int(d_lag.max())], "status": "confirmed"})
        out.append(check(
            "D2_backfilled_history", "are the TFF and disaggregated series real-time from their first row? (CFTC explanatory "
            "notes, special announcements, TFF launch press release)", "fail",
            f"No. Quotes verified on the CFTC pages: {allq}. TFF: announced 2010-07-22 and published from the 2010-07-20 "
            f"report; the history back to 2006-06-13 was released on 2010-12-03 and 'recent classifications had to be used to "
            f"classify the historical positions' (back-casting). D3 dates those {len(t_rows):,} long-table rows 2006-06-16.."
            f"2010-07-16, i.e. {int(t_lag.min())} to {int(t_lag.max())} days before they existed "
            f"({bf['headline_cells_tff_backfilled']:,} headline cells: *_lev/_am/_dealer/_othrept_net_oi of financial markets "
            f"before 2010-07-19; first usable session {t_pub.date()}). Disaggregated: first report 2009-09-04 (as of "
            f"2009-09-01; the data-set codes {fd.get('data_set_disagg_codes_in_it')} were among the 22 first markets), history "
            f"back to 2006-06-13 released 2009-10-20, also back-cast; D3 dates those {len(d_rows):,} rows 2006-06-16..2009-08-28 "
            f"({int(d_lag.min())} to {int(d_lag.max())} days early; {bf['headline_cells_disagg_backfilled']:,} headline cells "
            f"*_mm/_pm/_swap/_othrept of GOLD/SILVER/COPPER/WTI/NATGAS; first usable session {d_pub.date()}). Any back-test "
            "of TFF/disaggregated signals before 2010-12/2009-10 uses data nobody had, classified with later knowledge."))
    # ---------------- D3 revisions (latest vintage)
    an = det.get("announcements")
    if an:
        items = [x for x in an["items"] if x["rows_affected"] > 0]
        d3_listed = {"2010-05-18", "2019-03-26", "2019-10-15", "2018-09-18"}
        not_listed = [x for x in items if x["as_of"][0] not in d3_listed]
        syn["revisions"] = items
        for x in items:
            inv.append({"issue": f"latest-vintage values for as-of {x['as_of'][0]}..{x['as_of'][1]} ({x['nature'][:90]})",
                        "codes": x["codes_in_data_set"], "families": x["families"], "rows_long_table": x["rows_affected"],
                        "values_public_on": x["values_public_on"], "max_days_early": x["max_days_before_public"],
                        "listed_in_D3": x["as_of"][0] in d3_listed, "status": "confirmed (announced)"})
        big = max(items, key=lambda x: x["rows_affected"] * x["max_days_before_public"]) if items else None
        out.append(check(
            "D3_revisions_latest_vintage", "values revised after first publication (CFTC special announcements) vs the "
            "release dates D3 assigns to the latest-vintage values it stores",
            "fail" if big and big["max_days_before_public"] > 30 else "minor_issue",
            f"All {len(an['items'])} announcement quotes found on the CFTC page. {len(items)} announced revisions / late "
            f"publications touch {sum(x['rows_affected'] for x in items):,} rows of the data set; D3 keeps only the revised "
            "values but dates them at the original release. D3's known_issues name the vintage problem but list only "
            "2010-05-18, 2019-03-26, 2019-10-15 (no data-set market affected) and 2018-09-18; not listed: "
            + "; ".join(f"{x['as_of'][0]}..{x['as_of'][1]} {x['codes_in_data_set'] if x['codes_in_data_set'] != ['ALL'] else 'all markets'}"
                        f" ({x['rows_affected']} rows, public {x['values_public_on']}, up to {x['max_days_before_public']} days early)"
                        for x in not_listed)
            + ". Largest: the July 2008 retroactive reclassification of NYMEX energy traders (commercial -> noncommercial) "
              "rewrote the legacy CL/NG positions of 2007-07-03..2008-07-08; the values in the files were public only on "
              "2008-07-25, so WTI/NATGAS nc/comm net positioning during the 2007-08 oil run-up is look-ahead data. "
              "First-release values exist only in the weekly HTML archive for dates that were never re-posted."))
    # ---------------- D4 independent rule implementation
    rr = det.get("rule_reimplementation")
    if rr:
        later = all(pd.Timestamp(x["d3"]) > pd.Timestamp(x["plain_federal_calendar"]) for x in rr["differences"])
        out.append(check("D4_release_rule_reimplementation", "independent federal-holiday calendar + 3rd (2nd from "
                         "2026-12-14) business-day rule vs D3's rule-based release dates", "pass" if later else "minor_issue",
                         f"{rr['n_equal']}/{rr['n_rule_dates_compared']} rule-based release dates identical; all "
                         f"{len(rr['differences'])} differences are D3 releasing later (executive-order closures, days of "
                         "mourning 2004-06-11/2018-12-05/2025-01-09, OPM snow closures Feb 2003 and Feb 2010): conservative, "
                         "no look-ahead. " + ("" if later else "Some differences are earlier than the plain rule.")))
    # ---------------- D6 approximated pre-2001 dates
    pre = Lr[Lr["report_date"] < "1990-01-01"]
    mid = pre[(pre["report_date"].dt.day >= 10) & (pre["report_date"].dt.day <= 20)]
    wk = Lr[(Lr["report_date"] >= "1992-07-01") & (Lr["report_date"] < "2000-10-01")]
    out.append(check("D6_pre_2001_release_approximations", "release dates of 1986-2000 rows (no archive or announcement "
                     "evidence; CFTC About page quotes only)", "minor_issue",
                     f"D3's approximations are later than the CFTC's description (12th of the next month; (as-of + 7) + 3 "
                     "business days vs publication on the 6th/3rd business day), so timing is conservative. But "
                     f"{len(mid):,} mid-month rows of 1986-89 are in the files although 'original reports then were compiled "
                     "on an end-of-month basis' (so those values were probably never published at the time); D3 gives them "
                     "the month-end release date. The headline panel drops them (same avail_date), the long table keeps "
                     f"them. Likewise the files hold weekly rows from mid-1992 ({wk['report_date'].nunique()} dates to 2000-09) "
                     "while the report was biweekly until 2000; whether the off-week rows were published in real time is "
                     "not documented. Use only month-end rows before 1990 and treat 1992-2000 off-week rows as "
                     "possibly non-public."))
    syn["pre_1990_mid_month_rows"] = int(len(mid))
    inv.append({"issue": "1986-89 mid-month rows carry the month-end release date although the CFTC then published "
                         "end-of-month reports only (long table; the headline panel drops them)",
                "rows_long_table": int(len(mid)), "status": "possible (publication of these rows is undocumented)"})
    return out, syn, inv


def _names_listed_crawler(text: str) -> bool:
    """True if `text` names one of the AI training crawlers of ROBOTS_AI_AGENTS_SHA256 (compared by hash)."""
    return any(_sha_name(t) in ROBOTS_AI_AGENTS_SHA256 for t in set(re.findall(r"[A-Za-z][A-Za-z0-9-]+", text)))


def terms_synthesis(det: dict, d3: dict) -> tuple[list, dict]:
    tr = det.get("terms")
    if not tr:
        return [], {}
    pages = tr["pages"]
    checked = [p for p in pages if not p.get("skipped")]
    skipped = {p["source"]: p["skipped"] for p in pages if p.get("skipped")}
    found = {p["source"]: all(q["found"] for q in p["quotes"]) for p in checked}
    missing = {p["source"]: [q["text"] for q in p["quotes"] if not q["found"]] for p in checked
               if not all(q["found"] for q in p["quotes"])}
    d3_terms = json.dumps(d3.get("terms_of_use", {}))
    d3_has = {"condition_of_access_preamble": "As a condition of accessing" in d3_terms,
              "content_signal_line_incl_use_reference": "use=reference" in d3_terms,
              "ai_train_definition": "training or fine-tuning" in d3_terms,
              "ai_training_crawler_disallow_list": (_names_listed_crawler(d3_terms)
                                                    or "training crawler" in d3_terms.lower()),
              "definition_of_use_signal": "how AI systems may consume" in d3_terms,
              "ai_input_not_set_neither_grants_nor_restricts": "ai-input" in d3_terms,
              "eu_dsm_article_4_reservation": "2019/790" in d3_terms}
    omitted = [k for k, v in d3_has.items() if not v]
    fw = [s for s in found if s.startswith(("FINRA", "Wikimedia"))]
    skip_pages = ("the FINRA website / API terms and the Wikimedia User-Agent and rate-limit rules quoted for the skip "
                  "decisions are verbatim on the current pages, so the skips were right"
                  if fw and all(found[s] for s in fw) else
                  "the FINRA and Wikimedia pages behind the skip decisions were not re-opened in this run")
    out = [check("G1_terms_of_use_notes", "re-open every terms / robots page D3 cites (and the pages behind its skip "
                 "decisions) and compare with D3's notes", "minor_issue" if (omitted or missing) else "pass",
                 f"Quotes found per page: {found}. " + (f"Not found: {missing}. " if missing else "") +
                 (f"Not re-opened: {skipped}. " if skipped else "") +
                 "D3's notes are accurate: CFTC web policy (public domain, acknowledgement requested), robots.txt "
                 "'User-agent: * / Content-Signal: search=yes,ai-train=no,use=reference / Allow: /' with its 'condition of "
                 f"accessing this website' preamble, PRE Crawl-delay 1; {skip_pages}. D3 leaves out: "
                 + ", ".join(omitted) + ". In particular the same robots.txt lists named AI training crawlers under "
                 "'# Training crawlers' with 'Disallow: /'. The downloads used a generic user agent under "
                 "'User-agent: *' (allowed) and no training is involved, but the restriction should be written next to "
                 "the data, together with 'ai-input' being unset (neither granted nor restricted) and the EU DSM Art. 4 "
                 "rights reservation.")]
    return out, {"pages_checked": len(checked), "all_quotes_found": found, "missing_quotes": missing,
                 "pages_not_reopened": skipped, "d3_terms_note_contains": d3_has}


VERDICT_ORDER = {"fail": 0, "minor_issue": 1, "not_checked": 2, "pass": 3}


def synthesize(res: dict, L: pd.DataFrame, W: pd.DataFrame, sess: pd.DatetimeIndex, d3: dict) -> dict:
    det = res["details"]
    tchk, tsyn, inv = timing_synthesis(L, W, sess, det)
    gchk, gsyn = terms_synthesis(det, d3)
    res["checks"] += tchk + gchk
    res["checks"].sort(key=lambda c: c["id"])
    res["look_ahead_inventory"] = inv
    res["timing_synthesis"] = tsyn
    res["terms_synthesis"] = gsyn
    res["verdict_counts"] = pd.Series([c["verdict"] for c in res["checks"]]).value_counts().to_dict()
    return res


def final_report(res: dict) -> dict:
    """Timing verdict, fixes and summaries (wording fixed here; every number comes from the checks / details)."""
    det, ts = res["details"], res.get("timing_synthesis", {})
    inv = res.get("look_ahead_inventory", [])
    bf = ts.get("backfill", {})
    ap = ts.get("archive_postings", {})
    rev = ts.get("revisions", [])
    late = [x for x in ap.get("non_on_time_dates", []) if x["category"] == "late_release"]
    after = [x for x in ap.get("non_on_time_dates", []) if x["category"] == "posted_after_close"]
    unres = [x for x in ap.get("non_on_time_dates", []) if x["category"] == "unresolved"]
    rr = det.get("rule_reimplementation", {})
    q = det.get("quality", {})
    lost = q.get("report_dates_not_in_headline_panel", {}).get("codes_lost_by_drop_duplicates", [])
    f1 = det.get("update_mode", {})
    uni = det.get("universe", {})
    cc = ap.get("category_counts", {})
    res["timing_verdict"] = (
        "NOT look-ahead-free as stated. The release-time convention itself is right (15:30 America/New_York on the 3rd "
        f"federal business day, 2nd from 2026-12-14; {cc.get('on_time', 0)} of {ap.get('n_report_dates', 0)} report dates "
        "since 2018 are stamped on D3's release date at 15:18-15:44 ET in both EST and EDT, the rest are explained by archive "
        f"mechanics or announced revisions; an independent holiday-rule implementation agrees on {rr.get('n_equal')}/"
        f"{rr.get('n_rule_dates_compared')} dates and every difference is D3 being later). The look-ahead comes from dating "
        "data that did not exist yet at the normal release: (1) back-filled history - TFF rows before 2010-07-20 "
        f"({bf.get('tff', {}).get('rows', 0):,} rows, {bf.get('tff', {}).get('headline_cells', 0):,} headline cells) were "
        "first published on 2010-12-03 and disaggregated rows before 2009-09-01 "
        f"({bf.get('disagg', {}).get('rows', 0):,} rows, {bf.get('disagg', {}).get('headline_cells', 0):,} cells) on "
        "2009-10-20, both back-cast with later trader classifications, yet carry 2006-2010 release dates (up to "
        f"{max(bf.get('tff', {}).get('lookahead_days_min_max', [0, 0]))} days early); (2) latest-vintage values dated at "
        f"first release: {len(rev)} announced revisions / late publications touch "
        f"{sum(x['rows_affected'] for x in rev):,} rows, the largest being the July-2008 retroactive reclassification of "
        "NYMEX CL/NG legacy positions for 2007-07-03..2008-07-08 (public 2008-07-25, up to ~1 year early); (3) one wrong "
        "override: " + "; ".join(f"the {x['report_date']} report was first posted {x['archive_stamp_et'][:16]} ET, D3 says "
                                 f"{x['d3_release'][:10]} ({x['lookahead_sessions_avail_date']} sessions early"
                                 + (f"; the CFTC's schedule update of {EXTERNAL_CONFIRMATION[x['report_date']]['published']} "
                                    "also gave 2025-12-31" if x['report_date'] in EXTERNAL_CONFIRMATION else "") + ")"
                                 for x in late)
        + "; (4) " + f"{len(after)} reports posted after the 16:00 close on the release day (avail_close one session early; "
        "avail_date fine); (5) unresolved: " + ", ".join(f"{x['report_date']} (possibly {x['lookahead_sessions_avail_date']} "
                                                         "sessions early)" for x in unres)
        + ". Legacy-report signals from 1986 (month-end rows) to 2026 using avail_date are look-ahead-free apart from the "
          "revision weeks listed in look_ahead_inventory; TFF and disaggregated signals are not usable before 2010-12-06 / "
          "2009-10-21 without the back-fill fix.")
    fixes = [
        "Back-fill: give TFF rows with report_date < 2010-07-20 the release date 2010-12-03 (first usable session "
        f"{bf.get('tff', {}).get('first_usable_session')}) and disaggregated rows < 2009-09-01 the release date 2009-10-20 "
        f"(session {bf.get('disagg', {}).get('first_usable_session')}), add a 'realtime' flag, and rebuild the headline "
        "panel so the *_lev/_am/_dealer/_othrept (financial) and *_mm/_pm/_swap/_othrept (commodity) columns start with a "
        "single history dump on those sessions; better, exclude the back-cast history from signal evaluation.",
        "Revisions: add a 'values_public_date' (or mask) for the announced revisions: legacy CL/NG 2007-07-03..2008-07-08 "
        "-> 2008-07-25; VIX 2009-11-17/24, 2009-12-01 -> 2009-12-08; NG_ice 2010-04-20 -> 2010-04-28; FX 2010-05-18 -> "
        "2010-05-27; NG combined 2011-05-31 -> 2011-06-08; CL_ice combined 2012-10-30 -> 2012-11-09; all markets 2012-11-27 "
        "-> 2012-12-05; tff_comb 2014-04-22 -> 2014-04-28; 2017-03-28 (Treasuries, DXY, S&P) -> 2017-04-04; legacy "
        "concentration ratios 2018-09-18 -> 2018-09-26; 2019-03-26 (ZN, VIX, MXN, ES, NQ, GC, SI, 13874+, 20974+) -> "
        "2019-04-03. Extend known_issues with the ones it does not list, or rebuild first-release values from the weekly "
        "HTML archive where a file was never re-posted.",
        "Overrides: set OVERRIDES['2025-12-23'] to 2025-12-31 (CFTC schedule update of 2025-12-19: 'COT reports data for "
        "December 23 will be released on December 31, 2025.') and drop the claim that the Christmas-2025 executive-order "
        "days were not honoured; set 2019-01-08 to 2019-02-12 (the archive stamp; costs two sessions at most); for "
        "2025-09-09, 2025-11-04 and 2025-11-10 move avail_close to the next session (postings at 21:11, 16:29 and 16:13 ET).",
        "Update mode: download() treats the previous year as closed after Jan 20 and skips existing files, but the 2026 "
        "files on disk were downloaded 2027-01-01, before the last 2026 report (as of 2026-12-30, released 2027-01-04); an "
        "update run after 2027-01-20 will never fetch it. Decide 'closed' from the stored file's download time or "
        "Last-Modified (closed only if downloaded after Jan 20 of the next year), or always send a conditional GET for the "
        "previous year (a 304 costs nothing).",
        "Headline panel: replace drop_duplicates('avail_date', keep='last') with a per-column last-non-missing combination "
        "(groupby(avail_date).last() after sorting by report_date) so markets that reported only on the dropped as-of date "
        "are kept (" + "; ".join(f"{x['dropped_as_of']}: {len(x['codes_only_on_dropped_date'])} codes" for x in lost) + ").",
        "Headline panel splices: keep the old GBP contract 096741 until the new 096742 is the larger one (1988-04-29.."
        "1988-05-31 currently use the thin new contract); note the RUT CME->ICE migration week 2008-09-16 (+0.6 log OI, both "
        "venues open) next to the 2017 one; SP400 omits the big S&P 400 contract 338741 (1992-2008), so SP400 positioning "
        "before 2008 covers the E-mini only (from 2002-11) - add it with weight 5 or start SP400 in 2008.",
        "Pre-2001 rows: flag (or drop from the long table) the 1986-89 mid-month rows, which the CFTC did not publish at the "
        "time (monthly end-of-month reports), and flag the 1992-2000 off-week rows (biweekly publication).",
        "Terms notes: add that the same CFTC robots.txt disallows named AI training crawlers site-wide under "
        "'# Training crawlers', that 'use' means 'how AI systems may consume the content "
        "(immediate, reference, or full)' (use=reference is set), that ai-input is unset (neither granted nor restricted), "
        "and that the signals are reservations of rights under EU Directive 2019/790 Art. 4; keep the acknowledgement "
        "request ('CFTC be given appropriate acknowledgement') in every output that uses the data.",
        "Universe: for cross-market signals build a point-in-time market list from all CFTC codes (e.g. all financial "
        "contracts above an OI threshold on each date) instead of the 2027 hand-picked list; per-market time-series tests "
        "are fine.",
    ]
    res["fixes_needed"] = fixes
    res["survivorship_and_universe"] = {
        "verdict": next((c["verdict"] for c in res["checks"] if c["id"].startswith("S1")), "not_checked"),
        "summary": "Today's (2027) hand-picked list of markets; within each market the history is complete incl. delisted "
                   "predecessor contracts (point-in-time per market), but across instruments the list is not point-in-time "
                   "(dead markets such as Eurodollar 1986-2023 or the Russian ruble are absent).",
        "by_group": uni.get("by_group"), "sp400_big_vs_emini_mean_oi": uni.get("sp400_mean_oi_by_year_big_vs_emini")}
    res["update_mode"] = {"closure_rule_simulation": f1.get("closure_rule_simulation"),
                          "update_run": f1.get("update_run"), "fresh_install_2026": f1.get("fresh_install_2026")}
    return res


# ============================================================================ main
# sections that need web responses (skipped when offline with an empty cache)
WEB_SECTIONS = ("pre_values", "pre_coverage", "headline_recompute", "oi_units", "archive_values", "last_modified_scan",
                "announcements", "backfill", "terms")


def public_target(path: Path) -> bool:
    """True if path lies under results/ or report/ (hand-redacted public snapshots this script must not overwrite)."""
    rp = Path(path).resolve()
    return any(rp == d.resolve() or d.resolve() in rp.parents for d in PUBLIC_DIRS)


def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return Path(path).name


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", default=str(Path(tempfile.gettempdir()) / "d3v_cache"))
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--online", action="store_true",
                    help="allow web requests (default: offline, cached responses only, no request sent)")
    ap.add_argument("--offline", action="store_true", help=argparse.SUPPRESS)   # old flag; offline is the default now
    ap.add_argument("--out", default=None, help=f"output JSON (default data/private_results/{OUT_NAME})")
    ap.add_argument("--skip-update-test", action="store_true")
    ap.add_argument("--rerun-update-test", action="store_true", help="repeat the networked fetcher re-run even if a result "
                    "from an earlier run is in --work-dir")
    ap.add_argument("--only", nargs="*", help="run only these sections (A B C D E F G)")
    a = ap.parse_args(argv)
    if a.out is not None and public_target(Path(a.out)):
        print(f"REFUSED: {_rel(Path(a.out))} is under results/ or report/. The public copy is a hand-redacted snapshot "
              f"and is never overwritten by this script. Nothing was written. Default output: "
              f"data/private_results/{OUT_NAME} (or pass --out outside results/ and report/).", file=sys.stderr)
        return 2
    online = a.online and not a.offline
    web = Web(Path(a.cache_dir), offline=not online)
    # offline (the default) with an empty cache: the sections that need web responses are skipped (not_checked)
    cached = any(re.fullmatch(r"[0-9a-f]{40}\.json", q.name) for q in Path(a.cache_dir).glob("*.json"))
    skip_web = not online and not cached
    offline_skipped = []
    work = Path(a.work_dir) if a.work_dir else Path(tempfile.mkdtemp(prefix="d3v_work_"))
    work.mkdir(parents=True, exist_ok=True)
    def rng(k):                                          # independent stream per section: sections can run alone
        return np.random.default_rng([SEED, k])
    t0 = time.time()
    L, W, d3 = load()
    sess = sessions_independent()
    res = {"prefix": "D3V", "verifies": "results/D3_data.json (CFTC COT: data/clean/cftc_cot_w.parquet, cftc_cot_net_w.parquet)",
           "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "seed": SEED,
           "script": "experiments/D3V_data_check.py", "checks": [], "details": {}, "errors": {}}
    sections = [("A", "structure", lambda: structural_checks(L, W, sess)),
                ("B", "pre_values", lambda: spot_checks_pre(web, L, rng(1))),
                ("B", "pre_coverage", lambda: coverage_vs_pre(web, L)),
                ("B", "headline_recompute", lambda: recompute_headline(web, L, W, rng(2))),
                ("B", "oi_units", lambda: oi_units_check_wrapped(web, W)),
                ("C", "archive_values", lambda: archive_checks(web, L, rng(3))),
                ("D", "last_modified_scan", lambda: last_modified_scan(web, L)),
                ("D", "announcements", lambda: announcements_check(web, L)),
                ("D", "backfill", lambda: backfill_check(web, L, W)),
                ("D", "rule_reimplementation", lambda: ([], holiday_rule_reimplementation(L))),
                ("E", "quality", lambda: quality_checks(L, W)),
                ("F", "update_mode", lambda: update_mode_tests(work, online and not a.skip_update_test,
                                                               a.rerun_update_test)),
                ("S", "universe", lambda: universe_checks(L)),
                ("G", "terms", lambda: terms_check(web))]
    for sec, name, fn in sections:
        if a.only and sec not in a.only:
            continue
        if skip_web and name in WEB_SECTIONS:
            offline_skipped.append(name)
            res["checks"].append(check(f"{sec}0_{name}_offline", f"{name} (needs web responses)", "not_checked",
                                       "skipped: offline run (the default) and --cache-dir holds no cached web "
                                       "responses; pass --online to fetch them"))
            continue
        print(f"[{time.time()-t0:6.0f}s] {sec}:{name}", flush=True)
        try:
            chk, det = fn()
            res["checks"] += chk
            res["details"][name] = det
        except Exception as e:
            res["errors"][name] = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"
            print("   ERROR", res["errors"][name], flush=True)
    if not a.only:
        try:
            synthesize(res, L, W, sess, d3)
            final_report(res)
        except Exception as e:
            res["errors"]["synthesis"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-2500:]}"
            print("   ERROR", res["errors"]["synthesis"], flush=True)
    if offline_skipped:
        res["offline_skipped_sections"] = offline_skipped
        res["timing_verdict"] = ("not derived in this run: offline (the default) with no cached web responses, so the "
                                 "archive posting times, announcements and back-fill evidence were not read. Skipped: "
                                 + ", ".join(offline_skipped) + ". Re-run with --online (or with the cache of an online "
                                 "run) for the full check.")
    res["web"] = {"requests_sent": web.n_requests, "cache_hits": web.n_cached, "errors": web.errors[:20],
                  "skipped": web.skipped[:50], "online": online,
                  "user_agent": UA, "wikimedia_user_agent": "from WIKI_USER_AGENT (not stored)",
                  "min_interval_s": web.min_interval,
                  "unreachable": "web.archive.org (egress proxy closes the tunnel: 'ws_closed_mid_exchange'); not used"}
    import resource
    res["resources"] = {"peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
                        "seconds": round(time.time() - t0, 1), "work_dir": "<work dir>"}
    dump = json.dumps(res, indent=1, default=str)
    if a.only or res["errors"]:
        tmp = Path(a.cache_dir) / "D3V_data_check.partial.json"
        tmp.write_text(dump)
        print(f"done in {time.time()-t0:.0f}s; {web.n_requests} requests; partial result in {tmp}"
              + (f"; errors in {list(res['errors'])}" if res["errors"] else ""), flush=True)
    else:
        out = Path(a.out) if a.out is not None else data_terms.private_path(OUT_NAME)
        if public_target(out):                       # second guard, right before the write
            print(f"REFUSED: {_rel(out)} is under results/ or report/; nothing written.", file=sys.stderr)
            return 2
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(dump)
        print(f"done in {time.time()-t0:.0f}s; {web.n_requests} requests; wrote {_rel(out)}", flush=True)
    return res


if __name__ == "__main__":
    r = main()
    sys.exit(r if isinstance(r, int) else 0)
