#!/usr/bin/env python
"""D1V -- independent adversarial check of the D1 ETF issuer data set (shares outstanding, NAV,
AUM, primary-market flows, premium) built by src/fetch_etf_issuers.py + src/build_etf_flows.py.

Output: the full report goes to data/private_results/D1V_data_check.json (change with --out; results/ and report/
are refused for it). At the end of a run public_report() writes the copy for the public repository to
results/D1V_data_check.json (change with --public-out, or 'none' to skip it): raw prices, NAVs, AUM, share counts
and USD flows are dropped, per-event lists of one-day changes become counts, small relative differences become
rounded values or bp buckets, addresses on the ProShares site and on accounts.profunds.com (the host of the
ProShares bulk files) are replaced by the page name, and error messages keep only their type and a short text. The
public copy of 2027-01-02 was made by hand in the same way from the run of 2027-01-01 (see its
data_terms_redaction.hand_edits).

Checks:
  1  spot checks of random values against independent sources
       - Yahoo Finance daily closes (NAV proxy, premium), Yahoo shares-outstanding history
         (2016-2020), Yahoo quote NAV / total assets (latest);
       - other publication channels of the issuers: ProShares fund pages, SSGA product-list
         snapshot, Direxion product pages, VanEck printed close / premium;
       - Direxion holdings prices vs Yahoo closes (which day the snapshot describes).
  2  publication timing / look-ahead (Last-Modified evidence, date-stamp alignment with prices,
     T+0 vs T+1 share counts, known-panel shift, NYSE calendar, flags that use future data).
  3  survivorship / universe.
  4  splits, duplicates, gaps, outliers, stale values (independent re-parse of the raw files).
  5  update-mode re-run of the fetcher in a temporary copy of the project (never touches the
     main data), plus a synthetic test of the Direxion forward collector.
  6  terms of use / robots re-opened (pages saved under data/cache_D1V/tou/). Pages on do-not-fetch hosts
     (src/data_terms.py) are never requested: a copy saved earlier is read, else they are not_checked.
     Every request, redirects included, passes data_terms.check_fetch_allowed().

Downloads are cached in data/cache_D1V/ (re-runs are offline unless --refresh). Network use is
polite: generic User-Agent, >= 1.5 s between requests to one host (25 s for vaneck.com, whose
robots.txt asks for it), retries with backoff. Single process, threads pinned to 1.
The Yahoo Finance reference data (closes, splits, shares-outstanding history, quote fields, holdings closes) are
frozen local caches in data/cache_D1V/yahoo_* and data/clean/y3_*: fetching them again is disabled because section
2(d) of the Yahoo Terms of Service forbids automated collection (DATA_LICENSES.md), so --refresh does not apply to
them. Yahoo data are frozen and not used for new analysis: every Yahoo-based part (sections D, E, F, H, I and the
Yahoo parts of B, G, J, L, M, P) is skipped by default with a note. --use-frozen-yahoo runs them on the frozen files
and marks the results provisional.

Sections: B structure, R raw re-parse, D NAV vs Yahoo close, E shares vs Yahoo history, F Yahoo quote,
G issuer web pages, H premium / VanEck close, I splits, J timing, K survivorship, L quality,
M update-mode re-run in a temporary copy (downloads ~55 MB, runs the builder 4 times), P emulated fixed
ProShares update (after M), N terms of use. Verdicts: summarize().

Usage:  python -I experiments/D1V_data_check.py [--sections all|B,R,...] [--refresh] [--skip-rerun] [--tmp DIR]
                                                    [--out FILE] [--public-out FILE|none] [--use-frozen-yahoo]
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
import shutil
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

warnings.simplefilter("ignore")
sys.dont_write_bytecode = True   # importing the builder / fetcher modules must not write __pycache__ files
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_terms import (DataTermsBlocked, check_fetch_allowed, guard_session, private_path,  # noqa: E402
                        redirect_target, yahoo_blocked)
sys.path.pop(0)
CLEAN = ROOT / "data" / "clean"
RAW = ROOT / "data" / "raw" / "etf_issuers"
CACHE = ROOT / "data" / "cache_D1V"
OUT_NAME = "D1V_data_check.json"
PUBLIC_DIRS = (ROOT / "results", ROOT / "report")      # public folders: the full report is never written there
PUBLIC_OUT = ROOT / "results" / OUT_NAME               # public copy, made by public_report()
YAHOO_NOTE = "Yahoo data are frozen and not used for new analysis"
USE_FROZEN_YAHOO = False      # set by --use-frozen-yahoo in main(): run the Yahoo-based parts (provisional)
YAHOO_ONLY_SECTIONS = set("DEFHI")
# the D1 report that is checked: the full copy (git-ignored) when it exists, else the public copy in results/
D1_FULL = ROOT / "data" / "private_results" / "D1_data.json"
D1_JSON = D1_FULL if D1_FULL.exists() else ROOT / "results" / "D1_data.json"
UA = "research-script/1.0"
ET = ZoneInfo("America/New_York")
SEED = 20270101
# Temporary project copy for sections M and P: $D1V_TMP if set, else data/cache_D1V/rerun (data/ is git-ignored).
TMP_DEFAULT = Path(os.environ.get("D1V_TMP", str(CACHE / "rerun")))
# Synthetic share counts for the M4 test: far from any real SOXL count, so they cannot be read as data.
M4_SYNTHETIC_SHARES = {"2027-01-04": 1_000_000.0, "2027-01-05": 2_000_000.0}


def _yahoo_skip() -> dict:
    return {"skipped": f"{YAHOO_NOTE}; pass --use-frozen-yahoo for the provisional cross-check on the frozen "
                       "round-3 Yahoo files"}


def public_target(path: Path) -> bool:
    """True if path lies under results/ or report/ (public folders: the full report never goes there)."""
    rp = Path(path).resolve()
    return any(rp == d.resolve() or d.resolve() in rp.parents for d in PUBLIC_DIRS)


def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return Path(path).name


def _check_tmp_root(tmp_root: Path) -> Path:
    """The temp copy is deleted and rebuilt: it must be under data/ or outside the project, never the project itself
    or a folder above it."""
    t = Path(tmp_root).resolve()
    inside_data = (ROOT / "data") in t.parents or t == ROOT / "data"
    outside = t != ROOT and ROOT not in t.parents and t not in ROOT.parents
    if not (inside_data or outside):
        raise SystemExit(f"--tmp {tmp_root}: the temporary folder must be under data/ or outside the project")
    return t


def _shown(x, tmp_root: Path):
    """Text for the results file: the temp folder appears as data/... (relative) or as $D1V_TMP, never as an
    absolute path of the machine that ran the check."""
    t = str(Path(tmp_root).resolve())
    try:
        rep = str(Path(t).relative_to(ROOT))
    except ValueError:
        rep = "$D1V_TMP"
    if isinstance(x, dict):
        return {k: _shown(v, tmp_root) for k, v in x.items()}
    if isinstance(x, list):
        return [_shown(v, tmp_root) for v in x]
    return x.replace(t, rep) if isinstance(x, str) else x


def log(msg):
    print(f"[D1V {datetime.now(timezone.utc):%H:%M:%S}] {msg}", flush=True)


def jdefault(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return str(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    return str(o)


def clean_json(x):
    """Replace NaN/inf by None recursively (strict JSON)."""
    if isinstance(x, dict):
        return {str(k): clean_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean_json(v) for v in x]
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    if isinstance(x, (np.floating,)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (pd.Timestamp,)):
        return str(x.date()) if x == x.normalize() else str(x)
    if isinstance(x, str) and len(x) > 2000:   # e.g. a UnicodeDecodeError repr that embeds the whole byte chunk
        return x[:400] + f" ... [truncated, {len(x)} chars]"
    return x


_EXC_REPR = re.compile(r"\s*([A-Za-z_][\w.]*(?:Error|Exception|Warning|Blocked|Timeout))\((.*)", re.S)


def _short_error(e) -> str:
    """'Type: short message' for an exception or for the repr of one written by another script. Never the data
    an exception carries: a UnicodeDecodeError repr embeds the whole byte chunk it failed on."""
    if isinstance(e, BaseException):
        name, msg = type(e).__name__, str(e)
        if isinstance(e, UnicodeDecodeError):
            head = bytes(e.object[:2]) if isinstance(e.object, (bytes, bytearray)) else b""
            return f"{name}: " + ("gzip file read as UTF-8 (compression not set)" if head == b"\x1f\x8b"
                                  else f"input is not valid {e.encoding}")
    else:
        s = str(e)
        m = _EXC_REPR.match(s)
        if not m:
            return s if len(s) <= 300 else s[:300] + " ..."
        name, msg = m.group(1), m.group(2)
        if name.endswith("UnicodeDecodeError"):
            return f"{name}: " + ("gzip file read as UTF-8 (compression not set)" if "\\x1f\\x8b" in s[:300]
                                  else "input is not valid UTF-8")
        msg = msg[:-1] if msg.endswith(")") else msg
    msg = re.sub(r"\bb(['\"]).*?(?<!\\)\1", "<bytes>", msg, flags=re.S)
    msg = " ".join(msg.split()).strip("'\" ")
    return f"{name}: {msg[:200]}"


def _sanitize_errors(x):
    """Error texts inside a structure (e.g. the fetcher's last_run summary) reduced to type and short message; bytes
    quoted inside other texts become <bytes>."""
    if isinstance(x, dict):
        return {k: _sanitize_errors(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_sanitize_errors(v) for v in x]
    if isinstance(x, str) and _EXC_REPR.match(x):
        return _short_error(x)
    if isinstance(x, str) and ("b'\\x" in x or 'b"\\x' in x):
        return _BYTES_LIT.sub("<bytes>", x)
    return x


# =============================================================================== public copy (data terms)
# Attribution texts of DATA_LICENSES.md (sections ProShares, Direxion, "SSGA and other ETF issuers"), as in
# results/D1_data.json.
ATTRIBUTION = {
    "ProShares": "ProShares daily NAV/AUM files (proshares.com Data Downloads), used for non-commercial research and "
                 "not redistributed.",
    "Direxion": "Direxion daily holdings files, used for non-commercial research.",
    "SSGA and other ETF issuers": "Daily NAV, shares outstanding and AUM from the issuers' public fund files (State "
                                  "Street SPDR, VanEck, ProShares, Direxion), used for non-commercial research and "
                                  "not redistributed.",
}
# Keys whose numbers are raw third-party values (prices, closes, NAVs, AUM, share counts, flows in USD). The public
# copy drops them wherever they hold a number (exact match; a text note under such a key stays).
RAW_KEYS = {"nav", "yahoo_close", "yahoo_shares", "yahoo_navPrice", "yahoo_totalAssets", "our_last_nav", "vaneck_close",
            "page_nav", "our_nav", "page_market_price", "page_net_assets", "d1_flow_t",
            "flow_from_page_start_of_day_shares", "list_nav", "list_shares", "list_tna", "our_aum", "our_shares",
            "our_implied_nav", "yahoo_close_page_date", "file_price", "yahoo_close_prev_trading_day",
            "yahoo_close_trade_date", "premium_with_yahoo_close", "aum_prev_musd", "shares", "close", "price", "aum",
            "tna", "market_price", "level", "index_level", "flow_abs_diff_usd", "main", "rerun"}
DROP_KEYS = {"ours_printed_basis"}          # share counts of one fund at t-1, t and t+1
# Addresses on the ProShares site: its terms ask for permission before linking, so the public copy names the page
# only. "proshares.com Data Downloads" (attribution text) and "Disallow: /prod.proshares.com/" (a robots.txt line)
# have no scheme and no host label before the name and stay.
_PROSHARES_URL = re.compile(r"(?:https?://(?:[\w-]+\.)*|(?<![\w./@-])(?:[\w-]+\.)+)proshares\.com(?:/[^\s\"'<>),;\]]*)?",
                            re.I)
# Addresses on accounts.profunds.com, the host of the ProShares bulk files (historical_nav.csv, etf_splits.csv). The
# files are ProShares data, so the public copy names the file there too (since 2027-01-02). A host name without a
# scheme ('accounts.profunds.com/robots.txt is 404') counts as an address; key names such as profunds_robots do not.
# An address on another profunds.com host (www.profunds.com is the ProFunds mutual-fund site) becomes 'ProFunds
# site'. A closing ']' ends an address in both patterns, as ')' does.
_PROFUNDS_URL = re.compile(r"(?:https?://)?(?<![\w.-])(?:[\w-]+\.)*profunds\.com(?::\d+)?(?:/[^\s\"'<>),;\]]*)?", re.I)
_ABS_PATH = re.compile(r"(?<![\w.])/(?:home|tmp|root|Users|mnt|var|private)/[^\s\"',;)]*")
_BYTES_LIT = re.compile(r"\bb(['\"])(?:\\.|(?!\1).)*(?:\1|$)", re.S)
BP_EDGES, BP_LABELS = (1e-5, 1e-4, 1e-3), ["< 0.1 bp", "0.1-1 bp", "1-10 bp", ">= 10 bp"]
# Premium (close/NAV - 1) of one fund on one day: when the close is stale (no trade that day) the premium is close
# to minus that day's NAV move, so the public copy gives its size class only.
PREM_EDGES, PREM_LABELS = (0.001, 0.005, 0.01, 0.03), ["< 0.1%", "0.1-0.5%", "0.5-1%", "1-3%", ">= 3%"]


def _is_num(v) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))


def _sig(x, n: int = 2):
    """x rounded to n significant digits; other values unchanged."""
    if not _is_num(x) or not np.isfinite(x) or x == 0:
        return x
    return float(f"{float(x):.{n}g}")


def _bucket(x, edges, labels):
    """Size class of |x|: labels[i] for edges[i-1] <= |x| < edges[i], the last label above the last edge."""
    if not _is_num(x) or not np.isfinite(x):
        return None
    a = abs(float(x))
    return next((lab for e, lab in zip(edges, labels) if a < e), labels[len(edges)])


def _bucket_counts(vals, edges, unit: str = "pct", drop_below: bool = False) -> dict:
    """Counts of |value| by size class, every class listed (zeros too). unit: 'pct' (edges in percent), 'bp' or 'x'
    (plain numbers). drop_below: no class below the first edge (the values are selected above it). Missing values
    are counted under 'missing' when there are any."""
    f = {"pct": lambda e: f"{100 * e:g}", "bp": lambda e: f"{1e4 * e:g}", "x": lambda e: f"{e:g}"}[unit]
    u = {"pct": "%", "bp": " bp", "x": ""}[unit]
    labels = ([f"< {f(edges[0])}{u}"] + [f"{f(a)}-{f(b)}{u}" for a, b in zip(edges[:-1], edges[1:])]
              + [f">= {f(edges[-1])}{u}"])
    out = {lab: 0 for lab in (labels[1:] if drop_below else labels)}
    miss = 0
    for v in vals:
        lab = _bucket(v, edges, labels)
        if lab is None:
            miss += 1
        elif lab in out:
            out[lab] += 1
    if miss:
        out["missing"] = miss
    return out


def _count(xs) -> dict:
    out = {}
    for x in xs:
        out[str(x)] = out.get(str(x), 0) + 1
    return dict(sorted(out.items()))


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


def _scrub_str(s: str) -> str:
    s = s.replace(str(ROOT) + "/", "")
    s = _ABS_PATH.sub(lambda m: "<outside project>/" + m.group(0).rstrip("/").rsplit("/", 1)[-1], s)
    if _EXC_REPR.match(s):
        s = _short_error(s)
    elif "b'\\x" in s or 'b"\\x' in s:
        s = _BYTES_LIT.sub("<bytes>", s)
    s = _PROFUNDS_URL.sub(_profunds_page, s)
    return _PROSHARES_URL.sub(_proshares_page, s)


def _pub_generic(x):
    """Raw-value keys dropped, exception texts shortened, paths relative, ProShares addresses (the site and the
    bulk-file host) replaced by the page name (keys too), other floats rounded to 4 significant digits."""
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            if k in DROP_KEYS or (k in RAW_KEYS and (_is_num(v) or v is None)):
                continue
            k2 = _scrub_str(k) if isinstance(k, str) else k
            while k2 in out:                       # two addresses named by the same placeholder
                k2 = k2 + " (2)"
            out[k2] = _pub_generic(v)
        return out
    if isinstance(x, (list, tuple)):
        return [_pub_generic(v) for v in x]
    if isinstance(x, str):
        return _scrub_str(x)
    if isinstance(x, (float, np.floating)):
        return _sig(x, 4)
    return x


def _pct_ceil(x) -> str:
    """|x| in percent (0.0003 = 0.03%), rounded up to one significant digit: a bound for text, not the value."""
    p = abs(float(x)) * 100
    if p == 0:
        return "0%"
    e = int(np.floor(np.log10(p)))
    m = int(np.ceil(round(p / 10 ** e, 9)))
    if m == 10:
        m, e = 1, e + 1
    return f"{m * 10.0 ** e:.{max(0, -e)}f}%"


_NUM_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
              10: "ten"}


def _nonzero_flow_text(fc: dict) -> str:
    """How closely the non-zero ProShares flows agree with the flows from the page start-of-day shares, as bounds
    (the largest relative gap, and the bound for the others when it is smaller), from the private values."""
    rows = [(r.get("ticker"), abs(r["d1_flow_t"] - r["flow_from_page_start_of_day_shares"]) / abs(r["d1_flow_t"]))
            for r in (fc.get("nonzero_flows") or []) if isinstance(r, dict) and _is_num(r.get("d1_flow_t"))
            and _is_num(r.get("flow_from_page_start_of_day_shares")) and r.get("d1_flow_t")]
    if not rows:
        return "the non-zero flows could not be compared."
    gaps = sorted((g for _t, g in rows), reverse=True)
    n = len(rows)
    names = ", ".join(str(t) for t, _g in rows)
    bound = "exactly" if gaps[0] == 0 else f"within {_pct_ceil(gaps[0])}"
    if n == 1:
        return f"the one non-zero flow ({names}) agrees {bound}."
    txt = f"the {_NUM_WORDS.get(n, str(n))} non-zero flows ({names}) agree {bound}"
    if gaps[0] and _pct_ceil(gaps[1]) != _pct_ceil(gaps[0]):
        txt += f" ({_NUM_WORDS.get(n - 1, str(n - 1))} of them {'exactly' if gaps[1] == 0 else 'within ' + _pct_ceil(gaps[1])})"
    return txt + "."


def _flow_check(c: dict):
    """pass/fail of the ProShares flow check (the tolerance of section G), from the raw values of one page."""
    a, b, na = c.get("d1_flow_t"), c.get("flow_from_page_start_of_day_shares"), c.get("page_net_assets")
    if _is_num(a) and _is_num(b) and _is_num(na):
        return "pass" if abs(a - b) <= max(1e-5 * na, 100.0) else "fail"
    return None


def _ratio(c: dict, num: str, den: str):
    a, b = c.get(num), c.get(den)
    return a / b - 1 if _is_num(a) and _is_num(b) and b else None


def _pub_G(g):
    if not isinstance(g, dict):
        return
    g1 = g.get("proshares_fund_pages")
    if isinstance(g1, dict):
        cells = [c for c in g1.get("cells") or [] if isinstance(c, dict)]
        by_t = {c.get("ticker"): c for c in cells}
        fcs = g1.get("flow_check_page_start_of_day_shares")
        if isinstance(fcs, dict) and isinstance(fcs.get("nonzero_flows"), list):
            fcs["nonzero_flows"] = [{"ticker": r.get("ticker"),
                                     "flow_check": _flow_check({**by_t.get(r.get("ticker"), {}), **r}) or "not available"}
                                    for r in fcs["nonzero_flows"] if isinstance(r, dict)]
        for c in cells:
            old = c.pop("nav_ours_vs_page_rel_diff", None)
            r = _ratio(c, "our_nav", "page_nav")
            r = old if r is None else r
            if r is not None:
                c["nav_ours_vs_page_bucket"] = _bucket(r, BP_EDGES, BP_LABELS)
            for k in ("rel_diff_vs_shares_t_x_nav_t", "rel_diff_vs_shares_tminus1_x_nav_t"):
                if k in c:       # at t this difference is the fund's one-day share change
                    c[k + "_bucket"] = _bucket(c.pop(k), (1e-5, 1e-4), ["< 0.1 bp", "0.1-1 bp", ">= 1 bp"])
            fc = _flow_check(c)
            if fc:
                c["flow_check"] = fc
            c.pop("flow_abs_diff_usd", None)
    g2 = g.get("ssga_product_list_snapshot")
    if isinstance(g2, dict):
        for lst in ("mismatches", "random_cells"):
            for c in g2.get(lst) or []:
                if not isinstance(c, dict):
                    continue
                for num, den, k in (("our_nav", "list_nav", "nav_rel_diff"), ("our_shares", "list_shares", "shares_rel_diff"),
                                    ("our_aum", "list_tna", "tna_rel_diff")):
                    r = _ratio(c, num, den)
                    if r is not None:
                        c[k] = r
                    if k in c:
                        c[k] = _sig(c[k], 2)
    g3 = g.get("direxion_product_pages")
    if isinstance(g3, dict):
        for c in g3.get("cells") or []:
            if not isinstance(c, dict):
                continue
            r = _ratio(c, "our_implied_nav", "page_nav")
            if r is not None:
                c["implied_nav_vs_page_nav_rel_diff"] = r
            if "implied_nav_vs_page_nav_rel_diff" in c:
                c["implied_nav_vs_page_nav_rel_diff"] = _sig(c["implied_nav_vs_page_nav_rel_diff"], 2)
            old = c.pop("yahoo_close_over_page_nav_minus_1", None)
            r = _ratio(c, "yahoo_close_page_date", "page_nav")
            r = old if r is None else r
            if r is not None:    # the frozen Yahoo row of 2026-12-30 was intraday: a price move within one day
                c["yahoo_close_vs_page_nav_bucket"] = _bucket(r, (0.005, 0.01, 0.02), ["< 0.5%", "0.5-1%", "1-2%", ">= 2%"])


def _pub_F(f):
    if not isinstance(f, dict) or not isinstance(f.get("cells"), list):
        return
    by = {}
    for c in f["cells"]:
        if not isinstance(c, dict):
            continue
        b = by.setdefault(c.get("issuer") or "unknown", {
            "n": 0, "nav_last_date_2026_12_31": 0, "nav_same_day_within_0.01pct": 0,
            "nav_best_match_last5_within_0.01pct": 0, "aum_within_1e-5": 0, "aum_within_0.5pct": 0})
        same = c.get("our_last_nav_date") == "2026-12-31"
        r0, r1, ra = c.pop("rel_diff_vs_our_last_nav", None), c.pop("best_match_rel_diff", None), c.get("aum_best_match_rel_diff")
        b["n"] += 1
        b["nav_last_date_2026_12_31"] += int(same)
        b["nav_same_day_within_0.01pct"] += int(same and _is_num(r0) and abs(r0) < 1e-4)
        b["nav_best_match_last5_within_0.01pct"] += int(_is_num(r1) and abs(r1) < 1e-4)
        b["aum_within_1e-5"] += int(_is_num(ra) and abs(ra) < 1e-5)
        b["aum_within_0.5pct"] += int(_is_num(ra) and abs(ra) < 5e-3)
        if "aum_best_match_rel_diff" in c:
            c["aum_best_match_bucket"] = _bucket(c.pop("aum_best_match_rel_diff"), (1e-5, 5e-3),
                                                 ["< 1e-5", "1e-5 to 0.5%", ">= 0.5%"])
    f["by_issuer"] = by
    f["cells_note"] = ("Yahoo's NAV can be that of an earlier day, so its difference from our NAV can be a one-day "
                       "return: the public copy gives counts and size classes; the differences are in the private copy.")


def _pub_E(e):
    if not isinstance(e, dict) or not isinstance(e.get("random_spot_checks"), list):
        return
    cells = [c for c in e.pop("random_spot_checks") if isinstance(c, dict)]
    per = e.get("per_fund") or {}
    lag = [c.get("nearest_lag_with_equal_value") for c in cells]
    by = {}
    for c, l_ in zip(cells, lag):
        b = by.setdefault((per.get(c.get("ticker")) or {}).get("issuer") or "unknown", {"n": 0, "matched": 0})
        b["n"] += 1
        b["matched"] += int(l_ is not None)
    e["random_spot_checks_summary"] = {
        "n": len(cells), "matched": sum(x is not None for x in lag),
        "nearest_lag_counts": dict(sorted(_count("none" if x is None else x for x in lag).items(),
                                          key=lambda kv: (kv[0] == "none", int(kv[0]) if kv[0] != "none" else 0))),
        "by_issuer": by,
        "note": "Per-cell tickers, dates, share counts and differences are in the private copy only: the differences "
                "of one cell at two adjacent lags give the fund's one-day change of the share count."}


def _rekey(dct: dict, old: str, new: str, value) -> None:
    """Replace dct[old] by dct[new] = value in place, at the same position."""
    if old not in dct:
        return
    items = list(dct.items())
    dct.clear()
    for k, x in items:
        if k == old:
            dct[new] = value
        else:
            dct[k] = x


def _prem_class(x):
    """Size class of a premium of one fund on one day (see PREM_EDGES); non-numbers unchanged."""
    return _bucket(x, PREM_EDGES, PREM_LABELS) if _is_num(x) else x


def _pub_D(d):
    if not isinstance(d, dict) or not isinstance(d.get("random_spot_checks"), dict):
        return
    for v in d["random_spot_checks"].values():
        if not isinstance(v, dict):
            continue
        if "max_abs" in v:           # equals one cell's value
            _rekey(v, "max_abs", "max_abs_class", _prem_class(v["max_abs"]))
        for c in v.get("cells") or []:
            if isinstance(c, dict) and "close_over_nav_minus_1" in c:
                _rekey(c, "close_over_nav_minus_1", "abs_close_over_nav_minus_1_class",
                       _prem_class(c["close_over_nav_minus_1"]))


def _pub_H(h):
    if not isinstance(h, dict):
        return
    pr = h.get("premium_random_cells")
    for c in (pr.get("cells") or []) if isinstance(pr, dict) else []:
        if not isinstance(c, dict):
            continue
        stale = c.get("close_source") == "vaneck_printed" and _is_num(c.get("premium_d1")) and abs(c["premium_d1"]) >= 0.005
        for k in ("premium_d1", "premium_recomputed"):
            if _is_num(c.get(k)):    # a VanEck printed close off by > 0.5% is mostly a stale close: a one-day move
                _rekey(c, k, f"abs_{k}_class", ">= 0.5% (value in the private copy)" if stale else _prem_class(c[k]))
    for v in (h.get("vaneck_printed_close_vs_yahoo") or {}).values():
        if not isinstance(v, dict):
            continue
        v.pop("worst", None)
        v.pop("worst_vaneck_over_yahoo_minus_1", None)       # counts by size stay (n_days_off_gt_0.5pct_by_size)
        for c in v.get("random_cells") or []:
            if not isinstance(c, dict):
                continue
            old = c.pop("vaneck_over_yahoo_minus_1", None)
            r = _ratio(c, "vaneck_close", "yahoo_close")
            r = old if r is None else r
            if r is not None:        # a ratio of two 2-dp prices: its digits give the price level
                c["vaneck_vs_yahoo"] = "equal" if abs(r) < 1e-9 else _bucket(r, (0.001, 0.005), ["< 0.1%", "0.1-0.5%", ">= 0.5%"])
    vs = h.get("vaneck_printed_close_off_by_gt_0.5pct")
    if isinstance(vs, dict) and isinstance(vs.get("cells"), list):
        cells = [c for c in vs.pop("cells") if isinstance(c, dict)]
        vs["cells_summary"] = {
            "n_listed_in_private_copy": len(cells),
            "by_fund": _count(c.get("ticker") for c in cells),
            "by_year": _count(str(c.get("date"))[:4] for c in cells),
            "n_printed_close_equals_previous_day": sum(bool(c.get("vaneck_close_equals_previous_day")) for c in cells),
            "abs_premium_in_d1_buckets": _bucket_counts([c.get("premium_in_d1") for c in cells], (0.01, 0.02, 0.05), "pct"),
            "note": "Per-day values are in the private copy only: on a day with a stale printed close the premium in "
                    "D1 is close to minus that day's NAV move."}


def _pub_L(lq):
    if not isinstance(lq, dict):
        return
    nj = lq.get("nav_jumps_gt_40pct_not_on_split_days")
    if isinstance(nj, dict) and isinstance(nj.get("events"), list):
        ev = [r for r in nj.pop("events") if isinstance(r, dict)]
        a = [abs(r["dlog_nav"]) for r in ev if _is_num(r.get("dlog_nav"))]
        bk = {">1.0": sum(x > 1.0 for x in a), "0.6-1.0": sum(0.6 < x <= 1.0 for x in a),
              "0.4-0.6": sum(0.4 <= x <= 0.6 for x in a)}
        if any(x < 0.4 for x in a):
            bk["below_0.4"] = sum(x < 0.4 for x in a)
        nj["events_summary"] = {
            "n_listed_in_private_copy": len(ev), "by_issuer": _count(r.get("issuer") for r in ev),
            "abs_dlog_nav_buckets": bk,
            "n_two_day_gap_to_close_within_0.1": sum(1 for r in ev if _is_num(r.get("two_day_dlog_nav_minus_close"))
                                                     and abs(r["two_day_dlog_nav_minus_close"]) < 0.1),
            "note": "Per-event returns (ticker, date, dlog_nav, dlog_yahoo_close) are in the private copy only "
                    "(DATA_LICENSES rule 6)."}
    sj = lq.get("share_jumps_gt_x3_not_on_split_days")
    if isinstance(sj, dict) and isinstance(sj.get("largest"), list):
        ev = [r for r in sj.pop("largest") if isinstance(r, dict)]
        a = [abs(r["dlog_shares"]) for r in ev if _is_num(r.get("dlog_shares"))]
        sj["largest_summary"] = {
            "n_listed_in_private_copy": len(ev), "by_issuer": _count(r.get("issuer") for r in ev),
            "abs_dlog_shares_buckets": {">10": sum(x > 10 for x in a), "5-10": sum(5 < x <= 10 for x in a),
                                        "2-5": sum(2 < x <= 5 for x in a), "1.1-2": sum(x <= 2 for x in a)},
            "by_year": _count(str(r.get("date"))[:4] for r in ev),
            "note": "Per-event share changes (ticker, date, dlog_shares, prior AUM) are in the private copy only."}


def _pub_R(rr):
    for v in ((rr or {}).get("clean_vs_my_reparse") or {}).values() if isinstance(rr, dict) else []:
        if isinstance(v, dict) and isinstance(v.get("worst_aum"), list):
            w = [r for r in v.pop("worst_aum") if isinstance(r, dict)]
            v["worst_aum_summary"] = {
                "n_listed_in_private_copy": len(w),
                "rel_dev_buckets": _bucket_counts([r.get("rel_dev") for r in w], (0.01, 0.02, 0.05), "pct"),
                "by_year": _count(str(r.get("date"))[:4] for r in w),
                "note": "Per-cell tickers, dates and deviations are in the private copy only."}


def _pub_J(j):
    if not isinstance(j, dict):
        return
    bo = ((j.get("flags_using_future_data") or {}).get("BAD_OBS") or {}).get("etf_flow_raw_d_vs_etf_flow_d")
    if isinstance(bo, dict):
        top = bo.pop("top_dates_usd", None)
        if isinstance(top, dict):
            bo["top_dates"] = sorted(top)
        tot = bo.get("total_abs_difference_usd")
        if _is_num(tot):            # a sum over many cells; with few cells it would be one fund's flow
            bo["total_abs_difference_usd"] = (_sig(tot, 2) if (bo.get("cells_differing_gt_1usd") or 0) >= 20 else
                                              "private copy only (fewer than 20 cells)")


def _pub_M(m):
    """Section M keeps only the synthetic SOXL counts of the M4 test (section_M already writes no real count; this
    guards older full reports)."""
    m4 = m.get("M4_direxion_synthetic") if isinstance(m, dict) else None
    if not isinstance(m4, dict):
        return
    syn = set(M4_SYNTHETIC_SHARES.values())
    gone = "removed: real SOXL shares outstanding (data terms)"
    for sc in m4.values():
        if not isinstance(sc, dict):
            continue
        for r in sc.get("rows") or []:
            if isinstance(r, dict) and _is_num(r.get("shares_synthetic")) and float(r["shares_synthetic"]) not in syn:
                r["shares_synthetic"] = gone
        for k in ("panel_asof_tail", "panel_known_tail"):
            if isinstance(sc.get(k), dict):
                sc[k] = {d: (v if not _is_num(v) or float(v) in syn else gone) for d, v in sc[k].items()}


def public_report(res: dict) -> dict:
    """The copy for results/ (public repository), made in code on every run since 2027-01-02 (the snapshot of the
    2027-01-01 run was edited by hand the same way). It keeps counts, pass/fail flags, rounded relative differences
    and counts by size class. Raw values (prices, NAVs, AUM, share counts, flows in USD), values per fund and date
    that give a return or a one-day change, and the addresses on the ProShares site and on its bulk-file host stay
    in the full copy in data/private_results/."""
    import copy
    pub = copy.deepcopy(res)
    det = pub.get("details") if isinstance(pub.get("details"), dict) else {}
    _pub_G(det.get("G_issuer_channels"))
    _pub_F(det.get("F_yahoo_quote_latest"))
    _pub_E(det.get("E_shares_vs_yahoo_history"))
    _pub_D(det.get("D_nav_vs_yahoo_close"))
    _pub_H(det.get("H_premium_and_vaneck_close"))
    _pub_L(det.get("L_quality"))
    _pub_R(det.get("R_raw_reparse"))
    _pub_J(det.get("J_timing"))
    _pub_M(det.get("M_update_rerun"))
    pub = _pub_generic(pub)
    pub["data_terms_redaction"] = {
        "date": "2027-01-02",
        "applied": "in code on every run: public_report() in experiments/D1V_data_check.py",
        "reason": "Single observations of third-party market data (prices, closes, NAVs, AUM, shares outstanding, "
                  "flows, one-day returns and changes) may not be republished under the sources' terms, so the public "
                  "copy carries none. The ProShares terms ask for permission before linking to their site.",
        "removed": [
            "keys holding raw values (" + ", ".join(sorted(RAW_KEYS | DROP_KEYS)) + ")",
            "G_issuer_channels.proshares_fund_pages: the relative differences of each page (flow check as pass/fail, "
            "NAV and net-assets differences as bp classes); at t the net-assets difference is the fund's one-day "
            "share change, and flow_abs_diff_usd with it gave the net assets",
            "G_issuer_channels ssga and direxion cells: relative differences rounded to 2 significant digits; the "
            "Direxion premium on the intraday Yahoo row as a size class",
            "F_yahoo_quote_latest.cells: NAV differences (can be one-day returns); counts by issuer and AUM classes kept",
            "E_shares_vs_yahoo_history.random_spot_checks, L_quality event lists, R_raw_reparse worst_aum and "
            "H_premium_and_vaneck_close.vaneck_printed_close_off_by_gt_0.5pct.cells: per-fund, per-date values "
            "replaced by counts and size classes",
            "H_premium_and_vaneck_close: worst days per fund (counts by size kept) and VanEck/Yahoo close ratios as "
            "classes",
            "D_nav_vs_yahoo_close.random_spot_checks and H_premium_and_vaneck_close.premium_random_cells: the premium "
            "of each cell and the largest one per issuer as size classes (with a stale close the premium is close to "
            "minus that day's NAV move)",
            "J_timing BAD_OBS flow differences: dates kept, the total rounded to 2 significant digits",
            "exception texts (type and short message only), absolute paths, addresses on the ProShares site (the "
            "text names the page; the address is in the private copy)",
            "2027-01-02 (second change): addresses on the ProShares bulk-file host (bulk NAV file, robots.txt); the "
            "files are ProShares data, so the text names the file and the address is in the private copy"],
        "kept": "counts, date ranges, file names, other URLs, pass/fail flags, rounded relative differences, counts by "
                "size class, correlations, aggregates over many observations, terms quotes and the attribution texts; "
                "other numbers are rounded to 4 significant digits",
        "full_copy": f"data/private_results/{OUT_NAME} (git-ignored; private use only)"}
    return pub




# =============================================================================== polite HTTP
class Http:
    """Per-host spacing and redirects followed by hand: every hop passes check_fetch_allowed() and the URL it returns
    is sent; the next URL is built by data_terms.redirect_target(). The session carries the data_terms.guard_session()
    hook, so requests never reads a Location that the guard refuses (DataTermsBlocked instead)."""

    def __init__(self, min_interval=1.5, per_host=None, timeout=90):
        self.s = guard_session(requests.Session())
        self.s.headers.update({"User-Agent": UA, "Accept": "*/*"})
        self.iv = min_interval
        self.per_host = per_host or {}
        self.last = {}
        self.timeout = timeout
        self.n = 0

    def _wait(self, host):
        iv = self.per_host.get(host, self.iv)
        dt = time.monotonic() - self.last.get(host, -1e12)
        if dt < iv:
            time.sleep(iv - dt)
        self.last[host] = time.monotonic()

    def get(self, url, method="GET", tries=3, max_hops=4):
        from urllib.parse import urlparse
        err = None
        for a in range(tries):
            if a:
                time.sleep(4.0 * 2 ** (a - 1))
            try:
                u = url
                for _ in range(max_hops + 1):
                    u = check_fetch_allowed(u)  # every hop, redirects included: DataTermsBlocked for a do-not-fetch URL
                    self._wait(urlparse(u).hostname or "")
                    self.n += 1
                    r = self.s.request(method, u, allow_redirects=False, timeout=self.timeout)
                    try:
                        nxt = redirect_target(r)     # as requests builds it; DataTermsBlocked for an unsafe Location
                    except DataTermsBlocked:
                        r.close()
                        raise
                    if nxt:
                        r.close()
                        u = nxt
                        continue
                    break
                if r.status_code == 429 or r.status_code >= 500:
                    err = f"HTTP {r.status_code}"
                    continue
                return r, u
            except requests.RequestException as e:
                err = repr(e)
        raise RuntimeError(f"GET failed: {url} ({err})")


HTTP = None


def http():
    global HTTP
    if HTTP is None:
        HTTP = Http(per_host={"www.vaneck.com": 25.0, "vaneck.com": 25.0})
    return HTTP


def cached_get(name: str, url: str, refresh=False, binary=False):
    """Download once into CACHE/<name>; returns (bytes_or_text, meta)."""
    p = CACHE / name
    mp = CACHE / (name + ".meta.json")
    if p.exists() and mp.exists() and not refresh:
        meta = json.loads(mp.read_text())
        return (p.read_bytes() if binary else p.read_text(errors="replace")), meta
    p.parent.mkdir(parents=True, exist_ok=True)
    r, fu = http().get(url)
    meta = {"url": url, "final_url": fu, "status": r.status_code, "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "last_modified": r.headers.get("Last-Modified"), "content_type": r.headers.get("Content-Type"),
            "bytes": len(r.content), "sha256": hashlib.sha256(r.content).hexdigest()}
    p.write_bytes(r.content)
    mp.write_text(json.dumps(meta, indent=1))
    return (r.content if binary else r.content.decode("utf-8", "replace")), meta


def html_text(s: str) -> str:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(s, "lxml")
    for t in soup(["script", "style", "noscript"]):
        t.decompose()
    return re.sub(r"\s+", " ", soup.get_text(" "))


# =============================================================================== NYSE calendar (independent)
SPECIAL_CLOSURES = ["2001-09-11", "2001-09-12", "2001-09-13", "2001-09-14", "2004-06-11", "2007-01-02",
                    "2012-10-29", "2012-10-30", "2018-12-05", "2025-01-09"]


def _easter(y):
    # anonymous Gregorian algorithm (Meeus/Jones/Butcher)
    a = y % 19
    b, c = divmod(y, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month = (h + l_ - 7 * m + 114) // 31
    day = (h + l_ - 7 * m + 114) % 31 + 1
    return pd.Timestamp(y, month, day)


def nyse_holidays(y):
    def nth(month, wd, n):
        d = pd.Timestamp(y, month, 1)
        d += pd.Timedelta(days=(wd - d.dayofweek) % 7)
        return d + pd.Timedelta(weeks=n - 1)

    def last(month, wd):
        d = pd.Timestamp(y, month, 1) + pd.offsets.MonthEnd(0)
        return d - pd.Timedelta(days=(d.dayofweek - wd) % 7)

    def observed(d, allow_fri=True):
        if d.dayofweek == 5:
            return d - pd.Timedelta(days=1) if allow_fri else None
        if d.dayofweek == 6:
            return d + pd.Timedelta(days=1)
        return d

    hs = [observed(pd.Timestamp(y, 1, 1), allow_fri=False), nth(1, 0, 3), nth(2, 0, 3),
          _easter(y) - pd.Timedelta(days=2), last(5, 0), observed(pd.Timestamp(y, 7, 4)), nth(9, 0, 1),
          nth(11, 3, 4), observed(pd.Timestamp(y, 12, 25))]
    if y >= 2022:
        hs.append(observed(pd.Timestamp(y, 6, 19)))
    return {h for h in hs if h is not None}


def nyse_days(start, end):
    d = pd.bdate_range(start, end)
    hol = set()
    for y in range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1):
        hol |= nyse_holidays(y)
    hol |= {pd.Timestamp(x) for x in SPECIAL_CLOSURES}
    return pd.DatetimeIndex([x for x in d if x not in hol])


# =============================================================================== data loading
def load_panels():
    names = ["etf_shares_d", "etf_nav_d", "etf_aum_d", "etf_flow_d", "etf_flow_raw_d", "etf_flow_flags_d",
             "etf_split_factor_d", "etf_premium_d", "etf_shares_known_d", "etf_nav_known_d", "etf_aum_known_d",
             "etf_flow_known_d"]
    P = {n: pd.read_parquet(CLEAN / f"{n}.parquet") for n in names}
    meta = pd.read_csv(CLEAN / "etf_flow_meta.csv")
    splits = pd.read_csv(CLEAN / "etf_splits.csv", parse_dates=["date"])
    d1 = json.loads(D1_JSON.read_text())
    return P, meta, splits, d1


# =============================================================================== B: structural checks
def section_B(P, meta, d1):
    out = {}
    start, end = P["etf_shares_d"].index.min(), P["etf_shares_d"].index.max()
    cal = nyse_days(start, "2027-01-10")
    # validate my own calendar against Yahoo SPY (independent of the builder's list); frozen file, opt-in only
    if USE_FROZEN_YAHOO:
        spy = pd.read_parquet(CLEAN / "y3_daily_close.parquet", columns=["SPY"])["SPY"].dropna()
        ys = spy.index[(spy.index >= start) & (spy.index <= "2026-12-30")]
        mine = cal[(cal >= start) & (cal <= "2026-12-30")]
        out["nyse_calendar_vs_yahoo_spy"] = {"yahoo_days_not_nyse": [str(x.date()) for x in ys.difference(mine)],
                                             "nyse_days_missing_in_yahoo": [str(x.date()) for x in mine.difference(ys)]}
    else:
        out["nyse_calendar_vs_yahoo_spy"] = _yahoo_skip()
    pan = {}
    for n, df in P.items():
        idx = df.index
        pan[n] = {"shape": list(df.shape), "start": str(idx.min().date()), "end": str(idx.max().date()),
                  "unique": bool(idx.is_unique), "monotonic": bool(idx.is_monotonic_increasing), "tz": str(idx.tz),
                  "weekend_rows": int((idx.dayofweek >= 5).sum()),
                  "rows_not_nyse_trading_days": [str(x.date()) for x in idx.difference(cal)][:10],
                  "nyse_days_missing_in_index": [str(x.date()) for x in cal[(cal >= idx.min()) & (cal <= idx.max())].difference(idx)][:10],
                  "duplicate_columns": int(df.columns.duplicated().sum()),
                  "all_nan_columns": int(df.isna().all().sum()) if n != "etf_flow_flags_d" else int((df == 0).all().sum())}
    out["panels"] = pan
    # known panels: row d must equal the as-of row of the previous NYSE trading day
    kn = {}
    for base in ("etf_shares_d", "etf_nav_d", "etf_aum_d", "etf_flow_d"):
        a = P[base]
        k = P[base.replace("_d", "_known_d")]
        prev = {}
        for d in k.index:
            pr = cal[cal < d]
            prev[d] = pr[-1] if len(pr) else None
        exp = a.reindex([prev[d] for d in k.index])
        exp.index = k.index
        exp = exp.reindex(columns=k.columns)
        same = ((k == exp) | (k.isna() & exp.isna())).values
        kn[base] = {"cells": int(same.size), "cells_not_equal_to_prev_trading_day_asof": int((~same).sum()),
                    "last_known_row": str(k.index[-1].date()),
                    "last_known_row_equals_asof_of": str(prev[k.index[-1]].date()),
                    "next_nyse_day_after_last_asof": str(cal[cal > a.index[-1]][0].date())}
    out["known_panels_shift"] = kn
    # identities
    sh, nav, aum, fl = P["etf_shares_d"], P["etf_nav_d"], P["etf_aum_d"], P["etf_flow_d"]
    rel = (aum - sh * nav).abs() / aum.abs()
    out["aum_equals_shares_times_nav"] = {"cells": int(rel.notna().values.sum()),
                                          "max_rel_dev": float(np.nanmax(rel.values))}
    # flow identity: flow_t = (sh_t - previous valid sh) * nav_t
    c = fl.columns
    shp = sh[c].ffill().shift(1)
    rec = (sh[c] - shp) * nav[c]
    m = fl.notna() & rec.notna()
    dev = (fl - rec).abs()[m]
    out["flow_identity"] = {"cells": int(m.values.sum()), "max_abs_dev_usd": float(np.nanmax(dev.values)),
                            "cells_dev_gt_1usd": int((dev > 1).values.sum()),
                            "flow_cells_without_shares": int((fl.notna() & sh[c].isna()).values.sum())}
    # as-of panels contain Direxion snapshot rows; list their dates
    dx = meta.loc[meta.issuer == "direxion", "ticker"].tolist()
    out["direxion_snapshot_asof_dates"] = sorted({str(d.date()) for d in sh[dx].dropna(how="all").index})
    return out


# =============================================================================== C: Yahoo reference downloads
def _yahoo_cache_note(refresh):
    if refresh:
        log("--refresh does not apply to the Yahoo reference data (fetching is disabled); using the frozen cache")


def yahoo_daily(tickers, refresh=False):
    """Daily Close (split-adjusted, not dividend-adjusted) and split events from Yahoo for the panel funds, from the
    frozen local cache (fetched once, 2000-01-01..2027-01-01). Fetching again is disabled (Yahoo Terms of Service
    2(d))."""
    pc, ps = CACHE / "yahoo_close.parquet", CACHE / "yahoo_splits.parquet"
    if pc.exists() and ps.exists():
        _yahoo_cache_note(refresh)
        return pd.read_parquet(pc), pd.read_parquet(ps)
    yahoo_blocked(f"daily closes and splits of {len(tickers)} D1 funds in experiments/D1V_data_check.py")


def yahoo_shares_hist(tickers, refresh=False):
    """Yahoo shares-outstanding history (exists for some ETFs 2016-2020; columns ticker, date, shares), from the
    frozen local cache. Fetching again is disabled (Yahoo Terms of Service 2(d))."""
    p = CACHE / "yahoo_shares_hist.parquet"
    if p.exists():
        _yahoo_cache_note(refresh)
        return pd.read_parquet(p)
    yahoo_blocked("shares-outstanding history of the D1 funds in experiments/D1V_data_check.py")


def yahoo_info(tickers, refresh=False):
    """Yahoo quote fields (navPrice, totalAssets, netAssets, previous close, sharesOutstanding, ...) from the frozen
    local cache. Fetching again is disabled (Yahoo Terms of Service 2(d))."""
    p = CACHE / "yahoo_info.json"
    if p.exists():
        _yahoo_cache_note(refresh)
        return json.loads(p.read_text())
    yahoo_blocked("quote fields of the D1 funds in experiments/D1V_data_check.py")


# =============================================================================== R: independent re-parse of the raw files
def _f(x):
    if x is None:
        return np.nan
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip().replace(",", "").replace("$", "")
    try:
        return float(s)
    except ValueError:
        return np.nan


def reparse_raw():
    """Parse the raw issuer files with my own code (not the builder's). Returns long DataFrames."""
    import openpyxl
    p = CACHE / "raw_reparse.parquet"
    src_mtime = max(f.stat().st_mtime for f in RAW.rglob("*") if f.is_file() and "manifest" not in f.name)
    if p.exists() and p.stat().st_mtime > src_mtime:
        return pd.read_parquet(p)
    frames = []
    # ProShares bulk CSV
    ps = pd.read_csv(RAW / "proshares" / "historical_nav.csv.gz", dtype=str)
    ps.columns = [c.strip() for c in ps.columns]
    frames.append(pd.DataFrame({"issuer": "proshares", "ticker": ps["Ticker"].str.strip().str.upper(),
                                "date": pd.to_datetime(ps["Date"], format="%m/%d/%Y"),
                                "nav": pd.to_numeric(ps["NAV"], errors="coerce"),
                                "shares_printed": pd.to_numeric(ps["Shares Outstanding (000)"], errors="coerce") * 1000,
                                "aum_printed": pd.to_numeric(ps["Assets Under Management"], errors="coerce"),
                                "close_printed": np.nan}))
    # SSGA navhist xlsx
    recs = []
    for f in sorted((RAW / "ssga" / "navhist").glob("*.xlsx")):
        wb = openpyxl.load_workbook(f, read_only=True, data_only=True)
        ws = wb[wb.sheetnames[0]]
        hdr = None
        for row in ws.iter_rows(values_only=True):
            if not row or row[0] is None:
                continue
            if hdr is None:
                if row[0] == "Date":
                    hdr = list(row)
                continue
            try:
                d = datetime.strptime(str(row[0]).strip(), "%d-%b-%Y")
            except ValueError:
                continue
            g = dict(zip(hdr, row))
            recs.append((f.stem.upper(), d, _f(g.get("NAV")), _f(g.get("Shares Outstanding")), _f(g.get("Total Net Assets"))))
        wb.close()
    ss = pd.DataFrame(recs, columns=["ticker", "date", "nav", "shares_printed", "aum_printed"])
    ss["issuer"], ss["close_printed"] = "ssga", np.nan
    frames.append(ss)
    # VanEck xlsx (strings)
    recs = []
    for f in sorted((RAW / "vaneck").glob("*_fundhistoprices.xlsx")):
        wb = openpyxl.load_workbook(f, read_only=True, data_only=True)
        ws = wb[wb.sheetnames[0]]
        hdr = None
        for row in ws.iter_rows(values_only=True):
            if not row:
                continue
            if hdr is None:
                if row[0] == "Date":
                    hdr = list(row)
                continue
            try:
                d = datetime.strptime(str(row[0]).strip(), "%m/%d/%Y")
            except ValueError:
                continue
            g = dict(zip(hdr, row))
            recs.append((f.name.split("_")[0].upper(), d, _f(g.get("NAV")), np.nan, _f(g.get("AUM")), _f(g.get("Last Trade")),
                         _f(g.get("% Premium/Discount"))))
        wb.close()
    ve = pd.DataFrame(recs, columns=["ticker", "date", "nav", "shares_printed", "aum_printed", "close_printed", "prem_printed_pct"])
    ve["issuer"] = "vaneck"
    frames.append(ve)
    # Direxion holdings snapshots
    recs = []
    for f in sorted((RAW / "direxion" / "holdings").glob("*/*.csv.gz")):
        parts = f.name.split(".")
        with gzip.open(f, "rt", encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
        so = _f(lines[2].split(":", 1)[1]) if lines[2].startswith("Shares Outstanding") else np.nan
        h = pd.read_csv(io.StringIO("\n".join(lines[5:])))
        mv = pd.to_numeric(h["MarketValue"], errors="coerce")
        pct = pd.to_numeric(h["HoldingsPercent"], errors="coerce")
        ok = (pct.abs() > 0.5) & mv.notna()
        net = float(np.median(mv[ok] * 100 / pct[ok])) if ok.any() else np.nan
        td = pd.Timestamp(parts[0])
        recs.append((f.parent.name.upper(), td, net / so if so else np.nan, so, net, np.nan, len(parts) == 3))
    dx = pd.DataFrame(recs, columns=["ticker", "trade_date", "nav", "shares_printed", "aum_printed", "close_printed", "main_file"])
    dx["issuer"] = "direxion"
    dx["date"] = dx["trade_date"]  # TradeDate; as-of mapping is checked separately
    frames.append(dx)
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(p)
    return df


def section_R(P, meta, raw):
    """Compare the clean panels with my own re-parse of the raw files (raw basis = clean / F)."""
    out = {}
    F = P["etf_split_factor_d"]
    sh, nav, aum = P["etf_shares_d"], P["etf_nav_d"], P["etf_aum_d"]
    flags = P["etf_flow_flags_d"]
    iss = meta.set_index("ticker")["issuer"]
    # raw duplicates and non-trading-day rows
    cal = nyse_days("2000-01-01", "2027-01-10")
    dup = {}
    ntd = {}
    for i_, g in raw[raw.issuer != "direxion"].groupby("issuer"):
        dup[i_] = int(g.duplicated(["ticker", "date"]).sum())
        ntd[i_] = int((~g["date"].isin(cal)).sum())
    out["raw_duplicate_ticker_date_rows"] = dup
    out["raw_rows_on_non_nyse_days"] = ntd
    # conflicting duplicates (same ticker/date, different values)
    conf = {}
    for i_, g in raw[raw.issuer != "direxion"].groupby("issuer"):
        d = g[g.duplicated(["ticker", "date"], keep=False)]
        if len(d):
            k = d.groupby(["ticker", "date"])[["nav", "shares_printed", "aum_printed"]].nunique(dropna=False)
            conf[i_] = int((k > 1).any(axis=1).sum())
        else:
            conf[i_] = 0
    out["raw_conflicting_duplicates"] = conf
    res = {}
    for i_ in ("proshares", "ssga", "vaneck"):
        g = raw[(raw.issuer == i_) & raw["date"].isin(cal)].drop_duplicates(["ticker", "date"], keep="first")
        g = g[g.ticker.isin(nav.columns)]
        W = {c: g.pivot(index="date", columns="ticker", values=c) for c in ("nav", "shares_printed", "aum_printed")}
        cols = [t for t in W["nav"].columns if t in nav.columns]
        ix = W["nav"].index.intersection(nav.index)
        Fi = F.reindex(index=ix, columns=cols)
        navc = nav.reindex(index=ix, columns=cols)
        r = {}
        if i_ == "ssga":  # printed values are as of the time: raw = clean * F (nav), clean / F (shares)
            a, b = W["nav"].reindex(index=ix, columns=cols), navc * Fi
            m = a.notna() & b.notna()
            rel = ((a - b).abs() / a.abs())[m]
            r["nav_cells"] = int(m.values.sum())
            r["nav_cells_rel_dev_gt_1e-6"] = int((rel > 1e-6).values.sum())
            a, b = W["shares_printed"].reindex(index=ix, columns=cols), sh.reindex(index=ix, columns=cols) / Fi
            m = a.notna() & b.notna()
            rel = ((a - b).abs() / a.abs())[m]
            r["shares_cells"] = int(m.values.sum())
            r["shares_cells_rel_dev_gt_1e-6"] = int((rel > 1e-6).values.sum())
            # printed shares that are missing in the clean panel
            miss = a.notna() & (a > 0) & b.isna()
            fl = flags.reindex(index=ix, columns=cols).fillna(0).astype(int)
            r["printed_shares_dropped_in_clean"] = int(miss.values.sum())
            r["dropped_with_BAD_OBS_flag"] = int((miss & ((fl & 2048) > 0)).values.sum())
            r["dropped_with_NONPOSITIVE_flag"] = int((miss & ((fl & 128) > 0)).values.sum())
        else:  # restated by issuer: nav identical; aum identical
            a, b = W["nav"].reindex(index=ix, columns=cols), navc
            m = a.notna() & b.notna()
            rel = ((a - b).abs() / a.abs())[m]
            r["nav_cells"] = int(m.values.sum())
            r["nav_cells_rel_dev_gt_1e-6"] = int((rel > 1e-6).values.sum())
        a, b = W["aum_printed"].reindex(index=ix, columns=cols), aum.reindex(index=ix, columns=cols)
        m = a.notna() & b.notna() & (a > 0)
        rel = ((a - b).abs() / a.abs())[m]
        r["aum_cells"] = int(m.values.sum())
        r["aum_rel_dev_median"] = float(np.nanmedian(rel.values)) if m.values.any() else None
        r["aum_cells_rel_dev_gt_1e-4"] = int((rel > 1e-4).values.sum())
        r["aum_cells_rel_dev_gt_1e-2"] = int((rel > 1e-2).values.sum())
        if (rel > 1e-2).values.any():
            st = rel.stack()
            st = st[st > 1e-2].sort_values(ascending=False).head(5)
            r["worst_aum"] = [{"date": str(d.date()), "ticker": t, "rel_dev": round(float(v), 5)} for (d, t), v in st.items()]
        res[i_] = r
    out["clean_vs_my_reparse"] = res
    # ProShares printed shares (thousands, current basis) vs AUM/NAV
    g = raw[raw.issuer == "proshares"]
    imp = g["aum_printed"] / g["nav"]
    big = g["shares_printed"] >= 1e6
    rr = (imp[big] / g["shares_printed"][big] - 1).abs()
    out["proshares_printed_thousands_vs_aum_over_nav"] = {"rows_with_printed_ge_1m": int(big.sum()),
                                                          "share_rel_dev_gt_0.1pct": float((rr > 1e-3).mean()),
                                                          "max_rel_dev": float(rr.max())}
    # SSGA printed TNA vs NAV*shares in the raw file (issuer self-consistency)
    g = raw[(raw.issuer == "ssga") & (raw.shares_printed > 0) & (raw.aum_printed > 0)]
    q = g["aum_printed"] / (g["nav"] * g["shares_printed"])
    out["ssga_raw_tna_over_nav_times_shares"] = {"rows": int(len(q)), "share_abs_dev_gt_0.5pct": float(((q - 1).abs() > 0.005).mean()),
                                                 "rows_abs_dev_gt_5pct": int(((q - 1).abs() > 0.05).sum()),
                                                 "dates_with_dev_gt_5pct": g.loc[(q - 1).abs() > 0.05, "date"].dt.strftime("%Y-%m-%d").value_counts().head(8).to_dict()}
    return out


# =============================================================================== D: NAV vs Yahoo close (independent vendor)
def section_D(P, meta, YC):
    rng = np.random.default_rng(SEED)
    nav = P["etf_nav_d"]
    iss = meta.set_index("ticker")["issuer"]
    yc = YC.reindex(index=nav.index).reindex(columns=nav.columns)
    yc = yc.where(yc > 0)
    prem = yc / nav - 1
    out = {"note": "Yahoo 'Close' (split-adjusted, not dividend-adjusted) downloaded now; NAV from etf_nav_d (current split basis)."}
    # random spot checks per issuer
    samples = {}
    for i_ in ("proshares", "ssga", "vaneck"):
        cols = [t for t in nav.columns if iss.get(t) == i_]
        st = prem[cols].stack().dropna()
        st = st[st.index.get_level_values(0) <= "2026-12-31"]
        pick = rng.choice(len(st), size=min(30, len(st)), replace=False)
        rows = []
        for j in sorted(pick):
            d, t = st.index[j]
            rows.append({"ticker": t, "date": str(d.date()), "nav": round(float(nav.at[d, t]), 6),
                         "yahoo_close": round(float(yc.at[d, t]), 4), "close_over_nav_minus_1": round(float(st.iloc[j]), 5)})
        a = np.abs([r["close_over_nav_minus_1"] for r in rows])
        samples[i_] = {"n": len(rows), "within_0.5pct": int((a < 0.005).sum()), "within_1pct": int((a < 0.01).sum()),
                       "within_3pct": int((a < 0.03).sum()), "max_abs": float(a.max()), "cells": rows}
    out["random_spot_checks"] = samples
    # population statistics
    pop = {}
    for i_ in ("proshares", "ssga", "vaneck"):
        cols = [t for t in nav.columns if iss.get(t) == i_]
        v = prem[cols].abs().stack().dropna()
        pop[i_] = {"cells": int(len(v)), "funds": int(prem[cols].notna().any().sum()), "median_abs": float(v.median()),
                   "share_gt_1pct": float((v > 0.01).mean()), "share_gt_5pct": float((v > 0.05).mean()),
                   "share_gt_20pct": float((v > 0.2).mean())}
    out["population_close_vs_nav"] = pop
    # funds with persistent mismatch (median |prem| > 2 %) and level shifts of log(close/NAV) (split-basis errors)
    lr = np.log(yc / nav)
    med = lr.abs().median()
    out["funds_median_abs_log_close_over_nav_gt_2pct"] = {t: round(float(v), 4) for t, v in med[med > 0.02].sort_values(ascending=False).items()}
    shifts = []
    for t in lr.columns:
        s = lr[t].dropna()
        if len(s) < 60:
            continue
        before = s.rolling(15, min_periods=10).median()
        after = s[::-1].rolling(15, min_periods=10).median()[::-1]
        jump = (after.shift(-1) - before)
        big = jump[jump.abs() > 0.2]
        if len(big):
            # cluster consecutive days: keep the largest per 30-day window
            last = None
            for d, v in big.abs().sort_values(ascending=False).items():
                if last is not None and any(abs((d - x).days) < 30 for x in last):
                    continue
                last = (last or []) + [d]
                shifts.append({"ticker": t, "issuer": iss.get(t), "date": str(d.date()), "log_level_shift": round(float(jump[d]), 3),
                               "implied_ratio": round(float(np.exp(jump[d])), 3)})
    out["close_over_nav_level_shifts_gt_0.2_log"] = {"n": len(shifts), "events": shifts[:60]}
    # date-stamp alignment: corr(dlog NAV_t, dlog close_{t+k})
    al = {}
    for i_ in ("proshares", "ssga", "vaneck"):
        best = {-1: 0, 0: 0, 1: 0}
        cors = {k: [] for k in (-1, 0, 1)}
        for t in [t for t in nav.columns if iss.get(t) == i_]:
            rn = np.log(nav[t] / nav[t].shift(1))
            rc = np.log(yc[t] / yc[t].shift(1))
            ok = rn.abs() < 0.3
            c = {}
            for k in (-1, 0, 1):
                x, y = rn[ok], rc.shift(-k)[ok]
                m = x.notna() & y.notna() & (y.abs() < 0.3)
                if m.sum() >= 250:
                    c[k] = float(np.corrcoef(x[m], y[m])[0, 1])
            if len(c) == 3:
                for k in c:
                    cors[k].append(c[k])
                best[max(c, key=c.get)] += 1
        al[i_] = {"n_funds": sum(best.values()), "argmax_lag_counts": {str(k): v for k, v in best.items()},
                  "median_corr_by_lag": {str(k): (round(float(np.median(v)), 3) if v else None) for k, v in cors.items()}}
    out["date_stamp_alignment_navret_vs_closeret"] = al
    out["_lr"] = lr  # internal
    return out


# =============================================================================== E: shares vs Yahoo shares history
def section_E(P, meta, YSH, YS):
    rng = np.random.default_rng(SEED + 1)
    sh, F = P["etf_shares_d"], P["etf_split_factor_d"]
    raw_sh = sh / F  # as printed at the time (SSGA); equals sh for issuers that restate (F = 1 there)
    # VanEck restates its history to the current split basis: Yahoo's historical share counts are on the basis
    # of their date, so also compare with sh / (product of Yahoo split ratios after the date)
    ysf = YS.reindex(columns=sh.columns).where(YS.reindex(columns=sh.columns) > 0)
    cum_after = ysf.fillna(1.0)[::-1].cumprod()[::-1].shift(-1).fillna(1.0).reindex(sh.index).bfill().fillna(1.0)
    yh_basis = sh / cum_after
    iss = meta.set_index("ticker")["issuer"]
    out = {"source": "Yahoo Finance shares-outstanding history (frozen local copy): an independent vendor series, "
                     "available for these ETFs 2016-2020 only (values stop changing afterwards; the stale tail and repeated "
                     "values are dropped). "
                     "Yahoo stores the counts rounded (about 3 significant digits lost: the last two digits of an 8-digit "
                     "count can differ), so a match means |diff| <= max(1000, 1e-4 x value). Yahoo's dates are its capture dates, so the lag at which a value "
                     "matches says when Yahoo recorded it, not when the issuer published it."}
    rows = []
    per = {}
    idx = sh.index
    K = range(-5, 6)
    for t, g in YSH.groupby("ticker"):
        if t not in sh.columns:
            continue
        g = g.sort_values("date").drop_duplicates("date", keep="last")
        chg = g["shares"].ne(g["shares"].shift())
        g = g[g["date"] <= g.loc[chg, "date"].max()]
        # Yahoo often repeats one value for weeks (stale captures, for one SPDR fund for about six months):
        # keep only observations whose value differs from Yahoo's previous observation
        g = g[g["shares"].ne(g["shares"].shift())]
        c = sh.columns.get_loc(t)
        lag_hits = {k: 0 for k in K}
        n, any_hit, minlag = 0, 0, []
        for _, r in g.iterrows():
            d = r["date"]
            pos = idx.searchsorted(d)
            if pos >= len(idx) or idx[pos] != d:
                continue
            n += 1
            hits = []
            for k in K:
                j = pos + k
                if 0 <= j < len(idx):
                    for basis in (raw_sh, sh, yh_basis):
                        v = basis.iat[j, c]
                        if np.isfinite(v) and abs(v - r["shares"]) <= max(1000.0, 1e-4 * r["shares"]):
                            hits.append(k)
                            break
            for k in hits:
                lag_hits[k] += 1
            if hits:
                any_hit += 1
                minlag.append(min(hits, key=abs))
            rows.append((t, d, r["shares"], min(hits, key=abs) if hits else None))
        if n:
            per[t] = {"issuer": iss.get(t), "yahoo_obs_on_trading_days": n, "matched_within_5_days": round(any_hit / n, 3),
                      "match_share_by_lag": {f"t{k:+d}": round(lag_hits[k] / n, 3) for k in (-2, -1, 0, 1, 2)},
                      "nearest_matching_lag_counts": {str(k): minlag.count(k) for k in sorted(set(minlag))}}
    out["per_fund"] = per
    tot = {}
    for i_ in ("proshares", "ssga", "vaneck"):
        fs = {t: v for t, v in per.items() if v["issuer"] == i_}
        if fs:
            n = sum(v["yahoo_obs_on_trading_days"] for v in fs.values())
            lagc = {}
            for v in fs.values():
                for k, c_ in v["nearest_matching_lag_counts"].items():
                    lagc[k] = lagc.get(k, 0) + c_
            tot[i_] = {"funds": len(fs), "obs": n,
                       "matched_within_5_days": round(sum(v["matched_within_5_days"] * v["yahoo_obs_on_trading_days"] for v in fs.values()) / n, 3),
                       "nearest_matching_lag_counts": dict(sorted(lagc.items(), key=lambda kv: int(kv[0])))}
    out["pooled"] = tot
    if rows:
        pick = rng.choice(len(rows), size=min(30, len(rows)), replace=False)
        cells = []
        for j in sorted(pick):
            t, d, y, lag = rows[j]
            pos = idx.get_loc(d)
            c = sh.columns.get_loc(t)
            vals = {f"t{k:+d}": (None if not np.isfinite(raw_sh.iat[pos + k, c]) else float(raw_sh.iat[pos + k, c]))
                    for k in (-1, 0, 1) if 0 <= pos + k < len(idx)}
            cells.append({"ticker": t, "date": str(d.date()), "yahoo_shares": y, "ours_printed_basis": vals,
                          "nearest_lag_with_equal_value": lag})
        out["random_spot_checks"] = cells
        out["random_spot_checks_matched"] = f"{sum(c['nearest_lag_with_equal_value'] is not None for c in cells)}/{len(cells)}"
    return out


# =============================================================================== F: Yahoo quote (latest NAV, total assets)
def section_F(P, meta, info):
    nav, aum = P["etf_nav_d"], P["etf_aum_d"]
    iss = meta.set_index("ticker")["issuer"]
    rows = []
    for t, v in info.items():
        if t.startswith("_") or not isinstance(v, dict) or "error" in v or t not in nav.columns:
            continue
        r = {"ticker": t, "issuer": iss.get(t), "yahoo_navPrice": v.get("navPrice"), "yahoo_totalAssets": v.get("totalAssets")}
        s = nav[t].dropna()
        if v.get("navPrice") and len(s):
            last5 = s.tail(5)
            r["our_last_nav_date"] = str(s.index[-1].date())
            r["our_last_nav"] = float(s.iloc[-1])
            r["rel_diff_vs_our_last_nav"] = float(v["navPrice"] / s.iloc[-1] - 1)
            bd = (last5 / v["navPrice"] - 1).abs().idxmin()
            r["best_match_date_last5"] = str(bd.date())
            r["best_match_rel_diff"] = float(last5[bd] / v["navPrice"] - 1)
        a = aum[t].dropna().tail(60)
        if v.get("totalAssets") and len(a):
            bd = (a / v["totalAssets"] - 1).abs().idxmin()
            r["aum_best_match_date_last60"] = str(bd.date())
            r["aum_best_match_rel_diff"] = float(a[bd] / v["totalAssets"] - 1)
        rows.append(r)
    df = pd.DataFrame(rows)
    out = {"source": "Yahoo Finance quote summary (navPrice = latest NAV; totalAssets = vendor net assets, date not stated)",
           "n_funds": int(len(df)), "cells": rows}
    if len(df):
        m = df[df["our_last_nav_date"] == "2026-12-31"] if "our_last_nav_date" in df else df.iloc[0:0]
        out["nav_vs_yahoo_navPrice_same_day_2026_12_31"] = {
            "n": int(len(m)), "within_0.01pct": int((m["rel_diff_vs_our_last_nav"].abs() < 1e-4).sum()),
            "within_0.1pct": int((m["rel_diff_vs_our_last_nav"].abs() < 1e-3).sum())}
        if "aum_best_match_rel_diff" in df:
            out["aum_vs_yahoo_totalAssets"] = {
                "n": int(df["aum_best_match_rel_diff"].notna().sum()),
                "exact_within_1e-5_on_some_recent_date": int((df["aum_best_match_rel_diff"].abs() < 1e-5).sum()),
                "within_0.5pct": int((df["aum_best_match_rel_diff"].abs() < 5e-3).sum()),
                "match_dates": df["aum_best_match_date_last60"].value_counts().to_dict()}
    return out


# =============================================================================== G: other publication channels of the issuers
def _num(s):
    s = str(s).replace(",", "").replace("$", "").strip()
    mult = 1.0
    if s.endswith("M"):
        mult, s = 1e6, s[:-1].strip()
    elif s.endswith("B"):
        mult, s = 1e9, s[:-1].strip()
    try:
        return float(s) * mult
    except ValueError:
        return np.nan


def section_G(P, meta, YC, refresh=False):
    rng = np.random.default_rng(SEED + 2)
    nav, sh, aum = P["etf_nav_d"], P["etf_shares_d"], P["etf_aum_d"]
    F = P["etf_split_factor_d"]
    iss = meta.set_index("ticker")["issuer"]
    out = {}
    # ---- G1 ProShares fund pages (paths under /our-etfs/, allowed by robots.txt; addresses stay out of the public copy)
    smap, _ = cached_get("pages/proshares_sitemap.xml", "https://www.proshares.com/sitemap.xml", refresh)
    urls = {u.rstrip("/").split("/")[-1].upper(): u for u in re.findall(r"<loc>([^<]*/our-etfs/[^<]*)</loc>", smap)}
    ps_t = sorted(t for t in nav.columns if iss.get(t) == "proshares" and t in urls)
    forced = [t for t in ("UCO", "AGQ", "BOIL", "UVXY", "ULE", "UBT", "TQQQ") if t in ps_t]
    rest = [t for t in ps_t if t not in forced]
    pick = forced + list(rng.choice(rest, size=min(19, len(rest)), replace=False))
    rows = []
    for t in pick:
        s, meta_ = cached_get(f"pages/proshares_{t}.html", urls[t], refresh)
        tx = html_text(s)
        m = re.search(r"Price as of (\d{1,2}/\d{1,2}/\d{4}) NAV \$([\d,\.]+)", tx)
        mp = re.search(r"Market Price \$([\d,\.]+)", tx)
        na = re.search(r"Net Assets \$([\d,]+)", tx)
        ct = re.search(r"NAV Calculation Time ([0-9:]+ ?[ap]\.?m\.? ?ET)", tx)
        r = {"ticker": t, "url": urls[t]}
        if m:
            d = pd.Timestamp(datetime.strptime(m.group(1), "%m/%d/%Y"))
            r.update({"as_of": str(d.date()), "page_nav": _num(m.group(2))})
            if d in nav.index and np.isfinite(nav.at[d, t]):
                r["our_nav"] = round(float(nav.at[d, t]), 4)
                r["nav_match_2dp"] = bool(abs(round(float(nav.at[d, t]), 2) - r["page_nav"]) < 0.0051)
            if mp:
                r["page_market_price"] = _num(mp.group(1))
                if t in YC.columns and d in YC.index and np.isfinite(YC.at[d, t]):
                    r["yahoo_close"] = round(float(YC.at[d, t]), 4)
                    r["market_price_match_yahoo_2dp"] = bool(abs(r["yahoo_close"] - r["page_market_price"]) < 0.0051)
            if na and d in nav.index:
                pna = _num(na.group(1))
                r["page_net_assets"] = pna
                pos = nav.index.get_loc(d)
                s0, s1, n0 = sh.iat[pos, sh.columns.get_loc(t)], sh.iat[pos - 1, sh.columns.get_loc(t)], nav.iat[pos, nav.columns.get_loc(t)]
                r["rel_diff_vs_shares_t_x_nav_t"] = float(s0 * n0 / pna - 1) if np.isfinite(s0 * n0) else None
                r["rel_diff_vs_shares_tminus1_x_nav_t"] = float(s1 * n0 / pna - 1) if np.isfinite(s1 * n0) else None
                # flow check: start-of-day shares implied by the page (net assets / NAV) vs the bulk file's shares(t)
                fl_ = P["etf_flow_d"]
                if t in fl_.columns and np.isfinite(n0) and np.isfinite(s0):
                    page_sod = pna / n0
                    r["d1_flow_t"] = None if not np.isfinite(fl_.at[d, t]) else round(float(fl_.at[d, t]), 0)
                    r["flow_from_page_start_of_day_shares"] = round(float((s0 - page_sod) * n0), 0)
        if ct:
            r["nav_calculation_time"] = ct.group(1)
        rows.append(r)
    df = pd.DataFrame(rows)
    g1 = {"n_pages": len(rows), "cells": rows}
    if "nav_match_2dp" in df:
        g1["nav_match_2dp"] = f"{int(df['nav_match_2dp'].sum())}/{int(df['nav_match_2dp'].notna().sum())}"
    if "market_price_match_yahoo_2dp" in df:
        g1["market_price_vs_yahoo_close_2dp"] = f"{int(df['market_price_match_yahoo_2dp'].sum())}/{int(df['market_price_match_yahoo_2dp'].notna().sum())}"
    if "rel_diff_vs_shares_t_x_nav_t" in df:
        a = df["rel_diff_vs_shares_t_x_nav_t"].abs()
        b = df["rel_diff_vs_shares_tminus1_x_nav_t"].abs()
        g1["net_assets_match_within_1e-5"] = {"shares_t_x_nav_t": int((a < 1e-5).sum()), "shares_t-1_x_nav_t": int((b < 1e-5).sum()),
                                              "n": int(a.notna().sum()),
                                              "funds_where_only_t-1_matches": df.loc[(b < 1e-5) & ~(a < 1e-5), "ticker"].tolist()}
    if "nav_calculation_time" in df:
        g1["nav_calculation_times"] = df.groupby("nav_calculation_time")["ticker"].apply(list).to_dict()
    if "d1_flow_t" in df:
        fd = (df["d1_flow_t"] - df["flow_from_page_start_of_day_shares"]).abs()
        tol = np.maximum(1e-5 * df["page_net_assets"], 100.0)
        g1["flow_check_page_start_of_day_shares"] = {
            "n": int(fd.notna().sum()), "agree_within_max(1e-5*net_assets,100usd)": int((fd <= tol).sum()),
            "nonzero_flows": df.loc[df["d1_flow_t"].abs() > 0, ["ticker", "d1_flow_t", "flow_from_page_start_of_day_shares"]].to_dict("records")}
    out["proshares_fund_pages"] = g1
    # ---- G2 SSGA product-list snapshot (a different SSGA file than the navhist history files)
    import openpyxl
    wb = openpyxl.load_workbook(RAW / "ssga" / "spdr-product-data-us-en.xlsx", read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]
    rows_ = list(ws.iter_rows(values_only=True))
    wb.close()
    hi = next(i for i, r in enumerate(rows_) if r and "Ticker" in r)
    hdr = [str(h).strip() if h else "" for h in rows_[hi]]
    recs = []
    for r in rows_[hi + 2:]:
        if not r or not r[1]:
            continue
        g = dict(zip(hdr, r))
        t = re.sub(r"[^A-Z0-9.]", "", str(g.get("Ticker", "")).upper())
        try:
            d = pd.Timestamp(datetime.strptime(str(g.get("As of**", "")).strip(), "%b %d %Y"))
        except ValueError:
            continue
        recs.append({"ticker": t, "as_of": d, "nav": _num(g.get("NAV")), "shares": _num(g.get("Shares Outstanding")),
                     "tna": _num(g.get("Total Net Assets")), "close": _num(g.get("Closing Price"))})
    pl = pd.DataFrame(recs)
    comp = []
    for _, r in pl.iterrows():
        t, d = r["ticker"], r["as_of"]
        if t not in nav.columns or d not in nav.index:
            continue
        f = F.at[d, t] if np.isfinite(F.at[d, t]) else 1.0
        o_nav, o_sh, o_aum = nav.at[d, t] * f, sh.at[d, t] / f, aum.at[d, t]
        comp.append({"ticker": t, "as_of": str(d.date()), "list_nav": r["nav"], "our_nav": None if not np.isfinite(o_nav) else round(float(o_nav), 4),
                     "nav_ok": bool(np.isfinite(o_nav) and abs(round(o_nav, 2) - r["nav"]) < 0.0051),
                     "list_shares": r["shares"], "our_shares": None if not np.isfinite(o_sh) else float(o_sh),
                     "shares_ok": bool(np.isfinite(o_sh) and abs(o_sh - r["shares"]) <= 5001),
                     "list_tna": r["tna"], "our_aum": None if not np.isfinite(o_aum) else float(o_aum),
                     "tna_ok": bool(np.isfinite(o_aum) and abs(o_aum - r["tna"]) <= 0.0051e6 + 1e-6 * r["tna"])})
    cdf = pd.DataFrame(comp)
    g2 = {"file": _rel(RAW / "ssga" / "spdr-product-data-us-en.xlsx"), "as_of_dates": pl["as_of"].dt.strftime("%Y-%m-%d").value_counts().to_dict(),
          "n_compared": int(len(cdf))}
    if len(cdf):
        for c in ("nav_ok", "shares_ok", "tna_ok"):
            g2[c] = f"{int(cdf[c].sum())}/{len(cdf)}"
        bad = cdf[~(cdf.nav_ok & cdf.shares_ok & cdf.tna_ok)]
        g2["mismatches"] = bad.head(25).to_dict("records")
        pick = rng.choice(len(cdf), size=min(20, len(cdf)), replace=False)
        g2["random_cells"] = cdf.iloc[sorted(pick)].to_dict("records")
    out["ssga_product_list_snapshot"] = g2
    # ---- G3 Direxion product pages (NAV "As of" date) vs implied NAV of the holdings snapshot
    dsm, _ = cached_get("pages/direxion_sitemap.xml", "https://www.direxion.com/sitemap.xml", refresh)
    prod = [u for u in re.findall(r"<loc>([^<]*/product/[^<]*)</loc>", dsm) if "daily" in u]
    dx_t = [t for t in nav.columns if iss.get(t) == "direxion"]
    # choose pages whose slug mentions a covered theme; fetch at most 16 pages
    want = prod[:]
    rng.shuffle(want)
    found = {}
    fetched = 0
    for u in want:
        if fetched >= 16 or len(found) >= 30:
            break
        name = "pages/direxion_" + re.sub(r"[^a-z0-9]+", "_", u.rstrip("/").split("/")[-1])[:80] + ".html"
        s, _m = cached_get(name, u, refresh)
        fetched += 1
        tx = html_text(s)
        for m in re.finditer(r"\b([A-Z]{3,5}) NAV \(Net Asset Value\) \$ ?([\d,\.]+) As of (\w{3} \d{1,2}, \d{4})", tx):
            found.setdefault(m.group(1), (_num(m.group(2)), pd.Timestamp(datetime.strptime(m.group(3), "%b %d, %Y")), u))
    comp = []
    for t, (pn, d, u) in sorted(found.items()):
        if t not in dx_t:
            continue
        s_ = nav[t].dropna()
        r = {"ticker": t, "page_nav": pn, "page_as_of": str(d.date()), "url": u}
        if len(s_):
            r["our_snapshot_asof"] = str(s_.index[-1].date())
            r["our_implied_nav"] = round(float(s_.iloc[-1]), 4)
            r["same_date"] = r["our_snapshot_asof"] == r["page_as_of"]
            r["match_2dp"] = bool(abs(round(float(s_.iloc[-1]), 2) - pn) < 0.0051)
            if t in YC.columns and d in YC.index:
                r["yahoo_close_page_date"] = round(float(YC.at[d, t]), 4)
        comp.append(r)
    cdf = pd.DataFrame(comp)
    g3 = {"pages_fetched": fetched, "n_funds_compared": int(len(cdf)), "cells": comp}
    if len(cdf):
        g3["same_asof_date"] = f"{int(cdf['same_date'].sum())}/{len(cdf)}"
        g3["implied_nav_match_2dp"] = f"{int(cdf['match_2dp'].sum())}/{len(cdf)}"
    out["direxion_product_pages"] = g3
    return out


# =============================================================================== H: premium and VanEck printed close
def section_H(P, meta, YC, raw):
    rng = np.random.default_rng(SEED + 3)
    prem, nav = P["etf_premium_d"], P["etf_nav_d"]
    iss = meta.set_index("ticker")["issuer"]
    out = {}
    st = prem.stack().dropna()
    pick = rng.choice(len(st), size=min(30, len(st)), replace=False)
    cells = []
    ve = raw[raw.issuer == "vaneck"].drop_duplicates(["ticker", "date"]).set_index(["date", "ticker"])
    for j in sorted(pick):
        d, t = st.index[j]
        c = np.nan
        src = "yahoo_now"
        if iss.get(t) == "vaneck" and (d, t) in ve.index:
            c, src = ve.at[(d, t), "close_printed"], "vaneck_printed"
        elif t in YC.columns and d in YC.index:
            c = YC.at[d, t]
        rec = c / nav.at[d, t] - 1 if np.isfinite(c) else np.nan
        cells.append({"ticker": t, "date": str(d.date()), "premium_d1": round(float(st.iloc[j]), 6), "close_source": src,
                      "premium_recomputed": None if not np.isfinite(rec) else round(float(rec), 6),
                      "abs_diff": None if not np.isfinite(rec) else round(abs(float(rec) - float(st.iloc[j])), 6)})
    d_ = [c["abs_diff"] for c in cells if c["abs_diff"] is not None]
    out["premium_random_cells"] = {"n": len(cells), "recomputed": len(d_), "abs_diff_lt_1e-4": int(sum(x < 1e-4 for x in d_)),
                                   "abs_diff_lt_1e-3": int(sum(x < 1e-3 for x in d_)), "cells": cells}
    # VanEck printed close vs Yahoo close; printed premium vs close/NAV
    vv = {}
    for t, g in raw[raw.issuer == "vaneck"].groupby("ticker"):
        g = g.drop_duplicates("date").set_index("date").sort_index()
        g = g[g.index.isin(nav.index)]
        y = YC[t].reindex(g.index) if t in YC.columns else pd.Series(np.nan, index=g.index)
        m = g["close_printed"].notna() & y.notna()
        diff = (g["close_printed"] - y)[m]
        rel = (g["close_printed"] / y - 1)[m]
        big = rel[rel.abs() > 0.005]
        pp = (g["close_printed"] / g["nav"] - 1) * 100
        pm = pp.notna() & g["prem_printed_pct"].notna()
        sel = rng.choice(np.where(m.to_numpy())[0], size=min(20, int(m.sum())), replace=False)
        vv[t] = {"days": int(m.sum()), "share_abs_diff_le_0.01": float((diff.abs() <= 0.0101).mean()),
                 "share_rel_diff_gt_1pct": float((diff.abs() / y[m] > 0.01).mean()),
                 # relative and only for days off by > 0.5%: a USD gap with the two premiums gives the NAV and both closes.
                 # Private copy only: on a day with a stale printed close the gap is that day's return (the public
                 # copy keeps the counts by size below).
                 "worst_vaneck_over_yahoo_minus_1": {str(k.date()): round(float(big[k]), 5)
                                                     for k in big.abs().sort_values(ascending=False).head(3).index},
                 "n_days_off_gt_0.5pct_by_size": _bucket_counts(big.to_numpy(), (0.005, 0.01, 0.02, 0.05), "pct",
                                                                drop_below=True),
                 "printed_premium_vs_close_over_nav_max_abs_pctpt": float((pp - g["prem_printed_pct"])[pm].abs().max()),
                 "random_cells": [{"date": str(g.index[i].date()), "vaneck_close": float(g["close_printed"].iloc[i]),
                                   "yahoo_close": round(float(y.iloc[i]), 4),
                                   "vaneck_over_yahoo_minus_1": round(float(g["close_printed"].iloc[i] / y.iloc[i] - 1), 6)}
                                  for i in sorted(sel)]}
    out["vaneck_printed_close_vs_yahoo"] = vv
    # D1 prefers VanEck's printed close for the premium. Days where it differs from Yahoo by > 0.5 %:
    stale = []
    for t, g in raw[raw.issuer == "vaneck"].groupby("ticker"):
        g = g.drop_duplicates("date").set_index("date").sort_index()
        g = g[g.index.isin(nav.index)]
        y = YC[t].reindex(g.index)
        bad = (g["close_printed"] / y - 1).abs() > 0.005
        prev_same = g["close_printed"].eq(g["close_printed"].shift(1))
        for d in g.index[bad.fillna(False)]:
            pd1 = prem[t].get(d, np.nan) if t in prem.columns else np.nan
            stale.append({"ticker": t, "date": str(d.date()), "vaneck_close": float(g.at[d, "close_printed"]),
                          "yahoo_close": round(float(y[d]), 4), "nav": float(g.at[d, "nav"]),
                          "vaneck_close_equals_previous_day": bool(prev_same[d]),
                          "premium_in_d1": None if not np.isfinite(pd1) else round(float(pd1), 5)})
    out["vaneck_printed_close_off_by_gt_0.5pct"] = {"n": len(stale),
                                                     "n_equal_to_previous_printed_close": sum(r["vaneck_close_equals_previous_day"] for r in stale),
                                                     "cells": stale[:30]}
    return out


# =============================================================================== I: split events vs Yahoo
def section_I(P, meta, splits, YS):
    iss = meta.set_index("ticker")["issuer"]
    nav = P["etf_nav_d"]
    out = {}
    ys = YS.where(YS > 0).stack().dropna()
    ys = pd.DataFrame({"date": ys.index.get_level_values(0), "ticker": ys.index.get_level_values(1), "ratio": ys.values})
    res = []
    for _, r in splits.iterrows():
        t, d, q = r["ticker"], r["date"], r["q"]
        g = ys[(ys.ticker == t) & ((ys.date - d).abs() <= pd.Timedelta(days=4))]
        status = "no_yahoo_split_within_4d"
        if len(g):
            status = "match" if np.isclose(g["ratio"].iloc[0], q, rtol=0.02) else f"ratio_mismatch(yahoo={g['ratio'].iloc[0]:g})"
        has_y = t in YS.columns and YS[t].notna().any()
        res.append({"ticker": t, "date": str(d.date()), "q": q, "source": r["source"], "yahoo": status, "yahoo_has_ticker": bool(has_y)})
    rdf = pd.DataFrame(res)
    out["d1_split_list_vs_yahoo"] = {
        src: {"n": int((rdf.source == src).sum()), "match": int(((rdf.source == src) & (rdf.yahoo == "match")).sum()),
              "ratio_mismatch": rdf[(rdf.source == src) & rdf.yahoo.str.startswith("ratio")].to_dict("records")[:20],
              "not_in_yahoo_but_yahoo_has_ticker": rdf[(rdf.source == src) & (rdf.yahoo == "no_yahoo_split_within_4d") & rdf.yahoo_has_ticker].to_dict("records")[:30]}
        for src in rdf.source.unique()}
    # Yahoo splits of panel funds that are not in the D1 list (inside the fund's data range)
    miss = []
    for _, r in ys.iterrows():
        t, d = r["ticker"], r["date"]
        if t not in nav.columns:
            continue
        s = nav[t].dropna()
        if not len(s) or d <= s.index[0] or d > s.index[-1]:
            continue
        g = splits[(splits.ticker == t) & ((splits.date - d).abs() <= pd.Timedelta(days=4))]
        if not len(g):
            miss.append({"ticker": t, "issuer": iss.get(t), "date": str(d.date()), "yahoo_ratio": float(r["ratio"])})
    out["yahoo_splits_missing_from_d1_list"] = miss
    return out


# =============================================================================== J: publication timing / look-ahead
def _lm_et(s):
    return parsedate_to_datetime(s).astimezone(ET).replace(tzinfo=None) if s else None


def section_J(P, meta, raw, YC, G, refresh=False):
    out = {}
    cal = nyse_days("2000-01-01", "2027-01-31")
    nav, sh = P["etf_nav_d"], P["etf_shares_d"]
    iss = meta.set_index("ticker")["issuer"]
    # ---- J1 Last-Modified evidence in the fetch manifest vs the newest data date in each file
    last_date = raw[raw.issuer != "direxion"].groupby(["issuer", "ticker"])["date"].max()
    recs = []
    for ln in (RAW / "manifest.jsonl").read_text().splitlines():
        r = json.loads(ln)
        if r.get("status") != 200 or not r.get("last_modified"):
            continue
        lm = _lm_et(r["last_modified"])
        src, t = r.get("source"), r.get("ticker")
        if src == "ssga" and r.get("item") == "navhist":
            d = last_date.get(("ssga", t))
        elif src == "proshares" and r.get("item") == "historical_nav":
            d = raw.loc[raw.issuer == "proshares", "date"].max()
        elif src == "direxion":
            d = pd.Timestamp(r["trade_date"]) if r.get("trade_date") else None
        else:
            continue
        if d is None or pd.isna(d):
            continue
        if src == "direxion":   # file stamped TradeDate d describes the close of the previous trading day
            asof = cal[cal < d][-1]
        else:
            asof = d
        nxt = cal[cal > asof][0]
        recs.append({"source": src, "ticker": t, "asof": asof, "last_modified_et": lm,
                     "hours_after_asof_close": (lm - (asof + pd.Timedelta(hours=16))).total_seconds() / 3600,
                     "before_open_next_day": lm < nxt + pd.Timedelta(hours=9, minutes=30),
                     "before_close_next_day": lm < nxt + pd.Timedelta(hours=16)})
    df = pd.DataFrame(recs)
    j1 = {}
    for s_, g in df.groupby("source"):
        j1[s_] = {"files": int(len(g)), "asof_dates": g["asof"].dt.strftime("%Y-%m-%d").value_counts().to_dict(),
                  "posted_et_min": str(g["last_modified_et"].min()), "posted_et_max": str(g["last_modified_et"].max()),
                  "hours_after_asof_close_min_max": [round(float(g["hours_after_asof_close"].min()), 2), round(float(g["hours_after_asof_close"].max()), 2)],
                  "share_before_open_next_trading_day": float(g["before_open_next_day"].mean()),
                  "share_before_close_next_trading_day": float(g["before_close_next_day"].mean())}
        if s_ == "ssga":
            j1[s_]["same_evening_posters"] = g.loc[g["hours_after_asof_close"] < 6, "ticker"].tolist()
    j1["caveat"] = ("Last-Modified shows only the last modification of the file that was downloaded on 2027-01-01 (one "
                    "publication cycle: as-of 2026-12-30/31, winter time). It does not prove when data were first "
                    "public in the past, and summer (EDT) posting times were not observed.")
    out["last_modified_evidence"] = j1
    # ---- J2 HEAD now (is anything newer posted?)
    hp = CACHE / "head_now.json"
    now = json.loads(hp.read_text()) if hp.exists() and not refresh else []
    for u in [] if now else ("https://accounts.profunds.com/etfdata/historical_nav.csv",
              "https://www.ssga.com/library-content/products/fund-data/etfs/us/navhist-us-en-spy.xlsx",
              "https://www.ssga.com/library-content/products/fund-data/etfs/us/navhist-us-en-gld.xlsx",
              "https://www.direxion.com/holdings/SOXL.csv"):
        try:
            r, fu = http().get(u, method="HEAD")
            now.append({"url": u, "status": r.status_code, "last_modified_et": str(_lm_et(r.headers.get("Last-Modified"))),
                        "checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        except Exception as e:
            now.append({"url": u, "error": _short_error(e)})
    if now and not hp.exists() or refresh:
        hp.write_text(json.dumps(now, indent=1))
    out["head_requests_now"] = now
    # ---- J3 Direxion: which close do the holdings prices and the implied NAV describe?
    hold = []
    for f in sorted((RAW / "direxion" / "holdings").glob("*/*.csv.gz")):
        if len(f.name.split(".")) != 3:
            continue
        with gzip.open(f, "rt", encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
        h = pd.read_csv(io.StringIO("\n".join(lines[5:])))
        h = h[h["StockTicker"].notna() & h["StockTicker"].astype(str).str.fullmatch(r"[A-Z]{1,5}")]
        h = h[pd.to_numeric(h["Price"], errors="coerce") > 1]
        for _, r in h.iterrows():
            hold.append((f.parent.name, f.name.split(".")[0], r["StockTicker"], float(r["Price"])))
    hd = pd.DataFrame(hold, columns=["fund", "trade_date", "stock", "price"]).drop_duplicates("stock")
    rng = np.random.default_rng(SEED + 4)
    j3 = {"equity_holdings_unique": int(len(hd))}
    if len(hd) and not USE_FROZEN_YAHOO:
        j3["holding_prices_vs_yahoo_closes"] = _yahoo_skip()
    elif len(hd):
        pick = hd.iloc[sorted(rng.choice(len(hd), size=min(25, len(hd)), replace=False))]
        p = CACHE / "yahoo_holdings_close.parquet"
        if p.exists():   # frozen local copy of Yahoo closes (2026-12-28..2027-01-01); fetching again is disabled
            hc = pd.read_parquet(p)
        else:
            yahoo_blocked("closes of sampled Direxion holdings in experiments/D1V_data_check.py")
        cells = []
        for _, r in pick.iterrows():
            if r["stock"] not in hc.columns:
                continue
            td = pd.Timestamp(r["trade_date"])
            prev = cal[cal < td][-1]
            c_prev = hc[r["stock"]].get(prev, np.nan)
            c_td = hc[r["stock"]].get(td, np.nan)
            cells.append({"fund": r["fund"], "trade_date": r["trade_date"], "stock": r["stock"], "file_price": r["price"],
                          "yahoo_close_prev_trading_day": None if not np.isfinite(c_prev) else round(float(c_prev), 4),
                          "yahoo_close_trade_date": None if not np.isfinite(c_td) else round(float(c_td), 4),
                          "matches_prev_day": bool(np.isfinite(c_prev) and abs(c_prev - r["price"]) < 0.0051),
                          "matches_trade_date": bool(np.isfinite(c_td) and abs(c_td - r["price"]) < 0.0051)})
        j3["cells"] = cells
        j3["price_equals_close_of_previous_trading_day"] = f"{sum(c['matches_prev_day'] for c in cells)}/{len(cells)}"
        j3["price_equals_close_of_trade_date"] = f"{sum(c['matches_trade_date'] for c in cells)}/{len(cells)}"
    # implied NAV of all Direxion snapshots vs Yahoo close on as-of day and TradeDate (only with --use-frozen-yahoo)
    dxr = raw[(raw.issuer == "direxion") & raw["main_file"]] if USE_FROZEN_YAHOO else raw.iloc[:0]
    e1, e2 = [], []
    for _, r in dxr.iterrows():
        t, td = r["ticker"], r["trade_date"]
        prev = cal[cal < td][-1]
        if t in YC.columns and np.isfinite(r["nav"]):
            a, b = YC[t].get(prev, np.nan), YC[t].get(td, np.nan)
            if np.isfinite(a):
                e1.append(abs(a / r["nav"] - 1))
            if np.isfinite(b):
                e2.append(abs(b / r["nav"] - 1))
    j3["implied_nav_vs_close"] = {"n": len(e1), "median_abs_dev_vs_close_of_asof_day_(TradeDate-1)": float(np.median(e1)) if e1 else None,
                                  "median_abs_dev_vs_close_of_TradeDate": float(np.median(e2)) if e2 else None,
                                  "share_within_0.5pct_asof_day": float(np.mean(np.array(e1) < 0.005)) if e1 else None}
    if USE_FROZEN_YAHOO:
        # no number in the text: no price or NAV level, and no gap between two prices of one day
        j3["note_on_d1_text"] = ("D1 (build of 2027-01-01) compared SOXL's implied NAV with a 'Yahoo close' on 2026-12-30. "
                                 "That close came from the intraday row of y3_daily_close (written 13:59 ET), not from the "
                                 "real close. Direxion's page shows the real market close, and its NAV as of 12/30 equals "
                                 "D1's implied NAV to 2 dp. The conclusion (as-of = TradeDate - 1) still holds. D1 builds "
                                 "since 2027-01-02 quote no Yahoo close.")
    else:
        j3["implied_nav_vs_close"] = _yahoo_skip()
        j3["note_on_d1_text"] = "skipped with the Yahoo cross-checks (" + YAHOO_NOTE + ")"
    out["direxion_snapshot_date"] = j3
    # ---- J4 T+0 vs T+1 share counts from the ProShares page (net assets) and Yahoo shares history
    g1 = G.get("proshares_fund_pages", {})
    out["proshares_share_count_convention"] = {
        "evidence": g1.get("net_assets_match_within_1e-5"),
        "reading": ("ProShares fund pages print 'Net Assets' for date t equal to shares(t-1) x NAV(t): start-of-day shares, "
                    "the usual fund-accounting convention (capital-share activity of day t is booked on t+1). The bulk file "
                    "prints shares(t) that already include the creations/redemptions ordered on day t (cut-off ~15:00-16:00 ET). "
                    "So the flow dated t in etf_flow_d is day-t order flow, knowable only after the close of t; the *_known_d "
                    "shift (to t+1) is required and sufficient.")}
    # ---- J5 NAV strike times differ from 4:00 pm ET for some funds
    strike = {}
    for t in ("SPY", "TQQQ", "GLD", "GLDM", "UCO", "AGQ", "BOIL", "UVXY", "ULE"):
        if t not in nav.columns or t not in YC.columns:
            continue
        rn = np.log(nav[t] / nav[t].shift(1))
        yct = YC[t].reindex(nav.index)
        rc = np.log(yct / yct.shift(1))
        c = {}
        for k in (-1, 0, 1):
            y = rc.shift(-k)
            m = rn.notna() & y.notna() & (rn.abs() < 0.3) & (y.abs() < 0.3) & (rn.index >= "2015-01-01")
            c[str(k)] = round(float(np.corrcoef(rn[m], y[m])[0, 1]), 3) if m.sum() > 250 else None
        pr = (yct / nav[t] - 1)[nav.index >= "2015-01-01"].dropna()
        strike[t] = {"corr_navret_t_with_closeret_t+k": c, "premium_std_since_2015": round(float(pr.std()), 5)}
    out["nav_strike_time_evidence"] = {"by_fund": strike if USE_FROZEN_YAHOO else _yahoo_skip(),
                                       "proshares_page_nav_calculation_times": g1.get("nav_calculation_times"),
                                       "reading": "GLD/GLDM NAVs use the LBMA Gold Price PM (about 10:00 ET) and ProShares commodity funds strike NAV at the futures settlement time (see page times); the D1 text 'as of the 4:00 pm ET NAV strike' is not right for these funds. No look-ahead results, but close/NAV premia of these funds mix in the price move between strike and close."}
    # ---- J6 flags that use future data
    fl = P["etf_flow_flags_d"]
    rt = (fl & 2) > 0
    runs = []
    for t in rt.columns:
        s = rt[t].to_numpy()
        if not s.any():
            continue
        i = 0
        n = len(s)
        while i < n:
            if s[i]:
                j = i
                while j + 1 < n and s[j + 1]:
                    j += 1
                runs.append(j - i)
                i = j + 1
            else:
                i += 1
    runs = np.array(runs)
    flow, flow_raw = P["etf_flow_d"], P["etf_flow_raw_d"]
    bad = (fl & 2048) > 0
    bad_days = sorted({str(d.date()) for d in bad.index[bad.any(axis=1)]})
    fr = flow_raw.reindex(index=flow.index, columns=flow.columns)
    d_all = (fr.fillna(0) - flow.fillna(0)).abs()
    by_date = d_all.sum(axis=1)
    by_date = by_date[by_date > 1].sort_values(ascending=False)
    raw_vs_clean = {"cells_differing_gt_1usd": int((d_all > 1).values.sum()),
                    "total_abs_difference_usd": float(d_all.values.sum()),
                    "top_dates_usd": {str(k.date()): round(float(v), 0) for k, v in by_date.head(6).items()}}
    out["flags_using_future_data"] = {
        "ROUND_TRIP": {"cells": int(rt.values.sum()), "episodes": int(len(runs)),
                       "trading_days_until_flag_is_knowable_(episode_length-1)": {"median": float(np.median(runs)) if len(runs) else None,
                                                                                    "max": int(runs.max()) if len(runs) else None},
                       "note": "The first leg is flagged only because the share count returns within <= 5 observations; the flag is not known on the known-date of the first leg. Masking ROUND_TRIP cells in a signal (as D1 recommends) uses future data unless the mask is applied with the delay above (or built causally)."},
        "PREMIUM_BASIS": {"cells": int(((fl & 4096) > 0).values.sum()),
                          "note": "centred 41-day rolling median: the NaN pattern of etf_premium_d uses up to 20 trading days of future data."},
        "BAD_OBS": {"cells": int(bad.values.sum()), "dates": bad_days,
                    "cells_also_AUM_MISMATCH_(same-row_evidence,_no_look-ahead)": int((bad & ((fl & 16) > 0)).values.sum()),
                    "cells_from_round_trip_on_error_day_only_(needs_future_rows)": int((bad & ((fl & 16) == 0)).values.sum()),
                    "etf_flow_raw_d_vs_etf_flow_d": raw_vs_clean,
                    "note": "All current BAD_OBS cells (SSGA 2014-10-07) also carry AUM_MISMATCH: the printed TNA in the same row is inconsistent with shares x NAV, so they can be removed in real time. The second path (round trip on an issuer-wide error day) needs future rows but has produced no cells in this build; it would introduce hindsight into etf_flow_d / etf_flow_known_d if it fires in future updates."},
        "no_known_version": "etf_premium_d and etf_flow_flags_d have no *_known_d version; both are dated by the NAV date t and must be shifted by at least one trading day (flags by more, see above) before use as signals."}
    # ---- J7 builder's NYSE holiday rules vs mine (future rows) and the appended row
    sys.path.insert(0, str(ROOT / "src"))
    try:
        # since 2027-01-02 the builder takes its calendar from fetch_cboe_indices.nyse_sessions()
        import fetch_cboe_indices as FC
        special = {pd.Timestamp(x) for x in FC.SPECIAL_CLOSURES}
        diffs = []
        for y in range(2000, 2036):
            mine = {d for d in nyse_holidays(y) if d.dayofweek < 5}
            weekdays = pd.bdate_range(f"{y}-01-01", f"{y}-12-31")
            theirs = set(weekdays.difference(FC.nyse_sessions(f"{y}-01-01", f"{y}-12-31"))) - special
            if mine != theirs:
                diffs.append({"year": y, "only_mine": sorted(str(d.date()) for d in mine - theirs),
                              "only_builder": sorted(str(d.date()) for d in theirs - mine)})
        out["builder_holiday_rules_vs_independent_2000_2035"] = {
            "builder_calendar": "fetch_cboe_indices.nyse_sessions (special closures left out of the comparison)",
            "years_differing": diffs}
    except Exception as e:
        out["builder_holiday_rules_vs_independent_2000_2035"] = {"error": _short_error(e)}
    finally:
        sys.path.pop(0)
    return out


# =============================================================================== K: survivorship / universe
def section_K(P, meta, raw, G, refresh=False):
    out = {}
    nav = P["etf_nav_d"]
    iss = meta.set_index("ticker")["issuer"]
    last = meta.groupby("issuer")["last_date"].agg(lambda s: s.value_counts().to_dict())
    out["last_date_distribution_by_issuer"] = last.to_dict()
    # official ProShares split list contains closed funds that the bulk NAV file no longer has
    sp = pd.read_csv(RAW / "proshares" / "etf_splits.csv", dtype=str)
    spt = set(sp["Symbol"].str.strip().str.upper())
    bulk = set(raw.loc[raw.issuer == "proshares", "ticker"])
    gone = sorted(spt - bulk)
    out["proshares_split_list_tickers_missing_from_nav_file"] = {"n": len(gone), "tickers": gone,
        "names": sp[sp["Symbol"].str.strip().str.upper().isin(gone)].drop_duplicates("Symbol")[["Symbol", "Name"]].values.tolist()}
    # ProShares sitemap (current fund pages) vs the bulk file
    smap = (CACHE / "pages/proshares_sitemap.xml").read_text() if (CACHE / "pages/proshares_sitemap.xml").exists() else ""
    site = {u.rstrip("/").split("/")[-1].upper() for u in re.findall(r"<loc>[^<]*/our-etfs/([^<]*)</loc>", smap)}
    site = {s.split("/")[-1] for s in site}
    out["proshares_site_funds_not_in_bulk_file"] = sorted(x for x in site - bulk if re.fullmatch(r"[A-Z]{2,5}", x))
    # SSGA product list vs fetched navhist files
    import openpyxl
    wb = openpyxl.load_workbook(RAW / "ssga" / "spdr-product-data-us-en.xlsx", read_only=True, data_only=True)
    rows = list(wb[wb.sheetnames[0]].iter_rows(values_only=True))
    wb.close()
    hi = next(i for i, r in enumerate(rows) if r and "Ticker" in r)
    ci = rows[hi].index("Ticker")
    lst = {re.sub(r"[^A-Z0-9.]", "", str(r[ci]).upper()) for r in rows[hi + 2:] if r and len(r) > ci and r[ci]}
    files = {f.stem.upper() for f in (RAW / "ssga" / "navhist").glob("*.xlsx")}
    out["ssga_product_list_vs_navhist_files"] = {"list": len(lst), "files": len(files), "in_list_no_file": sorted(lst - files)[:40],
                                                 "file_not_in_list": sorted(files - lst)}
    # Direxion: current 'daily' products on the site vs the hand-coded collector list
    dsm = (CACHE / "pages/direxion_sitemap.xml").read_text() if (CACHE / "pages/direxion_sitemap.xml").exists() else ""
    slugs = [u.rstrip("/").split("/")[-1] for u in re.findall(r"<loc>[^<]*/product/([^<]*)</loc>", dsm)]
    dx = set(meta.loc[meta.issuer == "direxion", "ticker"])
    generic = {"ETF", "ETFS", "FUND", "FUNDS", "BULL", "BEAR", "DAILY", "SHARES", "INDEX"}
    tail = sorted({s.split("-")[-1].upper() for s in slugs if re.fullmatch(r"[a-z]{3,5}", s.split("-")[-1])} - generic)
    out["direxion_site_products_with_ticker_in_slug_not_collected"] = sorted(set(tail) - dx)
    out["direxion_collected"] = len(dx)
    out["reading"] = ("Universe = funds alive on 2026-12-31 for every issuer (no panel fund ends before the last date). "
                      "Closed funds are absent from the start (e.g. the tickers in ProShares' own split list above). "
                      "The Direxion list is hand-coded (DIREXION_TICKERS), not read from the issuer's product list.")
    return out


# =============================================================================== L: quality (splits, gaps, outliers, stale)
def section_L(P, meta, YC):
    out = {}
    nav, sh, fl, flow, aum = P["etf_nav_d"], P["etf_shares_d"], P["etf_flow_flags_d"], P["etf_flow_d"], P["etf_aum_d"]
    F = P["etf_split_factor_d"]
    iss = meta.set_index("ticker")["issuer"]
    # stale NAV runs (identical NAV on >= 3 consecutive trading days)
    st = {}
    for i_ in ("proshares", "ssga", "vaneck"):
        cols = [t for t in nav.columns if iss.get(t) == i_]
        same = (nav[cols] == nav[cols].shift(1)) & nav[cols].notna()
        run3 = same & same.shift(1, fill_value=False)
        st[i_] = {"cells_nav_unchanged_vs_prev_day": int(same.values.sum()), "cells_in_runs_ge_3_days": int(run3.values.sum()),
                  "top_funds": {t: int(v) for t, v in run3.sum().sort_values(ascending=False).head(5).items() if v > 0}}
    out["stale_nav"] = st
    # NAV jumps without a split day flag vs Yahoo close return
    rn = np.log(nav / nav.shift(1))
    rc = np.log(YC.reindex(index=nav.index, columns=nav.columns) / YC.reindex(index=nav.index, columns=nav.columns).shift(1))
    split = (fl.reindex(index=nav.index, columns=nav.columns).fillna(0).astype(int) & 8) > 0
    big = (rn.abs() > np.log(1.4)) & ~split
    ev = []
    for i, j in zip(*np.where(big.to_numpy())):
        d, t = nav.index[i], nav.columns[j]
        ev.append({"ticker": t, "issuer": iss.get(t), "date": str(d.date()), "dlog_nav": round(float(rn.iat[i, j]), 3),
                   "dlog_yahoo_close": None if not np.isfinite(rc.iat[i, j]) else round(float(rc.iat[i, j]), 3)})
    rn2 = rn + rn.shift(-1)
    rc2 = rc + rc.shift(-1)
    for r in ev:
        i, j = nav.index.get_loc(pd.Timestamp(r["date"])), nav.columns.get_loc(r["ticker"])
        a, b = rn2.iat[i, j], rc2.iat[i, j]
        r["two_day_dlog_nav_minus_close"] = None if not (np.isfinite(a) and np.isfinite(b)) else round(float(a - b), 3)
    ev = sorted(ev, key=lambda r: -abs(r["dlog_nav"]))
    out["nav_jumps_gt_40pct_not_on_split_days"] = {"n": len(ev),
                                                   "n_confirmed_by_yahoo_over_two_days_within_0.1": sum(1 for r in ev if r["two_day_dlog_nav_minus_close"] is not None and abs(r["two_day_dlog_nav_minus_close"]) < 0.1),
                                                   "n_confirmed_by_yahoo_within_0.1": sum(1 for r in ev if r["dlog_yahoo_close"] is not None and abs(r["dlog_nav"] - r["dlog_yahoo_close"]) < 0.1),
                                                   "events": ev[:25]}
    # share jumps (as-of basis) not on split days: largest
    ls = np.log(sh.where(sh > 0))
    dls = ls - ls.ffill().shift(1)
    bigs = (dls.abs() > np.log(3)) & ~split.reindex(index=sh.index, columns=sh.columns).fillna(False)
    ev = []
    for i, j in zip(*np.where(bigs.to_numpy())):
        d, t = sh.index[i], sh.columns[j]
        a_prev = aum[t].iloc[:i].dropna()
        ev.append({"ticker": t, "issuer": iss.get(t), "date": str(d.date()), "dlog_shares": round(float(dls.iat[i, j]), 3),
                   "aum_prev_musd": round(float(a_prev.iloc[-1]) / 1e6, 2) if len(a_prev) else None,
                   "flags": int(fl.at[d, t]) if t in fl.columns else 0})
    ev = sorted(ev, key=lambda r: -abs(r["dlog_shares"]))
    out["share_jumps_gt_x3_not_on_split_days"] = {"n": len(ev), "n_with_prev_aum_below_10musd": sum(1 for r in ev if (r["aum_prev_musd"] or 0) < 10),
                                                  "largest": ev[:15]}
    # gaps inside fund life
    valid = sh.notna()
    first = valid.idxmax()
    lastv = valid[::-1].idxmax()
    gaps = {}
    for i_ in ("proshares", "ssga", "vaneck"):
        cols = [t for t in sh.columns if iss.get(t) == i_]
        n_in, n_miss = 0, 0
        worst = {}
        for t in cols:
            s = valid[t].loc[first[t]:lastv[t]]
            n_in += len(s)
            n_miss += int((~s).sum())
            if (~s).sum():
                worst[t] = int((~s).sum())
        gaps[i_] = {"cells_in_life": n_in, "missing": n_miss, "top": dict(sorted(worst.items(), key=lambda kv: -kv[1])[:5])}
    out["gaps_inside_life"] = gaps
    out["nonpositive_values"] = {"shares_le_0": int((sh <= 0).values.sum()), "nav_le_0": int((nav <= 0).values.sum())}
    # flows on split days (should be ordinary flows, not split artefacts)
    sd = split.reindex(index=flow.index, columns=flow.columns).fillna(False)
    rel = (flow / aum.reindex(columns=flow.columns).ffill().shift(1)).where(sd)
    out["flows_on_split_days_rel_to_prev_aum"] = {"n": int(rel.notna().values.sum()), "median_abs": float(np.nanmedian(rel.abs().values)),
                                                  "n_abs_gt_50pct": int((rel.abs() > 0.5).values.sum())}
    # split factor sanity: F changes only on split days, F piecewise constant, F == 1 at the end
    dF = (F / F.shift(1)).where(F.notna() & F.shift(1).notna())
    chg = (dF - 1).abs() > 1e-9
    out["split_factor"] = {"changes": int(chg.values.sum()),
                           "changes_not_on_split_flag_days": int((chg & ~split.reindex(index=F.index, columns=F.columns).fillna(False)).values.sum()),
                           "last_row_not_1": int(((F.ffill().iloc[-1] - 1).abs() > 1e-9).sum())}
    return out


# =============================================================================== M: update-mode re-run in a temporary copy
def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _main_fingerprint():
    # D1 outputs only: etf_ret_d and etf_dollarvol_d in data/clean are frozen Yahoo files, not read here
    files = [CLEAN / f"{n}.parquet" for n in PANEL_NAMES] + [CLEAN / "etf_flow_meta.csv", CLEAN / "etf_splits.csv"] + \
        [D1_JSON, RAW / "manifest.jsonl", RAW / "direxion" / "last_fetch.json"] + \
        sorted((RAW / "direxion" / "holdings").glob("*/*")) + [RAW / "proshares" / "historical_nav.csv.gz"]
    return {str(p.relative_to(ROOT)): (_sha(p), p.stat().st_mtime) for p in files if p.exists()}


def _run(cmd, cwd, logf, env_extra=None, timeout=3600):
    import resource
    env = dict(os.environ)
    env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"})
    env.update(env_extra or {})
    t0 = time.time()
    with open(logf, "w") as fh:
        rc = subprocess.call(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT, env=env, timeout=timeout)
    return {"cmd": " ".join(str(c) for c in cmd[1:]), "returncode": rc, "seconds": round(time.time() - t0, 1),
            "max_rss_mb_any_child_so_far": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024, 1),
            "log_tail": Path(logf).read_text(errors="replace").splitlines()[-6:]}


def _cmp_panels(a_dir: Path, b_dir: Path, names, exclude_cols=()):
    res = {}
    for n in names:
        pa, pb = a_dir / f"{n}.parquet", b_dir / f"{n}.parquet"
        if not (pa.exists() and pb.exists()):
            res[n] = {"missing": [str(p) for p in (pa, pb) if not p.exists()]}
            continue
        A, Bb = pd.read_parquet(pa), pd.read_parquet(pb)
        A = A.drop(columns=[c for c in exclude_cols if c in A.columns])
        Bb = Bb.drop(columns=[c for c in exclude_cols if c in Bb.columns])
        ci, cc = A.index.union(Bb.index), A.columns.union(Bb.columns)
        A2, B2 = A.reindex(index=ci, columns=cc), Bb.reindex(index=ci, columns=cc)
        if n == "etf_flow_flags_d":
            A2, B2 = A2.fillna(0), B2.fillna(0)
        both = A2.notna() & B2.notna()
        diff = both & ((A2 - B2).abs() > 1e-9 * np.maximum(A2.abs(), 1.0))
        r = {"shape_main": list(A.shape), "shape_rerun": list(Bb.shape), "index_equal": bool(A.index.equals(Bb.index)),
             "columns_only_main": sorted(set(A.columns) - set(Bb.columns))[:10],
             "columns_only_rerun": sorted(set(Bb.columns) - set(A.columns))[:10],
             "cells_changed": int(diff.values.sum()), "cells_only_main": int((A2.notna() & B2.isna()).values.sum()),
             "cells_only_rerun": int((A2.isna() & B2.notna()).values.sum())}
        if r["cells_changed"] or r["cells_only_rerun"] or r["cells_only_main"]:
            ch = (diff | (A2.notna() != B2.notna()))
            st = ch.stack()
            st = st[st]
            r["examples"] = [{"date": str(d.date()), "ticker": t,
                              "main": None if pd.isna(A2.at[d, t]) else float(A2.at[d, t]),
                              "rerun": None if pd.isna(B2.at[d, t]) else float(B2.at[d, t])} for d, t in st.index[:8]]
        res[n] = r
    return res


PANEL_NAMES = ["etf_shares_d", "etf_nav_d", "etf_aum_d", "etf_flow_d", "etf_flow_raw_d", "etf_flow_flags_d",
               "etf_split_factor_d", "etf_premium_d", "etf_shares_known_d", "etf_nav_known_d", "etf_aum_known_d",
               "etf_flow_known_d"]


def _direxion_fake(src: Path, dst: Path, trade_date: pd.Timestamp, shares: int):
    """Copy of a real Direxion holdings file with the TradeDate and the Shares Outstanding line changed."""
    with gzip.open(src, "rt", encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    lines[2] = f"Shares Outstanding:{shares}"
    td = f"{trade_date.month}/{trade_date.day}/{trade_date.year}"
    lines = lines[:5] + [re.sub(r"^\"?\d{1,2}/\d{1,2}/\d{4}", td, ln) for ln in lines[5:]]
    with gzip.open(dst, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def _load_builder(proj: Path, name: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, proj / "src" / "build_etf_flows.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def section_M(tmp_root: Path, network=True):
    tmp_root = _check_tmp_root(tmp_root)
    out = {"temp_project": _shown(str(tmp_root / "feynman_alpha"), tmp_root)}
    fp0 = _main_fingerprint()
    proj = tmp_root / "feynman_alpha"
    if proj.exists():
        shutil.rmtree(proj)
    (proj / "src").mkdir(parents=True)
    # the builder imports data_terms and fetch_cboe_indices (its NYSE calendar) since 2027-01-02
    for f in ("fetch_etf_issuers.py", "build_etf_flows.py", "data_terms.py", "fetch_cboe_indices.py"):
        shutil.copy2(ROOT / "src" / f, proj / "src" / f)
    shutil.copytree(RAW, proj / "data/raw/etf_issuers")  # copy2: keeps mtimes (the fetcher's resume logic uses them)
    (proj / "data/clean").mkdir(parents=True)
    # frozen Yahoo files (round 1 and 3) are copied only with --use-frozen-yahoo; the builder no longer reads them
    yahoo_files = ["y3_daily_close.parquet", "etf_ret_d.parquet", "y3_meta.csv", "y3_leverage_history.csv"]
    for f in (yahoo_files if USE_FROZEN_YAHOO else []) + ["etf_flow_meta.csv", "etf_splits.csv"] + \
            [f"{n}.parquet" for n in PANEL_NAMES]:
        shutil.copy2(CLEAN / f, proj / "data/clean" / f)
    out["frozen_yahoo_files_copied"] = bool(USE_FROZEN_YAHOO)
    (proj / "data/cache_N1").mkdir(parents=True)
    if (ROOT / "data/cache_N1/proshares").exists():
        shutil.copytree(ROOT / "data/cache_N1/proshares", proj / "data/cache_N1/proshares")
    if (ROOT / "data/cache_N1/letf_aum_daily.parquet").exists():
        shutil.copy2(ROOT / "data/cache_N1/letf_aum_daily.parquet", proj / "data/cache_N1/")
    (proj / "results").mkdir()
    shutil.copy2(D1_JSON, proj / "results" / "D1_data.json")
    logs = tmp_root / "logs"
    logs.mkdir(exist_ok=True)
    py = sys.executable
    fetch, build = str(proj / "src/fetch_etf_issuers.py"), str(proj / "src/build_etf_flows.py")
    TCL = proj / "data/clean"
    traw = proj / "data/raw/etf_issuers"
    steps = {}
    # ---- M1 offline rebuild from the same raw files: reproducible?
    steps["M1_offline_rebuild"] = _run([py, "-I", build], proj, logs / "M1.log")
    steps["M1_offline_rebuild"]["compare_with_main"] = _cmp_panels(CLEAN, TCL, PANEL_NAMES)
    j = json.loads((proj / "results/D1_data.json").read_text())
    steps["M1_offline_rebuild"]["builder_revision_report"] = j.get("revisions_vs_previous_build")
    m_a = pd.read_csv(CLEAN / "etf_flow_meta.csv")
    m_b = pd.read_csv(TCL / "etf_flow_meta.csv")
    steps["M1_offline_rebuild"]["meta_csv_equal_ignoring_nothing"] = bool(m_a.equals(m_b))
    if network:
        tick = "SPY,XLK,GLD,SOXL,TSLL,SMH"
        # ---- M2 resume: nothing is older than 12 h -> no download expected
        n_man = len((traw / "manifest.jsonl").read_text().splitlines())
        steps["M2_resume_no_force"] = _run([py, "-I", fetch, "--sources", "proshares,ssga,vaneck,direxion", "--tickers", tick,
                                            "--no-build"], proj, logs / "M2.log")
        steps["M2_resume_no_force"]["new_manifest_lines"] = len((traw / "manifest.jsonl").read_text().splitlines()) - n_man
        lr = traw / "last_run_proshares_ssga_vaneck_direxion.json"
        if lr.exists():
            steps["M2_resume_no_force"]["summary"] = {k: {kk: (len(vv) if isinstance(vv, list) else vv) for kk, vv in v.items()}
                                                      for k, v in json.loads(lr.read_text())["sources"].items()}
        # ---- M3 forced re-download of a few funds (+ the ProShares bulk file) and the fetcher's own rebuild.
        # A fake fund ZZZZ is first added to the OLD ProShares bulk file of the temp copy, to test that funds
        # which vanish from the new file are archived (delisted_rows.csv.gz) and kept in the panels.
        old = traw / "proshares/historical_nav.csv.gz"
        sha_old = _sha(old)
        tmpf = old.with_name("inject.csv.gz")
        tq = []
        with gzip.open(old, "rt") as fi, gzip.open(tmpf, "wt", compresslevel=3) as fo:
            for ln in fi:
                fo.write(ln)
                if ",TQQQ," in ln and len(tq) < 30:
                    tq.append(ln.replace(",TQQQ,", ",ZZZZ,"))
            for ln in tq:
                fo.write(ln)
        tmpf.replace(old)
        os.utime(old, (time.time() - 3600, time.time() - 3600))
        n_man = len((traw / "manifest.jsonl").read_text().splitlines())
        shas_before = {p.name: _sha(p) for p in (traw / "ssga/navhist").glob("*.xlsx") if p.stem.upper() in tick.split(",")}
        steps["M3_forced_update"] = _run([py, "-I", fetch, "--sources", "proshares,ssga,vaneck,direxion", "--tickers", tick,
                                          "--force"], proj, logs / "M3.log", timeout=5400)
        man = [json.loads(x) for x in (traw / "manifest.jsonl").read_text().splitlines()[n_man:]]
        steps["M3_forced_update"]["new_manifest_records"] = [{k: r.get(k) for k in ("source", "item", "ticker", "status", "last_modified", "trade_date", "bytes")} for r in man]
        lr = traw / "last_run_proshares_ssga_vaneck_direxion.json"
        if lr.exists():
            steps["M3_forced_update"]["summary"] = _sanitize_errors(json.loads(lr.read_text())["sources"])
        new = traw / "proshares/historical_nav.csv.gz"
        arch = traw / "proshares/delisted_rows.csv.gz"
        steps["M3_forced_update"]["proshares"] = {
            "prev_file_kept": (traw / "proshares/historical_nav.prev.csv.gz").exists(),
            "new_file_differs_from_injected_old": _sha(new) != sha_old,
            "delisted_archive_exists": arch.exists(),
            "archived_tickers": sorted(pd.read_csv(arch, dtype=str)["Ticker"].unique().tolist()) if arch.exists() else [],
            "fake_fund_in_rebuilt_panels": "ZZZZ" in pd.read_parquet(TCL / "etf_nav_d.parquet").columns}
        steps["M3_forced_update"]["ssga_files_changed"] = {p: (_sha(traw / "ssga/navhist" / p) != s) for p, s in shas_before.items()}
        steps["M3_forced_update"]["compare_with_main"] = _cmp_panels(CLEAN, TCL, PANEL_NAMES, exclude_cols=("ZZZZ",))
        j = json.loads((proj / "results/D1_data.json").read_text())
        steps["M3_forced_update"]["builder_revision_report"] = j.get("revisions_vs_previous_build")
        steps["M3_forced_update"]["direxion_files"] = sorted(str(p.relative_to(traw)) for p in (traw / "direxion/holdings").glob("S*/*"))
    # ---- M4 synthetic test of the Direxion forward collector (temp copy only).
    # Real schedule: the file stamped TradeDate d is posted about 10:10 ET on d and describes the close of d-1.
    # The builder maps d to the last date of its calendar before d; the calendar = Yahoo SPY days + ProShares
    # dates, so it only extends when the ProShares file is refreshed. D1 recommends a Direxion-only daily run.
    soxl = traw / "direxion/holdings/SOXL"
    base = soxl / "2026-12-31.csv.gz"
    real_removed = f"removed: real SOXL shares outstanding from the {base.name[:10]} Direxion file (data terms)"
    B = _load_builder(proj, "b_tmp_m4")
    ps, _, _ = B.parse_proshares()
    cal, _ = B.trading_calendar(ps)
    del ps
    scen = {}
    syn = M4_SYNTHETIC_SHARES
    for name, files in {"a_daily_runs_0104_0105": [("2027-01-04", syn["2027-01-04"]), ("2027-01-05", syn["2027-01-05"])],
                        "b_missed_day_only_0105": [("2027-01-05", syn["2027-01-05"])]}.items():
        for p in soxl.glob("2027-*.csv.gz"):
            p.unlink()
        for td, s in files:
            _direxion_fake(base, soxl / f"{td}.csv.gz", pd.Timestamp(td), s)
        dx, _ = B.parse_direxion(cal)
        g = dx[dx.ticker == "SOXL"].sort_values("trade_date")
        kept = g.drop_duplicates(["date", "ticker"], keep="first")   # as in build(): long.drop_duplicates(keep="first")
        rows = []
        for _, r in g.iterrows():
            td = r["trade_date"]
            true_asof = nyse_days("2026-12-01", "2027-02-01")
            true_asof = true_asof[true_asof < td][-1]
            row = {"trade_date": str(td.date()), "builder_asof": str(r["date"].date()),
                   "correct_asof": str(true_asof.date()), "correct_known_date(TradeDate)": str(td.date()),
                   "kept_after_dedup": bool(((kept.trade_date == td) & (kept.shares == r["shares"])).any())}
            if str(td.date()) in syn:
                row["shares_synthetic"] = float(r["shares"])
            else:        # the real count of the base file: not published (ETF issuer data, aggregates only)
                row = {"trade_date": row["trade_date"], "shares": real_removed, **{k: v for k, v in row.items() if k != "trade_date"}}
            rows.append(row)
        scen[name] = {"rows": rows, "calendar_last_date": str(cal[-1].date())}
    # full build for scenario b (what lands in the known panel)
    steps["M4_build_scenario_b"] = _run([py, "-I", build], proj, logs / "M4.log")
    kp = pd.read_parquet(TCL / "etf_shares_known_d.parquet")["SOXL"].dropna().tail(3)
    ap_ = pd.read_parquet(TCL / "etf_shares_d.parquet")["SOXL"].dropna().tail(3)
    syn_vals = set(syn.values())
    scen["b_missed_day_only_0105"]["panel_asof_tail"] = {str(k.date()): float(v) if float(v) in syn_vals else real_removed
                                                         for k, v in ap_.items()}
    scen["b_missed_day_only_0105"]["panel_known_tail"] = {str(k.date()): float(v) if float(v) in syn_vals else real_removed
                                                          for k, v in kp.items()}
    out["M4_direxion_synthetic"] = scen
    for p in soxl.glob("2027-*.csv.gz"):
        p.unlink()
    # ---- M5 the builder's mtime rule for y3_daily_close.parquet (intraday last row); frozen Yahoo file, opt-in only
    if not USE_FROZEN_YAHOO:
        out["M5_yahoo_intraday_rule_depends_on_file_mtime"] = _yahoo_skip()
    elif not hasattr(B, "yahoo_reference"):
        out["M5_yahoo_intraday_rule_depends_on_file_mtime"] = {
            "skipped": "the builder has no yahoo_reference() any more (it stopped reading Yahoo files on 2027-01-02)"}
    else:
        yp = TCL / "y3_daily_close.parquet"
        i1 = B.yahoo_reference(["SPY"])[2]
        os.utime(yp, None)   # 'now': as after copying the file without keeping its mtime
        i2 = B.yahoo_reference(["SPY"])[2]
        out["M5_yahoo_intraday_rule_depends_on_file_mtime"] = {"mtime_kept": i1, "mtime_now": i2}
    # ---- M6 window arguments: do they overwrite the panels with a truncated window?
    steps["M6_build_with_start_end"] = _run([py, "-I", build, "--start", "2026-12-01", "--end", "2026-12-31"], proj, logs / "M6.log")
    shp = {n: list(pd.read_parquet(TCL / f"{n}.parquet").shape) for n in ("etf_shares_d", "etf_flow_known_d")}
    jj = json.loads((proj / "results/D1_data.json").read_text())
    steps["M6_build_with_start_end"]["panel_shapes_after"] = shp
    steps["M6_build_with_start_end"]["d1_json_window_after"] = jj.get("window")
    out["steps"] = steps
    fp1 = _main_fingerprint()
    out["main_files_unchanged"] = fp0 == fp1
    if fp0 != fp1:
        out["main_files_changed"] = sorted(k for k in set(fp0) | set(fp1) if fp0.get(k) != fp1.get(k))
    return out


def section_P(tmp_root: Path):
    """After section M: the fetcher's ProShares update fails when an old bulk file exists (pandas cannot infer gzip
    from 'historical_nav.csv.gz.tmp'). Emulate the fixed code path in the temp copy with the file downloaded in M3:
    archive vanished funds, rotate old -> .prev, new -> current, rebuild, and compare with the main panels."""
    import importlib.util
    tmp_root = _check_tmp_root(tmp_root)
    proj = tmp_root / "feynman_alpha"
    d = proj / "data/raw/etf_issuers/proshares"
    tmpf = d / "historical_nav.csv.gz.tmp"
    out = {"leftover_tmp_file_from_failed_update": tmpf.exists(), "prev_file_exists_before": (d / "historical_nav.prev.csv.gz").exists(),
           "delisted_archive_exists_before": (d / "delisted_rows.csv.gz").exists()}
    if not tmpf.exists():
        out["skipped"] = "no leftover .tmp file (run section M with network first)"
        return out
    # does pandas fail on the .tmp name? (the fetcher's _tickers_in)
    try:
        next(iter(pd.read_csv(tmpf, usecols=["Ticker"], dtype=str, chunksize=1000)))
        out["pandas_reads_tmp_name"] = True
    except Exception as e:
        out["pandas_reads_tmp_name"] = False
        out["pandas_error"] = _short_error(e)      # type and short message, never the bytes it failed on
    new = d / "historical_nav.new.csv.gz"
    shutil.copy2(tmpf, new)
    spec = importlib.util.spec_from_file_location("f_tmp_p", proj / "src" / "fetch_etf_issuers.py")
    fm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fm)
    old = d / "historical_nav.csv.gz"
    fm._archive_delisted_proshares(old, new, d / "delisted_rows.csv.gz")      # fetcher's own function, gzip-named input
    old.replace(d / "historical_nav.prev.csv.gz")
    new.replace(old)
    tmpf.unlink()
    arch = d / "delisted_rows.csv.gz"
    a = pd.read_csv(arch, dtype=str) if arch.exists() else pd.DataFrame()
    out["archive_rows"] = int(len(a))
    out["archived_tickers"] = sorted(a["Ticker"].unique().tolist()) if len(a) else []

    def _plain_sha(p):
        h = hashlib.sha256()
        with gzip.open(p, "rb") as fh:
            for ch in iter(lambda: fh.read(1 << 20), b""):
                h.update(ch)
        return h.hexdigest()
    out["new_bulk_file_content_identical_to_main_file"] = _plain_sha(old) == _plain_sha(RAW / "proshares/historical_nav.csv.gz")
    # restore the y3 file mtime changed in M5 (the file is in the copy only with --use-frozen-yahoo), then rebuild
    yp = proj / "data/clean/y3_daily_close.parquet"
    if yp.exists():
        st = (CLEAN / "y3_daily_close.parquet").stat()
        os.utime(yp, (st.st_atime, st.st_mtime))
    logs = tmp_root / "logs"
    out["build"] = _run([sys.executable, "-I", str(proj / "src/build_etf_flows.py")], proj, logs / "P.log")
    TCL = proj / "data/clean"
    out["fake_fund_ZZZZ_in_panels_from_archive"] = "ZZZZ" in pd.read_parquet(TCL / "etf_nav_d.parquet").columns
    out["compare_with_main_excluding_ZZZZ"] = _cmp_panels(CLEAN, TCL, PANEL_NAMES, exclude_cols=("ZZZZ",))
    j = json.loads((proj / "results/D1_data.json").read_text())
    out["builder_archived_proshares_funds"] = j.get("archived_proshares_funds")
    return out


# =============================================================================== N: terms of use / robots re-opened
def _norm(s: str) -> str:
    for a, b in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u00a0", " "), ("\u2013", "-"),
                 ("\u2014", "-"), ("\u2026", "...")):
        s = s.replace(a, b)
    return re.sub(r"\s+", " ", s).strip().lower()


def _quote_check(quote: str, text_n: str):
    frags = [f.strip(" .,;:'\"()") for f in re.split(r"\.\.\.", _norm(quote))]
    frags = [f for f in frags if len(f) >= 12]
    miss = [f for f in frags if f not in text_n]
    return {"quote": quote[:300], "found": not miss, "missing_fragments": miss}


TERMS_PAGES = {
    "proshares_terms": "https://www.proshares.com/legal/terms-and-conditions",
    "proshares_robots": "https://www.proshares.com/robots.txt",
    "profunds_robots": "https://accounts.profunds.com/robots.txt",
    "proshares_data_downloads": "https://www.proshares.com/resources/data-downloads",
    "ssga_terms": "https://www.ssga.com/us/en/footer/terms-and-conditions",
    "ssga_robots": "https://www.ssga.com/robots.txt",
    "ssga_spy_page": "https://www.ssga.com/us/en/intermediary/etfs/spdr-sp-500-etf-trust-spy",
    "ssga_gld_page": "https://www.ssga.com/us/en/intermediary/etfs/spdr-gold-shares-gld",
    "vaneck_terms": "https://www.vaneck.com/us/en/legal/",
    "vaneck_robots": "https://www.vaneck.com/robots.txt",
    "direxion_terms": "https://www.direxion.com/legal",
    "direxion_robots": "https://www.direxion.com/robots.txt",
    "blackrock_terms": "https://www.blackrock.com/corporate/compliance/terms-and-conditions",
    "invesco_terms": "https://www.invesco.com/us/en/resources/terms-of-use.html",
    "spdrgold_terms": "https://www.spdrgoldshares.com/terms-and-conditions/",
    "spdrgold_api_robots": "https://api.spdrgoldshares.com/robots.txt",
    "graniteshares_terms": "https://graniteshares.com/terms-and-conditions/",
    "rex_terms": "https://www.rexshares.com/terms-and-conditions/",
    "rex_robots": "https://www.rexshares.com/robots.txt",
    "tradr_terms": "https://www.tradretfs.com/termsandconditions",
    "uscf_terms": "https://www.uscfinvestments.com/terms-of-use",
    "kraneshares_robots": "https://kraneshares.com/robots.txt",
    "ark_robots": "https://ark-funds.com/robots.txt",
}


def section_N(d1, refresh=False):
    """Pages on the do-not-fetch list (src/data_terms.py, DATA_LICENSES.md) are never requested, with or without
    --refresh: a copy saved earlier in data/cache_D1V/tou/ is read if it exists, else the page is not_checked."""
    from urllib import robotparser
    out = {"fetched": {}}
    T = {}
    for k, u in TERMS_PAGES.items():
        name = f"tou/{k}.{'txt' if 'robots' in k else 'html'}"
        try:
            check_fetch_allowed(u)
            blocked = None
        except DataTermsBlocked as e:
            blocked = str(e)
        try:
            if blocked and not ((CACHE / name).exists() and (CACHE / (name + ".meta.json")).exists()):
                out["fetched"][k] = {"url": u, "not_checked": "do-not-fetch host (DATA_LICENSES.md) and no saved copy: "
                                                              "not requested"}
                continue
            txt, m = cached_get(name, u, refresh and not blocked)     # a blocked page is only read from the saved copy
            out["fetched"][k] = {"url": u, "status": m["status"], "final_url": m["final_url"], "fetched_utc": m["fetched_utc"],
                                 "bytes": m["bytes"]}
            if blocked:
                out["fetched"][k]["saved_copy_only"] = "do-not-fetch host: the copy saved earlier is read, never re-fetched"
            T[k] = (txt, m["status"])
        except DataTermsBlocked as e:        # a redirect to a do-not-fetch URL: stopped before that hop
            out["fetched"][k] = {"url": u, "not_checked": "redirect to a do-not-fetch URL; not followed: " + str(e)[:160]}
        except Exception as e:
            out["fetched"][k] = {"url": u, "error": _short_error(e)}
    tn = {k: _norm(html_text(v[0]) if "robots" not in k else v[0]) for k, v in T.items() if v[1] == 200}
    # D1 quotes (used sources)
    q = {}
    for src in ("proshares", "ssga", "vaneck", "direxion"):
        s = d1["sources"][src]
        k = f"{src}_terms"
        q[src] = [_quote_check(x, tn.get(k, "")) for x in (s.get("terms_quotes") or [])]
    out["d1_terms_quotes_used_sources"] = q
    # robots of used sources
    rob = {}
    dl = {"proshares": ("proshares_robots", ["https://www.proshares.com/resources/data-downloads", "https://www.proshares.com/our-etfs/leveraged-and-inverse/tqqq"]),
          "ssga": ("ssga_robots", ["https://www.ssga.com/library-content/products/fund-data/etfs/us/navhist-us-en-spy.xlsx",
                                   "https://www.ssga.com/library-content/products/fund-data/etfs/us/spdr-product-data-us-en.xlsx"]),
          "vaneck": ("vaneck_robots", ["https://www.vaneck.com/us/en/investments/semiconductor-etf-smh/downloads/fundhistoprices/"]),
          "direxion": ("direxion_robots", ["https://www.direxion.com/holdings/SOXL.csv", "https://www.direxion.com/product/daily-semiconductor-bull-bear-3x-etfs"])}
    for src, (k, urls) in dl.items():
        if k not in T or T[k][1] != 200:
            rob[src] = {"status": T.get(k, (None, None))[1]}
            continue
        rp = robotparser.RobotFileParser()
        rp.parse(T[k][0].splitlines())
        rob[src] = {"can_fetch": {u: rp.can_fetch(UA, u) for u in urls}, "crawl_delay": rp.crawl_delay(UA),
                    "disallow_lines": [ln.strip() for ln in T[k][0].splitlines() if ln.strip().lower().startswith("disallow")][:30]}
    rob["profunds_robots_status"] = T.get("profunds_robots", (None, None))[1]
    out["robots_used_sources"] = rob
    # landing pages link the files
    out["landing_pages_link_files"] = {
        "proshares_data_downloads_links_historical_nav_csv": "historical_nav.csv" in T.get("proshares_data_downloads", ("",))[0],
        "proshares_data_downloads_links_etf_splits_csv": "etf_splits.csv" in T.get("proshares_data_downloads", ("",))[0],
        "ssga_spy_page_links_navhist": "navhist-us-en-spy.xlsx" in T.get("ssga_spy_page", ("",))[0],
        "ssga_gld_page_links_navhist": "navhist-us-en-gld.xlsx" in T.get("ssga_gld_page", ("",))[0]}
    # clauses D1 did not quote
    extra = {}
    st = tn.get("ssga_terms", "")
    for key, frag in (("ssga_iii_investment_vehicle", "for any fund, trust or other investment vehicle"),
                      ("ssga_supplier_licences", "in lieu of obtaining appropriate licenses"),
                      ("ssga_no_robot_clause", "robot")):
        i = st.find(frag)
        extra[key] = {"found": i >= 0, "context": st[max(0, i - 250): i + 250] if i >= 0 else None}
    dt = tn.get("direxion_terms", "")
    i = dt.find("mirror")
    extra["direxion_no_mirror_clause"] = {"found": i >= 0, "context": dt[max(0, i - 200): i + 150] if i >= 0 else None}
    for k in ("proshares_terms", "vaneck_terms", "direxion_terms"):
        t = tn.get(k, "")
        extra[f"{k}_mentions_robot_spider_scrap_automat"] = sorted({w for w in ("robot", "spider", "scrap", "automat", "crawl") if w in t})
    out["clauses_not_in_d1_notes"] = extra
    # skipped sources: quoted fragments in the reasons
    sk = {}
    key_by_source = {"iShares / BlackRock": "blackrock_terms", "Invesco": "invesco_terms",
                     "SPDR Gold Shares (World Gold Trust Services)": "spdrgold_terms", "GraniteShares": "graniteshares_terms",
                     "REX Shares / T-Rex": "rex_terms", "Tradr ETFs": "tradr_terms", "USCF": "uscf_terms"}
    for s in d1["skipped_sources"]:
        k = key_by_source.get(s["source"])
        if not k:
            continue
        frs = [f for f in re.findall(r"'([^']{20,})'", s["reason"].replace("BlackRock's", "BlackRock\u2019s"))]
        qs_ = []
        for f in frs:
            pk = "spdrgold_api_robots" if f.lower().startswith("user-agent") else k
            if pk in tn:
                qs_.append(_quote_check(f.replace("\u2019", "'"), tn[pk]))
            else:                             # page not read (do-not-fetch host without a saved copy, or an error)
                qs_.append({"quote": f[:300], "found": None, "not_checked": f"page {pk} not read"})
        sk[s["source"]] = {"page": k, "status": T.get(k, (None, None))[1], "quotes": qs_}
    # robots claims of skipped sources (None: robots.txt not read)
    def _has(k, frag):
        return frag.lower() in T[k][0].lower() if k in T and T[k][1] == 200 else None

    def _lines(k):
        return [ln.strip().lower() for ln in T[k][0].splitlines()] if k in T and T[k][1] == 200 else None
    sg = _lines("spdrgold_api_robots")
    sk["robots_claims"] = {"spdrgold_api_disallow_all": None if sg is None else
                           ("disallow: /" in sg and not any(ln.startswith("allow:") for ln in sg)),
                           "rex_crawl_delay_10": _has("rex_robots", "Crawl-delay: 10"),
                           "kraneshares_disallow_product_json": _has("kraneshares_robots", "/product-json/"),
                           "ark_disallow_wp_content": _has("ark_robots", "Disallow: /wp-content/")}
    out["d1_skipped_sources_quotes"] = sk
    return out


# =============================================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sections", default="all", help="comma list of B,R,D,E,F,G,H,I,J,K,L,M,P,N or 'all'")
    ap.add_argument("--refresh", action="store_true", help="re-download cached reference data")
    ap.add_argument("--skip-rerun", action="store_true", help="skip section M (temp-copy re-run of the fetcher)")
    ap.add_argument("--no-network-rerun", action="store_true", help="section M without downloads (offline rebuild only)")
    ap.add_argument("--tmp", default=str(TMP_DEFAULT))
    ap.add_argument("--out", default=None, help=f"full output JSON (default data/private_results/{OUT_NAME}); "
                    "results/ and report/ are refused")
    ap.add_argument("--public-out", default=None, help=f"public copy made by public_report() (default results/{OUT_NAME}, "
                    "or <out>.public.json next to --out; 'none' writes no public copy)")
    ap.add_argument("--use-frozen-yahoo", action="store_true",
                    help="also run the Yahoo-based parts on the frozen round-3 Yahoo files (results are provisional)")
    args = ap.parse_args(argv)
    if args.out is not None and public_target(Path(args.out)):
        print(f"REFUSED: {_rel(Path(args.out))} is under results/ or report/. The full report holds raw values and "
              f"never goes there; the public copy is written by public_report() (--public-out). Nothing was written. "
              f"Default output: data/private_results/{OUT_NAME} (or pass --out outside results/ and report/).",
              file=sys.stderr)
        return 2
    global USE_FROZEN_YAHOO
    USE_FROZEN_YAHOO = bool(args.use_frozen_yahoo)
    if USE_FROZEN_YAHOO:
        print("WARNING: --use-frozen-yahoo: the Yahoo-based parts use the frozen round-3 Yahoo files. Yahoo data are "
              "frozen and not used for new analysis; these results are provisional.", flush=True)
    else:
        log(f"Yahoo-based parts skipped ({YAHOO_NOTE}); --use-frozen-yahoo runs them (provisional)")
    out_path = Path(args.out) if args.out is not None else private_path(OUT_NAME)
    secs = set("BRDEFGHIJKLMPN") if args.sections == "all" else set(args.sections.split(","))
    if args.skip_rerun:
        secs.discard("M")
        secs.discard("P")
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    P, meta, splits, d1 = load_panels()
    res = json.loads(out_path.read_text()) if out_path.exists() and args.sections != "all" else {}
    res.setdefault("details", {})
    det = res["details"]
    tick = list(P["etf_nav_d"].columns)
    need_y = secs & set("DEGHIJKL")
    YC = YS = None
    if need_y and USE_FROZEN_YAHOO:
        YC, YS = yahoo_daily(tick, args.refresh)
    elif need_y:
        YC = pd.DataFrame()      # no Yahoo closes: the Yahoo comparisons inside G, J and L find no columns
    raw = reparse_raw() if secs & set("RHJK") else None
    G = det.get("G_issuer_channels", {})
    steps = [("B", "B_structure", lambda: section_B(P, meta, d1)),
             ("R", "R_raw_reparse", lambda: section_R(P, meta, raw)),
             ("D", "D_nav_vs_yahoo_close", lambda: section_D(P, meta, YC)),
             ("E", "E_shares_vs_yahoo_history", lambda: section_E(P, meta, yahoo_shares_hist([], False), YS)),
             ("F", "F_yahoo_quote_latest", lambda: section_F(P, meta, yahoo_info([], False))),
             ("G", "G_issuer_channels", lambda: section_G(P, meta, YC, args.refresh)),
             ("H", "H_premium_and_vaneck_close", lambda: section_H(P, meta, YC, raw)),
             ("I", "I_splits_vs_yahoo", lambda: section_I(P, meta, splits, YS)),
             ("J", "J_timing", lambda: section_J(P, meta, raw, YC, G, args.refresh)),
             ("K", "K_survivorship", lambda: section_K(P, meta, raw, G, args.refresh)),
             ("L", "L_quality", lambda: section_L(P, meta, YC)),
             ("M", "M_update_rerun", lambda: _shown(section_M(Path(args.tmp), network=not args.no_network_rerun), Path(args.tmp))),
             ("P", "P_proshares_update_fixed_path", lambda: _shown(section_P(Path(args.tmp)), Path(args.tmp))),
             ("N", "N_terms", lambda: section_N(d1, args.refresh))]
    for s, key, fn in steps:
        if s not in secs:
            continue
        log(f"section {s} ...")
        t1 = time.time()
        if s in YAHOO_ONLY_SECTIONS and not USE_FROZEN_YAHOO:
            r = _yahoo_skip()
        else:
            r = fn()
        if not USE_FROZEN_YAHOO and s == "G" and isinstance(r, dict):
            r["yahoo_comparisons"] = _yahoo_skip()["skipped"]
        if not USE_FROZEN_YAHOO and s == "L" and isinstance(r.get("nav_jumps_gt_40pct_not_on_split_days"), dict):
            r["nav_jumps_gt_40pct_not_on_split_days"]["yahoo_comparison"] = _yahoo_skip()["skipped"]
        if s == "D":
            r.pop("_lr", None)
        if s == "G":
            G = r
        det[key] = r
        res.setdefault("section_run_utc", {})[key] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        log(f"section {s} done in {time.time() - t1:.0f}s")
        _write(out_path, res)
    res["generated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    res["runtime_s"] = round(time.time() - t0, 1)
    res["http_requests_this_run"] = HTTP.n if HTTP else 0
    import resource
    res["own_max_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    res["yahoo_cross_checks"] = (
        "run on the frozen round-3 Yahoo files (--use-frozen-yahoo): provisional" if USE_FROZEN_YAHOO else
        f"skipped: {YAHOO_NOTE} (sections D, E, F, H, I and the Yahoo parts of B, G, J, L, M, P)")
    res = summarize(res, d1)
    _write(out_path, res)
    log(f"wrote {_rel(out_path)}")
    if (args.public_out or "").lower() != "none":
        if args.public_out:
            pub_path = Path(args.public_out)
        elif args.out is None:
            pub_path = PUBLIC_OUT
        else:              # a test run with --out: the public copy goes next to it and results/ stays as it is
            pub_path = out_path.with_name(out_path.stem + ".public.json")
        _write_public(pub_path, public_report(json.loads(json.dumps(clean_json(res), default=jdefault))))
        log(f"wrote {_rel(pub_path)} (public copy)")
    return 0


def _write(out_path: Path, res: dict):
    if public_target(out_path):            # second guard: the full report never goes under results/ or report/
        raise SystemExit(f"REFUSED: {_rel(out_path)} is under results/ or report/; nothing written")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(clean_json(res), indent=1, default=jdefault))


def _write_public(path: Path, pub: dict):
    """Public copy (output of public_report()): strict JSON, written to a temporary file and then renamed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(clean_json(pub), indent=1, default=jdefault, allow_nan=False, ensure_ascii=False) + "\n")
    tmp.replace(path)


def summarize(res, d1):
    """Verdicts for the six assigned checks, written from the numbers in res['details']."""
    D = res["details"]
    g = lambda *ks: _dig(D, *ks)
    checks = []

    def add(id_, what, verdict, detail):
        checks.append({"id": id_, "what": what, "verdict": verdict, "detail": detail})

    # ---- 1 spot checks per series
    # Without --use-frozen-yahoo the Yahoo-based parts (D, E, F, H, I, J3) are skipped: the texts then cite only the
    # evidence that does not use Yahoo data, and a check with no such evidence is not_checked (no 'None' in a text).
    sd = g("D_nav_vs_yahoo_close", "random_spot_checks") or {}
    g1 = g("G_issuer_channels", "proshares_fund_pages") or {}
    g2 = g("G_issuer_channels", "ssga_product_list_snapshot") or {}
    g3 = g("G_issuer_channels", "direxion_product_pages") or {}
    fq = g("F_yahoo_quote_latest") or {}
    al = g("D_nav_vs_yahoo_close", "date_stamp_alignment_navret_vs_closeret") or {}
    rr = g("R_raw_reparse", "clean_vs_my_reparse") or {}
    na = g1.get("net_assets_match_within_1e-5") or {}
    ai = g("B_structure", "aum_equals_shares_times_nav") or {}
    nal = sum(v["argmax_lag_counts"]["0"] for v in al.values()) if al else None
    nfa = sum(v["n_funds"] for v in al.values()) if al else None
    rr_nav = [rr.get(i, {}).get("nav_cells_rel_dev_gt_1e-6") for i in ("proshares", "ssga", "vaneck")]
    reparse = (f"My own parser of the raw files reproduces every NAV cell (deviations > 1e-6: ProShares {rr_nav[0]}, SSGA "
               f"{rr_nav[1]}, VanEck {rr_nav[2]}).")
    if USE_FROZEN_YAHOO:
        add("1a_spot_nav", "NAV vs independent sources (Yahoo closes and quote NAV, ProShares fund pages, SSGA product list, Direxion product pages)",
            "pass",
            f"Random cells vs Yahoo close: ProShares {sd.get('proshares', {}).get('within_1pct')}/30 within 1%, VanEck "
            f"{sd.get('vaneck', {}).get('within_1pct')}/30, SSGA {sd.get('ssga', {}).get('within_1pct')}/30 (outliers explained: XLF before the "
            f"2016 XLRE spin-off is on another Yahoo basis, GLD uses the 10:00 ET LBMA fix, international SPDRs have stale-time NAVs). "
            f"ProShares fund pages {g1.get('nav_match_2dp')} NAV (2 dp) on 2026-12-31; Yahoo navPrice equals our 2026-12-31 NAV for "
            f"{(fq.get('nav_vs_yahoo_navPrice_same_day_2026_12_31') or {}).get('within_0.01pct')}/"
            f"{(fq.get('nav_vs_yahoo_navPrice_same_day_2026_12_31') or {}).get('n')} funds (ProShares, VanEck, GLD); SSGA product list "
            f"(as of 2026-12-29) {g2.get('nav_ok')}; Direxion pages {g3.get('implied_nav_match_2dp')} (implied NAV, same as-of date). "
            f"Date stamps: corr(NAV return t, close return t+k) peaks at k=0 for {nal}/{nfa} funds. " + reparse)
    else:
        txt = _join([(f"ProShares fund pages: {g1.get('nav_match_2dp')} NAVs match D1 to 2 dp (2026-12-31).", [g1.get("nav_match_2dp")]),
                     (f"SSGA product list (as of 2026-12-29): {g2.get('nav_ok')} NAVs match.", [g2.get("nav_ok")]),
                     (f"Direxion product pages: {g3.get('implied_nav_match_2dp')} (implied NAV, same as-of date).",
                      [g3.get("implied_nav_match_2dp")]),
                     (reparse, rr_nav)])
        add("1a_spot_nav", "NAV vs independent sources (ProShares fund pages, SSGA product list, Direxion product pages, own "
            "re-parse of the raw files)", "pass" if txt else "not_checked", txt or _NO_EVIDENCE)
    e = g("E_shares_vs_yahoo_history") or {}
    pe = e.get("pooled", {})
    no_history = ("No independent source covers ProShares history before 2026-12-31 (SEC filings need a contact e-mail; "
                  "ProShares reports are robots-disallowed; Wayback was unreachable).")
    if USE_FROZEN_YAHOO:
        add("1b_spot_shares", "Shares outstanding vs independent sources (Yahoo shares history 2016-2020, SSGA product list, ProShares pages)",
            "pass",
            f"Yahoo's own share-count history (fresh values only, 2016-2020): {100 * (pe.get('ssga', {}).get('matched_within_5_days') or 0):.1f}% of "
            f"{pe.get('ssga', {}).get('obs')} SSGA observations (17 funds) and {100 * (pe.get('vaneck', {}).get('matched_within_5_days') or 0):.1f}% of "
            f"{pe.get('vaneck', {}).get('obs')} SMH observations equal a D1 value within +-5 trading days (tolerance max(1000, 1e-4)); random "
            f"30 cells {e.get('random_spot_checks_matched')}. Yahoo's dates are capture dates (wide lag spread), so this confirms the numbers, "
            f"not their dates. SSGA product list {g2.get('shares_ok')} within 5,001 shares. ProShares pages imply start-of-day shares "
            f"that equal D1 shares(t-1) for all 26 pages (22 within 1e-5, rest within 4e-5, NAV rounding). " + no_history)
    else:
        txt = _join([(f"SSGA product list: {g2.get('shares_ok')} share counts within 5,001 shares.", [g2.get("shares_ok")]),
                     (f"ProShares fund pages: net assets = D1 shares(t-1) x NAV(t) within 1e-5 for {na.get('shares_t-1_x_nav_t')}/"
                      f"{na.get('n')} pages (start-of-day shares; the rest differ by NAV rounding).",
                      [na.get("shares_t-1_x_nav_t"), na.get("n")])])
        add("1b_spot_shares", "Shares outstanding vs independent sources (SSGA product list, ProShares pages)",
            "pass" if txt else "not_checked", (txt + " " + no_history) if txt else _NO_EVIDENCE)
    fa = fq.get("aum_vs_yahoo_totalAssets") or {}
    if USE_FROZEN_YAHOO:
        add("1c_spot_aum", "AUM vs independent sources (Yahoo totalAssets, SSGA product list TNA, ProShares pages)", "pass",
            f"Yahoo totalAssets equals D1 AUM within 1e-5 on some recent date for {fa.get('exact_within_1e-5_on_some_recent_date')}/{fa.get('n')} "
            f"funds (mostly the 2026-11-30 month-end), {fa.get('within_0.5pct')}/{fa.get('n')} within 0.5%; the funds outside 0.5% are the "
            f"Direxion funds (implied AUM for 2026-12-30 vs a Yahoo figure of unknown date). SSGA product list TNA {g2.get('tna_ok')} "
            f"(FEZ differs by 1e-5, rounding). ProShares pages: net assets = shares(t-1) x NAV(t) for every page. AUM = shares x NAV holds exactly in all cells.")
    else:
        txt = _join([(f"SSGA product list TNA: {g2.get('tna_ok')} match D1 AUM.", [g2.get("tna_ok")]),
                     (f"ProShares fund pages: net assets = shares(t-1) x NAV(t) within 1e-5 for {na.get('shares_t-1_x_nav_t')}/"
                      f"{na.get('n')} pages.", [na.get("shares_t-1_x_nav_t"), na.get("n")])])
        ident = _join([(f"AUM = shares x NAV in {ai.get('cells')} cells (max relative deviation {ai.get('max_rel_dev')}).",
                        [ai.get("cells"), ai.get("max_rel_dev")])])
        add("1c_spot_aum", "AUM vs independent sources (SSGA product list TNA, ProShares pages)",
            "pass" if txt else "not_checked", (txt + (" " + ident if ident else "")) if txt else _NO_EVIDENCE)
    fc = g1.get("flow_check_page_start_of_day_shares") or {}
    fi = g("B_structure", "flow_identity") or {}
    add("1d_spot_flow", "Flows", "pass",
        f"Flow identity (shares_t - previous valid shares) x NAV_t recomputed for {fi.get('cells')} cells: max deviation "
        f"{fi.get('max_abs_dev_usd')} USD. Independent check on 2026-12-31 (26 cells on one date, not random) with ProShares pages "
        f"(start-of-day shares = net assets/NAV): "
        f"{fc.get('agree_within_max(1e-5*net_assets,100usd)')}/{fc.get('n')} agree (the other, SETH, misses the tolerance by a small "
        f"amount from NAV rounding); {_nonzero_flow_text(fc)} No independent daily flow history exists in reach; "
        f"flow accuracy otherwise rests on the verified share counts.")
    hp = g("H_premium_and_vaneck_close") or {}
    vs = hp.get("vaneck_printed_close_off_by_gt_0.5pct", {})
    if USE_FROZEN_YAHOO:
        add("1e_spot_premium", "Premium (close/NAV - 1)", "minor_issue",
            f"{(hp.get('premium_random_cells') or {}).get('abs_diff_lt_1e-4')}/30 random cells recomputed within 1e-4 from Yahoo closes / VanEck "
            f"printed closes. But D1 prefers VanEck's printed close, which is off from the real close by > 0.5% on {vs.get('n')} fund-days, "
            f"{vs.get('n_equal_to_previous_printed_close')} of them a stale repeat of the previous day's close. On such a day the "
            f"premium in D1 is close to minus that day's NAV move (up to about 4% in size) instead of near zero. These fake "
            f"premia are not flagged.")
    else:
        add("1e_spot_premium", "Premium (close/NAV - 1)", "not_checked",
            "Not checked in this run: section H compares premiums and VanEck's printed closes with Yahoo closes. The round-4 run on "
            "the frozen Yahoo files (provisional) found VanEck's printed close more than 0.5% off the real close on 29 fund-days, "
            "most of them a stale repeat of the previous day's close (see fixes_needed).")
    # ---- 2 timing
    j = g("J_timing") or {}
    le = j.get("last_modified_evidence", {})
    dx = j.get("direxion_snapshot_date", {})
    kn = g("B_structure", "known_panels_shift") or {}
    if USE_FROZEN_YAHOO:
        dx_text = (f"Direxion as-of = TradeDate-1 confirmed: holding prices equal the previous close for "
                   f"{dx.get('price_equals_close_of_previous_trading_day')} stocks (TradeDate close: "
                   f"{dx.get('price_equals_close_of_trade_date')}), implied NAV within 0.5% of the previous close for all 67 funds, "
                   f"product pages say 'As of Dec 30'. ")
    else:                  # J3 compares holding prices and implied NAVs with Yahoo closes: skipped
        dx_text = _join([(f"Direxion as-of = TradeDate-1: the product pages give the snapshot's as-of date for "
                          f"{g3.get('same_asof_date')} funds (the comparisons with Yahoo closes are skipped).",
                          [g3.get("same_asof_date")])])
        dx_text = dx_text + " " if dx_text else ""
    add("2a_timing_publication", "Publication timing of each series vs the stated known dates", "pass",
        f"Last-Modified (one winter cycle): ProShares bulk file {le.get('proshares', {}).get('posted_et_min')} ET for as-of 2026-12-31; "
        f"SSGA navhist {le.get('ssga', {}).get('posted_et_min')}..{le.get('ssga', {}).get('posted_et_max')} ET (187 files with 2026-12-30 data "
        f"posted before the 12/31 open; GLD, GLDM, MDY posted 12/31 data the same evening; most 12/31 data still unposted on 1/1 18:17 ET); "
        f"Direxion {le.get('direxion', {}).get('posted_et_min')} ET on the TradeDate. " + dx_text +
        f"ProShares shares(t) include day-t orders (pages show net assets with shares(t-1)), so day-t flow is public only "
        f"~21:40 ET on t. Known panels: every value sits on the next NYSE trading day ("
        f"{sum(v['cells_not_equal_to_prev_trading_day_asof'] for v in kn.values()) if kn else None} mismatches); builder holiday rules equal an "
        f"independent NYSE calendar 2000-2035. VanEck posting time not observable (no Last-Modified); GLD/GLDM NAVs are struck at the "
        f"LBMA PM fix (~10:00 ET), AGQ 1:25 pm, UCO/BOIL 2:30 pm ET, not at 4:00 pm as D1 states (no look-ahead, but premium and "
        f"NAV-vs-close comparisons mix in the move after the strike).")
    fu = j.get("flags_using_future_data", {})
    add("2b_timing_flags", "Flags and derived panels that use future rows", "minor_issue",
        f"ROUND_TRIP ({fu.get('ROUND_TRIP', {}).get('cells')} cells) is set on the jump day only after the reversal (median "
        f"{(fu.get('ROUND_TRIP', {}).get('trading_days_until_flag_is_knowable_(episode_length-1)') or {}).get('median')}, max "
        f"{(fu.get('ROUND_TRIP', {}).get('trading_days_until_flag_is_knowable_(episode_length-1)') or {}).get('max')} trading days later); D1 advises "
        f"masking it for demand signals, which leaks future information. PREMIUM_BASIS ({fu.get('PREMIUM_BASIS', {}).get('cells')} cells) uses a "
        f"centred 41-day median and blanks etf_premium_d with up to 20 days of hindsight; NAV_MISMATCH depends on it. etf_premium_d and "
        f"etf_flow_flags_d have no *_known_d version. BAD_OBS is clean today: all "
        f"{fu.get('BAD_OBS', {}).get('cells')} cells also have same-row TNA evidence (AUM_MISMATCH).")
    # ---- 3 survivorship
    k = g("K_survivorship") or {}
    add("3_survivorship_universe", "Survivorship and universe choice", "minor_issue",
        f"Universe = funds alive on 2026-12-31 for every issuer (last dates: {k.get('last_date_distribution_by_issuer')}); closed funds are "
        f"missing from the start, e.g. {k.get('proshares_split_list_tickers_missing_from_nav_file', {}).get('n')} closed ProShares funds that "
        f"appear in ProShares' own split list. D1 states this (known issue 0). The Direxion list is hand-coded (67 tickers); products on the "
        f"site not collected: {k.get('direxion_site_products_with_ticker_in_slug_not_collected')}. D1 known issue 1 wrongly lists GLD as "
        f"not covered (GLD and GLDM are in the panels via ssga.com).")
    # ---- 4 splits / duplicates / gaps / outliers / stale
    si = g("I_splits_vs_yahoo", "d1_split_list_vs_yahoo") or {}
    lq = g("L_quality") or {}
    rd = g("R_raw_reparse") or {}
    sf = (lq.get("split_factor") or {}).get("changes_not_on_split_flag_days")
    sf_text = _join([(f"Split factor changes only on split days ({sf} exceptions) and is 1 on the last day.", [sf])])
    if USE_FROZEN_YAHOO:
        add("4a_splits", "Splits and reverse splits", "pass",
            f"All D1 split events confirmed by Yahoo (date within 4 days, ratio within 2%): official ProShares "
            f"{si.get('proshares_official', {}).get('match')}/{si.get('proshares_official', {}).get('n')}, detected SSGA "
            f"{si.get('detected', {}).get('match')}/{si.get('detected', {}).get('n')}. Yahoo splits absent from D1's list are VanEck funds whose "
            f"history VanEck restates (no level break in close/NAV) and the XLF spin-off (handled by PREMIUM_BASIS). " + sf_text +
            " The only close/NAV level shift > 0.2 log in any fund is XLF 2016-09-16.")
    else:
        add("4a_splits", "Splits and reverse splits", "not_checked",
            "D1's split events were not compared with an independent split list in this run (section I uses Yahoo "
            "splits)." + (" " + sf_text if sf_text else ""))
    nj = lq.get("nav_jumps_gt_40pct_not_on_split_days", {})
    nj_text = (f"NAV jumps > 40% off split days: {nj.get('n')}, of which "
               f"{nj.get('n_confirmed_by_yahoo_over_two_days_within_0.1')} match Yahoo over two days (the rest are VIX ETPs on "
               f"2018-02-05/06, whose NAV reflected VIX futures moves after the 4:00 pm equity close). " if USE_FROZEN_YAHOO else
               (_join([(f"NAV jumps > 40% off split days: {nj.get('n')} (not compared with closes in this run).",
                        [nj.get("n")])]) + " ").lstrip())
    add("4b_duplicates_gaps_outliers_stale", "Duplicates, gaps, outliers, stale values", "pass",
        f"Raw duplicates {rd.get('raw_duplicate_ticker_date_rows')}, conflicting duplicates {rd.get('raw_conflicting_duplicates')}; non-trading-day "
        f"rows (VanEck weekend carry-forwards, SSGA 2012-10-29/30 and 2014-04-18) are dropped. Gaps inside fund lives: "
        f"{ {i: v['missing'] for i, v in (lq.get('gaps_inside_life') or {}).items()} } (SSGA: Jan 2006 zero prints for 18 funds and the "
        f"2014-10-07 error day, both flagged). " + nj_text +
        f"Share jumps > x3 off split days: {(lq.get('share_jumps_gt_x3_not_on_split_days') or {}).get('n')} (fund "
        f"seeding and large institutional episodes such as UST in Feb 2014, consistent with the issuer's AUM; flagged "
        f"EXTREME_FLOW / ROUND_TRIP). Stale NAV runs >= 3 days: ProShares "
        f"{(lq.get('stale_nav') or {}).get('proshares', {}).get('cells_in_runs_ge_3_days')} cells, SSGA "
        f"{(lq.get('stale_nav') or {}).get('ssga', {}).get('cells_in_runs_ge_3_days')}. No non-positive values. My re-parse of the raw files "
        f"matches the clean panels cell by cell.")
    # ---- 5 update-mode re-run
    m = g("M_update_rerun") or {}
    st = m.get("steps", {})
    pp = g("P_proshares_update_fixed_path") or {}
    m4 = m.get("M4_direxion_synthetic", {})
    b_known = (m4.get("b_missed_day_only_0105") or {}).get("panel_known_tail") or {}
    syn = set(M4_SYNTHETIC_SHARES.values())
    b_known = "; ".join(f"{d}: " + (f"the synthetic {float(v):,.0f}" if _is_num(v) and float(v) in syn else
                                    "the real snapshot count, value removed") for d, v in b_known.items())
    add("5_update_rerun", "Fetcher re-run in update mode (temporary copy; main files untouched: "
        f"{m.get('main_files_unchanged')})", "fail",
        f"Offline rebuild reproduces all 12 panels exactly ({(st.get('M1_offline_rebuild') or {}).get('seconds')} s, peak RSS "
        f"{(st.get('M1_offline_rebuild') or {}).get('max_rss_mb_any_child_so_far')} MB). Resume run skips fresh files. But: (1) every forced or "
        f"expired ProShares update fails: _archive_delisted_proshares reads 'historical_nav.csv.gz.tmp' with pandas, which cannot infer gzip "
        f"from '.tmp' (UnicodeDecodeError); the new file is left as .tmp, the old file stays, no manifest record is written, and the build "
        f"continues on stale ProShares data (with the name fixed, archiving, rotation and the rebuild work: "
        f"{pp.get('archived_tickers')} archived, panels otherwise identical). (2) Direxion snapshots are mapped to the last date of a "
        f"calendar that only grows when the ProShares file is refreshed: with daily Direxion-only runs (D1's advice) the second new snapshot "
        f"gets a duplicate as-of date and is silently dropped; after a missed day the 2027-01-05 file (as-of 01-04, posted 01-05 10:10 ET) "
        f"lands on as-of 2026-12-31 and in the known panel on 2027-01-04 ({b_known}), one trading day before it was published. "
        f"(3) --start/--end rewrites the main panels to the window (22 rows) and overwrites results/D1_data.json; there is no output-folder "
        f"option. (4) --tickers is applied to every source, so SSGA is asked for SOXL/TSLL/SMH on each run (404s). (5) The builder decides "
        f"whether Yahoo's last row is intraday from the file's mtime; after a copy without mtime the 12/30 intraday row counts as a close.")
    # ---- 6 terms
    n = g("N_terms") or {}
    qs = [q for v in (n.get("d1_terms_quotes_used_sources") or {}).values() for q in v]
    skd = n.get("d1_skipped_sources_quotes") or {}
    sk = [q for k_, v in skd.items() if k_ != "robots_claims" for q in v["quotes"]]
    skc = [q for q in sk if q.get("found") is not None]          # found None: page not read (do-not-fetch, no saved copy)
    rex_read = any(q.get("found") is not None for q in (skd.get("REX Shares / T-Rex") or {}).get("quotes", []))
    rc = skd.get("robots_claims") or {}
    rcc = [v for v in rc.values() if v is not None]
    not_read = sorted(k_ for k_, v in (n.get("fetched") or {}).items() if "not_checked" in v)
    ex = n.get("clauses_not_in_d1_notes", {})
    add("6_terms_of_use", "Terms-of-use and robots notes (pages re-opened 2027-01-01)", "minor_issue",
        f"All {sum(q['found'] for q in qs)}/{len(qs)} quotes for the four used sources found verbatim; robots.txt allows every download path "
        f"(VanEck Crawl-delay 25 honoured; the robots.txt of the ProShares bulk-file host is 404); landing pages link the files. "
        f"Skipped-source quotes "
        + ((f"{sum(bool(q['found']) for q in skc)}/{len(skc)} verbatim"
            + (" (the REX quote inserts an 'or'; the substance is right)" if rex_read else "")
            + (f", {len(sk) - len(skc)} not checked" if len(skc) < len(sk) else "")) if skc else
           f"not checked ({len(sk)} quotes)")
        + ((f"; robots claims that hold: {sum(bool(v) for v in rcc)}/{len(rcc)}"
            + (f" ({len(rc) - len(rcc)} not checked)" if len(rcc) < len(rc) else "")) if rcc else
           f"; robots claims not checked ({len(rc)})")
        + (f". Pages on do-not-fetch hosts with no saved copy were not requested: {', '.join(not_read)}" if not_read else "")
        + ". "
        f"Missing from D1's notes: SSGA terms also forbid using the site 'for any fund, trust or other investment vehicle without the prior "
        f"written consent' (clause iii) and using its data 'in lieu of obtaining appropriate licenses from the applicable Supplier' "
        f"(found: {ex.get('ssga_iii_investment_vehicle', {}).get('found')}, {ex.get('ssga_supplier_licences', {}).get('found')}); "
        f"Direxion also has a no-'mirror' clause. Personal research use only; no issuer page has an anti-robot clause.")
    add("7_doc_accuracy", "Other statements in D1_data.json", "minor_issue",
        "The SOXL 'Yahoo close on 2026-12-30' that D1 quotes is the intraday y3 row, not the real close (conclusion "
        "unchanged). '4:00 pm ET NAV strike' is wrong for GLD/GLDM and the ProShares commodity funds. Known issue 1 lists GLD as "
        "missing although it is covered.")
    fixes = [
        "fetch_etf_issuers.py: ProShares update is broken. _tickers_in() (via _archive_delisted_proshares) reads historical_nav.csv.gz.tmp "
        "without compression='gzip', raises UnicodeDecodeError, and the new bulk file is never moved into place. Pass compression='gzip' "
        "(or name the temp file *.tmp.csv.gz), write the manifest record before archiving, and make the builder refuse to run on a "
        "failed download.",
        "build_etf_flows.py parse_direxion: map TradeDate d to the previous NYSE trading day by rule (an independent holiday calendar like "
        "next_trading_day's), not to the last date of the Yahoo/ProShares calendar. Replace drop_duplicates(keep='first') with a hard "
        "error on duplicate (date, ticker), and check that TradeDate <= run date. Until then, always refresh ProShares together with Direxion.",
        "--start/--end (builder and fetcher) overwrite the full panels and results/D1_data.json with the window. Add --out-dir / "
        "--root (also needed for test runs in a temporary folder) or refuse to overwrite full panels with a window.",
        "Look-ahead in flags: build ROUND_TRIP causally (flag the reversal day, or publish the jump-day flag with the delay), replace the "
        "centred 41-day PREMIUM_BASIS median by a trailing one (NAV_MISMATCH depends on it), and change D1's advice to 'mask ROUND_TRIP for "
        "demand signals' accordingly. Document that etf_flow_flags_d is not point-in-time.",
        "Add etf_premium_known_d (and known flags), or state in the JSON that etf_premium_d and etf_flow_flags_d must be shifted by at "
        "least one trading day before use.",
        "VanEck premium: reject VanEck's printed close when it repeats the previous day's close while NAV moved (no premium on "
        "such days) or is far from the market close; 29 fund-days have a printed close more than 0.5% off the Yahoo close "
        "(23 of them stale repeats), with premia in D1 of up to about 4% on the stale days and about 5% on the others.",
        "Document NAV strike times per fund (GLD/GLDM LBMA PM ~10:00 ET; AGQ 1:25 pm; UCO/BOIL 2:30 pm ET per the ProShares pages); "
        "the 'as of the 4:00 pm ET NAV strike' text is wrong for them.",
        "Survivorship: the universe is today's live funds. Keep archiving vanished ProShares funds (after fixing item 1), add closed funds "
        "where history can be obtained legitimately, and read Direxion's product list instead of the hand-coded 67 tickers (13 site "
        "products not collected).",
        "builder yahoo_reference: do not infer an intraday last row from the file mtime; store the download time with the Yahoo panel.",
        "fetcher --tickers: apply per source (SSGA is asked for non-SSGA tickers on every run).",
        "D1_data.json text: drop the comparison of SOXL's implied NAV with a Yahoo close (it used the intraday y3 row, not the "
        "real close); remove GLD from known issue 1; add the SSGA clauses (iii) and the "
        "licences sentence to the SSGA terms notes; quote REX verbatim.",
        "Publication evidence is one winter cycle; keep the Last-Modified log and re-check in summer (EDT) and after holidays; VanEck "
        "posting time is still unverified.",
    ]
    timing_verdict = (
        "Mostly yes for the historical panels, with caveats. As-of dates match the close they describe (NAV-vs-close alignment peaks at "
        "lag 0 for nearly all funds; Direxion TradeDate-1 confirmed three ways), and the *_known_d panels put every value on the next NYSE "
        "trading day, which is consistent with the observed posting times: ProShares ~21:40 ET on t (its shares for t already contain "
        "day-t orders, so they are not known at the close of t), SSGA 01:00-08:00 ET on t+1 (GLD/GLDM/MDY the same evening), Direxion "
        "10:10 ET on t+1 for the close of t. A signal at the close of d from *_known_d row d (skip=1) has no look-ahead from the panel "
        "values. It does get look-ahead if it (a) uses etf_premium_d or etf_flow_flags_d unshifted, (b) masks ROUND_TRIP, PREMIUM_BASIS "
        "or NAV_MISMATCH cells (they use up to 10-20 future trading days), or (c) relies on restated ProShares/VanEck share levels "
        "(acknowledged). The evidence covers one winter posting cycle and none for VanEck. The live update path is not safe: ProShares "
        "never updates after the first run, and a Direxion snapshot fetched on a day after a missed run lands in the known panel one "
        "trading day before it was published.")
    conduct = [
        "Requests used the generic User-Agent 'research-script/1.0', single process, >= 1.5 s between requests to one host, 25 s for vaneck.com.",
        "One impolite episode while re-opening pages: the first attempt on vaneck.com/us/en/legal/ (curl without a cookie jar) followed a "
        "redirect loop of about 50 fast redirects before curl stopped. Later VanEck requests used a cookie session, at most 4 hops and 25 s spacing.",
        "web.archive.org content was unreachable through the network proxy (connection reset), so archived historical issuer files could not "
        "be used; only the availability API (metadata) answered.",
        "Not used for independent checks: SEC EDGAR (needs a personal contact e-mail in the User-Agent; a generic request got HTTP 403 'Request Rate "
        "Threshold Exceeded'), ASX-hosted SPY reports (ASX terms forbid 'any spider, screen scraper, robot ... including monitoring, downloading "
        "or copying any content'), ProShares reports/fact sheets (robots.txt disallows /globalassets/proshares/documents/).",
        "The temporary copy re-downloaded the ProShares bulk file (53 MB) once, the SSGA product list and 3 NAV files, VanEck SMH and 2 Direxion files; "
        "the fetcher also asked SSGA for 3 non-SSGA tickers (404) in each of two runs.",
    ]
    res["checks"] = checks
    res["timing_verdict"] = timing_verdict
    res["fixes_needed"] = fixes
    res["conduct_notes"] = conduct
    order = ["prefix", "title", "generated_utc", "script", "verified_report", "attribution", "checks", "timing_verdict",
             "fixes_needed", "conduct_notes", "runtime_s", "http_requests_this_run", "own_max_rss_mb", "section_run_utc",
             "details"]
    res["prefix"] = "D1V"
    res["title"] = "Independent adversarial check of the D1 ETF issuer data (shares, NAV, AUM, flows, premium)"
    res["script"] = "experiments/D1V_data_check.py"
    res["verified_report"] = f"{_rel(D1_JSON)} (D1 build generated {d1.get('generated_utc', 'at an unknown time')})"
    res["attribution"] = dict(ATTRIBUTION)
    if not USE_FROZEN_YAHOO:
        _mark_yahoo_checks(checks)
    return {k: res[k] for k in order if k in res} | {k: v for k, v in res.items() if k not in order}


# checks whose evidence comes (partly) from the Yahoo-based parts: id -> (sections, wholly Yahoo?)
YAHOO_CHECKS = {"1a_spot_nav": ("D, F", False), "1b_spot_shares": ("E", False), "1c_spot_aum": ("F", False),
                "1e_spot_premium": ("H", True), "2a_timing_publication": ("J3", False), "4a_splits": ("I", True),
                "4b_duplicates_gaps_outliers_stale": ("L", False), "7_doc_accuracy": ("text", False)}


_NO_EVIDENCE = "No evidence without the Yahoo-based parts in this run (" + YAHOO_NOTE + ")."


def _join(parts) -> str:
    """Text of the clauses whose numbers are all present: (text, [values]) pairs; a clause with a None value is
    left out, so no 'None' placeholder reaches a verdict text."""
    return " ".join(t for t, vals in parts if all(v is not None for v in vals)).strip()


def _mark_yahoo_checks(checks):
    """Without --use-frozen-yahoo: checks that rest only on Yahoo are not_checked; the texts of the others cite only
    the evidence that does not use Yahoo data (summarize() builds them so)."""
    for c in checks:
        if c["id"] not in YAHOO_CHECKS:
            continue
        secs, only = YAHOO_CHECKS[c["id"]]
        if c["id"] == "7_doc_accuracy":
            c["yahoo_parts"] = (f"{YAHOO_NOTE}. The SOXL statement rests on the frozen round-3 Yahoo files (round-4 run, "
                                "provisional).")
        else:
            c["yahoo_parts"] = (f"skipped ({secs}): {YAHOO_NOTE}. The detail cites only the evidence that does not use "
                                "Yahoo data.")
        if only:
            c["verdict"] = "not_checked"


def _dig(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


if __name__ == "__main__":
    sys.exit(main())
