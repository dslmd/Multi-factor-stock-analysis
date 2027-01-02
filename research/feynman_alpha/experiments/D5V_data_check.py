#!/usr/bin/env python3
"""D5V -- adversarial verification of the D5 Dukascopy deliverable (src/fetch_dukascopy.py, results/D5_data.json).

D5 downloaded no price data (terms of use), so there is no price series to spot-check. This script checks what D5
does deliver: the terms-of-use notes, the facts it states (instrument codes / history starts, file format, legacy cache
counts, round-3 numbers, NYSE calendar), the builder's timestamp handling (UTC -> New York, DST, RTH, early closes,
ET-year boundary, 5-minute labels, 16:00 snapshot), that download / update stay disabled (with a FAKE in-process
network: no request leaves the machine) and the legacy-cache inventory. Checks that used the frozen Yahoo panels
(K3, D1, D2) are skipped: Yahoo data are frozen and not used for new analysis (data-terms audit, 2027-01-02).

Usage
  python3 experiments/D5V_data_check.py --net-dir DIR [--refetch] [--xc-python PY] [--tmp-dir DIR] [--out FILE]
    --net-dir    folder with the re-opened pages (written by --refetch; read otherwise)
    --refetch    re-open the pages first: Dukascopy robots.txt, llms.txt, Terms of Use and the wiki data-export page
                 one at a time >= 16 s apart (llms.txt asks for >= 10 s), plus GitHub raw / npm registry / Tickstory
                 forum pages; generic User-Agent, no personal data. Never requests price data. Every URL (and every
                 redirect) passes data_terms.check_fetch_allowed() and the URL it returns is the one sent
                 (data_terms.get_checked()); hosts on the do-not-fetch list, such as
                 datafeed.dukascopy.com, are not contacted and are logged as 'skipped: do-not-fetch host'.
    --xc-python  a python that has exchange_calendars (independent NYSE calendar); default: this python
    --out        output JSON; default data/private_results/D5V_data_check.json. The public results/ copy is a
                 hand-redacted snapshot: the script refuses to write anywhere under results/ or report/.
Single process, BLAS threads 1, peak memory well under 1 GB.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import html  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import lzma  # noqa: E402
import re  # noqa: E402
import resource  # noqa: E402
import shutil  # noqa: E402
import struct  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tarfile  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from html.parser import HTMLParser  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True          # leave no __pycache__ file next to the project's src/ scripts
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
import data_terms  # noqa: E402
from data_terms import DataTermsBlocked, check_fetch_allowed  # noqa: E402

OUT_NAME = "D5V_data_check.json"
PUBLIC_DIRS = (ROOT / "results", ROOT / "report")      # hand-redacted public snapshots: never written by this script
YAHOO_NOTE = "Yahoo data are frozen and not used for new analysis"
D5_JSON = ROOT / "results" / "D5_data.json"
D5_SRC = ROOT / "src" / "fetch_dukascopy.py"
TOU_DIR = ROOT / "data" / "raw" / "dukascopy" / "tou"
UA = "research-script/1.0"
ET = "America/New_York"
DEAD_PROXY = "http://127.0.0.1:9"      # used for every offline test: any accidental request fails locally

PAGES_DUKASCOPY = [
    ("robots_www", "https://www.dukascopy.com/robots.txt"),
    ("llms", "https://www.dukascopy.com/llms.txt"),
    ("terms", "https://www.dukascopy.com/swiss/english/legal-pages/terms-of-use/"),
    ("robots_datafeed", "https://datafeed.dukascopy.com/robots.txt"),
    ("wiki_data_export", "https://www.dukascopy.com/wiki/en/development/data-export/"),
]
PAGES_THIRD = [
    ("dn_readme", "https://raw.githubusercontent.com/Leo4815162342/dukascopy-node/master/README.md"),
    ("dn_license", "https://raw.githubusercontent.com/Leo4815162342/dukascopy-node/master/LICENSE"),
    ("dn_meta", "https://raw.githubusercontent.com/Leo4815162342/dukascopy-node/master/src/utils/instrument-meta-data/"
                "generated/instrument-meta-data.json"),
    ("dn_npm_1_40_0", "https://registry.npmjs.org/dukascopy-node/-/dukascopy-node-1.40.0.tgz"),
    ("dn_npm_1_51_1", "https://registry.npmjs.org/dukascopy-node/-/dukascopy-node-1.51.1.tgz"),
    ("tickstory", "https://support.tickstory.com/viewtopic.php?p=8373"),
]

CHECKS: list = []


def check(cid: str, what: str, verdict: str, detail: str):
    assert verdict in ("pass", "minor_issue", "fail", "not_checked")
    CHECKS.append({"id": cid, "what": what, "verdict": verdict, "detail": detail})
    print(f"[{verdict:11s}] {cid} {what}\n              {detail[:600]}", flush=True)


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self.skip = [], 0

    def handle_starttag(self, tag, a):
        if tag in ("script", "style", "noscript", "svg"):
            self.skip += 1
        if tag in ("p", "li", "br", "div", "tr", "h1", "h2", "h3", "h4", "pre", "blockquote"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "svg"):
            self.skip = max(0, self.skip - 1)

    def handle_data(self, d):
        if not self.skip:
            self.parts.append(d)


def html_text(raw: str) -> str:
    t = _Text()
    t.feed(raw)
    return html.unescape("".join(t.parts))


# ============================================================================ network (only with --refetch)
SKIPPED_DNF = "skipped: do-not-fetch host"


def _get_checked(s, url: str, max_hops: int = 5):
    """GET through data_terms.get_checked(): redirects are followed by hand, every hop passes check_fetch_allowed()
    (DataTermsBlocked for a do-not-fetch or unsafe URL) and the URL it returns is the one sent."""
    return data_terms.get_checked(s, url, max_hops=max_hops, timeout=60)


def refetch(net_dir: Path):
    import requests
    net_dir.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.headers["User-Agent"] = UA
    log = []
    for group, gap in ((PAGES_DUKASCOPY, 16.0), (PAGES_THIRD, 3.0)):
        sent = 0
        for key, url in group:
            rec = {"utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "key": key, "url": url}
            try:
                check_fetch_allowed(url)
            except DataTermsBlocked:
                rec["skipped"] = SKIPPED_DNF             # no request is sent to this host
                log.append(rec)
                print(json.dumps(rec), flush=True)
                continue
            if sent:
                time.sleep(gap)
            sent += 1
            try:
                r = _get_checked(s, url)
                (net_dir / key).write_bytes(r.content)
                rec.update(status=r.status_code, final_url=r.url, bytes=len(r.content),
                           sha256=hashlib.sha256(r.content).hexdigest())
                if r.status_code in (429, 503):
                    time.sleep(min(120, float(r.headers.get("Retry-After", "30") or 30)))
            except DataTermsBlocked:
                rec["skipped"] = SKIPPED_DNF + " (redirect target)"
            except Exception as e:  # noqa: BLE001
                rec["error"] = repr(e)[:200]
            log.append(rec)
            print(json.dumps(rec), flush=True)
    (net_dir / "_fetch_log.json").write_text(json.dumps(log, indent=1))


def net_file(net_dir: Path, key: str) -> Path | None:
    p = net_dir / key
    return p if p.exists() else None


def fetch_log(net_dir: Path) -> dict:
    p = net_dir / "_fetch_log.json"
    return {r["key"]: r for r in json.loads(p.read_text())} if p.exists() else {}


# ============================================================================ D5 module
def load_d5():
    sys.dont_write_bytecode = True          # do not leave a __pycache__ file next to D5's script
    spec = importlib.util.spec_from_file_location("fetch_dukascopy_d5", D5_SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ============================================================================ 1. terms of use
def terms_checks(fd, d5: dict, net_dir: Path, flog: dict):
    arch_txt = norm_ws((TOU_DIR / "terms_of_use_extracted_2027-01-01.txt").read_text())
    arch_robots = (TOU_DIR / "robots_www.dukascopy.com_2027-01-01.txt").read_bytes()
    arch_llms = (TOU_DIR / "llms_www.dukascopy.com_2027-01-01.txt").read_bytes()
    out = {}
    p = net_file(net_dir, "terms")
    if p is None:
        check("T1", "Terms of Use quotes verbatim on the live page", "not_checked", "no re-opened copy (run --refetch)")
        live = None
    else:
        live = norm_ws(html_text(p.read_text("utf-8", "replace")))

        def body(x):
            # legal text between the first heading and the Belgian-residents note; whitespace removed because two HTML
            # text extractors differ at tag boundaries ('www.dukascopy.com .' vs 'www.dukascopy.com.')
            return re.sub(r"\s+", "", x[x.find("PLEASE READ ALL OF THE FOLLOWING"):x.find("intended for Belgian residents")])
        same = body(live) == body(arch_txt) and len(body(live)) > 15000
        miss_live = [k for k, q in fd.TERMS_QUOTES.items() if norm_ws(q) not in live]
        miss_arch = [k for k, q in fd.TERMS_QUOTES.items() if norm_ws(q) not in arch_txt]
        miss_json = [k for k, q in d5["terms_of_use"]["quotes"].items() if norm_ws(q) not in live]
        out.update(terms_body_identical_to_D5_archive=same, quotes_missing_live=miss_live,
                   quotes_missing_archive=miss_arch, json_quotes_missing_live=miss_json,
                   live_sha256=hashlib.sha256(p.read_bytes()).hexdigest(), live_status=flog.get("terms", {}).get("status"))
        ok = same and not miss_live and not miss_arch and not miss_json
        check("T1", "Terms of Use: all 6 D5 quotes verbatim on the re-opened page; page body unchanged vs D5 archive",
              "pass" if ok else "fail",
              f"re-opened {fd.TERMS_URL} (HTTP {out['live_status']}); body identical to D5's extracted copy: {same}; "
              f"quotes missing live: {miss_live}; missing in archive: {miss_arch}")
        extra = {
            "not_public": "You may neither obtain nor attempt to obtain through any means any materials or information on "
                          "the WEBSITE that have not been intentionally made publicly available either by public display "
                          "on the WEBSITE or through accessibility by a visible link on the WEBSITE.",
            "personal_download": "except that you may download material from the WEBSITE and/or make one print copy for "
                                 "your own personal, non-commercial use, provided that you retain all copyright and other "
                                 "proprietary notices.",
            "website_definition": 'DUKASCOPY\'s website (the "WEBSITE")',
        }
        out["extra_clauses_present"] = {k: (norm_ws(v) in live) for k, v in extra.items()}
        out["mentions_datafeed_or_jforex"] = {k: (k.lower() in live.lower()) for k in ("datafeed", "JForex", "historical")}
        recorded = json.dumps(d5).lower()
        check("T2", "Terms of Use: relevant clauses D5 did not quote; scope of 'WEBSITE'",
              "minor_issue",
              "Also in the Terms (verbatim, live): 'You may neither obtain nor attempt to obtain through any means any "
              "materials or information on the WEBSITE that have not been intentionally made publicly available either by "
              "public display on the WEBSITE or through accessibility by a visible link on the WEBSITE.' (directly relevant "
              "to an undocumented datafeed URL pattern; not quoted by D5: "
              f"{'intentionally made publicly available' not in recorded}). The Terms define WEBSITE only as 'DUKASCOPY's website' and "
              "never mention the datafeed, JForex or historical data, so applying them to datafeed.dukascopy.com is an "
              "interpretation (reasonable, conservative), not the plain text. D5's note that the 'forge headers' clause "
              "concerns the round-3 'Mozilla/5.0' user agent is also an interpretation: the sentence is about disguising "
              "'the origin of any other content'.")
    # robots / llms
    for key, arch, name in (("robots_www", arch_robots, "robots.txt"), ("llms", arch_llms, "llms.txt")):
        p = net_file(net_dir, key)
        if p is None:
            check("T3" if key == "robots_www" else "T4", f"{name} unchanged", "not_checked", "no re-opened copy")
            continue
        same = p.read_bytes() == arch
        out[f"{key}_identical"] = same
        if key == "robots_www":
            txt = p.read_text()
            star = re.search(r"User-agent: \*\s*\nDisallow:\s*\n", txt) is not None
            cd = "Crawl-delay: 10" in txt
            check("T3", "www.dukascopy.com/robots.txt: 'User-agent: *' with empty Disallow; two named AI crawlers get "
                        "Crawl-delay 10",
                  "pass" if (same and star and cd) else "fail",
                  f"byte-identical to D5 archive: {same}; empty Disallow for *: {star}; Crawl-delay 10: {cd}")
        else:
            txt = norm_ws(p.read_text())
            miss = [q for q in fd.LLMS_QUOTES if norm_ws(q) not in txt]
            realname = "Use your real name in User-Agent." in txt
            noted = "real name" in json.dumps(d5).lower()
            req = d5.get("requests_made_to_dukascopy", {})
            cc = _client_counts(req.get("itemised", []))
            n_req = sum(cc.values())
            check("T4", "llms.txt quotes verbatim; completeness",
                  "minor_issue" if (same and not miss and realname and not noted) else ("pass" if same and not miss else "fail"),
                  f"byte-identical to D5 archive: {same}; D5 quotes missing: {miss}. Not recorded by D5: llms.txt also says "
                  "'Use your real name in User-Agent. We can only make room for a crawler we recognise.' Of D5's "
                  f"{n_req} page and feed requests (requests_made_to_dukascopy), {cc.get('curl', 0)} were sent with curl "
                  "and the generic 'research-script/1.0' (required by this project's rules), and "
                  f"{cc.get('page-fetch tool', 0)} through a page-fetch tool that sets its own user agent, so the note "
                  "should record this conflict. llms.txt covers page reading only and is not a data licence (D5 says "
                  "so).")
    rd = flog.get("robots_datafeed", {})
    st = rd.get("status")
    if rd.get("skipped"):
        check("T5", "datafeed.dukascopy.com/robots.txt does not exist", "not_checked",
              f"{rd['skipped']}: datafeed.dukascopy.com is on data_terms.DO_NOT_FETCH, so it was not re-opened")
    else:
        check("T5", "datafeed.dukascopy.com/robots.txt does not exist",
              "pass" if st == 404 else ("not_checked" if st is None else "fail"), f"re-opened: HTTP {st}")
    # official S3 bulk route on Dukascopy's wiki
    p = net_file(net_dir, "wiki_data_export")
    if p is None:
        check("T6", "Dukascopy publishes no route for automated bulk download", "not_checked", "no re-opened copy")
    else:
        txt = norm_ws(html_text(p.read_text("utf-8", "replace")))
        qs = ["This guide enables you to access Historical Price Data files from the cfg-public-proper-wallaby S3 bucket "
              "(eu-west-1) configured with Requester Pays policy, ensuring optimal download performance and system stability.",
              "Dukascopy's .bi5 files are LZMA-compressed binary tick files. With the current bucket structure, each file "
              "represents one full day of tick data per instrument.",
              "Before downloading, list all currency pairs (instruments) available in the bucket."]
        found = {q[:60]: (q in txt) for q in qs}
        art = txt[max(0, txt.find("This guide enables you")):].lower()
        lic = [k for k in ("licen", "terms of use", "personal", "commercial") if k in art]
        mentioned = ("wallaby" in json.dumps(d5)) or ("requester" in json.dumps(d5).lower())
        out["wiki_data_export"] = {"final_url": fetch_log(net_dir).get("wiki_data_export", {}).get("final_url"),
                                   "quotes_found": found, "licence_words_in_article": lic}
        check("T6", "D5: 'Searched for any Dukascopy permission for automated datafeed use: none found'",
              "fail" if all(found.values()) and not mentioned else "pass",
              "Dukascopy's own wiki (https://www.dukascopy.com/wiki/en/development/data-export/ -> wiki.dukascopy.com, "
              "page 'Historical Price Data') documents an official AUTOMATED bulk route: 'This guide enables you to access "
              "Historical Price Data files from the cfg-public-proper-wallaby S3 bucket (eu-west-1) configured with "
              "Requester Pays policy, ensuring optimal download performance and system stability.' It gives aws-cli/boto3 "
              "scripts with 20 parallel connections, daily tick files SYMBOL/YEAR/MONTH(00-11)/DD_ticks.bi5, ~400 GB / ~20 M "
              "files, about $16 for everything (~$0.06 for EURUSD). The current dukascopy-node release (1.51.1, the "
              "library whose metadata D5 used) points there in its rate-limit message ('For bulk exports, see "
              "https://www.dukascopy.com/wiki/en/development/data-export/'). D5 does not mention it. It "
              "needs the user's AWS credentials and pays per request (user decision); the page states no licence terms "
              f"(licence words in the article: {lic or 'none'}); the listed examples are FX pairs, so coverage of the "
              "index/stock CFDs must be listed first (one LIST call). It is ticks, not minute candles: the builder would need "
              "a tick->1-minute step.")
    # Tickstory claim
    p = net_file(net_dir, "tickstory")
    if p is None:
        check("T7", "Tickstory forum claim", "not_checked", "no re-opened copy")
    else:
        txt = norm_ws(html_text(p.read_text("utf-8", "replace")))
        q_user = 'when installing,"This software is intended for PERSONAL USE only" is displayed'
        q_mod = ("Please note, however, that you are also bound by Dukascopy's license terms so please ensure that you are "
                 "adhering to any additional restrictions they have with use of their data")
        a, b = q_user in txt, q_mod in txt
        about_jforex = "jforex" in txt.lower()
        check("T7", "D5: Tickstory forum 'reports the JForex download prompt reads PERSONAL USE'",
              "minor_issue" if (a and b) else "fail",
              f"Thread found. The 'PERSONAL USE' message is shown when installing TICKSTORY (user: 'I bought tick story "
              f"professional version ... when installing,\"This software is intended for PERSONAL USE only\" is displayed' "
              f"[{a}]), not by JForex (JForex mentioned in thread: {about_jforex}); Tickstory replied it would update its EULA "
              f"to allow commercial use of its app. The part D5 relies on is accurate: '{q_mod}' [{b}]. Fix the wording.")
    # Option B (manual export -> parquet build) vs the database clause D5 itself quotes
    optb = [x for x in d5.get("how_to_enable", []) if x.startswith("Option B")]
    optb_txt = optb[0] if optb else ""
    db_quoted = any("construct a database" in q for q in d5["terms_of_use"]["quotes"].values())
    check("T9", "D5 'Option B (manual, personal use)': export CSVs with Dukascopy's tools, then build parquet panels",
          "minor_issue" if (db_quoted and "database" not in optb_txt.lower()) else "pass",
          f"D5 quotes the Terms forbidding use of the information 'to construct a database of any kind' ({db_quoted}) "
          "and licensing downloads only for 'personal, non-commercial use', yet presents Option B (manual exports turned "
          "into data/clean parquet panels for a research project) without noting that it may run into the same "
          f"clauses (Option B mentions 'database': {'database' in optb_txt.lower()}). Manual export changes the "
          "automated-access question, not the database / non-commercial question; say so and leave it to the user.")
    # dukascopy-node README / LICENSE
    pr, pl = net_file(net_dir, "dn_readme"), net_file(net_dir, "dn_license")
    if pr and pl:
        r_ok = "is not affiliated, endorsed, or vetted by Dukascopy Bank SA." in pr.read_text()
        l_txt = pl.read_text()
        l_ok = "Commercial Use Revenue Share License" in l_txt and "30% of revenue" in l_txt
        check("T8", "dukascopy-node README disclaimer quote and revenue-share licence",
              "pass" if (r_ok and l_ok) else "fail",
              f"README sentence present: {r_ok}; LICENSE is the 'Commercial Use Revenue Share License' (30% of revenue "
              f"attributable to commercial use; applies to v1.52.0+, earlier releases MIT): {l_ok}.")
    return out


# ============================================================================ 2. instrument facts and file format
def instrument_checks(fd, net_dir: Path):
    out = {}
    p = net_file(net_dir, "dn_meta")
    if p is None:
        check("F1", "instrument codes / history starts vs dukascopy-node metadata", "not_checked", "no copy")
        return out
    meta = json.loads(p.read_text())
    rows, bad = [], []
    for code, m in fd.INSTRUMENTS.items():
        e = meta.get(code.lower())
        if e is None:
            bad.append(f"{code}: not in metadata")
            continue

        def day(x):
            return None if (x is None or x.startswith("2000-01-01")) else x[:10]
        got = {"name": e["name"], "minute": day(e.get("startDayForMinuteCandles")),
               "tick": day(e.get("startHourForTicks"))}
        exp = {"name": m["name"], "minute": m["minute_start"], "tick": m["tick_start"]}
        rows.append({"code": code, "d5": exp, "metadata": got})
        for k in exp:
            if exp[k] != got[k]:
                bad.append(f"{code}.{k}: D5 {exp[k]} vs metadata {got[k]}")
    out["instrument_rows"] = rows
    n_vals = 3 * len(rows)
    check("F1", f"instrument codes, names, minute/tick history starts vs dukascopy-node master metadata ({n_vals} values)",
          "pass" if not bad else "fail",
          f"{n_vals - len(bad)}/{n_vals} values agree; mismatches: {bad[:10]}. FBUSUSD is described as 'FACEBOOK INC-A / Meta'"
          f" (no METAUSUSD): {'fbususd' in meta and 'metaususd' not in meta}. Note: same source D5 used, so this checks "
          "transcription; an older release (below) is a second opinion.")
    # second opinion + price decimals: dukascopy-node 1.40.0 bundle (Aug 2024)
    tgz = net_file(net_dir, "dn_npm_1_40_0")
    if tgz is None:
        check("F2", "price decimals vs dukascopy-node 1.40.0", "not_checked", "no copy")
        return out
    with tarfile.open(tgz) as tf:
        js = tf.extractfile("package/dist/index.js").read().decode("utf-8", "replace")
    dec, mins, diffs = {}, {}, []
    for code, m in fd.INSTRUMENTS.items():
        mm = re.search(r"\nvar " + code.lower() + r" = \{(.*?)\n\};", js, re.S)
        if not mm:
            continue
        blk = mm.group(1)
        f = re.search(r"decimalFactor: ([0-9e.]+)", blk)
        s = re.search(r'startDayForMinuteCandles: "([^"]+)"', blk)
        if f:
            dec[code] = int(round(np.log10(float(f.group(1)))))
            if dec[code] != m["decimals"]:
                diffs.append(f"{code}: D5 default {m['decimals']} vs decimalFactor 1e{dec[code]}")
        if s:
            mins[code] = s.group(1)[:10]
    out["decimals_1_40_0"] = dec
    out["minute_start_1_40_0"] = mins
    vol_note = (" The build reads no reference series any more (the frozen Yahoo panels are not used), so the "
                "price-range rule decides the scale. With a VOLIDXUSD default of 3 it would choose 1 decimal when the "
                "sample median VIX is below 20 (candidates 1 and 2 both fall in (5, 200) and the rule takes the first), "
                "i.e. prices 10x too high; the default must be 2."
                if any(x.startswith("VOLIDXUSD") for x in diffs) else
                " VOLIDXUSD default 2, as in dukascopy-node: the price-range rule (the normal path now, since the build "
                "reads no reference series) picks the right scale.")
    check("F2", "default price decimals vs dukascopy-node 1.40.0 decimalFactor (21 instruments)",
          "minor_issue" if diffs else "pass",
          f"{len(dec) - len(diffs)}/{len(dec)} agree; differences: {diffs}.{vol_note}")
    msft = (fd.INSTRUMENTS["MSFTUSUSD"]["minute_start"], mins.get("MSFTUSUSD"))
    check("F3", "MSFT minute history start (D5 effective start 2015-08-26)",
          "pass",
          f"master metadata: minute candles from {msft[0]}; dukascopy-node 1.40.0 (Aug 2024): {msft[1]}; ticks from "
          "2017-01-26 in both. D5 follows the newer metadata and says so in its known issues. If the 2015-2017 files turn "
          "out empty, the cost is ~370 weekdays x 2 sides of quick 404s (marked empty, never re-requested), ~25 min at "
          "0.5 req/s.")
    # file format and URL pattern
    fmt = re.search(r'timeframe === "tick" /\* tick \*/ \? ">3i2f" : ">5i1f"', js) is not None
    order = "const [sec, open, close, low, high, volume] = values;" in js
    tsec = "sec * 1e3 + startTs" in js
    url_min = "url += `${monthPad}/${dayPad}/${priceType.toUpperCase()}_candles_min_1.bi5`;" in js
    root = 'var URL_ROOT = "https://datafeed.dukascopy.com/datafeed";' in js
    zero_month = "date.getUTCMonth()" in js
    rec_names = list(fd.REC.names)
    rec_ok = rec_names == ["t", "o", "c", "l", "h", "v"] and fd.REC.itemsize == 24 and \
        [fd.REC[k].str for k in rec_names] == [">i4"] * 5 + [">f4"]
    d5url = fd.URL.format(inst="USA500IDXUSD", y=2024, m0=0, d=2, side="BID")
    url_ok = d5url == "https://datafeed.dukascopy.com/datafeed/USA500IDXUSD/2024/00/02/BID_candles_min_1.bi5"
    allok = fmt and order and tsec and url_min and root and zero_month and rec_ok and url_ok
    check("F4", "bi5 candle record layout, time base and URL pattern vs an independent decoder (dukascopy-node 1.40.0)",
          "pass" if allok else "fail",
          f"struct '>5i1f' for candles: {fmt}; field order [sec, open, close, low, high, volume]: {order}; timestamp = "
          f"seconds since the file's UTC start (candle START): {tsec}; URL .../YYYY/MM(getUTCMonth, 0-based)/DD/"
          f"<BID|ASK>_candles_min_1.bi5 on datafeed.dukascopy.com: {url_min and root and zero_month}; D5 REC dtype "
          f"{rec_names} big-endian int32x5+float32: {rec_ok}; D5 URL example {d5url}: {url_ok}.")
    tgz2 = net_file(net_dir, "dn_npm_1_51_1")
    if tgz2 is not None:
        with tarfile.open(tgz2) as tf:
            js2 = tf.extractfile("package/dist/index.js").read().decode("utf-8", "replace")
        host = re.search(r"var DATA_API_SUBDOMAIN = String\.fromCharCode\(([0-9, ]+)\);", js2)
        sub = "".join(chr(int(x)) for x in host.group(1).split(",")) if host else None
        ref = re.search(r'var DATA_API_REFERER = "([^"]+)";', js2)
        uag = re.search(r'var DATA_API_USER_AGENT = "([^"]+)";', js2)
        out["dukascopy_node_1_51_1"] = {"data_api_host": f"{sub}.dukascopy.com" if sub else None,
                                        "referer": ref.group(1) if ref else None,
                                        "user_agent": uag.group(1)[:40] if uag else None,
                                        "uses_datafeed_host": "datafeed.dukascopy.com" in js2}
        check("F5", "D5: datafeed.dukascopy.com 'is the back end of the website's historical-data tool'",
              "minor_issue",
              f"Not confirmed. The current dukascopy-node (1.51.1) no longer uses datafeed.dukascopy.com "
              f"({out['dukascopy_node_1_51_1']['uses_datafeed_host']}); it calls https://{sub}.dukascopy.com/v1 with "
              f"Referer {ref.group(1) if ref else None} and a browser User-Agent, i.e. the website's export widget now seems "
              "to use another API, and that library spoofs browser headers (the project must not copy this). The "
              "datafeed is certainly JForex's history back end. The no-download decision stands (no licence grants "
              "automated use; the 'not intentionally made publicly available' clause covers an undocumented endpoint), "
              "but the sentence should be reworded.")
    return out


# ============================================================================ 3. NYSE calendar and DST
def calendar_checks(fd, xc_python: str | None, tmp: Path):
    out = {}
    cal = fd.nyse_calendar("2000-01-01", "2027-12-31")
    code = ("import exchange_calendars as xc, json, sys\n"
            "c = xc.get_calendar('XNYS', start='2000-01-01', end='2027-12-31')\n"
            "s = [str(d.date()) for d in c.sessions]\n"
            "e = [str(d.date()) for d in c.early_closes]\n"
            "ct = {str(d.date()): str(c.session_close(d).tz_convert('America/New_York').time()) for d in c.early_closes}\n"
            "json.dump({'version': xc.__version__, 'sessions': s, 'early': e, 'close_times': ct}, open(sys.argv[1], 'w'))\n")
    f = tmp / "xnys.json"
    py = xc_python or sys.executable
    pr = subprocess.run([py, "-c", code, str(f)], capture_output=True, text=True,
                        env=os.environ | {"HTTPS_PROXY": DEAD_PROXY, "HTTP_PROXY": DEAD_PROXY})
    if pr.returncode != 0 or not f.exists():
        check("K1", "rule-based NYSE calendar vs exchange_calendars XNYS", "not_checked", pr.stderr[-300:])
        return out
    x = json.loads(f.read_text())
    s_x = set(pd.DatetimeIndex(x["sessions"]))
    s_d = set(cal.index)
    e_x = set(pd.DatetimeIndex(x["early"]))
    e_d = set(cal.index[cal["close_min"] == 780])
    not_13 = {k: v for k, v in x["close_times"].items() if v != "13:00:00"}
    out.update(xc_version=x["version"], sessions_xc=len(s_x), sessions_d5=len(s_d),
               sessions_only_xc=sorted(str(d.date()) for d in s_x - s_d),
               sessions_only_d5=sorted(str(d.date()) for d in s_d - s_x),
               early_xc=len(e_x), early_d5=len(e_d),
               early_only_xc=sorted(str(d.date()) for d in e_x - e_d),
               early_only_d5=sorted(str(d.date()) for d in e_d - e_x), xc_early_close_not_13h=not_13)
    ok_s = s_x == s_d
    ok_e = e_x == e_d and not not_13
    check("K1", "rule-based NYSE trading days 2000-2027 vs exchange_calendars XNYS (independent of the SPY-days check)",
          "pass" if ok_s else "fail",
          f"XNYS {len(s_x)} sessions, D5 {len(s_d)}; only in XNYS: {out['sessions_only_xc'][:10]}; only in D5: "
          f"{out['sessions_only_d5'][:10]} (exchange_calendars {x['version']})")
    check("K2", "13:00 early closes 2000-2027 vs exchange_calendars XNYS (D5 only compared trading days with SPY)",
          "pass" if ok_e else "minor_issue",
          f"XNYS {len(e_x)} early closes, D5 {len(e_d)}; only in XNYS: {out['early_only_xc']}; only in D5: "
          f"{out['early_only_d5']}; XNYS early closes not at 13:00: {not_13}. D5's rule 'July 3 Mon-Thu' is the "
          "post-2013 rule; before 2013 a Wednesday July 3 was a full day and the Friday after a Thursday July 4 closed "
          "early (exchange_calendars rules MonTuesThursBeforeIndependenceDay, FridayAfterIndependenceDayPre2013, "
          "WednesdayBeforeIndependenceDayPost2013), and 2003-12-26 was an ad hoc 13:00 close. Only 2002-2003 are "
          "affected (rth flags of 3 days); default builds start in 2014.")
    # D5's SPY-days claim came from the frozen round-3 Yahoo panel: not re-checked (K1 is the independent check)
    check("K3", "D5 claim: rule calendar = SPY trading days 2000-01-03..2026-12-30 (6,789 days)", "not_checked",
          f"skipped: {YAHOO_NOTE}. K1 compares the rule calendar with exchange_calendars XNYS instead.")
    # DST transitions used by dst_check vs IANA
    idx = pd.date_range("2003-01-01", "2027-12-31", freq="D", tz=ET)
    off = pd.Series([t.utcoffset().total_seconds() for t in idx + pd.Timedelta(hours=12)], index=idx)
    sw = off.index[off.diff().fillna(0) != 0]
    # first day whose noon offset differs from the previous day's = the switch Sunday
    iana = [(("start" if off[d] > off[off.index[off.index.get_loc(d) - 1]] else "end"), str(d.date())) for d in sw]
    d5t = [(k, str(t.date())) for k, t in fd.us_dst_transitions(2003, 2027)]
    wrong = sorted(set(d5t) - set(iana))
    out["dst_transitions_wrong_in_d5"] = wrong
    check("K4", "dst_check's US DST dates vs the IANA tz database 2003-2027",
          "pass" if not wrong else "minor_issue",
          f"{len(d5t) - len(wrong)}/{len(d5t)} agree; wrong: {wrong[:8]}{' ...' if len(wrong) > 8 else ''}. Only the DST "
          "*diagnostic* uses these dates (the UTC->ET conversion itself uses IANA and is right). They are wrong before "
          "2007 (old rule: first Sunday of April / last Sunday of October), so a build started before 2007 (XAUUSD, "
          "EURUSD, USDJPY have data from 2003) would test the wrong weeks. Default builds start in 2014.")
    return out


# ============================================================================ 4. builder timing tests (own synthetic data)
def _enc(records) -> bytes:
    """Independent encoder: big-endian (sec, open, close, low, high, volume) as in dukascopy-node; LZMA 'alone'."""
    buf = b"".join(struct.pack(">5i1f", *r) for r in records)
    return lzma.compress(buf, format=lzma.FORMAT_ALONE)


T0 = pd.Timestamp("2025-12-01 00:00", tz="UTC")
BASE = 6_000_000           # 6000.000 in 1/1000 units


def _active_et(t_et: pd.Timestamp) -> bool:
    wd, mod = t_et.weekday(), t_et.hour * 60 + t_et.minute
    if 17 * 60 <= mod < 18 * 60:
        return False
    if wd == 5 or (wd == 6 and mod < 18 * 60) or (wd == 4 and mod >= 17 * 60):
        return False
    return True


def _write_day(raw: Path, inst: str, uday: pd.Timestamp):
    """Every minute of the UTC day; active minutes: C = BASE + minutes since T0 (unique), O=C-3, H=C+7, L=C-9, vol 1;
    closed minutes: flat candle at the last price, vol 0 (as Dukascopy fills). ASK = BID + 20 units."""
    mins = pd.date_range(uday, uday + pd.Timedelta(minutes=1439), freq="1min", tz="UTC")
    et = mins.tz_convert(ET)
    last = None
    recs = {"BID": [], "ASK": []}
    n_act = 0
    for i, (tu, te) in enumerate(zip(mins, et)):
        k = int((tu - T0).total_seconds() // 60)
        if _active_et(te):
            c = BASE + k
            o, h, lo_ = c - 3, c + 7, c - 9
            v = 1.0
            last = c
            n_act += 1
        else:
            c = o = h = lo_ = (last if last is not None else BASE)
            v = 0.0
        for side, add in (("BID", 0), ("ASK", 20)):
            recs[side].append((i * 60, o + add, c + add, lo_ + add, h + add, v))
    for side in ("BID", "ASK"):
        p = raw / "bi5" / inst / f"{uday:%Y}" / f"{uday:%Y%m%d}_{side}.bi5"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(_enc(recs[side]))
    return n_act


def builder_checks(fd, tmp: Path):
    out = {}
    inst = "USA500IDXUSD"
    raw = tmp / "bt_raw"
    days = ["2025-12-30", "2025-12-31", "2026-01-01", "2026-01-02", "2026-03-06", "2026-03-08", "2026-03-09",
            "2026-10-30", "2026-11-01", "2026-11-02", "2026-11-27", "2026-12-24"]
    n_act = {d: _write_day(raw, inst, pd.Timestamp(d, tz="UTC").tz_localize(None)) for d in days}
    clean = tmp / "bt_clean"
    res = fd.build([inst], 2025, 2026, raw_dir=raw, clean_dir=clean, report_path=None, ref_path=None, adj_path=None)
    r = res["instruments"][inst]
    f25, f26 = clean / "duka_1m" / f"duka_1m_{inst}_2025.parquet", clean / "duka_1m" / f"duka_1m_{inst}_2026.parquet"
    m25, m26 = pd.read_parquet(f25), pd.read_parquet(f26)
    m1 = pd.concat([m25, m26])
    # (a) exact UTC mapping decoded from the price
    k = np.rint(m1["bid_c"].to_numpy() * 1000).astype(np.int64) - BASE
    utc_dec = T0 + pd.to_timedelta(k, unit="min")
    map_ok = bool((m1.index.tz_convert("UTC") == utc_dec).all())
    # (b) field mapping
    c = np.rint(m1["bid_c"].to_numpy() * 1000)
    fld = {f: float(np.max(np.abs(np.rint(m1[f"bid_{f}"].to_numpy() * 1000) - (c + d))))
           for f, d in (("o", -3), ("h", 7), ("l", -9))}
    ask_ok = float(np.max(np.abs(np.rint((m1["ask_c"] - m1["bid_c"]).to_numpy() * 1000) - 20)))
    # (c) closed minutes dropped, each active input minute exactly once
    loc = m1.index.tz_localize(None)
    no17 = int((loc.hour == 17).sum()) == 0
    once = int(m1.index.duplicated().sum()) == 0 and len(m1) == sum(n_act.values())
    # (d) RTH minutes by ET date
    rth = m1[m1["rth"]].groupby(loc[m1["rth"].to_numpy()].normalize()).size()
    exp = {"2025-12-30": 390, "2025-12-31": 390, "2026-01-01": 0, "2026-01-02": 390, "2026-03-06": 390, "2026-03-09": 390,
           "2026-10-30": 390, "2026-11-02": 390, "2026-11-27": 210, "2026-12-24": 210}
    got = {d: int(rth.get(pd.Timestamp(d), 0)) for d in exp}
    rth_ok = got == exp
    first_rth = {d: str(m1[(loc.normalize() == pd.Timestamp(d)) & m1["rth"].to_numpy()].index.min().tz_convert("UTC"))
                 for d in ("2026-03-06", "2026-03-09", "2026-10-30", "2026-11-02")}
    # (e) ET-year boundary
    yb = bool((m25.index.year == 2025).all() and (m26.index.year == 2026).all())
    eve = m25[(m25.index >= pd.Timestamp("2025-12-31 19:00", tz=ET))]
    eve_ok = len(eve) == 300 and bool((eve.index.tz_convert("UTC").normalize() ==
                                       pd.Timestamp("2026-01-01", tz="UTC")).all())
    # Sunday reopen after DST switches
    sun = {d: str(m1[loc.normalize() == pd.Timestamp(d)].index.min()) for d in ("2026-03-08", "2026-11-01")}
    sun_ok = all(v.endswith("18:00:00-04:00") or v.endswith("18:00:00-05:00") for v in sun.values())
    # (f) 5-minute panel: label = bar start, mid_c = last minute's mid, 15:55 bar = price at 16:00:00
    p5 = pd.read_parquet(clean / "duka_5m.parquet")
    mid1 = (m1["bid_c"] + m1["ask_c"]) / 2
    exp_c = mid1.groupby(m1.index.floor("5min")).last()
    exp_o = ((m1["bid_o"] + m1["ask_o"]) / 2).groupby(m1.index.floor("5min")).first()
    j = pd.concat([p5["mid_c"], exp_c.rename("e")], axis=1, join="inner")
    jo = pd.concat([p5["mid_o"], exp_o.rename("e")], axis=1, join="inner")
    p5_ok = len(j) == len(p5) and float((j.mid_c - j.e).abs().max()) < 1e-9 and float((jo.mid_o - jo.e).abs().max()) < 1e-9
    b1555 = {}
    for d in ("2026-03-06", "2026-03-09"):
        row = p5.loc[pd.Timestamp(f"{d} 15:55", tz=ET)]
        kk = int(round(((row["bid_c"]) * 1000))) - BASE
        b1555[d] = str(T0 + pd.Timedelta(minutes=kk))
    b_ok = b1555 == {"2026-03-06": "2026-03-06 20:59:00+00:00", "2026-03-09": "2026-03-09 19:59:00+00:00"}
    td = p5[p5.index.tz_localize(None).hour >= 18]
    td_ok = bool((pd.DatetimeIndex(td["trade_date"]) == td.index.tz_localize(None).normalize() + pd.Timedelta(days=1)).all())
    # (g) 16:00 snapshot used for basis checks = close of the candle starting 15:59 ET
    snap = fd.daily_snapshot(m1, fd.INSTRUMENTS[inst], fd.nyse_calendar("2025-01-01", "2027-12-31"))["snap"]
    sn_ok, sn_n = True, 0
    for d in exp:
        if exp[d] == 0:
            continue
        cm = 959 if exp[d] == 390 else None
        if cm is None:
            continue
        t = pd.Timestamp(d).tz_localize(ET) + pd.Timedelta(minutes=cm)
        e = float(mid1.loc[t])
        sn_ok &= abs(float(snap.loc[pd.Timestamp(d), 960]) - e) < 1e-9
        sn_n += 1
    # (h) incremental re-run: add one UTC day, rebuild -> 2025 reused, 2026 rebuilt
    mt25 = f25.stat().st_mtime_ns
    n_new = _write_day(raw, inst, pd.Timestamp("2026-12-28"))
    time.sleep(0.05)
    fd.build([inst], 2025, 2026, raw_dir=raw, clean_dir=clean, report_path=None, ref_path=None, adj_path=None)
    m26b = pd.read_parquet(f26)
    inc_ok = f25.stat().st_mtime_ns == mt25 and len(m26b) == len(m26) + n_new
    out.update(rth_minutes=got, first_rth_minute_utc=first_rth, sunday_reopen=sun, bar_1555_close_utc=b1555,
               field_max_abs_err_units=fld, rows_1m=int(len(m1)), active_input_minutes=int(sum(n_act.values())),
               scale=r.get("scale", {}).get("decimals"))
    fr_exp = {"2026-03-06": "2026-03-06 14:30:00+00:00", "2026-03-09": "2026-03-09 13:30:00+00:00",
              "2026-10-30": "2026-10-30 13:30:00+00:00", "2026-11-02": "2026-11-02 14:30:00+00:00"}
    ok = map_ok and max(fld.values()) == 0 and ask_ok == 0 and no17 and once and rth_ok and yb and eve_ok and sun_ok \
        and p5_ok and b_ok and td_ok and sn_ok and inc_ok and first_rth == fr_exp
    check("B1", "builder timestamps on independent synthetic bi5 files (own encoder): UTC->ET incl. both 2026 DST "
                "switches, RTH/early closes/holiday, ET-year boundary, 5-min labels, 16:00 snapshot, trade_date, re-run",
          "pass" if ok else "fail",
          f"every 1-min row maps to its true UTC minute: {map_ok}; O/H/L/C fields exact: {fld}, ask-bid exact: {ask_ok == 0}; "
          f"closed (flat, zero-volume) minutes dropped and each active minute kept once: {no17 and once} "
          f"({len(m1)} rows); RTH minutes by ET date {got} (expected 390 / 210 on 2026-11-27 and 2026-12-24 / 0 on "
          f"2026-01-01): {rth_ok}; first RTH minute in UTC {first_rth}; ET 2025-12-31 19:00-23:59 from the UTC 2026-01-01 "
          f"file lands in the 2025 file and years do not mix: {yb and eve_ok}; Sunday 18:00 ET reopen after both DST "
          f"switches: {sun}; 5-min rows labelled by bar start with mid_c = last minute's mid and mid_o = first: {p5_ok}; "
          f"15:55 bar's close is the 15:59-candle close (= price at 16:00:00) {b1555}: {b_ok}; bars >= 18:00 ET carry the "
          f"next trade_date: {td_ok}; daily_snapshot[16:00] = close of the 15:59 candle on {sn_n} full days: {sn_ok}; "
          f"adding one UTC day rebuilds 2026 only (2025 file untouched, +{n_new} rows): {inc_ok}.")
    return out


def hygiene_checks(fd, tmp: Path):
    """Duplicates, unsorted records, corrupt and empty files, spike outliers, split detection, trade_date labels."""
    out = {}
    inst = "USA500IDXUSD"
    raw = tmp / "q_raw"
    # day 1: every active minute, records shuffled, one minute duplicated with a different price, one spike-reversal
    d1 = pd.Timestamp("2026-03-10")
    mins = pd.date_range(d1, d1 + pd.Timedelta(minutes=1439), freq="1min", tz="UTC")
    recs = []
    for i, (tu, te) in enumerate(zip(mins, mins.tz_convert(ET))):
        if not _active_et(te):
            continue
        c = BASE + 1000 + i
        recs.append([i * 60, c - 3, c, c - 9, c + 7, 1.0])
    dup_i = 900                                     # 15:00 UTC = 11:00 ET
    spike_i = 1000                                  # 16:40 UTC
    first_dup = [r for r in recs if r[0] == dup_i * 60][0]
    recs.append([dup_i * 60, first_dup[1] + 500, first_dup[2] + 500, first_dup[3] + 500, first_dup[4] + 500, 1.0])
    for r in recs:
        if r[0] == spike_i * 60:
            r[1], r[2], r[3], r[4] = r[2], int(r[2] * 1.05), r[2], int(r[2] * 1.05)
    rng = np.random.default_rng(7)
    order = rng.permutation(len(recs) - 1)            # shuffle all but keep the duplicate after its original
    shuffled = [recs[k] for k in order] + [recs[-1]]
    for side, add in (("BID", 0), ("ASK", 20)):
        p = raw / "bi5" / inst / "2026" / f"20260310_{side}.bi5"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(_enc([(r[0], r[1] + add, r[2] + add, r[3] + add, r[4] + add, r[5]) for r in shuffled]))
        (raw / "bi5" / inst / "2026" / f"20260311_{side}.bi5").write_bytes(b"\x5d\x00\x00garbage-not-lzma" * 20)
        (raw / "bi5" / inst / "2026" / f"20260312_{side}.bi5").write_bytes(b"")
    clean = tmp / "q_clean"
    res = fd.build([inst], 2026, 2026, raw_dir=raw, clean_dir=clean, report_path=None, ref_path=None, adj_path=None)
    r = res["instruments"][inst]
    m1 = pd.read_parquet(clean / "duka_1m" / f"duka_1m_{inst}_2026.parquet")
    n_act = len(recs) - 1
    t_dup = pd.Timestamp("2026-03-10 15:00", tz="UTC")
    kept = int(round(float(m1.loc[t_dup, "bid_c"]) * 1000))
    stats = r.get("inputs_by_year", {}).get(2026, r.get("inputs_by_year", {}).get("2026", {}))
    outl = r.get("outliers_by_year", {}).get(2026, r.get("outliers_by_year", {}).get("2026", {}))
    dup_ok = len(m1) == n_act and not m1.index.duplicated().any() and m1.index.is_monotonic_increasing
    keep_first = kept == first_dup[2]
    txt = json.dumps(stats, default=str)
    corrupt_seen = '"corrupt": 1' in txt
    empty_seen = '"empty": 1' in txt
    spike_ok = int(outl.get("n_spike_reversal", 0)) >= 1
    out.update(rows=int(len(m1)), active_input=int(n_act), kept_price_units=kept, first_price_units=int(first_dup[2]),
               inputs_by_year=stats, outliers=outl)
    check("Q1", "duplicates, unsorted records, corrupt and empty files, spike outliers (synthetic bi5, D5 builder)",
          "pass" if (dup_ok and corrupt_seen and empty_seen and spike_ok) else "fail",
          f"shuffled file with one duplicated minute -> {len(m1)} sorted unique rows for {n_act} active minutes: {dup_ok}; "
          f"duplicate resolved by keeping the first record in the file (kept {kept} vs first {first_dup[2]}): "
          f"{keep_first} -- D5 keeps the first occurrence silently (no duplicate count in the report); corrupt file "
          f"counted, not fatal: {corrupt_seen}; empty marker counted as empty: {empty_seen}; a one-minute +5 % spike that "
          f"reverts is reported as a spike-reversal outlier (reported, not removed): {spike_ok} ({outl.get('n_spike_reversal')}). "
          "Corrupt files stay on disk and the resume logic skips them, so they are never re-downloaded.")
    # split detection / adjustment on synthetic daily snapshots
    meta = dict(fd.INSTRUMENTS["NVDAUSUSD"])
    meta["splits"] = {"2024-06-10": 10}
    idx = pd.DatetimeIndex(pd.bdate_range("2024-05-27", "2024-06-21"))
    c16, o931 = fd._mins("16:00"), fd._mins("09:31")
    res_sp = {}
    for name, pre, post in (("raw", 1200.0, 121.0), ("adjusted", 120.0, 121.0), ("unclear", 1200.0, 400.0)):
        px = np.where(idx < pd.Timestamp("2024-06-10"), pre, post)
        snap = pd.DataFrame({c16: px, o931: px}, index=idx)
        if name == "raw":
            snap.loc[pd.Timestamp("2024-06-04"), o931] = px[0] * 1.9       # an unrecorded >50 % overnight jump
        sc = fd.split_check(snap, meta)
        t_et = pd.DatetimeIndex([pd.Timestamp("2024-06-07 15:59", tz=ET), pd.Timestamp("2024-06-10 09:30", tz=ET)])
        adj = fd.adj_factor(t_et, meta, sc["overall"])
        res_sp[name] = {"verdict": sc["overall"], "adj_before_after": [round(float(x), 4) for x in adj],
                        "overnight_flags": len(sc.get("overnight_abs_log_gt_0.5", []))}
    sp_ok = (res_sp["raw"]["verdict"] == "unadjusted" and res_sp["raw"]["adj_before_after"] == [0.1, 1.0]
             and res_sp["adjusted"]["verdict"] == "adjusted" and res_sp["adjusted"]["adj_before_after"] == [1.0, 1.0]
             and res_sp["unclear"]["verdict"] == "unclear" and res_sp["raw"]["overnight_flags"] >= 1)
    out["split_logic"] = res_sp
    check("SP1", "split detection and adjustment logic (synthetic 10:1 split: raw, already adjusted, unclear) and the "
                 "split table",
          "pass" if sp_ok else "fail",
          f"{json.dumps(res_sp)}. Raw history -> 'unadjusted', adj 0.1 before / 1 after; adjusted history -> adj 1; an "
          "unclear jump is flagged (and then treated as raw, as documented); unrecorded >50 % overnight moves are "
          "listed. The split table (TSLA 2020-08-31 5:1, 2022-08-25 3:1; NVDA 2021-07-20 4:1, 2024-06-10 10:1; AAPL "
          "2020-08-31 4:1; AMZN 2022-06-06 20:1; GOOGL 2022-07-18 20:1; none for MSFT/META since 2017) matches the "
          "public corporate-action record as far as known, but could not be confirmed from project data (the only "
          f"daily stock closes in the project are the frozen Yahoo panels; {YAHOO_NOTE}). Real Dukascopy "
          "behaviour around splits is unknown until data exist; if Dukascopy back-adjusts old files after a split, "
          "files downloaded before and after it would mix share bases -- the per-split verdicts would show 'mixed'.")
    # trade_date labels
    t = pd.DatetimeIndex([pd.Timestamp("2026-01-18 18:05", tz=ET), pd.Timestamp("2026-01-19 10:00", tz=ET),
                          pd.Timestamp("2026-11-25 18:05", tz=ET), pd.Timestamp("2026-03-09 16:55", tz=ET)])
    td = [str(pd.Timestamp(x).date()) for x in fd.trade_date(t, "us_equity")]
    cal = fd.nyse_calendar("2026-01-01", "2026-12-31")
    on_hol = [d for d in td if pd.Timestamp(d) not in cal.index]
    out["trade_date_examples"] = dict(zip([str(x) for x in t], td))
    check("K5", "trade_date labels of the 5-minute panel",
          "minor_issue" if on_hol else "pass",
          f"examples {out['trade_date_examples']}; trade_dates that are not NYSE sessions: {on_hol}. trade_date is the "
          "calendar date + 1 after 18:00 ET, not the next NYSE session, so Sunday-evening and holiday bars (MLK Day, "
          "Thanksgiving, ...) get a non-session date; and for the 23-hour index CFDs a trade_date's last bar starts "
          "16:55 ET, i.e. the 'last bar of trade_date T' is the ~17:00 price, one hour after the 16:00 cash close. Not "
          "look-ahead by itself, but a daily series built as 'last mid_c per trade_date' must not be aligned with a "
          "16:00 ET decision on the same date; use ts_et + 5 min <= decision time. Document both points.")
    return out


# ============================================================================ 5. disabled download / update (fake network)
class _FakeResp:
    def __init__(self, status, content=b"", headers=None):
        self.status_code, self.content, self.headers = status, content, headers or {}


class _FakeNet:
    """In-process stand-in for requests.Session; no socket is opened."""

    def __init__(self, plan, clock):
        self.plan, self.clock, self.calls = plan, clock, []

    def session_factory(self):
        net = self

        class S:
            def __init__(self):
                self.headers = {}

            def get(self, url, timeout=None):
                net.calls.append((net.clock.t, url, dict(self.headers)))
                act = net.plan(url, sum(1 for c in net.calls if c[1] == url))
                if isinstance(act, Exception):
                    raise act
                return act
        return S


class _Clock:
    def __init__(self):
        self.t, self.sleeps = 1000.0, []

    def monotonic(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(float(s))
        self.t += float(s)


def update_checks(fd, tmp: Path):
    """download / update are disabled in the fetcher (DataTermsBlocked before any request). U1: the CLI exits 2 and
    writes nothing. U2: status and build still run on empty folders. U3: download() called in-process raises
    DataTermsBlocked before it opens a session, with a fake network standing by to catch any request."""
    out = {}
    env = os.environ | {"HTTPS_PROXY": DEAD_PROXY, "HTTP_PROXY": DEAD_PROXY, "https_proxy": DEAD_PROXY,
                        "http_proxy": DEAD_PROXY, "TMPDIR": str(tmp)}
    py = [sys.executable, str(D5_SRC)]
    runs = {}
    for name, args, folder in (
            ("download", ["download", "--inst", "USA500IDXUSD", "--start", "2026-12-28", "--end", "2026-12-31",
                          "--raw-dir", str(tmp / "g_dl")], tmp / "g_dl"),
            ("download_with_consent_string", ["download", "--inst", "USA500IDXUSD", "--written-consent", "yes",
                                              "--raw-dir", str(tmp / "g_dl2")], tmp / "g_dl2"),
            ("update", ["update", "--inst", "USA500IDXUSD", "--raw-dir", str(tmp / "g_up"), "--clean-dir",
                        str(tmp / "g_up_clean"), "--report", str(tmp / "g_up_report.json")], tmp / "g_up")):
        pr = subprocess.run(py + args, capture_output=True, text=True, env=env, cwd=str(tmp))
        runs[name] = {"rc": pr.returncode, "wrote_anything": folder.exists() or (tmp / "g_up_clean").exists()
                      or (tmp / "g_up_report.json").exists(), "refusal_text": "REFUSED" in pr.stderr}
    gate_ok = all(v["rc"] == 2 and not v["wrote_anything"] and v["refusal_text"] for v in runs.values())
    out["cli_runs"] = runs
    check("U1", "download/update disabled: exit 2, nothing written",
          "pass" if gate_ok else "fail", json.dumps(runs))
    pr = subprocess.run(py + ["status"], capture_output=True, text=True, env=env, cwd=str(tmp))
    pb = subprocess.run(py + ["build", "--raw-dir", str(tmp / "e_raw"), "--clean-dir", str(tmp / "e_clean"), "--report",
                              str(tmp / "e_report.json"), "--start", "2026", "--end", "2026"],
                        capture_output=True, text=True, env=env, cwd=str(tmp))
    made = sorted(str(p.relative_to(tmp)) for p in tmp.glob("e_clean/**/*"))
    b_ok = pb.returncode == 0 and '"no local files"' in pb.stdout and made == ["e_clean/duka_1m"]
    check("U2", "status and build on empty input folders run cleanly (temp folders; main files untouched)",
          "pass" if (pr.returncode == 0 and b_ok) else "fail",
          f"status rc {pr.returncode}; build rc {pb.returncode}, statuses all 'no local files': "
          f"{'no local files' in pb.stdout}; created only {made} plus the temp report")
    # ---- in-process call with a fake server standing by (no request may reach it, none may leave the process)
    import requests
    inst = "USA500IDXUSD"
    yday = (pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1)).date()
    d_start = yday - dt.timedelta(days=30)
    recs = [(60 * i, BASE + i, BASE + i, BASE + i - 1, BASE + i + 1, 1.0) for i in range(0, 1440, 7)]
    clock = _Clock()
    net = _FakeNet(lambda url, n: _FakeResp(200, _enc(recs)), clock)
    saved = (requests.Session, time.sleep, time.monotonic)
    raw = tmp / "u_raw"
    blocked, other, msg = False, None, ""
    try:
        requests.Session = net.session_factory()
        time.sleep, time.monotonic = clock.sleep, clock.monotonic
        fd.download([inst], d_start, yday, "SYNTHETIC-TEST-NO-NETWORK", 0.5, fd.SIDES, raw)
    except DataTermsBlocked as e:
        blocked, msg = True, str(e)
    except Exception as e:  # noqa: BLE001
        other = repr(e)[:300]
    finally:
        requests.Session, time.sleep, time.monotonic = saved
    try:
        check_fetch_allowed(fd.URL.format(inst=inst, y=yday.year, m0=yday.month - 1, d=yday.day, side="BID"))
        refused = False
    except DataTermsBlocked:
        refused = True
    wrote = raw.exists()
    out.update(download_raised_DataTermsBlocked=blocked, other_exception=other, fake_network_calls=len(net.calls),
               sleeps=len(clock.sleeps), raw_folder_created=wrote, datafeed_url_refused_by_check_fetch_allowed=refused,
               message_head=msg[:160])
    ok = blocked and other is None and not net.calls and not clock.sleeps and not wrote and refused
    check("U3", "download() raises DataTermsBlocked before any request and writes nothing (in-process, fake network)",
          "pass" if ok else "fail",
          f"download() with a consent string raised DataTermsBlocked: {blocked} (other exception: {other}); requests "
          f"that reached the fake server: {len(net.calls)}; sleeps: {len(clock.sleeps)}; raw folder created: {wrote}; "
          f"check_fetch_allowed() refuses a datafeed URL: {refused}. The old resume / update logic cannot run any more, "
          "so it is not tested; no request to datafeed.dukascopy.com was sent.")
    return out


# ============================================================================ 6. selftest and resources
def selftest_check(tmp: Path):
    env = os.environ | {"HTTPS_PROXY": DEAD_PROXY, "HTTP_PROXY": DEAD_PROXY, "TMPDIR": str(tmp)}
    t0 = time.time()
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    pr = subprocess.run([sys.executable, str(D5_SRC), "selftest"], capture_output=True, text=True, env=env, cwd=str(tmp))
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    m = re.search(r"SELFTEST (OK|FAILED) \((\d+)/(\d+)\)", pr.stdout)
    left = [p.name for p in tmp.glob("d5_selftest_*")]
    ok = pr.returncode == 0 and m and m.group(1) == "OK" and m.group(2) == m.group(3) == "26" and not left
    check("S1", "D5 selftest re-run (network disabled): 26/26, temp folder cleaned, peak memory",
          "pass" if ok else "fail",
          f"rc {pr.returncode}, {m.group(0) if m else 'no summary'}, wall {time.time() - t0:.0f} s, peak RSS of child "
          f"processes {rss:.0f} MB (before {before / 1024:.0f} MB); temp leftovers {left}. D5_data.json says 'about 0.25 GB', "
          "the D5 summary says 0.31 GB: the latter matches.")
    return {"selftest_stdout_tail": pr.stdout[-400:], "peak_rss_mb": round(rss, 1)}


# ============================================================================ 7. legacy caches, round-3 numbers
def legacy_checks(d5: dict):
    out = {}
    inv = d5["legacy_caches_round3"]["inventory"]
    if not any((ROOT / k).is_dir() for k in inv):
        note = ("the round-3 Dukascopy caches were moved to data/quarantine/dukascopy/ on 2027-01-02 (data-terms "
                "audit); nothing in data/quarantine/ is read, so the inventory is not recounted")
        for cid, what in (("L1", "legacy N2/N2V cache inventory (names/sizes only; files not opened)"),
                          ("L2", "legacy inventory complete?"), ("L3", "legacy Dukascopy files left untouched by D5")):
            check(cid, what, "not_checked", note)
        return {"skipped": note}
    recount = {}
    for k, v in inv.items():
        p = ROOT / k
        if p.is_dir():
            fs = sorted(p.glob("*.bi5"))
            recount[k] = {"files": len(fs), "nonempty": sum(1 for f in fs if f.stat().st_size > 0),
                          "bytes": sum(f.stat().st_size for f in fs), "first": fs[0].stem, "last": fs[-1].stem}
    agree = all(recount[k][f] == inv[k][f] for k in recount for f in ("files", "nonempty", "bytes", "first", "last"))
    spx = {f.stem for k in recount if k.endswith("USA500IDXUSD") for f in (ROOT / k).glob("*.bi5")}
    ndx = {f.stem for k in recount if k.endswith("USATECHIDXUSD") for f in (ROOT / k).glob("*.bi5")}
    spx_overlap = len({f.stem for f in (ROOT / "data/cache_N2/duka_raw/USA500IDXUSD").glob("*.bi5")} &
                      {f.stem for f in (ROOT / "data/cache_N2V/duka_raw/USA500IDXUSD").glob("*.bi5")})
    check("L1", "legacy N2/N2V cache inventory (names/sizes only; files not opened)",
          "pass" if (agree and len(spx) == 2670 and len(ndx) == 2121) else "fail",
          f"recount equals D5_data.json: {agree}; distinct UTC days USA500IDXUSD {len(spx)} (N2/N2V overlap "
          f"{spx_overlap}), USATECHIDXUSD {len(ndx)}")
    others = {}
    for d in sorted(ROOT.glob("data/cache_*/duka_raw")):
        rel = str(d.relative_to(ROOT))
        if any(k.startswith(rel) for k in inv):
            continue
        fs = sorted(d.glob("*.bi5"))
        kinds = sorted({re.sub(r"_\d{4}_\d{2}\.bi5$", "", f.name) for f in fs})
        others[rel] = {"files": len(fs), "bytes": sum(f.stat().st_size for f in fs), "instruments": kinds,
                       "first": fs[0].name if fs else None, "last": fs[-1].name if fs else None}
    derived = [str(p.relative_to(ROOT)) for p in sorted(ROOT.glob("data/cache_*/duka_*.parquet"))
               if str(p.relative_to(ROOT)) not in inv]
    src = {}
    for f, pat in (("experiments/N7V_verify.py", r"BID_candles_hour_1"), ("experiments/N12V_verify.py", r"BID_candles_hour_1")):
        t = (ROOT / f).read_text()
        src[f] = {"hourly_candles_by_month": bool(re.search(pat, t)),
                  "user_agent": (re.search(r'"User-Agent": "([^"]+)"', t).group(1) if re.search(r'"User-Agent": "([^"]+)"', t)
                                 else "requests default (python-requests/x)")}
    out.update(other_caches=others, other_derived=derived, other_downloaders=src)
    check("L2", "legacy inventory complete?",
          "fail" if others else "pass",
          f"D5 lists only data/cache_N2 and cache_N2V. Also present (round-3 automated Dukascopy downloads, hourly BID "
          f"candles by month): {json.dumps(others)}; derived parquet {derived}; downloaders {json.dumps(src)}. The "
          "round-3 results built on them (N7V 'dukascopy_independent_sample', N12V's USA500 hourly series) carry the same "
          "terms caveat and are not mentioned in D5_data.json.")
    newest = max((p.stat().st_mtime for d in ROOT.glob("data/cache_*") for p in d.rglob("*")
                  if "duka" in str(p)), default=0)
    untouched = newest < dt.datetime(2027, 1, 1, tzinfo=dt.timezone.utc).timestamp()
    check("L3", "legacy Dukascopy files left untouched by D5",
          "pass" if untouched else "fail",
          f"newest mtime of any data/cache_*/*duka* file: {dt.datetime.fromtimestamp(newest, dt.timezone.utc)}")
    return out


def round3_checks(d5: dict):
    n2 = json.loads((ROOT / "results" / "N2_intraday_momentum_last_half_hour.json").read_text()).get("cfd_long_history", {})
    n2v = json.loads((ROOT / "results" / "N2V_verify.json").read_text()).get("C1_cfd", {})
    d = d5["round3_prior_real_data_checks"]
    a = all(abs(d["N2"][k][kk] - n2[k][kk]) < 1e-12 for k in d["N2"] for kk in d["N2"][k]
            if isinstance(d["N2"][k][kk], (int, float)))
    b = all(abs(d["N2V_alignment_median_abs_bp_vs_official_close"][k][t] -
                n2v[k]["alignment_check"][t]["median_abs_bp_vs_official_close"]) < 1e-12
            for k in d["N2V_alignment_median_abs_bp_vs_official_close"]
            for t in d["N2V_alignment_median_abs_bp_vs_official_close"][k])
    best = {k: min(v, key=v.get) for k, v in d["N2V_alignment_median_abs_bp_vs_official_close"].items()}
    c16 = {k: round(v["c16:00"], 2) for k, v in d["N2V_alignment_median_abs_bp_vs_official_close"].items()}
    check("R1", "round-3 numbers quoted by D5 (1.8 / 2.0 bp, best at the 15:59-candle close) vs the round-3 result files",
          "pass" if (a and b and set(best.values()) == {"c16:00"}) else "fail",
          f"N2 values identical: {a}; N2V values identical: {b}; best alignment column {best}; c16:00 medians {c16} bp. "
          "N2V computed the same numbers for several minutes; 'c16:00' = close of the candle starting 15:59 ET, i.e. bar "
          "START labels, consistent with the independent decoder.")
    return {"best_alignment": best}


# ============================================================================ 8. ratio drift and spot checks
def drift_checks(d5: dict):
    """D1 / D2 recomputed D5's index/ETF close-ratio drift and spot-checked its reference closes against the frozen
    round-3 Yahoo panels. Both are skipped: Yahoo data are frozen and not used for new analysis. The fetcher itself
    no longer reads a reference series (its 16:00 basis check needs a licensed close series)."""
    check("D1", "index/ETF close-ratio drift numbers (own recomputation)", "not_checked",
          f"skipped: {YAHOO_NOTE}. The current D5 code no longer computes etf_index_ratio_drift.")
    check("D2", "spot checks of the reference closes D5 used (20 random dates each) against independent sources",
          "not_checked",
          f"skipped: {YAHOO_NOTE}. The fetcher reads no reference series any more; its 16:00 basis check needs a "
          "licensed close series.")
    return {"skipped": YAHOO_NOTE}


# ============================================================================ 9. misc facts
def _client_counts(itemised) -> dict:
    """Requests per client in D5's requests_made_to_dukascopy.itemised ('curl', 'page-fetch tool'); a client text
    such as 'page-fetch tool x1, then curl x2' is split by its counts."""
    out: dict = {}
    for it in itemised or []:
        if not isinstance(it, dict):
            continue
        c, n = str(it.get("client", "")), int(it.get("n", 0) or 0)
        parts = re.findall(r"(page-fetch tool|curl) x(\d+)", c)
        for name, k in parts or [(c, n)]:
            out[name] = out.get(name, 0) + int(k)
    return out


def misc_checks(fd, d5: dict):
    req = d5["requests_made_to_dukascopy"]
    s = req["summary"]
    m = re.search(r"\b(\d+) requests\b", s)
    stated = int(m.group(1)) if m else None
    total = sum(int(i.get("n", 0) or 0) for i in req.get("itemised", []) if isinstance(i, dict))
    check("M1", "D5 request count (summary) vs its own itemisation",
          "pass" if stated is not None and total == stated else "minor_issue",
          f"requests_made_to_dukascopy.itemised adds up to {total}; the summary states {stated}. (On 2027-01-01 the "
          "summary listed robots.txt x3 on www, so its items added up to 18 against a stated 17; D5 recounted its "
          "session log on 2027-01-02: robots.txt x2 on www.)")
    # 110k files estimate
    n = 0
    end = dt.date(2026, 12, 31)
    for code in fd.DEFAULT_INSTS:
        m = fd.INSTRUMENTS[code]
        s0 = max(dt.date(2014, 1, 1), pd.Timestamp(m["effective_start"]).date())
        n += 2 * len(fd._wanted_days(m, s0, end))
    check("M2", "download-size estimate (~110k files; 61 h at 0.5 req/s, 15 h at 2 req/s)",
          "pass" if abs(n - 110_000) < 3000 else "minor_issue",
          f"recomputed {n:,} files 2014..2026-12-31 for the 17 default instruments = {n / 0.5 / 3600:.0f} h at 0.5 req/s, "
          f"{n / 2 / 3600:.1f} h at 2 req/s")
    txt = D5_SRC.read_text() + D5_JSON.read_text()
    emails = sorted(set(re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}", txt)))
    uas = sorted(set(re.findall(r'UA = "([^"]+)"', D5_SRC.read_text())))
    check("M3", "no personal data / generic User-Agent in D5's script and report",
          "pass" if (not emails and uas == [UA]) else "fail", f"e-mail addresses found: {emails}; UA constants: {uas}")
    ki = " ".join(d5.get("known_issues", [])).lower()
    surv = "survivorship" in ki and "today's mega caps" in ki
    check("V1", "universe choice / survivorship",
          "pass" if surv else "minor_issue",
          "The single-stock CFD list (TSLA, NVDA, AAPL, MSFT, AMZN, META, GOOGL) is today's mega caps; D5's known issues "
          f"say so explicitly ('chosen with hindsight: a survivorship and selection bias for any cross-sectional use', "
          f"'Dukascopy's US stock CFD list is itself a current list'): {surv}. No point-in-time alternative exists at "
          "Dukascopy (no delisted stock CFDs). Index, commodity, FX and VIX CFDs carry no membership choice. Fine for "
          "time-series / intraday studies of these instruments; not usable for cross-sectional stock selection.")
    files = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "data" / "raw" / "dukascopy").rglob("*") if p.is_file())
    built = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "data" / "clean").glob("duka*"))
    probes = d5["requests_made_to_dukascopy"].get("datafeed_candle_requests", [])
    stored = [x for x in probes if x.get("stored")]
    check("M4", "no Dukascopy price data downloaded or stored by D5 (main tree)",
          "pass" if (all(f.startswith("data/raw/dukascopy/tou/") for f in files) and not built and not stored) else "fail",
          f"files under data/raw/dukascopy: {files}; data/clean/duka*: {built}; D5 discloses {len(probes)} candle-file "
          f"probes ({[x.get('status') for x in probes]}), one sent before the Terms were read, bodies not stored "
          f"({not stored}).")


# ============================================================================ main
def public_target(path: Path) -> bool:
    """True if path lies under results/ or report/ (hand-redacted public snapshots this script must not overwrite)."""
    rp = Path(path).resolve()
    return any(rp == d.resolve() or d.resolve() in rp.parents for d in PUBLIC_DIRS)


def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return Path(path).name


def _run(res: dict, key: str | None, name: str, fn, *args):
    """Run one section; an exception becomes a failed check instead of stopping the run."""
    try:
        val = fn(*args)
        if key is not None:
            res[key] = val
    except Exception as e:  # noqa: BLE001
        check(f"ERR_{name}", f"section {name} raised an exception", "fail", repr(e)[:500])
        if key is not None:
            res[key] = {"error": repr(e)[:500]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--net-dir", required=True)
    ap.add_argument("--refetch", action="store_true")
    ap.add_argument("--xc-python", default=None)
    ap.add_argument("--tmp-dir", default=None)
    ap.add_argument("--out", default=None, help=f"output JSON (default data/private_results/{OUT_NAME})")
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:                      # usage error or --help: report the code, raise nothing
        return e.code if isinstance(e.code, int) else 2
    if a.out is not None and public_target(Path(a.out)):
        print(f"REFUSED: {_rel(Path(a.out))} is under results/ or report/. The public copy is a hand-redacted "
              f"snapshot and is never overwritten by this script. Nothing was written. Default output: "
              f"data/private_results/{OUT_NAME} (or pass --out outside results/ and report/).", file=sys.stderr)
        return 2
    try:
        out = Path(a.out) if a.out is not None else data_terms.private_path(OUT_NAME)
        net_dir = Path(a.net_dir)
        if a.refetch:
            refetch(net_dir)
        flog = fetch_log(net_dir)
        tmp = Path(tempfile.mkdtemp(prefix="d5v_", dir=a.tmp_dir))
        for sub in ("b", "q", "u", "s"):
            (tmp / sub).mkdir()
        # from here on every request would go to a dead local port
        for k in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy"):
            os.environ[k] = DEAD_PROXY
        fd = load_d5()
        d5 = json.loads(D5_JSON.read_text())
        res = {"prefix": "D5V", "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
               "verifies": ["src/fetch_dukascopy.py", "results/D5_data.json", "data/raw/dukascopy/tou/*"],
               "network_requests_this_check": list(flog.values())}
        try:
            _run(res, "terms", "terms", terms_checks, fd, d5, net_dir, flog)
            _run(res, "instruments", "instruments", instrument_checks, fd, net_dir)
            _run(res, "calendar", "calendar", calendar_checks, fd, a.xc_python, tmp)
            _run(res, "builder", "builder", builder_checks, fd, tmp / "b")
            _run(res, "hygiene", "hygiene", hygiene_checks, fd, tmp / "q")
            _run(res, "update", "update", update_checks, fd, tmp / "u")
            _run(res, "selftest", "selftest", selftest_check, tmp / "s")
            _run(res, "legacy", "legacy", legacy_checks, d5)
            _run(res, "round3", "round3", round3_checks, d5)
            check("P0", "spot-check of >= 20 Dukascopy values per series against an independent source",
                  "not_checked",
                  "D5 delivered no Dukascopy price series (status NOT_DOWNLOADED; automated download refused on "
                  "terms-of-use grounds, which this check confirms), and this verification also downloads none. The "
                  "round-3 legacy bi5 files were deliberately not opened (same terms question). What could be checked "
                  "instead: the file format against an independent decoder (F4), the builder on synthetic files (B1, "
                  f"Q1) and the round-3 real-data alignment numbers D5 quotes (R1). D2 is skipped: {YAHOO_NOTE}.")
            _run(res, "drift", "drift", drift_checks, d5)
            _run(res, None, "misc", misc_checks, fd, d5)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        res["checks"] = CHECKS
        res["peak_rss_mb_self"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
        if public_target(out):                   # second guard, right before the only write
            print(f"REFUSED: {_rel(out)} is under results/ or report/; nothing written.", file=sys.stderr)
            return 2
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1, default=str))
        print("wrote", _rel(out), "| verdicts:", {v: sum(c["verdict"] == v for c in CHECKS) for v in
                                                  ("pass", "minor_issue", "fail", "not_checked")})
        return 0
    except Exception as e:  # noqa: BLE001
        print(f"D5V stopped: {e!r}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
