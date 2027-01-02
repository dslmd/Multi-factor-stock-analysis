#!/usr/bin/env python3
"""Offline self-test of the data-terms URL guard in src/data_terms.py. No socket is opened and no file is written.

    python3 -B -I src/selftest_data_terms.py                  # all groups; exit code 0 only if every group passes
    python3 -B -I src/selftest_data_terms.py --baseline OLD   # also count what an older data_terms.py lets through
    python3 -B -I src/selftest_data_terms.py --verbose        # list every URL that changes and every call site
    python3 -B -I src/selftest_data_terms.py --groups bd      # only some groups (the exit code is then 1)

Groups (one PASS or FAIL line each):
  a  Variant table. For every DO_NOT_FETCH host and for kraneshares.com/product-json, URLs written in bypass forms:
     a backslash in the host part, percent escapes in the host, '%2e' and '.' trailing dots, upper and mixed case,
     userinfo, ports, subdomains, Unicode and IDNA look-alikes, whitespace and control characters, '//', './',
     '../', '%2e%2e' and '%2f' in paths, query and fragment tricks. For each variant the test works out what requests
     would send (requests.Request(...).prepare().url, then the urllib3 host and the path with dot segments removed)
     and asserts that check_fetch_allowed() raises whenever that target is a blocked host or path. A URL that passes
     must be sent unchanged and must not reach a blocked target through requests or urlopen_checked(). The examples
     of the 2027-01-02 code review must be refused, and so must kraneshares.com paths that a server may read as
     /product-json/ although the decoded path does not start with it (an encoded backslash, overlong UTF-8 such as
     %C0%AE, a %u escape, an invisible mark that a server may drop). Look-alike hosts that are not on the list must
     pass.
  b  Legitimate URLs. Every URL and URL template used by the fetch code must pass, and the returned URL must equal
     the input or an equivalent normalisation (changes are listed). URL literals found in the fetch code must pass or
     be refused by the do-not-fetch lists (never as an unsafe URL).
  c  Redirects through fake transports (a requests adapter and urllib handlers; no sockets). A redirect to a blocked
     target, written in each bypass form, is refused by get_checked(), by a guard_session() session and by
     urlopen_checked(). An allowed redirect is followed and the URL sent is the one check_fetch_allowed() returned. A
     Location with non-ASCII bytes (valid UTF-8 or not) or with a bracketed host that is not an IP address is never
     followed: all three guards raise DataTermsBlocked before requests or urllib read it themselves, and nothing is
     sent. get_checked() keeps the caller's and the session's response hooks.
  d  Static scan of src/ and experiments/ (without experiments/X1*, X2*, X3* and src/fetch_binance.py, which is
     listed separately). Every network call site must go through get_checked(), urlopen_checked(), wiki_get() or a
     hand-written loop that sends u = check_fetch_allowed(u) with allow_redirects=False. A short allowlist gives a
     reason for each exception.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import io
import re
import sys
import traceback
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
START = "https://www.cftc.gov/start"           # allowed first URL of the redirect tests (answered by a fake)
EVIL = "attacker.example"                       # a host on a reserved test domain, never on the do-not-fetch lists
VERBOSE = False


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def say(*a):
    print(*a, flush=True)


# ============================================================================ targets: what would really be sent
def _remove_dot_segments(path: str) -> str:
    """RFC 3986 section 5.2.4, written independently of data_terms."""
    out: list[str] = []
    inp = path
    while inp:
        if inp.startswith("../"):
            inp = inp[3:]
        elif inp.startswith("./"):
            inp = inp[2:]
        elif inp.startswith("/./"):
            inp = "/" + inp[3:]
        elif inp == "/.":
            inp = "/"
        elif inp.startswith("/../"):
            inp = "/" + inp[4:]
            if out:
                out.pop()
        elif inp == "/..":
            inp = "/"
            if out:
                out.pop()
        elif inp in (".", ".."):
            inp = ""
        else:
            m = re.match(r"/?[^/]*", inp)
            out.append(m.group(0))
            inp = inp[m.end():]
    return "".join(out)


def server_paths(path: str) -> set[str]:
    """Paths a server could act on: as sent and percent-decoded once, with dot segments removed and with '//'
    merged, in lower case."""
    out = set()
    for p in (path, unquote(path)):
        p = p if p.startswith("/") else "/" + p
        for q in (p, re.sub(r"/{2,}", "/", p)):
            out.add(_remove_dot_segments(q).lower() or "/")
    return out


def host_candidates(h: str) -> set[str]:
    """A host as a client or proxy could read it: lower case, brackets and trailing dots removed; also the part after
    the last '@' and the part before a backslash (conservative)."""
    h = (h or "").strip().lower()
    out = {h}
    out.add(h.rpartition("@")[2])
    out.add(h.split("\\")[0])
    return {x.strip("[]").rstrip(".") for x in out if x}


def prepared_target(prepared: str):
    """(hosts, paths) of a URL string as requests and urllib3 send it."""
    from urllib3.util import parse_url
    hosts, paths = set(), set()
    try:
        pu = parse_url(prepared)
        hosts |= host_candidates(pu.host or "")
        paths.add(pu.path or "/")
    except Exception:  # noqa: BLE001
        pass
    try:
        su = urlsplit(prepared)
        hosts |= host_candidates(su.hostname or "")
        paths.add(su.path or "/")                     # requests' path_url (the request line) comes from urlsplit
    except Exception:  # noqa: BLE001
        pass
    return hosts, paths


def requests_target(url: str):
    """What requests would send for `url`: (prepared URL, hosts, paths), or None if requests refuses to prepare it."""
    import requests
    try:
        p = requests.Request("GET", url).prepare().url
    except Exception:  # noqa: BLE001
        return None
    hosts, paths = prepared_target(p)
    return p, hosts, paths


def urllib_target(url: str):
    """(hosts, paths) that urllib.request would connect to and ask for."""
    import urllib.request
    try:
        req = urllib.request.Request(url)
    except Exception:  # noqa: BLE001
        return set(), set()
    hp = req.host or ""
    i, j = hp.rfind(":"), hp.rfind("]")
    h = hp[:i] if i > j else hp
    return host_candidates(h), {req.selector.split("?")[0] or "/"}


def blocked(DT, hosts, paths) -> bool:
    for h in hosts:
        if any(h == s or h.endswith("." + s) for s in DT.DO_NOT_FETCH):
            return True
        for s, (prefixes, _msg) in DT.DO_NOT_FETCH_PATHS.items():
            if h == s or h.endswith("." + s):
                if any(f.startswith(p.lower()) for q in paths for f in server_paths(q) for p in prefixes):
                    return True
    return False


def outcome(DT, url: str):
    """'pass' (with the returned URL), 'terms' (refused by the lists), 'unsafe' (refused as unsafe) or 'error'."""
    unsafe = getattr(DT, "DataTermsUnsafeURL", None)
    try:
        return "pass", DT.check_fetch_allowed(url)
    except DT.DataTermsBlocked as e:
        return ("unsafe" if unsafe is not None and isinstance(e, unsafe) else "terms"), str(e)
    except Exception as e:  # noqa: BLE001  (the old check raised ValueError for some forms: it did not pass)
        return "error", repr(e)


# ============================================================================ a. variant table
CYRILLIC = {"a": "\u0430", "e": "\u0435", "o": "\u043e", "c": "\u0441", "p": "\u0440", "x": "\u0445", "y": "\u0443",
            "i": "\u0456", "s": "\u0455"}
OTHER_LOOKALIKES = {"k": "\u212a", "s": "\u017f", "i": "\u0131", "f": "\u24d5", "n": "\u207f"}


def unicode_hosts(h: str) -> list[str]:
    out = ["".join(chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else c for c in h),       # fullwidth
           chr(ord(h[0]) + 0xFEE0) + h[1:]]
    for dot in ("\u3002", "\uff0e", "\uff61"):                                       # ideographic and other dots
        out.append(h.replace(".", dot))
    for table in (CYRILLIC, OTHER_LOOKALIKES):
        for a, b in table.items():
            if a in h:
                out.append(h.replace(a, b, 1))
    if "fi" in h:
        out.append(h.replace("fi", "\ufb01", 1))                                      # 'fi' ligature
    mid = len(h) // 2
    for ch in ("\u00ad", "\u200b", "\u200c", "\u200d", "\u2060", "\ufeff", "\u034f"):  # invisible characters
        out.append(h[:mid] + ch + h[mid:])
    out.append(h.replace("i", "\u0130", 1) if "i" in h else h + "\u0130")
    out.append("\U0001d41f" + h[1:])                                                  # mathematical bold first letter
    return out


def variants(host: str, path: str) -> list[tuple[str, str]]:
    """(family, url) for one blocked target; `path` starts with '/'."""
    import idna
    H, P, T = host, path, path.lstrip("/")
    out: list[tuple[str, str]] = []

    def add(fam, *urls):
        out.extend((fam, u) for u in urls)

    add("canonical", f"https://{H}{P}", f"http://{H}{P}")
    add("backslash", f"https://{H}\\x", f"https://{H}\\/../{T}", f"https://{H}\\{P}", f"https://{H}\\@{EVIL}{P}",
        f"https://{EVIL}\\@{H}{P}", f"https://{H}\\.{EVIL}{P}", f"https://{H}:443\\{P}", f"https://{H}\\\\{P}",
        f"https:\\\\{H}{P}", f"https:/\\{H}{P}", f"https://{H}{P}\\..\\x", f"https://{H}/x\\..\\{T}")
    for i, ch in enumerate(H):                                   # percent escapes at every position of the host
        add("pct_host", f"https://{H[:i]}%{ord(ch):02X}{H[i + 1:]}{P}", f"https://{H[:i]}%{ord(ch):02x}{H[i + 1:]}{P}")
    add("pct_host", "https://" + "".join(f"%{ord(c):02X}" for c in H) + P, f"https://{H.replace('.', '%2e')}{P}")
    for suf in (".", "..", "%2e", "%2E", ".%2e", "%2e%2e", "%2e.", ".:443", "%2e:443"):
        add("trailing_dot", f"https://{H}{suf}{P}")
    add("case", f"https://{H.upper()}{P}", "https://" + "".join(c.upper() if k % 2 else c for k, c in enumerate(H)) + P,
        f"HTTPS://{H}{P}", f"hTtPs://{H.title()}{P}")
    add("userinfo", f"https://user@{H}{P}", f"https://user:pw@{H}{P}", f"https://@{H}{P}", f"https://a@b@{H}{P}",
        f"https://{EVIL}:80@{H}{P}", f"https://{EVIL}@{H}{P}", f"https://%40@{H}{P}", f"https://u%3Ap@{H}{P}",
        f"https://{H}@{EVIL}{P}", f"https://{H}:443@{EVIL}{P}", f"https://{H}%40{EVIL}{P}")
    add("port", *(f"https://{H}:{p}{P}" for p in ("443", "8443", "0443", "", "65536", "99999999", "x")),
        f"http://{H}:80{P}")
    add("subdomain", f"https://www.{H}{P}", f"https://a.b.{H}{P}", f"https://www.{H}.{P}",
        f"https://WWW.{H.upper()}{P}",
        f"https://not{H}{P}", f"https://{H}.{EVIL}{P}", f"https://{H}x{P}", f"https://{H[:-1]}{P}",
        f"https://{H}-x.org{P}", f"https://x-{H}{P}", f"https://.{H}{P}", f"https://www..{H}{P}")
    for u in unicode_hosts(H):
        add("unicode", f"https://{u}{P}")
        try:
            add("idna", f"https://{idna.encode(u, uts46=True).decode()}{P}")
        except Exception:  # noqa: BLE001  (not encodable: requests refuses it as well)
            pass
    mid = len(H) // 2
    for ch in (" ", "\t", "\n", "\r", "\r\n", "\x00", "\x0b", "\x0c", "\x1f", "\x7f", "\x85", "\xa0", "\u1680",
               "\u2000", "\u2028", "\u2029", "\u200b", "\u200d", "\u2060", "\ufeff", "\u3000", "\xad"):
        add("whitespace_control", f"https://{H[:mid]}{ch}{H[mid:]}{P}", f"{ch}https://{H}{P}", f"https://{H}{P}{ch}",
            f"https://{H}{ch}{P}", f"https://{H}/{ch}{T}", f"https://{H}/{T[:3]}{ch}{T[3:]}", f"https://{ch}{H}{P}")
    add("path_slashes", f"https://{H}//{T}", f"https://{H}///{T}", f"https://{H}/.//{T}", f"https://{H}//./{T}")
    add("path_dot", f"https://{H}/./{T}", f"https://{H}/././{T}", f"https://{H}/.{P}")
    add("path_dotdot", f"https://{H}/x/../{T}", f"https://{H}/../{T}", f"https://{H}/x/y/../../{T}",
        f"https://{H}/../../{T}", f"https://{H}/x/..//{T}", f"https://{H}/x/y/..%2f..%2f{T}")
    for dd in ("%2e%2e", "%2E%2E", ".%2e", "%2e.", "%2E."):
        add("path_pct_dot", f"https://{H}/x/{dd}/{T}")
    add("path_pct_dot", f"https://{H}/%2e/{T}", f"https://{H}/x/%252e%252e/{T}", f"https://{H}/x/%2e%2e%2f{T}")
    add("path_pct_slash", f"https://{H}/x%2f..%2f{T}", f"https://{H}/%2f{T}", f"https://{H}/x%2F%2E%2E%2F{T}",
        f"https://{H}%2f{T}", f"https://{H}%2F..%2F{T}")
    add("path_pct_chars", f"https://{H}/" + "".join(f"%{ord(c):02X}" for c in T),
        f"https://{H}/%{ord(T[0]):02x}{T[1:]}", f"https://{H}/{T.replace('-', '%2d')}")
    add("path_case", f"https://{H}{P.upper()}",
        f"https://{H}" + "".join(c.upper() if k % 2 else c for k, c in enumerate(P)))
    add("path_params", f"https://{H}/.;/{T}", f"https://{H}/x;/../{T}", f"https://{H}{P};x=1", f"https://{H}/;x/../{T}")
    add("query_fragment", f"https://{H}#@{EVIL}{P}", f"https://{H}?@{EVIL}{P}", f"https://{EVIL}#@{H}{P}",
        f"https://{EVIL}?@{H}{P}", f"https://{H}{P}?x=1", f"https://{H}{P}#f", f"https://{H}/#/../{T}",
        f"https://{H}/?/../{T}", f"https://{H}?{P}", f"https://{H}#{P}")
    add("scheme", f"//{H}{P}", f"{H}{P}", f"https:{H}{P}", f"https:/{H}{P}", f"https:///{H}{P}", f"ftp://{H}{P}",
        f"HTTP://{H}{P}", f"https ://{H}{P}", f"file://{H}{P}", f"ws://{H}{P}")
    add("brackets", f"https://[{H}]{P}", f"https://{H}[x]{P}", f"https://[::1]@{H}{P}", f"https://{H}@[::1]{P}")
    return out


def targets(DT) -> list[tuple[str, str]]:
    out = [(h, "/data/x") for h in DT.DO_NOT_FETCH]
    for h, (prefixes, _m) in DT.DO_NOT_FETCH_PATHS.items():
        out += [(h, p.rstrip("/") + "/KWEB") for p in prefixes]
    return out


# The examples of the 2027-01-02 code review (they passed the earlier check); per host: 'https://<host>\x',
# 'https://<host>%2e/' and the first letter written as %XX
REVIEW_EXAMPLES = ["https://kraneshares.com\\/../product-json", "https://kranesh%61res.com/product-json",
                   "https://kraneshares.com%2e/product-json", "https://%66inance.yahoo.com/quote/SPY"]


def review_examples(DT) -> list[str]:
    out = list(REVIEW_EXAMPLES)
    for h in DT.DO_NOT_FETCH:
        out += [f"https://{h}\\x", f"https://{h}%2e/", f"https://%{ord(h[0]):02X}{h[1:]}/"]
    return out


# Paths that some servers read as /product-json/ (a backslash read as '/', overlong UTF-8 '.' and '/', IIS %u
# escapes, invisible marks such as U+FE0F or U+034F that a server may drop), from the verification of 2027-01-02.
# The guard must refuse each of them, as blocked or as unsafe.
SERVER_READS_EXAMPLES = [
    "https://kraneshares.com/%5Cproduct-json/kweb", "https://kraneshares.com/x/..%5Cproduct-json/",
    "https://kraneshares.com/x/%2e%2e%5cproduct-json", "https://kraneshares.com/x/%C0%AE%C0%AE/product-json/",
    "https://kraneshares.com/x/%252e%252e%255cproduct-json", "https://kraneshares.com/x%C0%AF..%C0%AFproduct-json",
    "https://kraneshares.com/x/%u002e%u002e/product-json", "https://kraneshares.com/%E0%80%AEx/../product-json",
    "https://kraneshares.com/product-j%EF%B8%8Fson/", "https://kraneshares.com/pro%CD%8Fduct-json",
    "https://kraneshares.com/product-js\u034fon/kweb", "https://www.kraneshares.com/product-j%CD%8F%%373on/",
]


LOOKALIKES_THAT_PASS = [
    "https://notkraneshares.com/product-json/KWEB", f"https://kraneshares.com.{EVIL}/product-json/KWEB",
    "https://kraneshares.co/product-json/KWEB", f"https://kraneshares.com@{EVIL}/product-json/KWEB",
    "https://kraneshares.com/robots.txt", "https://kraneshares.com/product/kweb", "https://www.kraneshares.com/etf/kweb/",
    "https://kraneshares.com/products-json", f"https://finance.yahoo.com.{EVIL}/x", "https://notfinance.yahoo.com/x",
    "https://myfinra.org/x", f"https://finra.org.{EVIL}/x", f"https://{EVIL}#@finance.yahoo.com/x",
    f"https://{EVIL}?@theocc.com/x", f"https://finance.yahoo.com@{EVIL}/x",
    "https://kraneshares.com/etf/kweb/?q=caf%C3%A9",
]


def _urllib_sends_blocked(DT, url: str) -> bool:
    """True if urlopen_checked(url) would ask urllib for a blocked host or path (fake transport, no socket)."""
    if not hasattr(DT, "urlopen_checked"):
        return False
    sent: list[str] = []
    try:
        DT.urlopen_checked(url, timeout=5, handlers=_urllib_handlers(lambda u: (200, b""), sent)).close()
    except DT.DataTermsBlocked:
        return False
    except Exception:  # noqa: BLE001  (urllib refusing the URL on its own: nothing is sent)
        pass
    return any(blocked(DT, *urllib_target(u)) for u in sent)


def group_a(DT, base=None) -> bool:
    rows = []
    for host, path in targets(DT):
        rows += variants(host, path)
    n_block = n_unprepared = 0
    leaks, base_leaks, fam_leaks, open_unprepared, sent_leaks = [], [], {}, [], []
    for fam, url in rows:
        o = outcome(DT, url)
        if o[0] == "pass":
            # what is really sent: requests prepares the returned URL again (it must not change), and
            # urlopen_checked() is run end to end with a fake transport
            t2 = requests_target(o[1])
            if t2 is None or t2[0] != o[1] or blocked(DT, t2[1], t2[2]) or _urllib_sends_blocked(DT, url):
                sent_leaks.append((fam, url, o[1]))
        t = requests_target(url)
        if t is None:
            n_unprepared += 1
            if o[0] == "pass":                     # fail closed: a URL requests cannot prepare is never passed
                open_unprepared.append((fam, url))
            continue
        if not blocked(DT, t[1], t[2]):
            continue
        n_block += 1
        if o[0] == "pass":
            leaks.append((fam, url, t[0]))
        if base is not None and outcome(base, url)[0] == "pass":
            base_leaks.append((fam, url, t[0]))
            fam_leaks[fam] = fam_leaks.get(fam, 0) + 1
    bad_lookalikes = [(u, outcome(DT, u)) for u in LOOKALIKES_THAT_PASS if outcome(DT, u)[0] != "pass"]
    rev = review_examples(DT)
    rev_pass = [u for u in rev if outcome(DT, u)[0] == "pass"]
    say(f"  a: the review's examples (4 URLs, and 3 forms for each of the {len(DT.DO_NOT_FETCH)} hosts): "
        f"{len(rev) - len(rev_pass)}/{len(rev)} refused" + (
            f"; the baseline module refused {sum(1 for u in rev if outcome(base, u)[0] != 'pass')}"
            if base is not None else ""))
    for u in rev_pass:
        say(f"     REVIEW EXAMPLE PASSES {u!r}")
    leaks = leaks + [("review", u, "") for u in rev_pass]
    srv_pass = [u for u in SERVER_READS_EXAMPLES if outcome(DT, u)[0] == "pass"]
    say(f"  a: paths a server may read as /product-json/ (encoded backslash, overlong UTF-8, %u escapes, marks): "
        f"{len(SERVER_READS_EXAMPLES) - len(srv_pass)}/{len(SERVER_READS_EXAMPLES)} refused" + (
            f"; the baseline module refused {sum(1 for u in SERVER_READS_EXAMPLES if outcome(base, u)[0] != 'pass')}"
            if base is not None else ""))
    for u in srv_pass:
        say(f"     SERVER-READ EXAMPLE PASSES {u!r}")
    leaks = leaks + [("server_reads", u, "") for u in srv_pass]
    say(f"  a: {len(rows)} variants for {len(targets(DT))} blocked targets; {n_block} would reach a blocked host or "
        f"path through requests; {n_unprepared} cannot be prepared by requests")
    say(f"  a: variants that pass check_fetch_allowed() although requests would send them to a blocked target: "
        f"{len(leaks)} (must be 0)")
    for fam, url, p in leaks[:40]:
        say(f"     LEAK [{fam}] {url!r} -> {p!r}")
    say(f"  a: passed variants whose returned URL would itself reach a blocked target (requests or urllib) or change "
        f"when requests prepares it again: {len(sent_leaks)}; variants requests cannot prepare that still pass: "
        f"{len(open_unprepared)} (both must be 0)")
    for fam, url, p in sent_leaks[:20]:
        say(f"     RETURNED URL LEAK [{fam}] {url!r} -> {p!r}")
    for fam, url in open_unprepared[:20]:
        say(f"     NOT FAIL-CLOSED [{fam}] {url!r}")
    leaks = leaks + sent_leaks + [(f, u, "") for f, u in open_unprepared]
    if base is not None:
        say(f"  a: the same count for the baseline module: {len(base_leaks)} (the review counted 172 with its own "
            "table)")
        say(f"     by family: {dict(sorted(fam_leaks.items()))}")
        for fam, url, p in base_leaks[:6]:
            say(f"     baseline leak example [{fam}] {url!r} -> {p!r}")
    say(f"  a: look-alike hosts that must pass: {len(LOOKALIKES_THAT_PASS) - len(bad_lookalikes)}/"
        f"{len(LOOKALIKES_THAT_PASS)} pass")
    for u, o in bad_lookalikes:
        say(f"     WRONGLY REFUSED {u!r}: {o[1][:140]}")
    return not leaks and not bad_lookalikes and n_block > 0


# ============================================================================ b. legitimate URLs
WIKI_API = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/{project}/all-access/user/{title}/daily/"
            "{start}/{end}")
LEGIT = [
    # (file that fetches it, URL with sample values in the template's placeholders)
    ("src/fetch_cboe_indices.py", "https://cdn-api.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"),
    ("src/fetch_cboe_indices.py", "https://cdn-api.cboe.com/api/global/us_indices/daily_prices/VIX1D_History.csv"),
    ("src/fetch_cboe_putcall.py", "https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/totalpc.csv"),
    ("src/fetch_cboe_putcall.py", "https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/pcratioarchive.csv"),
    ("src/fetch_cboe_putcall.py", "https://cdn.cboe.com/data/us/options/market_statistics/daily/2026-12-30_daily_options"),
    ("src/fetch_squeezemetrics.py", "https://squeezemetrics.com/monitor/static/DIX.csv"),
    ("src/fetch_cftc_cot.py", "https://www.cftc.gov/files/dea/history/deacot1986_2016.zip"),
    ("src/fetch_cftc_cot.py", "https://www.cftc.gov/files/dea/history/deacot2026.zip"),
    ("src/fetch_cftc_cot.py", "https://www.cftc.gov/files/dea/history/fut_disagg_txt_hist_2006_2016.zip"),
    ("src/fetch_cftc_cot.py", "https://www.cftc.gov/files/dea/history/com_fin_txt_2026.zip"),
    ("src/fetch_wiki_pageviews.py", WIKI_API.format(project="en.wikipedia.org", title=quote("Tesla,_Inc.", safe=""),
                                                    start="20150701", end="20261231")),
    ("src/fetch_wiki_pageviews.py", WIKI_API.format(project="en.wikipedia.org", title=quote("S&P_500", safe=""),
                                                    start="20261201", end="20261231")),
    ("src/fetch_wiki_pageviews.py", WIKI_API.format(project="en.wikipedia.org",
                                                    title=quote("Strategy_(company)", safe=""),
                                                    start="20150701", end="20261231")),
    ("src/fetch_etf_issuers.py", "https://accounts.profunds.com/etfdata/historical_nav.csv"),
    ("src/fetch_etf_issuers.py", "https://accounts.profunds.com/etfdata/etf_splits.csv"),
    ("src/fetch_etf_issuers.py", "https://www.ssga.com/library-content/products/fund-data/etfs/us/spdr-product-data-us-en.xlsx"),
    ("src/fetch_etf_issuers.py", "https://www.ssga.com/library-content/products/fund-data/etfs/us/navhist-us-en-spy.xlsx"),
    ("src/fetch_etf_issuers.py", "https://www.vaneck.com/us/en/investments/semiconductor-etf-smh/downloads/fundhistoprices/"),
    ("src/fetch_etf_issuers.py", "https://www.direxion.com/holdings/SOXL.csv"),
    ("src/build_yahoo.py", "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"),
    ("src/build_yahoo.py", "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies"),
    ("src/build_yahoo.py", "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies"),
    ("experiments/N1_fetch_aum.py", "https://accounts.profunds.com/etfdata/ByFund/TQQQ-historical_nav.csv"),
    ("experiments/N1_fetch_aum.py", "https://data.sec.gov/submissions/CIK0001424958.json"),
    ("experiments/N1_fetch_aum.py", "https://data.sec.gov/submissions/CIK0001424958-submissions-001.json"),
    ("experiments/N1_fetch_aum.py", "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=S000012345"
                                    "&type=NPORT-P&dateb=&owner=include&count=100&output=atom"),
    ("experiments/N1_fetch_aum.py", "https://www.sec.gov/Archives/edgar/data/1424958/000119312520088772/d904715d497.htm"),
    ("experiments/N1_fetch_aum.py", "https://www.sec.gov/files/company_tickers_mf.json"),
    ("experiments/N1_fetch_aum.py", "https://www.sec.gov/Archives/edgar/data/1424958/000175272424000001/primary_doc.xml"),
    ("experiments/N5_lib.py", "https://cdn.cboe.com/resources/futures/archive/volume-and-price/CFE_F13_VX.csv"),
    ("experiments/N5_lib.py", "https://cdn.cboe.com/data/us/futures/market_statistics/historical_data/VX/VX_2026-12-16.csv"),
    ("experiments/N7_crypto_to_gated_equities.py",
     "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/5m/BTCUSDT-5m-2017-08.zip"),
    ("experiments/N7_crypto_to_gated_equities.py",
     "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/5m/BTCUSDT-5m-2017-08.zip.CHECKSUM"),
    ("experiments/N7_crypto_to_gated_equities.py",
     "https://data.binance.vision/data/spot/daily/klines/BTCUSDT/5m/BTCUSDT-5m-2026-12-01.zip"),
    ("experiments/N12V_verify.py", "https://www.bitstamp.net/api/v2/ohlc/btcusd/?step=3600&limit=1000&start=1409529600"),
    ("experiments/R5_fomc_retarded_propagator.py", "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"),
    ("experiments/R5_fomc_retarded_propagator.py", "https://www.federalreserve.gov/monetarypolicy/fomchistorical2019.htm"),
    ("experiments/D2V_data_check.py", "https://squeezemetrics.com/monitor/terms"),
    ("experiments/D2V_data_check.py", "https://squeezemetrics.com/monitor/docs"),
    ("experiments/D2V_data_check.py", "https://squeezemetrics.com/robots.txt"),
    ("experiments/D2V_data_check.py", "https://www.cboe.com/terms/"),
    ("experiments/D2V_data_check.py", "https://www.cboe.com/robots.txt"),
    ("experiments/D3V_data_check.py", "https://publicreporting.cftc.gov/resource/6dca-aqww.json"),
    ("experiments/D3V_data_check.py", "https://www.cftc.gov/sites/default/files/files/dea/cotarchives/2006/futures/"
                                      "deacmelf010306.htm"),
    ("experiments/D3V_data_check.py", "https://www.cftc.gov/MarketReports/CommitmentsofTraders/HistoricalViewable/cot123026"),
    ("experiments/D3V_data_check.py", "https://www.cftc.gov/MarketReports/CommitmentsofTraders/HistoricalSpecialAnnouncements/"
                                      "index.htm"),
    ("experiments/D3V_data_check.py", "https://www.cftc.gov/idc/groups/public/@commitmentsoftraders/documents/file/"
                                      "tfmexplanatorynotes.pdf"),
    ("experiments/D3V_data_check.py", "https://www.cftc.gov/PressRoom/PressReleases/5857-10"),
    ("experiments/D3V_data_check.py", "https://www.cftc.gov/WebPolicy/index.htm"),
    ("experiments/D3V_data_check.py", "https://publicreporting.cftc.gov/robots.txt"),
    ("experiments/D3V_data_check.py", "https://foundation.wikimedia.org/wiki/Policy:Wikimedia_Foundation_User-Agent_Policy"),
    ("experiments/D3V_data_check.py", "https://www.mediawiki.org/wiki/Wikimedia_APIs/Rate_limits"),
    ("experiments/D3V_data_check.py", "https://dumps.wikimedia.org/legal.html"),
    ("experiments/D3V_data_check.py", "https://mondovisione.com/robots.txt"),
    ("experiments/D5V_data_check.py", "https://www.dukascopy.com/robots.txt"),
    ("experiments/D5V_data_check.py", "https://www.dukascopy.com/swiss/english/legal-pages/terms-of-use/"),
    ("experiments/D5V_data_check.py", "https://registry.npmjs.org/dukascopy-node/-/dukascopy-node-1.40.0.tgz"),
    ("experiments/D5V_data_check.py", "https://support.tickstory.com/viewtopic.php?p=8373"),
    ("experiments/D1V_data_check.py", "https://www.ssga.com/robots.txt"),
    ("experiments/D1V_data_check.py", "https://www.vaneck.com/us/en/legal/"),
    ("experiments/D1V_data_check.py", "https://www.direxion.com/sitemap.xml"),
    ("experiments/D1V_data_check.py", "https://kraneshares.com/robots.txt"),
]
# URLs in the code that must be refused by the do-not-fetch lists (and never sent)
EXPECTED_TERMS_REFUSALS = [
    "https://www.theocc.com/robots.txt", "https://www.theocc.com/specialpages/legal/terms-and-conditions",
    "https://www.finra.org/terms-of-use", "https://developer.finra.org/docs", "https://cdn.finra.org/equity/x.txt",
    "https://datafeed.dukascopy.com/robots.txt", "https://www.blackrock.com/corporate/compliance/terms-and-conditions",
    "https://www.invesco.com/us/en/resources/terms-of-use.html", "https://api.spdrgoldshares.com/robots.txt",
    "https://graniteshares.com/terms-and-conditions/", "https://www.rexshares.com/robots.txt",
    "https://www.tradretfs.com/termsandconditions", "https://www.uscfinvestments.com/terms-of-use",
    "https://query1.finance.yahoo.com/v8/finance/chart/SPY", "https://api.nasdaq.com/api/quote/SPY/info",
    "https://api.exchange.coinbase.com/products/BTC-USD/candles", "https://www.grayscale.com/",
    "https://kraneshares.com/product-json/?pid=477",
]


def _equivalent(DT, a: str, b: str) -> bool:
    sa, sb = urlsplit(a), urlsplit(b)
    rq = DT._requote

    def norm(s):
        return (s.scheme.lower(), (s.hostname or "").lower().rstrip("."), s.port, rq(s.path or "/"), rq(s.query),
                s.fragment)
    return norm(sa) == norm(sb)


def code_url_literals(files):
    """(file, line, url) for plain URL string constants in code (docstrings, parts of f-strings and this test's own
    bypass variants left out)."""
    out = []
    for f in files:
        if f.name == "selftest_data_terms.py":
            continue
        try:
            tree = ast.parse(f.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        doc_ids = {id(v) for node in ast.walk(tree) if isinstance(node, ast.JoinedStr) for v in node.values}
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                    doc_ids.add(id(first.value))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids
                    and re.fullmatch(r"https?://[^\s\"'<>{}]+", node.value)):
                out.append((f, node.lineno, node.value))
    return out


def group_b(DT, files) -> bool:
    ok = True
    changed = []
    for src, url in LEGIT:
        o = outcome(DT, url)
        if o[0] != "pass":
            ok = False
            say(f"     REFUSED legitimate URL ({src}): {url} -> {o[1][:160]}")
        elif o[1] != url:
            changed.append((src, url, o[1], _equivalent(DT, url, o[1])))
    with_params = DT.url_with_params("https://publicreporting.cftc.gov/resource/6dca-aqww.json",
                                     {"$where": "report_date_as_yyyy_mm_dd = '2026-12-29T00:00:00.000'",
                                      "$limit": "50000"})
    o = outcome(DT, with_params)
    if o[0] != "pass" or o[1] != with_params:
        ok = False
        say(f"     url_with_params result does not pass unchanged: {with_params} -> {o}")
    for src, url, got, eq in changed:
        if not eq:
            ok = False
        say(f"     changed{' (equivalent)' if eq else ' (NOT equivalent)'} ({src}): {url} -> {got}")
    wrong_refusals = []
    for url in EXPECTED_TERMS_REFUSALS:
        o = outcome(DT, url)
        if o[0] != "terms":
            wrong_refusals.append((url, o))
    for url, o in wrong_refusals:
        ok = False
        say(f"     EXPECTED a do-not-fetch refusal: {url} -> {o[0]} {o[1][:120]}")
    lits = code_url_literals(files)
    counts = {"pass": 0, "terms": 0, "unsafe": 0, "error": 0}
    for f, line, url in lits:
        o = outcome(DT, url)
        counts[o[0]] += 1
        if o[0] in ("unsafe", "error"):
            ok = False
            say(f"     URL literal refused as unsafe: {f.relative_to(ROOT)}:{line}: {url!r}: {o[1][:140]}")
        elif VERBOSE and o[0] == "terms":
            say(f"     literal on the do-not-fetch lists: {f.relative_to(ROOT)}:{line}: {url}")
    say(f"  b: {len(LEGIT)} legitimate fetch URLs and templates: "
        f"{sum(1 for s, u in LEGIT if outcome(DT, u)[0] == 'pass')} pass; {len(changed)} come back changed "
        f"({sum(1 for c in changed if c[3])} of them equivalent); {len(EXPECTED_TERMS_REFUSALS)} do-not-fetch URLs: "
        f"{len(EXPECTED_TERMS_REFUSALS) - len(wrong_refusals)} refused by the lists")
    say(f"  b: {len(lits)} URL literals in the scanned code: {counts['pass']} pass, {counts['terms']} refused by the "
        f"do-not-fetch lists, {counts['unsafe'] + counts['error']} refused as unsafe (must be 0)")
    return ok


# ============================================================================ c. redirects through fake transports
def _location_variants(DT) -> list[tuple[str, str]]:
    """Location header values (as http.client would hand them over) for the redirect tests."""
    out = []
    for host, path in targets(DT):
        for fam, url in variants(host, path):
            if "\r" in url or "\n" in url:
                continue                         # cannot be part of a header line
            out.append((fam, url))
    extra = [("relative", "/product-json/KWEB"), ("relative", "../product-json/KWEB"),
             ("scheme_relative", "//finance.yahoo.com/x"), ("scheme_relative", "//kraneshares.com/product-json/x"),
             ("scheme_relative", "///finance.yahoo.com/x"), ("relative", "/%2e%2e/product-json")]
    return out + extra


def _as_header_text(s: str) -> str:
    """The str http.client produces from the header bytes: latin-1 as is, anything else sent as UTF-8 bytes."""
    try:
        return s.encode("latin-1").decode("latin-1")
    except UnicodeEncodeError:
        return s.encode("utf-8").decode("latin-1")


class _FakeReqAdapterFactory:
    """Builds requests sessions whose transport is a routing function; no socket is opened."""

    def __init__(self):
        import requests
        from requests.adapters import BaseAdapter
        from requests.structures import CaseInsensitiveDict

        class FakeAdapter(BaseAdapter):
            def __init__(self, route):
                super().__init__()
                self.route, self.sent = route, []

            def send(self, request, stream=False, timeout=None, verify=True, cert=None, proxies=None):
                self.sent.append((request.method, request.url, request.body))
                status, headers = self.route(request.url)
                r = requests.Response()
                r.status_code, r.reason, r.url, r.request = status, "fake", request.url, request
                r.headers = CaseInsensitiveDict(headers)
                r.raw = io.BytesIO(b"fake body")
                r.encoding = "utf-8"
                return r

            def close(self):
                pass
        self.requests, self.Adapter = requests, FakeAdapter

    def session(self, route, guard=None):
        s = self.requests.Session()
        s.trust_env = False                      # no proxies or netrc from the environment
        ad = self.Adapter(route)
        s.mount("http://", ad)
        s.mount("https://", ad)
        if guard is not None:
            guard(s)
        return s, ad


def _urllib_handlers(route, sent):
    """urllib handlers answering from a routing function (route(url) -> (status, raw header bytes)); no socket."""
    import http.client
    import urllib.request
    import urllib.response

    def answer(req):
        sent.append(req.full_url)
        status, raw = route(req.full_url)
        msg = http.client.parse_headers(io.BytesIO(raw + b"\r\n"))
        resp = urllib.response.addinfourl(io.BytesIO(b"fake body"), msg, req.full_url, status)
        resp.msg = "fake"
        return resp

    class FakeHTTP(urllib.request.HTTPHandler):
        def http_open(self, req):
            return answer(req)

    class FakeHTTPS(urllib.request.HTTPSHandler):
        def https_open(self, req):
            return answer(req)
    return [urllib.request.ProxyHandler({}), FakeHTTP(), FakeHTTPS()]


def _redirect_case_requests(DT, fac, loc_text, mode):
    """Follow START -> 302 Location: loc_text. mode 'plain' (no guard, automatic redirects: what requests does),
    'get_checked' or 'guard_session'. Returns (raised DataTermsBlocked, other error, URLs sent after START)."""
    def route(url):
        return (302, {"Location": loc_text}) if url == START else (200, {})
    guard = DT.guard_session if mode == "guard_session" else None
    s, ad = fac.session(route, guard)
    raised, err = False, None
    try:
        if mode == "get_checked":
            DT.get_checked(s, START, timeout=5)
        else:
            s.get(START, timeout=5)
    except DT.DataTermsBlocked:
        raised = True
    except Exception as e:  # noqa: BLE001  (requests refusing a URL on its own, too many redirects, ...)
        err = repr(e)[:120]
    return raised, err, [u for _m, u, _b in ad.sent[1:]]


def _redirect_case_urllib(DT, loc_text, guarded):
    import urllib.request
    raw = b"Location: " + loc_text.encode("latin-1")

    def route(url):
        return (302, raw) if url == START else (200, b"Content-Type: text/plain")
    sent: list[str] = []
    handlers = _urllib_handlers(route, sent)
    raised, err = False, None
    try:
        if guarded:
            DT.urlopen_checked(START, timeout=5, handlers=handlers).close()
        else:
            urllib.request.build_opener(*handlers).open(START, timeout=5).close()
    except DT.DataTermsBlocked:
        raised = True
    except Exception as e:  # noqa: BLE001
        err = repr(e)[:120]
    return raised, err, sent[1:]


def group_c(DT, base=None) -> bool:
    fac = _FakeReqAdapterFactory()
    locs = _location_variants(DT)
    fails: list[str] = []
    n_gt_blocked_req = n_gt_blocked_url = 0
    base_leaks = 0
    for fam, loc in locs:
        text = _as_header_text(loc)
        # requests: what would be requested without a guard (ground truth), then the two guarded ways
        _r, _e, gt = _redirect_case_requests(DT, fac, text, "plain")
        gt_blocked = any(blocked(DT, *prepared_target(u)) for u in gt)
        n_gt_blocked_req += gt_blocked
        for mode in ("get_checked", "guard_session"):
            raised, err, sent = _redirect_case_requests(DT, fac, text, mode)
            leak = [u for u in sent if blocked(DT, *prepared_target(u))]
            if leak:
                fails.append(f"{mode} sent a blocked target for [{fam}] Location {loc!r}: {leak}")
            if gt_blocked and not raised:
                fails.append(f"{mode} did not refuse [{fam}] Location {loc!r} (requests would follow {gt}); "
                             f"error: {err}")
            if base is not None:
                _br, _be, bsent = _redirect_case_requests(base, fac, text, mode)
                base_leaks += any(blocked(DT, *prepared_target(u)) for u in bsent)
        # urllib
        _r, _e, gtu = _redirect_case_urllib(DT, text, guarded=False)
        gtu_blocked = any(blocked(DT, *urllib_target(u)) for u in gtu)
        n_gt_blocked_url += gtu_blocked
        raised, err, sent = _redirect_case_urllib(DT, text, guarded=True)
        leak = [u for u in sent if blocked(DT, *urllib_target(u))]
        if leak:
            fails.append(f"urlopen_checked sent a blocked target for [{fam}] Location {loc!r}: {leak}")
        if gtu_blocked and not raised:
            fails.append(f"urlopen_checked did not refuse [{fam}] Location {loc!r} (urllib would follow {gtu}); "
                         f"error: {err}")
    say(f"  c: {len(locs)} redirect Locations; requests alone would follow {n_gt_blocked_req} of them to a blocked "
        f"target and urllib alone {n_gt_blocked_url}; refusals missing or blocked targets sent: {len(fails)} "
        "(must be 0)")
    if base is not None:
        say(f"  c: baseline module: redirects to a blocked target actually sent by get_checked or guard_session: "
            f"{base_leaks}")
    # the review's end-to-end example: a 302 from www.cftc.gov to https://%66inance.yahoo.com/quote
    rx = "https://%66inance.yahoo.com/quote"
    for mode in ("get_checked", "guard_session"):
        raised, err, sent = _redirect_case_requests(DT, fac, rx, mode)
        if not raised or sent:
            fails.append(f"{mode}: the review's redirect example was not refused ({err}, sent {sent})")
    raised, err, sent = _redirect_case_urllib(DT, rx, guarded=True)
    if not raised or sent:
        fails.append(f"urlopen_checked: the review's redirect example was not refused ({err}, sent {sent})")
    # allowed redirect: followed, and the URL sent is the one check_fetch_allowed() returned
    loc = "HTTPS://Example.ORG/a/./b/../c?x=1"
    want = DT.check_fetch_allowed("HTTPS://Example.ORG/a/./b/../c?x=1")

    def route_ok(url):
        return (302, {"Location": loc}) if url == START else (200, {})
    s, ad = fac.session(route_ok)
    r = DT.get_checked(s, START, timeout=5)
    if [u for _m, u, _b in ad.sent] != [START, want] or r.url != want or r.status_code != 200:
        fails.append(f"get_checked allowed redirect: sent {ad.sent}, final {r.url}, want {want}")
    s, ad = fac.session(route_ok, DT.guard_session)
    r = s.get(START, timeout=5)
    if r.status_code != 200 or len(ad.sent) != 2:
        fails.append(f"guard_session allowed redirect not followed: {ad.sent}")
    # relative and scheme-relative Locations, 303 after POST, params, too many redirects
    for loc_rel, want_rel in (("/next?x=1", "https://www.cftc.gov/next?x=1"),
                              ("//www.cftc.gov/p", "https://www.cftc.gov/p"),
                              ("../q", "https://www.cftc.gov/q")):
        s, ad = fac.session(lambda url, L=loc_rel: (302, {"Location": L}) if url == START else (200, {}))
        r = DT.get_checked(s, START, timeout=5)
        if ad.sent[-1][1] != want_rel:
            fails.append(f"relative Location {loc_rel!r}: sent {ad.sent[-1][1]!r}, want {want_rel!r}")
    s, ad = fac.session(lambda url: (303, {"Location": "/done"}) if url == START else (200, {}))
    DT.get_checked(s, START, method="POST", data=b"a=1", headers={"Content-Type": "text/plain"}, timeout=5)
    if ad.sent[1][0] != "GET" or ad.sent[1][2] is not None:
        fails.append(f"303 after POST should become a GET without body: {ad.sent}")
    s, ad = fac.session(lambda url: (302, {"Location": "https://www.cftc.gov/other"}) if url.startswith(START + "?")
                        else (200, {}))
    DT.get_checked(s, START, params={"a": "1 2", "b": "x/y"}, timeout=5)
    if ad.sent[0][1] != "https://www.cftc.gov/start?a=1+2&b=x%2Fy" or ad.sent[1][1] != "https://www.cftc.gov/other":
        fails.append(f"params: sent {ad.sent}")
    s, ad = fac.session(lambda url: (302, {"Location": url + "x"}))
    try:
        DT.get_checked(s, START, max_hops=3, timeout=5)
        fails.append("a redirect loop did not stop")
    except RuntimeError as e:
        if isinstance(e, DT.DataTermsBlocked) or len(ad.sent) != 4:
            fails.append(f"redirect loop: {e!r}, {len(ad.sent)} requests")
    # Locations that requests or urllib cannot read themselves: non-ASCII bytes (valid UTF-8 or not, in the path or
    # in the host) and a bracketed host that is not an IP address. requests reads the Location right after the
    # response hooks, even with allow_redirects=False, and raises UnicodeDecodeError or ValueError there; urllib
    # raises ValueError. All three guards must raise DataTermsBlocked first, and nothing may be sent.
    for text in (_as_header_text("https://example.org/caf\u00e9"), _as_header_text("https://example.org/caf\u0107"),
                 _as_header_text("https://ex\u0430mple.org/x"), _as_header_text("https://finance.yahoo.com\u3002/x"),
                 "//[finance.yahoo.com]/", "https://[v1.invesco.com]/x", "https://[example.org]/x", "//[::1/x"):
        for mode in ("get_checked", "guard_session"):
            raised, err, sent = _redirect_case_requests(DT, fac, text, mode)
            if sent or not raised:
                fails.append(f"{mode}: the Location {text!r} was not refused with DataTermsBlocked ({err}, "
                             f"sent {sent})")
        raised, err, sent = _redirect_case_urllib(DT, text, guarded=True)
        if not raised or sent:
            fails.append(f"urlopen_checked: the Location {text!r} was not refused with DataTermsBlocked ({err}, "
                         f"sent {sent})")
    # get_checked() keeps the caller's and the session's response hooks (in requests a request-level list of
    # response hooks replaces the session's)
    seen: list[str] = []
    s, ad = fac.session(route_ok)
    s.hooks["response"].append(lambda r, *a, **k: seen.append("session"))
    DT.get_checked(s, START, hooks={"response": [lambda r, *a, **k: seen.append("call")]}, timeout=5)
    if seen != ["call", "session", "call", "session"] or len(ad.sent) != 2:
        fails.append(f"get_checked did not run the caller's and the session's response hooks once per response: "
                     f"{seen}, sent {ad.sent}")
    # urllib: allowed redirect, then a Request object is updated in place and keeps its headers
    import urllib.request
    sent: list[str] = []
    hs = _urllib_handlers(lambda url: (302, b"Location: " + loc.encode()) if url == START else (200, b""), sent)
    DT.urlopen_checked(START, timeout=5, handlers=hs).close()
    if sent != [START, want]:
        fails.append(f"urlopen_checked allowed redirect: sent {sent}, want {[START, want]}")
    sent2: list[str] = []
    req = urllib.request.Request("HTTPS://WWW.CFTC.GOV/a/../b", headers={"User-Agent": "research-script/1.0"})
    DT.urlopen_checked(req, timeout=5, handlers=_urllib_handlers(lambda url: (200, b""), sent2)).close()
    if sent2 != ["https://www.cftc.gov/b"] or req.get_header("User-agent") != "research-script/1.0":
        fails.append(f"urlopen_checked with a Request object: sent {sent2}")
    for f in fails[:40]:
        say(f"     {f}")
    return not fails


# ============================================================================ d. static scan of the fetch code
SESSION_METHODS = {"get", "post", "put", "patch", "delete", "head", "options", "request", "send"}
DIRECT = {"requests.get", "requests.post", "requests.put", "requests.patch", "requests.delete", "requests.head",
          "requests.options", "requests.request", "requests.api.request", "requests.api.get", "urllib.request.urlopen",
          "urllib.request.urlretrieve", "urlopen", "urlretrieve", "urllib3.request", "urllib3.PoolManager",
          "urllib3.ProxyManager", "urllib3.HTTPConnectionPool", "urllib3.HTTPSConnectionPool",
          "urllib3.connection_from_url", "urllib3.poolmanager.PoolManager", "http.client.HTTPConnection",
          "http.client.HTTPSConnection", "socket.create_connection", "socket.socket", "socket.getaddrinfo",
          "ftplib.FTP", "ftplib.FTP_TLS", "smtplib.SMTP", "telnetlib.Telnet", "webbrowser.open"}
DIRECT_PREFIXES = ("httpx.", "aiohttp.", "yfinance.", "pandas_datareader.", "websocket.", "websockets.", "pycurl.",
                   "tornado.httpclient.", "treq.", "grequests.")
GUARD_NAMES = {"get_checked", "urlopen_checked", "wiki_get"}
GUARD_IMPLEMENTATION = {("src/data_terms.py", "get_checked"), ("src/data_terms.py", "urlopen_checked")}
READERS = ("read_csv", "read_html", "read_json", "read_excel", "read_parquet", "read_table", "read_xml", "read_fwf",
           "read_pickle", "read_feather", "read_sas", "read_stata", "read_spss", "read_orc")
# (file, function, call text) -> reason
ALLOWLIST = {
    ("src/selftest_data_terms.py", "_redirect_case_requests", "s.get"):
        "this self-test: a session whose transport is a fake adapter (no socket), used as the unguarded baseline and "
        "for the guard_session() case",
    ("src/selftest_data_terms.py", "group_c", "s.get"):
        "this self-test: a guard_session() session whose transport is a fake adapter (no socket)",
    ("src/selftest_data_terms.py", "_redirect_case_urllib", "urllib.request.build_opener(...).open"):
        "this self-test: an opener whose handlers are fakes (no socket), used as the unguarded urllib baseline",
}
SKIP = re.compile(r"^(experiments/X[123][^/]*|src/fetch_binance\.py)$")


def dotted(node) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return dotted(node.value) + "." + node.attr
    if isinstance(node, ast.Call):
        return dotted(node.func) + "(...)"
    return "?"


def _aliases(tree) -> dict:
    """Local name -> module path, from 'import x as y' and 'from x import y [as z]'."""
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname:
                    out[a.asname] = a.name
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for a in node.names:
                out[a.asname or a.name] = node.module + "." + a.name
    return out


def _resolve(d: str, aliases: dict) -> str:
    head, _, rest = d.partition(".")
    return aliases[head] + ("." + rest if rest else "") if head in aliases else d


class _FileScan:
    def __init__(self, tree):
        self.tree = tree
        self.aliases = _aliases(tree)
        self.factories: set[str] = set()         # local functions that return a new requests session
        self.properties: set[str] = set()        # such functions used as @property: self.<name> is a session
        for _ in range(2):
            for f, _c in _functions(tree):
                local = set()
                for node in _own_nodes(f):
                    if isinstance(node, ast.Assign) and self.is_session_ctor(node.value):
                        local |= {dotted(t) for t in node.targets}
                    if isinstance(node, ast.Return) and node.value is not None and (
                            self.is_session_ctor(node.value) or dotted(node.value) in local):
                        self.factories.add(f.name)
                if f.returns is not None and re.search(r"(^|\.)Session$", ast.unparse(f.returns)):
                    self.factories.add(f.name)
                if f.name in self.factories and any(dotted(d) in ("property", "cached_property",
                                                                  "functools.cached_property")
                                                    for d in f.decorator_list):
                    self.properties.add(f.name)

    def name(self, node) -> str:
        return _resolve(dotted(node), self.aliases)

    def is_session_ctor(self, v) -> bool:
        if not isinstance(v, ast.Call):
            return False
        d = self.name(v.func)
        last = d.split(".")[-1]
        if last == "guard_session":
            return bool(v.args) and self.is_session_ctor(v.args[0])
        return last in ("Session", "session") or last in self.factories

    def is_opener_ctor(self, v) -> bool:
        return isinstance(v, ast.Call) and self.name(v.func).split(".")[-1] in ("build_opener", "OpenerDirector")

    def is_robot_ctor(self, v) -> bool:
        return isinstance(v, ast.Call) and self.name(v.func).split(".")[-1] == "RobotFileParser"


def _bound_names(node, test) -> set[str]:
    """Names bound by an assignment or a with-item whose value passes test (the first name of a tuple target)."""
    out = set()
    if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None and test(node.value):
        for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
            if isinstance(t, (ast.Tuple, ast.List)) and t.elts:
                t = t.elts[0]
            out.add(dotted(t))
    if isinstance(node, (ast.With, ast.AsyncWith)):
        out |= {dotted(i.optional_vars) for i in node.items if i.optional_vars is not None and test(i.context_expr)}
    return out


def _is_urlish(node, consts) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return bool(re.match(r"(https?|ftp)://", node.value, re.I))
    if isinstance(node, ast.JoinedStr) and node.values:
        return _is_urlish(node.values[0], consts)
    if isinstance(node, ast.Name):
        return node.id in consts
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _is_urlish(node.left, consts)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format":
        return _is_urlish(node.func.value, consts)
    return False


def _functions(tree):
    """(function node, enclosing class name or None) for every function, nested ones included."""
    out = []

    def walk(node, cls):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, ast.ClassDef):
                walk(ch, ch.name)
            elif isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.append((ch, cls))
                walk(ch, cls)
            else:
                walk(ch, cls)
    walk(tree, None)
    return out


def _own_nodes(fn):
    """Nodes of a function body without the bodies of nested functions and classes."""
    stack, out = list(ast.iter_child_nodes(fn)), []
    while stack:
        n = stack.pop()
        out.append(n)
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            stack.extend(ast.iter_child_nodes(n))
    return out


def scan_file(path: Path, relname: str):
    """Network call sites of one file: dicts with line, function, call text, routed-by (None = not routed)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    fs = _FileScan(tree)
    consts = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and _is_urlish(node.value, set()):
            consts |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    funcs = _functions(tree)
    inside = {id(n) for g, _c in funcs for n in ast.walk(g)}
    module_nodes = [n for n in ast.walk(tree) if id(n) not in inside]
    globals_declared = {n for f, _c in funcs for node in ast.walk(f) if isinstance(node, ast.Global)
                        for n in node.names}
    # sessions, openers and robots.txt parsers stored in attributes, globals or module variables
    shared_sess, shared_open, shared_robot = set(), set(), set()
    for node in ast.walk(tree):
        for names, test in ((shared_sess, fs.is_session_ctor), (shared_open, fs.is_opener_ctor),
                            (shared_robot, fs.is_robot_ctor)):
            for d in _bound_names(node, test):
                if "." in d or d in globals_declared or node in module_nodes:
                    names.add(d)
    local = {}
    for f, _c in funcs:
        own = _own_nodes(f)
        sess = set().union(*[_bound_names(n, fs.is_session_ctor) for n in own])
        for a in f.args.args + f.args.kwonlyargs:       # an unannotated parameter called session or sess
            if a.arg in ("session", "sess") and (a.annotation is None or "requests" in ast.unparse(a.annotation)):
                sess.add(a.arg)
        local[f] = {"sess": sess, "open": set().union(*[_bound_names(n, fs.is_opener_ctor) for n in own]),
                    "robot": set().union(*[_bound_names(n, fs.is_robot_ctor) for n in own])}
    shared_sess |= {"self." + p for p in fs.properties}
    for f, _c in funcs:                                  # a local session stored in an attribute
        for node in _own_nodes(f):
            if isinstance(node, ast.Assign) and dotted(node.value) in local[f]["sess"]:
                shared_sess |= {dotted(t) for t in node.targets if "." in dotted(t)}
    by_name = {}
    for f, _c in funcs:
        by_name.setdefault(f.name, []).append(f)
    for _ in range(3):                                   # sessions passed to functions of the same file
        for f, _c in funcs:
            scope = local[f]["sess"] | shared_sess
            for node in _own_nodes(f):
                if not isinstance(node, ast.Call):
                    continue
                callee = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
                for g in by_name.get(callee, []):
                    params = [a.arg for a in g.args.args]
                    off = 1 if params and params[0] in ("self", "cls") and isinstance(node.func, ast.Attribute) else 0
                    for k, arg in enumerate(node.args):
                        if dotted(arg) in scope and k + off < len(params):
                            local[g]["sess"].add(params[k + off])
                    for kw in node.keywords:
                        if kw.arg and dotted(kw.value) in scope:
                            local[g]["sess"].add(kw.arg)
    sites = []
    owners = [(f, f.name, _own_nodes(f), local[f]) for f, _c in funcs]
    owners.append((tree, "<module>", module_nodes, {"sess": set(), "open": set(), "robot": set()}))
    for f, fname, nodes, loc in owners:
        sess, openers, robots = loc["sess"] | shared_sess, loc["open"] | shared_open, loc["robot"] | shared_robot
        checked = set()
        for node in nodes:
            checked |= {d for d in _bound_names(node, lambda v: isinstance(v, ast.Call) and
                                                fs.name(v.func).split(".")[-1] == "check_fetch_allowed")
                        if "." not in d}
        for node in nodes:
            if not isinstance(node, ast.Call):
                continue
            raw, d = dotted(node.func), fs.name(node.func)
            if d.split(".")[-1] in GUARD_NAMES:
                sites.append({"file": relname, "line": node.lineno, "function": fname, "call": raw,
                              "routed": d.split(".")[-1]})
                continue
            kind = None
            if raw in DIRECT or d in DIRECT or d.startswith(DIRECT_PREFIXES):
                kind = "direct"
            elif isinstance(node.func, ast.Attribute) and node.func.attr in SESSION_METHODS and (
                    dotted(node.func.value) in sess or fs.is_session_ctor(node.func.value)):
                kind = "session"
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "open" and (
                    dotted(node.func.value) in openers or fs.is_opener_ctor(node.func.value)):
                kind = "opener"
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "read" and (
                    dotted(node.func.value) in robots or fs.is_robot_ctor(node.func.value)):
                kind = "robots.txt parser read()"
            elif d.split(".")[-1] in ("run", "call", "check_call", "check_output", "Popen", "system", "popen") and \
                    d.split(".")[0] in ("subprocess", "os"):
                words = [c.value for c in ast.walk(node) if isinstance(c, ast.Constant) and isinstance(c.value, str)]
                if any(re.match(r"(curl|wget)(\s|$)", w.strip()) for w in words):
                    kind = "subprocess"
            elif (d.split(".")[-1] in READERS or d in ("open", "io.open")) and node.args and \
                    _is_urlish(node.args[0], consts):
                kind = "reader"
            if kind is None:
                continue
            routed = None
            if (relname, fname) in GUARD_IMPLEMENTATION:
                routed = "guard implementation"
            elif kind == "session":
                meth = node.func.attr
                url_arg = node.args[1] if meth == "request" and len(node.args) > 1 else (
                    node.args[0] if node.args and meth != "request" else None)
                for kw in node.keywords:
                    if kw.arg == "url":
                        url_arg = kw.value
                no_redirects = any(kw.arg == "allow_redirects" and isinstance(kw.value, ast.Constant)
                                   and kw.value.value is False for kw in node.keywords)
                if isinstance(url_arg, ast.Name) and url_arg.id in checked and no_redirects:
                    routed = f"hand loop ({url_arg.id} = check_fetch_allowed(...), allow_redirects=False)"
            if routed is None and (relname, fname, raw) in ALLOWLIST:
                routed = "allowlisted: " + ALLOWLIST[(relname, fname, raw)]
            sites.append({"file": relname, "line": node.lineno, "function": fname, "call": raw, "routed": routed})
    return sorted(sites, key=lambda s: s["line"])


def group_d(root: Path) -> bool:
    files = sorted(p for d in ("src", "experiments") for p in (root / d).rglob("*.py") if "__pycache__" not in p.parts)
    sites, skipped = [], []
    for p in files:
        rel = p.relative_to(root).as_posix()
        if SKIP.match(rel):
            skipped.append(p)
            continue
        try:
            sites += scan_file(p, rel)
        except (SyntaxError, UnicodeDecodeError) as e:
            sites.append({"file": rel, "line": getattr(e, "lineno", 0) or 0, "function": "?",
                          "call": f"cannot be parsed ({type(e).__name__})", "routed": None})
    bad = [s for s in sites if s["routed"] is None]
    used = {(s["file"], s["function"], s["call"]) for s in sites if str(s["routed"]).startswith("allowlisted")}
    say(f"  d: {len(files) - len(skipped)} files scanned, {len(sites)} network call sites, {len(bad)} not routed "
        f"through the guards (must be 0)")
    by = {}
    for s in sites:
        key = s["routed"].split(":")[0].split(" (")[0] if s["routed"] else "NOT ROUTED"
        by[key] = by.get(key, 0) + 1
    say(f"     by route: {dict(sorted(by.items()))}")
    for s in sites:
        if VERBOSE or s["routed"] is None or str(s["routed"]).startswith(("allowlisted", "hand loop")):
            say(f"     {s['file']}:{s['line']} {s['function']}(): {s['call']} -> {s['routed'] or 'NOT ROUTED'}")
    for k in ALLOWLIST:
        if k not in used:
            say(f"     note: allowlist entry not needed any more (the call site is gone or routed): {k}")
    for p in skipped:                                  # listed for information, not counted
        rel = p.relative_to(root).as_posix()
        if rel == "src/fetch_binance.py":
            ss = scan_file(p, rel)
            say(f"     [reported separately, not counted] {rel}: {len(ss)} network call sites, "
                f"{sum(1 for s in ss if s['routed'] is None)} not routed through the guards")
            for s in ss:
                say(f"       {s['file']}:{s['line']} {s['function']}(): {s['call']} -> {s['routed'] or 'NOT ROUTED'}")
    return not bad and bool(sites)


# ============================================================================ main
def main(argv=None) -> int:
    global VERBOSE, ROOT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--module", type=Path, default=HERE / "data_terms.py", help="data_terms.py to test")
    ap.add_argument("--baseline", type=Path, help="an older data_terms.py: count what it lets through (information)")
    ap.add_argument("--root", type=Path, default=ROOT, help="project root to scan (default: the parent of src/)")
    ap.add_argument("--groups", default="abcd", help="groups to run (default: abcd); exit code 0 needs all four")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    VERBOSE, ROOT = a.verbose, a.root.resolve()
    try:
        import idna  # noqa: F401
        import requests  # noqa: F401
        import urllib3  # noqa: F401
    except ImportError as e:
        say(f"FAIL setup: requests, urllib3 and idna are needed for this test ({e})")
        return 1
    DT = load(a.module.resolve(), "data_terms_under_test")
    base = load(a.baseline.resolve(), "data_terms_baseline") if a.baseline else None
    files = sorted(p for d in ("src", "experiments") for p in (ROOT / d).rglob("*.py")
                   if "__pycache__" not in p.parts and not SKIP.match(p.relative_to(ROOT).as_posix()))
    results = {}
    for name, fn in (("a variant table", lambda: group_a(DT, base)), ("b legitimate URLs", lambda: group_b(DT, files)),
                     ("c redirects", lambda: group_c(DT, base)), ("d static scan", lambda: group_d(ROOT))):
        if name[0] not in a.groups:
            continue
        try:
            ok = fn()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            ok = False
        results[name] = ok
        say(f"{'PASS' if ok else 'FAIL'} {name}")
    done = len(results) == 4
    say(f"{'ALL PASS' if all(results.values()) and done else 'NOT ALL PASSED'} ({sum(results.values())}/{len(results)} "
        f"groups run passed{'' if done else '; not every group was run'})")
    return 0 if all(results.values()) and done else 1


if __name__ == "__main__":
    sys.exit(main())
