"""Data-terms guards for the download code in src/ and experiments/ (see DATA_LICENSES.md).

A terms-of-use audit of every data source (2027-01-02) found sources whose terms do not permit the way rounds 1-3
collected or published their data. This module is the one place where the code says no. Each guard raises instead
of contacting the server; code that only reads files already on disk is not affected.

  yahoo_blocked(what)      Yahoo Finance (the unofficial yfinance client and finance.yahoo.com pages): section 2(d)
                           of the Yahoo Terms of Service forbids automated collection.
  dukascopy_blocked(what)  Dukascopy datafeed: the Dukascopy Terms of Use require written consent for automated
                           download. None has been granted.
  coinbase_blocked(what)   Coinbase Exchange candles: the Coinbase Market Data Terms forbid derived works (such as the
                           BTC16 / BTCUTC fixings) and algorithm or AI use without written consent.

Do-not-fetch list. DO_NOT_FETCH holds the hosts that no script may contact, subdomains included: the Yahoo,
Dukascopy and Coinbase data hosts, nasdaq.com and wsj.com / dowjones.com (their terms forbid automated collection),
FINRA, the ETF issuer sites whose terms forbid automated access, and sites that answer scripts with a bot check
(Grayscale, theocc.com). DO_NOT_FETCH_PATHS refuses the KraneShares /product-json/ path (robots.txt).

  check_fetch_allowed(url) judges the URL that requests will really send, and returns it; send that string. It takes
                           only absolute http and https URLs and fails closed (DataTermsUnsafeURL, a subclass of
                           DataTermsBlocked) for a URL with a backslash, whitespace, a control character or an
                           invisible format character anywhere, or with a host part that holds '%', non-ASCII text or
                           any character other than letters, digits and . - : @ [ ] _ ~. It prepares the URL as requests
                           does (requests.Request('GET', url).prepare().url; urllib3 plus the requests requote rule if
                           requests is missing) and refuses a URL that changes when it is prepared a second time. It
                           parses the prepared URL with urllib3 (the transport's parser) and with urllib.parse and
                           refuses it if the two read different hosts, if the host is not a plain DNS name or a
                           bracketed IPv6 literal, or if preparing changed the host. DO_NOT_FETCH is applied to that
                           host. DO_NOT_FETCH_PATHS is applied to the path of the original URL and of the prepared URL,
                           percent-decoded until nothing changes, with a decoded backslash read as '/', with '//'
                           collapsed and with '.' and '..' resolved (compared in lower case). On a host with a path
                           rule, a path that holds or decodes to a backslash or non-ASCII text (bytes that are not
                           valid UTF-8, overlong forms such as %C0%AE, invisible marks), or that holds a %u escape, is
                           refused as unsafe: servers read such paths in different ways.
  get_checked(session, url, ...)
                           the preferred way to fetch with requests: one request with redirects followed by hand. Every
                           hop, the first URL included, passes check_fetch_allowed() and the URL it returns is the one
                           sent. Each request also carries the guard_session() hook, so a Location that requests itself
                           cannot read (a bracketed host that is not an IP address, bytes that are not UTF-8) is refused
                           with DataTermsBlocked before requests reads it. Other request arguments (headers, timeout,
                           stream, params, hooks, ...) are passed on.
  urlopen_checked(request_or_url, timeout=...)
                           the same for urllib users: the first URL is checked and the returned URL is sent, and a
                           redirect handler checks every redirect target and requests the URL check_fetch_allowed()
                           returns. A Location that urllib cannot parse is refused with DataTermsBlocked. http and
                           https only.
  redirect_target(resp)    the next URL of a redirect response, built as requests builds it. It refuses a Location
                           header with non-ASCII text, a backslash, whitespace or a control character, or one that
                           cannot be parsed.
  guard_session(session)   a requests.Session response hook that checks every redirect target before requests follows
                           it, or reads it to build the next request. It closes the response before it raises. A second
                           line of defence only: get_checked() is the preferred way. Hand-written loops that send with
                           allow_redirects=False add it too, so that requests never reads an unsafe Location.
  url_with_params(url, params)
                           the URL with query parameters encoded into it as requests does, for hand-written loops.
Hand-written redirect loops call u = check_fetch_allowed(u) before every hop and send u. The offline self-test
src/selftest_data_terms.py checks all of this (bypass variants, legitimate URLs, redirects, a scan of the fetch code).

Sources that stay allowed are fetched with an honest identity and paced:
  DEFAULT_UA               'research-script/1.0', a generic User-Agent that does not imitate a browser
  RateLimiter(seconds)     minimum spacing between requests, shared by all threads that use one instance
  sec_user_agent()         SEC EDGAR wants a declared User-Agent with contact details: read from SEC_USER_AGENT
  wiki_user_agent()        Wikimedia wants an identifying User-Agent with a contact URL or e-mail: read from
                           WIKI_USER_AGENT
  wiki_get(url, ua)        one Wikipedia page through get_checked(): a single connection, >= 1 s between requests,
                           HTTP 429 Retry-After honoured
Contact details are read from the environment at run time and are never written to the repository.

Licensed replacements:
  licensed_btc_bars(source) intraday BTC bars from Bitstamp (public API, hourly) or Binance Vision (5-minute klines,
                           CC BY-NC-SA 4.0) already on disk, for code that used the withdrawn Coinbase cache
  price_at_ny(bars, bar, hour) price at hour:00 New York per date (open of the bar starting then, else close of the
                           bar ending then)

Series that must not be published (daily or per-event series derived from Yahoo, Cboe or Ken French data) are written
to data/private_results/ (git-ignored through data/); only summary statistics go to results/:
  PRIVATE_RESULTS, private_path(filename)
  private_figure(filename) data/private_results/figures/: figures withdrawn from the public tree (a Dukascopy CFD
                           panel, a Coinbase-based BTC16/BTCUTC panel, or a daily path of a licensed series)
  rel(path)                a path relative to the project root for notes in results files ('<outside project>/<name>'
                           for a path outside the project)
requests and urllib3 are imported inside the functions that need them, so importing this module does not need them.
"""
from __future__ import annotations

import email.utils
import ipaddress
import os
import re
import socket
import sys
import threading
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import NoReturn
from urllib.parse import quote, unquote, unquote_to_bytes, urljoin, urlparse, urlsplit, urlunparse

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_RESULTS = ROOT / "data" / "private_results"
DEFAULT_UA = "research-script/1.0"

YAHOO_MSG = ("Yahoo Finance: automated collection is not permitted by the Yahoo Terms of Service, section 2(d). "
             "See DATA_LICENSES.md.")
DUKASCOPY_MSG = ("Dukascopy datafeed: the Dukascopy Terms of Use require written consent for automated download. "
                 "None has been granted.")
COINBASE_MSG = "Coinbase Market Data Terms forbid derived works and algorithm or AI use without written consent."
NASDAQ_MSG = "nasdaq.com: the Nasdaq website terms forbid automated collection. Not fetched."
DOWJONES_MSG = "wsj.com / dowjones.com: the Dow Jones terms forbid automated access and collection. Not fetched."
FINRA_MSG = ("finra.org: the FINRA website terms forbid building databases, bulk copying and use with predictive "
             "analytics. Not fetched (the FINRA API would need the user's own account).")
ISSUER_MSG = ("ETF issuer site whose terms forbid automated access (skipped sources in results/D1_data.json). "
              "Not fetched.")
BOT_CHECK_MSG = "This site answers scripts with a bot check. Never try to get past a bot check. Not fetched."
KRANESHARES_MSG = "kraneshares.com /product-json/: disallowed in robots.txt. Not fetched."

# Do-not-fetch list: host suffix -> reason. A host matches if it equals the suffix or ends with "." + suffix.
# It follows the do-not-fetch table in DATA_LICENSES.md.
DO_NOT_FETCH = {
    "finance.yahoo.com": YAHOO_MSG,          # also query1/query2.finance.yahoo.com
    "fc.yahoo.com": YAHOO_MSG,
    "datafeed.dukascopy.com": DUKASCOPY_MSG,
    "api.exchange.coinbase.com": COINBASE_MSG,
    "nasdaq.com": NASDAQ_MSG,                # also api.nasdaq.com
    "wsj.com": DOWJONES_MSG,
    "dowjones.com": DOWJONES_MSG,
    "finra.org": FINRA_MSG,                  # also cdn.finra.org and developer.finra.org
    "blackrock.com": ISSUER_MSG,             # iShares / BlackRock
    "ishares.com": ISSUER_MSG,
    "invesco.com": ISSUER_MSG,
    "spdrgoldshares.com": ISSUER_MSG,        # also api.spdrgoldshares.com (robots.txt disallows every path)
    "graniteshares.com": ISSUER_MSG,
    "rexshares.com": ISSUER_MSG,
    "tradretfs.com": ISSUER_MSG,
    "uscfinvestments.com": ISSUER_MSG,
    "grayscale.com": BOT_CHECK_MSG,
    "theocc.com": BOT_CHECK_MSG,             # also marketdata.theocc.com
}
# Path rules: host suffix -> (path prefixes, reason). Only these paths are refused; the rest of the host stays open.
DO_NOT_FETCH_PATHS = {
    "kraneshares.com": (("/product-json",), KRANESHARES_MSG),
}
REDIRECT_CODES = (301, 302, 303, 307, 308)


class DataTermsBlocked(RuntimeError):
    """Raised instead of contacting a data source whose terms do not permit this use."""


class DataTermsUnsafeURL(DataTermsBlocked):
    """Raised for a URL that the guard cannot judge safely (not an absolute http or https URL, characters that URL
    parsers read differently, a URL that cannot be prepared, or parsers that disagree on the host). Not fetched."""


def _blocked(msg: str, what: str) -> NoReturn:
    raise DataTermsBlocked(f"{msg} Blocked call: {what}." if what else msg)


def yahoo_blocked(what: str = "") -> NoReturn:
    """Stop a Yahoo Finance network call (yfinance download / Ticker / Search, or finance.yahoo.com scraping)."""
    _blocked(YAHOO_MSG, what)


def dukascopy_blocked(what: str = "") -> NoReturn:
    """Stop a Dukascopy datafeed download."""
    _blocked(DUKASCOPY_MSG, what)


def coinbase_blocked(what: str = "") -> NoReturn:
    """Stop a Coinbase Exchange market-data download, or a BTC series built from the withdrawn Coinbase cache."""
    _blocked(COINBASE_MSG, what)


def _host_is(host: str, suffix: str) -> bool:
    return host == suffix or host.endswith("." + suffix)


# ----------------------------------------------------------------------------- URL checks
_SCHEME_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.\-]*)://")
_AUTHORITY_RE = re.compile(r"[A-Za-z0-9.\-:@\[\]_~]+")       # allowed characters of the host part (userinfo, port)
_HOST_RE = re.compile(r"[a-z0-9.\-]+")                       # a plain DNS name (IDNA xn-- labels included)
_BAD_CATEGORIES = frozenset(("Cc", "Cf", "Cs", "Zl", "Zp", "Zs"))   # controls, invisible format marks, spaces
_UNRESERVED = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")


def _refuse(why: str, url) -> NoReturn:
    raise DataTermsUnsafeURL(f"URL refused by the data-terms guard ({why}). Not fetched: {url!r}")


def _unsafe_char(text: str) -> str | None:
    """The first backslash, whitespace, control or invisible format character in `text`, else None."""
    for c in text:
        if c == "\\" or c.isspace() or unicodedata.category(c) in _BAD_CATEGORIES:
            return c
    return None


def _requote(uri: str) -> str:
    """requests.utils.requote_uri(uri). Without requests, a copy of the same rule: percent escapes of unreserved
    characters are decoded, other characters outside the safe set are percent-encoded."""
    try:
        from requests.utils import requote_uri
    except ImportError:
        requote_uri = None
    if requote_uri is not None:
        return requote_uri(uri)
    parts = uri.split("%")
    try:
        for i in range(1, len(parts)):
            h = parts[i][0:2]
            if len(h) == 2 and h.isalnum():
                c = chr(int(h, 16))                  # ValueError for an invalid escape: handled below, as requests does
                parts[i] = c + parts[i][2:] if c in _UNRESERVED else "%" + parts[i]
            else:
                parts[i] = "%" + parts[i]
        return quote("".join(parts), safe="!#$%&'()*+,/:;=?@[]~")
    except ValueError:
        return quote(uri, safe="!#$&'()*+,/:;=?@[]~")


def _prepare_url(url: str) -> str:
    """The URL string that requests sends for `url`: requests.Request('GET', url).prepare().url. Without requests,
    urllib3.util.parse_url() plus the requests requote rule. Fails closed if neither can be imported."""
    try:
        import requests
    except ImportError:
        requests = None
    try:
        if requests is not None:
            out = requests.Request("GET", url).prepare().url
        else:
            from urllib3.util import parse_url
            scheme, auth, host, port, path, query, fragment = parse_url(url)
            if not scheme or not host or not host.isascii() or host.startswith(("*", ".")):
                raise ValueError("no scheme, no host or an invalid host label")
            netloc = (auth + "@" if auth else "") + host + (f":{port}" if port else "")
            out = _requote(urlunparse((scheme, netloc, path or "/", "", query, fragment)))
    except ImportError as e:
        raise DataTermsUnsafeURL("URLs cannot be checked: neither requests nor urllib3 can be imported. "
                                 f"Not fetched: {url!r}") from e
    except Exception as e:  # noqa: BLE001  (any preparation error: fail closed)
        _refuse(f"it cannot be prepared: {type(e).__name__}", url)
    if not isinstance(out, str) or not out:
        _refuse("the prepared URL is empty", url)
    return out


def _host_and_paths(prepared: str, url) -> tuple[str, list[str]]:
    """(host, [path as urllib3 reads it, path as urllib.parse reads it]) of a prepared URL. The host is lower case
    without trailing dots (a bracketed IPv6 literal keeps its brackets). Refuses the URL if urllib3 and urllib.parse
    read different hosts, or if the host is not a plain DNS name or a valid IPv6 literal."""
    try:
        from urllib3.util import parse_url
    except ImportError as e:
        raise DataTermsUnsafeURL(f"URLs cannot be checked: urllib3 cannot be imported. Not fetched: {url!r}") from e
    try:
        pu = parse_url(prepared)
        su = urlsplit(prepared)
        _ = su.port                                  # ValueError for a port that is not a number in range
    except Exception as e:  # noqa: BLE001
        _refuse(f"the prepared URL cannot be parsed: {type(e).__name__}", url)
    if (pu.scheme or "").lower() not in ("http", "https") or su.scheme.lower() not in ("http", "https"):
        _refuse("only http and https URLs are fetched", url)
    h3 = (pu.host or "").lower()
    inner = h3[1:-1] if h3.startswith("[") and h3.endswith("]") else h3
    if not inner or inner != (su.hostname or "").lower():
        _refuse(f"urllib3 and urllib.parse read different hosts ({h3!r}, {su.hostname!r})", url)
    if inner != h3:                                  # a bracketed IPv6 literal
        try:
            ipaddress.IPv6Address(inner)
        except ValueError:
            _refuse("the host is not a valid IPv6 literal", url)
        host = h3
    else:
        host = h3.rstrip(".")
        if not host or not _HOST_RE.fullmatch(host) or host.startswith(".") or ".." in host:
            _refuse("the host is not a plain DNS name (letters, digits, '.' and '-')", url)
    return host, [pu.path or "/", su.path or "/"]


def _remove_dots(segs: list[str]) -> list[str]:
    """RFC 3986 5.2.4 on a list of non-empty path segments: drop '.' and let '..' remove the segment before it."""
    out: list[str] = []
    for s in segs:
        if s == "..":
            if out:
                out.pop()
        elif s != ".":
            out.append(s)
    return out


def _path_forms(path: str) -> set[str]:
    """Lower-case forms of a URL path for the path rules: percent-decoded once, twice, ... until nothing changes
    (also NFKC-normalised without invisible format characters, and with a backslash read as '/', as some servers
    do), each with and without ';' segment parameters, with '//' collapsed, and with '.' and '..' resolved."""
    decoded = [path]
    for _ in range(5):
        nxt = unquote(decoded[-1])
        if nxt == decoded[-1]:
            break
        decoded.append(nxt)
    texts = set(decoded)
    for d in decoded:
        texts.add("".join(c for c in unicodedata.normalize("NFKC", d) if unicodedata.category(c) != "Cf"))
    texts |= {t.replace("\\", "/") for t in texts}
    forms = set()
    for t in texts:
        for segs in (t.split("/"), [s.split(";", 1)[0] for s in t.split("/")]):
            segs = [s for s in segs if s]
            forms.add(("/" + "/".join(segs)).lower())
            forms.add(("/" + "/".join(_remove_dots(segs))).lower())
    return forms


def _path_decoding_problem(path: str) -> str | None:
    """Why a path on a host with a path rule cannot be judged safely, else None: it holds or decodes (once or more)
    to a backslash or to non-ASCII text (bytes that are not valid UTF-8, overlong forms such as %C0%AE, invisible
    marks that a server may drop), it holds a %u escape, or it is still changing after 6 rounds of decoding. Servers
    read such paths in different ways."""
    cur = path
    for _ in range(6):
        if "\\" in cur:
            return "the path decodes to a backslash"
        if not cur.isascii():
            return "the path decodes to non-ASCII text"
        if re.search(r"%[uU][0-9A-Fa-f]{4}", cur):
            return "the path holds a %u escape"
        raw = unquote_to_bytes(cur)
        if not raw.isascii():
            return "the path decodes to non-ASCII bytes (invalid or overlong UTF-8 included)"
        nxt = raw.decode("ascii")
        if nxt == cur:
            return None
        cur = nxt
    return "the path is still percent-encoded after 6 rounds of decoding"


def check_fetch_allowed(url: str) -> str:
    """Judge the URL that requests will really send and return it: the caller sends the returned string.

    Raises DataTermsBlocked if that URL's host (or host and path) is on the do-not-fetch list, and its subclass
    DataTermsUnsafeURL (fail closed) if the URL is not an absolute http or https URL, holds a backslash, whitespace, a
    control or an invisible character anywhere, has a host part with '%', non-ASCII text or a character other than
    letters, digits and . - : @ [ ] _ ~, cannot be prepared the way requests prepares it, changes when prepared a
    second time, or if urllib3 and urllib.parse read different hosts from the prepared URL. The host rules apply to
    the host of the prepared URL; the path rules to the paths of the original and the prepared URL, percent-decoded,
    with a backslash read as '/', with '//' collapsed and with '.' and '..' resolved. On a host with a path rule, a
    path that holds or decodes to a backslash or to non-ASCII text, or that holds a %u escape, is refused as unsafe
    (DataTermsUnsafeURL)."""
    if not isinstance(url, str):
        _refuse("not a text URL", url)
    bad = _unsafe_char(url)
    if bad is not None:
        _refuse(f"it holds a backslash, whitespace, a control or an invisible character: {bad!r}", url)
    m = _SCHEME_RE.match(url)
    if not m or m.group(1).lower() not in ("http", "https"):
        _refuse("only absolute http and https URLs are fetched", url)
    authority = re.split(r"[/?#]", url[m.end():], maxsplit=1)[0]
    if not authority.isascii() or not _AUTHORITY_RE.fullmatch(authority):
        _refuse("the host part may hold only ASCII letters, digits and . - : @ [ ] _ ~", url)
    prepared = _prepare_url(url)
    if _prepare_url(prepared) != prepared:
        _refuse("preparing the URL a second time changes it", url)
    host, paths = _host_and_paths(prepared, url)
    try:
        orig = urlsplit(url)
        orig_host = (orig.hostname or "").lower().rstrip(".")
    except ValueError:
        _refuse("the URL cannot be parsed", url)
    if orig_host != (host[1:-1] if host.startswith("[") else host):
        _refuse(f"preparing the URL changed its host ({orig_host!r} -> {host!r})", url)
    for suffix, msg in DO_NOT_FETCH.items():
        if _host_is(host, suffix):
            _blocked(msg, url)
    forms: set[str] = set()
    for p in [orig.path or "/", *paths]:
        forms |= _path_forms(p)
    for suffix, (prefixes, msg) in DO_NOT_FETCH_PATHS.items():
        if _host_is(host, suffix):
            if any(f.startswith(p.lower()) for f in forms for p in prefixes):
                _blocked(msg, url)
            for p in [orig.path or "/", *paths]:
                why = _path_decoding_problem(p)
                if why:
                    _refuse(f"{why}, on a host with a path rule", url)
    return prepared


def url_with_params(url: str, params) -> str:
    """`url` with query parameters encoded into it the way requests does (requests.Request('GET', url,
    params=params).prepare().url), so that a hand-written loop can check and send one string. The URL is checked
    first. Returned unchanged when params is empty."""
    if not params:
        return url
    base = check_fetch_allowed(url)
    try:
        import requests
        return requests.Request("GET", base, params=params).prepare().url
    except Exception as e:  # noqa: BLE001
        _refuse(f"the query parameters cannot be encoded: {type(e).__name__}", url)


def _check_location_text(loc: str) -> None:
    if not isinstance(loc, str) or not loc.isascii() or _unsafe_char(loc) is not None:
        _refuse("the redirect Location holds non-ASCII text, a backslash, whitespace or a control character", loc)


def redirect_target(resp) -> str | None:
    """Absolute URL that a redirect response points to, built as requests builds it: a scheme-relative '//host/...'
    gets the current scheme, a Location without a host is joined to resp.url, and both are requoted. None if the
    response is not a redirect. Raises DataTermsUnsafeURL for a Location with non-ASCII text, a backslash,
    whitespace or a control character. The result must still pass check_fetch_allowed()."""
    if resp.status_code not in REDIRECT_CODES:
        return None
    loc = resp.headers.get("Location")
    if not loc:
        return None
    _check_location_text(loc)
    base = resp.url
    try:
        if loc.startswith("//"):
            loc = urlsplit(base).scheme + ":" + loc
        parsed = urlparse(loc)
        loc = parsed.geturl()
        return _requote(loc) if parsed.netloc else urljoin(base, _requote(loc))
    except ValueError as e:
        _refuse(f"the redirect Location cannot be parsed: {type(e).__name__}", loc)


def _close_quietly(resp) -> None:
    try:
        resp.close()
    except Exception:  # noqa: BLE001
        pass


def _check_redirect(resp, *args, **kwargs):
    """requests response hook: refuse a redirect to a do-not-fetch or unsafe URL before requests follows it, and before
    requests reads the Location to build the next request (it does so right after the hooks, even with
    allow_redirects=False). The response is closed before DataTermsBlocked is raised."""
    try:
        nxt = redirect_target(resp)
        if nxt:
            check_fetch_allowed(nxt)
    except DataTermsBlocked:
        _close_quietly(resp)
        raise
    return resp


def guard_session(session):
    """Add a response hook to a requests.Session: every redirect target (the URL redirect_target() builds, as requests
    builds it) passes check_fetch_allowed() before the session follows it or reads it; DataTermsBlocked is raised
    instead, after the response is closed. This is a second line of defence. The preferred way is get_checked(),
    which also sends the checked URL; with guard_session() alone the first URL of each request must still be checked
    by the caller. Returns the session."""
    hooks = session.hooks.setdefault("response", [])
    if _check_redirect not in hooks:
        hooks.append(_check_redirect)
    return session


def _redirect_kwargs(session, code: int, method: str, old_url: str, new_url: str, kwargs: dict):
    """Method and request arguments for the next hop, as requests.Session.resolve_redirects sets them: 303 (and 302)
    turn into GET, a 301 POST into GET; outside 307/308 the body and its headers are dropped; the Authorization header
    and auth are dropped when the host changes."""
    kwargs = dict(kwargs)
    if code in (302, 303) and method != "HEAD":
        method = "GET"
    if code == 301 and method == "POST":
        method = "GET"
    headers = kwargs.get("headers")
    if code not in (307, 308):
        for k in ("data", "json", "files"):
            kwargs.pop(k, None)
        if headers:
            headers = {k: v for k, v in headers.items()
                       if k.lower() not in ("content-length", "content-type", "transfer-encoding")}
    strip = getattr(session, "should_strip_auth", None)
    host_changed = (strip(old_url, new_url) if callable(strip)
                    else urlsplit(old_url).hostname != urlsplit(new_url).hostname)
    if host_changed:
        kwargs.pop("auth", None)
        if headers:
            headers = {k: v for k, v in headers.items() if k.lower() != "authorization"}
    if headers is not None:
        kwargs["headers"] = headers
    return method, kwargs


def _checked_hooks(session, hooks) -> dict:
    """Request hooks for get_checked(): the guard_session() hook first, then the caller's response hooks and the
    session's own. In requests a request-level 'response' list replaces the session's, so the session's are added
    here (each hook once)."""
    out = {k: (list(v) if isinstance(v, (list, tuple)) else [v]) for k, v in dict(hooks or {}).items()}
    sess = (getattr(session, "hooks", None) or {}).get("response") or []
    sess = list(sess) if isinstance(sess, (list, tuple)) else [sess]
    resp = [_check_redirect]
    for h in out.get("response", []) + sess:
        if h not in resp:
            resp.append(h)
    out["response"] = resp
    return out


def get_checked(session, url: str, method: str = "GET", max_hops: int = 5, **kwargs):
    """The preferred way to fetch with requests: one request with redirects followed by hand. Every hop, the first
    URL included, passes check_fetch_allowed() and the URL it returns is the one sent. Each request carries the
    guard_session() hook (with the caller's and the session's response hooks after it), so requests never reads a
    Location that the guard refuses. Other request arguments (headers, timeout, stream, params, hooks, ...) are
    passed to session.request(); params are encoded into the first URL (url_with_params) and not repeated on
    redirect hops, as requests does. Returns the last response (its .url is the final URL). Raises DataTermsBlocked
    for a refused URL and RuntimeError after more than max_hops redirects."""
    kwargs.pop("allow_redirects", None)
    params = kwargs.pop("params", None)
    if params:
        url = url_with_params(url, params)
    kwargs["hooks"] = _checked_hooks(session, kwargs.get("hooks"))
    u = check_fetch_allowed(url)
    for _ in range(max_hops + 1):
        r = session.request(method, u, allow_redirects=False, **kwargs)
        try:
            nxt = redirect_target(r)
            if nxt is not None:
                nxt = check_fetch_allowed(nxt)       # the next hop is checked before anything else is done with it
        except DataTermsBlocked:
            r.close()
            raise
        if nxt is None:
            return r
        r.close()
        method, kwargs = _redirect_kwargs(session, r.status_code, method, u, nxt, kwargs)
        u = nxt
    raise RuntimeError(f"more than {max_hops} redirects: {u}")


def _check_urllib_target(checked: str, url) -> None:
    """Refuse a checked URL whose host urllib.request would read differently (userinfo, for example, which urllib
    sends as part of the host name)."""
    import urllib.request
    want = _host_and_paths(checked, url)[0]
    try:
        hp = urllib.request.Request(checked).host or ""
    except Exception as e:  # noqa: BLE001
        _refuse(f"urllib cannot parse it: {type(e).__name__}", url)
    i, j = hp.rfind(":"), hp.rfind("]")
    h = (hp[:i] if i > j else hp).lower().rstrip(".")
    if h != want:
        _refuse(f"urllib would connect to a different host ({h!r}, not {want!r})", url)


_REDIRECT_HANDLER = None


def _redirect_handler_class():
    """urllib.request.HTTPRedirectHandler subclass whose redirect_request() checks every redirect target (built on
    first use, so that importing this module does not import urllib.request)."""
    global _REDIRECT_HANDLER
    if _REDIRECT_HANDLER is None:
        import urllib.request

        class CheckedRedirectHandler(urllib.request.HTTPRedirectHandler):
            """Every redirect target passes check_fetch_allowed(); the URL it returns is the one requested next. A
            Location that urllib cannot parse is refused with DataTermsBlocked before urllib reads it."""

            def http_error_302(self, req, fp, code, msg, headers):
                loc = headers.get("Location") or headers.get("URI")
                if loc is not None:
                    try:
                        _check_location_text(loc)
                        try:
                            urlparse(loc)
                        except ValueError as e:
                            _refuse(f"the redirect Location cannot be parsed: {type(e).__name__}", loc)
                    except DataTermsBlocked:
                        _close_quietly(fp)
                        raise
                return super().http_error_302(req, fp, code, msg, headers)

            def redirect_request(self, req, fp, code, msg, headers, newurl):
                try:
                    _check_location_text(headers.get("Location") or headers.get("URI") or "")
                    checked = check_fetch_allowed(newurl)
                    _check_urllib_target(checked, newurl)
                except DataTermsBlocked:
                    _close_quietly(fp)
                    raise
                new = super().redirect_request(req, fp, code, msg, headers, checked)
                if new is not None and new.full_url != checked:
                    _refuse("urllib changed the checked redirect URL", newurl)
                return new

        for code in (301, 303, 307, 308):                 # the base class aliases these to its own http_error_302
            if hasattr(urllib.request.HTTPRedirectHandler, f"http_error_{code}"):
                setattr(CheckedRedirectHandler, f"http_error_{code}", CheckedRedirectHandler.http_error_302)
        _REDIRECT_HANDLER = CheckedRedirectHandler
    return _REDIRECT_HANDLER


def urlopen_checked(request_or_url, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, **kw):
    """urllib.request.urlopen() with the data-terms guard, for scripts that use urllib instead of requests. The first
    URL passes check_fetch_allowed() and the URL it returns is sent (a Request object is updated in place). Redirects
    go through an HTTPRedirectHandler subclass whose redirect_request() calls check_fetch_allowed() on each target and
    requests the URL it returns; a Location that urllib cannot parse is refused first. http and https only. Keyword
    arguments: data and context as for urlopen(), and handlers (extra urllib handlers, for example a ProxyHandler or
    an offline test transport)."""
    import urllib.request
    data = kw.pop("data", None)
    context = kw.pop("context", None)
    handlers = list(kw.pop("handlers", ()))
    if kw:
        raise TypeError(f"urlopen_checked() got unexpected keyword arguments: {sorted(kw)}")
    if isinstance(request_or_url, urllib.request.Request):
        req = request_or_url
        checked = check_fetch_allowed(req.full_url)
        _check_urllib_target(checked, req.full_url)
        req.full_url = checked
    else:
        checked = check_fetch_allowed(request_or_url)
        _check_urllib_target(checked, request_or_url)
        req = urllib.request.Request(checked)
    if context is not None:
        handlers.append(urllib.request.HTTPSHandler(context=context))
    opener = urllib.request.build_opener(*handlers, _redirect_handler_class())
    return opener.open(req, data=data, timeout=timeout)


# ----------------------------------------------------------------------------- pacing
class RateLimiter:
    """At most one request every `min_interval` seconds. Thread-safe: share one instance per host (or per group of
    hosts) and call wait() right before each request."""

    def __init__(self, min_interval: float):
        self.min_interval = float(min_interval)
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next:
                time.sleep(self._next - now)
                now = self._next
            self._next = now + self.min_interval


def retry_after_seconds(resp, default: float) -> float:
    """Seconds to wait from a Retry-After header (delta seconds or an HTTP date); `default` if absent or unreadable."""
    ra = (resp.headers.get("Retry-After") or "").strip()
    if not ra:
        return default
    try:
        return max(0.0, float(ra))
    except ValueError:
        pass
    try:
        return max(0.0, (email.utils.parsedate_to_datetime(ra) - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, IndexError):
        return default


# ----------------------------------------------------------------------------- identities read at run time
def sec_user_agent() -> str:
    """SEC EDGAR fair-access policy: requests must declare who is asking, with a contact e-mail, e.g.
    SEC_USER_AGENT='<project or name> <contact e-mail>'. Read from the environment at run time; never stored."""
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    if not ua:
        raise RuntimeError("SEC EDGAR: the environment variable SEC_USER_AGENT is not set. The SEC fair-access policy "
                           "requires a declared User-Agent with contact details, e.g. "
                           "SEC_USER_AGENT='<project or name> <contact e-mail>'. Refusing to contact EDGAR without it.")
    if ua.lower().startswith("mozilla") or "@" not in ua:
        raise RuntimeError("SEC EDGAR: SEC_USER_AGENT must name the requester and include a contact e-mail, and must not "
                           "imitate a browser. Refusing to contact EDGAR.")
    return ua


def wiki_user_agent() -> str:
    """Wikimedia User-Agent policy: scripts must identify themselves with a contact URL or e-mail, e.g.
    WIKI_USER_AGENT='<tool name>/1.0 (<contact URL or e-mail>)'. Read from the environment at run time; never stored.
    Refuses a missing value, a browser-like value (starting with 'Mozilla') and a value without contact details."""
    ua = os.environ.get("WIKI_USER_AGENT", "").strip()
    if not ua:
        raise RuntimeError("Wikipedia: the environment variable WIKI_USER_AGENT is not set. Wikimedia's User-Agent "
                           "policy requires an identifying User-Agent with contact details, e.g. "
                           "WIKI_USER_AGENT='<tool name>/1.0 (<contact URL or e-mail>)'.")
    if ua.lower().startswith("mozilla"):
        raise RuntimeError("Wikipedia: WIKI_USER_AGENT must not imitate a browser (it starts with 'Mozilla').")
    if "@" not in ua and "http" not in ua.lower():
        raise RuntimeError("Wikipedia: WIKI_USER_AGENT must include a contact URL or e-mail (Wikimedia User-Agent "
                           "policy).")
    src = str(Path(__file__).resolve().parent)
    if src not in sys.path:
        sys.path.insert(0, src)
    try:
        from fetch_wiki_pageviews import check_user_agent   # same rule as the round-4 pageviews fetcher
    except ImportError:
        check_user_agent = None
    if check_user_agent is not None:
        check_user_agent(ua)                                # exits with a message if the value is not acceptable
    return ua


_WIKI_LIMIT = RateLimiter(1.0)
_WIKI_SESSION = None


def wiki_get(url: str, ua: str, timeout: float = 30, max_tries: int = 5, max_wait: float = 900) -> str:
    """GET one Wikipedia page with the identifying User-Agent `ua`: one connection for all requests, at least 1 s
    between requests, and HTTP 429 answered by waiting Retry-After (5 s or more when the header is missing). The
    request goes through get_checked(): every hop, redirects included, passes check_fetch_allowed() and the URL it
    returns is the one sent."""
    import requests
    global _WIKI_SESSION
    url = check_fetch_allowed(url)                            # refused before the first wait
    if _WIKI_SESSION is None:
        _WIKI_SESSION = guard_session(requests.Session())     # second line of defence behind get_checked()
    for attempt in range(max_tries):
        _WIKI_LIMIT.wait()
        r = get_checked(_WIKI_SESSION, url, headers={"User-Agent": ua}, timeout=timeout)
        if r.status_code == 429:
            wait = retry_after_seconds(r, default=5.0 * 2 ** attempt)
            if wait > max_wait:
                raise RuntimeError(f"Wikipedia asked to wait {wait:.0f} s (HTTP 429, Retry-After); stopped: {url}")
            time.sleep(max(wait, 1.0))
            continue
        r.raise_for_status()
        return r.text
    raise RuntimeError(f"Wikipedia still answered HTTP 429 after {max_tries} tries; stopped: {url}")


# ----------------------------------------------------------------------------- licensed BTC series on disk
LICENSED_BTC_SERIES = {
    # name: (path under the project root, bar length, note)
    "bitstamp": ("data/cache_N12/btc_bitstamp_1h.parquet", "1h",
                 "Bitstamp public API BTC/USD hourly candles (bar start, UTC), non-commercial research use"),
    "binance": ("data/cache_N7/btcusdt_5m.parquet", "5min",
                "Binance Vision BTCUSDT 5-minute klines (bar start, UTC), CC BY-NC-SA 4.0; quoted in USDT, not USD"),
}


def licensed_btc_bars(source: str | None, what: str = ""):
    """(bars, bar length, note) for a licensed local BTC series: bars has a UTC bar-start index and open / close
    columns. Any other source, in particular the withdrawn Coinbase Exchange cache, raises coinbase_blocked()."""
    if source not in LICENSED_BTC_SERIES:
        coinbase_blocked((what or "BTC series from Coinbase Exchange candles")
                         + f"; supply a licensed series instead: one of {sorted(LICENSED_BTC_SERIES)}")
    import pandas as pd
    rel, bar, note = LICENSED_BTC_SERIES[source]
    bars = pd.read_parquet(ROOT / rel)[["open", "close"]].sort_index()
    bars = bars[~bars.index.duplicated(keep="last")]
    return bars, pd.Timedelta(bar), note


def price_at_ny(bars, bar, hour: int):
    """Price at `hour`:00 New York on each calendar date (tz-naive date index): the open of the bar that starts at
    hour:00, else the close of the bar that ends at hour:00. With hourly bars this is round 3's BTC16 rule."""
    import pandas as pd
    start = bars.index.tz_convert("America/New_York")
    end = start + bar
    m_open = (start.hour == hour) & (start.minute == 0)
    m_close = (end.hour == hour) & (end.minute == 0)
    o = pd.Series(bars["open"].to_numpy()[m_open], index=start[m_open].tz_localize(None).normalize())
    c = pd.Series(bars["close"].to_numpy()[m_close], index=end[m_close].tz_localize(None).normalize())
    o, c = o[~o.index.duplicated()], c[~c.index.duplicated()]
    return o.combine_first(c).sort_index()


def price_at_utc_day_end(bars, bar):
    """Price at 24:00 UTC at the end of each UTC calendar date (tz-naive date index), the clock of a UTC-day daily
    close such as the withdrawn BTCUTC series: the close of the bar that ends at 00:00 UTC the next day, else the open
    of the bar that starts then."""
    import pandas as pd
    start = bars.index.tz_convert("UTC")
    end = start + bar
    day = pd.Timedelta(days=1)
    m_close = (end.hour == 0) & (end.minute == 0)
    m_open = (start.hour == 0) & (start.minute == 0)
    c = pd.Series(bars["close"].to_numpy()[m_close], index=(end[m_close] - day).tz_localize(None).normalize())
    o = pd.Series(bars["open"].to_numpy()[m_open], index=(start[m_open] - day).tz_localize(None).normalize())
    o, c = o[~o.index.duplicated()], c[~c.index.duplicated()]
    return c.combine_first(o).sort_index()


# ----------------------------------------------------------------------------- private (unpublished) results
def private_path(filename: str) -> Path:
    """data/private_results/<filename>: the git-ignored home of series that may not be published."""
    PRIVATE_RESULTS.mkdir(parents=True, exist_ok=True)
    return PRIVATE_RESULTS / filename


def private_figure(filename: str) -> Path:
    """data/private_results/figures/<filename>: the git-ignored home of figures withdrawn from the public
    tree (a Dukascopy CFD panel, a Coinbase-based BTC16/BTCUTC panel, or a daily path of a licensed index or
    a Yahoo/Cboe/Ken French series). A re-run writes the figure here, never back into results/."""
    d = PRIVATE_RESULTS / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d / filename


def rel(p: Path) -> str:
    """Path relative to the project root (for notes written into results files; no absolute paths). A path outside
    the project is written as '<outside project>/<file name>', so no machine path reaches a results file."""
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return "<outside project>/" + Path(p).name
