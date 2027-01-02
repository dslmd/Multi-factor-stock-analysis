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
  check_fetch_allowed(url) refuses URLs on the do-not-fetch list below, which also holds nasdaq.com and
                           wsj.com / dowjones.com (their terms forbid automated collection), FINRA, the ETF issuer
                           sites whose terms forbid automated access, sites that answer scripts with a bot check
                           (Grayscale, theocc.com) and the KraneShares /product-json/ path (robots.txt)
  guard_session(session)   makes a requests.Session check every redirect target with check_fetch_allowed()
                           before it follows the redirect
  get_checked(session, url) one request with redirects followed by hand; every hop is checked first

Sources that stay allowed are fetched with an honest identity and paced:
  DEFAULT_UA               'research-script/1.0', a generic User-Agent that does not imitate a browser
  RateLimiter(seconds)     minimum spacing between requests, shared by all threads that use one instance
  sec_user_agent()         SEC EDGAR wants a declared User-Agent with contact details: read from SEC_USER_AGENT
  wiki_user_agent()        Wikimedia wants an identifying User-Agent with a contact URL or e-mail: read from
                           WIKI_USER_AGENT
  wiki_get(url, ua)        one Wikipedia page: a single connection, >= 1 s between requests, HTTP 429 Retry-After honoured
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
"""
from __future__ import annotations

import email.utils
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import NoReturn
from urllib.parse import unquote, urljoin, urlsplit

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


def check_fetch_allowed(url: str) -> str:
    """Raise DataTermsBlocked if the URL's host (or host and path) is on the do-not-fetch list; return the URL
    otherwise."""
    parts = urlsplit(url)
    host = (parts.hostname or "").lower().rstrip(".")
    for suffix, msg in DO_NOT_FETCH.items():
        if _host_is(host, suffix):
            _blocked(msg, url)
    segs = [s for s in unquote(parts.path or "").split("/") if s]
    dotless = []                                          # RFC 3986 5.2.4: drop '.' and resolve '..'
    for s in segs:
        if s == ".":
            continue
        if s == "..":
            if dotless:
                dotless.pop()
            continue
        dotless.append(s)
    # check both forms ('//a//b/' -> '/a/b'; '/a/../b' -> '/b'): refused if either matches
    paths = ("/" + "/".join(segs), "/" + "/".join(dotless))
    for suffix, (prefixes, msg) in DO_NOT_FETCH_PATHS.items():
        if _host_is(host, suffix) and any(q.lower().startswith(p) for q in paths for p in prefixes):
            _blocked(msg, url)
    return url


def redirect_target(resp) -> str | None:
    """Absolute URL that a redirect response points to; None if the response is not a redirect."""
    loc = resp.headers.get("Location") if resp.status_code in REDIRECT_CODES else None
    return urljoin(resp.url, loc) if loc else None


def _check_redirect(resp, *args, **kwargs):
    """requests response hook: refuse a redirect to a do-not-fetch URL before requests follows it."""
    nxt = redirect_target(resp)
    if nxt:
        check_fetch_allowed(nxt)
    return resp


def guard_session(session):
    """Add a response hook to a requests.Session: every redirect target passes check_fetch_allowed() before the
    session follows it (DataTermsBlocked is raised instead). The first URL of each request must still be checked by
    the caller (or use get_checked). Returns the session."""
    hooks = session.hooks.setdefault("response", [])
    if _check_redirect not in hooks:
        hooks.append(_check_redirect)
    return session


def get_checked(session, url: str, method: str = "GET", max_hops: int = 5, **kwargs):
    """One request with redirects followed by hand: every hop, the first URL included, passes check_fetch_allowed()
    before it is sent. Returns the last response (its .url is the final URL)."""
    kwargs.pop("allow_redirects", None)
    for _ in range(max_hops + 1):
        check_fetch_allowed(url)
        r = session.request(method, url, allow_redirects=False, **kwargs)
        nxt = redirect_target(r)
        if nxt is None:
            return r
        r.close()
        if r.status_code == 303 and method != "HEAD":
            method = "GET"
        url = nxt
    raise RuntimeError(f"more than {max_hops} redirects: {url}")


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
    between requests, and HTTP 429 answered by waiting Retry-After (5 s or more when the header is missing)."""
    import requests
    global _WIKI_SESSION
    check_fetch_allowed(url)
    if _WIKI_SESSION is None:
        _WIKI_SESSION = guard_session(requests.Session())     # redirect targets are checked too
    for attempt in range(max_tries):
        _WIKI_LIMIT.wait()
        r = _WIKI_SESSION.get(url, headers={"User-Agent": ua}, timeout=timeout)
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
    """Path relative to the project root (for notes written into results files; no absolute paths)."""
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)
