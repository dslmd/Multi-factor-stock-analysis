"""N1 data step: daily assets under management (AUM) of leveraged / inverse ETFs.

Sources (all cached under data/cache_N1/):
  * ProShares  : accounts.profunds.com/etfdata/ByFund/<T>-historical_nav.csv  -> exact DAILY AUM since inception.
  * Direxion and single-stock LETF issuers (GraniteShares, REX/T-Rex, Defiance, Tradr): SEC EDGAR filings
      - N-SAR-A/B  item 74T (net assets, $000)              semi-annual (Apr/Oct)        2009-2017
      - N-Q        schedule of investments 'TOTAL NET ASSETS' quarterly  (Jan/Jul)        2009-2019
      - N-CSR(S)   same parser, used for 2018-2019 (after N-SAR was retired)
      - N-PORT-P   netAssets at fiscal-quarter end + monthly flows/returns -> 3 month-end anchors per filing (2019-2026)
      - Direxion holdings CSV (today's shares outstanding) as the final anchor. Funds without one used Yahoo
        'totalAssets' (today) in round 3; that lookup is disabled (Yahoo Terms of Service 2(d) forbid automated
        collection) and the 13 frozen round-3 values kept in letf_aum_anchors.csv are reused read-only.
    Daily AUM between anchors: implied split-adjusted shares = net assets / close at each anchor, log-linear
    interpolation of shares, AUM_t = shares_t * close_t.  True daily shares outstanding were published by the issuers
    every day, so the interpolation is a reconstruction (with measurement error) of public information, not look-ahead.

Output: data/cache_N1/letf_aum_daily.parquet (date x ticker, $), data/cache_N1/letf_aum_anchors.csv, letf_meta_n1.csv

Network identity and pacing (data-terms audit, 2027-01-02; see DATA_LICENSES.md). Cached responses are reused
without any request.
  * SEC EDGAR: the User-Agent is read from the environment variable SEC_USER_AGENT ('<project or name> <contact
    e-mail>', SEC fair-access policy) at run time; without it the script refuses to contact EDGAR. One rate limiter
    for all EDGAR requests (at most 5 per second). HTTP 429 or the SEC 'undeclared automated tool' page stops the
    run instead of retrying. The browse-edgar lookup in series_nport_filings() must be replaced before any re-run
    that is not fully cached (see the note there).
  * ProShares and Direxion: User-Agent 'research-script/1.0', at least 1 s between requests; HTTP 429 stops the
    run. Issuer data: private research use, aggregates only, with attribution to the issuer.
"""
from __future__ import annotations

import hashlib
import html
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402
from data_terms import DEFAULT_UA, RateLimiter, get_checked, sec_user_agent, yahoo_blocked  # noqa: E402

CACHE = ROOT / "data" / "cache_N1"
(CACHE / "proshares").mkdir(parents=True, exist_ok=True)
(CACHE / "edgar").mkdir(parents=True, exist_ok=True)
UA_WEB = {"User-Agent": DEFAULT_UA}     # ProShares and Direxion: honest generic User-Agent
WEB_LIMIT = RateLimiter(1.0)            # at least 1 s between ProShares / Direxion requests
EDGAR_LIMIT = RateLimiter(0.2)          # one limiter for every SEC EDGAR request: at most 5 per second
SEC_REFUSAL_MARKERS = (b"Undeclared Automated Tool", b"Request Rate Threshold Exceeded")

# ticker -> (underlying, leverage, issuer). Leverage changes handled in LEV_CHANGES.
LETFS = {
    # QQQ (ProShares only)
    "TQQQ": ("QQQ", 3, "ps"), "SQQQ": ("QQQ", -3, "ps"), "QLD": ("QQQ", 2, "ps"), "QID": ("QQQ", -2, "ps"),
    "PSQ": ("QQQ", -1, "ps"),
    # SPY
    "UPRO": ("SPY", 3, "ps"), "SPXU": ("SPY", -3, "ps"), "SSO": ("SPY", 2, "ps"), "SDS": ("SPY", -2, "ps"),
    "SH": ("SPY", -1, "ps"), "SPXL": ("SPY", 3, "dx"), "SPXS": ("SPY", -3, "dx"),
    # DIA (ProShares only)
    "UDOW": ("DIA", 3, "ps"), "SDOW": ("DIA", -3, "ps"), "DDM": ("DIA", 2, "ps"), "DXD": ("DIA", -2, "ps"),
    "DOG": ("DIA", -1, "ps"),
    # IWM
    "URTY": ("IWM", 3, "ps"), "SRTY": ("IWM", -3, "ps"), "UWM": ("IWM", 2, "ps"), "TWM": ("IWM", -2, "ps"),
    "RWM": ("IWM", -1, "ps"), "TNA": ("IWM", 3, "dx"), "TZA": ("IWM", -3, "dx"),
    # semis
    "USD": ("SOXX", 2, "ps"), "SSG": ("SOXX", -2, "ps"), "SOXL": ("SOXX", 3, "dx"), "SOXS": ("SOXX", -3, "dx"),
    # financials
    "UYG": ("XLF", 2, "ps"), "SKF": ("XLF", -2, "ps"), "FAS": ("XLF", 3, "dx"), "FAZ": ("XLF", -3, "dx"),
    # biotech
    "LABU": ("XBI", 3, "dx"), "LABD": ("XBI", -3, "dx"),
    # gold miners (3x -> 2x on 2020-04-01)
    "NUGT": ("GDX", 3, "dx"), "DUST": ("GDX", -3, "dx"), "JNUG": ("GDXJ", 3, "dx"), "JDST": ("GDXJ", -3, "dx"),
    # energy (Direxion 3x -> 2x on 2020-04-01; ProShares DIG/DUG track DJ US Oil & Gas)
    "ERX": ("XLE", 3, "dx"), "ERY": ("XLE", -3, "dx"), "DIG": ("XLE", 2, "ps"), "DUG": ("XLE", -2, "ps"),
    # long Treasuries
    "UBT": ("TLT", 2, "ps"), "TBT": ("TLT", -2, "ps"), "TTT": ("TLT", -3, "ps"), "TMF": ("TLT", 3, "dx"),
    "TMV": ("TLT", -3, "dx"),
    # technology (extra underlying)
    "ROM": ("XLK", 2, "ps"), "REW": ("XLK", -2, "ps"), "TECL": ("XLK", 3, "dx"), "TECS": ("XLK", -3, "dx"),
    # single-stock LETFs (EDGAR N-PORT, 2022+)
    "TSLL": ("TSLA", 2, "np"), "TSLS": ("TSLA", -1, "np"), "TSLQ": ("TSLA", -1, "np"), "TSLT": ("TSLA", 2, "np"),
    "TSLR": ("TSLA", 2, "np"), "TSLZ": ("TSLA", -2, "np"),
    "NVDL": ("NVDA", 2, "np"), "NVDU": ("NVDA", 2, "np"), "NVDX": ("NVDA", 2, "np"), "NVDQ": ("NVDA", -2, "np"),
    "NVDD": ("NVDA", -1, "np"), "NVD": ("NVDA", -2, "np"),
    "MSTU": ("MSTR", 2, "np"), "MSTX": ("MSTR", 2, "np"), "MSTZ": ("MSTR", -2, "np"),
    "CONL": ("COIN", 2, "np"),
    "AAPU": ("AAPL", 2, "np"), "AAPD": ("AAPL", -1, "np"), "AMZU": ("AMZN", 2, "np"), "AMZD": ("AMZN", -1, "np"),
    "MSFU": ("MSFT", 2, "np"), "MSFD": ("MSFT", -1, "np"), "GGLL": ("GOOGL", 2, "np"), "GGLS": ("GOOGL", -1, "np"),
    "METU": ("META", 2, "np"), "METD": ("META", -1, "np"), "PLTU": ("PLTR", 2, "np"), "AMDL": ("AMD", 2, "np"),
    "NFXL": ("NFLX", 2, "np"), "AVL": ("AVGO", 2, "np"),
}
LEV_CHANGES = {t: ("2020-04-01", 2 * np.sign(LETFS[t][1])) for t in ["NUGT", "DUST", "JNUG", "JDST", "ERX", "ERY"]}

# Direxion fund-name aliases in pre-2019 filings (normalised: lower case, no 'direxion daily', 'shares', 'index')
DX_NAMES = {
    "SPXL": ["s&p 500 bull 3x", "large cap bull 3x"], "SPXS": ["s&p 500 bear 3x", "large cap bear 3x"],
    "TNA": ["small cap bull 3x"], "TZA": ["small cap bear 3x"],
    "SOXL": ["semiconductor bull 3x"], "SOXS": ["semiconductor bear 3x"],
    "FAS": ["financial bull 3x"], "FAZ": ["financial bear 3x"],
    "LABU": ["s&p biotech bull 3x"], "LABD": ["s&p biotech bear 3x"],
    "NUGT": ["gold miners bull 3x", "gold miners bull 2x"], "DUST": ["gold miners bear 3x", "gold miners bear 2x"],
    "JNUG": ["junior gold miners bull 3x", "junior gold miners bull 2x"],
    "JDST": ["junior gold miners bear 3x", "junior gold miners bear 2x"],
    "ERX": ["energy bull 3x", "energy bull 2x"], "ERY": ["energy bear 3x", "energy bear 2x"],
    "TMF": ["20+ year treasury bull 3x", "30-year treasury bull 3x", "20 year plus treasury bull 3x"],
    "TMV": ["20+ year treasury bear 3x", "30-year treasury bear 3x", "20 year plus treasury bear 3x"],
    "TECL": ["technology bull 3x"], "TECS": ["technology bear 3x"],
}
ALIAS = {a: t for t, al in DX_NAMES.items() for a in al}
DX_CIK = 1424958


def norm_name(s: str) -> str:
    s = s.lower().replace("®", " ").replace("\u00ae", " ")
    s = re.sub(r"direxion daily|shares|shs|index|etf|\btm\b", " ", s)
    s = re.sub(r"[^a-z0-9&+\-\. ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = s.replace("3 x", "3x").replace("2 x", "2x")
    return s


# ----------------------------------------------------------------------------- HTTP with cache
def cached_get(url: str, sec: bool = True, binary: bool = False):
    """GET with a file cache (data/cache_N1/edgar/, also used for the Direxion holdings files). sec=True: SEC EDGAR
    (declared User-Agent from SEC_USER_AGENT, shared 5-per-second limiter); sec=False: issuer website
    (research-script/1.0, at least 1 s between requests). HTTP 429, or the SEC refusal page, raises at once."""
    h = hashlib.md5(url.encode()).hexdigest()
    p = CACHE / "edgar" / h
    if p.exists():
        b = p.read_bytes()
        return b if binary else b.decode("latin-1")
    if sec:
        headers, limiter = {"User-Agent": sec_user_agent(), "Accept-Encoding": "gzip, deflate"}, EDGAR_LIMIT
    else:
        headers, limiter = UA_WEB, WEB_LIMIT
    for attempt in range(3):
        limiter.wait()
        try:
            with requests.Session() as s:     # one request; every hop passes check_fetch_allowed()
                r = get_checked(s, url, headers=headers, timeout=120)
        except requests.RequestException as e:
            print("err", e, url)
            time.sleep(3 * (attempt + 1))
            continue
        if r.status_code == 429 or (sec and any(m in r.content[:20000] for m in SEC_REFUSAL_MARKERS)):
            raise RuntimeError(f"HTTP {r.status_code} from {url}: the server refused the request (rate limit or "
                               "undeclared automated tool). Stopped instead of retrying.")
        if r.status_code == 200:
            p.write_bytes(r.content)
            return r.content if binary else r.content.decode("latin-1")
        if r.status_code in (500, 502, 503, 504):
            time.sleep(5 * (attempt + 1))
            continue
        print("HTTP", r.status_code, url)
        return None
    return None


# ----------------------------------------------------------------------------- ProShares
def proshares_aum(t: str) -> pd.Series | None:
    p = CACHE / "proshares" / f"{t}.csv"
    if not p.exists() or p.stat().st_size < 1000:
        WEB_LIMIT.wait()
        with requests.Session() as s:         # one request; every hop passes check_fetch_allowed()
            r = get_checked(s, f"https://accounts.profunds.com/etfdata/ByFund/{t}-historical_nav.csv",
                            headers=UA_WEB, timeout=120)
        if r.status_code == 429:
            raise RuntimeError(f"HTTP 429 from ProShares for {t}; stopped instead of retrying.")
        if r.status_code != 200:
            print("proshares fail", t, r.status_code)
            return None
        p.write_bytes(r.content)
    d = pd.read_csv(p)
    d["Date"] = pd.to_datetime(d["Date"], format="%m/%d/%Y")
    d = d.set_index("Date").sort_index()
    a = pd.to_numeric(d["Assets Under Management"], errors="coerce")
    a = a[~a.index.duplicated(keep="last")]
    return a.rename(t)


# ----------------------------------------------------------------------------- EDGAR: filing lists
def submissions(cik: int) -> pd.DataFrame:
    js = json.loads(cached_get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))
    frames = [pd.DataFrame(js["filings"]["recent"])]
    for f in js["filings"].get("files", []):
        j2 = json.loads(cached_get(f"https://data.sec.gov/submissions/{f['name']}"))
        frames.append(pd.DataFrame(j2))
    df = pd.concat(frames, ignore_index=True)
    return df[["accessionNumber", "filingDate", "reportDate", "form", "primaryDocument"]]


def series_nport_filings(series_id: str) -> list[tuple[str, str]]:
    # TO REPLACE BEFORE ANY RE-RUN: /cgi-bin/browse-edgar is disallowed for robots by www.sec.gov/robots.txt
    # ("Disallow: /cgi-bin"). The round-3 responses are cached in data/cache_N1/edgar/ and a fully cached re-run makes
    # no request here, but any new lookup must go through the EDGAR submissions JSON (data.sec.gov/submissions/) or
    # the Form N-PORT data sets instead. (The SEC's own RSS feeds link browse-edgar Atom URLs, and scanning the
    # submissions JSON of every trust costs more requests: decide on the replacement before re-running.)
    url = (f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={series_id}&type=NPORT-P&dateb="
           f"&owner=include&count=100&output=atom")
    x = cached_get(url)
    if x is None:
        return []
    acc = re.findall(r"<accession-number>([^<]+)</accession-number>", x)
    typ = re.findall(r"<filing-type>([^<]+)</filing-type>", x)
    return [(a, t) for a, t in zip(acc, typ)]


# ----------------------------------------------------------------------------- parsers
def parse_nsar(txt: str):
    """Return (period_end, {normalised series name: net assets $})."""
    m = re.search(r"^000 B000000 (\d{2}/\d{2}/\d{4})", txt, re.M)
    if not m:
        return None, {}
    pe = pd.Timestamp(pd.to_datetime(m.group(1), format="%m/%d/%Y"))
    names = {int(n): nm.strip() for n, nm in re.findall(r"^007 C02(\d{2})00 (.+)$", txt, re.M)}
    na = {}
    for n, v in re.findall(r"^074 T(\d{4})00\s+(-?\d+)", txt, re.M):
        n = int(n)
        if n in names:
            na[norm_name(names[n])] = float(v) * 1000.0
    return pe, na


def parse_schedules(doc: str):
    """N-Q / N-CSR(S): find '<Direxion Daily ...> Schedule of Investments ... <date>' and the next TOTAL NET ASSETS."""
    t = re.sub(r"<[^>]+>", " ", doc)
    t = html.unescape(t)
    t = re.sub(r"\s+", " ", t)
    heads = [m.start() for m in re.finditer(r"Schedule of Investments", t)]
    out = []
    for k, pos in enumerate(heads):
        back = t[max(0, pos - 200):pos]
        j = back.rfind("Direxion Daily")
        if j < 0:
            continue
        name = back[j:]
        nxt = heads[k + 1] if k + 1 < len(heads) else len(t)
        seg = t[pos:nxt]
        dm = re.search(r"(January|February|March|April|May|June|July|August|September|October|November|December)"
                       r"\s+(\d{1,2}),\s+(\d{4})", seg[:200])
        nm = re.search(r"TOTAL NET ASSETS[^$]{0,60}\$\s*([\d,]+)", seg)
        if dm is None or nm is None:
            continue
        dt = pd.Timestamp(pd.to_datetime(f"{dm.group(1)} {dm.group(2)} {dm.group(3)}"))
        out.append((dt, norm_name(name), float(nm.group(1).replace(",", ""))))
    return out


def parse_nport(xml: str):
    g = lambda tag: re.findall(r"<(?:\w+:)?%s>([^<]*)<" % tag, xml)  # noqa: E731
    try:
        rep = pd.Timestamp(g("repPdDate")[0])
        na = float(g("netAssets")[0])
    except (IndexError, ValueError):
        return None
    sid = g("seriesId")[0] if g("seriesId") else None
    flows = []
    for k in (1, 2, 3):
        m = re.search(r'<mon%dFlow redemption="([-\d.Ee+]*)" reinvestment="([-\d.Ee+]*)" sales="([-\d.Ee+]*)"' % k, xml)
        flows.append((float(m.group(3) or 0) + float(m.group(2) or 0) - float(m.group(1) or 0)) if m else np.nan)
    m = re.search(r'<monthlyTotReturn [^>]*rtn1="([-\d.Ee+]*)" rtn2="([-\d.Ee+]*)" rtn3="([-\d.Ee+]*)"', xml)
    rets = [float(x) / 100 if x not in ("", None) else np.nan for x in m.groups()] if m else [np.nan] * 3
    # Only the exact fiscal-quarter-end netAssets is used.  (Back-computing month-end AUM from the reported monthly
    # flows/returns was tested and rejected: the flow fields are inconsistent with quarter-to-quarter changes in
    # implied shares outstanding, e.g. SOXL 2022Q3 net 'flows' of +$5.1bn vs +$1.4bn implied by share changes.)
    anchors = [(rep, na)]
    return sid, anchors


# ----------------------------------------------------------------------------- build
def frozen_yahoo_anchors() -> dict:
    """Round-3 Yahoo 'totalAssets' anchors kept in letf_aum_anchors.csv: frozen local Yahoo data, reused read-only
    (the lookup itself is disabled)."""
    p = CACHE / "letf_aum_anchors.csv"
    if not p.exists():
        return {}
    a = pd.read_csv(p, parse_dates=["date"])
    a = a[a.source == "yahoo_totalassets"]
    return {r.ticker: (r.date, float(r.net_assets)) for r in a.itertuples()}


def main():
    frozen_yahoo = frozen_yahoo_anchors()   # read before letf_aum_anchors.csv is rewritten below
    close = core.load("y3_daily_close")
    spy = core.load("y3_daily_ret")["SPY"].dropna()
    tdays = spy.index[spy.index <= "2026-12-29"]
    anchors = []  # (ticker, date, net_assets, source)

    # --- Direxion pre-2019 (N-SAR, N-Q, N-CSR, N-CSRS)
    sub = submissions(DX_CIK)
    sub["filingDate"] = pd.to_datetime(sub["filingDate"])
    pre = sub[(sub.filingDate >= "2009-01-01") & (sub.filingDate <= "2019-12-31")]
    nsar = pre[pre.form.isin(["NSAR-A", "NSAR-B"])]
    print("N-SAR filings:", len(nsar))
    unmatched = set()
    for _, r in nsar.iterrows():
        acc = r.accessionNumber.replace("-", "")
        txt = cached_get(f"https://www.sec.gov/Archives/edgar/data/{DX_CIK}/{acc}/{r.primaryDocument}")
        if txt is None:
            continue
        pe, na = parse_nsar(txt)
        for nm, v in na.items():
            if nm in ALIAS:
                anchors.append((ALIAS[nm], pe, v, "nsar"))
            else:
                unmatched.add(nm)
    nq = pre[pre.form.isin(["N-Q"]) | (pre.form.isin(["N-CSR", "N-CSRS"]) & (pre.filingDate >= "2018-01-15"))]
    print("N-Q / N-CSR(S) filings:", len(nq))
    for _, r in nq.iterrows():
        acc = r.accessionNumber.replace("-", "")
        doc = cached_get(f"https://www.sec.gov/Archives/edgar/data/{DX_CIK}/{acc}/{r.primaryDocument}")
        if doc is None:
            continue
        for dt, nm, v in parse_schedules(doc):
            if nm in ALIAS:
                anchors.append((ALIAS[nm], dt, v, r.form.lower()))
            else:
                unmatched.add(nm)
    (CACHE / "unmatched_names.txt").write_text("\n".join(sorted(unmatched)))

    # --- N-PORT (Direxion + single-stock issuers), via series ids
    mf = json.loads(cached_get("https://www.sec.gov/files/company_tickers_mf.json"))
    tick2 = {row[3]: (row[0], row[1]) for row in mf["data"]}
    for t, (u, L, iss) in LETFS.items():
        if iss == "ps" or t not in tick2:
            if iss != "ps":
                print("no series id", t)
            continue
        cik, sid = tick2[t]
        fl = [a for a, ty in series_nport_filings(sid) if ty == "NPORT-P"]
        for a in fl:
            xml = cached_get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{a.replace('-', '')}/primary_doc.xml")
            if xml is None:
                continue
            res = parse_nport(xml)
            if res is None:
                continue
            s2, anc = res
            if s2 is not None and s2 != sid:
                continue
            for k, (dt, v) in enumerate(anc):
                anchors.append((t, dt, v, "nport" if k == 0 else "nport_back"))
        print(t, "nport filings", len(fl))

    # --- current anchors: Direxion holdings CSV shares * close; for others the frozen round-3 Yahoo totalAssets
    last_day = tdays[-1]
    for t, (u, L, iss) in LETFS.items():
        if iss == "ps":
            continue
        shares = None
        txt = cached_get(f"https://www.direxion.com/holdings/{t}.csv", sec=False)
        if txt and "Shares Outstanding" in txt[:400]:
            m = re.search(r"Shares Outstanding:\s*([\d,]+)", txt[:400])
            if m:
                shares = float(m.group(1).replace(",", ""))
        if shares is not None and t in close.columns and np.isfinite(close[t].get(last_day, np.nan)):
            anchors.append((t, last_day, shares * close[t][last_day], "dx_holdings"))
            continue
        if t in frozen_yahoo:   # round 3 asked Yahoo for 'totalAssets' here; that lookup is disabled
            anchors.append((t, *frozen_yahoo[t], "yahoo_totalassets"))
            continue
        yahoo_blocked(f"'totalAssets' lookup for {t} in experiments/N1_fetch_aum.py (no Direxion holdings anchor and "
                      "no frozen round-3 value)")

    A = pd.DataFrame(anchors, columns=["ticker", "date", "net_assets", "source"])
    A = A[(A.net_assets > 0) & (A.date >= "2006-01-01") & (A.date <= "2026-12-31")]  # drops a typo date (2106)
    A = A.sort_values(["ticker", "date", "source"])
    # prefer exact quarter-end values over back-computed ones when dates coincide
    pri = {"nsar": 0, "n-q": 0, "n-csr": 0, "n-csrs": 0, "nport": 0, "dx_holdings": 0, "yahoo_totalassets": 1,
           "nport_back": 2}
    A["pri"] = A.source.map(pri).fillna(3)
    A["month"] = A.date.dt.to_period("M")
    A = A.sort_values(["ticker", "month", "pri"]).drop_duplicates(["ticker", "month"], keep="first")
    A = A.drop(columns=["pri", "month"])
    A.to_csv(CACHE / "letf_aum_anchors.csv", index=False)
    print(A.groupby("ticker").agg(n=("date", "size"), first=("date", "min"), last=("date", "max")).to_string())

    # --- daily AUM
    out = {}
    for t, (u, L, iss) in LETFS.items():
        if iss == "ps":
            s = proshares_aum(t)
            if s is not None:
                out[t] = s.reindex(tdays)
            continue
        if t not in close.columns:
            print("no price", t)
            continue
        px = close[t].reindex(tdays)
        live = px.dropna()
        if live.empty:
            continue
        a = A[A.ticker == t]
        if a.empty:
            print("no anchors", t)
            continue
        sh = {}
        for _, r in a.iterrows():
            d = tdays[tdays <= r.date]
            if len(d) == 0:
                continue
            d = d[-1]
            if d < live.index[0] or not np.isfinite(px.get(d, np.nan)):
                continue
            sh[d] = r.net_assets / px[d]
        if not sh:
            continue
        sh = pd.Series(sh).sort_index()
        # seed anchor at inception (assume ~$2.5M seed) if the first anchor is > 60 trading days after inception
        inc = live.index[0]
        if len(tdays[(tdays >= inc) & (tdays <= sh.index[0])]) > 60:
            sh.loc[inc] = 2.5e6 / px[inc]
            sh = sh.sort_index()
        ls = np.log(sh)
        full = pd.Series(np.nan, index=live.index)
        full.loc[ls.index.intersection(full.index)] = ls.reindex(full.index.intersection(ls.index))
        full = full.interpolate(method="time", limit_area="inside").ffill().bfill()
        out[t] = (np.exp(full) * live).reindex(tdays)
    AUM = pd.DataFrame(out)
    AUM.to_parquet(CACHE / "letf_aum_daily.parquet")
    meta = pd.DataFrame([{"ticker": t, "underlying": u, "leverage": L, "source": iss,
                          "lev_change_date": LEV_CHANGES.get(t, (None, None))[0],
                          "lev_after": LEV_CHANGES.get(t, (None, None))[1]} for t, (u, L, iss) in LETFS.items()])
    meta.to_csv(CACHE / "letf_meta_n1.csv", index=False)
    yr = AUM.groupby(AUM.index.year).median() / 1e9
    print((yr.T.round(2)).to_string())


if __name__ == "__main__":
    main()
