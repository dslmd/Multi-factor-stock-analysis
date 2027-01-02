"""N5 data layer: per-ticker returns (fixing the y3_daily_ret weekend-row bug), CBOE VIX-family indices,
CBOE VX futures settlements (downloaded once, cached under data/cache_N5/), a replication of the
S&P 500 VIX Short-Term Futures Index (excess return, 4:15pm settlement based), constant-maturity
futures returns, and the Simon-Campasano (2014) front-month daily roll.

DATA BUG FOUND (round-3 panels): y3_daily_ret / y3_daily_ret_on are NaN on the first trading day after
every weekend / holiday for all non-crypto tickers, because the y3 panel index contains crypto weekend
rows (since 2014-09) and foreign/futures holiday rows, and returns were computed with .shift(1) on that
calendar.  ~17-20% of equity trading days (incl. 2018-02-05, 2020-02-24, 2020-03-16, 2024-08-05,
2025-04-07) are missing.  Here every return is recomputed on each ticker's own trading days.

Cboe requests (only for VX files missing from the cache): User-Agent research-script/1.0, at least 0.5 s between
requests (PoliteSession from src/fetch_cboe_indices.py, with a request log in data/cache_N5/download_log.jsonl), one URL
per contract (exact expiry date from the CFE rule, see vx_expiry), and a stop after 3 consecutive HTTP 403 answers.
Each request and each redirect hop passes data_terms.check_fetch_allowed() (through get_checked() in PoliteSession).
Cboe terms: one private copy for personal, non-commercial research; the files and daily series derived from them are
not republished (DATA_LICENSES.md).
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402

CACHE = ROOT / "data" / "cache_N5"
CACHE.mkdir(exist_ok=True)
RAW = CACHE / "vx_raw"
RAW.mkdir(exist_ok=True)
MONTH_CODES = "FGHJKMNQUVXZ"


# ----------------------------------------------------------------------------- equities / ETPs
def ticker_returns(tickers, start="1990-01-01"):
    """Close-to-close (adj), overnight (adj open / prev adj close) and intraday (close/open) returns, each
    ticker on its OWN trading days, then put on the union calendar of those tickers' trading days."""
    cache = CACHE / ("rets_" + "_".join(t.replace("^", "") for t in tickers) + ".pkl")
    if cache.exists():
        return pd.read_pickle(cache)
    A = core.load("y3_daily_adjclose")[tickers]
    C = core.load("y3_daily_close")[tickers]
    O = core.load("y3_daily_open")[tickers]
    out = {"r": {}, "on": {}, "id": {}, "px": {}}
    for t in tickers:
        a = A[t].dropna()
        a = a[a > 0]
        c = C[t].reindex(a.index)
        o = O[t].reindex(a.index)
        ao = o * a / c
        bad_open = ~(ao > 0) | ((ao / a.shift(1) - 1).abs() > 0.9)
        r = a.pct_change()
        on = ao / a.shift(1) - 1
        idr = a / ao - 1
        # if the open is missing / bad: book the whole day as overnight (conservative for next-open fills)
        on = on.where(~bad_open, r)
        idr = idr.where(~bad_open, 0.0)
        out["r"][t], out["on"][t], out["id"][t], out["px"][t] = r, on, idr, a
    res = {k: pd.DataFrame(v).loc[start:] for k, v in out.items()}
    pd.to_pickle(res, cache)
    return res


def cboe_index(name, col="CLOSE"):
    v = core.cboe_csv(name)  # data/raw/cboe_indices, cut at core.CBOE_ROUND3_END
    v.index = pd.to_datetime(v["DATE"], format="%m/%d/%Y")
    s = pd.to_numeric(v[col], errors="coerce")
    return s[s > 0].sort_index()


def vix_family():
    """CBOE official closes (4:15pm ET) with Yahoo fill where CBOE lacks history (VIX3M before 2009-09)."""
    Y = core.load("y3_daily_close")
    out = {}
    for nm, ytk, col in [("VIX", "^VIX", "CLOSE"), ("VIX3M", "^VIX3M", "CLOSE"), ("VIX9D", "^VIX9D", "CLOSE"),
                         ("VVIX", "^VVIX", "VVIX")]:
        cb = cboe_index(nm, col)
        yh = Y[ytk].dropna()
        out[nm] = cb.combine_first(yh[yh.index < cb.index.min()])
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- VX futures
def third_friday(y, m):
    d = pd.Timestamp(y, m, 1)
    return d + pd.Timedelta(days=(4 - d.weekday()) % 7 + 14)


def vx_nominal_expiry(y, m):
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    return third_friday(ny, nm) - pd.Timedelta(days=30)


def vx_expiry(y, m):
    """Final settlement date of the monthly VX contract (y, m), CFE rule: the Wednesday 30 days before the third Friday
    of the following month; if that Friday is an exchange holiday, 30 days before the business day preceding it; if the
    result is a holiday, the business day before it. Holidays: the NYSE calendar of src/fetch_cboe_indices.py. Matches
    the last trade date of all 247 expired contracts 2006-06..2026-12 in data/cache_N5/vx_raw/."""
    from fetch_cboe_indices import nyse_sessions
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    f3 = third_friday(ny, nm)
    sess = nyse_sessions(f3 - pd.Timedelta(days=60), f3 + pd.Timedelta(days=5))
    if f3 not in sess:
        f3 = sess[sess < f3][-1]
    d = f3 - pd.Timedelta(days=30)
    if d not in sess:
        d = sess[sess < d][-1]
    return d


_SESSION = None
_N403 = 0
MAX_CONSECUTIVE_403 = 3


def _get(url):
    """One Cboe file, or None if absent. Polite session (research-script/1.0, >= 0.5 s between requests, retries on
    429/5xx honouring Retry-After); raises after MAX_CONSECUTIVE_403 consecutive HTTP 403 answers."""
    global _SESSION, _N403
    from fetch_cboe_indices import PoliteSession, _data_terms   # no side effects beyond thread settings
    blocked = _data_terms().DataTermsBlocked                     # the class the session raises
    if _SESSION is None:
        _SESSION = PoliteSession(CACHE / "download_log.jsonl", min_interval=0.5, max_retries=3, timeout=30)
    try:
        r = _SESSION.get(url)
    except blocked:
        raise                    # a do-not-fetch or unsafe URL, or a redirect to one: stop, never read as 'absent'
    except Exception as e:  # noqa: BLE001  (network error after the session's retries)
        print(f"  Cboe request failed: {url}: {e!r}")
        return None
    if r.status_code == 403:
        _N403 += 1
        if _N403 >= MAX_CONSECUTIVE_403:
            raise RuntimeError(f"Cboe answered HTTP 403 to {_N403} consecutive requests (last: {url}); stopped.")
        return None
    _N403 = 0
    if r.status_code == 200 and len(r.text) > 500 and "Trade Date" in r.text[:200]:
        return r.text
    return None


def fetch_vx(first=(2006, 6), last=(2027, 8), verbose=True):
    """Daily settlement of every monthly VX contract (CBOE CFE public files)."""
    out = CACHE / "vx_settle_long.parquet"
    if out.exists():
        return pd.read_parquet(out)
    frames = []
    for y in range(first[0], last[0] + 1):
        for m in range(1, 13):
            if (y, m) < first or (y, m) > last:
                continue
            f = RAW / f"VX_{y}{m:02d}.csv"
            if f.exists():
                txt = f.read_text()
            else:
                txt = None
                if y <= 2013:
                    code = MONTH_CODES[m - 1] + f"{y % 100:02d}"
                    txt = _get(f"https://cdn.cboe.com/resources/futures/archive/volume-and-price/CFE_{code}_VX.csv")
                if txt is None:   # one request per contract: the file is named after the exact expiry date
                    d = vx_expiry(y, m).date()
                    txt = _get(f"https://cdn.cboe.com/data/us/futures/market_statistics/historical_data/VX/VX_{d}.csv")
                if txt is None:
                    if verbose:
                        print(f"  VX {y}-{m:02d}: not found")
                    continue
                f.write_text(txt)
            df = pd.read_csv(io.StringIO(txt))
            df.columns = [c.strip() for c in df.columns]
            d = pd.to_datetime(df["Trade Date"], format="mixed")
            st = pd.to_numeric(df["Settle"], errors="coerce").where(lambda x: x > 0)
            vol = pd.to_numeric(df.get("Total Volume", np.nan), errors="coerce")
            oi = pd.to_numeric(df.get("Open Interest", np.nan), errors="coerce")
            g = pd.DataFrame({"date": d, "settle": st, "volume": vol, "oi": oi, "cy": y, "cm": m})
            g = g.dropna(subset=["settle"])
            # pre-2007-03-26 contracts were quoted at 10x the VIX level
            old = (g["date"] < "2007-03-26") & (g["settle"] > 50)
            g.loc[old, "settle"] = g.loc[old, "settle"] / 10.0
            last_d = g["date"].max()
            nom = vx_nominal_expiry(y, m)
            # live (unexpired) contracts: the file ends at the data date, not at expiry -> use nominal expiry
            g["expiry"] = last_d if last_d >= nom - pd.Timedelta(days=5) else nom
            frames.append(g)
    vx = pd.concat(frames, ignore_index=True)
    vx = vx.drop_duplicates(subset=["date", "cy", "cm"], keep="last")
    vx.to_parquet(out)
    return vx


def vx_panel(vx):
    S = vx.pivot_table(index="date", columns="expiry", values="settle", aggfunc="last").sort_index()
    S = S.loc["2007-03-26":]
    return S


def st_index_er(S, cal=None, kind="st"):
    """Replicate an S&P VIX futures index (excess return) from settlements.
    kind='st': short-term (rolls 1st->2nd month daily over the roll period, S&P methodology).
    Weights fixed at the close of t-1, applied to settlement changes t-1 -> t.
    Returns daily ER returns and the weight table (front expiry, weight on front)."""
    cal = S.index if cal is None else cal
    exps = np.array(sorted(S.columns))
    Sv = S.reindex(cal)
    calv = np.array(cal)
    # business-day position of each date
    pos = {d: i for i, d in enumerate(calv)}
    # position of each expiry in the calendar (expiry days are CFE business days)
    exp_pos = np.searchsorted(calv, exps)
    W = []  # list of (date, {expiry: weight})
    for i, t in enumerate(calv):
        k = np.searchsorted(exps, t, side="right")  # first expiry > t
        if k == 0 or k + 1 >= len(exps):
            W.append(None)
            continue
        E0, E1, E2 = exps[k - 1], exps[k], exps[k + 1]
        dt = exp_pos[k] - exp_pos[k - 1]            # bdays in [E0, E1)
        dr = exp_pos[k] - i - 1                      # bdays in (t, E1)
        w1 = max(dr, 0) / dt
        W.append({E1: w1, E2: 1.0 - w1})
    r = np.full(len(calv), np.nan)
    for i in range(1, len(calv)):
        w = W[i - 1]
        if w is None:
            continue
        num = den = 0.0
        ok = True
        for e, wt in w.items():
            if wt == 0:
                continue
            f1 = Sv.at[calv[i], e] if e in Sv.columns else np.nan
            f0 = Sv.at[calv[i - 1], e] if e in Sv.columns else np.nan
            if not (np.isfinite(f1) and np.isfinite(f0)):
                ok = False
                break
            num += wt * f1
            den += wt * f0
        if ok and den > 0:
            r[i] = num / den - 1
    front_w = pd.Series([max(w.values()) if w else np.nan for w in W], index=cal)
    return pd.Series(r, index=cal, name="ST_ER"), front_w


def cm_returns(S, taus=(30, 60, 90, 120, 150, 180), cal=None):
    """Tradable constant-maturity futures returns: linear interpolation (in calendar days to expiry) between
    the two contracts bracketing t+tau (front contract only if t+tau precedes the first expiry); weights
    fixed at t-1.  Also returns the CM price levels (interpolated settlements)."""
    cal = S.index if cal is None else cal
    Sv = S.reindex(cal)
    exps = np.array(sorted(S.columns))
    calv = np.array(cal)
    R = {tau: np.full(len(calv), np.nan) for tau in taus}
    P = {tau: np.full(len(calv), np.nan) for tau in taus}
    Wprev = {tau: None for tau in taus}
    vals = Sv.values
    colpos = {e: j for j, e in enumerate(Sv.columns)}
    for i, t in enumerate(calv):
        live = exps[exps > t]
        for tau in taus:
            target = t + np.timedelta64(tau, "D")
            j = np.searchsorted(live, target)
            if len(live) < 2:
                w = None
            elif j == 0:
                w = {live[0]: 1.0}
            elif j >= len(live):
                w = None
            else:
                ea, eb = live[j - 1], live[j]
                wa = (eb - target) / (eb - ea)
                w = {ea: float(wa), eb: float(1 - wa)}
            if w is not None:
                pv = sum(wt * vals[i, colpos[e]] for e, wt in w.items())
                P[tau][i] = pv
            wp = Wprev[tau]
            if wp is not None and i > 0:
                num = sum(wt * vals[i, colpos[e]] for e, wt in wp.items())
                den = sum(wt * vals[i - 1, colpos[e]] for e, wt in wp.items())
                if np.isfinite(num) and np.isfinite(den) and den > 0:
                    R[tau][i] = num / den - 1
            Wprev[tau] = w
    Rr = pd.DataFrame({f"CM{t}": R[t] for t in taus}, index=cal)
    Pp = pd.DataFrame({f"CM{t}": P[t] for t in taus}, index=cal)
    return Rr, Pp


def sc_daily_roll(S, vix, min_bdays=10, cal=None):
    """Simon & Campasano (2014): daily roll = (F_front - VIX) / business days to settlement, using the
    front contract with at least `min_bdays` business days to settlement."""
    cal = S.index if cal is None else cal
    Sv = S.reindex(cal)
    exps = np.array(sorted(S.columns))
    calv = np.array(cal)
    exp_pos = np.searchsorted(calv, exps)
    out = np.full(len(calv), np.nan)
    basis = np.full(len(calv), np.nan)
    for i, t in enumerate(calv):
        k = np.searchsorted(exps, t, side="right")
        while k < len(exps) and exp_pos[k] - i < min_bdays:
            k += 1
        if k >= len(exps):
            continue
        e = exps[k]
        f = Sv.at[t, e]
        v = vix.get(t, np.nan)
        bd = exp_pos[k] - i
        if np.isfinite(f) and np.isfinite(v) and bd > 0:
            basis[i] = f - v
            out[i] = (f - v) / bd
    return pd.Series(out, index=cal, name="sc_roll"), pd.Series(basis, index=cal, name="basis")
