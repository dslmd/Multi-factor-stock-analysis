#!/usr/bin/env python3
"""N9A audit of N9 (ETF-flow spillover), DATA LAYER.  Independent re-implementation: no N9 code is imported.

Reads (read-only): data/clean/stk_universe.csv, yahoo_{adjclose,close,open,volume}.parquet (Yahoo stock panel, NYSE
calendar), y3_daily_{ret,ret_id,adjclose,close,open,volume}.parquet (ETFs; own-calendar returns), the Wikipedia
'date added' list N9 used, and the fja05680/sp500 point-in-time S&P 500 ticker-interval file downloaded to
data/cache_N9A/sp500_hist/ (one row per membership spell, point-in-time tickers, checked against S&P announcements).

Builds and caches (data/cache_N9A/panel.npz):
  * stock returns r (own cleaning rules) and intraday returns r_id (trusted 2008+ only),
  * ETF returns er / eid and dollar volume edv aligned to the stock calendar, plus a 'suspicious open' flag,
  * membership:  cur_idx (current S&P index), added (Wikipedia date added, current S&P 500 members only),
    pit500 (T x N point-in-time S&P 500 membership: ticker match + company-name check + hand-verified renames),
  * abnormal returns: model A = N9's definition re-implemented (r_j - beta_j * EW return of same-index-group stocks in
    other GICS sectors, beta 252d past-only shrunk 2/3 OLS + 1/3, sigma = past std of AR);
    model B = SPY market model (alpha + beta, 252d past-only OLS, sigma = in-window residual s.d.),
  * mega-cap shocks: z_n9 (N9's definition: no intercept, shrunk beta, past std of residuals) and z_b (model B).
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
CACHE = ROOT / "data" / "cache_N9A"
CACHE.mkdir(parents=True, exist_ok=True)
IVF = CACHE / "sp500_hist" / "sp500_ticker_intervals.csv"
WIKI = ROOT / "data" / "raw" / "other" / "sp500_date_added_wikipedia.csv"
T0 = time.time()

WIN, MINP = 252, 126
MEGAS = {"TSLA": "XLY", "AMZN": "XLY", "NVDA": "XLK", "AAPL": "XLK", "MSFT": "XLK", "AVGO": "XLK",
         "GOOGL": "XLC", "META": "XLC", "JPM": "XLF", "XOM": "XLE", "LLY": "XLV", "UNH": "XLV"}
ETFS = ["SPY", "XLK", "XLY", "XLC", "XLF", "XLE", "XLV", "XLB", "XLI", "XLP", "XLU", "XLRE"]

# ------------------------------------------------------------------ point-in-time membership: manual decisions
# (universe ticker, interval company): the ticker was REUSED by a different company; the Yahoo series is not that firm
REJECT = {("NSP", "Northern States Power"), ("CSR", "Central and South West"), ("MD", "McDonnell Douglas"),
          ("FCN", "First Chicago NBD"), ("AIT", "Ameritech"), ("AN", "Amoco"), ("GAP", "Great Atlantic & Pacific Tea"),
          ("BBT", "BB&T Corporation"),          # Yahoo BBT = Berkshire Hills/Beacon Financial (data from 2000-06)
          ("C", "Chrysler"), ("CCI", "Citigroup"), ("CNC", "Conseco"), ("WM", "Washington Mutual"),
          ("ITT", "ITT Corporation"),           # old ITT Corp (hotels); Yahoo ITT = ITT Industries lineage
          ("WEN", "Wendy's International")}     # Yahoo WEN before 2008-09-29 is Triarc (~$5, thin volume)
# names that differ only because the same company was renamed (accept the ticker-matched interval)
ACCEPT_NAME = {"APA", "ATI", "AVGO", "BXP", "CME", "CNX", "CVX", "EL", "FTI", "GOOG", "GOOGL", "HPQ", "ICE", "LH", "NOV",
               "NTAP", "OI", "PCG", "RTX", "TEL", "WEC", "XOM", "YUM"}
# (old point-in-time ticker, universe ticker): same company traded under an earlier ticker
RENAMES = [("GPS", "GAP"), ("HDI", "HOG"), ("IIN", "ITT"), ("SRV", "SCI"), ("FBHS", "FBIN"), ("NCR", "VYX"),
           ("LTD", "BBWI"), ("LB", "BBWI"), ("CTL", "LUMN"), ("FD", "M"), ("LUK", "JEF"), ("WPO", "GHC"),
           ("FTN", "FHN"), ("WTHG", "WOR"), ("UA.C", "UA"),
           # current S&P 500 names (only matter for spells before their Wikipedia date added)
           ("AOC", "AON"), ("BGEN", "BIIB"), ("BHI", "BKR"), ("BHGE", "BKR"), ("BK", "BNY"), ("BLL", "BALL"),
           ("CUM", "CMI"), ("CHV", "CVX"), ("PEAK", "DOC"), ("RE", "EG"), ("FI", "FISV"), ("LTR", "L"), ("MMC", "MRSH"),
           ("MWD", "MS"), ("MOT", "MSI"), ("RGBK", "RF"), ("SCH", "SCHW"), ("WMI", "WM"), ("WLTW", "WTW"),
           ("ZMH", "ZBH"), ("PCLN", "BKNG"), ("CBG", "CBRE"), ("DLPH", "APTV"), ("UTX", "RTX"), ("FB", "META"),
           ("CMCSK", "CMCSA")]
SPECIAL = [("UA", "UAA", "2014-05-01", "2016-12-07")]   # class A traded as 'UA' until 2016-12-07
TRIM_START = {"UA": "2016-04-08"}                      # class C (today's UA) joined on 2016-04-08 as UA.C


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def _toks(s):
    s = str(s).lower()
    s = re.sub(r"\[.*?\]|\(.*?\)", "", s).replace("&", " and ")
    stop = {"inc", "corp", "corporation", "co", "company", "companies", "ltd", "plc", "group", "holdings", "holding",
            "the", "and", "of", "class", "a", "b", "c", "n", "v", "sa", "nv", "lp", "llc", "international", "intl",
            "incorporated"}
    return [t for t in re.sub(r"[^a-z0-9 ]", " ", s).split() if t not in stop]


def _name_ok(a, b):
    a, b = _toks(a), _toks(b)
    return bool(a) and bool(b) and (a[0] == b[0] or a[0] in b or b[0] in a)


def pit_intervals(u: pd.DataFrame) -> tuple[dict, list]:
    """Universe ticker -> list of (start, end) S&P 500 spells (end exclusive). Returns also an audit log."""
    iv = pd.read_csv(IVF, parse_dates=["start_date", "end_date"])
    iv["yt"] = iv["ticker"].str.replace(".", "-", regex=False)
    names = dict(zip(u["Ticker"], u["name"]))
    out: dict[str, list] = {t: [] for t in u["Ticker"]}
    audit = []
    far = pd.Timestamp("2100-01-01")
    for _, x in iv.iterrows():
        t = x["yt"]
        if t not in out:
            continue
        if (t, x["company"]) in REJECT:
            audit.append(("reject", t, x["company"], str(x["start_date"].date())))
            continue
        if not (_name_ok(x["company"], names[t]) or t in ACCEPT_NAME):
            audit.append(("name_mismatch_dropped", t, x["company"], str(x["start_date"].date())))
            continue
        s = x["start_date"]
        if t in TRIM_START:
            s = max(s, pd.Timestamp(TRIM_START[t]))
        out[t].append((s, x["end_date"] if pd.notna(x["end_date"]) else far))
    for old, new in RENAMES:
        rows = iv[iv["ticker"] == old]
        for _, x in rows.iterrows():
            if new in out:
                out[new].append((x["start_date"], x["end_date"] if pd.notna(x["end_date"]) else far))
                audit.append(("rename", new, f"{old}: {x['company']}", str(x["start_date"].date())))
    for old, new, a, b in SPECIAL:
        out[new].append((pd.Timestamp(a), pd.Timestamp(b)))
    return out, audit


def pit_matrix(dates: pd.DatetimeIndex, tickers: list, spells: dict) -> np.ndarray:
    M = np.zeros((len(dates), len(tickers)), bool)
    dv = dates.values
    for j, t in enumerate(tickers):
        for s, e in spells.get(t, []):
            M[:, j] |= (dv >= np.datetime64(s)) & (dv < np.datetime64(e))
    return M


# ------------------------------------------------------------------ rolling regressions (past-only)
def rolling_ols(Y: pd.DataFrame, X: pd.DataFrame, win=WIN, minp=MINP, intercept=True):
    """Column-wise rolling OLS of Y on X (same shape). Coefficients for row t use rows t-win..t-1.
    Returns alpha, beta, residual s.d. (n-2 dof) as DataFrames."""
    m = Y.notna() & X.notna()
    Yv, Xv = Y.where(m), X.where(m)
    n = m.astype(float).rolling(win, min_periods=1).sum()
    rs = lambda Z: Z.rolling(win, min_periods=1).sum()  # noqa: E731
    Sx, Sy, Sxx, Syy, Sxy = rs(Xv), rs(Yv), rs(Xv * Xv), rs(Yv * Yv), rs(Xv * Yv)
    ok = n >= minp
    if intercept:
        mx, my = Sx / n, Sy / n
        vx, vy, cxy = Sxx / n - mx ** 2, Syy / n - my ** 2, Sxy / n - mx * my
    else:
        mx = my = 0.0
        vx, vy, cxy = Sxx / n, Syy / n, Sxy / n
    beta = (cxy / vx.where(vx > 0)).where(ok)
    alpha = (my - beta * mx) if intercept else beta * 0.0
    ssr = (n * (vy - beta * cxy)).clip(lower=0)
    sd = np.sqrt(ssr / (n - (2 if intercept else 1))).where(ok)
    return alpha.shift(1), beta.shift(1), sd.shift(1)


# ------------------------------------------------------------------ build
def build(force=False):
    f = CACHE / "panel.npz"
    if f.exists() and not force:
        z = np.load(f, allow_pickle=True)
        P = {k: z[k] for k in z.files}
        P["dates"] = pd.DatetimeIndex(P["dates"])
        return P
    u = pd.read_csv(CLEAN / "stk_universe.csv")
    u["sub"] = u["subindustry"].astype(str).str.replace(r"\[.*\]", "", regex=True).str.strip()
    adj = pd.read_parquet(CLEAN / "yahoo_adjclose.parquet")
    tick = [t for t in u["Ticker"] if t in adj.columns]
    u = u.set_index("Ticker").loc[tick].reset_index()
    cols = tick
    adj = adj[cols].loc["1995-01-03":]
    cl = pd.read_parquet(CLEAN / "yahoo_close.parquet", columns=cols).loc["1995-01-03":]
    op = pd.read_parquet(CLEAN / "yahoo_open.parquet", columns=cols).loc["1995-01-03":]
    vo = pd.read_parquet(CLEAN / "yahoo_volume.parquet", columns=cols).loc["1995-01-03":]
    dates = adj.index
    log("prices loaded", adj.shape)
    # --- stock returns on each stock's own calendar (drop NaN before differencing == divide by last valid price)
    adj = adj.where(adj > 0)
    r = (adj / adj.ffill().shift(1) - 1).where(adj.notna())
    r1 = r.shift(-1)
    two = (1 + r) * (1 + r1) - 1
    spike = ((r.abs() > 0.3) & (r1.abs() > 0.3) & (np.sign(r) != np.sign(r1))
             & (two.abs() < 0.25 * np.maximum(r.abs(), r1.abs())))
    bad = (r.abs() > 1.0) | spike | spike.shift(1, fill_value=False)
    n_bad = int(bad.values.sum())
    r = r.mask(bad)
    clp, opp = cl.where(cl > 0), op.where(op > 0)
    rid = clp / opp - 1
    stale = (opp - clp.ffill().shift(1)).abs() < 1e-9
    rid = rid.mask(stale | (rid.abs() > 0.5) | bad | r.isna())
    dv = (cl * vo).where(vo > 0)
    log("returns built; masked cells", n_bad)
    # --- ETFs (y3 own-calendar returns) aligned to the stock calendar; verify against own computation
    er = pd.read_parquet(CLEAN / "y3_daily_ret.parquet", columns=ETFS)
    eid = pd.read_parquet(CLEAN / "y3_daily_ret_id.parquet", columns=ETFS)
    eadj = pd.read_parquet(CLEAN / "y3_daily_adjclose.parquet", columns=ETFS)
    ecl = pd.read_parquet(CLEAN / "y3_daily_close.parquet", columns=ETFS)
    eop = pd.read_parquet(CLEAN / "y3_daily_open.parquet", columns=ETFS)
    evo = pd.read_parquet(CLEAN / "y3_daily_volume.parquet", columns=ETFS)
    chk, edv, badop = {}, {}, {}
    for E in ETFS:
        own = eadj[E].dropna().pct_change()
        d = (own - er[E].dropna().reindex(own.index)).abs()
        own_in = own.index[(own.index >= dates[0]) & (own.index <= dates[-1])]
        cal_extra = int(len(set(own_in) - set(dates)))
        chk[E] = {"max_abs_diff_vs_own_calc": float(d.max()), "etf_days_not_in_stock_calendar": cal_extra}
        c = ecl[E].dropna()
        o = eop[E].reindex(c.index)
        v = evo[E].reindex(c.index)
        edv[E] = (c * v).where(v > 0).reindex(dates)
        badop[E] = (((o - c.shift(1)).abs() < 1e-9) | ((o - c).abs() < 1e-9)).reindex(dates).fillna(False)
    er_a = er.reindex(dates)
    eid_a = eid.reindex(dates)
    edv_a = pd.DataFrame(edv)[ETFS]
    badop_a = pd.DataFrame(badop)[ETFS]
    log("ETF panel aligned", chk["SPY"])
    # --- membership
    da = pd.read_csv(WIKI, parse_dates=["date_added"]).set_index("yticker")["date_added"]
    added = pd.to_datetime(pd.Series(tick).map(da)).values.astype("datetime64[ns]")
    spells, audit = pit_intervals(u)
    pit = pit_matrix(dates, tick, spells)
    cur500 = (u["index"] == "SP500").values
    # current S&P 500 members: also members since their (latest) Wikipedia date added
    pit |= cur500[None, :] & (dates.values[:, None] >= added[None, :])
    log("PIT membership built; mean members/day 2008:", float(pit[(dates >= "2008-01-01") & (dates < "2009-01-01")].sum(1).mean()))
    # --- model A (N9 definition, re-implemented): other-sector EW benchmark within current index group
    grp = np.where(u["index"].values == "SP500", 0, 1)
    sec = u["sector"].values.astype(str)
    rv = r.values
    Xa = np.full(rv.shape, np.nan)
    with np.errstate(all="ignore"):
        for g in (0, 1):
            for S in sorted(set(sec)):
                inn = (grp == g) & (sec != S)
                tgt = (grp == g) & (sec == S)
                Xa[:, tgt] = np.nanmean(rv[:, inn], axis=1)[:, None]
    XaD = pd.DataFrame(Xa, index=dates, columns=cols)
    _, bA, _ = rolling_ols(r, XaD, intercept=True)
    bA = (2.0 / 3.0) * bA + 1.0 / 3.0
    arA = r - bA * XaD
    sigA = arA.rolling(WIN, min_periods=MINP).std().shift(1)
    log("model A done")
    # --- model B: SPY market model (alpha + beta), sigma = in-window residual s.d.
    spy = er_a["SPY"]
    XS = pd.DataFrame(np.broadcast_to(spy.values[:, None], r.shape), index=dates, columns=cols)
    aB, bB, sdB = rolling_ols(r, XS, intercept=True)
    arB = r - aB - bB * XS
    log("model B done")
    # --- mega-cap shocks
    zn9, zb, eb, en9 = {}, {}, {}, {}
    for m in MEGAS:
        y = r[[m]]
        xs = pd.DataFrame({m: spy.values}, index=dates)
        # N9 definition: shrunk beta without intercept in the residual, sigma = past std of residuals
        _, b1, _ = rolling_ols(y, xs, intercept=True)
        b1 = (2.0 / 3.0) * b1 + 1.0 / 3.0
        e1 = y - b1 * xs
        s1 = e1.rolling(WIN, min_periods=MINP).std().shift(1)
        en9[m] = e1[m].values
        zn9[m] = (e1 / s1)[m].values
        eb[m] = arB[m].values
        zb[m] = (arB[m] / sdB[m]).values
    P = dict(dates=dates.values, tick=np.array(tick), sector=sec, sub=u["sub"].values.astype(str),
             idx=u["index"].values.astype(str), name=u["name"].values.astype(str), added=added, pit=pit,
             r=rv.astype("float32"), rid=rid.values.astype("float32"), dv=dv.values.astype("float32"),
             etf=np.array(ETFS), er=er_a.values, eid=eid_a.values, edv=edv_a.values, badop=badop_a.values,
             arA=arA.values.astype("float32"), sigA=sigA.values.astype("float32"),
             arB=arB.values.astype("float32"), sigB=sdB.values.astype("float32"),
             megas=np.array(list(MEGAS)), zn9=np.column_stack([zn9[m] for m in MEGAS]),
             en9=np.column_stack([en9[m] for m in MEGAS]), zb=np.column_stack([zb[m] for m in MEGAS]),
             eb=np.column_stack([eb[m] for m in MEGAS]),
             etf_check=np.array([str(chk)]), pit_audit=np.array([str(audit)]))
    np.savez(f, **P)
    P["dates"] = pd.DatetimeIndex(P["dates"])
    log("saved", f)
    return P


if __name__ == "__main__":
    import sys
    build(force="--force" in sys.argv)
