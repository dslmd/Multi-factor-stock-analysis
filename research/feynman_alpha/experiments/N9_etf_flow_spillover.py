#!/usr/bin/env python3
"""N9  SELF-ENERGY FROM ETF FLOWS: does a mega-cap shock (or a sector-ETF flow) push the OTHER constituents
non-fundamentally, and does that push reverse?

Physics framing
---------------
A constituent j of a cap-weighted sector ETF E is coupled to every other constituent through the ETF "bath":
a source term on one site (a mega-cap's idiosyncratic shock e_m) moves the bath by w_m * e_m, and arbitrage /
creation-redemption redistributes that impulse to all sites.  The resulting dressing of j's propagator is a
self-energy Sigma_{j<-m}(tau).  If the coupling is non-fundamental (Ben-David, Franzoni & Moussawi 2018) it is purely
reactive and obeys a sum rule  sum_tau chi(tau) = 0  (the push fully reverts); an information-transfer coupling has
sum_tau chi(tau) = chi(0) (permanent).  We measure the response function chi(tau) of the peer basket to mega-cap
shocks, its reversal fraction 1 - sum chi / chi(0), and how it depends on ETF membership (natural experiments)
and ETF trading intensity.

Parts
-----
(1) Event study.  Events: mega-cap market-model residual |e_m| > 2.5 sigma (past-only beta/sigma vs SPY).
    Mega-caps: TSLA AMZN -> XLY; NVDA AAPL MSFT AVGO -> XLK (NVDA AVGO also SMH, separate); GOOGL META -> XLK
    before 2018-06-19, XLC after; JPM -> XLF; XOM -> XLE; LLY UNH -> XLV.  Only while the mega-cap is in the S&P 500.
    Peers: current S&P 500 members (since their Wikipedia 'date added') in the ETF's era-aware GICS composition.
    Abnormal return AR_j = r_j - beta_j * M_{-S}: M_{-S} = equal-weighted return of same-index-group stocks in
    OTHER sectors (keeps the mega-cap and its sector out of the benchmark; SPY would absorb ~7% of a mega-cap shock).
    Controls / placebos: TSLA shocks before its S&P inclusion (not in XLY), S&P 400/600 same-sector stocks (not in
    the SPDR ETF), small-weight (non-mega) S&P 500 shocks, random pseudo-event dates, same vs other sub-industry,
    and the ordinary sector-reversal baseline on non-event days.
(2) Sector-SPDR flow proxy: abnormal dollar volume x return -> next-day reversal (Campbell-Grossman-Wang 1993 is the
    published lower-order effect).  ETF-level time series, constituent-level Fama-MacBeth on beta_j x ETF move,
    and a cross-sector long-short with coefficients calibrated on the 1999-2007 design period only.
(3) Tradable event trade: -sign(shock) x [EW basket of non-shocked peers - beta x sector ETF], 2-5 bp per side on the
    stocks and 1-2 bp on the ETF.  Design 2000-2007, validation 2008-2026, recent 2015-2026.

Run:  cd research/feynman_alpha && nice -n 10 timeout 1800 python3 experiments/N9_etf_flow_spillover.py

Data terms (audit 2027-01-02, DATA_LICENSES.md): the earnings calendar comes from a frozen local cache of Yahoo
earnings dates; fetching it again is disabled (Yahoo Terms of Service 2(d) forbid automated collection). The
per-event table is written to data/private_results/N9_etf_flow_spillover_events.csv (not published); results/ gets
the JSON of summary statistics only.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402
from data_terms import private_path, yahoo_blocked  # noqa: E402

CACHE = ROOT / "data" / "cache_N9"
CACHE.mkdir(parents=True, exist_ok=True)
CLEAN = ROOT / "data" / "clean"
T0 = time.time()
RNG = np.random.default_rng(20261230)

# ----------------------------------------------------------------------------- constants
WIN, MINP = 252, 126          # rolling window for betas / sigmas (past-only)
SHRINK = 2.0 / 3.0            # Vasicek-style beta shrink toward 1
THR = 2.5                     # event threshold (task spec)
DESIGN = ("2000-01-01", "2007-12-31")
VALID = ("2008-01-01", "2026-12-31")
RECENT = ("2015-01-01", "2026-12-31")
D_XLC = pd.Timestamp("2018-06-19")     # XLC launch; GOOGL/META leave XLK for XLC
D_GICS18 = pd.Timestamp("2018-09-28")  # GICS Communication Services reclassification effective
D_GICS23 = pd.Timestamp("2023-03-17")  # payments -> Financials, TGT/DG/DLTR -> Staples
D_RE16 = pd.Timestamp("2016-09-16")    # Real Estate leaves Financials (XLF)
MEGAS = {"TSLA": "XLY", "AMZN": "XLY", "NVDA": "XLK", "AAPL": "XLK", "MSFT": "XLK", "AVGO": "XLK",
         "GOOGL": "XLC", "META": "XLC", "JPM": "XLF", "XOM": "XLE", "LLY": "XLV", "UNH": "XLV"}
SECTOR_OF_ETF = {"XLK": "Information Technology", "XLY": "Consumer Discretionary", "XLC": "Communication Services",
                 "XLF": "Financials", "XLE": "Energy", "XLV": "Health Care", "XLB": "Materials", "XLI": "Industrials",
                 "XLP": "Consumer Staples", "XLU": "Utilities", "XLRE": "Real Estate"}
ETF_OF_SECTOR = {v: k for k, v in SECTOR_OF_ETF.items()}
SPDR9 = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
ETFS = ["SPY", "XLK", "XLY", "XLC", "XLF", "XLE", "XLV", "XLB", "XLI", "XLP", "XLU", "XLRE", "SMH"]
SEMI_SUB = {"Semiconductors", "Semiconductor Materials & Equipment"}
COMM_TO_XLK = {"Interactive Media & Services", "Interactive Home Entertainment", "Integrated Telecommunication Services",
               "Wireless Telecommunication Services", "Alternative Carriers"}
COMM_TO_XLY = {"Cable & Satellite", "Movies & Entertainment", "Broadcasting", "Publishing", "Advertising"}
PAY_SUB = "Transaction & Payment Processing Services"
STAPLES_FROM_XLY = {"TGT", "DG", "DLTR"}
# one-way costs (bp)
C_STK = 3.0      # S&P 500 constituents (2-5 bp range; break-even reported)
C_ETF = 1.5      # sector SPDRs, SPY (1-2 bp)

N_VARIANTS = {"count": 0, "log": []}


def variant(name):
    N_VARIANTS["count"] += 1
    N_VARIANTS["log"].append(name)


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ============================================================================= 1. panels
def build_panels():
    f = CACHE / "panels.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        P = {k: z[k] for k in z.files}
        P["dates"] = pd.DatetimeIndex(P["dates"])
        return P
    log("building panels from yahoo_* (returns recomputed WITHOUT the split-adjusted $2 mask of stk_ret_d)")
    u = pd.read_csv(CLEAN / "stk_universe.csv")
    u["subindustry"] = u["subindustry"].astype(str).str.replace(r"\[.*\]", "", regex=True).str.strip()
    adj = pd.read_parquet(CLEAN / "yahoo_adjclose.parquet")
    cl = pd.read_parquet(CLEAN / "yahoo_close.parquet")
    op = pd.read_parquet(CLEAN / "yahoo_open.parquet")
    vo = pd.read_parquet(CLEAN / "yahoo_volume.parquet")
    tick = [t for t in u["Ticker"] if t in adj.columns]
    u = u.set_index("Ticker").loc[tick]
    adj, cl, op, vo = (x[tick].loc["1995-01-03":] for x in (adj, cl, op, vo))
    adj = adj.where(adj > 0)
    r = adj.pct_change(fill_method=None)
    spike = (r.abs() > 0.4) & (r.shift(-1).abs() > 0.3) & (np.sign(r) != np.sign(r.shift(-1)))
    bad = (r.abs() > 0.75) | spike | spike.shift(1, fill_value=False)
    r = r.mask(bad)
    fac = (adj / cl).where(cl > 0)
    r_on = (op * fac) / adj.shift(1) - 1
    r_id = cl / op - 1
    # opens are unreliable before ~2007 on Yahoo (open == previous close on 13-34% of days in 1995-2006)
    badop = (op == cl.shift(1)) | (op <= 0) | (r_on.abs() > 0.5) | (r_id.abs() > 0.5) | bad
    r_on = r_on.mask(badop)
    r_id = r_id.mask(badop)
    dv = (cl * vo).where(vo > 0)
    r, r_on, r_id, dv = (x.iloc[1:] for x in (r, r_on, r_id, dv))
    dates = r.index
    # ETFs (y3)
    er = pd.read_parquet(CLEAN / "y3_daily_ret.parquet", columns=ETFS).reindex(dates)
    eon = pd.read_parquet(CLEAN / "y3_daily_ret_on.parquet", columns=ETFS).reindex(dates)
    eid = pd.read_parquet(CLEAN / "y3_daily_ret_id.parquet", columns=ETFS).reindex(dates)
    ecl = pd.read_parquet(CLEAN / "y3_daily_close.parquet", columns=ETFS)
    evo = pd.read_parquet(CLEAN / "y3_daily_volume.parquet", columns=ETFS)
    edv = (ecl * evo).where(evo > 0).reindex(dates)
    da = pd.read_csv(ROOT / "data/raw/other/sp500_date_added_wikipedia.csv", parse_dates=["date_added"])
    da = da.set_index("yticker")["date_added"].reindex(tick)
    P = dict(dates=dates.values, tick=np.array(tick), sector=u["sector"].values.astype(str),
             sub=u["subindustry"].values.astype(str), idx=u["index"].values.astype(str),
             added=da.values.astype("datetime64[ns]"),
             r=r.values.astype("float32"), r_on=r_on.values.astype("float32"), r_id=r_id.values.astype("float32"),
             dv=dv.values.astype("float32"), etf=np.array(ETFS), er=er.values, eon=eon.values, eid=eid.values,
             edv=edv.values)
    np.savez(f, **P)
    P["dates"] = pd.DatetimeIndex(P["dates"])
    log("panels saved", r.shape)
    return P


# ============================================================================= helpers
def rolling_beta(Y: np.ndarray, X: np.ndarray, win=WIN, minp=MINP, shrink=SHRINK):
    """Past-only rolling OLS beta of each column of Y on the matching column of X (X broadcastable).
    beta[t] uses rows t-win..t-1.  Returns beta (shrunk toward 1) and the past-only residual sigma."""
    Y = pd.DataFrame(Y)
    X = pd.DataFrame(np.broadcast_to(X, Y.shape).copy())
    ok = Y.notna() & X.notna()
    Yv, Xv = Y.where(ok), X.where(ok)
    rm = lambda Z: Z.rolling(win, min_periods=minp).mean()  # noqa: E731
    mx, my, mxy, mxx = rm(Xv), rm(Yv), rm(Xv * Yv), rm(Xv * Xv)
    var = mxx - mx * mx
    b = (mxy - mx * my) / var.where(var > 0)
    b = (shrink * b + (1 - shrink) * 1.0).shift(1)
    res = Y - b * X
    sig = res.rolling(win, min_periods=minp).std().shift(1)
    return b.values, sig.values, res.values


def tstat_cluster(x: np.ndarray, groups: np.ndarray):
    """t-stat of the mean of x with cluster-robust SE (clusters = groups)."""
    ok = np.isfinite(x)
    x, g = x[ok], groups[ok]
    if len(x) < 5:
        return np.nan, np.nan, len(x)
    m = x.mean()
    df = pd.DataFrame({"e": x - m, "g": g}).groupby("g")["e"].sum().values
    G = len(df)
    se = np.sqrt((df ** 2).sum() * G / max(G - 1, 1)) / len(x)
    return float(m), float(m / se) if se > 0 else np.nan, int(len(x))


def ann_stats(pr: pd.Series):
    pr = pr.dropna()
    if len(pr) < 30 or pr.std() == 0:
        return {"n": int(len(pr))}
    cum = (1 + pr).cumprod()
    return {"start": str(pr.index.min().date()), "end": str(pr.index.max().date()), "n": int(len(pr)),
            "mean_ann": float(pr.mean() * 252), "vol_ann": float(pr.std() * np.sqrt(252)),
            "sharpe": float(pr.mean() / pr.std() * np.sqrt(252)), "t_nw": core.nw_tstat(pr),
            "max_dd": float((cum / cum.cummax() - 1).min())}



# ============================================================================= 2. abnormal returns, membership
def etf_members(P, E: str, t: pd.Timestamp, group: str = "500", use_added: bool = True) -> np.ndarray:
    """Era-aware composition of SPDR ETF E at date t from CURRENT GICS (+ the big historical reclassifications).
    group '500': current S&P 500 members whose Wikipedia 'date added' <= t;  'small': current S&P 400/600 members
    (NOT in the SPDR sector ETFs; control group).  The 12 mega-caps and GOOG are always excluded (they are sources)."""
    sec, sub, tick = P["sector"], P["sub"], P["tick"]
    if E == "SMH":
        m = np.isin(sub, list(SEMI_SUB))
    elif E == "IT_CORE":   # current IT ex payments: same peer set before and after GOOGL/META left XLK
        m = (sec == "Information Technology")
    else:
        S = SECTOR_OF_ETF[E]
        m = sec == S
        if E == "XLK":
            if t < D_GICS18:
                m |= (sec == "Communication Services") & np.isin(sub, list(COMM_TO_XLK))
            if t < D_GICS23:
                m |= (sec == "Financials") & (sub == PAY_SUB)
        elif E == "XLY":
            if t < D_GICS18:
                m |= (sec == "Communication Services") & np.isin(sub, list(COMM_TO_XLY))
            if t < D_GICS23:
                m |= np.isin(tick, list(STAPLES_FROM_XLY))
        elif E == "XLC":
            if t < D_XLC:
                m &= False
        elif E == "XLF":
            if t < D_GICS23:
                m &= ~(sub == PAY_SUB)
            if t < D_RE16:
                m |= sec == "Real Estate"
        elif E == "XLP":
            if t < D_GICS23:
                m &= ~np.isin(tick, list(STAPLES_FROM_XLY))
        elif E == "XLRE":
            if t < D_RE16:
                m &= False
    if group == "500":
        m &= P["idx"] == "SP500"
        if use_added:
            m &= P["added"] <= np.datetime64(t)
    else:
        m &= np.isin(P["idx"], ["SP400", "SP600"])
    m &= ~np.isin(tick, list(MEGAS) + ["GOOG"])
    return m


def abnormal_returns(P):
    """AR_j = r_j - beta_j * M_{-S(j)}^{g(j)}: M = EW return of same-index-group stocks in OTHER current GICS sectors.
    Past-only rolling betas (252d, shrunk 2/3 toward 1); sigma_j = past-only std of AR."""
    f = CACHE / "ar.npz"
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    r = P["r"].astype("float64")
    T, N = r.shape
    grp = np.where(P["idx"] == "SP500", 0, 1)
    sectors = sorted(set(P["sector"]))
    X = np.full((T, N), np.nan)
    Xon = np.full((T, N), np.nan)
    Xid = np.full((T, N), np.nan)
    with np.errstate(all="ignore"):
        for g in (0, 1):
            for S in sectors:
                inn = (grp == g) & (P["sector"] != S)
                tgt = (grp == g) & (P["sector"] == S)
                X[:, tgt] = np.nanmean(r[:, inn], axis=1)[:, None]
                Xon[:, tgt] = np.nanmean(P["r_on"][:, inn].astype("float64"), axis=1)[:, None]
                Xid[:, tgt] = np.nanmean(P["r_id"][:, inn].astype("float64"), axis=1)[:, None]
    b, sig, ar = rolling_beta(r, X)
    ar_on = P["r_on"] - b * Xon
    ar_id = P["r_id"] - b * Xid
    out = dict(beta=b.astype("float32"), sig=sig.astype("float32"), ar=ar.astype("float32"),
               ar_on=ar_on.astype("float32"), ar_id=ar_id.astype("float32"))
    np.savez(f, **out)
    return out


def mega_shocks(P):
    """Market-model residuals of the mega-caps vs SPY (past-only beta, shrunk) and their past-only sigma."""
    tick = list(P["tick"])
    spy = P["er"][:, list(P["etf"]).index("SPY")]
    rows = {}
    for m in MEGAS:
        y = P["r"][:, tick.index(m)].astype("float64")[:, None]
        b, sig, res = rolling_beta(y, spy[:, None])
        rows[m] = pd.DataFrame({"e": res[:, 0], "sig": sig[:, 0], "beta": b[:, 0],
                                "e_on": P["r_on"][:, tick.index(m)] - b[:, 0] * P["eon"][:, list(P["etf"]).index("SPY")]},
                               index=P["dates"])
    return rows


def build_events(P, MS, thr=THR, earn=None):
    """Event table, one row per (date, ETF).  kind: 'in_etf' (mega-cap in S&P 500 / sector SPDR), 'tsla_pre'
    (TSLA before its 2020-12-21 S&P 500 inclusion: not in XLY), 'smh' (NVDA/AVGO shocks vs SMH semis peers)."""
    tick = list(P["tick"])
    added = dict(zip(P["tick"], pd.to_datetime(P["added"])))
    rec = []
    for m, E0 in MEGAS.items():
        d = MS[m]
        z = d["e"] / d["sig"]
        hit = z.abs() > thr
        for t in d.index[hit.fillna(False).values]:
            if t < pd.Timestamp("1999-01-04"):
                continue
            inn = (not pd.isna(added[m])) and added[m] <= t
            E = E0
            if m in ("GOOGL", "META") and t < D_XLC:
                E = "XLK"
            kinds = []
            if inn:
                kinds.append(("in_etf", E))
                if m in ("NVDA", "AVGO"):
                    kinds.append(("smh", "SMH"))
            elif m == "TSLA":
                kinds.append(("tsla_pre", "XLY"))
            is_earn = bool(earn is not None and (m, t) in earn)
            for kind, EE in kinds:
                rec.append(dict(date=t, mega=m, etf=EE, kind=kind, z=float(z.loc[t]), e=float(d.loc[t, "e"]), earn=is_earn,
                                z_on=float(d.loc[t, "e_on"] / d.loc[t, "sig"]) if np.isfinite(d.loc[t, "e_on"]) else np.nan))
    ev = pd.DataFrame(rec)
    # aggregate several mega-caps shocked on the same day in the same ETF
    agg = (ev.groupby(["date", "etf", "kind"])
             .apply(lambda g: pd.Series({"megas": ",".join(g["mega"]), "zsum": g["z"].sum(),
                                         "z": g.loc[g["z"].abs().idxmax(), "z"], "e": g.loc[g["z"].abs().idxmax(), "e"],
                                         "mega": g.loc[g["z"].abs().idxmax(), "mega"],
                                         "z_on": g.loc[g["z"].abs().idxmax(), "z_on"], "n_megas": len(g),
                                         "earn": bool(g.loc[g["z"].abs().idxmax(), "earn"])}))
             .reset_index())
    agg["s"] = np.sign(agg["zsum"]).astype(int)
    pos = P["dates"].get_indexer(pd.DatetimeIndex(agg["date"]))
    agg["i"] = pos
    return agg.sort_values(["date", "etf"]).reset_index(drop=True)


TAU = np.arange(-5, 11)


def event_profiles(P, A, ev: pd.DataFrame, field="ar", groups=("all", "ns", "same_sub", "other_sub", "small_all",
                                                                     "small_other_sub")):
    """For every event, EW mean of `field` (AR panel) over each peer group at relative days TAU.
    Peer sets are fixed at the event date t (formation).  'ns' = non-shocked: |AR_j,t| <= THR * sigma_j."""
    arr = A[field]
    ar0, sig = A["ar"], A["sig"]
    T, N = arr.shape
    out = {g: np.full((len(ev), len(TAU)), np.nan) for g in groups}
    npeer = {g: np.zeros(len(ev), int) for g in groups}
    sub = P["sub"]
    tick = list(P["tick"])
    cache_m = {}
    for k, row in enumerate(ev.itertuples()):
        i, t, E = row.i, row.date, row.etf
        key500 = (E, t)
        m500 = etf_members(P, E, t, "500")
        msm = etf_members(P, E, t, "small")
        mega_sub = sub[tick.index(row.mega)]
        same = sub == mega_sub
        ok_t = np.isfinite(ar0[i])
        shocked = np.abs(ar0[i]) > THR * sig[i]
        sets = {"all": m500 & ok_t, "ns": m500 & ok_t & ~shocked, "same_sub": m500 & ok_t & same,
                "other_sub": m500 & ok_t & ~same, "small_all": msm & ok_t, "small_other_sub": msm & ok_t & ~same}
        lo, hi = i + TAU[0], i + TAU[-1]
        idx_rows = np.arange(lo, hi + 1)
        valid_rows = (idx_rows >= 0) & (idx_rows < T)
        for g in groups:
            cols = np.where(sets[g])[0]
            npeer[g][k] = len(cols)
            if len(cols) < 3:
                continue
            blk = np.full((len(TAU), len(cols)), np.nan)
            blk[valid_rows] = arr[idx_rows[valid_rows]][:, cols]
            with np.errstate(all="ignore"):
                out[g][k] = np.nanmean(blk, axis=1)
    return out, npeer


def summarize_profiles(ev, prof, mask, name="", tau=TAU):
    """Signed mean response chi(tau), CAR windows with month-clustered t, up/down split (drift-neutral)."""
    s = ev["s"].values[mask]
    X = prof[mask] * s[:, None]
    cl = pd.DatetimeIndex(ev["date"].values[mask]).to_period("M").astype(str).values
    def win(a, b):
        cols = (tau >= a) & (tau <= b)
        return np.nansum(X[:, cols], axis=1) if cols.any() else np.full(len(X), np.nan)
    res = {"n_events": int(mask.sum()), "frac_up": float((s > 0).mean()) if len(s) else np.nan}
    for (a, b) in [(-5, -1), (0, 0), (1, 1), (1, 2), (1, 5), (1, 10), (0, 5)]:
        c = win(a, b)
        m, t, n = tstat_cluster(c * 1e4, cl)
        up = np.nanmean(c[s > 0]) * 1e4 if (s > 0).any() else np.nan
        dn = np.nanmean(c[s < 0]) * 1e4 if (s < 0).any() else np.nan
        res[f"car_{a}_{b}_bp"] = m
        res[f"car_{a}_{b}_t"] = t
        res[f"car_{a}_{b}_updown_bp"] = float(0.5 * (up + dn)) if np.isfinite(up) and np.isfinite(dn) else np.nan
    c0 = win(0, 0)
    c15 = win(1, 5)
    res["reversal_frac_1_5"] = float(-np.nanmean(c15) / np.nanmean(c0)) if np.nanmean(c0) != 0 else np.nan
    res["chi_bp"] = [float(x) for x in np.nanmean(X, axis=0) * 1e4]
    # event-block bootstrap of the reversal fraction
    ok = np.isfinite(c0) & np.isfinite(c15)
    if ok.sum() > 20:
        c0o, c15o, clo = c0[ok], c15[ok], cl[ok]
        uc = np.unique(clo)
        idx_by = {u: np.where(clo == u)[0] for u in uc}
        bs = []
        for _ in range(400):
            pick = RNG.choice(uc, len(uc))
            ii = np.concatenate([idx_by[u] for u in pick])
            d0 = c0o[ii].mean()
            bs.append(-c15o[ii].mean() / d0 if d0 != 0 else np.nan)
        res["reversal_frac_1_5_ci90"] = [float(np.nanpercentile(bs, 5)), float(np.nanpercentile(bs, 95))]
    return res



def earnings_reaction_days(P):
    """Yahoo earnings timestamps (frozen local cache, 2002+) -> set of (ticker, day) for D and D+1,
    D = first trading day >= date."""
    f = CACHE / "mega_earnings_dates_yahoo.csv"
    if not f.exists():
        # round 3 scraped these with the Yahoo earnings-calendar call (limit 100 per ticker); disabled
        yahoo_blocked("earnings-date lookup for the N9 mega-caps in experiments/N9_etf_flow_spillover.py "
                      f"(frozen cache {f.name} not found)")
    e = pd.read_csv(f)
    ts = e["ts"].str.slice(0, 19)
    tt = pd.to_datetime(ts)
    dates = P["dates"]
    out = set()
    for tk, t in zip(e["ticker"], tt):
        day = t.normalize()
        j = dates.searchsorted(day)          # D = first trading day >= announcement date
        if j >= len(dates):
            continue
        # reaction day is D (pre-market) or D+1 (after the close); Yahoo's clock time is right ~90% of the time for
        # big moves, so flag BOTH D and D+1 (a window fixed by the calendar, not by returns)
        out.add((tk, dates[j]))
        if j + 1 < len(dates):
            out.add((tk, dates[j + 1]))
    return out


def member_matrix(P, E: str, group: str = "500") -> np.ndarray:
    """T x N boolean ETF membership (era-aware composition; S&P 500 'date added' restriction for group 500)."""
    dates = P["dates"]
    bounds = sorted({dates[0], D_XLC, D_GICS18, D_GICS23, D_RE16})
    M = np.zeros((len(dates), len(P["tick"])), bool)
    for k, b in enumerate(bounds):
        e = bounds[k + 1] if k + 1 < len(bounds) else dates[-1] + pd.Timedelta(days=1)
        rows = (dates >= b) & (dates < e)
        if rows.any():
            M[rows] = etf_members(P, E, b, group, use_added=False)[None, :]
    if group == "500":
        M &= dates.values[:, None] >= P["added"][None, :]
    return M


SECT_ETFS = ["XLK", "XLY", "XLC", "XLF", "XLE", "XLV", "XLB", "XLI", "XLP", "XLU", "XLRE", "SMH"]
MEGA_ETFS = ["XLK", "XLY", "XLC", "XLF", "XLE", "XLV"]


def sector_series(P, A):
    """Per ETF: EW abnormal return / raw return of non-mega S&P 500 members, and of the S&P 400/600 control."""
    f = CACHE / "sector_series.pkl"
    if f.exists():
        return pd.read_pickle(f)
    out = {}
    r = P["r"]
    for E in SECT_ETFS:
        for g in ("500", "small"):
            M = member_matrix(P, E, g)
            with np.errstate(all="ignore"):
                ar = np.where(M, A["ar"], np.nan)
                out[(E, g, "ar")] = np.nanmean(ar, axis=1)
                out[(E, g, "raw")] = np.nanmean(np.where(M, r, np.nan), axis=1)
                out[(E, g, "n")] = np.isfinite(ar).sum(axis=1)
    S = pd.DataFrame(out, index=P["dates"])
    S.columns = pd.MultiIndex.from_tuples(S.columns)
    S.to_pickle(f)
    return S


def etf_weight_estimates(P, S):
    """Effective weight of mega-cap m in ETF E: rolling 252d OLS of r_E on (r_m, EW non-mega members), past-only."""
    tick = list(P["tick"])
    etf = list(P["etf"])
    W = {}
    pairs = [(m, E) for m, E in MEGAS.items()] + [("GOOGL", "XLK"), ("META", "XLK"), ("NVDA", "SMH"), ("AVGO", "SMH")]
    for m, E in pairs:
        y = pd.Series(P["er"][:, etf.index(E)], index=P["dates"])
        x1 = pd.Series(P["r"][:, tick.index(m)].astype(float), index=P["dates"])
        x2 = S[(E, "500", "raw")]
        df = pd.concat([y, x1, x2], axis=1, keys=["y", "a", "b"]).dropna()
        rm = lambda z: z.rolling(WIN, min_periods=MINP).mean()  # noqa: E731
        ma, mb, my = rm(df.a), rm(df.b), rm(df.y)
        saa = rm(df.a * df.a) - ma * ma
        sbb = rm(df.b * df.b) - mb * mb
        sab = rm(df.a * df.b) - ma * mb
        say = rm(df.a * df.y) - ma * my
        sby = rm(df.b * df.y) - mb * my
        det = saa * sbb - sab * sab
        wa = ((sbb * say - sab * sby) / det).shift(1)
        W[(m, E)] = wa.reindex(P["dates"])
    return W


def abnormal_dollar_volume(P, win=20):
    """log(DV_t) - mean(log DV_{t-win..t-1}) per ETF (past-only baseline)."""
    lv = pd.DataFrame(np.log(P["edv"]), index=P["dates"], columns=P["etf"])
    return lv - lv.rolling(win, min_periods=10).mean().shift(1)



# ============================================================================= 3. tradable event strategy
def event_strategy(P, A, S, ev, H=1, entry="close0", hedge="etf", W=None, c_stk=C_STK, c_etf=C_ETF,
                   sign_mode="mega", peers="ns"):
    """Book of event positions: -s x [EW basket of peers - beta x hedge], equal capital per active position.
    entry: 'close0' enter at the close of the event day t (signal computable ~15:55), 'open1' at the next open,
    'close1' at the close of t+1 (one-day implementation lag).  H = holding days (incl. a partial first day).
    hedge: 'etf' sector SPDR, 'spy', 'etf_exmega' (ETF minus w_m x mega-cap: the ETF ex the shocked stock).
    sign_mode: 'mega' (sign of the mega-cap shock), 'peer' (sign of the peers' own day-0 move: baseline reversal),
    'random' (placebo).  Returns daily gross, net, turnover series and per-position table."""
    dates = P["dates"]
    T = len(dates)
    etf = list(P["etf"])
    tick = list(P["tick"])
    r, rid = P["r"], P["r_id"]
    er, eid = P["er"], P["eid"]
    spy = etf.index("SPY")
    ar0, sig = A["ar"], A["sig"]
    gross = np.zeros(T)
    cost = np.zeros(T)
    tov = np.zeros(T)
    nact = np.zeros(T)
    contrib = []          # (row, ret, cost, turnover) per position-day
    pos_rows = []
    beta_cache = {}
    for k, row in enumerate(ev.itertuples()):
        i, E = row.i, row.etf
        start = i + 1 if entry in ("close0", "open1") else i + 2
        end = start + H - 1
        if end >= T or i < 1:
            continue
        m = etf_members(P, E, row.date, "500")
        ok = np.isfinite(ar0[i])
        if peers == "ns":
            m = m & ok & ~(np.abs(ar0[i]) > THR * sig[i])
        else:
            m = m & ok
        cols = np.where(m)[0]
        if len(cols) < 3:
            continue
        hcol = etf.index(E) if hedge in ("etf", "etf_exmega") else spy
        # past-only hedge ratio of the EW member basket on the hedge instrument
        key = (E, hedge)
        if key not in beta_cache:
            y = S[(E, "500", "raw")]
            x = pd.Series(er[:, hcol], index=dates)
            ok2 = y.notna() & x.notna()
            yv, xv = y.where(ok2), x.where(ok2)
            rm = lambda z: z.rolling(WIN, min_periods=MINP).mean()  # noqa: E731
            b = ((rm(xv * yv) - rm(xv) * rm(yv)) / (rm(xv * xv) - rm(xv) ** 2)).shift(1)
            beta_cache[key] = b.values
        beta = beta_cache[key][i]
        if not np.isfinite(beta):
            continue
        wm = 0.0
        mcol = None
        if hedge == "etf_exmega":
            wm = W.get((row.mega, E), pd.Series(dtype=float)).reindex([row.date]).values
            wm = float(np.clip(wm[0], 0, 0.6)) if len(wm) and np.isfinite(wm[0]) else 0.0
            mcol = tick.index(row.mega)
        if sign_mode == "mega":
            sgn = row.s
        elif sign_mode == "peer":
            with np.errstate(all="ignore"):
                sgn = np.sign(np.nanmean(ar0[i, cols]))
        else:
            sgn = RNG.choice([-1, 1])
        rets = []
        for h, t in enumerate(range(start, end + 1)):
            first = (h == 0 and entry == "open1")
            with np.errstate(all="ignore"):
                L1 = np.nanmean((rid if first else r)[t, cols])
            L2 = (eid if first else er)[t, hcol]
            if hedge == "etf_exmega":
                rm_ = (rid if first else r)[t, mcol]
                L2 = (L2 - wm * (rm_ if np.isfinite(rm_) else 0.0)) / (1 - wm)
            if not (np.isfinite(L1) and np.isfinite(L2)):
                rets.append(0.0)
                continue
            rets.append(-sgn * (L1 - beta * L2))
        rets = np.array(rets)
        gross_notional = 1.0 + abs(beta) + (abs(beta) * wm / (1 - wm) if hedge == "etf_exmega" else 0.0)
        c_rt = (c_stk + abs(beta) * c_etf + (abs(beta) * wm / (1 - wm) * c_stk if hedge == "etf_exmega" else 0)) * 1e-4
        for h, t in enumerate(range(start, end + 1)):
            gross[t] += rets[h]
            nact[t] += 1
            if h == 0:
                cost[t] += c_rt
                tov[t] += gross_notional
            if h == H - 1:
                cost[t] += c_rt
                tov[t] += gross_notional
        pos_rows.append(dict(date=row.date, etf=E, mega=row.mega, s=int(sgn), ret=float(rets.sum()), beta=float(beta),
                             npeers=int(len(cols)), wm=wm))
    with np.errstate(all="ignore"):
        g = np.where(nact > 0, gross / np.maximum(nact, 1), 0.0)
        c = np.where(nact > 0, cost / np.maximum(nact, 1), 0.0)
        to = np.where(nact > 0, tov / np.maximum(nact, 1), 0.0)
    idx = dates
    return (pd.Series(g, idx), pd.Series(g - c, idx), pd.Series(to, idx), pd.DataFrame(pos_rows),
            pd.Series(nact, idx))


def strat_report(g: pd.Series, net: pd.Series, to: pd.Series, nact: pd.Series, pos: pd.DataFrame, lo="2000-01-01"):
    g, net, to, nact = (x.loc[lo:] for x in (g, net, to, nact))
    out = {}
    for name, (a, b) in {"full": (lo, "2026-12-31"), "design": DESIGN, "valid": VALID, "recent": RECENT,
                         "2020_2026": ("2020-01-01", "2026-12-31")}.items():
        gg, nn, tt, na = g.loc[a:b], net.loc[a:b], to.loc[a:b], nact.loc[a:b]
        if len(gg) < 100:
            continue
        st = ann_stats(gg)
        stn = ann_stats(nn)
        ff = core.factor_alpha(gg, "d")
        ffn = core.factor_alpha(nn, "d")
        pp = pos[(pos["date"] >= a) & (pos["date"] <= b)] if len(pos) else pos
        d = {"sharpe_gross": st.get("sharpe"), "t_nw_gross": st.get("t_nw"), "mean_ann_gross": st.get("mean_ann"),
             "vol_ann": st.get("vol_ann"), "sharpe_net": stn.get("sharpe"), "t_nw_net": stn.get("t_nw"),
             "max_dd_net": stn.get("max_dd"), "alpha_ann_gross": ff.get("alpha_ann"), "alpha_t_gross": ff.get("alpha_t"),
             "alpha_ann_net": ffn.get("alpha_ann"), "alpha_t_net": ffn.get("alpha_t"),
             "turnover_per_day": float(tt.mean()), "frac_days_active": float((na > 0).mean()),
             "breakeven_oneway_bp": float(gg.mean() / tt.mean() * 1e4) if tt.mean() > 0 else np.nan,
             "n_positions": int(len(pp)),
             "mean_pos_ret_bp": float(pp["ret"].mean() * 1e4) if len(pp) else np.nan,
             "pos_t": float(pp["ret"].mean() / pp["ret"].std() * np.sqrt(len(pp))) if len(pp) > 5 else np.nan}
        # share of gross P&L earned in the first 3 trading days of the month
        mo = pd.Series(gg.index.to_period("M"), index=gg.index)
        rank = mo.groupby(mo).cumcount()
        d["pnl_share_first3days"] = float(gg[rank < 3].sum() / gg.sum()) if gg.sum() != 0 else np.nan
        out[name] = d
    return out


def crisis_share(pr: pd.Series, years=(2008, 2009, 2020), lo=VALID[0], hi=VALID[1]):
    """Share of validation gross P&L earned in crisis years, and the Sharpe / NW t without them."""
    v = pr.loc[lo:hi]
    cr = v.index.year.isin(list(years))
    ex = v[~cr]
    return {"years": list(years), "share_of_pnl": float(v[cr].sum() / v.sum()) if v.sum() != 0 else np.nan,
            "sharpe_ex_crisis": float(ex.mean() / ex.std() * np.sqrt(252)) if ex.std() > 0 else np.nan,
            "t_nw_ex_crisis": core.nw_tstat(ex),
            "gross_bp_by_year": {int(k): float(x * 1e4) for k, x in v.groupby(v.index.year).sum().items()}}


# ============================================================================= 4. part (2): ETF flow proxy
def part2_panels(P):
    """Sector-specific ETF returns x_E = r_E - beta r_SPY (past-only beta), abnormal (relative) dollar volume."""
    etf = list(P["etf"])
    dates = P["dates"]
    spy = P["er"][:, etf.index("SPY")]
    E11 = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "XLRE", "XLC"]
    R = pd.DataFrame(P["er"][:, [etf.index(e) for e in E11]], index=dates, columns=E11)
    Rid = pd.DataFrame(P["eid"][:, [etf.index(e) for e in E11]], index=dates, columns=E11)
    b, _, x = rolling_beta(R.values, spy[:, None], shrink=1.0)
    X = pd.DataFrame(x, index=dates, columns=E11)
    Xid = Rid - pd.DataFrame(b, index=dates, columns=E11) * P["eid"][:, etf.index("SPY")][:, None]
    AV = abnormal_dollar_volume(P)
    AVrel = AV[E11].sub(AV["SPY"], axis=0)
    return R, X, Xid, AVrel, pd.DataFrame(b, index=dates, columns=E11)



def pooled_reg(y: pd.DataFrame, x: pd.DataFrame, av: pd.DataFrame, a, b, cols, interact=True):
    """Pooled (ETF x day) OLS y_{t+1} = c0 + b x_t [+ c x_t AV_t + d AV_t], SE clustered by date."""
    import statsmodels.api as sm
    df = pd.concat({"y": y[cols].stack(), "x": x[cols].stack(), "av": av[cols].clip(-3, 3).stack()}, axis=1).dropna()
    df = df.loc[a:b]
    df["xav"] = df.x * df.av
    spec = ["x", "xav", "av"] if interact else ["x"]
    m = sm.OLS(df.y, sm.add_constant(df[spec])).fit(cov_type="cluster",
                                                     cov_kwds={"groups": pd.factorize(df.index.get_level_values(0))[0]})
    return {"coef": {k: float(m.params[k]) for k in spec}, "t": {k: float(m.tvalues[k]) for k in spec}, "n": int(len(df))}


def stock_etf_map(P):
    """T x N integer: index (into SECT11) of the SPDR that holds stock j at date t (-1 if none / not in S&P 500)."""
    SECT11 = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "XLRE", "XLC"]
    T, N = P["r"].shape
    mp = np.full((T, N), -1, np.int8)
    for k, E in enumerate(SECT11):
        M = member_matrix(P, E, "500")
        mp[(mp < 0) & M] = k
    return mp, SECT11


def fm_constituents(P, A, X, AVrel, R):
    """Daily Fama-MacBeth across S&P 500 members: AR_{j,t+1} on [beta_jE x_E,t, beta_jE x_E,t AVrel_E,t, AR_j,t]."""
    f = CACHE / "fm.pkl"
    if f.exists():
        return pd.read_pickle(f)
    mp, SECT11 = stock_etf_map(P)
    T, N = mp.shape
    Rv = R[SECT11].values
    Xv = X[SECT11].values
    AVv = AVrel[SECT11].clip(-3, 3).values
    rows = np.arange(T)[:, None]
    has = mp >= 0
    k = np.where(has, mp, 0)
    Rmap = np.where(has, Rv[rows, k], np.nan)
    Xmap = np.where(has, Xv[rows, k], np.nan)
    AVmap = np.where(has, AVv[rows, k], np.nan)
    bE, _, _ = rolling_beta(P["r"].astype(float), Rmap)
    z1 = bE * Xmap
    z2 = z1 * AVmap
    z3 = A["ar"].astype(float)
    y = np.vstack([A["ar"][1:].astype(float), np.full((1, N), np.nan)])
    out = np.full((T, 4), np.nan)
    for t in range(T - 1):
        ok = np.isfinite(y[t]) & np.isfinite(z1[t]) & np.isfinite(z2[t]) & np.isfinite(z3[t])
        if ok.sum() < 50:
            continue
        Z = np.column_stack([np.ones(ok.sum()), z1[t, ok], z2[t, ok], z3[t, ok]])
        # standardise regressors cross-sectionally (coefficients = bp per 1 cross-sectional sd)
        sd = Z[:, 1:].std(0)
        if (sd == 0).any():
            continue
        Z[:, 1:] = (Z[:, 1:] - Z[:, 1:].mean(0)) / sd
        out[t] = np.linalg.lstsq(Z, y[t, ok], rcond=None)[0]
    fm = pd.DataFrame(out, index=P["dates"], columns=["const", "etf_comp", "etf_comp_x_av", "own_ar"])
    fm.to_pickle(f)
    return fm


def xsect_flow_strategy(R, Rid, X, AVrel, coef_flow, coef_base, cols, skip=0, entry="close"):
    """Cross-sector long-short across SPDRs. Flow forecast f=(b+c AV)x ; baseline f=b0 x (design coefficients)."""
    av = AVrel[cols].clip(-3, 3)
    fF = (coef_flow["x"] + coef_flow["xav"] * av) * X[cols]
    fB = coef_base["x"] * X[cols]
    out = {}
    for name, f in [("flow", fF), ("base", fB)]:
        Wt = core.cs_linear_weights(f, min_assets=5)
        if entry == "close":
            pr = core.portfolio_returns(Wt, R[cols], skip=skip)
            to = core.turnover(Wt.reindex(R.index), R[cols]).reindex(R.index)
        else:  # enter next open, exit next close (one intraday leg): traded notional = 2 x sum|w| every day
            pr = core.portfolio_returns(Wt, Rid[cols], skip=0)
            to = (2 * Wt.abs().sum(axis=1)).reindex(R.index)
        out[name] = (pr, Wt, to)
    return out



# ============================================================================= 5. part (1) refinements
def mega_day_panel(P, MS, S, EARN):
    """(mega, day) panel while the mega-cap is in its SPDR: shock e_m, z, event dummy, peers' EW AR (S&P 500 and
    S&P 400/600 control) on day t and cumulated over t+1..t+5."""
    added = dict(zip(P["tick"], pd.to_datetime(P["added"])))
    rows = []
    for m, E0 in MEGAS.items():
        d = MS[m].copy()
        d["z"] = d["e"] / d["sig"]
        for E in ([E0] if m not in ("GOOGL", "META") else ["XLK", "XLC"]):
            sel = d.index >= added[m]
            if m in ("GOOGL", "META"):
                sel &= (d.index < D_XLC) if E == "XLK" else (d.index >= D_XLC)
            dd = d.loc[sel, ["e", "z"]].copy()
            for g in ("500", "small"):
                a = S[(E, g, "ar")]
                dd[f"a0_{g}"] = a.reindex(dd.index)
                fwd = sum(a.shift(-h) for h in range(1, 6))
                dd[f"a15_{g}"] = fwd.reindex(dd.index)
                dd[f"a1_{g}"] = a.shift(-1).reindex(dd.index)
            dd["mega"], dd["etf"] = m, E
            dd["earn"] = [(m, t) in EARN for t in dd.index]
            rows.append(dd)
    pan = pd.concat(rows).dropna(subset=["e", "z", "a0_500"]).sort_index(kind="stable")
    pan["D"] = (pan["z"].abs() > THR).astype(float)
    return pan


def ols_cluster(df, y, xs):
    import statsmodels.api as sm
    d = df.dropna(subset=[y] + xs)
    m = sm.OLS(d[y], sm.add_constant(d[xs])).fit(cov_type="cluster",
                                                 cov_kwds={"groups": pd.factorize(d.index)[0]})
    return {"coef": {k: float(m.params[k]) for k in xs}, "t": {k: float(m.tvalues[k]) for k in xs}, "n": int(len(d))}


def propagator_regressions(pan, a, b):
    """Mega-cap -> peers propagator per unit shock, normal vs event days (nonlinear 'vertex' e x D), and the
    sector self-propagator baseline (does an event-day co-move revert more than an ordinary sector move?)."""
    d = pan.loc[a:b].copy()
    d["eD"] = d["e"] * d["D"]
    d["eE"] = d["e"] * d["earn"].astype(float)
    d["a0D"] = d["a0_500"] * d["D"]
    d["a0D_s"] = d["a0_small"] * d["D"]
    out = {}
    for g in ("500", "small"):
        out[f"G0_{g}"] = ols_cluster(d, f"a0_{g}", ["e", "eD"])            # same-day propagator
        out[f"G1_{g}"] = ols_cluster(d, f"a1_{g}", ["e", "eD"])            # day +1
        out[f"G15_{g}"] = ols_cluster(d, f"a15_{g}", ["e", "eD"])          # days +1..+5
        if a >= "2002":
            out[f"G0_earn_{g}"] = ols_cluster(d, f"a0_{g}", ["e", "eD", "eE"])
            out[f"G15_earn_{g}"] = ols_cluster(d, f"a15_{g}", ["e", "eD", "eE"])
    # self-propagator baseline: sum_{1..5} A_t+h on A_t, with event interaction (one row per ETF-day)
    sd = d.reset_index().rename(columns={"index": "date"})
    sd = sd.sort_values("D", ascending=False).drop_duplicates(["date", "etf"]).set_index("date")
    out["self_500"] = ols_cluster(sd, "a15_500", ["a0_500", "a0D"])
    out["self_small"] = ols_cluster(sd, "a15_small", ["a0_small", "a0D_s"])
    return out


def did_by_bucket(ev, prof, mask, key, nb=3, labels=None):
    """Event study by terciles of `key` (past-only quantities): day-0 co-move and CAR(1..5), S&P 500 vs S&P 400/600."""
    x = ev.loc[mask, key]
    q = pd.qcut(x.rank(method="first"), nb, labels=False)
    out = {}
    for b in range(nb):
        mk = mask.copy()
        mk[mask] = (q == b).values
        r500 = summarize_profiles(ev, prof["all"], mk)
        rsm = summarize_profiles(ev, prof["small_all"], mk)
        s = ev["s"].values
        diff = (prof["all"] - prof["small_all"]) * s[:, None]
        cl = pd.DatetimeIndex(ev["date"].values).to_period("M").astype(str).values
        d0 = tstat_cluster(diff[mk][:, TAU == 0][:, 0] * 1e4, cl[mk])
        d15 = tstat_cluster(np.nansum(diff[mk][:, (TAU >= 1) & (TAU <= 5)], axis=1) * 1e4, cl[mk])
        out[f"q{b + 1}"] = {"key_range": [float(x[(q == b).values].min()), float(x[(q == b).values].max())],
                            "n": int(mk.sum()), "co0_500_bp": r500["car_0_0_bp"], "co0_500_t": r500["car_0_0_t"],
                            "car15_500_bp": r500["car_1_5_bp"], "car15_500_t": r500["car_1_5_t"],
                            "co0_small_bp": rsm["car_0_0_bp"], "car15_small_bp": rsm["car_1_5_bp"],
                            "did_co0_bp": d0[0], "did_co0_t": d0[1], "did_car15_bp": d15[0], "did_car15_t": d15[1]}
    return out



# ============================================================================= 6. main
def periods_mask(dates, which):
    d = pd.DatetimeIndex(dates)
    rng = {"full": ("1999-01-01", "2026-12-31"), "design": DESIGN, "valid": VALID, "recent": RECENT,
           "2002+": ("2002-01-01", "2026-12-31")}[which]
    return np.asarray((d >= pd.Timestamp(rng[0])) & (d <= pd.Timestamp(rng[1])))


def compact(r: dict, keys=("n_events", "frac_up", "car_-5_-1_bp", "car_-5_-1_t", "car_0_0_bp", "car_0_0_t", "car_1_1_bp",
                           "car_1_1_t", "car_1_5_bp", "car_1_5_t", "car_1_10_bp", "car_1_10_t", "car_1_5_updown_bp",
                           "reversal_frac_1_5", "reversal_frac_1_5_ci90")):
    return {k: r.get(k) for k in keys}


def main():
    P = build_panels()
    A = abnormal_returns(P)
    MS = mega_shocks(P)
    EARN = earnings_reaction_days(P)
    S = sector_series(P, A)
    W = etf_weight_estimates(P, S)
    AV = abnormal_dollar_volume(P)
    log("data ready")
    res = {"id": "N9_etf_flow_spillover", "config": {
        "threshold_sigma": THR, "beta_sigma_window": WIN, "beta_shrink_to_1": 1 - SHRINK, "megas": MEGAS,
        "costs_oneway_bp": {"stocks": C_STK, "etf": C_ETF, "stock_range": [2, 5], "etf_range": [1, 2]},
        "design": DESIGN, "validation": VALID, "recent": RECENT,
        "abnormal_return": "AR_j = r_j - beta_j * EW return of same-index-group stocks in OTHER GICS sectors "
                           "(past-only 252d beta shrunk 1/3 toward 1); keeps the mega-cap and its sector out of the benchmark",
        "peers": "current S&P 500 members (from Wikipedia date-added) in the era-aware SPDR composition, excluding the 12 "
                 "mega-caps and GOOG; control = current S&P 400/600 members of the same composition (not held by SPDRs)",
        "returns": "recomputed from yahoo_adjclose without the split-adjusted $2 filter of stk_ret_d (which deletes NVDA "
                   "before 2016 and AAPL before 2005)",
        "earnings_calendar": "Yahoo earnings dates (frozen local cache, limit 100 per ticker, 2002+); event flagged "
                             "'earnings' if on D or D+1, "
                             "D = first trading day on/after the announcement date (clock time right ~90% for big moves)",
        "literature": "Ben-David, Franzoni & Moussawi (2018 JF): ETF ownership adds reverting non-fundamental volatility. "
                      "Bhojraj, Mohanram & Zhang (2020 JAE): followers in SECTOR ETFs react more and reverse LESS after "
                      "leaders' earnings (broad ETFs: weaker reaction, more reversal). Thomas & Zhang (2008): "
                      "intra-industry information-transfer overreaction. Campbell, Grossman & Wang (1993): high-volume "
                      "index moves revert more (lower-order effect for part 2)."}}

    # ------------------------------------------------------------------ events
    ev = build_events(P, MS, earn=EARN)
    ev["w_hat"] = [W.get((m, E), pd.Series(dtype=float)).get(t, np.nan) for m, E, t in zip(ev.mega, ev.etf, ev.date)]
    ev["impulse"] = ev["w_hat"].clip(0, 0.6) * ev["e"].abs()
    ev["av_etf"] = [AV[E].get(t, np.nan) if E in AV else np.nan for E, t in zip(ev.etf, ev.date)]
    ev.to_csv(private_path("N9_etf_flow_spillover_events.csv"), index=False)   # per-event table: not published
    prof, npeer = event_profiles(P, A, ev)
    inn = (ev["kind"] == "in_etf").values
    res["events"] = {"n_by_kind_etf": {f"{k}|{e}": int(v) for (k, e), v in ev.groupby(["kind", "etf"]).size().items()},
                     "n_in_etf_by_mega": {k: int(v) for k, v in ev[inn].groupby("mega").size().items()},
                     "n_in_etf_earnings": int(ev[inn]["earn"].sum()),
                     "mean_abs_z_in_etf": float(ev[inn]["z"].abs().mean()),
                     "mean_abs_e_in_etf": float(ev[inn]["e"].abs().mean()),
                     "median_peers_sp500": float(np.median(npeer["all"][inn])),
                     "median_peers_sp400_600": float(np.median(npeer["small_all"][inn]))}
    log("events", len(ev))

    # ------------------------------------------------------------------ (1) event study
    E1 = {}
    for kind in ("in_etf", "tsla_pre", "smh"):
        for per in ("full", "design", "valid", "recent"):
            mk = (ev["kind"] == kind).values & periods_mask(ev["date"], per)
            if mk.sum() < 15:
                continue
            for g in ("all", "ns", "same_sub", "other_sub", "small_all", "small_other_sub"):
                variant(f"E1 {kind} {per} {g}")
                E1[f"{kind}|{per}|{g}"] = compact(summarize_profiles(ev, prof[g], mk))
    # earnings vs non-earnings (2002+, when the earnings calendar is available)
    for lab, mk0 in (("earn", ev["earn"].values), ("nonearn", ~ev["earn"].values)):
        for per in ("2002+", "valid", "recent"):
            mk = inn & mk0 & periods_mask(ev["date"], per)
            for g in ("all", "ns", "small_all"):
                variant(f"E1 {lab} {per} {g}")
                E1[f"in_etf_{lab}|{per}|{g}"] = compact(summarize_profiles(ev, prof[g], mk))
    # per mega-cap (descriptive)
    E1["by_mega_full"] = {m: {g: compact(summarize_profiles(ev, prof[g], inn & (ev["mega"] == m).values),
                                         ("n_events", "car_0_0_bp", "car_0_0_t", "car_1_5_bp", "car_1_5_t"))
                              for g in ("all", "small_all")} for m in MEGAS}
    # difference-in-differences (S&P 500 peers minus S&P 400/600 controls), per event
    cl = pd.DatetimeIndex(ev["date"]).to_period("M").astype(str).values
    s_ = ev["s"].values[:, None]
    diff = (prof["all"] - prof["small_all"]) * s_
    did = {}
    since02 = periods_mask(ev["date"], "2002+")
    for lab, mk0 in (("all", inn), ("earn", inn & ev["earn"].values & since02), ("nonearn", inn & ~ev["earn"].values & since02)):
        for per in ("full", "design", "valid", "recent"):
            mk = mk0 & periods_mask(ev["date"], per)
            d0 = tstat_cluster(diff[mk][:, TAU == 0][:, 0] * 1e4, cl[mk])
            d15 = tstat_cluster(np.nansum(diff[mk][:, (TAU >= 1) & (TAU <= 5)], axis=1) * 1e4, cl[mk])
            did[f"{lab}|{per}"] = {"n": d0[2], "did_co0_bp": d0[0], "did_co0_t": d0[1], "did_car15_bp": d15[0],
                                   "did_car15_t": d15[1]}
            variant(f"DiD {lab} {per}")
    E1["did_sp500_minus_sp400_600"] = did
    # dose-response in ETF weight, ETF impulse and ETF abnormal volume
    dose = {}
    for key in ("w_hat", "impulse", "av_etf"):
        for per in ("full", "valid"):
            mk = inn & periods_mask(ev["date"], per) & ev[key].notna().values
            dose[f"{key}|{per}"] = did_by_bucket(ev, prof, mk, key)
            variant(f"dose {key} {per}")
    E1["dose_response_terciles"] = dose
    # overnight / intraday decomposition (validation: Yahoo stock opens unreliable before ~2007)
    pon, _ = event_profiles(P, A, ev, field="ar_on", groups=("all", "small_all"))
    pid, _ = event_profiles(P, A, ev, field="ar_id", groups=("all", "small_all"))
    oi = {}
    for lab, extra in (("all", np.ones(len(ev), bool)), ("overnight_shock_zon_gt2.5", (ev["z_on"].abs() > 2.5).values),
                       ("intraday_shock_zon_lt1", (ev["z_on"].abs() < 1).values)):
        mk = inn & extra & periods_mask(ev["date"], "valid")
        for g in ("all", "small_all"):
            a_on, a_id = summarize_profiles(ev, pon[g], mk), summarize_profiles(ev, pid[g], mk)
            oi[f"{lab}|{g}"] = {"n": a_on["n_events"], "d0_overnight_bp": a_on["car_0_0_bp"], "d0_overnight_t": a_on["car_0_0_t"],
                                "d0_intraday_bp": a_id["car_0_0_bp"], "d0_intraday_t": a_id["car_0_0_t"],
                                "d1_overnight_bp": a_on["car_1_1_bp"], "d1_intraday_bp": a_id["car_1_1_bp"],
                                "d1_intraday_t": a_id["car_1_1_t"]}
            variant(f"ON/ID {lab} {g}")
    E1["overnight_intraday_valid"] = oi
    # natural experiment A: TSLA before vs after S&P 500 / XLY inclusion (2020-12-21)
    nat = {}
    for lab, mk in (("tsla_before_inclusion", (ev["kind"] == "tsla_pre").values),
                    ("tsla_after_inclusion", inn & (ev["mega"] == "TSLA").values)):
        for g in ("all", "small_all"):
            nat[f"{lab}|{g}"] = compact(summarize_profiles(ev, prof[g], mk))
            variant(f"nat {lab} {g}")
    # natural experiment B: GOOGL/META shocks -> core IT peers, while in XLK (pre 2018-06-19) vs after (XLC)
    gm = ev[inn & ev["mega"].isin(["GOOGL", "META"]).values].copy()
    gm["etf"] = "IT_CORE"
    pg, _ = event_profiles(P, A, gm.reset_index(drop=True), groups=("all", "small_all"))
    gm = gm.reset_index(drop=True)
    clg = pd.DatetimeIndex(gm["date"]).to_period("M").astype(str).values
    for lab, mk in (("googl_meta_in_xlk", (gm["date"] < D_XLC).values), ("googl_meta_after_xlc", (gm["date"] >= D_XLC).values)):
        for g in ("all", "small_all"):
            nat[f"{lab}->IT|{g}"] = compact(summarize_profiles(gm, pg[g], mk))
            variant(f"nat {lab} {g}")
        dg = (pg["all"] - pg["small_all"]) * gm["s"].values[:, None]
        d0 = tstat_cluster(dg[mk][:, TAU == 0][:, 0] * 1e4, clg[mk])
        d15 = tstat_cluster(np.nansum(dg[mk][:, (TAU >= 1) & (TAU <= 5)], axis=1) * 1e4, clg[mk])
        nat[f"{lab}->IT|did"] = {"n": d0[2], "did_co0_bp": d0[0], "did_co0_t": d0[1], "did_car15_bp": d15[0], "did_car15_t": d15[1]}
    E1["natural_experiments"] = nat
    res["part1_event_study"] = E1
    log("part 1 event study done")

    # ------------------------------------------------------------------ (1b) propagator regressions vs non-event days
    pan = mega_day_panel(P, MS, S, EARN)
    PR = {}
    for per in ("design", "valid", "recent"):
        rng = {"design": DESIGN, "valid": VALID, "recent": RECENT}[per]
        PR[per] = propagator_regressions(pan, *rng)
        variant(f"propagator regressions {per}")
    res["part1_propagators_vs_nonevent_days"] = PR
    log("propagator regressions done")

    # ------------------------------------------------------------------ (3) tradable event trade
    evA = ev[inn].reset_index(drop=True)
    T3, series = {}, {}
    for entry in ("close0", "open1", "close1"):
        for H in (1, 5):
            for hedge in ("etf", "spy", "etf_exmega"):
                g, net, to, pos, na = event_strategy(P, A, S, evA, H=H, entry=entry, hedge=hedge, W=W)
                T3[f"{entry}|H{H}|{hedge}"] = strat_report(g, net, to, na, pos)
                series[f"{entry}|H{H}|{hedge}"] = (g, net, to, pos, na)
                variant(f"T3 {entry} H{H} {hedge}")
    # earnings-only events (idiosyncratic shocks), primary implementation
    evE = evA[evA["earn"]].reset_index(drop=True)
    for H in (1, 5):
        g, net, to, pos, na = event_strategy(P, A, S, evE, H=H, entry="close0", hedge="etf", W=W)
        T3[f"earnings_only|close0|H{H}|etf"] = strat_report(g, net, to, na, pos, lo="2002-01-01")
        variant(f"T3 earnings H{H}")
    # baseline 1: same event days, trade against the peers' own day-0 move (self-propagator)
    g, net, to, pos, na = event_strategy(P, A, S, evA, H=1, entry="close0", hedge="etf", W=W, sign_mode="peer")
    T3["baseline_peer_sign_same_days|close0|H1|etf"] = strat_report(g, net, to, na, pos)
    variant("T3 baseline peer sign")
    # baseline 2: sector reversal on ALL days for the 6 mega-cap SPDRs (lower-order diagram)
    rows = []
    for E in MEGA_ETFS:
        a = S[(E, "500", "ar")]
        ok = a.notna() & (S[(E, "500", "n")] >= 5)
        for t in a.index[ok.values]:
            if t < pd.Timestamp("1999-06-01"):
                continue
            rows.append({"date": t, "etf": E, "mega": "", "s": int(np.sign(a.loc[t])) or 1})
    evB = pd.DataFrame(rows)
    evB["i"] = P["dates"].get_indexer(pd.DatetimeIndex(evB["date"]))
    gB, netB, toB, posB, naB = event_strategy(P, A, S, evB, H=1, entry="close0", hedge="etf", W=W, sign_mode="mega",
                                              peers="all")
    T3["baseline_sector_reversal_all_days|close0|H1|etf"] = strat_report(gB, netB, toB, naB, posB)
    variant("T3 baseline all-days sector reversal")
    # incremental alpha of the primary over baseline 2 + FF5+UMD+STR
    import statsmodels.api as sm
    gP = series["close0|H1|etf"][0]
    inc = {}
    for per, rng in (("valid", VALID), ("recent", RECENT), ("design", DESIGN)):
        F = core.factors("d")
        df = pd.concat([gP.rename("y"), gB.rename("base"), F], axis=1, join="inner").loc[rng[0]:rng[1]].dropna()
        X = sm.add_constant(df[["base", "MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]])
        m = sm.OLS(df["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        inc[per] = {"alpha_ann": float(m.params["const"] * 252), "alpha_t": float(m.tvalues["const"]),
                    "beta_base": float(m.params["base"])}
    T3["incremental_primary_over_allday_reversal"] = inc
    # placebo: random signs on the same event days (100 draws), primary implementation, validation Sharpe
    pl = []
    for _ in range(100):
        g, net, to, pos, na = event_strategy(P, A, S, evA, H=1, entry="close0", hedge="etf", W=W, sign_mode="random")
        x = g.loc[VALID[0]:VALID[1]]
        pl.append(float(x.mean() / x.std() * np.sqrt(252)))
    actual = T3["close0|H1|etf"]["valid"]["sharpe_gross"]
    T3["placebo_random_sign_valid_sharpe"] = {"actual": actual, "placebo_mean": float(np.mean(pl)),
                                              "placebo_p95": float(np.percentile(pl, 95)),
                                              "p_value": float((np.array(pl) >= actual).mean())}
    variant("T3 random-sign placebo (100 draws)")
    T3["crisis_diagnostic_primary_close0_H1_etf"] = crisis_share(series["close0|H1|etf"][0])
    res["part3_tradable_event_trade"] = T3
    log("part 3 done")

    # ------------------------------------------------------------------ (2) ETF flow proxy
    R, X, Xid, AVrel, Bx = part2_panels(P)
    Rid = pd.DataFrame(P["eid"][:, [list(P["etf"]).index(e) for e in R.columns]], index=R.index, columns=R.columns)
    P2 = {"pooled_regressions": {}}
    des2 = ("1999-01-01", "2007-12-31")
    for lab, y in (("next_close", X.shift(-1)), ("skip1_close", X.shift(-2)), ("next_open_to_close", Xid.shift(-1))):
        for per, rng in (("design", des2), ("valid", VALID), ("recent", RECENT)):
            P2["pooled_regressions"][f"{lab}|{per}"] = pooled_reg(y, X, AVrel, *rng, cols=SPDR9)
            variant(f"P2 pooled {lab} {per}")
    fm = fm_constituents(P, A, X, AVrel, R)
    P2["fama_macbeth_constituents_bp_per_sd"] = {
        per: {c: {"mean_bp": float(fm.loc[rng[0]:rng[1], c].mean() * 1e4), "t_nw": core.nw_tstat(fm.loc[rng[0]:rng[1], c])}
              for c in fm.columns} for per, rng in (("design", des2), ("valid", VALID), ("recent", RECENT))}
    variant("P2 FM constituents")
    cF = pooled_reg(X.shift(-1), X, AVrel, *des2, cols=SPDR9)["coef"]
    cB = pooled_reg(X.shift(-1), X, AVrel, *des2, cols=SPDR9, interact=False)["coef"]
    P2["design_coefficients"] = {"flow": cF, "base": cB}
    cols11 = SPDR9 + ["XLRE", "XLC"]
    strat2 = {}
    s2series = {}
    for skip, entry in ((0, "close"), (1, "close"), (0, "open")):
        out = xsect_flow_strategy(R, Rid, X, AVrel, cF, cB, cols11, skip=skip, entry=entry)
        for name, (pr, Wt, to) in out.items():
            key = f"{name}|{entry}|skip{skip}"
            cmult = 1                                # turnover already counts the daily in-and-out for open entry
            # costs: weights formed at t are traded on the realisation day -> align turnover to realisation dates
            to_r = to.shift(1) if entry == "close" and skip == 0 else (to.shift(2) if entry == "close" else to.shift(1))
            net = pr - to_r.reindex(pr.index).fillna(0) * C_ETF * 1e-4
            d = {}
            for per, rng in (("full", ("1999-01-01", "2026-12-31")), ("design", des2), ("valid", VALID), ("recent", RECENT)):
                x, xn, tt = pr.loc[rng[0]:rng[1]], net.loc[rng[0]:rng[1]], to_r.loc[rng[0]:rng[1]]
                st, stn = ann_stats(x), ann_stats(xn)
                ff = core.factor_alpha(x, "d")
                d[per] = {"sharpe_gross": st.get("sharpe"), "t_nw": st.get("t_nw"), "sharpe_net": stn.get("sharpe"),
                          "max_dd_net": stn.get("max_dd"), "alpha_ann": ff.get("alpha_ann"), "alpha_t": ff.get("alpha_t"),
                          "turnover": float(tt.mean()), "breakeven_oneway_bp": float(x.mean() / (tt.mean() * cmult) * 1e4)}
            strat2[key] = d
            s2series[key] = (pr, net)
            variant(f"P2 strategy {key}")
        # incremental: flow over base + factors
        df = pd.concat([s2series[f"flow|{entry}|skip{skip}"][0].rename("y"),
                        s2series[f"base|{entry}|skip{skip}"][0].rename("b"), core.factors("d")], axis=1, join="inner").dropna()
        incv = {}
        for per, rng in (("design", des2), ("valid", VALID), ("recent", RECENT)):
            dd = df.loc[rng[0]:rng[1]]
            m = sm.OLS(dd["y"], sm.add_constant(dd[["b", "MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]])).fit(
                cov_type="HAC", cov_kwds={"maxlags": 5})
            incv[per] = {"alpha_ann": float(m.params["const"] * 252), "alpha_t": float(m.tvalues["const"])}
        strat2[f"incremental_flow_over_base|{entry}|skip{skip}"] = incv
    # placebo: circularly shift each ETF's abnormal volume by a random >= 1-year offset, re-calibrate on design
    plc = []
    act = strat2["incremental_flow_over_base|close|skip1"]["valid"]["alpha_t"]
    T = len(AVrel)
    for _ in range(200):
        AVs = AVrel.copy()
        for c in AVs.columns:
            AVs[c] = np.roll(AVrel[c].values, int(RNG.integers(252, T - 252)))
        cFs = pooled_reg(X.shift(-1), X, AVs, *des2, cols=SPDR9)["coef"]
        o = xsect_flow_strategy(R, Rid, X, AVs, cFs, cB, cols11, skip=1, entry="close")
        df = pd.concat([o["flow"][0].rename("y"), o["base"][0].rename("b")], axis=1).dropna().loc[VALID[0]:VALID[1]]
        m = sm.OLS(df["y"], sm.add_constant(df[["b"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        plc.append(float(m.tvalues["const"]))
    strat2["placebo_shifted_volume_incremental_t_valid"] = {"actual_t_vs_base_plus_ff": act,
                                                            "placebo_t_vs_base_p05_p50_p95": [float(np.percentile(plc, q)) for q in (5, 50, 95)],
                                                            "p_value_two_sided": float((np.abs(plc) >= abs(act)).mean())}
    variant("P2 shifted-volume placebo (200 draws)")
    strat2["crisis_diagnostic_base_open_skip0"] = crisis_share(s2series["base|open|skip0"][0], years=(2008, 2009))
    strat2["crisis_diagnostic_flow_open_skip0"] = crisis_share(s2series["flow|open|skip0"][0], years=(2008, 2009))
    P2["cross_sector_strategies"] = strat2
    res["part2_etf_flow_proxy"] = P2
    log("part 2 done")

    # ------------------------------------------------------------------ figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for k, (lab, mk) in enumerate((("all in-ETF shocks 1999-2026", inn),
                                   ("earnings-day shocks 2002-2026", inn & ev["earn"].values),
                                   ("non-earnings shocks 2002-2026", inn & ~ev["earn"].values & since02))):
        for g, col, nm in (("all", "#1f5fa8", "S&P 500 peers (held by the SPDR)"),
                           ("small_all", "#c8553d", "S&P 400/600 same-sector (not held)")):
            X_ = prof[g][mk] * ev["s"].values[mk][:, None] * 1e4
            m_ = np.nanmean(X_, axis=0)
            se = np.nanstd(X_, axis=0) / np.sqrt(np.isfinite(X_).sum(0))
            cum = np.nancumsum(m_)
            ax[k].plot(TAU, cum, marker="o", ms=3, color=col, label=nm)
            ax[k].fill_between(TAU, cum - 2 * np.sqrt(np.cumsum(se ** 2)), cum + 2 * np.sqrt(np.cumsum(se ** 2)),
                               color=col, alpha=0.12)
        ax[k].axvline(0, color="grey", lw=0.8)
        ax[k].axhline(0, color="grey", lw=0.8)
        ax[k].set_title(f"{lab} (n={int(mk.sum())})", fontsize=10)
        ax[k].set_xlabel("trading days relative to mega-cap shock")
    ax[0].set_ylabel("cumulative signed abnormal return of peers (bp)")
    ax[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("N9: response of sector peers to mega-cap shocks: permanent (no reversal), and the same for stocks the ETF does not hold", fontsize=11)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_N9_response.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    for key, col in (("close0|H1|etf", "#1f5fa8"), ("close0|H5|etf", "#7aa6d8"), ("close1|H1|etf", "#999999")):
        g, net = series[key][0], series[key][1]
        ax[0].plot((1 + g.loc["2000":]).cumprod(), color=col, lw=1.2, label=f"{key} gross")
        ax[0].plot((1 + net.loc["2000":]).cumprod(), color=col, lw=1.0, ls="--", label=f"{key} net")
    ax[0].set_yscale("log")
    ax[0].set_title("(3) event trade: -sign(shock) x [non-shocked peers - beta x SPDR]", fontsize=10)
    ax[0].legend(fontsize=7)
    for key, col in (("flow|close|skip1", "#1f5fa8"), ("base|close|skip1", "#999999"), ("flow|open|skip0", "#c8553d")):
        pr, net = s2series[key]
        ax[1].plot((1 + pr.loc["1999":]).cumprod(), color=col, lw=1.2, label=f"{key} gross")
        ax[1].plot((1 + net.loc["1999":]).cumprod(), color=col, lw=1.0, ls="--", label=f"{key} net")
    ax[1].set_yscale("log")
    ax[1].axvline(pd.Timestamp("2008-01-01"), color="k", lw=0.6)
    ax[1].set_title("(2) cross-sector SPDR reversal, volume-conditioned (flow) vs plain (base)", fontsize=10)
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_N9_cum.png", dpi=130)
    plt.close(fig)

    res["n_variants_tried"] = N_VARIANTS["count"]
    res["variant_log"] = N_VARIANTS["log"]
    core.save_json(res, "N9_etf_flow_spillover")
    log("saved results/N9_etf_flow_spillover.json; n_variants", N_VARIANTS["count"])
    return res


if __name__ == "__main__":
    if "--build-only" in sys.argv:
        build_panels()
    else:
        main()
