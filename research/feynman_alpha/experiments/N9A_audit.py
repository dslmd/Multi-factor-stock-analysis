#!/usr/bin/env python3
"""N9A: independent, adversarial audit of N9 (experiments/N9_etf_flow_spillover.py).

No N9 function is imported.  Data come from N9A_audit_data.build() (own returns, own abnormal-return models, own
point-in-time S&P 500 membership) plus N9's cached Yahoo mega-cap earnings calendar (raw data only).

1. Event study: day-0 co-move of held (S&P 500 SPDR constituents) and not-held (same-sector S&P 400/600) peers,
   CAR(+1..+5), reversal fraction, held-minus-not-held gap; full / design / validation 2008-2026 / 2015-2026.
   (a) N9 membership (current S&P 500 since Wikipedia date added; control = current S&P 400/600), model-A AR;
   (b) point-in-time membership (control cleaned of stocks that WERE S&P 500 members, i.e. SPDR holdings, on the
       event date; held group expanded to all panel stocks that were members), model A and SPY model B;
   (c) within-stock test on 'switchers' (same stock when in vs out of the S&P 500), stock fixed effects;
   (d) alternative shock definition (model B residual), ex-crisis years, earnings windows.
2. Data checks: past-only shock definition (truncation test), calendar alignment, PIT coverage / contamination,
   earnings-window timing.
3. Trades: T1 (next-day non-shocked peers vs beta x SPDR) and variants, protocol costs, crisis-year share;
   F1 (volume-conditioned cross-sector SPDR reversal, skip 1) and F2 (plain next-open SPDR reversal).
Run: cd research/feynman_alpha && nice -n 10 python3 experiments/N9A_audit.py
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]
sys.path.insert(0, str(HERE))
import N9A_audit_data as D  # noqa: E402

CLEAN = ROOT / "data" / "clean"
CACHE = ROOT / "data" / "cache_N9A"
OUT = ROOT / "results" / "N9A_audit.json"
T0 = time.time()
RNG = np.random.default_rng(91191)
VAR: list[str] = []

MEGAS = D.MEGAS
THR = 2.5
TAU = np.arange(-5, 11)
PER = {"full": ("1999-01-01", "2026-12-31"), "design": ("2000-01-01", "2007-12-31"),
       "valid": ("2008-01-01", "2026-12-31"), "recent": ("2015-01-01", "2026-12-31")}
D_XLC, D_GICS18 = pd.Timestamp("2018-06-19"), pd.Timestamp("2018-09-28")
D_GICS23, D_RE16 = pd.Timestamp("2023-03-17"), pd.Timestamp("2016-09-16")
SECTOR_OF_ETF = {"XLK": "Information Technology", "XLY": "Consumer Discretionary", "XLC": "Communication Services",
                 "XLF": "Financials", "XLE": "Energy", "XLV": "Health Care"}
COMM_TO_XLK = {"Interactive Media & Services", "Interactive Home Entertainment", "Integrated Telecommunication Services",
               "Wireless Telecommunication Services", "Alternative Carriers"}
COMM_TO_XLY = {"Cable & Satellite", "Movies & Entertainment", "Broadcasting", "Publishing", "Advertising"}
PAY_SUB = "Transaction & Payment Processing Services"
STAPLES_FROM_XLY = {"TGT", "DG", "DLTR"}
MEGA_ETFS = ["XLK", "XLY", "XLC", "XLF", "XLE", "XLV"]
COSTS = {"low_2_1": (2.0, 1.0), "n9_3_1.5": (3.0, 1.5), "high_5_2": (5.0, 2.0)}


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def variant(name):
    VAR.append(name)


def fl(x, nd=4):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(x) else round(x, nd)


# ============================================================================= membership
def composition(P, E, t, exclude_megas=True):
    """Era-aware sector composition of SPDR E at date t from current GICS + the big reclassifications
    (2016 real-estate split, 2018 communication services, 2023 payments / staples).  Mega-caps and GOOG excluded."""
    sec, sub, tick = P["sector"], P["sub"], P["tick"]
    if E == "IT_CORE":   # current IT sector: the same peer set before and after GOOGL/META left XLK
        return (sec == "Information Technology") & ~np.isin(tick, list(MEGAS) + ["GOOG"])
    m = sec == SECTOR_OF_ETF[E]
    if E == "XLK":
        if t < D_GICS18:
            m = m | ((sec == "Communication Services") & np.isin(sub, list(COMM_TO_XLK)))
        if t < D_GICS23:
            m = m | ((sec == "Financials") & (sub == PAY_SUB))
    elif E == "XLY":
        if t < D_GICS18:
            m = m | ((sec == "Communication Services") & np.isin(sub, list(COMM_TO_XLY)))
        if t < D_GICS23:
            m = m | np.isin(tick, list(STAPLES_FROM_XLY))
    elif E == "XLC":
        if t < D_XLC:
            m = m & False
    elif E == "XLF":
        if t < D_GICS23:
            m = m & ~(sub == PAY_SUB)
        if t < D_RE16:
            m = m | (sec == "Real Estate")
    return m & ~np.isin(tick, (list(MEGAS) if exclude_megas else []) + ["GOOG"])


def groups_at(P, E, i, excl=None):
    """excl=None: N9 convention (the 12 current mega-caps never count as peers).  excl=array of columns: PIT
    convention (only the point-in-time mega-caps chosen for that year/ETF are removed from the peer sets)."""
    t = P["dates"][i]
    comp = composition(P, E, t, exclude_megas=excl is None)
    if excl is not None:
        comp = comp.copy()
        comp[excl] = False
    cur500 = P["idx"] == "SP500"
    pit = P["pit"][i]
    return {"held_n9": comp & cur500 & (P["added"] <= np.datetime64(t)),
            "small_n9": comp & ~cur500,
            "held_pit": comp & pit,
            "nh_pit": comp & ~cur500 & ~pit,
            "nh_pit_wide": comp & ~pit,
            "small_contam": comp & ~cur500 & pit}


# ============================================================================= events
def earnings_days(P):
    """N9's cached Yahoo calendar.  Two flags: 'win' = D or D+1 (N9's rule, D = first trading day >= date);
    'exact' = the reaction day implied by the clock time (before 09:30 or intraday -> D; at/after 16:00 -> next day)."""
    e = pd.read_csv(ROOT / "data" / "cache_N9" / "mega_earnings_dates_yahoo.csv")
    ts = pd.to_datetime(e["ts"].str.slice(0, 19))
    dates = P["dates"]
    win, exact = set(), set()
    for tk, t in zip(e["ticker"], ts):
        day = t.normalize()
        j = dates.searchsorted(day)
        if j >= len(dates):
            continue
        win.add((tk, j))
        if j + 1 < len(dates):
            win.add((tk, j + 1))
        hr = t.hour + t.minute / 60
        if hr >= 16 and dates[j] == day:
            if j + 1 < len(dates):
                exact.add((tk, j + 1))
        else:
            exact.add((tk, j))
    return win, exact


def build_events(P, zkey="zn9", thr=THR, earn=None):
    dates = P["dates"]
    added = dict(zip(P["tick"], pd.to_datetime(P["added"])))
    rows = []
    for k, m in enumerate(P["megas"]):
        z = P[zkey][:, k]
        e = P["en9" if zkey == "zn9" else "eb"][:, k]
        for i in np.where(np.abs(np.nan_to_num(z)) > thr)[0]:
            t = dates[i]
            if t < pd.Timestamp("1999-01-04") or not (added[m] <= t):
                continue
            E = MEGAS[m]
            if m in ("GOOGL", "META") and t < D_XLC:
                E = "XLK"
            rows.append({"i": int(i), "date": t, "etf": E, "mega": m, "z": float(z[i]), "e": float(e[i]),
                         "earn_win": bool(earn and (m, i) in earn[0]), "earn_exact": bool(earn and (m, i) in earn[1])})
    ev = pd.DataFrame(rows)
    out = []
    for (i, E), g in ev.groupby(["i", "etf"]):
        k = g["z"].abs().values.argmax()
        out.append({"i": i, "date": g["date"].iloc[0], "etf": E, "mega": g["mega"].iloc[k], "z": g["z"].iloc[k],
                    "e": g["e"].iloc[k], "zsum": g["z"].sum(), "n_megas": len(g),
                    "earn_win": bool(g["earn_win"].iloc[k]), "earn_exact": bool(g["earn_exact"].iloc[k])})
    agg = pd.DataFrame(out).sort_values(["date", "etf"]).reset_index(drop=True)
    agg["s"] = np.sign(agg["zsum"]).astype(int)
    return agg


# ============================================================================= event study
def profiles(P, ev, arkey, sigkey, sets, excl_map=None):
    AR, SIG = P[arkey], P[sigkey]
    T = AR.shape[0]
    out = {s: np.full((len(ev), len(TAU)), np.nan) for s in sets}
    npe = {s: np.zeros(len(ev), int) for s in sets}
    for k, row in enumerate(ev.itertuples()):
        i = row.i
        G = groups_at(P, row.etf, i, None if excl_map is None else excl_map[(row.date.year, row.etf)])
        ok = np.isfinite(AR[i])
        shocked = np.abs(AR[i]) > THR * SIG[i]
        G["held_n9_ns"] = G["held_n9"] & ~shocked
        G["held_pit_ns"] = G["held_pit"] & ~shocked
        rr = np.arange(i + TAU[0], i + TAU[-1] + 1)
        val = (rr >= 0) & (rr < T)
        for s in sets:
            cols = np.where(G[s] & ok)[0]
            npe[s][k] = len(cols)
            if len(cols) < 3:
                continue
            blk = np.full((len(TAU), len(cols)), np.nan)
            blk[val] = AR[rr[val]][:, cols]
            with np.errstate(all="ignore"):
                out[s][k] = np.nanmean(blk, axis=1)
    return out, npe


def cluster_t(x, g):
    ok = np.isfinite(x)
    x, g = x[ok], g[ok]
    n = len(x)
    if n < 5:
        return np.nan, np.nan, n
    m = x.mean()
    s = pd.Series(x - m).groupby(g).sum().values
    G = len(s)
    se = np.sqrt((s ** 2).sum() * G / max(G - 1, 1)) / n
    return float(m), float(m / se) if se > 0 else np.nan, int(n)


def winsum(X, a, b):
    c = (TAU >= a) & (TAU <= b)
    Y = X[:, c]
    s = np.nansum(Y, axis=1)
    s[~np.isfinite(Y).any(axis=1)] = np.nan
    return s


def summarize(ev, prof, mask, nboot=1000):
    s = ev["s"].values[mask]
    X = prof[mask] * s[:, None] * 1e4
    cl = pd.DatetimeIndex(ev["date"].values[mask]).to_period("M").astype(str).values
    res = {"n": int(mask.sum())}
    for lab, (a, b) in {"pre": (-5, -1), "d0": (0, 0), "d1": (1, 1), "car1_5": (1, 5), "car1_10": (1, 10)}.items():
        m, t, n = cluster_t(winsum(X, a, b), cl)
        res[f"{lab}_bp"], res[f"{lab}_t"] = fl(m, 2), fl(t, 2)
    c0, c15 = winsum(X, 0, 0), winsum(X, 1, 5)
    ok = np.isfinite(c0) & np.isfinite(c15)
    res["reversal_frac"] = fl(-c15[ok].mean() / c0[ok].mean(), 3) if ok.sum() > 5 else None
    if ok.sum() > 20 and nboot:
        c0o, c15o, clo = c0[ok], c15[ok], cl[ok]
        uc = np.unique(clo)
        idx = {u: np.where(clo == u)[0] for u in uc}
        bs = []
        for _ in range(nboot):
            ii = np.concatenate([idx[u] for u in RNG.choice(uc, len(uc))])
            bs.append(-c15o[ii].mean() / c0o[ii].mean())
        res["reversal_frac_ci90"] = [fl(np.percentile(bs, 5), 3), fl(np.percentile(bs, 95), 3)]
    return res


def did(ev, pa, pb, mask):
    s = ev["s"].values[mask]
    X = (pa[mask] - pb[mask]) * s[:, None] * 1e4
    cl = pd.DatetimeIndex(ev["date"].values[mask]).to_period("M").astype(str).values
    d0 = cluster_t(winsum(X, 0, 0), cl)
    d15 = cluster_t(winsum(X, 1, 5), cl)
    return {"n": d0[2], "gap_d0_bp": fl(d0[0], 2), "gap_d0_t": fl(d0[1], 2), "gap_car1_5_bp": fl(d15[0], 2),
            "gap_car1_5_t": fl(d15[1], 2)}


def pmask(ev, per):
    a, b = PER[per]
    d = pd.DatetimeIndex(ev["date"])
    return np.asarray((d >= pd.Timestamp(a)) & (d <= pd.Timestamp(b)))


def event_block(ev, prof, held, ctrl, extra=None, nboot=1000):
    out = {}
    for per in PER:
        mk = pmask(ev, per) if extra is None else pmask(ev, per) & extra
        if mk.sum() < 15:
            continue
        out[per] = {"held": summarize(ev, prof[held], mk, nboot), "not_held": summarize(ev, prof[ctrl], mk, nboot),
                    "held_minus_not_held": did(ev, prof[held], prof[ctrl], mk)}
    return out


def switcher_panel(P, ev, arkey):
    """Stock-level rows (event x composition stock) for stocks whose PIT S&P 500 status changes in-sample.
    Within-stock comparison of the signed day-0 AR and CAR(1..5) when held vs not held (stock fixed effects)."""
    AR = P[arkey]
    T, N = AR.shape
    pit = P["pit"]
    d = P["dates"]
    ins = (d >= "1999-01-01")
    sw = pit[ins].any(0) & (~pit[ins]).any(0) & np.isfinite(AR[ins]).any(0)
    rows = []
    for row in ev.itertuples():
        i = row.i
        if i + 5 >= T:
            continue
        comp = composition(P, row.etf, d[i]) & sw & np.isfinite(AR[i])
        cols = np.where(comp)[0]
        if len(cols) == 0:
            continue
        a0 = AR[i, cols] * row.s
        a15 = np.nansum(AR[i + 1:i + 6, cols], axis=0) * row.s
        rows.append(pd.DataFrame({"j": cols, "held": pit[i, cols].astype(float), "a0": a0 * 1e4, "a15": a15 * 1e4,
                                  "date": d[i], "etf": row.etf}))
    return pd.concat(rows, ignore_index=True), int(sw.sum())


def fe_reg(df, y):
    """Within-stock (stock FE) regression of y on held; SE clustered by month."""
    d = df[np.isfinite(df[y])].copy()
    d["yd"] = d[y] - d.groupby("j")[y].transform("mean")
    d["hd"] = d["held"] - d.groupby("j")["held"].transform("mean")
    d = d[d.groupby("j")["held"].transform("std") > 0]
    if len(d) < 50:
        return {"n": int(len(d))}
    m = sm.OLS(d["yd"], d[["hd"]]).fit(cov_type="cluster",
                                       cov_kwds={"groups": pd.factorize(pd.DatetimeIndex(d["date"]).to_period("M"))[0]})
    return {"coef_bp": fl(m.params["hd"], 2), "t": fl(m.tvalues["hd"], 2), "n_rows": int(len(d)),
            "n_stocks": int(d["j"].nunique()), "mean_held_bp": fl(d.loc[d.held == 1, y].mean(), 2),
            "mean_not_held_bp": fl(d.loc[d.held == 0, y].mean(), 2)}


# ============================================================================= statistics for daily strategies
FAC = pd.read_parquet(CLEAN / "factors_d.parquet")


def nw_t(x):
    x = pd.Series(x).dropna()
    if len(x) < 30 or x.std() == 0:
        return np.nan
    L = int(np.floor(4 * (len(x) / 100) ** (2 / 9)))
    return float(sm.OLS(x.values, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": L}).tvalues[0])


def alpha_t(pr):
    df = pd.concat([pr.rename("y"), FAC], axis=1, join="inner").dropna()
    cols = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]
    if len(df) < 100:
        return np.nan, np.nan
    L = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    m = sm.OLS(df["y"], sm.add_constant(df[cols])).fit(cov_type="HAC", cov_kwds={"maxlags": L})
    return float(m.params["const"] * 252), float(m.tvalues["const"])


def sr(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(252)) if len(x) > 30 and x.std() > 0 else np.nan


def daily_stats(g, net, to, a, b, pos=None):
    gg, nn, tt = g.loc[a:b], net.loc[a:b], to.loc[a:b]
    al, at = alpha_t(gg)
    cum = (1 + nn).cumprod()
    out = {"sharpe_gross": fl(sr(gg), 3), "t_nw_gross": fl(nw_t(gg), 2), "ann_gross_pct": fl(gg.mean() * 252 * 100, 2),
           "alpha_ann_pct": fl(al * 100, 2), "alpha_t": fl(at, 2), "sharpe_net": fl(sr(nn), 3),
           "max_dd_net_pct": fl((cum / cum.cummax() - 1).min() * 100, 1),
           "turnover_per_day": fl(tt.mean(), 3),
           "breakeven_oneway_bp": fl(gg.mean() / tt.mean() * 1e4, 2) if tt.mean() > 0 else None}
    if pos is not None and len(pos):
        p = pos[(pos["date"] >= a) & (pos["date"] <= b)]["ret"]
        out.update({"n_pos": int(len(p)), "mean_pos_bp": fl(p.mean() * 1e4, 2),
                    "pos_t": fl(p.mean() / p.std() * np.sqrt(len(p)), 2) if len(p) > 5 else None})
    return out


def crisis_share(g, years=(2008, 2009, 2020), a="2008-01-01", b="2026-12-31"):
    v = g.loc[a:b]
    cr = v.index.year.isin(list(years))
    ex = v[~cr]
    by = v.groupby(v.index.year).sum() * 1e4
    return {"years": list(years), "share_of_valid_gross_pnl": fl(v[cr].sum() / v.sum(), 3) if v.sum() != 0 else None,
            "valid_gross_bp_total": fl(v.sum() * 1e4, 1), "crisis_years_bp": fl(v[cr].sum() * 1e4, 1),
            "sharpe_ex_crisis": fl(sr(ex), 3), "t_nw_ex_crisis": fl(nw_t(ex), 2),
            "gross_bp_by_year": {int(k): fl(x, 1) for k, x in by.items()}}


# ============================================================================= T1 event trade
def ew_raw(P, E, which):
    """EW raw return of all (non-mega) held members of E per day (for the past-only hedge ratio)."""
    d = P["dates"]
    bounds = sorted({d[0], D_XLC, D_GICS18, D_GICS23, D_RE16})
    out = np.full(len(d), np.nan)
    cur500 = P["idx"] == "SP500"
    for k, b in enumerate(bounds):
        e = bounds[k + 1] if k + 1 < len(bounds) else d[-1] + pd.Timedelta(days=1)
        rows = np.where((d >= b) & (d < e))[0]
        if len(rows) == 0:
            continue
        comp = composition(P, E, b)
        if which == "n9":
            M = comp[None, :] & cur500[None, :] & (d.values[rows][:, None] >= P["added"][None, :])
        else:
            M = comp[None, :] & P["pit"][rows]
        R = np.where(M, P["r"][rows], np.nan)
        with np.errstate(all="ignore"):
            out[rows] = np.nanmean(R, axis=1)
    return out


def hedge_betas(P, which):
    etf = list(P["etf"])
    out = {}
    for E in MEGA_ETFS:
        y = pd.DataFrame({"y": ew_raw(P, E, which)}, index=P["dates"])
        for hed in ("etf", "spy"):
            x = pd.DataFrame({"y": P["er"][:, etf.index(E if hed == "etf" else "SPY")]}, index=P["dates"])
            _, b, _ = D.rolling_ols(y, x, intercept=True)
            out[(E, hed)] = b["y"].values
    return out


def t1_setup(P, ev, which, arkey, sigkey, betas, excl_map=None, ns=True):
    """Per event: non-shocked held peers at t (formation), sign, past-only hedge ratios."""
    AR, SIG = P[arkey], P[sigkey]
    rows = []
    for row in ev.itertuples():
        i = row.i
        G = groups_at(P, row.etf, i, None if excl_map is None else excl_map[(row.date.year, row.etf)])
        held = G["held_n9" if which == "n9" else "held_pit"]
        ok = np.isfinite(AR[i]) & (~(np.abs(AR[i]) > THR * SIG[i]) if ns else True)
        cols = np.where(held & ok)[0]
        if len(cols) < 3 or i < 1:
            continue
        rows.append({"i": i, "date": row.date, "etf": row.etf, "mega": row.mega, "s": row.s, "cols": cols,
                     "b_etf": betas[(row.etf, "etf")][i], "b_spy": betas[(row.etf, "spy")][i],
                     "earn_win": row.earn_win})
    return rows


def t1_run(P, setup, entry="close0", H=1, hedge="etf", sign_mode="mega", c_stk=3.0, c_etf=1.5, sel=None):
    T = len(P["dates"])
    etf = list(P["etf"])
    r, rid, er, eid = P["r"], P["rid"], P["er"], P["eid"]
    gross, cost, tov, nact = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
    pos = []
    for k, x in enumerate(setup):
        if sel is not None and not sel[k]:
            continue
        i = x["i"]
        start = i + 1 if entry in ("close0", "open1") else i + 2
        end = start + H - 1
        if end >= T:
            continue
        beta = x["b_etf"] if hedge == "etf" else x["b_spy"]
        if not np.isfinite(beta):
            continue
        hcol = etf.index(x["etf"] if hedge == "etf" else "SPY")
        if sign_mode == "mega":
            sg = x["s"]
        elif sign_mode == "random":
            sg = RNG.choice([-1, 1])
        else:
            sg = sign_mode
        rets = []
        for h, t in enumerate(range(start, end + 1)):
            first = h == 0 and entry == "open1"
            with np.errstate(all="ignore"):
                L1 = np.nanmean((rid if first else r)[t, x["cols"]])
            L2 = (eid if first else er)[t, hcol]
            rets.append(-sg * (L1 - beta * L2) if np.isfinite(L1) and np.isfinite(L2) else 0.0)
        notional = 1.0 + abs(beta)
        c_rt = (c_stk + abs(beta) * c_etf) * 1e-4
        for h, t in enumerate(range(start, end + 1)):
            gross[t] += rets[h]
            nact[t] += 1
            if h == 0:
                cost[t] += c_rt
                tov[t] += notional
            if h == H - 1:
                cost[t] += c_rt
                tov[t] += notional
        pos.append({"date": x["date"], "etf": x["etf"], "mega": x["mega"], "ret": float(np.sum(rets))})
    idx = P["dates"]
    with np.errstate(all="ignore"):
        g = pd.Series(np.where(nact > 0, gross / np.maximum(nact, 1), 0.0), idx)
        c = pd.Series(np.where(nact > 0, cost / np.maximum(nact, 1), 0.0), idx)
        to = pd.Series(np.where(nact > 0, tov / np.maximum(nact, 1), 0.0), idx)
    return g, g - c, to, pd.DataFrame(pos), pd.Series(nact, idx)


def t1_report(g, net, to, pos, lo="2000-01-01"):
    out = {}
    for per, (a, b) in {"full": (lo, "2026-12-31"), "design": ("2000-01-01", "2007-12-31"),
                        "valid": ("2008-01-01", "2026-12-31"), "recent": ("2015-01-01", "2026-12-31")}.items():
        if per == "design" and lo > "2007":
            continue
        out[per] = daily_stats(g, net, to, a, b, pos)
    return out


# ============================================================================= F1 / F2 cross-sector SPDR trades
def spdr_trades(P):
    etf = list(P["etf"])
    d = P["dates"]
    S11 = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "XLRE", "XLC"]
    S9 = S11[:9]
    R = pd.DataFrame(P["er"][:, [etf.index(e) for e in S11]], index=d, columns=S11)
    Rid = pd.DataFrame(P["eid"][:, [etf.index(e) for e in S11]], index=d, columns=S11)
    BAD = pd.DataFrame(P["badop"][:, [etf.index(e) for e in S11]], index=d, columns=S11).astype(bool)
    spy = P["er"][:, etf.index("SPY")]
    XS = pd.DataFrame(np.broadcast_to(spy[:, None], R.shape), index=d, columns=S11)
    _, b, _ = D.rolling_ols(R, XS, intercept=True)
    X = R - b * XS
    lv = pd.DataFrame(np.log(P["edv"]), index=d, columns=etf)
    AV = lv - lv.rolling(20, min_periods=10).mean().shift(1)
    AVr = AV[S11].sub(AV["SPY"], axis=0).clip(-3, 3)
    # design-period pooled regressions (1999-2007, 9 original SPDRs), SE clustered by date
    def pooled(y, a, z, interact=True):
        df = pd.concat({"y": y[S9].stack(), "x": X[S9].stack(), "av": AVr[S9].stack()}, axis=1).dropna().loc[a:z]
        df["xav"] = df.x * df.av
        spec = ["x", "xav", "av"] if interact else ["x"]
        m = sm.OLS(df.y, sm.add_constant(df[spec])).fit(cov_type="cluster", cov_kwds={
            "groups": pd.factorize(df.index.get_level_values(0))[0]})
        return {k: fl(m.params[k], 5) for k in spec}, {k: fl(m.tvalues[k], 2) for k in spec}, int(len(df))
    regs = {}
    for lab, y in (("next_close", X.shift(-1)), ("skip1_close", X.shift(-2))):
        for per, (a, z) in (("design", ("1999-01-01", "2007-12-31")), ("valid", ("2008-01-01", "2026-12-31"))):
            c, t, n = pooled(y, a, z)
            regs[f"{lab}|{per}"] = {"coef": c, "t": t, "n": n}
            variant(f"F pooled {lab} {per}")
    cF, _, _ = pooled(X.shift(-1), "1999-01-01", "2007-12-31")
    cB, _, _ = pooled(X.shift(-1), "1999-01-01", "2007-12-31", interact=False)

    def weights(f):
        f = f.where(R.notna())
        dm = f.sub(f.mean(axis=1), axis=0)
        W = dm.div(dm.abs().sum(axis=1) / 2.0, axis=0)
        W[f.notna().sum(axis=1) < 5] = np.nan
        return W
    WF = weights((cF["x"] + cF["xav"] * AVr) * X)
    WB = weights(cB["x"] * X)
    out = {"design_coefficients": {"flow": cF, "base": cB}, "pooled_regressions": regs}
    series = {}
    for name, W in (("flow", WF), ("base", WB)):
        W0 = W.fillna(0.0)
        to_close = (W0 - W0.shift(1)).abs().sum(axis=1)            # no-drift turnover of the daily rebalance
        for entry, skip in (("close", 1), ("close", 0), ("open", 0)):
            if entry == "close":
                pr = (W.shift(1 + skip) * R).sum(axis=1, min_count=1)
                tov = to_close.shift(1 + skip)
            else:
                pr = (W.shift(1) * Rid).sum(axis=1, min_count=1)
                tov = (2 * W.abs().sum(axis=1)).shift(1)
            pr = pr.where(W.shift(1 + (skip if entry == "close" else 0)).notna().any(axis=1))
            series[f"{name}|{entry}|skip{skip}"] = (pr.dropna(), tov.reindex(pr.dropna().index).fillna(0.0))
            variant(f"F {name} {entry} skip{skip}")
    # robustness of F2: drop days on which any SPDR open is suspicious (== prior close or == same-day close)
    W = WB
    prc = (W.shift(1) * Rid).sum(axis=1, min_count=1)
    badday = (BAD & W.shift(1).notna()).any(axis=1)
    series["base|open|skip0|clean_opens"] = (prc.where(~badday).dropna(),
                                             (2 * W.abs().sum(axis=1)).shift(1).reindex(prc.where(~badday).dropna().index))
    variant("F base open clean-open days")
    res = {}
    for key, (pr, tov) in series.items():
        dd = {}
        for cname, c in (("1.5bp", 1.5), ("1bp", 1.0), ("2bp", 2.0)):
            net = pr - tov * c * 1e-4
            for per, (a, z) in (("full", ("1999-01-01", "2026-12-31")), ("design", ("1999-01-01", "2007-12-31")),
                                ("valid", ("2008-01-01", "2026-12-31")), ("recent", ("2015-01-01", "2026-12-31"))):
                st = daily_stats(pr, net, tov, a, z)
                if cname == "1.5bp":
                    dd[per] = st
                else:
                    dd[per][f"sharpe_net_{cname}"] = st["sharpe_net"]
        dd["frac_days_bad_open"] = fl(badday.loc["2008":].mean(), 3)
        res[key] = dd
    # incremental alpha of flow over base (+ factors), validation
    inc = {}
    for entry, skip in (("close", 1), ("open", 0)):
        a_ = series[f"flow|{entry}|skip{skip}"][0].rename("y")
        b_ = series[f"base|{entry}|skip{skip}"][0].rename("b")
        df = pd.concat([a_, b_, FAC], axis=1, join="inner").dropna()
        for per, (a, z) in (("design", ("1999-01-01", "2007-12-31")), ("valid", ("2008-01-01", "2026-12-31"))):
            dd = df.loc[a:z]
            m = sm.OLS(dd["y"], sm.add_constant(dd[["b", "MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]])).fit(
                cov_type="HAC", cov_kwds={"maxlags": 5})
            inc[f"{entry}|skip{skip}|{per}"] = {"alpha_ann_pct": fl(m.params["const"] * 25200, 2),
                                               "alpha_t": fl(m.tvalues["const"], 2)}
    res["incremental_flow_over_base_plus_ff7"] = inc
    res["crisis_share_base_open_2008_2009"] = crisis_share(series["base|open|skip0"][0], years=(2008, 2009))
    out["strategies"] = res
    return out


# ============================================================================= E2 propagators, natural experiments, F1 placebo
def ew_series(P, E, which, field="arA"):
    """Daily EW mean of `field` over the peer group `which` of ETF E (era-aware composition, daily membership)."""
    d = P["dates"]
    bounds = sorted({d[0], D_XLC, D_GICS18, D_GICS23, D_RE16})
    out = np.full(len(d), np.nan)
    cur500 = P["idx"] == "SP500"
    for k, b in enumerate(bounds):
        e = bounds[k + 1] if k + 1 < len(bounds) else d[-1] + pd.Timedelta(days=1)
        rows = np.where((d >= b) & (d < e))[0]
        if len(rows) == 0:
            continue
        comp = composition(P, E, b)
        if which == "held_n9":
            M = comp[None, :] & cur500[None, :] & (d.values[rows][:, None] >= P["added"][None, :])
        elif which == "small_n9":
            M = np.broadcast_to((comp & ~cur500)[None, :], (len(rows), len(comp)))
        elif which == "held_pit":
            M = comp[None, :] & P["pit"][rows]
        else:   # nh_pit
            M = (comp & ~cur500)[None, :] & ~P["pit"][rows]
        X = np.where(M, P[field][rows], np.nan)
        with np.errstate(all="ignore"):
            out[rows] = np.nanmean(X, axis=1)
    return pd.Series(out, index=d)


def propagators(P, earn_win):
    """Pooled (mega, day) regressions while the mega-cap is in its SPDR: peers' EW AR on day 0 and days +1..+5
    on the shock e and e x 1[|z|>2.5] (and e x earnings window, 2002+); SE clustered by date."""
    d = P["dates"]
    added = dict(zip(P["tick"], pd.to_datetime(P["added"])))
    megas = list(P["megas"])
    S = {(E, g): ew_series(P, E, g) for E in MEGA_ETFS for g in ("held_n9", "small_n9", "held_pit", "nh_pit")}
    rows = []
    for k, m in enumerate(megas):
        e = pd.Series(P["en9"][:, k], index=d)
        z = pd.Series(P["zn9"][:, k], index=d)
        for E in (["XLK", "XLC"] if m in ("GOOGL", "META") else [MEGAS[m]]):
            sel = np.asarray(d >= added[m])
            if m in ("GOOGL", "META"):
                sel &= np.asarray(d < D_XLC) if E == "XLK" else np.asarray(d >= D_XLC)
            df = pd.DataFrame({"e": e[sel], "z": z[sel]})
            for g in ("held_n9", "small_n9", "held_pit", "nh_pit"):
                a = S[(E, g)]
                df[f"a0_{g}"] = a.reindex(df.index)
                df[f"a15_{g}"] = sum(a.shift(-h) for h in range(1, 6)).reindex(df.index)
            df["earn"] = [(m, i) in earn_win for i in np.where(sel)[0]]
            rows.append(df)
    pan = pd.concat(rows).dropna(subset=["e", "z"]).sort_index(kind="stable")
    pan["eD"] = pan["e"] * (pan["z"].abs() > THR)
    pan["eE"] = pan["e"] * pan["earn"].astype(float)
    out = {}
    for per in ("valid", "recent"):
        a, b = PER[per]
        dd = pan.loc[a:b]
        for g in ("held_n9", "small_n9", "held_pit", "nh_pit"):
            for y in ("a0", "a15"):
                for spec in (["e", "eD"], ["e", "eD", "eE"]):
                    q = dd.dropna(subset=[f"{y}_{g}"] + spec)
                    m_ = sm.OLS(q[f"{y}_{g}"], sm.add_constant(q[spec])).fit(
                        cov_type="cluster", cov_kwds={"groups": pd.factorize(q.index)[0]})
                    out[f"{per}|{g}|{y}|{'+'.join(spec)}"] = {k_: [fl(m_.params[k_], 4), fl(m_.tvalues[k_], 1)]
                                                             for k_ in spec} | {"n": int(len(q))}
    return out


def natural_experiments(P):
    d = P["dates"]
    k = list(P["megas"]).index("TSLA")
    added_t = pd.Timestamp(pd.to_datetime(P["added"][list(P["tick"]).index("TSLA")]))
    z = P["zn9"][:, k]
    pre = [{"i": int(i), "date": d[i], "etf": "XLY", "mega": "TSLA", "zsum": float(z[i]), "s": int(np.sign(z[i])),
            "earn_win": False} for i in np.where(np.abs(np.nan_to_num(z)) > THR)[0] if d[i] < added_t]
    evp = pd.DataFrame(pre)
    out = {}
    prof, _ = profiles(P, evp, "arA", "sigA", ("held_n9", "small_n9", "held_pit", "nh_pit"))
    allm = np.ones(len(evp), bool)
    out["tsla_before_inclusion_XLY_peers"] = {"held_n9": summarize(evp, prof["held_n9"], allm, 0),
                                              "small_n9": summarize(evp, prof["small_n9"], allm, 0),
                                              "gap_pit": did(evp, prof["held_pit"], prof["nh_pit"], allm)}
    return out


def googl_meta_it(P, ev):
    gm = ev[ev["mega"].isin(["GOOGL", "META"])].copy()
    gm["etf"] = "IT_CORE"
    gm = gm.reset_index(drop=True)
    prof, _ = profiles(P, gm, "arA", "sigA", ("held_n9", "small_n9", "held_pit", "nh_pit"))
    out = {}
    for lab, mk in (("in_xlk", (gm["date"] < D_XLC).values), ("after_xlc", (gm["date"] >= D_XLC).values)):
        out[lab] = {"held_n9": summarize(gm, prof["held_n9"], mk, 0), "small_n9": summarize(gm, prof["small_n9"], mk, 0),
                    "gap_n9": did(gm, prof["held_n9"], prof["small_n9"], mk),
                    "gap_pit": did(gm, prof["held_pit"], prof["nh_pit"], mk)}
    return out


def f1_volume_placebo(P, ndraw=100):
    """Each SPDR's abnormal-volume series circularly shifted by >= 1 year, design re-calibration, incremental t of
    flow over base in validation (close, skip 1)."""
    etf = list(P["etf"])
    d = P["dates"]
    S11 = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "XLRE", "XLC"]
    S9 = S11[:9]
    R = pd.DataFrame(P["er"][:, [etf.index(e) for e in S11]], index=d, columns=S11)
    spy = P["er"][:, etf.index("SPY")]
    XS = pd.DataFrame(np.broadcast_to(spy[:, None], R.shape), index=d, columns=S11)
    _, b, _ = D.rolling_ols(R, XS, intercept=True)
    X = R - b * XS
    lv = pd.DataFrame(np.log(P["edv"]), index=d, columns=etf)
    AV = lv - lv.rolling(20, min_periods=10).mean().shift(1)
    AVr0 = AV[S11].sub(AV["SPY"], axis=0).clip(-3, 3)
    y = X.shift(-1)

    def coefs(AVr):
        df = pd.concat({"y": y[S9].stack(), "x": X[S9].stack(), "av": AVr[S9].stack()}, axis=1).dropna()
        df = df.loc["1999-01-01":"2007-12-31"]
        Z = np.column_stack([np.ones(len(df)), df.x, df.x * df.av, df.av])
        return np.linalg.lstsq(Z, df.y.values, rcond=None)[0]

    def wts(f):
        f = f.where(R.notna())
        dm = f.sub(f.mean(axis=1), axis=0)
        W = dm.div(dm.abs().sum(axis=1) / 2.0, axis=0)
        W[f.notna().sum(axis=1) < 5] = np.nan
        return W

    def inc_t(AVr):
        c = coefs(AVr)
        WF = wts((c[1] + c[2] * AVr) * X)
        WB = wts(-1.0 * X)
        pf = (WF.shift(2) * R).sum(axis=1, min_count=1)
        pb = (WB.shift(2) * R).sum(axis=1, min_count=1)
        df = pd.concat([pf.rename("y"), pb.rename("b")], axis=1).dropna().loc["2008-01-01":"2026-12-31"]
        m = sm.OLS(df["y"], sm.add_constant(df[["b"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        return float(m.tvalues["const"]), c
    act, c0 = inc_t(AVr0)
    pl = []
    for _ in range(ndraw):
        A = AVr0.copy()
        for col in A.columns:
            A[col] = np.roll(AVr0[col].values, int(RNG.integers(252, len(A) - 252)))
        pl.append(inc_t(A)[0])
    pl = np.array(pl)
    return {"actual_incremental_t_vs_base_only": fl(act, 2), "design_interaction_c": fl(c0[2], 4),
            "placebo_t_p05_p50_p95": [fl(np.percentile(pl, q), 2) for q in (5, 50, 95)],
            "p_two_sided": fl((np.abs(pl) >= abs(act)).mean(), 3), "draws": ndraw}


# ============================================================================= point-in-time mega-cap selection
def pit_megas(P):
    """Top-2 stocks by trailing 252-day mean dollar volume among PIT S&P 500 members of each SPDR's era-aware
    composition, chosen on the first trading day of each year (no look-ahead in the choice of shock sources)."""
    d = P["dates"]
    dvbar = pd.DataFrame(P["dv"], index=d).rolling(252, min_periods=126).mean().shift(1).values
    sel = {}
    for Y in range(1999, 2027):
        i0 = d.searchsorted(pd.Timestamp(f"{Y}-01-01"))
        if i0 >= len(d):
            break
        for E in MEGA_ETFS:
            cand = composition(P, E, d[i0], exclude_megas=False) & P["pit"][i0] & np.isfinite(dvbar[i0])
            idx = np.where(cand)[0]
            sel[(Y, E)] = idx[np.argsort(-dvbar[i0, idx])[:2]] if len(idx) >= 5 else np.array([], int)
    return sel


def build_events_pit(P, sel, earn_win):
    d, tick = P["dates"], list(P["tick"])
    rows = []
    for (Y, E), cols in sel.items():
        rr = np.where(d.year == Y)[0]
        for j in cols:
            with np.errstate(all="ignore"):
                zz = P["arB"][rr, j] / P["sigB"][rr, j]
            for ii, zv in zip(rr, zz):
                if np.isfinite(zv) and abs(zv) > THR and P["pit"][ii, j]:
                    rows.append({"i": int(ii), "date": d[ii], "etf": E, "mega": tick[j], "z": float(zv),
                                 "earn_win": (tick[j], int(ii)) in earn_win})
    ev = pd.DataFrame(rows)
    out = []
    for (i, E), g in ev.groupby(["i", "etf"]):
        k = g["z"].abs().values.argmax()
        out.append({"i": i, "date": g["date"].iloc[0], "etf": E, "mega": g["mega"].iloc[k], "zsum": g["z"].sum(),
                    "earn_win": bool(g["earn_win"].iloc[k]), "earn_exact": False})
    agg = pd.DataFrame(out).sort_values(["date", "etf"]).reset_index(drop=True)
    agg["s"] = np.sign(agg["zsum"]).astype(int)
    return agg


def dose_av(P, ev, prof, held, ctrl):
    """Terciles of the SPDR's abnormal log dollar volume on the event day (past-only 20-day baseline), validation."""
    etf = list(P["etf"])
    lv = pd.DataFrame(np.log(P["edv"]), index=P["dates"], columns=etf)
    AV = (lv - lv.rolling(20, min_periods=10).mean().shift(1)).values
    av = np.array([AV[r.i, etf.index(r.etf)] for r in ev.itertuples()])
    mk = pmask(ev, "valid") & np.isfinite(av)
    q = pd.qcut(pd.Series(av[mk]).rank(method="first"), 3, labels=False).values
    out = {}
    for b in range(3):
        m2 = mk.copy()
        m2[mk] = q == b
        h, n = summarize(ev, prof[held], m2, 0), summarize(ev, prof[ctrl], m2, 0)
        out[f"q{b + 1}"] = {"av_range": [fl(av[m2].min(), 2), fl(av[m2].max(), 2)], "n": int(m2.sum()),
                            "held_d0_bp": h["d0_bp"], "held_car1_5_bp": h["car1_5_bp"], "held_car1_5_t": h["car1_5_t"],
                            "not_held_d0_bp": n["d0_bp"], "not_held_car1_5_bp": n["car1_5_bp"]} | did(ev, prof[held], prof[ctrl], m2)
    return out


# ============================================================================= main
def main():
    P = D.build()
    log("panel loaded")
    res = {"id": "N9A_audit", "audits": "N9_etf_flow_spillover"}
    chk = {}
    # ---------------------------------------------------------------- data checks
    chk["etf_return_check"] = P["etf_check"][0]
    chk["stock_calendar"] = {"rows": int(len(P["dates"])), "weekend_rows": int((P["dates"].dayofweek >= 5).sum()),
                             "first": str(P["dates"][0].date()), "last": str(P["dates"][-1].date())}
    # truncation test: recompute the N9-definition z at 25 random event dates using data up to t only
    win, exact = earnings_days(P)
    ev = build_events(P, "zn9", earn=(win, exact))
    # N9's per-event table is kept privately (data/private_results/, not published; DATA_LICENSES.md)
    n9ev = pd.read_csv(ROOT / "data" / "private_results" / "N9_etf_flow_spillover_events.csv", parse_dates=["date"])
    n9ev = n9ev[n9ev["kind"] == "in_etf"]
    s1, s2 = set(zip(ev["date"], ev["etf"])), set(zip(n9ev["date"], n9ev["etf"]))
    chk["event_set_vs_N9"] = {"mine": len(s1), "n9": len(s2), "common": len(s1 & s2)}
    m2 = ev.merge(n9ev[["date", "etf", "s", "earn"]], on=["date", "etf"], suffixes=("", "_n9"))
    chk["event_sign_agreement"] = fl((m2["s"] == m2["s_n9"]).mean(), 4)
    chk["earn_flag_agreement_with_N9"] = fl((m2["earn_win"] == m2["earn"]).mean(), 4)
    tick = list(P["tick"])
    spy = pd.Series(P["er"][:, list(P["etf"]).index("SPY")], index=P["dates"])
    dev = []
    for row in ev.sample(25, random_state=1).itertuples():
        i, m = row.i, row.mega
        y = pd.Series(P["r"][:i + 1, tick.index(m)].astype(float), index=P["dates"][:i + 1])
        x = spy.iloc[:i + 1]
        yy, xx = y.iloc[i - 252:i], x.iloc[i - 252:i]          # rows t-252..t-1 only
        okk = yy.notna() & xx.notna()
        bb = np.cov(xx[okk], yy[okk], bias=True)[0, 1] / np.var(xx[okk])
        bb = 2 / 3 * bb + 1 / 3
        # residuals in the sigma window use each day's own past-only beta: recompute them with truncated data
        res_ = []
        for jj in range(i - 252, i):
            y2, x2 = y.iloc[jj - 252:jj], x.iloc[jj - 252:jj]
            o2 = y2.notna() & x2.notna()
            if o2.sum() < 126:
                res_.append(np.nan)
                continue
            b2 = 2 / 3 * (np.cov(x2[o2], y2[o2], bias=True)[0, 1] / np.var(x2[o2])) + 1 / 3
            res_.append(y.iloc[jj] - b2 * x.iloc[jj])
        sg = np.nanstd(res_, ddof=1)
        ztr = (y.iloc[i] - bb * x.iloc[i]) / sg
        dev.append(abs(ztr - P["zn9"][i, list(P["megas"]).index(m)]))
    chk["shock_truncation_test_max_abs_z_diff"] = fl(np.nanmax(dev), 6)
    variant("check: truncation test of shock z (25 events)")
    # earnings timing: share of earnings-window shocks that fall on the clock-implied reaction day
    ew = ev[ev["earn_win"]]
    chk["earnings_window_events"] = int(len(ew))
    chk["earnings_window_on_exact_reaction_day"] = fl(ew["earn_exact"].mean(), 3)
    # PIT coverage of the S&P 500 (survivorship): true members vs members present in the price panel
    hc = pd.read_csv(CACHE / "sp500_hist" / "sp500_historical_components.csv", parse_dates=["date"]).set_index("date")
    cov = {}
    for yv in ("2000-06-30", "2004-06-30", "2008-06-30", "2012-06-29", "2016-06-30", "2020-06-30", "2024-06-28"):
        t = pd.Timestamp(yv)
        n_true = len(hc.loc[:t].iloc[-1]["tickers"].split(","))
        i = P["dates"].get_indexer([t])[0]
        n_pit = int((P["pit"][i] & np.isfinite(P["r"][i])).sum())
        n_n9 = int(((P["idx"] == "SP500") & (P["added"] <= np.datetime64(t)) & np.isfinite(P["r"][i])).sum())
        cov[yv] = {"sp500_true": n_true, "pit_members_with_data": n_pit, "n9_held_universe": n_n9}
    chk["sp500_coverage"] = cov
    res["data_checks"] = chk
    log("data checks done", chk["event_set_vs_N9"], chk["shock_truncation_test_max_abs_z_diff"])

    # ---------------------------------------------------------------- event study
    inn = np.ones(len(ev), bool)
    sets = ("held_n9", "small_n9", "held_pit", "nh_pit", "nh_pit_wide", "small_contam", "held_n9_ns", "held_pit_ns")
    profA, npA = profiles(P, ev, "arA", "sigA", sets)
    profB, npB = profiles(P, ev, "arB", "sigB", ("held_n9", "small_n9", "held_pit", "nh_pit", "nh_pit_wide"))
    log("profiles done")
    ES = {}
    ES["A_n9_membership"] = event_block(ev, profA, "held_n9", "small_n9")
    variant("ES model A, N9 membership")
    ES["A_pit_membership"] = event_block(ev, profA, "held_pit", "nh_pit")
    variant("ES model A, PIT membership")
    ES["A_pit_vs_wide_control"] = event_block(ev, profA, "held_pit", "nh_pit_wide", nboot=0)
    variant("ES model A, PIT held vs all non-members")
    ES["A_n9_held_nonshocked"] = {p: summarize(ev, profA["held_n9_ns"], pmask(ev, p), 0) for p in PER}
    variant("ES model A, N9 non-shocked held")
    ES["B_n9_membership"] = event_block(ev, profB, "held_n9", "small_n9", nboot=0)
    variant("ES model B, N9 membership")
    ES["B_pit_membership"] = event_block(ev, profB, "held_pit", "nh_pit")
    variant("ES model B, PIT membership")
    exc = ~pd.DatetimeIndex(ev["date"]).year.isin([2008, 2009, 2020])
    ES["A_pit_ex_2008_2009_2020"] = event_block(ev, profA, "held_pit", "nh_pit", extra=np.asarray(exc), nboot=0)
    variant("ES model A PIT ex crisis")
    since02 = pmask(ev, "full") & (pd.DatetimeIndex(ev["date"]) >= "2002-01-01")
    ES["A_pit_earnings_window"] = event_block(ev, profA, "held_pit", "nh_pit", extra=ev["earn_win"].values & since02, nboot=500)
    ES["A_pit_non_earnings"] = event_block(ev, profA, "held_pit", "nh_pit", extra=~ev["earn_win"].values & since02, nboot=0)
    variant("ES model A PIT earnings / non-earnings")
    # contamination of N9's 'not held' control by stocks that WERE S&P 500 members on the event date
    cont = {}
    for per in PER:
        mk = pmask(ev, per)
        a, b = npA["small_contam"][mk], npA["small_n9"][mk]
        cont[per] = {"mean_control_size_n9": fl(b.mean(), 1), "mean_contaminated": fl(a.mean(), 1),
                     "share_contaminated": fl(a.sum() / b.sum(), 3),
                     "mean_held_n9": fl(npA["held_n9"][mk].mean(), 1), "mean_held_pit": fl(npA["held_pit"][mk].mean(), 1),
                     "mean_control_pit": fl(npA["nh_pit"][mk].mean(), 1)}
        sub = {}
        for E in MEGA_ETFS:
            mm = mk & (ev["etf"] == E).values
            if mm.sum():
                sub[E] = fl(npA["small_contam"][mm].sum() / max(npA["small_n9"][mm].sum(), 1), 3)
        cont[per]["share_contaminated_by_etf"] = sub
    ES["control_contamination"] = cont
    # co-move of the contaminated stocks themselves (they are SPDR holdings mislabelled 'not held')
    ES["contaminated_subgroup"] = {p: summarize(ev, profA["small_contam"], pmask(ev, p), 0) for p in ("full", "valid")}
    # within-stock switchers
    swA, nsw = switcher_panel(P, ev, "arA")
    sw = {"n_switcher_stocks": nsw}
    for per in ("full", "valid", "recent"):
        a, b = PER[per]
        dd = swA[(swA["date"] >= a) & (swA["date"] <= b)]
        sw[per] = {"d0": fe_reg(dd, "a0"), "car1_5": fe_reg(dd, "a15")}
    ES["within_stock_switchers_modelA"] = sw
    variant("ES within-stock switchers")
    # alternative shock definition (model B residual, unshrunk beta with intercept, in-window sigma)
    evb = build_events(P, "zb", earn=(win, exact))
    pb, _ = profiles(P, evb, "arA", "sigA", ("held_n9", "small_n9", "held_pit", "nh_pit"))
    ES["alt_shock_def_modelB_events"] = {"n_events": int(len(evb)),
                                         "n9_membership": event_block(evb, pb, "held_n9", "small_n9", nboot=0),
                                         "pit_membership": event_block(evb, pb, "held_pit", "nh_pit", nboot=0)}
    variant("ES alt shock definition")
    # per-mega day-0 co-move (PIT, full)
    ES["by_mega_pit_full"] = {m: {"held": summarize(ev, profA["held_pit"], (ev["mega"] == m).values, 0),
                                  "not_held": summarize(ev, profA["nh_pit"], (ev["mega"] == m).values, 0)}
                              for m in MEGAS}
    ES["A_pit_earnings_exact_reaction_day"] = event_block(ev, profA, "held_pit", "nh_pit",
                                                          extra=ev["earn_exact"].values & since02, nboot=500)
    variant("ES model A PIT earnings exact reaction day")
    res["event_study"] = ES
    log("event study done")
    res["e2_propagators"] = propagators(P, win)
    variant("E2 propagator regressions (valid, recent; 4 groups; 2 specs; 2 horizons)")
    res["natural_experiments"] = natural_experiments(P) | {"googl_meta_core_it": googl_meta_it(P, ev)}
    variant("natural experiments TSLA pre-inclusion, GOOGL/META -> IT core")
    res["event_study"]["dose_response_etf_abnormal_dollar_volume_valid_pit"] = dose_av(P, ev, profA, "held_pit", "nh_pit")
    variant("ES dose response in SPDR abnormal dollar volume")
    log("E2 and natural experiments done")
    # point-in-time mega-cap selection: event study and T1
    sel = pit_megas(P)
    evp = build_events_pit(P, sel, win)
    pp, _ = profiles(P, evp, "arA", "sigA", ("held_pit", "nh_pit"), excl_map=sel)
    names = sorted({P["tick"][j] for v in sel.values() for j in v})
    res["pit_mega_selection"] = {"n_events": int(len(evp)), "stocks_ever_selected": names,
                                 "event_study_pit_membership": event_block(evp, pp, "held_pit", "nh_pit")}
    variant("PIT mega selection event study")
    betas_p = hedge_betas(P, "pit")
    setp = t1_setup(P, evp, "pit", "arA", "sigA", betas_p, excl_map=sel)
    gq, nq, tq, posq, _ = t1_run(P, setp, "close0", 1, "etf")
    res["pit_mega_selection"]["t1_close0_H1_etf"] = t1_report(gq, nq, tq, posq)
    res["pit_mega_selection"]["t1_crisis_share"] = crisis_share(gq)
    gq2, nq2, tq2, posq2, _ = t1_run(P, setp, "close0", 1, "etf", c_stk=2.0, c_etf=1.0)
    res["pit_mega_selection"]["t1_net_sharpe_valid_low_cost_2_1"] = daily_stats(gq2, nq2, tq2, *PER["valid"])["sharpe_net"]
    variant("PIT mega selection T1 (+ low-cost)")
    log("PIT mega selection done", len(evp))

    # ---------------------------------------------------------------- T1 trade
    T1 = {}
    for which in ("n9", "pit"):
        betas = hedge_betas(P, which)
        setup = t1_setup(P, ev, which, "arA", "sigA", betas)
        lab = f"membership_{which}"
        T1[lab] = {}
        series = {}
        for entry in ("close0", "open1", "close1"):
            for H in (1, 5):
                for hedge in ("etf", "spy"):
                    if which == "pit" and (H == 5 or hedge == "spy") and entry != "close0":
                        continue
                    g, net, to, pos, na = t1_run(P, setup, entry, H, hedge)
                    lo = "2008-01-01" if entry == "open1" else "2000-01-01"
                    T1[lab][f"{entry}|H{H}|{hedge}"] = t1_report(g, net, to, pos, lo=lo)
                    series[f"{entry}|H{H}|{hedge}"] = (g, net, to, pos)
                    variant(f"T1 {which} {entry} H{H} {hedge}")
        g, net, to, pos = series["close0|H1|etf"]
        T1[lab]["primary_frac_days_active_valid"] = fl((g.loc["2008":] != 0).mean(), 3)
        T1[lab]["primary_crisis_share"] = crisis_share(g)
        # protocol cost grid for the primary implementation
        grid = {}
        for cname, (cs, ce) in COSTS.items():
            g2, n2, t2, p2, _ = t1_run(P, setup, "close0", 1, "etf", c_stk=cs, c_etf=ce)
            grid[cname] = {per: {"sharpe_net": daily_stats(g2, n2, t2, *PER[per])["sharpe_net"]}
                           for per in ("valid", "recent")}
            variant(f"T1 {which} cost {cname}")
        T1[lab]["primary_net_sharpe_cost_grid"] = grid
        # earnings-window-only events
        sel = np.array([x["earn_win"] for x in setup])
        g3, n3, t3, p3, _ = t1_run(P, setup, "close0", 1, "etf", sel=sel)
        T1[lab]["earnings_only_close0_H1"] = t1_report(g3, n3, t3, p3, lo="2002-01-01")
        variant(f"T1 {which} earnings only")
        if which == "n9":
            # random-sign placebo on the same event days (200 draws), validation gross Sharpe
            act = sr(g.loc["2008":])
            pl = []
            for _ in range(200):
                gr, *_ = t1_run(P, setup, "close0", 1, "etf", sign_mode="random")
                pl.append(sr(gr.loc["2008":]))
            T1[lab]["random_sign_placebo_valid"] = {"actual": fl(act, 3), "placebo_mean": fl(np.mean(pl), 3),
                                                    "placebo_p95": fl(np.percentile(pl, 95), 3),
                                                    "p_value": fl((np.array(pl) >= act).mean(), 3)}
            variant("T1 random sign placebo (200)")
            # leave-one-year-out and per-period shares of P&L
            v = g.loc["2008":]
            by = v.groupby(v.index.year).sum()
            T1[lab]["valid_top3_years_share"] = fl(by.sort_values(ascending=False).iloc[:3].sum() / by.sum(), 3)
            T1[lab]["valid_share_2008_2020_only"] = fl(by.loc[[2008, 2020]].sum() / by.sum(), 3)
            # all-days sector-reversal baseline (every day, each mega SPDR, against the held peers' own move) and
            # the incremental alpha of the event trade over it + FF5 + UMD + STR
            Sn = {E: ew_series(P, E, "held_n9") for E in MEGA_ETFS}
            rows_b = []
            for E in MEGA_ETFS:
                a_ = Sn[E]
                for i in np.where(np.isfinite(a_.values) & (P["dates"] >= "1999-06-01"))[0]:
                    rows_b.append({"i": int(i), "date": P["dates"][i], "etf": E, "mega": "", "s": int(np.sign(a_.iloc[i]) or 1),
                                   "earn_win": False})
            evB = pd.DataFrame(rows_b)
            setB = t1_setup(P, evB, "n9", "arA", "sigA", betas, ns=False)
            gB, nB, tB, pB, _ = t1_run(P, setB, "close0", 1, "etf")
            T1[lab]["baseline_all_days_sector_reversal"] = t1_report(gB, nB, tB, pB)
            inc = {}
            for per in ("valid", "recent"):
                df = pd.concat([g.rename("y"), gB.rename("b"), FAC], axis=1, join="inner").loc[PER[per][0]:PER[per][1]].dropna()
                m_ = sm.OLS(df["y"], sm.add_constant(df[["b", "MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]])).fit(
                    cov_type="HAC", cov_kwds={"maxlags": 5})
                inc[per] = {"alpha_ann_pct": fl(m_.params["const"] * 25200, 2), "alpha_t": fl(m_.tvalues["const"], 2),
                            "beta_base": fl(m_.params["b"], 3)}
            T1[lab]["incremental_over_all_days_reversal_ff7"] = inc
            variant("T1 all-days reversal baseline + incremental alpha")
        log("T1", which, "done")
    res["t1_event_trade"] = T1

    # ---------------------------------------------------------------- F1 / F2
    res["f1_f2_spdr_trades"] = spdr_trades(P)
    res["f1_f2_spdr_trades"]["f1_shifted_volume_placebo"] = f1_volume_placebo(P, 100)
    variant("F1 shifted-volume placebo (100 draws)")
    log("F1/F2 done")
    # ---------------------------------------------------------------- granular variant count (config x period)
    ESr = res["event_study"]
    n_es = sum(len([k for k in v if k in PER]) for k, v in ESr.items()
               if isinstance(v, dict) and any(k2 in PER for k2 in v))
    n_es += 2 * len(PER)                                     # alternative shock definition, two memberships
    n_es += len(MEGAS) + 6 + 3 + len(PER)                    # by-mega, switchers (3 periods x 2), dose terciles, PIT megas
    n_t1 = sum(len([k for k in v if "|H" in k]) for v in res["t1_event_trade"].values()) + 6 + 2 + 1 + 1 + 2
    n_f = 4 + 7 * 3 + 4 + 1
    breakdown = {"event_study_config_x_period": n_es, "e2_regressions": len(res["e2_propagators"]),
                 "natural_experiments": 3, "t1_variants": n_t1, "f1_f2_variants": n_f}
    res["n_variants_tried"] = int(sum(breakdown.values()))
    res["variant_breakdown"] = breakdown
    res["variant_log"] = VAR
    # ---------------------------------------------------------------- compact summary with the numbers that matter
    A9, AP = ESr["A_n9_membership"], ESr["A_pit_membership"]
    T9 = res["t1_event_trade"]["membership_n9"]
    F = res["f1_f2_spdr_trades"]["strategies"]
    res["summary"] = {
        "reproduction_N9_membership": {p_: {"held_d0": A9[p_]["held"]["d0_bp"], "not_held_d0": A9[p_]["not_held"]["d0_bp"],
                                            "held_car1_5": A9[p_]["held"]["car1_5_bp"], "held_car1_5_t": A9[p_]["held"]["car1_5_t"],
                                            "not_held_car1_5": A9[p_]["not_held"]["car1_5_bp"],
                                            "reversal": A9[p_]["held"]["reversal_frac"], "reversal_ci90": A9[p_]["held"].get("reversal_frac_ci90"),
                                            "gap_d0": A9[p_]["held_minus_not_held"]["gap_d0_bp"], "gap_d0_t": A9[p_]["held_minus_not_held"]["gap_d0_t"],
                                            "gap_car1_5": A9[p_]["held_minus_not_held"]["gap_car1_5_bp"],
                                            "gap_car1_5_t": A9[p_]["held_minus_not_held"]["gap_car1_5_t"]} for p_ in ("full", "valid", "recent")},
        "pit_membership": {p_: {"gap_d0": AP[p_]["held_minus_not_held"]["gap_d0_bp"], "gap_d0_t": AP[p_]["held_minus_not_held"]["gap_d0_t"],
                                "gap_car1_5": AP[p_]["held_minus_not_held"]["gap_car1_5_bp"],
                                "reversal": AP[p_]["held"]["reversal_frac"]} for p_ in ("full", "valid", "recent")},
        "valid_gap_ex_2008_2009_2020": ESr["A_pit_ex_2008_2009_2020"]["valid"]["held_minus_not_held"],
        "within_stock_switchers_valid_d0": ESr["within_stock_switchers_modelA"]["valid"]["d0"],
        "control_contamination_share": ESr["control_contamination"]["full"]["share_contaminated"],
        "t1_valid": T9["close0|H1|etf"]["valid"], "t1_recent": T9["close0|H1|etf"]["recent"],
        "t1_net_sharpe_cost_grid": T9["primary_net_sharpe_cost_grid"], "t1_crisis_share": T9["primary_crisis_share"],
        "t1_pit_membership_valid": res["t1_event_trade"]["membership_pit"]["close0|H1|etf"]["valid"],
        "t1_pit_mega_selection_valid": res["pit_mega_selection"]["t1_close0_H1_etf"]["valid"],
        "f1_valid": F["flow|close|skip1"]["valid"], "f2_valid": F["base|open|skip0"]["valid"],
        "f2_recent": F["base|open|skip0"]["recent"], "f2_clean_opens_valid": F["base|open|skip0|clean_opens"]["valid"]}
    res["recommended_verdicts"] = {
        "T1 event trade, primary pre-registered": "dead",
        "T1b event trade, 5-day hold": "dead",
        "E1 response function of sector peers to mega-cap shocks": "descriptive",
        "E2 mega-cap-to-peer propagator per unit shock": "descriptive",
        "F1 sector-SPDR flow proxy (abnormal dollar volume x return)": "dead",
        "F2 plain next-open cross-sector SPDR reversal": "untradable (N9 said dead; known sector short-term reversal)"}
    def enc(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, (np.floating, float)):
            return fl(o)
        return str(o)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1, default=enc)
    log("saved", OUT, "variants", len(VAR))
    return res


if __name__ == "__main__":
    main()
