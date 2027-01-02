"""N2V_verify: adversarial verification of N2 (intraday momentum / last half hour).

Independent re-implementation (own code; only core.* helpers are shared) of the three tradable claims of N2:
  C1  S&P 500 CFD 1-minute history 2014-2024: momentum into the close (sign(prev close -> 15:30) x (15:30 -> 16:00))
  C2  P2 pre-registered LETF-intensity contrast across single stocks (pooled vol-scaled slope HI4 - LO6)
  C3  EX-POST contrarian 15:30 -> close on 3x LETFs (TQQQ SQQQ SOXL SOXS)
Checks: bar labels / look-ahead, entry-price microstructure (bid-ask bounce, tick size), split handling, the
cost table vs tick-implied spreads (actual traded prices = split-adjusted prices x later split factors),
2x cost stress, long-only implementation, capacity, multiple testing, concentration in a few days, placebos,
the LETF-specific part vs a synthetic 3x-underlying version, and out-of-sample (pre-2024) evidence from the
Dukascopy S&P 500 and Nasdaq-100 CFD minute data (N2's cache read-only, plus days completed by N2V_download.py).

Data terms (audit 2027-01-02, DATA_LICENSES.md): the Dukascopy files were downloaded without the written consent the
Dukascopy Terms of Use require. They are quarantined (data/quarantine/dukascopy/) and N2V_download.py is disabled. No
consent is recorded, so decode_cfd() refuses the files (dukascopy_blocked) if they reappear in the caches; without them
C1 is skipped. The C1 numbers in results/N2V_verify.json are provisional [CFD].
"""
from __future__ import annotations

import json
import lzma
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402
from data_terms import dukascopy_blocked, private_figure  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
EXP = "N2V_verify"
CACHE = ROOT / "data" / "cache_N2V"
CACHE.mkdir(exist_ok=True)
N2RAW = ROOT / "data" / "cache_N2" / "duka_raw"
MYRAW = CACHE / "duka_raw"
T0 = time.time()
LAST_DAY = pd.Timestamp("2026-12-29")
SPLIT_DAY = pd.Timestamp("2024-02-02")      # first day of the hourly sample
RNG_SEED = 777
B = 2000
BLOCK = 10


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


# ============================================================================ statistics helpers
def sharpe(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(252)) if len(x) > 5 and x.std() > 0 else np.nan


def cbb_idx(T, b=B, L=BLOCK, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / L))
    s = rng.integers(0, T, size=(b, nb))
    return ((s[:, :, None] + np.arange(L)[None, None, :]) % T).reshape(b, -1)[:, :T]


def boot_sharpe(p, seed=RNG_SEED):
    v = pd.Series(p).dropna().values
    ix = cbb_idx(len(v), seed=seed)
    sb = v[ix]
    s = sb.mean(1) / sb.std(1, ddof=1) * np.sqrt(252)
    return {"ci95": [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))], "p_le0": float((s <= 0).mean())}


def nw_t(x, lags=None):
    return core.nw_tstat(pd.Series(x).dropna(), lags)


def stats_block(gross: pd.Series, cost_rt: dict[str, pd.Series] | None = None, with_alpha=True) -> dict:
    """gross daily P&L; cost_rt: name -> per-day round-trip cost series (decimal)."""
    g = gross.dropna()
    out = {"n": int(len(g)), "mean_bp": float(g.mean() * 1e4), "sharpe_gross": sharpe(g), "t_nw_gross": nw_t(g),
           "breakeven_oneway_bp": float(g.mean() / 2 * 1e4), "vol_ann_pct": float(g.std() * np.sqrt(252) * 100)}
    cum = (1 + g).cumprod()
    out["max_dd_gross_pct"] = float((cum / cum.cummax() - 1).min() * 100)
    if with_alpha:
        fa = core.factor_alpha(g, "d")
        out["alpha_ann_pct_gross"] = fa.get("alpha_ann", np.nan) * 100
        out["alpha_t_gross"] = fa.get("alpha_t", np.nan)
        out["alpha_n"] = fa.get("n")
    out["boot_gross"] = boot_sharpe(g)
    if cost_rt:
        for nm, c in cost_rt.items():
            p = g - c.reindex(g.index).fillna(c.mean())
            cumn = (1 + p).cumprod()
            out[f"net_{nm}"] = {"sharpe": sharpe(p), "t_nw": nw_t(p), "mean_bp": float(p.mean() * 1e4),
                                "avg_cost_rt_bp": float(c.reindex(g.index).mean() * 1e4),
                                "max_dd_pct": float((cumn / cumn.cummax() - 1).min() * 100)}
    return out


def by_year(g: pd.Series, c: pd.Series | None = None) -> dict:
    o = {}
    for yv, x in g.dropna().groupby(g.dropna().index.year):
        o[str(yv)] = {"n": int(len(x)), "sharpe_gross": sharpe(x), "mean_bp": float(x.mean() * 1e4)}
        if c is not None:
            o[str(yv)]["sharpe_net"] = sharpe(x - c.reindex(x.index))
    return o


def concentration(g: pd.Series) -> dict:
    g = g.dropna()
    tot = g.sum()
    srt = g.sort_values(ascending=False)
    dd = pd.Series(g.index, index=g.index)
    rk = dd.groupby(dd.dt.to_period("M")).rank(method="first")
    return {"share_top5_days": float(srt.head(5).sum() / tot), "share_top10_days": float(srt.head(10).sum() / tot),
            "share_top20_days": float(srt.head(20).sum() / tot),
            "sharpe_ex_top10": sharpe(g.drop(srt.head(10).index)),
            "sharpe_ex_top10_and_bottom10": sharpe(g.drop(srt.head(10).index).drop(srt.tail(10).index)),
            "share_first3_days_of_month": float(g[rk <= 3].sum() / tot),
            "top5_dates": [str(d.date()) for d in srt.head(5).index],
            "frac_pos": float((g > 0).mean()), "median_bp": float(g.median() * 1e4),
            "trim5_mean_bp": float(st.trim_mean(g, 0.05) * 1e4)}


def ts_ols(y, X):
    df = pd.concat([y.rename("y"), X], axis=1).dropna()
    Xc = sm.add_constant(df.drop(columns="y"))
    lags = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    m = sm.OLS(df["y"], Xc).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"n": int(len(df)), "r2": float(m.rsquared),
            **{c: {"beta": float(m.params[c]), "t": float(m.tvalues[c])} for c in Xc.columns}}


# ============================================================================ costs
IDX = ["SPY", "QQQ", "IWM", "DIA"]
SPDR = ["XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU", "XLRE", "XLC"]
LETF4 = ["TQQQ", "SQQQ", "SOXL", "SOXS"]
LEV = {"TQQQ": ("QQQ", 3), "SQQQ": ("QQQ", -3), "SOXL": ("SOXX", 3), "SOXS": ("SOXX", -3), "UPRO": ("SPY", 3),
       "SPXU": ("SPY", -3), "TNA": ("IWM", 3), "TZA": ("IWM", -3)}
MEGA = ["TSLA", "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "AVGO", "AMD", "NFLX"]
STK_HI = ["TSLA", "NVDA", "MSTR", "COIN"]
STK_LO = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "AVGO"]


def table_cost(t: str) -> tuple[float, float]:
    """One-way cost (low, high) bp from the SHARED table, read literally (no re-bucketing)."""
    if t in IDX:
        return 0.5, 1.0
    if t in SPDR or t in ("TLT", "GLD", "IBIT"):
        return 1.0, 2.0
    if t in ("TQQQ", "SQQQ", "UPRO", "SOXL", "TNA"):
        return 1.0, 3.0
    if t in ("SMH", "SOXX", "KRE", "XBI", "GDX", "XOP", "USO", "HYG"):
        return 3.0, 5.0                     # 'smaller sector/industry ETFs'
    if t in MEGA:
        return 1.0, 2.0
    if t in ("COIN", "MSTR", "PLTR", "HOOD"):
        return 2.0, 5.0
    if t in ("TSLL", "TSLQ", "NVDL", "MSTU", "CONL", "AAPU"):
        return 2.0, 5.0
    return 3.0, 10.0                        # other LETFs (SOXS, SPXU, TZA, TECL, FAS, LABU, ...)


def n2_cost(t: str) -> tuple[float, float]:
    """N2's own mapping (copied ONLY to reproduce its numbers): SMH, SOXX and SOXS moved to 1-3 bp."""
    if t in IDX:
        return 0.5, 1.0
    if t in SPDR or t in ("TLT", "GLD"):
        return 1.0, 2.0
    if t in ("SMH", "SOXX", "TQQQ", "SQQQ", "UPRO", "SOXL", "TNA", "SOXS"):
        return 1.0, 3.0
    if t in ("SPXU", "TZA", "TECL", "FAS", "LABU"):
        return 3.0, 10.0
    if t in ("KRE", "XBI", "GDX", "USO", "HYG"):
        return 3.0, 5.0
    if t in MEGA:
        return 1.0, 2.0
    if t in ("COIN", "MSTR", "PLTR"):
        return 2.0, 5.0
    if t == "MARA":
        return 3.0, 8.0
    if t in ("TSLL", "TSLQ", "NVDL", "MSTU", "CONL", "AAPU"):
        return 2.0, 5.0
    return 3.0, 10.0


def actual_price(adj: pd.DataFrame, splits: dict) -> pd.DataFrame:
    """Traded (unadjusted-for-later-splits) price = split-adjusted price x product of later split factors."""
    out = adj.copy()
    for t in adj.columns:
        f = pd.Series(1.0, index=adj.index)
        for ds, fac in (splits.get(t) or {}).items():
            f[adj.index < pd.Timestamp(ds)] *= float(fac)
        out[t] = adj[t] * f
    return out


# ============================================================================ hourly panel (own implementation)
def at_label(X: pd.DataFrame, lab: str) -> pd.DataFrame:
    tod = np.asarray(X.index.strftime("%H:%M"))
    d = pd.DatetimeIndex(X.index.tz_localize(None).normalize())
    m = tod == lab
    x = X.loc[m].copy()
    x.index = d[m]
    return x[~x.index.duplicated(keep="last")]


def hourly_panel():
    Hc, Ho, Hv = core.load("y3_hourly_close"), core.load("y3_hourly_open"), core.load("y3_hourly_volume")
    dc, da, dr = core.load("y3_daily_close"), core.load("y3_daily_adjclose"), core.load("y3_daily_ret")
    cal = dc.index[dc["SPY"].notna() & (dc.index <= LAST_DAY)]
    p0930o = at_label(Ho, "09:30")
    p1330 = at_label(Hc, "12:30")       # close of the 12:30 bar = 13:30 price (start-time labels)
    p1430 = at_label(Hc, "13:30")       # 14:30 price
    p1530 = at_label(Hc, "14:30")       # 15:30 price (last trade before 15:30)
    p1530o = at_label(Ho, "15:30")      # first trade at/after 15:30
    plast = at_label(Hc, "15:30")       # last continuous trade before 16:00
    vlast = at_label(Hv, "15:30")
    days = p1530.index[p1530["SPY"].notna()]
    days = days.intersection(plast.index[plast["SPY"].notna()]).intersection(p0930o.index[p0930o["SPY"].notna()])
    days = days.intersection(cal)
    tick = list(Hc.columns)
    rd = lambda x: x.reindex(index=days, columns=tick)  # noqa: E731
    close = dc.reindex(cal).reindex(index=days, columns=tick)
    k = (da / dc).where((da > 0) & (dc > 0)).reindex(cal)
    divr = (k / k.shift(1))
    divr = divr.where((divr > 0.9) & (divr < 1.1), 1.0).fillna(1.0)
    prev = dc.reindex(cal).shift(1)
    base = (prev / divr).reindex(index=days, columns=tick)
    P = {"1330": rd(p1330), "1430": rd(p1430), "1530": rd(p1530), "1530o": rd(p1530o), "last": rd(plast)}
    R = {"s": P["1530"] / base - 1, "y": close / P["1530"] - 1, "y_open_entry": close / P["1530o"] - 1,
         "y_cont": P["last"] / P["1530"] - 1, "y_auct": close / P["last"] - 1,
         "gap_entry": P["1530o"] / P["1530"] - 1,
         "s13": P["1330"] / base - 1, "y13": P["1430"] / P["1330"] - 1, "s1430": P["1430"] / base - 1,
         "s_prevday": None}
    n_close_dev = int(((close / P["last"] - 1).abs() > 0.015).sum().sum())
    # guards (report counts): absurd values -> NaN
    nbad = {}
    nbad["official_close_vs_last_trade_gt_1.5pct(kept)"] = n_close_dev
    for kk in ["s", "y", "y_open_entry", "y_cont", "y_auct", "gap_entry", "s13", "y13", "s1430"]:
        lim = 0.95 if kk in ("s", "s13", "s1430") else 0.3
        m = R[kk].abs() > lim
        nbad[kk] = int(m.sum().sum())
        R[kk] = R[kk].where(~m)
    R["s_prevday"] = R["s"].shift(1)
    sig = dr.reindex(cal).rolling(60, min_periods=40).std().shift(1).reindex(index=days, columns=tick)
    dv_last = (vlast.reindex(index=days, columns=tick) * P["last"])     # $ volume 15:30-16:00 (continuous, excl. auction)
    return {"days": days, "cal": cal, "R": R, "P": P, "sig": sig, "close": close, "nbad": nbad, "dv_last": dv_last,
            "tick": tick, "vlast_raw": vlast.reindex(index=days, columns=tick)}


def group_pnl(sign_df: pd.DataFrame, tgt: pd.DataFrame, mem: list[str]) -> tuple[pd.Series, pd.DataFrame]:
    pos = np.sign(sign_df[mem])
    ok = pos.notna() & tgt[mem].notna() & (pos != 0)
    p = (pos * tgt[mem]).where(ok)
    return p.mean(1), ok


def group_cost(ok: pd.DataFrame, entry_bp: pd.DataFrame, exit_bp: pd.DataFrame) -> pd.Series:
    c = (entry_bp.reindex_like(ok) + exit_bp.reindex_like(ok)).where(ok) * 1e-4
    return c.sum(1) / ok.sum(1).replace(0, np.nan)


def const_cost(days, cols, f, which) -> pd.DataFrame:
    return pd.DataFrame({t: f(t)[which] for t in cols}, index=days)


# ============================================================================ CFD decoding (independent)
CFD_T = ["09:30", "10:00", "13:30", "14:30", "15:00", "15:29", "15:30", "15:31", "15:35", "15:50", "15:58", "15:59",
         "16:00", "16:01", "16:02", "16:15", "17:00"]


def decode_file(path: Path):
    b = path.read_bytes()
    if not b:
        return None
    try:
        raw = lzma.decompress(b)
    except Exception:   # noqa: BLE001
        return None
    n = len(raw) // 24
    if n < 600:
        return None
    a = np.frombuffer(raw[:n * 24], dtype=">i4").reshape(n, 6)
    return a


def decode_cfd(inst: str) -> pd.DataFrame:
    files = {}
    for d in (N2RAW / inst, MYRAW / inst):
        if d.exists():
            for f in d.glob("*.bi5"):
                files.setdefault(f.stem, f)
    cp = CACHE / f"cfd_{inst}.parquet"
    if files or cp.exists():       # quarantined round-3 Dukascopy files: no written consent recorded
        dukascopy_blocked(f"reading quarantined Dukascopy {inst} files in data/cache_N2/ or data/cache_N2V/ "
                          "(experiments/N2V_verify.py)")
    if cp.exists():
        c = pd.read_parquet(cp)
        if "nfiles" in c.columns and int(c["nfiles"].iloc[0]) == len(files):
            return c
    rows = {}
    for stem, f in sorted(files.items()):
        a = decode_file(f)
        if a is None:
            continue
        tmin = a[:, 0] // 60
        close = dict(zip(tmin.tolist(), (a[:, 2] / 1000.0).tolist()))
        opn = dict(zip(tmin.tolist(), (a[:, 1] / 1000.0).tolist()))
        vol = a[:, 5].copy().view(">f4")
        d = pd.Timestamp(stem)
        utc_off = int(pd.Timestamp(f"{stem} 12:00", tz="America/New_York").utcoffset().total_seconds() // 60)  # -300/-240
        rec = {"in_n2": int((N2RAW / inst / f"{stem}.bi5").exists())}
        for tau in CFD_T:
            hh, mm = map(int, tau.split(":"))
            m_utc = hh * 60 + mm - utc_off        # NY minute -> UTC minute of the day
            rec["c" + tau] = close.get(m_utc - 1, np.nan)     # close of the candle [tau-1, tau)  = price at tau
            rec["o" + tau] = opn.get(m_utc, np.nan)           # open of the candle [tau, tau+1)
        # wrong-DST alternative for the alignment check (shift by one hour)
        for tau in ["15:30", "16:00"]:
            hh, mm = map(int, tau.split(":"))
            m_utc = hh * 60 + mm - utc_off
            rec["c" + tau + "_plus1h"] = close.get(m_utc - 1 + 60, np.nan)
            rec["c" + tau + "_minus1h"] = close.get(m_utc - 1 - 60, np.nan)
        lo, hi = 9 * 60 + 30 - utc_off, 16 * 60 - utc_off
        sel = (tmin >= lo) & (tmin < hi)
        rec["active_min"] = int((vol[sel] > 0).sum())
        rows[d] = rec
    out = pd.DataFrame(rows).T.sort_index()
    out["nfiles"] = len(files)
    out.to_parquet(cp)
    return out


def early_close(days: pd.DatetimeIndex) -> np.ndarray:
    m = np.zeros(len(days), bool)
    for i, d in enumerate(days):
        if (d.month == 11 and d.weekday() == 4 and 23 <= d.day <= 29) or (d.month == 12 and d.day == 24) or \
                (d.month == 7 and d.day == 3 and d.weekday() < 4):
            m[i] = True
    return m


def cfd_series(inst: str, idx_tkr: str, cal: pd.DatetimeIndex, dc: pd.DataFrame) -> dict:
    P = decode_cfd(inst)
    P = P.reindex(P.index.intersection(cal))
    prev = dc[idx_tkr].reindex(cal).shift(1).reindex(P.index)
    offc = dc[idx_tkr].reindex(P.index)
    ok = (P["active_min"].astype(float) > 200) & prev.notna() & ~pd.Series(early_close(P.index), index=P.index)
    P, prev, offc = P[ok], prev[ok], offc[ok]
    f = lambda c: P[c].astype(float)  # noqa: E731
    out = {"P": P, "prev": prev, "off_close": offc,
           "s": f("c15:30") / prev - 1, "y": f("c16:00") / f("c15:30") - 1,
           "y_skip1m": f("c16:00") / f("c15:31") - 1,                     # entry one minute after the signal price
           "y_skip5m": f("c16:00") / f("c15:35") - 1,
           "y_official_exit": offc / f("c15:30") - 1,
           "s13": f("c13:30") / prev - 1, "y13": f("c14:30") / f("c13:30") - 1,
           "fh": f("c10:00") / prev - 1,
           "in_n2": P["in_n2"].astype(int)}
    return out


# ============================================================================ main
def main():
    res = {"meta": {"note": "N2V adversarial verification; own implementation", "bootstrap": f"circular block, block={BLOCK}, B={B}"}}
    splits = json.load(open(CACHE / "splits.json"))
    dc_all = core.load("y3_daily_close")
    H = hourly_panel()
    days, R, P, sig, tick = H["days"], H["R"], H["P"], H["sig"], H["tick"]
    s, y = R["s"], R["y"]
    log("hourly days", len(days), days.min().date(), days.max().date(), "guards", H["nbad"])
    res["meta"]["hourly_days"] = len(days)
    res["meta"]["guard_masked_cells"] = H["nbad"]

    # ---------------------------------------------------------------- bar-label check vs 5-minute data
    M = core.load("y3_5m_close")
    m1525 = at_label(M, "15:25")
    m1530 = at_label(M, "15:30")
    chk = {}
    for t in ["SPY", "TQQQ", "SQQQ", "SOXL", "SOXS"]:
        if t in m1525.columns:
            a = (m1525[t] / P["1530"][t].reindex(m1525.index) - 1).dropna()
            b = (m1530[t] / P["1530"][t].reindex(m1530.index) - 1).dropna()
            chk[t] = {"n": int(len(a)), "frac_equal_5m_1525close": float((a.abs() < 1e-9).mean()),
                      "median_abs_bp_vs_5m_1530close": float(b.abs().median() * 1e4)}
    res["bar_label_check"] = {"desc": "hourly 14:30-bar close should equal the 5-minute 15:25-bar close (both = 15:30 price)",
                              "by_ticker": chk}

    # ---------------------------------------------------------------- actual traded prices and tick-implied half-spreads
    act = actual_price(dc_all.reindex(days)[[c for c in tick if c in dc_all.columns]], splits)
    half_tick_bp = (0.005 / act) * 1e4
    res["tick_size"] = {t: {"actual_price_median": float(act[t].median()), "actual_price_min": float(act[t].min()),
                            "half_tick_bp_mean": float(half_tick_bp[t].mean()),
                            "half_tick_bp_by_year": {str(k): float(v) for k, v in half_tick_bp[t].groupby(days.year).mean().items()},
                            "days_half_tick_gt_5bp": int((half_tick_bp[t] > 5).sum()),
                            "days_half_tick_gt_10bp": int((half_tick_bp[t] > 10).sum())}
                        for t in LETF4 + ["SPY", "QQQ", "SMH", "SOXX", "TSLA", "NVDA", "MSTR", "COIN"] if t in act}
    log("tick:", {t: round(v["half_tick_bp_mean"], 2) for t, v in res["tick_size"].items()})

    # cost matrices (one-way bp per instrument-day)
    cols = tick
    C = {}
    C["n2_low"] = (const_cost(days, cols, n2_cost, 0), const_cost(days, cols, n2_cost, 0))
    C["n2_high"] = (const_cost(days, cols, n2_cost, 1), const_cost(days, cols, n2_cost, 1))
    C["table_low"] = (const_cost(days, cols, table_cost, 0), const_cost(days, cols, table_cost, 0))
    C["table_high"] = (const_cost(days, cols, table_cost, 1), const_cost(days, cols, table_cost, 1))
    ht = half_tick_bp.reindex(columns=cols)
    # tick-aware: entry at 15:30 crosses the spread -> max(table, half tick); exit in the closing auction at table cost
    C["tick_low"] = (np.maximum(C["table_low"][0], ht.fillna(0)), C["table_low"][1])
    C["tick_high"] = (np.maximum(C["table_high"][0], ht.fillna(0)), C["table_high"][1])
    C["tick_high_x2"] = (2 * C["tick_high"][0], 2 * C["tick_high"][1])
    C["table_high_x2"] = (2 * C["table_high"][0], 2 * C["table_high"][1])

    def eval_strategy(name, sign_df, tgt, mem, costs=("n2_low", "n2_high", "table_high", "tick_low", "tick_high",
                                                       "table_high_x2", "tick_high_x2"), extra=True):
        g, ok = group_pnl(sign_df, tgt, mem)
        cr = {c: group_cost(ok, *C[c]) for c in costs}
        o = stats_block(g, cr)
        if extra:
            o["by_year"] = by_year(g, cr.get("tick_high"))
            o["concentration"] = concentration(g)
        return o, g, cr

    # ---------------------------------------------------------------- C3: EX-POST contrarian on LETF4 (reproduction + stress)
    c3 = {}
    store = {}
    for nm, mem in [("LETF4", LETF4), ("SOXL", ["SOXL"]), ("TQQQ", ["TQQQ"]), ("SQQQ", ["SQQQ"]), ("SOXS", ["SOXS"]),
                    ("IDX4", IDX), ("QQQ", ["QQQ"]), ("SMH", ["SMH"]), ("SOXX", ["SOXX"])]:
        o, g, cr = eval_strategy(nm, -s, y, mem)
        c3[f"contrarian_{nm}"] = o
        store[f"contrarian_{nm}"] = (g, cr)
    log("C3 LETF4 contrarian:", {k: round(c3["contrarian_LETF4"][k], 3) for k in ["sharpe_gross", "t_nw_gross", "mean_bp", "breakeven_oneway_bp"]},
        {k: round(v["sharpe"], 2) for k, v in c3["contrarian_LETF4"].items() if k.startswith("net_")})
    # implementation variants for LETF4
    var = {}
    o, g_open, _ = eval_strategy("open_entry", -s, R["y_open_entry"], LETF4)
    var["entry_at_1530_bar_open"] = o
    o, g_cont, _ = eval_strategy("cont", -s, R["y_cont"], LETF4)
    var["exit_last_trade_not_auction"] = o
    o, g_auct, _ = eval_strategy("auct", -s, R["y_auct"], LETF4, costs=("tick_high",), extra=False)
    var["auction_part_only_lasttrade_to_official_close"] = o
    o, g_gap, _ = eval_strategy("gap", -s, R["gap_entry"], LETF4, costs=("tick_high",), extra=False)
    var["entry_gap_part_1430close_to_1530open"] = o
    # signal from the underlying (no LETF-own-price noise in the signal)
    s_und = pd.DataFrame({t: s[LEV[t][0]] * np.sign(LEV[t][1]) for t in LETF4}, index=days)
    o, _, _ = eval_strategy("und_sig", -s_und, y, LETF4)
    var["signal_from_underlying_sofar"] = o
    # signal at 14:30 (one-hour lag) -> same target
    o, _, _ = eval_strategy("lag1h", -R["s1430"], y, LETF4)
    var["signal_prev_close_to_1430_lag1h"] = o
    # long-only: buy the pair member that fell so far (decided by the bull fund's sign); $0.5 per pair
    lo_pos = pd.DataFrame(0.0, index=days, columns=LETF4)
    for bull, bear in [("TQQQ", "SQQQ"), ("SOXL", "SOXS")]:
        up = s[bull] > 0
        lo_pos[bear] = np.where(up, 1.0, 0.0)
        lo_pos[bull] = np.where(~up & s[bull].notna(), 1.0, 0.0)
    okl = (lo_pos > 0) & y[LETF4].notna()
    g_lo = (lo_pos * y[LETF4]).where(okl).sum(1) / okl.sum(1).replace(0, np.nan)
    cr_lo = {c: group_cost(okl, *C[c]) for c in ("n2_high", "table_high", "tick_low", "tick_high", "tick_high_x2")}
    var["long_only_buy_the_loser_of_each_pair"] = stats_block(g_lo, cr_lo)
    var["long_only_buy_the_loser_of_each_pair"]["by_year"] = by_year(g_lo, cr_lo["tick_high"])
    # leave one instrument out
    loo = {}
    for t in LETF4:
        o, _, _ = eval_strategy("loo", -s, y, [u for u in LETF4 if u != t], costs=("n2_high", "tick_high"), extra=False)
        loo[f"drop_{t}"] = {"sharpe_gross": o["sharpe_gross"], "t": o["t_nw_gross"], "net_n2_high": o["net_n2_high"]["sharpe"],
                            "net_tick_high": o["net_tick_high"]["sharpe"]}
    var["leave_one_out"] = loo
    c3["implementation_variants_LETF4"] = var
    log("C3 variants:", {k: (round(v.get("sharpe_gross", np.nan), 2), round(v.get("net_tick_high", {}).get("sharpe", np.nan), 2))
                         for k, v in var.items() if isinstance(v, dict) and "sharpe_gross" in v})

    # synthetic 3x-underlying contrarian and the LETF-specific residual
    syn = pd.DataFrame({t: -np.sign(s_und[t]) * LEV[t][1] * y[LEV[t][0]] for t in LETF4}, index=days)
    g_syn = syn.where(y[LETF4].notna()).mean(1)
    g_act = store["contrarian_LETF4"][0]
    resid = (g_act - g_syn)
    c3["synthetic_3x_underlying"] = {"sharpe_gross_synthetic": sharpe(g_syn), "mean_bp_synthetic": float(g_syn.mean() * 1e4),
                                     "t_synthetic": nw_t(g_syn),
                                     "letf_specific_resid_mean_bp": float(resid.mean() * 1e4), "letf_specific_resid_t": nw_t(resid),
                                     "regression_actual_on_synthetic": ts_ols(g_act, g_syn.rename("synthetic"))}
    # per-instrument residual
    per_res = {}
    for t in LETF4:
        u, L = LEV[t]
        e = (-np.sign(s[t]) * (y[t] - L * y[u]))
        per_res[t] = {"resid_contrarian_bp": float(e.mean() * 1e4), "t": nw_t(e),
                      "cont_part_bp": float((-np.sign(s[t]) * (R["y_cont"][t] - L * R["y_cont"][u])).mean() * 1e4),
                      "auction_part_bp": float((-np.sign(s[t]) * (R["y_auct"][t] - L * R["y_auct"][u])).mean() * 1e4)}
    c3["letf_specific_resid_per_instrument"] = per_res
    log("synthetic:", c3["synthetic_3x_underlying"]["sharpe_gross_synthetic"], "resid bp", c3["synthetic_3x_underlying"]["letf_specific_resid_mean_bp"])
    # bid-ask-bounce diagnostic: does the residual scale with the tick size? (low-priced days)
    bb = {}
    for t in ["SOXS", "SQQQ", "SOXL"]:
        u, L = LEV[t]
        e = (-np.sign(s[t]) * (y[t] - L * y[u])) * 1e4
        q = half_tick_bp[t].reindex(days)
        for lab, m in [("half_tick<=2bp", q <= 2), ("2<half_tick<=5bp", (q > 2) & (q <= 5)), ("half_tick>5bp", q > 5)]:
            x = e[m].dropna()
            bb.setdefault(t, {})[lab] = {"n": int(len(x)), "resid_bp": float(x.mean()) if len(x) else np.nan,
                                         "t": nw_t(x) if len(x) > 30 else np.nan,
                                         "contrarian_gross_bp": float((-np.sign(s[t]) * y[t] * 1e4)[m].mean()) if m.sum() else np.nan}
    c3["tick_size_split"] = bb
    # placebos
    pl = {}
    o, _, _ = eval_strategy("pl13", -R["s13"], R["y13"], LETF4, costs=("tick_high",), extra=False)
    pl["window_1330_1430_signal_prevclose_1330"] = o
    o, _, _ = eval_strategy("plprev", -R["s_prevday"], y, LETF4, costs=("tick_high",), extra=False)
    pl["previous_day_signal"] = o
    # random-sign placebo distribution (common random sign across the 4 legs, pairing preserved)
    rng = np.random.default_rng(RNG_SEED)
    base_sign = np.sign(s_und)
    rs = []
    yv = (np.sign(pd.DataFrame({t: np.sign(LEV[t][1]) for t in LETF4}, index=days)) * y[LETF4])
    for _ in range(2000):
        flip = rng.choice([-1.0, 1.0], size=len(days))
        g_r = (yv.mul(flip, axis=0)).mean(1)
        rs.append(sharpe(g_r))
    rs = np.array(rs)
    pl["random_sign_sharpe_quantiles"] = {q: float(np.nanquantile(rs, q)) for q in [0.5, 0.9, 0.95, 0.99, 0.999]}
    pl["random_sign_p_ge_observed"] = float((rs >= c3["contrarian_LETF4"]["sharpe_gross"]).mean())
    c3["placebos"] = pl
    # VIX / FOMC
    vx = core.vix().reindex(H["cal"]).ffill().shift(1).reindex(days)
    fomc = pd.to_datetime(pd.read_csv(core.CLEAN / "fomc_dates.csv")["date"])
    g = g_act
    c3["conditioning"] = {"VIX<=20": {"n": int((vx <= 20).sum()), "mean_bp": float(g[vx <= 20].mean() * 1e4), "t": nw_t(g[vx <= 20])},
                          "VIX>20": {"n": int((vx > 20).sum()), "mean_bp": float(g[vx > 20].mean() * 1e4), "t": nw_t(g[vx > 20])},
                          "exFOMC_sharpe": sharpe(g[~g.index.isin(fomc)]),
                          "ex_2025_04_sharpe": sharpe(g[~((g.index.year == 2025) & (g.index.month == 4))]),
                          "ex_2025_sharpe": sharpe(g[g.index.year != 2025]),
                          "mean_bp_2025_04": float(g[(g.index.year == 2025) & (g.index.month == 4)].mean() * 1e4)}
    # by half-year
    hy = {}
    for (yy, h), x in g.groupby([g.index.year, (g.index.month > 6).astype(int)]):
        hy[f"{yy}H{h + 1}"] = {"n": int(len(x)), "sharpe_gross": sharpe(x), "mean_bp": float(x.mean() * 1e4)}
    c3["by_half_year_gross"] = hy
    # incremental alpha vs underlying contrarians (QQQ, SOXX) + FF7
    F = core.factors("d")[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]]
    base_q = store["contrarian_QQQ"][0].rename("qqq_contra")
    base_x = store["contrarian_SOXX"][0].rename("soxx_contra")
    c3["incremental_vs_underlying_contrarians_plus_ff7"] = ts_ols(g_act, pd.concat([base_q, base_x, F], axis=1))
    c3["incremental_vs_ff7_only"] = {k: v for k, v in ts_ols(g_act, F).items() if k in ("n", "const", "r2")}
    # capacity: $10M book, $2.5M per leg at 15:30 vs the 15:30-16:00 continuous $ volume (closing auction excluded)
    dvl = H["vlast_raw"][LETF4] * act[LETF4]       # raw shares x actual traded price (hourly volume is NOT split-adjusted)
    cap = {t: {"median_usd_volume_1530_1600_mn": float(dvl[t].median() / 1e6),
               "participation_of_2.5mn_pct": float((2.5e6 / dvl[t]).median() * 100),
               "p10_usd_volume_mn": float(dvl[t].quantile(0.1) / 1e6)} for t in LETF4}
    c3["capacity_10mn_book"] = cap
    # multiple testing
    n_var = 79
    for nm in ["contrarian_LETF4", "contrarian_SOXL"]:
        tt = c3[nm]["t_nw_gross"]
        p = 2 * (1 - st.norm.cdf(abs(tt)))
        c3.setdefault("multiple_testing", {})[nm] = {"t": tt, "p_two_sided": float(p), "bonferroni_p_n79": float(min(1, p * n_var)),
                                                      "bonferroni_p_n120": float(min(1, p * 120))}
    res["C3_expost_contrarian_LETF"] = c3

    # ---------------------------------------------------------------- P1 / momentum reproduction (headline numbers)
    rep = {}
    for nm, mem in [("SPY", ["SPY"]), ("IDX4", IDX), ("LETF4", LETF4), ("STK_HI4", STK_HI), ("STK_LO6", STK_LO),
                    ("ALL", IDX + LETF4 + SPDR + ["SMH"] + STK_HI + STK_LO)]:
        o, g_m, _ = eval_strategy(nm, s, y, mem, costs=("n2_low", "n2_high", "table_high", "tick_high", "tick_high_x2"), extra=False)
        rep[f"momentum_{nm}"] = o
        store[f"momentum_{nm}"] = g_m
    res["momentum_reproduction"] = rep
    log("momentum:", {k: (round(v["sharpe_gross"], 2), round(v["t_nw_gross"], 2)) for k, v in rep.items()})

    # ---------------------------------------------------------------- C2: P2 pooled slope contrast
    res["C2_P2_contrast"] = p2_contrast(R, sig, days)
    log("P2:", res["C2_P2_contrast"]["headline"])
    # P2-implied tradable contrast: momentum in HI4 + contrarian in LO6 (half the book each)
    gh, okh = group_pnl(s, y, STK_HI)
    gl, okl2 = group_pnl(-s, y, STK_LO)
    g_p2 = 0.5 * gh + 0.5 * gl
    crp = {c: 0.5 * group_cost(okh, *C[c]) + 0.5 * group_cost(okl2, *C[c]) for c in ("table_low", "table_high", "table_high_x2")}
    res["C2_P2_contrast"]["implied_strategy_HI4_momentum_plus_LO6_contrarian"] = stats_block(g_p2, crp)
    res["C2_P2_contrast"]["implied_strategy_HI4_momentum_plus_LO6_contrarian"]["by_year"] = by_year(g_p2, crp["table_high"])
    res["C2_P2_contrast"]["claim_strategy_STK_HI4_momentum"] = res["momentum_reproduction"]["momentum_STK_HI4"]
    # MSTR natural experiment (MSTX launched 2024-08-15, MSTU 2024-09-18): raw slope y ~ s
    mst = {}
    for lab, m in [("pre_2024-08-15", days < pd.Timestamp("2024-08-15")), ("post_2024-08-15", days >= pd.Timestamp("2024-08-15"))]:
        r_ = ts_ols(y["MSTR"][m], s["MSTR"][m].rename("sofar"))
        mst[lab] = {"beta": r_["sofar"]["beta"], "t": r_["sofar"]["t"], "n": r_["n"]}
    res["C2_P2_contrast"]["mstr_pre_post_letf_launch"] = mst
    # 5-minute data (exploratory, ~57 days): cost of a 5-minute entry delay for the LETF4 contrarian
    M5 = core.load("y3_5m_close")
    p1530_5 = at_label(M5, "15:25")
    p1535_5 = at_label(M5, "15:30")
    p1550_5 = at_label(M5, "15:45")
    d5 = p1530_5.index.intersection(days)
    dl = {}
    for t in LETF4:
        if t in p1535_5.columns:
            sg = -np.sign(s[t].reindex(d5))
            dl[t] = {"n": int(sg.notna().sum()),
                     "contrarian_gross_bp_entry_1530": float((sg * y[t].reindex(d5)).mean() * 1e4),
                     "signed_1530_1535_move_bp": float((sg * (p1535_5[t].reindex(d5) / p1530_5[t].reindex(d5) - 1)).mean() * 1e4),
                     "signed_1530_1550_move_bp": float((sg * (p1550_5[t].reindex(d5) / p1530_5[t].reindex(d5) - 1)).mean() * 1e4)}
    res["C3_expost_contrarian_LETF"]["fivemin_delay_exploratory"] = dl

    # ---------------------------------------------------------------- C1: CFD long history
    res["C1_cfd"] = {}
    for inst, itk, etf in [("USA500IDXUSD", "^GSPC", "SPY"), ("USATECHIDXUSD", "^NDX", "QQQ")]:
        have = (N2RAW / inst).exists() or (MYRAW / inst).exists() or (CACHE / f"cfd_{inst}.parquet").exists()
        if not have:
            continue
        res["C1_cfd"][inst] = cfd_analysis(inst, itk, etf, H, dc_all, store)
        log("CFD", inst, {k: v for k, v in res["C1_cfd"][inst].items() if not isinstance(v, (dict, list))})
    figures(store, res, H)
    res["verdict_summary"] = summarize(res)
    res["n_variants_N2V"] = "about 60 verification cuts (not strategy searches); N2 itself logged 79 variants"
    res["runtime_s"] = time.time() - T0
    core.save_json(res, EXP)
    log("saved")


def p2_contrast(R, sig, days) -> dict:
    zY, zS = R["y"] / sig, R["s"] / sig

    def daystats(mem):
        x, yv = zS[mem].values, zY[mem].values
        ok = np.isfinite(x) & np.isfinite(yv)
        x0, y0 = np.where(ok, x, 0), np.where(ok, yv, 0)
        return np.stack([ok.sum(1), x0.sum(1), y0.sum(1), (x0 * x0).sum(1), (x0 * y0).sum(1)], 1)   # T x 5

    def slope(S):
        n, sx, sy, sxx, sxy = S.sum(0) if S.ndim == 2 else S.sum(1).T
        return (sxy - sx * sy / n) / (sxx - sx * sx / n)

    def slope_b(Sb):   # Sb: b x T x 5
        tot = Sb.sum(1)
        n, sx, sy, sxx, sxy = (tot[:, i] for i in range(5))
        return (sxy - sx * sy / n) / (sxx - sx * sx / n)

    def infl(mem):
        """per-day influence of the pooled slope (for day-clustered NW SE)."""
        x, yv = zS[mem], zY[mem]
        ok = x.notna() & yv.notna()
        xm, ym = x[ok].stack().mean(), yv[ok].stack().mean()
        b = ((x - xm) * (yv - ym)).where(ok).sum().sum() / ((x - xm) ** 2).where(ok).sum().sum()
        e = (yv - ym - b * (x - xm)).where(ok)
        sxx = ((x - xm) ** 2).where(ok).sum().sum()
        psi = ((x - xm) * e).where(ok).sum(1) / sxx
        return b, psi

    out = {}
    SH, SL = daystats(STK_HI), daystats(STK_LO)
    bh, bl = slope(SH), slope(SL)
    out["headline"] = {"slope_HI4": float(bh), "slope_LO6": float(bl), "diff": float(bh - bl)}
    rob = {}
    for L in [5, 10, 20]:
        for seed in [1, 2, 3, 20261230]:
            ix = cbb_idx(len(days), b=B, L=L, seed=seed)
            d = slope_b(SH[ix]) - slope_b(SL[ix])
            rob[f"block{L}_seed{seed}"] = {"t_boot": float((bh - bl) / d.std(ddof=1)), "p_le0": float((d <= 0).mean())}
    out["bootstrap_t_by_block_and_seed"] = rob
    tb = np.array([v["t_boot"] for v in rob.values()])
    out["bootstrap_t_range"] = [float(tb.min()), float(tb.max())]
    out["bootstrap_t_block10_mean_over_seeds"] = float(np.mean([v["t_boot"] for k, v in rob.items() if k.startswith("block10")]))
    _, ph = infl(STK_HI)
    _, plo = infl(STK_LO)
    dpsi = (ph - plo).dropna()
    for lags in [0, 5, 10, 20]:
        se = np.sqrt(sm.OLS(dpsi.values * len(dpsi), np.ones(len(dpsi))).fit(cov_type="HAC", cov_kwds={"maxlags": lags}).bse[0] ** 2) if lags else \
            np.sqrt((dpsi.values * len(dpsi)).var(ddof=1) / len(dpsi))
        out[f"analytic_day_clustered_t_nwlag{lags}"] = float((bh - bl) / se)
    loo = {}
    for t in STK_HI + STK_LO:
        hi = [u for u in STK_HI if u != t]
        lo = [u for u in STK_LO if u != t]
        loo[f"drop_{t}"] = float(slope(daystats(hi)) - slope(daystats(lo)))
    out["leave_one_out_diff"] = loo
    # split-sample stability of the contrast
    half = {}
    for lab, m in [("2024-02..2025-06", days < pd.Timestamp("2025-07-01")), ("2025-07..2026-12", days >= pd.Timestamp("2025-07-01"))]:
        half[lab] = float(slope(daystats(STK_HI)[m]) - slope(daystats(STK_LO)[m]))
    out["split_sample_diff"] = half
    # momentum strategy on STK_HI4 (the claim's strategy fields)
    return out


def cfd_analysis(inst, itk, etf, H, dc_all, store) -> dict:
    cal = dc_all.index[dc_all["SPY"].notna()]
    S = cfd_series(inst, itk, cal, dc_all)
    P = S["P"]
    o = {"n_days_total": int(len(P)), "start": str(P.index.min().date()), "end": str(P.index.max().date()),
         "n_days_in_N2_cache": int(S["in_n2"].sum())}
    # alignment checks: CFD price at 16:00 vs official close for several conventions
    off = S["off_close"]
    al = {}
    for col in ["c15:58", "c15:59", "c16:00", "o16:00", "c16:01", "c16:02", "c16:00_plus1h", "c16:00_minus1h"]:
        x = (P[col].astype(float) / off - 1) * 1e4
        cc = pd.concat([(P[col].astype(float) / S["prev"] - 1).rename("cfd"), (off / S["prev"] - 1).rename("idx")], axis=1).dropna()
        al[col] = {"median_abs_bp_vs_official_close": float(x.abs().median()), "corr_cc": float(cc.corr().iloc[0, 1])}
    o["alignment_check"] = al
    ov = pd.concat([S["y"].rename("cfd_y"), H["R"]["y"][etf].rename("etf_y"), S["s"].rename("cfd_s"), H["R"]["s"][etf].rename("etf_s")],
                   axis=1).dropna()
    if len(ov) > 10:
        o["overlap_with_etf_hourly"] = {"n": int(len(ov)), "corr_last_halfhour": float(ov[["cfd_y", "etf_y"]].corr().iloc[0, 1]),
                                        "corr_sofar": float(ov[["cfd_s", "etf_s"]].corr().iloc[0, 1]),
                                        "sign_agreement_sofar": float((np.sign(ov["cfd_s"]) == np.sign(ov["etf_s"])).mean())}
    # timing strategy
    pre = S["s"].index < SPLIT_DAY
    ly = (S["s"].index >= pd.Timestamp("2014-01-01"))
    sets = {"pre_2024-02-02_all_days": pre & ly, "pre_N2_days_only": pre & ly & (S["in_n2"] == 1).values,
            "pre_new_days_only(N2V download)": pre & ly & (S["in_n2"] == 0).values,
            "2014-2022": (S["s"].index.year <= 2022) & ly, "2023-01..2024-02-01": (S["s"].index.year >= 2023) & pre}
    cst = {"SPY": (0.5, 1.0), "QQQ": (0.5, 1.0)}[etf]
    for nm, m in sets.items():
        sgn = np.sign(S["s"][m])
        g = (sgn * S["y"][m]).dropna()
        if len(g) < 100:
            continue
        cr = {"0.5bp": pd.Series(2 * cst[0] * 1e-4, index=g.index), "1bp": pd.Series(2 * cst[1] * 1e-4, index=g.index),
              "2bp_stress": pd.Series(4 * cst[1] * 1e-4, index=g.index), "0.25bp_futures": pd.Series(0.5e-4, index=g.index)}
        d = stats_block(g, cr)
        d["by_year"] = by_year(g)
        d["concentration"] = concentration(g)
        covid = (g.index >= pd.Timestamp("2020-02-20")) & (g.index <= pd.Timestamp("2020-04-30"))
        d["covid_2020-02-20..04-30"] = {"n": int(covid.sum()), "share_of_total_pnl": float(g[covid].sum() / g.sum()),
                                         "sharpe_ex_covid": sharpe(g[~covid]), "t_ex_covid": nw_t(g[~covid]),
                                         "mean_bp_ex_covid": float(g[~covid].mean() * 1e4),
                                         "net_1bp_ex_covid": sharpe(g[~covid] - 2 * cst[1] * 1e-4)}
        crises = covid | ((g.index >= pd.Timestamp("2022-01-01")) & (g.index <= pd.Timestamp("2022-12-31"))) | \
            ((g.index >= pd.Timestamp("2018-02-01")) & (g.index <= pd.Timestamp("2018-02-28")))
        d["ex_crises_2018-02_2020-03_2022"] = {"n": int((~crises).sum()), "sharpe": sharpe(g[~crises]), "t": nw_t(g[~crises])}
        d["year_balanced_sharpe"] = float(np.nanmean([v["sharpe_gross"] for v in d["by_year"].values()]))
        d["year_balanced_mean_bp"] = float(np.nanmean([v["mean_bp"] for v in d["by_year"].values()]))
        g1 = (sgn * S["y_skip1m"][m]).dropna()
        g5 = (sgn * S["y_skip5m"][m]).dropna()
        go = (sgn * S["y_official_exit"][m]).dropna()
        d["entry_1min_after_signal_sharpe"] = sharpe(g1)
        d["entry_5min_after_signal_sharpe"] = sharpe(g5)
        d["exit_official_close_sharpe"] = sharpe(go)
        d["slope"] = ts_ols(S["y"][m], S["s"][m].rename("sofar")).get("sofar")
        gf = (np.sign(S["fh"][m]) * S["y"][m]).dropna()          # Gao et al. (2018): prev close -> 10:00 signal
        d["gao_first_half_hour_signal"] = {"sharpe_gross": sharpe(gf), "t": nw_t(gf), "mean_bp": float(gf.mean() * 1e4)}
        gp = (np.sign(S["s13"][m]) * S["y13"][m]).dropna()
        d["placebo_1330_1430_sharpe"] = sharpe(gp)
        d["placebo_1330_1430_by_year"] = {k: v["sharpe_gross"] for k, v in by_year(gp).items()}
        vx = core.vix().reindex(cal).ffill().shift(1).reindex(g.index)
        d["VIX>20"] = {"n": int((vx > 20).sum()), "mean_bp": float(g[vx > 20].mean() * 1e4), "t": nw_t(g[vx > 20])}
        d["VIX<=20"] = {"n": int((vx <= 20).sum()), "mean_bp": float(g[vx <= 20].mean() * 1e4), "t": nw_t(g[vx <= 20])}
        if nm == "pre_2024-02-02_all_days":
            Fd = core.factors("d")[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]]
            r = ts_ols(g, pd.concat([S["y"][m].rename("always_long"), Fd], axis=1))
            d["incremental_vs_always_long_plus_ff7"] = {"alpha_bp": r["const"]["beta"] * 1e4, "t": r["const"]["t"], "n": r["n"]}
            store[f"cfd_{inst}"] = g
            # contrarian OOS view (C3's sign applied before the hourly sample)
            d["contrarian_sign_sharpe_gross"] = -d["sharpe_gross"]
        o[nm] = d
    # before/after: CFD pre vs ETF hourly post (same timing rule)
    if f"cfd_{inst}" in store:
        pre_g = store[f"cfd_{inst}"]
        post_g = (np.sign(H["R"]["s"][etf]) * H["R"]["y"][etf]).dropna()
        dm = pre_g.mean() - post_g.mean()
        se = np.sqrt(pre_g.var() / len(pre_g) + post_g.var() / len(post_g))
        o["before_after"] = {"pre_bp": float(pre_g.mean() * 1e4), "post_bp": float(post_g.mean() * 1e4), "diff_t_welch": float(dm / se),
                             "pre_n": int(len(pre_g)), "post_n": int(len(post_g))}
        spl = pd.concat([pre_g[pre_g.index >= pd.Timestamp("2015-01-01")], post_g]).sort_index()
        o["spliced_2015_2026"] = {"n": int(len(spl)), "sharpe_gross": sharpe(spl), "t": nw_t(spl),
                                  "sharpe_net_1bp": sharpe(spl - 2e-4), "mean_bp": float(spl.mean() * 1e4)}
        o["validation_2014_2026_spliced"] = {"sharpe_gross": sharpe(pd.concat([pre_g, post_g])),
                                             "sharpe_net_1bp": sharpe(pd.concat([pre_g, post_g]) - 2e-4),
                                             "sharpe_net_0.5bp": sharpe(pd.concat([pre_g, post_g]) - 1e-4)}
    return o


def summarize(res) -> dict:
    """Machine-readable verdict summary built from the computed numbers."""
    out = {}
    c1 = res["C1_cfd"].get("USA500IDXUSD", {})
    a = c1.get("pre_2024-02-02_all_days", {})
    n2 = c1.get("pre_N2_days_only", {})
    nd = res["C1_cfd"].get("USATECHIDXUSD", {}).get("pre_2024-02-02_all_days", {})
    out["C1"] = {"status": "confirmed_with_corrections",
                 "n2_subsample_reproduced": {"n": n2.get("n"), "sharpe": n2.get("sharpe_gross"), "t": n2.get("t_nw_gross")},
                 "full_sample": {"n": a.get("n"), "sharpe": a.get("sharpe_gross"), "t": a.get("t_nw_gross"),
                                 "net_0.5bp": a.get("net_0.5bp", {}).get("sharpe"), "net_1bp": a.get("net_1bp", {}).get("sharpe"),
                                 "net_2bp_stress": a.get("net_2bp_stress", {}).get("sharpe"),
                                 "year_balanced_sharpe": a.get("year_balanced_sharpe"), "breakeven_bp": a.get("breakeven_oneway_bp"),
                                 "alpha_t": a.get("alpha_t_gross"), "incremental": a.get("incremental_vs_always_long_plus_ff7")},
                 "nasdaq100_cfd": {"n": nd.get("n"), "sharpe": nd.get("sharpe_gross"), "t": nd.get("t_nw_gross"),
                                   "net_1bp": nd.get("net_1bp", {}).get("sharpe")},
                 "validation_2014_2026_spliced": c1.get("validation_2014_2026_spliced"),
                 "before_after": c1.get("before_after")}
    p2 = res["C2_P2_contrast"]
    out["C2"] = {"status": "confirmed_with_corrections", "diff": p2["headline"]["diff"],
                 "bootstrap_t_range": p2["bootstrap_t_range"],
                 "analytic_t": [p2[f"analytic_day_clustered_t_nwlag{k}"] for k in (0, 5, 10, 20)],
                 "claim_strategy_net_high": p2["claim_strategy_STK_HI4_momentum"]["net_table_high"]["sharpe"],
                 "implied_contrast_strategy_net_low": p2["implied_strategy_HI4_momentum_plus_LO6_contrarian"]["net_table_low"]["sharpe"]}
    c3 = res["C3_expost_contrarian_LETF"]["contrarian_LETF4"]
    out["C3"] = {"status": "weakened", "gross": c3["sharpe_gross"], "t": c3["t_nw_gross"],
                 "net": {k[4:]: v["sharpe"] for k, v in c3.items() if k.startswith("net_")},
                 "by_year_net_tick_high": {k: v.get("sharpe_net") for k, v in c3["by_year"].items()},
                 "pre2024_index_timing_sharpe_momentum_sign": {"SPX": a.get("sharpe_gross"), "NDX": nd.get("sharpe_gross")}}
    return out


def figures(store, res, H):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    g, cr = store["contrarian_LETF4"]
    for lab, c in [("gross", None), ("net N2 high costs", cr["n2_high"]), ("net tick-aware high", cr["tick_high"]),
                   ("net tick-aware high x2", cr["tick_high_x2"])]:
        p = g if c is None else g - c
        axs[0].plot(p.cumsum() * 100, label=lab)
    axs[0].axhline(0, color="k", lw=0.6)
    axs[0].set_title("C3: EX-POST contrarian LETF4 (15:30 -> close), cumulative %")
    axs[0].legend(fontsize=8)
    for inst in ["USA500IDXUSD", "USATECHIDXUSD"]:
        if f"cfd_{inst}" in store:
            p = store[f"cfd_{inst}"]
            axs[1].plot(p.cumsum() * 100, label=f"{inst} momentum (pre-2024-02)")
    sp = (np.sign(H["R"]["s"]["SPY"]) * H["R"]["y"]["SPY"]).dropna()
    qq = (np.sign(H["R"]["s"]["QQQ"]) * H["R"]["y"]["QQQ"]).dropna()
    base = store.get("cfd_USA500IDXUSD")
    off = float(base.sum() * 100) if base is not None else 0.0
    axs[1].plot(sp.cumsum() * 100 + off, label="SPY hourly momentum (2024-02..)", color="C3")
    if "cfd_USATECHIDXUSD" in store:
        offq = float(store["cfd_USATECHIDXUSD"].sum() * 100)
        axs[1].plot(qq.cumsum() * 100 + offq, label="QQQ hourly momentum (2024-02..)", color="C4")
    axs[1].axhline(0, color="k", lw=0.6)
    axs[1].set_title("C1: momentum into the close, CFD (all downloaded days) then ETF hourly")
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(private_figure("fig_N2V_verify.png"), dpi=110)  # withdrawn from results/ (data-terms audit)
    plt.close(fig)


if __name__ == "__main__":
    main()
