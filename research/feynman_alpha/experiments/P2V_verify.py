#!/usr/bin/env python3
"""P2V_verify: adversarial verification of P2 (monthly re-discovery of "local alpha" among simple ETF, leveraged-ETF
and crypto strategies; experiments/P2_lib.py, P2_library.py, P2_meta.py, P2_persistence.py, P2_summary.py).

Everything below is my own code.  Only the candidate DEFINITIONS (ids, instruments, parameters, read from
data/clean/p2_library_meta.csv) and the stated conventions (1-day implementation lag for close signals, 20% drift band,
shared one-way cost table, borrow 1% / 5%) are taken from P2, so that daily returns can be compared one to one.

  A. Data: close-to-close returns re-differenced from adjusted closes on each ticker's own calendar and put on the SPY
     calendar; crypto re-differenced on US days; overnight / intraday returns from raw opens with the OPENA primary
     mask; daily T-bill rate from ^IRX.  The 11 ETFs that exist only in etf_ret_d.parquet are taken from that file.
  B. Library rebuild: all eight families (F1..F8, 2,982 candidates; F1, F2, F5 required) with my own execution
     simulator, both the 1-day-lag primary and the same-close version -> compared day by day with P2's files
     (p2_library_net_d.parquet, p2_library_gross_d.parquet, cache_P2/lib_net0.npy).
  C. Meta-strategy: own trailing statistics, top-k selection, capped inverse-vol weights, overlapping books and
     instrument-level netting.  Primary (W=126, H=21, k=10, inverse-vol, no flip, 2008-2026) run (i) on P2's library
     and positions, (ii) on my rebuilt library, (iii) on the F1+F2+F5 subset of each (apples to apples).
  D. Attacks: look-ahead timing placebo (selection through t-1 / t / t+1 / oracle), meta-level cost netting and double
     counting, switching cost, borrow (crypto ETFs at 5%), hindsight in the instrument universe (crypto, SOL, instruments
     listed after 2007), near-duplicate candidates (effective number of bets, de-duplicated top-10), 2008 / 2020 / 2022,
     random-selection null plus cost-aware nulls, deflation of the 504-cell grid (DSR with several trial counts, White
     reality check vs SPY and 60/40), independent re-runs of key grid cells and baselines.
  E. Persistence: rank IC, discovery events, top decile, book age, recent-vs-older Fama-MacBeth (own code on P2's
     library file), plus gross-return versions.
Writes results/P2V_verify.json; scratch arrays in data/cache_P2V/ (my rebuilt library).

Run:  cd research/feynman_alpha && nice -n 10 python3 experiments/P2V_verify.py
      (P2V_STAGES=A,B,C,D,E,F to run a subset while testing; stage B caches the rebuilt library)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import gc  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numba  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as sst  # noqa: E402

T0 = time.time()
ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
RESULTS = ROOT / "results"
P2C = ROOT / "data" / "cache_P2"
VC = ROOT / "data" / "cache_P2V"
VC.mkdir(exist_ok=True)
OPENA = ROOT / "data" / "cache_OPENA" / "suspect_open.parquet"
NAME = "P2V_verify"
EVAL = ("2008-01-01", "2026-12-31")
STAGES = set(os.environ.get("P2V_STAGES", "A,B,C,D,E,F").split(","))
TRADABLE = ("etf", "letf_index", "letf_sector", "letf_commod", "letf_rates", "vol_etp", "crypto")
EXTRA = ["IYR", "IYT", "XAR", "XES", "XHE", "XME", "XPH", "XSD", "XSW", "XTL", "XTN"]
OPEN_BITS = 1 | 2 | 4 | 8
CRYPTO = {"BTC-USD", "ETH-USD", "SOL-USD", "GBTC", "BITO", "IBIT", "ETHA", "FBTC"}
CRYPTO_ETF = {"GBTC", "BITO", "IBIT", "ETHA", "FBTC"}
UNSCHED = ["2001-09-11", "2001-09-12", "2001-09-13", "2001-09-14", "2004-06-11", "2007-01-02", "2012-10-29",
           "2012-10-30", "2018-12-05", "2025-01-09"]
WINDOWS = [21, 63, 126, 252, 504, 756, 1260]
NV: dict[str, int] = {}          # n_variants ledger (everything tried in this script)
OUT: dict = {"what": "P2V: adversarial re-implementation of P2 (local-alpha re-discovery on tradable instruments)"}


def log(*a):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"[{time.time() - T0:7.1f}s | {rss:6.0f} MB]", *a, flush=True)


def jclean(o):
    if isinstance(o, dict):
        return {str(k): jclean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jclean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if not np.isfinite(v) else v
    if isinstance(o, np.ndarray):
        return jclean(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    return o


# ================================================================================================ costs (shared table)
# table_cost() copied from experiments/N2V_verify.py (HIGH = primary, 2x HIGH = stress)
IDX = ["SPY", "QQQ", "IWM", "DIA"]
SPDR = ["XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU", "XLRE", "XLC"]
MEGA = ["TSLA", "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "AVGO", "AMD", "NFLX"]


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


def borrow_rate(cat: str, ticker: str = "", crypto_etf_5pct: bool = False) -> float:
    """Shared rule: 1%/yr non-leveraged ETFs; 5%/yr leveraged / inverse ETFs and volatility ETPs (spot crypto: 5%)."""
    if crypto_etf_5pct and ticker in CRYPTO_ETF:
        return 0.05
    return 0.01 if cat == "etf" else 0.05


# ================================================================================================ statistics
def sharpe(x) -> float | None:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 20 or x.std(ddof=1) <= 0:
        return None
    return float(x.mean() / x.std(ddof=1) * np.sqrt(252))


def nw_t(x) -> float | None:
    """Newey-West t of the mean, Bartlett kernel, lag floor(4 (n/100)^(2/9))."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10 or x.std() <= 0:
        return None
    L = int(np.floor(4 * (n / 100) ** (2 / 9)))
    e = x - x.mean()
    s = e @ e / n
    for l_ in range(1, L + 1):
        s += 2 * (1 - l_ / (L + 1)) * (e[l_:] @ e[:-l_]) / n
    return float(x.mean() / np.sqrt(s / n)) if s > 0 else None


def month_codes(dates: pd.DatetimeIndex) -> np.ndarray:
    k = dates.year.to_numpy() * 12 + dates.month.to_numpy()
    return (k - k.min()).astype(np.int64)


def boot_counts(nm: int, n_boot: int, block: int, seed: int) -> np.ndarray:
    """Moving-block bootstrap over calendar months (non-circular): (n_boot, nm) multiplicity of each month."""
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(nm / block))
    st_ = rng.integers(0, nm - block + 1, size=(n_boot, nb))
    mon = (st_[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :nm]
    C = np.zeros((n_boot, nm))
    for b in range(n_boot):
        C[b] = np.bincount(mon[b], minlength=nm)
    return C


def boot_sharpe(X: np.ndarray, dates: pd.DatetimeIndex, n_boot=2000, block=6, seed=11) -> np.ndarray:
    """X (T, K) aligned daily series (finite on all rows) -> (n_boot, K) bootstrap annualised Sharpe ratios; the same
    resampled months for every column (paired)."""
    mc = month_codes(dates)
    nm = mc.max() + 1
    s1 = np.zeros((nm, X.shape[1]))
    s2 = np.zeros((nm, X.shape[1]))
    cnt = np.bincount(mc, minlength=nm).astype(float)
    np.add.at(s1, mc, X)
    np.add.at(s2, mc, X * X)
    C = boot_counts(nm, n_boot, block, seed)
    S1, S2, NN = C @ s1, C @ s2, (C @ cnt)[:, None]
    mu = S1 / NN
    var = (S2 - NN * mu * mu) / (NN - 1)
    return mu / np.sqrt(np.maximum(var, 1e-30)) * np.sqrt(252)


def ci95(a) -> list:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if len(a) else [None, None]


def dsr(x: np.ndarray, n_trials: float, var_sr_daily: float) -> dict:
    """Deflated Sharpe ratio (Bailey & Lopez de Prado 2014) on daily returns."""
    x = x[np.isfinite(x)]
    s = x.mean() / x.std(ddof=1)
    sk = sst.skew(x)
    ku = sst.kurtosis(x, fisher=False)
    g = 0.5772156649015329
    n_trials = max(float(n_trials), 2.0)
    sr0 = np.sqrt(var_sr_daily) * ((1 - g) * sst.norm.ppf(1 - 1 / n_trials) + g * sst.norm.ppf(1 - 1 / (n_trials * np.e)))
    z = (s - sr0) * np.sqrt(len(x) - 1) / np.sqrt(1 - sk * s + (ku - 1) / 4 * s * s)
    return {"sr_ann": float(s * np.sqrt(252)), "sr0_ann": float(sr0 * np.sqrt(252)), "dsr": float(sst.norm.cdf(z)),
            "n_trials": n_trials}


def perf(x: np.ndarray, dates: pd.DatetimeIndex) -> dict:
    ok = np.isfinite(x)
    xs = x[ok]
    if len(xs) < 30:
        return {"n": int(len(xs))}
    cum = np.cumprod(1 + xs)
    return {"n": int(len(xs)), "start": str(dates[ok][0].date()), "end": str(dates[ok][-1].date()),
            "sharpe": sharpe(xs), "t_nw": nw_t(xs), "mean_ann_pct": float(xs.mean() * 252 * 100),
            "vol_ann_pct": float(xs.std(ddof=1) * np.sqrt(252) * 100),
            "max_dd_pct": float((cum / np.maximum.accumulate(cum) - 1).min() * 100)}


# ================================================================================================ A. data
def load_data() -> dict:
    meta = pd.read_csv(CLEAN / "y3_meta.csv", index_col=0)
    adj = pd.read_parquet(CLEAN / "y3_daily_adjclose.parquet")
    cls = pd.read_parquet(CLEAN / "y3_daily_close.parquet")
    opn = pd.read_parquet(CLEAN / "y3_daily_open.parquet")
    etf = pd.read_parquet(CLEAN / "etf_ret_d.parquet")
    spy = adj["SPY"].where(adj["SPY"] > 0).dropna()
    cal = pd.DatetimeIndex(spy.index[1:])                      # first SPY return day on
    T = len(cal)
    tick = [t for t in meta.index if meta.loc[t, "category"] in TRADABLE] + EXTRA
    cat = {t: (meta.loc[t, "category"] if t in meta.index else "etf") for t in tick}
    n = len(tick)
    R = np.full((T, n), np.nan)
    RON = np.full((T, n), np.nan)
    RID = np.full((T, n), np.nan)
    codes = pd.read_parquet(OPENA)
    checks = {"y3_ret_max_abs_diff": 0.0, "y3_ret_nan_mismatch": 0, "y3_on_max_abs_diff": 0.0,
              "y3_id_max_abs_diff": 0.0, "days_missing_inside_life": {}, "extreme_returns_masked": {}}
    y3r = pd.read_parquet(CLEAN / "y3_daily_ret.parquet")
    y3on = pd.read_parquet(CLEAN / "y3_daily_ret_on.parquet")
    y3id = pd.read_parquet(CLEAN / "y3_daily_ret_id.parquet")
    n_masked = 0
    for j, t in enumerate(tick):
        if t in EXTRA:
            R[:, j] = etf[t].reindex(cal).to_numpy()
            continue
        a_all = adj[t].where(adj[t] > 0)
        if cat[t] == "crypto":
            a = a_all.reindex(cal)
            R[:, j] = (a / a.shift(1) - 1).to_numpy()
            continue
        a = a_all.dropna()                                     # own calendar
        r = a / a.shift(1) - 1
        c = cls[t].reindex(a.index)
        o = opn[t].reindex(a.index)
        ron = o * (a / c.where(c > 0)) / a.shift(1) - 1        # adjusted open / previous adjusted close
        rid = (cls[t] / opn[t] - 1).reindex(a.index)
        ext = int(((r <= -0.95) | (r >= 3.0)).sum())
        if ext:
            checks["extreme_returns_masked"][t] = ext
        # same absurd-value rule as the shared files (only affects bad ticks)
        r, ron, rid = (s.where((s > -0.95) & (s < 3.0)) for s in (r, ron, rid))
        life = cal[(cal >= a.index[0]) & (cal <= a.index[-1])]
        miss = int((~life.isin(a.index)).sum())
        if miss:
            checks["days_missing_inside_life"][t] = miss
        R[:, j] = r.reindex(cal).to_numpy()
        yr = y3r[t].reindex(cal).to_numpy()
        d = np.abs(R[:, j] - yr)
        checks["y3_ret_max_abs_diff"] = max(checks["y3_ret_max_abs_diff"], float(np.nanmax(d)) if np.isfinite(d).any() else 0)
        checks["y3_ret_nan_mismatch"] += int((np.isfinite(R[:, j]) != np.isfinite(yr)).sum())
        on_ = ron.reindex(cal).to_numpy()
        id_ = rid.reindex(cal).to_numpy()
        for arr, y3x, key in ((on_, y3on, "y3_on_max_abs_diff"), (id_, y3id, "y3_id_max_abs_diff")):
            dd = np.abs(arr - y3x[t].reindex(cal).to_numpy())
            if np.isfinite(dd).any():
                checks[key] = max(checks[key], float(np.nanmax(dd)))
        bad = (codes[t].reindex(cal).fillna(0).astype(np.uint8).to_numpy() & OPEN_BITS) > 0
        n_masked += int(bad.sum())
        RON[:, j] = np.where(bad, np.nan, on_)
        RID[:, j] = np.where(bad, np.nan, id_)
    checks["masked_open_instrument_days"] = n_masked
    # T-bill: ^IRX discount yield -> bond-equivalent yield, known at the previous close, accrued over calendar days
    irx = cls["^IRX"].reindex(cal).ffill().bfill().to_numpy() / 100
    bey = 365 * irx / (360 - 91 * irx)
    bey_prev = np.r_[bey[0], bey[:-1]]
    days = np.r_[1, np.diff(cal.values).astype("timedelta64[D]").astype(int)]
    RF = (1 + bey_prev) ** (days / 365) - 1
    rfp2 = pd.read_parquet(P2C / "calendar_rf.parquet")
    checks["rf_max_abs_diff_vs_P2"] = float(np.max(np.abs(RF - rfp2["rf"].to_numpy())))
    fm = pd.read_parquet(CLEAN / "factors_m.parquet")["RF"]
    rf_m = pd.Series(RF, index=cal).groupby(cal.to_period("M")).apply(lambda s: np.prod(1 + s) - 1)
    fm.index = pd.PeriodIndex(fm.index, freq="M") if not isinstance(fm.index, pd.PeriodIndex) else fm.index
    j_ = rf_m.index.intersection(fm.index)
    checks["rf_vs_french_monthly_mean_diff_pct_per_year"] = float((rf_m[j_] - fm[j_]).mean() * 1200)
    # price index: 1 on the day before the first return (if that day is on the calendar)
    first = np.full(n, -1, np.int64)
    PI = np.full((T, n), np.nan)
    for j in range(n):
        ok = np.flatnonzero(np.isfinite(R[:, j]))
        if len(ok) == 0:
            continue
        fv = ok[0]
        first[j] = fv
        PI[fv:, j] = np.cumprod(1 + np.nan_to_num(R[fv:, j]))
        if fv > 0:
            PI[fv - 1, j] = 1.0
    vix = cls["^VIX"].reindex(cal).ffill(limit=3).to_numpy()
    vix3m = cls["^VIX3M"].reindex(cal).ffill(limit=3).to_numpy()
    btc = adj["BTC-USD"].where(adj["BTC-USD"] > 0).dropna()
    btc = btc.reindex(pd.date_range(btc.index.min(), btc.index.max(), freq="D")).ffill()
    btc_wk = np.full(T, np.nan)
    for k in range(1, T):
        d, p = cal[k], cal[k - 1]
        if (d - p).days > 1:
            dm1 = d - pd.Timedelta(days=1)
            if p in btc.index and dm1 in btc.index:
                btc_wk[k] = btc.loc[dm1] / btc.loc[p] - 1
    c_hi = np.array([table_cost(t)[1] for t in tick]) * 1e-4
    c_lo = np.array([table_cost(t)[0] for t in tick]) * 1e-4
    bw = np.array([borrow_rate(cat[t]) for t in tick])
    ix = {t: j for j, t in enumerate(tick)}
    # calendar helpers
    nxt = np.r_[cal[1:].values, np.datetime64("2100-01-01")]
    mo = cal.month.to_numpy()
    nxt_mo = pd.DatetimeIndex(nxt).month.to_numpy()
    me_mask = mo != nxt_mo
    me_mask[-1] = True
    iso = cal.isocalendar()
    wk = iso["year"].to_numpy().astype(int) * 100 + iso["week"].to_numpy().astype(int)
    we_mask = np.r_[wk[1:] != wk[:-1], True]
    log(f"data: T={T} {cal[0].date()}..{cal[-1].date()}, n={n} instruments; checks {checks}")
    return {"cal": cal, "T": T, "tick": tick, "ix": ix, "cat": cat, "R": R, "Rz": np.nan_to_num(R), "RON": RON,
            "RID": RID, "RF": RF, "PI": PI, "first": first, "vix": vix, "vix3m": vix3m, "btc_wk": btc_wk,
            "c_hi": c_hi, "c_lo": c_lo, "bw": bw, "me_mask": me_mask, "we_mask": we_mask,
            "me_idx": np.flatnonzero(me_mask), "checks": checks}


# ================================================================================================ B. simulators
@numba.njit(cache=False)
def sim_close(TAU, R, RF, chi, clo, bw, band, H):
    """TAU (T, m): target weights for each HOLDING day (row d = held over day d's return, set at close d-1); NaN in
    column 0 = candidate not live.  Positions drift with returns and are reset to the target when it changes or when
    the drift exceeds `band` x target gross exposure.  Returns (T, 5): excess gross, cost HIGH, cost LOW, borrow,
    one-way turnover; H receives the held weights."""
    T, m = TAU.shape
    out = np.full((T, 5), np.nan)
    held = np.zeros(m)
    last = np.zeros(m)
    dr = np.zeros(m)
    live = False
    gprev = 0.0
    for d in range(T):
        if np.isnan(TAU[d, 0]):
            live = False
            for i in range(m):
                H[d, i] = np.nan
            continue
        reset = True
        if live:
            reset = False
            nav = 1.0 + RF[d - 1] + gprev
            if nav < 0.05:
                nav = 0.05
            dev = 0.0
            gt = 0.0
            for i in range(m):
                dr[i] = held[i] * (1.0 + R[d - 1, i]) / nav
                if abs(TAU[d, i] - last[i]) > 1e-12:
                    reset = True
                dev += abs(dr[i] - TAU[d, i])
                gt += abs(TAU[d, i])
            if dev > band * max(gt, 1e-9) and dev > 1e-9:
                reset = True
        else:
            for i in range(m):
                dr[i] = 0.0
        g = 0.0
        ch = 0.0
        cl = 0.0
        bo = 0.0
        to = 0.0
        for i in range(m):
            w = TAU[d, i] if reset else dr[i]
            tr = abs(w - dr[i])
            to += tr
            ch += chi[i] * tr
            cl += clo[i] * tr
            if w < 0:
                bo -= bw[i] * w
            g += w * (R[d, i] - RF[d])
            held[i] = w
            last[i] = TAU[d, i]
            H[d, i] = w
        out[d, 0] = g
        out[d, 1] = ch
        out[d, 2] = cl
        out[d, 3] = bo / 252.0
        out[d, 4] = to
        gprev = g
        live = True
    return out


@numba.njit(cache=False)
def sim_open(A, B, RON, RID, RF, chi, clo, bw, Ah, Bh):
    """Open-based holding: A (T, m) overnight (close d-1 -> open d) and B intraday (open d -> close d) weights; NaN in
    A[:, 0] = not live.  A suspect open (NaN RON / RID) -> no position that day.  Trades at the close (B_{d-1} -> A_d)
    and at the open (A_d -> B_d); borrow on overnight shorts; RF split half / half."""
    T, m = A.shape
    out = np.full((T, 5), np.nan)
    bprev = np.zeros(m)
    live = False
    for d in range(T):
        if np.isnan(A[d, 0]):
            live = False
            for i in range(m):
                Ah[d, i] = np.nan
                Bh[d, i] = np.nan
            continue
        g = 0.0
        ch = 0.0
        cl = 0.0
        bo = 0.0
        to = 0.0
        for i in range(m):
            a = A[d, i]
            b = B[d, i]
            if np.isnan(RON[d, i]) or np.isnan(RID[d, i]):
                a = 0.0
                b = 0.0
            p = bprev[i] if live else 0.0
            tr = abs(a - p) + abs(b - a)
            to += tr
            ch += chi[i] * tr
            cl += clo[i] * tr
            if a < 0:
                bo -= bw[i] * a
            if a != 0.0:
                g += a * (RON[d, i] - 0.5 * RF[d])
            if b != 0.0:
                g += b * (RID[d, i] - 0.5 * RF[d])
            bprev[i] = b
            Ah[d, i] = a
            Bh[d, i] = b
        out[d, 0] = g
        out[d, 1] = ch
        out[d, 2] = cl
        out[d, 3] = bo / 252.0
        out[d, 4] = to
        live = True
    return out


@numba.njit(cache=False)
def pair_state(z, entry, ex):
    T = len(z)
    s = np.full(T, np.nan)
    st_ = 0.0
    for t in range(T):
        if np.isnan(z[t]):
            st_ = 0.0
            continue
        if st_ == 0.0:
            if z[t] > entry:
                st_ = -1.0
            elif z[t] < -entry:
                st_ = 1.0
        elif st_ > 0.0:
            if z[t] >= -ex:
                st_ = 0.0
        else:
            if z[t] <= ex:
                st_ = 0.0
        s[t] = st_
    return s


@numba.njit(cache=False)
def sticky(w, band):
    T = len(w)
    out = np.full(T, np.nan)
    prev = np.nan
    for t in range(T):
        if np.isnan(w[t]):
            prev = np.nan
            continue
        if np.isnan(prev) or abs(w[t] - prev) > band:
            prev = w[t]
        out[t] = prev
    return out


def lagged(X: np.ndarray, k: int) -> np.ndarray:
    """Rows moved down by k (row t -> t+k)."""
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    out = np.full(X.shape, np.nan)
    if k == 0:
        return X.copy()
    out[k:] = X[:-k]
    return out


def sgn(x):
    return np.where(np.isnan(x), np.nan, np.sign(x))


def tercile_weights(TR: np.ndarray, mode: int, min_n: int = 5) -> np.ndarray:
    """Vectorised tercile portfolios: mode 0 top-minus-bottom, 1 top minus group mean, 2 bottom minus group mean.
    Ties broken by member order (stable sort).  Rows with fewer than min_n available members -> NaN."""
    T, n = TR.shape
    fin = np.isfinite(TR)
    k = fin.sum(1)
    order = np.argsort(np.where(fin, TR, np.inf), axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(n)[None, :].repeat(T, 0), axis=1)
    nt = np.maximum(1, np.round(k / 3.0)).astype(int)
    top = fin & (rank >= (k - nt)[:, None]) & (rank < k[:, None])
    bot = fin & (rank < nt[:, None])
    W = np.zeros((T, n))
    if mode == 0:
        W += top / nt[:, None]
        W -= bot / nt[:, None]
    else:
        W -= fin / np.maximum(k, 1)[:, None]
        W += (top if mode == 1 else bot) / nt[:, None]
    W[k < min_n] = np.nan
    return W


def hold_targets(W: np.ndarray, reb: np.ndarray) -> np.ndarray:
    T = W.shape[0]
    last = np.maximum.accumulate(np.where(reb, np.arange(T), -1))
    out = np.full(W.shape, np.nan)
    ok = last >= 0
    out[ok] = W[last[ok]]
    return out


# ------------------------------------------------------------------------------------------------ candidate builders
class Builder:
    """Builds the target-weight arrays of every candidate from its P2 definition, with my own code."""

    def __init__(self, D):
        self.D = D
        T = D["T"]
        PI = D["PI"]
        self.T = T
        self.ar = np.arange(T)
        self.RLIVE = np.where(self.ar[:, None] >= D["first"][None, :], D["Rz"], np.nan)
        self.TRET = {}
        for L_ in (1, 5, 10, 21, 63, 126, 252):
            x = np.full(PI.shape, np.nan)
            x[L_:] = PI[L_:] / PI[:-L_] - 1
            self.TRET[L_] = x
        self.MA = {w: pd.DataFrame(PI).rolling(w, min_periods=w).mean().to_numpy() for w in (20, 50)}
        self.RV = {w: pd.DataFrame(self.RLIVE).rolling(w, min_periods=w).std().to_numpy() * np.sqrt(252)
                   for w in (21, 63)}
        self.SIG_ON = pd.DataFrame(D["RON"]).rolling(20, min_periods=15).std().shift(1).to_numpy()
        self.LPI = np.log(PI)
        cal = D["cal"]
        dow = cal.dayofweek.to_numpy()
        per = cal.to_period("M")
        s = pd.Series(np.arange(T))
        rk = s.groupby(per).cumcount().to_numpy()
        nin = s.groupby(per).transform("size").to_numpy()
        lastd = rk == nin - 1
        unsched = set(pd.to_datetime(UNSCHED))
        prehol = np.zeros(T, bool)
        for k in range(T - 1):
            gap = pd.bdate_range(cal[k] + pd.Timedelta(days=1), cal[k + 1] - pd.Timedelta(days=1))
            if len(gap) and not any(g in unsched for g in gap):
                prehol[k] = True
        fomc = pd.to_datetime(pd.read_csv(CLEAN / "fomc_dates.csv")["date"])
        fday = cal.isin(fomc)
        opex = np.zeros(T, bool)
        for ym in pd.period_range(cal[0].to_period("M"), cal[-1].to_period("M"), freq="M"):
            fr = pd.date_range(ym.to_timestamp(), ym.to_timestamp() + pd.offsets.MonthEnd(0), freq="W-FRI")
            if len(fr) >= 3:
                opex |= (cal >= fr[2] - pd.Timedelta(days=4)) & (cal <= fr[2])
        self.CAL = {"MON": dow == 0, "TUE": dow == 1, "WED": dow == 2, "THU": dow == 3, "FRI": dow == 4,
                    "TOM": lastd | (rk <= 2), "PREHOL": prehol, "FOMC": fday, "FOMCEVE": np.r_[fday[1:], False],
                    "OPEXWK": opex, "MEND": lastd}
        self.fomc_start = int(cal.searchsorted(pd.Timestamp("1994-02-01")))
        v = D["vix"]
        dl = np.full(T, np.nan)
        dl[1:] = np.log(v[1:] / v[:-1])
        ix = D["ix"]
        self.SIGS = {"SPY": self.RLIVE[:, ix["SPY"]], "QQQ": self.RLIVE[:, ix["QQQ"]], "TLT": self.RLIVE[:, ix["TLT"]],
                     "VIX": dl}
        self.rho = D["vix"] / D["vix3m"]
        self.rho5 = pd.Series(self.rho).rolling(5, min_periods=5).mean().to_numpy()
        self.btc_start = int(np.argmax(np.isfinite(D["btc_wk"])))
        self.reb = {"D": np.ones(T, bool), "W": D["we_mask"], "M": D["me_mask"]}
        self._xs = {}

    def build(self, fam, sub, kind, instr, p, lag):
        """Returns ('close', TAU) or ('open', A, B) for one candidate at implementation lag `lag` (0 or 1)."""
        D, T, ar = self.D, self.T, self.ar
        ix = D["ix"]
        cols = [ix[t] for t in instr]
        j = cols[0]
        first = D["first"]
        PI = D["PI"]
        if fam == "F1":
            s = sgn(self.TRET[p["L"]][:, j])
            W = s if p["mode"] == "LS" else np.where(np.isnan(s), np.nan, (s > 0).astype(float))
            return "close", lagged(W, 1 + lag)
        if fam == "F2":
            key = (tuple(cols), p["L"])
            if key not in self._xs:
                self._xs.clear()
                TR = self.TRET[p["L"]][:, cols]
                self._xs[key] = {m: tercile_weights(TR, m) for m in (0, 1, 2)}
            Wd = self._xs[key]
            if p["type"] == "TMB":
                W = Wd[0] if p["dir"] == "mom" else -Wd[0]
            else:
                W = Wd[1] if p["dir"] == "mom" else Wd[2]
            return "close", lagged(hold_targets(W, self.reb[p["rebalance"]]), 1 + lag)
        if fam == "F3":
            sig = p["signal"]
            if sig == "rev1":
                s = -sgn(self.RLIVE[:, j])
            elif sig == "rev5":
                s = -sgn(self.TRET[5][:, j])
            else:
                w = int(sig[2:])
                s = -sgn(PI[:, j] / self.MA[w][:, j] - 1)
            W = s if p["mode"] == "LS" else np.where(np.isnan(s), np.nan, np.maximum(s, 0.0))
            return "close", lagged(W, 1 + lag)
        if fam == "F4":
            rule = p["rule"]
            live = np.isfinite(PI[:, j]) & (ar > first[j])
            if rule in ("GF1", "GC1"):
                okv = np.isfinite(self.SIG_ON[:, j]) & live
                live = live & (ar >= (int(np.argmax(okv)) if okv.any() else T))
            A = np.where(live, 0.0, np.nan)
            B = np.where(live, 0.0, np.nan)
            if rule == "ON":
                A = np.where(live, 1.0, np.nan)
            elif rule == "ID":
                B = np.where(live, 1.0, np.nan)
            else:
                gap = D["RON"][:, j]
                g0 = np.nan_to_num(gap)
                if rule.endswith("0"):
                    cond = np.isfinite(gap) & (np.abs(g0) > 0)
                else:
                    thr = 0.5 * self.SIG_ON[:, j]
                    cond = np.isfinite(gap) & np.isfinite(thr) & (np.abs(g0) > np.nan_to_num(thr))
                sg = np.where(cond, np.sign(g0), 0.0)
                B = np.where(live, -sg if rule.startswith("GF") else sg, np.nan)
            return "open", A[:, None], B[:, None]
        if fam == "F5":
            rule = p["rule"]
            live = ar > first[j]
            if rule.startswith("FOMC"):
                live = live & (ar >= self.fomc_start)
            return "close", np.where(live, self.CAL[rule].astype(float), np.nan)[:, None]
        if fam == "F6":
            sign_ = 1.0 if p["dir"] == "fol" else -1.0
            if sub == "leadlag_close":
                s = sgn(self.SIGS[p["signal"]]) * sign_
                W = np.where(np.isfinite(s) & np.isfinite(PI[:, j]), s, np.nan)
                return "close", lagged(W, 1 + lag)
            if sub == "leadlag_overnight":
                s = lagged(sgn(self.SIGS[p["signal"]]) * sign_, 1 + lag)[:, 0]
                live = np.isfinite(s) & np.isfinite(PI[:, j]) & (ar > first[j])
                return "open", np.where(live, s, np.nan)[:, None], np.where(live, 0.0, np.nan)[:, None]
            bw_ = D["btc_wk"]
            s = np.where(np.isfinite(bw_), np.sign(bw_), 0.0) * sign_
            live = (ar >= self.btc_start) & np.isfinite(PI[:, j]) & (ar > first[j])
            if p["exec"] == "ID":
                return "open", np.where(live, 0.0, np.nan)[:, None], np.where(live, s, np.nan)[:, None]
            return "close", np.where(live, lagged(s, 1)[:, 0], np.nan)[:, None]
        if fam == "F7":
            if sub == "vix_term":
                rules = {"SVXYlong_flat": ([1.0], [0.0]), "SVXYlong_elseVIXY": ([1.0, 0.0], [0.0, 1.0]),
                         "VIXYshort_flat": ([-1.0], [0.0]), "VIXYshort_elselong": ([-1.0], [1.0]),
                         "UVXYshort_flat": ([-1.0], [0.0]), "VIXMshort_flat": ([-1.0], [0.0]),
                         "SVIXlong_flat": ([1.0], [0.0]), "VIXYlong_backw": ([0.0], [1.0])}
                w_in, w_out = rules[p["rule"]]
                r_ = self.rho5 if p["smooth"] == "ma5" else self.rho
                ok = np.isfinite(r_)
                for c in cols:
                    ok = ok & np.isfinite(PI[:, c])
                W = np.where((r_ < p["theta"])[:, None], np.array(w_in)[None, :], np.array(w_out)[None, :])
                W[~ok] = np.nan
                return "close", lagged(W, 1 + lag)
            w = np.minimum(p["target_vol"] / self.RV[p["vol_window"]][:, j], 1.0)
            return "close", lagged(sticky(w, 0.05), 1 + lag)
        if fam == "F8":
            ja, jb = cols
            hh = p["hedge"]
            s = pd.Series(hh * self.LPI[:, ja] - self.LPI[:, jb])
            z = ((s - s.rolling(p["window"], min_periods=p["window"]).mean())
                 / s.rolling(p["window"], min_periods=p["window"]).std()).to_numpy()
            st_ = pair_state(z, p["entry"], p["exit"])
            W = np.column_stack([st_ * hh / (hh + 1.0), -st_ / (hh + 1.0)])
            return "close", lagged(W, 1 + lag)
        raise ValueError(fam)


def rebuild_library(D) -> dict:
    """Stage B: rebuild every P2 candidate, simulate lag 1 and lag 0, compare with P2's files, cache lag-1 arrays."""
    meta = pd.read_csv(CLEAN / "p2_library_meta.csv")
    N, T = len(meta), D["T"]
    bld = Builder(D)
    log("builder ready")
    p2net = pd.read_parquet(CLEAN / "p2_library_net_d.parquet")
    assert list(p2net.columns) == list(meta["id"]), "P2 parquet / meta order"
    assert (p2net.index == D["cal"]).all(), "calendar differs from P2"
    p2net = p2net.to_numpy(dtype=np.float32)
    p2gross = pd.read_parquet(CLEAN / "p2_library_gross_d.parquet").to_numpy(dtype=np.float32)
    p2net0 = np.load(P2C / "lib_net0.npy", mmap_mode="r")
    ncl = sum(len(s.split(";")) for s, k in zip(meta["instruments"], meta["kind"]) if k == "close")
    nop = sum(len(s.split(";")) for s, k in zip(meta["instruments"], meta["kind"]) if k == "open")

    QS = ("net", "gross", "chi", "clo", "bor", "to")
    for q in QS:                                   # create the files once; write in batches via short-lived maps
        del_ = np.lib.format.open_memmap(VC / f"my_{q}1.npy", mode="w+", dtype=np.float32, shape=(N, T))
        del del_
    for nm_, sh in (("my_posC1", (ncl, T)), ("my_posA1", (nop, T)), ("my_posB1", (nop, T))):
        del_ = np.lib.format.open_memmap(VC / f"{nm_}.npy", mode="w+", dtype=np.float32, shape=sh)
        del del_
    BATCH = 250
    arr = {q: np.full((BATCH, T), np.nan, np.float32) for q in QS}
    pbuf = {"C": [], "A": [], "B": []}
    bstart = {"c": 0, "pc": 0, "po": 0}

    def flush(c_end, pc_end, po_end):
        nb = c_end - bstart["c"]
        for q in QS:
            f = np.load(VC / f"my_{q}1.npy", mmap_mode="r+")
            f[bstart["c"]:c_end] = arr[q][:nb]
            f.flush()
            del f
        for key, nm_, lo_, hi_ in (("C", "my_posC1", bstart["pc"], pc_end), ("A", "my_posA1", bstart["po"], po_end),
                                   ("B", "my_posB1", bstart["po"], po_end)):
            if hi_ > lo_:
                f = np.load(VC / f"{nm_}.npy", mmap_mode="r+")
                f[lo_:hi_] = np.concatenate(pbuf[key], axis=0)
                f.flush()
                del f
            pbuf[key] = []
        for q in QS:
            arr[q][:] = np.nan
        bstart.update({"c": c_end, "pc": pc_end, "po": po_end})
    ci_close = np.zeros(ncl, np.int64)
    ci_open = np.zeros(nop, np.int64)
    c0 = np.zeros(N, np.int64)
    c1 = np.zeros(N, np.int64)
    kind = np.zeros(N, np.int64)
    cmp_ = {k: np.full(N, np.nan) for k in ("net1_maxabs", "gross1_maxabs", "net0_maxabs", "net1_nanmismatch",
                                            "net0_nanmismatch", "net1_ndays_gt1e6", "net1_sr_mine", "net1_sr_p2")}
    first_ok = np.zeros(N, bool)
    pc = po = 0
    ev = (D["cal"] >= pd.Timestamp(EVAL[0])) & (D["cal"] <= pd.Timestamp(EVAL[1]))
    for c in range(N):
        row = meta.iloc[c]
        instr = row["instruments"].split(";")
        p = json.loads(row["parameters"])
        cols = np.array([D["ix"][t] for t in instr])
        m = len(cols)
        for lag in (1, 0):
            res = bld.build(row["family"], row["sub"], row["kind"], instr, p, lag)
            if res[0] == "close":
                H = np.empty((T, m))
                o = sim_close(np.ascontiguousarray(res[1]), np.ascontiguousarray(D["Rz"][:, cols]), D["RF"],
                              D["c_hi"][cols], D["c_lo"][cols], D["bw"][cols], 0.20, H)
            else:
                Ah = np.empty((T, m))
                Bh = np.empty((T, m))
                o = sim_open(np.ascontiguousarray(res[1]), np.ascontiguousarray(res[2]),
                             np.ascontiguousarray(D["RON"][:, cols]), np.ascontiguousarray(D["RID"][:, cols]), D["RF"],
                             D["c_hi"][cols], D["c_lo"][cols], D["bw"][cols], Ah, Bh)
            net = o[:, 0] - o[:, 1] - o[:, 3]
            if lag == 1:
                if res[0] != row["kind"]:
                    raise RuntimeError(f"{row['id']}: kind mismatch")
                r_ = c - bstart["c"]
                arr["net"][r_] = net
                arr["gross"][r_] = o[:, 0]
                arr["chi"][r_] = o[:, 1]
                arr["clo"][r_] = o[:, 2]
                arr["bor"][r_] = o[:, 3]
                arr["to"][r_] = o[:, 4]
                if res[0] == "close":
                    pbuf["C"].append(H.T.astype(np.float32))
                    ci_close[pc:pc + m] = cols
                    c0[c], c1[c] = pc, pc + m
                    pc += m
                else:
                    pbuf["A"].append(Ah.T.astype(np.float32))
                    pbuf["B"].append(Bh.T.astype(np.float32))
                    ci_open[po:po + m] = cols
                    c0[c], c1[c] = po, po + m
                    kind[c] = 1
                    po += m
                p2 = p2net[:, c].astype(float)
                d = np.abs(net - p2)
                cmp_["net1_maxabs"][c] = np.nanmax(d) if np.isfinite(d).any() else np.nan
                cmp_["net1_nanmismatch"][c] = int((np.isfinite(net) != np.isfinite(p2)).sum())
                cmp_["net1_ndays_gt1e6"][c] = int((d > 1e-6).sum())
                dg = np.abs(o[:, 0] - p2gross[:, c])
                cmp_["gross1_maxabs"][c] = np.nanmax(dg) if np.isfinite(dg).any() else np.nan
                cmp_["net1_sr_mine"][c] = sharpe(net[ev]) if np.isfinite(net[ev]).sum() > 252 else np.nan
                cmp_["net1_sr_p2"][c] = sharpe(p2[ev]) if np.isfinite(p2[ev]).sum() > 252 else np.nan
                live = np.isfinite(net)
                fd = D["cal"][int(np.argmax(live))] if live.any() else None
                first_ok[c] = (fd is not None and str(fd.date()) == str(row["first_date"])) or \
                              (fd is None and not isinstance(row["first_date"], str))
            else:
                p2_0 = np.asarray(p2net0[c], float)
                d = np.abs(net - p2_0)
                cmp_["net0_maxabs"][c] = np.nanmax(d) if np.isfinite(d).any() else np.nan
                cmp_["net0_nanmismatch"][c] = int((np.isfinite(net) != np.isfinite(p2_0)).sum())
        if (c + 1) % BATCH == 0 or c == N - 1:
            flush(c + 1, pc, po)
        if c % 500 == 0:
            log(f"  rebuilt {c}/{N} {row['id']}")
    del arr, pbuf
    np.savez(VC / "my_lib_index.npz", ci_close=ci_close, ci_open=ci_open, c0=c0, c1=c1, kind=kind)
    tol = 1e-6
    fam = meta["family"].to_numpy()
    summ = {}
    for f in sorted(set(fam)):
        s_ = fam == f
        ok1 = (cmp_["net1_maxabs"][s_] < tol) & (cmp_["net1_nanmismatch"][s_] == 0)
        ok0 = (cmp_["net0_maxabs"][s_] < tol) & (cmp_["net0_nanmismatch"][s_] == 0)
        dsr_ = np.abs(cmp_["net1_sr_mine"][s_] - cmp_["net1_sr_p2"][s_])
        worst = int(np.nanargmax(np.where(np.isfinite(cmp_["net1_maxabs"][s_]), cmp_["net1_maxabs"][s_], -1)))
        summ[f] = {"n": int(s_.sum()), "n_exact_match_lag1_net": int(ok1.sum()), "n_exact_match_lag0_net": int(ok0.sum()),
                   "n_first_date_match": int(first_ok[s_].sum()),
                   "max_abs_diff_net_lag1": float(np.nanmax(cmp_["net1_maxabs"][s_])),
                   "max_abs_diff_gross_lag1": float(np.nanmax(cmp_["gross1_maxabs"][s_])),
                   "max_abs_diff_net_lag0": float(np.nanmax(cmp_["net0_maxabs"][s_])),
                   "nan_pattern_mismatch_days_lag1": int(np.nansum(cmp_["net1_nanmismatch"][s_])),
                   "max_abs_sharpe_diff_2008_2026": float(np.nanmax(dsr_)) if np.isfinite(dsr_).any() else None,
                   "worst_candidate": str(meta["id"].to_numpy()[s_][worst])}
    bad = np.flatnonzero(~((cmp_["net1_maxabs"] < tol) & (cmp_["net1_nanmismatch"] == 0)))
    res = {"tolerance_abs": tol, "by_family": summ, "n_candidates": N,
           "n_exact_match_lag1": int(N - len(bad)),
           "mismatched_candidates_lag1": [{"id": meta["id"][c], "max_abs": cmp_["net1_maxabs"][c],
                                           "nan_mismatch": cmp_["net1_nanmismatch"][c],
                                           "days_gt_1e6": cmp_["net1_ndays_gt1e6"][c]} for c in bad[:40]],
           "position_columns": {"close": int(pc), "open": int(po)},
           "n_instruments_used": int(len({t for s in meta["instruments"] for t in s.split(";")})),
           "n_instruments_universe": len(D["tick"])}
    np.savez(VC / "my_lib_cmp.npz", **cmp_)
    del p2net, p2gross
    gc.collect()
    log(f"rebuild: {res['n_exact_match_lag1']}/{N} candidates match P2 (lag-1 net, tol {tol})")
    return res


# ================================================================================================ C. meta engine
def lib_handle(name: str, D: dict) -> dict:
    """Candidate-major (N, T) daily arrays + position arrays of a library: 'P2' (P2's own cache, lag 1), 'P2lag0'
    (P2's same-close version) or 'mine' (stage-B rebuild, lag 1)."""
    meta = pd.read_csv(CLEAN / "p2_library_meta.csv")
    inst = pd.read_csv(P2C / "instruments.csv")
    assert list(inst["ticker"]) == D["tick"], "instrument order differs from P2"
    h = {"name": name, "meta": meta, "N": len(meta), "ids": meta["id"].to_numpy(), "fam": meta["family"].to_numpy()}
    if name in ("P2", "P2lag0"):
        lg = "1" if name == "P2" else "0"
        for q in ("net", "gross", "chi", "clo", "bor"):
            h[q] = np.load(P2C / f"lib_{q}{lg}.npy", mmap_mode="r")
        h["posC"] = np.load(P2C / f"pos_close_lag{lg}.npy", mmap_mode="r")
        h["posA"] = np.load(P2C / f"pos_openA_lag{lg}.npy", mmap_mode="r")
        h["posB"] = np.load(P2C / f"pos_openB_lag{lg}.npy", mmap_mode="r")
        h["ci_close"] = np.load(P2C / "col_instr_close.npy").astype(np.int64)
        h["ci_open"] = np.load(P2C / "col_instr_open.npy").astype(np.int64)
        h["c0"] = meta["col_start"].to_numpy().astype(np.int64)
        h["c1"] = meta["col_end"].to_numpy().astype(np.int64)
        h["kind"] = (meta["kind"] == "open").to_numpy().astype(np.int64)
    else:
        for q in ("net", "gross", "chi", "clo", "bor"):
            h[q] = np.load(VC / f"my_{q}1.npy", mmap_mode="r")
        h["posC"] = np.load(VC / "my_posC1.npy", mmap_mode="r")
        h["posA"] = np.load(VC / "my_posA1.npy", mmap_mode="r")
        h["posB"] = np.load(VC / "my_posB1.npy", mmap_mode="r")
        ix = np.load(VC / "my_lib_index.npz")
        for k in ("ci_close", "ci_open", "c0", "c1", "kind"):
            h[k] = ix[k].astype(np.int64)
    instr = meta["instruments"].astype(str).str.split(";")
    h["is_crypto"] = instr.apply(lambda l_: any(t in CRYPTO for t in l_)).to_numpy()
    h["has_sol"] = instr.apply(lambda l_: "SOL-USD" in l_).to_numpy()
    fdate = {t: D["cal"][D["first"][j]] if D["first"][j] >= 0 else pd.Timestamp("2100-01-01")
             for t, j in D["ix"].items()}
    h["listed_by_2007"] = instr.apply(lambda l_: all(fdate[t] < pd.Timestamp("2008-01-01") for t in l_)).to_numpy()
    h["close_based"] = (meta["kind"] == "close").to_numpy()
    h["nonlev_noncrypto"] = instr.apply(lambda l_: all(D["cat"][t] == "etf" and t not in CRYPTO for t in l_)).to_numpy()
    return h


def trailing(X, end_idx: np.ndarray, windows, N: int | None = None, f=None, chunk: int = 256) -> dict:
    """Stats of each candidate's daily series over the window ending at (and including) end_idx: mean, sd (ddof 1),
    number of finite days, number of finite non-zero days.  X (N, T) candidate-major, or f(a, b) -> (b-a, T)."""
    N = X.shape[0] if X is not None else N
    ne = len(end_idx)
    out = {W: {k: np.full((ne, N), np.nan, np.float32) for k in ("mean", "std", "n", "nnz")} for W in windows}
    hi = end_idx + 1
    path = X.filename if isinstance(X, np.memmap) else None
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        if f is not None:
            x = f(a, b)
        elif path is not None:
            mm_ = np.load(path, mmap_mode="r")
            x = np.array(mm_[a:b], dtype=np.float64)
            del mm_
        else:
            x = np.asarray(X[a:b], dtype=np.float64)
        fin = np.isfinite(x)
        x0 = np.where(fin, x, 0.0)
        z = np.zeros((b - a, 1))
        c1 = np.hstack([z, np.cumsum(x0, 1)])
        c2 = np.hstack([z, np.cumsum(x0 * x0, 1)])
        cn = np.hstack([z, np.cumsum(fin, 1)])
        cz = np.hstack([z, np.cumsum(fin & (x0 != 0), 1)])
        for W in windows:
            lo = np.zeros_like(hi) if W == "exp" else hi - W
            valid = lo >= 0
            lo = np.maximum(lo, 0)
            n = cn[:, hi] - cn[:, lo]
            s1 = c1[:, hi] - c1[:, lo]
            s2 = c2[:, hi] - c2[:, lo]
            with np.errstate(invalid="ignore", divide="ignore"):
                mu = s1 / n
                sd = np.sqrt(np.maximum((s2 - n * mu * mu) / (n - 1), 0.0))
            out[W]["mean"][:, a:b] = mu.T
            out[W]["std"][:, a:b] = sd.T
            out[W]["n"][:, a:b] = np.where(valid[None, :], n, 0).T
            out[W]["nnz"][:, a:b] = (cz[:, hi] - cz[:, lo]).T
        del x, fin, x0, c1, c2, cn, cz
    return out


def elig(st: dict, W) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Eligible = full window of finite days (expanding: >= 126), >= 5 non-zero days, sd > 0.
    Returns (eligible, annualised Sharpe, t-stat, daily sd)."""
    need = (st["n"] >= 126) if W == "exp" else (st["n"] == W)
    el = need & (st["nnz"] >= 5) & (st["std"] > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        sr = np.where(el, st["mean"] / st["std"] * np.sqrt(252), np.nan)
        tt = np.where(el, st["mean"] / st["std"] * np.sqrt(st["n"]), np.nan)
    return el, sr, tt, st["std"].astype(np.float64)


def capped_ivol(sd: np.ndarray, cap: float = 0.25) -> np.ndarray:
    """Water-filling: w_i = min(cap, s / sd_i) with sum 1 (cap raised to 1/n when n < 1/cap)."""
    v = 1.0 / np.asarray(sd, float)
    n = len(v)
    cap = max(cap, 1.0 / n)
    order = np.argsort(-v, kind="stable")
    vs = v[order]
    s = 1.0 / vs.sum()
    mcap = 0
    for mcap in range(n):
        s = (1.0 - mcap * cap) / vs[mcap:].sum()
        if vs[mcap] * s <= cap + 1e-12:
            break
    ws = np.minimum(vs * s, cap)
    ws[:mcap] = cap
    w = np.empty(n)
    w[order] = ws
    return w / w.sum()


def make_books(score, el, sd, k, weight="ivol", rng=None, restrict=None, t_stat=None, m_from=0, dedup=None,
               tie="index"):
    """Per month-end: (candidate ids, weights).  Top-k by score; exact ties broken by candidate index (tie='index') or
    by numpy's argpartition as in P2 (tie='argpartition', arbitrary among exact ties)."""
    nme, N = score.shape
    books = []
    for m in range(nme):
        if m < m_from:
            books.append((np.zeros(0, np.int64), np.zeros(0)))
            continue
        ok = el[m] if restrict is None else (el[m] & restrict)
        e = np.flatnonzero(ok)
        if len(e) == 0:
            books.append((np.zeros(0, np.int64), np.zeros(0)))
            continue
        if rng is not None:
            sel = np.sort(rng.choice(e, size=min(k, len(e)), replace=False))
        elif k == "t2":
            sel = e[t_stat[m, e] > 2.0]
        elif tie == "argpartition" and dedup is None:
            s_ = np.nan_to_num(score[m, e], nan=-np.inf)
            kk = min(k, len(e))
            sel = e[np.argpartition(-s_, kk - 1)[:kk]]
        else:
            o = np.lexsort((e, -score[m, e]))
            sel = e[o[:k]] if dedup is None else dedup(m, e[o])
        if len(sel) == 0:
            books.append((np.zeros(0, np.int64), np.zeros(0)))
            continue
        w = capped_ivol(sd[m, sel]) if weight == "ivol" else np.full(len(sel), 1.0 / len(sel))
        books.append((sel.astype(np.int64), w))
    return books


def make_plan(books, Hm: int, me_idx: np.ndarray, T: int, m_from: int = 0) -> list:
    """Book formed at month-end m is held from the next day over Hm months; each holding month combines the last Hm
    books with equal weights (an empty book is cash)."""
    plan = []
    nme = len(me_idx)
    for j in range(m_from + 1, nme + 1):
        d0 = me_idx[j - 1] + 1
        d1 = me_idx[j] + 1 if j < nme else T
        if d0 >= d1:
            continue
        srcs = list(range(max(m_from, j - Hm), j))
        acc = {}
        for m in srcs:
            for c, a in zip(*books[m]):
                acc[int(c)] = acc.get(int(c), 0.0) + a / len(srcs)
        ids = np.array(sorted(acc), np.int64)
        plan.append((d0, d1, ids, np.array([acc[c] for c in ids])))
    return plan


def run_meta(h: dict, plan: list, D: dict, cost: str = "hi", crypto_etf_borrow_5: bool = False, check_gross=False):
    """Constant-mix meta book: gross = sum alpha_c gross_c; instrument-level net positions; trades vs drifted positions
    at the close (+ open legs of open-based candidates); one-way shared-table cost per trade; borrow on net overnight
    shorts.  Also the un-netted candidate-level net (sum alpha_c net_c)."""
    T, n = D["T"], len(D["tick"])
    Rz, RF = D["Rz"], D["RF"]
    cvec = {"hi": D["c_hi"], "lo": D["c_lo"], "2x": 2 * D["c_hi"]}[cost]
    bvec = D["bw"].copy()
    if crypto_etf_borrow_5:
        bvec = np.array([borrow_rate(D["cat"][t], t, True) for t in D["tick"]])
    G = np.zeros(T)
    NAIVE = np.zeros(T)
    NCOST = np.zeros(T)
    PC = np.zeros((T, n))
    PA = np.zeros((T, n))
    PB = np.zeros((T, n))
    active = np.zeros(T, bool)
    boundary = np.zeros(T, bool)
    nbad = 0
    kind, c0, c1 = h["kind"], h["c0"], h["c1"]
    for d0, d1, ids, al in plan:
        active[d0:d1] = True
        boundary[d0] = True
        if len(ids) == 0:
            continue
        g = np.asarray(h["gross"][ids, d0:d1], np.float64)
        nbad += int(np.isnan(g).sum())
        G[d0:d1] += al @ np.nan_to_num(g)
        ch = np.asarray(h["chi"][ids, d0:d1], np.float64)
        bo = np.asarray(h["bor"][ids, d0:d1], np.float64)
        cmult = {"hi": 1.0, "2x": 2.0, "lo": None}[cost]
        if cost == "lo":
            ch = np.asarray(h["clo"][ids, d0:d1], np.float64)
            cmult = 1.0
        NCOST[d0:d1] += np.abs(al) @ np.nan_to_num(ch * cmult)
        NAIVE[d0:d1] += al @ np.nan_to_num(g - ch * cmult - bo)
        for kk, P_list in ((0, (PC,)), (1, (PA, PB))):
            sel = kind[ids] == kk
            if not sel.any():
                continue
            ii, aa = ids[sel], al[sel]
            lens = c1[ii] - c0[ii]
            cols = np.concatenate([np.arange(c0[c], c1[c]) for c in ii])
            acol = np.repeat(aa, lens)
            inst = (h["ci_close"] if kk == 0 else h["ci_open"])[cols]
            o = np.argsort(inst, kind="stable")
            inst_s = inst[o]
            starts = np.r_[0, np.flatnonzero(np.diff(inst_s)) + 1]
            srcs = (h["posC"],) if kk == 0 else (h["posA"], h["posB"])
            for P, src in zip(P_list, srcs):
                blk = np.nan_to_num(np.asarray(src[cols, d0:d1], np.float64)) * acol[:, None]
                P[d0:d1, inst_s[starts]] += np.add.reduceat(blk[o], starts, axis=0).T
    Gt = RF + G
    drift = np.zeros_like(PC)
    drift[1:] = PC[:-1] * (1.0 + Rz[:-1]) / np.maximum(1.0 + Gt[:-1], 0.05)[:, None]
    dclose = PC - drift
    dclose[1:] += PA[1:] - PB[:-1]
    dclose[0] += PA[0]
    dopen = PB - PA
    cst = np.abs(dclose) @ cvec + np.abs(dopen) @ cvec
    bor = np.maximum(-(PC + PA), 0.0) @ bvec / 252.0
    to = np.abs(dclose).sum(1) + np.abs(dopen).sum(1)
    res = {"net": np.where(active, G - cst - bor, np.nan), "gross": np.where(active, G, np.nan),
           "naive": np.where(active, NAIVE, np.nan), "cost": np.where(active, cst, np.nan),
           "borrow": np.where(active, bor, np.nan), "to": np.where(active, to, np.nan),
           "ncost": np.where(active, NCOST, np.nan), "boundary": boundary, "active": active, "nbad": nbad,
           "gross_expo": np.where(active, np.abs(PC + PA).sum(1), np.nan),
           "short_expo": np.where(active, np.maximum(-(PC + PA), 0).sum(1), np.nan)}
    if check_gross:
        RONz, RIDz = np.nan_to_num(D["RON"]), np.nan_to_num(D["RID"])
        gpos = (PC * (Rz - RF[:, None])).sum(1) + (PA * (RONz - 0.5 * RF[:, None])).sum(1) + \
               (PB * (RIDz - 0.5 * RF[:, None])).sum(1)
        res["gross_from_positions_max_abs_diff"] = float(np.nanmax(np.abs(np.where(active, gpos - G, np.nan))))
        res["PC"] = PC
    return res


def summarize(o: dict, D: dict) -> dict:
    cal = D["cal"]
    ev = (cal >= pd.Timestamp(EVAL[0])) & (cal <= pd.Timestamp(EVAL[1]))
    r = perf(o["net"][ev], cal[ev])
    r.update({"sharpe_gross": sharpe(o["gross"][ev]), "sharpe_naive_unnetted": sharpe(o["naive"][ev]),
              "turnover_per_year": float(np.nanmean(o["to"][ev]) * 252),
              "cost_pct_per_year": float(np.nanmean(o["cost"][ev]) * 25200),
              "borrow_pct_per_year": float(np.nanmean(o["borrow"][ev]) * 25200),
              "unnetted_cost_pct_per_year": float(np.nanmean(o["ncost"][ev]) * 25200),
              "gross_exposure_mean": float(np.nanmean(o["gross_expo"][ev])),
              "short_exposure_mean": float(np.nanmean(o["short_expo"][ev]))})
    b = o["boundary"] & ev
    r["cost_share_on_rebalance_days"] = float(np.nansum(o["cost"][b]) / np.nansum(o["cost"][ev]))
    r["by_period"] = {}
    for lab, (a, z) in PERIODS.items():
        msk = (cal >= pd.Timestamp(a)) & (cal <= pd.Timestamp(z))
        if np.isfinite(o["net"][msk]).sum() > 60:
            r["by_period"][lab] = {"sharpe_net": sharpe(o["net"][msk]), "sharpe_gross": sharpe(o["gross"][msk]),
                                   "t_nw_net": nw_t(o["net"][msk]), "mean_net_ann_pct": float(np.nanmean(o["net"][msk]) * 25200)}
    return r


PERIODS = {"design_pre2008": ("1993-01-01", "2007-12-31"), "2008_2012": ("2008-01-01", "2012-12-31"),
           "2013_2017": ("2013-01-01", "2017-12-31"), "2018_2022": ("2018-01-01", "2022-12-31"),
           "2023_2026": ("2023-01-01", "2026-12-31"), "2008_2016": ("2008-01-01", "2016-12-31"),
           "2017_2026": ("2017-01-01", "2026-12-31"), "eval_2008_2026": EVAL}


def compare_series(mine: np.ndarray, theirs: np.ndarray, D: dict) -> dict:
    cal = D["cal"]
    ev = (cal >= pd.Timestamp(EVAL[0])) & (cal <= pd.Timestamp(EVAL[1]))
    a, b = mine[ev], theirs[ev]
    ok = np.isfinite(a) & np.isfinite(b)
    return {"max_abs_diff": float(np.max(np.abs(a[ok] - b[ok]))) if ok.any() else None,
            "n_days_diff_gt_1e7": int((np.abs(a[ok] - b[ok]) > 1e-7).sum()),
            "corr": float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else None,
            "nan_mismatch": int((np.isfinite(a) != np.isfinite(b)).sum()),
            "sharpe_mine": sharpe(a), "sharpe_p2": sharpe(b)}


def stage_C(D: dict) -> dict:
    """Primary meta-strategy re-implemented on P2's library and on my rebuild; subset F1+F2+F5 on both."""
    cal, T, me = D["cal"], D["T"], D["me_idx"]
    res = {}
    hP = lib_handle("P2", D)
    hM = lib_handle("mine", D)
    N = hP["N"]
    # the parquet library file and P2's cache arrays are the same numbers
    pq = pd.read_parquet(CLEAN / "p2_library_net_d.parquet").to_numpy(dtype=np.float32)
    mx = 0.0
    for a in range(0, N, 500):
        b = min(N, a + 500)
        dd = np.abs(np.asarray(hP["net"][a:b]) - pq[:, a:b].T)
        mx = max(mx, float(np.nanmax(dd)))
    res["p2_parquet_vs_cache_net_max_abs_diff"] = mx
    del pq
    gc.collect()
    TSP = trailing(hP["net"], me, WINDOWS + ["exp"])
    log("trailing stats (P2 library) done")
    # direct (non-cumsum) check of the window statistics on a random sample
    rng = np.random.default_rng(5)
    errs = []
    for _ in range(300):
        m = int(rng.integers(100, len(me)))
        c = int(rng.integers(0, N))
        x = np.asarray(hP["net"][c, me[m] - 125:me[m] + 1], float)
        if np.isfinite(x).all():
            errs.append(abs(x.std(ddof=1) - TSP[126]["std"][m, c]) + abs(x.mean() - TSP[126]["mean"][m, c]))
    res["trailing_stats_direct_check_max_abs_err"] = float(max(errs)) if errs else None
    el, sr, tt, sd = elig(TSP[126], 126)
    books = make_books(sr, el, sd, 10, "ivol")
    plan = make_plan(books, 1, me, T)
    prim = run_meta(hP, plan, D, check_gross=True)
    if prim["nbad"]:
        raise RuntimeError(f"NaN candidate-days inside holding months: {prim['nbad']}")
    res["primary_from_P2_library"] = summarize(prim, D)
    res["primary_from_P2_library"]["gross_from_positions_max_abs_diff"] = prim["gross_from_positions_max_abs_diff"]
    md = pd.read_parquet(P2C / "meta_daily.parquet")
    assert (md.index == cal).all()
    res["primary_vs_P2_daily"] = {k: compare_series(prim[k2], md[f"primary_{k}"].to_numpy(), D)
                                  for k, k2 in (("net", "net"), ("gross", "gross"), ("naive", "naive"),
                                                ("cost", "cost"), ("borrow", "borrow"), ("turnover", "to"))}
    log(f"primary (P2 library): net SR {res['primary_from_P2_library']['sharpe']:.4f}, "
        f"vs P2 daily max diff {res['primary_vs_P2_daily']['net']['max_abs_diff']}")
    # P2's tie-breaking (argpartition among exact ties) -> exact reproduction of P2's daily series
    books_ap = make_books(sr, el, sd, 10, "ivol", tie="argpartition")
    prim_ap = run_meta(hP, make_plan(books_ap, 1, me, T), D)
    res["primary_P2_tiebreak_emulated"] = summarize(prim_ap, D)
    res["primary_P2_tiebreak_vs_P2_daily"] = {k: compare_series(prim_ap[k2], md[f"primary_{k}"].to_numpy(), D)
                                              for k, k2 in (("net", "net"), ("gross", "gross"), ("cost", "cost"),
                                                            ("borrow", "borrow"), ("turnover", "to"))}
    # exact ties at the k-th place (selection not unique): months and examples
    ties = []
    for m in range(len(me)):
        e = np.flatnonzero(el[m])
        if len(e) <= 10:
            continue
        s_ = np.sort(sr[m, e])[::-1]
        if s_[9] == s_[10]:
            ties.append(str(cal[me[m]].date()))
    res["months_with_exact_tie_at_10th_place"] = ties
    res["months_with_different_books_index_vs_argpartition_tiebreak"] = int(
        sum(not np.array_equal(np.sort(books[m][0]), np.sort(books_ap[m][0])) for m in range(len(me))))
    # selection composition, overlap, distinct instruments
    ev_m = np.flatnonzero(cal[me] >= pd.Timestamp("2007-12-01"))
    ev_m = ev_m[ev_m < len(me) - 1]
    comp = {}
    for m in ev_m:
        for c, a in zip(*books[m]):
            comp[hP["fam"][c]] = comp.get(hP["fam"][c], 0.0) + a
    tot = sum(comp.values())
    res["primary_weight_share_by_family"] = {k: v / tot for k, v in sorted(comp.items())}
    ov = [len(set(books[m - 1][0]) & set(books[m][0])) / len(books[m][0]) for m in ev_m[1:]]
    res["primary_mean_overlap_with_previous_month"] = float(np.mean(ov))
    cw = sum(a for m in ev_m for c, a in zip(*books[m]) if hP["is_crypto"][c])
    res["primary_crypto_weight_share"] = float(cw / len(ev_m))
    res["primary_crypto_count_share"] = float(sum(hP["is_crypto"][c] for m in ev_m for c in books[m][0]) /
                                              sum(len(books[m][0]) for m in ev_m))
    # the same rule on my rebuilt library
    TSM = trailing(hM["net"], me, [126])
    elM, srM, ttM, sdM = elig(TSM[126], 126)
    booksM = make_books(srM, elM, sdM, 10, "ivol")
    same_books = int(sum(np.array_equal(np.sort(booksM[m][0]), np.sort(books[m][0])) for m in range(len(me))))
    primM = run_meta(hM, make_plan(booksM, 1, me, T), D)
    res["primary_from_my_library"] = summarize(primM, D)
    res["primary_from_my_library"]["months_with_identical_selection"] = same_books
    res["primary_from_my_library"]["n_months"] = len(me)
    res["primary_my_library_vs_P2_daily_net"] = compare_series(primM["net"], md["primary_net"].to_numpy(), D)
    log(f"primary (my library): net SR {res['primary_from_my_library']['sharpe']:.4f}; identical books "
        f"{same_books}/{len(me)}")
    # subset F1 + F2 + F5 (the families required to be rebuilt) on both libraries
    sub = np.isin(hP["fam"], ["F1", "F2", "F5"])
    bs = {}
    for lab, h, (e_, s_, d_) in (("P2_library", hP, (el, sr, sd)), ("my_library", hM, (elM, srM, sdM))):
        bk = make_books(s_, e_, d_, 10, "ivol", restrict=sub)
        o = run_meta(h, make_plan(bk, 1, me, T), D)
        res[f"subset_F1F2F5_primary_{lab}"] = summarize(o, D)
        bs[lab] = o["net"]
    res["subset_F1F2F5_mine_vs_P2_daily_net"] = compare_series(bs["my_library"], bs["P2_library"], D)
    # family contributions to the primary's gross return by period (what drove 2008 and the design period)
    contrib = {}
    yr = cal.year.to_numpy()
    famc = {f_: np.zeros(T) for f_ in sorted(set(hP["fam"]))}
    for d0, d1, ids, al in plan:
        if len(ids) == 0:
            continue
        g = np.nan_to_num(np.asarray(hP["gross"][ids, d0:d1], np.float64))
        for f_ in famc:
            s_ = hP["fam"][ids] == f_
            if s_.any():
                famc[f_][d0:d1] += al[s_] @ g[s_]
    for lab, msk in (("design_pre2008", cal < pd.Timestamp("2008-01-01")), ("year_2008", yr == 2008),
                     ("2009_2026", (cal >= pd.Timestamp("2009-01-01")) & (cal <= pd.Timestamp(EVAL[1]))),
                     ("year_2021", yr == 2021)):
        contrib[lab] = {f_: float(v[msk].sum() * 100) for f_, v in famc.items()}
        contrib[lab]["total_gross_pct"] = float(sum(v[msk].sum() for v in famc.values()) * 100)
    res["primary_gross_contribution_pct_by_family"] = contrib
    NV["meta_primary_replications"] = 2
    NV["meta_subset_F1F2F5_primary"] = 1
    del TSM, hM
    gc.collect()
    return {"res": res, "hP": hP, "TSP": TSP, "prim": prim, "books": books, "md": md,
            "el": el, "sr": sr, "tt": tt, "sd": sd}


# ================================================================================================ D. attacks
def benchmarks(D: dict) -> dict:
    T, Rz, RF, ix, me = D["T"], D["Rz"], D["RF"], D["ix"], D["me_idx"]
    spy = np.where(np.arange(T) >= 1, Rz[:, ix["SPY"]] - RF, np.nan)
    ief = D["R"][:, ix["IEF"]] - RF
    b6040 = np.full(T, np.nan)
    w = None
    reset_days = set((me + 1).tolist())
    for d in range(T):
        if not np.isfinite(ief[d]):
            continue
        if w is None or d in reset_days:
            w = np.array([0.6, 0.4])
        r = np.array([spy[d], ief[d]])
        b6040[d] = w @ r
        w = w * (1 + r + RF[d]) / (1 + RF[d] + b6040[d])
    return {"spy": spy, "6040": b6040}


def stage_D(D: dict, C: dict) -> dict:
    cal, T, me = D["cal"], D["T"], D["me_idx"]
    hP, TSP, md = C["hP"], C["TSP"], C["md"]
    el, sr, tt, sd = C["el"], C["sr"], C["tt"], C["sd"]
    N = hP["N"]
    ev = (cal >= pd.Timestamp(EVAL[0])) & (cal <= pd.Timestamp(EVAL[1]))
    m07 = int(np.flatnonzero(cal[me] <= pd.Timestamp("2007-11-30"))[-1])       # formation for Dec 2007
    res = {}

    def run_b(books, Hm=1, h=hP, m_from=m07, **kw):
        return run_meta(h, make_plan(books, Hm, me, T, m_from), D, **kw)

    def sr_eval(x):
        return sharpe(np.asarray(x)[ev])

    prim_net = C["prim"]["net"]
    # ------------------------------------------------------------------ benchmarks
    B = benchmarks(D)
    res["benchmarks"] = {"spy": perf(B["spy"][ev], cal[ev]), "60_40": perf(B["6040"][ev], cal[ev]),
                         "spy_vs_P2_daily": compare_series(B["spy"], md["base_d_spy_buy_hold"].to_numpy(), D),
                         "60_40_vs_P2_daily": compare_series(B["6040"], md["base_e_60_40_spy_ief"].to_numpy(), D)}
    log(f"benchmarks: SPY {res['benchmarks']['spy']['sharpe']:.3f}, 60/40 {res['benchmarks']['60_40']['sharpe']:.3f}")
    # ------------------------------------------------------------------ D1 look-ahead timing placebo
    tim = {}
    for lab, endi in (("selection_through_t_minus_1", np.maximum(me - 1, 0)),
                      ("selection_through_t_plus_1_LOOKAHEAD", np.minimum(me + 1, T - 1)),
                      ("selection_on_holding_month_ORACLE", np.r_[me[1:], T - 1])):
        st_ = trailing(hP["net"], endi, [126])[126]
        e_, s_, t_, d_ = elig(st_, 126)
        o = run_b(make_books(s_, e_, d_, 10, "ivol", m_from=m07))
        tim[lab] = {"sharpe_net": sr_eval(o["net"]), "sharpe_gross": sr_eval(o["gross"]), "t_nw": nw_t(o["net"][ev])}
    tim["primary_selection_through_t"] = {"sharpe_net": sr_eval(prim_net), "sharpe_gross": sr_eval(C["prim"]["gross"])}
    tim["first_holding_day_is_day_after_month_end"] = True
    res["timing_placebo"] = tim
    NV["timing_placebos"] = 3
    log(f"timing placebo: {tim}")
    # ------------------------------------------------------------------ D2 costs (LOW, 2x HIGH, same-close)
    cst = {}

    def rows(q, a, b):
        mm_ = np.load(hP[q].filename, mmap_mode="r")
        x = np.array(mm_[a:b], dtype=np.float64)
        del mm_
        return x

    def fnet(kind_):
        def f(a, b):
            g = rows("gross", a, b)
            bo = rows("bor", a, b)
            if kind_ == "lo":
                return g - rows("clo", a, b) - bo
            if kind_ == "2x":
                return g - 2 * rows("chi", a, b) - bo
            return g
        return f

    for lab, kk in (("cost_low", "lo"), ("cost_2x_high", "2x")):
        st_ = trailing(None, me, [126], N=N, f=fnet(kk))[126]
        e_, s_, t_, d_ = elig(st_, 126)
        o = run_meta(hP, make_plan(make_books(s_, e_, d_, 10, "ivol"), 1, me, T), D, cost=kk)
        cst[lab] = summarize(o, D)
    hP0 = lib_handle("P2lag0", D)
    st0 = trailing(hP0["net"], me, [126])[126]
    e0, s0, t0, d0_ = elig(st0, 126)
    o = run_meta(hP0, make_plan(make_books(s0, e0, d0_, 10, "ivol"), 1, me, T), D)
    cst["same_close_lag0"] = summarize(o, D)
    cst["robustness_P2_series_check"] = {
        "lag0": compare_series(o["net"], md["rob_lag0"].to_numpy(), D)}
    pr = summarize(C["prim"], D)
    cst["primary_cost_decomposition"] = {
        "netted_cost_pct_per_year": pr["cost_pct_per_year"], "borrow_pct_per_year": pr["borrow_pct_per_year"],
        "unnetted_candidate_cost_pct_per_year": pr["unnetted_cost_pct_per_year"],
        "cost_share_on_rebalance_days": pr["cost_share_on_rebalance_days"],
        "turnover_per_year": pr["turnover_per_year"], "gross_exposure_mean": pr["gross_exposure_mean"],
        "short_exposure_mean": pr["short_exposure_mean"],
        "gross_from_positions_vs_candidate_gross_max_abs_diff": C["res"]["primary_from_P2_library"][
            "gross_from_positions_max_abs_diff"],
        "note": "gross is the weighted sum of candidate GROSS returns and equals the position-implied gross, so no cost "
                "is inside it; net = gross - netted meta cost - meta borrow (no double counting); the un-netted "
                "candidate-level cost omits month-end switching trades"}
    res["costs"] = cst
    NV["cost_variants_low_2x_lag0"] = 3
    log(f"costs: LOW {cst['cost_low']['sharpe']:.3f}, 2x {cst['cost_2x_high']['sharpe']:.3f}, "
        f"lag0 {cst['same_close_lag0']['sharpe']:.3f}")
    del hP0, st0
    gc.collect()
    # ------------------------------------------------------------------ D3 borrow
    books_p = make_books(sr, el, sd, 10, "ivol", m_from=0)
    o5 = run_meta(hP, make_plan(books_p, 1, me, T), D, crypto_etf_borrow_5=True)
    res["borrow"] = {"primary_crypto_etf_short_borrow_5pct": summarize(o5, D),
                     "primary_borrow_pct_per_year": pr["borrow_pct_per_year"],
                     "short_exposure_mean": pr["short_exposure_mean"]}
    NV["borrow_variants"] = 1
    # ------------------------------------------------------------------ D4 hindsight in the instrument universe
    hind = {}
    for lab, mask in (("exclude_all_crypto", ~hP["is_crypto"]), ("exclude_SOL", ~hP["has_sol"]),
                      ("instruments_listed_before_2008_only", hP["listed_by_2007"]),
                      ("unlevered_noncrypto_ETFs_only", hP["nonlev_noncrypto"]),
                      ("exclude_open_based", hP["close_based"])):
        o = run_meta(hP, make_plan(make_books(sr, el, sd, 10, "ivol", restrict=mask), 1, me, T), D)
        s_ = summarize(o, D)
        hind[lab] = {"sharpe_net": s_["sharpe"], "sharpe_gross": s_["sharpe_gross"], "t_nw": s_["t_nw"],
                     "n_candidates_allowed": int(mask.sum()),
                     "sharpe_2008_2016": s_["by_period"]["2008_2016"]["sharpe_net"],
                     "sharpe_2017_2026": s_["by_period"]["2017_2026"]["sharpe_net"],
                     "sharpe_design_pre2008": s_["by_period"].get("design_pre2008", {}).get("sharpe_net")}
    res["hindsight"] = hind
    NV["hindsight_universe_variants"] = 5
    log(f"hindsight: { {k: round(v['sharpe_net'], 3) for k, v in hind.items()} }")
    # ------------------------------------------------------------------ D5 near-duplicate candidates
    ev_m = [m for m in range(m07 + 1, len(me) - 1)]
    pr_, mc_, n9_, nid_, ninst_ = [], [], [], [], []
    for m in ev_m:
        ids = books_p[m][0]
        X = np.asarray(hP["net"][ids, me[m] - 125:me[m] + 1], np.float64)
        Cm = np.corrcoef(X)
        lam = np.clip(np.linalg.eigvalsh(Cm), 0, None)
        pr_.append(lam.sum() ** 2 / (lam ** 2).sum())
        iu = np.triu_indices(len(ids), 1)
        mc_.append(Cm[iu].mean())
        n9_.append(int((Cm[iu] > 0.9).sum()))
        nid_.append(int((Cm[iu] > 0.999999).sum()))
        ninst_.append(len({t for c in ids for t in hP["meta"]["instruments"].iloc[c].split(";")}))
    dup = {"mean_effective_number_of_bets_participation_ratio": float(np.mean(pr_)),
           "median_effective_number_of_bets": float(np.median(pr_)),
           "mean_pairwise_trailing_corr": float(np.mean(mc_)),
           "mean_pairs_corr_gt_0_9_per_book": float(np.mean(n9_)),
           "months_with_a_pair_identical_over_window": int(sum(x > 0 for x in nid_)),
           "mean_distinct_instruments_per_book": float(np.mean(ninst_)), "n_books": len(ev_m)}

    def dedup_fn(thr, k=10, pool=300):
        def f(m, order):
            cand = order[:pool]
            X = np.asarray(hP["net"][cand, me[m] - 125:me[m] + 1], np.float64)
            Cm = np.corrcoef(X)
            sel = []
            for i in range(len(cand)):
                if all(Cm[i, j] <= thr for j in sel):
                    sel.append(i)
                if len(sel) == k:
                    break
            return cand[np.array(sel, np.int64)]
        return f

    for thr in (0.7, 0.9):
        bk = make_books(sr, el, sd, 10, "ivol", m_from=m07, dedup=dedup_fn(thr))
        o = run_b(bk)
        s_ = summarize(o, D)
        dup[f"dedup_corr_le_{thr}_top10"] = {"sharpe_net": s_["sharpe"], "sharpe_gross": s_["sharpe_gross"],
                                             "t_nw": s_["t_nw"], "cost_pct_per_year": s_["cost_pct_per_year"],
                                             "sharpe_2008_2016": s_["by_period"]["2008_2016"]["sharpe_net"],
                                             "sharpe_2017_2026": s_["by_period"]["2017_2026"]["sharpe_net"]}
    res["near_duplicates"] = dup
    NV["dedup_variants"] = 2
    log(f"near duplicates: {dup}")
    # ------------------------------------------------------------------ baselines with my engine
    base = {}
    bser = {}
    books_a = [(np.flatnonzero(el[m]), np.full(int(el[m].sum()), 1.0 / max(int(el[m].sum()), 1))) for m in range(len(me))]
    o = run_b(books_a)
    base["equal_weight_all"] = summarize(o, D)
    bser["ew"] = o["net"]
    books_a3 = []
    for m in range(len(me)):
        e_ = np.flatnonzero(el[m] & ~hP["is_crypto"])
        books_a3.append((e_, np.full(len(e_), 1.0 / max(len(e_), 1))))
    base["equal_weight_all_ex_crypto"] = summarize(run_b(books_a3), D)
    ex_, sx_, tx_, dx_ = elig(TSP["exp"], "exp")
    o = run_b(make_books(sx_, ex_, dx_, 10, "ivol", m_from=m07))
    base["expanding_top10"] = summarize(o, D)
    bser["exp"] = o["net"]
    base["expanding_top10_ex_crypto"] = summarize(run_b(make_books(sx_, ex_, dx_, 10, "ivol", m_from=m07,
                                                                   restrict=~hP["is_crypto"])), D)
    base["P2_series_check"] = {"ew_all": compare_series(bser["ew"], md["base_a_equal_weight_all"].to_numpy(), D),
                               "expanding": compare_series(bser["exp"], md["base_c_expanding_window_top10"].to_numpy(), D)}
    res["baselines"] = base
    NV["baselines_rerun"] = 4
    log(f"baselines: EW {base['equal_weight_all']['sharpe']:.3f}, EWxc {base['equal_weight_all_ex_crypto']['sharpe']:.3f},"
        f" exp {base['expanding_top10']['sharpe']:.3f}, expxc {base['expanding_top10_ex_crypto']['sharpe']:.3f}")
    # ------------------------------------------------------------------ inference on the primary: bootstrap, differences
    inf = {}
    X = np.column_stack([prim_net, C["prim"]["gross"], B["spy"], B["6040"], bser["ew"], bser["exp"]])
    ok = ev & np.isfinite(X).all(1)
    for blk in (6, 3):
        bs = boot_sharpe(X[ok], cal[ok], n_boot=2000, block=blk, seed=17)
        obs = [sharpe(X[ok, i]) for i in range(X.shape[1])]
        inf[f"block_{blk}"] = {
            "primary_net_ci95": ci95(bs[:, 0]), "primary_gross_ci95": ci95(bs[:, 1]),
            "p_boot_primary_net_le0": float((bs[:, 0] <= 0).mean()),
            "diff_vs_spy": obs[0] - obs[2], "diff_vs_spy_ci95": ci95(bs[:, 0] - bs[:, 2]),
            "diff_vs_60_40": obs[0] - obs[3], "diff_vs_60_40_ci95": ci95(bs[:, 0] - bs[:, 3]),
            "diff_vs_equal_weight_all": obs[0] - obs[4], "diff_vs_equal_weight_all_ci95": ci95(bs[:, 0] - bs[:, 4]),
            "diff_vs_expanding_top10": obs[0] - obs[5], "diff_vs_expanding_top10_ci95": ci95(bs[:, 0] - bs[:, 5])}
    inf["primary_net_sharpe_common_days"] = sharpe(X[ok, 0])
    inf["primary_nw_t"] = nw_t(X[ok, 0])
    res["inference_primary"] = inf
    # ------------------------------------------------------------------ D6 2008, 2020, 2022
    yrs = {}
    yr = cal.year.to_numpy()
    series = {"primary": prim_net, "spy": B["spy"], "60_40": B["6040"], "equal_weight_all": bser["ew"]}
    for lab, excl in (("all_years", []), ("ex_2008", [2008]), ("ex_2020", [2020]), ("ex_2022", [2022]),
                      ("ex_2008_2020_2022", [2008, 2020, 2022])):
        msk = ev & ~np.isin(yr, excl)
        yrs[lab] = {k: sharpe(v[msk]) for k, v in series.items()}
        Xm = np.column_stack([series[k][msk] for k in series])
        okm = np.isfinite(Xm).all(1)
        bs = boot_sharpe(Xm[okm], cal[msk][okm], n_boot=1000, block=6, seed=23)
        yrs[lab]["primary_minus_spy_ci95"] = ci95(bs[:, 0] - bs[:, 1])
        yrs[lab]["primary_minus_60_40_ci95"] = ci95(bs[:, 0] - bs[:, 2])
    yrs["year_by_year_primary_net_return_pct"] = {int(y): float(np.nansum(prim_net[ev & (yr == y)]) * 100)
                                                  for y in range(2008, 2027)}
    res["years_2008_2020_2022"] = yrs
    # ------------------------------------------------------------------ D7 random-selection null and cost-aware nulls
    rng = np.random.default_rng(20270101)
    rs, rg = [], []
    t_r = time.time()
    for b_ in range(1000):
        o = run_b(make_books(sr, el, sd, 10, "ivol", rng=rng, m_from=m07))
        rs.append(sr_eval(o["net"]))
        rg.append(sr_eval(o["gross"]))
    rs, rg = np.array(rs, float), np.array(rg, float)
    p_sr = sr_eval(prim_net)
    rnd = {"n_draws": 1000, "sharpe_net_mean": float(rs.mean()), "sharpe_net_p5_p95": [float(np.percentile(rs, 5)),
                                                                                       float(np.percentile(rs, 95))],
           "sharpe_gross_mean": float(rg.mean()), "sharpe_gross_p5_p95": [float(np.percentile(rg, 5)),
                                                                          float(np.percentile(rg, 95))],
           "primary_net_percentile": float((rs < p_sr).mean() * 100),
           "primary_gross_percentile": float((rg < sr_eval(C["prim"]["gross"])).mean() * 100),
           "runtime_s": time.time() - t_r}
    NV["random_draws"] = 1000
    log(f"random null: {rnd}")
    # trailing mean daily cost (HIGH) and trailing gross Sharpe
    stc = trailing(hP["chi"], me, [126])[126]
    cost_tr = np.where(el, stc["mean"].astype(np.float64), np.nan)
    stg = trailing(hP["gross"], me, [126])[126]
    eg_, sg_, tg_, dg_ = elig(stg, 126)
    nulls = {}
    o = run_b(make_books(-cost_tr, el, sd, 10, "ivol", m_from=m07))
    s_ = summarize(o, D)
    nulls["lowest_trailing_cost_top10"] = {"sharpe_net": s_["sharpe"], "sharpe_gross": s_["sharpe_gross"],
                                           "cost_pct_per_year": s_["cost_pct_per_year"]}
    o = run_b(make_books(sg_, eg_ & el, sd, 10, "ivol", m_from=m07))
    s_ = summarize(o, D)
    nulls["top10_by_trailing_GROSS_sharpe"] = {"sharpe_net": s_["sharpe"], "sharpe_gross": s_["sharpe_gross"],
                                               "cost_pct_per_year": s_["cost_pct_per_year"]}
    # random 10 among candidates no more expensive (trailing cost) than the primary's most expensive pick that month
    scr = np.zeros_like(el)
    for m in range(m07, len(me)):
        if len(books_p[m][0]):
            scr[m] = el[m] & (cost_tr[m] <= np.nanmax(cost_tr[m, books_p[m][0]]) + 1e-15)
    rs2, rg2 = [], []
    rng2 = np.random.default_rng(99)
    for b_ in range(300):
        o = run_b(make_books(sr, scr, sd, 10, "ivol", rng=rng2, m_from=m07))
        rs2.append(sr_eval(o["net"]))
        rg2.append(sr_eval(o["gross"]))
    rs2 = np.array(rs2, float)
    nulls["random10_cost_screened_like_primary"] = {
        "n_draws": 300, "mean_screen_size": float(scr[m07:].sum(1).mean()), "sharpe_net_mean": float(rs2.mean()),
        "sharpe_net_p5_p95": [float(np.percentile(rs2, 5)), float(np.percentile(rs2, 95))],
        "sharpe_gross_mean": float(np.mean(rg2)), "primary_net_percentile": float((rs2 < p_sr).mean() * 100)}
    rs3, rg3 = [], []
    rng3 = np.random.default_rng(123)
    dec = {}
    for m in range(m07, len(me)):
        e_ = np.flatnonzero(el[m])
        if len(e_) == 0:
            continue
        q = np.nanpercentile(cost_tr[m, e_], np.arange(10, 100, 10))
        dec[m] = (e_, np.searchsorted(q, cost_tr[m, e_], side="right"), q)
    for b_ in range(300):
        bk = []
        for m in range(len(me)):
            if m < m07 or m not in dec or len(books_p[m][0]) == 0:
                bk.append((np.zeros(0, np.int64), np.zeros(0)))
                continue
            e_, dcl, q = dec[m]
            used = set()
            sel = []
            for c in books_p[m][0]:
                dc = int(np.searchsorted(q, cost_tr[m, c], side="right"))
                pool = [x for x in e_[dcl == dc] if x not in used]
                if not pool:
                    pool = [x for x in e_ if x not in used]
                x = int(rng3.choice(pool))
                used.add(x)
                sel.append(x)
            sel = np.array(sel, np.int64)
            bk.append((sel, capped_ivol(sd[m, sel])))
        o = run_b(bk)
        rs3.append(sr_eval(o["net"]))
        rg3.append(sr_eval(o["gross"]))
    rs3 = np.array(rs3, float)
    nulls["random10_cost_decile_matched_to_primary_picks"] = {
        "n_draws": 300, "sharpe_net_mean": float(rs3.mean()),
        "sharpe_net_p5_p95": [float(np.percentile(rs3, 5)), float(np.percentile(rs3, 95))],
        "sharpe_gross_mean": float(np.mean(rg3)), "primary_net_percentile": float((rs3 < p_sr).mean() * 100),
        "primary_gross_percentile": float((np.array(rg3) < sr_eval(C["prim"]["gross"])).mean() * 100)}
    NV["cost_matched_random_draws"] = 300
    rnd["cost_aware_nulls"] = nulls
    res["random_null"] = rnd
    NV["cost_aware_null_rules"] = 2
    NV["cost_screened_random_draws"] = 300
    log(f"cost-aware nulls: {nulls}")
    # ------------------------------------------------------------------ D8 grid: independent cells, deflation
    gd = pd.read_parquet(P2C / "meta_grid_daily.parquet")
    xd = pd.read_parquet(P2C / "meta_excrypto_daily.parquet")
    p2m = json.loads((RESULTS / "P2_meta.json").read_text(encoding="utf-8"))
    G = gd.to_numpy(dtype=np.float64)
    srs = np.array([sharpe(G[ev, i]) for i in range(G.shape[1])], float)
    Wof = np.array([int(c.split("_")[0][1:]) for c in gd.columns])
    grid = {"n_cells": int(G.shape[1]), "frac_net_sr_gt0": float((srs > 0).mean()), "median": float(np.median(srs)),
            "max": float(srs.max()), "argmax": str(gd.columns[int(np.argmax(srs))]),
            "mean_by_W": {int(W): float(srs[Wof == W].mean()) for W in WINDOWS},
            "matches_P2_json_cell_sharpes_max_abs_diff": float(np.max(np.abs(
                srs - np.array([g["sharpe"] for g in p2m["grid"]], float))))}
    cells = {}
    for key, W, k, Hd, restrict in (("W21_k10_ivol_H21_noflip", 21, 10, 21, None),
                                    ("W1260_k10_ivol_H21_noflip", 1260, 10, 21, None),
                                    ("W126_k1_ivol_H126_noflip", 126, 1, 126, None),
                                    ("xc_W1260_k10_ivol_H21_noflip", 1260, 10, 21, ~hP["is_crypto"]),
                                    ("xc_W126_k1_ivol_H126_noflip", 126, 1, 126, ~hP["is_crypto"])):
        e_, s_, t_, d_ = elig(TSP[W], W)
        o = run_meta(hP, make_plan(make_books(s_, e_, d_, k, "ivol", restrict=restrict), Hd // 21, me, T), D)
        ref = (xd if key.startswith("xc_") else gd)[key].to_numpy()
        cells[key] = {"sharpe_net_mine": sr_eval(o["net"]), "sharpe_net_P2": sr_eval(ref),
                      "daily_corr_with_P2": compare_series(o["net"], ref, D)["corr"],
                      "max_dd_pct": perf(o["net"][ev], cal[ev])["max_dd_pct"],
                      "sharpe_2008_2016": sharpe(o["net"][(cal >= pd.Timestamp("2008-01-01")) &
                                                          (cal <= pd.Timestamp("2016-12-31"))]),
                      "sharpe_2017_2026": sharpe(o["net"][(cal >= pd.Timestamp("2017-01-01")) & ev])}
        if key == "W1260_k10_ivol_H21_noflip":
            Xc = np.column_stack([o["net"], B["spy"], B["6040"]])
            okc = ev & np.isfinite(Xc).all(1)
            bs = boot_sharpe(Xc[okc], cal[okc], n_boot=2000, block=6, seed=29)
            cells[key]["ci95"] = ci95(bs[:, 0])
            cells[key]["diff_vs_spy_ci95"] = ci95(bs[:, 0] - bs[:, 1])
        if key == "xc_W1260_k10_ivol_H21_noflip":
            Xc = np.column_stack([o["net"]])
            okc = ev & np.isfinite(Xc).all(1)
            cells[key]["ci95"] = ci95(boot_sharpe(Xc[okc], cal[okc], n_boot=2000, block=6, seed=31)[:, 0])
    grid["independent_cells"] = cells
    NV["grid_cells_rerun"] = len(cells)
    # deflated Sharpe with several trial counts
    okg = ev & np.isfinite(G).all(1)
    Gd = G[okg]
    srd = Gd.mean(0) / Gd.std(0, ddof=1)
    var_sr = float(np.var(srd, ddof=1))
    Cg = np.corrcoef(Gd.T)
    lam = np.sort(np.clip(np.linalg.eigvalsh(Cg), 0, None))[::-1]
    pr_g = float(lam.sum() ** 2 / (lam ** 2).sum())
    n90 = int(np.searchsorted(np.cumsum(lam) / lam.sum(), 0.90) + 1)
    n95 = int(np.searchsorted(np.cumsum(lam) / lam.sum(), 0.95) + 1)
    x_pr = prim_net[okg]
    ib = int(np.argmax(srd))
    i1260 = list(gd.columns).index("W1260_k10_ivol_H21_noflip")
    defl = {"var_daily_sr_across_cells": var_sr, "n_eff_participation_ratio": pr_g, "n_eigen_90pct": n90,
            "n_eigen_95pct": n95, "best_cell": str(gd.columns[ib])}
    for lab, ntr in (("N504", 504), ("N_eff_PR", pr_g), ("N_eigen95", n95), ("N_all_variants_5029", 5029)):
        defl[lab] = {"primary": dsr(x_pr, ntr, var_sr), "best_cell": dsr(Gd[:, ib], ntr, var_sr),
                     "W1260_k10_H21": dsr(Gd[:, i1260], ntr, var_sr)}
    grid["deflated_sharpe"] = defl
    # White reality check: best grid cell vs SPY / 60-40 (and count of unadjusted wins)
    rc = {}
    for bl, bser_ in (("spy", B["spy"]), ("60_40", B["6040"])):
        Xr = np.column_stack([G, bser_])
        okr = ev & np.isfinite(Xr).all(1)
        bs = boot_sharpe(Xr[okr], cal[okr], n_boot=2000, block=6, seed=41)
        obs = np.array([sharpe(Xr[okr, i]) for i in range(Xr.shape[1])])
        dif = obs[:-1] - obs[-1]
        bdif = bs[:, :-1] - bs[:, -1:]
        lo = np.percentile(bdif, 2.5, axis=0)
        stat = dif.max()
        null_max = (bdif - dif[None, :]).max(1)
        rc[bl] = {"n_cells_diff_gt0": int((dif > 0).sum()), "n_cells_unadjusted_ci_lower_gt0": int((lo > 0).sum()),
                  "best_diff": float(stat), "best_cell": str(gd.columns[int(np.argmax(dif))]),
                  "reality_check_p_value": float((null_max >= stat).mean())}
    grid["reality_check_vs_benchmarks"] = rc
    res["grid"] = grid
    log(f"grid: {grid['frac_net_sr_gt0']:.3f} > 0, max {grid['max']:.3f}; reality check {rc}")
    return {"res": res, "B": B, "bser": bser}


# ------------------------------------------------------------------------------------------------ D+: open prices, N_eff
class Patched:
    """Read-only (N, T) view of a library array with some candidate rows replaced (used by run_meta)."""

    def __init__(self, base, rows: dict):
        self.base, self.rows, self.shape = base, rows, base.shape

    def __getitem__(self, key):
        ids, sl = key
        out = np.array(self.base[ids, sl], dtype=np.float64)
        for i, c in enumerate(np.atleast_1d(ids)):
            r = self.rows.get(int(c))
            if r is not None:
                out[i] = r[sl]
        return out


def stage_open_and_neff(D: dict, C: dict) -> dict:
    """(1) F4 sub-rule net Sharpe by period; (2) open-based candidates rebuilt with the BROAD OPENA mask (every exact
    open == close or open == previous close print dropped) and the primary re-run; (3) library effective number of
    strategies (participation ratio of the candidate correlation matrix)."""
    cal, T, me = D["cal"], D["T"], D["me_idx"]
    hP = C["hP"]
    meta = hP["meta"]
    res = {}
    # (1) F4 rules by period
    per = {"1993_2007": ("1993-01-01", "2007-12-31"), "2008_2012": ("2008-01-01", "2012-12-31"),
           "2013_2026": ("2013-01-01", "2026-12-31")}
    f4 = {}
    rules = meta["parameters"].apply(lambda x: json.loads(x).get("rule", "")).to_numpy()
    for rule in ("ON", "ID", "GF0", "GC0", "GF1", "GC1"):
        ids = np.flatnonzero((hP["fam"] == "F4") & (rules == rule))
        f4[rule] = {}
        for lab, (a, b) in per.items():
            msk = (cal >= pd.Timestamp(a)) & (cal <= pd.Timestamp(b))
            srs = [sharpe(np.asarray(hP["net"][c, msk], float)) for c in ids]
            srs = [x for x in srs if x is not None]
            f4[rule][lab] = {"mean_net_sharpe": float(np.mean(srs)) if srs else None, "n": len(srs)}
    res["F4_mean_net_sharpe_by_rule_and_period"] = f4
    # (2) broad OPENA mask
    codes = pd.read_parquet(OPENA)
    BROAD = 1 | 2 | 4 | 8 | 16 | 32
    RONb, RIDb = D["RON"].copy(), D["RID"].copy()
    nb = 0
    for j, t in enumerate(D["tick"]):
        if t in EXTRA or D["cat"][t] == "crypto":
            continue
        bad = (codes[t].reindex(cal).fillna(0).astype(np.uint8).to_numpy() & BROAD) > 0
        nb += int((bad & np.isfinite(RONb[:, j])).sum())
        RONb[bad, j] = np.nan
        RIDb[bad, j] = np.nan
    Db = dict(D)
    Db["RON"], Db["RID"] = RONb, RIDb
    bld = Builder(Db)
    ov = {q: {} for q in ("net", "gross", "chi", "bor")}
    posA = np.array(hP["posA"], dtype=np.float32)
    posB = np.array(hP["posB"], dtype=np.float32)
    for c in np.flatnonzero(hP["kind"] == 1):
        row = meta.iloc[c]
        instr = row["instruments"].split(";")
        cols = np.array([D["ix"][t] for t in instr])
        r_ = bld.build(row["family"], row["sub"], row["kind"], instr, json.loads(row["parameters"]), 1)
        Ah, Bh = np.empty((T, len(cols))), np.empty((T, len(cols)))
        o = sim_open(np.ascontiguousarray(r_[1]), np.ascontiguousarray(r_[2]), np.ascontiguousarray(RONb[:, cols]),
                     np.ascontiguousarray(RIDb[:, cols]), D["RF"], D["c_hi"][cols], D["c_lo"][cols], D["bw"][cols],
                     Ah, Bh)
        ov["net"][int(c)] = o[:, 0] - o[:, 1] - o[:, 3]
        ov["gross"][int(c)] = o[:, 0]
        ov["chi"][int(c)] = o[:, 1]
        ov["bor"][int(c)] = o[:, 3]
        posA[hP["c0"][c]:hP["c1"][c]] = Ah.T
        posB[hP["c0"][c]:hP["c1"][c]] = Bh.T
    hB = dict(hP)
    for q in ov:
        hB[q] = Patched(hP[q], ov[q])
    hB["posA"], hB["posB"] = posA, posB

    def fnet(a, b):
        mm_ = np.load(hP["net"].filename, mmap_mode="r")
        x = np.array(mm_[a:b], dtype=np.float64)
        del mm_
        for c in range(a, b):
            if c in ov["net"]:
                x[c - a] = ov["net"][c]
        return x

    stb = trailing(None, me, [126], N=hP["N"], f=fnet)[126]
    eb, sb, tb, db = elig(stb, 126)
    ob = run_meta(hB, make_plan(make_books(sb, eb, db, 10, "ivol"), 1, me, T), D)
    sb_ = summarize(ob, D)
    f4ids = np.flatnonzero(hP["fam"] == "F4")
    pre = (cal < pd.Timestamp("2008-01-01"))
    res["broad_open_mask"] = {
        "extra_instrument_days_masked": nb,
        "primary_sharpe_net_eval": sb_["sharpe"], "primary_sharpe_gross_eval": sb_["sharpe_gross"],
        "primary_by_period": {k: v["sharpe_net"] for k, v in sb_["by_period"].items()},
        "F4_mean_net_sharpe_pre2008_primary_mask": float(np.nanmean(
            [sharpe(np.asarray(hP["net"][c, pre], float)) or np.nan for c in f4ids])),
        "F4_mean_net_sharpe_pre2008_broad_mask": float(np.nanmean(
            [sharpe(ov["net"][int(c)][pre]) or np.nan for c in f4ids]))}
    NV["broad_open_mask_primary"] = 1
    del hB, posA, posB, ov, RONb, RIDb, Db, bld
    gc.collect()
    # (3) library N_eff
    ne = {}
    for lab, (a, b) in {"2012_2026": ("2012-01-01", "2026-12-31"), "2008_2026": ("2008-01-01", "2026-12-31")}.items():
        msk = (cal >= pd.Timestamp(a)) & (cal <= pd.Timestamp(b))
        cols_ = []
        for a0 in range(0, hP["N"], 500):
            mm_ = np.load(hP["net"].filename, mmap_mode="r")
            cols_.append(np.array(mm_[a0:a0 + 500][:, msk], dtype=np.float64))
            del mm_
        X = np.vstack(cols_).T
        del cols_
        okc = np.isfinite(X).all(0) & (X.std(0) > 0)
        X = X[:, okc]
        X = (X - X.mean(0)) / X.std(0)
        Cm = X.T @ X / (X.shape[0] - 1)
        lam = np.clip(np.linalg.eigvalsh(Cm), 0, None)[::-1]
        ne[lab] = {"n_candidates": int(okc.sum()), "n_eff_participation": float(lam.sum() ** 2 / (lam ** 2).sum()),
                   "top_eigenvalue_share": float(lam[0] / lam.sum()),
                   "n_eigen_50pct": int(np.searchsorted(np.cumsum(lam) / lam.sum(), 0.5) + 1),
                   "n_eigen_90pct": int(np.searchsorted(np.cumsum(lam) / lam.sum(), 0.9) + 1),
                   "mean_abs_offdiag_corr": float((np.abs(Cm).sum() - np.trace(Cm)) / (Cm.shape[0] * (Cm.shape[0] - 1)))}
        del X, Cm
        gc.collect()
    res["library_n_eff"] = ne
    log(f"open-price checks: {res['broad_open_mask']}; N_eff {ne}")
    return res


# ================================================================================================ E. persistence
FORM = {"eval_2008_2026": ("2007-12-01", "2026-12-31"), "2008_2016": ("2007-12-01", "2016-11-30"),
        "2017_2026": ("2016-12-01", "2026-12-31"), "design_pre2008": ("1993-01-01", "2007-11-30")}
HMAX = 24
ZCAP = 6.0


def monthly_compound(path: Path, me: np.ndarray, N: int, chunk: int = 400) -> np.ndarray:
    """(n_me, N) compounded monthly returns; NaN unless the series is finite on every day of the month."""
    starts = np.r_[0, me[:-1] + 1]
    out = np.full((len(me), N), np.nan)
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        mm_ = np.load(path, mmap_mode="r")
        x = np.array(mm_[a:b], dtype=np.float64)
        del mm_
        fin = np.isfinite(x)
        cs = np.hstack([np.zeros((b - a, 1)), np.cumsum(np.log1p(np.where(fin, x, 0.0)), 1)])
        cn = np.hstack([np.zeros((b - a, 1)), np.cumsum(fin, 1)])
        full = (cn[:, me + 1] - cn[:, starts]) == (me + 1 - starts)[None, :]
        out[:, a:b] = np.where(full, np.expm1(cs[:, me + 1] - cs[:, starts]), np.nan).T
    return out


def cluster_t(x: np.ndarray, g: np.ndarray) -> dict:
    """Pooled mean, CR1 cluster-robust t (clusters g)."""
    ok = np.isfinite(x)
    x, g = x[ok], g[ok]
    n = len(x)
    if n < 20:
        return {"mean": None, "t": None, "n": int(n)}
    mu = x.mean()
    u, inv = np.unique(g, return_inverse=True)
    S = np.bincount(inv, weights=x - mu)
    G = len(u)
    se = np.sqrt((S ** 2).sum() / n ** 2 * G / max(G - 1, 1))
    return {"mean": float(mu), "t": float(mu / se) if se > 0 else None, "n": int(n), "clusters": int(G)}


def first_not_sig(ts, thr=1.96):
    for h, t in enumerate(ts):
        if t is None or not np.isfinite(t) or t < thr:
            return h + 1
    return len(ts) + 1


def stage_E(D: dict, C: dict) -> dict:
    cal, me = D["cal"], D["me_idx"]
    nme = len(me)
    hP, TSP = C["hP"], C["TSP"]
    N = hP["N"]
    med = cal[me]
    res = {}
    M = monthly_compound(Path(hP["net"].filename), me, N)
    Mg = monthly_compound(Path(hP["gross"].filename), me, N)
    log(f"monthly returns: finite share {np.isfinite(M).mean():.3f}")

    def fmask(lab):
        a, b = FORM[lab]
        return (med >= pd.Timestamp(a)) & (med <= pd.Timestamp(b))

    el, sr, tt, sd = elig(TSP[126], 126)
    # ---------------------------------------------------------------- (1) rank IC, net and gross
    stg = trailing(hP["gross"], me, [126])[126]
    elg, srg, _, _ = elig(stg, 126)
    IC = np.full((nme, HMAX), np.nan)
    ICg = np.full((nme, HMAX), np.nan)
    for m in range(nme):
        e = np.flatnonzero(el[m])
        if len(e) < 50:
            continue
        rx = sst.rankdata(sr[m, e])
        eg = np.flatnonzero(elg[m])
        rxg = sst.rankdata(srg[m, eg]) if len(eg) >= 50 else None
        for h in range(1, HMAX + 1):
            if m + h >= nme:
                break
            y = M[m + h, e]
            ok = np.isfinite(y)
            if ok.sum() >= 50:
                IC[m, h - 1] = np.corrcoef(sst.rankdata(rx[ok]), sst.rankdata(y[ok]))[0, 1]
            if rxg is not None:
                yg = Mg[m + h, eg]
                okg = np.isfinite(yg)
                if okg.sum() >= 50:
                    ICg[m, h - 1] = np.corrcoef(sst.rankdata(rxg[okg]), sst.rankdata(yg[okg]))[0, 1]
    res["rank_ic_W126"] = {lab: {"net_mean": [float(np.nanmean(IC[fmask(lab), h])) for h in range(HMAX)],
                                 "net_t_nw": [nw_t(IC[fmask(lab), h]) for h in range(HMAX)],
                                 "gross_mean": [float(np.nanmean(ICg[fmask(lab), h])) for h in range(HMAX)],
                                 "gross_t_nw": [nw_t(ICg[fmask(lab), h]) for h in range(HMAX)]}
                           for lab in FORM}
    e0 = res["rank_ic_W126"]["eval_2008_2026"]
    log(f"IC net h1 {e0['net_mean'][0]:.3f} (t {e0['net_t_nw'][0]:.1f}) h6 {e0['net_mean'][5]:.3f} h12 "
        f"{e0['net_mean'][11]:.3f} h24 {e0['net_mean'][23]:.3f}; gross h1 {e0['gross_mean'][0]:.3f} h12 "
        f"{e0['gross_mean'][11]:.3f}")
    NV["persistence_rank_ic_net_and_gross_by_h"] = 2 * HMAX
    # ---------------------------------------------------------------- (2) discovery events
    disc = {}
    nm_all = nme
    for W in WINDOWS:
        elW, srW, ttW, sdW = elig(TSP[W], W)
        sdm = sdW * np.sqrt(21)
        armed = np.zeros(N, bool)
        ev_c, ev_m = [], []
        for m in range(nme):
            t_ = ttW[m]
            fin = np.isfinite(t_)
            hit = fin & armed & (t_ > 2.0)
            ev_c.extend(np.flatnonzero(hit).tolist())
            ev_m.extend([m] * int(hit.sum()))
            armed = np.where(fin & (t_ < 1.0), True, np.where(hit, False, armed))
        ev_c, ev_m = np.array(ev_c, np.int64), np.array(ev_m, np.int64)
        zbar = np.full((nme, HMAX), np.nan)
        if W == 126:
            for m in range(nme):
                e = np.flatnonzero(elW[m])
                if len(e) == 0:
                    continue
                for h in range(1, HMAX + 1):
                    if m + h < nme:
                        zbar[m, h - 1] = np.nanmean(np.clip(M[m + h, e] / sdm[m, e], -ZCAP, ZCAP))
        disc[W] = {"n_events_total": int(len(ev_c))}
        for lab in (FORM if W == 126 else ["eval_2008_2026"]):
            fm = fmask(lab)[ev_m]
            c_, m_ = ev_c[fm], ev_m[fm]
            zs, raws, zxs, sums = [], [], [], []
            for h in range(1, HMAX + 1):
                mh = m_ + h
                k_ = mh < nme
                c2, m2, mh2 = c_[k_], m_[k_], mh[k_]
                r = M[mh2, c2]
                z = np.clip(r / sdm[m2, c2], -ZCAP, ZCAP)
                zs.append(cluster_t(z, mh2))
                if W == 126:
                    raws.append(cluster_t(r * 1e4, mh2))
                    zxs.append(cluster_t(z - zbar[m2, h - 1], mh2))
                if lab == "eval_2008_2026":
                    okz = np.isfinite(z)
                    sums.append((np.bincount(mh2[okz], weights=z[okz], minlength=nm_all),
                                 np.bincount(mh2[okz], minlength=nm_all).astype(float)))
            ent = {"n_events": int(len(c_)), "z_by_month": [{"h": i + 1, **d} for i, d in enumerate(zs)],
                   "persistence_time_months": first_not_sig([d["t"] for d in zs]),
                   "cum_z_months_1_12": float(np.nansum([d["mean"] for d in zs[:12] if d["mean"] is not None]))}
            if W == 126:
                ent["raw_bp_by_month"] = [{"h": i + 1, **d} for i, d in enumerate(raws[:12])]
                ent["z_excess_by_month"] = [{"h": i + 1, **d} for i, d in enumerate(zxs[:12])]
                ent["persistence_time_months_z_excess"] = first_not_sig([d["t"] for d in zxs])
                ent["persistence_time_months_raw"] = first_not_sig([d["t"] for d in raws])
            if sums and W == 126:
                # month-block bootstrap over realisation months: month-1 mean CI and persistence-time distribution
                Cb = boot_counts(nm_all, 1000, 6, 77)
                pts, m1 = [], []
                tb = np.zeros((1000, HMAX))
                for h, (S, n) in enumerate(sums):
                    NN = Cb @ n
                    mu = (Cb @ S) / np.maximum(NN, 1)
                    ss = Cb @ (S * S) - 2 * mu * (Cb @ (S * n)) + mu * mu * (Cb @ (n * n))
                    Gc = Cb @ (n > 0).astype(float)
                    var = ss / np.maximum(NN, 1) ** 2 * Gc / np.maximum(Gc - 1, 1)
                    tb[:, h] = mu / np.sqrt(np.maximum(var, 1e-300))
                    if h == 0:
                        m1 = mu
                pts = np.array([first_not_sig(list(tb[b])) for b in range(1000)])
                ent["month1_mean_z_boot_ci95"] = ci95(m1)
                ent["month1_sharpe_equiv_ann_boot_ci95"] = [x * np.sqrt(12) for x in ci95(m1)]
                ent["persistence_time_boot_ci95"] = ci95(pts)
                ent["persistence_time_boot_dist"] = {str(int(k)): float(v) for k, v in
                                                     pd.Series(pts).value_counts(normalize=True).sort_index().items()}
            disc[W][lab] = ent
        d0 = disc[W]["eval_2008_2026"]
        log(f"discovery W={W}: events {d0['n_events']}, z h1 {d0['z_by_month'][0]['mean']:.3f} "
            f"(t {d0['z_by_month'][0]['t']:.2f}), persistence {d0['persistence_time_months']}")
    res["discovery_events"] = disc
    NV["persistence_discovery_windows_and_units"] = len(WINDOWS) + 2
    # ---------------------------------------------------------------- (3) top decile (W=126), net and gross
    sdm = sd * np.sqrt(21)
    rows_c, rows_m = [], []
    zbar = np.full((nme, HMAX), np.nan)
    for m in range(nme):
        e = np.flatnonzero(el[m])
        if len(e) < 50:
            continue
        q = np.nanpercentile(sr[m, e], 90)
        sel = e[sr[m, e] >= q]
        rows_c.append(sel)
        rows_m.append(np.full(len(sel), m))
        for h in range(1, HMAX + 1):
            if m + h < nme:
                zbar[m, h - 1] = np.nanmean(np.clip(M[m + h, e] / sdm[m, e], -ZCAP, ZCAP))
    rc, rm = np.concatenate(rows_c), np.concatenate(rows_m)
    td = {}
    for lab in FORM:
        fm = fmask(lab)[rm]
        c_, m_ = rc[fm], rm[fm]
        z_l, zx_l, zg_l = [], [], []
        for h in range(1, HMAX + 1):
            mh = m_ + h
            k_ = mh < nme
            c2, m2, mh2 = c_[k_], m_[k_], mh[k_]
            z = np.clip(M[mh2, c2] / sdm[m2, c2], -ZCAP, ZCAP)
            z_l.append(cluster_t(z, mh2))
            zx_l.append(cluster_t(z - zbar[m2, h - 1], mh2))
            zg_l.append(cluster_t(np.clip(Mg[mh2, c2] / sdm[m2, c2], -ZCAP, ZCAP), mh2))
        td[lab] = {"z": [{"h": i + 1, **d} for i, d in enumerate(z_l)],
                   "z_excess": [{"h": i + 1, **d} for i, d in enumerate(zx_l)],
                   "z_gross": [{"h": i + 1, **d} for i, d in enumerate(zg_l)],
                   "persistence_time_months": first_not_sig([d["t"] for d in z_l]),
                   "persistence_time_months_gross": first_not_sig([d["t"] for d in zg_l])}
    res["top_decile_W126"] = td
    t0 = td["eval_2008_2026"]
    log(f"top decile: z h1 {t0['z'][0]['mean']:.3f} (t {t0['z'][0]['t']:.2f}), excess {t0['z_excess'][0]['mean']:.3f} "
        f"(t {t0['z_excess'][0]['t']:.2f}), gross z h1 {t0['z_gross'][0]['mean']:.3f} (t {t0['z_gross'][0]['t']:.2f})")
    NV["persistence_top_decile_units"] = 3
    # ---------------------------------------------------------------- (4) book age, top-10 inverse-vol (W=126)
    Rb = np.full((nme, HMAX), np.nan)
    for m in range(nme):
        e = np.flatnonzero(el[m])
        if len(e) < 10:
            continue
        sel = e[np.lexsort((e, -sr[m, e]))[:10]]
        w = capped_ivol(sd[m, sel])
        for h in range(1, HMAX + 1):
            if m + h < nme:
                Rb[m, h - 1] = np.nansum(w * M[m + h, sel])
    book = {}
    for lab in FORM:
        fm = fmask(lab)
        book[lab] = {"by_month": [{"h": h + 1, "mean_bp": float(np.nanmean(Rb[fm, h]) * 1e4),
                                   "t_nw": nw_t(Rb[fm, h])} for h in range(HMAX)]}
        book[lab]["persistence_time_months"] = first_not_sig([d["t_nw"] for d in book[lab]["by_month"]])
    res["book_age_top10_W126"] = book
    NV["persistence_book_age"] = 1
    # ---------------------------------------------------------------- (5) recent vs older record (Fama-MacBeth)
    stL, st_ = TSP[1260], TSP[126]
    elL = elig(stL, 1260)[0]
    nL, nl = stL["n"].astype(float), st_["n"].astype(float)
    mL, ml = stL["mean"].astype(float), st_["mean"].astype(float)
    vL, vl = stL["std"].astype(float) ** 2, st_["std"].astype(float) ** 2
    no = nL - nl
    with np.errstate(invalid="ignore", divide="ignore"):
        mo = (mL * nL - ml * nl) / no
        vo = ((vL * (nL - 1) + nL * mL ** 2) - (vl * (nl - 1) + nl * ml ** 2) - no * mo ** 2) / (no - 1)
        sro = mo / np.sqrt(vo)
    okc = el & elL & (vo > 0) & np.isfinite(sro)
    sdz = stL["std"].astype(float) * np.sqrt(21)

    def rz(v):
        r = sst.rankdata(v)
        return (r - r.mean()) / r.std()

    fmb = {}
    for h in (1, 3, 6, 12):
        Bm = np.full((nme, 2), np.nan)
        for m in range(nme - h):
            e = np.flatnonzero(okc[m])
            if len(e) < 50:
                continue
            y = np.clip(M[m + h, e] / sdz[m, e], -ZCAP, ZCAP)
            f_ = np.isfinite(y)
            if f_.sum() < 50:
                continue
            X = np.column_stack([np.ones(f_.sum()), rz(sr[m, e][f_]), rz(sro[m, e][f_])])
            bb = np.linalg.lstsq(X, y[f_], rcond=None)[0]
            Bm[m] = bb[1:]
        fmb[f"h{h}"] = {}
        for lab in ("eval_2008_2026", "2008_2016", "2017_2026", "design_pre2008"):
            k_ = fmask(lab) & np.isfinite(Bm[:, 0])
            if k_.sum() >= 24:
                fmb[f"h{h}"][lab] = {"recent_given_older": float(Bm[k_, 0].mean()), "t_nw": nw_t(Bm[k_, 0]),
                                     "older_given_recent": float(Bm[k_, 1].mean()), "t_nw_older": nw_t(Bm[k_, 1]),
                                     "n_months": int(k_.sum())}
    res["recent_vs_older_fama_macbeth_W126"] = fmb
    NV["persistence_fama_macbeth_h"] = 4
    log(f"FM recent|older h1 {fmb['h1']['eval_2008_2026']}, h12 {fmb['h12']['eval_2008_2026']}")
    return res


# ================================================================================================ main
# ================================================================================================ F. extras
def ols_nw(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """OLS with Newey-West (Bartlett, lag floor(4 (n/100)^(2/9))) standard errors, own implementation."""
    n = len(y)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ b
    L_ = int(np.floor(4 * (n / 100) ** (2 / 9)))
    xu = X * u[:, None]
    S = xu.T @ xu / n
    for l_ in range(1, L_ + 1):
        G_ = xu[l_:].T @ xu[:-l_] / n
        S += (1 - l_ / (L_ + 1)) * (G_ + G_.T)
    Qi = np.linalg.inv(X.T @ X / n)
    V = Qi @ S @ Qi / n
    r2 = 1 - (u @ u) / ((y - y.mean()) @ (y - y.mean()))
    return b, np.sqrt(np.diag(V)), float(r2)


def stage_F(D: dict, C: dict) -> dict:
    """(1) book-age curve of the top-10 rule for every W (P2: 'persistence 1 everywhere except W=756 / 1260 in
    2008-2016'); (2) crypto share of top-10 picks by W (P2: 'about 0.2-0.5 at W=756-1260 and expanding, about 0.06
    in the primary'); (3) primary's SPY beta / correlation and 7-factor alpha, own OLS + NW; (4) 'longer look-back is
    better' in the ex-crypto sub-grid and by subperiod (from P2's daily grid series, validated on 5 cells in D)."""
    cal, me = D["cal"], D["me_idx"]
    nme = len(me)
    hP, TSP = C["hP"], C["TSP"]
    med = cal[me]
    res = {}
    M = monthly_compound(Path(hP["net"].filename), me, hP["N"])

    def fmask(lab):
        a, b = FORM[lab]
        return (med >= pd.Timestamp(a)) & (med <= pd.Timestamp(b))

    ba = {}
    for W in WINDOWS:
        el, sr, tt, sd = elig(TSP[W], W)
        Rb = np.full((nme, HMAX), np.nan)
        for m in range(nme):
            e = np.flatnonzero(el[m])
            if len(e) < 10:
                continue
            sel = e[np.lexsort((e, -sr[m, e]))[:10]]
            w = capped_ivol(sd[m, sel])
            for h in range(1, HMAX + 1):
                if m + h < nme:
                    Rb[m, h - 1] = np.nansum(w * M[m + h, sel])
        ba[str(W)] = {}
        for lab in FORM:
            fm = fmask(lab)
            tv = [nw_t(Rb[fm, h]) for h in range(HMAX)]
            x1 = Rb[fm, 0]
            x1 = x1[np.isfinite(x1)]
            ba[str(W)][lab] = {"h1_mean_bp": float(x1.mean() * 1e4), "h1_t_nw": tv[0],
                               "h1_sharpe_ann": float(x1.mean() / x1.std(ddof=1) * np.sqrt(12)),
                               "mean_bp_h1_to_h12": float(np.nanmean(Rb[fm, :12]) * 1e4),
                               "n_months_t_gt_1_96_of_24": int(sum(1 for t in tv if t is not None and t > 1.96)),
                               "persistence_time_months": first_not_sig(tv)}
    res["book_age_top10_by_W"] = ba
    NV["extras_book_age_by_W"] = len(WINDOWS)
    log("book age by W (eval h1 bp, t, persistence): " + ", ".join(
        f"{W}: {ba[str(W)]['eval_2008_2026']['h1_mean_bp']:.1f}/{ba[str(W)]['eval_2008_2026']['h1_t_nw']:.2f}/"
        f"{ba[str(W)]['eval_2008_2026']['persistence_time_months']} (08-16 {ba[str(W)]['2008_2016']['persistence_time_months']})"
        for W in WINDOWS))
    # (2) crypto share of picks
    ev_m = np.flatnonzero(med >= pd.Timestamp("2007-12-01"))
    ev_m = ev_m[ev_m < nme - 1]
    late = ev_m[med[ev_m] >= pd.Timestamp("2016-12-01")]
    cs = {}
    for W in (126, 252, 504, 756, 1260, "exp"):
        el, sr, tt, sd = elig(TSP[W], W)
        bk = make_books(sr, el, sd, 10, "ivol")
        out_ = {}
        for lab, ms in (("eval", ev_m), ("2017_2026", late)):
            npick = sum(len(bk[m][0]) for m in ms)
            nb = sum(1 for m in ms if len(bk[m][0]))
            out_[f"count_share_{lab}"] = float(sum(hP["is_crypto"][c] for m in ms for c in bk[m][0]) / max(npick, 1))
            out_[f"weight_share_{lab}"] = float(sum(a for m in ms for c, a in zip(*bk[m]) if hP["is_crypto"][c]) /
                                                max(nb, 1))
        cs[str(W)] = out_
    res["crypto_share_of_top10_ivol_picks"] = cs
    log(f"crypto share of picks: { {k: round(v['count_share_eval'], 3) for k, v in cs.items()} }")
    # (3) factor exposure of the primary
    ev = (cal >= pd.Timestamp(EVAL[0])) & (cal <= pd.Timestamp(EVAL[1]))
    y = pd.Series(C["prim"]["net"], index=cal)[ev].dropna()
    fac = pd.read_parquet(CLEAN / "factors_d.parquet")
    cols = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]
    df = pd.concat([y.rename("y"), fac[cols]], axis=1, join="inner").dropna()
    X = np.column_stack([np.ones(len(df)), df[cols].to_numpy(float)])
    b, se, r2 = ols_nw(df["y"].to_numpy(float), X)
    spy = (D["Rz"][:, D["ix"]["SPY"]] - D["RF"])
    msk = ev & np.isfinite(C["prim"]["net"])
    bs_, _, _ = ols_nw(C["prim"]["net"][msk], np.column_stack([np.ones(msk.sum()), spy[msk]]))
    res["primary_factor_exposure"] = {
        "model": "+".join(cols), "n": int(len(df)), "alpha_ann_pct": float(b[0] * 252 * 100),
        "alpha_t_nw": float(b[0] / se[0]), "betas": {c: float(v) for c, v in zip(cols, b[1:])}, "r2": r2,
        "beta_to_spy": float(bs_[1]), "corr_to_spy": float(np.corrcoef(spy[msk], C["prim"]["net"][msk])[0, 1])}
    log(f"factor exposure: {res['primary_factor_exposure']}")
    NV["extras_factor_regressions"] = 2
    # (4) look-back length in the ex-crypto sub-grid and by subperiod (P2's daily grid series)
    gd = pd.read_parquet(P2C / "meta_grid_daily.parquet")
    xd = pd.read_parquet(P2C / "meta_excrypto_daily.parquet")
    lb = {}
    for nm_, frame in (("full_grid", gd), ("ex_crypto_subgrid", xd)):
        cols_ = list(frame.columns)
        Wof = np.array([int(c.replace("xc_", "").split("_")[0][1:]) for c in cols_])
        G = frame.to_numpy(np.float64)
        lb[nm_] = {"n_cells": len(cols_)}
        for lab, (a, b_) in (("eval_2008_2026", EVAL), ("2008_2016", ("2008-01-01", "2016-12-31")),
                             ("2017_2026", ("2017-01-01", "2026-12-31"))):
            mk = (cal >= pd.Timestamp(a)) & (cal <= pd.Timestamp(b_))
            srs = np.array([sharpe(G[mk, i]) if sharpe(G[mk, i]) is not None else np.nan for i in range(G.shape[1])])
            lb[nm_][lab] = {"mean_net_sharpe_by_W": {int(W): float(np.nanmean(srs[Wof == W])) for W in WINDOWS},
                            "spearman_W_vs_sharpe": float(sst.spearmanr(Wof, srs, nan_policy="omit")[0])}
    res["lookback_length_vs_net_sharpe"] = lb
    log(f"look-back: ex-crypto eval {lb['ex_crypto_subgrid']['eval_2008_2026']['mean_net_sharpe_by_W']}; "
        f"full 2017-26 {lb['full_grid']['2017_2026']['mean_net_sharpe_by_W']}")
    return res


def main():
    D = load_data()
    OUT["data_checks"] = D["checks"]
    if "B" in STAGES or not (VC / "my_lib_index.npz").exists():
        OUT["library_rebuild"] = rebuild_library(D)
        NV["library_candidates_rebuilt_replication_lag1_and_lag0"] = 2982
        gc.collect()
    C = None
    if "C" in STAGES:
        C = stage_C(D)
        OUT["meta_replication"] = C["res"]
        gc.collect()
    DD = None
    if "D" in STAGES and C is not None:
        DD = stage_D(D, C)
        OUT["attacks"] = DD["res"]
        gc.collect()
    if "D" in STAGES and C is not None:
        OUT["open_price_and_neff_checks"] = stage_open_and_neff(D, C)
        gc.collect()
    if "E" in STAGES and C is not None:
        OUT["persistence"] = stage_E(D, C)
        gc.collect()
    if "F" in STAGES and C is not None:
        OUT["extras"] = stage_F(D, C)
        gc.collect()
    OUT["n_variants"] = {**NV, "total": int(sum(NV.values()))}
    p = RESULTS / f"{NAME}.json"
    p.write_text(json.dumps(jclean(OUT), indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    log(f"saved {p}")


if __name__ == "__main__":
    main()
