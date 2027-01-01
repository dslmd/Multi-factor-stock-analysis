"""P2 shared helpers: data panels on the US trading calendar, the shared cost table, borrow rates, statistics.

Used by P2_library.py (candidate library), P2_meta.py (walk-forward re-selection), P2_persistence.py (how long a
freshly found strategy keeps working) and P2_summary.py.

Calendar: SPY trading days (first return 1993-02-01, last 2026-12-30).  Crypto returns are re-differenced on US days
(a Monday return holds the weekend), so a crypto position can only change at the crypto close (00:00 UTC) of a US
trading day.  All returns are decimal; strategy returns are EXCESS returns over the risk-free rate (13-week T-bill,
from ^IRX, accrued over calendar days).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402

CLEAN = ROOT / "data" / "clean"
CACHE = ROOT / "data" / "cache_P2"
CACHE.mkdir(exist_ok=True)
RESULTS = ROOT / "results"
OPENA_MASK = ROOT / "data" / "cache_OPENA" / "suspect_open.parquet"
PRIMARY_OPEN_BITS = 1 | 2 | 4 | 8          # OPENA primary suspect-open mask (see experiments/OPENA_audit_mask.py)

EVAL_START, EVAL_END = "2008-01-01", "2026-12-31"
PERIODS = {"design_pre2008": ("1993-01-01", "2007-12-31"), "2008_2012": ("2008-01-01", "2012-12-31"),
           "2013_2017": ("2013-01-01", "2017-12-31"), "2018_2022": ("2018-01-01", "2022-12-31"),
           "2023_2026": ("2023-01-01", "2026-12-31"), "2008_2016": ("2008-01-01", "2016-12-31"),
           "2017_2026": ("2017-01-01", "2026-12-31"), "eval_2008_2026": (EVAL_START, EVAL_END)}

# ----------------------------------------------------------------------------------------------- shared cost table
# copied verbatim from experiments/N2V_verify.py (table_cost and the name lists it uses)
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


def borrow_rate(cat: str) -> float:
    """Annual borrow fee on short positions: 1% non-leveraged ETFs, 5% leveraged / inverse ETFs and volatility ETPs.
    Crypto (spot) shorts are charged 5% (not in the shared rule; our conservative choice)."""
    if cat == "etf":
        return 0.01
    if cat.startswith("letf") or cat in ("vol_etp", "crypto"):
        return 0.05
    return 0.01


# ----------------------------------------------------------------------------------------------- data panels
EXTRA_ETFS = ["IYR", "IYT", "XAR", "XES", "XHE", "XME", "XPH", "XSD", "XSW", "XTL", "XTN"]   # from etf_ret_d only
TRADABLE_CATS = ("etf", "letf_index", "letf_sector", "letf_commod", "letf_rates", "vol_etp", "crypto")
UNSCHEDULED_CLOSURES = ["2001-09-11", "2001-09-12", "2001-09-13", "2001-09-14", "2004-06-11", "2007-01-02",
                        "2012-10-29", "2012-10-30", "2018-12-05", "2025-01-09"]


def load_panels(verbose: bool = True) -> dict:
    """Returns a dict of numpy panels on the SPY calendar (float64), plus metadata.

    R   total close-to-close returns (NaN before inception)      RON / RID  overnight / intraday returns with the
    RF  daily risk-free rate                                     OPENA primary suspect-open mask applied (NaN)
    PI  total-return price index (1 on the day before the first return, NaN before)
    """
    ret = pd.read_parquet(CLEAN / "y3_daily_ret.parquet")
    meta = pd.read_csv(CLEAN / "y3_meta.csv", index_col=0)
    cal = pd.DatetimeIndex(ret["SPY"].dropna().index)
    tick = [t for t in meta.index if meta.loc[t, "category"] in TRADABLE_CATS] + EXTRA_ETFS
    cat = {t: (meta.loc[t, "category"] if t in meta.index else "etf") for t in tick}
    lev = {t: (float(meta.loc[t, "leverage"]) if t in meta.index else 1.0) for t in tick}
    T, n = len(cal), len(tick)
    R = pd.DataFrame(np.nan, index=cal, columns=tick)
    y3 = [t for t in tick if t in meta.index and cat[t] != "crypto"]
    R[y3] = ret[y3].reindex(cal).to_numpy()
    etf = pd.read_parquet(CLEAN / "etf_ret_d.parquet")
    R[EXTRA_ETFS] = etf[EXTRA_ETFS].reindex(cal).to_numpy()
    adj = pd.read_parquet(CLEAN / "y3_daily_adjclose.parquet")
    for t in [t for t in tick if cat[t] == "crypto"]:
        a = adj[t].where(adj[t] > 0).reindex(cal)          # crypto close (00:00 UTC bar end) on US trading days
        R[t] = (a / a.shift(1) - 1).to_numpy()
    # overnight / intraday, masked
    ron = pd.read_parquet(CLEAN / "y3_daily_ret_on.parquet").reindex(cal)
    rid = pd.read_parquet(CLEAN / "y3_daily_ret_id.parquet").reindex(cal)
    codes = pd.read_parquet(OPENA_MASK).reindex(cal)
    RON = pd.DataFrame(np.nan, index=cal, columns=tick)
    RID = pd.DataFrame(np.nan, index=cal, columns=tick)
    y3o = [t for t in y3 if t in ron.columns]
    bad = ((codes[y3o].fillna(0).astype(np.uint8) & PRIMARY_OPEN_BITS) > 0).to_numpy()
    RON[y3o] = np.where(bad, np.nan, ron[y3o].to_numpy())
    RID[y3o] = np.where(bad, np.nan, rid[y3o].to_numpy())
    n_masked = int(bad.sum())
    # risk-free rate: 13-week T-bill (^IRX discount yield -> bond-equivalent yield, known at the previous close),
    # accrued over calendar days (weekends included).  French daily RF is rounded to 0.01%/day (+-1.3%/yr), so it
    # is not used; the IRX series matches French MONTHLY RF to 0.04%/yr on average over 1993-2026.
    irx = pd.read_parquet(CLEAN / "y3_daily_close.parquet")["^IRX"].reindex(cal).ffill().bfill() / 100
    bey = 365 * irx / (360 - 91 * irx)
    dt = pd.Series(cal, index=cal).diff().dt.days.fillna(1).to_numpy()
    rf = pd.Series((1 + bey.shift(1).bfill().to_numpy()) ** (dt / 365) - 1, index=cal)
    # price index
    Rv = R.to_numpy()
    PI = np.full((T, n), np.nan)
    first = np.full(n, -1, dtype=np.int64)
    for j in range(n):
        ok = np.where(np.isfinite(Rv[:, j]))[0]
        if len(ok) == 0:
            continue
        fv = ok[0]
        first[j] = fv
        r = np.nan_to_num(Rv[fv:, j])
        PI[fv:, j] = np.cumprod(1.0 + r)
        if fv > 0:
            PI[fv - 1, j] = 1.0
    # signal-only series
    cl = pd.read_parquet(CLEAN / "y3_daily_close.parquet")
    vix = cl["^VIX"].reindex(cal).ffill(limit=3).to_numpy()
    vix3m = cl["^VIX3M"].reindex(cal).ffill(limit=3).to_numpy()
    # BTC weekend move observable before the US open of day d: BTC close(d - 1 calendar day) / BTC close(prev US day)
    btc = adj["BTC-USD"].where(adj["BTC-USD"] > 0).dropna()
    btc_cal = btc.reindex(pd.date_range(btc.index.min(), btc.index.max(), freq="D")).ffill()
    prev_us = pd.Series(cal, index=cal).shift(1)
    btc_wk = np.full(T, np.nan)
    for k in range(1, T):
        d, p = cal[k], prev_us.iloc[k]
        if (d - p).days > 1:
            dm1 = d - pd.Timedelta(days=1)
            if p in btc_cal.index and dm1 in btc_cal.index:
                btc_wk[k] = btc_cal.loc[dm1] / btc_cal.loc[p] - 1
    if verbose:
        print(f"panels: T={T} ({cal[0].date()}..{cal[-1].date()}), n={n} tradable, masked opens={n_masked}", flush=True)
    return {"cal": cal, "tick": tick, "cat": cat, "lev": lev, "R": Rv, "RON": RON.to_numpy(), "RID": RID.to_numpy(),
            "RF": rf.to_numpy(), "PI": PI, "first": first, "vix": vix, "vix3m": vix3m, "btc_wk": btc_wk,
            "n_masked_opens": n_masked}


def month_end_idx(cal: pd.DatetimeIndex) -> np.ndarray:
    """Index positions of the last trading day of each calendar month."""
    s = pd.Series(np.arange(len(cal)), index=cal)
    return s.groupby(cal.to_period("M")).max().to_numpy()


def week_end_idx(cal: pd.DatetimeIndex) -> np.ndarray:
    s = pd.Series(np.arange(len(cal)), index=cal)
    iso = cal.isocalendar()
    key = iso["year"].astype(int).to_numpy() * 100 + iso["week"].astype(int).to_numpy()
    return s.groupby(key).max().to_numpy()


# ----------------------------------------------------------------------------------------------- statistics
def sharpe(x) -> float | None:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 20 or x.std(ddof=1) <= 0:
        return None
    return float(x.mean() / x.std(ddof=1) * np.sqrt(252))


def nw_t(x) -> float | None:
    x = pd.Series(np.asarray(x, dtype=float)).dropna()
    if len(x) < 30 or x.std() <= 0:
        return None
    v = core.nw_tstat(x)
    return None if not np.isfinite(v) else float(v)


def month_blocks(dates: pd.DatetimeIndex) -> list[np.ndarray]:
    """List of integer index arrays, one per calendar month (in order)."""
    per = dates.to_period("M")
    codes, uniq = pd.factorize(per)
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(len(uniq) + 1))
    return [order[bounds[i]:bounds[i + 1]] for i in range(len(uniq))]


def month_bootstrap_indices(n_months: int, n_boot: int, block: int = 6, seed: int = 2026) -> np.ndarray:
    """Circular moving-block bootstrap over months: (n_boot, n_months) month indices."""
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n_months / block))
    s = rng.integers(0, n_months, size=(n_boot, nb))
    return ((s[:, :, None] + np.arange(block)[None, None, :]) % n_months).reshape(n_boot, -1)[:, :n_months]


def boot_sharpe_months(series: dict[str, np.ndarray], dates: pd.DatetimeIndex, n_boot: int = 2000, block: int = 6,
                       seed: int = 2026) -> dict:
    """Month-block bootstrap of annualised Sharpe ratios of several aligned daily series (same resampled months for
    all series, so differences are paired).  Returns per-series bootstrap Sharpe arrays."""
    blocks = month_blocks(dates)
    nm = len(blocks)
    ix = month_bootstrap_indices(nm, n_boot, block, seed)
    # per-month sums for fast resampling: Sharpe from sum, sum of squares, count
    out = {}
    for k, x in series.items():
        x = np.asarray(x, dtype=float)
        s1 = np.array([np.nansum(x[b]) for b in blocks])
        s2 = np.array([np.nansum(x[b] ** 2) for b in blocks])
        cnt = np.array([np.isfinite(x[b]).sum() for b in blocks], dtype=float)
        S1, S2, N = s1[ix].sum(1), s2[ix].sum(1), cnt[ix].sum(1)
        mu = S1 / N
        var = (S2 - N * mu ** 2) / (N - 1)
        out[k] = mu / np.sqrt(np.maximum(var, 1e-30)) * np.sqrt(252)
    return out


def ci(a, lo=2.5, hi=97.5):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return [None, None]
    return [float(np.percentile(a, lo)), float(np.percentile(a, hi))]


def clean(o):
    """Recursively convert to JSON-safe python (NaN/inf -> None, numpy -> python)."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if not np.isfinite(v) else v
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    return o


def save_json(obj, name: str) -> Path:
    p = RESULTS / f"{name}.json"
    p.write_text(json.dumps(clean(obj), indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return p


def perf_block(x: np.ndarray, dates: pd.DatetimeIndex, extra: dict | None = None) -> dict:
    """Sharpe, NW t, mean, vol, max drawdown for a daily excess-return series."""
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    if ok.sum() < 30:
        return {"n": int(ok.sum())}
    xs = x[ok]
    cum = np.cumprod(1 + xs)
    out = {"start": str(dates[ok][0].date()), "end": str(dates[ok][-1].date()), "n": int(ok.sum()),
           "sharpe": sharpe(xs), "t_nw": nw_t(xs), "mean_ann_pct": float(xs.mean() * 252 * 100),
           "vol_ann_pct": float(xs.std(ddof=1) * np.sqrt(252) * 100),
           "max_dd_pct": float((cum / np.maximum.accumulate(cum) - 1).min() * 100)}
    if extra:
        out.update(extra)
    return out


# ----------------------------------------------------------------------------------------------- library access
WINDOWS = [21, 63, 126, 252, 504, 756, 1260]          # trading days (~1, 3, 6, 12, 24, 36, 60 months)
MIN_NONZERO = 5                                          # a trailing window needs >= 5 non-zero net-return days


def lib(name: str, lag: int = 1) -> np.ndarray:
    """Candidate-major (N, T) float32 memmap from data/cache_P2 (name in gross, chi, clo, bor, borf, to, net)."""
    return np.load(CACHE / f"lib_{name}{lag}.npy", mmap_mode="r")


def trailing_stats(series_fn, N: int, T: int, end_idx: np.ndarray, windows=WINDOWS, chunk: int = 300,
                   expanding: bool = False) -> dict:
    """Trailing-window statistics of daily series ending at (and including) each index in end_idx.

    series_fn(a, b) -> float64 array (b-a, T) for candidates a..b-1 (NaN = not live).
    Returns {W: {"mean","std","nvalid","nnz"} each (len(end_idx), N) float32}; W = "exp" for the expanding window
    (from the first live day) when expanding=True.  Windows reaching before day 0 get nvalid = 0."""
    keys = list(windows) + (["exp"] if expanding else [])
    out = {W: {k: np.full((len(end_idx), N), np.nan, dtype=np.float32) for k in ("mean", "std", "nvalid", "nnz")}
           for W in keys}
    hi = end_idx + 1
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        x = series_fn(a, b)
        fin = np.isfinite(x)
        x0 = np.where(fin, x, 0.0)
        z = np.zeros((b - a, 1))
        cs1 = np.concatenate([z, np.cumsum(x0, axis=1)], axis=1)
        cs2 = np.concatenate([z, np.cumsum(x0 * x0, axis=1)], axis=1)
        cn = np.concatenate([z, np.cumsum(fin, axis=1)], axis=1)
        cz = np.concatenate([z, np.cumsum(fin & (x0 != 0), axis=1)], axis=1)
        for W in keys:
            if W == "exp":
                lo = np.zeros_like(hi)
            else:
                lo = hi - W
            okw = lo >= 0
            lo = np.maximum(lo, 0)
            s1 = cs1[:, hi] - cs1[:, lo]
            s2 = cs2[:, hi] - cs2[:, lo]
            n = cn[:, hi] - cn[:, lo]
            nz = cz[:, hi] - cz[:, lo]
            with np.errstate(invalid="ignore", divide="ignore"):
                mu = s1 / n
                var = (s2 - n * mu * mu) / (n - 1)
            sd = np.sqrt(np.maximum(var, 0.0))
            n = np.where(okw[None, :], n, 0)
            out[W]["mean"][:, a:b] = mu.T
            out[W]["std"][:, a:b] = sd.T
            out[W]["nvalid"][:, a:b] = n.T
            out[W]["nnz"][:, a:b] = nz.T
    return out


def eligible_sr(st: dict, W) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(eligible mask, annualised Sharpe, t-stat) from a trailing_stats entry; full window required."""
    need = st["nvalid"] >= (W if W != "exp" else 126)
    if W != "exp":
        need = st["nvalid"] == W
    el = need & (st["nnz"] >= MIN_NONZERO) & (st["std"] > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        sr = st["mean"] / st["std"] * np.sqrt(252)
        tt = st["mean"] / st["std"] * np.sqrt(st["nvalid"])
    sr = np.where(el, sr, np.nan)
    tt = np.where(el, tt, np.nan)
    return el, sr, tt
