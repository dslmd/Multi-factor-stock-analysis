"""N7  crypto_to_gated_equities: a retarded propagator with a gate.

BTC (and the 23h equity-index futures) are 'always-on' fields; US equities are 'gated' fields that only update
during regular hours (with a thin pre-market / after-hours).  When the gate opens at 09:30 the opening auction must
absorb the source accumulated while it was closed.  Linear response with an efficient gate means the propagator is
a step at the open:  r_open->close carries NO information about the closed-hours source.  Finite relaxation
(under-reaction) gives continuation; overshoot (attention / retail demand at the open) gives reversal.

Data / timing (all clocks America/New_York):
  * BTC: Binance BTCUSDT 5-minute klines 2017-08-17..2026-12-29 (data.binance.vision, Binance Vision data under
    CC BY-NC-SA 4.0; cached in data/cache_N7/; fetched with User-Agent research-script/1.0, at most 4 requests/s;
    a new download checks every zip against Binance's .CHECKSUM file and records it in binance_raw/_manifest.csv;
    the results JSON carries the Binance Vision attribution and licence).
    Price at time T = open of the 5-minute bar starting at T.  Cross-checked against Yahoo BTC-USD hourly
    (16:00->09:00 returns: corr 0.9985) and Yahoo daily bars (Yahoo daily close of date D = price at 00:00 UTC of
    D+1 = 19:00 EST / 20:00 EDT on D: corr of daily log returns 0.995 at lag 0, 0.94-0.96 at +-1h).
  * Equities: Yahoo daily official open/close (y3_daily_*), hourly bars (start-time labels: the 09:30 bar spans
    09:30-10:30; its open is the price at 09:30, its close the price at 10:30), 5-minute bars (last 60 days).
  * Early closes (13:00) are handled: the 'previous close' BTC timestamp is the official close time.
  * The last row of the daily files (2026-12-30) is a partial day and is excluded everywhere.

PRE-SPECIFIED PRIMARY TEST (fixed before the strategy backtests below, but AFTER exploratory regressions on the same
2018-2026 sample; there is no untouched hold-out for crypto equities, so the 2018-21 -> 2022-26 split is the only
clean temporal validation):
  basket = {COIN from 2021-04-14, MSTR from 2020-08-11 (first BTC purchase), MARA and RIOT from 2018-01-01};
  signal x_t = log BTC(09:25 ET, day t) / BTC(previous official close)  [known before the 09:28 MOO cutoff];
  target = equal-weight basket open->close simple return (official open to official close), name-days with an exactly
  zero overnight return (stale-open flag) dropped;  statistic: NW t of the slope, two-sided.
  Strategy S1: position = sign(expanding-window past-only slope) * sign(x_t), equal weight across available names,
  enter at the official open (MOO), exit at the official close (MOC).  Costs one-way: COIN/MSTR/HOOD 2.5 bp, MARA/RIOT/
  CLSK 3 bp, each PLUS half a 1-cent tick at the as-traded (split-corrected) previous close (MARA/RIOT traded at ~$1-2
  in 2018-2020, where half a tick alone is 25-50 bp; COIN/MSTR ~3 bp total; MARA/RIOT ~5-8 bp total after 2022).
Everything else is exploratory / descriptive and counted in n_variants.
"""
from __future__ import annotations

import csv
import hashlib
import io
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import core  # noqa: E402
from data_terms import DEFAULT_UA, DataTermsBlocked, RateLimiter, get_checked, retry_after_seconds  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NAME = "N7_crypto_to_gated_equities"
NY = "America/New_York"
ROOT = core.ROOT
CACHE = ROOT / "data" / f"cache_N7"
CACHE.mkdir(exist_ok=True)
LAST_DAY = "2026-12-29"           # 2026-12-30 is a partial day in the daily files
NV = {"n": 0}                    # variant counter (specifications examined in this script)
EXPLORATORY_VARIANTS = 140       # specifications examined in scratch exploration before writing this script
# Binance Vision Dataset Terms v1.1: CC BY-NC-SA 4.0; shared derivative works credit Binance Vision (DATA_LICENSES.md).
BINANCE_LICENSE = "CC BY-NC-SA 4.0"
BINANCE_ATTRIBUTION = (
    "Contains data from Binance Vision (https://data.binance.vision), licensed under CC BY-NC-SA 4.0 "
    "(https://creativecommons.org/licenses/by-nc-sa/4.0/) under the Binance Vision Dataset Terms v1.1 (21 Dec 2026). "
    "BTCUSDT 5-minute klines were resampled to New York clock times and converted to returns. "
    "results/fig_N7_binned.png, results/fig_N7_gated_propagator.png and the N7 statistics in results/*.json are derived "
    "from these data and are licensed CC BY-NC-SA 4.0. Binance does not endorse this project.")
RNG = np.random.default_rng(7)

EARLY_CLOSE = pd.DatetimeIndex([
    "2017-07-03", "2017-11-24", "2018-07-03", "2018-11-23", "2018-12-24", "2019-07-03", "2019-11-29", "2019-12-24",
    "2020-11-27", "2020-12-24", "2021-11-26", "2022-11-25", "2023-07-03", "2023-11-24", "2024-07-03", "2024-11-29",
    "2024-12-24", "2025-07-03", "2025-11-28", "2025-12-24", "2026-11-27", "2026-12-24"])
BASKET = {"COIN": "2021-04-14", "MSTR": "2020-08-11", "MARA": "2018-01-01", "RIOT": "2018-01-01"}
OTHER = {"CLSK": "2021-01-01", "HOOD": "2021-07-29", "IBIT": "2024-01-11", "FBTC": "2024-01-11", "BITO": "2021-10-19",
         "GBTC": "2018-01-01", "CONL": "2022-08-10", "MSTU": "2024-09-18", "MSTX": "2024-08-15", "SPY": "2018-01-01",
         "QQQ": "2018-01-01"}


# Split history (value = new shares per old share), hard-coded from a one-off yfinance Ticker.splits lookup on
# 2026-12-30; the code makes no Yahoo request (automated Yahoo collection is disabled: Yahoo Terms of Service 2(d),
# see DATA_LICENSES.md).  Yahoo prices are split-adjusted, so the price actually traded before a split = adjusted
# price * ratio.  Needed for the tick-size cost floor (MARA traded at ~$1-2 in 2018-2020: half a 1-cent tick alone
# is 25-50 bp).
SPLITS = {"MARA": [("2017-10-30", 0.25), ("2019-04-08", 0.25)], "CLSK": [("2019-12-11", 0.1)],
          "MSTR": [("2024-08-08", 10.0)]}
RAWPX: dict = {}   # name -> Series of previous-day raw (as-traded) close, filled in main()


def raw_prev_close(adj_close: pd.DataFrame, names) -> dict:
    out = {}
    for t in names:
        s = adj_close[t].dropna().copy()
        for d, ratio in SPLITS.get(t, []):
            s[s.index < d] = s[s.index < d] * ratio
        out[t] = s.shift(1)
    return out


def half_tick_bp(name: str, date) -> float:
    s = RAWPX.get(name)
    if s is None or date is None:
        return 0.0
    v = s.asof(pd.Timestamp(date)) if len(s) else np.nan
    return float(50.0 / v) if (v is not None and np.isfinite(v) and v > 0) else 0.0


def cost_bp(name: str, date) -> float:
    """One-way cost (half-spread + impact) in bp.  Single stocks: base + half a 1-cent tick at the as-traded price."""
    if name in ("COIN", "MSTR", "HOOD"):
        return 2.5 + half_tick_bp(name, date)
    if name in ("MARA", "RIOT", "CLSK"):
        return 3.0 + half_tick_bp(name, date)
    if name in ("IBIT", "FBTC"):
        return 1.5
    if name in ("BITO", "GBTC"):
        return 3.0
    if name in ("SPY", "QQQ"):
        return 0.75
    if name in ("SOXX",):
        return 3.0
    if name in ("TQQQ", "SQQQ", "UPRO", "SPXU", "SOXL", "SOXS", "TNA", "TZA"):
        return 2.0
    if name in ("CONL", "MSTU", "MSTX"):
        return 4.0
    return 5.0


# ============================================================================ data
def _binance_get(sess, limit: RateLimiter, url: str, tries: int = 4):
    """One GET from data.binance.vision: at most 4 requests per second (shared limiter), HTTP 429 answered by waiting
    Retry-After, every hop (redirects included) checked against the do-not-fetch list by get_checked(). Returns the
    response, or None for HTTP 404 (file not listed)."""
    for a in range(tries):
        limit.wait()
        try:
            r = get_checked(sess, url, timeout=60)   # every hop passes check_fetch_allowed(); the checked URL is sent
        except DataTermsBlocked:
            raise                                     # a do-not-fetch or unsafe URL, or a redirect to one: stop
        except Exception:  # noqa: BLE001  (network error: back off and retry)
            time.sleep(3 * (a + 1))
            continue
        if r.status_code == 404:
            return None
        if r.status_code == 429:
            time.sleep(max(retry_after_seconds(r, default=5.0 * 2 ** a), 1.0))
            continue
        if r.status_code >= 500:
            time.sleep(3 * (a + 1))
            continue
        r.raise_for_status()
        return r
    raise RuntimeError(f"data.binance.vision: no usable answer after {tries} tries: {url}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def binance_5m() -> pd.Series:
    """BTCUSDT 5-minute bars; returns price at bar start (open), indexed by NY time.

    Download (only when the cached parquet is missing): each zip is fetched once and checked against the SHA-256 in
    Binance's <file>.CHECKSUM (Binance Vision FAQ; DATA_LICENSES.md, rule 4). A zip that is already on disk but not
    yet recorded as verified is checked against its .CHECKSUM before use. URL, retrieval time and checksum go into
    data/cache_N7/binance_raw/_manifest.csv. A checksum mismatch stops the build; nothing is overwritten or deleted."""
    p = CACHE / "btcusdt_5m.parquet"
    if not p.exists():
        import requests
        raw = CACHE / "binance_raw"
        raw.mkdir(exist_ok=True)
        manifest_path = raw / "_manifest.csv"
        fields = ["file", "url", "retrieved_utc", "sha256", "checksum_verified"]
        manifest = {}
        if manifest_path.exists():
            with open(manifest_path, newline="") as f:
                manifest = {row["file"]: row for row in csv.DictReader(f)}
        sess = requests.Session()
        sess.headers["User-Agent"] = DEFAULT_UA
        limit = RateLimiter(0.25)          # at most 4 requests per second
        urls = [(f"https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/5m/BTCUSDT-5m-{m.strftime('%Y-%m')}.zip")
                for m in pd.period_range("2017-08", "2026-11", freq="M")]
        urls += [(f"https://data.binance.vision/data/spot/daily/klines/BTCUSDT/5m/BTCUSDT-5m-{d.strftime('%Y-%m-%d')}.zip")
                 for d in pd.date_range("2026-12-01", "2026-12-29")]
        try:
            for u in urls:
                dest = raw / u.split("/")[-1]
                done = manifest.get(dest.name, {})
                if dest.exists() and done.get("checksum_verified") == "yes" and done.get("sha256") == _sha256_file(dest):
                    continue
                rc = _binance_get(sess, limit, u + ".CHECKSUM")
                if rc is None:                 # no checksum listed: the zip does not exist (yet) either
                    continue
                expected = rc.text.split()[0].strip().lower()
                if dest.exists():
                    got = _sha256_file(dest)
                else:
                    r = _binance_get(sess, limit, u)
                    if r is None:
                        continue
                    got = hashlib.sha256(r.content).hexdigest()
                    if got == expected:
                        dest.write_bytes(r.content)
                if got != expected:
                    raise RuntimeError(f"{dest.name}: SHA-256 {got} does not match {u}.CHECKSUM ({expected}); "
                                       f"stopped, nothing overwritten")
                manifest[dest.name] = {"file": dest.name, "url": u,
                                       "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                       "sha256": expected, "checksum_verified": "yes"}
        finally:
            with open(manifest_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                for k in sorted(manifest):
                    w.writerow({c: manifest[k].get(c, "") for c in fields})
        unverified = [f.name for f in sorted(raw.glob("BTCUSDT-5m-*.zip"))
                      if manifest.get(f.name, {}).get("checksum_verified") != "yes"]
        if unverified:
            raise RuntimeError(f"{len(unverified)} Binance zips without a verified .CHECKSUM, e.g. {unverified[:3]}")
        frames = []
        for f in sorted(raw.glob("BTCUSDT-5m-*.zip")):
            with zipfile.ZipFile(f) as z:
                df = pd.read_csv(z.open(z.namelist()[0]), header=None)
            df = df[pd.to_numeric(df[0], errors="coerce").notna()].iloc[:, :6].astype(float)
            df.columns = ["t", "open", "high", "low", "close", "volume"]
            t = df["t"].astype("int64").values
            df.index = pd.to_datetime(np.where(t > 1e14, t // 1000, t), unit="ms", utc=True)  # 2025+: microseconds
            frames.append(df[["open", "high", "low", "close", "volume"]])
        b = pd.concat(frames).sort_index()
        b = b[~b.index.duplicated()]
        b.to_parquet(p)
    b = pd.read_parquet(p)
    s = b["open"].copy()
    s.index = s.index.tz_convert(NY)
    return s


def price_at(px: pd.Series, dates, hhmm, tol="10min") -> np.ndarray:
    ts = pd.DatetimeIndex([pd.Timestamp(f"{d.date()} {h}", tz=NY) for d, h in zip(dates, hhmm)])
    return px.reindex(ts, method="ffill", tolerance=pd.Timedelta(tol)).values


def btc_table(px: pd.Series) -> pd.DataFrame:
    p = CACHE / "btc_ny_times.parquet"
    if p.exists():
        return pd.read_parquet(p)
    spy = core.load("y3_daily_close")["SPY"].dropna()
    days = spy.index[(spy.index >= "2017-08-21") & (spy.index <= LAST_DAY)]
    cl = np.where(days.isin(EARLY_CLOSE), "13:00", "16:00")
    B = pd.DataFrame(index=days)
    B["prev_day"] = pd.DatetimeIndex([pd.NaT] + list(days[:-1]))
    B["gap_days"] = np.asarray((days - pd.DatetimeIndex(B["prev_day"])).days, dtype=float)
    B["c_prev"] = np.r_[np.nan, price_at(px, days[:-1], cl[:-1])]
    B["b2000p"] = np.r_[np.nan, price_at(px, days[:-1], ["20:00"] * (len(days) - 1))]
    for h in ["04:00", "09:00", "09:25", "09:30", "10:00", "10:30"]:
        B["b" + h.replace(":", "")] = price_at(px, days, [h] * len(days))
    B["c_today"] = price_at(px, days, cl)
    B.to_parquet(p)
    return B


# ============================================================================ statistics helpers
def ols(y: pd.Series, X: pd.DataFrame | pd.Series, lags: int = 5, count: bool = True) -> dict:
    if count:
        NV["n"] += 1
    X = X.to_frame() if isinstance(X, pd.Series) else X
    df = pd.concat([y.rename("__y"), X], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(df) < 30:
        return {"n": int(len(df))}
    m = sm.OLS(df["__y"], sm.add_constant(df.drop(columns="__y"))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    out = {"n": int(len(df)), "r2": round(float(m.rsquared), 4)}
    for c in X.columns:
        out[c] = round(float(m.params[c]), 4)
        out[c + "_t"] = round(float(m.tvalues[c]), 2)
    out["const_bp"] = round(float(m.params["const"]) * 1e4, 2)
    return out


def ols_cluster(y, X, groups):
    NV["n"] += 1
    df = pd.concat([y.rename("__y"), X, pd.Series(groups, index=y.index, name="__g")], axis=1).dropna()
    m = sm.OLS(df["__y"], sm.add_constant(df[X.columns])).fit(cov_type="cluster",
                                                                 cov_kwds={"groups": pd.factorize(df["__g"])[0]})
    out = {"n": int(len(df)), "r2": round(float(m.rsquared), 5)}
    for c in X.columns:
        out[c] = round(float(m.params[c]), 4)
        out[c + "_t"] = round(float(m.tvalues[c]), 2)
    return out


def abdi_ranaldo(h, l, c) -> pd.Series:
    """Abdi-Ranaldo (2017) effective spread (fraction), estimated per calendar year from daily H/L/C."""
    eta = (np.log(h) + np.log(l)) / 2
    lc = np.log(c)
    s2 = 4 * (lc - eta) * (lc - eta.shift(-1))
    yr = s2.groupby(s2.index.year).mean()
    return np.sqrt(yr.clip(lower=0))


def strat_stats(gross: pd.Series, turnover: pd.Series, cost_ret: pd.Series, baseline: pd.DataFrame | None = None) -> dict:
    """gross: daily strategy return; turnover: one-way notional traded per day; cost_ret: cost drag per day."""
    gross = gross.dropna()
    to = turnover.reindex(gross.index).fillna(0)
    net = gross - cost_ret.reindex(gross.index).fillna(0)
    out = {}
    pg = core.perf(gross, "d", alpha=True)
    pn = core.perf(net, "d", alpha=False)
    out["gross"] = {k: pg[k] for k in ["start", "end", "n", "mean_ann", "vol_ann", "sharpe", "t_nw", "max_dd"]}
    out["gross"]["ff_alpha_ann"] = pg["ff"].get("alpha_ann")
    out["gross"]["ff_alpha_t"] = pg["ff"].get("alpha_t")
    out["gross"]["ff_betas"] = pg["ff"].get("betas")
    out["net"] = {k: pn[k] for k in ["mean_ann", "sharpe", "t_nw", "max_dd"]}
    # drawdown of the net series scaled (ex post, for interpretability only) to 15% annualised volatility
    sc = 0.15 / (net.std() * np.sqrt(252)) if net.std() > 0 else np.nan
    cum = (1 + net * sc).cumprod()
    out["net"]["max_dd_at_15pct_vol"] = float((cum / cum.cummax() - 1).min())
    out["turnover_per_day"] = float(to.mean())
    out["breakeven_bps"] = float(gross.mean() / to.mean() * 1e4) if to.mean() > 0 else np.nan
    out["avg_cost_bps_per_unit_turnover"] = float(cost_ret.reindex(gross.index).fillna(0).mean() / to.mean() * 1e4) if to.mean() > 0 else np.nan
    # share of gross P&L earned on the first 3 trading days of each month
    dom = gross.groupby([gross.index.year, gross.index.month]).cumcount()
    out["share_pnl_first3_tdays"] = float(gross[dom < 3].sum() / gross.sum()) if gross.sum() != 0 else np.nan
    out["frac_days_first3"] = float((dom < 3).mean())
    sub = {}
    for a, b in [("2018-01-01", "2021-12-31"), ("2022-01-01", LAST_DAY), ("2024-01-01", LAST_DAY)]:
        g, n_ = gross.loc[a:b], net.loc[a:b]
        if len(g) > 60:
            sub[f"{a[:4]}-{b[:4]}"] = {"n": int(len(g)), "gross_sharpe": float(g.mean() / g.std() * np.sqrt(252)),
                                     "net_sharpe": float(n_.mean() / n_.std() * np.sqrt(252)),
                                     "gross_t": core.nw_tstat(g), "net_mean_ann": float(n_.mean() * 252)}
    out["subperiods"] = sub
    if baseline is not None:
        # (i) vs the tradable zeroth-order baseline (always long the basket open->close) + factors;
        # (ii) additionally vs the known overnight-intraday reversal (gap fade; NOT tradable at the open print).
        F = core.factors("d")
        for tag, cols in [("", [c for c in baseline.columns if c != "gap_fade_known"]), ("_vs_gapfade_too", list(baseline.columns))]:
            df = pd.concat([gross.rename("y"), baseline[cols], F[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]]], axis=1, join="inner").dropna()
            if len(df) > 100:
                m = sm.OLS(df["y"], sm.add_constant(df.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
                out["incremental_alpha_ann" + tag] = float(m.params["const"] * 252)
                out["incremental_alpha_t" + tag] = float(m.tvalues["const"])
                out["incremental_betas" + tag] = {c: round(float(m.params[c]), 3) for c in cols}
    return out


# ============================================================================ main
def main():
    t0 = time.time()
    res = {"name": NAME, "timing": {}, "notes": []}
    px = binance_5m()
    B = btc_table(px)
    on = core.load("y3_daily_ret_on").loc[:LAST_DAY]
    idr = core.load("y3_daily_ret_id").loc[:LAST_DAY]
    ret = core.load("y3_daily_ret").loc[:LAST_DAY]
    dO, dC, dH, dL, dA = (core.load(f"y3_daily_{k}").loc[:LAST_DAY] for k in ["open", "close", "high", "low", "adjclose"])
    D = B.index[B.index >= "2018-01-01"]

    L = lambda a, b: np.log(B[b] / B[a])  # noqa: E731
    x = L("c_prev", "b0925").rename("x")                 # tradable pre-auction closed-hours BTC move
    x_open = L("c_prev", "b0930").rename("x_open")       # to the open (for absorption)
    x_id = L("b0930", "c_today").rename("btc_id")        # BTC during the US session (contemporaneous control)
    s1 = L("c_prev", "b2000p").rename("s_close_20")      # after-hours segment (equity after-hours trading open, thin)
    s2 = L("b2000p", "b0400").rename("s_20_04")          # gate fully closed
    s3 = L("b0400", "b0925").rename("s_04_0925")         # pre-market segment
    S = pd.concat([s1, s2, s3], axis=1)
    res["timing"]["btc_source"] = "Binance BTCUSDT 5m klines; price at T = open of bar starting at T (NY time)"
    res["timing"]["signal"] = "x = log BTC(09:25 ET)/BTC(previous official close: 16:00 or 13:00 on early-close days); known before 09:28 MOO cutoff"
    res["timing"]["yahoo_daily_btc"] = "Yahoo BTC-USD daily close of date D = 00:00 UTC of D+1 = 19:00 EST/20:00 EDT of D (verified vs Binance: corr 0.995)"
    res["btc_sd_x_daily"] = float(x.loc[D].std())

    # ---------------------------------------------------------------- data hygiene / spreads
    stale = (on.abs() < 1e-12)
    hyg = {}
    for t in list(BASKET) + ["CLSK", "HOOD", "GBTC"]:
        for a, b in [("2018-01-01", "2021-12-31"), ("2022-01-01", LAST_DAY)]:
            hyg[f"{t}_{a[:4]}"] = round(float(stale[t].loc[a:b][on[t].loc[a:b].notna()].mean()), 4)
    res["stale_open_fraction"] = hyg
    RAWPX.update(raw_prev_close(dC, list(BASKET) + ["CLSK", "HOOD"]))
    res["median_oneway_cost_bp_by_year"] = {
        t: {int(y): round(float(np.median([cost_bp(t, d) for d in RAWPX[t].dropna().index[RAWPX[t].dropna().index.year == y][::5]])), 1)
            for y in range(2018, 2027) if (RAWPX[t].dropna().index.year == y).sum() > 0}
        for t in list(BASKET)}
    res["notes"].append("Costs: single stocks = base (2.5 bp COIN/MSTR/HOOD, 3 bp MARA/RIOT/CLSK) + half a 1-cent tick at the "
                        "as-traded previous close (split-corrected). An Abdi-Ranaldo high-low spread estimate was tried and "
                        "discarded (dominated by bad high/low prints, e.g. 86 bp for SPY in 2025).")
    ON = on.where(~stale)
    ID = idr.where(~stale)

    # ---------------------------------------------------------------- Part A: per-name absorption / continuation
    A = {}
    for t, s0 in {**BASKET, **OTHER}.items():
        yo, yi = ON[t].reindex(B.index), ID[t].reindex(B.index)
        for per, (a, b) in {"all": ("2018-01-01", LAST_DAY), "2018-21": ("2018-01-01", "2021-12-31"),
                            "2022-26": ("2022-01-01", LAST_DAY)}.items():
            sel = (B.index >= max(a, s0)) & (B.index <= b)
            if yi[sel].notna().sum() < 120:
                continue
            r = {"absorb": ols(yo[sel], x_open[sel]), "cont": ols(yi[sel], x[sel]),
                 "cont_ctrl_btc_id": ols(yi[sel], pd.concat([x[sel], x_id[sel]], axis=1)),
                 "intraday_beta": ols(yi[sel], x_id[sel], count=False)}
            A[f"{t}|{per}"] = {"n": r["cont"]["n"], "absorb_beta": r["absorb"].get("x_open"), "absorb_r2": r["absorb"].get("r2"),
                               "cont": r["cont"].get("x"), "cont_t": r["cont"].get("x_t"),
                               "cont_ctrl": r["cont_ctrl_btc_id"].get("x"), "cont_ctrl_t": r["cont_ctrl_btc_id"].get("x_t"),
                               "intraday_beta": r["intraday_beta"].get("btc_id")}
    res["A_per_name"] = A

    # basket
    YI = pd.DataFrame({t: ID[t].reindex(B.index).where(B.index >= s) for t, s in BASKET.items()})
    YO = pd.DataFrame({t: ON[t].reindex(B.index).where(B.index >= s) for t, s in BASKET.items()})
    yb, yob = YI.mean(axis=1), YO.mean(axis=1)
    YI_raw = pd.DataFrame({t: idr[t].reindex(B.index).where(B.index >= s) for t, s in BASKET.items()})
    periods = {"2018-26": ("2018-01-01", LAST_DAY), "2018-21": ("2018-01-01", "2021-12-31"), "2022-26": ("2022-01-01", LAST_DAY),
               "2024-26": ("2024-01-01", LAST_DAY)}
    PB = {}
    for per, (a, b) in periods.items():
        sel = (B.index >= a) & (B.index <= b)
        PB[per] = {
            "PRIMARY_cont": ols(yb[sel], x[sel]),
            "cont_no_stale_filter": ols(YI_raw.mean(axis=1)[sel], x[sel]),
            "absorb": ols(yob[sel], x_open[sel]),
            "weekday_gap1": ols(yb[sel & (B.gap_days == 1)], x[sel & (B.gap_days == 1)]),
            "weekend_holiday_gap3plus": ols(yb[sel & (B.gap_days >= 3)], x[sel & (B.gap_days >= 3)]),
            "segments": ols(yb[sel], S[sel]),
            "joint_x_and_own_gap": ols(yb[sel], pd.concat([x[sel], yob[sel].rename("own_gap")], axis=1)),
            "hedged_ctrl_btc_id": ols(yb[sel], pd.concat([x[sel], x_id[sel]], axis=1)),
            "asym_xpos_xneg": ols(yb[sel], pd.concat([x[sel].clip(lower=0).rename("x_pos"), x[sel].clip(upper=0).rename("x_neg")], axis=1)),
            "btc_self_propagator_segments": ols(x_id[sel], S[sel]),
            "placebo_lagged_signal": ols(yb[sel], x.shift(1)[sel].rename("x_lag1")),
        }
        # tadpole (one-loop, sign-symmetric): normal-ordered x^2 (minus its trailing 250d mean) -> basket intraday
        x2 = x ** 2
        x2n = (x2 - x2.rolling(250, min_periods=60).mean().shift(1)).rename("x2_normal_ordered")
        PB[per]["tadpole_x2"] = ols(yb[sel], pd.concat([x[sel], x2n[sel]], axis=1))
    res["A_basket"] = PB
    # self-energy: is the larger intraday BTC beta 'dressed' by the US market bath (QQQ)?
    qid = idr["QQQ"].reindex(B.index)
    res["A_self_energy_dressing"] = {per: {"btc_only": ols(yb[(B.index >= a) & (B.index <= b)], x_id[(B.index >= a) & (B.index <= b)], count=False),
                                           "btc_and_qqq": ols(yb[(B.index >= a) & (B.index <= b)], pd.concat([x_id, qid.rename("qqq_id")], axis=1)[(B.index >= a) & (B.index <= b)]),
                                           "overnight_btc_and_qqq_gap": ols(yob[(B.index >= a) & (B.index <= b)], pd.concat([x_open, on["QQQ"].reindex(B.index).rename("qqq_on")], axis=1)[(B.index >= a) & (B.index <= b)])}
                                     for per, (a, b) in periods.items() if per in ("2018-26", "2022-26")}
    # binned response (descriptive)
    sel = B.index >= "2018-01-01"
    z = (x / x.rolling(250, min_periods=60).std().shift(1))
    bins = []
    for lo, hi in [(-99, -2), (-2, -1), (-1, 0), (0, 1), (1, 2), (2, 99)]:
        s = sel & (z > lo) & (z <= hi)
        v = yb[s].dropna()
        bins.append({"z_lo": lo, "z_hi": hi, "n": int(len(v)), "basket_id_bp": float(v.mean() * 1e4),
                     "t": float(v.mean() / v.std() * np.sqrt(len(v))) if len(v) > 2 else np.nan,
                     "btc_id_bp": float(x_id[s].mean() * 1e4), "basket_gap_bp": float(yob[s].mean() * 1e4)})
    res["A_binned"] = bins
    res["A_basket_unconditional_bp"] = {"intraday": float(yb.loc[D].mean() * 1e4), "overnight": float(yob.loc[D].mean() * 1e4)}

    # ---------------------------------------------------------------- Part B: first hour vs rest of day (hourly, 2024-02..)
    hc, ho = core.load("y3_hourly_close"), core.load("y3_hourly_open")

    def hourly_anchor(t):
        o = ho[t].dropna(); c = hc[t].dropna()
        o = o[o.index.strftime("%H:%M") == "09:30"]; c = c[c.index.strftime("%H:%M") == "09:30"]
        o.index = o.index.normalize().tz_localize(None); c.index = c.index.normalize().tz_localize(None)
        return pd.DataFrame({"h0930": o, "h1030": c})

    PBh = {}
    for t in ["COIN", "MSTR", "MARA", "IBIT", "CONL", "SPY", "QQQ", "TQQQ"]:
        H = hourly_anchor(t).reindex(B.index)
        r1 = H["h1030"] / H["h0930"] - 1                       # 09:30 -> 10:30
        # 10:30 -> official close: daily close over (10:30 price rescaled to the daily-open anchor)
        r2 = dC[t].reindex(B.index) / (H["h1030"] * dO[t].reindex(B.index) / H["h0930"]) - 1
        sel = (B.index >= "2024-02-02") & r1.notna()
        PBh[t] = {"first_hour_on_x": ols(r1[sel], x[sel]),
                  "first_hour_on_x_ctrl_btc_first_hour": ols(r1[sel], pd.concat([x[sel], L("b0930", "b1030")[sel].rename("btc_first_hour")], axis=1)),
                  "rest_of_day_on_x": ols(r2[sel], x[sel]),
                  "first_hour_on_x_and_own_gap": ols(r1[sel], pd.concat([x[sel], ON[t].reindex(B.index)[sel].rename("own_gap")], axis=1)),
                  "rest_of_day_on_x_and_own_gap": ols(r2[sel], pd.concat([x[sel], ON[t].reindex(B.index)[sel].rename("own_gap")], axis=1))}
        PBh[t]["_r_rest"] = r2  # temporary, removed before saving
    res["B_first_hour"] = PBh

    # ---------------------------------------------------------------- Part C: intraday lead-lag
    HM = ["09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"]

    def boundary_prices(t):
        df = pd.DataFrame({"c": hc[t], "o": ho[t]}).dropna()
        df = df[df.index < pd.Timestamp("2026-12-30", tz=NY)]
        df["d"] = df.index.normalize().tz_localize(None); df["hm"] = df.index.strftime("%H:%M")
        o = df.pivot_table(index="d", columns="hm", values="o"); c = df.pivot_table(index="d", columns="hm", values="c")
        full = o.reindex(columns=HM).notna().all(axis=1) & c.reindex(columns=HM).notna().all(axis=1)
        P = pd.DataFrame(index=o.index[full])
        P["09:30"] = o.loc[full, "09:30"]
        for h0, h1 in zip(HM, HM[1:] + ["16:00"]):
            P[h1] = c.loc[full, h0]
        return P

    LLh = {}
    cols8 = HM + ["16:00"]
    PBc = {t: boundary_prices(t) for t in ["COIN", "MSTR", "MARA", "IBIT", "CONL", "QQQ"]}
    days_h = PBc["COIN"].index
    BT = pd.DataFrame({h: price_at(px, days_h, [h] * len(days_h)) for h in cols8}, index=days_h)
    rB = np.log(BT).diff(axis=1).iloc[:, 1:]
    for t, P in PBc.items():
        rE = np.log(P.reindex(days_h)).diff(axis=1).iloc[:, 1:]
        y = rE.iloc[:, 1:].stack()
        xb = rB.iloc[:, :-1].set_axis(rE.columns[1:], axis=1).stack()
        xe = rE.iloc[:, :-1].set_axis(rE.columns[1:], axis=1).stack()
        xb0 = rB.iloc[:, 1:].stack()
        df = pd.DataFrame({"y": y, "btc_lag": xb, "own_lag": xe, "btc_now": xb0}).dropna()
        g = df.index.get_level_values(0)
        LLh[t] = {"eq_on_btc_lag": ols_cluster(df["y"], df[["btc_lag", "own_lag"]], g),
                  "btc_on_eq_lag": ols_cluster(df["btc_now"], df[["own_lag", "btc_lag"]].rename(columns={"own_lag": "eq_lag"}), g),
                  "contemp_beta": round(float(np.polyfit(df["btc_now"], df["y"], 1)[0]), 3)}
    res["C_hourly_leadlag"] = LLh

    # 5-minute (last 60 days): exploratory
    c5, o5 = core.load("y3_5m_close"), core.load("y3_5m_open")

    def grid5(t):
        df = pd.DataFrame({"o": o5[t], "c": c5[t]}).dropna()
        hm = df.index.strftime("%H:%M")
        df = df[(df.index < pd.Timestamp("2026-12-30", tz=NY)) & (hm >= "09:30") & (hm <= "15:55")]
        p = df["o"].copy()
        last = df.groupby(df.index.normalize())["c"].last()
        last.index = last.index + pd.Timedelta(hours=16)
        return pd.concat([p, last]).sort_index()

    LL5 = {}
    for t in ["COIN", "MSTR", "MSTU", "QQQ"]:
        P = grid5(t)
        BTs = pd.Series(px.reindex(P.index, method="ffill", tolerance=pd.Timedelta("6min")).values, index=P.index)
        d = P.index.normalize()
        r = np.log(P).groupby(d).diff(); rb = np.log(BTs).groupby(d).diff()
        df = pd.DataFrame({"r": r, "rb": rb, "rb_l1": rb.groupby(d).shift(1), "rb_l2": rb.groupby(d).shift(2),
                           "r_l1": r.groupby(d).shift(1)}).dropna()
        g = df.index.normalize()
        pred = ols_cluster(df["r"], df[["rb_l1", "rb_l2", "r_l1"]], g)
        joint = ols_cluster(df["r"], df[["rb", "rb_l1", "rb_l2"]], g)
        # naive tradable rule: trade bar k in direction of BTC bar k-1 when |rb_l1| > 2 sd (sd from the first 20 days)
        sd0 = df["rb"].loc[: df.index.normalize().unique()[19] + pd.Timedelta(hours=23)].std()
        live = df.index.normalize() > df.index.normalize().unique()[19]
        sig = np.sign(df["rb_l1"]) * (df["rb_l1"].abs() > 2 * sd0)
        tr = (sig * (np.exp(df["r"]) - 1))[live & (sig != 0)]
        LL5[t] = {"predictive_lags": pred, "distributed_lag_with_contemp": joint,
                  "rule_n_trades": int(len(tr)), "rule_gross_bp_per_trade": float(tr.mean() * 1e4) if len(tr) else np.nan,
                  "rule_t": float(tr.mean() / tr.std() * np.sqrt(len(tr))) if len(tr) > 5 else np.nan,
                  "rule_breakeven_oneway_bp": float(tr.mean() * 1e4 / 2) if len(tr) else np.nan}
    res["C_5min_leadlag"] = LL5

    # ---------------------------------------------------------------- Part D: futures -> SPY / QQQ / TQQQ
    fut_days = core.load("y3_daily_close")["SPY"].dropna().index
    fut_days = fut_days[(fut_days >= "2024-08-09") & (fut_days <= LAST_DAY)]
    clf = np.where(fut_days.isin(EARLY_CLOSE), "13:00", "16:00")
    FD = {}
    for fut, etfs in [("ES=F", ["SPY", "UPRO", "SPXU"]), ("NQ=F", ["QQQ", "TQQQ", "SQQQ"])]:
        fo = ho[fut].dropna()
        f16 = pd.Series(np.r_[np.nan, price_at(fo, fut_days[:-1], clf[:-1], tol="1min")], index=fut_days)
        f20 = pd.Series(np.r_[np.nan, price_at(fo, fut_days[:-1], ["20:00"] * (len(fut_days) - 1), tol="1min")], index=fut_days)
        f04 = pd.Series(price_at(fo, fut_days, ["04:00"] * len(fut_days), tol="1min"), index=fut_days)
        f09 = pd.Series(price_at(fo, fut_days, ["09:00"] * len(fut_days), tol="1min"), index=fut_days)
        xf = np.log(f09 / f16).rename("xf")
        segf = pd.concat([np.log(f20 / f16).rename("f_close_20"), np.log(f04 / f20).rename("f_20_04"), np.log(f09 / f04).rename("f_04_09")], axis=1)
        for e in etfs:
            yo, yi = on[e].reindex(fut_days), idr[e].reindex(fut_days)
            H = hourly_anchor(e).reindex(fut_days)
            r1 = H["h1030"] / H["h0930"] - 1
            FD[f"{fut}->{e}"] = {"absorb": ols(yo, xf), "cont_open_close": ols(yi, xf), "cont_first_hour": ols(r1, xf),
                                 "segments": ols(yi, segf)}
    res["D_futures_hourly"] = FD
    # long-history analog: own gap (close->open, which embeds the futures overnight move) -> open->close
    LH = {}
    for e, s0, design_end in [("SPY", "1993-02-01", "2007-12-31"), ("QQQ", "1999-03-11", "2007-12-31"), ("IWM", "2000-06-01", "2007-12-31"),
                              ("DIA", "1998-02-01", "2007-12-31"), ("TQQQ", "2010-02-12", "2016-12-31")]:
        yo, yi = on[e], idr[e]
        LH[e] = {}
        for nm, (a, b) in {"design": (s0, design_end), "validation": (str((pd.Timestamp(design_end) + pd.Timedelta(days=1)).date()), LAST_DAY),
                           "2015-26": ("2015-01-01", LAST_DAY)}.items():
            sel = (yo.index >= a) & (yo.index <= b)
            LH[e][nm] = ols(yi[sel], yo[sel].rename("own_gap"))
    res["D_long_history_gap_to_intraday"] = LH
    # LETF opening premium: deviation of the LETF official open from L x underlying open (descriptive: uses the
    # auction prints themselves, so NOT tradable at the open), and a tradable version entering at 10:30
    LP = {}
    for e, u, Lv in [("TQQQ", "QQQ", 3), ("SQQQ", "QQQ", -3), ("UPRO", "SPY", 3), ("SPXU", "SPY", -3), ("SOXL", "SOXX", 3),
                     ("SOXS", "SOXX", -3), ("TNA", "IWM", 3), ("TZA", "IWM", -3)]:
        uo, ui = on[u], idr[u]
        dev = (on[e] - Lv * uo).rename("open_dev")
        resid = idr[e] - Lv * ui * (1 + uo) / (1 + Lv * uo)
        LP[e] = {}
        for nm, (a, b) in {"design_2010_16": ("2010-01-01", "2016-12-31"), "validation_2017_26": ("2017-01-01", LAST_DAY),
                           "2022_26": ("2022-01-01", LAST_DAY)}.items():
            sel = (dev.index >= a) & (dev.index <= b)
            LP[e][nm] = ols(resid[sel], dev[sel])
            LP[e][nm]["sd_dev_bp"] = round(float(dev[sel].std() * 1e4), 1)
        if e in hc.columns and u in hc.columns:
            He, Hu = hourly_anchor(e), hourly_anchor(u)
            days_ = He.index.intersection(Hu.index)
            days_ = days_[days_ <= LAST_DAY]
            pe1030 = He["h1030"].reindex(days_) * dO[e].reindex(days_) / He["h0930"].reindex(days_)
            pu1030 = Hu["h1030"].reindex(days_) * dO[u].reindex(days_) / Hu["h0930"].reindex(days_)
            re_ = dC[e].reindex(days_) / pe1030 - 1
            ru_ = dC[u].reindex(days_) / pu1030 - 1
            ru_pre = pu1030 * (dA[u] / dC[u]).reindex(days_) / dA[u].dropna().shift(1).reindex(days_) - 1
            fair = Lv * ru_ * (1 + ru_pre) / (1 + Lv * ru_pre)
            LP[e]["tradable_entry_1030_2024_26"] = ols(re_ - fair, dev.reindex(days_))
    res["D_letf_open_premium"] = LP

    # ---------------------------------------------------------------- Part E: naive Yahoo daily-bar version (misaligned clock)
    yb_btc = core.load("y3_daily_close")["BTC-USD"].dropna()
    r_utc = np.log(yb_btc).diff()                       # UTC day D: 19/20:00 ET D-1 -> 19/20:00 ET D
    ND = {}
    tdays = core.load("y3_daily_close")["SPY"].dropna().index
    tdays = tdays[(tdays >= "2015-01-01") & (tdays <= LAST_DAY)]
    prev_td = pd.Series(tdays, index=tdays).shift(1)
    # signal for session t: BTC UTC-day return of the last calendar day strictly before t (bar closes 20:00 ET of t-1 cal day)
    sig_naive = r_utc.reindex(tdays - pd.Timedelta(days=1)).values
    sig_naive = pd.Series(sig_naive, index=tdays, name="btc_utc_day_prev")
    sig_naive_sum = pd.Series([r_utc.loc[p + pd.Timedelta(days=0):t - pd.Timedelta(days=1)].sum() if pd.notna(p) else np.nan
                               for t, p in zip(tdays, prev_td.values)], index=tdays, name="btc_utc_days_since_prev_session")
    for t, s0 in {"GBTC": "2015-05-11", "MARA": "2018-01-01", "RIOT": "2018-01-01", "MSTR": "2020-08-11", "COIN": "2021-04-14"}.items():
        yi = ID[t].reindex(tdays)
        sel = tdays >= s0
        ND[t] = {"open_close_on_prev_utc_day": ols(yi[sel], sig_naive[sel]),
                 "open_close_on_utc_days_since_prev_session": ols(yi[sel], sig_naive_sum[sel])}
        sel2 = sel & (tdays >= "2018-01-01")
        ND[t]["exact_alignment_same_days"] = ols(yi[sel2], x.reindex(tdays)[sel2])
    res["E_naive_daily_bars"] = ND
    res["notes"].append("Naive daily-bar test: the Yahoo BTC bar ending 20:00 ET of day t-1 is known before the open of t and is "
                        "therefore tradable, but it overlaps the US session of t-1 (already absorbed by the equity close); "
                        "the exact Binance clock isolates the closed-hours move.")

    # ---------------------------------------------------------------- Part F: strategies with costs
    def expanding_sign(y: pd.Series, xs: pd.Series, min_obs=250) -> pd.Series:
        df = pd.concat([y.rename("y"), xs.rename("x")], axis=1)
        ok = df.notna().all(axis=1)
        xy = (df["x"] * df["y"]).where(ok).fillna(0).cumsum()
        xx = (df["x"] ** 2).where(ok).fillna(0).cumsum()
        sx = df["x"].where(ok).fillna(0).cumsum(); sy = df["y"].where(ok).fillna(0).cumsum()
        n = ok.cumsum()
        slope = (xy - sx * sy / n) / (xx - sx ** 2 / n)
        slope = slope.where(n >= min_obs).shift(1)     # past only: uses days < t
        return np.sign(slope)

    def basket_strategy(sig: pd.Series, names: dict, direction: pd.Series, R: pd.DataFrame, start="2018-01-01"):
        idx = B.index[B.index >= start]
        avail = pd.DataFrame({t: R[t].reindex(idx).notna() & (idx >= s) for t, s in names.items()})
        n_av = avail.sum(axis=1).replace(0, np.nan)
        pos = (direction.reindex(idx) * np.sign(sig.reindex(idx))).fillna(0)
        W = avail.astype(float).div(n_av, axis=0).mul(pos, axis=0).fillna(0)
        Rr = pd.DataFrame({t: R[t].reindex(idx) for t in names}).fillna(0)
        gross = (W * Rr).sum(axis=1)
        to = 2 * W.abs().sum(axis=1)
        key = (tuple(names), str(idx[0]), len(idx))
        if key not in COSTS:
            COSTS[key] = pd.DataFrame({t: [cost_bp(t, d) for d in idx] for t in names}, index=idx) / 1e4
        cst = COSTS[key]
        cost_ret = 2 * (W.abs() * cst).sum(axis=1)
        live = W.abs().sum(axis=1) > 0
        return gross[live], to[live], cost_ret[live], W

    STR = {}
    COSTS = {}
    # baselines: (i) always-long basket open->close; (ii) known gap-fade (overnight-intraday reversal: -sign(own gap))
    idx = B.index[B.index >= "2018-01-01"]
    avail = pd.DataFrame({t: ID[t].reindex(idx).notna() & (idx >= s) for t, s in BASKET.items()})
    Wl = avail.astype(float).div(avail.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    long_basket = (Wl * pd.DataFrame({t: ID[t].reindex(idx) for t in BASKET}).fillna(0)).sum(axis=1).rename("long_basket_id")
    gapfade = (Wl * (-np.sign(pd.DataFrame({t: ON[t].reindex(idx) for t in BASKET}))).fillna(0) *
               pd.DataFrame({t: ID[t].reindex(idx) for t in BASKET}).fillna(0)).sum(axis=1).rename("gap_fade_known")
    base = pd.concat([long_basket, gapfade], axis=1)
    res["F_baselines"] = {"long_basket_id": core.perf(long_basket.loc["2018-01-02":], "d", alpha=False),
                          "gap_fade_known_effect_NOT_tradable_at_open_price": core.perf(gapfade.loc["2018-01-02":], "d", alpha=False)}

    # S1 PRIMARY
    dirS1 = expanding_sign(yb, x)
    g, to, cr, W1 = basket_strategy(x, BASKET, dirS1, ID)
    STR["S1_basket_btc_gap_continuation_PRIMARY"] = strat_stats(g, to, cr, base)
    STR["S1_basket_btc_gap_continuation_PRIMARY"]["direction_share_positive"] = float((dirS1.loc[g.index] > 0).mean())
    s1_gross = g
    # cost sensitivity
    sens = {}
    for k in [0.0, 2.0, 3.0, 5.0, 10.0]:
        n_ = g - to * k / 1e4
        sens[f"{k:.0f}bp"] = float(n_.mean() / n_.std() * np.sqrt(252))
    STR["S1_basket_btc_gap_continuation_PRIMARY"]["net_sharpe_flat_cost"] = sens
    # S1b: direction fixed on design 2018-21 (sign of slope there), applied to validation 2022-26
    d_design = np.sign(PB["2018-21"]["PRIMARY_cont"]["x"])
    g2, to2, cr2, _ = basket_strategy(x, BASKET, pd.Series(d_design, index=B.index), ID, start="2022-01-01")
    STR["S1b_design2018_21_direction_on_2022_26"] = strat_stats(g2, to2, cr2, base)
    # S1d: COIN + MSTR only (the two liquid names; costs ~3 bp)
    cm = {"COIN": BASKET["COIN"], "MSTR": BASKET["MSTR"]}
    ycm = pd.DataFrame({t: ID[t].reindex(B.index).where(B.index >= s_) for t, s_ in cm.items()}).mean(axis=1)
    g, to, cr, _ = basket_strategy(x, cm, expanding_sign(ycm, x), ID, start="2020-08-11")
    NV["n"] += 1
    STR["S1d_COIN_MSTR_only"] = strat_stats(g, to, cr, base)
    # S1e: no stale-open filter (robustness of data hygiene)
    YIr = pd.DataFrame({t: idr[t].reindex(B.index).where(B.index >= s_) for t, s_ in BASKET.items()}).mean(axis=1)
    g, to, cr, _ = basket_strategy(x, BASKET, expanding_sign(YIr, x), idr)
    NV["n"] += 1
    STR["S1e_no_stale_filter"] = strat_stats(g, to, cr, base)
    # S1c: linear sizing (clip x / trailing sd to +-2)
    zx = (x / x.rolling(250, min_periods=60).std().shift(1)).clip(-2, 2)
    idxs = B.index[B.index >= "2018-01-01"]
    avail = pd.DataFrame({t: ID[t].reindex(idxs).notna() & (idxs >= s) for t, s in BASKET.items()})
    Wc = avail.astype(float).div(avail.sum(axis=1).replace(0, np.nan), axis=0).mul((dirS1 * zx).reindex(idxs), axis=0).fillna(0) / 0.8
    gc = (Wc * pd.DataFrame({t: ID[t].reindex(idxs) for t in BASKET}).fillna(0)).sum(axis=1)
    toc = 2 * Wc.abs().sum(axis=1)
    crc = 2 * (Wc.abs() * pd.DataFrame({t: [cost_bp(t, d) for d in idxs] for t in BASKET}, index=idxs) / 1e4).sum(axis=1)
    live = toc > 0
    NV["n"] += 1
    STR["S1c_linear_sizing"] = strat_stats(gc[live], toc[live], crc[live], base)
    # permutation placebo for S1: shuffle the signal across days (keeps the direction rule), 500 draws
    xs_vals = x.reindex(B.index).values.copy()
    perm_sr = []
    for _ in range(500):
        xp = pd.Series(RNG.permutation(xs_vals), index=B.index)
        gp, _, _, _ = basket_strategy(xp, BASKET, expanding_sign(yb, xp), ID)
        perm_sr.append(gp.mean() / gp.std() * np.sqrt(252))
    perm_sr = np.array(perm_sr)
    sr1 = s1_gross.mean() / s1_gross.std() * np.sqrt(252)
    STR["S1_basket_btc_gap_continuation_PRIMARY"]["placebo_permutation"] = {
        "gross_sharpe": float(sr1), "perm_mean": float(perm_sr.mean()), "perm_sd": float(perm_sr.std()),
        "p_value_one_sided": float((perm_sr >= sr1).mean())}
    # placebo: lagged signal (yesterday's closed-hours move)
    gl, tol_, crl, _ = basket_strategy(x.shift(1), BASKET, expanding_sign(yb, x.shift(1)), ID)
    NV["n"] += 1
    STR["S1_placebo_lagged_signal"] = strat_stats(gl, tol_, crl)

    # S2 evening-segment continuation (POST-HOC: selected from the 3-segment decomposition)
    dirS2 = expanding_sign(yb, s1)
    g, to, cr, _ = basket_strategy(s1, BASKET, dirS2, ID)
    NV["n"] += 1
    STR["S2_evening_segment_continuation_POSTHOC"] = strat_stats(g, to, cr, pd.concat([base, s1_gross.rename("S1")], axis=1))
    d_design2 = np.sign(PB["2018-21"]["segments"]["s_close_20"])
    g, to, cr, _ = basket_strategy(s1, BASKET, pd.Series(d_design2, index=B.index), ID, start="2022-01-01")
    NV["n"] += 1
    STR["S2b_evening_segment_design_direction_on_2022_26"] = strat_stats(g, to, cr, base)

    # S3 BTC ETFs (IBIT/FBTC from 2024, BITO from 2021-10): gap continuation at the open
    etf_names = {"BITO": "2021-10-19", "IBIT": "2024-01-11", "FBTC": "2024-01-11"}
    ye = pd.DataFrame({t: ID[t].reindex(B.index).where(B.index >= s) for t, s in etf_names.items()}).mean(axis=1)
    g, to, cr, _ = basket_strategy(x, etf_names, expanding_sign(ye, x, min_obs=120), ID, start="2021-10-19")
    NV["n"] += 1
    STR["S3_btc_etf_gap_continuation"] = strat_stats(g, to, cr)

    # S4 futures-gap continuation for SPY / QQQ at the open (hourly futures 2024-08..): exploratory
    for fut, e in [("ES=F", "SPY"), ("NQ=F", "QQQ")]:
        fo = ho[fut].dropna()
        f16 = pd.Series(np.r_[np.nan, price_at(fo, fut_days[:-1], clf[:-1], tol="1min")], index=fut_days)
        f09 = pd.Series(price_at(fo, fut_days, ["09:00"] * len(fut_days), tol="1min"), index=fut_days)
        xf = np.log(f09 / f16).reindex(B.index)
        g, to, cr, _ = basket_strategy(xf, {e: "2024-08-09"}, expanding_sign(idr[e].reindex(B.index), xf, min_obs=120), idr, start="2024-08-09")
        NV["n"] += 1
        STR[f"S4_{fut}_gap_continuation_{e}"] = strat_stats(g, to, cr)

    # S5 LETF open-premium reversion entering at 10:30 (hourly 2024-26): long-short LETF vs L x underlying
    for e, u, Lv in [("TQQQ", "QQQ", 3), ("SQQQ", "QQQ", -3), ("SOXL", "SOXX", 3), ("SOXS", "SOXX", -3)]:
        He, Hu = hourly_anchor(e), hourly_anchor(u)
        days_ = He.index.intersection(Hu.index)
        days_ = days_[days_ <= LAST_DAY]
        dev = (on[e] - Lv * on[u]).reindex(days_)
        pe1030 = He["h1030"].reindex(days_) * dO[e].reindex(days_) / He["h0930"].reindex(days_)
        pu1030 = Hu["h1030"].reindex(days_) * dO[u].reindex(days_) / Hu["h0930"].reindex(days_)
        re_ = dC[e].reindex(days_) / pe1030 - 1
        ru_ = dC[u].reindex(days_) / pu1030 - 1
        pos = -np.sign(dev)
        g = (pos * (re_ - Lv * ru_)).dropna()   # $1 LETF vs $L underlying (approximately delta-neutral)
        to = pd.Series(2 * (1 + abs(Lv)), index=g.index)
        cr = pd.Series(2 * (cost_bp(e, None) + abs(Lv) * cost_bp(u, None)) / 1e4, index=g.index)
        NV["n"] += 1
        STR[f"S5_{e}_open_premium_reversion_entry_1030"] = strat_stats(g, to, cr)
    # S1 with a delayed entry (implementation-lag analog for an intraday signal): enter at 10:30 (hourly, 2024-26)
    Rrest = pd.DataFrame({t: PBh[t]["_r_rest"] for t in ["COIN", "MSTR", "MARA"]})
    g, to, cr, _ = basket_strategy(x, {"COIN": "2024-02-02", "MSTR": "2024-02-02", "MARA": "2024-02-02"}, dirS1, Rrest, start="2024-02-02")
    NV["n"] += 1
    STR["S1_delayed_entry_1030_2024_26"] = strat_stats(g, to, cr)
    g, to, cr, _ = basket_strategy(x, {"COIN": "2024-02-02", "MSTR": "2024-02-02", "MARA": "2024-02-02"}, dirS1, ID, start="2024-02-02")
    STR["S1_same_names_entry_open_2024_26"] = strat_stats(g, to, cr)
    # S6 tadpole (one-loop, sign-symmetric; POST-HOC): long the basket open->close when |z| > 1, flat otherwise
    zz = (x / x.rolling(250, min_periods=60).std().shift(1))
    big = (zz.abs() > 1).astype(float)
    g, to, cr, _ = basket_strategy(big.where(big > 0), BASKET, pd.Series(1.0, index=B.index), ID)
    NV["n"] += 1
    STR["S6_tadpole_long_after_big_btc_moves_POSTHOC"] = strat_stats(g, to, cr, base)
    res["F_strategies"] = STR

    # tadpole robustness (regression in A_basket): drop the 10 largest |x| days; winsorise x^2 at the 99th pct; halves
    x2 = x ** 2
    x2n = (x2 - x2.rolling(250, min_periods=60).mean().shift(1)).rename("x2_normal_ordered")
    TR = {}
    for per, (a, b) in {"2018-21": ("2018-01-01", "2021-12-31"), "2022-26": ("2022-01-01", LAST_DAY),
                        "2022-23": ("2022-01-01", "2023-12-31"), "2024-26": ("2024-01-01", LAST_DAY)}.items():
        sel = (B.index >= a) & (B.index <= b)
        top = x[sel].abs().nlargest(10).index
        sel_drop = sel & ~B.index.isin(top)
        w = x2n.clip(upper=x2n[sel].quantile(0.99))
        TR[per] = {"base": ols(yb[sel], pd.concat([x[sel], x2n[sel]], axis=1)),
                   "drop_top10_abs_x": ols(yb[sel_drop], pd.concat([x[sel_drop], x2n[sel_drop]], axis=1)),
                   "winsor99_x2": ols(yb[sel], pd.concat([x[sel], w[sel]], axis=1)),
                   "abs_x_instead": ols(yb[sel], pd.concat([x[sel], x.abs()[sel].rename("abs_x")], axis=1)),
                   "btc_self_x2": ols(x_id[sel], pd.concat([x[sel], x2n[sel]], axis=1)),
                   "spy_control_x2": ols(ID["SPY"].reindex(B.index)[sel], pd.concat([x[sel], x2n[sel]], axis=1)),
                   "top10_dates": [str(d.date()) for d in top]}
    res["A_tadpole_robustness"] = TR

    # ---------------------------------------------------------------- figures
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    segs = ["s_close_20", "s_20_04", "s_04_0925"]
    lab = ["close->20:00\n(after-hours)", "20:00->04:00\n(gate closed)", "04:00->09:25\n(pre-market)"]
    for k, per in enumerate(["2018-21", "2022-26"]):
        r = PB[per]["segments"]
        b_ = [r[s] for s in segs]; e_ = [abs(r[s] / r[s + "_t"]) * 1.96 if r[s + "_t"] else 0 for s in segs]
        axs[0].errorbar(np.arange(3) + (k - 0.5) * 0.2, b_, yerr=e_, fmt="o", capsize=4, label=per)
    axs[0].axhline(0, color="k", lw=0.7); axs[0].set_xticks(range(3)); axs[0].set_xticklabels(lab, fontsize=8)
    axs[0].set_title("Retarded propagator vs source time:\nbasket open->close on BTC segment return"); axs[0].legend(fontsize=8)
    names = ["COIN", "MSTR", "MARA", "RIOT", "IBIT", "BITO", "GBTC", "SPY"]
    ab = [A.get(f"{t}|2022-26", {}).get("absorb_beta", np.nan) for t in names]
    ib = [A.get(f"{t}|2022-26", {}).get("intraday_beta", np.nan) for t in names]
    ct = [A.get(f"{t}|2022-26", {}).get("cont", np.nan) for t in names]
    xx = np.arange(len(names))
    axs[1].bar(xx - 0.27, ab, 0.27, label="overnight (absorption) beta")
    axs[1].bar(xx, ib, 0.27, label="intraday BTC beta")
    axs[1].bar(xx + 0.27, ct, 0.27, label="continuation (open->close on x)")
    axs[1].set_xticks(xx); axs[1].set_xticklabels(names, fontsize=8); axs[1].axhline(0, color="k", lw=0.7)
    axs[1].set_title("2022-26: gate absorption vs continuation"); axs[1].legend(fontsize=7)
    g1, to1, cr1, _ = basket_strategy(x, BASKET, dirS1, ID)
    n1 = (g1 - cr1).cumsum()
    g2_, to2_, cr2_, _ = basket_strategy(s1, BASKET, dirS2, ID)
    n2 = (g2_ - cr2_).cumsum()
    axs[2].plot(n1.index, n1.values, label="S1 primary, net (sum of daily returns)")
    axs[2].plot(n2.index, n2.values, label="S2 evening segment (post-hoc), net")
    axs[2].plot(g1.index, g1.cumsum().values, ls=":", label="S1 gross")
    axs[2].axhline(0, color="k", lw=0.7); axs[2].legend(fontsize=7); axs[2].set_title("Crypto-equity basket: open->close strategies")
    plt.tight_layout()
    plt.savefig(core.RESULTS / "fig_N7_gated_propagator.png", dpi=120)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    bb = pd.DataFrame(bins)
    ax.bar(range(len(bb)), bb["basket_id_bp"], label="basket open->close (bp)")
    ax.plot(range(len(bb)), bb["btc_id_bp"], "ko-", label="BTC 09:30->close (bp)")
    ax.set_xticks(range(len(bb))); ax.set_xticklabels([f"({r.z_lo},{r.z_hi}]" for r in bb.itertuples()], fontsize=8)
    ax.set_xlabel("closed-hours BTC move, z-score"); ax.axhline(0, color="k", lw=0.7); ax.legend(fontsize=8)
    ax.set_title("Binned response 2018-2026 (descriptive)")
    plt.tight_layout(); plt.savefig(core.RESULTS / "fig_N7_binned.png", dpi=120); plt.close()

    for t in PBh:
        PBh[t].pop("_r_rest", None)
    P_ = PB
    res["summary"] = {
        "primary_slope_2018_26": P_["2018-26"]["PRIMARY_cont"], "primary_slope_2018_21": P_["2018-21"]["PRIMARY_cont"],
        "primary_slope_2022_26": P_["2022-26"]["PRIMARY_cont"], "primary_slope_2024_26": P_["2024-26"]["PRIMARY_cont"],
        "etf_absorption_2024_26": {t: A.get(f"{t}|2022-26", {}).get("absorb_r2") for t in ["IBIT", "FBTC", "BITO"]},
        "S1_gross_sharpe": STR["S1_basket_btc_gap_continuation_PRIMARY"]["gross"]["sharpe"],
        "S1_net_sharpe": STR["S1_basket_btc_gap_continuation_PRIMARY"]["net"]["sharpe"],
        "S1_perm_p": STR["S1_basket_btc_gap_continuation_PRIMARY"]["placebo_permutation"]["p_value_one_sided"],
        "verdicts": {
            "gate_absorption": "complete for BTC ETFs (R2 0.996) and futures->SPY/QQQ (beta 1.00); crypto stocks absorb with a "
                               "LOWER overnight beta than their intraday beta but show no continuation after 2022",
            "continuation": "2018-21 mild continuation (illiquid, sub-$2 MARA/RIOT; eaten by tick costs); 2022-26 zero",
            "segments": "evening (close->20:00) source continued in 2018-23, gone in 2024-26 (post spot-ETF); pre-market source reverses 2022-26",
            "tadpole": "x^2 term t~3 in 2022-26 but driven by ~10 crash days (drop them: t 0.8): artifact",
            "intraday_leadlag": "hourly null; 5-min distributed lag ~5-9% of beta, break-even 1-2 bp < costs",
            "letf_open_premium": "large intraday reversion of LETF/BTC-ETF opening premia, but measured from the auction print itself; "
                                 "entry at 10:30 leaves ~0.3-1 bp per unit traded"}}
    res["n_variants_script"] = NV["n"]
    res["n_variants_exploratory_scratch"] = EXPLORATORY_VARIANTS
    res["n_variants_total"] = NV["n"] + EXPLORATORY_VARIANTS
    res["runtime_sec"] = round(time.time() - t0, 1)
    res["license"] = BINANCE_LICENSE              # Binance Vision Dataset Terms v1.1: derived statistics stay CC BY-NC-SA
    res["attribution"] = BINANCE_ATTRIBUTION
    core.save_json(res, NAME)
    # console summary
    p = PB["2018-26"]["PRIMARY_cont"]
    print(f"PRIMARY 2018-26: slope {p['x']:.3f} t {p['x_t']:.2f} n {p['n']}; 2018-21 {PB['2018-21']['PRIMARY_cont']['x']:.3f} "
          f"(t {PB['2018-21']['PRIMARY_cont']['x_t']:.2f}); 2022-26 {PB['2022-26']['PRIMARY_cont']['x']:.3f} (t {PB['2022-26']['PRIMARY_cont']['x_t']:.2f})")
    for k, v in STR.items():
        at = v["gross"].get("ff_alpha_t")
        at = np.nan if at is None else at
        print(f"{k:55s} grossSR {v['gross']['sharpe']:.2f} t {v['gross']['t_nw']:.2f} netSR {v['net']['sharpe']:.2f} "
              f"alpha_t {at:.2f} BE {v['breakeven_bps']:.1f}bp TO {v['turnover_per_day']:.2f} "
              f"inc_t {v.get('incremental_alpha_t', np.nan):.2f} "
              f"sub {[(kk, round(vv['gross_sharpe'], 2)) for kk, vv in v['subperiods'].items()]}")
    print("variants", res["n_variants_total"], "runtime", res["runtime_sec"])


if __name__ == "__main__":
    main()
