"""Shared data access + evaluation utilities for the diagrammatic-alpha project.

Conventions
-----------
* All return panels are DataFrames indexed by date (DatetimeIndex), columns = assets, decimal returns.
* A *signal* S is known at the close of date t (uses data <= t only).  Its forward target is the
  return over (t, t+1+skip] -- by default the next period's return.  `skip=1` adds a one-period
  implementation lag (signal at t, trade at close t+1, earn t+2), the standard guard against
  stale-price / non-synchronous-trading lead-lag in daily portfolio data.
* `portfolio_returns` labels strategy returns by their REALISATION date, so factor regressions
  (`factor_alpha`) compare same-day strategy and factor returns.
* Long-short weights: cross-sectionally demeaned ranks, scaled to $1 long / $1 short (sum|w| = 2).
"""
from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
# Cboe index history files (<NAME>_History.csv): the one private copy the Cboe terms allow (DATA_LICENSES.md).
CBOE_RAW = ROOT / "data" / "raw" / "cboe_indices"
# Last date of the older copy that rounds 1-3 read. The files in CBOE_RAW repeat it row for row up to this date and
# add later days, so readers cut there by default and round 1-3 results stay the same. Caveat: src/fetch_cboe_indices.py
# overwrites these files in place, so a Cboe revision of an older row would change round 1-3 inputs; cboe_csv() checks
# the first bytes of each file against the round 1-3 copy (CBOE_ROUND3_PREFIX) and warns if they differ.
CBOE_ROUND3_END = "2026-12-29"
# (size in bytes, sha256) of the round 1-3 copy of each file; the current file must start with exactly these bytes.
CBOE_ROUND3_PREFIX = {
    "VIX": (476440, "546e093d19ba124f2531d806e926b5dc917d4195ddb38563e404dcf601b0a963"),
    "VIX3M": (221671, "e0dc4d0f742372c9b07287915f7f11886840190843812c8b64deaf7f763e35b1"),
    "VIX9D": (204212, "332e46cf8d174840c4d803ab5bceb2c80b446497b333527c14e76e7e25b7a4d0"),
    "VVIX": (110186, "354e2dafb188dd72eb375338a2d599b31d7a77b08be0fb989594a5e0c32d9cda"),
    "SKEW": (204610, "c64ee92dea7904ec2c4a9280e68bd5fcdd449ebb9c5ae0d68b0095a0e7e56a84"),
    "BXM": (140347, "1519887062409dd18bc197409938b5031ff1171677efa41874dbbf1b86c12b7d"),
    "PUT": (114963, "86a93bfb2d679701d04a69f1514b9c4a629e261298907abd9ca1861269778a76"),
    "BFLY": (224264, "304b96536d2eb4edbb549b7f8723fdf5fb0b083f07c78505f44fb5de12e58229"),
    "CNDR": (224320, "e47240de52ad58fe3335848b1e92255e3db9d1dd09a769a5f3eca1d8110a8193"),
}

SUBPERIODS = [("1926-07-01", "1962-12-31"), ("1963-01-01", "1989-12-31"), ("1990-01-01", "2004-12-31"),
              ("2005-01-01", "2014-12-31"), ("2015-01-01", "2026-12-31")]
PPY = {"d": 252, "w": 52, "m": 12}


# ----------------------------------------------------------------------------- data
def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(CLEAN / f"{name}.parquet")


def factors(freq: str = "d") -> pd.DataFrame:
    # weekly factors are compounded from DAILY factors (bug fix: previously compounded the monthly file)
    f = load("factors_m" if freq == "m" else "factors_d")
    if freq == "w":
        f = compound(f, "W-FRI")
    return f


def industries(n: int = 49, weight: str = "vw", freq: str = "d", excess: bool = True) -> pd.DataFrame:
    """French industry portfolios. Missing (pre-existence) industries are NaN."""
    if freq == "m":
        R = load(f"ind{n}_{weight}_m")
    else:
        R = load(f"ind{n}_{weight}_d")
    if excess:
        rf = factors("d" if freq != "m" else "m")["RF"].reindex(R.index)
        R = R.sub(rf, axis=0)
    if freq == "w":
        R = compound(R, "W-FRI")
    return R


def compound(R: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Compound simple returns to a lower frequency (NaN if all missing in the bucket)."""
    g = (1 + R).resample(rule)
    out = g.prod(min_count=1) - 1
    cnt = R.notna().resample(rule).sum()
    return out.where(cnt > 0)


def _check_round3_prefix(name: str, path: Path) -> None:
    """Warn if the file no longer starts with the bytes of its round 1-3 copy (Cboe revised an older row)."""
    rec = CBOE_ROUND3_PREFIX.get(name)
    if rec is None or not path.exists():
        return
    n, sha = rec
    with open(path, "rb") as fh:
        head = fh.read(n)
    if len(head) < n or hashlib.sha256(head).hexdigest() != sha:
        warnings.warn(f"{path.name}: the first {n:,} bytes differ from the round 1-3 copy (an older row was revised "
                      "or the file was replaced), so round 1-3 inputs read through cboe_csv() have changed.",
                      stacklevel=3)


def cboe_csv(name: str, end: str | None = CBOE_ROUND3_END) -> pd.DataFrame:
    """CBOE_RAW/<name>_History.csv as pd.read_csv returns it, without the rows dated after `end`.
    The default `end` keeps round 1-3 inputs unchanged as long as Cboe does not revise older rows (checked against
    CBOE_ROUND3_PREFIX, with a warning); end=None returns the whole file."""
    path = CBOE_RAW / f"{name}_History.csv"
    if end is not None:
        _check_round3_prefix(name, path)
    df = pd.read_csv(path)
    if end is not None:
        df = df[pd.to_datetime(df["DATE"], format="%m/%d/%Y") <= pd.Timestamp(end)]
    return df


def vix(end: str | None = CBOE_ROUND3_END) -> pd.Series:
    """Cboe VIX close from CBOE_RAW, up to `end` (see cboe_csv)."""
    v = cboe_csv("VIX", end)
    v.index = pd.to_datetime(v["DATE"], format="%m/%d/%Y")
    return v["CLOSE"].rename("VIX")


# ----------------------------------------------------------------------------- signals -> portfolios
def cs_rank_weights(S: pd.DataFrame, min_assets: int = 5) -> pd.DataFrame:
    """Demeaned cross-sectional ranks scaled to sum|w| = 2 ($1 long, $1 short)."""
    r = S.rank(axis=1)
    r = r.sub(r.mean(axis=1), axis=0)
    scale = r.abs().sum(axis=1) / 2.0
    W = r.div(scale.replace(0, np.nan), axis=0)
    W[S.notna().sum(axis=1) < min_assets] = np.nan
    return W


def cs_linear_weights(S: pd.DataFrame, min_assets: int = 5) -> pd.DataFrame:
    """Demeaned signal values (not ranks) scaled to sum|w| = 2."""
    r = S.sub(S.mean(axis=1), axis=0)
    scale = r.abs().sum(axis=1) / 2.0
    W = r.div(scale.replace(0, np.nan), axis=0)
    W[S.notna().sum(axis=1) < min_assets] = np.nan
    return W


def forward(R: pd.DataFrame, skip: int = 0) -> pd.DataFrame:
    """Return realised over the period after the signal date (+ `skip` periods lag)."""
    return R.shift(-(1 + skip))


def portfolio_returns(W: pd.DataFrame, R: pd.DataFrame, skip: int = 0, index_by: str = "realized") -> pd.Series:
    """Weights W formed at the close of t applied to the return realised over period t+1+skip.

    index_by='realized' (default) labels each return by the date it is REALISED (t+1+skip), so it
    lines up with factor returns of the same date in `factor_alpha` and with subperiod cuts.
    index_by='formation' labels by the formation date t.
    W must share R's index (same calendar); W is reindexed onto R.index.
    """
    W = W.reindex(R.index)
    Rf = forward(R, skip)
    pr = (W * Rf).sum(axis=1, min_count=1)
    valid = W.notna().any(axis=1) & Rf.notna().any(axis=1)
    pr = pr.where(valid)
    if index_by == "realized":
        realized_dates = pd.Series(R.index, index=R.index).shift(-(1 + skip))
        pr.index = pd.DatetimeIndex(realized_dates.values)
        pr = pr[pr.index.notna()]
    return pr.dropna()


def turnover(W: pd.DataFrame, R: pd.DataFrame | None = None) -> pd.Series:
    """One-way-ish turnover sum|w_t - w_{t-1}^drift| per rebalance (drift ignored if R None)."""
    Wf = W.fillna(0.0)
    if R is not None:
        Rr = R.reindex_like(Wf).fillna(0.0)
        drifted = Wf.shift(1) * (1 + Rr)
        drifted = drifted.div(drifted.abs().sum(axis=1).replace(0, np.nan) / 2.0, axis=0).fillna(0.0)
        return (Wf - drifted).abs().sum(axis=1)
    return Wf.diff().abs().sum(axis=1)


def ic_series(S: pd.DataFrame, R: pd.DataFrame, skip: int = 0, method: str = "spearman") -> pd.Series:
    Rf = forward(R, skip).reindex_like(S)
    if method == "spearman":
        a = S.rank(axis=1)
        b = Rf.where(S.notna()).rank(axis=1)
        a = a.where(b.notna())
    else:
        a, b = S.where(Rf.notna()), Rf.where(S.notna())
    a = a.sub(a.mean(axis=1), axis=0)
    b = b.sub(b.mean(axis=1), axis=0)
    num = (a * b).sum(axis=1)
    den = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
    ic = num / den.replace(0, np.nan)
    return ic.dropna()


# ----------------------------------------------------------------------------- statistics
def nw_tstat(x: pd.Series, lags: int | None = None) -> float:
    x = pd.Series(x).dropna()
    if len(x) < 10:
        return np.nan
    if lags is None:
        lags = int(np.floor(4 * (len(x) / 100) ** (2 / 9)))
    m = sm.OLS(x.values, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(m.tvalues[0])


def factor_alpha(pr: pd.Series, freq: str = "d", model: str = "auto", lags: int | None = None) -> dict:
    """Regress strategy returns on FF factors (+UMD, STR). Returns annualised alpha, NW t, betas, R2."""
    F = factors(freq)
    df = pd.concat([pr.rename("y"), F], axis=1, join="inner").dropna(subset=["y", "MKT", "SMB", "HML"])
    cols = ["MKT", "SMB", "HML", "UMD", "STR"]
    if model == "auto":
        if df[["RMW", "CMA"]].notna().mean().min() > 0.95:
            cols = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]
    elif model == "ff5":
        cols = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]
    df = df.dropna(subset=cols)
    if len(df) < 30:
        return {"alpha_ann": np.nan, "alpha_t": np.nan, "n": len(df)}
    if lags is None:
        lags = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    X = sm.add_constant(df[cols])
    m = sm.OLS(df["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    ppy = PPY[freq]
    return {"alpha_ann": float(m.params["const"] * ppy), "alpha_t": float(m.tvalues["const"]),
            "betas": {c: round(float(m.params[c]), 3) for c in cols}, "r2": float(m.rsquared),
            "model": "+".join(cols), "n": int(len(df))}


def perf(pr: pd.Series, freq: str = "d", W: pd.DataFrame | None = None, R: pd.DataFrame | None = None,
         alpha: bool = True) -> dict:
    """Summary statistics for a long-short return series."""
    pr = pr.dropna()
    ppy = PPY[freq]
    out = {"start": str(pr.index.min().date()) if len(pr) else None,
           "end": str(pr.index.max().date()) if len(pr) else None, "n": int(len(pr)),
           "mean_ann": float(pr.mean() * ppy), "vol_ann": float(pr.std() * np.sqrt(ppy)),
           "sharpe": float(pr.mean() / pr.std() * np.sqrt(ppy)) if pr.std() > 0 else np.nan,
           "t_nw": nw_tstat(pr)}
    cum = (1 + pr).cumprod()
    out["max_dd"] = float((cum / cum.cummax() - 1).min()) if len(cum) else np.nan
    if W is not None:
        # pr is indexed by realisation date; turnover is measured on formation-date weights whose
        # returns fall inside pr's window (formation date = one period before realisation).
        Wr = W.reindex(R.index) if R is not None else W
        to = turnover(Wr, R)
        to = to[Wr.notna().any(axis=1)]
        pos = Wr.index.get_indexer([pr.index.min()])
        first_form = Wr.index[max(pos[0] - 1, 0)] if pos[0] >= 0 else pr.index.min()
        to = to.loc[first_form:pr.index.max()]
        out["turnover_per_period"] = float(to.mean())
        # break-even one-way cost (bps) that sets mean return to zero
        out["breakeven_bps"] = float(pr.mean() / to.mean() * 1e4) if to.mean() > 0 else np.nan
    if alpha:
        out["ff"] = factor_alpha(pr, freq)
    return out


def subperiod_perf(pr: pd.Series, freq: str = "d", periods=SUBPERIODS, **kw) -> dict:
    res = {}
    for a, b in periods:
        x = pr.loc[a:b]
        if len(x) > 50:
            res[f"{a[:4]}-{b[:4]}"] = perf(x, freq, **kw)
    return res


def oos_r2(pred: pd.DataFrame, R: pd.DataFrame, skip: int = 0, demean_cs: bool = True) -> float:
    """Pooled out-of-sample R^2 of forecasts vs realised next-period returns (benchmark: 0,
    or the cross-sectional mean when demean_cs=True, i.e. a pure relative-value test)."""
    Rf = forward(R, skip).reindex_like(pred)
    P, Y = pred.copy(), Rf.copy()
    mask = P.notna() & Y.notna()
    P, Y = P.where(mask), Y.where(mask)
    if demean_cs:
        P = P.sub(P.mean(axis=1), axis=0)
        Y = Y.sub(Y.mean(axis=1), axis=0)
    # optimal scalar shrink is NOT applied (pure OOS).  Report raw R2.
    sse = ((Y - P) ** 2).sum().sum()
    sst = (Y ** 2).sum().sum()
    return float(1 - sse / sst)


def save_json(obj, name: str, directory=None):
    """Write obj to <directory>/<name>.json; directory defaults to results/. Files that may not be published (near-raw
    series, see DATA_LICENSES.md) go to data/private_results/ (data_terms.PRIVATE_RESULTS), which is git-ignored."""
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, (pd.Timestamp,)):
            return str(o)
        raise TypeError(type(o))
    d = RESULTS if directory is None else Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.json"
    p.write_text(json.dumps(obj, indent=2, default=conv))
    return p


def fmt(d: dict) -> str:
    ff = d.get("ff", {})
    return (f"{d.get('start')}..{d.get('end')} SR={d['sharpe']:.2f} mean={d['mean_ann']*100:.2f}%/yr "
            f"t={d['t_nw']:.2f} | alpha={ff.get('alpha_ann', np.nan)*100:.2f}%/yr t_a={ff.get('alpha_t', np.nan):.2f}"
            + (f" | TO={d['turnover_per_period']:.2f} BE={d['breakeven_bps']:.1f}bp" if 'turnover_per_period' in d else ""))
