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

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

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


def vix() -> pd.Series:
    p = ROOT / "data" / "raw" / "other" / "VIX_History.csv"
    v = pd.read_csv(p)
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
