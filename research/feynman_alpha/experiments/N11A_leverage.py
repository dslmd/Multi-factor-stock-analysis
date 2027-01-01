"""N11A helper: time-varying leverage for the single-stock LETFs used by N11.

* y3 funds: data/clean/y3_leverage_history.csv (authoritative).
* 'extra' Yahoo funds (data/cache_N11/extra_letf_raw.pkl): leverage per regime, estimated by
  binary segmentation of the regression r_letf = a + b r_und + e (sup-F change-point test), with each
  segment's beta rounded to the nearest 0.25.  Rolling 63-day betas are reported alongside.
* The same algorithm is run on the y3 funds and compared with the y3 history (validation).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
C11 = ROOT / "data" / "cache_N11"
CACHE = ROOT / "data" / "cache_N11A"
CACHE.mkdir(exist_ok=True)

EXCLUDE_EXTRA = {"COSG", "MARU", "CRMX", "CRWG"}   # as in N11


def _ssr_fit(y, x):
    """OLS with intercept; returns (ssr, beta)."""
    n = len(y)
    if n < 3:
        return np.inf, np.nan
    xm, ym = x.mean(), y.mean()
    sxx = ((x - xm) ** 2).sum()
    if sxx <= 0:
        return np.inf, np.nan
    b = ((x - xm) * (y - ym)).sum() / sxx
    a = ym - b * xm
    e = y - a - b * x
    return float((e ** 2).sum()), float(b)


def _best_split(y, x, min_seg):
    """Sup-F single break in slope+intercept via cumulative sums (O(n))."""
    n = len(y)
    if n < 2 * min_seg:
        return None
    cx, cy = np.cumsum(x), np.cumsum(y)
    cxx, cxy, cyy = np.cumsum(x * x), np.cumsum(x * y), np.cumsum(y * y)

    def ssr_range(i0, i1):  # [i0, i1)
        m = i1 - i0
        sx = cx[i1 - 1] - (cx[i0 - 1] if i0 > 0 else 0)
        sy = cy[i1 - 1] - (cy[i0 - 1] if i0 > 0 else 0)
        sxx = cxx[i1 - 1] - (cxx[i0 - 1] if i0 > 0 else 0)
        sxy = cxy[i1 - 1] - (cxy[i0 - 1] if i0 > 0 else 0)
        syy = cyy[i1 - 1] - (cyy[i0 - 1] if i0 > 0 else 0)
        vxx = sxx - sx * sx / m
        vxy = sxy - sx * sy / m
        vyy = syy - sy * sy / m
        b = vxy / vxx
        return vyy - b * vxy, b

    ssr0, b0 = ssr_range(0, n)
    best = None
    for t in range(min_seg, n - min_seg + 1):
        s1, b1 = ssr_range(0, t)
        s2, b2 = ssr_range(t, n)
        s = s1 + s2
        F = ((ssr0 - s) / 2.0) / (s / (n - 4))
        if best is None or F > best[0]:
            best = (F, t, b1, b2)
    return best


def segment(y: np.ndarray, x: np.ndarray, min_seg: int = 30, fcrit: float = 30.0, max_depth: int = 4):
    """Binary segmentation.  A split is kept if sup-F > fcrit AND the rounded (0.25) leverage differs."""
    out = []

    def rec(i0, i1, depth):
        best = _best_split(y[i0:i1], x[i0:i1], min_seg) if depth < max_depth else None
        if best is not None:
            F, t, b1, b2 = best
            if F > fcrit and round(b1 * 4) != round(b2 * 4):
                rec(i0, i0 + t, depth + 1)
                rec(i0 + t, i1, depth + 1)
                return
        s, b = _ssr_fit(y[i0:i1], x[i0:i1])
        out.append((i0, i1, b))

    rec(0, len(y), 0)
    out.sort()
    # merge adjacent segments with the same rounded leverage
    merged = []
    for i0, i1, b in out:
        L = round(b * 4) / 4
        if merged and merged[-1][3] == L:
            j0 = merged[-1][0]
            s, bb = _ssr_fit(y[j0:i1], x[j0:i1])
            merged[-1] = (j0, i1, bb, L)
        else:
            merged.append((i0, i1, b, L))
    return merged


def fund_returns(px: pd.Series, und: pd.Series):
    rl = px.dropna().pct_change()
    ru = und.dropna().pct_change()
    d = pd.concat([rl.rename("l"), ru.rename("u")], axis=1, sort=True).dropna()
    d = d[(d.l.abs() < 0.8) & (d.u.abs() < 0.6)]
    if len(d) > 40:  # drop glitches: residual > 10 MAD from the full-sample fit (stale/bad prints)
        b = np.polyfit(d.u.values, d.l.values, 1)
        e = d.l - np.polyval(b, d.u)
        mad = (e - e.median()).abs().median() * 1.4826
        d = d[(e - e.median()).abs() < 10 * max(mad, 1e-4)]
    return d


def regimes_for(px: pd.Series, und: pd.Series, ticker: str, underlying: str, min_seg=30, fcrit=30.0):
    d = fund_returns(px, und)
    if len(d) < 40:
        return [], d
    segs = segment(d.l.values, d.u.values, min_seg=min_seg, fcrit=fcrit)
    rows = []
    for i0, i1, b, L in segs:
        rows.append({"ticker": ticker, "underlying": underlying, "start": d.index[i0].date().isoformat(),
                     "end": d.index[i1 - 1].date().isoformat(), "beta": round(float(b), 4), "leverage": float(L),
                     "n": int(i1 - i0)})
    return rows, d


def rolling_beta(d: pd.DataFrame, w=63):
    return d.l.rolling(w, min_periods=40).cov(d.u) / d.u.rolling(w, min_periods=40).var()


def extra_funds_used_by_n11() -> pd.DataFrame:
    ex = pd.read_csv(C11 / "extra_letf_map.csv")
    return ex[(ex.r2 > 0.9) & ~ex.ticker.isin(EXCLUDE_EXTRA)].copy()


def n11_original_leverage() -> pd.DataFrame:
    """Exactly N11's letf_map() leverage, but with the y3 meta leverage as it was when N11 ran
    (TSLQ = -1; all others as in today's meta)."""
    meta = pd.read_csv(CLEAN / "y3_meta.csv", index_col=0)
    m1 = meta[(meta.category == "letf_stock") & ~meta.index.str.endswith(".L")][["underlying", "leverage"]].copy()
    m1.loc["TSLQ", "leverage"] = -1.0          # value N11 used (results/N11...json letf_map)
    m1["source"] = "y3"
    ex = extra_funds_used_by_n11()
    lev = np.where(ex.beta.abs() < 1.3, np.round(ex.beta, 1), np.round(ex.beta * 2) / 2)
    m2 = pd.DataFrame({"underlying": ex.underlying.values, "leverage": lev, "source": "yahoo_extra"}, index=ex.ticker.values)
    return pd.concat([m1, m2])


def estimate_all(min_seg=30, fcrit=30.0):
    """Returns (extra_regimes DataFrame, y3_validation list, rolling-beta summaries)."""
    A = pd.read_parquet(CLEAN / "y3_daily_adjclose.parquet")
    ex = pd.read_pickle(C11 / "extra_letf_raw.pkl")
    exA = ex["Adj Close"]
    ext = extra_funds_used_by_n11()
    rows, roll = [], {}
    for _, r in ext.iterrows():
        rr, d = regimes_for(exA[r.ticker], A[r.underlying], r.ticker, r.underlying, min_seg, fcrit)
        rows += rr
        rb = rolling_beta(d).dropna()
        roll[r.ticker] = {"first63": round(float(rb.iloc[0]), 3) if len(rb) else None,
                          "last63": round(float(rb.iloc[-1]), 3) if len(rb) else None,
                          "min": round(float(rb.min()), 3) if len(rb) else None,
                          "max": round(float(rb.max()), 3) if len(rb) else None}
    extra = pd.DataFrame(rows)
    # validation on y3 single-stock funds with known history
    hist = pd.read_csv(CLEAN / "y3_leverage_history.csv")
    meta = pd.read_csv(CLEAN / "y3_meta.csv", index_col=0)
    y3f = meta[(meta.category == "letf_stock") & ~meta.index.str.endswith(".L")].index
    val = []
    for k in y3f:
        u = meta.loc[k, "underlying"]
        rr, d = regimes_for(A[k], A[u], k, u, min_seg, fcrit)
        h = hist[hist.ticker == k][["start", "end", "leverage"]].to_dict("records")
        est = [{"start": x["start"], "end": x["end"], "leverage": x["leverage"], "beta": x["beta"]} for x in rr]
        same_n = len(est) == len(h)
        lev_match = same_n and all(abs(a["leverage"] - b["leverage"]) < 1e-9 for a, b in zip(est, h))
        date_err = None
        if same_n and len(h) > 1:
            date_err = [int(abs((pd.Timestamp(a["start"]) - pd.Timestamp(b["start"])).days)) for a, b in zip(est[1:], h[1:])]
        val.append({"ticker": k, "history": h, "estimated": est, "n_regimes_match": same_n,
                    "leverage_match": lev_match, "break_date_error_days": date_err})
    return extra, val, roll


def leverage_frame(idx: pd.DatetimeIndex, tickers, mode: str, extra_regimes: pd.DataFrame | None = None) -> pd.DataFrame:
    """Date x ticker leverage.  mode='original' (N11 constants) or 'corrected' (time-varying)."""
    orig = n11_original_leverage()
    out = pd.DataFrame(index=idx, columns=list(tickers), dtype=float)
    if mode == "original":
        for k in tickers:
            out[k] = float(orig.loc[k, "leverage"])
        return out
    hist = pd.read_csv(CLEAN / "y3_leverage_history.csv")
    for k in tickers:
        reg = hist[hist.ticker == k]
        if not len(reg) and extra_regimes is not None:
            reg = extra_regimes[extra_regimes.ticker == k]
        if not len(reg):
            out[k] = float(orig.loc[k, "leverage"])
            continue
        reg = reg.sort_values("start")
        s = pd.Series(np.nan, index=idx)
        for i, (_, r) in enumerate(reg.iterrows()):
            a = pd.Timestamp(r.start) if i > 0 else idx[0]
            nxt = reg.iloc[i + 1].start if i + 1 < len(reg) else None
            b = (pd.Timestamp(nxt) - pd.Timedelta(days=1)) if nxt is not None else idx[-1]
            s.loc[(idx >= a) & (idx <= b)] = float(r.leverage)
        out[k] = s.ffill().bfill()
    return out
