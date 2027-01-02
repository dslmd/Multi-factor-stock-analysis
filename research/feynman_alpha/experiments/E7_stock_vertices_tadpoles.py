#!/usr/bin/env python3
"""E7 -- stock-level CONNECTED VERTICES and TADPOLES (Yahoo S&P1500; SURVIVORSHIP-BIASED; exploratory).

Diagram dictionary used here (signal known at the close of the formation date t):
  REV    2-point self propagator   : own past-period return r                      -> next-period return
  AVOL   1-point volume source     : abnormal $ volume AV = log(avg daily $vol in period / trailing 12-period avg)
  PEER   2-point cross propagator  : equal-weighted GICS sub-industry peer return (ex self, >=3 peers)
  V_rAV  connected 3-point vertex  : Wick normal-ordered :r*AV: = residual of z(r)*z(AV) on [1, z(r), z(AV)]
                                     in every cross-section (winsorised, then re-orthogonalised => exactly
                                     orthogonal to its own lower-order terms)
  V_PAV  cross-asset vertex        : :peer*AV:      V_PHL : :peer*log(range):   (range = mean daily (H-L)/C in period)
  NL_rr  own non-linearity control : :r*|r|: residual on [1, z(r)] (a volume vertex can be confused with it,
                                     because |r| and AV are correlated)
  TAD_*  tadpoles (one loop)       : fluctuation-shifted mean: RV21 (std of daily ret), MAX21, HL21 (mean range)
Portfolios: rank weights (core.cs_rank_weights) and, for vertices, LINEAR weights on the normal-ordered signal
(*_lin): the only construction that keeps the connected portfolio exactly orthogonal to its legs (rank weighting is
a non-linear map that re-introduces reversal exposure).
Protocol
  * weekly (last trading day of each W-FRI week) = main frequency, monthly = secondary; realisation dates 2000-2026
  * design 2000-2007, validation 2008-2026, recent 2015-2026 (cut by REALISATION date)
  * skip = 0 and 1 TRADING DAY (holding window shifted by one day); factor alpha vs MKT SMB HML RMW CMA UMD STR
    compounded from DAILY French factors over identical windows (weekly + monthly); monthly additionally vs the
    French MONTHLY factors (alpha_*_ffm; skip-1 windows matched to the month holding 20 of their ~21 days)
  * baseline signs fixed a priori from the literature (REV -, AVOL +, PEER +, TAD -);
    vertex signs fixed by the sign of the design-period Fama-MacBeth slope with the 1-day-skip target
  * universe each formation date: valid signals and trailing average $ volume >= cross-sectional 10th pct
  * returns recomputed from Yahoo adjusted close with data-error masks only (|r|>75%, isolated spike-reversal);
    the shared stk_ret_d additionally masks days with SPLIT-ADJUSTED close < $2 -- a look-ahead filter that drops
    future multi-splitters (AAPL<2005, NVDA<2016 ...) and crash days inside holding windows -> robustness run only
  * survivorship diagnostic: current S&P500 members (a) at all dates, (b) only after their Wikipedia 'Date added'
    (removes the future-inclusion look-ahead, not the future-deletion bias); needs E7_fetch_sp500_added.py output
Output: results/E7_stock_vertices_tadpoles.json (summary statistics; provisional, built on Yahoo data) and
data/private_results/E7_stock_vertices_tadpoles.json (full copy including the skip-1 return series 'series_skip1',
not published: near-raw series derived from Yahoo data, see DATA_LICENSES.md).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402
from data_terms import PRIVATE_RESULTS, rel  # noqa: E402

warnings.filterwarnings("ignore")
T0 = time.time()
RNG = np.random.default_rng(20261230)
START = "1998-01-01"
PER = {"full": ("2000-01-01", "2026-12-31"), "design": ("2000-01-01", "2007-12-31"),
       "valid": ("2008-01-01", "2026-12-31"), "recent": ("2015-01-01", "2026-12-31")}
FCOLS = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]
SKIPS = (0, 1)
VARIANTS: list[str] = []          # every candidate strategy / FM specification evaluated (placebos excluded)


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


# =============================================================================== data
ret_sh = core.load("stk_ret_d")
COLS, IDX_ALL = ret_sh.columns, ret_sh.index
ac = pd.read_parquet(core.CLEAN / "yahoo_adjclose.parquet").reindex(columns=COLS)
r_raw = ac.pct_change(fill_method=None)
del ac
spike = (r_raw.abs() > 0.4) & (r_raw.shift(-1).abs() > 0.3) & (np.sign(r_raw) != np.sign(r_raw.shift(-1)))
bad = (r_raw.abs() > 0.75) | spike | spike.shift(1, fill_value=False)
r_d = r_raw.mask(bad).reindex(IDX_ALL).loc[START:]
del r_raw, spike, bad
DATES = r_d.index
T, N = r_d.shape
R = r_d.values.astype(np.float64)
del r_d
RSH = ret_sh.loc[START:].reindex(DATES).values.astype(np.float64)
del ret_sh
DV = core.load("stk_dollarvol_d").reindex(index=DATES, columns=COLS).values.astype(np.float64)
HL = core.load("stk_hlrange_d").reindex(index=DATES, columns=COLS).values.astype(np.float64)
HL[HL <= 0] = np.nan
UNI = pd.read_csv(core.CLEAN / "stk_universe.csv", index_col=0).reindex(COLS)
SEC = pd.factorize(UNI["sector"])[0]
SUB = pd.factorize(UNI["subindustry"])[0]
FD = core.factors("d").reindex(DATES)[FCOLS + ["RF"]].values.astype(np.float64)
FMONTH = core.factors("m")[FCOLS]
SP_FILE = ROOT / "data" / "raw" / "other" / "sp500_date_added_wikipedia.csv"
if SP_FILE.exists():
    _sp = pd.read_csv(SP_FILE, parse_dates=["date_added"]).drop_duplicates("yticker").set_index("yticker")
    ADDED = _sp["date_added"].reindex(COLS).values.astype("datetime64[ns]")
else:
    ADDED = None
extra_obs = int((np.isfinite(R) & ~np.isfinite(RSH)).sum())
log(f"daily panel {T}x{N}; extra valid stock-days vs shared stk_ret_d (no split-adj $2 mask): {extra_obs}; "
    f"S&P500 date-added file: {ADDED is not None}")


# =============================================================================== window helpers
def wstat(X, a, b, fn, min_cnt):
    """fn over rows (a_k, b_k] of X for each k; NaN where fewer than min_cnt finite values."""
    out = np.full((len(a), X.shape[1]), np.nan)
    for k in range(len(a)):
        i, j = int(a[k]), int(b[k])
        if j < 0 or j <= i or j >= X.shape[0]:
            continue
        blk = X[max(i + 1, 0):j + 1]
        cnt = np.isfinite(blk).sum(0)
        v = fn(blk)
        v[cnt < min_cnt] = np.nan
        out[k] = v
    return out


def comp(blk):
    return np.prod(1.0 + np.nan_to_num(blk), axis=0) - 1.0


def fwin(a, b):
    """Daily factors compounded over exactly the same windows (complete factor data required)."""
    out = np.full((len(a), FD.shape[1]), np.nan)
    for k in range(len(a)):
        i, j = int(a[k]), int(b[k])
        if j < 0 or j <= i:
            continue
        blk = FD[i + 1:j + 1]
        if np.isfinite(blk).all():
            out[k] = np.prod(1.0 + blk, axis=0) - 1.0
    return out


def calendar(freq):
    per = DATES.to_period(freq).asi8
    pos = np.flatnonzero(per[1:] != per[:-1])        # last trading day of each complete period
    prev = np.r_[-1, pos[:-1]]
    cal = {"pos": pos, "prev": prev, "fdates": DATES[pos], "K": len(pos),
           "ppy": 52 if freq.startswith("W") else 12}
    for s in SKIPS:
        a = np.r_[pos[:-1] + s, -9]
        b = np.r_[pos[1:] + s, -9]
        cal[f"R{s}"] = wstat(R, a, b, comp, 1)
        cal[f"RSH{s}"] = wstat(RSH, a, b, comp, 1)
        cal[f"F{s}"] = fwin(a, b)
        cal[f"rd{s}"] = pd.DatetimeIndex([DATES[j] if j >= 0 else pd.NaT for j in b])
    cal["Rform"] = wstat(R, prev, pos, comp, 1)
    return cal


def peer_return(rr, min_peers=3):
    ok = np.isfinite(rr)
    x = np.where(ok, rr, 0.0)
    G = SUB.max() + 1
    M = np.zeros((N, G))
    M[np.arange(N), SUB] = 1.0
    ps = (x @ M)[:, SUB] - x
    pn = (ok.astype(float) @ M)[:, SUB] - ok
    P = ps / np.where(pn > 0, pn, np.nan)
    P[pn < min_peers] = np.nan
    return P


def zs(X, mask, w=0.01):
    """cross-sectional winsorise (1/99 pct) + z-score within mask."""
    X = np.where(mask & np.isfinite(X), X, np.nan)
    lo = np.nanquantile(X, w, axis=1, keepdims=True)
    hi = np.nanquantile(X, 1 - w, axis=1, keepdims=True)
    X = np.clip(X, lo, hi)
    mu = np.nanmean(X, axis=1, keepdims=True)
    sd = np.nanstd(X, axis=1, keepdims=True)
    return (X - mu) / np.where(sd > 0, sd, np.nan)


def normal_order(y, basis, mask, min_n=50, w=0.01):
    """Wick normal ordering: residual of y on [1, basis...] in every cross-section; winsorise 1/99;
    re-orthogonalise (so the result is EXACTLY orthogonal to 1 and to every leg); scale to unit variance."""
    out = np.full(y.shape, np.nan)
    for k in range(y.shape[0]):
        m = mask[k] & np.isfinite(y[k])
        for B in basis:
            m &= np.isfinite(B[k])
        if m.sum() < min_n:
            continue
        A = np.column_stack([np.ones(m.sum())] + [B[k, m] for B in basis])
        e = y[k, m] - A @ np.linalg.lstsq(A, y[k, m], rcond=None)[0]
        lo, hi = np.quantile(e, [w, 1 - w])
        e = np.clip(e, lo, hi)
        e = e - A @ np.linalg.lstsq(A, e, rcond=None)[0]
        sd = e.std()
        if sd > 0:
            out[k, m] = e / sd
    return out


def permute_rows(b, mask, rng, bins=None, nb=10):
    """placebo: same-date permutation of b across stocks (optionally within deciles of `bins`)."""
    out = np.full(b.shape, np.nan)
    for k in range(b.shape[0]):
        ok = mask[k] & np.isfinite(b[k])
        if bins is not None:
            ok &= np.isfinite(bins[k])
        ii = np.flatnonzero(ok)
        if len(ii) < 2:
            continue
        if bins is None:
            out[k, ii] = b[k, rng.permutation(ii)]
        else:
            q = np.floor(pd.Series(bins[k, ii]).rank(method="first").values / (len(ii) + 1) * nb).astype(int)
            for g in np.unique(q):
                jj = ii[q == g]
                out[k, jj] = b[k, rng.permutation(jj)]
    return out


# =============================================================================== statistics
def nw_t(x):
    return core.nw_tstat(pd.Series(x).dropna())


def alpha_reg(y, X, ppy):
    df = pd.concat([y.rename("y"), X], axis=1, join="inner").dropna()
    if len(df) < 30:
        return {"alpha_ann": np.nan, "alpha_t": np.nan, "n": len(df)}
    lags = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    m = sm.OLS(df["y"], sm.add_constant(df.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    out = {"alpha_ann": float(m.params["const"] * ppy), "alpha_t": float(m.tvalues["const"]), "n": int(len(df)),
           "r2": float(m.rsquared)}
    out["betas"] = {c: [round(float(m.params[c]), 3), round(float(m.tvalues[c]), 2)] for c in X.columns
                    if c not in FCOLS}
    return out


def ffm_frame(idx, s):
    """French MONTHLY factors matched to monthly holding windows labelled by realisation date."""
    lab = (idx - pd.Timedelta(days=7 if s == 1 else 0)).to_period("M").end_time.normalize()
    F2 = FMONTH.reindex(lab)
    F2.index = idx
    return F2


def perf_c(pr, F, ppy, to=None, F2=None):
    pr = pr.dropna()
    if len(pr) < 30:
        return {}
    sd = pr.std()
    out = {"n": int(len(pr)), "mean_ann": float(pr.mean() * ppy), "vol_ann": float(sd * np.sqrt(ppy)),
           "sharpe": float(pr.mean() / sd * np.sqrt(ppy)) if sd > 0 else np.nan, "t_nw": nw_t(pr)}
    a = alpha_reg(pr, F[FCOLS], ppy)
    out["alpha_ann"], out["alpha_t"] = a["alpha_ann"], a["alpha_t"]
    if F2 is not None:
        a2 = alpha_reg(pr, F2[FCOLS], ppy)
        out["alpha_ann_ffm"], out["alpha_t_ffm"] = a2["alpha_ann"], a2["alpha_t"]
    if to is not None and len(to.dropna()):
        out["turnover"] = float(to.mean())
        out["breakeven_bps"] = float(pr.mean() / to.mean() * 1e4) if to.mean() > 0 else np.nan
    return out


def fm(y, Xs, mask, min_n=100):
    K = y.shape[0]
    p = len(Xs)
    M = mask & np.isfinite(y)
    for X in Xs:
        M &= np.isfinite(X)
    B = np.full((K, p + 1), np.nan)
    for k in range(K):
        m = M[k]
        n = int(m.sum())
        if n < min_n:
            continue
        A = np.empty((n, p + 1))
        A[:, 0] = 1.0
        for j, X in enumerate(Xs):
            A[:, j + 1] = X[k, m]
        yk = y[k, m]
        try:
            B[k] = np.linalg.solve(A.T @ A, A.T @ yk)
        except np.linalg.LinAlgError:
            B[k] = np.linalg.lstsq(A, yk, rcond=None)[0]
    return B


def fm_summary(B, rd, names):
    df = pd.DataFrame(B, index=rd, columns=names)
    df = df[df.index.notna()]
    return {p: {n: {"bps": float(df.loc[a:b, n].mean() * 1e4), "t": nw_t(df.loc[a:b, n])} for n in names}
            for p, (a, b) in PER.items()}


def fm_run(cal, spec_name, names, Xs, mask, store, count=True):
    if count:
        VARIANTS.append(f"FM:{spec_name}")
    res = {}
    for s in SKIPS:
        B = fm(cal[f"R{s}"], Xs, mask)
        res[f"skip{s}"] = fm_summary(B[:, 1:], cal[f"rd{s}"], names)
    store[spec_name] = res
    return res


def fm_line(res, var, s=1):
    r = res[f"skip{s}"]
    return "/".join(f"{r[p][var]['bps']:+.1f}({r[p][var]['t']:+.1f})" for p in ("design", "valid", "recent"))


def tercile_slopes(cal, x, ctrl, cond, mask, s):
    """slope of next-period return on x (controlling for ctrl) within terciles of cond."""
    y = cal[f"R{s}"]
    K = y.shape[0]
    out = np.full((K, 3), np.nan)
    for k in range(K):
        m = mask[k] & np.isfinite(y[k]) & np.isfinite(x[k]) & np.isfinite(ctrl[k]) & np.isfinite(cond[k])
        if m.sum() < 150:
            continue
        ii = np.flatnonzero(m)
        q = np.floor(pd.Series(cond[k, ii]).rank(method="first").values / (len(ii) + 1) * 3).astype(int)
        for g in range(3):
            jj = ii[q == g]
            A = np.column_stack([np.ones(len(jj)), x[k, jj], ctrl[k, jj]])
            out[k, g] = np.linalg.lstsq(A, y[k, jj], rcond=None)[0][1]
    df = pd.DataFrame(out, index=cal[f"rd{s}"], columns=["low", "mid", "high"])
    df = df[df.index.notna()]
    df["low_minus_high"] = df["low"] - df["high"]
    return {p: {c: {"bps": float(df.loc[a:b, c].mean() * 1e4), "t": nw_t(df.loc[a:b, c])} for c in df.columns}
            for p, (a, b) in PER.items()}


# =============================================================================== portfolios
def sn_rank_weights(Sx):
    """sector-neutral: centred percentile ranks within each GICS sector, scaled to $1 long / $1 short."""
    W = np.full(Sx.shape, np.nan)
    for g in np.unique(SEC):
        c = SEC == g
        rk = pd.DataFrame(Sx[:, c]).rank(axis=1).values
        n = np.isfinite(rk).sum(1, keepdims=True).astype(float)
        p = (rk - 0.5) / np.where(n > 0, n, np.nan) - 0.5
        p[(n < 5).ravel()] = np.nan
        W[:, c] = p
    scale = np.nansum(np.abs(W), 1, keepdims=True) / 2.0
    W = W / np.where(scale > 0, scale, np.nan)
    W[np.isfinite(Sx).sum(1) < 20] = np.nan
    return W


def sn_linear_weights(Sx):
    """sector-neutral linear: signal demeaned within each GICS sector, scaled to $1/$1."""
    W = np.full(Sx.shape, np.nan)
    for g in np.unique(SEC):
        c = SEC == g
        sub = Sx[:, c]
        n = np.isfinite(sub).sum(1, keepdims=True)
        d = sub - np.nanmean(sub, 1, keepdims=True)
        d[(n < 5).ravel()] = np.nan
        W[:, c] = d
    scale = np.nansum(np.abs(W), 1, keepdims=True) / 2.0
    W = W / np.where(scale > 0, scale, np.nan)
    W[np.isfinite(Sx).sum(1) < 20] = np.nan
    return W


def weights(S, mask, neutral=False, linear=False):
    Sx = np.where(mask & np.isfinite(S), S, np.nan)
    if neutral:
        return sn_linear_weights(Sx) if linear else sn_rank_weights(Sx)
    if linear:
        return core.cs_linear_weights(pd.DataFrame(Sx), min_assets=20).values
    return core.cs_rank_weights(pd.DataFrame(Sx), min_assets=20).values


def evaluate(name, S, mask, cal, neutral=False, linear=False, legs=True, rkey="R", count=True):
    if count:
        VARIANTS.append(name)
    ppy = cal["ppy"]
    W = weights(S, mask, neutral, linear)
    fd = cal["fdates"]
    TO = core.turnover(pd.DataFrame(W, index=fd), pd.DataFrame(cal["Rform"], index=fd))
    res, series = {}, {}
    for s in SKIPS:
        Rh = cal[f"{rkey}{s}"]
        rd = cal[f"rd{s}"]
        valid = np.isfinite(W).any(1) & np.isfinite(Rh).any(1) & np.asarray(rd.notna())
        Wz, Rz = np.nan_to_num(W), np.nan_to_num(Rh)
        pr = pd.Series((Wz * Rz).sum(1)[valid], index=rd[valid])
        F = pd.DataFrame(cal[f"F{s}"][valid], index=pr.index, columns=FCOLS + ["RF"])
        F2 = ffm_frame(pr.index, s) if ppy == 12 else None
        to_s = pd.Series(TO.values[valid], index=pr.index)
        res[f"skip{s}"] = {p: perf_c(pr.loc[a:b], F.loc[a:b], ppy, to_s.loc[a:b],
                                     None if F2 is None else F2.loc[a:b]) for p, (a, b) in PER.items()}
        series[s] = pr
        if legs and s == 1:
            Wp, Wn = np.where(W > 0, W, 0.0), np.where(W < 0, -W, 0.0)
            inU = np.isfinite(W)
            ew = (inU * Rz).sum(1) / np.maximum(inU.sum(1), 1)
            L = (Wp * Rz).sum(1) / np.where(Wp.sum(1) > 0, Wp.sum(1), np.nan)
            Sh = (Wn * Rz).sum(1) / np.where(Wn.sum(1) > 0, Wn.sum(1), np.nan)
            lg = {}
            for lname, x in (("long_minus_ew", L - ew), ("ew_minus_short", ew - Sh)):
                xs = pd.Series(x[valid], index=pr.index)
                lg[lname] = {p: {k: v for k, v in perf_c(xs.loc[a:b], F.loc[a:b], ppy,
                                                        F2=None if F2 is None else F2.loc[a:b]).items()
                                 if k in ("mean_ann", "sharpe", "t_nw", "alpha_ann", "alpha_t", "alpha_t_ffm")}
                             for p, (a, b) in PER.items()}
            res["legs_skip1"] = lg
    return res, series


def quick(S, mask, cal, linear=False, s=1):
    """light evaluation (placebos): Sharpe by period, skip s."""
    W = weights(S, mask, linear=linear)
    Rh, rd = cal[f"R{s}"], cal[f"rd{s}"]
    valid = np.isfinite(W).any(1) & np.isfinite(Rh).any(1) & np.asarray(rd.notna())
    pr = pd.Series((np.nan_to_num(W) * np.nan_to_num(Rh)).sum(1)[valid], index=rd[valid])
    return {p: float(pr.loc[a:b].mean() / pr.loc[a:b].std() * np.sqrt(cal["ppy"])) for p, (a, b) in PER.items()
            if p != "full"}


def short(res, s=1, p="valid"):
    d = res.get(f"skip{s}", {}).get(p, {})
    txt = (f"SR={d.get('sharpe', np.nan):5.2f} t={d.get('t_nw', np.nan):5.2f} a={d.get('alpha_ann', np.nan) * 100:6.2f}% "
           f"ta={d.get('alpha_t', np.nan):5.2f}")
    if "alpha_t_ffm" in d:
        txt += f" ta_ffm={d['alpha_t_ffm']:5.2f}"
    return txt + f" TO={d.get('turnover', np.nan):4.2f} BE={d.get('breakeven_bps', np.nan):6.1f}"


def incremental(y, bases, cal, s, ppy):
    out = {}
    F = pd.DataFrame(cal[f"F{s}"], index=cal[f"rd{s}"], columns=FCOLS + ["RF"])
    F = F[F.index.notna()]
    B = pd.concat([b.rename(n) for n, b in bases.items()], axis=1, join="inner")
    X = pd.concat([F[FCOLS], B], axis=1, join="inner")
    X2 = pd.concat([ffm_frame(B.index, s), B], axis=1, join="inner") if ppy == 12 else None
    for p, (a, b) in PER.items():
        if p == "design":
            continue
        out[p] = alpha_reg(y.loc[a:b], X.loc[a:b], ppy)
        if X2 is not None:
            a2 = alpha_reg(y.loc[a:b], X2.loc[a:b], ppy)
            out[p]["alpha_ann_ffm"], out[p]["alpha_t_ffm"] = a2["alpha_ann"], a2["alpha_t"]
    return out


# =============================================================================== signals
def build(freq):
    cal = calendar(freq)
    pos, prev = cal["pos"], cal["prev"]
    raw = {"rr": wstat(R, prev, pos, comp, 3)}
    dvm = wstat(DV, prev, pos, lambda b: np.nanmean(b, 0), 3)
    base = pd.DataFrame(dvm).shift(1).rolling(12, min_periods=8).mean().values
    raw["AV"] = np.log(dvm / base)
    raw["lhl"] = np.log(wstat(HL, prev, pos, lambda b: np.nanmean(b, 0), 3))
    a21 = pos - 21
    raw["RV"] = wstat(R, a21, pos, lambda b: np.nanstd(b, 0, ddof=1), 15)
    raw["MX"] = wstat(R, a21, pos, lambda b: np.nanmax(b, 0), 15)
    raw["H21"] = wstat(HL, a21, pos, lambda b: np.nanmean(b, 0), 15)
    raw["P"] = peer_return(raw["rr"])
    ok = np.isfinite(base)
    for k_ in ("rr", "AV", "lhl", "RV", "MX", "H21"):
        ok &= np.isfinite(raw[k_])
    q10 = np.nanquantile(np.where(ok, base, np.nan), 0.10, axis=1, keepdims=True)
    U = ok & (base >= q10)
    raw["rr_sh_ok"] = np.isfinite(wstat(RSH, prev, pos, comp, 3))
    return cal, raw, U


def make_signals(raw, U):
    z = {"U": U}
    z["zr"] = zs(raw["rr"], U)
    z["zAV"] = zs(raw["AV"], U)
    z["zHL"] = zs(raw["lhl"], U)
    z["zRV"] = zs(raw["RV"], U)
    z["zMAX"] = zs(raw["MX"], U)
    z["zH21"] = zs(raw["H21"], U)
    UP = U & np.isfinite(raw["P"])
    z["UP"] = UP
    z["zP"] = zs(raw["P"], UP)
    z["V_rAV"] = normal_order(z["zr"] * z["zAV"], [z["zr"], z["zAV"]], U)
    z["NL_rr"] = normal_order(z["zr"] * np.abs(z["zr"]), [z["zr"]], U)
    z["V_PAV"] = normal_order(z["zP"] * z["zAV"], [z["zP"], z["zAV"]], UP)
    z["V_PHL"] = normal_order(z["zP"] * z["zHL"], [z["zP"], z["zHL"]], UP)
    return z


def cs_corr(a, b, m):
    c = []
    for k in range(a.shape[0]):
        mm = m[k] & np.isfinite(a[k]) & np.isfinite(b[k])
        if mm.sum() > 50:
            c.append(np.corrcoef(a[k, mm], b[k, mm])[0, 1])
    return float(np.nanmean(c))


def design_sign(fmres, var):
    v = fmres["skip1"]["design"][var]["bps"]
    return (1.0 if v > 0 else -1.0), v, fmres["skip1"]["design"][var]["t"]


# =============================================================================== main loop
OUT = {"meta": {}, "weekly": {}, "monthly": {}}
STRAT_SERIES = {"weekly": {}, "monthly": {}}

for FREQ, key in (("W-FRI", "weekly"), ("M", "monthly")):
    log(f"=== building {key}")
    cal, raw, U = build(FREQ)
    z = make_signals(raw, U)
    UP = z["UP"]
    ppy = cal["ppy"]
    O = OUT[key]
    fdx = cal["fdates"]
    desc = {"corr_absr_AV": cs_corr(np.abs(z["zr"]), z["zAV"], U), "corr_r_AV": cs_corr(z["zr"], z["zAV"], U),
            "corr_r_P": cs_corr(z["zr"], z["zP"], UP), "corr_V_rAV_NL": cs_corr(z["V_rAV"], z["NL_rr"], U),
            "corr_V_rAV_V_PAV": cs_corr(z["V_rAV"], z["V_PAV"], UP), "corr_RV_MAX": cs_corr(z["zRV"], z["zMAX"], U),
            "corr_RV_H21": cs_corr(z["zRV"], z["zH21"], U), "corr_HL_H21": cs_corr(z["zHL"], z["zH21"], U),
            "corr_V_rAV_r_check": cs_corr(z["V_rAV"], z["zr"], U)}
    nU, nUP = pd.Series(U.sum(1), index=fdx), pd.Series(UP.sum(1), index=fdx)
    desc["n_universe"] = {p: float(nU.loc[a:b][nU.loc[a:b] > 0].mean()) for p, (a, b) in PER.items()}
    desc["n_universe_with_peers"] = {p: float(nUP.loc[a:b][nUP.loc[a:b] > 0].mean()) for p, (a, b) in PER.items()}
    O["desc"] = desc
    log("desc", {k: (round(v, 3) if isinstance(v, float) else {kk: round(vv) for kk, vv in v.items()})
                 for k, v in desc.items()})
    # ------------------------------------------------------------------ Fama-MacBeth
    FMS = {}
    fm_run(cal, "vol_vertex", ["r", "AV", "V_rAV"], [z["zr"], z["zAV"], z["V_rAV"]], U, FMS)
    fm_run(cal, "vol_vertex_nlctrl", ["r", "AV", "V_rAV", "NL_rr"], [z["zr"], z["zAV"], z["V_rAV"], z["NL_rr"]], U, FMS)
    fm_run(cal, "peer_av", ["P", "AV", "V_PAV"], [z["zP"], z["zAV"], z["V_PAV"]], UP, FMS)
    fm_run(cal, "peer_hl", ["P", "HL", "V_PHL"], [z["zP"], z["zHL"], z["V_PHL"]], UP, FMS)
    fm_run(cal, "cross_full", ["r", "P", "AV", "HL", "V_PAV", "V_PHL"],
           [z["zr"], z["zP"], z["zAV"], z["zHL"], z["V_PAV"], z["V_PHL"]], UP, FMS)
    fm_run(cal, "tad_RV", ["RV"], [z["zRV"]], U, FMS)
    fm_run(cal, "tad_MAX", ["MAX"], [z["zMAX"]], U, FMS)
    fm_run(cal, "tad_HL21", ["HL21"], [z["zH21"]], U, FMS)
    fm_run(cal, "tad_joint", ["RV", "MAX", "HL21"], [z["zRV"], z["zMAX"], z["zH21"]], U, FMS)
    kitchen_names = ["r", "AV", "P", "HL", "RV", "MAX", "HL21", "NL_rr", "V_rAV", "V_PAV", "V_PHL"]
    kitchen_X = [z["zr"], z["zAV"], z["zP"], z["zHL"], z["zRV"], z["zMAX"], z["zH21"], z["NL_rr"], z["V_rAV"],
                 z["V_PAV"], z["V_PHL"]]
    fm_run(cal, "kitchen", kitchen_names, kitchen_X, UP, FMS)
    # diagnostics: what absorbs the volume vertex in the kitchen sink?
    fm_run(cal, "diag_vv_on_peer_universe", ["r", "AV", "V_rAV"], [z["zr"], z["zAV"], z["V_rAV"]], UP, FMS)
    fm_run(cal, "diag_vv_tad_ctrl", ["r", "AV", "V_rAV", "RV", "MAX", "HL21"],
           [z["zr"], z["zAV"], z["V_rAV"], z["zRV"], z["zMAX"], z["zH21"]], U, FMS)
    fm_run(cal, "diag_vv_peer_ctrl", ["r", "AV", "V_rAV", "P", "V_PAV"],
           [z["zr"], z["zAV"], z["V_rAV"], z["zP"], z["V_PAV"]], UP, FMS)
    keep = [i for i, n in enumerate(kitchen_names) if n != "HL"]
    fm_run(cal, "diag_kitchen_noHL", [kitchen_names[i] for i in keep], [kitchen_X[i] for i in keep], UP, FMS)
    O["fm"] = FMS
    for spec in ("vol_vertex", "vol_vertex_nlctrl", "peer_av", "peer_hl", "tad_joint", "kitchen"):
        for s in SKIPS:
            row = FMS[spec][f"skip{s}"]
            log(f"FM {spec:18s} skip{s} [bps(t) d/v/r] " + " | ".join(f"{n}:{fm_line(FMS[spec], n, s)}"
                                                                    for n in row["design"]))
    for spec in ("diag_vv_on_peer_universe", "diag_vv_tad_ctrl", "diag_vv_peer_ctrl", "diag_kitchen_noHL"):
        log(f"FM {spec:26s} skip1 V_rAV {fm_line(FMS[spec], 'V_rAV')}")
    # attention test
    VARIANTS += [f"FM:peer_by_AV_tercile_{key}", f"FM:peer_by_HL_tercile_{key}", f"FM:rev_by_AV_tercile_{key}"]
    O["attention"] = {f"skip{s}": {"peer_slope_by_AV_tercile": tercile_slopes(cal, z["zP"], z["zr"], z["zAV"], UP, s),
                                   "peer_slope_by_HL_tercile": tercile_slopes(cal, z["zP"], z["zr"], z["zHL"], UP, s),
                                   "own_rev_slope_by_AV_tercile": tercile_slopes(cal, z["zr"], z["zAV"], z["zAV"], U, s)}
                      for s in SKIPS}
    for t_ in ("peer_slope_by_AV_tercile", "peer_slope_by_HL_tercile", "own_rev_slope_by_AV_tercile"):
        for p_ in ("design", "valid"):
            a_ = O["attention"]["skip1"][t_][p_]
            log(f"{t_:28s} skip1 {p_:6s}: " + " ".join(f"{c}={a_[c]['bps']:+.1f}({a_[c]['t']:+.1f})" for c in a_))
    # ------------------------------------------------------------------ strategies
    sgn = {"V_rAV": design_sign(FMS["vol_vertex"], "V_rAV"), "NL_rr": design_sign(FMS["vol_vertex_nlctrl"], "NL_rr"),
           "V_PAV": design_sign(FMS["peer_av"], "V_PAV"), "V_PHL": design_sign(FMS["peer_hl"], "V_PHL")}
    O["vertex_signs_from_design"] = {k: {"sign": v[0], "design_fm_bps": v[1], "design_fm_t": v[2]} for k, v in sgn.items()}
    log("design signs", {k: v[0] for k, v in sgn.items()})
    specs = {  # name: (signal, mask, linear)
        "REV": (-z["zr"], U, False), "AVOL": (z["zAV"], U, False), "PEER": (z["zP"], UP, False),
        "TAD_RV": (-z["zRV"], U, False), "TAD_MAX": (-z["zMAX"], U, False), "TAD_HL": (-z["zH21"], U, False),
        "V_rAV": (sgn["V_rAV"][0] * z["V_rAV"], U, False), "NL_rr": (sgn["NL_rr"][0] * z["NL_rr"], U, False),
        "V_PAV": (sgn["V_PAV"][0] * z["V_PAV"], UP, False), "V_PHL": (sgn["V_PHL"][0] * z["V_PHL"], UP, False),
        "V_rAV_lin": (sgn["V_rAV"][0] * z["V_rAV"], U, True), "NL_rr_lin": (sgn["NL_rr"][0] * z["NL_rr"], U, True),
        "V_PAV_lin": (sgn["V_PAV"][0] * z["V_PAV"], UP, True), "V_PHL_lin": (sgn["V_PHL"][0] * z["V_PHL"], UP, True)}
    ST, SER = {}, {}
    for nm, (S, m, lin) in specs.items():
        res, ser = evaluate(f"{key}:{nm}", S, m, cal, linear=lin)
        ST[nm], SER[nm] = res, ser
        log(f"{key} {nm:10s} s0 {short(res, 0)} || s1 {short(res, 1)} || rec s1 SR="
            f"{res['skip1']['recent'].get('sharpe', np.nan):.2f}")
    sn_list = (["V_rAV", "V_PAV", "V_PHL", "REV", "V_rAV_lin"] if key == "weekly"
               else ["V_rAV", "V_PAV", "V_PHL", "TAD_RV", "TAD_MAX", "TAD_HL", "V_rAV_lin"])
    for nm in sn_list:
        S, m, lin = specs[nm]
        res, ser = evaluate(f"{key}:{nm}_sn", S, m, cal, neutral=True, linear=lin)
        ST[nm + "_sn"], SER[nm + "_sn"] = res, ser
        log(f"{key} {nm + '_sn':12s} s0 {short(res, 0)} || s1 {short(res, 1)}")
    for nm in ("V_rAV", "V_rAV_lin"):          # decay: one-period-stale vertex signal
        S, m, lin = specs[nm]
        S_lag = np.vstack([np.full((1, N), np.nan), S[:-1]])
        res, ser = evaluate(f"{key}:{nm}_lag1", S_lag, U, cal, linear=lin, legs=False)
        ST[nm + "_lag1"], SER[nm + "_lag1"] = res, ser
        log(f"{key} {nm + '_lag1':12s} s0 {short(res, 0)} || s1 {short(res, 1)}")
    O["strategies"] = ST
    STRAT_SERIES[key] = SER
    # ------------------------------------------------------------------ incremental alpha of higher-order diagrams
    INC = {}
    for s in SKIPS:
        g = {n: SER[n][s] for n in SER}
        tads = {"TAD_RV": g["TAD_RV"], "TAD_MAX": g["TAD_MAX"], "TAD_HL": g["TAD_HL"]}
        low = {"REV": g["REV"], "AVOL": g["AVOL"]}
        INC[f"skip{s}"] = {}
        for vn in ("V_rAV", "V_rAV_lin"):
            INC[f"skip{s}"][f"{vn}|REV,AVOL"] = incremental(g[vn], low, cal, s, ppy)
            INC[f"skip{s}"][f"{vn}|REV,AVOL,NL,TADs"] = incremental(g[vn], {**low, "NL_rr": g["NL_rr"], **tads},
                                                                    cal, s, ppy)
        for vn in ("V_PAV", "V_PAV_lin"):
            INC[f"skip{s}"][f"{vn}|PEER,AVOL,REV"] = incremental(g[vn], {"PEER": g["PEER"], **low}, cal, s, ppy)
            INC[f"skip{s}"][f"{vn}|PEER,AVOL,REV,V_rAV,TADs"] = incremental(
                g[vn], {"PEER": g["PEER"], **low, "V_rAV": g["V_rAV"], **tads}, cal, s, ppy)
        for vn in ("V_PHL", "V_PHL_lin"):
            INC[f"skip{s}"][f"{vn}|PEER,REV,TAD_HL"] = incremental(g[vn], {"PEER": g["PEER"], "REV": g["REV"],
                                                                           "TAD_HL": g["TAD_HL"]}, cal, s, ppy)
            INC[f"skip{s}"][f"{vn}|PEER,REV,AVOL,V_rAV,TADs"] = incremental(
                g[vn], {"PEER": g["PEER"], **low, "V_rAV": g["V_rAV"], **tads}, cal, s, ppy)
        INC[f"skip{s}"]["NL_rr_lin|REV"] = incremental(g["NL_rr_lin"], {"REV": g["REV"]}, cal, s, ppy)
        INC[f"skip{s}"]["TAD_MAX|TAD_RV"] = incremental(g["TAD_MAX"], {"TAD_RV": g["TAD_RV"]}, cal, s, ppy)
        INC[f"skip{s}"]["TAD_HL|TAD_RV"] = incremental(g["TAD_HL"], {"TAD_RV": g["TAD_RV"]}, cal, s, ppy)
        INC[f"skip{s}"]["TAD_RV|REV,AVOL"] = incremental(g["TAD_RV"], low, cal, s, ppy)
        for k_, v_ in INC[f"skip{s}"].items():
            vv, rr_ = v_["valid"], v_["recent"]
            extra = f" ta_ffm={vv['alpha_t_ffm']:5.2f}" if "alpha_t_ffm" in vv else ""
            log(f"INC {key} s{s} {k_:34s} valid a={vv['alpha_ann'] * 100:6.2f}% t={vv['alpha_t']:5.2f}{extra}"
                f" | recent a={rr_['alpha_ann'] * 100:6.2f}% t={rr_['alpha_t']:5.2f}")
    O["incremental"] = INC
    # ------------------------------------------------------------------ correlations
    names = ["REV", "AVOL", "PEER", "V_rAV", "V_rAV_lin", "NL_rr", "NL_rr_lin", "V_PAV", "V_PAV_lin", "V_PHL",
             "V_PHL_lin", "TAD_RV", "TAD_MAX", "TAD_HL"]
    C = pd.concat({n: SER[n][1] for n in names}, axis=1).loc[PER["valid"][0]:PER["valid"][1]].corr()
    O["corr_valid_skip1"] = C.round(3).to_dict()
    log("corr (valid, skip1):\n" + C.loc[["V_rAV", "V_rAV_lin", "NL_rr", "NL_rr_lin", "V_PAV_lin", "V_PHL_lin"],
                                         ["REV", "AVOL", "PEER", "TAD_RV", "TAD_MAX", "TAD_HL"]].round(2).to_string())
    # ------------------------------------------------------------------ placebos (not counted as candidates)
    PL = {"perm_random": [], "perm_within_absr_decile": []}
    nrep = {"perm_random": 8 if key == "weekly" else 20, "perm_within_absr_decile": 4 if key == "weekly" else 10}
    for kind in PL:
        for rep in range(nrep[kind]):
            bins = np.abs(z["zr"]) if kind != "perm_random" else None
            AVp = permute_rows(z["zAV"], U, RNG, bins=bins)
            Vp = normal_order(z["zr"] * AVp, [z["zr"], AVp], U)
            Bp = fm(cal["R1"], [z["zr"], AVp, Vp], U)
            fs = fm_summary(Bp[:, 3:4], cal["rd1"], ["Vp"])
            e = {f"fm_t_{p}": fs[p]["Vp"]["t"] for p in ("design", "valid", "recent")}
            q_r = quick(sgn["V_rAV"][0] * Vp, U, cal, linear=False)
            q_l = quick(sgn["V_rAV"][0] * Vp, U, cal, linear=True)
            e.update({f"sr_rank_{p}": v for p, v in q_r.items()})
            e.update({f"sr_lin_{p}": v for p, v in q_l.items()})
            PL[kind].append(e)
        df_ = pd.DataFrame(PL[kind])
        log(f"PLACEBO {key} {kind} (n={len(df_)}): FM t valid mean={df_['fm_t_valid'].mean():+.2f} "
            f"sd={df_['fm_t_valid'].std():.2f} | SR_rank valid mean={df_['sr_rank_valid'].mean():+.2f} "
            f"sd={df_['sr_rank_valid'].std():.2f} | SR_lin valid mean={df_['sr_lin_valid'].mean():+.2f} "
            f"sd={df_['sr_lin_valid'].std():.2f}")
    O["placebo"] = PL
    O["placebo_summary"] = {k: pd.DataFrame(v).describe().loc[["mean", "std", "min", "max"]].round(3).to_dict()
                            for k, v in PL.items()}
    # ------------------------------------------------------------------ survivorship diagnostic (S&P500 subsets)
    if ADDED is not None:
        SV = {}
        is500 = ~np.isnat(ADDED)
        pit = (ADDED[None, :] <= fdx.values[:, None]) & is500[None, :]
        for uname, Usub in (("SP500_all_dates", U & is500[None, :]), ("SP500_point_in_time", U & pit)):
            zz = make_signals(raw, Usub)
            n_sub = pd.Series(Usub.sum(1), index=fdx)
            entry = {"n_stocks": {p: float(n_sub.loc[a:b][n_sub.loc[a:b] > 0].mean()) for p, (a, b) in PER.items()},
                     "fm": {}, "strategies": {}}
            fm_run(cal, f"{key}:{uname}:vol_vertex", ["r", "AV", "V_rAV"], [zz["zr"], zz["zAV"], zz["V_rAV"]], Usub,
                   entry["fm"])
            fm_run(cal, f"{key}:{uname}:tad_joint", ["RV", "MAX", "HL21"], [zz["zRV"], zz["zMAX"], zz["zH21"]], Usub,
                   entry["fm"])
            for nm, (S, lin) in {"REV": (-zz["zr"], False), "AVOL": (zz["zAV"], False),
                                 "TAD_RV": (-zz["zRV"], False), "TAD_MAX": (-zz["zMAX"], False),
                                 "TAD_HL": (-zz["zH21"], False),
                                 "V_rAV": (sgn["V_rAV"][0] * zz["V_rAV"], False),
                                 "V_rAV_lin": (sgn["V_rAV"][0] * zz["V_rAV"], True)}.items():
                res, _ = evaluate(f"{key}:{uname}:{nm}", S, Usub, cal, linear=lin, legs=True)
                entry["strategies"][nm] = res
                log(f"SURV {key} {uname:20s} {nm:9s} s1 {short(res, 1)} | design SR "
                    f"{res['skip1']['design'].get('sharpe', np.nan):.2f}")
            log(f"SURV {key} {uname} n={entry['n_stocks']['design']:.0f}/{entry['n_stocks']['valid']:.0f} "
                f"FM V_rAV s1 {fm_line(entry['fm'][f'{key}:{uname}:vol_vertex'], 'V_rAV')} | "
                f"RV {fm_line(entry['fm'][f'{key}:{uname}:tad_joint'], 'RV')} | "
                f"HL21 {fm_line(entry['fm'][f'{key}:{uname}:tad_joint'], 'HL21')}")
            SV[uname] = entry
        O["survivorship_sp500"] = SV
    # ------------------------------------------------------------------ robustness: shared stk_ret_d (with $2 mask)
    RB = {}
    for nm in ("REV", "AVOL", "V_rAV", "V_rAV_lin", "V_PAV", "V_PHL", "TAD_RV", "TAD_MAX", "TAD_HL"):
        S, m, lin = specs[nm]
        res, _ = evaluate(f"{key}:{nm}_sharedret", S, m & raw["rr_sh_ok"], cal, linear=lin, legs=False, rkey="RSH")
        RB[nm] = {f"skip{s}": {p: res[f"skip{s}"][p] for p in ("full", "valid", "recent")} for s in SKIPS}
        log(f"SHARED-RET {key} {nm:9s} s1 {short(res, 1)}")
    O["robust_shared_returns"] = RB
    # ------------------------------------------------------------------ cross-check vs core.perf (skip0)
    pr0 = SER["REV"][0]
    lab = pr0.index.to_period("W-FRI" if key == "weekly" else "M").end_time.normalize()
    cp = core.perf(pd.Series(pr0.values, index=lab).loc["2000":], "w" if key == "weekly" else "m")
    mine = ST["REV"]["skip0"]["full"]
    O["crosscheck_core_perf_REV_skip0_full"] = {
        "core_sharpe": cp["sharpe"], "core_alpha_t": cp["ff"]["alpha_t"], "core_alpha_ann": cp["ff"]["alpha_ann"],
        "mine_sharpe": mine["sharpe"], "mine_alpha_t_dailyF": mine["alpha_t"], "mine_alpha_ann_dailyF": mine["alpha_ann"],
        "mine_alpha_t_ffm": mine.get("alpha_t_ffm"), "mine_alpha_ann_ffm": mine.get("alpha_ann_ffm")}
    log("crosscheck core.perf vs mine (REV skip0 full):",
        {k: round(v, 4) for k, v in O["crosscheck_core_perf_REV_skip0_full"].items() if v is not None})
    del cal, raw, z

# ---------------------------------------------------------------------- monthly correlation of tadpoles with weekly vertices
wk = STRAT_SERIES["weekly"]
mo = STRAT_SERIES["monthly"]
wn = ("V_rAV", "V_rAV_lin", "V_PAV", "V_PHL", "REV", "NL_rr")
wkm = pd.concat({n: (1 + wk[n][1]).groupby(wk[n][1].index.to_period("M")).prod() - 1 for n in wn}, axis=1)
# monthly skip-1 windows end on the first trading day of the NEXT month -> label by (realisation date - 7 days)
mn = ("TAD_RV", "TAD_MAX", "TAD_HL", "V_rAV", "V_rAV_lin", "REV")
mom = pd.concat({n: pd.Series(mo[n][1].values, index=(mo[n][1].index - pd.Timedelta(days=7)).to_period("M"))
                 for n in mn}, axis=1).add_prefix("m_")
J = pd.concat([wkm, mom], axis=1, join="inner").loc[pd.Period("2008-01", "M"):]
Cm = J.corr().loc[list(wn), [f"m_{n}" for n in mn]]
OUT["corr_weekly_vertices_vs_monthly_strategies_valid_skip1"] = Cm.round(3).to_dict()
log("monthly-aggregated weekly vertices vs monthly strategies (valid, skip1):\n" + Cm.round(2).to_string())

# ---------------------------------------------------------------------- stability of the only positive candidate
YS = pd.concat({f"{k}:{n}": STRAT_SERIES[k][n][1].loc["2000":].groupby(lambda d: d.year).sum()
                for k, n in (("weekly", "V_rAV"), ("weekly", "V_rAV_lin"), ("monthly", "V_rAV"),
                             ("monthly", "V_rAV_lin"), ("monthly", "TAD_HL"))}, axis=1)
OUT["yearly_sum_skip1"] = {c: {int(i): round(float(v), 4) for i, v in YS[c].items()} for c in YS.columns}
log("calendar-year sum of returns (skip1):\n" + (YS * 100).round(1).to_string())
EXG = {}
for n in ("V_rAV", "V_rAV_lin", "V_rAV_sn"):
    s_ = STRAT_SERIES["monthly"][n][1]
    for lab_, (a_, b_) in (("2010-2026", ("2010-01-01", "2026-12-31")), ("2008-2014", ("2008-01-01", "2014-12-31"))):
        x_ = s_.loc[a_:b_]
        a2 = alpha_reg(x_, ffm_frame(x_.index, 1), 12)
        EXG[f"{n}:{lab_}"] = {"sharpe": float(x_.mean() / x_.std() * np.sqrt(12)), "t_nw": nw_t(x_),
                              "alpha_t_ffm": a2["alpha_t"], "alpha_ann_ffm": a2["alpha_ann"]}
OUT["monthly_vertex_subperiods_skip1"] = EXG
log("monthly vertex subperiods (skip1): " + "; ".join(f"{k}: SR={v['sharpe']:.2f} t={v['t_nw']:.2f} "
                                                      f"ta_ffm={v['alpha_t_ffm']:.2f}" for k, v in EXG.items()))
# skip-1 return series of the main strategies (for adversarial verification downstream)
OUT["series_skip1"] = {f"{k}:{n}": {str(d.date()): round(float(v), 6)
                                    for d, v in STRAT_SERIES[k][n][1].loc["2000":].items()}
                       for k, names in (("weekly", ("REV", "AVOL", "V_rAV", "V_rAV_lin", "TAD_HL")),
                                        ("monthly", ("REV", "AVOL", "V_rAV", "V_rAV_lin", "V_rAV_sn", "TAD_RV",
                                                     "TAD_MAX", "TAD_HL")))
                       for n in names}

# ---------------------------------------------------------------------- figure
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for n in ("REV", "AVOL", "PEER", "V_rAV", "V_rAV_lin", "V_PAV_lin", "TAD_RV"):
        x = wk[n][1].loc["2000":]
        ax[0].plot(np.log1p(x).cumsum(), label=n, lw=1)
    ax[0].axvline(pd.Timestamp("2008-01-01"), color="k", ls=":")
    ax[0].set_title("E7 weekly long-short (skip = 1 day), cum. log return\nYahoo S&P1500 survivors (exploratory)")
    ax[0].legend(fontsize=7)
    for n in ("TAD_RV", "TAD_MAX", "TAD_HL", "V_rAV", "V_rAV_lin", "REV"):
        x = mo[n][1].loc["2000":]
        ax[1].plot(np.log1p(x).cumsum(), label=n, lw=1)
    ax[1].axvline(pd.Timestamp("2008-01-01"), color="k", ls=":")
    ax[1].set_title("E7 monthly long-short (skip = 1 day)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_E7_cumret.png", dpi=110)
    plt.close(fig)
except Exception as e:  # pragma: no cover
    log("figure failed", e)

OUT["meta"] = {
    "experiment": "E7_stock_vertices_tadpoles",
    "data": "Yahoo S&P1500 current constituents (SURVIVORSHIP-BIASED), returns recomputed from adjusted close "
            "with data-error masks only; dollar volume = close*volume (split-invariant); range=(H-L)/C",
    "extra_valid_stock_days_vs_shared_panel": extra_obs,
    "periods": PER, "skips_trading_days": list(SKIPS),
    "universe_rule": "valid signals and trailing 12-period average $volume >= cross-sectional 10th percentile",
    "standardisation": "cross-sectional 1/99 winsorisation + z-score; vertices = residual of product on [1, legs], "
                       "winsorised 1/99, re-orthogonalised, unit variance",
    "weights": "rank: demeaned cross-sectional ranks $1/$1 (core.cs_rank_weights); *_lin: linear in the signal "
               "(core.cs_linear_weights); *_sn: within-GICS-sector",
    "factor_model": "MKT SMB HML RMW CMA UMD STR compounded from daily French factors over identical holding windows "
                    "(alpha_ann/alpha_t); monthly also vs French monthly factors (alpha_*_ffm); NW HAC t",
    "n_variants_tried": len(VARIANTS), "variants": VARIANTS,
    "runtime_s": round(time.time() - T0, 1),
}
# full copy (with the skip-1 return series) stays private; the public copy keeps the summary statistics only
p_priv = core.save_json(OUT, "E7_stock_vertices_tadpoles", directory=PRIVATE_RESULTS)
PUB = {k: v for k, v in OUT.items() if k != "series_skip1"}
n_w = sum(k.startswith("weekly:") for k in OUT["series_skip1"])
n_m = sum(k.startswith("monthly:") for k in OUT["series_skip1"])
PUB["series_skip1_removed"] = (
    f"Removed from the public copy: {n_w} weekly and {n_m} monthly long-short return series (2000-2026) built from "
    "Yahoo Finance daily stock data. Yahoo's Terms of Service 2(d) prohibit automated collection; near-raw derived "
    "series are not redistributed. Summary statistics in this file are provisional until re-run on licensed data.")
p = core.save_json(PUB, "E7_stock_vertices_tadpoles")
log(f"saved {p} (public) and {rel(p_priv)} (private, with series_skip1); n_variants={len(VARIANTS)}")
