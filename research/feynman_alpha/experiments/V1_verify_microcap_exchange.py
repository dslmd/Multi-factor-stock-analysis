#!/usr/bin/env python3
"""V1 verify_microcap_exchange -- ADVERSARIAL verification of the size-sorted cross-predictability 'alpha'.

Claims under test
  C1 (E1): monthly ridge lag-1 propagator (window 120m, lam=1, standardised, rank weights; configured on 49 industries
      <=1989) applied without re-tuning to the 25 / 100 size-BM VW portfolios (daily French files compounded monthly):
      1990-2026 SR 0.72/0.71, FF5+UMD+STR alpha t 4.4/5.0, 2015-26 SR 0.34/0.51, survives a 5-trading-day lag
      (SR 0.52/0.62), break-even ~22-25bp, profit mostly from the smallest size quintile.
  C2 (E5): 10 VW size deciles, non-overlapping 10-day blocks, ridge lam 0.3, 252-block (10y) window, 1-day lag:
      1990-2026 SR 0.95, alpha t 5.17, break-even 14bp; without the two smallest deciles SR ~0.33; net-negative 2015-26.

Tests (all estimation past-only; no hyper-parameter is tuned here -- configurations are the ones the claims used)
  T0  look-ahead: truncation test (forecast at t computed from data <= t must equal the full-sample forecast) for an
      independent implementation AND the E1 engine; daily->monthly compounding vs the French monthly factor file;
      signal shifted +1 month (look-ahead positive control) / -1 month (stale information).
  T1  independent re-implementation (ridge via augmented least squares, own portfolio accounting) vs E1 numbers.
  T2  hyper-parameter neighbourhood (window x lam grid): is the headline config a lucky draw?
  T3  diagonal / own-return controls: Fama-MacBeth with own 1m, 12m, 12-2m returns; signal residualised on own 1m+12m;
      spanning regressions on own-momentum strategies, size-row / BM-column momentum, factor propagator (lagged FF6 ->
      portfolios), one-factor market lead-lag (Lo-MacKinlay), factor TS momentum, and Kelly-Malamud-Pedersen (2023)
      principal-portfolio strategies (linear, PEP, PAP) on the same 25/100 portfolios with 1-month signals.
  T4  size exclusions (drop ME1; drop ME1-2; big only; all-inputs -> trade non-microcap only) and EW vs VW.
  T5  implementation lags L = 0, 1, 5, 10 trading days with the full one-month holding window shifted by L days
      (signal at month-end t, trade at close of day L of month t+1, hold to close of day L of month t+2).
  T6  stationary block bootstrap of the Sharpe; concentration (top months, episodes, January, per-year); post-KMP.
  T7  costs: size-specific one-way costs (ME1 50/100/150bp, ...), short-borrow fee on microcap shorts.
  T8  C2 independent replication; all 10 block-phase offsets; lags 0..10 days; drop smallest deciles; EW deciles;
      decomposition vs own autocorrelation and one-factor market lead-lag; bootstrap; costs.
  T9  follow-ups: single-factor / FF3-input propagators (which lagged factor carries the 'cross' predictability),
      Fama-MacBeth of the portfolio propagator vs the factor propagator, finer lag grid (0..15 days), and the
      intra-month timing of the profit (day 1, day 2, days 3-5, 6-10, 11-15, 16-end).
  P   placebos: iid random signals and circularly shifted weights (monthly sbm25 and decile h=10).
Outputs: results/V1_verify_microcap_exchange.json, results/fig_V1_cum.png, results/fig_V1_lags_boot.png
Run: cd research/feynman_alpha && timeout 1800 python3 experiments/V1_verify_microcap_exchange.py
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
import core  # noqa: E402
from french import parse_french_csv, pick  # noqa: E402
from E1_engine import run_engine  # noqa: E402

warnings.filterwarnings("ignore")
T_START = time.time()
NAME = "V1_verify_microcap_exchange"

VAL = ("1990-01-01", "2026-12-31")
REC = ("2015-01-01", "2026-12-31")
POST = ("2020-01-01", "2026-12-31")          # after the Kelly-Malamud-Pedersen sample (ends 2019)
DES_M = ("1947-01-01", "1989-12-31")         # E1 monthly design window
PER_M = {"design": DES_M, "val": VAL, "recent": REC, "post2019": POST}
DEC = ["Lo 10"] + [f"Dec {i}" for i in range(2, 10)] + ["Hi 10"]
FAC6 = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD"]
FAC7 = FAC6 + ["STR"]
NVAR = {"n": 0}
OUT: dict = {"experiment": NAME}
SERIES: dict = {}          # name -> return series (for figures)


def log(*a):
    print(f"[{time.time() - T_START:7.1f}s]", *a, flush=True)


def nv(k: int = 1):
    NVAR["n"] += k


def us(df):
    df = df.copy()
    df.index = pd.DatetimeIndex(df.index).as_unit("us")
    return df


def rnd(x, k=3):
    if isinstance(x, dict):
        return {kk: rnd(v, k) for kk, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v, k) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), k)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


FD = us(core.factors("d"))
FMm = us(core.factors("m"))


# ============================================================================ data
def daily_universe(name: str) -> pd.DataFrame:
    if name == "sbm25_vw":
        return us(core.load("sbm25_vw_d"))
    if name == "sbm100_vw":
        return us(core.load("sbm100_vw_d"))
    if name in ("sbm25_ew", "sbm100_ew"):
        f = "25_Portfolios_5x5_Daily.csv" if name == "sbm25_ew" else "100_Portfolios_10x10_Daily.csv"
        secs = parse_french_csv(ROOT / "data" / "raw" / "french" / "unz" / f)
        return us(pick(secs, r"Equal Weighted Returns") / 100.0)
    if name == "size10_vw":
        return us(core.load("me_vw_d"))[DEC]
    if name == "size10_ew":
        return us(core.load("me_ew_d"))[DEC]
    raise KeyError(name)


def monthly_excess(Rd: pd.DataFrame) -> pd.DataFrame:
    """E1 convention: compound daily to calendar month-end, subtract the French monthly RF."""
    Rm = us(core.compound(Rd, "ME"))
    return Rm.sub(FMm["RF"].reindex(Rm.index), axis=0)


def size_group(cols, n_per_row):
    return np.arange(len(cols)) // n_per_row


# ============================================================================ independent propagator
def prop_forecast(R: pd.DataFrame, window: int = 120, lam: float = 1.0, part: str = "full",
                  inputs: pd.DataFrame | None = None, include_last: bool = False, min_frac: float = 0.9) -> pd.DataFrame:
    """INDEPENDENT re-implementation of the rolling standardized ridge lag-1 propagator.

    Row i forecast uses pairs (x_s, y_{s+1}) with s+1 in [i-window+1, i-1] (E1 convention: the most recent pair
    (x_{i-1}, y_i) is NOT used) or s+1 in [i-window+2, i] if include_last.  Ridge penalty lam*tr(Zx'Zx/T)/n,
    solved by augmented least squares (different numerical path from E1's normal equations)."""
    Y = R.values.astype(float)
    X = (R if inputs is None else inputs.reindex(R.index)).values.astype(float)
    T, N = Y.shape
    F = np.full((T, N), np.nan)
    e = 1 if include_last else 0
    for i in range(window, T):
        y = Y[i - window + 1 + e: i + e]
        x = X[i - window + e: i - 1 + e]
        okx = np.isfinite(x).mean(0) > min_frac
        oky = np.isfinite(y).mean(0) > min_frac
        if inputs is None:
            okx = oky = okx & oky
        if okx.sum() < 1 or oky.sum() < 5:
            continue
        x = x[:, okx]
        y = y[:, oky]
        mx, sx = np.nanmean(x, 0), np.nanstd(x, 0)
        my, sy = np.nanmean(y, 0), np.nanstd(y, 0)
        sx = np.where(sx > 0, sx, 1.0)
        sy = np.where(sy > 0, sy, 1.0)
        zx = np.nan_to_num((x - mx) / sx)
        zy = np.nan_to_num((y - my) / sy)
        tw, n = zx.shape
        pen = lam * np.trace(zx.T @ zx / tw) / n
        A = np.vstack([zx / np.sqrt(tw), np.sqrt(pen) * np.eye(n)])
        Bt = np.vstack([zy / np.sqrt(tw), np.zeros((n, zy.shape[1]))])
        B = np.linalg.lstsq(A, Bt, rcond=None)[0]          # (n_x, n_y): f = z_x @ B
        if part != "full":
            if inputs is not None:
                raise ValueError("parts need square G")
            D = np.diag(np.diag(B))
            B = {"diag": D, "offdiag": B - D, "sym": 0.5 * (B + B.T), "anti": 0.5 * (B - B.T)}[part]
        zt = np.nan_to_num((X[i, okx] - mx) / sx)
        f = np.full(N, np.nan)
        f[oky] = (zt @ B) * sy
        f[~np.isfinite(Y[i])] = np.nan
        F[i] = f
    return pd.DataFrame(F, index=R.index, columns=R.columns)


def ls_returns(W: pd.DataFrame, H: pd.DataFrame) -> pd.Series:
    """Own accounting: W formed at row t, H[t] = return realised over the holding period that follows t.
    Returned series is labelled by formation date (caller relabels)."""
    W = W.reindex(H.index)
    P = (W * H)
    ok = W.notna().any(axis=1) & H.notna().any(axis=1)
    return P.sum(axis=1, min_count=1).where(ok).dropna()


def strat_monthly(S: pd.DataFrame, R: pd.DataFrame):
    W = core.cs_rank_weights(S)
    pr = core.portfolio_returns(W, R)
    return W, pr


def summarize(pr: pd.Series, W=None, R=None, freq="m", periods=PER_M) -> dict:
    out = {}
    for p, (a, b) in periods.items():
        x = pr.loc[a:b].dropna()
        if len(x) < 24:
            continue
        d = core.perf(x, freq, W=W, R=R)
        out[p] = {"sr": d["sharpe"], "t": d["t_nw"], "mean_ann": d["mean_ann"], "vol_ann": d["vol_ann"],
                  "alpha_ann": d["ff"].get("alpha_ann"), "alpha_t": d["ff"].get("alpha_t"),
                  "to": d.get("turnover_per_period"), "be_bps": d.get("breakeven_bps"), "n": d["n"]}
    return out


def sr(x, ppy):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(ppy)) if len(x) > 10 and x.std() > 0 else np.nan


def hac_ols(y, X, lags=None):
    if lags is None:
        lags = int(np.floor(4 * (len(y) / 100) ** (2 / 9)))
    return sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})


def span(y: pd.Series, base: dict, F: pd.DataFrame, a, b, ppy, fac_cols=FAC7) -> dict:
    parts = [y.rename("y")] + [s.rename(k) for k, s in base.items()] + [F[fac_cols]]
    df = pd.concat(parts, axis=1, join="inner").loc[a:b].dropna()
    if len(df) < 36:
        return {"n": int(len(df))}
    m = hac_ols(df["y"], df[list(base) + list(fac_cols)])
    resid_sr = float(m.params["const"] / np.std(m.resid) * np.sqrt(ppy))
    return {"alpha_ann": float(m.params["const"] * ppy), "alpha_t": float(m.tvalues["const"]), "ir": resid_sr,
            "r2": float(m.rsquared), "n": int(len(df)), "beta_t": {k: round(float(m.tvalues[k]), 2) for k in base}}


def short_sum(d: dict) -> str:
    v = d.get("val", {})
    r = d.get("recent", {})
    return (f"val SR {v.get('sr', np.nan):5.2f} a_t {v.get('alpha_t', np.nan):5.2f} BE {v.get('be_bps', np.nan) or np.nan:5.1f}"
            f" | recent SR {r.get('sr', np.nan):5.2f} a_t {r.get('alpha_t', np.nan):5.2f}")


# ============================================================================ holding windows from daily data
def cumlog(Dv: np.ndarray):
    fin = np.isfinite(Dv)
    C = np.vstack([np.zeros(Dv.shape[1]), np.cumsum(np.log1p(np.where(fin, Dv, 0.0)), axis=0)])
    Cn = np.vstack([np.zeros(Dv.shape[1]), np.cumsum(fin, axis=0)])
    return C, Cn


def window_returns(C, Cn, s: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Compounded return over daily rows [s, e) for each window (NaN if no finite day or out of range)."""
    T = C.shape[0] - 1
    out = np.full((len(s), C.shape[1]), np.nan)
    ok = (s >= 0) & (e <= T) & (e > s)
    out[ok] = np.expm1(C[e[ok]] - C[s[ok]])
    cnt = np.zeros_like(out)
    cnt[ok] = Cn[e[ok]] - Cn[s[ok]]
    out[cnt == 0] = np.nan
    return out


def monthly_holding(Rd: pd.DataFrame, months: pd.DatetimeIndex, L: int) -> pd.DataFrame:
    """H[t] = compounded return from the close of trading day L of month t+1 to the close of trading day L of month
    t+2 (L=0: exactly calendar month t+1).  Index = formation month-end t."""
    dates = Rd.index
    per = dates.to_period("M")
    pos = pd.Series(np.arange(len(dates)), index=per)
    first = pos.groupby(level=0).min()
    C, Cn = cumlog(Rd.values.astype(float))
    mp = pd.DatetimeIndex(months).to_period("M")
    s = np.array([first.get(p + 1, -10 ** 9) for p in mp]) + L
    e = np.array([first.get(p + 2, 10 ** 9) for p in mp]) + L
    last_full = first.index.max()
    # the last month in the data has no 'first day of p+2': allow e = len(dates) only when L == 0
    e = np.where((mp + 2 > last_full) & (mp + 1 <= last_full) & (L == 0), len(dates), e)
    H = window_returns(C, Cn, s.astype(np.int64), np.minimum(e, 10 ** 9).astype(np.int64))
    return pd.DataFrame(H, index=months, columns=Rd.columns)


# ============================================================================ T0 / T1 : reproduction + look-ahead
def stage_reproduce(U_m: dict) -> dict:
    res = {}
    E1_claim = {"sbm25_vw": {"val_sr": 0.72, "val_alpha_t": 4.43, "recent_sr": 0.34, "be": 24.7},
                "sbm100_vw": {"val_sr": 0.71, "val_alpha_t": 4.97, "recent_sr": 0.51, "be": 21.9}}
    for u in ("sbm25_vw", "sbm100_vw"):
        R = U_m[u]
        S_mine = prop_forecast(R, 120, 1.0)
        S_e1 = pd.DataFrame(run_engine(R, 120, 1, 1.0, want=["full"])["full"], index=R.index, columns=R.columns)
        W, pr = strat_monthly(S_mine, R)
        W2, pr2 = strat_monthly(S_e1, R)
        # own accounting cross-check of core.portfolio_returns
        H0 = R.shift(-1)
        pr_own = ls_returns(W, H0)
        pr_own.index = pd.DatetimeIndex(pd.Series(R.index, index=R.index).shift(-1).reindex(pr_own.index).values)
        nv(1)
        d = summarize(pr, W, R)
        res[u] = {"mine": d, "claim": E1_claim[u],
                  "max_abs_forecast_diff_vs_E1_engine": float(np.nanmax(np.abs(S_mine.values - S_e1.values))),
                  "sr_val_E1_engine": sr(pr2.loc[VAL[0]:], 12),
                  "max_abs_return_diff_own_vs_core_accounting": float((pr_own - pr).abs().max())}
        log(f"[T1] {u}: {short_sum(d)} | design SR {d['design']['sr']:.2f} | post2019 SR {d['post2019']['sr']:.2f} "
            f"| diff vs E1 engine {res[u]['max_abs_forecast_diff_vs_E1_engine']:.2e}")
    return res


def stage_lookahead(U_m: dict) -> dict:
    out = {}
    rng = np.random.default_rng(1)
    for u in ("sbm25_vw", "sbm100_vw"):
        R = U_m[u]
        idx = R.loc["1990":"2026-09"].index
        dates = sorted(rng.choice(idx, 4, replace=False).tolist()) + [idx[-1]]
        full_m = prop_forecast(R, 120, 1.0)
        full_e = pd.DataFrame(run_engine(R, 120, 1, 1.0, want=["full"])["full"], index=R.index, columns=R.columns)
        dm, de = [], []
        for d in dates:
            Rt = R.loc[:d]
            pm = prop_forecast(Rt, 120, 1.0)
            pe = pd.DataFrame(run_engine(Rt, 120, 1, 1.0, want=["full"])["full"], index=Rt.index, columns=Rt.columns)
            dm.append(float(np.nanmax(np.abs(pm.loc[d].values - full_m.loc[d].values))))
            de.append(float(np.nanmax(np.abs(pe.loc[d].values - full_e.loc[d].values))))
        out[u] = {"dates": [str(pd.Timestamp(d).date()) for d in dates], "max_diff_independent": dm, "max_diff_E1_engine": de}
        # signal shift controls
        W = core.cs_rank_weights(full_m)
        prf = core.portfolio_returns(core.cs_rank_weights(full_m.shift(-1)), R)     # uses month t+1 info: look-ahead
        prl = core.portfolio_returns(core.cs_rank_weights(full_m.shift(1)), R)      # one month stale
        out[u]["sr_val_signal_from_future_month(lookahead_control)"] = sr(prf.loc[VAL[0]:], 12)
        out[u]["sr_val_signal_stale_1m"] = sr(prl.loc[VAL[0]:], 12)
        out[u]["sr_recent_signal_stale_1m"] = sr(prl.loc[REC[0]:], 12)
        # include the most recent pair (x_{t-1}, y_t) in the window (legitimately known at t): E1 is conservative
        Sl = prop_forecast(R, 120, 1.0, include_last=True)
        prx = core.portfolio_returns(core.cs_rank_weights(Sl), R)
        out[u]["sr_val_include_last_pair"] = sr(prx.loc[VAL[0]:], 12)
        out[u]["sr_recent_include_last_pair"] = sr(prx.loc[REC[0]:], 12)
        nv(3)
        log(f"[T0] {u}: truncation max diff indep {max(dm):.1e} E1 {max(de):.1e}; future-signal SR "
            f"{out[u]['sr_val_signal_from_future_month(lookahead_control)']:.2f}; stale-1m SR {out[u]['sr_val_signal_stale_1m']:.2f}"
            f"; incl. last pair SR {out[u]['sr_val_include_last_pair']:.2f}")
    # monthly compounding alignment: compounded daily MKT+RF vs French monthly MKT+RF
    dm = us(core.compound((FD[["MKT"]].add(FD["RF"], axis=0)), "ME"))["MKT"]
    mm = (FMm["MKT"] + FMm["RF"]).reindex(dm.index)
    ok = dm.notna() & mm.notna()
    out["compounding_check"] = {"months": int(ok.sum()), "corr": float(np.corrcoef(dm[ok], mm[ok])[0, 1]),
                                "max_abs_diff": float((dm[ok] - mm[ok]).abs().max()),
                                "median_abs_diff": float((dm[ok] - mm[ok]).abs().median()),
                                "index_identical_to_factor_file": bool(dm.index.isin(FMm.index).all())}
    log(f"[T0] compounding check: {rnd(out['compounding_check'], 5)}")
    return out


# ============================================================================ T2 : hyper-parameter neighbourhood
def stage_grid(U_m: dict) -> dict:
    out = {}
    for u in ("sbm25_vw", "sbm100_vw"):
        rows = []
        for window in (60, 120, 240):
            for lam in (0.1, 1.0, 10.0, 100.0):
                S = prop_forecast(U_m[u], window, lam)
                W, pr = strat_monthly(S, U_m[u])
                nv(1)
                rows.append({"window": window, "lam": lam, "sr_design": sr(pr.loc[DES_M[0]:DES_M[1]], 12),
                             "sr_val": sr(pr.loc[VAL[0]:], 12), "sr_recent": sr(pr.loc[REC[0]:], 12),
                             "alpha_t_val": core.factor_alpha(pr.loc[VAL[0]:], "m")["alpha_t"]})
        df = pd.DataFrame(rows)
        out[u] = {"grid": rnd(df.to_dict(orient="records")),
                  "sr_val_median": float(df["sr_val"].median()), "sr_val_min": float(df["sr_val"].min()),
                  "sr_val_max": float(df["sr_val"].max()), "sr_recent_median": float(df["sr_recent"].median()),
                  "rank_of_headline_config_in_val": int((df["sr_val"] > df.loc[(df.window == 120) & (df.lam == 1.0), "sr_val"].iloc[0]).sum()) + 1}
        log(f"[T2] {u}: grid val SR median {out[u]['sr_val_median']:.2f} [{out[u]['sr_val_min']:.2f},{out[u]['sr_val_max']:.2f}]"
            f", recent median {out[u]['sr_recent_median']:.2f}; headline rank {out[u]['rank_of_headline_config_in_val']}/12")
    return out


# ============================================================================ T3 : own-return controls, KMP, factor propagators
def own_signals(R: pd.DataFrame):
    lr = np.log1p(R)
    r12 = np.expm1(lr.rolling(12, min_periods=12).sum())
    r12_2 = np.expm1(lr.shift(1).rolling(11, min_periods=11).sum())
    return R, r12, r12_2


def cs_z(S: pd.DataFrame) -> pd.DataFrame:
    r = S.rank(axis=1)
    r = r.sub(r.mean(axis=1), axis=0)
    return r.div(r.std(axis=1).replace(0, np.nan), axis=0)


def fama_macbeth(R: pd.DataFrame, preds: dict, a, b) -> dict:
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    Y = R.shift(-1).values
    real = pd.Series(R.index, index=R.index).shift(-1).values
    names = list(preds)
    Z = np.stack([cs_z(preds[k]).reindex(R.index).values for k in names], axis=2)   # T x N x K
    rows, dates = [], []
    for t in range(len(R)):
        rd = real[t]
        if pd.isna(rd) or not (a <= pd.Timestamp(rd) <= b):
            continue
        y = Y[t]
        X = Z[t]
        ok = np.isfinite(y) & np.isfinite(X).all(1)
        if ok.sum() < len(names) + 5:
            continue
        Xo = np.column_stack([np.ones(ok.sum()), X[ok]])
        bb = np.linalg.lstsq(Xo, y[ok], rcond=None)[0]
        rows.append(bb[1:])
        dates.append(rd)
    df = pd.DataFrame(rows, index=pd.DatetimeIndex(dates), columns=names)
    return {k: {"mean_bp_per_month_per_sd": float(df[k].mean() * 1e4), "t_nw": core.nw_tstat(df[k])} for k in names} | {"n": int(len(df))}


def residualize_signal(S: pd.DataFrame, controls: list) -> pd.DataFrame:
    Zs = cs_z(S)
    Zc = [cs_z(c).reindex(S.index) for c in controls]
    out = np.full(S.shape, np.nan)
    for t in range(len(S)):
        y = Zs.values[t]
        X = np.column_stack([c.values[t] for c in Zc])
        ok = np.isfinite(y) & np.isfinite(X).all(1)
        if ok.sum() < X.shape[1] + 5:
            continue
        Xo = np.column_stack([np.ones(ok.sum()), X[ok]])
        bb = np.linalg.lstsq(Xo, y[ok], rcond=None)[0]
        out[t, ok] = y[ok] - Xo @ bb
    return pd.DataFrame(out, index=S.index, columns=S.columns)


def kmp_strategies(R: pd.DataFrame, window: int = 120, demean: bool = False) -> dict:
    """Kelly-Malamud-Pedersen (2023, JF) principal portfolios on the same assets with 1-month own-return signals.
    S_t = rank-normalised own return in [-0.5, 0.5]; Pi_t = (1/window) sum R_{s+1} S_s' over pairs with s+1 in
    (t-window, t] (all known at t).  Strategy return S_t' L R_{t+1}: lin_full L=Pi', lin_sym L=Pi_s (all PEPs),
    lin_anti L=(Pi'-Pi)/2 (all PAPs, E = ||Pi_a||^2 >= 0); pep_k = top-|eigenvalue| PEPs (signed); pap_k = top PAP pairs.
    Weights are NOT demeaned (as in KMP); market exposure is handled by the factor regression."""
    if demean:                                # cross-sectionally demeaned returns -> dollar-neutral PPs
        R = R.sub(R.mean(axis=1), axis=0)
    Rv = R.values.astype(float)
    T, N = Rv.shape
    rk = R.rank(axis=1)
    n = R.notna().sum(axis=1)
    Sv = np.nan_to_num(rk.sub((n + 1) / 2, axis=0).div(n, axis=0).values)
    Rz = np.nan_to_num(Rv)
    keys = ["lin_full", "lin_sym", "lin_anti", "pep1", "pep3", "pap1", "pap3"]
    out = {k: np.full(T, np.nan) for k in keys}
    for t in range(window, T - 1):
        Ss = Sv[t - window: t]
        Rs = Rz[t - window + 1: t + 1]
        Pi = Rs.T @ Ss / window
        st = Sv[t]
        rn = np.nan_to_num(Rv[t + 1])
        Ps = 0.5 * (Pi + Pi.T)
        out["lin_full"][t + 1] = (Pi @ st) @ rn
        out["lin_sym"][t + 1] = (Ps @ st) @ rn
        out["lin_anti"][t + 1] = ((0.5 * (Pi - Pi.T)) @ st) @ rn
        lam, V = np.linalg.eigh(Ps)
        order = np.argsort(-np.abs(lam))
        peps = [np.sign(lam[k]) * (V[:, k] @ st) * (V[:, k] @ rn) for k in order[:3]]
        out["pep1"][t + 1] = peps[0]
        out["pep3"][t + 1] = sum(peps)
        M = 0.5 * (Pi.T - Pi)
        U_, s_, Vt_ = np.linalg.svd(M)
        paps = []
        for k in range(3):
            u_, v_ = U_[:, 2 * k], Vt_[2 * k, :]
            Lk = np.outer(u_, v_) - np.outer(v_, u_)
            sgn = 1.0 if np.trace(Lk @ Pi) >= 0 else -1.0
            paps.append(sgn * (st @ Lk @ rn))
        out["pap1"][t + 1] = paps[0]
        out["pap3"][t + 1] = sum(paps)
    return {k: pd.Series(v, index=R.index).dropna() for k, v in out.items()}


def row_col_signals(R: pd.DataFrame, n_side: int):
    V = R.values
    T, N = V.shape
    rows = np.arange(N) // n_side
    cols = np.arange(N) % n_side
    Srow = np.full_like(V, np.nan)
    Scol = np.full_like(V, np.nan)
    for g in range(n_side):
        m = rows == g
        Srow[:, m] = np.nanmean(V[:, m], axis=1, keepdims=True)
        m = cols == g
        Scol[:, m] = np.nanmean(V[:, m], axis=1, keepdims=True)
    Srow[~np.isfinite(V)] = np.nan
    Scol[~np.isfinite(V)] = np.nan
    return pd.DataFrame(Srow, index=R.index, columns=R.columns), pd.DataFrame(Scol, index=R.index, columns=R.columns)


def stage_controls(U_m: dict) -> tuple[dict, dict]:
    out, keep = {}, {}
    F = FMm
    FMts = pd.DataFrame({f"TSM_{k}": np.sign(F[k].shift(1)) * F[k] for k in FAC6})
    for u, nside in (("sbm25_vw", 5), ("sbm100_vw", 10)):
        R = U_m[u]
        S = prop_forecast(R, 120, 1.0)
        W, pr = strat_monthly(S, R)
        r1, r12, r12_2 = own_signals(R)
        Srow, Scol = row_col_signals(R, nside)
        # factor propagator (lagged FF6 -> portfolios), one-factor market lead-lag
        Sfac = prop_forecast(R, 120, 1.0, inputs=F[FAC6].reindex(R.index))
        Smkt = prop_forecast(R, 120, 1.0, inputs=F[["MKT"]].reindex(R.index))
        strats = {"mom1": r1, "mom12": r12, "mom12_2": r12_2, "row_mom": Srow, "col_mom": Scol, "fac_prop": Sfac,
                  "mkt_leadlag": Smkt}
        srs = {k: strat_monthly(v, R)[1] for k, v in strats.items()}
        # residualised propagator signal (orthogonal to own 1m and own 12m, cross-sectionally each month)
        Sres = residualize_signal(S, [r1, r12])
        Wres, prres = strat_monthly(Sres, R)
        Sres2 = residualize_signal(S, [r1, r12, Srow, Scol])
        Wres2, prres2 = strat_monthly(Sres2, R)
        kmp = kmp_strategies(R, 120)
        kmpd = kmp_strategies(R, 120, demean=True)
        nv(len(strats) + 2 + len(kmp) + len(kmpd))
        rec = {"strategy_perf": {k: rnd(summarize(v, None, None)) for k, v in srs.items()},
               "resid_on_own1m_12m": rnd(summarize(prres, Wres, R)),
               "resid_on_own1m_12m_rowmom_colmom": rnd(summarize(prres2, Wres2, R)),
               "kmp_perf": {k: {p: {"sr": sr(v.loc[a:b], 12), "alpha_t": core.factor_alpha(v.loc[a:b], "m").get("alpha_t")}
                                for p, (a, b) in PER_M.items()} for k, v in kmp.items()},
               "kmp_demeaned_perf": {k: {p: {"sr": sr(v.loc[a:b], 12), "alpha_t": core.factor_alpha(v.loc[a:b], "m").get("alpha_t")}
                                         for p, (a, b) in PER_M.items()} for k, v in kmpd.items()}}
        # Fama-MacBeth
        rec["fama_macbeth"] = {}
        for p, (a, b) in (("val", VAL), ("recent", REC)):
            rec["fama_macbeth"][p] = {
                "prop_only": fama_macbeth(R, {"prop": S}, a, b),
                "prop+own1m": fama_macbeth(R, {"prop": S, "own1m": r1}, a, b),
                "prop+own1m+own12m": fama_macbeth(R, {"prop": S, "own1m": r1, "own12m": r12}, a, b),
                "prop+own1m+own12_2": fama_macbeth(R, {"prop": S, "own1m": r1, "own12_2": r12_2}, a, b),
                "prop+own1m+own12m+row+col": fama_macbeth(R, {"prop": S, "own1m": r1, "own12m": r12, "row1m": Srow,
                                                              "col1m": Scol}, a, b),
                "own1m+own12m": fama_macbeth(R, {"own1m": r1, "own12m": r12}, a, b)}
        # spanning regressions (monthly French factors FF5+UMD+STR)
        sets = {"FF7": {},
                "FF7+mom1+mom12": {k: srs[k] for k in ("mom1", "mom12")},
                "FF7+mom1+mom12+row+col": {k: srs[k] for k in ("mom1", "mom12", "row_mom", "col_mom")},
                "FF7+fac_prop": {"fac_prop": srs["fac_prop"]},
                "FF7+mkt_leadlag": {"mkt_leadlag": srs["mkt_leadlag"]},
                "FF7+TSM6": {c: FMts[c] for c in FMts.columns},
                "FF7+KMP(lin_full,pep3,pap3)": {k: kmp[k] for k in ("lin_full", "pep3", "pap3")},
                "FF7+KMP(lin_full,lin_sym,lin_anti)": {k: kmp[k] for k in ("lin_full", "lin_sym", "lin_anti")},
                "FF7+KMPdm(lin_full,pep3,pap3)": {f"dm_{k}": kmpd[k] for k in ("lin_full", "pep3", "pap3")},
                "FF7+all": {**{k: srs[k] for k in ("mom1", "mom12", "row_mom", "col_mom", "fac_prop")},
                            **{k: kmp[k] for k in ("lin_full", "pep3", "pap3")}}}
        rec["spanning"] = {nm: {p: span(pr, base, F, a, b, 12) for p, (a, b) in (("val", VAL), ("recent", REC), ("post2019", POST))}
                           for nm, base in sets.items()}
        nv(len(sets))
        out[u] = rec
        keep[u] = {"S": S, "W": W, "pr": pr}
        SERIES[u] = pr
        fmv = rec["fama_macbeth"]["val"]
        log(f"[T3] {u}: FM val t(prop) alone {fmv['prop_only']['prop']['t_nw']:.2f} | +own1m {fmv['prop+own1m']['prop']['t_nw']:.2f}"
            f" (own1m t {fmv['prop+own1m']['own1m']['t_nw']:.2f}) | +own1m+12m {fmv['prop+own1m+own12m']['prop']['t_nw']:.2f}"
            f" | +row+col {fmv['prop+own1m+own12m+row+col']['prop']['t_nw']:.2f}")
        log(f"[T3] {u}: residualised(own1m,12m) {short_sum(rec['resid_on_own1m_12m'])}; +row/col {short_sum(rec['resid_on_own1m_12m_rowmom_colmom'])}")
        for nm in sets:
            v = rec["spanning"][nm]
            log(f"[T3] {u}: span {nm:34s} val a_t {v['val'].get('alpha_t', np.nan):5.2f} IR {v['val'].get('ir', np.nan):5.2f} "
                f"| recent a_t {v['recent'].get('alpha_t', np.nan):5.2f} | post2019 a_t {v['post2019'].get('alpha_t', np.nan):5.2f} "
                f"| betas_t {v['val'].get('beta_t')}")
        log(f"[T3] {u}: KMP-demeaned val SR " + ", ".join(f"{k} {rec['kmp_demeaned_perf'][k]['val']['sr']:.2f}" for k in kmpd)
            + " | recent SR " + ", ".join(f"{k} {rec['kmp_demeaned_perf'][k]['recent']['sr']:.2f}" for k in kmpd))
        log(f"[T3] {u}: KMP val SR " + ", ".join(f"{k} {rec['kmp_perf'][k]['val']['sr']:.2f}" for k in kmp)
            + " | recent SR " + ", ".join(f"{k} {rec['kmp_perf'][k]['recent']['sr']:.2f}" for k in kmp))
        log(f"[T3] {u}: baselines val SR " + ", ".join(f"{k} {rec['strategy_perf'][k]['val']['sr']:.2f}" for k in srs))
    return out, keep


# ============================================================================ T4 : size exclusions and EW
def size_contrib(W: pd.DataFrame, R: pd.DataFrame, groups: np.ndarray, a, b) -> dict:
    Wl = W.reindex(R.index)
    Rf = R.shift(-1)
    real = pd.Series(R.index, index=R.index).shift(-1)
    sel = (real >= pd.Timestamp(a)) & (real <= pd.Timestamp(b))
    C = (Wl * Rf)[sel]
    Wv = Wl[sel]
    out = {"total_pct_yr": float(C.sum(axis=1).mean() * 1200)}
    for g in np.unique(groups):
        m = groups == g
        Cg = C.iloc[:, m]
        Wg = Wv.iloc[:, m]
        out[f"q{g + 1}"] = {"total_pct_yr": float(Cg.sum(axis=1).mean() * 1200),
                            "long_leg_pct_yr": float(Cg.where(Wg > 0, 0).sum(axis=1).mean() * 1200),
                            "short_leg_pct_yr": float(Cg.where(Wg < 0, 0).sum(axis=1).mean() * 1200),
                            "mean_abs_w": float(Wg.abs().sum(axis=1).mean()),
                            "mean_net_w": float(Wg.sum(axis=1).mean())}
    return out


def stage_exclusions(U_m: dict, keep: dict) -> dict:
    out = {"contrib": {}}
    for u, nside in (("sbm25_vw", 5), ("sbm100_vw", 10)):
        R = U_m[u]
        W = keep[u]["W"]
        grp = np.arange(R.shape[1]) // nside
        if nside == 10:
            grp = grp // 2          # deciles -> quintiles
        out["contrib"][u] = {p: rnd(size_contrib(W, R, grp, a, b)) for p, (a, b) in (("val", VAL), ("recent", REC))}
        c = out["contrib"][u]["val"]
        log(f"[T4] {u} contribution by size quintile (val, %/yr): " + " ".join(
            f"q{g}: {c[f'q{g}']['total_pct_yr']:.2f} (L {c[f'q{g}']['long_leg_pct_yr']:.2f} S {c[f'q{g}']['short_leg_pct_yr']:.2f})"
            for g in range(1, 6)))
    variants = {
        "sbm25_vw_noME1": ("sbm25_vw", slice(5, 25), None),
        "sbm25_vw_noME12": ("sbm25_vw", slice(10, 25), None),
        "sbm25_vw_ME45only": ("sbm25_vw", slice(15, 25), None),
        "sbm25_vw_allinputs_trade_noME1": ("sbm25_vw", slice(5, 25), "all"),
        "sbm100_vw_noME12": ("sbm100_vw", slice(20, 100), None),
        "sbm100_vw_noME1to4": ("sbm100_vw", slice(40, 100), None),
        "sbm25_ew": ("sbm25_ew", slice(0, 25), None),
        "sbm25_ew_noME1": ("sbm25_ew", slice(5, 25), None),
        "sbm100_ew": ("sbm100_ew", slice(0, 100), None),
        "sbm100_ew_noME12": ("sbm100_ew", slice(20, 100), None),
    }
    out["variants"] = {}
    for nm, (u, sl, inp) in variants.items():
        Rf = U_m[u]
        R = Rf.iloc[:, sl]
        S = prop_forecast(R, 120, 1.0, inputs=(Rf if inp == "all" else None))
        W, pr = strat_monthly(S, R)
        nv(1)
        SERIES[nm] = pr
        out["variants"][nm] = rnd(summarize(pr, W, R))
        d = out["variants"][nm]
        log(f"[T4] {nm:32s} {short_sum(d)} | design SR {d.get('design', {}).get('sr')} | post2019 SR {d.get('post2019', {}).get('sr')}")
    return out


# ============================================================================ T5 : implementation lags (proper shifted holding)
def stage_lags(U_m: dict, U_d: dict, keep: dict) -> dict:
    out = {}
    F7 = FD[FAC7]
    for u in ("sbm25_vw", "sbm100_vw", "sbm25_vw_noME1"):
        if u == "sbm25_vw_noME1":
            R = U_m["sbm25_vw"].iloc[:, 5:]
            Rd = U_d["sbm25_vw"].iloc[:, 5:]
            W = core.cs_rank_weights(prop_forecast(R, 120, 1.0))
        else:
            R, Rd, W = U_m[u], U_d[u], keep[u]["W"]
        months = R.index
        real = pd.Series(months, index=months).shift(-1)
        out[u] = {}
        for L in (0, 1, 5, 10):
            H = monthly_holding(Rd, months, L)
            HF = monthly_holding(F7, months, L)
            pr = ls_returns(W, H)
            Fw = HF.reindex(pr.index)
            pr.index = pd.DatetimeIndex(real.reindex(pr.index).values)
            Fw.index = pr.index
            pr = pr[pr.index.notna()]
            Fw = Fw.loc[pr.index]
            nv(1)
            rec = {}
            for p, (a, b) in (("val", VAL), ("recent", REC)):
                x = pr.loc[a:b]
                ff_d = span(x, {}, Fw, a, b, 12, FAC7)           # factors compounded over the same shifted window
                ff_m = core.factor_alpha(x, "m")                  # French monthly factors (E1 convention)
                rec[p] = {"sr": sr(x, 12), "t": core.nw_tstat(x), "mean_ann": float(x.mean() * 12),
                          "alpha_t_window_factors": ff_d.get("alpha_t"), "alpha_t_monthly_factors": ff_m.get("alpha_t")}
            if L == 0:
                base = core.portfolio_returns(W, R)
                rec["max_diff_vs_standard_L0"] = float((base.reindex(pr.index) - pr).abs().max())
            # E1-style approximation: cash during the first L days of the month
            if L > 0:
                dates = Rd.index
                per = dates.to_period("M")
                first = pd.Series(np.arange(len(dates)), index=per).groupby(level=0).min()
                C, Cn = cumlog(Rd.values.astype(float))
                mp = months.to_period("M")
                s = np.array([first.get(p_ + 1, -10 ** 9) for p_ in mp]) + L
                e = np.array([first.get(p_ + 2, len(dates)) for p_ in mp])
                Hc = pd.DataFrame(window_returns(C, Cn, s.astype(np.int64), e.astype(np.int64)), index=months, columns=Rd.columns)
                prc = ls_returns(W, Hc)
                prc.index = pd.DatetimeIndex(real.reindex(prc.index).values)
                rec["E1_style_cash_first_L_days_val_sr"] = sr(prc.loc[VAL[0]:], 12)
                rec["E1_style_cash_first_L_days_recent_sr"] = sr(prc.loc[REC[0]:], 12)
            out[u][f"L{L}"] = rnd(rec)
            SERIES[f"{u}_L{L}"] = pr
        log(f"[T5] {u}: " + " | ".join(f"L{L}: val SR {out[u][f'L{L}']['val']['sr']:.2f} a_t {out[u][f'L{L}']['val']['alpha_t_window_factors']:.2f}"
                                       f" rec {out[u][f'L{L}']['recent']['sr']:.2f}" for L in (0, 1, 5, 10))
            + f" | L0 check {out[u]['L0'].get('max_diff_vs_standard_L0')}")
    return out


# ============================================================================ T6 : bootstrap + concentration
def stationary_bootstrap_sr(x: np.ndarray, ppy: float, B: int = 5000, mean_block: float = 6, seed: int = 0) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    rng = np.random.default_rng(seed)
    idx = np.empty((B, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, B)
    jump = rng.random((B, n)) < 1.0 / mean_block
    starts = rng.integers(0, n, (B, n))
    for t in range(1, n):
        idx[:, t] = np.where(jump[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    xs = x[idx]
    s = xs.mean(1) / xs.std(1, ddof=1) * np.sqrt(ppy)
    return {"sr": float(x.mean() / x.std(ddof=1) * np.sqrt(ppy)), "ci95": [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))],
            "ci90": [float(np.percentile(s, 5)), float(np.percentile(s, 95))], "p_sr_le_0": float((s <= 0).mean()),
            "mean_block": mean_block, "B": B, "n": n}


def concentration(pr: pd.Series, ppy: float) -> dict:
    x = pr.dropna()
    tot = x.sum()
    srt = x.sort_values(ascending=False)
    out = {"n": int(len(x)), "sr": sr(x, ppy)}
    for k in (5, 10, 20):
        out[f"top{k}_share_of_total"] = float(srt.iloc[:k].sum() / tot) if tot != 0 else np.nan
        out[f"sr_excl_top{k}"] = sr(srt.iloc[k:], ppy)
        out[f"sr_excl_top{k}_and_bottom{k}"] = sr(srt.iloc[k:-k], ppy)
    eps = {"2000-2002": ("2000-01-01", "2002-12-31"), "2008-2009": ("2008-01-01", "2009-12-31"),
           "2020": ("2020-01-01", "2020-12-31"), "2026": ("2026-01-01", "2026-12-31"),
           "1999-2000_dotcom": ("1999-01-01", "2000-12-31")}
    out["episodes"] = {}
    for k, (a, b) in eps.items():
        ins = x.loc[a:b]
        exc = x.drop(ins.index)
        out["episodes"][k] = {"n": int(len(ins)), "share_of_total": float(ins.sum() / tot) if tot != 0 else np.nan,
                              "sr_excluding": sr(exc, ppy), "mean_ann_inside": float(ins.mean() * ppy) if len(ins) else None}
    jan = x[x.index.month == 1]
    nj = x[x.index.month != 1]
    out["january"] = {"share_of_total": float(jan.sum() / tot), "mean_jan_ann_equiv": float(jan.mean() * ppy),
                      "sr_non_january": sr(nj, ppy), "mean_non_jan_ann": float(nj.mean() * ppy)}
    yr = x.groupby(x.index.year).sum()
    out["years"] = {"n": int(len(yr)), "frac_positive": float((yr > 0).mean()), "best": [int(yr.idxmax()), float(yr.max())],
                    "worst": [int(yr.idxmin()), float(yr.min())], "by_year_pct": {int(k): round(float(v) * 100, 2) for k, v in yr.items()}}
    roll = x.rolling(int(5 * ppy)).apply(lambda z: z.mean() / z.std() * np.sqrt(ppy), raw=True).dropna()
    if len(roll):
        out["rolling5y_sr"] = {"median": float(roll.median()), "min": float(roll.min()), "max": float(roll.max()),
                               "frac_negative": float((roll < 0).mean()), "last": float(roll.iloc[-1])}
    return out


# ============================================================================ T7 : costs
def per_asset_turnover(W: pd.DataFrame, R: pd.DataFrame) -> pd.DataFrame:
    """core.turnover logic (drift-adjusted) but per asset: |w_t - drifted w_{t-1}|; row t = trade made at t."""
    Wf = W.reindex(R.index).fillna(0.0)
    Rr = R.reindex_like(Wf).fillna(0.0)
    dr = Wf.shift(1) * (1 + Rr)
    dr = dr.div(dr.abs().sum(axis=1).replace(0, np.nan) / 2.0, axis=0).fillna(0.0)
    return (Wf - dr).abs()


def net_of_costs(pr: pd.Series, W: pd.DataFrame, R: pd.DataFrame, cost_bp: np.ndarray, borrow_ann: np.ndarray | None,
                 ppy: float, periods: dict) -> dict:
    TOa = per_asset_turnover(W, R)
    cost = (TOa * (cost_bp * 1e-4)).sum(axis=1)                # cost of the trade made at formation date t
    real = pd.Series(R.index, index=R.index).shift(-1)
    cost.index = pd.DatetimeIndex(real.reindex(cost.index).values)
    cost = cost[cost.index.notna()]
    tot = cost.reindex(pr.index).fillna(0.0)
    if borrow_ann is not None:
        Wl = W.reindex(R.index)
        bf = (Wl.clip(upper=0).abs() * (borrow_ann / ppy)).sum(axis=1)
        bf.index = pd.DatetimeIndex(real.reindex(bf.index).values)
        bf = bf[bf.index.notna()]
        tot = tot + bf.reindex(pr.index).fillna(0.0)
    net = pr - tot
    return {p: {"gross_sr": sr(pr.loc[a:b], ppy), "net_sr": sr(net.loc[a:b], ppy), "gross_mean_ann": float(pr.loc[a:b].mean() * ppy),
                "cost_ann": float(tot.loc[a:b].mean() * ppy), "net_mean_ann": float(net.loc[a:b].mean() * ppy)}
            for p, (a, b) in periods.items()}


COST_Q = {"low": np.array([50, 25, 15, 10, 5.0]), "mid": np.array([100, 50, 30, 20, 10.0]),
          "high": np.array([150, 75, 40, 25, 10.0])}
BORROW_Q = np.array([0.03, 0.01, 0.005, 0.003, 0.003])       # annual short-borrow fee by size quintile (sensitivity)


def stage_costs(U_m: dict, keep: dict) -> dict:
    out = {}
    per = {"val": VAL, "recent": REC}
    for u, nside in (("sbm25_vw", 5), ("sbm100_vw", 10)):
        R, W, pr = U_m[u], keep[u]["W"], keep[u]["pr"]
        q = np.arange(R.shape[1]) // nside
        if nside == 10:
            q = q // 2
        out[u] = {}
        for sc, cq in COST_Q.items():
            out[u][sc] = rnd(net_of_costs(pr, W, R, cq[q], None, 12, per))
            out[u][sc + "+borrow"] = rnd(net_of_costs(pr, W, R, cq[q], BORROW_Q[q], 12, per))
        out[u]["flat_25bp"] = rnd(net_of_costs(pr, W, R, np.full(R.shape[1], 25.0), None, 12, per))
        TOa = per_asset_turnover(W, R).loc["1989-12":"2026-09"]
        out[u]["turnover_share_by_size_quintile"] = [round(float(TOa.iloc[:, q == g].sum(axis=1).mean() / TOa.sum(axis=1).mean()), 3)
                                                     for g in range(5)]
        log(f"[T7] {u}: net SR val/recent  low {out[u]['low']['val']['net_sr']:.2f}/{out[u]['low']['recent']['net_sr']:.2f}  "
            f"mid {out[u]['mid']['val']['net_sr']:.2f}/{out[u]['mid']['recent']['net_sr']:.2f}  high {out[u]['high']['val']['net_sr']:.2f}/"
            f"{out[u]['high']['recent']['net_sr']:.2f}  mid+borrow {out[u]['mid+borrow']['val']['net_sr']:.2f}  flat25 "
            f"{out[u]['flat_25bp']['val']['net_sr']:.2f} | TO share by size q {out[u]['turnover_share_by_size_quintile']}")
    return out


# ============================================================================ T9 : follow-ups (channel identification, timing of the profit)
def stage_followups(U_m: dict, U_d: dict, keep: dict) -> dict:
    out = {}
    F = FMm
    for u in ("sbm25_vw", "sbm100_vw"):
        R, S, pr = U_m[u], keep[u]["S"], keep[u]["pr"]
        rec = {}
        # (a) which lagged factor carries the cross-predictability?  single-factor input propagators
        single = {}
        for k in FAC6:
            Sk = prop_forecast(R, 120, 1.0, inputs=F[[k]].reindex(R.index))
            single[k] = strat_monthly(Sk, R)[1]
            nv(1)
        Sfac = prop_forecast(R, 120, 1.0, inputs=F[FAC6].reindex(R.index))
        Sfac3 = prop_forecast(R, 120, 1.0, inputs=F[["MKT", "SMB", "HML"]].reindex(R.index))
        prfac = strat_monthly(Sfac, R)[1]
        prfac3 = strat_monthly(Sfac3, R)[1]
        nv(1)
        rec["single_factor_input_propagators"] = {k: {p_: {"sr": sr(v.loc[a:b], 12), "alpha_t": core.factor_alpha(v.loc[a:b], "m").get("alpha_t")}
                                                      for p_, (a, b) in (("val", VAL), ("recent", REC))} for k, v in single.items()}
        rec["fac3_input_propagator"] = {p_: {"sr": sr(prfac3.loc[a:b], 12), "alpha_t": core.factor_alpha(prfac3.loc[a:b], "m").get("alpha_t")}
                                        for p_, (a, b) in (("val", VAL), ("recent", REC))}
        rec["span_prop_on_single"] = {k: {p_: span(pr, {f"Pin_{k}": v}, F, a, b, 12) for p_, (a, b) in (("val", VAL), ("recent", REC))}
                                      for k, v in single.items()}
        rec["span_prop_on_fac3"] = {p_: span(pr, {"fac3": prfac3}, F, a, b, 12) for p_, (a, b) in (("val", VAL), ("recent", REC))}
        rec["span_fac_prop_on_prop"] = {p_: span(prfac, {"prop": pr}, F, a, b, 12) for p_, (a, b) in (("val", VAL), ("recent", REC))}
        # (b) Fama-MacBeth: does the portfolio propagator survive the factor propagator + own returns?
        r1, r12, _ = own_signals(R)
        rec["fama_macbeth_vs_factor_propagator"] = {
            p_: {"prop+fac_prop": fama_macbeth(R, {"prop": S, "fac_prop": Sfac}, a, b),
                 "prop+fac_prop+own1m+own12m": fama_macbeth(R, {"prop": S, "fac_prop": Sfac, "own1m": r1, "own12m": r12}, a, b)}
            for p_, (a, b) in (("val", VAL), ("recent", REC))}
        nv(2)
        log(f"[T9] {u}: single-factor-input propagators val SR " + ", ".join(
            f"{k} {rec['single_factor_input_propagators'][k]['val']['sr']:.2f}" for k in FAC6)
            + f" | FF3-input {rec['fac3_input_propagator']['val']['sr']:.2f} (recent {rec['fac3_input_propagator']['recent']['sr']:.2f})")
        log(f"[T9] {u}: span prop on single-factor propagators val a_t " + ", ".join(
            f"{k} {rec['span_prop_on_single'][k]['val'].get('alpha_t', np.nan):.2f}" for k in FAC6)
            + f" | on FF3-input {rec['span_prop_on_fac3']['val'].get('alpha_t', np.nan):.2f} | fac_prop on prop: val a_t "
              f"{rec['span_fac_prop_on_prop']['val'].get('alpha_t', np.nan):.2f}")
        fm = rec["fama_macbeth_vs_factor_propagator"]
        log(f"[T9] {u}: FM val prop t {fm['val']['prop+fac_prop']['prop']['t_nw']:.2f} fac_prop t {fm['val']['prop+fac_prop']['fac_prop']['t_nw']:.2f}"
            f" | +own: prop t {fm['val']['prop+fac_prop+own1m+own12m']['prop']['t_nw']:.2f} | recent prop t {fm['recent']['prop+fac_prop']['prop']['t_nw']:.2f}")
        # (c) finer implementation-lag grid (proper shifted one-month holding)
        Rd = U_d[u]
        W = keep[u]["W"]
        months = R.index
        real = pd.Series(months, index=months).shift(-1)
        lag = {}
        for L in (0, 1, 2, 3, 5, 7, 10, 15):
            H = monthly_holding(Rd, months, L)
            x = ls_returns(W, H)
            x.index = pd.DatetimeIndex(real.reindex(x.index).values)
            x = x[x.index.notna()]
            lag[f"L{L}"] = {"val_sr": sr(x.loc[VAL[0]:], 12), "recent_sr": sr(x.loc[REC[0]:], 12),
                            "design_sr": sr(x.loc[DES_M[0]:DES_M[1]], 12)}
            nv(1)
        rec["lag_grid"] = lag
        log(f"[T9] {u}: lag grid val SR " + " ".join(f"{k}:{v['val_sr']:.2f}" for k, v in lag.items())
            + " | recent " + " ".join(f"{k}:{v['recent_sr']:.2f}" for k, v in lag.items()))
        # (d) where inside the holding month is the profit earned?  sub-windows in trading days after month-end
        dates = Rd.index
        per = dates.to_period("M")
        first = pd.Series(np.arange(len(dates)), index=per).groupby(level=0).min()
        C, Cn = cumlog(Rd.values.astype(float))
        mp = months.to_period("M")
        f1 = np.array([first.get(p_ + 1, -10 ** 9) for p_ in mp])
        f2 = np.array([first.get(p_ + 2, 10 ** 9) for p_ in mp])
        sub = {}
        tot_val = None
        for nm, (a_, b_) in {"day1": (0, 1), "day2": (1, 2), "days3-5": (2, 5), "days6-10": (5, 10), "days11-15": (10, 15),
                             "day16-end": (15, None)}.items():
            s_ = f1 + a_
            e_ = f2 if b_ is None else np.minimum(f1 + b_, f2)
            Hs = pd.DataFrame(window_returns(C, Cn, s_.astype(np.int64), np.minimum(e_, 10 ** 9).astype(np.int64)), index=months,
                              columns=Rd.columns)
            x = ls_returns(W, Hs)
            x.index = pd.DatetimeIndex(real.reindex(x.index).values)
            x = x[x.index.notna()]
            sub[nm] = {p_: {"mean_bp_per_month": float(x.loc[a:b].mean() * 1e4), "t_nw": core.nw_tstat(x.loc[a:b])}
                       for p_, (a, b) in (("design", DES_M), ("val", VAL), ("recent", REC))}
            nv(1)
        for p_ in ("design", "val", "recent"):
            tot = sum(v[p_]["mean_bp_per_month"] for v in sub.values())
            for v in sub.values():
                v[p_]["share"] = v[p_]["mean_bp_per_month"] / tot if tot else np.nan
        rec["intra_month_profit"] = sub
        log(f"[T9] {u}: profit by sub-window (val, bp/month [t]): " + " ".join(
            f"{k} {v['val']['mean_bp_per_month']:.1f} [{v['val']['t_nw']:.1f}]" for k, v in sub.items())
            + " | design shares " + " ".join(f"{k} {v['design']['share']:.2f}" for k, v in sub.items()))
        out[u] = rnd(rec)
    return out


# ============================================================================ T8 : C2 size deciles at h = 10 days
H_DEC = 10
PPY_B = 252.0 / H_DEC
PER_B = {"design": ("1926-07-01", "1989-12-31"), "val": VAL, "recent": REC, "post2019": POST}
COST_DEC = {"low": np.array([75, 40, 25, 18, 14, 11, 9, 7, 5, 3.0]),
            "mid": np.array([100, 60, 40, 30, 22, 17, 13, 10, 7, 4.0]),
            "high": np.array([150, 90, 60, 40, 30, 22, 17, 13, 9, 5.0])}


def blocks_np(Dv: np.ndarray, h: int, o: int):
    T = Dv.shape[0]
    K = (T - o) // h
    X = Dv[o:o + K * h].reshape(K, h, -1)
    B = np.prod(1.0 + X, axis=1) - 1.0
    e = o + (np.arange(K) + 1) * h - 1
    return B, e


class Blocks:
    """Block panel for one daily universe / phase; evaluates rank-weight strategies at implementation lag L days."""

    def __init__(self, Dd: pd.DataFrame, h: int, o: int):
        self.Dd, self.h, self.o = Dd, h, o
        B, self.e = blocks_np(Dd.values.astype(float), h, o)
        self.Rb = pd.DataFrame(B, index=Dd.index[self.e], columns=Dd.columns)
        self.C, self.Cn = cumlog(Dd.values.astype(float))
        Fd = FD[FAC7].reindex(Dd.index)
        self.CF, self.CnF = cumlog(Fd.values.astype(float))
        Bm, _ = blocks_np(FD[["MKT"]].reindex(Dd.index).values.astype(float), h, o)
        self.MKTb = pd.DataFrame(Bm, index=self.Rb.index, columns=["MKT"])

    def signal(self, window=252, lam=0.3, part="full", inputs=None):
        return prop_forecast(self.Rb, window, lam, part=part, inputs=inputs)

    def evaluate(self, S: pd.DataFrame, L: int = 1, cost_bp: np.ndarray | None = None):
        T = len(self.Dd)
        W = core.cs_rank_weights(S)
        s = self.e + 1 + L
        en = s + self.h
        H = pd.DataFrame(window_returns(self.C, self.Cn, s, en), index=self.Rb.index, columns=self.Rb.columns)
        pr = ls_returns(W, H)
        ok = pd.Series(en <= T, index=self.Rb.index).reindex(pr.index)
        pr = pr[ok.values]
        real = pd.Series(self.Dd.index[np.minimum(en - 1, T - 1)], index=self.Rb.index)
        HF = pd.DataFrame(window_returns(self.CF, self.CnF, s, en), index=self.Rb.index, columns=FAC7)
        TOa = per_asset_turnover(W, self.Rb)
        to = TOa.sum(axis=1)
        Fw = HF.reindex(pr.index)
        to = to.reindex(pr.index)
        cost = (TOa * (cost_bp * 1e-4)).sum(axis=1).reindex(pr.index) if cost_bp is not None else None
        idx = pd.DatetimeIndex(real.reindex(pr.index).values)
        pr.index, Fw.index, to.index = idx, idx, idx
        if cost is not None:
            cost.index = idx
        return W, pr, Fw, to, cost


def perf_b(pr: pd.Series, Fw: pd.DataFrame, to: pd.Series, periods=PER_B) -> dict:
    out = {}
    for p, (a, b) in periods.items():
        x = pr.loc[a:b]
        if len(x) < 30:
            continue
        al = span(x, {}, Fw, a, b, PPY_B, FAC7)
        tm = float(to.loc[a:b].mean())
        out[p] = {"sr": sr(x, PPY_B), "t": core.nw_tstat(x), "mean_ann": float(x.mean() * PPY_B),
                  "alpha_t": al.get("alpha_t"), "alpha_ann": al.get("alpha_ann"), "to": tm,
                  "be_bps": float(x.mean() / tm * 1e4) if tm > 0 else None,
                  "sr_net10": float((x.mean() - 10e-4 * tm) / x.std() * np.sqrt(PPY_B)), "n": int(len(x))}
    return out


def stage_deciles() -> dict:
    out = {"claim": {"val_sr": 0.95, "val_alpha_t": 5.17, "be": 14.0, "recent_sr": 0.40, "recent_sr_net10": -0.50,
                     "noLo10Dec2_val_sr_h5_h21": [0.33, 0.38]}}
    Dv = daily_universe("size10_vw")
    Dvx = Dv.sub(FD["RF"].reindex(Dv.index), axis=0)          # E5 convention: excess daily returns
    De = daily_universe("size10_ew")
    Dex = De.sub(FD["RF"].reindex(De.index), axis=0)
    B0 = Blocks(Dvx, H_DEC, 0)
    S0 = B0.signal(252, 0.3)
    nv(1)
    # ---- main replication + implementation lags
    out["main_phase0"] = {}
    for L in (0, 1, 2, 3, 5, 10):
        W, pr, Fw, to, _ = B0.evaluate(S0, L)
        out["main_phase0"][f"L{L}"] = rnd(perf_b(pr, Fw, to))
        SERIES[f"dec_L{L}"] = pr
        nv(1)
    m = out["main_phase0"]
    log("[T8] size10 h10 phase0: " + " | ".join(f"L{L}: val {m[f'L{L}']['val']['sr']:.2f} rec {m[f'L{L}']['recent']['sr']:.2f}"
                                               for L in (0, 1, 2, 3, 5, 10))
        + f" | L1 val a_t {m['L1']['val']['alpha_t']:.2f} BE {m['L1']['val']['be_bps']:.1f} net10 {m['L1']['val']['sr_net10']:.2f}"
          f" recent net10 {m['L1']['recent']['sr_net10']:.2f}")
    # E5 equivalence check (E5 cached handles are not available; compare to E5 JSON numbers)
    # ---- block-phase robustness (L = 1)
    ph = []
    for o in range(H_DEC):
        Bo = B0 if o == 0 else Blocks(Dvx, H_DEC, o)
        So = S0 if o == 0 else Bo.signal(252, 0.3)
        W, pr, Fw, to, _ = Bo.evaluate(So, 1)
        d = perf_b(pr, Fw, to)
        ph.append({"offset": o, "val_sr": d["val"]["sr"], "val_alpha_t": d["val"]["alpha_t"], "recent_sr": d["recent"]["sr"],
                   "design_sr": d["design"]["sr"], "val_be": d["val"]["be_bps"]})
        nv(1)
    phdf = pd.DataFrame(ph)
    out["phases_L1"] = {"table": rnd(phdf.to_dict(orient="records")), "val_sr_mean": float(phdf.val_sr.mean()),
                        "val_sr_min": float(phdf.val_sr.min()), "val_sr_max": float(phdf.val_sr.max()),
                        "recent_sr_mean": float(phdf.recent_sr.mean()), "val_alpha_t_mean": float(phdf.val_alpha_t.mean())}
    log(f"[T8] phases L1: val SR mean {phdf.val_sr.mean():.2f} [{phdf.val_sr.min():.2f},{phdf.val_sr.max():.2f}] "
        f"alpha_t mean {phdf.val_alpha_t.mean():.2f}; recent SR mean {phdf.recent_sr.mean():.2f} [{phdf.recent_sr.min():.2f},{phdf.recent_sr.max():.2f}]")
    # ---- parts, exclusions, EW, baselines (phase 0, L = 1)
    W0, pr0, Fw0, to0, _ = B0.evaluate(S0, 1)
    var = {}
    sig = {"diag(lam1000)": B0.signal(252, 1000.0, "diag"), "offdiag(lam1)": B0.signal(252, 1.0, "offdiag"),
           "anti(lam1000)": B0.signal(252, 1000.0, "anti"), "MOM(own last block)": B0.Rb.copy(),
           "mkt_leadlag(lagged MKT->deciles)": B0.signal(252, 0.3, inputs=B0.MKTb)}
    base_series = {}
    for k, S in sig.items():
        W, pr, Fw, to, _ = B0.evaluate(S, 1)
        var[k] = rnd(perf_b(pr, Fw, to))
        base_series[k] = pr
        nv(1)
    for nm, cols in (("drop_Lo10_Dec2", DEC[2:]), ("drop_Lo10", DEC[1:]), ("only_Dec6_Hi10", DEC[5:])):
        Bx = Blocks(Dvx[cols], H_DEC, 0)
        W, pr, Fw, to, _ = Bx.evaluate(Bx.signal(252, 0.3), 1)
        var[nm] = rnd(perf_b(pr, Fw, to))
        SERIES[f"dec_{nm}"] = pr
        nv(1)
        # phase-averaged too
        srs = []
        for o in range(1, H_DEC):
            Bo = Blocks(Dvx[cols], H_DEC, o)
            _, pro, Fwo, too, _ = Bo.evaluate(Bo.signal(252, 0.3), 1)
            srs.append((sr(pro.loc[VAL[0]:], PPY_B), sr(pro.loc[REC[0]:], PPY_B)))
            nv(1)
        srs = [(var[nm]["val"]["sr"], var[nm]["recent"]["sr"])] + srs
        var[nm]["phase_avg_val_sr"] = float(np.mean([a for a, _ in srs]))
        var[nm]["phase_avg_recent_sr"] = float(np.mean([b for _, b in srs]))
    Be = Blocks(Dex, H_DEC, 0)
    W, pr, Fw, to, _ = Be.evaluate(Be.signal(252, 0.3), 1)
    var["EW_deciles"] = rnd(perf_b(pr, Fw, to))
    SERIES["dec_EW"] = pr
    nv(1)
    out["variants_phase0_L1"] = var
    for k, d in var.items():
        log(f"[T8] {k:34s} val SR {d['val']['sr']:5.2f} a_t {d['val']['alpha_t']:5.2f} BE {d['val']['be_bps']:6.1f} | recent SR "
            f"{d['recent']['sr']:5.2f}" + (f" | phase-avg val {d['phase_avg_val_sr']:.2f} rec {d['phase_avg_recent_sr']:.2f}" if 'phase_avg_val_sr' in d else ""))
    # ---- spanning: is the decile propagator more than own autocorrelation + one-factor market lead-lag?
    sp = {}
    combos = {"FF7": [], "FF7+diag": ["diag(lam1000)"], "FF7+mkt_leadlag": ["mkt_leadlag(lagged MKT->deciles)"],
              "FF7+MOM": ["MOM(own last block)"],
              "FF7+diag+mkt_leadlag+MOM": ["diag(lam1000)", "mkt_leadlag(lagged MKT->deciles)", "MOM(own last block)"]}
    for nm, ks in combos.items():
        base = {k.split("(")[0]: base_series[k] for k in ks}
        sp[nm] = {p: span(pr0, base, Fw0, a, b, PPY_B, FAC7) for p, (a, b) in (("val", VAL), ("recent", REC))}
        nv(1)
        log(f"[T8] span {nm:28s} val a_t {sp[nm]['val'].get('alpha_t', np.nan):5.2f} IR {sp[nm]['val'].get('ir', np.nan):5.2f} "
            f"| recent a_t {sp[nm]['recent'].get('alpha_t', np.nan):5.2f} | betas_t {sp[nm]['val'].get('beta_t')}")
    out["spanning_phase0_L1"] = sp
    # ---- bootstrap + concentration + costs (phase 0, L = 1)
    out["bootstrap"] = {p: {f"mb{mb}": stationary_bootstrap_sr(pr0.loc[a:b].values, PPY_B, 5000, mb, seed=11)
                            for mb in (12, 25)} for p, (a, b) in (("val", VAL), ("recent", REC))}
    out["concentration_val"] = rnd(concentration(pr0.loc[VAL[0]:], PPY_B))
    out["concentration_recent"] = rnd(concentration(pr0.loc[REC[0]:], PPY_B))
    out["costs"] = {}
    for sc, c in COST_DEC.items():
        _, prc, _, _, cost = B0.evaluate(S0, 1, cost_bp=c)
        net = prc - cost
        out["costs"][sc] = {p: {"gross_sr": sr(prc.loc[a:b], PPY_B), "net_sr": sr(net.loc[a:b], PPY_B),
                                "cost_ann": float(cost.loc[a:b].mean() * PPY_B), "gross_mean_ann": float(prc.loc[a:b].mean() * PPY_B)}
                            for p, (a, b) in (("val", VAL), ("recent", REC))}
    TOa = per_asset_turnover(W0, B0.Rb).loc["1990":]
    out["turnover_share_by_decile"] = [round(float(TOa.iloc[:, j].mean() / TOa.sum(axis=1).mean()), 3) for j in range(10)]
    out["annual_turnover_gross_multiple"] = float(TOa.sum(axis=1).mean() * PPY_B / 2.0)
    b = out["bootstrap"]
    log(f"[T8] bootstrap val SR {b['val']['mb12']['sr']:.2f} CI95 {np.round(b['val']['mb12']['ci95'], 2)} (mb25 "
        f"{np.round(b['val']['mb25']['ci95'], 2)}) | recent {b['recent']['mb12']['sr']:.2f} CI95 {np.round(b['recent']['mb12']['ci95'], 2)} "
        f"p(SR<=0) {b['recent']['mb12']['p_sr_le_0']:.2f}")
    log(f"[T8] costs net SR val/recent: " + " ".join(f"{sc} {out['costs'][sc]['val']['net_sr']:.2f}/{out['costs'][sc]['recent']['net_sr']:.2f}"
                                                   for sc in COST_DEC) + f" | annual turnover {out['annual_turnover_gross_multiple']:.1f}x gross"
        + f" | TO share by decile {out['turnover_share_by_decile']}")
    cv = out["concentration_val"]
    log(f"[T8] concentration val: top10 share {cv['top10_share_of_total']}, SR excl top10 {cv['sr_excl_top10']}, "
        f"episodes {[(k, v['sr_excluding']) for k, v in cv['episodes'].items()]}, Jan share {cv['january']['share_of_total']}")
    # ---- placebo: iid random signals through the same block pipeline
    rng = np.random.default_rng(99)
    mask = S0.notna()
    rs = []
    for _ in range(100):
        Z = pd.DataFrame(rng.standard_normal(S0.shape), index=S0.index, columns=S0.columns).where(mask)
        _, prz, _, _, _ = B0.evaluate(Z, 1)
        rs.append(sr(prz.loc[VAL[0]:], PPY_B))
    out["placebo_random_signal_val_sr"] = {"mean": float(np.mean(rs)), "sd": float(np.std(rs)), "p95": float(np.percentile(rs, 95)),
                                           "max": float(np.max(rs)), "n": len(rs)}
    log(f"[T8] placebo random signal val SR mean {np.mean(rs):.2f} sd {np.std(rs):.2f} max {np.max(rs):.2f}")
    return out


# ============================================================================ P : monthly placebos
def stage_placebo(U_m: dict, keep: dict) -> dict:
    out = {}
    rng = np.random.default_rng(2026)
    for u in ("sbm25_vw", "sbm100_vw"):
        R, S, W = U_m[u], keep[u]["S"], keep[u]["W"]
        actual = sr(keep[u]["pr"].loc[VAL[0]:], 12)
        mask = S.notna()
        rand = []
        for _ in range(200):
            Z = pd.DataFrame(rng.standard_normal(S.shape), index=S.index, columns=S.columns).where(mask)
            rand.append(sr(core.portfolio_returns(core.cs_rank_weights(Z), R).loc[VAL[0]:], 12))
        Wv = W.reindex(R.index).values
        Rn = R.shift(-1).values
        real = pd.Series(R.index, index=R.index).shift(-1)
        sel = ((real >= pd.Timestamp(VAL[0])) & real.notna()).values & np.isfinite(Wv).any(1) & np.isfinite(Rn).any(1)
        Ws, Rs = np.nan_to_num(Wv[sel]), np.nan_to_num(Rn[sel])
        n = len(Ws)
        circ = []
        for k in rng.integers(12, n - 12, 500):
            x = (Ws * np.roll(Rs, k, axis=0)).sum(1)
            circ.append(x.mean() / x.std() * np.sqrt(12))
        out[u] = {"actual_val_sr": actual,
                  "random_signal": {"mean": float(np.mean(rand)), "sd": float(np.std(rand)), "p95": float(np.percentile(rand, 95)),
                                    "p99": float(np.percentile(rand, 99)), "frac_ge_actual": float(np.mean(np.array(rand) >= actual)), "n": 200},
                  "circular_shift": {"mean": float(np.mean(circ)), "sd": float(np.std(circ)), "p95": float(np.percentile(circ, 95)),
                                     "p99": float(np.percentile(circ, 99)), "frac_ge_actual": float(np.mean(np.array(circ) >= actual)), "n": 500}}
        log(f"[P] {u}: actual {actual:.2f} | random-signal null mean {np.mean(rand):.2f} sd {np.std(rand):.2f} p99 "
            f"{np.percentile(rand, 99):.2f} | circular-shift null mean {np.mean(circ):.2f} p99 {np.percentile(circ, 99):.2f}")
    return out


# ============================================================================ figures
def figures(lags: dict, dec: dict, boot_m: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    ax = axes[0]
    for k in ("sbm25_vw", "sbm25_vw_noME1", "sbm25_vw_noME12", "sbm25_ew", "sbm100_vw", "sbm100_vw_noME12", "sbm100_ew"):
        if k in SERIES:
            x = SERIES[k].loc[VAL[0]:]
            x = x / x.std() * (0.10 / np.sqrt(12))
            ax.plot(x.cumsum().index, x.cumsum().values, lw=1, label=f"{k} (SR {sr(SERIES[k].loc[VAL[0]:], 12):.2f})")
    ax.axvline(pd.Timestamp("2015-01-01"), color="k", ls=":", lw=0.8)
    ax.axvline(pd.Timestamp("2020-01-01"), color="gray", ls="--", lw=0.8)
    ax.set_title("C1: monthly ridge propagator (120m, lam=1), 1990-2026, scaled to 10% vol\n(dotted: 2015; dashed: end of KMP sample)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    ax = axes[1]
    for k in ("dec_L1", "dec_L5", "dec_drop_Lo10_Dec2", "dec_drop_Lo10", "dec_EW"):
        if k in SERIES:
            x = SERIES[k].loc[VAL[0]:]
            x = x / x.std() * (0.10 / np.sqrt(PPY_B))
            ax.plot(x.cumsum().index, x.cumsum().values, lw=1, label=f"{k} (SR {sr(SERIES[k].loc[VAL[0]:], PPY_B):.2f})")
    ax.axvline(pd.Timestamp("2015-01-01"), color="k", ls=":", lw=0.8)
    ax.set_title("C2: 10 size deciles, 10-day blocks, ridge lam 0.3 (gross), 1990-2026, 10% vol")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_V1_cum.png", dpi=110)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    for u, mk in (("sbm25_vw", "o"), ("sbm100_vw", "s"), ("sbm25_vw_noME1", "^")):
        if u in lags:
            Ls = [0, 1, 5, 10]
            ax.plot(Ls, [lags[u][f"L{L}"]["val"]["sr"] for L in Ls], marker=mk, label=f"{u} 1990-2026")
            ax.plot(Ls, [lags[u][f"L{L}"]["recent"]["sr"] for L in Ls], marker=mk, ls="--", label=f"{u} 2015-2026")
    Ls = [0, 1, 2, 3, 5, 10]
    ax.plot(Ls, [dec["main_phase0"][f"L{L}"]["val"]["sr"] for L in Ls], marker="D", color="k", label="size10 h=10 1990-2026")
    ax.plot(Ls, [dec["main_phase0"][f"L{L}"]["recent"]["sr"] for L in Ls], marker="D", color="k", ls="--", label="size10 h=10 2015-2026")
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xlabel("implementation lag (trading days)")
    ax.set_ylabel("gross Sharpe")
    ax.set_title("Sharpe vs implementation lag (full holding window shifted)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    ax = axes[1]
    labs, mids, lo, hi = [], [], [], []
    for k, d in boot_m.items():
        for p in ("val", "recent"):
            labs.append(f"{k}\n{p}")
            mids.append(d[p]["sr"])
            lo.append(d[p]["sr"] - d[p]["ci95"][0])
            hi.append(d[p]["ci95"][1] - d[p]["sr"])
    ax.errorbar(range(len(labs)), mids, yerr=[lo, hi], fmt="o", capsize=4)
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels(labs, fontsize=7, rotation=30)
    ax.set_ylabel("gross Sharpe, stationary-bootstrap 95% CI")
    ax.set_title("Block-bootstrap Sharpe CIs (mean block 6m / 12 blocks)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_V1_lags_boot.png", dpi=110)
    plt.close(fig)


# ============================================================================ main
def main():
    U_d = {u: daily_universe(u) for u in ("sbm25_vw", "sbm100_vw", "sbm25_ew", "sbm100_ew")}
    U_m = {u: monthly_excess(d) for u, d in U_d.items()}
    log("data loaded", {u: d.shape for u, d in U_m.items()})
    OUT["T1_reproduction"] = stage_reproduce(U_m)
    OUT["T0_lookahead"] = stage_lookahead(U_m)
    OUT["T2_grid"] = stage_grid(U_m)
    ctrl, keep = stage_controls(U_m)
    OUT["T3_controls"] = ctrl
    OUT["T4_exclusions_ew"] = stage_exclusions(U_m, keep)
    OUT["T5_lags"] = stage_lags(U_m, U_d, keep)
    boot_m = {}
    OUT["T6_bootstrap_concentration"] = {}
    for u in ("sbm25_vw", "sbm100_vw"):
        pr = keep[u]["pr"]
        OUT["T6_bootstrap_concentration"][u] = {
            "bootstrap": {p: {f"mb{mb}": stationary_bootstrap_sr(pr.loc[a:b].values, 12, 5000, mb, seed=5) for mb in (6, 12)}
                          for p, (a, b) in (("val", VAL), ("recent", REC), ("post2019", POST))},
            "concentration_val": rnd(concentration(pr.loc[VAL[0]:], 12)),
            "concentration_recent": rnd(concentration(pr.loc[REC[0]:], 12))}
        bb = OUT["T6_bootstrap_concentration"][u]["bootstrap"]
        boot_m[u] = {p: bb[p]["mb6"] for p in ("val", "recent")}
        cv = OUT["T6_bootstrap_concentration"][u]["concentration_val"]
        log(f"[T6] {u}: val SR CI95 {np.round(bb['val']['mb6']['ci95'], 2)} (mb12 {np.round(bb['val']['mb12']['ci95'], 2)}) | recent "
            f"{bb['recent']['mb6']['sr']:.2f} CI95 {np.round(bb['recent']['mb6']['ci95'], 2)} p(SR<=0) {bb['recent']['mb6']['p_sr_le_0']:.2f}"
            f" | post2019 p(SR<=0) {bb['post2019']['mb6']['p_sr_le_0']:.2f}")
        log(f"[T6] {u}: top10 share {cv['top10_share_of_total']}, SR excl top10 {cv['sr_excl_top10']}, excl top/bottom10 "
            f"{cv['sr_excl_top10_and_bottom10']}; episodes " + str({k: (v['share_of_total'], v['sr_excluding']) for k, v in cv['episodes'].items()})
            + f"; Jan share {cv['january']['share_of_total']} non-Jan SR {cv['january']['sr_non_january']}; years+ {cv['years']['frac_positive']}"
            + f"; rolling5y {cv.get('rolling5y_sr')}")
    OUT["T7_costs"] = stage_costs(U_m, keep)
    OUT["T9_followups"] = stage_followups(U_m, U_d, keep)
    dec = stage_deciles()
    OUT["T8_deciles_h10"] = dec
    boot_m["size10_h10"] = {p: dec["bootstrap"][p]["mb12"] for p in ("val", "recent")}
    OUT["P_placebo_monthly"] = stage_placebo(U_m, keep)
    figures(OUT["T5_lags"], dec, boot_m)
    OUT["n_variants_tried"] = NVAR["n"]
    OUT["runtime_sec"] = time.time() - T_START
    p = core.save_json(rnd(OUT, 4), NAME)
    log("saved", p, "n_variants_tried =", NVAR["n"])


if __name__ == "__main__":
    main()
