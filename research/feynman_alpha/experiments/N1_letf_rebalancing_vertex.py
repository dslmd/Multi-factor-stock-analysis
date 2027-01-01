"""N1  Leveraged-ETF rebalancing as a forced self-interaction vertex.

A daily-rebalanced L-times fund with AUM A_{t-1} must trade L(L-1) A_{t-1} r_t of underlying exposure near the close
of day t (bull AND bear funds trade in the direction of r_t).  Aggregate forced demand per underlying u:
    D_u(t) = Gamma_u(t) r_u(t),   Gamma_u(t) = sum_i L_i (L_i - 1) A_i(t-1)            [$ per unit return]
Forced-flow intensity  f_u(t) = Gamma_u(t) / ADV20_u(t-1)   (ADV = underlying's own 20-day $ volume).
Diagrammatically this is a self-interaction vertex r_t -> (r_t f_t) -> r_{t+1} whose coupling f is set by fund
mandates and AUM, i.e. it cannot adapt to arbitrage the way an information-driven propagator does.

Tests
 (3) next-day overnight / intraday / close-to-close returns on r_t, r_t*f_t (the vertex), f_t, |r_t|, VIX, r_t*VIX;
     per underlying and panel (Driscoll-Kraay); growth of the reversal with AUM (subperiods, rolling, pre-LETF era).
 (4) fluctuation-dissipation check: response of r_{t+1} to the forced component vs the spontaneous lag-1
     autocorrelation (daily f-terciles within year; hourly 2024-26 decomposition into pre-15:30 move and last
     half hour, IV of the last-half-hour move on the 15:30-known forced flow).
 (5) strategy: at the close of t take -sign(r_t) * min(f/f_design, 3) * vol-scaling in the underlying, exit next close
     (primary) or next open; vs plain one-day reversal; net of costs; placebos; implementation check with 15:30 prices.
Single stocks (TSLA NVDA MSTR COIN + other single-stock-LETF names) are exploratory (LETFs only since 2022).

AUM: ProShares daily NAV/AUM CSVs (exact) + SEC EDGAR N-SAR/N-Q/N-CSR/N-PORT anchors for Direxion and single-stock
issuers (see experiments/N1_fetch_aum.py).  Run that script first.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402

warnings.filterwarnings("ignore")
CACHE = ROOT / "data" / "cache_N1"
FIG = core.RESULTS
NAME = "N1_letf_rebalancing_vertex"
N_VARIANTS = 0

MAIN_U = ["QQQ", "SPY", "IWM", "DIA", "SOXX", "XLF", "XBI", "GDX", "XLE", "TLT"]
EXTRA_U = ["GDXJ", "XLK"]
STOCK_U = ["TSLA", "NVDA", "MSTR", "COIN"]
CTRL_STOCKS = ["AAPL", "AMZN", "MSFT", "GOOGL", "META", "PLTR", "AMD", "NFLX", "AVGO"]
COST_BP = {"QQQ": 1.0, "SPY": 1.0, "IWM": 1.0, "DIA": 1.0, "SOXX": 4.0, "XLF": 1.5, "XBI": 3.0, "GDX": 2.0,
           "XLE": 1.5, "TLT": 1.5, "GDXJ": 3.0, "XLK": 1.5, "TSLA": 1.5, "NVDA": 1.5, "MSTR": 4.0, "COIN": 4.0,
           "AAPL": 1.5, "AMZN": 1.5, "MSFT": 1.5, "GOOGL": 1.5, "META": 1.5, "PLTR": 3.0, "AMD": 2.0, "NFLX": 2.0,
           "AVGO": 2.0}
BORROW = {"QQQ": .003, "SPY": .003, "IWM": .003, "DIA": .003, "SOXX": .01, "XLF": .005, "XBI": .01, "GDX": .005,
          "XLE": .005, "TLT": .005, "GDXJ": .01, "XLK": .005, "TSLA": .003, "NVDA": .003, "MSTR": .02, "COIN": .02}
DESIGN = ("2010-02-11", "2016-12-31")
VALID = ("2017-01-01", "2026-12-31")
RECENT = ("2015-01-01", "2026-12-31")
LAST_DAY = "2026-12-29"  # 2026-12-30 is a partial (intraday) bar


def count(n=1):
    global N_VARIANTS
    N_VARIANTS += n


# ============================================================================ data
def load_data():
    R = core.load("y3_daily_ret")
    ON = core.load("y3_daily_ret_on")
    ID = core.load("y3_daily_ret_id")
    C = core.load("y3_daily_close")
    V = core.load("y3_daily_volume")
    days = R["SPY"].dropna().index
    days = days[days <= LAST_DAY]
    R, ON, ID, C, V = (x.reindex(days) for x in (R, ON, ID, C, V))
    DV = C * V
    vix = core.vix().reindex(days).ffill()
    rf = core.factors("d")["RF"].reindex(days).fillna(0.0)
    aum = pd.read_parquet(CACHE / "letf_aum_daily.parquet").reindex(days)
    meta = pd.read_csv(CACHE / "letf_meta_n1.csv").set_index("ticker")
    return dict(R=R, ON=ON, ID=ID, C=C, DV=DV, vix=vix, rf=rf, aum=aum, meta=meta, days=days)


def clean_aum(a: pd.Series) -> pd.Series:
    a = a.where(a > 0)
    la = np.log(a)
    d = la.diff()
    bad = (d.abs() > np.log(4)) & ((d + d.shift(-1)).abs() < np.log(1.5))
    a = a.where(~bad)
    return a.ffill(limit=5)


def build_gamma(D):
    """Gamma_u(t) = sum_i L_i(t)(L_i(t)-1) A_i(t-1): $ of underlying exposure traded at close t per unit return."""
    aum, meta, days = D["aum"], D["meta"], D["days"]
    G, G_bull, G_bear, A_tot = {}, {}, {}, {}
    for u in meta.underlying.unique():
        g = pd.Series(0.0, index=days)
        gb = pd.Series(0.0, index=days)
        gs = pd.Series(0.0, index=days)
        at = pd.Series(0.0, index=days)
        for t, row in meta[meta.underlying == u].iterrows():
            if t not in aum.columns:
                continue
            a_prev = clean_aum(aum[t]).shift(1).fillna(0.0)
            L = pd.Series(float(row.leverage), index=days)
            if isinstance(row.lev_change_date, str):
                L[days >= row.lev_change_date] = float(row.lev_after)
            k = L * (L - 1) * a_prev
            g += k
            if row.leverage > 0:
                gb += k
            else:
                gs += k
            at += a_prev
        G[u], G_bull[u], G_bear[u], A_tot[u] = g, gb, gs, at
    return pd.DataFrame(G), pd.DataFrame(G_bull), pd.DataFrame(G_bear), pd.DataFrame(A_tot)


# ============================================================================ regression helpers
def ols_hac(y, X, lags=10):
    df = pd.concat([y.rename("y"), X], axis=1).dropna()
    if len(df) < 60:
        return None
    m = sm.OLS(df["y"], sm.add_constant(df[X.columns])).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"b": {k: float(v) for k, v in m.params.items()}, "t": {k: float(v) for k, v in m.tvalues.items()},
            "n": int(m.nobs), "r2": float(m.rsquared)}


def ols_dk(df, ycol, xcols, tcol="date", lags=10):
    """Pooled OLS with Driscoll-Kraay (cross-sectionally robust HAC) standard errors."""
    df = df.dropna(subset=[ycol] + xcols)
    X = df[xcols].values.astype(float)
    y = df[ycol].values.astype(float)
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    S = pd.DataFrame(X * e[:, None]).groupby(df[tcol].values).sum().sort_index().values
    T = S.shape[0]
    Om = S.T @ S
    for lag in range(1, lags + 1):
        w = 1 - lag / (lags + 1)
        Gm = S[lag:].T @ S[:-lag]
        Om += w * (Gm + Gm.T)
    Vb = XtX_inv @ Om @ XtX_inv
    se = np.sqrt(np.clip(np.diag(Vb), 0, None))
    return {"b": dict(zip(xcols, b.astype(float))), "t": dict(zip(xcols, (b / se).astype(float))),
            "n": int(len(y)), "T": int(T)}


def ewma_vol(r: pd.Series, hl=20, min_obs=20):
    v = (r ** 2).ewm(halflife=hl, min_periods=min_obs).mean()
    return np.sqrt(v)


# ============================================================================ (3) vertex regressions
def make_panel(D, G, units, start, end, f_norm="sample", adv_win=20):
    R, ON, ID, DV, vix = D["R"], D["ON"], D["ID"], D["DV"], D["vix"]
    rows = []
    for u in units:
        if u not in G.columns or u not in R.columns:
            continue
        adv = DV[u].rolling(adv_win, min_periods=max(10, adv_win // 2)).mean().shift(1)
        f = (G[u] / adv).replace([np.inf, -np.inf], np.nan)
        r = R[u]
        sig = ewma_vol(r)
        df = pd.DataFrame({"r": r, "f": f, "sig": sig, "vix": vix / 100.0,
                           "on1": ON[u].shift(-1), "id1": ID[u].shift(-1), "cc1": R[u].shift(-1),
                           "cc2": R[u].shift(-2)})
        df = df.loc[start:end]
        df = df[(df.f > 0) & df.r.notna() & df.cc1.notna()]
        if len(df) < 250:
            continue
        if f_norm == "sample":
            df["ft"] = df.f / df.f.mean()
        elif f_norm == "design":
            fd = df.f.loc[DESIGN[0]:DESIGN[1]]
            df["ft"] = df.f / (fd.mean() if len(fd) > 100 else df.f.iloc[:250].mean())
        df["unit"] = u
        rows.append(df)
    P = pd.concat(rows)
    P.index.name = "date"
    P = P.reset_index()
    P["rf"] = P.r * P.ft
    P["absr"] = P.r.abs()
    P["rvix"] = P.r * P.vix / P.groupby("unit").vix.transform("mean")
    return P


def per_unit_regs(P, ys=("cc1", "on1", "id1"), scaled=False):
    out = {}
    for u, df in P.groupby("unit"):
        res = {}
        for y in ys:
            X = df[["r", "rf", "ft", "absr", "vix", "rvix"]].copy()
            yy = df[y].copy()
            if scaled:
                X = X.div(df.sig, axis=0)
                X["ft"] = df.ft
                X["vix"] = df.vix
                yy = yy / df.sig
            o = ols_hac(yy, X)
            if o is None:
                continue
            res[y] = {"b_r": o["b"]["r"], "t_r": o["t"]["r"], "b_vertex": o["b"]["rf"], "t_vertex": o["t"]["rf"],
                      "n": o["n"], "r2": o["r2"]}
            # simple slope (spontaneous lag-1 response) for reference
            s = ols_hac(df[y] / (df.sig if scaled else 1), (df[["r"]].div(df.sig, axis=0) if scaled else df[["r"]]))
            res[y]["b_simple"] = s["b"]["r"]
            res[y]["t_simple"] = s["t"]["r"]
        res["mean_f"] = float(P.loc[P.unit == u, "f"].mean())
        res["f_growth_last_vs_first_year"] = float(df.f.iloc[-250:].mean() / df.f.iloc[:250].mean())
        out[u] = res
    count(len(ys) * 1)
    return out


def panel_regs(P, ys=("cc1", "on1", "id1"), scaled=False):
    """y = a_u + b_u r + c * r*ft + controls_u ; pooled vertex coefficient c, DK s.e."""
    out = {}
    units = sorted(P.unit.unique())
    Q = P.copy()
    if scaled:
        for c in ["r", "rf", "absr", "rvix"]:
            Q[c] = Q[c] / Q.sig
        for y in ys:
            Q[y] = Q[y] / Q.sig
    cols = ["rf"]
    for u in units:
        d = (Q.unit == u).astype(float)
        for c in ["r", "absr", "vix", "rvix", "ft"]:
            Q[f"{c}_{u}"] = Q[c] * d
            cols.append(f"{c}_{u}")
        Q[f"c_{u}"] = d
        cols.append(f"c_{u}")
    for y in ys:
        o = ols_dk(Q, y, cols)
        out[y] = {"b_vertex": o["b"]["rf"], "t_vertex": o["t"]["rf"], "n": o["n"], "T": o["T"]}
        # also the pooled reversal at average forcing (b_r averaged across units + c)
        out[y]["mean_b_r"] = float(np.mean([o["b"][f"r_{u}"] for u in units]))
    count(len(ys))
    return out


# ============================================================================ (3b) growth of the reversal with AUM
def growth_analysis(D, G):
    R, DV = D["R"], D["DV"]
    periods = [("2000-01-01", "2006-06-18"), ("2006-06-19", "2009-12-31"), ("2010-01-01", "2013-12-31"),
               ("2014-01-01", "2016-12-31"), ("2017-01-01", "2019-12-31"), ("2020-01-01", "2022-12-31"),
               ("2023-01-01", "2026-12-31")]
    cells = []
    for u in MAIN_U + EXTRA_U:
        if u not in R.columns:
            continue
        adv = DV[u].rolling(20, min_periods=10).mean().shift(1)
        f = (G[u] / adv).replace([np.inf, -np.inf], np.nan).fillna(0.0) if u in G.columns else adv * 0
        r = R[u]
        sig = ewma_vol(r)
        for a, b in periods:
            df = pd.DataFrame({"y": r.shift(-1) / sig, "x": r / sig, "f": f}).loc[a:b].dropna()
            if len(df) < 200:
                continue
            o = ols_hac(df["y"], df[["x"]])
            g_mean = float(G[u].loc[a:b].mean()) if u in G.columns else 0.0
            cells.append({"unit": u, "period": f"{a[:4]}-{b[:4]}", "start": a, "b": o["b"]["x"], "t": o["t"]["x"],
                          "se": abs(o["b"]["x"] / o["t"]["x"]) if o["t"]["x"] != 0 else np.nan,
                          "mean_f": float(df.f.mean()), "n": o["n"], "mean_gamma": g_mean,
                          "mean_adv": float(DV[u].loc[a:b].mean())})
    C = pd.DataFrame(cells)
    # within-unit: does the vol-scaled lag-1 slope fall (more reversal) as f rises?  WLS with unit FE.
    C["lf"] = np.log1p(C.mean_f)
    Cm = C.copy()
    for c in ["b", "lf"]:
        Cm[c + "_dm"] = Cm[c] - Cm.groupby("unit")[c].transform("mean")
    w = 1 / Cm.se ** 2
    m = sm.WLS(Cm.b_dm, Cm[["lf_dm"]], weights=w).fit(cov_type="cluster", cov_kwds={"groups": Cm.unit.astype("category").cat.codes})
    count(1)
    # rolling 504-day slope for figure
    roll = {}
    for u in ["QQQ", "SPY", "SOXX", "IWM", "XLF", "TLT"]:
        r = R[u]
        sig = ewma_vol(r)
        x = (r / sig)
        y = (r.shift(-1) / sig)
        cov = (x * y).rolling(504, min_periods=400).mean() - x.rolling(504, min_periods=400).mean() * y.rolling(504, min_periods=400).mean()
        var = x.rolling(504, min_periods=400).var()
        adv = DV[u].rolling(20, min_periods=10).mean().shift(1)
        f = (G[u] / adv).fillna(0.0)
        roll[u] = pd.DataFrame({"slope": cov / var, "f": f.rolling(504, min_periods=400).mean()})
    return C, {"within_unit_slope_on_log1p_f": float(m.params["lf_dm"]), "t": float(m.tvalues["lf_dm"]),
               "n_cells": int(len(Cm))}, roll


# ============================================================================ (4) FDT check, daily terciles
def fdt_daily(P):
    out = {}
    Q = P.copy()
    Q["year"] = pd.to_datetime(Q.date).dt.year
    Q["terc_y"] = Q.groupby(["unit", "year"]).f.transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
    Q["terc_all"] = Q.groupby("unit").f.transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
    for key in ["terc_y", "terc_all"]:
        res = {}
        for k in [0, 1, 2]:
            S = Q[Q[key] == k]
            sl = []
            for u, df in S.groupby("unit"):
                o = ols_hac(df.cc1 / df.sig, (df[["r"]].div(df.sig, axis=0)))
                if o:
                    sl.append((u, o["b"]["r"], o["t"]["r"]))
            # pooled with unit intercepts, DK
            S2 = S.copy()
            S2["x"] = S2.r / S2.sig
            S2["yy"] = S2.cc1 / S2.sig
            cols = ["x"]
            for u in S2.unit.unique():
                S2[f"c_{u}"] = (S2.unit == u).astype(float)
                cols.append(f"c_{u}")
            o = ols_dk(S2, "yy", cols)
            res[f"tercile_{k}"] = {"pooled_slope": o["b"]["x"], "t": o["t"]["x"],
                                   "mean_ft": float(S.ft.mean()), "per_unit": {u: round(b, 4) for u, b, _ in sl}}
        # difference high - low, pooled with interaction
        S = Q[Q[key].isin([0, 2])].copy()
        S["x"] = S.r / S.sig
        S["xh"] = S.x * (S[key] == 2)
        S["yy"] = S.cc1 / S.sig
        cols = ["xh"]
        for u in S.unit.unique():
            d = (S.unit == u).astype(float)
            S[f"x_{u}"] = S.x * d
            S[f"c_{u}"] = d
            S[f"h_{u}"] = d * (S[key] == 2)
            cols += [f"x_{u}", f"c_{u}", f"h_{u}"]
        o = ols_dk(S, "yy", cols)
        res["high_minus_low"] = {"b": o["b"]["xh"], "t": o["t"]["xh"]}
        out[key] = res
    count(2)
    return out


# ============================================================================ (4b) hourly: last half hour
def hourly_analysis(D, G, units):
    H = core.load("y3_hourly_close")
    H.index = pd.DatetimeIndex(H.index)
    C = D["C"]
    R, ON, DV = D["R"], D["ON"], D["DV"]
    tt = H.index.time
    p1530 = H[tt == pd.Timestamp("14:30").time()].copy()  # close of the 14:30-15:30 bar = 15:30 price
    has_last = H[tt == pd.Timestamp("15:30").time()].copy()
    p1530.index = p1530.index.tz_localize(None).normalize()
    has_last.index = has_last.index.tz_localize(None).normalize()
    rows = []
    for u in units:
        if u not in p1530.columns:
            continue
        p = p1530[u].dropna()
        p = p[p.index.isin(has_last[u].dropna().index)]
        p = p[p.index <= LAST_DAY]
        c = C[u].reindex(p.index)
        r_lh = c / p - 1
        r_cc = R[u].reindex(p.index)
        r_pre = (1 + r_cc) / (1 + r_lh) - 1
        adv = DV[u].rolling(20, min_periods=10).mean().shift(1).reindex(p.index)
        g = G[u].reindex(p.index) if u in G.columns else 0 * adv
        f = (g / adv)
        sig = ewma_vol(R[u]).reindex(p.index)
        df = pd.DataFrame({"unit": u, "r_pre": r_pre, "r_lh": r_lh, "r_cc": r_cc, "f": f, "sig": sig,
                           "on1": ON[u].shift(-1).reindex(p.index), "cc1": R[u].shift(-1).reindex(p.index)})
        rows.append(df.dropna())
    P = pd.concat(rows)
    P.index.name = "date"
    P = P.reset_index()
    P = P[P.f > 0]
    out = {}
    # (i) impact: r_lh on r_pre (intraday momentum) and f*r_pre (forced flow known at 15:30), unit-specific slopes
    Q = P.copy()
    Q["F"] = Q.f * Q.r_pre
    Q["Fz"] = Q.F / Q.groupby("unit").F.transform("std")
    cols = ["F"]
    for u in Q.unit.unique():
        d = (Q.unit == u).astype(float)
        Q[f"pre_{u}"] = Q.r_pre * d
        Q[f"c_{u}"] = d
        cols += [f"pre_{u}", f"c_{u}"]
    o_imp = ols_dk(Q, "r_lh", cols)
    out["impact_lambda_pooled"] = {"b_F": o_imp["b"]["F"], "t_F": o_imp["t"]["F"], "n": o_imp["n"]}
    per = {}
    for u, df in Q.groupby("unit"):
        o1 = ols_hac(df.r_lh, df[["r_pre"]])
        o2 = ols_hac(df.on1, df[["r_pre", "r_lh"]])
        o3 = ols_hac(df.cc1, df[["r_pre", "r_lh"]])
        o4 = ols_hac(df.cc1, df[["r_cc"]])
        # IV: instrument r_lh with F (= f * r_pre) controlling for r_pre  -> response to the forced last-half-hour move
        Z = sm.add_constant(df[["r_pre", "F"]])
        st1 = sm.OLS(df.r_lh, Z).fit()
        fs_t = float(st1.tvalues["F"])
        df2 = df.assign(r_lh_hat=st1.fittedvalues)
        iv = ols_hac(df2.cc1, df2[["r_pre", "r_lh_hat"]])
        iv_on = ols_hac(df2.on1, df2[["r_pre", "r_lh_hat"]])
        per[u] = {"mom_lh_on_pre": o1["b"]["r_pre"], "t_mom": o1["t"]["r_pre"],
                  "on1_b_pre": o2["b"]["r_pre"], "on1_t_pre": o2["t"]["r_pre"],
                  "on1_b_lh": o2["b"]["r_lh"], "on1_t_lh": o2["t"]["r_lh"],
                  "cc1_b_pre": o3["b"]["r_pre"], "cc1_t_pre": o3["t"]["r_pre"],
                  "cc1_b_lh": o3["b"]["r_lh"], "cc1_t_lh": o3["t"]["r_lh"],
                  "cc1_b_rcc_spont": o4["b"]["r_cc"], "cc1_t_rcc": o4["t"]["r_cc"],
                  "iv_cc1_b_forced": iv["b"]["r_lh_hat"], "iv_cc1_t": iv["t"]["r_lh_hat"],
                  "iv_on1_b_forced": iv_on["b"]["r_lh_hat"], "first_stage_t_F": fs_t,
                  "mean_f": float(df.f.mean()), "n": int(len(df)),
                  "sign_flip_rate_pre_vs_cc": float((np.sign(df.r_pre) != np.sign(df.r_cc)).mean())}
    out["per_unit"] = per
    # pooled reversal of last half hour vs pre-15:30 move (unit FE), DK
    Q2 = P.copy()
    for y in ["on1", "cc1"]:
        cols = ["r_pre", "r_lh"]
        for u in Q2.unit.unique():
            Q2[f"c_{u}"] = (Q2.unit == u).astype(float)
            cols.append(f"c_{u}")
        o = ols_dk(Q2, y, cols)
        out[f"pooled_{y}"] = {"b_pre": o["b"]["r_pre"], "t_pre": o["t"]["r_pre"], "b_lh": o["b"]["r_lh"],
                              "t_lh": o["t"]["r_lh"], "n": o["n"]}
    count(6)
    return out, P


# ============================================================================ (5) strategy
def strategy(D, G, units, sizing="f_design", exit_="close", f_override=None, start="2010-02-11", end=LAST_DAY,
             signal=None, cost_mult=1.0, vol_target=0.01, cap=3.0):
    """Weights formed at close t (MOC). sizing: 'plain' | 'f_design' | 'f_trailing' | 'linear_f' | 'linear_plain'."""
    R, ON, DV, rf = D["R"], D["ON"], D["DV"], D["rf"]
    W, PNL_G, COST = {}, {}, {}
    for u in units:
        if u not in R.columns or u not in G.columns:
            continue
        r = R[u]
        adv = DV[u].rolling(20, min_periods=10).mean().shift(1)
        f = (G[u] / adv).replace([np.inf, -np.inf], np.nan)
        if f_override is not None:
            f = f_override[u]
        sig = ewma_vol(r)
        live = (f > 0) & r.notna() & sig.notna()
        fd = f.loc[DESIGN[0]:DESIGN[1]]
        fd = fd[fd > 0]
        fbar_design = fd.mean() if len(fd) > 100 else f[f > 0].iloc[:250].mean()
        f_trail = f.where(f > 0).rolling(250, min_periods=120).mean().shift(1)
        sgn = -np.sign(r if signal is None else signal[u])
        z = (r if signal is None else signal[u]) / sig
        if sizing == "plain":
            w = sgn
        elif sizing == "f_design":
            w = sgn * np.minimum(f / fbar_design, cap)
        elif sizing == "f_trailing":
            w = sgn * np.minimum(f / f_trail, cap)
        elif sizing == "linear_plain":
            w = -z.clip(-3, 3)
        elif sizing == "linear_f":
            w = -z.clip(-3, 3) * np.minimum(f / fbar_design, cap)
        else:
            raise ValueError(sizing)
        w = (w * vol_target / sig).where(live).fillna(0.0)
        if exit_ == "close":
            ret_next = (R[u] - rf).shift(-1)
            gross = w * ret_next
            to = (w - w.shift(1).fillna(0.0) * (1 + R[u])).abs()  # drift-adjusted change at the close
            cst = to * COST_BP[u] * 1e-4 * cost_mult
            borrow = (-w).clip(lower=0) * BORROW.get(u, 0.01) / 252
            # cost is paid at formation (close t) -> charged to the return realised on t+1
            net = gross - cst - borrow
        elif exit_ == "open":
            ret_next = ON[u].shift(-1)
            gross = w * ret_next
            cst = 2 * w.abs() * COST_BP[u] * 1e-4 * cost_mult
            borrow = (-w).clip(lower=0) * BORROW.get(u, 0.01) / 252
            net = gross - cst - borrow
            to = 2 * w.abs()
        elif exit_ == "close_lag1":  # 1-day implementation lag: signal t, trade close t+1, earn t+2
            w = w.shift(1).fillna(0.0)
            ret_next = (R[u] - rf).shift(-1)
            gross = w * ret_next
            to = (w - w.shift(1).fillna(0.0) * (1 + R[u])).abs()
            cst = to * COST_BP[u] * 1e-4 * cost_mult
            borrow = (-w).clip(lower=0) * BORROW.get(u, 0.01) / 252
            net = gross - cst - borrow
        W[u] = w
        PNL_G[u] = gross
        COST[u] = (gross - net, to)
    Wd = pd.DataFrame(W)
    n_live = (Wd != 0).sum(axis=1).replace(0, np.nan)
    gross = pd.DataFrame(PNL_G).sum(axis=1) / n_live
    net = pd.DataFrame({u: PNL_G[u] - COST[u][0] for u in PNL_G}).sum(axis=1) / n_live
    to = pd.DataFrame({u: COST[u][1] for u in COST}).sum(axis=1) / n_live
    gross_abs = Wd.abs().sum(axis=1) / n_live
    # label by realisation date (t+1)
    idx = pd.Series(D["days"], index=D["days"]).shift(-1)
    out = pd.DataFrame({"gross": gross, "net": net, "turnover": to, "gross_exposure": gross_abs})
    out = out.loc[start:end]
    out = out[n_live.loc[start:end].notna()]
    out.index = pd.DatetimeIndex(idx.reindex(out.index).values)
    out = out[out.index.notna()]
    if exit_ == "close_lag1":
        pass
    count(1)
    return out.dropna(subset=["gross"]), Wd


def summarize(S, label=""):
    res = {}
    for nm, (a, b) in {"full": ("2010-01-01", "2026-12-31"), "design": DESIGN, "validation": VALID,
                       "recent_2015_2026": RECENT, "2018_2026": ("2018-01-01", "2026-12-31"),
                       "2023_2026": ("2023-01-01", "2026-12-31")}.items():
        x = S.loc[a:b]
        if len(x) < 100:
            continue
        g, n = x.gross, x.net
        ff = core.factor_alpha(g, "d")
        ffn = core.factor_alpha(n, "d")
        cum = (1 + n).cumprod()
        dom = x.groupby(x.index.to_period("M")).cumcount()
        first3 = g[dom.values < 3].sum() / g.sum() if g.sum() != 0 else np.nan
        res[nm] = {"n": int(len(x)), "sharpe_gross": float(g.mean() / g.std() * np.sqrt(252)),
                   "sharpe_net": float(n.mean() / n.std() * np.sqrt(252)), "t_gross": core.nw_tstat(g),
                   "t_net": core.nw_tstat(n), "mean_gross_ann": float(g.mean() * 252), "vol_ann": float(g.std() * np.sqrt(252)),
                   "alpha_ann_gross": ff.get("alpha_ann"), "alpha_t_gross": ff.get("alpha_t"),
                   "alpha_ann_net": ffn.get("alpha_ann"), "alpha_t_net": ffn.get("alpha_t"),
                   "betas": ff.get("betas"), "turnover": float(x.turnover.mean()),
                   "gross_exposure": float(x.gross_exposure.mean()),
                   "breakeven_bps": float(g.mean() / x.turnover.mean() * 1e4) if x.turnover.mean() > 0 else np.nan,
                   "max_dd_net": float((cum / cum.cummax() - 1).min()),
                   "share_profit_first3_days_of_month": float(first3)}
    return res


def incremental(S_new, S_base, a, b):
    x = pd.concat([S_new.gross.rename("y"), S_base.gross.rename("base")], axis=1).loc[a:b].dropna()
    F = core.factors("d")
    df = x.join(F, how="inner").dropna(subset=["y", "base", "MKT"])
    cols = ["base", "MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]
    df = df.dropna(subset=cols)
    m = sm.OLS(df.y, sm.add_constant(df[cols])).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
    return {"alpha_ann": float(m.params["const"] * 252), "alpha_t": float(m.tvalues["const"]),
            "beta_base": float(m.params["base"]), "t_base": float(m.tvalues["base"]), "n": int(m.nobs)}


def boot_sharpe(x, nboot=2000, block=10, seed=0):
    x = np.asarray(pd.Series(x).dropna())
    n = len(x)
    if n < 50:
        return [np.nan, np.nan]
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    srs = []
    for _ in range(nboot):
        st = rng.integers(0, n - block, nb)
        s = np.concatenate([x[i:i + block] for i in st])[:n]
        srs.append(s.mean() / s.std() * np.sqrt(252))
    return [float(np.percentile(srs, 2.5)), float(np.percentile(srs, 97.5))]


# ============================================================================ post-hoc robustness (motivated by results)
def robustness_posthoc(D, G, res, S_plain_close):
    """Run AFTER seeing that the within-year-permuted-f placebo was more significant than the real f.
    All variants here are post hoc and are counted in n_variants_tried."""
    R, DV = D["R"], D["DV"]
    out = {}
    adv20 = {u: DV[u].rolling(20, min_periods=10).mean().shift(1) for u in MAIN_U}
    f20 = {u: (G[u] / adv20[u]).where(G[u] > 0) for u in MAIN_U}
    # (a) distribution of the vertex t-stat under 20 within-year permutations of f
    tt = []
    for seed in range(20):
        rng = np.random.default_rng(1000 + seed)
        Gq = G.copy()
        for u in MAIN_U:
            fp = f20[u].groupby(f20[u].index.year).transform(
                lambda x: pd.Series(rng.permutation(x.values), index=x.index))
            Gq[u] = fp * adv20[u]
        P = make_panel(D, Gq, MAIN_U, "2010-02-11", LAST_DAY)
        o = panel_regs(P, ys=("cc1",))
        tt.append(o["cc1"]["t_vertex"])
    out["within_year_perm_t_cc1"] = {"mean": float(np.mean(tt)), "sd": float(np.std(tt)), "min": float(np.min(tt)),
                                     "max": float(np.max(tt)), "real_f_t": res["panel"]["full"]["cc1"]["t_vertex"]}
    # (b) slow components of f: annual mean (same year, not implementable) and previous calendar year's mean (implementable)
    def gamma_from_f(fdict):
        Gx = G.copy()
        for u in MAIN_U:
            Gx[u] = (fdict[u] * adv20[u]).where(G[u] > 0)
        return Gx
    f_year = {u: f20[u].groupby(f20[u].index.year).transform("mean") for u in MAIN_U}
    f_prev = {}
    for u in MAIN_U:
        ym = f20[u].groupby(f20[u].index.year).mean()
        f_prev[u] = pd.Series(f20[u].index.year - 1, index=f20[u].index).map(ym).where(G[u] > 0)
    f_fast = {u: f20[u] / f_year[u] * f20[u].mean() for u in MAIN_U}  # within-year variation only
    for nm, fd in {"f_annual_mean": f_year, "f_prev_year_mean": f_prev, "f_within_year_only": f_fast}.items():
        Gx = gamma_from_f(fd)
        o = {}
        for per, (a, b) in {"full": ("2010-02-11", LAST_DAY), "design": DESIGN, "validation": (VALID[0], LAST_DAY)}.items():
            P = make_panel(D, Gx, MAIN_U, a, b)
            o[per] = panel_regs(P, ys=("cc1", "on1"))
        out[nm] = o
    # (c) ADV250 normaliser by period; price-deflated Gamma (market-cap proxy)
    o = {}
    for per, (a, b) in {"design": DESIGN, "validation": (VALID[0], LAST_DAY)}.items():
        P = make_panel(D, G, MAIN_U, a, b, adv_win=250)
        o[per] = panel_regs(P, ys=("cc1", "on1"))
    out["adv250_by_period"] = o
    Gm = G.copy()
    C = D["C"]
    for u in MAIN_U:
        # f_mc = Gamma / price  (index market cap ~ price x slowly varying shares); rescaled to adv20 units
        Gm[u] = (G[u] / C[u].shift(1)) * adv20[u] / (G[u] / C[u].shift(1)).where(G[u] > 0).mean() * f20[u].mean()
    o = {}
    for per, (a, b) in {"full": ("2010-02-11", LAST_DAY), "validation": (VALID[0], LAST_DAY)}.items():
        P = make_panel(D, Gm, MAIN_U, a, b)
        o[per] = panel_regs(P, ys=("cc1", "on1"))
    out["gamma_over_price_mcap_proxy"] = o
    # (d) strategy sized by the slow, implementable component (previous-year mean f)
    fov = {u: f_prev[u] for u in MAIN_U}
    s_slow, _ = strategy(D, G, MAIN_U, sizing="f_design", exit_="close", f_override=fov)
    out["strategy_prev_year_f"] = summarize(s_slow)
    out["strategy_prev_year_f_incremental_vs_plain"] = {
        nm: incremental(s_slow, S_plain_close, a, b) for nm, (a, b) in
        {"design": DESIGN, "validation": VALID, "recent_2015_2026": RECENT}.items()}
    # (e) growth test restricted to the LETF era (2010+ cells) and unweighted
    Cc = pd.DataFrame(res["growth_cells"])
    for nm, sub in {"letf_era_2010plus": Cc[Cc.start >= "2010-01-01"], "all_cells_unweighted": Cc}.items():
        sub = sub.copy()
        sub["lf"] = np.log1p(sub.mean_f)
        for c in ["b", "lf"]:
            sub[c + "_dm"] = sub[c] - sub.groupby("unit")[c].transform("mean")
        w = 1 / sub.se ** 2 if nm != "all_cells_unweighted" else np.ones(len(sub))
        m = sm.WLS(sub.b_dm, sub[["lf_dm"]], weights=w).fit(
            cov_type="cluster", cov_kwds={"groups": sub.unit.astype("category").cat.codes})
        # permutation test: shuffle the period->f mapping within each unit (keeps cross-unit common period shocks)
        rng = np.random.default_rng(7)
        wv = np.asarray(w, dtype=float)
        real = float(m.params["lf_dm"])
        perm = []
        for _ in range(2000):
            lf_p = sub.groupby("unit").lf.transform(lambda x: pd.Series(rng.permutation(x.values), index=x.index))
            lf_p = lf_p - lf_p.groupby(sub.unit).transform("mean")
            perm.append(float(np.sum(wv * lf_p * sub.b_dm) / np.sum(wv * lf_p ** 2)))
        perm = np.array(perm)
        out[f"growth_{nm}"] = {"slope": real, "t_cluster_unit": float(m.tvalues["lf_dm"]), "n": int(len(sub)),
                               "perm_p_one_sided": float(np.mean(perm <= real)),
                               "perm_p_two_sided": float(np.mean(np.abs(perm) >= abs(real)))}
    # (e2) detrended (unit-specific linear trend over periods) and numerator/denominator decomposition
    def fe_reg(sub, xs, trend=False):
        sub = sub.copy()
        sub["pidx"] = sub.groupby("unit").cumcount().astype(float)
        X = sub[xs].copy()
        if trend:
            for u in sub.unit.unique():
                X["tr_" + u] = (sub.unit == u) * sub.pidx
        Y = sub.b - sub.groupby("unit").b.transform("mean")
        Xd = X.sub(X.groupby(sub.unit).transform("mean"))
        m = sm.WLS(Y, Xd, weights=1 / sub.se ** 2).fit(
            cov_type="cluster", cov_kwds={"groups": sub.unit.astype("category").cat.codes})
        return {k: [float(m.params[k]), float(m.tvalues[k])] for k in xs}
    Cc["lf"] = np.log1p(Cc.mean_f)
    Cc["lg"] = np.log1p(Cc.mean_gamma / 1e9)
    Cc["ladv"] = np.log(Cc.mean_adv)
    L = Cc[Cc.start >= "2010-01-01"]
    out["growth_letf_era_detrended"] = fe_reg(L, ["lf"], trend=True)
    out["growth_letf_era_gamma_vs_adv"] = fe_reg(L, ["lg", "ladv"])
    out["growth_letf_era_gamma_vs_adv_detrended"] = fe_reg(L, ["lg", "ladv"], trend=True)
    out["growth_all_cells_detrended"] = fe_reg(Cc, ["lf"], trend=True)
    out["growth_all_cells_gamma_vs_adv"] = fe_reg(Cc, ["lg", "ladv"])
    # (f) cross-section of the hourly last-half-hour reversal vs LETF intensity
    hp = res["fdt_hourly"]["per_unit"]
    xs = pd.DataFrame({u: {"b_lh": v["cc1_b_lh"], "b_lh_on": v["on1_b_lh"], "f": v["mean_f"]} for u, v in hp.items()}).T
    out["hourly_xs_spearman_blh_vs_f"] = {
        "all": float(xs.b_lh.corr(xs.f, method="spearman")),
        "etfs": float(xs.loc[[u for u in MAIN_U if u in xs.index]].b_lh.corr(xs.f, method="spearman")),
        "stocks": float(xs.loc[[u for u in STOCK_U + CTRL_STOCKS if u in xs.index]].b_lh.corr(xs.f, method="spearman")),
        "mean_b_lh_etfs": float(xs.loc[[u for u in MAIN_U if u in xs.index]].b_lh.mean()),
        "mean_b_lh_ctrl_stocks_tiny_letf": float(xs.loc[[u for u in CTRL_STOCKS if u in xs.index]].b_lh.mean())}
    # (g) do investor flows offset the rebalancing demand?  ProShares funds only (exact daily AUM).
    #     exposure flow EF(t) = sum_i L_i [A_i(t) - A_i(t-1)(1 + L_i r_u(t))]; regress EF(t) and EF(t+1) on D(t)=Gamma r(t)
    aum, meta = D["aum"], D["meta"]
    fl = {}
    for u in ["QQQ", "SPY", "DIA", "IWM"]:
        ef = pd.Series(0.0, index=D["days"])
        gam = pd.Series(0.0, index=D["days"])
        for t, row in meta[(meta.underlying == u) & (meta.source == "ps")].iterrows():
            if t not in aum.columns:
                continue
            a = clean_aum(aum[t])
            L = float(row.leverage)
            flow = (a - a.shift(1) * (1 + L * R[u])).fillna(0.0)
            ef += L * flow
            gam += (L * (L - 1) * a.shift(1)).fillna(0.0)
        Dt = gam * R[u]
        df = pd.DataFrame({"ef0": ef, "ef1": ef.shift(-1), "D": Dt}).loc["2010-02-11":LAST_DAY]
        df = df[gam.loc[df.index] > 0].dropna()
        o0 = ols_hac(df.ef0, df[["D"]])
        o1 = ols_hac(df.ef1, df[["D"]])
        fl[u] = {"same_day_flow_on_D": o0["b"]["D"], "t0": o0["t"]["D"], "next_day_flow_on_D": o1["b"]["D"],
                 "t1": o1["t"]["D"], "n": o1["n"]}
    out["flow_offset_proshares"] = fl
    count(1)
    return out


# ============================================================================ main
def main():
    D = load_data()
    G, Gb, Gs, Atot = build_gamma(D)
    R, DV = D["R"], D["DV"]
    res = {"description": __doc__.split("\n")[0], "aum_source": {}}
    meta = D["meta"]
    res["aum_source"] = {u: {t: meta.loc[t, "source"] for t in meta.index[meta.underlying == u]}
                         for u in MAIN_U + EXTRA_U + STOCK_U}
    res["aum_source_legend"] = {"ps": "ProShares daily AUM CSV (exact)",
                                "dx": "Direxion: SEC N-SAR/N-Q/N-CSR (2009-19) + N-PORT (2019-26) anchors, log-linear shares interpolation",
                                "np": "single-stock LETF: SEC N-PORT monthly anchors + current AUM"}

    # --- descriptive: Gamma, f by year
    desc = {}
    for u in MAIN_U + EXTRA_U + STOCK_U:
        if u not in G.columns:
            continue
        adv = DV[u].rolling(20, min_periods=10).mean().shift(1)
        f = (G[u] / adv)
        yr = pd.DataFrame({"letf_aum_bn": Atot[u] / 1e9, "gamma_bn": G[u] / 1e9, "f": f,
                           "bear_share_gamma": Gs[u] / G[u].replace(0, np.nan)}).groupby(D["days"].year).mean()
        desc[u] = {int(y): {k: round(float(v), 4) for k, v in row.items()} for y, row in yr.iterrows() if y >= 2010}
    res["descriptive_by_year"] = desc

    # --- (3) vertex regressions
    P_full = make_panel(D, G, MAIN_U, "2010-02-11", LAST_DAY)
    P_des = make_panel(D, G, MAIN_U, *DESIGN)
    P_val = make_panel(D, G, MAIN_U, VALID[0], LAST_DAY)
    P_rec = make_panel(D, G, MAIN_U, RECENT[0], LAST_DAY)
    res["per_unit_full"] = per_unit_regs(P_full)
    res["per_unit_full_volscaled"] = per_unit_regs(P_full, scaled=True)
    res["per_unit_validation"] = per_unit_regs(P_val)
    res["panel"] = {"full": panel_regs(P_full), "design": panel_regs(P_des), "validation": panel_regs(P_val),
                    "recent_2015_2026": panel_regs(P_rec),
                    "full_volscaled": panel_regs(P_full, scaled=True),
                    "validation_volscaled": panel_regs(P_val, scaled=True)}
    # ADV250 normaliser robustness
    P_full250 = make_panel(D, G, MAIN_U, "2010-02-11", LAST_DAY, adv_win=250)
    res["panel"]["full_adv250"] = panel_regs(P_full250)
    # extra underlyings
    P_ext = make_panel(D, G, EXTRA_U, "2010-02-11", LAST_DAY)
    res["per_unit_extra"] = per_unit_regs(P_ext)
    # placebos for the vertex: (a) f assigned from another underlying (cyclic), (b) f permuted within year
    rng = np.random.default_rng(42)
    Gp = G.copy()
    perm = MAIN_U[1:] + MAIN_U[:1]
    adv_all = {u: DV[u].rolling(20, min_periods=10).mean().shift(1) for u in MAIN_U}
    f_all = {u: (G[u] / adv_all[u]) for u in MAIN_U}
    for u, v in zip(MAIN_U, perm):
        # Gamma placebo such that Gamma/ADV_u equals f_v (scaled to u's mean f)
        fv = f_all[v] / f_all[v][f_all[v] > 0].mean() * f_all[u][f_all[u] > 0].mean()
        Gp[u] = (fv * adv_all[u]).where(G[u] > 0)
    P_pl1 = make_panel(D, Gp, MAIN_U, "2010-02-11", LAST_DAY)
    Gq = G.copy()
    for u in MAIN_U:
        f = f_all[u].where(G[u] > 0)
        fpermd = f.groupby(f.index.year).transform(lambda s: pd.Series(rng.permutation(s.values), index=s.index))
        Gq[u] = fpermd * adv_all[u]
    P_pl2 = make_panel(D, Gq, MAIN_U, "2010-02-11", LAST_DAY)
    res["placebo_vertex"] = {"cross_assigned_f": panel_regs(P_pl1, ys=("cc1", "on1")),
                             "within_year_permuted_f": panel_regs(P_pl2, ys=("cc1", "on1"))}

    # --- (3b) growth of the reversal with AUM
    C, grow, roll = growth_analysis(D, G)
    res["growth_cells"] = C.round(4).to_dict("records")
    res["growth_test"] = grow

    # --- (4) FDT
    res["fdt_daily"] = fdt_daily(P_full)
    hourly_units = MAIN_U + STOCK_U + CTRL_STOCKS
    hres, HP = hourly_analysis(D, G, hourly_units)
    res["fdt_hourly"] = hres
    # FDT summary: ratio of forced response (IV) to spontaneous slope, ETFs pooled
    fs = [abs(hres["per_unit"][u]["first_stage_t_F"]) for u in hres["per_unit"]]
    res["fdt_summary"] = {
        "hourly_pooled_next_close_resp_to_pre1530_move": [hres["pooled_cc1"]["b_pre"], hres["pooled_cc1"]["t_pre"]],
        "hourly_pooled_next_close_resp_to_last_half_hour": [hres["pooled_cc1"]["b_lh"], hres["pooled_cc1"]["t_lh"]],
        "hourly_pooled_overnight_resp_to_pre1530_move": [hres["pooled_on1"]["b_pre"], hres["pooled_on1"]["t_pre"]],
        "hourly_pooled_overnight_resp_to_last_half_hour": [hres["pooled_on1"]["b_lh"], hres["pooled_on1"]["t_lh"]],
        "impact_of_15:30_known_forced_flow_on_last_half_hour": [hres["impact_lambda_pooled"]["b_F"],
                                                               hres["impact_lambda_pooled"]["t_F"]],
        "iv_identified": bool(np.median(fs) > 3), "median_abs_first_stage_t": float(np.median(fs)),
        "note": ("IV of next-day return on the last-half-hour move instrumented by f*r_pre is NOT identified "
                 "(weak first stage); the FDT comparison therefore uses the OLS decomposition: closing-window "
                 "moves relax (reverse) overnight while pre-15:30 'spontaneous' moves do not, but the relaxation "
                 "is equally strong in stocks with negligible LETF footprint (see robustness_posthoc).")}

    # --- (5) strategies on the 10 underlyings
    strat = {}
    S = {}
    for sizing in ["f_design", "plain", "f_trailing", "linear_f", "linear_plain"]:
        for ex in ["close", "open"]:
            s, W = strategy(D, G, MAIN_U, sizing=sizing, exit_=ex)
            S[(sizing, ex)] = s
            strat[f"{sizing}|{ex}"] = summarize(s)
    s_lag, _ = strategy(D, G, MAIN_U, sizing="f_design", exit_="close_lag1")
    strat["f_design|close_lag1"] = summarize(s_lag)
    s_lagp, _ = strategy(D, G, MAIN_U, sizing="plain", exit_="close_lag1")
    strat["plain|close_lag1"] = summarize(s_lagp)
    res["strategy"] = strat
    # incremental alpha of f-scaled over plain reversal
    inc = {}
    for ex in ["close", "open"]:
        for nm, (a, b) in {"design": DESIGN, "validation": VALID, "recent_2015_2026": RECENT}.items():
            inc[f"f_design_vs_plain|{ex}|{nm}"] = incremental(S[("f_design", ex)], S[("plain", ex)], a, b)
            inc[f"linear_f_vs_linear_plain|{ex}|{nm}"] = incremental(S[("linear_f", ex)], S[("linear_plain", ex)], a, b)
    res["incremental_alpha"] = inc
    # strategy placebo: f cross-assigned and within-year permuted
    fov1 = {u: (Gp[u] / adv_all[u]) for u in MAIN_U}
    fov2 = {u: (Gq[u] / adv_all[u]) for u in MAIN_U}
    s_p1, _ = strategy(D, G, MAIN_U, sizing="f_design", exit_="close", f_override=fov1)
    s_p2, _ = strategy(D, G, MAIN_U, sizing="f_design", exit_="close", f_override=fov2)
    res["strategy_placebo"] = {"cross_assigned_f": summarize(s_p1), "within_year_permuted_f": summarize(s_p2),
                               "incremental_cross_assigned_vs_plain_validation": incremental(s_p1, S[("plain", "close")], *VALID)}
    # per-underlying strategy stats (validation)
    per_u = {}
    for u in MAIN_U:
        su, _ = strategy(D, G, [u], sizing="f_design", exit_="close")
        sp, _ = strategy(D, G, [u], sizing="plain", exit_="close")
        ssu, ssp = summarize(su), summarize(sp)
        per_u[u] = {"f_design": {k: ssu[k] for k in ["design", "validation"] if k in ssu},
                    "plain": {k: ssp[k] for k in ["design", "validation"] if k in ssp}}
    res["strategy_per_underlying"] = per_u
    # implementation check with 15:30 prices (2024-02 .. 2026-12)
    impl = {}
    sig_pre = {}
    for u in MAIN_U:
        x = HP[HP.unit == u].set_index("date").r_pre.reindex(D["days"])
        sig_pre[u] = x
    s_cc_h, _ = strategy(D, G, MAIN_U, sizing="f_design", exit_="close", start="2024-02-02")
    sig_cc = {u: R[u].where(sig_pre[u].notna()) for u in MAIN_U}
    s_cc_h2, _ = strategy(D, G, MAIN_U, sizing="f_design", exit_="close", start="2024-02-02", signal=sig_cc)
    s_pre_h, _ = strategy(D, G, MAIN_U, sizing="f_design", exit_="close", start="2024-02-02", signal=sig_pre)
    for nm, s in {"signal_close_to_close": s_cc_h2, "signal_to_1530": s_pre_h}.items():
        x = s.loc["2024-02-02":]
        impl[nm] = {"sharpe_gross": float(x.gross.mean() / x.gross.std() * np.sqrt(252)),
                    "sharpe_net": float(x.net.mean() / x.net.std() * np.sqrt(252)), "n": int(len(x)),
                    "boot95_gross": boot_sharpe(x.gross)}
    res["implementation_1530_check"] = impl

    # --- single stocks (exploratory)
    P_st = make_panel(D, G, STOCK_U + CTRL_STOCKS, "2022-08-01", LAST_DAY)
    res["stocks_per_unit_2022"] = per_unit_regs(P_st, ys=("cc1", "on1"))
    res["stocks_panel_2022"] = panel_regs(P_st, ys=("cc1", "on1"))
    res["stocks_panel_2022_volscaled"] = panel_regs(P_st, ys=("cc1", "on1"), scaled=True)
    # natural experiment: f = 0 before LETF launch.  Panel 2015-2026 with f filled with 0 before launch.
    rows = []
    for u in STOCK_U + CTRL_STOCKS:
        if u not in G.columns:
            continue
        adv = DV[u].rolling(20, min_periods=10).mean().shift(1)
        f = (G[u] / adv).fillna(0.0)
        r = R[u]
        sig = ewma_vol(r)
        df = pd.DataFrame({"r": r, "f": f, "sig": sig, "cc1": r.shift(-1), "on1": D["ON"][u].shift(-1),
                           "vix": D["vix"] / 100}).loc["2015-01-01":LAST_DAY].dropna()
        df["unit"] = u
        rows.append(df)
    Pn = pd.concat(rows)
    Pn.index.name = "date"
    Pn = Pn.reset_index()
    Pn["ft"] = Pn.f / Pn.loc[Pn.f > 0, "f"].mean()
    Pn["rf"] = Pn.r * Pn.ft
    Pn["absr"] = Pn.r.abs()
    Pn["rvix"] = Pn.r * Pn.vix / Pn.vix.mean()
    res["stocks_natural_experiment_2015_2026"] = {
        "raw": panel_regs(Pn, ys=("cc1", "on1")), "volscaled": panel_regs(Pn, ys=("cc1", "on1"), scaled=True),
        "mean_f_when_live": {u: float(Pn.loc[(Pn.unit == u) & (Pn.f > 0), "f"].mean()) for u in Pn.unit.unique()}}
    st_strat = {}
    for u in STOCK_U:
        for sizing in ["f_trailing", "plain"]:
            s, _ = strategy(D, G, [u], sizing=sizing, exit_="close", start="2022-08-01")
            x = s
            st_strat[f"{u}|{sizing}"] = {"sharpe_gross": float(x.gross.mean() / x.gross.std() * np.sqrt(252)),
                                         "sharpe_net": float(x.net.mean() / x.net.std() * np.sqrt(252)),
                                         "boot95_gross": boot_sharpe(x.gross), "n": int(len(x)),
                                         "t_gross": core.nw_tstat(x.gross),
                                         "breakeven_bps": float(x.gross.mean() / x.turnover.mean() * 1e4)}
    sp, _ = strategy(D, G, STOCK_U, sizing="f_trailing", exit_="close", start="2022-08-01")
    st_strat["pooled4|f_trailing"] = summarize(sp)
    res["stocks_strategy_exploratory"] = st_strat

    res["robustness_posthoc"] = robustness_posthoc(D, G, res, S[("plain", "close")])
    anc = pd.read_csv(CACHE / "letf_aum_anchors.csv")
    res["aum_anchor_counts_by_source"] = anc.source.value_counts().to_dict()
    res["verdict_summary"] = {
        "daily_vertex_preregistered": "null: pooled r*f coefficient t=%.2f full, %.2f validation (wrong sign)" % (
            res["panel"]["full"]["cc1"]["t_vertex"], res["panel"]["validation"]["cc1"]["t_vertex"]),
        "primary_strategy": "dead: f-scaled MOC reversal validation net SR %.2f, incremental alpha t vs plain %.2f" % (
            res["strategy"]["f_design|close"]["validation"]["sharpe_net"],
            res["incremental_alpha"]["f_design_vs_plain|close|validation"]["alpha_t"]),
        "plain_reversal_baseline": "not tradable: validation gross SR %.2f, net %.2f, break-even %.1f bp" % (
            res["strategy"]["plain|close"]["validation"]["sharpe_gross"],
            res["strategy"]["plain|close"]["validation"]["sharpe_net"],
            res["strategy"]["plain|close"]["validation"]["breakeven_bps"]),
        "slow_dose_response": "weak: between-period LETF footprint vs reversal significant in cells, fails in validation",
        "closing_window_relaxation": "descriptive, not LETF-specific (known end-of-day / closing-auction reversal)"}
    res["n_variants_tried"] = N_VARIANTS
    core.save_json(res, NAME)

    # --- figures
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    for u in ["QQQ", "SPY", "IWM", "SOXX", "XLF", "TLT", "XBI", "GDX"]:
        adv = DV[u].rolling(20, min_periods=10).mean().shift(1)
        f = (G[u] / adv).where(G[u] > 0)
        ax[0, 0].semilogy(f.rolling(60).mean(), label=u, lw=1)
    ax[0, 0].set_title("forced-flow intensity f = Gamma/ADV20 (60d mean)")
    ax[0, 0].legend(fontsize=7, ncol=2)
    for u in ["QQQ", "SPY", "SOXX", "IWM"]:
        ax[0, 1].plot(roll[u].slope, label=u, lw=1)
    ax[0, 1].axhline(0, color="k", lw=0.5)
    ax[0, 1].set_title("rolling 504d vol-scaled lag-1 slope r(t+1) on r(t)")
    ax[0, 1].legend(fontsize=7)
    for key, lab in [(("f_design", "close"), "f-scaled reversal (net)"), (("plain", "close"), "plain reversal (net)"),
                     (("f_design", "open"), "f-scaled, exit open (net)")]:
        s = S[key]
        ax[1, 0].plot((1 + s.net).cumprod(), label=lab, lw=1)
    ax[1, 0].axvline(pd.Timestamp(VALID[0]), color="k", ls="--", lw=0.7)
    ax[1, 0].set_yscale("log")
    ax[1, 0].set_title("strategy, 10 underlyings, net of costs")
    ax[1, 0].legend(fontsize=7)
    hp = res["fdt_hourly"]["per_unit"]
    us = [u for u in hourly_units if u in hp]
    xx = np.arange(len(us))
    ax[1, 1].bar(xx - 0.2, [hp[u]["cc1_b_pre"] for u in us], 0.4, label="r(t+1) on pre-15:30 move")
    ax[1, 1].bar(xx + 0.2, [hp[u]["cc1_b_lh"] for u in us], 0.4, label="r(t+1) on last half hour")
    ax[1, 1].set_xticks(xx)
    ax[1, 1].set_xticklabels(us, rotation=90, fontsize=7)
    ax[1, 1].axhline(0, color="k", lw=0.5)
    ax[1, 1].set_title("hourly 2024-26: next-day response")
    ax[1, 1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_N1_letf_vertex.png", dpi=120)
    print("saved", NAME, "variants", N_VARIANTS)
    return res


if __name__ == "__main__":
    main()
