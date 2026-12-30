"""N11 letf_launch_perturbation: single-stock leveraged-ETF launches as a controlled perturbation.

Physics
-------
A daily-rebalanced L-times fund on stock S must trade L(L-1) * AUM * r_t of S near the close, in the direction of the
day's move, for bull (L>1) AND bear (L<0) funds.  Launching such funds adds a positive-feedback term to the closing price:

    log C_t = p_t + eta_t,   eta_t = kappa * g_t * r_t,    g_t = sum_k L_k (L_k - 1) AUM_k / DV_S

If the push eta is transient (reverts by the next open), one vertex generates four correlated first-order corrections:
    (a) slope of r_on(t+1) on r_cc(t)           d ~ -kappa g
    (b) lag-1 autocorrelation of r_cc            d ~ -kappa g
    (c) log Var(close-to-close)/Var(open-to-open) d ~ +2 kappa g      (the open is not pushed)
    (d) VR(5) - 1                                d ~ -1.6 kappa g     (MA(1) noise)
and intraday (hourly data, 2024-02..):
    (e) slope of r(15:30->close) on r(prev close->15:30)  d ~ +kappa g   (the push itself)
We do not observe AUM history (issuer sites give only today's shares outstanding), so g is proxied by dollar volume:
    I_dv  = sum_k DV_k / DV_S                (the task's definition)
    I_gam = sum_k L_k (L_k - 1) DV_k / DV_S  (physics weighting; = g * turnover)
Smoothed: trailing 20-day mean through t-1 (state variable known before the close of t).

Design: 38 liquid stocks; 13 'treated' (TSLA NVDA AAPL AMZN MSFT GOOGL META COIN MSTR PLTR AMD NFLX AVGO), 10 'controls'
(BRK-B LLY UNH WMT COST ORCL JPM XOM TXN QCOM), 15 'others' (many got their own small LETFs in 2024-26: MU, SMCI, HOOD ...).
Primary test (pre-specified): pooled daily regression, date fixed effects, stock-specific slopes, half-year common slopes,
    z_on(i,t+1) = a_i + d_t + b_i z_cc(i,t) + g_h(t) z_cc(i,t) + m_i z_spy(t) + c * I_dv(i,t-1) * z_cc(i,t) + f I_dv + e
z = return / trailing 60-day vol (through t-1), clipped at +-5.  Physics expects c < 0.  SEs clustered by date (and stock).
Placebos: (1) pseudo-launch: intensity profile shifted 3 years earlier, pre-launch data only; (2) label permutation of the
intensity series across stocks.  Trading: MOC entry against the forced flow, exit next open; and the 15:30 -> close
front-run (both with the clean 15:30 hourly signal, 2024-02..2026-12, exploratory).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CLEAN = ROOT / "data" / "clean"
CACHE = ROOT / "data" / "cache_N11"
CACHE.mkdir(exist_ok=True)
RES = ROOT / "results"
NAME = "N11_letf_launch_perturbation"
T0 = time.time()

TREATED = ["TSLA", "NVDA", "AAPL", "AMZN", "MSFT", "GOOGL", "META", "COIN", "MSTR", "PLTR", "AMD", "NFLX", "AVGO"]
HIGH = ["MSTR", "TSLA", "COIN", "NVDA"]          # the four names with material intensity (pre-specified from launch AUMs)
CONTROLS = ["BRK-B", "LLY", "UNH", "WMT", "COST", "ORCL", "JPM", "XOM", "TXN", "QCOM"]
OTHERS = ["ADBE", "CRM", "INTC", "MU", "BA", "SMCI", "HOOD", "CRWD", "SHOP", "UBER", "TSM", "ARM", "MARA", "RIOT", "CLSK"]
ALL = TREATED + CONTROLS + OTHERS
START, END = "2016-01-01", "2026-12-29"           # 2026-12-30 is a partial (intraday) bar -> dropped
COST_BP = {s: 1.5 for s in ALL}                    # one-way, mega caps
for s in ["COIN", "MSTR", "PLTR", "HOOD", "SMCI", "MARA", "RIOT", "CLSK", "ARM", "CRWD", "SHOP", "UBER"]:
    COST_BP[s] = 3.5
EXCLUDE_EXTRA = {"COSG", "MARU", "CRMX", "CRWG"}   # not LETFs on our stocks (regression R2 < 0.9 / wrong underlying)
ZCLIP = 5.0
SECTOR = {**{k: "crypto" for k in ["COIN", "MSTR", "MARA", "RIOT", "CLSK", "HOOD"]},
          **{k: "semis" for k in ["NVDA", "AMD", "AVGO", "MU", "TSM", "INTC", "ARM", "QCOM", "TXN", "SMCI"]},
          **{k: "tech" for k in ["AAPL", "MSFT", "GOOGL", "META", "AMZN", "NFLX", "ORCL", "ADBE", "CRM", "PLTR", "CRWD",
                                 "SHOP", "UBER", "TSLA"]},
          **{k: "other" for k in ["BRK-B", "LLY", "UNH", "WMT", "COST", "JPM", "XOM", "BA"]}}
NVAR = {}                                           # variant counter


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def count(tag, n=1):
    NVAR[tag] = NVAR.get(tag, 0) + n


# ============================================================================ 1. LETF map + daily panel
def letf_map() -> pd.DataFrame:
    meta = pd.read_csv(CLEAN / "y3_meta.csv", index_col=0)
    m1 = meta[(meta.category == "letf_stock") & ~meta.index.str.endswith(".L")][["underlying", "leverage"]].copy()
    m1["source"] = "y3"
    ex = pd.read_csv(CACHE / "extra_letf_map.csv")
    ex = ex[(ex.r2 > 0.9) & ~ex.ticker.isin(EXCLUDE_EXTRA)].copy()
    lev = np.where(ex.beta.abs() < 1.3, np.round(ex.beta, 1), np.round(ex.beta * 2) / 2)
    m2 = pd.DataFrame({"underlying": ex.underlying.values, "leverage": lev, "source": "yahoo_extra"}, index=ex.ticker.values)
    m = pd.concat([m1, m2])
    m = m[m.underlying.isin(ALL)]
    m["LL1"] = m.leverage * (m.leverage - 1)
    return m


def build_daily():
    p = CACHE / "daily_panel.pkl"
    if p.exists():
        return pd.read_pickle(p)
    C = core.load("y3_daily_close")
    V = core.load("y3_daily_volume")
    O = core.load("y3_daily_open")
    A = core.load("y3_daily_adjclose")
    rcc = core.load("y3_daily_ret")
    ron = core.load("y3_daily_ret_on")
    rid = core.load("y3_daily_ret_id")
    ex = pd.read_pickle(CACHE / "extra_letf_raw.pkl")
    exC, exV = ex["Close"], ex["Volume"]
    idx = C.loc[START:END].index
    idx = idx[C.loc[idx, "SPY"].notna()]          # NYSE trading days
    M = letf_map()

    def dv_of(t):
        if t in C.columns:
            return (C[t] * V[t]).reindex(idx)
        return (exC[t] * exV[t]).reindex(idx)

    adj_open = (O * (A / C)).reindex(idx)
    out = {}
    for s in ALL:
        dv_s = (C[s] * V[s]).reindex(idx)
        ks = M.index[M.underlying == s]
        dvk = pd.DataFrame({k: dv_of(k) for k in ks}, index=idx) if len(ks) else pd.DataFrame(index=idx)
        dvk = dvk.fillna(0.0)
        I_dv_raw = (dvk.sum(axis=1) / dv_s).clip(upper=1.0)
        I_gam_raw = ((dvk * M.loc[ks, "LL1"].values).sum(axis=1) / dv_s).clip(upper=3.0) if len(ks) else I_dv_raw * 0
        launch = None
        if len(ks):
            first = [dvk[k][dvk[k] > 0].index.min() for k in ks if (dvk[k] > 0).any()]
            launch = min(first) if first else None
        df = pd.DataFrame({
            "r_cc": rcc[s].reindex(idx), "r_on": ron[s].reindex(idx), "r_id": rid[s].reindex(idx),
            "r_oo": adj_open[s] / adj_open[s].shift(1) - 1,
            "dv": dv_s, "I_dv_raw": I_dv_raw.fillna(0.0), "I_gam_raw": I_gam_raw.fillna(0.0),
            "close": C[s].reindex(idx), "open": O[s].reindex(idx), "adjf": (A[s] / C[s]).reindex(idx),
        })
        for c in ["r_cc", "r_on", "r_id", "r_oo"]:
            df[c] = df[c].where(df[c].abs() < 0.6)
        df["sig"] = df["r_cc"].rolling(60, min_periods=40).std().shift(1)
        df["I_dv"] = df["I_dv_raw"].rolling(20, min_periods=1).mean().shift(1).fillna(0.0)
        df["I_gam"] = df["I_gam_raw"].rolling(20, min_periods=1).mean().shift(1).fillna(0.0)
        df["launch"] = launch
        out[s] = df
    mk = pd.DataFrame({"spy": rcc["SPY"].reindex(idx), "qqq": rcc["QQQ"].reindex(idx),
                       "spy_on": ron["SPY"].reindex(idx)})
    mk["spy_sig"] = mk.spy.rolling(60, min_periods=40).std().shift(1)
    res = {"stocks": out, "mkt": mk, "map": M}
    pd.to_pickle(res, p)
    return res


def long_panel(D) -> pd.DataFrame:
    rows = []
    mk = D["mkt"]
    for s, df in D["stocks"].items():
        x = pd.DataFrame(index=df.index)
        sig = df.sig
        x["stock"] = s
        x["x"] = (df.r_cc / sig).clip(-ZCLIP, ZCLIP)
        x["x_id"] = (df.r_id / sig).clip(-ZCLIP, ZCLIP)
        x["y_on"] = (df.r_on.shift(-1) / sig).clip(-ZCLIP, ZCLIP)
        x["y_cc"] = (df.r_cc.shift(-1) / sig).clip(-ZCLIP, ZCLIP)
        x["y_id"] = (df.r_id.shift(-1) / sig).clip(-ZCLIP, ZCLIP)
        x["m"] = (mk.spy / mk.spy_sig).clip(-ZCLIP, ZCLIP)
        x["I_dv"], x["I_gam"] = df.I_dv, df.I_gam
        x["treated"] = int(s in TREATED)
        x["high"] = int(s in HIGH)
        x["group"] = "treated" if s in TREATED else ("control" if s in CONTROLS else "other")
        L = df.launch.iloc[0]
        x["post"] = (x.index >= L).astype(int) if L is not None and pd.notna(L) else 0
        x["r_on1"] = df.r_on.shift(-1)
        x["r_cc_raw"] = df.r_cc
        rows.append(x)
    P = pd.concat(rows)
    P.index.name = "date"
    P = P.reset_index()
    P["half"] = P.date.dt.year.astype(str) + "H" + np.where(P.date.dt.month <= 6, "1", "2")
    return P


# ============================================================================ 2. regression engine
def ols_cluster(y: np.ndarray, X: np.ndarray, groups: dict):
    XtX = X.T @ X
    XtXi = np.linalg.pinv(XtX)
    b = XtXi @ (X.T @ y)
    e = y - X @ b
    n, k = X.shape
    se = {}
    for name, g in groups.items():
        codes, uniq = pd.factorize(g)
        G = len(uniq)
        S = pd.DataFrame(X * e[:, None]).groupby(codes).sum().values
        Vc = XtXi @ (S.T @ S) @ XtXi * (G / (G - 1)) * ((n - 1) / (n - k))
        se[name] = np.sqrt(np.clip(np.diag(Vc), 0, None))
    return b, se, e


def design(P: pd.DataFrame, yname: str, xname: str, treat_cols: list[str], date_fe=True, extra_levels=()):
    """Columns: stock dummies, stock*x, stock*m, half*x (drop first), treat_cols (already built), extra level cols.
    Date FE by within-date demeaning (FWL, exact)."""
    df = P.dropna(subset=[yname, xname, "m"] + treat_cols).copy()
    stocks = sorted(df.stock.unique())
    halves = sorted(df.half.unique())
    cols = {}
    S = pd.get_dummies(df.stock).astype(float)[stocks]
    for s in stocks:
        cols[f"a_{s}"] = S[s].values
        cols[f"b_{s}"] = S[s].values * df[xname].values
        cols[f"m_{s}"] = S[s].values * df["m"].values
    H = pd.get_dummies(df.half).astype(float)[halves]
    for h in halves[1:]:
        cols[f"h_{h}"] = H[h].values * df[xname].values
    for c in treat_cols + list(extra_levels):
        cols[c] = df[c].values.astype(float)
    X = pd.DataFrame(cols, index=df.index)
    y = df[yname].astype(float)
    if date_fe:
        if date_fe == "sector_date":
            g = df.date.astype(str).values + "|" + df.stock.map(SECTOR).values
        else:
            g = df.date.values
        X = X - X.groupby(g).transform("mean")
        y = y - y.groupby(g).transform("mean")
    # drop all-zero columns (e.g. stock dummies under date FE are not all zero; keep)
    keep = X.abs().sum() > 1e-12
    X = X.loc[:, keep]
    return df, y.values, X


def run_reg(P, yname, xname, key_specs: dict, date_fe=True, label=""):
    """key_specs: name -> (column builder lambda df -> array). Builds the interaction columns, runs OLS, returns key coefs."""
    Q = P.copy()
    tcols, lvl = [], []
    for k, f in key_specs.items():
        Q[k] = f(Q)
        tcols.append(k)
    df, y, X = design(Q, yname, xname, tcols, date_fe=date_fe)
    b, se, e = ols_cluster(y, X.values, {"date": df.date.values, "stock": df.stock.values})
    names = list(X.columns)
    out = {"n": int(len(y)), "n_stocks": int(df.stock.nunique()), "n_dates": int(df.date.nunique()), "label": label}
    for k in tcols:
        if k not in names:
            out[k] = {"coef": np.nan, "se_date": np.nan, "t_date": np.nan, "se_stock": np.nan, "t_stock": np.nan}
            continue
        j = names.index(k)
        out[k] = {"coef": float(b[j]), "se_date": float(se["date"][j]), "t_date": float(b[j] / se["date"][j]),
                  "se_stock": float(se["stock"][j]), "t_stock": float(b[j] / se["stock"][j])}
    # average baseline slope (mean of b_i over stocks)
    bj = [names.index(c) for c in names if c.startswith("b_")]
    out["mean_stock_slope"] = float(np.mean(b[bj]))
    return out


# ============================================================================ 3. stock-quarter outcomes
def quarter_outcomes(D) -> pd.DataFrame:
    rows = []
    for s, df in D["stocks"].items():
        d = df.copy()
        d["lcc"] = np.log1p(d.r_cc)
        d["loo"] = np.log1p(d.r_oo)
        d["ron1"] = d.r_on.shift(-1)
        d["rcc1"] = d.r_cc.shift(-1)
        d["l5"] = d.lcc.rolling(5).sum()
        for q, g in d.groupby(d.index.to_period("Q")):
            g = g.dropna(subset=["lcc", "loo"])
            if len(g) < 40:
                continue
            v1 = g.lcc.var()
            vr5 = g.l5.dropna().var() / (5 * v1) if g.l5.notna().sum() > 30 else np.nan
            gg = g.dropna(subset=["ron1"])
            rows.append({"stock": s, "q": str(q), "n": len(g),
                         "lvr_cc_oo": np.log(v1 / g.loo.var()),
                         "ac1": g.lcc.autocorr(1),
                         "vr5": vr5,
                         "slope_on": np.cov(gg.ron1, gg.r_cc)[0, 1] / gg.r_cc.var() if len(gg) > 30 else np.nan,
                         "I_dv": g.I_dv_raw.mean(), "I_gam": g.I_gam_raw.mean(),
                         "treated": int(s in TREATED), "high": int(s in HIGH),
                         "post": int(pd.notna(g.launch.iloc[0]) and g.index[-1] >= g.launch.iloc[0])})
    return pd.DataFrame(rows)


def twfe(Q: pd.DataFrame, yname: str, xcols: list[str]):
    d = Q.dropna(subset=[yname] + xcols).copy()
    # two-way demeaning (iterate to convergence for unbalanced panel)
    Z = d[[yname] + xcols].astype(float).copy()
    for _ in range(50):
        Z0 = Z.copy()
        Z = Z - Z.groupby(d.stock.values).transform("mean")
        Z = Z - Z.groupby(d.q.values).transform("mean")
        if (Z - Z0).abs().max().max() < 1e-10:
            break
    y = Z[yname].values
    X = Z[xcols].values
    b, se, e = ols_cluster(y, X, {"stock": d.stock.values, "quarter": d.q.values})
    n_fe = d.stock.nunique() + d.q.nunique() - 1
    corr = np.sqrt((len(y) - len(xcols)) / max(len(y) - len(xcols) - n_fe, 1))
    out = {"n": int(len(y))}
    for j, c in enumerate(xcols):
        out[c] = {"coef": float(b[j]), "t_stock": float(b[j] / (se["stock"][j] * corr)),
                  "t_quarter": float(b[j] / (se["quarter"][j] * corr)), "se_stock": float(se["stock"][j] * corr)}
    return out


# ============================================================================ 4. hourly snapshot
def build_hourly(D):
    p = CACHE / "hourly_snap.pkl"
    if p.exists():
        return pd.read_pickle(p)
    fields = ["open", "close", "volume"]
    H = {f: core.load(f"y3_hourly_{f}") for f in fields}
    raw = pd.read_pickle(CACHE / "hourly_controls_raw.pkl")
    for f in fields:
        x = raw[f.capitalize()]
        x.index = pd.DatetimeIndex(x.index).tz_convert("America/New_York")
        H[f] = pd.concat([H[f], x[[c for c in x.columns if c not in H[f].columns]]], axis=1, sort=True)
    times = ["09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"]
    rows = []
    for s in ALL:
        if s not in H["close"].columns:
            continue
        df = D["stocks"][s]
        c = H["close"][s].dropna()
        o = H["open"][s].reindex(c.index)
        v = H["volume"][s].reindex(c.index)
        tt = c.index.strftime("%H:%M")
        dd = c.index.tz_localize(None).normalize()
        frame = pd.DataFrame({"c": c.values, "o": o.values, "v": v.values, "t": tt, "d": dd})
        frame = frame[frame.t.isin(times)]
        Cw = frame.pivot_table(index="d", columns="t", values="c", aggfunc="last").reindex(columns=times)
        Ow = frame.pivot_table(index="d", columns="t", values="o", aggfunc="first").reindex(columns=times)
        Vw = frame.pivot_table(index="d", columns="t", values="v", aggfunc="sum").reindex(columns=times)
        idx = Cw.index.intersection(df.index)
        Cw, Ow, Vw = Cw.loc[idx], Ow.loc[idx], Vw.loc[idx]
        dfi = df.reindex(idx)
        prevA = df["close"].mul(df["adjf"]).shift(1).reindex(idx)     # adjusted previous official close
        P1530 = Cw["14:30"]
        x = pd.DataFrame(index=idx)
        x["stock"] = s
        x["r_pre"] = P1530 * dfi.adjf / prevA - 1                   # prev official close -> 15:30
        x["r_o1530"] = P1530 / dfi.open - 1                          # official open -> 15:30
        x["r_last"] = dfi.close / P1530 - 1                          # 15:30 -> official close (incl. auction)
        x["r_cont"] = Cw["15:30"] / P1530 - 1                        # 15:30 -> last trade before close
        x["r_auc"] = dfi.close / Cw["15:30"] - 1                     # last trade -> official close
        x["r_entry"] = dfi.close / Ow["15:30"] - 1                   # strict: enter at first trade after 15:30
        x["r_on1"] = df.r_on.shift(-1).reindex(idx)
        x["r_id1"] = df.r_id.shift(-1).reindex(idx)
        x["r_cc"] = dfi.r_cc
        # realised variance by bar (first bar from official open; last 'bar' 15:30 -> official close)
        bars = pd.concat([Cw["09:30"] / dfi.open - 1] + [Cw[times[i]] / Cw[times[i - 1]] - 1 for i in range(1, 6)]
                         + [x.r_last], axis=1)
        rv = (bars ** 2).sum(axis=1, min_count=7)
        x["rv"] = rv
        x["share_last_var"] = x.r_last ** 2 / rv
        x["vol_share_last"] = Vw["15:30"] / Vw.sum(axis=1, min_count=7)
        x["sig"] = dfi.sig
        x["I_dv"], x["I_gam"] = dfi.I_dv, dfi.I_gam
        x["dv"] = dfi.dv
        rows.append(x)
    Hs = pd.concat(rows)
    Hs.index.name = "date"
    Hs = Hs.reset_index()
    for c in ["r_pre", "r_o1530", "r_last", "r_cont", "r_auc", "r_entry"]:
        Hs[c] = Hs[c].where(Hs[c].abs() < 0.5)
    pd.to_pickle(Hs, p)
    return Hs


def hourly_reg(Hs, yname, xname, Iname="I_dv", date_fe=True, extra_x=()):
    """Pooled regression y = a_i + d_t + b_i x + c I*x + f I + e (z-scaled by trailing daily vol)."""
    d = Hs.dropna(subset=[yname, xname, "sig", Iname]).copy()
    d["yz"] = (d[yname] / d.sig).clip(-ZCLIP, ZCLIP)
    d["xz"] = (d[xname] / d.sig).clip(-ZCLIP, ZCLIP)
    stocks = sorted(d.stock.unique())
    S = pd.get_dummies(d.stock).astype(float)[stocks]
    cols = {}
    for s in stocks:
        cols[f"a_{s}"] = S[s].values
        cols[f"b_{s}"] = S[s].values * d.xz.values
    cols["IX"] = d[Iname].values * d.xz.values
    cols["I"] = d[Iname].values
    for e in extra_x:
        ez = (d[e] / d.sig).clip(-ZCLIP, ZCLIP)
        cols[f"ex_{e}"] = ez.values
        cols[f"exI_{e}"] = d[Iname].values * ez.values
    X = pd.DataFrame(cols, index=d.index)
    y = d.yz
    if date_fe:
        X = X - X.groupby(d.date.values).transform("mean")
        y = y - y.groupby(d.date.values).transform("mean")
    b, se, e = ols_cluster(y.values, X.values, {"date": d.date.values, "stock": d.stock.values})
    names = list(X.columns)
    j = names.index("IX")
    bj = [names.index(c) for c in names if c.startswith("b_")]
    return {"coef_IX": float(b[j]), "t_date": float(b[j] / se["date"][j]), "t_stock": float(b[j] / se["stock"][j]),
            "se_date": float(se["date"][j]), "mean_slope": float(np.mean(b[bj])), "n": int(len(y)),
            "slopes": {s: float(b[names.index(f"b_{s}")]) for s in stocks}}



def fwl_null(P, D, yname, mode="label", n=200, seed=11):
    Q = P.copy()
    Q["IX"] = Q.I_dv * Q.x
    Q["Ilev"] = Q.I_dv
    df, y, X = design(Q, yname, "x", ["IX", "Ilev"])
    Xn = X.drop(columns=["IX", "Ilev"]).values
    XtXi = np.linalg.pinv(Xn.T @ Xn)
    resid = lambda v: v - Xn @ (XtXi @ (Xn.T @ v))  # noqa: E731
    y_r = resid(y)
    c_obs = float(np.linalg.lstsq(np.column_stack([resid(X["IX"].values), resid(X["Ilev"].values)]), y_r, rcond=None)[0][0])
    cal = D["stocks"][ALL[0]].index
    pos = cal.get_indexer(df.date.values)
    Imat = {s: D["stocks"][s].I_dv.reindex(cal).fillna(0.0).values for s in ALL}
    sel = {s: np.where(df.stock.values == s)[0] for s in ALL}
    xv = df.x.values
    dates = df.date.values
    rng = np.random.default_rng(seed)
    T = len(cal)
    cs = []
    for _ in range(n):
        Ip = np.zeros(len(df))
        if mode == "label":
            perm = dict(zip(ALL, rng.permutation(ALL)))
        for s in ALL:
            src = Imat[perm[s]] if mode == "label" else np.roll(Imat[s], int(rng.integers(252, T - 252)))
            Ip[sel[s]] = src[pos[sel[s]]]
        v = Ip * xv
        v = v - pd.Series(v).groupby(dates).transform("mean").values
        lv = Ip - pd.Series(Ip).groupby(dates).transform("mean").values
        cs.append(np.linalg.lstsq(np.column_stack([resid(v), resid(lv)]), y_r, rcond=None)[0][0])
    cs = np.array(cs)
    return {"c_obs": c_obs, "null_mean": float(cs.mean()), "null_sd": float(cs.std()), "z": float((c_obs - cs.mean()) / cs.std()),
            "p_two_sided": float((np.abs(cs - cs.mean()) >= abs(c_obs - cs.mean())).mean()),
            "p_one_sided_negative": float((cs <= c_obs).mean()), "n": n}

# ============================================================================ 5. strategy evaluation
def eval_strategy(W: pd.DataFrame, R: pd.DataFrame, label: str, roundtrip=True, realize_next=False) -> dict:
    """W: weights formed at row t for a trade whose return R sits on the same row t.  realize_next=True relabels the
    P&L to the next trading day (close t -> open t+1 trades), so factor regressions use the realisation date."""
    W = W.reindex_like(R).fillna(0.0)
    gross = (W * R.fillna(0.0)).sum(axis=1)
    active = W.abs().sum(axis=1) > 0
    gross = gross[active]
    cost_w = pd.Series(COST_BP).reindex(W.columns).values / 1e4
    traded = W.abs().sum(axis=1)[active] * (2 if roundtrip else 1)
    cost = (W.abs() * cost_w).sum(axis=1)[active] * (2 if roundtrip else 1)
    if realize_next:
        nxt = pd.Series(R.index[1:].append(pd.DatetimeIndex([R.index[-1] + pd.Timedelta(days=1)])), index=R.index)
        gross.index = pd.DatetimeIndex(nxt.reindex(gross.index).values)
        traded.index = gross.index
        cost.index = gross.index
    net = gross - cost
    out = {"label": label}
    if len(gross) < 30:
        out["n"] = int(len(gross))
        return out
    pg = core.perf(gross, "d")
    out.update({"n": pg["n"], "start": pg["start"], "end": pg["end"], "sharpe_gross": pg["sharpe"], "t_gross": pg["t_nw"],
                "mean_ann_gross": pg["mean_ann"], "vol_ann": pg["vol_ann"], "max_dd_gross": pg["max_dd"],
                "alpha_ann": pg["ff"].get("alpha_ann"), "alpha_t": pg["ff"].get("alpha_t"),
                "turnover_per_day": float(traded.mean()),
                "breakeven_bps": float(gross.mean() / traded.mean() * 1e4) if traded.mean() > 0 else np.nan,
                "avg_cost_bps_oneway": float((cost / traded).mean() * 1e4)})
    pn = core.perf(net, "d", alpha=False)
    out.update({"sharpe_net": pn["sharpe"], "t_net": pn["t_nw"], "max_dd_net": pn["max_dd"], "mean_ann_net": pn["mean_ann"]})
    return out


# ============================================================================ main
def main():
    res = {"experiment": NAME, "design": __doc__.split("Design:")[1].strip()[:1500]}
    D = build_daily()
    M = D["map"]
    log("daily panel built", len(D["stocks"]))
    res["letf_map"] = {k: {"underlying": r.underlying, "leverage": float(r.leverage), "source": r.source}
                       for k, r in M.iterrows()}
    launch = {s: (str(D["stocks"][s].launch.iloc[0].date()) if pd.notna(D["stocks"][s].launch.iloc[0]) else None)
              for s in ALL}
    res["first_launch"] = launch
    # ---------------------------------------------------------------- descriptives: intensity by year
    desc = {}
    for s in ALL:
        df = D["stocks"][s]
        yr = df.groupby(df.index.year)[["I_dv_raw", "I_gam_raw"]].mean()
        desc[s] = {int(y): [round(float(a), 4), round(float(b), 4)] for y, (a, b) in yr.loc[2022:].iterrows()}
    res["intensity_by_year_[I_dv,I_gam]"] = desc
    # AUM calibration (current Direxion shares outstanding x last close) -> LETF turnover tau = DV/AUM
    try:
        so = json.load(open(CACHE / "direxion_shares_out.json"))
        C = core.load("y3_daily_close")
        V = core.load("y3_daily_volume")
        ex = pd.read_pickle(CACHE / "extra_letf_raw.pkl")
        cal = {}
        for k, v in so.items():
            if not v.get("shares_out"):
                continue
            if k in C.columns:
                px, dv = C[k], C[k] * V[k]
            elif k in ex["Close"].columns:
                px, dv = ex["Close"][k], ex["Close"][k] * ex["Volume"][k]
            else:
                continue
            px = px.loc[:END].dropna()
            dv = dv.loc[:END].dropna()
            aum = v["shares_out"] * px.iloc[-1]
            if aum < 5e7:
                continue
            cal[k] = {"aum_musd": round(aum / 1e6, 1), "dv20_musd": round(dv.iloc[-20:].mean() / 1e6, 1),
                      "tau_dv_over_aum": round(dv.iloc[-20:].mean() / aum, 3)}
        taus = [v["tau_dv_over_aum"] for v in cal.values()]
        res["aum_calibration_direxion_current"] = {"funds": cal, "median_tau": float(np.median(taus)) if taus else None}
        TAU = float(np.median(taus)) if taus else 0.5
    except Exception as e:  # noqa: BLE001
        res["aum_calibration_direxion_current"] = {"error": str(e)}
        TAU = 0.5
    log("tau", TAU)

    # ---------------------------------------------------------------- pooled daily regressions
    P = long_panel(D)
    P = P[(P.date >= "2016-03-01") & (P.date <= END)]
    P = P.dropna(subset=["x", "m"])
    log("panel rows", len(P))
    daily = {}
    for yname in ["y_on", "y_cc", "y_id"]:
        for iname in ["I_dv", "I_gam"]:
            r = run_reg(P, yname, "x", {"IX": lambda q, i=iname: q[i] * q.x, "Ilev": lambda q, i=iname: q[i]},
                        label=f"{yname}~{iname}*z_cc")
            daily[f"{yname}|{iname}"] = r
            count("daily_dose")
            log(yname, iname, "c=%.3f t_date=%.2f t_stock=%.2f" % (r["IX"]["coef"], r["IX"]["t_date"], r["IX"]["t_stock"]))
    # x = today's intraday leg only (the push sits in the intraday leg)
    r = run_reg(P, "y_on", "x_id", {"IX": lambda q: q.I_dv * q.x_id, "Ilev": lambda q: q.I_dv}, label="y_on~I_dv*z_id")
    daily["y_on|I_dv|x=intraday"] = r
    count("daily_dose")
    # classic DiD: treated x post (13 treated vs 10 controls), split high / low intensity
    PD = P[P.group.isin(["treated", "control"])]
    for yname in ["y_on", "y_cc"]:
        r = run_reg(PD, yname, "x", {"DiD_all": lambda q: q.treated * q.post * q.x, "TP": lambda q: q.treated * q.post},
                    label=f"{yname} DiD treated*post")
        daily[f"{yname}|DiD_all"] = r
        r = run_reg(PD, yname, "x", {"DiD_high": lambda q: q.high * q.post * q.x,
                                     "DiD_low": lambda q: (q.treated - q.high) * q.post * q.x,
                                     "TPh": lambda q: q.high * q.post, "TPl": lambda q: (q.treated - q.high) * q.post},
                    label=f"{yname} DiD high/low")
        daily[f"{yname}|DiD_split"] = r
        count("daily_did", 2)
        log(yname, "DiD all %.3f (t %.2f) | high %.3f (t %.2f) low %.3f (t %.2f)" % (
            daily[f"{yname}|DiD_all"]["DiD_all"]["coef"], daily[f"{yname}|DiD_all"]["DiD_all"]["t_date"],
            r["DiD_high"]["coef"], r["DiD_high"]["t_date"], r["DiD_low"]["coef"], r["DiD_low"]["t_date"]))
    # per-stock dose coefficients (each high-intensity stock alone + all controls/others)
    per_stock = {}
    for s in HIGH + ["MU", "PLTR", "AMD"]:
        Ps = P[(P.stock == s) | (P.group.isin(["control"]))]
        r = run_reg(Ps, "y_on", "x", {"IX": lambda q: q.I_dv * q.x, "Ilev": lambda q: q.I_dv}, label=f"{s} vs controls")
        per_stock[s] = {"c": r["IX"]["coef"], "t_date": r["IX"]["t_date"],
                        "post_mean_I_dv": float(P[(P.stock == s) & (P.post == 1)].I_dv.mean())}
        count("daily_per_stock")
    daily["per_stock_y_on"] = per_stock
    log("per stock", {k: round(v["c"], 3) for k, v in per_stock.items()})
    # robustness of the primary coefficient
    rob = {}
    spec = {"IX": lambda q: q.I_dv * q.x, "Ilev": lambda q: q.I_dv}
    for lab, Q, fe, yn in [("sector_x_date_FE", P, "sector_date", "y_on"), ("no_FE", P, False, "y_on"),
                           ("sector_x_date_FE_y_cc", P, "sector_date", "y_cc"),
                           ("sector_x_date_FE_y_id", P, "sector_date", "y_id"),
                           ("drop_MSTR", P[P.stock != "MSTR"], True, "y_on"),
                           ("drop_crypto_group", P[P.stock.map(SECTOR) != "crypto"], True, "y_on"),
                           ("drop_MSTR_COIN_TSLA", P[~P.stock.isin(["MSTR", "COIN", "TSLA"])], True, "y_on"),
                           ("sample_2020_on", P[P.date >= "2020-01-01"], True, "y_on"),
                           ("only_2022-07_2024-01", P[(P.date >= "2022-07-01") & (P.date < "2024-02-01")], True, "y_on"),
                           ("only_2024-02_2026-12", P[P.date >= "2024-02-01"], True, "y_on"),
                           ("only_2024-02_2026-12_y_id", P[P.date >= "2024-02-01"], True, "y_id"),
                           ("only_2024-02_2026-12_y_cc", P[P.date >= "2024-02-01"], True, "y_cc")]:
        r = run_reg(Q, yn, "x", spec, date_fe=fe, label=lab)
        rob[lab] = r["IX"]
        count("daily_robust")
        log("rob", lab, "c=%.3f t=%.2f" % (r["IX"]["coef"], r["IX"]["t_date"]))
    daily["robustness_y_on_I_dv"] = rob
    res["daily_pooled"] = daily

    # ---------------------------------------------------------------- simple pre/post slopes (descriptive)
    prepost = {}
    for s in ALL:
        d = P[P.stock == s].dropna(subset=["y_on"])
        L = launch[s]
        if L is None:
            pre, post = d[d.date < "2022-07-14"], d[d.date >= "2022-07-14"]
        else:
            pre, post = d[d.date < L], d[d.date >= L]
        f = lambda z: float(np.cov(z.y_on, z.x)[0, 1] / z.x.var()) if len(z) > 100 else None  # noqa: E731
        g = lambda z: float(np.corrcoef(z.y_cc.dropna(), z.x[z.y_cc.notna()])[0, 1]) if len(z) > 100 else None  # noqa: E731
        prepost[s] = {"launch": L, "slope_on_pre": f(pre), "slope_on_post": f(post), "ac1_pre": g(pre), "ac1_post": g(post),
                      "post_mean_I_dv": float(post.I_dv.mean()) if len(post) else None}
    res["pre_post_by_stock"] = prepost

    # ---------------------------------------------------------------- stock-quarter outcomes (a)-(d)
    Qd = quarter_outcomes(D)
    Qd = Qd[(Qd.q >= "2016Q2") & (Qd.q <= "2026Q4")]
    qres = {}
    for yname in ["slope_on", "ac1", "lvr_cc_oo", "vr5"]:
        qres[f"{yname}|I_dv"] = twfe(Qd, yname, ["I_dv"])
        qres[f"{yname}|I_gam"] = twfe(Qd, yname, ["I_gam"])
        Qdd = Qd[Qd.stock.isin(TREATED + CONTROLS)].copy()
        Qdd["DiD_high"] = Qdd.high * Qdd.post
        Qdd["DiD_low"] = (Qdd.treated - Qdd.high) * Qdd.post
        qres[f"{yname}|DiD"] = twfe(Qdd, yname, ["DiD_high", "DiD_low"])
        count("quarter", 3)
        log("Q", yname, "I_dv c=%.3f t_stock=%.2f | DiD_high %.3f t=%.2f" % (
            qres[f"{yname}|I_dv"]["I_dv"]["coef"], qres[f"{yname}|I_dv"]["I_dv"]["t_stock"],
            qres[f"{yname}|DiD"]["DiD_high"]["coef"], qres[f"{yname}|DiD"]["DiD_high"]["t_stock"]))
    # robustness of the stock-quarter dose-response
    for lab, sub in [("drop_MSTR", Qd[Qd.stock != "MSTR"]), ("drop_crypto", Qd[Qd.stock.map(SECTOR) != "crypto"]),
                     ("pre_2024_quarters_only", Qd[Qd.q < "2024Q1"])]:
        qres[f"robust_{lab}"] = {y: twfe(sub, y, ["I_dv"])["I_dv"] for y in ["slope_on", "ac1", "lvr_cc_oo", "vr5"]}
        count("quarter", 4)
    res["quarter_twfe"] = qres
    # consistency: kappa (per unit I_gam) implied by each outcome
    kap = {"a_slope_on(-c)": -qres["slope_on|I_gam"]["I_gam"]["coef"],
           "b_ac1(-c)": -qres["ac1|I_gam"]["I_gam"]["coef"],
           "c_lvr(c/2)": qres["lvr_cc_oo|I_gam"]["I_gam"]["coef"] / 2,
           "d_vr5(-c/1.6)": -qres["vr5|I_gam"]["I_gam"]["coef"] / 1.6,
           "daily_pooled_a(-c)": -daily["y_on|I_gam"]["IX"]["coef"],
           "daily_pooled_b(-c)": -daily["y_cc|I_gam"]["IX"]["coef"]}
    kse = {"a_slope_on(-c)": qres["slope_on|I_gam"]["I_gam"]["se_stock"],
           "b_ac1(-c)": qres["ac1|I_gam"]["I_gam"]["se_stock"],
           "c_lvr(c/2)": qres["lvr_cc_oo|I_gam"]["I_gam"]["se_stock"] / 2,
           "d_vr5(-c/1.6)": qres["vr5|I_gam"]["I_gam"]["se_stock"] / 1.6,
           "daily_pooled_a(-c)": daily["y_on|I_gam"]["IX"]["se_date"],
           "daily_pooled_b(-c)": daily["y_cc|I_gam"]["IX"]["se_date"]}
    res["kappa_consistency_per_unit_I_gam"] = {k: {"kappa": float(v), "se": float(kse[k])} for k, v in kap.items()}

    # ---------------------------------------------------------------- placebos for the primary coefficient
    plc = {}
    # (1) pseudo-launch: intensity profile shifted 3y (756 trading days) earlier; pre-first-launch data only
    Pp = P[P.date < "2022-07-01"].copy()
    shifted = []
    for s in ALL:
        df = D["stocks"][s]
        sh = df.I_dv.shift(-756).reindex(df.index)
        shifted.append(pd.DataFrame({"date": df.index, "stock": s, "I_fake": sh.values}))
    Sh = pd.concat(shifted)
    Pp = Pp.merge(Sh, on=["date", "stock"], how="left")
    Pp["I_fake"] = Pp.I_fake.fillna(0.0)
    r = run_reg(Pp, "y_on", "x", {"IX": lambda q: q.I_fake * q.x, "Ilev": lambda q: q.I_fake}, label="pseudo-launch -3y")
    plc["pseudo_launch_minus3y_y_on"] = r["IX"]
    r = run_reg(Pp, "y_cc", "x", {"IX": lambda q: q.I_fake * q.x, "Ilev": lambda q: q.I_fake}, label="pseudo-launch -3y cc")
    plc["pseudo_launch_minus3y_y_cc"] = r["IX"]
    count("placebo", 2)
    log("placebo pseudo-launch", plc["pseudo_launch_minus3y_y_on"])
    # (2) null distributions for the primary coefficient (FWL: residualise once, regenerate the key columns):
    #     'label' = intensity series permuted across stocks; 'shift' = each stock keeps its OWN series, circularly
    #     shifted by a random offset (same stock, wrong timing) -> tests whether the timing of the LETF ramp matters.
    for yname in ["y_on", "y_cc"]:
        for mode in ["label", "shift"]:
            plc[f"null_{mode}_{yname}"] = fwl_null(P, D, yname, mode=mode, n=200, seed=11)
            count("placebo")
            log("null", mode, yname, plc[f"null_{mode}_{yname}"])
    res["placebos"] = plc

    # ---------------------------------------------------------------- MDE (80% power, 5% two-sided: 2.80 SE)
    mde = {}
    for k in ["y_on|I_dv", "y_cc|I_dv", "y_on|I_gam"]:
        se = daily[k]["IX"]["se_date"]
        mde[k] = {"se": se, "MDE_coef": 2.8 * se,
                  "MDE_slope_change_at_MSTR_postlaunch_I": 2.8 * se * per_stock["MSTR"]["post_mean_I_dv"] * (2 if "gam" in k else 1),
                  "MDE_slope_change_at_TSLA_postlaunch_I": 2.8 * se * per_stock["TSLA"]["post_mean_I_dv"] * (2 if "gam" in k else 1)}
    for k in ["slope_on|I_dv", "lvr_cc_oo|I_dv", "vr5|I_dv", "ac1|I_dv"]:
        mde["quarter_" + k] = {"se_stock": qres[k]["I_dv"]["se_stock"], "MDE_coef": 2.8 * qres[k]["I_dv"]["se_stock"]}
    res["mde"] = mde

    # ---------------------------------------------------------------- hourly (2024-02 .. 2026-12): the push itself
    Hs = build_hourly(D)
    Hs = Hs[Hs.date <= END]
    log("hourly snap rows", len(Hs), Hs.stock.nunique())
    hres = {}
    for yname, xname, lab in [("r_last", "r_pre", "push: r(15:30->close) on r(prevclose->15:30)"),
                              ("r_cont", "r_pre", "continuous last 30min on r_pre"),
                              ("r_auc", "r_pre", "closing-auction jump on r_pre"),
                              ("r_last", "r_o1530", "r(15:30->close) on r(open->15:30)"),
                              ("r_on1", "r_pre", "next overnight on r_pre (clean 15:30 signal)"),
                              ("r_on1", "r_last", "next overnight on last-30-min move"),
                              ("r_on1", "r_o1530", "next overnight on r(open->15:30)"),
                              ("r_id1", "r_pre", "next intraday on r_pre")]:
        for iname in ["I_dv"]:
            r = hourly_reg(Hs, yname, xname, iname)
            r["label"] = lab
            hres[f"{yname}~{xname}|{iname}"] = {k: v for k, v in r.items() if k != "slopes"}
            if yname == "r_last" and xname == "r_pre":
                hres["slopes_by_stock_r_last~r_pre"] = r["slopes"]
            count("hourly")
            log("H", yname, xname, "c=%.3f t_date=%.2f t_stock=%.2f mean_slope=%.3f" % (
                r["coef_IX"], r["t_date"], r["t_stock"], r["mean_slope"]))
    # between-stock estimator of the push (stock slopes vs mean intensity) and per-stock within estimates
    rp = hourly_reg(Hs, "r_last", "r_pre", "I_dv")
    mI = Hs.groupby("stock").I_dv.mean()
    sl = pd.Series(rp["slopes"])
    bb = np.polyfit(mI.reindex(sl.index).values, sl.values, 1)
    hres["push_between_stock_slope_on_meanI"] = {"slope": float(bb[0]), "corr": float(np.corrcoef(mI.reindex(sl.index), sl)[0, 1])}
    within = {}
    for s in HIGH + ["MU", "SMCI", "PLTR"]:
        H1 = Hs[(Hs.stock == s) | (Hs.stock.isin(CONTROLS))]
        within[s] = {f"{yn}~r_pre": {"c": hourly_reg(H1, yn, "r_pre", "I_dv")["coef_IX"],
                                     "t": hourly_reg(H1, yn, "r_pre", "I_dv")["t_date"]} for yn in ["r_last", "r_on1", "r_id1"]}
        count("hourly_per_stock", 3)
    hres["within_per_stock_vs_controls"] = within
    # where in the day is the transient distortion?  15:30-to-15:30 returns vs close-to-close vs open-to-open
    # r_1530(t) = (1 + r_pre(t)) / (1 + r_last(t-1)) - 1   (consistent adjustment by construction)
    loc_rows = []
    for st, g in Hs.sort_values("date").groupby("stock"):
        g = g.set_index("date")
        r1530 = (1 + g.r_pre) / (1 + g.r_last.shift(1)) - 1
        roo = D["stocks"][st].r_oo.reindex(g.index)
        rcc = g.r_cc
        z = pd.DataFrame({"l1530": np.log1p(r1530), "loo": np.log1p(roo), "lcc": np.log1p(rcc), "I": g.I_dv}).dropna()
        for q, h in z.groupby(z.index.to_period("Q")):
            if len(h) < 40:
                continue
            loc_rows.append({"stock": st, "q": str(q), "I_dv": h.I.mean(),
                             "lvr_cc_oo": np.log(h.lcc.var() / h.loo.var()),
                             "lvr_1530_oo": np.log(h.l1530.var() / h.loo.var()),
                             "lvr_cc_1530": np.log(h.lcc.var() / h.l1530.var()),
                             "ac1_1530": h.l1530.autocorr(1), "ac1_cc": h.lcc.autocorr(1)})
    LQ = pd.DataFrame(loc_rows)
    hres["localisation_stock_quarter_2024_2026"] = {k: twfe(LQ, k, ["I_dv"])["I_dv"] for k in
                                                     ["lvr_cc_oo", "lvr_1530_oo", "lvr_cc_1530", "ac1_1530", "ac1_cc"]}
    count("hourly", 5)
    log("localisation", {k: round(v["coef"], 3) for k, v in hres["localisation_stock_quarter_2024_2026"].items()})
    # theory vs measured: naive square-root impact of the forced flow, concentrated at the close
    theo = {}
    kap_mean = float(np.mean([v["kappa"] for v in res["kappa_consistency_per_unit_I_gam"].values()]))
    for st in HIGH + ["MU"]:
        df = D["stocks"][st]
        post = df[df.index >= "2024-08-15"]
        Ig = float(post.I_gam.mean())
        sig = float(post.r_cc.std())
        gflow = Ig / TAU                        # forced flow per unit return, as a fraction of daily dollar volume
        q1 = gflow * sig                        # fraction of DV traded on a 1-sigma day
        theo[st] = {"I_dv_post2024-08": float(post.I_dv.mean()), "I_gam_post2024-08": Ig, "daily_sigma": sig,
                    "forced_flow_frac_DV_1sigma_day": q1,
                    "naive_push_sigma_units_Y0.5": 0.5 * np.sqrt(q1), "naive_push_sigma_units_Y1": np.sqrt(q1),
                    "measured_transient_kappa_g": kap_mean * Ig,
                    "measured_push_within_15:30_close_at_I": hres["r_last~r_pre|I_dv"]["coef_IX"] * float(post.I_dv.mean()),
                    "measured_stock_slope_push_between": float(sl.get(st, np.nan)) - float(sl.reindex(CONTROLS).mean())}
    hres["theory_vs_measured"] = {"tau_used": TAU, "kappa_mean_per_I_gam": kap_mean, "by_stock": theo,
                                  "push_within_coef_per_I_dv": hres["r_last~r_pre|I_dv"]["coef_IX"],
                                  "push_within_se": hres["r_last~r_pre|I_dv"]["se_date"]}
    # variance / volume share of the last half hour vs intensity (stock-month two-way FE)
    Hs["month"] = Hs.date.dt.to_period("M").astype(str)
    gm = Hs.groupby(["stock", "month"]).agg(share_var=("share_last_var", "mean"),
                                            sumsq_last=("r_last", lambda z: (z ** 2).sum()),
                                            rv=("rv", "sum"), vol_share=("vol_share_last", "mean"),
                                            I_dv=("I_dv", "mean"), n=("r_last", "count")).reset_index()
    gm = gm[gm.n >= 12]
    gm["share_var_agg"] = gm.sumsq_last / gm.rv
    gm = gm.rename(columns={"month": "q"})
    for yname in ["share_var_agg", "vol_share"]:
        hres[f"monthly_twfe_{yname}~I_dv"] = twfe(gm, yname, ["I_dv"])
        count("hourly")
    hres["last_half_hour_var_share_by_group"] = {
        g: float(gm[gm.stock.isin(lst)].share_var_agg.mean()) for g, lst in
        [("high", HIGH), ("treated_low", [s for s in TREATED if s not in HIGH]), ("controls", CONTROLS), ("others", OTHERS)]}
    res["hourly"] = hres

    # ---------------------------------------------------------------- trading
    trade = {}
    Hs["z_pre"] = (Hs.r_pre / Hs.sig).clip(-3, 3)

    def wide(col):
        return Hs.pivot_table(index="date", columns="stock", values=col)
    zpre, Iw = wide("z_pre"), wide("I_dv")
    Ron, Rentry = wide("r_on1"), wide("r_entry")

    def unit(raw, neutral=False):
        if neutral:
            raw = raw.sub(raw.mean(axis=1), axis=0)
        return raw.div(raw.abs().sum(axis=1).replace(0, np.nan), axis=0)

    # (T1) clean 15:30 signal.  fade: MOC entry against the predicted forced flow, exit next open (P&L on t+1).
    #      frontrun: enter at the first trade after 15:30 WITH the flow, exit at the official close.
    specs = [("fade_MOC_to_open", -1, Ron, True), ("frontrun_1530_to_close", +1, Rentry, False)]
    for lab, sgn, R, nxt in specs:
        variants = {
            "Iweighted": unit(sgn * Iw * zpre),
            "unweighted_baseline": unit(sgn * zpre.where(Iw.notna())),
            "HIGH4_equal": unit(sgn * zpre[[c for c in HIGH if c in zpre.columns]]),
            "CONTROLS_equal_placebo": unit(sgn * zpre[[c for c in CONTROLS if c in zpre.columns]]),
            "Iweighted_dollar_neutral": unit(sgn * Iw * zpre, neutral=True),
        }
        for vn, W in variants.items():
            trade[f"{lab}_{vn}"] = eval_strategy(W, R, f"{lab} {vn}", realize_next=nxt)
            count("trade")
        log(lab, " | ".join("%s SRg=%.2f SRn=%.2f BE=%.1f" % (vn, trade[f"{lab}_{vn}"].get("sharpe_gross", np.nan),
                                                            trade[f"{lab}_{vn}"].get("sharpe_net", np.nan),
                                                            trade[f"{lab}_{vn}"].get("breakeven_bps", np.nan))
                             for vn in variants))
    # incremental: I-weighted vs unweighted baseline (same names, same trade)
    try:
        import statsmodels.api as sm
        a = {}
        for lab, sgn, R, nxt in specs:
            g1 = (unit(sgn * Iw * zpre).fillna(0) * R.fillna(0)).sum(axis=1)
            g0 = (unit(sgn * zpre.where(Iw.notna())).fillna(0) * R.fillna(0)).sum(axis=1)
            dd = pd.concat([g1.rename("y"), g0.rename("x")], axis=1).dropna()
            dd = dd[(dd.y != 0) | (dd.x != 0)]
            mm = sm.OLS(dd.y, sm.add_constant(dd.x)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
            a[lab] = {"alpha_ann": float(mm.params["const"] * 252), "alpha_t": float(mm.tvalues["const"]),
                      "beta_on_baseline": float(mm.params["x"])}
        trade["incremental_over_unweighted"] = a
    except Exception as e:  # noqa: BLE001
        trade["incremental_over_unweighted"] = {"error": str(e)}
    # (T2) daily long sample; the signal uses the official close of t (PEEKS: not implementable at the close itself;
    #      an upper bound).  close t -> open t+1, P&L labelled t+1.
    Zcc = pd.DataFrame({s: (D["stocks"][s].r_cc / D["stocks"][s].sig).clip(-3, 3) for s in ALL}).loc["2016-03-01":END]
    Idw = pd.DataFrame({s: D["stocks"][s].I_dv for s in ALL}).loc["2016-03-01":END]
    Ron_d = pd.DataFrame({s: D["stocks"][s].r_on.shift(-1) for s in ALL}).loc["2016-03-01":END]
    for vn, W in [("Iweighted", unit(-(Idw * Zcc))), ("Iweighted_dollar_neutral", unit(-(Idw * Zcc), neutral=True))]:
        for a_, b_ in [("2022-07-14", END), ("2024-08-15", END)]:
            trade[f"daily_fade_{vn}_PEEKS_{a_[:7]}_{b_[:7]}"] = eval_strategy(W.loc[a_:b_], Ron_d.loc[a_:b_], vn, realize_next=True)
            count("trade")
    Wh = unit(-Zcc[HIGH])
    Wc = unit(-Zcc[CONTROLS])
    for a_, b_ in [("2016-03-01", "2022-07-13"), ("2022-07-14", END), ("2024-08-15", END)]:
        trade[f"daily_fade_HIGH4_equal_PEEKS_{a_[:7]}_{b_[:7]}"] = eval_strategy(Wh.loc[a_:b_], Ron_d.loc[a_:b_], "high4", realize_next=True)
        trade[f"daily_fade_CONTROLS_equal_PEEKS_{a_[:7]}_{b_[:7]}"] = eval_strategy(Wc.loc[a_:b_], Ron_d.loc[a_:b_], "ctrl", realize_next=True)
        count("trade", 2)
    # HIGH4 minus CONTROLS spread of the fade (the DiD as a trade), long sample, peeks at close
    sp = (Wh.fillna(0) * Ron_d[HIGH].fillna(0)).sum(axis=1) - (Wc.fillna(0) * Ron_d[CONTROLS].fillna(0)).sum(axis=1)
    sp.index = pd.DatetimeIndex(list(Ron_d.index[1:]) + [Ron_d.index[-1] + pd.Timedelta(days=1)])
    trade["daily_fade_HIGH4_minus_CONTROLS_PEEKS"] = {
        f"{a_[:7]}_{b_[:7]}": {k: v for k, v in core.perf(sp.loc[a_:b_], "d").items() if k in ("sharpe", "t_nw", "mean_ann", "max_dd")}
        for a_, b_ in [("2016-03-01", "2022-07-13"), ("2022-07-14", END), ("2024-08-15", END)]}
    count("trade")
    log("trading done")
    res["trading"] = trade

    # ---------------------------------------------------------------- figures
    try:
        figures(D, P, Hs, res)
    except Exception as e:  # noqa: BLE001
        log("figure error", e)
    d_ = res["daily_pooled"]
    res["summary"] = {
        "primary_dose_response_y_on": d_["y_on|I_dv"]["IX"],
        "did_high_vs_low_y_on": {"high": d_["y_on|DiD_split"]["DiD_high"], "low": d_["y_on|DiD_split"]["DiD_low"]},
        "kappa_per_I_gam": res["kappa_consistency_per_unit_I_gam"],
        "push_15:30_to_close_within": res["hourly"]["r_last~r_pre|I_dv"],
        "overnight_on_clean_15:30_signal": res["hourly"]["r_on1~r_pre|I_dv"],
        "next_intraday_on_15:30_signal": res["hourly"]["r_id1~r_pre|I_dv"],
        "best_trade_net_sharpe": max(v.get("sharpe_net", -9) for v in res["trading"].values() if isinstance(v, dict)),
    }
    res["n_variants_tried"] = int(sum(NVAR.values())) + 25   # + ~25 exploratory probe regressions run interactively
    res["variant_breakdown"] = NVAR
    res["runtime_s"] = round(time.time() - T0, 1)
    core.save_json(res, NAME)
    log("saved", RES / f"{NAME}.json")
    return res


def figures(D, P, Hs, res):
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    for s in HIGH + ["MU", "PLTR", "AMD"]:
        df = D["stocks"][s]
        ax[0].plot(df.I_dv_raw.loc["2022-06":END].rolling(20).mean(), label=s, lw=1)
    ax[0].set_title("LETF dollar volume / stock dollar volume (20d mean)")
    ax[0].legend(fontsize=7)
    # rolling 250d slope of next overnight on today's z (high names vs control average)
    for s in HIGH:
        d = P[P.stock == s].set_index("date").dropna(subset=["y_on"])
        cv = d.y_on.rolling(250, min_periods=150).cov(d.x) / d.x.rolling(250, min_periods=150).var()
        ax[1].plot(cv, label=s, lw=1)
    cs = []
    for s in CONTROLS:
        d = P[P.stock == s].set_index("date").dropna(subset=["y_on"])
        cs.append((d.y_on.rolling(250, min_periods=150).cov(d.x) / d.x.rolling(250, min_periods=150).var()).rename(s))
    ax[1].plot(pd.concat(cs, axis=1).mean(axis=1), color="k", lw=2, label="controls avg")
    ax[1].axhline(0, color="grey", lw=0.5)
    ax[1].axvline(pd.Timestamp("2022-07-14"), color="r", ls=":", lw=1)
    ax[1].set_title("rolling 250d slope: z_on(t+1) on z_cc(t)")
    ax[1].legend(fontsize=7)
    # binned dose-response in hourly push: slope of r_last on r_pre by intensity bin
    d = Hs.dropna(subset=["r_last", "r_pre", "sig"]).copy()
    d["yz"] = (d.r_last / d.sig).clip(-5, 5)
    d["xz"] = (d.r_pre / d.sig).clip(-5, 5)
    bins = [-1e-9, 0.002, 0.01, 0.03, 0.06, 0.12, 1.0]
    d["b"] = pd.cut(d.I_dv, bins)
    pts = []
    for b, g in d.groupby("b", observed=True):
        if len(g) > 200:
            sl = np.cov(g.yz, g.xz)[0, 1] / g.xz.var()
            se = np.sqrt(np.var(g.yz - sl * g.xz) / (len(g) * g.xz.var()))
            gg = g.dropna(subset=["r_on1"])
            sl2 = np.cov(gg.r_on1 / gg.sig, gg.xz)[0, 1] / gg.xz.var()
            pts.append((g.I_dv.mean(), sl, se, sl2, len(g)))
    pts = np.array(pts)
    if len(pts):
        ax[2].errorbar(pts[:, 0], pts[:, 1], yerr=1.96 * pts[:, 2], fmt="o-", label="r(15:30->close) on r(prev close->15:30)")
        ax[2].plot(pts[:, 0], pts[:, 3], "s--", label="r_on(t+1) on r(prev close->15:30)")
        ax[2].set_xscale("symlog", linthresh=0.003)
        ax[2].axhline(0, color="grey", lw=0.5)
        ax[2].set_xlabel("I_dv (20d, lagged)")
        ax[2].legend(fontsize=7)
        ax[2].set_title("hourly 2024-02..2026-12: slope by intensity bin (pooled, z units)")
    fig.tight_layout()
    fig.savefig(RES / "fig_N11_intensity_coupling.png", dpi=120)
    plt.close(fig)
    kc = res["kappa_consistency_per_unit_I_gam"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ks = list(kc)
    ax.errorbar(range(len(ks)), [kc[k]["kappa"] for k in ks], yerr=[1.96 * kc[k]["se"] for k in ks], fmt="o", capsize=4)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels(ks, rotation=25, ha="right", fontsize=8)
    ax.axhline(0, color="grey", lw=0.5)
    ax.set_ylabel("implied kappa per unit I_gam")
    ax.set_title("one transient-close vertex, four observables (95% CI)")
    fig.tight_layout()
    fig.savefig(RES / "fig_N11_kappa_consistency.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
