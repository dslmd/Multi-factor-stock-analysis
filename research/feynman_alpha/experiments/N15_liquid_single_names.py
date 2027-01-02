"""N15 liquid single names: lower-order diagrams on the 38 liquid stocks the user trades.

Diagrams tested (all hyper-parameters fixed a priori from round 1 / the literature, see PRE-REGISTRATION):
  (1) volume vertex  <r(t+1) r(t) AV(t)>_c  (round 1: low-abnormal-volume moves reverse, high-volume moves continue),
      time-series (pooled per name, Driscoll-Kraay t) and cross-sectional within the 38 (Fama-MacBeth), daily + weekly.
  (2) attention / overnight-intraday channel: night->day propagator on_t -> id_t (Berkman-Koch-Tuttle-Zhang 2012),
      gap fade, BKTZ attention sort (AV_{t-1} -> overnight up / intraday down), the 2x2 night/day propagator.
  (3) short-horizon self-propagator (lags 1-5) dressed by the bath: VIX tercile (Nagel 2012) and own-vol regime.
  (4) strategies net of costs, design <= 2017, validation 2018-2026; hourly / 5-minute / LETF checks (exploratory).

SELECTION BIAS: the 38 names are 2026 winners.  Every test uses only stock-days on which the stock was already in
the top-N (N=20 primary, N=10 and 'all' as robustness) by trailing 63-day dollar volume among the 38, with >= 252
days of trading history.  What remains biased is reported in the JSON caveats.

Run:  cd research/feynman_alpha && nice -n 10 timeout 1800 python3 experiments/N15_liquid_single_names.py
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
from data_terms import private_figure  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CACHE = ROOT / "data" / "cache_N15"
CACHE.mkdir(exist_ok=True)
NAME = "N15_liquid_single_names"
T0 = time.time()

STOCKS = ["TSLA", "NVDA", "AAPL", "AMZN", "MSFT", "GOOGL", "META", "COIN", "MSTR", "PLTR", "AMD", "NFLX", "AVGO",
          "SMCI", "MU", "TSM", "INTC", "ARM", "HOOD", "CRWD", "SHOP", "UBER", "BA", "JPM", "XOM", "BRK-B", "LLY",
          "UNH", "WMT", "COST", "ORCL", "ADBE", "CRM", "QCOM", "TXN", "MARA", "RIOT", "CLSK"]
# one-way cost in bp (half-spread + small impact), from the shared cost table
COST_BP = {t: 2.0 for t in STOCKS}
COST_BP.update({t: 4.0 for t in ["COIN", "MSTR", "PLTR", "HOOD"]})
COST_BP.update({t: 3.0 for t in ["SMCI", "ARM", "CRWD", "SHOP", "UBER"]})
COST_BP.update({t: 5.0 for t in ["MARA", "RIOT", "CLSK"]})
BORROW = 0.005  # per year on short notional held overnight (GC-ish for these names; break-even reported separately)

# ------------------------------------------------------------------ PRE-REGISTRATION (fixed before any result)
PRE = {
    "universe": "top-N by trailing 63d mean dollar volume (close*volume) among the 38, >=252 trading days of history; "
                "N=20 primary, N=10 and all-available robustness",
    "design_cc": ["1993-02-01", "2017-12-31"], "design_open": ["2000-01-01", "2017-12-31"],
    "validation": ["2018-01-01", "2026-12-31"],
    "windows": {"vol": 63, "abn_volume_daily": 20, "abn_volume_weekly_days": 60, "beta": 252, "vix_rank": "expanding",
                "own_vol_rank": 756},
    "signs": {"volume_vertex": "+ (continuation on high abnormal volume, round-1 E7)",
              "gap_fade": "- (BKTZ 2012: intraday reverses overnight gap)",
              "attention_AV_lag1_intraday": "- (BKTZ: high attention -> intraday underperformance)",
              "reversal_VIX_high": "stronger reversal when VIX in its top past-only tercile (Nagel 2012)",
              "reversal_own_vol_high": "stronger reversal in the stock's own high-vol regime"},
    "execution": {"close_signal": "next open -> following open (primary), next close -> following close (secondary); "
                                  "close t -> close t+1 is a non-implementable diagnostic",
                  "open_signal": "official open -> close same day, cost charged at both auctions; checked with hourly "
                                 "10:30 and 5-minute 09:35 entries"},
    "costs_bp_one_way": COST_BP, "borrow_per_year": BORROW,
}
PERIODS = {"design": ("1993-02-01", "2017-12-31"), "validation": ("2018-01-01", "2026-12-31"),
           "recent": ("2022-01-01", "2026-12-31"), "p2015_2026": ("2015-01-01", "2026-12-31"),
           "full": ("1993-02-01", "2026-12-31")}
SUBP = [("1993-02-01", "1999-12-31"), ("2000-01-01", "2007-12-31"), ("2008-01-01", "2012-12-31"),
        ("2013-01-01", "2017-12-31"), ("2018-01-01", "2021-12-31"), ("2022-01-01", "2026-12-31")]
OPEN_START = "2000-01-01"
N_VARIANTS = 0  # incremented by every evaluated strategy / regression specification


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ================================================================== data
def build_panel():
    p = CACHE / "panel.pkl"
    if p.exists():
        return pd.read_pickle(p)
    tick = STOCKS + ["SPY", "QQQ"]
    ld = lambda f: core.load(f"y3_daily_{f}")[tick]  # noqa: E731
    A, C, O, H, L, V = (ld(f) for f in ["adjclose", "close", "open", "high", "low", "volume"])
    cal = A["SPY"].dropna().index
    cal = cal[cal >= "1993-02-01"]
    A, C, O, H, L, V = (x.reindex(cal) for x in (A, C, O, H, L, V))
    A = A.where(A > 0)
    C = C.where(C > 0)
    O = O.where(O > 0)
    AO = O * (A / C)  # dividend-adjusted open
    ret = A.pct_change(fill_method=None)
    on = AO / A.shift(1) - 1
    idr = C / O - 1
    # bad open prints: open outside the day's [low, high] range -> drop the overnight/intraday split that day
    bad_open = (O > H * 1.002) | (O < L * 0.998)
    on = on.mask(bad_open)
    idr = idr.mask(bad_open)
    ret = ret.where((ret > -0.9) & (ret < 3))
    vix = core.vix().reindex(cal).ffill(limit=3)
    panel = {"cal": cal, "A": A, "C": C, "O": O, "AO": AO, "H": H, "L": L, "V": V, "ret": ret, "on": on, "id": idr,
             "vix": vix, "n_bad_open": int(bad_open[STOCKS].sum().sum())}
    pd.to_pickle(panel, p)
    return panel


def build_features(P):
    p = CACHE / "features.pkl"
    if p.exists():
        return pd.read_pickle(p)
    ret, on, idr, V, C, A, AO, O = (P[k] for k in ["ret", "on", "id", "V", "C", "A", "AO", "O"])
    S = STOCKS
    r = ret[S]
    m = ret["SPY"]
    # ---- universe
    DV = (C[S] * V[S]).where(V[S] > 0)
    ADV = DV.rolling(63, min_periods=50).mean()
    nobs = r.notna().cumsum()
    elig = (nobs >= 252) & ADV.notna() & r.notna() & (V[S] > 0)
    rk = ADV.where(elig).rank(axis=1, ascending=False)
    U = {"U20": (rk <= 20) & elig, "U10": (rk <= 10) & elig, "Uall": elig}
    # ---- volatility, standardized returns, market residuals
    sig = r.rolling(63, min_periods=40).std()              # through t (known at close t)
    zr = (r / sig.shift(1)).clip(-5, 5)                     # today's move in units of yesterday's vol
    mv = m.rolling(252, min_periods=126).var()
    beta = r.rolling(252, min_periods=126).cov(m).div(mv, axis=0).shift(1)
    e = r - beta.mul(m, axis=0)
    sig_e = e.rolling(63, min_periods=40).std()
    ze = (e / sig_e.shift(1)).clip(-5, 5)
    # ---- abnormal volume (share volume; split-adjusted by Yahoo)
    lv = np.log(V[S].where(V[S] > 0))
    AV = (lv - lv.rolling(20, min_periods=15).mean().shift(1)).clip(-3, 3)
    # ---- overnight / intraday legs
    on_s, id_s = on[S], idr[S]
    m_on, m_id = on["SPY"], idr["SPY"]
    sig_on = on_s.rolling(63, min_periods=40).std().shift(1)
    sig_id = id_s.rolling(63, min_periods=40).std().shift(1)
    b_on = on_s.rolling(252, min_periods=126).cov(m_on).div(m_on.rolling(252, min_periods=126).var(), axis=0).shift(1)
    b_id = id_s.rolling(252, min_periods=126).cov(m_id).div(m_id.rolling(252, min_periods=126).var(), axis=0).shift(1)
    e_on = on_s - b_on.mul(m_on, axis=0)
    e_id = id_s - b_id.mul(m_id, axis=0)
    zon = (on_s / sig_on).clip(-5, 5)
    zeon = (e_on / e_on.rolling(63, min_periods=40).std().shift(1)).clip(-5, 5)
    # ---- regimes (past-only)
    # rank of today's VIX within its own history to date (full CBOE series from 1990, past-only)
    vfull = core.vix()
    vfull_pct = vfull.expanding(min_periods=500).rank(pct=True)
    vix_pct = vfull_pct.reindex(P["cal"]).ffill(limit=3)
    vix_reg = pd.Series(np.where(vix_pct > 2 / 3, 2, np.where(vix_pct < 1 / 3, 0, 1)), index=P["cal"]).where(vix_pct.notna())
    own_pct = sig.rolling(756, min_periods=252).rank(pct=True)
    own_reg = pd.DataFrame(np.where(own_pct > 2 / 3, 2, np.where(own_pct < 1 / 3, 0, 1)), index=sig.index,
                           columns=S).where(own_pct.notna())
    # ---- forward targets aligned at the signal date t (close-based signals)
    As, AOs, Cs, Os = A[S], AO[S], C[S], O[S]
    T = {"cc1": As.shift(-1) / As - 1,                  # close t -> close t+1 (diagnostic, not implementable)
         "oo": AOs.shift(-2) / AOs.shift(-1) - 1,       # open t+1 -> open t+2 (primary)
         "id1": (Cs / Os - 1).shift(-1),                # open t+1 -> close t+1
         "on1": AOs.shift(-1) / As - 1,                 # close t -> open t+1 (needs a pre-close signal)
         "cc2": As.shift(-2) / As.shift(-1) - 1}        # close t+1 -> close t+2 (secondary)
    Am, AOm, Cm, Om = A["SPY"], AO["SPY"], C["SPY"], O["SPY"]
    TM = {"cc1": Am.shift(-1) / Am - 1, "oo": AOm.shift(-2) / AOm.shift(-1) - 1, "id1": (Cm / Om - 1).shift(-1),
          "on1": AOm.shift(-1) / Am - 1, "cc2": Am.shift(-2) / Am.shift(-1) - 1}
    F = {"U": U, "sig": sig, "zr": zr, "beta": beta, "e": e, "ze": ze, "AV": AV, "DV": DV, "ADV": ADV,
         "sig_on": sig_on, "sig_id": sig_id, "zon": zon, "zeon": zeon, "e_on": e_on, "e_id": e_id, "b_on": b_on,
         "b_id": b_id, "vix_pct": vix_pct, "vix_reg": vix_reg, "own_pct": own_pct, "own_reg": own_reg, "T": T, "TM": TM}
    pd.to_pickle(F, p)
    return F


# ================================================================== statistics helpers
def nw_mean_t(x, lags=None):
    x = pd.Series(x).dropna()
    if len(x) < 30:
        return np.nan
    return core.nw_tstat(x, lags)


def fama_macbeth(y, Xs, mask, min_n=8, names=None):
    """Per-date cross-sectional OLS of y on [1, X...] over stocks in mask. Returns DataFrame of slopes by date."""
    Y = y.reindex(mask.index).values.astype(float)
    X = np.stack([x.reindex(mask.index).values.astype(float) for x in Xs], -1)
    M = mask.values & np.isfinite(Y) & np.isfinite(X).all(-1)
    K = X.shape[-1]
    out = np.full((len(Y), K + 1), np.nan)
    nn = np.zeros(len(Y), int)
    for t in np.where(M.sum(axis=1) >= min_n)[0]:
        j = M[t]
        Z = np.column_stack([np.ones(j.sum()), X[t, j]])
        b, *_ = np.linalg.lstsq(Z, Y[t, j], rcond=None)
        out[t] = b
        nn[t] = j.sum()
    cols = ["const"] + (names or [f"x{k}" for k in range(K)])
    df = pd.DataFrame(out, index=mask.index, columns=cols)
    df["n"] = nn
    return df[df["n"] > 0]


def fm_summary(fm, periods=PERIODS, cols=None, scale=1.0):
    cols = cols or [c for c in fm.columns if c not in ("const", "n")]
    res = {}
    for pn, (a, b) in periods.items():
        x = fm.loc[a:b]
        if len(x) < 30:
            continue
        res[pn] = {c: {"mean": float(x[c].mean() * scale), "t_nw": float(nw_mean_t(x[c]))} for c in cols}
        res[pn]["n_dates"] = int(len(x))
        res[pn]["avg_n"] = float(x["n"].mean())
    return res


def driscoll_kraay(y, Xs, mask, names=None, lags=None, period=None):
    """Pooled OLS (no date effects) of y on [1, X...]; SEs Driscoll-Kraay (NW over per-date score sums)."""
    idx = mask.index
    if period is not None:
        sel = (idx >= pd.Timestamp(period[0])) & (idx <= pd.Timestamp(period[1]))
    else:
        sel = np.ones(len(idx), bool)
    Y = y.reindex(idx).values.astype(float)[sel]
    X = np.stack([x.reindex(idx).values.astype(float)[sel] for x in Xs], -1)
    M = mask.values[sel] & np.isfinite(Y) & np.isfinite(X).all(-1)
    tt, ii = np.where(M)
    if len(tt) < 200:
        return None
    Z = np.column_stack([np.ones(len(tt)), X[tt, ii]])
    yy = Y[tt, ii]
    XtX = Z.T @ Z
    b = np.linalg.solve(XtX, Z.T @ yy)
    u = yy - Z @ b
    K = Z.shape[1]
    Tn = M.shape[0]
    h = np.zeros((Tn, K))
    np.add.at(h, tt, Z * u[:, None])
    h = h[M.any(1)]
    Tn = len(h)
    if lags is None:
        lags = int(np.floor(4 * (Tn / 100) ** (2 / 9)))
    S = h.T @ h
    for l in range(1, lags + 1):
        G = h[l:].T @ h[:-l]
        S += (1 - l / (lags + 1)) * (G + G.T)
    Xi = np.linalg.inv(XtX)
    Vb = Xi @ S @ Xi
    se = np.sqrt(np.diag(Vb))
    cols = ["const"] + (names or [f"x{k}" for k in range(K - 1)])
    return {c: {"b": float(b[k]), "t": float(b[k] / se[k])} for k, c in enumerate(cols)} | {"n_obs": int(len(yy)),
                                                                                            "n_dates": int(Tn)}


def dk_periods(y, Xs, mask, names, periods=PERIODS):
    return {pn: driscoll_kraay(y, Xs, mask, names, period=pr) for pn, pr in periods.items()}


# ================================================================== strategy engine
FAC = core.factors("d")[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]]


def factor_alpha_lags(pr, lags=(0,), extra=None):
    """OLS of pr (indexed by a trading date d) on FF5+UMD+STR at d+l for l in lags (+ extra regressors), NW t."""
    import statsmodels.api as sm
    cal = pr.index
    Fs = []
    fac = FAC.copy()
    for l in lags:
        f = fac.shift(-l) if l else fac
        f = f.reindex(cal)
        f.columns = [f"{c}_{l}" for c in f.columns]
        Fs.append(f)
    if extra is not None:
        Fs.append(extra.reindex(cal))
    df = pd.concat([pr.rename("y")] + Fs, axis=1).dropna()
    if len(df) < 100:
        return {"alpha_ann": np.nan, "alpha_t": np.nan, "n": len(df)}
    L = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    m = sm.OLS(df["y"], sm.add_constant(df.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": L})
    mk = [c for c in df.columns if c.startswith("MKT")]
    return {"alpha_ann": float(m.params["const"] * 252), "alpha_t": float(m.tvalues["const"]),
            "beta_mkt_sum": float(sum(m.params[c] for c in mk)), "r2": float(m.rsquared), "n": int(len(df))}


def incremental_alpha(pr, base, lags=(0,)):
    """alpha of pr over base strategy return(s) + factors."""
    if isinstance(base, pd.Series):
        base = base.to_frame("base")
    return factor_alpha_lags(pr, lags, extra=base)


class Strat:
    """Daily-rebalanced (or held) strategy built from formation-date weights W (dates x stocks) and per-formation
    forward returns R (same alignment).  kind='hold': positions carried, turnover |W_t - W_{t-1}|;
    kind='intraday': positions opened at the open and closed at the close, turnover 2|W_t|.
    label: 'entry' labels returns by the next trading day (entry date of next-open/next-close trades) via shift."""

    def __init__(self, name, W, R, kind="hold", label_shift=1, cost=COST_BP, borrow=BORROW, alpha_lags=(0,),
                 hold_days=1, period_cols=None):
        global N_VARIANTS
        N_VARIANTS += 1
        self.name = name
        W = W.reindex(R.index).reindex(columns=R.columns)
        valid = W.notna() & R.notna()
        Wv = W.where(valid, 0.0)
        gross = (Wv * R.fillna(0)).sum(axis=1)
        live = valid.any(axis=1)
        c = pd.Series(cost).reindex(R.columns).fillna(5.0).values / 1e4
        if kind == "hold":
            dW = (Wv - Wv.shift(1).fillna(0.0)).abs()
            short_cost = borrow / 252 * hold_days * (-Wv.clip(upper=0)).sum(axis=1)
        else:
            dW = 2 * Wv.abs()
            short_cost = 0.0 * gross
        to = dW.sum(axis=1)
        tcost = (dW * c).sum(axis=1)
        net = gross - tcost - short_cost
        cal = R.index
        lab = pd.Series(cal, index=cal).shift(-label_shift) if label_shift else pd.Series(cal, index=cal)
        keep = live & lab.notna()
        self.gross = pd.Series(gross[keep].values, index=pd.DatetimeIndex(lab[keep].values))
        self.net = pd.Series(net[keep].values, index=pd.DatetimeIndex(lab[keep].values))
        self.to = pd.Series(to[keep].values, index=self.gross.index)
        self.tcost = pd.Series(tcost[keep].values, index=self.gross.index)
        self.W = Wv[keep]
        self.alpha_lags = alpha_lags
        self.kind = kind
        self.hold_days = hold_days

    def stats(self, a, b, alpha=True, ppy=252):
        g = self.gross.loc[a:b]
        n = self.net.loc[a:b]
        to = self.to.loc[a:b]
        if len(g) < 60:
            return None
        ppy_eff = ppy / self.hold_days
        sr = lambda x: float(x.mean() / x.std() * np.sqrt(ppy_eff)) if x.std() > 0 else np.nan  # noqa: E731
        cum = (1 + n).cumprod()
        out = {"start": str(g.index.min().date()), "end": str(g.index.max().date()), "n": int(len(g)),
               "mean_ann_pct": float(g.mean() * ppy_eff * 100), "vol_ann_pct": float(g.std() * np.sqrt(ppy_eff) * 100),
               "sharpe_gross": sr(g), "sharpe_net": sr(n), "t_nw_gross": float(nw_mean_t(g)),
               "t_nw_net": float(nw_mean_t(n)), "turnover": float(to.mean()),
               "breakeven_bps": float(g.mean() / to.mean() * 1e4) if to.mean() > 0 else np.nan,
               "cost_drag_ann_pct": float(self.tcost.loc[a:b].mean() * ppy_eff * 100),
               "max_dd_net_pct": float((cum / cum.cummax() - 1).min() * 100)}
        # share of gross profit earned on the first 3 trading days of each month
        d = g.index
        first3 = pd.Series(d, index=d).groupby([d.year, d.month]).rank(method="first") <= 3
        out["share_first3_days_of_month"] = float(g[first3.values].sum() / g.sum()) if g.sum() != 0 else np.nan
        if alpha:
            fa = factor_alpha_lags(g, self.alpha_lags)
            out["alpha_ann_pct"] = fa["alpha_ann"] * 100 / self.hold_days if self.hold_days > 1 else fa["alpha_ann"] * 100
            out["alpha_t"] = fa["alpha_t"]
            out["beta_mkt"] = fa.get("beta_mkt_sum", np.nan)
        return out

    def report(self, extra_periods=True):
        res = {pn: self.stats(a, b) for pn, (a, b) in PERIODS.items()}
        if extra_periods:
            res["subperiods"] = {f"{a[:4]}-{b[:4]}": self.stats(a, b, alpha=False) for a, b in SUBP}
        return res


def xs_weights(S, mask, kind="rank", min_n=8):
    """Cross-sectional $1 long / $1 short weights from signal S restricted to mask."""
    Sm = S.where(mask)
    if kind == "rank":
        W = core.cs_rank_weights(Sm, min_assets=min_n)
    else:
        W = core.cs_linear_weights(Sm, min_assets=min_n)
    return W


def ts_weights(S, mask, sig, min_n=1, cap=3.0):
    """Time-series weights: each name trades its own signal, vol-scaled (1/sigma), equal risk budget per name."""
    Sm = S.where(mask).clip(-cap, cap)
    n = Sm.notna().sum(axis=1)
    W = Sm.div(sig.where(mask)).div(n.replace(0, np.nan), axis=0) * 0.01  # ~1% daily vol per unit signal per name
    W[n < min_n] = np.nan
    return W


def normal_order(a, b, mask):
    """Wick normal-ordered product :a*b: per date: residual of a*b on [1, a, b] in the cross-section."""
    A_ = a.where(mask).values.astype(float)
    B_ = b.where(mask).values.astype(float)
    P_ = A_ * B_
    out = np.full(A_.shape, np.nan)
    for t in range(len(A_)):
        j = np.isfinite(A_[t]) & np.isfinite(B_[t])
        if j.sum() < 6:
            continue
        Z = np.column_stack([np.ones(j.sum()), A_[t, j], B_[t, j]])
        bb, *_ = np.linalg.lstsq(Z, P_[t, j], rcond=None)
        out[t, j] = P_[t, j] - Z @ bb
    return pd.DataFrame(out, index=a.index, columns=a.columns)


def rowmask(df, rows, other=np.nan):
    """df.where(rows) with a 1-d boolean row mask broadcast across columns."""
    return df.where(np.repeat(np.asarray(rows, bool)[:, None], df.shape[1], axis=1), other)


def xs_demean(X, mask):
    Xm = X.where(mask)
    return Xm.sub(Xm.mean(axis=1), axis=0)


def pr_corr(a, b):
    df = pd.concat([a, b], axis=1).dropna()
    return float(df.corr().iloc[0, 1]) if len(df) > 30 else np.nan


# ================================================================== (1) volume vertex
def weekly_panel(P, F):
    """Weekly (W-FRI) formation on the last trading day of each week. Returns dict of weekly-formation frames
    on the daily calendar (non-formation rows NaN) + forward holding returns for oo / cc2 / cc1 conventions."""
    p = CACHE / "weekly.pkl"
    if p.exists():
        return pd.read_pickle(p)
    S = STOCKS
    cal = P["cal"]
    wk = pd.Series(cal, index=cal).groupby(cal.to_period("W-FRI")).transform("max")
    is_f = pd.Series(cal == wk.values, index=cal)
    fpos = np.where(is_f.values)[0]
    A, AO, V = P["A"][S], P["AO"][S], P["V"][S]
    r = P["ret"][S]
    lr = np.log1p(r)
    week_id = np.cumsum(np.r_[0, is_f.values[:-1].astype(int)])  # days after a formation day start a new week
    wsum = lr.groupby(week_id).cumsum()                            # within-week cumulative log return
    rw = np.expm1(wsum)
    nday = r.notna().astype(int).groupby(week_id).cumsum()
    vol_mean_w = V.where(V > 0).groupby(week_id).transform(lambda x: x.expanding().mean())
    # abnormal weekly volume: mean volume this week / mean volume over the 60 trading days before the week started
    v60 = V.where(V > 0).rolling(60, min_periods=40).mean()
    first_day = pd.Series(np.r_[True, is_f.values[:-1]], index=cal)   # first trading day of each week
    v60_before = rowmask(v60.shift(1), first_day.values).ffill()
    AVw = np.log(vol_mean_w / v60_before).clip(-3, 3)
    sqn = np.sqrt(nday.clip(lower=1))
    sigw = F["sig"] * sqn
    zrw = (rw / (F["sig"].shift(1) * sqn)).clip(-5, 5)
    e = F["e"]
    ew = np.expm1(np.log1p(e).groupby(week_id).cumsum())
    zew = (ew / (e.rolling(63, min_periods=40).std().shift(1) * sqn)).clip(-5, 5)
    # forward holding returns from formation f_k: entry at day f_k+1, exit at day f_{k+1}+1
    Tw = {}
    nxt = np.r_[fpos[1:], len(cal) - 1]
    ent = fpos + 1
    ext = nxt + 1
    ok = ext < len(cal)
    Av, AOv = A.values, AO.values
    oo = np.full((len(cal), len(S)), np.nan)
    cc2 = oo.copy()
    cc1 = oo.copy()
    fk, ek, xk = fpos[ok], ent[ok], ext[ok]
    oo[fk] = AOv[xk] / AOv[ek] - 1
    cc2[fk] = Av[xk] / Av[ek] - 1
    nx = nxt[ok]
    cc1[fk] = Av[nx] / Av[fk] - 1
    Tw = {k: pd.DataFrame(v, index=cal, columns=S) for k, v in [("oo", oo), ("cc2", cc2), ("cc1", cc1)]}
    Am, AOm = P["A"]["SPY"].values, P["AO"]["SPY"].values
    TMw = {"oo": pd.Series(np.nan, index=cal), "cc2": pd.Series(np.nan, index=cal), "cc1": pd.Series(np.nan, index=cal)}
    TMw["oo"].iloc[fk] = AOm[xk] / AOm[ek] - 1
    TMw["cc2"].iloc[fk] = Am[xk] / Am[ek] - 1
    TMw["cc1"].iloc[fk] = Am[nx] / Am[fk] - 1
    hold = pd.Series(np.nan, index=cal)
    hold.iloc[fk] = xk - ek
    fm_ = is_f.values
    W = {"is_f": is_f, "rw": rowmask(rw, fm_), "zrw": rowmask(zrw, fm_), "zew": rowmask(zew, fm_),
         "AVw": rowmask(AVw, fm_), "sigw": rowmask(sigw, fm_), "T": Tw, "TM": TMw, "hold": hold, "fpos": fpos}
    pd.to_pickle(W, p)
    return W


def test_volume_vertex(P, F, W):
    log("(1) volume vertex")
    res = {}
    S = STOCKS
    out_strats = {}
    for uname in ["U20", "U10", "Uall"]:
        U = F["U"][uname]
        sig = F["sig"]
        zr, ze, AV = F["zr"], F["ze"], F["AV"]
        ru = {}
        # ---- daily regressions: targets in units of sigma_t
        for tgt in ["cc1", "oo", "id1", "on1", "cc2"]:
            y = F["T"][tgt] / sig
            # cross-sectional FM (demeaned within the universe by the FM intercept)
            fm = fama_macbeth(y, [zr, AV, zr * AV], U, names=["r", "AV", "rAV"])
            ru[f"FM_daily_{tgt}"] = fm_summary(fm, scale=1e4)  # slopes in bp of sigma per unit
            if uname == "U20":
                # time-series pooled (raw) and amputated (market-residual target & input), Driscoll-Kraay
                ru[f"DK_raw_daily_{tgt}"] = dk_periods(y, [zr, AV, zr * AV], U, ["r", "AV", "rAV"])
                ym = (F["T"][tgt] - F["beta"].mul(F["TM"][tgt], axis=0)) / sig
                ru[f"DK_res_daily_{tgt}"] = dk_periods(ym, [ze, AV, ze * AV], U, ["e", "AV", "eAV"])
        # ---- non-parametric: reversal slope by AV tercile within each date (XS), target oo
        if uname == "U20":
            y = F["T"]["oo"] / sig
            AVr = AV.where(U).rank(axis=1, pct=True)
            terc = {}
            for g, (lo, hi) in {"lowAV": (0, 1 / 3), "midAV": (1 / 3, 2 / 3), "highAV": (2 / 3, 1.01)}.items():
                fmg = fama_macbeth(y, [zr], U & (AVr > lo) & (AVr <= hi), min_n=4, names=["r"])
                terc[g] = fm_summary(fmg, scale=1e4)
            ru["FM_reversal_by_AV_tercile_oo"] = terc
        # ---- weekly regressions
        Uw = rowmask(U, W["is_f"].values, False)
        for tgt in ["cc1", "oo", "cc2"]:
            yw = W["T"][tgt] / W["sigw"]
            fmw = fama_macbeth(yw, [W["zrw"], W["AVw"], W["zrw"] * W["AVw"]], Uw, names=["r", "AV", "rAV"])
            ru[f"FM_weekly_{tgt}"] = fm_summary(fmw, scale=1e4)
            if uname == "U20":
                ru[f"DK_raw_weekly_{tgt}"] = dk_periods(yw, [W["zrw"], W["AVw"], W["zrw"] * W["AVw"]], Uw,
                                                        ["r", "AV", "rAV"])
        res[uname] = ru
        global N_VARIANTS
        N_VARIANTS += 5 * (3 if uname == "U20" else 1) + 3 * (2 if uname == "U20" else 1) + (3 if uname == "U20" else 0)
    # ---- strategies (U20 primary; U10 robustness)
    for uname in ["U20", "U10"]:
        U = F["U"][uname]
        sig = F["sig"]
        zr, ze, AV = F["zr"], F["ze"], F["AV"]
        vert = normal_order(xs_demean(zr, U), xs_demean(AV, U), U)
        st = {}
        Wrev = xs_weights(-ze, U)                 # amputated reversal (market-residual), lower-order baseline
        Wvv = xs_weights(vert, U)                 # connected volume vertex (+ sign pre-registered)
        Wcomb = xs_weights(-ze.where(U).rank(axis=1, pct=True) + vert.where(U).rank(axis=1, pct=True), U)
        for ex, lab, al in [("oo", 1, (0, 1)), ("cc2", 2, (0,)), ("cc1", 1, (0,))]:
            R = F["T"][ex]
            st[f"XS_REV_d_{ex}"] = Strat(f"XS_REV_d_{ex}", Wrev, R, label_shift=lab, alpha_lags=al)
            st[f"XS_VV_d_{ex}"] = Strat(f"XS_VV_d_{ex}", Wvv, R, label_shift=lab, alpha_lags=al)
            if ex == "oo":
                st[f"XS_REVVV_d_{ex}"] = Strat(f"XS_REVVV_d_{ex}", Wcomb, R, label_shift=lab, alpha_lags=al)
        # time-series per name: reversal and vertex (raw returns, vol-scaled, includes market exposure)
        for ex, lab, al in [("oo", 1, (0, 1))]:
            R = F["T"][ex]
            st[f"TS_REV_d_{ex}"] = Strat(f"TS_REV_d_{ex}", ts_weights(-zr, U, sig), R, label_shift=lab, alpha_lags=al)
            st[f"TS_VV_d_{ex}"] = Strat(f"TS_VV_d_{ex}", ts_weights(zr * AV, U, sig), R, label_shift=lab, alpha_lags=al)
        # weekly XS
        Uw = rowmask(U, W["is_f"].values, False)
        vertw = normal_order(xs_demean(W["zrw"], Uw), xs_demean(W["AVw"], Uw), Uw)
        Wrw = xs_weights(-W["zew"], Uw)
        Wvw = xs_weights(vertw, Uw)
        fsel = W["is_f"].values
        for ex, lab in [("oo", 1), ("cc2", 2)]:
            R = W["T"][ex].loc[fsel]
            st[f"XS_REV_w_{ex}"] = Strat(f"XS_REV_w_{ex}", Wrw.loc[fsel], R, label_shift=0, hold_days=5)
            st[f"XS_VV_w_{ex}"] = Strat(f"XS_VV_w_{ex}", Wvw.loc[fsel], R, label_shift=0, hold_days=5)
        out_strats[uname] = st
    rep = {}
    for uname, st in out_strats.items():
        rep[uname] = {k: s.report(extra_periods=(uname == "U20")) for k, s in st.items()}
    # incremental alpha of the vertex over reversal (U20)
    st = out_strats["U20"]
    inc = {}
    for ex, al in [("oo", (0, 1)), ("cc2", (0,))]:
        for pn, (a, b) in PERIODS.items():
            vv = st[f"XS_VV_d_{ex}"].gross.loc[a:b]
            rv = st[f"XS_REV_d_{ex}"].gross.loc[a:b]
            inc[f"VV_over_REV_d_{ex}_{pn}"] = incremental_alpha(vv, rv, al)
    for pn, (a, b) in PERIODS.items():
        vv = st["XS_VV_w_oo"].gross.loc[a:b]
        rv = st["XS_REV_w_oo"].gross.loc[a:b]
        df = pd.concat([vv.rename("y"), rv.rename("x")], axis=1).dropna()
        if len(df) > 50:
            import statsmodels.api as sm
            m = sm.OLS(df["y"], sm.add_constant(df["x"])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
            inc[f"VV_over_REV_w_oo_{pn}"] = {"alpha_ann": float(m.params["const"] * 52), "alpha_t": float(m.tvalues["const"])}
    res["strategies"] = rep
    res["incremental"] = inc
    res["corr_VV_REV_d_oo"] = pr_corr(st["XS_VV_d_oo"].gross, st["XS_REV_d_oo"].gross)
    # ---- placebo: AV permuted across stocks within each date (20 draws), FM t (validation) and strategy SR
    rng = np.random.default_rng(15)
    U = F["U"]["U20"]
    pl = []
    y = F["T"]["oo"] / F["sig"]
    for k in range(20):
        AVp = F["AV"].where(U)
        Av = AVp.values.astype(float).copy()
        for t in range(len(Av)):
            j = np.where(np.isfinite(Av[t]))[0]
            if len(j) > 1:
                Av[t, j] = Av[t, rng.permutation(j)]
        AVp = pd.DataFrame(Av, index=AVp.index, columns=AVp.columns)
        fm = fama_macbeth(y, [F["zr"], AVp, F["zr"] * AVp], U, names=["r", "AV", "rAV"])
        s = fm_summary(fm, scale=1e4)
        vp = normal_order(xs_demean(F["zr"], U), xs_demean(AVp, U), U)
        sp = Strat("placebo", xs_weights(vp, U), F["T"]["oo"], label_shift=1, alpha_lags=(0, 1))
        N_VARIANTS -= 1
        stv = sp.stats(*PERIODS["validation"], alpha=False)
        std = sp.stats(*PERIODS["design"], alpha=False)
        pl.append({"fm_t_rAV_val": s["validation"]["rAV"]["t_nw"], "fm_t_rAV_design": s["design"]["rAV"]["t_nw"],
                   "sr_val": stv["sharpe_gross"], "sr_design": std["sharpe_gross"]})
    pl = pd.DataFrame(pl)
    res["placebo_AV_permuted"] = {"mean": pl.mean().to_dict(), "sd": pl.std().to_dict(), "n": len(pl)}
    return res, out_strats


# ================================================================== (2) attention / overnight-intraday channel
PERIODS_OPEN = {"design": ("2000-01-01", "2017-12-31"), "validation": ("2018-01-01", "2026-12-31"),
                "recent": ("2022-01-01", "2026-12-31"), "p2015_2026": ("2015-01-01", "2026-12-31"),
                "full": ("2000-01-01", "2026-12-31")}


def single_series_strat(name, w, R, kind, cost_bp, label_shift=0, alpha_lags=(0,)):
    """Wrap a single-instrument position series (e.g. SPY) into the Strat engine."""
    W = w.to_frame("X")
    RR = R.to_frame("X")
    return Strat(name, W, RR, kind=kind, label_shift=label_shift, cost={"X": cost_bp}, alpha_lags=alpha_lags)


def report_open(st, sub=True):
    res = {pn: st.stats(a, b) for pn, (a, b) in PERIODS_OPEN.items()}
    if sub:
        res["subperiods"] = {f"{a[:4]}-{b[:4]}": st.stats(a, b, alpha=False) for a, b in SUBP[1:]}
    return res


def test_overnight_channel(P, F):
    log("(2) overnight / intraday attention channel")
    global N_VARIANTS
    S = STOCKS
    res = {}
    on, idr = P["on"][S], P["id"][S]
    sig_on, sig_id = F["sig_on"], F["sig_id"]
    zon, zeon = F["zon"], F["zeon"]
    e_on, e_id = F["e_on"], F["e_id"]
    AV, zr = F["AV"], F["zr"]
    yid = (idr / sig_id).clip(-10, 10)        # same-day intraday leg, vol units
    yeid = (e_id / sig_id).clip(-10, 10)
    yon = (on / sig_on).clip(-10, 10)
    AVl = AV.shift(1)                         # attention proxy known at the close of t-1
    absr_l = zr.abs().shift(1)
    start = pd.Timestamp(OPEN_START)
    for uname in ["U20", "U10", "Uall"]:
        U = F["U"][uname].copy()
        U.loc[:start - pd.Timedelta(days=1)] = False
        U = U & on.notna() & idr.notna()
        ru = {}
        # 2a: night -> day propagator (gap reversal), XS
        fm = fama_macbeth(yid, [zon], U, names=["gap"])
        ru["FM_gap_to_id"] = fm_summary(fm, PERIODS_OPEN, scale=1e4)
        fm = fama_macbeth(yid, [zon, zon * zon.abs(), AVl, zon * AVl], U, names=["gap", "gap_absgap", "AVl", "gap_AVl"])
        ru["FM_gap_to_id_attention"] = fm_summary(fm, PERIODS_OPEN, scale=1e4)
        N_VARIANTS += 2
        if uname == "U20":
            # slope by |gap| tercile (large gaps = attention)
            ag = zon.abs().where(U).rank(axis=1, pct=True)
            ru["FM_gap_to_id_by_absgap_tercile"] = {
                g: fm_summary(fama_macbeth(yid, [zon], U & (ag > lo) & (ag <= hi), min_n=4, names=["gap"]),
                              PERIODS_OPEN, scale=1e4)
                for g, (lo, hi) in {"small": (0, 1 / 3), "mid": (1 / 3, 2 / 3), "large": (2 / 3, 1.01)}.items()}
            # TS pooled raw (includes market gap) and amputated
            ru["DK_raw_gap_to_id"] = dk_periods(yid, [zon], U, ["gap"], PERIODS_OPEN)
            ru["DK_res_gap_to_id"] = dk_periods(yeid, [zeon], U, ["egap"], PERIODS_OPEN)
            # 2b: BKTZ attention sort, signal at close t-1
            ru["FM_AVl_to_on"] = fm_summary(fama_macbeth(yon, [AVl, absr_l], U, names=["AVl", "absr_l"]), PERIODS_OPEN, scale=1e4)
            ru["FM_AVl_to_id"] = fm_summary(fama_macbeth(yid, [AVl, absr_l], U, names=["AVl", "absr_l"]), PERIODS_OPEN, scale=1e4)
            # 2c: 1-point function persistence (Lou-Polk-Skouras): trailing 252d mean of each leg (through t-1)
            mon = (on.rolling(252, min_periods=126).mean() / sig_on).shift(1)
            mid = (idr.rolling(252, min_periods=126).mean() / sig_id).shift(1)
            ru["FM_trailing_means_to_on"] = fm_summary(fama_macbeth(yon, [mon, mid], U, names=["mean_on", "mean_id"]),
                                                       PERIODS_OPEN, scale=1e4)
            ru["FM_trailing_means_to_id"] = fm_summary(fama_macbeth(yid, [mon, mid], U, names=["mean_on", "mean_id"]),
                                                       PERIODS_OPEN, scale=1e4)
            # 2d: 2x2 night/day propagator on amputated (market-residual) legs, XS FM slopes (standardized)
            zeid = (e_id / e_id.rolling(63, min_periods=40).std().shift(1)).clip(-5, 5)
            prop = {}
            prop["night_to_same_day"] = fm_summary(fama_macbeth(zeid, [zeon], U, names=["b"]), PERIODS_OPEN, scale=1e4)
            prop["day_to_next_night"] = fm_summary(fama_macbeth(zeon.shift(-1), [zeid], U, names=["b"]), PERIODS_OPEN, scale=1e4)
            prop["night_to_next_night"] = fm_summary(fama_macbeth(zeon.shift(-1), [zeon], U, names=["b"]), PERIODS_OPEN, scale=1e4)
            prop["day_to_next_day"] = fm_summary(fama_macbeth(zeid.shift(-1), [zeid], U, names=["b"]), PERIODS_OPEN, scale=1e4)
            ru["propagator_2x2_amputated"] = prop
            N_VARIANTS += 12
        res[uname] = ru
    # SPY: the market's own night -> day propagator (lower-order baseline for the TS gap fade)
    spy_on, spy_id = P["on"]["SPY"], P["id"]["SPY"]
    ssd_on = spy_on.rolling(63, min_periods=40).std().shift(1)
    ssd_id = spy_id.rolling(63, min_periods=40).std().shift(1)
    df = pd.concat([(spy_id / ssd_id).rename("y"), (spy_on / ssd_on).clip(-5, 5).rename("x")], axis=1).dropna()
    spy_reg = {}
    import statsmodels.api as sm
    for pn, (a, b) in PERIODS_OPEN.items():
        d = df.loc[a:b]
        m = sm.OLS(d["y"], sm.add_constant(d["x"])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        spy_reg[pn] = {"b": float(m.params["x"]), "t": float(m.tvalues["x"]), "n": int(len(d))}
    res["SPY_gap_to_id"] = spy_reg
    # ---------------- strategies (open-based: weights formed at the open of t, return = id_t, intraday kind)
    st = {}
    for uname in ["U20", "U10"]:
        U = F["U"][uname].copy()
        U.loc[:start - pd.Timedelta(days=1)] = False
        # universe for day t must be known before the open: use the universe as of close t-1
        Ul = U.shift(1, fill_value=False) & on.notna() & idr.notna()
        sfx = "" if uname == "U20" else "_U10"
        st["XS_GAPF" + sfx] = Strat("XS_GAPF" + sfx, xs_weights(-zeon, Ul), idr, kind="intraday", label_shift=0)
        ag = zon.abs().where(Ul).rank(axis=1, pct=True)
        st["XS_GAPF_largegap" + sfx] = Strat("XS_GAPF_largegap" + sfx, xs_weights(-zeon, Ul & (ag > 0.5), min_n=4), idr,
                                             kind="intraday", label_shift=0)
        st["TS_GAPF" + sfx] = Strat("TS_GAPF" + sfx, ts_weights(-zon, Ul, sig_id), idr, kind="intraday", label_shift=0)
        st["XS_ATT_id" + sfx] = Strat("XS_ATT_id" + sfx, xs_weights(-AVl, Ul), idr, kind="intraday", label_shift=0)
        # night leg (needs MOC at t-1; signal from data through t-2 -> implementable): 1-point function (LPS)
        mon2 = (on.rolling(252, min_periods=126).mean() / sig_on).shift(1)  # through t-1; shifted once more below
        Wn = xs_weights(mon2.shift(1), Ul)
        st["XS_NIGHT_LPS" + sfx] = Strat("XS_NIGHT_LPS" + sfx, Wn, on, kind="intraday", label_shift=0)
        st["XS_DAY_LPS" + sfx] = Strat("XS_DAY_LPS" + sfx, -Wn, idr, kind="intraday", label_shift=0)
        if uname == "U20":
            big = (zon.abs() > 2) & Ul
            st["TS_GAPF_biggap"] = Strat("TS_GAPF_biggap", ts_weights(-zon, big, sig_id), idr, kind="intraday", label_shift=0)
            # equal-weight night-only and day-only books across the universe (zeroth order, includes market)
            ew = Ul.astype(float).div(Ul.sum(axis=1).replace(0, np.nan), axis=0).where(Ul)
            st["EW_NIGHT_only"] = Strat("EW_NIGHT_only", ew, on, kind="intraday", label_shift=0)
            st["EW_DAY_only"] = Strat("EW_DAY_only", ew, idr, kind="intraday", label_shift=0)
    # SPY baselines
    spy_gap_w = -(spy_on / ssd_on).clip(-3, 3) * 0.01 / ssd_id
    st["SPY_GAPF"] = single_series_strat("SPY_GAPF", spy_gap_w, spy_id, "intraday", 0.75)
    st["SPY_NIGHT_only"] = single_series_strat("SPY_NIGHT_only", pd.Series(1.0, index=spy_on.index), spy_on, "intraday", 0.75)
    rep = {k: report_open(s, sub=not k.endswith("_U10")) for k, s in st.items()}
    res["strategies"] = rep
    # incremental: XS_GAPF over XS daily reversal is not comparable (different holding window); TS_GAPF over SPY_GAPF
    inc = {}
    for pn, (a, b) in PERIODS_OPEN.items():
        inc[f"TS_GAPF_over_SPY_GAPF_{pn}"] = incremental_alpha(st["TS_GAPF"].gross.loc[a:b], st["SPY_GAPF"].gross, (0,))
        inc[f"XS_GAPF_over_XS_ATT_id_{pn}"] = incremental_alpha(st["XS_GAPF"].gross.loc[a:b], st["XS_ATT_id"].gross, (0,))
    res["incremental"] = inc
    # placebo for the gap fade: gaps permuted across stocks within each date (20 draws)
    rng = np.random.default_rng(152)
    U = F["U"]["U20"].copy()
    U.loc[:start - pd.Timedelta(days=1)] = False
    Ul = U.shift(1, fill_value=False) & on.notna() & idr.notna()
    pl = []
    base = zeon.where(Ul).values.astype(float)
    for k in range(20):
        Z = base.copy()
        for t in range(len(Z)):
            j = np.where(np.isfinite(Z[t]))[0]
            if len(j) > 1:
                Z[t, j] = Z[t, rng.permutation(j)]
        sp = Strat("pl", xs_weights(-pd.DataFrame(Z, index=zeon.index, columns=S), Ul), idr, kind="intraday", label_shift=0)
        N_VARIANTS -= 1
        pl.append({pn: sp.stats(a, b, alpha=False)["sharpe_gross"] for pn, (a, b) in PERIODS_OPEN.items()})
    pl = pd.DataFrame(pl)
    res["placebo_gap_permuted"] = {"mean": pl.mean().to_dict(), "sd": pl.std().to_dict(), "n": len(pl)}
    # time-shift placebo: yesterday's gap traded today
    sp = Strat("pl_shift", xs_weights(-zeon.shift(1), Ul), idr, kind="intraday", label_shift=0)
    N_VARIANTS -= 1
    res["gap_yesterday_to_id_today_NOT_a_placebo"] = {
        "note": "yesterday's residual gap traded against today's intraday return; NOT a clean placebo because the "
                "night leg is persistent (night->next-night slope ~+0.06-0.07) and night/day legs are anti-correlated "
                "across names (Lou-Polk-Skouras tug of war)",
        **{pn: sp.stats(a, b, alpha=False)["sharpe_gross"] for pn, (a, b) in PERIODS_OPEN.items()}}
    return res, st


# ================================================================== (3) short-horizon self-propagator dressed by the bath
def test_conditional_autocorr(P, F, vv_strats):
    log("(3) conditional short-horizon autocorrelation")
    global N_VARIANTS
    S = STOCKS
    res = {}
    U = F["U"]["U20"]
    sig, zr, ze = F["sig"], F["zr"], F["ze"]
    A = P["A"][S]
    vreg = F["vix_reg"]
    oreg = F["own_reg"]
    # lag-k targets: close t+k-1 -> close t+k, in units of sigma_t
    Yk = {k: (A.shift(-k) / A.shift(-(k - 1)) - 1) / sig for k in range(1, 6)}
    Yk["oo"] = F["T"]["oo"] / sig
    lagres = {}
    for k, y in Yk.items():
        fm = fama_macbeth(y, [ze], U, names=["e"])        # amputated (market-residual) own move, XS
        fmr = fama_macbeth(y, [zr], U, names=["r"])
        row = {"XS_all": fm_summary(fm, scale=1e4)}
        for g, gname in [(0, "VIX_low"), (1, "VIX_mid"), (2, "VIX_high")]:
            dsel = vreg.reindex(fm.index) == g
            row[f"XS_{gname}"] = fm_summary(fm[dsel.values], scale=1e4)
        # own-vol regime: pooled regression with date fixed effects (all variables demeaned within each date's
        # universe), Driscoll-Kraay t.  (Per-date FM interactions are ill-conditioned with ~20 names split in 3 bins.)
        hi = (oreg == 2).astype(float).where(oreg.notna())
        lo = (oreg == 0).astype(float).where(oreg.notna())
        Uo = U & oreg.notna()
        dm = lambda X: xs_demean(X, Uo)  # noqa: E731
        row["XS_ownvol_interaction_dateFE"] = dk_periods(dm(y), [dm(ze), dm(ze * hi), dm(ze * lo), dm(hi), dm(lo)], Uo,
                                                         ["e", "e_x_ownhigh", "e_x_ownlow", "ownhigh", "ownlow"])
        # TS (raw, pooled) by VIX regime, Driscoll-Kraay
        for g, gname in [(0, "VIX_low"), (2, "VIX_high")]:
            m = U & rowmask(U, (vreg == g).values, False)
            row[f"TS_raw_{gname}"] = dk_periods(y, [zr], m, ["r"])
        lagres[str(k)] = row
        N_VARIANTS += 7
    res["lag_profile"] = lagres
    # ---------------- strategies: conditional reversal (next open execution)
    st = {}
    R = F["T"]["oo"]
    base = xs_weights(-ze, U)
    vhigh = (vreg == 2).reindex(base.index).fillna(False).values
    Wv = base.where(np.repeat(vhigh[:, None], base.shape[1], 1), 0.0).where(base.notna())
    st["XS_REV_d_oo_VIXhigh"] = Strat("XS_REV_d_oo_VIXhigh", Wv, R, label_shift=1, alpha_lags=(0, 1))
    vlow = (vreg == 0).reindex(base.index).fillna(False).values
    Wl = base.where(np.repeat(vlow[:, None], base.shape[1], 1), 0.0).where(base.notna())
    st["XS_REV_d_oo_VIXlow"] = Strat("XS_REV_d_oo_VIXlow", Wl, R, label_shift=1, alpha_lags=(0, 1))
    own_hi = U & (oreg == 2)
    st["XS_REV_d_oo_ownhigh"] = Strat("XS_REV_d_oo_ownhigh", xs_weights(-ze, own_hi, min_n=4), R, label_shift=1,
                                      alpha_lags=(0, 1))
    # TS reversal per name vs the index's own reversal (lower-order baseline)
    tsw = ts_weights(-zr, U, sig)
    st["TS_REV_d_oo_VIXhigh"] = Strat("TS_REV_d_oo_VIXhigh", tsw.where(np.repeat(vhigh[:, None], tsw.shape[1], 1), 0.0)
                                      .where(tsw.notna()), R, label_shift=1, alpha_lags=(0, 1))
    for ix, cbp in [("SPY", 0.75), ("QQQ", 0.75)]:
        rr = P["ret"][ix]
        sd = rr.rolling(63, min_periods=40).std()
        z = (rr / sd.shift(1)).clip(-3, 3)
        w = (-z * 0.01 / sd)
        Rix = P["AO"][ix].shift(-2) / P["AO"][ix].shift(-1) - 1
        st[f"{ix}_REV_d_oo"] = single_series_strat(f"{ix}_REV_d_oo", w, Rix, "hold", cbp, label_shift=1, alpha_lags=(0, 1))
        st[f"{ix}_REV_d_oo_VIXhigh"] = single_series_strat(f"{ix}_REV_d_oo_VIXhigh", w.where(vhigh, 0.0), Rix, "hold", cbp,
                                                            label_shift=1, alpha_lags=(0, 1))
    rep = {k: s.report() for k, s in st.items()}
    res["strategies"] = rep
    # incremental alphas
    inc = {}
    base_rev = vv_strats["U20"]["XS_REV_d_oo"]
    ts_rev = vv_strats["U20"]["TS_REV_d_oo"]
    for pn, (a, b) in PERIODS.items():
        inc[f"XS_REV_VIXhigh_over_XS_REV_{pn}"] = incremental_alpha(st["XS_REV_d_oo_VIXhigh"].gross.loc[a:b], base_rev.gross,
                                                                    (0, 1))
        inc[f"TS_REV_over_SPY_QQQ_REV_{pn}"] = incremental_alpha(
            ts_rev.gross.loc[a:b], pd.concat([st["SPY_REV_d_oo"].gross.rename("spy"), st["QQQ_REV_d_oo"].gross.rename("qqq")],
                                             axis=1), (0, 1))
        inc[f"TS_REV_U10_over_SPY_QQQ_REV_{pn}"] = incremental_alpha(
            vv_strats["U10"]["TS_REV_d_oo"].gross.loc[a:b],
            pd.concat([st["SPY_REV_d_oo"].gross.rename("spy"), st["QQQ_REV_d_oo"].gross.rename("qqq")], axis=1), (0, 1))
        inc[f"QQQ_REV_VIXhigh_over_QQQ_REV_{pn}"] = incremental_alpha(st["QQQ_REV_d_oo_VIXhigh"].gross.loc[a:b],
                                                                      st["QQQ_REV_d_oo"].gross, (0, 1))
        inc[f"TS_REV_VIXhigh_over_SPY_QQQ_REV_VIXhigh_{pn}"] = incremental_alpha(
            st["TS_REV_d_oo_VIXhigh"].gross.loc[a:b],
            pd.concat([st["SPY_REV_d_oo_VIXhigh"].gross.rename("spy"), st["QQQ_REV_d_oo_VIXhigh"].gross.rename("qqq")],
                      axis=1), (0, 1))
        inc[f"XS_REV_ownhigh_over_XS_REV_{pn}"] = incremental_alpha(st["XS_REV_d_oo_ownhigh"].gross.loc[a:b], base_rev.gross,
                                                                    (0, 1))
    res["incremental"] = inc
    res["corr_TS_REV_U20_with_SPY_REV"] = pr_corr(ts_rev.gross, st["SPY_REV_d_oo"].gross)
    res["corr_TS_REV_U20_with_QQQ_REV"] = pr_corr(ts_rev.gross, st["QQQ_REV_d_oo"].gross)
    # placebo: VIX-high indicator circularly shifted by a random offset (>= 252 days), 50 draws
    rng = np.random.default_rng(153)
    pl = []
    for k in range(50):
        off = int(rng.integers(252, len(vhigh) - 252))
        vh = np.roll(vhigh, off)
        Wp = base.where(np.repeat(vh[:, None], base.shape[1], 1), 0.0).where(base.notna())
        sp = Strat("pl", Wp, R, label_shift=1, alpha_lags=(0, 1))
        N_VARIANTS -= 1
        pl.append({pn: sp.stats(a, b, alpha=False)["sharpe_gross"] for pn, (a, b) in PERIODS.items()})
    pl = pd.DataFrame(pl)
    real = {pn: rep["XS_REV_d_oo_VIXhigh"][pn]["sharpe_gross"] for pn in PERIODS}
    res["placebo_VIX_shifted"] = {"mean": pl.mean().to_dict(), "sd": pl.std().to_dict(), "n": len(pl),
                                  "real": real, "p_val_validation": float((pl["validation"] >= real["validation"]).mean())}
    return res, st


# ================================================================== selection-bias diagnostics
def test_selection_bias(P, F, vv_strats):
    log("selection-bias diagnostics")
    S = STOCKS
    res = {}
    r = P["ret"][S]
    spy = P["ret"]["SPY"]
    for uname in ["U20", "U10", "Uall"]:
        U = F["U"][uname].shift(1, fill_value=False)  # membership known at the close before the return day
        ew = r.where(U).mean(axis=1)
        x = (ew - spy).dropna()
        res[f"EW_{uname}_minus_SPY_ann_pct"] = {pn: {"mean": float(x.loc[a:b].mean() * 252 * 100),
                                                     "t": float(nw_mean_t(x.loc[a:b]))} for pn, (a, b) in PERIODS.items()}
    # long vs short leg of the XS reversal (relative to the EW universe): survivorship inflates buying losers
    st = vv_strats["U20"]["XS_REV_d_oo"]
    W = st.W
    R = F["T"]["oo"].reindex(W.index)
    U = F["U"]["U20"].reindex(W.index)
    ewR = R.where(U).mean(axis=1)
    longleg = (W.clip(lower=0) * R.fillna(0)).sum(axis=1) - W.clip(lower=0).sum(axis=1) * ewR
    shortleg = (W.clip(upper=0) * R.fillna(0)).sum(axis=1) - W.clip(upper=0).sum(axis=1) * ewR
    res["XS_REV_d_oo_legs_ann_pct"] = {pn: {"long_minus_EW": float(longleg.loc[a:b].mean() * 252 * 100),
                                            "long_t": float(nw_mean_t(longleg.loc[a:b])),
                                            "EW_minus_short": float(shortleg.loc[a:b].mean() * 252 * 100),
                                            "short_t": float(nw_mean_t(shortleg.loc[a:b]))}
                                       for pn, (a, b) in PERIODS.items()}
    # membership turnover of the universe (how often names enter / leave the top-20)
    U20 = F["U"]["U20"]
    ch = (U20.astype(int).diff().abs().sum(axis=1) / 2).loc["1995":]
    res["U20_membership_changes_per_year"] = float(ch.groupby(ch.index.year).sum().mean())
    first_in = {t: (str(U20[t].idxmax().date()) if U20[t].any() else None) for t in S}
    res["first_date_in_U20"] = first_in
    return res


# ================================================================== hourly / 5-minute checks (exploratory, 2024-2026)
def test_intraday_checks(P, F):
    log("hourly / 5-minute checks")
    res = {}
    S = STOCKS
    ho = core.load("y3_hourly_open")
    hc = core.load("y3_hourly_close")
    names = [t for t in S if t in ho.columns]
    tick = names + ["SPY", "QQQ"]
    ho, hc = ho[tick], hc[tick]
    t_ = ho.index.time
    d_ = pd.DatetimeIndex(ho.index.date)

    def bar(df, hh, mm):
        sel = (pd.Series(t_) == pd.Timestamp(f"2000-01-01 {hh:02d}:{mm:02d}").time()).values
        x = df[sel].copy()
        x.index = d_[sel]
        return x[~x.index.duplicated()]
    o930, c930 = bar(ho, 9, 30), bar(hc, 9, 30)
    o1530, c1530 = bar(ho, 15, 30), bar(hc, 15, 30)
    days = o930.index.intersection(c1530.index)
    O = P["O"][tick].reindex(days)
    C = P["C"][tick].reindex(days)
    res["hourly_names"] = names
    res["median_abs_bp_hourly_open_vs_daily_open"] = float((np.log(o930.reindex(days) / O).abs().median() * 1e4).median())
    res["median_abs_bp_hourly_close_vs_daily_close"] = float((np.log(c1530.reindex(days) / C).abs().median() * 1e4).median())
    first_hour = (c930.reindex(days) / O - 1)[names]                # official open -> 10:30
    rest = (C / c930.reindex(days) - 1)[names]                      # 10:30 -> close
    full = (C / O - 1)[names]
    sid = F["sig_id"].reindex(days)[names]
    zon = F["zon"].reindex(days)[names]
    zeon = F["zeon"].reindex(days)[names]
    AVl = F["AV"].shift(1).reindex(days)[names]
    U = F["U"]["U20"].shift(1, fill_value=False).reindex(days)[names].fillna(False) & full.notna() & first_hour.notna()
    per = {"2024-2026": ("2024-01-01", "2026-12-31")}
    out = {}
    for lab, y in [("full_day", full), ("open_to_1030", first_hour), ("1030_to_close", rest)]:
        yy = (y / sid).clip(-10, 10)
        out[lab] = {"gap": fm_summary(fama_macbeth(yy, [zeon], U, min_n=6, names=["egap"]), per, scale=1e4),
                    "AVl": fm_summary(fama_macbeth(yy, [AVl], U, min_n=6, names=["AVl"]), per, scale=1e4)}
    res["FM_legs_hourly"] = out
    # strategy legs: XS gap fade and XS attention (AV_{t-1}) entered at the official open vs at 10:30
    legs = {}
    for sname, sig_ in [("XS_GAPF", -zeon), ("XS_ATT", -AVl)]:
        Wt = xs_weights(sig_, U, min_n=6)
        for lab, y in [("open_entry", full), ("entry_1030", rest), ("first_hour_only", first_hour)]:
            pr = (Wt * y).sum(axis=1, min_count=1).dropna()
            tov = (2 * Wt.abs().sum(axis=1)).reindex(pr.index)
            cst = pd.Series(COST_BP).reindex(names).values / 1e4
            cost = (2 * Wt.abs() * cst).sum(axis=1).reindex(pr.index)
            net = pr - cost
            legs[f"{sname}_{lab}"] = {"mean_bp_day": float(pr.mean() * 1e4), "t": float(nw_mean_t(pr)),
                                      "sharpe": float(pr.mean() / pr.std() * np.sqrt(252)), "n": int(len(pr)),
                                      "turnover": float(tov.mean()), "net_mean_bp_day": float(net.mean() * 1e4),
                                      "net_sharpe": float(net.mean() / net.std() * np.sqrt(252))}
    res["strategy_legs_hourly"] = legs
    # pre-close (15:30) signal for the index reversal, executed at the 16:00 close, held to the next close
    idx = {}
    vreg = F["vix_reg"].reindex(days)
    for ix in ["SPY", "QQQ"]:
        Cd = P["C"][ix]
        Ad = P["A"][ix]
        prevC = Cd.shift(1).reindex(days)
        s1530 = o1530.reindex(days)[ix] / prevC - 1                     # return to 15:30, known at 15:30
        scl = (Cd / prevC.reindex(Cd.index) - 1).reindex(days)
        nxt = (Ad.shift(-1) / Ad - 1).reindex(days)                       # close t -> close t+1
        sd = P["ret"][ix].rolling(63, min_periods=40).std().shift(1).reindex(days)
        for lab, sg in [("signal_1530", s1530), ("signal_close", scl)]:
            pos = -(sg / sd).clip(-3, 3)
            pr = (pos * nxt).dropna()
            hi = (vreg.reindex(pr.index) == 2)
            idx[f"{ix}_{lab}"] = {"sharpe_all": float(pr.mean() / pr.std() * np.sqrt(252)), "t_all": float(nw_mean_t(pr)),
                                  "n": int(len(pr)), "n_vix_high": int(hi.sum()),
                                  "sharpe_vix_high_days": float(pr[hi].mean() / pr[hi].std() * np.sqrt(252)) if hi.sum() > 20 else np.nan}
    res["index_reversal_preclose_signal"] = idx
    # 5-minute: gap fade entered at 09:35 vs the official open (60 days)
    m_o = core.load("y3_5m_open")
    m_c = core.load("y3_5m_close")
    n5 = [t for t in S if t in m_o.columns]
    tt = pd.Series(m_o.index.time)
    dd = pd.DatetimeIndex(m_o.index.date)
    sel = (tt == pd.Timestamp("2000-01-01 09:30").time()).values
    c935 = m_c[n5][sel]
    c935.index = dd[sel]
    c935 = c935[~c935.index.duplicated()]
    days5 = c935.index
    O5 = P["O"][n5].reindex(days5)
    C5 = P["C"][n5].reindex(days5)
    z5 = F["zeon"][n5].reindex(days5)
    U5 = z5.notna() & O5.notna() & C5.notna()
    W5 = xs_weights(-z5, U5, min_n=6)
    five = {}
    for lab, y in [("open_entry", C5 / O5 - 1), ("entry_0935", C5 / c935 - 1), ("first_5min", c935 / O5 - 1)]:
        pr = (W5 * y).sum(axis=1, min_count=1).dropna()
        five[lab] = {"mean_bp_day": float(pr.mean() * 1e4), "t": float(nw_mean_t(pr)) if len(pr) > 30 else np.nan,
                     "n_days": int(len(pr))}
    res["gap_fade_5min"] = {"names": n5, **five}
    return res


# ================================================================== single-stock LETF implementation checks (exploratory)
LETF_PAIRS = [("TSLL", "TSLA", 2), ("TSLT", "TSLA", 2), ("TSLR", "TSLA", 2), ("TSLQ", "TSLA", -1), ("TSLS", "TSLA", -1),
              ("TSLZ", "TSLA", -2), ("NVDL", "NVDA", 2), ("NVDU", "NVDA", 2), ("NVDX", "NVDA", 2), ("NVDQ", "NVDA", -2),
              ("NVD", "NVDA", -2), ("NVDD", "NVDA", -1), ("AAPU", "AAPL", 2), ("AAPD", "AAPL", -1), ("AMZU", "AMZN", 2),
              ("AMZD", "AMZN", -1), ("MSFU", "MSFT", 2), ("MSFD", "MSFT", -1), ("GGLL", "GOOGL", 2), ("GGLS", "GOOGL", -1),
              ("METU", "META", 2), ("METD", "META", -1), ("CONL", "COIN", 2), ("MSTU", "MSTR", 2), ("MSTX", "MSTR", 2),
              ("MSTZ", "MSTR", -2), ("PLTU", "PLTR", 2), ("AMDL", "AMD", 2), ("NFXL", "NFLX", 2), ("AVL", "AVGO", 2)]


def test_letf(P):
    log("single-stock LETF checks")
    import statsmodels.api as sm
    lt = [a for a, _, _ in LETF_PAIRS]
    ld = lambda f: core.load(f"y3_daily_{f}").reindex(P["cal"])  # noqa: E731
    A, C, O, V = ld("adjclose"), ld("close"), ld("open"), ld("volume")
    A, C, O = A.where(A > 0), C.where(C > 0), O.where(O > 0)
    AO = O * A / C
    ret = A.pct_change(fill_method=None)
    on = AO / A.shift(1) - 1
    idr = C / O - 1
    rows = []
    mis_y, mis_x = [], []
    for L_, U_, lev in LETF_PAIRS:
        if L_ not in A.columns:
            continue
        df = pd.DataFrame({"idL": idr[L_], "idU": idr[U_], "onL": on[L_], "onU": on[U_], "rL": ret[L_], "rU": ret[U_],
                           "dvL": (C[L_] * V[L_]), "dvU": (C[U_] * V[U_])}).dropna()
        df = df[(df.index >= "2022-01-01")]
        df = df[(df["dvL"] > 0)]
        if len(df) < 120:
            continue
        # drop the first 20 days after launch
        df = df.iloc[20:]
        b_id = sm.OLS(df["idL"], sm.add_constant(df["idU"])).fit()
        b_cc = sm.OLS(df["rL"], sm.add_constant(df["rU"])).fit()
        u_on = df["onL"] - lev * df["onU"]           # opening-price deviation from L x underlying gap
        u_id = df["idL"] - lev * df["idU"]           # intraday catch-up
        m = sm.OLS(u_id, sm.add_constant(u_on)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        rows.append({"letf": L_, "und": U_, "lev": lev, "n": int(len(df)), "beta_id": float(b_id.params["idU"]),
                     "r2_id": float(b_id.rsquared), "beta_cc": float(b_cc.params["rU"]), "r2_cc": float(b_cc.rsquared),
                     "sd_open_dev_bp": float(u_on.std() * 1e4), "slope_catchup": float(m.params.iloc[1]),
                     "t_catchup": float(m.tvalues.iloc[1]), "median_dv_letf_musd": float(df["dvL"].median() / 1e6),
                     "median_dv_ratio_letf_to_und": float((df["dvL"] / df["dvU"]).median())})
        mis_y.append(u_id)
        mis_x.append(u_on)
    tab = pd.DataFrame(rows)
    res = {"pairs": tab.round(4).to_dict(orient="records")}
    if len(tab):
        res["median_beta_id_over_lev"] = float((tab["beta_id"] / tab["lev"]).median())
        res["median_r2_id"] = float(tab["r2_id"].median())
        res["median_open_deviation_sd_bp"] = float(tab["sd_open_dev_bp"].median())
        res["median_catchup_slope"] = float(tab["slope_catchup"].median())
    return res


# ================================================================== robustness of the BKTZ attention sort
def test_attention_robustness(P, F, on_strats):
    log("attention (BKTZ) robustness")
    global N_VARIANTS
    S = STOCKS
    res = {}
    on, idr = P["on"][S], P["id"][S]
    AVl = F["AV"].shift(1)
    start = pd.Timestamp(OPEN_START)
    out = {}
    for uname in ["U20", "U10"]:
        U = F["U"][uname].copy()
        U.loc[:start - pd.Timedelta(days=1)] = False
        Ul = U.shift(1, fill_value=False) & on.notna() & idr.notna()
        sfx = "" if uname == "U20" else "_U10"
        st = on_strats["XS_ATT_id" + sfx]
        r = {}
        # yearly Sharpe (gross)
        g = st.gross
        r["sharpe_by_year"] = {int(y): float(x.mean() / x.std() * np.sqrt(252)) for y, x in g.groupby(g.index.year) if len(x) > 100}
        # net Sharpe at alternative uniform one-way costs
        for cbp in [0.5, 1.0, 2.0, 3.0]:
            n = g - st.to * cbp / 1e4
            r[f"net_sharpe_validation_at_{cbp}bp"] = float(n.loc["2018":].mean() / n.loc["2018":].std() * np.sqrt(252))
            r[f"net_sharpe_recent_at_{cbp}bp"] = float(n.loc["2022":].mean() / n.loc["2022":].std() * np.sqrt(252))
        # incremental over the 1-point function (XS_DAY_LPS) and the same-day gap fade, validation
        for pn, (a, b) in PERIODS_OPEN.items():
            base = pd.concat([on_strats["XS_DAY_LPS" + sfx].gross.rename("day_lps"),
                              on_strats["XS_GAPF" + sfx].gross.rename("gapf")], axis=1)
            r[f"incremental_over_DAY_LPS_and_GAPF_{pn}"] = incremental_alpha(g.loc[a:b], base, (0,))
        # leave-one-name-out (validation Sharpe) and per-name contribution
        W = st.W
        R = idr.reindex(W.index)
        contrib = (W * R).loc["2018":].sum() * 252 / len(W.loc["2018":]) * 100
        r["contribution_validation_ann_pct_top5"] = contrib.sort_values(ascending=False).head(5).round(2).to_dict()
        r["contribution_validation_ann_pct_bottom3"] = contrib.sort_values().head(3).round(2).to_dict()
        loo = {}
        for t in contrib.abs().sort_values(ascending=False).index[:5]:
            Wx = xs_weights(-AVl, Ul.drop(columns=[t]).reindex(columns=S, fill_value=False))
            sx = Strat("loo", Wx, idr, kind="intraday", label_shift=0)
            N_VARIANTS -= 1
            loo[t] = sx.stats("2018-01-01", "2026-12-31", alpha=False)["sharpe_gross"]
        r["leave_one_out_validation_sharpe"] = loo
        # exclude crypto proxies
        crypto = ["COIN", "MSTR", "MARA", "RIOT", "CLSK", "HOOD"]
        Wc = xs_weights(-AVl, Ul.drop(columns=crypto).reindex(columns=S, fill_value=False))
        sc = Strat("XS_ATT_id_excrypto" + sfx, Wc, idr, kind="intraday", label_shift=0)
        r["ex_crypto_proxies"] = {pn: sc.stats(a, b, alpha=False) for pn, (a, b) in PERIODS_OPEN.items()}
        # placebo: AV_{t-1} permuted across names within each date (20 draws)
        rng = np.random.default_rng(154)
        base_ = AVl.where(Ul).values.astype(float)
        pl = []
        for k in range(20):
            Z = base_.copy()
            for t in range(len(Z)):
                j = np.where(np.isfinite(Z[t]))[0]
                if len(j) > 1:
                    Z[t, j] = Z[t, rng.permutation(j)]
            sp = Strat("pl", xs_weights(-pd.DataFrame(Z, index=AVl.index, columns=S), Ul), idr, kind="intraday", label_shift=0)
            N_VARIANTS -= 1
            pl.append({pn: sp.stats(a, b, alpha=False)["sharpe_gross"] for pn, (a, b) in PERIODS_OPEN.items()})
        pl = pd.DataFrame(pl)
        r["placebo_AVl_permuted"] = {"mean": pl.mean().to_dict(), "sd": pl.std().to_dict(), "n": len(pl),
                                     "p_validation": float((pl["validation"] >= st.stats("2018-01-01", "2026-12-31", alpha=False)["sharpe_gross"]).mean())}
        # legs relative to the equal-weight universe (BKTZ predicts the SHORT leg = high-attention names drives it)
        ewR = R.where(Ul.reindex(W.index)).mean(axis=1)
        longleg = (W.clip(lower=0) * R.fillna(0)).sum(axis=1) - W.clip(lower=0).sum(axis=1) * ewR
        shortleg = (W.clip(upper=0) * R.fillna(0)).sum(axis=1) - W.clip(upper=0).sum(axis=1) * ewR
        r["legs_ann_pct"] = {pn: {"long_lowAV_minus_EW": float(longleg.loc[a:b].mean() * 252 * 100),
                                  "long_t": float(nw_mean_t(longleg.loc[a:b])),
                                  "EW_minus_short_highAV": float(shortleg.loc[a:b].mean() * 252 * 100),
                                  "short_t": float(nw_mean_t(shortleg.loc[a:b]))} for pn, (a, b) in PERIODS_OPEN.items()}
        # staler signal: AV_{t-2} (decay of the attention coupling with one more day of delay)
        s2 = Strat("XS_ATT_id_lag2" + sfx, xs_weights(-F["AV"].shift(2), Ul), idr, kind="intraday", label_shift=0)
        r["AV_lag2_signal"] = {pn: s2.stats(a, b, alpha=False) for pn, (a, b) in PERIODS_OPEN.items()}
        # concentration: gross profit on days when the universe's max AV_{t-1} > 1 (volume spikes, e.g. earnings)
        mx = AVl.where(Ul).max(axis=1).reindex(g.index)
        spk = mx > 1.0
        r["share_profit_on_spike_days"] = {pn: {"share_days": float(spk.loc[a:b].mean()),
                                                "share_profit": float(g.loc[a:b][spk.loc[a:b]].sum() / g.loc[a:b].sum())}
                                           for pn, (a, b) in PERIODS_OPEN.items()}
        # weekly-aggregated t (robust to intra-week dependence)
        gw = g.resample("W-FRI").sum()
        gw = gw[gw != 0]
        r["t_weekly_aggregated"] = {pn: float(nw_mean_t(gw.loc[a:b])) for pn, (a, b) in PERIODS_OPEN.items()}
        # two-leg BKTZ book: long high-attention overnight (needs a pre-close AV signal: diagnostic) + intraday short
        W_on = xs_weights(AVl.shift(0), Ul)
        s_on = Strat("XS_ATT_on_diag" + sfx, W_on, on, kind="intraday", label_shift=0)
        r["overnight_leg_diagnostic"] = {pn: s_on.stats(a, b, alpha=False) for pn, (a, b) in PERIODS_OPEN.items()}
        out[uname] = r
    U = F["U"]["Uall"].copy()
    U.loc[:start - pd.Timedelta(days=1)] = False
    Ul = U.shift(1, fill_value=False) & on.notna() & idr.notna()
    sa = Strat("XS_ATT_id_Uall", xs_weights(-AVl, Ul), idr, kind="intraday", label_shift=0)
    out["Uall"] = {pn: sa.stats(a, b) for pn, (a, b) in PERIODS_OPEN.items()}
    res = out
    return res


def yearly_couplings(P, F):
    """Annual means of daily cross-sectional FM slopes (U20): the 'running' of the couplings in calendar time."""
    S = STOCKS
    on, idr = P["on"][S], P["id"][S]
    U = F["U"]["U20"]
    Ul = U.shift(1, fill_value=False) & on.notna() & idr.notna()
    yid = (idr / F["sig_id"]).clip(-10, 10)
    yon = (on / F["sig_on"]).clip(-10, 10)
    out = {}
    specs = {"gap_to_id": (yid, F["zeon"], Ul), "AVl_to_id": (yid, F["AV"].shift(1), Ul),
             "AVl_to_on": (yon, F["AV"].shift(1), Ul),
             "rev_e_to_oo": (F["T"]["oo"] / F["sig"], F["ze"], U),
             "vertex_rAV_to_oo": (F["T"]["oo"] / F["sig"], F["zr"] * F["AV"], U)}
    for k, (y, x, m) in specs.items():
        if k == "vertex_rAV_to_oo":
            fm = fama_macbeth(y, [F["zr"], F["AV"], x], m, names=["r", "AV", "b"])
        else:
            fm = fama_macbeth(y, [x], m, names=["b"])
        g = fm["b"].groupby(fm.index.year)
        out[k] = {int(yr): {"mean": float(v.mean()), "t": float(v.mean() / v.std() * np.sqrt(len(v)))} for yr, v in g if len(v) > 100}
    return out


# ================================================================== figures
def make_figures(strats, yearly, ca):
    fig, ax = plt.subplots(2, 1, figsize=(11, 9))
    keys = [("XS_REV_d_oo", "XS reversal (next open)"), ("XS_VV_d_oo", "XS volume vertex (next open)"),
            ("XS_GAPF", "XS gap fade (open->close)"), ("XS_ATT_id", "XS attention AV(t-1) intraday"),
            ("XS_ATT_id_U10", "XS attention, top-10 names"), ("XS_NIGHT_LPS", "XS night leg (LPS 1-point)"),
            ("QQQ_REV_d_oo_VIXhigh", "QQQ reversal when VIX high")]
    for k, lab in keys:
        if k in strats:
            n = strats[k].net.loc["2000":]
            ax[0].plot((1 + n).cumprod().index, np.log((1 + n).cumprod()), label=lab, lw=1)
    ax[0].axvline(pd.Timestamp("2018-01-01"), color="k", ls="--", lw=0.8)
    ax[0].set_title("N15: log cumulative NET return at the stated costs (U20 unless noted); dashed = validation start")
    ax[0].legend(fontsize=7, ncol=2)
    for k, lab in [("gap_to_id", "gap -> same-day intraday (BKTZ)"), ("AVl_to_id", "AV(t-1) -> intraday"),
                   ("AVl_to_on", "AV(t-1) -> overnight"), ("rev_e_to_oo", "residual reversal -> next open-open")]:
        y = yearly[k]
        yrs = sorted(y)
        ax[1].plot(yrs, [y[t]["mean"] for t in yrs], marker="o", ms=3, label=lab)
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].axvline(2017.5, color="k", ls="--", lw=0.8)
    ax[1].set_title("Annual mean of daily cross-sectional FM slopes (units of daily sigma per unit signal), U20")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(private_figure("fig_N15_cum_and_couplings.png"), dpi=120)  # withdrawn from results/ (data-terms audit)
    plt.close(fig)
    # lag profile by VIX regime (XS amputated and TS raw)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    lags = ["1", "2", "3", "4", "5"]
    for j, (pn, title) in enumerate([("design", "design 1994-2017"), ("validation", "validation 2018-2026")]):
        for g, c in [("XS_VIX_low", "C0"), ("XS_VIX_mid", "C1"), ("XS_VIX_high", "C3")]:
            vals = [ca["lag_profile"][l][g].get(pn, {}).get("e", {}).get("mean", np.nan) / 1e4 for l in lags]
            ax[j].plot(range(1, 6), vals, marker="o", color=c, label=f"XS residual, {g}")
        for g, c in [("TS_raw_VIX_low", "C0"), ("TS_raw_VIX_high", "C3")]:
            vals = [(ca["lag_profile"][l][g].get(pn) or {}).get("r", {}).get("b", np.nan) for l in lags]
            ax[j].plot(range(1, 6), vals, marker="s", ls="--", color=c, label=f"TS raw, {g}")
        ax[j].axhline(0, color="k", lw=0.6)
        ax[j].set_title(f"self-propagator rho(k) by VIX tercile, {title}")
        ax[j].set_xlabel("lag k (days, close-to-close)")
        ax[j].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_N15_lag_profile_vix.png", dpi=120)
    plt.close(fig)


# ================================================================== main
def main():
    P = build_panel()
    F = build_features(P)
    W = weekly_panel(P, F)
    log("panel ready", P["ret"].shape)
    out = {"experiment": NAME, "preregistration": PRE, "n_bad_open_prints_masked": P["n_bad_open"],
           "units": {"FM_and_DK_slopes": "targets are returns divided by the stock's trailing daily sigma; FM 'mean' "
                     "values are x1e4 (i.e. 100 = 0.01 sigma per unit regressor); DK 'b' values are raw (not scaled)",
                     "regressors": "r/e: today's (residual) return / yesterday's 63d sigma, clipped +-5; AV: log share "
                     "volume minus trailing 20d mean of log volume, clipped +-3; gap: overnight return / trailing sigma",
                     "strategies": "XS = $1 long/$1 short rank weights inside the universe; TS = per-name own-signal, "
                     "vol-scaled; intraday kind = enter at official open, exit at official close, cost both auctions",
                     "periods": "close-based tests: design 1994-2017 (universe needs 252d history), open-based tests: "
                     "design 2000-2017 (Yahoo opens unreliable before ~1998), validation 2018-2026, recent 2022-2026"}}
    vv, vv_st = test_volume_vertex(P, F, W)
    out["volume_vertex"] = vv
    on_res, on_st = test_overnight_channel(P, F)
    out["overnight_channel"] = on_res
    ca, ca_st = test_conditional_autocorr(P, F, vv_st)
    out["conditional_autocorr"] = ca
    out["attention_robustness"] = test_attention_robustness(P, F, on_st)
    out["selection_bias"] = test_selection_bias(P, F, vv_st)
    out["yearly_couplings"] = yearly_couplings(P, F)
    try:
        out["intraday_checks"] = test_intraday_checks(P, F)
    except Exception as ex:  # noqa: BLE001
        out["intraday_checks"] = {"error": repr(ex)}
    try:
        out["letf_checks"] = test_letf(P)
    except Exception as ex:  # noqa: BLE001
        out["letf_checks"] = {"error": repr(ex)}
    allst = {**vv_st["U20"], **{k + "_U10": v for k, v in vv_st["U10"].items()}, **on_st, **ca_st}
    make_figures(allst, out["yearly_couplings"], ca)
    # compact summary table of every strategy (validation + design + recent, gross/net)
    summ = {}
    for k, s in allst.items():
        per = PERIODS_OPEN if (k in on_st) else PERIODS
        row = {}
        for pn, (a, b) in per.items():
            x = s.stats(a, b)
            if x:
                row[pn] = {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in x.items()
                           if kk in ("sharpe_gross", "sharpe_net", "t_nw_gross", "mean_ann_pct", "turnover", "breakeven_bps",
                                     "alpha_ann_pct", "alpha_t", "max_dd_net_pct", "share_first3_days_of_month")}
        summ[k] = row
    out["strategy_summary"] = summ
    out["n_variants_tried"] = N_VARIANTS
    out["runtime_s"] = time.time() - T0
    core.save_json(out, NAME)
    log("saved", core.RESULTS / f"{NAME}.json", "variants", N_VARIANTS)
    return out


if __name__ == "__main__":
    main()
