"""N6_overnight_intraday_channels: two channels, night (close -> open) and day (open -> close).

Physics framing.  Each trading day is split into two "channels": the NIGHT  on_t = adj_open_t / adjclose_{t-1} - 1
and the DAY  id_t = close_t / open_t - 1, with (1+on_t)(1+id_t) = 1 + r_t exactly.  The interleaved sequence
... on_t, id_t, on_{t+1}, id_{t+1} ... is a period-2 (cyclostationary) process.  Its half-step propagators are
G_ND = corr(on_t, id_t) (night -> following day) and G_DN = corr(id_t, on_{t+1}) (day -> following night).  Time
reversal swaps them, so the night/day detailed-balance condition is G_ND = G_DN; the Gaussian entropy production per
day of the half-step chain is EP_half = KL(rho_ND||rho_DN) + KL(rho_DN||rho_ND) ~ (G_ND - G_DN)^2 and the matching
antisymmetric (lead-lag) Sharpe bound is sqrt(EP/2) = |G_ND - G_DN| / sqrt(2) per day.  We also report the whitened
2x2 daily lag-1 matrix of X_t = (on_t, id_t) (diagrams.gaussian_entropy_production, cross-fitted).

Parts (all hyper-parameters fixed a priori, before looking at validation data):
 (1) time series: overnight-only (buy at the close auction, sell at the open auction; 2 trades per day) and
     intraday-only holding of SPY QQQ IWM DIA, 11 sector SPDRs, TQQQ (UPRO, SQQQ for comparison) and 8 mega-caps.
     Overnight holding pays the financing (RF is charged to the night, when interest accrues); intraday holding does
     not.  Costs: one-way, upper end of the stated range (lower end also reported).  Design <= 2007,
     validation 2008-2026, recent 2015-2026.  Placebo: sign-flip permutation of (on, id) within each day.
 (2) cross-section: sector SPDRs, SPDRs + industry ETFs, and the 38 liquid stocks (2008+ because Yahoo opens are
     unreliable for many stocks before ~2008; past-only liquidity screen).  Signals at the close of day f (21-day =
     one month, fixed a priori): ON21 = sum log(1+on) (persistence: long high), ID21 reversal (long low), TOW = ON21 -
     ID21; baselines REV21 = -(ON21+ID21) and MOM 12-1.  Formation on the trading day BEFORE the rebalance day, trade
     at the rebalance-day close (one-day implementation lag), monthly and weekly rebalancing, buy-and-hold drift inside
     the holding period, costs on traded notional + borrow on shorts.  Placebo: cross-sectional signal permutations.
 (3) two-channel propagator: half-step couplings, 2x2 lag-1 matrix, EP; raw and EWMA-vol-scaled (lambda 0.94);
     pooled daily cross-products with NW t; translated into pre-registered trading rules (day->night reversal of
     Boyarchenko-Larsen-Whelan 2023, night->day) whose sign is fixed on the design period.
 (4) leveraged ETFs: is the overnight / intraday split of TQQQ (and other LETFs) consistent with L x underlying?
     overnight: on_L vs L*on_U;  intraday: id_L vs L_eff*id_U with L_eff = L(1+on_U)/(1+L on_U) (the exposure after the
     overnight move); where do fees + financing accrue (night vs day)?
 (5) hourly checks (2024-02 .. 2026-12, exploratory): interior boundaries (10:30 / 15:30) for the half-step couplings,
     feasible (15:30) signal for the day->night rule, and a 24h-asset placebo (BTC split on the New York clock).

Run: cd research/feynman_alpha && nice -n 10 timeout 1800 python3 experiments/N6_overnight_intraday_channels.py
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402
from data_terms import private_figure  # noqa: E402
import diagrams  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
EXP = "N6_overnight_intraday_channels"
CACHE = ROOT / "data" / "cache_N6"
CACHE.mkdir(exist_ok=True)
RES = core.RESULTS
T0 = time.time()
SEED = 20261230
RNG = np.random.default_rng(SEED)

PERIODS = {"full": (None, None), "design": (None, "2007-12-31"), "validation": ("2008-01-01", "2026-12-31"),
           "recent": ("2015-01-01", "2026-12-31"), "post2020": ("2020-01-01", "2026-12-31"),
           "letf_design": ("2010-01-01", "2016-12-31"), "letf_validation": ("2017-01-01", "2026-12-31")}
FCOLS = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]
EWMA_LAMBDA = 0.94          # RiskMetrics, a priori
LOOKBACK = 21               # one month, a priori (Lou-Polk-Skouras use the past month)
SEASON = 63                 # trading days of history before an asset enters a cross-section
STOCK_TS_START = "2001-06-01"   # Nasdaq decimalisation completed 2001-04; Yahoo opens unreliable before
STOCK_XS_START = "2008-01-01"   # NYSE stocks: Yahoo open == previous close on 10-17% of days until 2007
LIQ_MIN = 20e6              # past-only liquidity screen for the stock cross-section ($ median daily volume, 63d)
N_PERM = 200
VARIANTS: list[str] = []


def var(name: str):
    VARIANTS.append(name)


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def clean(o):
    """Make an object JSON-friendly (NaN -> None, numpy -> python)."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    return o


# ============================================================================= data
def build_returns():
    """Own-calendar total and price returns, overnight / intraday split, for every US-listed ticker."""
    f = CACHE / "returns.pkl"
    if f.exists():
        return pd.read_pickle(f)
    op, cl, adj, vo = [core.load(f"y3_daily_{k}") for k in ("open", "close", "adjclose", "volume")]
    meta = pd.read_csv(core.CLEAN / "y3_meta.csv", index_col=0)
    cal = adj["SPY"].dropna().index      # NYSE trading days 1993-01-29 .. 2026-12-30
    us = [t for t in adj.columns if t in meta.index and meta.loc[t, "category"] != "crypto"
          and not t.endswith(".L") and not t.startswith("^") and "=" not in t and t != "DX-Y.NYB"]
    fields = {k: {} for k in ("r", "on", "id", "r_px", "on_px", "dv", "eqprev")}
    for t in us:
        a, c, o = adj[t], cl[t], op[t]
        ok = (a > 0) & (c > 0) & (o > 0)
        a, c, o = a[ok], c[ok], o[ok]
        if len(a) < 30:
            continue
        fac = a / c
        aprev, cprev = a.shift(1), c.shift(1)
        r = a / aprev - 1
        on = o * fac / aprev - 1
        idr = c / o - 1
        bad = ~((r > -0.95) & (r < 3) & (on > -0.95) & (on < 3) & (idr > -0.95) & (idr < 3))
        fields["r"][t] = r.where(~bad)
        fields["on"][t] = on.where(~bad)
        fields["id"][t] = idr.where(~bad)
        fields["r_px"][t] = (c / cprev - 1).where(~bad)
        fields["on_px"][t] = (o / cprev - 1).where(~bad)
        fields["dv"][t] = c * vo[t].reindex(c.index)
        fields["eqprev"][t] = (o == cprev).astype(float)
    out = {k: pd.DataFrame(v).reindex(cal) for k, v in fields.items()}
    out["cal"] = cal
    # daily RF: French monthly RF spread over the month's NYSE days (French daily RF is rounded to 0.01%/day);
    # after the French file ends, the previous day's 13-week T-bill yield (^IRX) / 252.
    fm = core.factors("m")["RF"].copy()
    fm.index = fm.index.to_period("M")
    per = cal.to_period("M")
    ndays = pd.Series(per).value_counts()
    rf = pd.Series(fm.reindex(per).values / ndays.reindex(per).values, index=cal)
    irx = core.load("y3_daily_close")["^IRX"].reindex(cal).ffill().shift(1) / 100.0 / 252.0
    out["rf"] = rf.fillna(irx)
    out["meta"] = meta
    pd.to_pickle(out, f)
    return out


def sl(x, period):
    a, b = PERIODS[period] if isinstance(period, str) else period
    return x.loc[a:b]


def stats(x: pd.Series, ff: bool = True) -> dict | None:
    x = x.dropna()
    if len(x) < 100:
        return None
    mu, sd = x.mean() * 252, x.std() * np.sqrt(252)
    cum = (1 + x).cumprod()
    out = {"start": str(x.index.min().date()), "end": str(x.index.max().date()), "n": int(len(x)),
           "mean_ann": mu, "vol_ann": sd, "sharpe": mu / sd if sd > 0 else np.nan, "t_nw": core.nw_tstat(x),
           "max_dd": float((cum / cum.cummax() - 1).min())}
    if ff:
        a = core.factor_alpha(x, "d")
        out["alpha_ann"] = a.get("alpha_ann")
        out["alpha_t"] = a.get("alpha_t")
        out["beta_mkt"] = a.get("betas", {}).get("MKT") if "betas" in a else None
    return out


def ols_hac(y: pd.Series, X: pd.DataFrame, ppy=252):
    df = pd.concat([y.rename("y"), X], axis=1, join="inner").dropna()
    if len(df) < 100:
        return {"alpha_ann": np.nan, "alpha_t": np.nan, "n": len(df)}
    lags = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    m = sm.OLS(df["y"], sm.add_constant(df.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"alpha_ann": float(m.params["const"] * ppy), "alpha_t": float(m.tvalues["const"]),
            "betas": {c: round(float(m.params[c]), 3) for c in X.columns}, "r2": float(m.rsquared), "n": int(len(df))}


def ewma_vol(x: pd.Series | pd.DataFrame, lam=EWMA_LAMBDA, min_periods=40):
    """Past-only EWMA volatility: value at t uses data <= t-1."""
    v = (x ** 2).ewm(alpha=1 - lam, min_periods=min_periods, adjust=False, ignore_na=True).mean()
    return np.sqrt(v).shift(1)


def tom_mask(idx: pd.DatetimeIndex, first=3, last=1):
    """Turn-of-month days: last `last` trading day(s) of a month and its first `first` trading days."""
    s = pd.Series(np.arange(len(idx)), index=idx)
    per = idx.to_period("M")
    rank_fwd = s.groupby(per).rank(method="first")
    rank_bwd = s.groupby(per).rank(method="first", ascending=False)
    return ((rank_fwd <= first) | (rank_bwd <= last)).values


def share(x: pd.Series, mask) -> float:
    x = x.dropna()
    m = pd.Series(mask, index=x.index) if not isinstance(mask, pd.Series) else mask.reindex(x.index).fillna(False)
    tot = x.sum()
    return float(x[m.values.astype(bool)].sum() / tot) if tot != 0 else np.nan


# ============================================================================= part 1: time series
P1 = {  # ticker: (one-way cost bp, upper end of the stated range ; lower end)
    "SPY": (1.0, 0.5), "QQQ": (1.0, 0.5), "IWM": (1.0, 0.5), "DIA": (1.0, 0.5),
    **{s: (2.0, 1.0) for s in ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "XLRE", "XLC"]},
    "TQQQ": (3.0, 1.0), "UPRO": (3.0, 1.0), "SQQQ": (3.0, 1.0),
    **{s: (2.0, 1.0) for s in ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA", "AVGO"]},
}
STOCKS8 = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA", "AVGO"]
SPDR = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "XLRE", "XLC"]
IDX4 = ["SPY", "QQQ", "IWM", "DIA"]


def signflip_p(on: pd.Series, idr: pd.Series, n=2000) -> dict:
    """Placebo: randomly swap the two channels within each day; p-value of mean(on - id) (one-sided on > id)."""
    d = (on - idr).dropna().values
    obs = d.mean()
    flips = RNG.choice(np.array([-1.0, 1.0]), size=(n, len(d)))
    null = (flips * d).mean(axis=1)
    return {"obs_mean_diff_ann": obs * 252, "p_one_sided": float((null >= obs).mean()),
            "null_sd_ann": float(null.std() * 252), "z": float(obs / null.std())}


def part1(D):
    log("part 1: time-series overnight / intraday holding")
    r, on, idr, rf = D["r"], D["on"], D["id"], D["rf"]
    fomc = pd.to_datetime(pd.read_csv(core.CLEAN / "fomc_dates.csv")["date"])
    res, series = {}, {}
    basket_defs = {"EW_IDX4": (IDX4, 1.0, 0.5), "EW_SPDR": (SPDR, 2.0, 1.0), "EW_MEGA8": (STOCKS8, 2.0, 1.0)}
    items = list(P1.items()) + [(k, (v[1], v[2])) for k, v in basket_defs.items()]
    for t, (c_hi, c_lo) in items:
        if t in basket_defs:
            mem = basket_defs[t][0]
            start = STOCK_TS_START if t == "EW_MEGA8" else None
            onx = on[mem].loc[start:].mean(axis=1)
            idx_ = idr[mem].loc[start:].mean(axis=1)
            rx = r[mem].loc[start:].mean(axis=1)
            ok = on[mem].loc[start:].notna().sum(axis=1) >= 2
            onx, idx_, rx = onx[ok], idx_[ok], rx[ok]
        else:
            start = STOCK_TS_START if t in STOCKS8 else None
            d = pd.concat([r[t], on[t], idr[t]], axis=1, keys=["r", "on", "id"]).loc[start:].dropna()
            rx, onx, idx_ = d["r"], d["on"], d["id"]
        rfx = rf.reindex(onx.index)
        S = {"BH": rx - rfx, "ON": onx - rfx, "ON_net": onx - rfx - 2 * c_hi / 1e4,
             "ON_net_lo": onx - rfx - 2 * c_lo / 1e4, "ID": idx_, "ID_net": idx_ - 2 * c_hi / 1e4}
        var(f"P1_{t}_ON")
        var(f"P1_{t}_ID")
        series[t] = S
        out = {"cost_bp_one_way": c_hi, "cost_bp_low": c_lo, "periods": {}}
        for p in PERIODS:
            o = {}
            for k, x in S.items():
                st = stats(sl(x, p), ff=(k in ("BH", "ON", "ON_net", "ID")))
                if st is not None:
                    o[k] = st
            if not o:
                continue
            on_p = sl(S["ON"], p)
            o["breakeven_bp_one_way"] = float(on_p.mean() / 2 * 1e4) if len(on_p) else np.nan
            o["breakeven_bp_ID"] = float(sl(S["ID"], p).mean() / 2 * 1e4) if len(on_p) else np.nan
            o["inc_ON_net_vs_BH"] = ols_hac(sl(S["ON_net"], p), sl(S["BH"], p).to_frame("BH"))
            F = core.factors("d")[FCOLS]
            o["inc_ON_net_vs_BH_FF7"] = ols_hac(sl(S["ON_net"], p), pd.concat([sl(S["BH"], p).rename("BH"), F], axis=1))
            o["overnight_share_of_raw_return"] = float(sl(onx, p).sum() / (sl(onx, p).sum() + sl(idx_, p).sum()))
            out["periods"][p] = o
        x = S["ON"]
        idx = x.index
        out["shares_full"] = {"monday": share(x, idx.dayofweek == 0), "tom_last1_first3": share(x, tom_mask(idx)),
                              "fomc_day": share(x, idx.isin(fomc)), "frac_days_monday": float((idx.dayofweek == 0).mean()),
                              "frac_days_tom": float(tom_mask(idx).mean())}
        xv = sl(x, "validation")
        out["shares_validation"] = {"monday": share(xv, xv.index.dayofweek == 0), "tom_last1_first3": share(xv, tom_mask(xv.index)),
                                    "fomc_day": share(xv, xv.index.isin(fomc))}
        if t in IDX4 + ["EW_IDX4", "TQQQ", "EW_SPDR", "EW_MEGA8"]:
            out["placebo_signflip_full"] = signflip_p(onx, idx_)
            out["placebo_signflip_validation"] = signflip_p(sl(onx, "validation"), sl(idx_, "validation"))
            out["placebo_signflip_recent"] = signflip_p(sl(onx, "recent"), sl(idx_, "recent"))
        # calendar-year means (for the figure / survival check)
        yr = pd.DataFrame({"on": onx, "id": idx_}).groupby(onx.index.year).sum()
        out["yearly_sum_on_id"] = {int(k): [float(v.on), float(v.id)] for k, v in yr.iterrows()}
        res[t] = out
    # Sharpe-difference test ON_net vs BH for the index ETFs (moving-block bootstrap, 21-day blocks)
    for t in IDX4 + ["EW_IDX4"]:
        for p in ("validation", "recent"):
            a, b = sl(series[t]["ON_net"], p), sl(series[t]["BH"], p)
            dfab = pd.concat([a, b], axis=1).dropna().values
            n, B, L = len(dfab), 300, 21
            nb = n // L
            diffs = []
            for _ in range(B):
                st_ = RNG.integers(0, n - L, size=nb)
                ix = (st_[:, None] + np.arange(L)[None, :]).ravel()
                s_ = dfab[ix]
                sr = s_.mean(0) / s_.std(0) * np.sqrt(252)
                diffs.append(sr[0] - sr[1])
            sr0 = dfab.mean(0) / dfab.std(0) * np.sqrt(252)
            res[t]["periods"][p]["sharpe_diff_ON_net_minus_BH"] = {"diff": float(sr0[0] - sr0[1]),
                                                                   "boot_se": float(np.std(diffs)),
                                                                   "p_le0": float((np.array(diffs) <= 0).mean())}
    return res, series


# ============================================================================= part 2: cross-section
def rebal_dates(idx: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    s = pd.Series(idx, index=idx)
    key = idx.to_period("M") if freq == "M" else idx.to_period("W-FRI")
    return pd.DatetimeIndex(s.groupby(key).max().values)


def ls_backtest(S: pd.DataFrame, R: pd.DataFrame, ON: pd.DataFrame, ID: pd.DataFrame, freq: str,
                cost: pd.Series, borrow: pd.Series, lag: int = 1, min_assets: int = 5, weights: pd.DataFrame | None = None):
    """Rank long-short ($1 / $1) formed on signal S at the close of the trading day before each rebalance date
    (lag=1), traded at the rebalance-date close, held with drift until the next rebalance close.
    Returns daily gross / net P&L (relative to the $1/$1 book set at the rebalance), its overnight / intraday split,
    target weights at rebalance dates, turnover per rebalance and per-period asset returns (for placebos)."""
    idx = R.index
    rd = rebal_dates(idx, freq)
    Sx = S.shift(lag) if lag else S
    if weights is None:
        W = core.cs_rank_weights(Sx.loc[rd], min_assets=min_assets)
    else:
        W = weights.loc[rd]
    W = W.dropna(how="all")
    W = W.fillna(0.0)
    rd = W.index
    Rf = R.fillna(0.0)
    P = (1 + Rf).cumprod()
    is_reb = pd.Series(idx.isin(rd), index=idx)
    Wk = W.reindex(idx).ffill().shift(1)          # W.reindex is NaN off rebalance dates
    Pb = P.copy()
    Pb[~is_reb.values] = np.nan
    Pbase = Pb.ffill().shift(1)
    G_prev = P.shift(1) / Pbase          # growth since the last rebalance close, up to t-1
    pos = Wk * G_prev                    # $ position at the start of day t
    pnl = (pos * Rf).sum(axis=1, min_count=1)
    pnl_on = (pos * ON.reindex(idx).fillna(0.0)).sum(axis=1, min_count=1)
    pnl_id = (pos * (1 + ON.reindex(idx).fillna(0.0)) * ID.reindex(idx).fillna(0.0)).sum(axis=1, min_count=1)
    active = Wk.notna().any(axis=1) & (Wk.abs().sum(axis=1) > 0)
    pnl, pnl_on, pnl_id = pnl[active], pnl_on[active], pnl_id[active]
    # turnover at each rebalance: |w_new - w_drifted_old|
    drifted = (Wk * P / Pbase).reindex(rd).fillna(0.0)   # value at the rebalance close of the old book
    trades = (W - drifted).abs()
    trades.iloc[0] = W.iloc[0].abs()
    to = trades.sum(axis=1)
    tcost = (trades * cost.reindex(W.columns).fillna(cost.max()).values[None, :] / 1e4).sum(axis=1)
    short_notional = (-pos.clip(upper=0)).mul(borrow.reindex(pos.columns).fillna(borrow.max()).values[None, :] / 252.0)
    bcost = short_notional.sum(axis=1)[active]
    cost_d = pd.Series(0.0, index=pnl.index)
    tc = tcost.reindex(pnl.index).fillna(0.0)     # trade at the rebalance close: charged on that day
    cost_d = cost_d + tc + bcost.reindex(pnl.index).fillna(0.0)
    net = pnl - cost_d
    # per-holding-period asset returns (for fast permutation placebos)
    Pr = P.reindex(rd)
    per_ret = (Pr.shift(-1) / Pr - 1)
    return {"gross": pnl, "net": net, "on": pnl_on, "id": pnl_id, "W": W, "turnover": to, "per_ret": per_ret,
            "rd": rd}


def xs_eval(bt, base_returns: dict, label: str):
    out = {"periods": {}}
    for p in ("full", "design", "validation", "recent", "post2020"):
        g, n = sl(bt["gross"], p), sl(bt["net"], p)
        if len(g) < 150:
            continue
        o = {"gross": stats(g), "net": stats(n, ff=False)}
        to = sl(bt["turnover"], p)
        o["turnover_per_rebalance"] = float(to.mean())
        n_reb_per_year = len(to) / max((g.index.max() - g.index.min()).days / 365.25, 1e-9)
        o["rebalances_per_year"] = float(n_reb_per_year)
        o["breakeven_bp"] = float(g.mean() * 252 / (to.mean() * n_reb_per_year) * 1e4) if to.mean() > 0 else np.nan
        o["share_pnl_overnight"] = float(sl(bt["on"], p).sum() / g.sum()) if g.sum() != 0 else np.nan
        o["sharpe_on_component"] = float(sl(bt["on"], p).mean() / sl(bt["on"], p).std() * np.sqrt(252))
        o["sharpe_id_component"] = float(sl(bt["id"], p).mean() / sl(bt["id"], p).std() * np.sqrt(252))
        rk = pd.Series(np.arange(len(g.index)), index=g.index).groupby(g.index.to_period("M")).rank(method="first")
        o["share_pnl_first3_days_of_month"] = share(g, (rk <= 3).values)
        if base_returns:
            X = pd.concat([v.rename(k) for k, v in base_returns.items()] + [core.factors("d")[FCOLS]], axis=1)
            o["incremental_vs_baselines_FF7"] = ols_hac(g, X)
        out["periods"][p] = o
    return out


def perm_placebo(S: pd.DataFrame, per_ret: pd.DataFrame, rd, lag: int, period, min_assets=5, n=N_PERM):
    """Permute the signal across the eligible assets at every rebalance; Sharpe of per-period LS returns."""
    Sx = (S.shift(lag) if lag else S).loc[rd]
    pr = per_ret.loc[rd]
    a, b = PERIODS[period]
    keep = (pr.index >= pd.Timestamp(a or "1900")) & (pr.index <= pd.Timestamp(b or "2100"))
    Sx, pr = Sx[keep], pr[keep]
    sv, rv = Sx.values, pr.values

    def ls_ret(sig):
        out = np.full(len(sig), np.nan)
        for i in range(len(sig)):
            m = np.isfinite(sig[i]) & np.isfinite(rv[i])
            if m.sum() < min_assets:
                continue
            rk = np.argsort(np.argsort(sig[i][m])).astype(float)
            w = rk - rk.mean()
            w = w / (np.abs(w).sum() / 2)
            out[i] = (w * rv[i][m]).sum()
        return out

    def sr(x):
        x = x[np.isfinite(x)]
        return x.mean() / x.std() if len(x) > 5 and x.std() > 0 else np.nan

    obs = sr(ls_ret(sv))
    null = []
    for _ in range(n):
        sp = sv.copy()
        for i in range(len(sp)):
            m = np.isfinite(sp[i])
            sp[i, m] = RNG.permutation(sp[i, m])
        null.append(sr(ls_ret(sp)))
    null = np.array(null)
    return {"obs_period_sharpe": float(obs), "null_mean": float(np.nanmean(null)), "null_sd": float(np.nanstd(null)),
            "p_value_one_sided": float(np.nanmean(null >= obs))}


INDUSTRY = ["SMH", "SOXX", "IGV", "KRE", "KBE", "XBI", "IBB", "XOP", "OIH", "XRT", "ITB", "XHB", "ITA", "GDX", "GDXJ"]
STOCKS38 = ["TSLA", "NVDA", "AAPL", "AMZN", "MSFT", "GOOGL", "META", "COIN", "MSTR", "PLTR", "AMD", "NFLX", "AVGO",
            "SMCI", "MU", "TSM", "INTC", "ARM", "HOOD", "CRWD", "SHOP", "UBER", "BA", "JPM", "XOM", "BRK-B", "LLY",
            "UNH", "WMT", "COST", "ORCL", "ADBE", "CRM", "QCOM", "TXN", "MARA", "RIOT", "CLSK"]
MEGA = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "AVGO", "TSLA", "BRK-B", "JPM", "XOM", "LLY", "UNH", "WMT",
        "COST", "ORCL", "ADBE", "CRM", "QCOM", "TXN", "NFLX", "AMD", "INTC", "MU", "TSM", "BA"]


def part2(D):
    log("part 2: cross-sectional overnight / intraday sorts")
    r, on, idr, dv = D["r"], D["on"], D["id"], D["dv"]
    lon, lid = np.log1p(on), np.log1p(idr)
    universes = {
        "SPDR": (SPDR, None),
        "SPDR_IND": (SPDR + INDUSTRY, None),
        "SPDR_IND_exGold": (SPDR + [x for x in INDUSTRY if x not in ("GDX", "GDXJ")], None),
        "STK38": (STOCKS38, STOCK_XS_START),
    }
    res, keep_series = {}, {}
    for uname, (tk, start) in universes.items():
        R = r[tk].loc[start:]
        ON, ID = on[tk].loc[start:], idr[tk].loc[start:]
        LON, LID = lon[tk].loc[start:], lid[tk].loc[start:]
        hist = R.notna().rolling(SEASON).sum()
        elig = (hist >= SEASON - 3) & (LON.notna().rolling(LOOKBACK).sum() >= LOOKBACK - 1)
        if uname == "STK38":
            med_dv = dv[tk].loc[start:].rolling(63, min_periods=40).median()
            elig = elig & (med_dv >= LIQ_MIN) & (R.notna().rolling(252).sum() >= 240)
        on21 = LON.rolling(LOOKBACK, min_periods=LOOKBACK - 1).sum()
        id21 = LID.rolling(LOOKBACK, min_periods=LOOKBACK - 1).sum()
        lr = np.log1p(R)
        mom = lr.rolling(231, min_periods=200).sum().shift(21)   # 12-1 momentum (t-252 .. t-21)
        sigs = {"ON21_persist": on21, "ID21_reversal": -id21, "TOW_on_minus_id": on21 - id21,
                "REV21_baseline": -(on21 + id21), "MOM12_1_baseline": mom}
        sigs = {k: v.where(elig) for k, v in sigs.items()}
        if uname.startswith("SPDR"):
            cost = pd.Series({t: (2.0 if t in SPDR else 5.0) for t in tk})
            borrow = pd.Series({t: (0.005 if t in SPDR else 0.01) for t in tk})
        else:
            cost = pd.Series({t: (2.0 if t in MEGA else 5.0) for t in tk})
            borrow = pd.Series({t: (0.003 if t in MEGA else 0.03) for t in tk})
        res[uname] = {"tickers": tk, "start": start}
        for freq in ("M", "W"):
            bts = {}
            for sname, S in sigs.items():
                bts[sname] = ls_backtest(S, R, ON, ID, freq, cost, borrow, lag=1)
                var(f"P2_{uname}_{sname}_{freq}")
            base = {"REV21": bts["REV21_baseline"]["gross"], "MOM": bts["MOM12_1_baseline"]["gross"]}
            for sname, bt in bts.items():
                b = base if not sname.endswith("baseline") else {}
                ev = xs_eval(bt, b, sname)
                if sname in ("ON21_persist", "ID21_reversal", "TOW_on_minus_id") and uname in ("SPDR", "SPDR_IND", "STK38"):
                    p0 = "validation"
                    ev["placebo_perm_validation"] = perm_placebo(sigs[sname], bt["per_ret"], bt["rd"], 1, p0,
                                                                 n=N_PERM if freq == "M" else 100)
                res[uname][f"{sname}_{freq}"] = ev
                keep_series[f"{uname}_{sname}_{freq}"] = bt["net"]
            # no-lag variant (signal at the same close; infeasible in practice, shows the cost of the lag)
            for sname in ("ON21_persist", "ID21_reversal"):
                bt0 = ls_backtest(sigs[sname], R, ON, ID, freq, cost, borrow, lag=0)
                var(f"P2_{uname}_{sname}_{freq}_lag0")
                res[uname][f"{sname}_{freq}_lag0"] = {p: stats(sl(bt0["gross"], p), ff=False)
                                                      for p in ("validation", "recent")}
        log(f"  {uname} done")
    return res, keep_series


# ============================================================================= part 2b: persistence executed in the channel
def part2b(D):
    """The tug of war (part 2) says the past-month overnight return predicts the NEXT overnight returns (within-channel
    persistence) but the opposite intraday.  An overnight-only book trades its whole position twice a day anyway, so
    choosing WHICH names to hold overnight is free.  Rule (signal fixed a priori: ON21 = 21-day sum of log(1+on)
    through the open of day t, known before the close of t):
      TOP_ON : buy the top tercile by ON21 at the close of t, sell at the open of t+1 (equal weight, daily membership)
      EW_ON  : the same for all eligible names (baseline = part-1 strategy on the basket)
      BOT_ID : buy the bottom tercile at the open of t+1, sell at its close (the other side of the tug of war)
      ROT    : TOP_ON + BOT_ID, always invested (4 one-way trades per day)
      TOP_ON_lag1 : signal one day older (robustness)
    Costs: 2 one-way trades per day at each member's cost (4 for ROT); RF charged to overnight holdings.
    Placebo: random terciles (signal permuted across eligible names every day), p-value of the validation mean of
    TOP_ON - EW_ON."""
    log("part 2b: overnight-channel persistence executed overnight (top tercile by ON21)")
    r, on, idr, rf, dv = D["r"], D["on"], D["id"], D["rf"], D["dv"]
    lon = np.log1p(on)
    univ = {
        "SPDR": (SPDR, None, False),
        "SPDR_IND": (SPDR + INDUSTRY, None, False),
        "ETF_ALL": (IDX4 + SPDR + INDUSTRY, None, False),
        "ETF_ALL_exGold": (IDX4 + SPDR + [x for x in INDUSTRY if x not in ("GDX", "GDXJ")], None, False),
        "STK38": (STOCKS38, STOCK_XS_START, True),
        "MEGA8": (STOCKS8, STOCK_XS_START, False),
    }
    res, series = {}, {}
    for uname, (tk, start, liq) in univ.items():
        ON, ID, R = on[tk].loc[start:], idr[tk].loc[start:], r[tk].loc[start:]
        on21 = lon[tk].loc[start:].rolling(LOOKBACK, min_periods=LOOKBACK - 1).sum()
        elig = (R.notna().rolling(SEASON).sum() >= SEASON - 3) & on21.notna()
        if liq:
            med = dv[tk].loc[start:].rolling(63, min_periods=40).median()
            elig &= (med >= LIQ_MIN) & (R.notna().rolling(252).sum() >= 240)
        if uname.startswith("SPDR") or uname.startswith("ETF_ALL"):   # ETF universes: 1/2/5 bp by type
            cost = pd.Series({t: (1.0 if t in IDX4 else 2.0 if t in SPDR else 5.0) for t in tk})
        else:
            cost = pd.Series({t: (2.0 if t in MEGA else 5.0) for t in tk})
        cvec = cost.reindex(tk).values[None, :] / 1e4
        rfx = rf.reindex(ON.index)

        def books(S):
            rk = S.rank(axis=1, pct=True)
            ok = S.notna().sum(axis=1) >= 6
            top, bot, allm = (rk > 2 / 3), (rk <= 1 / 3), S.notna()
            out = {}
            for nm, m in (("TOP", top), ("BOT", bot), ("EW", allm)):
                m = m & ok.values[:, None]
                w = m.astype(float).div(m.sum(axis=1).replace(0, np.nan), axis=0)       # weights set at close t
                wl = w.shift(1)                                                          # held overnight into t+1
                g_on = (wl * ON).sum(axis=1, min_count=1) - rfx * wl.sum(axis=1)
                c_on = 2 * (wl * cvec).sum(axis=1, min_count=1)
                g_id = (wl * ID).sum(axis=1, min_count=1)                                # held intraday on t+1
                out[nm] = (g_on.where(wl.sum(axis=1) > 0), c_on.where(wl.sum(axis=1) > 0),
                           g_id.where(wl.sum(axis=1) > 0), c_on.where(wl.sum(axis=1) > 0))
            return out

        S = on21.where(elig)
        B = books(S)
        B1 = books(S.shift(1))
        strat = {
            "TOP_ON": (B["TOP"][0], B["TOP"][0] - B["TOP"][1]),
            "EW_ON": (B["EW"][0], B["EW"][0] - B["EW"][1]),
            "BOT_ON": (B["BOT"][0], B["BOT"][0] - B["BOT"][1]),
            "BOT_ID": (B["BOT"][2], B["BOT"][2] - B["BOT"][3]),
            "TOP_ID": (B["TOP"][2], B["TOP"][2] - B["TOP"][3]),
            "EW_ID": (B["EW"][2], B["EW"][2] - B["EW"][3]),
            "ROT": (B["TOP"][0] + B["BOT"][2], B["TOP"][0] + B["BOT"][2] - B["TOP"][1] - B["BOT"][3]),
            "TOP_ON_lag1": (B1["TOP"][0], B1["TOP"][0] - B1["TOP"][1]),
        }
        ew_bh = (R.where(elig.shift(1).fillna(False)).mean(axis=1) - rfx)   # buy-and-hold EW of eligible names
        strat["BH_EW"] = (ew_bh, ew_bh)
        for k in strat:
            var(f"P2b_{uname}_{k}")
        o = {"tickers": tk, "start": start, "cost_bp": cost.to_dict(), "periods": {}}
        F = core.factors("d")[FCOLS]
        for p in ("full", "design", "validation", "recent", "post2020"):
            op_ = {}
            for k, (g, n) in strat.items():
                gs = stats(sl(g, p))
                if gs is None:
                    continue
                op_[k] = {"gross": gs, "net": stats(sl(n, p), ff=False)}
            if not op_:
                continue
            g_top, n_top = sl(strat["TOP_ON"][0], p), sl(strat["TOP_ON"][1], p)
            if len(g_top) > 100:
                op_["TOP_ON_breakeven_bp"] = float(g_top.mean() / 2 * 1e4)
                # spanning test against what an investor can hold without the signal: buy-and-hold of the same names
                op_["TOP_ON_net_incremental_vs_BH_FF7"] = ols_hac(n_top, pd.concat([sl(ew_bh, p).rename("BH_EW"), F], axis=1))
                X = pd.concat([sl(strat["EW_ON"][1], p).rename("EW_ON_net"), sl(ew_bh, p).rename("BH_EW"), F], axis=1)
                op_["TOP_ON_net_incremental_vs_EWON_BH_FF7"] = ols_hac(n_top, X)
                d_ = (sl(strat["TOP_ON"][0], p) - sl(strat["EW_ON"][0], p)).dropna()
                op_["TOP_minus_EW_ON"] = {"mean_ann": float(d_.mean() * 252), "t_nw": core.nw_tstat(d_),
                                          "sharpe": float(d_.mean() / d_.std() * np.sqrt(252))}
                rk = pd.Series(np.arange(len(d_)), index=d_.index).groupby(d_.index.to_period("M")).rank(method="first")
                op_["TOP_minus_EW_share_first3_days"] = share(d_, (rk <= 3).values)
            o["periods"][p] = op_
        # placebo: random terciles
        a_, b_ = PERIODS["validation"]
        Sv = S.loc[a_:b_]
        ONv = ON.loc[a_:b_]
        mask = Sv.notna().values
        onv = ONv.shift(-1).values                    # overnight realised at t+1 for membership set at t
        obs_d = (sl(strat["TOP_ON"][0], "validation") - sl(strat["EW_ON"][0], "validation")).mean()
        null = []
        for _ in range(N_PERM):
            u = RNG.random(mask.shape)
            u[~mask] = np.nan
            rku = pd.DataFrame(u).rank(axis=1, pct=True).values
            top = (rku > 2 / 3)
            ew = mask
            with np.errstate(invalid="ignore"):
                tr = np.nansum(np.where(top, onv, 0), axis=1) / np.maximum(top.sum(axis=1), 1)
                er = np.nansum(np.where(ew, onv, 0), axis=1) / np.maximum(ew.sum(axis=1), 1)
            ok_ = (mask.sum(axis=1) >= 6) & np.isfinite(onv).any(axis=1)
            null.append(np.nanmean((tr - er)[ok_]))
        null = np.array(null)
        o["placebo_random_terciles_validation"] = {"obs_mean_diff_ann": float(obs_d * 252),
                                                   "null_mean_ann": float(null.mean() * 252),
                                                   "null_sd_ann": float(null.std() * 252),
                                                   "p_one_sided": float((null >= obs_d).mean())}
        res[uname] = o
        series[uname] = {k: v[1] for k, v in strat.items()}
        log(f"  2b {uname} done")
    return res, series


# ============================================================================= part 3: two-channel propagator
def kl_bvn(r1, r2):
    """KL( N(0,[[1,r1],[r1,1]]) || N(0,[[1,r2],[r2,1]]) )."""
    return 0.5 * ((2 - 2 * r1 * r2) / (1 - r2 ** 2) - 2 + np.log((1 - r2 ** 2) / (1 - r1 ** 2)))


def corr(a, b):
    d = pd.concat([a, b], axis=1).dropna()
    return float(d.iloc[:, 0].corr(d.iloc[:, 1])) if len(d) > 30 else np.nan


def channel_stats(on: pd.Series, idr: pd.Series, scale: bool) -> dict | None:
    d = pd.concat([on, idr], axis=1, keys=["on", "id"]).dropna()
    if len(d) < 250:
        return None
    if scale:
        d = d / ewma_vol(d)
        d = d.dropna()
        d = d.clip(-6, 6)
    o, i = d["on"], d["id"]
    out = {"n": int(len(d)),
           "G_ND": corr(o, i),                      # night -> same day
           "G_DN": corr(i, o.shift(-1)),            # day -> next night
           "G_NN": corr(o, o.shift(-1)),
           "G_DD": corr(i, i.shift(-1)),
           "G_N_D1": corr(o, i.shift(-1)),          # night -> next day (1.5 half-steps)
           "G_D_N2": corr(i, o.shift(-2))}          # day -> night after next (1.5 half-steps)
    out["delta_half"] = out["G_ND"] - out["G_DN"]
    r1, r2 = out["G_ND"], out["G_DN"]
    out["EP_half_per_day"] = float(kl_bvn(r1, r2) + kl_bvn(r2, r1))
    out["SR_anti_half_ann"] = float(np.sqrt(out["EP_half_per_day"] / 2) * np.sqrt(252))
    X = d[["on", "id"]].values
    ep = diagrams.gaussian_entropy_production(X, lag=1, crossfit=True)
    out["vec2_EP_plugin"] = ep["kl_plugin"]
    out["vec2_anti_fro2"] = ep["anti_fro2"]
    out["vec2_anti_fro2_xfit"] = ep["anti_fro2_xfit"]
    out["vec2_SR_anti_ann_xfit"] = float(np.sqrt(max(ep["anti_fro2_xfit"], 0)) * np.sqrt(252))
    Y = np.column_stack([i.shift(1).values, o.values])     # pairing B: (day_{t-1}, night_t)
    Y = Y[np.isfinite(Y).all(1)]
    epb = diagrams.gaussian_entropy_production(Y, lag=1, crossfit=True)
    out["vecB_anti_fro2_xfit"] = epb["anti_fro2_xfit"]
    return out


def block_boot_delta(on, idr, B=300, L=20):
    d = pd.concat([on, idr], axis=1, keys=["on", "id"]).dropna()
    d = (d / ewma_vol(d)).dropna().clip(-6, 6)
    o, i = d["on"].values, d["id"].values
    # products aligned on day t: nd_t = o_t i_t ; dn_t = i_{t-1} o_t
    nd = o[1:] * i[1:]
    dn = i[:-1] * o[1:]
    so, si = o[1:].std(), i[1:].std()
    diff = (nd - dn) / (so * si)
    n = len(diff)
    nb = n // L
    bs = []
    for _ in range(B):
        st = RNG.integers(0, n - L, size=nb)
        ix = (st[:, None] + np.arange(L)[None, :]).ravel()
        bs.append(diff[ix].mean())
    return {"delta_scaled": float(diff.mean()), "boot_se": float(np.std(bs)), "t": float(diff.mean() / np.std(bs))}


def pooled_products(on: pd.DataFrame, idr: pd.DataFrame, start=None, end=None):
    """Daily cross-sectional averages of standardized products; NW t over days (robust to cross-correlation)."""
    zo = (on / ewma_vol(on)).clip(-6, 6)
    zi = (idr / ewma_vol(idr)).clip(-6, 6)
    nd = (zo * zi).mean(axis=1)
    dn = (zi.shift(1) * zo).mean(axis=1)
    nn = (zo.shift(1) * zo).mean(axis=1)
    dd = (zi.shift(1) * zi).mean(axis=1)
    df = pd.DataFrame({"ND": nd, "DN": dn, "NN": nn, "DD": dd}).loc[start:end].dropna()
    df["ND_minus_DN"] = df["ND"] - df["DN"]
    return {k: {"mean": float(df[k].mean()), "t_nw": core.nw_tstat(df[k])} for k in df.columns} | {"n_days": int(len(df))}


def part3(D):
    log("part 3: two-channel propagator / entropy production")
    on, idr, rf = D["on"], D["id"], D["rf"]
    assets = {"index": ["SPY", "QQQ", "IWM", "DIA", "MDY", "IJR", "RSP"], "spdr": SPDR, "industry": INDUSTRY,
              "stocks": STOCKS38, "other": ["TLT", "GLD", "EEM", "EFA"]}
    res = {"per_asset": {}, "pooled": {}, "bootstrap": {}, "strategies": {}}
    for grp, tks in assets.items():
        for t in tks:
            if t not in on.columns:
                continue
            start = STOCK_XS_START if grp == "stocks" else None
            o, i = on[t].loc[start:], idr[t].loc[start:]
            rr = {}
            for p in ("full", "design", "validation", "recent"):
                for sc in (False, True):
                    st = channel_stats(sl(o, p), sl(i, p), scale=sc)
                    if st is not None:
                        rr[f"{p}_{'vs' if sc else 'raw'}"] = st
            res["per_asset"][t] = {"group": grp, **rr}
    var("P3_channel_stats_all_assets")
    for t in ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE"]:
        res["bootstrap"][t] = {p: block_boot_delta(sl(on[t], p), sl(idr[t], p)) for p in ("design", "validation", "recent")}
    for grp in ("index", "spdr", "industry", "stocks"):
        tks = [t for t in assets[grp] if t in on.columns]
        start = STOCK_XS_START if grp == "stocks" else None
        res["pooled"][grp] = {p: pooled_products(on[tks].loc[start:], idr[tks].loc[start:], *PERIODS[p])
                              for p in ("full", "design", "validation", "recent")}
    # rolling 2-year couplings for SPY / QQQ / IWM (vol-scaled), for the figure
    roll = {}
    for t in ["SPY", "QQQ", "IWM"]:
        d = pd.concat([on[t], idr[t]], axis=1, keys=["on", "id"]).dropna()
        z = (d / ewma_vol(d)).dropna().clip(-6, 6)
        nd = (z["on"] * z["id"]).rolling(504).mean()
        dn = (z["id"].shift(1) * z["on"]).rolling(504).mean()
        roll[t] = pd.DataFrame({"ND": nd, "DN": dn})
    res["strategies"] = part3_strategies(D)
    return res, roll


def part3_strategies(D):
    """Pre-registered time-series rules from the half-step couplings.
    DN_cond   : long overnight (close t -> open t+1) only after a negative day channel id_t < 0  (BLW 2023 direction)
    DN_lin    : overnight position -clip(z_id_t, -2, 2)/2 (pure timing, no unconditional overnight exposure)
    ND_lin    : day position s*clip(z_on_t, -2, 2)/2, s = sign of the design-period G_ND of that instrument
    *_lag1    : the same with the signal of the previous day (strictly feasible on daily data; different propagator)
    Signal timing caveat: DN uses the 16:00 close in id_t to trade at the same close (MOC orders are due 15:50-15:55);
    ND uses the open print to trade at the open.  The hourly section measures how much a feasible signal loses.
    Costs: 2 trades per unit of |position| per day at the instrument's one-way cost; RF charged to overnight longs."""
    on, idr, rf = D["on"], D["id"], D["rf"]
    out = {}
    tks = {"SPY": 1.0, "QQQ": 1.0, "IWM": 1.0, "DIA": 1.0, "TQQQ": 3.0}
    for t, c in tks.items():
        d = pd.concat([on[t], idr[t], rf], axis=1, keys=["on", "id", "rf"]).dropna()
        z_id = (d["id"] / ewma_vol(d["id"])).clip(-2, 2)
        z_on = (d["on"] / ewma_vol(d["on"])).clip(-2, 2)
        nxt_on = d["on"].shift(-1)
        nxt_rf = d["rf"].shift(-1)
        rules = {}
        # positions decided at close t, P&L realised at open t+1 (labelled t+1)
        w_cond = (d["id"] < 0).astype(float)
        w_cond_pos = (d["id"] >= 0).astype(float)
        w_lin = -z_id / 2
        for nm, w in [("DN_cond", w_cond), ("DN_cond_after_up_placebo", w_cond_pos), ("DN_lin", w_lin),
                      ("DN_cond_lag1", w_cond.shift(1)), ("DN_lin_lag1", w_lin.shift(1)), ("ON_always", w_cond * 0 + 1)]:
            # position w_t set at the close of t, P&L realised at the open of t+1 and labelled t+1;
            # excess-return convention: longs pay RF overnight, shorts earn it (SPY borrow ~0.3%/yr ignored)
            wl = w.shift(1)
            g = (wl * (d["on"] - d["rf"])).dropna()
            netx = g - (2 * c / 1e4) * wl.abs().reindex(g.index)
            rules[nm] = (g, netx, wl)
        # exploratory (chosen after seeing the 2008-2026 couplings: G_DD, G_NN < 0 pooled) within-channel reversals:
        # DD_rev: day position at the open of t+1 = -clip(z_id_t)/2 (id_t known at the close of t: fully feasible)
        # NN_rev: overnight position at the close of t = -clip(z_on_t)/2 (on_t known at the open of t: feasible)
        w_dd = (-z_id / 2).shift(1)                   # applies to the day channel of t+1
        g_dd = (w_dd * d["id"]).dropna()
        rules["DD_rev_exploratory"] = (g_dd, g_dd - (2 * c / 1e4) * w_dd.abs().reindex(g_dd.index), w_dd)
        w_nn = (-z_on / 2).shift(1)                   # set at close t, realised overnight into t+1
        g_nn = (w_nn * (d["on"] - d["rf"])).dropna()
        rules["NN_rev_exploratory"] = (g_nn, g_nn - (2 * c / 1e4) * w_nn.abs().reindex(g_nn.index), w_nn)
        # ND: sign from design period G_ND
        dd = sl(d, "design") if d.index.min() < pd.Timestamp("2007-12-31") else sl(d, ("2010-01-01", "2016-12-31"))
        zz = (dd[["on", "id"]] / ewma_vol(dd[["on", "id"]])).dropna()
        s = float(np.sign(zz["on"].corr(zz["id"])))
        w_nd = s * z_on / 2
        g_nd = (w_nd * d["id"]).dropna()
        rules["ND_lin"] = (g_nd, g_nd - (2 * c / 1e4) * w_nd.abs().reindex(g_nd.index), w_nd)
        o = {"design_sign_G_ND": s}
        for nm, (g, netx, w) in rules.items():
            var(f"P3S_{t}_{nm}")
            oo = {}
            for p in ("full", "design", "validation", "recent"):
                st = stats(sl(g, p))
                if st is None:
                    continue
                stn = stats(sl(netx, p), ff=False)
                wa = sl(w.abs(), p)
                oo[p] = {"gross": st, "net": stn, "avg_abs_position": float(wa.mean()),
                         "breakeven_bp": float(sl(g, p).mean() / (2 * wa.mean()) * 1e4) if wa.mean() > 0 else np.nan}
            o[nm] = oo
        # incremental value of DN_cond over always-long overnight: regress DN_cond net on ON_always net
        a = rules["DN_cond"][1]
        b = rules["ON_always"][1]
        o["DN_cond_minus_half_ON_always_validation"] = ols_hac(sl(a, "validation"), sl(b, "validation").to_frame("ON"))
        # conditional overnight means (descriptive): E[on_{t+1} | id_t < 0] vs >= 0, per period
        cm = {}
        for p in ("design", "validation", "recent"):
            x = sl(pd.DataFrame({"id": d["id"], "on_next": nxt_on - nxt_rf}), p).dropna()
            neg, pos = x.on_next[x.id < 0], x.on_next[x.id >= 0]
            if len(neg) < 30 or len(pos) < 30:
                continue
            se = np.sqrt(neg.var() / len(neg) + pos.var() / len(pos))
            cm[p] = {"on_next_after_neg_bp": neg.mean() * 1e4, "on_next_after_pos_bp": pos.mean() * 1e4,
                     "diff_bp": (neg.mean() - pos.mean()) * 1e4, "t_diff": (neg.mean() - pos.mean()) / se,
                     "frac_neg_days": float((x.id < 0).mean())}
        o["conditional_means"] = cm
        out[t] = o
    return out


# ============================================================================= part 3c: day-channel reversal (exploratory)
LETF_FAMILY = {"SPY": [("UPRO", 3), ("SPXU", -3), ("SSO", 2), ("SDS", -2), ("SPXL", 3), ("SPXS", -3), ("SH", -1)],
               "QQQ": [("TQQQ", 3), ("SQQQ", -3), ("QLD", 2), ("QID", -2), ("PSQ", -1)],
               "IWM": [("TNA", 3), ("TZA", -3), ("UWM", 2), ("TWM", -2), ("RWM", -1)],
               "DIA": [("UDOW", 3), ("SDOW", -3), ("DDM", 2), ("DXD", -2)]}


def part3c(D):
    """DD_rev (chosen AFTER seeing the 2008-2026 G_DD < 0, so exploratory): day position at the open of t+1 =
    -clip(id_t / ewma_vol, -2, 2)/2, closed at the close of t+1; 2 trades x |w| x 1bp.  Checks: subperiods, EW of the
    four index ETFs, overlap with the known close-to-close time-series reversal (position -z(r_t)/2 at the close of t),
    and whether the reversal scales with a leveraged-ETF rebalancing-intensity proxy
    G_t = sum_k |L_k(L_k-1)| DV_k / DV_underlying (63-day median, lagged): id_{t+1} = a + b id_t + c id_t G_t + d G_t."""
    log("part 3c: day-channel reversal (exploratory) and LETF-intensity check")
    on, idr, r, rf, dv = D["on"], D["id"], D["r"], D["rf"], D["dv"]
    F = core.factors("d")[FCOLS]
    out, g_all, n_all = {}, {}, {}
    for t in ["SPY", "QQQ", "IWM", "DIA"]:
        d = pd.concat([on[t], idr[t], r[t], rf], axis=1, keys=["on", "id", "r", "rf"]).dropna()
        z_id = (d["id"] / ewma_vol(d["id"])).clip(-2, 2)
        z_r = (d["r"] / ewma_vol(d["r"])).clip(-2, 2)
        w = (-z_id / 2).shift(1)
        g = (w * d["id"]).dropna()
        n = g - 2e-4 * w.abs().reindex(g.index)
        wc = (-z_r / 2).shift(1)
        gc = (wc * (d["r"] - d["rf"])).dropna()
        g_all[t], n_all[t] = g, n
        o = {"subperiods": {}}
        for a, b in [("1993", "2000"), ("2001", "2007"), ("2008", "2013"), ("2014", "2019"), ("2020", "2026")]:
            x = g.loc[a:b]
            if len(x) > 200:
                o["subperiods"][f"{a}-{b}"] = {"sharpe": float(x.mean() / x.std() * np.sqrt(252)), "t_nw": core.nw_tstat(x)}
        for p in ("design", "validation", "recent"):
            x = sl(g, p)
            if len(x) < 200:
                continue
            o[p] = {"gross": stats(x), "net": stats(sl(n, p), ff=False),
                    "corr_with_CC_reversal": float(x.corr(sl(gc, p))),
                    "CC_reversal_sharpe": float(sl(gc, p).mean() / sl(gc, p).std() * np.sqrt(252)),
                    "incremental_vs_CCrev_FF7": ols_hac(x, pd.concat([sl(gc, p).rename("CCrev"), F], axis=1))}
        G = sum(abs(L * (L - 1)) * dv[k].reindex(d.index).fillna(0) for k, L in LETF_FAMILY[t]) / dv[t].reindex(d.index)
        G = G.rolling(63, min_periods=20).median().shift(1)
        reg = pd.DataFrame({"y": d["id"].shift(-1), "x": d["id"], "G": G}).loc["2008":].dropna()
        reg["xG"] = reg["x"] * reg["G"] / reg["G"].std()
        m = sm.OLS(reg["y"], sm.add_constant(reg[["x", "xG", "G"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
        o["letf_intensity_regression_2008plus"] = {"b_x": float(m.params["x"]), "t_x": float(m.tvalues["x"]),
                                                   "c_xG_per_sd": float(m.params["xG"]), "t_xG": float(m.tvalues["xG"]),
                                                   "G_mean_by_year": {int(k): float(v) for k, v in G.groupby(G.index.year).mean().dropna().items()}}
        out[t] = o
        var(f"P3c_DDrev_{t}")
    ew = pd.concat(g_all, axis=1).mean(axis=1)
    ewn = pd.concat(n_all, axis=1).mean(axis=1)
    out["EW4"] = {p: {"gross": stats(sl(ew, p)), "net": stats(sl(ewn, p), ff=False),
                      "avg_abs_position_note": "mean |w| ~0.37 per ETF; 2 one-way trades per unit per day at 1bp"}
                  for p in ("full", "design", "validation", "recent", "post2020")}
    to = 2 * 0.37
    for p in ("validation", "recent"):
        out["EW4"][p]["breakeven_bp_approx"] = float(sl(ew, p).mean() / to * 1e4)
    var("P3c_DDrev_EW4")
    return out


# ============================================================================= part 4: leveraged ETFs
LETF = [("TQQQ", "QQQ", 3), ("SQQQ", "QQQ", -3), ("QLD", "QQQ", 2), ("QID", "QQQ", -2), ("PSQ", "QQQ", -1),
        ("UPRO", "SPY", 3), ("SPXU", "SPY", -3), ("SPXL", "SPY", 3), ("SPXS", "SPY", -3), ("SSO", "SPY", 2),
        ("SDS", "SPY", -2), ("SH", "SPY", -1), ("UDOW", "DIA", 3), ("SDOW", "DIA", -3), ("TNA", "IWM", 3),
        ("TZA", "IWM", -3), ("SOXL", "SOXX", 3), ("SOXS", "SOXX", -3), ("TECL", "XLK", 3), ("FAS", "XLF", 3),
        ("FAZ", "XLF", -3)]
ER = {"TQQQ": 0.0086, "SQQQ": 0.0095, "QLD": 0.0095, "QID": 0.0095, "PSQ": 0.0095, "UPRO": 0.0091, "SPXU": 0.0090,
      "SPXL": 0.0091, "SPXS": 0.0100, "SSO": 0.0089, "SDS": 0.0090, "SH": 0.0089, "UDOW": 0.0095, "SDOW": 0.0095,
      "TNA": 0.0108, "TZA": 0.0108, "SOXL": 0.0075, "SOXS": 0.0090, "TECL": 0.0085, "FAS": 0.0089, "FAZ": 0.0102}


def part4(D):
    log("part 4: leveraged ETFs, overnight vs intraday consistency with L x underlying")
    r, on, idr, on_px, rpx, rf = D["r"], D["on"], D["id"], D["on_px"], D["r_px"], D["rf"]
    res = {}
    for L_t, U, L in LETF:
        if L_t not in on.columns:
            continue
        d = pd.concat([on[L_t], idr[L_t], r[L_t], on_px[U], idr[U], rpx[U], rf], axis=1,
                      keys=["onL", "idL", "rL", "onU", "idU", "rU", "rf"]).dropna()
        d = d[d.index >= d.index.min() + pd.Timedelta(days=30)]
        Leff = L * (1 + d.onU) / (1 + L * d.onU)
        e_on = d.onL - L * d.onU
        e_id = d.idL - Leff * d.idU
        e_cc = d.rL - L * d.rU
        exp_carry = (1 - L) * d.rf - ER.get(L_t, 0.009) / 252
        o = {"underlying": U, "L": L, "start": str(d.index.min().date()), "n": int(len(d))}
        for p in ("full", "validation", "recent", "post2020"):
            x = sl(pd.DataFrame({"e_on": e_on, "e_id": e_id, "e_cc": e_cc, "carry": exp_carry, "rf": d.rf,
                                 "onL": d.onL, "idL": d.idL, "onU": d.onU, "idU": d.idU, "Leff": Leff,
                                 "rL": d.rL, "rU": d.rU}), p)
            if len(x) < 200:
                continue
            bo = sm.OLS(x.onL, sm.add_constant(x.onU)).fit()
            bi = sm.OLS(x.idL, sm.add_constant(x.Leff * x.idU)).fit()
            # where does the carry accrue?  regress residuals on RF
            ro = ols_hac(x.e_on, x.rf.to_frame("rf"))
            ri = ols_hac(x.e_id, x.rf.to_frame("rf"))
            o[p] = {"slope_on": float(bo.params.iloc[1]), "r2_on": float(bo.rsquared),
                    "slope_id_Leff": float(bi.params.iloc[1]), "r2_id": float(bi.rsquared),
                    "mean_e_on_ann": float(x.e_on.mean() * 252), "t_e_on": core.nw_tstat(x.e_on),
                    "mean_e_id_ann": float(x.e_id.mean() * 252), "t_e_id": core.nw_tstat(x.e_id),
                    "mean_e_cc_ann": float(x.e_cc.mean() * 252), "expected_carry_ann": float(x.carry.mean() * 252),
                    "rf_ann": float(x.rf.mean() * 252),
                    "e_on_on_rf_slope": ro.get("betas", {}).get("rf"), "e_id_on_rf_slope": ri.get("betas", {}).get("rf"),
                    "sd_e_on_bp": float(x.e_on.std() * 1e4), "sd_e_id_bp": float(x.e_id.std() * 1e4),
                    "corr_e_on_e_id": float(x.e_on.corr(x.e_id)),
                    "share_overnight_L": float(x.onL.sum() / (x.onL.sum() + x.idL.sum())),
                    "share_overnight_U": float(x.onU.sum() / (x.onU.sum() + x.idU.sum())),
                    "mean_onL_ann": float(x.onL.mean() * 252), "mean_idL_ann": float(x.idL.mean() * 252),
                    "L_x_mean_onU_ann": float(L * x.onU.mean() * 252), "mean_Leff_idU_ann": float((x.Leff * x.idU).mean() * 252),
                    "L_x_mean_idU_ann": float(L * x.idU.mean() * 252),
                    # one-loop (vol drag) in log terms by channel: log(1+L x) - L log(1+x)
                    "drag_on_log_ann": float((np.log1p(x.onL) - L * np.log1p(x.onU)).mean() * 252),
                    "drag_id_log_ann": float((np.log1p(x.idL) - L * np.log1p(x.idU)).mean() * 252),
                    "theory_drag_cc_ann": float(-L * (L - 1) / 2 * x.rU.var() * 252),
                    "theory_drag_on_ann": float(-L * (L - 1) / 2 * x.onU.var() * 252),
                    "theory_drag_id_ann": float(-L * (L - 1) / 2 * x.idU.var() * 252),
                    "theory_drag_cross_ann": float(-L * (L - 1) * x.onU.cov(x.idU) * 252)}
        res[L_t] = o
    var("P4_letf_decomposition")
    return res


# ============================================================================= part 5: hourly checks
def part5(D):
    log("part 5: hourly checks (2024-02 .. 2026-12, exploratory)")
    ho, hc = core.load("y3_hourly_open"), core.load("y3_hourly_close")
    res = {}
    eq = [t for t in ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU",
                      "SMH", "KRE", "XBI", "TSLA", "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "AMD", "AVGO",
                      "COIN", "MSTR", "PLTR", "NFLX", "TQQQ"] if t in ho.columns]
    rows = {}
    feas = {}
    for t in eq:
        o_, c_ = ho[t].dropna(), hc[t].dropna()
        day = o_.index.tz_localize(None).normalize() if o_.index.tz is None else o_.index.tz_convert("America/New_York").tz_localize(None).normalize()
        hhmm = o_.index.strftime("%H:%M")
        df = pd.DataFrame({"o": o_.values, "c": c_.reindex(o_.index).values, "day": day, "hm": hhmm})
        po = df.pivot_table(index="day", columns="hm", values="o", aggfunc="first")
        pc = df.pivot_table(index="day", columns="hm", values="c", aggfunc="first")
        if not {"09:30", "10:30", "15:30"} <= set(po.columns):
            continue
        P = pd.DataFrame({"open": po["09:30"], "p1030": po["10:30"], "p1530": po["15:30"], "close": pc["15:30"]}).dropna()
        # drop half days (no 15:30 bar -> already dropped)
        on_ = P["open"] / P["close"].shift(1) - 1
        id_ = P["close"] / P["open"] - 1
        on_b = P["p1030"] / P["close"].shift(1) - 1          # night extended to 10:30
        id_b = P["close"] / P["p1030"] - 1
        id_c = P["p1530"] / P["open"] - 1                   # day ending 15:30 (feasible MOC signal)
        last30 = P["close"] / P["p1530"] - 1
        x = pd.DataFrame({"on": on_, "id": id_, "on_b": on_b, "id_b": id_b, "id_c": id_c, "last30": last30}).dropna()
        z = x / x.std()
        rows[t] = {"n_days": int(len(x)),
                   "G_ND_open": corr(x.on, x.id), "G_DN_close": corr(x.id, x.on.shift(-1)),
                   "G_ND_1030": corr(x.on_b, x.id_b), "G_DN_1030": corr(x.id_b, x.on_b.shift(-1)),
                   "G_DN_signal1530": corr(x.id_c, x.on.shift(-1)),
                   "G_on_last30": corr(x.on, x.last30),
                   "mean_on_ann": float(x.on.mean() * 252), "mean_id_ann": float(x.id.mean() * 252),
                   "mean_first_hour_ann": float((P["p1030"] / P["open"] - 1).reindex(x.index).mean() * 252)}
        # feasible DN_cond: decide with the 15:30 price, trade at the close
        if t in ("SPY", "QQQ", "IWM", "DIA", "TQQQ"):
            nxt = x.on.shift(-1)
            w_close = (x.id < 0).astype(float)
            w_feas = (x.id_c < 0).astype(float)
            feas[t] = {"DN_cond_close_signal_mean_bp": float((w_close * nxt).sum() / w_close.sum() * 1e4),
                       "DN_cond_1530_signal_mean_bp": float((w_feas * nxt).sum() / w_feas.sum() * 1e4),
                       "ON_always_mean_bp": float(nxt.mean() * 1e4),
                       "agreement_of_signals": float((w_close == w_feas).mean())}
    res["per_asset"] = rows
    res["feasible_DN_cond"] = feas
    # TOP_ON among the hourly sector / industry ETFs: does the overnight edge survive selling at 10:30 instead of the open?
    etfs = [t for t in SPDR + ["SMH", "SOXX", "KRE", "XBI", "GDX"] if t in ho.columns]
    px = {}
    for t in etfs:
        o_, c_ = ho[t].dropna(), hc[t].dropna()
        day = o_.index.tz_convert("America/New_York").tz_localize(None).normalize()
        df = pd.DataFrame({"o": o_.values, "c": c_.reindex(o_.index).values, "day": day, "hm": o_.index.strftime("%H:%M")})
        po = df.pivot_table(index="day", columns="hm", values="o", aggfunc="first")
        pc = df.pivot_table(index="day", columns="hm", values="c", aggfunc="first")
        if not {"09:30", "10:30", "15:30"} <= set(po.columns):
            continue
        px[t] = pd.DataFrame({"open": po["09:30"], "p1030": po["10:30"], "close": pc["15:30"]})
    if px:
        Op = pd.DataFrame({t: v["open"] for t, v in px.items()})
        P10 = pd.DataFrame({t: v["p1030"] for t, v in px.items()})
        Cl = pd.DataFrame({t: v["close"] for t, v in px.items()})
        on_h = Op / Cl.shift(1) - 1
        on_10 = P10 / Cl.shift(1) - 1
        # ON21 from the long daily history (through the open of t), restricted to these names
        lon = np.log1p(D["on"][list(px)]).rolling(LOOKBACK, min_periods=LOOKBACK - 1).sum()
        S = lon.reindex(on_h.index)
        rk = S.rank(axis=1, pct=True)
        top = (rk > 2 / 3).astype(float)
        top = top.div(top.sum(axis=1).replace(0, np.nan), axis=0).shift(1)
        ew = S.notna().astype(float)
        ew = ew.div(ew.sum(axis=1).replace(0, np.nan), axis=0).shift(1)
        out_ = {}
        for nm, R_ in (("sell_at_open", on_h), ("sell_at_1030", on_10)):
            tr = (top * R_).sum(axis=1, min_count=1).dropna()
            er = (ew * R_).sum(axis=1, min_count=1).dropna()
            dd_ = (tr - er).dropna()
            out_[nm] = {"TOP_mean_ann": float(tr.mean() * 252), "EW_mean_ann": float(er.mean() * 252),
                        "TOP_minus_EW_ann": float(dd_.mean() * 252), "t_nw": core.nw_tstat(dd_), "n": int(len(dd_))}
        res["TOP_ON_open_vs_1030"] = out_
        var("P5_TOP_ON_open_vs_1030")
    var("P5_hourly_boundaries")
    # BTC placebo: 24h asset split on the New York clock (16:00 -> 09:30 'night' vs 09:30 -> 16:00 'day'), weekdays
    btc = {}
    for t in ["BTC-USD", "ETH-USD", "ES=F", "NQ=F"]:
        if t not in hc.columns:
            continue
        c_ = hc[t].dropna()
        o_ = ho[t].dropna()
        idx = c_.index.tz_convert("America/New_York")
        s_close = pd.Series(c_.values, index=idx)
        s_open = pd.Series(o_.reindex(c_.index).values, index=idx)
        # price at 16:00 = open of the 16:00 bar; price at 09:30 ~ open of the 09:00 bar + its first 30 min unknown
        # -> use the 10:00 bar open as the 'day start' and 16:00 bar open as 'day end' (6h day, 18h night)
        hm = idx.strftime("%H:%M")
        day = idx.tz_localize(None).normalize()
        p10 = pd.Series(s_open.values[hm == "10:00"], index=day[hm == "10:00"])
        p16 = pd.Series(s_open.values[hm == "16:00"], index=day[hm == "16:00"])
        P = pd.concat([p10, p16], axis=1, keys=["p10", "p16"]).dropna()
        P = P[P.index.dayofweek < 5]
        night = P["p10"] / P["p16"].shift(1) - 1     # 16:00 previous weekday -> 10:00 (includes weekends on Monday)
        dayr = P["p16"] / P["p10"] - 1
        xx = pd.DataFrame({"night": night, "day": dayr}).dropna()
        btc[t] = {"n": int(len(xx)), "night_mean_ann": float(xx.night.mean() * 252), "day_mean_ann": float(xx.day.mean() * 252),
                  "night_t": core.nw_tstat(xx.night), "day_t": core.nw_tstat(xx.day),
                  "night_sharpe": float(xx.night.mean() / xx.night.std() * np.sqrt(252)),
                  "day_sharpe": float(xx.day.mean() / xx.day.std() * np.sqrt(252)),
                  "hours_night_vs_day": "18h (66h over weekends) vs 6h; boundaries 16:00 and 10:00 New York"}
    res["placebo_24h_assets"] = btc
    # same boundaries for SPY / QQQ (10:00 not available in hourly equity bars -> use 10:30); just for reference
    return res


# ============================================================================= figures
def figures(D, p1series, roll, p3, p4, p2bseries):
    # 1. SPY cumulative
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, t in zip(axes, ["SPY", "QQQ", "TQQQ"]):
        S = p1series[t]
        for k, ls in [("BH", "-"), ("ON", "-"), ("ON_net", "--"), ("ID", "-"), ("ID_net", ":")]:
            x = np.log1p(S[k]).cumsum()
            ax.plot(x.index, x.values, ls, lw=1.1, label=k)
        ax.set_title(f"{t}: excess log wealth (ON pays RF, net = {P1[t][0]:.0f}bp/trade x2/day)", fontsize=9)
        ax.axvline(pd.Timestamp("2008-01-01"), color="k", lw=0.6)
        ax.axvline(pd.Timestamp("2015-01-01"), color="grey", lw=0.6)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(private_figure("fig_N6_part1_cum.png"), dpi=120)  # withdrawn from results/ (data-terms audit)
    plt.close(fig)
    # 2. rolling 2y couplings
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for t, dfr in roll.items():
        axes[0].plot(dfr.index, dfr["ND"], lw=1, label=f"{t} G_ND (night->day)")
        axes[1].plot(dfr.index, dfr["DN"], lw=1, label=f"{t} G_DN (day->next night)")
    for ax in axes:
        ax.axhline(0, color="k", lw=0.6)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].set_title("rolling 2y half-step coupling night->day (EWMA-vol-scaled)")
    axes[1].set_title("rolling 2y half-step coupling day->next night")
    fig.tight_layout()
    fig.savefig(RES / "fig_N6_part3_rolling_couplings.png", dpi=120)
    plt.close(fig)
    # 3. scatter of G_ND vs G_DN across assets (validation, vol-scaled)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    cols = {"index": "C0", "spdr": "C1", "industry": "C2", "stocks": "C3", "other": "C4"}
    for t, v in p3["per_asset"].items():
        st = v.get("validation_vs")
        if st is None:
            continue
        ax.scatter(st["G_ND"], st["G_DN"], c=cols[v["group"]], s=18)
        ax.annotate(t, (st["G_ND"], st["G_DN"]), fontsize=6)
    lim = [-0.15, 0.1]
    ax.plot(lim, lim, "k--", lw=0.7, label="detailed balance G_ND = G_DN")
    for g, c in cols.items():
        ax.scatter([], [], c=c, label=g)
    ax.set_xlabel("G_ND = corr(on_t, id_t)")
    ax.set_ylabel("G_DN = corr(id_t, on_t+1)")
    ax.set_title("half-step couplings 2008-2026 (vol-scaled)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RES / "fig_N6_part3_halfstep_scatter.png", dpi=120)
    plt.close(fig)
    # 4. part 2b: net cumulative TOP_ON vs EW_ON vs BH_EW
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, u in zip(axes, ["SPDR", "ETF_ALL", "STK38"]):
        for k in ("TOP_ON", "EW_ON", "BOT_ON", "BH_EW", "ROT"):
            x = p2bseries[u][k].dropna()
            ax.plot(x.index, np.log1p(x).cumsum(), lw=1, label=f"{k} (net)")
        ax.axvline(pd.Timestamp("2008-01-01"), color="k", lw=0.6)
        ax.axvline(pd.Timestamp("2015-01-01"), color="grey", lw=0.6)
        ax.set_title(f"{u}: overnight-only top tercile by past-month overnight return (net log wealth)", fontsize=8)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RES / "fig_N6_part2b_channel_persistence.png", dpi=120)
    plt.close(fig)


# ============================================================================= main
def main():
    D = build_returns()
    log("data ready", D["r"].shape)
    checks = {"calendar": f"{D['cal'].min().date()}..{D['cal'].max().date()} ({len(D['cal'])} NYSE days, SPY dates)",
              "rf_ann_mean_1993_2026": float(D["rf"].mean() * 252),
              "open_eq_prevclose_frac": {t: {str(y): round(float(v), 3) for y, v in
                                             D["eqprev"][t].dropna().groupby(D["eqprev"][t].dropna().index.year).mean().items()
                                             if y in (1995, 2000, 2004, 2007, 2010, 2015, 2020, 2025)}
                                         for t in ["SPY", "XLK", "AAPL", "JPM", "XOM", "BA"]},
              "note": "returns recomputed on each ticker's own trading days (shared y3_daily_ret* files were rebuilt the "
                      "same way at 19:10 UTC; before that rebuild they dropped every Monday / post-holiday return "
                      "after 2014-09 because the union calendar contains crypto weekend rows)"}
    p1, p1series = part1(D)
    p2, p2series = part2(D)
    p2b, p2bseries = part2b(D)
    p3, roll = part3(D)
    p3c = part3c(D)
    p4 = part4(D)
    p5 = part5(D)
    figures(D, p1series, roll, p3, p4, p2bseries)
    out = {"experiment": EXP, "data_checks": checks, "part1_timeseries": p1, "part2_cross_section": p2,
           "part2b_channel_persistence": p2b, "part3_propagator": p3, "part3c_day_channel_reversal": p3c,
           "part4_letf": p4, "part5_hourly": p5,
           "n_variants_tried": len(VARIANTS), "variants": VARIANTS, "runtime_s": time.time() - T0}
    core.save_json(clean(out), EXP)
    log("saved", len(VARIANTS), "variants")


if __name__ == "__main__":
    main()
