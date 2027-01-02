"""N3 volatility_drag_harvest: harvesting the one-loop correction (volatility drag) of leveraged ETFs.

Physics.  A daily-rebalanced L-times fund has  log V_L = L log V_U - L(L-1)/2 sum x^2 + L(L^2-1)/3 sum x^3 - ...
(x = daily excess return of the underlying).  The sigma^2 term is a one-loop correction to the log growth.
Shorting the +L and -L funds (delta neutral) and holding for h days earns, per unit of each leg and before fees,
    PnL = -(V_L - 1) - (V_-L - 1) = -2 L^2 e2 - 2 L^4 e4 - ...      (exact; odd orders cancel)
where e_k are the elementary symmetric polynomials of the h daily returns:  -2 e2 = Q - Y^2,  Q = sum x^2,  Y = sum x.
So the 'drag harvest' L^2 Q (always positive) is offset by the trend loss L^2 Y^2.  Its expectation is
    L^2 [ h sigma^2 (1 - VR(h)) - h(h-1) mu^2 ]
i.e. a bet on the self-propagator (autocovariance at lags 1..h-1, triangular weights) - NOT on the loop itself:
for any martingale E[prod(1 + L x_t)] = 1, so the loop term is cancelled by the convexity (Ito) term in the mean.
With daily rebalancing (h = 1) the pair has no gamma and earns only fees + swap spreads - borrow.

Parts
  (1) theory check: realized drag vs -L(L-1)/2 sum x^2 (+ cubic) by fund-year (proxy ETF and pair-implied underlying)
  (2) delta-neutral pair shorts, rebalanced D / W / M (fixed a priori), net of trading costs and a borrow-fee grid
  (2b) synthetic pairs on long underlying histories (1928-) + within-year shuffle placebo (kills autocorrelation,
       keeps sigma^2, i.e. keeps the loop) ; underlying-only replication of the gamma leg
  (3) risk: drawdown, worst month, skew, 2008/2020/2022 episodes, margin
  (4) baselines: short VIXY, SVXY, CBOE BFLY/CNDR/PUT, variance-swap proxy, 1-day index reversal
  (5) replication: long synthetic 3x (RF+0.5% financing) vs short TQQQ  -> fees + tracking
Run:  cd research/feynman_alpha && nice -n 10 timeout 1800 python3 experiments/N3_volatility_drag_harvest.py
The daily return series (built from Yahoo, Cboe and Ken French data) go to
data/private_results/N3_volatility_drag_harvest_daily_returns.csv.gz and are not published (DATA_LICENSES.md);
results/ gets the JSON of summary statistics and the other figures. fig_N3_cum_core.png and fig_N3_rg_synthetic.png
(withdrawn from the public tree) are written to data/private_results/figures/.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402
from data_terms import private_figure, private_path, rel  # noqa: E402

NAME = "N3_volatility_drag_harvest"
CACHE = ROOT / "data" / "cache_N3"
CACHE.mkdir(exist_ok=True)
RES = ROOT / "results"
T0 = time.time()
RNG = np.random.default_rng(20261230)
N_VARIANTS = 0


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


# =============================================================================================== data
R_ALL = core.load("y3_daily_ret")
C_ALL = core.load("y3_daily_close")
META = pd.read_csv(core.CLEAN / "y3_meta.csv", index_col=0)
CAL = R_ALL["SPY"].dropna().index                     # NYSE trading days (crypto weekends removed)
R = R_ALL.reindex(CAL)
FAC = core.factors("d")
IRX = C_ALL["^IRX"].ffill() / 100 / 252


def rf_on(idx) -> pd.Series:
    """Daily T-bill: French RF, after 2026-10-30 filled with yesterday's 13-week bill yield / 252."""
    return FAC["RF"].reindex(idx).fillna(IRX.reindex(idx).ffill().shift(1)).fillna(0.0)


RF = rf_on(CAL)

CORE = [("TQQQ", "SQQQ", "QQQ"), ("UPRO", "SPXU", "SPY"), ("SPXL", "SPXS", "SPY"), ("SOXL", "SOXS", "SOXX"),
        ("TNA", "TZA", "IWM"), ("FAS", "FAZ", "XLF"), ("LABU", "LABD", "XBI"), ("TECL", "TECS", "XLK"),
        ("NUGT", "DUST", "GDX"), ("TMF", "TMV", "TLT"), ("YINN", "YANG", "FXI")]
EXTRA = [("UDOW", "SDOW", "DIA"), ("ERX", "ERY", "XLE"), ("GUSH", "DRIP", "XOP"), ("JNUG", "JDST", "GDXJ"),
         ("DRN", "DRV", "XLRE"), ("QLD", "QID", "QQQ"), ("SSO", "SDS", "SPY"), ("UCO", "SCO", "USO"),
         ("BOIL", "KOLD", "UNG"), ("AGQ", "ZSL", "SLV"), ("UGL", "GLL", "GLD"), ("UBT", "TBT", "TLT"),
         ("USD", "SSG", "SOXX"), ("UYG", "SKF", "XLF")]
SINGLE = [("TSLL", "TSLZ", "TSLA"), ("TSLL", "TSLQ", "TSLA"), ("NVDL", "NVD", "NVDA"), ("NVDL", "NVDQ", "NVDA"),
          ("MSTU", "MSTZ", "MSTR"), ("AAPU", "AAPD", "AAPL"), ("AMZU", "AMZD", "AMZN"), ("MSFU", "MSFD", "MSFT"),
          ("GGLL", "GGLS", "GOOGL"), ("METU", "METD", "META")]
# index proxies whose index matches the fund's benchmark closely (used for the proxy-based theory check)
PROXY_OK = {"TQQQ", "SQQQ", "UPRO", "SPXU", "SPXL", "SPXS", "TNA", "TZA", "LABU", "LABD", "TECL", "TECS", "NUGT", "DUST",
            "TMF", "TMV", "UDOW", "SDOW", "QLD", "QID", "SSO", "SDS", "UGL", "GLL", "UBT", "TBT", "SOXL", "SOXS",
            "ERX", "ERY", "GUSH", "DRIP", "JNUG", "JDST", "YINN", "YANG"} | {p[0] for p in SINGLE} | {p[1] for p in SINGLE}
PROXY_FROM = {"SOXL": "2021-07-01", "SOXS": "2021-07-01", "YINN": "2014-01-01", "YANG": "2014-01-01"}

TIER1 = {"TQQQ", "SQQQ", "UPRO", "SPXU", "SPXL", "SPXS", "SOXL", "SOXS", "TNA", "TZA"}
ETF_COST = {"SPY": 0.5, "QQQ": 0.75, "IWM": 0.75, "DIA": 0.75, "XLK": 1.5, "XLF": 1.5, "XLE": 1.5, "TLT": 1.5,
            "GLD": 1.5, "SOXX": 3.0, "XBI": 3.0, "GDX": 3.0, "FXI": 3.0, "VIXY": 4.0, "XLRE": 3.0, "XOP": 3.0,
            "GDXJ": 3.0, "USO": 3.0, "UNG": 3.0, "SLV": 3.0, "TSLA": 1.5, "NVDA": 1.5, "MSTR": 3.5, "AAPL": 1.0,
            "AMZN": 1.0, "MSFT": 1.0, "GOOGL": 1.0, "META": 1.0}


def cost_bps(t: str) -> float:
    """One-way cost (half spread + small impact), bps, per the shared cost table."""
    if t in TIER1:
        return 2.0
    if t in ("QLD", "QID", "SSO", "SDS"):
        return 3.0
    cat = META.loc[t, "category"] if t in META.index else "etf"
    if cat == "letf_stock":
        return 4.0
    if cat.startswith("letf"):
        return 5.0
    return ETF_COST.get(t, 3.0)


def realistic_borrow(t: str) -> float:
    """Mid-point of the shared borrow-fee ranges (%/yr): index LETFs 1-5, sector 3-15, single-stock 10-50."""
    cat = META.loc[t, "category"]
    if cat == "letf_index":
        return 3.0
    if cat == "letf_stock":
        return 25.0
    if cat == "letf_rates":
        return 5.0
    return 8.0


# single-stock LETFs launched at 1.5x (or -1x) and moved to 2x (-2x) in 2024: (old, new) nominal leverage.
# The effective date is located by a one-change-point least-squares search on daily returns vs the stock
# (verification of a known prospectus change, not a strategy parameter).
LEV_CHANGE = {"TSLL": (1.5, 2.0), "TSLQ": (-1.0, -2.0), "NVDL": (1.5, 2.0), "NVD": (-1.5, -2.0), "NVDU": (1.5, 2.0),
              "AAPU": (1.5, 2.0), "AMZU": (1.5, 2.0), "MSFU": (1.5, 2.0), "GGLL": (1.5, 2.0), "CONL": (1.5, 2.0)}
_CHANGE_DATES: dict = {}


def change_date(t: str) -> pd.Timestamp:
    if t in _CHANGE_DATES:
        return _CHANGE_DATES[t]
    u = META.loc[t, "underlying"]
    d = pd.concat([R[t], R[u], RF], axis=1).dropna()
    d.columns = ["f", "u", "rf"]
    L1, L2 = LEV_CHANGE[t]
    e1 = (d.f - d.rf - L1 * (d.u - d.rf)) ** 2
    e2 = (d.f - d.rf - L2 * (d.u - d.rf)) ** 2
    # SSE(c) = sum_{t<c} e1 + sum_{t>=c} e2
    sse = e1.cumsum().shift(1, fill_value=0.0) + (e2[::-1].cumsum()[::-1])
    sse = sse.loc["2023-06-01":"2025-06-30"]
    _CHANGE_DATES[t] = sse.idxmin()
    return _CHANGE_DATES[t]


def lev_series(t: str, idx: pd.DatetimeIndex) -> pd.Series:
    """Nominal leverage by date (Direxion changes verified with rolling betas: NUGT/DUST 2x -> 3x 2011-12-02;
    NUGT DUST JNUG JDST ERX ERY GUSH DRIP 3x -> 2x effective 2020-04-01; single-stock 1.5x -> 2x in 2024)."""
    L0 = float(META.loc[t, "leverage"])
    sgn = np.sign(L0)
    s = pd.Series(L0, index=idx)
    if t in LEV_CHANGE:
        c = change_date(t)
        s[:] = LEV_CHANGE[t][1]
        s[idx < c] = LEV_CHANGE[t][0]
    elif t in ("NUGT", "DUST"):
        s[:] = 3 * sgn
        s[idx < "2011-12-02"] = 2 * sgn
        s[idx >= "2020-04-01"] = 2 * sgn
    elif t in ("JNUG", "JDST", "ERX", "ERY", "GUSH", "DRIP"):
        s[:] = 3 * sgn
        s[idx >= "2020-04-01"] = 2 * sgn
    return s


# =============================================================================================== engine
def gcum_excl(A: np.ndarray, gid: np.ndarray) -> np.ndarray:
    """Exclusive cumulative sum within consecutive groups (rows), A (T,) or (T,n)."""
    df = pd.DataFrame(A if A.ndim == 2 else A[:, None])
    cs = df.groupby(gid).cumsum().values
    out = cs - (A if A.ndim == 2 else A[:, None])
    return out if A.ndim == 2 else out[:, 0]


def schedule(idx: pd.DatetimeIndex, freq: str, offset: int = 0) -> np.ndarray:
    """Boolean rebalance flags (positions reset at the CLOSE of flagged days).
    D: every day; W: last trading day of the week; M: last trading day of the month; Q: of the quarter.
    offset=k shifts the flags k trading days later (implementation-lag robustness)."""
    T = len(idx)
    if freq == "D":
        reb = np.ones(T, bool)
    else:
        per = {"W": "W-FRI", "M": "M", "Q": "Q"}[freq]
        p = pd.Series(idx.to_period(per), index=idx)
        reb = (p != p.shift(-1)).to_numpy(dtype=bool, copy=True)
        reb[-1] = False
    if offset:
        reb = np.roll(reb, offset)
        reb[:offset] = False
    return reb


def run_strategy(X: np.ndarray, Wtgt: np.ndarray, rfv: np.ndarray, reb: np.ndarray, cost: np.ndarray,
                 band: float | None = None, stop: float = 0.25) -> dict:
    """Simulate calendar-rebalanced positions with drifting weights.

    X     (T,n) simple returns of the legs (no NaN where a position is held)
    Wtgt  (T,n) target weights (fraction of equity, negative = short) if a rebalance happens at the close of t
    reb   (T,) rebalance flags;  cost (n,) one-way cost in decimal
    band  optional: also rebalance at the close of any day where gross exposure / equity > band
    Returns per-day arrays: r (excess return, gross of costs and borrow), cost (fraction of equity),
    sexp (short exposure / equity at start of day), gexp, delta-free turnover, and ruin flags.
    Stop-out / constant-capital convention: if equity falls to <= `stop` x period-start equity at a close (a broker
    would have liquidated long before under FINRA LETF maintenance), the position is closed at that close (r = actual
    loss, floored at -100%) and the account stays flat until the next rebalance, where it is re-capitalised (so that
    arithmetic statistics stay meaningful).  Every stop-out is counted (n_ruin_periods)."""
    T, n = X.shape
    if band is not None:
        # iterate: band-triggered rebalances depend on the path -> simple loop over periods
        reb = reb.copy()
        k = 0
        while True:
            out = run_strategy(X, Wtgt, rfv, reb, cost, band=None, stop=stop)
            viol = (out["gexp_close"] > band) & ~reb
            if not viol.any():
                return out
            # add the first violation of each period as a rebalance and re-run (converges in few passes)
            c = pd.Series(viol.astype(int)).groupby(out["gid"]).cumsum().values
            reb = reb | (viol & (c == 1))
            k += 1
            if k > 200:
                return out
    last = np.where(reb, np.arange(T), -1)
    last = np.maximum.accumulate(last)
    lastb = np.concatenate([[-1], last[:-1]])            # most recent rebalance strictly before t
    held = lastb >= 0
    W = np.where(held[:, None], Wtgt[np.maximum(lastb, 0)], 0.0)
    gid = lastb + 1
    Xz = np.where(W != 0, X, 0.0)
    Xz = np.nan_to_num(Xz)
    lg = np.log1p(Xz)
    Gp = np.exp(gcum_excl(lg, gid))                      # leg growth from period start to t-1
    ex = Xz - rfv[:, None]
    p = (W * Gp * ex).sum(1)
    cp = gcum_excl(p, gid)
    eqp = 1.0 + cp
    eqi = eqp + p
    ruin_now = (eqi <= stop) & held
    cnt_incl = pd.Series(ruin_now.astype(int)).groupby(gid).cumsum().values
    cnt_excl = cnt_incl - ruin_now
    after = cnt_excl >= 1
    first_ruin = ruin_now & (cnt_excl == 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(eqp > 0, p / eqp, 0.0)
    r[first_ruin] = np.maximum(r[first_ruin], -1.0)
    r[after] = 0.0
    Gi = Gp * (1 + Xz)
    with np.errstate(divide="ignore", invalid="ignore"):
        sexp = np.where(eqp > 0, (np.abs(np.minimum(W, 0)) * Gp).sum(1) / eqp, 0.0)
        gexp = np.where(eqp > 0, (np.abs(W) * Gp).sum(1) / eqp, 0.0)
        gexp_close = np.where(eqi > 0, (np.abs(W) * Gi).sum(1) / eqi, np.inf)
        wpre = np.where((eqi > 0)[:, None], W * Gi / eqi[:, None], 0.0)
    sexp[after | first_ruin] = 0.0
    wpre[after | first_ruin] = 0.0
    trade = np.abs(Wtgt - wpre) * reb[:, None]
    turn = trade.sum(1)
    cst = (trade * cost[None, :]).sum(1) * (1 + r)
    delta_w = W * Gp                                       # leg $ positions / period-start equity
    return {"r": r, "cost": cst, "sexp": sexp, "gexp": gexp, "gexp_close": gexp_close, "turn": turn,
            "ruin": first_ruin, "reb": reb, "gid": gid, "held": held, "Wpos": delta_w, "Wpos_close": W * Gi,
            "eqp": eqp, "after_ruin": after}


def net_returns(out: dict, idx, borrow_pct: float | np.ndarray = 0.0) -> pd.Series:
    """Net excess return after trading costs and borrow fee (borrow in %/yr on short market value)."""
    r = out["r"] - out["cost"] - (np.asarray(borrow_pct) / 100.0 / 252.0) * out["sexp"]
    s = pd.Series(r, index=idx)
    return s[out["held"]]


def leg_borrow_drag(out: dict, idx, b_leg: np.ndarray) -> pd.Series:
    """Daily borrow drag for leg-specific borrow fees (%/yr)."""
    Wp = out["Wpos"]
    with np.errstate(divide="ignore", invalid="ignore"):
        d = (np.abs(np.minimum(Wp, 0)) * (b_leg[None, :] / 100.0 / 252.0)).sum(1) / np.where(out["eqp"] > 0, out["eqp"], np.inf)
    return pd.Series(d, index=idx)[out["held"]]


def stats(r: pd.Series, freq="d", alpha=True) -> dict:
    r = r.dropna()
    if len(r) < 30:
        return {"n": int(len(r))}
    ppy = core.PPY[freq]
    out = {"start": str(r.index.min().date()), "end": str(r.index.max().date()), "n": int(len(r)),
           "mean_ann_pct": float(r.mean() * ppy * 100), "vol_ann_pct": float(r.std() * np.sqrt(ppy) * 100),
           "sharpe": float(r.mean() / r.std() * np.sqrt(ppy)) if r.std() > 0 else np.nan, "t_nw": core.nw_tstat(r)}
    cum = (1 + r).cumprod()
    out["max_dd_pct"] = float((cum / cum.cummax() - 1).min() * 100)
    m = (1 + r).resample("ME").prod() - 1
    out["worst_month_pct"] = float(m.min() * 100)
    out["best_month_pct"] = float(m.max() * 100)
    out["skew_daily"] = float(r.skew())
    out["skew_monthly"] = float(m.skew())
    if alpha:
        fa = core.factor_alpha(r, freq)
        out["ff_alpha_ann_pct"] = float(fa.get("alpha_ann", np.nan) * 100)
        out["ff_alpha_t"] = float(fa.get("alpha_t", np.nan))
        out["ff_betas"] = fa.get("betas")
    return out


PERIODS = {"full": (None, None), "design_2008_2016": ("2008-01-01", "2016-12-31"),
           "validation_2017_2026": ("2017-01-01", "2026-12-31"), "recent_2015_2026": ("2015-01-01", "2026-12-31"),
           "y2018_2026": ("2018-01-01", "2026-12-31")}


def period_stats(r: pd.Series, periods=PERIODS, alpha=True) -> dict:
    out = {}
    for k, (a, b) in periods.items():
        x = r.loc[a:b] if a else r
        out[k] = stats(x, alpha=alpha)
    return out


# =============================================================================================== (1) theory check
def drag_rows(leg: str, x: pd.Series, rL: pd.Series, rfv: pd.Series, L: pd.Series, source: str) -> list:
    d = pd.concat([rL.rename("rL"), x.rename("x"), rfv.rename("rf"), L.rename("L")], axis=1).dropna()
    if len(d) < 50:
        return []
    rU = d.rf + d.x
    real = np.log1p(d.rL) - d.L * np.log1p(rU) - (1 - d.L) * np.log1p(d.rf)
    d2 = -d.L * (d.L - 1) / 2 * d.x ** 2
    d3 = d.L * (d.L ** 2 - 1) / 3 * d.x ** 3
    d4 = -d.L * (d.L ** 3 - 1) / 4 * d.x ** 4
    exact = np.log1p(d.rf + d.L * d.x) - d.L * np.log1p(rU) - (1 - d.L) * np.log1p(d.rf)
    g = pd.DataFrame({"real": real, "d2": d2, "d3": d3, "d4": d4, "exact": exact, "x2": d.x ** 2,
                      "L": d.L}).groupby(d.index.year)
    agg = g.agg({"real": "sum", "d2": "sum", "d3": "sum", "d4": "sum", "exact": "sum", "x2": "sum", "L": "mean"})
    agg["n"] = g.size()
    rows = []
    for yr, a in agg.iterrows():
        rows.append({"fund": leg, "source": source, "year": int(yr), "n": int(a.n), "L": round(float(a.L), 2),
                     "realized_drag_pct": float(a.real * 100), "theory_d2_pct": float(a.d2 * 100),
                     "theory_d2d3_pct": float((a.d2 + a.d3) * 100), "cubic_d3_pct": float(a.d3 * 100),
                     "quartic_d4_pct": float(a.d4 * 100), "exact_pct": float(a.exact * 100),
                     "fees_tracking_pct": float((a.real - a.exact) * 100),
                     "realized_var_ann": float(a.x2 / a.n * 252)})
    return rows


def part1_theory(pairs) -> tuple[pd.DataFrame, dict]:
    rows = []
    for b, s, u in pairs:
        rb, rs = R[b], R[s]
        both = pd.concat([rb, rs], axis=1).dropna().index
        Lb, Ls = lev_series(b, both), lev_series(s, both)
        x_pair = (rb.reindex(both) - rs.reindex(both)) / (Lb - Ls)       # excess return implied by the pair
        for leg in (b, s):
            rows += drag_rows(leg, x_pair, R[leg].reindex(both), RF.reindex(both), lev_series(leg, both), "pair")
            if leg in PROXY_OK:
                idx = R[leg].dropna().index
                idx = idx[idx >= PROXY_FROM.get(leg, "1900-01-01")]
                x = (R[u].reindex(idx) - RF.reindex(idx))
                rows += drag_rows(leg, x, R[leg].reindex(idx), RF.reindex(idx), lev_series(leg, idx), "proxy")
    df = pd.DataFrame(rows)
    summ = {}
    for src in ("proxy", "pair"):
        z = df[(df.source == src) & (df.n >= 200)]
        if len(z) < 10:
            continue
        out = {}
        for th in ("theory_d2_pct", "theory_d2d3_pct", "exact_pct"):
            m = sm.OLS(z.realized_drag_pct, sm.add_constant(z[th])).fit()
            out[th] = {"slope": float(m.params.iloc[1]), "slope_se": float(m.bse.iloc[1]),
                       "intercept_pct": float(m.params.iloc[0]), "r2": float(m.rsquared), "n_fund_years": int(len(z))}
        out["median_abs_cubic_over_quadratic"] = float((z.cubic_d3_pct.abs() / z.theory_d2_pct.abs()).median())
        big = z.loc[z.cubic_d3_pct.abs().idxmax()]
        out["largest_cubic_term"] = {"fund": big.fund, "year": int(big.year), "cubic_pct": float(big.cubic_d3_pct),
                                     "quadratic_pct": float(big.theory_d2_pct)}
        out["n_fund_years_cubic_gt_1pct"] = int((z.cubic_d3_pct.abs() > 1).sum())
        out["mean_fees_tracking_pct_by_fund"] = z.groupby("fund").fees_tracking_pct.mean().round(2).to_dict()
        summ[src] = out
    return df, summ


# =============================================================================================== (2) pair strategies
BGRID = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0, 50.0]
EPISODES = {"gfc_2008-09_2009-03": ("2008-09-01", "2009-03-31"), "aug_2011": ("2011-07-22", "2011-10-03"),
            "volmageddon_2018-02": ("2018-01-26", "2018-02-28"), "covid_2020-02-19_03-31": ("2020-02-19", "2020-03-31"),
            "covid_2020-02-19_04-30": ("2020-02-19", "2020-04-30"), "year_2022": ("2022-01-01", "2022-12-31"),
            "tariff_2025-04": ("2025-03-31", "2025-04-30")}


def build_pairs(pairs, idx):
    """Leg returns X (T,2P) (rare in-sample gaps filled with rf + L(r_U - rf)), leverages (T,2P), pair availability."""
    T, P = len(idx), len(pairs)
    X = np.full((T, 2 * P), np.nan)
    LV = np.zeros((T, 2 * P))
    avail = np.zeros((T, P), bool)
    fills = {}
    rfv = RF.reindex(idx)
    for j, (b, s, u) in enumerate(pairs):
        fvs, lvs = [], []
        for k, leg in enumerate((b, s)):
            r = R[leg].reindex(idx)
            L = lev_series(leg, idx)
            fv, lv = R[leg].first_valid_index(), R[leg].last_valid_index()
            inside = (idx >= fv) & (idx <= lv)
            miss = inside & r.isna().values
            model = rfv + L * (R[u].reindex(idx) - rfv)
            fills[leg] = int(miss.sum())
            X[:, 2 * j + k] = r.where(~miss, model).values
            LV[:, 2 * j + k] = L.values
            fvs.append(fv)
            lvs.append(lv)
        avail[:, j] = (idx >= max(fvs)) & (idx < min(lvs))
    return X, LV, avail, fills


def pair_targets(LV, avail):
    """Delta-neutral pair weights (|w_b| L_b = |w_s| |L_s|), equal capital per available pair, gross = 1 x equity."""
    T, P = avail.shape
    Wt = np.zeros((T, 2 * P))
    nav = np.maximum(avail.sum(1), 1)
    for j in range(P):
        Lb, Ls = np.abs(LV[:, 2 * j]), np.abs(LV[:, 2 * j + 1])
        Wt[:, 2 * j] = np.where(avail[:, j], -Ls / (Lb + Ls), 0.0) / nav
        Wt[:, 2 * j + 1] = np.where(avail[:, j], -Lb / (Lb + Ls), 0.0) / nav
    return Wt


def finra_m(L):
    """FINRA RN 09-53 maintenance on short leveraged ETFs: min(100%, 30% x |leverage|)."""
    return np.minimum(1.0, 0.3 * np.abs(L))


def eval_pairs(pairs, freq, offset=0, band=None, idx=None):
    idx = CAL if idx is None else idx
    X, LV, avail, fills = build_pairs(pairs, idx)
    first = int(np.argmax(avail.any(1)))
    idx, X, LV, avail = idx[first:], X[first:], LV[first:], avail[first:]
    Wt = pair_targets(LV, avail)
    legs = [leg for p in pairs for leg in p[:2]]
    cost = np.array([cost_bps(t) for t in legs]) / 1e4
    reb = schedule(idx, freq, offset)
    out = run_strategy(X, Wt, RF.reindex(idx).values, reb, cost, band)
    out.update({"idx": idx, "legs": legs, "LV": LV, "fills": fills})
    return out


def first_days_share(r: pd.Series, k: int = 3) -> float:
    d = pd.Series(r.index, index=r.index)
    rank = d.groupby(r.index.to_period("M")).rank()
    tot = r.sum()
    return float(r[rank <= k].sum() / tot) if tot != 0 else np.nan


def summarize(out: dict, label: str, full: bool = True) -> dict:
    idx, legs = out["idx"], out["legs"]
    held = out["held"]
    r0 = net_returns(out, idx, 0.0)                       # net of trading costs, gross of borrow
    rg = pd.Series(out["r"], idx)[held]                   # gross of costs
    sexp = pd.Series(out["sexp"], idx)[held]
    turn_day = pd.Series(out["turn"], idx)[held]
    reb_days = out["reb"] & held
    res = {"label": label, "legs": legs, "start": str(r0.index.min().date()), "n_days": int(len(r0)),
           "gap_fills": {k: v for k, v in out["fills"].items() if v}}
    res["b0"] = period_stats(r0) if full else {"validation_2017_2026": stats(r0.loc["2017":])}
    # leg-specific realistic borrow
    b_leg = np.array([realistic_borrow(t) for t in legs])
    rr = r0 - leg_borrow_drag(out, idx, b_leg)
    res["realistic_borrow_pct_by_leg"] = dict(zip(legs, b_leg.tolist()))
    res["realistic"] = period_stats(rr) if full else {"validation_2017_2026": stats(rr.loc["2017":])}
    grid = {}
    for b in BGRID:
        rb = r0 - b / 100 / 252 * sexp
        grid[str(b)] = {k: {"sharpe": float(rb.loc[a:bb].mean() / rb.loc[a:bb].std() * np.sqrt(252)),
                            "mean_ann_pct": float(rb.loc[a:bb].mean() * 252 * 100)}
                        for k, (a, bb) in PERIODS.items() if len(rb.loc[a:bb]) > 60}
    res["borrow_grid"] = grid
    res["breakeven_borrow_pct"] = {k: float(r0.loc[a:b].mean() / sexp.loc[a:b].mean() * 252 * 100)
                                   for k, (a, b) in PERIODS.items() if len(r0.loc[a:b]) > 60}
    # turnover (exclude the initial entry) and break-even one-way trading cost
    tv = pd.Series(out["turn"], idx)[reb_days]
    tv = tv.iloc[1:] if len(tv) > 1 else tv
    res["turnover_per_rebalance"] = float(tv.mean())
    res["turnover_per_year"] = float(turn_day.mean() * 252)
    res["breakeven_cost_bps_b0"] = float(rg.mean() / turn_day.mean() * 1e4) if turn_day.mean() > 0 else np.nan
    rgr = rg - leg_borrow_drag(out, idx, b_leg)
    res["breakeven_cost_bps_realistic_borrow"] = float(rgr.mean() / turn_day.mean() * 1e4) if turn_day.mean() > 0 else np.nan
    res["first3days_profit_share"] = first_days_share(r0)
    res["episodes_cum_pct_b0"] = {k: float(((1 + r0.loc[a:b]).prod() - 1) * 100) for k, (a, b) in EPISODES.items()
                                  if len(r0.loc[a:b]) > 5}
    # margin: Reg-T + FINRA LETF maintenance; equity k per $1 of period-start gross short avoids calls iff
    # k >= sum_i (1+m_i) SMV_i,t - 1 (SMV relative to period-start gross)
    m = finra_m(out["LV"])
    req = ((1 + m) * np.abs(out["Wpos_close"])).sum(1) - 1
    req = pd.Series(req, idx)[held & ~out["after_ruin"]]
    smv = pd.Series(np.abs(out["Wpos_close"]).sum(1), idx)[held]
    res["margin"] = {"k_min_equity_per_gross": float(req.max()), "k_min_date": str(req.idxmax().date()),
                     "max_smv_growth_in_period_pct": float((smv.max() - 1) * 100),
                     "share_periods_margin_call_at_k1": float(
                         pd.Series(req.values > 1.0, index=req.index).groupby(out["gid"][held & ~out["after_ruin"]]).any().mean()),
                     "max_gross_over_equity": float(np.nanmax(np.where(np.isfinite(out["gexp_close"]), out["gexp_close"], np.nan)[held])),
                     "n_ruin_periods": int(out["ruin"].sum())}
    return res, r0, rr


# =============================================================================================== (2b) synthetic pairs
SYN_CORE = ["QQQ", "SPY", "SOXX", "IWM", "XLF", "XBI", "XLK", "GDX", "TLT", "FXI"]


def underlying_returns(u: str) -> pd.Series:
    if u.startswith("^"):
        px = C_ALL[u].dropna()
        x = px.pct_change().dropna()
        return x[x.abs() < 0.5]
    return R[u].dropna()


def synthetic_pairs(unds, freq, L=3.0, fund_cost_pct=0.0, offset=0, start=None, ustarts=None):
    """Synthetic delta-neutral +-L pairs on underlyings (exact daily L x excess return, minus fund cost),
    equal capital per available underlying (ustarts: optional per-underlying first rebalance dates, list aligned
    with unds; duplicates allowed).  Returns the run output plus the underlying-replication cost."""
    xs = {u: underlying_returns(u) for u in set(unds)}
    idx = xs[unds[0]].index
    for u in unds[1:]:
        idx = idx.union(xs[u].index)
    if start:
        idx = idx[idx >= start]
    rfv = rf_on(idx).values
    P = len(unds)
    X = np.full((len(idx), 2 * P), np.nan)
    U = np.full((len(idx), P), np.nan)
    avail = np.zeros((len(idx), P), bool)
    for j, u in enumerate(unds):
        x = xs[u].reindex(idx).values
        U[:, j] = x
        ex = x - rfv
        X[:, 2 * j] = rfv + L * ex - fund_cost_pct / 100 / 252
        X[:, 2 * j + 1] = rfv - L * ex - fund_cost_pct / 100 / 252
        ok = ~np.isnan(x)
        nxt = np.concatenate([ok[1:], [False]])
        avail[:, j] = ok & nxt & (np.cumsum(ok) > 1)
        if ustarts is not None and ustarts[j] is not None:
            avail[:, j] &= idx >= pd.Timestamp(ustarts[j])
    LV = np.tile(np.array([L, -L]), (len(idx), P))
    first = int(np.argmax(avail.any(1)))
    idx, X, U, LV, avail, rfv = idx[first:], X[first:], U[first:], LV[first:], avail[first:], rfv[first:]
    # a leg is held only while its underlying trades; fill holiday gaps of one underlying with 0 excess return
    for j in range(P):
        gap = np.isnan(U[:, j])
        X[gap, 2 * j] = rfv[gap]
        X[gap, 2 * j + 1] = rfv[gap]
        U[gap, j] = rfv[gap]
    Wt = pair_targets(LV, avail)
    reb = schedule(idx, freq, offset)
    out = run_strategy(X, Wt, rfv, reb, np.zeros(2 * P))
    # underlying-only replication: delta_t = sum_i Wpos_i L_i / eqp (per underlying), cost on its turnover
    Lmat = LV
    with np.errstate(divide="ignore", invalid="ignore"):
        D = np.zeros((len(idx), P))
        for j in range(P):
            D[:, j] = (out["Wpos"][:, 2 * j] * Lmat[:, 2 * j] + out["Wpos"][:, 2 * j + 1] * Lmat[:, 2 * j + 1]) / out["eqp"]
    D = np.nan_to_num(D)
    r = out["r"]
    pre = D * (1 + U) / (1 + r)[:, None]                       # underlying weight at close t before trading
    nxt = np.vstack([D[1:], np.zeros((1, P))])                  # target held over t+1
    turn_u = np.abs(nxt - pre)
    cu = np.array([ETF_COST.get(u, 3.0) for u in unds]) / 1e4
    if any(u.startswith("^") for u in unds):
        cu = np.where([u.startswith("^") for u in unds], 0.5e-4, cu)   # index: trade SPY/QQQ/IWM or futures
    rep_cost = (turn_u * cu[None, :]).sum(1)
    short_borrow = (np.maximum(-D, 0).sum(1)) * 0.3 / 100 / 252          # borrow on short ETF positions
    # 1-day implementation lag of the underlying-only replication: day-t P&L uses the delta decided a day earlier
    Dl = np.vstack([np.zeros((1, P)), D[:-1]])
    r_lag1 = (Dl * (U - rfv[:, None])).sum(1)
    out.update({"idx": idx, "U": U, "D": D, "rep_cost": rep_cost, "rep_turn": turn_u.sum(1),
                "short_borrow_rep": short_borrow, "unds": unds, "rfv": rfv, "r_rep_lag1": r_lag1})
    return out


def period_pnl_sym(x: np.ndarray, starts: np.ndarray, L=3.0, w=0.5) -> np.ndarray:
    """Exact per-period P&L of a +-L synthetic pair short (gamma only, excess returns, w per leg), floored at -1.
    x (T,) or (T,P) (equal capital across columns)."""
    x2 = x if x.ndim == 2 else x[:, None]
    a = np.log(np.maximum(1 + L * x2, 1e-300))
    b = np.log(np.maximum(1 - L * x2, 1e-300))
    Va = np.exp(np.add.reduceat(a, starts, axis=0))
    Vb = np.exp(np.add.reduceat(b, starts, axis=0))
    pnl = -w * (Va - 1) - w * (Vb - 1)
    pnl = np.maximum(pnl, -1.0)
    return pnl.mean(1)


def period_starts(idx: pd.DatetimeIndex, freq: str, h: int | None = None) -> np.ndarray:
    if h is not None:
        return np.arange(0, len(idx), h)
    per = {"W": "W-FRI", "M": "M", "Q": "Q"}[freq]
    p = idx.to_period(per)
    return np.flatnonzero(np.r_[True, p[1:] != p[:-1]])


def shuffle_within_year(x: np.ndarray, years: np.ndarray, rng) -> np.ndarray:
    order = np.lexsort((rng.random(len(x)), years))
    return x[order]


def placebo_test(x: pd.Series | pd.DataFrame, freq: str, B: int, periods: dict, L=3.0) -> dict:
    """Within-calendar-year shuffle keeps each year's sigma^2 (the one-loop drag) and mean, kills serial dependence."""
    X = x.values if x.ndim == 2 else x.values[:, None]
    X = np.nan_to_num(X)
    idx = x.index
    years = idx.year.values
    starts = period_starts(idx, freq)
    ppy = {"W": 52, "M": 12, "Q": 4}[freq]
    pstart_dates = idx[starts]

    def summ(pnl):
        out = {}
        for k, (a, b) in periods.items():
            m = (pstart_dates >= pd.Timestamp(a)) & (pstart_dates <= pd.Timestamp(b))
            z = pnl[m]
            out[k] = (z.mean() * ppy * 100, z.mean() / z.std() * np.sqrt(ppy) if z.std() > 0 else np.nan)
        return out
    act = summ(period_pnl_sym(X, starts, L))
    plc = {k: [] for k in periods}
    for _ in range(B):
        Xs = X[np.lexsort((RNG.random(len(X)), years))]
        s = summ(period_pnl_sym(Xs, starts, L))
        for k in periods:
            plc[k].append(s[k])
    res = {}
    for k in periods:
        pm = np.array([v[0] for v in plc[k]])
        ps = np.array([v[1] for v in plc[k]])
        res[k] = {"actual_mean_ann_pct": float(act[k][0]), "actual_sharpe": float(act[k][1]),
                  "placebo_mean_ann_pct_mean": float(np.nanmean(pm)), "placebo_mean_ann_pct_p05_p95":
                  [float(np.nanpercentile(pm, 5)), float(np.nanpercentile(pm, 95))],
                  "placebo_sharpe_mean": float(np.nanmean(ps)),
                  "p_value_one_sided": float((np.sum(pm >= act[k][0]) + 1) / (len(pm) + 1))}
    return res


def loop_vs_trend(x: pd.Series, freq: str, L=3.0, w=0.5, periods=None) -> dict:
    """Second-order decomposition of the pair-short P&L per period: drag (loop) term +c*Q vs trend term -c*Y^2,
    c = sum_i |w_i| L_i^2 / 2 for a symmetric pair (= w L^2).  Q = sum x^2 (one-loop), Y = sum x."""
    idx = x.index
    starts = period_starts(idx, freq)
    xv = x.values
    Q = np.add.reduceat(xv ** 2, starts)
    Y = np.add.reduceat(xv, starts)
    n = np.diff(np.r_[starts, len(xv)])
    exact = period_pnl_sym(xv, starts, L, w)
    c = w * L ** 2
    ppy = {"W": 52, "M": 12, "Q": 4}[freq]
    dates = idx[starts]
    out = {}
    for k, (a, b) in (periods or {"full": ("1900", "2100")}).items():
        m = (dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b))
        if m.sum() < 12:
            continue
        mu = xv[(idx >= a) & (idx <= b)].mean()
        out[k] = {"loop_drag_term_ann_pct": float(c * Q[m].mean() * ppy * 100),
                  "trend_term_ann_pct": float(-c * (Y[m] ** 2).mean() * ppy * 100),
                  "second_order_total_ann_pct": float(c * (Q[m] - Y[m] ** 2).mean() * ppy * 100),
                  "exact_total_ann_pct": float(exact[m].mean() * ppy * 100),
                  "drift_penalty_ann_pct": float(-c * (n[m] * (n[m] - 1)).mean() * mu ** 2 * ppy * 100),
                  "variance_ratio_h": float((Y[m] ** 2).mean() / Q[m].mean()) if Q[m].mean() > 0 else np.nan,
                  "n_periods": int(m.sum())}
    return out


# =============================================================================================== (4) baselines
def cboe_excess(name: str) -> pd.Series:
    df = core.cboe_csv(name)  # data/raw/cboe_indices, cut at core.CBOE_ROUND3_END
    s = pd.Series(df[name].astype(float).values, index=pd.to_datetime(df["DATE"], format="%m/%d/%Y")).sort_index()
    s = s[s > 0]
    s = s[~s.index.duplicated()]
    gaps = s.index.to_series().diff().dt.days
    dense_from = gaps[gaps > 7].index.max() if (gaps > 7).any() else s.index.min()
    s = s.loc[dense_from:]
    r = s.pct_change().dropna()
    r = r.reindex(CAL).dropna()
    return (r - RF.reindex(r.index)).rename(name)


def single_leg(ticker: str, w: float, freq: str, cost: float) -> tuple[pd.Series, pd.Series]:
    idx = CAL[CAL >= R[ticker].first_valid_index()]
    X = R[[ticker]].reindex(idx).values
    ok = ~np.isnan(X[:, 0])
    Wt = np.where(ok, w, 0.0)[:, None]
    out = run_strategy(X, Wt, RF.reindex(idx).values, schedule(idx, freq), np.array([cost]))
    r0 = net_returns(out, idx, 0.0)
    sexp = pd.Series(out["sexp"], idx)[out["held"]]
    return r0, sexp


def rev1_series(unds, ustarts=None, k=9.0) -> pd.Series:
    """Lag-1 term of the pair gamma expansion: position -k x_{t-1} in each underlying (k = 2 w L^2 = 9 for a
    +-3x pair at w = 0.5), equal capital across available underlyings.  Uses only past returns."""
    cols = []
    for j, u in enumerate(unds):
        x = underlying_returns(u).reindex(CAL)
        ex = x - RF
        p = -k * ex.shift(1) * ex
        if ustarts is not None and ustarts[j] is not None:
            p = p[p.index > pd.Timestamp(ustarts[j])]
        cols.append(p.rename(f"{u}_{j}"))
    return pd.concat(cols, axis=1).mean(axis=1).dropna()


def vrp_monthly() -> pd.Series:
    v = core.vix().reindex(CAL).ffill()
    x = R["SPY"].reindex(CAL)
    per = CAL.to_period("M")
    rv = (x ** 2).groupby(per).sum()
    n = x.groupby(per).count()
    vend = v.groupby(per).last().shift(1)
    k = (vend / 100) ** 2 * n / 252
    out = (k - rv).dropna()
    out.index = out.index.to_timestamp("M")
    return out.rename("short_varswap_proxy")


def weekly(r: pd.Series) -> pd.Series:
    return core.compound(r.to_frame(), "W-FRI").iloc[:, 0].dropna()


def incremental(y: pd.Series, X: pd.DataFrame, a=None, b=None, ff=True) -> dict:
    """Weekly regression of strategy y on baselines (+ FF5+UMD+STR weekly); NW t of the intercept."""
    yw = weekly(y)
    Xw = pd.concat([weekly(X[c]).rename(c) for c in X.columns], axis=1)
    df = pd.concat([yw.rename("y"), Xw], axis=1)
    if ff:
        F = core.factors("w")[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]]
        df = pd.concat([df, F], axis=1)
    df = df.dropna()
    if a:
        df = df.loc[a:b]
    if len(df) < 60:
        return {"n": int(len(df))}
    lags = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    m = sm.OLS(df["y"], sm.add_constant(df.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"alpha_ann_pct": float(m.params["const"] * 52 * 100), "alpha_t": float(m.tvalues["const"]),
            "betas": {c: round(float(m.params[c]), 3) for c in df.columns if c != "y"},
            "tstats": {c: round(float(m.tvalues[c]), 2) for c in df.columns if c != "y"},
            "r2": float(m.rsquared), "n_weeks": int(len(df)), "start": str(df.index.min().date()),
            "end": str(df.index.max().date())}


# =============================================================================================== (5) replication
def replication(fund: str, und: str, L: float, start: str | None = None) -> dict:
    d = pd.concat([R[fund], R[und], RF], axis=1, keys=["f", "u", "rf"]).dropna()
    if start:
        d = d.loc[start:]
    x, y = d.u - d.rf, d.f - d.rf
    if L > 0:
        syn = L * x - (L - 1) * 0.005 / 252                  # borrow (L-1) at RF + 0.5%
        turn = L * (L - 1) * d.u.abs()                        # daily rebalancing of the synthetic
    else:
        syn = L * x - abs(L) * 0.003 / 252                    # short |L| x underlying, borrow 0.3%/yr
        turn = abs(L) * (abs(L) + 1) * d.u.abs()
    diff = syn - y                                            # long synthetic, short the fund (excess)
    net = diff - turn * cost_bps(und) / 1e4 - cost_bps(fund) / 1e4 * turn / abs(L)   # + re-matching the short
    yr = net.groupby(net.index.year)
    return {"fund": fund, "underlying": und, "L": L, "start": str(d.index.min().date()),
            "mean_ann_pct_gross": float(diff.mean() * 252 * 100), "mean_ann_pct_net_costs": float(net.mean() * 252 * 100),
            "tracking_error_ann_pct": float(diff.std() * np.sqrt(252) * 100), "t_nw": core.nw_tstat(net),
            "sharpe_before_borrow": float(net.mean() / net.std() * np.sqrt(252)),
            "breakeven_borrow_pct": float(net.mean() * 252 * 100),
            "by_year_pct": {int(k): round(float(v.mean() * 252 * 100), 2) for k, v in yr},
            "validation_2017_2026_pct": float(net.loc["2017":].mean() * 252 * 100)}


# =============================================================================================== figures
def fig_theory(th: pd.DataFrame):
    z = th[(th.source == "proxy") & (th.n >= 200)]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for cat, col in [("letf_index", "C0"), ("letf_sector", "C1"), ("letf_rates", "C2"), ("letf_commod", "C4"), ("letf_stock", "C3")]:
        zz = z[z.fund.map(META.category) == cat]
        ax[0].scatter(zz.theory_d2_pct, zz.realized_drag_pct, s=12, c=col, label=cat, alpha=0.7)
        ax[1].scatter(zz.exact_pct, zz.realized_drag_pct - zz.exact_pct, s=12, c=col, alpha=0.7)
    lim = [min(z.theory_d2_pct.min(), z.realized_drag_pct.min()) - 5, 5]
    ax[0].plot(lim, lim, "k--", lw=1)
    ax[0].set_xlabel("one-loop theory  -L(L-1)/2 * sum x^2  (% per year)")
    ax[0].set_ylabel("realized drag  log V_L - L log V_U - (1-L) log B  (%)")
    ax[0].legend(fontsize=8)
    ax[0].set_title("Volatility drag: realized vs one-loop theory (fund-years)")
    ax[1].axhline(0, c="k", lw=0.8)
    ax[1].set_xlabel("exact daily-rebalancing drag (%)")
    ax[1].set_ylabel("realized - exact = fees + swap spreads + tracking (%)")
    ax[1].set_title("Residual after the exact drag")
    fig.tight_layout()
    fig.savefig(RES / "fig_N3_drag_theory.png", dpi=120)
    plt.close(fig)


def fig_cum(series: dict, fname: str, title: str):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for k, r in series.items():
        ax.plot((1 + r).cumprod(), label=k, lw=1.2)
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(private_figure(fname), dpi=120)  # only caller: fig_N3_cum_core.png, withdrawn from results/
    plt.close(fig)


def fig_rg(rg: dict, syn_gspc_m: pd.Series):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for k, d in rg.items():
        hs = [int(h) for h in d]
        act = [d[str(h)]["actual"] for h in hs]
        lo = [d[str(h)]["placebo_p05"] for h in hs]
        hi = [d[str(h)]["placebo_p95"] for h in hs]
        l, = ax[0].plot(hs, act, "o-", label=k)
        ax[0].fill_between(hs, lo, hi, color=l.get_color(), alpha=0.15)
    ax[0].set_xscale("log")
    ax[0].axhline(0, c="k", lw=0.8)
    ax[0].set_xlabel("holding / reset period h (trading days)")
    ax[0].set_ylabel("synthetic +-3x pair-short gamma P&L (%/yr, gross)")
    ax[0].set_title("RG flow in time: P&L(h) = 9/2 [Q - Y^2]; band = within-year shuffle 5-95%")
    ax[0].legend(fontsize=8)
    c = syn_gspc_m.cumsum() * 100
    ax[1].plot(c.index, c.values, lw=1)
    ax[1].set_title("S&P 500 synthetic +-3x pair short, monthly reset, cumulative sum of returns (%)")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(private_figure("fig_N3_rg_synthetic.png"), dpi=120)  # withdrawn from results/ (data-terms audit)
    plt.close(fig)


def fig_decomp(dec: pd.DataFrame):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].scatter(dec.pred * 100, dec.actual * 100, s=10)
    lim = [dec[["pred", "actual"]].min().min() * 100 - 1, dec[["pred", "actual"]].max().max() * 100 + 1]
    ax[0].plot(lim, lim, "k--", lw=0.8)
    ax[0].set_xlabel("fee carry (daily pair) + exact gamma from underlyings (%/month)")
    ax[0].set_ylabel("realized core-11 monthly pair-short return (%)")
    ax[0].set_title("Monthly-reset pair short: realized vs diagrammatic prediction")
    ax[1].bar(["loop  +cQ", "trend  -cY^2", "total"], [dec.loop.mean() * 1200, dec.trend.mean() * 1200,
                                                       (dec.loop + dec.trend).mean() * 1200])
    ax[1].set_ylabel("%/yr (core-11 underlyings, second order)")
    ax[1].set_title("The drag harvest (loop) is mostly cancelled by the trend term")
    fig.tight_layout()
    fig.savefig(RES / "fig_N3_decomposition.png", dpi=120)
    plt.close(fig)


# =============================================================================================== main
SYN_PERIODS = {"full": ("1900-01-01", "2026-12-31"), "design_le2007": ("1900-01-01", "2007-12-31"),
               "validation_2008_2026": ("2008-01-01", "2026-12-31"), "recent_2015_2026": ("2015-01-01", "2026-12-31"),
               "1928_1959": ("1928-01-01", "1959-12-31"), "1960_1989": ("1960-01-01", "1989-12-31"),
               "1990_1999": ("1990-01-01", "1999-12-31"), "2000_2007": ("2000-01-01", "2007-12-31")}


def compact(res: dict) -> dict:
    b, rl = res["b0"], res["realistic"]

    def g(d, k, f):
        v = d.get(k, {}).get(f)
        return None if v is None or (isinstance(v, float) and not np.isfinite(v)) else round(float(v), 3)
    return {"start": res["start"], "sharpe_full_b0": g(b, "full", "sharpe"), "mean_full_b0_pct": g(b, "full", "mean_ann_pct"),
            "t_full_b0": g(b, "full", "t_nw"), "sharpe_val_b0": g(b, "validation_2017_2026", "sharpe"),
            "mean_val_b0_pct": g(b, "validation_2017_2026", "mean_ann_pct"), "t_val_b0": g(b, "validation_2017_2026", "t_nw"),
            "sharpe_2018_b0": g(b, "y2018_2026", "sharpe"), "max_dd_pct": g(b, "full", "max_dd_pct"),
            "worst_month_pct": g(b, "full", "worst_month_pct"), "skew_monthly": g(b, "full", "skew_monthly"),
            "breakeven_borrow_full_pct": round(res["breakeven_borrow_pct"].get("full", np.nan), 2),
            "breakeven_borrow_val_pct": round(res["breakeven_borrow_pct"].get("validation_2017_2026", np.nan), 2),
            "sharpe_full_realistic": g(rl, "full", "sharpe"), "sharpe_val_realistic": g(rl, "validation_2017_2026", "sharpe"),
            "k_min_equity_per_gross": round(res["margin"]["k_min_equity_per_gross"], 3),
            "max_gross_over_equity": round(res["margin"]["max_gross_over_equity"], 3),
            "n_ruin_periods": res["margin"]["n_ruin_periods"], "episodes_pct": {k: round(v, 1) for k, v in res["episodes_cum_pct_b0"].items()}}


def main():
    global N_VARIANTS
    J = {"id": "N3", "name": NAME, "protocol": {
        "rebalancing_candidates_fixed_a_priori": ["D (every close)", "W (last close of week)", "M (last close of month)"],
        "weights": "delta-neutral |w_b| L_b = |w_s| |L_s|, equal capital per available pair, gross short = 1 x equity",
        "costs_one_way_bps": "tier-1 index LETFs 2, 2x index 3, other LETFs 5, single-stock LETFs 4, VIXY 4, ETFs 0.5-3",
        "borrow": "grid 0-50%/yr on short market value; 'realistic' = index LETF 3, sector/commodity 8, rates 5, single-stock 25",
        "rebate": "short proceeds earn RF (institutional); retail without rebate = borrow + RF",
        "returns": "excess of RF, per unit of gross short exposure; validation 2017-2026, design 2008-2016"}}

    # ------------------------------------------------------------------ (1) theory
    th_df, th_sum = part1_theory(CORE + EXTRA + SINGLE)
    th_df.to_csv(RES / f"{NAME}_theory_fund_years.csv", index=False)
    z = th_df[(th_df.source == "proxy") & (th_df.n >= 200)].copy()
    z["cat"] = z.fund.map(META.category)
    cat_reg = {}
    for cat, zz in z.groupby("cat"):
        if len(zz) < 8:
            continue
        m2 = sm.OLS(zz.realized_drag_pct, sm.add_constant(zz.theory_d2_pct)).fit()
        mx = sm.OLS(zz.realized_drag_pct, sm.add_constant(zz.exact_pct)).fit()
        cat_reg[cat] = {"n_fund_years": int(len(zz)), "slope_d2": float(m2.params.iloc[1]), "slope_d2_se": float(m2.bse.iloc[1]),
                        "intercept_d2_pct": float(m2.params.iloc[0]), "r2_d2": float(m2.rsquared),
                        "slope_exact": float(mx.params.iloc[1]), "intercept_exact_pct": float(mx.params.iloc[0]),
                        "r2_exact": float(mx.rsquared), "mean_fees_tracking_pct": float(zz.fees_tracking_pct.mean()),
                        "max_abs_cubic_pct": float(zz.cubic_d3_pct.abs().max())}
    requested = ["TQQQ", "SQQQ", "UPRO", "SPXU", "SPXL", "SPXS", "SOXL", "SOXS", "TNA", "TZA", "FAS", "FAZ", "LABU",
                 "LABD", "TECL", "TECS", "NUGT", "DUST", "TMF", "TMV", "YINN", "YANG", "TSLL", "TSLZ", "TSLQ", "NVDL",
                 "NVD", "NVDQ", "MSTU", "MSTZ"]
    per_fund = {}
    for f in requested:
        src = "proxy" if f in PROXY_OK else "pair"
        zz = th_df[(th_df.fund == f) & (th_df.source == src)]
        if not len(zz):
            continue
        fy = zz[zz.n >= 200]
        d = {"source": src, "n_years": int(len(zz)), "mean_realized_drag_pct": float(zz.realized_drag_pct.mean()),
             "mean_theory_d2_pct": float(zz.theory_d2_pct.mean()), "mean_cubic_pct": float(zz.cubic_d3_pct.mean()),
             "max_abs_cubic_pct": float(zz.cubic_d3_pct.abs().max()), "mean_fees_tracking_pct": float(zz.fees_tracking_pct.mean())}
        if len(fy) >= 3:
            d["corr_realized_vs_theory"] = float(fy.realized_drag_pct.corr(fy.theory_d2_pct))
            d["slope_realized_on_theory"] = float(np.polyfit(fy.theory_d2_pct, fy.realized_drag_pct, 1)[0])
        per_fund[f] = d
    tq = th_df[(th_df.fund.isin(["TQQQ", "SQQQ"])) & (th_df.source == "proxy")][
        ["fund", "year", "n", "realized_drag_pct", "theory_d2_pct", "cubic_d3_pct", "exact_pct", "fees_tracking_pct",
         "realized_var_ann"]].round(3)
    J["part1_theory"] = {"pooled": th_sum, "by_category_proxy": cat_reg, "per_fund": per_fund,
                         "tqqq_sqqq_by_year": tq.to_dict("records"),
                         "single_stock_leverage_change_dates": {t: str(change_date(t).date()) for t in LEV_CHANGE}}
    fig_theory(th_df)
    log("part 1 done")

    # ------------------------------------------------------------------ (2) pair strategies
    sets = {"core11": CORE, "index4": [CORE[0], CORE[1], CORE[2], CORE[4]],
            "other7": [CORE[i] for i in (3, 5, 6, 7, 8, 9, 10)], "single10": SINGLE}
    strat, R0, RRr, OUTS = {}, {}, {}, {}
    for sname, pl in sets.items():
        for fq in ("D", "W", "M"):
            out = eval_pairs(pl, fq)
            N_VARIANTS += 1
            res, r0, rr = summarize(out, f"{sname}_{fq}")
            strat[f"{sname}_{fq}"] = res
            R0[f"{sname}_{fq}"], RRr[f"{sname}_{fq}"], OUTS[f"{sname}_{fq}"] = r0, rr, out
    for fq in ("W", "M"):
        out = eval_pairs(CORE, fq, offset=1)
        N_VARIANTS += 1
        res, r0, rr = summarize(out, f"core11_{fq}_lag1")
        strat[f"core11_{fq}_lag1"] = res
        R0[f"core11_{fq}_lag1"] = r0
    out = eval_pairs(CORE, "M", band=1.5)
    N_VARIANTS += 1
    res, r0, rr = summarize(out, "core11_M_band1.5")
    strat["core11_M_band1.5"] = res
    R0["core11_M_band1.5"] = r0
    log("pair portfolios done")
    per_pair = {}
    for tag, pl in (("core", CORE), ("extra", EXTRA), ("single", SINGLE)):
        for p in pl:
            for fq in ("D", "W", "M"):
                out = eval_pairs([p], fq)
                N_VARIANTS += 1
                res, _, _ = summarize(out, f"{p[0]}/{p[1]}_{fq}")
                per_pair[f"{p[0]}/{p[1]}_{fq}"] = {"group": tag, **compact(res)}
    log("per-pair done")
    J["part2_strategies"] = strat
    J["part2_per_pair"] = per_pair

    # ------------------------------------------------------------------ (2b) synthetic pairs, placebo, RG
    syn = {}
    SYNR = {}
    for u in ("^GSPC", "^NDX", "^RUT", "SPY", "QQQ", "IWM"):
        for fq in ("W", "M"):
            o = synthetic_pairs([u], fq)
            N_VARIANTS += 1
            idx = o["idx"]
            rg = pd.Series(o["r"], idx)[o["held"]]
            rep = rg - pd.Series(o["rep_cost"] + o["short_borrow_rep"], idx)[o["held"]]
            SYNR[f"{u}_{fq}"] = rep
            syn[f"{u}_{fq}"] = {"gross_gamma": {k: stats(rg.loc[a:b], alpha=False) for k, (a, b) in SYN_PERIODS.items()
                                                if len(rg.loc[a:b]) > 250},
                                "underlying_replication_net": period_stats(rep, {k: v for k, v in SYN_PERIODS.items()
                                                                                 if len(rep.loc[v[0]:v[1]]) > 250}),
                                "replication_cost_ann_pct": float(o["rep_cost"][o["held"]].mean() * 252 * 100),
                                "replication_turnover_per_year": float(o["rep_turn"][o["held"]].mean() * 252),
                                "n_ruin_periods": int(o["ruin"].sum())}
    for fq in ("W", "M"):
        o = synthetic_pairs(SYN_CORE, fq)
        N_VARIANTS += 1
        idx = o["idx"]
        rg = pd.Series(o["r"], idx)[o["held"]]
        rep = rg - pd.Series(o["rep_cost"] + o["short_borrow_rep"], idx)[o["held"]]
        SYNR[f"core10_{fq}"] = rep
        rl1 = pd.Series(o["r_rep_lag1"], idx)[o["held"]] - pd.Series(o["rep_cost"] + o["short_borrow_rep"], idx)[o["held"]]
        SYNR[f"core10_{fq}_lag1"] = rl1
        syn[f"core10_{fq}_replication_1day_lag"] = period_stats(rl1, {k: v for k, v in SYN_PERIODS.items()
                                                                      if len(rl1.loc[v[0]:v[1]]) > 250})
        N_VARIANTS += 1
        syn[f"core10_{fq}"] = {"gross_gamma": {k: stats(rg.loc[a:b], alpha=False) for k, (a, b) in SYN_PERIODS.items()
                                               if len(rg.loc[a:b]) > 250},
                               "underlying_replication_net": period_stats(rep, {k: v for k, v in SYN_PERIODS.items()
                                                                                if len(rep.loc[v[0]:v[1]]) > 250}),
                               "replication_cost_ann_pct": float(o["rep_cost"][o["held"]].mean() * 252 * 100)}
    # synthetic twin of the actual core-11 portfolio (same underlyings, same start dates), gamma only
    X_, LV_, AV_, _ = build_pairs(CORE, CAL)
    ust = [str(CAL[np.argmax(AV_[:, j])].date()) for j in range(len(CORE))]
    SYN11 = {}
    for fq in ("W", "M"):
        o = synthetic_pairs([p[2] for p in CORE], fq, start=min(ust), ustarts=ust)
        SYN11[fq] = pd.Series(o["r"], o["idx"])[o["held"]]
    log("synthetic done")
    # placebo (within-year shuffle) ------------------------------------------------
    pl_periods = {"pre1990": ("1928-01-01", "1989-12-31"), "design_le2007": ("1928-01-01", "2007-12-31"),
                  "validation_2008_2026": ("2008-01-01", "2026-12-31"), "y2017_2026": ("2017-01-01", "2026-12-31")}
    placebo = {}
    for u, B in (("^GSPC", 500), ("SPY", 500), ("QQQ", 500)):
        x = underlying_returns(u)
        x = x - rf_on(x.index)
        for fq in ("W", "M"):
            pp = {k: v for k, v in pl_periods.items() if len(x.loc[v[0]:v[1]]) > 500}
            placebo[f"{u}_{fq}"] = placebo_test(x, fq, B, pp)
            N_VARIANTS += 1
    panel = pd.concat([underlying_returns(u).rename(u) for u in SYN_CORE], axis=1).loc["2007-01-01":]
    panel = panel.sub(rf_on(panel.index), axis=0).fillna(0.0)
    placebo["core10_panel_M"] = placebo_test(panel, "M", 500, {"validation_2008_2026": ("2008-01-01", "2026-12-31"),
                                                               "y2017_2026": ("2017-01-01", "2026-12-31")})
    placebo["core10_panel_W"] = placebo_test(panel, "W", 500, {"validation_2008_2026": ("2008-01-01", "2026-12-31"),
                                                               "y2017_2026": ("2017-01-01", "2026-12-31")})
    J["part2b_placebo_within_year_shuffle"] = placebo
    # RG curve in h ------------------------------------------------------------------
    rgc = {}
    for lab, u, a, b in (("SPY 1993-2026", "SPY", "1993", "2026"), ("S&P500 1928-1989", "^GSPC", "1928", "1989"),
                         ("S&P500 1990-2026", "^GSPC", "1990", "2026"), ("QQQ 1999-2026", "QQQ", "1999", "2026")):
        x = underlying_returns(u).loc[a:b]
        x = (x - rf_on(x.index)).values
        yrs = underlying_returns(u).loc[a:b].index.year.values
        d = {}
        for h in (1, 2, 3, 5, 10, 21, 42, 63, 126, 252):
            st = np.arange(0, len(x), h)
            ppy = 252 / h
            act = period_pnl_sym(x, st).mean() * ppy * 100
            pls = [period_pnl_sym(x[np.lexsort((RNG.random(len(x)), yrs))], st).mean() * ppy * 100 for _ in range(150)]
            d[str(h)] = {"actual": float(act), "placebo_mean": float(np.mean(pls)),
                         "placebo_p05": float(np.percentile(pls, 5)), "placebo_p95": float(np.percentile(pls, 95))}
        rgc[lab] = d
    J["part2b_rg_flow_h"] = rgc
    lvt = {}
    for u in ("SPY", "QQQ", "^GSPC", "IWM"):
        x = underlying_returns(u)
        x = x - rf_on(x.index)
        for fq in ("W", "M"):
            lvt[f"{u}_{fq}"] = loop_vs_trend(x, fq, periods={k: v for k, v in SYN_PERIODS.items() if len(x.loc[v[0]:v[1]]) > 500})
    J["part2b_loop_vs_trend"] = lvt
    # worst / best months of the S&P synthetic (tail risk incl. 1929, 1987, 2008)
    gm = (1 + SYNR["^GSPC_M"]).resample("ME").prod() - 1
    spx_m = (1 + underlying_returns("^GSPC")).resample("ME").prod() - 1
    J["part3_synthetic_sp500_tails"] = {
        "worst_months": [{"month": str(k.date())[:7], "pair_short_pct": round(float(v) * 100, 1),
                          "sp500_pct": round(float(spx_m.get(k, np.nan)) * 100, 1)} for k, v in gm.nsmallest(10).items()],
        "best_months": [{"month": str(k.date())[:7], "pair_short_pct": round(float(v) * 100, 1),
                         "sp500_pct": round(float(spx_m.get(k, np.nan)) * 100, 1)} for k, v in gm.nlargest(10).items()],
        "monthly_skew": float(gm.skew()), "share_positive_months": float((gm > 0).mean())}
    # single-stock synthetic (L = 2, gamma only), exploratory
    ss = {}
    for u in ("TSLA", "NVDA", "MSTR", "AAPL", "AMZN", "MSFT", "GOOGL", "META", "COIN"):
        o = synthetic_pairs([u], "M", L=2.0)
        N_VARIANTS += 1
        rg = pd.Series(o["r"], o["idx"])[o["held"]]
        ss[u] = {k: stats(rg.loc[a:b], alpha=False) for k, (a, b) in
                 {"full": ("1990", "2026"), "recent_2015_2026": ("2015", "2026"), "y2022_2026": ("2022", "2026")}.items()
                 if len(rg.loc[a:b]) > 250}
        ss[u]["n_ruin_periods"] = int(o["ruin"].sum())
    syn["single_stock_L2_M_gamma_only"] = ss
    J["part2b_synthetic"] = syn
    log("placebo / RG done")

    # ------------------------------------------------------------------ (4) baselines
    base = {}
    sv_d, sv_sexp = single_leg("VIXY", -1.0, "D", 4e-4)
    sv_m, sv_msexp = single_leg("VIXY", -1.0, "M", 4e-4)
    BL = {"short_VIXY_D": sv_d, "short_VIXY_D_b3": sv_d - 0.03 / 252 * sv_sexp, "short_VIXY_M": sv_m,
          "long_SVXY": (R["SVXY"] - RF).dropna(), "long_SVIX": (R["SVIX"] - RF).dropna(),
          "BFLY_excess": cboe_excess("BFLY"), "CNDR_excess": cboe_excess("CNDR"), "PUT_excess": cboe_excess("PUT"),
          "rev1_core11": rev1_series([p[2] for p in CORE], ust), "rev1_SPY": rev1_series(["SPY"]),
          "rev1_QQQ": rev1_series(["QQQ"])}
    for k, r in BL.items():
        base[k] = period_stats(r)
    N_VARIANTS += len(BL)
    vrp = vrp_monthly()
    base["short_varswap_proxy_monthly"] = {"mean_var_units_per_month": float(vrp.mean()),
                                           "sharpe_ann": float(vrp.mean() / vrp.std() * np.sqrt(12)),
                                           "skew": float(vrp.skew())}
    J["part4_baselines"] = base
    # correlations (weekly) and incremental regressions
    allw = pd.concat({k: weekly(v) for k, v in {**{f"core11_{f}": R0[f"core11_{f}"] for f in "DWM"},
                                                   "short_VIXY_D": BL["short_VIXY_D"], "BFLY": BL["BFLY_excess"],
                                                   "PUT": BL["PUT_excess"], "rev1_core11": BL["rev1_core11"],
                                                   "syn_core11_M": SYN11["M"]}.items()}, axis=1)
    allw = pd.concat([allw, core.factors("w")[["MKT", "STR"]]], axis=1).loc["2011-01-07":"2026-10-30"].dropna()
    J["part4_weekly_correlations_2011_2026"] = allw.corr().round(3).to_dict()
    mret = (1 + R0["core11_M"]).resample("ME").prod() - 1
    vrp_c = pd.concat([mret.rename("core11_M"), vrp], axis=1).dropna()
    J["part4_corr_core11M_vs_varswap_monthly"] = float(vrp_c.corr().iloc[0, 1])
    regs = {}
    Xb = pd.concat({"core11_D": R0["core11_D"], "short_VIXY_D": BL["short_VIXY_D"], "BFLY": BL["BFLY_excess"],
                    "rev1_core11": BL["rev1_core11"]}, axis=1)
    for fq in ("W", "M"):
        regs[f"core11_{fq}_on_D_VIXY_BFLY_rev1_FF7_full"] = incremental(R0[f"core11_{fq}"], Xb)
        regs[f"core11_{fq}_on_D_VIXY_BFLY_rev1_FF7_validation"] = incremental(R0[f"core11_{fq}"], Xb, "2017-01-01", "2026-12-31")
        regs[f"core11_{fq}_on_D_rev1_FF7_full"] = incremental(R0[f"core11_{fq}"], Xb[["core11_D", "rev1_core11"]])
        regs[f"core11_{fq}_on_D_rev1_FF7_validation"] = incremental(R0[f"core11_{fq}"], Xb[["core11_D", "rev1_core11"]],
                                                                    "2017-01-01", "2026-12-31")
        regs[f"core11_{fq}_on_D_FF7_validation"] = incremental(R0[f"core11_{fq}"], Xb[["core11_D"]], "2017-01-01", "2026-12-31")
        regs[f"core11_{fq}_on_D_and_synthetic_gamma_twin"] = incremental(
            R0[f"core11_{fq}"], pd.concat({"core11_D": R0["core11_D"], "syn_gamma": SYN11[fq]}, axis=1), ff=False)
    for u in ("SPY", "QQQ", "^GSPC"):
        xr = rev1_series([u])
        regs[f"syn_{u}_M_rep_on_rev1_FF7_full"] = incremental(SYNR[f"{u}_M"], pd.concat({"rev1": xr}, axis=1))
        regs[f"syn_{u}_M_rep_on_rev1_FF7_validation"] = incremental(SYNR[f"{u}_M"], pd.concat({"rev1": xr}, axis=1),
                                                                    "2008-01-01", "2026-12-31")
    # robust variants: no carry regressor (collinear with rev1 through March 2020), gamma-only differences, ex-2020
    ex20 = lambda r: r[~((r.index >= "2020-02-15") & (r.index <= "2020-04-30"))]  # noqa: E731
    rv1 = BL["rev1_core11"]
    for fq in ("W", "M"):
        gam = (R0[f"core11_{fq}"] - R0["core11_D"]).dropna()
        regs[f"core11_{fq}_minus_D_gamma_on_rev1_FF7_validation"] = incremental(gam, pd.concat({"rev1_core11": rv1}, axis=1),
                                                                                "2017-01-01", "2026-12-31")
        regs[f"core11_{fq}_minus_D_gamma_on_rev1_FF7_full"] = incremental(gam, pd.concat({"rev1_core11": rv1}, axis=1))
        regs[f"core11_{fq}_on_rev1_FF7_validation_ex2020FebApr"] = incremental(
            ex20(R0[f"core11_{fq}"]), pd.concat({"rev1_core11": ex20(rv1)}, axis=1), "2017-01-01", "2026-12-31")
        regs[f"core11_{fq}_on_rev1_FF7_validation"] = incremental(R0[f"core11_{fq}"], pd.concat({"rev1_core11": rv1}, axis=1),
                                                                  "2017-01-01", "2026-12-31")
        r10 = rev1_series(SYN_CORE)
        regs[f"syn_core10_{fq}_rep_on_rev1_FF7_validation_2008"] = incremental(SYNR[f"core10_{fq}"], pd.concat({"rev1": r10}, axis=1),
                                                                             "2008-01-01", "2026-12-31")
        regs[f"syn_core10_{fq}_rep_on_rev1_FF7_full"] = incremental(SYNR[f"core10_{fq}"], pd.concat({"rev1": r10}, axis=1))
        regs[f"syn_core10_{fq}_rep_on_rev1_FF7_recent_2015"] = incremental(SYNR[f"core10_{fq}"], pd.concat({"rev1": r10}, axis=1),
                                                                         "2015-01-01", "2026-12-31")
    J["part4_corr_daily_carry_vs_rev1"] = {
        "weekly_all": float(pd.concat([weekly(R0["core11_D"]), weekly(rv1)], axis=1).dropna().corr().iloc[0, 1]),
        "weekly_ex2020FebApr": float(pd.concat([weekly(ex20(R0["core11_D"])), weekly(ex20(rv1))], axis=1).dropna().corr().iloc[0, 1]),
        "daily_spearman": float(pd.concat([R0["core11_D"], rv1], axis=1).dropna().corr(method="spearman").iloc[0, 1])}
    regs["syn_core10_M_rep_on_rev1_VIXY_BFLY_FF7_2011"] = incremental(
        SYNR["core10_M"], pd.concat({"rev1": rev1_series(SYN_CORE), "short_VIXY_D": BL["short_VIXY_D"],
                                     "BFLY": BL["BFLY_excess"]}, axis=1))
    # carry legs, sub-baskets, net-of-borrow and single-stock variants against the same baselines
    Xv = Xb[["short_VIXY_D", "BFLY", "rev1_core11"]]
    for lab in ("core11_D", "index4_D", "other7_D", "core11_M_lag1"):
        regs[f"{lab}_on_VIXY_BFLY_rev1_FF7_validation"] = incremental(R0[lab], Xv, "2017-01-01", "2026-12-31")
    regs["core11_D_on_VIXY_BFLY_rev1_FF7_full"] = incremental(R0["core11_D"], Xv)
    for grp in ("index4", "other7", "core11"):
        for fq in ("W", "M"):
            if grp != "core11":
                regs[f"{grp}_{fq}_on_D_VIXY_BFLY_rev1_FF7_validation"] = incremental(
                    R0[f"{grp}_{fq}"], pd.concat({f"{grp}_D": R0[f"{grp}_D"], **{c: Xv[c] for c in Xv.columns}}, axis=1),
                    "2017-01-01", "2026-12-31")
            # robust: carry coefficient fixed at 1 (the D regressor is collinear with rev1 through March-2020 tracking noise)
            gmd = (R0[f"{grp}_{fq}"] - R0[f"{grp}_D"]).dropna()
            regs[f"{grp}_{fq}_minus_D_gamma_on_VIXY_BFLY_rev1_FF7_validation"] = incremental(gmd, Xv, "2017-01-01", "2026-12-31")
    for fq in ("D", "W", "M"):
        regs[f"core11_{fq}_realistic_borrow_on_VIXY_BFLY_rev1_FF7_validation"] = incremental(
            RRr[f"core11_{fq}"], Xv, "2017-01-01", "2026-12-31")
        regs[f"single10_{fq}_on_VIXY_BFLY_rev1_FF7_2022"] = incremental(R0[f"single10_{fq}"], Xv)
    J["part4_incremental_regressions_weekly"] = regs
    log("baselines done")

    # ------------------------------------------------------------------ decomposition of the actual monthly P&L
    outM, outD = OUTS["core11_M"], OUTS["core11_D"]
    gM = pd.Series(outM["r"], outM["idx"])[outM["held"]]
    gD = pd.Series(outD["r"], outD["idx"])[outD["held"]]
    mM = (1 + gM).resample("ME").prod() - 1
    mD = (1 + gD).resample("ME").prod() - 1
    mS = (1 + SYN11["M"]).resample("ME").prod() - 1
    # second-order loop / trend terms over the available core underlyings
    loops, trends = [], []
    for j, (b_, s_, u) in enumerate(CORE):
        x = (underlying_returns(u) - RF).loc[ust[j]:]
        x = x[x.index > pd.Timestamp(ust[j])]
        per = x.index.to_period("M")
        loops.append((4.5 * (x ** 2).groupby(per).sum()).rename(j))
        trends.append((-4.5 * x.groupby(per).sum() ** 2).rename(j))
    lp = pd.concat(loops, axis=1).mean(axis=1)
    tr = pd.concat(trends, axis=1).mean(axis=1)
    lp.index = lp.index.to_timestamp("M")
    tr.index = tr.index.to_timestamp("M")
    dec = pd.concat([mM.rename("actual"), mD.rename("carry"), mS.rename("gamma"), lp.rename("loop"), tr.rename("trend")],
                    axis=1).dropna()
    dec = dec.iloc[1:]
    dec["pred"] = dec.carry + dec.gamma
    mreg = sm.OLS(dec.actual, sm.add_constant(dec[["carry", "gamma"]])).fit()
    J["decomposition_core11_monthly"] = {
        "n_months": int(len(dec)), "mean_actual_ann_pct": float(dec.actual.mean() * 1200),
        "mean_carry_ann_pct": float(dec.carry.mean() * 1200), "mean_gamma_exact_ann_pct": float(dec.gamma.mean() * 1200),
        "mean_loop_term_ann_pct": float(dec.loop.mean() * 1200), "mean_trend_term_ann_pct": float(dec.trend.mean() * 1200),
        "slope_carry": float(mreg.params["carry"]), "slope_gamma": float(mreg.params["gamma"]),
        "intercept_ann_pct": float(mreg.params["const"] * 1200), "r2": float(mreg.rsquared),
        "corr_actual_pred": float(dec.actual.corr(dec.pred)),
        "gamma_share_of_months_top5_pct": float(dec.gamma.nlargest(5).sum() / dec.gamma.sum() * 100),
        "mean_actual_ex_top5_months_ann_pct": float(dec.actual.drop(dec.actual.nlargest(5).index).mean() * 1200)}
    fig_decomp(dec)

    # ------------------------------------------------------------------ (5) replication
    rep = {}
    for f, u, L, st in (("TQQQ", "QQQ", 3, None), ("SQQQ", "QQQ", -3, None), ("UPRO", "SPY", 3, None), ("SPXU", "SPY", -3, None),
                        ("SPXL", "SPY", 3, None), ("SPXS", "SPY", -3, None), ("TNA", "IWM", 3, None), ("TZA", "IWM", -3, None),
                        ("SOXL", "SOXX", 3, "2021-07-01"), ("SOXS", "SOXX", -3, "2021-07-01"), ("TECL", "XLK", 3, None),
                        ("LABU", "XBI", 3, None)):
        rep[f] = replication(f, u, L, st)
    J["part5_replication_long_synthetic_short_fund"] = rep
    N_VARIANTS += len(rep)
    log("replication done")

    # ------------------------------------------------------------------ figures + series
    fig_cum({"core11 D (fee carry), b=0": R0["core11_D"], "core11 W, b=0": R0["core11_W"], "core11 M, b=0": R0["core11_M"],
             "core11 M, realistic borrow": RRr["core11_M"], "core11 W, realistic borrow": RRr["core11_W"],
             "short VIXY (daily)": BL["short_VIXY_D"].loc["2008-11-20":], "CBOE BFLY excess": BL["BFLY_excess"].loc["2008-11-20":]},
            "fig_N3_cum_core.png", "Delta-neutral LETF pair shorts (core 11 pairs), net of trading costs; b = borrow fee")
    fig_rg(rgc, SYNR["^GSPC_M"])
    ser = pd.concat({**{f"{k}_b0": v for k, v in R0.items()}, **{f"{k}_realistic": v for k, v in RRr.items()},
                     **{f"syn_{k}": v for k, v in SYNR.items()}, **{k: v for k, v in BL.items()}}, axis=1)
    f_ser = private_path(f"{NAME}_daily_returns.csv.gz")   # daily series: private copy only, not published
    ser.to_csv(f_ser, compression="gzip")
    J["daily_return_series"] = f"{rel(f_ser)} (private, not published: daily series derived from licensed data)"
    J["n_variants_tried"] = N_VARIANTS
    J["runtime_sec"] = round(time.time() - T0, 1)
    core.save_json(J, NAME)
    log("saved", RES / f"{NAME}.json", "variants", N_VARIANTS)
    return J


if __name__ == "__main__":
    main()
