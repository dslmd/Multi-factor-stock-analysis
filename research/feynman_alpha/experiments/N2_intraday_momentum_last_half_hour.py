"""N2_intraday_momentum_last_half_hour: intraday momentum and the last half hour (hedging-demand feedback).

Diagram: a daily-rebalanced L-times leveraged fund must trade L(L-1) * AUM * r_t of underlying exposure near the close,
in the direction of the day's move (bull AND bear funds). In field-theory language this is an external current
J_i(t) = Gamma_i * r_i(t), Gamma_i = sum_k L_k(L_k-1) AUM_k / ADV_i, inserted at the close; the tree-level response is
r_last ~ chi * Gamma_i * r_sofar (momentum into the close), and the retarded propagator after the close tells us whether
the response is a transient (temporary impact -> post-close reversal) or permanent. Gao-Han-Li-Zhou (2018) found that
the first half-hour return predicts the last half hour; Baltussen-Da-Lammers-Martens (2021) link the effect to dealer
gamma hedging and leveraged-ETF rebalancing.

DATA: y3_hourly (730 trading days 2024-02-02 .. 2026-12-29), y3_5m (60 days 2026-10-06 .. 2026-12-29), y3_daily.
Bars are labelled by START time: the close of the 14:30 bar is the 15:30 price; the 15:30 bar ends at 16:00.
Exit price = OFFICIAL daily close (y3_daily_close; the last hourly/5-minute bar close differs from it by ~1 bp for SPY,
up to ~10 bp for low-priced LETFs). Previous close = official close of t-1 with the dividend added back on ex-dates
(adjclose/close ratio), so ex-dividend days do not create spurious 'so far' moves.

A-PRIORI SETTINGS (fixed before looking at results):
  signal       r_sofar = previous official close -> 15:30 (close of the 14:30 bar), incl. dividends
  target       r_last  = 15:30 -> official 16:00 close
  strategy     at 15:30 position sign(r_sofar) in each instrument, exit MOC; equal dollar weight across the
               instruments of a group; cost = round trip = 2 x one-way cost from the shared table (low / high end)
  vol scaling  sigma_i,t = trailing 60-day std of daily close-to-close total returns ending at t-1
  conditioning |z| = |r_sofar| / sigma_i,t bins [0, .5), [.5, 1), [1, 2), [2, inf); VIX(t-1) <= 20 vs > 20
  inference    circular block bootstrap over DAYS (block 10 trading days, B = 2000; whole cross-section resampled
               together, so pooled statistics are day-clustered); NW t for single time series
  placebo      13:30 -> 14:30 target with the signal prev close -> 13:30 (same construction one hour earlier)
PRE-REGISTERED PRIMARY TESTS:
  P1  strategy 'ALL' (the task universe: SPY QQQ IWM DIA, TQQQ SQQQ SOXL SOXS, 11 SPDRs, SMH, TSLA NVDA MSTR COIN,
      AAPL MSFT AMZN GOOGL META AVGO), net of the HIGH end of the cost table
  P2  LETF-intensity contrast: pooled vol-scaled slope(TSLA NVDA MSTR COIN) - slope(AAPL MSFT AMZN GOOGL META AVGO) > 0
  P3  post-close reversal: slope of ES=F / NQ=F 16:00->17:00 return on SPY / QQQ 15:30->16:00 return < 0
Everything else is exploratory (and counted in n_variants_tried). Only ~720 usable days of hourly data and ~57 days of
5-minute data exist: this is EXPLORATORY by the shared protocol (no strategy claim without longer data).

LONG-HISTORY EXTENSION (added AFTER the hourly results showed the opposite sign; no new parameters: the CFD tests copy the
hourly specifications): Dukascopy S&P 500 CFD 1-minute BID candles (futures-based quote, basis-adjusted to the cash level;
CFD 16:00 price vs official S&P 500 close: median |diff| 1.5 bp; last-half-hour return vs SPY's on overlap days: corr
0.9987). Downloaded one file per UTC day into data/cache_N2/duka_raw/ (the proxy throttled the download, so 2014-2022 is
an every-3rd-business-day systematic subsample plus whatever random-order fill completed; 2023-01..2024-03 contiguous).
Signal reference price = official index close of t-1. This is out-of-sample for the 2024-2026 sign flip (earlier period)
and a long-sample test of the original momentum hypothesis.
"""
from __future__ import annotations

import json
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

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

EXP = "N2_intraday_momentum_last_half_hour"
CACHE = ROOT / "data" / "cache_N2"
CACHE.mkdir(exist_ok=True)
FIG = core.RESULTS
T0 = time.time()

# ----------------------------------------------------------------------------- a-priori settings
LAST_DAY = pd.Timestamp("2026-12-29")      # 2026-12-30 is a partial (live) day in the download -> excluded
B = 2000
BLOCK = 10
SEED = 20261230
VOL_WIN = 60
ZBINS = [0, 0.5, 1.0, 2.0, np.inf]
VIX_CUT = 20.0

IDX = ["SPY", "QQQ", "IWM", "DIA"]
LETF = ["TQQQ", "SQQQ", "SOXL", "SOXS"]
SPDR = ["XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU", "XLRE", "XLC"]
SEMI = ["SMH"]
STK_HI = ["TSLA", "NVDA", "MSTR", "COIN"]
STK_LO = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "AVGO"]
G_HIGH = IDX + LETF + SPDR + SEMI + STK_HI       # task's 'large LETF AUM' group
G_LOW = STK_LO                                   # task's 'small LETF AUM relative to cap' group
ALL = G_HIGH + G_LOW
STK_X = ["TSLA", "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "AMD", "AVGO", "COIN", "MSTR", "PLTR", "NFLX", "MARA"]
APPX = ["UPRO", "SPXU", "TNA", "TZA", "TECL", "FAS", "LABU", "SOXX", "KRE", "XBI", "GDX", "TLT", "GLD", "USO", "HYG",
        "TSLL", "TSLQ", "NVDL", "MSTU", "CONL", "AAPU"]
HOURLY_EQ = sorted(set(ALL + STK_X + APPX))
GROUPS = {"IDX4": IDX, "LETF4": LETF, "SPDR11": SPDR, "SMH": SEMI, "STK_HI4": STK_HI, "STK_LO6": STK_LO,
          "G_HIGH": G_HIGH, "ALL": ALL}

MEGA = ["TSLA", "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "AVGO", "AMD", "NFLX"]
SS_LETF = ["TSLL", "TSLQ", "NVDL", "MSTU", "CONL", "AAPU"]


def cost_bp(t: str) -> tuple[float, float]:
    """One-way cost (low, high) in bp from the shared table.  SMH and SOXS are placed in the 1-3 bp bucket:
    SMH trades ~$3.0bn/day, SOXS ~$1.8bn/day over the sample, more than TNA ($0.5bn/day) which the table puts at 1-3 bp."""
    if t in IDX:
        return (0.5, 1.0)
    if t in SPDR or t in ("TLT", "GLD"):
        return (1.0, 2.0)
    if t in ("SMH", "SOXX", "TQQQ", "SQQQ", "UPRO", "SOXL", "TNA", "SOXS"):
        return (1.0, 3.0)
    if t in ("SPXU", "TZA", "TECL", "FAS", "LABU"):
        return (3.0, 10.0)
    if t in ("KRE", "XBI", "GDX", "USO", "HYG"):
        return (3.0, 5.0)
    if t in MEGA:
        return (1.0, 2.0)
    if t in ("COIN", "MSTR", "PLTR"):
        return (2.0, 5.0)
    if t == "MARA":
        return (3.0, 8.0)
    if t in SS_LETF:
        return (2.0, 5.0)
    return (3.0, 10.0)


VARIANTS: list[str] = []


def variant(name: str):
    if name not in VARIANTS:
        VARIANTS.append(name)


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


# ----------------------------------------------------------------------------- bootstrap helpers
RNG = np.random.default_rng(SEED)


def block_idx(T: int, b: int = B, L: int = BLOCK, rng=RNG) -> np.ndarray:
    nb = int(np.ceil(T / L))
    starts = rng.integers(0, T, size=(b, nb))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]) % T
    return idx.reshape(b, -1)[:, :T]


def day_xprod(y: pd.DataFrame, xs: list[pd.DataFrame], dates: pd.DatetimeIndex):
    """Per-day cross products for pooled OLS y ~ 1 + xs (cells with any NaN dropped).
    Returns XX (T,k,k), Xy (T,k), yy (T,), n (T,)."""
    k = len(xs) + 1
    Y = y.reindex(dates).values
    Xs = [x.reindex(index=dates, columns=y.columns).values for x in xs]
    ok = np.isfinite(Y)
    for X in Xs:
        ok &= np.isfinite(X)
    Yz = np.where(ok, Y, 0.0)
    cols = [ok.astype(float)] + [np.where(ok, X, 0.0) for X in Xs]
    T = len(dates)
    XX = np.empty((T, k, k))
    Xy = np.empty((T, k))
    for a in range(k):
        Xy[:, a] = (cols[a] * Yz).sum(1)
        for b_ in range(a, k):
            v = (cols[a] * cols[b_]).sum(1)
            XX[:, a, b_] = v
            XX[:, b_, a] = v
    return XX, Xy, (Yz ** 2).sum(1), ok.sum(1)


def pooled_ols(y: pd.DataFrame, xs: list[pd.DataFrame], dates: pd.DatetimeIndex, idx: np.ndarray | None = None,
               names: list[str] | None = None) -> dict:
    """Pooled OLS with day-block-bootstrap inference (cross-section resampled together)."""
    XX, Xy, yy, n = day_xprod(y, xs, dates)
    keep = n > 0
    XX, Xy, yy, n = XX[keep], Xy[keep], yy[keep], n[keep]
    T = len(n)
    if T < 30:
        return {"n_obs": int(n.sum()), "n_days": int(T)}
    beta = np.linalg.solve(XX.sum(0), Xy.sum(0))
    resid_ss = yy.sum() - 2 * beta @ Xy.sum(0) + beta @ XX.sum(0) @ beta
    ybar = Xy.sum(0)[0] / n.sum()
    r2 = 1 - resid_ss / (yy.sum() - n.sum() * ybar ** 2)
    if idx is None or idx.shape[1] != T:
        idx = block_idx(T)
    XXb = XX[idx].sum(1)
    Xyb = Xy[idx].sum(1)
    bb = np.linalg.solve(XXb, Xyb[..., None])[..., 0]
    sd = bb.std(0, ddof=1)
    names = names or [f"x{i}" for i in range(len(xs))]
    out = {"n_obs": int(n.sum()), "n_days": int(T), "r2": float(r2), "const": float(beta[0])}
    for j, nm in enumerate(names, start=1):
        lo, hi = np.percentile(bb[:, j], [2.5, 97.5])
        out[nm] = {"beta": float(beta[j]), "t_boot": float(beta[j] / sd[j]) if sd[j] > 0 else np.nan,
                   "ci95": [float(lo), float(hi)], "p_le0": float((bb[:, j] <= 0).mean())}
    out["_boot"] = bb  # removed before saving
    return out


def strip(d):
    if isinstance(d, dict):
        return {k: strip(v) for k, v in d.items() if not k.startswith("_")}
    if isinstance(d, list):
        return [strip(v) for v in d]
    return d


def ts_reg(y: pd.Series, X: pd.DataFrame | pd.Series) -> dict:
    df = pd.concat([y.rename("y"), X], axis=1).dropna()
    if len(df) < 30:
        return {"n": len(df)}
    Xc = sm.add_constant(df.drop(columns="y"))
    lags = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    m = sm.OLS(df["y"], Xc).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    out = {"n": int(len(df)), "r2": float(m.rsquared)}
    for c in Xc.columns:
        out[c] = {"beta": float(m.params[c]), "t_nw": float(m.tvalues[c])}
    return out


def sharpe(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean() / x.std(ddof=1) * np.sqrt(252)) if len(x) > 2 and x.std() > 0 else np.nan


def boot_sharpe(p: pd.Series) -> dict:
    v = p.dropna().values
    T = len(v)
    idx = block_idx(T)
    sb = v[idx]
    s = sb.mean(1) / sb.std(1, ddof=1) * np.sqrt(252)
    lo, hi = np.percentile(s, [2.5, 97.5])
    return {"ci95": [float(lo), float(hi)], "p_le0": float((s <= 0).mean())}


# ----------------------------------------------------------------------------- data
def load_hourly():
    Hc = core.load("y3_hourly_close")
    Ho = core.load("y3_hourly_open")
    return Hc, Ho


def bar_pivot(H: pd.DataFrame, tickers: list[str], labels: list[str]) -> dict[str, pd.DataFrame]:
    idx = H.index
    dnaive = pd.DatetimeIndex(idx.tz_localize(None).normalize())
    tod = np.asarray(idx.strftime("%H:%M"))
    out = {}
    cols = [t for t in tickers if t in H.columns]
    for lab in labels:
        m = tod == lab
        x = H.loc[m, cols].copy()
        x.index = dnaive[m]
        x = x[~x.index.duplicated(keep="last")]
        out[lab] = x
    return out


def daily_inputs():
    dc = core.load("y3_daily_close")
    da = core.load("y3_daily_adjclose")
    do = core.load("y3_daily_open")
    dv = core.load("y3_daily_volume")
    dr = core.load("y3_daily_ret")
    ron = core.load("y3_daily_ret_on")
    cal = dc.index[dc["SPY"].notna()]
    cal = cal[cal <= LAST_DAY]
    dc, da, do, dv, dr, ron = (x.reindex(cal) for x in (dc, da, do, dv, dr, ron))
    k = (da / dc).where((da > 0) & (dc > 0))
    divr = (k / k.shift(1)).fillna(1.0)
    divr = divr.where((divr > 0.9) & (divr < 1.1), 1.0)   # guard against bad adjustment prints
    prev = dc.shift(1)
    return {"close": dc, "adj": da, "open": do, "vol": dv, "ret": dr, "ret_on": ron, "divr": divr, "prev": prev,
            "cal": cal}


def build_hourly_panel(D: dict) -> dict:
    Hc, Ho = load_hourly()
    labs = ["09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"]
    C = bar_pivot(Hc, HOURLY_EQ, labs)
    O = bar_pivot(Ho, HOURLY_EQ, ["09:30", "15:30"])
    # full regular days: SPY has both the 14:30 and 15:30 bars (early closes and data gaps drop out)
    days = C["14:30"].index[C["14:30"]["SPY"].notna()].intersection(C["15:30"].index[C["15:30"]["SPY"].notna()])
    days = days.intersection(C["09:30"].index[C["09:30"]["SPY"].notna()])
    days = days[(days <= LAST_DAY)].intersection(D["cal"])
    tick = [t for t in HOURLY_EQ if t in Hc.columns]
    rd = lambda x: x.reindex(index=days, columns=tick)  # noqa: E731
    P = {"0930o": rd(O["09:30"]), "1030": rd(C["09:30"]), "1130": rd(C["10:30"]), "1230": rd(C["11:30"]),
         "1330": rd(C["12:30"]), "1430": rd(C["13:30"]), "1530": rd(C["14:30"]), "1530o": rd(O["15:30"]),
         "1600h": rd(C["15:30"])}
    close = D["close"].reindex(index=days, columns=tick)
    prev = D["prev"].reindex(index=days, columns=tick)
    divr = D["divr"].reindex(index=days, columns=tick).fillna(1.0)
    # bad-print guard: official close vs last hourly bar close
    dev = (close / P["1600h"] - 1).abs()
    bad_close = dev > 0.015
    close = close.where(~bad_close, P["1600h"])
    base = prev / divr                        # prev close net of the dividend paid on ex-date t
    R = {}
    for lab in ["0930o", "1030", "1130", "1230", "1330", "1430", "1530"]:
        R["s" + lab] = P[lab] / base - 1      # return from previous close to time lab (incl. dividend)
    R["r_last"] = close / P["1530"] - 1
    R["r_last_h"] = P["1600h"] / P["1530"] - 1          # continuous trading part (to the last pre-auction trade)
    R["r_auct"] = close / P["1600h"] - 1                # closing-auction print relative to the last 15:30-bar trade
    R["r_last_o"] = close / P["1530o"] - 1
    R["w0930"] = P["1030"] / P["0930o"] - 1
    R["w1030"] = P["1130"] / P["1030"] - 1
    R["w1130"] = P["1230"] / P["1130"] - 1
    R["w1230"] = P["1330"] / P["1230"] - 1
    R["w1330"] = P["1430"] / P["1330"] - 1
    R["w1430"] = P["1530"] / P["1430"] - 1
    R["r_on"] = R["s0930o"]
    R["r_id_sofar"] = P["1530"] / P["0930o"] - 1
    R["r_cc"] = close / base - 1
    # next-day overnight and close-to-close (from daily data on the full calendar)
    ron_next = D["ret_on"].shift(-1).reindex(index=days, columns=tick)
    rcc_next = D["ret"].shift(-1).reindex(index=days, columns=tick)
    R["r_on_next"] = ron_next
    R["r_cc_next"] = rcc_next
    sig = D["ret"].rolling(VOL_WIN, min_periods=40).std().shift(1).reindex(index=days, columns=tick)
    # data sanity: absurd intraday values -> NaN (none expected for these liquid names)
    nbad = {}
    for k_ in list(R):
        x = R[k_]
        # day-scale returns of 2x/3x products can legitimately exceed 60% (e.g. NVDA +31% on 2026-11-23 -> NVDL +62%)
        lim = 0.95 if k_.startswith("s") or k_ in ("r_cc", "r_on", "r_cc_next", "r_on_next", "r_id_sofar") else 0.3
        m = x.abs() > lim
        nbad[k_] = int(m.sum().sum())
        R[k_] = x.where(~m)
    return {"days": days, "tick": tick, "R": R, "sig": sig, "bad_close": int(bad_close.sum().sum()), "nbad": nbad,
            "close_dev_bp_median": {t: float(dev[t].median() * 1e4) for t in ["SPY", "QQQ", "TSLA", "SOXS", "MSTR"]}}


def vix_prev(days: pd.DatetimeIndex, cal: pd.DatetimeIndex) -> pd.Series:
    v = core.vix().reindex(cal).ffill()
    return v.shift(1).reindex(days)


# ----------------------------------------------------------------------------- LETF intensity
def letf_intensity(D: dict, days: pd.DatetimeIndex) -> dict:
    meta = pd.read_csv(core.CLEAN / "y3_meta.csv", index_col=0)
    aum = json.load(open(CACHE / "letf_aum_snapshot.json"))["aum_usd"]
    lev = meta[meta.category.str.startswith("letf")].copy()
    lev["aum"] = pd.Series(aum)
    lev = lev[~lev.index.str.endswith(".L")]      # London 3x products: GBP-listed, tiny, asynchronous
    # leverage changes inside the sample: none for the LETFs used here (ERX/GUSH/NUGT changed in 2020)
    dvol = (D["close"] * D["vol"]).reindex(days)
    adv_window = dvol.loc[days.min():days.max()]
    rows = []
    for und in STK_X + ["QQQ", "SPY", "IWM", "DIA", "SOXX", "XLK", "XLF", "XLE", "XLV", "XLRE", "XLY", "XLU"]:
        ks = lev.index[lev.underlying == und].tolist()
        mult = sum(lev.loc[k, "leverage"] * (lev.loc[k, "leverage"] - 1) * (lev.loc[k, "aum"] or 0) for k in ks)
        adv = float(adv_window[und].mean()) if und in adv_window else np.nan
        rows.append({"underlying": und, "letfs": ks, "rebal_mult_usd": float(mult), "adv_usd": adv,
                     "gamma_aum_snapshot": float(mult / adv) if adv and adv > 0 else np.nan})
    tab = pd.DataFrame(rows).set_index("underlying")
    # time-varying proxy: AUM_k,t ~ DV_k,t(60d) * (AUM_k,now / DV_k,now(60d)) (constant turnover ratio per LETF)
    dv60 = (D["close"] * D["vol"]).rolling(60, min_periods=20).mean().shift(1)
    gam_t = {}
    for und in STK_X:
        ks = [k for k in lev.index[lev.underlying == und] if k in dv60.columns]
        acc = None
        for k in ks:
            a_now = lev.loc[k, "aum"] or 0.0
            dvn = dv60[k].loc[:days.max()].dropna()
            if len(dvn) == 0 or a_now <= 0:
                continue
            ratio = a_now / dvn.iloc[-1]
            term = lev.loc[k, "leverage"] * (lev.loc[k, "leverage"] - 1) * dv60[k] * ratio
            acc = term.fillna(0.0) if acc is None else acc + term.fillna(0.0)
        if acc is None:
            gam_t[und] = pd.Series(0.0, index=dv60.index)
        else:
            gam_t[und] = acc / dv60[und]
    G = pd.DataFrame(gam_t).reindex(days)
    tab["gamma_tv_mean"] = G.mean().reindex(tab.index)
    return {"table": tab, "gamma_t": G}


# ----------------------------------------------------------------------------- main analyses
def main():
    D = daily_inputs()
    HP = build_hourly_panel(D)
    days, R, sig = HP["days"], HP["R"], HP["sig"]
    T = len(days)
    log("hourly panel:", T, "days", days.min().date(), days.max().date(), "bad closes replaced:", HP["bad_close"])
    log("bad intraday values masked:", {k: v for k, v in HP["nbad"].items() if v})
    vixp = vix_prev(days, D["cal"])
    IDXB = block_idx(T)                       # common bootstrap draws for all pooled hourly statistics
    res = {"meta": {"days": T, "start": str(days.min().date()), "end": str(days.max().date()),
                    "bad_close_replaced": HP["bad_close"], "close_vs_lastbar_median_abs_bp": HP["close_dev_bp_median"],
                    "bootstrap": f"circular block bootstrap over days, block={BLOCK}, B={B}", "vol_window": VOL_WIN}}

    def zs(x):     # vol-scaled (past-only sigma)
        return x / sig

    s, y = R["s1530"], R["r_last"]
    zS, zY = zs(s), zs(y)

    # --------------------------------------------------------------- (1) per-ticker regressions r_last ~ r_sofar
    per = {}
    for t in HP["tick"]:
        r = ts_reg(y[t], s[t].rename("sofar"))
        if "sofar" not in r:
            continue
        sgn = np.sign(s[t])
        pnl = (sgn * y[t]).dropna()
        per[t] = {"beta": r["sofar"]["beta"], "t_nw": r["sofar"]["t_nw"], "r2": r["r2"], "n": r["n"],
                  "corr": float(pd.concat([s[t], y[t]], axis=1).dropna().corr().iloc[0, 1]),
                  "hit_rate": float((pnl > 0).mean()), "timing_gross_bp_per_day": float(pnl.mean() * 1e4),
                  "timing_gross_sharpe": sharpe(pnl)}
    res["per_ticker"] = per
    variant("per-ticker OLS r_last ~ r_sofar (hourly)")
    log("per-ticker t:", {t: round(per[t]["t_nw"], 2) for t in ALL})

    # --------------------------------------------------------------- (1b) pooled vol-scaled slopes by group
    pooled = {}
    boots = {}
    for g, mem in list(GROUPS.items()) + [("STK_X14", STK_X)]:
        o = pooled_ols(zY[mem], [zS[mem]], days, IDXB, ["sofar"])
        boots[g] = o.pop("_boot")[:, 1]
        pooled[g] = o
    d = boots["STK_HI4"] - boots["STK_LO6"]
    pooled["diff_STK_HI4_minus_STK_LO6"] = {"beta": pooled["STK_HI4"]["sofar"]["beta"] - pooled["STK_LO6"]["sofar"]["beta"],
                                             "t_boot": float((pooled["STK_HI4"]["sofar"]["beta"] - pooled["STK_LO6"]["sofar"]["beta"]) / d.std(ddof=1)),
                                             "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                                             "p_le0": float((d <= 0).mean())}
    d2 = boots["G_HIGH"] - boots["STK_LO6"]
    pooled["diff_G_HIGH_minus_G_LOW"] = {"beta": pooled["G_HIGH"]["sofar"]["beta"] - pooled["STK_LO6"]["sofar"]["beta"],
                                         "t_boot": float((pooled["G_HIGH"]["sofar"]["beta"] - pooled["STK_LO6"]["sofar"]["beta"]) / d2.std(ddof=1)),
                                         "ci95": [float(np.percentile(d2, 2.5)), float(np.percentile(d2, 97.5))],
                                         "p_le0": float((d2 <= 0).mean())}
    res["pooled_volscaled"] = strip(pooled)
    variant("pooled vol-scaled slope by group (8 groups + STK_X14)")
    variant("P2 contrast STK_HI4 - STK_LO6")
    variant("contrast G_HIGH - G_LOW")
    log("pooled slopes:", {g: (round(v["sofar"]["beta"], 4), round(v["sofar"]["t_boot"], 2)) for g, v in pooled.items() if "sofar" in v})
    log("P2 diff:", pooled["diff_STK_HI4_minus_STK_LO6"])

    # --------------------------------------------------------------- (1c) intraday profile: target window k, signal to its start
    windows = [("09:30-10:30", "s0930o", "w0930"), ("10:30-11:30", "s1030", "w1030"), ("11:30-12:30", "s1130", "w1130"),
               ("12:30-13:30", "s1230", "w1230"), ("13:30-14:30 (placebo)", "s1330", "w1330"),
               ("14:30-15:30", "s1430", "w1430"), ("15:30-16:00", "s1530", "r_last")]
    prof = {}
    for g in ["IDX4", "SPDR11", "SMH", "STK_HI4", "STK_LO6", "ALL"]:
        mem = GROUPS[g]
        prof[g] = {}
        for nm, sk, wk in windows:
            o = pooled_ols(zs(R[wk])[mem], [zs(R[sk])[mem]], days, IDXB, ["sofar"])
            o.pop("_boot")
            prof[g][nm] = {"beta": o["sofar"]["beta"], "t_boot": o["sofar"]["t_boot"], "ci95": o["sofar"]["ci95"],
                           "r2": o["r2"]}
    res["intraday_profile"] = prof
    variant("intraday profile, 7 windows x 6 groups")
    log("profile ALL:", {k: (round(v["beta"], 4), round(v["t_boot"], 2)) for k, v in prof["ALL"].items()})

    # --------------------------------------------------------------- (1d) Gao-style predictors, decomposition, lag test
    dec = {}
    for g in ["IDX4", "SPDR11", "STK_HI4", "STK_LO6", "ALL"]:
        mem = GROUPS[g]
        # (a) Gao: first hour incl. overnight (prev close -> 10:30) and the penultimate hour (14:30 -> 15:30)
        o = pooled_ols(zY[mem], [zs(R["s1030"])[mem], zs(R["w1430"])[mem]], days, IDXB, ["first_hour", "penult_hour"])
        o.pop("_boot")
        dec.setdefault(g, {})["gao_first_hour_plus_penultimate"] = o
        # (b) overnight vs intraday part of the day-so-far return (LETF demand ~ close-to-close incl. the gap)
        o = pooled_ols(zY[mem], [zs(R["r_on"])[mem], zs(R["r_id_sofar"])[mem]], days, IDXB, ["overnight", "intraday_to_1530"])
        bb = o.pop("_boot")
        dd = bb[:, 1] - bb[:, 2]
        o["diff_on_minus_id"] = {"beta": o["overnight"]["beta"] - o["intraday_to_1530"]["beta"],
                                 "ci95": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]}
        dec[g]["overnight_vs_intraday"] = o
        # (c) one-hour implementation lag: signal prev close -> 14:30 predicts 15:30 -> 16:00
        o = pooled_ols(zY[mem], [zs(R["s1430"])[mem]], days, IDXB, ["sofar_1430"])
        o.pop("_boot")
        dec[g]["lag_signal_1430"] = o
        # (d) entry at the open of the 15:30 bar instead of the 14:30-bar close (bid-ask bounce guard)
        o = pooled_ols(zs(R["r_last_o"])[mem], [zS[mem]], days, IDXB, ["sofar"])
        o.pop("_boot")
        dec[g]["entry_at_1530_bar_open"] = o
        # (e) exit at the last 15:30-bar trade instead of the official close (auction contribution)
        o = pooled_ols(zs(R["r_last_h"])[mem], [zS[mem]], days, IDXB, ["sofar"])
        o.pop("_boot")
        dec[g]["exit_last_bar_close_not_auction"] = o
        # (e2) the closing-auction print itself: official close vs last 15:30-bar trade (where MOC rebalancing executes)
        o = pooled_ols(zs(R["r_auct"])[mem], [zS[mem]], days, IDXB, ["sofar"])
        o.pop("_boot")
        ra = (R["r_auct"][mem] * 1e4).stack()
        rs = (R["s1530"][mem] * 100).stack()
        dfa = pd.concat([ra.rename("a"), rs.rename("s")], axis=1).dropna()
        o["raw_bp_per_1pct_sofar"] = float(np.polyfit(dfa["s"], dfa["a"], 1)[0])
        o["mean_abs_auction_bp"] = float(dfa["a"].abs().mean())
        dec[g]["auction_print_on_sofar"] = o
        # (f) nonlinear vertex: r_sofar * |r_sofar| orthogonalized to r_sofar (normal ordering)
        x1 = zS[mem]
        x3 = x1 * x1.abs()
        stk = pd.concat([x1.stack(), x3.stack()], axis=1).dropna()
        bcoef = float(np.polyfit(stk[0], stk[1], 1)[0])
        x3o = x3 - bcoef * x1
        o = pooled_ols(zY[mem], [x1, x3o], days, IDXB, ["sofar", "sofar_abs_sofar_orth"])
        o.pop("_boot")
        dec[g]["cubic_vertex"] = o
        # (g) previous-day signal (should be ~0): r_sofar(t-1) -> r_last(t)
        o = pooled_ols(zY[mem], [zS[mem].shift(1)], days, IDXB, ["sofar_prevday"])
        o.pop("_boot")
        dec[g]["placebo_prevday_signal"] = o
    res["decompositions"] = strip(dec)
    for v_ in ["Gao first hour + penultimate hour", "overnight vs intraday decomposition", "1-hour lag signal",
               "entry at 15:30-bar open", "exit at last-trade not auction", "auction print on sofar", "cubic vertex",
               "prev-day signal placebo"]:
        variant(v_ + " (5 groups)")
    log("on vs id ALL:", {k: dec["ALL"]["overnight_vs_intraday"][k]["beta"] for k in ["overnight", "intraday_to_1530"]})

    # --------------------------------------------------------------- (1e) LETF price vs L x underlying in the last half hour
    # residual e = r_last(LETF) - L * r_last(underlying): does the LETF's own price revert more than its underlying?
    trk = {}
    for le, un, L in [("SOXL", "SOXX", 3), ("SOXS", "SOXX", -3), ("TQQQ", "QQQ", 3), ("SQQQ", "QQQ", -3), ("UPRO", "SPY", 3),
                      ("SPXU", "SPY", -3), ("TNA", "IWM", 3), ("TZA", "IWM", -3), ("TSLL", "TSLA", 2), ("NVDL", "NVDA", 2),
                      ("CONL", "COIN", 2), ("AAPU", "AAPL", 2)]:
        if le not in y.columns or un not in y.columns:
            continue
        sdir = (s[un] * np.sign(L) * 100).rename("s")
        o = {}
        for part, key in [("last", "r_last"), ("continuous", "r_last_h"), ("auction", "r_auct")]:
            e = (R[key][le] - L * R[key][un]) * 1e4
            r = ts_reg(e, sdir)
            o[part] = {"bp_per_1pct_underlying_move": r["s"]["beta"], "t_nw": r["s"]["t_nw"]}
        e = (y[le] - L * y[un]) * 1e4
        o["sign_timing_resid_bp"] = float((np.sign(s[le]) * e).mean())
        o["sd_resid_bp"] = float(e.std())
        trk[le] = o
    res["letf_tracking_residual"] = trk
    variant("LETF tracking residual (12 LETFs x 3 parts)")

    # --------------------------------------------------------------- (2) LETF intensity: own vs market, continuous Gamma
    LI = letf_intensity(D, days)
    tab = LI["table"]
    res["letf_intensity_table"] = tab.reset_index().to_dict(orient="records")
    own = {}
    zQ = R["s1530"]["QQQ"]
    for g, mem in [("STK_HI4", STK_HI), ("STK_LO6", STK_LO), ("STK_X14", STK_X)]:
        xm = pd.DataFrame({t: zQ for t in mem}) / sig[mem]
        o = pooled_ols(zY[mem], [zS[mem], xm], days, IDXB, ["own_sofar", "qqq_sofar"])
        own[g] = o
    bo = own["STK_HI4"].pop("_boot")[:, 1] - own["STK_LO6"].pop("_boot")[:, 1]
    own["STK_X14"].pop("_boot")
    own["diff_own_HI_minus_LO"] = {"beta": own["STK_HI4"]["own_sofar"]["beta"] - own["STK_LO6"]["own_sofar"]["beta"],
                                   "t_boot": float((own["STK_HI4"]["own_sofar"]["beta"] - own["STK_LO6"]["own_sofar"]["beta"]) / bo.std(ddof=1)),
                                   "ci95": [float(np.percentile(bo, 2.5)), float(np.percentile(bo, 97.5))]}
    per_own = {}
    for t in STK_X:
        r = ts_reg(y[t], pd.concat([s[t].rename("own"), zQ.rename("qqq")], axis=1))
        if "own" in r:
            per_own[t] = {"own": r["own"], "qqq": r["qqq"], "n": r["n"]}
    own["per_stock"] = per_own
    res["own_vs_market"] = strip(own)
    variant("own vs QQQ decomposition (3 stock groups)")
    # cross-sectional rank correlation of per-stock own slope (vol-free, = beta) with Gamma
    xs = pd.DataFrame({"beta": {t: per[t]["beta"] for t in STK_X}, "t": {t: per[t]["t_nw"] for t in STK_X},
                       "beta_own": {t: per_own[t]["own"]["beta"] for t in STK_X},
                       "g_snap": tab.loc[STK_X, "gamma_aum_snapshot"], "g_tv": tab.loc[STK_X, "gamma_tv_mean"]})
    rc = {}
    for gcol in ["g_snap", "g_tv"]:
        for bcol in ["beta", "beta_own"]:
            rho = xs[[bcol, gcol]].corr(method="spearman").iloc[0, 1]
            perm = np.array([pd.Series(RNG.permutation(xs[bcol].values)).corr(xs[gcol].reset_index(drop=True), method="spearman")
                             for _ in range(5000)])
            rc[f"{bcol}_vs_{gcol}"] = {"spearman": float(rho), "perm_p_one_sided": float((perm >= rho).mean())}
    res["letf_xsection"] = {"table": xs.reset_index().rename(columns={"index": "ticker"}).to_dict(orient="records"),
                            "rank_corr": rc, "note": "14 stocks; g_snap uses end-2026 AUM (look-ahead, descriptive); "
                            "g_tv = time-averaged AUM proxy from LETF dollar volume x snapshot turnover ratio"}
    variant("cross-sectional Spearman beta vs Gamma (2 slopes x 2 Gamma proxies)")
    log("xsection rank corr:", rc)
    # panel interaction with the time-varying intensity (past-only, lagged)
    G = LI["gamma_t"]
    Gz = np.log1p(G[STK_X].clip(lower=0))
    Gz = (Gz - np.nanmean(Gz.values)) / np.nanstd(Gz.values)
    o = pooled_ols(zY[STK_X], [zS[STK_X], zS[STK_X] * Gz, Gz], days, IDXB, ["sofar", "sofar_x_gamma", "gamma"])
    o.pop("_boot")
    res["panel_gamma_interaction"] = o
    variant("panel interaction sofar x log(1+Gamma_t)")
    # MSTR natural experiment: MSTX launched 2024-08-15, MSTU 2024-09-18
    pre = days < pd.Timestamp("2024-08-15")
    mstr = {}
    for lab, m in [("pre_2024-08-15", pre), ("post", ~pre)]:
        r = ts_reg(y["MSTR"][m], s["MSTR"][m].rename("sofar"))
        mstr[lab] = {"beta": r["sofar"]["beta"], "t_nw": r["sofar"]["t_nw"], "n": r["n"],
                     "gamma_tv_mean": float(G["MSTR"][m].mean())}
    res["mstr_letf_launch"] = mstr
    variant("MSTR pre/post LETF launch")
    log("MSTR:", mstr)

    # --------------------------------------------------------------- (3) conditioning on |z| and VIX
    cond = {}
    absz = zS.abs()
    for g in ["IDX4", "SPDR11", "STK_HI4", "STK_LO6", "ALL"]:
        mem = GROUPS[g]
        cond[g] = {}
        for lo, hi in zip(ZBINS[:-1], ZBINS[1:]):
            m = (absz[mem] >= lo) & (absz[mem] < hi)
            o = pooled_ols(zY[mem].where(m), [zS[mem].where(m)], days, IDXB, ["sofar"])
            o.pop("_boot", None)
            pnl = (np.sign(s[mem]) * y[mem]).where(m)
            cond[g][f"|z| in [{lo},{hi})"] = {"beta": o.get("sofar", {}).get("beta"), "t_boot": o.get("sofar", {}).get("t_boot"),
                                               "n_obs": o.get("n_obs"),
                                               "timing_gross_bp_per_trade": float(np.nanmean(pnl.values) * 1e4)}
        for lab, m1 in [("VIX<=20", vixp <= VIX_CUT), ("VIX>20", vixp > VIX_CUT)]:
            m = pd.DataFrame({t: m1 for t in mem})
            o = pooled_ols(zY[mem].where(m), [zS[mem].where(m)], days, IDXB, ["sofar"])
            o.pop("_boot", None)
            pnl = (np.sign(s[mem]) * y[mem]).where(m)
            cond[g][lab] = {"beta": o["sofar"]["beta"], "t_boot": o["sofar"]["t_boot"], "n_days": o["n_days"],
                            "timing_gross_bp_per_trade": float(np.nanmean(pnl.values) * 1e4)}
        vz = pd.DataFrame({t: (vixp - 20) / 10 for t in mem})
        o = pooled_ols(zY[mem], [zS[mem], zS[mem] * vz, vz], days, IDXB, ["sofar", "sofar_x_vix", "vix"])
        o.pop("_boot")
        cond[g]["vix_interaction"] = o
    res["conditioning"] = cond
    variant("|z| bins (4) x 5 groups")
    variant("VIX split x 5 groups")
    variant("VIX interaction x 5 groups")
    log("cond ALL:", {k: (v.get("beta"), v.get("t_boot")) for k, v in cond["ALL"].items() if k != "vix_interaction"})

    # --------------------------------------------------------------- (5) strategies
    strat = {}
    pnl_store = {}
    F = core.factors("d")

    def evaluate(name, gross: pd.Series, costs_lo: pd.Series, costs_hi: pd.Series, n_inst: pd.Series):
        gross = gross.dropna()
        out = {"n_days": int(len(gross)), "mean_gross_bp": float(gross.mean() * 1e4)}
        for lab, c in [("gross", 0 * gross), ("net_low", costs_lo.reindex(gross.index)), ("net_high", costs_hi.reindex(gross.index))]:
            p = gross - c
            pf = core.perf(p, "d", alpha=True)
            out[lab] = {"sharpe": pf["sharpe"], "t_nw": pf["t_nw"], "mean_ann_pct": pf["mean_ann"] * 100,
                        "vol_ann_pct": pf["vol_ann"] * 100, "max_dd_pct": pf["max_dd"] * 100,
                        "alpha_ann_pct": pf["ff"].get("alpha_ann", np.nan) * 100, "alpha_t": pf["ff"].get("alpha_t", np.nan),
                        "boot": boot_sharpe(p)}
        out["turnover_per_day"] = 2.0      # 0 -> +-1 at 15:30 and back to 0 at the close
        out["breakeven_oneway_bp"] = float(gross.mean() / 2 * 1e4)
        sub = {}
        for y0 in ["2024", "2025", "2026"]:
            x = gross.loc[y0]
            if len(x) > 20:
                sub[y0] = {"sharpe_gross": sharpe(x), "sharpe_net_high": sharpe(x - costs_hi.reindex(x.index)),
                           "mean_gross_bp": float(x.mean() * 1e4), "n": int(len(x))}
        out["subperiods"] = sub
        # calendar concentration
        dd = pd.Series(gross.index, index=gross.index)
        mon = dd.dt.to_period("M")
        rank_in_month = dd.groupby(mon).rank(method="first")
        rank_from_end = dd.groupby(mon).rank(method="first", ascending=False)
        tot = gross.sum()
        out["share_first3_days_of_month"] = float(gross[rank_in_month <= 3].sum() / tot) if tot != 0 else np.nan
        out["share_last3_days_of_month"] = float(gross[rank_from_end <= 3].sum() / tot) if tot != 0 else np.nan
        third_fri = (dd.dt.weekday == 4) & (dd.dt.day >= 15) & (dd.dt.day <= 21)
        out["share_third_fridays"] = float(gross[third_fri].sum() / tot) if tot != 0 else np.nan
        out["frac_days_third_fridays"] = float(third_fri.mean())
        out["avg_n_instruments"] = float(n_inst.reindex(gross.index).mean())
        strat[name] = out
        pnl_store[name] = gross
        variant("strategy " + name)
        return out

    def group_pnl(sig_df: pd.DataFrame, tgt: pd.DataFrame, mem: list[str], w: pd.DataFrame | None = None):
        pos = np.sign(sig_df[mem])
        ok = pos.notna() & tgt[mem].notna()
        p = (pos * tgt[mem]).where(ok)
        cl = pd.DataFrame({t: 2 * cost_bp(t)[0] * 1e-4 for t in mem}, index=days).where(ok)
        ch = pd.DataFrame({t: 2 * cost_bp(t)[1] * 1e-4 for t in mem}, index=days).where(ok)
        if w is None:
            w = ok.astype(float)
        else:
            w = w[mem].where(ok)
        wsum = w.sum(1).replace(0, np.nan)
        g = (p * w).sum(1) / wsum
        return g, (cl * w).sum(1) / wsum, (ch * w).sum(1) / wsum, ok.sum(1)

    for g, mem in [("SPY", ["SPY"]), ("QQQ", ["QQQ"]), ("IWM", ["IWM"]), ("DIA", ["DIA"])] + list(GROUPS.items()):
        evaluate(g, *group_pnl(s, y, mem))
    # vol-scaled (equal-risk) ALL as robustness
    wv = 1 / sig
    evaluate("ALL_equal_risk", *group_pnl(s, y, ALL, wv))
    # implementation robustness for ALL
    evaluate("ALL_entry_1530_bar_open", *group_pnl(s, R["r_last_o"], ALL))
    evaluate("ALL_lag_signal_1430", *group_pnl(R["s1430"], y, ALL))
    # conditional (a priori): trade only if |z| >= 1
    mz = absz >= 1.0
    evaluate("ALL_only_absz_ge1", *group_pnl(s.where(mz), y, ALL))
    # baselines (lower order): always long the last half hour; Gao first-hour signal; market-direction for stocks
    evaluate("ALL_baseline_always_long", *group_pnl(pd.DataFrame(1.0, index=days, columns=s.columns), y, ALL))
    evaluate("ALL_baseline_first_hour_signal", *group_pnl(R["s1030"], y, ALL))
    sq = pd.DataFrame({t: R["s1530"]["QQQ"] for t in s.columns})
    evaluate("STK_HI4_market_signal", *group_pnl(sq, y, STK_HI))
    evaluate("STK_LO6_market_signal", *group_pnl(sq, y, STK_LO))
    # placebo window 13:30 -> 14:30 with signal prev close -> 13:30 (costs as if traded)
    evaluate("ALL_placebo_1330_1430", *group_pnl(R["s1330"], R["w1330"], ALL))
    evaluate("IDX4_placebo_1330_1430", *group_pnl(R["s1330"], R["w1330"], IDX))
    # appendix instruments individually (gross only, exploratory)
    for t in ["TQQQ", "SOXL", "TSLA", "NVDA", "MSTR", "COIN", "TSLL", "NVDL", "MSTU", "CONL"]:
        if t in s.columns:
            evaluate("single_" + t, *group_pnl(s, y, [t]))
    # EX-POST sign flip (contrarian), chosen AFTER seeing the momentum results on this same sample: descriptive only
    for g in ["IDX4", "LETF4", "SMH", "STK_LO6", "ALL"]:
        evaluate(f"EXPOST_contrarian_{g}", *group_pnl(-s, y, GROUPS[g]))
    evaluate("EXPOST_contrarian_single_SOXL", *group_pnl(-s, y, ["SOXL"]))
    evaluate("EXPOST_contrarian_single_TQQQ", *group_pnl(-s, y, ["TQQQ"]))
    log("strategies:", {k: (round(v["gross"]["sharpe"], 2), round(v["net_high"]["sharpe"], 2), round(v["gross"]["t_nw"], 2))
                        for k, v in strat.items()})

    # incremental alpha of ALL over baselines + factors
    inc = {}
    base = pd.concat({"always_long": pnl_store["ALL_baseline_always_long"],
                      "first_hour": pnl_store["ALL_baseline_first_hour_signal"]}, axis=1)
    for nm, cols in [("vs_always_long", ["always_long"]), ("vs_first_hour", ["first_hour"]),
                     ("vs_both_plus_ff", ["always_long", "first_hour", "MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"])]:
        X = pd.concat([base, F], axis=1)[cols]
        r = ts_reg(pnl_store["ALL"], X)
        inc[nm] = {"alpha_bp_per_day": r["const"]["beta"] * 1e4, "alpha_t": r["const"]["t_nw"], "n": r["n"], "r2": r["r2"]}
    for g in ["STK_HI4", "STK_LO6"]:
        r = ts_reg(pnl_store[g], pnl_store[g + "_market_signal"].rename("mkt_signal"))
        inc[f"{g}_own_vs_market_signal"] = {"alpha_bp_per_day": r["const"]["beta"] * 1e4, "alpha_t": r["const"]["t_nw"],
                                            "beta": r["mkt_signal"]["beta"], "n": r["n"]}
    res["incremental"] = inc
    # robustness of the (momentum) timing P&L: outliers, FOMC days, weekdays
    from scipy import stats as _st
    fomc = pd.to_datetime(pd.read_csv(core.CLEAN / "fomc_dates.csv")["date"])
    rob = {}
    for g in ["IDX4", "LETF4", "STK_LO6", "ALL"]:
        p = pnl_store[g] * 1e4
        isf = p.index.isin(fomc)
        q = p.clip(p.quantile(0.01), p.quantile(0.99))
        rob[g] = {"mean_bp": float(p.mean()), "median_bp": float(p.median()), "trim10_bp": float(_st.trim_mean(p, 0.1)),
                  "winsor1_mean_bp": float(q.mean()), "winsor1_t": core.nw_tstat(q),
                  "exFOMC_mean_bp": float(p[~isf].mean()), "exFOMC_t": core.nw_tstat(p[~isf]),
                  "FOMC_mean_bp": float(p[isf].mean()), "n_FOMC": int(isf.sum()), "frac_pos": float((p > 0).mean()),
                  "by_weekday_bp": {str(k): float(v) for k, v in p.groupby(p.index.dayofweek).mean().items()}}
    res["timing_robustness"] = rob
    variant("timing robustness (winsor, trimmed, ex-FOMC, weekday) x 4 groups")
    res["strategies"] = strat
    log("incremental:", inc)

    # --------------------------------------------------------------- (4) post-close reversal (futures 16:00 -> 17:00)
    Hc, _ = load_hourly()
    FP = bar_pivot(Hc, ["ES=F", "NQ=F"], ["14:00", "15:00", "16:00"])
    fut = {}
    rev = {}
    for f_, e_ in [("ES=F", "SPY"), ("NQ=F", "QQQ")]:
        c15, c16, c14 = FP["15:00"][f_], FP["16:00"][f_], FP["14:00"][f_]
        post = (c16 / c15 - 1).reindex(days)          # 16:00 -> 17:00 (close of the 16:00 bar / close of the 15:00 bar)
        pre_ = (c15 / c14 - 1).reindex(days)          # 15:00 -> 16:00 futures
        fut[f_] = post
        dfr = pd.concat([post.rename("post"), y[e_].rename("r_last"), s[e_].rename("r_sofar"), pre_.rename("fut_1500_1600"),
                         R["r_on_next"][e_].rename("on_next")], axis=1).dropna(subset=["post", "r_last", "r_sofar"])
        o = {"n": int(len(dfr)), "start": str(dfr.index.min().date())}
        o["post_on_rlast"] = ts_reg(dfr["post"], dfr["r_last"])
        o["post_on_rsofar"] = ts_reg(dfr["post"], dfr["r_sofar"])
        o["post_on_both"] = ts_reg(dfr["post"], dfr[["r_last", "r_sofar"]])
        o["post_on_predicted_component"] = ts_reg(dfr["post"], (np.sign(dfr["r_sofar"]) * dfr["r_last"]).rename("timing_pnl"))
        # bootstrap CI for the post-on-r_last slope
        v = dfr[["post", "r_last"]].values
        Tn = len(v)
        ib = block_idx(Tn)
        xb, yb = v[ib, 1], v[ib, 0]
        xb_c = xb - xb.mean(1, keepdims=True)
        sl = (xb_c * (yb - yb.mean(1, keepdims=True))).sum(1) / (xb_c ** 2).sum(1)
        o["post_on_rlast_boot_ci95"] = [float(np.percentile(sl, 2.5)), float(np.percentile(sl, 97.5))]
        o["post_on_rlast_p_ge0"] = float((sl >= 0).mean())
        # reversal ratio on the predicted (momentum) component: E[post | timing] relative to E[last | timing]
        tp = np.sign(dfr["r_sofar"])
        o["timing_last_bp"] = float((tp * dfr["r_last"]).mean() * 1e4)
        o["timing_post_bp"] = float((tp * dfr["post"]).mean() * 1e4)
        o["timing_next_overnight_bp"] = float((tp * dfr["on_next"]).mean() * 1e4)
        rev[f_] = o
    # next-day overnight reversal for the stock / ETF universe (hourly sample)
    for g in ["IDX4", "STK_HI4", "STK_LO6", "ALL"]:
        mem = GROUPS[g]
        o = pooled_ols(zs(R["r_on_next"])[mem], [zY[mem], zs(R["s1530"])[mem]], days, IDXB, ["r_last", "r_sofar"])
        o.pop("_boot")
        rev[f"next_overnight_{g}"] = o
    res["post_close_reversal"] = strip(rev)
    variant("P3 futures post-close reversal (ES, NQ) x 4 specs")
    variant("next-day overnight reversal x 4 groups")
    log("reversal:", {k: (v["post_on_rlast"]["r_last"]["beta"], v["post_on_rlast"]["r_last"]["t_nw"]) for k, v in rev.items() if k.endswith("=F")})

    # long-history context: does today's close-to-close return predict the next overnight return? (daily data)
    lh = {}
    for t in ["SPY", "QQQ", "IWM", "TSLA", "NVDA"]:
        rc_ = D["ret"][t]
        on_n = D["ret_on"][t].shift(-1)
        lh[t] = {}
        for a, b in [("1994", "2005"), ("2006", "2014"), ("2015", "2023"), ("2024", "2026")]:
            df_ = pd.concat([on_n.rename("y"), rc_.rename("x")], axis=1).loc[a:b].dropna()
            if len(df_) > 200:
                r = ts_reg(df_["y"], df_["x"])
                lh[t][f"{a}-{b}"] = {"beta": r["x"]["beta"], "t_nw": r["x"]["t_nw"], "n": r["n"]}
    res["daily_context_next_overnight_on_cc"] = lh
    variant("daily long-history next-overnight on close-to-close (5 tickers x 4 eras)")

    # --------------------------------------------------------------- (6) 5-minute data (60 days)
    res["fivemin"] = fivemin(D)

    # --------------------------------------------------------------- (7) long history: index CFD minute bars (Dukascopy)
    cfd = {}
    for inst, etf, itk in [("USA500IDXUSD", "SPY", "^GSPC"), ("USATECHIDXUSD", "QQQ", "^NDX")]:
        if (CACHE / "duka_raw" / inst).exists():
            cfd[inst] = cfd_analysis(D, inst, etf, itk, R)
            c = cfd[inst]
            if "full" in c:
                log(f"CFD {inst}:", c["n_days"], c["start"], c["end"], "check corr", round(c["check_corr_cc_vs_official_index"], 4),
                    "overlap corr last", c.get("check_corr_last_halfhour_vs_etf"),
                    "| full timing SR", round(c["full"]["timing"]["sharpe_gross"], 2), "t", round(c["full"]["timing"]["t_nw"], 2))
                log("   by year:", {k: (round(v["timing_sharpe"], 2), round(v["slope_t"], 2)) for k, v in c["by_year"].items()})
    # spliced S&P 500 series: CFD (index, futures-based) before 2024-02-02, SPY hourly + official close afterwards
    if "USA500IDXUSD" in cfd and "_series" in cfd["USA500IDXUSD"]:
        cs = cfd["USA500IDXUSD"]["_series"]
        pre_ = cs["pnl"][cs["pnl"].index < pd.Timestamp("2024-02-02")].dropna()
        post_ = (np.sign(s["SPY"]) * y["SPY"]).dropna()
        sl_pre = ts_reg(cs["y"][cs["y"].index < pd.Timestamp("2024-02-02")], cs["s"].rename("sofar"))
        sl_post = ts_reg(y["SPY"], s["SPY"].rename("sofar"))
        dm = pre_.mean() - post_.mean()
        se = np.sqrt(pre_.var() / len(pre_) + post_.var() / len(post_))
        sp = {"pre_n": int(len(pre_)), "post_n": int(len(post_)),
              "pre_timing_bp": float(pre_.mean() * 1e4), "post_timing_bp": float(post_.mean() * 1e4),
              "diff_bp": float(dm * 1e4), "diff_t_welch": float(dm / se),
              "pre_slope": sl_pre["sofar"], "post_slope": sl_post["sofar"],
              "note": "pre = Dukascopy S&P 500 CFD 2014-01..2024-02-01 (every-3rd-business-day subsample for 2014-2022, "
                      "contiguous 2023-01..2024-03); post = SPY 2024-02-02..2026-12-29 (hourly bars + official close)"}
        # vol-scaled pooled-by-day comparison on the same footing (trailing 60d sigma of the index)
        sig_spx = D["ret"]["^GSPC"].rolling(VOL_WIN, min_periods=40).std().shift(1)
        for lab, ss, yy in [("pre", cs["s"][cs["s"].index < pd.Timestamp("2024-02-02")], cs["y"]), ("post", s["SPY"], y["SPY"])]:
            z = (ss / sig_spx.reindex(ss.index))
            for a_, b_ in [(0, 1.0), (1.0, np.inf)]:
                m = (z.abs() >= a_) & (z.abs() < b_)
                pz = (np.sign(ss) * yy.reindex(ss.index))[m].dropna()
                sp[f"{lab}_timing_bp_absz_[{a_},{b_})"] = {"n": int(len(pz)), "mean_bp": float(pz.mean() * 1e4),
                                                            "t_nw": core.nw_tstat(pz)}
        spl = pd.concat([pre_, post_]).sort_index()
        spl = spl[spl.index >= pd.Timestamp("2015-01-01")]
        sp["spliced_2015_2026"] = {"n": int(len(spl)), "sharpe_gross": sharpe(spl), "t_nw": core.nw_tstat(spl),
                                   "sharpe_net_high": sharpe(spl - 2 * cost_bp("SPY")[1] * 1e-4),
                                   "mean_bp": float(spl.mean() * 1e4)}
        res["spliced_spx_regime"] = sp
        variant("spliced S&P 500 pre/post comparison")
        log("spliced:", {k: v for k, v in sp.items() if not isinstance(v, dict)})
    res["cfd_long_history"] = cfd
    cfd_figure(cfd, s["SPY"], y["SPY"])

    # --------------------------------------------------------------- figures
    figures(res, prof, pnl_store, xs, rev, days, fut, y, s)
    res["n_variants_tried"] = len(VARIANTS)
    res["variants"] = VARIANTS
    res["runtime_s"] = time.time() - T0
    core.save_json(strip(res), EXP)
    log("saved", EXP, "variants:", len(VARIANTS))
    return res


def fivemin(D: dict) -> dict:
    M = core.load("y3_5m_close")
    Mo = core.load("y3_5m_open")
    eq = [t for t in M.columns if t not in ("BTC-USD", "ES=F", "NQ=F")]
    labs = ["09:55", "14:55", "15:25", "15:45", "15:55"]
    C = bar_pivot(M, eq, labs)
    O = bar_pivot(Mo, eq, ["09:30"])
    days = C["15:55"].index[C["15:55"]["SPY"].notna()].intersection(C["15:25"].index[C["15:25"]["SPY"].notna()])
    days = days.intersection(O["09:30"].index[O["09:30"]["SPY"].notna()])
    days = days[days <= LAST_DAY].intersection(D["cal"])
    rd = lambda x: x.reindex(index=days, columns=eq)  # noqa: E731
    close = D["close"].reindex(index=days, columns=eq)
    base = D["prev"].reindex(index=days, columns=eq) / D["divr"].reindex(index=days, columns=eq).fillna(1.0)
    p1000, p1500, p1530, p1550, p1600t = (rd(C[k]) for k in labs)
    dev = (close / p1600t - 1).abs()
    close = close.where(dev <= 0.015, p1600t)
    R = {"fh": p1000 / base - 1, "sofar": p1530 / base - 1, "r12": p1530 / p1500 - 1, "last": close / p1530 - 1,
         "last_a_1530_1550": p1550 / p1530 - 1, "last_b_1550_close": close / p1550 - 1,
         "auction_print": close / p1600t - 1, "on": rd(O["09:30"]) / base - 1}
    sig = D["ret"].rolling(VOL_WIN, min_periods=40).std().shift(1).reindex(index=days, columns=eq)
    zs = lambda x: x / sig  # noqa: E731
    T = len(days)
    idx = block_idx(T, L=5)
    g5 = {"IDX3": ["SPY", "QQQ", "IWM"], "LETF4": LETF, "SPDR11": SPDR, "STK_HI4": STK_HI,
          "STK_LO5": ["AAPL", "MSFT", "AMZN", "GOOGL", "META"]}
    g5["ALL5"] = g5["IDX3"] + LETF + SPDR + ["SMH"] + STK_HI + g5["STK_LO5"]
    out = {"days": T, "start": str(days.min().date()), "end": str(days.max().date()), "groups": g5, "bootstrap_block": 5}
    for g, mem in g5.items():
        mem = [t for t in mem if t in eq]
        o = {}
        for nm, xk, yk in [("first_half_hour->last", "fh", "last"), ("sofar->last", "sofar", "last"),
                           ("r12->last", "r12", "last"), ("sofar->1530_1550", "sofar", "last_a_1530_1550"),
                           ("sofar->1550_close", "sofar", "last_b_1550_close"), ("sofar->auction_print", "sofar", "auction_print")]:
            r = pooled_ols(zs(R[yk])[mem], [zs(R[xk])[mem]], days, idx, ["x"])
            r.pop("_boot", None)
            o[nm] = {"beta": r["x"]["beta"], "t_boot": r["x"]["t_boot"], "ci95": r["x"]["ci95"], "n_obs": r["n_obs"]}
        pos = np.sign(R["sofar"][mem])
        pnl = (pos * R["last"][mem]).mean(1)
        o["timing_gross_bp_per_day"] = float(pnl.mean() * 1e4)
        o["timing_gross_sharpe"] = sharpe(pnl)
        pos_fh = np.sign(R["fh"][mem])
        pnl_fh = (pos_fh * R["last"][mem]).mean(1)
        o["fh_timing_gross_bp_per_day"] = float(pnl_fh.mean() * 1e4)
        o["fh_timing_gross_sharpe"] = sharpe(pnl_fh)
        out[g] = o
        variant(f"5m {g}: 6 signal/target specs + 2 timing")
    # futures 5-minute: post-close windows
    fp = bar_pivot(M, ["ES=F", "NQ=F"], ["15:55", "16:10", "16:55"])
    fr = {}
    for f_, e_ in [("ES=F", "SPY"), ("NQ=F", "QQQ")]:
        p16, p1615, p17 = (fp[k][f_].reindex(days) for k in ["15:55", "16:10", "16:55"])
        for nm, post in [("16:00-16:15", p1615 / p16 - 1), ("16:00-17:00", p17 / p16 - 1)]:
            r = ts_reg(post, R["last"][e_].rename("r_last"))
            if "r_last" in r:
                fr[f"{f_}_{nm}_on_{e_}_last"] = {"beta": r["r_last"]["beta"], "t_nw": r["r_last"]["t_nw"], "n": r["n"]}
            r = ts_reg(post, R["last_b_1550_close"][e_].rename("r_last10"))
            if "r_last10" in r:
                fr[f"{f_}_{nm}_on_{e_}_1550_close"] = {"beta": r["r_last10"]["beta"], "t_nw": r["r_last10"]["t_nw"], "n": r["n"]}
    out["futures_post_close_5m"] = fr
    variant("5m futures post-close (2 windows x 2 regressors x 2 futures)")
    log("5m:", {g: (out[g]["sofar->last"]["beta"], out[g]["sofar->last"]["t_boot"], out[g]["first_half_hour->last"]["t_boot"])
                for g in g5})
    return out


# ----------------------------------------------------------------------------- long history: index CFD minute bars
CFD_TIMES = ["09:30", "10:00", "10:30", "13:30", "14:30", "15:00", "15:30", "15:50", "16:00", "16:15", "17:00"]


def download_cfd(inst: str = "USA500IDXUSD", start: str = "2014-01-02", end: str = "2024-03-29", step: int = 1,
                 workers: int = 6, seed: int = 7):
    """Optional cache builder (run with --download): Dukascopy 1-minute BID candles, one LZMA file per UTC day,
    raw bytes stored under data/cache_N2/duka_raw/<inst>/YYYYMMDD.bi5 (decoded later with lzma + numpy only).
    Days are visited in a seeded random order, round-robin across years, so a partial download is an unbiased
    subsample spread over all years. Existing files are skipped; 404 -> empty file."""
    import random
    import threading
    from concurrent.futures import ThreadPoolExecutor
    import requests
    out = CACHE / "duka_raw" / inst
    out.mkdir(parents=True, exist_ok=True)
    days = list(pd.bdate_range(start, end))[::step]
    random.Random(seed).shuffle(days)
    by_year: dict[int, list] = {}
    for d in days:
        by_year.setdefault(d.year, []).append(d)
    order = []
    while any(by_year.values()):
        for yr in sorted(by_year):
            if by_year[yr]:
                order.append(by_year[yr].pop(0))
    loc = threading.local()

    def job(d):
        f = out / f"{d:%Y%m%d}.bi5"
        if f.exists():
            return "skip"
        url = (f"https://datafeed.dukascopy.com/datafeed/{inst}/{d.year}/{d.month - 1:02d}/{d.day:02d}/"
               "BID_candles_min_1.bi5")
        for attempt in range(3):
            try:
                if not hasattr(loc, "s"):
                    loc.s = requests.Session()
                    loc.s.headers["User-Agent"] = "Mozilla/5.0"
                r = loc.s.get(url, timeout=45)
                if r.status_code in (200, 404):
                    f.write_bytes(r.content if r.status_code == 200 else b"")
                    return "ok"
            except Exception:   # noqa: BLE001
                loc.__dict__.pop("s", None)
            time.sleep(2 + 3 * attempt)
        return "fail"

    with ThreadPoolExecutor(workers) as ex:
        st = list(ex.map(job, order))
    log("download", inst, {k: st.count(k) for k in set(st)})


def decode_cfd(inst: str) -> pd.DataFrame:
    """Dukascopy 1-minute BID candles (one LZMA file per UTC day, records >i4: t_sec, open, close, low, high, vol).
    Price at New York time tau = close of the candle that STARTS one minute before tau (candles are start-labelled).
    Cached as date x CFD_TIMES."""
    import lzma
    rawdir = CACHE / "duka_raw" / inst
    files = sorted(rawdir.glob("*.bi5"))
    nonempty = [f for f in files if f.stat().st_size > 0]
    p = CACHE / f"cfd_{inst}_prices.parquet"
    if p.exists():
        cached = pd.read_parquet(p)
        if cached.attrs.get("n_files", -1) == len(nonempty) or len(cached) >= len(nonempty):
            return cached
    rows = {}
    for f in nonempty:
        try:
            raw = lzma.decompress(f.read_bytes(), format=lzma.FORMAT_AUTO)
        except Exception:   # noqa: BLE001  (corrupt download)
            continue
        n = len(raw) // 24
        if n < 600:
            continue
        a = np.frombuffer(raw[:n * 24], dtype=">i4").reshape(n, 6)
        vol = a[:, 5].astype(">i4").view(">f4")
        mins = a[:, 0] // 60
        close = pd.Series(a[:, 2] / 1000.0, index=mins)
        close = close[~close.index.duplicated()]
        d = pd.Timestamp(f.stem)
        off = -int(pd.Timestamp(f"{f.stem} 12:00", tz="America/New_York").utcoffset().total_seconds() // 60)
        rec = {}
        for tau in CFD_TIMES:
            hh, mm = map(int, tau.split(":"))
            m = hh * 60 + mm + off - 1
            rec[tau] = float(close.get(m, np.nan))
        # liquidity check: minutes with ticks during 09:30-16:00 New York time
        lo, hi = 9 * 60 + 30 + off, 16 * 60 + off
        sel = (mins >= lo) & (mins < hi)
        rec["active_min"] = int((vol[sel] > 0).sum())
        rows[d] = rec
    out = pd.DataFrame(rows).T.sort_index()
    out.attrs["n_files"] = len(nonempty)
    out.to_parquet(p)
    return out


def early_close_days(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    out = []
    for d in days:
        if d.month == 11 and d.weekday() == 4 and 23 <= d.day <= 29:     # day after US Thanksgiving
            out.append(d)
        elif d.month == 12 and d.day == 24:
            out.append(d)
        elif d.month == 7 and d.day == 3 and d.weekday() < 4:
            out.append(d)
    return pd.DatetimeIndex(out)


def cfd_analysis(D: dict, inst: str, etf: str, index_tkr: str, R_hourly: dict | None = None) -> dict:
    P = decode_cfd(inst)
    if len(P) < 250:
        return {"error": "insufficient CFD data", "n": len(P)}
    cal = D["cal"]
    P = P.reindex(P.index.intersection(cal))
    # reference = OFFICIAL index close of t-1 (the CFD is basis-adjusted to the cash level: median |CFD 16:00 / official
    # close - 1| = 1.5 bp); this also works for the every-3rd-business-day subsample where day t-1 was not downloaded
    prev16 = D["close"][index_tkr].reindex(cal).shift(1).reindex(P.index)
    days = P.index.difference(early_close_days(P.index))
    ok = (P["active_min"] > 200) & prev16.notna()
    days = days[ok.reindex(days).fillna(False).values]
    P, prev16 = P.reindex(days), prev16.reindex(days)
    s = P["15:30"] / prev16 - 1
    y = P["16:00"] / P["15:30"] - 1
    fh = P["10:00"] / prev16 - 1
    s13 = P["13:30"] / prev16 - 1
    y13 = P["14:30"] / P["13:30"] - 1
    post = P["17:00"] / P["16:00"] - 1
    post15 = P["16:15"] / P["16:00"] - 1
    last10 = P["16:00"] / P["15:50"] - 1
    first20 = P["15:50"] / P["15:30"] - 1
    cc = P["16:00"] / prev16 - 1
    out = {"inst": inst, "n_days": int(len(days)), "start": str(days.min().date()), "end": str(days.max().date()),
           "note": "Dukascopy CFD (futures-based quote, BID side); prices at exact New York minutes; early closes dropped"}
    # alignment checks
    ir = D["ret"][index_tkr].reindex(days)
    dfc = pd.concat([cc.rename("cfd"), ir.rename("idx")], axis=1).dropna()
    out["check_corr_cc_vs_official_index"] = float(dfc.corr().iloc[0, 1])
    out["check_median_abs_diff_bp"] = float((dfc["cfd"] - dfc["idx"]).abs().median() * 1e4)
    if R_hourly is not None:
        ov = pd.concat([y.rename("cfd_last"), R_hourly["r_last"][etf].rename("etf_last"),
                        s.rename("cfd_sofar"), R_hourly["s1530"][etf].rename("etf_sofar")], axis=1).dropna()
        if len(ov) > 10:
            out["check_overlap_days"] = int(len(ov))
            out["check_corr_last_halfhour_vs_etf"] = float(ov[["cfd_last", "etf_last"]].corr().iloc[0, 1])
            out["check_corr_sofar_vs_etf"] = float(ov[["cfd_sofar", "etf_sofar"]].corr().iloc[0, 1])
    sig = D["ret"][index_tkr].rolling(VOL_WIN, min_periods=40).std().shift(1).reindex(days)
    vixp = core.vix().reindex(cal).ffill().shift(1).reindex(days)
    pre = days < pd.Timestamp("2024-02-02")          # before the hourly-ETF sample: out-of-sample for the sign flip
    lo_c, hi_c = 2 * cost_bp(etf)[0] * 1e-4, 2 * cost_bp(etf)[1] * 1e-4

    def summarize(mask, label):
        o = {}
        r = ts_reg(y[mask], s[mask].rename("sofar"))
        o["slope"] = {"beta": r["sofar"]["beta"], "t_nw": r["sofar"]["t_nw"], "r2": r["r2"], "n": r["n"]}
        pnl = (np.sign(s) * y)[mask].dropna()
        o["timing"] = {"mean_bp": float(pnl.mean() * 1e4), "sharpe_gross": sharpe(pnl), "t_nw": core.nw_tstat(pnl),
                       "sharpe_net_low": sharpe(pnl - lo_c), "sharpe_net_high": sharpe(pnl - hi_c),
                       "hit": float((pnl > 0).mean())}
        pf = (np.sign(fh) * y)[mask].dropna()
        o["first_half_hour_timing"] = {"mean_bp": float(pf.mean() * 1e4), "sharpe_gross": sharpe(pf), "t_nw": core.nw_tstat(pf)}
        r = ts_reg(y[mask], fh[mask].rename("fh"))
        o["first_half_hour_slope"] = {"beta": r["fh"]["beta"], "t_nw": r["fh"]["t_nw"]}
        pp = (np.sign(s13) * y13)[mask].dropna()
        o["placebo_1330_1430_timing"] = {"mean_bp": float(pp.mean() * 1e4), "sharpe_gross": sharpe(pp), "t_nw": core.nw_tstat(pp)}
        r = ts_reg(post[mask], y[mask].rename("last"))
        o["post_1600_1700_on_last"] = {"beta": r["last"]["beta"], "t_nw": r["last"]["t_nw"], "n": r["n"]}
        r = ts_reg(post15[mask], last10[mask].rename("last10"))
        o["post_1600_1615_on_last10"] = {"beta": r["last10"]["beta"], "t_nw": r["last10"]["t_nw"]}
        r = ts_reg(first20[mask], s[mask].rename("sofar"))
        o["slope_1530_1550"] = {"beta": r["sofar"]["beta"], "t_nw": r["sofar"]["t_nw"]}
        r = ts_reg(last10[mask], s[mask].rename("sofar"))
        o["slope_1550_1600"] = {"beta": r["sofar"]["beta"], "t_nw": r["sofar"]["t_nw"]}
        z = (s / sig)[mask]
        bins = {}
        for a_, b_ in zip(ZBINS[:-1], ZBINS[1:]):
            m2 = (z.abs() >= a_) & (z.abs() < b_)
            pz = (np.sign(s) * y)[mask][m2].dropna()
            bins[f"[{a_},{b_})"] = {"n": int(len(pz)), "mean_bp": float(pz.mean() * 1e4) if len(pz) else np.nan,
                                     "t_nw": core.nw_tstat(pz) if len(pz) > 30 else np.nan}
        o["absz_bins_timing"] = bins
        for lab, m2 in [("VIX<=20", vixp[mask] <= VIX_CUT), ("VIX>20", vixp[mask] > VIX_CUT)]:
            pz = (np.sign(s) * y)[mask][m2].dropna()
            o[f"timing_{lab}"] = {"n": int(len(pz)), "mean_bp": float(pz.mean() * 1e4), "t_nw": core.nw_tstat(pz) if len(pz) > 30 else np.nan}
        return o

    out["full"] = summarize(pd.Series(True, index=days), "full")
    out["pre_2024-02-02 (out-of-sample for the sign flip)"] = summarize(pd.Series(pre, index=days), "pre")
    yrs = {}
    buckets = [("2014-2016", 2014, 2016), ("2017-2019", 2017, 2019), ("2020-2021", 2020, 2021), ("2022", 2022, 2022),
               ("2023", 2023, 2023), ("2024Q1", 2024, 2024)]
    for yr, a_, b_ in buckets:
        m = pd.Series((days.year >= a_) & (days.year <= b_), index=days)
        if m.sum() > 30:
            r = ts_reg(y[m], s[m].rename("sofar"))
            pnl = (np.sign(s) * y)[m].dropna()
            pf = (np.sign(fh) * y)[m].dropna()
            yrs[str(yr)] = {"n": int(m.sum()), "slope": r["sofar"]["beta"], "slope_t": r["sofar"]["t_nw"],
                            "timing_mean_bp": float(pnl.mean() * 1e4), "timing_sharpe": sharpe(pnl),
                            "timing_t": core.nw_tstat(pnl), "fh_timing_sharpe": sharpe(pf),
                            "placebo_sharpe": sharpe((np.sign(s13) * y13)[m].dropna())}
    out["by_year"] = yrs
    # strategy-level evaluation on the pre-sample period (gross / net, alpha, bootstrap)
    pnl_pre = (np.sign(s) * y)[pre].dropna()
    pf = core.perf(pnl_pre, "d", alpha=True)
    out["strategy_pre_sample"] = {"sharpe_gross": pf["sharpe"], "t_nw": pf["t_nw"], "max_dd_pct": pf["max_dd"] * 100,
                                  "alpha_ann_pct": pf["ff"].get("alpha_ann", np.nan) * 100, "alpha_t": pf["ff"].get("alpha_t", np.nan),
                                  "sharpe_net_low": sharpe(pnl_pre - lo_c), "sharpe_net_high": sharpe(pnl_pre - hi_c),
                                  "breakeven_oneway_bp": float(pnl_pre.mean() / 2 * 1e4), "boot": boot_sharpe(pnl_pre),
                                  "costs_oneway_bp": list(cost_bp(etf))}
    # incremental alpha over the lower-order baseline (always long the last half hour) + daily FF5+UMD+STR
    Fd = core.factors("d")
    X = pd.concat([y[pre].rename("always_long"), Fd[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]]], axis=1)
    r = ts_reg(pnl_pre, X.reindex(pnl_pre.index))
    out["strategy_pre_sample"]["incremental_alpha_bp_per_day"] = r["const"]["beta"] * 1e4
    out["strategy_pre_sample"]["incremental_alpha_t"] = r["const"]["t_nw"]
    out["strategy_pre_sample"]["incremental_n"] = r["n"]
    out["_series"] = {"s": s, "y": y, "pnl": np.sign(s) * y, "post": post}
    for v_ in ["slope", "timing", "first half-hour", "placebo", "post-close", "15:30-15:50/15:50-16:00 split",
               "|z| bins", "VIX split"]:
        variant(f"CFD {inst}: {v_}")
    return out


def cfd_figure(cfd: dict, spy_s: pd.Series | None = None, spy_y: pd.Series | None = None):
    ok = {k: v for k, v in cfd.items() if "by_year" in v}
    if not ok:
        return
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, (inst, c) in enumerate(ok.items()):
        yrs = list(c["by_year"].keys())
        xpos = np.arange(len(yrs))
        axs[0].bar(xpos + (i - 0.5) * 0.4, [c["by_year"][k]["timing_sharpe"] for k in yrs], width=0.4, label=inst)
        axs[1].bar(xpos + (i - 0.5) * 0.4, [c["by_year"][k]["slope_t"] for k in yrs], width=0.4, label=inst)
        axs[0].set_xticks(xpos)
        axs[0].set_xticklabels(yrs, rotation=45, fontsize=8)
        axs[1].set_xticks(xpos)
        axs[1].set_xticklabels(yrs, rotation=45, fontsize=8)
    if spy_s is not None:
        n0 = len(next(iter(ok.values()))["by_year"])
        labs, shs, tts = [], [], []
        for yr in ["2024", "2025", "2026"]:
            ss, yy = spy_s.loc[yr], spy_y.loc[yr]
            pnl = (np.sign(ss) * yy).dropna()
            r = ts_reg(yy, ss.rename("sofar"))
            labs.append(f"{yr} SPY"); shs.append(sharpe(pnl)); tts.append(r["sofar"]["t_nw"])
        xs2 = np.arange(n0, n0 + 3)
        axs[0].bar(xs2, shs, width=0.4, color="C3", label="SPY hourly + official close")
        axs[1].bar(xs2, tts, width=0.4, color="C3", label="SPY hourly + official close")
        for ax in axs:
            ticks = list(ax.get_xticks()) + list(xs2)
            labels = [t.get_text() for t in ax.get_xticklabels()] + labs
            ax.set_xticks(ticks)
            ax.set_xticklabels(labels, rotation=45, fontsize=8)
    axs[0].set_title("timing sign(prev close->15:30) x (15:30->16:00): gross Sharpe by year")
    axs[1].set_title("NW t of slope (15:30->16:00 on prev close->15:30) by year")
    for ax in axs:
        ax.axhline(0, color="k", lw=0.6)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_N2_cfd_by_year.png", dpi=120)
    plt.close(fig)
    # cumulative timing P&L
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for inst, c in ok.items():
        p = c["_series"]["pnl"].dropna()
        ax.plot(p.cumsum() * 1e2, label=inst)
    ax.axhline(0, color="k", lw=0.6)
    ax.axvline(pd.Timestamp("2022-05-11"), color="grey", ls="--", lw=0.8)
    ax.text(pd.Timestamp("2022-05-11"), ax.get_ylim()[1] * 0.9, " SPX daily 0DTE expiries", fontsize=8)
    ax.set_ylabel("cumulative gross return, % (sum)")
    ax.set_title("Index CFD: momentum into the close (15:30 -> 16:00 in the direction of prev close -> 15:30)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_N2_cfd_cum.png", dpi=120)
    plt.close(fig)


def figures(res, prof, pnl_store, xs, rev, days, fut, y, s):
    # (1) intraday profile
    fig, ax = plt.subplots(figsize=(10, 5))
    wins = list(prof["ALL"].keys())
    xpos = np.arange(len(wins))
    groups = ["IDX4", "SPDR11", "STK_HI4", "STK_LO6", "ALL"]
    for i, g in enumerate(groups):
        b = np.array([prof[g][w]["beta"] for w in wins])
        lo = np.array([prof[g][w]["ci95"][0] for w in wins])
        hi = np.array([prof[g][w]["ci95"][1] for w in wins])
        off = (i - 2) * 0.13
        ax.errorbar(xpos + off, b, yerr=[b - lo, hi - b], fmt="o", capsize=3, label=g)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xticks(xpos)
    ax.set_xticklabels(wins, rotation=20, fontsize=8)
    ax.set_ylabel("pooled vol-scaled slope\n(window return on prev close -> window start)")
    ax.set_title("N2: intraday 'propagator' profile (hourly, 2024-02..2026-12; 95% day-block bootstrap CI)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_N2_profile.png", dpi=120)
    plt.close(fig)
    # (2) cumulative P&L
    fig, ax = plt.subplots(figsize=(10, 5))
    for k in ["SPY", "QQQ", "IDX4", "STK_HI4", "STK_LO6", "ALL", "ALL_placebo_1330_1430"]:
        p = pnl_store[k]
        ax.plot(p.cumsum() * 1e2, label=k, lw=1.2 if k != "ALL" else 2.2)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("cumulative gross return, % (sum of daily)")
    ax.set_title("N2: 15:30 -> close in the direction of the day so far (gross; net subtracts 1-20 bp/day)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_N2_cum.png", dpi=120)
    plt.close(fig)
    # (3) LETF intensity vs slope
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, gcol in zip(axs, ["g_snap", "g_tv"]):
        xx = np.log10(xs[gcol].clip(lower=1e-4))
        ax.scatter(xx, xs["beta_own"], c="C0")
        for t in xs.index:
            ax.annotate(t, (xx[t], xs.loc[t, "beta_own"]), fontsize=8)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel(f"log10 Gamma ({gcol}) = sum L(L-1) AUM / ADV")
        ax.set_ylabel("own slope (controlling QQQ so-far)")
    axs[0].set_title("end-2026 AUM snapshot")
    axs[1].set_title("time-averaged AUM proxy")
    fig.tight_layout()
    fig.savefig(FIG / "fig_N2_letf_intensity.png", dpi=120)
    plt.close(fig)
    # (4) post-close reversal scatter
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (f_, e_) in zip(axs, [("ES=F", "SPY"), ("NQ=F", "QQQ")]):
        df = pd.concat([y[e_].rename("x"), fut[f_].rename("y")], axis=1).dropna()
        ax.scatter(df["x"] * 1e4, df["y"] * 1e4, s=6, alpha=0.5)
        b = rev[f_]["post_on_rlast"]["r_last"]
        ax.set_title(f"{f_} 16:00-17:00 vs {e_} 15:30-16:00: slope {b['beta']:.3f} (t {b['t_nw']:.2f})")
        ax.set_xlabel(f"{e_} last half hour, bp")
        ax.set_ylabel(f"{f_} 16-17h, bp")
        ax.axhline(0, color="k", lw=0.5)
        ax.axvline(0, color="k", lw=0.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_N2_postclose.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    if "--download" in sys.argv:       # optional: (re)build the CFD minute-bar cache, then exit
        download_cfd("USA500IDXUSD", "2023-01-02", "2024-03-29", step=1)
        download_cfd("USA500IDXUSD", "2014-01-02", "2022-12-30", step=1)
    else:
        main()
