"""N10V_verify: adversarial verification of the two tradable claims of N10_ou_restoring_force_pairs.

Claim 1  GDX_GLD_design_selected_LIN   : LIN OU-forecast book on GDX/GLD (W=252), next close; validation 2013-2026.
Claim 2  COIN_vs_BTC_at_US_close        : TH threshold book on COIN vs spot BTC at 16:00 New York, next close (2022-2026).

Everything here is re-implemented from scratch (no import of the N10 module):
  * data: Yahoo adj close / open / close from y3_daily_*; adjusted open = open * adjclose / close;
  * BTC at the US close (bar OPEN at 16:00 NY, fallback 15:00 close, 13:00 on NYSE early-close days); alignment
    checked against IBIT. Round 3 rebuilt it from the Coinbase hourly candles cached by N10; those are withdrawn (the
    Coinbase Market Data Terms forbid derived works and algorithm or AI use without written consent), so claim 2 now
    needs a licensed series: --btc-source bitstamp (Bitstamp hourly BTC/USD) or --btc-source binance (Binance Vision
    5-minute BTCUSDT, CC BY-NC-SA 4.0, resampled to hourly bars); without one the BTC load raises. Not re-run since.
    The UTC-day close (BTCUTC, 24:00 UTC) used for the misaligned comparison also comes from that licensed series
    (round 3 took Yahoo's daily BTC-USD close, a Coinbase / CoinMarketCap-sourced quote, withdrawn with BTC16);
  * rolling Engle-Granger OU fit by a plain per-window loop (and a cumulative-sum vectorised version for nulls,
    checked against the loop);
  * two P&L engines: 'orig' (constant target weights x daily returns, cost on weight changes, as N10) and 'real'
    (dollar holdings that DRIFT with prices between trades; trades only when the target changes; drift-inclusive
    turnover; buy-and-hold within a threshold trade).
Checks: design-selection statistic (both estimators), execution lags (skip0/open/skip1/skip2/skip5), window / horizon
sensitivity, shared-table costs (tick-based GDX half-spread) and 2x stress, borrow, factor alpha (FF5+UMD+STR),
incremental alpha over relative reversal and GGR ratio, concentration (top days / years / crises), placebos
(cyclically time-shifted hedge legs; sister pairs), i.i.d. and block bootstrap nulls, trade lists, BTC beta.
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
from data_terms import LICENSED_BTC_SERIES, licensed_btc_bars, price_at_utc_day_end, private_figure  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

EXP = "N10V_verify"
T0 = time.time()
SEED = 777
LAST = "2026-12-29"
DESIGN = ("2003-01-01", "2012-12-31")
VALID = ("2013-01-01", "2026-12-31")
RECENT = ("2015-01-01", "2026-12-31")
BLOCKS = [("2007-01-01", "2012-12-31"), ("2013-01-01", "2017-12-31"), ("2018-01-01", "2022-12-31"),
          ("2023-01-01", "2026-12-31")]
VARIANTS: list[str] = []


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def count(v):
    if v not in VARIANTS:
        VARIANTS.append(v)


# ============================================================================ data
def load_prices(tickers):
    adj = core.load("y3_daily_adjclose")
    opn = core.load("y3_daily_open")
    cls = core.load("y3_daily_close")
    cal = adj["SPY"].dropna().index
    cal = cal[(cal >= "2001-01-01") & (cal <= LAST)]
    A = adj.reindex(cal)[tickers]
    O = opn.reindex(cal)[tickers]
    C = cls.reindex(cal)[tickers]
    A, O, C = A.where(A > 0), O.where(O > 0), C.where(C > 0)
    rcc = A / A.shift(1) - 1
    ron = O * (A / C) / A.shift(1) - 1
    rid = C / O - 1
    return cal, A, C, rcc, ron, rid


def nyse_early_closes(years):
    out = set()
    for y in years:
        nov = pd.date_range(f"{y}-11-01", f"{y}-11-30")
        out.add(nov[nov.dayofweek == 3][3] + pd.Timedelta(days=1))
        out.add(pd.Timestamp(f"{y}-12-24"))
        j3 = pd.Timestamp(f"{y}-07-03")
        if j3.dayofweek <= 3:
            out.add(j3)
    return out


def btc_us_close(cal, source=None):
    """BTC at the US close from a licensed local series ('bitstamp' or 'binance'); raises without one (the round-3
    Coinbase candles are withdrawn). Sub-hourly bars are first aggregated to UTC-hour bars (first open, last close)."""
    hb, bar, _note = licensed_btc_bars(source, "BTC at the US close (BTC16) in experiments/N10V_verify.py")
    if bar != pd.Timedelta("1h"):
        hb = hb.resample("1h", label="left", closed="left").agg({"open": "first", "close": "last"}).dropna()
    ny = hb.index.tz_convert("America/New_York")
    d = ny.tz_localize(None).normalize()
    frame = pd.DataFrame({"day": d, "hour": ny.hour, "open": hb["open"].values, "close": hb["close"].values})
    frame = frame.drop_duplicates(["day", "hour"])
    op = frame.pivot(index="day", columns="hour", values="open")
    cl = frame.pivot(index="day", columns="hour", values="close")
    p16 = op[16].combine_first(cl[15])
    p13 = op[13].combine_first(cl[12])
    ec = [x for x in nyse_early_closes(range(2020, 2027)) if x in p13.index]
    p = p16.copy()
    p.loc[ec] = p13.loc[ec]
    return p.reindex(cal), len(ec)


def btc_utc_close(cal, source=None):
    """BTC at the UTC-day close (24:00 UTC) from the same licensed local series; round 3 used Yahoo's daily BTC-USD
    close (a Coinbase / CoinMarketCap-sourced quote), withdrawn with BTC16."""
    bars, bar, _note = licensed_btc_bars(source, "BTC at the UTC-day close (BTCUTC) in experiments/N10V_verify.py")
    return price_at_utc_day_end(bars, bar).reindex(cal)


# ============================================================================ rolling OU (bare fit)
def rolling_ou_loop(y, x, W):
    """Per-window OLS y = a + b x on [t-W+1, t], residual sd (ddof 2), endpoint z, AR(1) phi of residuals
    (lag and lead separately centred), AR residual sd su (ddof 3)."""
    n = len(y)
    out = {k: np.full(n, np.nan) for k in ("a", "b", "z", "sd", "phi", "su")}
    for t in range(W - 1, n):
        yy, xx = y[t - W + 1:t + 1], x[t - W + 1:t + 1]
        if not (np.isfinite(yy).all() and np.isfinite(xx).all()):
            continue
        X = np.column_stack([np.ones(W), xx])
        coef, *_ = np.linalg.lstsq(X, yy, rcond=None)
        e = yy - X @ coef
        sd = np.sqrt(e @ e / (W - 2))
        e0, e1 = e[:-1] - e[:-1].mean(), e[1:] - e[1:].mean()
        phi = (e0 @ e1) / (e0 @ e0)
        u = e1 - phi * e0
        out["a"][t], out["b"][t] = coef
        out["z"][t], out["sd"][t], out["phi"][t] = e[-1] / sd, sd, phi
        out["su"][t] = np.sqrt(u @ u / (W - 3))
    return out


def rolling_ou_fast(y, x, W):
    """Same quantities from rolling sums (for bootstrap nulls), computed on the contiguous finite range of (y, x)."""
    n_all = len(y)
    out_all = {k: np.full(n_all, np.nan) for k in ("a", "b", "z", "sd", "phi")}
    ok = np.isfinite(y) & np.isfinite(x)
    if ok.sum() < W:
        return out_all
    i0, i1 = np.argmax(ok), n_all - np.argmax(ok[::-1])
    assert ok[i0:i1].all(), "interior NaN"
    res = _rolling_ou_fast_core(y[i0:i1], x[i0:i1], W)
    for k in out_all:
        out_all[k][i0:i1] = res[k]
    return out_all


def _rolling_ou_fast_core(y, x, W):
    n = len(y)
    out = {k: np.full(n, np.nan) for k in ("a", "b", "z", "sd", "phi")}
    y = y - y.mean()
    x = x - x.mean()

    def rs(v, w):  # rolling sum of v over windows of length w ending at index i (i >= w-1)
        c = np.concatenate([[0.0], np.cumsum(v)])
        r = np.full(len(v), np.nan)
        r[w - 1:] = c[w:] - c[:-w]
        return r
    Sx, Sy, Sxx, Syy, Sxy = rs(x, W), rs(y, W), rs(x * x, W), rs(y * y, W), rs(x * y, W)
    b = (Sxy - Sx * Sy / W) / (Sxx - Sx ** 2 / W)
    a = (Sy - b * Sx) / W
    sse = (Syy - Sy ** 2 / W) - b * (Sxy - Sx * Sy / W)
    sd = np.sqrt(np.maximum(sse, 0) / (W - 2))
    z = (y - a - b * x) / sd
    # pairs (s, s+1), s in [t-W+1, t-1]: sums over W-1 pairs ending at pair index t-1
    y0, y1, x0, x1 = y[:-1], y[1:], x[:-1], x[1:]
    m = W - 1
    def rp(v):
        r = rs(v, m)
        o = np.full(n, np.nan)
        o[1:] = r  # pair index s -> window end t = s + 1
        return o
    S0y, S0x, S1y, S1x = rp(y0), rp(x0), rp(y1), rp(x1)
    S0yy, S0xx, S0xy = rp(y0 * y0), rp(x0 * x0), rp(x0 * y0)
    Syy01, Syx01, Sxy01, Sxx01 = rp(y0 * y1), rp(y0 * x1), rp(x0 * y1), rp(x0 * x1)
    Se0 = S0y - m * a - b * S0x
    Se1 = S1y - m * a - b * S1x
    Se0e0 = S0yy + m * a * a + b * b * S0xx - 2 * a * S0y - 2 * b * S0xy + 2 * a * b * S0x
    Se0e1 = (Syy01 - a * S0y - b * Syx01 - a * S1y + m * a * a + a * b * S1x - b * Sxy01 + a * b * S0x
             + b * b * Sxx01)
    num = Se0e1 - Se0 * Se1 / m
    den = Se0e0 - Se0 ** 2 / m
    phi = num / den
    out.update({"a": a, "b": b, "z": z, "sd": sd, "phi": phi})
    return out


# ============================================================================ positions
def th_state(z, b, zin=2.0, zout=0.0):
    n = len(z)
    pos, bfz = np.zeros(n), np.full(n, np.nan)
    s, be = 0, np.nan
    for t in range(n):
        zt = z[t]
        if not np.isfinite(zt):
            s, be = 0, np.nan
        else:
            if (s == 1 and zt >= zout) or (s == -1 and zt <= -zout):
                s, be = 0, np.nan
            if s == 0 and abs(zt) > zin and b[t] > 0:
                s, be = (-1 if zt > 0 else 1), b[t]
        pos[t], bfz[t] = s, be
    return pos, bfz


def spread_weights(n_units, b):
    n_units = np.nan_to_num(n_units)
    bb = np.where(np.isfinite(b), b, 0.0)
    wA = np.where(n_units != 0, n_units / (1 + bb), 0.0)
    wB = np.where(n_units != 0, -n_units * bb / (1 + bb), 0.0)
    return np.column_stack([wA, wB])


def lin_units(ou, H=5, clip=1.0):
    phi, z, b = ou["phi"], ou["z"], ou["b"]
    ok = (phi > 0) & (phi < 1) & (b > 0) & np.isfinite(z)
    return np.where(ok, np.clip(-(1 - np.where(ok, phi, 0) ** H) * np.where(ok, z, 0), -clip, clip), 0.0)


def rev5_units(ou, lA, lB, h=5):
    d5 = np.full(len(lA), np.nan)
    d5[h:] = (lA[h:] - lA[:-h]) - ou["b"][h:] * (lB[h:] - lB[:-h])
    ok = np.isfinite(d5) & (ou["b"] > 0) & np.isfinite(ou["su"])
    return np.where(ok, np.clip(-np.where(ok, d5, 0) / (2 * np.where(ok, ou["su"], 1) * np.sqrt(h)), -1, 1), 0.0)


def ratio_weights(lA, lB, live, W):
    s = pd.Series(lA - lB)
    r = s.rolling(W, min_periods=W)
    zr = ((s - r.mean()) / r.std()).to_numpy(dtype=float, copy=True)
    zr[~live] = np.nan
    pos, _ = th_state(zr, np.ones_like(zr))
    return np.column_stack([pos / 2, -pos / 2])


# ============================================================================ P&L engines
def shift_down(a, k):
    out = np.zeros_like(a)
    if k == 0:
        return a.copy()
    out[k:] = a[:-k]
    return out


def engine_orig(Wt, R, Ron, Rid, rf, mode, c, fee):
    """N10-style: constant target weights times daily returns; cost on target changes only."""
    Wt = np.nan_to_num(Wt)
    R0, On, Id = np.nan_to_num(R), np.nan_to_num(Ron), np.nan_to_num(Rid)
    if mode == "open":
        h_on, h_id = shift_down(Wt, 2), shift_down(Wt, 1)
        gross = (h_on * On).sum(1) + (h_id * Id).sum(1) - rf * h_id.sum(1)
        trade = h_id - h_on
        hold = h_id
    else:
        lag = {"skip0": 1, "skip1": 2, "skip2": 3, "skip5": 6}[mode]
        hold = shift_down(Wt, lag)
        gross = (hold * (R0 - rf[:, None])).sum(1)
        trade = hold - shift_down(Wt, lag + 1)
    cost = (np.abs(trade) * c).sum(1)
    borrow = (np.maximum(-hold, 0) * fee).sum(1) / 252
    return pd.DataFrame({"gross": gross, "cost": cost, "borrow": borrow, "to": np.abs(trade).sum(1),
                         "net": gross - cost - borrow, "expo": np.abs(hold).sum(1)})


def engine_real(Wt, R, Ron, Rid, rf, mode, c, fee, eps=1e-12):
    """Dollar holdings per unit of committed capital that drift with prices; trade to the new target only when the
    target changes (LIN: daily; TH: at entry / exit, i.e. buy-and-hold within a trade). Cost and turnover on the
    actual traded dollars. 'open': trade at the next open; 'skipK': trade at the close K days after the signal."""
    Wt = np.nan_to_num(Wt)
    T, k = Wt.shape
    R0, On, Id = np.nan_to_num(R), np.nan_to_num(Ron), np.nan_to_num(Rid)
    c = np.broadcast_to(c, (T, k)) if np.ndim(c) == 2 else np.broadcast_to(np.asarray(c, float), (T, k))
    gross, cost, to, borrow, expo = (np.zeros(T) for _ in range(5))
    h = np.zeros(k)
    last_target = np.zeros(k)
    if mode == "open":
        for d in range(1, T):
            g = h @ On[d]
            h = h * (1 + On[d])
            tgt = Wt[d - 1]
            if np.any(np.abs(tgt - last_target) > eps):
                tr = tgt - h
                cost[d] += np.abs(tr) @ c[d]
                to[d] += np.abs(tr).sum()
                h = tgt.copy()
                last_target = tgt.copy()
            g += h @ Id[d] - rf[d] * h.sum()
            borrow[d] = np.maximum(-h, 0) @ fee / 252
            expo[d] = np.abs(h).sum()
            h = h * (1 + Id[d])
            gross[d] = g
    else:
        e = {"skip0": 0, "skip1": 1, "skip2": 2, "skip5": 5}[mode]
        for d in range(1, T):
            # earn day d with holdings set at close d-1
            gross[d] = h @ (R0[d] - rf[d])
            borrow[d] = np.maximum(-h, 0) @ fee / 252
            expo[d] = np.abs(h).sum()
            h = h * (1 + R0[d])
            j = d - e
            if j < 0:
                continue
            tgt = Wt[j]
            if np.any(np.abs(tgt - last_target) > eps):
                tr = tgt - h
                cost[d] += np.abs(tr) @ c[d]
                to[d] += np.abs(tr).sum()
                h = tgt.copy()
                last_target = tgt.copy()
    return pd.DataFrame({"gross": gross, "cost": cost, "borrow": borrow, "to": to, "net": gross - cost - borrow,
                         "expo": expo})


# ============================================================================ statistics
def sr(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(252)) if len(x) > 20 and x.std() > 0 else np.nan


def mdd(x):
    c = (1 + pd.Series(x).fillna(0)).cumprod()
    return float((c / c.cummax() - 1).min())


def evaluate(df, cal, a0, a1, live=None, alpha=True):
    x = df.copy()
    x.index = cal
    if live is not None:
        x = x[pd.Series(live, index=cal)]
    x = x.loc[a0:a1]
    if len(x) < 60:
        return {}
    g, n = x["gross"], x["net"]
    out = {"start": str(x.index.min().date()), "end": str(x.index.max().date()), "n": int(len(x)),
           "gross_sharpe": sr(g), "gross_t": core.nw_tstat(g), "gross_mean_ann_pct": float(g.mean() * 25200),
           "vol_ann_pct": float(g.std() * np.sqrt(252) * 100), "net_sharpe": sr(n), "net_t": core.nw_tstat(n),
           "net_mean_ann_pct": float(n.mean() * 25200), "turnover_per_day": float(x["to"].mean()),
           "breakeven_bps": float(g.mean() / x["to"].mean() * 1e4) if x["to"].mean() > 0 else np.nan,
           "net_max_dd_pct": 100 * mdd(n), "mean_gross_exposure": float(x["expo"].mean()),
           "cost_ann_pct": float(x["cost"].mean() * 25200), "borrow_ann_pct": float(x["borrow"].mean() * 25200)}
    if alpha:
        ff = core.factor_alpha(g, "d")
        out.update({"alpha_ann_pct": 100 * ff.get("alpha_ann", np.nan), "alpha_t": ff.get("alpha_t"),
                    "betas": ff.get("betas")})
    return out


def lite_eval(df, cal, a0, a1, live=None):
    return evaluate(df, cal, a0, a1, live, alpha=False)


def hac_ols(y, X, lags):
    return sm.OLS(y, X, missing="drop").fit(cov_type="HAC", cov_kwds={"maxlags": int(lags)})


def rnd(d, k=3):
    if isinstance(d, dict):
        return {kk: rnd(v, k) for kk, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [rnd(v, k) for v in d]
    if isinstance(d, (float, np.floating)):
        return float(round(float(d), k)) if np.isfinite(d) else (None if np.isnan(d) else float(d))
    return d


# ============================================================================ helpers for the analyses
FCOLS = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]
PAIRS20 = [("GDX", "GLD"), ("GDXJ", "GDX"), ("XOP", "XLE"), ("OIH", "XLE"), ("XLE", "USO"), ("SMH", "SOXX"),
           ("KRE", "KBE"), ("XLK", "QQQ"), ("IWM", "SPY"), ("MDY", "SPY"), ("RSP", "SPY"), ("EEM", "EFA"),
           ("FXI", "KWEB"), ("TLT", "IEF"), ("HYG", "JNK"), ("LQD", "IEF"), ("GLD", "SLV"), ("XHB", "ITB"),
           ("IBB", "XBI"), ("XLY", "XRT")]
N10_COST = {"SPY": 0.75, "QQQ": 0.75, "IWM": 0.75, "MDY": 1.5, "RSP": 2.0, "XLE": 1.5, "XLK": 1.5, "XLY": 1.5,
            "TLT": 1.5, "GLD": 1.5, "IBIT": 1.5, "IEF": 1.5, "LQD": 1.5, "HYG": 1.5, "JNK": 2.0, "EEM": 1.5,
            "EFA": 1.5, "GDX": 1.5, "SLV": 2.0, "SMH": 2.0, "KRE": 2.0, "XOP": 2.0, "FXI": 2.0, "USO": 2.0,
            "XBI": 2.0, "GDXJ": 3.0, "OIH": 3.0, "SOXX": 3.0, "KBE": 3.0, "KWEB": 3.0, "XHB": 3.0, "ITB": 3.0,
            "IBB": 3.0, "XRT": 3.0, "MSTR": 3.5, "COIN": 3.5, "BTC16": 7.5, "BTCUTC": 7.5, "BITO": 3.0,
            "MARA": 3.5, "RIOT": 3.5, "CLSK": 4.0, "HOOD": 3.5}


def dressed_slope(ou, lA, lB, cal, a0, a1, s=1, h=5):
    """Selection statistic of N10: D_t = [frozen-spread change from t+s to t+s+h] / sd_t regressed on z_t."""
    n = len(lA)
    fA, fB = np.full(n, np.nan), np.full(n, np.nan)
    fA[:n - (s + h)] = lA[s + h:] - lA[s:n - h]
    fB[:n - (s + h)] = lB[s + h:] - lB[s:n - h]
    D = (fA - ou["b"] * fB) / ou["sd"]
    z = ou["z"]
    m = np.isfinite(D) & np.isfinite(z) & (cal >= pd.Timestamp(a0)) & (cal <= pd.Timestamp(a1))
    if m.sum() < 150:
        return {}
    y, x = D[m], z[m]
    m0 = hac_ols(y, x, h + 5)
    m1 = hac_ols(y, sm.add_constant(x), h + 5)
    return {"beta_origin": float(m0.params[0]), "t_origin": float(m0.tvalues[0]),
            "beta_intercept": float(m1.params[1]), "t_intercept": float(m1.tvalues[1]),
            "intercept": float(m1.params[0]), "mean_z": float(x.mean()), "mean_D": float(y.mean()),
            "corr_zD": float(np.corrcoef(x, y)[0, 1]), "n": int(m.sum())}


def incremental(y, base: dict, cal, a0, a1):
    F = core.factors("d")[FCOLS]
    df = pd.concat([pd.Series(y, index=cal).rename("y")] + [pd.Series(v, index=cal).rename(k) for k, v in base.items()]
                   + [F], axis=1, join="inner").loc[a0:a1].dropna()
    X = sm.add_constant(df[list(base) + FCOLS])
    m = hac_ols(df["y"], X, int(np.floor(4 * (len(df) / 100) ** (2 / 9))))
    return {"alpha_ann_pct": float(m.params["const"] * 25200), "alpha_t": float(m.tvalues["const"]),
            "loadings": {k: round(float(m.params[k]), 3) for k in base},
            "loading_t": {k: round(float(m.tvalues[k]), 2) for k in base}, "n": int(len(df))}


def trades_from_pos(pos, g, lag):
    """Trade-level P&L for a threshold book: decision-date positions pos, daily P&L g by realisation day.
    Trade k is held on realisation days [t0 + lag, t1 + lag - 1] where t0 = first decision day with the position,
    t1 = first decision day after it with a different position."""
    n = len(pos)
    tr = []
    t = 0
    while t < n:
        if pos[t] != 0 and (t == 0 or pos[t - 1] != pos[t]):
            t0 = t
            while t + 1 < n and pos[t + 1] == pos[t0]:
                t += 1
            t1 = t + 1
            d0, d1 = t0 + lag, min(t1 + lag - 1, n - 1)
            if d0 < n:
                tr.append((t0, t1, int(pos[t0]), float(np.sum(g[d0:d1 + 1])), d0, d1))
        t += 1
    return tr


def btc_pair_frame(cal, A, extra: dict):
    """Log prices / returns for pairs that include BTC series (no open data for BTC)."""
    LP = np.log(A.copy())
    R = A / A.shift(1) - 1
    for k, s in extra.items():
        LP[k] = np.log(s)
        R[k] = s / s.shift(1) - 1
    return LP, R


# ============================================================================ CLAIM 1: GDX / GLD
def gdx_gld_section(out):
    tick = sorted({t for p in PAIRS20 for t in p} | {"GDX", "GLD", "GDXJ", "SLV", "SPY"})
    cal, A, C, rcc, ron, rid = load_prices(tick)
    rf = core.factors("d")["RF"].reindex(cal).ffill().fillna(0.0).values
    LP = np.log(A)
    res = {}

    # ---------------- data checks
    dv = core.load("y3_daily_volume").reindex(cal)
    chk = {}
    for t in ("GDX", "GLD"):
        c_, o_ = C[t], core.load("y3_daily_open").reindex(cal)[t]
        r_ = rcc[t].dropna()
        chk[t] = {"first": str(A[t].first_valid_index().date()),
                  "interior_nan": int(A[t].loc[A[t].first_valid_index():].isna().sum()),
                  "frac_open_eq_prev_close": float((o_ == c_.shift(1)).loc[VALID[0]:].mean()),
                  "n_abs_ret_gt_10pct_valid": int((r_.loc[VALID[0]:].abs() > 0.10).sum()),
                  "median_dollar_volume_valid_musd": float((c_ * dv[t]).loc[VALID[0]:VALID[1]].median() / 1e6),
                  "median_price_by_year": {int(k): round(float(v), 1) for k, v in c_.groupby(c_.index.year).median().items()
                                           if k >= 2007}}
    res["data_checks"] = chk

    lA, lB = LP["GDX"].values, LP["GLD"].values
    R2 = rcc[["GDX", "GLD"]].values
    On2, Id2 = ron[["GDX", "GLD"]].values, rid[["GDX", "GLD"]].values
    ou = rolling_ou_loop(lA, lB, 252)
    live = np.isfinite(ou["z"])
    live_day = shift_down(live.astype(float), 1) > 0
    n_lin = lin_units(ou)
    W_lin = spread_weights(n_lin, ou["b"])
    pos, bf = th_state(ou["z"], ou["b"])
    W_th = spread_weights(pos, bf)
    W_ratio = ratio_weights(lA, lB, live, 252)
    W_rev = spread_weights(rev5_units(ou, lA, lB), ou["b"])
    c_n10 = np.array([1.5e-4, 1.5e-4])
    fee_base = np.array([0.005, 0.005])

    # ---------------- (1) reproduction with N10 costs (orig engine)
    rep = {}
    for nm, Wt in (("LIN", W_lin), ("TH", W_th), ("RATIO", W_ratio), ("REV5", W_rev)):
        for mode in ("skip0", "open", "skip1"):
            df = engine_orig(Wt, R2, On2, Id2, rf, mode, c_n10, fee_base)
            count(f"gdxgld:{nm}:{mode}:orig")
            rep[f"{nm}_{mode}"] = {pn: (evaluate(df, cal, a0, a1, live_day) if nm == "LIN" else lite_eval(df, cal, a0, a1, live_day))
                                   for pn, (a0, a1) in (("design", DESIGN), ("validation", VALID), ("recent", RECENT),
                                                        ("full", ("2003-01-01", "2026-12-31")))}
    res["reproduction_n10_costs"] = rep
    log("GDX/GLD reproduction: LIN skip1 valid SR", round(rep["LIN_skip1"]["validation"]["gross_sharpe"], 3),
        "net", round(rep["LIN_skip1"]["validation"]["net_sharpe"], 3), "| open", round(rep["LIN_open"]["validation"]["gross_sharpe"], 3))

    # ---------------- (2) design-selection statistic, both estimators, all 20 pairs (+ LIN validation ranking)
    sel = {}
    for (a, b) in PAIRS20:
        y_, x_ = LP[a].values, LP[b].values
        o_ = rolling_ou_fast(y_, x_, 252)
        lv = shift_down(np.isfinite(o_["z"]).astype(float), 1) > 0
        Wt = spread_weights(lin_units(o_), o_["b"])
        cc = np.array([N10_COST[a], N10_COST[b]]) * 1e-4
        d = {"design": dressed_slope(o_, y_, x_, cal, *DESIGN), "validation": dressed_slope(o_, y_, x_, cal, *VALID)}
        for mode in ("skip1", "open"):
            df = engine_orig(Wt, rcc[[a, b]].values, ron[[a, b]].values, rid[[a, b]].values, rf, mode, cc, fee_base)
            e = lite_eval(df, cal, *VALID, live=lv)
            d[f"LIN_{mode}_valid"] = {k: e.get(k) for k in ("gross_sharpe", "gross_t", "net_sharpe", "breakeven_bps")}
        sel[f"{a}/{b}"] = d
    ts_o = {k: v["design"].get("t_origin") for k, v in sel.items() if v["design"]}
    ts_i = {k: v["design"].get("t_intercept") for k, v in sel.items() if v["design"]}
    lin_t = pd.Series({k: v["LIN_skip1_valid"]["gross_t"] for k, v in sel.items()}).sort_values(ascending=False)
    lin_net = pd.Series({k: v["LIN_skip1_valid"]["net_sharpe"] for k, v in sel.items()}).sort_values(ascending=False)
    res["selection"] = {"per_pair": sel,
                        "selected_through_origin": [k for k, t in ts_o.items() if t is not None and t < -2],
                        "selected_with_intercept": [k for k, t in ts_i.items() if t is not None and t < -2],
                        "LIN_skip1_valid_gross_t_ranking": {k: round(float(v), 2) for k, v in lin_t.items()},
                        "LIN_skip1_valid_net_sharpe_ranking": {k: round(float(v), 2) for k, v in lin_net.items()},
                        "cross_section_mean_LIN_skip1_valid_gross_sharpe": float(np.mean([v["LIN_skip1_valid"]["gross_sharpe"] for v in sel.values()])),
                        "HYG_JNK_LIN_skip1_valid": sel["HYG/JNK"]["LIN_skip1_valid"]}
    log("selection: origin", res["selection"]["selected_through_origin"], "intercept", res["selection"]["selected_with_intercept"])
    log("GDX/GLD design", rnd(sel["GDX/GLD"]["design"], 4))

    # ---------------- (3) execution lags (orig and real engines; N10 costs)
    lags = {}
    for mode in ("skip0", "open", "skip1", "skip2", "skip5"):
        for eng_name, eng in (("orig", engine_orig), ("real", engine_real)):
            df = eng(W_lin, R2, On2, Id2, rf, mode, c_n10, fee_base)
            count(f"gdxgld:LIN:{mode}:{eng_name}")
            e = lite_eval(df, cal, *VALID, live=live_day)
            lags[f"{mode}_{eng_name}"] = {k: e.get(k) for k in ("gross_sharpe", "gross_t", "net_sharpe", "net_t",
                                                                 "turnover_per_day", "breakeven_bps")}
            gq = pd.Series(df["gross"].values, index=cal)[pd.Series(live_day, index=cal)].loc[VALID[0]:VALID[1]]
            lags[f"{mode}_{eng_name}"]["gross_sharpe_ex_2020_03"] = sr(gq.drop(gq.loc["2020-03"].index))
            lags[f"{mode}_{eng_name}"]["gross_pct_2020_03"] = float(gq.loc["2020-03"].sum() * 100)
    res["execution_lags_LIN_valid"] = lags

    # ---------------- (4) shared-table costs: GDX tick-based half spread (+0.5 bp impact, floor 1.5 bp), GLD 1.5 bp
    px = C[["GDX", "GLD"]].ffill().values
    c_gdx = np.maximum(1.5, 0.5 * 0.01 / px[:, 0] * 1e4 + 0.5)
    c_base = np.column_stack([c_gdx, np.full(len(cal), 1.5)]) * 1e-4
    c_base = np.where(np.isfinite(c_base), c_base, 3e-4)
    costs = {"gdx_cost_bp_median_valid": float(np.nanmedian(c_gdx[(cal >= VALID[0])])),
             "gdx_cost_bp_by_year": {int(y): round(float(v), 2) for y, v in pd.Series(c_gdx, index=cal).groupby(cal.year).median().items() if y >= 2007}}
    for mode in ("open", "skip1"):
        for lab, cc, fee in (("base", c_base, fee_base), ("stress2x", 2 * c_base, 2 * fee_base),
                             ("n10", c_n10, fee_base)):
            df = engine_real(W_lin, R2, On2, Id2, rf, mode, cc, fee)
            count(f"gdxgld:LIN:{mode}:real:{lab}")
            costs[f"LIN_{mode}_{lab}"] = {pn: lite_eval(df, cal, a0, a1, live_day) for pn, (a0, a1) in
                                          (("validation", VALID), ("recent", RECENT))}
            if lab == "base":
                costs[f"LIN_{mode}_{lab}"]["validation_full"] = evaluate(df, cal, *VALID, live=live_day)
                res[f"_series_LIN_{mode}"] = df
    res["costs_real_engine"] = costs
    # capacity: daily traded notional for $10M of committed capital vs ADV
    df_b = res["_series_LIN_skip1"]
    tr_daily = pd.Series(df_b["to"].values, index=cal).loc[VALID[0]:VALID[1]].mean() * 1e7
    adv = {t: float((C[t] * dv[t]).loc[VALID[0]:VALID[1]].median()) for t in ("GDX", "GLD")}
    res["capacity_10musd"] = {"mean_daily_traded_usd_both_legs": float(tr_daily),
                              "pct_of_min_leg_median_adv": float(tr_daily / min(adv.values()) * 100), "adv_usd": adv}

    # ---------------- (5) window / horizon / clip sensitivity (orig engine, N10 costs)
    sens = {}
    for Wn in (126, 189, 252, 378, 504):
        o_ = rolling_ou_fast(lA, lB, Wn)
        lv = shift_down(np.isfinite(o_["z"]).astype(float), 1) > 0
        for H in (1, 5, 10, 21):
            if Wn != 252 and H != 5:
                continue
            Wt = spread_weights(lin_units(o_, H=H), o_["b"])
            for mode in ("open", "skip1"):
                df = engine_orig(Wt, R2, On2, Id2, rf, mode, c_n10, fee_base)
                count(f"gdxgld:LIN:W{Wn}:H{H}:{mode}")
                ev = lite_eval(df, cal, *VALID, live=lv)
                ed = lite_eval(df, cal, *DESIGN, live=lv)
                sens[f"W{Wn}_H{H}_{mode}"] = {"valid_gross": ev.get("gross_sharpe"), "valid_net": ev.get("net_sharpe"),
                                              "valid_t": ev.get("gross_t"), "design_gross": ed.get("gross_sharpe")}
    res["sensitivity"] = sens
    vals = [v["valid_gross"] for k, v in sens.items() if k.endswith("skip1")]
    res["sensitivity_summary"] = {"skip1_valid_gross_mean_over_variants": float(np.mean(vals)),
                                  "skip1_valid_gross_min": float(np.min(vals)), "skip1_valid_gross_max": float(np.max(vals)),
                                  "n_variants": len(vals)}

    # ---------------- (6) concentration: years, top days, crises
    g = pd.Series(df_b["gross"].values, index=cal)[pd.Series(live_day, index=cal)].loc[VALID[0]:VALID[1]]
    nnet = pd.Series(df_b["net"].values, index=cal)[pd.Series(live_day, index=cal)].loc[VALID[0]:VALID[1]]
    yr = g.groupby(g.index.year)
    conc = {"by_year": {int(y): {"gross_pct": round(float(x.sum() * 100), 2), "sharpe": round(sr(x), 2)} for y, x in yr},
            "n_years_positive": int((yr.sum() > 0).sum()), "n_years": int(yr.ngroups),
            "share_top10_days_of_total": float(g.nlargest(10).sum() / g.sum()),
            "share_top1pct_days_of_total": float(g.nlargest(int(len(g) * 0.01)).sum() / g.sum()),
            "sharpe_ex_top10_days": sr(g.drop(g.nlargest(10).index)),
            "sharpe_ex_2013": sr(g[g.index.year != 2013]), "sharpe_ex_2020_03": sr(g.drop(g.loc["2020-03"].index)),
            "sharpe_ex_2026": sr(g[g.index.year != 2026]),
            "net_sharpe_2013_2017": sr(nnet.loc["2013":"2017"]), "net_sharpe_2018_2026": sr(nnet.loc["2018":"2026"]),
            "share_first3_trading_days_of_month": float(g[g.groupby([g.index.year, g.index.month]).cumcount().values < 3].sum() / g.sum())}
    # symmetric trimming (dropping only the best days kills ANY low-Sharpe series) and winsorising
    gs = g.sort_values()
    conc["sharpe_trim_top_and_bottom_10_days"] = sr(gs.iloc[10:-10])
    lo_, hi_ = g.quantile(0.01), g.quantile(0.99)
    conc["sharpe_winsor_1pct"] = sr(g.clip(lo_, hi_))
    # first trading days of the month: is the P&L there different from other days?
    dom = g.groupby([g.index.year, g.index.month]).cumcount().values
    f3, rest = g[dom < 3], g[dom >= 3]
    tt = (f3.mean() - rest.mean()) / np.sqrt(f3.var() / len(f3) + rest.var() / len(rest))
    conc["first3_vs_rest"] = {"frac_days_first3": float(len(f3) / len(g)), "mean_bp_first3": float(f3.mean() * 1e4),
                              "mean_bp_rest": float(rest.mean() * 1e4), "t_diff": float(tt),
                              "sharpe_first3": sr(f3), "sharpe_rest": sr(rest)}
    for k_ in (0, 3, 6, 9, 12, 15):
        sel_ = (dom >= k_) & (dom < k_ + 3)
        conc["first3_vs_rest"][f"share_days_{k_ + 1}_{k_ + 3}"] = float(g[sel_].sum() / g.sum())
    res["concentration_LIN_skip1_base"] = conc

    # ---------------- (7) incremental alpha over RATIO + REV5 + FF factors (validation), and over 1-day reversal
    su = ou["su"]
    d1 = np.full(len(lA), np.nan)
    d1[1:] = (lA[1:] - lA[:-1]) - ou["b"][1:] * (lB[1:] - lB[:-1])
    ok1 = np.isfinite(d1) & (ou["b"] > 0) & np.isfinite(su)
    W_rev1 = spread_weights(np.where(ok1, np.clip(-np.where(ok1, d1, 0) / (2 * np.where(ok1, su, 1)), -1, 1), 0), ou["b"])
    inc = {}
    for mode in ("skip1", "open"):
        gl = engine_orig(W_lin, R2, On2, Id2, rf, mode, c_n10, fee_base)["gross"].values
        base = {nm: engine_orig(Wt, R2, On2, Id2, rf, mode, c_n10, fee_base)["gross"].values
                for nm, Wt in (("RATIO", W_ratio), ("REV5", W_rev))}
        inc[f"LIN_{mode}_vs_RATIO_REV5"] = incremental(gl, base, cal, *VALID)
        base["REV1"] = engine_orig(W_rev1, R2, On2, Id2, rf, mode, c_n10, fee_base)["gross"].values
        count(f"gdxgld:REV1:{mode}")
        inc[f"LIN_{mode}_vs_RATIO_REV5_REV1"] = incremental(gl, base, cal, *VALID)
        e1 = lite_eval(engine_orig(W_rev1, R2, On2, Id2, rf, mode, c_n10, fee_base), cal, *VALID, live=live_day)
        inc[f"REV1_{mode}_valid"] = {k: e1.get(k) for k in ("gross_sharpe", "net_sharpe", "turnover_per_day", "breakeven_bps")}
    res["incremental_alpha"] = inc

    # ---------------- (8) placebo: hedge leg GLD cyclically time-shifted by k years (economic link destroyed)
    plac = {}
    rB = np.diff(lB)
    i0 = np.argmax(np.isfinite(lA) & np.isfinite(lB))
    seg_rB = rB[i0:]
    for k in list(range(-8, 0)) + list(range(1, 9)):
        sh_r = np.roll(seg_rB, k * 252)
        lB_s = lB.copy()
        lB_s[i0 + 1:] = lB[i0] + np.cumsum(sh_r)
        RB = np.expm1(np.concatenate([[np.nan], np.diff(lB_s)]))
        o_ = rolling_ou_fast(lA, lB_s, 252)
        lv = shift_down(np.isfinite(o_["z"]).astype(float), 1) > 0
        Wt = spread_weights(lin_units(o_), o_["b"])
        R_s = np.column_stack([R2[:, 0], RB])
        for mode in ("skip1",):
            df = engine_orig(Wt, R_s, R_s * np.nan, R_s * np.nan, rf, mode, c_n10, fee_base)
            plac[k] = lite_eval(df, cal, *VALID, live=lv).get("gross_sharpe")
    pv = np.array([v for v in plac.values() if v is not None and np.isfinite(v)])
    res["placebo_time_shifted_GLD"] = {"valid_gross_sharpe_by_shift_years": plac, "mean": float(pv.mean()),
                                       "sd": float(pv.std()), "max": float(pv.max()),
                                       "frac_ge_observed": float(np.mean(pv >= rep["LIN_skip1"]["validation"]["gross_sharpe"]))}
    count("gdxgld:placebo_shift")

    # ---------------- (9) i.i.d. bootstrap null of the joint daily log returns (no restoring force, no fast mode)
    rng = np.random.default_rng(SEED)
    okr = np.isfinite(lA) & np.isfinite(lB)
    idx = np.where(okr)[0]
    rA_, rB_ = np.diff(lA[idx]), np.diff(lB[idx])
    null_v = []
    for rep_i in range(300):
        j = rng.integers(0, len(rA_), len(rA_))
        yA = np.full(len(cal), np.nan)
        yB = np.full(len(cal), np.nan)
        yA[idx] = np.concatenate([[lA[idx[0]]], lA[idx[0]] + np.cumsum(rA_[j])])
        yB[idx] = np.concatenate([[lB[idx[0]]], lB[idx[0]] + np.cumsum(rB_[j])])
        o_ = rolling_ou_fast(yA, yB, 252)
        lv = shift_down(np.isfinite(o_["z"]).astype(float), 1) > 0
        Wt = spread_weights(lin_units(o_), o_["b"])
        Rb = np.column_stack([np.expm1(np.concatenate([[np.nan], np.diff(yA)])), np.expm1(np.concatenate([[np.nan], np.diff(yB)]))])
        df = engine_orig(Wt, Rb, Rb * np.nan, Rb * np.nan, np.zeros(len(cal)), "skip1", 0.0, np.zeros(2))
        x = pd.Series(df["gross"].values, index=cal)[pd.Series(lv, index=cal)].loc[VALID[0]:VALID[1]]
        null_v.append(sr(x))
    null_v = np.array(null_v)
    obs = rep["LIN_skip1"]["validation"]["gross_sharpe"]
    res["bootstrap_null_iid_LIN_skip1_valid"] = {"mean": float(null_v.mean()), "sd": float(null_v.std()),
                                                 "p95": float(np.percentile(null_v, 95)),
                                                 "p_value_one_sided": float(np.mean(null_v >= obs)), "K": 300}
    count("gdxgld:bootstrap_null")

    # ---------------- (10) sister pairs with the same a-priori rule (my implementation)
    sis = {}
    for (a, b) in (("GDXJ", "GLD"), ("SLV", "GDX"), ("GDXJ", "SLV"), ("GDX", "SLV"), ("GDXJ", "GDX")):
        y_, x_ = LP[a].values, LP[b].values
        o_ = rolling_ou_fast(y_, x_, 252)
        lv = shift_down(np.isfinite(o_["z"]).astype(float), 1) > 0
        Wt = spread_weights(lin_units(o_), o_["b"])
        cc = np.array([N10_COST[a], N10_COST[b]]) * 1e-4
        r_ = {}
        for mode in ("open", "skip1"):
            df = engine_orig(Wt, rcc[[a, b]].values, ron[[a, b]].values, rid[[a, b]].values, rf, mode, cc, fee_base)
            count(f"sister:{a}/{b}:LIN:{mode}")
            r_[mode] = {pn: {k: lite_eval(df, cal, a0, a1, lv).get(k) for k in ("gross_sharpe", "gross_t", "net_sharpe")}
                        for pn, (a0, a1) in (("design", DESIGN), ("validation", VALID))}
        sis[f"{a}/{b}"] = r_
    res["sister_pairs_LIN"] = sis
    vs = [v["skip1"]["validation"]["gross_sharpe"] for v in sis.values()]
    res["sister_pairs_LIN_summary"] = {"mean_valid_gross_skip1": float(np.mean(vs)), "values": vs}

    # ---------------- (11) multiple testing
    from scipy.stats import norm
    t1 = rep["LIN_skip1"]["validation"]["gross_t"]
    t2 = rep["LIN_open"]["validation"]["gross_t"]
    rng2 = np.random.default_rng(1)
    mx = np.abs(rng2.standard_normal((20000, 80))).max(1)
    res["multiple_testing"] = {"n_pair_level_tests_N10": 80, "n_variants_N10": 162,
                               "expected_max_abs_t_of_80_indep": float(mx.mean()),
                               "p95_max_abs_t_of_80_indep": float(np.percentile(mx, 95)),
                               "bonferroni_p_skip1_t": float(min(1, 2 * (1 - norm.cdf(abs(t1))) * 80)),
                               "bonferroni_p_open_t": float(min(1, 2 * (1 - norm.cdf(abs(t2))) * 80))}
    res["_cal"] = cal
    res["_live_day"] = live_day
    return res


# ============================================================================ CLAIM 2: COIN vs BTC at the US close
def coin_btc_section(out, btc_source=None):
    eq = ["COIN", "IBIT", "BITO", "MSTR", "MARA", "RIOT", "CLSK", "HOOD", "SPY"]
    cal, A, C, rcc, ron, rid = load_prices(eq)
    rf = core.factors("d")["RF"].reindex(cal).ffill().fillna(0.0).values
    btc16, n_ec = btc_us_close(cal, btc_source)
    btcutc = btc_utc_close(cal, btc_source)
    res = {}
    b16 = btc16.loc["2020-06-02":]
    res["btc16_checks"] = {"n_nan_after_2020_06": int(b16.isna().sum()), "n_early_close_days_13h": int(n_ec)}
    btc16 = btc16.ffill(limit=2)
    LP, R = btc_pair_frame(cal, A, {"BTC16": btc16, "BTCUTC": btcutc})
    ok = pd.concat([R["IBIT"], R["BTC16"]], axis=1).dropna()
    ok2 = pd.concat([R["IBIT"], R["BTCUTC"]], axis=1).dropna()
    res["btc16_checks"].update({"ibit_vs_btc16_corr": float(ok.corr().iloc[0, 1]),
                                "ibit_vs_btc16_te_bp": float((ok.iloc[:, 0] - ok.iloc[:, 1]).std() * 1e4),
                                "ibit_vs_btcutc_corr": float(ok2.corr().iloc[0, 1])})
    log("BTC16 checks", rnd(res["btc16_checks"], 4))
    starts = {"MSTR": "2020-08-11"}
    cost = {k: v * 1e-4 for k, v in N10_COST.items()}

    def pair_setup(a, b, Wn=252, zin=2.0, zout=0.0):
        lA, lB = LP[a].values.copy(), LP[b].values.copy()
        if a in starts:
            m = cal < pd.Timestamp(starts[a])
            lA[m] = np.nan
            lB[m] = np.nan
        ou_ = rolling_ou_loop(lA, lB, Wn)
        lv = shift_down(np.isfinite(ou_["z"]).astype(float), 1) > 0
        pos_, bf_ = th_state(ou_["z"], ou_["b"], zin, zout)
        return lA, lB, ou_, lv, pos_, spread_weights(pos_, bf_), spread_weights(lin_units(ou_), ou_["b"])

    def run(a, b, Wt, lv, c=None, fee=None, eng=engine_orig, a0="2020-01-01", a1="2026-12-31", alpha=False):
        Rr = R[[a, b]].values
        c = np.array([cost[a], cost[b]]) if c is None else c
        fee = np.array([0.005, 0.005]) if fee is None else fee
        df = eng(Wt, Rr, Rr * np.nan, Rr * np.nan, rf, "skip1", c, fee)
        return df, evaluate(df, cal, a0, a1, lv, alpha=alpha)

    # ---------------- (1) reproduction (orig engine, N10 costs) and the 'real' buy-and-hold engine
    lA, lB, ou, lv, pos, W_th, W_lin = pair_setup("COIN", "BTC16")
    df_th, e_th = run("COIN", "BTC16", W_th, lv, alpha=True)
    df_lin, e_lin = run("COIN", "BTC16", W_lin, lv)
    df_thr, e_thr = run("COIN", "BTC16", W_th, lv, eng=engine_real)
    count("coin:TH:skip1:orig")
    count("coin:LIN:skip1:orig")
    count("coin:TH:skip1:real")
    res["reproduction"] = {"first_live_day": str(cal[lv][0].date()), "TH_skip1_orig": e_th, "LIN_skip1_orig": e_lin,
                           "TH_skip1_real_buy_and_hold": e_thr}
    res["dressed_slope_s1_h5_full"] = dressed_slope(ou, lA, lB, cal, "2020-01-01", "2026-12-31", s=1, h=5)
    res["dressed_slope_s1_h1_full"] = dressed_slope(ou, lA, lB, cal, "2020-01-01", "2026-12-31", s=1, h=1)
    log("COIN/BTC16 TH skip1 orig SR", round(e_th["gross_sharpe"], 3), "net", round(e_th["net_sharpe"], 3),
        "| real", round(e_thr["gross_sharpe"], 3), "| LIN", round(e_lin["gross_sharpe"], 3))

    # ---------------- (2) trade list and trade-level statistics
    g_o, g_r = df_th["gross"].values, df_thr["gross"].values
    trs = trades_from_pos(pos, g_o, 2)
    trs_r = trades_from_pos(pos, g_r, 2)
    zc = ou["z"]
    tl = []
    for (t0, t1, sgn, pnl_o, d0, d1), tr_r in zip(trs, trs_r):
        tl.append({"decision": str(cal[t0].date()), "enter_close": str(cal[min(t0 + 1, len(cal) - 1)].date()),
                   "exit_close": str(cal[min(t1 + 1, len(cal) - 1)].date()), "days": int(d1 - d0 + 1),
                   "side": "long COIN / short BTC" if sgn > 0 else "short COIN / long BTC",
                   "z_entry": round(float(zc[t0]), 2), "b_entry": round(float(ou["b"][t0]), 2),
                   "pnl_pct_orig": round(100 * pnl_o, 2), "pnl_pct_buyhold": round(100 * tr_r[3], 2),
                   "coin_ret_pct": round(100 * (float(np.prod(1 + np.nan_to_num(R["COIN"].values[d0:d1 + 1]))) - 1), 1),
                   "btc_ret_pct": round(100 * (float(np.prod(1 + np.nan_to_num(R["BTC16"].values[d0:d1 + 1]))) - 1), 1)})
    tp = np.array([t["pnl_pct_orig"] for t in tl]) / 100
    tpr = np.array([t["pnl_pct_buyhold"] for t in tl]) / 100
    # leave-one-trade-out Sharpe of the daily series
    loo = []
    for (t0, t1, sgn, pnl_o, d0, d1) in trs:
        gg = g_o.copy()
        gg[d0:d1 + 1] = 0
        loo.append(sr(pd.Series(gg, index=cal)[pd.Series(lv, index=cal)]))
    best = int(np.argmax(tp))
    res["trades"] = {"list": tl, "n": len(tl), "hit_rate": float(np.mean(tp > 0)), "mean_pct": float(tp.mean() * 100),
                     "median_pct": float(np.median(tp) * 100), "trade_t": float(tp.mean() / tp.std(ddof=1) * np.sqrt(len(tp))),
                     "hit_rate_buyhold": float(np.mean(tpr > 0)), "mean_pct_buyhold": float(tpr.mean() * 100),
                     "share_best_trade_of_total": float(tp.max() / tp.sum()), "share_best2_of_total": float(np.sort(tp)[-2:].sum() / tp.sum()),
                     "loo_sharpe_min": float(np.min(loo)), "loo_sharpe_without_best_trade": float(loo[best]),
                     "frac_days_in_trade": float(np.mean(np.abs(df_th["expo"].values[lv]) > 0)),
                     "sum_pct_long_COIN_trades": float(sum(t["pnl_pct_orig"] for t in tl if t["side"].startswith("long"))),
                     "sum_pct_short_COIN_trades": float(sum(t["pnl_pct_orig"] for t in tl if t["side"].startswith("short")))}
    gser = pd.Series(g_r, index=cal)[pd.Series(lv, index=cal)]
    top = gser.nlargest(5)
    res["trades"]["top5_days_buyhold"] = {str(k.date()): round(float(v) * 100, 2) for k, v in top.items()}
    res["trades"]["share_top5_days_of_total_buyhold"] = float(top.sum() / gser.sum())
    gs_ = gser.sort_values()
    res["trades"]["sharpe_trim_top_and_bottom_5_days_buyhold"] = sr(gs_.iloc[5:-5])
    ev = pd.Timestamp("2025-05-13")  # COIN S&P 500 inclusion announced after the close of 2025-05-12
    res["trades"]["pnl_pct_on_2025_05_13_sp500_inclusion"] = float(gser.get(ev, np.nan) * 100)
    res["trades"]["sharpe_ex_2025_05_13_buyhold"] = sr(gser.drop(ev, errors="ignore"))

    # ---------------- (3) costs and borrow (real buy-and-hold engine)
    cst = {}
    for lab, cmult, fee in (("base", 1, np.array([0.01, 0.05])), ("stress", 2, np.array([0.05, 0.20]))):
        df_, e_ = run("COIN", "BTC16", W_th, lv, c=np.array([cost["COIN"], cost["BTC16"]]) * cmult, fee=fee, eng=engine_real)
        cst[lab] = {k: e_.get(k) for k in ("gross_sharpe", "net_sharpe", "net_t", "breakeven_bps", "cost_ann_pct",
                                         "borrow_ann_pct", "net_max_dd_pct", "turnover_per_day")}
        count(f"coin:TH:skip1:real:{lab}")
    gm = df_thr["gross"].values[lv].mean()
    shortexp = np.maximum(-np.nan_to_num(shift_down(W_th, 2)), 0).sum(1)[lv].mean()
    cst["breakeven_borrow_pct_per_yr_on_short_leg"] = float((gm - df_thr["cost"].values[lv].mean()) / max(shortexp, 1e-12) * 252 * 100)
    res["costs"] = cst

    # ---------------- (4) betas / alpha vs BTC and COIN
    g = pd.Series(g_r, index=cal)[pd.Series(lv, index=cal)]
    X = pd.concat([g.rename("g"), R["BTC16"].rename("BTC"), R["SPY"].rename("SPY")], axis=1).dropna()
    m = hac_ols(X["g"], sm.add_constant(X[["BTC", "SPY"]]), 10)
    res["betas_buyhold"] = {"alpha_ann_pct": float(m.params["const"] * 25200), "alpha_t": float(m.tvalues["const"]),
                            "beta_BTC": float(m.params["BTC"]), "beta_SPY": float(m.params["SPY"]),
                            "ff_alpha": core.factor_alpha(g, "d")}

    # ---------------- (5) sensitivity of the a-priori rule
    sens = {}
    for (Wn, zin, zout) in ((252, 1.5, 0.0), (252, 2.5, 0.0), (126, 2.0, 0.0), (504, 2.0, 0.0), (252, 2.0, 0.5), (189, 2.0, 0.0), (378, 2.0, 0.0)):
        _, _, ou_, lv_, pos_, Wth_, Wlin_ = pair_setup("COIN", "BTC16", Wn, zin, zout)
        _, e1 = run("COIN", "BTC16", Wth_, lv_, eng=engine_real, a0="2022-04-12")
        _, e2 = run("COIN", "BTC16", Wlin_, lv_, eng=engine_orig, a0="2022-04-12")
        n_tr = len(trades_from_pos(pos_, np.zeros(len(pos_)), 2))
        sens[f"W{Wn}_zin{zin}_zout{zout}"] = {"TH_gross": e1.get("gross_sharpe"), "TH_net": e1.get("net_sharpe"),
                                              "TH_t": e1.get("gross_t"), "n_trades": n_tr, "LIN_gross": e2.get("gross_sharpe"),
                                              "start": e1.get("start")}
        count(f"coin:sens:W{Wn}:{zin}:{zout}")
    res["sensitivity_from_2022_04_12"] = sens

    # ---------------- (6) sister pairs and alternative hedge legs (same a-priori rule)
    sis = {}
    for (a, b) in (("MSTR", "BTC16"), ("MARA", "BTC16"), ("RIOT", "BTC16"), ("CLSK", "BTC16"), ("HOOD", "BTC16"),
                   ("COIN", "IBIT"), ("COIN", "BITO"), ("COIN", "BTCUTC"), ("MSTR", "IBIT")):
        _, _, ou_, lv_, pos_, Wth_, Wlin_ = pair_setup(a, b)
        if not lv_.any():
            continue
        r_ = {"first_live": str(cal[lv_][0].date())}
        for per, a0 in (("own", "2020-01-01"), ("common_2022_04_12", "2022-04-12")):
            _, e1 = run(a, b, Wth_, lv_, eng=engine_real, a0=a0)
            _, e2 = run(a, b, Wlin_, lv_, eng=engine_orig, a0=a0)
            r_[per] = {"TH_gross": e1.get("gross_sharpe"), "TH_t": e1.get("gross_t"), "LIN_gross": e2.get("gross_sharpe"),
                       "LIN_t": e2.get("gross_t")}
        r_["n_trades"] = len(trades_from_pos(pos_, np.zeros(len(pos_)), 2))
        sis[f"{a}/{b}"] = r_
        count(f"coin:sister:{a}/{b}")
    res["sister_and_alt_hedge"] = sis
    btc_sis = [v["common_2022_04_12"]["TH_gross"] for k, v in sis.items() if k.endswith("/BTC16") and v["common_2022_04_12"]["TH_gross"] is not None]
    res["sister_summary"] = {"mean_TH_gross_crypto_equities_vs_BTC16_ex_COIN": float(np.nanmean(btc_sis)),
                             "values": btc_sis}
    # buy-and-hold engine TH for COIN on the same common period, for the empirical-Bayes pooling below
    _, e_c = run("COIN", "BTC16", W_th, lv, eng=engine_real, a0="2022-04-12")
    res["sister_summary"]["COIN_TH_gross_buyhold_common"] = e_c.get("gross_sharpe")

    # ---------------- (7) bootstrap nulls: i.i.d. and stationary-block resampling of the joint daily log returns
    okr = np.isfinite(lA) & np.isfinite(lB)
    idx = np.where(okr)[0]
    rA_, rB_ = np.diff(lA[idx]), np.diff(lB[idx])
    rng = np.random.default_rng(SEED)
    nulls = {}
    for kind, K in (("iid", 1000), ("block10", 500)):
        srs, hits, ntr = [], [], []
        for _ in range(K):
            n = len(rA_)
            if kind == "iid":
                j = rng.integers(0, n, n)
            else:
                j = np.empty(n, dtype=int)
                j[0] = rng.integers(n)
                new = rng.random(n) < 0.1
                st = rng.integers(0, n, n)
                for i in range(1, n):
                    j[i] = st[i] if new[i] else (j[i - 1] + 1) % n
            yA = np.full(len(cal), np.nan)
            yB = np.full(len(cal), np.nan)
            yA[idx] = np.concatenate([[0.0], np.cumsum(rA_[j])])
            yB[idx] = np.concatenate([[0.0], np.cumsum(rB_[j])])
            o_ = rolling_ou_fast(yA, yB, 252)
            lv_ = shift_down(np.isfinite(o_["z"]).astype(float), 1) > 0
            p_, b_ = th_state(o_["z"], o_["b"])
            Wt = spread_weights(p_, b_)
            Rb = np.column_stack([np.expm1(np.concatenate([[np.nan], np.diff(yA)])), np.expm1(np.concatenate([[np.nan], np.diff(yB)]))])
            gg = engine_orig(Wt, Rb, Rb, Rb, np.zeros(len(cal)), "skip1", 0.0, np.zeros(2))["gross"].values
            srs.append(sr(pd.Series(gg[lv_])))
            tt = trades_from_pos(p_, gg, 2)
            ntr.append(len(tt))
            hits.append(np.mean([x[3] > 0 for x in tt]) if tt else np.nan)
        srs, hits, ntr = np.array(srs), np.array(hits), np.array(ntr)
        nulls[kind] = {"K": K, "sharpe_mean": float(np.nanmean(srs)), "sharpe_sd": float(np.nanstd(srs)),
                       "sharpe_p95": float(np.nanpercentile(srs, 95)),
                       "p_sharpe_ge_obs": float(np.nanmean(srs >= e_th["gross_sharpe"])),
                       "hit_rate_mean": float(np.nanmean(hits)), "p_hit_ge_0.9": float(np.nanmean(hits >= 0.9)),
                       "n_trades_mean": float(ntr.mean())}
        res[f"_null_{kind}"] = srs
        log("COIN null", kind, rnd(nulls[kind], 3))
    res["bootstrap_nulls_TH_skip1"] = nulls
    # empirical Bayes: 6 crypto-equity vs BTC16 TH books (same rule, same period); sampling sd from the i.i.d. null
    vals = np.array(btc_sis + [res["sister_summary"]["COIN_TH_gross_buyhold_common"]], float)
    se = nulls["iid"]["sharpe_sd"]
    tau2 = max(vals.var(ddof=1) - se ** 2, 0.0)
    shrink = tau2 / (tau2 + se ** 2)
    res["empirical_bayes_TH"] = {"pairs_mean": float(vals.mean()), "pairs_sd": float(vals.std(ddof=1)),
                                 "sampling_sd": float(se), "tau2": float(tau2), "shrink_weight_on_own": float(shrink),
                                 "posterior_mean_COIN_gross": float(vals.mean() + shrink * (vals[-1] - vals.mean()))}
    count("coin:bootstrap_null")
    res["_series_th"] = (cal, lv, df_thr, ou, pos)
    return res


# ============================================================================ figure + main
def make_figure(g1, g2):
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.2))
    cal = g1["_cal"]
    lv = pd.Series(g1["_live_day"], index=cal)
    for mode, c in (("skip1", "k"), ("open", "b")):
        df = g1[f"_series_LIN_{mode}"]
        x = pd.Series(df["net"].values, index=cal)[lv].loc["2007-01-01":]
        ax[0].plot(x.index, x.cumsum() * 100, color=c, lw=1.2, label=f"GDX/GLD LIN {mode} net (shared-table costs)")
    ax[0].axvline(pd.Timestamp("2013-01-01"), color="grey", lw=0.8)
    ax[0].axhline(0, color="grey", lw=0.5)
    ax[0].set_ylabel("cumulative net excess return, % of committed capital")
    ax[0].set_title("Claim 1: GDX/GLD LIN (validation starts 2013)")
    ax[0].legend(fontsize=7)
    cal2, lv2, df_thr, ou, pos = g2["_series_th"]
    z = pd.Series(ou["z"], index=cal2).loc["2022-01-01":]
    ax[1].plot(z.index, z, color="C2", lw=0.8, label="COIN/BTC16 z (W=252)")
    p = pd.Series(pos, index=cal2).loc["2022-01-01":]
    ax[1].fill_between(p.index, -4, 4, where=p != 0, color="C1", alpha=0.15, label="in a TH trade (decision dates)")
    ax[1].axhline(2, color="grey", ls=":")
    ax[1].axhline(-2, color="grey", ls=":")
    ax1b = ax[1].twinx()
    gser = pd.Series(df_thr["net"].values, index=cal2)[pd.Series(lv2, index=cal2)]
    ax1b.plot(gser.index, gser.cumsum() * 100, color="k", lw=1.2, label="TH skip1 net cum. % (buy-and-hold)")
    ax[1].set_title("Claim 2: COIN vs BTC at 16:00 NY, TH trades")
    ax[1].legend(fontsize=7, loc="upper left")
    ax1b.legend(fontsize=7, loc="lower right")
    nl = g2["_null_iid"]
    ax[2].hist(nl[np.isfinite(nl)], bins=40, color="grey", alpha=0.7, label="i.i.d. bootstrap null (K=1000)")
    ax[2].axvline(g2["reproduction"]["TH_skip1_orig"]["gross_sharpe"], color="r", label="observed COIN/BTC16 TH skip1")
    for k, v in g2["sister_and_alt_hedge"].items():
        x = v["common_2022_04_12"]["TH_gross"]
        if x is not None and np.isfinite(x):
            ax[2].axvline(x, color="C0", ls=":", lw=0.8)
    ax[2].set_title("COIN TH Sharpe vs null; dotted = sister pairs / alt. hedges")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(private_figure("fig_N10V_verify.png"), dpi=110)  # withdrawn from results/ (data-terms audit)
    plt.close(fig)


def strip(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main(btc_source=None):
    if btc_source not in LICENSED_BTC_SERIES:   # fail before claim 1 runs: claim 2 needs a licensed BTC series
        licensed_btc_bars(btc_source, "BTC at the US close (claim 2) in experiments/N10V_verify.py")
    out = {"experiment": EXP, "target": "N10_ou_restoring_force_pairs", "btc16_source": btc_source}
    g1 = gdx_gld_section(out)
    log("GDX/GLD section done")
    g2 = coin_btc_section(out, btc_source)
    log("COIN section done")
    make_figure(g1, g2)
    out["claim1_GDX_GLD_LIN"] = rnd(strip(g1), 4)
    out["claim2_COIN_BTC16_TH"] = rnd(strip(g2), 4)
    c1, c2 = out["claim1_GDX_GLD_LIN"], out["claim2_COIN_BTC16_TH"]
    rp = c1["reproduction_n10_costs"]["LIN_skip1"]["validation"]
    out["summary"] = {
        "claim1": {
            "reproduced_valid_gross_sharpe_t": [rp["gross_sharpe"], rp["gross_t"]],
            "reproduced_valid_net_sharpe_n10_costs": rp["net_sharpe"],
            "valid_net_sharpe_shared_table_costs": c1["costs_real_engine"]["LIN_skip1_base"]["validation"]["net_sharpe"],
            "valid_net_t_shared_table_costs": c1["costs_real_engine"]["LIN_skip1_base"]["validation"]["net_t"],
            "valid_net_sharpe_2x_costs": c1["costs_real_engine"]["LIN_skip1_stress2x"]["validation"]["net_sharpe"],
            "recent_net_sharpe_base_and_2x": [c1["costs_real_engine"]["LIN_skip1_base"]["recent"]["net_sharpe"],
                                              c1["costs_real_engine"]["LIN_skip1_stress2x"]["recent"]["net_sharpe"]],
            "open_valid_net_sharpe_base_and_2x": [c1["costs_real_engine"]["LIN_open_base"]["validation"]["net_sharpe"],
                                                  c1["costs_real_engine"]["LIN_open_stress2x"]["validation"]["net_sharpe"]],
            "design_selection": {"through_origin": c1["selection"]["selected_through_origin"],
                                 "with_intercept": c1["selection"]["selected_with_intercept"],
                                 "gdx_gld_design": c1["selection"]["per_pair"]["GDX/GLD"]["design"]},
            "window_sensitivity_skip1_valid_gross": {k: v["valid_gross"] for k, v in c1["sensitivity"].items() if k.endswith("H5_skip1")},
            "iid_null_p": c1["bootstrap_null_iid_LIN_skip1_valid"]["p_value_one_sided"],
            "time_shift_placebo": {k: v for k, v in c1["placebo_time_shifted_GLD"].items() if k != "valid_gross_sharpe_by_shift_years"},
            "incremental_alpha_t_vs_RATIO_REV5": c1["incremental_alpha"]["LIN_skip1_vs_RATIO_REV5"]["alpha_t"],
            "net_sharpe_2013_2017_vs_2018_2026": [c1["concentration_LIN_skip1_base"]["net_sharpe_2013_2017"],
                                                  c1["concentration_LIN_skip1_base"]["net_sharpe_2018_2026"]],
            "verdict": "numbers reproduce exactly; weak and not significant (net t 1.4 base, 1.0 at 2x costs, i.i.d. null p 0.06); "
                       "the 'design-selected' label is an artefact of demeaning a trending design period (mean z -0.99); "
                       "window-fragile; front-loaded (2018-2026 net 0.15); a known textbook pair (Chan 2008)."},
        "claim2": {
            "reproduced_TH_skip1_orig": [c2["reproduction"]["TH_skip1_orig"]["gross_sharpe"], c2["reproduction"]["TH_skip1_orig"]["net_sharpe"]],
            "TH_skip1_buyhold_net_base_and_stress": [c2["costs"]["base"]["net_sharpe"], c2["costs"]["stress"]["net_sharpe"]],
            "n_trades": c2["trades"]["n"], "trade_t": c2["trades"]["trade_t"],
            "iid_null_p": c2["bootstrap_nulls_TH_skip1"]["iid"]["p_sharpe_ge_obs"],
            "sister_pairs_mean_TH_gross": c2["sister_summary"]["mean_TH_gross_crypto_equities_vs_BTC16_ex_COIN"],
            "empirical_bayes_posterior_gross": c2["empirical_bayes_TH"]["posterior_mean_COIN_gross"],
            "dressed_beta5": c2["dressed_slope_s1_h5_full"],
            "verdict": "numbers reproduce; 10 event-driven trades (S&P inclusion, election, earnings days dominate); one-sided "
                       "null p 0.07 before selection among >25 young-pair variants; sister crypto-equity pairs average 0.11; "
                       "no restoring force; exploratory only, best forward estimate ~0.2."}}
    out["n_variants_verification"] = len(VARIANTS)
    out["variants"] = VARIANTS
    out["runtime_sec"] = round(time.time() - T0, 1)
    core.save_json(out, EXP)
    log("saved", core.RESULTS / f"{EXP}.json")

    # ---- console summary
    r = out["claim1_GDX_GLD_LIN"]
    print("\n=== CLAIM 1 GDX/GLD LIN ===")
    for k in ("LIN_skip1", "LIN_open", "TH_skip1"):
        v = r["reproduction_n10_costs"][k]["validation"]
        print(k, "valid SRg", v["gross_sharpe"], "t", v["gross_t"], "SRn", v["net_sharpe"], "BE", v["breakeven_bps"])
    print("selection origin", r["selection"]["selected_through_origin"], "intercept", r["selection"]["selected_with_intercept"])
    print("GDX/GLD design stat", r["selection"]["per_pair"]["GDX/GLD"]["design"])
    print("lags", {k: (v["gross_sharpe"], v["net_sharpe"]) for k, v in r["execution_lags_LIN_valid"].items()})
    for k in ("LIN_skip1_base", "LIN_skip1_stress2x", "LIN_open_base", "LIN_open_stress2x"):
        v = r["costs_real_engine"][k]
        print(k, "valid SRn", v["validation"]["net_sharpe"], "t", v["validation"]["net_t"], "recent SRn", v["recent"]["net_sharpe"],
              "BE", v["validation"]["breakeven_bps"])
    print("sensitivity", r["sensitivity_summary"])
    print("sens detail", {k: (v["valid_gross"], v["design_gross"]) for k, v in r["sensitivity"].items()})
    print("concentration", {k: v for k, v in r["concentration_LIN_skip1_base"].items() if k != "by_year"})
    print("by year", r["concentration_LIN_skip1_base"]["by_year"])
    print("incremental", r["incremental_alpha"])
    print("placebo", {k: v for k, v in r["placebo_time_shifted_GLD"].items() if k != "valid_gross_sharpe_by_shift_years"})
    print("null", r["bootstrap_null_iid_LIN_skip1_valid"])
    print("sisters", r["sister_pairs_LIN"])
    print("mult", r["multiple_testing"])
    print("capacity", r["capacity_10musd"])
    print("ranking t", r["selection"]["LIN_skip1_valid_gross_t_ranking"])
    print("HYG/JNK", r["selection"]["HYG_JNK_LIN_skip1_valid"])
    r = out["claim2_COIN_BTC16_TH"]
    print("\n=== CLAIM 2 COIN/BTC16 TH ===")
    print("checks", r["btc16_checks"])
    for k in ("TH_skip1_orig", "LIN_skip1_orig", "TH_skip1_real_buy_and_hold"):
        v = r["reproduction"][k]
        print(k, "SRg", v["gross_sharpe"], "t", v["gross_t"], "SRn", v["net_sharpe"], "BE", v["breakeven_bps"], "DD", v["net_max_dd_pct"])
    for t in r["trades"]["list"]:
        print(t)
    print({k: v for k, v in r["trades"].items() if k != "list"})
    print("costs", r["costs"])
    print("betas", r["betas_buyhold"])
    print("sens", r["sensitivity_from_2022_04_12"])
    print("sisters", r["sister_and_alt_hedge"])
    print("sister summary", r["sister_summary"])
    print("nulls", r["bootstrap_nulls_TH_skip1"])
    print("n_variants", out["n_variants_verification"], "runtime", out["runtime_sec"])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="N10V verification (see the module docstring)")
    ap.add_argument("--btc-source", choices=sorted(LICENSED_BTC_SERIES), default=None,
                    help="licensed BTC series for claim 2; required (the round-3 Coinbase candles are withdrawn)")
    main(ap.parse_args().btc_source)
