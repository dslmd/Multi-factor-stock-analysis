"""N10_ou_restoring_force_pairs: Ornstein-Uhlenbeck 'mass terms' between economically linked TRADABLE pairs.

Physics framing
---------------
The log relative price s_t = log P_A - b log P_B - a of two linked instruments is modelled as an OU process
ds = -m s dt + sigma dW.  Its stationary 2-point function <s(t) s(0)> = (sigma^2 / 2m) exp(-m |t|) is the Euclidean
propagator of a free massive field in 0+1 dimensions: m (= ln 2 / half-life) is the MASS, i.e. the restoring force.
m = 0 is a massless, flat (Goldstone-like) direction = no cointegration.
  * BARE mass  m_bare: fitted in-window (AR(1) of the in-window Engle-Granger residual), what a pairs trader 'sees'.
  * DRESSED mass m_dressed: the reversion that the FROZEN spread portfolio (a_t, b_t fixed at t) actually realises out
    of sample, beta_h = slope of (s_{t+1+h} - s_{t+1}) / sd_t on z_t  (OU: beta_h = -phi (1 - phi^h)).
  * FINITE-SIZE GAP: a massless field observed on a window of length W, after its zero mode is removed (the in-window
    regression on levels), shows a spurious gap m_FS ~ c / W (Dickey-Fuller / Engle-Granger bias).  Calibrated with an
    i.i.d. day-bootstrap of each pair (destroys any restoring force, keeps the contemporaneous covariance) and with
    Gaussian random walks.  A bare mass at the finite-size level carries no information.

A-priori settings (task specification; nothing tuned)
------------------------------------------------------
  hedge ratio window W = 252 trading days on log TOTAL-RETURN prices (Yahoo adj close), OLS of A on B with intercept,
  window ends at the decision date t (data <= t only); z_t = endpoint residual / in-window residual sd (ddof 2).
  TH   (threshold): enter when |z| > 2 (short the spread if z > 2, long if z < -2), exit when z crosses 0;
       hedge ratio frozen at entry; weights (+-1, -+b)/(1+b) per unit gross; entry requires b_t > 0.
  LIN  (linear OU forecast): n_t = clip(-(1 - phi_t^5) z_t, -1, 1) = OU-expected reversion over one week in units of
       the stationary sd; weights n_t (1, -b_t)/(1+b_t), updated daily; requires 0 < phi_t < 1 and b_t > 0.
  Baselines (lower-order diagrams / the published effect):
  RATIO (GGR-style distance rule): TH on the log price ratio (b = 1, dollar neutral, 0.5 / 0.5), window mean and sd.
  REV5  (self-propagator = short-term relative reversal): n_t = clip(-D5_t / (2 sigma_u,t sqrt 5), -1, 1) with
       D5_t = (lA_t - lA_{t-5}) - b_t (lB_t - lB_{t-5}).
  Execution: 'open' = signal at close t, trade at the open of t+1; 'skip1' = trade at the close of t+1;
             'skip0' = trade at the close of t (NOT tradable with daily data; diagnostic upper bound only).
  P&L: excess return per unit of committed gross capital, sum_i w_i (r_i - rf); portfolios = committed capital, i.e.
       the average over all LIVE pairs (pairs with a full window), flat pairs earn 0.
  Costs (one-way, per leg, per unit traded): per-ticker table in [0.75, 3.5] bp (BTC spot 7.5 bp) = 'base';
       uniform 1 / 3 / 5 bp scenarios; borrow 0.5%/yr on the short leg (base), 1%/yr scenario.
  Periods: design 2003-2012, validation 2013-2026, recent 2015-2026, 5-year blocks.
  Young pairs (exploratory only): MSTR/IBIT, COIN/IBIT, MSTR/BTC16 (BTC at 16:00 New York, aligned with the US close;
       MSTR from its first BTC purchase 2020-08-11), COIN/BTC16 (extension).  Plus a diagnostic MSTR/BTCutc pair using
       the UTC-day BTC close (24:00 UTC, 3-4h AFTER the US close) to show the look-ahead.
       BTC16 source: round 3 used the Coinbase Exchange hourly open. The Coinbase Market Data Terms forbid derived works
       such as this fixing and algorithm or AI use without written consent, so that series is withdrawn. BTC16 now
       needs a licensed local series: --btc-source bitstamp (Bitstamp hourly BTC/USD) or --btc-source binance
       (Binance Vision 5-minute BTCUSDT, CC BY-NC-SA 4.0); without one the data load raises. Not re-run since.
       BTCutc source: round 3 used Yahoo's daily BTC-USD close (a Coinbase / CoinMarketCap-sourced quote); it is
       withdrawn with BTC16 and now comes from the same licensed series (price at 24:00 UTC).

Pre-registered tests (validation 2013-2026)
-------------------------------------------
  T1 (primary): TH, skip1 (next close), all 20 long-history ETF pairs, net of base costs + 0.5% borrow.
  T2: LIN, same universe and execution.
  T3: TH and LIN on the DESIGN-SELECTED pairs = pairs whose design-period dressed reversion at h = 5 has t < -2.
  M1 (descriptive): pooled dressed slope beta_5 by period; calibration slope vs the bare OU forecast; yearly drift.
  Placebo: the same 19 A-legs with the B-legs cyclically shifted by 7 pairs (economically unrelated pairs).
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from numpy.lib.stride_tricks import sliding_window_view as swv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402
from data_terms import (LICENSED_BTC_SERIES, coinbase_blocked, licensed_btc_bars,  # noqa: E402
                        price_at_ny, price_at_utc_day_end, private_figure)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

EXP = "N10_ou_restoring_force_pairs"
CACHE = ROOT / "data" / "cache_N10"
CACHE.mkdir(exist_ok=True)
T0 = time.time()
SEED = 20261230

# ----------------------------------------------------------------------------- a-priori settings
W = 252
Z_IN, Z_OUT = 2.0, 0.0
H_LIN = 5
REV_H = 5
H_LIST = (1, 5, 21)
ROBUST_W = (126, 504)  # robustness only: half and double the a-priori window
BORROW_BASE, BORROW_HI = 0.005, 0.01
UNIFORM_BP = (1.0, 3.0, 5.0)
DESIGN = ("2003-01-01", "2012-12-31")
VALID = ("2013-01-01", "2026-12-31")
RECENT = ("2015-01-01", "2026-12-31")
FULL = ("2003-01-01", "2026-12-31")
BLOCKS = [("2003-01-01", "2007-12-31"), ("2008-01-01", "2012-12-31"), ("2013-01-01", "2017-12-31"),
          ("2018-01-01", "2022-12-31"), ("2023-01-01", "2026-12-31")]
PERIODS = {"design": DESIGN, "validation": VALID, "recent": RECENT, "full": FULL}
for a_, b_ in BLOCKS:
    PERIODS[f"{a_[:4]}-{b_[:4]}"] = (a_, b_)
FCOLS = ["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]
LAST_DAY = "2026-12-29"  # last complete daily bar

PAIRS = [  # (A, B, group) -- the task's a-priori list, in the task's order
    ("GDX", "GLD", "metals"), ("GDXJ", "GDX", "metals"), ("XOP", "XLE", "energy"), ("OIH", "XLE", "energy"),
    ("XLE", "USO", "energy"), ("SMH", "SOXX", "industry"), ("KRE", "KBE", "industry"), ("XLK", "QQQ", "industry"),
    ("IWM", "SPY", "size"), ("MDY", "SPY", "size"), ("RSP", "SPY", "size"), ("EEM", "EFA", "intl"),
    ("FXI", "KWEB", "intl"), ("TLT", "IEF", "rates"), ("HYG", "JNK", "rates"), ("LQD", "IEF", "rates"),
    ("GLD", "SLV", "metals"), ("XHB", "ITB", "industry"), ("IBB", "XBI", "industry"), ("XLY", "XRT", "industry"),
]
# placebo: the 19 pairs with design data (all but FXI/KWEB), B legs cyclically shifted by 7 -> unrelated pairs
_P19 = [p for p in PAIRS if p[0] != "FXI"]
PLACEBO = [(_P19[i][0], _P19[(i + 7) % 19][1], "placebo") for i in range(19)]
YOUNG = [("MSTR", "IBIT", "crypto"), ("COIN", "IBIT", "crypto"), ("MSTR", "BTC16", "crypto"),
         ("COIN", "BTC16", "crypto_ext")]
DIAG = [("MSTR", "BTCUTC", "diag_misaligned")]
PAIR_START = {"MSTR/BTC16": "2020-08-11", "MSTR/BTCUTC": "2020-08-11", "MSTR/IBIT": "2020-08-11"}

COST_BP = {"SPY": 0.75, "QQQ": 0.75, "IWM": 0.75, "MDY": 1.5, "RSP": 2.0, "XLE": 1.5, "XLK": 1.5, "XLY": 1.5,
           "TLT": 1.5, "GLD": 1.5, "IBIT": 1.5, "IEF": 1.5, "LQD": 1.5, "HYG": 1.5, "JNK": 2.0, "EEM": 1.5,
           "EFA": 1.5, "GDX": 1.5, "SLV": 2.0, "SMH": 2.0, "KRE": 2.0, "XOP": 2.0, "FXI": 2.0, "USO": 2.0,
           "XBI": 2.0, "GDXJ": 3.0, "OIH": 3.0, "SOXX": 3.0, "KBE": 3.0, "KWEB": 3.0, "XHB": 3.0, "ITB": 3.0,
           "IBB": 3.0, "XRT": 3.0, "MSTR": 3.5, "COIN": 3.5, "BTC16": 7.5, "BTCUTC": 7.5}

VARIANTS: list[str] = []


def count(name: str):
    if name not in VARIANTS:
        VARIANTS.append(name)


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def pname(p):
    return f"{p[0]}/{p[1]}"


# ----------------------------------------------------------------------------- data
def fetch_btc_coinbase(start="2020-06-01", end="2026-12-31") -> pd.DataFrame:
    """Round 3 used Coinbase Exchange BTC-USD hourly candles here (cached in data/cache_N10/). Withdrawn: the Coinbase
    Market Data Terms forbid derived works (such as the BTC16 fixing) and algorithm or AI use without written consent.
    Neither the download nor the cached copy is used."""
    coinbase_blocked(f"BTC-USD hourly candles {start}..{end} (download or cached copy) in "
                     "experiments/N10_ou_restoring_force_pairs.py")


def early_close_days(cal: pd.DatetimeIndex) -> set:
    """NYSE 13:00 early closes: day after Thanksgiving, Dec 24 and Jul 3 when they are trading days (Mon-Thu for Jul 3)."""
    out = set()
    for y in range(cal.year.min(), cal.year.max() + 1):
        nov = pd.date_range(f"{y}-11-01", f"{y}-11-30")
        thanks = nov[nov.dayofweek == 3][3]
        out.add(thanks + pd.Timedelta(days=1))
        out.add(pd.Timestamp(f"{y}-12-24"))
        j3 = pd.Timestamp(f"{y}-07-03")
        if j3.dayofweek <= 3:
            out.add(j3)
    return {d for d in out if d in set(cal)}


def build_btc16(cal: pd.DatetimeIndex, source: str | None = None) -> tuple[pd.Series, dict]:
    """BTC at the US close: price at 16:00 New York (13:00 on NYSE early-close days) = open of the bar starting then,
    else close of the bar ending then, from a licensed local series (source 'bitstamp' or 'binance', see
    data_terms.LICENSED_BTC_SERIES). Round 3 built it from Coinbase candles; without a licensed source this raises."""
    bars, bar, note = licensed_btc_bars(source, "BTC16 (BTC at 16:00 New York) in "
                                                "experiments/N10_ou_restoring_force_pairs.py")
    p16 = price_at_ny(bars, bar, 16)
    p13 = price_at_ny(bars, bar, 13)
    ec = early_close_days(cal)
    p = p16.copy()
    for d in ec:
        if d in p13.index:
            p.loc[d] = p13.loc[d]
    p = p.reindex(cal)
    info = {"source": source, "source_note": note, "n_bars": int(len(bars)), "bar": str(bar),
            "first": str(bars.index.min()), "last": str(bars.index.max()),
            "n_early_close_days_used_13h": int(sum(d in p13.index for d in ec))}
    return p, info


def build_btcutc(cal: pd.DatetimeIndex, source: str | None = None) -> tuple[pd.Series, dict]:
    """BTC at the UTC-day close (24:00 UTC = 19:00/20:00 New York, the misaligned clock of the diagnostic pair) from
    the same licensed local series as BTC16. Round 3 took Yahoo's daily BTC-USD close (a Coinbase / CoinMarketCap-
    sourced quote), withdrawn with BTC16; without a licensed source this raises."""
    bars, bar, note = licensed_btc_bars(source, "BTCUTC (BTC at the UTC-day close) in "
                                                "experiments/N10_ou_restoring_force_pairs.py")
    p = price_at_utc_day_end(bars, bar).reindex(cal)
    info = {"source": source, "source_note": note,
            "rule": "close of the bar ending at 24:00 UTC on the date (else open of the bar starting then)",
            "n_nan_on_calendar_after_2020_06": int(p.loc["2020-06-02":].isna().sum())}
    return p, info


def load_data(btc_source: str | None = None):
    adj = core.load("y3_daily_adjclose")
    opn = core.load("y3_daily_open")
    cls = core.load("y3_daily_close")
    cal = adj["SPY"].dropna().index
    # 2026-12-30 is a PARTIAL intraday bar (data pulled during the session: ~half volume, hourly bars end 13:30)
    cal = cal[(cal >= "2001-01-01") & (cal <= LAST_DAY)]
    tick = sorted({t for p in PAIRS + YOUNG + PLACEBO + DIAG for t in p[:2]} - {"BTC16", "BTCUTC"})
    Aj = adj[tick].reindex(cal)
    Op = opn[tick].reindex(cal)
    Cl = cls[tick].reindex(cal)
    Aj, Op, Cl = Aj.where(Aj > 0), Op.where(Op > 0), Cl.where(Cl > 0)
    checks = {}
    # interior gaps on the NYSE calendar
    gaps = {}
    for t in tick:
        s = Aj[t]
        fv, lv = s.first_valid_index(), s.last_valid_index()
        g = int(s.loc[fv:lv].isna().sum())
        if g:
            gaps[t] = g
    checks["interior_price_gaps"] = gaps
    Aj = Aj.ffill(limit=3).where(Aj.bfill().notna())
    Cl = Cl.ffill(limit=3).where(Cl.bfill().notna())
    fac = Aj / Cl
    r_cc = Aj / Aj.shift(1) - 1
    r_on = Op * fac / Aj.shift(1) - 1
    r_id = Cl / Op - 1
    # where the open is missing, assume the trade happens at the previous close (no overnight split)
    miss_open = r_on.isna() & r_cc.notna()
    checks["missing_open_days"] = {t: int(v) for t, v in miss_open.sum().items() if v}
    r_on = r_on.where(~miss_open, 0.0)
    r_id = r_id.where(~miss_open, r_cc)
    # BTC at the US close (16:00 New York) and at the misaligned UTC-day close (24:00 UTC), same licensed series
    btc16, binfo = build_btc16(cal, btc_source)
    checks["btc16"] = binfo
    btcutc, uinfo = build_btcutc(cal, btc_source)
    checks["btcutc"] = uinfo
    for name, s in [("BTC16", btc16), ("BTCUTC", btcutc)]:
        Aj[name] = s
        r_cc[name] = s / s.shift(1) - 1
        r_on[name] = np.nan
        r_id[name] = np.nan
    rf = core.factors("d")["RF"].reindex(cal).ffill().fillna(0.0)
    # consistency check: IBIT vs BTC16 daily returns
    ok = r_cc[["IBIT", "BTC16"]].dropna()
    checks["ibit_vs_btc16"] = {"n": int(len(ok)), "corr": float(ok.corr().iloc[0, 1]),
                               "te_daily_bp": float((ok["IBIT"] - ok["BTC16"]).std() * 1e4)}
    ok2 = r_cc[["IBIT", "BTCUTC"]].dropna()
    checks["ibit_vs_btcutc"] = {"n": int(len(ok2)), "corr": float(ok2.corr().iloc[0, 1]),
                                "te_daily_bp": float((ok2["IBIT"] - ok2["BTCUTC"]).std() * 1e4)}
    return cal, np.log(Aj), r_cc, r_on, r_id, rf, checks


# ----------------------------------------------------------------------------- rolling OU (bare mass)
def rolling_ou(y: np.ndarray, x: np.ndarray, win: int = W, chunk: int = 2500) -> dict:
    """In-window OLS y = a + b x (+e) and AR(1) of the in-window residuals, for every window ending at t."""
    n = len(y)
    keys = ["a", "b", "e", "sd", "z", "phi", "su"]
    out = {k: np.full(n, np.nan) for k in keys}
    if n < win:
        return out
    Yall, Xall = swv(y, win), swv(x, win)
    for s0 in range(0, Yall.shape[0], chunk):
        Y, X = Yall[s0:s0 + chunk], Xall[s0:s0 + chunk]
        mx, my = X.mean(1), Y.mean(1)
        Xc, Yc = X - mx[:, None], Y - my[:, None]
        b = np.einsum("ij,ij->i", Xc, Yc) / np.einsum("ij,ij->i", Xc, Xc)
        a = my - b * mx
        E = Yc - b[:, None] * Xc
        sd = np.sqrt(np.einsum("ij,ij->i", E, E) / (win - 2))
        E0, E1 = E[:, :-1], E[:, 1:]
        E0c, E1c = E0 - E0.mean(1)[:, None], E1 - E1.mean(1)[:, None]
        phi = np.einsum("ij,ij->i", E0c, E1c) / np.einsum("ij,ij->i", E0c, E0c)
        U = E1c - phi[:, None] * E0c
        su = np.sqrt(np.einsum("ij,ij->i", U, U) / (win - 3))
        sl = slice(win - 1 + s0, win - 1 + s0 + len(b))
        out["a"][sl], out["b"][sl], out["e"][sl], out["sd"][sl] = a, b, E[:, -1], sd
        out["z"][sl], out["phi"][sl], out["su"][sl] = E[:, -1] / sd, phi, su
    return out


def half_life(phi: np.ndarray) -> np.ndarray:
    hl = np.full_like(phi, np.nan)
    m = (phi > 0) & (phi < 1)
    hl[m] = np.log(2) / -np.log(phi[m])
    hl[phi >= 1] = np.inf
    return hl


# ----------------------------------------------------------------------------- positions
def th_positions(z: np.ndarray, b: np.ndarray, zin=Z_IN, zout=Z_OUT):
    n = len(z)
    pos = np.zeros(n)
    bf = np.full(n, np.nan)
    s, be = 0, np.nan
    for t in range(n):
        zt = z[t]
        if not np.isfinite(zt):
            s, be = 0, np.nan
        else:
            if s == 1 and zt >= zout:
                s, be = 0, np.nan
            elif s == -1 and zt <= -zout:
                s, be = 0, np.nan
            if s == 0 and abs(zt) > zin and b[t] > 0:
                s = -1 if zt > 0 else 1
                be = b[t]
        pos[t] = s
        bf[t] = be
    return pos, bf


def weights_from_spread(n_units: np.ndarray, b: np.ndarray):
    bb = np.where(np.isfinite(b), b, 0.0)
    nn = np.where(np.isfinite(n_units), n_units, 0.0)
    wA = nn / (1 + bb)
    wB = -nn * bb / (1 + bb)
    wA[nn == 0] = 0.0
    wB[nn == 0] = 0.0
    return wA, wB


def strategy_weights(ou: dict, lA: np.ndarray, lB: np.ndarray, zr: np.ndarray):
    out = {}
    pos, bf = th_positions(ou["z"], ou["b"])
    out["TH"] = weights_from_spread(pos, bf) + (pos,)
    phi, z, b = ou["phi"], ou["z"], ou["b"]
    ok = (phi > 0) & (phi < 1) & (b > 0) & np.isfinite(z)
    n_lin = np.where(ok, np.clip(-(1 - np.where(ok, phi, 0) ** H_LIN) * np.where(ok, z, 0), -1, 1), 0.0)
    out["LIN"] = weights_from_spread(n_lin, b) + (n_lin,)
    posr, _ = th_positions(zr, np.ones_like(zr))
    out["RATIO"] = (posr / 2.0, -posr / 2.0, posr)
    d5 = (lA - np.roll(lA, REV_H)) - b * (lB - np.roll(lB, REV_H))
    d5[:REV_H] = np.nan
    ok5 = np.isfinite(d5) & (b > 0) & np.isfinite(ou["su"])
    n_rev = np.where(ok5, np.clip(-np.where(ok5, d5, 0) / (2 * np.where(ok5, ou["su"], 1) * np.sqrt(REV_H)), -1, 1), 0.0)
    out["REV5"] = weights_from_spread(n_rev, b) + (n_rev,)
    return out


def sh(a: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros_like(a)
    out[k:] = a[:-k]
    return out


def pnl(wA, wB, rA, rB, onA, idA, onB, idB, rf, cA, cB, mode):
    """Daily excess P&L (by realisation day), traded notional and cost, per unit committed gross capital."""
    w1A, w1B, w2A, w2B = sh(wA, 1), sh(wB, 1), sh(wA, 2), sh(wB, 2)

    def prod(w, r):
        return np.where(w == 0, 0.0, w * np.nan_to_num(r))
    if mode == "skip0":
        hA, hB = w1A, w1B
        g = prod(hA, rA - rf) + prod(hB, rB - rf)
        dA, dB = wA - w1A, wB - w1B
    elif mode == "skip1":
        hA, hB = w2A, w2B
        g = prod(hA, rA - rf) + prod(hB, rB - rf)
        dA, dB = w1A - w2A, w1B - w2B
    elif mode == "open":
        hA, hB = w1A, w1B
        g = prod(w2A, onA) + prod(w1A, idA) + prod(w2B, onB) + prod(w1B, idB) - rf * (w1A + w1B)
        dA, dB = w1A - w2A, w1B - w2B
    else:
        raise ValueError(mode)
    to = np.abs(dA) + np.abs(dB)
    cost = cA * np.abs(dA) + cB * np.abs(dB)
    short = np.maximum(-hA, 0) + np.maximum(-hB, 0)
    return g, to, cost, short


# ----------------------------------------------------------------------------- statistics helpers
def lite(pr: pd.Series) -> dict:
    pr = pr.dropna()
    if len(pr) < 60 or pr.std() == 0:
        return {"n": int(len(pr)), "sharpe": np.nan, "t_nw": np.nan, "mean_ann": np.nan}
    return {"n": int(len(pr)), "mean_ann": float(pr.mean() * 252), "vol_ann": float(pr.std() * np.sqrt(252)),
            "sharpe": float(pr.mean() / pr.std() * np.sqrt(252)), "t_nw": float(core.nw_tstat(pr))}


def max_dd(pr: pd.Series) -> float:
    c = (1 + pr.fillna(0)).cumprod()
    return float((c / c.cummax() - 1).min()) if len(c) else np.nan


def ols_hac(y, X, lags):
    m = sm.OLS(y, X, missing="drop").fit(cov_type="HAC", cov_kwds={"maxlags": int(lags)})
    return m


def nw_lrv(g: np.ndarray, lags: int) -> float:
    g = g - g.mean()
    T = len(g)
    v = g @ g / T
    for L in range(1, lags + 1):
        v += 2 * (1 - L / (lags + 1)) * (g[L:] @ g[:-L]) / T
    return v


def stationary_bootstrap_sharpe(x: np.ndarray, reps=2000, block=10, seed=SEED):
    rng = np.random.default_rng(seed)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 60:
        return [np.nan, np.nan]
    p = 1.0 / block
    out = np.empty(reps)
    for r in range(reps):
        idx = np.empty(n, dtype=int)
        idx[0] = rng.integers(n)
        new = rng.random(n) < p
        starts = rng.integers(0, n, n)
        for i in range(1, n):
            idx[i] = starts[i] if new[i] else (idx[i - 1] + 1) % n
        y = x[idx]
        out[r] = y.mean() / y.std() * np.sqrt(252) if y.std() > 0 else np.nan
    return [float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))]


# ----------------------------------------------------------------------------- per-pair engine
MODES = ("skip0", "open", "skip1")
STRATS = ("TH", "LIN", "RATIO", "REV5")


def run_pair(p, cal, LP, r_cc, r_on, r_id, rf, win=W):
    A, B = p[0], p[1]
    key = pname(p)
    lA = LP[A].values.copy()
    lB = LP[B].values.copy()
    st = PAIR_START.get(key)
    if st is not None:
        m = cal < pd.Timestamp(st)
        lA[m] = np.nan
        lB[m] = np.nan
    ou = rolling_ou(lA, lB, win)
    zr_s = pd.Series(lA - lB, index=cal)
    rm = zr_s.rolling(win, min_periods=win)
    zr = ((zr_s - rm.mean()) / rm.std()).to_numpy(dtype=float, copy=True)
    zr[~np.isfinite(ou["z"])] = np.nan  # same live dates as the OU spread
    W8 = strategy_weights(ou, lA, lB, zr)
    live = np.isfinite(ou["z"])
    live_day = sh(live.astype(float), 1) > 0  # pair live on realisation day d if decision at d-1 valid
    rA, rB = r_cc[A].values, r_cc[B].values
    onA, idA, onB, idB = r_on[A].values, r_id[A].values, r_on[B].values, r_id[B].values
    rfv = rf.values
    cA, cB = COST_BP[A] * 1e-4, COST_BP[B] * 1e-4
    res = {"ou": ou, "live": live, "live_day": live_day, "lA": lA, "lB": lB, "W": W8, "pnl": {}}
    has_open = np.isfinite(onA).any() and np.isfinite(onB).any()
    for s in STRATS:
        wA, wB, n_units = W8[s]
        for mode in MODES:
            if mode == "open" and not has_open:
                continue
            g, to, cost, short = pnl(wA, wB, rA, rB, onA, idA, onB, idB, rfv, cA, cB, mode)
            res["pnl"][(s, mode)] = {"g": g, "to": to, "cost": cost, "short": short}
    return res


def trade_stats(pos: np.ndarray, g: np.ndarray, cal: pd.DatetimeIndex, mode: str, period) -> dict:
    """Per-trade stats for a threshold strategy (pos on decision dates; g by realisation day)."""
    lag = 2 if mode in ("skip1", "open") else 1
    tid = np.full(len(pos), -1)
    k = -1
    for t in range(len(pos)):
        if pos[t] != 0 and (t == 0 or pos[t - 1] != pos[t]):
            k += 1
        if pos[t] != 0:
            tid[t] = k
    held = np.full(len(pos), -1)
    held[lag:] = tid[:-lag]
    if mode == "open":
        held1 = np.full(len(pos), -1)
        held1[1:] = tid[:-1]
        held = np.where(held1 >= 0, held1, held)
    df = pd.DataFrame({"tid": held, "g": g}, index=cal)
    df = df[(df.tid >= 0)]
    if not len(df):
        return {"n_trades": 0}
    gr = df.groupby("tid")
    first_day = gr.apply(lambda x: x.index.min())
    sel = (first_day >= pd.Timestamp(period[0])) & (first_day <= pd.Timestamp(period[1]))
    tp = gr["g"].apply(lambda x: float(np.prod(1 + x) - 1))[sel]
    dur = gr.size()[sel]
    if not len(tp):
        return {"n_trades": 0}
    return {"n_trades": int(len(tp)), "mean_days": float(dur.mean()), "median_days": float(dur.median()),
            "hit_rate": float((tp > 0).mean()), "mean_trade_bp": float(tp.mean() * 1e4),
            "median_trade_bp": float(tp.median() * 1e4)}


def frozen_change(res, s: int, h: int) -> np.ndarray:
    """D_t = (s^frozen_{t+s+h} - s^frozen_{t+s}) / sd_t: change of the spread with (a_t, b_t) frozen at t."""
    ou, lA, lB = res["ou"], res["lA"], res["lB"]
    fA = np.roll(lA, -(s + h)) - np.roll(lA, -s)
    fB = np.roll(lB, -(s + h)) - np.roll(lB, -s)
    fA[len(lA) - (s + h):] = np.nan
    fB[len(lB) - (s + h):] = np.nan
    return (fA - ou["b"] * fB) / ou["sd"]


def _hl(beta, h):
    return float(h * np.log(2) / -np.log(1 + beta)) if -1 < beta < 0 else (float("inf") if beta >= 0 else np.nan)


def dressed(res, cal, skips=(0, 1), hs=H_LIST, periods=None) -> dict:
    """Realised (dressed) reversion of the frozen spread: D = (s_{t+s+h} - s_{t+s}) / sd_t on z_t, and calibration slope
    vs the bare OU prediction -phi^s (1 - phi^h) z_t.  Decision date t defines the period.
    PRIMARY estimator: regression THROUGH THE ORIGIN (= P&L of a past-only linear position; unbiased under a martingale
    null).  The with-intercept slope ('_dm') is reported for reference only: estimating the intercept within the period
    induces a Stambaugh bias ~ -h (1 + 3 phi) / T because the innovation of z is ~perfectly correlated with D
    (about -0.07 for h = 5 on one year of data, -0.008 on ten years)."""
    ou = res["ou"]
    periods = periods or PERIODS
    out = {}
    z, phi = ou["z"], ou["phi"]
    for s in skips:
        for h in hs:
            if s == 0 and h != 1:
                continue
            D = frozen_change(res, s, h)
            bare = -(phi ** s) * (1 - phi ** h)
            ok = np.isfinite(D) & np.isfinite(z) & np.isfinite(bare)
            for pn, (a0, a1) in periods.items():
                m = ok & (cal >= pd.Timestamp(a0)) & (cal <= pd.Timestamp(a1))
                if m.sum() < 150:
                    continue
                y, x = D[m], z[m]
                mod0 = ols_hac(y, x, lags=h + 5)
                modc0 = ols_hac(y, bare[m] * x, lags=h + 5)
                mod = ols_hac(y, sm.add_constant(x), lags=h + 5)
                beta0, beta_dm = float(mod0.params[0]), float(mod.params[1])
                bare_mean = float(np.mean(bare[m]))
                out[f"s{s}_h{h}_{pn}"] = {"beta": beta0, "t": float(mod0.tvalues[0]), "bare_beta": bare_mean,
                                          "calib": float(modc0.params[0]), "calib_t": float(modc0.tvalues[0]),
                                          "hl_dressed": _hl(beta0, h), "hl_bare": _hl(bare_mean, h),
                                          "beta_dm": beta_dm, "t_dm": float(mod.tvalues[1]), "n": int(m.sum())}
    return out


def two_pole(res, cal, periods=None) -> dict:
    """Two-mode diagnostic of the frozen spread: lag-1 autocorrelation of daily changes (a negative value = a fast,
    'heavy' transient mode such as closing-price noise / premium-discount) and variance ratios VR(h) = var(D_h) /
    (h var(D_1)) (< 1 = reversion).  For spread = random walk (variance w^2 per day) + white noise (eta^2):
    rho1 = -eta^2 / (w^2 + 2 eta^2); eta^2 / sd^2 is the share of the in-window spread variance in the heavy mode."""
    periods = periods or PERIODS
    D1 = frozen_change(res, 0, 1)
    Dh = {h: frozen_change(res, 0, h) for h in (5, 21, 63)}
    out = {}
    for pn, (a0, a1) in periods.items():
        m = np.isfinite(D1) & (cal >= pd.Timestamp(a0)) & (cal <= pd.Timestamp(a1))
        if m.sum() < 250:
            continue
        x = pd.Series(np.where(m, D1, np.nan))
        g0 = float(np.nanmean(x ** 2))
        g1 = float(np.nanmean(x * x.shift(1)))
        r = {"rho1": g1 / g0, "eta2_over_sd2": max(-g1, 0.0), "w2_over_sd2": g0 + 2 * g1}
        for h, D in Dh.items():
            mh = m & np.isfinite(D)
            r[f"VR{h}"] = float(np.nanmean(D[mh] ** 2) / (h * g0)) if mh.sum() > 100 else np.nan
        out[pn] = r
    return out


def pooled_dressed(results: dict, keys: list, cal, s=1, h=5, period=VALID) -> dict:
    """Pooled slope of D on z across pairs; PRIMARY through the origin (P&L-consistent, no Stambaugh bias),
    '_dm' with pair-period fixed effects (reference; biased in short periods).  Driscoll-Kraay-type t from the
    date-level score series (NW lags h + 5)."""
    rows = []
    for k in keys:
        res = results[k]
        ou = res["ou"]
        D = frozen_change(res, s, h)
        bare = -(ou["phi"] ** s) * (1 - ou["phi"] ** h)
        m = np.isfinite(D) & np.isfinite(ou["z"]) & np.isfinite(bare) & (cal >= pd.Timestamp(period[0])) & \
            (cal <= pd.Timestamp(period[1]))
        if m.sum() < 150:
            continue
        rows.append((ou["z"][m], D[m], np.asarray(cal[m]), bare[m] * ou["z"][m]))
    if not rows:
        return {}
    out = {"n_pairs": len(rows), "n": int(sum(len(r[0]) for r in rows))}
    for dm in (False, True):
        x = np.concatenate([r[0] - (r[0].mean() if dm else 0) for r in rows])
        y = np.concatenate([r[1] - (r[1].mean() if dm else 0) for r in rows])
        bb = np.concatenate([r[3] - (r[3].mean() if dm else 0) for r in rows])
        d = np.concatenate([r[2] for r in rows])
        for name, reg in [("beta", x), ("calib", bb)]:
            beta = float((reg * y).sum() / (reg * reg).sum())
            g = pd.Series(reg * (y - beta * reg)).groupby(d).sum().values
            var = len(g) * nw_lrv(g, h + 5) / (reg * reg).sum() ** 2
            suf = "_dm" if dm else ""
            out[name + suf] = beta
            out[name + suf + "_t"] = float(beta / np.sqrt(var))
    out["hl_dressed"] = _hl(out["beta"], h)
    return out


# ----------------------------------------------------------------------------- portfolio aggregation
def portfolio(results: dict, keys: list, cal, strat: str, mode: str, borrow=BORROW_BASE) -> pd.DataFrame | None:
    G, TO, C, S, L = [], [], [], [], []
    for k in keys:
        pr = results[k]["pnl"].get((strat, mode))
        if pr is None:
            continue
        G.append(pr["g"])
        TO.append(pr["to"])
        C.append(pr["cost"])
        S.append(pr["short"])
        L.append(results[k]["live_day"])
    if not G:
        return None
    G, TO, C, S, L = map(np.vstack, (G, TO, C, S, L))
    nl = L.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        df = pd.DataFrame({"gross": np.where(nl > 0, (G * L).sum(0) / nl, np.nan),
                           "to": np.where(nl > 0, (TO * L).sum(0) / nl, np.nan),
                           "cost": np.where(nl > 0, (C * L).sum(0) / nl, np.nan),
                           "short": np.where(nl > 0, (S * L).sum(0) / nl, np.nan),
                           "n_live": nl}, index=cal)
    df["net"] = df["gross"] - df["cost"] - df["short"] * borrow / 252
    return df


def eval_portfolio(df: pd.DataFrame, periods=("design", "validation", "recent", "full"), full_stats=True) -> dict:
    out = {}
    for pn in periods:
        a0, a1 = PERIODS[pn]
        x = df.loc[a0:a1]
        x = x[x["n_live"] > 0]
        if len(x) < 120:
            continue
        g = x["gross"]
        d = core.perf(g, "d") if full_stats else lite(g)
        r = {"start": str(x.index.min().date()), "end": str(x.index.max().date()), "n_days": int(len(x)),
             "mean_live_pairs": float(x["n_live"].mean()),
             "gross_sharpe": d.get("sharpe"), "gross_t": d.get("t_nw"), "gross_mean_ann": d.get("mean_ann"),
             "vol_ann": d.get("vol_ann"),
             "turnover_per_day": float(x["to"].mean()),
             "breakeven_bps": float(g.mean() / x["to"].mean() * 1e4) if x["to"].mean() > 0 else np.nan}
        net = x["net"]
        ln = lite(net)
        r.update({"net_sharpe": ln["sharpe"], "net_t": ln["t_nw"], "net_mean_ann": ln.get("mean_ann"),
                  "net_max_dd": max_dd(net)})
        for bp in UNIFORM_BP:
            nb = g - bp * 1e-4 * x["to"] - x["short"] * BORROW_BASE / 252
            r[f"net_sharpe_{bp:g}bp"] = lite(nb)["sharpe"]
        nh = g - x["cost"] - x["short"] * BORROW_HI / 252
        r["net_sharpe_borrow1pct"] = lite(nh)["sharpe"]
        if full_stats:
            ff = d.get("ff", {})
            r["alpha_ann"] = ff.get("alpha_ann")
            r["alpha_t"] = ff.get("alpha_t")
            r["betas"] = ff.get("betas")
        out[pn] = r
    return out


def first_days_share(g: pd.Series, k=3) -> float:
    g = g.dropna()
    if not len(g) or g.sum() == 0:
        return np.nan
    dom = g.groupby([g.index.year, g.index.month]).cumcount()
    return float(g[dom.values < k].sum() / g.sum())


def incremental_alpha(y: pd.Series, base: dict, period=VALID) -> dict:
    F = core.factors("d")[FCOLS]
    df = pd.concat([y.rename("y")] + [v.rename(k) for k, v in base.items()] + [F], axis=1, join="inner")
    df = df.loc[period[0]:period[1]].dropna()
    if len(df) < 250:
        return {}
    X = sm.add_constant(df[list(base) + FCOLS])
    m = ols_hac(df["y"], X, lags=int(np.floor(4 * (len(df) / 100) ** (2 / 9))))
    return {"alpha_ann": float(m.params["const"] * 252), "alpha_t": float(m.tvalues["const"]),
            "loadings": {k: round(float(m.params[k]), 3) for k in base},
            "loading_t": {k: round(float(m.tvalues[k]), 2) for k in base}, "n": int(len(df))}


# ----------------------------------------------------------------------------- nulls (finite-size gap)
def gaussian_null(nwin=4000, rho=0.8, seed=SEED, win=W) -> dict:
    rng = np.random.default_rng(seed)
    e1 = rng.standard_normal((nwin, win))
    e2 = rho * e1 + np.sqrt(1 - rho ** 2) * rng.standard_normal((nwin, win))
    X, Y = np.cumsum(e1, 1) * 0.01, np.cumsum(e2, 1) * 0.012
    hl = []
    for i in range(0, nwin, 1000):
        Xc = X[i:i + 1000] - X[i:i + 1000].mean(1)[:, None]
        Yc = Y[i:i + 1000] - Y[i:i + 1000].mean(1)[:, None]
        b = (Xc * Yc).sum(1) / (Xc * Xc).sum(1)
        E = Yc - b[:, None] * Xc
        E0, E1 = E[:, :-1], E[:, 1:]
        E0c, E1c = E0 - E0.mean(1)[:, None], E1 - E1.mean(1)[:, None]
        phi = (E0c * E1c).sum(1) / (E0c * E0c).sum(1)
        hl.append(half_life(phi))
    hl = np.concatenate(hl)
    phi_imp = 2 ** (-1 / hl)
    return {"median_hl": float(np.median(hl)), "p10_hl": float(np.percentile(hl, 10)),
            "p90_hl": float(np.percentile(hl, 90)), "mean_T_phi_minus_1": float(np.mean(win * (phi_imp - 1))),
            "note": "two Gaussian random walks (corr 0.8), no cointegration; EG residual AR(1) in a 252-day window"}


def bootstrap_null(res, cal, K=8, seed=SEED) -> dict:
    """i.i.d. day-bootstrap of the pair's joint log returns -> random walks with the same contemporaneous covariance and
    no restoring force. Returns the distribution of the median bare half-life and of the TH skip1 gross Sharpe."""
    rng = np.random.default_rng(seed)
    lA, lB = res["lA"], res["lB"]
    ok = np.isfinite(lA) & np.isfinite(lB)
    idx = np.where(ok)[0]
    rA, rB = np.diff(lA[idx]), np.diff(lB[idx])
    n = len(rA)
    med_hl, th_sr, lin_sr, frac10 = [], [], [], []
    for _ in range(K):
        j = rng.integers(0, n, n)
        yA = np.concatenate([[0.0], np.cumsum(rA[j])])
        yB = np.concatenate([[0.0], np.cumsum(rB[j])])
        ou = rolling_ou(yA, yB)
        hl = half_life(ou["phi"])
        hl = hl[np.isfinite(ou["phi"])]
        med_hl.append(float(np.median(hl)))
        frac10.append(float(np.mean(hl < 10)))
        sA, sB = np.expm1(np.diff(yA, prepend=np.nan)), np.expm1(np.diff(yB, prepend=np.nan))
        zero = np.zeros_like(sA)
        zr = np.full_like(sA, np.nan)
        Wt = strategy_weights(ou, yA, yB, zr)
        for nm, store in [("TH", th_sr), ("LIN", lin_sr)]:
            wA, wB, _ = Wt[nm]
            g, *_ = pnl(wA, wB, sA, sB, zero, zero, zero, zero, zero, 0.0, 0.0, "skip1")
            g = g[W + 2:]
            store.append(float(g.mean() / g.std() * np.sqrt(252)) if g.std() > 0 else 0.0)
    return {"median_hl": float(np.median(med_hl)), "median_hl_range": [float(min(med_hl)), float(max(med_hl))],
            "frac_windows_hl_lt10": float(np.mean(frac10)), "TH_skip1_gross_sharpe_mean": float(np.mean(th_sr)),
            "TH_skip1_gross_sharpe_sd": float(np.std(th_sr)), "LIN_skip1_gross_sharpe_mean": float(np.mean(lin_sr)),
            "LIN_skip1_gross_sharpe_sd": float(np.std(lin_sr)), "K": K}


# ----------------------------------------------------------------------------- main
def main(btc_source: str | None = None):
    out = {"experiment": EXP, "btc16_source": btc_source, "settings": {
        "W": W, "z_in": Z_IN, "z_out": Z_OUT, "H_lin": H_LIN, "rev_h": REV_H, "h_list": list(H_LIST),
        "borrow_base": BORROW_BASE, "borrow_hi": BORROW_HI, "uniform_bp": list(UNIFORM_BP), "cost_bp": COST_BP,
        "design": DESIGN, "validation": VALID, "recent": RECENT, "pairs": [pname(p) for p in PAIRS],
        "placebo": [pname(p) for p in PLACEBO], "young": [pname(p) for p in YOUNG], "diag": [pname(p) for p in DIAG]}}
    cal, LP, r_cc, r_on, r_id, rf, checks = load_data(btc_source)
    out["data_checks"] = checks
    log("data loaded", len(cal), "days;", checks)

    # ---------------- per-pair engines
    results = {}
    for p in PAIRS + PLACEBO + YOUNG + DIAG:
        k = pname(p)
        if k in results:
            continue
        results[k] = run_pair(p, cal, LP, r_cc, r_on, r_id, rf)
    log("pair engines done:", len(results))
    real = [pname(p) for p in PAIRS]
    plac = [pname(p) for p in PLACEBO]
    groups = {pname(p): p[2] for p in PAIRS}

    # ---------------- bare and dressed mass per pair
    pair_out = {}
    hl_year = {}
    for p in PAIRS + YOUNG + DIAG + PLACEBO:
        k = pname(p)
        if k in pair_out:
            continue
        res = results[k]
        ou = res["ou"]
        live = res["live"]
        hl = pd.Series(half_life(ou["phi"]), index=cal)[live]
        b = pd.Series(ou["b"], index=cal)[live]
        d = {"group": p[2], "first_decision": str(cal[live][0].date()) if live.any() else None,
             "n_live": int(live.sum())}
        bh = {}
        for pn, (a0, a1) in PERIODS.items():
            x = hl.loc[a0:a1]
            if len(x) > 100:
                bh[pn] = {"median_hl": float(np.median(x)), "frac_phi_ge1": float(np.mean(~np.isfinite(x))),
                          "b_median": float(b.loc[a0:a1].median()), "b_frac_nonpos": float((b.loc[a0:a1] <= 0).mean()),
                          "sd_median": float(np.nanmedian(pd.Series(ou["sd"], index=cal)[live].loc[a0:a1]))}
        d["bare"] = bh
        d["dressed"] = dressed(res, cal)
        d["two_pole"] = two_pole(res, cal)
        if k in real or k in plac:
            hl_year[k] = hl.replace(np.inf, np.nan).groupby(hl.index.year).median()
        pair_out[k] = d
    log("bare/dressed per pair done")

    # ---------------- nulls for the bare mass (finite-size gap)
    gnull = gaussian_null()
    bnull = {}
    for k in real:
        bnull[k] = bootstrap_null(results[k], cal)
    out["null_mass"] = {"gaussian_rw": gnull, "bootstrap": bnull}
    log("nulls done; gaussian median HL", round(gnull["median_hl"], 1))

    # ---------------- per-pair strategy stats
    for p in PAIRS + YOUNG + DIAG + PLACEBO:
        k = pname(p)
        res = results[k]
        st = {}
        for (s, mode), pr in res["pnl"].items():
            if s not in ("TH", "LIN"):
                continue
            g = pd.Series(pr["g"], index=cal)
            net = g - pd.Series(pr["cost"], index=cal) - pd.Series(pr["short"], index=cal) * BORROW_BASE / 252
            lv = pd.Series(res["live_day"], index=cal)
            g, net = g[lv], net[lv]
            to = pd.Series(pr["to"], index=cal)[lv]
            rr = {}
            for pn in ["design", "validation", "recent", "full"] + [f"{a[:4]}-{b[:4]}" for a, b in BLOCKS]:
                a0, a1 = PERIODS[pn]
                x, y, t_ = g.loc[a0:a1], net.loc[a0:a1], to.loc[a0:a1]
                if len(x) < 120:
                    continue
                lg, ln = lite(x), lite(y)
                rr[pn] = {"gross_sharpe": lg["sharpe"], "gross_t": lg["t_nw"], "gross_mean_ann": lg.get("mean_ann"),
                          "net_sharpe": ln["sharpe"], "net_t": ln["t_nw"],
                          "breakeven_bps": float(x.mean() / t_.mean() * 1e4) if t_.mean() > 0 else np.nan,
                          "frac_days_invested": float((np.abs(pd.Series(res["W"][s][2], index=cal)[lv].loc[a0:a1]) > 0).mean())}
                if s == "TH":
                    rr[pn]["trades"] = trade_stats(res["W"]["TH"][2], pr["g"], cal, mode, (a0, a1))
            st[f"{s}_{mode}"] = rr
        pair_out[k]["strategies"] = st
    out["pairs"] = pair_out
    log("per-pair strategy stats done")

    # ---------------- design-selected universe (pre-registered rule: design dressed t at h=5, skip1 < -2)
    # SELECTED uses the corrected (through-origin) estimator; SELECTED_DM the originally coded with-intercept slope,
    # which carries a small Stambaugh bias over 10 years (both reported; the rule itself is unchanged).
    sel = [k for k in real if pair_out[k]["dressed"].get("s1_h5_design", {}).get("t", 0) < -2]
    sel_dm = [k for k in real if pair_out[k]["dressed"].get("s1_h5_design", {}).get("t_dm", 0) < -2]
    out["design_selected_pairs_dm"] = sel_dm
    log("design-selected pairs (with-intercept estimator):", sel_dm)
    out["design_selected_pairs"] = sel
    log("design-selected pairs:", sel)

    # ---------------- portfolios
    universes = {"ALL20": real, "SELECTED": sel, "SELECTED_DM": sel_dm, "PLACEBO19": plac}
    for g_ in sorted(set(groups.values())):
        universes[f"grp_{g_}"] = [k for k in real if groups[k] == g_]
    port = {}
    port_series = {}
    for un, keys in universes.items():
        if not keys:
            continue
        port[un] = {}
        strats = STRATS if un in ("ALL20", "SELECTED", "SELECTED_DM") else ("TH", "LIN")
        for s in strats:
            for mode in MODES:
                df = portfolio(results, keys, cal, s, mode)
                if df is None:
                    continue
                full_stats = un in ("ALL20", "SELECTED", "SELECTED_DM", "PLACEBO19")
                if not un.startswith("grp_"):
                    count(f"{un}:{s}:{mode}")
                port[un][f"{s}_{mode}"] = eval_portfolio(df, full_stats=full_stats)
                port_series[(un, s, mode)] = df
        log("portfolio", un, "done")
    out["portfolio"] = port

    # ---------------- subperiod blocks for the primary books
    blocks = {}
    for un in ("ALL20", "PLACEBO19", "SELECTED", "SELECTED_DM"):
        for s in ("TH", "LIN", "RATIO", "REV5"):
            for mode in ("open", "skip1"):
                df = port_series.get((un, s, mode))
                if df is None:
                    continue
                blocks[f"{un}_{s}_{mode}"] = eval_portfolio(df, periods=[f"{a[:4]}-{b[:4]}" for a, b in BLOCKS],
                                                            full_stats=False)
    out["portfolio_blocks"] = blocks

    # ---------------- pooled dressed slopes: by period, by year (drift), real vs placebo
    pooled = {}
    for un, keys in (("ALL20", real), ("PLACEBO19", plac), ("SELECTED", sel), ("SELECTED_DM", sel_dm)):
        if not keys:
            continue
        pooled[un] = {}
        for pn in ["design", "validation", "recent"] + [f"{a[:4]}-{b[:4]}" for a, b in BLOCKS]:
            for (s, h) in ((0, 1), (1, 1), (1, 5), (1, 21)):
                r = pooled_dressed(results, keys, cal, s=s, h=h, period=PERIODS[pn])
                if r:
                    pooled[un][f"s{s}_h{h}_{pn}"] = r
    yearly = {}
    for un, keys in (("ALL20", real), ("PLACEBO19", plac)):
        yearly[un] = {}
        for y in range(2003, 2027):
            r = pooled_dressed(results, keys, cal, s=1, h=5, period=(f"{y}-01-01", f"{y}-12-31"))
            if r:
                yearly[un][y] = r
    pooled["yearly_s1_h5"] = yearly
    # trend of the yearly dressed slope (negative = restoring force); OLS on year with NW t
    ys = pd.Series({y: v["beta"] for y, v in yearly["ALL20"].items()})
    m = ols_hac(ys.values, sm.add_constant(ys.index.values.astype(float)), lags=2)
    pooled["trend_beta5_per_decade"] = {"slope_per_decade": float(m.params[1] * 10), "t": float(m.tvalues[1]),
                                        "mean_beta5_2003_2012": float(ys.loc[2003:2012].mean()),
                                        "mean_beta5_2013_2026": float(ys.loc[2013:2026].mean())}
    # bare HL by year (median across real pairs) and its trend
    hly = pd.DataFrame(hl_year)
    bare_med = hly[real].median(axis=1)
    pooled["bare_hl_median_by_year"] = {int(k): float(v) for k, v in bare_med.items() if np.isfinite(v)}
    pooled["placebo_bare_hl_median_by_year"] = {int(k): float(v) for k, v in hly[plac].median(axis=1).items()
                                                if np.isfinite(v)}
    # trend of the BARE half-life (median across pairs per year), real vs placebo, and the excess bare mass over the
    # placebo / finite-size level (m = ln 2 / HL per day)
    plac_med = hly[plac].median(axis=1)

    def _trend(x):
        x = x.dropna()
        x = x[x.index >= 2003]
        mm = ols_hac(x.values, sm.add_constant(x.index.values.astype(float)), lags=2)
        return {"slope_per_decade": float(mm.params[1] * 10), "t": float(mm.tvalues[1])}
    pooled["bare_hl_trend_real"] = _trend(bare_med)
    pooled["bare_hl_trend_placebo"] = _trend(plac_med)
    pooled["bare_hl_trend_real_minus_placebo"] = _trend(bare_med - plac_med)
    ex = np.log(2) / bare_med - np.log(2) / plac_med
    pooled["excess_bare_mass_per_day"] = {"2003-2012": float(ex.loc[2003:2012].mean()), "2013-2026": float(ex.loc[2013:2026].mean()),
                                          "real_2003-2012": float((np.log(2) / bare_med).loc[2003:2012].mean()),
                                          "real_2013-2026": float((np.log(2) / bare_med).loc[2013:2026].mean()),
                                          "placebo_all": float((np.log(2) / plac_med).loc[2003:2026].mean()),
                                          "gaussian_null": float(np.log(2) / out["null_mass"]["gaussian_rw"]["median_hl"])}
    out["pooled_dressed"] = pooled
    log("pooled dressed done")

    # ---------------- two-pole summary (heavy transient mode vs massless mode), design -> validation
    rho_d = {k: pair_out[k]["two_pole"].get("design", {}).get("rho1") for k in real}
    rho_v = {k: pair_out[k]["two_pole"].get("validation", {}).get("rho1") for k in real}
    both = [k for k in real if rho_d[k] is not None and rho_v[k] is not None]
    out["two_pole_summary"] = {
        "mean_rho1_design": float(np.mean([rho_d[k] for k in both])),
        "mean_rho1_validation": float(np.mean([rho_v[k] for k in both])),
        "n_pairs_rho1_toward_zero": int(sum(abs(rho_v[k]) < abs(rho_d[k]) for k in both)), "n_pairs": len(both),
        "mean_VR21_validation": float(np.nanmean([pair_out[k]["two_pole"].get("validation", {}).get("VR21", np.nan) for k in real])),
        "mean_VR63_validation": float(np.nanmean([pair_out[k]["two_pole"].get("validation", {}).get("VR63", np.nan) for k in real])),
        "mean_VR63_validation_placebo": float(np.nanmean([pair_out[k]["two_pole"].get("validation", {}).get("VR63", np.nan) for k in plac]))}

    # ---------------- robustness: half / double window (not part of the pre-registered tests)
    rob = {}
    for win in ROBUST_W:
        res_w = {pname(p): run_pair(p, cal, LP, r_cc, r_on, r_id, rf, win=win) for p in PAIRS}
        rw = {"gaussian_null_median_hl": gaussian_null(win=win, nwin=2000)["median_hl"]}
        hls = []
        for k in real:
            ph = res_w[k]["ou"]["phi"]
            hv = pd.Series(half_life(ph), index=cal)[np.isfinite(ph)].loc[VALID[0]:VALID[1]]
            if len(hv):
                hls.append(float(np.median(hv)))
        rw["bare_hl_median_validation"] = float(np.median(hls))
        for st_ in ("TH", "LIN"):
            for mode in ("open", "skip1"):
                df = portfolio(res_w, real, cal, st_, mode)
                count(f"robustW{win}:ALL20:{st_}:{mode}")
                rw[f"{st_}_{mode}"] = eval_portfolio(df, periods=("design", "validation", "recent"), full_stats=False)
        for pn in ("design", "validation"):
            rw[f"pooled_s1_h5_{pn}"] = pooled_dressed(res_w, real, cal, s=1, h=5, period=PERIODS[pn])
            rw[f"pooled_s0_h1_{pn}"] = pooled_dressed(res_w, real, cal, s=0, h=1, period=PERIODS[pn])
        rob[f"W{win}"] = rw
        del res_w
        log("robustness window", win, "done")
    # finite-size scaling of the BARE mass: a genuine mass gives a window-independent half-life; a massless field in a
    # box of length W gives HL proportional to W (gap ~ c / W)
    hls = []
    for k in real:
        ph = results[k]["ou"]["phi"]
        hv = pd.Series(half_life(ph), index=cal)[np.isfinite(ph)].loc[VALID[0]:VALID[1]]
        if len(hv):
            hls.append(float(np.median(hv)))
    Ws = [126, 252, 504]
    bare = [rob["W126"]["bare_hl_median_validation"], float(np.median(hls)), rob["W504"]["bare_hl_median_validation"]]
    null = [rob["W126"]["gaussian_null_median_hl"], out["null_mass"]["gaussian_rw"]["median_hl"], rob["W504"]["gaussian_null_median_hl"]]
    rob["finite_size_scaling"] = {"W": Ws, "bare_hl_validation_median": bare, "gaussian_null_hl": null,
                                  "loglog_slope_bare": float(np.polyfit(np.log(Ws), np.log(bare), 1)[0]),
                                  "loglog_slope_null": float(np.polyfit(np.log(Ws), np.log(null), 1)[0]),
                                  "bare_over_null": [float(x / y) for x, y in zip(bare, null)]}
    out["robust_window"] = rob

    # ---------------- POST-HOC (added after seeing that GDX/GLD was the only pair with validation t(beta_5) ~ -2):
    # does a 'miners vs metal' restoring force generalise across windows and sister pairs?  Counted as variants.
    posthoc = {}
    for (pa, pb), win in [(("GDX", "GLD"), 126), (("GDX", "GLD"), 504), (("GDXJ", "GLD"), 252), (("SLV", "GDX"), 252),
                          (("GDXJ", "SLV"), 252)]:
        res = run_pair((pa, pb, "posthoc"), cal, LP, r_cc, r_on, r_id, rf, win=win)
        lv = pd.Series(res["live_day"], index=cal)
        rr = {}
        for st_ in ("TH", "LIN"):
            for mode in ("open", "skip1"):
                count(f"posthoc:{pa}/{pb}:W{win}:{st_}:{mode}")
                pr = res["pnl"][(st_, mode)]
                gg = pd.Series(pr["g"], index=cal)[lv]
                nn = pd.Series(pr["g"] - pr["cost"] - pr["short"] * BORROW_BASE / 252, index=cal)[lv]
                for pn in ("design", "validation", "recent"):
                    a0, a1 = PERIODS[pn]
                    if len(gg.loc[a0:a1]) > 120:
                        lg, ln_ = lite(gg.loc[a0:a1]), lite(nn.loc[a0:a1])
                        rr[f"{st_}_{mode}_{pn}"] = {"gross_sharpe": lg["sharpe"], "gross_t": lg["t_nw"], "net_sharpe": ln_["sharpe"]}
        dd = dressed(res, cal, skips=(1,), hs=(5,), periods={"design": DESIGN, "validation": VALID})
        rr["dressed_s1_h5"] = {k: {"beta": v["beta"], "t": v["t"]} for k, v in dd.items()}
        posthoc[f"{pa}/{pb}_W{win}"] = rr
    out["posthoc_miners_vs_metal"] = posthoc
    log("post-hoc miners-vs-metal checks done")

    # ---------------- incremental alpha over baselines, first-days share, 1-day lag sensitivity
    inc = {}
    for un in ("ALL20", "SELECTED", "SELECTED_DM"):
        for s in ("TH", "LIN"):
            for mode in ("open", "skip1"):
                y = port_series.get((un, s, mode))
                if y is None:
                    continue
                base = {nm: port_series[(un, nm, mode)]["gross"] for nm in ("RATIO", "REV5")
                        if (un, nm, mode) in port_series}
                inc[f"{un}_{s}_{mode}"] = {"validation": incremental_alpha(y["gross"], base, VALID),
                                           "design": incremental_alpha(y["gross"], base, DESIGN)}
    out["incremental_alpha"] = inc
    fds = {}
    for (un, s, mode), df in port_series.items():
        if un in ("ALL20", "PLACEBO19") and s in ("TH", "LIN"):
            fds[f"{un}_{s}_{mode}"] = {"validation": first_days_share(df["gross"].loc[VALID[0]:VALID[1]]),
                                       "design": first_days_share(df["gross"].loc[DESIGN[0]:DESIGN[1]])}
    out["first3days_share_of_gross_pnl"] = fds

    # ---------------- young pairs: exploratory with bootstrap CIs
    young = {}
    for p in YOUNG + DIAG:
        k = pname(p)
        res = results[k]
        yk = {"first_decision": pair_out[k]["first_decision"], "bare": pair_out[k]["bare"].get("full"),
              "dressed_full": {h: pair_out[k]["dressed"].get(f"s1_h{h}_full") for h in H_LIST},
              "dressed_s0_h1_full": pair_out[k]["dressed"].get("s0_h1_full")}
        for s in ("TH", "LIN"):
            for mode in MODES:
                pr = res["pnl"].get((s, mode))
                if pr is None:
                    continue
                lv = res["live_day"]
                g = pd.Series(pr["g"], index=cal)[lv]
                net = (pd.Series(pr["g"] - pr["cost"] - pr["short"] * BORROW_BASE / 252, index=cal))[lv]
                to = pd.Series(pr["to"], index=cal)[lv]
                if len(g) < 120:
                    continue
                lg, ln = lite(g), lite(net)
                yk[f"{s}_{mode}"] = {"start": str(g.index.min().date()), "n": int(len(g)),
                                     "gross_sharpe": lg["sharpe"], "gross_t": lg["t_nw"], "net_sharpe": ln["sharpe"],
                                     "net_t": ln["t_nw"], "gross_sharpe_ci95": stationary_bootstrap_sharpe(g.values, reps=500),
                                     "breakeven_bps": float(g.mean() / to.mean() * 1e4) if to.mean() > 0 else np.nan,
                                     "breakeven_borrow_pct": float((g.mean() - pd.Series(pr["cost"], index=cal)[lv].mean())
                                                                   / max(pd.Series(pr["short"], index=cal)[lv].mean(), 1e-12) * 252 * 100)}
                if s == "TH":
                    yk[f"{s}_{mode}"]["trades"] = trade_stats(res["W"]["TH"][2], pr["g"], cal, mode, FULL)
                count(f"young:{k}:{s}:{mode}")
        young[k] = yk
    out["young_exploratory"] = young
    log("young pairs done")

    # ---------------- summary table + figures
    summarize_and_plot(out, results, port_series, cal, real, plac, hly, groups)
    n_pair_tests = 2 * 2 * len(PAIRS)  # TH, LIN x open, skip1 per long-history pair ('which pairs' question)
    out["n_variants_portfolio_level"] = len(VARIANTS)
    out["n_pair_level_strategy_tests"] = n_pair_tests
    out["n_variants_tried"] = len(VARIANTS) + n_pair_tests
    out["variants"] = VARIANTS
    out["runtime_sec"] = round(time.time() - T0, 1)
    core.save_json(out, EXP)
    log("saved", core.RESULTS / f"{EXP}.json")


def summarize_and_plot(out, results, port_series, cal, real, plac, hly, groups):
    P = out["portfolio"]
    print("\n=== PORTFOLIOS (gross / net base) ===")
    for un in ("ALL20", "SELECTED", "SELECTED_DM", "PLACEBO19"):
        for key, v in P.get(un, {}).items():
            for pn in ("design", "validation", "recent"):
                r = v.get(pn)
                if not r:
                    continue
                print(f"{un:9s} {key:12s} {pn:10s} SRg={r['gross_sharpe']:5.2f} t={r['gross_t']:5.2f} "
                      f"SRn={r['net_sharpe']:5.2f} tn={r['net_t']:5.2f} a={100 * (r.get('alpha_ann') or np.nan):5.2f}% "
                      f"ta={r.get('alpha_t') or np.nan:5.2f} TO={r['turnover_per_day']:.3f} BE={r['breakeven_bps']:6.1f}bp "
                      f"DD={100 * r['net_max_dd']:6.1f}% live={r['mean_live_pairs']:.1f}")
    print("\n=== PER PAIR: bare HL (design/valid), dressed beta5 t (design/valid), TH skip1 SR gross (design/valid) ===")
    for k in real + list(out["young_exploratory"]):
        d = out["pairs"][k]
        bh = d["bare"]
        dr = d["dressed"]
        th = d["strategies"].get("TH_skip1", {})
        print(f"{k:12s} HL {bh.get('design', {}).get('median_hl', np.nan):6.1f} {bh.get('validation', {}).get('median_hl', np.nan):6.1f} | "
              f"b5 {dr.get('s1_h5_design', {}).get('beta', np.nan):6.3f} ({dr.get('s1_h5_design', {}).get('t', np.nan):5.2f}) "
              f"{dr.get('s1_h5_validation', {}).get('beta', np.nan):6.3f} ({dr.get('s1_h5_validation', {}).get('t', np.nan):5.2f}) "
              f"cal5 {dr.get('s1_h5_validation', {}).get('calib', np.nan):5.2f} | TH SR {th.get('design', {}).get('gross_sharpe', np.nan):5.2f} "
              f"{th.get('validation', {}).get('gross_sharpe', np.nan):5.2f} BE {th.get('validation', {}).get('breakeven_bps', np.nan):6.1f}")
        tp = d.get("two_pole", {})
        print(f"{'':12s} two-pole rho1 {tp.get('design', {}).get('rho1', np.nan):6.3f} {tp.get('validation', {}).get('rho1', np.nan):6.3f} "
              f"eta2/sd2 {tp.get('validation', {}).get('eta2_over_sd2', np.nan):.4f} VR21 {tp.get('design', {}).get('VR21', np.nan):5.2f} "
              f"{tp.get('validation', {}).get('VR21', np.nan):5.2f} VR63 {tp.get('validation', {}).get('VR63', np.nan):5.2f} | "
              f"b5_dm {dr.get('s1_h5_design', {}).get('beta_dm', np.nan):6.3f} ({dr.get('s1_h5_design', {}).get('t_dm', np.nan):5.2f}) "
              f"{dr.get('s1_h5_validation', {}).get('beta_dm', np.nan):6.3f} ({dr.get('s1_h5_validation', {}).get('t_dm', np.nan):5.2f}) "
              f"s0h1 {dr.get('s0_h1_validation', {}).get('beta', np.nan):6.3f} ({dr.get('s0_h1_validation', {}).get('t', np.nan):5.2f})")

    # ---- figure 1: mass drift
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.2))
    cmap = plt.get_cmap("tab20")
    for i, k in enumerate(real):
        if k in hly:
            ax[0].plot(hly.index, hly[k], color=cmap(i % 20), lw=1, alpha=0.8, label=k)
    ax[0].plot(hly.index, hly[real].median(axis=1), color="k", lw=2.5, label="median (real)")
    ax[0].plot(hly.index, hly[plac].median(axis=1), color="r", lw=2.0, ls="--", label="median (placebo pairs)")
    gn = out["null_mass"]["gaussian_rw"]
    ax[0].axhspan(gn["p10_hl"], gn["p90_hl"], color="grey", alpha=0.15, label="random-walk null 10-90%")
    ax[0].axhline(gn["median_hl"], color="grey", ls=":")
    ax[0].set_yscale("log")
    ax[0].set_ylim(2, 300)
    ax[0].set_title("BARE mass: in-window OU half-life (median per year)")
    ax[0].set_ylabel("half-life (trading days)")
    ax[0].legend(fontsize=6, ncol=2)
    yr = out["pooled_dressed"]["yearly_s1_h5"]
    for un, c in (("ALL20", "k"), ("PLACEBO19", "r")):
        yy = pd.Series({y: v["beta"] for y, v in yr[un].items()})
        tt = pd.Series({y: v["beta_t"] for y, v in yr[un].items()})
        se = (yy / tt).abs()
        ax[1].errorbar(yy.index + (0.15 if un == "PLACEBO19" else 0), yy.values, yerr=1.96 * se.values, fmt="o-",
                       color=c, ms=4, capsize=2, label=f"{un} dressed beta_5")
    bare5 = [np.nanmean([out["pairs"][k]["dressed"].get(f"s1_h5_{pn}", {}).get("bare_beta", np.nan) for k in real])
             for pn in ("design", "validation")]
    ax[1].hlines(bare5[0], 2003, 2012.5, color="b", ls="--", label="bare OU prediction (mean, design)")
    ax[1].hlines(bare5[1], 2013, 2026.5, color="b", ls="--")
    ax[1].axhline(0, color="grey", lw=0.8)
    ax[1].set_title("DRESSED mass: realised 5-day reversion of frozen spread / sd\n(slope on z_t through the origin, skip 1; pooled)")
    ax[1].legend(fontsize=7)
    # scatter: dressed beta5 t design vs validation
    xd = [out["pairs"][k]["dressed"].get("s1_h5_design", {}).get("t", np.nan) for k in real]
    xv = [out["pairs"][k]["dressed"].get("s1_h5_validation", {}).get("t", np.nan) for k in real]
    ax[2].scatter(xd, xv, c="k")
    for k, a_, b_ in zip(real, xd, xv):
        ax[2].annotate(k, (a_, b_), fontsize=7)
    xpd = [out["pairs"][k]["dressed"].get("s1_h5_design", {}).get("t", np.nan) for k in plac]
    xpv = [out["pairs"][k]["dressed"].get("s1_h5_validation", {}).get("t", np.nan) for k in plac]
    ax[2].scatter(xpd, xpv, c="r", marker="x", label="placebo pairs")
    for v in (-2, 2):
        ax[2].axhline(v, color="grey", ls=":")
        ax[2].axvline(v, color="grey", ls=":")
    ax[2].set_xlabel("t(beta_5) design 2003-2012")
    ax[2].set_ylabel("t(beta_5) validation 2013-2026")
    ax[2].set_title("Which pairs keep a restoring force? (negative = mean reversion)")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_N10_mass_drift.png", dpi=120)
    plt.close(fig)

    # ---- figure 2: cumulative net P&L
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    for j, s in enumerate(("TH", "LIN")):
        for (un, mode, c, ls) in (("ALL20", "skip1", "k", "-"), ("ALL20", "open", "b", "-"), ("ALL20", "skip0", "grey", ":"),
                                  ("PLACEBO19", "skip1", "r", "--"), ("SELECTED", "skip1", "g", "-")):
            df = port_series.get((un, s, mode))
            if df is None:
                continue
            x = df["net"].loc["2003-01-01":].fillna(0)
            ax[j].plot(x.index, x.cumsum(), color=c, ls=ls, lw=1.2, label=f"{un} {mode} net")
        ax[j].axvline(pd.Timestamp("2013-01-01"), color="grey", lw=0.8)
        ax[j].axhline(0, color="grey", lw=0.5)
        ax[j].set_title(f"{s}: cumulative net excess return (committed capital, base costs)")
        ax[j].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_N10_cum.png", dpi=120)
    plt.close(fig)

    # ---- figure 3: young pairs (MSTR/BTC16 spread and P&L)
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
    for k, c in (("MSTR/BTC16", "C1"), ("COIN/BTC16", "C2"), ("MSTR/IBIT", "C3"), ("COIN/IBIT", "C4")):
        res = results.get(k)
        if res is None:
            continue
        z = pd.Series(res["ou"]["z"], index=cal).dropna()
        ax[0].plot(z.index, z, color=c, lw=0.7, label=k)
        pr = res["pnl"].get(("TH", "skip1"))
        g = pd.Series(pr["g"] - pr["cost"] - pr["short"] * BORROW_BASE / 252, index=cal)[res["live_day"]]
        ax[1].plot(g.index, g.cumsum(), color=c, label=f"{k} TH skip1 net")
    ax[0].axhline(2, color="grey", ls=":")
    ax[0].axhline(-2, color="grey", ls=":")
    ax[0].set_title("young pairs: spread z-score (252d window)")
    ax[0].legend(fontsize=7)
    ax[1].set_title("young pairs (EXPLORATORY): cumulative net P&L")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(private_figure("fig_N10_young.png"), dpi=120)  # withdrawn from results/ (data-terms audit)
    plt.close(fig)

    # ---- figure 4: two-pole diagnostic (heavy transient mode vs massless mode)
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    rd = [out["pairs"][k]["two_pole"].get("design", {}).get("rho1", np.nan) for k in real]
    rv = [out["pairs"][k]["two_pole"].get("validation", {}).get("rho1", np.nan) for k in real]
    ax[0].scatter(rd, rv, c="k")
    for k, a_, b_ in zip(real, rd, rv):
        ax[0].annotate(k, (a_, b_), fontsize=7)
    ax[0].plot([-0.35, 0.1], [-0.35, 0.1], color="grey", ls=":")
    ax[0].set_xlabel("lag-1 autocorr of daily spread change, design")
    ax[0].set_ylabel("validation")
    ax[0].set_title("heavy (transient) mode amplitude: rho1 < 0 = closing / premium noise")
    hs_ = [1, 5, 21, 63]
    for i, k in enumerate(real):
        tp = out["pairs"][k]["two_pole"].get("validation", {})
        ax[1].plot(hs_, [1.0] + [tp.get(f"VR{h}", np.nan) for h in hs_[1:]], color=cmap(i % 20), lw=1, label=k)
    for k in plac:
        tp = out["pairs"][k]["two_pole"].get("validation", {})
        ax[1].plot(hs_, [1.0] + [tp.get(f"VR{h}", np.nan) for h in hs_[1:]], color="r", lw=0.5, alpha=0.5)
    ax[1].axhline(1, color="grey", ls=":")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("horizon h (days)")
    ax[1].set_ylabel("variance ratio VR(h), frozen spread, 2013-2026")
    ax[1].set_title("VR < 1 = reversion; VR > 1 = relative momentum (red = placebo pairs)")
    ax[1].legend(fontsize=5, ncol=2)
    pdd = out["pooled_dressed"]["ALL20"]
    blk = [f"{a[:4]}-{b[:4]}" for a, b in BLOCKS]
    for (s_, h_, c_, lab) in ((0, 1, "C3", "skip0 h1 (first night)"), (1, 1, "C0", "skip1 h1"), (1, 5, "C2", "skip1 h5"),
                              (1, 21, "C1", "skip1 h21")):
        yv = [pdd.get(f"s{s_}_h{h_}_{b}", {}).get("calib", np.nan) for b in blk]
        ev = [abs(pdd.get(f"s{s_}_h{h_}_{b}", {}).get("calib", np.nan) / pdd.get(f"s{s_}_h{h_}_{b}", {}).get("calib_t", np.nan)) for b in blk]
        ax[2].errorbar(np.arange(len(blk)) + 0.08 * h_ ** 0.5 * (1 if s_ else -1), yv, yerr=1.96 * np.array(ev), fmt="o-", color=c_,
                       capsize=2, label=lab)
    ax[2].set_xticks(range(len(blk)))
    ax[2].set_xticklabels(blk)
    ax[2].axhline(0, color="grey", lw=0.8)
    ax[2].axhline(1, color="grey", ls=":", lw=0.8)
    ax[2].set_ylabel("calibration slope: realised / bare-OU-predicted reversion")
    ax[2].set_title("DRESSED / BARE mass ratio (1 = OU model fully realised)")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_N10_two_pole.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="N10 OU restoring-force pairs (see the module docstring)")
    ap.add_argument("--btc-source", choices=sorted(LICENSED_BTC_SERIES), default=None,
                    help="licensed BTC series for BTC16; required (the round-3 Coinbase candles are withdrawn)")
    main(ap.parse_args().btc_source)
