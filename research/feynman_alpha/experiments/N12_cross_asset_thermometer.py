#!/usr/bin/env python3
"""N12 -- Cross-asset entropy-production (EP) thermometer.

Question
--------
Rounds 1-2 found that daily irreversibility (broken detailed balance) among US industries / size portfolios is
statistically zero after 2000.  Is the same true ACROSS asset classes (different investor bases, different
trading venues)?  Panel (all US-listed, all close 16:00 New York):
    SPY QQQ IWM EFA EEM FXI EWJ TLT IEF SHY HYG LQD EMB GLD SLV USO UNG DBC UUP FXE FXY VNQ
plus BTC sampled at 16:00 New York from Bitstamp hourly candles (2014-09 .. 2026-12; correlation with IBIT daily
returns 0.998 over 2024-2026, versus 0.83 for Yahoo's UTC-day BTC bars, which close 3-4 h after the US close and
create a spurious 'BTC leads' current -- shown as an artifact demonstration).

Physics dictionary
------------------
Whitened lag-1 matrix K = C0^-1/2 C1 C0^-1/2 (K[i,j] = E z_i(t+1) z_j(t)); probability current A = (K - K')/2;
entropy production per step EP ~ 2 ||A||_F^2; beta-neutral lead-lag Sharpe bound SR*_anti = ||A||_F = sqrt(EP/2).
Cross-fitted ||A||^2 (first/second half, diagrams.gaussian_entropy_production) is unbiased under reversibility.
Finite-sample null: balanced random block TIME-REVERSAL surrogates, implemented as balanced sign flips of the
per-block antisymmetric contributions (a reversed block maps sum z_t z_{t-1}' to its transpose), L = 21 days
(4 weeks for weekly data), plus the Gaussian analytic sd sqrt(N(N-1)/(2 n1 n2)).

Pre-registered choices (fixed a priori, not tuned)
---------------------------------------------------
* vol scaling: per-asset EWMA variance (RiskMetrics lambda = 0.94), forecast for day t made with returns through
  t-1; 20-day burn-in.  Weekly: weekly excess return / (sqrt(#days) x daily EWMA sd known at the start of the week).
  Raw (unscaled) returns reported as a robustness check.
* windows: 504 trading days (2 years) / 104 weeks, month-end steps; non-overlapping calendar 2-year blocks for
  inference; period tests on design 2004-2007, validation 2008-2026 (2008-2014, 2015-2026).
* strategy: w_t = c C0^-1/2 A_hat C0^-1/2 (y_t - mu) on vol-scaled returns, raw-money position w/s_{t+1};
  A_hat, C0, mu from the trailing 504 days (variant 1260), refit every 21 days, no ridge, no tuning;
  executions: close t (theoretical, skip 0), next open (open t+1 -> open t+2), next close (skip 1).
  Costs one-way: SPY/QQQ/IWM 0.75bp; EFA EEM TLT IEF LQD HYG GLD 1.5bp; FXI EWJ SHY EMB SLV USO VNQ 2.5bp;
  UNG DBC UUP FXE FXY 4bp; BTC 7.5bp (spot) until IBIT (2024-01-11), then 1.5bp; borrow 0.5%/yr on shorts;
  plus uniform 1/2/3bp.

Run:  cd research/feynman_alpha && nice -n 10 timeout 1800 python3 experiments/N12_cross_asset_thermometer.py

Data terms (DATA_LICENSES.md): Bitstamp candles are fetched with the generic User-Agent 'research-script/1.0',
one request at a time. The extra hourly Yahoo closes (data/cache_N12/hourly_close_extra.parquet) are a frozen local
cache; downloading them again is disabled (Yahoo Terms of Service 2(d) forbid automated collection).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import warnings  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import urllib.request  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy.linalg import schur  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402
import diagrams  # noqa: E402
from data_terms import DEFAULT_UA, DataTermsBlocked, urlopen_checked, yahoo_blocked  # noqa: E402

NAME = "N12_cross_asset_thermometer"
warnings.filterwarnings("ignore", message=".*keyword-only.*")
warnings.filterwarnings("ignore", message=".*Sorting by default.*")
CACHE = ROOT / "data" / "cache_N12"
CACHE.mkdir(exist_ok=True)
FIG = core.RESULTS
SEED = 20261242
RNG = np.random.default_rng(SEED)
T0 = time.time()
NV = {"ep_descriptive": 0, "ep_period_tests": 0, "strategies": 0, "baselines": 0, "pair_tests": 0,
      "htv_tests": 0, "placebos": 0, "artifact_demos": 0}

P22 = ["SPY", "QQQ", "IWM", "EFA", "EEM", "FXI", "EWJ", "TLT", "IEF", "SHY", "HYG", "LQD", "EMB", "GLD", "SLV",
       "USO", "UNG", "DBC", "UUP", "FXE", "FXY", "VNQ"]
CLASS = {"SPY": "EQ_US", "QQQ": "EQ_US", "IWM": "EQ_US", "EFA": "EQ_INTL", "EEM": "EQ_INTL", "FXI": "EQ_INTL",
         "EWJ": "EQ_INTL", "TLT": "RATES", "IEF": "RATES", "SHY": "RATES", "HYG": "CREDIT", "LQD": "CREDIT",
         "EMB": "CREDIT", "GLD": "COMMOD", "SLV": "COMMOD", "USO": "COMMOD", "UNG": "COMMOD", "DBC": "COMMOD",
         "UUP": "FX", "FXE": "FX", "FXY": "FX", "VNQ": "REIT", "BTC": "CRYPTO"}
COST_BP = {**{t: 0.75 for t in ["SPY", "QQQ", "IWM"]},
           **{t: 1.5 for t in ["EFA", "EEM", "TLT", "IEF", "LQD", "HYG", "GLD"]},
           **{t: 2.5 for t in ["FXI", "EWJ", "SHY", "EMB", "SLV", "USO", "VNQ"]},
           **{t: 4.0 for t in ["UNG", "DBC", "UUP", "FXE", "FXY"]}, "BTC": 7.5}
IBIT_START = pd.Timestamp("2024-01-11")
BORROW = 0.005
LAM = 0.94
BURN = 20
W_D, W_D_LONG, REFIT = 504, 1260, 21
W_W, W_W_LONG, REFIT_W = 104, 260, 4
L_D, L_W = 21, 4
B_ROLL, B_BLOCK = 1000, 2000
PERIODS = {"design_2004_2007": ("2004-01-01", "2007-12-31"), "valid_2008_2026": ("2008-01-01", "2026-12-31"),
           "2008_2014": ("2008-01-01", "2014-12-31"), "2015_2026": ("2015-01-01", "2026-12-31")}
BLOCKS = [(f"{y}-01-01", f"{y + 1}-12-31") for y in range(2004, 2024, 2)] + [("2024-01-01", "2026-12-31")]
SPERIODS = {"full_2004_2026": ("2004-01-01", "2026-12-31"), **PERIODS, "post_pub_2014_2026": ("2014-01-01", "2026-12-31")}


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def r4(x, k=4):
    if x is None:
        return None
    try:
        if not np.isfinite(x):
            return None
    except TypeError:
        return x
    return round(float(x), k)


# ============================================================================ data
def fetch_btc_bitstamp(start="2014-09-01", end="2026-12-31") -> pd.DataFrame:
    """Hourly BTC/USD candles from Bitstamp's public API (bar start time, UTC). Cached. Sequential requests with the
    generic User-Agent research-script/1.0; each URL and every redirect hop pass the data-terms check
    (urlopen_checked)."""
    p = CACHE / "btc_bitstamp_1h.parquet"
    if p.exists():
        return pd.read_parquet(p)
    t0 = int(pd.Timestamp(start, tz="UTC").timestamp())
    t1 = int(pd.Timestamp(end, tz="UTC").timestamp())
    rows, t = [], t0
    while t < t1:
        url = f"https://www.bitstamp.net/api/v2/ohlc/btcusd/?step=3600&limit=1000&start={t}"
        for att in range(6):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_UA})
                with urlopen_checked(req, timeout=30) as f:   # the URL and every redirect hop are checked
                    d = json.loads(f.read().decode())
                break
            except DataTermsBlocked:
                raise                  # a do-not-fetch or unsafe URL, or a redirect to one: stop, no retry
            except Exception as e:  # noqa: BLE001
                log("bitstamp retry", att, e)
                time.sleep(3 * (att + 1))
        else:
            raise RuntimeError("bitstamp download failed")
        o = d["data"]["ohlc"]
        if not o:
            break
        rows += o
        last = int(o[-1]["timestamp"])
        if last <= t:
            break
        t = last + 3600
        time.sleep(0.25)
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"].astype(int), unit="s", utc=True)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df = df.drop_duplicates("timestamp").set_index("timestamp").sort_index()
    df.to_parquet(p)
    return df


def btc_at(days: pd.DatetimeIndex, hour_end: int) -> pd.Series:
    """BTC price at `hour_end`:00 New York on each date = close of the hourly bar starting at hour_end-1."""
    b = fetch_btc_bitstamp()["close"].copy()
    b.index = b.index.tz_convert("America/New_York")
    s = b[b.index.hour == hour_end - 1]
    s.index = s.index.tz_localize(None).normalize()
    s = s[~s.index.duplicated()]
    return s.reindex(days)


def load_data() -> dict:
    R = core.load("y3_daily_ret")
    ON = core.load("y3_daily_ret_on")
    ID = core.load("y3_daily_ret_id")
    days = R["SPY"].dropna().index
    days = days[(days >= "2003-01-01")]
    R, ON, ID = R.reindex(days)[P22], ON.reindex(days)[P22], ID.reindex(days)[P22]
    rf = core.factors("d")["RF"].reindex(days).ffill()           # French RF ends 2026-10-30 -> carry forward
    # BTC at 16:00 New York (close-to-close synchronous with the ETFs) and at 10:00 (next-open proxy)
    p16 = btc_at(days, 16)
    p10 = btc_at(days, 10)
    R["BTC"] = p16 / p16.shift(1) - 1
    # open-to-open total return from open t to open t+1: (1+id_t)(1+on_{t+1})-1 ; BTC: 10:00 NY t -> 10:00 t+1
    OO = (1 + ID) * (1 + ON.shift(-1)) - 1
    OO["BTC"] = p10.shift(-1) / p10 - 1
    ON["BTC"] = p10 / p16.shift(1) - 1                         # 16:00 t-1 -> 10:00 t
    ID["BTC"] = p16 / p10 - 1                                  # 10:00 t -> 16:00 t
    # Yahoo's UTC-day BTC (artifact demonstration): adj close of date d = price at 00:00 UTC d+1
    yb = core.load("y3_daily_adjclose")["BTC-USD"]
    R_btc_utc = (yb.reindex(days) / yb.reindex(days).shift(1) - 1).rename("BTC")
    Re = R.sub(rf, axis=0)
    OOe = OO.sub(rf, axis=0)
    log("panel", Re.shape, "first dates:", {c: str(Re[c].first_valid_index().date()) for c in Re.columns})
    return {"Re": Re, "OOe": OOe, "rf": rf, "R_btc_utc": R_btc_utc.sub(rf, axis=0), "days": days, "ON": ON, "ID": ID}


def ewma_var(Re: pd.DataFrame, lam=LAM, burn=BURN) -> pd.DataFrame:
    """s2[t] = EWMA variance forecast for day t from returns through t-1 (per asset); NaN during burn-in."""
    s2 = (Re ** 2).ewm(alpha=1 - lam, adjust=False, min_periods=20, ignore_na=True).mean().shift(1)
    cnt = Re.notna().cumsum()
    return s2.where(cnt > burn)


def weekly_panel(Re: pd.DataFrame, s2: pd.DataFrame):
    """Weekly (W-FRI) compounded excess returns, vol-scaled by sqrt(#days) x daily EWMA sd at the week's start."""
    Rw = core.compound(Re, "W-FRI")
    nd = Re.notna().resample("W-FRI").sum()
    first = s2.groupby(s2.index.to_period("W-FRI")).transform("first")      # forecast for the week's first day
    s2w = first.resample("W-FRI").last()
    Sw = np.sqrt(nd.where(nd > 0) * s2w)
    return Rw, Sw


# ============================================================================ EP machinery
def inv_sqrt(C: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(C)
    return (V * np.clip(w, 1e-12, None) ** -0.5) @ V.T


def sqrtm_sym(C: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(C)
    return (V * np.clip(w, 0, None) ** 0.5) @ V.T


def whiten(X: np.ndarray) -> np.ndarray:
    """Exactly the whitening inside diagrams.gaussian_entropy_production (full-window demeaning, C0^-1/2)."""
    X = X - X.mean(0)
    return X @ inv_sqrt(X.T @ X / len(X))


def anti(K):
    return 0.5 * (K - K.T)


def balanced_signs(B: int, nb: int, rng) -> np.ndarray:
    r = rng.random((B, nb)).argsort(1).argsort(1)
    k = nb // 2 + (rng.integers(0, 2, size=(B, 1)) if nb % 2 else 0)
    return np.where(r < k, -1.0, 1.0)


def block_contrib(Zh: np.ndarray, L: int) -> np.ndarray:
    """Per-block antisymmetric contributions (nb x N^2) of mean_t antisym(z_t z_{t-1}') within one half."""
    n = len(Zh) - 1
    N = Zh.shape[1]
    P = np.einsum("ti,tj->tij", Zh[1:], Zh[:-1])
    P = 0.5 * (P - P.transpose(0, 2, 1))
    bid = np.arange(n) // L
    Ab = np.zeros((bid.max() + 1, N, N))
    np.add.at(Ab, bid, P)
    return Ab.reshape(len(Ab), -1) / n


def ep_test(X: np.ndarray, L: int, B: int, rng, mkt_idx: int | None = None) -> dict:
    """Cross-fitted EP of panel X (T x N, fully observed) with a block time-reversal (sign-flip) null."""
    X = np.asarray(X, float)
    X = X[np.isfinite(X).all(1)]
    T, N = X.shape
    d = diagrams.gaussian_entropy_production(X, lag=1, crossfit=True)
    Z = whiten(X)
    h = T // 2
    a1, a2 = block_contrib(Z[:h], L), block_contrib(Z[h:], L)
    stat = float(a1.sum(0) @ a2.sum(0))
    assert abs(stat - d["anti_fro2_xfit"]) < 1e-9 * max(1.0, abs(stat)), (stat, d["anti_fro2_xfit"])
    st = ((balanced_signs(B, len(a1), rng) @ a1) * (balanced_signs(B, len(a2), rng) @ a2)).sum(1)
    sd_g = float(np.sqrt(N * (N - 1) / (2.0 * (h - 1) * (T - h - 1))))
    rec = {"T": int(T), "N": int(N), "anti_fro2_xfit": stat, "anti_fro2_plugin": d["anti_fro2"],
           "sym_fro2_xfit": d["sym_fro2_xfit"], "anti_ratio": d["anti_ratio"],
           "per_pair_xfit": stat / (N * (N - 1) / 2.0),
           "null_mean": float(st.mean()), "null_sd": float(st.std(ddof=1)), "sd_gauss": sd_g,
           "z_trb": float((stat - st.mean()) / st.std(ddof=1)), "z_gauss": stat / sd_g,
           "p_trb": float((1 + (st >= stat).sum()) / (B + 1)),
           "upper95": float(stat + 1.645 * st.std(ddof=1)),
           "sqrt_EP_half": float(np.sign(stat) * np.sqrt(abs(stat)))}
    if mkt_idx is not None:
        # V3's exact orthogonal decomposition A = A_mkt + A_neutral (A_mkt = P A + A P, P = whitened market dir)
        Xc = X - X.mean(0)
        C0 = Xc.T @ Xc / T
        u = inv_sqrt(C0) @ C0[:, mkt_idx]
        u /= np.linalg.norm(u)
        Pm = np.outer(u, u)
        A1, A2 = a1.sum(0).reshape(N, N), a2.sum(0).reshape(N, N)
        A1m, A2m = Pm @ A1 + A1 @ Pm, Pm @ A2 + A2 @ Pm
        rec["xfit_mkt"] = float((A1m * A2m).sum())
        rec["xfit_neutral"] = float(((A1 - A1m) * (A2 - A2m)).sum())
    return rec


def full_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the columns fully observed in the window (no row dropping: keeps consecutive-day pairs intact)."""
    return df.loc[:, df.notna().all(axis=0)]


def trim_panel(df: pd.DataFrame, min_cov: float = 0.97) -> pd.DataFrame:
    """Columns with >= min_cov coverage; cut LEADING rows until all kept columns are observed (an asset that
    starts a few weeks into a block is kept, the block just starts later); drop columns with interior gaps."""
    df = df.dropna(how="all")
    df = df.loc[:, df.notna().mean(axis=0) >= min_cov]
    allobs = df.notna().all(axis=1)
    if not allobs.any():
        return df.iloc[:0]
    df = df.loc[allobs.idxmax():allobs[::-1].idxmax()]        # cut leading AND trailing incomplete rows
    return df.loc[:, df.notna().all(axis=0)]


def rolling_ep(Y: pd.DataFrame, W: int, L: int, B: int, rng, step="M", start="2005-12-31") -> pd.DataFrame:
    idx = Y.index
    s = pd.Series(np.arange(len(idx)), index=idx)
    ends = s.groupby(idx.to_period(step)).max().values
    rows = []
    for e in ends:
        if e + 1 < W or idx[e] < pd.Timestamp(start):
            continue
        Xw = full_cols(Y.iloc[e + 1 - W:e + 1])
        if Xw.shape[1] < 5:
            continue
        rec = ep_test(Xw.values, L, B, rng, mkt_idx=list(Xw.columns).index("SPY") if "SPY" in Xw else None)
        rec["end"] = idx[e]
        rows.append(rec)
    return pd.DataFrame(rows).set_index("end")


def block_ep(Y: pd.DataFrame, L: int, B: int, rng, blocks=BLOCKS, min_T=150) -> dict:
    out = {}
    for a, b in blocks:
        Xw = trim_panel(Y.loc[a:b])
        if len(Xw) < min_T or Xw.shape[1] < 5:
            continue
        rec = ep_test(Xw.values, L, B, rng, mkt_idx=list(Xw.columns).index("SPY") if "SPY" in Xw else None)
        rec["assets"] = list(Xw.columns)
        out[f"{a[:4]}-{b[:4]}"] = rec
    return out


def pooled(blocks: dict, keys) -> dict:
    ks = [k for k in keys if k in blocks]
    if not ks:
        return {}
    s = sum(blocks[k]["anti_fro2_xfit"] - blocks[k]["null_mean"] for k in ks)
    v = sum(blocks[k]["null_sd"] ** 2 for k in ks)
    pp = np.mean([blocks[k]["per_pair_xfit"] for k in ks])
    return {"blocks": ks, "mean_anti_fro2_xfit": float(np.mean([blocks[k]["anti_fro2_xfit"] for k in ks])),
            "mean_per_pair": float(pp), "z_pooled": float(s / np.sqrt(v)),
            "mean_sqrt_EP_half_ann": float(np.sign(np.mean([blocks[k]["anti_fro2_xfit"] for k in ks]))
                                           * np.sqrt(abs(np.mean([blocks[k]["anti_fro2_xfit"] for k in ks])))
                                           * np.sqrt(252))}


# ============================================================================ modes / who leads whom
def nw_t(x: np.ndarray) -> float:
    return core.nw_tstat(pd.Series(x))


def modes(Y: pd.DataFrame, B: int, rng, L=L_D) -> dict:
    """Dominant antisymmetric (rotation) planes of the whitened lag-1 matrix, mapped back to asset space."""
    Xw = trim_panel(Y)
    cols = list(Xw.columns)
    X = Xw.values
    T, N = X.shape
    Xc = X - X.mean(0)
    C0 = Xc.T @ Xc / T
    Wm = inv_sqrt(C0)
    Z = Xc @ Wm
    K = Z[1:].T @ Z[:-1] / (T - 1)
    A = anti(K)
    a2 = float((A ** 2).sum())
    Tm, Q = schur(A, output="real")
    planes = []
    k = 0
    while k < N - 1:
        s = Tm[k, k + 1]
        if abs(Tm[k + 1, k]) > 1e-12 and abs(s) > 1e-12:
            q1, q2 = Q[:, k], Q[:, k + 1]
            if s < 0:                      # orient so that A = s (f f' - l l')... with s>0: q2 leads q1
                q1, q2, s = q2, q1, -s
            planes.append((s, q1, q2))
            k += 2
        else:
            k += 1
    planes.sort(key=lambda x: -x[0])
    sd = np.sqrt(np.diag(C0))
    S12 = sqrtm_sym(C0)
    # null for the top singular value: sign flips of block antisymmetric contributions over the full sample
    ab = block_contrib(Z, L)
    sg = balanced_signs(B, len(ab), rng)
    s1_null = np.array([np.linalg.svd((sg[b] @ ab).reshape(N, N), compute_uv=False)[0] for b in range(B)])
    a2_null = ((sg @ ab) ** 2).sum(1)
    out = {"assets": cols, "T": int(T), "N": int(N), "anti_fro2_plugin": a2,
           "anti_fro2_plugin_null_mean": float(a2_null.mean()), "anti_fro2_plugin_null_sd": float(a2_null.std()),
           "s1": float(planes[0][0]), "s1_null_mean": float(s1_null.mean()), "s1_null_q95": float(np.quantile(s1_null, 0.95)),
           "p_s1": float((1 + (s1_null >= planes[0][0]).sum()) / (B + 1)),
           "share_top_plane": float(2 * planes[0][0] ** 2 / a2), "planes": []}
    for s, q1, q2 in planes[:3]:
        lf = S12 @ q1 / sd             # corr(x_i, follower factor)
        ll = S12 @ q2 / sd             # corr(x_i, leader factor)
        out["planes"].append({"s": float(s), "share_of_anti_fro2": float(2 * s ** 2 / a2),
                              "leader_corr_loadings": {c: r4(v, 3) for c, v in zip(cols, ll)},
                              "follower_corr_loadings": {c: r4(v, 3) for c, v in zip(cols, lf)},
                              "leader_top": sorted(zip(cols, ll), key=lambda x: -abs(x[1]))[:5],
                              "follower_top": sorted(zip(cols, lf), key=lambda x: -abs(x[1]))[:5]})
    for p in out["planes"]:
        p["leader_top"] = [(c, round(float(v), 3)) for c, v in p["leader_top"]]
        p["follower_top"] = [(c, round(float(v), 3)) for c, v in p["follower_top"]]
    # ---- correlation-space net lead-lag (interpretable): N_ij = corr(y_i(t+1), y_j(t)) - corr(y_j(t+1), y_i(t))
    Zs = (X - X.mean(0)) / X.std(0)
    D = Zs[1:, :, None] * Zs[:-1, None, :]                   # D[t,i,j] = z_i(t+1) z_j(t)
    net_t = D - D.transpose(0, 2, 1)                         # (T-1, N, N): positive => j leads i
    netm = net_t.mean(0)
    pairs = []
    for i in range(N):
        for j in range(N):
            if i < j:
                tt = nw_t(net_t[:, i, j])
                pairs.append({"follower": cols[i], "leader": cols[j], "net": float(netm[i, j]), "t_nw": tt}
                             if netm[i, j] > 0 else
                             {"follower": cols[j], "leader": cols[i], "net": float(-netm[i, j]), "t_nw": -tt})
    pairs.sort(key=lambda x: -abs(x["t_nw"]))
    out["top_pairs"] = [{k: (r4(v, 3) if isinstance(v, float) else v) for k, v in p.items()} for p in pairs[:15]]
    out["n_pairs_abs_t_gt_3"] = int(sum(abs(p["t_nw"]) > 3 for p in pairs))
    out["n_pairs_abs_t_gt_2"] = int(sum(abs(p["t_nw"]) > 2 for p in pairs))
    out["n_pairs"] = len(pairs)
    lead_score = netm.mean(0) * N / (N - 1)                  # mean over i of N_ij: j's average net lead
    out["leadership_score"] = {c: r4(v, 4) for c, v in sorted(zip(cols, lead_score), key=lambda x: -x[1])}
    # ---- asset-class currents: average net lead of class c2 over class c1, NW t
    cls = [CLASS[c] for c in cols]
    names = sorted(set(cls))
    cur = {}
    for c1 in names:
        for c2 in names:
            if c1 >= c2:
                continue
            ii = [k for k in range(N) if cls[k] == c1]
            jj = [k for k in range(N) if cls[k] == c2]
            sr = net_t[:, ii][:, :, jj].mean((1, 2))          # positive => c2 leads c1
            m, tt = float(sr.mean()), nw_t(sr)
            key = f"{c2}->{c1}" if m > 0 else f"{c1}->{c2}"
            cur[key] = {"net": r4(abs(m), 4), "t_nw": r4(abs(tt), 2)}
    out["class_currents"] = dict(sorted(cur.items(), key=lambda kv: -abs(kv[1]["t_nw"] or 0)))
    out["own_autocorr"] = {c: r4(v, 3) for c, v in zip(cols, np.diag(Zs[1:].T @ Zs[:-1] / (T - 1)))}
    return out


# ============================================================================ strategy
def rolling_weights(Y: pd.DataFrame, window: int, refit: int, ppy: int, parts=("anti", "sym", "diag", "full"),
                    n_plac=100, n_shuf=20, rng=None, Ysig: pd.DataFrame | None = None):
    """Signal weights in vol-scaled units: w_t = c C0^-1/2 M C0^-1/2 (y_t - mu), M = part of whitened K.

    Refit at row i uses rows [i-window, i) (assets fully observed there), applied to signal rows i..i+refit-1,
    whose targets are rows i+1.. -> strictly past-only.  Also returns skip-0 gross P&L of placebo strategies:
    random antisymmetric matrices of equal Frobenius norm and A estimated on time-shuffled training data.
    """
    Yv = Y.values.astype(float)
    Sv = Yv if Ysig is None else Ysig.reindex(index=Y.index, columns=Y.columns).values.astype(float)
    T, N = Yv.shape
    Wd = {p: np.full((T, N), np.nan) for p in parts}
    plac = np.full((T, n_plac), np.nan)
    shuf = np.full((T, n_shuf), np.nan)
    info = []
    for i in range(window, T, refit):
        Xw = Yv[i - window:i]
        ok = np.isfinite(Xw).all(0)
        if ok.sum() < 5:
            continue
        Xw = Xw[:, ok]
        mu = Xw.mean(0)
        Xc = Xw - mu
        C0 = Xc.T @ Xc / len(Xc)
        Wm = inv_sqrt(C0)
        Z = Xc @ Wm
        K = Z[1:].T @ Z[:-1] / (len(Z) - 1)
        A, S = anti(K), 0.5 * (K + K.T)
        mats = {"anti": A, "sym": S, "diag": np.diag(np.diag(K)), "full": K}
        j = min(T, i + refit)
        Xs = np.nan_to_num(Sv[i:j][:, ok] - mu)
        for p in parts:
            M = Wm @ mats[p] @ Wm
            pin = (Xw[1:] * (Xc[:-1] @ M.T)).sum(1)                  # in-sample P&L, only to fix the scale
            c = 0.10 / np.sqrt(ppy) / max(pin.std(), 1e-12)
            Wd[p][i:j, ok] = c * (Xs @ M.T)
        nA = np.sqrt((A ** 2).sum())
        info.append({"date": Y.index[i], "N": int(ok.sum()), "anti_fro2_plugin": float(nA ** 2)})
        # placebos (skip 0, gross, vol-scaled units, unscaled -> only Sharpe is meaningful)
        jj = min(T - 1, j)
        if jj > i and n_plac > 0:
            Zs_ = (np.nan_to_num(Yv[i:jj][:, ok] - mu)) @ Wm
            Zr_ = np.nan_to_num(Yv[i + 1:jj + 1][:, ok]) @ Wm
            O = np.einsum("ti,tj->tij", Zr_, Zs_).reshape(len(Zs_), -1)
            n = ok.sum()
            G = rng.standard_normal((n_plac, n, n))
            G = 0.5 * (G - G.transpose(0, 2, 1))
            G *= (nA / np.sqrt((G ** 2).sum((1, 2))))[:, None, None]
            plac[i + 1:jj + 1] = O @ G.reshape(n_plac, -1).T
            Gs = np.empty((n_shuf, n * n))
            for b in range(n_shuf):
                Zp = Z[rng.permutation(len(Z))]
                Kp = Zp[1:].T @ Zp[:-1] / (len(Zp) - 1)
                Gs[b] = anti(Kp).ravel()
            shuf[i + 1:jj + 1] = O @ Gs.T
    return ({p: pd.DataFrame(Wd[p], index=Y.index, columns=Y.columns) for p in parts},
            pd.DataFrame(plac, index=Y.index), pd.DataFrame(shuf, index=Y.index), pd.DataFrame(info))


def costs_vector(cols, dates) -> pd.DataFrame:
    c = pd.DataFrame({k: COST_BP.get(k, 3.0) for k in cols}, index=dates) * 1e-4
    if "BTC" in cols:
        c.loc[c.index >= IBIT_START, "BTC"] = 1.5e-4
    return c


def evaluate(Wy: pd.DataFrame, Y: pd.DataFrame, S: pd.DataFrame, Rex_exec: pd.DataFrame | None, mode: str,
             freq="d") -> dict:
    """P&L series for an execution mode.  Returns gross/net series (labelled by realisation date) + turnover.

    mode 'skip0': position w_t/s_{t+1} held over t+1 (close-t execution, theoretical)
    mode 'skip1': position w_t/s_{t+2} held over t+2 (next-close execution)
    mode 'open' : position w_t/s_{t+1} from open t+1 to open t+2 (labelled t+1), Rex_exec = open-to-open excess
    """
    ppy = core.PPY[freq]
    Rx = Y * S                                                        # raw excess returns
    if mode == "skip0":
        k = 1
        Om = Wy / S.shift(-1)
        gross = (Om * Rx.shift(-1)).sum(axis=1, min_count=1)                # = sum w * y_{t+1}
    elif mode == "skip1":
        k = 2
        Om = Wy / S.shift(-2)
        gross = (Om * Rx.shift(-2)).sum(axis=1, min_count=1)
    else:
        k = 1
        Om = Wy / S.shift(-1)
        gross = (Om * Rex_exec.shift(-1)).sum(axis=1, min_count=1)
    Om = Om.where(Wy.notna())
    valid = Wy.notna().any(axis=1)
    Omf = Om.fillna(0.0)
    dW = (Omf - Omf.shift(1)).abs()
    to = dW.sum(axis=1)
    cv = costs_vector(list(Wy.columns), Wy.index)
    cost_tier = (dW * cv).sum(axis=1)
    borrow = (-Omf).clip(lower=0).sum(axis=1) * BORROW / ppy
    gl = Omf.abs().sum(axis=1)
    df = pd.DataFrame({"gross": gross, "to": to, "cost_tier": cost_tier, "borrow": borrow, "gl": gl})
    df = df[valid & gross.notna()]
    # relabel by realisation date
    pos = Wy.index.get_indexer(df.index)
    ok = pos + k < len(Wy.index)
    df = df[ok]
    df.index = Wy.index[pos[ok] + k]
    df["net_tier"] = df["gross"] - df["cost_tier"] - df["borrow"]
    for bp in (1, 2, 3):
        df[f"net_{bp}bp"] = df["gross"] - df["to"] * bp * 1e-4 - df["borrow"]
    return df


def summarize(df: pd.DataFrame, freq="d", periods=None, sub=True) -> dict:
    periods = periods or SPERIODS
    out = {}
    for name, (a, b) in periods.items():
        x = df.loc[a:b]
        if len(x) < (100 if freq == "d" else 40):
            continue
        g = core.perf(x["gross"], freq)
        rec = {"start": g["start"], "end": g["end"], "n": g["n"], "sharpe_gross": r4(g["sharpe"], 3),
               "t_nw_gross": r4(g["t_nw"], 2), "mean_ann_gross": r4(g["mean_ann"]), "vol_ann": r4(g["vol_ann"]),
               "max_dd_gross": r4(g["max_dd"]), "alpha_ann_gross": r4(g["ff"].get("alpha_ann")),
               "alpha_t_gross": r4(g["ff"].get("alpha_t"), 2), "turnover": r4(x["to"].mean(), 3),
               "gross_leverage": r4(x["gl"].mean(), 2),
               "breakeven_bps": r4(x["gross"].mean() / x["to"].mean() * 1e4, 2) if x["to"].mean() > 0 else None,
               "breakeven_borrow_pct_per_yr": r4((x["gross"].mean() - x["cost_tier"].mean())
                                                 / max((x["borrow"].mean() / BORROW), 1e-12)
                                                 * 100, 2)}
        for c in ("net_tier", "net_1bp", "net_2bp", "net_3bp"):
            pn = core.perf(x[c], freq, alpha=(c == "net_tier"))
            rec[f"sharpe_{c}"] = r4(pn["sharpe"], 3)
            rec[f"t_nw_{c}"] = r4(pn["t_nw"], 2)
            if c == "net_tier":
                rec["max_dd_net_tier"] = r4(pn["max_dd"])
                rec["alpha_ann_net_tier"] = r4(pn["ff"].get("alpha_ann"))
                rec["alpha_t_net_tier"] = r4(pn["ff"].get("alpha_t"), 2)
        if freq == "d":
            rank = x.groupby(x.index.to_period("M")).cumcount() + 1
            rec["share_profit_first3_days"] = r4(x["gross"][rank.values <= 3].sum() / x["gross"].sum(), 3) \
                if x["gross"].sum() != 0 else None
        out[name] = rec
    return out


def tsmom_returns(Re: pd.DataFrame, S: pd.DataFrame, skip: int) -> pd.Series:
    """Cross-asset time-series momentum baseline (Moskowitz-Ooi-Pedersen): sign(12m excess ret)/vol, daily."""
    cum = np.log1p(Re.fillna(0)).rolling(252, min_periods=240).sum().where(Re.notna())
    sig = np.sign(cum)
    Om = sig / S.shift(-(1 + skip))
    Om = Om.div(Om.notna().sum(axis=1), axis=0)
    pr = (Om * Re.shift(-(1 + skip))).sum(axis=1, min_count=1).dropna()
    pos = Re.index.get_indexer(pr.index)
    ok = pos + 1 + skip < len(Re.index)
    pr = pr[ok]
    pr.index = Re.index[pos[ok] + 1 + skip]
    return pr


def incremental(y: pd.Series, base: dict, freq="d") -> dict:
    F = core.factors(freq)[["MKT", "SMB", "HML", "RMW", "CMA", "UMD", "STR"]]
    df = pd.concat([y.rename("y"), F] + [v.rename(k) for k, v in base.items()], axis=1, join="inner").dropna()
    if len(df) < 200:
        return {}
    X = sm.add_constant(df.drop(columns="y"))
    lags = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    m = sm.OLS(df["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"alpha_ann": r4(m.params["const"] * core.PPY[freq]), "alpha_t": r4(m.tvalues["const"], 2),
            "betas": {k: r4(m.params[k], 3) for k in base}, "t_betas": {k: r4(m.tvalues[k], 2) for k in base},
            "n": int(len(df)), "r2": r4(m.rsquared, 3)}


def sr_daily(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() / x.std()) if len(x) > 20 and x.std() > 0 else np.nan


# ============================================================================ identity (physics) test
def identity_oddeven(X: np.ndarray) -> dict:
    """V3-style in-window cross-validation: A from odd (even) pairs, traded on even (odd) pairs."""
    X = np.asarray(X, float)
    T, N = X.shape
    ta = np.arange(1, T)
    o, e = ta[ta % 2 == 1], ta[ta % 2 == 0]
    srs, nA2 = [], []
    for tr, te in ((o, e), (e, o)):
        days = np.unique(np.concatenate([tr, tr - 1]))
        mu = X[days].mean(0)
        C0 = (X[days] - mu).T @ (X[days] - mu) / len(days)
        Wm = inv_sqrt(C0)
        Z = (X - mu) @ Wm
        Zr = X @ Wm
        A = anti(Z[tr].T @ Z[tr - 1] / len(tr))
        pi = np.einsum("ti,ij,tj->t", Zr[te], A, Z[te - 1])
        srs.append(pi.mean() / pi.std(ddof=1))
        nA2.append((A ** 2).sum())
    return {"sr_oos_daily": float(np.mean(srs)), "n_train": float(len(o)), "normA2_train": float(np.mean(nA2))}


# ============================================================================ pairwise & HTV tests
def lead_reg(y_f: pd.Series, x_l: pd.Series, lag_own=True) -> dict:
    """y_f(t+1) = a + b x_l(t) [+ c y_f(t)]; NW t on b (vol-scaled, standardized inputs)."""
    df = pd.concat([y_f.shift(-1).rename("y1"), x_l.rename("x"), y_f.rename("y0")], axis=1).dropna()
    if len(df) < 60:
        return {}
    df = (df - df.mean()) / df.std()
    X = sm.add_constant(df[["x", "y0"]] if lag_own else df[["x"]])
    lags = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))
    m = sm.OLS(df["y1"], X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"b": r4(m.params["x"], 4), "t": r4(m.tvalues["x"], 2), "n": int(len(df))}


def pair_tests(Y: pd.DataFrame, freq: str) -> dict:
    """Pre-registered cross-asset lead-lag hypotheses (literature in brackets)."""
    H = {"SPY->HYG (stocks lead HY credit; Kwan 1996, Downing-Underwood-Xing 2009)": ("SPY", "HYG"),
         "SPY->LQD (stocks lead IG credit)": ("SPY", "LQD"),
         "SPY->EMB (stocks lead EM sovereign credit)": ("SPY", "EMB"),
         "HYG->SPY (credit leads equities; 'canary')": ("HYG", "SPY"),
         "TLT->SPY (bonds lead stocks)": ("TLT", "SPY"),
         "SPY->TLT (stocks lead bonds)": ("SPY", "TLT"),
         "UUP->EEM (dollar leads EM equities)": ("UUP", "EEM"),
         "UUP->EMB (dollar leads EM bonds)": ("UUP", "EMB"),
         "SPY->EEM (US leads EM; Levy-Lieberman 2013 country-ETF overreaction => negative)": ("SPY", "EEM"),
         "SPY->EFA (US leads developed intl)": ("SPY", "EFA"),
         "SPY->FXI": ("SPY", "FXI"), "SPY->EWJ": ("SPY", "EWJ"),
         "USO->SPY (oil leads stocks; Driesprong-Jacobsen-Maat 2008 => negative)": ("USO", "SPY"),
         "EEM->EMB (EM equity leads EM bonds)": ("EEM", "EMB"),
         "HYG->EMB": ("HYG", "EMB")}
    pr = {"2004_2007": ("2004", "2007"), "2008_2014": ("2008", "2014"), "2015_2026": ("2015", "2026"),
          "2008_2026": ("2008", "2026")}
    out = {}
    for k, (lead, fol) in H.items():
        rec = {}
        for pn, (a, b) in pr.items():
            yy = Y.loc[a:b]
            if lead in yy and fol in yy and yy[lead].notna().sum() > 60 and yy[fol].notna().sum() > 60:
                rec[pn] = lead_reg(yy[fol], yy[lead])
        out[k] = rec
        NV["pair_tests"] += 1
    return out


def htv_monthly(Re: pd.DataFrame, rf: pd.Series) -> dict:
    """Hong-Torous-Valkanov-style: SPY_{m+1} on X_m and SPY_m (monthly excess returns)."""
    Rm = core.compound(Re.add(rf, axis=0), "ME").sub(core.compound(rf.to_frame("rf"), "ME")["rf"], axis=0)
    out = {}
    for x in ["VNQ", "USO", "DBC", "SLV", "GLD", "HYG", "TLT", "EEM", "UUP", "BTC"]:
        rec = {}
        for pn, (a, b) in {"all": ("2004", "2026"), "2008_2026": ("2008", "2026"), "2015_2026": ("2015", "2026")}.items():
            d = Rm.loc[a:b]
            df = pd.concat([d["SPY"].shift(-1).rename("y1"), d[x].rename("x"), d["SPY"].rename("y0")], axis=1).dropna()
            if len(df) < 48:
                continue
            X = sm.add_constant(df[["x", "y0"]])
            m = sm.OLS(df["y1"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
            rec[pn] = {"b": r4(m.params["x"], 3), "t": r4(m.tvalues["x"], 2), "n": int(len(df)),
                       "r2": r4(m.rsquared, 3)}
        out[x] = rec
        NV["htv_tests"] += 1
    return out



# ============================================================================ extensions (where does the skip-0 alpha live?)
def decompose_on_id(Wy: pd.DataFrame, S: pd.DataFrame, ON: pd.DataFrame, ID: pd.DataFrame, periods=None) -> dict:
    """Split the close-t-executed (skip-0) P&L into overnight (close t -> open t+1) and intraday (open -> close t+1)."""
    periods = periods or PERIODS
    Om = (Wy / S.shift(-1)).where(Wy.notna())
    on = ON.reindex(columns=Wy.columns)
    idr = ID.reindex(columns=Wy.columns)
    df = pd.DataFrame({"on": (Om * on.shift(-1)).sum(axis=1, min_count=1),
                       "id": (Om * idr.shift(-1)).sum(axis=1, min_count=1)}).dropna()
    pos = Wy.index.get_indexer(df.index)
    ok = pos + 1 < len(Wy.index)
    df = df[ok]
    df.index = Wy.index[pos[ok] + 1]
    out = {}
    for name, (a, b) in periods.items():
        x = df.loc[a:b]
        if len(x) < 100:
            continue
        tot = x["on"].mean() + x["id"].mean()
        out[name] = {"sr_overnight": r4(x["on"].mean() / x["on"].std() * np.sqrt(252), 3), "t_overnight": r4(nw_t(x["on"].values), 2),
                     "sr_intraday": r4(x["id"].mean() / x["id"].std() * np.sqrt(252), 3), "t_intraday": r4(nw_t(x["id"].values), 2),
                     "share_of_mean_overnight": r4(x["on"].mean() / tot, 3) if tot != 0 else None}
    return out


def asset_attribution(Wy: pd.DataFrame, Y: pd.DataFrame, S: pd.DataFrame, a="2008-01-01", b="2026-12-31") -> dict:
    """Share of the skip-0 gross P&L earned on each asset's next-day return (validation)."""
    Om = (Wy / S.shift(-1)).where(Wy.notna())
    C = (Om * (Y * S).shift(-1)).loc[a:b]
    tot = C.sum(axis=1).sum()
    return {c: r4(v / tot, 3) for c, v in C.sum(axis=0).sort_values(ascending=False).items()}


def overnight_only(Wy: pd.DataFrame, S: pd.DataFrame, ONe: pd.DataFrame) -> pd.DataFrame:
    """Buy in the closing auction of t (position w_t/s_{t+1}), sell in the opening auction of t+1."""
    Om = (Wy / S.shift(-1)).where(Wy.notna())
    gross = (Om * ONe.reindex(columns=Wy.columns).shift(-1)).sum(axis=1, min_count=1)
    Omf = Om.fillna(0.0)
    to = 2 * Omf.abs().sum(axis=1)
    cv = costs_vector(list(Wy.columns), Wy.index)
    cost = 2 * (Omf.abs() * cv).sum(axis=1)
    borrow = (-Omf).clip(lower=0).sum(axis=1) * BORROW / 252
    df = pd.DataFrame({"gross": gross, "to": to, "cost_tier": cost, "borrow": borrow, "gl": Omf.abs().sum(axis=1)})
    df = df[Wy.notna().any(axis=1) & gross.notna()]
    pos = Wy.index.get_indexer(df.index)
    ok = pos + 1 < len(Wy.index)
    df = df[ok]
    df.index = Wy.index[pos[ok] + 1]
    df["net_tier"] = df["gross"] - df["cost_tier"] - df["borrow"]
    for bp in (1, 2, 3):
        df[f"net_{bp}bp"] = df["gross"] - df["to"] * bp * 1e-4 - df["borrow"]
    return df


def em_mode_weights(Y: pd.DataFrame, signal: pd.Series, targets=("EEM", "FXI")) -> pd.DataFrame:
    """Dominant-mode trade (zero estimated parameters): w_i,t = -y_SPY,t / n for i in targets (vol-scaled units).
    The US-listed EM ETFs overreact to the US market during US hours and partially revert overnight
    (Levy & Lieberman 2013, J. Banking & Finance).  Scale: 10%/yr vol if the signal has unit variance."""
    W = pd.DataFrame(0.0, index=Y.index, columns=Y.columns)
    for t in targets:
        W[t] = -signal * 0.10 / np.sqrt(252) / np.sqrt(len(targets))
    W = W.where(signal.notna(), np.nan)
    for t in targets:
        W.loc[Y[t].isna(), t] = 0.0
    return W[list(targets)]


def hourly_close_panel() -> pd.DataFrame:
    """Hourly closes (bar start labels, NY time) for the P22 panel: y3 hourly + the frozen Yahoo 1h cache for the
    rest (the download that filled it is disabled)."""
    p = CACHE / "hourly_close_extra.parquet"
    base = core.load("y3_hourly_close")
    have = [t for t in P22 if t in base.columns]
    need = [t for t in P22 if t not in base.columns]
    if p.exists():
        extra = pd.read_parquet(p)
    else:   # round 3 downloaded 730 days of split-adjusted regular-hours 1h bars from Yahoo here; disabled
        yahoo_blocked(f"hourly price download for {need} in experiments/N12_cross_asset_thermometer.py")
    H = pd.concat([base[have], extra], axis=1)
    return H[[c for c in P22 if c in H.columns]]


def preclose_signal(H: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """r15_t = P(15:30, t) / P(16:00, t-1) - 1 from hourly bars (14:30-bar close = 15:30; 15:30-bar close = 16:00)."""
    t_ = H.index
    c1530 = H[(t_.hour == 14) & (t_.minute == 30)].copy()
    c1600 = H[(t_.hour == 15) & (t_.minute == 30)].copy()
    for x in (c1530, c1600):
        x.index = x.index.tz_localize(None).normalize()
    c1530 = c1530[~c1530.index.duplicated()].reindex(days)
    c1600 = c1600[~c1600.index.duplicated()].reindex(days)
    return c1530 / c1600.shift(1) - 1, c1600


def btc_spy_robust(Re: pd.DataFrame, rf: pd.Series, Yw: pd.DataFrame) -> dict:
    """Exploratory: BTC month m -> SPY month m+1 (found among the 10 HTV-style tests)."""
    Rm = core.compound(Re.add(rf, axis=0), "ME").sub(core.compound(rf.to_frame("rf"), "ME")["rf"], axis=0)
    out = {}

    def reg(df):
        X = sm.add_constant(df[["x", "y0"]])
        m = sm.OLS(df["y1"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        return {"b": r4(m.params["x"], 4), "t": r4(m.tvalues["x"], 2), "n": int(len(df))}
    base = pd.concat([Rm["SPY"].shift(-1).rename("y1"), Rm["BTC"].rename("x"), Rm["SPY"].rename("y0")], axis=1).dropna()
    out["full"] = reg(base)
    out["ex_2020"] = reg(base[base.index.year != 2020])
    out["2014_2020"] = reg(base.loc[:"2020-12-31"])
    out["2021_2026"] = reg(base.loc["2021-01-01":])
    w = base.copy()
    w["x"] = w["x"].clip(w["x"].quantile(0.05), w["x"].quantile(0.95))
    out["winsor_5_95"] = reg(w)
    out["sign_only"] = reg(base.assign(x=np.sign(base["x"])))
    for tgt in ("QQQ", "IWM", "EFA", "TLT", "GLD", "HYG"):
        d2 = pd.concat([Rm[tgt].shift(-1).rename("y1"), Rm["BTC"].rename("x"), Rm[tgt].rename("y0")], axis=1).dropna()
        out[f"btc_to_{tgt}"] = reg(d2)
    d3 = pd.concat([Rm["SPY"].shift(-2).rename("y1"), Rm["BTC"].rename("x"), Rm["SPY"].rename("y0")], axis=1).dropna()
    out["lag2_btc_to_spy"] = reg(d3)
    # expanding-window OOS R^2 vs historical mean (Campbell-Thompson), first 36 months burn-in
    pr, hm, yy = [], [], []
    for k in range(36, len(base)):
        tr = base.iloc[:k]
        m = sm.OLS(tr["y1"], sm.add_constant(tr[["x"]])).fit()
        pr.append(m.params["const"] + m.params["x"] * base["x"].iloc[k])
        hm.append(tr["y1"].mean())
        yy.append(base["y1"].iloc[k])
    pr, hm, yy = map(np.asarray, (pr, hm, yy))
    out["oos_r2_expanding"] = r4(1 - ((yy - pr) ** 2).sum() / ((yy - hm) ** 2).sum(), 4)
    # weekly analogue (vol-scaled)
    out["weekly_btc_to_spy"] = lead_reg(Yw["SPY"], Yw["BTC"])
    # simple monthly timing rules (exploratory): long SPY if BTC_m > 0 else T-bills; +-1 sign timing
    d = pd.concat([Rm["SPY"].shift(-1).rename("spy_next"), Rm["BTC"].rename("btc")], axis=1).dropna()
    d.index = d.index + pd.offsets.MonthEnd(1)
    tim = {}
    for lab, pos in (("long_or_cash", (d["btc"] > 0).astype(float)), ("sign_pm1", np.sign(d["btc"])),
                     ("buy_and_hold", pd.Series(1.0, index=d.index))):
        pr = pos * d["spy_next"] - (pos.diff().abs().fillna(pos.abs()) * 1e-4)        # 1 bp one-way on SPY
        tim[lab] = {"sharpe": r4(pr.mean() / pr.std() * np.sqrt(12), 3), "t_nw": r4(core.nw_tstat(pr), 2),
                    "mean_ann": r4(pr.mean() * 12), "n": int(len(pr)),
                    "alpha_ff_t": r4(core.factor_alpha(pr, "m").get("alpha_t"), 2),
                    "alpha_ff_ann": r4(core.factor_alpha(pr, "m").get("alpha_ann"))}
    out["timing_monthly"] = tim
    return out


def corr_anti_weights(Y: pd.DataFrame, window: int, refit: int, drop=()) -> pd.DataFrame:
    """w_t = c A_corr z_t / sd (z = standardized vol-scaled returns, A_corr = antisym part of the lag-1 correlation
    matrix on the trailing window); past-only, same refit schedule as rolling_weights."""
    Yv = Y.values.astype(float)
    T, N = Yv.shape
    W = np.full((T, N), np.nan)
    keep = np.array([c not in drop for c in Y.columns])
    for i in range(window, T, refit):
        Xw = Yv[i - window:i]
        ok = np.isfinite(Xw).all(0) & keep
        if ok.sum() < 5:
            continue
        Xw = Xw[:, ok]
        mu, sd = Xw.mean(0), Xw.std(0)
        Z = (Xw - mu) / sd
        L = Z[1:].T @ Z[:-1] / (len(Z) - 1)
        A = anti(L)
        j = min(T, i + refit)
        pin = (Z[1:] * (Z[:-1] @ A.T)).sum(1)
        c = 0.10 / np.sqrt(252) / max(pin.std(), 1e-12)
        W[i:j, ok] = c * (np.nan_to_num((Yv[i:j][:, ok] - mu) / sd) @ A.T) / sd
        W[i:j, ~ok] = 0.0
    return pd.DataFrame(W, index=Y.index, columns=Y.columns)


# ============================================================================ main
def main():
    res = {"experiment": NAME, "settings": {
        "panel": P22 + ["BTC (Bitstamp, 16:00 NY)"], "vol_scaling": f"per-asset EWMA lambda={LAM}, t-1 forecast, burn {BURN}d",
        "ep_window_daily": W_D, "ep_window_weekly": W_W, "ep_window_weekly_long": W_W_LONG,
        "trb_block_daily": L_D, "trb_block_weekly": L_W, "B_rolling": B_ROLL, "B_block": B_BLOCK,
        "strategy_window": W_D, "strategy_window_long": W_D_LONG, "refit": REFIT, "costs_bp_one_way": COST_BP,
        "borrow_per_yr": BORROW, "blocks": BLOCKS, "periods": PERIODS}}
    D = load_data()
    Re, OOe, rf = D["Re"], D["OOe"], D["rf"]
    s2 = ewma_var(Re)
    S = np.sqrt(s2)
    Y = Re / S
    Y22 = Y[P22]
    # sanity on BTC sampling
    ib = core.load("y3_daily_ret")["IBIT"].reindex(Re.index)
    j = pd.concat([Re["BTC"] + rf, ib, D["R_btc_utc"] + rf], axis=1, keys=["btc16", "ibit", "btc_utc"]).dropna()
    res["btc_sampling_check"] = {"corr_btc16_ibit": r4(j.corr().loc["btc16", "ibit"]),
                                 "corr_btcutc_ibit": r4(j.corr().loc["btc_utc", "ibit"]), "n": int(len(j))}
    log("BTC check", res["btc_sampling_check"])
    rawY = Re.where(S.notna())                                     # raw excess returns on the same sample

    # ------------------------------------------------------------------ (1) EP thermometer
    log("rolling EP daily (vol-scaled P22)")
    ep_d = rolling_ep(Y22, W_D, L_D, B_ROLL, RNG)
    NV["ep_descriptive"] += 1
    log("rolling EP daily (raw P22)")
    ep_d_raw = rolling_ep(rawY[P22], W_D, L_D, B_ROLL, RNG)
    NV["ep_descriptive"] += 1
    log("rolling EP daily (vol-scaled P22+BTC)")
    ep_d_btc = rolling_ep(Y, W_D, L_D, B_ROLL, RNG, start="2016-06-30")
    ep_d_btc = ep_d_btc[ep_d_btc["N"] == 23]
    NV["ep_descriptive"] += 1
    Rw, Sw = weekly_panel(Re, s2)
    Yw = Rw / Sw
    log("rolling EP weekly (2y, 5y)")
    ep_w = rolling_ep(Yw[P22], W_W, L_W, B_ROLL, RNG)
    ep_w5 = rolling_ep(Yw[P22], W_W_LONG, L_W, B_ROLL, RNG, start="2008-12-31")
    NV["ep_descriptive"] += 2

    def ep_summary(df, label):
        df = df.copy()
        sig = (df["z_trb"] > 1.96)
        out = {"label": label, "n_windows": int(len(df)), "first_end": str(df.index.min().date()),
               "last_end": str(df.index.max().date()), "share_windows_z_gt_1.96": r4(sig.mean(), 3),
               "share_windows_z_gt_1.96_post2008": r4(sig[df.index >= "2009-12-31"].mean(), 3),
               "median_anti_fro2_xfit_post2009": r4(df.loc["2009-12-31":, "anti_fro2_xfit"].median(), 5),
               "median_z_trb_post2009": r4(df.loc["2009-12-31":, "z_trb"].median(), 2),
               "median_null_sd_post2009": r4(df.loc["2009-12-31":, "null_sd"].median(), 5),
               "annual_dec": {str(d.year): {"N": int(r.N), "a2_xfit": r4(r.anti_fro2_xfit, 5), "z_trb": r4(r.z_trb, 2),
                                            "sym_xfit": r4(r.sym_fro2_xfit, 4)}
                              for d, r in df[df.index.month == 12].iterrows()}}
        return out
    res["ep_rolling"] = {"daily_volscaled": ep_summary(ep_d, "daily 504d vol-scaled P22"),
                         "daily_raw": ep_summary(ep_d_raw, "daily 504d raw P22"),
                         "daily_volscaled_btc": ep_summary(ep_d_btc, "daily 504d vol-scaled P22+BTC16"),
                         "weekly_volscaled_2y": ep_summary(ep_w, "weekly 104w vol-scaled P22"),
                         "weekly_volscaled_5y": ep_summary(ep_w5, "weekly 260w vol-scaled P22")}
    for k, v in res["ep_rolling"].items():
        log(k, {kk: vv for kk, vv in v.items() if kk != "annual_dec"})

    log("non-overlapping 2-year blocks")
    blk = {"daily_volscaled": block_ep(Y22, L_D, B_BLOCK, RNG),
           "daily_raw": block_ep(rawY[P22], L_D, B_BLOCK, RNG),
           "daily_volscaled_btc": block_ep(Y.loc["2015-01-01":], L_D, B_BLOCK, RNG,
                                           blocks=[("2015-01-01", "2016-12-31"), ("2017-01-01", "2018-12-31"),
                                                   ("2019-01-01", "2020-12-31"), ("2021-01-01", "2022-12-31"),
                                                   ("2023-01-01", "2024-12-31"), ("2025-01-01", "2026-12-31")]),
           "weekly_volscaled": block_ep(Yw[P22], L_W, B_BLOCK, RNG, min_T=80)}
    NV["ep_descriptive"] += 4
    res["ep_blocks"] = {k: {b: {kk: (r4(vv, 5) if isinstance(vv, float) else vv) for kk, vv in rec.items()
                                if kk != "assets"} | {"assets_missing": [c for c in P22 + ["BTC"] if c not in rec["assets"]]}
                            for b, rec in v.items()} for k, v in blk.items()}
    post = [k for k in blk["daily_volscaled"] if int(k[:4]) >= 2008]
    rec15 = [k for k in blk["daily_volscaled"] if int(k[:4]) >= 2014]
    pre = [k for k in blk["daily_volscaled"] if int(k[:4]) < 2008]
    res["ep_blocks_pooled"] = {}
    for k, v in blk.items():
        ks = list(v.keys())
        res["ep_blocks_pooled"][k] = {
            "pre2008": pooled(v, [b for b in ks if int(b[:4]) < 2008]),
            "post2008": pooled(v, [b for b in ks if int(b[:4]) >= 2008]),
            "since2014": pooled(v, [b for b in ks if int(b[:4]) >= 2014])}
    log("pooled blocks", json.dumps(res["ep_blocks_pooled"], default=str)[:1500])

    log("period EP tests")
    res["ep_periods"] = {}
    for lab, Yp, L in (("daily_volscaled", Y22, L_D), ("daily_raw", rawY[P22], L_D), ("weekly_volscaled", Yw[P22], L_W)):
        res["ep_periods"][lab] = {}
        for pn, (a, b) in PERIODS.items():
            Xw = trim_panel(Yp.loc[a:b])
            rec = ep_test(Xw.values, L, B_BLOCK, RNG, mkt_idx=list(Xw.columns).index("SPY"))
            rec["assets_missing"] = [c for c in P22 if c not in Xw.columns]
            rec["share_mkt"] = rec["xfit_mkt"] / rec["anti_fro2_xfit"] if rec["anti_fro2_xfit"] != 0 else None
            res["ep_periods"][lab][pn] = {k: (r4(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}
            NV["ep_period_tests"] += 1
    Xb = trim_panel(Y.loc["2015-01-01":"2026-12-31"])
    rec = ep_test(Xb.values, L_D, B_BLOCK, RNG, mkt_idx=list(Xb.columns).index("SPY"))
    res["ep_periods"]["daily_volscaled_btc_2015_2026"] = {k: (r4(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}
    NV["ep_period_tests"] += 1
    for lab, v in res["ep_periods"].items():
        if isinstance(v, dict) and "valid_2008_2026" in v:
            for pn, r in v.items():
                log(lab, pn, "N", r["N"], "T", r["T"], "a2xfit", r["anti_fro2_xfit"], "z_trb", r["z_trb"],
                    "z_g", r["z_gauss"], "sqrtEP/2 ann", r4(r["sqrt_EP_half"] * np.sqrt(252 if 'daily' in lab else 52), 2),
                    "share_mkt", r4(r.get("share_mkt"), 2))
    log("btc 2015-2026", res["ep_periods"]["daily_volscaled_btc_2015_2026"])

    # artifact demonstration: Yahoo UTC-day BTC (closes 3-4h after the US close)
    Yutc = Y.copy()
    ru = D["R_btc_utc"]
    s2u = ewma_var(ru.to_frame("BTC"))["BTC"]
    Yutc["BTC"] = ru / np.sqrt(s2u)
    Xu = trim_panel(Yutc.loc["2015-01-01":"2026-12-31"])
    recu = ep_test(Xu.values, L_D, B_BLOCK, RNG)
    res["artifact_btc_utc"] = {"ep_2015_2026_btc_utc": {k: r4(recu[k], 5) for k in ("anti_fro2_xfit", "z_trb", "N", "T")},
                               "ep_2015_2026_btc16": {k: res["ep_periods"]["daily_volscaled_btc_2015_2026"][k]
                                                      for k in ("anti_fro2_xfit", "z_trb", "N", "T")},
                               "lead_btc_to_spy_utc": lead_reg(Yutc.loc["2015":, "SPY"], Yutc.loc["2015":, "BTC"]),
                               "lead_btc_to_spy_16ny": lead_reg(Y.loc["2015":, "SPY"], Y.loc["2015":, "BTC"]),
                               "lead_spy_to_btc_utc": lead_reg(Yutc.loc["2015":, "BTC"], Yutc.loc["2015":, "SPY"]),
                               "lead_spy_to_btc_16ny": lead_reg(Y.loc["2015":, "BTC"], Y.loc["2015":, "SPY"])}
    NV["artifact_demos"] += 1
    log("artifact", res["artifact_btc_utc"])

    # ------------------------------------------------------------------ (2) modes: who leads whom
    log("modes")
    res["modes"] = {"valid_2008_2026_P22": modes(Y22.loc["2008-01-01":], 500, RNG),
                    "2015_2026_P22_BTC": modes(Y.loc["2015-01-01":], 500, RNG),
                    "design_2004_2007": modes(Y22.loc["2004-01-01":"2007-12-31"], 500, RNG),
                    "weekly_valid_2008_2026": modes(Yw[P22].loc["2008-01-01":], 500, RNG, L=L_W)}
    for k, v in res["modes"].items():
        log(k, "s1", r4(v["s1"]), "p_s1", v["p_s1"], "share_top", r4(v["share_top_plane"], 3),
            "|t|>3 pairs", v["n_pairs_abs_t_gt_3"], "/", v["n_pairs"])
        log("   top pairs", v["top_pairs"][:6])
        log("   leader/follower top plane", v["planes"][0]["leader_top"], v["planes"][0]["follower_top"])

    # ------------------------------------------------------------------ (2b) tradable antisymmetric strategy
    log("rolling strategies")
    strat = {}
    pnl_store = {}
    wd_store = {}
    specs = {"anti_d504": (Y22, S[P22], OOe[P22], W_D, REFIT, "d"),
             "anti_d1260": (Y22, S[P22], OOe[P22], W_D_LONG, REFIT, "d"),
             "anti_d504_btc": (Y.loc["2014-09-01":], S.loc["2014-09-01":], OOe.loc["2014-09-01":], W_D, REFIT, "d"),
             "anti_d504_raw": (rawY[P22], S[P22] * 0 + 1.0, OOe[P22], W_D, REFIT, "d"),
             "anti_w104": (Yw[P22], Sw[P22], None, W_W, REFIT_W, "w"),
             "anti_w260": (Yw[P22], Sw[P22], None, W_W_LONG, REFIT_W, "w")}
    for name, (Yx, Sx, OOx, win, rft, fq) in specs.items():
        ppy = core.PPY[fq]
        Wd, plac, shuf, info = rolling_weights(Yx, win, rft, ppy, rng=RNG)
        wd_store[name] = Wd
        NV["strategies"] += 1
        NV["baselines"] += 3
        NV["placebos"] += 2
        modes_exec = ["skip0", "skip1"] + (["open"] if OOx is not None else [])
        rec = {"window": win, "freq": fq, "n_refits": int(len(info)),
               "mean_N": r4(info["N"].mean(), 1) if len(info) else None}
        for part in ("anti", "sym", "diag", "full"):
            rec[part] = {}
            for me in modes_exec:
                ev = evaluate(Wd[part], Yx, Sx, OOx, me, fq)
                pnl_store[(name, part, me)] = ev
                rec[part][me] = summarize(ev, fq)
        # placebos (skip 0 gross): Sharpe of random antisymmetric and shuffled-training strategies, validation
        pv = plac.loc["2008-01-01":].dropna(how="all")
        sv = shuf.loc["2008-01-01":].dropna(how="all")
        srp = (pv.mean() / pv.std() * np.sqrt(ppy)).values
        srs = (sv.mean() / sv.std() * np.sqrt(ppy)).values
        rec["placebo_random_anti_valid"] = {"mean_sr": r4(np.nanmean(srp), 3), "sd_sr": r4(np.nanstd(srp), 3),
                                            "q95": r4(np.nanquantile(srp, 0.95), 3), "n": int(len(srp))}
        rec["placebo_shuffled_train_valid"] = {"mean_sr": r4(np.nanmean(srs), 3), "sd_sr": r4(np.nanstd(srs), 3),
                                               "q95": r4(np.nanquantile(srs, 0.95), 3), "n": int(len(srs))}
        sr_main = rec["anti"]["skip0"].get("valid_2008_2026", {}).get("sharpe_gross")
        if sr_main is not None:
            rec["placebo_rank_of_skip0_sr"] = r4(float((srp < sr_main).mean()), 3)
        # incremental alpha over lower-order baselines
        inc = {}
        for me in modes_exec:
            if fq == "d":
                sk = {"skip0": 0, "skip1": 1, "open": 0}[me]
                base = {"diag": pnl_store[(name, "diag", me)]["gross"], "sym": pnl_store[(name, "sym", me)]["gross"],
                        "tsmom": tsmom_returns(Re[list(Yx.columns)] if name != "anti_d504_raw" else Re[P22],
                                               S[list(Yx.columns)] if name != "anti_d504_raw" else S[P22], sk)}
                y = pnl_store[(name, "anti", me)]["gross"].loc["2008-01-01":]
                inc[me] = incremental(y, base, fq)
        rec["incremental_alpha_valid_vs_FF7_diag_sym_tsmom"] = inc
        rec["info_first"] = str(info["date"].min().date()) if len(info) else None
        strat[name] = rec
        a = rec["anti"]
        log(name, "anti skip0 valid:", a["skip0"].get("valid_2008_2026", {}).get("sharpe_gross"),
            "open:", a.get("open", {}).get("valid_2008_2026", {}).get("sharpe_gross"),
            "skip1:", a["skip1"].get("valid_2008_2026", {}).get("sharpe_gross"),
            "| net tier skip0/open/skip1:", a["skip0"].get("valid_2008_2026", {}).get("sharpe_net_tier"),
            a.get("open", {}).get("valid_2008_2026", {}).get("sharpe_net_tier"),
            a["skip1"].get("valid_2008_2026", {}).get("sharpe_net_tier"),
            "| BE bp skip0:", a["skip0"].get("valid_2008_2026", {}).get("breakeven_bps"),
            "| placebo", rec["placebo_random_anti_valid"])
    res["strategy"] = strat

    # ------------------------------------------------------------------ identity: realized SR vs sqrt(EP/2)
    log("identity comparison")
    ev0 = pnl_store[("anti_d504", "anti", "skip0")]
    rows = []
    for b, recb in blk["daily_volscaled"].items():
        a, z = b.split("-")
        if int(a) < 2006:
            continue
        a2 = recb["anti_fro2_xfit"]
        N = recb["N"]
        x = ev0.loc[f"{a}-01-01":f"{z}-12-31", "gross"]
        Xw = trim_panel(Y22.loc[f"{a}-01-01":f"{z}-12-31"])
        assert Xw.shape[1] == N
        io = identity_oddeven(Xw.values)
        rows.append({"block": b, "N": N, "a2_xfit": a2, "P1_sqrtEPhalf": float(np.sign(a2) * np.sqrt(abs(a2))),
                     "P2_gauss_oos_Ttrain504": float(a2 / np.sqrt(max(a2, 0) + N * (N - 1) / (2 * (W_D - 1)))),
                     "realized_rolling_sr_daily": sr_daily(x),
                     "inwindow_oddeven_sr_daily": io["sr_oos_daily"],
                     "P2_gauss_oos_oddeven": float(a2 / np.sqrt(max(a2, 0) + N * (N - 1) / (2 * io["n_train"])))})
    idf = pd.DataFrame(rows).set_index("block")
    res["identity"] = {"table": {k: {kk: r4(vv, 4) for kk, vv in v.items()} for k, v in idf.to_dict("index").items()},
                       "corr_P1_vs_rolling": r4(idf["P1_sqrtEPhalf"].corr(idf["realized_rolling_sr_daily"]), 3),
                       "corr_P2_vs_rolling": r4(idf["P2_gauss_oos_Ttrain504"].corr(idf["realized_rolling_sr_daily"]), 3),
                       "corr_P2oe_vs_oddeven": r4(idf["P2_gauss_oos_oddeven"].corr(idf["inwindow_oddeven_sr_daily"]), 3),
                       "mean_P1": r4(idf["P1_sqrtEPhalf"].mean()), "mean_P2_T504": r4(idf["P2_gauss_oos_Ttrain504"].mean()),
                       "mean_realized_rolling": r4(idf["realized_rolling_sr_daily"].mean()),
                       "mean_P2_oddeven": r4(idf["P2_gauss_oos_oddeven"].mean()),
                       "mean_realized_oddeven": r4(idf["inwindow_oddeven_sr_daily"].mean())}
    log("identity", {k: v for k, v in res["identity"].items() if k != "table"})

    # ------------------------------------------------------------------ (2c) where does the skip-0 alpha live?
    log("decomposition / attribution")
    ONe = D["ON"].sub(rf, axis=0)
    PER2 = SPERIODS
    res["skip0_decomposition_overnight_intraday"] = {
        nm: decompose_on_id(wd_store[nm]["anti"], specs[nm][1], D["ON"], D["ID"], PER2)
        for nm in ("anti_d504", "anti_d1260", "anti_d504_btc")}
    res["skip0_attribution_anti_d504_valid"] = asset_attribution(wd_store["anti_d504"]["anti"], Y22, S[P22])
    log("decomp", res["skip0_decomposition_overnight_intraday"]["anti_d504"])
    log("attribution", list(res["skip0_attribution_anti_d504_valid"].items())[:8])

    log("dominant-mode trade: SPY -> EEM/FXI next-day reversal")
    tg = ["EEM", "FXI"]
    Wem = em_mode_weights(Y, Y["SPY"], tg)
    em = {"definition": "w_EEM = w_FXI = -y_SPY,t (vol-scaled SPY excess return at close t) x 0.1/sqrt(252)/sqrt(2); "
                        "raw position w/s_i,t+1; zero estimated parameters; mode chosen from the 2008-2026 antisymmetric "
                        "structure (validation-period selection!) but pre-dated by Levy-Lieberman (2013)"}
    for me in ("skip0", "skip1", "open"):
        ev = evaluate(Wem, Y[tg], S[tg], OOe[tg], me)
        pnl_store[("em", me)] = ev
        em[me] = summarize(ev, "d", PER2)
    evo = overnight_only(Wem, S[tg], ONe)
    pnl_store[("em", "overnight")] = evo
    em["overnight_only_MOC_to_MOO"] = summarize(evo, "d", PER2)
    em["decomposition_c2c"] = decompose_on_id(Wem, S[tg], D["ON"], D["ID"], PER2)
    NV["strategies"] += 2
    for tg2 in (["EFA", "EWJ"], ["EEM"], ["FXI"]):
        W2 = em_mode_weights(Y, Y["SPY"], tg2)
        em["overnight_only_" + "_".join(tg2)] = summarize(overnight_only(W2, S[tg2], ONe), "d", PER2)
        NV["strategies"] += 1
    # placebo: the same trade with the SPY signal from a random other day (circular shift of 50..3000 days)
    srs = []
    sig = Y["SPY"]
    for b in range(40):
        k = int(RNG.integers(50, 3000))
        sh = pd.Series(np.roll(sig.values, k), index=sig.index).where(sig.notna())
        e_ = overnight_only(em_mode_weights(Y, sh, tg), S[tg], ONe).loc["2008-01-01":]
        srs.append(e_["gross"].mean() / e_["gross"].std() * np.sqrt(252))
    em["placebo_shifted_signal_overnight_valid"] = {"mean_sr": r4(np.mean(srs), 3), "sd_sr": r4(np.std(srs), 3),
                                                    "q95": r4(np.quantile(srs, 0.95), 3), "n": len(srs)}
    NV["placebos"] += 1
    # incremental alpha of the EM overnight trade over its lower-order baselines (same MOC->MOO execution):
    # (i) own-asset overnight reversal w_i = -y_i,t (diagonal term; y_EEM,t co-moves with y_SPY,t in US hours),
    # (ii) unconditional long overnight holding of EEM/FXI at constant vol (overnight drift)
    Wown = pd.concat([em_mode_weights(Y, Y[t_], [t_]) / np.sqrt(len(tg)) for t_ in tg], axis=1)
    evown = overnight_only(Wown, S[tg], ONe)
    Wdrift = pd.DataFrame(0.10 / np.sqrt(252) / np.sqrt(len(tg)), index=Y.index, columns=tg).where(Y[tg].notna(), 0.0)
    evdrift = overnight_only(Wdrift, S[tg], ONe)
    em["incremental_overnight"] = {}
    for lab_, (a_, b_) in (("valid_2008_2026", ("2008-01-01", "2026-12-31")), ("2015_2026", ("2015-01-01", "2026-12-31"))):
        yv = evo["gross"].loc[a_:b_]
        em["incremental_overnight"][lab_] = {
            "vs_FF7": incremental(yv, {}),
            "vs_FF7_ownrev_drift": incremental(yv, {"own_rev": evown["gross"], "drift": evdrift["gross"]}),
            "corr_em_vs_ownrev": r4(pd.concat([yv, evown["gross"]], axis=1, join="inner").corr().iloc[0, 1], 3)}
    em["own_reversal_overnight"] = summarize(evown, "d", PER2)
    NV["baselines"] += 2
    log("EM incremental", em["incremental_overnight"])
    v_ = em["overnight_only_MOC_to_MOO"].get("valid_2008_2026", {})
    log("EM mode overnight-only valid: SRg", v_.get("sharpe_gross"), "t", v_.get("t_nw_gross"), "net tier",
        v_.get("sharpe_net_tier"), "BE", v_.get("breakeven_bps"), "| placebo", em["placebo_shifted_signal_overnight_valid"])
    for me in ("skip0", "open", "skip1"):
        v_ = em[me].get("valid_2008_2026", {})
        log("EM mode", me, "SRg", v_.get("sharpe_gross"), "t", v_.get("t_nw_gross"), "net", v_.get("sharpe_net_tier"),
            "BE", v_.get("breakeven_bps"))

    log("hourly pre-close check (exploratory, 2024-02 .. 2026-12)")
    try:
        H = hourly_close_panel()
        r15, c16 = preclose_signal(H, Re.index)
        y15 = r15.sub(rf, axis=0) / S[P22]
        hp = ("2024-02-06", "2026-12-29")
        hm = {"assets_with_hourly": [c for c in P22 if r15[c].loc[hp[0]:hp[1]].notna().sum() > 400],
              "corr_y15_vs_yclose_SPY": r4(pd.concat([y15["SPY"], Y["SPY"]], axis=1).loc[hp[0]:hp[1]].corr().iloc[0, 1], 3),
              "check_hourly_1600_vs_daily_close_ret_corr_SPY":
                  r4(pd.concat([c16["SPY"].pct_change(), Re["SPY"]], axis=1).loc[hp[0]:hp[1]].corr().iloc[0, 1], 4)}
        for lab, sg in (("close_signal_theoretical", Y["SPY"]), ("preclose_1530_signal_MOC", y15["SPY"])):
            Wx = em_mode_weights(Y, sg, tg)
            evc = evaluate(Wx, Y[tg], S[tg], None, "skip0").loc[hp[0]:hp[1]]
            evn = overnight_only(Wx, S[tg], ONe).loc[hp[0]:hp[1]]
            hm["em_" + lab] = {"c2c_sr": r4(evc["gross"].mean() / evc["gross"].std() * np.sqrt(252), 3),
                               "c2c_t": r4(nw_t(evc["gross"].values), 2),
                               "overnight_sr": r4(evn["gross"].mean() / evn["gross"].std() * np.sqrt(252), 3),
                               "overnight_t": r4(nw_t(evn["gross"].values), 2),
                               "overnight_net_tier_sr": r4(evn["net_tier"].mean() / evn["net_tier"].std() * np.sqrt(252), 3),
                               "n": int(len(evn))}
        Ysig = Y22.copy()
        Ysig.loc[hp[0]:hp[1]] = y15.loc[hp[0]:hp[1], P22].values
        Wsig, _, _, _ = rolling_weights(Y22, W_D, REFIT, 252, parts=("anti",), n_plac=0, n_shuf=0, rng=RNG, Ysig=Ysig)
        e_sig = evaluate(Wsig["anti"], Y22, S[P22], None, "skip0").loc[hp[0]:hp[1]]
        e_cl = pnl_store[("anti_d504", "anti", "skip0")].loc[hp[0]:hp[1]]
        hm["anti_d504_c2c"] = {"close_signal_sr": r4(e_cl["gross"].mean() / e_cl["gross"].std() * np.sqrt(252), 3),
                               "close_signal_t": r4(nw_t(e_cl["gross"].values), 2),
                               "preclose_signal_sr": r4(e_sig["gross"].mean() / e_sig["gross"].std() * np.sqrt(252), 3),
                               "preclose_signal_t": r4(nw_t(e_sig["gross"].values), 2),
                               "preclose_net_tier_sr": r4(e_sig["net_tier"].mean() / e_sig["net_tier"].std() * np.sqrt(252), 3),
                               "preclose_breakeven_bps": r4(e_sig["gross"].mean() / e_sig["to"].mean() * 1e4, 2),
                               "n": int(len(e_sig))}
        NV["strategies"] += 2
        res["hourly_preclose_check"] = hm
        log("hourly", hm)
    except Exception as e:  # noqa: BLE001
        res["hourly_preclose_check"] = {"error": repr(e)}
        log("hourly check failed", repr(e))
    res["em_mode_trade"] = em

    # cost-aware variant (tried after seeing the whitened strategy's turnover): antisymmetric part of the lag-1
    # CORRELATION matrix, no whitening (no leverage on near-collinear spreads); with / without SHY
    cav = {}
    for lab, drop in (("corr_anti_P22", ()), ("corr_anti_exSHY", ("SHY",))):
        Wc = corr_anti_weights(Y22, W_D, REFIT, drop)
        cav[lab] = {me: summarize(evaluate(Wc, Y22, S[P22], OOe[P22], me), "d") for me in ("skip0", "skip1", "open")}
        cav[lab]["overnight_only_MOC_to_MOO"] = summarize(overnight_only(Wc, S[P22], ONe), "d")
        cav[lab]["attribution_skip0_valid"] = asset_attribution(Wc, Y22, S[P22])
        NV["strategies"] += 1
        v_ = cav[lab]["skip0"].get("valid_2008_2026", {})
        log(lab, "skip0 valid SRg", v_.get("sharpe_gross"), "BE", v_.get("breakeven_bps"), "net", v_.get("sharpe_net_tier"))
    res["cost_aware_variants"] = cav

    # ------------------------------------------------------------------ (3) known results
    log("pair tests / HTV")
    res["pair_tests_daily"] = pair_tests(Y, "d")
    res["pair_tests_weekly"] = pair_tests(Yw, "w")
    res["htv_monthly"] = htv_monthly(Re, rf)
    res["btc_spy_monthly_robustness"] = btc_spy_robust(Re, rf, Yw)
    NV["htv_tests"] += 12
    log("BTC->SPY robustness", res["btc_spy_monthly_robustness"])
    for k, v in res["pair_tests_daily"].items():
        log("D", k[:40], {p: (r.get("b"), r.get("t")) for p, r in v.items()})
    for k, v in res["htv_monthly"].items():
        log("HTV", k, {p: (r.get("b"), r.get("t")) for p, r in v.items()})

    # industry context from V3 (decade-window EP of 12 VW industries, raw and vol-scaled)
    try:
        v3 = json.loads((core.RESULTS / "V3_verify_thermometer_identity.json").read_text())
        ctx = {}
        for dec in ("1990s", "2000s", "2010s", "2020s"):
            r_ = v3["a_ep_replication"]["decades"]["vw12"].get(dec, {})
            rv = v3["a_ep_replication"]["volscaled_decades"]["vw12"].get(dec, {})
            ctx[dec] = {"raw_xfit": r_.get("xfit_half"), "raw_z": r_.get("z_signflip"), "vs_xfit": rv.get("xfit_half"),
                        "vs_z": rv.get("z_signflip"), "N": r_.get("N"),
                        "per_pair_vs": (rv.get("xfit_half") / (r_.get("N") * (r_.get("N") - 1) / 2)) if rv.get("xfit_half") is not None and r_.get("N") else None}
        res["industry_context_V3_vw12_decades"] = ctx
    except Exception as e:  # noqa: BLE001
        res["industry_context_V3_vw12_decades"] = str(e)

    # ------------------------------------------------------------------ figures
    log("figures")
    fig, ax = plt.subplots(3, 1, figsize=(11, 11), sharex=True)
    for a_, df, lab in ((ax[0], ep_d, "daily, vol-scaled P22"), (ax[0], ep_d_btc, "daily, vol-scaled P22+BTC16"),
                        (ax[1], ep_d_raw, "daily, raw P22"), (ax[2], ep_w, "weekly 104w, vol-scaled P22"),
                        (ax[2], ep_w5, "weekly 260w, vol-scaled P22")):
        a_.plot(df.index, df["anti_fro2_xfit"], label=lab)
        a_.fill_between(df.index, df["null_mean"] - 1.96 * df["null_sd"], df["null_mean"] + 1.96 * df["null_sd"],
                        alpha=0.15)
    for a_ in ax:
        a_.axhline(0, color="k", lw=0.6)
        a_.axvline(pd.Timestamp("2008-01-01"), color="grey", ls="--", lw=0.8)
        a_.legend(fontsize=8)
        a_.set_ylabel("cross-fitted ||A||_F^2")
    ax[0].set_title("N12 cross-asset EP thermometer (rolling windows; shaded = 95% time-reversal null)")
    fig.tight_layout()
    fig.savefig(FIG / "fig_N12_ep_rolling.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for me, c in (("skip0", "C0"), ("open", "C1"), ("skip1", "C2")):
        ev = pnl_store[("anti_d504", "anti", me)]
        ax[0].plot((ev["gross"]).cumsum(), color=c, ls="--", lw=0.8, label=f"{me} gross")
        ax[0].plot((ev["net_tier"]).cumsum(), color=c, lw=1.2, label=f"{me} net (tiered costs)")
    ax[0].axvline(pd.Timestamp("2008-01-01"), color="grey", ls="--", lw=0.8)
    ax[0].legend(fontsize=7)
    ax[0].set_title("Antisymmetric strategy (504d, vol-scaled P22), cum. return")
    ax[1].scatter(idf["P1_sqrtEPhalf"] * np.sqrt(252), idf["realized_rolling_sr_daily"] * np.sqrt(252), label="P1 = sqrt(EP/2)")
    ax[1].scatter(idf["P2_gauss_oos_Ttrain504"] * np.sqrt(252), idf["realized_rolling_sr_daily"] * np.sqrt(252), label="P2 Gaussian OOS (T=504)")
    lim = [-3, 5]
    ax[1].plot(lim, lim, "k--", lw=0.6)
    ax[1].set_xlabel("predicted annualised Sharpe (per 2-year block)")
    ax[1].set_ylabel("realised rolling skip-0 Sharpe")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_N12_strategy_identity.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 1, figsize=(11, 4.5))
    for key, lab, c in ((("em", "skip0"), "close-to-close (theoretical)", "C0"), (("em", "overnight"), "MOC -> MOO overnight", "C1"),
                        (("em", "open"), "next open -> open", "C2"), (("em", "skip1"), "next close (skip 1)", "C3")):
        ev = pnl_store[key]
        ax.plot(ev["gross"].cumsum(), color=c, ls="--", lw=0.8, label=lab + " gross")
        ax.plot(ev["net_tier"].cumsum(), color=c, lw=1.2, label=lab + " net")
    ax.axvline(pd.Timestamp("2008-01-01"), color="grey", ls="--", lw=0.8)
    ax.axvline(pd.Timestamp("2014-01-01"), color="grey", ls=":", lw=0.8)
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("Dominant mode: short EEM+FXI after US up-days (signal -y_SPY,t), 10%/yr vol scale")
    fig.tight_layout()
    fig.savefig(FIG / "fig_N12_em_mode.png", dpi=110)
    plt.close(fig)

    m0 = res["modes"]["valid_2008_2026_P22"]
    fig, ax = plt.subplots(1, 1, figsize=(11, 4))
    cols = m0["assets"]
    xx = np.arange(len(cols))
    ax.bar(xx - 0.2, [m0["planes"][0]["leader_corr_loadings"][c] for c in cols], 0.4, label="leader factor")
    ax.bar(xx + 0.2, [m0["planes"][0]["follower_corr_loadings"][c] for c in cols], 0.4, label="follower factor")
    ax.set_xticks(xx)
    ax.set_xticklabels(cols, rotation=60)
    ax.set_ylabel("corr(asset, factor)")
    ax.set_title(f"Top antisymmetric plane 2008-2026 (s1={m0['s1']:.3f}, null q95={m0['s1_null_q95']:.3f}, p={m0['p_s1']:.3f})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "fig_N12_modes.png", dpi=110)
    plt.close(fig)

    res["n_variants_tried"] = NV
    res["n_variants_total"] = int(sum(NV.values()))
    res["runtime_sec"] = round(time.time() - T0, 1)
    core.save_json(res, NAME)
    log("saved", NV)


if __name__ == "__main__":
    main()
