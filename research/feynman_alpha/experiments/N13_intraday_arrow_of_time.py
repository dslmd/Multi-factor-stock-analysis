#!/usr/bin/env python3
"""N13 -- WHERE DID THE ARROW OF TIME GO?  Entropy production (EP) of intraday returns vs time resolution.

Physics.  For a stationary Gaussian vector process x_t whiten z = C0^{-1/2} x and form the lag-1 matrix
K = E[z_t z_{t-1}'].  Detailed balance <=> K symmetric.  Entropy production per step (KL between the forward and
the time-reversed two-time law) EP = 2||A||_F^2 + O(K^3), A = (K - K')/2; the beta-neutral lead-lag Sharpe bound
per step is SR*_anti = ||A||_F = sqrt(EP/2).  Daily industry EP vanished after 2000 (rounds 1-2).  Physics expects
irreversibility to survive in the 'UV': a lead-lag with a microscopic delay delta, sampled at tau >> delta, gives
||A|| ~ delta/tau (or ~ sqrt(delta/tau) in stiff, arbitrage-bound spread directions), so EP per step decays as a
power of tau and its significance decays even faster.  Where is detailed balance restored?

Design (hyper-parameters fixed a priori; nothing tuned on outcomes):
 * Data: Yahoo 5-minute bars, 57 full sessions 2026-10-06..2026-12-29 (2 half-days and today's partial session
   dropped) and 1-hour bars, 721 full sessions 2024-02-02..2026-12-29; regular hours only.  Bars are labelled by
   START time; bar k's return = log(C_k / C_{k-1}), first bar log(C_0 / O_0): the overnight gap is EXCLUDED and
   lag-1 pairs never cross the night.  Daily: y3_daily close-to-close 2018-06-20..2026-12-29 (and the hourly span).
 * Resolutions: 5, 10, 15, 30, 60 min (from 5m bars); 1h, 2h (2h/2h/2.5h), half-day (3h/3.5h), 1 day open->close
   (from hourly bars); 1 day close->close (daily bars).
 * Vol scaling: per-asset time-of-day RMS (5m resolution: smoothed over +-1 slot, opening slot separate) x a common
   past-only EWMA level (half-life one session of bars; lambda = 0.94 for daily panels); |y| clipped at 8.
 * EP estimator: unbiased leave-one-block-out U-statistic of ||A||^2 from per-session antisymmetric lag sums
   (sessions are independent blocks because pairs never cross the night; months for daily panels); odd/even block
   split as a second estimator.  Nulls: (i) block time-reversal = sign flips of per-block antisymmetric sums
   (B = 10000); (ii) circular session-shift surrogates (each asset's series rotated by an independent random number
   of whole sessions, B = 300).
 * Systems: core21 = SPY QQQ IWM + 11 SPDRs + AAPL MSFT NVDA AMZN META GOOGL TSLA, plus subsystems for the
   decomposition; TQQQ (99.5% spanned by QQQ) and ES=F (99.8% by SPY) only in dedicated systems.
 * Thermometer: leave-one-block-out and odd/even cross-validated Sharpe of the antisymmetric strategy
   w_t = C0^-1/2 A C0^-1/2 y_t vs P1 = sqrt(U) (oracle) and P2 = U / sqrt(U + N(N-1)/(2 n_train)) (finite training).
 * Tradability: real-time, past-only backtests: expanding window (>= 15 sessions, refit daily) on 5m-derived bars;
   rolling 120 sessions on hourly bars; rolling 504 days (refit monthly) on daily bars.  Executions: at the bar close
   (theoretical: last trade), at the NEXT bar's first trade (open-to-open: realistic), one-bar skip.  One-way costs:
   ETFs (SPY QQQ IWM SPDRs) 0.5 / 1 bp, mega-caps 1 / 2 bp (low / high).  Positions flat overnight for intraday.

Run:  cd research/feynman_alpha && nice -n 10 timeout 1800 python3 experiments/N13_intraday_arrow_of_time.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.signal import lfilter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core  # noqa: E402
import diagrams  # noqa: E402

T0 = time.time()
NAME = "N13_intraday_arrow_of_time"
CLEAN = ROOT / "data" / "clean"
CACHE = ROOT / "data" / "cache_N13"
CACHE.mkdir(exist_ok=True)
RESD = ROOT / "results"
SEED = 20261230
RNG = np.random.default_rng(SEED)
B_FLIP = 10000
B_SHIFT = 300
N_RAND_PLACEBO = 200
CLIP = 8.0
TODAY = pd.Timestamp("2026-12-30").date()

IDX3 = ["SPY", "QQQ", "IWM"]
SPDR = ["XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU", "XLRE", "XLC"]
MEGA = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA"]
CORE = IDX3 + SPDR + MEGA
EXTRA = ["TQQQ", "ES=F"]
COST_LO = {**{a: 0.5 for a in IDX3 + SPDR}, **{a: 1.0 for a in MEGA}, "TQQQ": 1.0, "ES=F": 0.25}
COST_HI = {**{a: 1.0 for a in IDX3 + SPDR}, **{a: 2.0 for a in MEGA}, "TQQQ": 3.0, "ES=F": 0.5}

SYSTEMS = {
    "core21": CORE,
    "idx3": IDX3,
    "spdr11": SPDR,
    "spy+spdr11": ["SPY"] + SPDR,
    "mega7": MEGA,
    "qqq+mega7": ["QQQ"] + MEGA,
    "xlk+aapl_msft_nvda": ["XLK", "AAPL", "MSFT", "NVDA"],
    "spdr11+mega7": SPDR + MEGA,
    "core21+TQQQ": CORE + ["TQQQ"],
    "qqq_tqqq": ["QQQ", "TQQQ"],
    "spy_es": ["SPY", "ES=F"],
    "core21+ES": CORE + ["ES=F"],
}
NVAR = {"ep_tests_resolution_x_system": 0, "ep_robustness_variants": 0, "cv_identity_points": 0,
        "realtime_strategies": 0, "placebos": 0, "pairwise_leadlag_tables": 0}


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


# ============================================================================ linear algebra helpers
def inv_sqrt(C):
    w, V = np.linalg.eigh(C)
    return (V * np.clip(w, 1e-14, None) ** -0.5) @ V.T


def sqrtm_sym(C):
    w, V = np.linalg.eigh(C)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def anti(K):
    return 0.5 * (K - np.swapaxes(K, -1, -2))


def fro(A, B=None):
    return float((A * (A if B is None else B)).sum())


def group_sum(X, g, ng):
    """Sum rows of X by sorted (non-decreasing) integer group ids g -> (ng, ...)."""
    out = np.zeros((ng,) + X.shape[1:])
    if len(g) == 0:
        return out
    starts = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    out[g[starts]] = np.add.reduceat(X, starts, axis=0)
    return out


# ============================================================================ data
def load_bars(kind: str):
    """Full regular sessions as (D, K, N) arrays of close and open prices (bars labelled by start time)."""
    C = pd.read_parquet(CLEAN / f"y3_{kind}_close.parquet")
    O = pd.read_parquet(CLEAN / f"y3_{kind}_open.parquet")
    cols = [c for c in CORE + EXTRA if c in C.columns]
    if kind == "hourly":
        cols = [c for c in cols if c != "ES=F"]  # ES hourly bars are stamped on the hour: misaligned with :30 bars
    C, O = C[cols], O[cols]
    K, step = (78, 5) if kind == "5m" else (7, 60)
    slots = 570 + step * np.arange(K)
    mins = np.asarray(C.index.hour * 60 + C.index.minute)
    reg = np.isin(mins, slots)
    C, O, mins = C[reg], O[reg], mins[reg]
    dates = np.array(C.index.date)
    days, aC, aO = [], [], []
    spy = cols.index("SPY")
    for d in sorted(set(dates)):
        if d >= TODAY:
            continue
        m = dates == d
        if m.sum() != K or not np.array_equal(mins[m], slots):
            continue
        c, o = C.values[m], O.values[m]
        if np.isnan(c[:, spy]).any():
            continue
        days.append(d)
        aC.append(c)
        aO.append(o)
    aC, aO = np.stack(aC), np.stack(aO)
    nan_rep = {cols[i]: int(np.isnan(aC[:, :, i]).sum()) for i in range(len(cols))}
    # an asset-session with more than 2 missing closes (e.g. the 95-minute hole in six tickers on 2026-11-05) is set
    # entirely missing: forward-filling it would fake a stale price and an artificial lead-lag / arrow of time.
    # Systems containing that asset then drop the session (ep_system drops blocks with any missing value).
    holes = np.isnan(aC).sum(axis=1) > 2                         # (D, N)
    aC[np.repeat(holes[:, None, :], K, axis=1)] = np.nan
    aO[np.repeat(holes[:, None, :], K, axis=1)] = np.nan
    nan_rep = {"missing_closes": nan_rep,
               "asset_sessions_set_missing": {cols[i]: [str(days[d]) for d in np.flatnonzero(holes[:, i])][:12]
                                              for i in range(len(cols)) if holes[:, i].any()}}
    # within-session forward fill of isolated missing closes (counted); opens fall back to the previous close
    for i in range(len(cols)):
        x = pd.DataFrame(aC[:, :, i].T).ffill().values.T
        aC[:, :, i] = x
        o = aO[:, :, i]
        prev = np.concatenate([np.full((len(days), 1), np.nan), x[:, :-1]], axis=1)
        aO[:, :, i] = np.where(np.isfinite(o), o, prev)
    return {"cols": cols, "days": days, "C": aC, "O": aO, "K": K, "step": step, "nan_report": nan_rep}


def intraday_panel(bars, edges, tau_min, label, halflife_days=1.0, smooth=False):
    lC, lO = np.log(bars["C"]), np.log(bars["O"])
    D, K, N = lC.shape
    r = np.empty_like(lC)
    r[:, 0] = lC[:, 0] - lO[:, 0]
    r[:, 1:] = np.diff(lC, axis=1)
    e = np.asarray(edges)
    R = np.add.reduceat(r, e[:-1], axis=1)                      # (D, B, N) bin log returns
    nxt = np.concatenate([lO[:, e[1:-1]], lC[:, -1:]], axis=1)  # first trade of the next bin (close for last bin)
    OO = nxt - lO[:, e[:-1]]                                    # open(b) -> open(b+1) execution returns
    B = len(e) - 1
    T = D * B
    day = np.repeat(np.arange(D), B)
    slot = np.tile(np.arange(B), D)
    t = np.arange(1, T)
    pairs = t[day[1:] == day[:-1]]
    return {"label": label, "kind": "intraday", "cols": bars["cols"], "dates": bars["days"],
            "R": R.reshape(T, N), "OO": OO.reshape(T, N), "B": B, "day": day, "slot": slot, "block": day.copy(),
            "nblock": D, "pairs": pairs, "flatten": True, "tau_min": tau_min, "halflife": halflife_days * B,
            "smooth": smooth, "D": D}


def onid_panel(on: pd.DataFrame, idr: pd.DataFrame, label, tdays: pd.DatetimeIndex):
    """Two bars per session, interleaved [overnight_t, intraday_t]: lag-1 pairs are (on_t -> id_t) = 'open
    transition' and (id_t -> on_{t+1}) = 'close transition' (kept only if t+1 is the next trading day).
    Blocks = calendar months.  Descriptive only."""
    on, idr = on.align(idr, join="inner")
    ok = on.notna().all(axis=1) & idr.notna().all(axis=1)
    on, idr = on[ok], idr[ok]
    T, N = on.shape
    R = np.empty((2 * T, N))
    R[0::2], R[1::2] = on.values, idr.values
    day = np.repeat(np.arange(T), 2)
    mon = on.index.year * 12 + on.index.month
    block = np.repeat(pd.factorize(mon)[0], 2)
    pos = tdays.get_indexer(on.index)
    consec = np.r_[False, np.diff(pos) == 1]                  # session t follows session t-1 without a gap
    t = np.arange(1, 2 * T)
    keep = (t % 2 == 1) | consec[t // 2]                      # odd t: on->id (same session); even t: id_{t-1}->on_t
    return {"label": label, "kind": "onid", "cols": list(on.columns), "dates": list(on.index.date), "R": R, "OO": None,
            "B": 2, "day": day, "slot": np.tile([0, 1], T), "block": block, "nblock": int(block.max() + 1),
            "pairs": t[keep], "flatten": False, "tau_min": 390, "halflife": 2 * np.log(0.5) / np.log(0.94),
            "smooth": False, "D": T}


def daily_panel(R: pd.DataFrame, tau_min, label, flatten):
    """Daily panel: one bar per session, lag-1 pairs across consecutive sessions, blocks = calendar months."""
    R = R.dropna()
    T, N = R.shape
    mon = R.index.year * 12 + R.index.month
    block = pd.factorize(mon)[0]
    return {"label": label, "kind": "daily", "cols": list(R.columns), "dates": list(R.index.date), "R": R.values,
            "OO": None, "B": 1, "day": np.arange(T), "slot": np.zeros(T, int), "block": block,
            "nblock": int(block.max() + 1), "pairs": np.arange(1, T), "flatten": flatten, "tau_min": tau_min,
            "halflife": np.log(0.5) / np.log(0.94), "smooth": False, "D": T}


# ============================================================================ vol scaling
def tod_rms(R, slot, B, smooth, rows=None):
    Rs = R if rows is None else R[rows]
    ss = slot if rows is None else slot[rows]
    v = np.vstack([np.nanmean(Rs[ss == s] ** 2, axis=0) for s in range(B)])
    if smooth and B >= 13:
        vs = v.copy()
        for s in range(1, B):
            vs[s] = v[max(1, s - 1):min(B, s + 2)].mean(0)
        v = vs
    return np.sqrt(v)


def ewma_level(U, core_idx, halflife):
    """Past-only common level h_t: EWMA of the cross-sectional mean square of U over bars < t (init 1)."""
    q = np.nanmean(U[:, core_idx] ** 2, axis=1)
    lam = 0.5 ** (1.0 / halflife)
    h2 = np.empty_like(q)
    h2[0] = 1.0                                   # h2_t = lam h2_{t-1} + (1-lam) q_{t-1}
    if len(q) > 1:
        h2[1:] = lfilter([1 - lam], [1, -lam], q[:-1], zi=np.array([lam]))[0]
    return np.sqrt(h2)


def scale_panel(P):
    """Descriptive (full-sample ToD profile) and real-time (expanding ToD profile) vol scaling."""
    R, slot, B, day = P["R"], P["slot"], P["B"], P["day"]
    cidx = [P["cols"].index(c) for c in CORE]
    s = tod_rms(R, slot, B, P["smooth"])
    U = R / s[slot]
    h = ewma_level(U, cidx, P["halflife"])
    P["Y"] = np.clip(U / h[:, None], -CLIP, CLIP)
    P["clip_frac"] = float((np.abs(U / h[:, None]) > CLIP).mean())
    # real time: ToD profile from sessions < d (sessions < 5 use the first 5 sessions; never traded)
    D = P["D"]
    if P["kind"] in ("intraday", "onid"):
        S = np.empty_like(R)
        sq = np.zeros((B, R.shape[1]))
        cnt = np.zeros((B, R.shape[1]))
        burn = 5
        first = tod_rms(R, slot, B, P["smooth"], rows=day < burn)
        for d in range(D):
            rows = day == d
            if d < burn:
                sd_ = first
            else:
                with np.errstate(invalid="ignore", divide="ignore"):
                    v = np.where(cnt >= burn, sq / np.maximum(cnt, 1), np.nan)   # missing asset-sessions skipped
                if P["smooth"] and B >= 13:
                    vs = v.copy()
                    for k in range(1, B):
                        vs[k] = v[max(1, k - 1):min(B, k + 2)].mean(0)
                    v = vs
                sd_ = np.sqrt(v)
            S[rows] = sd_[slot[rows]]
            x2 = R[rows] ** 2
            okx = np.isfinite(x2)
            sq[slot[rows]] += np.where(okx, x2, 0.0)
            cnt[slot[rows]] += okx
    else:
        # daily: expanding per-asset RMS (first 63 days use the first 63 days; never traded)
        cs = np.cumsum(R ** 2, axis=0)
        n = np.arange(1, len(R) + 1)[:, None]
        prev = np.vstack([np.full((1, R.shape[1]), np.nan), cs[:-1] / n[:-1]])
        prev[:63] = np.mean(R[:63] ** 2, axis=0)
        S = np.sqrt(prev)
    Urt = R / S
    hrt = ewma_level(Urt, cidx, P["halflife"])
    P["Yrt"] = np.clip(Urt / hrt[:, None], -CLIP, CLIP)
    P["scale_rt"] = S * hrt[:, None]
    return P


# ============================================================================ EP engine
def block_sums(Y, pairs, block, nb, pair_mask=None):
    pr = pairs if pair_mask is None else pairs[pair_mask]
    Pm, Qm = np.nan_to_num(Y[pr]), np.nan_to_num(Y[pr - 1])
    Kr = group_sum(Pm[:, :, None] * Qm[:, None, :], block[pr], nb)
    npairs = np.bincount(block[pr], minlength=nb).astype(float)
    Yz = np.nan_to_num(Y)
    S0 = group_sum(Yz[:, :, None] * Yz[:, None, :], block, nb)
    nbars = np.bincount(block, minlength=nb).astype(float)
    return {"Kr": Kr, "S0": S0, "npairs": npairs, "nbars": nbars}


def ustat(a, npr):
    den = npr.sum() ** 2 - (npr ** 2).sum()
    S = a.sum(0)
    return (fro(S) - float((a * a).sum())) / den


def ep_system(P, BS, names, signs, mkt=None, want_null=True):
    cols = P["cols"]
    idx = [cols.index(c) for c in names]
    N = len(idx)
    Kr = BS["Kr"][:, idx][:, :, idx]
    S0 = BS["S0"][:, idx][:, :, idx]
    npr, nbar = BS["npairs"].copy(), BS["nbars"]
    # blocks with missing data for any asset of the system are dropped
    Yv = P["R"][:, idx]
    okb = np.ones(P["nblock"], bool)
    bad = ~np.isfinite(Yv).all(1)
    if bad.any():
        okb[np.unique(P["block"][bad])] = False
    Kr, S0, npr, nbar = Kr[okb], S0[okb], npr[okb], nbar[okb]
    sg = signs[:, okb]
    nb = int(okb.sum())
    C0 = S0.sum(0) / nbar.sum()
    W = inv_sqrt(C0)
    a = np.einsum("ij,bjk,kl->bil", W, anti(Kr), W)
    n = npr.sum()
    den = n ** 2 - (npr ** 2).sum()
    U = ustat(a, npr)
    S = a.sum(0)
    out = {"system": names if len(names) <= 4 else f"{len(names)} assets", "N": N, "n_pairs": int(n), "n_blocks": nb,
           "U": U, "EP_step": 2 * U, "SR_bound_step": float(np.sign(U) * np.sqrt(abs(U))), "plugin": fro(S) / n ** 2,
           "noise_floor_plugin": N * (N - 1) / (2.0 * n)}
    odd = (np.arange(nb) % 2) == 1
    A1, A2 = a[odd].sum(0) / npr[odd].sum(), a[~odd].sum(0) / npr[~odd].sum()
    out["xfit_split"] = fro(A1, A2)
    iu = np.triu_indices(N, 1)
    av = a[:, iu[0], iu[1]]
    if want_null:
        St = sg @ av
        Us = 2 * ((St ** 2).sum(1) - (av ** 2).sum()) / den
        out["null_sd"] = float(Us.std())
        out["null_q95"] = float(np.quantile(Us, 0.95))
        out["z"] = float((U - Us.mean()) / Us.std())
        out["p"] = float((1 + (Us >= U).sum()) / (len(Us) + 1))
        s1 = (sg[:, odd] @ av[odd]) / npr[odd].sum()
        s2 = (sg[:, ~odd] @ av[~odd]) / npr[~odd].sum()
        xs = 2 * (s1 * s2).sum(1)
        out["z_split"] = float((out["xfit_split"] - xs.mean()) / xs.std())
        out["p_split"] = float((1 + (xs >= out["xfit_split"]).sum()) / (len(xs) + 1))
        out["gauss_sd_split"] = float(np.sqrt(N * (N - 1) / (2.0 * npr[odd].sum() * npr[~odd].sum())))
    # vol-clustering factor kappa^2 = E[v_t v_{t-1}] / E[v]^2, v = |z|^2 / N (whitened with full-sample C0)
    Z = np.nan_to_num(P["Y"][:, idx]) @ W
    v = (Z ** 2).sum(1) / N
    pr = P["pairs"]
    out["kappa2"] = float(np.mean(v[pr] * v[pr - 1]) / np.mean(v) ** 2)
    if mkt is not None and mkt in names:
        e = np.zeros(N)
        e[names.index(mkt)] = 1.0
        u = sqrtm_sym(C0) @ e
        u /= np.linalg.norm(u)
        Pm = np.outer(u, u)
        am = np.einsum("ij,bjk->bik", Pm, a) + np.einsum("bij,jk->bik", a, Pm)
        Um = ustat(am, npr)
        out["U_mkt"] = Um
        out["U_neutral"] = U - Um
        out["mkt_share"] = Um / U if abs(U) > 0 else np.nan
        if want_null:
            avm = am[:, iu[0], iu[1]]
            Sm = sg @ avm
            Ums = 2 * ((Sm ** 2).sum(1) - (avm ** 2).sum()) / den
            out["z_mkt"] = float((Um - Ums.mean()) / Ums.std())
            out["p_mkt"] = float((1 + (Ums >= Um).sum()) / (len(Ums) + 1))
            avn = av - avm
            Sn = sg @ avn
            Uns = 2 * ((Sn ** 2).sum(1) - (avn ** 2).sum()) / den
            out["z_neutral"] = float(((U - Um) - Uns.mean()) / Uns.std())
            out["p_neutral"] = float((1 + (Uns >= U - Um).sum()) / (len(Uns) + 1))
    return out


def ustat_from_Y(Y, pairs, block, nb):
    BS = block_sums(Y, pairs, block, nb)
    C0 = BS["S0"].sum(0) / BS["nbars"].sum()
    W = inv_sqrt(C0)
    a = np.einsum("ij,bjk,kl->bil", W, anti(BS["Kr"]), W)
    return ustat(a, BS["npairs"])


def ustat_sessions(Y, D, B):
    """Fast U-statistic for intraday panels (blocks = sessions of B bars, pairs within sessions)."""
    W = inv_sqrt(Y.T @ Y / len(Y))
    Z3 = (Y @ W).reshape(D, B, -1)
    a = anti(np.matmul(np.swapaxes(Z3[:, 1:], 1, 2), Z3[:, :-1]))
    npr = np.full(D, B - 1.0)
    return ustat(a, npr)


def shift_null(P, names, nsur=B_SHIFT, rng=RNG):
    """Circular session-shift surrogates: rotate each asset (except the first) by an independent random number of
    whole sessions (keeps marginals, ToD seasonality and own dynamics; destroys all cross-asset coupling)."""
    idx = [P["cols"].index(c) for c in names]
    Y = np.nan_to_num(P["Y"][:, idx])
    D, B = P["D"], P["B"]
    fast = P["kind"] == "intraday"
    if fast:                                       # drop sessions with a missing asset (as ep_system does)
        good = np.isfinite(P["R"][:, idx]).reshape(D, B, -1).all(axis=(1, 2))
        Y = Y.reshape(D, B, -1)[good].reshape(-1, len(idx))
        D = int(good.sum())
    f = (lambda X: ustat_sessions(X, D, B)) if fast else (lambda X: ustat_from_Y(X, P["pairs"], P["block"], P["nblock"]))
    U = f(Y)
    Us = np.empty(nsur)
    for b in range(nsur):
        k = rng.integers(1, D, size=len(idx)) * B
        k[0] = 0
        Ys = np.column_stack([np.roll(Y[:, i], k[i]) for i in range(len(idx))])
        Us[b] = f(Ys)
    return {"U": U, "null_mean": float(Us.mean()), "null_sd": float(Us.std()),
            "z": float((U - Us.mean()) / Us.std()), "p": float((1 + (Us >= U).sum()) / (nsur + 1))}


def injection_power(P, deltas_s, nflip=2000, rng=RNG):
    """Positive control: delay the SPY-driven component of every other core21 asset by delta seconds
    (y_i(t) += f beta_i (y_SPY(t-1) - y_SPY(t)), f = delta / tau, no carry-over across the night) and re-measure EP."""
    cols = P["cols"]
    idx = [cols.index(c) for c in CORE]
    Y0 = P["Y"][:, idx].copy()
    m = Y0[:, CORE.index("SPY")]
    beta = np.nanmean(Y0 * m[:, None], axis=0) / np.nanmean(m * m)   # NaN only on dropped asset-sessions
    beta[CORE.index("SPY")] = 0.0
    prev = np.r_[0.0, m[:-1]]
    if P["kind"] == "intraday":
        prev[P["slot"] == 0] = 0.0
    signs = rng.choice(np.array([-1.0, 1.0]), size=(nflip, P["nblock"]))
    out = {}
    for dsec in deltas_s:
        f = dsec / (P["tau_min"] * 60.0)
        Y = Y0 + f * beta[None, :] * (prev - m)[:, None]
        P2 = dict(P)
        Yfull = P["Y"].copy()
        Yfull[:, idx] = Y
        P2["Y"] = Yfull
        BS = block_sums(Yfull, P["pairs"], P["block"], P["nblock"])
        e = ep_system(P2, BS, CORE, signs, mkt="SPY")
        out[str(dsec)] = {"U": e["U"], "z": e["z"], "mkt_share": e.get("mkt_share"), "z_mkt": e.get("z_mkt")}
    return out


# ============================================================================ pairwise lead-lag
def pairwise_leadlag(P, BS, names, tau_sec):
    idx = [P["cols"].index(c) for c in names]
    Yv = P["R"][:, idx]
    okb = np.ones(P["nblock"], bool)
    bad = ~np.isfinite(Yv).all(1)
    if bad.any():
        okb[np.unique(P["block"][bad])] = False
    Kr = BS["Kr"][okb][:, idx][:, :, idx]
    S0 = BS["S0"][okb][:, idx][:, :, idx]
    npr, nbar = BS["npairs"][okb], BS["nbars"][okb]
    C0 = S0.sum(0) / nbar.sum()
    sd = np.sqrt(np.diag(C0))
    rho = C0 / np.outer(sd, sd)
    Lb = Kr / np.outer(sd, sd)
    Db = Lb - np.swapaxes(Lb, 1, 2)                 # Delta_ij > 0  <=>  j leads i
    n = npr.sum()
    Dm = Db.sum(0) / n
    se = np.sqrt(((Db - npr[:, None, None] * Dm) ** 2).sum(0)) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        t = Dm / se
        delta = tau_sec * Dm / rho                  # implied delay (s) of i behind j: tau * Delta / rho
    return {"names": names, "Delta": Dm, "t": t, "rho": rho, "delay_s": delta, "n": int(n)}


# ============================================================================ thermometer (cross-validated OOS)
def cv_sharpe(P, BS, names, scheme):
    idx = [P["cols"].index(c) for c in names]
    N = len(idx)
    Y = np.nan_to_num(P["Y"][:, idx])
    Kr = BS["Kr"][:, idx][:, :, idx]
    S0 = BS["S0"][:, idx][:, :, idx]
    npr, nbar = BS["npairs"], BS["nbars"]
    nb = P["nblock"]
    Ka = anti(Kr)
    if scheme == "lodo":
        folds = [np.array([b]) for b in range(nb) if npr[b] > 0]
    else:
        folds = [np.arange(1, nb, 2), np.arange(0, nb, 2)]
    pblk = P["block"][P["pairs"]]
    pis, pis_rev, ntr = [], [], []
    Ka_tot, S0_tot, n_tot, b_tot = Ka.sum(0), S0.sum(0), npr.sum(), nbar.sum()
    for F in folds:
        C0 = (S0_tot - S0[F].sum(0)) / (b_tot - nbar[F].sum())
        W = inv_sqrt(C0)
        n_tr = n_tot - npr[F].sum()
        A = W @ (Ka_tot - Ka[F].sum(0)) @ W / n_tr
        nA = np.sqrt(fro(A))
        M = W @ A @ W
        tp = P["pairs"][np.isin(pblk, F)]
        pis.append(np.einsum("ti,ij,tj->t", Y[tp], M, Y[tp - 1]) / nA)
        pis_rev.append(np.einsum("ti,ij,tj->t", Y[tp - 1], M, Y[tp]) / nA)
        ntr.append(n_tr)
    pi = np.concatenate(pis)
    pr = np.concatenate(pis_rev)
    return {"scheme": scheme, "sr": float(pi.mean() / pi.std(ddof=1)), "se": float(1 / np.sqrt(len(pi))),
            "sr_reversed_placebo": float(pr.mean() / pr.std(ddof=1)), "n_test": int(len(pi)),
            "n_train": float(np.mean(ntr)), "N": N}


def predictions(U, N, n_train, kappa2):
    noise = N * (N - 1) / (2.0 * n_train)
    up = max(U, 0.0)
    k = np.sqrt(kappa2)
    return {"P1": float(np.sign(U) * np.sqrt(abs(U))), "P2": float(U / np.sqrt(up + noise)),
            "P3": float(U / (k * np.sqrt(up + kappa2 * noise)))}


# ============================================================================ real-time backtest
def realtime_bt(P, names, window=None, min_blocks=15, part="anti", execs=("close", "open", "skip1"),
                placebo=None, rng=None, refit_by="day", use_sig=False, train_slot=None, signal_slots=None):
    """Past-only antisymmetric lead-lag strategy.  Refit at the start of each session (intraday) or month (daily) on
    blocks < current (expanding or rolling `window` blocks).  Position on bar t' from the signal at bar t:
    q = (M y_t) / scale_rt(t') with M = W A W.  placebo: 'random' (random antisymmetric A of equal norm) or
    'staleday' (signal from the same slot of the previous session).  use_sig: signal inputs from P['Ysig'] (e.g. the
    return up to 15:30 for market-on-close execution); bars with NaN signal are not traded."""
    cols = P["cols"]
    idx = [cols.index(c) for c in names]
    N = len(idx)
    Y = np.nan_to_num(P["Yrt"][:, idx])
    Ysig = P["Ysig"][:, idx] if use_sig else None
    S = P["scale_rt"][:, idx]
    R = P["R"][:, idx]
    OO = P["OO"][:, idx] if P["OO"] is not None else None
    day, pairs = P["day"], P["pairs"]
    rb = day if refit_by == "day" else P["block"]
    nrb = int(rb.max() + 1)
    tmask = None if train_slot is None else (P["slot"][pairs] == train_slot)
    BS = block_sums(Y, pairs, rb, nrb, pair_mask=tmask)
    Ka = anti(BS["Kr"])
    cLo = np.array([COST_LO[c] for c in names]) * 1e-4
    cHi = np.array([COST_HI[c] for c in names]) * 1e-4
    T = len(Y)
    mkt_e = None
    if part in ("mkt", "neutral"):
        mkt_e = np.zeros(N)
        mkt_e[names.index("SPY")] = 1.0
    res = {}
    for ex in execs:
        if ex == "open" and OO is None:
            continue
        lag = 2 if ex == "skip1" else 1
        Q = np.zeros((T, N))
        PN = np.zeros(T)
        for k in range(min_blocks, nrb):
            lo = 0 if window is None else max(0, k - window)
            tr = slice(lo, k)
            if BS["npairs"][tr].sum() < 50:
                continue
            C0 = BS["S0"][tr].sum(0) / BS["nbars"][tr].sum()
            W = inv_sqrt(C0)
            A = W @ Ka[tr].sum(0) @ W / BS["npairs"][tr].sum()
            if part in ("mkt", "neutral"):
                u = sqrtm_sym(C0) @ mkt_e
                u /= np.linalg.norm(u)
                Pm = np.outer(u, u)
                Am = Pm @ A + A @ Pm
                A = Am if part == "mkt" else A - Am
            if placebo == "random":
                G = rng.standard_normal((N, N))
                G = anti(G)
                A = G * np.sqrt(fro(A) / fro(G))
            M = W @ A @ W
            tt = np.flatnonzero(rb == k)
            if signal_slots is not None:
                tt = tt[np.isin(P["slot"][tt], signal_slots)]
            tgt = tt + lag
            ok = tgt < T
            tt, tgt = tt[ok], tgt[ok]
            if P["flatten"] and P["kind"] == "intraday":
                ok = day[tgt] == day[tt]
                tt, tgt = tt[ok], tgt[ok]
            if placebo == "staleday":
                src = tt - P["B"]
                ok = src >= 0
                tt, tgt, src = tt[ok], tgt[ok], src[ok]
                sig = Y[src] @ M.T
            elif use_sig:
                ok = np.isfinite(Ysig[tt]).all(1)
                tt, tgt = tt[ok], tgt[ok]
                sig = Ysig[tt] @ M.T
            else:
                sig = Y[tt] @ M.T
            q = sig / S[tgt]
            q[~np.isfinite(q)] = 0.0
            ret = OO[tgt] if ex == "open" else R[tgt]
            Q[tgt] = q
            PN[tgt] = (q * np.nan_to_num(np.expm1(ret))).sum(1)
        # turnover (flat overnight for intraday; continuous for daily close-to-close)
        absQ = np.abs(Q)
        if P["flatten"]:
            dQ = np.zeros_like(Q)
            same = np.r_[False, day[1:] == day[:-1]] if P["kind"] == "intraday" else np.zeros(T, bool)
            prevQ = np.vstack([np.zeros((1, N)), Q[:-1]])
            dQ = np.abs(Q - np.where(same[:, None], prevQ, 0.0))
            # closing trades at the end of each session
            last = np.r_[day[1:] != day[:-1], True] if P["kind"] == "intraday" else np.ones(T, bool)
            dQ = dQ + np.where(last[:, None], absQ, 0.0)
        else:
            prevQ = np.vstack([np.zeros((1, N)), Q[:-1]])
            dQ = np.abs(Q - prevQ)
        active_days = np.unique(day[absQ.sum(1) > 0])
        if len(active_days) < 10:
            res[ex] = {"n_days": int(len(active_days))}
            continue
        dfp = pd.DataFrame({"day": day, "pnl": PN, "to": dQ.sum(1), "costlo": dQ @ cLo, "costhi": dQ @ cHi,
                            "gross": absQ.sum(1)})
        g = dfp.groupby("day").sum().loc[active_days]
        dates = pd.DatetimeIndex([P["dates"][d] for d in g.index])
        res[ex] = summarize(g, dates, names)
        res[ex]["daily"] = g.assign(date=dates)
    return res


def summarize(g, dates, names):
    pnl = pd.Series(g["pnl"].values, index=dates)
    out = {"n_days": int(len(pnl)), "start": str(dates.min().date()), "end": str(dates.max().date())}
    if len(pnl) < 10 or pnl.std() == 0:
        return out
    sd = pnl.std()
    out["sr_gross_ann"] = float(pnl.mean() / sd * np.sqrt(252))
    out["t_gross_nw"] = core.nw_tstat(pnl)
    for lab in ("lo", "hi"):
        net = pnl - g[f"cost{lab}"].values
        out[f"sr_net_{lab}_ann"] = float(net.mean() / net.std() * np.sqrt(252))
        out[f"t_net_{lab}_nw"] = core.nw_tstat(net)
    out["breakeven_bps"] = float(g["pnl"].sum() / g["to"].sum() * 1e4)
    out["ret_per_gross_bar_bps"] = float(g["pnl"].sum() / g["gross"].sum() * 1e4)
    out["turnover_over_gross"] = float(g["to"].sum() / g["gross"].sum())
    out["cost_lo_avg_bps"] = float(g["costlo"].sum() / g["to"].sum() * 1e4)
    out["cost_hi_avg_bps"] = float(g["costhi"].sum() / g["to"].sum() * 1e4)
    # scale to 10% annual vol (ex-post constant; does not affect SR / t / break-even) for drawdown and alpha
    k = 0.10 / (sd * np.sqrt(252))
    net = (pnl - g["costlo"].values) * k
    cum = net.cumsum()
    out["max_dd_net_lo_pct_at10vol"] = float((cum - cum.cummax()).min() * 100)
    out["ann_net_lo_pct_at10vol"] = float(net.mean() * 252 * 100)
    gs = pnl * k
    fa = core.factor_alpha(gs, "d")
    out["ff_alpha_ann_pct_at10vol"] = float(fa.get("alpha_ann", np.nan) * 100) if fa.get("n", 0) >= 30 else None
    out["ff_alpha_t"] = float(fa.get("alpha_t", np.nan)) if fa.get("n", 0) >= 30 else None
    out["ff_n"] = int(fa.get("n", 0))
    # concentration and subperiods: how much of the gross P&L sits in a handful of days?
    tot = pnl.sum()
    out["top5_days_share_of_gross_pnl"] = float(pnl.nlargest(5).sum() / tot) if tot > 0 else None
    lo_, hi_ = pnl.quantile(0.01), pnl.quantile(0.99)
    tr = pnl[(pnl >= lo_) & (pnl <= hi_)]
    out["sr_gross_trim1pct_ann"] = float(tr.mean() / tr.std() * np.sqrt(252)) if tr.std() > 0 else None
    by = {}
    for yr, s_ in pnl.groupby(pnl.index.year):
        if len(s_) >= 60 and s_.std() > 0:
            by[str(yr)] = round(float(s_.mean() / s_.std() * np.sqrt(252)), 3)
    out["sr_gross_by_year"] = by
    if len(pnl) >= 400:
        l_ = pnl.iloc[-252:]
        nl = (pnl - g["costlo"].values).iloc[-252:]
        out["sr_gross_last252"] = float(l_.mean() / l_.std() * np.sqrt(252))
        out["sr_net_lo_last252"] = float(nl.mean() / nl.std() * np.sqrt(252))
    return out


# ============================================================================ main
def main():
    res = {"experiment": NAME, "settings": {"B_flip": B_FLIP, "B_shift": B_SHIFT, "clip": CLIP, "seed": SEED,
                                            "systems": {k: v for k, v in SYSTEMS.items()},
                                            "costs_lo_bps": COST_LO, "costs_hi_bps": COST_HI}}
    # ------------------------------------------------------------------ data & panels
    b5 = load_bars("5m")
    bh = load_bars("hourly")
    log("5m sessions", len(b5["days"]), b5["days"][0], b5["days"][-1], "hourly sessions", len(bh["days"]),
        bh["days"][0], bh["days"][-1])
    res["data"] = {"5m_sessions": len(b5["days"]), "5m_span": [str(b5["days"][0]), str(b5["days"][-1])],
                   "hourly_sessions": len(bh["days"]), "hourly_span": [str(bh["days"][0]), str(bh["days"][-1])],
                   "nan_closes_5m": b5["nan_report"], "nan_closes_hourly": bh["nan_report"]}
    panels = {}
    for m, e in [(5, np.arange(0, 79, 1)), (10, np.arange(0, 79, 2)), (15, np.arange(0, 79, 3)),
                 (30, np.arange(0, 79, 6)), (60, np.array([0, 12, 24, 36, 48, 60, 72, 78]))]:
        panels[f"5m:{m}min"] = intraday_panel(b5, e, m, f"{m} min (5m bars)", smooth=(m == 5))
    panels["1h:1h"] = intraday_panel(bh, np.arange(0, 8), 60, "1 h (hourly bars)")
    panels["1h:2h"] = intraday_panel(bh, np.array([0, 2, 4, 7]), 130, "2 h (hourly bars)")
    panels["1h:half"] = intraday_panel(bh, np.array([0, 3, 7]), 195, "half-day (hourly bars)")
    # 1 day open->close from hourly bars (pairs across sessions, flat overnight)
    lC, lO = np.log(bh["C"]), np.log(bh["O"])
    oc = pd.DataFrame(lC[:, -1] - lO[:, 0], index=pd.DatetimeIndex(bh["days"]), columns=bh["cols"])
    panels["1h:day_oc"] = daily_panel(oc[CORE + ["TQQQ"]], 390, "1 day open->close (hourly span)", flatten=True)
    dret = core.load("y3_daily_ret")
    dcc = np.log1p(dret[CORE + ["TQQQ", "ES=F"]])
    dcc_core = dcc[CORE + ["TQQQ"]].loc["2018-06-20":"2026-12-29"]
    panels["d:cc_2018"] = daily_panel(dcc_core, 390 * 1.0, "1 day close->close 2018-2026", flatten=False)
    panels["d:cc_hspan"] = daily_panel(dcc_core.loc[str(bh["days"][0]):str(bh["days"][-1])], 390,
                                       "1 day close->close (hourly span)", flatten=False)
    for k, P in panels.items():
        scale_panel(P)
        log(f"panel {k}: T={len(P['R'])} pairs={len(P['pairs'])} blocks={P['nblock']} clip_frac={P['clip_frac']:.5f}")
    res["clip_frac"] = {k: P["clip_frac"] for k, P in panels.items()}

    # ------------------------------------------------------------------ (1) EP vs resolution, all systems
    ep = {}
    BSs = {}
    for k, P in panels.items():
        BS = block_sums(P["Y"], P["pairs"], P["block"], P["nblock"])
        BSs[k] = BS
        signs = RNG.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(B_FLIP, P["nblock"])).astype(np.float64)
        ep[k] = {}
        for sname, names in SYSTEMS.items():
            if any(c not in P["cols"] for c in names):
                continue
            mkt = "ES=F" if sname == "core21+ES" else ("SPY" if "SPY" in names and len(names) > 2 else None)
            ep[k][sname] = ep_system(P, BS, names, signs, mkt=mkt)
            NVAR["ep_tests_resolution_x_system"] += 1
        c = ep[k]["core21"]
        log(f"EP {k:12s} core21: U={c['U']:.5f} z={c['z']:.2f} p={c['p']:.4f} split={c['xfit_split']:.5f} "
            f"(z {c['z_split']:.2f}) mkt_share={c.get('mkt_share', np.nan):.2f} kappa2={c['kappa2']:.2f}")
    res["ep"] = ep
    # cross-check with the shared helper (plug-in KL vs 2||A||^2; consecutive rows incl. session junctions)
    xchk = {}
    for k, P in panels.items():
        idx = [P["cols"].index(c) for c in CORE]
        g = diagrams.gaussian_entropy_production(P["Y"][:, idx], 1, True)
        xchk[k] = {"kl_plugin": g["kl_plugin"], "two_anti_fro2_plugin": 2 * g["anti_fro2"],
                   "anti_fro2_xfit_halves": g["anti_fro2_xfit"], "U_session_blocks": ep[k]["core21"]["U"]}
    res["diagrams_crosscheck"] = xchk

    # circular session-shift surrogates for core21 and spy+spdr11 / mega7
    shift = {}
    for k, P in panels.items():
        shift[k] = {}
        for sname in ("core21", "spy+spdr11", "mega7"):
            nsur = B_SHIFT if P["kind"] == "intraday" else 150
            shift[k][sname] = shift_null(P, SYSTEMS[sname], nsur=nsur)
            NVAR["placebos"] += 1
        log(f"shift-null {k:12s} core21 z={shift[k]['core21']['z']:.2f} p={shift[k]['core21']['p']:.3f}")
    res["shift_null"] = shift

    # robustness at 5-15 min: exclude the first 15 minutes; unclipped; first hour vs rest
    rob = {}
    for k in ("5m:5min", "5m:10min", "5m:15min", "5m:30min"):
        P = panels[k]
        B = P["B"]
        m30 = int(np.ceil(30 / P["tau_min"]))
        signs = RNG.choice(np.array([-1.0, 1.0]), size=(B_FLIP, P["nblock"]))
        rob[k] = {}
        slot_t = P["slot"][P["pairs"]]
        for lab, mask in [("ex_first30min", slot_t - 1 >= m30), ("first_hour", slot_t < max(int(60 / P["tau_min"]), 2)),
                          ("after_first_hour", slot_t >= max(int(60 / P["tau_min"]), 2))]:
            BS = block_sums(P["Y"], P["pairs"], P["block"], P["nblock"], pair_mask=mask)
            rob[k][lab] = {s: ep_system(P, BS, SYSTEMS[s], signs, mkt="SPY") for s in ("core21", "spy+spdr11")}
            NVAR["ep_robustness_variants"] += 2
        # unclipped
        Yc = P["Y"].copy()
        R, slot = P["R"], P["slot"]
        s = tod_rms(R, slot, B, P["smooth"])
        U = R / s[slot]
        h = ewma_level(U, [P["cols"].index(c) for c in CORE], P["halflife"])
        P2 = dict(P)
        P2["Y"] = U / h[:, None]
        BS = block_sums(P2["Y"], P["pairs"], P["block"], P["nblock"])
        rob[k]["unclipped"] = {"core21": ep_system(P2, BS, CORE, signs, mkt="SPY")}
        # raw (no vol scaling at all)
        P3 = dict(P)
        P3["Y"] = R / np.nanstd(R, axis=0)
        BS = block_sums(P3["Y"], P["pairs"], P["block"], P["nblock"])
        rob[k]["no_vol_scaling"] = {"core21": ep_system(P3, BS, CORE, signs, mkt="SPY")}
        NVAR["ep_robustness_variants"] += 2
        del Yc
        log(f"robust {k}: ex30 z={rob[k]['ex_first30min']['core21']['z']:.2f} firsthour z="
            f"{rob[k]['first_hour']['core21']['z']:.2f} after z={rob[k]['after_first_hour']['core21']['z']:.2f} "
            f"unclipped z={rob[k]['unclipped']['core21']['z']:.2f} raw z={rob[k]['no_vol_scaling']['core21']['z']:.2f}")
    res["robustness"] = rob

    # leave-one-asset-out contributions at the finest scales
    loo = {}
    for k in ("5m:5min", "5m:10min", "5m:15min", "1h:1h"):
        P, BS = panels[k], BSs[k]
        signs = RNG.choice(np.array([-1.0, 1.0]), size=(2, P["nblock"]))
        U0 = ep[k]["core21"]["U"]
        loo[k] = {c: U0 - ep_system(P, BS, [x for x in CORE if x != c], signs, want_null=False)["U"] for c in CORE}
    res["leave_one_out_dU"] = loo
    log("LOO dU 5min top:", sorted(loo["5m:5min"].items(), key=lambda x: -x[1])[:6])

    # ------------------------------------------------------------------ (2) pairwise lead-lag / implied delays
    pw = {}
    allnames = CORE + ["TQQQ", "ES=F"]
    for k, P in panels.items():
        names = [c for c in allnames if c in P["cols"]]
        r = pairwise_leadlag(P, BSs[k], names, P["tau_min"] * 60)
        NVAR["pairwise_leadlag_tables"] += 1
        tab = {}
        for leader in ("SPY", "ES=F", "QQQ", "XLK"):
            if leader not in names:
                continue
            j = names.index(leader)
            tab[leader] = {names[i]: {"Delta": float(r["Delta"][i, j]), "t": float(r["t"][i, j]),
                                      "rho": float(r["rho"][i, j]), "delay_s": float(r["delay_s"][i, j])}
                           for i in range(len(names)) if i != j}
        # mega-cap -> ETF and ETF -> constituent
        for etf in ("XLK", "QQQ", "SPY"):
            if etf in names:
                j = names.index(etf)
                tab[f"{etf}_follows"] = {c: {"Delta": float(r["Delta"][j, names.index(c)]),
                                             "t": float(r["t"][j, names.index(c)])} for c in ("AAPL", "MSFT", "NVDA")}
        # net leadership score: sum_j Delta_ji  (asset i leading the others)
        lead_score = {names[i]: float(r["Delta"][:, i].sum()) for i in range(len(names))}
        pw[k] = {"vs": tab, "lead_score": lead_score,
                 "max_abs_t": float(np.nanmax(np.abs(r["t"]))), "n": r["n"],
                 "n_pairs_t_gt3": int((np.abs(np.triu(r["t"], 1)) > 3).sum()),
                 "n_asset_pairs": int(len(names) * (len(names) - 1) / 2)}
        if k == "5m:5min":
            pw_mat5 = r
        if k == "5m:15min":
            pw_mat15 = r
    res["pairwise"] = pw

    # ------------------------------------------------------------------ (3) thermometer identity
    therm = []
    for k, P in panels.items():
        for sname in ("core21", "spy+spdr11", "spdr11", "mega7", "qqq+mega7", "idx3", "xlk+aapl_msft_nvda",
                      "spdr11+mega7"):
            names = SYSTEMS[sname]
            if any(c not in P["cols"] for c in names):
                continue
            e = ep[k][sname]
            for scheme in ("lodo", "oddeven"):
                cv = cv_sharpe(P, BSs[k], names, scheme)
                pr = predictions(e["U"], len(names), cv["n_train"], e["kappa2"])
                therm.append({"panel": k, "tau_min": P["tau_min"], "system": sname, "scheme": scheme,
                              "U": e["U"], "z": e["z"], **pr, **cv, "kappa2": e["kappa2"]})
                NVAR["cv_identity_points"] += 1
    th = pd.DataFrame(therm)
    res["thermometer_points"] = th.to_dict(orient="records")
    agg = {}
    for scheme in ("lodo", "oddeven"):
        d = th[th.scheme == scheme]
        agg[scheme] = {}
        for pc in ("P1", "P2", "P3"):
            x, y = d[pc].values, d["sr"].values
            lr = stats.linregress(x, y)
            agg[scheme][pc] = {"pearson": float(np.corrcoef(x, y)[0, 1]), "spearman": float(stats.spearmanr(x, y)[0]),
                               "slope_through_origin": float((x * y).sum() / (x * x).sum()),
                               "ols_slope": float(lr.slope), "ols_intercept": float(lr.intercept),
                               "frac_within_2se": float((np.abs(y - x) / d["se"].values < 2).mean()),
                               "n_points": int(len(d))}
        sig = d[d.z > 3]
        if len(sig) >= 3:
            agg[scheme]["significant_points_only(z>3)"] = {
                "n": int(len(sig)), "realized_over_P1": float(sig["sr"].sum() / sig["P1"].sum()),
                "realized_over_P2": float(sig["sr"].sum() / sig["P2"].sum())}
        agg[scheme]["reversed_placebo_mean_sr"] = float(d["sr_reversed_placebo"].mean())
        agg[scheme]["reversed_placebo_corr_with_sr"] = float(np.corrcoef(d["sr"], d["sr_reversed_placebo"])[0, 1])
    res["thermometer_agreement"] = agg
    log("thermometer:", {s: {p: round(agg[s][p]["slope_through_origin"], 2) for p in ("P1", "P2")} for s in agg})

    # ------------------------------------------------------------------ (4) tradability (real-time, past-only)
    bt = {}
    for k in ("5m:5min", "5m:10min", "5m:15min", "5m:30min"):
        P = panels[k]
        bt[k] = {}
        for part in ("anti", "mkt", "neutral"):
            for sname in ("core21", "spy+spdr11", "mega7"):
                if part != "anti" and "SPY" not in SYSTEMS[sname]:
                    continue
                if part != "anti" and k not in ("5m:5min", "5m:10min"):
                    continue
                r = realtime_bt(P, SYSTEMS[sname], window=None, min_blocks=15, part=part)
                NVAR["realtime_strategies"] += len(r)
                bt[k][f"{sname}|{part}"] = r
        c = bt[k]["core21|anti"]
        log(f"BT {k}: " + " | ".join(f"{ex}: SR={c[ex].get('sr_gross_ann', np.nan):.2f} t={c[ex].get('t_gross_nw', np.nan):.2f} "
                                     f"BE={c[ex].get('breakeven_bps', np.nan):.3f}bp netLo={c[ex].get('sr_net_lo_ann', np.nan):.1f}"
                                     for ex in c))
    # placebos at 5 min
    plc = {}
    P = panels["5m:5min"]
    rr = []
    prng = np.random.default_rng(SEED + 1)
    for _ in range(N_RAND_PLACEBO):
        r = realtime_bt(P, CORE, min_blocks=15, execs=("close",), placebo="random", rng=prng)
        rr.append(r["close"].get("sr_gross_ann", np.nan))
    NVAR["placebos"] += N_RAND_PLACEBO
    plc["random_antisymmetric_equal_norm"] = {"mean_sr": float(np.nanmean(rr)), "sd_sr": float(np.nanstd(rr)),
                                              "q95": float(np.nanquantile(rr, 0.95)), "n": N_RAND_PLACEBO}
    r = realtime_bt(P, CORE, min_blocks=15, execs=("close", "open"), placebo="staleday")
    plc["stale_day_signal"] = {ex: {kk: v for kk, v in r[ex].items() if kk != "daily"} for ex in r}
    NVAR["placebos"] += 2
    res["placebo_realtime_5min"] = plc
    log("placebo random-A SR mean/sd:", plc["random_antisymmetric_equal_norm"])
    # hourly (rolling 120 sessions) and daily (rolling 504 days, monthly refits)
    for k in ("1h:1h", "1h:2h", "1h:half", "1h:day_oc"):
        P = panels[k]
        bt[k] = {}
        for sname in ("core21", "spy+spdr11", "mega7"):
            if P["kind"] == "daily":
                r = realtime_bt(P, SYSTEMS[sname], window=12, min_blocks=12, execs=("close", "skip1"), refit_by="block")
            else:
                r = realtime_bt(P, SYSTEMS[sname], window=120, min_blocks=120)
            NVAR["realtime_strategies"] += len(r)
            bt[k][f"{sname}|anti"] = r
        c = bt[k]["core21|anti"]
        log(f"BT {k}: " + " | ".join(f"{ex}: SR={c[ex].get('sr_gross_ann', np.nan):.2f} t={c[ex].get('t_gross_nw', np.nan):.2f} "
                                     f"BE={c[ex].get('breakeven_bps', np.nan):.3f}bp" for ex in c))
    P = panels["d:cc_2018"]
    bt["d:cc_2018"] = {}
    for sname in ("core21", "spy+spdr11", "mega7"):
        r = realtime_bt(P, SYSTEMS[sname], window=24, min_blocks=24, execs=("close", "skip1"), refit_by="block")
        NVAR["realtime_strategies"] += len(r)
        bt["d:cc_2018"][f"{sname}|anti"] = r
    c = bt["d:cc_2018"]["core21|anti"]
    log("BT daily cc: " + " | ".join(f"{ex}: SR={c[ex].get('sr_gross_ann', np.nan):.2f} t={c[ex].get('t_gross_nw', np.nan):.2f} "
                                     f"BE={c[ex].get('breakeven_bps', np.nan):.3f}bp" for ex in c))
    # strip daily frames for JSON, keep for figures
    daily_frames = {}
    bt_json = {}
    for k, v in bt.items():
        bt_json[k] = {}
        for s, r in v.items():
            bt_json[k][s] = {}
            for ex, rr_ in r.items():
                daily_frames[(k, s, ex)] = rr_.get("daily")
                bt_json[k][s][ex] = {kk: vv for kk, vv in rr_.items() if kk != "daily"}
    res["realtime_backtests"] = bt_json
    # EP-implied ceiling on the break-even cost of ANY lag-1 antisymmetric strategy: its per-bar Sharpe is at most
    # ||A|| = sqrt(EP/2) = sqrt(U).  For a weak lag-1 signal sd(pnl)/turnover is set by noise, asset vol and the
    # whitening geometry, not by the signal, so BE_max ~= sqrt(U95) * sd(pnl_bar) / E[turnover_bar], with
    # U95 = max(U,0) + 1.645 null_sd and the per-bar ratio taken from the realised core21 close-execution backtest
    # (daily sums; bars ~ independent).  Heuristic, and blind to time-SYMMETRIC predictability (EP cannot see it).
    ceil = {}
    for k in ("5m:5min", "5m:10min", "5m:15min", "5m:30min", "5m:60min", "1h:1h", "1h:2h", "1h:half", "1h:day_oc",
              "d:cc_2018"):
        g = daily_frames.get((k, "core21|anti", "close"))
        if g is None or len(g) < 10:
            continue
        e = ep[k]["core21"]
        nb = max(panels[k]["B"] - 1, 1) if panels[k]["kind"] == "intraday" else 1
        ratio = g["pnl"].std() * np.sqrt(nb) / g["to"].mean()
        u95 = max(e["U"], 0.0) + 1.645 * e["null_sd"]
        ceil[k] = {"U": e["U"], "U95": u95, "SR_step_max95": float(np.sqrt(u95)),
                   "SR_ann_max95": float(np.sqrt(u95) * np.sqrt(252 * nb)),
                   "sd_pnl_over_turnover_per_bar_bps": float(ratio * 1e4),
                   "breakeven_ceiling95_bps": float(np.sqrt(u95) * ratio * 1e4),
                   "breakeven_ceiling_pointU_bps": float(np.sqrt(max(e["U"], 0.0)) * ratio * 1e4)}
    res["ep_breakeven_ceiling"] = ceil
    log("EP break-even ceiling (95%, bp):", {k: round(v["breakeven_ceiling95_bps"], 3) for k, v in ceil.items()})

    # 5-min strategy: regression of daily pnl on SPY daily return (French factors end 2026-10-30)
    g = daily_frames[("5m:5min", "core21|anti", "open")]
    if g is not None:
        spy = dret["SPY"].reindex(pd.DatetimeIndex(g["date"]))
        y = g["pnl"].values / (g["pnl"].std() * np.sqrt(252)) * 0.10
        X = np.c_[np.ones(len(y)), spy.values]
        okr = np.isfinite(X).all(1)
        bb = np.linalg.lstsq(X[okr], y[okr], rcond=None)[0]
        resid = y[okr] - X[okr] @ bb
        se = np.sqrt(np.diag(np.linalg.inv(X[okr].T @ X[okr]) * resid.var(ddof=2)))
        res["mkt_alpha_5min_open_exec"] = {"alpha_ann_pct_at10vol": float(bb[0] * 252 * 100), "alpha_t": float(bb[0] / se[0]),
                                           "beta_spy": float(bb[1]), "n": int(okr.sum())}

    # ------------------------------------------------------------------ (5) power: injected delays (positive control)
    inj = {}
    for k in ("5m:5min", "5m:15min", "5m:60min", "1h:1h"):
        inj[k] = injection_power(panels[k], [0.5, 1, 2, 3, 5, 10, 20, 60])
        NVAR["placebos"] += 8
    res["injection_power"] = inj
    log("injection 5min:", {d: round(v["z"], 1) for d, v in inj["5m:5min"].items()},
        "| 1h:", {d: round(v["z"], 1) for d, v in inj["1h:1h"].items()})

    # ------------------------------------------------------------------ (6) where does the DAILY arrow of time live?
    # interleaved [overnight_t, intraday_t] panels: close transition (id_t -> on_t+1) vs open transition (on_t -> id_t)
    loc_names = CORE + ["TQQQ"]
    on_off = np.log1p(core.load("y3_daily_ret_on")[loc_names])
    id_off = np.log1p(core.load("y3_daily_ret_id")[loc_names])
    dclose = core.load("y3_daily_close")[loc_names]
    dadj = core.load("y3_daily_adjclose")[loc_names]
    fac = dadj / dclose
    tdays = dclose["SPY"].dropna().index
    hdays = pd.DatetimeIndex(bh["days"])
    prev_td = pd.Series(tdays[:-1], index=tdays[1:])
    hset = set(hdays)
    sel = pd.DatetimeIndex([d for d in hdays[1:] if d in prev_td.index and prev_td[d] in hset])
    hidx = [bh["cols"].index(c) for c in loc_names]
    Clt = pd.DataFrame(bh["C"][:, -1, hidx], index=hdays, columns=loc_names)       # last trade before 16:00
    Oh = pd.DataFrame(bh["O"][:, 0, hidx], index=hdays, columns=loc_names)         # official open (first trade)
    Cadj, Oadj = Clt * fac.reindex(hdays), Oh * fac.reindex(hdays)
    prevC = Cadj.shift(1)
    on_lt = np.log(Oadj / prevC).loc[sel]
    id_lt = np.log(Clt / Oh).loc[sel]
    loc_panels = {"official_2018_2026": onid_panel(on_off.loc["2018-06-20":"2026-12-29"],
                                                   id_off.loc["2018-06-20":"2026-12-29"], "official 2018-2026", tdays),
                  "official_hspan": onid_panel(on_off.reindex(sel), id_off.reindex(sel), "official, hourly span", tdays),
                  "lasttrade_hspan": onid_panel(on_lt, id_lt, "last trade before 16:00, hourly span", tdays)}
    locus = {}
    for lk, LP in loc_panels.items():
        scale_panel(LP)
        signs = RNG.choice(np.array([-1.0, 1.0]), size=(B_FLIP, LP["nblock"]))
        slot_t = LP["slot"][LP["pairs"]]
        locus[lk] = {"n_sessions": LP["D"], "span": [str(LP["dates"][0]), str(LP["dates"][-1])]}
        for lab, mask in [("all", None), ("close_transition_id_to_on", slot_t == 0),
                          ("open_transition_on_to_id", slot_t == 1)]:
            BS = block_sums(LP["Y"], LP["pairs"], LP["block"], LP["nblock"], pair_mask=mask)
            locus[lk][lab] = {}
            for sname in ("core21", "idx3", "qqq_tqqq", "spy+spdr11", "mega7", "core21+TQQQ"):
                e = ep_system(LP, BS, SYSTEMS[sname], signs, mkt="SPY" if sname in ("core21", "spy+spdr11") else None)
                locus[lk][lab][sname] = {kk: e[kk] for kk in ("U", "z", "p", "null_sd", "n_pairs", "mkt_share",
                                                              "z_mkt", "z_neutral") if kk in e}
                NVAR["ep_robustness_variants"] += 1
        if lk == "official_2018_2026":
            # leave-one-asset-out at the open transition (which assets carry the overnight -> intraday asymmetry)
            BSo = block_sums(LP["Y"], LP["pairs"], LP["block"], LP["nblock"], pair_mask=slot_t == 1)
            s2 = RNG.choice(np.array([-1.0, 1.0]), size=(2, LP["nblock"]))
            U0 = ep_system(LP, BSo, CORE, s2, want_null=False)["U"]
            locus[lk]["open_transition_loo_dU_core21"] = {
                c: U0 - ep_system(LP, BSo, [x for x in CORE if x != c], s2, want_null=False)["U"] for c in CORE}
            pwo = pairwise_leadlag(LP, BSo, CORE + ["TQQQ"], 1.0)
            locus[lk]["open_transition_pairwise_max_abs_t"] = float(np.nanmax(np.abs(pwo["t"])))
            locus[lk]["open_transition_pairs_t_gt3"] = int((np.abs(np.triu(pwo["t"], 1)) > 3).sum())
            # (in the interleaved panel Delta_ij > 0 means asset j's OVERNIGHT return predicts asset i's INTRADAY
            # return more than i's overnight predicts j's intraday)
            ls = {CORE[i] if i < len(CORE) else "TQQQ": float(pwo["Delta"][:, i].sum()) for i in range(len(CORE) + 1)}
            locus[lk]["open_transition_lead_score"] = dict(sorted(ls.items(), key=lambda x: -x[1]))
        log(f"locus {lk}: " + " | ".join(
            f"{lab}: idx3 z={locus[lk][lab]['idx3']['z']:.1f} qqq_tqqq z={locus[lk][lab]['qqq_tqqq']['z']:.1f} "
            f"core21 z={locus[lk][lab]['core21']['z']:.1f}" for lab in ("all", "close_transition_id_to_on",
                                                                       "open_transition_on_to_id")))
    res["daily_locus"] = locus
    # closing-print mechanism: d_X = log(official close / last trade before 16:00); does the print deviation line up
    # with the day's move, and does the next-day QQQ/TQQQ tracking error revert it?
    def ols_t(y, X):
        X = np.column_stack([np.ones(len(y))] + list(X))
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        e = y - X @ b
        se = np.sqrt(np.diag(np.linalg.inv(X.T @ X) * e.var(ddof=X.shape[1])))
        return [float(v) for v in b[1:]], [float(v) for v in (b[1:] / se[1:])]
    dprint = np.log(dclose[loc_names].reindex(hdays) / Clt)
    rcc = np.log1p(dret[loc_names]).reindex(hdays)
    cp = {"sd_print_bp": {c: float(dprint[c].std() * 1e4) for c in ("SPY", "QQQ", "IWM", "TQQQ")}}
    for c in ("SPY", "QQQ", "IWM", "TQQQ"):
        ok_ = dprint[c].notna() & rcc["QQQ" if c == "TQQQ" else c].notna()
        cp[f"print_{c}_on_same_day_return"] = ols_t(dprint[c][ok_].values, [rcc["QQQ" if c == "TQQQ" else c][ok_].values])
    bq = 2.977
    te_print = dprint["TQQQ"] - 3 * dprint["QQQ"]
    te_next = (rcc["TQQQ"] - bq * rcc["QQQ"]).shift(-1)
    ok_ = te_print.notna() & te_next.notna() & rcc["QQQ"].notna()
    cp["te_print_on_r_QQQ"] = ols_t(te_print[ok_].values, [rcc["QQQ"][ok_].values])
    cp["te_next_on_r_QQQ"] = ols_t(te_next[ok_].values, [rcc["QQQ"][ok_].values])
    cp["te_next_on_te_print_and_r_QQQ"] = ols_t(te_next[ok_].values, [te_print[ok_].values, rcc["QQQ"][ok_].values])
    lt = np.log(Clt[["QQQ", "TQQQ"]]).diff()
    te_lt_next = (lt["TQQQ"] - bq * lt["QQQ"]).shift(-1)
    ok_ = te_lt_next.notna() & lt["QQQ"].notna()
    cp["lasttrade_te_next_on_lasttrade_r_QQQ"] = ols_t(te_lt_next[ok_].values, [lt["QQQ"][ok_].values])
    cp["n"] = int(ok_.sum())
    res["closing_print_mechanism"] = cp
    log("closing print:", {k: v for k, v in cp.items() if k.startswith("te_") or k.startswith("lasttrade")})
    # long-history idx3 (SPY QQQ IWM) and qqq_tqqq daily close-to-close EP by subperiod
    long = {}
    dl = np.log1p(dret[["SPY", "QQQ", "IWM", "TQQQ"]])
    for sname, names, start in (("idx3", IDX3, "2000-05-30"), ("qqq_tqqq", ["QQQ", "TQQQ"], "2010-02-12")):
        long[sname] = {}
        for a, b in ((start, "2007-12-31"), ("2008-01-01", "2014-12-31"), ("2015-01-01", "2019-12-31"),
                     ("2020-01-01", "2026-12-29"), ("2008-01-01", "2026-12-29")):
            if pd.Timestamp(b) <= pd.Timestamp(start):
                continue
            sub = dl[names].loc[max(a, start):b].dropna()
            if len(sub) < 250:
                continue
            LP = daily_panel(sub, 390, f"{sname} {a}-{b}", flatten=False)
            # scale with the panel's own assets as the common level
            s_ = tod_rms(LP["R"], LP["slot"], 1, False)
            U_ = LP["R"] / s_[LP["slot"]]
            q = np.nanmean(U_ ** 2, axis=1)
            lam = 0.94
            h2 = np.empty_like(q)
            h2[0] = 1.0
            h2[1:] = lfilter([1 - lam], [1, -lam], q[:-1], zi=np.array([lam]))[0]
            LP["Y"] = np.clip(U_ / np.sqrt(h2)[:, None], -CLIP, CLIP)
            BS = block_sums(LP["Y"], LP["pairs"], LP["block"], LP["nblock"])
            signs = RNG.choice(np.array([-1.0, 1.0]), size=(B_FLIP, LP["nblock"]))
            e = ep_system(LP, BS, names, signs)
            long[sname][f"{max(a, start)[:4]}-{b[:4]}"] = {kk: e[kk] for kk in ("U", "z", "p", "null_sd", "n_pairs")}
            NVAR["ep_robustness_variants"] += 1
    res["daily_stiff_modes_by_period"] = long
    log("long idx3:", {k: round(v["z"], 2) for k, v in long["idx3"].items()},
        "qqq_tqqq:", {k: round(v["z"], 2) for k, v in long["qqq_tqqq"].items()})

    # tradability of the daily stiff modes: market-on-close with the 15:30 signal (hourly span; past-only A from
    # official close-to-close pairs, rolling 24 months, monthly refits) + 2018-2026 close (theoretical) and skip1
    P = panels["d:cc_2018"]
    pidx = [bh["cols"].index(c) for c in P["cols"]]
    p1530 = pd.DataFrame(bh["C"][:, 5, pidx], index=hdays, columns=P["cols"])      # close of the 14:30 bar = 15:30
    cl = dclose.reindex(columns=P["cols"])
    s_last30 = np.log(cl.reindex(hdays) / p1530)                                   # last-30-minute return
    Rdf = pd.DataFrame(P["R"], index=pd.DatetimeIndex(P["dates"]), columns=P["cols"])
    sig = (Rdf - s_last30.reindex(Rdf.index))                                      # return close_{t-1} -> 15:30_t
    P["Ysig"] = np.clip(sig.values / P["scale_rt"], -CLIP, CLIP)
    moc = {}
    for sname in ("idx3", "qqq_tqqq", "core21", "core21+TQQQ"):
        names = SYSTEMS[sname]
        r1 = realtime_bt(P, names, window=24, min_blocks=24, execs=("close",), refit_by="block", use_sig=True)
        r2 = realtime_bt(P, names, window=24, min_blocks=24, execs=("close", "skip1"), refit_by="block")
        NVAR["realtime_strategies"] += 3
        moc[sname] = {"moc_1530_signal_hspan": {kk: v for kk, v in r1["close"].items() if kk != "daily"},
                      "close_theoretical_2020_2026": {kk: v for kk, v in r2["close"].items() if kk != "daily"},
                      "skip1_2020_2026": {kk: v for kk, v in r2["skip1"].items() if kk != "daily"}}
        daily_frames[("moc", sname, "moc1530")] = r1["close"].get("daily")
        log(f"MOC {sname}: 15:30-signal SR={r1['close'].get('sr_gross_ann', np.nan):.2f} "
            f"t={r1['close'].get('t_gross_nw', np.nan):.2f} BE={r1['close'].get('breakeven_bps', np.nan):.2f}bp "
            f"netLo={r1['close'].get('sr_net_lo_ann', np.nan):.2f} | theo close SR={r2['close'].get('sr_gross_ann', np.nan):.2f} "
            f"BE={r2['close'].get('breakeven_bps', np.nan):.2f} | skip1 SR={r2['skip1'].get('sr_gross_ann', np.nan):.2f}")
    res["daily_stiff_mode_tradability"] = moc
    # transition strategies on the interleaved official 2018-2026 panel (THEORETICAL auction executions: the signal
    # uses the official open / close print it trades at).  open transition: overnight returns -> intraday positions
    # (MOO entry, MOC exit); close transition: intraday returns -> overnight positions (MOC entry, MOO exit).
    LP = loc_panels["official_2018_2026"]
    trans = {}
    for lab, tslot, sslot, snames in (("open_transition", 1, [0], ("core21", "spy+spdr11", "mega7", "idx3")),
                                      ("close_transition", 0, [1], ("qqq_tqqq", "idx3", "core21", "core21+TQQQ"))):
        for sname in snames:
            r = realtime_bt(LP, SYSTEMS[sname], window=24, min_blocks=24, execs=("close",), refit_by="block",
                            train_slot=tslot, signal_slots=sslot)
            NVAR["realtime_strategies"] += 1
            trans[f"{lab}|{sname}"] = {kk: v for kk, v in r["close"].items() if kk != "daily"}
            daily_frames[("trans", lab, sname)] = r["close"].get("daily")
            c = trans[f"{lab}|{sname}"]
            log(f"{lab} {sname}: SR={c.get('sr_gross_ann', np.nan):.2f} t={c.get('t_gross_nw', np.nan):.2f} "
                f"BE={c.get('breakeven_bps', np.nan):.2f}bp netLo={c.get('sr_net_lo_ann', np.nan):.2f} "
                f"netHi={c.get('sr_net_hi_ann', np.nan):.2f}")
    res["daily_transition_strategies_theoretical"] = trans

    # ------------------------------------------------------------------ tau*, scaling exponents
    order = ["5m:5min", "5m:10min", "5m:15min", "5m:30min", "5m:60min", "1h:1h", "1h:2h", "1h:half", "1h:day_oc",
             "d:cc_hspan", "d:cc_2018"]
    curve = []
    for k in order:
        e = ep[k]["core21"]
        curve.append({"panel": k, "tau_min": panels[k]["tau_min"], "U": e["U"], "EP_step": e["EP_step"], "z": e["z"],
                      "p": e["p"], "null_sd": e["null_sd"], "EP_per_hour": 2 * e["U"] * 60 / panels[k]["tau_min"],
                      "SR_bound_step": e["SR_bound_step"],
                      "SR_bound_ann": e["SR_bound_step"] * np.sqrt(252 * 390 / panels[k]["tau_min"]),
                      "tau_x_normA": panels[k]["tau_min"] * e["SR_bound_step"], "mkt_share": e.get("mkt_share"),
                      "z_shift": shift[k]["core21"]["z"], "p_shift": shift[k]["core21"]["p"]})
    cdf = pd.DataFrame(curve)
    res["ep_curve_core21"] = cdf.to_dict(orient="records")
    tau_star = {}
    for src, ks in [("5m", order[:5]), ("hourly+daily", order[5:])]:
        sub = cdf[cdf.panel.isin(ks)].sort_values("tau_min")
        insig = sub[sub.p > 0.05]
        tau_star[src] = float(insig.tau_min.min()) if len(insig) else None
        sig = sub[(sub.p <= 0.05)]
        tau_star[src + "_largest_significant"] = float(sig.tau_min.max()) if len(sig) else None
    fit5 = cdf[cdf.panel.isin(order[:4]) & (cdf.U > 0)]
    if len(fit5) >= 3:
        lr = stats.linregress(np.log(fit5.tau_min), np.log(fit5.EP_step))
        tau_star["EP_step_powerlaw_exponent_5to30min"] = float(lr.slope)
        tau_star["EP_step_powerlaw_exponent_se"] = float(lr.stderr)
    for sname in ("spy+spdr11", "spdr11", "mega7", "idx3", "qqq+mega7", "xlk+aapl_msft_nvda", "spdr11+mega7"):
        zs = {k: ep[k][sname]["z"] for k in order if sname in ep[k]}
        tau_star[f"{sname}_z_by_panel"] = zs
    res["tau_star"] = tau_star
    log("tau*:", {k: v for k, v in tau_star.items() if not isinstance(v, dict)})

    # ------------------------------------------------------------------ figures
    make_figures(panels, ep, cdf, th, pw, pw_mat5, pw_mat15, daily_frames, res["injection_power"])
    res["n_variants_tried"] = NVAR
    res["runtime_s"] = time.time() - T0
    core.save_json(res, NAME)
    log("saved", NAME)


def make_figures(panels, ep, cdf, th, pw, pw_mat5, pw_mat15, daily_frames, inj):
    # --- Fig 1: EP vs tau
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    style = {"core21": ("k", "o"), "spy+spdr11": ("tab:blue", "s"), "spdr11": ("tab:cyan", "v"),
             "mega7": ("tab:red", "^"), "idx3": ("tab:green", "D"), "qqq+mega7": ("tab:orange", "P"),
             "spdr11+mega7": ("tab:purple", "X")}
    order = list(cdf.panel)
    xoff = {"1h:1h": 1.06, "1h:2h": 1.0, "1h:half": 1.0, "1h:day_oc": 0.93, "d:cc_hspan": 1.0, "d:cc_2018": 1.08}
    for sname, (col, mk) in style.items():
        for seg_i, seg in enumerate((order[:5], order[5:])):
            xs, zs, eps, sds = [], [], [], []
            for k in seg:
                if sname in ep[k]:
                    xs.append(panels[k]["tau_min"] * xoff.get(k, 1.0))
                    zs.append(ep[k][sname]["z"])
                    eps.append(ep[k][sname]["EP_step"])
                    sds.append(2 * ep[k][sname]["null_sd"])
            lab = sname if seg_i == 0 else None
            ax[0].plot(xs, zs, mk + ("-" if seg_i == 0 else ":"), color=col, label=lab, alpha=0.8, ms=5)
    ax[0].axhline(1.96, color="gray", ls="--", lw=1)
    ax[0].axhline(0, color="gray", lw=0.5)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("resolution tau (minutes; 390 = 1 session)\nsolid: 5m bars (57 sessions); dotted: hourly / daily bars")
    ax[0].set_ylabel("z of cross-fitted EP (session time-reversal null)")
    ax[0].set_title("Significance of irreversibility vs resolution")
    ax[0].legend(fontsize=7)
    # power: injected market-wide delay of the SPY-driven component
    for k, col in (("5m:5min", "k"), ("5m:15min", "tab:blue"), ("5m:60min", "tab:orange"), ("1h:1h", "tab:red")):
        dd = inj[k]
        xs = np.array([float(x) for x in dd])
        ax[1].plot(xs, [dd[x]["z"] for x in dd], "o-", color=col, label=f"{k} ({panels[k]['nblock']} sessions)")
    ax[1].axhline(3, color="gray", ls="--", lw=1)
    ax[1].set_xscale("log")
    ax[1].set_xlabel("injected delay of the SPY-driven component of 20 assets (seconds)")
    ax[1].set_ylabel("z of cross-fitted EP")
    ax[1].set_title("Positive control: which delays can each resolution see?")
    ax[1].legend(fontsize=8)
    c = cdf
    ub = 2 * (np.maximum(c.U, 0) + 1.645 * c.null_sd) * 60 / c.tau_min
    ax[2].plot(c.tau_min, np.where(c.U > 0, c.EP_per_hour, np.nan), "ko", label="core21 EP rate (where U > 0)")
    ax[2].plot(c.tau_min[:5], ub[:5], "v--", color="tab:blue", label="95% upper bound (5m bars)")
    ax[2].plot(c.tau_min[5:] * np.array([1.0, 1.0, 1.0, 0.95, 1.0, 1.05]), ub[5:], "v:", color="tab:red",
               label="95% upper bound (hourly / daily)")
    ax[2].set_xscale("log")
    ax[2].set_yscale("log")
    ax[2].set_xlabel("tau (minutes)")
    ax[2].set_ylabel("EP rate 2U / tau  (nats / hour)")
    ax[2].set_title("EP rate: point estimates and 95% upper bounds (core21)")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESD / "fig_N13_ep_vs_tau.png", dpi=120)
    plt.close(fig)

    # --- Fig 2: implied delays vs tau (vs SPY) and pairwise heatmap at 5 min
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))
    names = [c for c in CORE + ["TQQQ", "ES=F"] if c != "SPY"]
    for off, k, col in ((-0.2, "5m:5min", "k"), (0.0, "5m:10min", "tab:blue"), (0.2, "5m:15min", "tab:orange")):
        ys, es, xs = [], [], []
        for j, nm in enumerate(names):
            v = pw[k]["vs"]["SPY"].get(nm)
            if v is None or not np.isfinite(v["t"]) or v["t"] == 0:
                continue
            se = abs(v["delay_s"] / v["t"])
            xs.append(j + off)
            ys.append(v["delay_s"])
            es.append(2 * se)
        ax[0].errorbar(xs, ys, yerr=es, fmt="o", ms=3, color=col, capsize=1, label=f"{k} (+-2 se)")
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_xticks(range(len(names)))
    ax[0].set_xticklabels(names, rotation=90, fontsize=7)
    ax[0].set_ylim(-200, 200)
    ax[0].set_ylabel("implied delay behind SPY (s) = tau * Delta / rho")
    es = pw["5m:5min"]["vs"]["SPY"]["ES=F"]
    ax[0].set_title(f"Lead-lag vs SPY (positive = lags SPY); 5 min: ES=F delay {es['delay_s']:.2f} "
                    f"+- {abs(es['delay_s'] / es['t']):.2f} s", fontsize=10)
    ax[0].legend(fontsize=7)
    for a_, r, tl in [(ax[1], pw_mat5, "5 min"), (ax[2], pw_mat15, "15 min")]:
        tm = np.where(np.isfinite(r["t"]), r["t"], 0)
        im = a_.imshow(tm, cmap="RdBu_r", vmin=-5, vmax=5)
        a_.set_xticks(range(len(r["names"])))
        a_.set_yticks(range(len(r["names"])))
        a_.set_xticklabels(r["names"], rotation=90, fontsize=6)
        a_.set_yticklabels(r["names"], fontsize=6)
        a_.set_title(f"t-stat of antisymmetric lag-1 corr Delta_ij ({tl}); >0: column leads row")
        plt.colorbar(im, ax=a_, fraction=0.046)
    fig.tight_layout()
    fig.savefig(RESD / "fig_N13_leadlag.png", dpi=120)
    plt.close(fig)

    # --- Fig 3: thermometer
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for a_, pc in zip(ax, ("P1", "P2")):
        d = th[th.scheme == "lodo"]
        for k in d.panel.unique():
            dd = d[d.panel == k]
            a_.errorbar(dd[pc], dd["sr"], yerr=dd["se"], fmt="o", ms=4, alpha=0.7, label=k, capsize=1)
        lim = [min(d[pc].min(), d["sr"].min()) - 0.01, max(d[pc].max(), d["sr"].max()) + 0.01]
        a_.plot(lim, lim, "k--", lw=1)
        a_.axhline(0, color="gray", lw=0.5)
        a_.axvline(0, color="gray", lw=0.5)
        a_.set_xlabel({"P1": "P1 = sqrt(EP/2) (oracle bound, per step)",
                       "P2": "P2 = U / sqrt(U + N(N-1)/(2 n_train))"}[pc])
        a_.set_ylabel("realised cross-validated Sharpe per step (LODO)")
        a_.set_title(f"Thermometer identity: realised vs {pc}")
    ax[0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(RESD / "fig_N13_thermometer.png", dpi=120)
    plt.close(fig)

    # --- Fig 4: tradability at the finest scales + the daily stiff modes
    fig, ax = plt.subplots(2, 3, figsize=(18, 9))
    ax = ax.ravel()
    for a_, k in zip(ax[:3], ("5m:5min", "5m:10min", "1h:1h")):
        for ex, col in (("close", "tab:gray"), ("open", "tab:blue"), ("skip1", "tab:green")):
            g = daily_frames.get((k, "core21|anti", ex))
            if g is None or len(g) < 5:
                continue
            sc = 0.10 / (g["pnl"].std() * np.sqrt(252))
            a_.plot(pd.DatetimeIndex(g["date"]), (g["pnl"] * sc).cumsum() * 100, color=col, label=f"{ex} gross")
            a_.plot(pd.DatetimeIndex(g["date"]), ((g["pnl"] - g["costlo"]) * sc).cumsum() * 100, color=col, ls="--",
                    label=f"{ex} net (low cost)")
        a_.axhline(0, color="k", lw=0.5)
        a_.set_title(f"core21 antisymmetric, {k} (10% vol gross scale)", fontsize=10)
        a_.set_ylabel("cumulative %")
        a_.legend(fontsize=7)
        a_.tick_params(axis="x", rotation=30)
    extra = [(("moc", "qqq_tqqq", "moc1530"), "QQQ/TQQQ, MOC with 15:30 signal (2024-26)"),
             (("trans", "close_transition", "qqq_tqqq"), "QQQ/TQQQ close transition (MOC->MOO, theoretical)"),
             (("trans", "open_transition", "core21"), "core21 open transition (MOO->MOC, theoretical)")]
    for a_, (key, title) in zip(ax[3:], extra):
        g = daily_frames.get(key)
        if g is None or len(g) < 5:
            continue
        sc = 0.10 / (g["pnl"].std() * np.sqrt(252))
        dts = pd.DatetimeIndex(g["date"])
        a_.plot(dts, (g["pnl"] * sc).cumsum() * 100, color="k", label="gross")
        a_.plot(dts, ((g["pnl"] - g["costlo"]) * sc).cumsum() * 100, color="tab:blue", ls="--", label="net, low cost")
        a_.plot(dts, ((g["pnl"] - g["costhi"]) * sc).cumsum() * 100, color="tab:red", ls=":", label="net, high cost")
        a_.axhline(0, color="k", lw=0.5)
        a_.set_title(title + " (10% vol gross scale)", fontsize=10)
        a_.set_ylabel("cumulative %")
        a_.legend(fontsize=7)
        a_.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(RESD / "fig_N13_tradability.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
