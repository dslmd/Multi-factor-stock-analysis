#!/usr/bin/env python3
"""P2_library: a broad, generic library of simple strategies on tradable instruments (families F1..F8).

Every candidate is a rule a person could trade with daily data.  For each candidate we store, per US trading day d
(the day a return is REALISED), the excess gross return, one-way costs (shared table HIGH and LOW), short borrow, the
borrow it would pay if its sign were flipped, and the instrument-level positions it holds (for meta-level netting).

Execution
  * close-based signals: PRIMARY = 1-day implementation lag (signal at close t, trade at close t+1, earn t+2);
    same-close version (trade at close t, earn t+1) kept as an upper bound ("lag0").
  * calendar rules (F5) are known in advance: identical in both versions.
  * open-based families (F4, the Monday-intraday part of F6) trade at the stated open (identical in both versions);
    the overnight foreign-ETF part of F6 uses a close signal, so it is lagged like close-based signals.
  * suspicious opens (OPENA primary mask) -> no open-based position that day.
Positions drift with returns and are rebalanced only when the target changes or the drift exceeds 20% of the
target's gross exposure (no spurious daily rebalancing of shorts).  Net = gross - one-way cost x |trade| - borrow
(1%/yr non-leveraged ETFs, 5%/yr leveraged or inverse ETFs, volatility ETPs, crypto).

Families
  F1 time-series trend: sign of trailing L-day return, L in 5,10,21,63,126,252; long/flat and long/short (all 1x
     ETFs, volatility ETPs, crypto); long/flat only for one bull LETF per underlying.
  F2 cross-sectional momentum / reversal in 8 groups; L in 1,5,21,63,126,252; top-minus-bottom tercile and top
     (bottom) tercile minus the group mean; daily / weekly / monthly rebalancing.
  F3 short-term mean reversion: 1- and 5-day reversal, distance from the 20- and 50-day MA; long/short and long-only.
  F4 overnight-only and intraday-only holding; gap fade and gap continuation (all gaps, gaps > 0.5 sigma).
  F5 calendar: day of week, turn of month, pre-holiday, FOMC day, FOMC eve, option-expiration week, month end.
  F6 cross-asset lead-lag: yesterday's SPY / QQQ / TLT / VIX moves -> other ETFs; SPY / QQQ -> foreign ETFs
     overnight; BTC weekend move -> Monday equities (intraday, and Monday close -> Tuesday close).
  F7 volatility: VIX/VIX3M term-structure filters on short / long VIX ETPs; volatility-targeted SPY QQQ IWM TLT GLD
     and TQQQ UPRO TNA.
  F8 pairs: z-score of the log price spread of related ETF pairs (incl. LETF vs underlying), entry/exit thresholds.
Single stocks and single-stock LETFs are excluded (survivorship / hindsight).

Writes data/clean/p2_library_{net,gross}_d.parquet (primary: lag-1, HIGH costs), data/clean/p2_library_meta.csv,
data/cache_P2/* (components, lag-0 version, positions) and results/P2_library.json.

Run:  cd research/feynman_alpha && nice -n 10 python3 experiments/P2_library.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numba  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import P2_lib as L  # noqa: E402

T0 = time.time()
NAME = "P2_library"
BAND = 0.20          # drift band (fraction of target gross exposure) before a forced rebalance


def log(*a):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"[{time.time() - T0:7.1f}s | {rss:6.0f} MB]", *a, flush=True)


# =============================================================================================== kernels
@numba.njit(cache=True)
def close_kernel(TAU, Rz, RF, chi, clo, bw, band, Hout):
    """TAU (T, m): target weights by HOLDING day (NaN in column 0 = not live).  Rz (T, m): total returns, NaN->0.
    Position drifts with returns; trade to target when the target changes or the drift leaves the band.
    Hout (T, m) float32: held positions.  Returns (T, 6): gross excess, cost_hi, cost_lo, borrow, borrow_if_flipped,
    one-way turnover (NaN when not live)."""
    T, m = TAU.shape
    out = np.full((T, 6), np.nan)
    h = np.zeros(m)
    drift = np.zeros(m)
    tprev = np.zeros(m)
    live_prev = False
    gprev = 0.0
    for d in range(T):
        if np.isnan(TAU[d, 0]):
            live_prev = False
            for i in range(m):
                Hout[d, i] = np.nan
            continue
        changed = False
        if live_prev:
            den = 1.0 + RF[d - 1] + gprev
            if den < 0.05:
                den = 0.05
            dev = 0.0
            gross_t = 0.0
            for i in range(m):
                drift[i] = h[i] * (1.0 + Rz[d - 1, i]) / den
                if abs(TAU[d, i] - tprev[i]) > 1e-12:
                    changed = True
                dev += abs(drift[i] - TAU[d, i])
                gross_t += abs(TAU[d, i])
            if dev > band * max(gross_t, 1e-9) and dev > 1e-9:
                changed = True
        else:
            for i in range(m):
                drift[i] = 0.0
            changed = True
        g = 0.0
        chs = 0.0
        cls = 0.0
        b = 0.0
        bf = 0.0
        to = 0.0
        for i in range(m):
            nh = TAU[d, i] if changed else drift[i]
            tr = abs(nh - drift[i])
            to += tr
            chs += chi[i] * tr
            cls += clo[i] * tr
            if nh < 0:
                b += bw[i] * (-nh)
            else:
                bf += bw[i] * nh
            g += nh * (Rz[d, i] - RF[d])
            h[i] = nh
            tprev[i] = TAU[d, i]
            Hout[d, i] = nh
        out[d, 0] = g
        out[d, 1] = chs
        out[d, 2] = cls
        out[d, 3] = b / 252.0
        out[d, 4] = bf / 252.0
        out[d, 5] = to
        gprev = g
        live_prev = True
    return out


@numba.njit(cache=True)
def open_kernel(A, B, RONm, RIDm, RF, chi, clo, bw, Aout, Bout):
    """A / B (T, m): overnight (close d-1 -> open d) / intraday (open d -> close d) positions by day (NaN col 0 = not
    live).  Days whose open is suspect (NaN RON/RID) get no position.  Costs at both the close and the open; borrow
    only on overnight shorts."""
    T, m = A.shape
    out = np.full((T, 6), np.nan)
    bprev = np.zeros(m)
    live_prev = False
    for d in range(T):
        if np.isnan(A[d, 0]):
            live_prev = False
            for i in range(m):
                Aout[d, i] = np.nan
                Bout[d, i] = np.nan
            continue
        g = 0.0
        chs = 0.0
        cls = 0.0
        b = 0.0
        bf = 0.0
        to = 0.0
        for i in range(m):
            a = A[d, i]
            bb = B[d, i]
            if np.isnan(RONm[d, i]) or np.isnan(RIDm[d, i]):
                a = 0.0
                bb = 0.0
            bp = bprev[i] if live_prev else 0.0
            tr = abs(a - bp) + abs(bb - a)
            to += tr
            chs += chi[i] * tr
            cls += clo[i] * tr
            if a < 0:
                b += bw[i] * (-a)
            else:
                bf += bw[i] * a
            if a != 0.0:
                g += a * (RONm[d, i] - 0.5 * RF[d])
            if bb != 0.0:
                g += bb * (RIDm[d, i] - 0.5 * RF[d])
            bprev[i] = bb
            Aout[d, i] = a
            Bout[d, i] = bb
        out[d, 0] = g
        out[d, 1] = chs
        out[d, 2] = cls
        out[d, 3] = b / 252.0
        out[d, 4] = bf / 252.0
        out[d, 5] = to
        live_prev = True
    return out


@numba.njit(cache=True)
def xs_weights(TR, min_n, mode):
    """Cross-sectional tercile weights from trailing returns TR (T, n) (NaN = unavailable).
    mode 0: top-minus-bottom (+1/n_top, -1/n_bot); 1: top minus group mean; 2: bottom minus group mean.
    Rows with fewer than min_n available members -> NaN."""
    T, n = TR.shape
    W = np.full((T, n), np.nan)
    for t in range(T):
        idx = np.where(np.isfinite(TR[t]))[0]
        k = len(idx)
        if k < min_n:
            continue
        vals = TR[t, idx]
        order = np.argsort(vals, kind="mergesort")
        nt = max(1, int(np.round(k / 3.0)))
        for i in range(n):
            W[t, i] = 0.0
        if mode == 0:
            for j in range(nt):
                W[t, idx[order[k - 1 - j]]] += 1.0 / nt
                W[t, idx[order[j]]] -= 1.0 / nt
        else:
            for j in range(k):
                W[t, idx[j]] -= 1.0 / k
            for j in range(nt):
                if mode == 1:
                    W[t, idx[order[k - 1 - j]]] += 1.0 / nt
                else:
                    W[t, idx[order[j]]] += 1.0 / nt
    return W


@numba.njit(cache=True)
def pair_positions(z, entry, exitv):
    """State machine on a z-score: +1 long spread (z < -entry until z >= -exit), -1 short spread (z > entry until
    z <= exit), 0 flat.  NaN z -> NaN (not live)."""
    T = len(z)
    s = np.full(T, np.nan)
    st = 0.0
    for t in range(T):
        if np.isnan(z[t]):
            st = 0.0
            continue
        if st == 0.0:
            if z[t] > entry:
                st = -1.0
            elif z[t] < -entry:
                st = 1.0
        elif st > 0:
            if z[t] >= -exitv:
                st = 0.0
        else:
            if z[t] <= exitv:
                st = 0.0
        s[t] = st
    return s


@numba.njit(cache=True)
def band_weights(w, band):
    """Vol-target weights with a no-trade band: keep the previous target unless the new one differs by > band."""
    T = len(w)
    out = np.full(T, np.nan)
    prev = np.nan
    for t in range(T):
        if np.isnan(w[t]):
            prev = np.nan
            continue
        if np.isnan(prev) or abs(w[t] - prev) > band:
            prev = w[t]
        out[t] = prev
    return out


# =============================================================================================== helpers
def shift_rows(X: np.ndarray, k: int) -> np.ndarray:
    """Row shift down by k (X[t] -> row t+k), NaN filled."""
    out = np.full_like(X, np.nan, dtype=float)
    if k == 0:
        return X.astype(float).copy()
    out[k:] = X[:-k]
    return out


def trailing_ret(PI: np.ndarray, Lb: int) -> np.ndarray:
    out = np.full_like(PI, np.nan)
    out[Lb:] = PI[Lb:] / PI[:-Lb] - 1
    return out


def rolling_mean(X: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(X).rolling(w, min_periods=w).mean().to_numpy()


def sgn(x: np.ndarray) -> np.ndarray:
    return np.where(np.isnan(x), np.nan, np.sign(x))


def hold_from(W: np.ndarray, reb_idx: np.ndarray) -> np.ndarray:
    """Targets updated only at rebalance dates (rows reb_idx) and held in between; rows before the first rebalance
    with a valid target are NaN."""
    T = W.shape[0]
    mark = np.full(T, -1, dtype=np.int64)
    mark[reb_idx] = reb_idx
    last = pd.Series(np.where(mark >= 0, mark, np.nan)).ffill().to_numpy()
    out = np.full_like(W, np.nan)
    ok = np.isfinite(last)
    out[ok] = W[last[ok].astype(np.int64)]
    return out


# =============================================================================================== main
def main():
    P = L.load_panels()
    cal, tick, cat, lev = P["cal"], P["tick"], P["cat"], P["lev"]
    T, n = len(cal), len(tick)
    ix = {t: j for j, t in enumerate(tick)}
    R, RON, RID, RF, PI, first = P["R"], P["RON"], P["RID"], P["RF"], P["PI"], P["first"]
    Rz = np.nan_to_num(R)
    RLIVE = np.where(np.arange(T)[:, None] >= first[None, :], Rz, np.nan)   # finite from the first return on
    c_hi = np.array([L.table_cost(t)[1] for t in tick]) * 1e-4
    c_lo = np.array([L.table_cost(t)[0] for t in tick]) * 1e-4
    bw = np.array([L.borrow_rate(cat[t]) for t in tick])
    me_idx = L.month_end_idx(cal)
    we_idx = L.week_end_idx(cal)
    dates = pd.Series(cal)
    live_instr = np.zeros((T, n), dtype=bool)          # instrument has a price (PI finite) at t
    live_instr[:] = np.isfinite(PI)

    specs = []   # each: dict(id, family, sub, kind, instr(list of tickers), params, lagshift, make)

    def add(cid, fam, sub, kind, instr, params, lagshift, make):
        specs.append({"id": cid, "family": fam, "sub": sub, "kind": kind, "instr": list(instr), "params": params,
                      "lagshift": lagshift, "make": make})

    # ------------------------------------------------------------------ F1 time-series trend
    LBS = [5, 10, 21, 63, 126, 252]
    f1_1x = [t for t in tick if cat[t] in ("etf", "vol_etp", "crypto") and t != "FBTC"]
    f1_letf = ["UPRO", "TQQQ", "UDOW", "MIDU", "TNA", "TECL", "SOXL", "FAS", "ERX", "DRN", "YINN", "RETL", "NUGT",
               "CURE", "JNUG", "LABU", "GUSH", "NAIL", "DPST", "DFEN", "UTSL", "WANT", "UCO", "UGL", "AGQ", "BOIL",
               "TMF"]
    TRET = {Lb: trailing_ret(PI, Lb) for Lb in LBS + [1]}

    def f1_make(j, Lb, mode):
        def mk():
            s = sgn(TRET[Lb][:, j])
            W = s if mode == "LS" else np.where(np.isnan(s), np.nan, (s > 0).astype(float))
            return {"W": W[:, None]}
        return mk

    for t in f1_1x + f1_letf:
        j = ix[t]
        for Lb in LBS:
            for mode in (("LF", "LS") if t in f1_1x else ("LF",)):
                add(f"F1_{t}_L{Lb}_{mode}", "F1", "trend", "close", [t], {"L": Lb, "mode": mode}, 1,
                    f1_make(j, Lb, mode))

    # ------------------------------------------------------------------ F2 cross-sectional momentum / reversal
    GROUPS = {
        "SECT": ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "XLRE", "XLC"],
        "IND": ["SMH", "IGV", "IBB", "XBI", "KBE", "KRE", "XOP", "OIH", "GDX", "XHB", "ITB", "XRT", "ITA", "IYR", "IYT",
                "XES", "XME", "XPH", "XSD", "XTL", "XTN", "XAR", "XHE", "XSW"],
        "CTRY": ["SPY", "EFA", "EEM", "EWJ", "EWG", "EWZ", "FXI", "INDA", "KWEB"],
        "BOND": ["SHY", "IEF", "TLT", "TIP", "LQD", "HYG", "JNK", "EMB"],
        "CMDFX": ["GLD", "SLV", "USO", "UNG", "DBC", "FXE", "FXB", "FXY", "UUP"],
        "LETFIDX": ["SSO", "QLD", "DDM", "MVV", "UWM", "UPRO", "TQQQ", "UDOW", "MIDU", "TNA"],
        "STYLE": ["SPY", "QQQ", "IWM", "MDY", "IJR", "DIA", "RSP", "MTUM", "QUAL", "VLUE", "USMV", "SPLV", "SPHB",
                  "ARKK"],
        "XASSET": ["SPY", "EFA", "EEM", "IWM", "TLT", "IEF", "LQD", "HYG", "GLD", "DBC", "VNQ", "UUP"],
    }
    XS_L = [1, 5, 21, 63, 126, 252]
    REB = {"D": np.arange(T), "W": we_idx, "M": me_idx}
    xs_cache = {}

    def f2_make(g, Lb, typ, direction, reb):
        def mk():
            key = (g, Lb)
            if key not in xs_cache:
                xs_cache.clear()
                cols = [ix[t] for t in GROUPS[g]]
                TR = TRET[Lb][:, cols]
                xs_cache[key] = {m: xs_weights(TR, 5, m) for m in (0, 1, 2)}
            Wd = xs_cache[key]
            if typ == "TMB":
                W = Wd[0] if direction == "mom" else -Wd[0]
            else:
                W = Wd[1] if direction == "mom" else Wd[2]
            return {"W": hold_from(W, REB[reb])}
        return mk

    for g in GROUPS:
        for Lb in XS_L:
            for typ in ("TMB", "LVM"):
                for direction in ("mom", "rev"):
                    for reb in ("D", "W", "M"):
                        add(f"F2_{g}_L{Lb}_{typ}_{direction}_{reb}", "F2", "xs_" + direction, "close", GROUPS[g],
                            {"group": g, "L": Lb, "type": typ, "dir": direction, "rebalance": reb}, 1,
                            f2_make(g, Lb, typ, direction, reb))

    # ------------------------------------------------------------------ F3 short-term mean reversion
    f3_list = ["SPY", "QQQ", "IWM", "DIA", "MDY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "EFA",
               "EEM", "FXI", "EWJ", "EWZ", "TLT", "IEF", "LQD", "HYG", "GLD", "SLV", "USO", "VNQ", "SMH", "XBI", "KRE",
               "GDX", "XOP", "UUP", "TQQQ", "UPRO", "SOXL"]
    MA = {w: rolling_mean(PI, w) for w in (20, 50)}

    def f3_make(j, sig, mode):
        def mk():
            if sig == "rev1":
                s = -sgn(RLIVE[:, j])
            elif sig == "rev5":
                s = -sgn(TRET[5][:, j])
            else:
                w = int(sig[2:])
                s = -sgn(PI[:, j] / MA[w][:, j] - 1)
            W = s if mode == "LS" else np.where(np.isnan(s), np.nan, np.maximum(s, 0.0))
            return {"W": W[:, None]}
        return mk

    for t in f3_list:
        for sig in ("rev1", "rev5", "ma20", "ma50"):
            for mode in ("LS", "LO"):
                add(f"F3_{t}_{sig}_{mode}", "F3", "meanrev", "close", [t], {"signal": sig, "mode": mode}, 1,
                    f3_make(ix[t], sig, mode))

    # ------------------------------------------------------------------ F4 overnight / intraday / gaps (open-based)
    f4_list = ["SPY", "QQQ", "IWM", "DIA", "MDY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "EFA",
               "EEM", "FXI", "EWJ", "EWZ", "EWG", "TLT", "IEF", "LQD", "HYG", "GLD", "SLV", "USO", "SMH", "XBI", "KRE",
               "GDX", "XOP", "TQQQ", "SQQQ", "UPRO", "SOXL", "SOXS", "TNA", "UVXY", "SVXY"]
    SIG_ON = pd.DataFrame(RON).rolling(20, min_periods=15).std().shift(1).to_numpy()   # known at the open of d

    def f4_make(j, rule):
        def mk():
            has = np.isfinite(PI[:, j]) & (np.arange(T) > first[j])
            live = has.copy()
            if rule in ("GF1", "GC1"):                 # live from the first day the overnight vol is defined
                okv = np.isfinite(SIG_ON[:, j]) & has
                live &= np.arange(T) >= (int(np.argmax(okv)) if okv.any() else T)
            A = np.where(live, 0.0, np.nan)
            B = np.where(live, 0.0, np.nan)
            if rule == "ON":
                A = np.where(live, 1.0, np.nan)
            elif rule == "ID":
                B = np.where(live, 1.0, np.nan)
            else:
                gap = RON[:, j]
                if rule.endswith("0"):
                    cond = np.isfinite(gap) & (np.abs(np.nan_to_num(gap)) > 0)
                else:
                    thr = 0.5 * SIG_ON[:, j]
                    cond = np.isfinite(gap) & np.isfinite(thr) & (np.abs(np.nan_to_num(gap)) > np.nan_to_num(thr))
                sgap = np.where(cond, np.sign(np.nan_to_num(gap)), 0.0)
                pos = -sgap if rule.startswith("GF") else sgap
                B = np.where(live, pos, np.nan)
            return {"A": A[:, None], "B": B[:, None]}
        return mk

    for t in f4_list:
        for rule in ("ON", "ID", "GF0", "GC0", "GF1", "GC1"):
            add(f"F4_{t}_{rule}", "F4", "open", "open", [t], {"rule": rule}, 0, f4_make(ix[t], rule))

    # ------------------------------------------------------------------ F5 calendar (known in advance)
    f5_list = ["SPY", "QQQ", "IWM", "DIA", "TLT", "IEF", "GLD", "EFA", "EEM", "UPRO", "TQQQ", "TMF"]
    dow = cal.dayofweek.to_numpy()
    per = cal.to_period("M")
    rank_in_m = dates.groupby(per).cumcount().to_numpy()                   # 0 = first trading day
    n_in_m = dates.groupby(per).transform("size").to_numpy()
    last_day = rank_in_m == n_in_m - 1
    tom = last_day | (rank_in_m <= 2)
    nxt = np.r_[cal[1:], cal[-1] + pd.Timedelta(days=1)]
    unsched = set(pd.to_datetime(L.UNSCHEDULED_CLOSURES))
    prehol = np.zeros(T, dtype=bool)
    for k in range(T - 1):
        gap_days = pd.bdate_range(cal[k] + pd.Timedelta(days=1), nxt[k] - pd.Timedelta(days=1))
        if len(gap_days) > 0 and not any(d in unsched for d in gap_days):
            prehol[k] = True
    fomc = pd.to_datetime(pd.read_csv(L.CLEAN / "fomc_dates.csv")["date"])
    fomc_day = cal.isin(fomc)
    fomc_eve = np.r_[fomc_day[1:], False]
    # option expiration week: Mon-Fri week containing the 3rd Friday of the month
    opex = np.zeros(T, dtype=bool)
    for ym in pd.period_range(cal[0].to_period("M"), cal[-1].to_period("M"), freq="M"):
        d1 = ym.to_timestamp()
        fri = pd.date_range(d1, d1 + pd.offsets.MonthEnd(0), freq="W-FRI")
        if len(fri) >= 3:
            f3 = fri[2]
            opex |= (cal >= f3 - pd.Timedelta(days=4)) & (cal <= f3)
    CAL_RULES = {"MON": dow == 0, "TUE": dow == 1, "WED": dow == 2, "THU": dow == 3, "FRI": dow == 4, "TOM": tom,
                 "PREHOL": prehol, "FOMC": fomc_day, "FOMCEVE": fomc_eve, "OPEXWK": opex, "MEND": last_day}
    fomc_start = cal.searchsorted(pd.Timestamp("1994-02-01"))

    def f5_make(j, rule):
        def mk():
            ind = CAL_RULES[rule].astype(float)
            live = np.arange(T) > first[j]
            if rule.startswith("FOMC"):
                live &= np.arange(T) >= fomc_start
            TAU = np.where(live, ind, np.nan)
            return {"TAU": TAU[:, None]}
        return mk

    for t in f5_list:
        for rule in CAL_RULES:
            add(f"F5_{t}_{rule}", "F5", "calendar", "close", [t], {"rule": rule}, 0, f5_make(ix[t], rule))

    # ------------------------------------------------------------------ F6 cross-asset lead-lag
    base_t = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "IWM", "EFA", "EEM", "FXI", "EWJ", "GLD",
              "HYG", "IEF", "SMH", "GDX", "USO"]
    vix = P["vix"]
    dlvix = np.full(T, np.nan)
    dlvix[1:] = np.log(vix[1:] / vix[:-1])
    SIGS = {"SPY": RLIVE[:, ix["SPY"]], "QQQ": RLIVE[:, ix["QQQ"]], "TLT": RLIVE[:, ix["TLT"]], "VIX": dlvix}

    def f6_make(sname, j, direction):
        def mk():
            s = sgn(SIGS[sname]) * (1.0 if direction == "fol" else -1.0)
            W = np.where(np.isfinite(s) & live_instr[:, j], s, np.nan)
            return {"W": W[:, None]}
        return mk

    for sname in SIGS:
        targets = base_t + [x for x in ("SPY", "QQQ", "TLT") if x != sname]
        for t in targets:
            for direction in ("fol", "fade"):
                add(f"F6_{sname}_to_{t}_{direction}", "F6", "leadlag_close", "close", [t],
                    {"signal": sname, "target": t, "dir": direction}, 1, f6_make(sname, ix[t], direction))

    def f6on_make(sname, j, direction, lag):
        def mk():
            s = sgn(SIGS[sname]) * (1.0 if direction == "fol" else -1.0)
            s = shift_rows(s[:, None], 1 + lag)[:, 0]            # signal at close d-1-lag -> overnight of day d
            live = np.isfinite(s) & np.isfinite(PI[:, j]) & (np.arange(T) > first[j])
            A = np.where(live, s, np.nan)
            B = np.where(live, 0.0, np.nan)
            return {"A": A[:, None], "B": B[:, None]}
        return mk

    for sname in ("SPY", "QQQ"):
        for t in ("EEM", "FXI", "EWJ", "EWG", "EFA", "EWZ", "INDA", "KWEB"):
            for direction in ("fol", "fade"):
                add(f"F6on_{sname}_to_{t}_{direction}", "F6", "leadlag_overnight", "open", [t],
                    {"signal": sname, "target": t, "dir": direction, "hold": "overnight"}, 1,
                    {1: f6on_make(sname, ix[t], direction, 1), 0: f6on_make(sname, ix[t], direction, 0)})

    btc_wk = P["btc_wk"]
    btc_start = int(np.argmax(np.isfinite(btc_wk)))

    def f6btc_make(j, direction, ex):
        def mk():
            s = np.where(np.isfinite(btc_wk), np.sign(btc_wk), 0.0) * (1.0 if direction == "fol" else -1.0)
            live = (np.arange(T) >= btc_start) & np.isfinite(PI[:, j]) & (np.arange(T) > first[j])
            if ex == "ID":
                A = np.where(live, 0.0, np.nan)
                B = np.where(live, s, np.nan)
                return {"A": A[:, None], "B": B[:, None]}
            TAU = np.where(live, shift_rows(s[:, None], 1)[:, 0], np.nan)      # Monday close -> Tuesday close
            return {"TAU": TAU[:, None]}
        return mk

    for t in ("SPY", "QQQ", "IWM", "ARKK", "SMH", "GBTC", "BITO"):
        for direction in ("fol", "fade"):
            for ex in ("ID", "NX"):
                add(f"F6btc_to_{t}_{direction}_{ex}", "F6", "btc_weekend", "open" if ex == "ID" else "close", [t],
                    {"signal": "BTC_weekend", "target": t, "dir": direction, "exec": ex}, 0,
                    f6btc_make(ix[t], direction, ex))

    # ------------------------------------------------------------------ F7 volatility
    rho = P["vix"] / P["vix3m"]
    rho5 = pd.Series(rho).rolling(5, min_periods=5).mean().to_numpy()
    VRULES = {  # name: (instruments, weight when rho < theta, weight otherwise, thresholds)
        "SVXYlong_flat": (["SVXY"], [1.0], [0.0], (0.90, 0.95, 1.00)),
        "SVXYlong_elseVIXY": (["SVXY", "VIXY"], [1.0, 0.0], [0.0, 1.0], (0.90, 0.95, 1.00)),
        "VIXYshort_flat": (["VIXY"], [-1.0], [0.0], (0.90, 0.95, 1.00)),
        "VIXYshort_elselong": (["VIXY"], [-1.0], [1.0], (0.90, 0.95, 1.00)),
        "UVXYshort_flat": (["UVXY"], [-1.0], [0.0], (0.90, 0.95, 1.00)),
        "VIXMshort_flat": (["VIXM"], [-1.0], [0.0], (0.90, 0.95, 1.00)),
        "SVIXlong_flat": (["SVIX"], [1.0], [0.0], (0.90, 0.95, 1.00)),
        "VIXYlong_backw": (["VIXY"], [0.0], [1.0], (1.00, 1.05, 1.10)),
    }

    def f7a_make(cols, w_in, w_out, th, smooth):
        def mk():
            r_ = rho5 if smooth else rho
            ok = np.isfinite(r_)
            for j in cols:
                ok &= live_instr[:, j]
            below = r_ < th
            W = np.where(below[:, None], np.array(w_in)[None, :], np.array(w_out)[None, :]).astype(float)
            W[~ok] = np.nan
            return {"W": W}
        return mk

    for rname, (ins, w_in, w_out, ths) in VRULES.items():
        for th in ths:
            for smooth in (False, True):
                add(f"F7_VTS_{rname}_th{th:.2f}_{'ma5' if smooth else 'raw'}", "F7", "vix_term", "close", ins,
                    {"rule": rname, "theta": th, "smooth": "ma5" if smooth else "raw"}, 1,
                    f7a_make([ix[x] for x in ins], w_in, w_out, th, smooth))

    VOLT = {"SPY": (0.10, 0.15), "QQQ": (0.10, 0.15), "IWM": (0.10, 0.15), "TLT": (0.10, 0.15), "GLD": (0.10, 0.15),
            "TQQQ": (0.20, 0.30, 0.40), "UPRO": (0.20, 0.30, 0.40), "TNA": (0.20, 0.30, 0.40)}
    RV = {w: pd.DataFrame(RLIVE).rolling(w, min_periods=w).std().to_numpy() * np.sqrt(252) for w in (21, 63)}

    def f7b_make(j, tv, vw):
        def mk():
            w = np.minimum(tv / RV[vw][:, j], 1.0)
            return {"W": band_weights(w, 0.05)[:, None]}
        return mk

    for t, tvs in VOLT.items():
        for tv in tvs:
            for vw in (21, 63):
                add(f"F7_VT_{t}_tv{int(tv * 100)}_v{vw}", "F7", "vol_target", "close", [t],
                    {"target_vol": tv, "vol_window": vw}, 1, f7b_make(ix[t], tv, vw))

    # ------------------------------------------------------------------ F8 pairs
    PAIRS = [("XLK", "QQQ", 1), ("GLD", "GDX", 1), ("USO", "XOP", 1), ("SMH", "SOXX", 1), ("KBE", "KRE", 1),
             ("GDX", "GDXJ", 1), ("IBB", "XBI", 1), ("XLE", "XOP", 1), ("XLE", "OIH", 1), ("HYG", "JNK", 1),
             ("IEF", "TLT", 1), ("SPY", "RSP", 1), ("XHB", "ITB", 1), ("GLD", "SLV", 1), ("IWM", "IJR", 1),
             ("VNQ", "IYR", 1), ("QQQ", "TQQQ", 3), ("SPY", "UPRO", 3), ("SOXX", "SOXL", 3), ("IWM", "TNA", 3),
             ("TLT", "TMF", 3)]
    LPI = np.log(PI)

    def f8_make(ja, jb, hh, win, e, x):
        def mk():
            s = hh * LPI[:, ja] - LPI[:, jb]
            ss = pd.Series(s)
            mu = ss.rolling(win, min_periods=win).mean()
            sd = ss.rolling(win, min_periods=win).std()
            z = ((ss - mu) / sd).to_numpy()
            st = pair_positions(z, e, x)
            wa, wb = hh / (hh + 1.0), -1.0 / (hh + 1.0)          # long spread = +a, -b, beta-neutral, gross 1
            W = np.column_stack([st * wa, st * wb])
            return {"W": W}
        return mk

    for a, b, hh in PAIRS:
        for win in (20, 60):
            for e in (1.5, 2.0):
                for x in (0.0, 0.5):
                    add(f"F8_{a}_{b}_w{win}_e{e}_x{x}", "F8", "pairs", "close", [a, b],
                        {"a": a, "b": b, "hedge": hh, "window": win, "entry": e, "exit": x}, 1,
                        f8_make(ix[a], ix[b], hh, win, e, x))

    # ------------------------------------------------------------------ allocate
    if os.environ.get("P2_SUBSET"):                    # profiling only: every k-th candidate
        specs = specs[::int(os.environ["P2_SUBSET"])]
    N = len(specs)
    fam_counts = pd.Series([s["family"] for s in specs]).value_counts().sort_index().to_dict()
    log(f"candidates: N={N}  by family {fam_counts}")
    close_cols = sum(len(s["instr"]) for s in specs if s["kind"] == "close")
    open_cols = sum(len(s["instr"]) for s in specs if s["kind"] == "open")
    log(f"position columns: close {close_cols}, open {open_cols}")

    def mm(name, shape):
        return np.lib.format.open_memmap(L.CACHE / f"{name}.npy", mode="w+", dtype=np.float32, shape=shape)

    # candidate-major layout: row c = candidate c's daily series (contiguous writes and per-candidate reads).
    # Files are created once and then written batch by batch through short-lived maps so that mapped pages do not
    # accumulate in the resident set.
    QS = ("gross", "chi", "clo", "bor", "borf", "to")
    for lag in (1, 0):
        for q in QS:
            del_ = mm(f"lib_{q}{lag}", (N, T)); del del_
        del_ = mm(f"pos_close_lag{lag}", (close_cols, T)); del del_
        del_ = mm(f"pos_openA_lag{lag}", (max(open_cols, 1), T)); del del_
        del_ = mm(f"pos_openB_lag{lag}", (max(open_cols, 1), T)); del del_
    BATCH = 200
    buf = {}

    def flush_batch(c_lo_, c_hi_, p_lo, p_hi, o_lo, o_hi):
        for lag in (1, 0):
            for q in QS:
                f = np.load(L.CACHE / f"lib_{q}{lag}.npy", mmap_mode="r+")
                f[c_lo_:c_hi_] = np.stack(buf[(q, lag)])
                f.flush()
                del f
            if p_hi > p_lo:
                f = np.load(L.CACHE / f"pos_close_lag{lag}.npy", mmap_mode="r+")
                f[p_lo:p_hi] = np.concatenate(buf[("H", lag)], axis=0)
                f.flush()
                del f
            if o_hi > o_lo:
                for key, nm in (("A", "pos_openA"), ("B", "pos_openB")):
                    f = np.load(L.CACHE / f"{nm}_lag{lag}.npy", mmap_mode="r+")
                    f[o_lo:o_hi] = np.concatenate(buf[(key, lag)], axis=0)
                    f.flush()
                    del f
        buf.clear()

    col_instr_close = np.zeros(close_cols, dtype=np.int32)
    col_instr_open = np.zeros(max(open_cols, 1), dtype=np.int32)
    meta_rows = []
    pc, po = 0, 0
    b_c, b_p, b_o = 0, 0, 0          # batch start: candidate, close column, open column
    for c, s in enumerate(specs):
        cols = np.array([ix[t] for t in s["instr"]])
        m = len(cols)
        mk = s["make"]
        res_once = None
        fd = None
        for lag in (1, 0):
            if isinstance(mk, dict):                 # lag-specific construction (close signal, open-based holding)
                res = mk[lag]()
            else:                                     # signal-dated W (shifted below) or lag-free TAU / A,B
                if res_once is None:
                    res_once = mk()
                res = res_once
            if s["kind"] == "close":
                if "W" in res:
                    if s["lagshift"] != 1:
                        raise RuntimeError("signal-dated W needs lagshift 1")
                    TAU = shift_rows(res["W"], 1 + lag)
                else:
                    TAU = res["TAU"]
                Hb = np.empty((T, m), dtype=np.float32)
                o = close_kernel(np.ascontiguousarray(TAU, dtype=np.float64), np.ascontiguousarray(Rz[:, cols]), RF,
                                 c_hi[cols], c_lo[cols], bw[cols], BAND, Hb)
                buf.setdefault(("H", lag), []).append(Hb.T.copy())
            else:
                A, B = res["A"], res["B"]
                Ab = np.empty((T, m), dtype=np.float32)
                Bb = np.empty((T, m), dtype=np.float32)
                o = open_kernel(np.ascontiguousarray(A, dtype=np.float64), np.ascontiguousarray(B, dtype=np.float64),
                                np.ascontiguousarray(RON[:, cols]), np.ascontiguousarray(RID[:, cols]), RF,
                                c_hi[cols], c_lo[cols], bw[cols], Ab, Bb)
                buf.setdefault(("A", lag), []).append(Ab.T.copy())
                buf.setdefault(("B", lag), []).append(Bb.T.copy())
            for q, k in (("gross", 0), ("chi", 1), ("clo", 2), ("bor", 3), ("borf", 4), ("to", 5)):
                buf.setdefault((q, lag), []).append(o[:, k].astype(np.float32))
            if lag == 1:
                live = np.isfinite(o[:, 0])
                fd = cal[int(np.argmax(live))] if live.any() else None
                if live.any():                        # once live, a candidate must stay live (no gaps)
                    f0 = int(np.argmax(live))
                    if not live[f0:].all():
                        raise RuntimeError(f"{s['id']}: gap in live period")
        if s["kind"] == "close":
            col_instr_close[pc:pc + m] = cols
            c0, c1 = pc, pc + m
            pc += m
        else:
            col_instr_open[po:po + m] = cols
            c0, c1 = po, po + m
            po += m
        meta_rows.append({"id": s["id"], "family": s["family"], "sub": s["sub"], "kind": s["kind"],
                          "instruments": ";".join(s["instr"]), "parameters": json.dumps(s["params"]),
                          "first_date": str(fd.date()) if fd is not None else "", "col_start": c0, "col_end": c1,
                          "lagshift": s["lagshift"],
                          "leveraged": any(cat[t] != "etf" for t in s["instr"])})
        if (c + 1) % BATCH == 0 or c == N - 1:
            flush_batch(b_c, c + 1, b_p, pc, b_o, po)
            b_c, b_p, b_o = c + 1, pc, po
        if c % 250 == 0:
            log(f"  built {c}/{N} ({s['id']})")
    OUT = {f"{q}{lag}": np.load(L.CACHE / f"lib_{q}{lag}.npy", mmap_mode="r") for lag in (1, 0) for q in QS}
    np.save(L.CACHE / "col_instr_close.npy", col_instr_close)
    np.save(L.CACHE / "col_instr_open.npy", col_instr_open)
    meta = pd.DataFrame(meta_rows)
    meta.to_csv(L.CLEAN / "p2_library_meta.csv", index=False)
    inst = pd.DataFrame({"ticker": tick, "category": [cat[t] for t in tick], "cost_hi_bp": c_hi * 1e4,
                         "cost_lo_bp": c_lo * 1e4, "borrow": bw})
    inst.to_csv(L.CACHE / "instruments.csv", index=False)
    pd.DataFrame({"date": cal, "rf": RF}).to_parquet(L.CACHE / "calendar_rf.parquet")
    log("library computed; writing parquet outputs")

    # ------------------------------------------------------------------ primary parquet outputs
    G1 = OUT["gross1"]
    NET1 = np.lib.format.open_memmap(L.CACHE / "lib_net1.npy", mode="w+", dtype=np.float32, shape=(N, T))
    NET0 = np.lib.format.open_memmap(L.CACHE / "lib_net0.npy", mode="w+", dtype=np.float32, shape=(N, T))
    for a in range(0, N, 500):
        b = min(N, a + 500)
        NET1[a:b] = G1[a:b] - OUT["chi1"][a:b] - OUT["bor1"][a:b]
        NET0[a:b] = OUT["gross0"][a:b] - OUT["chi0"][a:b] - OUT["bor0"][a:b]
    NET1.flush()
    NET0.flush()
    pd.DataFrame(np.asarray(NET1).T, index=cal, columns=meta["id"]).to_parquet(L.CLEAN / "p2_library_net_d.parquet")
    pd.DataFrame(np.asarray(G1).T, index=cal, columns=meta["id"]).to_parquet(L.CLEAN / "p2_library_gross_d.parquet")
    log("parquet written")

    # ------------------------------------------------------------------ summary statistics
    ev = (cal >= pd.Timestamp(L.EVAL_START))
    summ = {}
    sr_net = np.full(N, np.nan)
    sr_gross = np.full(N, np.nan)
    sr_net0 = np.full(N, np.nan)
    to_mean = np.full(N, np.nan)
    for c in range(N):
        x = np.asarray(NET1[c, ev], dtype=float)
        ok = np.isfinite(x)
        if ok.sum() >= 252 and np.nanstd(x) > 0:
            g = np.asarray(G1[c, ev], dtype=float)
            x0 = np.asarray(NET0[c, ev], dtype=float)
            sr_net[c] = np.nanmean(x) / np.nanstd(x) * np.sqrt(252)
            sr_gross[c] = np.nanmean(g) / np.nanstd(g) * np.sqrt(252)
            sr_net0[c] = np.nanmean(x0) / np.nanstd(x0) * np.sqrt(252) if np.nanstd(x0) > 0 else np.nan
            to_mean[c] = np.nanmean(np.asarray(OUT["to1"][c, ev], dtype=float))
    meta["sr_net_2008_2026"] = sr_net
    meta["sr_gross_2008_2026"] = sr_gross
    meta["sr_net_lag0_2008_2026"] = sr_net0
    meta["turnover_per_day"] = to_mean
    meta.to_csv(L.CACHE / "library_meta_with_stats.csv", index=False)
    for fam, g in meta.groupby("family"):
        fd = pd.to_datetime(g["first_date"].replace("", np.nan))
        summ[fam] = {"n": int(len(g)), "first_date_min": str(fd.min().date()), "first_date_median": str(fd.median().date()),
                     "first_date_max": str(fd.max().date()),
                     "n_with_2008_2026_stats": int(g["sr_net_2008_2026"].notna().sum()),
                     "median_sr_net_2008_2026": float(g["sr_net_2008_2026"].median()),
                     "median_sr_gross_2008_2026": float(g["sr_gross_2008_2026"].median()),
                     "median_sr_net_lag0_2008_2026": float(g["sr_net_lag0_2008_2026"].median()),
                     "frac_sr_net_gt0": float((g["sr_net_2008_2026"] > 0).mean()),
                     "frac_sr_net_gt0_5": float((g["sr_net_2008_2026"] > 0.5).mean()),
                     "max_sr_net": float(g["sr_net_2008_2026"].max()),
                     "best_id": str(g.loc[g["sr_net_2008_2026"].idxmax(), "id"]) if g["sr_net_2008_2026"].notna().any() else None,
                     "median_turnover_per_day": float(g["turnover_per_day"].median()),
                     "subfamilies": g["sub"].value_counts().to_dict()}
    log("family summaries done")

    # ------------------------------------------------------------------ effective number of strategies
    neff = {}
    for lab, (a, b) in {"2012_2026": ("2012-01-01", "2026-12-31"), "2008_2026": ("2008-01-01", "2026-12-31")}.items():
        rows = (cal >= pd.Timestamp(a)) & (cal <= pd.Timestamp(b))
        X = np.asarray(NET1[:, rows], dtype=np.float64).T
        okc = np.isfinite(X).all(0) & (X.std(0) > 0)
        X = X[:, okc]
        X = (X - X.mean(0)) / X.std(0)
        C = X.T @ X / (X.shape[0] - 1)
        ev_ = np.linalg.eigvalsh(C)
        ev_ = np.clip(ev_, 0, None)
        neff[lab] = {"n_candidates_live_whole_period": int(okc.sum()),
                     "n_eff_participation": float(ev_.sum() ** 2 / (ev_ ** 2).sum()),
                     "top_eigenvalue_share": float(ev_[-1] / ev_.sum()),
                     "n_eig_for_50pct_var": int(np.searchsorted(np.cumsum(ev_[::-1]) / ev_.sum(), 0.5) + 1),
                     "n_eig_for_90pct_var": int(np.searchsorted(np.cumsum(ev_[::-1]) / ev_.sum(), 0.9) + 1),
                     "mean_abs_offdiag_corr": float((np.abs(C).sum() - np.trace(C)) / (C.shape[0] * (C.shape[0] - 1)))}
        # by family (same period)
        fams = meta["family"].to_numpy()[okc]
        neff[lab]["by_family"] = {}
        for fam in sorted(set(fams)):
            sel = fams == fam
            if sel.sum() < 3:
                continue
            Cf = C[np.ix_(sel, sel)]
            e2 = np.clip(np.linalg.eigvalsh(Cf), 0, None)
            neff[lab]["by_family"][fam] = {"n": int(sel.sum()), "n_eff": float(e2.sum() ** 2 / (e2 ** 2).sum())}
        del X, C
        log(f"N_eff {lab}: {neff[lab]['n_eff_participation']:.1f} of {neff[lab]['n_candidates_live_whole_period']}")

    # count of candidates live over time
    live_counts = {str(y): int(np.isfinite(np.asarray(NET1[:, cal.year == y])).any(1).sum()) for y in range(1993, 2027)}
    res = {
        "what": "P2 candidate library: generic simple strategies on tradable instruments (no single stocks)",
        "n": N, "families": summ, "family_counts": fam_counts,
        "n_eff": neff, "candidates_live_by_year": live_counts,
        "position_columns": {"close": close_cols, "open": open_cols},
        "masked_open_instrument_days": P["n_masked_opens"],
        "cost_table": {"source": "table_cost() copied from experiments/N2V_verify.py", "primary": "HIGH",
                       "stress": "2x HIGH", "optimistic": "LOW",
                       "per_instrument_hi_bp": {t: float(c_hi[ix[t]] * 1e4) for t in tick}},
        "borrow": "1%/yr non-leveraged ETFs; 5%/yr leveraged/inverse ETFs, volatility ETPs and crypto",
        "execution": {"close_based": "primary lag 1 (signal close t, trade close t+1); lag0 upper bound stored",
                      "calendar": "known in advance, same in both", "open_based": "trade at the stated open",
                      "drift_band": BAND},
        "n_variants": {"library_candidates": N},
        "runtime_s": time.time() - T0,
    }
    L.save_json(res, NAME)
    log("done")


if __name__ == "__main__":
    main()
