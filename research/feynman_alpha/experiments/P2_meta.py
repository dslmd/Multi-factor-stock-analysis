#!/usr/bin/env python3
"""P2_meta: the user's plan, tested directly.  Every month-end, re-discover which library strategies worked over the
last W trading days, trade the top ones for the next H days, repeat.

Walk-forward (no look-ahead): selection at month-end t uses candidate net returns realised through t; the book earns
from t+1.  Candidates keep their own 1-day implementation lag (primary), so joining a candidate at close t only needs
positions that were already decided.

Grid (504 configurations):
  W in 21, 63, 126, 252, 504, 756, 1260 trading days (full window required, >= 5 non-zero days)
  selection: top-k by trailing-W net Sharpe, k in 1, 5, 10, 25, 50, or all with trailing t > 2
  weights: inverse trailing volatility (cap 25% per strategy) or equal
  H in 21, 63, 126 days = books held 1, 3, 6 months, one new book per month (overlapping books, equal book weights)
  sign flipping allowed (rank by the better of the candidate and its mirror, mirror pays its own costs/borrow) or not
Meta-level costs: instrument-level net positions are built from the selected candidates' positions (offsetting
positions net out), trades = change vs drifted positions at the close (+ open trades of open-based candidates);
cost = one-way shared-table cost x trade; borrow on net short positions held overnight.
PRE-REGISTERED PRIMARY: W=126, H=21, k=10, inverse-vol, no flip, lag-1, HIGH costs, evaluation 2008-01..2026-12.
Baselines: (a) equal weight of all eligible candidates, (b) random top-10 (1,000 draws), (c) expanding-window
selection, (d) SPY buy-and-hold, (e) 60/40 SPY/IEF.  Inference: month-block bootstrap (block 6) and deflated Sharpe.

Writes results/P2_meta.json, data/cache_P2/meta_daily.parquet, data/cache_P2/trail_net1.npz.
Run:  cd research/feynman_alpha && nice -n 10 python3 experiments/P2_meta.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numba  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as st  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import P2_lib as L  # noqa: E402

T0 = time.time()
NAME = "P2_meta"
KS = [1, 5, 10, 25, 50, "t2"]
HS = [21, 63, 126]
WEIGHTS = ["ivol", "eq"]
FLIPS = [False, True]
PRIMARY = {"W": 126, "k": 10, "weight": "ivol", "H": 21, "flip": False}
CRYPTO_TICKERS = {"BTC-USD", "ETH-USD", "SOL-USD", "GBTC", "BITO", "IBIT", "ETHA", "FBTC"}
CAP = 0.25
N_RANDOM = 1000
N_BOOT = 2000


def log(*a):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"[{time.time() - T0:7.1f}s | {rss:6.0f} MB]", *a, flush=True)


# =============================================================================================== kernels
@numba.njit(cache=True)
def meta_positions(md0, md1, ptr, cands, alphas, kind, c0, c1, ci_close, ci_open, H, A, B, gross, chi, bor, borf,
                   n_instr, T):
    """Aggregate selected candidates (constant weights alpha within each holding month; alpha < 0 = flipped) into
    meta gross return, candidate-level (un-netted) cost and borrow, and instrument-level positions."""
    G = np.zeros(T)
    ncost = np.zeros(T)
    nbor = np.zeros(T)
    PC = np.zeros((T, n_instr))
    PA = np.zeros((T, n_instr))
    PB = np.zeros((T, n_instr))
    active = np.zeros(T, dtype=np.bool_)
    nbad = 0
    for j in range(len(md0)):
        d0 = md0[j]
        d1 = md1[j]
        for d in range(d0, d1):
            active[d] = True
        for q in range(ptr[j], ptr[j + 1]):
            c = cands[q]
            a = alphas[q]
            for d in range(d0, d1):
                g = gross[c, d]
                if np.isnan(g):
                    nbad += 1
                    continue
                G[d] += a * g
                ncost[d] += abs(a) * chi[c, d]
                if a > 0:
                    nbor[d] += a * bor[c, d]
                else:
                    nbor[d] += -a * borf[c, d]
            if kind[c] == 0:
                for col in range(c0[c], c1[c]):
                    i = ci_close[col]
                    for d in range(d0, d1):
                        h = H[col, d]
                        if not np.isnan(h):
                            PC[d, i] += a * h
            else:
                for col in range(c0[c], c1[c]):
                    i = ci_open[col]
                    for d in range(d0, d1):
                        x = A[col, d]
                        y = B[col, d]
                        if not np.isnan(x):
                            PA[d, i] += a * x
                        if not np.isnan(y):
                            PB[d, i] += a * y
    return G, ncost, nbor, PC, PA, PB, active, nbad


def meta_costs(G, PC, PA, PB, Rz, RF, cvec, bvec):
    """Instrument-level netted trades: close trade = target - drifted previous position (+ open-based close legs);
    open trade = intraday - overnight position of open-based candidates.  Returns cost, borrow, turnover (daily)."""
    Gt = RF + G
    drift = np.zeros_like(PC)
    drift[1:] = PC[:-1] * (1.0 + Rz[:-1]) / np.maximum(1.0 + Gt[:-1], 0.05)[:, None]
    dclose = PC - drift
    dclose[1:] += PA[1:] - PB[:-1]
    dclose[0] += PA[0]
    dopen = PB - PA
    trade = np.abs(dclose) + np.abs(dopen)
    cost = trade @ cvec
    borrow = np.maximum(-(PC + PA), 0.0) @ bvec / 252.0
    return cost, borrow, trade.sum(1), np.abs(dclose) @ np.ones(PC.shape[1])


# =============================================================================================== selection
def inv_vol_weights(sd: np.ndarray, cap: float = CAP) -> np.ndarray:
    w = 1.0 / sd
    w = w / w.sum()
    n = len(w)
    cap = max(cap, 1.0 / n)
    for _ in range(50):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        free = ~over & (w < cap - 1e-12)
        if not free.any():
            break
        w[free] += excess * w[free] / w[free].sum()
    return w / w.sum()


def select_books(score, sign, sd, tstat, elig, k, weight, rng=None):
    """Per formation month: (candidate ids, signed weights).  score/sign/sd/tstat/elig: (n_me, N)."""
    books = []
    for m in range(score.shape[0]):
        el = np.where(elig[m])[0]
        if len(el) == 0:
            books.append((np.zeros(0, np.int64), np.zeros(0)))
            continue
        if rng is not None:
            sel = rng.choice(el, size=min(k, len(el)), replace=False)
        elif k == "t2":
            sel = el[tstat[m, el] > 2.0]
        else:
            s = score[m, el]
            kk = min(k, len(el))
            part = np.argpartition(-s, kk - 1)[:kk]
            sel = el[part]
        if len(sel) == 0:
            books.append((np.zeros(0, np.int64), np.zeros(0)))
            continue
        if weight == "ivol":
            w = inv_vol_weights(sd[m, sel].astype(float))
        else:
            w = np.full(len(sel), 1.0 / len(sel))
        books.append((sel.astype(np.int64), w * sign[m, sel]))
    return books


def combine_books(books, Hm, me_idx, T, first_form=0):
    """Overlapping books: book formed at month-end m is held over the next Hm months; each holding month combines
    the books formed in the previous Hm month-ends with equal weights (empty book = cash)."""
    nme = len(me_idx)
    md0, md1, ptr, cands, alphas = [], [], [0], [], []
    for j in range(first_form + 1, nme + 1):       # holding period after month-end j-1
        d0 = me_idx[j - 1] + 1
        d1 = me_idx[j] + 1 if j < nme else T
        if d0 >= T or d0 >= d1:
            continue
        srcs = [m for m in range(max(first_form, j - Hm), j)]
        acc = {}
        for m in srcs:
            ids, w = books[m]
            for c, a in zip(ids, w):
                acc[c] = acc.get(c, 0.0) + a / len(srcs)
        md0.append(d0)
        md1.append(d1)
        for c, a in acc.items():
            if a != 0.0:
                cands.append(c)
                alphas.append(a)
        ptr.append(len(cands))
    return (np.array(md0, np.int64), np.array(md1, np.int64), np.array(ptr, np.int64), np.array(cands, np.int64),
            np.array(alphas, np.float64))


# =============================================================================================== main
def main():
    P = L.load_panels(verbose=False)
    cal, tick = P["cal"], P["tick"]
    T, n_instr = len(cal), len(tick)
    Rz = np.nan_to_num(P["R"])
    RF = P["RF"]
    meta = pd.read_csv(L.CLEAN / "p2_library_meta.csv")
    N = len(meta)
    inst = pd.read_csv(L.CACHE / "instruments.csv")
    assert list(inst["ticker"]) == list(tick)
    c_hi = inst["cost_hi_bp"].to_numpy() * 1e-4
    c_lo = inst["cost_lo_bp"].to_numpy() * 1e-4
    bvec = inst["borrow"].to_numpy()
    kind = (meta["kind"] == "open").to_numpy().astype(np.int64)
    c0 = meta["col_start"].to_numpy().astype(np.int64)
    c1 = meta["col_end"].to_numpy().astype(np.int64)
    ci_close = np.load(L.CACHE / "col_instr_close.npy").astype(np.int64)
    ci_open = np.load(L.CACHE / "col_instr_open.npy").astype(np.int64)
    me_idx = L.month_end_idx(cal)
    nme = len(me_idx)
    fam = meta["family"].to_numpy()
    LIB, POS = {}, {}

    def open_lag(lag):                       # map a lag's arrays only while they are needed (keeps RSS low)
        LIB[lag] = {q: np.asarray(L.lib(q, lag)) for q in ("gross", "chi", "clo", "bor", "borf")}
        POS[lag] = (np.asarray(np.load(L.CACHE / f"pos_close_lag{lag}.npy", mmap_mode="r")),
                    np.asarray(np.load(L.CACHE / f"pos_openA_lag{lag}.npy", mmap_mode="r")),
                    np.asarray(np.load(L.CACHE / f"pos_openB_lag{lag}.npy", mmap_mode="r")))

    def close_lag(lag):
        LIB.pop(lag, None)
        POS.pop(lag, None)

    ev = (cal >= pd.Timestamp(L.EVAL_START)) & (cal <= pd.Timestamp(L.EVAL_END))
    log(f"N={N}, T={T}, month-ends={nme}")

    # ------------------------------------------------------------------ trailing statistics
    def fn_net(lag, cmult=1.0, low=False, flip=False):
        def f(a, b):                          # fresh short-lived maps per chunk
            g = np.array(L.lib("gross", lag)[a:b], dtype=np.float64)
            c = np.array(L.lib("clo" if low else "chi", lag)[a:b], dtype=np.float64) * cmult
            if flip:
                return -g - c - np.array(L.lib("borf", lag)[a:b], dtype=np.float64)
            return g - c - np.array(L.lib("bor", lag)[a:b], dtype=np.float64)
        return f

    TS = {}
    TS["net1"] = L.trailing_stats(fn_net(1), N, T, me_idx, expanding=True)
    log("trailing stats net (lag1) done")
    TS["flip1"] = L.trailing_stats(fn_net(1, flip=True), N, T, me_idx)
    log("trailing stats flipped done")
    np.savez_compressed(L.CACHE / "trail_net1.npz",
                        **{f"{k}_{W}": TS["net1"][W][k] for W in L.WINDOWS + ["exp"] for k in ("mean", "std", "nvalid",
                                                                                                "nnz")})
    TS["net0"] = L.trailing_stats(fn_net(0), N, T, me_idx, windows=[126])
    TS["net1_2x"] = L.trailing_stats(fn_net(1, cmult=2.0), N, T, me_idx, windows=[126])
    TS["net1_lo"] = L.trailing_stats(fn_net(1, low=True), N, T, me_idx, windows=[126])
    TS["net1_lagsel"] = L.trailing_stats(fn_net(1), N, T, np.maximum(me_idx - 1, 0), windows=[126])
    log("robustness trailing stats done")

    def scores(tskey, W, flip):
        el, sr, tt = L.eligible_sr(TS[tskey][W], W)
        sd = TS[tskey][W]["std"].astype(float)
        sign = np.ones_like(sr)
        if flip:
            elf, srf, ttf = L.eligible_sr(TS["flip1"][W], W)
            useflip = np.nan_to_num(srf, nan=-np.inf) > np.nan_to_num(sr, nan=-np.inf)
            sr = np.where(useflip, srf, sr)
            tt = np.where(useflip, ttf, tt)
            sd = np.where(useflip, TS["flip1"][W]["std"], sd)
            sign = np.where(useflip, -1.0, 1.0)
            el = el | elf
        return np.nan_to_num(sr, nan=-np.inf), sign, sd, np.nan_to_num(tt, nan=-np.inf), el

    # ------------------------------------------------------------------ run one configuration
    def run(books, Hm, lag=1, cost="hi", first_form=0, keep=False):
        md0, md1, ptr, cands, alphas = combine_books(books, Hm, me_idx, T, first_form)
        H, A, B = POS[lag]
        chi_arr = LIB[lag]["clo"] if cost == "lo" else LIB[lag]["chi"]
        G, ncost, nbor, PC, PA, PB, active, nbad = meta_positions(
            md0, md1, ptr, cands, alphas, kind, c0, c1, ci_close, ci_open, H, A, B, LIB[lag]["gross"], chi_arr,
            LIB[lag]["bor"], LIB[lag]["borf"], n_instr, T)
        if nbad:
            raise RuntimeError(f"{nbad} NaN candidate-days inside holding periods")
        cvec = {"hi": c_hi, "lo": c_lo, "2x": 2 * c_hi}[cost]
        if cost == "2x":
            ncost = 2 * ncost
        mcost, mbor, to, to_close = meta_costs(G, PC, PA, PB, Rz, RF, cvec, bvec)
        net = np.where(active, G - mcost - mbor, np.nan)
        gross = np.where(active, G, np.nan)
        naive = np.where(active, G - ncost - nbor, np.nan)
        out = {"net": net, "gross": gross, "naive": naive, "cost": np.where(active, mcost, np.nan),
               "borrow": np.where(active, mbor, np.nan), "to": np.where(active, to, np.nan),
               "ncost": np.where(active, ncost, np.nan), "gross_expo": np.where(active, np.abs(PC + PA).sum(1), np.nan)}
        if keep:
            out["PC"] = PC
            out["alphas"] = (md0, md1, ptr, cands, alphas)
        return out

    def summarize(o, sel_books=None):
        x = o["net"][ev]
        g = o["gross"][ev]
        res = L.perf_block(x, cal[ev])
        res.update({"sharpe_gross": L.sharpe(g), "t_nw_gross": L.nw_t(g),
                    "sharpe_naive_cost": L.sharpe(o["naive"][ev]),
                    "turnover_per_day": float(np.nanmean(o["to"][ev])),
                    "turnover_per_year": float(np.nanmean(o["to"][ev]) * 252),
                    "cost_pct_per_year": float(np.nanmean(o["cost"][ev]) * 252 * 100),
                    "borrow_pct_per_year": float(np.nanmean(o["borrow"][ev]) * 252 * 100),
                    "naive_cost_pct_per_year": float(np.nanmean(o["ncost"][ev]) * 252 * 100),
                    "gross_exposure_mean": float(np.nanmean(o["gross_expo"][ev]))})
        res["by_period"] = {}
        for lab, (a, b) in L.PERIODS.items():
            msk = (cal >= pd.Timestamp(a)) & (cal <= pd.Timestamp(b))
            xx = o["net"][msk]
            if np.isfinite(xx).sum() > 60:
                res["by_period"][lab] = {"sharpe_net": L.sharpe(xx), "sharpe_gross": L.sharpe(o["gross"][msk]),
                                         "t_nw_net": L.nw_t(xx), "mean_net_ann_pct": float(np.nanmean(xx) * 25200),
                                         "n_days": int(np.isfinite(xx).sum())}
        return res

    open_lag(1)
    # ------------------------------------------------------------------ grid
    grid = []
    series = {}
    quick = bool(os.environ.get("P2_QUICK"))
    global N_RANDOM
    if quick:
        N_RANDOM = 20
    for W in ([126] if quick else L.WINDOWS):
        for flip in FLIPS:
            sc, sg, sd, tt, el = scores("net1", W, flip)
            for k in KS:
                for weight in WEIGHTS:
                    books = select_books(sc, sg, sd, tt, el, k, weight)
                    nsel = np.array([len(b[0]) for b in books])
                    for H in HS:
                        o = run(books, H // 21)
                        s = summarize(o)
                        cfg = {"W": W, "k": k, "weight": weight, "H": H, "flip": flip}
                        ev_me = cal[me_idx] >= pd.Timestamp("2007-12-01")
                        s.update(cfg)
                        s["mean_n_selected_eval"] = float(nsel[ev_me].mean())
                        s["frac_months_empty_eval"] = float((nsel[ev_me] == 0).mean())
                        grid.append(s)
                        key = f"W{W}_k{k}_{weight}_H{H}_{'flip' if flip else 'noflip'}"
                        series[key] = o["net"].astype(np.float32)
        log(f"grid W={W} done ({len(grid)} configs)")

    # ------------------------------------------------------------------ primary (+ robustness)
    pk = PRIMARY
    sc, sg, sd, tt, el = scores("net1", pk["W"], False)
    books_p = select_books(sc, sg, sd, tt, el, pk["k"], pk["weight"])
    prim = run(books_p, pk["H"] // 21, keep=True)
    primary = summarize(prim)
    primary["config"] = pk
    # family composition of the primary's selections (eval formation months)
    comp = {}
    ev_me = np.where(cal[me_idx] >= pd.Timestamp("2007-12-01"))[0]
    for m in ev_me:
        ids, w = books_p[m]
        for c, a in zip(ids, w):
            comp[fam[c]] = comp.get(fam[c], 0.0) + abs(a)
    tot = sum(comp.values())
    primary["selected_weight_share_by_family"] = {k_: v / tot for k_, v in sorted(comp.items())}
    # most frequently selected candidates
    cnt = {}
    for m in ev_me:
        for c in books_p[m][0]:
            cnt[c] = cnt.get(c, 0) + 1
    top = sorted(cnt.items(), key=lambda kv: -kv[1])[:20]
    primary["most_selected"] = [{"id": meta["id"][c], "months": int(v)} for c, v in top]
    # month-to-month overlap of the selected set (how fast the "local alpha" set turns over)
    ov = []
    for m in ev_me[1:]:
        a_, b_ = set(books_p[m - 1][0]), set(books_p[m][0])
        if a_ and b_:
            ov.append(len(a_ & b_) / len(b_))
    primary["mean_overlap_with_previous_month"] = float(np.mean(ov))
    # factor exposure of the primary (daily FF factors + beta to SPY)
    try:
        fa = L.core.factor_alpha(pd.Series(prim["net"], index=cal).loc[L.EVAL_START:].dropna(), "d")
        primary["ff_alpha"] = {k_: fa.get(k_) for k_ in ("alpha_ann", "alpha_t", "betas", "r2", "n", "model")}
    except Exception as e:  # noqa: BLE001
        primary["ff_alpha"] = {"error": str(e)}
    spy = Rz[:, tick.index("SPY")] - RF
    msk = ev & np.isfinite(prim["net"])
    primary["beta_to_spy"] = float(np.polyfit(spy[msk], prim["net"][msk], 1)[0])
    primary["corr_to_spy"] = float(np.corrcoef(spy[msk], prim["net"][msk])[0, 1])
    log(f"primary: net SR {primary['sharpe']}, gross {primary['sharpe_gross']}")

    robust = {}
    # same-close upper bound (lag 0 candidates, lag-0 positions, selection on lag-0 nets)
    sc0, sg0, sd0, tt0, el0 = scores("net0", 126, False)
    open_lag(0)
    o = run(select_books(sc0, sg0, sd0, tt0, el0, 10, "ivol"), 1, lag=0)
    close_lag(0)
    robust["same_close_upper_bound"] = summarize(o)
    series["rob_lag0"] = o["net"].astype(np.float32)
    for lab, key, cost in (("cost_2x_high", "net1_2x", "2x"), ("cost_low", "net1_lo", "lo")):
        scx, sgx, sdx, ttx, elx = scores(key, 126, False)
        o = run(select_books(scx, sgx, sdx, ttx, elx, 10, "ivol"), 1, cost=cost)
        robust[lab] = summarize(o)
        series["rob_" + lab] = o["net"].astype(np.float32)
    scx, sgx, sdx, ttx, elx = scores("net1_lagsel", 126, False)
    o = run(select_books(scx, sgx, sdx, ttx, elx, 10, "ivol"), 1)
    robust["selection_one_day_earlier"] = summarize(o)
    # primary but excluding leveraged / vol / crypto candidates, and excluding open-based candidates.
    # 'leveraged' in the library meta flags candidates touching any non-'etf' instrument (LETFs, vol ETPs, spot
    # crypto); the spot-crypto-linked ETFs (GBTC, BITO, IBIT, ETHA, FBTC) are plain 'etf', so they get their own mask.
    lev = meta["leveraged"].to_numpy().astype(bool)
    is_crypto = meta["instruments"].astype(str).apply(
        lambda s: any(t in CRYPTO_TICKERS for t in s.split(";"))).to_numpy()
    for lab, mask in (("exclude_leveraged_vol_spotcrypto", ~lev),
                      ("exclude_all_crypto", ~is_crypto),
                      ("exclude_leveraged_vol_all_crypto", ~lev & ~is_crypto),
                      ("exclude_open_based", meta["kind"].to_numpy() == "close")):
        elm = el & mask[None, :]
        o = run(select_books(sc, sg, sd, tt, elm, 10, "ivol"), 1)
        robust[lab] = summarize(o)
    log("robustness done")

    # ------------------------------------------------------------------ ex-crypto sub-grid (hindsight check)
    # Long-window and expanding selections lean on crypto trend (Bitcoin's run-up is known in hindsight and crypto
    # instruments are in the list because they survived); re-run the no-flip, inverse-vol sub-grid without them.
    excrypto = {"n_crypto_candidates": int(is_crypto.sum()), "configs": []}
    for W in ([126] if quick else L.WINDOWS):
        scx, sgx, sdx, ttx, elx_ = scores("net1", W, False)
        for k in KS:
            books_x = select_books(scx, sgx, sdx, ttx, elx_ & ~is_crypto[None, :], k, "ivol")
            for H in HS:
                o = run(books_x, H // 21)
                s = summarize(o)
                excrypto["configs"].append({"W": W, "k": k, "weight": "ivol", "H": H, "flip": False,
                                            "sharpe": s.get("sharpe"), "t_nw": s.get("t_nw"),
                                            "sharpe_gross": s.get("sharpe_gross"),
                                            "mean_ann_pct": s.get("mean_ann_pct"),
                                            "max_dd_pct": s.get("max_dd_pct"),
                                            "turnover_per_year": s.get("turnover_per_year"),
                                            "cost_pct_per_year": s.get("cost_pct_per_year"),
                                            "sharpe_2008_2016": s["by_period"].get("2008_2016", {}).get("sharpe_net"),
                                            "sharpe_2017_2026": s["by_period"].get("2017_2026", {}).get("sharpe_net")})
                series[f"xc_W{W}_k{k}_ivol_H{H}_noflip"] = o["net"].astype(np.float32)
    log(f"ex-crypto sub-grid done ({len(excrypto['configs'])} configs)")

    # ------------------------------------------------------------------ baselines
    base = {}
    base_series = {}
    # (a) equal weight of all eligible candidates (W=126 rule), monthly
    books_a = [(np.where(el[m])[0].astype(np.int64), np.full(int(el[m].sum()), 1.0 / max(int(el[m].sum()), 1)))
               for m in range(nme)]
    o = run(books_a, 1)
    base["a_equal_weight_all"] = summarize(o)
    base_series["a_equal_weight_all"] = o["net"]
    # inverse-vol version of (a) (same weighting as the primary)
    books_a2 = [(np.where(el[m])[0].astype(np.int64),
                 inv_vol_weights(sd[m, el[m]].astype(float), cap=1.0) if el[m].any() else np.zeros(0))
                for m in range(nme)]
    o = run(books_a2, 1)
    base["a2_inverse_vol_all"] = summarize(o)
    base_series["a2_inverse_vol_all"] = o["net"]
    log("baseline a done")
    # (c) expanding-window selection
    elx, srx, ttx = L.eligible_sr(TS["net1"]["exp"], "exp")
    sdx = TS["net1"]["exp"]["std"].astype(float)
    o = run(select_books(np.nan_to_num(srx, nan=-np.inf), np.ones_like(srx), sdx, np.nan_to_num(ttx, nan=-np.inf),
                         elx, 10, "ivol"), 1)
    base["c_expanding_window_top10"] = summarize(o)
    base_series["c_expanding_window_top10"] = o["net"]
    # ex-crypto versions of (c) and (a) (hindsight check; not counted as separate pre-registered baselines)
    o = run(select_books(np.nan_to_num(srx, nan=-np.inf), np.ones_like(srx), sdx, np.nan_to_num(ttx, nan=-np.inf),
                         elx & ~is_crypto[None, :], 10, "ivol"), 1)
    base["c2_expanding_window_top10_ex_crypto"] = summarize(o)
    base_series["c2_expanding_window_top10_ex_crypto"] = o["net"]
    books_a3 = []
    for m in range(nme):
        e_ = np.where(el[m] & ~is_crypto)[0].astype(np.int64)
        books_a3.append((e_, np.full(len(e_), 1.0 / max(len(e_), 1))))
    o = run(books_a3, 1)
    base["a3_equal_weight_all_ex_crypto"] = summarize(o)
    base_series["a3_equal_weight_all_ex_crypto"] = o["net"]
    # (d) SPY buy and hold, (e) 60/40 SPY/IEF (monthly rebalanced; costs negligible and ignored)
    spy_x = np.where(np.arange(T) >= 1, Rz[:, tick.index("SPY")] - RF, np.nan)
    ief = P["R"][:, tick.index("IEF")] - RF
    w6040 = np.full(T, np.nan)
    w = None
    me_set = set(me_idx.tolist())
    for d in range(T):
        if not np.isfinite(ief[d]):
            continue
        if w is None or (d - 1) in me_set:
            w = np.array([0.6, 0.4])
        r_ = np.array([spy_x[d], ief[d]])
        w6040[d] = w @ r_
        tot_ = 1 + RF[d] + w6040[d]
        w = w * (1 + r_ + RF[d]) / tot_
    base["d_spy_buy_hold"] = L.perf_block(spy_x[ev], cal[ev])
    base["e_60_40_spy_ief"] = L.perf_block(w6040[ev], cal[ev])
    base_series["d_spy_buy_hold"] = spy_x
    base_series["e_60_40_spy_ief"] = w6040
    for k_ in ("d_spy_buy_hold", "e_60_40_spy_ief"):
        base[k_]["by_period"] = {lab: {"sharpe_net": L.sharpe(base_series[k_][(cal >= pd.Timestamp(a)) &
                                                                               (cal <= pd.Timestamp(b))])}
                                 for lab, (a, b) in L.PERIODS.items()}
    log("baselines c-e done")
    # (b) random top-10 (1,000 draws), same eligibility / weights / holding as the primary
    rng = np.random.default_rng(20260101)
    rnd_sr, rnd_sr_g, rnd_by = [], [], {"2008_2016": [], "2017_2026": []}
    rnd_sum = np.zeros(T)
    for b_ in range(N_RANDOM):
        o = run(select_books(sc, sg, sd, tt, el, 10, "ivol", rng=rng), 1)
        x = o["net"][ev]
        rnd_sr.append(L.sharpe(x))
        rnd_sr_g.append(L.sharpe(o["gross"][ev]))
        for lab in rnd_by:
            a, b = L.PERIODS[lab]
            msk = (cal >= pd.Timestamp(a)) & (cal <= pd.Timestamp(b))
            rnd_by[lab].append(L.sharpe(o["net"][msk]))
        rnd_sum += np.nan_to_num(o["net"])
        if (b_ + 1) % 250 == 0:
            log(f"  random draws {b_ + 1}/{N_RANDOM}")
    rnd_sr = np.array(rnd_sr, dtype=float)
    base["b_random_top10"] = {
        "n_draws": N_RANDOM, "sharpe_net_mean": float(np.nanmean(rnd_sr)), "sharpe_net_median": float(np.nanmedian(rnd_sr)),
        "sharpe_net_p5_p95": [float(np.nanpercentile(rnd_sr, 5)), float(np.nanpercentile(rnd_sr, 95))],
        "sharpe_gross_mean": float(np.nanmean(rnd_sr_g)),
        "primary_percentile": float((rnd_sr < primary["sharpe"]).mean() * 100),
        "p_value_primary_vs_random": float((rnd_sr >= primary["sharpe"]).mean()),
        "by_period_mean_sharpe_net": {k_: float(np.nanmean(v)) for k_, v in rnd_by.items()}}
    rnd_avg = np.where(np.isfinite(prim["net"]), rnd_sum / N_RANDOM, np.nan)
    base_series["b_random_top10_average_portfolio"] = rnd_avg
    base["b_random_top10"]["average_random_portfolio"] = L.perf_block(rnd_avg[ev], cal[ev])
    log("random baseline done")

    # ------------------------------------------------------------------ inference: block bootstrap + DSR
    msk = ev & np.isfinite(prim["net"])
    for k_ in base_series:
        msk &= np.isfinite(base_series[k_])
    bs_in = {"primary": prim["net"][msk]}
    bs_in.update({k_: np.asarray(v)[msk] for k_, v in base_series.items()})
    boots = L.boot_sharpe_months(bs_in, cal[msk], n_boot=N_BOOT, block=6)
    inference = {"n_boot": N_BOOT, "block_months": 6, "common_days": int(msk.sum()),
                 "primary_sharpe_net_ci95": L.ci(boots["primary"]),
                 "primary_p_boot_sharpe_le0": float((boots["primary"] <= 0).mean()),
                 "difference_vs_baselines": {}}
    sr_p_common = L.sharpe(prim["net"][msk])
    for k_ in base_series:
        dlt = boots["primary"] - boots[k_]
        inference["difference_vs_baselines"][k_] = {
            "sharpe_primary": sr_p_common, "sharpe_baseline": L.sharpe(np.asarray(base_series[k_])[msk]),
            "diff": sr_p_common - L.sharpe(np.asarray(base_series[k_])[msk]),
            "diff_ci95": L.ci(dlt), "p_boot_diff_le0": float((dlt <= 0).mean())}
    # bootstrap CI for the gross Sharpe too
    bg = L.boot_sharpe_months({"g": prim["gross"][msk]}, cal[msk], n_boot=N_BOOT, block=6)
    inference["primary_sharpe_gross_ci95"] = L.ci(bg["g"])
    # deflated Sharpe over the whole meta grid
    keys = list(series)
    grid_keys = [k_ for k_ in keys if not k_.startswith(("rob_", "xc_"))]
    Xg = np.column_stack([series[k_][ev] for k_ in grid_keys]).astype(np.float64)
    okr = np.isfinite(Xg).all(1)
    Xg = Xg[okr]
    srd = Xg.mean(0) / Xg.std(0, ddof=1)
    Cg = np.corrcoef(Xg.T)
    eg = np.clip(np.linalg.eigvalsh(np.nan_to_num(Cg)), 0, None)
    neff_grid = float(eg.sum() ** 2 / (eg ** 2).sum())

    def dsr(x, n_trials, var_sr):
        x = x[np.isfinite(x)]
        s = x.mean() / x.std(ddof=1)
        sk = st.skew(x)
        ku = st.kurtosis(x, fisher=False)
        emc = 0.5772156649
        sr0 = np.sqrt(var_sr) * ((1 - emc) * st.norm.ppf(1 - 1 / n_trials) + emc * st.norm.ppf(1 - 1 / (n_trials * np.e)))
        z = (s - sr0) * np.sqrt(len(x) - 1) / np.sqrt(1 - sk * s + (ku - 1) / 4 * s * s)
        return {"sr_daily": float(s), "sr_ann": float(s * np.sqrt(252)), "sr0_daily": float(sr0),
                "sr0_ann": float(sr0 * np.sqrt(252)), "dsr": float(st.norm.cdf(z)), "skew": float(sk),
                "kurtosis": float(ku), "n_obs": int(len(x))}

    var_sr = float(np.var(srd, ddof=1))
    pkey = f"W{pk['W']}_k{pk['k']}_{pk['weight']}_H{pk['H']}_noflip"
    best_i = int(np.nanargmax(srd))
    inference["deflated_sharpe"] = {
        "n_configs": len(grid_keys), "n_eff_configs": neff_grid, "var_daily_sr_across_configs": var_sr,
        "primary_n_configs": dsr(series[pkey][ev][okr].astype(float), len(grid_keys), var_sr),
        "primary_n_eff": dsr(series[pkey][ev][okr].astype(float), max(neff_grid, 2), var_sr),
        "best_config": grid_keys[best_i],
        "best_n_configs": dsr(Xg[:, best_i], len(grid_keys), var_sr),
        "best_n_eff": dsr(Xg[:, best_i], max(neff_grid, 2), var_sr)}
    log("inference done")

    # ------------------------------------------------------------------ grid summaries (marginal means)
    gdf = pd.DataFrame([{k_: g[k_] for k_ in ("W", "k", "weight", "H", "flip", "sharpe", "sharpe_gross",
                                             "turnover_per_year", "cost_pct_per_year")} for g in grid])
    gdf["k"] = gdf["k"].astype(str)
    marg = {}
    for col in ("W", "k", "weight", "H", "flip"):
        marg[col] = {str(v): {"mean_sharpe_net": float(g["sharpe"].mean()), "median_sharpe_net": float(g["sharpe"].median()),
                              "max_sharpe_net": float(g["sharpe"].max()), "mean_sharpe_gross": float(g["sharpe_gross"].mean())}
                     for v, g in gdf.groupby(col)}
    wh = {}
    for (W, H), g in gdf[(gdf.k == "10") & (gdf.weight == "ivol") & (~gdf.flip)].groupby(["W", "H"]):
        wh[f"W{W}_H{H}"] = float(g["sharpe"].iloc[0])
    summary_grid = {"n_configs": len(grid), "frac_configs_net_sr_gt0": float((gdf["sharpe"] > 0).mean()),
                    "median_net_sr": float(gdf["sharpe"].median()), "max_net_sr": float(gdf["sharpe"].max()),
                    "argmax": gdf.loc[gdf["sharpe"].idxmax(), ["W", "k", "weight", "H", "flip"]].to_dict(),
                    "min_net_sr": float(gdf["sharpe"].min()), "marginal": marg,
                    "k10_ivol_noflip_by_W_H": wh}

    # ------------------------------------------------------------------ save
    out_series = pd.DataFrame({"primary_net": prim["net"], "primary_gross": prim["gross"],
                               "primary_naive": prim["naive"], "primary_cost": prim["cost"],
                               "primary_borrow": prim["borrow"], "primary_turnover": prim["to"]}, index=cal)
    for k_, v in base_series.items():
        out_series["base_" + k_] = v
    for k_ in ("rob_lag0", "rob_cost_2x_high", "rob_cost_low"):
        out_series[k_] = series[k_]
    out_series.to_parquet(L.CACHE / "meta_daily.parquet")
    pd.DataFrame({k_: v for k_, v in series.items() if not k_.startswith(("rob_", "xc_"))}, index=cal).to_parquet(
        L.CACHE / "meta_grid_daily.parquet")
    pd.DataFrame({k_: v for k_, v in series.items() if k_.startswith("xc_")}, index=cal).to_parquet(
        L.CACHE / "meta_excrypto_daily.parquet")
    n_variants = {"meta_grid_configs": len(grid), "robustness_variants_primary": len(robust),
                  "baselines": 6, "baselines_ex_crypto": 2, "random_draws_baseline_b": N_RANDOM,
                  "ex_crypto_subgrid_configs": len(excrypto["configs"])}
    res = {"what": "walk-forward re-selection of library strategies (the user's 'local alpha' plan)",
           "primary": primary, "robustness": robust, "baselines": base, "inference": inference,
           "grid_summary": summary_grid, "grid": grid, "ex_crypto": excrypto, "n_variants": n_variants,
           "settings": {"windows_days": L.WINDOWS, "k": [str(k_) for k_ in KS], "H_days": HS, "weights": WEIGHTS,
                        "flip": FLIPS, "cap": CAP, "min_nonzero_days_in_window": L.MIN_NONZERO,
                        "eval": [L.EVAL_START, L.EVAL_END], "bootstrap": "month blocks of 6, 2000 draws"},
           "runtime_s": time.time() - T0}
    L.save_json(res, NAME)
    log("saved")


if __name__ == "__main__":
    main()
