"""P1_jkp_daily: sub-month persistence of local factor alpha on the 153 JKP factors (daily, 1963-2025).

Same design as P1_local_alpha, daily:
  trailing W in {5, 21, 63, 126} trading days (mean and vol-scaled t-stat, sd over max(W, 126) days), known at the
  close of day t; targets r(t+h), h = 1..63 trading days (h = 1 is the next day; h = 2 is the skip-1 day).
(a) kernel: Spearman IC and FM slope (z-scored predictor) vs h, NW SEs;
(b) top/bottom decile (by trailing t-stat) spread paths, persistence time (first h with 95% CI including 0 and point
    estimate < 25% of the h = 1 value; 64 = censored), moving-block bootstrap CI (blocks of 63 days, B = 200);
(c) meta-strategy: top-k (k in {5,10,20}) by trailing-W mean, equal weight, overlapping holding H in {1, 5, 21} days,
    vs EW all factors; skip in {0, 1} (skip = 1: formed at close t, earns r(t+2): the stale-price guard of the
    README protocol).  Net = gross - 40 bp x sum|dw| per rebalance.
Universe: all 153 factors (look-ahead universe; no publication years for JKP in data/clean).
Data: 1985-09-27 (NYSE closed, Hurricane Gloria; partial JKP values) is dropped.  No other partial rows after 1971;
1963-1971 rows have 138-149 factors because some factors start later (not gaps).
"""
from __future__ import annotations

import time

import P1_lib as L  # sets thread env vars first
import numpy as np
import pandas as pd

T0 = time.time()
NAME = "P1_jkp_daily"
SEED = 20270103
WS = [5, 21, 63, 126]
HS = list(range(1, 64))
KS = [5, 10, 20]
HOLDS = [1, 5, 21]
SKIPS = [0, 1]
B_SR = 500
B_PT = 200
BLOCK = 63
COST = L.COST_BP * 1e-4
N_VARIANTS = 0
ERA_KEYS = {"full_1963_2025": ("1963-01-01", "2025-12-31"), **{f"era_{k}": v for k, v in L.ERAS.items()},
            "eval_1990_2025": ("1990-01-01", "2025-12-31")}
PER = L.PERIODS_M


def count(n=1):
    global N_VARIANTS
    N_VARIANTS += n


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


boot = L.Boot(BLOCK, B_SR, SEED)
rng_pt = np.random.default_rng(SEED + 1)

R = L.load_panel("jkp_d", np.float32)
R = R.drop(index=pd.Timestamp("1985-09-27"), errors="ignore")
R = R.loc["1962-01-01":"2025-12-31"]          # 1962 = warm-up for 126-day windows before 1963
U = pd.DataFrame(True, index=R.index, columns=R.columns)
dates = R.index
log(f"JKP daily {R.shape}, {dates[0].date()}..{dates[-1].date()}, mem {R.memory_usage().sum() / 1e6:.0f} MB")


def rank_rows(A: np.ndarray) -> np.ndarray:
    """Row ranks (0-based) of finite entries; NaN rows entries stay NaN (ties broken by order; continuous data)."""
    key = np.where(np.isfinite(A), A, np.inf)
    o = np.argsort(key, axis=1, kind="stable")
    rk = np.empty_like(o, dtype=np.float32)
    np.put_along_axis(rk, o, np.arange(A.shape[1], dtype=np.float32)[None, :].repeat(A.shape[0], 0), axis=1)
    return np.where(np.isfinite(A), rk, np.nan)


def kernel_daily(P: np.ndarray, Rn: np.ndarray, min_n: int = 10) -> dict:
    T = P.shape[0]
    out = {k: np.full((T, len(HS)), np.nan, dtype=np.float32) for k in ("ic", "slope_z")}
    for j, h in enumerate(HS):
        Y = np.full_like(Rn, np.nan)
        Y[:-h] = Rn[h:]
        m = np.isfinite(P) & np.isfinite(Y)
        n = m.sum(1)
        a = np.where(m, P, np.nan)
        b = np.where(m, Y, np.nan)
        ra, rb = rank_rows(a), rank_rows(b)
        ra = ra - np.nanmean(ra, axis=1, keepdims=True)
        rb = rb - np.nanmean(rb, axis=1, keepdims=True)
        num = np.nansum(ra * rb, axis=1)
        den = np.sqrt(np.nansum(ra * ra, axis=1) * np.nansum(rb * rb, axis=1))
        ok = (n >= min_n) & (den > 0)
        out["ic"][:, j] = np.where(ok, num / np.where(den > 0, den, 1), np.nan)
        ac = a - np.nanmean(a, axis=1, keepdims=True)
        bc = b - np.nanmean(b, axis=1, keepdims=True)
        cov = np.nansum(ac * bc, axis=1) / np.maximum(n - 1, 1)
        var = np.nansum(ac * ac, axis=1) / np.maximum(n - 1, 1)
        out["slope_z"][:, j] = np.where(ok & (var > 0), cov / np.sqrt(np.where(var > 0, var, 1)), np.nan)
    return out


def persistence_daily(S_all: np.ndarray, a: str, b: str) -> dict:
    complete = np.isfinite(S_all).all(axis=1)
    sel = complete & (dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b))
    S = S_all[sel].astype(np.float64)
    if S.shape[0] < 252:
        return {"n_formations": int(S.shape[0]), "persistence_days": None}
    mu, se = L.nw_cols(S)
    pt = L.persistence_time(mu, se)
    ptb = L.boot_persistence(S, BLOCK, B_PT, rng_pt, chunk=8)
    A0, F0, HL0 = L.expfit_grid(np.array(HS, float), mu[None, :] * 1e4)
    count(2)
    return {"n_formations": int(S.shape[0]), "persistence_days": pt["h"], "persistence_months": pt["h"] / 21.0,
            "censored_gt63": pt["censored"], "h1_positive": pt["h1_positive"], "h1_significant": pt["h1_significant"],
            "h1_spread_bp": float(mu[0] * 1e4), "h1_t": float(mu[0] / se[0]) if se[0] > 0 else None,
            "h2_spread_bp": float(mu[1] * 1e4), "h2_t": float(mu[1] / se[1]) if se[1] > 0 else None,
            "boot_ci_days": np.percentile(ptb, [2.5, 97.5]).tolist(), "boot_median_days": float(np.median(ptb)),
            "boot_frac_censored": float(np.mean(ptb > len(HS))),
            "exp_fit": {"A_bp_h1": float(A0[0]), "floor_bp": float(F0[0]), "half_life_days": float(HL0[0])}}


def realize_daily(Wt: np.ndarray, active: np.ndarray, Rn: np.ndarray, skip: int) -> pd.DataFrame:
    T, N = Wt.shape
    lag = 1 + skip
    Y = np.full(Rn.shape, np.nan, dtype=np.float64)
    Y[:-lag] = Rn[lag:]
    fin = np.isfinite(Y)
    val = np.where(fin, Wt, 0).sum(1)
    tot = Wt.sum(1)
    ret = np.where(val > 0, np.where(fin, Wt * np.nan_to_num(Y), 0).sum(1) / np.where(val > 0, val, 1) * tot, np.nan)
    to = np.abs(np.diff(np.vstack([np.zeros((1, N)), Wt]), axis=0)).sum(1)
    ok = active & (val > 0)
    ok[-lag:] = False
    real = np.full(T, np.datetime64("NaT"), dtype="datetime64[ns]")
    real[:-lag] = dates.values[lag:]
    df = pd.DataFrame({"gross": ret, "net": ret - COST * to, "to": to}, index=pd.DatetimeIndex(real))
    return df[ok]


def period_stats_d(s: pd.DataFrame, bench: pd.DataFrame) -> dict:
    out = {}
    for pk, (a, b) in PER.items():
        x = s.loc[a:b]
        if len(x) < 252:
            out[pk] = None
            continue
        g, n = x["gross"].to_numpy(), x["net"].to_numpy()
        bx = bench.reindex(x.index)
        dg, dn = g - bx["gross"].to_numpy(), n - bx["net"].to_numpy()
        okd = np.isfinite(dg)
        out[pk] = {"n_days": int(len(x)), "mean_ann_gross": float(g.mean() * 252),
                   "sr_gross": L.sharpe(g, 252), "sr_net": L.sharpe(n, 252),
                   "t_gross": L.nw(g)["t"], "t_net": L.nw(n)["t"],
                   "sr_gross_ci": boot.sharpe_ci(g, 252), "sr_net_ci": boot.sharpe_ci(n, 252),
                   "turnover_per_day": float(x["to"].mean()),
                   "breakeven_bp": float(g.mean() / x["to"].mean() * 1e4) if x["to"].mean() > 0 else None,
                   "bench_sr_gross": L.sharpe(bx["gross"].to_numpy(), 252),
                   "diff_mean_ann_gross": float(np.nanmean(dg) * 252), "diff_sr_gross": L.sharpe(dg[okd], 252),
                   "diff_sr_net": L.sharpe(dn[okd], 252), "diff_t_gross": L.nw(dg[okd])["t"],
                   "diff_t_net": L.nw(dn[okd])["t"], "diff_sr_gross_ci": boot.sharpe_ci(dg[okd], 252),
                   "diff_sr_net_ci": boot.sharpe_ci(dn[okd], 252)}
    return out


def main():
    Rn = R.to_numpy(dtype=np.float32)
    Rn64 = Rn.astype(np.float64)
    alive = np.isfinite(Rn)
    kern, evt, ptime, meta_rows = {}, {}, {}, []
    for W in WS:
        mean, tst = L.trailing(R.astype(np.float64), W, "d")
        Pm = np.where(alive, mean.to_numpy(), np.nan).astype(np.float32)
        Pt = np.where(alive, tst.to_numpy(), np.nan).astype(np.float32)
        kern[f"W{W}"] = {}
        for meas, P in (("mean", Pm), ("tstat", Pt)):
            ks = kernel_daily(P, Rn)
            e = {}
            for pk, (a, b) in ERA_KEYS.items():
                ic = L.summarize_paths(ks["ic"], dates, a, b)
                sz = L.summarize_paths(ks["slope_z"], dates, a, b, 1e4)
                e[pk] = {"n_formations_h1": int(ic["n"][0]), "ic": ic["mean"], "ic_t": ic["t"],
                         "slope_z_bp": sz["mean"], "slope_z_t": sz["t"],
                         "ic_sum_h1_5": float(np.nansum(ic["mean"][:5])), "ic_sum_h6_21": float(np.nansum(ic["mean"][5:21])),
                         "ic_sum_h22_63": float(np.nansum(ic["mean"][21:]))}
                count(2)
            kern[f"W{W}"][meas] = e
            del ks
        log(f"kernel W{W} done")
        # deciles by trailing t-stat
        ds = L.decile_series(pd.DataFrame(Pt, index=dates, columns=R.columns), R.astype(np.float64), U, HS, min_n=20)
        evt[f"W{W}"], ptime[f"W{W}"] = {}, {}
        for pk, (a, b) in ERA_KEYS.items():
            sp = L.summarize_paths(ds["spread"], dates, a, b, 1e4)
            tp = L.summarize_paths(ds["top_rel"], dates, a, b, 1e4)
            bt = L.summarize_paths(ds["bot_rel"], dates, a, b, 1e4)
            evt[f"W{W}"][pk] = {"n_formations_h1": int(sp["n"][0]), "spread_bp": sp["mean"], "spread_t": sp["t"],
                                "spread_lo": sp["lo"], "spread_hi": sp["hi"], "top_rel_bp": tp["mean"], "top_rel_t": tp["t"],
                                "bot_rel_bp": bt["mean"], "bot_rel_t": bt["t"],
                                "cum_spread_bp_h1_5": float(np.nansum(sp["mean"][:5])),
                                "cum_spread_bp_h1_21": float(np.nansum(sp["mean"][:21])),
                                "cum_spread_bp_h1_63": float(np.nansum(sp["mean"])),
                                "cum_spread_bp_h2_21_skip1": float(np.nansum(sp["mean"][1:21]))}
            count(3)
            ptime[f"W{W}"][pk] = persistence_daily(ds["spread"], a, b)
        del ds
        log(f"deciles/persistence W{W}:", {pk: v.get("persistence_days") for pk, v in ptime[f"W{W}"].items()})
        # meta-strategy grid
        P = Pm.astype(np.float64)
        fin = np.isfinite(P)
        n = fin.sum(1)
        for k in KS:
            active = n >= 2 * k
            key = np.where(fin, P, -np.inf)
            part = np.argpartition(-key, k - 1, axis=1)[:, :k]
            Wsel = np.zeros_like(P)
            rows = np.where(active)[0]
            Wsel[rows[:, None], part[rows]] = 1.0 / k
            Wb = np.where(fin & active[:, None], 1.0 / np.maximum(n, 1)[:, None], 0.0)
            for H in HOLDS:
                if H == 1:
                    Wt, Wbt, act = Wsel, Wb, active
                else:
                    cs = np.cumsum(np.vstack([np.zeros((1, P.shape[1])), Wsel]), axis=0)
                    csb = np.cumsum(np.vstack([np.zeros((1, P.shape[1])), Wb]), axis=0)
                    ca = np.cumsum(np.r_[0, active.astype(float)])
                    idx = np.arange(1, len(P) + 1)
                    lo = np.maximum(idx - H, 0)
                    cnt = ca[idx] - ca[lo]
                    Wt = (cs[idx] - cs[lo]) / np.maximum(cnt, 1)[:, None]
                    Wbt = (csb[idx] - csb[lo]) / np.maximum(cnt, 1)[:, None]
                    act = cnt > 0
                for skip in SKIPS:
                    s = realize_daily(Wt, act, Rn64, skip)
                    bch = realize_daily(Wbt, act, Rn64, skip)
                    meta_rows.append({"set": "jkp_daily", "universe": "la", "family": "topk_vs_ew", "W_days": W, "H_days": H,
                                      "k": k, "skip": skip, "periods": period_stats_d(s, bch)})
                    count(2)
        log(f"meta W{W} done ({len(meta_rows)} rows)")
    res = {"description": __doc__, "n_variants": N_VARIANTS,
           "settings": {"W_days": WS, "h_days": HS, "k": KS, "H_days": HOLDS, "skip": SKIPS, "B_sharpe": B_SR,
                        "B_persistence": B_PT, "boot_block_days": BLOCK, "cost_bp_per_unit_factor_turnover": L.COST_BP,
                        "eras": ERA_KEYS, "periods": PER},
           "persistence_kernel": kern, "event_time": evt, "persistence_time": ptime, "meta": meta_rows,
           "runtime_s": time.time() - T0}
    p = L.save(res, NAME)
    log("saved", p, "n_variants", N_VARIANTS)


if __name__ == "__main__":
    main()
