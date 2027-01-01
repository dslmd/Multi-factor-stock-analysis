"""P1_local_alpha: does LOCAL anomaly alpha persist, and for how long?  (OSAP 212 signals + JKP 153 factors, monthly)

At each month-end t and for each signal k in the candidate set (universe U(t), alive at t, trailing data available):
  trailing performance over W in {1,3,6,12,24,36,60,120} months: mean and vol-scaled t-stat (see P1_lib.trailing).
(a) Persistence kernel: cross-sectional Spearman IC and Fama-MacBeth slopes between trailing-W performance at t and
    the return in month t+h, h = 1..36, averaged over formation months with Newey-West SEs.
    slope_z   = return (bp) per 1 cross-sectional sd of the predictor;
    retention = FM slope of r(t+h) on the raw trailing mean (share of the cross-sectional trailing-mean spread that
                shows up in month t+h);
    retention_local = partial FM slope on the trailing mean controlling for the signal's expanding mean through t
                (>= 36 months): persistence of LOCAL alpha beyond permanent differences in average premia.
(b) Event time: top and bottom deciles by trailing-W t-stat, mean return in t+1..t+36 relative to the candidate-set
    mean; spread = top - bottom.
(c) Meta-strategy: hold the top-k (k in {5,10,20}) signals by trailing-W mean, equal weight, overlapping holding
    H in {1,3,6} months, vs the equal-weight portfolio of the same candidate set.  Active only if >= 2k candidates.
    Net = gross - 40 bp x sum|dw| (factor-book units, P1_lib docstring).  Also time-series factor momentum
    (Ehsani-Linnainmaa 2022 style, W = 1 and 12: long-only "hold winners" and long winners / short losers) and the
    cross-sectional winners-minus-losers (top-k minus bottom-k).
Universes: PIT (signal enters after its publication year) vs look-ahead LA (all signals from the start).  JKP has no
publication years in data/clean -> LA only (the OSAP PIT-vs-LA gap measures the inflation).
Pre-registered primary: W = 6, H = 1, k = 10, PIT, OSAP original-method returns, evaluation 1990-2025, design period
1963-1989 (PIT has <= 13 signals before 1990, so the PIT strategy with k = 10 needs >= 20 candidates and effectively
starts in 1994; the design period can only be evaluated in the LA universe).
Persistence time (per W and era): first h at which the top-minus-bottom spread's 95% NW CI includes 0 AND its point
estimate is below 25% of its h = 1 value (37 = censored, i.e. > 36 months; 0 = no positive h = 1 spread); CI from a
moving-block bootstrap (blocks of 6 formation months, B = 1000) of the spread paths.  Also a free exponential-with-
floor fit (half-life in months) of the mean spread curve.
"""
from __future__ import annotations

import time

import P1_lib as L  # sets thread env vars first
import numpy as np
import pandas as pd

T0 = time.time()
NAME = "P1_local_alpha"
SEED = 20270102
WS = [1, 3, 6, 12, 24, 36, 60, 120]
HS = list(range(1, 37))
KS = [5, 10, 20]
HOLDS = [1, 3, 6]
PRIMARY = {"W": 6, "H": 1, "k": 10, "universe": "pit", "set": "osap"}
B_SR = 1000
B_PT = 1000
BLOCK = 6
COST = L.COST_BP * 1e-4
N_VARIANTS = 0
PER = L.PERIODS_M
ALPHA_SPECS = {(6, 1, 10), (1, 1, 10), (12, 1, 10), (120, 1, 10), (120, 6, 5)}   # FF5+UMD+STR alphas reported
ERA_KEYS = {"full_1963_2025": ("1963-01-01", "2025-12-31"), **{f"era_{k}": v for k, v in L.ERAS.items()},
            "eval_1990_2025": ("1990-01-01", "2025-12-31")}


def count(n=1):
    global N_VARIANTS
    N_VARIANTS += n


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


boot = L.Boot(BLOCK, B_SR, SEED)
rng_pt = np.random.default_rng(SEED + 1)

# ----------------------------------------------------------------------------- data
doc = L.load_doc()
SETS = {
    "osap": L.load_panel("osap_ls_m").loc[:"2025-12-31"],
    "osap_liq20": L.load_panel("osap_ls_liq20_m").loc[:"2025-12-31"],
    "jkp": L.load_panel("jkp_m").loc[:"2025-12-31"],
}
for h_ in (1, 3, 6, 12):
    SETS[f"osap_hold{h_}"] = L.load_panel(f"osap_ls_hold{h_}_m").loc[:"2025-12-31"]
for k_, R_ in SETS.items():
    assert R_.index.is_monotonic_increasing and len(R_.index) == len(pd.date_range(R_.index[0], R_.index[-1], freq="ME"))


def universes(R: pd.DataFrame, set_name: str) -> dict:
    U = {"la": pd.DataFrame(True, index=R.index, columns=R.columns)}
    if set_name.startswith("osap"):
        pub = doc.loc[R.columns, "Year"].astype(int)
        yr = pd.Series(R.index.year, index=R.index)
        U["pit"] = pd.DataFrame(yr.to_numpy()[:, None] >= (pub.to_numpy()[None, :] + 1), index=R.index,
                                columns=R.columns)
    return U


# ----------------------------------------------------------------------------- summaries
def curve_summary(M: np.ndarray, dates, a, b, scale=1.0):
    s = L.summarize_paths(M, dates, a, b, scale)
    return s


CUM_BUCKETS = {"h1_12": (1, 12), "h13_36": (13, 36), "h1_36": (1, 36)}   # pre-specified (momentum/reversal split)


def cum_buckets(M: np.ndarray, dates, a: str, b: str, name: str, scale: float = 1.0) -> dict:
    """Per-formation sums of a T x 36 path over fixed horizon buckets; mean and NW t with lags = bucket length
    (consecutive formation months share all but one target month)."""
    sel = (dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b))
    out = {}
    for lab, (h0, h1) in CUM_BUCKETS.items():
        X = M[sel][:, h0 - 1:h1]
        ok = np.isfinite(X).all(axis=1)
        r = L.nw(X[ok].sum(axis=1) * scale, lags=max(h1 - h0 + 1, 12))
        out[f"{name}_cum_{lab}"] = r["mean"]
        out[f"{name}_cum_{lab}_t"] = r["t"]
        out[f"{name}_cum_{lab}_n"] = r["n"]
    return out


def kernel_block(R: pd.DataFrame, U: pd.DataFrame, tag: str, eras: dict) -> tuple[dict, dict]:
    """Kernel (2a) and decile event time (2b) for all W; returns (kernel_json, decile_series_by_W)."""
    alive = R.notna()
    Lexp = R.expanding(min_periods=36).mean()
    kern, dec_store = {}, {}
    dates = R.index
    for W in WS:
        mean, tst = L.trailing(R, W, "m")
        kern[f"W{W}"] = {}
        for meas, P in (("mean", mean), ("tstat", tst)):
            Pm = P.where(alive)
            ks = L.kernel_series(Pm, R, U, HS, min_n=10, L=Lexp.where(alive) if meas == "mean" else None)
            entry = {}
            for pk, (a, b) in eras.items():
                ic = curve_summary(ks["ic"], dates, a, b)
                sz = curve_summary(ks["slope_z"], dates, a, b, 1e4)
                e = {"n_formations_h1": int(ic["n"][0]), "ic": ic["mean"], "ic_t": ic["t"],
                     "slope_z_bp": sz["mean"], "slope_z_t": sz["t"],
                     "ic_sum_h1_12": float(np.nansum(ic["mean"][:12])), "ic_sum_h13_36": float(np.nansum(ic["mean"][12:]))}
                count(2)
                if meas == "mean" and pk in ("full_1963_2025", "eval_1990_2025"):
                    rt = curve_summary(ks["slope_raw"], dates, a, b)
                    rl = curve_summary(ks["slope_local"], dates, a, b)
                    e.update({"retention": rt["mean"], "retention_t": rt["t"],
                              "retention_local": rl["mean"], "retention_local_t": rl["t"]})
                    e.update(cum_buckets(ks["slope_raw"], dates, a, b, "retention"))
                    e.update(cum_buckets(ks["slope_local"], dates, a, b, "retention_local"))
                    count(6)
                entry[pk] = e
            entry["avg_n_candidates"] = float(np.nanmean(np.where(ks["n"][:, 0] >= 10, ks["n"][:, 0], np.nan)))
            kern[f"W{W}"][meas] = entry
        # deciles by trailing t-stat
        ds = L.decile_series(tst.where(alive), R, U, HS, min_n=20)
        dec_store[W] = ds
    log(f"  kernel+deciles {tag} done")
    return kern, dec_store


def decile_json(ds: dict, dates, eras: dict) -> dict:
    out = {}
    for pk, (a, b) in eras.items():
        sp = curve_summary(ds["spread"], dates, a, b, 1e4)
        tp = curve_summary(ds["top_rel"], dates, a, b, 1e4)
        bt = curve_summary(ds["bot_rel"], dates, a, b, 1e4)
        al = curve_summary(ds["all"], dates, a, b, 1e4)
        if sp["n"][0] < 24:
            out[pk] = None
            continue
        out[pk] = {"n_formations_h1": int(sp["n"][0]),
                   "spread_bp": sp["mean"], "spread_t": sp["t"], "spread_lo": sp["lo"], "spread_hi": sp["hi"],
                   "top_rel_bp": tp["mean"], "top_rel_t": tp["t"], "bot_rel_bp": bt["mean"], "bot_rel_t": bt["t"],
                   "all_mean_bp": al["mean"],
                   "cum_spread_bp_h1_12": float(np.nansum(sp["mean"][:12])),
                   "cum_spread_bp_h1_36": float(np.nansum(sp["mean"])),
                   "cum_top_rel_bp_h1_12": float(np.nansum(tp["mean"][:12]))}
        out[pk].update(cum_buckets(ds["spread"], dates, a, b, "spread_bp", 1e4))
        out[pk].update(cum_buckets(ds["top_rel"], dates, a, b, "top_rel_bp", 1e4))
        count(5)
    return out


def persistence_block(ds: dict, dates, eras: dict) -> dict:
    """Persistence time of the top-minus-bottom spread with a moving-block bootstrap CI, per era."""
    out = {}
    S_all = ds["spread"]
    complete = np.isfinite(S_all).all(axis=1)
    for pk, (a, b) in eras.items():
        sel = complete & (dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b))
        S = S_all[sel]
        if S.shape[0] < 36:
            out[pk] = {"n_formations": int(S.shape[0]), "persistence_months": None, "note": "too few formations"}
            continue
        mu, se = L.nw_cols(S)
        pt = L.persistence_time(mu, se)
        ptb = L.boot_persistence(S, BLOCK, B_PT, rng_pt)
        # exponential-with-floor fit of the spread curve (in bp), point + bootstrap (replicate means)
        idx = L.mbb_idx(S.shape[0], BLOCK, 400, rng_pt)
        MUb = S[idx].mean(axis=1)
        A0, F0, HL0 = L.expfit_grid(np.array(HS, float), mu[None, :] * 1e4)
        Ab, Fb, HLb = L.expfit_grid(np.array(HS, float), MUb * 1e4)
        count(2)
        out[pk] = {"n_formations": int(S.shape[0]), "formation_range": [str(dates[sel][0].date()), str(dates[sel][-1].date())],
                   "persistence_months": pt["h"], "censored_gt36": pt["censored"],
                   "h1_positive": pt["h1_positive"], "h1_significant": pt["h1_significant"],
                   "h1_spread_bp": float(mu[0] * 1e4), "h1_t": float(mu[0] / se[0]) if se[0] > 0 else None,
                   "boot_ci": np.percentile(ptb, [2.5, 97.5]).tolist(), "boot_median": float(np.median(ptb)),
                   "boot_frac_censored": float(np.mean(ptb > len(HS))), "boot_frac_zero": float(np.mean(ptb == 0)),
                   "exp_fit": {"A_bp_h1": float(A0[0]), "floor_bp": float(F0[0]), "half_life_months": float(HL0[0]),
                               "half_life_ci": np.percentile(HLb, [2.5, 97.5]).tolist(),
                               "floor_ci": np.percentile(Fb, [2.5, 97.5]).tolist()}}
    return out


# ----------------------------------------------------------------------------- meta-strategies
def weights_topk(P: np.ndarray, k: int, side: str = "top") -> tuple[np.ndarray, np.ndarray]:
    T, N = P.shape
    fin = np.isfinite(P)
    n = fin.sum(1)
    active = n >= 2 * k
    key = np.where(fin, P, -np.inf if side == "top" else np.inf)
    order = np.argsort(-key if side == "top" else key, axis=1, kind="stable")
    W = np.zeros((T, N))
    rows = np.where(active)[0]
    if len(rows):
        W[rows[:, None], order[rows, :k]] = 1.0 / k
    return W, active


def overlap(Wsel: np.ndarray, active: np.ndarray, H: int) -> tuple[np.ndarray, np.ndarray]:
    T = Wsel.shape[0]
    Wt = np.zeros_like(Wsel)
    cnt = np.zeros(T)
    for j in range(H):
        Wt[j:] += Wsel[:T - j]
        cnt[j:] += active[:T - j]
    return Wt / np.maximum(cnt, 1)[:, None], cnt > 0


def realize(Wt: np.ndarray, active: np.ndarray, Rn: np.ndarray, dates) -> pd.DataFrame:
    """Weights at formation t earn r(t+1); weights renormalised over signals with a valid r(t+1) (per side)."""
    T, N = Wt.shape
    Y = np.full_like(Rn, np.nan)
    Y[:-1] = Rn[1:]
    fin = np.isfinite(Y)
    pos, neg = np.clip(Wt, 0, None), np.clip(-Wt, 0, None)
    ret = np.zeros(T)
    okany = np.zeros(T, bool)
    for Ws_ in (pos, neg):
        tot = Ws_.sum(1)
        val = np.where(fin, Ws_, 0).sum(1)
        part = np.where(val > 0, (np.where(fin, Ws_ * np.nan_to_num(Y), 0)).sum(1) / np.where(val > 0, val, 1) * tot, 0)
        sign = 1.0 if Ws_ is pos else -1.0
        ret += sign * part
        okany |= val > 0
    to = np.abs(np.diff(np.vstack([np.zeros((1, N)), Wt]), axis=0)).sum(1)
    ok = active & okany
    ok[-1] = False
    gross = np.where(ok, ret, np.nan)
    net = gross - COST * to
    real_dates = list(dates[1:]) + [pd.NaT]
    df = pd.DataFrame({"gross": gross, "net": net, "to": to, "form": dates}, index=pd.DatetimeIndex(real_dates))
    return df[ok]


def period_stats(s: pd.DataFrame, bench: pd.DataFrame | None = None, alpha_periods=()) -> dict:
    out = {}
    for pk, (a, b) in PER.items():
        x = s.loc[a:b]
        if len(x) < 24:
            out[pk] = None
            continue
        g, n = x["gross"].to_numpy(), x["net"].to_numpy()
        e = {"n_months": int(len(x)), "start": str(x.index[0].date()), "end": str(x.index[-1].date()),
             "mean_ann_gross": float(g.mean() * 12), "vol_ann": float(g.std(ddof=1) * np.sqrt(12)),
             "sr_gross": L.sharpe(g, 12), "sr_net": L.sharpe(n, 12),
             "t_gross": L.nw(g)["t"], "t_net": L.nw(n)["t"],
             "sr_gross_ci": boot.sharpe_ci(g, 12), "sr_net_ci": boot.sharpe_ci(n, 12),
             "turnover_per_month": float(x["to"].mean()),
             "breakeven_bp": float(g.mean() / x["to"].mean() * 1e4) if x["to"].mean() > 0 else None}
        if bench is not None:
            bx = bench.reindex(x.index)
            dg = g - bx["gross"].to_numpy()
            dn = n - bx["net"].to_numpy()
            okd = np.isfinite(dg)
            e.update({"bench_sr_gross": L.sharpe(bx["gross"].to_numpy(), 12), "bench_sr_net": L.sharpe(bx["net"].to_numpy(), 12),
                      "bench_mean_ann_gross": float(np.nanmean(bx["gross"].to_numpy()) * 12),
                      "diff_mean_ann_gross": float(np.nanmean(dg) * 12), "diff_mean_ann_net": float(np.nanmean(dn) * 12),
                      "diff_sr_gross": L.sharpe(dg[okd], 12), "diff_sr_net": L.sharpe(dn[okd], 12),
                      "diff_t_gross": L.nw(dg[okd])["t"], "diff_t_net": L.nw(dn[okd])["t"],
                      "diff_sr_gross_ci": boot.sharpe_ci(dg[okd], 12), "diff_sr_net_ci": boot.sharpe_ci(dn[okd], 12),
                      "diff_mean_ann_net_ci": boot.mean_ci(dn[okd], 12)})
        if pk in alpha_periods:
            fa = L.core.factor_alpha(x["net"], "m")
            e["ff_alpha_net"] = {"alpha_ann": fa.get("alpha_ann"), "alpha_t": fa.get("alpha_t"), "betas": fa.get("betas"),
                                 "model": fa.get("model")}
            if bench is not None:
                dser = pd.Series(dn, index=x.index).dropna()
                fd = L.core.factor_alpha(dser, "m")
                e["ff_alpha_diff_net"] = {"alpha_ann": fd.get("alpha_ann"), "alpha_t": fd.get("alpha_t"),
                                          "betas": fd.get("betas")}
        out[pk] = e
    return out


def meta_block(R: pd.DataFrame, U: pd.DataFrame, set_name: str, uname: str, grid=True) -> tuple[list, dict]:
    rows, series = [], {}
    Rn = R.to_numpy(dtype=np.float64)
    alive = R.notna().to_numpy()
    dates = R.index
    Ws = WS if grid else [PRIMARY["W"], 1, 12]
    Hs = HOLDS if grid else [1]
    Ks = KS if grid else [10]
    for W in Ws:
        mean, _ = L.trailing(R, W, "m")
        P = np.where(U.to_numpy() & alive, mean.to_numpy(), np.nan)
        for k in Ks:
            fin = np.isfinite(P)
            n = fin.sum(1)
            act_b = n >= 2 * k
            Wb = np.where(fin & act_b[:, None], 1.0 / np.maximum(n, 1)[:, None], 0.0)
            Wsel, act = weights_topk(P, k, "top")
            for H in Hs:
                Wt, acto = overlap(Wsel, act, H)
                Wbt, actb = overlap(Wb, act_b, H)
                s = realize(Wt, acto, Rn, dates)
                bch = realize(Wbt, actb, Rn, dates)
                is_primary = (set_name == PRIMARY["set"] and uname == PRIMARY["universe"] and W == PRIMARY["W"]
                              and H == PRIMARY["H"] and k == PRIMARY["k"])
                ap = ("eval_1990_2025", "post_2008_2025") if (is_primary or (W, H, k) in ALPHA_SPECS) else ()
                st = period_stats(s, bch, alpha_periods=ap)
                count(2)
                rows.append({"set": set_name, "universe": uname, "family": "topk_vs_ew", "W": W, "H": H, "k": k,
                             "primary": is_primary, "periods": st})
                if H == 1 and k == 10:
                    series[f"topk_W{W}_H1_k10"] = s
                    series[f"ew_W{W}_k10"] = bch
        # winners-minus-losers and TS factor momentum (H = 1) for selected W
        if W in (1, 6, 12):
            Wtop, act = weights_topk(P, 10, "top")
            Wbot, actb = weights_topk(P, 10, "bottom")
            s = realize(Wtop - Wbot, act & actb, Rn, dates)
            rows.append({"set": set_name, "universe": uname, "family": "cs_wml_top10_minus_bottom10", "W": W, "H": 1, "k": 10,
                         "primary": False, "periods": period_stats(s, None, alpha_periods=("post_2008_2025",))})
            count(2)
        if W in (1, 12):
            fin = np.isfinite(P)
            n = fin.sum(1)
            act = n >= 10
            posm = fin & (P > 0)
            negm = fin & (P <= 0)
            npos, nneg = posm.sum(1), negm.sum(1)
            Wl = np.where(posm & act[:, None], 1.0 / np.maximum(npos, 1)[:, None], 0.0)
            s_long = realize(Wl, act & (npos > 0), Rn, dates)
            Wew = np.where(fin & act[:, None], 1.0 / np.maximum(n, 1)[:, None], 0.0)
            b_ew = realize(Wew, act, Rn, dates)
            Wls = Wl - np.where(negm & act[:, None], 1.0 / np.maximum(nneg, 1)[:, None], 0.0)
            s_ls = realize(Wls, act & (npos > 0) & (nneg > 0), Rn, dates)
            rows.append({"set": set_name, "universe": uname, "family": "ts_long_positive_trailing", "W": W, "H": 1, "k": None,
                         "primary": False, "periods": period_stats(s_long, b_ew, alpha_periods=("post_2008_2025",))})
            rows.append({"set": set_name, "universe": uname, "family": "ts_ehsani_linnainmaa_long_short", "W": W, "H": 1,
                         "k": None, "primary": False, "periods": period_stats(s_ls, None, alpha_periods=("post_2008_2025",))})
            count(4)
            series[f"ts_ls_W{W}"] = s_ls
    return rows, series


def avg_spell(M: np.ndarray) -> float:
    """Average length of consecutive runs of True down each column (months a signal stays selected)."""
    runs = []
    for j in range(M.shape[1]):
        x = M[:, j].astype(int)
        if x.sum() == 0:
            continue
        d = np.diff(np.r_[0, x, 0])
        st, en = np.where(d == 1)[0], np.where(d == -1)[0]
        runs += list(en - st)
    return float(np.mean(runs)) if runs else float("nan")


def selection_diagnostics(R: pd.DataFrame, U: pd.DataFrame, W: int, k: int = 10, a="1990-01-01", b="2025-12-31") -> dict:
    """Which signals does the top-k by trailing-W mean pick (formation months in [a, b])?"""
    alive = R.notna().to_numpy()
    mean, _ = L.trailing(R, W, "m")
    P = np.where(U.to_numpy() & alive, mean.to_numpy(), np.nan)
    Wsel, act = weights_topk(P, k, "top")
    sel = (R.index >= pd.Timestamp(a)) & (R.index <= pd.Timestamp(b)) & act
    freq = pd.Series((Wsel[sel] > 0).sum(0), index=R.columns)
    cand = pd.Series((np.isfinite(P[sel])).sum(0), index=R.columns)
    share = (freq / max(int(sel.sum()), 1)).sort_values(ascending=False)
    d = doc.reindex(R.columns)
    picked = (Wsel[sel] > 0)
    candm = np.isfinite(P[sel])
    ew = (d["Stock Weight"] == "EW").to_numpy()
    price = (d["Cat.Data"] == "Price").to_numpy()
    liq = SETS["osap_liq20"].reindex(columns=R.columns)
    base = SETS["osap"].reindex(columns=R.columns)
    ratio = (liq.loc[a:b].mean() / base.loc[a:b].mean())
    top = share.head(15)
    return {"n_formations": int(sel.sum()),
            "top15_share_of_months": {s_: float(v) for s_, v in top.items()},
            "top15_pub_year": {s_: int(d.loc[s_, "Year"]) for s_ in top.index},
            "top15_stock_weight": {s_: str(d.loc[s_, "Stock Weight"]) for s_ in top.index},
            "top15_liq20_to_base_mean_ratio": {s_: (float(ratio[s_]) if np.isfinite(ratio[s_]) else None) for s_ in top.index},
            "frac_picks_EW_portfolios": float((picked & ew[None, :]).sum() / max(picked.sum(), 1)),
            "frac_candidates_EW_portfolios": float((candm & ew[None, :]).sum() / max(candm.sum(), 1)),
            "frac_picks_price_signals": float((picked & price[None, :]).sum() / max(picked.sum(), 1)),
            "frac_candidates_price_signals": float((candm & price[None, :]).sum() / max(candm.sum(), 1)),
            "n_distinct_signals_picked": int((freq > 0).sum()),
            "avg_consecutive_months_in_topk": avg_spell(picked)}


# ----------------------------------------------------------------------------- run
def main():
    res = {"description": __doc__, "settings": {"W": WS, "h": HS, "k": KS, "H": HOLDS, "primary": PRIMARY,
                                                "cost_bp_per_unit_factor_turnover": L.COST_BP, "boot_block_months": BLOCK,
                                                "B_sharpe": B_SR, "B_persistence": B_PT, "periods": PER, "eras": ERA_KEYS,
                                                "min_candidates": {"kernel": 10, "deciles": 20, "topk": "2k"}}}
    kernel, event_time, ptime, meta_rows, avail = {}, {}, {}, [], {}
    for set_name in ("osap", "jkp"):
        R = SETS[set_name]
        U = universes(R, set_name)
        kernel[set_name], event_time[set_name], ptime[set_name] = {}, {}, {}
        for uname, Um in U.items():
            kj, dstore = kernel_block(R, Um, f"{set_name}/{uname}", ERA_KEYS)
            kernel[set_name][uname] = kj
            event_time[set_name][uname] = {f"W{W}": decile_json(ds, R.index, ERA_KEYS) for W, ds in dstore.items()}
            ptime[set_name][uname] = {f"W{W}": persistence_block(ds, R.index, ERA_KEYS) for W, ds in dstore.items()}
            log(f"  persistence {set_name}/{uname}:",
                {f"W{W}": (v["full_1963_2025"].get("persistence_months"), v["eval_1990_2025"].get("persistence_months"))
                 for W, v in zip(WS, ptime[set_name][uname].values())})
            n_c = (Um & R.notna()).sum(1)
            avail[f"{set_name}_{uname}"] = {str(y): int(n_c.loc[f"{y}-06-30"]) for y in (1963, 1975, 1990, 1994, 2000, 2008, 2015, 2025)}
    # meta grid
    for set_name in ("osap", "osap_liq20", "jkp"):
        R = SETS[set_name]
        for uname, Um in universes(R, set_name).items():
            rows, ser = meta_block(R, Um, set_name, uname, grid=True)
            meta_rows += rows
            log(f"  meta {set_name}/{uname}: {len(rows)} rows")
    for set_name in ("osap_hold1", "osap_hold3", "osap_hold6", "osap_hold12"):
        R = SETS[set_name]
        for uname, Um in universes(R, set_name).items():
            rows, _ = meta_block(R, Um, set_name, uname, grid=False)
            meta_rows += rows
    # design-period selection (LA universe, OSAP; PIT has no design-period data): best net diff Sharpe in 1963-1989
    cand = [r for r in meta_rows if r["set"] == "osap" and r["universe"] == "la" and r["family"] == "topk_vs_ew"
            and r["periods"].get("design_1963_1989")]
    best = max(cand, key=lambda r: r["periods"]["design_1963_1989"]["diff_sr_net"] or -9)
    pit_twin = [r for r in meta_rows if r["set"] == "osap" and r["universe"] == "pit" and r["family"] == "topk_vs_ew"
                and r["W"] == best["W"] and r["H"] == best["H"] and r["k"] == best["k"]][0]
    design_sel = {"rule": "argmax over the OSAP LA grid (W, H, k) of the design-period (1963-1989) net Sharpe of "
                          "top-k minus EW; then evaluated out of sample (1990-2025) in the PIT universe",
                  "chosen": {"W": best["W"], "H": best["H"], "k": best["k"]},
                  "design_diff_sr_net_la": best["periods"]["design_1963_1989"]["diff_sr_net"],
                  "eval_pit": pit_twin["periods"].get("eval_1990_2025"),
                  "post2008_pit": pit_twin["periods"].get("post_2008_2025"),
                  "eval_la": best["periods"].get("eval_1990_2025")}
    liq_twin = [r for r in meta_rows if r["set"] == "osap_liq20" and r["universe"] == "pit" and r["family"] == "topk_vs_ew"
                and r["W"] == best["W"] and r["H"] == best["H"] and r["k"] == best["k"]][0]
    design_sel["eval_pit_liq20"] = liq_twin["periods"].get("eval_1990_2025")
    design_sel["post2008_pit_liq20"] = liq_twin["periods"].get("post_2008_2025")
    count()
    diag = {}
    for set_name in ("osap", "osap_liq20"):
        R = SETS[set_name]
        Um = universes(R, set_name)["pit"]
        for W in (1, 6, 12, 120):
            diag[f"{set_name}_pit_W{W}_k10"] = selection_diagnostics(R, Um, W)
    res["selection_diagnostics"] = diag
    prim = [r for r in meta_rows if r["primary"]][0]
    log("PRIMARY eval:", {k: prim["periods"]["eval_1990_2025"][k] for k in
                          ("sr_gross", "sr_net", "t_net", "diff_sr_gross", "diff_sr_net", "diff_t_net", "turnover_per_month")})
    log("PRIMARY post-2008:", {k: prim["periods"]["post_2008_2025"][k] for k in
                               ("sr_gross", "sr_net", "t_net", "diff_sr_gross", "diff_sr_net", "diff_t_net")})
    res.update({"n_variants": N_VARIANTS, "candidate_counts_june": avail, "persistence_kernel": kernel,
                "event_time": event_time, "persistence_time": ptime, "meta": meta_rows,
                "meta_primary": prim, "meta_design_selected": design_sel, "runtime_s": time.time() - T0})
    p = L.save(res, NAME)
    log("saved", p, "n_variants", N_VARIANTS)


if __name__ == "__main__":
    main()
