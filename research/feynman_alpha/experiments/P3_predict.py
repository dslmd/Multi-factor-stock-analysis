"""P3 predictions from the measured local-alpha parameters + out-of-sample realized checks (monthly data).

1. For each dataset x era: from the fitted autocorrelation (primary: acf_M1t = lag-1 term + one AR(1) component;
   alternatives whittle_M1t, vr_M1t, acf_M2), compute
     - IC(W) of the trailing W-period mean; W_opt; the Wiener (Kalman) optimal predictor;
     - single-candidate IR (per-period x sqrt(P), annual-horizon incl. P&L autocorrelation, long-run);
     - meta-IR = sqrt(N_eff) x single IR, N_eff = N^2 / sum_ij C_ij^2 (equal weights; P&L correlation ~ C^2);
     - net of switching cost (cost per unit position change; ETFs: + 1%/yr borrow on shorts); net-optimal window.
   CIs from the block-bootstrap parameter replicates of acf_M1t.
2. Realized, past-only, monthly datasets (osap_m, jkp_m, ind49_m, ff_m, etf_m), eras 1990-2007 and 2008-2025:
     (a) linear local-alpha strategy  d_i,t = (trailing-W mean - expanding mean)/sigma_i,t^2 ;  'total' version
         without subtracting the expanding mean; static benchmark d = expanding mean / sigma^2;
         W in {W_opt predicted from the PREVIOUS era, 1, 6, 12};
     (b) discover-then-use rule: on when trailing-W t > 2, off when t < 0 (or < 1), risk-scaled positions;
     (c) post-discovery return profile: mean of (r_{t+h} - expanding mean_t)/sigma_t after trailing t > 2, h = 1..60,
         raw and relative to the same-date mean over all candidates (removes era-level drift of the expanding mean).
   Position at month-end t earns r_{t+1}.  Newey-West t, moving-block bootstrap CI (6-month blocks), subperiods.
Writes results/P3_predict.json.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import P3_lib as L  # noqa: E402
import P3_measure as M  # noqa: E402

T0 = time.time()
RNG = np.random.default_rng(20270103)
N_VARIANTS = 0
ERAS_EVAL = {"1990-2007": ("1990-01-01", "2007-12-31", "1963-1989"),
             "2008-2025": ("2008-01-01", "2025-12-31", "1990-2007")}

# one-way cost per unit change of position (decimal), primary (HIGH) and stress (2x)
COST = {"osap_m": 0.0040, "jkp_m": 0.0040, "jkp_d": 0.0040, "ff_m": 0.0040, "ff_d": 0.0040,
        "ind49_m": 0.0006, "ind49_d": 0.0006, "ind49raw_m": 0.0005, "etf_m": None, "etf_d": None,
        "etfxs_d": None, "p2lib_d": 0.0010}
COST_NOTE = {"factor": "40 bp per unit of factor weight (20 bp one-way per leg x 2 legs), as in R1; stress 80 bp; "
                       "the factors' own internal rebalancing costs are NOT included (OSAP/JKP/French returns are gross)",
             "ind49": "industry minus market via ETF twins: 5 bp (small industry ETF, HIGH) + 1 bp (SPY); stress 2x",
             "etf": "table_cost() HIGH per ticker (copied from N2V_verify.py), stress 2x; borrow 1%/yr on shorts",
             "p2lib": "nominal 10 bp per unit change (library strategies are already net of their own costs)"}


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def comps_from_theta(kind, th, daily, tau_max=5000.0):
    spec = M.ModelSpec(kind, daily, tau_max)
    return spec.comps(np.asarray(th)), spec.theta1(np.asarray(th))


def etf_costs(names):
    return np.array([L.table_cost(n)[1] / 1e4 for n in names])


# ============================================================================================ predictions
def ic_rect_curve(gfun, Wmax):
    g = gfun(Wmax + 1)
    W = np.arange(1, Wmax + 1)
    cs = np.cumsum(g[1:Wmax + 1])
    out = np.empty(Wmax)
    for i, w in enumerate(W):
        k = np.arange(1, w)
        den = w * g[0] + 2 * np.sum((w - k) * g[1:w])
        out[i] = cs[w - 1] / np.sqrt(den * g[0])
    return W, out


def predict_one(comps, theta1, P, neff, kappa, borrow_sigma=0.0, Wmax=None, full=True, net_search=True):
    """Predictions for a standardised candidate with autocorrelation from (comps, theta1).
    viable = the best trailing-window IC is positive; if not, the trend-following meta-strategy is not traded
    (IR_meta_* = 0) and the raw numbers at the least-bad window are kept in IR_single_*."""
    gfun = L.gamma_from_comps(comps, theta1)
    if Wmax is None:
        Wmax = 120 if P == 12 else 504
    W, ic = ic_rect_curve(gfun, Wmax)
    jo = int(np.argmax(ic))
    Wopt = int(W[jo])
    viable = bool(ic[jo] > 1e-6)
    taus = [L.tau_of_phi(phi) for A, phi in comps if A > 0]
    tau_max = max(taus) if taus else 1.0
    K = int(min(Wmax + 12 * tau_max + 4 * P, 20000))
    csig = kappa * np.sqrt(P)
    sq = np.sqrt(2 / np.pi)
    rn = np.sqrt(neff)

    def stats(h):
        pm = L.pnl_moments_gamma(h, gfun, P, K)
        cost = csig * sq * pm["sd_dw"] + borrow_sigma * pm["sd_w"] / np.sqrt(2 * np.pi)
        mnet = pm["mean"] - cost
        pm["IR_ann_net"] = float(mnet * P / np.sqrt(pm["var_ann"]))
        pm["IR_pp_net"] = float(mnet / np.sqrt(pm["var"]) * np.sqrt(P))
        return pm

    g = 1.0 if viable else 0.0
    out = {"viable": viable, "W_opt_periods": Wopt if viable else None, "W_opt_months": Wopt * 12 / P if viable else None,
           "IC_at_W_opt": float(ic[jo])}
    s = stats(np.ones(Wopt) / Wopt)
    six = 6 if P == 12 else 126
    s6 = stats(np.ones(six) / six)
    out.update({"IR_single_pp": s["IR_pp"], "IR_single_ann": s["IR_ann"], "IR_single_lr": s["IR_lr"],
                "IR_single_ann_net": s["IR_ann_net"],
                "IR_meta_gross": g * s["IR_ann"] * rn, "IR_meta_gross_pp": g * s["IR_pp"] * rn,
                "IR_meta_net": g * s["IR_ann_net"] * rn,
                "W6m": {"IC": float(ic[six - 1]) if six <= Wmax else None, "IR_single_ann": s6["IR_ann"],
                        "IR_meta_gross": s6["IR_ann"] * rn, "IR_meta_net": s6["IR_ann_net"] * rn}})
    if net_search:
        # net-optimal rectangular window (trade only if the net IR is positive)
        Wg = np.unique(np.round(np.exp(np.linspace(0, np.log(Wmax), 30 if full else 12))).astype(int))
        best = max(((w, stats(np.ones(w) / w)["IR_ann_net"]) for w in Wg), key=lambda x: x[1])
        out["net_opt_rect"] = {"W_periods": int(best[0]), "W_months": best[0] * 12 / P, "IR_single_ann_net": best[1],
                               "IR_meta_net": max(best[1], 0.0) * rn}
        cand = [(best[0] * 12 / P, best[1], "rect")]
        if full:
            mems = np.exp(np.linspace(np.log(0.5), np.log(Wmax), 24))
            beste = max(((m, stats(L.ewma_h(np.exp(-1 / m), tol=1e-7, Jmax=20000))["IR_ann_net"]) for m in mems),
                        key=lambda x: x[1])
            out["net_opt_ewma"] = {"memory_periods": float(beste[0]), "memory_months": beste[0] * 12 / P,
                                   "IR_single_ann_net": beste[1], "IR_meta_net": max(beste[1], 0.0) * rn}
            cand.append((beste[0] * 12 / P, beste[1], "ewma"))
        bw = max(cand, key=lambda x: x[1])
        out["IR_meta_net_best"] = max(bw[1], 0.0) * rn
        out["net_best"] = {"filter": bw[2], "window_or_memory_months": bw[0] if bw[1] > 0 else None,
                           "IR_single_ann_net": bw[1], "traded": bool(bw[1] > 0)}
    if not full:
        return out
    # Wiener-optimal predictor (Kalman analogue for the fitted ACF)
    J = 120 if P == 12 else 504
    hw, r2 = L.wiener_predictor(gfun, J)
    sw = stats(hw)
    out["wiener"] = {"IC": float(np.sqrt(max(r2, 0))), "IR_single_ann": sw["IR_ann"], "IR_single_pp": sw["IR_pp"],
                     "IR_meta_gross": sw["IR_ann"] * rn, "IR_meta_net": sw["IR_ann_net"] * rn}
    out["ic_curve"] = {"W": W[:min(len(W), 60 if P == 12 else 252)], "IC": ic[:min(len(W), 60 if P == 12 else 252)]}
    return out


def dataset_predictions(name, meas):
    P = meas["P"]
    daily = P == 252
    res = {}
    for era, r in meas["eras"].items():
        fits = r["fits"]
        if "acf_M1t" not in fits:
            continue
        # equal-weight diversification: IR_meta / IR_single = N / sqrt(sum_ij R_ij), R_ij = P&L correlation ~ C_ij^2
        #   -> N_eff = N^2 / sum_ij C_ij^2  (numerically the participation ratio of the return correlation matrix)
        neff = r["N_eff_returns_PR"]
        tau_cap = float(r.get("tau_cap_periods", 5000.0))
        sd_ann = np.array([c["sd_ann"] for c in r["candidates"]])
        if COST.get(name) is None:                                   # ETFs: per-ticker table cost
            names = [c["name"] for c in r["candidates"]]
            cvec = etf_costs(names)
            if name == "etfxs_d":
                cvec = cvec + 1e-4
            kappa = float(np.median(cvec / sd_ann))
            borrow_sigma = float(np.median(0.01 / (sd_ann * np.sqrt(P))))   # b / (sigma_ann sqrt(P)) per unit sd(w)
            cost_desc = COST_NOTE["etf"]
        else:
            kappa = float(np.median(COST[name] / sd_ann))
            borrow_sigma = 0.0
            cost_desc = COST_NOTE["factor"] if name[:2] in ("os", "jk", "ff") else (
                COST_NOTE["ind49"] if name.startswith("ind") else COST_NOTE["p2lib"])
        out = {"N": r["n_candidates"], "N_eff_used": neff, "N_eff_def": "N^2 / sum_ij C_ij^2 (equal-weight, P&L corr ~ C^2)",
               "N_eff_PR_of_Csq_matrix": r["N_eff_pnl_PR_Csq"], "tau_cap_periods": tau_cap,
               "median_sd_ann": float(np.median(sd_ann)), "kappa_primary": kappa, "cost_note": cost_desc}
        for fk in ("acf_M1t", "whittle_M1t", "vr_M1t", "acf_M2", "whittle_M2"):
            if fk not in fits:
                continue
            kind = fk.split("_")[1]
            comps, th1 = comps_from_theta(kind, fits[fk]["theta_hat"], daily, tau_cap)
            try:
                pr = predict_one(comps, th1, P, neff, kappa, borrow_sigma, full=(fk == "acf_M1t"))
                pr_st = predict_one(comps, th1, P, neff, 2 * kappa, 2 * borrow_sigma, full=False)
                pr["IR_meta_net_stress2x"] = pr_st["IR_meta_net"]
                pr["IR_meta_net_best_stress2x"] = pr_st["IR_meta_net_best"]
                pr["W6m"]["IR_meta_net_stress2x"] = pr_st["W6m"]["IR_meta_net"]
            except Exception as e:  # pragma: no cover
                pr = {"error": str(e)}
            out[fk] = pr
            if fk == "acf_M1t":
                # persistent component only (lag-1 term set to 0): the 'local alpha' proper, without the
                # one-period effect (daily: stale prices / bid-ask; monthly: turn-of-month factor momentum)
                try:
                    pp = predict_one(comps, 0.0, P, neff, kappa, borrow_sigma, full=True)
                    pp_st = predict_one(comps, 0.0, P, neff, 2 * kappa, 2 * borrow_sigma, full=False)
                    pp["IR_meta_net_best_stress2x"] = pp_st["IR_meta_net_best"]
                except Exception as e:  # pragma: no cover
                    pp = {"error": str(e)}
                out["acf_M1t_persistent_only"] = pp
        # bootstrap CI (acf_M1t replicates)
        bt = fits["acf_M1t"].get("boot_theta")
        if bt is not None and len(bt) >= 20:
            sel = np.asarray(bt)[RNG.choice(len(bt), size=min(len(bt), 150), replace=False)]
            vals = {"W_opt_months": [], "IR_single_ann": [], "IR_meta_gross": [], "IR_meta_net": [], "IR_meta_net_best": []}
            nv = 0
            for th in sel:
                comps, th1 = comps_from_theta("M1t", th, daily, tau_cap)
                try:
                    pr = predict_one(comps, th1, P, neff, kappa, borrow_sigma, full=False)
                except Exception:
                    continue
                nv += int(pr["viable"])
                for k in vals:
                    vals[k].append(np.nan if pr[k] is None else pr[k])
            ok = {k: np.asarray(v, float) for k, v in vals.items()}
            out["acf_M1t_boot_CI95"] = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
                                        for k, v in ok.items() if np.isfinite(v).sum() >= 20}
            out["acf_M1t_boot_median"] = {k: float(np.nanmedian(v)) for k, v in ok.items() if np.isfinite(v).sum() >= 20}
            out["acf_M1t_boot_frac_viable"] = nv / max(len(vals["IR_meta_gross"]), 1)
        res[era] = out
        p0 = out.get("acf_M1t", {})
        log(f"  {name} {era}: W_opt={p0.get('W_opt_months')}m IR1={p0.get('IR_single_ann', np.nan):.3f} "
            f"meta gross={p0.get('IR_meta_gross', np.nan):.2f} net={p0.get('IR_meta_net', np.nan):.2f} "
            f"net_best={p0.get('IR_meta_net_best', np.nan):.2f} "
            f"(Neff={neff:.1f}, kappa={kappa:.4f}) CI={out.get('acf_M1t_boot_CI95', {}).get('IR_meta_gross')}")
    return res


# ============================================================================================ realized checks
def perf_stats(x, P=12, block=6):
    x = pd.Series(x).dropna()
    if len(x) < 24 or x.std() == 0:
        return None
    sr = x.mean() / x.std() * np.sqrt(P)
    v = x.values
    bs = []
    for _ in range(500):
        ix = L.block_indices(len(v), block, RNG)
        y = v[ix]
        if y.std() > 0:
            bs.append(y.mean() / y.std() * np.sqrt(P))
    yr = x.groupby(x.index.year).sum()
    yr = yr[x.groupby(x.index.year).size() >= 10]
    return {"n": int(len(x)), "sharpe": float(sr), "t_nw": L.nw_mean_t(v),
            "CI95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "sharpe_annual_agg": float(yr.mean() / yr.std()) if len(yr) > 3 and yr.std() > 0 else None,
            "mean_ann": float(x.mean() * P), "vol_ann": float(x.std() * np.sqrt(P))}


def realized_dataset(name, X, meas_pred):
    """X: full-history monthly returns (decimal, T x N).  Returns realized checks by era."""
    global N_VARIANTS
    R = X.astype("float64")
    sig = R.rolling(60, min_periods=24).std()
    mexp = R.expanding(min_periods=24).mean()
    if COST.get(name) is None:
        cvec = pd.Series(etf_costs(R.columns), index=R.columns)
        borrow = pd.Series(0.01, index=R.columns)
    else:
        cvec = pd.Series(COST[name], index=R.columns)
        borrow = pd.Series(0.0, index=R.columns)
    Rf = R.shift(-1)                                  # r_{t+1} aligned to formation date t
    pos_cache = {}

    def rule_positions(W, z_out):
        key = (W, z_out)
        if key not in pos_cache:
            tm = R.rolling(W, min_periods=W).mean()
            sdw = R.rolling(max(W, 24), min_periods=max(W, 24)).std()
            ts = (tm / (sdw / np.sqrt(W))).values
            pos = np.zeros(R.shape)
            for j in range(R.shape[1]):
                on = False
                for i in range(R.shape[0]):
                    x = ts[i, j]
                    if not np.isfinite(x):
                        on = False
                    elif not on and x > 2.0:
                        on = True
                    elif on and x < z_out:
                        on = False
                    pos[i, j] = 1.0 if on else 0.0
            pos_cache[key] = pd.DataFrame(pos, index=R.index, columns=R.columns)
        return pos_cache[key]

    out = {}
    for era, (a, b, prev) in ERAS_EVAL.items():
        pr_prev = meas_pred.get(prev, {}).get("acf_M1t", {})
        pr_same = meas_pred.get(era, {}).get("acf_M1t", {})
        W_prev = pr_prev.get("W_opt_months") if pr_prev else None
        W_oos = int(max(1, round(W_prev))) if W_prev else 6          # default 6 months if no viable previous fit
        res = {"W_oos_from_previous_era": W_oos, "previous_era_viable": bool(W_prev),
               "predicted_from_previous_era": {k: pr_prev.get(k) for k in ("IR_meta_gross", "IR_meta_gross_pp", "IR_meta_net",
                                                                           "IR_meta_net_best", "W_opt_months", "IR_single_ann")},
               "predicted_same_era": {k: pr_same.get(k) for k in ("IR_meta_gross", "IR_meta_gross_pp", "IR_meta_net",
                                                                  "IR_meta_net_best", "W_opt_months", "IR_single_ann")},
               "linear": {}, "rule": {}}
        # formation dates: t in [a - 1 month, b - 1 month] so that realized returns fall in the era
        fidx = R.index[(R.index >= pd.Timestamp(a) - pd.offsets.MonthEnd(1)) & (R.index < pd.Timestamp(b))]
        for W in sorted(set([W_oos, 1, 6, 12])):
            tm = R.rolling(W, min_periods=W).mean()
            for mode in ("local", "total"):
                f = tm - mexp if mode == "local" else tm
                d = (f / sig ** 2).loc[fidx]
                ok = d.notna() & Rf.loc[fidx].notna()
                d = d.where(ok)
                n_t = ok.sum(axis=1).replace(0, np.nan)
                gross = (d * Rf.loc[fidx]).sum(axis=1) / n_t
                dd = d.fillna(0.0).diff().abs()
                dd.iloc[0] = d.fillna(0.0).abs().iloc[0]
                cost = (dd * cvec).sum(axis=1) / n_t
                borr = ((-d).clip(lower=0) * borrow / 12).sum(axis=1) / n_t
                net = gross - cost - borr
                net2 = gross - 2 * cost - 2 * borr
                g = gross.copy()
                g.index = g.index + pd.offsets.MonthEnd(1)      # label by realisation month
                for s_ in (net, net2):
                    s_.index = s_.index + pd.offsets.MonthEnd(1)
                key = f"W{W}_{mode}"
                res["linear"][key] = {"gross": perf_stats(g), "net": perf_stats(net), "net_stress2x": perf_stats(net2),
                                      "turnover_over_gross_pos": float(dd.sum(axis=1).mean() / d.abs().sum(axis=1).mean()),
                                      "subperiods_gross": {f"{y0}-{y1}": perf_stats(g.loc[f"{y0}":f"{y1}"])
                                                           for y0, y1 in ((a[:4], str(int(a[:4]) + 8)),
                                                                          (str(int(a[:4]) + 9), b[:4]))}}
                N_VARIANTS += 1
                if mode == "local" and W == W_oos:
                    # realized P&L correlation participation ratio (diversification of per-candidate streams)
                    pc = (d * Rf.loc[fidx])
                    pc = pc.loc[:, pc.notna().mean() > 0.9].fillna(0.0)
                    if pc.shape[1] > 2:
                        Cm = np.corrcoef(pc.values.T)
                        Cm = np.nan_to_num(Cm)
                        nn = pc.shape[1]
                        res["N_eff_realized_equal_weight"] = float(nn ** 2 / max(np.sum(Cm), 1e-9))
                        res["N_eff_realized_pnl_PR"] = float(nn ** 2 / np.sum(Cm ** 2))
                        res["N_realized"] = int(nn)
                        sr_i = pc.mean() / pc.std() * np.sqrt(12)
                        res["mean_single_candidate_sharpe"] = float(sr_i.mean())
                        res["median_single_candidate_sharpe"] = float(sr_i.median())
                        port = pc.mean(axis=1)
                        res["equal_weight_portfolio_sharpe_same_candidates"] = float(port.mean() / port.std() * np.sqrt(12))
        # static benchmark
        d = (mexp / sig ** 2).loc[fidx]
        ok = d.notna() & Rf.loc[fidx].notna()
        d = d.where(ok)
        g = (d * Rf.loc[fidx]).sum(axis=1) / ok.sum(axis=1).replace(0, np.nan)
        g.index = g.index + pd.offsets.MonthEnd(1)
        res["static_benchmark_gross"] = perf_stats(g)
        N_VARIANTS += 1
        # discover-then-use rule
        for W in sorted(set([W_oos, 6, 12, 36])):
            for z_out in (0.0, 1.0):
                posdf = rule_positions(W, z_out)
                dpos = (posdf / sig).loc[fidx]
                ok = dpos.notna() & Rf.loc[fidx].notna()
                dpos = dpos.where(ok, 0.0)
                n_all = ok.sum(axis=1).replace(0, np.nan)
                gross = (dpos * Rf.loc[fidx].fillna(0.0)).sum(axis=1) / n_all
                dd = dpos.diff().abs()
                dd.iloc[0] = dpos.abs().iloc[0]
                net = gross - (dd * cvec).sum(axis=1) / n_all
                g = gross.copy()
                g.index = g.index + pd.offsets.MonthEnd(1)
                net.index = net.index + pd.offsets.MonthEnd(1)
                on_frac = float(posdf.loc[fidx].where(ok).mean().mean())
                # always-on risk-scaled benchmark over the same candidates
                dall = (1.0 / sig).loc[fidx].where(ok, 0.0)
                gall = (dall * Rf.loc[fidx].fillna(0.0)).sum(axis=1) / n_all
                gall.index = gall.index + pd.offsets.MonthEnd(1)
                res["rule"][f"W{W}_zout{z_out}"] = {"gross": perf_stats(g), "net": perf_stats(net), "frac_on": on_frac,
                                                    "entries_per_candidate_yr": float(
                                                        (posdf.loc[fidx].diff() > 0).sum().sum() / R.shape[1] / (len(fidx) / 12)),
                                                    "always_on_benchmark_gross": perf_stats(gall)}
                N_VARIANTS += 1
        out[era] = res
        li = res["linear"].get(f"W{W_oos}_local", {})
        log(f"  {name} {era}: W_oos={W_oos} local gross SR={((li.get('gross') or {}).get('sharpe'))} "
            f"net={((li.get('net') or {}).get('sharpe'))} | predicted(prev)={res['predicted_from_previous_era'].get('IR_meta_gross_pp')}")
    return out


def discovery_profile(name, X, H=60, Ws=(6, 12, 36)):
    """Event study: after trailing-W t > 2 (past-only), average standardised excess return at horizons 1..H,
    relative to the expanding mean at discovery.  Time-block bootstrap (12-month blocks of discovery dates)."""
    global N_VARIANTS
    R = X.astype("float64")
    sig = R.rolling(60, min_periods=24).std()
    mexp = R.expanding(min_periods=24).mean()
    out = {}
    fwd = [((R.shift(-h) - mexp) / sig) for h in range(1, H + 1)]   # standardised excess return at t+h
    for W in Ws:
        tm = R.rolling(W, min_periods=W).mean()
        sdw = R.rolling(max(W, 24), min_periods=max(W, 24)).std()
        ev = (tm / (sdw / np.sqrt(W))) > 2.0
        first = ev & ~ev.shift(1, fill_value=False)       # first month of a discovery episode
        for lab, (a, b) in {"1963-1989": ("1963-07-01", "1989-12-31"), "1990-2007": ("1990-01-01", "2007-12-31"),
                            "2008-2025": ("2008-01-01", "2025-12-31"), "1963-2025": ("1963-07-01", "2025-12-31")}.items():
            for kind, evm in (("all_months_t>2", ev), ("episode_start", first)):
                m = evm.loc[a:b]
                dates = m.index
                # per discovery date: mean over candidates of standardised excess return at each h (NaN beyond data)
                prof_t = np.full((len(dates), H), np.nan)
                cnt_t = np.zeros((len(dates), H))
                rel_t = np.full((len(dates), H), np.nan)
                for hi, F in enumerate(fwd):
                    Fa = F.loc[a:b]
                    Fv = Fa.where(m)
                    prof_t[:, hi] = Fv.sum(axis=1).values
                    cnt_t[:, hi] = Fv.notna().sum(axis=1).values
                    # same-date baseline: mean over ALL candidates (removes era-level drift of the expanding mean)
                    base = Fa.mean(axis=1).values
                    rel_t[:, hi] = prof_t[:, hi] - cnt_t[:, hi] * np.nan_to_num(base)
                if cnt_t[:, 0].sum() == 0:
                    continue
                n = cnt_t.sum(axis=0)
                nn_ = np.where(n > 0, n, np.nan)
                prof = np.nansum(prof_t, axis=0) / nn_
                rel = np.nansum(rel_t, axis=0) / nn_
                bs, bsr = [], []
                T_ = len(dates)
                for _ in range(300):
                    ix = L.block_indices(T_, 12, RNG)
                    den = np.maximum(cnt_t[ix].sum(axis=0), 1)
                    bs.append(np.nansum(prof_t[ix], axis=0) / den)
                    bsr.append(np.nansum(rel_t[ix], axis=0) / den)
                bs, bsr = np.array(bs), np.array(bsr)
                r12 = np.sqrt(12)
                # annualised Sharpe units: monthly standardised mean x sqrt(12)
                out[f"W{W}|{lab}|{kind}"] = {"h": list(range(1, H + 1)), "mean_z_ann": prof * r12,
                                              "CI95_lo": np.percentile(bs, 2.5, axis=0) * r12,
                                              "CI95_hi": np.percentile(bs, 97.5, axis=0) * r12,
                                              "rel_z_ann": rel * r12,
                                              "rel_CI95_lo": np.percentile(bsr, 2.5, axis=0) * r12,
                                              "rel_CI95_hi": np.percentile(bsr, 97.5, axis=0) * r12,
                                              "n_events_h1": float(n[0]),
                                              "avg_1_12": _nanmean_ann(prof[:12]),
                                              "avg_13_36": _nanmean_ann(prof[12:36]),
                                              "avg_37_60": _nanmean_ann(prof[36:60]),
                                              "rel_avg_1_12": _nanmean_ann(rel[:12]),
                                              "rel_avg_13_36": _nanmean_ann(rel[12:36]),
                                              "rel_avg_37_60": _nanmean_ann(rel[36:60]),
                                              "rel_avg_1_12_CI95": [float(np.percentile(bsr[:, :12].mean(axis=1), 2.5) * r12),
                                                                    float(np.percentile(bsr[:, :12].mean(axis=1), 97.5) * r12)],
                                              "rel_avg_13_36_CI95": [float(np.percentile(bsr[:, 12:36].mean(axis=1), 2.5) * r12),
                                                                     float(np.percentile(bsr[:, 12:36].mean(axis=1), 97.5) * r12)]}
                N_VARIANTS += 1
    return out


def _nanmean_ann(v):
    v = np.asarray(v, float)
    return float(np.nanmean(v) * np.sqrt(12)) if np.isfinite(v).any() else None


def fit_decay(h, y):
    """Least squares fit y = c + b exp(-h/tau) over h (ignoring NaN).  Returns tau, b, c."""
    from scipy import optimize
    h = np.asarray(h, float)
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    if ok.sum() < 8:
        return None
    best = None
    for t0 in (1.0, 3.0, 10.0, 30.0):
        try:
            p, _ = optimize.curve_fit(lambda x, c, b, t: c + b * np.exp(-x / t), h[ok], y[ok], p0=[0.0, y[ok][0], t0],
                                      bounds=([-5, -10, 1.0], [5, 10, 1000]), maxfev=5000)
            r = np.sum((y[ok] - (p[0] + p[1] * np.exp(-h[ok] / p[2]))) ** 2)
            if best is None or r < best[1]:
                best = (p, r)
        except Exception:
            continue
    if best is None:
        return None
    c, b, t = best[0]
    return {"tau_months": float(t), "initial_excess": float(b), "floor": float(c), "half_life_months": float(t * np.log(2))}


def main():
    meas = {}
    for p in sorted(L.RESULTS.glob("P3_measure_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("available"):
            meas[d["dataset"]] = d
    log("datasets with measurements:", list(meas))
    OUT = {"cost_notes": COST_NOTE, "predictions": {}, "realized": {}, "discovery_profile": {}}
    for name, d in meas.items():
        OUT["predictions"][name] = dataset_predictions(name, d)
    for name in ("osap_m", "jkp_m", "ind49_m", "ff_m", "etf_m"):
        if name not in meas:
            continue
        X, P, _ = M.load_dataset(name)
        OUT["realized"][name] = realized_dataset(name, X, OUT["predictions"][name])
        if name in ("osap_m", "jkp_m", "ind49_m", "etf_m"):
            prof = discovery_profile(name, X)
            for k, v in prof.items():
                v["decay_fit"] = fit_decay(v["h"], v["mean_z_ann"])
                v["decay_fit_rel"] = fit_decay(v["h"], v["rel_z_ann"])
            OUT["discovery_profile"][name] = prof
            k = "W12|1963-2025|episode_start"
            if k in prof:
                log(f"  {name} discovery profile {k}: 1-12 {prof[k]['avg_1_12']} 13-36 {prof[k]['avg_13_36']} "
                    f"37-60 {prof[k]['avg_37_60']} decay={prof[k]['decay_fit']} | relative to all candidates: "
                    f"1-12 {prof[k]['rel_avg_1_12']} {prof[k]['rel_avg_1_12_CI95']} 13-36 {prof[k]['rel_avg_13_36']} "
                    f"decay={prof[k]['decay_fit_rel']}")
    OUT["n_variants"] = N_VARIANTS
    OUT["runtime_s"] = time.time() - T0
    p = L.save_json(OUT, "P3_predict")
    log(f"saved {p}, n_variants={N_VARIANTS}")


if __name__ == "__main__":
    main()
