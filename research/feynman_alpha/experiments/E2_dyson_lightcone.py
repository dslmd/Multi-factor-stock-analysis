"""E2: Dyson resummation + retarded 'light-cone' propagator on economic networks (FF48 industries).

Networks (row-normalised, zero diagonal; A[i, j] = weight of source j in i's signal):
  io_cust  row-normalise(F)        i's sales shares to customer industries j     (BEA Use tables, year Y-2)
  io_supp  row-normalise(F')       i's purchase shares from supplier industries j
  io_both  row-normalise(F + F')
  *_xs     same with links between FF industries that share a BEA code removed (crosswalk artefact check)
  knn      5 nearest neighbours by correlation of market-residual DAILY returns, trailing 252 days, monthly refresh
  leadlag  trailing-window lag-1 ridge propagator (lam=1), off-diagonal positive part, row-normalised
           (monthly: 120 months, refit 12; weekly: 520 weeks, refit 13)
Signals:   S_{n,k}(t) = [A^n r(t-k)]_i normalised over available sources;  'o' = open walks (diag(A^n) := 0)
Frequencies: m (monthly), w (weekly W-FRI, skip 0/1), wg (weekly with a 1-day gap: signal from Thu-Thu weeks,
           trade Fri close, earn Fri-Fri -- the stale-price-robust weekly test).
Hyper-parameters fixed a priori (k=5, lam_Dyson=0.5, order 3, windows above).  Design <=1989, validation 1990-2026.
Output: results/E2_dyson_lightcone.json (summary statistics) and figures. The strategy return series
(E2_dyson_lightcone_returns_{m,wg}.csv, derived from the Ken French industry returns) go to data/private_results/
and are not published: the Ken French data library allows summary statistics and charts, not derived return series.
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # small matrices + shared 4-core box: avoid BLAS oversubscription
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import E2_lib as L  # noqa: E402

core, diagrams = L.core, L.diagrams
from data_terms import private_path  # noqa: E402  (src/ is on sys.path via E2_lib)
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

T0 = time.time()
RNG = np.random.default_rng(20261230)
NVAR = {"strategies": 0, "fm_specs": 0}
RES: dict = {"meta": {
    "experiment": "E2_dyson_lightcone",
    "universe": "FF49 VW industries minus 'Other' (48), excess returns",
    "io_table_rule": "signals in year Y use BEA table clip(Y-2,1997,2023); pre-1999 uses 1997 table (fundamental look-ahead)",
    "weights": "cs_rank_weights ($1 long/$1 short)",
    "fm": "cross-sectional OLS on z-scored regressors each period; NW t on the time series of coefficients; "
          "coef in % per period per 1 cs-sd; periods labelled by realisation date",
    "hyperparams_a_priori": {"knn_k": 5, "knn_window_days": 252, "leadlag_window": {"m": 120, "w": 520},
                             "leadlag_refit": {"m": 12, "w": 13}, "leadlag_ridge": 1.0, "dyson_lam": 0.5,
                             "lightcone_order": 3},
}}


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


# ============================================================================ data
Rd = core.industries(49, "vw", "d").drop(columns="Other")
Rm = core.industries(49, "vw", "m").drop(columns="Other")
Rw = core.industries(49, "vw", "w").drop(columns="Other")
Rg = core.compound(Rd, "W-THU")
Rg.index = Rg.index + pd.Timedelta(days=1)  # Thu-Thu week labelled by the following Friday (trade date)
Rg = Rg.reindex(Rw.index)
mkt_d = core.factors("d")["MKT"]
names = list(Rm.columns)
N = len(names)

SETUPS = {
    "m": {"Rs": Rm, "Rt": Rm, "freq": "m", "skips": [0, 1], "mom": (11, 1), "rev": [(1, 0, "REV1m")],
          "ext_lags": list(range(7))},
    "w": {"Rs": Rw, "Rt": Rw, "freq": "w", "skips": [0, 1], "mom": (48, 4),
          "rev": [(4, 0, "REV4w"), (1, 0, "REV1w")], "ext_lags": list(range(13))},
    "wg": {"Rs": Rg, "Rt": Rw, "freq": "w", "skips": [0], "mom": (48, 4),
           "rev": [(4, 0, "REV4w"), (1, 0, "REV1w")], "ext_lags": list(range(13))},
}

# ============================================================================ networks
tabs = L.io_tables(names)
tabs_xs = L.io_tables(names, cross_sector_only=True)
knn_mats, knn_dates = L.knn_mats(Rd, mkt_d, Rm.index, k=5, window=252)
log("kNN networks:", len(knn_mats))


def networks(key: str) -> dict:
    S = SETUPS[key]
    dates = S["Rs"].index
    nets = {}
    for kind in ["cust", "supp", "both"]:
        nets[f"io_{kind}"] = L.io_net(dates, tabs, kind, f"io_{kind}")
        nets[f"io_{kind}_xs"] = L.io_net(dates, tabs_xs, kind, f"io_{kind}_xs")
    look = dates - pd.Timedelta(days=1) if key == "wg" else dates
    nets["knn"] = L.map_net(knn_mats, knn_dates, dates, "knn", lookup_dates=look)
    if key == "m":
        nets["leadlag"] = L.ll_net(S["Rs"], window=120, refit=12, lam=1.0)
    else:
        nets["leadlag"] = L.ll_net(S["Rs"], window=520, refit=13, lam=1.0)
    return nets


# ---------------------------------------------------------------------------- network descriptives (part d)
def net_stats(A: np.ndarray) -> dict:
    ok = A.sum(1) > 0
    A = A[np.ix_(ok, ok)]
    ev = np.sort(np.abs(np.linalg.eigvals(A)))[::-1]
    A2, A3 = A @ A, A @ A @ A
    lam2 = float(ev[1])
    return {"n_nodes": int(ok.sum()), "abs_lambda2": round(lam2, 3),
            "corr_length_hops": round(float(-1 / np.log(lam2)), 2) if 0 < lam2 < 1 else None,
            "trace_A2_over_N": round(float(np.trace(A2) / len(A)), 4),
            "trace_A3_over_N": round(float(np.trace(A3) / len(A)), 4),
            "reciprocity": round(float((A * A.T).sum() / (A * A).sum()), 3),
            "row_hhi": round(float((A ** 2).sum(1).mean()), 3)}


netdesc = {}
for kind in ["cust", "supp", "both"]:
    for y in [1997, 2010, 2023]:
        _n = L.io_net(pd.DatetimeIndex([f"{y + 2}-06-30"]), tabs, kind)
        netdesc[f"io_{kind}_{y}"] = net_stats(_n.mats[int(_n.idx[0])])
netdesc["knn_2010"] = net_stats(knn_mats[knn_dates.searchsorted(pd.Timestamp("2010-12-31"))])
netdesc["knn_1980"] = net_stats(knn_mats[knn_dates.searchsorted(pd.Timestamp("1980-12-31"))])
RES["network_descriptives"] = netdesc

# ============================================================================ kernels
KER = {"h1": L.mpow(1), "h2": L.mpow(2), "h3": L.mpow(3), "h2o": L.mpow(2, zero_diag=True),
       "h3o": L.mpow(3, zero_diag=True), "d05": L.dyson_kernel(0.5)}


def d05o(A):
    P = diagrams.dyson(A, 0.5, None)
    np.fill_diagonal(P, 0.0)
    return P


KER["d05o"] = d05o
LOOPK = {"l2": L.mpow(2, diag_only=True), "l3": L.mpow(3, diag_only=True),
         "o2u": L.mpow(2, zero_diag=True), "o3u": L.mpow(3, zero_diag=True), "h1u": L.mpow(1)}


def zrow(a: np.ndarray) -> np.ndarray:
    mu = np.nanmean(a, axis=1, keepdims=True)
    sd = np.nanstd(a, axis=1, keepdims=True)
    sd[sd == 0] = np.nan
    return (a - mu) / sd


def build_signals(Sg: dict) -> dict:
    """Strategy signals from S_{n,k} arrays."""
    s = {}
    s["hop1"] = Sg[("h1", 0)]
    s["hop2"] = Sg[("h2", 0)]
    s["hop2o"] = Sg[("h2o", 0)]
    s["lc3"] = Sg[("h1", 0)] + Sg[("h2", 1)] + Sg[("h3", 2)]
    s["lc3o"] = Sg[("h1", 0)] + Sg[("h2o", 1)] + Sg[("h3o", 2)]
    s["lc3o_z"] = zrow(Sg[("h1", 0)]) + zrow(Sg[("h2o", 1)]) + zrow(Sg[("h3o", 2)])
    s["ret05o"] = Sg[("h1", 0)] + 0.5 * Sg[("h2o", 1)] + 0.25 * Sg[("h3o", 2)]
    s["inst3o"] = Sg[("h1", 0)] + Sg[("h2o", 0)] + Sg[("h3o", 0)]
    s["dys05"] = Sg[("d05", 0)]
    s["dys05o"] = Sg[("d05o", 0)]
    return s


SIG_DESC = {
    "hop1": "A r(t)  (1-hop, weighted mean of neighbours' returns)",
    "hop2": "A^2 r(t) incl. closed walks (diag)  [scouting '2-hop-only']",
    "hop2o": "open 2-walks (A^2 - diag A^2) r(t)",
    "lc3": "light cone A r(t) + A^2 r(t-1) + A^3 r(t-2)  (raw A^n, incl. closed walks)",
    "lc3o": "light cone with open walks  A r(t) + A2o r(t-1) + A3o r(t-2)",
    "lc3o_z": "light cone, open walks, each term cross-sectionally z-scored (equal weight per hop)",
    "ret05o": "retarded Dyson lam=0.5: A r(t) + .5 A2o r(t-1) + .25 A3o r(t-2)",
    "inst3o": "instantaneous (no retardation) A r(t) + A2o r(t) + A3o r(t)",
    "dys05": "full Dyson resolvent ((1-.5A)^-1 - 1) r(t), incl. loops",
    "dys05o": "full Dyson resolvent with diagonal (loops back to i) removed",
}
RES["signal_definitions"] = SIG_DESC
MAIN_NETS = ["io_cust", "io_supp", "io_both", "knn", "leadlag"]
XS_SIGS = ["hop1", "lc3o"]
SKIP1_SIGS = ["hop1", "hop2", "hop2o", "lc3o", "dys05o"]


# ============================================================================ FM helpers
def fm_run(y, X, dates, gs_groups=None, nmax=3, ks=(0, 1, 2, 3), prefix="X"):
    coefs, corr, nm = L.fama_macbeth(y, X, dates, gs_groups=gs_groups)
    tab = L.fm_table(coefs, nm)
    NVAR["fm_specs"] += 1
    out = {p: {"matrix": L.nk_matrix(v, nmax, list(ks), prefix), "n": v["n"], "start": v["start"], "end": v["end"],
               "controls": {c: [round(v["coef"][c], 4), round(v["t"][c], 2)] for c in nm if not c.startswith(prefix)}}
           for p, v in tab.items()}
    return out, corr, nm, coefs


gs_resid = L.gs_resid


def lc_summary(mat: dict) -> dict:
    """Peak lag per hop order and light-cone contrast beta_{n,n-1} - mean_{k!=n-1} beta_{n,k}."""
    co = np.array(mat["coef_pct"])
    tt = np.array(mat["t"])
    out = {}
    for n in range(co.shape[0]):
        row = co[n]
        kpk = int(np.nanargmax(row))
        others = [row[k] for k in range(len(row)) if k != n]
        out[f"n{n + 1}"] = {"peak_k": kpk, "peak_t": float(tt[n, kpk]),
                            "lc_contrast_pct": float(row[n] - np.mean(others)) if n < len(row) else None,
                            "t_at_k=n-1": float(tt[n, n]) if n < len(row) else None}
    return out


def profile_summary(coefs_pct: np.ndarray, tvals: np.ndarray, ks) -> dict:
    pos = np.clip(coefs_pct, 0, None)
    cen = float((np.array(ks) * pos).sum() / pos.sum()) if pos.sum() > 0 else np.nan
    sig = [int(k) for k, t in zip(ks, tvals) if t > 2]
    return {"peak_k": int(ks[int(np.argmax(coefs_pct))]), "centroid_k_pos": round(cen, 2),
            "mean_delay_periods_pos": round(cen + 1, 2), "lags_t_gt_2": sig,
            "sum_coef_pct": round(float(coefs_pct.sum()), 4)}


# ============================================================================ main loop
STRAT = {}       # (setup, net, sig, skip) -> results dict
RETS = {}        # selected return series for the CSV
INCR = {}
FM = {}
SPEED = {}
LOOPS = {}
OVERLAP = {}
PLACEBO = {}

for key, S in SETUPS.items():
    Rs, Rt, freq = S["Rs"], S["Rt"], S["freq"]
    dates = Rs.index
    nets = networks(key)
    log(f"setup {key}: networks built", {k: len(v.mats) for k, v in nets.items()})
    # own-return baselines (signals) and controls
    mom = L.own_mom(Rs, *S["mom"])
    base_sig = {"MOM": mom}
    for lb, sk, nm in S["rev"]:
        base_sig[nm] = L.own_mom(Rs, lb, sk) if lb > 1 else Rs
    base_ret = {}
    STRAT[key] = {}
    for nm, sig in base_sig.items():
        pr, W, res = L.evaluate(sig, Rt, freq, skip=0)
        base_ret[nm] = pr
        STRAT[key][f"own_{nm}"] = {"skip0": res}
        NVAR["strategies"] += 1
    yv = core.forward(Rt, 0).values.astype(float) * 1.0  # target r(t+1) aligned at signal row t
    own_lags = {f"own{k}": L.shifted(Rs.values.astype(float), k) for k in range(4)}
    mom_v = mom.values.astype(float)

    for nname, net in nets.items():
        is_xs = nname.endswith("_xs")
        lags_needed = [0, 1, 2, 3]
        if nname in ("io_cust", "io_supp", "io_both"):
            lags_needed = S["ext_lags"]
        kers = {k: v for k, v in KER.items()} if not is_xs else {k: KER[k] for k in ["h1", "h2o", "h3o"]}
        Sg = {}
        Sg.update(L.kernel_signals(Rs, net, {k: v for k, v in kers.items() if k in ("h1", "h2o", "h3o")},
                                   lags_needed))
        if not is_xs:
            Sg.update(L.kernel_signals(Rs, net, {k: v for k, v in kers.items() if k not in ("h1", "h2o", "h3o")},
                                       [0, 1, 2, 3]))
        # ---------------- strategies
        if is_xs:
            sigs = {"hop1": Sg[("h1", 0)], "lc3o": Sg[("h1", 0)] + Sg[("h2o", 1)] + Sg[("h3o", 2)]}
        else:
            sigs = build_signals(Sg)
        STRAT[key][nname] = {}
        prs = {}
        for sname, arr in sigs.items():
            Sdf = L.to_df(arr, Rs)
            STRAT[key][nname][sname] = {}
            for skip in S["skips"]:
                if skip > 0 and sname not in SKIP1_SIGS:
                    continue
                pr, W, res = L.evaluate(Sdf, Rt, freq, skip=skip)
                STRAT[key][nname][sname][f"skip{skip}"] = res
                NVAR["strategies"] += 1
                if skip == 0:
                    prs[sname] = pr
        if key == "m" or key == "wg":
            for sname in ["hop1", "lc3o", "hop2", "dys05o"]:
                if sname in prs:
                    RETS[f"{key}_{nname}_{sname}"] = prs[sname]
        # ---------------- incremental alpha (part c)
        INCR.setdefault(key, {})[nname] = {}
        bases_own = dict(base_ret)
        for sname, pr in prs.items():
            entry = {}
            for per, (a, b) in L.PERIODS.items():
                if sname == "hop1":
                    entry[per] = {"over_own": L.incr_alpha(pr, bases_own, freq, a, b)}
                else:
                    entry[per] = {"over_hop1": L.incr_alpha(pr, {"hop1": prs["hop1"]}, freq, a, b),
                                  "over_hop1_own": L.incr_alpha(pr, {"hop1": prs["hop1"], **bases_own}, freq, a, b)}
            INCR[key][nname][sname] = entry
        if nname == "io_cust":
            io_cust_hop1 = prs["hop1"]
        if nname == "knn":
            knn_hop1 = prs["hop1"]
        # ---------------- overlap diagnostics (2-hop vs 1-hop vs own)
        if not is_xs:
            def cs_corr(a, b):
                a = a - np.nanmean(a, 1, keepdims=True)
                b = b - np.nanmean(b, 1, keepdims=True)
                ok = np.isfinite(a) & np.isfinite(b)
                a, b = np.where(ok, a, 0), np.where(ok, b, 0)
                c = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))
                return float(np.nanmean(c))
            own0 = Rs.values.astype(float)
            OVERLAP.setdefault(key, {})[nname] = {
                "corr_hop1_hop2": cs_corr(Sg[("h1", 0)], Sg[("h2", 0)]),
                "corr_hop1_hop2open": cs_corr(Sg[("h1", 0)], Sg[("h2o", 0)]),
                "corr_hop2open_hop3open": cs_corr(Sg[("h2o", 0)], Sg[("h3o", 0)]),
                "corr_hop2_own": cs_corr(Sg[("h2", 0)], own0),
                "corr_hop2open_own": cs_corr(Sg[("h2o", 0)], own0),
                "corr_hop1_own": cs_corr(Sg[("h1", 0)], own0),
                "corr_dys05_own": cs_corr(Sg[("d05", 0)], own0),
                "corr_dys05o_own": cs_corr(Sg[("d05o", 0)], own0),
                "corr_lc3o_hop1": cs_corr(sigs["lc3o"], Sg[("h1", 0)]),
                "corr_lc3o_z_hop1": cs_corr(sigs["lc3o_z"], Sg[("h1", 0)]),
            }
        # ---------------- light-cone Fama-MacBeth (part b)
        if nname in MAIN_NETS:
            FM.setdefault(key, {})[nname] = {}
            ks = [0, 1, 2, 3]
            # spec A (task spec): raw A^n, controls own r(t) + MOM
            XA = {f"X{n}_{k}": Sg[(f"h{n}", k)] for n in (1, 2, 3) for k in ks}
            XA.update({"own0": own_lags["own0"], "mom": mom_v})
            outA, corrA, nmA, _ = fm_run(yv, XA, dates)
            # spec B (clean): open walks, controls own r(t-k), k=0..3, + MOM
            XB = {f"X{n}_{k}": Sg[((f"h{n}o" if n > 1 else "h1"), k)] for n in (1, 2, 3) for k in ks}
            XB.update(own_lags)
            XB["mom"] = mom_v
            outB, corrB, nmB, _ = fm_run(yv, XB, dates)
            # spec C: spec B with Gram-Schmidt across hop order within each lag (pure n-hop increments)
            outC, _, _, _ = fm_run(yv, XB, dates, gs_groups=[[f"X1_{k}", f"X2_{k}", f"X3_{k}"] for k in ks])
            for spec, o in [("A_task_raw", outA), ("B_open_ownlags", outB), ("C_open_gs", outC)]:
                for per in o:
                    o[per]["lightcone"] = lc_summary(o[per]["matrix"])
            # mean CS correlation among regressors (B)
            iB = [nmB.index(f"X{n}_{k}") for n in (1, 2, 3) for k in (0, 1)]
            FM[key][nname] = {"A_task_raw": outA, "B_open_ownlags": outB, "C_open_gs": outC,
                              "corr_B_X10_X20": float(corrB[nmB.index("X1_0"), nmB.index("X2_0")]),
                              "corr_B_X20_X30": float(corrB[nmB.index("X2_0"), nmB.index("X3_0")]),
                              "corr_B_X10_X21": float(corrB[nmB.index("X1_0"), nmB.index("X2_1")]),
                              "corr_A_X20_own0": float(corrA[nmA.index("X2_0"), nmA.index("own0")]),
                              "corr_A_X21_X11": float(corrA[nmA.index("X2_1"), nmA.index("X1_1")])}
            log(f"  FM {key} {nname}: B valid n x k t =", outB.get("valid", {}).get("matrix", {}).get("t"))
        # ---------------- speed of propagation: single-n pure-hop lag profiles (IO networks)
        if nname in ("io_cust", "io_supp", "io_both"):
            kx = S["ext_lags"]
            ctrl = dict(own_lags)
            ctrl["mom"] = mom_v
            prof = {}
            pure = {}
            for k in kx:
                x1 = Sg[("h1", k)]
                x2 = gs_resid(Sg[("h2o", k)], [x1])
                x3 = gs_resid(Sg[("h3o", k)], [x1, Sg[("h2o", k)]])
                pure[(1, k)], pure[(2, k)], pure[(3, k)] = x1, x2, x3
            for n in (1, 2, 3):
                X = {f"P{n}_{k}": pure[(n, k)] for k in kx}
                X.update(ctrl)
                coefs, _, nm = L.fama_macbeth(yv, X, dates)
                tab = L.fm_table(coefs, nm)
                NVAR["fm_specs"] += 1
                prof[f"n{n}"] = {}
                for per, v in tab.items():
                    co = np.array([v["coef"][f"P{n}_{k}"] for k in kx])
                    tv = np.array([v["t"][f"P{n}_{k}"] for k in kx])
                    prof[f"n{n}"][per] = {"coef_pct": np.round(co, 4).tolist(), "t": np.round(tv, 2).tolist(),
                                          **profile_summary(co, tv, kx)}
                # marginal (raw open walk, no 1-hop partialling) for n=2: does the 2-hop response peak later?
            X = {f"M2_{k}": Sg[("h2o", k)] for k in kx}
            X.update(ctrl)
            coefs, _, nm = L.fama_macbeth(yv, X, dates)
            tab = L.fm_table(coefs, nm)
            NVAR["fm_specs"] += 1
            prof["n2_marginal_open"] = {}
            for per, v in tab.items():
                co = np.array([v["coef"][f"M2_{k}"] for k in kx])
                tv = np.array([v["t"][f"M2_{k}"] for k in kx])
                prof["n2_marginal_open"][per] = {"coef_pct": np.round(co, 4).tolist(), "t": np.round(tv, 2).tolist(),
                                                 **profile_summary(co, tv, kx)}
            SPEED.setdefault(key, {})[nname] = {"lags": kx, **prof}
            # ---------------- loops (part d): closed walks vs open walks, unnormalised decomposition
            LS = L.kernel_signals(Rs, net, LOOPK, [0, 1], normalize=False)
            X = {"X1_0": LS[("h1u", 0)]}
            for n in (2, 3):
                for k in (0, 1):
                    X[f"O{n}_{k}"] = LS[(f"o{n}u", k)]
                    X[f"L{n}_{k}"] = LS[(f"l{n}", k)]
            X.update(own_lags)
            X["mom"] = mom_v
            coefs, _, nm = L.fama_macbeth(yv, X, dates)
            tab = L.fm_table(coefs, nm)
            NVAR["fm_specs"] += 1
            LOOPS.setdefault(key, {})[nname] = {per: {c: [round(v["coef"][c], 4), round(v["t"][c], 2)] for c in nm}
                                               for per, v in tab.items()}
            Xc = {"X1_0": LS[("h1u", 0)]}
            for k in (0, 1):
                Xc[f"Osum_{k}"] = LS[("o2u", k)] + LS[("o3u", k)]
                Xc[f"Lsum_{k}"] = LS[("l2", k)] + LS[("l3", k)]
            Xc.update(own_lags)
            Xc["mom"] = mom_v
            coefs, _, nm = L.fama_macbeth(yv, Xc, dates)
            tab = L.fm_table(coefs, nm)
            NVAR["fm_specs"] += 1
            LOOPS[key][nname]["combined"] = {per: {c: [round(v["coef"][c], 4), round(v["t"][c], 2)] for c in nm}
                                             for per, v in tab.items()}
        del Sg
    # IO customer momentum beyond the similarity (kNN) network + own effects
    INCR[key]["io_cust_hop1_over_knn_hop1_own"] = {
        per: L.incr_alpha(io_cust_hop1, {"knn_hop1": knn_hop1, **base_ret}, freq, a, b)
        for per, (a, b) in L.PERIODS.items()}
    log(f"setup {key} done")

RES["strategies"] = STRAT
RES["incremental_alpha"] = INCR
RES["fama_macbeth_lightcone"] = FM
_cnt = {}
for key in FM:
    for nname in FM[key]:
        for spec in ("A_task_raw", "B_open_ownlags", "C_open_gs"):
            for per in ("design", "valid"):
                d = FM[key][nname][spec].get(per)
                if not d:
                    continue
                for n in (2, 3):
                    lc = d["lightcone"][f"n{n}"]
                    c = _cnt.setdefault(f"{spec}|{per}", {"rows": 0, "peak_at_k=n-1": 0, "t_at_k=n-1_gt2": 0,
                                                          "t_at_k=n-1_sum": 0.0})
                    c["rows"] += 1
                    c["peak_at_k=n-1"] += int(lc["peak_k"] == n - 1)
                    c["t_at_k=n-1_gt2"] += int(lc["t_at_k=n-1"] > 2)
                    c["t_at_k=n-1_sum"] += lc["t_at_k=n-1"]
for c in _cnt.values():
    c["frac_peak_at_k=n-1"] = round(c["peak_at_k=n-1"] / c["rows"], 3)
    c["mean_t_at_k=n-1"] = round(c.pop("t_at_k=n-1_sum") / c["rows"], 2)
RES["lightcone_peak_frequency"] = {"null_frac": 0.25, "by_spec_period": _cnt}
RES["speed_profiles"] = SPEED
RES["loops_fm"] = LOOPS
RES["overlap"] = OVERLAP

# ============================================================================ placebo
log("placebo")
nets_m = networks("m")
pl = {}
for nname in ["io_cust", "io_supp", "io_both"]:
    net = nets_m[nname]
    real = STRAT["m"][nname]["hop1"]["skip0"]
    srs_full, srs_val, srs_lc = [], [], []
    for b in range(200):
        perm = RNG.permutation(N)
        pn = net.permuted(perm)
        Sg = L.kernel_signals(Rm, pn, {"h1": KER["h1"], "h2o": KER["h2o"], "h3o": KER["h3o"]}, [0, 1, 2])
        W = core.cs_rank_weights(L.to_df(Sg[("h1", 0)], Rm))
        pr = core.portfolio_returns(W, Rm)
        srs_full.append(L.sharpe(pr, "m"))
        srs_val.append(L.sharpe(pr.loc["1990":], "m"))
        lc = Sg[("h1", 0)] + Sg[("h2o", 1)] + Sg[("h3o", 2)]
        pr2 = core.portfolio_returns(core.cs_rank_weights(L.to_df(lc, Rm)), Rm)
        srs_lc.append(L.sharpe(pr2, "m"))
    srs_full, srs_val, srs_lc = map(np.array, (srs_full, srs_val, srs_lc))
    rl = STRAT["m"][nname]["lc3o"]["skip0"]["full"]["sharpe"]
    pl[nname] = {"n_perm": 200,
                 "hop1_full_real": real["full"]["sharpe"], "hop1_full_perm_mean": float(srs_full.mean()),
                 "hop1_full_perm_p95": float(np.percentile(srs_full, 95)),
                 "hop1_full_p_value": float((srs_full >= real["full"]["sharpe"]).mean()),
                 "hop1_valid_real": real["valid"]["sharpe"], "hop1_valid_perm_mean": float(srs_val.mean()),
                 "hop1_valid_perm_p95": float(np.percentile(srs_val, 95)),
                 "hop1_valid_p_value": float((srs_val >= real["valid"]["sharpe"]).mean()),
                 "lc3o_full_real": rl, "lc3o_full_perm_mean": float(srs_lc.mean()),
                 "lc3o_full_perm_p95": float(np.percentile(srs_lc, 95)),
                 "lc3o_full_p_value": float((srs_lc >= rl).mean())}
# random signal
noise = pd.DataFrame(RNG.standard_normal(Rm.shape), index=Rm.index, columns=Rm.columns).where(Rm.notna())
prn = core.portfolio_returns(core.cs_rank_weights(noise), Rm)
pl["random_signal_monthly"] = {"sharpe_full": L.sharpe(prn, "m"), "t": core.nw_tstat(prn)}
# timing placebo: 1-hop built from r(t-1) only (should be weaker if the effect is a 1-month lag)
for nname in ["io_cust", "io_supp", "io_both"]:
    Sg = L.kernel_signals(Rm, nets_m[nname], {"h1": KER["h1"]}, [1])
    pr = core.portfolio_returns(core.cs_rank_weights(L.to_df(Sg[("h1", 1)], Rm)), Rm)
    pl[f"{nname}_hop1_from_r(t-1)"] = {"sharpe_full": L.sharpe(pr, "m"), "sharpe_valid": L.sharpe(pr.loc["1990":], "m")}
RES["placebo"] = pl
log("placebo done", {k: (round(v.get("hop1_full_real", np.nan), 2), round(v.get("hop1_full_perm_p95", np.nan), 2))
                     for k, v in pl.items() if "hop1_full_real" in v})

# ============================================================================ save
RES["n_variants"] = dict(NVAR, total=NVAR["strategies"] + NVAR["fm_specs"])
RES["runtime_sec"] = round(time.time() - T0, 1)
p = core.save_json(RES, "E2_dyson_lightcone")
for fk in ("m", "wg"):
    pd.DataFrame({k[len(fk) + 1:]: v for k, v in RETS.items() if k.startswith(fk + "_")}).to_csv(
        private_path(f"E2_dyson_lightcone_returns_{fk}.csv"))   # return series: private copy only, not published
log("saved", p)

# ============================================================================ figures
try:
    fig, axes = plt.subplots(3, 4, figsize=(15, 9))
    for r, nname in enumerate(["io_cust", "io_supp", "io_both"]):
        for c, (key, per) in enumerate([("m", "design"), ("m", "valid"), ("wg", "design"), ("wg", "valid")]):
            ax = axes[r, c]
            mat = np.array(FM[key][nname]["B_open_ownlags"][per]["matrix"]["t"])
            im = ax.imshow(mat, cmap="RdBu_r", vmin=-4, vmax=4)
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=9)
            ax.set_xticks(range(4))
            ax.set_xticklabels([f"k={k}" for k in range(4)])
            ax.set_yticks(range(3))
            ax.set_yticklabels([f"n={n}" for n in (1, 2, 3)])
            ax.set_title(f"{nname} {key} {per}", fontsize=9)
            for n in range(3):  # light-cone cells k = n-1
                ax.add_patch(plt.Rectangle((n - 0.5, n - 0.5), 1, 1, fill=False, ec="k", lw=1.5))
    fig.suptitle("E2: FM t-stats of open-walk A^n r(t-k) (controls own r(t..t-3), MOM). Boxes = light cone k=n-1")
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_E2_lightcone_fm.png", dpi=110)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for c, nname in enumerate(["io_cust", "io_supp", "io_both"]):
        for r, key in enumerate(["m", "wg"]):
            ax = axes[r, c]
            sp = SPEED[key][nname]
            kx = np.array(sp["lags"])
            for n, col in zip((1, 2, 3), ("C0", "C1", "C2")):
                v = sp[f"n{n}"]["full"]
                co, tv = np.array(v["coef_pct"]), np.array(v["t"])
                se = np.where(tv != 0, np.abs(co / tv), np.nan)
                ax.errorbar(kx + (n - 2) * 0.12, co, yerr=2 * se, fmt="o-", color=col, ms=3, lw=1,
                            label=f"pure {n}-hop")
            ax.axhline(0, color="k", lw=0.5)
            ax.set_title(f"{nname} {'monthly' if key == 'm' else 'weekly (1-day gap)'} full sample", fontsize=9)
            ax.set_xlabel("lag k (periods)")
            ax.set_ylabel("% per period per 1 sd")
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_E2_speed_profiles.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    for col in ["m_io_both_hop1", "m_io_both_lc3o", "m_io_both_hop2", "m_io_both_dys05o", "m_io_cust_hop1",
                "m_io_supp_hop1", "m_knn_hop1"]:
        if col in RETS:
            x = RETS[col].loc["1990":]
            ax.plot(np.log1p(x).cumsum(), label=col, lw=1)
    ax.legend(fontsize=8)
    ax.set_title("E2 monthly long-short (rank, $1/$1) cumulative log return, 1990-2026 validation")
    fig.tight_layout()
    fig.savefig(core.RESULTS / "fig_E2_cum_valid.png", dpi=110)
    plt.close(fig)
except Exception as e:  # figures are optional
    log("figure error", repr(e))

# ============================================================================ concise printout
def line(key, nname, sname, skip=0):
    r = STRAT[key][nname][sname].get(f"skip{skip}", {})
    f = lambda p: (f"{r[p]['sharpe']:.2f}/{r[p]['alpha_t']:.1f}" if p in r and r[p].get('alpha_t') is not None
                   else "  -  ")
    be = r.get("valid", {}).get("breakeven_bps", np.nan)
    return f"{key:2s} {nname:12s} {sname:7s} s{skip}  full {f('full')}  design {f('design')}  valid {f('valid')}  recent {f('recent')}  BEv={be:.0f}bp"


print("\nSR / alpha-t by period  (setup network signal skip)")
for key in SETUPS:
    for nname in MAIN_NETS:
        for sname in ["hop1", "hop2", "hop2o", "lc3o", "lc3o_z", "inst3o", "dys05o"]:
            print(line(key, nname, sname))
    for nname in ["io_cust_xs", "io_supp_xs", "io_both_xs"]:
        print(line(key, nname, "hop1"))
print("\nIncremental alpha (valid 1990-2026) over hop1 + own MOM/REV + factors: alpha%/yr (t)")
for key in SETUPS:
    for nname in MAIN_NETS:
        row = []
        for sname in ["hop2", "hop2o", "lc3o", "lc3o_z", "ret05o", "inst3o", "dys05o"]:
            v = INCR[key][nname][sname]["valid"]["over_hop1_own"]
            row.append(f"{sname}:{v.get('alpha_ann', np.nan) * 100:.2f}({v.get('alpha_t', np.nan):.1f})")
        h = INCR[key][nname]["hop1"]["valid"]["over_own"]
        print(f"{key:2s} {nname:9s} hop1|own:{h['alpha_ann'] * 100:.2f}({h['alpha_t']:.1f}) ", " ".join(row))
print("n_variants", RES["n_variants"], "runtime", RES["runtime_sec"])
