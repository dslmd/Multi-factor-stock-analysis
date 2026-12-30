#!/usr/bin/env python3
"""E6 stock_propagators -- stock-level peer propagators on the Yahoo S&P1500 panel.

Diagram dictionary used here
  self-propagator G_ii       : own reversal              -r_i(t-h+1..t)
  tree-level propagator G_ij : peer (same GICS sub-industry, fallback sector if < 4 valid members) return,
                               leave-one-out, equal- or dollar-volume-weighted; 'catch-up gap' = peer - own
  leader -> follower legs    : top-3 dollar-volume names of the group -> bottom-half followers (Hou 2007)
  amputated (connected) legs : the same with market-residual returns e = r - beta_252d * r_EWmkt
  multi-hop / Dyson          : sub-industry kNN graph (k=5) from trailing 252d correlations,
                               A r, A^2 r, ((I - 0.5A)^-1 - I) r, and versions with return-to-self paths removed
Data: SURVIVORSHIP-BIASED Yahoo panel (current S&P1500 members, current GICS labels) 1995-2026.
Evaluation 2000-2026; design 2000-2007, validation 2008-2026, recent 2015-2026.  Nothing is tuned: h in
{1 (daily, skip 0/1), weekly, monthly}, 60d dollar volume (past-only), 252d betas, k=5, lam=0.5 and a $1M/day
liquidity floor are all fixed a priori.  Weekly/monthly are reported at skip 0 and with a 1-day implementation
lag ('w1','m1'); factor returns are compounded over exactly the same holding windows.

Usage:  python3 experiments/E6_stock_propagators.py                      (Yahoo panel, as reported)
        python3 experiments/E6_stock_propagators.py --prefix crsp --tag _crsp --topk 1500 --liq 0
        (survivorship-free re-run once src/build_crsp.py has produced data/clean/crsp_*; groups become
         FF49 with FF12 fallback; needs roughly 6-8 GB RAM for a 1990-2026 top-1500 panel)
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # shared 4-core box: multi-threaded BLAS thrashes under oversubscription

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
import core  # noqa: E402
import diagrams  # noqa: E402
import E6_lib as L  # noqa: E402

T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--prefix", default="stk", help="panel prefix: stk (Yahoo S&P1500) or crsp")
ap.add_argument("--tag", default="", help="suffix for the results name")
ap.add_argument("--topk", type=int, default=0, help="if >0: universe = top-K by trailing 60d dollar volume (past-only)")
ap.add_argument("--liq", type=float, default=1e6, help="minimum trailing 60d dollar volume (USD)")
ap.add_argument("--smoke", action="store_true", help="code-path test on every 8th stock (results tag _smoke)")
ARGS = ap.parse_args()
RESNAME = "E6_stock_propagators" + ARGS.tag + ("_smoke" if ARGS.smoke else "")
if ARGS.prefix == "stk":
    PERIODS = {"full": ("2000-01-01", "2026-12-31"), "design": ("2000-01-01", "2007-12-31"),
               "valid": ("2008-01-01", "2026-12-31"), "recent": ("2015-01-01", "2026-12-31")}
else:
    PERIODS = {"full": ("1991-01-01", "2026-12-31"), "design": ("1991-01-01", "2007-12-31"),
               "valid": ("2008-01-01", "2026-12-31"), "recent": ("2015-01-01", "2026-12-31")}
L.PERIODS = PERIODS


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


# =============================================================================== data
R = core.load(f"{ARGS.prefix}_ret_d").astype(np.float32)
R.columns = R.columns.astype(str)
if ARGS.smoke:
    R = R.iloc[:, ::8]
dates, cols = R.index, R.columns
DV = core.load(f"{ARGS.prefix}_dollarvol_d")
DV.columns = DV.columns.astype(str)
DV = DV.reindex(index=dates, columns=cols).astype(np.float32)
dv60 = DV.rolling(60, min_periods=20).mean().shift(1).astype(np.float32)  # window [t-60, t-1]: past-only
del DV
TOPK = None
if ARGS.topk > 0:
    rk = dv60.where(R.notna()).rank(axis=1, ascending=False)
    keep = (rk <= ARGS.topk).any(axis=0).values
    R, dv60, rk = R.loc[:, keep], dv60.loc[:, keep], rk.loc[:, keep]
    TOPK = (rk <= ARGS.topk).values
    del rk
    cols = R.columns
T, N = R.shape
Rv = np.ascontiguousarray(R.values)
dv60 = np.ascontiguousarray(dv60.values)
del R
UNIV = pd.read_csv(core.CLEAN / f"{ARGS.prefix}_universe.csv", index_col=0)
UNIV.index = UNIV.index.astype(str)
UNIV = UNIV.reindex(cols)
UNIV["subindustry"] = UNIV["subindustry"].fillna("NA_sub")
UNIV["sector"] = UNIV["sector"].fillna("NA_sec")
sub, sub_names = pd.factorize(UNIV["subindustry"])
sec, sec_names = pd.factorize(UNIV["sector"])
Gs, Gc = len(sub_names), len(sec_names)

mkt = np.nanmean(Rv if TOPK is None else np.where(TOPK, Rv, np.nan), axis=1).astype(np.float64)  # EW mkt, close t
beta = L.shift_down(L.rolling_beta(Rv, mkt, 252, 126))  # estimated on [t-252, t-1]
Ev = (Rv - beta * mkt[:, None]).astype(np.float32)  # amputated (market-residual) returns, known at close t
LIQ = ARGS.liq
BASEOK = np.isfinite(Rv) & np.isfinite(dv60) & np.isfinite(beta)
if TOPK is not None:
    BASEOK &= TOPK
UNI = BASEOK & (dv60 >= LIQ)
del beta
log(f"panel {T}x{N}, {Gs} sub-industries, {Gc} sectors; mean universe size 2000+: "
    f"{UNI[dates >= PERIODS['full'][0]].sum(1).mean():.0f} (no liquidity floor: "
    f"{BASEOK[dates >= PERIODS['full'][0]].sum(1).mean():.0f})")

Fd = core.factors("d")
Fd_al = Fd.reindex(dates)[L.FCOLS]
miss = int(Fd_al.loc[:"2026-10-30"].isna().any(axis=1).sum())
log(f"stock dates missing from factor calendar (<=2026-10-30): {miss}")


def window_factors(end_pos, labels):
    return pd.DataFrame(L.window_agg(Fd_al.values, end_pos, "compound", require_full=True),
                        index=labels, columns=L.FCOLS)


s_pos = pd.Series(np.arange(T), index=dates)
FR = {"d": {"labels": dates, "pos": np.arange(T), "ppy": 252}}
for f, rule, ppy in [("w", "W-FRI", 52), ("m", "ME", 12)]:
    last = s_pos.resample(rule).last().dropna().astype(int)
    FR[f] = {"labels": last.index, "pos": last.values, "ppy": ppy}

Rdf = pd.DataFrame(Rv, index=dates, columns=cols)
FR["d"].update(Rdrift=Rdf, specs={"d0": (Rdf, 0, Fd), "d1": (Rdf, 1, Fd)}, Xraw=Rv, Xres=Ev)
for f in ("w", "m"):
    pos, lab = FR[f]["pos"], FR[f]["labels"]
    H0 = pd.DataFrame(L.window_agg(Rv, pos, "compound"), index=lab, columns=cols)
    p1 = np.minimum(pos + 1, T - 1)
    H1 = pd.DataFrame(L.window_agg(Rv, p1, "compound"), index=lab, columns=cols)
    FR[f].update(Rdrift=H0, specs={f: (H0, 0, window_factors(pos, lab)), f + "1": (H1, 0, window_factors(p1, lab))},
                 Xraw=H0.values.astype(np.float32), Xres=L.window_agg(Ev, pos, "sum").astype(np.float32))
# sanity: our weekly windows == core.compound
chk = core.compound(pd.DataFrame(Rv[:, :50], index=dates, columns=cols[:50]), "W-FRI").reindex(FR["w"]["labels"])
dif = np.nanmax(np.abs(chk.values[1:] - FR["w"]["Xraw"][1:, :50]))
log(f"weekly window check vs core.compound: max abs diff {dif:.2e}")

# =============================================================================== evaluation machinery
RES, PR, LEGS = {}, {}, {}


def compact(s, keep_betas=False):
    if s is None:
        return None
    s = dict(s)
    ff = dict(s.get("ff", {}))
    if not keep_betas:
        ff.pop("betas", None)
    s["ff"] = ff
    return s


def evaluate(name, S, f, neutral=False, legs=False, quiet=False):
    fr = FR[f]
    Sdf = pd.DataFrame(S, index=fr["labels"], columns=cols)
    variants = [(name, None)] + ([(name + "_secneu", sec)] if neutral else [])
    for nm, groups in variants:
        W = core.cs_rank_weights(Sdf) if groups is None else L.sector_rank_weights(Sdf, groups)
        to = core.turnover(W, fr["Rdrift"])
        to = to[W.notna().any(axis=1)]
        RES[nm] = RES.get(nm, {})
        for spec, (Rp, skip, F) in fr["specs"].items():
            pr = core.portfolio_returns(W, Rp, skip)
            RES[nm][spec] = {p: compact(L.summarize(pr.loc[a:b], fr["ppy"], F, to.loc[a:b]), keep_betas=(p == "valid"))
                             for p, (a, b) in PERIODS.items()}
            RES[nm][spec]["avg_names"] = float(W.notna().sum(axis=1)[W.notna().any(axis=1)].mean())
            PR[(nm, spec)] = pr
            if legs and groups is None:
                Wl, Ws = W.clip(lower=0), W.clip(upper=0)
                Wb = W.notna().astype(float)
                Wb = Wb.div(Wb.sum(axis=1).replace(0, np.nan), axis=0).where(W.notna())
                bench = core.portfolio_returns(Wb, Rp, skip)
                pl = core.portfolio_returns(Wl, Rp, skip) - bench
                ps = core.portfolio_returns(Ws, Rp, skip) + bench
                LEGS.setdefault(nm, {})[spec] = {
                    leg: {p: compact(L.summarize(x.loc[a:b], fr["ppy"], F)) for p, (a, b) in PERIODS.items()}
                    for leg, x in (("long_minus_EW", pl), ("EW_minus_short", ps))}
            if not quiet:
                print("   " + line(nm, spec), flush=True)
        del W


def g(d, *ks, default=np.nan):
    for k in ks:
        if d is None or k not in d or d[k] is None:
            return default
        d = d[k]
    return d


def line(nm, spec):
    r = RES[nm][spec]
    return (f"{nm:22s} {spec:3s} SR full {g(r, 'full', 'sharpe'):5.2f} des {g(r, 'design', 'sharpe'):5.2f} | "
            f"val {g(r, 'valid', 'sharpe'):5.2f} a {g(r, 'valid', 'ff', 'alpha_ann') * 100:6.2f}% "
            f"t {g(r, 'valid', 'ff', 'alpha_t'):5.2f} | rec {g(r, 'recent', 'sharpe'):5.2f} "
            f"a {g(r, 'recent', 'ff', 'alpha_ann') * 100:6.2f}% t {g(r, 'recent', 'ff', 'alpha_t'):5.2f} | "
            f"TO {g(r, 'valid', 'turnover'):.2f} BE {g(r, 'valid', 'breakeven_bps'):6.1f}bp")


def masked(f, uni_mask):
    pos = FR[f]["pos"]
    um = uni_mask if f == "d" else uni_mask[pos]
    X = np.where(um, FR[f]["Xraw"], np.nan).astype(np.float32)
    Xe = np.where(um, FR[f]["Xres"], np.nan).astype(np.float32)
    DVf = np.where(um, dv60[pos], np.nan).astype(np.float32)
    return X, Xe, DVf


def rank_z(A):
    r = pd.DataFrame(A).rank(axis=1).values
    return (r - np.nanmean(r, axis=1, keepdims=True)) / np.nanstd(r, axis=1, keepdims=True)


def cs_perp(Y, X):
    """'Connected' cross-propagator input: per date, residual of rank-z(Y) on rank-z(X) (cross-sectional OLS),
    i.e. the part of the peer signal orthogonal to the stock's own return (normal ordering w.r.t. G_ii)."""
    ok = np.isfinite(Y) & np.isfinite(X)
    zy, zx = rank_z(np.where(ok, Y, np.nan)), rank_z(np.where(ok, X, np.nan))
    b = np.nansum(zy * zx, axis=1) / np.nansum(zx * zx, axis=1)
    return (zy - b[:, None] * zx).astype(np.float32)


HEAD_NEU = {"own_rev", "peer_dv", "gap_dv", "peer_dv_res", "gap_dv_res", "lf_lead", "lf_gap", "net1", "net2",
            "netD", "net1_res"}
HEAD_LEGS = {"own_rev", "peer_ew", "peer_dv", "gap_dv", "peer_dv_res", "gap_dv_res", "lf_lead", "lf_gap", "net1",
             "net1_res", "netD"}
STATS = {}


def run_peer_block(f, uni_mask, sub_, sec_, suffix="", names=None, main=False):
    """(a) tree-level peer propagators, (b) amputated versions, leader-follower, follower baselines."""
    want = (lambda n: True) if names is None else (lambda n: n in names)
    X, Xe, DVf = masked(f, uni_mask)
    one = np.where(np.isfinite(X), 1.0, np.nan).astype(np.float32)

    def ev(n, S):
        evaluate(n + suffix, S, f, neutral=main and n in HEAD_NEU, legs=main and n in HEAD_LEGS)

    if want("own_rev"):
        ev("own_rev", -X)
    if want("own_rev_res"):
        ev("own_rev_res", -Xe)
    foll = None
    if any(want(n) for n in ("lf_lead", "lf_gap", "f_own_rev", "f_peer_dv", "f_gap_dv")):
        Lr = L.leader_follower(X, DVf, sub_, Gs, sec_, Gc)
        foll = np.isfinite(Lr)
        if main:
            sel = (dates >= PERIODS["full"][0]) if f == "d" else (FR[f]["labels"] >= PERIODS["full"][0])
            STATS[f"followers_per_date_{f}"] = float(foll[sel].sum(1).mean())
        if want("lf_lead"):
            ev("lf_lead", Lr)
        if want("lf_gap"):
            ev("lf_gap", Lr - X)
        if want("f_own_rev"):
            ev("f_own_rev", np.where(foll, -X, np.nan))
        del Lr
    if any(want(n) for n in ("lf_lead_res", "lf_gap_res")):
        Le = L.leader_follower(Xe, DVf, sub_, Gs, sec_, Gc)
        if want("lf_lead_res"):
            ev("lf_lead_res", Le)
        if want("lf_gap_res"):
            ev("lf_gap_res", Le - Xe)
        del Le
    for wname, w in (("ew", one), ("dv", DVf)):
        if any(want(n) for n in (f"peer_{wname}", f"gap_{wname}", "f_peer_dv", "f_gap_dv", f"peer_{wname}_perp")):
            P, ns = L.peer_signal(X, w, sub_, Gs, sec_, Gc)
            if main and wname == "ew":
                ok = np.isfinite(X)
                sel = (dates >= PERIODS["full"][0]) if f == "d" else (FR[f]["labels"] >= PERIODS["full"][0])
                STATS[f"frac_subindustry_peers_{f}"] = float(((ns >= 4) & ok)[sel].sum() / ok[sel].sum())
            if want(f"peer_{wname}"):
                ev(f"peer_{wname}", P)
            if want(f"gap_{wname}"):
                ev(f"gap_{wname}", P - X)
            if wname == "dv" and want("peer_dv_perp"):
                ev("peer_dv_perp", cs_perp(P, X))
            if wname == "dv" and foll is not None:
                if want("f_peer_dv"):
                    ev("f_peer_dv", np.where(foll, P, np.nan))
                if want("f_gap_dv"):
                    ev("f_gap_dv", np.where(foll, P - X, np.nan))
            del P
        if any(want(n) for n in (f"peer_{wname}_res", f"gap_{wname}_res")):
            Pe, _ = L.peer_signal(Xe, w, sub_, Gs, sec_, Gc)
            if want(f"peer_{wname}_res"):
                ev(f"peer_{wname}_res", Pe)
            if want(f"gap_{wname}_res"):
                ev(f"gap_{wname}_res", Pe - Xe)
            del Pe


INC = {}


def save(final=False):
    n_variants = sum(len([k for k in v if k != "avg_names"]) for v in RES.values())
    n_primary = sum(len([s for s in v if s in ("d0", "d1", "w", "m")]) for v in RES.values())
    out = {"meta": {"experiment": "E6_stock_propagators", "complete": final,
                    "data": ("Yahoo S&P1500 daily (SURVIVORSHIP-BIASED, current members + current GICS)"
                             if ARGS.prefix == "stk" else f"{ARGS.prefix} panel"),
                    "periods": PERIODS, "args": vars(ARGS), "liquidity_floor_usd": LIQ,
                    "factor_model": "+".join(L.FCOLS) + " (daily; weekly/monthly compounded over the holding windows)",
                    "specs": {"d0": "daily h=1 skip0 (contaminated by stale prices/bid-ask)",
                              "d1": "daily h=1 skip1 (evidence)", "w": "weekly (W-FRI) skip0",
                              "w1": "weekly, 1-day implementation lag", "m": "monthly skip0",
                              "m1": "monthly, 1-day implementation lag"},
                    "n_variant_specs_evaluated": n_variants, "n_signal_specs_primary": n_primary,
                    "runtime_s": time.time() - T0, "stats": STATS},
           "results": RES, "legs": LEGS, "incremental": INC,
           "fama_macbeth": globals().get("FMR", {}), "permutation_null": globals().get("PERMR", {})}
    return core.save_json(out, RESNAME), n_variants, n_primary


# =============================================================================== (a)+(b) main runs
for f in ("d", "w", "m"):
    log(f"=== peer propagators, freq {f}")
    run_peer_block(f, UNI, sub, sec, main=True)
    save()

# =============================================================================== (c) multi-hop / Dyson
log("=== sub-industry network (kNN k=5 on trailing 252d correlations, refit monthly, past-only)")
Xs_d = L.group_mean(np.where(UNI, Rv, np.nan), sub, Gs)
Xse_d = L.group_mean(np.where(UNI, Ev, np.nan), sub, Gs)
refit_pos = s_pos.groupby(dates.to_period("M")).first().values
nets = {"": L.knn_networks(Xs_d, refit_pos), "_res": L.knn_networks(Xse_d, refit_pos)}
nets["_rndnet"] = L.knn_networks(Xs_d, refit_pos, rng=np.random.default_rng(7))
# network diagnostics: fraction of kNN edges inside the same GICS sector, mutuality
sub_sector = pd.Series(sec, index=sub).groupby(level=0).first().reindex(range(Gs)).values
diag_net = {}
for key in ("", "_res"):
    fr_in, mut, a2d = [], [], []
    for p, (A, ok) in list(nets[key].items())[::12]:
        E_ = A > 0
        rr, cc = np.where(E_)
        fr_in.append(float(np.mean(sub_sector[rr] == sub_sector[cc])))
        mut.append(float(np.mean(E_[cc, rr])))
        a2d.append(float(np.mean(np.diag(A @ A)[ok])))
    diag_net["raw" if key == "" else "res"] = {"frac_edges_same_sector": float(np.mean(fr_in)),
                                               "frac_mutual_edges": float(np.mean(mut)),
                                               "mean_A2_diag": float(np.mean(a2d))}
log(f"network diagnostics {diag_net}")
STATS["network"] = diag_net

for f in ("d", "w", "m"):
    log(f"=== network signals, freq {f}")
    X, Xe, _ = masked(f, UNI)
    for key, XX in (("", X), ("_res", Xe), ("_rndnet", X)):
        Xs_f = L.group_mean(XX, sub, Gs)
        sig = L.network_signals(Xs_f, FR[f]["pos"], nets[key], sub, lam=0.5, diagrams_mod=diagrams)
        for nm in (["net1", "net2", "netD", "net2_nd", "netD_nd"] if key != "_rndnet" else ["net1"]):
            S = np.where(np.isfinite(XX), sig[nm], np.nan)
            base = nm + key
            evaluate(base, S, f, neutral=base in HEAD_NEU, legs=base in HEAD_LEGS)
        del sig
    del X, Xe
    save()

# =============================================================================== propagator amplitudes (Fama-MacBeth)
log("=== Fama-MacBeth propagator amplitudes: r(t+1+skip) on rank-z of own, peer_dv, net1 (bp per period per 1 SD)")
from scipy.stats import rankdata  # noqa: E402

FMR = {}


def fama_macbeth(Y, Xs, min_n=100):
    K = Y.shape[0]
    C = np.full((K, len(Xs) + 1), np.nan)
    rho = np.full(K, np.nan)
    for t in range(K):
        m = np.isfinite(Y[t])
        for X in Xs:
            m &= np.isfinite(X[t])
        n = int(m.sum())
        if n < min_n:
            continue
        Z = []
        for X in Xs:
            r = rankdata(X[t][m])
            Z.append((r - r.mean()) / r.std())
        if len(Z) >= 2:
            rho[t] = float(np.mean(Z[0] * Z[1]))
        C[t] = np.linalg.lstsq(np.column_stack([np.ones(n)] + Z), Y[t][m].astype(np.float64), rcond=None)[0]
    return C, rho


for f, specs in (("d", ("d1",)), ("w", ("w", "w1")), ("m", ("m",))):
    X, _, DVf = masked(f, UNI)
    P, _ = L.peer_signal(X, DVf, sub, Gs, sec, Gc)
    sigN = L.network_signals(L.group_mean(X, sub, Gs), FR[f]["pos"], nets[""], sub, lam=0.5, diagrams_mod=diagrams)
    N1 = np.where(np.isfinite(X), sigN["net1"], np.nan)
    del sigN
    labels = FR[f]["labels"]
    for spec in specs:
        Rp, skip, _ = FR[f]["specs"][spec]
        Yv = Rp.values
        sh = 1 + skip
        Y = np.full_like(Yv, np.nan)
        Y[:-sh] = Yv[sh:]
        lab_real = pd.DatetimeIndex(list(labels[sh:]) + [pd.NaT] * sh)
        FMR[spec] = {}
        for mname, Xs in (("own", [X]), ("peer", [P]), ("own+peer", [X, P]), ("own+peer+net1", [X, P, N1])):
            C, rho = fama_macbeth(Y, Xs)
            names = ["const"] + mname.split("+")
            dfc = pd.DataFrame(C, index=lab_real, columns=names)
            dfc = dfc[dfc.index.notna()]
            FMR[spec][mname] = {}
            for per, (a, b) in PERIODS.items():
                x = dfc.loc[a:b].dropna()
                FMR[spec][mname][per] = {c: {"bp": float(x[c].mean() * 1e4), "t": L.nw_t(x[c])} for c in names[1:]}
                FMR[spec][mname][per]["n_periods"] = int(len(x))
                if mname == "own+peer":
                    FMR[spec][mname][per]["avg_cs_corr_own_peer"] = float(
                        pd.Series(rho, index=lab_real)[lambda z: z.index.notna()].loc[a:b].mean())
        v = FMR[spec]
        print(f"   {spec:3s} valid: own {g(v, 'own', 'valid', 'own', 'bp'):6.2f}bp(t{g(v, 'own', 'valid', 'own', 't'):5.2f}) "
              f"peer {g(v, 'peer', 'valid', 'peer', 'bp'):6.2f}bp(t{g(v, 'peer', 'valid', 'peer', 't'):5.2f}) | joint own "
              f"{g(v, 'own+peer', 'valid', 'own', 'bp'):6.2f}(t{g(v, 'own+peer', 'valid', 'own', 't'):5.2f}) peer "
              f"{g(v, 'own+peer', 'valid', 'peer', 'bp'):6.2f}(t{g(v, 'own+peer', 'valid', 'peer', 't'):5.2f}) "
              f"rho {g(v, 'own+peer', 'valid', 'avg_cs_corr_own_peer'):.2f} | +net1 "
              f"{g(v, 'own+peer+net1', 'valid', 'net1', 'bp'):6.2f}(t{g(v, 'own+peer+net1', 'valid', 'net1', 't'):5.2f}) "
              f"| recent joint peer {g(v, 'own+peer', 'recent', 'peer', 'bp'):6.2f}(t{g(v, 'own+peer', 'recent', 'peer', 't'):5.2f})",
              flush=True)
    del X, DVf, P, N1
save()

# =============================================================================== placebos + robustness
log("=== PLACEBO 1: shuffled peer-group labels (static random permutation of (sub-industry, sector) pairs)")
perm = np.random.default_rng(42).permutation(N)
sub_p, sec_p = sub[perm], sec[perm]
for f in ("d", "w", "m"):
    run_peer_block(f, UNI, sub_p, sec_p, suffix="_SHUF", names={"peer_dv", "gap_dv", "peer_ew", "lf_lead"})
log("=== PLACEBO 2: random signal")
rng = np.random.default_rng(123)
for f in ("d", "w", "m"):
    X, _, _ = masked(f, UNI)
    evaluate("random", np.where(np.isfinite(X), rng.standard_normal(X.shape).astype(np.float32), np.nan), f)
    del X
log("=== ROBUSTNESS: no liquidity floor (all names with 60d dollar volume and beta history)")
for f in ("d", "w", "m"):
    run_peer_block(f, BASEOK, sub, sec, suffix="_noliq", names={"own_rev", "peer_dv", "gap_dv", "lf_lead"})
save()

# =============================================================================== permutation null (weekly)
log("=== PERMUTATION NULL (weekly): 20 random relabelings of (sub-industry, sector) pairs; incremental t over own_rev")
PERMR = {}
Xw, _, DVw = masked("w", UNI)
null = {nm: {sp: {pr_: [] for pr_ in ("valid", "recent")} for sp in ("w", "w1")} for nm in ("peer_dv", "gap_dv")}
for k in range(20):
    pm = np.random.default_rng(1000 + k).permutation(N)
    Pp, _ = L.peer_signal(Xw, DVw, sub[pm], Gs, sec[pm], Gc)
    for nm, S in (("peer_dv", Pp), ("gap_dv", Pp - Xw)):
        Wp = core.cs_rank_weights(pd.DataFrame(S, index=FR["w"]["labels"], columns=cols))
        for sp, (Rp, skip, F) in FR["w"]["specs"].items():
            prp = core.portfolio_returns(Wp, Rp, skip)
            for per in ("valid", "recent"):
                a, b = PERIODS[per]
                null[nm][sp][per].append(L.incremental(prp, [PR[("own_rev", sp)]], F, 52, a, b)["alpha_t"])
del Xw, DVw
for nm in ("peer_dv", "gap_dv"):
    PERMR[nm] = {}
    for sp, (Rp, skip, F) in FR["w"]["specs"].items():
        PERMR[nm][sp] = {}
        for per in ("valid", "recent"):
            a, b = PERIODS[per]
            real = L.incremental(PR[(nm, sp)], [PR[("own_rev", sp)]], F, 52, a, b)["alpha_t"]
            z = np.array(null[nm][sp][per])
            PERMR[nm][sp][per] = {"real_t": real, "null_mean": float(z.mean()), "null_sd": float(z.std(ddof=1)),
                                  "null_max": float(z.max()), "p_emp": float((1 + (z >= real).sum()) / (1 + len(z))),
                                  "null_t": [round(float(v), 2) for v in z]}
            print(f"   {nm} | own_rev  {sp:3s} {per:6s}: real t {real:5.2f}  null mean {z.mean():5.2f} sd {z.std(ddof=1):4.2f} "
                  f"max {z.max():5.2f}  p_emp {PERMR[nm][sp][per]['p_emp']:.3f}", flush=True)

# =============================================================================== incremental alpha tests
log("=== incremental alpha (target on baselines + FF5+UMD+STR, NW t)")
SPECS = {"d0": ("d", "d0"), "d1": ("d", "d1"), "w": ("w", "w"), "w1": ("w", "w1"), "m": ("m", "m"), "m1": ("m", "m1")}


def inc(target, bases):
    key = f"{target} | {' + '.join(bases)}"
    INC[key] = {}
    for spec, (f, sp) in SPECS.items():
        if (target, spec) not in PR or any((b, spec) not in PR for b in bases):
            continue
        F = FR[f]["specs"][sp][2]
        INC[key][spec] = {p: L.incremental(PR[(target, spec)], [PR[(b, spec)] for b in bases], F, FR[f]["ppy"], a, b)
                          for p, (a, b) in PERIODS.items()}
    v = INC[key]
    print(f"   {key:48s} " + " ".join(
        f"{s}:{g(v, s, 'valid', 'alpha_ann') * 100:5.1f}%/t{g(v, s, 'valid', 'alpha_t'):5.2f}" for s in ("d1", "w", "m")),
          flush=True)


TESTS = [
    # (a) tree level vs self-propagator, weighting, Hou leader->follower
    ("peer_ew", ["own_rev"]), ("peer_dv", ["own_rev"]), ("peer_dv", ["peer_ew"]), ("peer_ew", ["peer_dv"]),
    ("peer_dv_perp", ["own_rev"]), ("gap_dv", ["own_rev", "peer_dv_perp"]),
    ("gap_ew", ["own_rev"]), ("gap_dv", ["own_rev"]), ("gap_dv", ["own_rev", "peer_dv"]),
    ("gap_dv", ["own_rev_res"]), ("gap_dv_secneu", ["own_rev_secneu"]), ("gap_dv_res_secneu", ["own_rev_secneu"]),
    ("lf_gap_secneu", ["own_rev_secneu"]), ("lf_gap", ["f_own_rev"]),
    ("lf_lead", ["f_own_rev", "f_peer_dv"]), ("lf_lead", ["f_peer_dv"]), ("lf_gap", ["f_gap_dv"]),
    ("lf_gap", ["f_own_rev", "f_peer_dv"]),
    # (b) amputated vs raw
    ("own_rev_res", ["own_rev"]), ("peer_ew_res", ["peer_ew"]), ("peer_dv_res", ["peer_dv"]),
    ("peer_dv", ["peer_dv_res"]), ("gap_dv_res", ["gap_dv"]), ("gap_dv", ["gap_dv_res"]),
    ("gap_ew_res", ["gap_ew"]), ("gap_dv_res", ["own_rev_res"]), ("lf_lead_res", ["lf_lead"]),
    ("peer_dv_res", ["own_rev", "peer_dv"]),
    # (c) multi-hop over 1-hop / tree level
    ("net1", ["peer_ew"]), ("net1_res", ["peer_ew_res"]),
    ("net2", ["net1"]), ("netD", ["net1"]), ("net2_nd", ["net1"]), ("netD_nd", ["net1"]),
    ("net2", ["net1", "peer_ew"]), ("netD", ["net1", "peer_ew"]), ("netD_nd", ["net1", "peer_ew"]),
    ("net2_res", ["net1_res"]), ("netD_res", ["net1_res"]), ("net2_nd_res", ["net1_res"]),
    ("netD_nd_res", ["net1_res"]), ("netD_res", ["net1_res", "peer_ew_res"]),
    # placebo: peer part should die once own reversal is controlled
    ("gap_dv_SHUF", ["own_rev"]), ("peer_dv_SHUF", ["own_rev"]), ("net1_rndnet", ["peer_ew"]),
]
for t_, b_ in TESTS:
    inc(t_, b_)

# =============================================================================== save + compact summary
p, n_variants, n_primary = save(final=True)
log(f"saved {p}  (variant-specs evaluated: {n_variants}; primary signal-specs d0/d1/w/m: {n_primary})")
print("\nLEGS (validation 2008-2026 / recent 2015-2026 Sharpe; long = long leg minus EW universe, short = EW minus short leg)")
for nm in ("own_rev", "gap_dv", "gap_dv_res", "lf_gap", "peer_dv", "net1"):
    for spec in ("d1", "w", "w1", "m"):
        lg = LEGS.get(nm, {}).get(spec)
        if lg:
            print(f"   {nm:12s} {spec:3s} long {g(lg, 'long_minus_EW', 'valid', 'sharpe'):5.2f}/"
                  f"{g(lg, 'long_minus_EW', 'recent', 'sharpe'):5.2f} (a t {g(lg, 'long_minus_EW', 'valid', 'ff', 'alpha_t'):5.2f})"
                  f"  short {g(lg, 'EW_minus_short', 'valid', 'sharpe'):5.2f}/{g(lg, 'EW_minus_short', 'recent', 'sharpe'):5.2f}"
                  f" (a t {g(lg, 'EW_minus_short', 'valid', 'ff', 'alpha_t'):5.2f})")

# =============================================================================== figure
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, spec in zip(axes, ("w", "d1")):
        for nm in ("own_rev", "peer_dv", "gap_dv", "gap_dv_res", "lf_lead", "net1", "netD"):
            if (nm, spec) in PR:
                x = PR[(nm, spec)].loc[PERIODS["full"][0]:]
                ax.plot(np.log1p(x).cumsum(), label=nm, lw=1)
        ax.axvline(pd.Timestamp(PERIODS["valid"][0]), color="k", ls=":", lw=0.8)
        ax.set_title(f"E6 stock propagators, spec {spec} (log cum. return, $1L/$1S)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(core.RESULTS / f"fig_E6_cum{ARGS.tag}{'_smoke' if ARGS.smoke else ''}.png", dpi=110)
    log("figure saved")
except Exception as e:  # pragma: no cover
    log(f"figure failed: {e}")
