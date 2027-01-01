#!/usr/bin/env python3
"""P2_persistence: once a simple strategy has "worked" over the last W trading days, for how many months does it keep
working?  Uses the P2 candidate library (net of HIGH shared-table costs, 1-day implementation lag).

(1) Persistence kernel: cross-sectional Spearman IC between trailing-W net Sharpe at month-end m and the net return
    in month m+h, h = 1..24 (raw returns, and returns standardised by trailing volatility).  Mean IC with NW t.
(2) Discovery event time: an event is the first month-end at which a candidate's trailing-W t-stat exceeds 2 after
    having been below 1.  Post-discovery net returns in months 1..24, pooled over events, SEs clustered by calendar
    month.  Units: z = monthly net return / (trailing-W daily vol x sqrt 21), winsorised at +-6 (mean z x sqrt 12 is
    an annualised Sharpe-equivalent); raw returns in bp/month as a second unit; and z in excess of the average
    eligible candidate in the same month (removes market-wide moves that lift every long-biased rule).
(3) Same for the top decile by trailing-W net Sharpe (every month), and for the primary meta selection (top-10,
    inverse-vol weights): the "book-age curve".
(4) Formation 2008-2016 versus 2017-2026 (and the pre-2008 design period).
(5) Recent versus older record: Fama-MacBeth slopes of next-month returns on the recent W-day Sharpe and on the
    Sharpe of the older, non-overlapping part of a 5-year window (does recent performance add anything?).
Persistence time = first month h after discovery whose pooled mean is NOT significantly positive (clustered t < 1.96),
with a 95% CI from a month-block bootstrap (blocks of 6 calendar months, 1,000 draws).  Also: first h with a
non-positive point estimate, and the half-life of an exponential fitted to months 1..12.

Writes results/P2_persistence.json.
Run:  cd research/feynman_alpha && nice -n 10 python3 experiments/P2_persistence.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as st  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import P2_lib as L  # noqa: E402

T0 = time.time()
NAME = "P2_persistence"
HMAX = 24
ZCAP = 6.0
N_BOOT = 1000
PRIMARY_W = 126
FORM = {"eval_2008_2026": ("2007-12-01", "2026-12-31"), "2008_2016": ("2007-12-01", "2016-11-30"),
        "2017_2026": ("2016-12-01", "2026-12-31"), "design_pre2008": ("1993-01-01", "2007-11-30")}


def log(*a):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"[{time.time() - T0:7.1f}s | {rss:6.0f} MB]", *a, flush=True)


def monthly_returns(cal, me_idx, N, chunk=400):
    """(n_me, N) compounded monthly net returns; NaN unless the candidate is live on every day of the month."""
    nme = len(me_idx)
    out = np.full((nme, N), np.nan, dtype=np.float32)
    starts = np.r_[0, me_idx[:-1] + 1]
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        x = np.array(L.lib("net", 1)[a:b], dtype=np.float64)         # (ch, T)
        lx = np.log1p(np.where(np.isfinite(x), x, 0.0))
        fin = np.isfinite(x)
        cs = np.concatenate([np.zeros((b - a, 1)), np.cumsum(lx, axis=1)], axis=1)
        cn = np.concatenate([np.zeros((b - a, 1)), np.cumsum(fin, axis=1)], axis=1)
        s = cs[:, me_idx + 1] - cs[:, starts]
        nn = cn[:, me_idx + 1] - cn[:, starts]
        full = nn == (me_idx + 1 - starts)[None, :]
        out[:, a:b] = np.where(full, np.expm1(s), np.nan).T
    return out


def cluster_mean_t(x: np.ndarray, cl: np.ndarray) -> dict:
    """Pooled mean with a CR1 cluster-robust SE (clusters = calendar months)."""
    ok = np.isfinite(x)
    x, cl = x[ok], cl[ok]
    n = len(x)
    if n < 20:
        return {"mean": None, "se": None, "t": None, "n": int(n), "n_clusters": 0}
    mu = x.mean()
    u, inv = np.unique(cl, return_inverse=True)
    G = len(u)
    S = np.bincount(inv, weights=x - mu)
    var = (S ** 2).sum() / n ** 2 * G / max(G - 1, 1)
    se = np.sqrt(var)
    return {"mean": float(mu), "se": float(se), "t": float(mu / se) if se > 0 else None, "n": int(n),
            "n_clusters": int(G)}


def month_sums(x: np.ndarray, cl: np.ndarray, nm: int):
    ok = np.isfinite(x)
    S = np.bincount(cl[ok], weights=x[ok], minlength=nm)
    S2 = np.bincount(cl[ok], weights=x[ok] ** 2, minlength=nm)
    n = np.bincount(cl[ok], minlength=nm).astype(float)
    return S, S2, n


def boot_curve(sums_by_h: list, nm: int, n_boot: int = N_BOOT, block: int = 6, seed: int = 7):
    """Bootstrap (month blocks) of the pooled mean and clustered t at each horizon.  sums_by_h: list of (S, n) per
    calendar month.  Returns (n_boot, H) arrays of means and t-stats."""
    ix = L.month_bootstrap_indices(nm, n_boot, block, seed)
    Wb = np.zeros((n_boot, nm))
    for b in range(n_boot):
        Wb[b] = np.bincount(ix[b], minlength=nm)
    Hn = len(sums_by_h)
    means = np.full((n_boot, Hn), np.nan)
    tst = np.full((n_boot, Hn), np.nan)
    for h, (S, n) in enumerate(sums_by_h):
        NW = Wb @ n
        mu = (Wb @ S) / np.maximum(NW, 1)
        # sum_g w_g (S_g - n_g mu)^2
        a1 = Wb @ (S * S)
        a2 = Wb @ (S * n)
        a3 = Wb @ (n * n)
        ss = a1 - 2 * mu * a2 + mu * mu * a3
        G = Wb @ (n > 0).astype(float)
        var = ss / np.maximum(NW, 1) ** 2 * G / np.maximum(G - 1, 1)
        means[:, h] = mu
        tst[:, h] = mu / np.sqrt(np.maximum(var, 1e-300))
    return means, tst


def first_not_sig(tvec, thr=1.96):
    for h, t in enumerate(tvec):
        if t is None or not np.isfinite(t) or t < thr:
            return h + 1
    return len(tvec) + 1          # significant through the last horizon: "> HMAX"


def first_nonpos(mvec):
    for h, m in enumerate(mvec):
        if m is None or not np.isfinite(m) or m <= 0:
            return h + 1
    return len(mvec) + 1


HL_BOUND = 60 * np.log(2)        # tau grid tops out at 60 months: a half-life at this value means "no decay seen"


def half_life(mvec):
    """Half-life (months) of an exponential a*exp(-h/tau) fitted by least squares to the positive part of months
    1..12 (None if the month-1 mean is not positive)."""
    y = np.array([np.nan if m is None else m for m in mvec[:12]], dtype=float)
    if not np.isfinite(y[0]) or y[0] <= 0:
        return None
    h = np.arange(1, len(y) + 1)
    best = None
    for tau in np.linspace(0.2, 60, 600):
        f = np.exp(-h / tau)
        a = np.nansum(f * y) / np.nansum(f * f)
        sse = np.nansum((y - a * f) ** 2)
        if best is None or sse < best[0]:
            best = (sse, tau, a)
    return float(best[1] * np.log(2))


def curve_summary(per_h: list[dict], boot=None) -> dict:
    means = [d["mean"] for d in per_h]
    tv = [d["t"] for d in per_h]
    out = {"by_month": per_h, "persistence_time_months": first_not_sig(tv),
           "first_nonpositive_month": first_nonpos(means), "half_life_months": half_life(means),
           "half_life_at_fit_upper_bound": bool(half_life(means) is not None and half_life(means) >= HL_BOUND - 1e-9),
           "cum_mean_months_1_12": float(np.nansum([m for m in means[:12] if m is not None])),
           "cum_mean_months_13_24": float(np.nansum([m for m in means[12:24] if m is not None]))}
    if boot is not None:
        bm, bt = boot
        pt = np.array([first_not_sig(list(bt[b])) for b in range(bt.shape[0])])
        fn = np.array([first_nonpos(list(bm[b])) for b in range(bm.shape[0])])
        out["persistence_time_boot_ci95"] = [float(np.percentile(pt, 2.5)), float(np.percentile(pt, 97.5))]
        out["persistence_time_boot_median"] = float(np.median(pt))
        out["persistence_time_boot_dist"] = {str(int(k)): float(v) for k, v in
                                             pd.Series(pt).value_counts(normalize=True).sort_index().items()}
        out["first_nonpositive_boot_ci95"] = [float(np.percentile(fn, 2.5)), float(np.percentile(fn, 97.5))]
        out["month1_mean_boot_ci95"] = L.ci(bm[:, 0])
    return out


def main():
    cal = pd.DatetimeIndex(pd.read_parquet(L.CACHE / "calendar_rf.parquet")["date"])
    T = len(cal)
    meta = pd.read_csv(L.CLEAN / "p2_library_meta.csv")
    N = len(meta)
    me_idx = L.month_end_idx(cal)
    nme = len(me_idx)
    me_dates = cal[me_idx]
    fam = meta["family"].to_numpy()
    M = monthly_returns(cal, me_idx, N)                      # (nme, N)
    log(f"monthly returns: {M.shape}, finite {np.isfinite(M).mean():.3f}")
    tr = np.load(L.CACHE / "trail_net1.npz")
    TS = {W: {k: tr[f"{k}_{W}"] for k in ("mean", "std", "nvalid", "nnz")} for W in L.WINDOWS}
    res = {"what": "how long a freshly found library strategy keeps working (net, lag-1, HIGH costs)",
           "units": {"z": "monthly net return / (trailing-W daily vol * sqrt(21)), winsorised at +-6; "
                          "annualised Sharpe-equivalent = mean z * sqrt(12)",
                     "raw_bp": "monthly net return in bp at each candidate's own scale",
                     "z_excess": "z minus the mean z of all candidates eligible at formation (same month)"}}

    def form_mask(lab):
        a, b = FORM[lab]
        return (me_dates >= pd.Timestamp(a)) & (me_dates <= pd.Timestamp(b))

    # ------------------------------------------------------------------ (1) persistence kernel
    kern = {}
    for W in L.WINDOWS:
        el, sr, tt = L.eligible_sr(TS[W], W)
        sdm = TS[W]["std"].astype(float) * np.sqrt(21)
        kern[str(W)] = {}
        ic_raw = np.full((nme, HMAX), np.nan)
        ic_z = np.full((nme, HMAX), np.nan)
        for m in range(nme):
            e = np.where(el[m])[0]
            if len(e) < 50:
                continue
            x = sr[m, e]
            rx = st.rankdata(x)
            for h in range(1, HMAX + 1):
                if m + h >= nme:
                    break
                y = M[m + h, e].astype(float)
                ok = np.isfinite(y)
                if ok.sum() < 50:
                    continue
                ic_raw[m, h - 1] = st.spearmanr(x[ok], y[ok])[0]
                z = np.clip(y[ok] / sdm[m, e][ok], -ZCAP, ZCAP)
                ic_z[m, h - 1] = st.spearmanr(x[ok], z)[0]
        for lab in FORM:
            fm = form_mask(lab)
            kern[str(W)][lab] = {
                "mean_ic_raw": [L.clean(np.nanmean(ic_raw[fm, h])) for h in range(HMAX)],
                "t_ic_raw": [L.nw_t(ic_raw[fm, h]) for h in range(HMAX)],
                "mean_ic_z": [L.clean(np.nanmean(ic_z[fm, h])) for h in range(HMAX)],
                "t_ic_z": [L.nw_t(ic_z[fm, h]) for h in range(HMAX)],
                "n_months": [int(np.isfinite(ic_raw[fm, h]).sum()) for h in range(HMAX)]}
        k0 = kern[str(W)]["eval_2008_2026"]
        log(f"kernel W={W}: IC h1 {k0['mean_ic_raw'][0]:.3f} (t {k0['t_ic_raw'][0]}), h3 {k0['mean_ic_raw'][2]:.3f}, "
            f"h12 {k0['mean_ic_raw'][11]:.3f}")
    res["persistence_kernel"] = kern

    # ------------------------------------------------------------------ (2) discovery event time
    nm_total = nme
    disc = {}
    boots_store = {}
    for W in L.WINDOWS:
        el, sr, tt = L.eligible_sr(TS[W], W)
        sdm = TS[W]["std"].astype(float) * np.sqrt(21)
        # event detection (state machine per candidate over month-ends)
        ev_c, ev_m = [], []
        for c in range(N):
            armed = False
            tc = tt[:, c]
            for m in range(nme):
                v = tc[m]
                if not np.isfinite(v):
                    continue
                if v < 1.0:
                    armed = True
                elif v > 2.0 and armed:
                    ev_c.append(c)
                    ev_m.append(m)
                    armed = False
        ev_c = np.array(ev_c, dtype=np.int64)
        ev_m = np.array(ev_m, dtype=np.int64)
        # cross-sectional mean z of all eligible at formation, per (m, h) (benchmark for the excess version)
        zbar = np.full((nme, HMAX), np.nan)
        for m in range(nme):
            e = np.where(el[m])[0]
            if len(e) == 0:
                continue
            for h in range(1, HMAX + 1):
                if m + h >= nme:
                    break
                z = np.clip(M[m + h, e] / sdm[m, e], -ZCAP, ZCAP)
                zbar[m, h - 1] = np.nanmean(z)
        disc[str(W)] = {"n_events_total": int(len(ev_c))}
        for lab in FORM:
            fm = form_mask(lab)[ev_m]
            c_, m_ = ev_c[fm], ev_m[fm]
            per = {"z": [], "raw_bp": [], "z_excess": []}
            sums = []
            for h in range(1, HMAX + 1):
                mh = m_ + h
                okh = mh < nme
                c2, m2, mh2 = c_[okh], m_[okh], mh[okh]
                r = M[mh2, c2].astype(float)
                z = np.clip(r / sdm[m2, c2], -ZCAP, ZCAP)
                zx = z - zbar[m2, h - 1]
                per["z"].append({"h": h, **cluster_mean_t(z, mh2)})
                per["raw_bp"].append({"h": h, **cluster_mean_t(r * 1e4, mh2)})
                per["z_excess"].append({"h": h, **cluster_mean_t(zx, mh2)})
                if lab == "eval_2008_2026" or W == PRIMARY_W:
                    S, S2, n = month_sums(z, mh2, nm_total)
                    sums.append((S, n))
            bt = boot_curve(sums, nm_total) if (lab == "eval_2008_2026" or W == PRIMARY_W) else None
            disc[str(W)][lab] = {"n_events": int(len(c_)),
                                 "events_by_family": pd.Series(fam[c_]).value_counts().to_dict() if len(c_) else {},
                                 "z": curve_summary(per["z"], bt), "raw_bp": curve_summary(per["raw_bp"]),
                                 "z_excess": curve_summary(per["z_excess"])}
            for d in disc[str(W)][lab]["z"]["by_month"]:
                d["sharpe_equiv_ann"] = None if d["mean"] is None else d["mean"] * np.sqrt(12)
        d0 = disc[str(W)]["eval_2008_2026"]
        log(f"discovery W={W}: events {d0['n_events']}, z h1 {d0['z']['by_month'][0]['mean']:.3f} "
            f"(t {d0['z']['by_month'][0]['t']:.2f}), persistence {d0['z']['persistence_time_months']} "
            f"CI {d0['z'].get('persistence_time_boot_ci95')}")
    res["discovery_event_time"] = disc

    # ------------------------------------------------------------------ (3) top decile by trailing-W Sharpe
    topd = {}
    for W in L.WINDOWS:
        el, sr, tt = L.eligible_sr(TS[W], W)
        sdm = TS[W]["std"].astype(float) * np.sqrt(21)
        rows_c, rows_m = [], []
        for m in range(nme):
            e = np.where(el[m])[0]
            if len(e) < 50:
                continue
            q = np.nanpercentile(sr[m, e], 90)
            sel = e[sr[m, e] >= q]
            rows_c.append(sel)
            rows_m.append(np.full(len(sel), m))
        rc = np.concatenate(rows_c)
        rm = np.concatenate(rows_m)
        # benchmark: mean z of all eligible at m
        zbar = np.full((nme, HMAX), np.nan)
        for m in range(nme):
            e = np.where(el[m])[0]
            if len(e) < 50:
                continue
            for h in range(1, HMAX + 1):
                if m + h < nme:
                    zbar[m, h - 1] = np.nanmean(np.clip(M[m + h, e] / sdm[m, e], -ZCAP, ZCAP))
        topd[str(W)] = {}
        for lab in FORM:
            fm = form_mask(lab)[rm]
            c_, m_ = rc[fm], rm[fm]
            per = {"z": [], "raw_bp": [], "z_excess": []}
            sums = []
            for h in range(1, HMAX + 1):
                mh = m_ + h
                okh = mh < nme
                c2, m2, mh2 = c_[okh], m_[okh], mh[okh]
                r = M[mh2, c2].astype(float)
                z = np.clip(r / sdm[m2, c2], -ZCAP, ZCAP)
                per["z"].append({"h": h, **cluster_mean_t(z, mh2)})
                per["raw_bp"].append({"h": h, **cluster_mean_t(r * 1e4, mh2)})
                per["z_excess"].append({"h": h, **cluster_mean_t(z - zbar[m2, h - 1], mh2)})
                if lab == "eval_2008_2026" and W == PRIMARY_W:
                    S, S2, n = month_sums(z, mh2, nm_total)
                    sums.append((S, n))
            bt = boot_curve(sums, nm_total) if (lab == "eval_2008_2026" and W == PRIMARY_W) else None
            topd[str(W)][lab] = {"n_obs": int(len(c_)), "z": curve_summary(per["z"], bt),
                                 "raw_bp": curve_summary(per["raw_bp"]), "z_excess": curve_summary(per["z_excess"])}
        d0 = topd[str(W)]["eval_2008_2026"]
        log(f"top decile W={W}: z h1 {d0['z']['by_month'][0]['mean']:.3f} (t {d0['z']['by_month'][0]['t']:.2f}), "
            f"excess h1 {d0['z_excess']['by_month'][0]['mean']:.3f} (t {d0['z_excess']['by_month'][0]['t']:.2f})")
    res["top_decile"] = topd

    # ------------------------------------------------------------------ book-age curve of the primary selection rule
    book = {}
    for W in L.WINDOWS:
        el, sr, tt = L.eligible_sr(TS[W], W)
        sd = TS[W]["std"].astype(float)
        R_hm = np.full((nme, HMAX), np.nan)
        for m in range(nme):
            e = np.where(el[m])[0]
            if len(e) < 10:
                continue
            kk = 10
            sel = e[np.argpartition(-sr[m, e], kk - 1)[:kk]]
            w = 1.0 / sd[m, sel]
            w = w / w.sum()
            for _ in range(50):                               # cap 25%
                over = w > 0.25 + 1e-12
                if not over.any():
                    break
                ex = (w[over] - 0.25).sum()
                w[over] = 0.25
                free = ~over
                w[free] += ex * w[free] / w[free].sum()
            for h in range(1, HMAX + 1):
                if m + h < nme:
                    R_hm[m, h - 1] = np.nansum(w * M[m + h, sel])
        book[str(W)] = {}
        for lab in FORM:
            fm = form_mask(lab)
            per = []
            for h in range(HMAX):
                x = R_hm[fm, h]
                x = x[np.isfinite(x)]
                per.append({"h": h + 1, "mean_bp": float(np.mean(x) * 1e4) if len(x) else None,
                            "t_nw": L.nw_t(x), "n": int(len(x)),
                            "sharpe_ann": float(np.mean(x) / np.std(x, ddof=1) * np.sqrt(12)) if len(x) > 12 else None})
            tv = [d["t_nw"] for d in per]
            book[str(W)][lab] = {"by_month": per, "persistence_time_months": first_not_sig(tv),
                                 "first_nonpositive_month": first_nonpos([d["mean_bp"] for d in per])}
        b0 = book[str(W)]["eval_2008_2026"]["by_month"]
        log(f"book-age W={W}: h1 {b0[0]['mean_bp']:.1f} bp (t {b0[0]['t_nw']}), h3 {b0[2]['mean_bp']:.1f}, "
            f"h6 {b0[5]['mean_bp']:.1f}, h12 {b0[11]['mean_bp']:.1f}")
    res["book_age_top10"] = book

    # ------------------------------------------------------------------ (5) recent record vs older record
    # Fama-MacBeth: next-month z on the cross-sectional ranks of (a) the recent W-day net Sharpe and (b) the net Sharpe
    # of the OLDER part of the 5-year window (days m-1260 .. m-W-1, no overlap).  If alpha were local, the recent
    # coefficient would be positive once the older record is known; if candidates differ by persistent premia and
    # costs, only the older (longer) record matters.
    LONG = 1260
    stL = {k: TS[LONG][k].astype(np.float64) for k in ("mean", "std", "nvalid")}
    elL = L.eligible_sr(TS[LONG], LONG)[0]
    sdz = stL["std"] * np.sqrt(21)                          # common scale for all candidates: 5-year vol

    def rnorm(v):
        r = st.rankdata(v)
        return (r - r.mean()) / r.std()

    rvo = {}
    for Wl in (21, 63, 126, 252):
        stl = {k: TS[Wl][k].astype(np.float64) for k in ("mean", "std", "nvalid")}
        el_l, sr_l, _ = L.eligible_sr(TS[Wl], Wl)
        s1L, s1l = stL["mean"] * stL["nvalid"], stl["mean"] * stl["nvalid"]
        s2L = stL["std"] ** 2 * (stL["nvalid"] - 1) + stL["nvalid"] * stL["mean"] ** 2
        s2l = stl["std"] ** 2 * (stl["nvalid"] - 1) + stl["nvalid"] * stl["mean"] ** 2
        no = stL["nvalid"] - stl["nvalid"]
        with np.errstate(invalid="ignore", divide="ignore"):
            mo = (s1L - s1l) / no
            vo = (s2L - s2l - no * mo ** 2) / (no - 1)
            sr_o = mo / np.sqrt(vo) * np.sqrt(252)
        okc = el_l & elL & (vo > 0) & np.isfinite(sr_o)
        rvo[str(Wl)] = {"older_window_days": LONG - Wl}
        for h in (1, 3, 6, 12):
            B = np.full((nme, 4), np.nan)                     # recent|older, older|recent, recent alone, older alone
            rho = np.full(nme, np.nan)
            ncs = np.zeros(nme)
            for m in range(nme):
                if m + h >= nme:
                    break
                e = np.where(okc[m])[0]
                if len(e) < 50:
                    continue
                y = np.clip(M[m + h, e] / sdz[m, e], -ZCAP, ZCAP)
                f = np.isfinite(y)
                if f.sum() < 50:
                    continue
                y = y[f]
                x1, x2 = rnorm(sr_l[m, e][f]), rnorm(sr_o[m, e][f])
                X = np.column_stack([np.ones(len(y)), x1, x2])
                bb = np.linalg.lstsq(X, y, rcond=None)[0]
                B[m, 0], B[m, 1] = bb[1], bb[2]
                B[m, 2] = np.cov(x1, y)[0, 1] / np.var(x1, ddof=1)
                B[m, 3] = np.cov(x2, y)[0, 1] / np.var(x2, ddof=1)
                rho[m] = np.corrcoef(x1, x2)[0, 1]
                ncs[m] = len(y)
            out_h = {}
            for lab in ("eval_2008_2026", "2008_2016", "2017_2026", "design_pre2008"):
                fm = form_mask(lab)
                okm = fm & np.isfinite(B[:, 0])
                if okm.sum() < 24:
                    continue
                out_h[lab] = {
                    "recent_given_older": {"mean": float(B[okm, 0].mean()), "t_nw": L.nw_t(B[okm, 0])},
                    "older_given_recent": {"mean": float(B[okm, 1].mean()), "t_nw": L.nw_t(B[okm, 1])},
                    "recent_alone": {"mean": float(B[okm, 2].mean()), "t_nw": L.nw_t(B[okm, 2])},
                    "older_alone": {"mean": float(B[okm, 3].mean()), "t_nw": L.nw_t(B[okm, 3])},
                    "mean_rank_corr_recent_older": float(np.nanmean(rho[okm])),
                    "n_months": int(okm.sum()), "mean_n_candidates": float(ncs[okm].mean())}
            rvo[str(Wl)][f"h{h}"] = out_h
        r0 = rvo[str(Wl)]["h1"]["eval_2008_2026"]
        log(f"recent vs older W={Wl}: recent|older {r0['recent_given_older']['mean']:.3f} "
            f"(t {r0['recent_given_older']['t_nw']:.2f}), older|recent {r0['older_given_recent']['mean']:.3f} "
            f"(t {r0['older_given_recent']['t_nw']:.2f})")
    res["recent_vs_older_record"] = {
        "what": "Fama-MacBeth slopes of next-month (h) standardised net return (monthly net / (5-year daily vol x "
                "sqrt 21), winsorised +-6) on cross-sectional rank scores (mean 0, sd 1) of the recent W-day net Sharpe "
                "and of the older (1260-W)-day net Sharpe ending W days before formation; candidates with a full "
                "5-year record only; NW t over formation months",
        "by_recent_window": rvo}

    # ------------------------------------------------------------------ headline
    p = disc[str(PRIMARY_W)]["eval_2008_2026"]["z"]
    res["persistence_time_months"] = {
        "definition": "first month after discovery (trailing-126d t-stat crossing 2 after < 1) whose pooled mean "
                      "standardised net return is not significantly positive (clustered t < 1.96); 1 = not even "
                      "month 1 is significantly positive (no continuation at all); 25 = significant through month 24",
        "primary_W126_z": p["persistence_time_months"], "boot_ci95": p.get("persistence_time_boot_ci95"),
        "boot_median": p.get("persistence_time_boot_median"),
        "first_nonpositive_month": p["first_nonpositive_month"], "half_life_months": p["half_life_months"],
        "by_W": {W: disc[str(W)]["eval_2008_2026"]["z"]["persistence_time_months"] for W in L.WINDOWS},
        "by_W_boot_ci95": {W: disc[str(W)]["eval_2008_2026"]["z"].get("persistence_time_boot_ci95") for W in L.WINDOWS},
        "by_W_excess": {W: disc[str(W)]["eval_2008_2026"]["z_excess"]["persistence_time_months"] for W in L.WINDOWS},
        "by_period_W126": {lab: disc[str(PRIMARY_W)][lab]["z"]["persistence_time_months"] for lab in FORM},
        "top_decile_W126": topd[str(PRIMARY_W)]["eval_2008_2026"]["z"]["persistence_time_months"],
        "top_decile_W126_boot_ci95": topd[str(PRIMARY_W)]["eval_2008_2026"]["z"].get("persistence_time_boot_ci95"),
        "top_decile_W126_excess": topd[str(PRIMARY_W)]["eval_2008_2026"]["z_excess"]["persistence_time_months"],
        "book_age_top10_W126": book[str(PRIMARY_W)]["eval_2008_2026"]["persistence_time_months"]}
    res["n_variants"] = {"kernel": len(L.WINDOWS) * HMAX * 2, "discovery": len(L.WINDOWS) * 3,
                         "top_decile": len(L.WINDOWS) * 3, "book_age": len(L.WINDOWS),
                         "recent_vs_older": 4 * 4}
    res["runtime_s"] = time.time() - T0
    L.save_json(res, NAME)
    log("saved")


if __name__ == "__main__":
    main()
