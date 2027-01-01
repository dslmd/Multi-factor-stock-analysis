"""P3 theory of local alpha + Monte Carlo checks.

Model (per period, noise sd sigma = 1):  r_t = m + mu_t + eps_t,  mu AR(1) with phi = exp(-1/tau), Var(mu) = a.
S_loc = sqrt(a P), S_0 = m sqrt(P), q = a tau = S_loc^2 tau_years.

Parts
  A  closed forms: optimal rectangular window W*/tau, max correlation, Kalman predictor, capture efficiencies
  B  MC checks of (a) trailing-W correlation, (b) Kalman/EWMA correlation, (c) IR of trading the estimate,
     sign strategy, sqrt(N) scaling, turnover and net IR
  C  MC of (d) top-k of N selection by trailing mean with a cross-sectional spread of static alphas (winner's curse)
  D  MC of (e) discover-then-use rule (enter at trailing t > 2, exit below 0 or 1), gross and net of switching cost
  E  phase diagram over (S_loc, tau): IR of Kalman / best rectangular / 6-month window / threshold rule, gross & net
  F  (f) detection-time vs lifetime condition: c = S_loc^2 tau_yr on the IR = 0.5 and IR = 1 contours
Writes results/P3_theory_mc.json.   No data are used.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
import time

import numba
import numpy as np
from scipy import optimize, signal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import P3_lib as L  # noqa: E402

T0 = time.time()
RNG = np.random.default_rng(20270101)
OUT: dict = {"model": "r_t = m + mu_t + eps_t; mu AR(1) phi=exp(-1/tau), Var(mu)=s^2; eps iid sd sigma; "
                      "a=(s/sigma)^2; S_loc=sqrt(a P); S_0=(m/sigma) sqrt(P); q=a*tau=S_loc^2*tau_years"}
N_VARIANTS = 0


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def sim_ou_panel(n, T, a, phi, rng, m=None):
    """n independent series of length T: r = m + mu + eps (sigma=1), mu stationary AR(1)."""
    mu0 = rng.standard_normal(n) * np.sqrt(a)
    innov = rng.standard_normal((n, T)) * np.sqrt(a * (1 - phi ** 2))
    mu = signal.lfilter([1.0], [1.0, -phi], innov, axis=1, zi=(phi * mu0)[:, None])[0]
    r = mu + rng.standard_normal((n, T))
    if m is not None:
        r += np.asarray(m)[:, None]
    return r, mu


def trailing_mean(r, W):
    """xbar[:, t] = mean(r[:, t-W+1..t]); NaN for t < W-1."""
    cs = np.concatenate([np.zeros((r.shape[0], 1)), np.cumsum(r, axis=1)], axis=1)
    out = np.full(r.shape, np.nan)
    out[:, W - 1:] = (cs[:, W:] - cs[:, :-W]) / W
    return out


def pooled_corr(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    x = x - x.mean()
    y = y - y.mean()
    return float((x @ y) / np.sqrt((x @ x) * (y @ y)))


# =========================================================================================== A closed forms
log("A: closed forms")
A = {"x_star_low_snr": L.X_STAR_LOW_SNR, "rho_max_coef_low_snr": L.F_MAX_LOW_SNR,
     "kalman_coef_low_snr": float(np.sqrt(0.5)),
     "ratio_rect_to_kalman_low_snr": L.F_MAX_LOW_SNR / np.sqrt(0.5)}
qgrid = [0.01, 0.03, 0.1, 0.3, 0.5, 1, 2, 4, 10, 30, 100]
A["continuum_vs_q"] = [{"q": q, "W_star_over_tau": L.x_star(q), "e_rect": L.e_rect(q), "e_kalman": float(L.e_kalman(q)),
                        "kalman_memory_over_tau": float(1 / np.sqrt(1 + 2 * q)),
                        "kalman_halflife_over_tau": float(np.log(2) / np.sqrt(1 + 2 * q))} for q in qgrid]
disc = []
for P in (12, 252):
    for S in (0.25, 0.5, 1.0, 2.0):
        a = S * S / P
        taus = [1, 2, 3, 6, 12, 24, 60, 120] if P == 12 else [2, 5, 10, 21, 63, 126, 252, 504]
        for tau in taus:
            phi = float(L.phi_of_tau(tau))
            Ws, rmax = L.rect_opt(a, phi, Wmax=4000)
            kf = L.kalman(a, phi)
            disc.append({"P": P, "S_loc": S, "tau": tau, "q": a * tau, "W_star": Ws, "W_star_over_tau": Ws / tau,
                         "W_star_continuum_over_tau": L.x_star(a * tau), "rho_rect_max": rmax,
                         "rho_rect_over_a_sqrt_tau": rmax / (a * np.sqrt(tau)), "rho_kalman": float(kf["rho"]),
                         "rect_over_kalman": rmax / float(kf["rho"]),
                         "IR_kalman": float(L.ir_linear(kf["rho"], P)), "IR_rect": float(L.ir_linear(rmax, P)),
                         "IR_kalman_continuum": float(S * L.e_kalman(a * tau)),
                         "kalman_memory_periods": float(kf["tau_filter"]),
                         "kalman_halflife_periods": float(kf["tau_filter"] * np.log(2))})
A["discrete_exact"] = disc
OUT["A_closed_forms"] = A
log(f"  x*={L.X_STAR_LOW_SNR:.4f}  fmax={L.F_MAX_LOW_SNR:.4f}  sqrt(1/2)={np.sqrt(.5):.4f}")

# =========================================================================================== B MC (a)(b)(c)
log("B: Monte Carlo checks of (a)-(c)")
P = 12
combos = [(0.5, 12), (1.0, 6), (1.0, 24), (2.0, 12), (0.7, 60), (1.0, 2)]
B = []
n_chunk, n_chunks, T = 500, 6, 3000


class Acc:
    """running sums for a pooled correlation / mean / sd."""
    def __init__(self):
        self.s = np.zeros(6)

    def add(self, x, y=None):
        x = np.asarray(x, float).ravel()
        if y is None:
            y = x
        y = np.asarray(y, float).ravel()
        m = np.isfinite(x) & np.isfinite(y)
        x, y = x[m], y[m]
        self.s += [x.sum(), y.sum(), x @ x, y @ y, x @ y, len(x)]

    def corr(self):
        sx, sy, sxx, syy, sxy, n = self.s
        cxy = sxy / n - sx * sy / n ** 2
        return float(cxy / np.sqrt((sxx / n - (sx / n) ** 2) * (syy / n - (sy / n) ** 2)))

    def mean(self):
        return float(self.s[0] / self.s[5])

    def sd(self):
        return float(np.sqrt(self.s[2] / self.s[5] - (self.s[0] / self.s[5]) ** 2))


for S, tau in combos:
    a, phi = S * S / P, float(L.phi_of_tau(tau))
    Ws_an, rmax_an = L.rect_opt(a, phi)
    Wgrid = sorted(set([1, 2, 3, 6, 12, 24, 36, 60, 120, max(1, int(round(0.5 * tau))), int(round(1.26 * tau)),
                        int(round(2 * tau)), Ws_an]))
    Wgrid = [w for w in Wgrid if w <= 240]
    Wmax = max(Wgrid)
    kf = L.kalman(a, phi)
    acc = {w: Acc() for w in Wgrid}
    accK, accE, pK, pS, dW, fw, net = Acc(), Acc(), Acc(), Acc(), Acc(), Acc(), Acc()
    port = {10: Acc(), 50: Acc()}
    ann_list = []
    kappa = 0.05
    c_sig = kappa * np.sqrt(P)
    sdw_an = np.sqrt(kf["varf"])
    for c in range(n_chunks):
        r, mu = sim_ou_panel(n_chunk, T + Wmax + 1, a, phi, RNG)
        y_next = r[:, Wmax:]
        for w in Wgrid:
            acc[w].add(trailing_mean(r, w)[:, Wmax - 1:-1], y_next)
        f = signal.lfilter([kf["g"]], [1.0, -kf["lam"]], r, axis=1)
        fK = f[:, Wmax - 1:-1]
        accK.add(fK, y_next)
        fw.add(fK)
        accE.add(signal.lfilter([1.0], [1.0, -phi], r, axis=1)[:, Wmax - 1:-1], y_next)
        pnl = fK * y_next
        pK.add(pnl)
        pS.add(np.sign(fK) * y_next)
        dw = np.abs(np.diff(fK, axis=1))
        dW.add(dw)
        net.add(pnl[:, 1:] / sdw_an - c_sig * dw / sdw_an)
        Ty = (pnl.shape[1] // P) * P
        ann_list.append(pnl[:, :Ty].reshape(pnl.shape[0], -1, P).sum(axis=2))
        for nn in port:
            k = n_chunk // nn
            port[nn].add(pnl[: k * nn].reshape(k, nn, -1).sum(axis=1))
        del r, mu, f, fK, pnl, dw
    row = {"S_loc": S, "tau": tau, "a": a, "q": a * tau, "P": P, "n_series": n_chunk * n_chunks, "T": T}
    row["rect_corr_curve"] = [{"W": w, "mc": acc[w].corr(), "analytic": float(L.rect_rho(w, a, phi))} for w in Wgrid]
    row["W_star_analytic"] = Ws_an
    row["W_star_mc_on_grid"] = int(max(row["rect_corr_curve"], key=lambda d: d["mc"])["W"])
    row["rho_rect_max_analytic"] = rmax_an
    row["corr_se_approx"] = float(1 / np.sqrt(n_chunk * n_chunks * T))
    row["kalman"] = {"mc": accK.corr(), "analytic": float(kf["rho"]), "lam": float(kf["lam"]),
                     "memory_periods": float(kf["tau_filter"])}
    row["matched_ewma_decay_phi"] = {"mc": accE.corr(), "analytic": float(L.ewma_stats(phi, a, phi)["rho"])}
    sr_pp = pK.mean() / pK.sd()
    ann = np.concatenate(ann_list)
    pm = L.pnl_moments(L.kalman_h(a, phi), a, phi, P)
    row["IR_linear_kalman"] = {"mc_per_period_SR_x_sqrtP": float(sr_pp * np.sqrt(P)),
                               "mc_annual_aggregated": float(ann.mean() / ann.std()),
                               "analytic": float(L.ir_linear(kf["rho"], P)),
                               "analytic_annual_isserlis": pm["IR_ann"], "analytic_long_run_isserlis": pm["IR_lr"],
                               "lrv_ratio": pm["lrv_ratio"]}
    row["IR_sign_kalman"] = {"mc": float(pS.mean() / pS.sd() * np.sqrt(P)),
                             "analytic_sqrt(2/pi)_rho": float(np.sqrt(2 / np.pi) * kf["rho"] * np.sqrt(P))}
    for nn in port:
        row[f"IR_portfolio_N{nn}"] = {"mc": float(port[nn].mean() / port[nn].sd() * np.sqrt(P)),
                                      "sqrtN_x_single": float(np.sqrt(nn) * sr_pp * np.sqrt(P))}
    row["turnover_kalman"] = {"mc_E|dw|/sd(w)": float(dW.mean() / fw.sd()),
                              "analytic": float(np.sqrt(2 / np.pi) * np.sqrt(kf["dvar"] / kf["varf"]))}
    row["IR_net_kappa0.05"] = {"mc": float(net.mean() / net.sd() * np.sqrt(P)),
                               "analytic": float(L.ir_linear_net(kf["rho"], kf["dvar"] / kf["varf"], c_sig, P))}
    B.append(row)
    N_VARIANTS += len(Wgrid) + 4
    log(f"  S={S} tau={tau}: W*an={Ws_an} W*mc={row['W_star_mc_on_grid']} rho_max an={rmax_an:.4f} "
        f"K an={kf['rho']:.4f} mc={row['kalman']['mc']:.4f}  IR an={row['IR_linear_kalman']['analytic']:.3f} "
        f"mc={row['IR_linear_kalman']['mc_per_period_SR_x_sqrtP']:.3f} ann={row['IR_linear_kalman']['mc_annual_aggregated']:.3f}"
        f"  N10 {row['IR_portfolio_N10']['mc']:.3f} vs {row['IR_portfolio_N10']['sqrtN_x_single']:.3f}"
        f"  net {row['IR_net_kappa0.05']['mc']:.3f} vs {row['IR_net_kappa0.05']['analytic']:.3f}")
OUT["B_mc_abc"] = B

# =========================================================================================== C top-k selection
log("C: top-k of N selection, winner's curse")
C = []
N, Tsel, R = 200, 1200, 4
for S0m, S0s in [(0.4, 0.0), (0.4, 0.3)]:
    for S, tau in [(0.5, 6), (1.0, 12), (0.8, 3), (0.0, 12)]:
        a, phi = S * S / P, float(L.phi_of_tau(tau))
        Wg = [1, 3, 6, 12, 24, 60, 120]
        res = {(w, k): {"fwd": [], "trail": [], "allfwd": [], "pnl": []} for w in Wg for k in (5, 20)}
        for rep in range(R):
            m = (S0m + S0s * RNG.standard_normal(N)) / np.sqrt(P)
            if a > 0:
                r, _ = sim_ou_panel(N, Tsel + 121, a, phi, RNG, m=m)
            else:
                r = RNG.standard_normal((N, Tsel + 121)) + m[:, None]
            Rt = r.T  # (T, N)
            for w in Wg:
                xb = trailing_mean(r, w).T   # (T, N) known at t
                xs, fw = xb[120:-1], Rt[121:]
                order = np.argsort(-xs, axis=1)
                for k in (5, 20):
                    sel = order[:, :k]
                    f = np.take_along_axis(fw, sel, axis=1).mean(axis=1)
                    tr = np.take_along_axis(xs, sel, axis=1).mean(axis=1)
                    res[(w, k)]["fwd"].append(f)
                    res[(w, k)]["trail"].append(tr - xs.mean(axis=1))
                    res[(w, k)]["allfwd"].append(fw.mean(axis=1))
        for w in Wg:
            C_, V_ = (float(L.rect_C(w, a, phi)), float(L.rect_V(w, a, phi))) if a > 0 else (0.0, 1.0 / w)
            sd0 = S0s / np.sqrt(P)
            beta = (sd0 ** 2 + C_) / (sd0 ** 2 + V_)
            sdx = np.sqrt(sd0 ** 2 + V_)
            for k in (5, 20):
                f = np.concatenate(res[(w, k)]["fwd"])
                tr = np.concatenate(res[(w, k)]["trail"])
                al = np.concatenate(res[(w, k)]["allfwd"])
                zk = L.topk_mean_z(N, k)
                pred_excess = beta * sdx * zk
                d = f - al
                dann = np.concatenate([(x - y)[: (len(x) // P) * P].reshape(-1, P).sum(axis=1) for x, y in
                                       zip(res[(w, k)]["fwd"], res[(w, k)]["allfwd"])])
                C.append({"S0_mean": S0m, "S0_sd": S0s, "S_loc": S, "tau": tau, "W": w, "k": k, "N": N,
                          "fwd_minus_cs_mean_ann_sigma": float(d.mean() * np.sqrt(P)),
                          "fwd_minus_cs_mean_t": L.nw_mean_t(d),
                          "pred_fwd_minus_cs_mean_ann_sigma": float(pred_excess * np.sqrt(P)),
                          "trailing_minus_cs_mean_ann_sigma": float(tr.mean() * np.sqrt(P)),
                          "pred_trailing_minus_cs_mean_ann_sigma": float(sdx * zk * np.sqrt(P)),
                          "shrink_beta_analytic": float(beta),
                          "shrink_mc": float(d.mean() / tr.mean()),
                          "winners_curse_fraction_lost": float(1 - d.mean() / tr.mean()),
                          "IR_topk_minus_all_pp": float(d.mean() / d.std() * np.sqrt(P)),
                          "IR_topk_minus_all_annual": float(dann.mean() / dann.std()),
                          "IR_topk_long_only_pp": float(f.mean() / f.std() * np.sqrt(P))})
                N_VARIANTS += 1
        log(f"  S0 sd={S0s} S={S} tau={tau}: done")
OUT["C_topk_selection"] = C


# =========================================================================================== D threshold rule
@numba.njit(cache=False)
def threshold_rule(r, ts, z_in, z_out, symmetric, start, P):
    """State machine per series.  ts[:, t] known at end of t; the position set at end of t earns r[:, t+1].
    Returns per-series stats [sum pnl, sum pnl^2, n, sum|dpos|, periods on, entries] and per-year sums of
    pnl and |dpos| (so net P&L for any cost can be formed afterwards)."""
    n, T = r.shape
    ny = (T - 1 - start) // P
    out = np.zeros((n, 6))
    yp = np.zeros((n, ny))
    yd = np.zeros((n, ny))
    for i in range(n):
        pos = 0.0
        for t in range(start, T - 1):
            x = ts[i, t]
            newpos = pos
            if pos == 0.0:
                if x > z_in:
                    newpos = 1.0
                elif symmetric and x < -z_in:
                    newpos = -1.0
            elif pos > 0.0:
                if x < z_out:
                    newpos = 0.0
                    if symmetric and x < -z_in:
                        newpos = -1.0
            else:
                if x > -z_out:
                    newpos = 0.0
                    if x > z_in:
                        newpos = 1.0
            dpos = abs(newpos - pos)
            if newpos != 0.0 and pos == 0.0:
                out[i, 5] += 1.0
            pos = newpos
            p = pos * r[i, t + 1]
            out[i, 0] += p
            out[i, 1] += p * p
            out[i, 2] += 1.0
            out[i, 3] += dpos
            if pos != 0.0:
                out[i, 4] += 1.0
            y = (t - start) // P
            if y < ny:
                yp[i, y] += p
                yd[i, y] += dpos
    return out, yp, yd


def summarize_rule(o, yp, yd, P, kappas):
    s1, s2, n_, dp, on, ent = o.sum(axis=0)
    mean = s1 / n_
    sd = np.sqrt(s2 / n_ - mean ** 2)
    res = {"gross_ret_per_yr_sigma_ann": float(mean * np.sqrt(P)),
           "IR_gross_pp": float(mean / sd * np.sqrt(P)) if sd > 0 else 0.0,
           "IR_gross": float(yp.mean() / yp.std()) if yp.std() > 0 else 0.0,
           "frac_on": float(on / n_), "switches_per_yr": float(dp / n_ * P), "entries_per_yr": float(ent / n_ * P),
           "mean_holding_months": float(on / ent) if ent > 0 else None}
    for kap in kappas:
        c = kap * np.sqrt(P)          # cost per unit |dpos| in per-period noise-sd units
        net = yp - c * yd
        res[f"net_ret_per_yr_sigma_ann_k{kap}"] = float(net.mean() / np.sqrt(P))
        res[f"IR_net_k{kap}"] = float(net.mean() / net.std()) if net.std() > 0 else 0.0
    return res


log("D: discover-then-use threshold rule")
S_grid_D = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
tau_grid_D = [1, 2, 3, 6, 12, 24, 36, 60, 120]
KAPPAS = [0.01, 0.02, 0.05, 0.1]
nD, TD = 3000, 720
D = []
for S in S_grid_D:
    for tau in tau_grid_D:
        a, phi = S * S / P, float(L.phi_of_tau(tau))
        Wopt = int(min(120, max(2, round(L.x_star(a * tau) * tau))))
        Wset = sorted(set([6, 12, 36, Wopt]))
        r, _ = sim_ou_panel(nD, TD + 121, a, phi, RNG)
        sd_r = np.sqrt(1 + a)
        for w in Wset:
            ts = np.nan_to_num(trailing_mean(r, w) * np.sqrt(w) / sd_r, nan=0.0)
            specs = [(2.0, zo, sy) for zo in (0.0, 1.0) for sy in (False, True)]
            if w == Wopt:
                specs += [(1.0, 0.0, True), (3.0, 0.0, True)]
            for z_in, z_out, sym in specs:
                o, yp, yd = threshold_rule(r, ts, z_in, z_out, sym, 120, P)
                row = {"S_loc": S, "tau_m": tau, "q": a * tau, "W": w, "W_is_opt": w == Wopt, "z_in": z_in,
                       "z_out": z_out, "symmetric": sym}
                row.update(summarize_rule(o, yp, yd, P, KAPPAS))
                D.append(row)
                N_VARIANTS += 1
    log(f"  S={S} done")
# static-alpha variant: the one-sided rule also harvests static alpha S_0
D_static = []
for S0 in (0.2, 0.4):
    for S, tau in [(0.5, 6), (0.5, 24), (1.0, 6), (1.0, 24)]:
        a, phi = S * S / P, float(L.phi_of_tau(tau))
        r, _ = sim_ou_panel(nD, TD + 121, a, phi, RNG, m=np.full(nD, S0 / np.sqrt(P)))
        for w in (6, 12, 36):
            ts = np.nan_to_num(trailing_mean(r, w) * np.sqrt(w) / np.sqrt(1 + a), nan=0.0)
            o, yp, yd = threshold_rule(r, ts, 2.0, 0.0, False, 120, P)
            row = {"S0": S0, "S_loc": S, "tau_m": tau, "W": w, "z_out": 0.0}
            row.update(summarize_rule(o, yp, yd, P, KAPPAS))
            # benchmark: always on (static + local), annual IR
            ann_on = r[:, 121:121 + (TD // P) * P].reshape(nD, -1, P).sum(axis=2)
            row["always_on_IR_annual"] = float(ann_on.mean() / ann_on.std())
            D_static.append(row)
            N_VARIANTS += 1
OUT["D_threshold_rule"] = D
OUT["D_threshold_rule_static_alpha"] = D_static

# =========================================================================================== E phase diagram
log("E: phase diagram (Isserlis P&L moments, discrete monthly)")
S_ph = np.round(np.exp(np.linspace(np.log(0.1), np.log(4.0), 30)), 4)
tau_ph = np.round(np.exp(np.linspace(np.log(0.5), np.log(240), 30)), 3)
mem_grid = np.exp(np.linspace(np.log(0.3), np.log(240), 30))          # EWMA e-folding memory (months)
W_grid = np.unique(np.concatenate([np.round(np.exp(np.linspace(0, np.log(360), 28))), [6, 12]]).astype(int))
KAP_E = (0.02, 0.05)
names = ["IR_kalman", "IR_kalman_pp", "IR_kalman_lr", "IR_rect_opt", "IR_rect_opt_pp", "W_opt_rect", "IR_rect6",
         "IR_rect12", "kalman_memory", "W_opt_rect_by_IRann", "IR_rect_best_IRann", "mem_opt_ewma_by_IRann",
         "IR_ewma_best_IRann", "lrv_ratio_kalman"]
for kap in KAP_E:
    names += [f"IR_net_k{kap}_kalman", f"IR_net_k{kap}_rect6", f"IR_net_k{kap}_rect_opt", f"IR_net_k{kap}_ewma_opt",
              f"W_opt_net_k{kap}", f"ewma_memory_opt_net_k{kap}"]
grids = {k: np.zeros((len(S_ph), len(tau_ph))) for k in names}
sq2pi = np.sqrt(2 / np.pi)
for i, S in enumerate(S_ph):
    a = S * S / P
    for j, tau in enumerate(tau_ph):
        phi = float(L.phi_of_tau(tau))
        kf = L.kalman(a, phi)
        pm = L.pnl_moments(L.kalman_h(a, phi, tol=1e-7), a, phi, P)
        grids["IR_kalman"][i, j] = pm["IR_ann"]
        grids["IR_kalman_pp"][i, j] = pm["IR_pp"]
        grids["IR_kalman_lr"][i, j] = pm["IR_lr"]
        grids["lrv_ratio_kalman"][i, j] = pm["lrv_ratio"]
        grids["kalman_memory"][i, j] = kf["tau_filter"]
        sd_ann = np.sqrt(pm["var_ann"])
        for kap in KAP_E:
            c = kap * np.sqrt(P)
            grids[f"IR_net_k{kap}_kalman"][i, j] = (pm["mean"] - c * sq2pi * pm["sd_dw"]) * P / sd_ann
        # rectangular windows
        rr = L.rect_rho(W_grid, a, phi)
        jo = int(np.argmax(rr))
        grids["W_opt_rect"][i, j] = W_grid[jo]
        rect_pm = {int(w): L.pnl_moments(np.ones(int(w)) / w, a, phi, P) for w in W_grid}
        pmo = rect_pm[int(W_grid[jo])]
        grids["IR_rect_opt"][i, j] = pmo["IR_ann"]
        grids["IR_rect_opt_pp"][i, j] = pmo["IR_pp"]
        grids["IR_rect6"][i, j] = rect_pm[6]["IR_ann"]
        grids["IR_rect12"][i, j] = rect_pm[12]["IR_ann"]
        irs = np.array([rect_pm[int(w)]["IR_ann"] for w in W_grid])
        grids["W_opt_rect_by_IRann"][i, j] = W_grid[int(np.argmax(irs))]
        grids["IR_rect_best_IRann"][i, j] = irs.max()
        for kap in KAP_E:
            c = kap * np.sqrt(P)
            netv = np.array([(rect_pm[int(w)]["mean"] - c * sq2pi * rect_pm[int(w)]["sd_dw"]) * P
                             / np.sqrt(rect_pm[int(w)]["var_ann"]) for w in W_grid])
            jn = int(np.argmax(netv))
            grids[f"IR_net_k{kap}_rect_opt"][i, j] = max(netv[jn], 0.0)
            grids[f"W_opt_net_k{kap}"][i, j] = W_grid[jn]
            p6 = rect_pm[6]
            grids[f"IR_net_k{kap}_rect6"][i, j] = (p6["mean"] - c * sq2pi * p6["sd_dw"]) * P / np.sqrt(p6["var_ann"])
        # EWMA memories
        ew_pm = [L.pnl_moments(L.ewma_h(np.exp(-1 / mm), tol=1e-7), a, phi, P) for mm in mem_grid]
        irs = np.array([p["IR_ann"] for p in ew_pm])
        grids["mem_opt_ewma_by_IRann"][i, j] = mem_grid[int(np.argmax(irs))]
        grids["IR_ewma_best_IRann"][i, j] = irs.max()
        for kap in KAP_E:
            c = kap * np.sqrt(P)
            netv = np.array([(p["mean"] - c * sq2pi * p["sd_dw"]) * P / np.sqrt(p["var_ann"]) for p in ew_pm])
            je = int(np.argmax(netv))
            grids[f"IR_net_k{kap}_ewma_opt"][i, j] = max(netv[je], 0.0)
            grids[f"ewma_memory_opt_net_k{kap}"][i, j] = mem_grid[je]
    if i % 5 == 0:
        log(f"  S={S:.3f} row done")
N_VARIANTS += len(mem_grid) + len(W_grid) + 1


def contour_tau(grid, level):
    """For each S on the grid, the smallest tau (months) at which grid >= level (log-interp); None if never."""
    out = []
    for i, S in enumerate(S_ph):
        g = grid[i]
        idx = np.where(g >= level)[0]
        if len(idx) == 0:
            out.append(None)
            continue
        j = idx[0]
        if j == 0:
            out.append(float(tau_ph[0]))
            continue
        x0, x1 = np.log(tau_ph[j - 1]), np.log(tau_ph[j])
        y0, y1 = g[j - 1], g[j]
        t = (level - y0) / (y1 - y0) if y1 != y0 else 0
        out.append(float(np.exp(x0 + t * (x1 - x0))))
    return out


E = {"S_loc_grid": S_ph, "tau_months_grid": tau_ph, "P": P,
     "IR_definition": "IR = annual-horizon Sharpe of the P&L (sum of 12 monthly P&Ls; includes P&L autocorrelation, "
                      "Isserlis-exact for Gaussian returns). *_pp = monthly SR x sqrt(12); *_lr = long-run (all lags).",
     "cost_definition": "kappa = one-way cost per unit change of position, in units of the candidate's annual volatility",
     "grids": {k: np.round(v, 4) for k, v in grids.items()},
     "max_over_tau": {k: [float(np.max(grids[k][i])) for i in range(len(S_ph))] for k in
                      ["IR_kalman", "IR_kalman_pp", "IR_kalman_lr", "IR_rect_opt", "IR_rect6",
                       "IR_net_k0.02_ewma_opt", "IR_net_k0.05_ewma_opt"]},
     "argmax_tau": {k: [float(tau_ph[int(np.argmax(grids[k][i]))]) for i in range(len(S_ph))] for k in
                    ["IR_kalman", "IR_kalman_lr", "IR_net_k0.05_ewma_opt"]},
     "contours_min_tau_months": {}}
for key in ["IR_kalman", "IR_kalman_pp", "IR_kalman_lr", "IR_rect_opt", "IR_rect6", "IR_net_k0.02_kalman",
            "IR_net_k0.02_ewma_opt", "IR_net_k0.05_ewma_opt", "IR_net_k0.02_rect_opt", "IR_net_k0.05_rect_opt",
            "IR_net_k0.02_rect6", "IR_net_k0.05_rect6"]:
    for lev in (0.25, 0.5, 1.0):
        E["contours_min_tau_months"][f"{key}@{lev}"] = contour_tau(grids[key], lev)
OUT["E_phase_diagram"] = E

# =========================================================================================== F condition c
log("F: detection vs lifetime condition")


def q_for_IR_kalman(IR, S):
    """Continuum, per-period IR: IR = S e_K(q)  ->  q;  None if IR >= S."""
    if IR >= S:
        return None
    return float(optimize.brentq(lambda q: S * L.e_kalman(q) - IR, 1e-9, 1e9))


def q_for_IR_rect(IR, S):
    if IR >= S:
        return None
    return float(optimize.brentq(lambda q: S * L.e_rect(q) - IR, 1e-7, 1e7))


F = {"heuristic": "detect Sharpe S at t=z needs T=(z/S)^2 years; exploitable if T<tau <=> S^2 tau_yr > z^2 (=4 for z=2)",
     "efficiency_at_q": {str(q): {"e_kalman": float(L.e_kalman(q)), "e_rect": L.e_rect(q)} for q in (0.25, 1, 4, 9, 16)},
     "q_for_efficiency_kalman": {str(e): float(optimize.brentq(lambda q: L.e_kalman(q) - e, 1e-9, 1e9))
                                 for e in (0.25, 0.5, 0.7071, 0.8, 0.9)},
     "c_table_continuum_per_period": [], "c_table_discrete_annual": []}
for IR in (0.5, 1.0):
    for S in (0.6, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0):
        qk = q_for_IR_kalman(IR, S)
        qr = q_for_IR_rect(IR, S)
        F["c_table_continuum_per_period"].append(
            {"IR_target": IR, "S_loc": S, "c_kalman": qk, "tau_months_kalman": None if qk is None else qk / S ** 2 * 12,
             "c_rect": qr, "tau_months_rect": None if qr is None else qr / S ** 2 * 12,
             "low_q_approx_c_kalman=2IR^2/S^2": 2 * IR ** 2 / S ** 2})
# discrete monthly grid, annual-horizon IR (includes lumpiness), from the phase-diagram grid
for key in ["IR_kalman", "IR_rect_opt", "IR_rect6", "IR_net_k0.02_ewma_opt", "IR_net_k0.05_ewma_opt"]:
    for lev in (0.5, 1.0):
        taus = contour_tau(grids[key], lev)
        for S, t_ in zip(S_ph, taus):
            if S < 0.45:
                continue
            F["c_table_discrete_annual"].append({"strategy": key, "IR_target": lev, "S_loc": float(S),
                                                 "tau_months_min": t_,
                                                 "c=S2tau_yr": None if t_ is None else float(S * S * t_ / 12),
                                                 "IR_max_over_tau": float(np.max(grids[key][list(S_ph).index(S)]))})
# threshold rule contours from the D grid (W = optimal)
thr = {}
for sym in (False, True):
    for z_out in (0.0, 1.0):
        for key in ("IR_gross", "IR_net_k0.02", "IR_net_k0.05"):
            for lev in (0.5, 1.0):
                pts = []
                for S in S_grid_D:
                    rows = sorted([d for d in D if d["S_loc"] == S and d["W_is_opt"] and d["symmetric"] == sym
                                   and d["z_out"] == z_out and d["z_in"] == 2.0], key=lambda d: d["tau_m"])
                    taus = np.array([d["tau_m"] for d in rows], float)
                    irs = np.array([d[key] for d in rows], float)
                    ok = np.where(irs >= lev)[0]
                    if len(ok) == 0:
                        pts.append({"S_loc": S, "tau_months": None, "c": None, "IR_max": float(irs.max())})
                        continue
                    j = ok[0]
                    t_ = taus[0] if j == 0 else float(np.exp(np.interp(lev, [irs[j - 1], irs[j]],
                                                                       [np.log(taus[j - 1]), np.log(taus[j])])))
                    pts.append({"S_loc": S, "tau_months": t_, "c": S * S * t_ / 12, "IR_max": float(irs.max())})
                thr[f"sym={sym}|z_out={z_out}|{key}@{lev}"] = pts
F["threshold_rule_contours"] = thr
F["meta_note"] = "with N_eff independent candidates IR_meta = sqrt(N_eff) * IR_single; the single-candidate target is IR/sqrt(N_eff)"
F["c_table_meta"] = []
for IRm in (0.5, 1.0):
    for Ne in (5, 10, 30):
        IR1 = IRm / np.sqrt(Ne)
        taus = contour_tau(grids["IR_kalman"], IR1)
        tausn = contour_tau(grids["IR_net_k0.05_ewma_opt"], IR1)
        for S, t_, tn in zip(S_ph, taus, tausn):
            if S < 0.2 or S > 2.2:
                continue
            F["c_table_meta"].append({"IR_meta": IRm, "N_eff": Ne, "S_loc": float(S), "IR_single_needed": IR1,
                                      "tau_months_min_gross": t_, "c_gross": None if t_ is None else S * S * t_ / 12,
                                      "tau_months_min_net_k0.05": tn,
                                      "c_net_k0.05": None if tn is None else S * S * tn / 12})
OUT["F_condition"] = F
OUT["n_variants"] = N_VARIANTS
OUT["runtime_s"] = time.time() - T0
p = L.save_json(OUT, "P3_theory_mc")
log(f"saved {p}  n_variants={N_VARIANTS}")
