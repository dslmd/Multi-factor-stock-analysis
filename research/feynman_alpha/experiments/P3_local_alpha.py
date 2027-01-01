"""P3 summary: theory of local alpha + measured (S_0, S_loc, tau) + predictions, in one JSON with the keys
formulas, optimal_W_over_tau, condition, phase_diagram, estimates, predictions, monte_carlo_checks, notes, caveats.

Inputs: results/P3_theory_mc.json, results/P3_measure_<dataset>.json, results/P3_predict.json.
Outputs: results/P3_local_alpha.json, results/fig_P3_phase.png, results/fig_P3_tau.png, results/fig_P3_vr.png,
results/fig_P3_discovery.png.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import P3_lib as L  # noqa: E402

R = L.RESULTS
TH = json.loads((R / "P3_theory_mc.json").read_text(encoding="utf-8"))
PR = json.loads((R / "P3_predict.json").read_text(encoding="utf-8"))
MEAS = {}
for p in sorted(R.glob("P3_measure_*.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    MEAS[d["dataset"]] = d

PRIMARY = "acf_M1t"
METHOD_DESC = {
    "acf_M1t": "pooled ACF lags 1..60 (daily: 1..60 days), era mean removed per candidate, exact small-sample "
               "expectation of the demeaned ACF; model rho(k) = A phi^k (tau >= 1 period) + free lag-1 term",
    "acf_M1": "same ACF, spec model rho(k) = A phi^k only (tau >= 0.2 periods); sub-period fits flagged",
    "acf_M2": "same ACF, lag-1 term + two AR(1) components (fast, slow)",
    "vr_M1t": "variance-ratio curve VR(h), h = 2..60 months (daily 2..250 days), exact expectation, model as acf_M1t",
    "whittle_M1t": "Whittle fit of the log-binned pooled periodogram: MA(1)-shaped noise + one Lorentzian (tau >= 1)",
    "whittle_M1": "Whittle: white noise + one Lorentzian",
    "whittle_M2": "Whittle: MA(1) noise + two Lorentzians",
    "acf250_M1t": "daily ACF lags 1..250 days, model as acf_M1t",
}
DS_DESC = {k: v["meta"]["desc"] for k, v in MEAS.items() if v.get("available")}


def r3(x, n=3):
    if x is None:
        return None
    try:
        if not np.isfinite(x):
            return None
    except TypeError:
        return x
    return round(float(x), n)


def comp_summary(f, P, tau_cap=5000.0):
    """Summarise a fit: the persistent (largest-tau, A>0) component + lag-1 term."""
    comps = f["components"]
    pos = [c for c in comps if c["A"] > 1e-6]
    if pos:
        c = max(pos, key=lambda c: c["tau_periods"]) if len(pos) > 1 else pos[0]
    else:
        c = comps[0]
    out = {"S_loc": r3(c["S_loc"]), "tau_months": r3(c["tau_months"], 2), "q": r3(c["q"]), "A": r3(c["A"], 5),
           "CI": {"S_loc": [r3(x) for x in (c.get("S_loc_CI95") or [None, None])],
                  "tau_months": [r3(x, 2) for x in (c.get("tau_months_CI95") or [None, None])],
                  "q": [r3(x) for x in (c.get("q_CI95") or [None, None])]},
           "lag1_term": r3(f.get("theta1_lag1", f.get("ma1_theta")), 4),
           "at_bound": bool(c["A"] < 1e-6 or c["tau_periods"] > 0.98 * tau_cap or c["tau_periods"] < 1.0001),
           "no_local_component": bool(c["A"] < 1e-6),
           "tau_cap_months": r3(tau_cap * 12 / P, 1)}
    if len(comps) > 1:
        out["components"] = [{"S_loc": r3(x["S_loc"]), "tau_months": r3(x["tau_months"], 2), "A": r3(x["A"], 5),
                              "CI_S_loc": [r3(v) for v in (x.get("S_loc_CI95") or [None, None])],
                              "CI_tau_months": [r3(v, 2) for v in (x.get("tau_months_CI95") or [None, None])]}
                             for x in comps]
    return out


# ============================================================================================ estimates
estimates = {}
for ds, d in MEAS.items():
    if not d.get("available"):
        estimates[ds] = {"available": False}
        continue
    P = d["P"]
    estimates[ds] = {"description": DS_DESC.get(ds), "frequency": "monthly" if P == 12 else "daily"}
    for era, e in d["eras"].items():
        fits = e["fits"]
        if PRIMARY not in fits:
            continue
        tcap = float(e.get("tau_cap_periods", 5000.0))
        prim = comp_summary(fits[PRIMARY], P, tcap)
        npar = e["nonparam"]
        bands = npar["bands"]
        vr = npar["vr_bias_corrected"]
        row = {"S0_mean": r3(e["S0_raw"]["mean"]), "S0_sd": r3(e["S0_raw"]["sd"]),
               "S0_sd_noise_corrected": r3(e["S0_raw"].get("sd_true_noise_corrected")),
               "S0_frac_positive": r3(e["S0_raw"]["frac_positive"]),
               "S_loc": prim["S_loc"], "tau_months": prim["tau_months"], "q=S_loc^2*tau_yr": prim["q"],
               "CI": prim["CI"], "lag1_term": prim["lag1_term"], "at_bound": prim["at_bound"],
               "no_local_component": prim["no_local_component"], "tau_cap_months": prim["tau_cap_months"],
               "method": PRIMARY + ": " + METHOD_DESC[PRIMARY],
               "N": e["n_candidates"], "N_eff_equal_weight=N^2/sum(C^2)": r3(e["N_eff_returns_PR"], 1),
               "T_median_periods": e["T_median"],
               "model_free": {k: {"est": r3(v["est"], 4), "CI95": [r3(x, 4) for x in v["CI95"]]} for k, v in bands.items()},
               "VR_bias_corrected": {str(h): r3(v) for h, v in zip(vr["h"], vr["vr"])},
               "q_from_VR_plateau": r3(vr["q_implied_(VRmax-1)/2"]),
               "IC_trailing_mean_model_free": {"W": npar["ic_trailing_mean"]["W"],
                                               "IC": [r3(x, 4) for x in npar["ic_trailing_mean"]["ic"]],
                                               "W_opt": npar["ic_trailing_mean"]["W_opt"]},
               "by_method": {}}
        for fk, f in fits.items():
            if fk == PRIMARY:
                continue
            row["by_method"][fk] = comp_summary(f, P, tcap)
            row["by_method"][fk]["method"] = METHOD_DESC.get(fk, fk)
        if "commonality" in e:
            c = e["commonality"]
            ko = [k for k in c if k.startswith("sum_own")][0]
            kc = [k for k in c if k.startswith("sum_cross")][0]
            row["commonality"] = {"sum_own_acf": r3(c[ko], 4), "sum_cross_acf_per_pair": r3(c[kc], 4),
                                  "contemp_corr_per_pair": r3(c["contemp_cross_corr_per_pair"], 3),
                                  "lags": f"1..{len(c['lags'])}"}
        estimates[ds][era] = row

# ============================================================================================ predictions
def _pred_block(a):
    nb = a.get("net_best", {})
    return {"viable": a.get("viable"), "W_opt_months": r3(a.get("W_opt_months"), 2), "IC_at_W_opt": r3(a.get("IC_at_W_opt"), 4),
            "IR_single_ann": r3(a.get("IR_single_ann")), "IR_gross": r3(a.get("IR_meta_gross")),
            "IR_net": r3(a.get("IR_meta_net_best")), "W_net_opt_months": r3(nb.get("window_or_memory_months"), 2),
            "net_filter": nb.get("filter"), "IR_net_stress2x": r3(a.get("IR_meta_net_best_stress2x"))}


predictions = {}
for ds, byera in PR["predictions"].items():
    if not byera:
        continue
    main_era = "2008-2025" if "2008-2025" in byera else sorted(byera)[-1]
    daily = MEAS[ds]["P"] == 252
    out = {}
    for era, p in byera.items():
        a = p.get(PRIMARY, {})
        if "IC_at_W_opt" not in a:
            continue
        pers = p.get(PRIMARY + "_persistent_only", {})
        rec = {"viable": a.get("viable"),
               "W_opt_months": r3(a["W_opt_months"], 2), "IC_at_W_opt": r3(a["IC_at_W_opt"], 4),
               "IR_single_ann": r3(a["IR_single_ann"]), "IR_single_pp": r3(a["IR_single_pp"]),
               "IR_single_lr": r3(a["IR_single_lr"]),
               "IR_gross": r3(a["IR_meta_gross"]), "IR_gross_pp": r3(a["IR_meta_gross_pp"]),
               "IR_net": r3(a.get("IR_meta_net_best")),
               "W_net_opt_months": r3((a.get("net_best") or {}).get("window_or_memory_months"), 2),
               "net_filter": (a.get("net_best") or {}).get("filter"),
               "IR_net_stress2x": r3(a.get("IR_meta_net_best_stress2x")),
               "IR_net_at_gross_W_opt": r3(a["IR_meta_net"]),
               "N_eff": r3(p["N_eff_used"], 1), "kappa_cost_over_annual_vol": r3(p["kappa_primary"], 4),
               "persistent_component_only": _pred_block(pers) if pers else None,
               "W6m": {k: r3(v) for k, v in a.get("W6m", {}).items()},
               "wiener": {k: r3(v) for k, v in a.get("wiener", {}).items()},
               "net_opt_rect": {k: r3(v, 3) for k, v in a.get("net_opt_rect", {}).items()},
               "net_opt_ewma": {k: r3(v, 3) for k, v in a.get("net_opt_ewma", {}).items()},
               "CI95_boot": {k: [r3(x) for x in v] for k, v in p.get("acf_M1t_boot_CI95", {}).items()},
               "boot_frac_viable": r3(p.get("acf_M1t_boot_frac_viable")),
               "alt_methods": {fk: {"W_opt_months": r3(p[fk].get("W_opt_months"), 2),
                                    "IR_gross": r3(p[fk].get("IR_meta_gross")), "IR_net": r3(p[fk].get("IR_meta_net_best"))}
                               for fk in ("whittle_M1t", "vr_M1t", "acf_M2", "whittle_M2") if fk in p and "IC_at_W_opt" in p[fk]},
               "cost_note": p.get("cost_note")}
        if daily and a.get("W_opt_periods") == 1:
            rec["flag"] = ("gross optimum is a 1-day window: driven by the lag-1 autocorrelation (stale prices of small "
                           "stocks / non-synchronous trading), not tradable; see persistent_component_only")
        est = estimates.get(ds, {}).get(era, {})
        if est.get("at_bound"):
            rec["flag_fit"] = "primary fit at a bound (no local component, or tau at the 1-period floor / sample-length cap)"
        out[era] = rec
    if main_era in out:
        top = dict(out[main_era])
        top["era_used"] = main_era
        top["by_era"] = out
        predictions[ds] = top

# realized checks (summary)
realized = {}
for ds, byera in PR.get("realized", {}).items():
    realized[ds] = {}
    for era, r in byera.items():
        W = r["W_oos_from_previous_era"]
        li = r["linear"].get(f"W{W}_local", {})
        lt = r["linear"].get(f"W{W}_total", {})
        l6 = r["linear"].get("W6_local", {})
        l1 = r["linear"].get("W1_local", {})
        g = lambda x, k="sharpe": None if x is None else r3(x.get(k))
        realized[ds][era] = {
            "W_oos_months": W,
            "predicted_IR_gross_pp_from_previous_era": r3(r["predicted_from_previous_era"].get("IR_meta_gross_pp")),
            "predicted_IR_gross_pp_same_era": r3(r["predicted_same_era"].get("IR_meta_gross_pp")),
            "realized_local_Woos": {"gross_SR": g(li.get("gross")), "gross_t": g(li.get("gross"), "t_nw"),
                                    "gross_CI95": (li.get("gross") or {}).get("CI95"),
                                    "net_SR": g(li.get("net")), "net_stress2x_SR": g(li.get("net_stress2x"))},
            "realized_total_Woos": {"gross_SR": g(lt.get("gross")), "net_SR": g(lt.get("net"))},
            "realized_local_W6": {"gross_SR": g(l6.get("gross")), "gross_t": g(l6.get("gross"), "t_nw"),
                                  "net_SR": g(l6.get("net"))},
            "realized_local_W1": {"gross_SR": g(l1.get("gross")), "gross_t": g(l1.get("gross"), "t_nw"),
                                  "net_SR": g(l1.get("net"))},
            "realized_local_W12": {"gross_SR": g(r["linear"].get("W12_local", {}).get("gross")),
                                   "gross_t": g(r["linear"].get("W12_local", {}).get("gross"), "t_nw"),
                                   "net_SR": g(r["linear"].get("W12_local", {}).get("net"))},
            "predicted_IR_single_from_previous_era": r3(r["predicted_from_previous_era"].get("IR_single_ann")),
            "subperiods_local_Woos_gross_SR": {k: g(v) for k, v in (li.get("subperiods_gross") or {}).items()},
            "static_benchmark_gross_SR": g(r.get("static_benchmark_gross")),
            "N_eff_realized_equal_weight": r3(r.get("N_eff_realized_equal_weight"), 1),
            "realized_diversification": {"mean_single_candidate_SR": r3(r.get("mean_single_candidate_sharpe")),
                                         "equal_weight_portfolio_SR": r3(r.get("equal_weight_portfolio_sharpe_same_candidates")),
                                         "N": r.get("N_realized")},
            "rule_t>2_exit0": {k: {"gross_SR": g(v.get("gross")), "net_SR": g(v.get("net")), "frac_on": r3(v.get("frac_on")),
                                   "always_on_SR": g(v.get("always_on_benchmark_gross"))}
                               for k, v in r["rule"].items() if k.endswith("zout0.0")}}

# discovery profile (summary)
discovery = {}
for ds, prof in PR.get("discovery_profile", {}).items():
    discovery[ds] = {}
    for k, v in prof.items():
        if "episode_start" not in k:
            continue
        discovery[ds][k] = {"relative_to_all_candidates": {
                                "avg_SR_months_1_12": r3(v.get("rel_avg_1_12")),
                                "avg_SR_months_1_12_CI95": [r3(x) for x in (v.get("rel_avg_1_12_CI95") or [None, None])],
                                "avg_SR_months_13_36": r3(v.get("rel_avg_13_36")),
                                "avg_SR_months_13_36_CI95": [r3(x) for x in (v.get("rel_avg_13_36_CI95") or [None, None])],
                                "avg_SR_months_37_60": r3(v.get("rel_avg_37_60")),
                                "decay_fit": {kk: r3(vv, 2) for kk, vv in (v.get("decay_fit_rel") or {}).items()}},
                            "raw_vs_own_expanding_mean": {
                                "avg_SR_months_1_12": r3(v["avg_1_12"]), "avg_SR_months_13_36": r3(v["avg_13_36"]),
                                "avg_SR_months_37_60": r3(v["avg_37_60"]),
                                "decay_fit": {kk: r3(vv, 2) for kk, vv in (v.get("decay_fit") or {}).items()}},
                            "n_events": v["n_events_h1"]}

# ============================================================================================ theory keys
A = TH["A_closed_forms"]
optimal_W = {
    "low_SNR_limit": {"W_star_over_tau": r3(A["x_star_low_snr"], 4), "root_of": "e^x = 1 + 2x",
                      "rho_max": f"{A['rho_max_coef_low_snr']:.4f} (s/sigma)^2 sqrt(tau)",
                      "verdict": "verified: W* = 1.2564 tau, rho_max = 0.6382 (s/sigma)^2 sqrt(tau) (expected 1.26 and 0.64)"},
    "kalman_low_SNR": {"rho": "0.7071 (s/sigma)^2 sqrt(tau)", "filter": "EWMA with e-folding memory tau (half-life 0.69 tau)",
                       "rect_over_kalman": r3(A["ratio_rect_to_kalman_low_snr"], 4)},
    "vs_q": [{"q": c["q"], "W_star_over_tau": r3(c["W_star_over_tau"], 3), "e_rect": r3(c["e_rect"], 3),
              "e_kalman": r3(c["e_kalman"], 3), "kalman_memory_over_tau": r3(c["kalman_memory_over_tau"], 3)}
             for c in A["continuum_vs_q"]],
    "discrete_monthly_examples": [{k: (r3(v, 4) if isinstance(v, float) else v) for k, v in c.items()
                                   if k in ("S_loc", "tau", "q", "W_star", "W_star_over_tau", "rho_rect_max",
                                            "rho_kalman", "rect_over_kalman", "IR_kalman", "IR_rect")}
                                  for c in A["discrete_exact"] if c["P"] == 12],
    "with_static_alpha_spread": "selecting across candidates with a spread sd0 of static alphas, the trailing mean also "
                                "learns the static part: IC(W) = (sd0^2 + C(W)) / sqrt((sd0^2 + V(W))(sd0^2 + 1 + a)); "
                                "W* grows without bound as sd0^2 / (local signal) grows (W -> infinity is optimal for pure static alpha)",
}

F = TH["F_condition"]
E = TH["E_phase_diagram"]
condition = {
    "heuristic": F["heuristic"],
    "exact_continuum": "IR_single (per-period annualised) = S_loc * e_K(q), e_K(q) = sqrt(1 - (sqrt(1+2q)-1)/q), "
                       "q = S_loc^2 tau_yr.  So the condition is NOT a single constant c: an IR target I needs "
                       "S_loc > I and q >= q*(I/S_loc); for small q, IR ~ S_loc sqrt(q/2) i.e. S_loc^4 tau_yr > 2 I^2",
    "capture_efficiency_vs_q": {k: {kk: r3(vv) for kk, vv in v.items()} for k, v in F["efficiency_at_q"].items()},
    "q_needed_for_efficiency": {k: r3(v) for k, v in F["q_for_efficiency_kalman"].items()},
    "c_for_IR_0.5_and_1_continuum": [{k: r3(v) for k, v in row.items()} for row in F["c_table_continuum_per_period"]],
    "c_for_IR_0.5_and_1_discrete_annual_horizon": [
        {k: (r3(v) if isinstance(v, float) else v) for k, v in row.items()}
        for row in F["c_table_discrete_annual"] if row["strategy"] in ("IR_kalman", "IR_net_k0.05_ewma_opt")],
    "single_candidate_IR_cap": "annual-horizon IR of one candidate never reaches 1 on the grid (max "
                               f"{max(E['max_over_tau']['IR_kalman']):.2f} at S_loc = 4); long-run IR with perfect knowledge "
                               "= S_loc / sqrt(1 + 2q) (lumpy P&L: few independent episodes per year), so IR = 1 needs breadth",
    "meta": F["meta_note"],
    "c_for_meta_IR": [{k: r3(v) for k, v in row.items()} for row in F["c_table_meta"]
                      if row["S_loc"] in (0.4602, 0.6740, 0.9871, 1.4458)],
    "threshold_rule_contours": {k: v for k, v in F["threshold_rule_contours"].items() if "z_out=0.0" in k},
}

# phase diagram (compact: every other grid point + contours)
S = np.array(E["S_loc_grid"])
T = np.array(E["tau_months_grid"])
idx = list(range(0, len(S), 2))
jdx = list(range(0, len(T), 2))
phase = {"IR_definition": E["IR_definition"], "cost_definition": E["cost_definition"], "P": 12,
         "S_loc": [r3(S[i]) for i in idx], "tau_months": [r3(T[j], 2) for j in jdx],
         "IR_gross_kalman": [[r3(E["grids"]["IR_kalman"][i][j]) for j in jdx] for i in idx],
         "IR_gross_rect_opt": [[r3(E["grids"]["IR_rect_opt"][i][j]) for j in jdx] for i in idx],
         "IR_gross_rect6": [[r3(E["grids"]["IR_rect6"][i][j]) for j in jdx] for i in idx],
         "IR_net_kappa0.02_best_ewma": [[r3(E["grids"]["IR_net_k0.02_ewma_opt"][i][j]) for j in jdx] for i in idx],
         "IR_net_kappa0.05_best_ewma": [[r3(E["grids"]["IR_net_k0.05_ewma_opt"][i][j]) for j in jdx] for i in idx],
         "W_opt_rect_months": [[E["grids"]["W_opt_rect"][i][j] for j in jdx] for i in idx],
         "contours_min_tau_months": {k: [r3(x, 2) for x in v] for k, v in E["contours_min_tau_months"].items()},
         "contour_S_grid": [r3(x) for x in S],
         "figure": "results/fig_P3_phase.png"}

# Monte Carlo checks
mc = {"abc": [], "topk": [], "threshold_rule": f"see results/P3_theory_mc.json D_threshold_rule ({len(TH['D_threshold_rule'])} cells: S_loc x tau x W x z_out x symmetric; gross and net return per year and IR)"}
for row in TH["B_mc_abc"]:
    mc["abc"].append({"S_loc": row["S_loc"], "tau_m": row["tau"], "q": r3(row["q"]),
                      "W_star_analytic": row["W_star_analytic"], "W_star_mc_grid": row["W_star_mc_on_grid"],
                      "rho_rect_at_Wstar": {"analytic": r3(row["rho_rect_max_analytic"], 4),
                                            "mc": r3([c["mc"] for c in row["rect_corr_curve"] if c["W"] == row["W_star_analytic"]][0], 4)},
                      "rho_kalman": {"analytic": r3(row["kalman"]["analytic"], 4), "mc": r3(row["kalman"]["mc"], 4)},
                      "IR_pp": {"analytic": r3(row["IR_linear_kalman"]["analytic"]), "mc": r3(row["IR_linear_kalman"]["mc_per_period_SR_x_sqrtP"])},
                      "IR_annual": {"analytic_isserlis": r3(row["IR_linear_kalman"]["analytic_annual_isserlis"]),
                                    "mc": r3(row["IR_linear_kalman"]["mc_annual_aggregated"])},
                      "IR_sign_rule": {"analytic": r3(row["IR_sign_kalman"]["analytic_sqrt(2/pi)_rho"]), "mc": r3(row["IR_sign_kalman"]["mc"])},
                      "IR_N10": {"sqrtN_rule": r3(row["IR_portfolio_N10"]["sqrtN_x_single"]), "mc": r3(row["IR_portfolio_N10"]["mc"])},
                      "IR_net_kappa0.05": {"analytic": r3(row["IR_net_kappa0.05"]["analytic"]), "mc": r3(row["IR_net_kappa0.05"]["mc"])},
                      "corr_se": r3(row["corr_se_approx"], 5)})
for row in TH["C_topk_selection"]:
    if row["k"] == 5 and row["W"] in (3, 6, 12, 60):
        mc["topk"].append({k: r3(v) for k, v in row.items() if k in (
            "S0_sd", "S_loc", "tau", "W", "k", "N", "fwd_minus_cs_mean_ann_sigma", "pred_fwd_minus_cs_mean_ann_sigma",
            "trailing_minus_cs_mean_ann_sigma", "shrink_beta_analytic", "shrink_mc", "winners_curse_fraction_lost",
            "IR_topk_minus_all_annual")})

# threshold (discover-then-use) rule: compact table at the optimal window, entry t > 2
mc["threshold_rule_table"] = [
    {"S_loc": r_["S_loc"], "tau_m": r_["tau_m"], "W": r_["W"], "z_out": r_["z_out"], "symmetric": r_["symmetric"],
     "frac_on": r3(r_["frac_on"]), "gross_ret_per_yr_sigma": r3(r_["gross_ret_per_yr_sigma_ann"], 4),
     "IR_gross": r3(r_["IR_gross"]), "net_ret_per_yr_sigma_k0.05": r3(r_["net_ret_per_yr_sigma_ann_k0.05"], 4),
     "IR_net_k0.02": r3(r_["IR_net_k0.02"]), "IR_net_k0.05": r3(r_["IR_net_k0.05"]),
     "switches_per_yr": r3(r_["switches_per_yr"], 2)}
    for r_ in TH["D_threshold_rule"]
    if r_["W_is_opt"] and r_["z_in"] == 2.0 and r_["S_loc"] in (0.5, 1.0, 2.0) and r_["tau_m"] in (3, 6, 12, 36)]
mc["threshold_rule_vs_static_alpha"] = [
    {k: (r3(v) if isinstance(v, float) else v) for k, v in r_.items()
     if k in ("S0", "S_loc", "tau_m", "W", "z_out", "IR_gross", "IR_net_k0.05", "always_on_IR_annual", "frac_on")}
    for r_ in TH["D_threshold_rule_static_alpha"]]

formulas = {
    "model": "r_t = m + mu_t + eps_t; mu_t = phi*mu_{t-1} + eta_t; phi = exp(-1/tau); Var(mu) = s^2; Var(eps) = sigma^2; "
             "a = (s/sigma)^2; S_loc = sqrt(a*P); S_0 = (m/sigma)*sqrt(P); q = a*tau = S_loc^2 * tau_years",
    "autocovariance": "gamma(0) = s^2 + sigma^2; gamma(k) = s^2 * phi^k (k >= 1)",
    "spectrum": "f(w) = sigma^2/(2 pi) + s^2 (1 - phi^2) / (2 pi (1 - 2 phi cos w + phi^2)) ~ white + Lorentzian "
                "2 s^2 tau / (1 + (w tau)^2) / (2 pi), half-width 1/(2 pi tau) cycles per period; peak/floor = 1 + 2q",
    "variance_ratio": "VR(h) = 1 + 2 sum_{k<h} (1 - k/h) rho(k); VR(inf) = 1 + 2 a phi/((1-phi)(1+a)) ~ 1 + 2q",
    "rect_window_cov": "Cov(xbar_W(t), r_{t+1}) = s^2 phi (1 - phi^W) / (W (1 - phi))",
    "rect_window_var": "Var(xbar_W) = (s^2 + sigma^2)/W + 2 s^2 phi (W(1-phi) - (1-phi^W)) / ((1-phi)^2 W^2)",
    "rect_window_corr": "rho(W) = Cov / sqrt(Var(xbar_W) (s^2 + sigma^2)); continuum: rho = a sqrt(tau) (1 - e^-x) / "
                        "sqrt((1+a)(x + 2q(x - 1 + e^-x))), x = W/tau",
    "rect_optimum": "low SNR: W* = 1.2564 tau (e^x = 1 + 2x), rho_max = 0.6382 a sqrt(tau); W*/tau falls with q "
                    "(1.08 at q = 0.25, 0.86 at q = 1, 0.62 at q = 4)",
    "kalman": "P^2 + P (sigma^2 (1 - phi^2) - Q) - Q sigma^2 = 0, Q = s^2 (1 - phi^2); K = P/(P + sigma^2); "
              "mu_hat_{t+1} = phi (1-K) mu_hat_t + phi K (r_t - m); rho_K = sqrt((s^2 - P)/(s^2 + sigma^2))",
    "kalman_continuum": "P = (sigma^2/tau)(sqrt(1 + 2q) - 1); memory = tau / sqrt(1 + 2q); "
                        "rho_K = (s/sigma) e_K(q), e_K(q) = sqrt(1 - (sqrt(1+2q) - 1)/q) -> sqrt(q/2): rho_K = 0.7071 a sqrt(tau)",
    "IR_single": "IR_pp = rho/sqrt(1 + rho^2) * sqrt(P) ~ IC sqrt(P) ~ S_loc e(q); sign rule: x sqrt(2/pi)",
    "IR_pnl_autocorrelation": "Cov(pnl_t, pnl_{t+k}) = C_ww(k) gamma(k) + C_wr(k+1) C_rw(k-1) (Isserlis); "
                              "IR_ann = E[pnl] P / sqrt(Var(sum of P pnl)); perfect knowledge: IR_lr = S_loc / sqrt(1 + 2q)",
    "IR_meta": "equal weights: IR_meta = IR_single N / sqrt(sum_ij R_ij), R_ij = P&L correlation ~ C_ij^2 (Isserlis), "
               "so IR_meta = sqrt(N_eff) IR_single with N_eff = N^2 / sum_ij C_ij^2",
    "IR_net": "net mean = E[w r] - c E|dw| (- borrow E[max(-w,0)]); E|dw| = sqrt(2/pi) sd(dw); "
              "kappa = c / sigma_annual",
    "topk": "E[r_fwd | top-k] - m0 = beta sd(xbar) z_k(N); beta = (sd0^2 + C(W)) / (sd0^2 + V(W)); "
            "winner's curse = 1 - beta; z_k(N) = mean of top-k of N normal order statistics",
    "detection": "T_detect = (z / S)^2 years; q = S_loc^2 tau_yr = (expected t over one lifetime)^2; "
                 "efficiency e_K: 0.50 at q = 0.89, 0.71 at q = 4, 0.80 at q = 9.9, 0.90 at q = 45",
}

# ============================================================================================ direct answer block
MONTHLY = [ds for ds in ("osap_m", "jkp_m", "ind49_m", "ff_m", "etf_m") if ds in estimates]
ERAS3 = ["1963-1989", "1990-2007", "2008-2025"]
answer = {"question": "How long does a local alpha keep working, and which trailing window should be used if alpha "
                      "is re-estimated periodically?",
          "lifetime_tau_months": {}, "optimal_window_months_persistent_component": {},
          "optimal_window_months_incl_lag1": {}, "net_optimal_window_months": {}, "six_month_window": {},
          "post_discovery_profile_W12": {}, "realized_vs_predicted": {}}
for ds in MONTHLY:
    answer["lifetime_tau_months"][ds] = {}
    answer["optimal_window_months_persistent_component"][ds] = {}
    answer["optimal_window_months_incl_lag1"][ds] = {}
    answer["net_optimal_window_months"][ds] = {}
    answer["six_month_window"][ds] = {}
    for era in ERAS3:
        e = estimates[ds].get(era)
        pr = predictions.get(ds, {}).get("by_era", {}).get(era)
        if e:
            answer["lifetime_tau_months"][ds][era] = {
                "tau": None if e["no_local_component"] else e["tau_months"], "CI": e["CI"]["tau_months"],
                "S_loc": e["S_loc"], "q": e["q=S_loc^2*tau_yr"], "at_bound": e["at_bound"],
                "model_free_sum_rho_2_12": e["model_free"].get("sum_rho_2_12", {}).get("est"),
                "model_free_sum_rho_13_60": e["model_free"].get("sum_rho_13_60", {}).get("est")}
        if pr:
            pc = pr.get("persistent_component_only") or {}
            answer["optimal_window_months_persistent_component"][ds][era] = pc.get("W_opt_months")
            answer["optimal_window_months_incl_lag1"][ds][era] = pr.get("W_opt_months")
            answer["net_optimal_window_months"][ds][era] = {"W": pr.get("W_net_opt_months"), "filter": pr.get("net_filter"),
                                                            "IR_net_meta": pr.get("IR_net")}
            w6 = pr.get("W6m", {})
            rz = realized.get(ds, {}).get(era, {})
            answer["six_month_window"][ds][era] = {
                "predicted_IR_single": w6.get("IR_single_ann"), "predicted_IR_meta_gross": w6.get("IR_meta_gross"),
                "predicted_IR_meta_net": w6.get("IR_meta_net"),
                "realized_local_W6_gross_SR": (rz.get("realized_local_W6") or {}).get("gross_SR"),
                "realized_local_W6_gross_t": (rz.get("realized_local_W6") or {}).get("gross_t"),
                "realized_local_W6_net_SR": (rz.get("realized_local_W6") or {}).get("net_SR")}
    k = "W12|1963-2025|episode_start"
    if ds in discovery and k in discovery[ds]:
        answer["post_discovery_profile_W12"][ds] = discovery[ds][k]
disc_era, answer["post_discovery_profile_by_era"] = {}, {}
for ds in ("osap_m", "jkp_m", "ind49_m", "etf_m"):
    for era in ERAS3:
        vals = []
        for W in (6, 12):
            v = discovery.get(ds, {}).get(f"W{W}|{era}|episode_start")
            if v:
                rr = v["relative_to_all_candidates"]
                answer["post_discovery_profile_by_era"].setdefault(ds, {}).setdefault(era, {})[f"W{W}"] = {
                    "months_1_12": rr["avg_SR_months_1_12"], "months_1_12_CI95": rr["avg_SR_months_1_12_CI95"],
                    "months_13_36": rr["avg_SR_months_13_36"], "months_13_36_CI95": rr["avg_SR_months_13_36_CI95"],
                    "half_life_months": rr["decay_fit"].get("half_life_months"), "n_events": v["n_events"]}
                vals.append(rr["avg_SR_months_1_12"])
        if vals:
            disc_era.setdefault(era, {})[ds] = f"{min(vals):+.2f}..{max(vals):+.2f}" if len(vals) > 1 else f"{vals[0]:+.2f}"


def hl_range(dss):
    v = [w.get("half_life_months") for ds in dss for era in ("1963-1989", "1990-2007")
         for w in answer["post_discovery_profile_by_era"].get(ds, {}).get(era, {}).values()]
    v = [x for x in v if x is not None]
    return f"{min(v):.1f}-{max(v):.1f}" if v else "n/a"


ratios_sr, ratios_neff, ratios_single = [], [], []
for ds, byera in realized.items():
    for era, rz in byera.items():
        pp = rz.get("predicted_IR_gross_pp_from_previous_era")
        rs = (rz.get("realized_local_Woos") or {}).get("gross_SR")
        nm = predictions.get(ds, {}).get("by_era", {}).get(era, {}).get("N_eff")
        nr = rz.get("N_eff_realized_equal_weight")
        ps = rz.get("predicted_IR_single_from_previous_era")
        ms = (rz.get("realized_diversification") or {}).get("mean_single_candidate_SR")
        row = {"predicted_meta_gross_pp_prev_era": pp, "realized_local_gross_SR": rs,
               "predicted_single_IR_prev_era": ps, "realized_mean_single_SR": ms,
               "N_eff_model": nm, "N_eff_realized_equal_weight": nr}
        answer["realized_vs_predicted"].setdefault(ds, {})[era] = row
        if pp and rs is not None and pp > 0:
            ratios_sr.append(rs / pp)
        if nm and nr:
            ratios_neff.append(nr / nm)
        if ps and ms is not None and ps > 0:
            ratios_single.append(ms / ps)
answer["realized_over_predicted_meta_SR_mean"] = r3(np.mean(ratios_sr)) if ratios_sr else None
answer["realized_over_model_N_eff_mean"] = r3(np.mean(ratios_neff)) if ratios_neff else None
answer["realized_over_predicted_single_IR_mean"] = r3(np.mean(ratios_single)) if ratios_single else None
answer["n_realized_cases"] = len(ratios_sr)


def _tau(ds, era):
    v = answer["lifetime_tau_months"].get(ds, {}).get(era, {})
    return None if not v or v.get("tau") is None or v.get("at_bound") else v["tau"]


tau_by_era = {era: [t for t in (_tau(ds, era) for ds in ("osap_m", "jkp_m", "ind49_m", "ff_m")) if t] for era in ERAS3}
wp_by_era = {era: [w for w in (answer["optimal_window_months_persistent_component"].get(ds, {}).get(era)
                                for ds in ("osap_m", "jkp_m", "ind49_m", "ff_m")) if w and w < 60] for era in ERAS3}
answer["summary"] = [
    "Lifetime of the persistent local component (monthly long-short factors and industries, primary fit, identified "
    "cases only): " + "; ".join(f"{era}: {', '.join(f'{t:.1f}' for t in tau_by_era[era]) or 'none'} months"
                                 for era in ERAS3) + ". It roughly halves each era and is not detectable in 2008-2025 "
    "for industries, the 7 French factors, ETFs (monthly or daily) or the P2 strategy library.",
    "Optimal trailing window for the persistent component (rectangular, from the fitted autocorrelation): "
    + "; ".join(f"{era}: {', '.join(str(int(round(w))) for w in wp_by_era[era]) or 'none'} months" for era in ERAS3)
    + ". Theory: W* = 1.26 tau at low SNR; a 6-month window matches the 2008-2025 OSAP/JKP lifetimes.",
    "Including the one-month (lag-1) term the gross optimum is W = 1 month for most factor sets, but its turnover "
    "makes it unprofitable at 40 bp per unit; net-optimal filters are longer (see net_optimal_window_months).",
    f"Out of sample (window chosen from the previous era), the realized gross Sharpe of the local-alpha strategy was on "
    f"average {answer['realized_over_predicted_meta_SR_mean']} x the predicted meta-IR; realized equal-weight "
    f"N_eff was {answer['realized_over_model_N_eff_mean']} x the model N_eff (local alphas co-move), and the realized "
    f"mean single-candidate Sharpe was {answer['realized_over_predicted_single_IR_mean']} x its prediction.",
    "After discovery (first month with trailing 6- or 12-month t > 2), excess Sharpe relative to all candidates at the "
    "same date in months 1-12: " + "; ".join(
        f"{era}: " + ", ".join(f"{ds.replace('_m', '')} {v}" for ds, v in disc_era[era].items())
        for era in ERAS3 if disc_era.get(era)) + f". Fitted half-lives before 2008: factors {hl_range(('osap_m', 'jkp_m'))} "
    f"months, industries {hl_range(('ind49_m',))} months; in 2008-2025 no positive post-discovery excess "
    "(post_discovery_profile_by_era, with CIs).",
]

notes = [
    "Physics: local alpha is a signal with finite coherence time tau buried in white noise. The trailing window W is "
    "the integration (measurement) time. Averaging cuts noise as 1/sqrt(W) but the signal decorrelates as "
    "(1 - e^{-W/tau})/(W/tau); the optimum W* = 1.26 tau at low SNR is the usual lock-in/matched-filter trade-off.",
    "The optimal causal estimator is the Wiener filter = steady-state Kalman filter: an exponential filter with memory "
    "tau/sqrt(1+2q); at low SNR it is the matched filter (weights proportional to the signal autocorrelation e^{-k/tau}). "
    "The best rectangular window gets 90% of its correlation.",
    "Spectrum of r = white floor sigma^2/2pi + Lorentzian of half-width 1/(2 pi tau). Detectability is set by the "
    "peak-to-floor ratio 1 + 2q, not by s/sigma; VR(inf) - 1 = 2q measures it directly.",
    "Radiometer analogy: the number of independent looks at the signal per year is ~ 1/tau_yr. Even with perfect "
    "knowledge the long-run IR of one candidate is S_loc/sqrt(1+2q) (P&L dominated by which episodes occur), so "
    "short-lived alphas are hard to detect and long-lived ones give few episodes; IR needs breadth (sqrt(N_eff)).",
    "Arbitrage adapts couplings (R2: publication halves anomaly returns at every holding period). In this model that "
    "is a slow, era-level change of m; the measured local component is the part that decorrelates within an era.",
    "Model-free: lag-1 autocorrelation 0.03-0.12, lags 2-12 sum +0.1 to +0.3, lags 13-60 sum -0.1 to -0.3 in most "
    "factor sets and eras: a few months of continuation, then partial reversal over 1-5 years (not in the AR(1) model, "
    "which has A >= 0; it lowers the useful window further).",
]

caveats = [
    "OSAP, JKP and French factor returns are gross of the factors' own rebalancing costs; only the switching cost of "
    "moving in and out of a factor is charged (40 bp per unit factor weight; stress 80 bp).",
    "Pooled estimates assume the same (s, tau) for all candidates; with heterogeneity the pooled A is a T-weighted "
    "average. Meta-IR = sqrt(N_eff) x single IR with N_eff = N^2/sum C_ij^2 assumes P&L correlation ~ C^2; realized "
    f"equal-weight N_eff was {answer['realized_over_model_N_eff_mean']} x that on average (local alphas co-move: "
    "cross-autocorrelations, see estimates.commonality), so predicted meta-IRs are too high by about the square root.",
    "tau is capped at half the median sample length (a component living longer than the sample is static alpha after "
    "the era mean is removed). Fits at the cap or at the 1-period floor are flagged at_bound; their CIs run to the "
    "bounds. S_loc and tau trade off (short and strong vs long and weak): q and the IC are better identified.",
    "The monthly lag-1 term in factor returns is largely a turn-of-month / first-week effect (earlier rounds: factor "
    "momentum profits concentrate in the first 5 days); it is reported separately from the persistent component.",
    "Daily fast components in 1963-2007 (JKP, French factors, industries) are consistent with non-synchronous trading "
    "of small stocks, not tradable local alpha; daily gross IRs of 2-9 there are artefacts and no ETF twins existed "
    "before 1998-2006. In 2008-2025 the daily component vanishes.",
    "ETF universe is today's list (survivorship); ETF histories are short (mostly 2006+). The P2 library is net of its "
    "own costs and dominated by trend variants on the same instruments.",
    "Theory is Gaussian. Fat tails and volatility clustering inflate the P&L variance (the R1/V3 entropy identity needed a "
    "four-point correction), so the predicted IRs are upper bounds in that respect.",
    "Realized checks choose W from the previous era's fit; other parameters (60-month vol, 24-month minimum history, "
    "t > 2 entry) were fixed a priori. Every variant is counted in n_variants, including the superseded measurement runs.",
    "OSAP static benchmark Sharpe ratios (3.5 in 1990-2007) are inflated by pre-publication in-sample periods; they are "
    "reported only as the comparison for the discover-then-use rule.",
]

n_var = int(TH.get("n_variants", 0)) + int(PR.get("n_variants", 0))
n_meas = 0
for ds, d in MEAS.items():
    for era, e in d.get("eras", {}).items():
        n_meas += len(e.get("fits", {}))
N_MEAS_RUNS = 3          # spec M1 only -> + M1t/theta1 and A >= 0 -> tau cap (earlier runs superseded, still counted)
n_pred = 0
for ds, byera in PR["predictions"].items():
    for era, p_ in byera.items():
        n_pred += sum(1 for k, v in p_.items() if isinstance(v, dict) and "IC_at_W_opt" in v)
n_var += N_MEAS_RUNS * n_meas + n_pred

OUT = {"formulas": formulas, "optimal_W_over_tau": optimal_W, "condition": condition, "phase_diagram": phase,
       "answer": answer, "estimates": estimates, "predictions": predictions, "realized_checks": realized,
       "discovery_profile": discovery, "monte_carlo_checks": mc, "notes": notes, "caveats": caveats,
       "n_variants": n_var,
       "n_variants_breakdown": {"theory_mc": TH.get("n_variants"), "measurement_fits_per_run": n_meas,
                                "measurement_runs_counted": N_MEAS_RUNS, "prediction_fits": n_pred,
                                "realized_strategies_and_profiles": PR.get("n_variants")},
       "files": {"theory": "results/P3_theory_mc.json", "measurement": [f"results/P3_measure_{k}.json" for k in MEAS],
                 "predict": "results/P3_predict.json",
                 "scripts": ["experiments/P3_lib.py", "experiments/P3_theory_mc.py", "experiments/P3_measure.py",
                             "experiments/P3_predict.py", "experiments/P3_local_alpha.py"]}}
p = L.save_json(OUT, "P3_local_alpha")
print("saved", p, "n_variants", n_var)

# ============================================================================================ figures
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BLUE = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CMAP = LinearSegmentedColormap.from_list("seqblue", BLUE)
TXT, TXT2, GRID = "#191919", "#666666", "#e5e5e5"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False})

# ---- phase diagram with measured points
fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
fig.subplots_adjust(bottom=0.2, wspace=0.08)
Sg, Tg = np.array(E["S_loc_grid"]), np.array(E["tau_months_grid"])
for ax, key, ttl in ((axes[0], "IR_kalman", "Gross IR of one candidate (Kalman filter)"),
                     (axes[1], "IR_net_k0.05_ewma_opt", "Net IR, cost 5% of annual vol per unit turnover (best EWMA)")):
    Z = np.array(E["grids"][key])
    pc = ax.pcolormesh(Tg, Sg, Z, cmap=CMAP, vmin=0, vmax=0.8, shading="nearest")
    cs = ax.contour(Tg, Sg, Z, levels=[0.1, 0.2, 0.3, 0.5], colors=TXT, linewidths=0.8)
    ax.clabel(cs, fmt="%.1f", fontsize=8, colors=TXT)
    for qv, ls in ((1.0, "--"), (4.0, ":")):
        tt = qv / Sg ** 2 * 12
        ok = (tt >= Tg.min()) & (tt <= Tg.max())
        ax.plot(tt[ok], Sg[ok], color=TXT2, lw=1.0, ls=ls)
        tl = 120.0                                            # label where the line crosses tau = 120 months
        ax.text(tl, np.sqrt(qv * 12 / tl) * 1.08, f"q = {qv:g}", color=TXT2, fontsize=8, ha="center", va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("lifetime tau (months)")
    ax.set_title(ttl, fontsize=10, color=TXT, loc="left")
    ax.set_xlim(Tg.min(), Tg.max())
    ax.set_ylim(Sg.min(), Sg.max())
axes[0].set_ylabel("local Sharpe S_loc (annualised)")
# measured points (monthly datasets, persistent component): colour = dataset, marker = era, hollow = at a bound
mk = {"1963-1989": "o", "1990-2007": "s", "2008-2025": "D"}
PCOL = {"osap_m": SERIES[1], "jkp_m": SERIES[2], "ind49_m": SERIES[3], "ff_m": SERIES[4], "etf_m": SERIES[6]}
PLAB = {"osap_m": "OSAP", "jkp_m": "JKP", "ind49_m": "industries", "ff_m": "French 7", "etf_m": "ETFs"}
pts = []
for ds in ("osap_m", "jkp_m", "ind49_m", "ff_m", "etf_m"):
    for era in ("1963-1989", "1990-2007", "2008-2025"):
        e = estimates.get(ds, {}).get(era)
        if not e or e["S_loc"] is None or e["S_loc"] <= 0.05 or e["tau_months"] is None:
            continue
        pts.append((ds, era, e["tau_months"], e["S_loc"], e["at_bound"]))
for ax in axes:
    for ds, era, t_, s_, ab in pts:
        if Tg.min() <= t_ <= Tg.max():
            ax.scatter([t_], [s_], marker=mk[era], s=46, facecolor="white" if ab else PCOL[ds],
                       edgecolor=PCOL[ds] if ab else TXT, linewidth=1.0, zorder=5)
from matplotlib.lines import Line2D  # noqa: E402
hd = [Line2D([], [], marker="o", ls="", markersize=7, markerfacecolor=PCOL[d], markeredgecolor=TXT, label=PLAB[d])
      for d in PCOL if any(p_[0] == d for p_ in pts)]
hd += [Line2D([], [], marker=mk[e_], ls="", markersize=7, markerfacecolor="#bbbbbb", markeredgecolor=TXT, label=e_)
       for e_ in mk]
hd += [Line2D([], [], marker="o", ls="", markersize=7, markerfacecolor="white", markeredgecolor=TXT2,
              label="fit at a bound")]
fig.legend(handles=hd, loc="lower center", ncol=len(hd), frameon=False, fontsize=8, bbox_to_anchor=(0.45, 0.06))
cb = fig.colorbar(pc, ax=axes, shrink=0.85, pad=0.02)
cb.set_label("IR (annual horizon)", color=TXT)
fig.text(0.01, 0.005, "Monthly rebalancing, one candidate. Markers: measured persistent component (acf_M1t) by "
         "dataset and era; meta-IR = sqrt(N_eff) x single IR. Dashed / dotted: q = S_loc^2 tau_yr = 1 and 4.",
         fontsize=7.5, color=TXT2)
fig.savefig(R / "fig_P3_phase.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---- lifetime tau by era (primary fit, bootstrap 95% CI), monthly datasets
fig, ax = plt.subplots(figsize=(7.2, 4.2))
dsn = [ds for ds in ("osap_m", "jkp_m", "ind49_m", "ff_m") if ds in estimates]
labels = {"osap_m": "OSAP 212 signals", "jkp_m": "JKP 153 factors", "ind49_m": "49 industries minus market",
          "ff_m": "7 French factors"}
for i, ds in enumerate(dsn):
    xs, ys = [], []
    for j, era in enumerate(ERAS3):
        e = estimates[ds].get(era)
        x = j + (i - (len(dsn) - 1) / 2) * 0.13
        if not e or e["no_local_component"] or e["tau_months"] is None:
            ax.text(x, 1.05, "none", rotation=90, fontsize=7, color=SERIES[i], ha="center", va="bottom")
            continue
        y = e["tau_months"]
        lo, hi = e["CI"]["tau_months"]
        if lo is not None and hi is not None:
            ax.plot([x, x], [max(lo, 1.0), hi], color=SERIES[i], lw=1.2, alpha=0.6)
        ax.scatter([x], [y], s=42, zorder=5, edgecolor=TXT if not e["at_bound"] else SERIES[i],
                   facecolor=SERIES[i] if not e["at_bound"] else "white", linewidth=1.2,
                   label=labels[ds] if j == 0 or not xs else None)
        if not e["at_bound"]:
            xs.append(x)
            ys.append(y)
    if len(xs) > 1:
        ax.plot(xs, ys, color=SERIES[i], lw=1.0, alpha=0.8)
ax.axhline(6, color=TXT2, lw=0.8, ls="--")
ax.text(-0.42, 6.3, "6 months", fontsize=7.5, color=TXT2, ha="left", va="bottom")
ax.set_yscale("log")
ax.set_ylim(0.9, 200)
ax.set_xticks(range(3))
ax.set_xticklabels(ERAS3)
ax.set_ylabel("lifetime tau of the local component (months)")
ax.set_title("Local alpha lifetime by era (primary fit, 95% bootstrap CI)", fontsize=10, color=TXT, loc="left")
ax.grid(True, axis="y", color=GRID, lw=0.5)
h_, l_ = ax.get_legend_handles_labels()
seen = {}
for hh, ll in zip(h_, l_):
    if ll and ll not in seen:
        seen[ll] = hh
ax.legend(list(seen.values()), list(seen.keys()), frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
fig.text(0.01, -0.03, "Hollow marker: fit at the sample-length cap (unidentified). 'none': no local component (A = 0). "
         "Optimal trailing window W* = 1.26 tau at low SNR.", fontsize=7.5, color=TXT2)
fig.savefig(R / "fig_P3_tau.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---- VR curves (bias-corrected) by era for the monthly datasets, with fitted model
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator  # noqa: E402


def _end_labels(ax, items, xpos, min_gap):
    """Direct labels at the right end, nudged apart vertically. items: list of (y, text)."""
    items = sorted([(y, t) for y, t in items if np.isfinite(y)])
    ys = []
    for y, t in items:
        if ys and y - ys[-1] < min_gap:
            y = ys[-1] + min_gap
        ys.append(y)
        ax.text(xpos, y, t, fontsize=7, color=TXT, va="center")


dsl = [ds for ds in ("osap_m", "jkp_m", "ind49_m", "etf_m") if ds in MEAS]
fig, axes = plt.subplots(1, len(dsl), figsize=(3.6 * len(dsl), 3.8), sharey=True)
fig.subplots_adjust(bottom=0.2, wspace=0.12)
axes = np.atleast_1d(axes)
eras = ["1963-1989", "1990-2007", "2008-2025"]
for ax, ds in zip(axes, dsl):
    ends = []
    for ci, era in enumerate(eras):
        e = MEAS[ds]["eras"].get(era)
        if not e:
            continue
        v = e["nonparam"]["vr_bias_corrected"]
        h = np.array(v["h"])
        ax.fill_between(h, v["CI95_lo"], v["CI95_hi"], color=SERIES[ci], alpha=0.12, lw=0)
        ax.plot(h, v["vr"], color=SERIES[ci], lw=2, marker="o", ms=3, label=era)
        f = e["fits"].get(PRIMARY)
        if f is not None:
            # model VR net of the white-noise bias: fitted minus (E_wn VR - 1)
            wn = np.array([1 + 2 * np.sum((1 - np.arange(1, hh) / hh) * np.array(e["nonparam"]["rho_bias_wn"] +
                                                                                   [0] * 60)[:hh - 1]) for hh in h])
            ax.plot(h, np.array(f["fitted_vr"]) - (wn - 1), color=SERIES[ci], lw=1, ls="--")
        ends.append((v["vr"][-1], era[2:4] + "-" + era[7:9]))
    _end_labels(ax, ends, 66, 0.08)
    ax.axhline(1, color=TXT2, lw=0.8)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([2, 6, 12, 24, 60]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["2", "6", "12", "24", "60"]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(1.8, 80)
    ax.set_title(ds, fontsize=10, color=TXT, loc="left")
    ax.set_xlabel("horizon h (months)")
    ax.grid(True, color=GRID, lw=0.5)
axes[0].set_ylabel("variance ratio VR(h), bias-corrected")
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.text(0.01, 0.01, "Solid: data (white-noise small-sample bias removed), band 95% block bootstrap (6-month blocks). "
         "Dashed: fitted lag-1 term + AR(1). VR(inf) - 1 = 2q for one slow component.", fontsize=7.5, color=TXT2)
fig.savefig(R / "fig_P3_vr.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---- discovery profile, relative to all candidates at the same date
prof = PR.get("discovery_profile", {})
dsl = [ds for ds in ("osap_m", "jkp_m", "ind49_m", "etf_m") if ds in prof]
if dsl:
    fig, axes = plt.subplots(1, len(dsl), figsize=(3.6 * len(dsl), 3.6), sharey=True)
    fig.subplots_adjust(bottom=0.22, wspace=0.12)
    axes = np.atleast_1d(axes)
    for ax, ds in zip(axes, dsl):
        ends = []
        for ci, era in enumerate(eras):
            k = f"W12|{era}|episode_start"
            if k not in prof[ds] or not prof[ds][k].get("n_events_h1"):
                continue
            v = prof[ds][k]
            h = np.array(v["h"])
            y = np.array([np.nan if x is None else x for x in v["rel_z_ann"]], dtype=float)
            ok = np.isfinite(y)
            # 6-month moving average for readability (centered, valid part only)
            ys = np.convolve(np.where(ok, y, 0.0), np.ones(6) / 6, mode="valid")
            hs_ = h[2:2 + len(ys)] + 0.5
            ax.plot(hs_, ys, color=SERIES[ci], lw=2, label=f"{era} (n = {int(v['n_events_h1'])})")
            ends.append((ys[-1], era[2:4] + "-" + era[7:9]))
        _end_labels(ax, ends, 61, 0.09)
        ax.axhline(0, color=TXT2, lw=0.8)
        ax.set_title(ds, fontsize=10, color=TXT, loc="left")
        ax.set_xlabel("months after discovery")
        ax.set_xlim(0, 66)
        ax.grid(True, color=GRID, lw=0.5)
        ax.legend(frameon=False, fontsize=7, loc="lower left")
    axes[0].set_ylabel("excess vs all candidates (Sharpe units, 6m MA)")
    fig.text(0.01, 0.01, "Event study, past-only: first month with trailing 12-month t > 2. Return in month t+h minus the "
             "candidate's expanding mean at t, over its 60-month vol, minus the same quantity averaged over all "
             "candidates at t.", fontsize=7.5, color=TXT2)
    fig.savefig(R / "fig_P3_discovery.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
print("figures saved")
