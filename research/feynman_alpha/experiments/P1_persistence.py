"""P1_persistence: assemble the local-alpha persistence study into one JSON (results/P1_persistence.json).

Inputs (run first): P1_pubdecay.py, P1_local_alpha.py, P1_jkp_daily.py.  No new estimation except summary
comparisons (look-ahead inflation, era tables) computed from their outputs.
"""
from __future__ import annotations

import json

import P1_lib as L
import numpy as np

NAME = "P1_persistence"
PD = json.loads((L.RESULTS / "P1_pubdecay.json").read_text(encoding="utf-8"))
LA = json.loads((L.RESULTS / "P1_local_alpha.json").read_text(encoding="utf-8"))
DD = json.loads((L.RESULTS / "P1_jkp_daily.json").read_text(encoding="utf-8"))
N_ASSEMBLY = 0


def g(d, *ks, default=None):
    for k in ks:
        if d is None or k not in d:
            return default
        d = d[k]
    return d


# ----------------------------------------------------------------------------- publication decay
reg = PD["regressions"]
pub = {
    "sample": PD["sample"],
    "period_means_bp_per_month": PD["period_means_bp_per_month"],
    "regressions": {k: reg[k] for k in ("raw_all_signalFE", "raw_all_twowayFE", "raw_tIS2_signalFE", "scaled_tIS2_signalFE",
                                         "scaled_tIS2_twowayFE", "raw_all_with_presample", "raw_all_cohort2000_signalFE",
                                         "raw_all_cohort2000_twowayFE", "scaled_tIS2_cohort2000_signalFE",
                                         "scaled_tIS2_cohort2000_twowayFE")},
    "cohorts_by_publication_year": reg["cohorts"],
    "event_time_years_since_publication": {k: {kk: PD["event_time_years"][k][kk] for kk in
                                               ("e", "ratio_to_is_mean", "lo", "hi", "n_signals", "n_signal_months")}
                                           for k in ("all", "pub_pre2000", "pub_2000_later")},
    "exp_fit_post_publication_free": PD["exp_fit_post_publication"],
    "exp_fit_note": PD["exp_fit_note"],
    "anchored_fit_since_sample_end": PD["anchored_fit_since_sample_end"],
    "event_time_years_since_sample_end": PD["event_time_since_sample_end"],
    "twoway_fe_profile_since_sample_end": PD["twoway_fe_profile_since_sample_end"],
    "cohort_comparison": PD["cohort_comparison"],
    "definitions": {"in_sample": "SampleStartYear..SampleEndYear", "post_sample": "SampleEndYear+1..Year (pre-publication)",
                    "post_publication": "Year+1..2025", "se": "clustered by calendar month",
                    "ratio_profile": "sum of returns / sum of in-sample means over the same signal-months; CI = moving-block "
                                     "bootstrap of calendar months (blocks of 6, B = 2000)"},
}
r0 = reg["raw_all_signalFE"]
tw = reg["raw_all_twowayFE"]
fa = PD["exp_fit_post_publication"]
af = PD["anchored_fit_since_sample_end"]
cc = PD["cohort_comparison"]
pub["summary"] = {
    "post_sample_decline_frac": r0["ps"]["frac_of_is_mean"], "post_sample_t": r0["ps"]["t"],
    "post_publication_decline_frac": r0["pp"]["frac_of_is_mean"], "post_publication_t": r0["pp"]["t"],
    "post_publication_decline_frac_twowayFE": tw["pp"]["frac_of_is_mean"], "post_publication_t_twowayFE": tw["pp"]["t"],
    "avg_ratio_post_pub_years_1_5": {k: fa[k]["avg_ratio_e1_5"] for k in ("all", "pub_pre2000", "pub_2000_later")},
    "avg_ratio_post_pub_years_6_15": {k: fa[k]["avg_ratio_e6_15"] for k in ("all", "pub_pre2000", "pub_2000_later")},
    "avg_ratio_post_pub_years_16_25": {k: fa[k]["avg_ratio_e16_25"] for k in ("all", "pub_pre2000", "pub_2000_later")},
    "anchored_half_life_years": {k: af[k]["half_life_years"] for k in af},
    "anchored_half_life_ci": {k: af[k]["half_life_ci"] for k in af},
    "anchored_floor": {k: af[k]["floor"] for k in af}, "anchored_floor_ci": {k: af[k]["floor_ci"] for k in af},
    "is_decay_faster_now": (
        "Faster in timing, not in total, and not significantly. Point estimates: papers published in 2000 or later earn "
        f"{fa['pub_2000_later']['avg_ratio_e1_5']:.2f} of their in-sample mean in post-publication years 1-5 versus "
        f"{fa['pub_pre2000']['avg_ratio_e1_5']:.2f} for pre-2000 papers (difference CI "
        f"{np.round(cc['avg_ratio_e1_5_diff_2000later_minus_pre2000']['ci'], 2).tolist()}, includes 0); the anchored fit for "
        f"the 2000+ cohort drops to a floor of {af['pub_2000_later']['floor']:.2f} (CI "
        f"{np.round(af['pub_2000_later']['floor_ci'], 2).tolist()}) with a half-life of "
        f"{af['pub_2000_later']['half_life_years']:.1f} years after the sample end (CI "
        f"{np.round(af['pub_2000_later']['half_life_ci'], 1).tolist()}), while for pre-2000 papers no exponential is "
        "identified (the fit degenerates to a slow, roughly linear decline over decades). The total post-publication decline "
        "is not significantly larger for the later cohort (interaction t = "
        f"{reg['raw_all_cohort2000_signalFE']['pp_x_g2000']['t']:.2f}; with month fixed effects "
        f"t = {reg['raw_all_cohort2000_twowayFE']['pp_x_g2000']['t']:.2f}), and the pre-2000 cohort's slow decline coincides "
        "with the general post-2000 fall in anomaly returns (calendar time and event time are confounded)."),
}

# ----------------------------------------------------------------------------- kernels (compact)
CUMK = [f"{n}_cum_{b}{s}" for n in ("retention", "retention_local") for b in ("h1_12", "h13_36", "h1_36") for s in ("", "_t")]
KEEP_FULL = ("ic", "ic_t", "slope_z_bp", "slope_z_t", "retention", "retention_t", "retention_local", "retention_local_t",
             "ic_sum_h1_12", "ic_sum_h13_36", "n_formations_h1", *CUMK)
KEEP_ERA = ("ic", "ic_t", "slope_z_bp", "ic_sum_h1_12", "ic_sum_h13_36", "n_formations_h1")


def compact_kernel(K: dict) -> dict:
    out = {}
    for W, byw in K.items():
        out[W] = {}
        for meas, e in byw.items():
            if not isinstance(e, dict):
                continue
            o = {}
            for pk, v in e.items():
                if not isinstance(v, dict):
                    o[pk] = v
                    continue
                if v.get("n_formations_h1", 0) < 60:
                    o[pk] = {"note": "fewer than 60 formation months with >= 10 candidates (PIT universe before 1990 has "
                                     "<= 13 signals)", "n_formations_h1": v.get("n_formations_h1")}
                    continue
                keep = KEEP_FULL if pk in ("full_1963_2025", "eval_1990_2025") else KEEP_ERA
                o[pk] = {k: v[k] for k in keep if k in v}
            out[W][meas] = o
    return out


def compact_kernel_daily(K: dict) -> dict:
    out = {}
    for W, byw in K.items():
        out[W] = {meas: {pk: {k: v[k] for k in ("ic", "ic_t", "slope_z_bp", "slope_z_t", "ic_sum_h1_5", "ic_sum_h6_21",
                                                 "ic_sum_h22_63", "n_formations_h1")}
                         for pk, v in e.items()} for meas, e in byw.items()}
    return out


kernel = {
    "definitions": {
        "predictor": "trailing-W mean ('mean') or vol-scaled t-stat ('tstat') known at month-end t; target r(t+h)",
        "ic": "cross-sectional Spearman rank IC, averaged over formation months; ic_t = Newey-West t",
        "slope_z_bp": "Fama-MacBeth slope of r(t+h) on the cross-sectionally z-scored predictor (bp per 1 sd)",
        "retention": "FM slope of r(t+h) on the raw trailing mean (fraction of the cross-sectional trailing-mean spread "
                     "that reappears in month t+h)",
        "retention_local": "partial FM slope on the trailing mean controlling for the signal's expanding mean through t "
                           "(persistence of LOCAL alpha beyond permanent differences in average premia)",
        "arrays": "index 0 = h 1 (monthly: h = 1..36; daily: h = 1..63 trading days)",
        "cum buckets": "*_cum_h1_12 / _h13_36 / _h1_36 = per-formation sums over fixed horizon buckets (pre-specified "
                       "momentum/reversal split), NW t with lags = bucket length",
        "universes": "pit = signal enters after its publication year; la = all signals from the start (look-ahead)",
    },
    "osap": {u: compact_kernel(LA["persistence_kernel"]["osap"][u]) for u in ("pit", "la")},
    "jkp": {"la": compact_kernel(LA["persistence_kernel"]["jkp"]["la"])},
    "jkp_daily": {"la": compact_kernel_daily(DD["persistence_kernel"])},
}

# ----------------------------------------------------------------------------- event time (deciles)
KEEP_ET = ("n_formations_h1", "spread_bp", "spread_t", "spread_lo", "spread_hi", "top_rel_bp", "top_rel_t", "bot_rel_bp",
           "bot_rel_t", "cum_spread_bp_h1_12", "cum_spread_bp_h1_36", "cum_top_rel_bp_h1_12",
           *[f"{n}_cum_{b}{s}" for n in ("spread_bp", "top_rel_bp") for b in ("h1_12", "h13_36", "h1_36") for s in ("", "_t")])


def compact_et(E: dict, keep=KEEP_ET) -> dict:
    return {W: {pk: ({k: v[k] for k in keep if k in v} if v else None) for pk, v in byw.items()} for W, byw in E.items()}


event_time = {
    "definitions": {"sort": "top / bottom decile by trailing-W t-stat at formation t (>= 20 candidates)",
                    "top_rel_bp, bot_rel_bp": "mean return in month t+h minus the candidate-set mean (bp)",
                    "spread_bp": "top minus bottom decile (bp), NW t and 95% CI",
                    "daily": "h in trading days; cum_spread_bp_h2_21_skip1 drops the first day (stale-price guard)"},
    "osap": {u: compact_et(LA["event_time"]["osap"][u]) for u in ("pit", "la")},
    "jkp": {"la": compact_et(LA["event_time"]["jkp"]["la"])},
    "jkp_daily": {"la": compact_et(DD["event_time"], keep=("n_formations_h1", "spread_bp", "spread_t", "spread_lo", "spread_hi",
                                                           "top_rel_bp", "bot_rel_bp", "cum_spread_bp_h1_5",
                                                           "cum_spread_bp_h1_21", "cum_spread_bp_h2_21_skip1",
                                                           "cum_spread_bp_h1_63"))},
}

# ----------------------------------------------------------------------------- meta grid (compact rows)
PKEEP = ("n_months", "start", "end", "mean_ann_gross", "vol_ann", "sr_gross", "sr_net", "t_gross", "t_net", "sr_gross_ci",
         "sr_net_ci", "turnover_per_month", "breakeven_bp", "bench_sr_gross", "bench_sr_net", "bench_mean_ann_gross",
         "diff_mean_ann_gross", "diff_mean_ann_net", "diff_sr_gross", "diff_sr_net", "diff_t_gross", "diff_t_net",
         "diff_sr_gross_ci", "diff_sr_net_ci", "diff_mean_ann_net_ci", "ff_alpha_net", "ff_alpha_diff_net")


def compact_row(r: dict) -> dict:
    o = {k: r[k] for k in ("set", "universe", "family", "W", "H", "k", "primary") if k in r}
    o["periods"] = {pk: ({k: v[k] for k in PKEEP if k in v} if v else None) for pk, v in r["periods"].items()}
    return o


rows = [compact_row(r) for r in LA["meta"]]
prim = compact_row(LA["meta_primary"])


def find(set_, uni, fam, W, H, k):
    for r in LA["meta"]:
        if r["set"] == set_ and r["universe"] == uni and r["family"] == fam and r["W"] == W and r["H"] == H and r["k"] == k:
            return r
    return None


def brief(r, pk):
    p = g(r, "periods", pk)
    if not p:
        return None
    o = {k: p.get(k) for k in ("n_months", "sr_gross", "sr_net", "t_net", "sr_net_ci", "turnover_per_month", "breakeven_bp",
                               "bench_sr_gross", "bench_sr_net", "diff_mean_ann_gross", "diff_sr_gross", "diff_sr_net",
                               "diff_t_net", "diff_sr_net_ci") if k in p}
    if "ff_alpha_diff_net" in p:
        o["ff_alpha_diff_net"] = p["ff_alpha_diff_net"]
    if "ff_alpha_net" in p:
        o["ff_alpha_net"] = p["ff_alpha_net"]
    return o


headline_specs = {
    "primary_osap_pit_W6_H1_k10": ("osap", "pit", "topk_vs_ew", 6, 1, 10),
    "primary_twin_osap_liq20_pit": ("osap_liq20", "pit", "topk_vs_ew", 6, 1, 10),
    "primary_twin_jkp_la": ("jkp", "la", "topk_vs_ew", 6, 1, 10),
    "primary_twin_osap_la": ("osap", "la", "topk_vs_ew", 6, 1, 10),
    "osap_pit_W12_H1_k10": ("osap", "pit", "topk_vs_ew", 12, 1, 10),
    "osap_pit_W1_H1_k10": ("osap", "pit", "topk_vs_ew", 1, 1, 10),
    "osap_pit_W120_H1_k10": ("osap", "pit", "topk_vs_ew", 120, 1, 10),
    "osap_liq20_pit_W120_H1_k10": ("osap_liq20", "pit", "topk_vs_ew", 120, 1, 10),
}
headline = {}
for nm, sp in headline_specs.items():
    r = find(*sp)
    headline[nm] = {pk: brief(r, pk) for pk in ("design_1963_1989", "eval_1990_2025", "post_2008_2025", "recent_2015_2025")}

# factor momentum (Part 7), net after 2008
fm = {}
for set_, uni in (("osap", "pit"), ("osap", "la"), ("osap_liq20", "pit"), ("jkp", "la")):
    for fam in ("ts_ehsani_linnainmaa_long_short", "ts_long_positive_trailing", "cs_wml_top10_minus_bottom10"):
        for W in (1, 6, 12):
            r = [x for x in LA["meta"] if x["set"] == set_ and x["universe"] == uni and x["family"] == fam and x["W"] == W]
            if r:
                fm[f"{set_}_{uni}_{fam}_W{W}"] = {pk: brief(r[0], pk) for pk in ("eval_1990_2025", "post_2008_2025")}

# look-ahead universe inflation (Part 3): same spec LA minus PIT, OSAP base and liq20
infl = {}
for set_ in ("osap", "osap_liq20"):
    for pk in ("eval_1990_2025", "post_2008_2025"):
        d_sr, d_diff, d_bench = [], [], []
        for W in (1, 3, 6, 12, 24, 36, 60, 120):
            for H in (1, 3, 6):
                for k in (5, 10, 20):
                    a = g(find(set_, "la", "topk_vs_ew", W, H, k), "periods", pk)
                    b = g(find(set_, "pit", "topk_vs_ew", W, H, k), "periods", pk)
                    if a and b:
                        d_sr.append(a["sr_net"] - b["sr_net"])
                        d_diff.append(a["diff_sr_net"] - b["diff_sr_net"])
                        d_bench.append(a["bench_sr_gross"] - b["bench_sr_gross"])
        infl[f"{set_}_{pk}"] = {"n_specs": len(d_sr),
                                "meta_sr_net_la_minus_pit": {"mean": float(np.mean(d_sr)), "median": float(np.median(d_sr)),
                                                             "min": float(np.min(d_sr)), "max": float(np.max(d_sr))},
                                "overlay_sr_net_la_minus_pit": {"mean": float(np.mean(d_diff)), "median": float(np.median(d_diff)),
                                                                "min": float(np.min(d_diff)), "max": float(np.max(d_diff))},
                                "ew_benchmark_sr_gross_la_minus_pit": {"mean": float(np.mean(d_bench))}}
        N_ASSEMBLY += 1
pt_la = LA["persistence_time"]["osap"]["la"]
pt_pit = LA["persistence_time"]["osap"]["pit"]
ker_la = LA["persistence_kernel"]["osap"]["la"]
ker_pit = LA["persistence_kernel"]["osap"]["pit"]
infl["note"] = ("same (W, H, k) spec in the look-ahead (LA) and point-in-time (PIT) universes over the same calendar "
                "period; PIT rows start later (1994 for k = 10, >= 2k published signals needed), so the windows overlap "
                "but are not identical")
infl["kernel_and_persistence_eval_1990_2025"] = {
    f"W{W}": {"ic_h1_la": ker_la[f"W{W}"]["mean"]["eval_1990_2025"]["ic"][0],
              "ic_h1_pit": ker_pit[f"W{W}"]["mean"]["eval_1990_2025"]["ic"][0],
              "ic_sum_h1_12_la": ker_la[f"W{W}"]["mean"]["eval_1990_2025"]["ic_sum_h1_12"],
              "ic_sum_h1_12_pit": ker_pit[f"W{W}"]["mean"]["eval_1990_2025"]["ic_sum_h1_12"],
              "persistence_months_la": pt_la[f"W{W}"]["eval_1990_2025"]["persistence_months"],
              "persistence_months_pit": pt_pit[f"W{W}"]["eval_1990_2025"]["persistence_months"]}
    for W in (1, 3, 6, 12, 24, 36, 60, 120)}

meta = {
    "definitions": {
        "strategy": "top-k signals by trailing-W mean at month-end t, equal weight, overlapping holding H months; earns "
                    "r(t+1) on; active when >= 2k candidates",
        "benchmark": "equal-weight portfolio of the same candidate set over the same months",
        "diff_*": "top-k minus benchmark (the value of local-alpha selection over just holding all signals)",
        "net": "gross - 40 bp x sum|dw| (factor-book units: 1 unit = $1 long + $1 short); factors' internal rebalancing "
               "not charged",
        "CI": "95% moving-block bootstrap (blocks of 6 months, B = 1000); t = Newey-West",
        "periods": L.PERIODS_M,
    },
    "primary_pre_registered": prim,
    "headline": headline,
    "design_selected": LA["meta_design_selected"],
    "factor_momentum_eval_and_post2008": fm,
    "look_ahead_universe_inflation": infl,
    "selection_diagnostics": LA.get("selection_diagnostics"),
    "grid_monthly": rows,
    "grid_daily_jkp": DD["meta"],
}

# ----------------------------------------------------------------------------- persistence time + era tables
def pt_table(P: dict, unit="months") -> dict:
    out = {}
    for W, byp in P.items():
        out[W] = {}
        for pk, v in byp.items():
            if unit == "months":
                out[W][pk] = {k: v.get(k) for k in ("persistence_months", "censored_gt36", "boot_ci", "boot_median",
                                                     "h1_positive", "h1_significant", "h1_spread_bp", "h1_t", "n_formations")}
                out[W][pk]["half_life_months_expfit"] = g(v, "exp_fit", "half_life_months")
                out[W][pk]["half_life_ci"] = g(v, "exp_fit", "half_life_ci")
            else:
                out[W][pk] = {k: v.get(k) for k in ("persistence_days", "persistence_months", "censored_gt63", "boot_ci_days",
                                                     "boot_median_days", "h1_positive", "h1_significant", "h1_spread_bp",
                                                     "h1_t", "h2_spread_bp", "h2_t", "n_formations")}
                out[W][pk]["half_life_days_expfit"] = g(v, "exp_fit", "half_life_days")
    return out


persistence_time = {
    "definition": ("first horizon h at which the top-minus-bottom decile spread's 95% Newey-West CI includes 0 AND its "
                   "point estimate is below 25% of its h = 1 value; 37 months (monthly) / 64 days (daily) = censored "
                   "(still persistent at the last horizon); 0 = no positive h = 1 spread; boot_ci = 2.5/97.5 percentiles "
                   "of the same statistic over moving-block bootstrap replicates of formation months (blocks of 6 months "
                   "or 63 days); half_life = free exponential-with-floor fit of the mean spread curve (400 = flat, no "
                   "decay identified). Eras are formation-date eras; targets may spill up to 36 months into the next era."),
    "osap_pit": pt_table(LA["persistence_time"]["osap"]["pit"]),
    "osap_la": pt_table(LA["persistence_time"]["osap"]["la"]),
    "jkp_la": pt_table(LA["persistence_time"]["jkp"]["la"]),
    "jkp_daily_la": pt_table(DD["persistence_time"], unit="days"),
}

ERAS = ("era_1963_1989", "era_1990_2007", "era_2008_2025")
era = {"definition": "formation-date eras 1963-1989, 1990-2007, 2008-2025 (daily: same calendar eras)", "tables": {}}
for fam, K, E, P in (("osap_la", LA["persistence_kernel"]["osap"]["la"], LA["event_time"]["osap"]["la"], LA["persistence_time"]["osap"]["la"]),
                     ("osap_pit", LA["persistence_kernel"]["osap"]["pit"], LA["event_time"]["osap"]["pit"], LA["persistence_time"]["osap"]["pit"]),
                     ("jkp_la", LA["persistence_kernel"]["jkp"]["la"], LA["event_time"]["jkp"]["la"], LA["persistence_time"]["jkp"]["la"])):
    tab = {}
    for W in K:
        tab[W] = {}
        for pk in ERAS:
            kk = K[W]["mean"].get(pk, {})
            ee = E[W].get(pk)
            pp = P[W].get(pk, {})
            if not ee or kk.get("n_formations_h1", 0) < 60:
                tab[W][pk] = None
                continue
            tab[W][pk] = {"ic_h1": kk["ic"][0], "ic_h1_t": kk["ic_t"][0], "ic_sum_h1_12": kk["ic_sum_h1_12"],
                          "ic_sum_h13_36": kk["ic_sum_h13_36"], "spread_h1_bp": ee["spread_bp"][0], "spread_h1_t": ee["spread_t"][0],
                          "cum_spread_bp_h1_12": ee["cum_spread_bp_h1_12"], "cum_spread_bp_h1_36": ee["cum_spread_bp_h1_36"],
                          "cum_spread_bp_h1_12_t": ee.get("spread_bp_cum_h1_12_t"),
                          "cum_spread_bp_h13_36": ee.get("spread_bp_cum_h13_36"),
                          "cum_spread_bp_h13_36_t": ee.get("spread_bp_cum_h13_36_t"),
                          "persistence_months": pp.get("persistence_months"), "persistence_boot_ci": pp.get("boot_ci"),
                          "half_life_months": g(pp, "exp_fit", "half_life_months")}
            N_ASSEMBLY += 0
    era["tables"][fam] = tab
tabd = {}
for W in DD["persistence_kernel"]:
    tabd[W] = {}
    for pk in ERAS:
        kk = DD["persistence_kernel"][W]["mean"][pk]
        ee = DD["event_time"][W][pk]
        pp = DD["persistence_time"][W][pk]
        tabd[W][pk] = {"ic_h1": kk["ic"][0], "ic_h1_t": kk["ic_t"][0], "ic_sum_h1_5": kk["ic_sum_h1_5"],
                       "ic_sum_h6_21": kk["ic_sum_h6_21"], "spread_h1_bp": ee["spread_bp"][0], "spread_h1_t": ee["spread_t"][0],
                       "spread_h2_bp": ee["spread_bp"][1], "spread_h2_t": ee["spread_t"][1],
                       "cum_spread_bp_h1_21": ee["cum_spread_bp_h1_21"], "cum_spread_bp_h2_21_skip1": ee["cum_spread_bp_h2_21_skip1"],
                       "persistence_days": pp.get("persistence_days"), "persistence_boot_ci_days": pp.get("boot_ci_days"),
                       "half_life_days": g(pp, "exp_fit", "half_life_days")}
era["tables"]["jkp_daily_la"] = tabd


def half_lives(fam_tab, Ws):
    return {W: [g(fam_tab, W, pk, "half_life_months") for pk in ERAS] for W in Ws}


era["does_persistence_shrink"] = {
    "osap_la_persistence_months_by_era": {W: [g(era["tables"]["osap_la"], W, pk, "persistence_months") for pk in ERAS]
                                          for W in era["tables"]["osap_la"]},
    "osap_la_half_life_months_by_era": half_lives(era["tables"]["osap_la"], list(era["tables"]["osap_la"])),
    "jkp_la_persistence_months_by_era": {W: [g(era["tables"]["jkp_la"], W, pk, "persistence_months") for pk in ERAS]
                                         for W in era["tables"]["jkp_la"]},
    "jkp_la_half_life_months_by_era": half_lives(era["tables"]["jkp_la"], list(era["tables"]["jkp_la"])),
    "jkp_daily_persistence_days_by_era": {W: [g(tabd, W, pk, "persistence_days") for pk in ERAS] for W in tabd},
    "jkp_daily_h1_spread_bp_by_era": {W: [g(tabd, W, pk, "spread_h1_bp") for pk in ERAS] for W in tabd},
}

# ----------------------------------------------------------------------------- notes
p_eval = prim["periods"]["eval_1990_2025"]
p_post = prim["periods"]["post_2008_2025"]
liq = headline["primary_twin_osap_liq20_pit"]
jk = headline["primary_twin_jkp_la"]
pt_p = LA["persistence_time"]["osap"]["pit"]
KP = LA["persistence_kernel"]["osap"]["pit"]
w120 = headline["osap_pit_W120_H1_k10"]
w120l = headline["osap_liq20_pit_W120_H1_k10"]
w120j = {pk: brief(find("jkp", "la", "topk_vs_ew", 120, 1, 10), pk) for pk in ("eval_1990_2025", "post_2008_2025")}
DS = LA["meta_design_selected"]
_sd = LA["selection_diagnostics"]["osap_pit_W6_k10"]["top15_liq20_to_base_mean_ratio"]
_sd120 = LA["selection_diagnostics"]["osap_pit_W120_k10"]["top15_liq20_to_base_mean_ratio"]
SELD = {k_: (_sd.get(k_) if _sd.get(k_) is not None else _sd120.get(k_)) for k_ in
        ("STreversal", "BidAskSpread", "Price", "IO_ShortInterest") if (_sd.get(k_) is not None or _sd120.get(k_) is not None)}
_hl = [pt_p[f"W{W}"]["era_2008_2025"]["exp_fit"]["half_life_months"] for W in (1, 3, 6, 12)]
HL08 = (min(_hl), max(_hl))
_sp = [pt_p[f"W{W}"]["era_2008_2025"]["h1_spread_bp"] for W in (1, 3, 6, 12)]
_st = [pt_p[f"W{W}"]["era_2008_2025"]["h1_t"] for W in (1, 3, 6, 12)]
SP08 = (min(_sp), max(_sp), min(_st), max(_st))
notes = [
    "Question: if alpha is temporary, does LOCAL alpha (what worked over the last W months) keep working, for how long, "
    "and can a periodically re-selected basket of recent winners be traded?",
    f"Publication decay (212 OSAP anomalies, McLean-Pontiff design): post-sample returns fall {-r0['ps']['frac_of_is_mean']:.0%} "
    f"(t {r0['ps']['t']:.1f}) and post-publication returns {-r0['pp']['frac_of_is_mean']:.0%} (t {r0['pp']['t']:.1f}) relative to "
    f"the in-sample mean of {PD['is_mean_bp_pooled']:.0f} bp/month; with calendar-month fixed effects the post-publication "
    f"decline is {-tw['pp']['frac_of_is_mean']:.0%} (t {tw['pp']['t']:.1f}).",
    "Local-alpha kernel (OSAP, point-in-time universe, formations 1990-2025): the rank IC between trailing-W performance "
    "and next month's return is 0.09-0.14 (t 4-7) for W = 1..12 months. For W = 1 it is gone after 2 months; for "
    "W = 3..12 the IC stays positive with t > 2 up to h = 8-10. The LOCAL component (partial slope beyond each signal's "
    "long-run expanding mean) is significant over the first year and its point estimate turns negative afterwards "
    "(the h = 13-36 reversal is not significant): cumulative local retention over h = 1-12 / h = 13-36 is "
    + "; ".join(f"W={W}: {g(KP, f'W{W}', 'mean', 'eval_1990_2025', 'retention_local_cum_h1_12'):+.2f} "
                f"(t {g(KP, f'W{W}', 'mean', 'eval_1990_2025', 'retention_local_cum_h1_12_t'):.1f}) / "
                f"{g(KP, f'W{W}', 'mean', 'eval_1990_2025', 'retention_local_cum_h13_36'):+.2f} "
                f"(t {g(KP, f'W{W}', 'mean', 'eval_1990_2025', 'retention_local_cum_h13_36_t'):.1f})" for W in (3, 6, 12))
    + ". Only W = 120 (10-year track record) predicts flat out to 36 months (IC about 0.06, t 4-5): that is persistence "
    "of permanent differences in average premia, not of local alpha.",
    "Persistence time (top-minus-bottom decile by trailing t-stat, PIT, 1990-2025 formations): "
    + ", ".join(f"W={W}: {pt_p[f'W{W}']['eval_1990_2025']['persistence_months']} months "
                f"[{pt_p[f'W{W}']['eval_1990_2025']['boot_ci'][0]:.0f}, {pt_p[f'W{W}']['eval_1990_2025']['boot_ci'][1]:.0f}]"
                for W in (1, 3, 6, 12, 24, 120)) + " (37 = more than 36 months).",
    "Era dependence: persistence shrinks. OSAP look-ahead universe, W = 6: persistence time "
    + " -> ".join(str(g(era["tables"]["osap_la"], "W6", pk, "persistence_months")) for pk in ERAS)
    + " months and spread half-life "
    + " -> ".join(f"{g(era['tables']['osap_la'], 'W6', pk, 'half_life_months'):.1f}" for pk in ERAS)
    + " months across 1963-1989 / 1990-2007 / 2008-2025; JKP W = 6 half-life "
    + " -> ".join(f"{g(era['tables']['jkp_la'], 'W6', pk, 'half_life_months'):.1f}" for pk in ERAS)
    + " months. Daily JKP (W = 5 days): h = 1 spread "
    + " -> ".join(f"{g(tabd, 'W5', pk, 'spread_h1_bp'):.1f}" for pk in ERAS)
    + " bp/day (t " + " -> ".join(f"{g(tabd, 'W5', pk, 'spread_h1_t'):.1f}" for pk in ERAS)
    + "), persistence " + " -> ".join(str(g(tabd, 'W5', pk, 'persistence_days')) for pk in ERAS)
    + " trading days: sub-month factor persistence is gone after 2008.",
    f"Pre-registered primary (W=6, H=1, k=10, PIT, OSAP; active from 1994 when >= 20 signals are published): 1990-2025 "
    f"net Sharpe {p_eval['sr_net']:.2f} (t {p_eval['t_net']:.2f}, CI {np.round(p_eval['sr_net_ci'], 2).tolist()}) but the "
    f"equal-weight portfolio of the same published signals has gross Sharpe {p_eval['bench_sr_gross']:.2f}; the "
    f"selection overlay (top-10 minus EW) earns {p_eval['diff_mean_ann_gross']:.1%}/yr gross, net Sharpe "
    f"{p_eval['diff_sr_net']:.2f} (t {p_eval['diff_t_net']:.2f}, CI {np.round(p_eval['diff_sr_net_ci'], 2).tolist()}); "
    f"after 2008 net Sharpe {p_post['diff_sr_net']:.2f} (t {p_post['diff_t_net']:.2f}). Below the t > 3 bar.",
    f"The overlay does not survive realistic implementation: liquidity-screened OSAP (ME > NYSE 20th pct) net overlay "
    f"Sharpe {liq['eval_1990_2025']['diff_sr_net']:.2f} (1990-2025) and {liq['post_2008_2025']['diff_sr_net']:.2f} (2008-2025); "
    f"JKP capped value-weighted factors {jk['eval_1990_2025']['diff_sr_net']:.2f} and {jk['post_2008_2025']['diff_sr_net']:.2f}. "
    "In the unscreened OSAP set the most-picked signals include micro-cap, high-turnover portfolios whose liq20 mean "
    "return is a small or negative multiple of the unscreened one ("
    + ", ".join(f"{k_} {v_:.2f}x" for k_, v_ in SELD.items())
    + "); their own trading costs are not charged here. For W >= 6 the overlay loads on UMD (beta 0.3-0.6); for W = 1 "
    "it loads negatively on STR (beta about -0.8).",
    f"Strongest cell, stated explicitly: selecting on the 10-year track record (W = 120) gives an OSAP PIT overlay net "
    f"Sharpe {w120['eval_1990_2025']['diff_sr_net']:.2f} (t {w120['eval_1990_2025']['diff_t_net']:.2f}) in 1990-2025 and "
    f"{w120['post_2008_2025']['diff_sr_net']:.2f} (t {w120['post_2008_2025']['diff_t_net']:.2f}) after 2008, FF5+UMD+STR "
    f"alpha {w120['eval_1990_2025']['ff_alpha_diff_net']['alpha_ann']:.1%}/yr (t "
    f"{w120['eval_1990_2025']['ff_alpha_diff_net']['alpha_t']:.1f}); the design-period (1963-1989) grid choice is W = "
    f"{DS['chosen']['W']}, H = {DS['chosen']['H']}, k = {DS['chosen']['k']}, with PIT 1990-2025 overlay net Sharpe "
    f"{DS['eval_pit']['diff_sr_net']:.2f} (t {DS['eval_pit']['diff_t_net']:.2f}). It passes t > 3 only in the unscreened "
    f"set: liq20 {w120l['eval_1990_2025']['diff_sr_net']:.2f} (t {w120l['eval_1990_2025']['diff_t_net']:.2f}), design-"
    f"selected liq20 {DS['eval_pit_liq20']['diff_sr_net']:.2f} with FF alpha "
    f"{DS['eval_pit_liq20']['ff_alpha_diff_net']['alpha_ann']:.1%} (t {DS['eval_pit_liq20']['ff_alpha_diff_net']['alpha_t']:.1f}); "
    f"JKP W=120 {w120j['eval_1990_2025']['diff_sr_net']:.2f}. STreversal alone is in its top-10 in "
    f"{LA['selection_diagnostics']['osap_pit_W120_k10']['top15_share_of_months']['STreversal']:.0%} of months. This "
    "is 'strong (micro-cap) anomalies stay stronger', i.e. slow permanent premia concentrated where trading costs are "
    "highest, not local alpha.",
    "Factor momentum (Ehsani-Linnainmaa style time-series long-short) net after 2008: OSAP PIT W=12 Sharpe "
    f"{g(fm, 'osap_pit_ts_ehsani_linnainmaa_long_short_W12', 'post_2008_2025', 'sr_net'):.2f} "
    f"(t {g(fm, 'osap_pit_ts_ehsani_linnainmaa_long_short_W12', 'post_2008_2025', 't_net'):.2f}), W=1 "
    f"{g(fm, 'osap_pit_ts_ehsani_linnainmaa_long_short_W1', 'post_2008_2025', 'sr_net'):.2f}; JKP W=12 "
    f"{g(fm, 'jkp_la_ts_ehsani_linnainmaa_long_short_W12', 'post_2008_2025', 'sr_net'):.2f}, W=1 "
    f"{g(fm, 'jkp_la_ts_ehsani_linnainmaa_long_short_W1', 'post_2008_2025', 'sr_net'):.2f} "
    f"(t {g(fm, 'jkp_la_ts_ehsani_linnainmaa_long_short_W1', 'post_2008_2025', 't_net'):.2f}). Gross it is positive in "
    "every set; net of 40 bp per unit of factor turnover it is not significant (W=12) or negative (W=1).",
    "Look-ahead universe inflation (OSAP, same spec, 1990-2025): meta net Sharpe is higher by "
    f"{infl['osap_eval_1990_2025']['meta_sr_net_la_minus_pit']['mean']:.2f} on average over the 72 grid specs and the EW "
    f"benchmark by {infl['osap_eval_1990_2025']['ew_benchmark_sr_gross_la_minus_pit']['mean']:.2f}; the selection overlay "
    f"only by {infl['osap_eval_1990_2025']['overlay_sr_net_la_minus_pit']['mean']:.2f}. The look-ahead universe mainly "
    "inflates the level (pre-publication returns), and lengthens persistence times (e.g. W=3: 12 vs 9 months).",
    "Practical answer to the 'periodically re-find alpha' plan: local alpha does persist, but briefly. After 2008 the "
    f"spread half-life is {HL08[0]:.1f}-{HL08[1]:.1f} months and the persistence time 3-8 months for look-backs of 1-12 "
    "months, so a 1-3 month re-selection cycle on a 3-12 month look-back matches the time scale. The predictable part "
    f"is small (h = 1 decile spread {SP08[0]:.0f}-{SP08[1]:.0f} bp/month in long-short factor space, t {SP08[2]:.1f}-"
    f"{SP08[3]:.1f} after 2008), its point estimate reverses over the following 2 years (not significant), it is eaten "
    "by switching costs, and it "
    "disappears in liquid, value-weighted implementations. Re-finding alpha every few months is not a source of "
    "tradable alpha on this evidence.",
]
caveats = [
    "Factor long-short portfolios (OSAP, JKP) are not directly tradable for a retail investor: each requires shorting "
    "hundreds of stocks (many small and illiquid), borrow fees, margin, and monthly rebalancing. All returns here are "
    "gross of the factors' own internal trading costs; only the meta-level switching cost (40 bp per unit of factor "
    "turnover) is charged. For high-turnover micro-cap signals (e.g. STreversal) internal costs alone exceed the premia.",
    "OSAP original-method portfolios are mostly equal-weighted over all CRSP stocks including micro-caps; the liquidity-"
    "screened (liq20) and JKP capped value-weighted versions are the more realistic benchmarks and show little or no "
    "selection value after costs.",
    "JKP has no publication years in data/clean, so JKP results use the look-ahead universe (all 153 factors from the "
    "start); the OSAP PIT-vs-LA comparison measures the inflation (mainly in levels, less in the selection overlay).",
    "The PIT universe has at most 13 signals before 1990 (22 by 1994), so the pre-registered PIT primary is active only "
    "from 1994 (k=10 needs >= 20 candidates) and the 1963-1989 design period can only be evaluated in the look-ahead "
    "universe, where many signals are in their own in-sample period.",
    "Persistence times depend on statistical power (they use 'CI includes 0'), so shorter eras mechanically give shorter "
    "times; the exponential half-lives and the h=1 spreads, which do not depend on significance, shrink as well. "
    "Bootstrap CIs are wide (e.g. [2, 10] months).",
    "Publication-decay cohorts confound event time and calendar time: pre-2000 papers' early post-publication years are "
    "in 1975-2004, when anomaly returns were high for all signals. The two-way (signal + month) FE estimates remove the "
    "common calendar component and show a smaller decline (about 30% instead of 56%).",
    "Free 3-parameter exponential fits of post-publication returns are not identified (bootstrap half-life CIs hit the "
    "grid bounds 0.05-400 years); the anchored 2-parameter fit is the preferred decay estimate and is still imprecise.",
    f"Multiple testing: {LA['n_variants'] + PD['n_variants'] + DD['n_variants'] + N_ASSEMBLY} variants across windows, "
    "horizons, holding periods, k, universes, return sets, eras and cost levels; the best grid cells (long windows, "
    "k=5, H=6) are selected ex post and should be discounted; the design-period-selected spec (W=120, H=6, k=5) is the "
    "honest out-of-sample version of that choice.",
    "Daily JKP results: h = 1 includes stale-price / non-synchronous-trading lead-lag; skip-1 (formed at t, earn t+2) "
    "roughly halves or removes the daily meta-strategy gross Sharpe. Daily strategies are far below zero after costs.",
    "Part of the h = 1 persistence in the monthly OSAP kernel may be microstructure (non-synchronous trading and "
    "bid-ask effects in equal-weighted micro-cap portfolios): for W = 1 the IC falls from 0.135 at h = 1 to 0.05 at h = 2, "
    "and the capped value-weighted JKP factors show a lower h = 1 IC (0.08).",
    "OSAP data end in 2025-12 (some signals end in 2007 or 2023); signals that stop mid-holding are dropped and the "
    "remaining weights renormalised (negligible look-ahead).",
]

total_variants = int(PD["n_variants"] + LA["n_variants"] + DD["n_variants"] + N_ASSEMBLY)
out = {
    "experiment": NAME,
    "question": ("If alpha is temporary, can LOCAL alpha (e.g. what worked over the last 6 months) be used, re-discovered "
                 "periodically, and over what time scale does a found alpha keep working?"),
    "n_variants": total_variants,
    "n_variants_by_script": {"P1_pubdecay": PD["n_variants"], "P1_local_alpha": LA["n_variants"],
                             "P1_jkp_daily": DD["n_variants"], "P1_persistence (assembly comparisons)": N_ASSEMBLY},
    "data": {"osap": "data/clean/osap_ls_m (212 signals, original-paper method), osap_ls_liq20_m, osap_ls_hold{1,3,6,12}_m, "
                     "osap_signaldoc.csv; returns already signed",
             "jkp": "data/clean/jkp_m / jkp_d (153 capped value-weighted factors, signed by jkp_meta.direction, already "
                    "signed: 89.5% positive 1963-2025 means for both direction = +1 and -1)",
             "factors": "factors_m (FF5 + UMD + STR) for alphas",
             "candidate_counts_june": LA["candidate_counts_june"]},
    "protocol": {"look_ahead": "selection at month-end t uses returns through t; positions earn r(t+1) on (daily: t+1 or t+2)",
                 "primary": {"W": 6, "H": 1, "k": 10, "universe": "pit", "set": "osap", "evaluation": "1990-2025",
                             "design": "1963-1989 (LA universe only)"},
                 "cost": "40 bp per unit of factor-book turnover sum|dw|", "statistics": "Newey-West t; moving-block "
                 "bootstrap CIs (6-month blocks monthly, 63-day blocks daily)"},
    "publication_decay": pub,
    "persistence_kernel": kernel,
    "event_time": event_time,
    "meta": meta,
    "era": era,
    "persistence_time_months": persistence_time,
    "notes": notes,
    "caveats": caveats,
    "scripts": ["experiments/P1_lib.py", "experiments/P1_pubdecay.py", "experiments/P1_local_alpha.py",
                "experiments/P1_jkp_daily.py", "experiments/P1_persistence.py"],
    "component_results": ["results/P1_pubdecay.json", "results/P1_local_alpha.json", "results/P1_jkp_daily.json"],
}


def clean4(o):
    return L.clean(o, nd=4)


p = L.RESULTS / f"{NAME}.json"
p.write_text(json.dumps(clean4(out), indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
print("saved", p, "n_variants", total_variants, f"{p.stat().st_size / 1e6:.2f} MB")
for n in notes:
    print("-", n)
