#!/usr/bin/env python3
"""P2_summary: assemble the P2 deliverable (results/P2_summary.json) from P2_library, P2_meta and P2_persistence.

Nothing new is selected here.  Two small computations use the saved daily series:
  1. month-block bootstrap (blocks of 6 calendar months, 2,000 draws) of the net Sharpe of every k=10, inverse-vol,
     no-flip cell (all W and H, with and without crypto candidates) and of its Sharpe difference vs SPY, 60/40 and
     the equal-weight-all baseline (paired: the same resampled months for all series);
  2. Fama-French (+UMD, STR) daily alphas of the primary, the best grid cell, the longest-window cell and the
     selection baselines.
Run:  cd research/feynman_alpha && python3 experiments/P2_summary.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import P2_lib as L  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data_terms import rel  # noqa: E402

T0 = time.time()
NAME = "P2_summary"
N_BOOT = 2000


def load(name: str) -> dict:
    return json.loads((L.RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def pick(d: dict, keys) -> dict:
    return {k: d.get(k) for k in keys}


def main():
    lib, meta, per = load("P2_library"), load("P2_meta"), load("P2_persistence")
    md = pd.read_parquet(L.CACHE / "meta_daily.parquet")
    gd = pd.read_parquet(L.CACHE / "meta_grid_daily.parquet")
    xd = pd.read_parquet(L.CACHE / "meta_excrypto_daily.parquet")
    cal = pd.DatetimeIndex(md.index)
    ev = (cal >= pd.Timestamp(L.EVAL_START)) & (cal <= pd.Timestamp(L.EVAL_END))

    # ------------------------------------------------------------------ library
    fam_keys = ("n", "first_date_min", "first_date_median", "first_date_max", "median_sr_net_2008_2026",
                "median_sr_gross_2008_2026", "frac_sr_net_gt0", "frac_sr_net_gt0_5", "max_sr_net", "best_id",
                "median_turnover_per_day", "subfamilies")
    library = {
        "n": lib["n"],
        "n_eff": {p: pick(v, ("n_candidates_live_whole_period", "n_eff_participation", "top_eigenvalue_share",
                              "n_eig_for_50pct_var", "n_eig_for_90pct_var", "mean_abs_offdiag_corr", "by_family"))
                  for p, v in lib["n_eff"].items()},
        "families": {f: pick(v, fam_keys) for f, v in lib["families"].items()},
        "family_definitions": {
            "F1": "time-series trend: sign of the trailing L-day return, L = 5, 10, 21, 63, 126, 252; long/flat and "
                  "long/short on 91 unlevered instruments (ETFs, volatility ETPs, spot crypto); long/flat only on 27 "
                  "bull LETFs (one per underlying)",
            "F2": "cross-sectional momentum and reversal inside 8 groups (sectors, industries, countries, bonds, "
                  "commodities/FX, index LETFs, style, cross-asset); L = 1..252; top-minus-bottom tercile or "
                  "tercile-minus-group-mean; daily, weekly or monthly rebalancing",
            "F3": "short-term mean reversion on 36 instruments: 1- and 5-day reversal, distance from the 20- and "
                  "50-day moving average; long/short and long-only",
            "F4": "open-based on 40 instruments: overnight-only, intraday-only, gap fade and gap continuation (all "
                  "gaps, gaps > 0.5 x trailing overnight sd)",
            "F5": "calendar on 12 instruments: day of week, turn of month, pre-holiday, FOMC day and eve, "
                  "option-expiration week, month end",
            "F6": "cross-asset lead-lag: SPY/QQQ/TLT/VIX moves -> 22-23 ETFs next day (follow or fade); SPY/QQQ "
                  "close -> 8 foreign ETFs overnight; BTC weekend move -> Monday equities",
            "F7": "volatility: VIX/VIX3M term-structure filters on short/long VIX ETPs; volatility targeting",
            "F8": "pairs: z-score of the log price spread of 21 related ETF pairs (incl. LETF vs underlying), window "
                  "20/60, entry 1.5/2.0, exit 0/0.5, beta-neutral"},
        "universe": "159 tradable instruments: 82 ETFs, 67 leveraged/inverse ETFs, 7 volatility ETPs, 3 spot crypto; "
                    "no single stocks or single-stock LETFs",
        "candidates_live_by_year": lib["candidates_live_by_year"],
        "files": {"net_daily": rel(L.CLEAN / "p2_library_net_d.parquet"),
                  "gross_daily": rel(L.CLEAN / "p2_library_gross_d.parquet"),
                  "meta": rel(L.CLEAN / "p2_library_meta.csv")}}

    # ------------------------------------------------------------------ primary
    pr = meta["primary"]
    inf = meta["inference"]
    dsr = inf["deflated_sharpe"]
    primary = {
        "config": pr["config"],
        "eval_period": [L.EVAL_START, L.EVAL_END],
        "sharpe_net": pr["sharpe"], "t_nw_net": pr["t_nw"], "sharpe_net_ci95_block_bootstrap": inf["primary_sharpe_net_ci95"],
        "p_boot_sharpe_net_le0": inf["primary_p_boot_sharpe_le0"],
        "sharpe_gross": pr["sharpe_gross"], "t_nw_gross": pr["t_nw_gross"],
        "sharpe_gross_ci95_block_bootstrap": inf["primary_sharpe_gross_ci95"],
        "mean_net_ann_pct": pr["mean_ann_pct"], "vol_ann_pct": pr["vol_ann_pct"], "max_dd_pct": pr["max_dd_pct"],
        "turnover_per_day": pr["turnover_per_day"], "turnover_per_year": pr["turnover_per_year"],
        "costs_paid_pct_per_year": pr["cost_pct_per_year"], "borrow_paid_pct_per_year": pr["borrow_pct_per_year"],
        "candidate_level_unnetted_cost_pct_per_year": pr["naive_cost_pct_per_year"],
        "sharpe_net_with_unnetted_costs": pr["sharpe_naive_cost"],
        "gross_exposure_mean": pr["gross_exposure_mean"],
        "by_period": pr["by_period"],
        "beta_to_spy": pr["beta_to_spy"], "corr_to_spy": pr["corr_to_spy"], "ff_alpha": pr.get("ff_alpha"),
        "selected_weight_share_by_family": pr["selected_weight_share_by_family"],
        "mean_overlap_with_previous_month": pr["mean_overlap_with_previous_month"],
        "most_selected": pr["most_selected"][:10],
        "percentile_vs_random_top10": meta["baselines"]["b_random_top10"]["primary_percentile"],
        "deflated_sharpe": {"over_504_configs": dsr["primary_n_configs"]["dsr"],
                            "over_n_eff_configs": dsr["primary_n_eff"]["dsr"], "n_eff_configs": dsr["n_eff_configs"],
                            "sr0_ann_504": dsr["primary_n_configs"]["sr0_ann"],
                            "sr0_ann_n_eff": dsr["primary_n_eff"]["sr0_ann"]},
        "robustness": {k: {"sharpe_net": v.get("sharpe"), "t_nw": v.get("t_nw"), "sharpe_gross": v.get("sharpe_gross"),
                           "cost_pct_per_year": v.get("cost_pct_per_year")}
                       for k, v in meta["robustness"].items()}}

    # ------------------------------------------------------------------ bootstrap of the k=10 cells (and ex-crypto)
    spy = md["base_d_spy_buy_hold"].to_numpy()
    b6040 = md["base_e_60_40_spy_ief"].to_numpy()
    ew = md["base_a_equal_weight_all"].to_numpy()
    cells = {}
    for W in L.WINDOWS:
        for H in (21, 63, 126):
            cells[f"W{W}_H{H}"] = gd[f"W{W}_k10_ivol_H{H}_noflip"].to_numpy()
            cells[f"W{W}_H{H}_ex_crypto"] = xd[f"xc_W{W}_k10_ivol_H{H}_noflip"].to_numpy()
    msk = ev & np.isfinite(spy) & np.isfinite(b6040) & np.isfinite(ew)
    for v in cells.values():
        msk &= np.isfinite(v)
    series = {"spy": spy[msk], "6040": b6040[msk], "ew": ew[msk]}
    series.update({k: v[msk] for k, v in cells.items()})
    bs = L.boot_sharpe_months(series, cal[msk], n_boot=N_BOOT, block=6)
    k10 = {}
    for k, v in cells.items():
        x = v[msk]
        s = L.sharpe(x)
        k10[k] = {"sharpe_net": s, "t_nw": L.nw_t(x), "ci95": L.ci(bs[k]),
                  "diff_vs_spy": s - L.sharpe(series["spy"]), "diff_vs_spy_ci95": L.ci(bs[k] - bs["spy"]),
                  "diff_vs_60_40": s - L.sharpe(series["6040"]), "diff_vs_60_40_ci95": L.ci(bs[k] - bs["6040"]),
                  "diff_vs_equal_weight_all": s - L.sharpe(series["ew"]),
                  "diff_vs_equal_weight_all_ci95": L.ci(bs[k] - bs["ew"])}

    # ------------------------------------------------------------------ factor alphas of key series
    gsum = meta["grid_summary"]
    best = gsum["argmax"]
    best_key = f"W{best['W']}_k{best['k']}_{best['weight']}_H{best['H']}_{'flip' if best['flip'] else 'noflip'}"
    fa_in = {"primary": md["primary_net"], "best_grid_cell_" + best_key: gd[best_key],
             "W1260_k10_ivol_H21_noflip": gd["W1260_k10_ivol_H21_noflip"],
             "W1260_k10_ivol_H21_noflip_ex_crypto": xd["xc_W1260_k10_ivol_H21_noflip"],
             "a_equal_weight_all": md["base_a_equal_weight_all"],
             "c_expanding_window_top10": md["base_c_expanding_window_top10"],
             "c2_expanding_window_top10_ex_crypto": md["base_c2_expanding_window_top10_ex_crypto"]}
    ff = {}
    for k, s in fa_in.items():
        s = s.loc[L.EVAL_START:L.EVAL_END].dropna()
        try:
            f = L.core.factor_alpha(s, "d")
            ff[k] = pick(f, ("alpha_ann", "alpha_t", "betas", "r2", "n", "model"))
            ff[k]["alpha_ann_pct"] = None if f.get("alpha_ann") is None else f["alpha_ann"] * 100
        except Exception as e:  # noqa: BLE001
            ff[k] = {"error": str(e)}

    # ------------------------------------------------------------------ grid
    grid_rows = []
    for g in meta["grid"]:
        row = pick(g, ("W", "k", "weight", "H", "flip", "sharpe", "t_nw", "sharpe_gross", "mean_ann_pct",
                       "vol_ann_pct", "max_dd_pct", "turnover_per_year", "cost_pct_per_year", "borrow_pct_per_year",
                       "mean_n_selected_eval"))
        row["k"] = str(row["k"])
        row["sharpe_net"] = row.pop("sharpe")
        for lab in ("2008_2016", "2017_2026", "design_pre2008"):
            row[f"sharpe_net_{lab}"] = g["by_period"].get(lab, {}).get("sharpe_net")
        grid_rows.append(row)
    gdf = pd.DataFrame(grid_rows)
    xdf = pd.DataFrame(meta["ex_crypto"]["configs"])
    xdf["k"] = xdf["k"].astype(str)
    allc = gdf[(gdf.weight == "ivol") & (~gdf.flip)][["W", "k", "H", "sharpe_net"]]
    cmp_ = xdf.merge(allc, on=["W", "k", "H"])
    grid = {
        "n_configs": len(gdf),
        "summary": {k: gsum[k] for k in ("frac_configs_net_sr_gt0", "median_net_sr", "max_net_sr", "argmax",
                                         "min_net_sr", "marginal")},
        "k10_ivol_noflip_by_W_H": k10,
        "deflated_sharpe_best_cell": {"config": dsr["best_config"], "dsr_504": dsr["best_n_configs"]["dsr"],
                                      "dsr_n_eff": dsr["best_n_eff"]["dsr"], "sharpe_ann": dsr["best_n_configs"]["sr_ann"]},
        "ex_crypto_subgrid": {
            "n_configs": len(xdf), "n_crypto_candidates_removed": meta["ex_crypto"]["n_crypto_candidates"],
            "frac_net_sr_gt0": float((xdf["sharpe"] > 0).mean()), "median_net_sr": float(xdf["sharpe"].median()),
            "median_net_sr_same_cells_with_crypto": float(cmp_["sharpe_net"].median()),
            "max_net_sr": float(xdf["sharpe"].max()),
            "argmax": xdf.loc[xdf["sharpe"].idxmax(), ["W", "k", "H"]].to_dict(),
            "mean_net_sr_by_W": {str(W): float(g["sharpe"].mean()) for W, g in xdf.groupby("W")},
            "mean_net_sr_by_W_with_crypto": {str(W): float(g["sharpe_net"].mean()) for W, g in cmp_.groupby("W")}},
        "configs": grid_rows}

    # ------------------------------------------------------------------ baselines
    base = {}
    for k, v in meta["baselines"].items():
        if k == "b_random_top10":
            base[k] = {kk: vv for kk, vv in v.items()}
            continue
        base[k] = pick(v, ("sharpe", "t_nw", "mean_ann_pct", "vol_ann_pct", "max_dd_pct", "sharpe_gross",
                           "turnover_per_year", "cost_pct_per_year"))
        base[k]["by_period_sharpe_net"] = {lab: d.get("sharpe_net") for lab, d in v.get("by_period", {}).items()}
    base["primary_minus_baseline_block_bootstrap"] = {
        k: pick(v, ("sharpe_primary", "sharpe_baseline", "diff", "diff_ci95", "p_boot_diff_le0"))
        for k, v in inf["difference_vs_baselines"].items()}
    base["factor_alphas_key_series"] = ff

    # ------------------------------------------------------------------ persistence
    kern = {}
    for W, d in per["persistence_kernel"].items():
        kern[W] = {}
        for lab, v in d.items():
            kern[W][lab] = {f"h{h}": {"ic_raw": v["mean_ic_raw"][h - 1], "t_raw": v["t_ic_raw"][h - 1],
                                      "ic_z": v["mean_ic_z"][h - 1], "t_z": v["t_ic_z"][h - 1]}
                            for h in (1, 2, 3, 6, 12, 18, 24)}
    persistence_kernel = {
        "what": "mean cross-sectional Spearman IC between trailing-W net Sharpe at month-end m and the net return in "
                "month m+h (raw, and standardised by trailing vol), NW t over formation months",
        "by_W": kern, "full_curves": rel(L.RESULTS / "P2_persistence.json")}

    disc = {}
    for W, d in per["discovery_event_time"].items():
        e = d["eval_2008_2026"]
        entry = {"n_events_eval": e["n_events"], "events_by_family": e["events_by_family"]}
        for unit in ("z", "z_excess", "raw_bp"):
            u = e[unit]
            entry[unit] = {
                "by_month": [pick(m, ("h", "mean", "t", "n")) | ({"sharpe_equiv_ann": m.get("sharpe_equiv_ann")}
                                                                 if unit == "z" else {})
                             for m in u["by_month"]],
                "persistence_time_months": u["persistence_time_months"],
                "first_nonpositive_month": u["first_nonpositive_month"],
                "half_life_months": u["half_life_months"],
                "half_life_at_fit_upper_bound": u.get("half_life_at_fit_upper_bound"),
                "cum_mean_months_1_12": u["cum_mean_months_1_12"], "cum_mean_months_13_24": u["cum_mean_months_13_24"]}
            if unit == "z":
                entry[unit].update(pick(u, ("persistence_time_boot_ci95", "persistence_time_boot_median",
                                            "first_nonpositive_boot_ci95", "month1_mean_boot_ci95")))
        entry["by_formation_period"] = {
            lab: {"n_events": d[lab]["n_events"],
                  "z_month1": pick(d[lab]["z"]["by_month"][0], ("mean", "t")),
                  "z_month3": pick(d[lab]["z"]["by_month"][2], ("mean", "t")),
                  "z_month12": pick(d[lab]["z"]["by_month"][11], ("mean", "t")),
                  "persistence_time_months": d[lab]["z"]["persistence_time_months"],
                  "persistence_time_boot_ci95": d[lab]["z"].get("persistence_time_boot_ci95")}
            for lab in ("2008_2016", "2017_2026", "design_pre2008")}
        disc[W] = entry
    topd = {}
    for W, d in per["top_decile"].items():
        e = d["eval_2008_2026"]
        topd[W] = {"z_month": {f"h{h}": pick(e["z"]["by_month"][h - 1], ("mean", "t")) for h in (1, 3, 6, 12, 24)},
                   "z_excess_month": {f"h{h}": pick(e["z_excess"]["by_month"][h - 1], ("mean", "t"))
                                      for h in (1, 3, 6, 12, 24)},
                   "persistence_time_months": e["z"]["persistence_time_months"],
                   "persistence_time_boot_ci95": e["z"].get("persistence_time_boot_ci95"),
                   "persistence_time_excess_months": e["z_excess"]["persistence_time_months"],
                   "by_formation_period": {lab: {"z_month1": pick(d[lab]["z"]["by_month"][0], ("mean", "t")),
                                                 "persistence_time_months": d[lab]["z"]["persistence_time_months"]}
                                           for lab in ("2008_2016", "2017_2026", "design_pre2008")}}
    book = {}
    for W, d in per["book_age_top10"].items():
        e = d["eval_2008_2026"]
        book[W] = {"by_month": [pick(m, ("h", "mean_bp", "t_nw", "sharpe_ann")) for m in e["by_month"][:12]],
                   "persistence_time_months": e["persistence_time_months"],
                   "by_formation_period": {lab: {"month1": pick(d[lab]["by_month"][0], ("mean_bp", "t_nw")),
                                                 "month12": pick(d[lab]["by_month"][11], ("mean_bp", "t_nw")),
                                                 "persistence_time_months": d[lab]["persistence_time_months"]}
                                           for lab in ("2008_2016", "2017_2026", "design_pre2008")}}
    rvo = {}
    for W, d in per["recent_vs_older_record"]["by_recent_window"].items():
        rvo[W] = {"older_window_days": d["older_window_days"]}
        for h in ("h1", "h3", "h6", "h12"):
            rvo[W][h] = {lab: {k: v for k, v in x.items()} for lab, x in d[h].items()}
    discovery_event_time = {
        "definition": "event = first month-end at which a candidate's trailing-W t-stat exceeds 2 after having been "
                      "below 1; post-event monthly net returns pooled over events, SE clustered by calendar month",
        "units": per["units"], "by_W": disc, "top_decile_by_W": topd, "book_age_top10_ivol_by_W": book,
        "recent_vs_older_record": {"what": per["recent_vs_older_record"]["what"], "by_recent_window": rvo}}

    # ------------------------------------------------------------------ n_variants
    nv = {"library_candidates": lib["n"],
          "meta_grid_configs": meta["n_variants"]["meta_grid_configs"],
          "meta_robustness_variants": meta["n_variants"]["robustness_variants_primary"],
          "meta_baselines": meta["n_variants"]["baselines"],
          "meta_baselines_ex_crypto": meta["n_variants"]["baselines_ex_crypto"],
          "meta_ex_crypto_subgrid_configs": meta["n_variants"]["ex_crypto_subgrid_configs"],
          "random_draws_baseline_b": meta["n_variants"]["random_draws_baseline_b"],
          "persistence_kernel": per["n_variants"]["kernel"], "persistence_discovery": per["n_variants"]["discovery"],
          "persistence_top_decile": per["n_variants"]["top_decile"],
          "persistence_book_age": per["n_variants"]["book_age"],
          "persistence_recent_vs_older": per["n_variants"]["recent_vs_older"]}
    nv["total"] = int(sum(nv.values()))
    nv["meta_selection_rules_tried"] = (nv["meta_grid_configs"] + nv["meta_robustness_variants"] +
                                        nv["meta_baselines"] + nv["meta_baselines_ex_crypto"] +
                                        nv["meta_ex_crypto_subgrid_configs"])

    pt = per["persistence_time_months"]
    bk126 = {lab: {"month1": per["book_age_top10"]["126"][lab]["by_month"][0],
                   "month12": per["book_age_top10"]["126"][lab]["by_month"][11],
                   "persistence_time_months": per["book_age_top10"]["126"][lab]["persistence_time_months"]}
             for lab in ("2008_2016", "2017_2026", "design_pre2008")}
    d126 = per["discovery_event_time"]["126"]["eval_2008_2026"]
    r126 = per["recent_vs_older_record"]["by_recent_window"]["126"]
    notes = [
        "Walk-forward: at each month-end the trailing-W net Sharpe of every library candidate is computed from net "
        "returns realised through that day; the selected book earns from the next day.  Candidates keep their own "
        "1-day implementation lag, so no position depends on the selection day's close.",
        "Meta-level costs are charged on instrument-level netted positions (offsetting candidates net out); the "
        "un-netted candidate-level cost is reported as well.  HIGH shared-table costs are primary; 2x HIGH and LOW "
        "are reported.",
        "Pre-registered primary (W=126 days, H=21 days, top-10, inverse-vol, no flip) is reported first; the 504-cell "
        "grid, deflated Sharpe ratios and block-bootstrap differences vs baselines follow.",
        f"Primary: net Sharpe {pr['sharpe']:.2f} (t {pr['t_nw']:.2f}, 95% CI {inf['primary_sharpe_net_ci95'][0]:.2f} "
        f"to {inf['primary_sharpe_net_ci95'][1]:.2f}), gross {pr['sharpe_gross']:.2f}; costs "
        f"{pr['cost_pct_per_year']:.2f}%/yr and borrow {pr['borrow_pct_per_year']:.2f}%/yr at "
        f"{pr['turnover_per_year']:.0f}x turnover a year.",
        f"Persistence time (first month after discovery not significantly positive) = {pt['primary_W126_z']} "
        f"(bootstrap CI {pt['boot_ci95']}), i.e. no significant continuation even in month 1; month-1 mean z "
        f"{d126['z']['by_month'][0]['mean']:.3f} (t {d126['z']['by_month'][0]['t']:.2f}).  The same holds for every "
        f"W from 21 to 1,260 days, for the top decile and for the top-10 book, in 2008-2016 and 2017-2026 (only "
        f"exceptions: the W=756 and W=1260 top-10 books in 2008-2016, 5 and 3 months).",
        f"Before 2008 (design period, small library) it was different: the W=126 top-10 book earned "
        f"{bk126['design_pre2008']['month1']['mean_bp']:.0f} bp in month 1 (t "
        f"{bk126['design_pre2008']['month1']['t_nw']:.1f}) and still {bk126['design_pre2008']['month12']['mean_bp']:.0f} "
        f"bp in month 12 (persistence time {bk126['design_pre2008']['persistence_time_months']}, i.e. beyond 24 months), "
        f"and the primary rule's net Sharpe was {pr['by_period']['design_pre2008']['sharpe_net']:.2f}.  After 2008 this "
        "vanished (month 1: "
        f"{bk126['2008_2016']['month1']['mean_bp']:.0f} bp, t {bk126['2008_2016']['month1']['t_nw']:.1f} in 2008-2016; "
        f"{bk126['2017_2026']['month1']['mean_bp']:.0f} bp, t {bk126['2017_2026']['month1']['t_nw']:.1f} in 2017-2026): "
        "consistent with simple ETF rules being arbitraged away, and partly with stale early ETF prices.  Newly "
        "discovered strategies (the event measure) did not continue even before 2008.",
        "Relative to the average eligible candidate, discovered strategies do better for months (z_excess "
        f"persistence {pt['by_W_excess']['126']} months at W=126; top-decile excess about 0.12-0.16 z per month, "
        "flat through month 24), because the average candidate loses money after costs: the ranking identifies "
        "persistently cheaper or premium-earning rules, not a transient edge.",
        f"Recent vs older record (W=126): the recent 6-month Sharpe adds to the older 4.5-year record (slope "
        f"{r126['h1']['eval_2008_2026']['recent_given_older']['mean']:.3f} z per rank-sd, t "
        f"{r126['h1']['eval_2008_2026']['recent_given_older']['t_nw']:.1f}) but the slope does not decay from h=1 "
        f"({r126['h1']['eval_2008_2026']['recent_given_older']['mean']:.3f}) to h=12 "
        f"({r126['h12']['eval_2008_2026']['recent_given_older']['mean']:.3f}): the information is long-lived, "
        "not a local edge that fades within months.",
        "Longer look-back windows are better, not worse: mean net Sharpe across grid cells rises from "
        f"{gsum['marginal']['W']['21']['mean_sharpe_net']:.2f} (W=21) to "
        f"{gsum['marginal']['W']['1260']['mean_sharpe_net']:.2f} (W=1260), the opposite of what short-lived local "
        "alpha predicts."]
    caveats = [
        "The literal shared cost table puts many liquid ETFs (EEM, EFA, IEF, LQD, SHY, MDY, EWJ, VNQ), all volatility "
        "ETPs and crypto at the 10 bp HIGH default; this is conservative for those instruments.  The LOW-cost primary "
        f"is {meta['robustness']['cost_low']['sharpe']:.2f}.",
        "Survivorship and hindsight in the instrument list: today's ETFs, LETFs and crypto.  Long-window and "
        "expanding selections lean on crypto trend (crypto about 0.2-0.5 of picks at W=756-1260 and expanding, "
        "about 0.06 in the primary); the ex-crypto sub-grid is reported.",
        "Open-based gap fades (F4) were strong before about 2010 and negative after; part of the early edge may be "
        "stale or noisy opening prints despite the OPENA mask.",
        "The design period (before 2008) has a smaller library (fewer than 2,150 live candidates) and stale early ETF "
        "prices, so its higher Sharpe ratios are not comparable.",
        "The meta portfolio is constant-mix within each holding month (candidate weights fixed, positions drift "
        "inside candidates with a 20% band).",
        "Borrow for spot crypto shorts is assumed at 5%/yr; the FOMC date file lacks the unscheduled March 2020 cuts; "
        "VIX closes at 16:15 (matters only for the same-close version).",
        "Single stocks are excluded by design.  The same-close version is not an upper bound at the meta level "
        f"(net {meta['robustness']['same_close_upper_bound']['sharpe']:.2f}) because the trailing ranking changes too.",
        f"Deflated Sharpe uses N = 504 configurations and the grid's effective number {dsr['n_eff_configs']:.1f}; the "
        "latter probably understates the true number of trials.",
        "The flat rank IC across horizons reflects permanent cross-sectional differences (costs, risk premia), not "
        "local alpha; it cannot be harvested as a stand-alone return because the best-ranked candidates only break "
        "even after costs."]

    res = {"what": "P2: monthly re-discovery of simple strategies on tradable instruments (the 'local alpha' plan)",
           "library": library, "n_variants": nv, "primary": primary, "grid": grid, "baselines": base,
           "persistence_kernel": persistence_kernel, "discovery_event_time": discovery_event_time,
           "persistence_time_months": pt, "notes": notes, "caveats": caveats,
           "sources": {k: rel(L.RESULTS / f"{k}.json") for k in ("P2_library", "P2_meta", "P2_persistence")},
           "runtime_s": time.time() - T0}
    p = L.save_json(res, NAME)
    print(f"saved {p} in {time.time() - T0:.1f}s")


if __name__ == "__main__":
    main()
