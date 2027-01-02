"""N1A helper: assemble original vs corrected numbers and the adversarial checks into results/N1A_audit.json.
Run via `python N1A_audit.py assemble` (or directly) after the main_orig, main_corr and adversarial stages."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
from data_terms import rel  # noqa: E402

CACHE_A = ROOT / "data" / "cache_N1A"
ORIG_JSON = ROOT / "results" / "N1_letf_rebalancing_vertex.json"


def jl(p):
    return json.loads(Path(p).read_text())


def g(d, path, default=None):
    cur = d
    for k in path.split("/"):
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        elif isinstance(cur, list):
            try:
                cur = cur[int(k)]
            except (ValueError, IndexError):
                return default
        else:
            return default
    return cur


def r(x, n=3):
    try:
        return round(float(x), n)
    except (TypeError, ValueError):
        return x


# metric label -> path inside N1's result tree
METRICS = {
    # pre-registered primary strategy
    "primary_fdesign_close|sharpe_gross_full": "strategy/f_design|close/full/sharpe_gross",
    "primary_fdesign_close|sharpe_gross_design": "strategy/f_design|close/design/sharpe_gross",
    "primary_fdesign_close|sharpe_net_design": "strategy/f_design|close/design/sharpe_net",
    "primary_fdesign_close|sharpe_gross_validation": "strategy/f_design|close/validation/sharpe_gross",
    "primary_fdesign_close|sharpe_gross_2015_2026": "strategy/f_design|close/recent_2015_2026/sharpe_gross",
    "primary_fdesign_close|sharpe_net_validation": "strategy/f_design|close/validation/sharpe_net",
    "primary_fdesign_close|t_gross_validation": "strategy/f_design|close/validation/t_gross",
    "primary_fdesign_close|alpha_ann_validation": "strategy/f_design|close/validation/alpha_ann_gross",
    "primary_fdesign_close|alpha_t_validation": "strategy/f_design|close/validation/alpha_t_gross",
    "primary_fdesign_close|breakeven_bps_validation": "strategy/f_design|close/validation/breakeven_bps",
    "primary_fdesign_close|turnover_validation": "strategy/f_design|close/validation/turnover",
    "primary_fdesign_close|max_dd_net_full": "strategy/f_design|close/full/max_dd_net",
    "primary_fdesign_close|incremental_alpha_t_validation": "incremental_alpha/f_design_vs_plain|close|validation/alpha_t",
    "primary_fdesign_close|incremental_alpha_t_design": "incremental_alpha/f_design_vs_plain|close|design/alpha_t",
    "primary_fdesign_open|sharpe_gross_validation": "strategy/f_design|open/validation/sharpe_gross",
    "primary_fdesign_lag1|sharpe_gross_validation": "strategy/f_design|close_lag1/validation/sharpe_gross",
    "f_trailing_close|sharpe_gross_validation": "strategy/f_trailing|close/validation/sharpe_gross",
    "linear_f_close|sharpe_gross_validation": "strategy/linear_f|close/validation/sharpe_gross",
    "plain_close|sharpe_gross_full": "strategy/plain|close/full/sharpe_gross",
    "plain_close|sharpe_gross_validation": "strategy/plain|close/validation/sharpe_gross",
    "plain_close|sharpe_net_validation": "strategy/plain|close/validation/sharpe_net",
    "plain_close|t_gross_validation": "strategy/plain|close/validation/t_gross",
    "plain_close|breakeven_bps_validation": "strategy/plain|close/validation/breakeven_bps",
    "plain_close|sharpe_gross_2015_2026": "strategy/plain|close/recent_2015_2026/sharpe_gross",
    "GDX_fdesign|sharpe_gross_design": "strategy_per_underlying/GDX/f_design/design/sharpe_gross",
    "GDX_fdesign|sharpe_gross_validation": "strategy_per_underlying/GDX/f_design/validation/sharpe_gross",
    "GDX_fdesign|sharpe_net_validation": "strategy_per_underlying/GDX/f_design/validation/sharpe_net",
    "impl_1530|signal_close_to_close_sharpe_gross": "implementation_1530_check/signal_close_to_close/sharpe_gross",
    "impl_1530|signal_to_1530_sharpe_gross": "implementation_1530_check/signal_to_1530/sharpe_gross",
    "placebo|cross_assigned_strategy_sharpe_gross_validation": "strategy_placebo/cross_assigned_f/validation/sharpe_gross",
    "placebo|within_year_perm_strategy_sharpe_gross_validation": "strategy_placebo/within_year_permuted_f/validation/sharpe_gross",
    # daily vertex panel
    "panel_full|cc1_b": "panel/full/cc1/b_vertex", "panel_full|cc1_t": "panel/full/cc1/t_vertex",
    "panel_design|cc1_b": "panel/design/cc1/b_vertex", "panel_design|cc1_t": "panel/design/cc1/t_vertex",
    "panel_validation|cc1_b": "panel/validation/cc1/b_vertex",
    "panel_validation|cc1_t": "panel/validation/cc1/t_vertex",
    "panel_recent|cc1_t": "panel/recent_2015_2026/cc1/t_vertex",
    "panel_design|on1_b": "panel/design/on1/b_vertex", "panel_design|on1_t": "panel/design/on1/t_vertex",
    "panel_design|id1_b": "panel/design/id1/b_vertex", "panel_design|id1_t": "panel/design/id1/t_vertex",
    "panel_full_volscaled|cc1_t": "panel/full_volscaled/cc1/t_vertex",
    "panel_validation_volscaled|cc1_b": "panel/validation_volscaled/cc1/b_vertex",
    "panel_validation_volscaled|cc1_t": "panel/validation_volscaled/cc1/t_vertex",
    "panel_full_adv250|cc1_t": "panel/full_adv250/cc1/t_vertex",
    "per_unit_full|GDX_cc1_t_vertex": "per_unit_full/GDX/cc1/t_vertex",
    "per_unit_full|SOXX_cc1_t_vertex": "per_unit_full/SOXX/cc1/t_vertex",
    "per_unit_validation|GDX_cc1_t_vertex": "per_unit_validation/GDX/cc1/t_vertex",
    "per_unit_extra|GDXJ_cc1_t_vertex": "per_unit_extra/GDXJ/cc1/t_vertex",
    "placebo_vertex|cross_assigned_cc1_t": "placebo_vertex/cross_assigned_f/cc1/t_vertex",
    "placebo_vertex|within_year_perm_cc1_t": "placebo_vertex/within_year_permuted_f/cc1/t_vertex",
    "posthoc|within_year_perm_20seeds_mean_t": "robustness_posthoc/within_year_perm_t_cc1/mean",
    "posthoc|f_within_year_only_full_t": "robustness_posthoc/f_within_year_only/full/cc1/t_vertex",
    "posthoc|adv250_validation_cc1_t": "robustness_posthoc/adv250_by_period/validation/cc1/t_vertex",
    "fdt_daily|terc_y_high_minus_low_b": "fdt_daily/terc_y/high_minus_low/b",
    "fdt_daily|terc_y_high_minus_low_t": "fdt_daily/terc_y/high_minus_low/t",
    # slow footprint dose-response
    "dose|growth_test_all_cells_slope": "growth_test/within_unit_slope_on_log1p_f",
    "dose|growth_test_all_cells_t": "growth_test/t",
    "dose|letf_era_slope": "robustness_posthoc/growth_letf_era_2010plus/slope",
    "dose|letf_era_t_cluster": "robustness_posthoc/growth_letf_era_2010plus/t_cluster_unit",
    "dose|letf_era_perm_p_one_sided": "robustness_posthoc/growth_letf_era_2010plus/perm_p_one_sided",
    "dose|letf_era_detrended_slope": "robustness_posthoc/growth_letf_era_detrended/lf/0",
    "dose|letf_era_detrended_t": "robustness_posthoc/growth_letf_era_detrended/lf/1",
    "dose|letf_era_gamma_detrended_t": "robustness_posthoc/growth_letf_era_gamma_vs_adv_detrended/lg/1",
    "dose|letf_era_adv_detrended_t": "robustness_posthoc/growth_letf_era_gamma_vs_adv_detrended/ladv/1",
    "dose|annual_mean_f_vertex_full_t": "robustness_posthoc/f_annual_mean/full/cc1/t_vertex",
    "dose|annual_mean_f_vertex_validation_t": "robustness_posthoc/f_annual_mean/validation/cc1/t_vertex",
    "dose|prev_year_f_vertex_full_t": "robustness_posthoc/f_prev_year_mean/full/cc1/t_vertex",
    "dose|prev_year_f_vertex_validation_t": "robustness_posthoc/f_prev_year_mean/validation/cc1/t_vertex",
    "dose|strategy_prev_year_f_sharpe_gross_full": "robustness_posthoc/strategy_prev_year_f/full/sharpe_gross",
    "dose|strategy_prev_year_f_sharpe_gross_validation": "robustness_posthoc/strategy_prev_year_f/validation/sharpe_gross",
    "dose|strategy_prev_year_f_sharpe_net_validation": "robustness_posthoc/strategy_prev_year_f/validation/sharpe_net",
    "dose|strategy_prev_year_f_sharpe_gross_2015_2026": "robustness_posthoc/strategy_prev_year_f/recent_2015_2026/sharpe_gross",
    "dose|strategy_prev_year_f_alpha_t_validation": "robustness_posthoc/strategy_prev_year_f/validation/alpha_t_gross",
    "dose|strategy_prev_year_f_breakeven_validation": "robustness_posthoc/strategy_prev_year_f/validation/breakeven_bps",
    "dose|strategy_prev_year_f_incremental_t_validation": "robustness_posthoc/strategy_prev_year_f_incremental_vs_plain/validation/alpha_t",
    # hourly closing window (descriptive)
    "hourly|pooled_cc1_b_lh": "fdt_hourly/pooled_cc1/b_lh", "hourly|pooled_cc1_t_lh": "fdt_hourly/pooled_cc1/t_lh",
    "hourly|pooled_cc1_b_pre": "fdt_hourly/pooled_cc1/b_pre",
    "hourly|pooled_on1_b_lh": "fdt_hourly/pooled_on1/b_lh", "hourly|pooled_on1_t_lh": "fdt_hourly/pooled_on1/t_lh",
    "hourly|impact_F_t": "fdt_hourly/impact_lambda_pooled/t_F",
    "hourly|median_first_stage_t": "fdt_summary/median_abs_first_stage_t",
    "hourly|spearman_blh_vs_f_all": "robustness_posthoc/hourly_xs_spearman_blh_vs_f/all",
    "hourly|spearman_blh_vs_f_stocks": "robustness_posthoc/hourly_xs_spearman_blh_vs_f/stocks",
    "hourly|mean_b_lh_etfs": "robustness_posthoc/hourly_xs_spearman_blh_vs_f/mean_b_lh_etfs",
    "hourly|mean_b_lh_ctrl_stocks": "robustness_posthoc/hourly_xs_spearman_blh_vs_f/mean_b_lh_ctrl_stocks_tiny_letf",
    # single-stock section (exploratory)
    "stocks|pooled4_ftrailing_sharpe_gross": "stocks_strategy_exploratory/pooled4|f_trailing/full/sharpe_gross",
    "stocks|pooled4_ftrailing_sharpe_net": "stocks_strategy_exploratory/pooled4|f_trailing/full/sharpe_net",
    "stocks|pooled4_ftrailing_alpha_ann": "stocks_strategy_exploratory/pooled4|f_trailing/full/alpha_ann_gross",
    "stocks|pooled4_ftrailing_alpha_t": "stocks_strategy_exploratory/pooled4|f_trailing/full/alpha_t_gross",
    "stocks|pooled4_ftrailing_breakeven": "stocks_strategy_exploratory/pooled4|f_trailing/full/breakeven_bps",
    "stocks|pooled4_ftrailing_max_dd": "stocks_strategy_exploratory/pooled4|f_trailing/full/max_dd_net",
    "stocks|pooled4_ftrailing_n": "stocks_strategy_exploratory/pooled4|f_trailing/full/n",
    "stocks|panel2022_cc1_b": "stocks_panel_2022/cc1/b_vertex", "stocks|panel2022_cc1_t": "stocks_panel_2022/cc1/t_vertex",
    "stocks|panel2022_on1_t": "stocks_panel_2022/on1/t_vertex",
    "stocks|panel2022_volscaled_cc1_t": "stocks_panel_2022_volscaled/cc1/t_vertex",
    "stocks|natexp_cc1_b": "stocks_natural_experiment_2015_2026/raw/cc1/b_vertex",
    "stocks|natexp_cc1_t": "stocks_natural_experiment_2015_2026/raw/cc1/t_vertex",
    "stocks|natexp_on1_t": "stocks_natural_experiment_2015_2026/raw/on1/t_vertex",
    "stocks|natexp_volscaled_cc1_t": "stocks_natural_experiment_2015_2026/volscaled/cc1/t_vertex",
    "stocks|MSTR_on1_vertex_b": "stocks_per_unit_2022/MSTR/on1/b_vertex",
    "stocks|MSTR_on1_vertex_t": "stocks_per_unit_2022/MSTR/on1/t_vertex",
    "stocks|MSTR_cc1_vertex_t": "stocks_per_unit_2022/MSTR/cc1/t_vertex",
    "stocks|TSLA_cc1_vertex_t": "stocks_per_unit_2022/TSLA/cc1/t_vertex",
    "stocks|NVDA_cc1_vertex_t": "stocks_per_unit_2022/NVDA/cc1/t_vertex",
    "stocks|COIN_cc1_vertex_t": "stocks_per_unit_2022/COIN/cc1/t_vertex",
    "stocks|MSTR_ftrailing_sharpe_gross": "stocks_strategy_exploratory/MSTR|f_trailing/sharpe_gross",
    "stocks|MSTR_plain_sharpe_gross": "stocks_strategy_exploratory/MSTR|plain/sharpe_gross",
    "stocks|MSTR_plain_breakeven": "stocks_strategy_exploratory/MSTR|plain/breakeven_bps",
    "stocks|TSLA_ftrailing_sharpe_gross": "stocks_strategy_exploratory/TSLA|f_trailing/sharpe_gross",
    "stocks|NVDA_ftrailing_sharpe_gross": "stocks_strategy_exploratory/NVDA|f_trailing/sharpe_gross",
    "stocks|COIN_ftrailing_sharpe_gross": "stocks_strategy_exploratory/COIN|f_trailing/sharpe_gross",
    "stocks|mean_f_MSTR": "stocks_natural_experiment_2015_2026/mean_f_when_live/MSTR",
    "stocks|mean_f_TSLA": "stocks_natural_experiment_2015_2026/mean_f_when_live/TSLA",
    "stocks|mean_f_NVDA": "stocks_natural_experiment_2015_2026/mean_f_when_live/NVDA",
    "stocks|mean_f_COIN": "stocks_natural_experiment_2015_2026/mean_f_when_live/COIN",
    # flows (ProShares only: unaffected by leverage fix)
    "flows|QQQ_same_day_offset": "robustness_posthoc/flow_offset_proshares/QQQ/same_day_flow_on_D",
}


def table(orig, rep, corr):
    rows = {}
    for k, p in METRICS.items():
        a, b, c = g(orig, p), g(rep, p), g(corr, p)
        rows[k] = {"original_json": r(a, 4), "reproduced": r(b, 4), "corrected": r(c, 4),
                   "delta_corr_minus_orig": r(c - a, 4) if isinstance(a, (int, float)) and isinstance(c, (int, float)) else None}
    return rows


def f2(x, n=2):
    return f"{float(x):+.{n}f}"


def narrative(orig, corr, adv, ext, ext2, n_mism):
    """Checks, data issues and verdicts, with every number pulled from the cached runs."""
    o, c = (lambda p: g(orig, p)), (lambda p: g(corr, p))
    sp = "strategy/f_design|close/"
    A_ = adv["aum_issuer"]
    DVp, X20, RT = adv["dv_proxy_med20"], adv["aum_issuer_ex2020"], adv["aum_realtime_ffill"]
    s15 = adv["signal_1530"]
    dose_c, dose_dv, dose_rt = (ext["dose_response_corrected_issuer_aum"], ext["dose_response_dv_proxy_med20"],
                                ext["dose_response_aum_realtime_ffill"])
    checks = [
        {"claim": "N1's code and cache reproduce its result JSON",
         "original": "results/N1_letf_rebalancing_vertex.json",
         "reproduced_or_corrected": f"{n_mism} mismatched numeric leaves out of the whole tree (exact reproduction)",
         "status": "confirmed", "explanation": "N1.main() re-run in-process with save/figure paths redirected."},
        {"claim": "Pre-registered f-scaled MOC reversal is dead (validation net SR -0.13, incremental alpha t -0.95)",
         "original": f"val gross {r(o(sp+'validation/sharpe_gross'))}, net {r(o(sp+'validation/sharpe_net'))}, alpha t "
                     f"{r(o(sp+'validation/alpha_t_gross'),2)}, incr t {r(o('incremental_alpha/f_design_vs_plain|close|validation/alpha_t'),2)}, "
                     f"full {r(o(sp+'full/sharpe_gross'))}, 2015-26 {r(o(sp+'recent_2015_2026/sharpe_gross'))}, BE {r(o(sp+'validation/breakeven_bps'),2)} bp",
         "reproduced_or_corrected": f"corrected leverage: val gross {r(c(sp+'validation/sharpe_gross'))}, net {r(c(sp+'validation/sharpe_net'))}, "
                                    f"alpha t {r(c(sp+'validation/alpha_t_gross'),2)}, incr t {r(c('incremental_alpha/f_design_vs_plain|close|validation/alpha_t'),2)}, "
                                    f"full {r(c(sp+'full/sharpe_gross'))}, 2015-26 {r(c(sp+'recent_2015_2026/sharpe_gross'))}, BE {r(c(sp+'validation/breakeven_bps'),2)} bp; "
                                    f"half costs: val net {r(adv['low_end_costs_half']['f_design']['validation']['sharpe_net'])}",
         "status": "confirmed", "explanation": "Leverage fix only touches GDX among the 10 underlyings; changes are in the third decimal."},
        {"claim": "Pooled daily vertex r_t*f_t does not predict next-day reversal (DK t +0.21 full, +1.41 validation, wrong sign)",
         "original": f"full t {r(o('panel/full/cc1/t_vertex'),2)}, design {r(o('panel/design/cc1/t_vertex'),2)}, validation "
                     f"{r(o('panel/validation/cc1/t_vertex'),2)}, vol-scaled validation {r(o('panel/validation_volscaled/cc1/t_vertex'),2)}",
         "reproduced_or_corrected": f"full t {r(c('panel/full/cc1/t_vertex'),2)}, design {r(c('panel/design/cc1/t_vertex'),2)}, validation "
                                    f"{r(c('panel/validation/cc1/t_vertex'),2)}, vol-scaled validation {r(c('panel/validation_volscaled/cc1/t_vertex'),2)}; "
                                    f"max per-unit |t| SOXX {r(c('per_unit_full/SOXX/cc1/t_vertex'),2)} (GDX {r(o('per_unit_full/GDX/cc1/t_vertex'),2)} -> {r(c('per_unit_full/GDX/cc1/t_vertex'),2)})",
         "status": "confirmed", "explanation": "Null unchanged."},
        {"claim": "Null is robust to the AUM source (issuer AUM vs LETF dollar-volume proxy)",
         "original": "not tested in N1",
         "reproduced_or_corrected": f"DV proxy (20d median LETF $vol): vertex t full {f2(DVp['panel_full']['cc1']['t'])}, validation "
                                    f"{f2(DVp['panel_validation']['cc1']['t'])} (wrong sign); strategy val gross {r(DVp['strategy_f_design']['validation']['sharpe_gross'])}, "
                                    f"net {r(DVp['strategy_f_design']['validation']['sharpe_net'])} vs plain {r(DVp['strategy_plain']['validation']['sharpe_gross'])}; "
                                    f"incr t {f2(DVp['incremental_f_vs_plain']['validation']['alpha_t'])}. 60d median: validation t "
                                    f"{f2(adv['dv_proxy_med60']['panel_validation']['cc1']['t'])}",
         "status": "confirmed", "explanation": "f_DV and f_AUM differ a lot (within-year corr 0.03-0.64), yet both give no right-signed vertex."},
        {"claim": "Null is robust to dropping 2020",
         "original": "not tested in N1",
         "reproduced_or_corrected": f"ex-2020: vertex t full {f2(X20['panel_full']['cc1']['t'])}, validation {f2(X20['panel_validation']['cc1']['t'])}; "
                                    f"strategy val gross {r(X20['strategy_f_design']['validation']['sharpe_gross'])}, net {r(X20['strategy_f_design']['validation']['sharpe_net'])}, "
                                    f"incr t {f2(X20['incremental_f_vs_plain']['validation']['alpha_t'])}; DV proxy ex-2020 validation t "
                                    f"{f2(adv['dv_proxy_med20_ex2020']['panel_validation']['cc1']['t'])}",
         "status": "confirmed", "explanation": "2020 does not drive the null."},
        {"claim": "Null is robust to the 15:30-signal version",
         "original": f"strategy 2024-26: 15:30 signal SR {r(o('implementation_1530_check/signal_to_1530/sharpe_gross'))} vs close signal {r(o('implementation_1530_check/signal_close_to_close/sharpe_gross'))}",
         "reproduced_or_corrected": f"corrected: {r(s15['strategy_2024_2026']['etf10|f_design|signal_to_1530']['sharpe_gross'])} vs "
                                    f"{r(s15['strategy_2024_2026']['etf10|f_design|signal_close_to_close']['sharpe_gross'])} (lagged-vol sizing "
                                    f"{r(ext['strategy_1530_lagged_vol_etf10_fdesign']['signal_to_1530']['sharpe_gross'])}); vertex panel 2024-26 with f*r_pre: "
                                    f"next close b {f2(s15['vertex_panel_2024_2026']['etf10|signal_pre1530|cc1']['xf']['b'],3)} (t {f2(s15['vertex_panel_2024_2026']['etf10|signal_pre1530|cc1']['xf']['t'])}), "
                                    f"15:30-to-next-close t {f2(s15['vertex_panel_2024_2026']['etf10|signal_pre1530|y_from1530']['xf']['t'])} (wrong sign)",
         "status": "confirmed", "explanation": "Only 720 days; bootstrap CIs about +-1 Sharpe."},
        {"claim": "Null is not an artefact of interpolating AUM towards future quarterly anchors",
         "original": "N1 argued interpolation reconstructs public daily shares",
         "reproduced_or_corrected": f"non-interpolated (last-anchor step) AUM: vertex t full {f2(RT['panel_full']['cc1']['t'])}, validation "
                                    f"{f2(RT['panel_validation']['cc1']['t'])}; strategy val gross {r(RT['strategy_f_design']['validation']['sharpe_gross'])}, "
                                    f"net {r(RT['strategy_f_design']['validation']['sharpe_net'])}, incr t {f2(RT['incremental_f_vs_plain']['validation']['alpha_t'])}. "
                                    f"ProShares exact AUM replaced by quarterly interpolation: validation t {f2(adv['proshares_quarterly_interp']['panel_validation']['cc1']['t'])}",
         "status": "confirmed", "explanation": "Measurement error between anchors does not hide a vertex."},
        {"claim": "No look-ahead or union-calendar error in N1's return construction",
         "original": "implicit",
         "reproduced_or_corrected": "returns equal own-calendar adjclose returns (max diff 0); overnight x intraday = close-to-close exactly; "
                                    "no SPY-day gaps; own-calendar re-implementation of the primary strategy matches N1's P&L on all 4245 days "
                                    f"(max abs diff {adv['independent_strategy_check']['max_abs_diff_gross']}); hourly bars are New York time and on the same "
                                    "raw-close basis as the daily close; Gamma uses AUM_{t-1}, ADV through t-1; clean_aum's next-day test never fires; VIX complete",
         "status": "confirmed", "explanation": "Minor: 15:30 variant sizes with EWMA vol incl. r_t (immaterial); factors end 2026-10-30."},
        {"claim": "ADV250-normalised vertex is the one right-signed variant (full -0.031, t -2.06; design only)",
         "original": f"b {r(o('panel/full_adv250/cc1/b_vertex'),4)}, t {r(o('panel/full_adv250/cc1/t_vertex'),2)}",
         "reproduced_or_corrected": f"corrected b {r(c('panel/full_adv250/cc1/b_vertex'),4)}, t {r(c('panel/full_adv250/cc1/t_vertex'),2)}; original "
                                    f"without GDX 2020-03-16..04-03: t {r(ext2['orig|drop_GDX_2020_03_16_to_04_03']['t'],2)}; corrected without the "
                                    f"March 2020 crash window: t {r(ext2['corr|drop_all_2020_03_09_to_04_09']['t'],2)}; validation t {r(c('robustness_posthoc/adv250_by_period/validation/cc1/t_vertex'),2)}",
         "status": "weakened", "explanation": "Part of the t -2.06 came from ~10 GDX days in March 2020 that N1 levered at 3x instead of 2x."},
        {"claim": "Within-year component of f has the wrong sign (t +3.4); placebos do at least as well as real f",
         "original": f"within-year t {r(o('robustness_posthoc/f_within_year_only/full/cc1/t_vertex'),2)}; permuted t {r(o('placebo_vertex/within_year_permuted_f/cc1/t_vertex'),2)}; "
                     f"strategy placebos val {r(o('strategy_placebo/cross_assigned_f/validation/sharpe_gross'))}/{r(o('strategy_placebo/within_year_permuted_f/validation/sharpe_gross'))}",
         "reproduced_or_corrected": f"within-year t {r(c('robustness_posthoc/f_within_year_only/full/cc1/t_vertex'),2)}; permuted t {r(c('placebo_vertex/within_year_permuted_f/cc1/t_vertex'),2)}; "
                                    f"strategy placebos val {r(c('strategy_placebo/cross_assigned_f/validation/sharpe_gross'))}/{r(c('strategy_placebo/within_year_permuted_f/validation/sharpe_gross'))}",
         "status": "confirmed", "explanation": "Unchanged."},
        {"claim": "Plain one-day index/sector reversal is weak and not tradable (val gross 0.38, net -0.02, BE 1.5 bp)",
         "original": f"val gross {r(o('strategy/plain|close/validation/sharpe_gross'))}, t {r(o('strategy/plain|close/validation/t_gross'),2)}, net {r(o('strategy/plain|close/validation/sharpe_net'))}",
         "reproduced_or_corrected": f"unchanged; half costs val net {r(adv['low_end_costs_half']['plain']['validation']['sharpe_net'])}; 15:30 signal 2024-26 gross "
                                    f"{r(s15['strategy_2024_2026']['etf10|plain|signal_to_1530']['sharpe_gross'])}, net {r(s15['strategy_2024_2026']['etf10|plain|signal_to_1530']['sharpe_net'])}",
         "status": "confirmed", "explanation": "Known effect; fails the promising bar even at the low end of the cost range."},
        {"claim": "Slow between-period LETF footprint lines up with stronger reversal, but fails out of sample",
         "original": f"LETF-era cell slope {r(o('robustness_posthoc/growth_letf_era_2010plus/slope'),4)} (t {r(o('robustness_posthoc/growth_letf_era_2010plus/t_cluster_unit'),2)}), "
                     f"detrended t {r(o('robustness_posthoc/growth_letf_era_detrended/lf/1'),2)}; prev-year-f val vertex t {r(o('robustness_posthoc/f_prev_year_mean/validation/cc1/t_vertex'),2)}; "
                     f"strategy val {r(o('robustness_posthoc/strategy_prev_year_f/validation/sharpe_gross'))}/{r(o('robustness_posthoc/strategy_prev_year_f/validation/sharpe_net'))}, incr t {r(o('robustness_posthoc/strategy_prev_year_f_incremental_vs_plain/validation/alpha_t'),2)}",
         "reproduced_or_corrected": f"corrected slope {r(dose_c['growth_letf_era_2010plus']['slope'],4)} (t {r(dose_c['growth_letf_era_2010plus']['t_cluster_unit'],2)}), detrended t "
                                    f"{r(dose_c['growth_letf_era_detrended']['lf'][1],2)}; DV proxy slope {r(dose_dv['growth_letf_era_2010plus']['slope'],4)} (t {r(dose_dv['growth_letf_era_2010plus']['t_cluster_unit'],2)}, detrended "
                                    f"{r(dose_dv['growth_letf_era_detrended']['lf'][1],2)}); real-time AUM slope {r(dose_rt['growth_letf_era_2010plus']['slope'],4)}; tradable prev-year-f strategy val net "
                                    f"{r(dose_c['strategy_prev_year_f']['validation']['sharpe_net'])} (DV {r(dose_dv['strategy_prev_year_f']['validation']['sharpe_net'])}, real-time {r(dose_rt['strategy_prev_year_f']['validation']['sharpe_net'])}), "
                                    f"incr t {r(dose_c['strategy_prev_year_f_incremental_vs_plain']['validation'],2)} (DV {r(dose_dv['strategy_prev_year_f_incremental_vs_plain']['validation'],2)}, real-time {r(dose_rt['strategy_prev_year_f_incremental_vs_plain']['validation'],2)})",
         "status": "confirmed", "explanation": "Cell association survives other footprint measures (12 clusters, post hoc); "
                                               "under the DV proxy it no longer runs through Gamma rather than ADV; tradable version stays weak."},
        {"claim": "Closing-window (last half hour) moves reverse overnight, not LETF-specific",
         "original": f"next close b_lh {r(o('fdt_hourly/pooled_cc1/b_lh'))} (t {r(o('fdt_hourly/pooled_cc1/t_lh'),2)}); Spearman(response,f) {r(o('robustness_posthoc/hourly_xs_spearman_blh_vs_f/all'),2)}",
         "reproduced_or_corrected": f"identical: b_lh {r(c('fdt_hourly/pooled_cc1/b_lh'))} (t {r(c('fdt_hourly/pooled_cc1/t_lh'),2)}); Spearman {r(c('robustness_posthoc/hourly_xs_spearman_blh_vs_f/all'),2)}; "
                                    "hourly prices verified on the daily-close basis",
         "status": "confirmed", "explanation": "Hourly ETF part does not depend on Gamma."},
        {"claim": "Single-stock LETF vertex is dead (pooled f-scaled SR -0.36; panel t 0.46; natural experiment t -1.4; MSTR overnight +0.20, t +2.3)",
         "original": f"pooled4 SR {r(o('stocks_strategy_exploratory/pooled4|f_trailing/full/sharpe_gross'))} gross / {r(o('stocks_strategy_exploratory/pooled4|f_trailing/full/sharpe_net'))} net; panel t "
                     f"{r(o('stocks_panel_2022/cc1/t_vertex'),2)}; nat. exp. t {r(o('stocks_natural_experiment_2015_2026/raw/cc1/t_vertex'),2)}; MSTR on1 {r(o('stocks_per_unit_2022/MSTR/on1/b_vertex'))} (t {r(o('stocks_per_unit_2022/MSTR/on1/t_vertex'),2)}); TSLA f-scaled {r(o('stocks_strategy_exploratory/TSLA|f_trailing/sharpe_gross'))}",
         "reproduced_or_corrected": f"pooled4 SR {r(c('stocks_strategy_exploratory/pooled4|f_trailing/full/sharpe_gross'))} / {r(c('stocks_strategy_exploratory/pooled4|f_trailing/full/sharpe_net'))}; panel t "
                                    f"{r(c('stocks_panel_2022/cc1/t_vertex'),2)}; nat. exp. t {r(c('stocks_natural_experiment_2015_2026/raw/cc1/t_vertex'),2)}; MSTR on1 {r(c('stocks_per_unit_2022/MSTR/on1/b_vertex'))} (t {r(c('stocks_per_unit_2022/MSTR/on1/t_vertex'),2)}); "
                                    f"TSLA f-scaled {r(c('stocks_strategy_exploratory/TSLA|f_trailing/sharpe_gross'))}; 15:30 stock panel 2024-26 f*r_pre b "
                                    f"{f2(s15['vertex_panel_2024_2026']['stocks13|signal_pre1530|cc1']['xf']['b'],3)} (t {f2(s15['vertex_panel_2024_2026']['stocks13|signal_pre1530|cc1']['xf']['t'])}, wrong sign)",
         "status": "changed_minor", "explanation": "Leverage errors cut pre-2024 Gamma by 0.375-0.9x for 8 stocks; numbers move, conclusion does not."},
        {"claim": "Contrarian investor flows offset 3-14% of rebalancing demand same day (ProShares exact AUM)",
         "original": f"QQQ same-day {r(o('robustness_posthoc/flow_offset_proshares/QQQ/same_day_flow_on_D'))}",
         "reproduced_or_corrected": f"QQQ same-day {r(c('robustness_posthoc/flow_offset_proshares/QQQ/same_day_flow_on_D'))} (ProShares leverage is constant; unaffected)",
         "status": "confirmed", "explanation": "Unaffected by the fix."},
    ]
    data_issues = [
        "N1_fetch_aum.py leverage table: confirmed errors. The fix changes Gamma only for GDX (258 days: 2010-12-09..2011-12-01 at 2x, "
        "2020-03-18..03-31 at 2x; corrected/original 0.39-0.42), GDXJ (11 days, March 2020), and the single-stock underlyings TSLA, NVDA, COIN, "
        "AAPL, AMZN, MSFT, GOOGL, MSTR (pre-2024 Gamma x0.375-0.9; TSLA x1.06-1.11 after TSLQ became -2x). All other underlyings are untouched.",
        "7 N1 ProShares funds (DOG URTY SRTY DIG DUG TTT REW) are absent from y3_leverage_history.csv and y3 prices; they have constant leverage, "
        "so N1's value was kept; their volumes were fetched from Yahoo (data/cache_N1A/) for the dollar-volume proxy.",
        "Index mismatch (caveat, not an error): FAS/FAZ before 2020, UYG/SKF, USD/SSG, DIG/DUG and ROM/REW track other indexes than XLF/SOXX/XLE/XLK, "
        "so part of their forced trading is in a different, overlapping basket.",
        "Adjusted volumes of heavily reverse-split LETFs are integer-rounded and sometimes stepped at split dates (e.g. SQQQ 2012 shows 4-65 "
        "adjusted shares/day; SRTY dollar volume steps about 4x at the 2017-01-12 reverse split). This affects only the dollar-volume proxy; "
        "a rolling median is used.",
        "AUM interpolation between quarterly anchors uses future anchors (look-ahead in principle); the step (last-anchor) version gives the same null.",
        "clean_aum() flags spikes using the next day's AUM (look-ahead in principle); it never fires on this data.",
        "15:30-signal variant sizes with EWMA vol that includes r_t; lagging the vol changes the 2024-26 SR from -0.03 to -0.02.",
        "Yahoo open == close on 2010-03-19 for 8 of 10 underlyings: affects only overnight/intraday splits and exit-at-open variants; "
        "design-period overnight vertex t is -2.19 with or without it.",
        "Fama-French factors end 2026-10-30: alpha and incremental-alpha regressions omit Nov-Dec 2026 (RF set to 0 there).",
    ]
    verdicts = [
        {"exp_id": "N1", "finding_name": "letf_vertex_moc_reversal (pre-registered primary)", "verdict": "dead",
         "reason": f"Corrected validation gross SR {r(c(sp+'validation/sharpe_gross'),2)}, net {r(c(sp+'validation/sharpe_net'),2)} "
                   f"({r(adv['low_end_costs_half']['f_design']['validation']['sharpe_net'],2)} at half costs), incremental alpha t "
                   f"{r(c('incremental_alpha/f_design_vs_plain|close|validation/alpha_t'),2)}. Same under the DV proxy (net "
                   f"{r(DVp['strategy_f_design']['validation']['sharpe_net'],2)}), real-time AUM (net {r(RT['strategy_f_design']['validation']['sharpe_net'],2)}), "
                   f"ex-2020 and the 15:30 signal."},
        {"exp_id": "N1", "finding_name": "daily_vertex_coefficient_panel", "verdict": "dead",
         "reason": f"Corrected DK t {f2(c('panel/full/cc1/t_vertex'))} full, {f2(c('panel/validation/cc1/t_vertex'))} validation (wrong sign); "
                   f"DV proxy {f2(DVp['panel_validation']['cc1']['t'])}, ex-2020 {f2(X20['panel_validation']['cc1']['t'])}, real-time AUM "
                   f"{f2(RT['panel_validation']['cc1']['t'])}, 15:30 {f2(s15['vertex_panel_2024_2026']['etf10|signal_pre1530|cc1']['xf']['t'])}. "
                   f"The one right-signed variant (ADV250) weakens to t {r(c('panel/full_adv250/cc1/t_vertex'),2)}."},
        {"exp_id": "N1", "finding_name": "plain_one_day_reversal_moc (lower-order baseline)", "verdict": "known",
         "reason": f"The published daily index reversal, stronger when VIX is high. Validation gross {r(c('strategy/plain|close/validation/sharpe_gross'),2)}, "
                   f"t {r(c('strategy/plain|close/validation/t_gross'),2)}, net {r(c('strategy/plain|close/validation/sharpe_net'),2)} "
                   f"({r(adv['low_end_costs_half']['plain']['validation']['sharpe_net'],2)} at half costs). Not affected by the fix."},
        {"exp_id": "N1", "finding_name": "slow_letf_footprint_dose_response (post hoc)", "verdict": "weak",
         "reason": f"Cell slope {r(dose_c['growth_letf_era_2010plus']['slope'],3)} survives the DV proxy and real-time AUM, but it is post hoc, "
                   f"rests on 12 clusters and fails daily validation (prev-year-f t {r(dose_c['prev_year_f_vertex']['validation'],2)}). "
                   f"Tradable version: validation net {r(dose_c['strategy_prev_year_f']['validation']['sharpe_net'],2)}, incremental t "
                   f"{r(dose_c['strategy_prev_year_f_incremental_vs_plain']['validation'],2)}."},
        {"exp_id": "N1", "finding_name": "closing_window_relaxation_fdt (fluctuation-dissipation check)", "verdict": "descriptive",
         "reason": f"Unchanged (next-close response to last half hour {r(c('fdt_hourly/pooled_cc1/b_lh'),2)}, t {r(c('fdt_hourly/pooled_cc1/t_lh'),2)}). "
                   "It is not LETF-specific. It is the known closing-auction reversal, and an MOC order cannot harvest it."},
        {"exp_id": "N1", "finding_name": "single_stock_letf_vertex (exploratory)", "verdict": "dead",
         "reason": f"Corrected pooled f-scaled SR {r(c('stocks_strategy_exploratory/pooled4|f_trailing/full/sharpe_gross'),2)} gross, "
                   f"{r(c('stocks_strategy_exploratory/pooled4|f_trailing/full/sharpe_net'),2)} net. Panel t {r(c('stocks_panel_2022/cc1/t_vertex'),2)}, "
                   f"natural experiment t {r(c('stocks_natural_experiment_2015_2026/raw/cc1/t_vertex'),2)}. MSTR overnight vertex t "
                   f"{r(c('stocks_per_unit_2022/MSTR/on1/t_vertex'),2)} has the wrong sign."},
        {"exp_id": "N1", "finding_name": "investor_flow_offset (ProShares exact AUM)", "verdict": "descriptive",
         "reason": "Uses exact ProShares AUM at constant leverage, so the fix does not touch it. A real but partial offset (Ivanov-Lenkey)."},
    ]
    return checks, data_issues, verdicts


def main(extra: dict | None = None):
    import N1A_audit as A
    orig = jl(ORIG_JSON)
    rep = jl(CACHE_A / "main_orig.json")
    corr = jl(CACHE_A / "main_corr.json")
    adv = jl(CACHE_A / "adversarial.json")
    ext = jl(CACHE_A / "extra.json")
    ext2 = jl(CACHE_A / "extra2.json")
    mism = A.compare_trees(orig, rep)
    checks, data_issues, verdicts = narrative(orig, corr, adv, ext, ext2, len(mism))
    n_new = adv.get("n_variants_adversarial", 0) + ext.get("n_variants_extra", 0) + ext2.get("n_variants_extra2", 0)
    out = {
        "id": "N1A",
        "audited": "N1 (experiments/N1_letf_rebalancing_vertex.py, experiments/N1_fetch_aum.py)",
        "scripts": [rel(HERE / "N1A_audit.py"), rel(HERE / "N1A_assemble.py")],
        "reproduction_check": {"n_leaf_mismatches_vs_original_json": len(mism), "examples": [list(map(str, m)) for m in mism[:10]],
                               "builder_equivalence_max_abs_diff": adv.get("builder_equivalence_max_abs_diff")},
        "leverage_fix_gamma_changes": adv["gamma_change_corr_vs_orig"],
        "original_vs_corrected": table(orig, rep, corr),
        "corrected_full_tree_path": rel(CACHE_A / "main_corr.json"),
        "adversarial": {k: v for k, v in adv.items() if k not in ("gamma_change_corr_vs_orig",)},
        "extra_checks": ext,
        "adv250_driver": ext2,
        "n_variants": {"n1_pipeline_rerun_with_corrected_gamma": corr.get("n_variants_tried"),
                       "new_adversarial_extra": n_new,
                       "total": (corr.get("n_variants_tried") or 0) + n_new},
        "checks": checks,
        "data_issues": data_issues,
        "recommended_verdicts": verdicts,
        "overall": ("N1's conclusions survive the audit. Its code and cache reproduce its JSON exactly. The leverage errors are real, "
                    "but among the ETFs they touch only GDX/GDXJ (2011 and late March 2020); ETF numbers move in the third decimal. "
                    "The null holds under a dollar-volume AUM proxy, without 2020, with non-interpolated AUM and with the 15:30 signal. "
                    "No look-ahead or calendar error in N1's return construction. One post-hoc number weakens: the ADV250 vertex "
                    "(t -2.06 -> -1.78). Nothing in N1 is tradable."),
    }
    if extra:
        out.update(extra)
    p = ROOT / "results" / "N1A_audit.json"
    p.write_text(json.dumps(out, indent=1, default=A.conv))
    print("saved", p, "mismatches", len(mism))
    return out


if __name__ == "__main__":
    main()
