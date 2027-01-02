"""Collect the numbers shown in the report page into small JSON files ({rows, meta}).

Every number is read from a results file written by an experiment script. Typed in by hand: the Chinese
labels, the curated choice of which variants to show, and the post-verification verdicts (FINAL, PICKS2),
which are one-line summaries of the verifier outputs with the source experiment named in brackets.

Data terms (see DATA_LICENSES.md): a verdict that quotes numbers built on Dukascopy CFD candles carries the [CFD]
label, exactly as in report/REPORT.md, and its row gets a data_terms field (CFD_TERMS below): those candles were
downloaded without the written consent the Dukascopy Terms of Use require, so the numbers are provisional until
re-run on licensed data. Numbers built on Yahoo Finance data are provisional too. The JSON files name this script in
their meta; they do not embed its source.

Round 4 (results_round4.json): one row per pre-registered test of report/PREREG_round4.md (M1-M3, T1-T9). Every
number, criterion and verdict is read from the audit file results/X_round4_summary.json and checked against the six
round-4 experiment and verifier JSONs before it is written. Typed in by hand: the Chinese labels, the short names of
each statistic and of its t (or z), and the Chinese words for the verdicts (R4_TESTS, R4_VERDICT_ZH).

    python3 report/build_dashboard_data.py            # writes report/dashboard_data/*.json
    python3 report/build_dashboard_data.py --round4   # writes only report/dashboard_data/results_round4.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "report" / "dashboard_data"
OUT.mkdir(parents=True, exist_ok=True)
SCRIPT = "report/build_dashboard_data.py"


def clean(x):
    if isinstance(x, float):
        if x != x or x in (float("inf"), float("-inf")):
            return None
        return round(x, 4)
    if x == -99:
        return None
    return x


def write(name, rows, inputs, extra_meta=()):
    meta = [{"label": "Script", "value": SCRIPT},
            {"label": "Input", "value": ", ".join(inputs)}, *extra_meta]
    rows = [{k: clean(v) for k, v in r.items()} for r in rows]
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False, indent=1))
    print(name, len(rows))


# ---------------------------------------------------------------- round 4: pre-registered tests M1-M3 and T1-T9
# Defined here so that --round4 can write results_round4.json alone; a full run writes it last (end of file).
R4_TESTS = {  # id: (Chinese label, short name of the primary statistic, kind of t or z)
    "M1": ("GEX 压低未来波动（控制 VIX 和过去的实现方差）", "coef", "NW t"),
    "M2": ("高 GEX 时收益自相关更负", "coef", "NW t"),
    "M3": ("月度期权到期后波动上升", "mean log ratio", "t"),
    "T1": ("按 GEX 正负做反转或跟随（SPY）", "net Sharpe", "NW t"),
    "T2": ("DIX 择时持有 SPY", "alpha/yr", "NW t"),
    "T3": ("GEX 改进 SPY 波动率管理", "Sharpe diff", "LW z"),
    "T4": ("方差风险溢价择时大盘", "OOS R2", "CW t"),
    "T5": ("VIX 期限结构择时 SVXY", "Sharpe diff", "est/boot sd"),
    "T6": ("隐含相关性 COR3M 择时大盘", "OOS R2", "CW t"),
    "T7": ("行业 ETF 资金流反转", "net Sharpe", "NW t"),
    "T8": ("COT 杠杆基金持仓反向", "alpha/yr", "NW t"),
    "T9": ("Put/call 比率反向（SPY）", "alpha/yr", "NW t"),
}
R4_VERDICT_ZH = {"promising": "有希望", "weak": "弱", "not effective": "不成立",
                 "mechanism supported": "机制支持", "mechanism not supported": "机制不支持"}
R4_SIGN = {"positive": "+", "negative": "-"}
R4_T_KIND = {"NW t": "Newey-West t", "LW z": "Ledoit-Wolf HAC z of the Sharpe difference",
             "CW t": "Clark-West t", "est/boot sd": "estimate over its bootstrap sd", "t": "t of the monthly values"}
R4_FILES = ["X1_dealer_gamma", "X1V_verify", "X2_volatility_premia", "X2V_verify", "X3_flows_positioning",
            "X3V_verify"]


def r4_sources():
    """(estimate, t, agent p, verifier p) of each registered test, read from the six round-4 JSONs."""
    j = {k: json.load(open(RES / f"{k}.json")) for k in R4_FILES}
    out = {}
    for k in ("M1", "M2", "M3", "T1", "T2", "T3"):
        t, v = j["X1_dealer_gamma"]["tests"][k], j["X1V_verify"]["checks"][k]
        out[k] = (t["estimate"], t["t_stat"], t["p_one_sided"], v["reproduced_p_one_sided"])
    for k in ("T4", "T5", "T6"):
        t, v = j["X2_volatility_premia"]["tests"][k], j["X2V_verify"]["checks"][k]
        p_v = v["reproduced"]["boot_p_centred"] if k == "T5" else v["reproduced_strict_window"]["cw_p"]
        out[k] = (t["estimate"], t["t_stat"], t["p_one_sided"], p_v)
    for t in j["X3_flows_positioning"]["tests"]:
        v = next(c for c in j["X3V_verify"]["checks"] if c["id"] == t["id"])
        out[t["id"]] = (t["estimate"], t["t_stat"], t["p_one_sided"], v["reproduced_p_one_sided"])
    return out


def build_round4():
    s = json.load(open(RES / "X_round4_summary.json"))
    src = r4_sources()
    rows = []
    for fam in ("M", "T"):
        ids = [k for k, t in s["tests"].items() if t["family"] == fam]
        # Holm again from p used (the larger of the agent's and the verifier's p): it must match the audit file
        order = sorted(ids, key=lambda k: s["tests"][k]["p_used"])
        assert order == s["holm"][fam]["order_by_p"], fam
        run = 0.0
        for i, k in enumerate(order):
            run = max(run, min(1.0, (len(order) - i) * s["tests"][k]["p_used"]))
            assert abs(run - s["tests"][k]["p_holm"]) < 1e-12, k
        for k in ids:
            t = s["tests"][k]
            est, tstat, p_agent, p_ver = src[k]
            assert (t["estimate"], t["t_stat"], t["p_agent"], t["p_verifier"]) == (est, tstat, p_agent, p_ver), k
            assert t["p_used"] == max(p_agent, p_ver), k
            label, stat, t_kind = R4_TESTS[k]
            c = t.get("criteria", {})   # c1-c4 exist for T tests only
            rows.append({
                "id": k,
                "family": fam,
                "label": label,
                "predicted_sign": R4_SIGN[t["predicted_sign"]],
                "statistic": stat,
                "estimate": t["estimate"],
                "t_kind": t_kind,
                "t_stat": t["t_stat"],
                "p_used": t["p_used"],
                "p_holm": t["p_holm"],
                "half1": t["halves"]["half1"],
                "half2": t["halves"]["half2"],
                "verdict": R4_VERDICT_ZH[t["verdict"]],
                "c1": c.get("c1_holm_p_below_0_05"),
                "c2": c.get("c2_sign_and_halves"),
                "c3": c.get("c3_positive_at_2x_costs"),
                "c4": c.get("c4_positive_alpha"),
            })
    m = s["method"]
    kinds = "; ".join(f"{a} = {b}" for a, b in R4_T_KIND.items())
    meta = [
        {"label": "Columns", "value": (
            f"statistic: short name of the primary statistic; t_kind: {kinds}; half1, half2: the statistic in each "
            "half of the evaluation sample; c1-c4: the criteria of 'What counts as a result' (T tests only)")},
        {"label": "Method", "value": f"p_used: {m['p_used']}. p_holm: {m['holm']}"},
        {"label": "Criteria", "value": "; ".join(f"{c}: {m[c]}" for c in ("c1", "c2", "c3", "c4"))},
        {"label": "Verdicts", "value": (f"T: {m['verdict_T']}. M: {m['verdict_M']}. "
                                        + "; ".join(f"{zh} = {en}" for en, zh in R4_VERDICT_ZH.items()))},
        {"label": "Data terms", "value": f"{s['public_content']}. Attribution: " + " ".join(s["attribution"].values())},
    ]
    write("results_round4", rows, ["results/X_round4_summary.json (tests, holm, method, attribution)",
                                   "checked against " + ", ".join(f"results/{k}.json" for k in R4_FILES),
                                   "scripts: experiments/X1_*.py, X2_*.py, X3_*.py and X1V-X3V_verify.py"], meta)


if "--round4" in sys.argv[1:]:   # write only the round-4 file and leave the other files as they are
    build_round4()
    raise SystemExit(0)


# ---------------------------------------------------------------- 1. entropy production thermometer
e4 = json.load(open(RES / "E4_irreversibility.json"))
dw = e4["decade_windows"]
rows = []
for dec in dw["d_vw12_l1"]:
    if dec == "1920s":
        continue  # only 1926-07..1929: short window
    a, s, dm = dw["d_vw12_l1"][dec], dw["d_size10_l1"][dec], dw["d_vw12_l1_dimson"][dec]
    rows.append({
        "decade": dec,
        "ep_ind12": a["anti_fro2_xfit"], "z_ind12": a["z"],
        "ep_size10": s["anti_fro2_xfit"], "z_size10": s["z"],
        "ep_ind12_dimson": dm["anti_fro2_xfit"], "z_ind12_dimson": dm["z"],
        "null_sd_ind12": a["anti_fro2_xfit_null_sd"],
        "sr_daily_prop_skip1": e4["decade_sharpe_of_strategies"]["D1_full"].get(dec),
    })
write("ep_decades", rows, ["results/E4_irreversibility.json (decade_windows, decade_sharpe_of_strategies)",
                          "script: experiments/E4_irreversibility.py"])

# ---------------------------------------------------------------- 2. curated results table (round 1)
summ = {r["id"]: r for r in json.load(open(RES / "round1_agent_summaries.json"))}

# (experiment id, finding name, Chinese diagram label, Chinese one-line test description)
PICKS = [
    ("E1", "M49_full", "Propagator（树图）", "49 行业月度 lead-lag，全矩阵"),
    ("E1", "M49_sym", "Propagator 对称部分", "49 行业月度，对称部分（factor timing）"),
    ("E1", "W49_full", "Propagator（周度）", "49 行业周度 lead-lag"),
    ("E1", "D49_full_skip1", "Propagator（日度，隔一天）", "49 行业日度 lead-lag，1 天执行延迟"),
    ("E1", "SBM25_full_monthly", "Propagator（size×BM 组合）", "25 个 size-BM 组合月度 lead-lag"),
    ("E1", "M49_RGblock_blk16", "RG block propagator", "16 个 block 粗粒化后的 propagator"),
    ("E5", "10 size-decile propagator at h*=10 days (PROP_full)", "RG：最优时间尺度 h*=10 天", "10 个 size 分组，10 天块"),
    ("E5", "ind49 propagator at design-optimal h*=10 days (PROP_full)", "RG：最优时间尺度 h*=10 天", "49 行业，10 天块"),
    ("E2", "IO both 1-hop (monthly)", "供应链 1-hop propagator", "BEA 投入产出网络，月度"),
    ("E2", "Dyson resummation lam=0.5, loops removed (monthly, IO both)", "Dyson 求和（多跳）", "(1-λA)^-1，去掉闭合回路"),
    ("E2", "Light-cone signal, open walks (monthly, IO both)", "Retarded propagator（光锥）", "n 跳路径滞后 n-1 期"),
    ("E2", "Raw 2-hop incl. closed walks (scouted '2-hop-only', monthly, IO both)", "2-hop（含闭合回路）", "A² 含 i→j→i，实为自身反转"),
    ("E3", "Lower-order dressing: vol-managed weekly industry momentum (payoff x 1/sigma^2)", "Dressed self-propagator", "按波动率缩放的周度行业动量"),
    ("E3", "Asset-specific vertex: propagator forecast x own volatility (normal-ordered); best of 12 s x x", "Connected 3-point vertex", "Wick 正交化后的交互项（12 个里最好）"),
    ("E4", "EP-managed monthly full strategy (P1)", "熵产生择时", "用熵产生控制 propagator 仓位"),
    ("E6", "tree_peer_return_dollarvol_weekly", "个股 peer propagator", "同子行业 peer 收益 → 个股，周度"),
    ("E6", "dyson_multihop_over_1hop_weekly", "个股 Dyson 多跳", "子行业网络多跳，周度"),
    ("E6", "sector_neutral_leader_gap_weekly", "Catch-up gap", "peer 与自身收益之差，周度"),
    ("E7", "M_V_rAV (monthly connected volume vertex, rank)", "Volume vertex", "收益×异常成交量，月度"),
    ("E7", "M_TAD_RV (tadpole: low minus high 21-day realised volatility)", "Tadpole（波动→均值）", "低波动减高波动（幸存者样本）"),
    ("E8", "RES_w: bare/amputated propagator (market + sub-industry residual weekly reversal)", "Amputated self-propagator", "剔除市场和子行业后的周度反转"),
    ("E8", "RES_w_smooth50: residual reversal with 50% partial rebalancing", "Amputated + 平滑调仓", "同上，每周只调一半仓位"),
]
# Verdict after the adversarial re-tests. Hand-written one-line summaries of the verifier outputs
# (results/round2_agent_summaries.json: V1-V4, and R4 for the ETF twins); the source is named in brackets.
VERDICT_ZH = {"promising": "有希望", "weak": "弱", "dead": "无效", "artifact": "假象", "known": "已知效应",
              "untradable": "不可交易", "descriptive": "描述性"}
FINAL = {
    ("E1", "M49_full"): ("dead", "ETF 上 SR −0.02，alpha 全在每月第一周 [R4, E1]"),
    ("E1", "M49_sym"): ("artifact", "月初效应：延迟 1 天 SR 0.20，3 天 0.04；ETF 上 −0.26 [V4, R4]"),
    ("E1", "W49_full"): ("artifact", "去掉持有周第一天 SR 0.12：stale price [E1]"),
    ("E1", "D49_full_skip1"): ("dead", "break-even 0.7 bp [E1]"),
    ("E1", "SBM25_full_monthly"): ("known", "被只用 MKT/SMB/HML 的 propagator 张成（增量 t 1.3）；微盘股，成本后 SR ≤ 0.1 [V1]"),
    ("E1", "M49_RGblock_blk16"): ("dead", "粗粒化丢掉的细尺度反而有信息 [E1]"),
    ("E5", "10 size-decile propagator at h*=10 days (PROP_full)"):
        ("known", "Lo-MacKinlay 大盘领先小盘；10 个相位平均近期 SR 0.10；成本后 ≤ −0.6 [V1]"),
    ("E5", "ind49 propagator at design-optimal h*=10 days (PROP_full)"):
        ("artifact", "10 个 block 相位里挑了好的（平均 0.19，近期 −0.29）；ETF 上约 0 [R4]"),
    ("E2", "IO both 1-hop (monthly)"): ("weak", "1999 年前用的是 1997 年的表（前视）；1999 年后 SR 0.25，t 1.33 [V4]"),
    ("E2", "Dyson resummation lam=0.5, loops removed (monthly, IO both)"): ("dead", "相对 1-hop 无增量 [E2]"),
    ("E2", "Light-cone signal, open walks (monthly, IO both)"): ("dead", "2 跳和 1 跳同时到达，没有光锥延迟 [V3]"),
    ("E2", "Raw 2-hop incl. closed walks (scouted '2-hop-only', monthly, IO both)"):
        ("artifact", "加入自身 1 个月收益后增量 t 5.7→1.3 [V3]"),
    ("E3", "Lower-order dressing: vol-managed weekly industry momentum (payoff x 1/sigma^2)"):
        ("known", "被 vol-managed UMD 张成（增量 t 0.44）[V4]"),
    ("E3", "Asset-specific vertex: propagator forecast x own volatility (normal-ordered); best of 12 s x x"):
        ("dead", "23 个交互项的 t 分布和噪声一样 [E3]"),
    ("E4", "EP-managed monthly full strategy (P1)"): ("dead", "择时不加 alpha [E4]"),
    ("E6", "tree_peer_return_dollarvol_weekly"): ("dead", "[E6]"),
    ("E6", "dyson_multihop_over_1hop_weekly"): ("dead", "[E6]"),
    ("E6", "sector_neutral_leader_gap_weekly"):
        ("artifact", "没隔天执行；隔 1 天 SR 0.81，PIT S&P 500 alpha t 0.15；就是残差反转 [V2]"),
    ("E7", "M_V_rAV (monthly connected volume vertex, rank)"): ("weak", "43% 被 placebo 复现，connected 部分 t≈2 [V2]"),
    ("E7", "M_TAD_RV (tadpole: low minus high 21-day realised volatility)"): ("artifact", "幸存者偏差让符号反了 [E7]"),
    ("E8", "RES_w: bare/amputated propagator (market + sub-industry residual weekly reversal)"):
        ("known", "行业调整的短期反转；P&L 集中在 2008/09/20 和困境股；break-even 4 bp [V2]"),
    ("E8", "RES_w_smooth50: residual reversal with 50% partial rebalancing"):
        ("untradable", "平滑是事后加的；乐观成本下净 SR 约 0.4，2015-26 约 0 [V2]"),
}
FREQ = {"10-day blocks": "10d", "weekly": "w", "monthly": "m", "daily": "d", "daily (skip=1)": "d", "m": "m", "w": "w"}
rows = []
for eid, name, label, test in PICKS:
    f = next(x for x in summ[eid]["findings"] if x["name"] == name)
    fin, why = FINAL[(eid, name)]
    rows.append({
        "key": f"{eid}:{name}"[:60],
        "round": "第一轮",
        "exp": eid,
        "diagram": label,
        "test": test,
        "valid": "2008-2026†" if eid in ("E6", "E7", "E8") else "1990-2026",
        "freq": FREQ.get(f["freq"], f["freq"]),
        "sr_valid": f.get("sharpe_1990_2026"),
        "sr_recent": f.get("sharpe_2015_2026"),
        "alpha_t": f.get("alpha_t_1990_2026"),
        "inc_t": f.get("incremental_alpha_t"),
        "breakeven_bps": f.get("breakeven_bps"),
        "verdict": VERDICT_ZH.get(f["verdict"], f["verdict"]),
        "final": VERDICT_ZH[fin],
        "final_why": why,
    })
write("results_round1", rows, ["results/round1_agent_summaries.json (structured outputs of E1-E8)",
                              "results/round2_agent_summaries.json (V1-V4 verdicts, R4 ETF twins)",
                              "scripts: experiments/E1..E8_*.py, V1..V4_*.py, R4_*.py"])

# ---------------------------------------------------------------- 2b. round 2 (R1-R5)
s2 = {r["id"]: r for r in json.load(open(RES / "round2_agent_summaries.json")) if r}
PICKS2 = [
    ("R1_factor_space_propagator", "PCA10_anti (whitened PCA-10 antisymmetric propagator)",
     "反对称 propagator（因子空间）", "153 个 JKP 因子的前 10 个主成分，白化后的 A", "2000-2025",
     "untradable", "break-even 7 bp，成本约 40 bp；2020-25 SR −0.03"),
    ("R1_factor_space_propagator", "KMP1_PAP3 (principal alpha portfolios, 1m rank signal)",
     "Principal alpha portfolio", "Kelly-Malamud-Pedersen，153 个因子的 1 个月收益", "2000-2025",
     "dead", "反对称部分在 RMT 意义下是噪声：detailed balance 成立"),
    ("R1_factor_space_propagator", "TSFM1 (time-series factor momentum, 1m)",
     "因子自身 propagator", "153 个因子的 1 个月时间序列动量", "2000-2025",
     "known", "Ehsani-Linnainmaa 因子动量；利润在月初 5 天；成本后为负"),
    ("R2", "Low-Delta tilt of published anomalies, original-method returns (step 3, primary strategy)",
     "RG relevance 过滤", "按持有期衰减指数 Δ 加权已发表的异象（OSAP）", "2005-2025",
     "dead", "Δ 预测不了发表后的衰减；发表只把整条 m(h) 压低一半"),
    ("R3", "mom49_crowd_managed", "Loop（拥挤度）", "用多空腿内的超额相关性给行业动量降仓", "2000-2026",
     "dead", "拥挤度预测未来波动，不预测收益"),
    ("R3", "mom49_vol_managed (comparator)", "Dressed self-propagator", "实时波动率缩放的行业动量（对照）", "2000-2026",
     "known", "Barroso-Santa-Clara 的 vol-managed momentum"),
    ("R4", "ETF vol-managed 12-1 momentum, monthly (U_ind)", "Dressed self-propagator（ETF）",
     "板块/行业 ETF 上的 vol-managed 12-1 动量", "2001-2026", "weak", "净 SR 0.28，alpha t 1.4"),
    ("R4", "IO 1-hop supplier (upstream to downstream) momentum on sector SPDRs (U9), picked after the fact",
     "供应链 1-hop（ETF）", "9 个 SPDR 板块 ETF，供应商方向", "2000-2026",
     "weak", "方向是事后选的；事先定的双向版本净 SR 0.15"),
    ("R4", "ETF monthly symmetric ridge propagator (U_ind)", "Propagator 对称部分（ETF）", "第一轮的月度对称 propagator 搬到 ETF",
     "2002-2026", "artifact", "FF49 上 0.45，ETF 上为负"),
    ("R5", "FF48 customer-network g1, hold d+2..d+6 (PRE-REGISTERED PRIMARY)",
     "Retarded propagator（FOMC 外源）", "FOMC 当天的行业冲击沿客户网络传播，持有 d+2..d+6（261 次）", "1994-2026",
     "dead", "FOMC 响应核和平时一样：没有 FDT 破缺"),
    ("R5", "SPDR sector ETFs, SUPPLIER-network g1, hold d+2..d+6 (post-hoc best of 12 ETF variants)",
     "同上，SPDR 供应商网络", "9 个板块 ETF，36 个变体里最好的（219 次）", "1999-2026",
     "weak", "去掉 XLE 消失；2015-26 对冲 beta 后 SR 0.09；break-even 6-7 bp"),
]
rows = []
for rid, name, label, test, valid, fin, why in PICKS2:
    f = next(x for x in s2[rid]["findings"] if x["name"] == name)
    rows.append({
        "key": f"{rid[:2]}:{name}"[:60],
        "round": "第二轮",
        "exp": rid[:2],
        "diagram": label,
        "test": test,
        "valid": valid,
        "freq": "event" if rid == "R5" else FREQ.get(f["freq"].split(" ")[0], f["freq"]),
        "sr_valid": f.get("sharpe_validation"),
        "sr_recent": f.get("sharpe_2015_2026"),
        "alpha_t": f.get("alpha_t_validation"),
        "inc_t": f.get("incremental_alpha_t"),
        "breakeven_bps": f.get("breakeven_bps"),
        "net_sr": f.get("net_sharpe_validation"),
        "verdict": VERDICT_ZH.get(f["verdict"], f["verdict"]),
        "final": VERDICT_ZH[fin],
        "final_why": why,
    })
write("results_round2", rows, ["results/round2_agent_summaries.json (structured outputs of R1-R5)",
                              "scripts: experiments/R1..R5_*.py"])

# ---------------------------------------------------------------- 2b'. round 3 (N1-N16, tradable instruments)
# Verdicts summarise the verifier (N*V) and audit (N*A, OPENA, SCANA) outputs; the source is named in brackets.
s3 = {r["id"]: r for r in json.load(open(RES / "round3_agent_summaries.json"))} if (RES / "round3_agent_summaries.json").exists() else {}
PICKS3 = [
    ("N1", "letf_vertex_moc_reversal (pre-registered primary)", "LETF 再平衡 vertex",
     "按 LETF 再平衡量 Γ/ADV 放大的收盘反转，10 个指数和行业 ETF", "d", "2017-2026",
     "dead", "加权以后不如普通反转（增量 t −0.95），vertex 系数符号相反；按正确杠杆重算不变 [N1A]"),
    ("N2", "P1 (pre-registered): momentum into the close, task universe ALL", "收盘前半小时的 propagator",
     "15:30 顺着当天方向开仓，收盘平仓（指数 ETF、3 倍 LETF）", "id", "2024-26 探索",
     "dead", "2024-26 年符号反过来（指数 ETF SR −1.6）；2014-22 年的动量来自暴跌日 [CFD] [N2V]"),
    ("N2", "EX-POST contrarian 15:30->close on 3x LETFs (sign chosen after seeing P1)", "同上，反着做（事后）",
     "15:30 逆着当天方向做 3 倍 LETF，收盘平仓", "id", "2024-26 探索",
     "weak", "方向是看了数据才定的；2024-26 年按成本表净 SR 约 0.5，成本翻倍为负，2024 年为负；加上 2017-23 年的最佳估计约 −0.5 [CFD] [N2V]"),
    ("N3", "one-loop drag check (fund-years)", "One-loop 修正：LETF 波动损耗",
     "630 个基金年，实际损耗对 −L(L−1)/2·Σx²", "y", "2007-2026",
     "descriptive", "R² 0.98，斜率 1.08；同一基金内 R² 0.97，低波动的基金年 0.77；“暴跌年三阶项重要”是一天发散加一个丢掉的缺失值 [N3V, N3A]"),
    ("N3", "core11 monthly-reset pair short", "收割波动损耗",
     "同时做空同一指数的多空 LETF，11 对，月度重置", "m", "2017-2026",
     "weak", "借券费后净 SR 约 0.2，去掉 2020-02-15 到 04-30 约为 0（0.07）[N3V]"),
    ("N3", "index4 daily-reset pair short (cheapest-borrow carry)", "同上，每日重置",
     "4 对指数 LETF，每日重置，只赚基金费用和 swap 利差", "d", "2017-2026",
     "untradable", "是融券生意，不是 alpha：没有借券费历史数据；验证期借券费超过每年约 2.1% 就亏，按成本表的借券费净 SR 约 −1.0 [N3V]"),
    ("N4", "a2 EWMA vol targeting on actual TQQQ (pre-registered rule a)", "杠杆择时（one-loop Kelly）",
     "TQQQ 按 EWMA 波动率调杠杆，对比平均杠杆相同的固定杠杆", "d", "2017-2026",
     "dead", "增长率只多 0.3%/年（t 0.06），只是回撤小；就是已发表的 vol-managed 组合 [N4V]"),
    ("N5", "Primary: VIX/VIX3M<1 contango filter on short VIXY (synthetic -1x, next open)", "VIX 期限结构",
     "VIX/VIX3M<1 时做空 VIXY，次日开盘换仓", "d", "2018-2026",
     "weak", "净 SR 0.41（t 1.3）；比一直做空多出来的部分几乎都来自躲过 2020 年 3 月 [N5V]"),
    ("N6", "ON_only_SPY", "隔夜和日内两条通道", "只在隔夜持有 SPY，对比买入持有", "on", "2008-2026",
     "dead", "“收益都在隔夜”是 2008 年以前的事；之后成本前持平，成本后 0.13 [N6V]"),
    ("N6", "TOP_ON_overnight_rotation_38_stocks", "隔夜收益的持续性",
     "按过去 21 天隔夜收益选前 1/3，只持有隔夜（38 只股票）", "on", "2009-2026",
     "known", "Lou-Polk-Skouras 的 tug of war；成本后 0.73，不如直接持有（1.12）；股票池有后见之明 [N6V]"),
    ("N6", "DD_rev_day_session_reversal_EW_index4", "日内时段的反转",
     "逆着前一天的日内走势做当天日内，4 个指数 ETF", "id", "2008-2026",
     "known", "Baltussen 等人的指数日反转；规则是事后选的；事先划定的危机时段（15% 的天数）贡献 53% 的净利润，加上 2025 年 4 月是 76% [N6V]"),
    ("N7", "S1_basket_btc_gap_continuation_PRIMARY", "加密货币到美股开盘",
     "美股休市时 BTC 的涨跌，开盘以后会不会继续（BTC 相关股票）", "id", "2022-2026",
     "weak", "9:30 的开盘价已经完全吸收；2022-26 年净 SR 0.10，2024-26 年约为 0，做不了 [N7, OPENA]"),
    ("N8", "PRIMARY_CMVJ_even_weeks (pre-registered)", "宏观日历",
     "FOMC 周期里的偶数周（Cieslak-Morse-Vissing-Jorgensen）", "event", "2008-2026",
     "dead", "2008 年后不如买入持有；月初、期权到期周、非农日也都没了 [N8V]"),
    ("N8", "FOMC_night_QQQ (POST HOC)", "FOMC 前夜",
     "FOMC 前一天收盘买 QQQ，公布当天开盘卖", "event", "2008-2026",
     "known", "已发表的 FOMC 前隔夜漂移；在验证期里事后找到；算上取消会议的 2020-03-18 那晚（−5.8%），2015-26 年 t 1.9；审计评为弱 [N8V, OPENA]"),
    ("N9", "T1 event trade, primary pre-registered: next-day non-shocked peers vs sector SPDR", "ETF 资金流 self-energy",
     "龙头股大涨大跌后，反向做同一 SPDR 里的其他成分股", "event", "2008-2026",
     "dead", "成本后 −0.54，75% 利润来自 2008 和 2020 年；ETF 不持有的同行业股票也联动（约为持有股票的 80%），回吐也不比持有的少 [N9A]"),
    ("N10", "T1_threshold_OU_pairs_nextclose_ALL20", "OU 回复力（配对）",
     "20 对事先选定的 ETF，偏离超过阈值开仓", "d", "2013-2026",
     "dead", "样本外没有能交易的回复力；窗口内看到的“质量”主要是窗口有限造成的 [N10, N10V]"),
    ("N11", "dose_response_overnight_reversal_daily", "单股 LETF 上市当作微扰",
     "LETF 成交额占比越高，第二天隔夜反转越强？（38 只股票）", "d", "2016-26 探索",
     "descriptive", "控制波动、关注度后仍在（t −3.7）；只靠 2024 年前后对比，年内看不到；“四个量一个耦合”是恒等式；收盘推力不存在 [N11A]"),
    ("N12", "anti_whitened_d504_skip1 (pre-registered)", "跨资产 thermometer",
     "白化后的反对称 propagator，跨资产 ETF，跳过 1 天", "d", "2008-2026",
     "dead", "只有在信号的同一个收盘价成交才有 SR 1.0，做不到；跳过 1 天是 −0.16 [N12]"),
    ("N12", "EM_ETF_overnight_reversal_to_US_session (dominant-mode trade)", "同上，主导模式",
     "SPY 当天涨跌以后，反向持有 EEM/FXI 过夜", "on", "2008-2026",
     "known", "Levy-Lieberman (2013)；靠的是最后一小时 [CFD]；15:00 信号的版本 2012-26 年净 0.16 [CFD] [N12V]"),
    ("N13", "Real-time antisymmetric (EP) strategy, core21, 5-min bars", "日内的时间箭头",
     "5 分钟 K 线上的反对称 propagator，21 个品种", "5m", "42 天 探索",
     "dead", "5 分钟以上的 entropy production 不显著；break-even 0.02 bp [N13]"),
    ("N13", "QQQ/TQQQ closing-print mode, MOC with 15:30 signal", "收盘价的跟踪误差",
     "15:30 出信号，收盘竞价建仓、持有到下一个收盘，交易 QQQ/TQQQ 的跟踪误差反转", "d", "2024-26 探索",
     "untradable", "效应是真的：另外 77 只 LETF 上 86% 毛 SR 为正（20 只指数 LETF 全为正，合并 t 5.9）；break-even 0.5-0.8 bp，低于成本 [N13V]"),
    ("N14", "ML_XS_CC_EMA5_smoothed (ensemble)", "ML 对照",
     "65 个按图分组的特征，ridge/GBM/RF 集成，57 个品种，逐年滚动", "d", "2015-2026",
     "dead", "只有 2015-26 年净 0.30，延长到 2008-26 年是 0.03；按开盘对齐因子后 alpha t 0.77 [N14V]"),
    ("N15", "XS_ATT_id_U10: BKTZ attention source, top-10 names (MOO/MOC intraday)", "Attention source（异常成交量）",
     "成交额前 10 的股票：异常成交量低的做多、高的做空，开盘到收盘", "id", "2018-2026",
     "known", "BKTZ 已发表；和“按前一天涨跌幅排序”部分重叠，对全部低阶基准的增量 t 2.9；按成本表净 SR 0.38，置信区间 −0.17 到 0.95 [N15V]"),
    ("N16", "HMM calendar month-end rebalancing, pre-registered primary (SPY/IEF)", "被迫再平衡（月末股债）",
     "月末最后 4 天反向持有当月涨得多的一方（SPY/IEF）", "event", "2013-2026",
     "dead", "2002-12 年很强（t 3.1），之后被套利掉；净 0.19 [N16, N16V]"),
    ("N16", "Russell reconstitution: IWM vs SPY around recon day", "指数调整（Russell）",
     "调整日前多 IWM 空 SPY，调整后反过来", "event", "2013-2026",
     "weak", "所选窗口在验证 agent 的 30 个合理窗口里接近最好（中位数 t 1.0，最高 1.89）；留一法 t 1.3；净 SR 约 0.3 [N16V]"),
]
# Rows whose verdict quotes numbers built on Dukascopy CFD candles (marked [CFD] above, as in REPORT.md 6.1/6.2).
_CFD = ("Dukascopy CFD data, which were downloaded without the written consent the Dukascopy Terms of Use require; "
        "provisional until re-run on licensed data (REPORT.md section 6.2)")
CFD_TERMS = {
    ("N2", "P1 (pre-registered): momentum into the close, task universe ALL"):
        "provisional [CFD]: the 2014-22 clause rests on " + _CFD,
    ("N2", "EX-POST contrarian 15:30->close on 3x LETFs (sign chosen after seeing P1)"):
        "provisional [CFD]: the 2017-23 best estimate rests on " + _CFD,
    ("N12", "EM_ETF_overnight_reversal_to_US_session (dominant-mode trade)"):
        "provisional [CFD]: the last-hour split and the 2012-26 15:00-signal test rest on " + _CFD,
}
assert all(k[:2] in {(p[0], p[1]) for p in PICKS3} for k in CFD_TERMS)
assert all("[CFD]" in p[7] for p in PICKS3 if (p[0], p[1]) in CFD_TERMS)
DATA_TERMS_META = [{"label": "Data terms", "value": (
    "Rows N2:P1 (pre-registered), N2:EX-POST contrarian and N12:EM_ETF_overnight_reversal_to_US_session quote numbers "
    "built on Dukascopy CFD data, which were downloaded without the written consent the Dukascopy Terms of Use "
    "require. They are marked [CFD] and are provisional until re-run on licensed data (per-row data_terms field; "
    "REPORT.md section 6.2). Numbers built on Yahoo Finance data are provisional as well: Yahoo's Terms of Service "
    "2(d) prohibit automated collection, and no Yahoo data are redistributed. No row uses the withdrawn Coinbase "
    "BTC16/BTCUTC series.")}]
rows = []
for rid, name, label, test, freq, valid, fin, why in PICKS3:
    if rid not in s3:
        continue
    f = next(x for x in s3[rid]["exp"]["findings"] if x["name"] == name)
    desc = fin == "descriptive"   # numeric fields of descriptive rows are regression t's, not strategy stats
    rows.append({
        "key": f"{rid}:{name}"[:60],
        "round": "第三轮",
        "exp": rid,
        "diagram": label,
        "test": test,
        "valid": valid,
        "freq": freq,
        "sr_valid": None if desc else f.get("sharpe_validation"),
        "sr_recent": None if desc else f.get("sharpe_2015_2026"),
        "alpha_t": None if desc else f.get("alpha_t_validation"),
        "inc_t": None if desc else f.get("incremental_alpha_t"),
        "breakeven_bps": None if desc else f.get("breakeven_bps"),
        "net_sr": None if desc else f.get("net_sharpe_validation"),
        "verdict": VERDICT_ZH.get(f["verdict"], f["verdict"]),
        "final": VERDICT_ZH[fin],
        "final_why": why,
        **({"data_terms": CFD_TERMS[(rid, name)]} if (rid, name) in CFD_TERMS else {}),
    })
if rows:
    write("results_round3", rows, ["results/round3_agent_summaries.json (structured outputs of N1-N16 and N*V)",
                                  "results/round3_audit_summaries.json (N1A, N3A, N9A, N11A, OPENA, SCANA)",
                                  "scripts: experiments/N*_*.py"], DATA_TERMS_META)

# ---------------------------------------------------------------- 2b''. one-loop drag on LETF fund-years (N3, N3A)
# The pool is the one behind N3's pooled fit (part1_theory.pooled.proxy): fund-years with at least 200 days, drag
# measured against the proxy underlying. Losses are shown as positive % per year.
FY = RES / "N3_volatility_drag_harvest_theory_fund_years.csv"
if FY.exists():
    import numpy as np
    import pandas as pd
    th = pd.read_csv(FY)
    z0 = th[(th.source == "proxy") & (th.n >= 200)]
    # TSLL and NVDL 2023-2026 appear twice in the file (identical rows): 638 rows, 630 fund-years
    z = z0.drop_duplicates(["fund", "year"]).copy()
    CRASH20 = {"GUSH", "DRIP", "NUGT", "DUST", "JNUG", "JDST", "ERX", "ERY"}   # Direxion 3x -> 2x after the 2020-03-31 close
    z["crash2020"] = (z.year == 2020) & z.fund.isin(CRASH20)
    # The exact log drag sum[log(1+Lx) - L log(1+x)] is undefined when a day has 1 + Lx <= 0. Checked against the daily
    # returns and leverage history for all 630 fund-years: only GUSH 2020 (XOP -36.9% on 2020-03-09 at 3x).
    UNDEFINED_EXACT = {("GUSH", 2020)}
    rows = [{"fund": r.fund, "year": int(r.year), "lev": float(r.L), "n_days": int(r.n),
             "theory": -float(r.theory_d2_pct), "actual": -float(r.realized_drag_pct),
             "exact": None if (r.fund, int(r.year)) in UNDEFINED_EXACT else -float(r.exact_pct),
             "crash2020": bool(r.crash2020)} for r in z.itertuples()]
    write("drag_fund_years", rows, ["results/N3_volatility_drag_harvest_theory_fund_years.csv (source=proxy, n>=200, "
                                    "duplicate fund-years dropped)"])

    def drag_fit(d, within=False):
        x, y = d.theory_d2_pct.to_numpy(), d.realized_drag_pct.to_numpy()
        if within:   # demeaned by fund
            x = x - d.groupby("fund").theory_d2_pct.transform("mean").to_numpy()
            y = y - d.groupby("fund").realized_drag_pct.transform("mean").to_numpy()
        X = np.column_stack([np.ones_like(x), x])
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        r2 = 1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        return {"n": int(len(d)), "slope": float(b[1]), "intercept_pct": float(b[0]), "r2": float(r2)}

    n3 = json.load(open(RES / "N3_volatility_drag_harvest.json"))["part1_theory"]["pooled"]["proxy"]["theory_d2_pct"]
    a3 = json.load(open(RES / "N3A_audit.json"))["B_theory_headline"]["pooled_proxy_file_ex_march2020_weeks"]["d2"]
    assert len(z0) == n3["n_fund_years"] and abs(drag_fit(z0)["slope"] - n3["slope"]) < 1e-6   # same pool as N3
    fits = [{"spec": "all", **drag_fit(z), "n_rows_in_file": int(len(z0)), "n_funds": int(z.fund.nunique()),
             "year_min": int(z.year.min()), "year_max": int(z.year.max())},
            {"spec": "ex_crash2020", **drag_fit(z[~z.crash2020])},
            {"spec": "within_fund", **drag_fit(z, within=True)},
            {"spec": "abs_theory_le_10pct", **drag_fit(z[z.theory_d2_pct.abs() <= 10])},
            # N3A's refit keeps the 638 file rows (duplicates included) and drops 2020-03-09..03-31 for the 8 funds only
            {"spec": "ex_march2020_weeks", "n": a3.get("n_fund_years"), "slope": a3["slope"],
             "intercept_pct": a3.get("intercept_pct"), "r2": a3["r2"]}]
    write("drag_fit", fits, ["results/N3_volatility_drag_harvest_theory_fund_years.csv (refit on the 630 distinct fund-years)",
                             "results/N3A_audit.json (B_theory_headline.pooled_proxy_file_ex_march2020_weeks.d2)"])

# ---------------------------------------------------------------- 2c. thermometer identity on real data (V3)
v3 = json.load(open(RES / "V3_identity_table.json"))
rows = []
for r in v3["rows"]:
    if r["split"] != "half":  # disjoint first/second-half split (odd/even shares days and is biased)
        continue
    rows.append({
        "key": f"{r['series']}:{r['set']}:{r['decade']}",
        "series": "原始日收益" if r["series"] == "raw" else "按波动率缩放",
        "set": {"vw12": "12 行业", "size10": "10 个 size 分组", "vw49": "49 行业"}[r["set"]],
        "decade": r["decade"],
        "pred_sqrt_ep": r["P1_sqrt_EPhalf"],
        "pred_kappa": r["P3_kappa_oos"],
        "realised": r["sr_pooled"],
        "se": r["se_sr"],
    })
agree = {k: v3["agreement"][k]["all"] for k in ("raw|half", "volscaled|half")}
rows_meta = [{"key": f"agreement:{k}:{p}", "series": k, "predictor": p,
              "pearson": agree[k][p]["pearson"], "slope_through_origin": agree[k][p]["slope_through_origin"]}
             for k in agree for p in ("P1_sqrt_EPhalf", "P3_kappa_oos")]
write("identity_windows", rows, ["results/V3_identity_table.json (rows, split=half)",
                                "script: experiments/V3_verify_thermometer_identity.py"])
write("identity_agreement", rows_meta, ["results/V3_identity_table.json (agreement, split=half)"])

# ---------------------------------------------------------------- 2d. all rounds in one table (the page shows this one)
ROUND_FILES = ["results_round1", "results_round2", "results_round3"]
allrows = []
for name in ROUND_FILES:
    f = OUT / f"{name}.json"
    if f.exists():
        allrows += json.loads(f.read_text())["rows"]
write("results", allrows, [f"report/dashboard_data/{n}.json" for n in ROUND_FILES], DATA_TERMS_META)

# ---------------------------------------------------------------- 2e. how many variants were tried
def n_variants(path):
    v = json.load(open(path)).get("n_variants_tried")
    return sum(v.values()) if isinstance(v, dict) else (v or 0)


vc = [{"exp": k, "round": 1, "n_variants": v["n_variants_tried"]} for k, v in summ.items()]
vc += [{"exp": k[:2], "round": 2, "n_variants": v["n_variants_tried"]} for k, v in s2.items() if k.startswith("R")]
vc += [{"exp": p.stem[:2], "round": 2, "n_variants": n_variants(p)} for p in sorted(RES.glob("V[1-4]_verify_*.json"))]
r3 = RES / "round3_agent_summaries.json"
if r3.exists():
    for x in json.load(open(r3)):
        for part in ("exp", "ver"):
            if x.get(part) and x[part].get("n_variants_tried") is not None:
                vc.append({"exp": x["id"] + ("V" if part == "ver" else ""), "round": 3, "n_variants": x[part]["n_variants_tried"]})
# Round-3 verifiers did not return a variant count in their structured output; these are the counts each verifier
# logged in its own results/N*V_verify.json (key in brackets). N4's own count (23) is low: N4V estimates ~188 tried,
# so the totals are lower bounds.
VER3_VARIANTS = {"N2V": 60,     # n_variants_N2V: "about 60 verification cuts"
                 "N3V": 200,    # n_variants_verifier
                 "N4V": 43,     # n_variants.N4V_this_script
                 "N5V": 52,     # n_variants_tried_this_verifier
                 "N6V": 25,     # n_variants_this_script
                 "N7V": 64,     # n_variants_this_script 52 + n_variants_scratch_checks 12
                 "N8V": 379,    # n_variants_N8V
                 "N10V": 77,    # n_variants_verification
                 "N12V": 1244,  # n_variants_tried
                 "N13V": 515,   # n_variants_tried
                 "N14V": 243,   # n_variants_tried_by_verifier
                 "N15V": 68,    # n_variants_verifier
                 "N16V": 58}    # verdicts.n_variants_this_verifier
if r3.exists():
    have = {r["exp"] for r in vc}
    vc += [{"exp": k, "round": 3, "n_variants": v} for k, v in VER3_VARIANTS.items() if k not in have]
a3 = RES / "round3_audit_summaries.json"
if a3.exists():
    for x in json.load(open(a3)):
        if x.get("result") and x["result"].get("n_variants_tried") is not None:
            vc.append({"exp": x["id"], "round": 3, "n_variants": x["result"]["n_variants_tried"]})
for rd in (1, 2, 3):
    vc.append({"exp": f"total_round{rd}", "round": rd, "n_variants": sum(r["n_variants"] for r in vc if r["round"] == rd and not str(r["exp"]).startswith("total"))})
vc.append({"exp": "total_all", "round": 0, "n_variants": sum(r["n_variants"] for r in vc if not str(r["exp"]).startswith("total"))})
write("variant_counts", vc, ["results/round1_agent_summaries.json", "results/round2_agent_summaries.json",
                             "results/V*_verify_*.json (n_variants_tried)", "results/round3_agent_summaries.json",
                             "results/round3_audit_summaries.json"])

# ---------------------------------------------------------------- 3. RG flow: crossover horizon and market variance ratio
e5 = json.load(open(RES / "E5_rg_flow.json"))
fs = e5["part_a"]["flow_summary"]["ind49"]
vr = e5["part_a"]["vr"]["MKT"]
rows = []
for era, v in fs.items():
    up = [z["h_cross"] for z in v["own_rel"]["zero_crossings"] if z["direction"] == "neg->pos"]
    vals = v["own_rel"]["values"]
    rows.append({
        "era": era,
        "crossover_days": up[0] if up else None,
        "own_rel_h1": vals[0], "own_rel_h21": vals[4], "own_rel_h252": vals[-1],
        "vr_mkt_2": vr[era]["2"]["vr"], "vr_mkt_21": vr[era]["21"]["vr"], "vr_mkt_252": vr[era]["252"]["vr"],
        "vr_mkt_21_z": vr[era]["21"]["z"],
    })
write("rg_flow", rows, ["results/E5_rg_flow.json (part_a.flow_summary.ind49, part_a.vr.MKT)",
                       "script: experiments/E5_rg_flow.py"])

# ---------------------------------------------------------------- 4. round 4 (builder defined near the top)
# Not added to results.json: its rows have other columns than the round 1-3 rows.
build_round4()
