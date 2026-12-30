"""Collect the numbers shown in the report page into small JSON files ({rows, meta}).

Every number is read from a results file written by an experiment script. Typed in by hand: the Chinese
labels, the curated choice of which variants to show, and the post-verification verdicts (FINAL, PICKS2),
which are one-line summaries of the verifier outputs with the source experiment named in brackets.

    python3 report/build_dashboard_data.py      # writes report/dashboard_data/*.json
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "report" / "dashboard_data"
OUT.mkdir(parents=True, exist_ok=True)
CODE = Path(__file__).read_text()


def clean(x):
    if isinstance(x, float):
        if x != x or x in (float("inf"), float("-inf")):
            return None
        return round(x, 4)
    if x == -99:
        return None
    return x


def write(name, rows, inputs):
    meta = [{"label": "build_dashboard_data.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": ", ".join(inputs)}]
    rows = [{k: clean(v) for k, v in r.items()} for r in rows]
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False, indent=1))
    print(name, len(rows))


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
write("results", allrows, [f"report/dashboard_data/{n}.json" for n in ROUND_FILES])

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
for rd in (1, 2, 3):
    vc.append({"exp": f"total_round{rd}", "round": rd, "n_variants": sum(r["n_variants"] for r in vc if r["round"] == rd and not str(r["exp"]).startswith("total"))})
vc.append({"exp": "total_all", "round": 0, "n_variants": sum(r["n_variants"] for r in vc if not str(r["exp"]).startswith("total"))})
write("variant_counts", vc, ["results/round1_agent_summaries.json", "results/round2_agent_summaries.json",
                             "results/V*_verify_*.json (n_variants_tried)", "results/round3_agent_summaries.json"])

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
