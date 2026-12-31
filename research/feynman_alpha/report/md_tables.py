"""Print markdown tables for REPORT.md from report/dashboard_data/*.json (so numbers are not retyped).

    python3 report/md_tables.py results_round1
    python3 report/md_tables.py results_round2
    python3 report/md_tables.py results_round3
"""
import json
import sys
from pathlib import Path

D = Path(__file__).resolve().parent / "dashboard_data"
F = {"m": "月", "w": "周", "d": "日", "10d": "10 天", "event": "事件", "h": "小时", "5m": "5 分钟", "id": "日内",
     "on": "隔夜", "y": "年"}


def f(x, p=2):
    return "" if x is None else f"{x:.{p}f}"


def results(name):
    rows = json.loads((D / f"{name}.json").read_text())["rows"]
    out = ["| 图 | 检验什么 | 频率 | 验证期 | Sharpe 验证期 | Sharpe 2015-2026 | alpha t | break-even (bp) | 首轮结论 | 核验后 | 原因 |",
           "|---|---|---|---|---:|---:|---:|---:|---|---|---|"]
    for r in rows:
        out.append(f"| {r['diagram']} | {r['test']} | {F.get(r['freq'], r['freq'])} | {r.get('valid', '')} | "
                   f"{f(r['sr_valid'])} | {f(r['sr_recent'])} | {f(r['alpha_t'], 1)} | {f(r['breakeven_bps'], 1)} | "
                   f"{r['verdict']} | **{r.get('final', '')}** | {r.get('final_why', '')} |")
    return "\n".join(out)


if __name__ == "__main__":
    print(results(sys.argv[1] if len(sys.argv) > 1 else "results_round1"))
