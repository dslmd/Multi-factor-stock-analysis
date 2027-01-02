import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # the project's src/
sys.path.insert(0, str(Path(__file__).resolve().parent))   # synth_pilot_scan.py sits next to this file
import core
from synth_pilot_scan import kmp_core, summarize
ff = core.load("sbm25_vw_d")
no_small = [c for c in ff.columns if not (c.startswith("SMALL") or c.startswith("ME1 "))]
no_small2 = [c for c in no_small if not c.startswith("ME2 ")]
print("FF25 PAP top-3 (Sharpe <=89 | 90-04 | 05-19 | 20-26 ; alpha t 1990-2026)")
for name, cols, L, gap in [("all25", list(ff.columns), 20, 1), ("all25", list(ff.columns), 20, 5), ("drop ME1 (20)", no_small, 20, 1),
                           ("drop ME1 (20)", no_small, 20, 5), ("drop ME1-2 (15)", no_small2, 20, 1)]:
    D, ppy, win = kmp_core(ff[cols], "1963-07-01", L, gap=gap)
    sr, at = summarize(D, ppy, "pap")
    print(f"  {name:15s} N={len(cols)} L={L} gap={gap} | PAP " + " ".join(f"{v:5.2f}" for v in sr) + f" (a_t {at:5.2f})")
