import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # the project's src/
sys.path.insert(0, str(Path(__file__).resolve().parent))   # synth_pilot_scan.py sits next to this file
import numpy as np, pandas as pd, core
from synth_pilot_scan import kmp_core, summarize
dec = ["Lo 10","Dec 2","Dec 3","Dec 4","Dec 5","Dec 6","Dec 7","Dec 8","Dec 9","Hi 10"]
vw = core.load("me_vw_d")[dec]; ew = core.load("me_ew_d")[dec]
print("size-decile PAP robustness (Sharpe <=89 | 90-04 | 05-19 | 20-26 ; alpha t 1990-2026)")
for name, Rd, L, gap in [("VW dec1-10", vw, 10, 1), ("VW dec1-10", vw, 10, 2), ("VW dec1-10", vw, 10, 5),
                         ("VW dec3-10", vw[dec[2:]], 10, 1), ("VW dec3-10", vw[dec[2:]], 10, 5), ("VW dec5-10", vw[dec[4:]], 10, 1),
                         ("EW dec1-10", ew, 10, 1), ("VW dec1-10", vw, 5, 2), ("VW dec1-10", vw, 20, 2), ("VW dec3-10", vw[dec[2:]], 20, 5)]:
    D, ppy, win = kmp_core(Rd, "1963-07-01", L, gap=gap)
    sr, at = summarize(D, ppy, "pap")
    srf, atf = summarize(D, ppy, "fac")
    print(f"  {name:11s} L={L:2d} gap={gap} | PAP " + " ".join(f"{v:5.2f}" for v in sr) + f" (a_t {at:5.2f}) | FAC " + " ".join(f"{v:5.2f}" for v in srf))
# structure of the antisymmetric prediction matrix (post-1990, L=10, gap=1), in-sample average for description only
Rd = vw.loc["1990":].dropna(); L, P = 10, 11
lr = np.log1p(Rd.values); cs = np.vstack([np.zeros((1, 10)), np.cumsum(lr, 0)]); st = np.arange(len(Rd)//P)*P
R = np.expm1(cs[st+L]-cs[st]); rk = pd.DataFrame(R).rank(axis=1).values/10; S = rk-rk.mean(1, keepdims=True); Rt = R-R.mean(1, keepdims=True)
Pi = Rt[1:].T @ S[:-1] / (len(S)-1); Pa = 0.5*(Pi-Pi.T)
np.set_printoptions(precision=4, suppress=True, linewidth=160)
print("mean Pi_a (rows = predicted decile 1..10, cols = signal decile 1..10), x1e3, 1990-2026, L=10:")
print(np.round(Pa*1e3, 2))
print("row sums of Pi_a (net 'inflow' of predictability) x1e3:", np.round(Pa.sum(1)*1e3, 2))
