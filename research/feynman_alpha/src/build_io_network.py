"""Build FF49 x FF49 supplier->customer flow matrices from BEA summary Use tables (1997-2023).

Crosswalk FF49 -> BEA summary (71 industries) is a hand-made judgement mapping (coarse!).
A BEA code shared by k FF49 industries is split equally among them.
Output: data/clean/io_ff49_flows.npz with flows[year] = F where F[a, b] = $ of FF-industry a's
output used as intermediate input by FF-industry b (diagonal kept; zero it downstream if needed).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BEA = ROOT / "data/raw/other/bea_io/IOUse_Before_Redefinitions_PRO_1997-2023_Summary.xlsx"
OUT = ROOT / "data/clean"

FF49 = ["Agric", "Food", "Soda", "Beer", "Smoke", "Toys", "Fun", "Books", "Hshld", "Clths", "Hlth", "MedEq",
        "Drugs", "Chems", "Rubbr", "Txtls", "BldMt", "Cnstr", "Steel", "FabPr", "Mach", "ElcEq", "Autos", "Aero",
        "Ships", "Guns", "Gold", "Mines", "Coal", "Oil", "Util", "Telcm", "PerSv", "BusSv", "Hardw", "Softw",
        "Chips", "LabEq", "Paper", "Boxes", "Trans", "Whlsl", "Rtail", "Meals", "Banks", "Insur", "RlEst", "Fin",
        "Other"]

CROSSWALK = {
    "Agric": ["111CA", "113FF"], "Food": ["311FT"], "Soda": ["311FT"], "Beer": ["311FT"], "Smoke": ["311FT"],
    "Toys": ["339"], "Fun": ["512", "711AS", "713"], "Books": ["323", "511"], "Hshld": ["337", "325", "339"],
    "Clths": ["315AL"], "Hlth": ["621", "622", "623"], "MedEq": ["339", "334"], "Drugs": ["325"],
    "Chems": ["325"], "Rubbr": ["326"], "Txtls": ["313TT"], "BldMt": ["327", "321", "332"], "Cnstr": ["23"],
    "Steel": ["331"], "FabPr": ["332"], "Mach": ["333"], "ElcEq": ["335"], "Autos": ["3361MV"],
    "Aero": ["3364OT"], "Ships": ["3364OT"], "Guns": ["332", "3364OT"], "Gold": ["212"], "Mines": ["212"],
    "Coal": ["212"], "Oil": ["211", "324", "213", "486"], "Util": ["22"], "Telcm": ["513"],
    "PerSv": ["81", "61", "624"], "BusSv": ["561", "5412OP", "5411", "562", "532RL", "514", "55"],
    "Hardw": ["334"], "Softw": ["511", "5415", "514"], "Chips": ["334"], "LabEq": ["334"], "Paper": ["322"],
    "Boxes": ["322"], "Trans": ["481", "482", "483", "484", "485", "487OS", "493"], "Whlsl": ["42"],
    "Rtail": ["441", "445", "452", "4A0"], "Meals": ["722", "721"], "Banks": ["521CI"], "Insur": ["524"],
    "RlEst": ["ORE", "HS"], "Fin": ["523", "525"], "Other": [],
}


def mapping_matrix(codes: list[str]) -> np.ndarray:
    """M[k, a] = share of BEA code k assigned to FF industry a (columns sum over a to 1 per code)."""
    M = np.zeros((len(codes), len(FF49)))
    idx = {c: i for i, c in enumerate(codes)}
    for a, ind in enumerate(FF49):
        for c in CROSSWALK[ind]:
            M[idx[c], a] = 1.0
    rs = M.sum(1, keepdims=True)
    rs[rs == 0] = 1
    return M / rs


def read_use(year: str):
    df = pd.read_excel(BEA, sheet_name=year, header=None)
    rows = df.iloc[7:, 0].astype(str).str.strip()
    cols = df.iloc[5, 2:].astype(str).str.strip()
    # intermediate block: commodities (rows) x industries (cols) with matching codes
    row_codes = [r for r in rows if r not in ("nan",)]
    ind_codes = [c for c in cols if c not in ("nan",)]
    common = [c for c in ind_codes if c in set(row_codes)]
    body = df.iloc[7:, 2:]
    body.index = rows.values
    body.columns = cols.values
    U = body.loc[common, common].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    U = U.loc[~U.index.duplicated(), ~U.columns.duplicated()]
    return U


def main():
    flows = {}
    for year in [str(y) for y in range(1997, 2024)]:
        U = read_use(year)
        codes = list(U.index)
        missing = sorted({c for v in CROSSWALK.values() for c in v} - set(codes))
        if missing:
            print(year, "missing codes", missing)
        M = mapping_matrix(codes)
        F = M.T @ U.values @ M  # FF a supplies FF b
        flows[year] = F
    np.savez_compressed(OUT / "io_ff49_flows.npz", industries=np.array(FF49), **{f"y{k}": v for k, v in flows.items()})
    F = flows["2017"]
    off = F - np.diag(np.diag(F))
    top = np.dstack(np.unravel_index(np.argsort(-off.ravel())[:15], off.shape))[0]
    print("top supplier->customer links 2017:")
    for a, b in top:
        print(f"  {FF49[a]:6s} -> {FF49[b]:6s} {off[a, b]:,.0f}")


if __name__ == "__main__":
    main()
