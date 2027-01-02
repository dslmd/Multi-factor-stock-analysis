"""N2V helper (disabled): completed the Dukascopy 1-minute CFD cache used by N2 (verification only).

In round 3 this script downloaded the business days missing from N2's cache into data/cache_N2V/duka_raw/<inst>/
(one LZMA file per UTC day, seeded random visiting order). It is disabled: the Dukascopy Terms of Use require written
consent for automated download, and none has been granted (DATA_LICENSES.md). Running it only raises. The files it
wrote are local data; numbers built on them are provisional [CFD].
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_terms import dukascopy_blocked  # noqa: E402


def main():
    dukascopy_blocked("1-minute CFD cache completion in experiments/N2V_download.py")


if __name__ == "__main__":
    main()
