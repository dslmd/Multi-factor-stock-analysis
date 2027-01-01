"""N2V helper: complete the Dukascopy 1-minute CFD cache used by N2 (verification only).

Writes ONLY to data/cache_N2V/duka_raw/<inst>/ (N2's cache is read, never modified).
Days already present in N2's cache are skipped. Visit order is a seeded random shuffle, round-robin across
years, so a partial download is an unbiased subsample of the missing days.
Usage: python3 experiments/N2V_download.py USA500IDXUSD 2014-01-02 2024-03-29 [workers]
"""
from __future__ import annotations

import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
N2RAW = ROOT / "data" / "cache_N2" / "duka_raw"
OUT = ROOT / "data" / "cache_N2V" / "duka_raw"


def main():
    inst = sys.argv[1]
    start, end = sys.argv[2], sys.argv[3]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    out = OUT / inst
    out.mkdir(parents=True, exist_ok=True)
    have = {p.stem for p in (N2RAW / inst).glob("*.bi5")} if (N2RAW / inst).exists() else set()
    days = [d for d in pd.bdate_range(start, end) if f"{d:%Y%m%d}" not in have]
    random.Random(11).shuffle(days)
    by_year: dict[int, list] = {}
    for d in days:
        by_year.setdefault(d.year, []).append(d)
    order = []
    while any(by_year.values()):
        for yr in sorted(by_year):
            if by_year[yr]:
                order.append(by_year[yr].pop(0))
    loc = threading.local()
    t0 = time.time()
    cnt = {"ok": 0, "skip": 0, "fail": 0, "404": 0}
    lock = threading.Lock()

    def job(d):
        f = out / f"{d:%Y%m%d}.bi5"
        if f.exists():
            st = "skip"
        else:
            st = "fail"
            url = (f"https://datafeed.dukascopy.com/datafeed/{inst}/{d.year}/{d.month - 1:02d}/{d.day:02d}/"
                   "BID_candles_min_1.bi5")
            for attempt in range(4):
                try:
                    if not hasattr(loc, "s"):
                        loc.s = requests.Session()
                        loc.s.headers["User-Agent"] = "Mozilla/5.0"
                    r = loc.s.get(url, timeout=40)
                    if r.status_code == 200:
                        tmp = f.with_suffix(".tmp")
                        tmp.write_bytes(r.content)
                        tmp.rename(f)
                        st = "ok"
                        break
                    if r.status_code == 404:
                        f.write_bytes(b"")
                        st = "404"
                        break
                except Exception:   # noqa: BLE001
                    loc.__dict__.pop("s", None)
                time.sleep(2 + 4 * attempt)
        with lock:
            cnt[st] += 1
            n = sum(cnt.values())
            if n % 50 == 0:
                print(f"[{time.time() - t0:7.0f}s] {inst} {n}/{len(order)} {cnt}", flush=True)
        return st

    print(f"{inst}: {len(order)} missing business days to fetch", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(job, order))
    print(f"done {inst} {cnt} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
