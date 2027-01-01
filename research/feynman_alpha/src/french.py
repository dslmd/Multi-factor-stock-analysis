"""Parser for Ken French data-library CSV files (multi-section format)."""
from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import pandas as pd


def parse_french_csv(path: str | Path) -> dict[str, pd.DataFrame]:
    """Split a French-library CSV into its sections.

    Returns {section_title: DataFrame}; index is a DatetimeIndex (daily YYYYMMDD,
    monthly YYYYMM -> month-end) or int year for annual blocks. Values are in
    percent as published; missing codes (-99.99, -999) become NaN.
    """
    text = Path(path).read_text(errors="ignore").splitlines()
    sections: dict[str, pd.DataFrame] = {}
    title = "main"
    header = None
    rows: list[str] = []

    def flush():
        nonlocal rows, header
        if header is not None and rows:
            df = pd.read_csv(io.StringIO("\n".join([header] + rows)), skipinitialspace=True)
            first = df.columns[0]
            idx = df[first].astype(str).str.strip()
            df = df.drop(columns=[first])
            if idx.str.len().eq(8).all():
                df.index = pd.to_datetime(idx, format="%Y%m%d")
            elif idx.str.len().eq(6).all():
                df.index = pd.to_datetime(idx, format="%Y%m") + pd.offsets.MonthEnd(0)
            else:
                df.index = idx.astype(int)
            df.columns = [c.strip() for c in df.columns]
            df = df.apply(pd.to_numeric, errors="coerce")
            df = df.mask(df <= -99.99)
            key = title
            k = 2
            while key in sections:
                key = f"{title}#{k}"
                k += 1
            sections[key] = df
        rows = []
        header = None

    for line in text:
        s = line.strip()
        if not s:
            continue
        if s.startswith(","):  # header line
            flush()
            header = "date" + s
            continue
        if re.match(r"^\d{4,8}\s*,", s):
            if header is None:
                continue
            rows.append(s)
            continue
        # a title / comment line
        flush()
        title = s
    flush()
    return sections


def pick(sections: dict[str, pd.DataFrame], pattern: str) -> pd.DataFrame:
    """Return the first section whose title matches regex `pattern` (case-insensitive)."""
    for k, v in sections.items():
        if re.search(pattern, k, flags=re.I):
            return v
    raise KeyError(f"no section matching {pattern!r}; have {list(sections)}")
