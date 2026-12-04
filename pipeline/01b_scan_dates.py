"""Scan date of each of the 159 arrays in the RMA run, from the CEL header.

The scan run is the batch variable for ComBat, and GEO's
metadata doesn't record it, so it is read from the file the scanner wrote. Two CEL formats occur:

- binary v4 (magic byte 64): the DatHeader text line holds the date as mm/dd/yy hh:mm:ss;
- Command Console / "Calvin" (magic byte 59): a parameter named affymetrix-scan-date, stored as
  UTF-16BE text, holds an ISO date (yyyy-mm-ddThh:mm:ssZ).

Output: pipeline/output/gpl570_scan_dates.csv (gsm, gse, file, format, scan_date, scan_year).

Run from the repository root:  pipeline/.venv/bin/python pipeline/01b_scan_dates.py
"""

import gzip
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

DATA = Path("geo-extract/data")
OUT = Path("pipeline/output")

V4_DATE = re.compile(rb"DatHeader=[^\n]*?(\d\d/\d\d/\d\d) \d\d:\d\d:\d\d")
CALVIN_KEY = "affymetrix-scan-date".encode("utf-16-be")
CALVIN_DATE = re.compile(r"(\d{4}-\d\d-\d\d)T")


def scan_date(path: Path) -> tuple[str, str]:
    """Return (format, ISO date) read from the first 64 kB of the decompressed CEL file."""
    with gzip.open(path, "rb") as f:
        head = f.read(1 << 16)
    if head[0] == 64:
        m = V4_DATE.search(head)
        if not m:
            raise ValueError(f"{path}: no date in DatHeader")
        return "v4", datetime.strptime(m.group(1).decode(), "%m/%d/%y").date().isoformat()
    if head[0] == 59:
        i = head.find(CALVIN_KEY)
        if i < 0:
            raise ValueError(f"{path}: no affymetrix-scan-date")
        # the value follows the key; decode a window and take the first ISO date in it
        window = head[i + len(CALVIN_KEY): i + len(CALVIN_KEY) + 120].decode("utf-16-be", "ignore")
        m = CALVIN_DATE.search(window)
        if not m:
            raise ValueError(f"{path}: unreadable affymetrix-scan-date")
        return "calvin", m.group(1)
    raise ValueError(f"{path}: unknown CEL format (first byte {head[0]})")


def main() -> None:
    inputs = pd.read_csv(OUT / "gpl570_rma_inputs.csv", index_col="gsm")
    rows = []
    for gsm, r in inputs.iterrows():
        fmt, date = scan_date(DATA / r["gse"] / "cel" / r["file"])
        rows.append({"gsm": gsm, "gse": r["gse"], "file": r["file"], "format": fmt, "scan_date": date})
    out = pd.DataFrame(rows).set_index("gsm")
    out["scan_year"] = out["scan_date"].str[:4].astype(int)
    assert len(out) == 159
    out.to_csv(OUT / "gpl570_scan_dates.csv")
    print(out["format"].value_counts().to_string())
    print(pd.crosstab(out["scan_year"], out["gse"]).to_string())


if __name__ == "__main__":
    main()
