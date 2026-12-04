"""SHA-256 of every Affymetrix CEL file's decompressed content.

Two arrays are the same array when their decompressed bytes are identical. Hashing the .gz file
instead would miss copies compressed with different settings or gzip metadata (name, mtime).

Output: pipeline/cel_content_sha256.tsv, no header, columns sha256 / gse / file, sorted by gse
then file. 01_rma_gpl570.R reads it to drop the GSE6364 arrays that are copies of GSE51981 ones.

Run from the repository root:  pipeline/.venv/bin/python pipeline/00_cel_hashes.py
"""

import gzip
import hashlib
from pathlib import Path

DATA = Path("geo-extract/data")
SERIES = ["GSE25628", "GSE51981", "GSE6364"]
OUT = Path("pipeline/cel_content_sha256.tsv")
EXPECTED = {"GSE25628": 22, "GSE51981": 148, "GSE6364": 37}


def content_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with gzip.open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    rows = []
    for gse in SERIES:
        files = sorted((DATA / gse / "cel").glob("*.CEL.gz"))
        assert len(files) == EXPECTED[gse], (gse, len(files))
        rows += [(content_sha256(f), gse, f.name) for f in files]
    OUT.write_text("".join(f"{h}\t{g}\t{n}\n" for h, g, n in rows))

    by_hash: dict[str, list[str]] = {}
    for h, g, n in rows:
        by_hash.setdefault(h, []).append(f"{g}/{n}")
    dups = {h: v for h, v in by_hash.items() if len(v) > 1}
    print(f"{len(rows)} CEL files, {len(by_hash)} distinct contents, {len(dups)} duplicated contents")
    pairs = {tuple(sorted(x.split("/")[0] for x in v)) for v in dups.values()}
    print("series involved in duplicates:", pairs)


if __name__ == "__main__":
    main()
