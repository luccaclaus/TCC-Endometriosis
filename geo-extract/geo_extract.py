#!/usr/bin/env python3
"""
geo-extract - pull metadata and expression matrices out of NCBI GEO Series (GSE).

For each accession it produces an analysis-ready bundle:

    <outdir>/<GSE>/
        GSE_series_metadata.json        study-level fields (title, summary, design, ...)
        GSE_series_metadata.txt         the same, human readable
        GSE_samples.csv                 tidy design table, one row per sample
        GSE_expression_matrix.csv.gz    features x samples
        GSE_expression_matrix_log2.csv.gz    (--log2)
        GSE_gene_matrix.csv.gz          probes collapsed to gene symbols (--collapse)
        GSE_expression_matrix_annotated.csv.gz   matrix with gene columns in front
        GSE_platform_<GPL>_probe_to_gene.csv.gz  probe -> gene mapping
        GSE_qc_report.txt / .json       shape, missingness, scale, per-sample stats
        GSE_qc_plots.png                distributions, missingness, PCA, correlation
        GSE_supplementary_files.txt     supplementary file inventory (URLs + sizes)
        GSE.xlsx                        everything in one workbook
        GSE_manifest.json               URLs, sizes, md5s, options - for reproducibility
        raw/                            cached downloads (re-runs are offline)

Command line
------------
    ./geo-extract GSE1297
    ./geo-extract GSE1297 GSE52778 --collapse maxmean --log2
    ./geo-extract GSE52778 --supp auto          # RNA-seq: parse a supplementary count matrix
    ./geo-extract GSE1297 --metadata-only       # skip the expression table
    ./geo-extract --from-file accessions.txt -o ~/Desktop/geo-data

Python / notebook
-----------------
    from geo_extract import load_series
    result = load_series("GSE1297", write=False)   # nothing touches disk
    d = result.datasets[0]
    d.samples     # pandas DataFrame, samples x metadata
    d.matrix      # pandas DataFrame, features x samples
    d.series      # dict of study-level metadata
    d.qc          # dict of quality-control numbers

Data sources, in the order they are tried
-----------------------------------------
1. https://ftp.ncbi.nlm.nih.gov/geo/series/<bucket>/<GSE>/matrix/  (series matrix files)
2. .../soft/<GSE>_family.soft.gz                                   (when no matrix file exists)
3. GEOparse                                                        (last-resort parser)
4. NCBI-generated RNA-seq counts, then .../suppl/                  (when the matrix table is empty)

Only the ftp.ncbi.nlm.nih.gov host is reliable for scripted access; the
www.ncbi.nlm.nih.gov CGI endpoints sit behind a reCAPTCHA that can return an HTML
challenge page instead of data, so every download is checked for gzip magic bytes
before it is parsed.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import re
import shutil
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

__version__ = "1.0.0"

FTP_BASE = "https://ftp.ncbi.nlm.nih.gov/geo"
COUNTS_CGI = "https://www.ncbi.nlm.nih.gov/geo/download/"
GZIP_MAGIC = b"\x1f\x8b"
USER_AGENT = f"geo-extract/{__version__} (python-requests; https://www.ncbi.nlm.nih.gov/geo/)"
TIMEOUT = (30, 300)
NA_STRINGS = ("", "null", "NULL", "NA", "N/A", "n/a", "NaN", "nan", "#N/A", "None", "none", "-")

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

try:
    import openpyxl  # noqa: F401  (imported for the availability check only)

    HAVE_OPENPYXL = True
except ImportError:
    HAVE_OPENPYXL = False

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False


# --------------------------------------------------------------------------------------
# messages
# --------------------------------------------------------------------------------------

VERBOSITY = 1
_WARNINGS: list[str] = []


def log(message: str, level: int = 1) -> None:
    if VERBOSITY >= level:
        print(message, flush=True)


def warn(message: str) -> None:
    _WARNINGS.append(message)
    print(f"  ! {message}", file=sys.stderr, flush=True)


def reset_warnings() -> list[str]:
    previous = list(_WARNINGS)
    _WARNINGS.clear()
    return previous


def human_bytes(size: float | None) -> str:
    if size is None:
        return "unknown size"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


class GEOError(RuntimeError):
    """Raised when a series cannot be retrieved or parsed at all."""


# --------------------------------------------------------------------------------------
# accession -> URL helpers
# --------------------------------------------------------------------------------------

def normalise_accession(value: str) -> str:
    accession = value.strip().upper()
    if not re.fullmatch(r"GSE\d+", accession):
        raise ValueError(f"{value!r} is not a GEO Series accession (expected something like GSE52778)")
    return accession


def accession_bucket(accession: str) -> str:
    """GEO groups records in directories of 1000: GSE52778 -> GSE52nnn, GPL96 -> GPLnnn."""
    match = re.fullmatch(r"([A-Z]+)(\d+)", accession.strip().upper())
    if not match:
        raise ValueError(f"cannot bucket accession {accession!r}")
    letters, digits = match.groups()
    return f"{letters}{digits[:-3]}nnn" if len(digits) > 3 else f"{letters}nnn"


def series_dir_url(gse: str) -> str:
    return f"{FTP_BASE}/series/{accession_bucket(gse)}/{gse}"


def platform_dir_url(gpl: str) -> str:
    return f"{FTP_BASE}/platforms/{accession_bucket(gpl)}/{gpl}"


# --------------------------------------------------------------------------------------
# HTTP layer
# --------------------------------------------------------------------------------------

def make_session() -> requests.Session:
    """A session that retries on the transient failures NCBI actually returns."""
    session = requests.Session()
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=1.5,
        status_forcelist=(408, 429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "HEAD"}),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_maxsize=8)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": USER_AGENT})
    return session


def remote_size(session: requests.Session, url: str) -> int | None:
    try:
        response = session.head(url, timeout=TIMEOUT, allow_redirects=True)
    except requests.RequestException:
        return None
    if response.status_code != 200:
        return None
    length = response.headers.get("Content-Length")
    return int(length) if length and length.isdigit() else None


def md5sum(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def looks_like_gzip(path: Path) -> bool:
    with open(path, "rb") as handle:
        return handle.read(2) == GZIP_MAGIC


def download(
    session: requests.Session,
    url: str,
    dest: Path,
    refresh: bool = False,
    require_gzip: bool = False,
    log_level: int = 1,
) -> Path:
    """Stream `url` to `dest`, reusing the cached file when its size already matches."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected = remote_size(session, url)

    if dest.exists() and not refresh:
        actual = dest.stat().st_size
        if expected is None or actual == expected:
            log(f"  cached   {dest.name} ({human_bytes(actual)})", 2)
            return dest
        log(f"  stale    {dest.name} ({human_bytes(actual)} != {human_bytes(expected)}), re-downloading", 2)

    log(f"  GET      {dest.name} ({human_bytes(expected)})", log_level)
    temporary = dest.with_name(dest.name + ".part")
    try:
        with session.get(url, stream=True, timeout=TIMEOUT) as response:
            response.raise_for_status()
            total = int(response.headers.get("Content-Length") or 0) or None
            bar = tqdm(total=total, unit="B", unit_scale=True, unit_divisor=1024,
                       desc=f"  {dest.name[:38]:38}", leave=False) if tqdm and total else None
            written = 0
            next_report = 10
            with open(temporary, "wb") as handle:
                for chunk in response.iter_content(chunk_size=1 << 18):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    written += len(chunk)
                    if bar is not None:
                        bar.update(len(chunk))
                    elif total and VERBOSITY >= 1:
                        percent = written * 100 // total
                        if percent >= next_report:
                            log(f"           {percent}% ({human_bytes(written)})")
                            next_report = percent - percent % 10 + 10
            if bar is not None:
                bar.close()
    except requests.RequestException as exc:
        temporary.unlink(missing_ok=True)
        raise GEOError(f"download failed for {url}: {exc}") from exc

    if require_gzip and not looks_like_gzip(temporary):
        with open(temporary, "rb") as handle:
            head = handle.read(400).decode("utf-8", "replace")
        temporary.unlink(missing_ok=True)
        hint = " (NCBI answered with an HTML/reCAPTCHA page instead of the file)" if "<" in head else ""
        raise GEOError(f"{url} did not return gzip data{hint}")

    temporary.replace(dest)
    return dest


LINK_RE = re.compile(r'<a\s+href="([^"]+)"', re.IGNORECASE)


def list_remote_dir(session: requests.Session, url: str) -> list[str]:
    """File names in an NCBI FTP-over-HTTPS directory listing (empty list if absent)."""
    listing_url = url if url.endswith("/") else url + "/"
    try:
        response = session.get(listing_url, timeout=TIMEOUT)
    except requests.RequestException as exc:
        warn(f"could not list {listing_url}: {exc}")
        return []
    if response.status_code == 404:
        return []
    if not response.ok:
        warn(f"could not list {listing_url}: HTTP {response.status_code}")
        return []
    names = []
    for href in LINK_RE.findall(response.text):
        if href.startswith(("/", "?", "..", "http://", "https://", "#")):
            continue
        names.append(href.rstrip("/"))
    return sorted(set(names))


# --------------------------------------------------------------------------------------
# SOFT / series-matrix parsing
# --------------------------------------------------------------------------------------

def _soft_unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        value = value[1:-1]
    return value.strip()


def _split_soft_row(line: str) -> tuple[str, list[str]]:
    """'!Sample_title\\t"A"\\t"B"' -> ('title', ['A', 'B'])"""
    parts = line.split("\t")
    key = parts[0].lstrip("!").strip()
    for prefix in ("Series_", "Sample_", "Platform_"):
        if key.startswith(prefix):
            key = key[len(prefix):]
            break
    return key, [_soft_unquote(part) for part in parts[1:]]


def _read_expression_table(handle) -> pd.DataFrame:
    """Read the table that follows !series_matrix_table_begin from an open text handle."""
    try:
        frame = pd.read_csv(
            handle,
            sep="\t",
            index_col=0,
            quotechar='"',
            na_values=list(NA_STRINGS),
            keep_default_na=True,
            low_memory=False,
        )
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    except pd.errors.ParserError as exc:
        warn(f"expression table could not be parsed: {exc}")
        return pd.DataFrame()

    frame.index = pd.Index([str(value).strip().strip('"') for value in frame.index], name="ID_REF")
    frame = frame[~frame.index.str.startswith("!")]
    frame.columns = [str(column).strip().strip('"') for column in frame.columns]
    frame = frame.loc[:, [c for c in frame.columns if c and not c.lower().startswith("unnamed")]]
    for column in frame.columns:
        if frame[column].dtype == object:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def _read_soft_table(handle, end_marker: str, numeric: bool = False) -> pd.DataFrame:
    """Read a SOFT sub-table (platform or sample) up to its !..._table_end marker."""
    lines: list[str] = []
    for raw_line in handle:
        line = raw_line.rstrip("\r\n")
        if line.lower().startswith(end_marker):
            break
        if line:
            lines.append(line)
    if len(lines) < 2:
        return pd.DataFrame()
    frame = pd.read_csv(
        io.StringIO("\n".join(lines)),
        sep="\t",
        index_col=0,
        dtype=None if numeric else str,
        na_values=list(NA_STRINGS),
        low_memory=False,
    )
    frame.index = pd.Index([str(value).strip() for value in frame.index])
    frame.columns = [str(column).strip() for column in frame.columns]
    return frame


@dataclass
class SeriesMatrix:
    """One parsed *_series_matrix.txt.gz file (GEO writes one per platform)."""

    path: Path
    series: dict[str, list[str]] = field(default_factory=dict)
    sample_fields: dict[str, list[list[str]]] = field(default_factory=dict)
    matrix: pd.DataFrame = field(default_factory=pd.DataFrame)
    platform: str | None = None


def parse_series_matrix(path: Path, want_matrix: bool = True) -> SeriesMatrix:
    result = SeriesMatrix(path=path)
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            lowered = line.lower()
            if lowered.startswith("!series_matrix_table_begin"):
                if want_matrix:
                    result.matrix = _read_expression_table(handle)
                break
            if line.startswith("!Series_"):
                key, values = _split_soft_row(line)
                values = [value for value in values if value]
                if values:
                    result.series.setdefault(key, []).extend(values)
            elif line.startswith("!Sample_"):
                key, values = _split_soft_row(line)
                result.sample_fields.setdefault(key, []).append(values)

    platforms = result.sample_fields.get("platform_id") or result.series.get("platform_id")
    if platforms:
        first = platforms[0]
        candidate = first[0] if isinstance(first, list) and first else (first if isinstance(first, str) else None)
        if candidate:
            result.platform = candidate.strip()
    return result


def parse_soft_family(
    path: Path,
    want_platform_tables: bool = True,
    want_sample_tables: bool = False,
) -> tuple[dict[str, list[str]], dict[str, dict[str, list[str]]], dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Parse <GSE>_family.soft.gz -> (series, samples, platform_tables, sample_tables)."""
    series: dict[str, list[str]] = {}
    samples: dict[str, dict[str, list[str]]] = {}
    platform_tables: dict[str, pd.DataFrame] = {}
    sample_tables: dict[str, pd.DataFrame] = {}
    entity_kind: str | None = None
    entity_id: str | None = None

    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            if line.startswith("^"):
                head, _, value = line[1:].partition("=")
                entity_kind = head.strip().upper()
                entity_id = value.strip()
                if entity_kind == "SAMPLE" and entity_id:
                    samples.setdefault(entity_id, {})
                continue
            lowered = line.lower()
            if lowered.startswith("!platform_table_begin"):
                table = _read_soft_table(handle, "!platform_table_end")
                if want_platform_tables and entity_id and not table.empty:
                    platform_tables[entity_id] = table
                continue
            if lowered.startswith("!sample_table_begin"):
                table = _read_soft_table(handle, "!sample_table_end", numeric=True)
                if want_sample_tables and entity_id and not table.empty:
                    sample_tables[entity_id] = table
                continue
            if not line.startswith("!"):
                continue
            key, _, value = line[1:].partition("=")
            key = key.strip()
            value = _soft_unquote(value)
            if not value:
                continue
            if key.startswith("Series_"):
                series.setdefault(key[len("Series_"):], []).append(value)
            elif key.startswith("Sample_") and entity_kind == "SAMPLE" and entity_id:
                samples[entity_id].setdefault(key[len("Sample_"):], []).append(value)

    return series, samples, platform_tables, sample_tables


# --------------------------------------------------------------------------------------
# sample metadata -> tidy design table
# --------------------------------------------------------------------------------------

CHARACTERISTIC_RE = re.compile(r"^characteristics_ch\d+$")

FRONT_COLUMNS = ("geo_accession", "title", "source_name_ch1", "organism_ch1", "molecule_ch1",
                 "library_strategy", "library_selection", "instrument_model", "platform_id")
BACK_COLUMNS = ("description", "treatment_protocol_ch1", "growth_protocol_ch1", "extract_protocol_ch1",
                "label_ch1", "label_protocol_ch1", "hyb_protocol", "scan_protocol", "data_processing",
                "data_row_count", "type", "channel_count", "taxid_ch1", "status", "submission_date",
                "last_update_date", "series_id", "relation", "supplementary_file", "contact_name",
                "contact_email", "contact_institute", "contact_department", "contact_address",
                "contact_city", "contact_state", "contact_zip_postal_code", "contact_country",
                "contact_laboratory", "contact_phone", "contact_web_link")
SLIM_KEEP = set(FRONT_COLUMNS) | {"relation", "library_strategy", "characteristics_raw"}


def slugify(text: str) -> str:
    slug = re.sub(r"[^0-9a-zA-Z]+", "_", str(text).strip().lower()).strip("_")
    return slug or "field"


def _split_characteristic(item: str) -> list[tuple[str | None, str]]:
    """'sex: male' -> [('sex', 'male')]; 'tissue: lung; age: 40' -> two pairs; 'male' -> [(None, 'male')]."""
    chunks = [item]
    if ";" in item:
        pieces = [piece.strip() for piece in item.split(";") if piece.strip()]
        if len(pieces) > 1 and all(":" in piece for piece in pieces):
            chunks = pieces
    pairs: list[tuple[str | None, str]] = []
    for chunk in chunks:
        match = re.match(r"^\s*([^:]{1,60}?)\s*:\s*(.+?)\s*$", chunk)
        if match:
            pairs.append((slugify(match.group(1)), match.group(2).strip()))
        else:
            pairs.append((None, chunk.strip()))
    return pairs


def records_from_columnar(sample_fields: dict[str, list[list[str]]]) -> list[dict[str, list[str]]]:
    """Series-matrix headers are one row per field; flip them into one record per sample."""
    if not sample_fields:
        return []
    n_samples = max((len(row) for rows in sample_fields.values() for row in rows), default=0)
    records: list[dict[str, list[str]]] = [{} for _ in range(n_samples)]
    for key, rows in sample_fields.items():
        for row in rows:
            for index in range(n_samples):
                value = row[index].strip() if index < len(row) else ""
                if value:
                    records[index].setdefault(key, []).append(value)
    return records


def tidy_sample_table(records: Sequence[dict[str, list[str]]], slim: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """Build the design table. Returns (table, names of columns derived from characteristics)."""
    rows: list[dict[str, str]] = []
    characteristic_columns: list[str] = []

    for record in records:
        row: dict[str, str] = {}
        raw_characteristics: list[str] = []
        for key, values in record.items():
            if CHARACTERISTIC_RE.match(key):
                raw_characteristics.extend(values)
                for item in values:
                    for name, value in _split_characteristic(item):
                        column = name or f"{key}_unlabelled"
                        if column in row and row[column] != value:
                            suffix = 2
                            while f"{column}_{suffix}" in row and row[f"{column}_{suffix}"] != value:
                                suffix += 1
                            column = f"{column}_{suffix}"
                        row[column] = value
                        if column not in characteristic_columns:
                            characteristic_columns.append(column)
            else:
                row[slugify(key)] = "; ".join(dict.fromkeys(values))
        if raw_characteristics:
            row["characteristics_raw"] = "; ".join(raw_characteristics)
        rows.append(row)

    table = pd.DataFrame(rows)
    if table.empty:
        return table, characteristic_columns

    front = [column for column in FRONT_COLUMNS if column in table.columns]
    back = [column for column in BACK_COLUMNS if column in table.columns]
    middle = [column for column in table.columns if column not in front and column not in back]
    middle.sort(key=lambda column: (column not in characteristic_columns, column))
    table = table[front + middle + back]

    if slim:
        keep = [c for c in table.columns if c in SLIM_KEEP or c in characteristic_columns]
        table = table[keep]

    if "geo_accession" in table.columns:
        table = table.set_index("geo_accession")
        table.index.name = "geo_accession"
    return table, [column for column in characteristic_columns if column in table.columns]


FACTOR_PRIORITY = ("group", "condition", "treat", "disease", "diagnos", "status", "genotype", "agent",
                   "dose", "time", "stage", "grade", "tissue", "cell_type", "cell_line", "phenotype",
                   "infect", "stimul", "knockout", "sirna", "compound", "subtype", "response", "strain")
FACTOR_DEPRIORITY = {"sex", "gender", "age", "race", "ethnicity", "donor", "patient", "subject", "id",
                     "replicate", "batch", "rin", "pmi", "barcode", "individual", "well", "run"}


def _factor_rank(column: str) -> int:
    """-1 = looks like the experimental factor, +1 = looks like a demographic covariate."""
    if set(column.split("_")) & FACTOR_DEPRIORITY:
        return 1
    if any(token in column for token in FACTOR_PRIORITY):
        return -1
    return 0


def design_candidates(table: pd.DataFrame, characteristic_columns: Sequence[str]) -> list[dict[str, Any]]:
    """Columns that look like experimental groups: few distinct values, more than one, not unique per sample."""
    candidates = []
    n_samples = len(table)
    pool = [c for c in characteristic_columns if c in table.columns]
    pool += [c for c in ("source_name_ch1", "title", "library_strategy", "organism_ch1") if c in table.columns]
    for column in dict.fromkeys(pool):
        values = table[column].astype(str).str.strip()
        values = values[values.ne("") & values.ne("nan")]
        distinct = values.nunique()
        if distinct < 2 or distinct >= max(n_samples, 2):
            continue
        if distinct > max(12, n_samples // 2):
            continue
        counts = values.value_counts()
        candidates.append({
            "column": column,
            "n_levels": int(distinct),
            "levels": {str(k): int(v) for k, v in counts.items()},
            "balanced": bool(counts.nunique() == 1),
        })
    candidates.sort(key=lambda item: (_factor_rank(item["column"]), not item["balanced"], item["n_levels"]))
    return candidates


# --------------------------------------------------------------------------------------
# platform (probe -> gene) annotation
# --------------------------------------------------------------------------------------

SYMBOL_HEADERS = ("gene symbol", "gene_symbol", "genesymbol", "symbol", "gene_symbols", "ilmn_gene",
                  "gene name", "gene_name", "genename", "gene", "official_symbol", "hgnc_symbol")
TITLE_HEADERS = ("gene title", "gene_title", "definition", "description", "gene description",
                 "gene_description", "unigene title", "product")
ENTREZ_HEADERS = ("gene id", "gene_id", "entrez_gene_id", "entrez gene id", "entrez_gene", "geneid",
                  "locuslink_id", "entrezgeneid")
ENSEMBL_HEADERS = ("ensembl_id", "ensembl", "ensembl gene id", "ensembl_gene_id", "ensg")
ASSIGNMENT_HEADERS = ("gene_assignment", "gene assignment", "mrna_assignment")


@dataclass
class PlatformAnnotation:
    platform: str
    source: str
    table: pd.DataFrame
    symbol: pd.Series | None = None
    symbol_all: pd.Series | None = None
    title: pd.Series | None = None
    entrez: pd.Series | None = None
    ensembl: pd.Series | None = None

    @property
    def n_probes(self) -> int:
        return len(self.table)

    @property
    def n_mapped(self) -> int:
        if self.symbol is None:
            return 0
        return int(self.symbol.notna().sum())


def _match_header(columns: dict[str, str], candidates: Iterable[str]) -> str | None:
    for candidate in candidates:
        if candidate in columns:
            return columns[candidate]
    return None


def _clean_symbol(value: Any) -> Any:
    """GEO packs multi-gene probes as 'MIR4640///DDR1'; keep the first, drop placeholders."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip().strip('"')
    if not text or text.lower() in {"nan", "none", "null", "---", "--", "-", "n/a", "na"}:
        return None
    for separator in ("///", "//", "|", ";", ","):
        if separator in text:
            text = text.split(separator)[0].strip()
            break
    return text or None


def _symbol_from_assignment(value: Any) -> Any:
    """Affymetrix ST arrays: 'NM_001 // DDR1 // discoidin ... // 6p21 // 780 /// ...'."""
    if value is None or not isinstance(value, str):
        return None
    first = value.split("///")[0]
    parts = [part.strip() for part in first.split("//")]
    if len(parts) >= 2 and parts[1] and parts[1] not in {"---", "-"}:
        return parts[1]
    return None


def build_annotation(platform: str, table: pd.DataFrame, source: str) -> PlatformAnnotation:
    table = table[~table.index.duplicated(keep="first")]
    columns = {str(column).strip().lower(): column for column in table.columns}

    annotation = PlatformAnnotation(platform=platform, source=source, table=table)

    symbol_column = _match_header(columns, SYMBOL_HEADERS)
    if symbol_column is not None:
        annotation.symbol = table[symbol_column].map(_clean_symbol)
        # '1007_s_at -> MIR4640///DDR1': gene_symbol keeps the first (what GEO2R does),
        # gene_symbol_all keeps the full field so nothing is silently dropped.
        annotation.symbol_all = table[symbol_column].map(
            lambda value: None if value is None or str(value).strip() in {"", "nan", "---"} else str(value).strip())
    else:
        assignment_column = _match_header(columns, ASSIGNMENT_HEADERS)
        if assignment_column is not None:
            annotation.symbol = table[assignment_column].map(_symbol_from_assignment).map(_clean_symbol)

    for attribute, headers in (("title", TITLE_HEADERS), ("entrez", ENTREZ_HEADERS), ("ensembl", ENSEMBL_HEADERS)):
        column = _match_header(columns, headers)
        if column is not None and column != symbol_column:
            setattr(annotation, attribute, table[column].map(_clean_symbol))

    if annotation.symbol is not None:
        annotation.symbol.name = "gene_symbol"
    return annotation


def load_platform_annotation(
    session: requests.Session,
    platform: str,
    raw_dir: Path,
    gse: str | None = None,
    refresh: bool = False,
    series_type: str = "",
    max_soft_mb: float = 300.0,
) -> PlatformAnnotation | None:
    """
    Prefer GPL<n>.annot.gz (NCBI's curated probe -> Entrez mapping). Otherwise take the
    platform table out of the *series* family SOFT file - never the platform family SOFT,
    which bundles every sample ever run on that platform and can be hundreds of MB.
    """
    listing = list_remote_dir(session, f"{platform_dir_url(platform)}/annot")
    annot_name = f"{platform}.annot.gz"
    if annot_name in listing:
        try:
            path = download(session, f"{platform_dir_url(platform)}/annot/{annot_name}",
                            raw_dir / annot_name, refresh=refresh, require_gzip=True)
            table = _read_annot_file(path)
            if not table.empty:
                return build_annotation(platform, table, source=annot_name)
        except (GEOError, OSError) as exc:
            warn(f"{annot_name} unusable ({exc}); falling back to the platform table")

    if "high throughput sequencing" in series_type.lower():
        log(f"  {platform} is a sequencing platform with no curated probe annotation; "
            f"row identifiers are already gene-level, skipping annotation")
        return None

    if gse:
        soft_name = f"{gse}_family.soft.gz"
        candidate = next((item for item in list_remote_files(session, f"{series_dir_url(gse)}/soft")
                          if item.name == soft_name), None)
        if candidate is not None:
            if candidate.size is not None and candidate.size > max_soft_mb * 1024 ** 2:
                warn(f"{soft_name} is {human_bytes(candidate.size)}; skipping the annotation fallback")
                return None
            try:
                path = download(session, candidate.url, raw_dir / soft_name,
                                refresh=refresh, require_gzip=True)
                _, _, platform_tables, _ = parse_soft_family(path, want_platform_tables=True)
                table = platform_tables.get(platform)
                if table is None and len(platform_tables) == 1:
                    table = next(iter(platform_tables.values()))
                if table is not None and not table.empty:
                    return build_annotation(platform, table, source=f"{soft_name} platform table")
            except (GEOError, OSError) as exc:
                warn(f"{soft_name} unusable ({exc})")

    warn(f"no usable annotation found for platform {platform}")
    return None


def _read_annot_file(path: Path) -> pd.DataFrame:
    """GPL<n>.annot.gz: '#Column = description' preamble, then !platform_table_begin."""
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            if raw_line.lower().startswith("!platform_table_begin"):
                return _read_soft_table(handle, "!platform_table_end")
    warn(f"{path.name} has no platform table")
    return pd.DataFrame()


def annotate_matrix(matrix: pd.DataFrame, annotation: PlatformAnnotation) -> pd.DataFrame:
    """Prepend gene columns to the expression matrix, aligned on probe ID."""
    annotated = matrix.copy()
    inserted = 0
    for name, series in (("gene_symbol", annotation.symbol),
                         ("gene_title", annotation.title),
                         ("entrez_id", annotation.entrez),
                         ("ensembl_id", annotation.ensembl)):
        if series is None:
            continue
        aligned = series.reindex(annotated.index)
        annotated.insert(inserted, name, aligned.to_numpy())
        inserted += 1
    return annotated


def collapse_to_genes(matrix: pd.DataFrame, symbols: pd.Series, method: str = "maxmean") -> pd.DataFrame:
    """
    Reduce several probes per gene to one row.

    maxmean keeps the probe with the highest mean signal - the standard choice, because
    averaging probes mixes well-behaved and dead probes for the same gene. mean/median/sum/max
    aggregate instead, which is what you want for count data summed over transcripts.
    """
    numeric = matrix.select_dtypes(include=[np.number])
    if numeric.empty:
        return pd.DataFrame()
    numeric = numeric[~numeric.index.duplicated(keep="first")]
    genes = symbols.reindex(numeric.index)
    keep = genes.notna() & genes.astype(str).str.strip().ne("")
    numeric = numeric[keep.to_numpy()]
    genes = genes[keep.to_numpy()].astype(str).str.strip()

    if numeric.empty:
        return pd.DataFrame()

    if method == "maxmean":
        means = numeric.mean(axis=1)
        winners = means.groupby(genes.to_numpy()).idxmax()
        collapsed = numeric.loc[winners.to_numpy()]
        collapsed.index = pd.Index(winners.index, name="gene_symbol")
    else:
        aggregation = {"mean": "mean", "median": "median", "sum": "sum", "max": "max"}[method]
        collapsed = numeric.groupby(genes.to_numpy()).agg(aggregation)
        collapsed.index = pd.Index(collapsed.index, name="gene_symbol")
    return collapsed.sort_index()


# --------------------------------------------------------------------------------------
# matrix quality control and transforms
# --------------------------------------------------------------------------------------

def numeric_matrix(matrix: pd.DataFrame) -> pd.DataFrame:
    return matrix.select_dtypes(include=[np.number])


def matrix_qc(matrix: pd.DataFrame, samples: pd.DataFrame | None = None) -> dict[str, Any]:
    """Everything you should check before trusting a downloaded matrix."""
    numeric = numeric_matrix(matrix)
    report: dict[str, Any] = {
        "n_features": int(matrix.shape[0]),
        "n_samples": int(numeric.shape[1]),
        "empty": bool(numeric.empty),
    }
    if numeric.empty:
        return report

    values = numeric.to_numpy(dtype="float64", na_value=np.nan)
    finite = values[np.isfinite(values)]
    n_total = values.size
    n_missing = int(n_total - finite.size)

    report.update({
        "n_missing_values": n_missing,
        "pct_missing_values": round(100 * n_missing / n_total, 4) if n_total else 0.0,
        "min": float(np.min(finite)) if finite.size else None,
        "max": float(np.max(finite)) if finite.size else None,
        "median": float(np.median(finite)) if finite.size else None,
        "mean": float(np.mean(finite)) if finite.size else None,
        "duplicated_feature_ids": int(matrix.index.duplicated().sum()),
        "all_missing_features": int(numeric.isna().all(axis=1).sum()),
        "all_missing_samples": int(numeric.isna().all(axis=0).sum()),
        "constant_features": int((numeric.nunique(axis=1, dropna=True) <= 1).sum()),
    })

    integer_like = bool(finite.size and np.all(np.isclose(finite, np.round(finite))))
    non_negative = bool(finite.size and float(np.min(finite)) >= 0)
    report["looks_like_counts"] = bool(integer_like and non_negative and report["max"] and report["max"] > 100)
    report["looks_log_scaled"] = bool(report["max"] is not None and report["max"] <= 40 and report["min"] is not None and report["min"] >= -30)
    report["suggested_transform"] = "none (already log-scaled)" if report["looks_log_scaled"] else "log2(x + 1)"

    per_sample = pd.DataFrame({
        "n_missing": numeric.isna().sum(axis=0),
        "min": numeric.min(axis=0),
        "q1": numeric.quantile(0.25, axis=0),
        "median": numeric.median(axis=0),
        "q3": numeric.quantile(0.75, axis=0),
        "max": numeric.max(axis=0),
        "mean": numeric.mean(axis=0),
        "total": numeric.sum(axis=0),
    })
    per_sample.index.name = "sample"
    report["per_sample"] = per_sample.round(4).to_dict(orient="index")

    medians = per_sample["median"].dropna()
    if len(medians) > 2 and float(medians.median()) != 0:
        spread = float((medians.max() - medians.min()) / abs(medians.median()))
        report["median_spread_ratio"] = round(spread, 4)
        report["possible_normalisation_issue"] = bool(spread > 1.0)

    if samples is not None and not samples.empty:
        matrix_ids = set(numeric.columns)
        metadata_ids = set(samples.index.astype(str))
        report["samples_missing_metadata"] = sorted(matrix_ids - metadata_ids)
        report["metadata_without_columns"] = sorted(metadata_ids - matrix_ids)
        report["metadata_matches_matrix"] = not (matrix_ids ^ metadata_ids)
    return report


def log2_transform(matrix: pd.DataFrame) -> pd.DataFrame:
    """log2(x + 1) on the numeric block; negatives are clipped to 0 first."""
    numeric = numeric_matrix(matrix)
    transformed = np.log2(numeric.clip(lower=0) + 1)
    non_numeric = [column for column in matrix.columns if column not in numeric.columns]
    if non_numeric:
        return pd.concat([matrix[non_numeric], transformed], axis=1)
    return transformed


# --------------------------------------------------------------------------------------
# supplementary files (the usual home of RNA-seq count matrices)
# --------------------------------------------------------------------------------------

SUPP_MATRIX_RE = re.compile(
    r"(raw[_.-]?counts?|counts?|fpkm|tpm|rpkm|cpm|matrix|expression|normali[sz]ed|abundance|quant|rsem|deseq)",
    re.IGNORECASE,
)
SUPP_TABLE_RE = re.compile(r"\.(txt|tsv|csv|tab|xlsx?)(\.gz|\.bz2|\.zip)?$", re.IGNORECASE)
LISTING_ROW_RE = re.compile(r'<a\s+href="(?P<href>[^"]+)"\s*>(?P<label>[^<]*)</a>(?P<meta>[^<\n]*)')


@dataclass
class RemoteFile:
    name: str
    url: str
    size: int | None = None
    modified: str | None = None
    approximate_size: bool = False


def _size_text_to_bytes(text: str) -> int | None:
    match = re.fullmatch(r"(?i)\s*([\d.]+)\s*([KMGT]?)\s*", text or "")
    if not match:
        return None
    number, unit = match.groups()
    try:
        value = float(number)
    except ValueError:
        return None
    return int(value * {"": 1, "K": 1024, "M": 1024 ** 2, "G": 1024 ** 3, "T": 1024 ** 4}[unit.upper()])


def list_remote_files(session: requests.Session, url: str) -> list[RemoteFile]:
    """Directory listing with the sizes NCBI prints (approximate, e.g. '1.5M')."""
    listing_url = url if url.endswith("/") else url + "/"
    try:
        response = session.get(listing_url, timeout=TIMEOUT)
    except requests.RequestException as exc:
        warn(f"could not list {listing_url}: {exc}")
        return []
    if response.status_code == 404 or not response.ok:
        return []

    files: list[RemoteFile] = []
    for match in LISTING_ROW_RE.finditer(response.text):
        href = match.group("href")
        if href.startswith(("/", "?", "..", "http://", "https://", "#")):
            continue
        name = href.rstrip("/")
        meta = match.group("meta").strip()
        parts = meta.split()
        size = _size_text_to_bytes(parts[-1]) if parts else None
        modified = " ".join(parts[:-1]) if len(parts) > 1 else None
        files.append(RemoteFile(name=name, url=listing_url + name, size=size,
                                modified=modified, approximate_size=size is not None))
    return sorted(files, key=lambda item: item.name)


def rank_supplementary_candidates(files: Sequence[RemoteFile]) -> list[RemoteFile]:
    """Order supplementary files by how likely they are to be a whole-experiment matrix."""
    scored: list[tuple[int, int, RemoteFile]] = []
    for item in files:
        if not SUPP_TABLE_RE.search(item.name):
            continue
        name = item.name.lower()
        score = 0
        if SUPP_MATRIX_RE.search(name):
            score += 5
        if "raw_count" in name or "counts" in name:
            score += 3
        if any(token in name for token in ("matrix", "all_sample", "all_samples")):
            score += 2
        if re.search(r"gsm\d+", name):        # per-sample file, not the whole experiment
            score -= 6
        if any(token in name for token in ("readme", "annotation", "metadata", "diff", "deg", "de_", "peak")):
            score -= 3
        if score <= 0:
            continue
        scored.append((-score, item.size or 0, item))
    scored.sort(key=lambda entry: (entry[0], -entry[1]))
    return [item for _, _, item in scored]


def sniff_separator(path: Path) -> str:
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as handle:  # type: ignore[operator]
        for line in handle:
            if line.strip() and not line.startswith("#"):
                counts = {separator: line.count(separator) for separator in ("\t", ",", ";", "|")}
                best = max(counts, key=lambda key: counts[key])
                if counts[best] > 0:
                    return best
                if len(line.split()) > 2:          # space-aligned, e.g. cuffdiff FPKM tables
                    return r"\s+"
                return "\t"
    return "\t"


def _clean_supplementary_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame[~frame.index.isna()]
    frame.index = pd.Index([str(value).strip() for value in frame.index], name=frame.index.name or "ID_REF")
    frame.columns = [str(column).strip() for column in frame.columns]
    frame = frame.loc[:, [c for c in frame.columns if c and not c.lower().startswith("unnamed")]]
    for column in frame.columns:
        if frame[column].dtype == object:
            converted = pd.to_numeric(frame[column], errors="coerce")
            if converted.notna().mean() > 0.9:      # a real data column, not gene names
                frame[column] = converted
    return frame


def read_delimited_matrix(path: Path) -> pd.DataFrame:
    """Read a supplementary count/expression table into features x samples."""
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return _clean_supplementary_frame(pd.read_excel(path, index_col=0))

    attempts = [sniff_separator(path)]
    attempts += [separator for separator in ("\t", ",", r"\s+", ";") if separator not in attempts]
    fallback: pd.DataFrame | None = None
    last_error: Exception | None = None
    for separator in attempts:
        options: dict[str, Any] = {"sep": separator, "index_col": 0, "comment": "#",
                                  "na_values": list(NA_STRINGS)}
        if separator == r"\s+":
            options["engine"] = "python"           # only the python engine accepts a regex separator
        else:
            options["low_memory"] = False
        try:
            frame = _clean_supplementary_frame(pd.read_csv(path, **options))
        except (ValueError, OSError, UnicodeDecodeError, pd.errors.ParserError) as exc:
            last_error = exc
            continue
        if numeric_matrix(frame).shape[1] >= 1:
            return frame
        fallback = fallback if fallback is not None else frame
    if fallback is not None:
        return fallback
    raise ValueError(f"no delimiter produced a usable table ({last_error})")


VALUE_SUFFIXES = ("_fpkm", "_tpm", "_rpkm", "_cpm", "_counts", "_count", "_value", "_expression", "_raw")


def match_columns_to_samples(frame: pd.DataFrame, samples: pd.DataFrame) -> dict[str, str]:
    """
    Best-effort {column -> GSM} map for supplementary tables, which label columns with
    GSM ids, sample titles, or (unhelpfully) internal lab ids.
    """
    if samples.empty:
        return {}
    accessions = {str(accession).upper(): str(accession) for accession in samples.index}
    titles: dict[str, str] = {}
    if "title" in samples.columns:
        for accession, title in samples["title"].items():
            titles.setdefault(slugify(title), str(accession))

    columns = [str(column) for column in numeric_matrix(frame).columns]
    mapping: dict[str, str] = {}
    taken: set[str] = set()

    # pass 1: GSM id, exact title, or title plus a value suffix ('Dex_FPKM' -> 'Dex')
    for column in columns:
        target = accessions.get(column.strip().upper())
        if target is None:
            slug = slugify(column)
            target = titles.get(slug)
            if target is None:
                for suffix in VALUE_SUFFIXES:
                    if slug.endswith(suffix):
                        target = titles.get(slug[: -len(suffix)])
                        break
        if target is not None and target not in taken:
            mapping[column] = target
            taken.add(target)

    # pass 2: a title embedded in a longer label, e.g. 'MW1_cornea_mock_1' -> 'Cornea_mock_1'.
    # Only unambiguous, one-to-one matches are accepted.
    available = {slug: accession for slug, accession in titles.items()
                 if accession not in taken and len(slug) >= 4}
    for column in columns:
        if column in mapping or not available:
            continue
        slug = slugify(column)
        hits = sorted(((len(candidate), candidate) for candidate in available
                       if candidate in slug or slug in candidate), reverse=True)
        if not hits or (len(hits) > 1 and hits[0][0] == hits[1][0]):
            continue
        chosen = hits[0][1]
        mapping[column] = available.pop(chosen)
    return mapping


def align_columns_to_samples(matrix: pd.DataFrame, samples: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """
    Supplementary matrices usually label columns with sample titles rather than GSM ids.
    Rename to GSM ids only when every data column maps to exactly one sample.
    """
    if samples.empty or "title" not in samples.columns:
        return matrix, {}
    numeric_columns = [str(c) for c in numeric_matrix(matrix).columns]
    if not numeric_columns:
        return matrix, {}
    if all(re.fullmatch(r"GSM\d+", column) for column in numeric_columns):
        return matrix, {}

    mapping = match_columns_to_samples(matrix, samples)
    if len(mapping) != len(numeric_columns):        # rename only when the mapping is complete
        return matrix, {}
    return matrix.rename(columns=mapping), mapping


def try_ncbi_generated_counts(
    session: requests.Session,
    gse: str,
    raw_dir: Path,
    refresh: bool = False,
) -> tuple[pd.DataFrame, str] | None:
    """
    Best effort at NCBI's uniformly reprocessed RNA-seq counts.

    These live behind www.ncbi.nlm.nih.gov/geo/download/, which serves a reCAPTCHA
    challenge to scripts fairly often, so failure here is expected and not fatal.
    """
    candidates = [
        f"{gse}_raw_counts_GRCh38.p13_NCBI.tsv.gz",
        f"{gse}_raw_counts_GRCm39_NCBI.tsv.gz",
        f"{gse}_norm_counts_TPM_GRCh38.p13_NCBI.tsv.gz",
        f"{gse}_norm_counts_TPM_GRCm39_NCBI.tsv.gz",
    ]
    log("  checking NCBI-generated RNA-seq counts", 2)
    for filename in candidates:
        url = f"{COUNTS_CGI}?type=rnaseq_counts&acc={gse}&format=file&file={filename}"
        try:
            path = download(session, url, raw_dir / filename, refresh=refresh,
                            require_gzip=True, log_level=2)
        except GEOError:
            continue
        try:
            frame = read_delimited_matrix(path)
        except (ValueError, pd.errors.ParserError) as exc:
            warn(f"{filename} could not be parsed: {exc}")
            continue
        if not frame.empty:
            log(f"  using NCBI-generated counts: {filename}")
            return frame, filename
    return None


# --------------------------------------------------------------------------------------
# writing output
# --------------------------------------------------------------------------------------

def write_table(
    frame: pd.DataFrame,
    stem: Path,
    fmt: str = "csv",
    compress: bool = True,
    index: bool = True,
    index_label: str | None = None,
    float_format: str | None = None,
) -> Path:
    separator = "," if fmt == "csv" else "\t"
    path = Path(f"{stem}.{fmt}" + (".gz" if compress else ""))
    frame.to_csv(path, sep=separator, index=index, index_label=index_label,
                 float_format=float_format, compression="gzip" if compress else None)
    return path


def flatten_series_metadata(series: dict[str, list[str]]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, values in series.items():
        flat[key] = values[0] if len(values) == 1 else values
    return flat


def write_series_metadata(stem: Path, series: dict[str, list[str]], extra: dict[str, Any]) -> tuple[Path, Path]:
    payload = {"series": flatten_series_metadata(series), **extra}
    json_path = Path(f"{stem}_series_metadata.json")
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    lines: list[str] = []
    for key, value in payload["series"].items():
        if isinstance(value, list):
            lines.append(f"{key}:")
            lines.extend(f"    - {item}" for item in value)
        else:
            text = str(value)
            lines.append(f"{key}: {text}" if len(text) < 100 else f"{key}:\n    {text}")
    text_path = Path(f"{stem}_series_metadata.txt")
    text_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, text_path


def write_qc_report(stem: Path, qc: dict[str, Any], candidates: Sequence[dict[str, Any]]) -> tuple[Path, Path]:
    json_path = Path(f"{stem}_qc_report.json")
    json_path.write_text(json.dumps({"qc": qc, "design_candidates": list(candidates)},
                                    indent=2, default=str), encoding="utf-8")

    lines = ["EXPRESSION MATRIX", "-" * 60]
    per_sample = qc.pop("per_sample", None)
    for key, value in qc.items():
        lines.append(f"{key:28} {value}")
    if candidates:
        lines += ["", "CANDIDATE DESIGN FACTORS (metadata columns that look like groups)", "-" * 60]
        for candidate in candidates:
            levels = ", ".join(f"{name} (n={count})" for name, count in candidate["levels"].items())
            lines.append(f"{candidate['column']:28} {candidate['n_levels']} levels: {levels}")
    if per_sample:
        lines += ["", "PER-SAMPLE STATISTICS", "-" * 60]
        frame = pd.DataFrame(per_sample).T
        lines.append(frame.to_string())
        qc["per_sample"] = per_sample
    text_path = Path(f"{stem}_qc_report.txt")
    text_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, text_path


def write_supplementary_inventory(stem: Path, files: Sequence[RemoteFile]) -> Path:
    path = Path(f"{stem}_supplementary_files.txt")
    if not files:
        path.write_text("no supplementary files published for this series\n", encoding="utf-8")
        return path
    lines = [f"{len(files)} supplementary file(s); sizes as reported by NCBI (approximate)", ""]
    for item in files:
        lines.append(f"{item.name}\n    size: {human_bytes(item.size)}\n    url:  {item.url}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_excel(path: Path, series: dict[str, list[str]], samples: pd.DataFrame,
                matrix: pd.DataFrame, qc: dict[str, Any]) -> Path | None:
    if not HAVE_OPENPYXL:
        warn("openpyxl is not installed, skipping the Excel workbook")
        return None
    max_rows, max_cells = 1_048_575, 1_000_000
    try:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            flat = flatten_series_metadata(series)
            pd.DataFrame({"field": list(flat), "value": [str(v) for v in flat.values()]}).to_excel(
                writer, sheet_name="series", index=False)
            if not samples.empty:
                samples.to_excel(writer, sheet_name="samples")
            per_sample = qc.get("per_sample")
            if per_sample:
                pd.DataFrame(per_sample).T.to_excel(writer, sheet_name="qc_per_sample")
            if not matrix.empty:
                cells = matrix.shape[0] * matrix.shape[1]
                if matrix.shape[0] <= max_rows and cells <= max_cells:
                    matrix.to_excel(writer, sheet_name="matrix")
                else:
                    pd.DataFrame({"note": [
                        f"matrix omitted: {matrix.shape[0]} x {matrix.shape[1]} = {cells} cells "
                        f"exceeds the {max_cells} cell limit for this workbook; use the CSV instead"
                    ]}).to_excel(writer, sheet_name="matrix", index=False)
    except Exception as exc:                       # openpyxl raises a wide range of errors
        warn(f"could not write {path.name}: {exc}")
        return None
    return path


# --------------------------------------------------------------------------------------
# QC figure
# --------------------------------------------------------------------------------------

def _pca_scores(values: np.ndarray, n_top: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """PCA on the most variable features. values is features x samples, already log-scaled."""
    with np.errstate(all="ignore"):
        usable = values[np.isfinite(values).sum(axis=1) >= max(2, values.shape[1] // 2)]
        if usable.shape[0] < 2:
            return np.zeros((values.shape[1], 2)), np.zeros(2)
        variance = np.nanvar(usable, axis=1)
        order = np.argsort(variance)[::-1][:n_top]
        design = usable[order].T                                  # samples x features
        column_means = np.nanmean(design, axis=0)
        column_means = np.where(np.isfinite(column_means), column_means, 0.0)
        design = np.where(np.isfinite(design), design, column_means)
        design = design - design.mean(axis=0, keepdims=True)
        try:
            left, singular, _ = np.linalg.svd(design, full_matrices=False)
        except np.linalg.LinAlgError:
            return np.zeros((values.shape[1], 2)), np.zeros(2)
        scores = left * singular
        explained = (singular ** 2) / max(float((singular ** 2).sum()), 1e-12)
    return scores, explained


def write_qc_plots(
    path: Path,
    matrix: pd.DataFrame,
    samples: pd.DataFrame,
    qc: dict[str, Any],
    group_column: str | None = None,
    max_features: int = 5000,
) -> Path | None:
    if not HAVE_MPL:
        warn("matplotlib is not installed, skipping QC plots")
        return None
    numeric = numeric_matrix(matrix)
    if numeric.empty or numeric.shape[1] < 2:
        return None

    generator = np.random.default_rng(0)
    if numeric.shape[0] > max_features:
        picked = np.sort(generator.choice(numeric.shape[0], max_features, replace=False))
        numeric = numeric.iloc[picked]

    values = numeric.to_numpy(dtype="float64", na_value=np.nan)
    if qc.get("looks_log_scaled"):
        scale_label = "value (already log-scaled)"
    else:
        values = np.log2(np.clip(values, 0, None) + 1)
        scale_label = "log2(value + 1)"

    names = [str(column) for column in numeric.columns]
    n_samples = len(names)
    show_labels = n_samples <= 60
    figure, axes = plt.subplots(2, 2, figsize=(15, 10))
    figure.suptitle(f"{path.stem}  -  {matrix.shape[0]} features x {n_samples} samples", fontsize=12)

    distributions = [column[np.isfinite(column)] for column in values.T]
    axis = axes[0][0]
    axis.boxplot(distributions, showfliers=False)
    axis.set_xticks(range(1, n_samples + 1))
    axis.set_xticklabels(names if show_labels else [""] * n_samples, rotation=90, fontsize=6)
    axis.set_title("Per-sample distribution (outliers here mean a failed sample)")
    axis.set_ylabel(scale_label)

    axis = axes[0][1]
    if qc.get("looks_like_counts"):
        heights = np.nansum(numeric.to_numpy(dtype="float64", na_value=np.nan), axis=0)
        axis.bar(range(n_samples), heights, color="#4C78A8")
        axis.set_ylabel("total counts")
        axis.set_title("Library size per sample (very low = a failed library)")
    else:
        heights = np.array([np.nanmedian(column) if np.isfinite(column).any() else 0.0 for column in values.T])
        axis.plot(range(n_samples), heights, marker="o", linestyle="-", color="#4C78A8", markersize=4)
        margin = max(float(np.ptp(heights)), 1e-9) * 0.3
        axis.set_ylim(float(np.min(heights)) - margin, float(np.max(heights)) + margin)
        axis.set_ylabel(scale_label)
        axis.set_title("Median signal per sample (drift = check normalisation)")
    axis.axhline(float(np.median(heights)), color="#E45756", linestyle="--", linewidth=1)
    axis.set_xticks(range(n_samples))
    axis.set_xticklabels(names if show_labels else [""] * n_samples, rotation=90, fontsize=6)

    axis = axes[1][0]
    scores, explained = _pca_scores(values)
    groups = None
    if group_column and group_column in samples.columns:
        groups = samples[group_column].astype(str).reindex(names)
    if groups is not None and groups.notna().any():
        palette = matplotlib.colormaps["tab20"]
        for index, level in enumerate(sorted(groups.dropna().unique())):
            mask = (groups == level).to_numpy()
            axis.scatter(scores[mask, 0], scores[mask, 1], s=60, color=palette(index % 20),
                         label=str(level)[:28], edgecolor="white", linewidth=0.5)
        axis.legend(fontsize=7, title=group_column, title_fontsize=7, loc="best")
    else:
        axis.scatter(scores[:, 0], scores[:, 1], s=60, color="#4C78A8", edgecolor="white", linewidth=0.5)
    if n_samples <= 30:
        for index, name in enumerate(names):
            axis.annotate(name, (scores[index, 0], scores[index, 1]), fontsize=6,
                          xytext=(3, 3), textcoords="offset points")
    axis.set_title("PCA of the 2000 most variable features")
    axis.set_xlabel(f"PC1 ({100 * explained[0]:.1f}% variance)")
    axis.set_ylabel(f"PC2 ({100 * explained[1]:.1f}% variance)" if len(explained) > 1 else "PC2")

    axis = axes[1][1]
    correlation = numeric.corr(method="spearman")
    image = axis.imshow(correlation.to_numpy(dtype="float64"), cmap="viridis", vmin=None, vmax=1.0)
    axis.set_xticks(range(n_samples))
    axis.set_yticks(range(n_samples))
    axis.set_xticklabels(names if show_labels else [""] * n_samples, rotation=90, fontsize=6)
    axis.set_yticklabels(names if show_labels else [""] * n_samples, fontsize=6)
    axis.set_title("Sample-sample Spearman correlation")
    figure.colorbar(image, ax=axis, fraction=0.046)

    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(path, dpi=140)
    plt.close(figure)
    return path


# --------------------------------------------------------------------------------------
# orchestration
# --------------------------------------------------------------------------------------

@dataclass
class Options:
    outdir: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "data")
    metadata_only: bool = False
    annotate: bool = True
    collapse: str = "none"
    log2: bool = False
    fmt: str = "csv"
    compress: bool = True
    excel: bool = True
    plots: bool = True
    slim: bool = False
    group_column: str | None = None
    supp: str = "list"
    max_supp_mb: float = 500.0
    refresh: bool = False
    keep_raw: bool = True
    write: bool = True
    allow_geoparse: bool = True


@dataclass
class ParsedSource:
    series: dict[str, list[str]]
    records: list[dict[str, list[str]]]
    matrix: pd.DataFrame
    platform: str | None
    source: str


@dataclass
class Dataset:
    accession: str
    label: str
    platform: str | None
    series: dict[str, Any]
    samples: pd.DataFrame
    matrix: pd.DataFrame
    annotation: PlatformAnnotation | None
    qc: dict[str, Any]
    design_candidates: list[dict[str, Any]]
    matrix_source: str
    outputs: dict[str, str] = field(default_factory=dict)


@dataclass
class SeriesResult:
    accession: str
    datasets: list[Dataset]
    supplementary: list[RemoteFile]
    warnings: list[str]
    manifest: dict[str, Any]
    outdir: Path

    @property
    def samples(self) -> pd.DataFrame:
        return self.datasets[0].samples if self.datasets else pd.DataFrame()

    @property
    def matrix(self) -> pd.DataFrame:
        return self.datasets[0].matrix if self.datasets else pd.DataFrame()

    @property
    def series(self) -> dict[str, Any]:
        return self.datasets[0].series if self.datasets else {}


def _matrix_from_sample_tables(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    columns: dict[str, pd.Series] = {}
    for accession, table in tables.items():
        value_column = next((c for c in table.columns if str(c).strip().upper() == "VALUE"), None)
        if value_column is None:
            continue
        series = pd.to_numeric(table[value_column], errors="coerce")
        columns[accession] = series[~series.index.duplicated(keep="first")]
    if not columns:
        return pd.DataFrame()
    matrix = pd.DataFrame(columns)
    matrix.index.name = "ID_REF"
    return matrix


def _sources_from_series_matrices(session, gse, raw_dir, options, downloads) -> list[ParsedSource]:
    files = [item for item in list_remote_files(session, f"{series_dir_url(gse)}/matrix")
             if item.name.endswith("_series_matrix.txt.gz")]
    sources: list[ParsedSource] = []
    for remote in files:
        try:
            path = download(session, remote.url, raw_dir / remote.name,
                            refresh=options.refresh, require_gzip=True)
        except GEOError as exc:
            warn(str(exc))
            continue
        downloads.append({"url": remote.url, "file": path.name,
                          "bytes": path.stat().st_size, "md5": md5sum(path)})
        parsed = parse_series_matrix(path, want_matrix=not options.metadata_only)
        sources.append(ParsedSource(series=parsed.series,
                                    records=records_from_columnar(parsed.sample_fields),
                                    matrix=parsed.matrix,
                                    platform=parsed.platform,
                                    source=remote.name))
    return sources


def _sources_from_soft_family(session, gse, raw_dir, options, downloads) -> list[ParsedSource]:
    name = f"{gse}_family.soft.gz"
    if name not in [item.name for item in list_remote_files(session, f"{series_dir_url(gse)}/soft")]:
        return []
    log("  no series matrix file; falling back to the full SOFT family file")
    try:
        path = download(session, f"{series_dir_url(gse)}/soft/{name}", raw_dir / name,
                        refresh=options.refresh, require_gzip=True)
    except GEOError as exc:
        warn(str(exc))
        return []
    downloads.append({"url": f"{series_dir_url(gse)}/soft/{name}", "file": path.name,
                      "bytes": path.stat().st_size, "md5": md5sum(path)})
    series, samples, _, sample_tables = parse_soft_family(
        path, want_platform_tables=False, want_sample_tables=not options.metadata_only)

    records: list[dict[str, list[str]]] = []
    for accession, fields in samples.items():
        record = dict(fields)
        record.setdefault("geo_accession", [accession])
        records.append(record)

    by_platform: dict[str | None, list[dict[str, list[str]]]] = {}
    for record in records:
        platform = (record.get("platform_id") or [None])[0]
        by_platform.setdefault(platform, []).append(record)

    matrix = _matrix_from_sample_tables(sample_tables)
    sources = []
    for platform, group in by_platform.items():
        accessions = [(record.get("geo_accession") or [""])[0] for record in group]
        columns = [column for column in matrix.columns if column in set(accessions)]
        sources.append(ParsedSource(series=series, records=group,
                                    matrix=matrix[columns] if columns else pd.DataFrame(),
                                    platform=platform, source=name))
    return sources


def _sources_from_geoparse(gse, raw_dir, options) -> list[ParsedSource]:
    if not options.allow_geoparse:
        return []
    try:
        import GEOparse
    except ImportError:
        return []
    log("  falling back to GEOparse")
    try:
        handle = GEOparse.get_GEO(geo=gse, destdir=str(raw_dir), silent=True, how="full")
        series = {key: list(value) for key, value in handle.metadata.items()}
        records = [{key: list(value) for key, value in sample.metadata.items()}
                   for sample in handle.gsms.values()]
        matrix = pd.DataFrame()
        if not options.metadata_only:
            matrix = handle.pivot_samples("VALUE")
            matrix.index.name = "ID_REF"
        platform = next(iter(handle.gpls), None)
        return [ParsedSource(series=series, records=records, matrix=matrix,
                             platform=platform, source=f"GEOparse:{gse}")]
    except Exception as exc:                        # GEOparse raises many unrelated types
        warn(f"GEOparse also failed: {exc}")
        return []


def order_matrix_columns(matrix: pd.DataFrame, samples: pd.DataFrame) -> pd.DataFrame:
    """Put sample columns in the metadata's order so matrix columns line up with the design table."""
    if matrix.empty or samples.empty or not isinstance(samples.index, pd.Index):
        return matrix
    numeric_columns = [str(column) for column in numeric_matrix(matrix).columns]
    others = [column for column in matrix.columns if column not in numeric_columns]
    ordered = [column for column in samples.index.astype(str) if column in numeric_columns]
    ordered += [column for column in numeric_columns if column not in ordered]
    return matrix[others + ordered]


def _symbols_for_collapse(matrix: pd.DataFrame, annotation: PlatformAnnotation | None) -> pd.Series | None:
    if annotation is not None and annotation.symbol is not None:
        return annotation.symbol
    for column in matrix.columns:
        if str(column).strip().lower() in {"gene_symbol", "gene symbol", "symbol", "gene_name", "gene"}:
            return matrix[column].map(_clean_symbol)
    return None


def _recover_matrix_from_supplementary(
    session: requests.Session,
    gse: str,
    raw_dir: Path,
    options: Options,
    supplementary: Sequence[RemoteFile],
    downloads: list[dict[str, Any]],
    samples: pd.DataFrame,
) -> tuple[pd.DataFrame, str] | None:
    """Sequencing series keep their counts outside the series matrix; go and find them."""
    generated = try_ncbi_generated_counts(session, gse, raw_dir, refresh=options.refresh)
    if generated is not None:
        frame, name = generated
        return frame, f"ncbi-generated:{name}"

    limit_bytes = options.max_supp_mb * 1024 ** 2
    unmatched: tuple[pd.DataFrame, RemoteFile, dict[str, Any]] | None = None
    for candidate in rank_supplementary_candidates(supplementary):
        if candidate.size is not None and candidate.size > limit_bytes:
            warn(f"skipping {candidate.name} ({human_bytes(candidate.size)} > --max-supp-mb {options.max_supp_mb})")
            continue
        already_downloaded = raw_dir.parent / "supplementary" / candidate.name
        try:
            if already_downloaded.exists() and not options.refresh:
                path = already_downloaded          # --supp all fetched it already
            else:
                path = download(session, candidate.url, raw_dir / candidate.name,
                                refresh=options.refresh)
            frame = read_delimited_matrix(path)
        except (GEOError, OSError, ValueError, UnicodeDecodeError, pd.errors.ParserError) as exc:
            warn(f"{candidate.name} could not be read as a table: {exc}")
            continue
        numeric = numeric_matrix(frame)
        if numeric.shape[1] < 2 or numeric.shape[0] < 10:
            warn(f"{candidate.name} does not look like a matrix "
                 f"({frame.shape[0]} rows x {numeric.shape[1]} numeric columns)")
            continue

        record = {"url": candidate.url, "file": path.name,
                  "bytes": path.stat().st_size, "md5": md5sum(path)}
        mapping = match_columns_to_samples(frame, samples)
        if len(mapping) >= 2:
            keep = [c for c in frame.columns if c not in numeric.columns] + list(mapping)
            trimmed = frame[keep].rename(columns=mapping)
            downloads.append(record)
            log(f"  recovered the matrix from {candidate.name}: "
                f"{len(mapping)} of {numeric.shape[1]} columns matched to GEO samples")
            if len(mapping) < len(samples):
                warn(f"{candidate.name} only covers {len(mapping)} of {len(samples)} samples")
            return trimmed, f"supplementary:{candidate.name}"

        if unmatched is None:
            unmatched = (frame, candidate, record)
        message = (f"{candidate.name}: none of its {numeric.shape[1]} data columns could be matched to a "
                   f"GEO sample (GSM id or sample title)")
        if numeric.shape[1] == len(samples):
            message += (f"; it does have exactly {len(samples)} data columns, so they may be in the same "
                        f"order as the sample table - verify before relying on it")
        warn(message)

    if unmatched is not None:
        frame, candidate, record = unmatched
        downloads.append(record)
        warn(f"using {candidate.name} anyway - ITS COLUMNS ARE NOT GEO SAMPLES, check them before "
             f"analysing (per-sample data for this series may only exist as raw reads in SRA; see the "
             f"'relation' column of the sample table)")
        return frame, f"supplementary:{candidate.name} (columns NOT matched to samples)"
    return None


def _download_all_supplementary(
    session: requests.Session,
    supplementary: Sequence[RemoteFile],
    target: Path,
    options: Options,
    downloads: list[dict[str, Any]],
) -> None:
    limit_bytes = options.max_supp_mb * 1024 ** 2
    target.mkdir(parents=True, exist_ok=True)
    for item in supplementary:
        if item.size is not None and item.size > limit_bytes:
            warn(f"skipping {item.name} ({human_bytes(item.size)} > --max-supp-mb {options.max_supp_mb})")
            continue
        try:
            path = download(session, item.url, target / item.name, refresh=options.refresh)
        except GEOError as exc:
            warn(str(exc))
            continue
        downloads.append({"url": item.url, "file": f"supplementary/{path.name}",
                          "bytes": path.stat().st_size, "md5": md5sum(path)})


def extract_series(accession: str, options: Options | None = None,
                   session: requests.Session | None = None) -> SeriesResult:
    """Download, parse and (optionally) write everything for one GSE."""
    options = options or Options()
    gse = normalise_accession(accession)
    reset_warnings()
    session = session or make_session()
    started = time.time()

    outdir = Path(options.outdir).expanduser().resolve() / gse
    raw_dir = outdir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    downloads: list[dict[str, Any]] = []

    log("")
    log("=" * 72)
    log(f"{gse}   ->   {outdir}")
    log("=" * 72)

    supplementary: list[RemoteFile] = []
    if options.supp != "none":
        supplementary = list_remote_files(session, f"{series_dir_url(gse)}/suppl")

    sources = _sources_from_series_matrices(session, gse, raw_dir, options, downloads)
    if not sources:
        sources = _sources_from_soft_family(session, gse, raw_dir, options, downloads)
    if not sources and not list_remote_dir(session, series_dir_url(gse)):
        raise GEOError(f"{gse}: no such series on the NCBI GEO mirror - check the accession at "
                       f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}")
    if not sources:
        sources = _sources_from_geoparse(gse, raw_dir, options)
    if not sources:
        raise GEOError(f"{gse}: nothing could be retrieved - check the accession exists at "
                       f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}")

    if options.supp == "all" and supplementary:
        _download_all_supplementary(session, supplementary, outdir / "supplementary", options, downloads)

    datasets: list[Dataset] = []
    for source in sources:
        label = gse if len(sources) == 1 else f"{gse}-{source.platform or 'unknown-platform'}"
        stem = outdir / label
        log(f"\n-- {label} (from {source.source})")

        samples, characteristic_columns = tidy_sample_table(source.records, slim=options.slim)
        log(f"  metadata: {samples.shape[0]} samples x {samples.shape[1]} fields "
            f"({len(characteristic_columns)} from sample characteristics)")

        matrix = source.matrix
        matrix_source = source.source
        if matrix.empty and not options.metadata_only:
            note = ("the series matrix table is empty - usual for sequencing series, where GEO "
                    "keeps the values in supplementary files")
            if options.supp in {"auto", "all"}:
                log(f"  {note}; searching supplementary files")
                recovered = _recover_matrix_from_supplementary(
                    session, gse, raw_dir, options, supplementary, downloads, samples)
                if recovered is not None:
                    matrix, matrix_source = recovered
                else:
                    warn(f"{note}, and none of them could be parsed automatically")
            else:
                warn(f"{note}; re-run with --supp auto to fetch and parse them")

        if not matrix.empty:
            matrix, mapping = align_columns_to_samples(matrix, samples)
            if mapping:
                log(f"  renamed {len(mapping)} matrix columns from sample titles to GSM ids")
            matrix = order_matrix_columns(matrix, samples)
            log(f"  matrix:   {matrix.shape[0]} features x {numeric_matrix(matrix).shape[1]} samples")

        annotation: PlatformAnnotation | None = None
        if options.annotate and not options.metadata_only and source.platform and not matrix.empty:
            annotation = load_platform_annotation(
                session, source.platform, raw_dir, gse=gse, refresh=options.refresh,
                series_type="; ".join(source.series.get("type", [])))
            if annotation is not None:
                log(f"  annotation: {annotation.n_mapped}/{annotation.n_probes} probes mapped to a gene "
                    f"symbol (from {annotation.source})")

        qc = matrix_qc(matrix, samples)
        candidates = design_candidates(samples, characteristic_columns)
        group_column = options.group_column
        if group_column and group_column not in samples.columns:
            warn(f"--group-col {group_column!r} is not a column in the sample table; using the best guess instead")
            group_column = None
        if not group_column and candidates:
            group_column = candidates[0]["column"]

        dataset = Dataset(accession=gse, label=label, platform=source.platform,
                          series=flatten_series_metadata(source.series), samples=samples,
                          matrix=matrix, annotation=annotation, qc=qc,
                          design_candidates=candidates, matrix_source=matrix_source)

        if options.write:
            outdir.mkdir(parents=True, exist_ok=True)
            outputs: dict[str, str] = {}
            json_path, text_path = write_series_metadata(stem, source.series, extra={
                "geo_extract": {
                    "version": __version__,
                    "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "matrix_source": matrix_source,
                    "platform": source.platform,
                    "label": label,
                },
                "n_samples": int(samples.shape[0]),
                "n_features": int(matrix.shape[0]),
                "design_candidates": candidates,
            })
            outputs["series_metadata_json"] = json_path.name
            outputs["series_metadata_txt"] = text_path.name

            if not samples.empty:
                path = write_table(samples, Path(f"{stem}_samples"), fmt=options.fmt,
                                   compress=False, index_label=samples.index.name or "row")
                outputs["samples"] = path.name

            numeric = numeric_matrix(matrix)
            if not numeric.empty:
                path = write_table(numeric, Path(f"{stem}_expression_matrix"), fmt=options.fmt,
                                   compress=options.compress, index_label=matrix.index.name or "ID_REF")
                outputs["expression_matrix"] = path.name

                extra_columns = [c for c in matrix.columns if c not in numeric.columns]
                if (annotation is not None or extra_columns) and numeric.shape[0] <= 300_000:
                    annotated = annotate_matrix(matrix, annotation) if annotation is not None else matrix
                    path = write_table(annotated, Path(f"{stem}_expression_matrix_annotated"),
                                       fmt=options.fmt, compress=options.compress,
                                       index_label=matrix.index.name or "ID_REF")
                    outputs["expression_matrix_annotated"] = path.name

                if options.log2:
                    if qc.get("looks_log_scaled"):
                        warn("--log2 requested but the values already look log-scaled; writing it anyway")
                    path = write_table(log2_transform(numeric), Path(f"{stem}_expression_matrix_log2"),
                                       fmt=options.fmt, compress=options.compress,
                                       index_label=matrix.index.name or "ID_REF",
                                       float_format="%.4f")
                    outputs["expression_matrix_log2"] = path.name

                if options.collapse != "none":
                    symbols = _symbols_for_collapse(matrix, annotation)
                    if symbols is None:
                        warn(f"--collapse {options.collapse} needs gene symbols, and none are available")
                    else:
                        genes = collapse_to_genes(numeric, symbols, method=options.collapse)
                        if genes.empty:
                            warn("collapsing to genes produced an empty matrix")
                        else:
                            log(f"  collapsed {numeric.shape[0]} features to {genes.shape[0]} genes "
                                f"({options.collapse})")
                            path = write_table(genes, Path(f"{stem}_gene_matrix"), fmt=options.fmt,
                                               compress=options.compress, index_label="gene_symbol")
                            outputs["gene_matrix"] = path.name

            if annotation is not None:
                mapping_frame = pd.DataFrame(index=annotation.table.index)
                for name, series in (("gene_symbol", annotation.symbol),
                                     ("gene_symbol_all", annotation.symbol_all),
                                     ("gene_title", annotation.title),
                                     ("entrez_id", annotation.entrez), ("ensembl_id", annotation.ensembl)):
                    if series is not None:
                        mapping_frame[name] = series
                if not mapping_frame.empty:
                    path = write_table(mapping_frame, Path(f"{stem}_platform_{source.platform}_probe_to_gene"),
                                       fmt=options.fmt, compress=options.compress, index_label="probe_id")
                    outputs["probe_to_gene"] = path.name

            qc_json, qc_text = write_qc_report(stem, dict(qc), candidates)
            outputs["qc_report_json"] = qc_json.name
            outputs["qc_report_txt"] = qc_text.name

            if options.supp != "none":
                path = write_supplementary_inventory(stem, supplementary)
                outputs["supplementary_inventory"] = path.name

            if options.plots and not numeric.empty:
                path = write_qc_plots(Path(f"{stem}_qc_plots.png"), matrix, samples, qc,
                                      group_column=group_column)
                if path is not None:
                    outputs["qc_plots"] = path.name

            if options.excel:
                excel_frame = matrix if matrix.shape[0] <= 300_000 else numeric
                path = write_excel(Path(f"{stem}.xlsx"), source.series, samples, excel_frame, qc)
                if path is not None:
                    outputs["excel"] = path.name

            dataset.outputs = outputs

        datasets.append(dataset)

    warnings_seen = reset_warnings()
    manifest = {
        "tool": "geo-extract",
        "version": __version__,
        "accession": gse,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_seconds": round(time.time() - started, 2),
        "environment": {
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__ if HAVE_MPL else None,
        },
        "options": {key: (str(value) if isinstance(value, Path) else value)
                    for key, value in options.__dict__.items()},
        "downloads": downloads,
        "datasets": [{
            "label": dataset.label,
            "platform": dataset.platform,
            "matrix_source": dataset.matrix_source,
            "n_samples": int(dataset.samples.shape[0]),
            "n_features": int(dataset.matrix.shape[0]),
            "outputs": dataset.outputs,
        } for dataset in datasets],
        "warnings": warnings_seen,
    }
    if options.write:
        (outdir / f"{gse}_manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    if not options.keep_raw:
        shutil.rmtree(raw_dir, ignore_errors=True)

    return SeriesResult(accession=gse, datasets=datasets, supplementary=supplementary,
                        warnings=warnings_seen, manifest=manifest, outdir=outdir)


def load_series(accession: str, write: bool = False, **kwargs: Any) -> SeriesResult:
    """Notebook entry point: load_series('GSE1297').samples / .matrix / .series"""
    return extract_series(accession, Options(write=write, **kwargs))


# --------------------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------------------

EPILOG = """\
examples:
  geo-extract GSE1297                          microarray series, full bundle
  geo-extract GSE52778 --supp auto             RNA-seq: recover counts from supplementary files
  geo-extract GSE1297 --collapse maxmean --log2
  geo-extract GSE1297 GSE2034 -o ~/Desktop/geo-data
  geo-extract --from-file accessions.txt --metadata-only
  geo-extract GSE1297 --group-col disease_state --no-excel

reading the output back:
  import pandas as pd
  samples = pd.read_csv('GSE1297_samples.csv', index_col=0)
  matrix  = pd.read_csv('GSE1297_expression_matrix.csv.gz', index_col=0)
  matrix  = matrix[samples.index]          # columns now follow the design table
"""


def build_parser() -> argparse.ArgumentParser:
    defaults = Options()
    parser = argparse.ArgumentParser(
        prog="geo-extract",
        description="Extract metadata and expression matrices from NCBI GEO Series (GSE).",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("accessions", nargs="*", metavar="GSE", help="one or more GEO Series accessions")
    parser.add_argument("--from-file", type=Path, metavar="PATH",
                        help="text file with one accession per line (# comments allowed)")
    parser.add_argument("-o", "--outdir", type=Path, default=defaults.outdir,
                        help=f"output directory (default: {defaults.outdir})")

    what = parser.add_argument_group("what to extract")
    what.add_argument("--metadata-only", action="store_true", help="skip the expression table entirely")
    what.add_argument("--annotate", action=argparse.BooleanOptionalAction, default=defaults.annotate,
                      help="download the platform annotation and map probes to gene symbols (default: on)")
    what.add_argument("--collapse", choices=("none", "maxmean", "mean", "median", "sum", "max"),
                      default=defaults.collapse,
                      help="also write a gene-level matrix; maxmean keeps the highest-expressed probe per gene")
    what.add_argument("--log2", action="store_true", help="also write a log2(x + 1) matrix")
    what.add_argument("--slim", action="store_true",
                      help="keep only analysis-relevant metadata columns (drops contact/protocol fields)")
    what.add_argument("--supp", choices=("none", "list", "auto", "all"), default=defaults.supp,
                      help="supplementary files: list them (default), auto-parse one as a matrix when the "
                           "series matrix is empty, or download all of them")
    what.add_argument("--max-supp-mb", type=float, default=defaults.max_supp_mb, metavar="MB",
                      help=f"skip supplementary files larger than this (default: {defaults.max_supp_mb:.0f})")

    output = parser.add_argument_group("output format")
    output.add_argument("--format", dest="fmt", choices=("csv", "tsv"), default=defaults.fmt)
    output.add_argument("--gzip", action=argparse.BooleanOptionalAction, default=defaults.compress,
                        help="gzip the matrix files (default: on)")
    output.add_argument("--excel", action=argparse.BooleanOptionalAction, default=defaults.excel,
                        help="write a single .xlsx workbook (default: on)")
    output.add_argument("--plots", action=argparse.BooleanOptionalAction, default=defaults.plots,
                        help="write the QC figure (default: on)")
    output.add_argument("--group-col", metavar="COLUMN",
                        help="sample-table column used to colour the PCA (default: best guess)")

    behaviour = parser.add_argument_group("behaviour")
    behaviour.add_argument("--refresh", action="store_true", help="re-download even if a cached copy exists")
    behaviour.add_argument("--keep-raw", action=argparse.BooleanOptionalAction, default=defaults.keep_raw,
                           help="keep downloaded files in <outdir>/<GSE>/raw so re-runs are offline (default: on)")
    behaviour.add_argument("--geoparse", action=argparse.BooleanOptionalAction, default=defaults.allow_geoparse,
                           help="allow the GEOparse fallback parser (default: on)")
    behaviour.add_argument("-q", "--quiet", action="store_true")
    behaviour.add_argument("-v", "--verbose", action="store_true")
    behaviour.add_argument("--version", action="version", version=f"geo-extract {__version__}")
    return parser


def print_summary(result: SeriesResult) -> None:
    log("")
    log("-" * 72)
    for dataset in result.datasets:
        title = str(dataset.series.get("title", ""))[:90]
        log(f"{dataset.label}: {title}")
        log(f"  samples   {dataset.samples.shape[0]}")
        log(f"  features  {dataset.matrix.shape[0]}   (source: {dataset.matrix_source})")
        if not dataset.qc.get("empty", True):
            log(f"  scale     min {dataset.qc.get('min')}  max {dataset.qc.get('max')}  "
                f"missing {dataset.qc.get('pct_missing_values')}%  -> {dataset.qc.get('suggested_transform')}")
        if dataset.design_candidates:
            best = dataset.design_candidates[0]
            others = ", ".join(item["column"] for item in dataset.design_candidates[1:5])
            log(f"  design    {best['column']} ({best['n_levels']} levels)"
                + (f"; also {others}" if others else ""))
        if dataset.qc.get("metadata_matches_matrix") is False:
            log("  note      matrix columns and metadata rows do not match exactly (see the QC report)")
        for key, name in dataset.outputs.items():
            log(f"    {key:30} {name}")
    if result.warnings:
        log(f"  {len(result.warnings)} warning(s) recorded in {result.accession}_manifest.json")
    log(f"  files in  {result.outdir}")
    log("-" * 72)


def main(argv: Sequence[str] | None = None) -> int:
    global VERBOSITY
    parser = build_parser()
    args = parser.parse_args(argv)

    accessions = list(args.accessions)
    if args.from_file:
        try:
            for line in args.from_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    accessions.append(line.split()[0])
        except OSError as exc:
            parser.error(f"could not read {args.from_file}: {exc}")
    if not accessions:
        parser.print_help()
        return 2

    VERBOSITY = 0 if args.quiet else (2 if args.verbose else 1)
    options = Options(
        outdir=args.outdir,
        metadata_only=args.metadata_only,
        annotate=args.annotate,
        collapse=args.collapse,
        log2=args.log2,
        fmt=args.fmt,
        compress=args.gzip,
        excel=args.excel,
        plots=args.plots,
        slim=args.slim,
        group_column=args.group_col,
        supp=args.supp,
        max_supp_mb=args.max_supp_mb,
        refresh=args.refresh,
        keep_raw=args.keep_raw,
        write=True,
        allow_geoparse=args.geoparse,
    )

    session = make_session()
    failures = 0
    for accession in dict.fromkeys(accessions):
        try:
            print_summary(extract_series(accession, options, session=session))
        except KeyboardInterrupt:
            print("\ninterrupted", file=sys.stderr)
            return 130
        except (GEOError, ValueError) as exc:
            print(f"FAILED {accession}: {exc}", file=sys.stderr)
            failures += 1
        except Exception as exc:                      # keep going through a batch of accessions
            print(f"FAILED {accession}: unexpected {type(exc).__name__}: {exc}", file=sys.stderr)
            failures += 1

    if failures:
        print(f"{failures} of {len(set(accessions))} accession(s) failed", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
