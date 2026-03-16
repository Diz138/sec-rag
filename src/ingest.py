import json
import re
from dataclasses import dataclass
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

_HEADER_FIELDS = {
    "Company": "company",
    "Ticker": "ticker",
    "Filing Type": "filing_type",
    "Filing Date": "filing_date",
    "Report Period": "report_period",
    "Quarter": "quarter",
    "CIK": "cik",
}
# marks the start of readable SEC filing text.
_XBRL_BOUNDARY = "UNITED STATES"
_KEEP_SECTIONS: dict[str, set[str]] = {
    "10-K": {"1", "1A", "7", "7A"},
    "10-Q": {"1", "1A", "2"},
}
_SECTION_NAMES: dict[str, str] = {
    "1": "Business / Financial Statements",
    "1A": "Risk Factors",
    "2": "MD&A",
    "7": "MD&A",
    "7A": "Market Risk",
}

# Matches body Item section headers across the separator styles confirmed in this corpus:
#   period  "Item 1A. ..."
#   em dash "Item 1A—..."
# A space-only and - separator is intentionally excluded: "Item 7 of Part II"
# The TOC exclusion pattern (pipe + title + pipe + page-number) handles all TOC styles.
_ITEM_HEADER_RE = re.compile(
    r"Item[\s\xa0]+(\d+[A-Za-z]?)[.\u2014][\s\xa0]*(?![\s\xa0]*\|[^|\n]+\|[\s\xa0]*\d)",
    re.IGNORECASE,
)

_MIN_SECTION_CHARS = 200
# All-MiniLM-L6-v2 has 512-token hard limit.
CHUNK_SIZE = 2000
CHUNK_OVERLAP = 200
_SENTENCE_SEARCH_WINDOW = 400
_SENTENCE_END_RE = re.compile(r'[.!?]["\s]')

COLLECTION_NAME = "sec_filings"
COMPANY_MAP_PATH = "data/company_map.json"
COMPANY_PATTERNS_PATH = "data/company_patterns.json"


_TRADE_ALIASES: dict[str, str] = {
    "google": "GOOG",
    "facebook": "META",
}

_AMP_CO_RE = re.compile(r"\s*&\s*co\.?\s*$", re.IGNORECASE)
_TRAILING_AND_RE = re.compile(r"\s*\band\s*$", re.IGNORECASE)
_CORP_SUFFIX_RE = re.compile(
    r",?\s*\b("
    r"incorporated|corporation|limited|company|holdings?|group|"
    r"inc\.?|corp\.?|ltd\.?|llc|lp|plc|"
    r"platforms?|technologies?|communications?|services?|scientific"
    r")\s*$",
    re.IGNORECASE,
)
_DOTCOM_RE = re.compile(r"\.com$", re.IGNORECASE)


@dataclass
class Chunk:
    text: str
    chunk_index: int
    section_item_number: str
    section_title: str


@dataclass
class FilingMetadata:
    company: str = ""
    ticker: str = ""
    filing_type: str = ""
    filing_date: str = ""
    report_period: str = ""
    quarter: str = ""
    cik: str = ""
    source_file: str = ""


@dataclass
class CleanedFiling:
    metadata: FilingMetadata
    text: str
    raw_body: str = ""


@dataclass
class FilingSection:
    item_number: str
    title: str
    text: str


def _strip_corp_suffix(name: str) -> str:
    """
    Strip trailing corporate suffixes repeatedly until stable.
    "Apple Inc" → "Apple", "JPMorgan Chase & Co" → "JPMorgan Chase",

    Arguments:
        - name: the full legal company name to strip down

    Returns:
        - str: the name with common suffixes removed
    """
    result = name.strip()
    prev = None
    while result != prev:
        prev = result
        result = _AMP_CO_RE.sub("", result).strip()
        result = _TRAILING_AND_RE.sub("", result).strip()
        result = _CORP_SUFFIX_RE.sub("", result).strip().rstrip(",").strip()
        result = _DOTCOM_RE.sub("", result).strip()
    return result


def _build_company_patterns(company_map: dict[str, str]) -> list[tuple[str, str]]:
    """
    Generate (pattern, ticker) tuples from a {ticker: legal_name} map.

    Trade aliases (google, facebook) are always included.
    Result is sorted longest-first so multi-word patterns win over fragments.

    Arguments:
        - company_map: dict mapping tickers to legal company names

    Returns:
        - list of (pattern, ticker) tuples for retrieve.py to load directly
    """
    patterns: dict[str, str] = {}

    patterns.update(_TRADE_ALIASES)

    for ticker, legal_name in company_map.items():
        if not ticker or not legal_name:
            continue

        patterns[ticker.lower()] = ticker

        full = legal_name.lower().strip()
        if full:
            patterns[full] = ticker

        stripped = _strip_corp_suffix(legal_name).lower().strip()
        if stripped and stripped != full:
            patterns[stripped] = ticker

        words = stripped.split()
        if len(words) >= 2 and len(words[0]) >= 5:
            patterns[words[0]] = ticker

    return sorted(patterns.items(), key=lambda kv: len(kv[0]), reverse=True)


def _parse_metadata_header(raw_text: str) -> FilingMetadata:
    """
    Extract structured fields from the 9-line header before the ==== separator.
    Each line is "Field: Value"; we stop at the first line that starts with "=".

    Arguments:
        - raw_text: the full text of the filing file, including header and body

    Returns:
        - FilingMetadata: structured metadata extracted from the header
    """
    meta = FilingMetadata()
    for line in raw_text.splitlines():
        if line.startswith("="):
            break
        if ":" in line:
            label, _, value = line.partition(":")
            label = label.strip()
            value = value.strip()
            attr = _HEADER_FIELDS.get(label)
            if attr:
                setattr(meta, attr, value)
    return meta


def _strip_xbrl(raw_text: str) -> str:
    """
    Remove the XBRL inline data block that sits between the ==== separator
    and the start of the human-readable filing text.

    Arguments:
        - raw_text: the full text of the filing file, including header and body

    Returns:
        - str: the raw text with the XBRL block removed, starting from the first
          occurrence of the boundary string.
    """
    boundary_idx = raw_text.find(_XBRL_BOUNDARY)
    if boundary_idx == -1:
        sep_idx = raw_text.find("=" * 10)
        return raw_text[sep_idx:] if sep_idx != -1 else raw_text

    return raw_text[boundary_idx:]


def _normalize_whitespace(text: str) -> str:
    """
    Clean up common artifacts in EDGAR text

    Arguments:
        - text: the raw text to normalize

    Returns:
        - str: the normalized text
    """
    text = text.replace("\xa0", " ")
    text = text.replace("|", " ")
    text = re.sub(r" {3,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_filing(raw_text: str, source_file: str = "") -> CleanedFiling:
    """
    Full cleaning pipeline for a single filing file.

    Arguments:
    - raw_text: the full text of the filing file, including header and body
    - source_file: optional filename for metadata tracking

    Returns:
    - CleanedFiling: structured metadata and cleaned text ready for section splitting
    """
    metadata = _parse_metadata_header(raw_text)
    metadata.source_file = source_file

    raw_body = _strip_xbrl(raw_text)
    normalized = _normalize_whitespace(raw_body)

    return CleanedFiling(metadata=metadata, text=normalized, raw_body=raw_body)


def split_sections(raw_body: str, filing_type: str) -> list[FilingSection]:
    """
    Split the XBRL-stripped body text into named sections by detecting Item N. headers.
    Returns only signal sections; everything else is discarded.

    Arguments:
        - raw_body: XBRL-stripped text with pipes still intact (CleanedFiling.raw_body)
        - filing_type: e.g. "10-K (Annual Report)" or "10-Q (Quarterly Report)"

    Returns:
        - list[FilingSection]: one per kept section, in document order.
    """
    if "10-Q" in filing_type:
        keep = _KEEP_SECTIONS["10-Q"]
    else:
        keep = _KEEP_SECTIONS["10-K"]

    _OPEN_QUOTES = {'"', "\u201c"}

    headers: list[tuple[int, str]] = []
    for m in _ITEM_HEADER_RE.finditer(raw_body):
        if m.start() > 0 and raw_body[m.start() - 1] in _OPEN_QUOTES:
            continue
        item_num = m.group(1).upper()
        headers.append((m.start(), item_num))

    sections: list[FilingSection] = []
    for i, (start, item_num) in enumerate(headers):
        if item_num not in keep:
            continue

        end = headers[i + 1][0] if i + 1 < len(headers) else len(raw_body)
        section_text = raw_body[start:end]

        if len(section_text) < _MIN_SECTION_CHARS:
            continue

        sections.append(
            FilingSection(
                item_number=item_num,
                title=_SECTION_NAMES.get(item_num, f"Item {item_num}"),
                text=_normalize_whitespace(section_text),
            )
        )

    best: dict[str, FilingSection] = {}
    for sec in sections:
        if sec.item_number not in best or len(sec.text) > len(best[sec.item_number].text):
            best[sec.item_number] = sec

    return list(best.values())


def _find_sentence_boundary(text: str, target: int) -> int:
    """
    Return the best cut position at or before `target` by finding the last
    sentence-ending punctuation in the search window. Falls back to `target`
    (hard cut) if no sentence boundary is found.

    Arguments:
        - text: the full section text
        - target: the ideal cut position (start + CHUNK_SIZE)

    Returns:
        - int: cut position — always <= target
    """
    window_start = max(0, target - _SENTENCE_SEARCH_WINDOW)
    window = text[window_start:target]

    last_match = None
    for m in _SENTENCE_END_RE.finditer(window):
        last_match = m

    if last_match is not None:
        return window_start + last_match.start() + 1

    return target


def chunk_section(section: FilingSection) -> list[Chunk]:
    """
    Break a FilingSection into overlapping fixed-size chunks, cutting at
    sentence boundaries where possible.

    Arguments:
        - section: a FilingSection with normalized text

    Returns:
        - list[Chunk]: ordered chunks ready for embedding, empty list if section
          text is blank.
    """
    text = section.text
    chunks: list[Chunk] = []
    start = 0
    chunk_index = 0

    while start < len(text):
        if start + CHUNK_SIZE >= len(text):
            chunk_text = text[start:].strip()
            if chunk_text:
                chunks.append(
                    Chunk(
                        text=chunk_text,
                        chunk_index=chunk_index,
                        section_item_number=section.item_number,
                        section_title=section.title,
                    )
                )
            break

        cut = _find_sentence_boundary(text, start + CHUNK_SIZE)

        chunk_text = text[start:cut].strip()
        if chunk_text:
            chunks.append(
                Chunk(
                    text=chunk_text,
                    chunk_index=chunk_index,
                    section_item_number=section.item_number,
                    section_title=section.title,
                )
            )
            chunk_index += 1

        next_start = cut - CHUNK_OVERLAP
        if next_start <= start:
            next_start = start + max(CHUNK_SIZE - CHUNK_OVERLAP, 1)
        start = next_start

    return chunks


def embed_and_store(
    chunks: list[Chunk],
    metadata: FilingMetadata,
    collection: chromadb.Collection,
    model: SentenceTransformer,
) -> int:
    """
    Embed all chunks from a single filing in one batch call and write them to
    ChromaDB. Returns the number of chunks stored.

    Arguments:
        - chunks: all chunks produced from a single filing
        - metadata: the filing's structured header fields
        - collection: the ChromaDB collection to write into
        - model: the already-loaded SentenceTransformer instance

    Returns:
        - int: the number of chunks stored in the collection
    """
    if not chunks:
        return 0

    texts = [chunk.text for chunk in chunks]

    # One forward pass for all chunks in this filing
    embeddings = model.encode(texts, show_progress_bar=False).tolist()

    ids: list[str] = []
    metadatas: list[dict[str, str | int | float | bool]] = []

    ftype_short = metadata.filing_type.split()[0]

    for chunk in chunks:
        doc_id = (
            f"{metadata.ticker}_{ftype_short}_{metadata.filing_date}"
            f"_item{chunk.section_item_number}_chunk{chunk.chunk_index}"
        )
        ids.append(doc_id)
        metadatas.append(
            {
                "ticker": metadata.ticker,
                "company": metadata.company,
                "filing_type": metadata.filing_type,
                "filing_date": metadata.filing_date,
                "report_period": metadata.report_period,
                "quarter": metadata.quarter,
                "cik": metadata.cik,
                "source_file": metadata.source_file,
                "section_item_number": chunk.section_item_number,
                "section_title": chunk.section_title,
                "chunk_index": chunk.chunk_index,
            }
        )

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,  # type: ignore[arg-type]
    )

    return len(chunks)


def ingest_corpus(
    corpus_dir: str = "data/corpus",
    chroma_dir: str = "chroma_db",
    company_map_path: str = COMPANY_MAP_PATH,
    company_patterns_path: str = COMPANY_PATTERNS_PATH,
) -> None:
    """
    Orchestrate the full ingestion pipeline over every .txt file in corpus_dir.
    For each file: clean → split sections → chunk → embed → store in ChromaDB.

    Arguments:
        - corpus_dir:       directory containing the .txt corpus files
        - chroma_dir:       directory where ChromaDB persists its index
        - company_map_path: path to write/update the {ticker: company} JSON map
    """
    files = sorted(Path(corpus_dir).glob("*.txt"))
    total = len(files)

    if total == 0:
        print(f"No .txt files found in {corpus_dir}")
        return

    print("Loading embedding model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    client = chromadb.PersistentClient(path=chroma_dir)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    map_file = Path(company_map_path)
    company_map: dict[str, str] = {}
    if map_file.exists():
        with map_file.open() as f:
            company_map.update(json.load(f))

    skipped = errors = total_chunks = 0

    for i, filepath in enumerate(files, 1):
        filename = filepath.name
        prefix = f"[{i:3d}/{total}]"

        existing = collection.get(where={"source_file": filename}, limit=1)
        if existing["ids"]:
            print(f"{prefix} SKIP {filename}")
            skipped += 1
            try:
                header = filepath.read_text(encoding="utf-8", errors="replace")[:500]
                meta = _parse_metadata_header(header)
                if meta.ticker and meta.company:
                    company_map[meta.ticker] = meta.company
            except Exception:
                pass
            continue

        try:
            raw_text = filepath.read_text(encoding="utf-8", errors="replace")
            cleaned = clean_filing(raw_text, source_file=filename)
            sections = split_sections(cleaned.raw_body, cleaned.metadata.filing_type)

            all_chunks: list[Chunk] = []
            for section in sections:
                all_chunks.extend(chunk_section(section))

            if not all_chunks:
                print(f"{prefix} WARN {filename} — no chunks produced")
                continue

            n = embed_and_store(all_chunks, cleaned.metadata, collection, model)
            total_chunks += n

            if cleaned.metadata.ticker and cleaned.metadata.company:
                company_map[cleaned.metadata.ticker] = cleaned.metadata.company

            print(
                f"{prefix} OK   {cleaned.metadata.ticker:6s} "
                f"{cleaned.metadata.filing_type.split()[0]} "
                f"{cleaned.metadata.filing_date} → "
                f"{len(sections)} sections, {n} chunks"
            )

        except Exception as e:
            print(f"{prefix} ERR  {filename} — {e}")
            errors += 1

    if company_map:
        map_file.parent.mkdir(parents=True, exist_ok=True)

        with map_file.open("w") as f:
            json.dump(company_map, f, indent=2, sort_keys=True)

        patterns = _build_company_patterns(company_map)
        with Path(company_patterns_path).open("w") as f:
            json.dump(patterns, f, indent=2)

        print(
            f"Company map saved:      {len(company_map)} companies → {company_map_path}\n"
            f"Company patterns saved: {len(patterns)} patterns  → {company_patterns_path}"
        )

    print(
        f"\nDone. {total - skipped - errors} indexed, "
        f"{skipped} skipped, {errors} errors, "
        f"{total_chunks} total chunks."
    )


if __name__ == "__main__":
    ingest_corpus()
