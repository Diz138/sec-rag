from pathlib import Path

import pytest

from ingest import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CleanedFiling,
    FilingSection,
    chunk_section,
    clean_filing,
    split_sections,
)

FIXTURES = Path(__file__).parent / "fixtures"

SAMPLE_FILES = [
    ("aapl_10k_fixture.txt", "AAPL", "10-K (Annual Report)"),
    ("aapl_10q_fixture.txt", "AAPL", "10-Q (Quarterly Report)"),
    ("nvda_10k_fixture.txt", "NVDA", "10-K (Annual Report)"),
]
FILENAMES = [f for f, _, _ in SAMPLE_FILES]


@pytest.fixture(scope="module")
def cleaned_filings() -> dict[str, CleanedFiling]:
    """Load and clean all fixture files once per test session."""
    results = {}
    for filename, _, _ in SAMPLE_FILES:
        path = FIXTURES / filename
        raw = path.read_text(encoding="utf-8")
        results[filename] = clean_filing(raw, source_file=filename)
    return results


@pytest.fixture(scope="module")
def split_filings(cleaned_filings) -> dict[str, list[FilingSection]]:
    """Run section splitting on all cleaned fixtures once per test session."""
    return {
        filename: split_sections(cleaned_filings[filename].raw_body, ftype)
        for filename, _, ftype in SAMPLE_FILES
    }


@pytest.mark.parametrize("filename,expected_ticker,expected_filing_type", SAMPLE_FILES)
def test_metadata(cleaned_filings, filename, expected_ticker, expected_filing_type):
    assert cleaned_filings[filename].metadata.ticker == expected_ticker
    assert cleaned_filings[filename].metadata.filing_type == expected_filing_type


@pytest.mark.parametrize("filename,expected_ticker,expected_filing_type", SAMPLE_FILES)
def test_metadata_fields_populated(
    cleaned_filings, filename, expected_ticker, expected_filing_type
):
    """All required metadata fields must be non-empty."""
    m = cleaned_filings[filename].metadata
    assert m.company, "company should not be empty"
    assert m.filing_date, "filing_date should not be empty"
    assert m.cik, "cik should not be empty"


@pytest.mark.parametrize("filename,expected_ticker,expected_filing_type", SAMPLE_FILES)
def test_xbrl_stripped(cleaned_filings, filename, expected_ticker, expected_filing_type):
    """XBRL namespace tokens must not appear in the first 500 chars of cleaned body."""
    body_head = cleaned_filings[filename].text[:500]
    assert "xbrli" not in body_head, "xbrli namespace found — XBRL not fully stripped"
    assert "fasb.org" not in body_head, "XBRL taxonomy URI found — XBRL not fully stripped"


@pytest.mark.parametrize("filename", FILENAMES)
def test_raw_body_populated(cleaned_filings, filename):
    """raw_body must be non-empty and start with the XBRL boundary anchor."""
    raw = cleaned_filings[filename].raw_body
    assert len(raw) > 0, "raw_body is empty"
    assert raw.startswith("UNITED STATES"), "raw_body must start with SEC filing anchor"


@pytest.mark.parametrize("filename", FILENAMES)
def test_normalized_text_has_no_pipes(cleaned_filings, filename):
    """Normalized text field must have no pipe characters after whitespace normalization."""
    assert "|" not in cleaned_filings[filename].text


@pytest.mark.parametrize("filename", FILENAMES)
def test_sections_non_empty(split_filings, filename):
    """Every filing must yield at least one section."""
    assert len(split_filings[filename]) > 0, "No sections extracted"


@pytest.mark.parametrize("filename", FILENAMES)
def test_risk_factors_present(split_filings, filename):
    """Item 1A (Risk Factors) must be present in every filing — it's in both 10-K and 10-Q keep sets."""
    item_numbers = [s.item_number for s in split_filings[filename]]
    assert "1A" in item_numbers, f"Item 1A not found in {filename}"


@pytest.mark.parametrize("filename", FILENAMES)
def test_section_text_normalized(split_filings, filename):
    """Section text must be normalized — no pipe characters or non-breaking spaces."""
    for section in split_filings[filename]:
        assert "|" not in section.text, f"Pipe found in section {section.item_number} of {filename}"
        assert "\xa0" not in section.text, (
            f"\\xa0 found in section {section.item_number} of {filename}"
        )


def test_10k_sections_are_subset_of_keep_list(split_filings):
    """10-K sections must only contain items from the 10-K keep set."""
    allowed = {"1", "1A", "7", "7A"}
    for section in split_filings["aapl_10k_fixture.txt"]:
        assert section.item_number in allowed, (
            f"Unexpected 10-K section: Item {section.item_number}"
        )


def test_10q_sections_are_subset_of_keep_list(split_filings):
    """10-Q sections must only contain items from the 10-Q keep set."""
    allowed = {"1", "1A", "2"}
    for section in split_filings["aapl_10q_fixture.txt"]:
        assert section.item_number in allowed, (
            f"Unexpected 10-Q section: Item {section.item_number}"
        )


_SENTENCE = (
    "The company faces significant market and regulatory risks across all operating segments. "
)
_LONG_TEXT = _SENTENCE * 40  # ~3520 chars — forces at least 2 chunks
_SHORT_TEXT = _SENTENCE * 5  # ~440 chars — fits in a single chunk

_LONG_SECTION = FilingSection(item_number="1A", title="Risk Factors", text=_LONG_TEXT)
_SHORT_SECTION = FilingSection(item_number="7", title="MD&A", text=_SHORT_TEXT)


def test_short_section_produces_single_chunk():
    """A section shorter than CHUNK_SIZE must produce exactly one chunk."""
    chunks = chunk_section(_SHORT_SECTION)
    assert len(chunks) == 1


def test_long_section_produces_multiple_chunks():
    """A section longer than CHUNK_SIZE must be split into more than one chunk."""
    chunks = chunk_section(_LONG_SECTION)
    assert len(chunks) > 1


def test_chunk_indices_are_sequential():
    """chunk_index must start at 0 and increment by 1."""
    chunks = chunk_section(_LONG_SECTION)
    for i, chunk in enumerate(chunks):
        assert chunk.chunk_index == i, f"Expected chunk_index {i}, got {chunk.chunk_index}"


def test_chunks_do_not_exceed_size_limit():
    """No chunk may exceed CHUNK_SIZE characters (sentence boundary cuts at or before target)."""
    for chunk in chunk_section(_LONG_SECTION):
        assert len(chunk.text) <= CHUNK_SIZE, (
            f"Chunk {chunk.chunk_index} has {len(chunk.text)} chars, exceeds CHUNK_SIZE={CHUNK_SIZE}"
        )


def test_chunk_metadata_matches_section():
    """Every chunk must carry the correct section_item_number and section_title."""
    for chunk in chunk_section(_LONG_SECTION):
        assert chunk.section_item_number == "1A"
        assert chunk.section_title == "Risk Factors"


def test_overlap_connects_adjacent_chunks():
    """
    The end of chunk N must overlap with the start of chunk N+1.
    We verify that at least CHUNK_OVERLAP // 2 chars from the end of chunk N
    appear somewhere near the start of chunk N+1.
    """
    chunks = chunk_section(_LONG_SECTION)
    for i in range(len(chunks) - 1):
        tail = chunks[i].text[-(CHUNK_OVERLAP // 2) :]
        head = chunks[i + 1].text[:CHUNK_SIZE]
        assert tail in head, f"Expected overlap between chunk {i} and chunk {i + 1} but found none"


def test_empty_section_produces_no_chunks():
    """An empty section must produce an empty chunk list, not raise an error."""
    empty = FilingSection(item_number="1A", title="Risk Factors", text="")
    assert chunk_section(empty) == []
