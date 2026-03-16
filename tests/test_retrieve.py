from datetime import date

import pytest

from ingest import (
    _build_company_patterns,
    _strip_corp_suffix,
)
from retrieve import (
    _build_where,
    _extract_date_filter,
    _extract_sections,
    _extract_tickers,
    _word_to_int,
)


@pytest.mark.parametrize(
    "word,expected",
    [
        ("one", 1),
        ("two", 2),
        ("three", 3),
        ("five", 5),
        ("ten", 10),
        ("TWO", 2),
        ("3", 3),
        ("0", 0),
        ("???", 1),
    ],
)
def test_word_to_int(word, expected):
    assert _word_to_int(word) == expected


def test_extract_single_company_by_name():
    tickers = _extract_tickers("What are Apple's risk factors?")
    assert tickers == ["AAPL"]


def test_extract_single_company_by_ticker_symbol():
    tickers = _extract_tickers("How has NVDA's revenue grown?")
    assert tickers == ["NVDA"]


def test_extract_multiple_companies_in_order():
    """Tickers must appear in question-mention order, not alphabetical."""
    tickers = _extract_tickers("Compare Apple and Microsoft revenue")
    assert tickers == ["AAPL", "MSFT"]


def test_extract_no_company():
    tickers = _extract_tickers("What are the main risk factors in the semiconductor industry?")
    assert tickers == []


def test_extract_no_partial_word_match():
    """'intel' inside 'intelligent' should not match as INTC."""
    tickers = _extract_tickers("The use of intelligent systems is growing rapidly.")
    assert "INTC" not in tickers


def test_extract_sections_revenue_maps_to_mda():
    sections = _extract_sections("How has revenue changed over the last year?")
    assert "7" in sections
    assert "2" in sections  # 10-Q MD&A also included


def test_extract_sections_risk_maps_to_1a():
    sections = _extract_sections("What are the main risk factors?")
    assert "1A" in sections


def test_extract_sections_market_risk_maps_to_7a():
    sections = _extract_sections("What is their exposure to interest rate risk?")
    assert "7A" in sections


def test_extract_sections_business_maps_to_1():
    sections = _extract_sections("Describe the company's business and products")
    assert "1" in sections


def test_extract_sections_no_match_returns_empty():
    """A question with no recognizable keywords should return an empty list."""
    sections = _extract_sections("xyz abc qrs")
    assert sections == []


def test_extract_sections_no_duplicates():
    """Each section number should appear at most once even if multiple keywords match."""
    sections = _extract_sections("revenue growth and earnings and margin")
    assert len(sections) == len(set(sections))


def test_date_filter_last_n_years():
    date_range, label = _extract_date_filter("How has revenue changed over the last two years?")
    assert label == "last 2 years"
    assert date_range is not None
    date_from, date_to = date_range
    assert date_from == f"{date.today().year - 2}-01-01"
    assert date_to == "9999-12-31"


def test_date_filter_recent():
    date_range, label = _extract_date_filter("What are the most recent risk factors?")
    assert label == "last 12 months"
    assert date_range is not None
    date_from, _ = date_range
    assert date_from == f"{date.today().year - 1}-01-01"


def test_date_filter_specific_year():
    date_range, label = _extract_date_filter("What was Apple's revenue in 2023?")
    assert label == "2023"
    assert date_range is not None
    date_from, date_to = date_range
    assert date_from == "2023-01-01"
    assert date_to == "2023-12-31"


def test_date_filter_no_date():
    date_range, label = _extract_date_filter("What are Apple's main risk factors?")
    assert date_range is None
    assert label is None


def test_build_where_no_constraints_returns_none():
    assert _build_where(None, []) is None


def test_build_where_ticker_only():
    assert _build_where("AAPL", []) == {"ticker": "AAPL"}


def test_build_where_single_section_only():
    assert _build_where(None, ["1A"]) == {"section_item_number": "1A"}


def test_build_where_multiple_sections_uses_in():
    assert _build_where(None, ["7", "2"]) == {"section_item_number": {"$in": ["7", "2"]}}


def test_build_where_ticker_and_single_section():
    where = _build_where("NVDA", ["7"])
    assert where == {"$and": [{"ticker": "NVDA"}, {"section_item_number": "7"}]}


def test_build_where_ticker_and_multiple_sections():
    where = _build_where("NVDA", ["7", "2"])
    assert where == {"$and": [{"ticker": "NVDA"}, {"section_item_number": {"$in": ["7", "2"]}}]}


@pytest.mark.parametrize(
    "name,expected",
    [
        ("Apple Inc", "Apple"),
        ("NVIDIA Corporation", "NVIDIA"),
        ("Meta Platforms Inc", "Meta"),
        ("JPMorgan Chase & Co", "JPMorgan Chase"),
        ("Amazon.com Inc", "Amazon"),
        ("Microsoft Corporation", "Microsoft"),
        ("Alphabet Inc", "Alphabet"),
        ("Berkshire Hathaway Inc", "Berkshire Hathaway"),
        ("Bank of America Corporation", "Bank of America"),
        ("Intel Corporation", "Intel"),
        ("Costco Wholesale Corporation", "Costco Wholesale"),
        ("Eli Lilly and Company", "Eli Lilly"),
        ("Johnson & Johnson", "Johnson & Johnson"),
        ("Tesla Inc", "Tesla"),
    ],
)
def test_strip_corp_suffix(name, expected):
    assert _strip_corp_suffix(name).lower() == expected.lower()


def test_build_patterns_includes_ticker():
    patterns = dict(_build_company_patterns({"AAPL": "Apple Inc"}))
    assert patterns.get("aapl") == "AAPL"


def test_build_patterns_first_word_heuristic():
    """'costco' must be generated from 'Costco Wholesale Corporation'."""
    patterns = dict(_build_company_patterns({"COST": "Costco Wholesale Corporation"}))
    assert patterns.get("costco") == "COST"


def test_build_patterns_first_word_skipped_when_too_short():
    """First word 'bank' (4 chars) must not be added as a standalone pattern."""
    patterns = dict(_build_company_patterns({"BAC": "Bank of America Corporation"}))
    assert "bank" not in patterns
    assert patterns.get("bank of america") == "BAC"


def test_build_patterns_includes_trade_aliases():
    """Trade aliases must always be present regardless of map contents."""
    patterns = dict(_build_company_patterns({}))
    assert patterns.get("google") == "GOOG"
    assert patterns.get("facebook") == "META"


def test_build_patterns_skips_empty_entries():
    """Empty ticker or name must not produce a pattern."""
    patterns = dict(_build_company_patterns({"": "Some Company", "AAPL": ""}))
    assert "" not in patterns
