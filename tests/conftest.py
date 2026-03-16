import pytest

import retrieve
from ingest import _build_company_patterns

_TEST_COMPANY_MAP: dict[str, str] = {
    "AAPL": "Apple Inc",
    "AMZN": "Amazon.com Inc",
    "BAC": "Bank of America Corporation",
    "COST": "Costco Wholesale Corporation",
    "GOOG": "Alphabet Inc",
    "INTC": "Intel Corporation",
    "JNJ": "Johnson & Johnson",
    "JPM": "JPMorgan Chase & Co",
    "META": "Meta Platforms Inc",
    "MSFT": "Microsoft Corporation",
    "NVDA": "NVIDIA Corporation",
    "TSLA": "Tesla Inc",
}


@pytest.fixture(autouse=True)
def patch_company_patterns(monkeypatch):
    """
    Replace the lazy-loaded _COMPANY_PATTERNS global with patterns built from
    the test map above. Monkeypatch restores the original None after each test
    so the lazy-load logic is not permanently bypassed.
    """
    patterns = _build_company_patterns(_TEST_COMPANY_MAP)
    monkeypatch.setattr(retrieve, "_COMPANY_PATTERNS", patterns)
