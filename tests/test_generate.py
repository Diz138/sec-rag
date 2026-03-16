from generate import GenerationResult, _format_context, generate
from retrieve import RetrievalResult, RetrievedChunk


def _make_chunk(
    ticker="AAPL",
    filing_type="10-K (Annual Report)",
    filing_date="2024-11-01",
    section_item_number="7",
    section_title="MD&A",
    text="Revenue increased 6% year-over-year driven by iPhone and Services growth.",
    score=0.75,
) -> RetrievedChunk:
    return RetrievedChunk(
        text=text,
        ticker=ticker,
        company="Apple Inc",
        filing_type=filing_type,
        filing_date=filing_date,
        section_item_number=section_item_number,
        section_title=section_title,
        chunk_index=0,
        score=score,
    )


def _make_retrieval(chunks: list[RetrievedChunk]) -> RetrievalResult:
    return RetrievalResult(
        chunks=chunks,
        tickers_queried=[c.ticker for c in chunks],
        sections_targeted=["7"],
        date_label=None,
    )


def test_format_context_single_chunk():
    chunk = _make_chunk()
    result = _format_context([chunk])
    assert "AAPL" in result
    assert "10-K" in result
    assert "2024-11-01" in result
    assert "Item 7" in result
    assert "MD&A" in result
    assert chunk.text in result


def test_format_context_multiple_chunks_all_present():
    chunks = [
        _make_chunk(ticker="AAPL", text="Apple text."),
        _make_chunk(ticker="MSFT", text="Microsoft text."),
    ]
    result = _format_context(chunks)
    assert "AAPL" in result
    assert "MSFT" in result
    assert "Apple text." in result
    assert "Microsoft text." in result


def test_format_context_chunks_separated():
    """Multiple chunks must be separated by blank lines."""
    chunks = [_make_chunk(text="First."), _make_chunk(text="Second.")]
    result = _format_context(chunks)
    assert "\n\n" in result


def test_generate_empty_retrieval_returns_graceful_message():
    """No Groq call should be made when retrieval is empty."""
    result = generate("What is Apple's revenue?", _make_retrieval([]))
    assert isinstance(result, GenerationResult)
    assert result.answer != ""
    assert result.input_tokens == 0
    assert result.output_tokens == 0
