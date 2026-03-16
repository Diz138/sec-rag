import json
import logging
import re
from dataclasses import dataclass
from datetime import date

import chromadb
from sentence_transformers import SentenceTransformer

from ingest import COLLECTION_NAME, COMPANY_PATTERNS_PATH

_EMBED_MODEL = "all-MiniLM-L6-v2"
_DEFAULT_CHROMA = "chroma_db"
# Groq's Llama models (128k context)
_CONTEXT_CHAR_BUDGET = 24_000

_COMPANY_PATTERNS: list[tuple[str, str]] | None = None


_TOPIC_SECTIONS: list[tuple[list[str], list[str]]] = [
    # Market risk / quantitative disclosures
    (
        [
            "market risk",
            "interest rate risk",
            "currency risk",
            "foreign exchange",
            "hedging",
            "quantitative and qualitative",
        ],
        ["7A"],
    ),
    # MD&A — revenue, growth, financials.
    (
        [
            "revenue",
            "sales",
            "growth",
            "outlook",
            "guidance",
            "earnings",
            "profit",
            "income",
            "operating results",
            "financial performance",
            "financial condition",
            "results of operations",
            "cash flow",
            "margin",
            "segment",
        ],
        ["7", "2"],
    ),
    # Risk factors
    (
        [
            "risk factor",
            "risk factors",
            "risks",
            "regulatory",
            "regulation",
            "compliance",
            "legal risk",
            "lawsuit",
            "litigation",
            "cybersecurity risk",
            "challenge",
            "threat",
            "uncertainty",
            "adverse",
        ],
        ["1A"],
    ),
    # Business overview
    (
        [
            "business",
            "product",
            "service",
            "segment",
            "strategy",
            "competition",
            "competitive",
            "market position",
            "operations overview",
        ],
        ["1"],
    ),
]

_ALL_SECTIONS: list[str] = ["1", "1A", "7", "7A", "2"]

_WORD_NUMS: dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


_model: SentenceTransformer | None = None
_collection: chromadb.Collection | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
        logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
        _model = SentenceTransformer(_EMBED_MODEL)
    return _model


def _get_collection(chroma_dir: str = _DEFAULT_CHROMA) -> chromadb.Collection:
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=chroma_dir)
        _collection = client.get_collection(COLLECTION_NAME)
    return _collection


@dataclass
class RetrievedChunk:
    text: str
    ticker: str
    company: str
    filing_type: str
    filing_date: str
    section_item_number: str
    section_title: str
    chunk_index: int
    score: float  # cosine similarity


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    tickers_queried: list[str]
    sections_targeted: list[str]
    date_label: str | None


def _get_company_patterns() -> list[tuple[str, str]]:
    global _COMPANY_PATTERNS
    if _COMPANY_PATTERNS is None:
        _COMPANY_PATTERNS = _load_company_patterns()
    return _COMPANY_PATTERNS


def _load_company_patterns(
    patterns_path: str = COMPANY_PATTERNS_PATH,
) -> list[tuple[str, str]]:
    """
    Load the pre-built [(pattern, ticker), ...] list from company_patterns.json.

    Arguments:
        - patterns_path: Path to the JSON file containing the company patterns.

    Returns:
        - A list of (pattern, ticker) tuples for company name matching.
    """
    try:
        with open(patterns_path) as f:
            return [tuple(item) for item in json.load(f)]
    except FileNotFoundError:
        print(f"[WARN] Company patterns not found at {patterns_path} — run ingest.py first.")
        return []
    except (json.JSONDecodeError, ValueError) as e:
        print(f"[WARN] Failed to parse {patterns_path}: {e}")
        return []


def _word_to_int(word: str) -> int:
    return _WORD_NUMS.get(word.lower(), int(word) if word.isdigit() else 1)


def _extract_tickers(question: str) -> list[str]:
    """
    Scan the question for known company names and tickers.

     Arguments:
        - question: The user's natural-language question.

     Returns:
        - A list of stock tickers corresponding to companies mentioned in the question.
    """
    q_lower = question.lower()
    first_pos: dict[str, int] = {}

    for name, ticker in _get_company_patterns():
        if ticker in first_pos:
            continue  # already found this company via a longer alias
        pattern = r"(?<![a-zA-Z0-9])" + re.escape(name) + r"(?![a-zA-Z0-9])"
        m = re.search(pattern, q_lower)
        if m:
            first_pos[ticker] = m.start()

    return [t for t, _ in sorted(first_pos.items(), key=lambda kv: kv[1])]


def _extract_sections(question: str) -> list[str]:
    """
    Map question content to the most relevant Item section numbers.

    Arguments:
        - question: The user's natural-language question.

    Returns:
        - A list of section item numbers (e.g. ["1A", "7"]) to use as filters in retrieval.
    """
    q_lower = question.lower()
    sections: list[str] = []
    seen: set[str] = set()

    for keywords, item_nums in _TOPIC_SECTIONS:
        if any(kw in q_lower for kw in keywords):
            for item in item_nums:
                if item not in seen:
                    sections.append(item)
                    seen.add(item)

    return sections


def _extract_date_filter(question: str) -> tuple[tuple[str, str] | None, str | None]:
    """
    Parse temporal phrases and return a ((date_from, date_to), label) pair
    for Python-side post-filtering of retrieved chunks.

    Arguments:
        - question: The user's natural-language question.

    Returns:
        - A tuple containing ((date_from, date_to), label) for filtering retrieved chunks.
          Returns (None, None) if no date constraint is found.
    """
    q = question.lower()
    today = date.today()

    m = re.search(r"(?:last|past)\s+(\w+)\s+years?", q)
    if m:
        n = _word_to_int(m.group(1))
        cutoff = f"{today.year - n}-01-01"
        return (cutoff, "9999-12-31"), f"last {n} year{'s' if n > 1 else ''}"

    if re.search(r"\brecent", q):
        cutoff = f"{today.year - 1}-01-01"
        return (cutoff, "9999-12-31"), "last 12 months"

    m = re.search(r"\b(20\d{2})\b", q)
    if m:
        year = m.group(1)
        return (f"{year}-01-01", f"{year}-12-31"), year

    return None, None


def _build_where(
    ticker: str | None,
    sections: list[str],
) -> dict | None:
    """
    Build a ChromaDB where clause for ticker and section filters.

    Arguments:
        - ticker: The stock ticker to filter by (e.g. "AAPL"), or None for no ticker filter.
        - sections: A list of section item numbers to filter by (e.g. ["1A", "7"]).

    Returns:
        - A dict representing the ChromaDB where clause, or None if no filters are applied.
    """
    conditions: list[dict] = []

    if ticker:
        conditions.append({"ticker": ticker})

    if sections:
        if len(sections) == 1:
            conditions.append({"section_item_number": sections[0]})
        else:
            conditions.append({"section_item_number": {"$in": sections}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def _query_collection(
    collection: chromadb.Collection,
    query_embedding: list[float],
    where: dict | None,
    n_results: int,
) -> list[RetrievedChunk]:
    """
    Run a single ChromaDB similarity query and return RetrievedChunk objects.

    Arguments:
        - collection: The ChromaDB collection to query.
        - query_embedding: The embedding vector for the user's question.
        - where: The ChromaDB where clause dict for filtering by ticker/section.
        - n_results: The number of results to return (will be capped by ChromaDB

    Returns:
        - A list of RetrievedChunk objects containing the retrieved context and metadata.
    """
    try:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
    except Exception:
        try:
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=1,
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        except Exception:
            return []

    chunks: list[RetrievedChunk] = []
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    distances = results["distances"][0]

    for doc, meta, dist in zip(docs, metas, distances):
        chunks.append(
            RetrievedChunk(
                text=doc,
                ticker=meta.get("ticker", ""),
                company=meta.get("company", ""),
                filing_type=meta.get("filing_type", ""),
                filing_date=meta.get("filing_date", ""),
                section_item_number=meta.get("section_item_number", ""),
                section_title=meta.get("section_title", ""),
                chunk_index=int(meta.get("chunk_index", 0)),
                score=round(1.0 - dist, 4),
            )
        )

    return chunks


def retrieve(
    question: str,
    chroma_dir: str = _DEFAULT_CHROMA,
    top_k: int = 5,
) -> RetrievalResult:
    """
    Parse the question, query ChromaDB, and return balanced context chunks.

    Arguments:
        - question:   the user's natural-language question
        - chroma_dir: path to the ChromaDB persistence directory
        - top_k:      max chunks to retrieve per company or globally

    Returns:
        - RetrievalResult with chunks grouped by company (for comparison questions)
    """
    collection = _get_collection(chroma_dir)
    model = _get_model()
    query_emb = model.encode(question).tolist()

    tickers = _extract_tickers(question)
    sections = _extract_sections(question)
    date_range, date_label = _extract_date_filter(question)

    # 3 companies → 4 chunks each; 2 → 6; 1 or 0 → top_k (default 5).
    n = max(len(tickers), 1)
    k = max(3, min(top_k, _CONTEXT_CHAR_BUDGET // (n * 2000)))

    # Over-fetch so post-filtering dates leaves enough chunks.
    fetch_k = k * 4 if date_range else k

    all_chunks: list[RetrievedChunk] = []

    if tickers:
        for ticker in tickers:
            where = _build_where(ticker, sections)
            chunks = _query_collection(collection, query_emb, where, fetch_k)
            if date_range:
                date_from, date_to = date_range
                chunks = [c for c in chunks if date_from <= c.filing_date <= date_to]
            chunks.sort(key=lambda c: c.score, reverse=True)
            all_chunks.extend(chunks[:k])
    else:
        where = _build_where(None, sections)
        chunks = _query_collection(collection, query_emb, where, fetch_k * 2)
        if date_range:
            date_from, date_to = date_range
            chunks = [c for c in chunks if date_from <= c.filing_date <= date_to]
        chunks.sort(key=lambda c: c.score, reverse=True)
        all_chunks = chunks[: _CONTEXT_CHAR_BUDGET // 2000]

    return RetrievalResult(
        chunks=all_chunks,
        tickers_queried=tickers,
        sections_targeted=sections,
        date_label=date_label,
    )
