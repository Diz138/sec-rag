import os
from dataclasses import dataclass

from dotenv import load_dotenv
from groq import Groq

from retrieve import RetrievalResult, RetrievedChunk

load_dotenv()


# 128k context window
_DEFAULT_MODEL = "llama-3.3-70b-versatile"
_MAX_OUTPUT_TOKENS = 1_024
_TEMPERATURE = 0.1

_SYSTEM_PROMPT = """\
You are a financial analyst assistant. Your answers must be grounded exclusively \
in the SEC filing excerpts provided. Do not use any outside knowledge.

Rules:
- Cite the source filing immediately after each claim: (TICKER, FILING TYPE, DATE). \
Cite only the specific filing the claim came from — do not list all retrieved filings.
- Do not infer, extrapolate, or add any detail that is not explicitly stated in the \
excerpts. Every claim must be traceable to a specific excerpt.
- If the retrieved excerpts are from a different company than the one being asked about, \
say so and do not answer using the wrong company's data.
- If the excerpts do not contain enough information to answer the question, say so \
clearly. Do not fill gaps with general knowledge or estimates.
- Be concise and factual."""


@dataclass
class GenerationResult:
    answer: str
    model: str
    input_tokens: int
    output_tokens: int


def _format_context(chunks: list[RetrievedChunk]) -> str:
    """
    Render each chunk with a source header so the LLM knows exactly which
    filing each passage came from.

    Arguments:
        - chunks: The list of RetrievedChunk objects to format into the context string.

    Returns:
        - A single string containing all chunks.
    """
    parts = []
    for chunk in chunks:
        ftype = chunk.filing_type.split()[0]
        header = (
            f"[{chunk.ticker} | {ftype} | {chunk.filing_date}"
            f" | Item {chunk.section_item_number} \u2014 {chunk.section_title}]"
        )
        parts.append(f"{header}\n{chunk.text}")
    return "\n\n".join(parts)


def generate(
    question: str,
    retrieval: RetrievalResult,
    model: str = _DEFAULT_MODEL,
) -> GenerationResult:
    """
    Assemble the retrieved context into a prompt and call Groq once.

    Arguments:
        - question:  the user's natural-language question
        - retrieval: the RetrievalResult from retrieve.retrieve()
        - model:     Groq model ID (defaults to llama-3.3-70b-versatile)

    Returns:
        - A GenerationResult containing the answer and metadata about the generation.

    Raises:
        - RuntimeError: if GROQ_API_KEY is not set in the environment
    """
    if not retrieval.chunks:
        return GenerationResult(
            answer=(
                "No relevant information was found in the SEC filing corpus "
                "for this question. Try rephrasing or asking about a company "
                "and topic that is covered in the index."
            ),
            model=model,
            input_tokens=0,
            output_tokens=0,
        )

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")

    context = _format_context(retrieval.chunks)
    user_message = f"SEC FILING EXCERPTS:\n\n{context}\n\nQUESTION: {question}"

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        max_tokens=_MAX_OUTPUT_TOKENS,
        temperature=_TEMPERATURE,
    )

    return GenerationResult(
        answer=response.choices[0].message.content,
        model=response.model,
        input_tokens=response.usage.prompt_tokens,
        output_tokens=response.usage.completion_tokens,
    )
