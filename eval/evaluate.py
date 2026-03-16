"""
Run with:
  uv run python eval/evaluate.py --samples 20 --seed 7
"""

import argparse
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import chromadb
from dotenv import load_dotenv
from groq import Groq

from generate import generate
from ingest import COLLECTION_NAME
from retrieve import retrieve

load_dotenv()

_CHROMA_PATH = "chroma_db"
_MODEL = "llama-3.3-70b-versatile"
_RETRY_DELAY = 65

_QUESTION_SYSTEM = (
    "You write specific, factual questions that financial analysts ask about SEC filings. "
    "Return only the question — no preamble, no explanation."
)
_QUESTION_USER = """\
Write one specific question whose answer is clearly contained in the excerpt below. \
The question must be answerable solely from this excerpt.

Filing: {ticker} | {filing_type} | {filing_date} | Item {section}

Excerpt:
{chunk_text}"""

_JUDGE_SYSTEM = (
    "You are an objective evaluator of financial Q&A systems. "
    "Reply with valid JSON only — no prose before or after the JSON object."
)
_JUDGE_USER = """\
QUESTION:
{question}

GROUND-TRUTH CONTEXT (the source chunk that was used to generate the question):
{source_chunk}

SYSTEM ANSWER:
{answer}

Score the system answer on two dimensions and return a JSON object:

{{
  "faithfulness": <integer 1-5>,
  "faithfulness_reason": "<one sentence>",
  "relevance": <integer 1-5>,
  "relevance_reason": "<one sentence>"
}}

Faithfulness — are all claims in the answer supported by the ground-truth context?
  5 = every claim is directly traceable to the context
  3 = mostly grounded with one unsupported claim
  1 = answer contains hallucinated or invented facts

Relevance — does the answer address the question?
  5 = fully and directly answers the question
  3 = partially answers but misses key points
  1 = off-topic or unhelpful refusal"""


@dataclass
class EvalSample:
    source_chunk: str
    ticker: str
    filing_type: str
    filing_date: str
    section: str
    question: str = ""
    answer: str = ""
    n_chunks_retrieved: int = 0
    faithfulness: int = 0
    faithfulness_reason: str = ""
    relevance: int = 0
    relevance_reason: str = ""
    error: str = ""


def _groq_call(client: Groq, system: str, user: str) -> str:
    """Call Groq with a system prompt and user prompt, returning the response content.

    Arguments:
        - client: an instance of the Groq client, initialized with the API key
        - system: the system prompt to provide to the model
        - user: the user prompt to provide to the model

    Returns:
        - The content of the model's response message, stripped of leading/trailing whitespace.
    """
    for attempt in range(2):
        try:
            resp = client.chat.completions.create(
                model=_MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                max_tokens=512,
                temperature=0.1,
            )
            return resp.choices[0].message.content.strip()
        except Exception as exc:
            if "429" in str(exc) and attempt == 0:
                print(f"      [rate limit] waiting {_RETRY_DELAY}s …")
                time.sleep(_RETRY_DELAY)
            else:
                raise
    return ""


def _generate_question(client: Groq, sample: EvalSample) -> str:
    """
    Generate a question for a given EvalSample using Groq.

    Arguments:
        - client: an instance of the Groq client, initialized with the API key
        - sample: the EvalSample for which to generate a question

    Returns:
        - A string containing the generated question.
    """
    ftype = sample.filing_type.split()[0]
    user = _QUESTION_USER.format(
        ticker=sample.ticker,
        filing_type=ftype,
        filing_date=sample.filing_date,
        section=sample.section,
        chunk_text=sample.source_chunk[:1_500],
    )
    return _groq_call(client, _QUESTION_SYSTEM, user)


def _judge(client: Groq, sample: EvalSample) -> tuple[int, str, int, str]:
    """
    Judge the faithfulness and relevance of a system answer for a given EvalSample using Groq.

    Arguments:
        - client: an instance of the Groq client, initialized with the API key
        - sample: the EvalSample containing the question, ground-truth context, and system answer

    Returns:
        - A tuple containing:
            - faithfulness score (int 1-5)
            - faithfulness reason (str)
            - relevance score (int 1-5)
            - relevance reason (str)
    """
    user = _JUDGE_USER.format(
        question=sample.question,
        source_chunk=sample.source_chunk[:1_500],
        answer=sample.answer,
    )
    raw = _groq_call(client, _JUDGE_SYSTEM, user)
    raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    scores = json.loads(raw)
    return (
        int(scores["faithfulness"]),
        str(scores.get("faithfulness_reason", "")),
        int(scores["relevance"]),
        str(scores.get("relevance_reason", "")),
    )


def _sample_chunks(n: int, seed: int) -> list[EvalSample]:
    """
    Sample N random chunks from the ChromaDB collection and return them as EvalSample objects.

    Arguments:
        - n: the number of chunks to sample
        - seed: the random seed to use for reproducibility

    Returns:
        - A list of EvalSample objects containing the sampled chunks and their metadata.
    """
    client = chromadb.PersistentClient(path=_CHROMA_PATH)
    collection = client.get_collection(COLLECTION_NAME)

    all_ids = collection.get(include=[])["ids"]
    if not all_ids:
        raise RuntimeError("ChromaDB collection is empty — run ingest.py first.")

    rng = random.Random(seed)
    selected = rng.sample(all_ids, min(n, len(all_ids)))
    result = collection.get(ids=selected, include=["documents", "metadatas"])

    samples = []
    for doc, meta in zip(result["documents"], result["metadatas"]):
        samples.append(
            EvalSample(
                source_chunk=doc,
                ticker=meta.get("ticker", ""),
                filing_type=meta.get("filing_type", ""),
                filing_date=meta.get("filing_date", ""),
                section=meta.get("section_item_number", ""),
            )
        )
    return samples


def run_evaluation(n_samples: int, seed: int) -> None:
    """
    Run the full evaluation pipeline

    Arguments:
        - n_samples: the number of chunks to sample and evaluate
        - seed: the random seed to use for sampling
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")

    client = Groq(api_key=api_key)

    print(f"\n{'═' * 72}")
    print(f"  SEC RAG — Synthetic Evaluation  (n={n_samples}, seed={seed})")
    print(f"{'═' * 72}\n")

    print("Sampling chunks from ChromaDB index…")
    samples = _sample_chunks(n_samples, seed)
    print(f"  {len(samples)} chunks sampled.\n")

    for i, sample in enumerate(samples, 1):
        label = f"[{i:2d}/{len(samples)}] {sample.ticker} | {sample.filing_date} | Item {sample.section}"
        print(label)

        try:
            sample.question = _generate_question(client, sample)
            print(f"         Q: {sample.question[:80]}…")
        except Exception as exc:
            sample.error = f"question gen: {exc}"
            print(f"         ERROR: {sample.error}")
            continue

        try:
            retrieval = retrieve(sample.question)
            result = generate(sample.question, retrieval)
            sample.answer = result.answer
            sample.n_chunks_retrieved = len(retrieval.chunks)
        except Exception as exc:
            sample.error = f"pipeline: {exc}"
            print(f"         ERROR: {sample.error}")
            continue

        try:
            (
                sample.faithfulness,
                sample.faithfulness_reason,
                sample.relevance,
                sample.relevance_reason,
            ) = _judge(client, sample)
            print(
                f"         faithfulness={sample.faithfulness}/5  "
                f"relevance={sample.relevance}/5  "
                f"chunks_retrieved={sample.n_chunks_retrieved}"
            )
        except Exception as exc:
            sample.error = f"judge: {exc}"
            print(f"         ERROR: {sample.error}")

    scored = [s for s in samples if s.faithfulness > 0 and s.relevance > 0]
    errors = [s for s in samples if s.error]

    print(f"\n{'─' * 72}")
    print(f"  Results  ({len(scored)}/{len(samples)} scored, {len(errors)} errors)")
    print(f"{'─' * 72}")

    if scored:
        avg_f = sum(s.faithfulness for s in scored) / len(scored)
        avg_r = sum(s.relevance for s in scored) / len(scored)
        print(f"  Mean faithfulness : {avg_f:.2f} / 5.00")
        print(f"  Mean relevance    : {avg_r:.2f} / 5.00")

        for label, attr in [("Faithfulness", "faithfulness"), ("Relevance", "relevance")]:
            dist = {k: sum(1 for s in scored if getattr(s, attr) == k) for k in range(1, 6)}
            row = "  " + label + " dist: " + "  ".join(f"{k}★:{v}" for k, v in dist.items())
            print(row)

        low = [s for s in scored if s.faithfulness <= 2 or s.relevance <= 2]
        if low:
            print(f"\n  {len(low)} low-scoring sample(s):")
            for s in low:
                print(
                    f"    [{s.ticker} {s.filing_date} Item {s.section}] "
                    f"F={s.faithfulness} R={s.relevance}"
                )
                print(f"    Q:  {s.question[:80]}")
                print(f"    Faithfulness: {s.faithfulness_reason}")
                print(f"    Relevance:    {s.relevance_reason}")
                print()

    if errors:
        print(f"\n  {len(errors)} error(s):")
        for s in errors:
            print(f"    [{s.ticker} {s.filing_date}] {s.error}")

    out_path = Path("eval/results.json")
    with open(out_path, "w") as f:
        json.dump(
            [
                {
                    "ticker": s.ticker,
                    "filing_date": s.filing_date,
                    "section": s.section,
                    "question": s.question,
                    "answer": s.answer,
                    "n_chunks_retrieved": s.n_chunks_retrieved,
                    "faithfulness": s.faithfulness,
                    "faithfulness_reason": s.faithfulness_reason,
                    "relevance": s.relevance,
                    "relevance_reason": s.relevance_reason,
                    "error": s.error,
                }
                for s in samples
            ],
            f,
            indent=2,
        )
    print(f"\n  Full results saved to {out_path}")
    print(f"{'═' * 72}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the SEC RAG pipeline synthetically.")
    parser.add_argument("--samples", type=int, default=30, help="Chunks to sample (default: 30)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()
    run_evaluation(args.samples, args.seed)
