from generate import generate
from retrieve import retrieve

QUESTIONS = [
    "What are the main risk factors Apple disclosed in its most recent annual report?",
    "How has NVIDIA's revenue and growth outlook changed over the last two years?",
    "Compare how Microsoft and Amazon describe their cloud computing strategies.",
    "What cybersecurity risks are large technology companies most concerned about?",
]

_DIVIDER = "─" * 72


def run_question(question: str, index: int, total: int) -> None:
    """Run the retrieval and generation steps for a single question, printing results to the console.

    Arguments:
        - question: the natural-language question to ask
        - index: the 1-based index of this question (for display purposes)
        - total: the total number of questions being run (for display purposes)
    """
    print(f"\n{_DIVIDER}")
    print(f"  Question {index}/{total}")
    print(f"{_DIVIDER}")
    print(f"  {question}")
    print(_DIVIDER)

    retrieval = retrieve(question)

    tickers = ", ".join(retrieval.tickers_queried) if retrieval.tickers_queried else "global"
    sections = ", ".join(f"§{s}" for s in retrieval.sections_targeted) or "all"
    date_info = f"  date filter : {retrieval.date_label}" if retrieval.date_label else ""
    print(f"  companies   : {tickers}")
    print(f"  sections    : {sections}")
    if date_info:
        print(date_info)
    print(f"  chunks found: {len(retrieval.chunks)}")
    print()

    result = generate(question, retrieval)

    print(result.answer)
    print()
    print(f"  [{result.model} | {result.input_tokens} in / {result.output_tokens} out tokens]")


def main() -> None:
    print(f"\n{'═' * 72}")
    print("  SEC RAG — End-to-End Pipeline Demo")
    print(f"{'═' * 72}")
    print("  Loading embedding model on first question...")

    total = len(QUESTIONS)
    for i, question in enumerate(QUESTIONS, 1):
        run_question(question, i, total)

    print(f"\n{'═' * 72}")
    print("  Done.")
    print(f"{'═' * 72}\n")


if __name__ == "__main__":
    main()
