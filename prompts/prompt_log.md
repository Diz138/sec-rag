# Prompt Iteration Log

This document records the prompt template decisions made during development of the SEC RAG pipeline — why each design choice was made, what was tried and rejected, and the final form of each prompt.

---

## Answer generation prompt (`generate.py`)

### Goal

Produce a concise, factually grounded answer to a financial question using retrieved SEC filing excerpts as the only source of information. The answer must:

1. Be grounded exclusively in the provided excerpts (no model hallucination from pre-training)
2. Cite every key claim with the source filing
3. Admit when the context is insufficient rather than guess

---

### Iteration 1 — Baseline (minimal instruction)

**System prompt:**
```
You are a financial analyst. Answer the question using the provided context.
```

**Problems observed:**
- The model mixed retrieved content with pre-training knowledge about the companies. Revenue figures not present.
- No citations produced — the reader had no way to trace a claim back to a filing.
- When context was thin, the model paraphrased what it knew from training ("Generally, Apple's revenue has grown steadily…") rather than flagging the gap.

---

### Iteration 2 — Strict grounding + citation rule

**System prompt:**
```
You are a financial analyst assistant. Answer the user's question using ONLY the SEC filing
excerpts provided. Do not use any outside knowledge.

Rules:
- Cite the source of each key claim in parentheses: (TICKER, FILING TYPE, DATE).
- If the excerpts do not contain enough information to answer, say so clearly rather than guessing.
- Be concise and factual.
```

**Changes from iteration 1:**
- Added `ONLY` to the grounding instruction — makes the exclusivity explicit.
- Added `Do not use any outside knowledge` as a second, redundant enforcement. The model needs both to reliably suppress pre-training recall.
- Added the citation format rule with a concrete example: `(AAPL, 10-K, 2024-11-01)`. Without an example, citation formats varied wildly ("Apple 10-K", "see filing", "(Apple Inc.)", etc.).
- Added the explicit "say so clearly rather than guessing" instruction. Without this, the model treats insufficient context as a signal to draw on training knowledge.

**Results:**
- Citations appear on every substantive claim in tested runs.
- When queried about topics not in the corpus ("What is Apple's current stock price?"), the model correctly responds that the information is not in the provided excerpts.
- Answers stay on-topic and avoid filler hedging language.

---

### Context assembly: chunk header format

The retrieved chunks are injected into the user message so the model can clearly distinguish instructions from data.

**Format tried first — plain text:**
```
Apple (10-K, 2024-11-01): Revenue increased 6% year-over-year...
```

**Problem:** Inconsistent parsing when multiple chunks were concatenated. The model occasionally attributed a chunk to the wrong company when the header style was ambiguous.

**Format adopted:**
```
[AAPL | 10-K | 2024-11-01 | Item 7 — MD&A]
Revenue increased 6% year-over-year driven by iPhone and Services growth.

[MSFT | 10-K | 2024-07-25 | Item 7 — MD&A]
Cloud revenue grew 29% year-over-year...
```

**Why this works:**
- Square brackets create a visually distinct, machine-parseable delimiter that the model reliably treats as metadata rather than body text.
- Pipe-separated fields make the header predictable — ticker, type, date, and section always appear in the same positions.
- The em-dash (`—`) in `Item 7 — MD&A` mirrors SEC document formatting.
- Blank lines between chunks give the model clear paragraph boundaries.

**User message template:**
```
SEC FILING EXCERPTS:

[AAPL | 10-K | 2024-11-01 | Item 7 — MD&A]
<chunk text>

[MSFT | 10-K | 2024-07-25 | Item 7 — MD&A]
<chunk text>

QUESTION: <user question>
```

Separating `SEC FILING EXCERPTS:` and `QUESTION:` with distinct labels ensures the model treats them as different structural elements — context vs. task.

---

### Iteration 3 — Targeted fixes from synthetic evaluation

**Final system prompt:**
```
You are a financial analyst assistant. Your answers must be grounded exclusively
in the SEC filing excerpts provided. Do not use any outside knowledge.

Rules:
- Cite the source filing immediately after each claim: (TICKER, FILING TYPE, DATE).
  Cite only the specific filing the claim came from — do not list all retrieved filings.
- Do not infer, extrapolate, or add any detail that is not explicitly stated in the
  excerpts. Every claim must be traceable to a specific excerpt.
- If the retrieved excerpts are from a different company than the one being asked about,
  say so and do not answer using the wrong company's data.
- If the excerpts do not contain enough information to answer the question, say so
  clearly. Do not fill gaps with general knowledge or estimates.
- Be concise and factual.
```

**Motivation:** `eval/evaluate.py` was run with `--samples 20 --seed 42`, producing:
- Mean faithfulness: **2.80 / 5**
- Mean relevance: **3.20 / 5**
- Faithfulness distribution: `1★:10  3★:2  5★:8` — bimodal

Manual review of `eval/results.json` identified three prompt-addressable failure patterns:

**1. Citation list bloat**
KO listed 9 citations (`KO, 10-Q, <date>` repeated for every retrieved filing) for a single-sentence answer. The judge correctly penalised these because the extra citations were not grounded in the source chunk.

Root cause: the original rule said "cite the source of each key claim" — the model interpreted this as "cite everything retrieved" rather than "cite the specific filing this sentence came from."

**2. Company mismatch not caught**
XOM was asked about its lease liabilities. Retrieval returned AMZN chunks (semantically similar — both companies have large lease portfolios). The model answered with AMZN numbers without flagging the wrong company.

Root cause: the prompt had no instruction to check whether the retrieved excerpts are actually about the company being asked about.

**3. Extrapolation from adjacent retrieved context**
AMD's answer included "AMD Infinity Fabric switch" and "custom-ready chiplet platform" — details from other retrieved chunks, not the source.

Root cause: "Do not use any outside knowledge" was interpreted narrowly as pre-training knowledge. The model felt free to cross-reference between retrieved chunks and add adjacent detail.


**Failures not addressed by prompt changes:** Three samples scored 1/1 due to zero chunks retrieved (ADBE Item 7, DIS 2022 Item 2). These are retrieval failures — the correct chunk was not semantically similar enough to the generated question. No prompt change can fix a retrieval miss.

---

### Model and temperature

| Parameter | Value | Rationale |
|---|---|---|
| Model | `llama-3.3-70b-versatile` | Best quality on Groq's free tier as of early 2026. 128k context window easily fits the 24k-character retrieval budget. |
| Temperature | `0.1` | Near-deterministic. For factual Q&A grounded in provided text, low temperature reduces variance in how claims are expressed. High temperature is appropriate for creative tasks; this is not one. |
| Max output tokens | `1,024` | Financial answers should be concise. 1,024 tokens (~750 words) is enough for a thorough multi-company comparison. Uncapped generation occasionally produces overly long answers that pad with restated context. |
