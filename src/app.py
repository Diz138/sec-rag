import streamlit as st

from generate import GenerationResult, generate
from retrieve import RetrievalResult, retrieve

st.set_page_config(
    page_title="SEC Filing LLM",
    layout="centered",
)

st.title("SEC Filing LLM")
st.caption(
    "Ask questions about 10-K and 10-Q filings from 54 major US companies (2022-2026). "
    "Answers are grounded in the filing corpus and cite their sources."
)

if "messages" not in st.session_state:
    st.session_state.messages = []


def _render_sources(retrieval: RetrievalResult) -> None:
    """Collapsible expander showing each retrieved chunk and its provenance.

    Arguments:
        - retrieval: The RetrievalResult containing the chunks to display.
    """
    if not retrieval.chunks:
        return
    n = len(retrieval.chunks)
    with st.expander(f"{n} source chunk{'s' if n != 1 else ''}"):
        for chunk in retrieval.chunks:
            ftype = chunk.filing_type.split()[0]
            st.markdown(
                f"**{chunk.ticker}** &nbsp;·&nbsp; {ftype} &nbsp;·&nbsp; "
                f"{chunk.filing_date} &nbsp;·&nbsp; "
                f"Item {chunk.section_item_number} — {chunk.section_title} "
                f"&nbsp;·&nbsp; score {chunk.score:.3f}"
            )
            preview = chunk.text[:300].rstrip() + ("…" if len(chunk.text) > 300 else "")
            st.caption(preview)
            st.divider()


def _render_meta(retrieval: RetrievalResult, result: GenerationResult) -> None:
    """Single-line caption with retrieval decisions and token usage.

    Arguments:
        - retrieval: The RetrievalResult containing the retrieval metadata to display.
        - result: The GenerationResult containing the generation metadata to display.
    """
    tickers = ", ".join(retrieval.tickers_queried) if retrieval.tickers_queried else "global"
    sections = " ".join(f"§{s}" for s in retrieval.sections_targeted) or "all"
    date_str = retrieval.date_label or "—"
    tokens = f"{result.input_tokens} in / {result.output_tokens} out"
    st.caption(
        f"{tickers} &nbsp;|&nbsp; {sections} &nbsp;|&nbsp; {date_str} &nbsp;|&nbsp; {tokens} tokens"
    )


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            _render_sources(msg["retrieval"])
            _render_meta(msg["retrieval"], msg["result"])


if prompt := st.chat_input("Ask about a company's financials, risks, or strategy…"):
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("Searching filings…"):
            retrieval = retrieve(prompt)

        with st.spinner("Generating answer…"):
            result = generate(prompt, retrieval)

        st.markdown(result.answer)
        _render_sources(retrieval)
        _render_meta(retrieval, result)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result.answer,
            "retrieval": retrieval,
            "result": result,
        }
    )
