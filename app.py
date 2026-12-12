"""NASA Mission Explorer: local BM25 search, optional semantic search and RAG."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from nasa_explorer.answering import evidence_only_answer, generate_grounded_answer
from nasa_explorer.corpus import load_documents
from nasa_explorer.conversation import resolve_question
from nasa_explorer.curated import load_curated_passages
from nasa_explorer.history import (
    historical_research_order_answer,
    is_referential_followup,
    unresolved_reference_answer,
)
from nasa_explorer.answering import research_order
from nasa_explorer.hybrid import HybridRetriever
from nasa_explorer.preprocessing import build_passages
from nasa_explorer.retrieval import BM25Retriever
from nasa_explorer.reader import DEFAULT_QA_MODEL, load_local_reader, local_extractive_answer
from nasa_explorer.semantic import DEFAULT_MODEL, SemanticRetriever


st.set_page_config(
    page_title="NASA Mission Explorer",
    page_icon="🛰️",
    layout="centered",
)


@st.cache_resource(show_spinner=False)
def build_engine(method: str, model_name: str):
    """Build the selected retriever; cache models and vectors for the session."""
    documents = load_documents(ROOT)
    passages = build_passages(documents) + load_curated_passages(ROOT)
    lexical = BM25Retriever(passages)

    if method == "BM25":
        return lexical, len(documents), len(passages)

    semantic = SemanticRetriever.from_pretrained(
        passages,
        model_name=model_name,
        cache_path=ROOT / "data" / "derived" / "semantic_vectors.json",
    )
    if method == "Semantic":
        return semantic, len(documents), len(passages)
    return HybridRetriever(lexical, semantic), len(documents), len(passages)


@st.cache_resource(show_spinner=False)
def build_local_reader(model_name: str = DEFAULT_QA_MODEL):
    """Load the optional local extractive QA model once per process."""
    return load_local_reader(model_name)


def show_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"NASA source passages ({len(sources)})", expanded=True):
        for source in sources:
            st.markdown(
                f"**[{source['reference']}] {source['title']}**  \n"
                f"[Open original NASA article]({source['source_url']})"
            )
            st.caption(source["excerpt"])


st.title("🛰️ NASA Mission Explorer")
st.caption(
    "Explore NASA missions, planets, spacecraft and discoveries with original NASA sources. "
    "Our knowledge base is a fixed snapshot, not live NASA news."
)

with st.sidebar:
    st.header("Search settings")
    method = st.selectbox(
        "Retrieval method",
        ["BM25", "Semantic", "Hybrid"],
        help="Semantic and Hybrid search download an embedding model on first use.",
    )
    model_name = st.text_input(
        "Embedding model",
        value=DEFAULT_MODEL,
        disabled=(method == "BM25"),
    )
    answer_mode = st.radio(
        "Response mode",
        ["NASA evidence excerpts", "Local extractive answers (AI model)", "AI-generated answer (API key required)"],
        help=(
            "Offline evidence excerpts are not synthesized answers. The optional "
            "local reader extracts possible answers from the sources. "
            "Generated answers require an API key."
        ),
    )
    if answer_mode.startswith("Local extractive"):
        st.caption(f"Local reader: {DEFAULT_QA_MODEL}. Initial selection downloads a model.")
    st.caption("The Phase 1 notebook and original NASA documents are unchanged.")
    if st.button("Clear conversation"):
        st.session_state.messages = []

try:
    with st.spinner("Preparing NASA passages and search index..."):
        engine, document_count, passage_count = build_engine(method, model_name)
except Exception as exc:
    st.error(f"Could not load the search engine: {exc}")
    st.info(
        "BM25 mode works offline with the base dependencies. For semantic or "
        "hybrid mode, install requirements-app.txt and download the model."
    )
    st.stop()

st.caption(
    f"{document_count} collected NASA documents + reviewed source notes · "
    f"{passage_count} searchable passages · {method}"
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            show_sources(message.get("sources", []))

st.markdown("**Try an example**")
examples = [
    "Which spacecraft explored Ceres?",
    "Why is Pluto a dwarf planet?",
    "What did Cassini study at Saturn?",
]
suggestion = None
cols = st.columns(3)
for column, example in zip(cols, examples):
    with column:
        if st.button(example, use_container_width=True):
            suggestion = example

typed_question = st.chat_input("Ask a NASA question...", max_chars=600)
question = suggestion or typed_question
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            previous_messages = st.session_state.messages[:-1]
            resolved = resolve_question(question, previous_messages)
            lookup_question = resolved.query
            if resolved.clarification:
                result = {
                    "answer": resolved.clarification,
                    "sources": [],
                    "mode": "needs-clarification",
                }
            elif research_order(lookup_question) is not None:
                result = historical_research_order_answer(
                    lookup_question,
                    load_curated_passages(ROOT),
                    previous_messages=previous_messages,
                )
            elif is_referential_followup(lookup_question):
                result = unresolved_reference_answer(lookup_question)
            else:
                hits = engine.search(
                    lookup_question,
                    top_k=15 if lookup_question.strip().lower().startswith("when ") else 5,
                )
                if answer_mode.startswith("Local extractive"):
                    with st.spinner("Loading local question-answering model..."):
                        reader = build_local_reader()
                    result = local_extractive_answer(
                        lookup_question,
                        hits,
                        reader,
                    )
                elif answer_mode.startswith("AI-generated"):
                    if not os.environ.get("OPENAI_API_KEY"):
                        st.warning(
                            "OPENAI_API_KEY is not set. Showing NASA evidence excerpts instead."
                        )
                        result = evidence_only_answer(lookup_question, hits)
                    else:
                        result = generate_grounded_answer(
                            lookup_question,
                            hits,
                            model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
                        )
                else:
                    result = evidence_only_answer(question, hits)
        except Exception as exc:
            st.error(f"Search or answer generation failed: {exc}")
            result = {
                "answer": "I couldn't complete that request. Try the offline evidence mode.",
                "sources": [],
                "mode": "error",
            }
        if "resolved" in locals() and resolved.note:
            st.caption(resolved.note)
        st.markdown(result["answer"])
        show_sources(result["sources"])
        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
        })
