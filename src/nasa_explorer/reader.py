"""Optional local extractive QA over source-grounded NASA passages.

A SQuAD2-style reader extracts spans from text; its score is a model confidence
signal, not a guarantee the answer answers the question correctly.
"""

from __future__ import annotations

from math import isfinite

from .answering import (
    DATE_CUE,
    WHEN_QUESTION,
    _sentences,
    answer_bearing_hits,
    build_evidence,
    evidence_is_plausible,
    evidence_only_answer,
)


DEFAULT_QA_MODEL = "deepset/minilm-uncased-squad2"


def load_local_reader(model_name: str = DEFAULT_QA_MODEL):
    """Download a pre-trained local reader only when explicitly selected."""
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise RuntimeError(
            "The local answer reader requires transformers and PyTorch. "
            "Install requirements-reader.txt."
        ) from exc
    return pipeline(
        "question-answering",
        model=model_name,
        tokenizer=model_name,
        device=-1,
    )


def _supporting_sentence(answer: str, passage: str) -> str | None:
    """Find an exact contiguous answer span in an original source sentence."""
    for sentence in _sentences(passage):
        if answer in sentence:
            return sentence
    return None


def local_extractive_answer(
    question: str,
    hits: list[dict],
    reader,
    min_confidence: float = 0.35,
    max_passages: int = 5,
) -> dict:
    """Extract and cite an answer span, or decline when evidence is weak.

    The reader must support the Hugging Face pipeline(question=...,context=...).
    Strong constraints limit obvious wrong-topic and unrelated-year errors.
    """
    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be between 0 and 1")
    if max_passages < 1:
        raise ValueError("max_passages must be positive")

    possible = answer_bearing_hits(question, hits)
    if not evidence_is_plausible(question, possible):
        return evidence_only_answer(question, [])

    candidates: list[tuple[float, dict, str, str]] = []
    for hit in possible[:max_passages]:
        prediction = reader(
            question=question,
            context=hit["text"],
            handle_impossible_answer=True,
            max_answer_len=40,
        )
        if not isinstance(prediction, dict):
            continue
        span = str(prediction.get("answer") or "").strip()
        score = float(prediction.get("score") or 0)
        if not span or not isfinite(score) or score < min_confidence:
            continue
        sentence = _supporting_sentence(span, hit["text"])
        if sentence is None:
            continue
        if WHEN_QUESTION.search(question):
            # An arbitrary year elsewhere in a passage is not a date answer.
            if not DATE_CUE.search(span):
                continue
            if "answer_sentence" not in hit or span not in hit["answer_sentence"]:
                continue
        candidates.append((score, hit, span, sentence))

    if not candidates:
        fallback = evidence_only_answer(question, possible)
        if fallback["mode"] != "insufficient-evidence":
            fallback["answer"] = (
                "The local question-answering model could not extract a "
                "sufficiently confident short answer. Here are the NASA "
                "source passages instead:\n\n" + fallback["answer"]
            )
        return fallback

    score, selected, span, sentence = max(candidates, key=lambda item: item[0])
    sources = build_evidence(question, [selected], limit=1)
    sources[0]["excerpt"] = sentence
    return {
        "answer": (
            f"**Candidate answer extracted from NASA:** {span} [1]\n\n"
            f"Supporting sentence: {sentence}\n\n"
            "This is an extracted text span, not independently verified factual reasoning."
        ),
        "sources": sources,
        "mode": "local-extractive-candidate",
        "reader_confidence": round(score, 3),
    }
