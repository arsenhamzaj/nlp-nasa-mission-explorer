"""Grounded first-research history and conservative pronoun-follow-up handling."""

from __future__ import annotations

import re

from .answering import build_evidence, is_first_research_query

REFERENTIAL_FOLLOWUP = re.compile(
    r"^\s*(?:is|was|were|does|did|do|can|could)\s+"
    r"(?:this|that|it|these|those)\b",
    re.I,
)
HISTORY_ID = "curated:nasa-naca-research-origins"


def is_referential_followup(question: str) -> bool:
    return bool(REFERENTIAL_FOLLOWUP.search(question))


def _last_answer_with_sources(messages: list[dict]) -> dict | None:
    for message in reversed(messages):
        if message.get("role") == "assistant" and message.get("sources"):
            return message
    return None


def historical_first_research_answer(
    question: str,
    curated_passages: list[dict],
    previous_messages: list[dict] | None = None,
) -> dict:
    """Explain established NASA history without fabricating a first project."""
    if not is_first_research_query(question):
        raise ValueError("Not a NASA first-research question")
    history = next(
        (p for p in curated_passages if p["passage_id"] == HISTORY_ID),
        None,
    )
    if history is None:
        return {
            "answer": "The available sources do not establish a date for NASA's first research project.",
            "sources": [],
            "mode": "insufficient-evidence",
        }

    previous = _last_answer_with_sources(previous_messages or [])
    source_passages = [history]
    had_uars_1991 = False
    if is_referential_followup(question) and previous:
        for source in previous["sources"]:
            source_text = source.get("text", "") + " " + source.get("excerpt", "")
            if "UARS" in source_text and "1991" in source_text:
                had_uars_1991 = True
                source_passages.append(source)
                break

    sources = build_evidence(question, source_passages, limit=2)
    if had_uars_1991:
        answer = (
            "No. The previous passage refers to the UARS satellite launched "
            "in 1991; it does **not** identify NASA's first research. [2] "
            "NASA began operations on October 1, 1958, inheriting research "
            "facilities from NACA, founded in 1915. [1] "
            "These sources do not establish one specific first NASA research project."
        )
    elif is_referential_followup(question) and previous:
        answer = (
            "The previous source does not establish that it was NASA's first "
            "research. NASA began operations on October 1, 1958 and inherited "
            "research facilities from NACA, founded in 1915. [1] "
            "These sources do not identify a unique first NASA research project."
        )
    elif is_referential_followup(question):
        answer = (
            "I cannot tell what 'this' refers to without an earlier event. "
            "For context, NASA began operations on October 1, 1958 "
            "and inherited research facilities from NACA, founded in 1915. [1] "
            "That is not a verified date of NASA's first individual project."
        )
    else:
        answer = (
            "The available sources do not identify one specific first NASA "
            "research project or its date. NASA began operations on "
            "**October 1, 1958**, inheriting NACA's earlier research facilities "
            "and programs; NACA was founded in 1915. [1] "
            "The date NASA started operations is not necessarily the date "
            "of its first individual research project."
        )
    return {"answer": answer, "sources": sources, "mode": "historical-context"}


def unresolved_reference_answer(question: str) -> dict:
    """Avoid pretending deictic questions are independent keyword searches."""
    if not is_referential_followup(question):
        raise ValueError("Not a referential follow-up")
    return {
        "answer": (
            "I can't verify what 'this' refers to from the question alone. "
            "Please name the mission, research project, or event so I can "
            "check the original NASA evidence."
        ),
        "sources": [],
        "mode": "needs-clarification",
    }

def historical_research_order_answer(
    question: str,
    curated_passages: list[dict],
    previous_messages: list[dict] | None = None,
) -> dict:
    """Treat any ordinal research request as unsupported chronology.

    Research is a continuous activity with many parallel projects; a date
    for one satellite or its 'second mission' is not evidence of NASA's
    second research project.
    """
    from .answering import research_order

    order = research_order(question)
    if order is None:
        raise ValueError("Not a numbered NASA research question")
    if order == "first":
        return historical_first_research_answer(
            question,
            curated_passages,
            previous_messages=previous_messages,
        )

    history = next(
        (p for p in curated_passages if p["passage_id"] == HISTORY_ID),
        None,
    )
    sources = build_evidence(question, [history], limit=1) if history else []
    answer = (
        "The available NASA sources do not establish a chronological "
        f"'{order} research project' or its date. NASA has conducted "
        "many research projects in parallel and inherited earlier NACA "
        "research when it began operations on October 1, 1958. "
        + ("[1] " if sources else "")
        + "The date of a spacecraft's second mission or mission extension "
        "does not identify NASA's second research project. "
        "To check a date, please name the particular research program, "
        "study, or mission."
    )
    return {
        "answer": answer,
        "sources": sources,
        "mode": "research-order-unverifiable",
    }

