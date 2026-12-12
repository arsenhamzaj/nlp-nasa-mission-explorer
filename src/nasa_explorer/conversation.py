"""Conservative multi-turn reference handling for an offline NASA search UI.

The resolver never invents entities or silently picks a subject from an
unrelated excerpt. It uses only explicit previous queries and cited sources.
Full conversational coreference requires a learned model and evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from .preprocessing import lexical_tokens


REFERENCE = re.compile(
    r"\b(?:it|its|this spacecraft|that spacecraft|this mission|"
    r"that mission|that telescope|the telescope|that rover)\b",
    re.IGNORECASE,
)
ORDINAL_FOLLOWUP = re.compile(
    r"^\s*(?:and\s+)?(?:what about|how about|and|when was|what was)"
    r"\s+(?:the\s+)?(?P<ordinal>first|second|third|fourth|1st|2nd|3rd|4th)"
    r"(?:\s+(?:one|research|study|project))?\s*[?.!]?\s*$",
    re.IGNORECASE,
)
REVIEW_WORDS = frozenset({
    "the", "a", "an", "nasa", "mission", "spacecraft", "program",
    "what", "which", "how", "tell", "me", "about", "when", "was",
    "were", "did", "is", "are", "does", "it", "and", "research",
})


@dataclass(frozen=True)
class QueryResolution:
    """Query to retrieve, or a clarification when the antecedent is unknown."""
    query: str
    note: str = ""
    clarification: str = ""


def _last_user_message(messages: list[dict]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return str(message.get("content", ""))
    return ""


def _last_sourced_answer(messages: list[dict]) -> dict | None:
    for message in reversed(messages):
        if message.get("role") == "assistant" and message.get("sources"):
            return message
    return None


def _subject_from_source(previous_user: str, answer: dict) -> str | None:
    sources = answer.get("sources") or []
    if not sources:
        return None
    first = sources[0]
    if first.get("category") not in {"missions", "spacecraft"}:
        return None
    title = str(first.get("title", "")).split(" — ")[0].strip()
    title = re.sub(r"\s+\([^)]*\)$", "", title).strip()
    if not title or len(title.split()) > 5 or len(title) > 60:
        return None
    if title.casefold().startswith(("what ", "why ", "when ", "how ")):
        return None

    meaningful = set(lexical_tokens(title)) - REVIEW_WORDS
    prior = set(lexical_tokens(previous_user))
    if not meaningful or len(meaningful & prior) < max(1, (len(meaningful) + 1) // 2):
        return None
    return title


def resolve_question(question: str, previous_messages: list[dict]) -> QueryResolution:
    """Resolve a small safe set of references; otherwise ask for specificity."""
    prior_user = _last_user_message(previous_messages)
    previous_answer = _last_sourced_answer(previous_messages)
    ordinal = ORDINAL_FOLLOWUP.match(question)
    if ordinal and "research" in set(lexical_tokens(prior_user)):
        from .answering import research_order
        if research_order(prior_user) is not None:
            choice = ordinal.group("ordinal")
            return QueryResolution(
                query=f"When did NASA do its {choice} research project?",
                note=f"Using NASA research as the topic of your previous question.",
            )

    if not REFERENCE.search(question):
        return QueryResolution(query=question)

    # "NASA did its first mission" explicitly names the possessor. It is not
    # a dangling "its" that needs a prior assistant message.
    tokens = set(lexical_tokens(question))
    if (
        "nasa" in tokens
        and "its" in tokens
        and "it" not in tokens
        and not re.search(
            r"\b(?:this|that)\s+(?:spacecraft|mission|telescope|rover)\b",
            question,
            re.IGNORECASE,
        )
    ):
        return QueryResolution(query=question)
    if not previous_answer or not prior_user:
        return QueryResolution(
            query=question,
            clarification=(
                "Which NASA mission or spacecraft does 'it' refer to? "
                "Please include its name."
            ),
        )
    subject = _subject_from_source(prior_user, previous_answer)
    if subject is None:
        return QueryResolution(
            query=question,
            clarification=(
                "I can't reliably identify the mission or spacecraft from the "
                "previous sources. Please name the subject you mean."
            ),
        )

    # Explicitly choose a non-pronominal question; keep the user's intent.
    resolved = re.sub(
        r"\b(?:this|that)\s+(?:spacecraft|mission|telescope|rover)\b",
        subject,
        question,
        flags=re.IGNORECASE,
    )
    resolved = re.sub(r"\bits\b", subject + "'s", resolved, flags=re.IGNORECASE)
    resolved = re.sub(r"\bit\b", subject, resolved, flags=re.IGNORECASE)
    return QueryResolution(
        query=resolved,
        note=f"Interpreting the reference as {subject}.",
    )
