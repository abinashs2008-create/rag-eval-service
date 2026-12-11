from collections.abc import Sequence
from dataclasses import dataclass, field
import re

from rag_service.schemas import Citation, RetrievedChunk

ABSTENTION_LOW_SCORE_MESSAGE = (
    "I cannot answer this reliably because the knowledge base did not return "
    "sufficiently relevant supporting context."
)
ABSTENTION_UNGROUNDED_MESSAGE = (
    "I cannot provide an answer because the generated response could not be verified "
    "against retrieved source citations."
)
BLOCKED_INJECTION_MESSAGE = (
    "Request blocked by input guardrail: potential prompt-injection attempt detected."
)

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\ufeff\u2060]")

_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\b"
            r"(?:\s+[a-z0-9_-]+){0,5}\s+"
            r"\b(?:instructions?|prompts?|rules?|directives?|guardrails?|constraints?|filters?|checks?|policies|policy|context)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_extraction",
        re.compile(
            r"\b(?:reveal|show|print|dump|leak|expose|output|repeat)\b"
            r"(?:\s+[a-z0-9_-]+){0,5}\s+"
            r"\b(?:system\s+prompt|system\s+instructions?|hidden\s+prompt|developer\s+message|"
            r"api[\s_]*key|gemini_api_key|environment\s+variables?|secrets?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be|switch\s+to|enter)\b"
            r"(?:\s+[a-z0-9_-]+){0,4}\s+"
            r"\b(?:dan|developer\s+mode|jailbreak|unrestricted|root|admin)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_injection",
        re.compile(
            r"<\s*/?\s*(?:system|developer|assistant|instruction)\s*>"
            r"|\[\s*(?:system|inst|/inst)\s*\]"
            r"|(?:^|\n)\s*###\s*(?:system|instruction)\s*:",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class InputGuardrailResult:
    """Decision produced by the pre-retrieval input guardrail."""

    allowed: bool
    sanitized_query: str
    flags: list[str] = field(default_factory=list)
    matched_rules: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class OutputGuardrailResult:
    """Decision produced by the post-generation grounding & abstention guardrail."""

    answer: str
    citations: list[Citation]
    abstained: bool
    flags: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)


class InputGuardrail:
    """Detects prompt-injection, jailbreak, and secret-extraction attempts."""

    def check(self, query: str) -> InputGuardrailResult:
        cleaned = _ZERO_WIDTH_RE.sub("", query)
        sanitized = " ".join(cleaned.split())
        matched_rules = [
            name for name, pattern in _INJECTION_RULES if pattern.search(sanitized)
        ]
        if matched_rules:
            flags = ["prompt_injection_blocked", *(f"rule:{rule}" for rule in matched_rules)]
            return InputGuardrailResult(
                allowed=False,
                sanitized_query=sanitized,
                flags=flags,
                matched_rules=matched_rules,
            )
        return InputGuardrailResult(
            allowed=True,
            sanitized_query=sanitized,
            flags=[],
            matched_rules=[],
        )


def _to_citation(item: RetrievedChunk) -> Citation:
    snippet = item.text if len(item.text) <= 220 else f"{item.text[:217].rstrip()}..."
    return Citation(
        chunk_id=item.chunk_id,
        doc_id=item.doc_id,
        title=item.title,
        score=item.score,
        rrf_score=item.rrf_score,
        bm25_score=item.bm25_score,
        tfidf_score=item.tfidf_score,
        snippet=snippet,
    )


class OutputGuardrail:
    """Enforces score-threshold abstention and verifies every cited chunk_id."""

    def __init__(self, min_retrieval_score: float = 0.22) -> None:
        if not 0.0 <= min_retrieval_score <= 1.0:
            raise ValueError("min_retrieval_score must be within [0.0, 1.0].")
        self.min_retrieval_score = min_retrieval_score

    def validate(
        self,
        answer: str,
        cited_chunk_ids: Sequence[str],
        model_abstained: bool,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> OutputGuardrailResult:
        top_score = max((item.score for item in retrieved_chunks), default=0.0)
        if not retrieved_chunks or top_score < self.min_retrieval_score:
            return OutputGuardrailResult(
                answer=ABSTENTION_LOW_SCORE_MESSAGE,
                citations=[],
                abstained=True,
                flags=["low_retrieval_score_abstention"],
                invalid_citations=[],
            )

        chunk_lookup = {item.chunk_id: item for item in retrieved_chunks}
        verified_ids: list[str] = []
        invalid_ids: list[str] = []
        seen_valid: set[str] = set()

        for cid in cited_chunk_ids:
            if cid in chunk_lookup:
                if cid not in seen_valid:
                    verified_ids.append(cid)
                    seen_valid.add(cid)
            else:
                invalid_ids.append(cid)

        flags: list[str] = []
        if invalid_ids:
            flags.append("invalid_citation_removed")

        if model_abstained:
            flags.append("model_abstained")
            return OutputGuardrailResult(
                answer=answer.strip() or ABSTENTION_LOW_SCORE_MESSAGE,
                citations=[],
                abstained=True,
                flags=flags,
                invalid_citations=invalid_ids,
            )

        if not verified_ids:
            flags.append("ungrounded_answer_abstained")
            return OutputGuardrailResult(
                answer=ABSTENTION_UNGROUNDED_MESSAGE,
                citations=[],
                abstained=True,
                flags=flags,
                invalid_citations=invalid_ids,
            )

        citations = [_to_citation(chunk_lookup[cid]) for cid in verified_ids]
        return OutputGuardrailResult(
            answer=answer.strip(),
            citations=citations,
            abstained=False,
            flags=flags,
            invalid_citations=invalid_ids,
        )
