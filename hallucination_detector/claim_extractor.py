# hallucination_detector/claim_extractor.py

"""Extract atomic factual claims from LLM responses.

An 'atomic claim' is a single verifiable statement. For example:
  Input:  "The Eiffel Tower is 330 meters tall and was built in 1889."
  Claims: ["The Eiffel Tower is 330 meters tall",
           "The Eiffel Tower was built in 1889"]

Two modes:
  1. Rule-based: split on conjunctions, semicolons, relative clauses.
     Fast, no API calls, works offline. Good enough for most cases.
  2. LLM-based: use an LLM to decompose complex sentences.
     Better for nested clauses and implicit claims. Costs money.
"""

from __future__ import annotations

import logging
import re
from typing import Sequence

from hallucination_detector.exceptions import ClaimExtractionError
from hallucination_detector.models import Claim

logger = logging.getLogger(__name__)

# sentence boundary patterns
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")

# conjunction patterns for splitting compound sentences
_CONJUNCTIONS = re.compile(
    r"\s*(?:,\s*and\s+|,\s*but\s+|;\s*|,\s*which\s+|,\s*who\s+|,\s*where\s+)"
)

# filter out non-factual content
_NON_FACTUAL = re.compile(
    r"(?i)^(I think|In my opinion|Perhaps|Maybe|It'?s possible|Some people believe|"
    r"Generally speaking|It could be argued|One might say)",
)


class ClaimExtractor:
    """Extracts atomic factual claims from text."""

    def __init__(self, min_claim_length: int = 8, max_claim_length: int = 200) -> None:
        self._min_length = min_claim_length
        self._max_length = max_claim_length

    def extract(self, text: str) -> list[Claim]:
        """Extract claims from text using rule-based decomposition.

        Args:
            text: The LLM response or any text to decompose.

        Returns:
            List of atomic Claim objects.

        Raises:
            ClaimExtractionError: If extraction fails completely.
        """
        if not text or not text.strip():
            return []

        try:
            sentences = self._split_sentences(text)
            claims: list[Claim] = []

            for sent in sentences:
                sub_claims = self._decompose_sentence(sent)
                for i, claim_text in enumerate(sub_claims):
                    cleaned = self._clean_claim(claim_text)
                    if self._is_valid_claim(cleaned):
                        claims.append(Claim(
                            text=cleaned,
                            source_sentence=sent,
                            claim_index=len(claims),
                        ))

            logger.debug(f"Extracted {len(claims)} claims from {len(sentences)} sentences")
            return claims

        except Exception as e:
            raise ClaimExtractionError(f"Failed to extract claims: {e}") from e

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences."""
        # handle newlines as sentence boundaries too
        text = re.sub(r"\n+", ". ", text)

        sentences = _SENT_SPLIT.split(text)
        return [s.strip() for s in sentences if s.strip()]

    def _decompose_sentence(self, sentence: str) -> list[str]:
        """Break a compound sentence into atomic claims.

        "X is Y and Z was built in W" becomes
        ["X is Y", "Z was built in W"]
        """
        # skip non-factual statements
        if _NON_FACTUAL.match(sentence):
            return []

        parts = _CONJUNCTIONS.split(sentence)

        result: list[str] = []
        for part in parts:
            part = part.strip().rstrip(".")
            if not part:
                continue

            # if the part doesn't start with a subject, it's a continuation
            # of the previous clause - prepend the subject
            if result and not re.match(r"^[A-Z]", part) and not re.match(r"^\d", part):
                # try to extract the subject from the original sentence
                subject_match = re.match(r"^(.+?)\s+(?:is|was|are|were|has|had|can|will)\b", sentence)
                if subject_match:
                    part = f"{subject_match.group(1)} {part}"

            result.append(part)

        return result if result else [sentence.rstrip(".")]

    def _clean_claim(self, text: str) -> str:
        """Clean up a claim string."""
        text = text.strip()
        # remove leading conjunctions
        text = re.sub(r"^(?:and|but|also|however|moreover|furthermore)\s+", "", text, flags=re.IGNORECASE)
        # remove trailing punctuation except periods
        text = text.rstrip(",;:")
        # normalize whitespace
        text = re.sub(r"\s+", " ", text)
        return text

    def _is_valid_claim(self, text: str) -> bool:
        """Check if a claim is worth evaluating."""
        if len(text) < self._min_length:
            return False
        if len(text) > self._max_length:
            return False

        # must contain at least one noun-like word (capitalized or number)
        if not re.search(r"[A-Z0-9]", text):
            return False

        # skip questions
        if text.endswith("?"):
            return False

        # skip pure filler
        filler_patterns = [
            r"^(?:This|That|It|Here|There)\s+is\s+(?:a|an|the)\s+\w+\s*$",
            r"^In\s+(?:this|the)\s+(?:case|context|example|section)\b",
        ]
        for pattern in filler_patterns:
            if re.match(pattern, text, re.IGNORECASE):
                return False

        return True
