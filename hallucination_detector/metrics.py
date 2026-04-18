# hallucination_detector/metrics.py

"""Low-level similarity and entailment metrics.

These are the building blocks that the grounding checker uses to
score claims against source text. Kept separate so they're testable
independently.
"""

from __future__ import annotations

import logging
import re
from typing import Sequence

logger = logging.getLogger(__name__)

# lazy-loaded models to avoid import-time GPU allocation
_sentence_model = None
_ner_pipeline = None


def _get_sentence_model():
    """Load sentence transformer lazily. First call is slow (~2s),
    subsequent calls return the cached model."""
    global _sentence_model
    if _sentence_model is None:
        try:
            from sentence_transformers import SentenceTransformer
            _sentence_model = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("Loaded sentence transformer: all-MiniLM-L6-v2")
        except ImportError:
            logger.warning(
                "sentence-transformers not installed. "
                "Falling back to token overlap for similarity."
            )
    return _sentence_model


def _get_ner_pipeline():
    """Load NER pipeline lazily."""
    global _ner_pipeline
    if _ner_pipeline is None:
        try:
            import spacy
            _ner_pipeline = spacy.load("en_core_web_sm")
            logger.info("Loaded spaCy NER model")
        except (ImportError, OSError):
            logger.warning("spaCy en_core_web_sm not available. Entity overlap will use regex fallback.")
    return _ner_pipeline


def semantic_similarity(text_a: str, text_b: str) -> float:
    """Compute cosine similarity between two texts using sentence embeddings.

    Falls back to token overlap (Jaccard) if sentence-transformers isn't installed.

    Returns:
        Float between 0 and 1.
    """
    model = _get_sentence_model()

    if model is not None:
        embeddings = model.encode([text_a, text_b], convert_to_numpy=True)
        # cosine similarity
        import numpy as np
        dot = np.dot(embeddings[0], embeddings[1])
        norm = np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
        if norm == 0:
            return 0.0
        sim = float(dot / norm)
        # clamp to [0, 1] since cosine can technically go negative
        return max(0.0, min(1.0, sim))

    # fallback: Jaccard similarity on token sets
    return _jaccard_similarity(text_a, text_b)


def batch_semantic_similarity(queries: list[str], candidates: list[str]) -> list[list[float]]:
    """Compute pairwise similarity matrix between queries and candidates.

    Returns a len(queries) x len(candidates) matrix of similarities.
    Much faster than calling semantic_similarity in a loop because
    we encode everything in one batch.
    """
    model = _get_sentence_model()

    if model is not None:
        import numpy as np
        q_emb = model.encode(queries, convert_to_numpy=True, show_progress_bar=False)
        c_emb = model.encode(candidates, convert_to_numpy=True, show_progress_bar=False)

        # normalize
        q_norm = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-9)
        c_norm = c_emb / (np.linalg.norm(c_emb, axis=1, keepdims=True) + 1e-9)

        sim_matrix = q_norm @ c_norm.T
        return [[max(0.0, float(sim_matrix[i][j])) for j in range(len(candidates))]
                for i in range(len(queries))]

    # fallback
    return [[_jaccard_similarity(q, c) for c in candidates] for q in queries]


def entity_overlap(text_a: str, text_b: str) -> float:
    """Compute the fraction of named entities in text_a that appear in text_b.

    Useful for catching when an LLM changes names, dates, or numbers.

    Returns:
        Float between 0 and 1. Returns 1.0 if text_a has no entities.
    """
    entities_a = _extract_entities(text_a)
    if not entities_a:
        return 1.0  # nothing to check against

    entities_b = _extract_entities(text_b)
    text_b_lower = text_b.lower()

    matched = 0
    for ent in entities_a:
        # check both exact match and substring containment
        if ent in entities_b or ent.lower() in text_b_lower:
            matched += 1

    return matched / len(entities_a)


def _extract_entities(text: str) -> list[str]:
    """Extract named entities from text. Uses spaCy if available,
    falls back to regex patterns for numbers, dates, and capitalized phrases."""
    nlp = _get_ner_pipeline()

    if nlp is not None:
        doc = nlp(text)
        return [ent.text for ent in doc.ents]

    # regex fallback: grab numbers, dates, capitalized multi-word phrases
    entities: list[str] = []

    # numbers with optional units
    entities.extend(re.findall(r"\b\d[\d,]*\.?\d*\s*(?:meters?|feet|km|miles|kg|pounds|%|percent)?\b", text))

    # years
    entities.extend(re.findall(r"\b(?:1[5-9]\d{2}|20\d{2})\b", text))

    # capitalized phrases (likely proper nouns) - 2+ words
    entities.extend(re.findall(r"\b(?:[A-Z][a-z]+\s){1,3}[A-Z][a-z]+\b", text))

    return entities


def _jaccard_similarity(text_a: str, text_b: str) -> float:
    """Token-level Jaccard similarity. Simple but works as a fallback."""
    tokens_a = set(text_a.lower().split())
    tokens_b = set(text_b.lower().split())

    if not tokens_a or not tokens_b:
        return 0.0

    intersection = tokens_a & tokens_b
    union = tokens_a | tokens_b

    return len(intersection) / len(union)


def numerical_accuracy(claim_text: str, source_text: str) -> float:
    """Check if numbers in the claim match numbers in the source.

    This catches a very common hallucination pattern: the LLM gets
    the general fact right but changes a specific number.

    Returns:
        1.0 if all numbers match or no numbers in claim, 0.0 if any mismatch.
    """
    claim_numbers = set(re.findall(r"\b\d[\d,]*\.?\d*\b", claim_text))
    if not claim_numbers:
        return 1.0

    source_numbers = set(re.findall(r"\b\d[\d,]*\.?\d*\b", source_text))

    if not source_numbers:
        # claim has numbers but source doesn't - suspicious
        return 0.0

    matched = sum(1 for n in claim_numbers if n in source_numbers)
    return matched / len(claim_numbers)
