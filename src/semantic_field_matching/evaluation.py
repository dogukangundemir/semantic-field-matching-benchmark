"""Threshold selection, quality metrics and bootstrap confidence intervals."""

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np

from semantic_field_matching.generator import KINDS, ModelPair
from semantic_field_matching.matching import Matcher

GROUPS = (*KINDS, "all")
RESAMPLES = 2000


class Candidate(NamedTuple):
    """The best target of one source property, before the threshold is applied."""

    concept: str
    kind: str
    gold: int | None
    best: int
    score: float


def best_candidates(matcher: Matcher, pairs: Sequence[ModelPair]) -> list[Candidate]:
    """Find the highest-scoring target of every source property."""
    candidates = []
    for pair in pairs:
        scores = matcher(pair.source, pair.target)
        for prop, kind, gold, row in zip(pair.source, pair.kinds, pair.gold, scores, strict=True):
            concept = f"{pair.component}/{prop.name}"
            candidates.append(Candidate(concept, kind, gold, int(row.argmax()), float(row.max())))
    return candidates


def count(candidates: Sequence[Candidate], threshold: float) -> np.ndarray:
    """Return one row (correct answer, answer given, match exists) per source property."""
    rows = []
    for c in candidates:
        answered = c.score >= threshold
        rows.append((answered and c.best == c.gold, answered, c.gold is not None))
    return np.array(rows, dtype=float)


def measures(totals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return precision, recall and F1 from summed counts on the last axis."""
    correct, answered, existing = np.moveaxis(totals, -1, 0)
    precision = correct / np.maximum(answered, 1)
    recall = correct / np.maximum(existing, 1)
    return precision, recall, 2 * correct / np.maximum(answered + existing, 1)


def select_threshold(matcher: Matcher, pairs: Sequence[ModelPair]) -> float:
    """Return the threshold with the best F1 on development pairs; ties take the highest."""
    if any(pair.split != "development" for pair in pairs):
        raise ValueError("the threshold may only be selected on development pairs")
    candidates = best_candidates(matcher, pairs)
    options = sorted({c.score for c in candidates if np.isfinite(c.score)}, reverse=True)
    return max(options, key=lambda t: measures(count(candidates, t).sum(axis=0))[2])


def bootstrap_f1(counts: np.ndarray, concepts: Sequence[str], seed: int) -> np.ndarray:
    """Return F1 for resamples of whole concepts, since rows of one concept are not independent."""
    names, index = np.unique(concepts, return_inverse=True)
    totals = np.zeros((len(names), 3))
    np.add.at(totals, index, counts)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=RESAMPLES)
    return measures(weights @ totals)[2]


def compare(
    matchers: dict[str, Matcher],
    development: Sequence[ModelPair],
    test: Sequence[ModelPair],
    seed: int,
) -> dict[str, Any]:
    """Select each threshold on development pairs and measure every method on test pairs."""
    methods = {}
    for name, matcher in matchers.items():
        threshold = select_threshold(matcher, development)
        candidates = best_candidates(matcher, test)
        counts = count(candidates, threshold)
        kinds = np.array([c.kind for c in candidates])
        groups = {}
        for group in GROUPS:
            selected = counts * ((kinds == group) | (group == "all"))[:, None]
            precision, recall, f1 = (round(float(v), 4) for v in measures(selected.sum(axis=0)))
            samples = bootstrap_f1(selected, [c.concept for c in candidates], seed)
            groups[group] = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "f1_interval": np.percentile(samples, [2.5, 97.5]).round(4).tolist(),
            }
        ranking = count(candidates, -np.inf).sum(axis=0)
        methods[name] = {
            "threshold": round(threshold, 4),
            "groups": groups,
            "recall_without_threshold": round(float(measures(ranking)[1]), 4),
            "dropped_correctly_rejected": round(float(1 - counts[kinds == "dropped", 1].mean()), 4),
        }
    return methods
