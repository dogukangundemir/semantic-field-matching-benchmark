"""Tests against independent references; a small fake embedder replaces the model."""

import zlib
from dataclasses import replace

import numpy as np
import pytest
from sklearn.metrics import precision_recall_fscore_support
from sklearn.metrics.pairwise import cosine_similarity

from semantic_field_matching import evaluation, matching
from semantic_field_matching.generator import NAME_COLUMNS, SPLITS, generate_pairs, load_catalogue
from semantic_field_matching.matching import DIMENSIONS, as_text, compatible
from semantic_field_matching.report import markdown_table

DEVELOPMENT = generate_pairs("development", 12, seed=1)
TEST = generate_pairs("test", 20, seed=1)


def fake_embedder(texts) -> np.ndarray:
    """Count hashed words, so that texts with common words are similar."""
    vectors = np.zeros((len(texts), 64))
    for row, text in enumerate(texts):
        for word in matching.normalise(text).split():
            vectors[row, zlib.crc32(word.encode()) % 64] += 1
    return vectors


MATCHERS = matching.make_matchers(fake_embedder)


def test_same_seed_gives_same_pairs_and_scores() -> None:
    assert generate_pairs("test", 20, seed=1) == TEST != generate_pairs("test", 20, seed=2)
    first, second = (evaluation.compare(MATCHERS, DEVELOPMENT, TEST, seed=1) for _ in range(2))
    assert first == second
    assert len(markdown_table(first).splitlines()) == 2 + len(MATCHERS)


def test_gold_pairs_agree_with_the_catalogue() -> None:
    for pair in DEVELOPMENT + TEST:
        rows = {row["name"]: row for row in load_catalogue(pair.split)[pair.component]}
        for prop, gold, kind in zip(pair.source, pair.gold, pair.kinds, strict=True):
            names = {k: rows[prop.name][column] for k, column in NAME_COLUMNS.items()}
            if gold is None:
                assert set(names.values()).isdisjoint(p.name for p in pair.target)
            else:
                assert pair.target[gold].name == names[kind]
                assert (pair.target[gold].unit != prop.unit) == (kind == "unit")


def test_units_follow_physical_laws() -> None:
    def product(*units: str) -> tuple[int, ...]:
        return tuple(np.sum([DIMENSIONS[unit] for unit in units], axis=0).tolist())

    assert DIMENSIONS["N"] == product("kg", "m/s2")
    assert DIMENSIONS["W"] == product("N m", "1/s") == product("bar", "l/min")
    for split in SPLITS:
        for row in (row for rows in load_catalogue(split).values() for row in rows):
            assert not row["unit"] or DIMENSIONS[row["unit"]] == DIMENSIONS[row["other_unit"]]


def test_name_similarity_on_known_values() -> None:
    names = [replace(TEST[0].source[0], name=name) for name in ("Größe", "abcd", "GROSSE", "bcde")]
    scores = matching.name_scores(names[:2], names[2:])
    assert scores.diagonal() == pytest.approx([1.0, 2 * 3 / 8])


def test_embedding_scores_and_filter() -> None:
    for pair in TEST:
        texts = ([as_text(p) for p in model] for model in (pair.source, pair.target))
        reference = cosine_similarity(*(fake_embedder(t) for t in texts))
        np.testing.assert_allclose(MATCHERS["Embedding"](pair.source, pair.target), reference)
        filtered = MATCHERS["Filter and embedding"](pair.source, pair.target)
        for (i, j), value in np.ndenumerate(filtered):
            allowed = compatible(pair.source[i], pair.target[j])
            assert value == (pytest.approx(reference[i, j]) if allowed else -np.inf)
            assert allowed or pair.gold[i] != j


def test_filter_rules() -> None:
    speed = replace(TEST[0].source[0], data_type="number", unit="1/min")
    expected = {"1/s": True, "unknown unit": True, "kW": False, "": False}
    assert {unit: compatible(speed, replace(speed, unit=unit)) for unit in expected} == expected
    assert not compatible(speed, replace(speed, data_type="string"))


@pytest.mark.parametrize("matcher", MATCHERS.values(), ids=MATCHERS)
def test_metrics_and_threshold_agree_with_scikit_learn(matcher) -> None:
    candidates = evaluation.best_candidates(matcher, DEVELOPMENT)
    gold = [-1 if c.gold is None else c.gold for c in candidates]

    def reference(threshold: float) -> tuple[float, ...]:
        answers = [c.best if c.score >= threshold else -1 for c in candidates]
        return precision_recall_fscore_support(
            gold, answers, labels=range(6), average="micro", zero_division=0
        )[:3]

    selected = evaluation.select_threshold(matcher, DEVELOPMENT)
    measured = evaluation.measures(evaluation.count(candidates, selected).sum(axis=0))
    assert measured == pytest.approx(reference(selected))
    assert measured[2] >= max(reference(t)[2] for t in np.linspace(0, 1, 201)) - 1e-12


def test_threshold_never_uses_test_pairs() -> None:
    assert set(load_catalogue("development")).isdisjoint(load_catalogue("test"))
    with pytest.raises(ValueError, match="development"):
        evaluation.select_threshold(matching.name_scores, [*DEVELOPMENT, TEST[0]])
    altered = [replace(pair, gold=pair.gold[::-1], kinds=pair.kinds[::-1]) for pair in TEST]
    original = evaluation.compare(MATCHERS, DEVELOPMENT, TEST, seed=1)
    changed = evaluation.compare(MATCHERS, DEVELOPMENT, altered, seed=1)
    for name in MATCHERS:
        assert original[name]["threshold"] == changed[name]["threshold"]
        assert original[name]["groups"] != changed[name]["groups"]


def test_bootstrap_agrees_with_explicit_resampling() -> None:
    candidates = evaluation.best_candidates(matching.name_scores, TEST)
    counts = evaluation.count(candidates, 0.5)
    concepts = np.array([c.concept for c in candidates])
    names = np.unique(concepts)
    rng = np.random.default_rng(5)
    reference = []
    for _ in range(2000):
        drawn = rng.choice(names, size=len(names))
        correct, answered, existing = sum(counts[concepts == name].sum(axis=0) for name in drawn)
        reference.append(2 * correct / (answered + existing))
    samples = evaluation.bootstrap_f1(counts, concepts, seed=1)
    assert samples.mean() == pytest.approx(np.mean(reference), abs=0.01)
    assert samples.std() == pytest.approx(np.std(reference), rel=0.15)
