"""Generation of synthetic model pairs with known correct matches."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPLITS = ("development", "test")
NAME_COLUMNS = {
    "synonym": "synonym",
    "abbreviation": "abbreviation",
    "german": "german_name",
    "unit": "name",
}
KINDS = tuple(NAME_COLUMNS)
SOURCE_SIZE = 8
TARGET_SIZE = 6


@dataclass(frozen=True)
class Property:
    """One property as a matching method sees it."""

    name: str
    description: str
    data_type: str
    unit: str


@dataclass(frozen=True)
class ModelPair:
    """Two models of one component; gold[i] is the target index of source[i] or None."""

    split: str
    component: str
    source: tuple[Property, ...]
    target: tuple[Property, ...]
    gold: tuple[int | None, ...]
    kinds: tuple[str, ...]


def load_catalogue(split: str) -> dict[str, list[dict[str, str]]]:
    """Return the catalogue rows of one split, grouped by component."""
    components: dict[str, list[dict[str, str]]] = {}
    path = Path(__file__).with_name("catalogue.csv")
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter=";"):
            if row["split"] == split:
                components.setdefault(row["component"], []).append(row)
    return components


def rename(row: dict[str, str], kind: str) -> Property:
    """Express a catalogue row as the second model would, using one kind of renaming."""
    description = row["german_description" if kind == "german" else "paraphrase"]
    unit = row["other_unit" if kind == "unit" else "unit"]
    return Property(row[NAME_COLUMNS[kind]], description, row["data_type"], unit)


def generate_pairs(split: str, count: int, seed: int) -> list[ModelPair]:
    """Generate model pairs of one split; equal arguments give equal pairs."""
    rng = np.random.default_rng([seed, SPLITS.index(split)])
    components = list(load_catalogue(split).items())
    pairs = []
    for index in range(count):
        component, rows = components[index % len(components)]
        chosen = [rows[i] for i in rng.permutation(len(rows))[:SOURCE_SIZE]]
        source = [Property(r["name"], r["description"], r["data_type"], r["unit"]) for r in chosen]
        target: list[Property] = []
        gold: list[int | None] = [None] * SOURCE_SIZE
        kinds = ["dropped"] * SOURCE_SIZE
        for i in rng.permutation(SOURCE_SIZE)[:TARGET_SIZE]:
            allowed = KINDS if chosen[i]["other_unit"] else KINDS[:-1]
            kinds[i] = allowed[rng.integers(len(allowed))]
            gold[i] = len(target)
            target.append(rename(chosen[i], kinds[i]))
        pairs.append(
            ModelPair(split, component, tuple(source), tuple(target), tuple(gold), tuple(kinds))
        )
    return pairs
