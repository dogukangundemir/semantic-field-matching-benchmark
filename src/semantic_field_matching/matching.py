"""The three matching methods behind one interface."""

import os
import unicodedata
from collections.abc import Callable, Sequence
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from semantic_field_matching.generator import Property

Embedder = Callable[[Sequence[str]], np.ndarray]
# A matcher returns a matrix (source, target); minus infinity marks an excluded candidate.
Matcher = Callable[[Sequence[Property], Sequence[Property]], np.ndarray]

# Exponents of mass, length, time, electric current and temperature.
DIMENSIONS: dict[str, tuple[int, ...]] = {
    **dict.fromkeys(("1", "%", "deg", "arcmin"), (0, 0, 0, 0, 0)),
    **dict.fromkeys(("kg", "g"), (1, 0, 0, 0, 0)),
    **dict.fromkeys(("µm", "mm", "cm", "m"), (0, 1, 0, 0, 0)),
    **dict.fromkeys(("l", "cm3"), (0, 3, 0, 0, 0)),
    **dict.fromkeys(("h", "d"), (0, 0, 1, 0, 0)),
    **dict.fromkeys(("1/min", "1/s"), (0, 0, -1, 0, 0)),
    **dict.fromkeys(("m/min", "m/s", "mm/s"), (0, 1, -1, 0, 0)),
    **dict.fromkeys(("m/s2", "mm/s2"), (0, 1, -2, 0, 0)),
    **dict.fromkeys(("l/min", "m3/h"), (0, 3, -1, 0, 0)),
    **dict.fromkeys(("N", "kN"), (1, 1, -2, 0, 0)),
    **dict.fromkeys(("N m", "kN m"), (1, 2, -2, 0, 0)),
    **dict.fromkeys(("W", "kW"), (1, 2, -3, 0, 0)),
    **dict.fromkeys(("bar", "kPa", "MPa"), (1, -1, -2, 0, 0)),
    **dict.fromkeys(("A", "mA"), (0, 0, 0, 1, 0)),
    **dict.fromkeys(("°C", "K"), (0, 0, 0, 0, 1)),
}


def normalise(name: str) -> str:
    """Fold case and accents and replace every other symbol by one space."""
    folded = unicodedata.normalize("NFKD", name.casefold())
    letters = "".join(c for c in folded if not unicodedata.combining(c))
    return " ".join("".join(c if c.isalnum() else " " for c in letters).split())


def as_text(prop: Property) -> str:
    """Join name, description and unit into the text that is embedded."""
    return f"{prop.name}. {prop.description}." + (f" Unit: {prop.unit}." if prop.unit else "")


def compatible(first: Property, second: Property) -> bool:
    """Check data type and physical dimension; an unknown unit excludes nothing."""
    if first.data_type != second.data_type or bool(first.unit) != bool(second.unit):
        return False
    dimensions = DIMENSIONS.get(first.unit), DIMENSIONS.get(second.unit)
    return None in dimensions or dimensions[0] == dimensions[1]


def name_scores(source: Sequence[Property], target: Sequence[Property]) -> np.ndarray:
    """Method 1: share of matching characters in the normalised names."""
    pairs = [[(normalise(s.name), normalise(t.name)) for t in target] for s in source]
    return np.array([[SequenceMatcher(None, *pair).ratio() for pair in row] for row in pairs])


def make_matchers(embedder: Embedder) -> dict[str, Matcher]:
    """Return the three methods by name."""

    def embedding_scores(source: Sequence[Property], target: Sequence[Property]) -> np.ndarray:
        vectors = embedder([as_text(p) for p in (*source, *target)])
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors[: len(source)] @ vectors[len(source) :].T

    def filtered_scores(source: Sequence[Property], target: Sequence[Property]) -> np.ndarray:
        allowed = [[compatible(s, t) for t in target] for s in source]
        return np.where(allowed, embedding_scores(source, target), -np.inf)

    return {
        "Name only": name_scores,
        "Embedding": embedding_scores,
        "Filter and embedding": filtered_scores,
    }


def load_embedder(model_path: Path) -> Embedder:
    """Load a sentence embedding model from a local folder for use on the CPU."""
    if not (model_path / "model.safetensors").is_file():
        raise FileNotFoundError(f"no model in {model_path}; see the README for the download")
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(model_path), device="cpu")
    return lambda texts: model.encode(list(texts), show_progress_bar=False)
