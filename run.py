"""Reproduce every result of the benchmark and write it to the results folder."""

import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

from semantic_field_matching.evaluation import compare
from semantic_field_matching.generator import generate_pairs
from semantic_field_matching.matching import load_embedder, make_matchers
from semantic_field_matching.report import markdown_table, processor_name, write_figure

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "assets" / "sentence-transformers--all-MiniLM-L6-v2"
RESULTS_PATH = ROOT / "results"
SETTINGS = {"data": "synthetic", "seed": 2026, "development_pairs": 100, "test_pairs": 200}


def write_json(name: str, content: dict) -> None:
    """Write readable JSON into the results folder."""
    text = json.dumps(content, indent=2, ensure_ascii=False)
    (RESULTS_PATH / name).write_text(text + "\n", encoding="utf-8")


def main() -> None:
    """Generate the data, compare the three methods and write the report."""
    start = time.perf_counter()
    seed = SETTINGS["seed"]
    development = generate_pairs("development", SETTINGS["development_pairs"], seed)
    test = generate_pairs("test", SETTINGS["test_pairs"], seed)
    methods = compare(make_matchers(load_embedder(MODEL_PATH)), development, test, seed)

    RESULTS_PATH.mkdir(exist_ok=True)
    write_json("results.json", {"settings": SETTINGS, "methods": methods})
    write_json("example_pair.json", {"data": "synthetic", **asdict(test[0])})
    write_figure(methods, RESULTS_PATH / "f1_by_renaming.png")
    table = markdown_table(methods)
    (RESULTS_PATH / "table.md").write_text(table, encoding="utf-8")
    seconds = round(time.perf_counter() - start, 1)
    machine = {"processor": processor_name(), "python": platform.python_version()}
    write_json("environment.json", {**machine, "duration_seconds": seconds})
    print(table)


if __name__ == "__main__":
    main()
