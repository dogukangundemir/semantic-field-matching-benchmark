"""Output of the results as one Markdown table and one figure."""

import platform
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure

from semantic_field_matching.evaluation import GROUPS

LABELS = dict(
    zip(GROUPS, ("Synonym", "Abbreviation", "German term", "Other unit", "All"), strict=True)
)


def processor_name() -> str:
    """Return the processor name reported by the system."""
    path = Path("/proc/cpuinfo")
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    names = [line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")]
    return names[0] if names else platform.processor() or "unknown"


def markdown_table(methods: dict[str, Any]) -> str:
    """Return F1 with its interval: methods as rows, kinds of renaming as columns."""
    lines = ["| Method | " + " | ".join(LABELS.values()) + " |", "|---" * (len(GROUPS) + 1) + "|"]
    for name, method in methods.items():
        cells = [
            "{:.2f} [{:.2f}, {:.2f}]".format(values["f1"], *values["f1_interval"])
            for values in method["groups"].values()
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_figure(methods: dict[str, Any], path: Path) -> None:
    """Draw F1 for every method and kind of renaming with its interval."""
    figure = Figure(figsize=(8, 4))
    axes = figure.subplots()
    positions = np.arange(len(GROUPS))
    for i, (name, method) in enumerate(methods.items()):
        f1 = np.array([method["groups"][g]["f1"] for g in GROUPS])
        low, high = np.array([method["groups"][g]["f1_interval"] for g in GROUPS]).T
        errors = np.maximum([f1 - low, high - f1], 0)
        axes.bar(positions + 0.26 * (i - 1), f1, 0.26, yerr=errors, capsize=3, label=name)
    axes.set_xticks(positions, list(LABELS.values()))
    axes.set_ylim(0, 1.05)
    axes.set_ylabel("F1 on test pairs")
    axes.set_xlabel("Kind of renaming (lines show 95 percent intervals)")
    figure.legend(loc="upper center", ncols=len(methods), frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(path, dpi=150)
