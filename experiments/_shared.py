"""Shared plumbing for the five experiments.

Every experiment writes one JSON file into docs/experiments/ and prints a short
summary. Nothing here computes a published figure: `tools/collect_metrics.py`
reads these files and derives the numbers the documents quote, so every figure
has exactly one source and the documents cannot drift from it.

The policy variants are here rather than in each experiment because three of the
five need a configuration that differs from the shipped one in a single field,
and building that with `dataclasses.replace` in five places is how two of them
end up differing in two fields without anybody noticing.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs" / "experiments"
sys.path.insert(0, str(REPO / "src"))

from runprov.config import load_policy  # noqa: E402

POLICY_PATH = REPO / "configs" / "policy.yaml"


def policy():
    return load_policy(POLICY_PATH)


def with_dataset_seed(settings, seed: int):
    return dataclasses.replace(settings, dataset=dataclasses.replace(settings.dataset, seed=seed))


def with_precision(settings, significant_digits: int, claim: str | None = None):
    artefact = dataclasses.replace(
        settings.artefact,
        significant_digits=significant_digits,
        precision_claim=claim or settings.artefact.precision_claim,
    )
    return dataclasses.replace(settings, artefact=artefact)


def with_replications(settings, replications: int):
    return dataclasses.replace(
        settings, audit=dataclasses.replace(settings.audit, replications=replications)
    )


def write(name: str, payload: dict) -> Path:
    DOCS.mkdir(parents=True, exist_ok=True)
    destination = DOCS / f"{name}.json"
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {destination.relative_to(REPO)}")
    return destination


def rate_dict(successes: int, trials: int) -> dict:
    from runprov.rates import Rate

    return Rate(successes=successes, trials=trials).as_dict()


def summary(values) -> dict[str, float] | None:
    """Five order statistics, or None when there is nothing to summarise."""
    import numpy as np

    kept = [value for value in values if value is not None]
    if not kept:
        return None
    array = np.asarray(kept, dtype=float)
    return {
        "n": len(kept),
        "median": float(np.median(array)),
        "mean": float(array.mean()),
        "min": float(array.min()),
        "max": float(array.max()),
        "p95": float(np.percentile(array, 95)),
    }


def banner(title: str) -> None:
    print(title)
    print("-" * len(title))
