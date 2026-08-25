"""Assemble one run's inputs from the policy, in one place.

Separate from the policy loader because a `RunInputs` bundle carries things the
policy file cannot: the actual source text of the modules the run imports, the
environment the process happens to be in, and the dataset's bytes rather than its
description. Those are the parts of a run that no configuration file records,
which is the point of the repository, so the assembly is worth its own file.
"""

from __future__ import annotations

import os
from pathlib import Path

from .config import Policy
from .dataset import DatasetSpec, build_dataset
from .provenance import RunInputs, read_sources
from .training import RunConfig, Runtime

PACKAGE = Path(__file__).resolve().parent
REPO = PACKAGE.parents[1]

# The modules whose meaning a closure record hashes: the ones the training path
# actually imports. Listed rather than discovered by walking imports, because a
# discovered list would quietly grow when somebody added an import and the record
# would change for a reason nobody reviewed.
RUN_MODULES = ("dataset.py", "training.py")

# Files a commit hash covers and the run never imports. Two, so the difference
# between hashing a repository and hashing a computation has something to bite on.
UNRELATED_FILES = ("README.md", "docs/defense-guide.md")


def unrelated_sources() -> dict[str, str]:
    """The text of files the run never reads, as a commit hash would see them.

    Missing files are represented by an empty string rather than skipped, so this
    works in a checkout where the documents have not been written yet and the
    record still has a stable shape.
    """
    found = {}
    for name in UNRELATED_FILES:
        path = REPO / name
        found[name] = path.read_text(encoding="utf-8") if path.is_file() else ""
    return found


def build_inputs(policy: Policy, environ: dict[str, str] | None = None) -> RunInputs:
    dataset = build_dataset(
        DatasetSpec(
            rows=policy.dataset.rows,
            label_noise=policy.dataset.label_noise,
            path=policy.dataset.path,
        ),
        seed=policy.dataset.seed,
    )
    config = RunConfig(
        features=frozenset(policy.run.features),
        learning_rate=policy.run.learning_rate,
        epochs=policy.run.epochs,
        l2=policy.run.l2,
        batch_size=policy.run.batch_size,
        init_scale=policy.run.init_scale,
        shuffle_seed=policy.run.shuffle_seed,
        declared=frozenset(policy.run.declared),
    )
    base_environ = dict(environ) if environ is not None else {}
    if environ is None:
        # Only the variables this run actually reads, rather than the whole
        # environment. A record carrying every variable on the machine would move
        # for a changed hostname, which is a spurious divergence introduced by the
        # provenance tool itself.
        for name in ("PYTHONHASHSEED", "RUNPROV_BATCH_SIZE"):
            if name in os.environ:
                base_environ[name] = os.environ[name]
    return RunInputs(
        dataset=dataset,
        config=config,
        runtime=Runtime(),
        environ=base_environ,
        sources=read_sources([PACKAGE / name for name in RUN_MODULES]),
        unrelated=unrelated_sources(),
    )
