"""The perturbations, which is how the dependency set gets measured rather than declared.

A run record lists the inputs somebody believed the run had. The set of inputs it
actually has is a different set, and the only way to find out which is which is
to change one thing at a time and look at the model that comes out.

That is what this file is. Each perturbation names a class of change, applies it
to a `RunInputs` bundle, and leaves everything else alone. The audit then trains
under both bundles, compares the artefacts, compares the records, and puts the
pair in one of four cells:

- the model moved and the record moved: caught
- the model moved and the record did not: a silent divergence, which is the
  dangerous cell and the reason the tool exists
- the model held and the record moved: a spurious divergence, which is the
  annoying cell and the reason people switch provenance checks off
- neither moved: nothing to say

Two of these classes cannot be applied from inside a running interpreter and are
honest about it. `hash_seed` needs a fresh interpreter, because PYTHONHASHSEED is
read once at startup, so the audit launches one. Everything else is a field
replacement.

`unseeded` is in this file and is deliberately not one of the classes. It changes
nothing about the inputs and the model moves anyway, so asking whether a record
noticed the change is asking about a change that did not happen. That question
belongs to the replay instrument, and putting it here, which the first version of
this file did, made the audit report that a better record catches an unseeded
initialisation.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .errors import UsageError
from .provenance import RunInputs
from .training import with_declared

REPO = Path(__file__).resolve().parents[2]

# What each class is meant to stand for, in one line, because a reader of the
# results table needs to know whether a row is a real world thing or a stand in.
KINDS = {
    "data_cell": "one cell of the training data changed under the same path",
    "data_row_order": "the same rows delivered in a different order",
    "config_declared": "the caller passed a different learning rate",
    "config_default": "a default in the code changed, and the caller passed nothing",
    "env_batch_size": "the training image set an environment variable",
    "hash_seed": "a different PYTHONHASHSEED, so a feature set iterates differently",
    "reduction_chunk": "a different reduction order, standing in for a thread count",
    "kernel_version": "a different kernel, standing in for a library minor bump",
    "code_comment": "a comment added to a module the run imports",
    "unrelated_file": "a file the run never imports was edited",
    "unused_param": "a parameter that is logged and read by nothing was changed",
}

# The classes that are stand ins rather than the thing itself. Named here so the
# results table can mark them, because a reader is entitled to know which rows
# are a mechanism reproduced and which are the mechanism itself.
STAND_INS = ("reduction_chunk", "kernel_version")


@dataclass(frozen=True)
class Perturbation:
    """One class of change, and the function that applies it."""

    kind: str
    apply: Callable[[RunInputs], RunInputs]
    needs_subprocess: bool = False

    @property
    def description(self) -> str:
        return KINDS[self.kind]

    @property
    def is_stand_in(self) -> bool:
        return self.kind in STAND_INS


def _data_cell(inputs: RunInputs) -> RunInputs:
    dataset = inputs.dataset
    # The middle of the table rather than the first row, so a reader cannot
    # suspect the change was placed where the shuffle would see it first.
    row = dataset.rows // 2
    changed = dataset.with_cell(row, 0, float(dataset.features[row, 0]) + 0.75)
    return dataclasses.replace(inputs, dataset=changed)


def _data_row_order(inputs: RunInputs) -> RunInputs:
    dataset = inputs.dataset
    order = np.random.default_rng(99).permutation(dataset.rows)
    return dataclasses.replace(inputs, dataset=dataset.with_row_order(order))


def _config_declared(inputs: RunInputs) -> RunInputs:
    config = with_declared(inputs.config, learning_rate=inputs.config.learning_rate * 1.25)
    return dataclasses.replace(inputs, config=config)


def _config_default(inputs: RunInputs) -> RunInputs:
    """A default changed, and the caller still passed nothing.

    The value moves and `declared_params` does not, because the caller never
    declared it. That is not a trick: it is what happens when somebody edits a
    default in the training module and every caller that relied on it silently
    changes behaviour.
    """
    config = dataclasses.replace(
        inputs.config,
        epochs=inputs.config.epochs + 4,
        declared=inputs.config.declared - {"epochs"},
    )
    return dataclasses.replace(inputs, config=config)


def _env_batch_size(inputs: RunInputs) -> RunInputs:
    """Half the configured batch size, set through the environment.

    Derived from the config rather than hardcoded, which the first version was.
    A fixed 32 happened to equal the batch size of the smaller configuration the
    suite uses, so on that configuration the perturbation changed nothing and the
    class was reported harmless. A perturbation that cannot move the model makes
    its own result meaningless, and the only defence is not to write a constant
    where the value has to differ from another one.
    """
    halved = max(1, inputs.config.batch_size // 2)
    environ = {**inputs.environ, "RUNPROV_BATCH_SIZE": str(halved)}
    return dataclasses.replace(inputs, environ=environ)


def _hash_seed(inputs: RunInputs) -> RunInputs:
    environ = {**inputs.environ, "PYTHONHASHSEED": "1"}
    return dataclasses.replace(inputs, environ=environ)


def _reduction_chunk(inputs: RunInputs) -> RunInputs:
    runtime = dataclasses.replace(inputs.runtime, chunk=16)
    return dataclasses.replace(inputs, runtime=runtime)


def _kernel_version(inputs: RunInputs) -> RunInputs:
    runtime = dataclasses.replace(inputs.runtime, kernel="naive")
    return dataclasses.replace(inputs, runtime=runtime)


def _code_comment(inputs: RunInputs) -> RunInputs:
    """A comment added to a module the run imports.

    Applied to the source text the record hashes rather than to the file on disk,
    because an audit that edited the repository it was auditing would be a
    different and much worse tool.
    """
    name = sorted(inputs.sources)[0]
    sources = dict(inputs.sources)
    sources[name] = "# a comment, added by nobody, meaning nothing\n" + sources[name]
    return dataclasses.replace(inputs, sources=sources)


def _unrelated_file(inputs: RunInputs) -> RunInputs:
    unrelated = dict(inputs.unrelated)
    name = sorted(unrelated)[0] if unrelated else "README.md"
    unrelated[name] = unrelated.get(name, "") + "\na line added to a document\n"
    return dataclasses.replace(inputs, unrelated=unrelated)


def _unused_param(inputs: RunInputs) -> RunInputs:
    config = with_declared(inputs.config, label_noise=inputs.config.label_noise + 0.02)
    return dataclasses.replace(inputs, config=config)


def unseeded(inputs: RunInputs) -> RunInputs:
    """The same run with its initial weights drawn from an unseeded source.

    Not in `PERTURBATIONS`, and the first version of this file had it there,
    which was wrong in a way worth recording. As a perturbation it asks "does the
    record notice this change", and the honest answer is that there is no change
    to notice: nothing about the inputs moved. The question it actually poses is
    "can two runs with identical records produce different models", and that is
    the replay instrument's question rather than the perturbation instrument's.

    So it lives here as a constructor. `runprov audit --nondeterministic` builds
    a run this way and the replay finds it, which is the demonstration that the
    third verdict is about something no schema can fix.
    """
    runtime = dataclasses.replace(inputs.runtime, deterministic=False)
    return dataclasses.replace(inputs, runtime=runtime)


PERTURBATIONS = (
    Perturbation("data_cell", _data_cell),
    Perturbation("data_row_order", _data_row_order),
    Perturbation("config_declared", _config_declared),
    Perturbation("config_default", _config_default),
    Perturbation("env_batch_size", _env_batch_size),
    Perturbation("hash_seed", _hash_seed, needs_subprocess=True),
    Perturbation("reduction_chunk", _reduction_chunk),
    Perturbation("kernel_version", _kernel_version),
    Perturbation("code_comment", _code_comment),
    Perturbation("unrelated_file", _unrelated_file),
    Perturbation("unused_param", _unused_param),
)

BY_KIND = {item.kind: item for item in PERTURBATIONS}


def perturbation(kind: str) -> Perturbation:
    if kind not in BY_KIND:
        raise UsageError(f"unknown perturbation {kind!r}, expected one of {sorted(BY_KIND)}")
    return BY_KIND[kind]


# The script the hash seed perturbation runs, in a fresh interpreter with
# PYTHONHASHSEED set. It rebuilds the dataset from its spec rather than receiving
# it, so nothing crosses the process boundary except integers and strings, and
# the run inside is the same run as the one outside.
#
# The source directory is substituted with a plain string replace rather than
# str.format. The script contains braces of its own, and every one of them would
# have to be doubled to survive a format call, which is a footgun that fires the
# first time somebody edits the template and forgets.
SRC_PLACEHOLDER = "__RUNPROV_SRC__"
CHILD = """
import json, sys
sys.path.insert(0, "__RUNPROV_SRC__")
from runprov.dataset import DatasetSpec, build_dataset
from runprov.training import RunConfig, Runtime, train

spec = json.loads(sys.argv[1])
config = json.loads(sys.argv[2])
runtime = json.loads(sys.argv[3])
dataset = build_dataset(
    DatasetSpec(rows=spec["rows"], label_noise=spec["label_noise"], path=spec["path"]),
    seed=spec["seed"],
)
artefact = train(
    dataset,
    RunConfig(
        features=frozenset(config["features"]),
        learning_rate=config["learning_rate"],
        epochs=config["epochs"],
        l2=config["l2"],
        batch_size=config["batch_size"],
        init_scale=config["init_scale"],
        shuffle_seed=config["shuffle_seed"],
        label_noise=config["label_noise"],
        declared=frozenset(config["declared"]),
    ),
    Runtime(chunk=runtime["chunk"], kernel=runtime["kernel"]),
    environ={},
)
print(json.dumps({
    "digest": artefact.digest,
    "rounded": artefact.rounded_digest(spec["significant_digits"]),
    "order": list(artefact.order),
}))
"""


def train_in_subprocess(
    inputs: RunInputs, spec: dict[str, object], hash_seed: str, significant_digits: int
) -> dict[str, object]:
    """Run the same training in a fresh interpreter with a chosen PYTHONHASHSEED.

    A subprocess rather than a simulation. The iteration order of a set of
    strings is fixed when the interpreter starts, so there is no honest way to
    exercise it from inside one, and pretending otherwise by sorting on a
    surrogate hash would make the most instructive finding in the repository a
    piece of theatre.
    """
    payload_spec = {**spec, "significant_digits": significant_digits}
    config = inputs.config
    payload_config = {
        "features": sorted(config.features),
        "learning_rate": config.learning_rate,
        "epochs": config.epochs,
        "l2": config.l2,
        "batch_size": config.batch_size,
        "init_scale": config.init_scale,
        "shuffle_seed": config.shuffle_seed,
        "label_noise": config.label_noise,
        "declared": sorted(config.declared),
    }
    payload_runtime = {"chunk": inputs.runtime.chunk, "kernel": inputs.runtime.kernel}
    environment = {**os.environ, "PYTHONHASHSEED": hash_seed}
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            CHILD.replace(SRC_PLACEHOLDER, str(REPO / "src")),
            json.dumps(payload_spec),
            json.dumps(payload_config),
            json.dumps(payload_runtime),
        ],
        capture_output=True,
        text=True,
        env=environment,
        check=False,
    )
    if completed.returncode != 0:  # pragma: no cover - a broken child is not a finding
        raise UsageError(
            f"the child interpreter failed at PYTHONHASHSEED={hash_seed}: "
            f"{completed.stderr.strip()[-500:]}"
        )
    return json.loads(completed.stdout)
