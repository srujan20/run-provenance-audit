"""Load the audit policy, and refuse the values that make a result meaningless.

Three refusals are load bearing rather than defensive, and each one rejects a
configuration under which the tool would run happily and report something that is
true of the configuration rather than of the run.

Fewer than two replications is refused. Whether a run is deterministic is a
question about two runs, and with one there is nothing to compare, so the tool
would report every run in the world reproducible.

An artefact precision at or above seventeen significant figures is refused. A
float64 round trips at seventeen, so rounding there is the byte comparison
wearing a different name, and the report would print two identical columns and
call them two measurements.

A batch size at or above the row count is refused. The training clamps the batch
to the data, so the environment variable that overrides it would have no effect,
and the audit would report that class harmless when what it had measured was a
dataset too small for the class to apply.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .errors import PolicyError

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "configs" / "policy.yaml"

PRECISION_CLAIMS = ("bytes", "rounded")
MAX_SIGNIFICANT_DIGITS = 16


@dataclass(frozen=True)
class DatasetPolicy:
    rows: int
    label_noise: float
    path: str
    seed: int


@dataclass(frozen=True)
class RunPolicy:
    features: tuple[str, ...]
    declared: tuple[str, ...]
    learning_rate: float
    epochs: int
    l2: float
    batch_size: int
    init_scale: float
    shuffle_seed: int


@dataclass(frozen=True)
class ArtefactPolicy:
    significant_digits: int
    precision_claim: str


@dataclass(frozen=True)
class AuditPolicy:
    replications: int
    hash_seeds: tuple[str, ...]


@dataclass(frozen=True)
class Policy:
    dataset: DatasetPolicy
    run: RunPolicy
    artefact: ArtefactPolicy
    audit: AuditPolicy
    source: str = field(default="<defaults>")

    @property
    def resolution_floor(self) -> float:
        """The smallest non zero rate the replication count can express."""
        return 1.0 / self.audit.replications


def _require(mapping: dict, key: str, kind: type, where: str):
    if key not in mapping:
        raise PolicyError(f"{where} is missing the required key {key!r}")
    value = mapping[key]
    if kind is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, bool) or not isinstance(value, kind):
        raise PolicyError(f"{where}.{key} must be {kind.__name__}, got {value!r}")
    return value


def _display_path(resolved: Path) -> str:
    """How a policy path is named in reports, which end up in committed images.

    Relative to the repository when the file is inside it, absolute otherwise. An
    absolute path is correct and is also a photograph of somebody's home
    directory, which tells a reader nothing and dates the image the moment the
    checkout moves.
    """
    try:
        return str(resolved.relative_to(DEFAULT_POLICY_PATH.parents[1]))
    except ValueError:
        return str(resolved)


def policy_from_mapping(raw: dict, *, source: str = "<mapping>") -> Policy:
    dataset_raw = _require(raw, "dataset", dict, "policy")
    run_raw = _require(raw, "run", dict, "policy")
    artefact_raw = _require(raw, "artefact", dict, "policy")
    audit_raw = _require(raw, "audit", dict, "policy")

    dataset = DatasetPolicy(
        rows=_require(dataset_raw, "rows", int, "dataset"),
        label_noise=_require(dataset_raw, "label_noise", float, "dataset"),
        path=str(_require(dataset_raw, "path", str, "dataset")),
        seed=_require(dataset_raw, "seed", int, "dataset"),
    )
    if dataset.rows < 2:
        raise PolicyError("a dataset needs at least two rows to be trained on")
    if not 0.0 <= dataset.label_noise <= 0.5:
        raise PolicyError(
            f"dataset.label_noise is {dataset.label_noise}, outside [0, 0.5]. Above a "
            "half the labels are anti correlated with the rule that made them, which "
            "is a different corpus rather than a noisier one"
        )

    features = _require(run_raw, "features", list, "run")
    declared = _require(run_raw, "declared", list, "run")
    run = RunPolicy(
        features=tuple(str(name) for name in features),
        declared=tuple(str(name) for name in declared),
        learning_rate=_require(run_raw, "learning_rate", float, "run"),
        epochs=_require(run_raw, "epochs", int, "run"),
        l2=_require(run_raw, "l2", float, "run"),
        batch_size=_require(run_raw, "batch_size", int, "run"),
        init_scale=_require(run_raw, "init_scale", float, "run"),
        shuffle_seed=_require(run_raw, "shuffle_seed", int, "run"),
    )
    if not run.features:
        raise PolicyError("a run with no features has nothing to fit")
    if run.batch_size >= dataset.rows:
        raise PolicyError(
            f"run.batch_size is {run.batch_size} against {dataset.rows} rows. The "
            "training clamps the batch to the data, so an environment variable "
            "overriding the batch size would change nothing, and the audit would "
            "report that class harmless when what it measured was a dataset too "
            "small for the class to apply"
        )
    if run.epochs < 1 or run.learning_rate <= 0:
        raise PolicyError("a run needs at least one epoch and a positive learning rate")

    artefact = ArtefactPolicy(
        significant_digits=_require(artefact_raw, "significant_digits", int, "artefact"),
        precision_claim=str(_require(artefact_raw, "precision_claim", str, "artefact")),
    )
    if artefact.precision_claim not in PRECISION_CLAIMS:
        raise PolicyError(
            f"unknown precision claim {artefact.precision_claim!r}, expected one of "
            f"{list(PRECISION_CLAIMS)}"
        )
    if artefact.significant_digits < 1:
        raise PolicyError("an artefact precision needs at least one significant figure")
    if artefact.significant_digits > MAX_SIGNIFICANT_DIGITS:
        raise PolicyError(
            f"artefact.significant_digits is {artefact.significant_digits}. A float64 "
            f"round trips at seventeen, so at or above that the rounded comparison is "
            f"the byte comparison under another name and the report would print two "
            f"identical columns as though they were two measurements"
        )

    hash_seeds = _require(audit_raw, "hash_seeds", list, "audit")
    audit = AuditPolicy(
        replications=_require(audit_raw, "replications", int, "audit"),
        hash_seeds=tuple(str(seed) for seed in hash_seeds),
    )
    if audit.replications < 2:
        raise PolicyError(
            "audit.replications must be at least 2. Whether a run is deterministic is "
            "a question about two runs, and with one there is nothing to compare, so "
            "the tool would report every run reproducible"
        )
    if len(set(audit.hash_seeds)) < 2:
        raise PolicyError(
            "audit.hash_seeds needs at least two distinct values, since the class it "
            "grades is whether the seed changes the model"
        )

    return Policy(dataset=dataset, run=run, artefact=artefact, audit=audit, source=source)


def load_policy(path: str | os.PathLike[str] | None = None) -> Policy:
    resolved = Path(path) if path is not None else DEFAULT_POLICY_PATH
    if not resolved.is_file():
        raise PolicyError(f"policy file not found: {resolved}")
    try:
        raw = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise PolicyError(f"policy file {resolved} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise PolicyError(f"policy file {resolved} must contain a mapping at the top level")
    return policy_from_mapping(raw, source=_display_path(resolved.resolve()))
