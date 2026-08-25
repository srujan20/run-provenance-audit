"""One audit: replay the run, perturb it twelve ways, and return one of three verdicts.

The two instruments are different questions and the order between them is the
design decision in this file.

**Replay** trains the same run several times under an identical record. If the
artefact moves, the run is nondeterministic, and that is not a provenance problem
that a better record could fix: a record is a record of inputs, and an unseeded
random draw is not an input. It is also the state in which every other
measurement here is confounded, because a perturbation that moved the artefact
cannot be told apart from one that did not.

**Perturb** changes one input at a time with everything else held fixed, trains
again, and asks two questions about the pair: did the artefact move, and did the
record move. That gives four cells, and the two that matter have names.

A *silent divergence* is a class where the artefact moved and the record did not.
The run produced a different model and its provenance says the two runs were the
same. That is the failure the tool exists to find.

A *spurious divergence* is a class where the artefact held and the record moved.
Nothing happened and the record says something did. That is the failure that gets
provenance checks switched off, which is why it is measured rather than dismissed.

The verdicts, in the order they are checked:

`not-determinable`, exit 2. The replay moved. No claim about any perturbation
class is made, because none of them would mean anything.

`silently-divergent`, exit 1. At least one class moved the artefact without
moving the record.

`provenance-complete`, exit 0. The replay held and every class that moved the
artefact also moved the record. It is a statement about the classes this tool
perturbs and about nothing else, and the report says so.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .config import Policy
from .errors import UnanswerableError
from .perturb import PERTURBATIONS, RunInputs, train_in_subprocess
from .provenance import SCHEMAS, artefact_moved
from .training import Artefact, train


class Verdict(str, Enum):
    PROVENANCE_COMPLETE = "provenance-complete"
    SILENTLY_DIVERGENT = "silently-divergent"
    NOT_DETERMINABLE = "not-determinable"

    @property
    def exit_code(self) -> int:
        return {
            Verdict.PROVENANCE_COMPLETE: 0,
            Verdict.SILENTLY_DIVERGENT: 1,
            Verdict.NOT_DETERMINABLE: 2,
        }[self]


CELLS = ("caught", "silent", "spurious", "quiet")


def classify(artefact_changed: bool, record_changed: bool) -> str:
    if artefact_changed and record_changed:
        return "caught"
    if artefact_changed:
        return "silent"
    if record_changed:
        return "spurious"
    return "quiet"


@dataclass(frozen=True)
class ClassResult:
    """What one perturbation class did to the model and to each record."""

    kind: str
    description: str
    is_stand_in: bool
    artefact_changed: dict[str, bool]
    record_changed: dict[str, bool]
    cell: dict[str, str]

    def moved_under(self, claim: str) -> bool:
        return self.artefact_changed[claim]

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "description": self.description,
            "stand_in": self.is_stand_in,
            "artefact_changed": dict(self.artefact_changed),
            "record_changed": dict(self.record_changed),
            "cell": dict(self.cell),
        }


@dataclass(frozen=True)
class Replay:
    """Whether the run produces the same model twice under an identical record."""

    replications: int
    distinct_bytes: int
    distinct_rounded: int
    record_digest: str

    @property
    def deterministic(self) -> bool:
        return self.distinct_bytes == 1

    def as_dict(self) -> dict[str, object]:
        return {
            "replications": self.replications,
            "distinct_artefacts_bytes": self.distinct_bytes,
            "distinct_artefacts_rounded": self.distinct_rounded,
            "record_digest": self.record_digest,
            "deterministic": self.deterministic,
        }


@dataclass(frozen=True)
class AuditResult:
    verdict: Verdict
    claim: str
    significant_digits: int
    replay: Replay
    classes: tuple[ClassResult, ...]
    baseline: Artefact
    schema_counts: dict[str, dict[str, int]]

    def silent_for(self, schema: str) -> tuple[str, ...]:
        return tuple(item.kind for item in self.classes if item.cell[schema] == "silent")

    def spurious_for(self, schema: str) -> tuple[str, ...]:
        return tuple(item.kind for item in self.classes if item.cell[schema] == "spurious")

    def as_dict(self) -> dict[str, object]:
        return {
            "verdict": self.verdict.value,
            "exit_code": self.verdict.exit_code,
            "precision_claim": self.claim,
            "significant_digits": self.significant_digits,
            "replay": self.replay.as_dict(),
            "classes": [item.as_dict() for item in self.classes],
            "baseline": self.baseline.as_dict(self.significant_digits),
            "schema_counts": {
                schema: dict(counts) for schema, counts in self.schema_counts.items()
            },
            "silent": {schema: list(self.silent_for(schema)) for schema in SCHEMAS},
            "spurious": {schema: list(self.spurious_for(schema)) for schema in SCHEMAS},
        }


def measure_replay(inputs: RunInputs, policy: Policy) -> Replay:
    """Train the same run several times and count how many distinct models came out.

    A count of distinct digests rather than a boolean, because "moved once in
    eight" and "moved every time" are different situations and only the count
    tells them apart.
    """
    digests = set()
    rounded = set()
    for _ in range(policy.audit.replications):
        artefact = train(inputs.dataset, inputs.config, inputs.runtime, inputs.environ)
        digests.add(artefact.digest)
        rounded.add(artefact.rounded_digest(policy.artefact.significant_digits))
    return Replay(
        replications=policy.audit.replications,
        distinct_bytes=len(digests),
        distinct_rounded=len(rounded),
        record_digest=inputs.record("closure").short_digest,
    )


def measure_class(
    inputs: RunInputs,
    baseline: Artefact,
    policy: Policy,
    perturbation,
    dataset_spec: dict[str, object],
) -> ClassResult:
    """Apply one perturbation, train again, and place the pair in its four cells."""
    changed = perturbation.apply(inputs)

    if perturbation.needs_subprocess:
        digits = policy.artefact.significant_digits
        before = train_in_subprocess(inputs, dataset_spec, "0", digits)
        after = train_in_subprocess(
            changed, dataset_spec, changed.environ["PYTHONHASHSEED"], digits
        )
        artefact_changed = {
            "bytes": before["digest"] != after["digest"],
            "rounded": before["rounded"] != after["rounded"],
        }
    else:
        after_artefact = train(changed.dataset, changed.config, changed.runtime, changed.environ)
        artefact_changed = artefact_moved(
            baseline, after_artefact, policy.artefact.significant_digits
        )

    before_records = inputs.records()
    after_records = changed.records()
    record_changed = {
        schema: before_records[schema].digest != after_records[schema].digest for schema in SCHEMAS
    }
    moved = artefact_changed[policy.artefact.precision_claim]
    return ClassResult(
        kind=perturbation.kind,
        description=perturbation.description,
        is_stand_in=perturbation.is_stand_in,
        artefact_changed=artefact_changed,
        record_changed=record_changed,
        cell={schema: classify(moved, record_changed[schema]) for schema in SCHEMAS},
    )


def decide_verdict(replay: Replay, classes: tuple[ClassResult, ...], schema: str) -> Verdict:
    """Nondeterminism outranks a silent divergence, and the order is the decision.

    Not because it is worse, but because it is prior. If the same run produces two
    different models under an identical record, then a class that moved the
    artefact cannot be told apart from one that did not, and every other number
    in the report is measuring the noise. Reporting a silent divergence there
    would be reporting a finding derived from a broken measurement.
    """
    if not replay.deterministic:
        return Verdict.NOT_DETERMINABLE
    if any(item.cell[schema] == "silent" for item in classes):
        return Verdict.SILENTLY_DIVERGENT
    return Verdict.PROVENANCE_COMPLETE


def audit(
    inputs: RunInputs,
    policy: Policy,
    *,
    schema: str = "basic",
    kinds: tuple[str, ...] | None = None,
) -> AuditResult:
    if schema not in SCHEMAS:
        raise UnanswerableError(f"unknown schema {schema!r}, expected one of {list(SCHEMAS)}")
    dataset_spec = {
        "rows": policy.dataset.rows,
        "label_noise": policy.dataset.label_noise,
        "path": policy.dataset.path,
        "seed": policy.dataset.seed,
    }
    replay = measure_replay(inputs, policy)
    baseline = train(inputs.dataset, inputs.config, inputs.runtime, inputs.environ)

    selected = [item for item in PERTURBATIONS if kinds is None or item.kind in kinds]
    if not selected:
        raise UnanswerableError(
            f"no perturbation class matched {list(kinds or ())}, so there is nothing to measure"
        )
    classes = tuple(
        measure_class(inputs, baseline, policy, item, dataset_spec) for item in selected
    )

    counts = {}
    for name in SCHEMAS:
        counts[name] = {
            cell: sum(1 for item in classes if item.cell[name] == cell) for cell in CELLS
        }

    return AuditResult(
        verdict=decide_verdict(replay, classes, schema),
        claim=policy.artefact.precision_claim,
        significant_digits=policy.artefact.significant_digits,
        replay=replay,
        classes=classes,
        baseline=baseline,
        schema_counts=counts,
    )
