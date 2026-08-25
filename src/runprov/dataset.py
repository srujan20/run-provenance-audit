"""The training data, generated deterministically and addressed by its bytes.

The whole repository turns on the difference between a path and the bytes at that
path, so the corpus is built to make that difference exercisable rather than
hypothetical. A `Dataset` carries its rows and a `path`, and the two are
independent: two datasets can share a path and differ in one cell, which is the
single most common way a training run stops being reproducible and the one no run
record built on paths can see.

The serialisation is fixed and boring on purpose. Rows are written as a canonical
CSV with a stated float format, so the content hash is a property of the numbers
rather than of whichever repr the interpreter chose today. A hash that moves
between Python versions would make every claim in this repository a claim about
formatting.

The labels come from a declared linear rule plus label noise. Declared rather
than fitted, for the same reason a decision boundary is declared elsewhere in
this portfolio: a fitted rule would make every published rate a statement about
the fit.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from .errors import UsageError

# Feature names are strings, and the training code selects columns by iterating a
# frozenset of them. That is not a contrivance to create a bug: a feature set held
# in a set or a dict and iterated to build a matrix is one of the most common
# shapes in feature engineering code, and set iteration order for strings depends
# on PYTHONHASHSEED, which is why that environment variable changes model weights
# in real pipelines and appears in no run record anywhere.
FEATURE_NAMES = (
    "recency",
    "frequency",
    "monetary",
    "tenure",
    "support_tickets",
    "sessions",
    "errors",
    "referrals",
)

# The rule that generates labels. Declared rather than fitted.
TRUE_WEIGHTS = {
    "recency": -1.15,
    "frequency": 0.90,
    "monetary": 0.62,
    "tenure": 0.35,
    "support_tickets": -0.28,
    "sessions": 0.44,
    "errors": -0.71,
    "referrals": 0.19,
}
TRUE_INTERCEPT = -0.20

FLOAT_FORMAT = "{:.9g}"


@dataclass(frozen=True, eq=False)
class Dataset:
    """Rows, the names of their columns, and where somebody says they came from.

    `path` is deliberately not derived from the content. It is what a run record
    writes down, and the gap between it and `content_hash` is the subject of this
    repository.

    `eq=False`, so two datasets compare by identity and never by field. The
    generated equality would compare numpy arrays elementwise and then try to
    take the truth value of the result, which raises rather than returning a
    boolean, so the default was a method that could only ever fail. Comparing two
    datasets in this repository means comparing their content hashes, which is
    the operation the whole thing is about, and it is spelled out at every call
    site rather than hidden behind an operator.
    """

    features: np.ndarray
    labels: np.ndarray
    names: tuple[str, ...]
    path: str
    # Memoised, and the reason is a measurement rather than tidiness. A property
    # on a frozen dataclass is recomputed on every access, and serialising four
    # thousand rows to canonical text is not cheap. The audit reads the content
    # hash about forty times per run, twice per class of change, so recomputing
    # it made the hashing rather than the training the dominant cost of the whole
    # audit. Excluded from comparison and repr so two datasets with the same rows
    # are still equal.
    _hash: list[str] = field(default_factory=list, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.features.ndim != 2:
            raise UsageError(f"features must be a matrix, got shape {self.features.shape}")
        if self.features.shape[0] != self.labels.shape[0]:
            raise UsageError(
                f"{self.features.shape[0]} rows of features against {self.labels.shape[0]} labels"
            )
        if self.features.shape[1] != len(self.names):
            raise UsageError(
                f"{self.features.shape[1]} columns against {len(self.names)} column names"
            )
        if self.features.shape[0] == 0:
            raise UsageError("a dataset with no rows cannot train anything")

    @property
    def rows(self) -> int:
        return int(self.features.shape[0])

    @property
    def columns(self) -> int:
        return int(self.features.shape[1])

    def serialise(self) -> bytes:
        """The canonical bytes of this dataset, which is what gets hashed.

        A fixed float format rather than repr. Two interpreters that disagree
        about how to print 0.1 would otherwise produce different content hashes
        for the same numbers, and every claim here would become a claim about
        formatting.
        """
        lines = [",".join((*self.names, "label"))]
        for index in range(self.rows):
            cells = [FLOAT_FORMAT.format(value) for value in self.features[index]]
            cells.append(str(int(self.labels[index])))
            lines.append(",".join(cells))
        return ("\n".join(lines) + "\n").encode("utf-8")

    @property
    def content_hash(self) -> str:
        if not self._hash:
            self._hash.append(hashlib.sha256(self.serialise()).hexdigest())
        return self._hash[0]

    def with_cell(self, row: int, column: int, value: float) -> Dataset:
        """The same dataset with one cell changed, and the same path.

        The perturbation the whole repository is about, expressed as one method so
        an experiment cannot accidentally change the path at the same time and
        weaken its own claim.
        """
        features = self.features.copy()
        features[row, column] = value
        return Dataset(features=features, labels=self.labels, names=self.names, path=self.path)

    def with_row_order(self, order: np.ndarray) -> Dataset:
        return Dataset(
            features=self.features[order],
            labels=self.labels[order],
            names=self.names,
            path=self.path,
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "rows": self.rows,
            "columns": self.columns,
            "content_hash": self.content_hash,
        }


@dataclass(frozen=True)
class DatasetSpec:
    """What a dataset is asked for, separately from what it turns out to be."""

    rows: int
    label_noise: float
    path: str = field(default="data/train.csv")


def build_dataset(spec: DatasetSpec, seed: int) -> Dataset:
    """Generate the corpus. Deterministic in the seed and in nothing else."""
    if spec.rows < 1:
        raise UsageError(f"a dataset needs at least one row, got {spec.rows}")
    if not 0.0 <= spec.label_noise <= 0.5:
        raise UsageError(
            f"label noise of {spec.label_noise} is outside [0, 0.5]. Above a half the "
            "labels are anti correlated with the rule that made them, which is a "
            "different corpus rather than a noisier one"
        )
    rng = np.random.default_rng(seed)
    features = rng.normal(0.0, 1.0, size=(spec.rows, len(FEATURE_NAMES)))
    weights = np.array([TRUE_WEIGHTS[name] for name in FEATURE_NAMES])
    logits = features @ weights + TRUE_INTERCEPT
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    labels = (rng.random(spec.rows) < probabilities).astype(np.int64)
    if spec.label_noise > 0:
        flip = rng.random(spec.rows) < spec.label_noise
        labels = np.where(flip, 1 - labels, labels)
    return Dataset(features=features, labels=labels, names=FEATURE_NAMES, path=spec.path)
