"""The training run: an ordinary logistic regression, and the eight things it reads.

The model is deliberately the least interesting part. It is a logistic regression
fitted by minibatch gradient descent in a few dozen lines, because the subject of
this repository is what a run depends on rather than what it learns, and a model
whose internals nobody can check would put the reader in the position of taking
the dependency claims on trust.

What matters is the shape of the inputs, and it is the shape almost every real
training script has:

- the dataset, which arrives as bytes and is recorded as a path
- the config the caller declared, which is what a tracker logs
- the config the code defaulted, which is what a tracker does not log because the
  caller never passed it
- an environment variable, read here because a serving or training image sets one
- the order of a `frozenset` of feature names, which depends on PYTHONHASHSEED
- the chunk size of a reduction, standing in for a BLAS thread count
- which implementation of the sigmoid is used, standing in for a library version
- an unseeded random source, which is not an input at all and is why the third
  verdict exists

Five of those eight are read without ever being passed in as an argument, which
is the ordinary state of a training script rather than a fault introduced for the
sake of the demonstration.

The artefact is the fitted weight vector, hashed. Hash equality is exact, which
makes every rate in this repository a count rather than an estimate: two runs
either produced the same model or they did not.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field, replace

import numpy as np

from .dataset import Dataset
from .errors import UsageError

# What the code falls back to when the caller passes nothing. These are the
# values a tracker never sees, because a tracker logs the arguments a caller
# supplied and a default is by definition not one of them.
DEFAULT_LEARNING_RATE = 0.08
DEFAULT_EPOCHS = 12
DEFAULT_L2 = 0.001
DEFAULT_BATCH_SIZE = 64
DEFAULT_INIT_SCALE = 0.01

# The environment variable a training image sets, read here exactly as a real
# script reads one: silently, with a fallback, and without telling anybody.
BATCH_SIZE_ENV = "RUNPROV_BATCH_SIZE"

REDUCTION_CHUNKS = (0, 16, 64, 256)
SIGMOID_KERNELS = ("stable", "naive")


@dataclass(frozen=True)
class RunConfig:
    """What the caller asked for, and what the code filled in.

    `declared` is the set of field names the caller actually passed. It is
    carried rather than inferred because the distinction between "the caller set
    the learning rate to 0.08" and "the caller said nothing and the code chose
    0.08" is invisible in the resulting value and is the whole point of the
    `config_default` perturbation.
    """

    features: frozenset[str]
    learning_rate: float = DEFAULT_LEARNING_RATE
    epochs: int = DEFAULT_EPOCHS
    l2: float = DEFAULT_L2
    batch_size: int = DEFAULT_BATCH_SIZE
    init_scale: float = DEFAULT_INIT_SCALE
    shuffle_seed: int = 7
    # Recorded by every tracker and read by nothing here. A parameter that is
    # logged and unused is not a hypothetical: it is what happens when a flag
    # outlives the code path it fed, and it is the cheapest source of a
    # provenance record that changes while the artefact does not.
    label_noise: float = 0.0
    declared: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if not self.features:
            raise UsageError("a run with no features has nothing to fit")
        if self.epochs < 1:
            raise UsageError(f"epochs must be at least 1, got {self.epochs}")
        if self.batch_size < 1:
            raise UsageError(f"batch size must be at least 1, got {self.batch_size}")
        if self.learning_rate <= 0:
            raise UsageError(f"learning rate must be positive, got {self.learning_rate}")

    @property
    def declared_params(self) -> dict[str, object]:
        """Exactly what a tracker would log: the arguments the caller supplied."""
        values = {
            "features": sorted(self.features),
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "l2": self.l2,
            "batch_size": self.batch_size,
            "init_scale": self.init_scale,
            "shuffle_seed": self.shuffle_seed,
            "label_noise": self.label_noise,
        }
        return {name: values[name] for name in sorted(self.declared) if name in values}

    @property
    def effective_params(self) -> dict[str, object]:
        """Every value the code will actually use, defaults included."""
        return {
            "features": sorted(self.features),
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "l2": self.l2,
            "batch_size": self.batch_size,
            "init_scale": self.init_scale,
            "shuffle_seed": self.shuffle_seed,
            "label_noise": self.label_noise,
        }


@dataclass(frozen=True)
class Runtime:
    """The parts of the machine the code reads and nobody writes down.

    `chunk` is a stand in for a BLAS thread count. A threaded reduction splits a
    sum across cores and adds the partial results, so changing the thread count
    changes the summation order and therefore the last bits of every gradient.
    Splitting the sum into chunks here reproduces that mechanism exactly; it does
    not reproduce any particular library's magnitudes, and no claim is made that
    it does.

    `kernel` is a stand in for a library version. Two mathematically identical
    formulations of the sigmoid disagree in the last bits, which is what a minor
    version that rewrote a kernel does to a run.

    `deterministic` is the switch the third verdict is about. With it off, the
    initial weights come from an unseeded global random source, which is not an
    input to the run in any sense a record could capture.
    """

    chunk: int = 0
    kernel: str = "stable"
    deterministic: bool = True

    def __post_init__(self) -> None:
        if self.chunk < 0:
            raise UsageError(f"a reduction chunk cannot be negative, got {self.chunk}")
        if self.kernel not in SIGMOID_KERNELS:
            raise UsageError(f"unknown kernel {self.kernel!r}, expected one of {SIGMOID_KERNELS}")

    def fingerprint(self) -> dict[str, object]:
        """What a run record would have to carry to close over the runtime.

        `hash_seed` is read from the environment rather than from this object,
        because it is fixed when the interpreter starts and cannot be changed
        from inside it. The perturbation that exercises it launches a fresh
        interpreter, which is the only honest way to do it.
        """
        return {
            "chunk": self.chunk,
            "kernel": self.kernel,
            "hash_seed": os.environ.get("PYTHONHASHSEED", "unset"),
            "numpy": np.__version__,
        }

    def fingerprint_note(self) -> str:
        """Why `deterministic` is not in the fingerprint above.

        It is not a runtime value the code reads, it is which line of code runs,
        and a record cannot capture the fact that a draw was unseeded any more
        than it can capture the draw. Putting it in the fingerprint would have
        made the audit report that a better record catches an unseeded
        initialisation, which is the one thing a better record cannot do.
        """
        return (
            "deterministic is excluded on purpose: an unseeded draw is not an input, "
            "so no record can carry it and only the replay instrument finds it"
        )


@dataclass(frozen=True)
class Artefact:
    """The fitted model, and the two hashes that make comparison exact.

    Two, because "is this run reproducible" has two answers and they are not the
    same answer. `digest` is over the raw little endian float64 bytes, which is
    what a model file is and what a byte for byte reproducibility claim means.
    `rounded_digest` is over the weights printed to a stated number of significant
    figures, which is the precision anything downstream can actually distinguish.

    The first version of this class had only the rounded one, and it hid two of
    the eight perturbations: a reduction order change and a kernel change both
    move the last bits and neither moves the ninth significant figure. The audit
    reported them as harmless, which is true of a consumer reading three decimals
    and false of anyone comparing checksums, and those are different claims that
    deserve different columns. ADR-002 is the record of that.
    """

    weights: np.ndarray
    order: tuple[str, ...]
    epochs: int
    final_loss: float

    def serialise(self) -> bytes:
        """The bytes of the model file: the column order, then the raw weights.

        Little endian float64 explicitly rather than whatever this machine
        prefers, so a digest computed on one architecture means the same thing on
        another. A native byte order here would make every reproducibility claim
        in this repository a claim about one CPU.
        """
        head = ",".join(self.order).encode("utf-8") + b"\n"
        return head + self.weights.astype("<f8").tobytes()

    def serialise_rounded(self, significant_digits: int) -> bytes:
        head = ",".join(self.order)
        body = ",".join(f"{value:.{significant_digits}g}" for value in self.weights)
        return f"{head}\n{body}\n".encode()

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.serialise()).hexdigest()

    def rounded_digest(self, significant_digits: int = 9) -> str:
        return hashlib.sha256(self.serialise_rounded(significant_digits)).hexdigest()

    @property
    def short_digest(self) -> str:
        return self.digest[:12]

    def as_dict(self, significant_digits: int = 9) -> dict[str, object]:
        return {
            "digest": self.digest,
            "rounded_digest": self.rounded_digest(significant_digits),
            "significant_digits": significant_digits,
            "order": list(self.order),
            "epochs": self.epochs,
            "final_loss": self.final_loss,
        }


def resolve_batch_size(config: RunConfig, environ: dict[str, str] | None = None) -> int:
    """The batch size the run will actually use, after the environment has spoken.

    An environment variable silently overriding a config value is one of the
    least visible ways a run stops matching its own record, and it is extremely
    common: a training image sets a variable to fit the box it is running on, and
    nothing in the tracker's parameter list moves.
    """
    source = os.environ if environ is None else environ
    raw = source.get(BATCH_SIZE_ENV)
    if raw is None:
        return config.batch_size
    try:
        value = int(raw)
    except ValueError as error:
        raise UsageError(f"{BATCH_SIZE_ENV} must be an integer, got {raw!r}") from error
    if value < 1:
        raise UsageError(f"{BATCH_SIZE_ENV} must be at least 1, got {value}")
    return value


def _sigmoid(values: np.ndarray, kernel: str) -> np.ndarray:
    if kernel == "stable":
        # The formulation every library ships, branching on the sign so neither
        # branch ever exponentiates a large positive number.
        out = np.empty_like(values)
        positive = values >= 0
        out[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
        exponent = np.exp(values[~positive])
        out[~positive] = exponent / (1.0 + exponent)
        return out
    # Mathematically identical and differently rounded, which is what a minor
    # version that rewrote a kernel does to a run.
    return np.exp(values) / (1.0 + np.exp(values))


def _sum_rows(matrix: np.ndarray, chunk: int) -> np.ndarray:
    """Sum a matrix down its rows, in one pass or in chunks.

    numpy's own reduction is pairwise, so `matrix.sum(axis=0)` and a chunked
    accumulation are two different orders of the same addition and disagree in
    the last bits. That is the mechanism by which a BLAS thread count changes a
    gradient, reproduced rather than simulated.
    """
    if chunk <= 0:
        return matrix.sum(axis=0)
    total = np.zeros(matrix.shape[1])
    for start in range(0, matrix.shape[0], chunk):
        total = total + matrix[start : start + chunk].sum(axis=0)
    return total


def select_columns(
    dataset: Dataset, features: frozenset[str]
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Build the design matrix by iterating the feature set.

    The iteration order of a `frozenset` of strings depends on PYTHONHASHSEED, so
    the columns of this matrix are in an order that is fixed for the lifetime of
    the interpreter and is not the same across interpreters. Sorting here would
    remove the dependency and would also remove the most instructive finding in
    the repository, so the order is left as the set gives it and exp03 measures
    what that costs.
    """
    unknown = sorted(features - set(dataset.names))
    if unknown:
        raise UsageError(f"features not in the dataset: {unknown}")
    index = {name: position for position, name in enumerate(dataset.names)}
    order = tuple(features)
    columns = [index[name] for name in order]
    return dataset.features[:, columns], order


def train(
    dataset: Dataset,
    config: RunConfig,
    runtime: Runtime | None = None,
    environ: dict[str, str] | None = None,
) -> Artefact:
    """Fit the model, reading everything a real training script reads."""
    settings = runtime if runtime is not None else Runtime()
    matrix, order = select_columns(dataset, config.features)
    rows, columns = matrix.shape
    batch_size = min(resolve_batch_size(config, environ), rows)

    if settings.deterministic:
        rng = np.random.default_rng(config.shuffle_seed)
        weights = rng.normal(0.0, config.init_scale, size=columns + 1)
    else:
        # The unseeded global source. Not an input: nothing recorded it, nothing
        # could have recorded it, and two runs identical in every captured
        # respect land on different weights. This is what `not-determinable` is
        # for, and it is the one failure mode recording more cannot fix.
        weights = np.random.normal(0.0, config.init_scale, size=columns + 1)

    design = np.hstack([matrix, np.ones((rows, 1))])
    labels = dataset.labels.astype(np.float64)
    shuffle = np.random.default_rng(config.shuffle_seed)
    loss = float("nan")

    for _ in range(config.epochs):
        order_index = shuffle.permutation(rows)
        for start in range(0, rows, batch_size):
            batch = order_index[start : start + batch_size]
            predicted = _sigmoid(design[batch] @ weights, settings.kernel)
            residual = (predicted - labels[batch])[:, None]
            gradient = _sum_rows(design[batch] * residual, settings.chunk) / len(batch)
            gradient = gradient + config.l2 * weights
            weights = weights - config.learning_rate * gradient
        predicted = _sigmoid(design @ weights, settings.kernel)
        clipped = np.clip(predicted, 1e-12, 1 - 1e-12)
        loss = float(-np.mean(labels * np.log(clipped) + (1 - labels) * np.log(1 - clipped)))

    return Artefact(weights=weights, order=order, epochs=config.epochs, final_loss=loss)


def with_declared(config: RunConfig, **overrides: object) -> RunConfig:
    """A config whose overrides are marked as declared by the caller.

    Used by the perturbations so that "the caller changed the learning rate" and
    "the code's default learning rate changed" are two different objects rather
    than the same object described two ways.
    """
    return replace(config, declared=config.declared | set(overrides), **overrides)
