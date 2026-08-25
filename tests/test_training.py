"""The run, and the eight things it reads.

Two kinds of test here. The first kind asserts that the model is a deterministic
function of what it is given, which is the property every other measurement in
the repository is built on. The second kind asserts that each of the inputs the
run reads without being handed actually reaches the weights, because a
perturbation class that could not move the model would make its own result
meaningless.
"""

from __future__ import annotations

import numpy as np
import pytest

from runprov.dataset import FEATURE_NAMES, DatasetSpec, build_dataset
from runprov.errors import UsageError
from runprov.training import (
    BATCH_SIZE_ENV,
    RunConfig,
    Runtime,
    resolve_batch_size,
    select_columns,
    train,
    with_declared,
)


@pytest.fixture(scope="module")
def data():
    return build_dataset(DatasetSpec(rows=400, label_noise=0.08), seed=11)


@pytest.fixture
def config():
    return RunConfig(
        features=frozenset(FEATURE_NAMES),
        epochs=3,
        batch_size=32,
        declared=frozenset({"features", "learning_rate"}),
    )


def test_the_same_inputs_give_the_same_model_bytes(data, config):
    first = train(data, config, Runtime(), {})
    second = train(data, config, Runtime(), {})
    assert first.digest == second.digest
    assert first.serialise() == second.serialise()


def test_the_model_serialises_as_a_header_and_little_endian_float64(data, config):
    artefact = train(data, config, Runtime(), {})
    head, _, body = artefact.serialise().partition(b"\n")
    assert head.decode("utf-8") == ",".join(artefact.order)
    assert len(body) == 8 * (len(artefact.order) + 1)
    assert np.frombuffer(body, dtype="<f8").shape == (len(artefact.order) + 1,)


def test_an_unseeded_run_produces_a_different_model_each_time(data, config):
    """The third verdict, at the level of the function that causes it."""
    first = train(data, config, Runtime(deterministic=False), {})
    second = train(data, config, Runtime(deterministic=False), {})
    assert first.digest != second.digest


def test_a_changed_cell_reaches_the_weights(data, config):
    row = data.rows // 2
    changed = data.with_cell(row, 0, float(data.features[row, 0]) + 0.75)
    assert train(changed, config, Runtime(), {}).digest != train(data, config, Runtime(), {}).digest


def test_the_environment_overrides_the_batch_size_silently(data, config):
    assert resolve_batch_size(config, {}) == config.batch_size
    assert resolve_batch_size(config, {BATCH_SIZE_ENV: "16"}) == 16
    moved = train(data, config, Runtime(), {BATCH_SIZE_ENV: "16"})
    assert moved.digest != train(data, config, Runtime(), {}).digest


def test_a_bad_environment_value_is_refused_rather_than_ignored(config):
    with pytest.raises(UsageError, match="must be an integer"):
        resolve_batch_size(config, {BATCH_SIZE_ENV: "half"})
    with pytest.raises(UsageError, match="at least 1"):
        resolve_batch_size(config, {BATCH_SIZE_ENV: "0"})


def test_the_reduction_order_moves_the_last_bits_and_not_the_ninth_figure(data, config):
    """The stand in for a thread count, and the size of what it moves.

    Asserted in both directions on purpose. A test that only checked the bytes
    differ would pass on a change that moved the model materially, and the claim
    being made is the narrower and more interesting one: the difference is real
    and it is below anything downstream can see.
    """
    base = train(data, config, Runtime(), {})
    chunked = train(data, config, Runtime(chunk=8), {})
    assert chunked.digest != base.digest
    assert chunked.rounded_digest(9) == base.rounded_digest(9)


def test_the_kernel_choice_moves_the_last_bits_and_not_the_ninth_figure(data, config):
    base = train(data, config, Runtime(), {})
    naive = train(data, config, Runtime(kernel="naive"), {})
    assert naive.digest != base.digest
    assert naive.rounded_digest(9) == base.rounded_digest(9)


def test_the_two_sigmoids_agree_to_far_more_than_the_published_precision():
    """Both kernels compute the same function, which is why the row is a stand in.

    If they disagreed materially the perturbation would be modelling a bug rather
    than a version bump, and the conclusion drawn from it would be wrong.
    """
    from runprov.training import _sigmoid

    values = np.linspace(-30, 30, 4001)
    stable = _sigmoid(values, "stable")
    naive = _sigmoid(values, "naive")
    assert np.allclose(stable, naive, rtol=0, atol=1e-12)
    assert not np.array_equal(stable, naive)


def test_selecting_columns_uses_the_set_order_rather_than_sorting(data):
    """The order is the set's, and that is the finding rather than a defect.

    Sorting here would remove the PYTHONHASHSEED dependency and would also remove
    the most instructive row in the results table, so the test pins the behaviour
    that makes the finding possible.
    """
    features = frozenset(FEATURE_NAMES)
    _, order = select_columns(data, features)
    assert set(order) == features
    assert order == tuple(features)


def test_an_unknown_feature_is_refused(data):
    with pytest.raises(UsageError, match="not in the dataset"):
        select_columns(data, frozenset({"recency", "not_a_column"}))


def test_declared_and_effective_params_differ_exactly_where_the_caller_was_silent(config):
    declared = config.declared_params
    effective = config.effective_params
    assert set(declared) == {"features", "learning_rate"}
    assert set(effective) > set(declared)
    assert "epochs" in effective and "epochs" not in declared


def test_with_declared_marks_what_the_caller_passed(config):
    changed = with_declared(config, epochs=9)
    assert changed.epochs == 9
    assert "epochs" in changed.declared
    assert "epochs" in changed.declared_params


def test_impossible_configs_are_refused():
    with pytest.raises(UsageError, match="no features"):
        RunConfig(features=frozenset())
    with pytest.raises(UsageError, match="epochs"):
        RunConfig(features=frozenset({"recency"}), epochs=0)
    with pytest.raises(UsageError, match="batch size"):
        RunConfig(features=frozenset({"recency"}), batch_size=0)
    with pytest.raises(UsageError, match="learning rate"):
        RunConfig(features=frozenset({"recency"}), learning_rate=0.0)


def test_an_impossible_runtime_is_refused():
    with pytest.raises(UsageError, match="chunk cannot be negative"):
        Runtime(chunk=-1)
    with pytest.raises(UsageError, match="unknown kernel"):
        Runtime(kernel="fast")


def test_the_runtime_fingerprint_leaves_determinism_out_and_says_so():
    fingerprint = Runtime().fingerprint()
    assert "deterministic" not in fingerprint
    assert set(fingerprint) == {"chunk", "kernel", "hash_seed", "numpy"}
    assert "not an input" in Runtime().fingerprint_note()


def test_the_artefact_summary_carries_both_digests(data, config):
    artefact = train(data, config, Runtime(), {})
    payload = artefact.as_dict(9)
    assert payload["digest"] == artefact.digest
    assert payload["rounded_digest"] == artefact.rounded_digest(9)
    assert payload["significant_digits"] == 9
    assert artefact.short_digest == artefact.digest[:12]
    assert payload["epochs"] == config.epochs
