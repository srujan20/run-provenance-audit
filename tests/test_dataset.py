"""The corpus, and the difference between a path and the bytes at it.

Every claim in this repository rests on a content hash that moves when the data
moves and holds when it does not, so the hash is checked in both directions
rather than only the one that would fail loudly.
"""

from __future__ import annotations

import numpy as np
import pytest

from runprov.dataset import FEATURE_NAMES, Dataset, DatasetSpec, build_dataset
from runprov.errors import UsageError


@pytest.fixture
def data():
    return build_dataset(DatasetSpec(rows=200, label_noise=0.08), seed=11)


def test_the_same_seed_gives_the_same_bytes(data):
    again = build_dataset(DatasetSpec(rows=200, label_noise=0.08), seed=11)
    assert again.content_hash == data.content_hash
    assert again.serialise() == data.serialise()


def test_a_different_seed_gives_different_bytes(data):
    other = build_dataset(DatasetSpec(rows=200, label_noise=0.08), seed=12)
    assert other.content_hash != data.content_hash


def test_one_changed_cell_moves_the_hash_and_not_the_path(data):
    """The whole repository in one assertion.

    A record built on the path cannot tell these two apart. A record built on the
    bytes cannot fail to.
    """
    changed = data.with_cell(3, 2, float(data.features[3, 2]) + 0.5)
    assert changed.path == data.path
    assert changed.content_hash != data.content_hash


def test_a_change_below_the_serialised_precision_does_not_move_the_hash(data):
    """The honest limit of content addressing, asserted rather than left implicit.

    The canonical form keeps nine significant figures, so a change smaller than
    that is not in the bytes being hashed. A content hash is exactly as fine as
    the serialisation it is taken over, and this test is here so that stops being
    a thing a reader has to work out.
    """
    value = float(data.features[0, 0])
    nudged = data.with_cell(0, 0, float(np.nextafter(value, np.inf)))
    assert nudged.features[0, 0] != data.features[0, 0]
    assert nudged.content_hash == data.content_hash


def test_reordering_rows_changes_the_bytes(data):
    order = np.random.default_rng(3).permutation(data.rows)
    assert data.with_row_order(order).content_hash != data.content_hash


def test_the_serialised_form_has_a_header_and_one_line_per_row(data):
    lines = data.serialise().decode("utf-8").strip().split("\n")
    assert lines[0] == ",".join((*FEATURE_NAMES, "label"))
    assert len(lines) == data.rows + 1


def test_a_dataset_with_no_rows_is_refused():
    with pytest.raises(UsageError, match="no rows"):
        Dataset(
            features=np.zeros((0, len(FEATURE_NAMES))),
            labels=np.zeros(0),
            names=FEATURE_NAMES,
            path="data/train.csv",
        )


def test_mismatched_shapes_are_refused():
    with pytest.raises(UsageError, match="rows of features"):
        Dataset(
            features=np.zeros((3, len(FEATURE_NAMES))),
            labels=np.zeros(2),
            names=FEATURE_NAMES,
            path="p",
        )
    with pytest.raises(UsageError, match="column names"):
        Dataset(features=np.zeros((3, 2)), labels=np.zeros(3), names=FEATURE_NAMES, path="p")
    with pytest.raises(UsageError, match="matrix"):
        Dataset(features=np.zeros(3), labels=np.zeros(3), names=FEATURE_NAMES, path="p")


def test_impossible_specs_are_refused():
    with pytest.raises(UsageError, match="at least one row"):
        build_dataset(DatasetSpec(rows=0, label_noise=0.0), seed=1)
    with pytest.raises(UsageError, match="outside"):
        build_dataset(DatasetSpec(rows=10, label_noise=0.9), seed=1)


def test_label_noise_of_zero_is_a_supported_configuration():
    clean = build_dataset(DatasetSpec(rows=100, label_noise=0.0), seed=1)
    noisy = build_dataset(DatasetSpec(rows=100, label_noise=0.3), seed=1)
    assert clean.content_hash != noisy.content_hash
    assert set(np.unique(clean.labels)) <= {0, 1}


def test_the_summary_carries_the_hash_and_not_only_the_path(data):
    payload = data.as_dict()
    assert payload["path"] == data.path
    assert payload["rows"] == data.rows
    assert payload["columns"] == data.columns == len(FEATURE_NAMES)
    assert payload["content_hash"] == data.content_hash


def test_the_content_hash_is_memoised_and_still_a_function_of_the_rows(data):
    """Memoised because the audit reads it about forty times per run.

    The second half is the one that matters: the cache is per object, so a second
    dataset built from the same spec computes its own and must arrive at the same
    answer. A cache that made two identical corpora disagree would be worse than
    no cache.
    """
    first = data.content_hash
    assert data.content_hash is first
    twin = build_dataset(DatasetSpec(rows=200, label_noise=0.08), seed=11)
    assert twin.content_hash == first
    assert twin.with_cell(0, 0, 9.0).content_hash != first


def test_two_datasets_compare_by_identity_rather_than_by_field(data):
    """The generated equality would compare arrays and then raise on the result.

    So it is switched off, and comparing datasets means comparing content hashes,
    which is spelled out at every call site rather than hidden behind an operator.
    """
    twin = build_dataset(DatasetSpec(rows=200, label_noise=0.08), seed=11)
    assert twin != data
    assert data == data
    assert twin.content_hash == data.content_hash
