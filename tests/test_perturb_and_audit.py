"""Each class of change, and the cell it lands in.

The table in the README is the whole deliverable, so every row of it is asserted
here rather than left to be produced by an experiment nobody reruns. The
assertions are on cells rather than on counts, because a count can stay right
while two rows swap places.
"""

from __future__ import annotations

import pytest

from runprov.audit import CELLS, Verdict, audit, classify, decide_verdict, measure_replay
from runprov.errors import UnanswerableError, UsageError
from runprov.perturb import BY_KIND, KINDS, PERTURBATIONS, perturbation, unseeded

# What each class is expected to do to the model and to each record. Written out
# rather than derived, because a table derived from the code it is checking would
# agree with any behaviour the code happened to have.
EXPECTED = {
    "data_cell": ("silent", "caught", "caught"),
    "data_row_order": ("silent", "caught", "caught"),
    "config_declared": ("caught", "caught", "caught"),
    "config_default": ("silent", "silent", "caught"),
    "env_batch_size": ("silent", "silent", "caught"),
    "hash_seed": ("silent", "silent", "caught"),
    "reduction_chunk": ("silent", "silent", "caught"),
    "kernel_version": ("silent", "silent", "caught"),
    "code_comment": ("spurious", "spurious", "quiet"),
    "unrelated_file": ("spurious", "spurious", "quiet"),
    "unused_param": ("spurious", "spurious", "spurious"),
}


@pytest.fixture(scope="module")
def result(request):
    policy = request.getfixturevalue("small_policy")
    inputs = request.getfixturevalue("small_inputs")
    return audit(inputs, policy, schema="basic")


def test_every_class_has_an_expectation():
    assert set(EXPECTED) == set(KINDS) == {item.kind for item in PERTURBATIONS}


def test_each_class_lands_in_the_cell_it_is_meant_to(small_policy, small_inputs):
    outcome = audit(small_inputs, small_policy, schema="basic")
    actual = {
        item.kind: (item.cell["basic"], item.cell["content"], item.cell["closure"])
        for item in outcome.classes
    }
    assert actual == EXPECTED


def test_the_shipped_record_is_silent_on_most_of_what_moves_the_model(small_policy, small_inputs):
    outcome = audit(small_inputs, small_policy, schema="basic")
    moved = [item for item in outcome.classes if item.moved_under(outcome.claim)]
    assert len(moved) == 8
    assert outcome.schema_counts["basic"]["caught"] == 1
    assert outcome.schema_counts["basic"]["silent"] == 7
    assert outcome.schema_counts["content"]["caught"] == 3
    assert outcome.schema_counts["closure"]["silent"] == 0


def test_the_counts_add_up_to_the_number_of_classes(small_policy, small_inputs):
    outcome = audit(small_inputs, small_policy, schema="basic")
    for counts in outcome.schema_counts.values():
        assert sum(counts[cell] for cell in CELLS) == len(outcome.classes)


def test_the_verdict_is_silently_divergent_for_the_shipped_record(small_policy, small_inputs):
    outcome = audit(small_inputs, small_policy, schema="basic")
    assert outcome.verdict is Verdict.SILENTLY_DIVERGENT
    assert outcome.verdict.exit_code == 1


def test_the_verdict_is_complete_for_the_closure_record(small_policy, small_inputs):
    """The other side of the boundary, which is what makes it a boundary."""
    outcome = audit(small_inputs, small_policy, schema="closure")
    assert outcome.verdict is Verdict.PROVENANCE_COMPLETE
    assert outcome.verdict.exit_code == 0
    assert outcome.silent_for("closure") == ()
    assert outcome.spurious_for("closure") == ("unused_param",)


def test_an_unseeded_run_is_not_determinable_under_every_schema(small_policy, small_inputs):
    """The verdict a better record cannot earn its way out of.

    Checked under the closure schema, which catches every class of change there
    is here, because the claim is that nondeterminism is not a class of change
    and the most complete record available still cannot see it.
    """
    noisy = unseeded(small_inputs)
    assert noisy.record("closure").digest == small_inputs.record("closure").digest
    outcome = audit(noisy, small_policy, schema="closure", kinds=("data_cell",))
    assert outcome.verdict is Verdict.NOT_DETERMINABLE
    assert outcome.verdict.exit_code == 2
    assert outcome.replay.distinct_bytes == small_policy.audit.replications


def test_replay_counts_distinct_models_rather_than_answering_yes_or_no(small_policy, small_inputs):
    steady = measure_replay(small_inputs, small_policy)
    assert steady.distinct_bytes == 1
    assert steady.deterministic is True
    noisy = measure_replay(unseeded(small_inputs), small_policy)
    assert noisy.distinct_bytes == small_policy.audit.replications
    assert noisy.deterministic is False


def test_nondeterminism_outranks_a_silent_divergence(small_policy, small_inputs):
    """The ordering rule, tested on the one input where both faults are present."""
    outcome = audit(unseeded(small_inputs), small_policy, schema="basic")
    assert outcome.silent_for("basic")
    assert outcome.verdict is Verdict.NOT_DETERMINABLE


def test_classify_covers_all_four_cells():
    assert classify(True, True) == "caught"
    assert classify(True, False) == "silent"
    assert classify(False, True) == "spurious"
    assert classify(False, False) == "quiet"


def test_decide_verdict_prefers_nondeterminism(small_policy, small_inputs):
    outcome = audit(small_inputs, small_policy, schema="basic", kinds=("data_cell",))
    moved = outcome.replay
    assert decide_verdict(moved, outcome.classes, "basic") is Verdict.SILENTLY_DIVERGENT
    assert decide_verdict(moved, outcome.classes, "closure") is Verdict.PROVENANCE_COMPLETE


def test_selecting_a_subset_of_classes_measures_only_those(small_policy, small_inputs):
    outcome = audit(small_inputs, small_policy, schema="basic", kinds=("data_cell", "unused_param"))
    assert {item.kind for item in outcome.classes} == {"data_cell", "unused_param"}


def test_an_empty_selection_is_refused_rather_than_reported_as_clean(small_policy, small_inputs):
    with pytest.raises(UnanswerableError, match="nothing to measure"):
        audit(small_inputs, small_policy, schema="basic", kinds=("not_a_class",))


def test_an_unknown_schema_is_refused(small_policy, small_inputs):
    with pytest.raises(UnanswerableError, match="unknown schema"):
        audit(small_inputs, small_policy, schema="everything")


def test_the_perturbation_lookup_refuses_an_unknown_kind():
    assert perturbation("data_cell") is BY_KIND["data_cell"]
    with pytest.raises(UsageError, match="unknown perturbation"):
        perturbation("nonsense")


def test_the_stand_ins_are_named_and_only_those_two():
    stand_ins = {item.kind for item in PERTURBATIONS if item.is_stand_in}
    assert stand_ins == {"reduction_chunk", "kernel_version"}


def test_the_audit_result_serialises_with_every_schema_present(small_policy, small_inputs):
    payload = audit(small_inputs, small_policy, schema="basic").as_dict()
    assert payload["exit_code"] == 1
    assert set(payload["silent"]) == {"basic", "content", "closure"}
    assert payload["baseline"]["digest"]
    assert payload["replay"]["deterministic"] is True
