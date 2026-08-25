"""The three record schemas, and the semantic code hash that separates two of them.

The semantic hash is the part worth testing hardest, because it makes a claim
that is easy to get subtly wrong: that it moves for a change in meaning and holds
for a change in presentation. Both halves are asserted, and the second half is
the one a naive implementation fails, since including position attributes makes
inserting a comment move the hash.
"""

from __future__ import annotations

import pytest

from runprov.errors import UsageError
from runprov.provenance import (
    SCHEMAS,
    Record,
    artefact_moved,
    read_sources,
    semantic_code_hash,
    source_hash,
)
from runprov.training import Runtime, train

ORIGINAL = '''
"""A module docstring."""

THRESHOLD = 0.5


def decide(value):
    """Return whether the value clears the threshold."""
    return value > THRESHOLD
'''

WITH_COMMENT = '''
"""A module docstring."""

# a comment that changes nothing
THRESHOLD = 0.5


def decide(value):
    """Return whether the value clears the threshold."""
    # another one
    return value > THRESHOLD
'''

REDOCUMENTED = '''
"""A different module docstring entirely."""

THRESHOLD = 0.5


def decide(value):
    """Say whether the value clears the threshold, in different words."""
    return value > THRESHOLD
'''

CHANGED_CONSTANT = '''
"""A module docstring."""

THRESHOLD = 0.6


def decide(value):
    """Return whether the value clears the threshold."""
    return value > THRESHOLD
'''


def test_a_comment_moves_the_commit_hash_and_not_the_meaning():
    assert source_hash({"m.py": WITH_COMMENT}) != source_hash({"m.py": ORIGINAL})
    assert semantic_code_hash({"m.py": WITH_COMMENT}) == semantic_code_hash({"m.py": ORIGINAL})


def test_a_rewritten_docstring_moves_the_commit_hash_and_not_the_meaning():
    assert source_hash({"m.py": REDOCUMENTED}) != source_hash({"m.py": ORIGINAL})
    assert semantic_code_hash({"m.py": REDOCUMENTED}) == semantic_code_hash({"m.py": ORIGINAL})


def test_a_changed_constant_moves_both():
    assert source_hash({"m.py": CHANGED_CONSTANT}) != source_hash({"m.py": ORIGINAL})
    assert semantic_code_hash({"m.py": CHANGED_CONSTANT}) != semantic_code_hash({"m.py": ORIGINAL})


def test_a_function_whose_body_was_only_a_docstring_still_parses():
    """Stripping a docstring must not leave an empty body, which is a syntax error."""
    stub = "def nothing():\n    'just a docstring'\n"
    assert semantic_code_hash({"m.py": stub})


def test_source_that_does_not_parse_is_refused_with_the_file_named():
    with_syntax_error = "def broken(:\n    pass\n"
    with pytest.raises(UsageError, match="does not parse"):
        semantic_code_hash({"m.py": with_syntax_error})


def test_reading_source_that_is_not_there_is_refused(tmp_path):
    with pytest.raises(UsageError, match="not there"):
        read_sources([tmp_path / "absent.py"])


def test_the_three_schemas_carry_what_they_claim_to(small_inputs):
    records = small_inputs.records()
    assert set(records) == set(SCHEMAS)
    assert set(records["basic"].fields) == {"commit", "data_path", "declared_params"}
    assert "data_content_hash" in records["content"].fields
    assert "commit" in records["content"].fields
    # The closure record deliberately drops the commit. It hashes the meaning of
    # the modules the run imports instead, which is what makes it immune to the
    # comment and unrelated file classes.
    assert "commit" not in records["closure"].fields
    assert {"effective_params", "runtime", "code_meaning"} <= set(records["closure"].fields)


def test_an_unknown_schema_is_refused(small_inputs):
    with pytest.raises(UsageError, match="unknown schema"):
        small_inputs.record("everything")


def test_a_record_digest_is_a_function_of_its_fields():
    first = Record(schema="basic", fields={"a": 1, "b": 2})
    second = Record(schema="basic", fields={"b": 2, "a": 1})
    assert first.digest == second.digest
    assert first.short_digest == first.digest[:12]
    assert Record(schema="basic", fields={"a": 2}).digest != first.digest
    assert first.as_dict()["schema"] == "basic"


def test_artefact_moved_answers_at_both_precisions(small_inputs):
    base = train(small_inputs.dataset, small_inputs.config, Runtime(), {})
    chunked = train(small_inputs.dataset, small_inputs.config, Runtime(chunk=8), {})
    moved = artefact_moved(base, chunked, 9)
    assert moved["bytes"] is True
    assert moved["rounded"] is False
    assert artefact_moved(base, base, 9) == {"bytes": False, "rounded": False}


def test_the_tracker_payload_leads_with_the_silent_count(small_policy, small_inputs):
    """The export's shape, which is the part of the integration worth testing.

    The client call is not tested and cannot usefully be: it would be a test of
    somebody's tracking server. What a reader would want to check is that the
    number a team should alert on has a name they can find in a run listing, and
    that is decided here.
    """
    from runprov.audit import audit
    from runprov.trackers import as_tracker_payload

    result = audit(small_inputs, small_policy, schema="basic")
    payload = as_tracker_payload(result)
    assert payload["params"]["runprov.verdict"] == "silently-divergent"
    assert payload["metrics"]["runprov.basic.silent_classes"] == 7.0
    assert payload["metrics"]["runprov.closure.silent_classes"] == 0.0
    assert payload["metrics"]["runprov.deterministic"] == 1.0
    assert "config_default" in payload["params"]["runprov.basic.silent"]
    assert payload["params"]["runprov.closure.silent"] == "none"


def test_the_tracker_export_refuses_clearly_when_the_extra_is_absent():
    from runprov.errors import TrackerUnavailable
    from runprov.trackers import export, tracker_available

    if tracker_available():
        pytest.skip("mlflow is installed, so the refusal path cannot be exercised")
    with pytest.raises(TrackerUnavailable, match="trackers extra"):
        export(None)


class _StubRun:
    class info:
        run_id = "stub-run-0001"

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _StubMlflow:
    """Enough of an mlflow client to check the seam, and nothing more.

    A test that needed a real tracking server would be a test of somebody's
    server and would fail in the environment this repository promises to run in.
    What is testable is that the export calls the client with the payload the
    pure function built, and that is the part `trackers.py` is responsible for.
    """

    def __init__(self):
        self.params = None
        self.metrics = None
        self.run_id = None

    def start_run(self, run_id=None):
        self.run_id = run_id
        return _StubRun()

    def log_params(self, params):
        self.params = params

    def log_metrics(self, metrics):
        self.metrics = metrics


def test_the_export_sends_the_payload_the_pure_function_built(
    monkeypatch, small_policy, small_inputs
):
    import sys

    from runprov.audit import audit
    from runprov.trackers import as_tracker_payload, export, tracker_available

    stub = _StubMlflow()
    monkeypatch.setitem(sys.modules, "mlflow", stub)
    assert tracker_available() is True

    result = audit(small_inputs, small_policy, schema="basic", kinds=("data_cell",))
    assert export(result, run_id="stub-run-0001") == "stub-run-0001"
    expected = as_tracker_payload(result)
    assert stub.params == expected["params"]
    assert stub.metrics == expected["metrics"]
