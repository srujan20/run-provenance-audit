"""The policy refusals, the CLI exit codes, and the reports.

The policy tests are the ones worth reading. Each refusal exists because the
configuration it rejects produces a result that looks like a finding and is a
statement about the configuration.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from runprov.audit import audit
from runprov.cli import main
from runprov.config import DEFAULT_POLICY_PATH, load_policy, policy_from_mapping
from runprov.errors import PolicyError
from runprov.report import html_report, json_report, text_report

REPO = Path(__file__).resolve().parents[1]
POLICY_PATH = DEFAULT_POLICY_PATH


def write_policy(tmp_path, raw) -> str:
    path = tmp_path / "policy.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return str(path)


def test_the_shipped_policy_loads(shipped_policy):
    assert shipped_policy.dataset.rows > shipped_policy.run.batch_size
    assert shipped_policy.resolution_floor == 1.0 / shipped_policy.audit.replications


def test_one_replication_is_refused(raw_policy):
    """A determinism check needs two runs, and with one it reports every run clean."""
    broken = copy.deepcopy(raw_policy)
    broken["audit"]["replications"] = 1
    with pytest.raises(PolicyError, match="at least 2"):
        policy_from_mapping(broken)


def test_a_precision_at_float64_round_trip_is_refused(raw_policy):
    broken = copy.deepcopy(raw_policy)
    broken["artefact"]["significant_digits"] = 17
    with pytest.raises(PolicyError, match="round trips"):
        policy_from_mapping(broken)


def test_a_batch_size_at_or_above_the_row_count_is_refused(raw_policy):
    """The refusal that stops a class being reported harmless for the wrong reason."""
    broken = copy.deepcopy(raw_policy)
    broken["run"]["batch_size"] = broken["dataset"]["rows"]
    with pytest.raises(PolicyError, match="clamps the batch"):
        policy_from_mapping(broken)


def test_one_hash_seed_is_refused(raw_policy):
    broken = copy.deepcopy(raw_policy)
    broken["audit"]["hash_seeds"] = ["0", "0"]
    with pytest.raises(PolicyError, match="two distinct"):
        policy_from_mapping(broken)


def test_other_impossible_values_are_refused(raw_policy):
    for path, value, message in (
        (("dataset", "rows"), 1, "at least two rows"),
        (("dataset", "label_noise"), 0.8, "outside"),
        (("run", "features"), [], "no features"),
        (("run", "epochs"), 0, "at least one epoch"),
        (("run", "learning_rate"), 0.0, "at least one epoch"),
        (("artefact", "significant_digits"), 0, "at least one significant"),
        (("artefact", "precision_claim"), "approximately", "unknown precision claim"),
    ):
        broken = copy.deepcopy(raw_policy)
        broken[path[0]][path[1]] = value
        with pytest.raises(PolicyError, match=message):
            policy_from_mapping(broken)


def test_a_missing_key_names_the_key(raw_policy):
    broken = copy.deepcopy(raw_policy)
    del broken["artefact"]["precision_claim"]
    with pytest.raises(PolicyError, match="precision_claim"):
        policy_from_mapping(broken)


def test_a_wrongly_typed_key_names_the_type(raw_policy):
    broken = copy.deepcopy(raw_policy)
    broken["run"]["epochs"] = "twelve"
    with pytest.raises(PolicyError, match="must be int"):
        policy_from_mapping(broken)


def test_a_missing_section_is_refused(raw_policy):
    broken = copy.deepcopy(raw_policy)
    del broken["audit"]
    with pytest.raises(PolicyError, match="audit"):
        policy_from_mapping(broken)


def test_a_missing_file_and_bad_yaml_are_refused(tmp_path):
    with pytest.raises(PolicyError, match="not found"):
        load_policy(tmp_path / "absent.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("dataset: [unclosed\n", encoding="utf-8")
    with pytest.raises(PolicyError, match="not valid YAML"):
        load_policy(bad)
    scalar = tmp_path / "scalar.yaml"
    scalar.write_text("just a string\n", encoding="utf-8")
    with pytest.raises(PolicyError, match="mapping at the top level"):
        load_policy(scalar)


def test_the_policy_source_is_named_relative_to_the_repository(tmp_path, raw_policy):
    """A report ends up in a committed screenshot, so the path in it matters."""
    assert load_policy(POLICY_PATH).source == "configs/policy.yaml"
    outside = tmp_path / "elsewhere.yaml"
    outside.write_text(yaml.safe_dump(raw_policy), encoding="utf-8")
    assert load_policy(outside).source == str(outside.resolve())


def test_the_plan_command_lists_every_class(capsys):
    assert main(["plan", "--policy", str(POLICY_PATH)]) == 0
    printed = capsys.readouterr().out
    assert "classes of change perturbed, 11 of them" in printed
    assert "mechanism reproduced rather than the mechanism itself" in printed


def test_the_record_command_prints_a_digest_per_schema(capsys):
    assert main(["record", "--policy", str(POLICY_PATH), "--fields"]) == 0
    printed = capsys.readouterr().out
    for schema in ("basic", "content", "closure"):
        assert schema in printed
    assert "code_meaning" in printed


def test_the_audit_command_returns_one_for_the_shipped_record(capsys, tmp_path, raw_policy):
    small = copy.deepcopy(raw_policy)
    small["dataset"]["rows"] = 300
    small["run"]["epochs"] = 2
    small["run"]["batch_size"] = 32
    small["audit"]["replications"] = 2
    code = main(["audit", "--policy", write_policy(tmp_path, small), "--schema", "basic"])
    capsys.readouterr()
    assert code == 1


def test_the_audit_command_returns_zero_for_the_closure_record(capsys, tmp_path, raw_policy):
    small = copy.deepcopy(raw_policy)
    small["dataset"]["rows"] = 300
    small["run"]["epochs"] = 2
    small["run"]["batch_size"] = 32
    small["audit"]["replications"] = 2
    code = main(["audit", "--policy", write_policy(tmp_path, small), "--schema", "closure"])
    capsys.readouterr()
    assert code == 0


def test_the_audit_command_returns_two_for_an_unseeded_run(capsys, tmp_path, raw_policy):
    small = copy.deepcopy(raw_policy)
    small["dataset"]["rows"] = 300
    small["run"]["epochs"] = 2
    small["run"]["batch_size"] = 32
    small["audit"]["replications"] = 2
    code = main(
        [
            "audit",
            "--policy",
            write_policy(tmp_path, small),
            "--schema",
            "closure",
            "--nondeterministic",
            "--kinds",
            "data_cell",
        ]
    )
    capsys.readouterr()
    assert code == 2


def test_the_audit_command_writes_html_and_json(capsys, tmp_path, raw_policy):
    small = copy.deepcopy(raw_policy)
    small["dataset"]["rows"] = 300
    small["run"]["epochs"] = 2
    small["run"]["batch_size"] = 32
    small["audit"]["replications"] = 2
    html_path = tmp_path / "report.html"
    json_path = tmp_path / "report.json"
    main(
        [
            "audit",
            "--policy",
            write_policy(tmp_path, small),
            "--kinds",
            "data_cell",
            "--html",
            str(html_path),
            "--json",
            str(json_path),
        ]
    )
    capsys.readouterr()
    assert "<!doctype html>" in html_path.read_text(encoding="utf-8")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["policy_source"].endswith("policy.yaml")


def test_a_bad_policy_exits_four(capsys, tmp_path, raw_policy):
    broken = copy.deepcopy(raw_policy)
    broken["audit"]["replications"] = 1
    assert main(["audit", "--policy", write_policy(tmp_path, broken)]) == 4
    assert "usage:" in capsys.readouterr().err


def test_an_unanswerable_question_exits_three(capsys, tmp_path, raw_policy, monkeypatch):
    """A schema the audit cannot grade is a question rather than a mistake."""
    import runprov.cli as cli

    monkeypatch.setattr(cli, "SCHEMAS", ("basic", "content", "closure", "imaginary"))
    small = copy.deepcopy(raw_policy)
    small["dataset"]["rows"] = 300
    small["run"]["batch_size"] = 32
    small["audit"]["replications"] = 2
    assert main(["audit", "--policy", write_policy(tmp_path, small), "--schema", "imaginary"]) == 3
    assert "cannot answer:" in capsys.readouterr().err


def test_the_module_entry_point_runs(tmp_path):
    completed = subprocess.run(
        [sys.executable, "-m", "runprov", "--version"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0
    assert "runprov" in completed.stdout


def test_the_reports_lead_with_the_silent_column(small_policy, small_inputs):
    result = audit(small_inputs, small_policy, schema="basic", kinds=("data_cell",))
    text = text_report(result, small_policy)
    assert text.index("silent") < text.index("caught")
    assert "configs/policy.yaml" in text

    page = html_report(result, small_policy)
    assert "not-an" not in page
    assert 'id="replay"' in page and 'id="classes"' in page and 'id="counts"' in page
    assert "configs/policy.yaml" in page

    payload = json.loads(json_report(result, small_policy))
    assert payload["verdict"] == result.verdict.value


def test_every_verdict_has_a_badge_colour_and_a_sentence():
    from runprov.audit import Verdict
    from runprov.report import BADGE_COLOURS, VERDICT_SENTENCE

    for verdict in Verdict:
        assert verdict in BADGE_COLOURS
        assert verdict in VERDICT_SENTENCE


def test_an_integer_is_accepted_where_a_float_is_required(raw_policy):
    """YAML writes 0 rather than 0.0, and a policy that refused it would be hostile."""
    relaxed = copy.deepcopy(raw_policy)
    relaxed["dataset"]["label_noise"] = 0
    relaxed["run"]["l2"] = 0
    policy = policy_from_mapping(relaxed)
    assert policy.dataset.label_noise == 0.0
    assert isinstance(policy.run.l2, float)


def test_a_boolean_is_not_accepted_where_a_number_is_required(raw_policy):
    """True is an int in Python, and a policy that took it would be a silent bug."""
    broken = copy.deepcopy(raw_policy)
    broken["run"]["epochs"] = True
    with pytest.raises(PolicyError, match="must be int"):
        policy_from_mapping(broken)


def test_build_inputs_reads_only_the_variables_the_run_uses(monkeypatch, shipped_policy):
    """A record carrying every variable on the machine invents its own noise."""
    from runprov.inputs import build_inputs

    monkeypatch.setenv("RUNPROV_BATCH_SIZE", "16")
    monkeypatch.setenv("SOME_UNRELATED_VARIABLE", "hello")
    inputs = build_inputs(shipped_policy)
    assert inputs.environ == {"RUNPROV_BATCH_SIZE": "16"}
