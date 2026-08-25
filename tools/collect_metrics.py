"""Re-measure every published figure and write docs/metrics.json.

Nothing in this file types a number. It runs the test suite, reads the machine
readable reports it produces, runs all five experiments, reads their JSON and the
benchmark's, and computes the derived values. `tools/check_numbers.py` then
verifies that the documents quote exactly these values.

Three details worth keeping.

The test count and the coverage percentage come from --junitxml and a JSON
coverage report rather than from parsing a progress line, because a parsed
progress line quietly becomes whatever the last run happened to print.

Every anchor phrase is checked for containing a placeholder, because an anchor
without one matches whatever the document says regardless of the value, which is
a guard that cannot fail.

The benchmark table is read from a committed file rather than re-measured. A
duration measured on a GitHub runner is a different measurement from one measured
on the machine the README describes, so re-timing in CI would fail the check for
the honest reason that the hardware changed.

Usage:
    python tools/collect_metrics.py [--skip-tests] [--skip-experiments]
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs"
EXPERIMENTS = DOCS / "experiments"
REPORTS = REPO / "reports"

EXPERIMENT_SCRIPTS = (
    "exp01_do_the_changes_reach_the_model.py",
    "exp02_what_each_record_can_see.py",
    "exp03_the_seed_nobody_records.py",
    "exp04_the_precision_the_claim_is_made_at.py",
    "exp05_which_field_is_doing_the_work.py",
)

# The exact wording a document must use with the value substituted in. Anchors are
# alternatives: one match is enough, because the same figure reads differently in
# a table and in a paragraph. Each anchor names the number plus two or three
# words, never a whole clause. The checker collapses whitespace before matching,
# so an anchor no longer has to be lucky about where a markdown line happened to
# break.
ANCHORS: dict[str, list[str]] = {
    "tests_total": ["{} tests"],
    "coverage_line_pct": ["{} percent line coverage", "{}% line coverage"],
    "classes": ["{} classes of change"],
    "classes_that_move": ["{} of them move the model"],
    "classes_that_move_nothing": ["{} move nothing"],
    "corpora": ["{} corpora"],
    "rows": ["{} rows of training data"],
    "features": ["{} features"],
    "replications": ["{} replications"],
    "basic_caught": ["catches {} of the eight"],
    "basic_silent": ["silent on {} of them"],
    "basic_spurious": ["fires on {} where nothing"],
    "content_caught": ["hashing the data catches {}"],
    "content_silent": ["still silent on {}"],
    "closure_caught": ["closure record catches {}"],
    "closure_silent": ["silent on {}, and"],
    "closure_spurious": ["fires spuriously on {}"],
    "basic_catch_rate": ["a catch rate of {}"],
    "content_catch_rate": ["rises to {} once"],
    "closure_catch_rate": ["reaches {} and"],
    "closure_catch_rate_low": ["interval still reaches down to {}"],
    "cells_identical_across_corpora": ["identical on all {} corpora"],
    "unseeded_distinct_models": ["produced {} different models"],
    "unseeded_record_identical": ["record identical {} of the time"],
    "smallest_real_distance": ["moves the weights by {}"],
    "stand_in_band": ["move them by a distance {}"],
    "hash_seeds": ["{} fresh interpreters"],
    "distinct_orders": ["{} different column orders"],
    "distinct_models_hash_seed": ["{} different models"],
    "distinct_models_sorted": ["one line brings that to {}"],
    "hash_seed_loss_spread": ["losses differ by {}"],
    "hash_seed_coefficient_gap": ["worst coefficient by {}"],
    "digits_swept": ["{} precisions"],
    "classes_visible_by_bytes": ["{} classes are visible"],
    "classes_visible_at_three": ["{} are visible at three"],
    "classes_hidden_below_nine": ["hides {} of them"],
    "coarsest_precision_note": ["up to {} significant figures"],
    "closure_fields": ["{} fields"],
    "minimum_cover_size": ["{} of them are enough"],
    "top_field_catches": ["catches {} classes on its own"],
    "fields_that_catch_nothing": ["{} of the closure fields never"],
    "bench_repeats": ["{} timed repeats"],
    "bench_python": ["Python {}"],
    "bench_smallest_rows": ["from {} rows"],
    "bench_largest_rows": ["out to {} rows"],
    "bench_run_large_ms": ["one run takes {} ms"],
    "bench_audit_large_ms": ["the audit takes {} ms"],
    "bench_ratio_small": ["{} training runs at the smallest"],
    "bench_ratio_large": ["falls to {} at the largest"],
    "bench_record_large_ms": ["records cost {} ms"],
    "bench_fixed_ms": ["a fixed {} ms"],
    "demo_seconds_about": ["about {} seconds"],
}

CELL_ANCHOR = ["| {} |"]


def run(command: list[str], *, cwd: Path = REPO) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False)


def run_tests() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    completed = run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--junitxml=reports/junit.xml",
            "--cov=runprov",
            "--cov-report=json:reports/coverage.json",
        ]
    )
    if completed.returncode != 0:
        print(completed.stdout[-4000:], file=sys.stderr)
        raise SystemExit("the test run failed, so there are no figures to publish")


def read_test_reports() -> tuple[int, float]:
    import xml.etree.ElementTree as ElementTree

    junit = REPORTS / "junit.xml"
    coverage = REPORTS / "coverage.json"
    for path in (junit, coverage):
        if not path.is_file():
            raise SystemExit(f"{path.relative_to(REPO)} is missing. Run: make test")
    root = ElementTree.parse(junit).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    total = int(suite.get("tests", 0)) - int(suite.get("skipped", 0))
    percent = json.loads(coverage.read_text(encoding="utf-8"))["totals"]["percent_covered"]
    return total, round(percent, 1)


def run_experiments() -> None:
    for script in EXPERIMENT_SCRIPTS:
        completed = run([sys.executable, f"experiments/{script}"])
        if completed.returncode != 0:
            print(completed.stdout[-2000:], file=sys.stderr)
            print(completed.stderr[-2000:], file=sys.stderr)
            raise SystemExit(f"{script} failed")


def load(name: str) -> dict:
    path = EXPERIMENTS / f"{name}.json"
    if not path.is_file():
        raise SystemExit(f"{path.relative_to(REPO)} is missing. Run: make experiments")
    return json.loads(path.read_text(encoding="utf-8"))


def load_demo_seconds() -> int:
    """How long the finished video runs, rounded up to the next five seconds.

    In the README's own heading, so the number a reader is promised comes from
    the file rather than from a guess. The video's own duration rather than the
    sum of the command timings, which the first version used and which is much
    shorter: the player types each command and holds on its output, so the
    commands took two and a half seconds and the video ran for fourteen.

    Rounded up to five rather than to the second, because the exact figure moves
    between two recordings of the same commands, and a document that has to be
    edited every time a runner is half a second busier trains its author to stop
    reading the check.
    """
    path = DOCS / "video" / "manifest.json"
    if not path.is_file():
        raise SystemExit(
            f"{path.relative_to(REPO)} is missing, so the demo length cannot be "
            "checked. Run: make evidence"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    seconds = payload.get("video_seconds")
    if seconds is None:
        raise SystemExit(
            f"{path.relative_to(REPO)} carries no video duration, so the README "
            "heading cannot be checked. Re-run: make evidence"
        )
    return 5 * math.ceil(seconds / 5)


def load_bench() -> dict:
    path = REPO / "benchmark/results/audit_latency.json"
    if not path.is_file():
        raise SystemExit(
            f"{path.relative_to(REPO)} is missing, so the cost table cannot be "
            "checked. Run: make bench"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def two(value: float) -> float:
    return round(float(value), 2)


def three(value: float) -> float:
    return round(float(value), 3)


def four(value: float) -> float:
    return round(float(value), 4)


def ms(value: float) -> float:
    """A duration rounded for prose: one decimal above a millisecond, three below."""
    return round(value, 1) if value >= 1.0 else round(value, 3)


def _one(values: list[str]) -> str:
    """The single value a list is supposed to contain, or a refusal."""
    unique = sorted(set(values))
    if len(unique) != 1:
        raise SystemExit(
            f"expected one value and got {unique}. The stand in classes are meant to "
            "land in the same magnitude band, and a document that quoted one of two "
            "would be quoting whichever came first"
        )
    return unique[0]


def scientific(value: float, digits: int = 2) -> str:
    """A magnitude rendered the way prose quotes it, as a string.

    A string rather than a float, because 1.07e-16 in prose and 1.065e-16 in JSON
    are the same measurement and only one of them is quotable. Rendering it once
    here means the document and the checker agree about which one.
    """
    return f"{value:.{digits}e}"


def build_metrics(*, skip_tests: bool, skip_experiments: bool) -> dict[str, object]:
    if not skip_tests:
        run_tests()
    tests_total, coverage = read_test_reports()
    if not skip_experiments:
        run_experiments()

    exp01 = load("exp01-do-the-changes-reach-the-model")
    exp02 = load("exp02-what-each-record-can-see")
    exp03 = load("exp03-the-seed-nobody-records")
    exp04 = load("exp04-the-precision-the-claim-is-made-at")
    exp05 = load("exp05-which-field-is-doing-the-work")
    bench = load_bench()

    per_seed = exp02["cells_per_seed"]
    moved = exp02["classes_that_moved_the_model"]
    still = exp02["classes"] - moved

    metrics: dict[str, object] = {
        "tests_total": tests_total,
        "coverage_line_pct": coverage,
        "classes": exp02["classes"],
        "classes_that_move": moved,
        "classes_that_move_nothing": still,
        "corpora": exp02["seeds"],
        "rows": exp01["rows_per_corpus"],
        "features": exp03["features"],
        "replications": exp01["replications"],
        "basic_caught": per_seed["basic"]["caught"],
        "basic_silent": per_seed["basic"]["silent"],
        "basic_spurious": per_seed["basic"]["spurious"],
        "content_caught": per_seed["content"]["caught"],
        "content_silent": per_seed["content"]["silent"],
        "closure_caught": per_seed["closure"]["caught"],
        "closure_silent": per_seed["closure"]["silent"],
        "closure_spurious": per_seed["closure"]["spurious"],
        "basic_catch_rate": four(exp02["caught_of_moved"]["basic"]["value"]),
        "content_catch_rate": four(exp02["caught_of_moved"]["content"]["value"]),
        "closure_catch_rate": four(exp02["caught_of_moved"]["closure"]["value"]),
        "closure_catch_rate_low": three(exp02["caught_of_moved"]["closure"]["low"]),
        "cells_identical_across_corpora": exp02["seeds"],
        "unseeded_distinct_models": int(exp01["unseeded_distinct_models"]["min"]),
        "unseeded_record_identical": four(exp02["unseeded_record_identical"]["value"]),
        "smallest_real_distance": scientific(exp01["smallest_real_distance"]),
        # A band rather than a value. A last bit distance is a property of one
        # summation order on one build of numpy on one architecture, so quoting
        # it exactly is a receipts check that fails on another machine for an
        # honest reason. Both stand in classes land in the same band, and this
        # asserts that they do rather than picking one of them.
        "stand_in_band": _one(exp01["stand_in_band"]),
        "hash_seeds": len(exp03["hash_seeds"]),
        "distinct_orders": exp03["distinct_orders_as_written"],
        "distinct_models_hash_seed": exp03["distinct_models_as_written"],
        "distinct_models_sorted": exp03["distinct_models_sorted"],
        "hash_seed_loss_spread": scientific(exp03["loss_spread_as_written"]),
        "hash_seed_coefficient_gap": scientific(exp03["coefficient_gap_as_written"]),
        "digits_swept": len(exp04["digits_swept"]),
        "classes_visible_by_bytes": exp04["classes_that_move_by_bytes"],
        "classes_visible_at_three": exp04["classes_that_move_at_three_figures"],
        "classes_hidden_below_nine": len(exp04["classes_hidden_below_nine_figures"]),
        "coarsest_precision_note": max(exp04["digits_swept"]),
        "closure_fields": len(exp05["closure_fields_declared"]),
        "minimum_cover_size": exp05["minimum_cover_size"],
        "top_field_catches": exp05["field_rank"][0]["catches"],
        "fields_that_catch_nothing": len(exp05["fields_that_catch_nothing"]),
    }

    small, large = bench["rows"][0], bench["rows"][-1]
    metrics["bench_repeats"] = bench["repeats"]
    metrics["bench_python"] = bench["hardware"]["python"]
    metrics["bench_smallest_rows"] = small["rows"]
    metrics["bench_largest_rows"] = large["rows"]
    metrics["bench_run_large_ms"] = ms(large["run_p50_ms"])
    metrics["bench_audit_large_ms"] = ms(large["audit_p50_ms"])
    metrics["bench_record_large_ms"] = ms(large["record_p50_ms"])
    metrics["bench_ratio_small"] = two(small["audit_over_run"])
    metrics["bench_ratio_large"] = two(large["audit_over_run"])
    metrics["bench_fixed_ms"] = ms(bench["fixed_cost_estimate_ms"])
    metrics["demo_seconds_about"] = load_demo_seconds()

    # Table cells. Each is guarded by the weaker claim that the value appears as a
    # table cell, because an anchor that also pinned the row label would need the
    # README to be generated rather than written.
    for kind, cells in exp02["per_class"].items():
        for schema, cell in cells.items():
            metrics[f"cell_class_{kind}_{schema}"] = cell
    for row in exp01["classes"]:
        metrics[f"cell_dist_{row['kind']}"] = row["band"]
    for row in exp04["rows"]:
        key = row["significant_digits"]
        metrics[f"cell_prec_{key}_moved"] = row["classes_that_moved"]
        metrics[f"cell_prec_{key}_silent"] = row["cells"]["basic"]["silent"]
    for row in exp05["field_rank"]:
        metrics[f"cell_field_{row['field']}_catches"] = row["catches"]
        metrics[f"cell_field_{row['field']}_fires"] = row["fires_on_still"]
    for row in bench["rows"]:
        key = row["rows"]
        metrics[f"cell_bench_{key}_rows"] = row["rows"]
        metrics[f"cell_bench_{key}_run"] = ms(row["run_p50_ms"])
        metrics[f"cell_bench_{key}_record"] = ms(row["record_p50_ms"])
        metrics[f"cell_bench_{key}_audit"] = ms(row["audit_p50_ms"])
        metrics[f"cell_bench_{key}_ratio"] = two(row["audit_over_run"])

    for name in metrics:
        if name.startswith("cell_"):
            ANCHORS[name] = CELL_ANCHOR

    vacuous = sorted(
        name for name in metrics if any("{}" not in phrase for phrase in ANCHORS.get(name, ["{}"]))
    )
    if vacuous:
        raise SystemExit(
            "every anchor phrase must contain a placeholder, otherwise it matches any "
            "value. Offending metrics: " + ", ".join(vacuous)
        )

    missing_anchors = sorted(set(metrics) - set(ANCHORS))
    if missing_anchors:
        raise SystemExit(
            "every metric needs at least one anchor phrase, missing for: "
            + ", ".join(missing_anchors)
        )
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--skip-experiments", action="store_true")
    args = parser.parse_args(argv)

    metrics = build_metrics(skip_tests=args.skip_tests, skip_experiments=args.skip_experiments)
    payload = {
        "metrics": metrics,
        "anchors": {name: ANCHORS[name] for name in metrics},
        "checked_documents": [
            "README.md",
            "docs/defense-guide.md",
            "docs/adr/ADR-001-perturb-the-run-rather-than-read-the-record.md",
            "docs/adr/ADR-002-two-digests-because-reproducible-is-two-claims.md",
            "docs/adr/ADR-003-hash-what-the-code-means-not-what-it-says.md",
            "docs/adr/ADR-004-not-determinable-outranks-silently-divergent.md",
            "docs/adr/ADR-005-the-hash-seed-class-launches-an-interpreter.md",
        ],
        "note": "every value here is produced by running the suite and the five experiments",
    }
    destination = DOCS / "metrics.json"
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {destination.relative_to(REPO)} with {len(metrics)} metrics")
    for name, value in metrics.items():
        if not name.startswith("cell_"):
            print(f"  {name:<34} {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
