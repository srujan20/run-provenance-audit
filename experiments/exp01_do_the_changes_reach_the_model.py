"""Check that every class of change actually reaches the weights, and by how much.

This experiment exists to stop the rest of the repository resting on an
assumption. Every claim of the form "the record missed this" only means anything
if the change it missed did something, so before grading any record, each class is
applied and the distance between the two models is measured directly.

Two quantities per class. Whether the model moved at all, which is a hash
comparison and therefore exact. And how far it moved, as the relative Euclidean
distance between the weight vectors, which is what separates a change a consumer
would notice from one that lives in the last bits.

The distance is published as a band rather than as a bare number, and the reason
is a reproducibility failure in this experiment itself. A last bit distance is a
property of a particular summation order on a particular build of numpy on a
particular architecture, so quoting 1.07e-16 in a document and re-measuring it on
another machine is a receipts check that fails for an honest reason. Above a
threshold the value is quoted to two significant figures, which is stable; at or
below it the band says so and nothing more, which is the whole claim anyway.

That second number is the one worth reading. Two of the classes here are stand
ins for a thread count and a library bump, and their whole character is that they
move the model by about one part in ten to the fifteenth: real, exact, and far
below anything downstream can see. Reporting them beside a changed data cell
without the magnitude would invite a reader to treat them as the same finding.

Run across several dataset seeds, because a class that moved the model on one
corpus and not another would be a fact about that corpus.

Usage:
    python experiments/exp01_do_the_changes_reach_the_model.py [--seeds N]
"""

from __future__ import annotations

import argparse

import numpy as np
from _shared import banner, policy, rate_dict, summary, with_dataset_seed, write

from runprov.audit import measure_replay
from runprov.inputs import build_inputs
from runprov.perturb import PERTURBATIONS, unseeded
from runprov.training import train

NAME = "exp01-do-the-changes-reach-the-model"

# Below this, a distance is a last bit quantity and its exact value is a property
# of one machine. Above it, the value is stable and worth quoting.
LAST_BIT_THRESHOLD = 1e-15


def band(value: float) -> str:
    """A distance as a claim that survives being re-measured somewhere else."""
    if value == 0.0:
        return "none"
    if value <= LAST_BIT_THRESHOLD:
        return f"below {LAST_BIT_THRESHOLD:.0e}"
    return f"{value:.2e}"


def relative_distance(first, second) -> float:
    """How far apart two weight vectors are, as a share of the first's length."""
    norm = float(np.linalg.norm(first.weights))
    if norm == 0.0:  # pragma: no cover - a zero model would be a different bug
        return float("nan")
    return float(np.linalg.norm(first.weights - second.weights) / norm)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args(argv)

    settings = policy()
    digits = settings.artefact.significant_digits
    banner(f"{len(PERTURBATIONS)} classes over {args.seeds} corpora, {settings.dataset.rows} rows")

    moved_bytes = {item.kind: 0 for item in PERTURBATIONS}
    moved_rounded = {item.kind: 0 for item in PERTURBATIONS}
    distances: dict[str, list[float]] = {item.kind: [] for item in PERTURBATIONS}
    replay_distinct = []
    unseeded_distinct = []

    for index in range(args.seeds):
        seeded = with_dataset_seed(settings, settings.dataset.seed + index)
        inputs = build_inputs(seeded, environ={})
        baseline = train(inputs.dataset, inputs.config, inputs.runtime, inputs.environ)

        replay_distinct.append(measure_replay(inputs, seeded).distinct_bytes)
        unseeded_distinct.append(measure_replay(unseeded(inputs), seeded).distinct_bytes)

        for item in PERTURBATIONS:
            if item.needs_subprocess:
                # Measured in exp03, where a fresh interpreter per seed is the
                # whole method. Skipped here rather than approximated, because an
                # approximation of it would be a different measurement wearing
                # this one's name.
                continue
            changed = item.apply(inputs)
            after = train(changed.dataset, changed.config, changed.runtime, changed.environ)
            if after.digest != baseline.digest:
                moved_bytes[item.kind] += 1
            if after.rounded_digest(digits) != baseline.rounded_digest(digits):
                moved_rounded[item.kind] += 1
            distances[item.kind].append(relative_distance(baseline, after))

    rows = []
    for item in PERTURBATIONS:
        if item.needs_subprocess:
            continue
        rows.append(
            {
                "kind": item.kind,
                "description": item.description,
                "stand_in": item.is_stand_in,
                "moved_bytes": rate_dict(moved_bytes[item.kind], args.seeds),
                "moved_rounded": rate_dict(moved_rounded[item.kind], args.seeds),
                "relative_distance": summary(distances[item.kind]),
                "band": band(summary(distances[item.kind])["median"]),
            }
        )

    payload = {
        "seeds": args.seeds,
        "rows_per_corpus": settings.dataset.rows,
        "significant_digits": digits,
        "classes": rows,
        "replay_distinct_models": summary(replay_distinct),
        "unseeded_distinct_models": summary(unseeded_distinct),
        "replications": settings.audit.replications,
        "classes_that_move_the_model": sum(1 for row in rows if row["moved_bytes"]["value"] == 1.0),
        "classes_that_move_nothing": sum(1 for row in rows if row["moved_bytes"]["value"] == 0.0),
        # Medians, matching the per class column in the table, because a maximum
        # over corpora and a median over corpora are different numbers and the
        # documents quote one of them in two places.
        "last_bit_threshold": LAST_BIT_THRESHOLD,
        "stand_in_band": sorted({row["band"] for row in rows if row["stand_in"]}),
        "smallest_real_distance": min(
            row["relative_distance"]["median"]
            for row in rows
            if not row["stand_in"] and row["moved_bytes"]["value"] == 1.0
        ),
    }
    write(NAME, payload)

    print()
    print(f"  {'class':<18}{'moved, bytes':>14}{'at 9 figures':>14}{'relative distance':>20}")
    for row in rows:
        print(
            f"  {row['kind']:<18}{row['moved_bytes']['value']:>14.4f}"
            f"{row['moved_rounded']['value']:>14.4f}{row['band']:>20}"
        )
    print()
    print(
        f"  the same run replayed {settings.audit.replications} times gives "
        f"{payload['replay_distinct_models']['max']:.0f} distinct model, and unseeded gives "
        f"{payload['unseeded_distinct_models']['min']:.0f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
