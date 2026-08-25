"""Grade the three record schemas against the classes of change, over several corpora.

The number this experiment produces is the one the repository leads with: how
many of the classes that moved the model also moved the record. It is a share of
a small enumerated set rather than a population rate, so it is published with the
denominator and a Wilson interval and is never described as a probability.

Three schemas, from the one a tracker gives you out of the box to the one that
closes over everything perturbable here. The middle one is the change most teams
make first when reproducibility bites them, which is why it is measured rather
than skipped: hashing the data is the right move and it fixes two of the seven
misses.

The spurious column is measured with the same care as the silent one. A record
that fires when nothing happened is the failure that gets provenance checks
switched off, and a report that only counted misses would recommend the noisiest
possible schema.

The third verdict is exercised here too, because it is the one that no schema
earns its way out of: the same run with an unseeded initialisation produces a
different model every time under a byte identical closure record.

Usage:
    python experiments/exp02_what_each_record_can_see.py [--seeds N]
"""

from __future__ import annotations

import argparse

from _shared import banner, policy, rate_dict, with_dataset_seed, write

from runprov.audit import CELLS, audit
from runprov.inputs import build_inputs
from runprov.perturb import unseeded
from runprov.provenance import SCHEMAS

NAME = "exp02-what-each-record-can-see"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=4)
    args = parser.parse_args(argv)

    settings = policy()
    banner(f"{len(SCHEMAS)} schemas over {args.seeds} corpora")

    totals = {schema: dict.fromkeys(CELLS, 0) for schema in SCHEMAS}
    per_class = {}
    verdicts = {schema: {} for schema in SCHEMAS}
    unseeded_verdicts = {}
    unseeded_record_identical = 0
    classes_that_moved = 0
    stable = True

    for index in range(args.seeds):
        seeded = with_dataset_seed(settings, settings.dataset.seed + index)
        inputs = build_inputs(seeded, environ={})
        result = audit(inputs, seeded, schema="basic")
        classes_that_moved = sum(1 for item in result.classes if item.moved_under(result.claim))
        for schema in SCHEMAS:
            for cell in CELLS:
                totals[schema][cell] += result.schema_counts[schema][cell]
            verdict = audit(inputs, seeded, schema=schema).verdict.value
            verdicts[schema][verdict] = verdicts[schema].get(verdict, 0) + 1

        cells = {
            item.kind: {schema: item.cell[schema] for schema in SCHEMAS} for item in result.classes
        }
        if index == 0:
            per_class = cells
        elif per_class != cells:
            stable = False

        # The third verdict, on the most complete record available.
        noisy = unseeded(inputs)
        if noisy.record("closure").digest == inputs.record("closure").digest:
            unseeded_record_identical += 1
        value = audit(noisy, seeded, schema="closure", kinds=("data_cell",)).verdict.value
        unseeded_verdicts[value] = unseeded_verdicts.get(value, 0) + 1

    per_seed = {
        schema: {cell: totals[schema][cell] // args.seeds for cell in CELLS} for schema in SCHEMAS
    }
    payload = {
        "seeds": args.seeds,
        "classes": len(per_class),
        "classes_that_moved_the_model": classes_that_moved,
        "cells_per_seed": per_seed,
        "cells_total": {schema: dict(totals[schema]) for schema in SCHEMAS},
        "caught_of_moved": {
            schema: rate_dict(per_seed[schema]["caught"], classes_that_moved) for schema in SCHEMAS
        },
        "silent_of_moved": {
            schema: rate_dict(per_seed[schema]["silent"], classes_that_moved) for schema in SCHEMAS
        },
        "spurious_of_still": {
            schema: rate_dict(per_seed[schema]["spurious"], len(per_class) - classes_that_moved)
            for schema in SCHEMAS
        },
        "per_class": per_class,
        "identical_across_corpora": stable,
        "verdicts": verdicts,
        "unseeded_verdicts": unseeded_verdicts,
        "unseeded_record_identical": rate_dict(unseeded_record_identical, args.seeds),
    }
    write(NAME, payload)

    print()
    print(f"  {'schema':<10}{'silent':>8}{'caught':>8}{'spurious':>10}{'quiet':>7}{'catches':>10}")
    for schema in SCHEMAS:
        counts = per_seed[schema]
        print(
            f"  {schema:<10}{counts['silent']:>8}{counts['caught']:>8}"
            f"{counts['spurious']:>10}{counts['quiet']:>7}"
            f"{payload['caught_of_moved'][schema]['value']:>10.4f}"
        )
    print()
    print(f"  {classes_that_moved} of {len(per_class)} classes moved the model")
    print(f"  identical across all {args.seeds} corpora: {stable}")
    print(f"  unseeded run, closure schema: {unseeded_verdicts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
