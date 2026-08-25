"""Sweep the precision the artefact comparison is made at, and watch the verdict move.

"Reproducible" is not one claim. Comparing two models byte for byte and comparing
them to the precision anything downstream can read are different questions, and a
team that says the first while measuring the second has said something they cannot
support.

This experiment makes that concrete by sweeping the number of significant figures
the comparison keeps and recomputing the whole grading at each one. Two things
move together and in opposite directions. Coarsen the comparison and fewer classes
move the model at all, so the silent count falls and the shipped record starts to
look better. Coarsen it further and the classes that matter start disappearing too,
so the audit becomes a check that nothing important changed by more than a percent.

The byte comparison is included as the strictest column. It is the one the shipped
policy uses, and this experiment is the record of why: it is the only column where
"the same model" means the same file.

Usage:
    python experiments/exp04_the_precision_the_claim_is_made_at.py
"""

from __future__ import annotations

import argparse

from _shared import banner, policy, with_precision, write

from runprov.audit import audit
from runprov.inputs import build_inputs
from runprov.provenance import SCHEMAS

NAME = "exp04-the-precision-the-claim-is-made-at"
# Stops at twelve on purpose. At fifteen significant figures a difference of one
# part in ten to the sixteenth sits right on the edge of visibility, so whether a
# stand in class appears in that row is decided by the last bit of one
# accumulation and the row flips between machines. A sweep whose top row is a coin
# toss is a worse argument than one that stops where the answer is stable.
DIGITS = (2, 3, 4, 6, 9, 12)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)

    settings = policy()
    banner(f"grading at {len(DIGITS)} precisions, and once by bytes")

    rows = []
    for digits in DIGITS:
        rounded = with_precision(settings, digits, claim="rounded")
        inputs = build_inputs(rounded, environ={})
        result = audit(inputs, rounded, schema="basic")
        rows.append(
            {
                "claim": "rounded",
                "significant_digits": digits,
                "classes_that_moved": sum(
                    1 for item in result.classes if item.moved_under("rounded")
                ),
                "cells": {schema: dict(result.schema_counts[schema]) for schema in SCHEMAS},
                "verdict_basic": result.verdict.value,
                "moved": [item.kind for item in result.classes if item.moved_under("rounded")],
            }
        )

    strict = with_precision(settings, settings.artefact.significant_digits, claim="bytes")
    strict_inputs = build_inputs(strict, environ={})
    strict_result = audit(strict_inputs, strict, schema="basic")
    byte_row = {
        "claim": "bytes",
        "significant_digits": None,
        "classes_that_moved": sum(1 for item in strict_result.classes if item.moved_under("bytes")),
        "cells": {schema: dict(strict_result.schema_counts[schema]) for schema in SCHEMAS},
        "verdict_basic": strict_result.verdict.value,
        "moved": [item.kind for item in strict_result.classes if item.moved_under("bytes")],
    }

    coarsest_that_sees_everything = next(
        (
            row["significant_digits"]
            for row in rows
            if row["classes_that_moved"] == byte_row["classes_that_moved"]
        ),
        None,
    )
    payload = {
        "digits_swept": list(DIGITS),
        "rows": rows,
        "bytes": byte_row,
        "classes_that_move_by_bytes": byte_row["classes_that_moved"],
        "silent_by_bytes": byte_row["cells"]["basic"]["silent"],
        "silent_at_three_figures": next(
            row["cells"]["basic"]["silent"] for row in rows if row["significant_digits"] == 3
        ),
        "classes_that_move_at_three_figures": next(
            row["classes_that_moved"] for row in rows if row["significant_digits"] == 3
        ),
        "coarsest_precision_that_sees_every_class": coarsest_that_sees_everything,
        "classes_hidden_below_nine_figures": sorted(
            set(byte_row["moved"])
            - set(next(row["moved"] for row in rows if row["significant_digits"] == 9))
        ),
    }
    write(NAME, payload)

    print()
    print(f"  {'comparison':<14}{'classes moved':>15}{'basic silent':>14}{'verdict':>22}")
    for row in [*rows, byte_row]:
        label = "bytes" if row["claim"] == "bytes" else f"{row['significant_digits']} figures"
        print(
            f"  {label:<14}{row['classes_that_moved']:>15}"
            f"{row['cells']['basic']['silent']:>14}{row['verdict_basic']:>22}"
        )
    print()
    if coarsest_that_sees_everything is None:
        print(
            f"  no rounded precision up to {max(DIGITS)} figures sees every class, so the "
            "byte comparison is the only one that does"
        )
    else:
        print(
            f"  the coarsest precision that still sees every class is "
            f"{coarsest_that_sees_everything} figures"
        )
    print(f"  hidden below nine figures: {payload['classes_hidden_below_nine_figures']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
