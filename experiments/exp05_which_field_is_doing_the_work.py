"""Take the closure record apart field by field, and find the smallest one that works.

The closure record catches every class perturbed here and it is also the most
expensive to build, because every field in it had to be enumerated by somebody who
knew the code read that thing. A team told to record all of it will record some of
it, so the useful question is which fields are doing the work.

The method is set cover on a table nobody has to guess at. For each class of
change, the audit already knows which fields of the closure record differ between
the two runs. A candidate record is a set of fields, and it catches a class when
the class moved at least one field in the set. So the coverage of every possible
record is computable from one table, and the smallest record that catches
everything falls out of it.

Two results come from that. A ranking of fields by how many classes each one
catches alone, which is the order a team should add them in. And the minimum set,
which is smaller than the whole record and is the honest answer to "what do I
actually have to log".

The greedy cover is checked against an exhaustive search over all subsets, because
greedy set cover is not optimal in general and a claim that a set is minimal
should not rest on an algorithm that does not promise it. With this few fields the
exhaustive search is cheap.

One result is uncomfortable and is reported rather than smoothed over. The
semantic code hash catches nothing here. No class in this set changes what the
code does, only what it says, so the field that exists to hold still while a
comment moves does exactly that and never fires. In a real repository a changed
default lives in the module, so `config_default` would move the code hash as well
as the effective parameters; modelling it as a configuration field instead is the
conservative choice, because it credits the closure record with less rather than
more.

Usage:
    python experiments/exp05_which_field_is_doing_the_work.py
"""

from __future__ import annotations

import argparse
from itertools import combinations

from _shared import banner, policy, rate_dict, write

from runprov.audit import audit
from runprov.inputs import build_inputs
from runprov.perturb import PERTURBATIONS
from runprov.provenance import changed_fields

NAME = "exp05-which-field-is-doing-the-work"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)

    settings = policy()
    inputs = build_inputs(settings, environ={})
    banner("taking the closure record apart, one field at a time")

    result = audit(inputs, settings, schema="closure")
    moved = {
        item.kind for item in result.classes if item.moved_under(settings.artefact.precision_claim)
    }

    # For each class, which closure fields differ. Computed from the records
    # rather than from the audit's cells, because the audit answers "did the
    # record move" and this experiment needs "which part of it".
    before = inputs.record("closure")
    fields_by_class: dict[str, list[str]] = {}
    for item in PERTURBATIONS:
        after = item.apply(inputs).record("closure")
        fields_by_class[item.kind] = list(changed_fields(before, after))

    all_fields = sorted({name for names in fields_by_class.values() for name in names})
    catches = {
        field: sorted(kind for kind in moved if field in fields_by_class[kind])
        for field in all_fields
    }
    fires_on_still = {
        field: sorted(
            kind for kind in fields_by_class if kind not in moved and field in fields_by_class[kind]
        )
        for field in all_fields
    }

    def covered(selection: tuple[str, ...]) -> set[str]:
        return {
            kind for kind in moved if any(field in fields_by_class[kind] for field in selection)
        }

    # Greedy, then exhaustive, then compared. Greedy set cover is not optimal in
    # general and the claim being made is that a set is minimal.
    greedy: list[str] = []
    remaining = set(moved)
    while remaining:
        best = max(all_fields, key=lambda field: len(remaining & set(catches[field])))
        gained = remaining & set(catches[best])
        if not gained:  # pragma: no cover - unreachable while the closure covers everything
            break
        greedy.append(best)
        remaining -= gained

    exhaustive = None
    for size in range(1, len(all_fields) + 1):
        found = [
            selection for selection in combinations(all_fields, size) if covered(selection) == moved
        ]
        if found:
            exhaustive = sorted(found)[0]
            break

    payload = {
        "closure_fields": all_fields,
        "classes_that_moved_the_model": sorted(moved),
        "fields_changed_by_class": fields_by_class,
        "classes_caught_by_field": catches,
        "classes_a_field_fires_on_when_nothing_moved": fires_on_still,
        "field_rank": [
            {
                "field": field,
                "catches": len(catches[field]),
                "fires_on_still": len(fires_on_still[field]),
                "share_of_moved": rate_dict(len(catches[field]), len(moved)),
            }
            for field in sorted(all_fields, key=lambda name: (-len(catches[name]), name))
        ],
        "greedy_cover": greedy,
        "minimum_cover": list(exhaustive) if exhaustive else None,
        "minimum_cover_size": len(exhaustive) if exhaustive else None,
        "greedy_is_minimal": exhaustive is not None and len(greedy) == len(exhaustive),
        "fields_not_in_the_minimum_cover": sorted(set(all_fields) - set(exhaustive or ())),
        # Fields of the closure record that never moved for any class here. A
        # field that catches nothing is not useless: the code hash is there to
        # hold still while a comment moves, and holding still is what it did.
        "closure_fields_declared": sorted(before.fields),
        "fields_that_catch_nothing": sorted(set(before.fields) - set(all_fields)),
    }
    write(NAME, payload)

    print()
    print(f"  {'closure field':<24}{'catches':>9}{'fires when nothing moved':>27}")
    for row in payload["field_rank"]:
        print(f"  {row['field']:<24}{row['catches']:>9}{row['fires_on_still']:>27}")
    print()
    print(f"  {len(moved)} classes moved the model")
    print(f"  greedy cover  : {', '.join(greedy)}")
    print(f"  minimum cover : {', '.join(exhaustive or [])}")
    print(f"  greedy is minimal: {payload['greedy_is_minimal']}")
    print(
        f"  never moved for any class: {', '.join(payload['fields_that_catch_nothing'])}. "
        "The code hash is there to hold still while a comment moves"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
