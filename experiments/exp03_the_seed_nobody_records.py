"""Train the same run in fresh interpreters and watch PYTHONHASHSEED change the model.

This is the class that needs a subprocess, and it is the one most worth the cost.
The training code selects columns by iterating a `frozenset` of feature names,
which is what a great deal of feature engineering code does. Set iteration order
for strings depends on the hash seed, which is fixed when the interpreter starts,
which means the design matrix has a different column order in every process, which
means the initial weights line up with different features, which means a different
model.

None of that is a bug in anybody's code. It is the documented behaviour of Python
since hash randomisation was turned on by default, and PYTHONHASHSEED appears in
no run record this repository has ever seen.

The fix is one line and it is measured rather than asserted: sorting the feature
set before selecting columns removes the dependency entirely, and the experiment
runs both versions across the same seeds to show the difference.

Everything here runs in a child interpreter launched with the seed set, because
there is no honest way to exercise this from inside a process whose seed is
already fixed.

Usage:
    python experiments/exp03_the_seed_nobody_records.py [--seeds 0 1 2 ...]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from _shared import banner, policy, rate_dict, write

NAME = "exp03-the-seed-nobody-records"
REPO = Path(__file__).resolve().parents[1]

# Two children, differing in one line: whether the feature set is sorted before
# the columns are selected. Written out here rather than as a flag on the
# training function, because the point is what ordinary code does and a flag
# would make it a supported mode rather than a default nobody thought about.
CHILD = """
import json, sys
sys.path.insert(0, SRC)
from runprov.dataset import DatasetSpec, build_dataset
from runprov.training import RunConfig, Runtime, train
import runprov.training as training

spec = json.loads(sys.argv[1])
sort_features = sys.argv[2] == "sorted"

if sort_features:
    # The one line fix, applied as a whole function so the child does not depend
    # on the shape of the original. It differs from `select_columns` in exactly
    # one place: the order is sorted rather than taken from the set.
    def sorted_columns(dataset, features):
        index = {name: position for position, name in enumerate(dataset.names)}
        order = tuple(sorted(features))
        return dataset.features[:, [index[name] for name in order]], order

    training.select_columns = sorted_columns

dataset = build_dataset(
    DatasetSpec(rows=spec["rows"], label_noise=spec["label_noise"], path=spec["path"]),
    seed=spec["seed"],
)
config = RunConfig(
    features=frozenset(spec["features"]),
    learning_rate=spec["learning_rate"],
    epochs=spec["epochs"],
    l2=spec["l2"],
    batch_size=spec["batch_size"],
    init_scale=spec["init_scale"],
    shuffle_seed=spec["shuffle_seed"],
)
artefact = train(dataset, config, Runtime(), {})
print(json.dumps({
    "digest": artefact.digest,
    "rounded": artefact.rounded_digest(spec["significant_digits"]),
    "order": list(artefact.order),
    "loss": artefact.final_loss,
    # Keyed by feature name rather than by position, so two runs whose columns
    # are in different orders can still be compared coefficient by coefficient.
    "weights": dict(zip(list(artefact.order) + ["intercept"],
                        [float(value) for value in artefact.weights])),
}))
"""


def run_child(spec: dict, hash_seed: str, mode: str) -> dict:
    environment = {**os.environ, "PYTHONHASHSEED": hash_seed}
    script = CHILD.replace("SRC", repr(str(REPO / "src")))
    completed = subprocess.run(
        [sys.executable, "-c", script, json.dumps(spec), mode],
        capture_output=True,
        text=True,
        env=environment,
        check=False,
    )
    if completed.returncode != 0:
        raise SystemExit(
            f"the child failed at PYTHONHASHSEED={hash_seed}: {completed.stderr.strip()[-800:]}"
        )
    return json.loads(completed.stdout)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", default=None)
    args = parser.parse_args(argv)

    settings = policy()
    seeds = args.seeds or list(settings.audit.hash_seeds)
    banner(f"training in {len(seeds)} fresh interpreters, then again with the one line fix")

    spec = {
        "rows": settings.dataset.rows,
        "label_noise": settings.dataset.label_noise,
        "path": settings.dataset.path,
        "seed": settings.dataset.seed,
        "features": list(settings.run.features),
        "learning_rate": settings.run.learning_rate,
        "epochs": settings.run.epochs,
        "l2": settings.run.l2,
        "batch_size": settings.run.batch_size,
        "init_scale": settings.run.init_scale,
        "shuffle_seed": settings.run.shuffle_seed,
        "significant_digits": settings.artefact.significant_digits,
    }

    results = {}
    for mode in ("as_written", "sorted"):
        runs = [run_child(spec, seed, mode) for seed in seeds]
        first = runs[0]["weights"]
        spreads = []
        for run in runs[1:]:
            spread = max(abs(run["weights"][name] - first[name]) for name in first)
            scale = max(abs(value) for value in first.values())
            spreads.append(spread / scale)
        results[mode] = {
            "digests": [run["digest"] for run in runs],
            "max_relative_coefficient_gap": max(spreads) if spreads else 0.0,
            "distinct_digests": len({run["digest"] for run in runs}),
            "distinct_rounded": len({run["rounded"] for run in runs}),
            "distinct_orders": len({tuple(run["order"]) for run in runs}),
            "orders": [run["order"] for run in runs],
            "losses": [run["loss"] for run in runs],
            "loss_spread": max(run["loss"] for run in runs) - min(run["loss"] for run in runs),
        }

    written = results["as_written"]
    fixed = results["sorted"]
    payload = {
        "hash_seeds": list(seeds),
        "rows": settings.dataset.rows,
        "features": len(settings.run.features),
        "as_written": written,
        "sorted": fixed,
        "distinct_models_as_written": written["distinct_digests"],
        "distinct_models_sorted": fixed["distinct_digests"],
        "distinct_orders_as_written": written["distinct_orders"],
        "distinct_orders_sorted": fixed["distinct_orders"],
        "loss_spread_as_written": written["loss_spread"],
        "coefficient_gap_as_written": written["max_relative_coefficient_gap"],
        "coefficient_gap_sorted": fixed["max_relative_coefficient_gap"],
        "agreed_as_written": rate_dict(1, written["distinct_digests"]),
        "agreed_sorted": rate_dict(len(seeds), len(seeds))
        if fixed["distinct_digests"] == 1
        else rate_dict(1, fixed["distinct_digests"]),
        "the_fix": "sort the feature set before selecting columns",
    }
    write(NAME, payload)

    print()
    print(
        f"  {'mode':<12}{'distinct orders':>17}{'distinct models':>17}"
        f"{'loss spread':>14}{'worst coefficient':>19}"
    )
    for mode, item in results.items():
        print(
            f"  {mode:<12}{item['distinct_orders']:>17}{item['distinct_digests']:>17}"
            f"{item['loss_spread']:>14.2e}{item['max_relative_coefficient_gap']:>19.2e}"
        )
    print()
    print(
        f"  as written, {len(seeds)} seeds gave {written['distinct_digests']} different models "
        f"whose losses differ by {written['loss_spread']:.2e}: different models, equally good, "
        "and nothing downstream would notice"
    )
    print("  first two column orders:")
    for order in written["orders"][:2]:
        print(f"    {', '.join(order)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
