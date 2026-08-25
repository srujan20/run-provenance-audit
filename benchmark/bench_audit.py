"""Time the audit against the run it audits, and price the recommendation.

The recommendation this repository ends on is that a team should perturb its
training pipeline rather than trust its run records, and a perturbation is a
second training run. So the honest first question is how many training runs an
audit costs, and this file answers it by timing both.

The arithmetic is not a surprise and the measurement is still worth having: the
audit trains once per replication and once per class of change, so its cost is
about that many runs plus the subprocess launches the hash seed class needs. What
the measurement adds is the constant, the shape as the data grows, and the size of
the fixed cost that does not scale, which is what decides whether this is a thing
you run per commit or per release.

Sizes are in rows of training data, because that is what a team knows about their
own corpus. The corpus and the trie of source text are built outside the timed
region, since constructing them is not work the audit does per run.

Usage:
    python benchmark/bench_audit.py [--repeats 5]
        [--out benchmark/results/audit_latency.json]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import platform
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from runprov.audit import audit, measure_replay  # noqa: E402
from runprov.config import load_policy  # noqa: E402
from runprov.inputs import build_inputs  # noqa: E402
from runprov.perturb import PERTURBATIONS  # noqa: E402
from runprov.training import train  # noqa: E402

SIZES = (500, 1000, 2000, 4000)
CLASS_COUNTS = (1, 3, 6, 11)
DEFAULT_OUT = REPO / "benchmark/results/audit_latency.json"


def percentile(values: list[float], fraction: float) -> float:
    """Nearest rank percentile, so every reported duration is one that happened."""
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def repeat(function, repeats: int) -> list[float]:
    """Times `repeats` calls after one untimed warm up.

    Stated rather than hidden. numpy allocates scratch space on the first call,
    and including that made the first sample several times the median, which then
    became the p95 of a small sample set.
    """
    function()
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        durations.append((time.perf_counter() - start) * 1000.0)
    return durations


def _fresh(inputs):
    """The same inputs with an uncomputed content hash, so the timing includes it."""
    return dataclasses.replace(
        inputs,
        dataset=dataclasses.replace(inputs.dataset, _hash=[]),
    )


def sized(settings, rows: int):
    return dataclasses.replace(settings, dataset=dataclasses.replace(settings.dataset, rows=rows))


def measure(repeats: int) -> dict[str, object]:
    policy = load_policy(REPO / "configs/policy.yaml")
    rows = []
    for size in SIZES:
        settings = sized(policy, size)
        inputs = build_inputs(settings, environ={})

        run_ms = repeat(lambda i=inputs: train(i.dataset, i.config, i.runtime, i.environ), repeats)
        # Building the three records, from a dataset whose content hash has not
        # been computed yet. That is the cost the audit pays per perturbation,
        # and until it was measured it was assumed to be negligible.
        record_ms = repeat(
            lambda i=inputs: _fresh(i).records(),
            repeats,
        )
        replay_ms = repeat(lambda i=inputs, s=settings: measure_replay(i, s), max(1, repeats // 2))
        audit_ms = repeat(
            lambda i=inputs, s=settings: audit(i, s, schema="basic"), max(1, repeats // 2)
        )
        run_p50 = statistics.median(run_ms)
        audit_p50 = statistics.median(audit_ms)
        rows.append(
            {
                "rows": size,
                "run_p50_ms": round(run_p50, 2),
                "record_p50_ms": round(statistics.median(record_ms), 2),
                "run_p95_ms": round(percentile(run_ms, 0.95), 2),
                "replay_p50_ms": round(statistics.median(replay_ms), 2),
                "audit_p50_ms": round(audit_p50, 2),
                "audit_p95_ms": round(percentile(audit_ms, 0.95), 2),
                "audit_over_run": round(audit_p50 / run_p50, 1),
            }
        )
        print(
            f"  {size:>6} rows  run {run_p50:>8.2f} ms"
            f"  records {rows[-1]['record_p50_ms']:>7.2f} ms"
            f"  audit {audit_p50:>9.2f} ms  ({rows[-1]['audit_over_run']:.1f}x)"
        )

    # How the audit scales with the number of classes selected, at the shipped
    # size. A team that cannot afford the whole set can afford part of it, and
    # this is the table that says which part costs what.
    settings = load_policy(REPO / "configs/policy.yaml")
    inputs = build_inputs(settings, environ={})
    kinds = tuple(item.kind for item in PERTURBATIONS)
    by_classes = []
    for count in CLASS_COUNTS:
        chosen = kinds[:count]
        timings = repeat(
            lambda i=inputs, s=settings, c=chosen: audit(i, s, schema="basic", kinds=c),
            max(1, repeats // 2),
        )
        by_classes.append(
            {
                "classes": count,
                "includes_subprocess": "hash_seed" in chosen,
                "p50_ms": round(statistics.median(timings), 2),
            }
        )
        print(
            f"  {count:>6} classes  {by_classes[-1]['p50_ms']:>9.2f} ms"
            f"{'  (one launches an interpreter)' if by_classes[-1]['includes_subprocess'] else ''}"
        )

    first, last = rows[0], rows[-1]
    return {
        "hardware": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "platform": platform.system(),
        },
        "repeats": repeats,
        "replications": policy.audit.replications,
        "classes": len(PERTURBATIONS),
        "rows": rows,
        "by_classes": by_classes,
        # The fixed cost the audit pays whatever the data size: one interpreter
        # launch for the hash seed class. Estimated as the difference between the
        # smallest audit and the training runs it is made of, and reported as an
        # estimate rather than a measurement because it is a subtraction.
        "fixed_cost_estimate_ms": round(
            first["audit_p50_ms"]
            - first["run_p50_ms"] * (policy.audit.replications + len(PERTURBATIONS) - 1),
            2,
        ),
        # A value near 1.0 says the audit's cost is linear in the data size, which
        # is what it should be if it is training runs and nothing else.
        "linearity": round(
            (last["audit_p50_ms"] / first["audit_p50_ms"]) / (last["rows"] / first["rows"]),
            3,
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    print(
        f"timing one run against the whole audit at {len(SIZES)} sizes, {args.repeats} repeats each"
    )
    payload = measure(args.repeats)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
