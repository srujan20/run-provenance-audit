"""Draw the benchmark chart from the committed JSON, without re-timing anything.

Separate from the benchmark for one reason: a chart regenerated in CI would be a
picture of a GitHub runner, and the README describes a measurement made on a
stated machine. This script reads the file the benchmark wrote and does no
timing, so the chart and the prose come from the same run.

Usage:
    python benchmark/plot_results.py [--results PATH] [--out docs/charts/audit-cost.png]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = REPO / "benchmark/results/audit_latency.json"
DEFAULT_OUT = REPO / "docs/charts/audit-cost.png"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    if not args.results.is_file():
        raise SystemExit(f"{args.results} is missing. Run: make bench")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    payload = json.loads(args.results.read_text(encoding="utf-8"))
    rows = payload["rows"]
    sizes = [row["rows"] for row in rows]

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    figure.patch.set_facecolor("white")

    left.plot(sizes, [row["run_p50_ms"] for row in rows], marker="o", label="one training run")
    left.plot(
        sizes, [row["record_p50_ms"] for row in rows], marker="^", label="build all three records"
    )
    left.plot(
        sizes,
        [row["audit_p50_ms"] for row in rows],
        marker="s",
        label=f"the whole audit, {payload['classes']} classes",
    )
    left.set_yscale("log")
    left.set_xlabel("rows of training data")
    left.set_ylabel("milliseconds, median of repeats")
    left.set_title("What the audit costs")
    left.grid(True, which="both", alpha=0.25)
    left.legend(frameon=False, fontsize=9)

    right.plot(
        sizes,
        [row["audit_over_run"] for row in rows],
        marker="o",
        color="#8c1d1d",
        label="audit over one run",
    )
    right.axhline(
        payload["replications"] + payload["classes"],
        color="#3d4348",
        linestyle="--",
        linewidth=1.2,
        label=f"{payload['replications']} replays plus {payload['classes']} classes",
    )
    right.set_xlabel("rows of training data")
    right.set_ylabel("training runs the audit is worth")
    right.set_title("And how that ratio falls as the data grows")
    right.grid(True, which="both", alpha=0.25)
    right.legend(frameon=False, fontsize=9)

    figure.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=150, facecolor="white")
    print(f"wrote {args.out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
