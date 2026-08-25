"""The commands, and the exit codes they carry.

Exit codes are the interface. A provenance check that prints a table and returns
zero is a report; one that returns 1 when a class of change moves the model
without moving the record is a build step.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .audit import audit
from .config import load_policy
from .errors import PolicyError, RunProvError, UnanswerableError, UsageError
from .inputs import build_inputs
from .perturb import KINDS, PERTURBATIONS, unseeded
from .provenance import SCHEMAS
from .report import html_report, json_report, text_report
from .training import train

EXIT_UNANSWERABLE = 3
EXIT_USAGE = 4


def command_plan(args: argparse.Namespace) -> int:
    """What this configuration will audit, before it audits it."""
    policy = load_policy(args.policy)
    print(f"runprov {__version__}, policy from {policy.source}")
    print()
    print(
        f"run:      {policy.dataset.rows} rows, {len(policy.run.features)} features, "
        f"{policy.run.epochs} epochs, batch {policy.run.batch_size}"
    )
    declared = ", ".join(sorted(policy.run.declared))
    print(f"declared: {declared}")
    print(
        "          everything else is a default the code supplies, and a tracker "
        "logs what was passed"
    )
    print(
        f"artefact: compared by {policy.artefact.precision_claim}, "
        f"{policy.artefact.significant_digits} significant figures"
    )
    print(f"replay:   {policy.audit.replications} replications under an identical record")
    from .trackers import tracker_available

    print(f"tracker:  export {'available' if tracker_available() else 'not installed'}")
    print()
    print("record schemas, from the one everybody ships to the one that closes")
    for schema in SCHEMAS:
        print(f"  {schema}")
    print()
    print(f"classes of change perturbed, {len(PERTURBATIONS)} of them")
    for item in PERTURBATIONS:
        mark = " *" if item.is_stand_in else ""
        print(f"  {item.kind:<18}{item.description}{mark}")
    print()
    print("  * a mechanism reproduced rather than the mechanism itself")
    return 0


def command_audit(args: argparse.Namespace) -> int:
    policy = load_policy(args.policy)
    inputs = build_inputs(policy, environ={})
    if args.nondeterministic:
        inputs = unseeded(inputs)
    result = audit(
        inputs,
        policy,
        schema=args.schema,
        kinds=tuple(args.kinds) if args.kinds else None,
    )
    print(text_report(result, policy), end="")
    if args.html:
        Path(args.html).write_text(html_report(result, policy), encoding="utf-8")
        print(f"\nwrote {args.html}")
    if args.json:
        Path(args.json).write_text(json_report(result, policy), encoding="utf-8")
        print(f"wrote {args.json}")
    return result.verdict.exit_code


def command_record(args: argparse.Namespace) -> int:
    """Print the run's provenance under each schema, and the model it produced."""
    policy = load_policy(args.policy)
    inputs = build_inputs(policy, environ={})
    artefact = train(inputs.dataset, inputs.config, inputs.runtime, inputs.environ)
    print(f"model digest      {artefact.digest}")
    print(
        f"model at {policy.artefact.significant_digits} figures  "
        f"{artefact.rounded_digest(policy.artefact.significant_digits)}"
    )
    print(f"final loss        {artefact.final_loss:.6f}")
    print()
    for schema in SCHEMAS:
        record = inputs.record(schema)
        print(f"{schema:<9} {record.digest}  {len(record.fields)} fields")
        if args.fields:
            for name in sorted(record.fields):
                value = record.fields[name]
                rendered = str(value)
                if len(rendered) > 96:
                    rendered = rendered[:93] + "..."
                print(f"    {name:<22} {rendered}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="runprov",
        description=(
            "Measure what a training run actually depends on, rather than what its "
            "record says it depends on."
        ),
    )
    parser.add_argument("--version", action="version", version=f"runprov {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan = subparsers.add_parser("plan", help="what this configuration will audit")
    plan.add_argument("--policy", help="path to a policy YAML file")
    plan.set_defaults(handler=command_plan)

    audit_parser = subparsers.add_parser("audit", help="perturb the run and grade its record")
    audit_parser.add_argument("--schema", default="basic", choices=list(SCHEMAS))
    audit_parser.add_argument(
        "--kinds",
        nargs="+",
        choices=sorted(KINDS),
        help="only these classes of change, default all of them",
    )
    audit_parser.add_argument(
        "--nondeterministic",
        action="store_true",
        help="draw the initial weights unseeded, which is what the third verdict is about",
    )
    audit_parser.add_argument("--policy", help="path to a policy YAML file")
    audit_parser.add_argument("--html", help="write the HTML report here")
    audit_parser.add_argument("--json", help="write a JSON summary here")
    audit_parser.set_defaults(handler=command_audit)

    record = subparsers.add_parser("record", help="the run's provenance under each schema")
    record.add_argument("--fields", action="store_true", help="print every field, not just digests")
    record.add_argument("--policy", help="path to a policy YAML file")
    record.set_defaults(handler=command_record)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except UnanswerableError as error:
        print(f"cannot answer: {error}", file=sys.stderr)
        return EXIT_UNANSWERABLE
    except (UsageError, PolicyError) as error:
        print(f"usage: {error}", file=sys.stderr)
        return EXIT_USAGE
    except RunProvError as error:  # pragma: no cover - defensive
        print(f"error: {error}", file=sys.stderr)
        return EXIT_USAGE
