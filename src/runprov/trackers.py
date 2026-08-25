"""The optional export to a real experiment tracker, written here and never run here.

This module exists so that the position this repository takes is a position
rather than an absence. The obvious question about a provenance audit is why it
does not simply read runs out of MLflow or Weights and Biases, and the answer is
in two parts.

The first part is what a tracker's run record can and cannot contain, which is
the subject of the whole repository. A tracker stores what a run reported. It has
no way to know what the run read, so a field missing from its record is missing
because nobody logged it, and the audit's job is to find out which fields those
are. Reading runs out of a tracker would therefore let this tool grade the same
record the tracker already shows you, and nothing else.

The second part is that the audit has to *train* to answer its question. A
perturbation is a second run with one input changed, so the tool needs the code,
the data and the ability to execute them. A tracker holds none of those three,
which is not a criticism of trackers: they are a log, and a log of a computation
is not the computation.

So the export below goes the other way. It takes a finished audit and writes it
into a tracker run as parameters and metrics, so the silent class count sits
beside the accuracy in the same run listing a team already reads. That is the
integration that is worth having, and it is one function.

The import is inside the functions rather than at module scope, and a test walks
the syntax tree of every file under src asserting that. mlflow pulls a web
framework, a database driver and a packaging stack, and a serving image should
not grow all three because somebody imported an audit library.
"""

from __future__ import annotations

from .audit import AuditResult
from .errors import TrackerUnavailable
from .provenance import SCHEMAS


def tracker_available() -> bool:
    """Whether a tracker could be used at all.

    Answers on a machine with no mlflow installed, which is what `plan` calls it
    for. It reports whether the library is importable and not whether a tracking
    server can be reached: those are different failures and the second one only
    has an answer at the moment it is attempted.
    """
    try:
        import mlflow  # noqa: F401
    except ImportError:
        return False
    return True


def require_tracker() -> None:
    """Refuse clearly rather than fail obscurely three frames later."""
    if not tracker_available():
        raise TrackerUnavailable(
            "exporting to a tracker needs the trackers extra: "
            "pip install -e '.[trackers]'. The audit itself needs nothing and "
            "writes its own JSON, see ADR-004"
        )


def as_tracker_payload(result: AuditResult) -> dict[str, object]:
    """The audit, flattened into the parameters and metrics a tracker stores.

    Pure, and therefore the part that is tested. Everything below this function
    is a call into somebody else's client library, and everything a reader would
    want to check about the shape of the export is decided here.
    """
    params: dict[str, object] = {
        "runprov.verdict": result.verdict.value,
        "runprov.exit_code": result.verdict.exit_code,
        "runprov.precision_claim": result.claim,
        "runprov.significant_digits": result.significant_digits,
        "runprov.classes": len(result.classes),
        "runprov.artefact_digest": result.baseline.digest,
    }
    metrics: dict[str, float] = {
        "runprov.deterministic": float(result.replay.deterministic),
        "runprov.distinct_models": float(result.replay.distinct_bytes),
    }
    for schema in SCHEMAS:
        counts = result.schema_counts[schema]
        for cell, value in counts.items():
            metrics[f"runprov.{schema}.{cell}"] = float(value)
        # The one a team should alert on. Named without a cell suffix so it is
        # the obvious column in a run listing rather than one of four.
        metrics[f"runprov.{schema}.silent_classes"] = float(counts["silent"])
        params[f"runprov.{schema}.silent"] = ",".join(result.silent_for(schema)) or "none"
    return {"params": params, "metrics": metrics}


def export(result: AuditResult, run_id: str | None = None) -> str:
    """Write the audit into a tracker run and return its id.

    Never run against a real tracking server in this environment. The payload is
    built by the pure function above and tested there; the client calls are
    exercised against a stub, which checks the seam and checks nothing about
    whether a real server accepts them. This docstring is the statement of that
    rather than a comment nobody would find.
    """
    require_tracker()
    import mlflow

    payload = as_tracker_payload(result)
    with mlflow.start_run(run_id=run_id) as run:
        mlflow.log_params(payload["params"])
        mlflow.log_metrics(payload["metrics"])
        return run.info.run_id
