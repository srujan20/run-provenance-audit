"""The three run records, from the one everybody ships to the one that closes.

A provenance record is a set of facts a run writes down about itself. Which facts
it writes down decides which changes it can possibly notice, and that is a
property of the schema rather than of how carefully the run was instrumented.

`basic` is what a tracker gives you out of the box: the commit, the parameters
the caller passed, and the path the data came from. It is what appears in almost
every run listing in the world.

`content` adds the hash of the data bytes. This is the change most teams make
first when a reproducibility problem bites them, and it is the right change: a
path is a name and a name is not a value.

`closure` adds the values the code actually used after defaults and the
environment had their turn, a fingerprint of the runtime, and a hash of the
*meaning* of the code rather than of its text. It is the record that closes over
everything this repository can perturb, and building it is not free: every field
in it had to be enumerated by somebody who knew the code read that thing.

The semantic code hash is the part worth reading. It parses each module, strips
docstrings, and hashes the dumped syntax tree, so a comment, a reformat or a
docstring edit leaves it alone while a changed constant moves it. A commit hash
does the opposite: it moves for a typo fix in a README and is therefore a
provenance field that fires on runs where nothing happened. Which of those two
failures a team would rather have is a real question, and the audit measures both
rather than assuming.
"""

from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .dataset import Dataset
from .errors import UsageError
from .training import Artefact, RunConfig, Runtime, resolve_batch_size

SCHEMAS = ("basic", "content", "closure")


def _digest(payload: object) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def source_hash(sources: dict[str, str]) -> str:
    """A commit hash, modelled: the exact text of every file, hashed.

    This is what a git SHA is a proxy for. It moves for a comment, a reformat and
    a whitespace change, which is not a defect in git and is a defect in using it
    as the provenance of a computation.
    """
    return _digest({name: sources[name] for name in sorted(sources)})


def semantic_code_hash(sources: dict[str, str]) -> str:
    """A hash of what the code means rather than of how it is written.

    Docstrings are stripped and the syntax tree is dumped without positions, so
    two files that differ only in comments, blank lines, formatting or prose
    produce the same hash, and two files that differ in a default value do not.

    Position attributes are excluded deliberately. With them included, inserting
    a comment on line three shifts the line numbers of everything below it and
    the hash moves, which would make this exactly as noisy as the commit hash it
    is meant to improve on.
    """
    parts = {}
    for name in sorted(sources):
        try:
            tree = ast.parse(sources[name])
        except SyntaxError as error:
            raise UsageError(
                f"{name} does not parse, so its meaning cannot be hashed: {error}"
            ) from error
        parts[name] = ast.dump(_strip_docstrings(tree), include_attributes=False)
    return _digest(parts)


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    for node in ast.walk(tree):
        if not isinstance(node, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue
        body = node.body
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            node.body = body[1:] or [ast.Pass()]
    return tree


def read_sources(paths: list[Path]) -> dict[str, str]:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise UsageError(f"cannot hash source that is not there: {missing}")
    return {path.name: path.read_text(encoding="utf-8") for path in paths}


@dataclass(frozen=True)
class Record:
    """One run's provenance under one schema, plus the digest that compares it."""

    schema: str
    fields: dict[str, object]

    @property
    def digest(self) -> str:
        return _digest(self.fields)

    @property
    def short_digest(self) -> str:
        return self.digest[:12]

    def as_dict(self) -> dict[str, object]:
        return {"schema": self.schema, "digest": self.digest, "fields": self.fields}


@dataclass(frozen=True)
class RunInputs:
    """Everything one run of the training script was given, in one object.

    Assembled so that a perturbation is a single field replacement rather than a
    call with eight arguments, which is what keeps an experiment from changing
    two things at once and drawing a conclusion from it.
    """

    dataset: Dataset
    config: RunConfig
    runtime: Runtime
    environ: dict[str, str]
    sources: dict[str, str]
    unrelated: dict[str, str]

    def record(self, schema: str) -> Record:
        if schema not in SCHEMAS:
            raise UsageError(f"unknown schema {schema!r}, expected one of {list(SCHEMAS)}")
        if schema == "basic":
            return Record(schema=schema, fields=self._basic())
        if schema == "content":
            return Record(schema=schema, fields={**self._basic(), **self._content()})
        return Record(
            schema=schema,
            fields={**self._basic_without_commit(), **self._content(), **self._closure()},
        )

    def records(self) -> dict[str, Record]:
        return {schema: self.record(schema) for schema in SCHEMAS}

    def _commit(self) -> str:
        """The commit as a tracker sees it: every tracked file's text, hashed.

        Includes files the run never imports, because a commit does. That is the
        whole reason the `unrelated_file` perturbation exists.
        """
        return source_hash({**self.sources, **self.unrelated})

    def _basic(self) -> dict[str, object]:
        return {"commit": self._commit(), **self._basic_without_commit()}

    def _basic_without_commit(self) -> dict[str, object]:
        return {
            "data_path": self.dataset.path,
            "declared_params": self.config.declared_params,
        }

    def _content(self) -> dict[str, object]:
        return {"data_content_hash": self.dataset.content_hash, "data_rows": self.dataset.rows}

    def _closure(self) -> dict[str, object]:
        return {
            "effective_params": self.config.effective_params,
            "effective_batch_size": resolve_batch_size(self.config, self.environ),
            "runtime": self.runtime.fingerprint()
            | {"hash_seed": self.environ.get("PYTHONHASHSEED", "unset")},
            "code_meaning": semantic_code_hash(self.sources),
        }


def changed_fields(before: Record, after: Record) -> tuple[str, ...]:
    """Which fields of a record differ between two runs.

    Field level rather than digest level, because "the record moved" is the
    question a verdict needs and "which part of the record moved" is the question
    a team asks next: if only one field is doing the work for a class, that is the
    field they have to start logging.
    """
    names = sorted(set(before.fields) | set(after.fields))
    sentinel = object()
    return tuple(
        name
        for name in names
        if before.fields.get(name, sentinel) != after.fields.get(name, sentinel)
    )


def artefact_moved(before: Artefact, after: Artefact, significant_digits: int) -> dict[str, bool]:
    """Whether the model changed, answered at both precisions.

    Two answers rather than one, and never collapsed into a single boolean here.
    Collapsing them is a decision about who the reproducibility claim is for, and
    that decision belongs in the audit where it can be read.
    """
    return {
        "bytes": before.digest != after.digest,
        "rounded": (
            before.rounded_digest(significant_digits) != after.rounded_digest(significant_digits)
        ),
    }
