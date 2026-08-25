"""The failure kinds this tool distinguishes, and the exit codes they carry.

`UsageError` is the caller's mistake and exits 4. `UnanswerableError` is a
question the tool cannot answer with the input it was given and exits 3. The
distinction matters here more than usual: a provenance audit that returns the
same answer for "this run's inputs are fully captured" and "I could not tell what
this run's inputs were" is the exact failure the tool exists to name.
"""

from __future__ import annotations


class RunProvError(Exception):
    """Base for everything this package raises deliberately."""


class UsageError(RunProvError):
    """The invocation was wrong. Exit 4."""


class TrackerUnavailable(UsageError):
    """A requested experiment tracker is not installed. Exit 4."""


class UnanswerableError(RunProvError):
    """The question cannot be answered with this input. Exit 3."""


class PolicyError(UsageError):
    """The policy file is missing, malformed, or contains an impossible value."""
