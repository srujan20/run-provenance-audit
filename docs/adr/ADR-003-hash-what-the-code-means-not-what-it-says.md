# ADR-003: The closure record hashes what the code means, not what it says

Status: accepted

## Context

Every run record carries some identity for the code that ran, and in practice
that identity is a commit hash. It is available, it is unambiguous, and it is the
wrong thing.

A commit hash is a hash of a repository's text. It moves when somebody fixes a
typo in a README, reformats a file, or rewrites a docstring, and it does not move
when a dependency's behaviour changes underneath the same code. So a provenance
field built on it fires on runs where nothing happened, and a field that fires
when nothing happened is the failure that gets provenance checks switched off.

Measured here, the commit style field is exactly that. The shipped record **fires
on 3 where nothing** moved the model at all, and two of those three are a comment
added to a module and an edit to a file the run never imports.

## Decision

The closure record carries a semantic code hash instead. Each module the run
imports is parsed, its docstrings are stripped, and its syntax tree is dumped
without position attributes and hashed.

A comment, a blank line, a reformat or a rewritten docstring leaves it alone. A
changed constant, a changed branch or a changed call moves it.

Position attributes are excluded deliberately, and that is the part that is easy
to get wrong. With them included, inserting a comment on line three shifts the
line numbers of everything below it and the hash moves, which would make this
exactly as noisy as the commit hash it is meant to improve on.

The modules to hash are listed rather than discovered by walking imports. A
discovered list would quietly grow when somebody added an import, and the record
would change for a reason nobody reviewed.

## Consequences

The closure record **fires spuriously on 1** class rather than three, and the one
that remains is a parameter that is logged and read by nothing, which is a fact
about the parameter rather than about the hash.

The uncomfortable half is that the semantic hash catches nothing. Of the
**8 fields** the closure record carries, **3 of the closure fields never** moved
for any class here, and the code hash is one of them. That is not a failure: it
is there to hold still while a comment moves, and holding still is what it did.
It would move for a class that changed what the code does, and this repository
models a changed default as a configuration field rather than as a module edit,
which credits the record with less rather than more.

The set cover in exp05 makes the practical version of this concrete: of the eight
closure fields, **4 of them are enough** to catch every class that moves the
model, and the one a tracker actually logs is not among them.

## Alternatives rejected

**Use the commit hash and accept the noise.** It is what everyone does and the
noise is exactly why the checks get turned off. A team that has learned to ignore
a red provenance field has a provenance field that does nothing.

**Hash the compiled bytecode.** It ignores comments and formatting too and it is
much simpler than an AST walk. It also moves between Python versions and between
optimisation levels, so a record built on it would say the code changed when the
interpreter was upgraded, which is a different fact recorded in the wrong field.

**Hash the source text with comments stripped by a regex.** Ten lines instead of
thirty, wrong on a string literal containing a hash character, and wrong on a
docstring that a reader would call a comment and a parser would not.

**Hash every file in the repository, as a commit does.** Then the class where a
file the run never imports was edited stays a spurious divergence forever, and
that class is in the audit precisely to catch a record that does this.
