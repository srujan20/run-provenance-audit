# ADR-004: `not-determinable` outranks `silently-divergent`

Status: accepted

## Context

The audit has two instruments and they answer different questions.

The replay instrument trains the same run several times under an identical record
and counts how many distinct models come out. The perturbation instrument changes
one input at a time and asks whether the record noticed.

A run can fail both at once, and the tool returns one verdict, so the order
between them is a decision.

## Decision

`not-determinable`, exit 2, when the replay produced more than one model. No
claim about any perturbation class is made.

`silently-divergent`, exit 1, when the replay held and at least one class moved
the model without moving the record.

`provenance-complete`, exit 0, when neither.

The rule is not that nondeterminism is worse. It is that it is *prior*. If the
same run under an identical record produces two different models, then a class
that moved the artefact cannot be told apart from one that did not, and every
number in the perturbation table is measuring the noise. Reporting a silent
divergence there would be reporting a finding derived from a broken measurement.

## Consequences

Exit 2 is the one verdict a better record cannot earn its way out of, and the
report says so rather than suggesting more instrumentation. With the initial
weights drawn from an unseeded source, **8 replications** of the same run
**produced 8 different models**, and the closure record, which is the most
complete one here, was **record identical 1.0 of the time** across those replays.
A record is a record of inputs and an unseeded draw is not an input.

The Runtime fingerprint therefore leaves the determinism flag out on purpose.
Putting it in would have made the audit report that a better record catches an
unseeded initialisation, which is the one thing a better record cannot do, and
the first version of the perturbation set made exactly that mistake by listing
the unseeded case as a class of change.

The composite action defaults exit 2 to a failure and exit 1 to a warning, which
is the opposite of the sibling repositories in this portfolio and is deliberate.
A nondeterministic pipeline is a defect somebody can fix this afternoon by
seeding a generator. A record with silent classes is the state almost every team
is in on the day they adopt this, and blocking their merges on it would mean the
tool is never adopted.

## Alternatives rejected

**Report both and exit 1.** A single exit code is the entire interface of a CI
step, and collapsing two diagnoses into one number means the caller cannot act
differently on them, when the two actions are completely different.

**Run the perturbations anyway and mark them uncertain.** Attractive, and it
would produce a table full of results whose meaning depends on a caveat three
lines above it. The measurements are cheap to redo once the run is seeded, so
there is nothing to salvage by publishing them confounded.

**Treat nondeterminism as a class of change like the others.** The first version
of the perturbation set did this and it was wrong in a way worth recording. As a
class it asks "did the record notice this change", and there is no change to
notice: nothing about the inputs moved. The question it actually poses belongs to
the replay instrument.
