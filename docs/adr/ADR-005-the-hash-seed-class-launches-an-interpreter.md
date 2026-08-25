# ADR-005: The hash seed class launches a fresh interpreter

Status: accepted

## Context

One of the eight classes that move the model is PYTHONHASHSEED. The training code
selects columns by iterating a `frozenset` of feature names, which is what a great
deal of feature engineering code does, and set iteration order for strings depends
on the hash seed.

The seed is fixed when the interpreter starts. There is no way to change it from
inside a running process, so an audit running in one process cannot exercise the
class at all.

## Decision

The class launches a child interpreter with PYTHONHASHSEED set, runs the same
training there, and reads back the digest.

The child rebuilds the corpus from its specification rather than receiving it, so
nothing crosses the process boundary except integers and strings, and the run
inside is the same run as the one outside.

## Consequences

Across **3 fresh interpreters** the design matrix came out in **3 different
column orders** and the training produced **3 different models**. Sorting the
feature set before selecting columns is one line, and **one line brings that to
1**.

The magnitudes are the part worth reading twice. Those three models have losses
that **losses differ by 4.74e-09** and differ in their **worst coefficient by
2.83e-06**. They are different models, they are equally good, and nothing
downstream would ever notice. That is the definition of a silent divergence: not
a broken run, a run whose provenance says two things were the same when they were
not.

The cost is a process launch, and it is the dominant fixed cost of the whole
audit. The benchmark measures it at **a fixed 454.8 ms**, which is why the audit
is worth **122.2 training runs at the smallest** data size and only
**falls to 39.5 at the largest**: the launch does not scale with the corpus and
everything else does.

The child is the only place in the repository where the tool runs code in a
second process, and it is written to fail loudly. A non zero exit is raised with
the child's stderr attached rather than folded into a "did not move" result,
because a class that silently reports no change when it crashed is worse than no
class at all.

## Alternatives rejected

**Simulate the ordering by sorting on a surrogate hash.** It would run in one
process and it would be theatre: the ordering would be a function of a number
this repository chose rather than of the interpreter, and the most instructive row
in the results table would be measuring itself.

**Sort the feature set in the training code and call the class fixed.** That is
the recommendation the experiment ends on, and applying it to the code under audit
would mean the audit could no longer demonstrate the problem it exists to find.
The class stays, the fix is measured beside it, and a reader can see both.

**Set PYTHONHASHSEED in CI and declare it handled.** It handles it on that
machine. The class exists because a team's laptops, their CI and their training
image are three different machines, and a record that does not carry the seed
cannot tell you which one produced a model.
