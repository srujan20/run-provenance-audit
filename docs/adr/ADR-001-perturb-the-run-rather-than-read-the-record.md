# ADR-001: Measure the dependency set by perturbation, rather than reading the run record

Status: accepted

## Context

The obvious way to build a provenance tool is to read run records out of a
tracker and compare them. It is what every reproducibility dashboard does, it
needs no compute, and it integrates with what teams already have.

It also cannot answer the question. A run record contains what the run reported.
It has no way to represent what the run *read*, so a field that is missing is
missing because nobody logged it, and comparing two records tells you the two
runs agreed about the things somebody remembered to write down.

The set of inputs a training run actually has is a different set, and it is
larger than the set anybody logs in a way that is easy to demonstrate and
uncomfortable to look at. The corpus here has **11 classes of change**, of which
**8 of them move the model** and **3 move nothing**, and the classes are the
ordinary ones: a default the caller never passed, an environment variable that
overrode one, the bytes behind a stable path, the iteration order of a set.

## Decision

Change one input at a time, train again, and compare the models.

Each pair lands in one of four cells. The model moved and the record moved:
caught. The model moved and the record did not: a *silent divergence*. The model
held and the record moved: a *spurious divergence*. Neither moved: nothing to
say.

That makes the dependency set a measurement rather than a declaration, and it
makes every claim about a record schema falsifiable by a reader who reruns the
audit.

## Consequences

The tool has to be able to train, which means it needs the code, the data, and
the compute. It is a pipeline tool rather than a dashboard, and it cannot be
pointed at a historical run in somebody's tracker.

It also costs training runs. The audit trains once per replication and once per
class, so at the shipped configuration **the audit takes 1166.0 ms** where **one
run takes 29.5 ms**, which is **falls to 39.5 at the largest** size in the
benchmark. That is a per pipeline cost rather than a per run cost, and the README
says which.

What it buys is the only number in this repository worth having. The record a
tracker gives you out of the box **catches 1 of the eight** classes that move the
model and is **silent on 7 of them**, at **a catch rate of 0.125**. Hashing the
data bytes **rises to 0.375 once** you do it. A record closing over the effective
configuration and the runtime **reaches 1.0 and** stays there, and the same
result is **identical on all 4 corpora**.

The direction of the tracker integration follows from this. `trackers.py` writes
an audit *into* a run rather than reading runs out of one, so the silent class
count sits beside the accuracy in the listing a team already reads.

## Alternatives rejected

**Read runs from a tracker and diff them.** It is the integration everybody
expects and it grades the record against itself. Two runs whose records agree
might have produced the same model or might not, and nothing in the tracker
distinguishes those.

**Static analysis of the training code.** Walk the imports, find every read of
`os.environ` and every module level constant, and produce the dependency set
without running anything. It would be cheap and it would be a set of things the
code *can* read, not of things that reach the artefact. Half the value here is in
the distinction between a class that moves the model by **5.24e-04** and one that
moves it by **a distance below 1e-15**, and no static analysis has an opinion about that.

**Ask the user to declare the dependency set.** Which is what a run record
already is, and the reason the tool exists.
