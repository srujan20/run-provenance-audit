# ADR-002: The artefact carries two digests, because "reproducible" is two claims

Status: accepted

## Context

The audit compares models. How it compares them decides which classes of change
it can see, which makes the comparison a policy decision rather than an
implementation detail.

The first version hashed the weights printed to nine significant figures. That is
a defensible choice: it is roughly what a float32 export preserves and roughly
what anything downstream can distinguish, and it makes the comparison robust to
noise nobody would notice.

It also hid two classes. A change in reduction order and a change in the sigmoid
kernel both move the model by about one part in ten to the sixteenth, which is
below the ninth significant figure and above zero. The audit reported them
harmless. That is true of a consumer reading three decimals and false of anybody
comparing checksums, and a team that publishes a model digest in a release note
is doing the second.

## Decision

Two digests, both always computed, never collapsed into one boolean inside the
comparison.

`digest` is over the model file's raw bytes: the column order, then the weights
as little endian float64. Little endian explicitly rather than native, so a
digest means the same thing on two architectures.

`rounded_digest(n)` is over the weights printed to `n` significant figures.

The policy names which of the two the verdict is about, and the report prints
both along with the precision. The shipped default is `bytes`, because a
reproducibility claim that quietly means "to nine figures" is the kind of claim
that gets repeated without its qualifier.

## Consequences

The choice is measured rather than argued. Sweeping the comparison across
**6 precisions** shows **8 classes are visible** to the byte comparison, only
**6 are visible at three** significant figures, and the nine figure comparison
**hides 2 of them**. No rounded precision **up to 12 significant figures** sees
every class, so the byte comparison is the only one that does.

That gives the shipped default a reason rather than a preference, and it gives a
team that disagrees a table to disagree with. A team whose consumers read three
decimals can set `precision_claim: rounded` and get a smaller silent count
honestly, because the report says which question it answered.

The policy refuses a precision at or above seventeen significant figures. A
float64 round trips at seventeen, so rounding there is the byte comparison under
another name, and the report would print two identical columns as though they
were two measurements.

## Alternatives rejected

**One digest, over the bytes.** Simpler, and it makes the two stand in classes
look like the data change, which they are not. The magnitudes are three orders of
magnitude apart and a report that flattened them would be inviting the wrong
conclusion.

**One digest, rounded.** What the first version did. It is the choice that hides
the classes a release engineer cares about most, and it hides them silently.

**A relative tolerance on the weight vector instead of a hash.** Closer to what a
numerical person would reach for, and it makes the comparison a distance rather
than an identity. The whole value of a digest here is that it is exact: two runs
either produced the same file or they did not, and every rate in this repository
is a count rather than an estimate because of it. The distance is measured too,
in exp01, and it is reported beside the counts rather than instead of them.
