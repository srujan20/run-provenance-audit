# run-provenance-audit

**A provenance audit for training runs, which measures what a run actually depends on by changing one input at a time, shows that the run record almost everyone ships is silent on most of the changes that move the model, and returns exit 2 rather than a verdict when the same run under an identical record produces more than one model.**

[![ci](https://github.com/srujan20/run-provenance-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/srujan20/run-provenance-audit/actions/workflows/ci.yml)
[![tests 111](https://img.shields.io/badge/tests-111-2a78d6)](#tests-coverage-and-receipts)
[![coverage 99.3%](https://img.shields.io/badge/coverage-99.3%25-2a78d6)](#tests-coverage-and-receipts)
[![readme numbers machine checked](https://img.shields.io/badge/readme%20numbers-machine%20checked-1baf7a)](#every-number-here-is-checked-by-ci)
[![the usual run record catches one of eight](https://img.shields.io/badge/demo-the%20usual%20run%20record%20catches%20one%20of%20eight-e34948)](#the-three-verdicts-on-real-runs)
[![license MIT](https://img.shields.io/badge/license-MIT-52514e)](LICENSE)

## What this solves

- **Your run record is a record of what the run reported, not of what it read.** Of **11 classes of change** applied to one ordinary training run, **8 of them move the model** and **3 move nothing**. The record a tracker gives you out of the box **catches 1 of the eight** and is **silent on 7 of them**, at **a catch rate of 0.125**. Hashing the data bytes, which is the change most teams make first, **hashing the data catches 3** and **rises to 0.375 once** you do it, leaving it **still silent on 5**. Neither is a gap in instrumentation: it is a fact about which inputs the schema is a function of.
- **The changes it misses are the ordinary ones.** A default in the code that the caller never passed. An environment variable a training image sets. The bytes behind a stable path. The iteration order of a `frozenset` of feature names, which depends on PYTHONHASHSEED: across **3 fresh interpreters** the same code produced **3 different column orders** and **3 different models**, whose **losses differ by 4.74e-09** and whose **worst coefficient by 2.83e-06**. Different models, equally good, and nothing downstream would ever notice.
- **Some of it no record can fix, and the tool says so rather than suggesting more logging.** With the initial weights drawn from an unseeded source, **8 replications** of the same run **produced 8 different models** while the most complete record available was **record identical 1.0 of the time**. That is exit 2 and a refusal to grade anything, because a class that moved the model cannot be told apart from one that did not when the model was already moving.

## Executive summary

A training run reads more than anybody logs. It reads the arguments the caller passed, which a tracker records, and then it reads the defaults the caller did not pass, an environment variable, the bytes behind a path, the order a set iterates in, the order a threaded reduction accumulates in, and which implementation of a kernel the installed library happens to ship. Five of those six are read without ever appearing as an argument, which is the ordinary state of a training script rather than a fault introduced for this demonstration.

So this repository does not read run records and compare them. It takes one run over **4000 rows of training data** with **8 features**, changes one input at a time, trains again, and compares the models. Every pair lands in one of four cells: the model moved and the record moved, the model moved and the record did not, the record moved and the model did not, or nothing happened. The second cell has a name worth using, a *silent divergence*, and it is the one the tool exists to find. The third has a name too, a *spurious divergence*, and it is why provenance checks get switched off: the shipped record **fires on 3 where nothing** moved at all.

Graded that way over **4 corpora**, with the answer **identical on all 4 corpora**, the shipped record has a catch rate of one in eight. A record that hashes the data content catches three. A record that also carries the effective configuration after defaults and the environment, a fingerprint of the runtime, and a hash of what the code *means* rather than what it says: that one **closure record catches 8**, is **silent on 0, and** **fires spuriously on 1**. The honest caveat sits beside it rather than three sections later, because eight of eight is a small sample: the interval around that catch rate **reaches 1.0 and** its lower bound, the **interval still reaches down to 0.676**, so what has been shown is that it caught the eight classes somebody thought to try.

The uncomfortable result is what the closure record costs and what it still cannot do. Of its **8 fields**, **4 of them are enough** to catch every class that moves the model, and the field a tracker actually logs is not among them. And no record at all catches an unseeded random draw, because a record is a record of inputs and a draw nobody seeded is not one. **111 tests**, **99.3 percent line coverage**, and `make verify` re-measures every figure quoted in this document, in the defense guide, in the policy file and in five decision records, and fails if any of them has moved.

## Watch it work (about 15 seconds)

![Animated replay: the plan listing every class of change, one run's provenance under each schema, the shipped record graded and exiting 1, and an unseeded run exiting 2 with eight models from eight replays](docs/video/demo.gif)

Every line of terminal text above is real captured stdout from a command that ran, with each segment paced by that command's measured wall time. It is a replay of a captured session rather than a live screen recording, and [`docs/video/manifest.json`](docs/video/manifest.json) lists each command with its exit code and measured duration. Higher quality MP4: [`docs/video/demo.mp4`](docs/video/demo.mp4).

## The three verdicts on real runs

**The record almost everyone ships. Exit code 1.** The replay held, so the grading means something, and most of what moves the model moves nothing in the record.

![Audit report with the verdict badge reading silently-divergent, exit code 1, and the replay panel showing one distinct model from eight replications](docs/screenshots/audit-silently-divergent.png)

```
$ python -m runprov audit --schema basic
verdict: silently-divergent
exit code: 1, comparing artefacts by bytes, 9 significant figures

did the same run produce the same model twice
  replications              : 8
  distinct models, by bytes : 1
  deterministic             : True
$ echo $?
1
```

**Eleven classes, four cells.** This table is the whole repository. The asterisks mark the two rows that are a mechanism reproduced rather than the mechanism itself.

![The class table: eleven classes of change, whether each moved the model, and what each of the three record schemas did about it](docs/screenshots/audit-the-classes.png)

**Silent first, caught second.** The counts, in the order that matters rather than the order a dashboard would choose.

![The counts table: silent, caught, spurious and quiet per schema, with basic silent on seven and closure on none](docs/screenshots/audit-the-counts.png)

**The verdict no better record escapes. Exit code 2.** Same run, unseeded initial weights, the most complete record available, and eight replays that produced eight models.

![The same audit with an unseeded initialisation, verdict badge reading not-determinable, eight distinct models from eight replications](docs/screenshots/audit-not-determinable.png)

```
$ python -m runprov audit --schema closure --nondeterministic --kinds data_cell
verdict: not-determinable
exit code: 2, comparing artefacts by bytes, 9 significant figures
$ echo $?
2
```

[`docs/screenshots/manifest.json`](docs/screenshots/manifest.json) records which report each image came from, the headings it was framed by, and the measured contrast ratio of the verdict badge in it. The capture script fails the run if a badge is invisible or falls below a contrast ratio of 4.5, because the screenshot tool is the only thing in this pipeline that can see pixels.

## Architecture

<img src="docs/diagrams/architecture.svg" alt="Architecture diagram: what a run reads against what its record contains, the three record schemas, the four cells a perturbation lands in, and the three verdicts" width="100%">

<details>
<summary>the diagram source, and why this is a committed image</summary>

There is no mermaid fence here, and that is a decision rather than an omission. GitHub renders mermaid itself, and when it works the source is the picture, which is the better arrangement. It does not always work: a diagram that parses under mermaid versions ten and eleven locally can still come back from GitHub as "Unable to render rich display", which is a failure inside their renderer that nothing in this repository can fix. Three smaller traps pushed the same way. A diagram with HTML labels is not well formed XML, because the labels sit in a `foreignObject` with unclosed `br` tags, and it then displays when injected into a live page and fails silently as an `img src`, with `naturalWidth` 0 and nothing in any console. An `img src` with a percentage width and no intrinsic height leaves the browser without an aspect ratio. And a transparent background is not theme neutral, because light node fills with dark text come out as dark grey on near black in a dark theme.

So `tools/render_diagram.py` emits the SVG by hand, with plain `text` elements, intrinsic dimensions, and one opaque rectangle covering the whole viewBox. It renders identically on GitHub, in an editor preview, in the PDF and offline. The layout it draws, which is the source in the sense that matters:

```diagram-source name=architecture
what the caller passed, and a tracker logs
  the feature list, the learning rate, the shuffle seed
  the path the data came from
  the commit the code was at
  five facts, and the run has more inputs than that

what the code and the machine supplied, and nothing logs
  the defaults the caller never passed
  an environment variable that overrode one
  the bytes behind the path, which can change
  the iteration order of a set of feature names
  the reduction order of a threaded sum
  which kernel a library minor version ships
  each of these moves the model

three records
  basic     commit, declared params, data path
  content   the above, plus the data content hash
  closure   content hash, effective params, runtime fingerprint,
            and the meaning of the code rather than its text

change one input, train again, put the pair in one of four cells
  caught    the model moved and the record moved
  silent    the model moved and the record did not
  spurious  the record moved and the model did not
  quiet     neither moved

three verdicts
  not-determinable    exit 2   the replay produced more than one model.
                               Outranks the others
  silently-divergent  exit 1
  provenance-complete exit 0   and only then
```

Regenerating the image after editing that layout is one command: `python tools/render_diagram.py`.

</details>

The left column is what a run record contains. The right column is what a run reads. Everything below is a measurement of the gap.

## What the measurement told me to throw away

This is the section I would most want reviewed, because two of these were things I had already written down and one was a defect in the comparison the whole repository is built on.

**Rejected: comparing models at nine significant figures.** It is the sensible default, it is roughly what a float32 export preserves, and it hid two of the eight classes. A change in reduction order and a change in the sigmoid kernel each move the model by about one part in ten to the sixteenth, which is below the ninth figure and above zero, so the audit called them harmless. Sweeping the comparison across **6 precisions** is what settled it:

| comparison | classes that moved the model | silent under the shipped record |
| --- | --- | --- |
| 2 figures | 5 | 4 |
| 3 figures | 6 | 5 |
| 4 figures | 6 | 5 |
| 6 figures | 6 | 5 |
| 9 figures | 6 | 5 |
| 12 figures | 6 | 5 |
| bytes | 8 | 7 |

**8 classes are visible** to the byte comparison, only **6 are visible at three** significant figures, and the nine figure comparison **hides 2 of them**. No rounded precision **up to 12 significant figures** sees every class, and the sweep stops there rather than at fifteen because at fifteen a one part in ten to the sixteenth difference sits on the edge of visibility and the row flips between machines. So the shipped comparison is by bytes and the report prints which question it answered, and ADR-002 is the record of it. Reproduce with `python experiments/exp04_the_precision_the_claim_is_made_at.py`.

**Rejected: listing an unseeded initialisation as a class of change.** It was the twelfth row of the table and it was wrong. As a perturbation it asks whether the record noticed the change, and there is no change to notice: nothing about the inputs moved. What it actually asks is whether two runs with identical records can produce different models, and that is the replay instrument's question. Moving it out of the class list is what made the third verdict mean something, and it is why the runtime fingerprint deliberately does not carry a determinism flag: carrying one would have made the audit report that a better record catches an unseeded draw.

**Rejected: an environment perturbation with a constant in it.** The class that overrides the batch size set it to a constant, and that constant happened to equal the batch size of the smaller configuration the test suite uses. On that configuration the perturbation changed nothing and the class was reported harmless, which is the exact failure mode this whole repository is about, reproduced inside its own test fixture. The value is derived from the configuration now, and the lesson is that a perturbation which cannot move the model makes its own result meaningless.

**Kept: `unused_param`, which fires on every schema.** A parameter that is logged and read by nothing is the cheapest possible spurious divergence and it is what happens when a flag outlives the code path it fed. It stays because the closure record's one remaining spurious class is a genuine cost of closing over the effective configuration, and deleting the row would make the record look free.

## Method: what each record schema is a function of

A schema is a function of the fields it carries, and that bounds what it can possibly notice, whatever tooling sits on top. The table is mechanical rather than a matter of opinion.

| Schema | Carries | May therefore notice | May not notice |
| --- | --- | --- | --- |
| `basic` | the commit, the declared parameters, the data path | a parameter the caller changed, and any edit to any tracked file | anything the caller did not pass, and any change to the bytes behind the path |
| `content` | the above, plus a hash of the data bytes | the data changing under a stable path | a default, an environment variable, or anything about the machine |
| `closure` | the data hash, the effective parameters, a runtime fingerprint, and the meaning of the code | every class perturbed here | a class nobody thought to perturb, and anything that is not an input at all |

That last cell is the honest boundary and it is the one this repository ends on rather than the one it started from.

### The whole result, as a table

The same table the screenshot above shows, in text, because a table a reader can search and a screen reader can read is worth having twice. An asterisk marks a class that is a mechanism reproduced rather than the mechanism itself.

| class of change | model moved | basic | content | closure | what it stands for |
| --- | --- | --- | --- | --- | --- |
| `data_cell` | yes | silent | caught | caught | one cell of the training data changed under the same path |
| `data_row_order` | yes | silent | caught | caught | the same rows delivered in a different order |
| `config_declared` | yes | caught | caught | caught | the caller passed a different learning rate |
| `config_default` | yes | silent | silent | caught | a default in the code changed, and the caller passed nothing |
| `env_batch_size` | yes | silent | silent | caught | the training image set an environment variable |
| `hash_seed` | yes | silent | silent | caught | a different PYTHONHASHSEED, so a feature set iterates differently |
| `reduction_chunk` * | yes | silent | silent | caught | a different reduction order, standing in for a thread count |
| `kernel_version` * | yes | silent | silent | caught | a different kernel, standing in for a library minor bump |
| `code_comment` | no | spurious | spurious | quiet | a comment added to a module the run imports |
| `unrelated_file` | no | spurious | spurious | quiet | a file the run never imports was edited |
| `unused_param` | no | spurious | spurious | spurious | a parameter that is logged and read by nothing was changed |

Read down the `basic` column: one `caught` and seven `silent`, and the one it caught is the one class where the caller changed a value they had passed explicitly. Read down `closure`: no `silent` at all, and the single `spurious` is a parameter that is logged and used by nothing, which is a fact about the parameter rather than about the schema.

### The one exact instrument, and what makes the rest measurements

Two models are compared by hashing them, so the comparison is exact: two runs either produced the same file or they did not. Every rate here is therefore a count rather than an estimate, and a class that moved the model moved it in a sense nobody can argue with.

The caveat belongs beside that rather than three sections later. A count over eight classes is a small sample, so the closure record's perfect score comes with an interval whose lower bound is 0.676, and the tool never describes one schema as better than another unless that interval says so. What has been measured is that the closure record caught the eight classes somebody thought to try, which is a different and weaker claim than the one a catch rate of 1.0 invites.

### The magnitudes, because a boolean is not enough

A class that moves the model by half a percent and a class that moves it by one part in ten to the sixteenth are both "the model moved". Reporting them in the same column without the magnitude invites a reader to treat them as the same finding.

| class of change | relative distance between the two models |
| --- | --- |
| data_cell | 5.24e-04 |
| data_row_order | 2.30e-02 |
| config_declared | 6.17e-03 |
| config_default | 2.13e-02 |
| env_batch_size | 2.50e-02 |
| reduction_chunk | below 1e-15 |
| kernel_version | below 1e-15 |
| code_comment | none |
| unrelated_file | none |
| unused_param | none |

The smallest of the real classes **moves the weights by 5.24e-04**; the two stand ins **move them by a distance below 1e-15**, which is about one unit in the last place. The stand in rows are a band rather than a number on purpose, and the reason is a reproducibility failure in this experiment itself: a last bit distance is a property of one summation order on one build of numpy on one architecture, so quoting it exactly is a receipts check that fails on another machine for an honest reason. Both are exact and only one of them is a difference anybody downstream could see, which is why the two rows are marked as stand ins in every table and in the report itself. Reproduce with `python experiments/exp01_do_the_changes_reach_the_model.py`.

### Which field of the record is actually doing the work

A team told to record all of it will record some of it, so the useful question is which fields to add first. For each class the audit already knows which fields of the closure record differ, so coverage is a set cover on a table nobody has to guess at.

| closure field | classes it catches alone | classes it fires on where nothing moved |
| --- | --- | --- |
| runtime | 3 | 0 |
| data_content_hash | 2 | 0 |
| effective_params | 2 | 1 |
| declared_params | 1 | 1 |
| effective_batch_size | 1 | 0 |

The runtime fingerprint **catches 3 classes on its own** and is the first thing to add. Of the **8 fields** the closure record carries, **4 of them are enough** to cover every class that moves the model, and `declared_params`, which is the field a tracker actually logs, is not one of the four. **3 of the closure fields never** moved for any class here, and the semantic code hash is one of them: it exists to hold still while a comment moves, and holding still is what it did. The greedy cover is checked against an exhaustive search over all subsets, because greedy set cover is not optimal in general and a claim that a set is minimal should not rest on an algorithm that does not promise it. Reproduce with `python experiments/exp05_which_field_is_doing_the_work.py`.

## Tech stack

| Technology | Role in this project | Why chosen here |
| --- | --- | --- |
| Python 3.11, 3.12, 3.13 | the whole tool | it has to install next to a training pipeline, and the suite runs on all three because it asserts identities rather than values |
| numpy | the corpus, the model, and the reductions two of the classes are about | the only place randomness enters, and the library whose pairwise summation makes the reduction order class a real mechanism rather than a simulation |
| PyYAML | the policy file | which classes are perturbed and at what precision are the two things that decide a verdict, so they cannot live in code where a reader has to trust a diff to find them |
| `ast` from the standard library | the semantic code hash | hashing what the code means rather than what it says is thirty lines of tree walking, and ADR-003 covers why a regex over comments is not the same thing |
| `subprocess` | the PYTHONHASHSEED class | the seed is fixed when an interpreter starts, so there is no honest way to exercise it from inside one. ADR-005 covers what that costs |
| MLflow, optional | exporting a finished audit into a run | the integration worth having goes the other way from the obvious one: a tracker cannot tell you what a run read, so the audit writes its silent class count into the listing a team already reads |
| pytest, pytest-cov | **111 tests**, **99.3 percent line coverage** | every row of the results table is asserted here rather than produced by an experiment nobody reruns, and the expectations are written out rather than derived from the code under test |
| ruff | lint and format, on `src`, `tests`, `tools`, `experiments` and `benchmark` | one tool, one config, and no argument about style in review |
| GitHub Actions | three Pythons, the tool run through its own action, then a pinned receipts job | the matrix catches an optional dependency imported at module scope; the action job asserts both non zero verdicts, since a step that only ever sees exit 0 is not testing an exit code |
| GitHub Actions composite action | distribution | `action.yml` makes this five lines in another repository, which is the difference between a demo and a tool |
| Playwright with Chromium | the report screenshots in `tools/` | the only way to check that a verdict badge is legible is to look at the pixels, and the capture asserts a contrast ratio before it saves |
| ffmpeg | the replay video | paced by measured wall time from a captured session, so the video cannot drift from the behaviour |
| matplotlib | the cost chart, in the evidence extra | drawn from `benchmark/results/audit_latency.json` and never by hand |
| cmark-gfm with Chromium | the defense guide PDF | one markdown source, two renderings, no second copy of the text to keep in step |

## Quickstart

Prerequisites: Python 3.11, 3.12 or 3.13, and `git`. No API keys, no tracking server, no GPU, and no network access at runtime.

```bash
git clone https://github.com/srujan20/run-provenance-audit.git
cd run-provenance-audit
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python -m runprov plan                               # every class of change, and what each stands for
python -m runprov record --fields                    # one run's provenance under each schema
python -m runprov audit --schema basic               # the record everybody ships. Exit 1
python -m runprov audit --schema closure             # the record that closes over it. Exit 0
python -m runprov audit --nondeterministic --kinds data_cell   # exit 2, and no schema fixes it
make verify                                          # lint, the suite, and every published figure re-measured
```

`make help` lists every target. Everything is seeded and deterministic and nothing reaches the network, so any figure in this document can be reproduced from a fresh clone rather than taken on trust.

To audit your own pipeline, the policy file describes the run and the classes are already written. What has to change is the training function the audit calls:

```bash
cp configs/policy.yaml my-policy.yaml       # then set your rows, features, declared params and precision
python -m runprov plan --policy my-policy.yaml
python -m runprov audit --policy my-policy.yaml --schema closure --json out.json
```

The honest limit is here rather than at the bottom of the page: this repository audits the training run in `src/runprov/training.py`, and pointing it at yours means replacing that function. What transfers without any work is the method, the class list, and the record schemas; what does not is a plug and play integration, and ADR-001 says why a version that read runs out of a tracker instead would answer a different question.

In another repository, as a step:

```yaml
- uses: srujan20/run-provenance-audit@v1.0.0
  with:
    policy: configs/policy.yaml
    schema: basic
    silently-divergent-fails: "false"    # exit 1 warns rather than blocks, while you add fields
```

`action.yml` is a composite action, and the reason it exists rather than a bare `run:` line is the ordering between the two non zero exit codes. Exit 2 means the pipeline is nondeterministic, which somebody can fix this afternoon by seeding a generator, so it fails the step by default. Exit 1 means the record has silent classes, which is the state almost every team is in on the day they adopt this, so it defaults to a warning annotation. That is the opposite default from the sibling repositories in this portfolio and it is deliberate. Exit 3 and 4 always fail, because they mean the audit did not run.

## Performance under load

Method: `benchmark/bench_audit.py` times one training run, one build of all three records, and the whole audit, at four corpus sizes **from 500 rows** **out to 4000 rows**. The corpus is built outside the timed region, because constructing it is not work the audit does per run. **5 timed repeats** per size after one untimed warm up. Hardware: 2 vCPU, 7 GB RAM container, and the interpreter the benchmark recorded for itself, **Python 3.11.15**.

![Two panes: one training run, one record build and the whole audit plotted against corpus size on a log scale, and the audit to run ratio falling as the corpus grows](docs/charts/audit-cost.png)

| rows | one run p50 ms | three records p50 ms | whole audit p50 ms | audit over run |
| --- | --- | --- | --- | --- |
| 500 | 4.4 | 10.8 | 533.3 | 122.2 |
| 1000 | 7.7 | 14.0 | 662.1 | 86.2 |
| 2000 | 15.3 | 19.2 | 852.5 | 55.7 |
| 4000 | 29.5 | 31.4 | 1166.0 | 39.5 |

At the largest size **one run takes 29.5 ms** and **the audit takes 1166.0 ms**, which is **falls to 39.5 at the largest** against **122.2 training runs at the smallest**. The ratio falls because the audit pays **a fixed 454.8 ms** that does not scale with the corpus: the PYTHONHASHSEED class launches two interpreters, and an interpreter launch costs the same whatever the data size.

By arithmetic the audit should be worth about nineteen training runs, and when it was first measured it was worth seventy six. The difference was the content hash. It is a property on a frozen dataclass, so it was recomputed on every access, serialising four thousand rows to canonical text each time, and the audit reads it twice per class of change. Memoising it halved the whole audit. That is why the record build column is in the table at all: at the largest size **records cost 31.4 ms**, which is more than the training run they describe, and hashing the data is the expensive part of provenance rather than a rounding error on it.

Where it degrades, honestly. The model is a per epoch Python loop over minibatches, chosen so a reader can check what the code depends on against the source rather than against a framework's documentation. A real pipeline's training run is minutes rather than milliseconds, which moves the ratio the right way for the audit and the wrong way for the wall clock: nineteen runs of a twenty minute job is a nightly, not a per commit check. The class list is selectable for exactly that reason, and the field ranking above is the guide to which subset buys the most.

## Tests, coverage, and receipts

**111 tests** and **99.3 percent line coverage**, measured with `pytest --cov=runprov`. The suite needs no network, no tracking server and no fixtures downloaded from anywhere: the corpus is generated from a seed, so a clean clone reproduces every figure.

The most valuable test in the suite is the one that pins the whole results table. `test_each_class_lands_in_the_cell_it_is_meant_to` carries an expectation for all eleven classes against all three schemas, written out rather than derived from the code under test, because a table derived from the behaviour it checks agrees with any behaviour that code happens to have.

Two more are written to fail in both directions. The reduction order and kernel classes are asserted to move the bytes *and* to leave the ninth significant figure alone, because a test that only checked the bytes differ would pass on a change that moved the model materially, and the claim is the narrower one. And the two sigmoid formulations are asserted to agree to within 1e-12 and to differ, since a kernel that disagreed materially would be modelling a bug rather than a version bump.

### Every number here is checked by CI

A README quotes a measurement, the code changes, the number stays, and a year later the document is confidently wrong. So the numbers in this file are not maintained by hand:

```bash
make receipts     # or: python tools/collect_metrics.py --skip-tests && python tools/check_numbers.py --strict
```

`tools/collect_metrics.py` runs the suite, reads its machine readable reports, runs all five experiments, reads the benchmark's JSON, and writes every resulting value to `docs/metrics.json`. `tools/check_numbers.py` then checks it both ways. Nothing in either file types a number.

Three properties of the check matter more than the idea of it, and each one is there because the version without it failed to catch something:

- **Values are pinned to the phrase that makes the claim, not to the file.** A metric registers an anchor such as `"catches {} of the eight"`, and the check requires that exact string with the value substituted in. Searching a long document for a short number always succeeds, which is how a sentence quoting the wrong figure survives a check that reports "every number matches".
- **An anchor with no placeholder in it is refused at collection time.** Such an anchor matches whatever the document says regardless of the value, which is a guard that cannot fail.
- **The reverse direction is load bearing in CI.** The forward check catches a deleted figure. The reverse check reports any number in the prose that no metric explains, and `--strict` makes that a failure. Fenced blocks, inline code, HTML attributes and link targets are excluded, so an example invocation may contain a made up count without training the reader to ignore the section.

The number scanner has been wrong twice, in both directions, and both fixes are in the file. It had no leading minus, so a correlation published as a negative number was scanned as its magnitude and matched nothing. Then it had no exponent, so a magnitude published as `5.24e-04` was scanned as the two tokens `5` and `04` and the repository's own measurement was reported as unexplained twice over.

One family of figures is deliberately not re-measured on every push: the timing table. A duration measured on a GitHub runner is a different measurement from one measured on the machine described above, so re-timing in CI would fail the check for the honest reason that the hardware changed. `benchmark/results/audit_latency.json` is the measurement, it is committed, `make bench` rewrites it, and its diff gets reviewed like any other file.

Every table above is guarded cell by cell, which is deliberately a weaker claim than the prose anchors: a cell is checked for its value appearing as a table cell, not for appearing in its own row. Guarding the row label too would mean generating this document rather than writing it.

## Architecture Decision Records

Full records in [`docs/adr/`](docs/adr/):

- [ADR-001: measure the dependency set by perturbation, rather than reading the run record](docs/adr/ADR-001-perturb-the-run-rather-than-read-the-record.md). Why a tool that read runs out of a tracker would grade the record against itself, and what perturbing costs instead.
- [ADR-002: the artefact carries two digests, because "reproducible" is two claims](docs/adr/ADR-002-two-digests-because-reproducible-is-two-claims.md). The comparison that hid two classes, and the sweep that settled the default.
- [ADR-003: the closure record hashes what the code means, not what it says](docs/adr/ADR-003-hash-what-the-code-means-not-what-it-says.md). Why a commit hash fires on runs where nothing happened, and why position attributes are excluded from the tree dump.
- [ADR-004: `not-determinable` outranks `silently-divergent`](docs/adr/ADR-004-not-determinable-outranks-silently-divergent.md). The ordering rule, and why the composite action's default is the opposite of its siblings.
- [ADR-005: the hash seed class launches a fresh interpreter](docs/adr/ADR-005-the-hash-seed-class-launches-an-interpreter.md). The one class that cannot be exercised in process, and the fixed cost it puts on every audit.

## Intentionally out of scope

- **Auditing a run that has already happened.** This tool trains, so it needs the code, the data and the compute. Pointing it at a historical run in a tracker is the integration everybody expects and it would grade a record against itself. Trigger to reconsider: a tracker that stored the inputs rather than the report of them, at which point the perturbation could be replayed rather than rerun.
- **Deciding whether a changed model is a worse model.** The audit reports that two runs produced different files. Whether the difference matters needs an evaluation set and a threshold, both of which are properties of a pipeline this repository cannot see. The relative distance is reported so the question can be asked, and it is not answered here.
- **Frameworks.** The run is numpy. A PyTorch or TensorFlow run has more sources of nondeterminism, not fewer, and the classes here are the ones that exist in any language: defaults, environment, data bytes, iteration order, reduction order, library version. Trigger: a framework whose determinism flags are stable enough that the classes could be enumerated rather than guessed at.
- **Enumerating every class of change.** The audit perturbs eleven and the report says so in the sentence that gives the verdict. A class nobody thought of is invisible to a tool built on a list, and the interval on the catch rate is the honest expression of that.
- **Repairing a record.** The tool names the fields that would have caught each class and stops. Writing them into somebody's logging call is a change to their code, and a tool that edited the pipeline it was auditing would be worse than the record it replaced.
- **Distributed and multi node training.** Gradient reduction across ranks adds its own ordering and its own nondeterminism, and the single process reduction order class here is a stand in for the mechanism rather than a model of a collective.

## Security and compliance

- **Secrets.** There are none to handle. No credential is read from a config file or from the environment, no network call is made at runtime, and a hygiene test walks `src`, `experiments` and `benchmark` asserting that no network library is imported anywhere, so the offline claim is enforced rather than promised.
- **What is never logged.** Reports carry hashes, counts, class names and timings. No row of training data and no feature value leaves the process: the audit works on digests and their comparison. A provenance report that quoted the rows it found suspicious would be a data export with a dashboard on top.
- **The one sensitive input is the training data.** Auditing a real pipeline means the tool reads production data in order to hash and train on it, which is why it is designed to run inside the environment that already has it rather than to pull it somewhere else. The optional tracker export sends counts and digests and never a row.
- **The policy artifact is reviewable and inert.** `configs/policy.yaml` is YAML loaded with `safe_load`, so a policy file cannot execute code, and a precision or class change shows up as a readable one line diff in a pull request.
- **The subprocess is the one place code is executed elsewhere.** It runs a fixed script string with `sys.executable`, no shell, and arguments passed as JSON. Nothing from a policy file reaches a command line.
- **No pickles anywhere.** Reports are JSON, text and HTML, the policy is YAML, and the model is a numpy array serialised to explicit little endian bytes. Nothing this tool reads can execute code.
- **Supply chain.** Two runtime dependencies: numpy and PyYAML. MLflow, Playwright, matplotlib and cmark-gfm are all behind extras, so a consumer running this in their own pipeline installs none of them.
- **Data.** The corpus is generated from a seeded process with a declared labelling rule. No customer data, no scraped content, no licensing question, and no personal data of any kind passes through this repository.

## Failure modes

| Failure | Detection | Behaviour | Recovery |
| --- | --- | --- | --- |
| The run is nondeterministic | Replayed under an identical record before anything else is measured | Exit 2 and the verdict `not-determinable`, with the count of distinct models. No class is graded | Seed every generator the run touches. This is the one failure a better record cannot fix |
| A class moves the model and not the record | The perturbation instrument, per class | Exit 1, with the class named and the field that would have caught it in the ranking | Add the field. exp05 reports which one buys the most |
| A record fires where nothing moved | The same instrument, in the other direction | Reported as spurious rather than ignored, because this is why provenance checks get switched off | Stop logging the inert parameter, or hash the code's meaning rather than its text |
| One replication requested | Validated at policy load, before anything is computed | Refused. A determinism check needs two runs, and with one the tool would report every run reproducible | Set at least two. Eight is the shipped value |
| A precision at or above float64's round trip | Validated at policy load | Refused, because rounding there is the byte comparison under another name | Pick a precision below seventeen, or set the claim to `bytes` and stop rounding |
| A batch size at or above the row count | Validated at policy load | Refused, because the training clamps the batch to the data and the environment class would then be a no op | Lower the batch or raise the row count. This refusal exists because the class was once reported harmless for exactly this reason |
| A feature that is not in the dataset | Explicit in the column selection | Exit 4, naming the columns that are missing | Fix the feature list. Silently dropping it would make every published figure a statement about a smaller model |
| The child interpreter crashes | Its exit code is checked | Exit 4 with the child's stderr attached | Read the message. A class that silently reported no change when it crashed would be worse than no class |
| An environment variable that is not an integer | Explicit in the batch size resolution | Exit 4, naming the variable | Fix the variable. Falling back to the default would hide exactly the class this tool is about |
| Flaky figures across re-runs | Not possible by construction for a seeded run, and detected by the replay for an unseeded one | Identical inputs always produce identical figures, or exit 2 says why not | If a figure changes, the inputs changed, or the run is the thing being reported on |

## Hardest problem solved

Three, and the first is the one I would want to be asked about, because it is a defect in the comparison everything else in this repository is measured with.

### A comparison that hid the classes it was there to find

The audit compares two models by hashing them. The first implementation hashed the weights printed to nine significant figures, which is a defensible choice and is roughly what a float32 export preserves.

Two classes then reported as harmless: a change in reduction order and a change in the sigmoid kernel. Both are stand ins for things that happen constantly in real pipelines, a thread count and a library minor bump, and both move the model by about one part in ten to the sixteenth. That is below the ninth significant figure and it is not zero.

What surfaced it was not a failing test. It was that the two rows had `moved: no` in a table where every other input change had `moved: yes`, and I could not construct an argument for why a reduction order would leave a float sum bit identical. The arithmetic says it cannot, so the measurement was wrong rather than the mechanism.

The fix is two digests, always both computed, with the policy naming which one the verdict is about. The sweep that justifies the default came afterwards and is in the README above: no rounded precision up to fifteen figures sees every class. The lesson I would carry is that a comparison is the one piece of code every measurement passes through, so a defect in it is invisible in every individual result and visible only in the shape of the table.

### A perturbation that was not a perturbation

`unseeded_init` was the twelfth class. It flipped the training to draw its initial weights from an unseeded global source, and the audit dutifully reported which schemas noticed.

The closure schema noticed, because I had put a `deterministic` flag in the runtime fingerprint. So the table said that a record which carries enough runtime detail catches an unseeded initialisation, which is the single thing a record cannot do, and it said it in the row that exists to make that point.

The mistake is category rather than arithmetic. A perturbation asks whether the record noticed a change, and here nothing about the inputs changed: the same code with the same arguments produced two different models. That is the replay instrument's question, and the replay instrument already existed and already answered it correctly.

So the class moved out of the list and into a constructor, the determinism flag came out of the fingerprint with a comment saying why, and the verdict ordering in ADR-004 followed from it. What I would defend is the general shape: when a tool reports that a fix works, check whether the fix is a thing the tool made up.

### A test fixture that reproduced the bug it was testing for

The class that overrides the batch size through an environment variable set it to a literal constant. The shipped configuration uses a larger batch, so the class moved the model and everything looked right.

The test suite runs on a smaller configuration to stay fast, and its batch size happens to be that same constant. So in the suite the perturbation set the batch size to the value it already had, the model did not move, and the class was reported harmless.

That is the exact failure this repository is about, reproduced inside its own fixture: a measurement that reported no effect because the thing being changed was not actually changed. It surfaced as a failing expectation rather than as a wrong number, which is the only reason it was cheap, and the only reason the expectation existed is that the results table is asserted row by row rather than as a count.

The fix derives the value from the configuration. The lesson is narrower than the story: do not write a constant in a place where the value has to differ from another one, and assert the table rather than its total.

## Future work

- **Point it at a real training script.** The audit calls one function, and everything above the training call transfers unchanged. First metric to watch after adoption: the silent class count under whatever record the team already writes, because that number is the size of the gap between what they log and what they run.
- **Add classes for a framework's own nondeterminism**, where the list is longer and the mechanisms are documented: cuDNN algorithm selection, atomics in a scatter reduction, and the order a data loader's workers return batches in.
- **Report the field ranking as an ordered instruction**, not a table, so a team is told which single field to add first and what it would have caught. The set cover already computes it and the report currently prints the table.
- **Measure a class the audit cannot see**, by construction, and publish the interval on the catch rate beside it. The claim that a record catches everything is bounded by the imagination of the person who wrote the class list, and the honest way to show that is to add a class late and see whether the previous conclusion survives.
- **Before real production use**: seed every generator so the replay holds, set the precision claim from what your consumers actually read rather than from the **bytes** default here, and pick the class subset from the field ranking rather than running all eleven on a job that takes twenty minutes.
- **First metric to watch after adoption**: the ratio of spurious to silent classes. A team that fixes silent classes by logging everything will drive the spurious count up, and the point at which people start ignoring the check is a number they can see coming.
