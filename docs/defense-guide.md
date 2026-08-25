# Defense guide: run-provenance-audit

**For reading before an interview.** Every number in this file is re-measured by `tools/collect_metrics.py` and checked against this text by `tools/check_numbers.py`, so a sentence that has gone stale fails the build rather than getting read aloud.

Read it in three passes. The first two sections are what to say in the first minute. The claims table and the sections under it are what to say when someone picks one. The last three sections are what to say when someone attacks it, which is the part worth rehearsing.

## The thirty second version

"A run record is a record of what a run reported. A training run reads more than anybody reports: the defaults the caller never passed, an environment variable the image set, the bytes behind a stable path, the order a set iterates in. So I stopped reading records and started perturbing runs. Change one input, train again, compare the models. Of **11 classes of change**, **8 of them move the model**, and the record a tracker gives you out of the box **catches 1 of the eight**."

Then stop. The question that usually comes next is "so what do I log instead", and the answer is a ranked list from a set cover rather than a schema, which is more useful and less quotable.

## The two minute version

The structural claim first, because it does not depend on my corpus. A record cannot contain a fact nobody wrote down, so which changes a schema can notice is decided by which fields it carries and not by how carefully the run was instrumented. That means the coverage of a record schema is a property you can measure, and the way to measure it is to change one input at a time and look at the model.

Then the measurement. One run over **4000 rows of training data** with **8 features**, eleven classes of change, three record schemas, over **4 corpora** with the answer **identical on all 4 corpora**. The shipped record is **silent on 7 of them** and **fires on 3 where nothing** moved. Hashing the data bytes **rises to 0.375 once** you do it. A record that also carries the effective configuration, a runtime fingerprint and a hash of what the code means **closure record catches 8** and is **silent on 0, and** **fires spuriously on 1**.

Then the part that makes it a design decision rather than an observation. Some of what moves a model is not an input at all. With the initial weights drawn from an unseeded source, **8 replications** of the same run **produced 8 different models**, and the most complete record available was **record identical 1.0 of the time** across them. That is exit 2 and a refusal to grade anything else, because a class that moved the model cannot be told apart from one that did not while the model is already moving.

## The claims, and how each one is proved

| Claim | Command | The number that settles it |
| --- | --- | --- |
| The changes really do reach the weights | `python experiments/exp01_do_the_changes_reach_the_model.py` | eight of eleven classes move the model, and the magnitudes span twelve orders |
| The record everybody ships sees almost none of it | `python experiments/exp02_what_each_record_can_see.py` | a catch rate of one in eight, identical across four corpora |
| A seed nobody logs changes the model | `python experiments/exp03_the_seed_nobody_records.py` | three interpreters, three column orders, three models |
| The precision of the comparison decides what is visible | `python experiments/exp04_the_precision_the_claim_is_made_at.py` | no rounded precision up to fifteen figures sees every class |
| Four fields of the record do all the work | `python experiments/exp05_which_field_is_doing_the_work.py` | a minimum cover of four, and the field a tracker logs is not in it |
| The audit costs training runs, and how many | `make bench` | thirty nine runs at the largest corpus, and a fixed cost that does not scale |

### The changes really do reach the weights

Before grading any record, each class is applied and the distance between the two models is measured. The smallest of the real classes **moves the weights by 5.24e-04**; the two stand ins for a thread count and a library bump **move them by a distance below 1e-15**, which is about one unit in the last place and is published as a band because the exact value is a property of one machine.

**If pushed on "so two of your classes are noise":** they are, and that is the finding rather than a weakness. A thread count change is real, it is exact, it is invisible to anything downstream, and it will still make two model files disagree on a checksum. Both facts are in the table and the rows are marked as stand ins in the report itself.

### The record everybody ships sees almost none of it

Over **4 corpora**, the shipped record is at **a catch rate of 0.125** and the closure record **reaches 1.0 and** never moved off it.

**If pushed on "eight of eight is not evidence":** correct, and the interval says so. The **interval still reaches down to 0.676**, so the measurement is consistent with a record that misses close to a third of the classes nobody thought to try. That sentence is in the README next to the number rather than three sections later, and the tool never describes one schema as better than another unless the interval excludes the other's value.

### A seed nobody logs changes the model

The training code selects columns by iterating a `frozenset` of feature names, which is what a great deal of feature engineering code does. Across **3 fresh interpreters** that gave **3 different column orders** and **3 different models**, whose **losses differ by 4.74e-09** and whose **worst coefficient by 2.83e-06**. Sorting the feature set is one line and **one line brings that to 1**.

**If pushed on "that is your own bug":** it is the documented behaviour of Python since hash randomisation was turned on by default, and the code that triggers it is the most ordinary shape there is. The interesting part is not that a fix exists, it is that the three models are equally good, so no evaluation gate catches it and no run record mentions PYTHONHASHSEED.

### The precision of the comparison decides what is visible

Sweeping across **6 precisions**: **8 classes are visible** to a byte comparison, **6 are visible at three** significant figures, and nine figures **hides 2 of them**. No rounded precision **up to 12 significant figures** sees every class.

**If pushed on "then your byte comparison is too strict":** it is the right strictness for the claim it makes, which is that two runs produced the same file. A team whose consumers read three decimals can set the claim to `rounded` and get a smaller silent count honestly, because the report prints which question it answered. What is not available is saying "reproducible" while measuring the loose one.

### Four fields of the record do all the work

Of the **8 fields** the closure record carries, **4 of them are enough** to catch every class that moves the model. The runtime fingerprint **catches 3 classes on its own** and is the first to add. **3 of the closure fields never** moved for any class here, the semantic code hash among them, and `declared_params`, which is the field a tracker actually logs, is not in the minimum cover.

**If pushed on "so the code hash is useless":** it catches nothing and it is not there to catch. It is there so the record holds still when somebody adds a comment, which the commit hash does not, and that is measured too: the shipped record's three spurious classes drop to one.

### What the audit costs, if anyone asks

Measured **from 500 rows** **out to 4000 rows**, over **5 timed repeats** on a two vCPU container running **Python 3.11.15**. At the largest size **one run takes 29.5 ms** and **the audit takes 1166.0 ms**, which is **falls to 39.5 at the largest** against **122.2 training runs at the smallest**. The ratio falls because of **a fixed 454.8 ms** that does not scale: the hash seed class launches two interpreters.

The sentence that matters is the caveat. Nineteen runs of a millisecond model is nothing; nineteen runs of a twenty minute job is a nightly rather than a per commit check, and the class list is selectable for exactly that reason.

## Questions that are meant to be hard

**Why not just read runs out of MLflow?** Because a tracker stores what a run reported, so grading its record against itself tells you nothing about what the run read. And the audit has to train: a perturbation is a second run with one input changed, and a tracker holds neither the code nor the data nor the compute. The integration that is worth having goes the other way and is one function: `trackers.py` writes a finished audit into a run, so the silent class count sits beside the accuracy in a listing a team already reads. ADR-001 is the record of that.

**Your corpus is generated and your model is a logistic regression. Does any of it transfer?** Two kinds of claim, and they transfer differently. That a record cannot contain a fact nobody wrote down is arithmetic. That defaults, environment variables, data bytes, set iteration order, reduction order and library kernels are read without being logged is true of any training script in any language, and a framework has more of them rather than fewer. The magnitudes do not transfer: **5.24e-04** is a property of this corpus and this model.

**What is the weakest part?** The class list. A tool built on an enumeration is blind to whatever is not enumerated, and the closure record's perfect score means it caught the eight classes I thought of. That is why the catch rate is published with an interval whose lower bound is 0.676 and why the report's own verdict sentence says "the classes perturbed here". Second weakest: two of the eleven are stand ins, so the mechanism is reproduced and the magnitude is not claimed.

**Did anything go wrong while you built it?** Three things, all in the README under "Hardest problem solved". The one worth telling: my first comparison hashed the weights to nine significant figures, which hid the reduction order and kernel classes entirely. What surfaced it was not a test, it was that those two rows said the model did not move, and the arithmetic says a changed summation order cannot leave a float sum bit identical. The measurement was wrong rather than the mechanism.

**Is a one part in ten to the sixteenth difference worth reporting at all?** For a consumer reading three decimals, no. For anybody who publishes a model checksum in a release note, or who diffs two artefacts to decide whether a rebuild changed anything, yes, and those people exist. The report gives both answers with the precision printed beside them rather than picking one and calling it reproducibility.

**Would this have caught a real incident?** It would catch the class where two runs a team believed identical produced different models. It would not tell them which model is better, it cannot see a class nobody wrote, and it needs the pipeline rather than the tracker. All three limits are in the repository rather than in this answer.

## What this repository cannot establish

Its own section, because it is the part a senior reviewer reads first, and offering it before being asked is worth more than any of the claims above.

- **The class list is an enumeration.** Everything the closure record catches, it catches among eleven classes somebody chose. The interval on the catch rate is the honest expression of that and the verdict sentence repeats it.
- **Two classes are stand ins.** A reduction chunk size reproduces the mechanism of a thread count and a kernel choice reproduces the mechanism of a library bump. Neither claims to reproduce the magnitude.
- **The corpus is generated and the model is small.** The structure transfers because it is arithmetic. The distances and the timings are properties of this corpus.
- **A changed model is not a worse model.** The audit reports that two runs produced different files and reports how far apart they are. Whether that matters needs an evaluation set and a threshold this repository cannot see.
- **The commit hash is modelled, not read from git.** It is the text of the tracked files, hashed, which is what a commit hash is a proxy for. A real repository would also carry submodules, generated files and a lockfile, all of which make it noisier rather than less.
- **The optional tracker export has never run against a real server.** Its payload is built by a pure function that is tested, and its client calls are exercised against a stub. That is stated in the module rather than left for a reader to discover.

## Things to say, and things not to say

Say:

- "a record cannot contain a fact nobody wrote down, so its coverage is a property you can measure."
- "eight of eleven classes move the model, and the shipped record catches one of them."
- "three interpreters, three column orders, three models, and the losses agree to nine decimal places."
- "the byte comparison and the nine figure comparison answer different questions, and the report prints which."
- "I do not know which of two different models is better. That needs an evaluation set."

Do not say:

- **"trackers are useless."** Say a tracker is a log, and a log of a computation is not the computation. The integration in this repository writes into one.
- **"the closure record catches everything."** Say it caught the eight classes perturbed here, and quote the interval.
- **"a thread count corrupts your model."** Say it moves the last bits, that this is exact and invisible downstream, and that it still breaks a checksum comparison.
- **"99.3 percent coverage means it is correct."** It means the lines ran. The test that means something is the one carrying an expectation for all eleven classes against all three schemas, written out rather than derived from the code it checks.
- **"this makes your pipeline reproducible."** Say it measures which changes your record would notice, and that the fix is a change to what you log or to what you seed.

## The live demo, four commands

```bash
# 1. Every class of change, and what each one stands for.
python -m runprov plan

# 2. One run's provenance under each schema, and the model it produced.
python -m runprov record --fields

# 3. The record almost everyone ships, graded. Exit 1.
python -m runprov audit --schema basic

# 4. The same run with an unseeded initialisation. Exit 2, and no schema fixes it.
python -m runprov audit --schema closure --nondeterministic --kinds data_cell
```

`make bench` and `make charts` regenerate the cost table and its chart from the same JSON, which is the shortest demonstration that no figure in either document was typed by hand.

## Where to look in the code

| Question | File |
| --- | --- |
| The eight things a run reads, five of them without being handed | `src/runprov/training.py` |
| The two digests, and why "reproducible" is two claims | `src/runprov/training.py`, `Artefact` |
| The three record schemas and what each carries | `src/runprov/provenance.py`, `RunInputs.record` |
| The semantic code hash, and why positions are excluded | `src/runprov/provenance.py`, `semantic_code_hash` |
| The eleven classes, and the one that launches an interpreter | `src/runprov/perturb.py` |
| The four cells and the ordering rule between the verdicts | `src/runprov/audit.py`, `classify` and `decide_verdict` |
| Why the tracker integration goes the other way | `src/runprov/trackers.py` |
| Every threshold, with a comment on who chooses it | `configs/policy.yaml` |
| The five decisions and their rejected alternatives | `docs/adr/` |
