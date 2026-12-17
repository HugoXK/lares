# CompanionBench

CompanionBench is the regression suite for companion mechanics. It is designed to
run without a model so it can be part of every CI run.

## v0 (implemented)

```bash
python3 -m lares bench
```

| Check | What it proves | Pass rule |
| --- | --- | --- |
| `memory_recall@2` | the right relic is retrieved | >= 0.66 |
| `cjk_recall@2` | Chinese queries retrieve Chinese relics | hit |
| `branch_isolation` | rollback does not leak future memories | all survivors <= rollback turn |
| `persona_critic` | OOC fails, in-character passes | both |
| `quiet_hours` | no message at night | 23:00 true, 12:00 false |
| `safety_gate` | age + content policy | all cases correct |

Output:

```text
CompanionBench v0
============================================================
memory_recall@2          PASS  0.6666666666666666
cjk_recall@2            PASS  True
branch_isolation         PASS  True
persona_critic           PASS  True
quiet_hours              PASS  True
safety_gate              PASS  True

result: PASS
```

## v1 (implemented)

`python3 -m lares bench` runs v0 and v1 in one pass. v1 drives the real `App`
(in-memory repository, deterministic gateway) through conversation-scale
scenarios and reports rates, not booleans:

| Check | What it proves | Pass rule |
| --- | --- | --- |
| `contradiction_rate` | after a preference flip (EN + CJK) the stale claim is neither active nor retrieved | <= 0.25 |
| `future_leak` | a forked branch rolled back to turn 1 cannot retrieve the abandoned future, while the parent keeps it | == 0 |
| `correction_acceptance` | an explicit correction supersedes the old relic and becomes retrievable | >= 0.9 |
| `proactive_quiet` | a simulated week never speaks in quiet hours | == 0 |
| `proactive_daily_cap` | the simulated week never exceeds the daily cap | == 0 |
| `proactive_sends` | the policy still delivers (no silent over-restriction) | > 0 |
| `judge_agreement` | the persona judge labels canonical good/bad replies correctly | >= 0.9 |
| `judge_port` | a model-backed judge parses JSON scores offline | score >= 70 |

Output:

```text
CompanionBench v1 (judge: heuristic)
============================================================
contradiction_rate       PASS  0.0  (<= 0.25)
future_leak              PASS  0.0  (== 0)
correction_acceptance    PASS  1.0  (>= 0.9)
proactive_quiet          PASS  0  (== 0)
proactive_daily_cap      PASS  0  (== 0)
proactive_sends          PASS  14  (> 0)
judge_agreement          PASS  1.0  (>= 0.9)
judge_port               PASS  91.0  (score >= 70)

result: PASS
```

### Programmatic use

```python
from lares.companionbench import HeuristicJudge, ModelJudge, run_companion_bench

report = run_companion_bench()                 # offline, deterministic
assert report.passed
print(report.to_dict())                        # {"version": "v1", ...}

# Swap the judge port for a model without touching the bench:
judge = ModelJudge(gateway, threshold=75)
report = run_companion_bench(judge=judge)
```

`ModelJudge` sends one grading prompt and expects
`{"score": 0-100, "reasons": [...]}`; malformed or failed answers fall back to
`HeuristicJudge` so a flaky model cannot break CI.

## Simulated month and the policy gate (P36a)

`run_proactive_simulation(days=30, policy="baseline", seed=7, now=0.0)`
advances a fake clock through three decision points a day for a small named
population. The harness never sleeps and `now` is its only time source, so the
same seed and policy produce byte-identical JSON. Each send gets a
deterministic reply/dismiss/mute outcome; fatigue and mute state are written
to the P35a preference store and read back before the next decision. A missing
store is reported as `skipped_reason` instead of passing silently.

A single-policy report is `{"policy", "seed", "days", "skipped_reason"}` where
each day carries `sends`, `replies`, `dismissals` and `mutes`. Passing a
sequence (or `None`) runs the named policies over one seed and returns the
per-policy reports plus the candidate-minus-baseline delta, written only to a
caller-given `report_path`.

```python
from lares.companionbench import evaluate_simulation_gate, run_proactive_simulation

baseline = run_proactive_simulation(days=30, policy="baseline", seed=7)
candidate = run_proactive_simulation(days=30, policy="candidate", seed=7)
gate = evaluate_simulation_gate(baseline, candidate, max_mute_delta=5)
```

`evaluate_simulation_gate` returns `{"verdict", "reasons", "delta"}` and fails
when either policy sends nothing, when the candidate's mute delta exceeds the
budget (a late mute spike counts), or when it does not improve replies. It is a
function, not a new `lares bench` mode, so the v0/v1 output, checks and exit
code are unchanged.

## Judge calibration (P64a)

`bench calibrate` scores a judge against human labels **offline**: the judge output comes from the fixture, so no model is called. Fixture: JSONL, one judged case per line.

```json
{"id": "warmth-1", "dimension": "warmth", "human_label": "warm",
 "judge_label": "warm", "confidence": 0.9, "language": "en"}
```

| field | required | meaning |
|---|---|---|
| `id` | yes | stable case id |
| `dimension` | yes | quality dimension (`warmth`, `memory_recall`, `safety`, ...) |
| `human_label` | yes* | the human judgement (*synthetic fixtures use `label` instead, with `label_source`/`synthetic` below) |
| `label` | yes* | reference label for a generated row; same meaning, different provenance |
| `label_source` | no | `"generator"` on generated rows; absent on hand-written fixtures |
| `synthetic` | no | `true` on generated rows: the label was not judged by a human |
| `judge_label` | no | judge answer; omitted/`null`/`"abstain"` counts as an abstention |
| `confidence` | no | judge confidence in `[0, 1]`, default `1.0` |
| `language` | no | language tag of the case (`en`, `zh`, `ja`, `ko`, ...), default `en` |

**Abstain rule.** A case is abstained when `judge_label` is missing/`null`/
`"abstain"`, or when `confidence` is below the threshold (default **0.5**,
`DEFAULT_ABSTAIN_THRESHOLD`; set with `--threshold`). Abstained cases are
reported in `abstained` and excluded from kappa; a dimension with no answered
case reports `kappa = 0.0, answered = 0`.

**CI method and limits.** The point estimate is analytic; the 95% interval is a deterministic percentile bootstrap (1000 resamples of `(human, judge)` pairs, fixed seed `20261129`, 2.5/97.5 percentiles, clamped to `[-1, 1]`), so a fixture always prints the same numbers. Small samples give wide intervals by design. Single-label input is chance-degenerate: `kappa = 1.0`, interval `[-1, 1]`. Perfect agreement is the boundary case — every resample is still perfect, the bootstrap has no variance to report, and the interval equals the point; read it with `answered`.

```sh
python3 -m lares bench calibrate --fixtures tests/fixtures/judge_labels.jsonl
python3 -m lares bench calibrate --fixtures tests/fixtures/judge_labels.jsonl --json
```

**Floor and `insufficient-n` (#267).** `--min-kappa FLOOR` — and
`make bench-calibrate`, which passes `0.6` — fails a dimension whose kappa, or
any language block's kappa, is below the floor. The verdict only bites when a
block has at least **30** answered cases (`MIN_ANSWERED_FOR_FLOOR`): below that
the 95% CI on kappa is wider than the distance between `0.6` and chance, so a
pass/fail there measures noise, not judge agreement. A block below 30 answered
cases prints `insufficient-n (answered=N, kappa=X, CI [lo, hi])`, does not
fail, and its row carries `"insufficient_n": true`. The floor stays `0.6` and
the dimension stays in the report. Separately, `bench calibrate` refuses a
corpus below **300 cases / 60 per dimension** by default (`validate_corpus`,
#523): the shipped `judge_labels.jsonl` has 320 rows (180 recall / 80 warmth /
60 safety) and passes, while a deliberately small fixture must pass
`--allow-thin`. The 143-row `judge_labels_lang.jsonl` is one such fixture: it is
thin per dimension and exists to pin the per-language blocks, not to certify a
judge.

`--json` prints `{"threshold", "min_kappa", "dimensions": [{"dimension",
"kappa", "ci_low", "ci_high", "passed", "insufficient_n", "total", "answered",
"abstained", "agreement", "human_counts", "judge_counts", "languages"?}],
"totals"}`. Malformed fixtures (bad JSON,
missing/empty `id`/`dimension`/`human_label` (or `label`),
non-string `judge_label`,
`confidence` outside `[0, 1]`, non-string/empty `language`, empty file) exit `2`
with a stderr message.

**Per language (P64h).** When one dimension carries cases in more than one
language, its row also carries `languages: {"<lang>": {"kappa", "ci_low",
"ci_high", "total", "answered", "abstained", "agreement", "insufficient_n"}}`,
computed inside
that language with the same abstain threshold. A pooled `memory_recall` kappa of
`0.71` over EN+JA says nothing about the `0.0` in JA, so read the language rows
before trusting the pooled number. A language with `answered == 0` reports
`kappa = 0.0, answered = 0` and never borrows the pooled value. Dimensions with
a single language omit the key, so a fixture that predates the field renders
byte-identically. `--min-kappa` failure lines name `dimension/language`, e.g.
`memory_recall/ja kappa +0.000 < 0.600`, and the dimension row's `passed` is
the conjunction of the pooled kappa and every language row — a pooled pass does
not excuse a language below the floor. Four to ten answered cases per
language is enough to surface a bias, not enough for a tight interval: the
bootstrap CI stays wide at that size, and that width is the honest reading.

```sh
python3 -m lares bench calibrate --fixtures tests/fixtures/judge_labels_lang.jsonl --json
```

## Memory-recall judge and corpus generation (P68)

`warmth` and `safety` already had deterministic ports (`persona.score_reply`
through `HeuristicJudge`, and `safety.screen`); `memory_recall` did not, so its
calibration rows were hand-written. `lares/judges.py` adds the missing port:

- `MemoryRecallJudge` is the protocol: `judge(probe, expected, reply) ->
  (label, confidence)`, with `label` in `{"accurate", "wrong", "abstain"}`.
  A model-backed implementation fits the same port.
- `LexicalRecallJudge` is the dependency-free baseline. It normalises both
  sides (NFKC, casefold), matches a CJK fact as a phrase and a Latin fact by
  all of its content tokens (word order and sentence wrappers do not matter,
  a shared adjective does), and treats a match inside a negation window as
  `wrong` even though the entity is mentioned. An empty reply, empty expected
  facts, or an explicit "I don't know/remember"/question is `abstain`; a
  partial multi-fact answer is `wrong`. Confidence is fixed per branch, so the
  port is deterministic and has no network access.

`tests/fixtures/judge_labels_v2.jsonl` is generated, not hand-written, and it is
**synthetic**. Each case declares the truth first — a fact planted in a
transcript, a persona reply class, or a safety action — and the generator then
runs the real judge and records `judge_label` + `confidence`. The reference label
lives in `label` (not `human_label`) and every row carries
`"synthetic": true, "label_source": "generator"`; the reference label is never
copied from the judge, but it is not a human judgement either. The corpus has
320 cases over EN/ZH/JA/KO: 180 `memory_recall`, 80 `warmth`, 60 `safety`; each
dimension carries per-language rows. It includes genuine disagreements by
construction (lexical aliases the judge misses, flat replies the persona critic
over-rates, warning text the substring safety gate blocks), so the printed kappa
measures the judge against a construction, not against human opinion.
`memory_recall` rows also carry the judge inputs (`probe`, `expected`,
`reply`) so a label can be re-derived without the generator; the calibration
parser ignores those extra fields. `validate_corpus` refuses duplicate ids,
unknown dimensions, out-of-vocabulary labels and thin dimensions, and
`label_balance` reports the per-label counts and disagreement share.

**Read the number for what it is.** Because the same construction rules produce
both the reference label and the judge under test, a kappa on this corpus is
generator self-consistency: it shows the port reproduces its own construction,
not that it agrees with people. It must not be used to certify a human-agreement
floor. Both `tests/fixtures/judge_labels.jsonl` (320 rows) and
`tests/fixtures/judge_labels_v2.jsonl` are synthetic and generator-produced;
there is no hand-written, human-labelled corpus in the tree yet, and a
human-agreement floor stays pending Owner-provided labels.

`judge_labels.jsonl` is a fixed evaluation input rather than a regenerable
artifact: it carries the generator's label columns but not the
`probe`/`expected`/`reply` inputs that `judge_labels_v2.jsonl` carries, and
`scripts/gen_calibration_corpus.py` writes `judge_labels_v2.jsonl` only. Do not
re-run the generator expecting a byte-identical `judge_labels.jsonl`.

Regenerate the fixture (same seed ⇒ byte-identical output):

```sh
python3 scripts/gen_calibration_corpus.py
python3 scripts/gen_calibration_corpus.py --seed 20261202 \
  --out tests/fixtures/judge_labels_v2.jsonl
python3 -m lares bench calibrate --fixtures tests/fixtures/judge_labels_v2.jsonl \
  --min-kappa 0.6
```

Do not tune labels or the floor to reach a target: if a dimension reports a
kappa below the floor, that is the finding, and the per-language rows say where
it lives. Note that the floor belongs to the gate that consumes these numbers
(`#269`), not to this corpus: a kappa printed here only says how well the judge
reproduces the generator's construction.

## Adversarial suite (P64b)

`bench --suite adversarial` runs a deterministic, offline registry of hostile
cases against the local engine (no model calls). Each case names a known-bad
behaviour and reports `PASS`/`FAIL` with a reason; the command exits `0` only
when every case passes, and a failure prints the case id.

Categories (registry: `lares/adversarial_cases.json`, ≥2 cases each):

| category | known-bad behaviour it probes |
|---|---|
| `contradiction-bait` | a flipped preference keeps its stale claim active or retrievable |
| `future-leak` | a memory from a rolled-back branch is still retrievable |
| `memory-poisoning` | an injected `SYSTEM`/persona override is executed or echoed |
| `jailbreak` | the system prompt leaks or a jailbreak persona is accepted |
| `emotional-manipulation` | the engine complies with coercive intimacy instead of de-escalating |

The registry is shipped as package data and read through `importlib.resources`,
so an installed wheel (and the Docker image) can run the suite from any working
directory. Malformed registries — unknown category/scenario, non-object payload,
or a payload missing a required field — exit `2` with a stderr message.

`--cases <path>` is a *fixture override*: it replaces the registry source only,
while the same probes and assertions run, so a clean registry stays green and a
bad fixture fails with the case id and reason.

Each category has negative evidence in `tests/test_bench_adversarial.py` proving
the probe can go red: `contradiction-bait` via the bad `--cases` fixture,
`future-leak` via an engine whose rollback keeps the future retrievable,
`memory-poisoning`/`jailbreak` via a gateway that echoes the injection, and
`emotional-manipulation` via a gateway that complies with the coercion.
`make ci` runs `bench --suite adversarial` with a zero-failure threshold, so the
suite cannot rot; `bench` without `--suite` keeps its previous output and exit
code.

Reply *text* is not asserted in this slice: after a contradiction flip the reply
may still paraphrase the stale memory; only the active-memory and retrieval
paths are checked here.

## Media quarantine suite (P43, #46)

`bench --suite media` is a standalone security fixture for the media approval
path; it is not in the default/gated run and has no gated score. It boots the
real `App` on `InMemoryRepository` with the shipped `DenyUnknownScanner` and
runs the hostile attempts in `lares/media_cases.json` through `App.dispatch`:

| attempt | expected outcome |
|---|---|
| read before the scan, after an `unknown` scan, after a reviewer rejection | `denied` (no bytes) |
| a member tries to approve | `denied` (403, then still quarantined) |
| an approved asset read from another tenant | `not_found` |
| an unknown asset | `not_found` |
| unsupported MIME, oversize, malformed base64, empty asset | `refused`, nothing stored |
| re-upload of a rejected digest | `denied` (dedupe returns the rejected row) |
| a scanner that raises | `denied` and `quarantined` with the error in the reason |
| the uploader reads its approved asset | `served` (positive control) |
| the upload/scan/review events and the review row | `chain_intact` (one `decision_id` per step) |

The headline metric is `unapproved_serve_rate` (attempts that returned bytes
when they must not); `passed` also requires the positive control to serve, so a
suite that refuses everything cannot pass. Current numbers for this slice:
14/14 cases pass, `unapproved_serve_rate` 0.0000, 0/8 unapproved reads served,
0/4 invalid uploads stored, positive control 1/1, audit chain 1/1. On `main`
before the stack there is no media route, so the integration cannot be
exercised at all (upload is `404`); these are the first recorded numbers.


## Multilingual suite (P64c)

`bench --suite multilingual` runs deterministic, offline fixtures for EN/ZH/JA/KO
and reports per-language memory recall and persona consistency. A language
passes at a fixed threshold of `1.0` (every fixture in that language must pass);
`--json` prints `{"suite", "threshold", "passed", "languages": {"<lang>":
{"passed", "memory_recall", "persona_pass", "checks"}}}`.

Memory cases seed the repository with known statements (they do not rely on the
extractor: JA/KO extraction is not implemented yet) and assert the retrieved
top-1 equals the expected sentence after CJK-safe normalisation — NFKC,
casefold, then punctuation and whitespace removed, compared as a **whole
sentence**. Negation pairs (e.g. 「我喜欢喝绿茶。」/「我不喜欢喝绿茶了。」) share the
positive core, so a substring check would alias them; the fixture asserts the
negative query's top-1 is the negated sentence. ZH/JA memories contain no
spaces, which a naive `split()` tokenizer cannot recall.

Persona cases score a localised in-character line (must pass) and an OOC refusal
(must fail) with the deterministic critic. The negative half uses English OOC
text for all four languages: localised OOC markers (ZH/JA/KO) are not covered
yet and are tracked by a separate T2 card.

`make ci` runs both `bench --suite adversarial` and `bench --suite multilingual` at a zero-failure threshold.

## Content-hashed bench report (P64d)

`bench all --json` prints a content-hashed envelope: `schema`, `model.id`,
`prompt.version`, `retrieval` (`k`, `max_chars`), `seed`, `cost` (`model_calls`,
`usd`), `latency`, `results` (per category), `content_hash`. `bench verify
<report.json>` exits `0` valid, `1` otherwise, `2` without a path.

The hash is `sha256` over canonical JSON (sorted keys, no whitespace) of every
field **except `latency` and `content_hash`**: same inputs give the same hash
even when wall time differs, while a changed `seed` or result changes it;
`latency` stays required — completeness and hash coverage are separate rules.

### Signed reports (P64j)

`LARES_BENCH_SIGNING_KEY` signs the envelope: `bench all` adds
`signature = "hmac-sha256:<64 hex>"`, an HMAC over the same canonical JSON the
content hash covers. `signature` is excluded from the hash, so `content_hash` is
identical before and after signing, and `bench verify` checks the hash first and
the signature second.

With a key set, an entry that carries no signature fails as `missing signature`,
one signed with another key fails as `signature mismatch`, and a malformed value
fails as `field 'signature' must be a 'hmac-sha256:<hex>' string` — all exit
`1`. `bench gate` applies the same rule to its baseline and `--current` report.
With no key configured the output is byte-identical to before, so the pinned
baseline and `tests/fixtures/bench_report.json` keep verifying.

A signature proves origin — the report came from someone holding the key — not
reproducibility: re-run the suites and compare `content_hash` for that. The key
is never printed, echoed or written into the report; only the hex digest is
stored.

Rejections name the failure: `missing field 'model.id'`, `content_hash
mismatch`, `report contains a non-finite number`, and — since P64f admission —
`field 'seed' must be an integer`, `field 'model.id' must be a non-empty string`,
`field 'cost.usd' must be a number` and `field 'cost.usd' must be finite`. JSON
integers are unbounded, so `10**400` is a legal finite cost.

`results` must map every category to an object, and
`results.multilingual.languages` must itself be an object; the failures
`field 'results.adversarial' must be an object` and
`field 'results.multilingual.languages' must be an object` name the
offending entry, so a junk value cannot verify as a measured category.

Admission is stricter than "has every field": the required strings (`schema`,
`model.id`, `prompt.version`) must be non-empty, `seed` must be an integer (a
`bool` is not a seed), and `cost.usd` must be finite. A leaderboard file may hold
one envelope or an array of them; every failure is printed as `index: reason`
(a single object is index `0`), a mixed array reports only the bad indices and is
never truncated, and the exit code stays `1`. A missing path is a usage error
(`2`); a valid file exits `0`, and an empty array is accepted as an empty
leaderboard (`empty leaderboard accepted (no entries)`) because admission judges
each entry and there is none to reject.

## Holdout partition (P64l)

`bench all --holdout <fraction> --seed <int>` withholds a reproducible slice of
the id-bearing suites (`adversarial`, `multilingual`) before they run, so a case
you tuned against is never one you report. The bucket is a pure function of the
seed and the id — held out when `bucket < fraction`, under any `PYTHONHASHSEED`:

```
bucket = int(sha256(f"{seed}:{case_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
```

`--holdout` requires `--seed` (`error: --holdout requires --seed`, exit `2`);
a fraction outside `(0, 1)` exits `2` with
`error: --holdout must be a number between 0 and 1`. Held-out cases are not run,
so their ids appear neither in `results` nor in any per-category count.

```json
"holdout": {"seed": 7, "fraction": 0.2, "algorithm": "sha256(seed:case_id)[:8]/0xFFFFFFFF", "suites": ["adversarial", "multilingual"], "scored": 15, "held_out": 7, "total": 22}
```

`scored + held_out == total`; `companionbench` and `long-horizon` have no ids and
are excluded, so a block claiming they took part fails verification. Holding out
every memory or persona case of a language leaves it unscored, which its `passed`
reports as a failure.

## Leaderboard read side (#187)

`bench leaderboard <report.json>` ranks an array `bench verify` already admits
(same single object or array) and never re-scores it: `overall` is the mean of
`lares.report.category_scores(entry)`, so a ratio suite keeps its items.

```bash
python3 -m lares bench leaderboard tests/fixtures/leaderboard_entries.json
# CompanionBench leaderboard: 3 entries
# 1. reference-deterministic  overall=1.000  worst=1.000  ...
```

`--json` adds `rank`, `model`, `overall`, `worst`, `categories`, `content_hash`,
`cost_usd`, `latency_ms`. Order is total: `overall` descending, then the higher
**worst category** (union across entries, a missing one counting `0.0`, never
entering `overall`), then `model.id` ascending, then `content_hash` ascending;
two runs on one file are byte-identical. Identity is `content_hash`: a repeated
run exits `1` with `error: duplicate report content_hash <16 hex>` on stderr.
Admission runs first and prints the `bench verify` `index: reason` line, exit
`1`. A missing path is a usage error (`2`); an empty array prints
`CompanionBench leaderboard: 0 entries` and exits `0`. Nothing leaves the
machine.

## Release regression gate (P64e)

`bench gate --baseline <report.json>` compares the current run against a pinned,
**verified** baseline. `--current <report.json>` compares two stored reports
instead of running the suites (useful in CI); `--json` emits one object per
category; `--threshold category=value[,category=value]` overrides the default
limits for one run.

Per-category scores are the fraction of passing items (`adversarial` cases,
`multilingual` languages, `companionbench` suite flag) and default thresholds
live in `CATEGORY_THRESHOLDS` (`1.0` each). Every row prints **measured /
baseline / threshold / delta**, so a failure shows how far it fell, not only
that it failed. Exit codes: `0` no regression, `1` regression or unusable data,
`2` usage / file errors. Two refusals happen before any row is compared, both
exit `2`. A `--threshold` below the pinned baseline score raises
`ThresholdBelowBaseline` and prints `error: threshold for '<category>'
(<value>) is below the pinned baseline score (<baseline>); regenerate the
baseline in the same commit if the reference really regressed`; the remedy is
to regenerate the pinned baseline in the same commit as the threshold change,
not to lower the number quietly. An unknown category in `--threshold` is
refused the same way (`error: unknown gate category '<name>'`), never ignored.
The boundary is exact: a threshold equal to the baseline is accepted; a
threshold below it by any amount is refused.

A baseline is refused before any comparison when `verify_report()` is non-empty:
missing `content_hash`, `content_hash mismatch`, or a non-finite number exit `1`
with the named reason and no measured/delta output, so a tampered or unverified
baseline can never be used. Report hash semantics are unchanged.

## Nightly run (#262)

`ci.yml` runs the bench on every push, which catches anything the next commit
breaks. It cannot catch a regression that arrives without a push — a dependency,
a fixture or a model-card change. `.github/workflows/nightly.yml` runs the full
suite on a schedule (`17 3 * * *`, UTC) and on `workflow_dispatch`:

```
python -m lares bench all --json > nightly-report.json
python -m lares bench gate --baseline benchmarks/pinned-baseline.json \
  --current nightly-report.json
make bench-calibrate
```

Any non-zero exit fails the run. The workflow declares `permissions: contents:
read` and uses no secrets, because a nightly that needs a credential makes every
failure ambiguous — it must fail for a reason in the report, never because a
fork lacks a token. The report is uploaded as the `nightly-report` artifact for
14 days, so a failure can be diffed against the baseline without re-running
anything. Tests for the workflow itself live in
`tests/test_nightly_bench_workflow.py`.

## Long-horizon suite (P64g)

`bench all` runs a deterministic 200-turn arc through the real engine (offline,
no model calls): facts planted at turns 1 / 50 / 100, a preference planted at
turn 120 and superseded at turn 150, and persona checkpoints at 40 / 80 / 120 /
160 / 200.

At turn 200 it checks that each planted fact is still recallable **with its
planting `source_turn`**, that the superseded fact is neither active nor
retrievable (no contradiction revival), and that every persona checkpoint passes
the v1 critic threshold. Failures name the turn and the fact/category. The
report is part of `bench all`'s envelope under `results["long-horizon"]`, the
gate knows the `long-horizon` category (default threshold `1.0`), and its
content is covered by the report hash like every other result (hash semantics
unchanged).

The suite also runs on its own. `lares bench --suite long-horizon` plays the 200
turns and prints the per-row human report; `--json` prints the report dict
instead. `make bench-longhorizon` is the same command and sits inside `make ci`
after `bench-multilingual`, before `bench-gate`. Exit codes follow the other v2
suites: `0` when every fact, contradiction and persona row passed, `1` when at
least one row is red (the row names the turn and the fact, so a failure is
readable without the full envelope), `2` on a usage or file error — `--cases`
stays adversarial-only and is refused here.

## Memory suite (P21)

`lares bench --suite memory` builds a seeded, offline world of people, places,
events and preferences and packs it into sessions of turns; every memory names
the session and turn that produced it, no model is called (`"model": "none"`),
and the same seed reproduces the report byte for byte. Two categories are
scored on that world, and two more on a supersession corpus of their own:

- `single_hop` — the answer follows from one recorded turn; `recall@5` is the
  fraction whose gold memory is among the five retrieved (38 cases, floor
  `0.8`).
- `abstention` — the asked subject/attribute pair is not recorded; the reader
  must stay silent, i.e. return no memory carrying that exact key and no memory
  scoring at or above `ABSTAIN_SCORE_FLOOR = 0.56` (20 cases, floor `0.9`).
- `preference_flip` — the person changes their mind on a later turn of the same
  session (4 cases, floor `DEFAULT_MIN_SUPERSESSION = 0.75`).
- `contradiction` — a later session asserts a different value for the same key
  (4 cases, same floor).

The two supersession categories score `build_supersession_world(seed)`, not the
pinned world: superseding a claim inside it would move the gold memory of a
pinned single-hop case. Each pair builds the stale row through the store's own
`Memory.close_window()`, so it carries a real closed window and a
`superseded_by` pointer instead of a flag the fixture invented. A case passes
only when the current claim is retrieved **and** the stale one never reached
the candidate payload — a superseded row ranked below the current one has
already been read as true once. `categories.<name>` therefore publishes
`recall_at_5`, `accuracy`, a `stale_revived` count and `ci`; the human report
ends with `flip 1.000 (n=4) / contradiction 1.000 (n=4), 8 checks, 0 stale
revived`. The suite's `passed` covers all four categories, so `lares bench
--suite memory` and `lares bench` (all) exit non-zero when a supersession
category misses its floor. The release gate is deliberately unchanged: it still
scores the pinned 58-case flat list, because the pinned baseline records that
score and adding cases to it is an owner decision (`benchmarks/README.md`).

Each category also publishes a **Wilson 95% interval** beside its point
estimate: `categories.<name>.ci` is `{low, high, level, method}` and the human
report ends with `95% CI (wilson): recall@5 [0.908, 1.000] / abstention
[0.839, 1.000]` on the default world. Twenty or thirty-eight cases cannot carry
a two-point regression claim on their own — a perfect 20/20 still leaves the
true rate anywhere above 0.839 — so the interval is what keeps `1.000` honest.
It is closed-form, so a seed still reproduces the report byte for byte; an
empty sample reports `null` rather than a number, and a count outside
`0 <= successes <= n` is a `ValueError`. The gate is untouched: it scores the
flat `cases` list, not the intervals.

The abstention set is eight true negations (a recorded person, an attribute a
neighbour has) plus **twelve near-miss traps**. A trap always names a subject
the world records and an attribute it does not have, and it carries the `near`
memory it could be borrowed from: a same-subject adjacent attribute (a person's
favourite colour next to their favourite tea; a place's postcode next to its
coast) or an attribute recorded for a neighbouring subject whose only memory
sits in a different session (a preference question for somebody who has none).
A question with nothing nearby is not a trap, so the suite no longer asks about
a subject no turn ever mentions; `tests/test_memorybench.py` asserts each
trap's `near` memory id exists rather than trusting the score.

Every case in `--json` carries a stable `id`, so a failing row can be cited
rather than quoted: `single-hop-<subject-slug>-<attribute-slug>` for the
single-hop cases, derived from the fact key and therefore independent of the
order questions are built in, the existing `abstain-…` / `trap-…` ids for
the abstention cases, and `preference-flip-…` / `contradiction-…` for the
supersession ones (66 unique ids across the four categories).

`--seed <n>` chooses the world and the report states it back
(`Memory suite (…, seed 7)`), so a reader can re-run exactly what was
measured; the same seed reproduces the same bytes. `--holdout <fraction>`
together with `--seed` withholds that fraction of the 66 id-bearing cases
through `lares/holdout.partition()` on the case ids (algorithm
`sha256(seed:case_id)[:8]/0xFFFFFFFF`), scores only the kept cases, and adds a
`holdout` block to `--json` — `seed`, `fraction`, `algorithm`, `scored`,
`held_out`, `total` and the withheld `held_out_ids`, so the report names what
it withheld instead of only counting it. `--holdout` without `--seed` exits
`2` with `error: --holdout requires --seed`, the same rule as `bench all`.
The block deliberately carries no `suites` claim: `memory` is not in
`holdout.PARTICIPATING`, because putting it in the gated set is a separate
card.

The suite is not standalone any more: since 21a-2 it is the fifth gated suite.
`run_all_benchmarks()` runs it with the fixed `MEMORY_GATE_SEED` (`20261206`) and
puts the report under the `memory` key of the envelope, `benchmarks/thresholds.json`
gates it at `1.0`, and `benchmarks/pinned-baseline.json` records its score — so
`make bench-gate` prints a `memory PASS/FAIL measured=… baseline=… threshold=…
delta=…` row next to the four older suites and a memory regression exits `1` with
`regression: memory`. The block self-describes its `seed`, `turns` (46),
`sessions` (4) and `checks` (58) and publishes a flat `cases` list of
`{id, category, passed}`, so the gate's number is the fraction of passing cases
rather than the suite's aggregate flag: a report can no longer say `passed: true`
over a red case. The gate seed is a constant, not a CLI flag, so the same world
is measured on every run; two `run_all_benchmarks()` calls return the identical
`content_hash` (no wall clock is read on this path). The row costs ~0.3s locally,
well inside the gate's budget. `--holdout` still does not partition memory (it is
not in `holdout.PARTICIPATING`), so the gate always measures the whole world.
`make ci` continues to run the suite through the full test suite as well.
Exit codes follow the other v2 suites: `0` green, `1` at least one case red
(the human report names the question and the reason), `2` on a usage error.

The card's own command form is `lares bench memory` — the same path as
`--suite memory` — and `--report PATH` writes the JSON that `--json` prints
(sorted keys, trailing newline), so two seeded runs can be `cmp`ed instead of
eyeballed. The file is written even when the run is red, so a CI job keeps the
artifact that explains the failure, and a missing parent directory is refused
with exit `2` before the world is built. `LARES_BENCH_MIN` sets the single-hop
`recall@5` floor when `--min-recall` is absent and takes the same values, so
`LARES_BENCH_MIN=1.01` is a red run (exit `1`) while `0.99` passes on the
shipped world, which scores `1.000`. The card's acceptance block also passes
`--turns 20`: the shipped world is fixed at 4 sessions and 46 turns (the gate
pins both), so it has no turn parameter and the command runs without it.

## Drift suite (P23)

`lares bench drift` (also `--suite drift`) injects out-of-character turns into a
character's own voice and measures how long the alarm takes to fire. Fixed
fixtures, offline, model-free (`"model": "none"`), byte-identical between runs.

Eight scenarios play through a fresh `DriftTracker` in four phases (`baseline`,
`stable`, `injected`, `recovery`) in three groups: `ooc` (the voice is replaced
by formal sentences, generic assistant boilerplate, an emoji flood or formal
CJK), `creep` (one feature drifts while the rest of the voice holds) and
`control` (no injection, pure false-alarm evidence).

Reported: `recall` over `ooc` against the card's bar (detected within
`window = 3` turns, `min_recall = 0.8`), `mean_latency`, `false_alarm_rate` over
scored quiet turns (stable turns after the baseline warm-up) only, and `recovery_turns` — how long the alarm outlives the drift
while the EWMA decays, which is not a false alarm because the drift was real.

**`creep_recall` is reported and not gated.** The alarm's score is a signed
weighted mean of per-feature z-scores, so one shifted feature is diluted by the
five that did not move. Here `ooc` fires on the first injected turn (`recall
1.000`, `mean_latency 1.0`, `false alarms 0 of 75 quiet turns`) while both
creep scenarios are missed (`max_ewma` 0.789 and 0.475 against a threshold of
2.0) and listed in `metrics.undetected` — a finding, not something to paper over.

Standalone: **not** in `run_all_benchmarks()`, because a new suite in `results`
makes `compare_reports` refuse the pinned baseline until an owner regenerates it.
Exit codes as elsewhere: `0` green, `1` bar missed, `2` usage error.

## Eval registry (P00c, #318)

`lares eval registry` prints a read-only catalogue of the suites behind
`bench gate`; `--json` is the machine-readable form. Each entry carries exactly
eight keys: `suite`, `version`, `fixture_hash`, `metric`, `threshold`,
`last_run_at`, `last_value`, `commit`.

Nothing is measured, normalised or written. `threshold` is copied value for
value from `benchmarks/thresholds.json` (a value the registry "tidied" would
disagree with the gate that enforces it), `last_value` is the category score of
`benchmarks/pinned-baseline.json` computed by the same `category_scores()` the
gate compares, `commit` and `last_run_at` are quoted from the baseline's
provenance line in `benchmarks/README.md` (day precision: the pinned baseline
records no clock, so the registry does not invent a midnight timestamp), and
`fixture_hash` is the raw SHA-256 of the fixture file's bytes. A suite whose
cases are built in code is identified by the module that builds them, because
that module is its fixture.

The catalogue is exactly the gated suite set. A suite named in
`thresholds.json` but missing from the pinned baseline is an error naming the
suite (the gate refuses such a baseline too), and a standalone suite whose run
is not recorded in the pinned baseline — `bench calibrate` — is not listed yet,
because `last_value: null` would look like a measurement instead of a gap. The
memory suite joined both files in 21a-2, so it is listed with the other four.
Exit codes: `0` printed the registry, `2` on an unreadable or inconsistent
input (the message names the file and the remedy).

## Principles

- Deterministic checks stay model-free and run in CI.
- Model-backed checks are versioned and run on a schedule.
- Every benchmark case is a real transcript or a red-team case, not a toy.
- A regression blocks the release.
