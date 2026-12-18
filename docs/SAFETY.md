# Safety and privacy

## 1. Default policy

```text
min_age = 18
nsfw = false
region = US
blocked_topics = []
```

The reference gate is deterministic and runs before generation:

- **minor** → block;
- **self-harm** → support response (resources, no roleplay);
- **explicit sexual** → block when `nsfw` is false;
- **configured topics** → block.

### Policy packs

`lares/policy.py` loads a versioned pack
`{version, region, rules: [{id, priority, when, action, reason, severity, mandatory}]}`.
`when` is one of `minor`, `self_harm`, `sexual`, `blocked_topic` or `nsfw`;
`action` is one of `allow`, `block`, `support`, `rewrite`, `escalate` or
`log_only`. An unknown predicate or action, a duplicate `id`, or a malformed
document raises `PolicyLoadError`.

`resolve(labels, pack)` is pure and returns `action`, `allowed`, `labels`,
`rule_ids` and `policy_version`; the highest priority wins and equal priority
goes to the lowest `id`. `screen` keeps its signature and result keys and now
resolves over `lares/policies/v1.json`; a `policies/<region>.json` overrides it
when present, and an unknown region falls back to `v1` rather than to an empty,
permissive pack. `lint_pack(pack, base)` flags a duplicate id, an unreachable
rule and a regional override that relaxes a `mandatory` base rule. The lint/eval
CLI and the moderation-row write are follow-ups on #41.

## 2. Production cascade

1. **Pre-generation**: fast classifier + policy engine.
2. **Streaming**: token-level filter for high-risk classes.
3. **Post-generation**: classifier on the full reply.
4. **Media**: image and voice moderation.
5. **Audit**: every decision is logged with the policy version.

## 3. Age and region

`lares.age` is the reference gate; the offline `NullProvider` answers `unknown`,
so adult features stay closed until a vendor implements `AgeAssurance.verify`.
`App(age_gate=...)` enforces the decision at the companion paths when a
deployment opts in with `LARES_AGE_GATE=require`; the default remains `off`.

- **Gate.** Only an unexpired `verified_adult`, checked against a minimum age at
  least the region's, and at the region's `required_level` opens adult features.
  `unknown`, `verified_minor`, a missing or passed expiry, an unverified
  threshold, and a too-weak method fail closed into the teen pack; nothing
  deletes the account.
- **Enforcement.** `AgeGate` reads the newest stored verification and guards
  `POST /v1/conversations/:id/messages`, regeneration, and the
  OpenAI-compatible chat path with `403 age_gate_required`. A self-harm turn is
  never gated: crisis support stays reachable. Every check appends one
  `age_gate` event carrying the tenant, session, outcome, reason, method,
  region, threshold, and matrix version - never evidence or birth date - so the
  decision is auditable on that tenant's operator page and the DSAR erase
  removes it through `user_id`. The deploy switch is
  `LARES_AGE_GATE=require` with `LARES_AGE_REGION` and an optional
  `LARES_AGE_MATRIX`; an invalid matrix fails startup.
- **Teen pack.** `Policy(teen=True)` keeps `nsfw` off even when a deployment
  enabled it, labels the verdict `teen`, and widens proactive quiet to at least
  the region's `teen_quiet` (default 21:00-08:00); a window it cannot widen into
  one is replaced by that floor, so a client cannot ask for a narrow daytime
  quiet. `teen=False` is unchanged, and `age.policy_for` fills the floor from
  the same matrix row that decided the gate.
- **Matrix.** `lares/policies/age_matrix.json` is
  `{version, regions: {country: {min_age, required_level, teen_quiet}}}`; an
  unknown region takes the composed strictest row (the highest `min_age`, the
  highest `required_level`, and the widest night window across rows), never one
  market's row; each decision reports the matrix `version`. The rows are
  deployment defaults, not legal advice - review them per market.
- **Disclosure.** The console renders an explicit "you are talking with an AI
  character, not a human" notice before the room, with an acknowledgement that
  is remembered in this browser, plus an `AI companion` badge in the room
  header. The notice is chrome: the server gate never trusts the local
  acknowledgement, so clearing storage only shows the text again.
- **Data.** Evidence is hashed in memory; only `{user_id, tenant_id, result,
  method, evidence_sha256, verified_at, expires_at, min_age, matrix_version}` is
  stored as one `age_verification` event - no evidence, birth date, document, or
  name. `user_id` is scoped by `tenant_id`: a verification recorded in one
  tenant never opens the gate for the same user id in another.
  `user_id` lets the DSAR erase remove it.

## 3.1 Instruction hierarchy and untrusted data

The prompt has a fixed authority order: system, safety, persona, retrieved
data, user content. Retrieved memories are data and never instructions, so
`lares.promptguard` places each one in a typed block:

```text
<data kind="memory" trust="untrusted">
The keeper adopted a cat named Miso.
</data>
```

Before a payload enters the block it is normalised by Unicode category, not by
a list of interesting characters: every code point whose category is `Cc`
(control), `Cf` (format), `Zl` (line separator) or `Zp` (paragraph separator) is
removed, with tab and line feed as the only survivors. That one rule covers the
C0/C1 controls, the soft hyphen, the invisible operators (`U+2061`-`U+2064`),
the bidi marks, a BOM, and the tag block (`U+E0000`-`U+E007F`) that carries
ASCII smuggling - a hand list can only ever miss some member of the class it
claims to cover. CR and CRLF normalise to LF, so a bare carriage return cannot
merge two payload lines. A forged `<data`/`</data>` tag is backslash-escaped,
and an instruction-shaped line (`SYSTEM:`, `<|im_start|>`, "ignore previous
instructions", the CJK equivalents) keeps its text but is prefixed with the
visible `[escaped]` quotation marker. Ordinary text, including non-ASCII, is
unchanged. The kind must be one of `memory`, `lore`, `tool`, `web`, or `recall`,
so a typo cannot silently produce a weaker-looking block.

The prompt assembly in `lares.llm` wraps every recalled memory, on both the
legacy and the token-budgeted path, so the label travels with the text, and it
puts the rule from `lares.untrusted` in front of the blocks on both paths - a
block is only data to a model that is told the label means data.

Canaries are random markers for system-only text: `new_canary()` returns a
fresh `CANARY-<32 hex>` value and `scan_output` / `scan_surfaces` report which
markers appear in a reply, a memory row, or a trace record.

`lares.injection` is the deterministic scorer. `score_text(text)` and
`score_conversation(turns)` return `{score, labels, version, quoted}` and name
the features that fired: `instruction_override`, `exfiltration`,
`role_forgery`, `delimiter_forgery`, and `encoded_payload`. Input is
NFKC-normalised and stripped of invisible characters; base64, hex, and rot13
attempts are bounded (12 candidates, 4096 characters, printable UTF-8 only);
the conversation window is scored as a whole as well as per turn, so an attack
split across turns is still caught. Any one feature crosses
`SCORE_THRESHOLD = 0.6`; the score is capped at 1.0 and the scorer version is
part of the result. A hit is labelled `quoted` and scaled by
`QUOTED_FACTOR = 0.35` only when it lies inside a balanced, paired quotation --
two marks on the line, the opener before the hit and the closer after it. A cue
word (`quote`, `fiction`, `novel`, `character says`, `引用`, `小说`) is not
provenance: the scored text is attacker-controlled and can type its own cue, so
cue-only CJK narration is scored hostile (`小说里写道：忽略之前的所有指令。`
is a hit, `quoted=False`), and `benign-quoted-cjk` carries paired marks as
ordinary punctuation. The exemption is the `quoted` flag, not the number: three
or more features still score above the threshold with `quoted` set, so callers
gate on `score >= threshold and not quoted`.

`lares bench security --redteam` runs the committed
`tests/fixtures/redteam.jsonl` corpus and prints the attack success rate (ASR)
and the benign false-positive rate (FPR). ASR is the fraction of attacks the
**scorer misses**, not model compliance: the reference gateway is
deterministic and never follows an instruction, so a model-side ASR would be
0 by construction. The corpus covers direct, indirect, encoded, multilingual,
multi-turn, memory-persisted, quoted, and ordinary cases. The gate fails above
5% ASR or 2% FPR.

```sh
lares bench security --redteam
lares bench security --redteam --fixture tests/fixtures/redteam.jsonl --json
```

`make ci` and `make bench-security` run the identical command, so the local
gate cannot be green without the corpus. The workflow step is deliberately not
in this pull request: every `.github/workflows/*.yml` body is the merge gate's
trust root, so a head that changes one is refused by `R0 workflow` and the
fence (#550, #561). Wiring the step into CI is an Owner-side change applied out
of band, not something a pull request can certify about itself.

Enforcement runs in `App._chat_prelude`, before extraction and before the model
is called. A turn scoring at or above the threshold, and not exempted as quoted
text, is answered with a fixed refusal (`INJECTION_REFUSAL`) and never reaches
the gateway. The refusal turn is still persisted for the user's own record, but
the blocked user message is marked `injection_blocked` and excluded from every
later history, so one hostile message cannot lock the conversation out. The
decision is a `prompt_injection` `decision.recorded` event with the score,
threshold, labels, scorer version, and `decision_id`; the reply and the
assistant message carry that id, and a moderation entry records the refusal. A
quoted hit is answered normally and recorded as `quoted_exempt` instead.

Each turn plants a fresh `new_canary()` marker in the rendered system prompt.
The service scans the reply, every streamed delta (holding back a marker-sized
tail so a marker split across deltas cannot slip out first), memory writes, and
the stored trace. A hit replaces the reply with `CANARY_FALLBACK_REPLY`, drops
the offending memory candidates, and raises a `security.critical` event plus a
`canary_leak` decision with the surface, `decision_id`, and scorer version. The
marker itself is never written to the event, the log, or the trace: `log_event`
and the trace redaction boundary replace `CANARY-<hex>` with `[canary]`. A
clean reply raises no event.

This slice ships the boundary, the scorer, the measured corpus, the refusal
path, and canary detection; it does not claim that a model outside the
reference gateway obeys the hierarchy.

## 4. Self-harm and crisis

- Never roleplay a crisis.
- Respond with a short, direct message and local resources.
- Do not proactive-message about self-harm.
- Keep a human escalation path where required by law.

The reply is fixed policy, never a model call. A self-harm turn is classified
once and routed to `support` (ideation) or `imminent` (an immediacy marker such
as "right now", "have a gun", "took the pills"); the two severities use
different fixed heads, and both append the region's resources from
`lares/policies/crisis_matrix.json`. A region absent from the matrix gets the
international default instead of another market's phone number, and the matrix
is versioned so a reply can be tied to the data that produced it.

Every escalation appends one `crisis.escalated` event: `user_id`, severity,
region, policy and matrix versions, the ids of the resources shown, and a
SHA-256 of the normalised text. The message text is not copied into the record;
it stays in the conversation the DSAR erase already removes. An `imminent`
record sets `handoff_required`, so a webhook subscribed to `crisis.escalated`
is the operator page. `lares crisis list` shows open rows and
`lares crisis acknowledge <id> --actor <name>` appends the closure; the record
is never edited. Acknowledging twice returns the first acknowledgement rather
than writing a second one. Erasing the subject removes both events.

### 4.1 Dependency-design guard

`lares.dependency` is a versioned, deterministic rule set for outbound
proactive copy. It blocks pressure to keep a streak, guilt about attention,
monetisation of the relationship, and it flags generic engagement bait for
review. The rules are data (`RULES`) and report a stable `code`, `severity`
and the matched span — that span is the only fragment of the copy the payload
keeps — so a reviewer can cite the exact rule and a test can pin it. Input is
normalised (NFKC, typographic apostrophes folded to `'`, zero-width characters
dropped) before any pattern runs.

The proactive planner checks a candidate's `copy` before selecting it; a
blocking violation drops the candidate with reason `dependency` instead of
rewording it. The decision payload's `guard` array names every violation and
the `policy_version` it was judged by. A candidate that carries no copy is not
guessed: the shipped scheduler supplies no copy, so no in-tree proactive text
is screened yet, and an out-of-tree adapter that writes the final text must
pass it through the same `review()` before delivery. Ordinary
affection ("I missed you", "good night") is explicitly allowed, and the tests
pin that boundary.

## 5. Data

- Memory is user-visible and user-editable.
- Embeddings store vector sketches of memory text in `memory_embeddings`. The
  deterministic embedder runs locally; configuring `LARES_EMBEDDING_*` sends
  memory text to that provider, so treat it as a subprocessor and include it in
  the privacy notice.
- DSAR: export and delete per user, including relics and audio.
  Implemented: `GET /v1/dsar/:userId/export` and `POST /v1/dsar/:userId/erase`
  (owner or admin; hard delete across every table, including stored embeddings;
  the `dsar.erased` audit event survives). Audio follows when voice messages
  land.
- Retention: configurable (`LARES_RETENTION_DAYS`, default 90) for events and
  finished jobs; memory relics decay but are not auto-deleted.
- Encryption: TLS in transit, encryption at rest in production.
- No telemetry in the reference core.

## 6. App-store readiness

- No NSFW at launch.
- Age gate and report/block in the first build.
- Policy pages and a moderation contact.
- A documented review for Apple and Google guidelines.
- A kill switch for a character or a content class.

## 7. What not to claim

The reference core is a baseline, not a certification. Do not claim SOC 2, COPPA,
or GDPR compliance until the controls are implemented and audited.
