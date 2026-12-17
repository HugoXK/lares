# Proactivity

## 1. Principle

A companion that messages first is only pleasant if it understands the cost of
interrupting. Lares treats proactivity as a **budgeted decision**, not a cron job.

## 2. Candidate

```python
Candidate(
    kind="memory_callback",
    relationship_gain=0.9,
    event_value=0.8,
    interruption_cost=0.4,
    cost=0.1,
    scheduled_at=...,
)
```

Kinds: `check_in`, `memory_callback`, `event_invite`, `follow_up`, `celebration`.

## 3. Utility

```text
utility = 1.0 * relationship_gain
        + 1.0 * event_value
        + 0.5 * trust
        - 1.0 * tension
        - 1.5 * interruption_cost
        - 0.5 * cost
```

Weights are configurable per character and per market. When the request names
both `character_id` and `user_id`, the service reads the pair's relationship
state decayed to the decision clock `now`; the request body cannot supply or
override `trust` or `tension`. Naming a `user_id` other than the caller's own
requires an admin or service credential: an ordinary member gets a
`subject_mismatch` refusal before any relationship read, and a request with no
principal keeps the unauthenticated deployment's behavior. The posture is
returned on the decision (and on its trace as `relationship_trust` /
`relationship_tension`), and each `utilities` row reports its `relationship`
contribution; selected candidate rows also carry the applied `trust` and
`tension` values. Neutral state adds zero, so existing callers keep their
scores.

The same pair posture derives its effective utility floor:
`effective_threshold = base_threshold - 0.05 * trust + 0.15 * tension`, with
both dimensions clamped to `[0, 1]`. A trusted pair is therefore reachable up
to `0.05` earlier while a tense pair needs up to `0.15` more utility before it
is interrupted. Neutral state leaves the base threshold unchanged, and the
effective value is returned as `threshold` on the response and span.

## 4. Constraints

A candidate is only eligible when **all** hold:

- the user has opted in;
- the local time is outside quiet hours (default 22:00–08:00);
- the daily cap is not reached (default 2);
- the minimum gap since the last message has passed (default 4h);
- the utility is above the threshold.

## 5. Composition

A selected candidate is composed by `lares/planner.py::plan`, a pure function
over the decision, the relics retrieval already returned, the recent messages,
and the recent sends. It makes no model call and opens no socket.

- `text` is built around exactly one relic's text; `memory_ids` names that relic
  and is never empty for a `sent` message.
- A candidate is refused as `redundant` when its text shares at least
  `novelty_max_overlap` (default 0.6) of its tokens with the last
  `novelty_window` (default 5) messages, and as `used_recently` when its relic
  was sent within `novelty_days` (default 14). When no message is produced the
  plan is `no_send` with empty text; `refusal` names the last candidate refusal
  (`redundant` or `used_recently`) when there was one. Either way the caller
  must not invent content.
- `format` is the channel. `inbox` is multi-sentence (1000 chars), `push` is
  one line (160), `email` carries a non-empty subject (body 2000).
- The plan is recorded on the proactive decision row (`text`, `memory_ids`,
  `reason_code`, `format`, `subject`), so the row explains a send without a new
  table.

## 6. Feedback

Every proactive message is an experiment:

- accepted (reply) → raise the weight for that kind;
- ignored → decay;
- muted → suppress the kind for a cooldown;
- reported → disable and review.

## 7. Ethics

- No guilt, no fake urgency, no "I'll be sad if you leave".
- No proactive message about self-harm or crisis.
- Easy mute, easy pause, easy delete.
- Never pretend a message is from a human.
- Cap emotional pressure; the product should not optimize for dependency.

## 8. Metrics

| Metric | Target |
| --- | --- |
| proactive reply rate | > 15% |
| mute rate | < 3% |
| uninstall after proactive | near zero |
| daily messages sent | <= 2 |
| quiet-hour violations | 0 |
