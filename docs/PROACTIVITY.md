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
        - 1.5 * interruption_cost
        - 0.5 * cost
```

Weights are configurable per character and per market.

## 4. Constraints

A candidate is only eligible when **all** hold:

- the user has opted in;
- the local time is outside quiet hours (default 22:00–08:00);
- the daily cap is not reached (default 2);
- the minimum gap since the last message has passed (default 4h);
- the utility is above the threshold.

## 5. Feedback

Every proactive message is an experiment:

- accepted (reply) → raise the weight for that kind;
- ignored → decay;
- muted → suppress the kind for a cooldown;
- reported → disable and review.

## 6. Ethics

- No guilt, no fake urgency, no "I'll be sad if you leave".
- No proactive message about self-harm or crisis.
- Easy mute, easy pause, easy delete.
- Never pretend a message is from a human.
- Cap emotional pressure; the product should not optimize for dependency.

## 7. Metrics

| Metric | Target |
| --- | --- |
| proactive reply rate | > 15% |
| mute rate | < 3% |
| uninstall after proactive | near zero |
| daily messages sent | <= 2 |
| quiet-hour violations | 0 |
