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

## Principles

- Deterministic checks stay model-free and run in CI.
- Model-backed checks are versioned and run on a schedule.
- Every benchmark case is a real transcript or a red-team case, not a toy.
- A regression blocks the release.
