"""G3a (#611): audit ``lar_state`` for user-derived facts before DSAR policy.

``lar_state`` is a reasoned ``ERASE_EXEMPTIONS`` entry but the exemption rested
on today's schema, not an audit. These tests pin the persisted payload, classify
every key, and prove the user-id/email detector can fail. They change no
behaviour: no schema, erase path or adapter is touched.
"""

from __future__ import annotations

import dataclasses
import re
import unittest

from lares.runtime import LarState

# key -> ``not user-derived`` / ``user-derived`` / ``unknown``. A new field has
# to be classified deliberately: silence is how a subject id reaches an
# exempted table.
CLASSIFICATION = {
    "lar_id": "not user-derived",  # names a character, not a subject
    "mood": "not user-derived",  # simulated scalar
    "energy": "not user-derived",  # simulated scalar
    "affinity": "user-derived",  # accumulated interaction sentiment
    "last_interaction_at": "user-derived",  # timing of the last turn
    "last_tick_at": "not user-derived",  # wall-clock tick
    "pending": "unknown",  # free text today, but unconstrained
}

USER_ID = re.compile(r"\b(?:user|usr|u)[_-]?\d+\b", re.IGNORECASE)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def seed_states() -> list[LarState]:
    """One clean state per character, the shape the runtime actually writes."""

    return [
        LarState(lar_id="chr_ada", pending=["life-event:1"]),
        LarState(lar_id="chr_bo", pending=["life-event:2"]),
        LarState(lar_id="chr_cy", pending=[]),
    ]


def _walk(value, path: str):
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _walk(item, f"{path}[{index}]")
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _walk(item, f"{path}.{key}")


def user_scoped_findings(states) -> list[tuple[str, str]]:
    """Every path whose text has a user-id or email shape."""

    findings = []
    for index, state in enumerate(states):
        for path, text in _walk(state.to_dict(), f"state[{index}]"):
            if USER_ID.search(text) or EMAIL.search(text):
                findings.append((path, text))
    return findings


class LarStateDsarAuditTests(unittest.TestCase):
    def test_every_lar_state_key_is_classified(self):
        fields = {field.name for field in dataclasses.fields(LarState)}
        self.assertEqual(set(CLASSIFICATION), fields)
        for state in seed_states():
            self.assertEqual(set(state.to_dict()), fields)

    def test_audit_table_is_printed(self):
        print("\nlar_state DSAR classification (#611)")
        print(f"{'key':<22} classification")
        for key, verdict in CLASSIFICATION.items():
            print(f"{key:<22} {verdict}")
        self.assertLessEqual(
            set(CLASSIFICATION.values()),
            {"not user-derived", "user-derived", "unknown"},
        )

    def test_seeded_states_have_no_user_id_or_email_shape(self):
        self.assertEqual(user_scoped_findings(seed_states()), [])

    def test_pending_user_id_positive_control(self):
        clean = LarState(lar_id="chr_ada", pending=["life-event:1"])
        self.assertEqual(user_scoped_findings([clean]), [])
        seeded = LarState(
            lar_id="u1", pending=["alice@example.com", "user_123"]
        )
        found = {path for path, _text in user_scoped_findings([seeded])}
        self.assertEqual(
            found,
            {
                "state[0].lar_id",
                "state[0].pending[0]",
                "state[0].pending[1]",
            },
        )


if __name__ == "__main__":
    unittest.main()
