"""The merge gate reads its seat policy from this file, so it has a test.

The gate reads `.github/agent/review-policy.json` from the **base** branch, and it
refuses a T3 pull request whose declared seat count exceeds the number of review
logins the policy names. That rule is the whole reason this policy is a file
instead of a constant: raising the seat count without adding a login is how one
account comes to occupy two seats.

Lares is at one seat today, a recorded deviation from the PLAYBOOK 11.16 floor of
two (Chief ruling C, 2026-12-06). The deviation is only sound while the file names
one login per seat plus the extra one-seat conditions, so those are asserted here
against the file that ships, not against a copy.
"""

import json
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
POLICY = ROOT / ".github" / "agent" / "review-policy.json"
ROOT_POLICY = ROOT / "review-policy.json"


class ReviewPolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = json.loads(POLICY.read_text(encoding="utf-8"))
        self.note = self.policy["note"]

    def test_the_policy_exists_and_reads_as_json(self):
        self.assertEqual(self.policy["version"], 2)

    def test_the_keys_are_the_ones_the_gate_reads(self):
        self.assertEqual(
            list(self.policy),
            ["version", "note", "reviewers", "requiredPass", "writers", "authors", "t3Seats"],
        )

    def test_the_verdict_login_is_one_the_policy_admits(self):
        self.assertIn(self.policy["requiredPass"], self.policy["reviewers"])
        self.assertIn(self.policy["requiredPass"], self.policy["writers"])

    def test_t3_seats_never_exceed_the_logins_the_policy_names(self):
        seats = self.policy["t3Seats"]
        self.assertIsInstance(seats, int)
        self.assertGreaterEqual(seats, 1)
        self.assertLessEqual(seats, len(set(self.policy["reviewers"])))

    def test_one_seat_carries_the_conditions_that_make_it_sound(self):
        # A deviation from the PLAYBOOK 11.16 floor is only reviewable if the file
        # states the floor, the per-seat login rule, and the extra one-seat rows.
        self.assertEqual(self.policy["t3Seats"], 1)
        self.assertIn("11.16", self.note)
        self.assertIn("distinct login per declared seat", self.note)
        self.assertIn("Security clearance", self.note)
        self.assertIn("owner", self.note)

    def test_the_note_states_the_rule_the_gate_enforces(self):
        self.assertIn("t3Seats", self.note)
        self.assertIn("base branch", self.note)

    def test_authors_are_commit_addresses_and_match_the_root_list(self):
        authors = self.policy["authors"]
        self.assertTrue(authors)
        for entry in authors:
            self.assertIn("@", entry, entry)
        self.assertEqual(authors, json.loads(ROOT_POLICY.read_text(encoding="utf-8"))["authors"])


if __name__ == "__main__":
    unittest.main()
