"""#351 merge-gate rules: five checks, no network (the fetcher is injected)."""

import contextlib
import io
import unittest

from scripts.merge_gate import collect, evaluate, main

HEAD = "a" * 40
OTHER = "b" * 40
T3 = ("risk:T3", "state:merge-ready")


def review(login, state, sha=HEAD, at="2026-01-01T00:00:00Z", assoc="MEMBER"):
    return {"user": {"login": login}, "state": state, "commit_id": sha,
            "submitted_at": at, "author_association": assoc}


def comment(body, at="2026-01-01T00:00:00Z"):
    return {"body": body, "created_at": at}


def payloads(labels=(), reviews=(), comments=(), draft=False, merged=False):
    return {
        "/repos/o/r/pulls/7": {
            "head": {"sha": HEAD},
            "labels": [{"name": n} for n in labels],
            "draft": draft,
            "merged": merged,
        },
        "/repos/o/r/pulls/7/reviews": list(reviews),
        "/repos/o/r/issues/7/comments": list(comments),
    }


def run(**kwargs):
    data = payloads(**kwargs)
    return evaluate(*collect(lambda path: data[path], "o/r", 7))


def status(results):
    return {rule: ok for ok, rule, _ in results}


def run_main(**kwargs):
    data = payloads(**kwargs)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = main(["--repo", "o/r", "--pr", "7"], fetcher=lambda path: data[path])
    return rc, out.getvalue()


def two_seats():
    return [review("alice", "APPROVED"), review("bob", "APPROVED")]


def owner_row(sha=HEAD):
    return comment(f"Owner approval — {sha} — by Owner")


class MergeGateRuleTests(unittest.TestCase):
    def test_t3_with_one_seat_fails(self):
        self.assertFalse(status(run(labels=T3, reviews=[review("alice", "APPROVED")]))["R1 seats"])

    def test_t3_with_two_distinct_seats_passes(self):
        rc, out = run_main(labels=T3, reviews=two_seats(), comments=[owner_row()])
        self.assertEqual(rc, 0, out)
        self.assertEqual(out.strip().splitlines()[-1], f"MERGE-GATE PASS at {HEAD}")

    def test_owner_row_at_another_sha_fails(self):
        result = status(run(labels=T3, reviews=two_seats(), comments=[owner_row(OTHER)]))
        self.assertFalse(result["R3 owner"])

    def test_owner_row_with_a_prefix_only_fails(self):
        result = status(run(labels=T3, reviews=two_seats(), comments=[comment("Owner approval — aaaaaaaaaaaa — by Owner")]))
        self.assertFalse(result["R3 owner"])

    def test_change_request_after_the_newest_approval_fails(self):
        reviews = [
            review("alice", "APPROVED", at="2026-01-01T00:00:00Z"),
            review("bob", "APPROVED", at="2026-01-01T00:01:00Z"),
            review("carol", "CHANGES_REQUESTED", at="2026-01-01T00:02:00Z"),
        ]
        result = status(run(labels=T3, reviews=reviews, comments=[owner_row()]))
        self.assertFalse(result["R4 ordering"])

    def test_change_request_before_the_newest_approval_is_ok(self):
        reviews = [
            review("carol", "CHANGES_REQUESTED", at="2026-01-01T00:00:00Z"),
            review("alice", "APPROVED", at="2026-01-01T00:01:00Z"),
            review("bob", "APPROVED", at="2026-01-01T00:02:00Z"),
        ]
        result = status(run(labels=T3, reviews=reviews, comments=[owner_row()]))
        self.assertTrue(result["R4 ordering"])

    def test_draft_fails(self):
        self.assertFalse(status(run(labels=T3, reviews=two_seats(), comments=[owner_row()], draft=True))["R5 state"])

    def test_state_hold_fails(self):
        labels = T3 + ("state:hold",)
        self.assertFalse(status(run(labels=labels, reviews=two_seats(), comments=[owner_row()]))["R5 state"])

    def test_t2_single_seat_passes_without_an_owner_row(self):
        rc, out = run_main(labels=("risk:T2", "state:merge-ready"), reviews=[review("alice", "APPROVED")])
        self.assertEqual(rc, 0, out)
        self.assertIn("PASS R3 owner: n/a", out)

    def test_a_pr_without_a_risk_label_fails_closed(self):
        rc, out = run_main(labels=(), reviews=[review("alice", "APPROVED")])
        self.assertEqual(rc, 1)
        self.assertIn("FAIL R1 seats: no risk:* label; tier undecidable", out)

    def test_every_tier_needs_one_authorised_approval(self):
        rc, out = run_main(labels=("risk:T1", "state:merge-ready"), reviews=[])
        self.assertEqual(rc, 1)
        self.assertIn("FAIL R1 seats: 0 distinct authorised APPROVED at head (need 1)", out)

    def test_a_contributor_approval_does_not_count(self):
        rc, out = run_main(labels=("risk:T2", "state:merge-ready"),
                           reviews=[review("random", "APPROVED", assoc="CONTRIBUTOR")])
        self.assertEqual(rc, 1)
        self.assertIn("FAIL R1 seats: 0 distinct", out)

    def test_a_review_without_an_association_does_not_count(self):
        bare = {"user": {"login": "alice"}, "state": "APPROVED", "commit_id": HEAD,
                "submitted_at": "2026-01-01T00:00:00Z"}
        rc, out = run_main(labels=("risk:T2", "state:merge-ready"), reviews=[bare])
        self.assertEqual(rc, 1)
        self.assertIn("FAIL R1 seats: 0 distinct", out)

    def test_merged_pr_takes_r5_as_n_a(self):
        rc, out = run_main(labels=("risk:T1",), reviews=[review("alice", "APPROVED")], merged=True)
        self.assertEqual(rc, 0, out)
        self.assertIn("PASS R5 state: n/a (merged; nothing left to gate)", out)

    def test_security_void_supersedes_an_earlier_anchor(self):
        labels = T3 + ("area:security",)
        comments = [
            owner_row(),
            comment(f"Security: reviewed {HEAD} — no blocker", at="2026-01-01T00:01:00Z"),
            comment("Security: void", at="2026-01-01T00:02:00Z"),
        ]
        self.assertFalse(status(run(labels=labels, reviews=two_seats(), comments=comments))["R2 security"])

    def test_t3_sensitive_area_needs_a_security_anchor(self):
        labels = T3 + ("area:auth",)
        self.assertFalse(status(run(labels=labels, reviews=two_seats(), comments=[owner_row()]))["R2 security"])

    def test_security_anchor_at_another_sha_fails(self):
        labels = T3 + ("area:secrets",)
        comments = [owner_row(), comment(f"Security: reviewed {OTHER} — no blocker")]
        self.assertFalse(status(run(labels=labels, reviews=two_seats(), comments=comments))["R2 security"])

    def test_security_anchor_at_the_head_passes(self):
        labels = T3 + ("area:deploy",)
        comments = [owner_row(), comment(f"Security: reviewed {HEAD} — no blocker")]
        self.assertTrue(status(run(labels=labels, reviews=two_seats(), comments=comments))["R2 security"])

    def test_api_failure_is_a_fail_not_a_silent_pass(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = main(
                ["--repo", "o/r", "--pr", "7"],
                fetcher=lambda path: (_ for _ in ()).throw(RuntimeError("rate limited")),
            )
        text = out.getvalue()
        self.assertEqual(rc, 1)
        self.assertIn("FAIL R0 api: RuntimeError: rate limited", text)
        self.assertTrue(text.strip().splitlines()[-1].startswith("MERGE-GATE FAIL at"))

    def test_missing_head_payload_fails_closed(self):
        data = {
            "/repos/o/r/pulls/7": {},
            "/repos/o/r/pulls/7/reviews": [],
            "/repos/o/r/issues/7/comments": [],
        }
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = main(["--repo", "o/r", "--pr", "7"], fetcher=lambda path: data[path])
        self.assertEqual(rc, 1)
        self.assertIn("FAIL R0 api: KeyError", out.getvalue())

    def test_failure_exit_code_and_last_line(self):
        rc, out = run_main(labels=T3, reviews=[review("alice", "APPROVED")], comments=[])
        self.assertEqual(rc, 1)
        self.assertEqual(out.strip().splitlines()[-1], f"MERGE-GATE FAIL at {HEAD}")
        self.assertIn("FAIL R1 seats:", out)


if __name__ == "__main__":
    unittest.main()
