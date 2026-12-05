"""#351 merge-gate rules: five checks, no network (the fetcher is injected)."""

import contextlib
import io
import pathlib
import unittest

from scripts.merge_gate import collect, evaluate, main

HEAD = "a" * 40
OTHER = "b" * 40
T3 = ("risk:T3", "state:merge-ready")
ROOT = pathlib.Path(__file__).resolve().parents[1]


def review(login, state, sha=HEAD, at="2026-01-01T00:00:00Z", assoc="MEMBER"):
    return {"user": {"login": login}, "state": state, "commit_id": sha,
            "submitted_at": at, "author_association": assoc}


def comment(body, at="2026-01-01T00:00:00Z", login="owner", assoc="OWNER"):
    return {"body": body, "created_at": at,
            "user": {"login": login}, "author_association": assoc}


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
        self.assertIn("FAIL R1 seats: tier undecidable (no risk:* label)", out)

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
            comment(f"Security: no blocker at {HEAD}", at="2026-01-01T00:01:00Z", login="sec", assoc="MEMBER"),
            comment("Security: void", at="2026-01-01T00:02:00Z", login="sec", assoc="MEMBER"),
        ]
        self.assertFalse(status(run(labels=labels, reviews=two_seats(), comments=comments))["R2 security"])

    def test_t3_sensitive_area_needs_a_security_anchor(self):
        labels = T3 + ("area:auth",)
        self.assertFalse(status(run(labels=labels, reviews=two_seats(), comments=[owner_row()]))["R2 security"])

    def test_security_anchor_at_another_sha_fails(self):
        labels = T3 + ("area:secrets",)
        comments = [owner_row(), comment(f"Security: no blocker at {OTHER}", login="sec", assoc="MEMBER")]
        self.assertFalse(status(run(labels=labels, reviews=two_seats(), comments=comments))["R2 security"])

    def test_security_anchor_at_the_head_passes(self):
        labels = T3 + ("area:deploy",)
        comments = [owner_row(), comment(f"Security: no blocker at {HEAD}", login="sec", assoc="MEMBER")]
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
        self.assertIn("FAIL R0 input: pull request: missing head", out.getvalue())

    def test_failure_exit_code_and_last_line(self):
        rc, out = run_main(labels=T3, reviews=[review("alice", "APPROVED")], comments=[])
        self.assertEqual(rc, 1)
        self.assertEqual(out.strip().splitlines()[-1], f"MERGE-GATE FAIL at {HEAD}")
        self.assertIn("FAIL R1 seats:", out)


class AuthorisedIdentityTests(unittest.TestCase):
    """A write-access account can approve; only the Owner can write the Owner row."""

    def test_a_member_cannot_forge_the_owner_row(self):
        forged = comment(f"Owner approval — {HEAD} — by Owner", login="mallory", assoc="MEMBER")
        result = status(run(labels=T3, reviews=two_seats(), comments=[forged]))
        self.assertFalse(result["R3 owner"])

    def test_a_contributor_cannot_forge_the_owner_row(self):
        forged = comment(f"Owner approval — {HEAD} — by Owner", login="mallory", assoc="NONE")
        result = status(run(labels=T3, reviews=two_seats(), comments=[forged]))
        self.assertFalse(result["R3 owner"])

    def test_an_allowlisted_owner_login_may_write_the_owner_row(self):
        import scripts.merge_gate as gate

        gate.OWNER_LOGINS.add("chief")
        try:
            row = comment(f"Owner approval — {HEAD} — by Chief", login="chief", assoc="MEMBER")
            result = status(run(labels=T3, reviews=two_seats(), comments=[row]))
        finally:
            gate.OWNER_LOGINS.discard("chief")
        self.assertTrue(result["R3 owner"])

    def test_a_none_comment_cannot_supply_the_security_anchor(self):
        labels = T3 + ("area:security",)
        comments = [
            owner_row(),
            comment(f"Security: no blocker at {HEAD}", login="mallory", assoc="NONE"),
        ]
        self.assertFalse(status(run(labels=labels, reviews=two_seats(), comments=comments))["R2 security"])

    def test_a_contributor_change_request_does_not_pin_the_pr_red(self):
        reviews = [
            review("alice", "APPROVED", at="2026-01-01T00:00:00Z"),
            review("mallory", "CHANGES_REQUESTED", at="2026-01-01T00:01:00Z", assoc="CONTRIBUTOR"),
        ]
        result = status(run(labels=("risk:T2", "state:merge-ready"), reviews=reviews))
        self.assertTrue(result["R4 ordering"])


class SecurityClearanceTests(unittest.TestCase):
    labels = T3 + ("area:security",)

    def anchor(self, *comments):
        return status(run(labels=self.labels, reviews=two_seats(), comments=list(comments)))["R2 security"]

    def test_clear_is_an_acceptance_form(self):
        self.assertTrue(self.anchor(owner_row(), comment(f"Security: CLEAR at {HEAD}")))

    def test_blocked_is_a_veto_not_an_anchor(self):
        self.assertFalse(self.anchor(owner_row(), comment(f"Security: BLOCKED at {HEAD}")))

    def test_a_reviewed_phrasing_is_not_an_explicit_clearance(self):
        self.assertFalse(self.anchor(owner_row(), comment(f"Security: reviewed {HEAD} — no blocker")))

    def test_a_later_veto_overrides_an_earlier_clearance(self):
        comments = [
            owner_row(),
            comment(f"Security: no blocker at {HEAD}", at="2026-01-01T00:01:00Z"),
            comment(f"Security: BLOCKED at {HEAD}", at="2026-01-01T00:02:00Z"),
        ]
        self.assertFalse(self.anchor(*comments))

    def test_a_comment_at_another_sha_does_not_clear_the_head(self):
        self.assertFalse(self.anchor(owner_row(), comment(f"Security: no blocker at {OTHER}")))


class MalformedPayloadTests(unittest.TestCase):
    """A missing required field is a FAIL, in every path including merged."""

    def fail_closed(self, **kwargs):
        rc, out = run_main(**kwargs)
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL R0 input:", out)
        return out

    def test_a_change_request_without_a_timestamp_fails(self):
        changes = review("carol", "CHANGES_REQUESTED")
        del changes["submitted_at"]
        out = self.fail_closed(labels=T3, reviews=two_seats() + [changes], comments=[owner_row()])
        self.assertIn("missing submitted_at", out)

    def test_a_review_without_a_commit_id_fails(self):
        broken = review("alice", "APPROVED")
        del broken["commit_id"]
        self.fail_closed(labels=("risk:T1",), reviews=[broken])

    def test_a_comment_without_a_timestamp_fails(self):
        broken = owner_row()
        del broken["created_at"]
        self.fail_closed(labels=T3, reviews=two_seats(), comments=[broken])

    def test_a_malformed_review_fails_even_when_merged(self):
        broken = review("alice", "APPROVED")
        del broken["submitted_at"]
        self.fail_closed(labels=("risk:T1",), reviews=[broken], merged=True)

    def test_a_missing_draft_flag_is_not_guessed(self):
        data = payloads(labels=("risk:T1",), reviews=[review("alice", "APPROVED")])
        del data["/repos/o/r/pulls/7"]["draft"]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = main(["--repo", "o/r", "--pr", "7"], fetcher=lambda path: data[path])
        self.assertEqual(rc, 1)
        self.assertIn("draft is not a boolean", out.getvalue())


class RiskTierTests(unittest.TestCase):
    def test_a_lowercase_tier_is_undecidable(self):
        rc, out = run_main(labels=("risk:t3", "state:merge-ready"), reviews=two_seats())
        self.assertEqual(rc, 1)
        self.assertIn("FAIL R1 seats: tier undecidable (risk:t3)", out)
        self.assertIn("PASS R2 security: n/a", out)

    def test_an_unlisted_tier_is_undecidable(self):
        rc, out = run_main(labels=("risk:T4", "state:merge-ready"), reviews=two_seats())
        self.assertEqual(rc, 1)
        self.assertIn("tier undecidable (risk:T4)", out)

    def test_two_tiers_are_undecidable(self):
        rc, out = run_main(labels=("risk:T2", "risk:T3", "state:merge-ready"), reviews=two_seats(), comments=[owner_row()])
        self.assertEqual(rc, 1)
        self.assertIn("tier undecidable (risk:T2, risk:T3)", out)


class WorkflowTests(unittest.TestCase):
    """Comment edits and deletions must re-evaluate a PR's verdict."""

    def text(self):
        return (ROOT / ".github/workflows/merge-gate.yml").read_text(encoding="utf-8")

    def test_issue_comments_trigger_the_gate(self):
        self.assertIn("issue_comment:", self.text())

    def test_issue_comment_events_are_only_pull_requests(self):
        self.assertIn("github.event.issue.pull_request != null", self.text())

    def test_the_comment_event_reads_its_number_from_the_issue(self):
        self.assertIn("github.event.issue.number", self.text())

    def test_the_run_can_read_issue_comments(self):
        self.assertIn("issues: read", self.text())


if __name__ == "__main__":
    unittest.main()
