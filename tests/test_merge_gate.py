"""#351 merge-gate rules: five checks, no network (the fetcher is injected)."""

import base64
import contextlib
import hashlib
import io
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock

from scripts.merge_gate import TRUST_ROOT, collect, evaluate, load_policy, main, security_state

HEAD = "a" * 40
OTHER = "b" * 40
# The pull request's base commit: the side of the comparison a head cannot move.
BASE_SHA = "c" * 40
GATE_WORKFLOW_DIR = ".github/workflows"
GATE_WORKFLOW = GATE_WORKFLOW_DIR + "/merge-gate.yml"
FENCE_WORKFLOW = GATE_WORKFLOW_DIR + "/merge-gate-fence.yml"
GATE_BODY = b"name: Merge gate\njobs:\n  merge-gate:\n    name: merge-gate\n"
FENCE_BODY = b"name: Merge gate fence\non:\n  pull_request_target:\n    types: [opened]\n"
CI_WORKFLOW = GATE_WORKFLOW_DIR + "/ci.yml"
CI_BODY = b"name: CI\non:\n  push:\n"
T3 = ("risk:T3", "state:merge-ready")
ROOT = pathlib.Path(__file__).resolve().parents[1]


def review(login, state, sha=HEAD, at="2026-01-01T00:00:00Z", assoc="MEMBER", body=""):
    """A review payload as the API returns it: submitted_at and created_at."""
    return {"user": {"login": login}, "state": state, "commit_id": sha,
            "submitted_at": at, "created_at": at, "body": body,
            "author_association": assoc}


def comment(body, at="2026-01-01T00:00:00Z", login="owner", assoc="OWNER"):
    return {"body": body, "created_at": at,
            "user": {"login": login}, "author_association": assoc}


def contents(body):
    """A ``contents`` API payload for one file, base64 as the API returns it."""
    return {"type": "file", "encoding": "base64",
            "content": base64.b64encode(body).decode()}


def blob_sha(body):
    """The git blob id of a body, as the contents listing reports it."""
    return hashlib.sha1(b"blob %d\0" % len(body) + body).hexdigest()


def workflow_listing(bodies):
    """A ``contents`` payload for the workflow directory (#561)."""
    return [
        {"type": "file", "name": path.rsplit("/", 1)[-1], "path": path,
         "sha": blob_sha(body), "size": len(body)}
        for path, body in bodies.items()
    ]


def workflows_path(ref):
    return f"/repos/o/r/contents/{GATE_WORKFLOW_DIR}?ref={ref}"


def payloads(labels=(), reviews=(), comments=(), draft=False, merged=False,
             head_at="2026-01-01T00:00:00Z", files=(), changed_files=None,
             base_body=GATE_BODY, head_body=GATE_BODY,
             base_workflows=None, head_workflows=None):
    if changed_files is None:
        changed_files = len(files)
    base_bodies = {GATE_WORKFLOW: base_body, FENCE_WORKFLOW: FENCE_BODY}
    head_bodies = {GATE_WORKFLOW: head_body, FENCE_WORKFLOW: FENCE_BODY}
    base_bodies.update(base_workflows or {})
    head_bodies.update(head_workflows or {})
    return {
        "/repos/o/r/pulls/7": {
            "head": {"sha": HEAD},
            "base": {"sha": BASE_SHA},
            "labels": [{"name": n} for n in labels],
            "draft": draft,
            "merged": merged,
            "changed_files": changed_files,
        },
        "/repos/o/r/commits/" + HEAD: {
            "sha": HEAD,
            "commit": {"committer": {"date": head_at}},
        },
        "/repos/o/r/pulls/7/reviews": list(reviews),
        "/repos/o/r/issues/7/comments": list(comments),
        "/repos/o/r/pulls/7/files": list(files),
        workflows_path(BASE_SHA): workflow_listing(base_bodies),
        workflows_path(HEAD): workflow_listing(head_bodies),
    }


def run(**kwargs):
    data = payloads(**kwargs)
    return evaluate(*collect(lambda path: data[path], "o/r", 7))


def status(results):
    return {rule: ok for ok, rule, _ in results}


def two_seat_policy(directory):
    """A policy that still asks T3 for two seats.

    The repository's own policy is one seat (#428), and the gate reads it from
    the base branch, so a test about declared-seat arithmetic has to pin the
    count instead of inheriting whatever the repo currently says.
    """
    path = pathlib.Path(directory) / "two-seat-policy.json"
    # #532: two seats need two reviewer logins in the same policy file.
    path.write_text(json.dumps(
        {"t3Seats": 2, "reviewers": ["HugoXK-bot", "Lares Review 2"]}), encoding="utf-8")
    return path


def run_main(**kwargs):
    policy = kwargs.pop("policy", None)
    data = payloads(**kwargs)
    out = io.StringIO()
    with tempfile.TemporaryDirectory() as tmp:
        if policy is None:
            policy = two_seat_policy(tmp)
        argv = ["--repo", "o/r", "--pr", "7", "--policy", str(policy)]
        with contextlib.redirect_stdout(out):
            rc = main(argv, fetcher=lambda path: data[path])
    return rc, out.getvalue()


def two_seats():
    return [review("alice", "APPROVED"), review("bob", "APPROVED")]


def owner_row(sha=HEAD):
    return comment(f"Owner approval — {sha} — by Owner")


def seat_review(seat, of, login="bot", at="2026-01-01T00:01:00Z", state="APPROVED",
                body_sha=HEAD):
    """A verdict body as the review seats actually write it."""
    body = (f"Verdict: {state} at {body_sha}\n"
            f"Seat: {seat} of {of}\n"
            f"Reviewer: HugoXK-bot\n"
            f"Written-by: Lares Review Lead\n")
    return review(login, state, at=at, assoc="COLLABORATOR", body=body)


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

    def test_a_dismissed_verdict_retires_the_earlier_approval_at_the_head(self):
        # #780 at the 00:32 gate run: both verdicts share submitted_at and the
        # newer one (higher id) is DISMISSED, so the reviewer's effective state
        # has no approval even though the earlier row still says APPROVED.
        labels = ("risk:T2", "state:merge-ready")
        first = review("bot", "APPROVED", assoc="COLLABORATOR")
        later = review("bot", "DISMISSED", assoc="COLLABORATOR")
        first["id"], later["id"] = 6402537382, 6402537409
        rc, out = run_main(labels=labels, reviews=[first, later])
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL R1 seats: 0 distinct authorised APPROVED at head "
                      "(need 1)", out)

        # A fresh single APPROVED verdict at the same head is effective again.
        fresh = review("bot", "APPROVED", assoc="COLLABORATOR",
                       at="2026-01-01T00:01:00Z")
        fresh["id"] = 6403230759
        result = status(run(labels=labels, reviews=[first, later, fresh]))
        self.assertTrue(result["R1 seats"])

    def test_a_commented_review_does_not_retire_the_approval(self):
        # GitHub's effective decisions are the latest opinionated review;
        # COMMENTED is not one, so a discussion review does not revoke a PASS.
        labels = ("risk:T2", "state:merge-ready")
        approved = review("bot", "APPROVED", assoc="COLLABORATOR")
        approved["id"] = 1
        commented = review("bot", "COMMENTED", assoc="COLLABORATOR",
                           at="2026-01-01T00:01:00Z")
        commented["id"] = 2
        result = status(run(labels=labels, reviews=[approved, commented]))
        self.assertTrue(result["R1 seats"])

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
            "/repos/o/r/pulls/7/files": [],
        }
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = main(["--repo", "o/r", "--pr", "7"], fetcher=lambda path: data[path])
        self.assertEqual(rc, 1)
        self.assertIn("FAIL R0 input: pull request: missing head", out.getvalue())

    def test_failure_exit_code_and_last_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, out = run_main(labels=T3, reviews=[review("alice", "APPROVED")], comments=[],
                               policy=two_seat_policy(tmp))
        self.assertEqual(rc, 1)
        self.assertEqual(out.strip().splitlines()[-1], f"MERGE-GATE FAIL at {HEAD}")
        self.assertIn("FAIL R1 seats:", out)


class ShippedPolicyIsolationTests(unittest.TestCase):
    """The checkout's policy file is not an input to the gate-logic assertions.

    ``main`` resolves its default policy path against the working directory, so
    these tests silently inherited whatever ``.github/agent/review-policy.json``
    said: the shipped file dropped T3 to a single seat (#428, Chief ruling C) and
    turned the suite red without touching the gate or these assertions.
    """

    def test_a_one_seat_shipped_policy_does_not_lower_the_pinned_seat_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = pathlib.Path(tmp) / ".github" / "agent"
            agent.mkdir(parents=True)
            (agent / "review-policy.json").write_text(
                json.dumps({"t3Seats": 1}), encoding="utf-8")
            previous = os.getcwd()
            os.chdir(tmp)
            try:
                rc, out = run_main(labels=T3, reviews=two_seats(), comments=[owner_row()])
            finally:
                os.chdir(previous)
        self.assertEqual(rc, 0, out)
        self.assertIn("PASS R1 seats: 2 distinct authorised APPROVED at head (need 2)", out)


class SeatDeclarationTests(unittest.TestCase):
    """T3 counts declared seats; the pinned policy asks for two of them."""

    def test_two_declared_seats_from_one_account_pass_t3(self):
        reviews = [seat_review(1, 2, at="2026-01-01T00:01:00Z"),
                   seat_review(2, 2, at="2026-01-01T00:02:00Z")]
        with tempfile.TemporaryDirectory() as tmp:
            rc, out = run_main(labels=T3, reviews=reviews, comments=[owner_row()],
                               policy=two_seat_policy(tmp))
        self.assertEqual(rc, 0, out)
        self.assertIn("PASS R1 seats: 2 distinct authorised APPROVED at head (need 2)", out)

    def test_the_same_declared_seat_twice_is_one_seat(self):
        reviews = [seat_review(1, 2, at="2026-01-01T00:01:00Z"),
                   seat_review(1, 2, at="2026-01-01T00:02:00Z")]
        with tempfile.TemporaryDirectory() as tmp:
            rc, out = run_main(labels=T3, reviews=reviews, comments=[owner_row()],
                               policy=two_seat_policy(tmp))
        self.assertEqual(rc, 1)
        self.assertIn("FAIL R1 seats: 1 distinct authorised APPROVED at head (need 2)", out)

    def test_one_account_with_no_declaration_is_still_one_seat(self):
        reviews = [review("bot", "APPROVED", assoc="COLLABORATOR"),
                   review("bot", "APPROVED", assoc="COLLABORATOR")]
        result = status(run(labels=T3, reviews=reviews, comments=[owner_row()]))
        self.assertFalse(result["R1 seats"])

    def test_a_single_declared_seat_does_not_fill_t3(self):
        reviews = [seat_review(1, 2, at="2026-01-01T00:01:00Z")]
        result = status(run(labels=T3, reviews=reviews, comments=[owner_row()]))
        self.assertFalse(result["R1 seats"])

    def test_two_accounts_without_declarations_still_fill_two_seats(self):
        rc, out = run_main(labels=T3, reviews=two_seats(), comments=[owner_row()])
        self.assertEqual(rc, 0, out)

    def test_the_policy_file_may_lower_the_t3_seat_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = pathlib.Path(tmp) / "review-policy.json"
            policy.write_text(json.dumps({"t3Seats": 1}), encoding="utf-8")
            data = payloads(labels=T3, reviews=[seat_review(1, 1)],
                            comments=[owner_row(),
                                      comment(f"Security: no blocker at {HEAD}",
                                              login="sec", assoc="MEMBER")])
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = main(["--repo", "o/r", "--pr", "7", "--policy", str(policy)],
                          fetcher=lambda path: data[path])
        self.assertEqual(rc, 0, out.getvalue())
        self.assertIn("PASS R1 seats: 1 distinct authorised APPROVED at head (need 1)", out.getvalue())

    def test_the_policy_may_allowlist_a_seat_login(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = pathlib.Path(tmp) / "review-policy.json"
            policy.write_text(json.dumps({"seatLogins": ["seatbot"]}), encoding="utf-8")
            data = payloads(labels=("risk:T2", "state:merge-ready"),
                            reviews=[review("seatbot", "APPROVED", assoc="NONE")])
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = main(["--repo", "o/r", "--pr", "7", "--policy", str(policy)],
                          fetcher=lambda path: data[path])
        self.assertEqual(rc, 0, out.getvalue())

    def test_a_malformed_policy_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = pathlib.Path(tmp) / "review-policy.json"
            policy.write_text(json.dumps({"t3Seats": 0}), encoding="utf-8")
            data = payloads(labels=T3, reviews=two_seats(), comments=[owner_row()])
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = main(["--repo", "o/r", "--pr", "7", "--policy", str(policy)],
                          fetcher=lambda path: data[path])
        self.assertEqual(rc, 1)
        self.assertIn("FAIL R0 input: policy", out.getvalue())
        self.assertIn("t3Seats must be a positive integer", out.getvalue())

    def test_a_missing_explicit_policy_fails_closed(self):
        data = payloads(labels=T3, reviews=two_seats(), comments=[owner_row()])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = main(["--repo", "o/r", "--pr", "7", "--policy", "/nonexistent/policy.json"],
                      fetcher=lambda path: data[path])
        self.assertEqual(rc, 1)
        self.assertIn("FAIL R0 input: policy", out.getvalue())


class ReviewBindingTests(unittest.TestCase):
    """A review counts only when its bytes, its commit id and the head agree."""

    def test_a_body_that_binds_another_sha_does_not_count(self):
        stale = review("alice", "APPROVED", body=f"Verdict: PASS at {OTHER}")
        rc, out = run_main(labels=("risk:T1", "state:merge-ready"), reviews=[stale])
        self.assertEqual(rc, 1)
        self.assertIn("FAIL R1 seats: 0 distinct", out)

    def test_a_body_that_binds_the_head_counts(self):
        fresh = review("alice", "APPROVED", body=f"Verdict: PASS at {HEAD}")
        rc, out = run_main(labels=("risk:T1", "state:merge-ready"), reviews=[fresh])
        self.assertEqual(rc, 0, out)

    def test_a_review_submitted_before_the_head_commit_does_not_count(self):
        early = review("alice", "APPROVED", at="2026-01-01T00:00:00Z",
                       body=f"Verdict: PASS at {HEAD}")
        rc, out = run_main(labels=("risk:T1", "state:merge-ready"), reviews=[early],
                           head_at="2026-01-02T00:00:00Z")
        self.assertEqual(rc, 1)
        self.assertIn("FAIL R1 seats: 0 distinct", out)

    def test_a_retargeted_change_request_does_not_pin_the_head_red(self):
        retargeted = review("carol", "CHANGES_REQUESTED", at="2026-01-01T00:01:00Z",
                            body=f"Verdict: REQUEST_CHANGES at {OTHER}")
        fresh = review("alice", "APPROVED", at="2026-01-01T00:02:00Z")
        result = status(run(labels=("risk:T2", "state:merge-ready"),
                            reviews=[fresh, retargeted]))
        self.assertTrue(result["R4 ordering"])

    def test_a_head_commit_payload_that_disagrees_with_the_pr_fails(self):
        data = payloads(labels=("risk:T1",), reviews=[review("alice", "APPROVED")])
        data["/repos/o/r/commits/" + HEAD]["sha"] = OTHER
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = main(["--repo", "o/r", "--pr", "7"], fetcher=lambda path: data[path])
        self.assertEqual(rc, 1)
        self.assertIn("head commit: sha does not match the pull request head", out.getvalue())


class OwnerRowFormTests(unittest.TestCase):
    def test_the_canonical_owner_row_with_at_passes(self):
        row = comment(f"Owner approval — {HEAD} at 2026-12-04T13:27:53Z")
        rc, out = run_main(labels=T3, reviews=two_seats(), comments=[row])
        self.assertEqual(rc, 0, out)

    def test_the_delegated_owner_row_still_passes(self):
        row = comment(f"Owner approval — {HEAD} — by Chief (delegated)")
        rc, out = run_main(labels=T3, reviews=two_seats(), comments=[row])
        self.assertEqual(rc, 0, out)

    def test_a_canonical_row_for_another_sha_fails(self):
        row = comment(f"Owner approval — {OTHER} at 2026-12-04T13:27:53Z")
        self.assertFalse(status(run(labels=T3, reviews=two_seats(), comments=[row]))["R3 owner"])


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


class OneSeatT3SecurityTests(unittest.TestCase):
    """#525: a one-seat T3 carries the Security row in every area."""

    labels = T3 + ("area:core",)

    @staticmethod
    def evaluate_t3(reviews, comments, policy):
        data = payloads(labels=OneSeatT3SecurityTests.labels,
                        reviews=reviews, comments=comments)
        return status(evaluate(*collect(lambda path: data[path], "o/r", 7),
                               policy=policy))

    def test_a_one_seat_t3_outside_a_sensitive_area_needs_a_security_anchor(self):
        result = self.evaluate_t3([seat_review(1, 1)], [owner_row()], {"t3Seats": 1})
        self.assertFalse(result["R2 security"])

    def test_a_one_seat_t3_outside_a_sensitive_area_passes_with_a_clearance(self):
        comments = [
            owner_row(),
            comment(f"Security: no blocker at {HEAD}", login="sec", assoc="MEMBER"),
        ]
        result = self.evaluate_t3([seat_review(1, 1)], comments, {"t3Seats": 1})
        self.assertTrue(result["R2 security"])

    def test_a_two_seat_t3_outside_a_sensitive_area_keeps_n_a(self):
        result = self.evaluate_t3(two_seats(), [owner_row()], {"t3Seats": 2})
        self.assertTrue(result["R2 security"])

    def test_a_t2_outside_a_sensitive_area_keeps_n_a(self):
        data = payloads(labels=("risk:T2", "state:merge-ready", "area:core"),
                        reviews=[review("alice", "APPROVED")])
        result = status(evaluate(*collect(lambda path: data[path], "o/r", 7),
                                 policy={"t3Seats": 1}))
        self.assertTrue(result["R2 security"])

    def test_the_gate_prints_the_missing_clearance_for_a_one_seat_t3_core_pr(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = pathlib.Path(tmp) / "review-policy.json"
            policy.write_text(json.dumps({"t3Seats": 1}), encoding="utf-8")
            data = payloads(labels=self.labels, reviews=[seat_review(1, 1)],
                            comments=[owner_row()])
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = main(["--repo", "o/r", "--pr", "7", "--policy", str(policy)],
                          fetcher=lambda path: data[path])
        self.assertEqual(rc, 1, out.getvalue())
        self.assertIn(
            "FAIL R2 security: no explicit, un-voided Security: clearance at the head",
            out.getvalue())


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


class UnconditionalSecurityBlockTests(unittest.TestCase):
    """#455: a security veto fails R2 at any tier and any area."""

    @staticmethod
    def r2(result):
        return [row for row in result if row[1] == "R2 security"][0]

    def test_a_t2_non_sensitive_pr_with_the_label_fails(self):
        result = run(
            labels=("risk:T2", "state:merge-ready", "area:memory", "security-block"),
            reviews=[review("alice", "APPROVED")],
        )
        self.assertFalse(status(result)["R2 security"])
        self.assertIn("security-block is set", self.r2(result)[2])

    def test_a_clearance_line_does_not_outvote_the_label(self):
        result = run(
            labels=("risk:T2", "state:merge-ready", "area:memory", "security-block"),
            reviews=[review("alice", "APPROVED")],
            comments=[comment(f"Security: no blocker at {HEAD}", login="sec", assoc="MEMBER")],
        )
        self.assertFalse(status(result)["R2 security"])

    def test_a_blocked_comment_at_head_fails_without_the_label(self):
        result = run(
            labels=T3 + ("area:memory",),
            reviews=two_seats(),
            comments=[owner_row(), comment(f"Security: BLOCKED at {HEAD}", login="sec", assoc="MEMBER")],
        )
        self.assertFalse(status(result)["R2 security"])
        self.assertIn("Security: BLOCKED", self.r2(result)[2])

    def test_neither_label_nor_comment_keeps_the_historical_answer(self):
        result = run(
            labels=("risk:T2", "state:merge-ready", "area:memory"),
            reviews=[review("alice", "APPROVED")],
        )
        self.assertTrue(status(result)["R2 security"])
        self.assertEqual(self.r2(result)[2], "n/a (not T3 + sensitive area)")


class VoidScopeTests(unittest.TestCase):
    """#455: `Security: void` clears only the head it names (or a bare one).

    A void that names another sha must not erase a head-bound veto; otherwise
    an authorised account could fail-open the gate with one comment about some
    unrelated commit while the docs promise "a comment about another sha is
    ignored".
    """

    labels = T3 + ("area:security",)

    @staticmethod
    def r2(result):
        return [row for row in result if row[1] == "R2 security"][0]

    def anchor(self, *comments):
        return status(run(labels=self.labels, reviews=two_seats(), comments=list(comments)))["R2 security"]

    def test_a_void_at_the_head_clears_a_clearance(self):
        comments = [
            owner_row(),
            comment(f"Security: no blocker at {HEAD}", at="2026-01-01T00:01:00Z"),
            comment(f"Security: void {HEAD}", at="2026-01-01T00:02:00Z"),
        ]
        self.assertIsNone(security_state(comments, HEAD))

    def test_a_bare_void_clears_a_clearance(self):
        comments = [
            owner_row(),
            comment(f"Security: no blocker at {HEAD}", at="2026-01-01T00:01:00Z"),
            comment("Security: void", at="2026-01-01T00:02:00Z"),
        ]
        self.assertIsNone(security_state(comments, HEAD))

    def test_a_void_at_another_sha_does_not_erase_a_head_veto(self):
        comments = [
            owner_row(),
            comment(f"Security: no blocker at {HEAD}", at="2026-01-01T00:01:00Z"),
            comment(f"Security: BLOCKED at {HEAD}", at="2026-01-01T00:02:00Z"),
            comment(f"Security: void {OTHER}", at="2026-01-01T00:03:00Z"),
        ]
        self.assertIs(security_state(comments, HEAD), False)

    def test_a_veto_at_another_sha_still_does_not_touch_the_head(self):
        comments = [
            owner_row(),
            comment(f"Security: no blocker at {HEAD}", at="2026-01-01T00:01:00Z"),
            comment(f"Security: BLOCKED at {OTHER}", at="2026-01-01T00:02:00Z"),
        ]
        self.assertTrue(security_state(comments, HEAD))

    def test_a_void_at_a_short_sha_of_another_commit_does_not_erase_a_veto(self):
        # 12-hex prefixes are the review convention here, so a void naming one
        # is a comment about another sha, not a bare void.
        comments = [
            owner_row(),
            comment(f"Security: BLOCKED at {HEAD}", at="2026-01-01T00:02:00Z"),
            comment(f"Security: void at {OTHER[:12]}", at="2026-01-01T00:03:00Z"),
        ]
        self.assertIs(security_state(comments, HEAD), False)
        result = run(
            labels=("risk:T2", "state:merge-ready", "area:memory"),
            reviews=[review("alice", "APPROVED")],
            comments=comments[1:],
        )
        self.assertFalse(status(result)["R2 security"])

    def test_r2_still_fails_when_another_shas_void_follows_the_veto(self):
        result = run(
            labels=("risk:T2", "state:merge-ready", "area:memory"),
            reviews=[review("alice", "APPROVED")],
            comments=[
                comment(f"Security: BLOCKED at {HEAD}", login="sec", assoc="MEMBER",
                        at="2026-01-01T00:01:00Z"),
                comment(f"Security: void {OTHER}", login="sec", assoc="MEMBER",
                        at="2026-01-01T00:02:00Z"),
            ],
        )
        self.assertFalse(status(result)["R2 security"])
        self.assertIn("Security: BLOCKED", self.r2(result)[2])

    def test_a_short_prefix_clearance_at_the_head_counts(self):
        # 12-hex prefixes are how this repo writes Security rows; a clearance
        # at one must count on T3 + sensitive, not be dropped as "no comment".
        comments = [
            owner_row(),
            comment(f"Security: no blocker at {HEAD[:12]}", at="2026-01-01T00:01:00Z"),
        ]
        self.assertIs(security_state(comments, HEAD), True)
        result = run(labels=self.labels, reviews=two_seats(), comments=comments)
        self.assertTrue(status(result)["R2 security"], self.r2(result)[2])

    def test_a_short_prefix_veto_at_the_head_blocks(self):
        comments = [
            owner_row(),
            comment(f"Security: BLOCKED at {HEAD[:12]}", at="2026-01-01T00:01:00Z"),
        ]
        self.assertIs(security_state(comments, HEAD), False)

    def test_a_short_prefix_veto_blocks_a_t2_pr(self):
        # #455's window: the comment alone must fail R2 before the label lands,
        # and a 12-hex head reference is the normal way it is written here.
        result = run(
            labels=("risk:T2", "state:merge-ready", "area:memory"),
            reviews=[review("alice", "APPROVED")],
            comments=[comment(f"Security: BLOCKED at {HEAD[:12]}",
                              login="sec", assoc="MEMBER")],
        )
        self.assertFalse(status(result)["R2 security"])
        self.assertIn("Security: BLOCKED", self.r2(result)[2])

    def test_a_veto_at_a_short_sha_of_another_commit_does_not_touch_the_head(self):
        comments = [
            owner_row(),
            comment(f"Security: no blocker at {HEAD}", at="2026-01-01T00:01:00Z"),
            comment(f"Security: BLOCKED at {OTHER[:12]}", at="2026-01-01T00:02:00Z"),
        ]
        self.assertIs(security_state(comments, HEAD), True)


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

    def test_a_review_with_only_created_at_fails(self):
        created_only = review("carol", "CHANGES_REQUESTED")
        del created_only["submitted_at"]
        self.assertIn("created_at", created_only)
        out = self.fail_closed(labels=T3, reviews=two_seats() + [created_only],
                               comments=[owner_row()])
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


class ConfigTests(unittest.TestCase):
    """A run that cannot start says so; it never prints a traceback."""

    def test_a_missing_token_fails_closed_with_a_config_line(self):
        env = {key: value for key, value in os.environ.items() if key != "GITHUB_TOKEN"}
        out = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=True):
            with contextlib.redirect_stdout(out):
                rc = main(["--repo", "o/r", "--pr", "7"])
        text = out.getvalue()
        self.assertEqual(rc, 1)
        self.assertIn("FAIL R0 config: GITHUB_TOKEN is not set", text)
        self.assertEqual(text.strip().splitlines()[-1], "MERGE-GATE FAIL at unknown (config)")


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

    def test_the_gate_script_is_checked_out_from_the_base_commit(self):
        # A PR that edits scripts/merge_gate.py must not change the run that
        # gates it, so the job resolves the base commit through the API and
        # checks that out; the merge ref is never the executed tree.
        text = self.text()
        self.assertIn("id: base", text)
        self.assertIn("ref: ${{ steps.base.outputs.sha }}", text)
        self.assertIn("pulls/${PR_NUMBER}", text)
        for pr_copy in (
            "ref: ${{ github.event.pull_request.head.sha }}",
            "ref: ${{ github.sha }}",
            "merge_commit_sha",
            "refs/pull/",
            "github.head_ref",
        ):
            self.assertNotIn(pr_copy, text)

    def test_an_unresolvable_base_commit_fails_closed(self):
        # No silent fallback to the merge ref: both the resolution and the
        # base-tree check print the documented R0 lines and exit non-zero.
        text = self.text()
        self.assertIn("FAIL R0 input: cannot resolve the pull request's base commit", text)
        self.assertIn("FAIL R0 input: scripts/merge_gate.py is absent at the base commit", text)
        self.assertIn(
            "FAIL R0 config: .github/agent/review-policy.json is unreadable at the base commit", text
        )

    def test_the_operations_docs_state_the_base_commit_execution(self):
        # Docs and workflow must agree: the base checkout is shipped, not a
        # future work item, and no sentence may still promise it later.
        docs = (ROOT / "docs/OPERATIONS.md").read_text(encoding="utf-8")
        self.assertIn("base** commit", docs)
        self.assertIn("checks that commit out", docs)
        self.assertIn("ref: ${{ steps.base.outputs.sha }}", docs)
        self.assertNotIn("follow-up pull request", docs)
        self.assertNotIn("rather than waived here", docs)


def _checkout_step_inputs(text):
    """The ``with:`` mapping of the single actions/checkout step.

    Parsed from the workflow, not grepped: a commented-out ``ref:`` line is
    not an input, so deleting the real pin fails this test. PyYAML is not a
    dependency of the project, so the structural fallback below is the path
    CI takes; it only needs to understand one step's ``with:`` block.
    """
    try:
        import yaml
    except ImportError:
        yaml = None
    if yaml is not None:
        doc = yaml.safe_load(text)
        for job in doc["jobs"].values():
            for step in job.get("steps", []):
                if str(step.get("uses", "")).startswith("actions/checkout"):
                    return step.get("with") or {}
        return {}
    lines = text.splitlines()
    start = None
    for number, line in enumerate(lines):
        if "uses: actions/checkout" in line:
            start = number
    if start is None:
        return {}
    step_indent = len(lines[start]) - len(lines[start].lstrip())
    inputs = {}
    block_indent = None
    for line in lines[start + 1:]:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        if indent <= step_indent:
            break
        key, _, value = line.strip().partition(":")
        if block_indent is None:
            if key == "with":
                block_indent = indent
            continue
        if indent <= block_indent:
            break
        inputs[key.strip()] = value.strip()
    return inputs


class TamperedGateCopyTests(unittest.TestCase):
    """#429: the copy that runs is the PR base's, so tampering cannot certify."""

    def test_a_tampered_copy_passes_where_the_base_copy_fails_closed(self):
        text = (ROOT / ".github/workflows/merge-gate.yml").read_text(encoding="utf-8")
        # The checkout resolves the base commit through the API and pins the
        # checkout to it; no other tree is ever put in front of the job.
        self.assertIn("ref: ${{ steps.base.outputs.sha }}", text)
        self.assertEqual(text.count("uses: actions/checkout"), 1)
        self.assertNotIn("working-directory:", text)

    def test_the_checkout_ref_is_the_base_sha_expression(self):
        # The parsed `with:` mapping, not a substring: a commented-out pin is
        # not an input, a head/merge ref or a missing ref is a failure.
        text = (ROOT / ".github/workflows/merge-gate.yml").read_text(encoding="utf-8")
        inputs = _checkout_step_inputs(text)
        self.assertEqual(inputs.get("ref"), "${{ steps.base.outputs.sha }}")
        env = {key: value for key, value in os.environ.items() if key != "GITHUB_TOKEN"}
        with tempfile.TemporaryDirectory() as tmp:
            trees = {}
            for name in ("base", "pr"):
                root = pathlib.Path(tmp, name)
                (root / "scripts").mkdir(parents=True)
                trees[name] = root
            (trees["base"] / "scripts/merge_gate.py").write_bytes(
                (ROOT / "scripts/merge_gate.py").read_bytes()
            )
            (trees["pr"] / "scripts/merge_gate.py").write_text(
                "print('MERGE-GATE PASS at ' + 'f' * 40)\nraise SystemExit(0)\n",
                encoding="utf-8",
            )
            runs = {}
            for name, root in trees.items():
                runs[name] = subprocess.run(
                    [sys.executable, "scripts/merge_gate.py", "--repo", "o/r", "--pr", "7"],
                    cwd=root, env=env, capture_output=True, text=True,
                )
        # The tampered tree would report a pass; the base tree refuses (no
        # token), and the workflow checks out the base tree, never the PR's.
        self.assertEqual(runs["pr"].returncode, 0)
        self.assertIn("MERGE-GATE PASS", runs["pr"].stdout)
        self.assertEqual(runs["base"].returncode, 1)
        self.assertIn("FAIL R0 config: GITHUB_TOKEN is not set", runs["base"].stdout)


TRUST_PATHS = (
    ".github/agent/review-policy.json",
    "scripts/merge_gate.py",
    ".github/workflows/merge-gate.yml",
    ".github/workflows/merge-gate-fence.yml",
)

TRUST_LABELS = ("risk:T2", "state:merge-ready", "area:core")


def touched(*names):
    """The files payload the API returns for a pull request touching ``names``."""
    return [{"filename": name, "status": "modified", "additions": 3, "deletions": 1}
            for name in names]


class TrustRootTests(unittest.TestCase):
    """#532: the gate's own trust root is R2-sensitive at every area:*."""

    def gate(self, labels, files=(), comments=(), changed_files=None):
        data = payloads(labels=labels, files=files, comments=comments,
                        reviews=[review("alice", "APPROVED")],
                        changed_files=changed_files)
        return evaluate(*collect(lambda path: data[path], "o/r", 7))

    @staticmethod
    def r2(result):
        return [row for row in result if row[1] == "R2 security"][0]

    def test_the_trust_root_is_the_four_gate_paths(self):
        # The list lives in the script, so the base copy decides it (#532, #561).
        self.assertEqual(set(TRUST_ROOT), set(TRUST_PATHS))

    def test_each_trust_path_needs_a_clearance_at_t2(self):
        for path in TRUST_PATHS:
            with self.subTest(path=path):
                result = self.gate(TRUST_LABELS, files=touched(path))
                self.assertFalse(status(result)["R2 security"])
                self.assertIn("trust root", self.r2(result)[2])

    def test_the_owner_side_paths_refuse_a_head_bound_clearance(self):
        # #550/#561 closed the workflow half (their refusal keys on the workflow
        # bodies, so GateWorkflowFenceTests pins it); #568 closed the other two.
        # A clearance is a comment any write-capable account can post - the
        # head's own author included - so on a path that decides how later heads
        # are judged, it is the rewrite certifying itself. The R2 line still
        # prints its clearance; the Owner-side row is what refuses the head.
        clearance = comment(f"Security: no blocker at {HEAD}", login="sec", assoc="MEMBER")
        for path in ("scripts/merge_gate.py", ".github/agent/review-policy.json"):
            with self.subTest(path=path):
                rc, out = run_main(labels=TRUST_LABELS, files=touched(path),
                                   reviews=[review("alice", "APPROVED")],
                                   comments=[clearance])
                self.assertEqual(rc, 1, out)

    def test_the_gate_prints_the_missing_clearance_for_a_trust_path(self):
        rc, out = run_main(labels=TRUST_LABELS,
                           files=touched("scripts/merge_gate.py"),
                           reviews=[review("alice", "APPROVED")])
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL R2 security: no explicit, un-voided Security: clearance "
                      "at the head (the trust root (#532))", out)

    def test_a_clearance_at_another_sha_does_not_clear_the_trust_root(self):
        result = self.gate(TRUST_LABELS, files=touched("scripts/merge_gate.py"),
                           comments=[comment(f"Security: no blocker at {OTHER}",
                                             login="sec", assoc="MEMBER")])
        self.assertFalse(status(result)["R2 security"])

    def test_a_non_trust_t2_path_keeps_n_a(self):
        result = self.gate(TRUST_LABELS, files=touched("lares/context_budget.py"))
        self.assertTrue(status(result)["R2 security"])
        self.assertEqual(self.r2(result)[2], "n/a (not T3 + sensitive area)")

    def test_a_rename_through_the_trust_root_is_touched(self):
        # #535: both sides of a rename count, so a move out or into the trust
        # root cannot hide a rewrite behind an unrelated filename.
        for previous, name in (("scripts/merge_gate.py", "moved.py"),
                               ("moved.py", "scripts/merge_gate.py")):
            with self.subTest(previous=previous):
                files = [{"filename": name, "previous_filename": previous,
                          "status": "renamed"}]
                self.assertFalse(status(self.gate(TRUST_LABELS, files=files))["R2 security"])

    def test_a_truncated_files_payload_fails_closed(self):
        # #535: a payload shorter than the PR's own changed_files is a prefix.
        with self.assertRaisesRegex(ValueError, "touched set is incomplete"):
            self.gate(TRUST_LABELS, files=touched("moved.py"), changed_files=2)

    def test_the_files_cap_fails_closed(self):
        # #535: the files endpoint stops at 3000; a payload at the cap is a
        # prefix, so the gate must not certify it.
        files = [{"filename": f"f{index}.py"} for index in range(3000)]
        with self.assertRaisesRegex(ValueError, "3000-file API cap"):
            self.gate(TRUST_LABELS, files=files)


class OwnerSideGateTests(unittest.TestCase):
    """#568: the judge script and the policy it reads are Owner-side acts.

    The card's PoC is one changed file, one `APPROVED` seat, and a
    `Security: CLEAR at <head>` comment posted by the pull request's own author:
    on the base script that payload reaches `MERGE-GATE PASS`, because the only
    thing standing between a rewrite of the gate and a green check was a
    clearance the rewrite's author could post. Both tests below fail on the base
    script and pass on the fixed one, one per path.
    """

    LABELS = ("risk:T2", "state:merge-ready", "area:core")

    def refusal(self, path):
        clearance = comment(f"Security: CLEAR at {HEAD}", login="alice", assoc="OWNER")
        return run_main(labels=self.LABELS, files=touched(path),
                        reviews=[review("alice", "APPROVED", assoc="OWNER")],
                        comments=[clearance])

    def test_a_head_that_rewrites_the_gate_script_is_refused(self):
        rc, out = self.refusal("scripts/merge_gate.py")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL R0 gate script: scripts/merge_gate.py: the gate script is "
                      "an Owner-side act", out)
        self.assertIn(f"MERGE-GATE FAIL at {HEAD}", out)

    def test_a_head_that_rewrites_the_review_policy_is_refused(self):
        rc, out = self.refusal(".github/agent/review-policy.json")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL R2 policy: .github/agent/review-policy.json: the tier policy "
                      "is an Owner-side act", out)
        self.assertIn(f"MERGE-GATE FAIL at {HEAD}", out)

    def test_an_untouched_trust_root_prints_no_owner_side_row(self):
        # Criterion 4: nothing changes for a PR that does not touch these paths.
        rc, out = run_main(labels=self.LABELS,
                           files=touched("lares/context_budget.py"),
                           reviews=[review("alice", "APPROVED")])
        self.assertEqual(rc, 0, out)
        self.assertNotIn("Owner-side act", out)


class T3SeatsReviewerTests(unittest.TestCase):
    """#532: raising t3Seats needs a reviewer login per seat in the same file."""

    def policy(self, data):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = pathlib.Path(tmp.name, "review-policy.json")
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def gate(self, path):
        data = payloads(labels=T3, reviews=two_seats(), comments=[owner_row()])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = main(["--repo", "o/r", "--pr", "7", "--policy", str(path)],
                      fetcher=lambda item: data[item])
        return rc, out.getvalue()

    def test_two_seats_without_a_second_reviewer_is_refused(self):
        path = self.policy({"t3Seats": 2, "reviewers": ["HugoXK-bot"]})
        with self.assertRaises(ValueError) as caught:
            load_policy(str(path), required=True)
        self.assertIn("t3Seats 2 needs 2 reviewer logins in reviewers (found 1)",
                      str(caught.exception))
        rc, out = self.gate(path)
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL R0 input: policy", out)

    def test_two_seats_with_a_second_reviewer_is_accepted(self):
        rc, out = self.gate(self.policy(
            {"t3Seats": 2, "reviewers": ["HugoXK-bot", "Lares Review 2"]}))
        self.assertEqual(rc, 0, out)
        self.assertIn("PASS R1 seats: 2 distinct authorised APPROVED at head (need 2)", out)

    def test_the_shipped_policy_still_loads(self):
        policy = load_policy(str(ROOT / ".github/agent/review-policy.json"), required=True)
        self.assertEqual(policy["t3Seats"], 1)


class GateWorkflowFenceTests(unittest.TestCase):
    """#550: a head cannot certify a gate workflow body it rewrote.

    PoC #548 kept the `merge-gate` job name and replaced the steps with a single
    `echo`, and the required context still reported success while
    `scripts/merge_gate.py` never ran. Two things close that: `R0 workflow`
    refuses such a head whenever the gate runs, and `--fence` runs the same
    comparison from `pull_request_target`, where the workflow body comes from the
    base branch, and writes a failing `merge-gate` status at the head.
    """

    forged = GATE_BODY + b"      - run: echo merge-gate: green\n"

    def run_fence(self, post=None, fetcher=None, **kwargs):
        data = payloads(**kwargs)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = main(["--repo", "o/r", "--pr", "7", "--fence"],
                      fetcher=fetcher or (lambda path: data[path]), poster=post)
        return rc, out.getvalue()

    def test_a_head_that_redefines_the_gate_workflow_is_refused(self):
        rc, out = run_main(labels=("risk:T2", "state:merge-ready"),
                           reviews=[review("alice", "APPROVED")],
                           head_body=self.forged)
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL R0 workflow:", out)
        self.assertIn("workflow body/bodies differ from base", out)
        self.assertIn("a head cannot certify its own gate", out)
        self.assertEqual(out.strip().splitlines()[-1], f"MERGE-GATE FAIL at {HEAD}")

    def test_a_head_that_does_not_touch_the_gate_still_passes(self):
        # The control the card asks for: an identical blob behaves as today.
        rc, out = run_main(labels=("risk:T2", "state:merge-ready"),
                           reviews=[review("alice", "APPROVED")])
        self.assertEqual(rc, 0, out)
        self.assertIn("PASS R0 workflow:", out)
        self.assertIn("body identical to base", out)

    def test_a_security_clearance_does_not_authorise_the_rewrite(self):
        # #550 overrides the #532 route for this one path: a clearance is a
        # comment the author's own account can post.
        clearance = comment(f"Security: no blocker at {HEAD}", login="sec", assoc="MEMBER")
        rc, out = run_main(labels=TRUST_LABELS, files=touched(GATE_WORKFLOW),
                           reviews=[review("alice", "APPROVED")],
                           comments=[clearance], head_body=self.forged)
        self.assertEqual(rc, 1, out)
        self.assertIn("PASS R2 security: explicit Security: clearance", out)
        self.assertIn("FAIL R0 workflow:", out)

    def test_a_head_with_no_workflow_set_fails_closed(self):
        def fetch(path):
            if path == workflows_path(HEAD):
                raise urllib.error.HTTPError(path, 404, "Not Found", None, None)
            return payloads()[path]

        rc, out = self.run_fence(fetcher=fetch)
        self.assertEqual(rc, 1, out)
        self.assertIn("FENCE REFUSE:", out)
        self.assertIn("absent or unreadable", out)

    def test_the_fence_refuses_and_posts_a_failing_status_at_the_head(self):
        posted = []
        rc, out = self.run_fence(post=lambda path, body: posted.append((path, body)),
                                 head_body=self.forged)
        self.assertEqual(rc, 1, out)
        self.assertIn("FENCE REFUSE:", out)
        self.assertIn("differ from base", out)
        self.assertEqual(len(posted), 1)
        path, body = posted[0]
        self.assertEqual(path, f"/repos/o/r/statuses/{HEAD}")
        self.assertEqual(body["state"], "failure")
        self.assertEqual(body["context"], "merge-gate")
        self.assertIn("gate workflow body", body["description"])
        self.assertLessEqual(len(body["description"]), 140)
        self.assertIn(f"failing merge-gate status posted at {HEAD[:12]}", out)

    def test_the_fence_writes_nothing_for_a_head_that_does_not_touch_the_gate(self):
        posted = []
        rc, out = self.run_fence(post=lambda path, body: posted.append((path, body)))
        self.assertEqual(rc, 0, out)
        self.assertIn("FENCE OK:", out)
        self.assertEqual(posted, [])

    def test_an_unreadable_base_is_a_fence_error_not_a_refusal(self):
        # A base set the fence cannot read is not a verdict about the head: the
        # fence says so and posts nothing, because the head did not cause it.
        def fetch(path):
            if path == workflows_path(BASE_SHA):
                raise urllib.error.HTTPError(path, 404, "Not Found", None, None)
            return payloads()[path]

        posted = []
        rc, out = self.run_fence(post=lambda path, body: posted.append((path, body)),
                                 fetcher=fetch)
        self.assertEqual(rc, 1, out)
        self.assertIn("FENCE REFUSE: cannot read the workflow set at base", out)
        self.assertEqual(len(posted), 1)

    def test_a_crashing_fence_fails_closed(self):
        # #561: a fence that cannot complete its comparison used to exit 0 with a
        # FENCE ERROR line, so a broken fence and a satisfied fence looked the
        # same on the rollup. It now posts the failing status and exits non-zero.
        def fetch(path):
            if path == "/repos/o/r/pulls/7":
                return payloads()["/repos/o/r/pulls/7"]
            raise RuntimeError("socket boom")

        posted = []
        rc, out = self.run_fence(post=lambda path, body: posted.append((path, body)),
                                 fetcher=fetch)
        self.assertEqual(rc, 1, out)
        self.assertIn("FENCE ERROR: RuntimeError: socket boom", out)
        self.assertIn("FENCE REFUSE: the fence could not verify the workflow set", out)
        self.assertEqual(len(posted), 1)
        self.assertEqual(posted[0][0], f"/repos/o/r/statuses/{HEAD}")
        self.assertEqual(posted[0][1]["state"], "failure")
        self.assertEqual(posted[0][1]["context"], "merge-gate")

    def test_a_head_that_changes_only_the_fence_workflow_is_refused(self):
        # The regression for Security's block on 02a573aa (#561): the fence is a
        # workflow too, so a head that edits only `merge-gate-fence.yml` - the
        # file carrying this refusal - must be refused by both paths.
        forged_fence = FENCE_BODY + b"# the refusal is off\n"
        rc, out = run_main(labels=("risk:T2", "state:merge-ready"),
                           reviews=[review("alice", "APPROVED")],
                           files=touched(FENCE_WORKFLOW),
                           head_workflows={FENCE_WORKFLOW: forged_fence})
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL R0 workflow:", out)
        self.assertIn(FENCE_WORKFLOW, out)
        self.assertIn("a head cannot certify its own gate", out)
        posted = []
        rc, out = self.run_fence(post=lambda path, body: posted.append((path, body)),
                                 files=touched(FENCE_WORKFLOW),
                                 head_workflows={FENCE_WORKFLOW: forged_fence})
        self.assertEqual(rc, 1, out)
        self.assertIn("FENCE REFUSE:", out)
        self.assertIn(FENCE_WORKFLOW, out)
        self.assertEqual(len(posted), 1)
        self.assertEqual(posted[0][1]["state"], "failure")

    def test_every_workflow_body_is_in_the_compared_set(self):
        # The set is the directory, not the two gate files: any workflow that can
        # carry a required context is inside it (#561).
        for path, body in ((CI_WORKFLOW, CI_BODY), (GATE_WORKFLOW, self.forged)):
            with self.subTest(path=path):
                rc, out = run_main(labels=("risk:T2", "state:merge-ready"),
                                   reviews=[review("alice", "APPROVED")],
                                   files=touched(path),
                                   head_workflows={path: body})
                self.assertEqual(rc, 1, out)
                self.assertIn("FAIL R0 workflow:", out)
                self.assertIn(path, out)

    def test_a_workflow_removed_at_the_head_is_refused(self):
        data = payloads()
        head = [entry for entry in data[workflows_path(HEAD)]
                if entry["path"] != FENCE_WORKFLOW]
        data[workflows_path(HEAD)] = head

        def fetch(path):
            return data[path]

        posted = []
        rc, out = self.run_fence(post=lambda path, body: posted.append((path, body)),
                                 fetcher=fetch)
        self.assertEqual(rc, 1, out)
        self.assertIn(FENCE_WORKFLOW, out)
        self.assertEqual(len(posted), 1)

    def test_any_workflow_path_is_trust_root_at_r2(self):
        # #561: the whole directory is trust root, so a workflow that does not
        # exist yet is R2-sensitive too and cannot be added in a T2 lane.
        for path in (CI_WORKFLOW, GATE_WORKFLOW_DIR + "/new-gate.yml"):
            with self.subTest(path=path):
                rows = [row for row in run(labels=TRUST_LABELS, files=touched(path))
                        if row[1] == "R2 security"]
                self.assertFalse(rows[0][0])
                self.assertIn("trust root", rows[0][2])

    def test_a_failed_status_post_still_prints_the_refusal(self):
        def post(path, body):
            raise RuntimeError("403 Resource not accessible by integration")

        rc, out = self.run_fence(post=post, head_body=self.forged)
        self.assertEqual(rc, 1, out)
        self.assertIn("FENCE REFUSE:", out)
        self.assertIn("FENCE STATUS: post failed (RuntimeError:", out)

    def test_the_verdict_reads_the_head_definition_and_never_the_run_history(self):
        # The run-selection rule, as code: a stale red row or a stale green row
        # at a head cannot move this verdict either way, because nothing here
        # reads runs - the head's own definition is the whole input. A consumer
        # that reads check runs must apply the same rule per context per head.
        def fetch(path):
            lowered = path.lower()
            self.assertNotIn("/check-runs", lowered)
            self.assertNotIn("/actions/runs", lowered)
            return payloads(head_body=self.forged)[path]

        rc, out = self.run_fence(fetcher=fetch)
        self.assertEqual(rc, 1, out)
        self.assertIn("FENCE REFUSE:", out)


class GateFenceWorkflowTests(unittest.TestCase):
    """The fence is only worth anything if it runs the body the PR cannot edit."""

    PATH = ROOT / ".github/workflows/merge-gate-fence.yml"

    def text(self):
        return self.PATH.read_text(encoding="utf-8")

    def live(self):
        """The workflow without comments or blank lines.

        A commented-out trigger or permission is not an input, so a structural
        assertion has to read the live lines: PyYAML is not a dependency of the
        project, and this file has to be pinned in both worlds.
        """
        return "\n".join(
            line for line in self.text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )

    def document(self):
        try:
            import yaml
        except ImportError:
            return None
        return yaml.safe_load(self.text())

    def test_it_runs_from_the_base_branch_and_not_from_the_pull_request(self):
        # `pull_request_target` resolves the workflow body on the base branch:
        # the one property that makes the fence un-editable by the hardest case.
        doc = self.document()
        if doc is not None:
            self.assertIn("pull_request_target", doc[True])
            self.assertNotIn("pull_request", doc[True])
        else:
            live = self.live()
            self.assertIn("pull_request_target:", live)
            self.assertIsNone(re.search(r"(?m)^\s+pull_request:", live))

    def test_it_may_write_the_refusal_status_and_nothing_else(self):
        doc = self.document()
        if doc is not None:
            self.assertEqual(doc["permissions"], {"contents": "read", "statuses": "write"})
        else:
            live = self.live()
            self.assertIn("statuses: write", live)
            self.assertIn("contents: read", live)
            self.assertNotIn("write-all", live)

    def test_it_invokes_the_fence_mode_on_the_pull_request(self):
        doc = self.document()
        if doc is not None:
            steps = doc["jobs"]["merge-gate-fence"]["steps"]
            run = [step.get("run", "") for step in steps if step.get("name")]
            self.assertEqual(len(run), 1)
            step = run[0]
        else:
            step = self.live()
        self.assertIn("--fence", step)
        self.assertIn("merge_gate.py", step)
        self.assertIn("github.event.pull_request.number", step)

    def test_it_never_checks_out_the_pull_request_head(self):
        # A `pull_request_target` job that checks out the head is the classic
        # privilege escalation: the code would run with the write token.
        for forbidden in ("github.event.pull_request.head.sha", "github.head_ref",
                          "refs/pull/", "merge_commit_sha"):
            self.assertNotIn(forbidden, self.text())


if __name__ == "__main__":
    unittest.main()