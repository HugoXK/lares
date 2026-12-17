"""The admin console's JSON routes (#67), one slice, one audited action.

Five read routes plus one replay, all admin-gated, every list tenant-scoped and
cursor-paginated, and the replay's three branches (dry run, missing reason,
confirmed) each asserted. The case names are the card's executable acceptance:
they must not be renamed.

The card is explicit that a 403-only test does not count for isolation, so
``test_tenant_isolation_by_omission_guess_and_forgery`` drives all three
vectors — omitting ``tenant=``, guessing another tenant's id in the path, and
forging a tenant header or body field — inside one case.
"""

from __future__ import annotations

import json
import threading
import unittest
from importlib.resources import files

from lares.app import App

TENANT_A = "tenant-a"
TENANT_B = "tenant-b"
T0 = 1_700_000_000.0
DAY = 86400.0


class AdminRoutesTest(unittest.TestCase):
    def setUp(self):
        self.app = App(token="dev", auth_secret="secret")
        self.repo = self.app.repo
        self.admin_a = self._session("admin-a", TENANT_A, ("admin",))
        self.admin_b = self._session("admin-b", TENANT_B, ("admin",))
        self.member_a = self._session("member-a", TENANT_A, ("member",))
        self._seed()

    def _session(self, user_id, tenant_id, roles):
        status, payload = self.app.dispatch(
            "POST",
            "/v1/auth/session",
            {"user_id": user_id, "tenant_id": tenant_id, "roles": list(roles)},
            {"Authorization": "Bearer dev"},
        )
        self.assertEqual(status, 201, payload)
        return {"Authorization": "Bearer %s" % payload["token"]}

    def _seed(self):
        for tenant, job_id, created in (
            (TENANT_A, "job_a", T0 - 30),
            (TENANT_B, "job_b", T0 - 20),
        ):
            self.repo.enqueue_job(
                {
                    "id": job_id,
                    "tenant_id": tenant,
                    "type": "extract",
                    "payload": {"conversation_id": "conv-" + job_id},
                    "status": "dead",
                    "attempts": 3,
                    "max_attempts": 3,
                    "dead_at": created + 1.0,
                    "created_at": created,
                    "last_error": "provider timeout",
                }
            )
        for tenant, moderation_id in (
            (TENANT_A, "mod_a"),
            (TENANT_B, "mod_b"),
        ):
            self.repo.append_moderation(
                {
                    "id": moderation_id,
                    "tenant_id": tenant,
                    "content_type": "message",
                    "content_id": "msg-" + moderation_id,
                    "action": "queued",
                    "labels": "[]",
                    "reporter_id": "reporter-" + tenant,
                    "reason": "needs review",
                    "created_at": T0 - 40,
                }
            )
        for tenant, event_id, created in (
            (TENANT_A, "evt_a1", T0 - 30),
            (TENANT_A, "evt_a2", T0 - 20),
            (TENANT_A, "evt_a3", T0 - 10),
            (TENANT_B, "evt_b1", T0 - 5),
        ):
            self.repo.append_event(
                {
                    "id": event_id,
                    "type": "moderation.decided",
                    "session_id": None,
                    "payload": {
                        "actor": "admin-" + str(tenant)[-1],
                        "tenant_id": tenant,
                        "decision_id": "dec-" + event_id,
                        "reason": "looked at it",
                        "text": "private text must not be returned",
                    },
                    "created_at": created,
                }
            )

    # ---------------------------------------------------------------- gating
    # One test per route rather than one loop over five: the card's acceptance
    # names them one by one, and a loop reports a single failure for five
    # different authorisation surfaces.
    def _assert_member_forbidden(self, path):
        status, payload = self.app.dispatch("GET", path, headers=self.member_a)
        self.assertEqual(status, 403, payload)

    def test_tenants_index_is_admin_gated(self):
        self._assert_member_forbidden("/v1/admin/tenants")

    def test_tenant_detail_is_admin_gated(self):
        self._assert_member_forbidden("/v1/admin/tenants/%s" % TENANT_A)

    def test_jobs_index_is_admin_gated(self):
        self._assert_member_forbidden("/v1/admin/jobs")

    def test_moderation_index_is_admin_gated(self):
        self._assert_member_forbidden("/v1/admin/moderation")

    def test_audit_is_admin_gated(self):
        self._assert_member_forbidden(
            "/v1/admin/audit?since=%s&until=%s" % (T0 - 7 * DAY, T0)
        )

    def test_replay_is_admin_gated(self):
        status, payload = self.app.dispatch(
            "POST",
            "/v1/admin/jobs/job_a/replay",
            {"confirm": True, "reason": "member may not replay"},
            self.member_a,
        )
        self.assertEqual(status, 403, payload)

    # ------------------------------------------------------------- resolve
    def test_resolve_closes_an_item_once_and_audits_it(self):
        status, payload = self.app.dispatch(
            "POST",
            "/v1/admin/moderation/msg-mod_a/resolve",
            {"action": "block"},
            self.admin_a,
        )
        self.assertEqual(status, 200, payload)
        self.assertTrue(payload["resolved"])
        self.assertEqual(payload["action"], "block")
        self.assertTrue(payload["decision_id"].startswith("dec_"))

        # The decision is a new terminal row in the append-only log.
        rows = self.repo.list_moderation(limit=10, tenant_id=TENANT_A)
        self.assertEqual(rows[0]["action"], "block")
        self.assertEqual(rows[0]["content_id"], "msg-mod_a")

        # A second resolve is a conflict, not a silent overwrite.
        status, payload = self.app.dispatch(
            "POST",
            "/v1/admin/moderation/msg-mod_a/resolve",
            {"action": "allow"},
            self.admin_a,
        )
        self.assertEqual(status, 409, payload)
        self.assertEqual(payload["error"]["code"], "conflict")

        # One audit row, and it names the actor and the decision.
        events = self.repo.list_events(limit=20, event_type="admin.moderation.resolved")
        self.assertEqual(len(events), 1)
        audit = events[0]["payload"]
        self.assertEqual(audit["target"], "msg-mod_a")
        self.assertEqual(audit["action"], "block")
        self.assertEqual(audit["actor"], "admin-a")

    def test_resolve_rejects_an_unknown_decision_and_an_unknown_item(self):
        status, payload = self.app.dispatch(
            "POST",
            "/v1/admin/moderation/msg-mod_a/resolve",
            {"action": "maybe"},
            self.admin_a,
        )
        self.assertEqual(status, 400, payload)
        status, payload = self.app.dispatch(
            "POST",
            "/v1/admin/moderation/msg-nope/resolve",
            {"action": "allow"},
            self.admin_a,
        )
        self.assertEqual(status, 404, payload)
        # Nothing was written by either refusal.
        self.assertEqual(
            len(self.repo.list_events(limit=20, event_type="admin.moderation.resolved")), 0
        )

    def test_resolve_cannot_cross_a_tenant_boundary(self):
        status, payload = self.app.dispatch(
            "POST",
            "/v1/admin/moderation/msg-mod_b/resolve",
            {"action": "block"},
            self.admin_a,
        )
        self.assertEqual(status, 404, payload)
        status, payload = self.app.dispatch(
            "POST",
            "/v1/admin/moderation/msg-mod_b/resolve?tenant=%s" % TENANT_B,
            {"action": "block"},
            self.admin_a,
        )
        self.assertEqual(status, 200, payload)

    def test_resolve_is_admin_gated(self):
        status, payload = self.app.dispatch(
            "POST",
            "/v1/admin/moderation/msg-mod_a/resolve",
            {"action": "block"},
            self.member_a,
        )
        self.assertEqual(status, 403, payload)

    # ------------------------------------------------------------- isolation
    def test_tenant_isolation_by_omission_guess_and_forgery(self):
        # Omitted tenant=: the caller's own tenant only.
        status, listing = self.app.dispatch(
            "GET", "/v1/admin/jobs", headers=self.admin_a
        )
        self.assertEqual(status, 200, listing)
        self.assertEqual(
            {item["tenant_id"] for item in listing["items"]}, {TENANT_A}
        )

        # Guessed id in the path is not an authorisation.
        status, payload = self.app.dispatch(
            "GET", "/v1/admin/tenants/%s" % TENANT_B, headers=self.admin_a
        )
        self.assertEqual(status, 404, payload)
        status, payload = self.app.dispatch(
            "GET",
            "/v1/admin/tenants/%s?tenant=%s" % (TENANT_B, TENANT_B),
            headers=self.admin_a,
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["id"], TENANT_B)

        # A forged header and a forged body field cannot widen the scope.
        forged = dict(self.admin_a)
        forged["X-Tenant-Id"] = TENANT_B
        forged["X-Lares-Tenant"] = TENANT_B
        status, listing = self.app.dispatch(
            "GET", "/v1/admin/jobs", headers=forged
        )
        self.assertEqual(status, 200, listing)
        self.assertEqual(
            {item["tenant_id"] for item in listing["items"]}, {TENANT_A}
        )

        status, payload = self.app.dispatch(
            "POST",
            "/v1/admin/jobs/job_a/replay",
            {"confirm": False, "tenant": TENANT_B, "tenant_id": TENANT_B},
            forged,
        )
        self.assertEqual(status, 200, payload)
        self.assertTrue(payload["dry_run"])
        self.assertEqual(payload["target"]["tenant_id"], TENANT_A)

        # The one widening is an explicit query parameter on a read; it is not
        # audited, because no admin read writes an event.
        status, listing = self.app.dispatch(
            "GET",
            "/v1/admin/jobs?tenant=%s" % TENANT_B,
            headers=self.admin_a,
        )
        self.assertEqual(status, 200, listing)
        self.assertEqual(
            {item["tenant_id"] for item in listing["items"]}, {TENANT_B}
        )

    def test_job_detail_returns_the_list_summary_for_one_job(self):
        status, payload = self.app.dispatch(
            "GET", "/v1/admin/jobs/job_a", headers=self.admin_a
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["id"], "job_a")
        self.assertEqual(payload["tenant_id"], TENANT_A)
        self.assertEqual(payload["status"], "dead")
        self.assertEqual(payload["error"], "provider timeout")
        # No widening: the detail is the same summary the list returns.
        status, listing = self.app.dispatch(
            "GET", "/v1/admin/jobs", headers=self.admin_a
        )
        self.assertEqual(status, 200, listing)
        listed = next(item for item in listing["items"] if item["id"] == "job_a")
        self.assertEqual(payload, listed)

    def test_job_detail_is_not_a_guess(self):
        """An id in another tenant is 404, not 403 and not a redacted row."""

        status, payload = self.app.dispatch(
            "GET", "/v1/admin/jobs/job_b", headers=self.admin_a
        )
        self.assertEqual(status, 404, payload)
        self.assertEqual(payload["error"]["code"], "not_found")
        status, payload = self.app.dispatch(
            "GET", "/v1/admin/jobs/job_b?tenant=%s" % TENANT_B,
            headers=self.admin_a,
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["id"], "job_b")

    def test_job_detail_is_admin_gated(self):
        status, payload = self.app.dispatch(
            "GET", "/v1/admin/jobs/job_a", headers=self.member_a
        )
        self.assertEqual(status, 403, payload)

    # ---------------------------------------------------------------- replay
    def test_replay_needs_confirm_and_reason(self):
        before_jobs = len(self.repo.list_jobs(limit=1000))
        before_events = len(self.repo.list_events(limit=1000))

        # Branch one: no confirm= means a dry run, and a dry run writes nothing.
        status, preview = self.app.dispatch(
            "POST",
            "/v1/admin/jobs/job_a/replay",
            {"reason": "retry after the provider recovered"},
            self.admin_a,
        )
        self.assertEqual(status, 200, preview)
        self.assertTrue(preview["dry_run"])
        self.assertEqual(preview["target"]["id"], "job_a")
        self.assertEqual(preview["target"]["status"], "dead")
        self.assertIn("effect", preview)
        self.assertEqual(len(self.repo.list_jobs(limit=1000)), before_jobs)
        self.assertEqual(len(self.repo.list_events(limit=1000)), before_events)

        # Branch two: a confirmed replay without a reason is a 400 and writes nothing.
        status, payload = self.app.dispatch(
            "POST",
            "/v1/admin/jobs/job_a/replay",
            {"confirm": True},
            self.admin_a,
        )
        self.assertEqual(status, 400, payload)
        self.assertEqual(len(self.repo.list_jobs(limit=1000)), before_jobs)
        self.assertEqual(len(self.repo.list_events(limit=1000)), before_events)

        # Branch three: confirmed with a reason replays exactly once and writes
        # one audit event carrying actor, before/after, reason and decision id.
        status, result = self.app.dispatch(
            "POST",
            "/v1/admin/jobs/job_a/replay",
            {"confirm": True, "reason": "provider recovered"},
            self.admin_a,
        )
        self.assertEqual(status, 200, result)
        self.assertFalse(result["dry_run"])

        jobs = self.repo.list_jobs(limit=1000, tenant_id=TENANT_A)
        self.assertEqual(len(jobs), 2)
        old = next(job for job in jobs if job["id"] == "job_a")
        self.assertEqual(old["status"], "done")
        replacement = next(job for job in jobs if job["id"] != "job_a")
        self.assertEqual(replacement["status"], "pending")
        self.assertEqual(replacement["type"], "extract")
        self.assertEqual(replacement["payload"], {"conversation_id": "conv-job_a"})

        events = [
            event
            for event in self.repo.list_events(limit=1000)
            if event["type"] == "admin.job.replayed"
        ]
        self.assertEqual(len(events), 1)
        payload = events[0]["payload"]
        self.assertEqual(payload["actor"], "admin-a")
        self.assertEqual(payload["tenant_id"], TENANT_A)
        self.assertEqual(payload["target"], "job_a")
        self.assertEqual(payload["reason"], "provider recovered")
        self.assertTrue(payload["decision_id"])
        self.assertEqual(payload["before"]["status"], "dead")
        self.assertEqual(payload["after"]["status"], "pending")

    def test_a_replayed_job_is_an_audit_row_and_never_a_webhook(self):
        """The replay event carries the job's error text, so it must not fan out.

        `admin.job.replayed` is in `EVENT_CATALOG` because every emitted type has
        to be catalogued, but the catalog only gates delivery: nothing is sent
        unless the emitter calls `enqueue_event_deliveries`. Pinned here because
        adding that call later would ship a job's error text to a tenant's own
        third-party URL with every existing test still green.
        """

        self.repo.save_webhook_endpoint(
            {
                "id": "whe_all",
                "tenant_id": TENANT_A,
                "url": "https://hooks.example.com/all",
                "secret": "whsec_all",
                "events": ["*"],
                "active": True,
            }
        )
        status, result = self.app.dispatch(
            "POST",
            "/v1/admin/jobs/job_a/replay",
            {"confirm": True, "reason": "provider recovered"},
            self.admin_a,
        )
        self.assertEqual(status, 200, result)
        self.assertEqual(self.repo.list_webhook_deliveries(tenant_id=TENANT_A), [])
        self.assertEqual(self.repo.list_webhook_deliveries(), [])

    def test_two_concurrent_replays_produce_one_successor(self):
        """The transition is atomic, not a read followed by two writes.

        Two threads dispatch the same confirmed replay through a barrier, so both
        reach the repository with ``job_a`` still dead. Exactly one may win; the
        loser must not enqueue a successor of its own, and the audit row must stay
        a single row.
        """

        barrier = threading.Barrier(2)
        real_retire = self.repo.retire_dead_job
        results = []

        def racing_retire(job_id, replacement, tenant_id=None):
            barrier.wait(timeout=10)
            outcome = real_retire(job_id, replacement, tenant_id=tenant_id)
            results.append(outcome)
            return outcome

        self.repo.retire_dead_job = racing_retire
        responses = []

        def replay():
            responses.append(
                self.app.dispatch(
                    "POST",
                    "/v1/admin/jobs/job_a/replay",
                    {"confirm": True, "reason": "provider recovered"},
                    self.admin_a,
                )
            )

        threads = [threading.Thread(target=replay) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15)

        statuses = sorted(status for status, _ in responses)
        self.assertEqual(statuses, [200, 409], responses)
        self.assertEqual(len([job for job in results if job is not None]), 1)
        successors = [
            job
            for job in self.repo.list_jobs(limit=1000, tenant_id=TENANT_A)
            if job["id"] != "job_a"
        ]
        self.assertEqual(len(successors), 1)
        events = [
            event
            for event in self.repo.list_events(limit=1000)
            if event["type"] == "admin.job.replayed"
        ]
        self.assertEqual(len(events), 1)
        # Ruling on F6: the audit row keeps the job's own terminal status.
        self.assertEqual(events[0]["payload"]["before"]["status"], "dead")

    def test_a_dead_job_older_than_one_scan_page_can_be_replayed(self):
        """The lookup is by id, not by "is it in the newest 1000 rows"."""

        base = T0 - 5000
        self.repo.enqueue_job(
            {
                "id": "job_old",
                "tenant_id": TENANT_A,
                "type": "extract",
                "payload": {"conversation_id": "conv-old"},
                "status": "dead",
                "attempts": 3,
                "max_attempts": 3,
                "dead_at": base + 1.0,
                "created_at": base,
                "last_error": "provider timeout",
            }
        )
        for index in range(1000):
            self.repo.enqueue_job(
                {
                    "id": "job_filler_%04d" % index,
                    "tenant_id": TENANT_A,
                    "type": "extract",
                    "payload": {},
                    "status": "dead",
                    "attempts": 3,
                    "max_attempts": 3,
                    "created_at": T0 + index,
                }
            )
        status, payload = self.app.dispatch(
            "POST",
            "/v1/admin/jobs/job_old/replay",
            {"confirm": True, "reason": "old DLQ entry"},
            self.admin_a,
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["target"]["status"], "dead")
        self.assertEqual(
            self.repo.get_job("job_old", tenant_id=TENANT_A)["status"], "done"
        )

    def test_audit_window_is_queried_not_filtered_after_the_page(self):
        """1005 rows inside one window: the window is a predicate, and a full
        scan is reported instead of hidden.

        Filtering after a 1000-row page would return a clean page with
        ``next_cursor: None`` and five rows missing while claiming completeness.
        The cap still applies to the page, so the response says
        ``scan_exhausted``; narrowing the window reaches the rows it dropped.
        """

        since = T0
        until = T0 + 5000.0
        for index in range(1005):
            self.repo.append_event(
                {
                    "id": "evt_%04d" % index,
                    "type": "admin.probe",
                    "session_id": None,
                    "payload": {"tenant_id": TENANT_A},
                    "created_at": since + index,
                }
            )
        status, page = self.app.dispatch(
            "GET",
            "/v1/admin/audit?since=%s&until=%s&limit=1000&type=admin.probe"
            % (since, until),
            headers=self.admin_a,
        )
        self.assertEqual(status, 200, page)
        self.assertTrue(page["scan_exhausted"], page)
        self.assertIn("evt_1004", [item["id"] for item in page["items"]])

        # The five the capped page dropped are reachable, because the window is
        # the query domain: ask for just their seconds and they are the page.
        status, page = self.app.dispatch(
            "GET",
            "/v1/admin/audit?since=%s&until=%s&type=admin.probe"
            % (since, since + 4.0),
            headers=self.admin_a,
        )
        self.assertEqual(status, 200, page)
        self.assertFalse(page["scan_exhausted"], page)
        self.assertEqual(
            sorted(item["id"] for item in page["items"]),
            ["evt_0000", "evt_0001", "evt_0002", "evt_0003", "evt_0004"],
        )

    # ----------------------------------------------------------------- audit
    def test_audit_range_capped_and_flagged(self):
        status, payload = self.app.dispatch(
            "GET", "/v1/admin/audit", headers=self.admin_a
        )
        self.assertEqual(status, 400, payload)
        status, payload = self.app.dispatch(
            "GET", "/v1/admin/audit?since=%s" % (T0 - DAY), headers=self.admin_a
        )
        self.assertEqual(status, 400, payload)

        # A 90-day request is clamped to 30 days and says so.
        status, payload = self.app.dispatch(
            "GET",
            "/v1/admin/audit?since=%s&until=%s" % (T0 - 90 * DAY, T0),
            headers=self.admin_a,
        )
        self.assertEqual(status, 200, payload)
        self.assertTrue(payload["truncated"])
        self.assertAlmostEqual(payload["until"] - payload["since"], 30 * DAY)
        self.assertEqual(
            [item["id"] for item in payload["items"]], ["evt_a3", "evt_a2", "evt_a1"]
        )

        # Inside the window the flag is false; tenant B's event stays invisible.
        status, payload = self.app.dispatch(
            "GET",
            "/v1/admin/audit?since=%s&until=%s" % (T0 - 7 * DAY, T0),
            headers=self.admin_a,
        )
        self.assertEqual(status, 200, payload)
        self.assertFalse(payload["truncated"])
        self.assertEqual(
            [item["id"] for item in payload["items"]], ["evt_a3", "evt_a2", "evt_a1"]
        )
        self.assertNotIn("private text must not be returned", json.dumps(payload))

        # Newest first, two per page, and the cursor walks to the rest.
        status, first = self.app.dispatch(
            "GET",
            "/v1/admin/audit?since=%s&until=%s&limit=2" % (T0 - 7 * DAY, T0),
            headers=self.admin_a,
        )
        self.assertEqual(status, 200, first)
        self.assertEqual([item["id"] for item in first["items"]], ["evt_a3", "evt_a2"])
        self.assertTrue(first["next_cursor"])
        status, second = self.app.dispatch(
            "GET",
            "/v1/admin/audit?since=%s&until=%s&limit=2&cursor=%s"
            % (T0 - 7 * DAY, T0, first["next_cursor"]),
            headers=self.admin_a,
        )
        self.assertEqual(status, 200, second)
        self.assertEqual([item["id"] for item in second["items"]], ["evt_a1"])
        self.assertIsNone(second["next_cursor"])

        # The actor filter is applied after the tenant scope, not instead of it.
        status, payload = self.app.dispatch(
            "GET",
            "/v1/admin/audit?since=%s&until=%s&actor=admin-b"
            % (T0 - 7 * DAY, T0),
            headers=self.admin_a,
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["items"], [])

    # --------------------------------------------------------------- openapi
    def test_openapi_lists_admin_routes(self):
        status, document = self.app.dispatch("GET", "/openapi.json")
        self.assertEqual(status, 200)
        on_disk = json.loads(
            files("lares").joinpath("openapi.json").read_text(encoding="utf-8")
        )
        self.assertEqual(on_disk, document)

        paths = document["paths"]
        for path in (
            "/v1/admin/tenants",
            "/v1/admin/tenants/{tenantId}",
            "/v1/admin/jobs",
            "/v1/admin/moderation",
            "/v1/admin/audit",
        ):
            with self.subTest(path=path):
                self.assertIn(path, paths)
                self.assertIn("get", paths[path])
                self.assertIn("403", paths[path]["get"]["responses"])
        self.assertIn("/v1/admin/jobs/{jobId}/replay", paths)
        replay = paths["/v1/admin/jobs/{jobId}/replay"]["post"]
        self.assertIn("400", replay["responses"])
        self.assertIn("403", replay["responses"])
        self.assertIn("404", replay["responses"])


if __name__ == "__main__":
    unittest.main()
