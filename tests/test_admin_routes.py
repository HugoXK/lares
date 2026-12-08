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
    def test_all_reads_are_admin_gated(self):
        since = T0 - 7 * DAY
        until = T0
        for path in (
            "/v1/admin/tenants",
            "/v1/admin/tenants/%s" % TENANT_A,
            "/v1/admin/jobs",
            "/v1/admin/moderation",
            "/v1/admin/audit?since=%s&until=%s" % (since, until),
        ):
            with self.subTest(path=path):
                status, payload = self.app.dispatch(
                    "GET", path, headers=self.member_a
                )
                self.assertEqual(status, 403, payload)
        status, payload = self.app.dispatch(
            "POST",
            "/v1/admin/jobs/job_a/replay",
            {"confirm": True, "reason": "member may not replay"},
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

        # The one widening is an explicit query parameter, and it is audited.
        status, listing = self.app.dispatch(
            "GET",
            "/v1/admin/jobs?tenant=%s" % TENANT_B,
            headers=self.admin_a,
        )
        self.assertEqual(status, 200, listing)
        self.assertEqual(
            {item["tenant_id"] for item in listing["items"]}, {TENANT_B}
        )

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
