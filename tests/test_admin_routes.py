"""#67 (P63): admin JSON views, bounded audit search, and one audited replay."""

from __future__ import annotations

import json
import time
import unittest
from pathlib import Path

from lares.app import App
from lares.auth import sign_session
from lares.decision import DECISION_EVENT_TYPE

ROOT = Path(__file__).resolve().parents[1]
DAY = 86400.0


class AdminRouteTests(unittest.TestCase):
    def setUp(self):
        self.app = App(token="dev", auth_secret="secret")
        self.now = time.time()
        self.a = self.headers("a", "A")
        self.member = self.headers("m", "A", ("member",))
        for tenant in ("A", "B"):
            self.app.repo.enqueue_job({
                "id": "job-" + tenant, "tenant_id": tenant, "type": "webhook_delivery",
                "payload": {"secret": "never-audit-this"}, "status": "dead",
                "attempts": 3, "max_attempts": 3, "created_at": self.now - 5})
            self.app.repo.append_moderation({
                "tenant_id": tenant, "content_type": "message", "content_id": tenant,
                "action": "queued", "created_at": self.now})
        for tenant, actor, offset in (("A", "alice", 1), ("A", "alice", 2),
                                      ("B", "bob", 1)):
            self.app.repo.append_event({
                "type": "message.user",
                "payload": {"tenant_id": tenant, "actor": actor},
                "created_at": self.now - offset})

    def headers(self, subject, tenant, roles=("admin",)):
        token, _ = sign_session(subject, "secret", tenant_id=tenant, roles=roles)
        return {"Authorization": "Bearer " + token}

    def call(self, method, path, headers, body=None):
        return self.app.dispatch(method, path, body or {}, headers)

    @staticmethod
    def query(path, **params):
        values = {"since": 0, "until": 2**31, **params}
        return path + "?" + "&".join(f"{key}={value}" for key, value in values.items())

    def test_all_reads_are_admin_gated(self):
        paths = [
            "/v1/admin/tenants", "/v1/admin/tenants/A", "/v1/admin/jobs",
            "/v1/admin/jobs/job-A", "/v1/admin/moderation",
            self.query("/v1/admin/audit", since=self.now - 60, until=self.now + 1),
        ]
        for path in paths:
            self.assertEqual(self.call("GET", path, self.member)[0], 403, path)
            self.assertEqual(self.call("GET", path, self.a)[0], 200, path)
        replay = "/v1/admin/jobs/job-A/replay"
        self.assertEqual(self.call("POST", replay, self.member)[0], 403)
        self.assertEqual(self.call("POST", replay, self.a)[0], 200)

    def test_tenant_isolation_by_omission_guess_and_forgery(self):
        forged = dict(self.a, **{"X-Tenant-Id": "B"})
        for path in ("/v1/admin/jobs", "/v1/admin/moderation"):
            for headers, target, body, expected in (
                (self.a, path, None, "A"),
                (self.a, self.query(path, tenant="B"), None, "B"),
                (forged, path, {"tenant_id": "B"}, "A"),
            ):
                status, page = self.call("GET", target, headers, body)
                self.assertEqual(status, 200)
                self.assertEqual({row["tenant_id"] for row in page["items"]}, {expected})
        _, page = self.call("GET", "/v1/admin/tenants", forged)
        self.assertEqual([row["id"] for row in page["items"]], ["A"])
        _, page = self.call("GET", self.query("/v1/admin/tenants", tenant="B"), self.a)
        self.assertEqual([row["id"] for row in page["items"]], ["B"])
        self.assertEqual(self.call("GET", "/v1/admin/tenants/B", self.a)[0], 404)
        self.assertEqual(self.call("GET", "/v1/admin/jobs/job-B", self.a)[0], 404)
        self.assertEqual(
            self.call("GET", self.query("/v1/admin/jobs/job-B", tenant="B"), self.a)[0],
            200)
        audit = self.query("/v1/admin/audit", since=self.now - 60, until=self.now + 1)
        _, page = self.call("GET", audit, self.a, {"tenant_id": "B"})
        self.assertEqual({row["payload"]["tenant_id"] for row in page["items"]}, {"A"})
        _, page = self.call(
            "GET", self.query("/v1/admin/audit", tenant="B", since=self.now - 60,
                              until=self.now + 1), self.a)
        self.assertEqual({row["payload"]["tenant_id"] for row in page["items"]}, {"B"})

    def test_audit_range_capped_and_flagged(self):
        self.assertEqual(self.call("GET", "/v1/admin/audit?until=1", self.a)[0], 400)
        _, page = self.call(
            "GET", self.query("/v1/admin/audit", since=self.now - 90 * DAY,
                              until=self.now, limit=1), self.a)
        self.assertTrue(page["truncated"])
        self.assertEqual(len(page["items"]), 1)
        self.assertIsNotNone(page["next_cursor"])
        _, page = self.call(
            "GET", self.query("/v1/admin/audit", since=self.now - 30 * DAY,
                              until=self.now, limit=1, cursor=page["next_cursor"]),
            self.a)
        self.assertFalse(page["truncated"])
        self.assertEqual(len(page["items"]), 1)

    def test_replay_needs_confirm_and_reason(self):
        path = "/v1/admin/jobs/job-A/replay"
        _, preview = self.call("POST", path, self.a)
        self.assertTrue(preview["confirm_required"])
        self.assertEqual(self.app.repo.list_jobs(tenant_id="A")[0]["status"], "dead")
        self.assertEqual(self.call("POST", self.query(path, confirm="true"), self.a)[0], 400)
        _, done = self.call(
            "POST", self.query(path, confirm="true"), self.a, {"reason": "recovered"})
        self.assertEqual(done["job"]["status"], "pending")
        events = self.app.repo.list_events(event_type=DECISION_EVENT_TYPE, limit=50)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["payload"]["actor"], "a")
        self.assertEqual(events[0]["payload"]["reason"], "recovered")
        self.assertNotIn("never-audit-this", json.dumps(events))
        self.assertEqual(
            self.call("POST", self.query(path, confirm="true"), self.a,
                      {"reason": "again"})[0], 409)
        self.assertEqual(
            len(self.app.repo.list_events(event_type=DECISION_EVENT_TYPE, limit=50)), 1)

    def test_openapi_lists_admin_routes(self):
        spec = json.loads((ROOT / "lares" / "openapi.json").read_text())
        for path in ("/v1/admin/tenants", "/v1/admin/tenants/{id}", "/v1/admin/jobs",
                     "/v1/admin/jobs/{id}", "/v1/admin/jobs/{id}/replay",
                     "/v1/admin/moderation", "/v1/admin/audit"):
            item = spec["paths"][path]
            if "$ref" in item:
                item = spec["components"]["x-pathItems"][
                    item["$ref"].rsplit("/", 1)[-1]]
            self.assertTrue({"get", "post"} & set(item), path)
        self.assertIn("x-pathItems", spec["components"])
