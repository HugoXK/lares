"""P43 (#46): the media upload, review and serving routes."""

import base64
import unittest

from lares.app import App
from lares.auth import sign_session
from lares.media import MediaPolicy
from lares.repository import InMemoryRepository
from lares.worker import Worker

BYTES = b"pretend-jpeg-bytes"


def encoded(data=BYTES):
    return base64.b64encode(data).decode("ascii")


class MediaApiTests(unittest.TestCase):
    def setUp(self):
        self.app = App(repository=InMemoryRepository(), auth_secret="secret")
        self.app.now = lambda: 100.0
        self.member = self._token("u-1", ("member",))
        self.reviewer = self._token("mod-1", ("reviewer",))

    def _token(self, sub, roles, tenant="default"):
        token, _ = sign_session(sub, "secret", tenant_id=tenant, roles=roles)
        return {"Authorization": "Bearer " + token}

    def _upload(self, headers=None, data=BYTES, mime="image/png", tenant=None):
        if headers is None:
            headers = self.member
        body = {"content_base64": encoded(data), "mime": mime}
        if tenant:
            body["tenant_id"] = tenant
        return self.app.dispatch("POST", "/v1/media", body, headers)

    def _get(self, asset_id, headers=None):
        return self.app.dispatch(
            "GET", "/v1/media/" + asset_id, {}, headers or self.member
        )

    def _review(self, asset_id, decision, note="", headers=None):
        return self.app.dispatch(
            "POST",
            "/v1/media/reviews/" + asset_id,
            {"decision": decision, "note": note},
            headers or self.reviewer,
        )

    def test_upload_quarantines_until_a_scan_and_review_approve_it(self):
        status, uploaded = self._upload()
        self.assertEqual(status, 202)
        self.assertEqual(uploaded["state"], "quarantined")
        asset_id = uploaded["asset_id"]

        status, refused = self._get(asset_id)
        self.assertEqual(status, 409)
        self.assertNotIn("content_base64", refused)

        report = Worker(self.app).tick()
        self.assertEqual(report["processed"], 1)
        self.assertEqual(self.app.repo.get_media_asset(asset_id)["state"], "quarantined")

        status, reviewed = self._review(asset_id, "approved", "looks fine")
        self.assertEqual(status, 200)
        self.assertEqual((reviewed["state"], reviewed["decision"]), ("approved", "approved"))

        status, served = self._get(asset_id)
        self.assertEqual(status, 200)
        self.assertEqual(base64.b64decode(served["content_base64"]), BYTES)
        self.assertEqual(served["mime"], "image/png")

        chain = self.app.repo.list_media_reviews("default", asset_id=asset_id)
        self.assertEqual(len(chain), 1)
        self.assertEqual(chain[0]["decision_id"], reviewed["decision_id"])
        events = self.app.repo.list_events(event_type="media.reviewed")
        self.assertEqual(events[0]["payload"]["decision_id"], reviewed["decision_id"])

    def test_a_rejection_keeps_the_bytes_unserved(self):
        _, uploaded = self._upload()
        Worker(self.app).tick()
        status, reviewed = self._review(uploaded["asset_id"], "rejected", "unsafe")
        self.assertEqual(status, 200)
        self.assertEqual(reviewed["state"], "rejected")
        self.assertEqual(self._get(uploaded["asset_id"])[0], 409)

    def test_a_scanner_failure_or_unknown_never_approves(self):
        class Boom:
            def scan(self, asset_bytes, mime):
                raise RuntimeError("provider down")

        self.app.media_scanner = Boom()
        _, uploaded = self._upload()
        Worker(self.app).tick()
        asset = self.app.repo.get_media_asset(uploaded["asset_id"])
        self.assertEqual(asset["state"], "quarantined")
        self.assertIn("RuntimeError", asset["decision_reason"])

    def test_only_a_reviewer_may_decide(self):
        _, uploaded = self._upload()
        Worker(self.app).tick()
        status, body = self._review(uploaded["asset_id"], "approved", headers=self.member)
        self.assertEqual(status, 403)
        self.assertEqual(self.app.repo.list_media_reviews("default"), [])

    def test_the_queue_lists_quarantined_assets_without_their_bytes(self):
        _, uploaded = self._upload()
        status, queue = self.app.dispatch(
            "GET", "/v1/media/reviews?queue=media", {}, self.reviewer
        )
        self.assertEqual(status, 200)
        self.assertEqual([row["asset_id"] for row in queue["assets"]], [uploaded["asset_id"]])
        self.assertNotIn("content_base64", queue["assets"][0])
        self.assertEqual(
            self.app.dispatch("GET", "/v1/media/reviews?queue=other", {}, self.reviewer)[0],
            400,
        )

    def test_two_interleaved_decisions_leave_one_review_row(self):
        # Both reviewers see a quarantined asset: the second App is served the
        # row it read before the first decision committed. The claim decides --
        # one 200, one 409, and exactly one review row.
        status, uploaded = self._upload()
        self.assertEqual(status, 202)
        Worker(self.app).tick()
        asset_id = uploaded["asset_id"]
        stale = self.app.repo.get_media_asset(asset_id)
        real = self.app.repo.get_media_asset
        reads = {"n": 0}

        def serve_stale(asset, tenant=None):
            reads["n"] += 1
            if asset == asset_id and reads["n"] > 1:
                return stale  # the loser's view, taken before the winner wrote
            return real(asset, tenant)

        self.app.repo.get_media_asset = serve_stale
        other = App(repository=self.app.repo, auth_secret="secret")
        other.now = self.app.now

        status, won = self._review(asset_id, "approved", "looks fine")
        self.assertEqual(status, 200)
        status, refused = other.dispatch(
            "POST",
            "/v1/media/reviews/" + asset_id,
            {"decision": "rejected", "note": "unsafe"},
            self.reviewer,
        )
        self.assertEqual(status, 409)
        chain = self.app.repo.list_media_reviews("default", asset_id=asset_id)
        self.assertEqual([row["decision"] for row in chain], ["approved"])
        self.assertEqual(chain[0]["decision_id"], won["decision_id"])
        self.assertEqual(real(asset_id, "default")["state"], "approved")

    def test_a_rejection_first_does_not_let_a_stale_approval_land(self):
        # The other interleaving: the winner rejects (quarantined -> rejected)
        # and the loser had read ``quarantined``. If the claim accepted either
        # reviewable state, the loser's approval would still match the row and
        # commit, leaving two contradictory decisions on one asset.
        status, uploaded = self._upload()
        self.assertEqual(status, 202)
        Worker(self.app).tick()
        asset_id = uploaded["asset_id"]
        stale = self.app.repo.get_media_asset(asset_id)
        real = self.app.repo.get_media_asset
        reads = {"n": 0}

        def serve_stale(asset, tenant=None):
            reads["n"] += 1
            if asset == asset_id and reads["n"] > 1:
                return stale
            return real(asset, tenant)

        self.app.repo.get_media_asset = serve_stale
        other = App(repository=self.app.repo, auth_secret="secret")
        other.now = self.app.now

        status, won = self._review(asset_id, "rejected", "unsafe")
        self.assertEqual(status, 200)
        status, refused = other.dispatch(
            "POST",
            "/v1/media/reviews/" + asset_id,
            {"decision": "approved", "note": "looks fine"},
            self.reviewer,
        )
        self.assertEqual(status, 409)
        chain = self.app.repo.list_media_reviews("default", asset_id=asset_id)
        self.assertEqual([row["decision"] for row in chain], ["rejected"])
        self.assertEqual(chain[0]["decision_id"], won["decision_id"])
        self.assertEqual(real(asset_id, "default")["state"], "rejected")
        self.assertEqual(self._get(asset_id)[0], 409)

    def test_the_queue_lists_rejected_assets_on_request_and_they_can_be_reversed(self):
        _, uploaded = self._upload()
        Worker(self.app).tick()
        asset_id = uploaded["asset_id"]
        self.assertEqual(self._review(asset_id, "rejected", "unsafe")[0], 200)
        quarantined = self.app.dispatch(
            "GET", "/v1/media/reviews?queue=media", {}, self.reviewer
        )
        self.assertEqual(quarantined[1]["assets"], [])
        rejected = self.app.dispatch(
            "GET", "/v1/media/reviews?queue=media&state=rejected", {}, self.reviewer
        )
        self.assertEqual([row["asset_id"] for row in rejected[1]["assets"]], [asset_id])
        self.assertEqual(
            self.app.dispatch(
                "GET", "/v1/media/reviews?queue=media&state=approved", {}, self.reviewer
            )[0],
            400,
        )
        # A rejected asset stays reviewable: the review is a human override of
        # the scanner verdict, so a second look can approve it.
        self.assertEqual(self._review(asset_id, "approved", "second look")[0], 200)
        self.assertEqual(self._get(asset_id)[0], 200)
        self.assertEqual(len(self.app.repo.list_media_reviews("default", asset_id=asset_id)), 2)

    def test_a_digest_dedupes_inside_one_tenant_only(self):
        _, first = self._upload()
        _, again = self._upload()
        self.assertTrue(again["deduplicated"])
        self.assertEqual(again["asset_id"], first["asset_id"])
        _, other = self._upload(headers=self._token("u-2", ("member",), "other"))
        self.assertFalse(other["deduplicated"])
        self.assertNotEqual(other["asset_id"], first["asset_id"])
        self.assertEqual(self._get(first["asset_id"], self._token("x", ("member",), "other"))[0], 404)

    def test_the_policy_refuses_before_any_bytes_are_stored(self):
        self.assertEqual(self._upload(mime="video/mp4")[0], 415)
        self.assertEqual(self._upload(data=b"")[0], 422)
        status, _ = self.app.dispatch(
            "POST", "/v1/media", {"content_base64": "***", "mime": "image/png"}, self.member
        )
        self.assertEqual(status, 400)
        self.app._media_policy = MediaPolicy(max_bytes=3)
        self.assertEqual(self._upload()[0], 413)
        self.assertEqual(self.app.repo.list_media_assets("default"), [])

    def test_a_sealed_deployment_refuses_the_upload_before_any_bytes_are_stored(self):
        # Assembled the way a library caller writes it: the seam follows the
        # config object, so the gate has to come from that same object and not
        # from an env read that still says "off". The body is not valid base64,
        # so a 503 also pins the order -- the refusal happens before the bytes
        # are decoded (a 400 here would mean the gate ran too late).
        import os
        from unittest import mock

        from lares import factory
        from lares.config import Config

        class IdleSeam:
            enabled = False

        with mock.patch.dict(os.environ, {"LARES_AT_REST": "off"}), mock.patch.object(
            factory, "build_at_rest", return_value=IdleSeam()
        ), mock.patch.object(
            factory, "build_raw_repository", return_value=InMemoryRepository()
        ), mock.patch.object(
            factory, "build_gateway", return_value=None
        ):
            sealed = factory.build_app(
                Config(auth_secret="secret", at_rest_mode="seal")
            )
        status, refused = sealed.dispatch(
            "POST",
            "/v1/media",
            {"content_base64": "***", "mime": "image/png"},
            self.member,
        )
        self.assertEqual(status, 503)
        self.assertEqual(refused["error"]["code"], "media_sealing_unavailable")
        self.assertEqual(sealed.repo.list_media_assets("default"), [])

    def test_a_duplicate_that_misses_the_pre_check_still_deduplicates(self):
        self.assertEqual(self._upload()[0], 202)
        real = self.app.repo.find_media_asset
        calls = {"n": 0}

        def blind_once(tenant, digest):
            calls["n"] += 1
            if calls["n"] == 1:
                return None  # the loser of the concurrent window
            return real(tenant, digest)

        self.app.repo.find_media_asset = blind_once
        status, again = self._upload()
        self.assertEqual(status, 202)
        self.assertTrue(again["deduplicated"])
        self.assertEqual(len(self.app.repo.list_media_assets("default")), 1)

    def test_an_unknown_asset_is_not_found_and_a_missing_job_is_skipped(self):
        self.assertEqual(self._get("asset_missing")[0], 404)
        self.assertEqual(self._review("asset_missing", "approved")[0], 404)
        self.assertIn(
            "skipped", self.app.scan_media_asset("asset_missing", "default")
        )


if __name__ == "__main__":
    unittest.main()
