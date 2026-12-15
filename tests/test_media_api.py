"""P43 (#46): uploading media and serving only approved bytes."""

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


class MediaUploadTests(unittest.TestCase):
    def setUp(self):
        self.app = App(repository=InMemoryRepository(), auth_secret="secret")
        self.app.now = lambda: 100.0
        self.member = self._token("u-1", ("member",))

    def _token(self, sub, roles, tenant="default"):
        token, _ = sign_session(sub, "secret", tenant_id=tenant, roles=roles)
        return {"Authorization": "Bearer " + token}

    def _upload(self, headers=None, data=BYTES, mime="image/png"):
        return self.app.dispatch(
            "POST",
            "/v1/media",
            {"content_base64": encoded(data), "mime": mime},
            headers or self.member,
        )

    def _get(self, asset_id, headers=None):
        return self.app.dispatch(
            "GET", "/v1/media/" + asset_id, {}, headers or self.member
        )

    def test_upload_quarantines_until_a_scan_approves_it(self):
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

        asset = self.app.repo.get_media_asset(asset_id)
        asset["state"] = "approved"
        asset["decision"] = "approved"
        self.app.repo.save_media_asset(asset)
        status, served = self._get(asset_id)
        self.assertEqual(status, 200)
        self.assertEqual(base64.b64decode(served["content_base64"]), BYTES)
        self.assertEqual(served["mime"], "image/png")
        self.assertTrue(self.app.repo.list_events(event_type="media.scanned"))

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

    def test_a_digest_dedupes_inside_one_tenant_only(self):
        _, first = self._upload()
        _, again = self._upload()
        self.assertTrue(again["deduplicated"])
        self.assertEqual(again["asset_id"], first["asset_id"])
        _, other = self._upload(headers=self._token("u-2", ("member",), "other"))
        self.assertFalse(other["deduplicated"])
        self.assertNotEqual(other["asset_id"], first["asset_id"])
        status, _ = self._get(
            first["asset_id"], self._token("x", ("member",), "other")
        )
        self.assertEqual(status, 404)

    def test_the_policy_refuses_before_any_bytes_are_stored(self):
        self.assertEqual(self._upload(mime="video/mp4")[0], 415)
        self.assertEqual(self._upload(data=b"")[0], 422)
        status, _ = self.app.dispatch(
            "POST",
            "/v1/media",
            {"content_base64": "***", "mime": "image/png"},
            self.member,
        )
        self.assertEqual(status, 400)
        self.app._media_policy = MediaPolicy(max_bytes=3)
        self.assertEqual(self._upload()[0], 413)
        self.assertEqual(self.app.repo.list_media_assets("default"), [])

    def test_a_sealed_store_refuses_the_upload_before_any_bytes_are_stored(self):
        # media_assets.content has no seam wrapper, so a seal deployment would
        # keep uploads in clear while crypto check called the store sealed.
        # Refusing is the honest answer until that column is sealed.
        sealed = App(
            repository=InMemoryRepository(), auth_secret="secret", at_rest_mode="seal"
        )
        sealed.now = lambda: 100.0
        status, refused = sealed.dispatch(
            "POST",
            "/v1/media",
            {"content_base64": encoded(), "mime": "image/png"},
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
        self.assertIn(
            "skipped", self.app.scan_media_asset("asset_missing", "default")
        )


class MediaSealWiringTests(unittest.TestCase):
    """The refusal has to follow the config the repository was built from."""

    def test_build_app_passes_the_configured_mode_even_when_the_env_is_off(self):
        import os
        from unittest import mock

        from lares import factory
        from lares.config import Config
        from lares.repository import InMemoryRepository

        class Idle:
            enabled = False

        with mock.patch.dict(os.environ, {"LARES_AT_REST": "off"}), mock.patch.object(
            factory, "build_at_rest", return_value=Idle()
        ), mock.patch.object(
            factory, "build_raw_repository", return_value=InMemoryRepository()
        ), mock.patch.object(factory, "build_gateway", return_value=None):
            app = factory.build_app(
                Config(database_url="sqlite://", at_rest_mode="seal")
            )
        self.assertEqual(app.at_rest_mode, "seal")


if __name__ == "__main__":
    unittest.main()
