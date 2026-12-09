"""#49: residency pins and the one write route that enforces them."""

import unittest

from lares.app import App
from lares.auth import reset_principal, set_principal, sign_session
from lares.errors import ApiError
from lares.residency import (
    REGION_HEADER,
    ResidencyPolicy,
    request_region,
)


class ResidencyPolicyTests(unittest.TestCase):
    def test_a_pinned_tenant_rejects_an_explicit_other_region(self):
        policy = ResidencyPolicy({"t1": "us"})
        with self.assertRaises(ApiError) as raised:
            policy.assert_region("t1", "eu")
        self.assertEqual(raised.exception.status, 403)
        self.assertEqual(raised.exception.code, "residency_mismatch")
        self.assertEqual(raised.exception.extra["region"], "us")
        self.assertEqual(raised.exception.extra["requested_region"], "eu")

    def test_a_matching_region_and_an_undeclared_request_are_allowed(self):
        policy = ResidencyPolicy({"t1": "us"})
        policy.assert_region("t1", "us")
        policy.assert_region("t1", " US ")
        policy.assert_region("t1", None)
        policy.assert_region("t1", "")

    def test_an_unpinned_tenant_is_not_restricted(self):
        policy = ResidencyPolicy({})
        policy.assert_region("t1", "eu")
        self.assertIsNone(policy.region_of("t1"))

    def test_an_invalid_declared_region_is_a_400(self):
        policy = ResidencyPolicy({"t1": "us"})
        with self.assertRaises(ApiError) as raised:
            policy.assert_region("t1", "eu west")
        self.assertEqual(raised.exception.status, 400)
        self.assertEqual(raised.exception.code, "invalid_region")

    def test_the_environment_is_parsed_and_validated(self):
        policy = ResidencyPolicy.from_env(
            {"LARES_TENANT_REGIONS": '{"t1": "EU", "t2": "us"}'}
        )
        self.assertEqual(policy.region_of("t1"), "eu")
        self.assertEqual(policy.region_of("t2"), "us")
        with self.assertRaises(ValueError):
            ResidencyPolicy.from_env({"LARES_TENANT_REGIONS": "not json"})
        with self.assertRaises(ValueError):
            ResidencyPolicy.from_env({"LARES_TENANT_REGIONS": '["eu"]'})
        with self.assertRaises(ValueError):
            ResidencyPolicy.from_env({"LARES_TENANT_REGIONS": '{"t1": ""}'})

    def test_the_header_is_matched_case_insensitively(self):
        self.assertEqual(request_region({REGION_HEADER: "eu"}), "eu")
        self.assertEqual(request_region({"x-lares-region": "us"}), "us")
        self.assertIsNone(request_region({"Authorization": "Bearer x"}))


class ResidencyRouteTests(unittest.TestCase):
    def setUp(self):
        self._principal = set_principal({"tenant_id": "default"})
        self.addCleanup(reset_principal, self._principal)
        self.app = App(
            auth_secret="secret",
            residency=ResidencyPolicy({"t1": "us"}),
        )
        self.token, _ = sign_session("u1", "secret", tenant_id="t1")
        self.app.post_message = lambda conversation_id, body: {"ok": True}

    def call(self, region=None):
        headers = {"Authorization": "Bearer " + self.token}
        if region is not None:
            headers[REGION_HEADER] = region
        return self.app.dispatch(
            "POST",
            "/v1/conversations/conv_1/messages",
            {"text": "hello"},
            headers,
        )

    def test_a_cross_region_message_is_refused_before_a_row_exists(self):
        status, payload = self.call("eu")
        self.assertEqual(status, 403)
        self.assertEqual(payload["error"]["code"], "residency_mismatch")
        self.assertEqual(self.app.repo.list_messages("conv_1"), [])
        events = self.app.repo.list_events(event_type="residency.rejected")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["payload"]["tenant_id"], "t1")
        self.assertEqual(events[0]["payload"]["requested_region"], "eu")

    def test_a_matching_region_reaches_the_turn(self):
        status, payload = self.call("us")
        self.assertEqual(status, 200)
        self.assertEqual(payload, {"ok": True})

    def test_an_undeclared_region_still_reaches_the_turn(self):
        status, payload = self.call()
        self.assertEqual(status, 200)
        self.assertEqual(payload, {"ok": True})


if __name__ == "__main__":
    unittest.main(verbosity=2)
