import hashlib
import json
import os
import tempfile
import unittest

from lares.age import (
    EVENT_TYPE,
    AgeVerification,
    NullProvider,
    decide,
    hash_evidence,
    latest_verification,
    load_matrix,
    policy_for,
    record_verification,
    resolve_region,
)
from lares.auth import reset_principal, set_principal
from lares.repository import InMemoryRepository, SqliteRepository
from lares.safety import Policy

NOW = 1_800_000_000.0
DSN = os.getenv("LARES_TEST_POSTGRES_DSN")


def matrix(version=1, regions=None):
    return {
        "version": version,
        "regions": regions
        if regions is not None
        else {
            "US": {"min_age": 18, "required_level": "self_declared"},
            "DE": {"min_age": 18, "required_level": "document"},
            "KR": {"min_age": 19, "required_level": "self_declared"},
        },
    }


class NullProviderTests(unittest.TestCase):
    def test_null_provider_returns_unknown_offline(self):
        verdict = NullProvider().verify({"id": "u1"}, b"PASSPORT-1234")
        self.assertEqual(verdict["result"], "unknown")
        self.assertEqual(verdict["method"], "none")
        self.assertIsNone(verdict["expires_at"])

    def test_null_provider_ignores_evidence_shape(self):
        provider = NullProvider()
        self.assertEqual(provider.verify({}, None)["result"], "unknown")
        self.assertEqual(provider.verify({}, b"")["result"], "unknown")

    def test_null_provider_takes_the_region_threshold_and_still_says_unknown(self):
        verdict = NullProvider().verify({"id": "u1"}, None, min_age=21)
        self.assertEqual(verdict["result"], "unknown")
        self.assertIsNone(verdict["expires_at"])


class GateTests(unittest.TestCase):
    def test_no_record_treats_the_user_as_a_minor(self):
        decision = decide(None, now=NOW, region="US", matrix=matrix())
        self.assertFalse(decision.adult)
        self.assertTrue(decision.teen)
        self.assertEqual(decision.reason, "unknown")

    def test_unknown_result_is_a_minor_even_with_an_expiry(self):
        decision = decide(
            {"result": "unknown", "method": "none", "expires_at": NOW + 3600},
            now=NOW,
            region="US",
            matrix=matrix(),
        )
        self.assertFalse(decision.adult)
        self.assertTrue(decision.teen)

    def test_verified_minor_is_blocked_from_adult_features(self):
        decision = decide(
            {"result": "verified_minor", "method": "document", "expires_at": NOW + 3600},
            now=NOW,
            region="US",
            matrix=matrix(),
        )
        self.assertFalse(decision.adult)
        self.assertTrue(decision.teen)
        self.assertEqual(decision.reason, "minor")

    def test_unexpired_adult_opens_the_gate(self):
        decision = decide(
            {
                "result": "verified_adult",
                "method": "self_declared",
                "min_age": 18,
                "expires_at": NOW + 1,
            },
            now=NOW,
            region="US",
            matrix=matrix(),
        )
        self.assertTrue(decision.adult)
        self.assertFalse(decision.teen)
        self.assertEqual(decision.reason, "verified")

    def test_expired_adult_re_requires_verification(self):
        decision = decide(
            {
                "result": "verified_adult",
                "method": "document",
                "min_age": 18,
                "expires_at": NOW - 1,
            },
            now=NOW,
            region="US",
            matrix=matrix(),
        )
        self.assertFalse(decision.adult)
        self.assertTrue(decision.teen)
        self.assertEqual(decision.reason, "expired")

    def test_expiry_is_inclusive_fail_closed(self):
        decision = decide(
            {
                "result": "verified_adult",
                "method": "document",
                "min_age": 18,
                "expires_at": NOW,
            },
            now=NOW,
            region="US",
            matrix=matrix(),
        )
        self.assertFalse(decision.adult)
        self.assertEqual(decision.reason, "expired")

    def test_adult_without_an_expiry_is_not_trusted(self):
        decision = decide(
            {"result": "verified_adult", "method": "document", "min_age": 18},
            now=NOW,
            region="US",
            matrix=matrix(),
        )
        self.assertFalse(decision.adult)
        self.assertEqual(decision.reason, "missing_expiry")

    def test_a_method_weaker_than_the_region_requirement_is_not_enough(self):
        decision = decide(
            {
                "result": "verified_adult",
                "method": "self_declared",
                "min_age": 18,
                "expires_at": NOW + 1,
            },
            now=NOW,
            region="DE",
            matrix=matrix(),
        )
        self.assertFalse(decision.adult)
        self.assertTrue(decision.teen)
        self.assertEqual(decision.reason, "level_insufficient")

    def test_an_adult_proof_below_the_region_min_age_is_rejected(self):
        decision = decide(
            {
                "result": "verified_adult",
                "method": "self_declared",
                "min_age": 18,
                "expires_at": NOW + 1,
            },
            now=NOW,
            region="KR",
            matrix=matrix(),
        )
        self.assertFalse(decision.adult)
        self.assertTrue(decision.teen)
        self.assertEqual(decision.reason, "threshold_unverified")
        self.assertEqual(decision.min_age, 19)

    def test_an_adult_proof_at_the_region_min_age_opens_that_region(self):
        decision = decide(
            {
                "result": "verified_adult",
                "method": "self_declared",
                "min_age": 19,
                "expires_at": NOW + 1,
            },
            now=NOW,
            region="KR",
            matrix=matrix(),
        )
        self.assertTrue(decision.adult)
        self.assertEqual(decision.reason, "verified")

    def test_a_legacy_adult_event_without_a_min_age_is_rejected(self):
        decision = decide(
            {"result": "verified_adult", "method": "document", "expires_at": NOW + 1},
            now=NOW,
            region="US",
            matrix=matrix(),
        )
        self.assertFalse(decision.adult)
        self.assertTrue(decision.teen)
        self.assertEqual(decision.reason, "threshold_unverified")

    def test_a_failed_verification_never_deletes_the_account(self):
        repo = InMemoryRepository()
        repo.save_conversation(
            {
                "id": "conv_1",
                "character_id": "lar_1",
                "user_id": "u1",
                "branch_id": "main",
                "parent_id": None,
                "turn": 0,
                "created_at": 1.0,
            }
        )
        record_verification(
            repo,
            "u1",
            {"result": "verified_minor", "method": "document", "expires_at": NOW + 1},
            now=NOW,
        )
        decision = decide(latest_verification(repo, "u1"), now=NOW, region="US", matrix=matrix())
        self.assertTrue(decision.teen)
        self.assertEqual(len(repo.list_conversations()), 1)
        self.assertEqual(len(repo.list_events(owner_id="u1")), 1)


class RegionMatrixTests(unittest.TestCase):
    def test_unknown_region_composes_the_strictest_row_per_component(self):
        # US 18/self_declared, DE 18/document, KR 19/self_declared: the composed
        # row takes the strictest value of each component, not one market's row.
        key, entry = resolve_region(matrix(), "ZZ")
        self.assertEqual(key, "ZZ")
        self.assertEqual(entry["min_age"], 19)
        self.assertEqual(entry["required_level"], "document")

    def test_the_composed_row_never_understates_any_component(self):
        key, entry = resolve_region(
            matrix(
                regions={
                    "AA": {"min_age": 18, "required_level": "self_declared"},
                    "BB": {"min_age": 17, "required_level": "document"},
                    "CC": {"min_age": 16, "required_level": "vendor"},
                }
            ),
            "ZZ",
        )
        self.assertEqual(key, "ZZ")
        self.assertEqual(entry["min_age"], 18)
        self.assertEqual(entry["required_level"], "vendor")

    def test_the_composed_row_is_stable_across_insertion_order(self):
        forward = {
            "AA": {"min_age": 19, "required_level": "document"},
            "BB": {"min_age": 18, "required_level": "vendor"},
        }
        backward = {"BB": forward["BB"], "AA": forward["AA"]}
        self.assertEqual(
            resolve_region(matrix(regions=forward), "ZZ"),
            resolve_region(matrix(regions=backward), "ZZ"),
        )

    def test_known_region_is_returned_verbatim(self):
        key, entry = resolve_region(matrix(), "de")
        self.assertEqual(key, "DE")
        self.assertEqual(entry["required_level"], "document")

    def test_decision_records_the_matrix_version(self):
        decision = decide(None, now=NOW, region="US", matrix=matrix(version=7))
        self.assertEqual(decision.matrix_version, 7)

    def test_a_matrix_version_bump_changes_the_effective_min_age(self):
        old = matrix(version=1, regions={"US": {"min_age": 18, "required_level": "none"}})
        new = matrix(version=2, regions={"US": {"min_age": 21, "required_level": "none"}})
        verification = {"result": "verified_adult", "method": "document", "expires_at": NOW + 1}
        self.assertEqual(decide(verification, now=NOW, region="US", matrix=old).min_age, 18)
        decision = decide(verification, now=NOW, region="US", matrix=new)
        self.assertEqual(decision.min_age, 21)
        self.assertEqual(decision.matrix_version, 2)

    def test_the_shipped_matrix_is_versioned_and_well_formed(self):
        shipped = load_matrix()
        self.assertIsInstance(shipped["version"], int)
        self.assertGreaterEqual(shipped["version"], 1)
        self.assertIn("US", shipped["regions"])
        for entry in shipped["regions"].values():
            self.assertGreaterEqual(entry["min_age"], 16)
            self.assertIn(entry["required_level"], ("none", "self_declared", "document", "vendor"))

    def test_duplicate_region_keys_with_conflicting_rows_are_rejected(self):
        conflicting = matrix(
            regions={
                "us": {"min_age": 18, "required_level": "self_declared"},
                "US": {"min_age": 21, "required_level": "vendor"},
            }
        )
        with self.assertRaises(ValueError):
            resolve_region(conflicting, "US")

    def test_duplicate_region_keys_with_equal_rows_collapse_to_one(self):
        duplicated = matrix(
            regions={
                "us": {"min_age": 18, "required_level": "self_declared"},
                "US": {"min_age": 18, "required_level": "self_declared"},
            }
        )
        name, entry = resolve_region(duplicated, "US")
        self.assertEqual(name, "US")
        self.assertEqual(entry, {"min_age": 18, "required_level": "self_declared"})

    def test_a_malformed_matrix_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.json")
            for payload in (
                {"regions": {}},
                {"version": 0, "regions": {"US": {"min_age": 18}}},
                {"version": 1, "regions": {"US": {"min_age": "18"}}},
                {"version": 1, "regions": {"US": {"min_age": 18, "required_level": "magic"}}},
                {"version": 1, "regions": {}},
            ):
                with open(path, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle)
                with self.assertRaises(ValueError):
                    load_matrix(path)

    def test_policy_for_carries_the_teen_flag_and_region_minimum(self):
        decision = decide(None, now=NOW, region="US", matrix=matrix(version=4))
        policy = policy_for(decision)
        self.assertIsInstance(policy, Policy)
        self.assertTrue(policy.teen)
        self.assertEqual(policy.min_age, 18)
        self.assertEqual(policy.region, "US")
        self.assertFalse(
            decide(
                {
                    "result": "verified_adult",
                    "method": "self_declared",
                    "min_age": 18,
                    "expires_at": NOW + 1,
                },
                now=NOW,
                region="US",
                matrix=matrix(),
            ).teen
        )


class AgeVerificationParsingTests(unittest.TestCase):
    def test_unknown_result_strings_fall_back_to_unknown(self):
        parsed = AgeVerification.from_mapping({"result": "ADULT", "method": "x"})
        self.assertEqual(parsed.result, "unknown")

    def test_an_unparseable_expiry_fails_closed_instead_of_raising(self):
        parsed = AgeVerification.from_mapping(
            {"result": "verified_adult", "method": "document", "expires_at": "never"}
        )
        self.assertIsNone(parsed.expires_at)
        decision = decide(
            {
                "result": "verified_adult",
                "method": "document",
                "min_age": 18,
                "expires_at": "never",
            },
            now=NOW,
            region="US",
            matrix=matrix(),
        )
        self.assertFalse(decision.adult)
        self.assertTrue(decision.teen)
        self.assertEqual(decision.reason, "missing_expiry")

    def test_a_boolean_or_non_finite_expiry_is_not_a_timestamp(self):
        for bad in (True, float("nan"), float("inf"), [1], object()):
            with self.subTest(expires_at=bad):
                parsed = AgeVerification.from_mapping(
                    {"result": "verified_adult", "method": "document", "expires_at": bad}
                )
                self.assertIsNone(parsed.expires_at)

    def test_a_non_mapping_verdict_falls_back_to_the_defaults(self):
        for raw in (["verified_adult"], "verified_adult", 7):
            with self.subTest(raw=raw):
                parsed = AgeVerification.from_mapping(raw)
                self.assertEqual(parsed.result, "unknown")
                self.assertEqual(parsed.method, "none")
                self.assertIsNone(parsed.expires_at)
                self.assertIsNone(parsed.min_age)

    def test_min_age_is_parsed_or_fails_closed(self):
        self.assertEqual(
            AgeVerification.from_mapping({"min_age": 19}).min_age, 19
        )
        self.assertEqual(
            AgeVerification.from_mapping({"min_age": "19"}).min_age, 19
        )
        for bad in (True, None, "nineteen", -1, 18.5, [19]):
            with self.subTest(min_age=bad):
                self.assertIsNone(AgeVerification.from_mapping({"min_age": bad}).min_age)

    def test_a_numeric_string_expiry_is_still_accepted(self):
        parsed = AgeVerification.from_mapping(
            {"result": "verified_adult", "method": "document", "expires_at": str(NOW + 10)}
        )
        self.assertEqual(parsed.expires_at, NOW + 10)

    def test_unknown_levels_are_weaker_than_none(self):
        decision = decide(
            {
                "result": "verified_adult",
                "method": "telepathy",
                "min_age": 18,
                "expires_at": NOW + 1,
            },
            now=NOW,
            region="US",
            matrix=matrix(),
        )
        self.assertFalse(decision.adult)
        self.assertEqual(decision.reason, "level_insufficient")


class AgeEventContract:
    """Shared persistence cases; one subclass per repository adapter."""

    def make_repo(self):
        raise NotImplementedError

    def setUp(self):
        self.repo = self.make_repo()

    def tearDown(self):
        self.repo.close()

    def test_roundtrip_returns_the_newest_verification(self):
        record_verification(
            self.repo,
            "u1",
            {"result": "verified_minor", "method": "document", "expires_at": NOW + 1},
            evidence=b"old",
            now=NOW,
        )
        record_verification(
            self.repo,
            "u1",
            {"result": "verified_adult", "method": "self_declared", "expires_at": NOW + 2},
            evidence=b"new",
            now=NOW + 1,
        )
        latest = latest_verification(self.repo, "u1")
        self.assertIsNotNone(latest)
        self.assertEqual(latest.result, "verified_adult")
        self.assertEqual(latest.method, "self_declared")
        self.assertEqual(latest.expires_at, NOW + 2)

    def test_missing_user_has_no_verification(self):
        self.assertIsNone(latest_verification(self.repo, "nobody"))

    def test_records_are_isolated_per_user(self):
        record_verification(
            self.repo,
            "u1",
            {"result": "verified_adult", "method": "document", "expires_at": NOW + 1},
            now=NOW,
        )
        self.assertIsNone(latest_verification(self.repo, "u2"))

    def test_payload_holds_only_the_allowlisted_fields(self):
        payload = record_verification(
            self.repo,
            "u1",
            {
                "result": "verified_adult",
                "method": "document",
                "min_age": 18,
                "expires_at": NOW + 1,
            },
            evidence=b"PASSPORT-1234",
            now=NOW,
        )
        self.assertEqual(
            set(payload),
            {
                "user_id",
                "tenant_id",
                "result",
                "method",
                "evidence_sha256",
                "verified_at",
                "expires_at",
                "min_age",
                "matrix_version",
            },
        )
        self.assertEqual(payload["tenant_id"], "default")
        self.assertEqual(payload["matrix_version"], load_matrix()["version"])
        events = self.repo.list_events(owner_id="u1", limit=10)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], EVENT_TYPE)
        self.assertEqual(events[0]["payload"], payload)

    def test_payload_carries_the_min_age_the_proof_was_checked_against(self):
        payload = record_verification(
            self.repo,
            "u1",
            {
                "result": "verified_adult",
                "method": "document",
                "min_age": 19,
                "expires_at": NOW + 1,
            },
            now=NOW,
        )
        self.assertEqual(payload["min_age"], 19)

    def test_payload_carries_the_matrix_version_it_was_recorded_under(self):
        payload = record_verification(
            self.repo,
            "u1",
            {
                "result": "verified_adult",
                "method": "document",
                "min_age": 18,
                "expires_at": NOW + 1,
            },
            now=NOW,
            matrix_version=7,
        )
        self.assertEqual(payload["matrix_version"], 7)

    def test_latest_verification_reads_through_the_parser(self):
        self.repo.append_event(
            {
                "type": EVENT_TYPE,
                "payload": {
                    "user_id": "u-bad",
                    "result": "verified_adult",
                    "method": "document",
                    "min_age": "nineteen",
                    "expires_at": "never",
                },
                "session_id": None,
                "created_at": NOW,
            }
        )
        latest = latest_verification(self.repo, "u-bad")
        self.assertIsNotNone(latest)
        self.assertIsNone(latest.expires_at)
        self.assertIsNone(latest.min_age)

    def test_a_legacy_event_without_a_matrix_version_still_reads(self):
        self.repo.append_event(
            {
                "type": EVENT_TYPE,
                "payload": {
                    "user_id": "u-legacy",
                    "result": "verified_adult",
                    "method": "document",
                    "evidence_sha256": None,
                    "verified_at": NOW,
                    "expires_at": NOW + 60,
                },
                "session_id": None,
                "created_at": NOW,
            }
        )
        latest = latest_verification(self.repo, "u-legacy")
        self.assertIsNotNone(latest)
        self.assertEqual(latest.result, "verified_adult")
        self.assertEqual(latest.expires_at, NOW + 60)

    def test_a_verification_is_scoped_to_the_tenant_that_recorded_it(self):
        # Same user id in two tenants: acme's proof must not open beta's gate.
        token = set_principal({"tenant_id": "acme"})
        try:
            record_verification(
                self.repo,
                "u1",
                {"result": "verified_adult", "method": "document", "expires_at": NOW + 60},
                now=NOW,
            )
        finally:
            reset_principal(token)

        beta = set_principal({"tenant_id": "beta"})
        try:
            self.assertIsNone(latest_verification(self.repo, "u1"))
        finally:
            reset_principal(beta)

        acme = set_principal({"tenant_id": "acme"})
        try:
            latest = latest_verification(self.repo, "u1")
        finally:
            reset_principal(acme)
        self.assertIsNotNone(latest)
        self.assertEqual(latest.result, "verified_adult")

    def test_the_tenant_can_be_named_explicitly_on_the_read(self):
        record_verification(
            self.repo,
            "u1",
            {"result": "verified_adult", "method": "document", "expires_at": NOW + 60},
            now=NOW,
            tenant_id="acme",
        )
        self.assertIsNone(latest_verification(self.repo, "u1", tenant_id="beta"))
        self.assertIsNotNone(latest_verification(self.repo, "u1", tenant_id="acme"))

    def test_a_legacy_row_without_a_tenant_belongs_to_default_only(self):
        self.repo.append_event(
            {
                "type": EVENT_TYPE,
                "payload": {
                    "user_id": "u-legacy",
                    "result": "verified_adult",
                    "method": "document",
                    "expires_at": NOW + 60,
                },
                "session_id": None,
                "created_at": NOW,
            }
        )
        self.assertIsNotNone(
            latest_verification(self.repo, "u-legacy", tenant_id="default")
        )
        self.assertIsNone(latest_verification(self.repo, "u-legacy", tenant_id="acme"))

    def test_dsar_erasure_removes_the_age_verification(self):
        record_verification(
            self.repo,
            "u-erase",
            {
                "result": "verified_adult",
                "method": "document",
                "min_age": 18,
                "expires_at": NOW + 1,
            },
            evidence=b"PASSPORT-1234",
            now=NOW,
        )
        self.assertIsNotNone(latest_verification(self.repo, "u-erase"))
        erased = self.repo.hard_delete_user_data("u-erase")
        self.assertGreaterEqual(erased.get("events", 0), 1)
        self.assertIsNone(latest_verification(self.repo, "u-erase"))

    def test_serialized_event_carries_no_raw_evidence_or_birth_date(self):
        record_verification(
            self.repo,
            "u1",
            {
                "result": "verified_adult",
                "method": "document",
                "min_age": 18,
                "expires_at": NOW + 1,
            },
            evidence=b"PASSPORT-1234",
            now=NOW,
        )
        dumped = json.dumps(self.repo.list_events(owner_id="u1", limit=10))
        self.assertNotIn("PASSPORT", dumped)
        self.assertNotIn("birth", dumped.lower())
        self.assertNotIn("date_of_birth", dumped)

    def test_evidence_is_stored_only_as_a_sha256_digest(self):
        evidence = b"PASSPORT-1234"
        payload = record_verification(
            self.repo,
            "u1",
            {"result": "verified_adult", "method": "document", "expires_at": NOW + 1},
            evidence=evidence,
            now=NOW,
        )
        self.assertEqual(payload["evidence_sha256"], hashlib.sha256(evidence).hexdigest())
        self.assertIsNone(
            record_verification(
                self.repo,
                "u2",
                {"result": "unknown", "method": "none", "expires_at": None},
                now=NOW,
            )["evidence_sha256"]
        )

    def test_hash_evidence_is_deterministic(self):
        self.assertEqual(hash_evidence(b"x"), hash_evidence(b"x"))
        self.assertNotEqual(hash_evidence(b"x"), hash_evidence(b"y"))
        self.assertIsNone(hash_evidence(None))
        self.assertEqual(hash_evidence(bytearray(b"x")), hash_evidence(b"x"))
        self.assertEqual(hash_evidence(memoryview(b"x")), hash_evidence(b"x"))

    def test_hash_evidence_refuses_text_and_other_types(self):
        for bad in ("PASSPORT-1234", 1234, ["x"], object()):
            with self.subTest(evidence=bad):
                with self.assertRaises(TypeError):
                    hash_evidence(bad)


class AgeGateInstanceShapeTests(unittest.TestCase):
    """B1: the gate fails closed for an ``AgeVerification`` instance, not only mappings.

    ``latest_verification`` returns the instance type and ``decide(latest_verification(...))``
    is the natural call, so the instance must not be able to carry a NaN/inf/string
    expiry past the gate as a verified adult.
    """

    def _instance(self, **overrides):
        fields = {
            "result": "verified_adult",
            "method": "document",
            "min_age": 18,
            "expires_at": NOW + 1,
        }
        fields.update(overrides)
        return AgeVerification(**fields)

    def test_a_valid_instance_still_opens_the_gate(self):
        decision = decide(self._instance(), now=NOW, region="US", matrix=matrix())
        self.assertTrue(decision.adult)
        self.assertFalse(decision.teen)
        self.assertEqual(decision.reason, "verified")

    def test_an_expired_instance_still_reads_expired(self):
        decision = decide(self._instance(expires_at=NOW - 1), now=NOW, region="US", matrix=matrix())
        self.assertFalse(decision.adult)
        self.assertEqual(decision.reason, "expired")

    def test_an_unusable_instance_expiry_fails_closed_in_both_shapes(self):
        for bad in (float("nan"), float("inf"), float("-inf"), "never", "1e400", True, [1]):
            with self.subTest(expires_at=bad):
                mapping = decide(
                    {
                        "result": "verified_adult",
                        "method": "document",
                        "min_age": 18,
                        "expires_at": bad,
                    },
                    now=NOW,
                    region="US",
                    matrix=matrix(),
                )
                instance = decide(
                    self._instance(expires_at=bad), now=NOW, region="US", matrix=matrix()
                )
                for shape, decision in (("mapping", mapping), ("instance", instance)):
                    self.assertFalse(decision.adult, shape)
                    self.assertTrue(decision.teen, shape)
                    self.assertEqual(decision.reason, "missing_expiry", shape)
                    self.assertIsNone(decision.expires_at, shape)

    def test_the_instance_construction_itself_normalises_the_expiry(self):
        for bad in (float("nan"), float("inf"), "never", "1e400", True):
            with self.subTest(expires_at=bad):
                self.assertIsNone(AgeVerification(expires_at=bad).expires_at)

    def test_a_stricter_region_plus_a_nan_instance_expiry_does_not_open(self):
        # KR requires 19 + document: the threshold is met, so the missing expiry is
        # the reason that must keep the gate closed.
        decision = decide(
            self._instance(min_age=19, expires_at=float("nan")),
            now=NOW,
            region="KR",
            matrix=matrix(),
        )
        self.assertFalse(decision.adult)
        self.assertEqual(decision.reason, "missing_expiry")

    def test_an_instance_below_the_regional_threshold_fails_closed(self):
        decision = decide(
            self._instance(min_age=18, expires_at=float("nan")),
            now=NOW,
            region="KR",
            matrix=matrix(),
        )
        self.assertFalse(decision.adult)
        self.assertEqual(decision.reason, "threshold_unverified")


class InMemoryAgeEventTests(AgeEventContract, unittest.TestCase):
    def make_repo(self):
        return InMemoryRepository()


class SqliteAgeEventTests(AgeEventContract, unittest.TestCase):
    def make_repo(self):
        return SqliteRepository(":memory:")


@unittest.skipUnless(DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres integration tests")
class PostgresAgeEventTests(AgeEventContract, unittest.TestCase):
    def make_repo(self):
        from lares.postgres import PostgresRepository

        repository = PostgresRepository(DSN)
        repository.reset()
        return repository


if __name__ == "__main__":
    unittest.main()
