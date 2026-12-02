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
            {"result": "verified_adult", "method": "self_declared", "expires_at": NOW + 1},
            now=NOW,
            region="US",
            matrix=matrix(),
        )
        self.assertTrue(decision.adult)
        self.assertFalse(decision.teen)
        self.assertEqual(decision.reason, "verified")

    def test_expired_adult_re_requires_verification(self):
        decision = decide(
            {"result": "verified_adult", "method": "document", "expires_at": NOW - 1},
            now=NOW,
            region="US",
            matrix=matrix(),
        )
        self.assertFalse(decision.adult)
        self.assertTrue(decision.teen)
        self.assertEqual(decision.reason, "expired")

    def test_expiry_is_inclusive_fail_closed(self):
        decision = decide(
            {"result": "verified_adult", "method": "document", "expires_at": NOW},
            now=NOW,
            region="US",
            matrix=matrix(),
        )
        self.assertFalse(decision.adult)
        self.assertEqual(decision.reason, "expired")

    def test_adult_without_an_expiry_is_not_trusted(self):
        decision = decide(
            {"result": "verified_adult", "method": "document"},
            now=NOW,
            region="US",
            matrix=matrix(),
        )
        self.assertFalse(decision.adult)
        self.assertEqual(decision.reason, "missing_expiry")

    def test_a_method_weaker_than_the_region_requirement_is_not_enough(self):
        decision = decide(
            {"result": "verified_adult", "method": "self_declared", "expires_at": NOW + 1},
            now=NOW,
            region="DE",
            matrix=matrix(),
        )
        self.assertFalse(decision.adult)
        self.assertTrue(decision.teen)
        self.assertEqual(decision.reason, "level_insufficient")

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
    def test_unknown_region_resolves_to_the_strictest_entry(self):
        key, entry = resolve_region(matrix(), "ZZ")
        self.assertEqual(entry["min_age"], 19)
        self.assertEqual(entry["required_level"], "self_declared")
        self.assertEqual(key, "KR")

    def test_strictest_breaks_min_age_ties_by_level(self):
        key, entry = resolve_region(
            matrix(
                regions={
                    "AA": {"min_age": 18, "required_level": "self_declared"},
                    "BB": {"min_age": 18, "required_level": "document"},
                    "CC": {"min_age": 17, "required_level": "vendor"},
                }
            ),
            "ZZ",
        )
        self.assertEqual(key, "BB")
        self.assertEqual(entry["required_level"], "document")

    def test_strictest_is_stable_across_insertion_order(self):
        forward = {
            "AA": {"min_age": 19, "required_level": "document"},
            "BB": {"min_age": 19, "required_level": "document"},
        }
        backward = {"BB": forward["BB"], "AA": forward["AA"]}
        first = resolve_region(matrix(regions=forward), "ZZ")[0]
        second = resolve_region(matrix(regions=backward), "ZZ")[0]
        self.assertEqual(first, second)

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
        self.assertFalse(decide(
            {"result": "verified_adult", "method": "self_declared", "expires_at": NOW + 1},
            now=NOW,
            region="US",
            matrix=matrix(),
        ).teen)


class AgeVerificationParsingTests(unittest.TestCase):
    def test_unknown_result_strings_fall_back_to_unknown(self):
        parsed = AgeVerification.from_mapping({"result": "ADULT", "method": "x"})
        self.assertEqual(parsed.result, "unknown")

    def test_unknown_levels_are_weaker_than_none(self):
        decision = decide(
            {"result": "verified_adult", "method": "telepathy", "expires_at": NOW + 1},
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
            {"result": "verified_adult", "method": "document", "expires_at": NOW + 1},
            evidence=b"PASSPORT-1234",
            now=NOW,
        )
        self.assertEqual(
            set(payload),
            {"user_id", "result", "method", "evidence_sha256", "verified_at", "expires_at"},
        )
        events = self.repo.list_events(owner_id="u1", limit=10)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], EVENT_TYPE)
        self.assertEqual(events[0]["payload"], payload)

    def test_serialized_event_carries_no_raw_evidence_or_birth_date(self):
        record_verification(
            self.repo,
            "u1",
            {"result": "verified_adult", "method": "document", "expires_at": NOW + 1},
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
