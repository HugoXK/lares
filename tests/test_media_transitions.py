"""#46: concurrent reviewer and scanner transitions cannot overwrite a peer."""

import os
import tempfile
import threading
import unittest

from lares.app import App
from lares.auth import reset_principal, set_principal
from lares.repository import InMemoryRepository, SqliteRepository

ASSET = {
    "id": "asset-1",
    "tenant_id": "default",
    "user_id": "u-1",
    "sha256": "a" * 64,
    "mime": "image/png",
    "size": 3,
    "state": "quarantined",
    "scan_labels": [],
    "decision": "unknown",
    "decision_reason": "pending",
    "content": b"abc",
    "created_at": 1.0,
    "decided_at": None,
    "retention_until": 100.0,
}


class ConditionalTransitionContract:
    def make(self):
        raise NotImplementedError

    def setUp(self):
        self.repo = self.make()
        self.addCleanup(self.repo.close)
        self.repo.save_media_asset(dict(ASSET))

    def test_the_expected_state_is_the_guard(self):
        first = self.repo.transition_media_asset(
            "asset-1", "default", ("quarantined",), {"state": "approved"}
        )
        self.assertEqual(first["state"], "approved")
        second = self.repo.transition_media_asset(
            "asset-1", "default", ("quarantined",), {"state": "rejected"}
        )
        self.assertIsNone(second)
        self.assertEqual(self.repo.get_media_asset("asset-1")["state"], "approved")

    def test_another_tenant_and_an_unknown_field_are_refused(self):
        self.assertIsNone(
            self.repo.transition_media_asset(
                "asset-1", "other", ("quarantined",), {"state": "approved"}
            )
        )
        self.assertIsNone(
            self.repo.transition_media_asset(
                "asset-1", "default", (), {"state": "approved"}
            )
        )
        self.assertIsNone(
            self.repo.transition_media_asset(
                "asset-1", "default", ("quarantined",), {"sha256": "b" * 64}
            )
        )
        self.assertEqual(self.repo.get_media_asset("asset-1")["state"], "quarantined")


class InMemoryTransitionTests(ConditionalTransitionContract, unittest.TestCase):
    def make(self):
        return InMemoryRepository()

    def test_two_threads_cannot_both_win(self):
        barrier = threading.Barrier(2)
        results = []

        def compete(state):
            barrier.wait()
            results.append(
                self.repo.transition_media_asset(
                    "asset-1", "default", ("quarantined",), {"state": state}
                )
            )

        threads = [
            threading.Thread(target=compete, args=(state,))
            for state in ("approved", "rejected")
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(sum(result is not None for result in results), 1)
        self.assertEqual(
            self.repo.get_media_asset("asset-1")["state"],
            next(result["state"] for result in results if result is not None),
        )


class SqliteTransitionTests(ConditionalTransitionContract, unittest.TestCase):
    def make(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        return SqliteRepository(os.path.join(self.tmp.name, "lares.db"))


@unittest.skipUnless(
    os.environ.get("LARES_TEST_POSTGRES_DSN"), "requires LARES_TEST_POSTGRES_DSN"
)
class PostgresTransitionTests(ConditionalTransitionContract, unittest.TestCase):
    def make(self):
        from lares.postgres import PostgresRepository

        return PostgresRepository(os.environ["LARES_TEST_POSTGRES_DSN"])


class ServiceTransitionTests(unittest.TestCase):
    def setUp(self):
        self.app = App(repository=InMemoryRepository())
        self.app.now = lambda: 50.0
        self.app.repo.save_media_asset(dict(ASSET))
        self._principal = set_principal(
            {"sub": "mod-1", "tenant_id": "default", "roles": ["reviewer"]}
        )

    def tearDown(self):
        reset_principal(self._principal)

    def test_a_late_scan_does_not_overwrite_an_approval(self):
        self.app.repo.transition_media_asset(
            "asset-1", "default", ("quarantined",), {"state": "approved"}
        )
        result = self.app.scan_media_asset("asset-1", "default")
        self.assertIn("skipped", result)
        self.assertEqual(self.app.repo.get_media_asset("asset-1")["state"], "approved")

    def test_the_second_review_is_a_conflict_and_writes_nothing(self):
        self.app.review_media("asset-1", {"decision": "approved", "note": "first"})
        with self.assertRaises(Exception) as caught:
            self.app.review_media("asset-1", {"decision": "rejected", "note": "second"})
        self.assertEqual(getattr(caught.exception, "status", None), 409)
        self.assertEqual(len(self.app.repo.list_media_reviews("default")), 1)


if __name__ == "__main__":
    unittest.main()
