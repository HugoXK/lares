"""Contract tests for the ``proactive_prefs`` persistence face (#38 / P35a-2).

One body runs against every adapter: a row is keyed by ``(tenant_id, user_id)``,
saving is an upsert, values are validated before they are written, and the DSAR
erase removes and counts the row. Postgres runs only with
``LARES_TEST_POSTGRES_DSN``, like the other shared contract tests.
"""

import os
import shutil
import tempfile
import unittest

from lares.errors import BadRequest
from lares.repository import InMemoryRepository, SqliteRepository

DSN = os.environ.get("LARES_TEST_POSTGRES_DSN")


def prefs(**overrides):
    record = {
        "user_id": "u1",
        "tenant_id": "acme",
        "fatigue": 0.25,
        "fatigue_updated_at": 1000.0,
        "mute_until": None,
        "snooze_until": None,
        "last_feedback": None,
    }
    record.update(overrides)
    return record


class PrefsContract:
    def make_repo(self):
        raise NotImplementedError

    def setUp(self):
        self.repo = self.make_repo()
        self.addCleanup(self.repo.close)

    def test_missing_row_is_none(self):
        self.assertIsNone(
            self.repo.get_proactive_prefs(tenant_id="acme", user_id="ghost")
        )

    def test_round_trip(self):
        self.repo.save_proactive_prefs(prefs())
        got = self.repo.get_proactive_prefs(tenant_id="acme", user_id="u1")
        self.assertEqual(got["tenant_id"], "acme")
        self.assertEqual(got["fatigue"], 0.25)
        self.assertEqual(got["fatigue_updated_at"], 1000.0)
        self.assertIsNone(got["mute_until"])

    def test_save_is_an_upsert(self):
        self.repo.save_proactive_prefs(prefs())
        self.repo.save_proactive_prefs(
            prefs(fatigue=0.75, mute_until=1200.0, last_feedback="mute")
        )
        got = self.repo.get_proactive_prefs(tenant_id="acme", user_id="u1")
        self.assertEqual(got["fatigue"], 0.75)
        self.assertEqual(got["mute_until"], 1200.0)
        self.assertEqual(got["last_feedback"], "mute")

    def test_tenant_isolation(self):
        self.repo.save_proactive_prefs(prefs())
        self.repo.save_proactive_prefs(prefs(tenant_id="other", fatigue=0.9))
        self.assertEqual(
            self.repo.get_proactive_prefs(
                tenant_id="acme", user_id="u1"
            )["fatigue"],
            0.25,
        )
        self.assertEqual(
            self.repo.get_proactive_prefs(
                tenant_id="other", user_id="u1"
            )["fatigue"],
            0.9,
        )

    def test_values_are_validated(self):
        for bad in (-0.1, 1.01, True, "high"):
            with self.assertRaises(BadRequest):
                self.repo.save_proactive_prefs(prefs(fatigue=bad))
        with self.assertRaises(BadRequest):
            self.repo.save_proactive_prefs(prefs(last_feedback="angry"))
        with self.assertRaises(BadRequest):
            self.repo.save_proactive_prefs(prefs(user_id=""))
        for value in ("dismiss", "mute", "report", None):
            saved = self.repo.save_proactive_prefs(prefs(last_feedback=value))
            self.assertEqual(saved["last_feedback"], value)

    def test_erase_removes_and_counts(self):
        self.repo.save_proactive_prefs(prefs())
        erased = self.repo.hard_delete_user_data("u1")
        self.assertEqual(erased.get("proactive_prefs"), 1)
        self.assertIsNone(
            self.repo.get_proactive_prefs(tenant_id="acme", user_id="u1")
        )


class InMemoryPrefsTests(PrefsContract, unittest.TestCase):
    def make_repo(self):
        return InMemoryRepository()


class SqlitePrefsTests(PrefsContract, unittest.TestCase):
    def make_repo(self):
        directory = tempfile.mkdtemp(prefix="lares-prefs-")
        self.addCleanup(shutil.rmtree, directory, True)
        return SqliteRepository(os.path.join(directory, "lares.db"))


@unittest.skipUnless(DSN, "LARES_TEST_POSTGRES_DSN not set")
class PostgresPrefsTests(PrefsContract, unittest.TestCase):
    def make_repo(self):
        from lares.postgres import PostgresRepository

        return PostgresRepository(DSN)


if __name__ == "__main__":
    unittest.main()
