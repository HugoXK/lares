"""The service read path for shared ``user_profile`` relics (#463).

``#462`` stored the grant; these tests drive the path a caller actually uses,
``App.retrieve``, so a live share is visible to the character it names and to
nobody else. The repository contract already asserts the admission rules on the
adapters; this module asserts that the service derives and passes the set at all.
"""

import unittest

from lares.app import ApiError, App
from lares.auth import reset_principal, set_principal
from lares.memory import new_memory

PROFILE_ID = "mem_service_profile"
PROFILE_TEXT = "the user lives in Berlin"


class SharedProfileReadTests(unittest.TestCase):
    def setUp(self):
        self._principal = set_principal({"tenant_id": "default"})
        self.app = App()
        self.grantee = self.app.create_character({"name": "Bea"})
        self.other = self.app.create_character({"name": "Cy"})
        self.tenant = "default"
        self._seed_profile()

    def tearDown(self):
        reset_principal(self._principal)

    def _seed_profile(self):
        author = "lar_profile_service"
        self.app.repo.save_character(
            {
                "id": author,
                "name": "Profile Author",
                "card": {"name": "Profile Author"},
                "created_at": 1.0,
                "tenant_id": self.tenant,
            }
        )
        self.app.repo.save_memory(
            new_memory(
                "fact",
                PROFILE_TEXT,
                id=PROFILE_ID,
                created_at=1.0,
                meta={
                    "scope": "user_profile",
                    "user_id": "u1",
                    "character_id": author,
                },
            )
        )

    def _grant(self, grantee_id=None, **overrides):
        fields = dict(
            tenant_id=self.tenant,
            memory_id=PROFILE_ID,
            grantee_kind="character",
            grantee_id=grantee_id or self.grantee["id"],
            granted_by="u1",
        )
        fields.update(overrides)
        self.app.repo.grant_share(**fields)
        return fields

    def _revoke(self, fields):
        self.app.repo.revoke_share(
            tenant_id=fields["tenant_id"],
            memory_id=fields["memory_id"],
            grantee_kind=fields["grantee_kind"],
            grantee_id=fields["grantee_id"],
        )

    def _ids(self, character_id):
        payload = self.app.retrieve(
            {"character_id": character_id, "query": "Berlin"}
        )
        return [item["id"] for item in payload["items"]]

    def test_the_named_character_reads_the_shared_profile(self):
        self._grant()
        payload = self.app.retrieve(
            {"character_id": self.grantee["id"], "query": "Berlin"}
        )
        self.assertEqual([item["id"] for item in payload["items"]], [PROFILE_ID])
        self.assertEqual(payload["items"][0]["scope"], "user_profile")

    def test_a_different_character_reads_nothing(self):
        self._grant()
        self.assertEqual(self._ids(self.other["id"]), [])

    def test_no_share_reads_nothing(self):
        self.assertEqual(self._ids(self.grantee["id"]), [])

    def test_revoking_the_share_hides_it_on_the_next_read(self):
        fields = self._grant()
        self.assertEqual(self._ids(self.grantee["id"]), [PROFILE_ID])
        self._revoke(fields)
        self.assertEqual(self._ids(self.grantee["id"]), [])

    def test_a_share_to_a_user_is_not_a_share_to_the_character(self):
        self._grant(grantee_kind="user")
        self.assertEqual(self._ids(self.grantee["id"]), [])

    def test_another_tenant_cannot_read_the_character_at_all(self):
        self._grant()
        token = set_principal({"tenant_id": "other"})
        try:
            with self.assertRaises(ApiError):
                self._ids(self.grantee["id"])
        finally:
            reset_principal(token)


if __name__ == "__main__":
    unittest.main()
