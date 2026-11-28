import os
import unittest

from test_repository import RepositoryContract

from lares.postgres import upsert_sql

DSN = os.getenv("LARES_TEST_POSTGRES_DSN")


class UpsertSqlTests(unittest.TestCase):
    def test_single_column_conflict(self):
        sql = upsert_sql("characters", ("id", "name"), "id")
        self.assertIn("ON CONFLICT (id)", sql)
        self.assertIn("DO UPDATE SET name = EXCLUDED.name", sql)

    def test_composite_conflict_is_not_double_wrapped(self):
        sql = upsert_sql(
            "blocks",
            ("tenant_id", "user_id", "target_id", "created_at"),
            ("tenant_id", "user_id", "target_id"),
        )
        self.assertIn("ON CONFLICT (tenant_id, user_id, target_id)", sql)
        self.assertNotIn("((", sql)
        self.assertIn("created_at = EXCLUDED.created_at", sql)
        self.assertNotIn("tenant_id = EXCLUDED.tenant_id", sql)

    def test_parenthesized_conflict_string_is_normalized(self):
        sql = upsert_sql("pairs", ("a", "b", "c"), "(a, b)")
        self.assertIn("ON CONFLICT (a, b)", sql)
        self.assertNotIn("((", sql)

    def test_conflict_only_columns_do_nothing(self):
        sql = upsert_sql("pairs", ("a", "b"), ("a", "b"))
        self.assertTrue(sql.endswith("DO NOTHING"))


@unittest.skipUnless(
    DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres integration tests"
)
class PostgresRepositoryTests(RepositoryContract, unittest.TestCase):
    def make_repo(self):
        from lares.postgres import PostgresRepository

        repository = PostgresRepository(DSN)
        repository.reset()
        return repository

    def test_schema_version(self):
        self.assertEqual(self.repo.schema_version(), 7)


if __name__ == "__main__":
    unittest.main()
