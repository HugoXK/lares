import os
import unittest

from test_repository import RepositoryContract

DSN = os.getenv("LARES_TEST_POSTGRES_DSN")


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
