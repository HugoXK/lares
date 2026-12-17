"""P07c-1a: the durable half of the shared SSE replay window.

The window is keyed by ``(tenant_id, turn_id, seq)``. This slice stores frames
only — P07c-1b adds the read path that will serve them — so there is no open
marker row, no seq-0 reservation and no "a turn survives its frames" promise to
keep or break (#639 F2). The same contract must hold on both SQL adapters and
the in-memory one, so the assertions are shared, and the payload cap is checked
in bytes on all three (#639 F3/F4).
"""

import json
import os
import tempfile
import unittest

from lares.errors import BadRequest
from lares.repository import (
    MAX_STREAM_FRAME_PAYLOAD,
    InMemoryRepository,
    SqliteRepository,
)

DSN = os.getenv("LARES_TEST_POSTGRES_DSN")


class StreamFrameContract:
    def make_repo(self):
        return InMemoryRepository()

    def setUp(self):
        self.repo = self.make_repo()
        self.addCleanup(self.repo.close)

    def _seed(self, turn="conv-1:1", tenant="default", start=1):
        for offset in range(3):
            seq = start + offset
            self.repo.append_stream_frame(
                tenant, turn, seq, "chunk", {"text": str(seq)}, 10.0
            )

    def test_list_returns_frames_after_a_seq_in_order(self):
        self._seed()
        rows = self.repo.list_stream_frames("default", "conv-1:1", 0)
        self.assertEqual([row["seq"] for row in rows], [1, 2, 3])
        self.assertEqual(rows[2]["payload"], {"text": "3"})
        self.assertEqual(
            [row["seq"] for row in self.repo.list_stream_frames("default", "conv-1:1", 1)],
            [2, 3],
        )

    def test_the_tenant_and_turn_are_part_of_the_key(self):
        self._seed()
        self.assertEqual(self.repo.list_stream_frames("t2", "conv-1:1"), [])
        self.assertEqual(self.repo.list_stream_frames("default", "conv-2:1"), [])

    def test_insert_is_idempotent_on_the_same_seq(self):
        self._seed()
        self.repo.append_stream_frame(
            "default", "conv-1:1", 2, "done", {"ok": True}, 11.0
        )
        rows = self.repo.list_stream_frames("default", "conv-1:1", 0)
        self.assertEqual([row["seq"] for row in rows], [1, 2, 3])
        self.assertEqual(rows[1]["event"], "done")
        self.assertEqual(rows[1]["payload"], {"ok": True})

    def test_paging_from_the_beginning_passes_after_seq_minus_one(self):
        # #625 review F2: seq 0 is a legal frame, not a reserved marker, and
        # ``list_stream_frames`` returns strictly greater seqs — so a reader
        # that wants the whole turn starts at ``after_seq=-1``. The default
        # ``after_seq=0`` is "everything after the first frame", and the tree
        # now says that in one place instead of three.
        self.repo.append_stream_frame(
            "default", "turn-zero", 0, "chunk", {"text": "first"}, 10.0
        )
        self.repo.append_stream_frame(
            "default", "turn-zero", 1, "chunk", {"text": "second"}, 10.0
        )
        self.assertEqual(
            [row["seq"] for row in self.repo.list_stream_frames("default", "turn-zero")],
            [1],
        )
        self.assertEqual(
            [
                row["seq"]
                for row in self.repo.list_stream_frames("default", "turn-zero", -1)
            ],
            [0, 1],
        )

    def test_keep_drops_the_oldest_frames(self):
        self._seed()
        removed = self.repo.prune_stream_frames(
            0.0, tenant_id="default", turn_id="conv-1:1", keep=1
        )
        self.assertEqual(removed, 2)
        rows = self.repo.list_stream_frames("default", "conv-1:1", 0)
        self.assertEqual([row["seq"] for row in rows], [3])

    def test_keep_counts_frames_instead_of_doing_seq_arithmetic(self):
        # #639 F1/F4: seq is opaque and need not be contiguous, so
        # ``MAX(seq) - keep`` drops everything instead of keeping the two
        # newest. The surviving pair must be the largest two seqs, not a
        # computed range.
        for seq in (1, 5, 9):
            self.repo.append_stream_frame(
                "default", "turn-gapped", seq, "chunk", {"text": str(seq)}, 10.0
            )
        removed = self.repo.prune_stream_frames(
            0.0, tenant_id="default", turn_id="turn-gapped", keep=2
        )
        self.assertEqual(removed, 1)
        rows = self.repo.list_stream_frames("default", "turn-gapped", 0)
        self.assertEqual([row["seq"] for row in rows], [5, 9])

    def test_keep_caps_every_turn_when_no_ids_are_given(self):
        # #639 F4: the in-memory adapter applied ``keep`` per group while the
        # SQL one ignored it unless both ids were passed. Same answer now.
        self._seed("conv-1:1")
        self._seed("conv-1:2")
        self._seed("conv-1:1", tenant="t2")
        removed = self.repo.prune_stream_frames(0.0, keep=2)
        self.assertEqual(removed, 3)
        self.assertEqual(
            [row["seq"] for row in self.repo.list_stream_frames("default", "conv-1:1")],
            [2, 3],
        )
        self.assertEqual(
            [row["seq"] for row in self.repo.list_stream_frames("default", "conv-1:2")],
            [2, 3],
        )
        self.assertEqual(
            [row["seq"] for row in self.repo.list_stream_frames("t2", "conv-1:1")],
            [2, 3],
        )

    def test_keep_honours_a_tenant_filter(self):
        self._seed("conv-1:1")
        self._seed("conv-1:1", tenant="t2")
        self.assertEqual(self.repo.prune_stream_frames(0.0, tenant_id="t2", keep=1), 2)
        self.assertEqual(
            len(self.repo.list_stream_frames("t2", "conv-1:1", 0)), 1
        )
        self.assertEqual(
            len(self.repo.list_stream_frames("default", "conv-1:1", 0)), 3
        )

    def test_payload_cap_counts_utf8_bytes_not_characters(self):
        # #639 F3: 90k CJK characters pass a ``len(str)`` check (90,001 code
        # points) but are 270k UTF-8 bytes, past the 256 KiB the changelog
        # promises. Every adapter must refuse the bytes.
        payload = {"text": "\u5b57" * 90_000}
        self.assertGreater(len(json.dumps(payload, ensure_ascii=False)), 0)
        self.assertLess(len(json.dumps(payload, ensure_ascii=False)), MAX_STREAM_FRAME_PAYLOAD)
        with self.assertRaises(BadRequest):
            self.repo.append_stream_frame(
                "default", "conv-1:1", 1, "chunk", payload, 10.0
            )
        self.assertEqual(self.repo.list_stream_frames("default", "conv-1:1"), [])
        self.repo.append_stream_frame(
            "default", "conv-1:1", 1, "chunk", {"text": "\u5b57" * 20_000}, 10.0
        )
        self.assertEqual(len(self.repo.list_stream_frames("default", "conv-1:1")), 1)

    def test_ttl_pruning_removes_old_rows(self):
        self._seed()
        self.assertEqual(self.repo.prune_stream_frames(10.5), 3)
        self.assertEqual(self.repo.list_stream_frames("default", "conv-1:1"), [])

    def test_drop_matches_a_conversation_prefix_and_one_tenant_only(self):
        self._seed("conv-a:1")
        self._seed("conv-b:1")
        self._seed("conv-a:1", tenant="t2")
        self.assertEqual(self.repo.drop_stream_frames("default", "conv-a"), 3)
        self.assertEqual(self.repo.list_stream_frames("default", "conv-a:1"), [])
        self.assertEqual(len(self.repo.list_stream_frames("default", "conv-b:1")), 3)
        self.assertEqual(len(self.repo.list_stream_frames("t2", "conv-a:1")), 3)


class InMemoryStreamFrameTests(StreamFrameContract, unittest.TestCase):
    pass


class SqliteStreamFrameTests(StreamFrameContract, unittest.TestCase):
    def make_repo(self):
        return SqliteRepository(":memory:")

    def test_frames_survive_a_repository_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lares.db")
            first = SqliteRepository(path)
            try:
                first.append_stream_frame(
                    "default", "conv-1:1", 1, "chunk", {"text": "a"}, 10.0
                )
            finally:
                first.close()
            second = SqliteRepository(path)
            self.addCleanup(second.close)
            rows = second.list_stream_frames("default", "conv-1:1")
            self.assertEqual(rows[0]["payload"], {"text": "a"})


@unittest.skipUnless(
    DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres integration tests"
)
class PostgresStreamFrameTests(StreamFrameContract, unittest.TestCase):
    """#639 F1: the Postgres adapter inherits the SQL implementation.

    It must run the same prune/list contract on a real server: the inherited
    method used to read ``self._connection``, which Postgres does not have, so
    every call raised ``AttributeError``. A green in-memory suite could not see
    that.
    """

    def make_repo(self):
        from lares.postgres import PostgresRepository

        repository = PostgresRepository(DSN)
        repository.reset()
        return repository


if __name__ == "__main__":
    unittest.main()
