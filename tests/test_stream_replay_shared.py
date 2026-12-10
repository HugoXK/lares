"""P07c-1: cross-replica resume over the shared replay window.

Two ``StreamReplay`` instances over one repository model two replicas behind a
load balancer: replica B answers a resume for a turn replica A streamed.
"""

import unittest

from lares.repository import SqliteRepository
from lares.server import StreamReplay

TURN = "conv-1:1"


class SharedReplayTests(unittest.TestCase):
    def setUp(self):
        self.repo = SqliteRepository(":memory:")
        self.addCleanup(self.repo.close)

    def replay(self, **kwargs):
        return StreamReplay(store=self.repo, **kwargs)

    def seed(self, replay, turn_id=TURN):
        replay.open("default", turn_id)
        replay.append("default", turn_id, "meta", {"turn": 1})
        replay.append("default", turn_id, "chunk", {"text": "hello"})
        replay.append("default", turn_id, "done", {})

    def test_a_second_replica_replays_the_same_frames(self):
        self.seed(self.replay())
        window = self.replay().resume("default", TURN, 0)
        self.assertEqual(window["status"], "frames")
        self.assertEqual(window["last_seq"], 3)
        self.assertEqual(
            [(seq, event) for seq, event, _ in window["frames"]],
            [(1, "meta"), (2, "chunk"), (3, "done")],
        )
        self.assertEqual(window["frames"][1][2], {"text": "hello"})

    def test_a_mid_stream_resume_skips_the_delivered_prefix(self):
        self.seed(self.replay())
        window = self.replay().resume("default", TURN, 1)
        self.assertEqual(
            [(seq, event) for seq, event, _ in window["frames"]],
            [(2, "chunk"), (3, "done")],
        )

    def test_a_trimmed_head_is_reported_as_an_evicted_gap(self):
        self.seed(self.replay(max_frames=2))
        window = self.replay(max_frames=2).resume("default", TURN, 0)
        self.assertEqual(window, {"status": "evicted", "last_seq": 3})

    def test_unknown_turn_and_tenant_are_not_invented(self):
        self.seed(self.replay())
        self.assertEqual(self.replay().resume("default", "ghost:1", 0)["status"],
                         "unknown")
        self.assertEqual(self.replay().resume("t2", TURN, 0)["status"], "unknown")

    def test_ttl_expiry_turns_an_old_turn_unknown(self):
        clock = [1_000.0]
        writer = self.replay(ttl=10, clock=lambda: clock[0])
        self.seed(writer)
        clock[0] += 100
        writer.open("default", "conv-2:1")
        writer.append("default", "conv-2:1", "meta", {})
        self.assertEqual(self.replay().resume("default", TURN, 0)["status"],
                         "unknown")

    def test_drop_removes_the_shared_rows_too(self):
        writer = self.replay()
        self.seed(writer)
        self.assertEqual(writer.drop("default", "conv-1"), 1)
        self.assertEqual(self.repo.list_stream_frames("default", TURN), [])
        self.assertEqual(self.replay().resume("default", TURN, 0)["status"],
                         "unknown")


if __name__ == "__main__":
    unittest.main()
