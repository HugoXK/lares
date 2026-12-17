"""P07c-1: cross-replica resume over the shared replay window.

Two ``StreamReplay`` instances over one repository model two replicas behind a
load balancer: replica B answers a resume for a turn replica A streamed.

``PostgresTwoProcessReplayTests`` runs that acceptance across OS process
boundaries and a real Postgres, so the shared table is the only channel
between the writer and the resuming replica.
"""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

from lares.repository import SqliteRepository
from lares.server import StreamReplay

TURN = "conv-1:1"
DSN = os.getenv("LARES_TEST_POSTGRES_DSN")
ROOT = Path(__file__).resolve().parents[1]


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


POSTGRES_REPLAY_WORKER = r"""
import json
import sys

from lares.postgres import PostgresRepository
from lares.server import StreamReplay

dsn, raw = sys.argv[1], sys.argv[2]
config = json.loads(raw)
repo = PostgresRepository(dsn)
kwargs = {}
for key in ("max_frames", "max_turns", "ttl"):
    if key in config:
        kwargs[key] = config[key]
if "clock" in config:
    now = float(config["clock"])
    kwargs["clock"] = lambda: now
replay = StreamReplay(store=repo, **kwargs)

def seed(turn, tenant="default"):
    replay.open(tenant, turn)
    replay.append(tenant, turn, "meta", {"turn": 1})
    replay.append(tenant, turn, "chunk", {"text": "hello"})
    replay.append(tenant, turn, "done", {})

try:
    command = config["command"]
    if command == "seed":
        seed(config["turn"], config.get("tenant", "default"))
        result = {"ok": True}
    elif command == "resume":
        result = replay.resume(
            config["tenant"], config["turn"], int(config.get("after_seq", 0))
        )
    elif command == "open":
        replay.open(config["tenant"], config["turn"])
        replay.append(config["tenant"], config["turn"], "meta", {})
        result = {"ok": True}
    elif command == "drop":
        result = {
            "removed": replay.drop(config["tenant"], config["conversation"]),
        }
    else:
        raise SystemExit("unknown command: " + command)
finally:
    repo.close()
print(json.dumps(result))
"""


@unittest.skipUnless(
    DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres integration tests"
)
class PostgresTwoProcessReplayTests(unittest.TestCase):
    """The shared replay contract across two OS processes and a real Postgres.

    P07c-1 shipped its shared-window tests against ``SqliteRepository`` only.
    The card's Done-when asks for two server processes against one Postgres:
    each worker below is a separate interpreter with its own empty in-process
    window, so a resume that succeeds has come from the shared rows.
    """

    def setUp(self):
        from lares.postgres import PostgresRepository

        repo = PostgresRepository(DSN)
        try:
            repo.reset()
        finally:
            repo.close()

    def run_worker(self, **config):
        done = subprocess.run(
            [
                sys.executable,
                "-c",
                POSTGRES_REPLAY_WORKER,
                DSN,
                json.dumps(config),
            ],
            cwd=str(ROOT),
            env=dict(os.environ, PYTHONPATH=str(ROOT)),
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout.strip().splitlines()[-1])

    def seed(self, **overrides):
        config = {"command": "seed", "tenant": "default", "turn": TURN}
        config.update(overrides)
        return self.run_worker(**config)

    def resume(self, **overrides):
        config = {
            "command": "resume",
            "tenant": "default",
            "turn": TURN,
            "after_seq": 0,
        }
        config.update(overrides)
        return self.run_worker(**config)

    def test_a_second_process_replays_the_same_frames(self):
        self.seed()
        window = self.resume()
        self.assertEqual(window["status"], "frames")
        self.assertEqual(window["last_seq"], 3)
        self.assertEqual(
            [(seq, event) for seq, event, _ in window["frames"]],
            [(1, "meta"), (2, "chunk"), (3, "done")],
        )
        self.assertEqual(window["frames"][1][2], {"text": "hello"})
        self.assertEqual(
            "".join(frame[2].get("text", "") for frame in window["frames"]),
            "hello",
        )

    def test_a_second_process_mid_stream_resume_skips_delivered_prefix(self):
        self.seed()
        window = self.resume(after_seq=1)
        self.assertEqual(
            [(seq, event) for seq, event, _ in window["frames"]],
            [(2, "chunk"), (3, "done")],
        )

    def test_a_second_process_reports_a_trimmed_head_as_evicted(self):
        self.seed(max_frames=2)
        self.assertEqual(
            self.resume(max_frames=2),
            {"status": "evicted", "last_seq": 3},
        )

    def test_a_second_process_does_not_invent_unknown_turn_or_tenant(self):
        self.seed()
        self.assertEqual(self.resume(turn="ghost:1")["status"], "unknown")
        self.assertEqual(self.resume(tenant="t2")["status"], "unknown")

    def test_a_second_process_sees_ttl_expiry_as_unknown(self):
        self.seed(ttl=10, clock=1000.0)
        self.run_worker(
            command="open",
            tenant="default",
            turn="conv-2:1",
            ttl=10,
            clock=1100.0,
        )
        self.assertEqual(self.resume()["status"], "unknown")

    def test_a_second_process_drop_removes_shared_rows(self):
        self.seed()
        self.run_worker(
            command="drop", tenant="default", conversation="conv-1"
        )
        self.assertEqual(self.resume()["status"], "unknown")
