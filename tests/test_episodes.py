"""P12a: deterministic boundaries; P12b: cited summaries with staleness (#14)."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from lares import cli
from lares.episodes import (
    DEFAULT_GAP_SECONDS,
    build_episode_rows,
    episode_for_turn,
    episode_id,
    episode_summary_stale,
    episodes_enabled,
    segment_turns,
    summarize_episode,
)
from lares.errors import BadRequest
from lares.repository import InMemoryRepository, SqliteRepository

BASE = 1_700_000_000.0
HOUR = 3600.0


def message(message_id, turn, role, text, created_at):
    return {
        "id": message_id,
        "conversation_id": "conv_episodes",
        "role": role,
        "text": text,
        "turn": turn,
        "engine": "reference",
        "created_at": created_at,
        "meta": {},
    }


def fixture_200():
    """A 200-turn conversation with one time gap, one transition, and caps."""

    turns = []
    for number in range(1, 201):
        at = BASE + number * 60.0
        if number >= 81:
            at += 7 * HOUR  # a night between turn 80 and 81
        role = "user" if number % 2 else "assistant"
        text = "I like tea." if role == "user" else "Noted."
        if number == 121:
            text = "By the way, I moved to Berlin."
        turns.append(
            message(f"m{number}", number, role, text, at)
        )
    return turns


GOLDEN_200 = [
    (0, 1, 40, "conversation_start"),
    (1, 41, 80, "max_turns"),
    (2, 81, 120, "time_gap"),
    (3, 121, 160, "topic_shift"),
    (4, 161, 200, "max_turns"),
]


class SegmentationTests(unittest.TestCase):
    def test_same_fixture_always_yields_the_same_boundaries(self):
        turns = fixture_200()
        first = segment_turns(turns)
        second = segment_turns(list(reversed(list(reversed(turns)))))
        self.assertEqual(first, second)
        self.assertEqual(
            [
                (row["ordinal"], row["turn_start"], row["turn_end"],
                 row["boundary_reason"])
                for row in first
            ],
            GOLDEN_200,
        )

    def test_time_gap_starts_a_new_episode(self):
        turns = [
            message("a", 1, "user", "I like tea.", BASE),
            message("b", 2, "assistant", "Noted.", BASE + 60),
            message("c", 3, "user", "The kettle broke.", BASE + 60 + DEFAULT_GAP_SECONDS),
        ]
        rows = segment_turns(turns)
        self.assertEqual([row["turn_start"] for row in rows], [1, 3])
        self.assertEqual(rows[1]["boundary_reason"], "time_gap")

    def test_explicit_transition_starts_a_new_episode(self):
        turns = [
            message("a", 1, "user", "I like tea.", BASE),
            message("b", 2, "user", "By the way, I moved to Berlin.", BASE + 60),
        ]
        rows = segment_turns(turns)
        self.assertEqual(rows[-1]["boundary_reason"], "topic_shift")
        self.assertEqual(rows[-1]["turn_start"], 2)

    def test_cjk_transition_phrase_is_recognised(self):
        turns = [
            message("a", 1, "user", "我喜欢茶。", BASE),
            message("b", 2, "user", "换个话题，我搬到柏林了。", BASE + 60),
        ]
        self.assertEqual(segment_turns(turns)[-1]["boundary_reason"], "topic_shift")

    def test_topic_drift_starts_a_new_episode(self):
        turns = [
            message("a", 1, "user", "I like tea and coffee.", BASE),
            message("b", 2, "user", "My cat sleeps on the sofa.", BASE + 60),
            message("c", 3, "user", "The quarterly invoice is overdue.", BASE + 120),
            message("d", 4, "user", "量子计算机需要低温环境。", BASE + 180),
        ]
        rows = segment_turns(turns)
        self.assertGreaterEqual(len(rows), 2)
        self.assertEqual(
            [row["boundary_reason"] for row in rows[1:]], ["topic_shift"] * (len(rows) - 1)
        )

    def test_max_length_caps_an_episode(self):
        turns = [
            message(f"m{n}", n, "user", "I like tea.", BASE + n * 60)
            for n in range(1, 9)
        ]
        rows = segment_turns(turns, max_turns=3)
        self.assertEqual(
            [(row["turn_start"], row["turn_end"], row["boundary_reason"]) for row in rows],
            [(1, 3, "conversation_start"), (4, 6, "max_turns"), (7, 8, "max_turns")],
        )

    def test_zero_max_turns_is_refused(self):
        with self.assertRaises(ValueError):
            segment_turns([message("a", 1, "user", "Hello there.", BASE)], max_turns=0)

    def test_episode_ids_are_deterministic(self):
        self.assertEqual(episode_id("conv", 3), episode_id("conv", 3))
        self.assertNotEqual(episode_id("conv", 3), episode_id("conv", 4))
        self.assertNotEqual(episode_id("conv", 3), episode_id("other", 3))
        self.assertNotEqual(
            episode_id("conv", 3, tenant_id="alpha"),
            episode_id("conv", 3, tenant_id="beta"),
        )

    def test_disabled_storage_is_explicit(self):
        self.assertTrue(episodes_enabled({}))
        self.assertFalse(episodes_enabled({"LARES_EPISODES": "0"}))
        self.assertFalse(episodes_enabled({"LARES_EPISODES": "false"}))
        self.assertTrue(episodes_enabled({"LARES_EPISODES": "1"}))

    def test_episode_for_turn_returns_exactly_one_range(self):
        turns = fixture_200()
        rows = build_episode_rows("conv_episodes", turns)
        matches = [row for row in rows if row["turn_start"] <= 77 <= row["turn_end"]]
        self.assertEqual(len(matches), 1)
        self.assertEqual(episode_for_turn(rows, 77)["ordinal"], 1)
        self.assertIsNone(episode_for_turn(rows, 999))


class EpisodeStoreTests(unittest.TestCase):
    def adapters(self):
        yield "inmemory", InMemoryRepository()
        sqlite = SqliteRepository(":memory:")
        try:
            yield "sqlite", sqlite
        finally:
            sqlite.close()

    def test_roundtrip_and_tenant_isolation(self):
        rows = build_episode_rows(
            "conv_episodes", fixture_200()[:5], tenant_id="alpha"
        )
        other = build_episode_rows(
            "conv_episodes", fixture_200()[:5], tenant_id="beta"
        )
        for name, repo in self.adapters():
            with self.subTest(adapter=name):
                for row in rows + other:
                    repo.save_episode(row)
                alpha = repo.list_episodes("conv_episodes", "alpha")
                self.assertEqual(len(alpha), 1)
                self.assertEqual(alpha[0]["tenant_id"], "alpha")
                self.assertEqual(
                    len(repo.list_episodes("conv_episodes", "beta")), 1
                )
                self.assertEqual(
                    repo.get_episode(alpha[0]["id"])["boundary_reason"],
                    "conversation_start",
                )
                # Deleting one tenant's episodes must not touch the other's.
                self.assertEqual(repo.delete_episodes("conv_episodes", "alpha"), 1)
                self.assertEqual(repo.list_episodes("conv_episodes", "alpha"), [])
                self.assertEqual(
                    len(repo.list_episodes("conv_episodes", "beta")), 1
                )

    def test_bad_episode_is_refused(self):
        repo = InMemoryRepository()
        with self.assertRaises(BadRequest):
            repo.save_episode(
                {
                    "conversation_id": "c",
                    "ordinal": 0,
                    "turn_start": 5,
                    "turn_end": 4,
                    "started_at": BASE,
                    "ended_at": BASE,
                    "boundary_reason": "conversation_start",
                }
            )
        with self.assertRaises(BadRequest):
            repo.save_episode(
                {
                    "conversation_id": "c",
                    "ordinal": 0,
                    "turn_start": 1,
                    "turn_end": 2,
                    "started_at": BASE,
                    "ended_at": BASE,
                    "boundary_reason": "because",
                }
            )

    def test_relics_resolve_to_exactly_one_episode(self):
        repo = InMemoryRepository()
        rows = build_episode_rows("conv_episodes", fixture_200())
        for row in rows:
            repo.save_episode(row)
        linked = []
        for number in (5, 45, 85, 125, 165):
            memory = {"id": f"mem{number}"}
            episode = episode_for_turn(rows, number)
            repo.link_episode_memory(episode["id"], memory["id"])
            linked.append((memory["id"], episode["id"]))
        seen = {}
        for episode in rows:
            for memory_id in repo.list_episode_memories(episode["id"]):
                self.assertNotIn(memory_id, seen)
                seen[memory_id] = episode["id"]
        self.assertEqual(
            seen, {memory_id: episode for memory_id, episode in linked}
        )

    def test_episode_meta_round_trips_as_a_mapping(self):
        """Both adapters hand back ``meta`` decoded, so a summary can live there."""

        for name, repo in self.adapters():
            with self.subTest(adapter=name):
                row = build_episode_rows("conv_meta", fixture_200()[:2])[0]
                row["meta"] = {"summary": "[turn 1] hi", "summary_source": {
                    "turns": [1], "relic_ids": ["m1"], "dropped": 0}}
                repo.save_episode(row)
                stored = repo.list_episodes("conv_meta", "default")[0]
                self.assertEqual(stored["meta"]["summary_source"]["turns"], [1])
                self.assertEqual(
                    repo.get_episode(row["id"])["meta"]["summary"], "[turn 1] hi"
                )


def make_chat_app(clock=None, repo=None):
    """A character and conversation, without importing the test_app module."""

    from lares.service import App

    app = App(repository=repo or InMemoryRepository(), clock=clock or (lambda: BASE))
    character = app.create_character(
        {
            "name": "Aurelia",
            "description": "A quiet archivist who keeps the household's stories.",
            "personality": "Warm, observant, a little wry.",
            "system_prompt": "You are Aurelia. Stay in character.",
            "greeting": "You're back.",
            "canon": ["Aurelia keeps the household ledger."],
        }
    )
    conversation = app.create_conversation({"character_id": character["id"]})
    return app, character, conversation


class EpisodeServiceTests(unittest.TestCase):
    def make_app(self, repo=None, clock=None):
        from lares.service import App

        return App(
            repository=repo or InMemoryRepository(),
            clock=clock or (lambda: BASE),
        )

    def seed(self, repo, count=6):
        for number in range(1, count + 1):
            repo.append_message(
                message(
                    f"m{number}",
                    number,
                    "user" if number % 2 else "assistant",
                    "I like tea.",
                    BASE + number * 60,
                )
            )

    def test_rebuild_is_idempotent_and_relinks_relics(self):
        repo = InMemoryRepository()
        self.seed(repo)
        from lares.memory import new_memory

        relic = new_memory(
            "preference", "I like tea.", created_at=BASE + 60, source_id="m1"
        )
        relic.meta["character_id"] = "lar_test"
        repo.save_memory(relic)
        app = self.make_app(repo)
        first = app.rebuild_episodes(
            "conv_episodes", character_id="lar_test"
        )
        second = app.rebuild_episodes(
            "conv_episodes", character_id="lar_test"
        )
        self.assertEqual(
            [row["id"] for row in first["episodes"]],
            [row["id"] for row in second["episodes"]],
        )
        self.assertEqual(first["linked"], 1)
        self.assertEqual(second["linked"], 1)
        self.assertEqual(len(repo.list_episodes("conv_episodes", "default")), 1)

    def test_chat_turn_links_the_written_relic(self):
        app, character, conversation = make_chat_app()
        app.post_message(conversation["id"], {"text": "I like tea."})
        episodes = app.repo.list_episodes(conversation["id"], "default")
        self.assertEqual(len(episodes), 1)
        self.assertEqual(len(app.repo.list_episode_memories(episodes[0]["id"])), 1)

    def test_two_turns_in_one_episode_keep_both_links(self):
        app, character, conversation = make_chat_app()
        app.post_message(conversation["id"], {"text": "I like tea."})
        app.post_message(conversation["id"], {"text": "I like coffee too."})
        episodes = app.repo.list_episodes(conversation["id"], "default")
        self.assertEqual(len(episodes), 1)
        links = app.repo.list_episode_memories(episodes[0]["id"])
        self.assertEqual(len(links), 2)

    def test_disabled_storage_writes_no_episodes(self):
        app, character, conversation = make_chat_app()
        with patch.dict(os.environ, {"LARES_EPISODES": "0"}, clear=False):
            app.post_message(conversation["id"], {"text": "I like tea."})
        self.assertEqual(app.repo.list_episodes(conversation["id"]), [])

    def test_unset_env_keeps_retrieval_output_identical(self):
        from lares.memory import new_memory

        def run(env):
            app, character, conversation = make_chat_app(clock=lambda: BASE)
            repo = app.repo
            memory = new_memory(
                "preference",
                "The keeper likes tea.",
                created_at=BASE - 60,
                importance=0.9,
                meta={"character_id": character["id"], "user_id": "keeper"},
            )
            repo.save_memory(memory)
            with patch.dict(os.environ, env, clear=False):
                result = app.post_message(
                    conversation["id"], {"text": "Do I like tea?"}
                )
            return [row["text"] for row in result["memories_used"]], result["reply"]

        default_used, default_reply = run({})
        disabled_used, disabled_reply = run({"LARES_EPISODES": "0"})
        self.assertEqual(default_used, disabled_used)
        self.assertEqual(default_reply, disabled_reply)


class EpisodeSummaryTests(unittest.TestCase):
    """P12b: extractive summaries, cited per line, stale when a relic changes."""

    def episode(self, turns=None):
        return build_episode_rows("conv_episodes", turns or fixture_200()[:3])[0]

    def test_every_summary_line_quotes_its_turn_verbatim(self):
        app, character, conversation = make_chat_app()
        for text in ("I like tea.", "My sister is called Ada."):
            app.post_message(conversation["id"], {"text": text})
        rows = app.episode_summaries(conversation["id"])
        summary = rows[0]["summary"]
        messages = app.repo.list_messages(conversation["id"])
        by_turn = {row["turn"]: [m["text"] for m in messages if m["turn"] == row["turn"]]
                   for row in messages}
        self.assertEqual(len(summary["text"].splitlines()), len(summary["turns"]))
        for line, turn in zip(summary["text"].splitlines(), summary["turns"]):
            prefix = f"[turn {turn}] "
            self.assertTrue(line.startswith(prefix), line)
            self.assertTrue(
                any(line[len(prefix):] in text for text in by_turn[turn]), line
            )

    def test_a_summary_spends_whole_lines_only_and_records_what_it_dropped(self):
        from lares.memory import new_memory, tokens

        relics = [new_memory("event", "The keeper likes tea.", source_turn=n,
                             source_id=f"m{n}") for n in range(1, 21)]
        summary = summarize_episode(self.episode(), relics, max_tokens=11)
        self.assertLessEqual(len(tokens(summary["summary"])), 11)
        self.assertEqual(summary["summary_tokens"], len(tokens(summary["summary"])))
        self.assertGreaterEqual(summary["summary_source"]["dropped"], 18)
        for line in summary["summary"].splitlines():
            self.assertTrue(line.endswith("The keeper likes tea."), line)

    def test_a_generator_argument_hashes_the_same_as_a_list(self):
        from lares.memory import new_memory

        relics = [
            new_memory("preference", "The keeper likes tea.", source_turn=1, source_id="m1"),
            new_memory("event", "The kettle broke.", source_turn=3, source_id="m3"),
        ]
        listed = summarize_episode(self.episode(), relics)
        generated = summarize_episode(self.episode(), (relic for relic in relics))
        self.assertEqual(generated["summary_hash"], listed["summary_hash"])
        self.assertEqual(generated["summary"], listed["summary"])

    def test_the_hash_changes_when_a_linked_relic_is_superseded(self):
        from lares.memory import new_memory

        relics = [
            new_memory(
                "preference", "The keeper likes tea.", source_turn=1, source_id="m1"
            )
        ]
        stored = {"meta": summarize_episode(self.episode(), relics)}
        self.assertFalse(episode_summary_stale(stored, relics))
        relics[0].status = "superseded"
        self.assertTrue(episode_summary_stale(stored, relics))

    def test_correcting_a_relic_hides_the_summary_until_rebuild(self):
        app, character, conversation = make_chat_app()
        app.post_message(conversation["id"], {"text": "I like tea."})
        rows = app.episode_summaries(conversation["id"])
        self.assertEqual(len(rows), 1)
        self.assertIn("[turn 1] ", rows[0]["summary"]["text"])
        self.assertFalse(rows[0]["stale"])

        memory_id = app.repo.list_episode_memories(rows[0]["id"])[0]
        app.correct_memory(memory_id, {"text": "I prefer coffee."})
        stale = app.episode_summaries(conversation["id"])[0]
        self.assertTrue(stale["stale"])
        self.assertIsNone(stale["summary"])

        app.rebuild_episodes(conversation["id"], character_id=character["id"])
        rebuilt = app.episode_summaries(conversation["id"])[0]
        self.assertFalse(rebuilt["stale"])
        self.assertIn("coffee", rebuilt["summary"]["text"])

    def test_rebuilding_an_unchanged_episode_does_not_rewrite_the_summary(self):
        app, character, conversation = make_chat_app()
        app.post_message(conversation["id"], {"text": "I like tea."})
        with patch.object(
            app.repo, "save_episode", wraps=app.repo.save_episode
        ) as save:
            app.rebuild_episodes(conversation["id"], character_id=character["id"])
        self.assertEqual(save.call_count, 0)

    def test_disabled_storage_writes_no_summary(self):
        app, character, conversation = make_chat_app()
        with patch.dict(os.environ, {"LARES_EPISODES": "0"}, clear=False):
            app.post_message(conversation["id"], {"text": "I like tea."})
        self.assertEqual(app.repo.list_episodes(conversation["id"]), [])
        self.assertEqual(app.episode_summaries(conversation["id"]), [])


class EpisodeCliTests(unittest.TestCase):
    def test_rebuild_and_list_read_back_from_the_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            database = os.path.join(tmp, "lares.db")
            url = "sqlite:///" + database
            repo = SqliteRepository(database)
            for number in range(1, 5):
                repo.append_message(
                    message(
                        f"m{number}",
                        number,
                        "user" if number % 2 else "assistant",
                        "I like tea.",
                        BASE + number * 60,
                    )
                )
            repo.close()

            out = io.StringIO()
            with patch.dict(
                os.environ, {"LARES_DATABASE_URL": url}, clear=False
            ), contextlib.redirect_stdout(out):
                code = cli.main(
                    ["episodes", "rebuild", "--conversation", "conv_episodes",
                     "--character", "lar_cli", "--json"]
                )
            self.assertEqual(code, 0)
            rows = json.loads(out.getvalue())
            self.assertEqual((rows[0]["turn_start"], rows[0]["turn_end"]), (1, 4))

            listed = io.StringIO()
            with patch.dict(
                os.environ, {"LARES_DATABASE_URL": url}, clear=False
            ), contextlib.redirect_stdout(listed):
                code = cli.main(
                    ["episodes", "list", "--conversation", "conv_episodes"]
                )
            self.assertEqual(code, 0)
            self.assertIn("turns 1-4", listed.getvalue())

    def test_list_reports_the_summary_and_whether_it_is_stale(self):
        from lares.memory import new_memory

        with tempfile.TemporaryDirectory() as tmp:
            database = os.path.join(tmp, "lares.db")
            url = "sqlite:///" + database
            repo = SqliteRepository(database)
            for number in range(1, 4):
                repo.append_message(
                    message(
                        f"m{number}",
                        number,
                        "user" if number % 2 else "assistant",
                        "I like tea.",
                        BASE + number * 60,
                    )
                )
            relic = new_memory(
                "preference",
                "The keeper likes tea.",
                created_at=BASE + 60,
                source_id="m1",
                source_turn=1,
                meta={"character_id": "lar_cli", "user_id": "keeper"},
            )
            repo.save_memory(relic)
            repo.close()

            rebuilt = io.StringIO()
            with patch.dict(
                os.environ, {"LARES_DATABASE_URL": url}, clear=False
            ), contextlib.redirect_stdout(rebuilt):
                code = cli.main(
                    ["episodes", "rebuild", "--conversation", "conv_episodes",
                     "--character", "lar_cli", "--json"]
                )
            self.assertEqual(code, 0)
            rows = json.loads(rebuilt.getvalue())
            self.assertIn("[turn 1] The keeper likes tea.", rows[0]["meta"]["summary"])

            listed = io.StringIO()
            with patch.dict(
                os.environ, {"LARES_DATABASE_URL": url}, clear=False
            ), contextlib.redirect_stdout(listed):
                code = cli.main(
                    ["episodes", "list", "--conversation", "conv_episodes",
                     "--json"]
                )
            self.assertEqual(code, 0)
            listed_rows = json.loads(listed.getvalue())
            self.assertEqual(listed_rows[0]["summary"]["turns"], [1])
            self.assertFalse(listed_rows[0]["stale"])
            self.assertIn("[turn 1] ", listed_rows[0]["summary"]["text"])

            repo = SqliteRepository(database)
            relic = repo.list_memories("lar_cli", "main", include_all=True)[0]
            relic.status = "superseded"
            repo.save_memory(relic)
            repo.close()
            stale = io.StringIO()
            with patch.dict(
                os.environ, {"LARES_DATABASE_URL": url}, clear=False
            ), contextlib.redirect_stdout(stale):
                code = cli.main(
                    ["episodes", "list", "--conversation", "conv_episodes"]
                )
            self.assertEqual(code, 0)
            self.assertIn("stale:", stale.getvalue())
            self.assertNotIn("The keeper likes tea.", stale.getvalue())


if __name__ == "__main__":
    unittest.main()
