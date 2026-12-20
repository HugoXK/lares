import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from lares import cli, lore


class FakeRepository:
    def __init__(self, characters=None, entries=None):
        self.characters = characters or {}
        self.entries = entries or {}
        self.saved = []
        self.closed = False

    def get_character(self, character_id, tenant_id=None):
        return self.characters.get(character_id)

    def list_lore_entries(self, character_id):
        return list(self.entries.get(character_id, []))

    def save_lore_entries(self, character_id, entries):
        self.saved.append((character_id, [dict(item) for item in entries]))
        self.entries[character_id] = [
            {**dict(item), "id": "{}:{}".format(character_id, index),
             "character_id": character_id}
            for index, item in enumerate(entries)
        ]

    def close(self):
        self.closed = True


def entry(entry_id, keys, content, priority=0, ordinal=0, enabled=1,
          secondary_keys=None, position="after", recursive=0, embedding=None,
          created_at=None):
    row = {"id": entry_id, "keys": keys, "secondary_keys": secondary_keys or [],
           "content": content, "priority": priority, "position": position,
           "recursive": recursive, "enabled": enabled, "embedding": embedding,
           "ordinal": ordinal}
    if created_at is not None:
        row["created_at"] = created_at
    return row


def run_cli(repo, *argv, stdin=None):
    out, err = io.StringIO(), io.StringIO()
    patches = [
        mock.patch("lares.factory.build_repository", return_value=repo),
        mock.patch("lares.factory.build_app",
                   side_effect=AssertionError("the CLI must not build a model app")),
        contextlib.redirect_stdout(out),
        contextlib.redirect_stderr(err),
    ]
    if stdin is not None:
        stream = stdin if hasattr(stdin, "read") else io.StringIO(stdin)
        patches.append(mock.patch("sys.stdin", stream))
    with contextlib.ExitStack() as stack:
        for patch in patches:
            stack.enter_context(patch)
        code = cli.main(["lore", *argv])
    return code, out.getvalue(), err.getvalue()


def run(repo, *argv):
    return run_cli(repo, "test", *argv)


def write_text(folder, name, text):
    path = os.path.join(folder, name)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return path


class LoreCliTests(unittest.TestCase):
    def test_an_unknown_character_exits_two(self):
        repo = FakeRepository()
        code, out, err = run(repo, "--character", "chr_missing", "--text", "rain")

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertEqual(err.strip(), "error: character not found")
        self.assertTrue(repo.closed)

    def test_a_card_without_a_book_exits_three(self):
        repo = FakeRepository({"chr_demo": {"id": "chr_demo"}})
        code, out, err = run(repo, "--character", "chr_demo", "--text", "rain")

        self.assertEqual(code, 3)
        self.assertEqual(out, "")
        self.assertEqual(err.strip(), "lore: no character_book")

    def test_the_selected_rows_print_first_with_a_text_hash(self):
        rows = [
            entry("off", ["rain"], "Rain is off.", priority=9, enabled=0),
            entry("hit", ["rain"], "Rain at night.", priority=5),
            entry("miss", ["snow"], "Snow.", priority=1),
        ]
        repo = FakeRepository({"chr_demo": {"id": "chr_demo"}}, {"chr_demo": rows})
        code, out, err = run(repo, "--character", "chr_demo", "--text", "rain")

        self.assertEqual(code, 0, err)
        lines = out.strip().splitlines()
        self.assertTrue(lines[0].startswith("selected hit: matched key=rain"))
        self.assertTrue(lines[1].startswith("dropped  off: disabled"))
        self.assertTrue(lines[2].startswith("dropped  miss: no_match"))
        self.assertTrue(lines[-1].startswith("text-hash: "))
        self.assertNotIn("rain", lines[-1])

    def test_json_prints_the_same_rows_as_one_object(self):
        rows = [entry("hit", ["rain"], "Rain at night.", priority=5)]
        repo = FakeRepository({"chr_demo": {"id": "chr_demo"}}, {"chr_demo": rows})
        code, out, err = run(
            repo, "--character", "chr_demo", "--text", "rain", "--json"
        )

        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(set(payload), {"text_hash", "trace"})
        self.assertEqual(payload["trace"][0]["entry_id"], "hit")
        self.assertEqual(payload["trace"][0]["reason"], "matched")
        self.assertNotIn("rain at night", out.lower())

    def test_the_command_never_builds_a_model_app(self):
        # ``run`` patches build_app to raise, so a model-bearing implementation
        # fails this test even if its other output looks right.
        repo = FakeRepository({"chr_demo": {"id": "chr_demo"}},
                              {"chr_demo": [entry("hit", ["rain"], "Rain.")]})
        code, _, err = run(repo, "--character", "chr_demo", "--text", "rain")

        self.assertEqual(code, 0, err)


class LorebookDocumentTests(unittest.TestCase):
    def test_export_orders_and_emits_exactly_the_portable_fields(self):
        rows = [
            {"id": "x", "character_id": "c", "keys": ["b"], "content": "b same",
             "priority": 1, "ordinal": 3},
            {"id": "y", "keys": ["a"], "content": "a low", "priority": 2,
             "ordinal": 1},
            {"id": "z", "keys": ["c"], "content": "c high", "priority": 8,
             "ordinal": 1},
            {"id": "w", "keys": ["d"], "content": "d", "priority": 5,
             "ordinal": 3},
        ]
        document = lore.lorebook_document("c", rows)

        self.assertEqual(document["format"], "lares.lorebook.v1")
        self.assertEqual(document["character_id"], "c")
        self.assertEqual(
            [item["content"] for item in document["entries"]],
            ["c high", "a low", "d", "b same"],
        )
        expected = {"keys", "secondary_keys", "content", "priority", "position",
                    "recursive", "enabled", "embedding", "ordinal", "created_at"}
        for item in document["entries"]:
            self.assertEqual(set(item), expected)
            self.assertNotIn("id", item)
            self.assertNotIn("character_id", item)

    def test_import_maps_native_rows_and_skips_empty_content(self):
        document = {
            "format": "lares.lorebook.v1",
            "character_id": "chr_src",
            "entries": [
                {"keys": ["rain"], "secondary_keys": ["night"],
                 "content": "  Rain at night.  ", "priority": 5,
                 "position": "before", "recursive": True, "enabled": False,
                 "embedding": [0.5, "1.5"], "ordinal": 2,
                 "created_at": 1700000000.0, "id": "evil", "character_id": "evil"},
                {"keys": ["drop"], "content": "   "},
                {"keys": ["x"], "content": "no stamp", "created_at": -1},
            ],
        }
        rows = lore.entries_from_lorebook(document)

        self.assertEqual(len(rows), 2)
        first = rows[0]
        self.assertEqual(first["keys"], ["rain"])
        self.assertEqual(first["secondary_keys"], ["night"])
        self.assertEqual(first["content"], "Rain at night.")
        self.assertEqual(first["priority"], 5)
        self.assertEqual(first["position"], "before")
        self.assertEqual(first["recursive"], 1)
        self.assertEqual(first["enabled"], 0)
        self.assertEqual(first["embedding"], [0.5, 1.5])
        self.assertEqual(first["ordinal"], 2)
        self.assertEqual(first["created_at"], 1700000000.0)
        self.assertNotIn("id", first)
        self.assertNotIn("character_id", first)
        self.assertNotIn("created_at", rows[1])

    def test_import_maps_plain_spec_and_spec_data_tavern_cards(self):
        book = {"entries": [{
            "keys": ["rain"], "secondary_keys": ["night"],
            "content": "Rain at night.", "insertion_order": 7, "position": 0,
            "disable": True, "recursive": True, "embedding": [0.5],
        }]}
        cards = (
            {"character_book": book},
            {"spec": {"character_book": book}},
            {"spec": {"data": {"character_book": book}}},
        )
        for card in cards:
            rows = lore.entries_from_lorebook(card)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["keys"], ["rain"])
            self.assertEqual(rows[0]["secondary_keys"], ["night"])
            self.assertEqual(rows[0]["content"], "Rain at night.")
            self.assertEqual(rows[0]["priority"], 7)
            self.assertEqual(rows[0]["position"], "before")
            self.assertEqual(rows[0]["recursive"], 1)
            self.assertEqual(rows[0]["enabled"], 0)
            self.assertEqual(rows[0]["embedding"], [0.5])
            self.assertEqual(rows[0]["ordinal"], 0)
            self.assertNotIn("id", rows[0])
            self.assertNotIn("character_id", rows[0])

    def test_import_rejects_other_shapes_and_formats(self):
        bad_documents = (
            "not a mapping",
            [],
            {"format": "other", "entries": []},
            {"format": "lares.lorebook.v1", "entries": "nope"},
            {"format": "lares.lorebook.v1", "entries": ["x"]},
            {"format": "lares.lorebook.v1", "entries": [{"content": 5}]},
            {"format": "lares.lorebook.v1",
             "entries": [{"content": "ok", "embedding": "bad"}]},
            {"character_book": "nope"},
        )
        for document in bad_documents:
            with self.subTest(document=document):
                with self.assertRaises(ValueError):
                    lore.entries_from_lorebook(document)

    def test_import_rejects_non_finite_embeddings(self):
        documents = (
            {"format": "lares.lorebook.v1",
             "entries": [{"content": "ok", "embedding": [0.5, float("nan")]}]},
            {"format": "lares.lorebook.v1",
             "entries": [{"content": "ok", "embedding": [float("inf")]}]},
            {"character_book": {"entries": [
                {"content": "ok", "embedding": [0.5, float("-inf")]}]}},
        )
        for document in documents:
            with self.subTest(document=document):
                with self.assertRaises(ValueError):
                    lore.entries_from_lorebook(document)


class LoreExportCliTests(unittest.TestCase):
    def test_export_prints_a_versioned_document_without_ids(self):
        rows = [
            entry("chr_a:1", ["rain", "storm"], "Storm lore", priority=5,
                  ordinal=2, secondary_keys=["night"], position="before",
                  recursive=1, enabled=0, embedding=[0.25, 0.5],
                  created_at=1700000000.0),
            entry("chr_a:0", ["sun"], "Sun lore", priority=9, ordinal=1,
                  created_at=1700000001.5),
        ]
        repo = FakeRepository({"chr_a": {"id": "chr_a"}}, {"chr_a": rows})
        code, out, err = run_cli(repo, "export", "--character", "chr_a")

        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        self.assertTrue(repo.closed)
        document = json.loads(out)
        self.assertEqual(document["format"], "lares.lorebook.v1")
        self.assertEqual(document["character_id"], "chr_a")
        self.assertEqual([item["content"] for item in document["entries"]],
                         ["Sun lore", "Storm lore"])
        expected = {"keys", "secondary_keys", "content", "priority", "position",
                    "recursive", "enabled", "embedding", "ordinal", "created_at"}
        for item in document["entries"]:
            self.assertEqual(set(item), expected)
            self.assertNotIn("id", item)
            self.assertNotIn("character_id", item)
        storm = document["entries"][1]
        self.assertEqual(storm["keys"], ["rain", "storm"])
        self.assertEqual(storm["secondary_keys"], ["night"])
        self.assertEqual(storm["position"], "before")
        self.assertEqual(storm["recursive"], 1)
        self.assertEqual(storm["enabled"], 0)
        self.assertEqual(storm["embedding"], [0.25, 0.5])
        self.assertEqual(storm["created_at"], 1700000000.0)

        second_code, second_out, _ = run_cli(repo, "export", "--character", "chr_a")
        self.assertEqual(second_code, 0)
        self.assertEqual(out, second_out)

    def test_export_unknown_character_exits_two(self):
        repo = FakeRepository()
        code, out, err = run_cli(repo, "export", "--character", "chr_missing")

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertEqual(err.strip(), "error: character not found")
        self.assertTrue(repo.closed)

    def test_export_without_lore_exits_three_and_writes_no_file(self):
        repo = FakeRepository({"chr_a": {"id": "chr_a"}})
        with tempfile.TemporaryDirectory() as folder:
            target = os.path.join(folder, "book.json")
            code, out, err = run_cli(
                repo, "export", "--character", "chr_a", "--output", target
            )
            self.assertEqual(code, 3)
            self.assertEqual(out, "")
            self.assertEqual(err.strip(), "lore: no character_book")
            self.assertFalse(os.path.exists(target))
            self.assertEqual(os.listdir(folder), [])
        self.assertTrue(repo.closed)

    def test_export_output_writes_the_file_and_prints_the_count(self):
        rows = [entry("chr_a:0", ["sun"], "Sun lore", created_at=1700000000.0),
                entry("chr_a:1", ["rain"], "Rain lore", ordinal=1,
                      created_at=1700000001.0)]
        repo = FakeRepository({"chr_a": {"id": "chr_a"}}, {"chr_a": rows})
        with tempfile.TemporaryDirectory() as folder:
            target = os.path.join(folder, "book.json")
            code, out, err = run_cli(
                repo, "export", "--character", "chr_a", "--output", target
            )

            self.assertEqual(code, 0, err)
            self.assertEqual(err, "")
            self.assertEqual(out.strip(), "exported 2 entries to " + target)
            self.assertEqual(os.listdir(folder), ["book.json"])
            with open(target, "r", encoding="utf-8") as handle:
                written = json.load(handle)
        self.assertEqual(written["format"], "lares.lorebook.v1")
        self.assertEqual([item["content"] for item in written["entries"]],
                         ["Sun lore", "Rain lore"])
        self.assertTrue(repo.closed)

    def test_export_output_failure_cleans_up_the_temp_file(self):
        rows = [entry("chr_a:0", ["sun"], "Sun lore", created_at=1700000000.0)]
        repo = FakeRepository({"chr_a": {"id": "chr_a"}}, {"chr_a": rows})
        with tempfile.TemporaryDirectory() as folder:
            target = os.path.join(folder, "book.json")
            with mock.patch("lares.cli.os.replace",
                            side_effect=OSError("disk full")):
                code, out, err = run_cli(
                    repo, "export", "--character", "chr_a", "--output", target
                )
            self.assertEqual(code, 2)
            self.assertEqual(out, "")
            self.assertEqual(len(err.strip().splitlines()), 1)
            self.assertTrue(err.startswith("error: cannot write "))
            self.assertFalse(os.path.exists(target))
            self.assertEqual(os.listdir(folder), [])
        self.assertTrue(repo.closed)

    def test_export_output_mode_uses_umask_and_preserves_existing_mode(self):
        rows = [entry("chr_a:0", ["sun"], "Sun lore", created_at=1700000000.0)]
        repo = FakeRepository({"chr_a": {"id": "chr_a"}}, {"chr_a": rows})
        with tempfile.TemporaryDirectory() as folder:
            target = os.path.join(folder, "book.json")
            code, _, err = run_cli(
                repo, "export", "--character", "chr_a", "--output", target
            )
            self.assertEqual(code, 0, err)
            current_umask = os.umask(0)
            os.umask(current_umask)
            self.assertEqual(
                os.stat(target).st_mode & 0o777, 0o666 & ~current_umask
            )

            os.chmod(target, 0o640)
            code, _, err = run_cli(
                repo, "export", "--character", "chr_a", "--output", target
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(os.stat(target).st_mode & 0o777, 0o640)
        self.assertTrue(repo.closed)


class LoreImportCliTests(unittest.TestCase):
    def test_native_file_import_replaces_target_rows_and_round_trips(self):
        rows = [entry("chr_src:0", ["rain", "storm"], "Rain at night.",
                      priority=5, ordinal=2, secondary_keys=["night"],
                      position="before", recursive=1, enabled=0,
                      embedding=[0.25, 0.5], created_at=1700000000.0)]
        source = FakeRepository({"chr_src": {"id": "chr_src"}}, {"chr_src": rows})
        _, exported, _ = run_cli(source, "export", "--character", "chr_src")
        repo = FakeRepository(
            {"chr_dst": {"id": "chr_dst"}},
            {"chr_dst": [entry("chr_dst:old", ["old"], "Old lore")]},
        )
        with tempfile.TemporaryDirectory() as folder:
            path = write_text(folder, "book.json", exported)
            code, out, err = run_cli(
                repo, "import", "--character", "chr_dst", "--file", path
            )

        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        self.assertEqual(out.strip(), "imported 1 entries into chr_dst")
        self.assertEqual(len(repo.saved), 1)
        target, sent = repo.saved[0]
        self.assertEqual(target, "chr_dst")
        self.assertEqual(len(sent), 1)
        for field in ("keys", "secondary_keys", "content", "priority",
                      "position", "recursive", "enabled", "embedding",
                      "ordinal", "created_at"):
            self.assertEqual(sent[0][field], rows[0][field], field)
        self.assertNotIn("id", sent[0])
        self.assertNotIn("character_id", sent[0])
        self.assertEqual([item["id"] for item in repo.entries["chr_dst"]],
                         ["chr_dst:0"])
        self.assertEqual(repo.entries["chr_dst"][0]["character_id"], "chr_dst")
        self.assertTrue(repo.closed)

    def test_tavern_card_file_import_maps_through_entries_from_card(self):
        card = {"spec": {"data": {"character_book": {"entries": [{
            "keys": ["rain"], "secondary_keys": ["night"],
            "content": "Rain at night.", "insertion_order": 7, "position": 0,
            "disable": True, "recursive": True, "embedding": [0.25, 0.75],
        }]}}}}
        repo = FakeRepository(
            {"chr_dst": {"id": "chr_dst"}},
            {"chr_dst": [entry("chr_dst:old", ["old"], "Old lore")]},
        )
        with tempfile.TemporaryDirectory() as folder:
            path = write_text(folder, "card.json", json.dumps(card))
            code, out, err = run_cli(
                repo, "import", "--character", "chr_dst", "--file", path
            )

        self.assertEqual(code, 0, err)
        self.assertEqual(out.strip(), "imported 1 entries into chr_dst")
        _, sent = repo.saved[0]
        self.assertEqual(sent[0]["keys"], ["rain"])
        self.assertEqual(sent[0]["secondary_keys"], ["night"])
        self.assertEqual(sent[0]["content"], "Rain at night.")
        self.assertEqual(sent[0]["priority"], 7)
        self.assertEqual(sent[0]["position"], "before")
        self.assertEqual(sent[0]["enabled"], 0)
        self.assertEqual(sent[0]["recursive"], 1)
        self.assertEqual(sent[0]["embedding"], [0.25, 0.75])
        self.assertEqual(sent[0]["ordinal"], 0)
        self.assertNotIn("id", sent[0])
        self.assertNotIn("character_id", sent[0])
        self.assertEqual([item["content"] for item in repo.entries["chr_dst"]],
                         ["Rain at night."])
        self.assertTrue(repo.closed)

    def test_stdin_import_reads_dash(self):
        payload = json.dumps({
            "format": "lares.lorebook.v1",
            "entries": [{"keys": ["sun"], "content": "From stdin"}],
        })
        repo = FakeRepository({"chr_dst": {"id": "chr_dst"}})
        code, out, err = run_cli(
            repo, "import", "--character", "chr_dst", "--file", "-", stdin=payload
        )

        self.assertEqual(code, 0, err)
        self.assertEqual(out.strip(), "imported 1 entries into chr_dst")
        self.assertEqual(repo.entries["chr_dst"][0]["content"], "From stdin")
        self.assertTrue(repo.closed)

    def test_from_character_copies_rows_into_the_target(self):
        rows = [entry("chr_src:0", ["rain"], "Rain at night.", priority=5,
                      secondary_keys=["night"], position="before",
                      ordinal=2, recursive=1, enabled=0, embedding=[0.5],
                      created_at=1700000000.0)]
        repo = FakeRepository(
            {"chr_src": {"id": "chr_src"}, "chr_dst": {"id": "chr_dst"}},
            {"chr_src": rows, "chr_dst": [entry("chr_dst:old", ["old"], "Old")]},
        )
        code, out, err = run_cli(
            repo, "import", "--character", "chr_dst", "--from-character", "chr_src"
        )

        self.assertEqual(code, 0, err)
        self.assertEqual(out.strip(), "imported 1 entries into chr_dst")
        target, sent = repo.saved[0]
        self.assertEqual(target, "chr_dst")
        self.assertEqual(sent[0]["content"], "Rain at night.")
        self.assertEqual(sent[0]["keys"], ["rain"])
        self.assertEqual(sent[0]["secondary_keys"], ["night"])
        self.assertEqual(sent[0]["position"], "before")
        self.assertEqual(sent[0]["recursive"], 1)
        self.assertEqual(sent[0]["enabled"], 0)
        self.assertEqual(sent[0]["embedding"], [0.5])
        self.assertEqual(sent[0]["ordinal"], 2)
        self.assertEqual(sent[0]["created_at"], 1700000000.0)
        self.assertNotIn("id", sent[0])
        self.assertNotIn("character_id", sent[0])
        self.assertEqual([item["id"] for item in repo.entries["chr_dst"]],
                         ["chr_dst:0"])
        self.assertEqual(repo.entries["chr_src"][0]["id"], "chr_src:0")
        self.assertTrue(repo.closed)

    def test_from_character_missing_source_exits_two(self):
        repo = FakeRepository({"chr_dst": {"id": "chr_dst"}})
        code, out, err = run_cli(
            repo, "import", "--character", "chr_dst", "--from-character", "chr_missing"
        )

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertEqual(err.strip(), "error: character not found")
        self.assertEqual(repo.saved, [])
        self.assertTrue(repo.closed)

    def test_from_character_equal_exits_two(self):
        repo = FakeRepository(
            {"chr_a": {"id": "chr_a"}},
            {"chr_a": [entry("chr_a:0", ["rain"], "Rain.")]},
        )
        code, out, err = run_cli(
            repo, "import", "--character", "chr_a", "--from-character", "chr_a"
        )

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertEqual(err.strip(), "error: source and target characters are equal")
        self.assertEqual(repo.saved, [])
        self.assertTrue(repo.closed)

    def test_from_character_empty_source_exits_three_without_a_write(self):
        old = [entry("chr_dst:old", ["old"], "Old lore")]
        repo = FakeRepository(
            {"chr_src": {"id": "chr_src"}, "chr_dst": {"id": "chr_dst"}},
            {"chr_src": [], "chr_dst": old},
        )
        code, out, err = run_cli(
            repo, "import", "--character", "chr_dst", "--from-character", "chr_src"
        )

        self.assertEqual(code, 3)
        self.assertEqual(out, "")
        self.assertEqual(err.strip(), "lore: no entries in input")
        self.assertEqual(repo.saved, [])
        self.assertEqual([item["content"] for item in repo.entries["chr_dst"]],
                         ["Old lore"])
        self.assertTrue(repo.closed)

    def test_malformed_and_empty_file_inputs_never_write(self):
        old = [entry("chr_dst:old", ["old"], "Old lore")]
        cases = (
            ("{not json", 2),
            (json.dumps({"format": "other", "entries": []}), 2),
            (json.dumps({"format": "lares.lorebook.v1", "entries": ["x"]}), 2),
            (json.dumps({"format": "lares.lorebook.v1",
                         "entries": [{"content": "ok", "embedding": "bad"}]}), 2),
            (json.dumps({"format": "lares.lorebook.v1",
                         "entries": [{"content": "ok",
                                      "embedding": [float("nan")]}]}), 2),
            (json.dumps({"format": "lares.lorebook.v1", "entries": []}), 3),
            (json.dumps({"format": "lares.lorebook.v1",
                         "entries": [{"content": "   "}]}), 3),
        )
        with tempfile.TemporaryDirectory() as folder:
            for index, (payload, expected) in enumerate(cases):
                with self.subTest(payload=payload):
                    repo = FakeRepository(
                        {"chr_dst": {"id": "chr_dst"}}, {"chr_dst": list(old)}
                    )
                    path = write_text(folder, "bad{}.json".format(index), payload)
                    code, out, err = run_cli(
                        repo, "import", "--character", "chr_dst", "--file", path
                    )
                    self.assertEqual(code, expected)
                    self.assertEqual(out, "")
                    self.assertEqual(len(err.strip().splitlines()), 1)
                    self.assertTrue(err.strip().startswith(("error:", "lore:")))
                    self.assertEqual(repo.saved, [])
                    self.assertEqual(
                        [item["content"] for item in repo.entries["chr_dst"]],
                        ["Old lore"],
                    )

    def test_non_utf8_file_input_fails_one_line_without_a_write(self):
        old = [entry("chr_dst:old", ["old"], "Old lore")]
        repo = FakeRepository(
            {"chr_dst": {"id": "chr_dst"}}, {"chr_dst": list(old)}
        )
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "bad-utf8.json")
            with open(path, "wb") as handle:
                handle.write(b'{"format": "lares.lorebook.v1", "entries": '
                             b'[{"content": "\xff\xfe"}]}')
            code, out, err = run_cli(
                repo, "import", "--character", "chr_dst", "--file", path
            )

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertEqual(len(err.strip().splitlines()), 1)
        self.assertTrue(err.startswith("error: cannot read " + path))
        self.assertEqual(repo.saved, [])
        self.assertEqual([item["content"] for item in repo.entries["chr_dst"]],
                         ["Old lore"])

    def test_non_utf8_stdin_fails_one_line_without_a_write(self):
        old = [entry("chr_dst:old", ["old"], "Old lore")]
        repo = FakeRepository(
            {"chr_dst": {"id": "chr_dst"}}, {"chr_dst": list(old)}
        )
        raw = io.TextIOWrapper(io.BytesIO(b'{"format": "lares.lorebook.v1", '
                                          b'"entries": [{"content": "\xff"}]}'),
                               encoding="utf-8")
        code, out, err = run_cli(
            repo, "import", "--character", "chr_dst", "--file", "-", stdin=raw
        )

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertEqual(len(err.strip().splitlines()), 1)
        self.assertTrue(err.startswith("error: cannot read -"))
        self.assertEqual(repo.saved, [])
        self.assertEqual([item["content"] for item in repo.entries["chr_dst"]],
                         ["Old lore"])

    def test_file_import_unknown_target_exits_two_without_a_write(self):
        payload = json.dumps({
            "format": "lares.lorebook.v1",
            "entries": [{"keys": ["rain"], "content": "Rain."}],
        })
        repo = FakeRepository({"chr_dst": {"id": "chr_dst"}})
        with tempfile.TemporaryDirectory() as folder:
            path = write_text(folder, "book.json", payload)
            code, out, err = run_cli(
                repo, "import", "--character", "ghost", "--file", path
            )

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertEqual(err.strip(), "error: character not found")
        self.assertEqual(repo.saved, [])
        self.assertNotIn("ghost", repo.entries)
        self.assertTrue(repo.closed)

    def test_from_character_unknown_target_exits_two_without_a_write(self):
        repo = FakeRepository(
            {"chr_src": {"id": "chr_src"}},
            {"chr_src": [entry("chr_src:0", ["rain"], "Rain.")]},
        )
        code, out, err = run_cli(
            repo, "import", "--character", "ghost", "--from-character", "chr_src"
        )

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertEqual(err.strip(), "error: character not found")
        self.assertEqual(repo.saved, [])
        self.assertNotIn("ghost", repo.entries)
        self.assertTrue(repo.closed)

    def test_import_requires_exactly_one_source(self):
        repo = FakeRepository({"chr_dst": {"id": "chr_dst"}})
        code, out, err = run_cli(repo, "import", "--character", "chr_dst")
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("usage: lares lore import", err)

        code, out, err = run_cli(
            repo, "import", "--character", "chr_dst", "--file", "book.json",
            "--from-character", "chr_src",
        )
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("usage: lares lore import", err)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
