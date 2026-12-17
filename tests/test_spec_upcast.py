import json
import math
import unittest

from lares.spec_upcast import (
    CURRENT_SPEC_SCHEMA,
    PersonaSpecMigrationError,
    spec_schema_version,
    upcast_persona_spec,
    upcast_stored_spec_json,
)


class SpecUpcastTests(unittest.TestCase):
    def test_unversioned_spec_is_deep_copied_and_tagged_current(self):
        original = {"name": "Aurelia", "voice": {"tone": "dry"}}
        upcast = upcast_persona_spec(original)
        self.assertEqual(upcast["schema_version"], CURRENT_SPEC_SCHEMA)
        self.assertEqual(upcast["name"], "Aurelia")
        upcast["voice"]["tone"] = "warm"
        self.assertEqual(original, {"name": "Aurelia", "voice": {"tone": "dry"}})
        self.assertIsNot(upcast, original)

    def test_v0_flat_and_wrapped_legacy_cards_upcast_to_flat_v1(self):
        flat = {"schema_version": 0, "name": "Aurelia", "system_prompt": "Stay."}
        wrapped_data = {
            "schema_version": 0,
            "data": {"name": "Aurelia", "description": "Archivist"},
        }
        wrapped_card = {
            "schema_version": 0,
            "spec": {"data": {"name": "Aurelia", "first_mes": "Welcome back."}},
        }
        for legacy, expected in (
            (flat, {"name": "Aurelia", "system_prompt": "Stay."}),
            (wrapped_data, {"name": "Aurelia", "description": "Archivist"}),
            (wrapped_card, {"name": "Aurelia", "first_mes": "Welcome back."}),
        ):
            with self.subTest(legacy=legacy):
                before = copy_json(legacy)
                result = upcast_persona_spec(legacy)
                self.assertEqual(result["schema_version"], 1)
                for key, value in expected.items():
                    self.assertEqual(result[key], value)
                self.assertNotIn("spec", result)
                self.assertNotIn("data", result)
                self.assertEqual(copy_json(legacy), before)
                self.assertIsNot(result, legacy)

    def test_v0_upcast_keeps_extra_fields_and_validates_canon(self):
        legacy = {
            "schema_version": 0,
            "name": "Aurelia",
            "canon": ["must_mention: Aurelia"],
            "voice": {"tone": "dry"},
        }
        result = upcast_persona_spec(legacy)
        self.assertEqual(result["voice"], {"tone": "dry"})
        self.assertEqual(result["canon"], ["must_mention: Aurelia"])
        result["voice"]["tone"] = "warm"
        self.assertEqual(legacy["voice"]["tone"], "dry")
        conflicted = {
            "schema_version": 0,
            "name": "Aurelia",
            "canon": ["must_mention: Aurelia", "must_not_contain: Aurelia"],
        }
        with self.assertRaises(PersonaSpecMigrationError):
            upcast_persona_spec(conflicted)

    def test_versions_are_strict_and_incompatible_future_specs_fail(self):
        self.assertEqual(spec_schema_version({}), CURRENT_SPEC_SCHEMA)
        self.assertEqual(spec_schema_version({"schema_version": 1}), 1)
        future = {"schema_version": CURRENT_SPEC_SCHEMA + 1, "name": "Future"}
        with self.assertRaises(PersonaSpecMigrationError):
            upcast_persona_spec(future)
        for bad in ("1", True, 1.0, -1, None):
            with self.subTest(version=bad):
                with self.assertRaises(PersonaSpecMigrationError):
                    spec_schema_version({"schema_version": bad})
        for bad in ("spec", [], None, 3):
            with self.subTest(spec=bad):
                with self.assertRaises(PersonaSpecMigrationError):
                    upcast_persona_spec(bad)
        versioned = {"schema_version": 1, "name": "Aurelia"}
        for target in (2, True, "1", -1, math.nan):
            with self.subTest(target=target):
                with self.assertRaises(PersonaSpecMigrationError):
                    upcast_persona_spec(versioned, target_version=target)
        with self.assertRaises(PersonaSpecMigrationError):
            upcast_persona_spec(versioned, target_version=0)

    def test_missing_failing_and_malformed_upcasters_are_typed(self):
        legacy = {"schema_version": 0, "name": "Aurelia"}
        with self.assertRaises(PersonaSpecMigrationError) as caught:
            upcast_persona_spec(legacy, upcasters={})
        self.assertIn("no upcaster", str(caught.exception))

        def failing(_spec):
            raise RuntimeError("SECRET_TOKEN")

        with self.assertRaises(PersonaSpecMigrationError) as caught:
            upcast_persona_spec(legacy, upcasters={0: failing})
        self.assertIn("RuntimeError", str(caught.exception))
        self.assertNotIn("SECRET_TOKEN", str(caught.exception))
        with self.assertRaises(PersonaSpecMigrationError):
            upcast_persona_spec(legacy, upcasters={0: lambda _spec: ["not", "map"]})
        with self.assertRaises(PersonaSpecMigrationError):
            upcast_persona_spec(
                legacy,
                upcasters={0: lambda _spec: {
                    "canon": ["must_mention: X", "must_not_contain: X"]}},
            )
        with self.assertRaises(PersonaSpecMigrationError):
            upcast_persona_spec(
                legacy, upcasters={0: lambda _spec: {"temperature": math.nan}})
        with self.assertRaises(PersonaSpecMigrationError):
            upcast_persona_spec(
                legacy, upcasters={0: lambda _spec: {"bad": {1, 2}}})
        with self.assertRaises(PersonaSpecMigrationError):
            upcast_persona_spec(
                legacy, upcasters={0: lambda _spec: {"canon": ["custom: ("]}})

    def test_stored_json_upcast_is_read_only_and_errors_are_typed(self):
        raw = json.dumps({
            "schema_version": 0,
            "spec": {"data": {"name": "Aurelia", "voice": {"tone": "dry"}}},
        })
        before = raw
        decoded = json.loads(upcast_stored_spec_json(raw))
        self.assertEqual(decoded["schema_version"], 1)
        self.assertEqual(decoded["name"], "Aurelia")
        self.assertEqual(decoded["voice"], {"tone": "dry"})
        self.assertEqual(raw, before)
        for bad in ("{not json", "[]", 7, None):
            with self.subTest(raw=bad):
                with self.assertRaises(PersonaSpecMigrationError):
                    upcast_stored_spec_json(bad)
        future = json.dumps({"schema_version": 99, "name": "Future"})
        with self.assertRaises(PersonaSpecMigrationError):
            upcast_stored_spec_json(future)
        with self.assertRaises(PersonaSpecMigrationError):
            upcast_stored_spec_json('{"schema_version": 0, "x": NaN}')

    def test_deep_nesting_and_cyclic_values_are_typed_migration_errors(self):
        raw = '{"schema_version": 0, "x":' + "[" * 500 + "]" * 500 + "}"
        with self.assertRaises(PersonaSpecMigrationError):
            upcast_stored_spec_json(raw)
        nested = []
        cursor = nested
        for _ in range(500):
            child = []
            cursor.append(child)
            cursor = child
        with self.assertRaises(PersonaSpecMigrationError):
            upcast_persona_spec({"schema_version": 0, "x": nested})
        cyclic = {"name": "Aurelia"}
        cyclic["self"] = cyclic
        with self.assertRaises(PersonaSpecMigrationError):
            upcast_persona_spec(
                {"schema_version": 0}, upcasters={0: lambda _spec: cyclic})
        cyclic_input = {"schema_version": 0, "name": "Aurelia"}
        cyclic_input["self"] = cyclic_input
        with self.assertRaises(PersonaSpecMigrationError):
            upcast_persona_spec(cyclic_input)

    def test_nested_wrapper_schema_version_is_not_ignored(self):
        wrapped = {
            "spec": {"schema_version": 0, "data": {"name": "Aurelia"}},
        }
        self.assertEqual(spec_schema_version(wrapped), 0)
        self.assertEqual(
            upcast_persona_spec(wrapped),
            {"name": "Aurelia", "schema_version": 1},
        )
        nested_data = {
            "spec": {"data": {"schema_version": 0, "name": "Aurelia"}},
        }
        self.assertEqual(spec_schema_version(nested_data), 0)
        self.assertEqual(
            upcast_persona_spec(nested_data),
            {"name": "Aurelia", "schema_version": 1},
        )

    def test_upcast_result_is_canonicalised(self):
        result = upcast_persona_spec({
            "schema_version": 0,
            "name": "Aurelia",
            "canon": ("must_mention: Aurelia",),
            "voice": {"tone": "dry"},
            "temperature": 2.0,
        })
        self.assertIsInstance(result["canon"], list)
        self.assertEqual(result["canon"], ["must_mention: Aurelia"])
        self.assertEqual(result["temperature"], 2)
        self.assertEqual(
            json.dumps(result, sort_keys=True, separators=(",", ":")),
            '{"canon":["must_mention: Aurelia"],"name":"Aurelia",'
            '"schema_version":1,"temperature":2,"voice":{"tone":"dry"}}',
        )

    def test_stored_json_matches_canonical_encoder_for_nested_data(self):
        raw = '{"b": 2, "schema_version": 0, "a": {"d": 4, "c": 3}}'
        result = upcast_stored_spec_json(raw)
        self.assertEqual(
            result, '{"a":{"c":3,"d":4},"b":2,"schema_version":1}')


def copy_json(value):
    return json.loads(json.dumps(value, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
