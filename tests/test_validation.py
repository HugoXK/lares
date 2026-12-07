import unittest

from lares.errors import BadRequest
from lares.validation import (
    ensure_allowed,
    optional_str,
    require_int,
    require_list,
    require_number,
    require_str,
    validate_canon,
    validate_card,
)


class ValidationTests(unittest.TestCase):
    def test_require_str(self):
        self.assertEqual(require_str({"name": "  Aurelia  "}, "name"), "Aurelia")
        with self.assertRaises(BadRequest):
            require_str({}, "name")
        with self.assertRaises(BadRequest):
            require_str({"name": 1}, "name")
        with self.assertRaises(BadRequest):
            require_str({"name": "x" * 11}, "name", max_length=10)

    def test_optional_str(self):
        self.assertIsNone(optional_str({}, "x"))
        self.assertEqual(optional_str({"x": " y "}, "x"), "y")
        self.assertEqual(optional_str({"x": ""}, "x", default="d"), "d")
        with self.assertRaises(BadRequest):
            optional_str({"x": 1}, "x")

    def test_require_int(self):
        self.assertEqual(require_int({"n": 3}, "n", minimum=1, maximum=5), 3)
        self.assertEqual(require_int({}, "n", default=2), 2)
        with self.assertRaises(BadRequest):
            require_int({"n": True}, "n")
        with self.assertRaises(BadRequest):
            require_int({"n": 0}, "n", minimum=1)

    def test_require_number(self):
        self.assertEqual(require_number({"n": 1}, "n"), 1.0)
        with self.assertRaises(BadRequest):
            require_number({"n": "1"}, "n")
        with self.assertRaises(BadRequest):
            require_number({"n": 11}, "n", maximum=10)

    def test_require_list(self):
        self.assertEqual(require_list({"x": [1]}, "x"), [1])
        with self.assertRaises(BadRequest):
            require_list({"x": "a"}, "x")
        with self.assertRaises(BadRequest):
            require_list({"x": [1, 2, 3]}, "x", max_items=2)

    def test_ensure_allowed(self):
        self.assertEqual(ensure_allowed("PLUS", ["plus", "pro"], "plan"), "plus")
        with self.assertRaises(BadRequest):
            ensure_allowed("gold", ["plus"], "plan")

    def test_validate_card(self):
        self.assertEqual(validate_card({"name": "A"}), {"name": "A"})
        with self.assertRaises(BadRequest):
            validate_card("not-a-card")
        with self.assertRaises(BadRequest):
            validate_card({"x": "a" * 200001})

    def test_validate_canon(self):
        self.assertEqual(validate_canon([" a ", ""]), ["a"])
        with self.assertRaises(BadRequest):
            validate_canon([1])
        with self.assertRaises(BadRequest):
            validate_canon(["x" * 501])


if __name__ == "__main__":
    unittest.main()
