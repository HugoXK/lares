import unittest

from lares.errors import BadRequest
from lares.pagination import (
    clamp_limit,
    decode_cursor,
    encode_cursor,
    paginate,
)


class PaginationTests(unittest.TestCase):
    def setUp(self):
        self.items = [
            {"id": f"x{i}", "created_at": float(i)} for i in range(5)
        ]

    def test_clamp_limit(self):
        self.assertEqual(clamp_limit(None), 20)
        self.assertEqual(clamp_limit(5), 5)
        self.assertEqual(clamp_limit(1000), 100)
        with self.assertRaises(BadRequest):
            clamp_limit(0)
        with self.assertRaises(BadRequest):
            clamp_limit(True)

    def test_cursor_roundtrip(self):
        cursor = encode_cursor("things", self.items[2])
        payload = decode_cursor(cursor, "things")
        self.assertEqual(payload["v"], 2.0)
        self.assertEqual(payload["id"], "x2")
        with self.assertRaises(BadRequest):
            decode_cursor(cursor, "other")
        with self.assertRaises(BadRequest):
            decode_cursor("not-base64!", "things")

    def test_forward_pages(self):
        page, cursor = paginate(self.items, limit=2, sort_key="t")
        self.assertEqual([item["id"] for item in page], ["x0", "x1"])
        self.assertIsNotNone(cursor)

        page, cursor = paginate(self.items, limit=2, cursor=cursor, sort_key="t")
        self.assertEqual([item["id"] for item in page], ["x2", "x3"])
        self.assertIsNotNone(cursor)

        page, cursor = paginate(self.items, limit=2, cursor=cursor, sort_key="t")
        self.assertEqual([item["id"] for item in page], ["x4"])
        self.assertIsNone(cursor)

    def test_reverse_pages(self):
        page, cursor = paginate(self.items, limit=2, sort_key="t", reverse=True)
        self.assertEqual([item["id"] for item in page], ["x4", "x3"])
        page, cursor = paginate(
            self.items, limit=2, cursor=cursor, sort_key="t", reverse=True
        )
        self.assertEqual([item["id"] for item in page], ["x2", "x1"])

    def test_custom_value_key(self):
        items = [
            {"id": "a", "sequence": 1},
            {"id": "b", "sequence": 2},
            {"id": "c", "sequence": 3},
        ]
        page, cursor = paginate(
            items,
            limit=1,
            sort_key="messages",
            value_key=lambda item: (float(item["sequence"]), item["id"]),
        )
        self.assertEqual(page[0]["id"], "a")
        self.assertIsNotNone(cursor)


if __name__ == "__main__":
    unittest.main()
