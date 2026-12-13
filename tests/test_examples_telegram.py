import json
import unittest

from examples.common.client import LaresError
from examples.telegram_bot.main import (
    MAX_BODY,
    SAFE_CHUNK,
    SECRET_HEADER,
    TelegramWebhook,
    split_message,
)

SECRET = "s3cret-token"


class FakeClient:
    """The two Lares calls the webhook needs, with a visible transcript."""

    def __init__(self, error=None):
        self.created, self.posts, self.error = [], [], error

    def create_conversation(self, character_id):
        self.created.append(character_id)
        return {"id": "conv_{}".format(len(self.created))}

    def post_message(self, conversation_id, text):
        if self.error is not None:
            raise self.error
        self.posts.append((conversation_id, text))
        return {"reply": "echo: " + text}


def update(text="hello", chat_id=42, update_id=None):
    payload = {"message": {"chat": {"id": chat_id}, "text": text}}
    return {**payload, "update_id": update_id} if update_id is not None else payload


class TelegramWebhookTests(unittest.TestCase):
    def setUp(self):
        self.client, self.sent = FakeClient(), []
        self.webhook = TelegramWebhook(
            self.client, "lar_1", SECRET, lambda chat, text: self.sent.append((chat, text))
        )

    def post(self, body, secret=SECRET):
        headers = {SECRET_HEADER: secret} if secret is not None else {}
        return self.webhook.handle(headers, body)

    def test_a_valid_update_is_answered_and_sent(self):
        status, payload = self.post(json.dumps(update("hi")).encode("utf-8"))
        self.assertEqual((status, payload), (200, {"ok": True}))
        self.assertEqual(self.client.created, ["lar_1"])
        self.assertEqual(self.client.posts, [("conv_1", "hi")])
        self.assertEqual(self.sent, [(42, "echo: hi")])

    def test_the_same_chat_reuses_one_conversation(self):
        self.post(json.dumps(update("one")).encode("utf-8"))
        self.post(json.dumps(update("two")).encode("utf-8"))
        self.assertEqual(len(self.client.created), 1)
        self.assertEqual(self.client.posts, [("conv_1", "one"), ("conv_1", "two")])

    def test_a_redelivered_update_is_not_a_second_turn(self):
        payload = json.dumps(update("once", update_id=99)).encode("utf-8")
        self.post(payload)
        self.post(payload)
        self.assertEqual(len(self.client.posts), 1)
        self.assertEqual(len(self.sent), 2)

    def test_a_failed_send_retries_the_cached_reply(self):
        calls = []

        def send(chat, text):
            calls.append((chat, text))
            if len(calls) == 1:
                raise RuntimeError("telegram down")

        webhook = TelegramWebhook(self.client, "lar_1", SECRET, send)
        body = json.dumps(update("retry", update_id=5)).encode("utf-8")
        self.assertEqual(webhook.handle({SECRET_HEADER: SECRET}, body)[0], 502)
        self.assertEqual(webhook.handle({SECRET_HEADER: SECRET}, body)[0], 200)
        self.assertEqual(len(self.client.posts), 1)
        self.assertEqual(len(calls), 2)

    def test_a_missing_or_wrong_secret_is_forbidden(self):
        for secret in (None, "wrong", ""):
            status, payload = self.post(
                json.dumps(update()).encode("utf-8"), secret=secret
            )
            self.assertEqual(status, 403, secret)
            self.assertEqual(payload["error"], "forbidden")
        self.assertEqual(self.client.created, [])
        self.assertEqual(self.sent, [])

    def test_a_malformed_body_is_rejected(self):
        status, payload = self.post(b"not json")
        self.assertEqual((status, payload["error"]), (400, "invalid_json"))

    def test_an_update_without_text_is_ignored(self):
        status, payload = self.post(
            json.dumps({"message": {"chat": {"id": 7}}}).encode("utf-8")
        )
        self.assertEqual((status, payload), (200, {"ok": True, "ignored": True}))
        self.assertEqual(self.sent, [])

    def test_an_oversized_body_is_rejected(self):
        status, payload = self.post(b"x" * (MAX_BODY + 1))
        self.assertEqual((status, payload["error"]), (413, "payload_too_large"))

    def test_a_lares_failure_is_a_bad_gateway(self):
        self.client.error = LaresError(500, {"error": {"code": "boom"}})
        status, payload = self.post(json.dumps(update()).encode("utf-8"))
        self.assertEqual((status, payload["error"]), (502, "lares"))
        self.assertEqual(self.sent, [])


class MessageSplitTests(unittest.TestCase):
    def test_a_long_reply_is_split_below_the_limit(self):
        text = "x" * (SAFE_CHUNK * 3)
        chunks = split_message(text)
        self.assertEqual("".join(chunks), text)
        self.assertTrue(all(len(chunk) <= SAFE_CHUNK for chunk in chunks))
        self.assertEqual(split_message("short"), ["short"])
        self.assertEqual(split_message(""), [])
