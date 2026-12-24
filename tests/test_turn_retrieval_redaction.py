"""#879: the opt-in operator redaction view for turn retrieval."""

import json
import unittest

from lares.app import App
from lares.auth import sign_session
from lares.memory import new_memory
from lares.pii import policy_version
from lares.repository import InMemoryRepository

EMAIL = "alice@example.com"
IBAN = "DE89370400440532013000"
RAW_TEXT = "My email is %s and my IBAN is %s." % (EMAIL, IBAN)


class ScriptedGateway:
    name = "scripted"
    provider = "test"

    def reply(self, spec, memories, user_text, history=()):
        return "Your email is alice."


class TurnRetrievalRedactionTests(unittest.TestCase):
    def setUp(self):
        self.app = App(
            repository=InMemoryRepository(),
            auth_secret="secret",
            gateway=ScriptedGateway(),
        )
        self.owner = self._headers("alice", ("member",))
        self.operator = self._headers("operator", ("admin",))
        self.other = self._headers("bob", ("member",))
        character = self.app.create_character({
            "name": "Aurelia", "description": "A quiet archivist.",
            "personality": "Warm.", "system_prompt": "You are Aurelia.",
            "greeting": "You're back.",
        })
        status, conversation = self.app.dispatch(
            "POST", "/v1/conversations",
            {"character_id": character["id"]}, self.owner,
        )
        self.assertEqual(status, 201)
        self.app.repo.save_memory(new_memory(
            "fact", RAW_TEXT,
            meta={"character_id": character["id"], "user_id": "alice"},
        ))
        status, reply = self.app.dispatch(
            "POST", f"/v1/conversations/{conversation['id']}/messages",
            {"text": "What are my email and IBAN?"}, self.owner,
        )
        self.assertEqual(status, 200)
        # The citation shares the live memory text; the default path stays raw.
        self.assertEqual(reply["citations"][0]["text"], RAW_TEXT)
        self.key = f"{conversation['id']}:{reply['turn']}"

    def _headers(self, subject, roles, tenant="default"):
        token, _ = sign_session(subject, "secret", tenant_id=tenant, roles=roles)
        return {"Authorization": "Bearer " + token}

    def _get(self, headers, query=""):
        return self.app.dispatch(
            "GET", f"/v1/turns/{self.key}/retrieval{query}", None, headers
        )

    @staticmethod
    def _comparable(view):
        candidates = view["candidates"]
        return {
            "ids": [item["memory_id"] for item in candidates],
            "scores": [item["score"] for item in candidates],
            "matched_terms": [item["matched_terms"] for item in candidates],
            "prompt_hash": view["prompt_hash"],
            "trace_id": view["trace_id"],
        }

    def test_operator_view_redacts_text_and_keeps_the_snapshot_shape(self):
        status, default = self._get(self.owner)
        self.assertEqual(status, 200)
        self.assertEqual(default["candidates"][0]["text"], RAW_TEXT)
        self.assertIn(EMAIL, json.dumps(default))
        self.assertIn(IBAN, json.dumps(default))
        self.assertNotIn("redacted", default)
        self.assertNotIn("redaction_policy_version", default)

        status, operator = self._get(self.operator, "?view=operator")
        self.assertEqual(status, 200)
        self.assertIs(operator["redacted"], True)
        self.assertEqual(operator["redaction_policy_version"], policy_version())
        self.assertEqual(
            set(operator) - set(default),
            {"redacted", "redaction_policy_version"},
        )
        self.assertEqual(set(default) - set(operator), set())
        self.assertEqual(set(operator["candidates"][0]),
                         set(default["candidates"][0]))
        serialized = json.dumps(operator)
        self.assertNotIn(EMAIL, serialized)
        self.assertNotIn(IBAN, serialized)
        redacted_text = operator["candidates"][0]["text"]
        self.assertIn("[redacted:email]", redacted_text)
        self.assertIn("[redacted:iban]", redacted_text)
        self.assertEqual(self._comparable(operator), self._comparable(default))
        self.assertEqual(operator["candidates"][0]["components"],
                         default["candidates"][0]["components"])

    def test_the_owner_may_request_the_redacted_view(self):
        status, operator = self._get(self.owner, "?view=operator")
        self.assertEqual(status, 200)
        self.assertIs(operator["redacted"], True)
        self.assertNotIn(EMAIL, json.dumps(operator))
        self.assertNotIn(IBAN, json.dumps(operator))

    def test_non_owner_non_operator_is_refused(self):
        for query in ("?view=operator", ""):
            status, body = self._get(self.other, query)
            self.assertEqual(status, 403)
            self.assertNotIn(EMAIL, json.dumps(body))
            self.assertNotIn(IBAN, json.dumps(body))
        self.assertEqual(
            self._get(self.other, "?view=operator")[1]["error"]["code"],
            "forbidden",
        )

    def test_cross_tenant_turn_is_404_for_both_views(self):
        self.app.repo.save_turn_retrieval({
            "turn_id": "conv_other:1", "tenant_id": "tenant-b",
            "user_id": "carol", "conversation_id": None, "turn": 1,
            "query_hash": "a" * 64, "candidate_count": 0,
            "selected_count": 0, "truncated": False, "dense": False,
            "candidates": [], "created_at": 1.0, "updated_at": 1.0,
        })
        for headers, query in ((self.owner, ""), (self.operator, "?view=operator")):
            status, body = self.app.dispatch(
                "GET", "/v1/turns/conv_other:1/retrieval" + query,
                None, headers,
            )
            self.assertEqual(status, 404)
            self.assertEqual(body["error"]["code"], "not_found")
