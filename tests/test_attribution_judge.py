"""The model-backed judge for the ambiguous grounding band (#867).

The judge is an adapter over the configured ``ModelGateway``. It is wired in
only behind ``LARES_GROUNDING_JUDGE`` and only for sentences whose token
coverage falls in the 0.3-0.6 band. These tests use a fake gateway, so they
also prove that the default path spends no provider call.
"""

import json
import os
import re
import unittest
from unittest import mock

from test_app import make_app

from lares.app import App
from lares.attribution_judge import (
    JUDGE_FAILURES_METRIC,
    ModelAttributionJudge,
)
from lares.grounding import ground_reply
from lares.observability import Metrics
from lares.persona import PersonaSpec

AMBIGUOUS = "You prefer tea over coffee because you grew up in Kyoto."
SUPPORTED = "I remember you prefer tea over coffee."
UNSUPPORTED = "You grew up on Mars."
CANDIDATE_TEXT = "I prefer tea over coffee."


def _spec():
    return PersonaSpec.from_card(
        {
            "name": "Aurelia",
            "description": "A quiet archivist who keeps the household's stories.",
            "personality": "Warm, observant, a little wry.",
            "system_prompt": "You are Aurelia. Stay in character.",
            "first_mes": "You're back.",
            "canon": ["Aurelia keeps the household ledger."],
        }
    )


def _candidate(memory_id="mem_tea", text=CANDIDATE_TEXT, *, selected=True, **extra):
    candidate = {
        "memory_id": memory_id,
        "kind": "preference",
        "text": text,
        "score": 0.42,
        "components": {"trust": 0.8},
        "matched_terms": ["tea"],
        "reason": "lexical",
        "selected": selected,
        "branch_id": "branch_1",
    }
    candidate.update(extra)
    return candidate


def _counter(metrics, name):
    total = 0.0
    for line in metrics.render().splitlines():
        if line.startswith(name) and not line.startswith("#"):
            total += float(line.rsplit(" ", 1)[1])
    return total


class _Gateway:
    """A fake ``ModelGateway`` that records every call."""

    name = "stub"
    provider = "test"

    def __init__(self, *, answer=None, error=None, reply_text=None):
        self.answer = answer
        self.error = error
        self.reply_text = reply_text
        self.calls = []

    def reply(self, spec, memories, user_text, history=()):
        self.calls.append(
            {
                "spec": spec,
                "memories": list(memories),
                "user_text": user_text,
                "history": tuple(history),
            }
        )
        if self.error is not None:
            raise self.error
        if self.reply_text is not None and "attribution judge" not in user_text.lower():
            return self.reply_text
        return self.answer

    def judge_calls(self):
        return [
            call
            for call in self.calls
            if "attribution judge" in call["user_text"].lower()
        ]


class _PickFirstCandidateGateway(_Gateway):
    """Reply with the first candidate id the judge prompt carries."""

    def reply(self, spec, memories, user_text, history=()):
        self.calls.append(
            {
                "spec": spec,
                "memories": list(memories),
                "user_text": user_text,
                "history": tuple(history),
            }
        )
        if "attribution judge" not in user_text.lower():
            return self.reply_text
        ids = re.findall(r'"id": "([^"]+)"', user_text)
        return json.dumps({"memory_id": ids[0] if ids else None})


class ModelAttributionJudgeTests(unittest.TestCase):
    def setUp(self):
        self.spec = _spec()

    def test_a_returned_candidate_id_is_accepted(self):
        gateway = _Gateway(answer=json.dumps({"memory_id": "mem_tea"}))
        judge = ModelAttributionJudge(gateway, self.spec)
        decision = judge(AMBIGUOUS, [_candidate()])
        self.assertEqual(decision, "mem_tea")

    def test_the_prompt_carries_only_the_sentence_and_selected_candidates(self):
        gateway = _Gateway(answer=json.dumps({"memory_id": "mem_tea"}))
        judge = ModelAttributionJudge(gateway, self.spec)
        judge(
            AMBIGUOUS,
            [
                _candidate(tenant_id="tenant-secret", user_id="user-secret"),
                _candidate(
                    "mem_unselected",
                    "unselected secret text",
                    selected=False,
                    tenant_id="tenant-secret",
                    user_id="user-secret",
                ),
            ],
        )
        self.assertEqual(len(gateway.calls), 1)
        call = gateway.calls[0]
        prompt = call["user_text"]
        self.assertIs(call["spec"], self.spec)
        self.assertEqual(call["memories"], [], "the judge sees no retrieval rows")
        self.assertEqual(call["history"], ())
        self.assertIn(AMBIGUOUS, prompt)
        self.assertIn("mem_tea", prompt)
        self.assertIn(CANDIDATE_TEXT, prompt)
        self.assertNotIn("mem_unselected", prompt)
        self.assertNotIn("unselected secret text", prompt)
        self.assertNotIn("tenant-secret", prompt)
        self.assertNotIn("user-secret", prompt)

    def test_an_id_outside_the_candidate_set_is_rejected(self):
        gateway = _Gateway(answer=json.dumps({"memory_id": "mem_invented"}))
        judge = ModelAttributionJudge(gateway, self.spec)
        self.assertIsNone(judge(AMBIGUOUS, [_candidate()]))

    def test_a_null_answer_means_no_support(self):
        gateway = _Gateway(answer=json.dumps({"memory_id": None}))
        judge = ModelAttributionJudge(gateway, self.spec)
        self.assertIsNone(judge(AMBIGUOUS, [_candidate()]))

    def test_a_provider_error_falls_back_to_no_support(self):
        metrics = Metrics()
        gateway = _Gateway(error=RuntimeError("provider is down"))
        judge = ModelAttributionJudge(gateway, self.spec, metrics=metrics)
        self.assertIsNone(judge(AMBIGUOUS, [_candidate()]))
        self.assertEqual(_counter(metrics, JUDGE_FAILURES_METRIC), 1)

    def test_a_timeout_falls_back_to_no_support(self):
        metrics = Metrics()
        gateway = _Gateway(error=TimeoutError("provider timed out"))
        judge = ModelAttributionJudge(gateway, self.spec, metrics=metrics)
        self.assertIsNone(judge(AMBIGUOUS, [_candidate()]))
        self.assertEqual(_counter(metrics, JUDGE_FAILURES_METRIC), 1)



class AttributionJudgeServiceTests(unittest.TestCase):
    def setUp(self):
        self.spec = _spec()

    def _app(self, gateway, flag):
        with mock.patch.dict(os.environ, {"LARES_GROUNDING_JUDGE": flag}):
            return App(gateway=gateway)

    def test_flag_off_keeps_the_no_judge_result_and_makes_no_call(self):
        gateway = _Gateway(answer=json.dumps({"memory_id": "mem_tea"}))
        app = self._app(gateway, "0")
        candidate = _candidate()
        expected = ground_reply(AMBIGUOUS, [candidate])
        record = app._attribution(
            AMBIGUOUS, [candidate], {"mem_tea"}, "branch_1", spec=self.spec
        )
        self.assertEqual(gateway.calls, [])
        self.assertEqual(record["citations"], expected["citations"])
        self.assertEqual(record["grounding"], expected["grounding"])
        self.assertEqual(record["grounding"]["model"], "none")

    def test_flag_on_cites_the_judge_selected_candidate(self):
        gateway = _Gateway(answer=json.dumps({"memory_id": "mem_tea"}))
        app = self._app(gateway, "1")
        record = app._attribution(
            AMBIGUOUS, [_candidate()], {"mem_tea"}, "branch_1", spec=self.spec
        )
        self.assertEqual(len(gateway.calls), 1)
        self.assertEqual(
            [citation["memory_id"] for citation in record["citations"]],
            ["mem_tea"],
        )
        self.assertEqual(record["grounding"]["model"], "ModelAttributionJudge")
        self.assertEqual(record["grounding"]["status"], "grounded")
        self.assertEqual(gateway.calls[0]["memories"], [])

    def test_only_the_ambiguous_sentence_reaches_the_model(self):
        gateway = _Gateway(answer=json.dumps({"memory_id": "mem_tea"}))
        app = self._app(gateway, "1")
        reply = " ".join([SUPPORTED, AMBIGUOUS, UNSUPPORTED])
        app._attribution(
            reply, [_candidate()], {"mem_tea"}, "branch_1", spec=self.spec
        )
        self.assertEqual(len(gateway.calls), 1)
        prompt = gateway.calls[0]["user_text"]
        self.assertIn(AMBIGUOUS, prompt)
        self.assertNotIn(SUPPORTED, prompt)
        self.assertNotIn(UNSUPPORTED, prompt)

    def test_no_candidate_outside_the_prompt_scoped_set_is_visible(self):
        gateway = _Gateway(answer=json.dumps({"memory_id": "mem_tea"}))
        app = self._app(gateway, "1")
        selected = _candidate(tenant_id="tenant-secret", user_id="user-secret")
        unselected = _candidate(
            "mem_unselected", "unselected secret text", selected=False
        )
        outside = _candidate("mem_outside", "outside secret text")
        record = app._attribution(
            AMBIGUOUS,
            [selected, unselected, outside],
            {"mem_tea", "mem_unselected"},
            "branch_1",
            spec=self.spec,
        )
        prompt = gateway.calls[0]["user_text"]
        for secret in (
            "mem_unselected",
            "unselected secret text",
            "mem_outside",
            "outside secret text",
            "tenant-secret",
            "user-secret",
        ):
            self.assertNotIn(secret, prompt)
            self.assertNotIn(secret, json.dumps(record["grounding"]))
        self.assertEqual(record["grounding"]["model"], "ModelAttributionJudge")

    def test_a_provider_error_falls_back_to_the_no_judge_record_and_counts(self):
        gateway = _Gateway(error=TimeoutError("provider timed out"))
        app = self._app(gateway, "1")
        candidate = _candidate()
        expected = ground_reply(AMBIGUOUS, [candidate])
        record = app._attribution(
            AMBIGUOUS, [candidate], {"mem_tea"}, "branch_1", spec=self.spec
        )
        self.assertEqual(len(gateway.calls), 1)
        self.assertEqual(record["citations"], expected["citations"])
        self.assertEqual(record["grounding"], expected["grounding"])
        self.assertEqual(record["grounding"]["model"], "none")
        self.assertEqual(_counter(app.metrics, JUDGE_FAILURES_METRIC), 1)
        self.assertEqual(_counter(app.metrics, "lares_grounding_failed_total"), 0)


class StubGatewayRunTests(unittest.TestCase):
    def test_a_turn_sends_only_the_ambiguous_sentence_to_the_model(self):
        gateway = _PickFirstCandidateGateway(
            reply_text=" ".join([SUPPORTED, AMBIGUOUS, UNSUPPORTED])
        )
        with mock.patch.dict(os.environ, {"LARES_GROUNDING_JUDGE": "1"}):
            app, _, conversation = make_app(gateway=gateway)
        app.post_message(conversation["id"], {"text": CANDIDATE_TEXT})
        gateway.calls.clear()
        reply = app.post_message(conversation["id"], {"text": "Do I like tea?"})
        judge_calls = gateway.judge_calls()
        self.assertEqual(len(judge_calls), 1)
        prompt = judge_calls[0]["user_text"]
        self.assertIn(AMBIGUOUS, prompt)
        self.assertNotIn(SUPPORTED, prompt)
        self.assertNotIn(UNSUPPORTED, prompt)
        self.assertEqual(reply["grounding"]["model"], "ModelAttributionJudge")
        self.assertTrue(reply["citations"])


if __name__ == "__main__":
    unittest.main()
