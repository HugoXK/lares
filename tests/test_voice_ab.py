"""#27 P24g: the voice A/B harness reports style, canon and cost deltas."""

import unittest
from typing import Any, Dict, Iterator
from unittest import mock

from lares.app import App
from lares.decision import DECISION_EVENT_TYPE, DecisionRecord, record_decision
from lares.errors import ApiError
from lares.llm import DeterministicGateway
from lares.repository import STYLE_FEATURES, InMemoryRepository, compute_style_vector
from lares.usage import ObservedGateway, PriceBook, UsageRecorder
from lares.voice_ab import (
    ARM_BASELINE,
    ARM_EXEMPLARS,
    _exemplar_decision,
    run_voice_ab,
    score_style,
)

NOW = 1_700_000_000.0
CARD = {"name": "Aurelia", "system_prompt": "You are Aurelia, a dry-witted archivist."}
IN_VOICE = "Keep your voice down. No. Not here."
FLAT = "I am unable to provide an answer to that question at this time."
OUT_OF_CHARACTER = "As an AI, I cannot answer that."
CASES = [{"id": "market", "scene": "market", "text": "What did you see at the market?"}]
CANON = {"must_not_contain": ["As an AI"]}


class ScriptedGateway:
    """A gateway with one fixed reply that records what the prompt carried."""

    name, provider = "scripted", "scripted"

    def __init__(self, text: str) -> None:
        self.text, self.exemplar_counts = text, []

    def reply(self, spec: Any, memories: Any, user_text: str, history: Any = ()) -> str:
        self.exemplar_counts.append(len(getattr(spec, "voice_exemplars", None) or ()))
        return self.text

    def stream_reply(self, spec: Any, memories: Any, user_text: str, history: Any = ()) -> Iterator[str]:
        yield self.text


class BlockingApp:
    """An arm whose card canon blocks the reply the harness came to measure."""

    policy_version, model_version = "test-policy", "test-model"

    def __init__(self, repo: InMemoryRepository) -> None:
        self.repo = repo

    def create_conversation(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return {"id": "conv_blocked"}

    def post_message(self, conversation_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        violation = {"rule_id": "canon_0001", "severity": "hard", "evidence_span": "As an AI"}
        raise ApiError(422, "canon_violation", "blocked", extra={"violations": [violation]})


def _bank(consent: bool = True):
    repo = InMemoryRepository()
    app = App(repository=repo, gateway=DeterministicGateway(), clock=lambda: NOW)
    character_id = app.create_character({"card": dict(CARD)})["id"]
    repo.save_exemplar({
        "id": "ex1", "character_id": character_id, "scene_tags": ["market"], "text": IN_VOICE,
        "source": "approved", "consent": consent, "style_json": compute_style_vector(IN_VOICE),
    })
    return repo, character_id


def _arms(repo, character_id, *, baseline_text, augmented_text, ledger=True):
    gateways = {ARM_BASELINE: ScriptedGateway(baseline_text), ARM_EXEMPLARS: ScriptedGateway(augmented_text)}
    recorder = UsageRecorder(repo, price_book=PriceBook(entries=repo.list_model_prices()))
    wrap = (lambda gateway: ObservedGateway(gateway, recorder)) if ledger else (lambda gateway: gateway)
    baseline = App(repository=repo, gateway=wrap(gateways[ARM_BASELINE]), clock=lambda: NOW)
    augmented = App(repository=repo, gateway=wrap(gateways[ARM_EXEMPLARS]), clock=lambda: NOW,
                    voice_exemplar_characters=(character_id,), voice_exemplar_max_tokens=256)
    return baseline, augmented, gateways


def _run(character_id, baseline, augmented, **kwargs):
    defaults = {"cases": CASES, "now": NOW, "target_style": compute_style_vector(IN_VOICE)}
    return run_voice_ab(character_id=character_id, baseline=baseline, augmented=augmented,
                        **{**defaults, **kwargs})


class ScoreStyleTests(unittest.TestCase):
    def test_mismatches_explain_the_similarity(self):
        target = compute_style_vector(IN_VOICE)
        scored, exact = score_style(FLAT, target), score_style(IN_VOICE, target)
        gaps = [item["gap"] for item in scored["mismatches"]]
        self.assertEqual(scored, score_style(FLAT, target))
        self.assertEqual((exact["similarity"], exact["mismatches"][0]["gap"]), (1.0, 0.0))
        self.assertEqual(gaps, sorted(gaps, reverse=True))
        self.assertLess(scored["similarity"], 1.0)
        self.assertTrue(all(item["feature"] in STYLE_FEATURES for item in scored["mismatches"]))


class VoiceAbTests(unittest.TestCase):
    def test_report_carries_style_canon_and_cost_deltas(self):
        repo, character_id = _bank()
        baseline, augmented, gateways = _arms(repo, character_id, baseline_text=FLAT, augmented_text=IN_VOICE)
        report = _run(character_id, baseline, augmented, canon=CANON)
        deltas, case = report["deltas"], report["cases"][0]
        self.assertEqual(report["case_count"], 1)
        self.assertGreater(deltas["style_similarity"], 0.0)
        self.assertEqual(deltas["canon_violations"], 0)
        self.assertGreater(deltas["exemplar_tokens"], 0)
        self.assertEqual(report["arms"][ARM_BASELINE]["exemplar_tokens"], 0)
        self.assertEqual((gateways[ARM_BASELINE].exemplar_counts, gateways[ARM_EXEMPLARS].exemplar_counts), ([0], [1]))
        self.assertEqual(case[ARM_EXEMPLARS]["usage_source"], "ledger")
        self.assertNotEqual(case[ARM_BASELINE]["conversation_id"], case[ARM_EXEMPLARS]["conversation_id"])

    def test_a_canon_regression_is_reported_without_evidence_text(self):
        repo, character_id = _bank()
        baseline, augmented, _ = _arms(repo, character_id, baseline_text=FLAT, augmented_text=OUT_OF_CHARACTER)
        report = _run(character_id, baseline, augmented, canon=CANON)
        found = report["cases"][0][ARM_EXEMPLARS]["canon_violations"]
        self.assertEqual(report["deltas"]["canon_violations"], 1)
        self.assertEqual(sorted(found[0]), ["rule_id", "severity"])
        self.assertEqual(found[0]["severity"], "hard")

    def test_an_unconsented_bank_is_never_injected(self):
        repo, character_id = _bank(consent=False)
        baseline, augmented, gateways = _arms(repo, character_id, baseline_text=FLAT,
                                              augmented_text=IN_VOICE, ledger=False)
        report = _run(character_id, baseline, augmented)
        self.assertEqual(report["deltas"]["exemplar_tokens"], 0)
        self.assertEqual(gateways[ARM_EXEMPLARS].exemplar_counts, [0])

    def test_a_missing_ledger_is_unknown_never_zero(self):
        repo, character_id = _bank()
        baseline, augmented, _ = _arms(repo, character_id, baseline_text=FLAT,
                                       augmented_text=IN_VOICE, ledger=False)
        report = _run(character_id, baseline, augmented)
        self.assertEqual(report["cases"][0][ARM_BASELINE]["usage_source"], "unavailable")
        self.assertIsNone(report["arms"][ARM_BASELINE]["prompt_tokens"])
        self.assertIsNone(report["deltas"]["cost_micros"])

    def test_a_blocked_turn_is_a_canon_outcome_not_a_crash(self):
        repo, character_id = _bank()
        baseline, _augmented, _ = _arms(repo, character_id, baseline_text=FLAT, augmented_text=IN_VOICE)
        report = _run(character_id, baseline, BlockingApp(repo))
        arm = report["cases"][0][ARM_EXEMPLARS]
        self.assertTrue(arm["blocked"])
        self.assertIsNone(arm["style_similarity"])
        self.assertIsNone(report["deltas"]["style_similarity"])
        self.assertEqual(report["deltas"]["canon_violations"], 1)

    def test_every_run_leaves_one_auditable_decision(self):
        repo, character_id = _bank()
        baseline, augmented, _ = _arms(repo, character_id, baseline_text=FLAT, augmented_text=IN_VOICE)
        report = _run(character_id, baseline, augmented)
        runs = [event["payload"] for event in repo.list_events(event_type=DECISION_EVENT_TYPE, limit=100)
                if (event.get("payload") or {}).get("action") == "voice_ab"]
        self.assertEqual(len(runs), 1)
        self.assertEqual((runs[0]["subject"], runs[0]["outcome"], runs[0]["decision_id"]),
                         (character_id, "style_improved", report["decision_id"]))
        self.assertIn("style_similarity", runs[0]["scores"])

    def test_a_canon_improvement_is_not_a_regression(self):
        repo, character_id = _bank()
        baseline, augmented, _ = _arms(repo, character_id,
                                       baseline_text=OUT_OF_CHARACTER, augmented_text=IN_VOICE)
        report = _run(character_id, baseline, augmented, canon=CANON)
        self.assertEqual(report["deltas"]["canon_violations"], -1)
        runs = [event["payload"] for event in repo.list_events(event_type=DECISION_EVENT_TYPE, limit=100)
                if (event.get("payload") or {}).get("action") == "voice_ab"]
        self.assertEqual(runs[0]["outcome"], "canon_improved")

    def test_an_exemplar_decision_survives_many_newer_events(self):
        repo, character_id = _bank()
        record_decision(repo, DecisionRecord.build(
            tenant_id="default", actor="system", action="voice_exemplars",
            subject=character_id, inputs={"character_id": character_id},
            policy_version="p1", model_version="m1",
            scores={"selected_tokens": 58.0}, outcome="selected",
            trace_id="tr_1",
        ), session_id="conv_test")
        for index in range(60):
            record_decision(repo, DecisionRecord.build(
                tenant_id="default", actor="system", action="memory_write",
                subject="chr_other", inputs={"index": index},
                policy_version="p1", model_version="m1",
                scores={"count": 1.0}, outcome="written",
                trace_id="tr_%d" % index,
            ), session_id="conv_test")
        scores = _exemplar_decision(repo, "conv_test", character_id)
        self.assertEqual(scores, {"selected_tokens": 58.0})

    def test_a_missing_exemplar_decision_is_unknown_not_zero(self):
        repo, character_id = _bank()
        baseline, augmented, _ = _arms(repo, character_id, baseline_text=FLAT,
                                       augmented_text=IN_VOICE, ledger=False)
        with mock.patch("lares.service.record_decision", return_value=None):
            report = _run(character_id, baseline, augmented)
        self.assertEqual(report["cases"][0][ARM_BASELINE]["exemplar_tokens"], 0)
        self.assertIsNone(report["cases"][0][ARM_EXEMPLARS]["exemplar_tokens"])
        self.assertIsNone(report["deltas"]["exemplar_tokens"])

    def test_unusable_inputs_are_refused(self):
        repo, character_id = _bank()
        baseline, augmented, _ = _arms(repo, character_id, baseline_text=FLAT, augmented_text=IN_VOICE)
        refused = ({"cases": []}, {"cases": [{"text": "   "}]}, {"target_style": {}})
        for override in refused:
            with self.assertRaises(ValueError):
                _run(character_id, baseline, augmented, **override)
