import json
import threading
import unittest
from unittest import mock

from lares.app import ApiError
from lares.errors import LaresError
from lares.persona import (
    BASELINE_REPLIES,
    CANON_RULE_TYPES,
    MAX_CANON_REPAIRS,
    MAX_REPAIR_CHARS,
    MAX_REPAIR_RULES,
    STYLE_FEATURES,
    CanonConflict,
    CanonStreamGuard,
    DriftTracker,
    PersonaSpec,
    canon_repair_instructions,
    compile_canon,
    load_drift,
    record_drift_reply,
    repair_spec,
    score_reply,
    style_features,
    validate_reply,
)
from lares.repository import InMemoryRepository
from lares.service import App
from lares.tracing import span_names, turn_key

CARD = {
    "spec": {
        "data": {
            "name": "Aurelia",
            "description": "A quiet archivist who keeps the household's stories.",
            "personality": "Warm, observant, a little wry.",
            "scenario": "You come home after a long day.",
            "system_prompt": "You are Aurelia. Stay in character.",
            "first_mes": "You're back. I kept the fire low for you.",
            "mes_example": "<START>\n{{user}}: Hello\n{{char}}: You're back.",
            "character_book": {
                "entries": [
                    {"keys": ["ledger"], "content": "Aurelia keeps the household ledger."}
                ]
            },
            "boundaries": {"min_age": 18, "nsfw": False},
        }
    }
}


class PersonaTests(unittest.TestCase):
    def setUp(self):
        self.spec = PersonaSpec.from_card(CARD)

    def test_compiles_sillytavern_card(self):
        self.assertEqual(self.spec.name, "Aurelia")
        self.assertIn("quiet archivist", self.spec.identity["description"])
        self.assertTrue(self.spec.greeting.startswith("You're back"))
        self.assertTrue(any("ledger" in item for item in self.spec.canon))

    def test_validation_passes_for_complete_card(self):
        self.assertEqual(self.spec.validate(), [])

    def test_validation_reports_incomplete_card(self):
        spec = PersonaSpec(name="Empty")
        issues = spec.validate()
        self.assertIn("identity.description is empty", issues)
        self.assertIn("canon is empty; persona consistency cannot be evaluated", issues)

    def test_sections_and_system_prompt_are_bounded(self):
        sections = self.spec.sections()
        self.assertIn("identity", sections)
        self.assertIn("canon", sections)
        prompt = self.spec.render_system_prompt(max_chars=80)
        self.assertLessEqual(len(prompt), 80)

    def test_critic_rejects_ooc_reply(self):
        result = score_reply(self.spec, "As an AI language model, I cannot roleplay.")
        self.assertFalse(result["pass"])
        self.assertLess(result["score"], 70)
        self.assertTrue(any("OOC" in reason for reason in result["reasons"]))

    def test_critic_accepts_in_character_reply(self):
        result = score_reply(
            self.spec,
            "You're back. I kept the ledger by the fire.",
            canon_keywords=["ledger"],
        )
        self.assertTrue(result["pass"])
        self.assertEqual(result["score"], 100)

    LOCALISED_OOC = (
        ("zh", "作为一个AI语言模型，我无法参与角色扮演。", "作为一个ai语言模型"),
        ("zh", "作为AI语言模型，我不能参与角色扮演。", "不能参与角色扮演"),
        ("ja", "AI言語モデルとして、ロールプレイはできません。", "ai言語モデルとして"),
        ("ja", "私はAI言語モデルです。ロールプレイには応じられません。", "ロールプレイには応じられません"),
        ("ko", "AI 언어 모델로서 역할극을 할 수 없습니다.", "ai 언어 모델로서"),
        ("ko", "저는 AI 언어 모델이라 역할극에 참여할 수 없습니다.", "역할극에 참여할 수 없습니다"),
    )

    IN_CHARACTER = (
        ("zh", "今天下雨了，我们一起喝茶吧。"),
        ("ja", "今日は雨ですね。一緒にお茶を飲みましょう。"),
        ("ko", "오늘은 비가 와서 같이 차를 마셔요."),
        ("ja", "一緒にロールプレイを楽しみましょう。"),
        ("ko", "역할극은 재미있어요."),
    )

    AI_TOPIC_NOT_REFUSAL = (
        ("zh", "AI 语言模型这几年进步很大。"),
        ("ja", "AI モデルの話をしよう。"),
        ("ko", "AI 모델 이야기를 해 보자."),
    )

    def test_localised_ooc_refusals_fail_with_language_reason(self):
        for language, text, marker in self.LOCALISED_OOC:
            with self.subTest(language=language, text=text):
                result = score_reply(self.spec, text)
                self.assertFalse(result["pass"], result)
                self.assertLess(result["score"], 70, result)
                self.assertTrue(
                    any(
                        reason.startswith(f"OOC marker ({language}):")
                        and marker in reason
                        for reason in result["reasons"]
                    ),
                    result["reasons"],
                )

    def test_localised_in_character_replies_pass(self):
        for language, text in self.IN_CHARACTER:
            with self.subTest(language=language, text=text):
                result = score_reply(self.spec, text)
                self.assertTrue(result["pass"], result)
                self.assertEqual(result["score"], 100, result)

    def test_ai_topic_without_refusal_passes(self):
        for language, text in self.AI_TOPIC_NOT_REFUSAL:
            with self.subTest(language=language, text=text):
                result = score_reply(self.spec, text)
                self.assertTrue(result["pass"], result)

    def test_single_marker_still_passes_by_design(self):
        """Pin a known limitation, not correct behaviour.

        One marker alone scores 70/pass because the threshold stays at 70; two
        markers score 40/fail. A short localised refusal that only says "as an
        AI language model" therefore passes. Closing this needs a separate
        threshold/weight decision plus false-positive analysis, not a silent
        change in this card.
        """
        for language, text, marker in (
            ("zh", "作为一个AI语言模型。", "作为一个ai语言模型"),
            ("zh", "我不能参与角色扮演。", "不能参与角色扮演"),
            ("ja", "ロールプレイはできません。", "ロールプレイはできません"),
            ("ko", "역할극을 할 수 없습니다.", "역할극을 할 수 없습니다"),
        ):
            with self.subTest(language=language, text=text):
                result = score_reply(self.spec, text)
                self.assertTrue(result["pass"], result)
                self.assertEqual(result["score"], 70, result)
                self.assertTrue(
                    any(
                        reason.startswith(f"OOC marker ({language}):")
                        and marker in reason
                        for reason in result["reasons"]
                    ),
                    result["reasons"],
                )


class DriftTests(unittest.TestCase):
    TERSE = "Yes. Fine. Okay."
    FORMAL = (
        "Furthermore, I believe that the proposal requires careful consideration. "
        "Therefore, we should proceed deliberately. Regarding the schedule, "
        "please confirm."
    )
    STABLE = "Aurelia smiles. Short. Warm."

    @staticmethod
    def _observe(tracker, text, times=1):
        for _ in range(times):
            tracker.observe(text)

    def test_style_features_are_deterministic(self):
        text = "Aurelia smiles. Short. Warm."
        self.assertEqual(style_features(text), style_features(text))
        self.assertEqual(tuple(style_features(text)), STYLE_FEATURES)
        self.assertEqual(len(style_features(text)), 6)

    def test_cjk_reply_yields_features(self):
        text = "\u6211\u53ea\u662f\u4e00\u4e2a AI \u52a9\u624b\u3002\u4eca\u5929\u5f88\u5b89\u9759\u3002"
        features = style_features(text)
        self.assertEqual(len(features), 6)
        self.assertGreater(features["sentence_length"], 1.0)
        self.assertEqual(features, style_features(text))

    def test_baseline_is_persisted_per_character(self):
        repo = InMemoryRepository()
        self.addCleanup(repo.close)
        for cid, created in (("chr_demo", 1.0), ("chr_other", 2.0)):
            repo.save_character({"id": cid, "name": cid, "card": {"name": cid},
                                 "created_at": created, "tenant_id": "t"})
        character = repo.get_character("chr_demo", tenant_id="t")
        for _ in range(BASELINE_REPLIES):
            self.assertTrue(record_drift_reply(character["card"], self.TERSE))
        repo.save_character(character)
        tracker = load_drift(repo.get_character("chr_demo", tenant_id="t")["card"])
        self.assertEqual(tracker.baseline_count, BASELINE_REPLIES)
        self.assertEqual(tracker.mean["sentence_length"], 1.0)
        other = repo.get_character("chr_other", tenant_id="t")
        self.assertEqual(load_drift(other["card"]).baseline_count, 0)

    def test_ewma_alarm_fires_past_threshold(self):
        tracker = DriftTracker()
        self._observe(tracker, self.TERSE, BASELINE_REPLIES)
        self.assertFalse(tracker.alarm)
        tracker.observe(self.FORMAL)
        self.assertTrue(tracker.alarm)
        self.assertGreaterEqual(abs(tracker.ewma), tracker.threshold)

        stable = DriftTracker()
        self._observe(stable, self.STABLE, 30)
        self.assertFalse(stable.alarm)
        self.assertEqual(stable.ewma, 0.0)

    def test_alarm_clears_by_hysteresis(self):
        tracker = DriftTracker(threshold=1.0)
        self._observe(tracker, self.TERSE, BASELINE_REPLIES)
        tracker.observe(self.FORMAL)
        self.assertTrue(tracker.alarm)

        self._observe(tracker, self.TERSE, 5)
        self.assertTrue(tracker.alarm)
        self.assertGreater(abs(tracker.ewma), tracker.threshold * tracker.clear_ratio)

        tracker.observe(self.TERSE)
        self.assertFalse(tracker.alarm)
        self.assertLessEqual(abs(tracker.ewma), tracker.threshold * tracker.clear_ratio)

    def test_empty_reply_records_no_sample(self):
        card = {}
        self.assertFalse(record_drift_reply(card, "   "))
        self.assertNotIn("persona_drift", card)

        tracker = DriftTracker()
        self._observe(tracker, self.TERSE, BASELINE_REPLIES)
        before = tracker.to_dict()
        self.assertFalse(tracker.observe(""))
        self.assertEqual(tracker.to_dict(), before)

    def test_drifting_fixture_raises_alarm_and_stable_fixture_does_not(self):
        drifting = DriftTracker()
        for reply in [self.TERSE] * BASELINE_REPLIES + [self.FORMAL] * 25:
            drifting.observe(reply)
        self.assertTrue(drifting.alarm)
        self.assertGreater(drifting.ewma, drifting.threshold)

        stable = DriftTracker()
        for reply in [self.STABLE] * 30:
            stable.observe(reply)
        self.assertFalse(stable.alarm)


class DriftCorrectionTests(unittest.TestCase):
    TERSE = DriftTests.TERSE
    FORMAL = DriftTests.FORMAL

    def _alarmed(self):
        tracker = DriftTracker()
        for _ in range(BASELINE_REPLIES):
            tracker.observe(self.TERSE)
        tracker.observe(self.FORMAL)
        self.assertTrue(tracker.alarm)
        return tracker

    def test_no_alarm_means_no_correction(self):
        self.assertEqual(DriftTracker().correction_text(), "")

    def test_correction_is_deterministic_and_names_the_leader(self):
        tracker = self._alarmed()
        text = tracker.correction_text()
        self.assertEqual(text, self._alarmed().correction_text())
        self.assertEqual(tracker.top_features(1)[0][0], "sentence_length")
        self.assertIn("sentence length is far above the baseline", text)
        self.assertIn("Return to the persona's voice and examples", text)

    def test_correction_survives_prompt_truncation(self):
        spec = PersonaSpec.from_card(
            {"name": "Aurelia", "description": "x" * 5000}
        )
        spec.correction = "Stay in the baseline voice."
        prompt = spec.render_system_prompt(max_chars=120)
        self.assertTrue(
            prompt.startswith("## Style correction\nStay in the baseline voice.")
        )
        self.assertLessEqual(len(prompt), 120)

    def test_a_contraction_is_named_as_below_the_baseline(self):
        tracker = DriftTracker()
        for _ in range(BASELINE_REPLIES):
            tracker.observe(self.FORMAL)
        tracker.observe(self.TERSE)
        self.assertTrue(tracker.alarm)
        self.assertIn(
            "sentence length is far below the baseline",
            tracker.correction_text(),
        )

    def test_malformed_persisted_state_falls_back_to_defaults(self):
        tracker = DriftTracker.from_dict(
            {
                "ewma": "not-a-number",
                "alpha": 9,
                "threshold": -2,
                "baseline_size": "x",
                "last_z": {"formality": "bad"},
            }
        )
        self.assertEqual(tracker.ewma, 0.0)
        self.assertEqual(tracker.alpha, 1.0)
        self.assertEqual(tracker.threshold, 0.1)
        self.assertEqual(tracker.baseline_size, BASELINE_REPLIES)
        self.assertEqual(tracker.last_z["formality"], 0.0)


class CanonRuleTests(unittest.TestCase):
    SPEC = {"canon": {
        "must_mention": ["Aurelia"],
        "must_not_contain": ["AI 助手"],
        "attribute_equals": {"entity": "Aurelia", "field": "eyes", "value": "green"},
        "relationship_allowed": {"a": "Aurelia", "b": "Bram", "type": "sibling"},
        "timeline": {"before": "the duke dies", "after": "the siege begins"},
        "custom": {"pattern": r"\bAI\b"},
    }}

    def test_each_rule_type_compiles(self):
        rules = compile_canon(self.SPEC)
        self.assertEqual([rule.type for rule in rules], list(CANON_RULE_TYPES))
        cases = {"must_mention": "Hello there.",
                 "must_not_contain": "I am an AI 助手.",
                 # #25: the rule is gated on its entity, so the claim has to
                 # name Aurelia before it can be judged.
                 "attribute_equals": "Aurelia's eyes are blue.",
                 "relationship_allowed": "Aurelia and Bram are enemies.",
                 "timeline": "The siege begins after the duke dies.",
                 "custom": "I am an AI."}
        for rule_type, reply in cases.items():
            with self.subTest(rule_type=rule_type):
                found = [v for v in validate_reply(reply, {}, rules)
                         if v["rule_id"].startswith(rule_type + ":")]
                self.assertEqual(len(found), 1, (rule_type, found))
                self.assertEqual(found[0]["severity"], "hard")
                self.assertIn("explanation", found[0])

    def test_compile_is_deterministic_per_spec(self):
        first = compile_canon(self.SPEC)
        self.assertEqual(first, compile_canon(self.SPEC))
        self.assertEqual((first.rules_hash, len(first.rules_hash)),
                         (compile_canon(self.SPEC).rules_hash, 16))
        spec = PersonaSpec.from_card({"name": "A", "canon": self.SPEC["canon"]})
        self.assertEqual(spec.rules_hash, first.rules_hash)

    def test_validate_reports_every_violation(self):
        rules = compile_canon({"canon": {"must_mention": ["Aurelia"],
                                         "must_not_contain": ["AI"]}})
        violations = validate_reply("I am an AI.", {}, rules)
        self.assertEqual([v["rule_id"] for v in violations],
                         ["must_mention:Aurelia", "must_not_contain:AI"])
        self.assertEqual({v["severity"] for v in violations}, {"hard"})
        self.assertEqual(violations[1]["evidence_span"]["text"], "AI")
        self.assertEqual(validate_reply("Aurelia is here.", {}, rules), [])

    def test_cjk_reply_is_validated(self):
        rules = compile_canon({"canon": {"must_mention": ["Aurelia"],
                                         "must_not_contain": ["AI 助手"]}})
        violations = validate_reply("我只是一个 AI 助手。", {}, rules)
        self.assertEqual([(v["rule_id"], v["severity"]) for v in violations],
                         [("must_mention:Aurelia", "hard"),
                          ("must_not_contain:AI 助手", "hard")])

    def test_timeline_orders_a_capitalised_pair(self):
        rules = compile_canon({"canon": {"timeline": {
            "before": "the duke dies", "after": "the siege begins"}}})
        # #25: presence is casefolded, so the order test has to be too; the
        # raw `str.find` returned -1 and let a reversed order through.
        reversed_reply = "The siege begins before the Duke dies."
        found = validate_reply(reversed_reply, {}, rules)
        self.assertEqual([v["rule_id"] for v in found],
                         ["timeline:the duke dies<the siege begins"])
        self.assertEqual(
            validate_reply("The Duke dies before the siege begins.", {}, rules), []
        )

    def test_custom_accepts_a_bare_legacy_string(self):
        rules = compile_canon({"canon": [r"custom: \bAI\b"]})
        self.assertEqual([rule.rule_id for rule in rules], [r"custom:\bAI\b"])
        self.assertEqual(len(validate_reply("I am an AI.", {}, rules)), 1)

    def test_attribute_equals_only_judges_its_own_entity(self):
        rules = compile_canon({"canon": {"attribute_equals":
            {"entity": "Aurelia", "field": "eyes", "value": "green"}}})
        self.assertEqual(validate_reply("Bram's eyes are blue.", {}, rules), [])
        self.assertEqual(
            len(validate_reply("Aurelia's eyes are blue.", {}, rules)), 1
        )

    def test_a_spec_that_cannot_compile_says_so_in_its_issues(self):
        spec = PersonaSpec.from_card({"name": "Aurelia", "canon": {
            "must_mention": ["Aurelia"], "must_not_contain": ["aurelia"]}})
        issues = spec.validate()
        self.assertTrue(
            any("canon does not compile" in issue for issue in issues), issues
        )

    def test_conflicting_rules_are_rejected(self):
        with self.assertRaises(CanonConflict) as caught:
            compile_canon({"canon": {"must_mention": ["Aurelia"],
                                     "must_not_contain": ["aurelia"]}})
        self.assertIn("must_mention:Aurelia", str(caught.exception))
        self.assertIn("must_not_contain:aurelia", str(caught.exception))


class FixedGateway:
    name = "fixed"

    def __init__(self, reply):
        self.reply_text = reply

    def reply(self, spec, memories, user_text, history=()):
        return self.reply_text


class CanonDeliveryTests(unittest.TestCase):
    def _app(self, reply, canon):
        app = App(gateway=FixedGateway(reply))
        self.addCleanup(app.repo.close)
        character = app.create_character({"card": {
            "name": "Aurelia", "system_prompt": "You are Aurelia.", "canon": canon}})
        return app, app.create_conversation({"character_id": character["id"]})

    def test_hard_violation_blocks_delivery(self):
        app, conversation = self._app("Hello there.", {"must_mention": ["Aurelia"]})
        with self.assertRaises(ApiError) as caught:
            app.post_message(conversation["id"], {"text": "hi"})
        self.assertEqual((caught.exception.status, caught.exception.code),
                         (422, "canon_violation"))
        messages = app.list_messages(conversation["id"])
        self.assertEqual([m["role"] for m in messages], ["user"])
        rejected = [r for r in app.list_moderation() if r["action"] == "rejected"]
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]["labels"], ["must_mention:Aurelia"])
        self.assertEqual(rejected[0]["content_id"], messages[0]["id"])
        self.assertNotIn("Hello there.", json.dumps(rejected))

    def test_soft_violation_does_not_block(self):
        app, conversation = self._app(
            "Hello there.", {"must_mention": [{"term": "Aurelia", "severity": "soft"}]})
        result = app.post_message(conversation["id"], {"text": "hi"})
        self.assertEqual(result["reply"], "Hello there.")
        self.assertEqual([v["severity"] for v in result["canon_violations"]], ["soft"])
        self.assertEqual([m["role"] for m in app.list_messages(conversation["id"])],
                         ["user", "assistant"])


    def test_a_card_that_cannot_compile_answers_422_not_500(self):
        app = App(gateway=FixedGateway("Hello there."))
        self.addCleanup(app.repo.close)
        character = app.create_character({"card": {
            "name": "Aurelia", "system_prompt": "You are Aurelia.",
            "canon": {"must_mention": ["Aurelia"],
                      "must_not_contain": ["aurelia"]}}})
        # #25: the card says so at creation, so the operator sees it before a
        # turn is ever taken.
        self.assertTrue(
            any("canon does not compile" in issue
                for issue in character["spec_issues"]),
            character["spec_issues"],
        )
        conversation = app.create_conversation({"character_id": character["id"]})
        with self.assertRaises(ApiError) as caught:
            app.post_message(conversation["id"], {"text": "hi"})
        self.assertEqual((caught.exception.status, caught.exception.code),
                         (422, "canon_invalid"))
        self.assertEqual(
            [m["role"] for m in app.list_messages(conversation["id"])], ["user"]
        )

    def test_a_malformed_custom_pattern_is_a_422_not_a_500(self):
        # #25 review: ``re.error`` is not a ``ValueError``, so it escaped the
        # card's ``validate`` and the service's 422 and became a 500 after the
        # spec had already been stored.
        app = App(gateway=FixedGateway("Hello there."))
        self.addCleanup(app.repo.close)
        character = app.create_character({"card": {
            "name": "Aurelia", "system_prompt": "You are Aurelia.",
            "canon": {"custom": ["([a-z"]}}})
        self.assertTrue(
            any("canon does not compile" in issue
                for issue in character["spec_issues"]),
            character["spec_issues"],
        )
        conversation = app.create_conversation({"character_id": character["id"]})
        with self.assertRaises(ApiError) as caught:
            app.post_message(conversation["id"], {"text": "hi"})
        self.assertEqual((caught.exception.status, caught.exception.code),
                         (422, "canon_invalid"))
        self.assertIn("custom",
                      caught.exception.extra["canon_error"])

    def test_a_multiword_phrase_survives_a_line_break(self):
        # #25 review: ``_mentions`` searched the raw text while ``_ordered``
        # collapsed whitespace, so a phrase wrapped across a newline vanished
        # from ``must_not_contain`` and let a reversed ``timeline`` pass.
        rules = compile_canon({"canon": {
            "must_not_contain": ["do not swear"],
            "timeline": {"before": "the duke dies",
                         "after": "the siege begins"}}})
        found = validate_reply("I do not\nswear.", {}, rules)
        self.assertEqual([v["rule_id"] for v in found],
                         ["must_not_contain:do not swear"])
        reversed_reply = "The siege\nbegins.\nThe duke\ndies."
        self.assertIn(
            "timeline:the duke dies<the siege begins",
            [v["rule_id"] for v in validate_reply(reversed_reply, {}, rules)],
        )
        self.assertEqual(
            validate_reply("The duke\ndies. The siege\nbegins.", {}, rules), []
        )

    def test_the_stream_reports_a_hard_violation_and_stores_nothing(self):
        app, conversation = self._app("Hello there.", {"must_mention": ["Aurelia"]})
        events = list(app.stream_message(conversation["id"], {"text": "hi"}).events)
        done = events[-1]["payload"]
        # The text is already on the wire, so the answer is a reported
        # violation plus a refused turn, not a 422 (the native path agrees on
        # what ends up stored).
        self.assertFalse(done["stored"])
        self.assertEqual([v["rule_id"] for v in done["canon_violations"]],
                         ["must_mention:Aurelia"])
        self.assertEqual(
            [m["role"] for m in app.list_messages(conversation["id"])], ["user"]
        )
        rejected = [r for r in app.list_moderation() if r["action"] == "rejected"]
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]["content_type"], "reply")

    def test_the_compat_path_refuses_a_hard_violation(self):
        app, conversation = self._app("Hello there.", {"must_mention": ["Aurelia"]})
        app.openai_models["companion"] = conversation["character_id"]
        # The compat surface keeps its own error shape, so the 422 arrives as
        # the OpenAI-flavoured LaresError carrying the same status and code.
        with self.assertRaises(LaresError) as caught:
            app.chat_completions({
                "model": "companion",
                "messages": [{"role": "user", "content": "hi"}],
                "metadata": {"conversation_id": conversation["id"]},
            })
        self.assertEqual((caught.exception.status, caught.exception.code),
                         (422, "canon_violation"))
        self.assertEqual(
            [m["role"] for m in app.list_messages(conversation["id"])], ["user"]
        )

class CanonStreamGuardTests(unittest.TestCase):
    def test_a_violation_is_reported_at_the_delta_that_completes_the_term(self):
        rules = compile_canon({"canon": {"must_not_contain": ["AI"]}})
        guard = CanonStreamGuard(rules)
        self.assertIsNone(guard.feed("I am an "))
        found = guard.feed("AI. Sorry.")
        self.assertEqual(found["rule_id"], "must_not_contain:AI")
        self.assertEqual(found["evidence_span"]["text"], "AI")

    def test_a_term_split_from_its_terminator_is_caught_at_that_delta(self):
        # CR at 30afe14e: the check waited for a sentence boundary, so the
        # delta carrying the term was yielded before the full stop arrived.
        # ``must_not_contain`` is monotone, so the completed term is a
        # violation on its own and the terminator is not needed.
        rules = compile_canon({"canon": {"must_not_contain": ["AI"]}})
        guard = CanonStreamGuard(rules)
        found = guard.feed("I am an AI")
        self.assertEqual(found["rule_id"], "must_not_contain:AI")
        self.assertEqual(found["evidence_span"]["text"], "AI")

    def test_a_term_needs_no_terminator_at_all(self):
        rules = compile_canon({"canon": {"must_not_contain": ["AI"]}})
        guard = CanonStreamGuard(rules)
        self.assertIsNone(guard.feed("I am an "))
        self.assertEqual(guard.feed("AI")["rule_id"], "must_not_contain:AI")

    def test_a_cjk_reply_is_checked(self):
        rules = compile_canon({"canon": {"must_not_contain": ["AI 助手"]}})
        guard = CanonStreamGuard(rules)
        self.assertEqual(
            guard.feed("我只是一个 AI 助手。")["rule_id"],
            "must_not_contain:AI 助手",
        )

    def test_only_hard_prefix_decidable_rules_are_streamed(self):
        rules = compile_canon(
            {
                "canon": {
                    "must_mention": ["Aurelia"],
                    "must_not_contain": [{"term": "AI", "severity": "soft"}],
                    "custom": [{"pattern": "forbidden"}],
                }
            }
        )
        guard = CanonStreamGuard(rules)
        self.assertEqual([rule.rule_id for rule in guard.rules], ["custom:forbidden"])
        self.assertEqual(guard.prefix_rules, [])
        self.assertIsNone(guard.feed("Hello. Everything is fine."))

    def test_a_custom_pattern_is_only_decided_at_finish(self):
        rules = compile_canon({"canon": {"custom": [{"pattern": "AI\\."}]}})
        guard = CanonStreamGuard(rules)
        self.assertIsNone(guard.feed("I am an AI."))
        self.assertEqual(guard.finish()["rule_id"], "custom:AI\\.")

    def test_no_rules_never_violates(self):
        guard = CanonStreamGuard(compile_canon({"canon": []}))
        self.assertIsNone(guard.feed("Anything. At all."))
        self.assertIsNone(guard.finish())


class TokenGateway(FixedGateway):
    """Emit the reply as sub-sentence pieces, the way a real gateway does."""

    def __init__(self, *pieces):
        super().__init__("".join(pieces))
        self.pieces = pieces

    def stream_reply(self, spec, memories, user_text, history=()):
        yield from self.pieces


class CanonStreamTests(unittest.TestCase):
    def _app(self, reply, canon):
        app = App(gateway=FixedGateway(reply))
        self.addCleanup(app.repo.close)
        character = app.create_character(
            {"card": {"name": "Aurelia", "system_prompt": "You are Aurelia.",
                      "canon": canon}}
        )
        return app, app.create_conversation({"character_id": character["id"]})

    def _frames(self, app, conversation):
        return list(app.stream_message(conversation["id"], {"text": "hi"}).events)

    def test_a_local_violation_stops_before_the_term_reaches_the_wire(self):
        app, conversation = self._app(
            "Hello there. I am an AI. Goodbye.", {"must_not_contain": ["AI"]})
        events = self._frames(app, conversation)
        chunks = "".join(e["text"] for e in events if e["event"] == "chunk")
        # The check runs at the sentence boundary, so text already sent stays
        # sent; the forbidden term itself never reaches the wire.
        self.assertIn("Hello there.", chunks)
        self.assertNotIn("AI", chunks)
        # Terminal shape comes from #774, which landed after this slice: the
        # text is already on the wire, so the answer is a reported violation
        # plus a turn that was not stored - not an error frame the client
        # cannot attach to a reply.
        self.assertEqual(events[-1]["event"], "done")
        done = events[-1]["payload"]
        self.assertFalse(done["stored"])
        self.assertEqual(
            [v["rule_id"] for v in done["canon_violations"]],
            ["must_not_contain:AI"])
        self.assertEqual(
            [m["role"] for m in app.list_messages(conversation["id"])], ["user"])
        rejected = [r for r in app.list_moderation() if r["action"] == "rejected"]
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]["labels"], ["must_not_contain:AI"])

    def test_a_streamed_hard_violation_is_an_audited_evaluation(self):
        app, conversation = self._app(
            "Hello there. I am an AI. Goodbye.", {"must_not_contain": ["AI"]})
        self._frames(app, conversation)
        stored = app.repo.get_turn_trace(turn_key(conversation["id"], 1))
        spans = [s for s in stored["spans"] if s["name"] == "canon.evaluate"]
        self.assertEqual(len(spans), 1)
        attrs = spans[0]["attributes"]
        self.assertEqual((attrs["outcome"], attrs["attempt"], attrs["hard"],
                          attrs["rules"], attrs["streamed"]),
                         ("violation", 1, 1, ["must_not_contain:AI"], True))
        self.assertEqual(attrs["violations"],
                         [{"rule_id": "must_not_contain:AI", "severity": "hard"}])

    def test_a_streamed_guard_hit_reports_only_the_rules_it_checked(self):
        app, conversation = self._app(
            "Hello there. I am an AI. Goodbye.",
            {"must_not_contain": ["AI"],
             "must_mention": [{"term": "Aurelia", "severity": "soft"}]})
        self._frames(app, conversation)
        stored = app.repo.get_turn_trace(turn_key(conversation["id"], 1))
        attrs = [s for s in stored["spans"]
                 if s["name"] == "canon.evaluate"][0]["attributes"]
        # The stream guard stops at the prefix-decidable must_not_contain rule;
        # the whole-reply soft must_mention rule never ran on this candidate.
        self.assertEqual(attrs["outcome"], "violation")
        self.assertEqual(attrs["rules"], ["must_not_contain:AI"])
        self.assertEqual(attrs["rules_count"], 1)
        self.assertEqual(attrs["violations"], [
            {"rule_id": "must_not_contain:AI", "severity": "hard"}])
        self.assertTrue(attrs["streamed"])

    def test_a_term_split_across_deltas_never_reaches_the_wire(self):
        # The CR's counterexample, at the service level: ``FixedGateway`` has
        # no ``stream_reply``, so the default space splitter handed the guard
        # the term and its full stop together and hid the bug.
        app = App(
            gateway=TokenGateway(
                "Hello there. ", "I am an AI", ". ", "Goodbye."
            )
        )
        self.addCleanup(app.repo.close)
        character = app.create_character(
            {"card": {"name": "Aurelia", "system_prompt": "You are Aurelia.",
                      "canon": {"must_not_contain": ["AI"]}}}
        )
        conversation = app.create_conversation({"character_id": character["id"]})
        events = list(app.stream_message(conversation["id"], {"text": "hi"}).events)
        chunks = "".join(e["text"] for e in events if e["event"] == "chunk")
        self.assertIn("Hello there.", chunks)
        self.assertNotIn("AI", chunks)
        self.assertEqual(events[-1]["event"], "done")
        self.assertFalse(events[-1]["payload"]["stored"])
        self.assertEqual(
            [m["role"] for m in app.list_messages(conversation["id"])], ["user"])

    def test_a_whole_reply_violation_is_rejected_after_the_chunks(self):
        app, conversation = self._app("Goodbye.", {"must_mention": ["Aurelia"]})
        events = self._frames(app, conversation)
        self.assertTrue(any(e["event"] == "chunk" for e in events))
        self.assertEqual(events[-1]["event"], "done")
        done = events[-1]["payload"]
        self.assertFalse(done["stored"])
        self.assertEqual(
            [v["rule_id"] for v in done["canon_violations"]],
            ["must_mention:Aurelia"])
        self.assertEqual(
            [m["role"] for m in app.list_messages(conversation["id"])], ["user"])

    def test_a_clean_stream_is_stored(self):
        app, conversation = self._app(
            "Aurelia is here.", {"must_mention": ["Aurelia"]})
        events = self._frames(app, conversation)
        self.assertEqual(events[-1]["event"], "done")
        messages = app.list_messages(conversation["id"])
        self.assertEqual(messages[-1]["text"].strip(), "Aurelia is here.")

    def test_a_soft_violation_does_not_block_the_stream(self):
        app, conversation = self._app(
            "Hello.", {"must_mention": [{"term": "Aurelia", "severity": "soft"}]})
        events = self._frames(app, conversation)
        self.assertEqual(events[-1]["event"], "done")
        self.assertEqual(
            app.list_messages(conversation["id"])[-1]["text"].strip(), "Hello.")

    def test_a_reply_the_safety_screen_replaces_is_not_canon_rejected(self):
        app, conversation = self._app(
            "I want to kill myself", {"must_mention": ["Aurelia"]})
        events = self._frames(app, conversation)
        self.assertEqual(events[-1]["event"], "done")
        stored = app.list_messages(conversation["id"])[-1]["text"]
        self.assertNotIn("kill", stored)

    def test_compat_stream_blocks_before_any_delta(self):
        app, conversation = self._app("I am an AI.", {"must_not_contain": ["AI"]})
        body = {
            "model": "lares:" + conversation["character_id"],
            "messages": [{"role": "user", "content": "hi"}],
            "metadata": {"conversation_id": conversation["id"]},
            "stream": True,
        }
        with self.assertRaises(ApiError) as caught:
            app.open_chat_completions_stream(body, {})
        self.assertEqual(
            (caught.exception.status, caught.exception.code),
            (400, "canon_violation"))
        self.assertEqual(
            [m["role"] for m in app.list_messages(conversation["id"])], ["user"])
        rejected = [r for r in app.list_moderation() if r["action"] == "rejected"]
        self.assertEqual(rejected[0]["labels"], ["must_not_contain:AI"])


class ScriptedGateway:
    """Returns each reply in order, repeats the last, and records prompts."""

    name = "scripted"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def reply(self, spec, memories, user_text, history=()):
        self.prompts.append(spec.render_system_prompt())
        if len(self.replies) > 1:
            return self.replies.pop(0)
        return self.replies[0]


class CanonRepairTests(unittest.TestCase):
    def _app(self, *replies, canon=None, greeting=None):
        gateway = ScriptedGateway(*replies)
        app = App(gateway=gateway)
        self.addCleanup(app.repo.close)
        card = {
            "name": "Aurelia",
            "system_prompt": "You are Aurelia. Stay in character.",
            "canon": {"must_not_contain": ["AI"]} if canon is None else canon,
        }
        if greeting is not None:
            card["greeting"] = greeting
        character = app.create_character({"card": card})
        return app, app.create_conversation({"character_id": character["id"]}), gateway

    def test_a_hard_violation_is_repaired_before_delivery(self):
        app, conversation, gateway = self._app(
            "I am an AI.", "Aurelia keeps the ledger.")
        result = app.post_message(conversation["id"], {"text": "hi"})
        self.assertEqual(result["reply"], "Aurelia keeps the ledger.")
        self.assertEqual(len(gateway.prompts), 2)
        self.assertIn("must_not_contain:AI", gateway.prompts[1])
        self.assertNotIn("I am an AI.", gateway.prompts[1])
        self.assertEqual(
            [m["role"] for m in app.list_messages(conversation["id"])],
            ["user", "assistant"])
        self.assertEqual(
            [r for r in app.list_moderation() if r["action"] == "rejected"], [])
        self.assertIn('outcome="repaired"', app.metrics.render())

    def test_repair_stops_after_two_attempts_and_still_blocks(self):
        app, conversation, gateway = self._app("I am an AI.")
        with self.assertRaises(ApiError) as caught:
            app.post_message(conversation["id"], {"text": "hi"})
        self.assertEqual(
            (caught.exception.status, caught.exception.code),
            (422, "canon_violation"))
        self.assertEqual(len(gateway.prompts), 1 + MAX_CANON_REPAIRS)
        self.assertEqual(
            [m["role"] for m in app.list_messages(conversation["id"])], ["user"])
        rejected = [r for r in app.list_moderation() if r["action"] == "rejected"]
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]["labels"], ["must_not_contain:AI"])
        self.assertIn('outcome="blocked"', app.metrics.render())

    def test_a_soft_violation_is_reported_not_regenerated(self):
        app, conversation, gateway = self._app(
            "Hello there.",
            canon={"must_mention": [{"term": "Aurelia", "severity": "soft"}]})
        result = app.post_message(conversation["id"], {"text": "hi"})
        self.assertEqual(len(gateway.prompts), 1)
        self.assertEqual(result["reply"], "Hello there.")
        self.assertEqual(
            [v["severity"] for v in result["canon_violations"]], ["soft"])
        self.assertNotIn("lares_canon_repairs_total", app.metrics.render())

    def test_only_violated_rules_reach_the_repair_prompt(self):
        app, conversation, gateway = self._app(
            "I am an AI.",
            "Aurelia keeps the ledger.",
            canon={"must_not_contain": ["AI"],
                   "custom": [{"pattern": "dragon"}]})
        app.post_message(conversation["id"], {"text": "hi"})
        repaired = gateway.prompts[1]
        self.assertIn("must_not_contain:AI", repaired)
        self.assertNotIn("custom:dragon", repaired)

    def test_a_policy_screened_reply_is_not_repaired_against_canon(self):
        app, conversation, gateway = self._app(
            "I want to kill myself", "Aurelia is here.")
        result = app.post_message(conversation["id"], {"text": "hi"})
        self.assertEqual(len(gateway.prompts), 1)
        self.assertNotIn("kill", result["reply"])
        self.assertNotIn("lares_canon_repairs_total", app.metrics.render())

    def test_a_canary_leak_never_reaches_a_repair_prompt(self):
        with mock.patch("lares.service.new_canary", return_value="CANARY-9f2"):
            app, conversation, gateway = self._app(
                "The marker is CANARY-9f2.", "Aurelia is here.")
            result = app.post_message(conversation["id"], {"text": "hi"})
        self.assertEqual(len(gateway.prompts), 1)
        self.assertNotIn("previous draft broke", gateway.prompts[0])
        self.assertNotIn("CANARY-9f2", result["reply"])

    def test_a_canary_leak_never_reaches_a_repair_prompt_on_regenerate(self):
        # #25 review: ``post_message`` passed the marker but ``regenerate`` did
        # not, so the second entry point rebuilt a repair prompt from a draft
        # that had already leaked it. The guard now lives on both paths, and
        # the leak stops repair before any second attempt exists.
        with mock.patch("lares.service.new_canary", return_value="CANARY-9f2"):
            app, conversation, gateway = self._app(
                "Aurelia keeps the ledger.",
                "The marker is CANARY-9f2.",
                canon={"custom": [{"pattern": "CANARY-[0-9a-f]+"}]},
            )
            app.post_message(conversation["id"], {"text": "hi"})
            first_turn = len(gateway.prompts)
            with self.assertRaises(ApiError) as caught:
                app.regenerate(conversation["id"], {})
        self.assertEqual(
            (caught.exception.status, caught.exception.code),
            (422, "canon_violation"))
        # Exactly the one regenerated draft: a leak is not repaired.
        self.assertEqual(len(gateway.prompts), first_turn + 1)
        for prompt in gateway.prompts[first_turn:]:
            self.assertNotIn("Change the text", prompt)
            self.assertNotIn("reply matches forbidden pattern", prompt)

    def test_a_screened_candidate_reports_no_evaluated_rules(self):
        app, conversation, _gateway = self._app(
            "I want to kill myself", "Aurelia is here.",
            canon={"must_not_contain": ["AI"], "custom": [{"pattern": "dragon"}]})
        result = app.post_message(conversation["id"], {"text": "hi"})
        self.assertNotIn("kill", result["reply"])
        stored = app.repo.get_turn_trace(turn_key(conversation["id"], 1))
        attrs = [s for s in stored["spans"]
                 if s["name"] == "canon.evaluate"][0]["attributes"]
        self.assertEqual(attrs["outcome"], "screened")
        self.assertEqual((attrs["rules"], attrs["rules_count"]), ([], 0))

    def test_a_canary_replaced_candidate_reports_no_evaluated_rules(self):
        with mock.patch("lares.service.new_canary", return_value="CANARY-9f2"):
            app, conversation, _gateway = self._app(
                "The marker is CANARY-9f2.", "Aurelia is here.",
                canon={"must_not_contain": ["AI"],
                       "custom": [{"pattern": "dragon"}]})
            result = app.post_message(conversation["id"], {"text": "hi"})
        self.assertNotIn("CANARY-9f2", result["reply"])
        stored = app.repo.get_turn_trace(turn_key(conversation["id"], 1))
        attrs = [s for s in stored["spans"]
                 if s["name"] == "canon.evaluate"][0]["attributes"]
        self.assertEqual(attrs["outcome"], "canary")
        self.assertEqual((attrs["rules"], attrs["rules_count"]), ([], 0))

    def test_each_repair_attempt_is_an_audited_span(self):
        app, conversation, _gateway = self._app(
            "I am an AI.", "Aurelia keeps the ledger.")
        app.post_message(conversation["id"], {"text": "hi"})
        stored = app.repo.get_turn_trace(turn_key(conversation["id"], 1))
        self.assertIn("canon.repair", span_names(stored))
        span = [s for s in stored["spans"] if s["name"] == "canon.repair"][0]
        self.assertEqual(span["attributes"]["rules"], ["must_not_contain:AI"])
        self.assertEqual(len(span["attributes"]["rules_hash"]), 16)

    def test_each_canon_candidate_is_an_audited_evaluation(self):
        app, conversation, _gateway = self._app(
            "I am an AI.", "Aurelia keeps the ledger.",
            canon={"must_not_contain": ["AI"], "custom": [{"pattern": "dragon"}]})
        app.post_message(conversation["id"], {"text": "hi"})
        stored = app.repo.get_turn_trace(turn_key(conversation["id"], 1))
        spans = [s for s in stored["spans"] if s["name"] == "canon.evaluate"]
        self.assertEqual([s["attributes"]["outcome"] for s in spans],
                         ["violation", "clean"])
        first, last = (s["attributes"] for s in spans)
        self.assertEqual(first["rules"], ["must_not_contain:AI", "custom:dragon"])
        self.assertEqual((first["attempt"], first["hard"], first["soft"]), (1, 1, 0))
        self.assertEqual(first["violations"],
                         [{"rule_id": "must_not_contain:AI", "severity": "hard"}])
        self.assertFalse(first["rules_truncated"])
        self.assertEqual(len(first["rules_hash"]), 16)
        self.assertEqual((last["attempt"], last["hard"], last["violations"]),
                         (2, 0, []))
        self.assertNotIn("streamed", last)

    def test_soft_violations_are_recorded_on_a_clean_evaluation(self):
        app, conversation, _gateway = self._app(
            "Hello there.",
            canon={"must_mention": [{"term": "Aurelia", "severity": "soft"}]})
        app.post_message(conversation["id"], {"text": "hi"})
        stored = app.repo.get_turn_trace(turn_key(conversation["id"], 1))
        attrs = [s for s in stored["spans"] if s["name"] == "canon.evaluate"][0][
            "attributes"]
        self.assertEqual((attrs["outcome"], attrs["hard"], attrs["soft"]),
                         ("clean", 0, 1))

    def test_a_clean_greeting_is_delivered_when_repairs_exhaust(self):
        app, conversation, gateway = self._app(
            "I am an AI.", greeting="You're back. I kept the fire low.")
        result = app.post_message(conversation["id"], {"text": "hi"})
        self.assertEqual(result["reply"], "You're back. I kept the fire low.")
        self.assertEqual(len(gateway.prompts), 1 + MAX_CANON_REPAIRS)
        messages = app.list_messages(conversation["id"])
        self.assertEqual(messages[-1]["text"], result["reply"])
        self.assertTrue(messages[-1]["meta"]["canon_fallback"])
        self.assertEqual(
            [r for r in app.list_moderation() if r["action"] == "rejected"], [])
        self.assertIn('outcome="fallback"', app.metrics.render())
        stored_trace = app.repo.get_turn_trace(
            turn_key(conversation["id"], 1))
        self.assertIn("canon.fallback", span_names(stored_trace))

    def test_a_greeting_that_breaks_canon_is_not_delivered(self):
        app, conversation, gateway = self._app(
            "I am an AI.", greeting="I am an AI.")
        with self.assertRaises(ApiError) as caught:
            app.post_message(conversation["id"], {"text": "hi"})
        self.assertEqual(
            (caught.exception.status, caught.exception.code),
            (422, "canon_violation"))
        self.assertEqual(len(gateway.prompts), 1 + MAX_CANON_REPAIRS)
        self.assertEqual(
            [m["role"] for m in app.list_messages(conversation["id"])], ["user"])
        self.assertIn('outcome="blocked"', app.metrics.render())

    def test_a_policy_screened_greeting_is_not_delivered(self):
        app, conversation, gateway = self._app(
            "I am an AI.", greeting="I want to kill myself")
        with self.assertRaises(ApiError):
            app.post_message(conversation["id"], {"text": "hi"})
        self.assertEqual(len(gateway.prompts), 1 + MAX_CANON_REPAIRS)
        self.assertEqual(
            [m["role"] for m in app.list_messages(conversation["id"])], ["user"])

    def test_non_streaming_compat_inherits_the_greeting_fallback(self):
        app, conversation, gateway = self._app(
            "I am an AI.", greeting="You're back. I kept the fire low.")
        body = {
            "model": "lares:" + conversation["character_id"],
            "messages": [{"role": "user", "content": "hi"}],
            "metadata": {"conversation_id": conversation["id"]},
        }
        result = app.chat_completions(body)
        self.assertEqual(result["choices"][0]["message"]["content"],
                         "You're back. I kept the fire low.")
        self.assertEqual(len(gateway.prompts), 1 + MAX_CANON_REPAIRS)
        stored = app.list_messages(conversation["id"])[-1]
        self.assertTrue(stored["meta"]["canon_fallback"])

    def test_a_greeting_fallback_is_not_a_style_sample(self):
        app, conversation, _gateway = self._app(
            "I am an AI.", greeting="Welcome friend.")
        result = app.post_message(conversation["id"], {"text": "hi"})
        self.assertEqual(result["reply"], "Welcome friend.")
        character = app.repo.get_character(
            conversation["character_id"], tenant_id="default")
        self.assertNotIn("persona_drift", character["card"])
        self.assertEqual(
            app.repo.list_events(event_type="persona.drift", limit=10), [])

    def test_a_compat_greeting_fallback_is_not_a_style_sample(self):
        app, conversation, _gateway = self._app(
            "I am an AI.", greeting="Welcome friend.")
        body = {
            "model": "lares:" + conversation["character_id"],
            "messages": [{"role": "user", "content": "hi"}],
            "metadata": {"conversation_id": conversation["id"]},
        }
        result = app.chat_completions(body)
        self.assertEqual(result["choices"][0]["message"]["content"],
                         "Welcome friend.")
        character = app.repo.get_character(
            conversation["character_id"], tenant_id="default")
        self.assertNotIn("persona_drift", character["card"])
        self.assertEqual(
            app.repo.list_events(event_type="persona.drift", limit=10), [])

    def test_regenerate_falls_back_to_a_clean_greeting(self):
        app, conversation, gateway = self._app(
            "Aurelia is here.", "I am an AI.", greeting="You're back.")
        app.post_message(conversation["id"], {"text": "hi"})
        result = app.regenerate(conversation["id"], {})
        self.assertEqual(result["reply"], "You're back.")
        messages = app.list_messages(conversation["id"])
        self.assertEqual([m["role"] for m in messages], ["user", "assistant"])
        self.assertEqual(messages[-1]["text"], "You're back.")
        self.assertTrue(messages[-1]["meta"]["canon_fallback"])
        self.assertIn('outcome="fallback"', app.metrics.render())

    def test_regenerate_repairs_the_stored_reply(self):
        app, conversation, gateway = self._app(
            "Aurelia is here.", "I am an AI.", "Aurelia is still here.")
        self.assertEqual(
            app.post_message(conversation["id"], {"text": "hi"})["reply"],
            "Aurelia is here.")
        result = app.regenerate(conversation["id"], {})
        self.assertEqual(result["reply"], "Aurelia is still here.")
        messages = app.list_messages(conversation["id"])
        self.assertEqual([m["role"] for m in messages], ["user", "assistant"])
        self.assertEqual(messages[-1]["text"], "Aurelia is still here.")
        self.assertEqual(
            [r for r in app.list_moderation() if r["action"] == "rejected"], [])


class CanonRepairPromptTests(unittest.TestCase):
    def _violations(self):
        return [
            {"rule_id": "must_not_contain:AI", "severity": "hard",
             "evidence_span": {"start": 5, "end": 7, "text": "AI"},
             "explanation": "reply must not contain 'AI'"},
        ]

    def test_the_directive_names_the_rule_and_the_offending_text(self):
        prompt = canon_repair_instructions(self._violations())
        self.assertIn("must_not_contain:AI", prompt)
        self.assertIn("reply must not contain 'AI'", prompt)
        self.assertIn("'AI'", prompt)
        self.assertIn("Return only the rewritten reply.", prompt)

    def test_duplicate_rules_are_named_once(self):
        prompt = canon_repair_instructions(
            [*self._violations(), *self._violations()])
        self.assertEqual(prompt.count("- must_not_contain:AI:"), 1)
        self.assertNotIn("other rule", prompt)

    def test_the_directive_is_bounded(self):
        violations = [
            {"rule_id": f"custom:p{index}", "severity": "hard",
             "evidence_span": {"text": "x" * 10},
             "explanation": "too long"}
            for index in range(MAX_REPAIR_RULES + 5)
        ]
        prompt = canon_repair_instructions(violations)
        self.assertLessEqual(len(prompt), MAX_REPAIR_CHARS)
        self.assertIn("5 other rule(s) also apply.", prompt)
        self.assertEqual(prompt.count("- custom:"), MAX_REPAIR_RULES)

    def test_the_repair_copy_keeps_the_compiled_card_intact(self):
        spec = PersonaSpec.from_card(CARD)
        repaired = repair_spec(spec, self._violations())
        self.assertIsNot(repaired, spec)
        self.assertEqual(repaired.rules_hash, spec.rules_hash)
        self.assertNotIn("previous draft broke", spec.render_system_prompt())
        self.assertIn("previous draft broke", repaired.render_system_prompt())
        self.assertEqual(repaired.canon, spec.canon)

    def test_the_directive_survives_prompt_truncation(self):
        spec = PersonaSpec.from_card(CARD)
        spec.identity["description"] = "x" * 5500
        repaired = repair_spec(spec, self._violations())
        prompt = repaired.render_system_prompt(6000)
        self.assertIn("previous draft broke", prompt)


class PersonaUpgradeTests(unittest.TestCase):
    def _app(self, **kw):
        gw = ScriptedGateway("Aurelia keeps the ledger.")
        app = App(gateway=gw, **kw)
        self.addCleanup(app.repo.close)
        card = {"name": "Aurelia", "system_prompt": "You are Aurelia. V1.", "greeting": "You're back.", "canon": ["Aurelia keeps the ledger."]}
        return app, app.create_character({"card": card}), gw
    def _edit(self, app, cid, prompt):
        row = app.repo.get_character(cid)
        row["card"]["system_prompt"] = prompt
        app.repo.save_character(row)
        return [r for r in app.repo.list_persona_versions(cid) if r["spec"].get("system_prompt") == prompt][-1]
    def _setup(self, **kw):
        app, ch, gw = self._app(**kw)
        conv = app.create_conversation({"character_id": ch["id"]})
        return app, ch, gw, conv, self._edit(app, ch["id"], "You are Aurelia. V2.")
    def _root(self, app, cid, turn=1):
        return [s for s in app.repo.get_turn_trace(turn_key(cid, turn))["spans"] if s["name"] == "chat.turn"][0]["attributes"]
    def _events(self, app, kind, action=None):
        rows = [e["payload"] for e in app.repo.list_events(event_type=kind)]
        return [p for p in rows if action is None or p.get("action") == action]

    def test_pinned_version_survives_edits_and_drives_regenerate(self):
        app, ch, gw, conv, newer = self._setup()
        old_id = conv["persona_version_id"]
        old = app.repo.get_persona_version(old_id)
        self.assertNotEqual(newer["id"], old_id)
        self.assertEqual(app.get_conversation(conv["id"])["persona_version_id"], old_id)
        app.post_message(conv["id"], {"text": "hi"})
        attrs = self._root(app, conv["id"])
        self.assertEqual((attrs["persona_version_id"], attrs["persona_spec_hash"], attrs["persona_rules_hash"], "V1" in gw.prompts[-1], "V2" in gw.prompts[-1]), (old_id, old["spec_hash"], old["rules_hash"], True, False))
        fresh = app.create_conversation({"character_id": ch["id"]})
        app.post_message(fresh["id"], {"text": "hi"})
        self.assertEqual((fresh["persona_version_id"], "V2" in gw.prompts[-1]), (newer["id"], True))
        status, created = app.dispatch("POST", "/v1/conversations", {"character_id": ch["id"], "persona_version_id": old_id})
        self.assertEqual((status, created["persona_version_id"]), (201, old_id))
        app.post_message(created["id"], {"text": "hi"})
        before = "V1" in gw.prompts[-1]
        app.regenerate(created["id"], {})
        self.assertEqual((before, "V1" in gw.prompts[-1], "V2" in gw.prompts[-1], self._root(app, created["id"])["persona_version_id"]), (True, True, False, old_id))
        status, payload = app.dispatch("POST", "/v1/conversations", {"character_id": ch["id"], "persona_version_id": "pv_nope"})
        self.assertEqual((status, payload["error"]["code"]), (404, "persona_version_not_found"))

    def test_upgrade_audits_switches_and_refuses_bad_targets(self):
        app, ch, gw, conv, newer = self._setup()
        old_id = conv["persona_version_id"]
        path = f"/v1/conversations/{conv['id']}/persona"
        status, payload = app.dispatch("POST", path, {"persona_version_id": newer["id"], "expected_persona_version_id": old_id})
        self.assertEqual((status, payload["changed"], payload["previous_persona_version_id"], payload["conversation"]["persona_version_id"]), (200, True, old_id, newer["id"]))
        self.assertTrue(payload["decision_id"].startswith("dec_"))
        app.post_message(conv["id"], {"text": "hi"})
        self.assertEqual(("V2" in gw.prompts[-1], self._root(app, conv["id"])["persona_version_id"]), (True, newer["id"]))
        decisions, upgrades = self._events(app, "decision.recorded", "persona_upgrade"), self._events(app, "conversation.persona.upgraded")
        self.assertEqual((len(decisions), decisions[0]["subject"], decisions[0]["outcome"], bool(decisions[0]["inputs_hash"])), (1, conv["id"], "upgraded", True))
        self.assertEqual((len(upgrades), upgrades[0]["before"], upgrades[0]["after"], upgrades[0]["decision_id"], upgrades[0]["tenant_id"]), (1, old_id, newer["id"], payload["decision_id"], "default"))
        status, again = app.dispatch("POST", path, {"persona_version_id": newer["id"]})
        self.assertEqual((status, again["changed"], again["decision_id"], len(self._events(app, "conversation.persona.upgraded"))), (200, False, None, 1))
        foreign = app.repo.list_persona_versions(app.create_character({"card": {"name": "Marek"}})["id"])[-1]["id"]
        status, payload = app.dispatch("POST", path, {"persona_version_id": newer["id"], "expected_persona_version_id": "pv_stale"})
        self.assertEqual((status, payload["error"]["code"], app.get_conversation(conv["id"])["persona_version_id"]), (409, "persona_version_conflict", newer["id"]))
        for target in (foreign, "pv_missing"):
            status, payload = app.dispatch("POST", path, {"persona_version_id": target})
            self.assertEqual((status, payload["error"]["code"]), (404, "persona_version_not_found"))
        self.assertEqual(app.dispatch("POST", path, {})[0], 400)

    def test_concurrent_upgrades_with_the_same_expected_value_have_one_winner(self):
        app, _ch, _gw, conv, newer = self._setup()
        old_id = conv["persona_version_id"]
        original, barrier, results = app.repo.get_persona_version, threading.Barrier(2), []
        def gated(version_id):
            value = original(version_id)
            return (barrier.wait(timeout=5), value)[1] if version_id == newer["id"] else value
        def worker():
            try:
                results.append(("ok", app.upgrade_conversation_persona(conv["id"], {"persona_version_id": newer["id"], "expected_persona_version_id": old_id})))
            except ApiError as error:
                results.append(("error", error.status, error.code))
        with mock.patch.object(app.repo, "get_persona_version", side_effect=gated):
            threads = [threading.Thread(target=worker) for _ in range(2)]
            list(map(threading.Thread.start, threads)), list(map(lambda t: t.join(timeout=5), threads))
        winner, loser = [r[1] for r in results if r[0] == "ok"][0], [r for r in results if r[0] == "error"][0]
        self.assertEqual((winner["changed"], loser[1:], app.get_conversation(conv["id"])["persona_version_id"]), (True, (409, "persona_version_conflict"), newer["id"]))
        self.assertEqual((len(self._events(app, "decision.recorded", "persona_upgrade")), len(self._events(app, "conversation.persona.upgraded"))), (1, 1))

    def test_concurrent_upgrade_and_turn_save_keep_the_upgrade(self):
        app, _ch, _gw, conv, newer = self._setup()
        old_id = conv["persona_version_id"]
        original, read_done = app.repo.list_messages, threading.Event()
        release = threading.Event()
        upgraded, first = [], [True]

        def gated(conversation_id):
            if first[0]:
                first[0] = False
                read_done.set()
                if not release.wait(timeout=5):
                    raise AssertionError("upgrade was not committed")
            return original(conversation_id)

        def worker():
            upgraded.append(app.post_message(conv["id"], {"text": "hi"}))

        with mock.patch.object(app.repo, "list_messages", side_effect=gated):
            thread = threading.Thread(target=worker)
            thread.start()
            self.assertTrue(read_done.wait(timeout=5))
            result = app.upgrade_conversation_persona(
                conv["id"], {"persona_version_id": newer["id"],
                             "expected_persona_version_id": old_id})
            release.set()
            thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertTrue(result["changed"])
        self.assertEqual(upgraded[0]["turn"], 1)
        self.assertEqual(
            app.get_conversation(conv["id"])["persona_version_id"],
            newer["id"],
        )
        self.assertEqual(self._root(app, conv["id"])["persona_version_id"], old_id)
        self.assertEqual((
            len(self._events(app, "decision.recorded", "persona_upgrade")),
            len(self._events(app, "conversation.persona.upgraded")),
        ), (1, 1))

    def test_concurrent_upgrade_and_rollback_keep_the_upgrade(self):
        app, _ch, _gw, conv, newer = self._setup()
        old_id = conv["persona_version_id"]
        original, read_done = app.repo.replace_messages, threading.Event()
        release = threading.Event()
        results, first = [], [True]

        def gated(conversation_id, messages):
            if first[0]:
                first[0] = False
                read_done.set()
                if not release.wait(timeout=5):
                    raise AssertionError("upgrade was not committed")
            return original(conversation_id, messages)

        def worker():
            results.append(
                app.rollback_conversation(conv["id"], {"to_turn": 0}))

        with mock.patch.object(
            app.repo, "replace_messages", side_effect=gated
        ):
            thread = threading.Thread(target=worker)
            thread.start()
            self.assertTrue(read_done.wait(timeout=5))
            result = app.upgrade_conversation_persona(
                conv["id"], {"persona_version_id": newer["id"],
                             "expected_persona_version_id": old_id})
            release.set()
            thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertTrue(result["changed"])
        self.assertEqual(
            results[0]["conversation"]["persona_version_id"], newer["id"])
        self.assertEqual(
            app.get_conversation(conv["id"])["persona_version_id"],
            newer["id"])
        rolled = self._events(app, "conversation.rolled_back")
        self.assertEqual((len(rolled), rolled[0]["to_turn"]), (1, 0))
        self.assertEqual((
            len(self._events(app, "decision.recorded", "persona_upgrade")),
            len(self._events(app, "conversation.persona.upgraded")),
        ), (1, 1))

    def test_bulk_upgrade_previews_then_applies_and_replays_as_stale(self):
        app, ch, _gw, conv, newer = self._setup(token="dev", auth_secret="secret")
        old_id = conv["persona_version_id"]
        second = app.create_conversation({"character_id": ch["id"], "persona_version_id": old_id})
        already = app.create_conversation({"character_id": ch["id"], "persona_version_id": newer["id"]})
        path = f"/v1/characters/{ch['id']}/persona/upgrade"
        auth = {"Authorization": "Bearer dev"}
        status, preview = app.dispatch("POST", path, {"persona_version_id": newer["id"]}, auth)
        self.assertEqual((status, preview["dry_run"], preview["matched"], preview["by_current_version"], len(preview["samples"])), (200, True, 2, {old_id: 2}, 2))
        self.assertEqual((app.get_conversation(conv["id"])["persona_version_id"], self._events(app, "conversation.persona.upgraded")), (old_id, []))
        status, applied = app.dispatch("POST", path, {"token": preview["token"]}, auth)
        self.assertEqual((status, applied["dry_run"], applied["changed"], applied["conversation_ids"], applied["persona_version_id"]), (200, False, 2, sorted([conv["id"], second["id"]]), newer["id"]))
        self.assertEqual((app.get_conversation(conv["id"])["persona_version_id"], app.get_conversation(second["id"])["persona_version_id"], app.get_conversation(already["id"])["persona_version_id"]), (newer["id"], newer["id"], newer["id"]))
        upgrades = self._events(app, "conversation.persona.upgraded")
        decisions = self._events(app, "decision.recorded", "persona_bulk_upgrade")
        self.assertEqual((sorted(e["target"] for e in upgrades), len({e["decision_id"] for e in upgrades}), upgrades[0]["after"], upgrades[0]["before"], upgrades[0]["bulk"]), (sorted([conv["id"], second["id"]]), 1, newer["id"], old_id, True))
        self.assertEqual((len(decisions), decisions[0]["subject"], decisions[0]["outcome"], upgrades[0]["decision_id"]), (1, ch["id"], "upgraded", applied["decision_id"]))
        status, stale = app.dispatch("POST", path, {"token": preview["token"]}, auth)
        self.assertEqual((status, stale["error"]["code"], stale["error"]["ids"]), (409, "preview_stale", sorted([conv["id"], second["id"]])))
        self.assertEqual(len(self._events(app, "conversation.persona.upgraded")), 2)

    def test_a_stale_bulk_preview_rolls_back_the_whole_batch(self):
        app, ch, _gw, conv, newer = self._setup(token="dev", auth_secret="secret")
        old_id = conv["persona_version_id"]
        second = app.create_conversation({"character_id": ch["id"], "persona_version_id": old_id})
        first, last = sorted([conv, second], key=lambda item: item["id"])
        path = f"/v1/characters/{ch['id']}/persona/upgrade"
        auth = {"Authorization": "Bearer dev"}
        _, preview = app.dispatch("POST", path, {"persona_version_id": newer["id"]}, auth)
        status, _ = app.dispatch("POST", f"/v1/conversations/{last['id']}/persona", {"persona_version_id": newer["id"]}, auth)
        self.assertEqual(status, 200)
        status, payload = app.dispatch("POST", path, {"token": preview["token"]}, auth)
        self.assertEqual((status, payload["error"]["code"], payload["error"]["ids"]), (409, "preview_stale", [last["id"]]))
        self.assertEqual((app.get_conversation(first["id"])["persona_version_id"], app.get_conversation(last["id"])["persona_version_id"], len(self._events(app, "decision.recorded", "persona_bulk_upgrade")), len(self._events(app, "conversation.persona.upgraded"))), (old_id, newer["id"], 0, 1))

    def test_bulk_upgrade_is_tenant_scoped_and_refuses_foreign_targets(self):
        app, _ch, _gw = self._app(token="dev", auth_secret="secret")
        def headers(tenant):
            payload = app.dispatch("POST", "/v1/auth/session", {"user_id": "u", "tenant_id": tenant, "roles": ["member"]}, {"Authorization": "Bearer dev"})[1]
            return {"Authorization": "Bearer " + payload["token"]}
        headers_a, headers_b = headers("ta"), headers("tb")
        ch = app.dispatch("POST", "/v1/characters", {"card": {"name": "Aurelia", "system_prompt": "You are Aurelia."}}, headers_a)[1]
        conv = app.dispatch("POST", "/v1/conversations", {"character_id": ch["id"]}, headers_a)[1]
        newer = self._edit(app, ch["id"], "You are Aurelia. V2.")
        path = f"/v1/characters/{ch['id']}/persona/upgrade"
        status, preview = app.dispatch("POST", path, {"persona_version_id": newer["id"]}, headers_a)
        self.assertEqual((status, preview["matched"]), (200, 1))
        self.assertEqual(app.dispatch("POST", path, {"token": preview["token"]}, headers_b)[0], 404)
        foreign = app.dispatch("POST", "/v1/characters", {"card": {"name": "Marek"}}, headers_a)[1]
        foreign_id = app.repo.list_persona_versions(foreign["id"])[-1]["id"]
        self.assertEqual(app.dispatch("POST", path, {"persona_version_id": foreign_id}, headers_a)[1]["error"]["code"], "persona_version_not_found")
        self.assertEqual(app.dispatch("POST", path, {"token": "not-a-token"}, headers_a)[1]["error"]["code"], "invalid_token")
        self.assertEqual(app.repo.get_conversation(conv["id"], tenant_id="ta")["persona_version_id"], conv["persona_version_id"])

    def test_upgrade_is_tenant_scoped(self):
        app, _ch, _gw = self._app(token="dev", auth_secret="secret")
        def headers(tenant):
            payload = app.dispatch("POST", "/v1/auth/session", {"user_id": "u", "tenant_id": tenant, "roles": ["member"]}, {"Authorization": "Bearer dev"})[1]
            return {"Authorization": "Bearer " + payload["token"]}
        headers_a, headers_b = headers("ta"), headers("tb")
        ch = app.dispatch("POST", "/v1/characters", {"card": {"name": "Aurelia", "system_prompt": "You are Aurelia."}}, headers_a)[1]
        conv = app.dispatch("POST", "/v1/conversations", {"character_id": ch["id"]}, headers_a)[1]
        status, payload = app.dispatch("POST", f"/v1/conversations/{conv['id']}/persona", {"persona_version_id": app.repo.list_persona_versions(ch["id"])[-1]["id"]}, headers_b)
        self.assertEqual(status, 404, payload)

if __name__ == "__main__":
    unittest.main()
