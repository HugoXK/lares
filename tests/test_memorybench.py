"""P21a-1: the memory suite — seeded, offline, deterministic and traceable.

Companion to ``test_bench_longhorizon.py``. It pins the standalone contract of
``bench --suite memory`` (the ``0/1/2`` exit shape shared with the other v2
suites), the two metrics, the offline/no-model promise, and negative evidence
for both red paths: a gold memory that fell out of the top five, and a memory
that carries a key the world never recorded (a borrowed answer where the reader
must stay silent).
"""

import contextlib
import io
import json
import socket
import unittest
from dataclasses import replace
from unittest import mock

from lares import holdout, memorybench
from lares.cli import main
from lares.memory import Memory
from lares.memorybench import (
    ABSTAIN_SCORE_FLOOR,
    CI_LEVEL,
    DEFAULT_K,
    DEFAULT_MIN_RECALL,
    DEFAULT_MIN_SUPERSESSION,
    MODEL,
    NOW,
    build_world,
    evaluate,
    format_memory,
    run_memory_suite,
    wilson_interval,
)


def _run(argv):
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


def _offline():
    """Fail loudly on any attempt to open a socket or resolve a host."""

    def refuse(*args, **kwargs):
        raise AssertionError("the memory suite must stay offline")

    return (
        mock.patch.object(socket.socket, "connect", side_effect=refuse),
        mock.patch.object(socket, "create_connection", side_effect=refuse),
        mock.patch.object(socket, "getaddrinfo", side_effect=refuse),
    )


class ReportShapeTests(unittest.TestCase):
    def test_the_two_categories_meet_the_card_floor(self):
        report = run_memory_suite()
        self.assertEqual(report["suite"], "memory")
        self.assertEqual(report["model"], MODEL)
        self.assertTrue(report["passed"])
        single = report["categories"]["single_hop"]
        absent = report["categories"]["abstention"]
        self.assertGreaterEqual(single["n"], 8)
        self.assertGreaterEqual(absent["n"], 8)
        self.assertIsInstance(single["recall_at_5"], float)
        self.assertIsInstance(absent["accuracy"], float)
        self.assertEqual(single["recall_at_5"], 1.0)
        self.assertEqual(absent["accuracy"], 1.0)

    def test_every_question_has_a_case_and_every_case_a_verdict(self):
        report = run_memory_suite()
        for category in ("single_hop", "abstention"):
            block = report["categories"][category]
            self.assertEqual(len(block["cases"]), block["n"])
            self.assertTrue(all(isinstance(case["passed"], bool) for case in block["cases"]))
        self.assertTrue(report["passed"])

    def test_a_min_recall_above_one_turns_the_report_red(self):
        report = run_memory_suite(min_recall=1.01)
        self.assertFalse(report["passed"])
        self.assertEqual(report["thresholds"]["min_recall"], 1.01)
        self.assertGreater(report["categories"]["single_hop"]["recall_at_5"], 0.0)


class DeterminismTests(unittest.TestCase):
    def test_the_same_seed_reproduces_the_report_byte_for_byte(self):
        first = json.dumps(run_memory_suite(), sort_keys=True)
        second = json.dumps(run_memory_suite(), sort_keys=True)
        self.assertEqual(first, second)

    def test_the_cli_reproduces_the_report_byte_for_byte(self):
        first = _run(["bench", "--suite", "memory", "--json"])[1]
        second = _run(["bench", "--suite", "memory", "--json"])[1]
        self.assertEqual(first, second)
        self.assertTrue(json.loads(first)["passed"])

    def test_the_seed_changes_the_world_but_not_the_shape(self):
        default = build_world()
        other = build_world(7)
        self.assertNotEqual(
            [memory.text for memory in default["memories"]],
            [memory.text for memory in other["memories"]],
        )
        self.assertEqual(
            len(default["memories"]), len(other["memories"])
        )
        self.assertTrue(run_memory_suite(7)["passed"])


class OfflineAndModelTests(unittest.TestCase):
    def test_the_whole_suite_runs_with_sockets_refused(self):
        patches = _offline()
        for patcher in patches:
            patcher.start()
        try:
            report = run_memory_suite()
        finally:
            for patcher in patches:
                patcher.stop()
        self.assertTrue(report["passed"])

    def test_no_memory_claims_a_model_and_every_one_names_its_turn(self):
        world = build_world()
        self.assertTrue(world["memories"])
        for memory in world["memories"]:
            self.assertEqual(memory.meta["model"], MODEL)
            self.assertTrue(memory.source_id)
            self.assertGreaterEqual(memory.source_turn, 1)
            self.assertEqual(memory.status, "active")
            self.assertEqual(memory.branch_id, "main")

    def test_every_memory_sits_inside_the_session_it_names(self):
        world = build_world()
        turns = {session["id"]: session["turns"] for session in world["sessions"]}
        for memory in world["memories"]:
            self.assertIn(memory.source_id, turns)
            self.assertLessEqual(memory.source_turn, turns[memory.source_id])
        self.assertEqual(world["turns"], sum(turns.values()))


class RedPathTests(unittest.TestCase):
    def test_a_gold_memory_outside_the_window_lowers_recall(self):
        world = build_world()
        gold_id = world["questions"]["single_hop"][0]["memory_id"]
        world["memories"] = [
            memory for memory in world["memories"] if memory.id != gold_id
        ]
        report = evaluate(world)
        self.assertFalse(report["categories"]["single_hop"]["cases"][0]["passed"])
        self.assertLess(report["categories"]["single_hop"]["recall_at_5"], 1.0)

    def test_a_borrowed_answer_lowers_abstention_accuracy(self):
        world = build_world()
        question = world["questions"]["abstention"][0]
        subject, attribute = question["key"]
        world["memories"].append(
            Memory(
                id="mem-borrowed",
                kind="fact",
                text="%s's %s is borrowed from a turn that never happened."
                % (subject, attribute),
                created_at=NOW,
                source_id="s99",
                source_turn=1,
                meta={
                    "key": list(question["key"]),
                    "object": "borrowed",
                    "model": MODEL,
                },
            )
        )
        report = evaluate(world)
        self.assertLess(report["categories"]["abstention"]["accuracy"], 1.0)
        case = next(
            case
            for case in report["categories"]["abstention"]["cases"]
            if case["question"] == question["text"]
        )
        self.assertTrue(case["borrowed_key"])
        self.assertGreaterEqual(case["top_score"], 0.0)

    def test_a_neighbouring_fact_above_the_floor_counts_as_an_answer(self):
        world = build_world()
        question = world["questions"]["abstention"][0]
        subject, attribute = question["key"]
        # A memory that does not carry the exact key still answers when it
        # scores at or above the published floor, so the metric is a real
        # threshold and not a key lookup in disguise.
        world["memories"].append(
            Memory(
                id="mem-neighbour",
                kind="fact",
                text="%s's %s is nearby." % (subject, attribute),
                created_at=NOW,
                source_id="s99",
                source_turn=1,
                keywords=["%s's" % subject.lower(), attribute],
                meta={"key": ["someone", "else"], "object": "neighbour", "model": MODEL},
            )
        )
        report = evaluate(world)
        self.assertLess(report["categories"]["abstention"]["accuracy"], 1.0)
        self.assertGreaterEqual(
            report["categories"]["abstention"]["max_top_score"], ABSTAIN_SCORE_FLOOR
        )
        case = next(
            case
            for case in report["categories"]["abstention"]["cases"]
            if question["text"] == case["question"]
        )
        self.assertFalse(case["borrowed_key"])
        self.assertFalse(case["passed"])


class StandaloneCliTests(unittest.TestCase):
    def test_suite_runs_standalone_and_exits_zero(self):
        code, out, err = _run(["bench", "--suite", "memory"])
        self.assertEqual(code, 0, err)
        self.assertTrue(out.startswith("Memory suite ("), out[:200])
        self.assertIn("PASS single_hop rank=1", out)
        self.assertIn("PASS abstention score=", out)
        self.assertIn("recall@5 1.000 (n=38)", out)
        self.assertIn("0 failed", out)

    def test_json_mode_prints_the_report(self):
        code, out, _ = _run(["bench", "--suite", "memory", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual((payload["suite"], payload["passed"]), ("memory", True))
        self.assertEqual(payload["model"], "none")
        self.assertGreaterEqual(payload["categories"]["single_hop"]["n"], 8)
        self.assertGreaterEqual(payload["categories"]["abstention"]["n"], 8)
        self.assertIsInstance(payload["categories"]["single_hop"]["recall_at_5"], float)
        self.assertIsInstance(payload["categories"]["abstention"]["accuracy"], float)

    def test_a_red_suite_exits_one_in_both_modes(self):
        real = memorybench.run_memory_suite

        def red(*args, **kwargs):
            return {**real(*args, **kwargs), "passed": False}

        with mock.patch.object(memorybench, "run_memory_suite", red):
            for argv in (
                ["bench", "--suite", "memory"],
                ["bench", "--suite", "memory", "--json"],
            ):
                with self.subTest(argv=argv):
                    code, out, err = _run(argv)
                    self.assertEqual(code, 1, out[-400:])
                    self.assertNotIn("Traceback", err)

    def test_min_recall_above_one_exits_one_without_a_traceback(self):
        code, out, err = _run(["bench", "--suite", "memory", "--min-recall", "1.01", "--json"])
        self.assertEqual(code, 1, out[-400:])
        self.assertNotIn("Traceback", err)
        self.assertNotIn("Traceback", out)
        self.assertFalse(json.loads(out)["passed"])

    def test_a_non_numeric_min_recall_is_a_usage_error(self):
        code, out, err = _run(["bench", "--suite", "memory", "--min-recall", "high"])
        self.assertEqual(code, 2)
        self.assertIn("--min-recall", err)
        self.assertNotIn("Traceback", err)
        self.assertEqual(out, "")

    def test_min_recall_narrows_a_suite_that_otherwise_passes(self):
        code, out, _ = _run(["bench", "--suite", "memory", "--min-recall", "0.5", "--json"])
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)["passed"])
        self.assertEqual(json.loads(out)["thresholds"]["min_recall"], 0.5)

    def test_the_default_bench_is_untouched(self):
        # The new suite hangs off ``--suite`` only; ``bench`` with no arguments
        # keeps its historical output and never runs memorybench.
        with mock.patch.object(
            memorybench, "run_memory_suite", side_effect=AssertionError("not default")
        ):
            code, out, _ = _run(["bench"])
        self.assertEqual(code, 0)
        self.assertIn("CompanionBench v0", out[:200])
        self.assertNotIn("Memory suite", out)


class FormatTests(unittest.TestCase):
    def test_the_human_report_names_each_failure(self):
        world = build_world()
        gold_id = world["questions"]["single_hop"][0]["memory_id"]
        world["memories"] = [
            memory for memory in world["memories"] if memory.id != gold_id
        ]
        report = evaluate(world, min_recall=DEFAULT_MIN_RECALL)
        text = format_memory(report)
        self.assertIn("FAIL single_hop rank=None", text)
        self.assertIn("%d checks" % (report["categories"]["single_hop"]["n"]
                                     + report["categories"]["abstention"]["n"]), text)
        self.assertIn("recall@5", text)


class WorldPins(unittest.TestCase):
    """R1's non-blocking findings on #296, pinned so they cannot regress (P21a-2).

    Each test states the bug it prevents: a state-shared retrieval pool (F2),
    a ``source_turn`` that names no real turn (F3), a floor comparison with the
    wrong side at the boundary (F4), an absent set whose weakest cases were
    accidental (F1), and a report key that stops matching its k (F5).
    """

    def test_a_scored_run_leaves_the_world_untouched(self):
        # F2: each question must be scored against the same world. Retrieval
        # touches ``last_accessed_at`` on the rows it selects, so a shared pool
        # makes question N depend on question N-1; a copy per question keeps
        # every score independent of the question order.
        world = build_world()
        before = [(memory.id, memory.last_accessed_at) for memory in world["memories"]]
        first = evaluate(world)
        after = [(memory.id, memory.last_accessed_at) for memory in world["memories"]]
        self.assertEqual(before, after)
        for memory in world["memories"]:
            self.assertEqual(memory.last_accessed_at, memory.created_at)
        second = evaluate(world)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))

    def test_each_memory_names_the_turn_that_spoke_it(self):
        # F3: ``source_turn`` is only worth keeping if it lands on the turn the
        # fact was spoken in. No chatter is emitted here, so turn i is fact i.
        facts = memorybench._person_facts(memorybench._Rng(1))[:3]
        with mock.patch.object(memorybench._Rng, "below", return_value=1):
            memories, sessions, turns = memorybench._build_memories(
                [("s07", facts)], memorybench._Rng(1)
            )
        self.assertEqual(turns, 3)
        self.assertEqual(sessions, [{"id": "s07", "turns": 3}])
        self.assertEqual(
            [(memory.source_turn, memory.text) for memory in memories],
            [(index + 1, fact["text"]) for index, fact in enumerate(facts)],
        )

    def test_every_session_names_increasing_real_turns_and_ends_on_its_last(self):
        # F3 at the world level: the turn column is append-ordered, unique, and
        # the last memory of a session sits on that session's last turn.
        world = build_world()
        per_session = {}
        for memory in world["memories"]:
            per_session.setdefault(memory.source_id, []).append(memory.source_turn)
        for session in world["sessions"]:
            turns = per_session.get(session["id"], [])
            self.assertTrue(turns, session["id"])
            self.assertTrue(
                all(earlier < later for earlier, later in zip(turns, turns[1:])),
                "%s: source turns must strictly increase, got %r" % (session["id"], turns),
            )
            self.assertEqual(turns[-1], session["turns"])
            self.assertGreaterEqual(turns[0], 1)

    def test_a_top_score_exactly_on_the_floor_counts_as_an_answer(self):
        # F4: the implementation keeps a question silent only while the top
        # score is strictly below the floor (``top_score < FLOOR``), so a score
        # equal to the floor lands on the answer side and the absent case fails.
        world = build_world()

        def on_the_floor(memories, query, now, **kwargs):
            memory = list(memories)[0]
            return [memory], [{"memory_id": memory.id, "score": ABSTAIN_SCORE_FLOOR}]

        with mock.patch.object(memorybench, "retrieve_with_candidates", on_the_floor):
            block = memorybench._abstention(world, DEFAULT_K)
        self.assertEqual(block["n"], len(world["questions"]["abstention"]))
        for case in block["cases"]:
            self.assertEqual(case["top_score"], ABSTAIN_SCORE_FLOOR)
            self.assertFalse(case["passed"], case["question"])
        self.assertEqual(block["accuracy"], 0.0)

    def test_absent_questions_are_true_negations_plus_near_miss_traps(self):
        # F1 on #296 asked for a real near miss instead of a negation nobody
        # could be confused by. #439 removes the two trivially absent place
        # questions and adds twelve traps whose subject is always recorded
        # somewhere, each naming the memory it could be borrowed from.
        world = build_world()
        subjects = {memory.meta["key"][0] for memory in world["memories"]}
        recorded = {tuple(memory.meta["key"]) for memory in world["memories"]}
        questions = world["questions"]["abstention"]
        self.assertEqual(len(questions), 20)
        for question in questions:
            key = tuple(question["key"])
            self.assertNotIn(key, recorded, "an absent question must not be recorded")
            self.assertIn(key[0], subjects, "%s must name a real subject" % (key,))
        self.assertNotIn(("Old Mill Road", "coast"), {tuple(q["key"]) for q in questions})
        self.assertNotIn(("the glasshouse", "coast"), {tuple(q["key"]) for q in questions})
        true_negations = {tuple(q["key"]) for q in questions if not q.get("near")}
        self.assertEqual(
            true_negations,
            {
                ("Mira", "hometown"), ("Kaito", "hometown"), ("Rin", "hometown"),
                ("Aya", "hometown"), ("Sena", "pet"), ("Toma", "pet"),
                ("Nao", "pet"), ("Jun", "pet"),
            },
        )
        self.assertNotIn("four of the six", memorybench.__doc__)
        self.assertIn("near-miss traps", memorybench.__doc__)


class MemoryAbstentionTrapTests(unittest.TestCase):
    """#439: twelve near-miss traps in place of the two trivial questions.

    A trap is only a trap when there is something to confuse it with: every
    trap names the ``near`` memory it can be borrowed from, and the test checks
    that memory exists in the world rather than trusting the score.
    """

    def test_twelve_traps_each_name_a_recorded_neighbour_fact(self):
        world = build_world()
        by_id = {memory.id: memory for memory in world["memories"]}
        traps = [q for q in world["questions"]["abstention"] if q.get("near")]
        self.assertEqual(len(traps), 12)
        for trap in traps:
            near = trap["near"]
            self.assertIn(near["memory_id"], by_id, trap["id"])
            memory = by_id[near["memory_id"]]
            self.assertEqual(list(memory.meta["key"]), near["key"], trap["id"])
            self.assertEqual(memory.source_id, near["session"], trap["id"])
            self.assertNotEqual(tuple(trap["key"]), tuple(near["key"]), trap["id"])
            same_subject = trap["key"][0] == near["key"][0]
            same_attribute = trap["key"][1] == near["key"][1]
            self.assertTrue(
                same_subject or same_attribute,
                "%s has nothing to be confused with" % trap["id"],
            )

    def test_at_least_one_trap_only_has_its_near_fact_in_a_neighbours_session(self):
        world = build_world()
        sessions_by_subject = {}
        for memory in world["memories"]:
            sessions_by_subject.setdefault(memory.meta["key"][0], set()).add(memory.source_id)
        cross_session = []
        for trap in world["questions"]["abstention"]:
            near = trap.get("near")
            if not near or near.get("relation") != "neighbour-subject":
                continue
            own = sessions_by_subject.get(trap["key"][0], set())
            self.assertNotIn(
                near["session"], own,
                "%s must not be answerable from the subject's own session" % trap["id"],
            )
            cross_session.append(trap)
        self.assertTrue(cross_session, "at least one trap crosses a session boundary")
        self.assertGreaterEqual(len(cross_session), 4)

    def test_the_suite_counts_twenty_absent_questions_and_no_false_answers(self):
        report = run_memory_suite()
        self.assertEqual(report["categories"]["abstention"]["n"], 20)
        self.assertEqual(report["categories"]["abstention"]["accuracy"], 1.0)
        lines = format_memory(report).splitlines()
        self.assertIn(
            "recall@5 1.000 (n=38) / abstention 1.000 (n=20), 58 checks, 0 failed", lines
        )
        self.assertIn(
            "95% CI (wilson): recall@5 [0.908, 1.000] / abstention [0.839, 1.000]", lines
        )
        self.assertEqual(
            lines[-2],
            "flip 1.000 (n=4) / contradiction 1.000 (n=4), 8 checks, 0 stale revived",
        )

    def test_every_abstention_case_carries_a_unique_id_in_json(self):
        code, out, _ = _run(["bench", "--suite", "memory", "--json"])
        self.assertEqual(code, 0)
        cases = json.loads(out)["categories"]["abstention"]["cases"]
        self.assertEqual(len(cases), 20)
        ids = [case["id"] for case in cases]
        self.assertTrue(all(isinstance(case_id, str) and case_id for case_id in ids), ids)
        self.assertEqual(len(set(ids)), len(ids))


class MemoryCaseIdTests(unittest.TestCase):
    """P21b-5: a failing row must be nameable, not quotable.

    Every case carries an id that is a pure function of the fact it came from,
    so two runs and two reviewers can point at the same row.
    """

    def test_every_case_carries_a_unique_id(self):
        report = run_memory_suite()
        cases = (report["categories"]["single_hop"]["cases"]
                 + report["categories"]["abstention"]["cases"])
        ids = [case.get("id") for case in cases]
        self.assertEqual(sum(1 for case_id in ids if not case_id), 0, ids)
        self.assertEqual(len(set(ids)), len(cases), ids)

    def test_a_single_hop_id_is_derived_from_the_fact_key(self):
        world = build_world()
        expected = [
            "single-hop-%s-%s" % (memorybench._slug(fact["key"][0]),
                                  memorybench._slug(fact["key"][1]))
            for fact in world["questions"]["single_hop"]
        ]
        actual = [case["id"] for case in evaluate(world)["categories"]["single_hop"]["cases"]]
        self.assertEqual(actual, expected)
        self.assertTrue(all(" " not in case_id for case_id in actual), actual)

    def test_ids_do_not_depend_on_iteration_order(self):
        world = build_world()
        forward = {case["id"]: case["question"]
                   for case in evaluate(world)["categories"]["single_hop"]["cases"]}
        reordered = dict(world)
        reordered["questions"] = {
            "single_hop": list(reversed(world["questions"]["single_hop"])),
            "abstention": world["questions"]["abstention"],
        }
        backward = {case["id"]: case["question"]
                    for case in evaluate(reordered)["categories"]["single_hop"]["cases"]}
        self.assertEqual(forward, backward)


class MemorySeedTests(unittest.TestCase):
    """P21b-5: the seed the reader passes is the seed the report states."""

    def test_the_report_states_the_seed_it_scored(self):
        report = run_memory_suite(seed=7)
        self.assertEqual(report["seed"], 7)
        self.assertTrue(format_memory(report).splitlines()[0].endswith("seed 7)"))
        self.assertTrue(format_memory(run_memory_suite()).splitlines()[0].endswith("seed 21)"))

    def test_the_cli_forwards_the_seed_and_stays_deterministic(self):
        first = _run(["bench", "--suite", "memory", "--seed", "7"])
        second = _run(["bench", "--suite", "memory", "--seed", "7"])
        self.assertEqual(first[0], 0)
        self.assertEqual(first[1], second[1])
        self.assertTrue(first[1].splitlines()[0].endswith("seed 7)"))
        default = _run(["bench", "--suite", "memory"])
        self.assertTrue(default[1].splitlines()[0].endswith("seed 21)"))
        self.assertNotEqual(first[1], default[1])

    def test_a_non_integer_seed_is_a_usage_error(self):
        code, _, err = _run(["bench", "--suite", "memory", "--seed", "seven"])
        self.assertEqual(code, 2)
        self.assertIn("--seed must be an integer", err)


class MemoryHoldoutTests(unittest.TestCase):
    """P21b-5: a report that withheld cases says exactly which, and re-scores."""

    def _all_cases(self, seed):
        report = run_memory_suite(seed=seed)
        categories = report["categories"]
        return [case for category in categories.values() for case in category["cases"]]

    def test_the_holdout_block_states_what_it_withheld(self):
        report = run_memory_suite(seed=7, holdout=0.2)
        block = report["holdout"]
        self.assertEqual(block["seed"], 7)
        self.assertEqual(block["fraction"], 0.2)
        self.assertEqual(block["algorithm"], holdout.ALGORITHM)
        self.assertEqual(block["total"], 66)
        self.assertEqual(block["scored"] + block["held_out"], 66)
        self.assertGreaterEqual(block["held_out"], 1)
        expected = sorted(case["id"] for case in self._all_cases(7)
                          if holdout.is_held_out(7, case["id"], 0.2))
        self.assertEqual(sorted(block["held_out_ids"]), expected)

    def test_the_scored_metrics_cover_only_the_kept_cases(self):
        kept = [case for case in self._all_cases(7)
                if not holdout.is_held_out(7, case["id"], 0.2)]
        report = run_memory_suite(seed=7, holdout=0.2)
        categories = report["categories"]
        single, absent = categories["single_hop"], categories["abstention"]
        scored = sum(category["n"] for category in categories.values())
        self.assertEqual(scored, len(kept))
        self.assertEqual(scored, report["holdout"]["scored"])
        self.assertEqual({case["id"] for category in categories.values()
                          for case in category["cases"]},
                         {case["id"] for case in kept})
        self.assertEqual(single["recall_at_5"],
                         sum(1 for case in single["cases"] if case["passed"]) / single["n"])
        self.assertEqual(absent["accuracy"],
                         sum(1 for case in absent["cases"] if case["passed"]) / absent["n"])

    def test_without_holdout_there_is_no_block(self):
        self.assertNotIn("holdout", run_memory_suite(seed=7))

    def test_the_cli_holdout_json_is_deterministic(self):
        argv = ["bench", "--suite", "memory", "--holdout", "0.2", "--seed", "7", "--json"]
        first, second = _run(argv), _run(argv)
        self.assertEqual(first[0], 0)
        self.assertEqual(first[1], second[1])
        block = json.loads(first[1])["holdout"]
        self.assertEqual(block["seed"], 7)
        self.assertEqual(block["total"], 66)

    def test_holdout_without_a_seed_is_a_usage_error(self):
        code, _, err = _run(["bench", "--suite", "memory", "--holdout", "0.2"])
        self.assertEqual(code, 2)
        self.assertIn("--holdout requires --seed", err)

    def test_a_fraction_outside_the_unit_interval_is_a_usage_error(self):
        for fraction in ("0", "1", "1.5", "-0.2", "half"):
            code, _, err = _run(
                ["bench", "--suite", "memory", "--holdout", fraction, "--seed", "7"])
            self.assertEqual(code, 2, fraction)
            self.assertIn("--holdout must be a number between 0 and 1", err)


class MemoryIntervalTests(unittest.TestCase):
    """P21b (#24): a category's point estimate never stands alone.

    58 cases cannot support a two-point regression claim on their own, so every
    category publishes the Wilson interval beside the number it reports.
    """

    def test_a_perfect_score_is_not_certainty(self):
        perfect, empty = wilson_interval(20, 20), wilson_interval(0, 20)
        self.assertLess(perfect["low"], 1.0)
        self.assertEqual((perfect["high"], empty["low"]), (1.0, 0.0))
        self.assertGreater(empty["high"], 0.0)

    def test_the_interval_brackets_the_estimate_and_stays_in_the_unit_range(self):
        for successes, n in ((19, 20), (10, 20), (38, 38), (7, 38), (1, 58)):
            interval = wilson_interval(successes, n)
            self.assertLessEqual(interval["low"], successes / n, (successes, n))
            self.assertGreaterEqual(interval["high"], successes / n, (successes, n))
            self.assertGreaterEqual(interval["low"], 0.0)
            self.assertLessEqual(interval["high"], 1.0)
            self.assertEqual((interval["level"], interval["method"]), (CI_LEVEL, "wilson"))

    def test_more_cases_and_a_lower_level_narrow_the_interval(self):
        small, large = wilson_interval(20, 20), wilson_interval(200, 200)
        self.assertGreater(large["low"], small["low"])
        wide, narrow = wilson_interval(19, 20, 0.99), wilson_interval(19, 20, 0.90)
        self.assertLess(wide["low"], narrow["low"])
        self.assertGreater(wide["high"], narrow["high"])

    def test_an_empty_sample_has_no_interval_and_a_bad_count_is_refused(self):
        self.assertIsNone(wilson_interval(0, 0))
        for bad in ((21, 20), (-1, 20), (0, -1)):
            with self.assertRaises(ValueError):
                wilson_interval(*bad)
        for level in (0.0, 1.0, 1.5):
            with self.assertRaises(ValueError):
                wilson_interval(1, 2, level)

    def test_every_category_publishes_the_interval_of_what_it_scored(self):
        for report in (run_memory_suite(), run_memory_suite(seed=7, holdout=0.2)):
            for name, category in report["categories"].items():
                metric = category.get("recall_at_5", category.get("accuracy"))
                interval = category["ci"]
                self.assertIsNotNone(interval, name)
                self.assertLessEqual(interval["low"], metric, name)
                self.assertGreaterEqual(interval["high"], metric, name)
                self.assertEqual(interval["method"], "wilson")
        self.assertEqual(run_memory_suite()["categories"]["abstention"]["ci"],
                         run_memory_suite()["categories"]["abstention"]["ci"])


class MemorySupersessionTests(unittest.TestCase):
    """P21c (#24): a replaced claim must not come back beside the current one.

    ``preference_flip`` and ``contradiction`` are the two categories the pinned
    world cannot carry, so they score their own corpus. The negative control is
    the point of the category: reopening a stale window must turn the case red,
    and it must turn it red even when the current claim still ranks first.
    """

    def _pairs(self):
        world = memorybench.build_supersession_world()
        by_id = {memory.id: memory for memory in world["memories"]}
        return [(by_id[question["stale_id"]], by_id[question["current_id"]], question)
                for question in world["questions"]]

    def test_the_stale_row_carries_a_real_closed_window(self):
        pairs = self._pairs()
        self.assertEqual(len(pairs), 8)
        for stale, current, question in pairs:
            self.assertEqual(stale.status, "superseded", question["id"])
            self.assertEqual(stale.superseded_by, current.id, question["id"])
            self.assertEqual(stale.valid_to, current.valid_from, question["id"])
            self.assertFalse(stale.is_valid_at(current.valid_from), question["id"])
            self.assertTrue(current.is_valid_at(NOW), question["id"])
            self.assertEqual(stale.meta["key"], current.meta["key"], question["id"])
            self.assertNotEqual(stale.meta["object"], current.meta["object"], question["id"])

    def test_a_flip_happens_later_in_one_session_and_a_contradiction_across_two(self):
        for stale, current, question in self._pairs():
            if question["category"] == "preference_flip":
                self.assertEqual(stale.source_id, current.source_id, question["id"])
                self.assertGreater(current.source_turn, stale.source_turn, question["id"])
            else:
                self.assertEqual(question["category"], "contradiction", question["id"])
                self.assertNotEqual(stale.source_id, current.source_id, question["id"])

    def test_the_current_claim_is_retrieved_and_the_stale_one_is_never_a_candidate(self):
        report = run_memory_suite()
        for name in ("preference_flip", "contradiction"):
            category = report["categories"][name]
            self.assertEqual(category["n"], 4, name)
            self.assertEqual(category["recall_at_5"], 1.0, name)
            self.assertEqual(category["accuracy"], 1.0, name)
            self.assertEqual(category["stale_revived"], 0, name)
            self.assertEqual(category["ci"]["method"], "wilson", name)
            for case in category["cases"]:
                self.assertIsNotNone(case["rank"], case["id"])
                self.assertFalse(case["stale_revived"], case["id"])
        ids = [case["id"] for category in report["categories"].values()
               for case in category["cases"]]
        self.assertEqual(len(set(ids)), len(ids))

    def test_a_revived_stale_row_fails_the_case_even_when_the_current_one_ranks_first(self):
        world = memorybench.build_supersession_world()
        reopened = [replace(memory, status="active", valid_to=None, superseded_by=None)
                    if memory.status == "superseded" else memory
                    for memory in world["memories"]]
        cases = memorybench._supersession_cases(dict(world, memories=reopened),
                                                DEFAULT_K, "contradiction")
        self.assertTrue(cases)
        for case in cases:
            self.assertEqual(case["rank"], 1, case["id"])
            self.assertTrue(case["stale_revived"], case["id"])
            self.assertFalse(case["passed"], case["id"])

    def test_the_suite_fails_when_a_supersession_category_misses_its_floor(self):
        self.assertTrue(run_memory_suite()["passed"])
        self.assertEqual(run_memory_suite()["thresholds"]["min_supersession"],
                         DEFAULT_MIN_SUPERSESSION)
        self.assertFalse(run_memory_suite(min_supersession=1.01)["passed"])

    def test_the_same_seed_rebuilds_the_same_supersession_cases(self):
        first, second = run_memory_suite()["categories"], run_memory_suite()["categories"]
        for name in ("preference_flip", "contradiction"):
            self.assertEqual(first[name], second[name], name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
