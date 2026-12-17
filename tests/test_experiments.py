"""#28 follow-up: deterministic persona A/B experiment assignment."""

import copy
import unittest

from lares.experiments import (
    ASSIGNMENT_ALGORITHM,
    EXPERIMENT_VERSION,
    Experiment,
    ExperimentError,
    assign_arm,
    assignment_record,
    parse_experiment,
    verify_assignment,
)
from lares.repository import SqliteRepository
from lares.service import App

ARMS = [
    {"name": "treatment", "persona_version_id": "pv_treatment", "weight": 1},
    {"name": "control", "persona_version_id": "pv_control", "weight": 1},
]


class ExperimentTests(unittest.TestCase):
    def experiment(self, payload=None):
        return parse_experiment(payload or {
            "name": "onboarding",
            "arms": copy.deepcopy(ARMS),
        })

    def test_parse_normalises_arms_and_definition_hash_is_order_invariant(self):
        one = parse_experiment({"name": "onboarding", "arms": ARMS})
        two = parse_experiment({
            "name": "onboarding", "arms": list(reversed(ARMS)),
        })
        self.assertEqual(one, two)
        self.assertEqual([arm.name for arm in one.arms], ["control", "treatment"])
        self.assertEqual(one.definition_hash, two.definition_hash)
        self.assertEqual(len(one.definition_hash), 64)
        self.assertEqual(verify_assignment(
            one, "conv_alpha", arm="control",
            persona_version_id="pv_control"), True)
        self.assertEqual(verify_assignment(
            one, "conv_alpha", arm="treatment",
            persona_version_id="pv_control"), False)

    def test_known_vectors_stay_stable_across_restarts(self):
        experiment = self.experiment()
        expected = {
            "conv_alpha": "control",
            "conv_beta": "treatment",
            "conv_gamma": "treatment",
            "conv_delta": "control",
            "conv_epsilon": "control",
        }
        self.assertEqual(
            {cid: assign_arm(experiment, cid).name for cid in expected},
            expected,
        )
        self.assertEqual(
            assign_arm(experiment, "conv_alpha").persona_version_id,
            "pv_control",
        )

    def test_weighted_assignment_is_reproducible_and_follows_weights(self):
        experiment = parse_experiment({
            "name": "rollout",
            "salt": "s1",
            "arms": [
                {"name": "treatment", "persona_version_id": "pv_treatment",
                 "weight": 3},
                {"name": "control", "persona_version_id": "pv_control",
                 "weight": 1},
            ],
        })
        self.assertEqual(
            experiment.definition_hash,
            "2c17bd6ab2e905df1e5f3e42b25608a71a1d3344e5674c215e435f3f2400a185",
        )
        first = [assign_arm(experiment, f"conv_{i}").name for i in range(1000)]
        second = [assign_arm(experiment, f"conv_{i}").name for i in range(1000)]
        self.assertEqual(first, second)
        treatment = first.count("treatment")
        self.assertTrue(700 <= treatment <= 820, treatment)
        self.assertEqual(treatment + first.count("control"), 1000)
        resalted = parse_experiment({
            "name": "rollout",
            "salt": "s2",
            "arms": [
                {"name": "treatment", "persona_version_id": "pv_treatment",
                 "weight": 3},
                {"name": "control", "persona_version_id": "pv_control",
                 "weight": 1},
            ],
        })
        self.assertNotEqual(experiment.definition_hash,
                            resalted.definition_hash)
        self.assertNotEqual(first, [
            assign_arm(resalted, f"conv_{i}").name for i in range(1000)
        ])

    def test_assignment_record_names_version_hash_and_algorithm(self):
        experiment = self.experiment()
        record = assignment_record(experiment, "conv_beta")
        self.assertEqual(record, {
            "algorithm": ASSIGNMENT_ALGORITHM,
            "experiment": "onboarding",
            "experiment_hash": experiment.definition_hash,
            "arm": "treatment",
            "persona_version_id": "pv_treatment",
        })
        self.assertEqual(EXPERIMENT_VERSION, "persona-experiment/1")

    def test_invalid_definitions_are_refused_with_clear_errors(self):
        cases = [
            ("not-an-object", "experiment must be an object"),
            ({"name": "x"}, "arms must be a list"),
            ({"name": "", "arms": ARMS}, "experiment name"),
            ({"name": "x" * 121, "arms": ARMS}, "experiment name"),
            ({"name": "x", "salt": 7, "arms": ARMS}, "salt must be a string"),
            ({"name": "x", "salt": "s" * 121, "arms": ARMS}, "salt"),
            ({"name": "x", "unknown": True, "arms": ARMS},
             "unknown experiment key"),
            ({"name": "x", "arms": [ARMS[0]]}, "between 2 and"),
            ({"name": "x", "arms": ARMS * 11}, "between 2 and"),
            ({"name": "x", "arms": [ARMS[0], "not-an-arm"]},
             "arms[1] must be an object"),
            ({"name": "x", "arms": [
                ARMS[0], {"name": "other", "persona_version_id": "pv_x",
                           "extra": 1},
            ]}, "unknown key"),
            ({"name": "x", "arms": [
                ARMS[0], {"name": "treatment", "persona_version_id": "pv_c",
                           "weight": 1},
            ]}, "duplicate experiment arm"),
            ({"name": "x", "arms": [
                ARMS[0], {"name": "other", "persona_version_id": "pv_treatment",
                           "weight": 1},
            ]}, "same persona version"),
            ({"name": "x", "arms": [
                ARMS[0], {"name": "control", "persona_version_id": "",
                           "weight": 1},
            ]}, "persona_version_id"),
        ]
        for weight in (0, True, float("nan"), 1e9):
            cases.append(({"name": "x", "arms": [
                ARMS[0], {"name": "control", "persona_version_id": "pv_c",
                           "weight": weight},
            ]}, "arm weight"))
        for payload, message in cases:
            with self.subTest(payload=payload):
                with self.assertRaises(ExperimentError) as caught:
                    parse_experiment(payload)
                self.assertIn(message, str(caught.exception))

    def test_assignment_requires_parsed_experiment_and_conversation_id(self):
        experiment = self.experiment()
        for bad in ("", "   ", None, 7):
            with self.assertRaises(ExperimentError):
                assign_arm(experiment, bad)
        with self.assertRaises(ExperimentError):
            assign_arm({"name": "raw"}, "conv_alpha")
        self.assertIsInstance(experiment, Experiment)


def _experiment_payload(repo, character_id, name="onboarding"):
    versions = repo.list_persona_versions(character_id)
    versions.append(repo.save_persona_version(
        character_id=character_id, spec={"voice": "warm"}))
    return {"name": name, "arms": [
        {"name": "control", "persona_version_id": versions[0]["id"]},
        {"name": "treatment", "persona_version_id": versions[-1]["id"], "weight": 2}]}


class PersonaExperimentApiTests(unittest.TestCase):
    def setUp(self):
        self.app = App(token="operator", auth_secret="secret")
        self.admin = {"Authorization": "Bearer operator"}
        status, character = self.app.dispatch(
            "POST", "/v1/characters", {"name": "Aurelia"}, self.admin)
        self.assertEqual(status, 201)
        self.path = f"/v1/characters/{character['id']}/experiments"
        self.body = _experiment_payload(self.app.repo, character["id"])

    def _decisions(self, app=None):
        events = (app or self.app).repo.list_events(event_type="decision.recorded")
        return [e["payload"] for e in events
                if e["payload"].get("action") == "persona_experiment_created"]

    def test_define_replays_idempotently_and_audits_once(self):
        status, stored = self.app.dispatch("POST", self.path, self.body, self.admin)
        self.assertEqual(status, 201)
        status, replay = self.app.dispatch("POST", self.path,
            {**self.body, "arms": self.body["arms"][::-1]}, self.admin)
        self.assertEqual((status, replay["id"], replay["definition_hash"]),
                         (201, stored["id"], stored["definition_hash"]))
        self.assertTrue(stored["id"].startswith("pex_"))
        self.assertEqual([a["name"] for a in stored["definition"]["arms"]],
                         ["control", "treatment"])
        decisions = self._decisions()
        self.assertEqual(len(decisions), 1)
        record = decisions[0]
        self.assertEqual((record["subject"], record["actor"], record["outcome"],
                          record["policy_version"], record["model_version"],
                          record["scores"], len(record["inputs_hash"])),
                         (stored["id"], "service", "created", "persona-experiment/1",
                          "sha256-weighted-v1", {"arms": 2.0}, 64))
        self.assertTrue(record["decision_id"].startswith("dec_"))

    def test_list_paginates_and_stays_inside_role_and_tenant(self):
        self.app.dispatch("POST", self.path, self.body, self.admin)
        self.app.dispatch("POST", self.path,
                          {**self.body, "name": "onboarding-2"}, self.admin)
        status, page = self.app.dispatch("GET", self.path + "?limit=1", headers=self.admin)
        status2, rest = self.app.dispatch(
            "GET", self.path + "?limit=1&cursor=" + page["next_cursor"], headers=self.admin)
        self.assertEqual((status, status2,
                          {page["items"][0]["name"], rest["items"][0]["name"]}),
                         (200, 200, {"onboarding", "onboarding-2"}))
        self.assertEqual(self.app.dispatch(
            "GET", self.path + "?limit=x", headers=self.admin)[0], 400)
        status, member = self.app.dispatch(
            "POST", "/v1/auth/session", {"user_id": "m"}, self.admin)
        self.assertEqual(status, 201)
        status, other = self.app.dispatch("POST", "/v1/auth/session",
            {"user_id": "a", "tenant_id": "acme", "roles": ["admin"]}, self.admin)
        self.assertEqual(status, 201)
        for headers, expected in (
            ({"Authorization": "Bearer " + member["token"]}, 403),
            ({"Authorization": "Bearer " + other["token"]}, 404),
        ):
            for method, body in (("GET", None), ("POST", self.body)):
                self.assertEqual(self.app.dispatch(
                    method, self.path, body, headers)[0], expected)

    def test_invalid_conflicting_and_unknown_versions_are_typed(self):
        status, error = self.app.dispatch("POST", self.path, {"name": "x"}, self.admin)
        self.assertEqual((status, error["error"]["code"]), (400, "bad_request"))
        self.assertEqual(self.app.dispatch(
            "POST", self.path, self.body, self.admin)[0], 201)
        conflict = self.app.dispatch(
            "POST", self.path, {**self.body, "salt": "s2"}, self.admin)
        self.assertEqual((conflict[0], conflict[1]["error"]["code"]),
                         (409, "persona_experiment_conflict"))
        missing = self.app.dispatch("POST", self.path, {"name": "bad", "arms": [
            {"name": "a", "persona_version_id": "pv_missing"},
            {"name": "b", "persona_version_id":
                self.body["arms"][0]["persona_version_id"]}]}, self.admin)
        self.assertEqual((missing[0], missing[1]["error"]["code"]),
                         (404, "persona_version_not_found"))
        self.assertEqual(self.app.dispatch("POST",
            "/v1/characters/lar_missing/experiments", self.body, self.admin)[0], 404)
        self.assertEqual(len(self._decisions()), 1)

    def test_sqlite_adapter_runs_the_route_and_records_one_decision(self):
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        app = App(token="operator", auth_secret="secret", repository=repo)
        status, character = app.dispatch(
            "POST", "/v1/characters", {"name": "Aurelia"}, self.admin)
        self.assertEqual(status, 201)
        path = f"/v1/characters/{character['id']}/experiments"
        body = _experiment_payload(repo, character["id"], name="sqlite")
        first = app.dispatch("POST", path, body, self.admin)
        replay = app.dispatch("POST", path, body, self.admin)
        self.assertEqual(
            (first[0], replay[0], first[1]["id"]), (201, 201, replay[1]["id"]))
        self.assertEqual(len(self._decisions(app)), 1)


if __name__ == "__main__":
    unittest.main()
