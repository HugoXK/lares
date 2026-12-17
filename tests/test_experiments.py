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


if __name__ == "__main__":
    unittest.main()
