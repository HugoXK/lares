"""The signed safety-policy pack (#628 P46c-4).

These tests are about the pack telling the truth: what the tree actually
contains, which artifact is missing, and whether the file still describes the
tree it was signed for. A pack that verified after a matrix change would be a
worse-than-useless release gate.
"""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from lares import compliance
from lares.cli import main
from lares.compliance import (
    PACK_FILE,
    SIGNATURE_FILE,
    ArtifactError,
    age_artifact,
    assemble,
    build_pack,
    collect,
    dsar_artifact,
    incidents_artifact,
    red_team_artifact,
    tests_artifact,
    verify_pack,
    write_pack,
)
from lares.evidence import KEY_ENV, KEY_FILE_ENV

KEY = "00112233445566778899aabbccddeeff"
COMMIT = "a" * 40
OTHER = "b" * 40


class CollectorTests(unittest.TestCase):
    def test_the_age_artifact_reads_the_running_matrix(self):
        row = age_artifact()
        self.assertEqual(row["status"], "present")
        self.assertGreaterEqual(row["matrix_version"], 1)
        self.assertEqual(row["regions"], sorted(row["regions"]))
        self.assertIn("US", row["regions"])

    def test_a_missing_module_is_absent_not_an_empty_artifact(self):
        def removed():
            raise ImportError("no crisis policy in this tree")

        with mock.patch.dict(compliance.COLLECTORS, {"crisis": removed}):
            row = collect()["crisis"]
        self.assertEqual(row["status"], "absent")
        self.assertIn("no crisis policy", row["reason"])


class AssembleTests(unittest.TestCase):
    def test_a_required_absent_artifact_fails_and_names_itself(self):
        with self.assertRaises(ArtifactError) as caught:
            assemble({"age": age_artifact()}, required=("age", "crisis"), commit=COMMIT)
        self.assertEqual(caught.exception.field, "crisis")

    def test_a_short_commit_is_refused(self):
        with self.assertRaises(ArtifactError) as caught:
            assemble({}, required=("age",), commit="abc123")
        self.assertEqual(caught.exception.field, "commit")

    def test_an_unknown_artifact_is_refused(self):
        with self.assertRaises(ArtifactError) as caught:
            assemble({}, required=("age", "vibes"), commit=COMMIT)
        self.assertEqual(caught.exception.field, "vibes")

    def test_the_pack_carries_no_subject_fields(self):
        pack = assemble({"age": age_artifact()}, required=("age",), commit=COMMIT)
        self.assertEqual(
            set(pack), {"version", "created_at", "commit", "required", "artifacts"}
        )
        self.assertNotIn("user_id", json.dumps(pack))


class SigningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = os.path.join(self.tmp.name, "pack")
        patcher = mock.patch.dict(os.environ, {KEY_ENV: KEY})
        patcher.start()
        self.addCleanup(patcher.stop)

    def pack(self, artifacts=None):
        pack = assemble(
            artifacts or {"age": age_artifact()}, required=("age",), commit=COMMIT
        )
        write_pack(self.directory, pack, bytes.fromhex(KEY))
        return pack

    def test_a_pack_round_trips_and_binds_its_commit(self):
        self.pack()
        self.assertEqual(verify_pack(self.directory, commit=COMMIT)["commit"], COMMIT)
        with self.assertRaises(ArtifactError) as caught:
            verify_pack(self.directory, commit=OTHER)
        self.assertEqual(caught.exception.field, "commit")

    def test_verify_recollects_and_catches_a_moved_matrix(self):
        self.pack({"age": {**age_artifact(), "matrix_version": 999}})
        with self.assertRaises(ArtifactError) as caught:
            verify_pack(self.directory, commit=COMMIT)
        self.assertEqual(caught.exception.field, "age")

    def test_an_edited_payload_breaks_the_signature(self):
        self.pack()
        path = os.path.join(self.directory, PACK_FILE)
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        payload["artifacts"]["age"]["matrix_version"] = 999
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        with self.assertRaises(ArtifactError) as caught:
            verify_pack(self.directory, commit=COMMIT)
        self.assertEqual(caught.exception.field, "signature")

    def test_an_absent_required_artifact_in_a_signed_pack_fails(self):
        payload = assemble({"age": age_artifact()}, required=("age",), commit=COMMIT)
        payload["artifacts"]["age"] = {"status": "absent", "reason": "gone"}
        write_pack(self.directory, payload, bytes.fromhex(KEY))
        with self.assertRaises(ArtifactError) as caught:
            verify_pack(self.directory, commit=COMMIT)
        self.assertEqual(caught.exception.field, "age")

    def test_a_pack_without_a_signature_file_is_refused(self):
        self.pack()
        os.unlink(os.path.join(self.directory, SIGNATURE_FILE))
        with self.assertRaises(ArtifactError) as caught:
            verify_pack(self.directory, commit=COMMIT)
        self.assertEqual(caught.exception.field, "signature")

    def test_the_cli_builds_and_verifies(self):
        argv = ["compliance", "build", "--out", self.directory, "--require", "age"]
        self.assertEqual(main(argv + ["--commit", COMMIT]), 0)
        self.assertEqual(
            main(["compliance", "verify", self.directory, "--commit", COMMIT]), 0
        )
        self.assertEqual(
            main(["compliance", "verify", self.directory, "--commit", OTHER]), 1
        )

    def test_the_cli_reports_a_missing_key_without_a_traceback(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(KEY_ENV, None)
            os.environ.pop(KEY_FILE_ENV, None)
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                build_code = main(
                    ["compliance", "build", "--out", self.directory, "--commit", COMMIT]
                )
                verify_code = main(
                    ["compliance", "verify", self.directory, "--commit", COMMIT]
                )
        self.assertEqual((build_code, verify_code), (1, 1))
        self.assertIn("compliance: key: no evidence key", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())



class GateTests(unittest.TestCase):
    def test_the_default_gate_requires_every_known_artifact(self):
        def removed():
            raise ImportError("not in this tree")

        with mock.patch.dict(compliance.COLLECTORS, {"crisis": removed}):
            with self.assertRaises(ArtifactError) as caught:
                build_pack(commit=COMMIT)
        self.assertEqual(caught.exception.field, "crisis")

    def test_a_scoped_pack_is_explicit_about_what_it_requires(self):
        pack = build_pack(required=("age",), commit=COMMIT)
        self.assertEqual(pack["required"], ["age"])
        self.assertEqual(pack["artifacts"]["age"]["status"], "present")

    def test_a_failed_proof_fails_the_gate(self):
        artifact = {"status": "present", "passed": False}
        with self.assertRaises(ArtifactError) as caught:
            assemble({"tests": artifact}, required=("tests",), commit=COMMIT)
        self.assertEqual(caught.exception.field, "tests")


class ProofArtifactTests(unittest.TestCase):
    def test_the_age_artifact_names_each_region_method(self):
        row = age_artifact()
        self.assertEqual(sorted(row["required_levels"]), row["regions"])
        self.assertTrue(
            set(row["required_levels"].values())
            <= {"none", "self_declared", "document", "vendor"}
        )

    def test_the_tests_artifact_records_the_controls_result(self):
        row = tests_artifact()
        self.assertEqual(row["status"], "present")
        self.assertEqual(row["suite"], "controls")
        self.assertGreater(row["cases"], 0)
        self.assertTrue(row["passed"])

    def test_the_red_team_artifact_covers_every_case(self):
        row = red_team_artifact()
        self.assertEqual(row["status"], "present")
        self.assertGreater(row["cases"], 0)
        self.assertEqual(sum(row["categories"].values()), row["cases"])
        self.assertEqual(row["failed"], len(row["failures"]))
        self.assertTrue(row["passed"])

    def test_the_incidents_artifact_captures_and_acknowledges(self):
        row = incidents_artifact()
        self.assertEqual(row["status"], "present")
        self.assertTrue(row["passed"])
        self.assertEqual(row["escalations"], 1)
        self.assertEqual(row["acknowledged"], 1)
        self.assertTrue(row["handoff_required"])
        self.assertEqual(row["severity"], "imminent")
        self.assertNotIn("compliance-tabletop", json.dumps(row))

    def test_the_dsar_artifact_proves_erasure(self):
        row = dsar_artifact()
        self.assertEqual(row["status"], "present")
        self.assertTrue(row["passed"])
        self.assertGreater(row["before"]["memories"], 0)
        self.assertGreater(row["before"]["messages"], 0)
        self.assertEqual(row["after"]["memories"], 0)
        self.assertEqual(row["after"]["conversations"], 0)
        self.assertEqual(row["after"]["messages"], 0)
        self.assertEqual(row["escalations_erased"], 1)
        self.assertEqual(row["markers"], 1)
        self.assertNotIn("compliance-tabletop", json.dumps(row))

    def test_verify_recollects_a_proof_artifact(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with mock.patch.dict(os.environ, {KEY_ENV: KEY}):
            tampered = {**tests_artifact(), "cases": 0}
            pack = assemble({"tests": tampered}, required=("tests",), commit=COMMIT)
            write_pack(tmp.name, pack, bytes.fromhex(KEY))
            with self.assertRaises(ArtifactError) as caught:
                verify_pack(tmp.name, commit=COMMIT)
        self.assertEqual(caught.exception.field, "tests")


if __name__ == "__main__":
    unittest.main()
