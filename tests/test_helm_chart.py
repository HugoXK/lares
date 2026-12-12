"""P59 (#63): the Helm chart renders, fails loudly, and never holds a secret.

The chart is the deployment contract, so these tests render it with the same
binary an operator runs instead of re-implementing template rules in Python.
``helm`` is an external tool: without it the class skips rather than pretending
the chart was checked. No CI job installs ``helm`` yet, so this module skips
everywhere until a workflow PR adds one; run it locally with ``helm`` and
``kubeconform`` on PATH. That gap is deliberate and tracked, not hidden: the
chart ships with local render evidence only.
"""

import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHART = ROOT / "deploy" / "helm" / "lares"
HELM = shutil.which("helm")
KUBECONFORM = shutil.which("kubeconform")


def render(*args, check=True):
    return subprocess.run(
        [HELM, "template", "lares", str(CHART), *args],
        capture_output=True,
        text=True,
        check=check,
        timeout=120,
    )


@unittest.skipUnless(HELM, "helm is not installed")
class HelmChartTests(unittest.TestCase):
    def test_the_chart_lints_strict(self):
        result = subprocess.run(
            [HELM, "lint", "--strict", str(CHART)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_default_render_has_the_api_workloads(self):
        output = render().stdout
        self.assertEqual(output.count("kind: Deployment"), 1)
        for kind in ("Service", "PodDisruptionBudget", "ServiceAccount"):
            self.assertIn("kind: " + kind, output)
        self.assertNotIn("kind: Job", output)

    def test_missing_secret_fails_with_a_message_that_names_it(self):
        result = render("--set", "existingSecret=", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("existingSecret is required", result.stderr)

    def test_blank_probe_path_fails_with_a_message_that_names_it(self):
        result = render("--set", "probes.readiness.path=", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("probes.readiness.path is required", result.stderr)

    def test_no_secret_is_templated(self):
        output = render("--set", "existingSecret=prod-secrets").stdout
        self.assertNotIn("kind: Secret", output)
        self.assertNotIn("stringData:", output)
        self.assertIn("name: prod-secrets", output)

    def test_a_digest_wins_over_the_tag(self):
        digest = "sha256:" + "a" * 64
        output = render("--set", "image.digest=" + digest).stdout
        self.assertIn("image: ghcr.io/hugoxk/lares@" + digest, output)

    @unittest.skipUnless(KUBECONFORM, "kubeconform is not installed")
    def test_rendered_manifests_pass_kubeconform_strict(self):
        result = subprocess.run(
            [KUBECONFORM, "-strict", "-summary", "-kubernetes-version", "1.29.0"],
            input=render().stdout,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
