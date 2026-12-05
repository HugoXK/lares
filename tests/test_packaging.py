"""Packaging contract (#271): `make dist` builds both artifacts and the wheel installs clean.

The build goes through setuptools' PEP 517 hooks, so the target needs no `build`
package and no network; the install runs in a fresh virtualenv with `--no-index`,
so a wheel that reaches for a dependency the tree does not declare fails here.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import tomllib

REPO_ROOT = Path(__file__).resolve().parent.parent

# Run inside the clean venv, from a directory outside the tree, so the only
# importable copy of the package is the installed wheel.
PROBE = """
import importlib.resources as resources

import lares
import lares.cli
import lares.server

print(lares.__version__)
print(resources.files("lares").joinpath("openapi.json").is_file())
"""


def project_version() -> str:
    with (REPO_ROOT / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)["project"]["version"]


class DistTargetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.version = project_version()
        cls.make = shutil.which("make")
        if cls.make is None:
            raise unittest.SkipTest("make is not installed")
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmpdir = Path(cls._tmp.name)
        cls.dist_dir = cls.tmpdir / "dist"
        cls.build = subprocess.run(
            [cls.make, "dist", f"DIST_DIR={cls.dist_dir}"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=600,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_dist_builds_exactly_a_wheel_and_an_sdist(self) -> None:
        self.assertEqual(self.build.returncode, 0, self.build.stderr)
        built = sorted(path.name for path in self.dist_dir.iterdir() if path.is_file())
        self.assertEqual(
            built,
            sorted(
                [
                    f"lares-{self.version}-py3-none-any.whl",
                    f"lares-{self.version}.tar.gz",
                ]
            ),
        )

    def test_the_artifacts_follow_pyproject_instead_of_a_hand_written_version(self) -> None:
        makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
        self.assertNotIn(
            self.version,
            makefile,
            "the version belongs in pyproject.toml; a literal in the Makefile goes stale on a bump",
        )

    def test_the_wheel_installs_and_imports_in_a_clean_venv(self) -> None:
        wheel = self.dist_dir / f"lares-{self.version}-py3-none-any.whl"
        venv = self.tmpdir / "venv"
        subprocess.run(
            [sys.executable, "-m", "venv", str(venv)],
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
        python = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        install = subprocess.run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--no-index",
                "--no-deps",
                "--quiet",
                str(wheel),
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(install.returncode, 0, install.stderr)
        probe = subprocess.run(
            [str(python), "-c", PROBE],
            cwd=self.tmpdir,
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(probe.returncode, 0, probe.stderr)
        version_line, openapi_line = probe.stdout.split()
        self.assertEqual(version_line, self.version)
        self.assertEqual(openapi_line, "True", "package data missing from the wheel")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
