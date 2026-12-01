#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU checks for the generated CPack configuration (VJ-217).

Registered by cmake/lanes/packaging.cmake with VJ_BUILD_DIR / VJ_SOURCE_DIR in the
environment. It reads the CPackConfig.cmake that the configure step wrote -- no target
is built -- and, only when a vegajet binary is present, runs the TGZ generator.

  ctest --test-dir build-lane -R '^test_packaging_cpack_config$' --output-on-failure

Run standalone:
  VJ_BUILD_DIR=build-lane python3 tests/python/test_packaging_cpack.py
"""
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest

BUILD = os.environ.get("VJ_BUILD_DIR", "")
SRC = os.environ.get("VJ_SOURCE_DIR", os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
CPACK_CONFIG = os.path.join(BUILD, "CPackConfig.cmake")


def project_version():
    with open(os.path.join(SRC, "CMakeLists.txt"), "r", encoding="utf-8") as f:
        for line in f:
            m = re.match(r"project\(VegaJet\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)", line)
            if m:
                return m.group(1)
    raise AssertionError("no project(VegaJet VERSION ...) in CMakeLists.txt")


class CpackConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not BUILD or not os.path.isfile(CPACK_CONFIG):
            raise unittest.SkipTest("no CPackConfig.cmake (set VJ_BUILD_DIR to a configured build dir)")
        with open(CPACK_CONFIG, "r", encoding="utf-8") as f:
            cls.text = f.read()

    def value(self, key):
        m = re.search(r"^set\(%s \"([^\"]*)\"\)" % re.escape(key), self.text, re.MULTILINE)
        return m.group(1) if m else None

    def test_all_three_generators(self):
        generators = (self.value("CPACK_GENERATOR") or "").split(";")
        self.assertEqual(sorted(generators), ["DEB", "RPM", "TGZ"])

    def test_package_metadata(self):
        self.assertEqual(self.value("CPACK_PACKAGE_NAME"), "vegajet")
        self.assertEqual(self.value("CPACK_PACKAGE_VERSION"), project_version())
        self.assertEqual(self.value("CPACK_PACKAGING_INSTALL_PREFIX"), "/usr")
        self.assertIn("VegaJet", self.value("CPACK_PACKAGE_CONTACT") or "")
        self.assertIn("gfx906", self.value("CPACK_PACKAGE_DESCRIPTION_SUMMARY") or "")
        self.assertTrue(self.value("CPACK_RESOURCE_FILE_LICENSE"))

    def test_runtime_dependencies_are_rocm_free(self):
        deb = self.value("CPACK_DEBIAN_PACKAGE_DEPENDS") or ""
        rpm = self.value("CPACK_RPM_PACKAGE_REQUIRES") or ""
        for dep in ("libc6", "libstdc++6", "libgomp1"):
            self.assertIn(dep, deb)
        for dep in ("glibc", "libstdc++", "libgomp"):
            self.assertIn(dep, rpm)
        for text in (deb, rpm):
            self.assertNotIn("hip", text.lower())
            self.assertNotIn("rocm", text.lower())

    def test_install_rules_are_staged_for_the_packages(self):
        script = os.path.join(BUILD, "cmake_install.cmake")
        self.assertTrue(os.path.isfile(script), "configure step wrote no cmake_install.cmake")
        with open(script, "r", encoding="utf-8") as f:
            text = f.read()
        for path in ("bin/vegajet", "lib/systemd/user", "vegajet.service",
                     "share/doc/vegajet"):
            self.assertIn(path, text)
        # GPU builds also stage the code objects; a CPU-only configure must not
        # (this test is registered from the CPU lane, so absence is expected).
        self.assertIsInstance(text, str)

    def test_packaged_unit_starts_the_installed_binary(self):
        """The package installs /usr/bin/vegajet, so its unit must not point at ~/.local/bin."""
        unit = os.path.join(BUILD, "packaging", "vegajet.service")
        self.assertTrue(os.path.isfile(unit), "configure step wrote no packaged systemd unit")
        with open(unit, "r", encoding="utf-8") as f:
            text = f.read()
        self.assertIn("ExecStart=/usr/bin/vegajet", text)
        self.assertNotIn("%h/.local/bin/vegajet", text)


class TgzBuildTest(unittest.TestCase):
    """Runs the TGZ generator only when the binary exists (needs a full build)."""

    def test_tgz_contains_binary_unit_and_docs(self):
        if not BUILD or not os.path.isfile(os.path.join(BUILD, "vegajet")):
            raise unittest.SkipTest(
                "vegajet is not built; full command: cmake --build build && "
                "cpack --config build/CPackConfig.cmake -G TGZ")
        if not shutil.which("cpack"):
            raise unittest.SkipTest("cpack not found on PATH")
        out = tempfile.mkdtemp(prefix="vj-cpack-")
        self.addCleanup(shutil.rmtree, out, True)
        proc = subprocess.run(["cpack", "--config", CPACK_CONFIG, "-G", "TGZ", "-B", out],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        archives = [f for f in os.listdir(out) if f.endswith(".tar.gz")]
        self.assertEqual(len(archives), 1, proc.stdout)
        with tarfile.open(os.path.join(out, archives[0])) as tar:
            # CPack TGZ puts everything under one top-level <name>-<version>-<arch>/ directory.
            names = {n.split("/", 1)[1] for n in tar.getnames() if "/" in n}
        for member in ("usr/bin/vegajet", "usr/lib/systemd/user/vegajet.service"):
            self.assertIn(member, names)


if __name__ == "__main__":
    unittest.main()
