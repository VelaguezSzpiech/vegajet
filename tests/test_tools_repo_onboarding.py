# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only checks for agent routing, source notices, and build dependency parity."""

import json
from pathlib import Path
import re
import unittest
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / ".agents" / "skills"
LINK = re.compile(r"(?<!!)\[[^\]]+\]\(([^ )]+)\)")


def relative_links(path):
    """Check literal Markdown links, not code samples or external URLs."""
    fenced = False
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        if fenced:
            continue
        for match in LINK.finditer(line):
            url = urlsplit(match.group(1))
            if url.scheme or url.netloc or not url.path or url.path.startswith("/"):
                continue
            if "$" not in url.path and not url.path.startswith("<"):
                yield line_no, url.path


class RepoOnboardingTest(unittest.TestCase):
    def test_every_parent_skill_is_indexed(self):
        actual = {f.relative_to(SKILLS).as_posix() for f in SKILLS.glob("*/SKILL.md")}
        routed = {
            dest for _, dest in relative_links(SKILLS / "README.md")
            if dest.endswith("/SKILL.md")
        }
        self.assertEqual(actual, routed)

    def test_skill_reference_links_exist(self):
        bad = []
        for doc in sorted(SKILLS.rglob("*.md")):
            for line, dest in relative_links(doc):
                if not (doc.parent / dest).exists():
                    bad.append(f"{doc.relative_to(ROOT)}:{line}: {dest}")
        self.assertFalse(bad, "\n".join(bad))

    def test_import_notice_covers_every_manifest(self):
        notice = (ROOT / "THIRD_PARTY_NOTICES.md").read_text()
        manifests = list(SKILLS.rglob(".federated.json"))
        self.assertTrue(manifests, "No federated manifests found")
        for path in manifests:
            with self.subTest(path=path.relative_to(ROOT)):
                manifest = json.loads(path.read_text())
                self.assertIn(path.parent.relative_to(ROOT).as_posix(), notice)
                self.assertIn(manifest["repo"], notice)
                self.assertIn(manifest["commit"], notice)
                self.assertIn(manifest["license"], notice)

    def test_offline_quickstart_routes_to_real_tools(self):
        doc = ROOT / "docs" / "OFFLINE_TESTING.md"
        setup = doc.read_text().split("## Setup", 1)[1].split("## Tools", 1)[0]
        # Match package names, not an incidental mention of "LLVM" in the prose.
        packages = next(line for line in setup.splitlines() if "apt-get install" in line).split()
        for package in ("llvm", "python3-numpy", "python3-msgpack"):
            self.assertIn(package, packages)
        for command in ("tools/irongate/selftest.py", "tools/kb/search.py"):
            self.assertIn(command, doc.read_text())
            self.assertTrue((ROOT / command).is_file())
        self.assertIn("ALL PASS", setup)

    def test_cpu_container_installs_numpy(self):
        dockerfile = (ROOT / "Dockerfile").read_text()
        cpu = dockerfile.split(" AS cpu-ci", 1)[1].split("\nFROM ", 1)[0]
        self.assertRegex(cpu, r"apt-get install[^\n]*\\\n[^\n]*\bpython3-numpy\b")
        self.assertIn("ctest --test-dir build-cpu", cpu)


if __name__ == "__main__":
    unittest.main()
