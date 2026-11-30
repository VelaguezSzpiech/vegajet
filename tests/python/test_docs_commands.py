#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU tests for the VJ-220 docs: docs/QUICKSTART.md and docs/TROUBLESHOOTING.md.

The docs are checked against the code-side sources of truth, in both directions:

* every `vegajet` subcommand, flag and environment variable in the docs exists in
  `release/docs/CLI_REFERENCE.md` (which `tests/test_cli_reference.py` pins to the
  argument parsers), and a subcommand retired from the CLI fails here;
* every `VJ-Exxxx` code the docs mention exists in `docs/errors.json`, and every
  code in `docs/errors.json` has a troubleshooting entry with a cause, a check
  command and a fix;
* every shell block in QUICKSTART carries a `<!-- run: cpu|gpu -->` tag, which is
  what `tools/docs_distro_test.sh` reads to decide what runs in a container.

Python tool invocations (`python3 tools/...`) are not argparse-checked here; the
container matrix runs them for real.

Run from the repository root:
  python3 -m unittest discover -s tests/python -p 'test_docs_commands*.py' -v
"""
import json
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QUICKSTART = os.path.join(ROOT, "docs", "QUICKSTART.md")
TROUBLESHOOTING = os.path.join(ROOT, "docs", "TROUBLESHOOTING.md")
CLI_REFERENCE = os.path.join(ROOT, "release", "docs", "CLI_REFERENCE.md")
ERRORS_JSON = os.path.join(ROOT, "docs", "errors.json")
DISTRO_SCRIPT = os.path.join(ROOT, "tools", "docs_distro_test.sh")

# Subcommands and flags the plan announces but the binary does not implement yet.
# They are named in prose, never in a runnable block. If one lands in the CLI
# reference the test fails, which is the reminder to drop it from here and
# document it as runnable.
PLANNED_SUBCOMMANDS = {"fit"}
PLANNED_FLAGS = {"--fix"}

TAG_RE = re.compile(r"^<!-- run: (cpu|gpu)(?: (expect=(\d)))? -->$")
FENCE_RE = re.compile(r"^```")
CODE_SPAN_RE = re.compile(r"`([^`\n]+)`")
CALL_RE = re.compile(r"\bvegajet\s+([^|;&\n]+)")
FLAG_RE = re.compile(r"--[a-z0-9][a-z0-9-]*")
ENV_RE = re.compile(r"\b(?:VJ|VEGAJET)_[A-Z0-9_]+\b")
CODE_RE = re.compile(r"\bVJ-E(\d{4})\b")


def read(path):
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


def cli_reference():
    """(subcommands, flags) the shipped binary accepts, from the CLI reference."""
    text = read(CLI_REFERENCE)
    lines = text.splitlines()
    subs = set()
    in_table = False
    for line in lines:
        if line.startswith("| Subcommand |"):
            in_table = True
            continue
        if in_table:
            if not line.startswith("|"):
                break
            match = re.match(r"^\|\s*`([a-z][a-z0-9-]*)`\s*\|", line)
            if match:
                subs.add(match.group(1))
    assert subs, "no subcommands parsed from the CLI reference table"
    return subs, set(FLAG_RE.findall(text))


def shell_blocks(path):
    """[(line_of_fence, tag, expect, body)] for every fenced shell block."""
    lines = read(path).splitlines()
    blocks = []
    tag = None
    i = 0
    while i < len(lines):
        line = lines[i]
        match = TAG_RE.match(line)
        if match:
            tag = (match.group(1), int(match.group(3) or 0))
            i += 1
            continue
        if FENCE_RE.match(line):
            info = line[3:].strip()
            body = []
            start = i + 1
            i += 1
            while i < len(lines) and not FENCE_RE.match(lines[i]):
                body.append(lines[i])
                i += 1
            if info in ("sh", "bash", "shell"):
                blocks.append((start, tag, "\n".join(body)))
            tag = None
        i += 1
    return blocks


def calls_in(text):
    """(subcommand-or-None, flags) for every `vegajet ...` call in a line or span."""
    for match in CALL_RE.finditer(text):
        segment = match.group(1)
        words = segment.split()
        sub = None
        if words and not words[0].startswith("-"):
            sub = words[0].strip("()\"'")
        yield sub, set(FLAG_RE.findall(segment))


class TestQuickstartTags(unittest.TestCase):
    def test_every_shell_block_is_tagged(self):
        untagged = [line for line, tag, _ in shell_blocks(QUICKSTART) if tag is None]
        self.assertEqual(
            untagged, [],
            "every ```sh block in docs/QUICKSTART.md needs a '<!-- run: cpu -->' or "
            "'<!-- run: gpu -->' line directly above it (untagged at lines %s)" % untagged,
        )

    def test_tag_values_and_coverage(self):
        tags = [tag for _, tag, _ in shell_blocks(QUICKSTART) if tag]
        kinds = {kind for kind, _ in tags}
        self.assertTrue(tags, "docs/QUICKSTART.md has no tagged shell blocks")
        self.assertEqual(kinds - {"cpu", "gpu"}, set())
        self.assertIn("cpu", kinds, "the container matrix needs at least one cpu block")
        self.assertIn("gpu", kinds, "the quickstart must show the GPU-only steps")

    def test_cpu_blocks_are_not_empty(self):
        for line, tag, body in shell_blocks(QUICKSTART):
            if tag and tag[0] == "cpu":
                self.assertTrue(body.strip(), "empty cpu block at line %d" % line)

    def test_container_script_is_runnable(self):
        self.assertTrue(os.path.isfile(DISTRO_SCRIPT), "missing tools/docs_distro_test.sh")
        self.assertTrue(os.access(DISTRO_SCRIPT, os.X_OK), "tools/docs_distro_test.sh is not executable")
        text = read(DISTRO_SCRIPT)
        for needle in ("podman", "docker", "expect=", "ubuntu-24.04", "fedora-41", "debian-12"):
            self.assertIn(needle, text, "tools/docs_distro_test.sh does not mention %r" % needle)


class TestDocCommandsExist(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.subs, cls.flags = cli_reference()

    def check_text(self, where, text):
        bad = []
        for sub, flags in calls_in(text):
            if sub is not None and sub not in self.subs and sub not in PLANNED_SUBCOMMANDS:
                bad.append("%s: unknown subcommand 'vegajet %s'" % (where, sub))
            for flag in sorted(flags - self.flags - PLANNED_FLAGS):
                bad.append("%s: unknown flag '%s'" % (where, flag))
        for name in sorted(set(ENV_RE.findall(text))):
            if name not in self.flags_text:
                bad.append("%s: unknown environment variable '%s'" % (where, name))
        return bad

    def setUp(self):
        self.flags_text = read(CLI_REFERENCE)

    def _run(self, path):
        problems = []
        for line, _tag, body in shell_blocks(path):
            for offset, text in enumerate(body.splitlines()):
                problems.extend(self.check_text("%s:%d" % (os.path.basename(path), line + offset), text))
        for number, line in enumerate(read(path).splitlines(), 1):
            for span in CODE_SPAN_RE.findall(line):
                problems.extend(self.check_text("%s:%d" % (os.path.basename(path), number), span))
        return problems

    def test_quickstart_commands(self):
        self.assertEqual(self._run(QUICKSTART), [])

    def test_troubleshooting_commands(self):
        self.assertEqual(self._run(TROUBLESHOOTING), [])

    def test_planned_subcommands_are_still_planned(self):
        self.assertEqual(
            PLANNED_SUBCOMMANDS & self.subs, set(),
            "these subcommands now exist in the CLI: remove them from PLANNED_SUBCOMMANDS "
            "and document them as runnable: %s" % sorted(PLANNED_SUBCOMMANDS & self.subs),
        )
        self.assertEqual(
            PLANNED_FLAGS & self.flags, set(),
            "these flags now exist in the CLI: remove them from PLANNED_FLAGS "
            "and document them as runnable: %s" % sorted(PLANNED_FLAGS & self.flags),
        )


class TestErrorCodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(ERRORS_JSON, "r", encoding="utf-8") as handle:
            catalogue = json.load(handle)
        cls.codes = {}
        for entry in catalogue["codes"]:
            cls.codes[entry["code"]] = entry
        cls.trouble_text = read(TROUBLESHOOTING)
        cls.headings = {}
        for line in cls.trouble_text.splitlines():
            match = re.match(r"^### `(VJ-E\d{4})` — (.+)$", line)
            if match:
                cls.headings[match.group(1)] = match.group(2)

    def test_catalogue_is_not_empty(self):
        self.assertGreater(len(self.codes), 20, "docs/errors.json looks truncated")

    def test_troubleshooting_covers_every_code(self):
        self.assertEqual(sorted(set(self.codes) - set(self.headings)), [])

    def test_troubleshooting_has_no_unknown_code(self):
        self.assertEqual(sorted(set(self.headings) - set(self.codes)), [])

    def test_every_entry_has_cause_check_fix(self):
        sections = re.split(r"^### ", self.trouble_text, flags=re.MULTILINE)[1:]
        self.assertEqual(len(sections), len(self.headings))
        for section in sections:
            head = re.match(r"`(VJ-E\d{4})`", section)
            if head is None:
                self.fail("troubleshooting entry without a code heading")
            code = head.group(1)
            for label in ("Message", "Cause", "Check", "Fix"):
                match = re.search(r"^- \*\*%s:\*\* (.+)$" % label, section, re.MULTILINE)
                if match is None:
                    self.fail("%s has no **%s:** line" % (code, label))
                self.assertTrue(match.group(1).strip(), "%s has an empty **%s:** line" % (code, label))

    def test_titles_match_the_catalogue(self):
        for code, title in self.headings.items():
            self.assertEqual(
                title.strip(), self.codes[code]["title"],
                "%s title differs from docs/errors.json" % code,
            )

    def test_codes_mentioned_in_docs_exist(self):
        for path in (QUICKSTART, TROUBLESHOOTING):
            text = read(path)
            mentioned = {"VJ-E" + digits for digits in CODE_RE.findall(text)}
            self.assertEqual(
                sorted(mentioned - set(self.codes)), [],
                "%s mentions codes that are not in docs/errors.json" % os.path.basename(path),
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
