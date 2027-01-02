#!/usr/bin/env python3
"""Regression tests for the optional profiler mode in strata-docker-wrapper.sh.

Mocks `sudo`, `docker` and the latch `python3` via a PATH shim, and copies the
wrapper into a private temp tree so the TRIPPED latch targets temp/run instead
of the real $HOME/local-ai/run. Run with:

    python3 test_strata_profiler_wrapper.py
"""
import os
import shutil
import subprocess
import tempfile
import unittest

IMAGE = "sha256:518cb8e6d34c833a4fac0062b9f451254ab550ffbf8bf429109c167710bda52c"
WRAPPER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "strata-docker-wrapper.sh")

FAKE_SUDO = """#!/bin/sh
# drop `sudo -n` and exec the real command
[ "$1" = "-n" ] && shift
exec "$@"
"""

FAKE_DOCKER = """#!/bin/sh
# $1 is the docker subcommand. Record `run` args one per line in $DOCKER_LOG.
# Always print the 3-line rocprofv2 deprecation banner plus one engine line,
# then exit with $MOCK_DOCKER_EXIT.
if [ "$1" = "rm" ]; then exit 0; fi
if [ "$1" != "run" ]; then echo "unexpected docker subcommand: $*" >&2; exit 99; fi
shift
printf '%s\\n' "$@" > "$DOCKER_LOG"
printf '\\nWARNING: deprecation banner\\n\\n'
printf 'ENGINE_OUT\\n'
exit "${MOCK_DOCKER_EXIT:-0}"
"""

FAKE_PYTHON3 = """#!/bin/sh
# record the fault-latch invocation instead of writing the real TRIPPED file
printf '%s\\n' "$@" >> "$PYLOG"
exit 0
"""


def _write_exec(path, text):
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, 0o755)


class WrapperProfilerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="strata-wrap-test-")
        self.bin = os.path.join(self.tmp, "bin")
        os.makedirs(self.bin)
        _write_exec(os.path.join(self.bin, "sudo"), FAKE_SUDO)
        _write_exec(os.path.join(self.bin, "docker"), FAKE_DOCKER)
        _write_exec(os.path.join(self.bin, "python3"), FAKE_PYTHON3)
        # private wrapper copy so ROOT/run (TRIPPED latch) lives under tmp
        self.tree = os.path.join(self.tmp, "tree")
        os.makedirs(os.path.join(self.tree, "scripts"))
        self.wrapper = os.path.join(self.tree, "scripts",
                                    "strata-docker-wrapper.sh")
        shutil.copy(WRAPPER, self.wrapper)
        self.env = {
            "PATH": self.bin + ":/usr/bin:/bin",
            "DOCKER_LOG": os.path.join(self.tmp, "docker.log"),
            "PYLOG": os.path.join(self.tmp, "pylog"),
            "HOME": self.tmp,
        }

    def _run(self, *engine_args, profile_dir=None, exit_code=0):
        env = dict(self.env)
        if profile_dir is not None:
            env["STRATA_PROFILE_DIR"] = profile_dir
        env["MOCK_DOCKER_EXIT"] = str(exit_code)
        proc = subprocess.run([self.wrapper, *engine_args],
                              capture_output=True, text=True, env=env)
        args = []
        if os.path.exists(self.env["DOCKER_LOG"]):
            with open(self.env["DOCKER_LOG"]) as f:
                args = f.read().splitlines()
        return proc, args

    def _pairs(self, args):
        return list(zip(args, args[1:]))

    def test_default_mode_unchanged_forwarding(self):
        proc, args = self._run("--serve", "0.0.0.0:9999")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("-i", args)  # stdin forwarding flag
        pairs = self._pairs(args)
        self.assertIn(("--entrypoint", "/bin-strata/strata"), pairs)
        self.assertNotIn("rocprofv2", " ".join(args))
        self.assertNotIn("--kernel-trace", args)
        self.assertEqual(args[-2:], ["--serve", "0.0.0.0:9999"])
        self.assertIn(IMAGE, args)
        self.assertIn("ENGINE_OUT", proc.stdout)  # no filter in default mode

    def test_profiler_mode_verified_cli(self):
        prof = os.path.join(self.tmp, "prof", "sub")
        proc, args = self._run("--serve", "0.0.0.0:9999", profile_dir=prof)
        self.assertEqual(proc.returncode, 0)
        pairs = self._pairs(args)
        self.assertIn(("--entrypoint", "/opt/rocm-6.4.4/bin/rocprofv2"), pairs)
        self.assertIn(("-v", prof + ":/profile"), pairs)
        # only the profile dir is bound writable; everything else stays :ro
        for opt, val in pairs:
            if opt == "-v" and not val.endswith(":/profile"):
                self.assertTrue(val.endswith(":ro"), val)
        # exact verified rocprofv2 syntax: no `--` separator, `-fi 1000` split
        self.assertNotIn("--", args)
        i = args.index(IMAGE)
        self.assertEqual(
            args[i + 1:],
            ["--kernel-trace", "--hsa-trace", "--plugin", "file",
             "-fi", "1000", "-d", "/profile",
             "/bin-strata/strata", "--serve", "0.0.0.0:9999"])
        self.assertTrue(os.path.isdir(prof))  # wrapper created it

    def test_profiler_mode_stdout_filter_and_exit_passthrough(self):
        proc, _ = self._run("--serve",
                            profile_dir=os.path.join(self.tmp, "prof"),
                            exit_code=5)
        self.assertEqual(proc.returncode, 5)  # PIPESTATUS keeps docker exit
        self.assertEqual(proc.stdout, "ENGINE_OUT\n")  # 3-line banner dropped
        self.assertEqual(proc.stderr, "")
        self.assertFalse(os.path.exists(self.env["PYLOG"]))  # no latch on 5

    def test_fault_latch_134_default_mode(self):
        proc, _ = self._run("--serve", exit_code=134)
        self.assertEqual(proc.returncode, 134)
        with open(self.env["PYLOG"]) as f:
            lines = f.read().splitlines()
        self.assertEqual(lines, ["-", os.path.join(self.tree, "run",
                                                   "TRIPPED"), "134"])

    def test_fault_latch_139_profiler_mode(self):
        proc, _ = self._run("--serve",
                            profile_dir=os.path.join(self.tmp, "prof"),
                            exit_code=139)
        self.assertEqual(proc.returncode, 139)
        with open(self.env["PYLOG"]) as f:
            lines = f.read().splitlines()
        self.assertEqual(lines, ["-", os.path.join(self.tree, "run",
                                                   "TRIPPED"), "139"])

    def test_relative_profile_dir_rejected(self):
        proc, _ = self._run("--serve", profile_dir="relative/dir")
        self.assertEqual(proc.returncode, 1)
        self.assertFalse(os.path.exists(self.env["DOCKER_LOG"]))
        self.assertIn("absolute", proc.stderr)


if __name__ == "__main__":
    unittest.main()
