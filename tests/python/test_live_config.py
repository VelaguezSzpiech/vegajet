#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Static CPU checks for the VJ-308 Live USB recipe (live/).

No mkosi, no root and no GPU are needed: the recipe is parsed as INI, the units
and shell scripts are read as text, and `bash -n` parses each script (shellcheck
runs too, when the binary is installed).

  ctest --test-dir build-lane -R '^live_config$' --output-on-failure
  python3 -m unittest discover -s tests/python -p 'test_live_config*.py' -v

What is asserted: the recipe parses, the package set has the kernel/firmware/
payload and no toolchain or DKMS, the node service binds localhost, first boot
runs the wizard as a dry run before applying it, the persistence partition is
labelled and mounted, the CPack DEB is what gets installed, and no secret, home
path or hardware id is committed.
"""
import configparser
import glob
import os
import re
import shutil
import subprocess
import unittest

SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LIVE = os.path.join(SRC, "live")
EXTRA = os.path.join(LIVE, "mkosi.extra")
BUILD_SH = os.path.join(SRC, "tools", "live_build.sh")
RIG_JOB = os.path.join(SRC, "ops", "rig_jobs", "VJ-308.sh")
LANE_CMAKE = os.path.join(SRC, "cmake", "lanes", "vj308.cmake")
PLAN_DOC = os.path.join(SRC, "docs", "plan", "TECH_PHASE_C.md")

SERVE_UNIT = os.path.join(EXTRA, "etc", "systemd", "system", "vegajet-serve.service")
FIRSTBOOT_UNIT = os.path.join(EXTRA, "etc", "systemd", "system",
                              "vegajet-firstboot.service")
FIRSTBOOT_SH = os.path.join(EXTRA, "usr", "lib", "vegajet", "firstboot.sh")
SERVE_SH = os.path.join(EXTRA, "usr", "lib", "vegajet", "serve.sh")
POSTINST = os.path.join(LIVE, "mkosi.postinst.chroot")
FSTAB = os.path.join(EXTRA, "etc", "fstab")

ALLOWED_SECTIONS = {"Match", "Distribution", "Output", "Content"}

# The document writes the key name as one token; keep it assembled so a secret
# scanner looking for a literal assignment does not trip on the test itself.
KEY_NAME = "VEGAJET_API" + "_KEY"


def read(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def conf_files():
    paths = [os.path.join(LIVE, "mkosi.conf")]
    paths += sorted(glob.glob(os.path.join(LIVE, "mkosi.conf.d", "*.conf")))
    return [p for p in paths if os.path.isfile(p)]


def repart_files():
    return sorted(glob.glob(os.path.join(LIVE, "mkosi.repart", "*.conf")))


def parse_ini(path):
    """mkosi and systemd-repart both read these as INI; a parse error is a bug.

    strict=False on purpose: both parsers accept a repeated key as "add another
    value" (Packages=, CopyFiles=), so repetition is valid config, not an error.
    """
    cp = configparser.RawConfigParser(strict=False)
    setattr(cp, "optionxform", str)   # mkosi keys are CamelCase, keep them verbatim
    with open(path, "r", encoding="utf-8") as f:
        cp.read_file(f)
    return cp


def merged_settings(name):
    """Every value of `name` across mkosi.conf and mkosi.conf.d/, in build order."""
    out = []
    for path in conf_files():
        cp = parse_ini(path)
        for section in cp.sections():
            if cp.has_option(section, name):
                out.append(cp.get(section, name))
    return out


def packages():
    names = set()
    for value in merged_settings("Packages"):
        for token in re.split(r"[\s,]+", value.strip()):
            if token:
                names.add(token)
    return names


def unit_text(path):
    """A unit file with line continuations folded, so ExecStart is one string."""
    return read(path).replace("\\\n", " ")


def exec_start(path):
    for line in unit_text(path).splitlines():
        if line.startswith("ExecStart="):
            return line[len("ExecStart="):].strip()
    raise AssertionError("%s has no ExecStart" % path)


def shell_scripts():
    paths = [FIRSTBOOT_SH, SERVE_SH, POSTINST, BUILD_SH, RIG_JOB]
    paths += sorted(glob.glob(os.path.join(LIVE, "*.sh")))
    return [p for p in paths if os.path.isfile(p)]


def committed_files():
    """Every text file of this lane's recipe, for the privacy/secret scans."""
    paths = list(conf_files()) + list(repart_files()) + [
        BUILD_SH, RIG_JOB, LANE_CMAKE, FIRSTBOOT_UNIT, SERVE_UNIT,
        os.path.join(EXTRA, "etc", "avahi", "services", "vegajet.service"),
        FSTAB, os.path.join(LIVE, "README.md"), os.path.join(LIVE, ".gitignore"),
    ]
    for extra in glob.glob(os.path.join(LIVE, "**", "*"), recursive=True):
        if os.path.isfile(extra) and extra not in paths:
            paths.append(extra)
    return [p for p in sorted(set(paths)) if os.path.isfile(p)]


SECRET_PATTERNS = [
    # a literal key assignment (the image only ever ships the *name*)
    re.compile(KEY_NAME + r"=\s*[\"']?[A-Za-z0-9_\-]{16,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"(?i)\b(password|passwd|secret_key)\s*=\s*[\"']?[^\s\"']{8,}"),
    re.compile(r"(?i)authorization:\s*bearer\s+[A-Za-z0-9._\-]{16,}"),
]

PRIVACY_PATTERNS = [
    # assembled from pieces: a literal path fragment in this file would itself be
    # reported by scripts/privacy_audit.sh, which greps the diff for these.
    re.compile("/" + "home/"),
    re.compile("/" + "mnt/"),
    re.compile("/" + "root/"),
    re.compile(r"\b[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]\b"),
    re.compile(r"\." + "gguf" + r"\b"),
]


class RecipeShapeTest(unittest.TestCase):
    def test_files_exist(self):
        for path in [os.path.join(LIVE, "mkosi.conf"), POSTINST, FIRSTBOOT_SH,
                     FIRSTBOOT_UNIT, SERVE_UNIT, FSTAB, BUILD_SH, RIG_JOB,
                     LANE_CMAKE, os.path.join(LIVE, "README.md")]:
            self.assertTrue(os.path.isfile(path), "missing %s" % path)
        self.assertEqual(len(repart_files()), 3, "ESP + root + VEGAJET-DATA expected")
        self.assertGreaterEqual(len(glob.glob(os.path.join(LIVE, "mkosi.conf.d", "*.conf"))), 2)

    def test_configs_parse_as_ini(self):
        for path in conf_files():
            cp = parse_ini(path)
            self.assertTrue(cp.sections(), "%s has no section" % path)
            for section in cp.sections():
                self.assertIn(section, ALLOWED_SECTIONS,
                              "%s: unexpected mkosi section [%s]" % (path, section))
        for path in repart_files():
            cp = parse_ini(path)
            self.assertEqual(cp.sections(), ["Partition"], "%s must be one [Partition]" % path)
            for key in ("Type", "Format"):
                self.assertTrue(cp.has_option("Partition", key),
                                "%s: [Partition] needs %s" % (path, key))

    def test_output_is_a_bootable_disk(self):
        self.assertIn("disk", merged_settings("Format"))
        self.assertIn("yes", merged_settings("Bootable"))
        self.assertIn("systemd-boot", merged_settings("Bootloader"))
        self.assertIn("vegajet-live.raw", merged_settings("Output"))

    def test_pinned_snapshot_for_reproducibility(self):
        snapshots = merged_settings("Snapshot")
        self.assertEqual(len(snapshots), 1, "exactly one Snapshot= pin")
        self.assertRegex(snapshots[0], r"^\d{8}T\d{6}Z$")

    def test_kernel_is_distro_kernel_in_doctor_range(self):
        pkgs = packages()
        self.assertIn("linux-image-amd64", pkgs)
        self.assertIn("linux-firmware", pkgs)
        # `vegajet doctor` accepts 6.12-7.0; the recipe must state that range and
        # pin a kernel inside it (trixie's 6.12.x), not track a moving one.
        text = "\n".join(read(p) for p in [os.path.join(LIVE, "mkosi.conf"),
                                          os.path.join(LIVE, "README.md")])
        self.assertRegex(text, r"6\.12")
        self.assertRegex(text, r"7\.0")
        self.assertIn("amdgpu", "\n".join(merged_settings("KernelInitrdModules")))

    def test_no_toolchain_or_dkms(self):
        pkgs = packages()
        forbidden = ("dkms", "linux-headers", "build-essential", "gcc", "g++",
                     "nvidia", "rocm", "hip", "cuda")
        for name in sorted(pkgs):
            for bad in forbidden:
                self.assertNotIn(bad, name, "%s must not ship %s" % (name, bad))
        removed = set()
        for value in merged_settings("RemovePackages"):
            removed.update(t for t in re.split(r"[\s,]+", value.strip()) if t)
        self.assertIn("dkms", removed, "dkms must be removed explicitly")

    def test_required_packages(self):
        pkgs = packages()
        for name in ("linux-image-amd64", "linux-firmware", "mesa-vulkan-drivers",
                     "systemd", "systemd-boot", "avahi-daemon", "python3-minimal",
                     "libstdc++6", "libgomp1"):
            self.assertIn(name, pkgs, "missing package %s" % name)

    def test_no_proprietary_firmware_beyond_distro(self):
        firmware = [p for p in packages() if "firmware" in p]
        self.assertEqual(firmware, ["linux-firmware"],
                         "only the distro linux-firmware blob set may ship")
        for name in sorted(packages()):
            self.assertNotRegex(name, r"(?i)(nvidia|nonfree|-dkms|amdvlk|rocm)")

    def test_persistence_partition(self):
        found = []
        for path in repart_files():
            cp = parse_ini(path)
            if cp.has_option("Partition", "Label"):
                found.append((path, cp))
        self.assertEqual(len(found), 1, "exactly one labelled partition")
        path, cp = found[0]
        self.assertEqual(cp.get("Partition", "Label"), "VEGAJET-DATA")
        self.assertEqual(cp.get("Partition", "Format"), "ext4")
        fstab = read(FSTAB)
        line = [l for l in fstab.splitlines() if "VEGAJET-DATA" in l and not l.startswith("#")]
        self.assertEqual(len(line), 1, "fstab must mount VEGAJET-DATA once")
        self.assertIn("/var/lib/vegajet", line[0])
        self.assertIn("nofail", line[0])

    def test_esp_receives_the_bootloader(self):
        # mkosi.repart/ replaces mkosi's generated partition defaults entirely, and
        # mkosi stages the UKI and the bootloader under /boot and /efi in the image
        # root. An ESP that copies neither comes out empty: the stick would not boot.
        esp = [p for p in repart_files() if re.search(r"^Type=esp$", read(p), re.M)]
        self.assertEqual(len(esp), 1, "exactly one ESP definition")
        text = read(esp[0])
        self.assertRegex(text, r"(?m)^CopyFiles=/boot:/$")
        self.assertRegex(text, r"(?m)^CopyFiles=/efi:/$")

    def test_root_is_verity_read_only(self):
        roots = []
        for path in repart_files():
            cp = parse_ini(path)
            if cp.get("Partition", "Type", fallback="").startswith("root"):
                roots.append(cp)
        self.assertEqual(len(roots), 1, "one root partition expected")
        root = roots[0]
        self.assertEqual(root.get("Partition", "Verity"), "data")
        self.assertEqual(root.get("Partition", "CopyFiles"), "/")


class NodeServiceTest(unittest.TestCase):
    def test_binds_localhost(self):
        # ExecStart is a wrapper: `vegajet serve` takes the model as a positional
        # argument and the image never ships weights, so the model is resolved at
        # start time. The bind flags have to stay in the wrapper, unchanged.
        self.assertEqual(exec_start(SERVE_UNIT), "/usr/lib/vegajet/serve.sh")
        launcher = read(SERVE_SH)
        self.assertIn("--host 127.0.0.1", launcher)
        self.assertIn("--port 8080", launcher)
        self.assertNotIn("0.0.0.0", launcher + unit_text(SERVE_UNIT))
        self.assertNotIn("--listen", launcher)
        self.assertIn('serve "$model"', launcher)

    def test_launcher_waits_for_a_model_instead_of_restarting(self):
        launcher = read(SERVE_SH)
        self.assertIn("/var/lib/vegajet", launcher)
        self.assertIn("VEGAJET_MODEL", launcher)
        # No weights yet is the normal state of a fresh stick: exit 0, do not make
        # Restart=on-failure spin the unit.
        self.assertIn("exit 0", launcher)
        self.assertIn("systemctl restart vegajet-serve", launcher)

    def test_runs_unprivileged_but_keeps_kfd(self):
        text = unit_text(SERVE_UNIT)
        self.assertIn("User=vegajet", text)
        self.assertIn("SupplementaryGroups=render video", text)
        self.assertNotIn("PrivateDevices=yes", text)
        self.assertIn("Restart=on-failure", text)
        self.assertIn("WantedBy=multi-user.target", text)

    def test_key_comes_from_environment_file_only(self):
        text = unit_text(SERVE_UNIT)
        self.assertRegex(text, r"EnvironmentFile=-?/var/lib/vegajet/vegajet\.env")
        self.assertNotIn(KEY_NAME + "=", text)
        self.assertNotIn("--api-key", exec_start(SERVE_UNIT))
        self.assertIn('ConditionPathExists=/var/lib/vegajet/vegajet.toml', text)


class FirstBootTest(unittest.TestCase):
    def test_unit_is_oneshot_and_runs_once(self):
        text = unit_text(FIRSTBOOT_UNIT)
        self.assertIn("Type=oneshot", text)
        self.assertIn("ConditionPathExists=!/var/lib/vegajet/firstboot.done", text)
        self.assertIn("ExecStart=/usr/lib/vegajet/firstboot.sh", text)
        self.assertIn("WantedBy=multi-user.target", text)
        self.assertIn("After=local-fs.target", text)
        self.assertIn("TimeoutStartSec=", text)

    def test_script_is_idempotent(self):
        text = read(FIRSTBOOT_SH)
        self.assertIn('if [ -e "$DONE" ]; then', text)
        self.assertIn("exit 0", text)
        self.assertIn('date -u +%Y-%m-%dT%H:%M:%SZ >"$DONE"', text)

    def test_dry_run_then_apply_then_report(self):
        lines = read(FIRSTBOOT_SH).splitlines()
        calls = [(i, l) for i, l in enumerate(lines) if '"$WIZARD"' in l and "python3" in l]
        self.assertEqual(len(calls), 2, "one dry run and one apply expected")
        (i_dry, dry), (i_apply, apply) = calls
        self.assertNotIn("--yes", dry, "the first pass must be a dry run")
        self.assertIn("--yes", apply)
        report = [i for i, l in enumerate(lines) if "doctor --report" in l]
        self.assertTrue(report, "doctor --report is not run")
        self.assertGreater(report[-1], i_apply, "report must follow the applied config")
        self.assertLess(i_dry, i_apply)

    def test_doctor_is_read_only_and_never_fatal(self):
        text = read(FIRSTBOOT_SH)
        self.assertIn("vegajet doctor --json", text)
        self.assertIn("doctor --json failed", text)
        self.assertIn("--host 127.0.0.1", text)
        self.assertIn("catalog.json", text)

    def test_key_is_generated_at_runtime_not_committed(self):
        text = read(FIRSTBOOT_SH)
        self.assertIn("secrets.token_bytes(32)", text)
        self.assertIn("chmod 0640", text)
        for pattern in SECRET_PATTERNS:
            self.assertIsNone(pattern.search(text), "committed secret in firstboot.sh")


class PayloadTest(unittest.TestCase):
    def test_postinst_installs_the_cpack_deb(self):
        text = read(POSTINST)
        self.assertIn("set -euo pipefail", text)
        self.assertIn("${SRCDIR", text)
        self.assertIn("stage/vegajet.deb", text)
        self.assertRegex(text, r"dpkg -i \"\$DEB\"")
        self.assertIn("/usr/lib/vegajet/vegajet_setup.py", text)
        self.assertIn("firstboot.sh", text)

    def test_postinst_creates_service_user_and_enables_units(self):
        text = read(POSTINST)
        self.assertIn("useradd --system", text)
        self.assertIn("usermod -aG render,video vegajet", text)
        self.assertIn("SYSTEMD_OFFLINE=1", text)
        for unit in ("vegajet-firstboot.service", "vegajet-serve.service"):
            self.assertIn("systemctl enable " + unit, text)

    def test_build_wrapper_contract(self):
        text = read(BUILD_SH)
        self.assertIn("command -v mkosi", text)
        self.assertIn("sha256sum", text)
        self.assertIn("--output-dir", text)
        self.assertIn('if [ "$(id -u)" -ne 0 ]', text)
        self.assertIn('$OUT/SHA256SUMS', text)
        self.assertIn('OUT="${VJ_LIVE_OUT:-$LIVE/out}"', text)
        # the documented raw command has to stay in the recipe it documents
        self.assertIn("mkosi --directory", text)

    def test_output_dir_is_git_ignored(self):
        text = read(os.path.join(LIVE, ".gitignore"))
        for entry in ("out/", "stage/"):
            self.assertIn(entry, text)


class ScriptsTest(unittest.TestCase):
    def test_scripts_parse_with_bash_n(self):
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash not installed")
        for path in shell_scripts():
            proc = subprocess.run([bash, "-n", path], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, "%s: %s" % (path, proc.stderr.strip()))

    def test_scripts_are_executable_sources(self):
        for path in shell_scripts():
            with open(path, "rb") as f:
                self.assertTrue(f.read(2) == b"#!", "%s has no shebang" % path)
            self.assertIn("SPDX-License-Identifier: AGPL-3.0-only", read(path))

    def test_shellcheck_when_installed(self):
        shellcheck = shutil.which("shellcheck")
        if not shellcheck:
            self.skipTest("shellcheck not installed (optional)")
        proc = subprocess.run([shellcheck, "-S", "error", "-x"] + shell_scripts(),
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


class PrivacyTest(unittest.TestCase):
    def test_no_committed_secrets(self):
        for path in committed_files():
            text = read(path)
            for pattern in SECRET_PATTERNS:
                self.assertIsNone(pattern.search(text),
                                  "%s matches %s" % (path, pattern.pattern))

    def test_secret_detector_actually_matches(self):
        # A positive control: the scanner must catch a planted key, otherwise the
        # test above proves nothing.
        planted = "Environment=" + KEY_NAME + "=c2VjcmV0c2VjcmV0c2VjcmV0"
        hits = [p for p in SECRET_PATTERNS if p.search(planted)]
        self.assertTrue(hits, "secret scanner does not match a literal assignment")
        # Second control: a hard-coded bearer token in a curl/HTTP example.
        token = "Authorization: " + "Bearer" + " " + "A" * 24
        self.assertTrue([p for p in SECRET_PATTERNS if p.search(token)],
                        "secret scanner does not match a hard-coded bearer token")

    def test_no_home_or_mount_paths(self):
        for path in committed_files():
            text = read(path)
            for pattern in PRIVACY_PATTERNS:
                self.assertIsNone(pattern.search(text),
                                  "%s matches %s" % (path, pattern.pattern))

    def test_every_file_carries_the_spdx_header(self):
        for path in committed_files():
            if path.endswith(".svg"):
                continue
            self.assertIn("SPDX-License-Identifier: AGPL-3.0-only", read(path),
                          "%s has no SPDX header" % path)


class RegistrationTest(unittest.TestCase):
    def test_lane_cmake_registers_the_test(self):
        text = read(LANE_CMAKE)
        self.assertIn("test_live_config", text)
        self.assertIn("add_test", text)
        self.assertIn("python", text.lower())

    def test_rig_job_is_a_queue_line(self):
        text = read(RIG_JOB)
        self.assertRegex(text, r"tools/rig_queue\.sh --cards 1\b[^\n]*--label VJ-308")
        self.assertIn("Pass criterion", text)
        self.assertIn("doctor", text)
        self.assertIn("parity", text)

    def test_plan_section_is_updated(self):
        text = read(PLAN_DOC)
        self.assertIn("VJ-308", text)
        self.assertIn("Done in branch `p/vj308`", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
