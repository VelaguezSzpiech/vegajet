#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU tests for tools/vegajet_setup.py and packaging/systemd/vegajet.service (VJ-218).

Every test runs the wizard as a subprocess with HOME/XDG_CONFIG_HOME pointed at a
temporary directory, so nothing outside the test sandbox is read or written.

Run from the repository root:
  python3 -m unittest discover -s tests/python -p 'test_vegajet_setup*.py' -v
"""
import json
import hashlib
import importlib.util
import http.server
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOLS = os.path.join(ROOT, "tools")
SETUP = os.path.join(TOOLS, "vegajet_setup.py")
UNIT = os.path.join(ROOT, "packaging", "systemd", "vegajet.service")
FIXTURES = os.path.join(ROOT, "tests", "fixtures", "fit")
CATALOG = os.path.join(FIXTURES, "catalog.sample.json")
HW_PROFILE = os.path.join(FIXTURES, "hw_profile.mi50x3.json")

MI50_32G = 34359738368


def doctor_doc(devices=(0x66A1, 0x66A1), vram=MI50_32G,
               checks=None):
    """Minimal `vegajet doctor --json` document (no machine identifiers)."""
    if checks is None:
        checks = [
            {"name": "host.kernel", "status": "PASS", "detail": "Linux 7.0.0"},
            {"name": "host.amdgpu_kfd", "status": "PASS", "detail": "amdgpu + KFD exposed"},
            {"name": "kfd.access", "status": "PASS", "detail": "read-write for this user"},
            {"name": "dri.render_access", "status": "PASS", "detail": "2 of 2 nodes accessible"},
            {"name": "kernel.cmdline.unsafe_vm", "status": "PASS", "detail": "no VM overrides"},
        ]
    return {
        "cmdline": "quiet",
        "summary": {"pass": 5, "warn": 0, "fail": 0},
        "gpus": [{"bdf": "gpu%d" % i, "device_id": "0x%04x" % did, "vbios": "mock",
                  "bar0_bytes": vram, "p2p_links_count": 1} for i, did in enumerate(devices)],
        "checks": checks,
    }


class WizardCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="vj-setup-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.home = os.path.join(self.tmp, "home")
        self.xdg = os.path.join(self.home, ".config")
        os.makedirs(self.xdg)
        self.config = os.path.join(self.xdg, "vegajet", "vegajet.toml")
        self.doctor = self.write_json("doctor.json", doctor_doc())

    def write_json(self, name, doc):
        path = os.path.join(self.tmp, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc, f)
        return path

    def run_setup(self, *args):
        env = dict(os.environ)
        env.update({"HOME": self.home, "XDG_CONFIG_HOME": self.xdg})
        env.pop("VEGAJET_API_KEY", None)
        cli = env.pop("VJ_TEST_SETUP_CLI", None)
        if cli and "--vegajet-bin" not in args:
            args = (*args, "--vegajet-bin", cli)
        proc = subprocess.run([sys.executable, SETUP] + list(args), cwd=ROOT, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return proc.returncode, proc.stdout, proc.stderr

    def base_args(self):
        return ["--doctor-json", self.doctor, "--catalog", CATALOG]


class DryRunTest(WizardCase):
    def test_default_is_a_dry_run(self):
        rc, out, err = self.run_setup(*self.base_args())
        self.assertEqual(rc, 0, err)
        self.assertIn("dry run, nothing written", out)
        self.assertFalse(os.path.exists(self.config))
        self.assertIn("would write", out)

    def test_plan_lists_cards_model_and_host_checks(self):
        rc, out, err = self.run_setup(*self.base_args())
        self.assertEqual(rc, 0, err)
        self.assertIn("2× Instinct MI50 32GB", out)
        self.assertIn("[PASS   ] kernel", out)
        self.assertIn("model :", out)
        self.assertIn("vegajet --config", out)

    def test_json_plan_has_schema_and_no_applied_paths(self):
        rc, out, err = self.run_setup(*(self.base_args() + ["--json"]))
        self.assertEqual(rc, 0, err)
        doc = json.loads(out)
        self.assertEqual(doc["schema"], "vegajet-setup/1")
        if os.environ.get("VJ_TEST_SETUP_CLI"):
            self.assertEqual(doc["doctor_fix"]["command"][0], os.environ["VJ_TEST_SETUP_CLI"])
            self.assertEqual(doc["doctor_fix"]["status"], "ok")
        self.assertTrue(doc["dry_run"])
        self.assertEqual(doc["applied"], [])
        self.assertEqual(doc["cards"], ["mi50-32", "mi50-32"])
        self.assertEqual(doc["cards_source"], "doctor")
        self.assertEqual(doc["model"]["catalog"]["verified"], True)
        self.assertIn('host = "127.0.0.1"', doc["config"]["content"])


class ApplyTest(WizardCase):
    def test_yes_writes_a_config_the_loader_accepts(self):
        rc, out, err = self.run_setup(*(self.base_args() + ["--yes"]))
        self.assertEqual(rc, 0, err)
        self.assertTrue(os.path.exists(self.config))
        with open(self.config, "r", encoding="utf-8") as f:
            text = f.read()
        self.assertIn('host = "127.0.0.1"', text)
        self.assertIn("port = 8080", text)
        self.assertIn('log_level = "info"', text)
        # The key lives in the EnvironmentFile, never in the config file.
        self.assertNotIn("api_key =", text)
        self.assertIn("wrote :", out)

    def test_custom_port_and_log_level(self):
        rc, _, err = self.run_setup(*(self.base_args() +
                                      ["--yes", "--port", "9099", "--log-level", "warn"]))
        self.assertEqual(rc, 0, err)
        with open(self.config, "r", encoding="utf-8") as f:
            text = f.read()
        self.assertIn("port = 9099", text)
        self.assertIn('log_level = "warn"', text)

    def test_refuses_to_clobber_without_force(self):
        self.assertEqual(self.run_setup(*(self.base_args() + ["--yes"]))[0], 0)
        rc, _, err = self.run_setup(*(self.base_args() + ["--yes", "--port", "9099"]))
        self.assertEqual(rc, 2)
        self.assertIn("E_EXISTS", err)
        with open(self.config, "r", encoding="utf-8") as f:
            self.assertIn("port = 8080", f.read())
        rc, _, err = self.run_setup(*(self.base_args() + ["--yes", "--port", "9099", "--force"]))
        self.assertEqual(rc, 0, err)
        with open(self.config, "r", encoding="utf-8") as f:
            self.assertIn("port = 9099", f.read())

    def test_install_unit_writes_the_user_unit(self):
        rc, out, err = self.run_setup(*(self.base_args() + ["--yes", "--install-unit"]))
        self.assertEqual(rc, 0, err)
        unit = os.path.join(self.xdg, "systemd", "user", "vegajet.service")
        self.assertTrue(os.path.exists(unit))
        with open(unit, "r", encoding="utf-8") as f:
            text = f.read()
        self.assertIn("ExecStart=%h/.local/bin/vegajet serve", text)
        self.assertIn("EnvironmentFile=-%h/.config/vegajet/vegajet.env", text)
        self.assertIn("unit  : %s" % unit, out)

    def test_binary_flag_rewrites_exec_start(self):
        rc, _, err = self.run_setup(*(self.base_args() +
                                      ["--yes", "--install-unit", "--binary", "/usr/bin/vegajet"]))
        self.assertEqual(rc, 0, err)
        unit = os.path.join(self.xdg, "systemd", "user", "vegajet.service")
        with open(unit, "r", encoding="utf-8") as f:
            text = f.read()
        self.assertIn("ExecStart=/usr/bin/vegajet serve", text)
        self.assertNotIn("%h/.local/bin/vegajet", text)

    def test_unit_is_not_installed_unless_asked(self):
        self.assertEqual(self.run_setup(*(self.base_args() + ["--yes"]))[0], 0)
        self.assertFalse(os.path.exists(os.path.join(self.xdg, "systemd", "user", "vegajet.service")))


class DetectionTest(WizardCase):
    def test_hw_profile_is_used_when_given(self):
        rc, out, err = self.run_setup("--hw-profile", HW_PROFILE, "--catalog", CATALOG, "--json")
        self.assertEqual(rc, 0, err)
        doc = json.loads(out)
        self.assertEqual(doc["cards_source"], "hw_profile")
        self.assertEqual(doc["cards"], ["mi50-32"] * 3)

    def test_cards_flag_wins_over_doctor(self):
        rc, out, err = self.run_setup("--cards", "mi50-16:1", "--doctor-json", self.doctor,
                                      "--catalog", CATALOG, "--json")
        self.assertEqual(rc, 0, err)
        doc = json.loads(out)
        self.assertEqual(doc["cards_source"], "cli")
        self.assertEqual(doc["cards"], ["mi50-16"])

    def test_unknown_device_id_is_a_stable_error(self):
        path = self.write_json("other.json", doctor_doc(devices=(0x1234,)))
        rc, _, err = self.run_setup("--doctor-json", path, "--catalog", CATALOG)
        self.assertEqual(rc, 2)
        self.assertIn("VJ-E0036", err)

    def test_no_card_source_fails_with_the_kfd_code(self):
        rc, _, err = self.run_setup("--catalog", CATALOG)
        self.assertEqual(rc, 3)
        self.assertIn("VJ-E0003", err)

    def test_failing_host_check_returns_three_and_prints_the_fix(self):
        checks = doctor_doc()["checks"]
        checks[2] = {"name": "kfd.access", "status": "FAIL",
                     "detail": "/dev/kfd is not readable by this user"}
        path = self.write_json("denied.json", doctor_doc(checks=checks))
        rc, out, err = self.run_setup("--doctor-json", path, "--catalog", CATALOG, "--yes")
        self.assertEqual(rc, 3)
        self.assertIn("usermod -aG render,video", out)
        self.assertIn("VJ-E0001", out)
        # The config is still written: the fix is a group change, not a config change.
        self.assertTrue(os.path.exists(self.config))

    def test_model_id_must_exist_and_fit(self):
        rc, _, err = self.run_setup(*(self.base_args() + ["--model-id", "no-such-model"]))
        self.assertEqual(rc, 2)
        self.assertIn("VJ-E0040", err)


class SetupWiringTest(WizardCase):
    """The wizard calls `vegajet doctor --fix` (dry run) and the signed model pull."""

    def _sign_catalog(self, mutate=None):
        spec = importlib.util.spec_from_file_location("catalog_sign_setup",
                                                      os.path.join(TOOLS, "catalog_sign.py"))
        sign = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sign)
        with open(CATALOG, "r", encoding="utf-8") as f:
            doc = json.load(f)
        if mutate:
            mutate(doc)
        seed = bytes.fromhex("24" * 32)
        key_id = "setup-test-key"
        keys = os.path.join(self.tmp, "keys.json")
        with open(keys, "w", encoding="utf-8") as f:
            json.dump({"schema": sign.KEYRING_SCHEMA,
                       "keys": [sign.keyring_entry(seed, key_id)]}, f)
        path = os.path.join(self.tmp, "signed.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc, f)
        with open(path + ".sig", "w", encoding="utf-8") as f:
            json.dump(sign.sign_catalog(doc, seed, key_id), f)
        return path, keys

    def _fake_vegajet(self):
        path = os.path.join(self.tmp, "vegajet-fake")
        with open(path, "w", encoding="utf-8") as f:
            f.write("""#!/usr/bin/env python3
import json, sys
assert sys.argv[1:] == ["doctor", "--fix", "--json"], sys.argv
print(json.dumps({"schema": "vegajet-doctor-fix/1",
                  "fixes": [{"code": "VJ-E0002", "check": "kfd.device_node", "scope": "root",
                             "command": "sudo modprobe amdgpu", "path": "", "applied": False}],
                  "pending_root": 1, "manual": [], "ok": False}))
sys.exit(1)
""")
        os.chmod(path, 0o755)
        return path

    def test_doctor_fix_is_planned_by_default(self):
        binary = self._fake_vegajet()
        rc, out, err = self.run_setup(*(self.base_args() + ["--vegajet-bin", binary, "--json"]))
        self.assertEqual(rc, 0, err)
        doc = json.loads(out)
        self.assertEqual(doc["doctor_fix"]["status"], "ok")
        self.assertEqual(doc["doctor_fix"]["plan"]["fixes"][0]["code"], "VJ-E0002")
        self.assertIn("doctor", doc["doctor_fix"]["command"])
        rc, out, err = self.run_setup(*(self.base_args() + ["--vegajet-bin", binary]))
        self.assertEqual(rc, 0, err)
        self.assertIn("doctor fix (dry run)", out)
        self.assertIn("run as root: sudo modprobe amdgpu", out)

    def test_no_doctor_fix_disables_the_step(self):
        rc, out, err = self.run_setup(*(self.base_args() + ["--no-doctor-fix", "--json"]))
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out)["doctor_fix"]["status"], "disabled")

    def test_pull_model_is_planned_without_network(self):
        catalog, keys = self._sign_catalog()
        rc, out, err = self.run_setup("--doctor-json", self.doctor, "--catalog", catalog,
                                      "--keys", keys, "--cards", "mi50-32:1",
                                      "--model-id", "ornith-122b", "--pull-model", "--json")
        self.assertEqual(rc, 0, err)
        doc = json.loads(out)
        self.assertEqual(doc["pull"]["status"], "planned")
        self.assertEqual(doc["pull"]["model"], "ornith-122b")
        self.assertFalse(os.path.exists(doc["pull"]["file"]))

    def test_pull_model_downloads_with_yes(self):
        payload = b"tiny setup model file\n" * 3
        digest = hashlib.sha256(payload).hexdigest()

        class Blob(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Blob)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = "http://127.0.0.1:%d/model.GGUF" % server.server_address[1]

        def mutate(doc):
            for model in doc["models"]:
                if model["id"] == "ornith-122b":
                    model["gguf"][0].update({"bytes": len(payload), "url": url, "sha256": digest})

        catalog, keys = self._sign_catalog(mutate)
        dest = os.path.join(self.tmp, "models")
        rc, out, err = self.run_setup("--doctor-json", self.doctor, "--catalog", catalog,
                                      "--keys", keys, "--cards", "mi50-32:1",
                                      "--model-id", "ornith-122b", "--pull-model",
                                      "--models-dir", dest, "--yes")
        self.assertEqual(rc, 0, err)
        final = os.path.join(dest, "model.GGUF")
        with open(final, "rb") as f:
            self.assertEqual(f.read(), payload)
        self.assertFalse(os.path.exists(final + ".part"))
        self.assertIn("wrote :", out)


class UnitTemplateTest(unittest.TestCase):
    """The committed unit is what a packaged install ships; check the contract."""

    @classmethod
    def setUpClass(cls):
        with open(UNIT, "r", encoding="utf-8") as f:
            cls.text = f.read()

    def test_required_service_directives(self):
        for line in ("ExecStart=%h/.local/bin/vegajet serve",
                     "EnvironmentFile=-%h/.config/vegajet/vegajet.env",
                     "Restart=on-failure",
                     "LimitMEMLOCK=infinity",
                     "NoNewPrivileges=yes",
                     "ProtectSystem=strict",
                     "ProtectHome=read-only"):
            self.assertIn(line, self.text)

    def test_localhost_default_and_no_device_isolation(self):
        # No active directive may widen the bind address; the comment only documents it.
        active = [ln for ln in self.text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        for line in active:
            self.assertNotIn("0.0.0.0", line)
            self.assertNotIn("PrivateDevices=yes", line)  # the runtime needs /dev/kfd
        self.assertIn("[Install]", self.text)
        self.assertIn("WantedBy=default.target", self.text)

    def test_no_machine_specific_paths(self):
        # Directives must use systemd specifiers (%h), never an absolute home or mount path.
        for bad in ("=/home", "=/mnt"):
            self.assertNotIn(bad, self.text)


if __name__ == "__main__":
    unittest.main()
