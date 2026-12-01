# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the built CPU CLI, parse its JSON and check file/error/privacy boundaries."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

binary, fixtures = sys.argv[1:]
fixtures = Path(fixtures)
env = dict(os.environ, VJ_GPU_DEVICES="invalid-selection-must-not-affect-inventory")


def run(*args, expected=0, cwd=None):
    p = subprocess.run([binary, *map(str, args)], text=True, capture_output=True, env=env, cwd=cwd)
    assert p.returncode == expected, (args, p.returncode, p.stdout, p.stderr)
    return p


cases = {
    "mi50_32_x1": ["MI50-32"],
    "mi50_mixed_16_32_x3": ["MI50-16", "MI50-32", "MI50-16"],
    "mi60_x1": ["MI60"], "radeon_vii_x1": ["Radeon VII"],
    "radeon_pro_vii_x1": ["Radeon Pro VII"], "mi100_x1": ["MI100"],
    "unknown_x1": ["unknown"],
}
with tempfile.TemporaryDirectory(prefix="vj-report-") as temp:
    temp = Path(temp)
    for case, families in cases.items():
        root = fixtures / case
        raw = run("doctor", "--report", "--root", root).stdout
        report = json.loads(raw)
        assert set(report) == {"schema_version", "host", "cards", "warnings"}
        assert report["schema_version"] == 1 and report["host"] == {"kernel": "synthetic-kernel"}
        assert [c["family"] for c in report["cards"]] == families
        assert report["warnings"] and str(root) not in raw
        for card in report["cards"]:
            assert set(card) == {"family", "gfx_target", "cu", "vram_bytes", "nominal"}
            if card["family"] == "unknown":
                assert card["nominal"] is None
            else:
                nominal = card["nominal"]
                assert nominal["vram_gib"] * (1 << 30) == card["vram_bytes"]
                assert nominal["cu"] == card["cu"]
                assert nominal["source"] == "SKU estimate, not measured"
        dest = temp / (case + ".json")
        assert not run("qualify", "--root", root, "--out", dest).stdout
        qualification = json.loads(dest.read_text())
        assert qualification["cards"] == report["cards"]
        assert qualification["qualified"] is False
        assert {s["name"] for s in qualification["gpu_steps"]} == {"parity", "soak-600s", "ecc-delta"}
        assert all(s["status"] == "needs-rig" for s in qualification["gpu_steps"])
        original = dest.read_bytes()
        run("qualify", "--root", root, "--out", dest, expected=1)
        assert dest.read_bytes() == original
    root = temp / "root"
    shutil.copytree(fixtures / "mi50_32_x1", root)
    (root / "dev").mkdir()
    # Even a present marker is not a GPU execution. CPU code only checks existence.
    (root / "dev/kfd").touch()
    dest = temp / "present.json"
    run("qualify", "--root", root, "--out", dest)
    q = json.loads(dest.read_text())
    # A present marker is not a GPU run: without a model nothing is executed and no step may pass.
    assert not q["qualified"] and q["verdict"] == "needs-rig"
    assert [s["name"] for s in q["gpu_steps"]] == ["parity", "soak-600s", "ecc-delta"]
    assert [s["status"] for s in q["gpu_steps"]] == ["skip", "not-run", "not-run"]
    run("qualify", "--validate", dest)
    kernel = 'fixture-"kernel\\test\tvalue'
    (root / "proc/sys/kernel/osrelease").write_text(kernel + "\n")
    props = root / "sys/class/kfd/kfd/topology/nodes/1/properties"
    props.write_text(props.read_text() + "location_id 654321\n")
    (root / "etc").mkdir()
    (root / "etc/hostname").write_text("do-not-export-hostname\n")
    raw = run("doctor", "--report", "--root", root).stdout
    assert json.loads(raw)["host"]["kernel"] == kernel
    for secret in [str(root), "712345678901", "654321", "do-not-export-hostname"]:
        assert secret not in raw
    missing = json.loads(run("doctor", "--report", "--root", temp / "missing").stdout)
    assert not missing["cards"] and missing["host"]["kernel"] == "unknown" and missing["warnings"]
    run("qualify", "--root", root, cwd=temp)
    assert (temp / "qualification.json").is_file()
    run("qualify", "--root", root, "--out", temp / "missing" / "file.json", expected=1)
    link = temp / "link.json"
    link.symlink_to(dest)
    original = dest.read_bytes()
    run("qualify", "--out", link, expected=1)
    assert dest.read_bytes() == original
    for args in [("doctor", "--report", "--root"), ("qualify", "--out"),
                 ("doctor", "--report", "--bench"), ("doctor", "--report", "--json"),
                 ("doctor", "--report", "--gpu", "all"), ("qualify", "--report"),
                 ("qualify", "--root", root, "--root", root), ("qualify", "--unknown")]:
        run(*args, expected=2)
    run("qualify", "--help")
print("Hardware report CLI JSON, qualification and privacy boundaries passed")
