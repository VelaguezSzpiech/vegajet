# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise both mandatory nm and optional type-layout failure paths, device-free."""
import pathlib
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

root = pathlib.Path(__file__).resolve().parents[1]
library = pathlib.Path(sys.argv[1]).resolve()
compiler = sys.argv[2]
gate = root / "tools/abi_check.sh"
with tempfile.TemporaryDirectory(prefix="vj403-abi-") as temporary:
    work = pathlib.Path(temporary)
    source = work / "unexpected.c"
    source.write_text("int unexpected_export(void) { return 1; }\n")
    wrong = work / "wrong.so"
    subprocess.run([compiler, "-shared", "-fPIC", str(source), "-o", str(wrong)], check=True)
    result = subprocess.run(["bash", str(gate), str(wrong)], capture_output=True, text=True)
    assert result.returncode != 0 and "unexpected_export" in result.stdout, result
    print("PASS nm gate rejects missing/versionless/unexpected exports")
    # Isolate single-symbol changes: a wholly unrelated DSO alone cannot prove
    # that the gate notices an otherwise compatible added or removed export.
    exports = [line.split("@@")[0] for line in
               (root / "abi/vegajet_kfd.symbols").read_text().splitlines()
               if line.startswith("vj_kfd_")]
    version_map = work / "exports.map"
    version_map.write_text("VEGAJET_KFD_1 { global: *; };\n")
    for label, names, changed_symbol in [
        ("unchanged", exports, None),
        ("added", exports + ["unexpected_export"], "unexpected_export"),
        ("removed", exports[1:], exports[0]),
    ]:
        source.write_text("".join("int " + name + "(void) { return 0; }\n" for name in names))
        subprocess.run([compiler, "-shared", "-fPIC", str(source),
                        "-Wl,--version-script=" + str(version_map), "-o", str(wrong)], check=True)
        result = subprocess.run(["bash", str(gate), str(wrong)], capture_output=True, text=True)
        if label == "unchanged":
            # This synthetic fixture tests nm, not the public type baseline.
            assert "PASS nm exported symbols" in result.stdout, result
        else:
            assert result.returncode != 0 and changed_symbol in result.stdout, result
            assert "PASS nm exported symbols" not in result.stdout, result
            print("PASS nm gate rejects a single " + label + " export")
    if shutil.which("abidw") and shutil.which("abidiff"):
        baseline = ET.parse(root / "abi/vegajet_kfd.abixml")
        dispatch = next(n for n in baseline.iter("class-decl") if n.get("name") == "vj_kfd_dispatch")
        dispatch.set("size-in-bits", "512")
        changed = work / "changed.abixml"
        baseline.write(changed, encoding="unicode")
        result = subprocess.run(["bash", str(gate), str(library), str(changed)], capture_output=True, text=True)
        assert result.returncode != 0 and "changed" in result.stdout, result
        print("PASS abidiff gate rejects descriptor layout break")
    else:
        print("SKIP abidiff negative test: abigail-tools unavailable")

# Catch accidental layering regressions even if hidden symbols do not escape.
symbols = subprocess.run(["nm", "-C", str(library)], capture_output=True, text=True, check=True).stdout
assert "vegajet::ops::" not in symbols and "execute_plan" not in symbols
print("PASS shared library contains no ops or plan executor symbols")
deps = subprocess.run([sys.argv[3], "-std=c++17", "-MM", "-I" + str(root),
                       str(root / "tests/test_kfd_device_header.cpp")],
                      capture_output=True, text=True, check=True).stdout
assert "/ops/" not in deps, deps
print("PASS public device header has no transitive ops includes")
