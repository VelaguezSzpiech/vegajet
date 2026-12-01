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
