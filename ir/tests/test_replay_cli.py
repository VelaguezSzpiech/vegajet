# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the executable with independent, synthetic raw captures only."""
import pathlib
import struct
import subprocess
import sys

exe, root = sys.argv[1:]
root = pathlib.Path(root)
root.mkdir(parents=True, exist_ok=True)
manifest = root / "capture.txt"
manifest.write_text("VJIR_DENSE_FFN 2 1 2 1 3\n")
# RMS([1,1], eps=3) = 2; scale=[2,2] => [1,1].
# Zero gate and up projectors produce a zero FFN and unchanged residual.
tensors = {
    "input": [1, 1], "norm_weight": [2, 2], "gate_weight": [0, 0],
    "up_weight": [0, 0], "down_weight": [1, 1], "norm": [1, 1],
    "gate": [0], "up": [0], "act": [0], "down": [0, 0], "output": [1, 1],
}

def dump(name, data):
    (root / (name + ".bin")).write_bytes(struct.pack("<" + "f" * len(data), *data))

for name, data in tensors.items():
    dump(name, data)

def run(args, code, message):
    result = subprocess.run([exe, "dense", str(root), *args], capture_output=True, text=True, timeout=30)
    assert result.returncode == code, (result.returncode, result.stdout, result.stderr)
    assert message in result.stdout + result.stderr, (result.stdout, result.stderr)

run(["exact"], 0, "PASS replay: 6 tensors (bit-exact)")
run(["tolerance", "0.00001", "0.00001"], 0, "PASS replay: 6 tensors (tolerance)")
dump("gate", [0.001])
run(["exact"], 1, "first mismatch: tensor=gate node=1")
run(["tolerance", "0.002", "0"], 0, "PASS replay")
run(["tolerance", "nan", "0"], 2, "invalid comparison tolerance")
run(["tolerance", "0oops", "0"], 2, "invalid tolerance")
run(["tolerance", "-1", "0"], 2, "invalid comparison tolerance")
dump("gate", [0])
(root / "gate.bin").write_bytes(b"bad")
run(["exact"], 2, "wrong-sized dump: gate.bin")
(root / "gate.bin").unlink()
run(["exact"], 2, "wrong-sized dump: gate.bin")
dump("gate", [float("inf")])
run(["exact"], 2, "invalid tensor binding: gate")
dump("gate", [0])
for malformed in ["VJIR_DENSE_FFN 99 1 2 1 3", "VJIR_DENSE_FFN 2 1 2 1 3 extra"]:
    manifest.write_text(malformed)
    run(["exact"], 2, "invalid capture.txt")
manifest.write_text("VJIR_DENSE_FFN 2 1 2 1 3\n")
run(["exact"], 0, "PASS replay")
print("PASS replay CLI: exact, tolerance, first mismatch and malformed captures")
