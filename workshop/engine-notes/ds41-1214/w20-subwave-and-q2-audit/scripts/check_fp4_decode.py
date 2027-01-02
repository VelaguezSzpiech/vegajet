#!/usr/bin/env python3
"""Cross-check this worker's FP4 decode against w16's independent NumPy decoder.

w16 wrote `scripts/numpy_decode_fp4.py` from the format definition alone and gated the C++ packer
against it (byte-identical).  This script decodes the same real tensor with this worker's decoder
and compares the FP32 payloads, so the audit's reference weights are pinned to a second
implementation.

Usage: check_fp4_decode.py <tensor-name> [out.f32]
"""
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SHARD = "$MNT/e/models-test/deepseek-v4.1-flash-1214/model-00005-of-00048.safetensors"
W16_DECODER = "/srv/dev-bulk/builds/vj-ds41-1214/w16-step0-p0-fixes/scripts/numpy_decode_fp4.py"

sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))


def main(argv):
    name = argv[1] if len(argv) > 1 else "layers.2.ffn.experts.0.w1.weight"
    py = sys.executable

    with tempfile.TemporaryDirectory() as td:
        theirs_path = os.path.join(td, "theirs.f32")
        subprocess.run([py, W16_DECODER, SHARD, name, theirs_path], check=True,
                       stdout=subprocess.DEVNULL)
        theirs = open(theirs_path, "rb").read()

    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "aud", os.path.join(HERE, "..", "audit_real_expert_quant.py"))
    aud = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(aud)
    sh = aud.Shard(SHARD)
    mine = aud.decode_fp4(sh, name).astype("<f4").tobytes()

    h1 = hashlib.sha256(theirs).hexdigest()
    h2 = hashlib.sha256(mine).hexdigest()
    same = theirs == mine
    print("tensor      : %s" % name)
    print("bytes       : %d (%d fp32 values)" % (len(mine), len(mine) // 4))
    print("w16 decode  : sha256 %s" % h1)
    print("this decode : sha256 %s" % h2)
    print("result      : %s" % ("IDENTICAL" if same else "DIFFERENT"))
    if len(argv) > 2:
        with open(argv[2], "wb") as f:
            f.write(mine)
        print("wrote       : %s" % argv[2])
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
