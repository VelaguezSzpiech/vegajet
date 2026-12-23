#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""poll_check.py FILE.co ..: every poll of exchange cells in the compiled code must look at the tag of every cell it loads.

The CPU emulator runs the source; here a compiler once folded the comparison away and the kernel waited for ever. A poll is a
run of `global_load_dwordx2 .. glc slc`; the upper register of each must be an operand before the clock is read (the wait
branch) or, at the latest, within the next 40 instructions, and before it is written again."""
import os
import re, subprocess, sys
OBJ = os.path.join(os.environ.get("VEGAJET_ROCM_PATH") or os.environ.get("ROCM_PATH") or "/opt/rocm", "lib/llvm/bin/llvm-objdump")
def regs(t):
    out = set()
    for a, b in re.findall(r"v\[(\d+):(\d+)\]", t): out |= set(range(int(a), int(b) + 1))
    return out | {int(x) for x in re.findall(r"\bv(\d+)\b", t)}
bad = polls = 0
for path in sys.argv[1:]:
    name, code = "", []
    for line in subprocess.run([OBJ, "-d", "--no-show-raw-insn", path], capture_output=True, text=True, check=True).stdout.splitlines():
        m = re.match(r"[0-9a-f]+ <(.*)>:", line)
        if m: name = m[1]
        else: code.append((name, line.split("//")[0].strip()))
    i = 0
    while i < len(code):
        cells = []
        while (m := re.match(r"global_load_dwordx2 v\[\d+:(\d+)\].*glc slc", code[i][1])): cells.append(int(m[1])); i += 1
        if not cells:
            i += 1
            continue
        polls += 1
        left = set(cells)
        for k, text in code[i:i + 40]:
            if k != code[i - 1][0] or text.startswith("s_memrealtime"): break
            ops = text.split(None, 1)[1].split(",", 1) if " " in text else [""]
            compare = text.startswith("v_cmp")
            left -= regs(text) if compare else regs(ops[1]) if len(ops) > 1 else set()
        if left:
            bad += 1
            print("FAIL %s %s: the tags in v%s are never compared" % (path, code[i - 1][0], sorted(left)))
print("%d polls, %d bad" % (polls, bad))
sys.exit(bad != 0 or not polls)
