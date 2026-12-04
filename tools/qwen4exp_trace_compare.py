#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Layer-by-layer comparison of the VegaJet Qwen4Exp reference (VJ_Q4REF_TRACE=<file>) with llama.cpp's
llama-eval-callback log for the same prompt (sum of each named tensor over all prompt tokens).

  qwen4exp_trace_compare.py <evalcb.log> <ref_trace.txt> [--all]

Prints, per layer, the relative difference of hc_mixed / attn / ffn / l_last sums and flags the first point whose
error jumps above --jump times the previous layer's error - a bug shows up as a step, rounding as a slow drift.
"""
import re
import sys

POINTS = ("hc_mixed", "linear_attn_out", "attn_output", "ffn_out", "l_last", "result_norm", "result_output")


def parse_llama(path):
    out, seen, name = {}, {}, None
    rx = re.compile(r"common_debug_cb_eval:\s+(.+?) = \(f32\)")
    for line in open(path, errors="replace"):
        m = rx.search(line)
        if m:
            name = m.group(1).strip()
            continue
        if name and "sum = " in line:
            base = name.split("-")[0]
            if base in POINTS and " (" not in name:
                key = name
                if base == "hc_mixed":  # two mixers per layer: attention first, then FFN
                    il = name.split("-")[1]
                    seen[name] = seen.get(name, 0) + 1
                    key = f"hc_mixed-{il}" if seen[name] == 1 else f"hc_mixed#2-{il}"
                if base == "ffn_out" and key in out:  # build_layer_ffn and the graph both name it ffn_out
                    name = None
                    continue
                out[key] = float(line.split("sum = ")[1])
            name = None
    return out


def main():
    llama = parse_llama(sys.argv[1])
    ref = {}
    order = []
    for line in open(sys.argv[2]):
        if line.startswith("EL "):
            continue
        n, v = line.split()
        ref[n] = float(v)
        order.append(n)
    show_all = "--all" in sys.argv
    prev = None
    worst = 0.0
    for n in order:
        if n not in llama:
            continue
        a, b = ref[n], llama[n]
        rel = abs(a - b) / max(abs(b), 1e-3)
        flag = ""
        if prev is not None and rel > 0.05 and rel > 10 * max(prev, 1e-4):
            flag = "  <-- step"
        if show_all or flag or n.startswith(("l_last", "result")):
            print(f"{n:24s} ref {a:16.6f}  llama {b:16.6f}  rel {rel:9.2e}{flag}")
        if n.startswith(("l_last", "linear_attn_out", "attn_output", "ffn_out", "hc_mixed")):
            prev = rel
        worst = max(worst, rel)
    print(f"compared {sum(1 for n in order if n in llama)} points, worst rel {worst:.3e}")


if __name__ == "__main__":
    main()
