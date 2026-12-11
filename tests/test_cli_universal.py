#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""`vegajet run --universal` attaches the universal VM engine through universal::open_executor.

This is the CPU check that the one-command entry is wired: a synthesized GGUF the support gate admits (the
dense qwen3 tensor map of tests/test_universal_e2e.cpp) plus a pinned hardware profile. The artifact is
admitted, so open_executor reaches ExecutorOptions::engine_factory, and the KFD backend refuses to open
/dev/kfd -- no GPU runtime in a -DVEGAJET_CPU_ONLY=ON build, VJ_ALLOW_GPU unset otherwise. The command must
report that refusal on stderr and exit 3 (GPU backend / engine unavailable), printing no tokens: the refusal
happens before any device node is opened, so running this test never touches the cards.

Usage: test_cli_universal.py [--binary PATH]
"""
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

REFUSALS = ("VJ_ALLOW_GPU=1", "no GPU runtime")

# ---- the fixture: dense qwen3, exactly the tensor map tests/test_universal_e2e.cpp writes ----------------------
D, V = 512, 1024
F32, Q8_0 = 0, 8
GGUF_ALIGN = 32

KV_U32, KV_I32, KV_STR, KV_BOOL, KV_ARRAY, ELEM_I32, ELEM_STR = 4, 5, 8, 7, 9, 5, 8


def row_bytes(ggml_type, ne0):
    if ggml_type == F32:
        return ne0 * 4
    if ggml_type == Q8_0:
        return (ne0 // 32) * 34
    raise ValueError("unsupported ggml type %d" % ggml_type)


def gstr(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def kv_u32(k, v):
    return gstr(k) + struct.pack("<I", KV_U32) + struct.pack("<I", v)


def kv_i32(k, v):
    return gstr(k) + struct.pack("<I", KV_I32) + struct.pack("<i", v)


def kv_bool(k, v):
    return gstr(k) + struct.pack("<I", KV_BOOL) + struct.pack("<B", 1 if v else 0)


def kv_str(k, v):
    return gstr(k) + struct.pack("<I", KV_STR) + gstr(v)


def kv_arr_str(k, values):
    out = gstr(k) + struct.pack("<I", KV_ARRAY) + struct.pack("<I", ELEM_STR) + struct.pack("<Q", len(values))
    for v in values:
        out += gstr(v)
    return out


def kv_arr_i32(k, values):
    out = gstr(k) + struct.pack("<I", KV_ARRAY) + struct.pack("<I", ELEM_I32) + struct.pack("<Q", len(values))
    for v in values:
        out += struct.pack("<i", v)
    return out


def dense_qwen3_bytes():
    """A GGUF a CPU test can admit: 2 blocks, D=512, V=1024, GQA 8/2 heads of 64, Q8_0 projections."""
    tokens = ["<|endoftext|>", "hi", "there"]
    types = [3, 1, 1]  # control, normal, normal
    kvs = [
        kv_str("general.architecture", "qwen3"),
        kv_str("tokenizer.ggml.model", "gpt2"),
        kv_str("tokenizer.ggml.pre", "qwen2"),
        kv_arr_str("tokenizer.ggml.tokens", tokens),
        kv_arr_i32("tokenizer.ggml.token_type", types),
        kv_u32("tokenizer.ggml.eos_token_id", 0),
        kv_bool("tokenizer.ggml.add_bos_token", False),
        kv_u32("qwen3.embedding_length", D),
        kv_u32("qwen3.block_count", 2),
        kv_u32("qwen3.attention.head_count", 8),
        kv_u32("qwen3.attention.head_count_kv", 2),
        kv_u32("qwen3.attention.key_length", 64),
        kv_u32("qwen3.feed_forward_length", 1024),
    ]
    tensors = [
        ("token_embd.weight", [D, V], Q8_0),
        ("output_norm.weight", [D], F32),
        ("output.weight", [D, V], Q8_0),
    ]
    for layer in range(2):
        p = "blk.%d." % layer
        tensors += [
            (p + "attn_norm.weight", [D], F32),
            (p + "ffn_norm.weight", [D], F32),
            (p + "attn_q.weight", [D, 512], Q8_0),
            (p + "attn_k.weight", [D, 128], Q8_0),
            (p + "attn_v.weight", [D, 128], Q8_0),
            (p + "attn_output.weight", [512, D], Q8_0),
            (p + "attn_q_norm.weight", [64], F32),
            (p + "attn_k_norm.weight", [64], F32),
            (p + "ffn_gate.weight", [D, 1024], Q8_0),
            (p + "ffn_up.weight", [D, 1024], Q8_0),
            (p + "ffn_down.weight", [1024, D], Q8_0),
        ]

    out = bytearray(b"GGUF")
    out += struct.pack("<I", 3)
    out += struct.pack("<Q", len(tensors))
    out += struct.pack("<Q", len(kvs))
    out += b"".join(kvs)
    offset = 0
    payloads = []
    for name, ne, ggml_type in tensors:
        rows = 1
        for d in ne[1:]:
            rows *= d
        data = bytes(row_bytes(ggml_type, ne[0]) * rows)
        payloads.append(data)
        out += gstr(name)
        out += struct.pack("<I", len(ne))
        for d in ne:
            out += struct.pack("<Q", d)
        out += struct.pack("<I", ggml_type)
        out += struct.pack("<Q", offset)
        offset += (len(data) + GGUF_ALIGN - 1) // GGUF_ALIGN * GGUF_ALIGN
    while len(out) % GGUF_ALIGN:
        out += b"\x00"
    for data in payloads:
        out += data
        while len(out) % GGUF_ALIGN:
            out += b"\x00"
    return bytes(out)


# The rig's measured profile, one card (the shape tests/test_universal_e2e.cpp pins, minus two GPUs). The
# support gate needs a per-GPU VRAM budget, and VEGAJET_HW_PROFILE is how a caller pins one.
PROFILE_JSON = """{
  "schema": 1, "arch": "gfx906", "source": "mock", "generated_at": "", "measured": true, "host_ram_gb": 67.289,
  "gpus": [
    {"index": 0, "id": "gpu0", "n_cu": 60, "cu": 60, "vram_bytes": 34359738368, "mem": "HBM2", "bus_bits": 4096,
     "mem_clock_mhz": 1140, "mclk_mhz": 1140, "sclk_ghz": 1.725, "bw_gbs": 839.772, "bw_hbm_gbs": 839.772,
     "power_cap_w": 200, "eta": 0.55}
  ]
}
"""


def binary_from_argv(argv):
    if "--binary" in argv:
        return Path(argv[argv.index("--binary") + 1])
    env = os.environ.get("VEGAJET_BIN")
    return Path(env) if env else None


def main(argv):
    binary = binary_from_argv(argv)
    if not binary or not binary.exists():
        print("SKIP: no vegajet binary (pass --binary PATH or set VEGAJET_BIN)")
        return 77
    failures = []

    def check(ok, what, detail=""):
        if not ok:
            failures.append(what if not detail else "%s -- %s" % (what, detail))

    with tempfile.TemporaryDirectory(prefix="vj_cli_universal_") as tmp:
        model = Path(tmp) / "tiny-dense-qwen3.GGUF"
        model.write_bytes(dense_qwen3_bytes())
        profile = Path(tmp) / "hw_profile.json"
        profile.write_text(PROFILE_JSON)
        env = dict(os.environ)
        env["VEGAJET_HW_PROFILE"] = str(profile)
        env.pop("VJ_ALLOW_GPU", None)  # the refusal is what this test is about

        def run(*args):
            return subprocess.run([str(binary), *args], capture_output=True, text=True, timeout=300, env=env)

        legacy_home = Path(tmp) / 'legacy-home'
        legacy_profile = legacy_home / '.config' / 'vegajet' / 'hw_profile.json'
        legacy_profile.parent.mkdir(parents=True)
        legacy_gpu = {'n_cu': 60, 'sclk_ghz': 1.725, 'mclk_mhz': 1140, 'bw_hbm_gbs': 841, 'eta': .55}
        legacy_profile.write_text(json.dumps({'gpus': [legacy_gpu, {**legacy_gpu, 'bw_hbm_gbs': 829}]}, indent=2))
        legacy_env = {**env, 'HOME': str(legacy_home)}
        legacy_env.pop('VEGAJET_HW_PROFILE')
        legacy_audit = Path(tmp) / 'legacy-audit.json'
        legacy_plan = subprocess.run([str(binary), 'plan', '--model', str(model), '--audit-json', str(legacy_audit)],
                                     capture_output=True, text=True, timeout=300, env=legacy_env)
        check(legacy_plan.returncode == 0 and legacy_audit.is_file() and
              json.loads(legacy_audit.read_text())['tp'] == 2 and 'roofline' in legacy_plan.stderr.lower() and
              'no usable hardware profile' not in legacy_plan.stderr,
              'default-path compact roofline profile supplies TP and calibration', legacy_plan.stderr.strip())
        invalid_profile = Path(tmp) / 'invalid-profile.json'
        invalid_profile.write_text(json.dumps({'schema': 999, 'gpus': [legacy_gpu]}))
        invalid_env = {**legacy_env, 'VEGAJET_HW_PROFILE': str(invalid_profile)}
        invalid_audit = Path(tmp) / 'invalid-audit.json'
        invalid_plan = subprocess.run([str(binary), 'plan', '--model', str(model), '--audit-json', str(invalid_audit)],
                                      capture_output=True, text=True, timeout=300, env=invalid_env)
        check(invalid_plan.returncode != 0 and not invalid_audit.exists() and 'unsupported schema' in invalid_plan.stderr,
              'invalid pinned profile cannot masquerade as compact calibration', invalid_plan.stderr.strip())

        audit = Path(tmp) / 'plan-audit.json'
        env_audit = Path(tmp) / 'env-audit.json'
        env['VJ_PLAN_AUDIT_JSON'] = str(env_audit)
        env['VJ_VM_NO_STRAIGHT'] = '1'
        planned = run('plan', '--model', str(model), '--tp', '1', '--audit-json', str(audit))
        check(planned.returncode == 0 and audit.is_file() and not env_audit.exists(),
              'static audit works offline and explicit path overrides env', planned.stderr.strip())
        if audit.is_file():
            data = json.loads(audit.read_text())
            check(data['mode'] == 'static', 'static report declares its provenance')
            rows = [f for f in data['findings'] if f['category'] == 'bytecode_fallback']
            check(any(f['affected_layer_count'] == 2 and f['layers'] == [0, 1] and
                      'VJ_VM_NO_STRAIGHT' in f['predicate'] and f['actual'] != f['expected'] and
                      f['site'].startswith('core/vm_engine.cpp:') for f in rows),
                  'bytecode fallback aggregates distinct layers at the actual gate', repr(rows))
        planned = run('plan', str(model), '--tp', '1')
        check(planned.returncode == 0 and env_audit.is_file(), 'env-only audit works', planned.stderr.strip())
        broken = run('plan', '--model', str(model), '--audit-json', str(Path(tmp) / 'missing' / 'audit.json'))
        check(broken.returncode != 0 and 'audit' in broken.stderr.lower(), 'unwritable audit path is reported')
        clobber = run('plan', '--model', str(model), '--audit-json', str(model))
        check(clobber.returncode != 0 and model.read_bytes()[:4] == b'GGUF', 'audit cannot overwrite its model')
        env.pop('VJ_PLAN_AUDIT_JSON')
        env.pop('VJ_VM_NO_STRAIGHT')

        # --universal --help is a usage path: exit 0, and it names the flag it is documenting.
        helped = run("run", "--universal", "--help")
        check(helped.returncode == 0, "run --universal --help exits 0", helped.stderr.strip())
        check("--universal" in helped.stdout, "run --universal --help documents --universal")

        # A missing prompt is a usage error, before any artifact is touched.
        no_prompt = run("run", "--universal", "-m", str(model), "-n", "4")
        check(no_prompt.returncode == 2, "run --universal without -p is a usage error (exit 2)",
              "exit %d" % no_prompt.returncode)

        # The real path: admitted artifact, no engine. Exit 3, the refusal on stderr, no tokens on stdout.
        res = run("run", "--universal", "-m", str(model), "-p", "hi there", "-n", "4")
        check(res.returncode == 3, "run --universal on a CPU-only host exits 3 (engine unavailable)",
              "exit %d: %s" % (res.returncode, res.stderr.strip()))
        check(any(r in res.stderr for r in REFUSALS), "the KFD backend refusal is reported on stderr",
              res.stderr.strip())
        check(res.stdout == "", "no token is printed when the engine could not attach", repr(res.stdout))
        check("no hardware profile" not in res.stderr, "the pinned profile settled the budget (the gate was reached)",
              res.stderr.strip())

        # --sweep is parsed and range-checked before any engine work; on this host it still ends at the KFD refusal.
        bad = run("run", "--universal", "-m", str(model), "-p", "hi", "--sweep", "0")
        check(bad.returncode == 2, "run --universal --sweep 0 is a usage error (exit 2)", bad.stderr.strip())
        sw = run("run", "--universal", "-m", str(model), "-p", "hi", "-n", "2", "--sweep", "3")
        check(sw.returncode == 3, "run --universal --sweep 3 reaches the engine and exits 3 without a GPU",
              "exit %d: %s" % (sw.returncode, sw.stderr.strip()))
        check("--sweep" in helped.stdout, "run --universal --help documents --sweep")

    if failures:
        for f in failures:
            print("FAIL %s" % f)
        return 1
    print("test_cli_universal: run --universal reached open_executor, refused the KFD backend and exited 3")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
