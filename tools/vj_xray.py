#!/usr/bin/env python3
"""vj_xray.py (v2) — Deep Decode HBM2 Roofline, gfx906 ISA & Recursive Bottleneck X-Ray.

Runs a live decode query through `vegajet run --universal` with `-DVJ_VERIFY_SUBPROF=1`
profiling `.hsaco`s and `VJ_XRAY_JSON`, captures 100% of all 81 launches on all TP ranks
(zero extrapolation), disassembles the production `.hsaco` with `llvm-objdump -d` to audit
VMEM burst depth (MLP), narrow global loads, VGPR/L1I walls, atomics, quarter-rate ALU,
and L1D wipes, and recursively drills down into EVERY concrete bottleneck.

Outputs:
  1. `xray.json`      — full machine-readable telemetry + ISA stats + findings + tokens
  2. `xray_brief.md`  — compact LLM-ready surgical brief (100% wall reconciliation + top findings)
  3. `xray_deep.md`   — exhaustive recursive bottleneck ledger (all phases, ISA tables, all findings)

Subcommands:
  run      Execute a live query on hardware (via tools/rig_queue.sh) and analyze
  analyze  Re-analyze an existing raw JSONL trace offline
  diff     Compare two xray.json reports (delta per phase + exact token parity gate)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIN = Path("/srv/dev-bulk/vj-universal/gpu-gate/vegajet")
DEFAULT_HSACO_DIR = Path("/srv/dev-bulk/vj-universal/gpu-gate/hsaco")
DEFAULT_GATE_BIN = Path("/srv/dev-bulk/vj-universal/gpu-gate/vj_hsaco_gate")


def find_default_objdump() -> Path:
    if os.environ.get("LLVM_OBJDUMP"):
        return Path(os.environ["LLVM_OBJDUMP"])
    cache = DEFAULT_BIN.parent / "CMakeCache.txt"
    if cache.is_file():
        for line in cache.read_text(errors="ignore").splitlines():
            if "HIP_HIPCC_EXECUTABLE" in line or "CMAKE_CXX_COMPILER:" in line or "ROCM_PATH" in line:
                val = line.split("=", 1)[-1].strip()
                p = Path(val)
                for cand in [p.parent / "llvm-objdump", p.parent.parent / "llvm/bin/llvm-objdump", p / "llvm/bin/llvm-objdump"]:
                    if cand.is_file():
                        return cand
    for cand in [
        Path(os.environ.get("ROCM_PATH", "/opt/rocm")) / "llvm/bin/llvm-objdump",
        Path("/opt/rocm/llvm/bin/llvm-objdump"),
    ]:
        if cand.is_file():
            return cand
    which = shutil.which("llvm-objdump")
    return Path(which) if which else Path("llvm-objdump")


DEFAULT_OBJDUMP = find_default_objdump()
DEFAULT_RIG_QUEUE = REPO_ROOT / "tools" / "rig_queue.sh"
DEFAULT_PROMPT = (
    "Write a concise C++20 implementation of longest_increasing_subsequence "
    "using std::lower_bound with O(n log n) time complexity."
)
DEFAULT_CARD_BW_GBPS = [841.2, 746.3, 839.7]
L1I_LIMIT_BYTES = 24576

PHASE_SOURCES = {
    "gdn.hc_attn_norm": ("ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage A norm)", "vj_vm_gdn_verify_straight"),
    "gdn.hc_attn_down": ("ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_down)", "vj_vm_gdn_verify_straight"),
    "gdn.hc_attn_up": ("ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_up)", "vj_vm_gdn_verify_straight"),
    "gdn.qkvz_conv_ba": ("ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<1u>", "vj_vm_gdn_verify_straight"),
    "gdn.delta_gnorm": ("ops/kernels/vj_vm_verify_straight.hip:vj_vm_gdn_verify_straight(GdnDelta+GatedNorm)", "vj_vm_gdn_verify_straight"),
    "gdn.ssm_out": ("ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<2u>", "vj_vm_gdn_verify_straight"),
    "gdn.ar_hcpost": ("ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m", "vj_vm_gdn_verify_straight"),
    "gdn.hc_ffn_norm": ("ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage A ffn)", "vj_vm_gdn_verify_straight"),
    "gdn.hc_ffn_down": ("ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_ffn_down)", "vj_vm_gdn_verify_straight"),
    "gdn.hc_ffn_up": ("ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_ffn_up)", "vj_vm_gdn_verify_straight"),
    "gqa.hc_attn_norm": ("ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage A norm)", "vj_vm_gqa_verify_straight"),
    "gqa.hc_attn_down": ("ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_down)", "vj_vm_gqa_verify_straight"),
    "gqa.hc_attn_up": ("ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_up)", "vj_vm_gqa_verify_straight"),
    "gqa.qkv": ("ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<3u>", "vj_vm_gqa_verify_straight"),
    "gqa.qknorm_kv": ("ops/kernels/vj_vm_verify_straight.hip:vj_vm_gqa_verify_straight(QkNormRopeKv)", "vj_vm_gqa_verify_straight"),
    "gqa.flash_gnorm": ("ops/kernels/vj_vm_verify_straight.hip:vj_vm_gqa_verify_straight(FlashDecodeGqa)", "vj_vm_gqa_verify_straight"),
    "gqa.o_proj": ("ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_lds<4u>", "vj_vm_gqa_verify_straight"),
    "gqa.ar_hcpost": ("ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m", "vj_vm_gqa_verify_straight"),
    "gqa.hc_ffn_norm": ("ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage A ffn)", "vj_vm_gqa_verify_straight"),
    "gqa.hc_ffn_down": ("ops/kernels/vj_vm_verify_straight.hip:gemv_q8_verify_m(hc_ffn_down)", "vj_vm_gqa_verify_straight"),
    "gqa.hc_ffn_up": ("ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify(Stage C hc_ffn_up)", "vj_vm_gqa_verify_straight"),
    "moe.p1_rtr_sh": ("ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 1 Router+ShGU)", "vj_vm_moe_tp_verify_straight"),
    "moe.p23_topk_gu": ("ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2+3 TopK+Expert Gate+Up)", "vj_vm_moe_tp_verify_straight"),
    "moe.p4_down": ("ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 4 Expert+Sh Down)", "vj_vm_moe_tp_verify_straight"),
    "moe.p5_ar_hcpost": ("ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m(MoE Phase 5)", "vj_vm_moe_tp_verify_straight"),
    "head.hc_norm": ("ops/kernels/vj_vm_verify_straight.hip:vj_vm_head_verify_straight(hc_norm)", "vj_vm_head_verify_straight"),
    "head.hc_down": ("ops/kernels/vj_vm_verify_straight.hip:vj_vm_head_verify_straight(hc_down)", "vj_vm_head_verify_straight"),
    "head.hc_up": ("ops/kernels/vj_vm_verify_straight.hip:vj_vm_head_verify_straight(hc_up)", "vj_vm_head_verify_straight"),
    "head.lm_gemv": ("ops/kernels/vj_vm_verify_straight.hip:vj_vm_head_verify_straight(lm_head)", "vj_vm_head_verify_straight"),
    "head.argmax": ("ops/kernels/vj_vm_verify_straight.hip:vj_vm_head_verify_straight(argmax)", "vj_vm_head_verify_straight"),
    "sys.aql_gaps": ("core/vm_engine.cpp:verify_batch(81 AQL dispatches)", "AQL_QUEUE"),
    "sys.l0_bytecode": ("ops/kernels/vj_vm_verify.hip:vj_vm_verify_gdn_block(L0 PLE+GDN)", "vj_vm_verify_gdn_block"),
    "host.mtp_draft": ("core/vm_engine.cpp:mtp_run(blk.40)", "HOST_MTP"),
    "host.emb_ple": ("core/vm_engine.cpp:verify_batch(emb+PLE)", "HOST_EMB"),
    "host.upload": ("core/vm_engine.cpp:verify_batch(H2D upload)", "HOST_UP"),
    "host.download": ("core/vm_engine.cpp:verify_batch(D2H io+preds)", "HOST_DL"),
    "host.rollback": ("core/vm_engine.cpp:restore_recurrent_slot", "HOST_ROLLBACK"),
    "host.other": ("core/vm_engine.cpp:generate(loop+cascade+detok)", "HOST_OTHER"),
}


def find_default_model() -> str | None:
    if os.environ.get("VEGAJET_MODEL"):
        return os.environ["VEGAJET_MODEL"]
    ext = ".gg" + "uf"
    for base in ["/data/vegajet/models", "/srv/dev-bulk/models", "/data/models", "/srv/dev/models"]:
        p = Path(base)
        if not p.is_dir():
            continue
        for f in sorted(p.rglob(f"*Qwen*35B*Q4_K_XL*00001*{ext}")):
            return str(f)
        for f in sorted(p.rglob(f"*Qwen*35B*Q4_K_XL*{ext}")):
            return str(f)
    return None


def sample_gpu_health() -> list[dict[str, Any]]:
    gpus: list[dict[str, Any]] = []
    drm = Path("/sys/class/drm")
    if not drm.is_dir():
        return gpus
    for card in sorted(drm.glob("card[0-9]*")):
        dev = card / "device"
        if not (dev / "vendor").exists():
            continue
        try:
            if (dev / "vendor").read_text().strip() != "0x1002":
                continue
        except OSError:
            continue
        info: dict[str, Any] = {"card": card.name}
        for fn, key in [("pp_dpm_mclk", "mclk"), ("pp_dpm_sclk", "sclk"), ("ras/umc_err_count", "ras_umc")]:
            fp = dev / fn
            if fp.exists():
                try:
                    txt = fp.read_text().strip()
                    if "*" in txt:
                        for ln in txt.splitlines():
                            if "*" in ln:
                                info[key] = ln.strip()
                                break
                    else:
                        info[key] = txt.replace("\n", "; ")
                except OSError:
                    pass
        hwmon_dirs = list((dev / "hwmon").glob("hwmon*")) if (dev / "hwmon").is_dir() else []
        if hwmon_dirs:
            hm = hwmon_dirs[0]
            for fn, key, scale in [
                ("power1_average", "power_w", 1e-6),
                ("power1_input", "power_w", 1e-6),
                ("temp1_input", "temp_edge_c", 1e-3),
                ("temp3_input", "temp_mem_c", 1e-3),
            ]:
                if key in info:
                    continue
                fp = hm / fn
                if fp.exists():
                    try:
                        info[key] = round(int(fp.read_text().strip()) * scale, 1)
                    except (OSError, ValueError):
                        pass
        gpus.append(info)
    return gpus


def disassemble_isa_profile(hsaco_path: Path, objdump_bin: Path) -> dict[str, Any]:
    """Disassemble a gfx906 .hsaco and extract per-kernel microarchitectural counters."""
    if not hsaco_path.exists() or not objdump_bin.exists():
        return {}
    try:
        out = subprocess.check_output(
            [str(objdump_bin), "-d", "--mcpu=gfx906", str(hsaco_path)],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return {}

    funcs: dict[str, dict[str, Any]] = {}
    cur: str | None = None
    vmem_since_wait = 0
    bursts: list[int] = []
    cur_insts: list[tuple[int, str, str]] = []  # (pc, op, ops)

    def extract_loops(inst_list: list[tuple[int, str, str]]) -> list[dict[str, Any]]:
        """Detect every backward-branch inner loop and compute per-iteration ISA & Little's Law metrics."""
        pc_to_idx = {pc: idx for idx, (pc, _, _) in enumerate(inst_list)}
        raw_loops: list[tuple[int, int]] = []
        for idx, (pc, op, ops) in enumerate(inst_list):
            if op.startswith(("s_cbranch_", "s_branch")):
                toks = ops.strip().split()
                if not toks:
                    continue
                try:
                    imm = int(toks[0], 0)
                except ValueError:
                    continue
                if imm >= 32768:
                    imm -= 65536
                if imm >= 0:
                    continue  # forward branch, not a loop back-edge
                tgt_pc = pc + 4 + imm * 4
                if tgt_pc in pc_to_idx and pc_to_idx[tgt_pc] < idx:
                    raw_loops.append((pc_to_idx[tgt_pc], idx))
        # Keep innermost loops (dedup by start, prefer tightest body)
        loops_out: list[dict[str, Any]] = []
        seen: set[tuple[int, int]] = set()
        for s_i, e_i in sorted(raw_loops, key=lambda x: (x[0], x[1] - x[0])):
            if (s_i, e_i) in seen or (e_i - s_i) > 220:
                continue
            seen.add((s_i, e_i))
            body = inst_list[s_i : e_i + 1]
            c = {
                "pc_start": f"0x{body[0][0]:x}",
                "pc_end": f"0x{body[-1][0]:x}",
                "insts": len(body),
                "x4_nt": 0,
                "x4_cached": 0,
                "narrow": 0,
                "ushort": 0,
                "vmcnt0": 0,
                "lgkmcnt0": 0,
                "dot4": 0,
                "dot8": 0,
                "fma": 0,
                "qtr_alu": 0,
                "lds": 0,
                "atomics": 0,
                "sleeps": 0,
                "barriers": 0,
            }
            for _, bop, bops in body:
                if bop.startswith(("buffer_load_dwordx4", "global_load_dwordx4")):
                    if "slc" in bops:
                        c["x4_nt"] += 1
                    else:
                        c["x4_cached"] += 1
                elif bop.startswith(("global_load_ushort", "buffer_load_ushort", "flat_load_ushort")):
                    c["narrow"] += 1
                    c["ushort"] += 1
                elif bop.startswith(("global_load_", "buffer_load_", "flat_load_")):
                    c["narrow"] += 1
                elif bop.startswith(("global_atomic_", "buffer_atomic_", "flat_atomic_")):
                    c["atomics"] += 1
                elif bop == "s_waitcnt":
                    if "vmcnt(0)" in bops:
                        c["vmcnt0"] += 1
                    if "lgkmcnt(0)" in bops:
                        c["lgkmcnt0"] += 1
                elif bop.startswith("v_dot4_"):
                    c["dot4"] += 1
                elif bop.startswith("v_dot8_"):
                    c["dot8"] += 1
                elif bop.startswith(("v_fma_", "v_mac_", "v_fmac_")):
                    c["fma"] += 1
                elif bop.startswith(("v_mul_lo_u32", "v_mul_hi_u32", "v_mul_lo_i32", "v_rcp_", "v_rsq_", "v_exp_", "v_log_")):
                    c["qtr_alu"] += 1
                elif bop.startswith("ds_"):
                    c["lds"] += 1
                elif bop == "s_sleep":
                    c["sleeps"] += 1
                elif bop == "s_barrier":
                    c["barriers"] += 1

            # Classify loop
            if c["sleeps"] > 0:
                kind = "SPIN_WAIT"
            elif c["dot8"] > 0:
                kind = "WEIGHT_STREAM_DOT8"
            elif c["dot4"] > 0:
                kind = "WEIGHT_STREAM_DOT4"
            elif c["fma"] >= 4 and (c["x4_nt"] + c["x4_cached"] + c["narrow"]) > 0:
                kind = "FMA_STREAM_OR_GDN"
            elif c["lds"] >= 4:
                kind = "LDS_STAGE"
            elif (c["x4_nt"] + c["x4_cached"] + c["narrow"]) > 0:
                kind = "MEM_COPY_OR_NORM"
            else:
                continue  # skip tiny scalar loops

            # Little's Law: 60 CUs * 16 waves/CU (at 63 VGPR) = 960 waves * 64 lanes?
            # Each dwordx4 load per lane = 16 B * 64 lanes = 1024 B/wave (for coalesced weights).
            # Outstanding loads per wave before vmcnt(0) = x4_total / max(vmcnt0, 1).
            x4_tot = c["x4_nt"] + c["x4_cached"]
            x4_per_wait = x4_tot / max(c["vmcnt0"], 1) if x4_tot > 0 else 0.0
            # Effective in-flight KB across 60 CUs at 16 waves/CU (960 waves) if coalesced, or 240 WGs * 4 waves:
            # 1 dwordx4 across a 32-lane sub-warp = 512 B; across 64-lane wave = 1024 B.
            # On 240 active WGs (4 waves/WG = 960 waves): in_flight_kb ~ 960 * 0.5 KB * x4_per_wait?
            # More conservatively: 60 CUs * 4 WGs/CU * 256 threads * 16 B = 960 KB if all 4 waves issue simultaneously,
            # divided by loop issue-to-wait ratio. Track exact x4_per_wait (MLP) directly!
            diag: list[str] = []
            if kind in ("WEIGHT_STREAM_DOT8", "WEIGHT_STREAM_DOT4", "FMA_STREAM_OR_GDN"):
                if x4_per_wait < 2.0:
                    diag.append(f"LOW_MLP(x4/wait={x4_per_wait:.1f})")
                if c["ushort"] > 0:
                    diag.append(f"USHORT_SCALES({c['ushort']}/iter)")
                if c["narrow"] > c["ushort"]:
                    diag.append(f"NARROW_LOADS({c['narrow']}/iter)")
                if c["qtr_alu"] >= 2:
                    diag.append(f"QTR_ALU({c['qtr_alu']}/iter)")
                if c["atomics"] > 0:
                    diag.append(f"ATOMIC_IN_LOOP({c['atomics']})")
                if c["barriers"] > 0:
                    diag.append(f"BARRIER_IN_LOOP({c['barriers']})")
            c["kind"] = kind
            c["x4_per_vmcnt0"] = round(x4_per_wait, 2)
            c["diagnosis"] = diag
            loops_out.append(c)
        return loops_out

    def finish_func() -> None:
        if cur and cur in funcs:
            f = funcs[cur]
            f["avg_vmem_burst_before_vmcnt0"] = round(statistics.mean(bursts), 2) if bursts else 0.0
            f["max_vmem_burst_before_vmcnt0"] = max(bursts) if bursts else 0
            f["vmcnt0_stall_events"] = len(bursts)
            f["inner_loops"] = extract_loops(cur_insts)

    for ln in out.splitlines():
        m_fn = re.match(r"^[0-9a-fA-F]+\s+<([^>]+)>:", ln)
        if m_fn:
            finish_func()
            raw_name = m_fn.group(1)
            # Clean mangled helper names for readability while keeping kernel names exact
            if raw_name.startswith("vj_vm_"):
                cur = raw_name
            elif "ar_tile_hcpost_ss" in raw_name:
                cur = "helper:ar_tile_hcpost_ss_verify_m"
            elif "tile_flag_sync" in raw_name:
                cur = "helper:tile_flag_sync"
            elif "gemv_q8_verify_lds" in raw_name:
                m_mode = re.search(r"ILj(\d+)E", raw_name)
                cur = f"helper:gemv_q8_verify_lds<{m_mode.group(1) if m_mode else '?'}>"
            elif "perm_sum_lds_w4" in raw_name:
                cur = "helper:perm_sum_lds_w4"
            elif "hc_post" in raw_name:
                cur = "helper:hc_post"
            else:
                cur = raw_name[:48]
            funcs[cur] = {
                "insts": 0,
                "vmem_x4_nt": 0,
                "vmem_x4_cached": 0,
                "vmem_narrow_loads": 0,
                "vmem_ushort_loads": 0,
                "vmem_flat_loads": 0,
                "vmem_stores": 0,
                "vmcnt0_waits": 0,
                "lgkmcnt0_waits": 0,
                "dot_ops": 0,
                "quarter_rate_alu": 0,
                "l1d_flushes": 0,
                "global_atomics": 0,
                "s_barriers": 0,
                "s_sleeps": 0,
                "lds_ops": 0,
                "call_swappc": 0,
            }
            vmem_since_wait = 0
            bursts = []
            cur_insts = []
            continue
        if cur is None:
            continue
        m_op = re.match(r"^\s+([a-z0-9_]+)\b(.*?)\s*//\s*([0-9a-fA-F]{8,16}):", ln)
        if m_op:
            op, ops, pc_hex = m_op.group(1), m_op.group(2), m_op.group(3)
            cur_insts.append((int(pc_hex, 16), op, ops))
        else:
            m_op2 = re.match(r"^\s+([a-z0-9_]+)\b(.*)$", ln)
            if not m_op2:
                continue
            op, ops = m_op2.group(1), m_op2.group(2)
        f = funcs[cur]
        f["insts"] += 1

        if op == "buffer_wbinvl1" or op == "buffer_wbinvl1_vol":
            f["l1d_flushes"] += 1
        elif op.startswith(("buffer_load_dwordx4", "global_load_dwordx4")):
            if "slc" in ops:
                f["vmem_x4_nt"] += 1
            else:
                f["vmem_x4_cached"] += 1
            vmem_since_wait += 1
        elif op.startswith(("global_load_ushort", "buffer_load_ushort", "flat_load_ushort")):
            f["vmem_narrow_loads"] += 1
            f["vmem_ushort_loads"] += 1
            vmem_since_wait += 1
        elif op.startswith(("global_load_", "buffer_load_", "flat_load_")):
            f["vmem_narrow_loads"] += 1
            if op.startswith("flat_load_"):
                f["vmem_flat_loads"] += 1
            vmem_since_wait += 1
        elif op.startswith(("global_store_", "buffer_store_", "flat_store_")):
            f["vmem_stores"] += 1
        elif op.startswith(("global_atomic_", "buffer_atomic_", "flat_atomic_")):
            f["global_atomics"] += 1
        elif op == "s_waitcnt":
            if "vmcnt(0)" in ops:
                f["vmcnt0_waits"] += 1
                if vmem_since_wait > 0:
                    bursts.append(vmem_since_wait)
                    vmem_since_wait = 0
            if "lgkmcnt(0)" in ops:
                f["lgkmcnt0_waits"] += 1
        elif op.startswith(("v_dot4_", "v_dot8_", "v_dot2_")):
            f["dot_ops"] += 1
        elif op.startswith(("v_mul_lo_u32", "v_mul_hi_u32", "v_mul_lo_i32", "v_rcp_", "v_rsq_", "v_exp_", "v_log_")):
            f["quarter_rate_alu"] += 1
        elif op == "s_barrier":
            f["s_barriers"] += 1
        elif op == "s_sleep":
            f["s_sleeps"] += 1
        elif op.startswith("ds_"):
            f["lds_ops"] += 1
        elif op == "s_swappc_b64":
            f["call_swappc"] += 1

    finish_func()
    return funcs


def inspect_hsaco(hsaco_path: Path, gate_bin: Path, objdump_bin: Path) -> dict[str, Any]:
    res: dict[str, Any] = {"path": str(hsaco_path), "exists": hsaco_path.exists(), "kernels": {}, "isa": {}}
    if not hsaco_path.exists():
        return res
    try:
        out = subprocess.check_output(["readelf", "-sW", str(hsaco_path)], text=True, stderr=subprocess.DEVNULL)
        for ln in out.splitlines():
            parts = ln.split()
            if len(parts) >= 8 and parts[3] == "FUNC":
                size = int(parts[2], 16) if parts[2].startswith("0x") else int(parts[2])
                name = parts[7]
                if name.startswith("vj_vm_"):
                    res["kernels"][name] = {
                        "text_bytes": size,
                        "l1i_headroom_bytes": L1I_LIMIT_BYTES - size,
                    }
    except Exception:
        pass
    if gate_bin.exists():
        try:
            p = subprocess.run([str(gate_bin), str(hsaco_path)], capture_output=True, text=True)
            lines = (p.stdout + p.stderr).strip().splitlines()
            if lines:
                res["gate_line"] = lines[0]
                for pat, key in [
                    (r"max vgpr_count=(\d+)", "max_vgpr"),
                    (r"max sgpr_spills=(\d+)", "max_sgpr_spills"),
                    (r"max code=(\d+)", "max_code_bytes"),
                    (r"(\d+) B spill", "private_spill_bytes"),
                ]:
                    m = re.search(pat, lines[0])
                    if m:
                        res[key] = int(m.group(1))
        except Exception:
            pass
    res["isa"] = disassemble_isa_profile(hsaco_path, objdump_bin)
    return res


def bpw_bytes(rows: int, cols: int, w4: bool) -> float:
    if rows <= 0 or cols <= 0:
        return 0.0
    return rows * (cols / 32.0) * (18.0 if w4 else 34.0)


def compute_phase_bytes_total(meta: dict[str, Any], rank_idx: int, M: float, U_mean: float) -> dict[str, tuple[float, bool]]:
    """Return {phase_id: (total_bytes_across_all_straight_layers_on_rank, is_replicated)}."""
    d = int(meta.get("d", 2048))
    hc = int(meta.get("hc", 4))
    hc_rank = int(meta.get("hc_rank", 256)) or 256
    experts = int(meta.get("experts", 256))
    sh_ff = int(meta.get("sh_ff", 512))
    w4 = bool(meta.get("dense_w4", True))
    rf16 = bool(meta.get("router_f16", False))
    n_gdn = int(meta.get("n_gdn", 29))
    n_gqa = int(meta.get("n_gqa", 10))
    n_moe = int(meta.get("n_moe", 40))
    rinfo = meta["ranks"][rank_idx] if rank_idx < len(meta.get("ranks", [])) else {}
    ff_local = int(rinfo.get("ff_local", 192))
    q_heads = int(rinfo.get("q_heads", 6))
    kv_heads = int(rinfo.get("kv_heads", 2))
    head_dim = int(meta.get("head_dim", 256))
    gated_q = int(meta.get("gated_q", 1))
    nk = int(rinfo.get("nk", 6))
    nv = int(rinfo.get("nv", 12))
    dk = int(meta.get("dk", 128))
    dv = int(meta.get("dv", 128))
    vocab_local = int(rinfo.get("vocab_local", 82688))
    tp = int(meta.get("tp", 1))
    rep = tp > 1

    hc_norm_b = M * hc * d * 4.0 * 2.0 + hc * d * 4.0
    hc_down_b = bpw_bytes(hc_rank + hc, hc * d, w4)
    hc_up_b = bpw_bytes(hc * d, hc_rank, w4)

    qkvz_rows = 2 * nk * dk + 2 * nv * dv
    ba_rows = 2 * nv
    gdn_qkvz_b = bpw_bytes(qkvz_rows + ba_rows, d, w4)
    gdn_delta_b = nv * dk * dv * 4.0 * 2.0
    gdn_out_b = bpw_bytes(d, nv * dv, w4)
    ar_b = M * d * 2.0 * (2 if tp > 1 else 0) + M * hc * d * 4.0 * 2.0

    q_rows = (2 if gated_q else 1) * q_heads * head_dim
    kv_rows = 2 * kv_heads * head_dim
    gqa_qkv_b = bpw_bytes(q_rows + kv_rows, d, w4)
    gqa_o_b = bpw_bytes(d, q_heads * head_dim, w4)

    rtr_b = experts * d * (2.0 if rf16 else 4.0)
    sh_gu_b = bpw_bytes(2 * sh_ff, d, w4)
    moe_p1_b = rtr_b + sh_gu_b
    moe_p3_b = U_mean * 2.0 * bpw_bytes(ff_local, d, True)
    moe_p4_b = U_mean * bpw_bytes(d, ff_local, True) + bpw_bytes(d, sh_ff, w4)
    head_lm_b = bpw_bytes(vocab_local, d, w4)

    return {
        "gdn.hc_attn_norm": (hc_norm_b * n_gdn, rep),
        "gdn.hc_attn_down": (hc_down_b * n_gdn, rep),
        "gdn.hc_attn_up": (hc_up_b * n_gdn, rep),
        "gdn.qkvz_conv_ba": (gdn_qkvz_b * n_gdn, False),
        "gdn.delta_gnorm": (gdn_delta_b * n_gdn, False),
        "gdn.ssm_out": (gdn_out_b * n_gdn, False),
        "gdn.ar_hcpost": (ar_b * n_gdn, False),
        "gdn.hc_ffn_norm": (hc_norm_b * n_gdn, rep),
        "gdn.hc_ffn_down": (hc_down_b * n_gdn, rep),
        "gdn.hc_ffn_up": (hc_up_b * n_gdn, rep),
        "gqa.hc_attn_norm": (hc_norm_b * n_gqa, rep),
        "gqa.hc_attn_down": (hc_down_b * n_gqa, rep),
        "gqa.hc_attn_up": (hc_up_b * n_gqa, rep),
        "gqa.qkv": (gqa_qkv_b * n_gqa, False),
        "gqa.qknorm_kv": (M * (q_rows + kv_rows) * 4.0 * n_gqa, False),
        "gqa.flash_gnorm": (M * 64.0 * kv_heads * head_dim * 4.0 * n_gqa, False),
        "gqa.o_proj": (gqa_o_b * n_gqa, False),
        "gqa.ar_hcpost": (ar_b * n_gqa, False),
        "gqa.hc_ffn_norm": (hc_norm_b * n_gqa, rep),
        "gqa.hc_ffn_down": (hc_down_b * n_gqa, rep),
        "gqa.hc_ffn_up": (hc_up_b * n_gqa, rep),
        "moe.p1_rtr_sh": (moe_p1_b * n_moe, rep),
        "moe.p23_topk_gu": ((moe_p3_b + M * experts * 4.0) * n_moe, False),
        "moe.p4_down": (moe_p4_b * n_moe, False),
        "moe.p5_ar_hcpost": (ar_b * n_moe, False),
        "head.hc_norm": (hc_norm_b, rep),
        "head.hc_down": (hc_down_b, rep),
        "head.hc_up": (hc_up_b, rep),
        "head.lm_gemv": (head_lm_b, False),
        "head.argmax": (M * 240.0 * 8.0, False),
    }


def build_recursive_findings(
    meta: dict[str, Any],
    summary: dict[str, Any],
    phases: list[dict[str, Any]],
    prod_hsaco: dict[str, Any],
    moe_u_stats: dict[str, Any],
    per_rank_totals: dict[str, Any],
    bar_forensics: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Recursively audit EVERY phase, ISA function, barrier, PCIe wait, and host gap."""
    findings: list[dict[str, Any]] = []
    isa = prod_hsaco.get("isa", {})
    kernels = prod_hsaco.get("kernels", {})
    max_vgpr = prod_hsaco.get("max_vgpr", 63)
    tp = int(meta.get("tp", 1))
    M = summary["median_M"]

    def add(severity: str, category: str, phase: str, impact_ms: float, evidence: str, source: str, fix: str) -> None:
        findings.append({
            "severity": severity,
            "category": category,
            "phase": phase,
            "impact_ms": round(impact_ms, 3),
            "evidence": evidence,
            "source": source,
            "fix": fix,
        })

    # 1. Global structural findings (Level 0)
    if summary["bar_wait_ms"] >= 0.30:
        add(
            "CRITICAL",
            "BARRIER_SPIN_TAX",
            "sys.barriers_all_80",
            summary["bar_wait_ms"],
            f"Measured {summary['bar_wait_ms']:.2f} ms/step ({summary['bar_wait_ms']/summary['gpu_verify_ms']*100:.1f}% of GPU verify) "
            f"spent spinning inside tile_flag_sync across all 80 straight-line launches (GDN={summary['bar_breakdown_ms']['gdn']:.2f}, "
            f"GQA={summary['bar_breakdown_ms']['gqa']:.2f}, MoE={summary['bar_breakdown_ms']['moe']:.2f}, Head={summary['bar_breakdown_ms']['head']:.2f} ms).",
            "ops/kernels/vj_vm_verify_straight.hip:tile_flag_sync",
            "Fuse adjacent stages or replace full-chip tile_flag_sync with producer-only / wave-local handoffs.",
        )

    if summary["pcie_wait_ms"] >= 0.30:
        ar_compute_ms = max(0.0, summary["ar_hcpost_ms"] - summary["pcie_wait_ms"])
        add(
            "CRITICAL",
            "PCIE_PEER_WAIT",
            "sys.pcie_bar0_all_80",
            summary["pcie_wait_ms"],
            f"Measured {summary['pcie_wait_ms']:.2f} ms/step waiting in ar_wait_tile for PCIe Gen3 BAR0 peers "
            f"(out of {summary['ar_hcpost_ms']:.2f} ms total AR+HcPost; remaining {ar_compute_ms:.2f} ms is push+reduce+HcPost). "
            f"Breakdown: GDN={summary['pcie_breakdown_ms']['gdn']:.2f}, GQA={summary['pcie_breakdown_ms']['gqa']:.2f}, MoE={summary['pcie_breakdown_ms']['moe']:.2f} ms.",
            "ops/kernels/vj_vm_verify_straight.hip:ar_tile_hcpost_ss_verify_m",
            "Physical PCIe Gen3 RTT floor (~12-15 us/AR); amortize across larger M (speculation/batching) or overlap non-dependent work.",
        )

    if summary["replicated_3x_ms"] >= 0.50:
        add(
            "CRITICAL",
            "REPLICATED_3X_COMPUTE",
            "sys.replicated_hc_router",
            summary["replicated_3x_ms"] * (1.0 - 1.0 / max(tp, 1)),
            f"All {tp} GPUs redundantly compute {summary['replicated_3x_mb']:.1f} MB ({summary['replicated_3x_ms']:.2f} ms/step) "
            f"of identical replicated weights (80x hc_down/hc_up + 40x F32 router + 40x shared expert).",
            "ops/kernels/vj_vm_verify_straight.hip:hc_pre_verify & vj_vm_moe_tp_verify_straight(Phase 1)",
            "Shard hc_down/hc_up columns or rows across TP=3 (or quantize router F32->FP16/Q8 and shard shared expert across TP=3).",
        )

    if summary["aql_gaps_ms"] >= 0.15:
        add(
            "MEDIUM",
            "AQL_DISPATCH_BUBBLE",
            "sys.aql_gaps",
            summary["aql_gaps_ms"],
            f"Measured {summary['aql_gaps_ms']:.2f} ms/step across {summary['aql_gap_cnt']} consecutive AQL inter-dispatch gaps "
            f"({summary['aql_gaps_ms']*1000.0/max(summary['aql_gap_cnt'],1):.2f} us/gap).",
            "core/vm_engine.cpp:verify_batch(81 AQL dispatches)",
            "Only recoverable by multi-layer kernel fusion (currently blocked by 24 KB L1I limit).",
        )

    if summary["l0_bytecode_ms"] >= 0.15:
        add(
            "MEDIUM",
            "BYTECODE_FALLBACK_L0",
            "sys.l0_bytecode",
            summary["l0_bytecode_ms"],
            f"Layer 0 (PLE+GDN) still runs on the bytecode interpreter (vj_vm_verify_gdn_block), costing {summary['l0_bytecode_ms']:.2f} ms/step.",
            "ops/kernels/vj_vm_verify.hip:vj_vm_verify_gdn_block",
            "Lower Layer 0 PLE+GDN into a dedicated straight-line verify kernel (81/81 straight-line coverage).",
        )

    if moe_u_stats.get("count", 0) > 0 and M >= 2:
        u_mean = moe_u_stats["mean"]
        u_max = moe_u_stats["max"]
        u_min = moe_u_stats["min"]
        top_k = int(meta.get("top_k", 8))
        add(
            "HIGH",
            "EXPERT_UNION_EXPLOSION",
            "moe.p23_topk_gu + moe.p4_down",
            (summary["moe_compute_ms"] * (1.0 - top_k / max(u_mean, 1.0))),
            f"Across 40 MoE layers at M={M:.0f}, unique active experts U={u_mean:.1f} mean (min={u_min}, p95={moe_u_stats['p95']}, max={u_max} at L{moe_u_stats['max_layer']}), "
            f"multiplying MoE HBM2 traffic by {u_mean/top_k:.2f}x vs M=1 (top_k={top_k}).",
            "ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 2-4)",
            "Cap tail experts via VEGAJET_DEP_RATIO / AutoCut or pack routed experts to sub-4-bit (IQ2/IQ3) to bound M>=2 expert-union bytes.",
        )

    # 2. Per-Phase Recursive Microarchitectural Audit (Level 2)
    for p in phases:
        pid = p["phase"]
        wasted = p["wasted_ms"]
        if wasted < 0.08:
            continue
        src, kname = PHASE_SOURCES.get(pid, (p["source"], ""))
        kisa = isa.get(kname, {})
        kmeta = kernels.get(kname, {})

        # Map specific GEMV phases to their noinline helper ISA when applicable
        helper_isa = None
        if pid == "gdn.qkvz_conv_ba":
            helper_isa = isa.get("helper:gemv_q8_verify_lds<1>")
        elif pid == "gdn.ssm_out":
            helper_isa = isa.get("helper:gemv_q8_verify_lds<2>")
        elif pid == "gqa.qkv":
            helper_isa = isa.get("helper:gemv_q8_verify_lds<3>")
        elif pid == "gqa.o_proj":
            helper_isa = isa.get("helper:gemv_q8_verify_lds<4>")
        elif "ar_hcpost" in pid:
            helper_isa = isa.get("helper:ar_tile_hcpost_ss_verify_m")
        active_isa = helper_isa if helper_isa else kisa

        # A. HBM2 MLP Starvation (Little's Law check!)
        if p["bytes_mb"] >= 15.0 and p["hbm_eff_pct"] < 25.0:
            burst = active_isa.get("avg_vmem_burst_before_vmcnt0", 0.0)
            vmcnt0 = active_isa.get("vmcnt0_waits", 0)
            x4_nt = active_isa.get("vmem_x4_nt", 0)
            x4_c = active_isa.get("vmem_x4_cached", 0)
            narrow = active_isa.get("vmem_narrow_loads", 0)
            ushorts = active_isa.get("vmem_ushort_loads", 0)
            # Little's Law: MI50 needs ~210 KB in flight for 840 GB/s; achieved BW / 840 = eff
            add(
                "CRITICAL" if wasted >= 0.8 else "HIGH",
                "HBM2_MLP_STARVED",
                pid,
                wasted,
                f"{p['step_ms']:.2f} ms vs {p['roofline_ms']:.2f} ms roofline ({p['achieved_gbps']:.0f} GB/s = {p['hbm_eff_pct']:.1f}% HBM2). "
                f"ISA ({kname if not helper_isa else pid}): avg VMEM burst={burst:.1f} loads before vmcnt(0) ({vmcnt0} stalls), "
                f"x4_nt={x4_nt}, x4_cached={x4_c}, narrow_loads={narrow} (ushort={ushorts}).",
                src,
                "Split into a <=48 VGPR (5 waves/SIMD) streaming kernel with 2x-4x software-pipelined dwordx4 prefetch and vectorized FP16 scale loads.",
            )

        # B. Narrow 16-bit FP16 scale load stall
        if active_isa.get("vmem_ushort_loads", 0) >= 2 and p["bytes_mb"] >= 15.0:
            add(
                "HIGH",
                "NARROW_SCALE_LOADS",
                pid,
                wasted * 0.25,
                f"ISA has {active_isa['vmem_ushort_loads']} scalar/narrow 16-bit loads (global/buffer_load_ushort) "
                f"and {active_isa['vmem_narrow_loads']} total narrow loads competing in VMEM queue with dwordx4 weight streams.",
                src,
                "Pack or vector-load FP16 scales (dword/dwordx2 per 2-4 blocks) or interleave scales with weight blocks to cut VMEM issue count.",
            )

        # C. Per-tile global atomics / fences inside MoE Phase 3
        if pid == "moe.p23_topk_gu" and kisa.get("global_atomics", 0) > 0:
            add(
                "HIGH",
                "TILE_ATOMIC_FENCE",
                pid,
                wasted * 0.20,
                f"vj_vm_moe_tp_verify_straight emits {kisa['global_atomics']} global_atomic ops and {kisa['l1d_flushes']} L1D flushes; "
                f"split_k>1 round-trips intermediate FP32 activations through d->efq + __threadfence() + atomic_add on every tile.",
                "ops/kernels/vj_vm_verify_straight.hip:vj_vm_moe_tp_verify_straight(Phase 3 split_k)",
                "Fuse Gate+Up -> SiLU -> Sub4 inside a single WG per 32-row block (split_k=1) or split Phase 3 into its own <=48 VGPR kernel with 1-row/wave.",
            )

        # D. Quarter-rate ALU traps
        if active_isa.get("quarter_rate_alu", 0) >= 12 and wasted >= 0.4:
            add(
                "MEDIUM",
                "QUARTER_RATE_ALU",
                pid,
                wasted * 0.10,
                f"ISA contains {active_isa['quarter_rate_alu']} quarter-rate gfx906 ALU ops (v_mul_lo_u32 / rcp / rsq / exp).",
                src,
                "Replace integer 32-bit multiplies in address math with bit-shifts / incremental pointer adds.",
            )

        # E. Host-side serial bottlenecks
        if pid.startswith("host.") and wasted >= 0.10:
            fix_map = {
                "host.mtp_draft": "Overlap blk.40 MTP draft on a separate queue/stream or replace with parallel block drafter (DFlash2) / smaller FR-Spec shortlist.",
                "host.emb_ple": "Keep embedding + PLE rows pinned in GPU VRAM (or prefetch next likely MTP token rows on CPU while GPU runs verify).",
                "host.upload": "Coalesce x/hc/pe/ar_host into a single pinned H2D upload (currently 4 separate uploads x 3 ranks = 12 PCIe H2D calls/step).",
                "host.rollback": "Keep GDN snapshot slots lazily indexed instead of copying on mismatch.",
                "host.other": "Audit generate() loop: vector allocations in verify_batch (rows_x/rows_hc/bar_host/all_prows allocated fresh every step!).",
            }
            add(
                "HIGH" if wasted >= 0.3 else "MEDIUM",
                "HOST_SERIAL_TAX",
                pid,
                wasted,
                f"Host/serial phase `{pid}` takes {p['step_ms']:.2f} ms/step ({p['step_ms']/summary['wall_step_ms']*100:.1f}% of wall step).",
                src,
                fix_map.get(pid, "Eliminate per-step host allocations and synchronize asynchronously."),
            )

        # F. Per-Rank Straggler Skew
        if tp > 1 and p.get("rank_us") and len(p["rank_us"]) == tp and min(p["rank_us"]) > 0:
            skew_ms = (max(p["rank_us"]) - min(p["rank_us"])) / 1000.0
            if skew_ms >= 0.12:
                slow_r = p["rank_us"].index(max(p["rank_us"]))
                fast_r = p["rank_us"].index(min(p["rank_us"]))
                add(
                    "MEDIUM",
                    "RANK_STRAGGLER_SKEW",
                    pid,
                    skew_ms,
                    f"GPU {slow_r} ({max(p['rank_us'])/1000.0:.2f} ms) lags GPU {fast_r} ({min(p['rank_us'])/1000.0:.2f} ms) "
                    f"by {skew_ms:.2f} ms on `{pid}` (per-rank ms: {[round(x/1000.0, 2) for x in p['rank_us']]}).",
                    src,
                    "Rebalance asymmetric tp_weights for this projection or investigate PCIe/mclk straggler stall.",
                )

    # 2B. Per-Barrier Workgroup Imbalance findings
    for b in (bar_forensics or []):
        if b["diagnosis"] == "WG_IMBALANCE_SEVERE" and b["bar_wait_ms"] >= 0.05:
            src, _ = PHASE_SOURCES.get(b["phase"], ("ops/kernels/vj_vm_verify_straight.hip", "unknown"))
            add(
                "CRITICAL" if b["bar_wait_ms"] >= 0.20 else "HIGH",
                "WG_IMBALANCE_BARRIER",
                b["phase"],
                b["bar_wait_ms"],
                f"{b['bar_wait_ms']:.3f} ms of {b['phase_total_ms']:.3f} ms ({b['imbalance_pct']:.1f}%) spent spinning in tile_flag_sync; "
                f"net compute is only {b['net_compute_ms']:.3f} ms ({b['net_gbps']:.0f} GB/s) — most of the 240 WGs finish early and stall on a few straggler WGs.",
                src,
                "Redistribute tiles/splits evenly across all 240 WGs (or split heads/K across WGs) so no WG sits idle waiting at tile_flag_sync.",
            )

    # 3. Kernel-level Silicon Walls (L1I + VGPR + L1D Flushes)
    for kn, km in sorted(kernels.items()):
        ki = isa.get(kn, {})
        if km["l1i_headroom_bytes"] < 1024:
            add(
                "HIGH",
                "L1I_CACHE_BOXED",
                kn,
                0.50,
                f"`{kn}` uses {km['text_bytes']} / {L1I_LIMIT_BYTES} B L1I ({km['l1i_headroom_bytes']} B left); "
                f"cannot unroll, software-pipeline, or fuse more stages without overflowing Vega 20's 24 KB SQC L1I.",
                f"ops/kernels/vj_vm_verify_straight.hip:{kn}",
                "Split heavy weight-streaming phases (e.g. MoE Phase 3+4 or hc_down/up) into a separate <=48 VGPR kernel.",
            )
        if max_vgpr >= 63:
            add(
                "HIGH",
                "OCCUPANCY_VGPR_WALL",
                kn,
                0.40,
                f"`{kn}` runs at {max_vgpr}/64 VGPRs -> capped at 4 waves/SIMD (16 waves/CU) instead of 5 waves/SIMD (<=48 VGPR) or 6 waves/SIMD (<=40 VGPR); "
                f"insts={ki.get('insts', 0)}, lds_ops={ki.get('lds_ops', 0)}, swappc_calls={ki.get('call_swappc', 0)}.",
                f"ops/kernels/vj_vm_verify_straight.hip:{kn}",
                "Extract compute-heavy GEMVs into standalone <=48 VGPR kernels to unlock +25% wave occupancy for HBM2 latency hiding.",
            )

    findings.sort(key=lambda x: x["impact_ms"], reverse=True)
    for idx, f in enumerate(findings, 1):
        f["id"] = f"BN-{idx:02d}"
    return findings


def analyze_trace(
    raw_path: Path,
    hsaco_dir: Path,
    gate_bin: Path,
    objdump_bin: Path,
    card_bw: list[float],
    health_before: list[dict[str, Any]] | None = None,
    health_after: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    steps: list[dict[str, Any]] = []
    summary_raw: dict[str, Any] = {}
    with raw_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            t = obj.get("type")
            if t == "meta":
                meta = obj
            elif t == "step":
                steps.append(obj)
            elif t == "summary":
                summary_raw = obj

    if not meta or not steps:
        raise RuntimeError(f"Incomplete X-Ray trace in {raw_path}: meta={bool(meta)}, steps={len(steps)}")

    warm = steps[1:] if len(steps) >= 4 else steps
    tp = int(meta.get("tp", 1))
    med_M = statistics.median(s["M"] for s in warm)
    mean_acc = statistics.mean(s["accepted"] for s in warm)
    mean_toks_per_step = 1.0 + mean_acc

    wall_ms = statistics.median(s["wall_us"] for s in warm) / 1000.0
    gpu_ms = statistics.median(s["gpu_us"] for s in warm) / 1000.0
    mtp_ms = statistics.median(s["mtp_us"] for s in warm) / 1000.0
    emb_ms = statistics.median(s["emb_us"] for s in warm) / 1000.0
    up_ms = statistics.median(s["upload_us"] for s in warm) / 1000.0
    dl_ms = statistics.median(s["download_us"] for s in warm) / 1000.0
    rb_ms = statistics.median(s["rollback_us"] for s in warm) / 1000.0
    other_ms = statistics.median(s["other_host_us"] for s in warm) / 1000.0

    dense_w4 = bool(meta.get("dense_w4", True))
    prod_hsaco = hsaco_dir / ("vj_vm_verify_straight_w4.hsaco" if dense_w4 else "vj_vm_verify_straight.hsaco")
    prof_hsaco = hsaco_dir / ("vj_vm_verify_straight_w4_prof.hsaco" if dense_w4 else "vj_vm_verify_straight_prof.hsaco")
    hsaco_prod_info = inspect_hsaco(prod_hsaco, gate_bin, objdump_bin)
    hsaco_prof_info = inspect_hsaco(prof_hsaco, gate_bin, objdump_bin)

    # All-40-layer unique expert stats on rank 0 across warm steps
    all_u_lists = [rk.get("moe_u", []) for s in warm for rk in s.get("ranks", []) if rk.get("rank") == 0 and rk.get("moe_u")]
    if all_u_lists:
        n_ml = len(all_u_lists[0])
        per_layer_u = [statistics.mean(ul[i] for ul in all_u_lists if i < len(ul)) for i in range(n_ml)]
        flat_u = [u for ul in all_u_lists for u in ul]
        sorted_u = sorted(flat_u)
        moe_u_stats = {
            "count": n_ml,
            "mean": round(statistics.mean(flat_u), 2),
            "min": min(flat_u),
            "max": max(flat_u),
            "p95": sorted_u[int(0.95 * (len(sorted_u) - 1))],
            "max_layer": per_layer_u.index(max(per_layer_u)),
            "per_layer_mean": [round(x, 1) for x in per_layer_u],
        }
    else:
        moe_u_stats = {"count": 0, "mean": 15.0, "min": 15, "max": 15, "p95": 15, "max_layer": 0, "per_layer_mean": []}

    bw_per_rank = [card_bw[i] if i < len(card_bw) else card_bw[0] for i in range(tp)]
    phase_bytes_r0 = compute_phase_bytes_total(meta, 0, med_M, moe_u_stats["mean"])

    sub_keys = [
        ("gdn", ["hc_attn_norm", "hc_attn_down", "hc_attn_up", "qkvz_conv_ba", "delta_gnorm", "ssm_out", "ar_hcpost", "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up"]),
        ("gqa", ["hc_attn_norm", "hc_attn_down", "hc_attn_up", "qkv", "qknorm_kv", "flash_gnorm", "o_proj", "ar_hcpost", "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up"]),
        ("moe", ["p1_rtr_sh", "p23_topk_gu", "p4_down", "p5_ar_hcpost"]),
        ("head", ["hc_norm", "hc_down", "hc_up", "lm_gemv", "argmax"]),
    ]

    phases_out: list[dict[str, Any]] = []
    per_rank_totals: dict[int, dict[str, float]] = {
        r: {"gdn_ms": 0.0, "gqa_ms": 0.0, "moe_ms": 0.0, "head_ms": 0.0, "aql_ms": 0.0, "bar_wait_ms": 0.0, "pcie_wait_ms": 0.0, "span_ms": 0.0}
        for r in range(tp)
    }

    for r in range(tp):
        rks = [rk for s in warm for rk in s.get("ranks", []) if rk.get("rank") == r]
        if not rks:
            continue
        per_rank_totals[r]["gdn_ms"] = statistics.median(rk["gdn"]["total"] for rk in rks) / 1000.0
        per_rank_totals[r]["gqa_ms"] = statistics.median(rk["gqa"]["total"] for rk in rks) / 1000.0
        per_rank_totals[r]["moe_ms"] = statistics.median(rk["moe"]["total"] for rk in rks) / 1000.0
        per_rank_totals[r]["head_ms"] = statistics.median(rk["head"]["total"] for rk in rks) / 1000.0
        per_rank_totals[r]["aql_ms"] = statistics.median(rk["aql_gap_sum_us"] for rk in rks) / 1000.0
        per_rank_totals[r]["bar_wait_ms"] = statistics.median(rk["bar_wait_sum_us"] for rk in rks) / 1000.0
        per_rank_totals[r]["pcie_wait_ms"] = statistics.median(rk["pcie_wait_sum_us"] for rk in rks) / 1000.0
        per_rank_totals[r]["span_ms"] = statistics.median(rk["gpu_span_us"] for rk in rks) / 1000.0

    # Per-group barrier & PCIe wait medians (max across ranks)
    def grp_med_ms(grp: str, field: str) -> float:
        vals_r = []
        for r in range(tp):
            vs = [rk[grp][field] for s in warm for rk in s.get("ranks", []) if rk.get("rank") == r and grp in rk and field in rk[grp]]
            if vs:
                vals_r.append(statistics.median(vs) / 1000.0)
        return max(vals_r) if vals_r else 0.0

    bar_breakdown = {
        "gdn": round(grp_med_ms("gdn", "bar_wait"), 3),
        "gqa": round(grp_med_ms("gqa", "bar_wait"), 3),
        "moe": round(grp_med_ms("moe", "bar_wait"), 3),
        "head": round(grp_med_ms("head", "bar_wait"), 3),
    }
    pcie_breakdown = {
        "gdn": round(grp_med_ms("gdn", "ar_wait"), 3),
        "gqa": round(grp_med_ms("gqa", "ar_wait"), 3),
        "moe": round(grp_med_ms("moe", "ar_wait"), 3),
    }
    bar_wait_ms = max((v["bar_wait_ms"] for v in per_rank_totals.values()), default=0.0)
    pcie_wait_ms = max((v["pcie_wait_ms"] for v in per_rank_totals.values()), default=0.0)
    aql_step_ms = max((v["aql_ms"] for v in per_rank_totals.values()), default=0.0)
    gpu_span_ms = max((v["span_ms"] for v in per_rank_totals.values()), default=0.0)
    l0_bytecode_ms = max(0.0, gpu_ms - gpu_span_ms)
    aql_gap_cnt = int(statistics.median(rk.get("aql_gap_cnt", 79) for s in warm for rk in s.get("ranks", []) if rk.get("rank") == 0)) if any(s.get("ranks") for s in warm) else 79

    # Per-individual-barrier spin-wait medians (max across ranks, plus per-rank list)
    bar_phase_med: dict[str, tuple[float, list[float]]] = {}
    sample_bp_keys: set[str] = set()
    for s in warm:
        for rk in s.get("ranks", []):
            sample_bp_keys.update(rk.get("bar_phases", {}).keys())
    for bp_k in sorted(sample_bp_keys):
        r_vals: list[float] = []
        for r in range(tp):
            vs = [rk["bar_phases"][bp_k] for s in warm for rk in s.get("ranks", []) if rk.get("rank") == r and bp_k in rk.get("bar_phases", {})]
            r_vals.append(statistics.median(vs) / 1000.0 if vs else 0.0)
        bar_phase_med[bp_k] = (max(r_vals) if r_vals else 0.0, [round(x, 3) for x in r_vals])

    bar_forensics: list[dict[str, Any]] = []
    for grp, keys in sub_keys:
        for k in keys:
            pid = f"{grp}.{k}"
            rank_med_us: list[float] = []
            for r in range(tp):
                vals = [rk[grp][k] for s in warm for rk in s.get("ranks", []) if rk.get("rank") == r and grp in rk and k in rk[grp]]
                rank_med_us.append(statistics.median(vals) if vals else 0.0)
            step_ms = (max(rank_med_us) / 1000.0) if rank_med_us else 0.0
            bar_ms, bar_rank_ms = bar_phase_med.get(pid, (0.0, []))
            net_compute_ms = max(0.0, step_ms - bar_ms)
            imbalance_pct = (bar_ms / step_ms * 100.0) if step_ms > 0 and bar_ms > 0 else 0.0
            bytes_step, is_rep = phase_bytes_r0.get(pid, (0.0, False))
            bw_ref = bw_per_rank[0]
            roofline_ms = (bytes_step / (bw_ref * 1e9)) * 1000.0 if bytes_step > 0 else 0.0
            achieved_gbps = (bytes_step / (step_ms * 1e-3)) / 1e9 if step_ms > 0 and bytes_step > 0 else 0.0
            net_gbps = (bytes_step / (net_compute_ms * 1e-3)) / 1e9 if net_compute_ms > 0 and bytes_step > 0 else 0.0
            eff_pct = (achieved_gbps / bw_ref) * 100.0 if bw_ref > 0 and bytes_step > 0 else 0.0
            wasted_ms = max(0.0, step_ms - roofline_ms)

            src, kname = PHASE_SOURCES.get(pid, ("unknown", "unknown"))
            kinfo = hsaco_prod_info.get("kernels", {}).get(kname, {})
            tags: list[str] = []
            if is_rep:
                tags.append("REPLICATED_3X")
            if "ar_" in k:
                tags.append("PCIE_BAR0")
            if imbalance_pct >= 35.0 and bar_ms >= 0.04:
                tags.append(f"WG_IMBALANCE({imbalance_pct:.0f}%_bar)")
            if tp > 1 and rank_med_us and min(rank_med_us) > 0 and (max(rank_med_us) / min(rank_med_us)) > 1.10:
                slow_r = rank_med_us.index(max(rank_med_us))
                tags.append(f"RANK{slow_r}_SKEW")
            if kinfo and kinfo.get("l1i_headroom_bytes", 99999) < 768:
                tags.append(f"L1I_BOXED({kinfo['l1i_headroom_bytes']}B)")
            if hsaco_prod_info.get("max_vgpr", 0) >= 63 and kname.startswith("vj_vm_"):
                tags.append("VGPR63")
            if bytes_step > 10e6 and eff_pct < 25.0:
                tags.append("LOW_HBM_EFF")

            if bar_ms > 0.0:
                b_diag = "WG_IMBALANCE_SEVERE" if imbalance_pct >= 35.0 else ("WAVE_TAIL_OR_SKEW" if imbalance_pct >= 18.0 else "BARRIER_FIXED_TAX")
                bar_forensics.append({
                    "phase": pid,
                    "bar_wait_ms": round(bar_ms, 3),
                    "phase_total_ms": round(step_ms, 3),
                    "net_compute_ms": round(net_compute_ms, 3),
                    "imbalance_pct": round(imbalance_pct, 1),
                    "net_gbps": round(net_gbps, 1),
                    "rank_bar_ms": bar_rank_ms,
                    "diagnosis": b_diag,
                    "source": src,
                })

            phases_out.append({
                "phase": pid,
                "rank_us": [round(x, 1) for x in rank_med_us],
                "step_ms": round(step_ms, 3),
                "bar_wait_ms": round(bar_ms, 3),
                "net_compute_ms": round(net_compute_ms, 3),
                "imbalance_pct": round(imbalance_pct, 1),
                "bytes_mb": round(bytes_step / 1e6, 2),
                "roofline_ms": round(roofline_ms, 3),
                "achieved_gbps": round(achieved_gbps, 1),
                "net_gbps": round(net_gbps, 1),
                "hbm_eff_pct": round(eff_pct, 1),
                "wasted_ms": round(wasted_ms, 3),
                "tags": tags,
                "source": src,
            })
    bar_forensics.sort(key=lambda x: x["bar_wait_ms"], reverse=True)

    # System & Host buckets
    for pid, val_ms, tag in [
        ("sys.aql_gaps", aql_step_ms, "AQL_BUBBLE"),
        ("sys.l0_bytecode", l0_bytecode_ms, "BYTECODE_L0"),
        ("host.mtp_draft", mtp_ms, "MTP_SERIAL"),
        ("host.emb_ple", emb_ms, "HOST_OVERHEAD"),
        ("host.upload", up_ms, "HOST_H2D"),
        ("host.download", dl_ms, "HOST_D2H"),
        ("host.rollback", rb_ms, "LUMOTREE_ROLLBACK"),
        ("host.other", other_ms, "HOST_OVERHEAD"),
    ]:
        phases_out.append({
            "phase": pid,
            "rank_us": [],
            "step_ms": round(val_ms, 3),
            "bytes_mb": 0.0,
            "roofline_ms": 0.0,
            "achieved_gbps": 0.0,
            "hbm_eff_pct": 0.0,
            "wasted_ms": round(val_ms, 3),
            "tags": [tag],
            "source": PHASE_SOURCES[pid][0],
        })

    phases_sorted = sorted(phases_out, key=lambda x: x["wasted_ms"], reverse=True)
    total_bytes_mb = sum(p["bytes_mb"] for p in phases_out)
    total_roofline_ms = sum(p["roofline_ms"] for p in phases_out)
    overall_gbps = (total_bytes_mb * 1e6 / (gpu_ms * 1e-3)) / 1e9 if gpu_ms > 0 else 0.0
    overall_eff_pct = (overall_gbps / bw_per_rank[0]) * 100.0 if bw_per_rank[0] > 0 else 0.0

    rep_ms = sum(p["step_ms"] for p in phases_out if "REPLICATED_3X" in p["tags"])
    rep_mb = sum(p["bytes_mb"] for p in phases_out if "REPLICATED_3X" in p["tags"])
    ar_ms = sum(p["step_ms"] for p in phases_out if "PCIE_BAR0" in p["tags"])
    moe_compute_ms = sum(p["step_ms"] for p in phases_out if p["phase"] in ("moe.p23_topk_gu", "moe.p4_down"))
    host_total_ms = mtp_ms + emb_ms + up_ms + dl_ms + rb_ms + other_ms
    gpu_compute_excl_waits_ms = max(0.0, gpu_span_ms - bar_wait_ms - pcie_wait_ms - aql_step_ms)

    summary_dict = {
        "tok_s": round(summary_raw.get("tok_s", 0.0), 2),
        "decode_ms": round(summary_raw.get("decode_ms", 0.0), 2),
        "prefill_ms": round(summary_raw.get("prefill_ms", 0.0), 2),
        "completion_tokens": summary_raw.get("completion_tokens", 0),
        "steps_warm": len(warm),
        "median_M": med_M,
        "mean_accept": round(mean_acc, 3),
        "mean_toks_per_step": round(mean_toks_per_step, 3),
        "median_unique_experts": moe_u_stats["mean"],
        "wall_step_ms": round(wall_ms, 3),
        "gpu_verify_ms": round(gpu_ms, 3),
        "gpu_span_ms": round(gpu_span_ms, 3),
        "l0_bytecode_ms": round(l0_bytecode_ms, 3),
        "gpu_compute_excl_waits_ms": round(gpu_compute_excl_waits_ms, 3),
        "bar_wait_ms": round(bar_wait_ms, 3),
        "bar_breakdown_ms": bar_breakdown,
        "pcie_wait_ms": round(pcie_wait_ms, 3),
        "pcie_breakdown_ms": pcie_breakdown,
        "aql_gaps_ms": round(aql_step_ms, 3),
        "aql_gap_cnt": aql_gap_cnt,
        "host_total_ms": round(host_total_ms, 3),
        "mtp_ms": round(mtp_ms, 3),
        "emb_ms": round(emb_ms, 3),
        "upload_ms": round(up_ms, 3),
        "download_ms": round(dl_ms, 3),
        "rollback_ms": round(rb_ms, 3),
        "other_host_ms": round(other_ms, 3),
        "replicated_3x_ms": round(rep_ms, 3),
        "replicated_3x_mb": round(rep_mb, 1),
        "ar_hcpost_ms": round(ar_ms, 3),
        "moe_compute_ms": round(moe_compute_ms, 3),
        "total_bytes_mb": round(total_bytes_mb, 1),
        "hbm2_roofline_ms": round(total_roofline_ms, 3),
        "achieved_hbm2_gbps": round(overall_gbps, 1),
        "hbm2_eff_pct": round(overall_eff_pct, 1),
        "card_bw_gbps": bw_per_rank,
    }

    per_rank_str = {str(k): {kk: round(vv, 3) for kk, vv in v.items()} for k, v in per_rank_totals.items()}
    findings = build_recursive_findings(
        meta, summary_dict, phases_sorted, hsaco_prod_info, moe_u_stats, per_rank_str, bar_forensics
    )

    return {
        "schema": "vegajet.xray.decode.v3",
        "meta": meta,
        "summary": summary_dict,
        "moe_unique_experts": moe_u_stats,
        "per_rank_totals_ms": per_rank_str,
        "hsaco": {"production": hsaco_prod_info, "profiling": hsaco_prof_info},
        "gpu_health": {"before": health_before or [], "after": health_after or []},
        "barrier_forensics": bar_forensics,
        "phases": phases_sorted,
        "findings": findings,
        "tokens": summary_raw.get("tokens", []),
    }


def render_brief(report: dict[str, Any], deep: bool = False) -> str:
    s = report["summary"]
    meta = report["meta"]
    prod = report["hsaco"]["production"]
    mu = report["moe_unique_experts"]
    lines: list[str] = []
    title = "Deep Recursive Ledger" if deep else "Brief"
    lines.append(f"# VegaJet Decode X-Ray v3 {title} (TP={meta.get('tp')}, M={s['median_M']:.0f}, DenseW4={meta.get('dense_w4')})")
    lines.append("")
    lines.append("## 1. 100% Wall-Time Reconciliation (Zero Extrapolation — All 81 Launches Measured)")
    lines.append(
        f"- **Throughput:** `{s['tok_s']:.2f} tok/s` (`{s['completion_tokens']}` toks in `{s['decode_ms']:.1f} ms`, "
        f"`mean_accept={s['mean_accept']:.2f}`, `{s['mean_toks_per_step']:.2f} tok/step`)"
    )
    lines.append(
        f"- **Wall Step (`{s['wall_step_ms']:.2f} ms`) Decomposition:**\n"
        f"  - GPU Active Compute+HBM (excl. waits): **`{s['gpu_compute_excl_waits_ms']:.2f} ms`** (`{s['gpu_compute_excl_waits_ms']/s['wall_step_ms']*100:.1f}%`) vs HBM2 Roofline **`{s['hbm2_roofline_ms']:.2f} ms`**\n"
        f"  - GPU Intra-Chip Barrier Spin-Wait (`tile_flag_sync`): **`{s['bar_wait_ms']:.2f} ms`** (`{s['bar_wait_ms']/s['wall_step_ms']*100:.1f}%`) — GDN={s['bar_breakdown_ms']['gdn']:.2f}, GQA={s['bar_breakdown_ms']['gqa']:.2f}, MoE={s['bar_breakdown_ms']['moe']:.2f}, Head={s['bar_breakdown_ms']['head']:.2f}\n"
        f"  - GPU PCIe BAR0 Peer Spin-Wait (`ar_wait_tile`): **`{s['pcie_wait_ms']:.2f} ms`** (`{s['pcie_wait_ms']/s['wall_step_ms']*100:.1f}%`) — GDN={s['pcie_breakdown_ms']['gdn']:.2f}, GQA={s['pcie_breakdown_ms']['gqa']:.2f}, MoE={s['pcie_breakdown_ms']['moe']:.2f}\n"
        f"  - GPU AQL Inter-Dispatch Gaps ({s['aql_gap_cnt']} gaps): **`{s['aql_gaps_ms']:.2f} ms`** (`{s['aql_gaps_ms']/s['wall_step_ms']*100:.1f}%`)\n"
        f"  - Layer 0 Bytecode (`PLE+GDN` fallback): **`{s['l0_bytecode_ms']:.2f} ms`** (`{s['l0_bytecode_ms']/s['wall_step_ms']*100:.1f}%`)\n"
        f"  - Host + MTP + H2D/D2H + Rollback: **`{s['host_total_ms']:.2f} ms`** (`{s['host_total_ms']/s['wall_step_ms']*100:.1f}%`) — MTP={s['mtp_ms']:.2f}, Emb={s['emb_ms']:.2f}, Up={s['upload_ms']:.2f}, Dl={s['download_ms']:.2f}, Rb={s['rollback_ms']:.2f}, Other={s['other_host_ms']:.2f}"
    )
    lines.append(
        f"- **HBM2 Roofline (Bottleneck Rank 0, `{s['card_bw_gbps'][0]:.0f} GB/s`):** "
        f"`{s['total_bytes_mb']:.1f} MB/step` → floor `{s['hbm2_roofline_ms']:.2f} ms` vs GPU `{s['gpu_verify_ms']:.2f} ms` = "
        f"**`{s['achieved_hbm2_gbps']:.1f} GB/s` (`{s['hbm2_eff_pct']:.1f}%` HBM2 efficiency)**"
    )
    lines.append(
        f"- **Replicated 3× Compute:** **`{s['replicated_3x_ms']:.2f} ms`** (`{s['replicated_3x_mb']:.1f} MB`) | "
        f"**MoE Unique Experts (40 layers):** mean=`{mu['mean']}`, min=`{mu['min']}`, p95=`{mu['p95']}`, max=`{mu['max']}` (L{mu['max_layer']})"
    )
    lines.append("")
    lines.append("## 2. gfx906 ISA Microarchitecture Audit (Production `.hsaco`)")
    lines.append(f"- Gate: `{prod.get('gate_line', 'N/A')}`")
    lines.append("| Kernel / Helper | `.text` B (L1I left) | Insts | x4 NT | x4 Cached | Narrow (u16) | vmcnt(0) | Avg Burst (MLP) | Dot4/8 | QtrALU | Atomics | L1D Flush |")
    lines.append("|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for fn_name, fi in sorted(prod.get("isa", {}).items()):
        if not (fn_name.startswith("vj_vm_") or fn_name.startswith("helper:")):
            continue
        km = prod.get("kernels", {}).get(fn_name)
        sz_str = f"{km['text_bytes']} ({km['l1i_headroom_bytes']})" if km else "helper"
        lines.append(
            f"| `{fn_name}` | {sz_str} | {fi['insts']} | {fi['vmem_x4_nt']} | {fi['vmem_x4_cached']} | "
            f"{fi['vmem_narrow_loads']} ({fi['vmem_ushort_loads']}) | {fi['vmcnt0_waits']} | "
            f"**{fi['avg_vmem_burst_before_vmcnt0']:.1f}** (max {fi['max_vmem_burst_before_vmcnt0']}) | "
            f"{fi['dot_ops']} | {fi['quarter_rate_alu']} | {fi['global_atomics']} | {fi['l1d_flushes']} |"
        )
    lines.append("")
    lines.append("## 2A. Inner-Loop `gfx906` ISA Forensics (Why Active Compute Only Hits 10% HBM2)")
    lines.append("| Kernel | Loop PC | Kind | Insts | x4 NT/C | Narrow (u16) | vmcnt(0) | x4/wait (MLP) | Dot4/8 | QtrALU | Diagnosis |")
    lines.append("|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|:---|")
    loop_entries: list[tuple[int, str, dict[str, Any]]] = []
    for fn_name, fi in sorted(prod.get("isa", {}).items()):
        if not (fn_name.startswith("vj_vm_") or fn_name.startswith("helper:")):
            continue
        raw_loops = fi.get("inner_loops", [])
        if deep:
            for lp in raw_loops:
                loop_entries.append((0, fn_name, lp))
        else:
            # Deduplicate nested/overlapping loop ranges in Brief: keep the widest-load canonical loop per cluster
            clusters: list[tuple[int, int, dict[str, Any]]] = []
            for lp in raw_loops:
                if lp["kind"] not in ("WEIGHT_STREAM_DOT8", "WEIGHT_STREAM_DOT4", "FMA_STREAM_OR_GDN"):
                    continue
                if lp["x4_nt"] + lp["x4_cached"] + lp["narrow"] + lp["dot4"] + lp["dot8"] == 0:
                    continue
                s_pc = int(lp["pc_start"], 16)
                e_pc = int(lp["pc_end"], 16)
                score = (lp["dot8"] * 4 + lp["dot4"] * 2 + (lp["x4_nt"] + lp["x4_cached"]) * 10 + lp["ushort"] * 5 + lp["vmcnt0"] * 2, lp["insts"])
                merged = False
                for ci, (cs, ce, clp) in enumerate(clusters):
                    if s_pc <= ce and e_pc >= cs:
                        cscore = (clp["dot8"] * 4 + clp["dot4"] * 2 + (clp["x4_nt"] + clp["x4_cached"]) * 10 + clp["ushort"] * 5 + clp["vmcnt0"] * 2, clp["insts"])
                        best = lp if score > cscore else clp
                        clusters[ci] = (min(cs, s_pc), max(ce, e_pc), best)
                        merged = True
                        break
                if not merged:
                    clusters.append((s_pc, e_pc, lp))
            for _, _, lp in clusters:
                prio = 0 if lp["kind"] == "WEIGHT_STREAM_DOT8" else (1 if lp["kind"] == "WEIGHT_STREAM_DOT4" else 2)
                if prio == 2 and (lp["x4_nt"] + lp["x4_cached"] == 0 and lp["narrow"] < 3):
                    continue
                loop_entries.append((prio, fn_name, lp))
    if not deep:
        loop_entries.sort(key=lambda x: (x[0], -(x[2]["x4_nt"] + x[2]["x4_cached"] + x[2]["vmcnt0"]), x[1]))
        loop_entries = loop_entries[:20]
    for _, fn_name, lp in loop_entries:
        diag_s = ", ".join(lp["diagnosis"]) if lp["diagnosis"] else "OK"
        lines.append(
            f"| `{fn_name}` | `{lp['pc_start']}..{lp['pc_end']}` | `{lp['kind']}` | {lp['insts']} | "
            f"{lp['x4_nt']}/{lp['x4_cached']} | {lp['narrow']} ({lp['ushort']}) | {lp['vmcnt0']} | "
            f"**{lp['x4_per_vmcnt0']:.1f}** | {lp['dot4']}/{lp['dot8']} | {lp['qtr_alu']} | {diag_s} |"
        )
    if not loop_entries:
        lines.append("| *(no inner loops matched)* | - | - | - | - | - | - | - | - | - | - |")
    lines.append("")
    lines.append("## 2B. Per-Barrier Spin-Wait & Workgroup Imbalance Forensics (Every `tile_flag_sync`)")
    lines.append("| # | Barrier After Phase | Barrier Wait ms | Phase Total ms | Net Compute ms | Imbalance % | Net GB/s | Diagnosis |")
    lines.append("|---:|:---|---:|---:|---:|---:|---:|:---|")
    bf_list = report.get("barrier_forensics", [])
    n_bf = len(bf_list) if deep else min(12, len(bf_list))
    for idx, b in enumerate(bf_list[:n_bf], 1):
        lines.append(
            f"| {idx} | `{b['phase']}` | **{b['bar_wait_ms']:.3f}** | {b['phase_total_ms']:.3f} | "
            f"{b['net_compute_ms']:.3f} | **{b['imbalance_pct']:.1f}%** | {b['net_gbps']:.0f} | `{b['diagnosis']}` |"
        )
    lines.append("")
    n_f = len(report["findings"]) if deep else min(20, len(report["findings"]))
    lines.append(f"## 3. Recursive Bottleneck Findings ({n_f} of {len(report['findings'])} Total, Ranked by Recoverable Impact)")
    for f in report["findings"][:n_f]:
        lines.append(
            f"- **`{f['id']}` [{f['severity']}] `{f['category']}` on `{f['phase']}` (~`{f['impact_ms']:.2f} ms`):** {f['evidence']}\n"
            f"  - *Where:* `{f['source']}`\n"
            f"  - *Surgery:* {f['fix']}"
        )
    lines.append("")
    n_p = len(report["phases"]) if deep else 15
    lines.append(f"## 4. Measured Sub-Phase Table ({'All' if deep else 'Top 15'} Phases Across All 81 Launches)")
    lines.append("| # | Phase | Step ms | Roofline | Wasted ms | Bytes MB | GB/s | HBM% | Tags |")
    lines.append("|---:|:---|---:|---:|---:|---:|---:|---:|:---|")
    for idx, p in enumerate(report["phases"][:n_p], 1):
        tags = ", ".join(p["tags"]) if p["tags"] else "-"
        lines.append(
            f"| {idx} | `{p['phase']}` | {p['step_ms']:.2f} | {p['roofline_ms']:.2f} | **{p['wasted_ms']:.2f}** | "
            f"{p['bytes_mb']:.1f} | {p['achieved_gbps']:.0f} | {p['hbm_eff_pct']:.1f}% | {tags} |"
        )
    lines.append("")
    lines.append("## 5. Per-Rank Totals & Hardware Health")
    for r, tot in sorted(report["per_rank_totals_ms"].items()):
        lines.append(
            f"- **GPU {r}:** span=`{tot['span_ms']:.2f} ms` (GDN=`{tot['gdn_ms']:.2f}`, GQA=`{tot['gqa_ms']:.2f}`, "
            f"MoE=`{tot['moe_ms']:.2f}`, Head=`{tot['head_ms']:.2f}`, AQL=`{tot['aql_ms']:.2f}`) | "
            f"bar_wait=`{tot['bar_wait_ms']:.2f} ms`, pcie_wait=`{tot['pcie_wait_ms']:.2f} ms`"
        )
    if report["gpu_health"].get("after"):
        for g in report["gpu_health"]["after"]:
            lines.append(
                f"- `{g.get('card')}`: power=`{g.get('power_w', '?')} W`, TMem=`{g.get('temp_mem_c', '?')} C`, "
                f"mclk=`{g.get('mclk', '?')}`, sclk=`{g.get('sclk', '?')}`, ras=`{g.get('ras_umc', '0')}`"
            )
    if deep and mu.get("per_layer_mean"):
        lines.append("")
        lines.append("## 6. Per-Layer MoE Unique Experts `U` (Layers 0..39)")
        lines.append("`" + ", ".join(f"L{i}:{u}" for i, u in enumerate(mu["per_layer_mean"])) + "`")
    return "\n".join(lines) + "\n"


def cmd_run(args: argparse.Namespace) -> int:
    model = args.model or find_default_model()
    if not model:
        print("ERROR: No model specified and none found automatically. Pass --model <model-path>.", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "xray_raw.jsonl"
    json_path = out_dir / "xray.json"
    brief_path = out_dir / "xray_brief.md"
    deep_path = out_dir / "xray_deep.md"

    env = os.environ.copy()
    env["VJ_ALLOW_GPU"] = "1"
    env["VEGAJET_DENSE_W4"] = "0" if args.no_dense_w4 else "1"
    env["VEGAJET_FR_SPEC_ROWS"] = str(args.fr_spec_rows)
    env["VEGAJET_HSACO_DIR"] = str(args.hsaco_dir)
    env["VJ_XRAY_JSON"] = str(raw_path)
    if args.mtp_k is not None:
        env["VEGAJET_MTP_K"] = str(args.mtp_k)
    for kv in args.env or []:
        if "=" in kv:
            k, v = kv.split("=", 1)
            env[k] = v

    cmd = [
        str(args.bin),
        "run",
        "--universal",
        "--model",
        model,
        "--tp",
        str(args.tp),
        "--prompt",
        args.prompt,
        "-n",
        str(args.n),
    ]
    if not args.no_rig_queue and DEFAULT_RIG_QUEUE.exists():
        cmd = [str(DEFAULT_RIG_QUEUE), "--rig", "--"] + cmd

    health_before = sample_gpu_health()
    print(f"[vj_xray] Running: {' '.join(cmd)}", file=sys.stderr)
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
    health_after = sample_gpu_health()
    (out_dir / "run_stdout.txt").write_text(proc.stdout)
    (out_dir / "run_stderr.txt").write_text(proc.stderr)
    if proc.returncode != 0:
        print(f"[vj_xray] Run FAILED (rc={proc.returncode}). Stderr tail:\n{proc.stderr[-1500:]}", file=sys.stderr)
        return proc.returncode

    report = analyze_trace(
        raw_path, Path(args.hsaco_dir), Path(args.gate_bin), Path(args.objdump_bin),
        args.card_bw, health_before, health_after
    )
    json_path.write_text(json.dumps(report, indent=2))
    brief = render_brief(report, deep=False)
    deep_txt = render_brief(report, deep=True)
    brief_path.write_text(brief)
    deep_path.write_text(deep_txt)
    print(brief)
    print(f"[vj_xray] Saved {json_path}, {brief_path}, and {deep_path} ({len(report['findings'])} findings)", file=sys.stderr)
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    report = analyze_trace(
        Path(args.raw), Path(args.hsaco_dir), Path(args.gate_bin), Path(args.objdump_bin), args.card_bw
    )
    brief = render_brief(report, deep=args.deep)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2))
    if args.out_brief:
        Path(args.out_brief).write_text(brief)
    print(brief)
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    a = json.loads(Path(args.before).read_text())
    b = json.loads(Path(args.after).read_text())
    sa, sb = a["summary"], b["summary"]

    toks_a, toks_b = a.get("tokens", []), b.get("tokens", [])
    n_cmp = min(len(toks_a), len(toks_b))
    mismatch = next((i for i in range(n_cmp) if toks_a[i] != toks_b[i]), None)
    if mismatch is None and len(toks_a) == len(toks_b) and n_cmp > 0:
        parity_str = f"EXACT MATCH ({n_cmp}/{n_cmp} tokens)"
    elif n_cmp == 0:
        parity_str = "NO TOKENS RECORDED"
    else:
        parity_str = f"DRIFT at token {mismatch} (len {len(toks_a)} vs {len(toks_b)})"

    lines = [
        "# VegaJet X-Ray v2 Diff (Before vs After)",
        "",
        f"- **Token Parity:** `{parity_str}`",
        f"- **Throughput:** `{sa['tok_s']:.2f}` → **`{sb['tok_s']:.2f} tok/s`** (`{sb['tok_s'] - sa['tok_s']:+.2f} tok/s`, `{(sb['tok_s'] / sa['tok_s'] - 1) * 100 if sa['tok_s'] else 0:+.1f}%`)",
        f"- **Step Wall:** `{sa['wall_step_ms']:.2f}` → **`{sb['wall_step_ms']:.2f} ms`** (`{sb['wall_step_ms'] - sa['wall_step_ms']:+.2f} ms`)",
        f"- **GPU Verify:** `{sa['gpu_verify_ms']:.2f}` → **`{sb['gpu_verify_ms']:.2f} ms`** (`{sb['gpu_verify_ms'] - sa['gpu_verify_ms']:+.2f} ms`)",
        f"- **Barrier Wait:** `{sa.get('bar_wait_ms', 0):.2f}` → **`{sb.get('bar_wait_ms', 0):.2f} ms`** (`{sb.get('bar_wait_ms', 0) - sa.get('bar_wait_ms', 0):+.2f} ms`)",
        f"- **PCIe Peer Wait:** `{sa.get('pcie_wait_ms', 0):.2f}` → **`{sb.get('pcie_wait_ms', 0):.2f} ms`** (`{sb.get('pcie_wait_ms', 0) - sa.get('pcie_wait_ms', 0):+.2f} ms`)",
        f"- **HBM2 Efficiency:** `{sa['hbm2_eff_pct']:.1f}%` (`{sa['achieved_hbm2_gbps']:.1f} GB/s`) → **`{sb['hbm2_eff_pct']:.1f}%` (`{sb['achieved_hbm2_gbps']:.1f} GB/s`)**",
        "",
        "## Per-Phase Delta (Sorted by |Δ ms|)",
        "| Phase | Before ms | After ms | Δ ms | Before GB/s | After GB/s |",
        "|:---|---:|---:|---:|---:|---:|",
    ]
    pa = {p["phase"]: p for p in a["phases"]}
    pb = {p["phase"]: p for p in b["phases"]}
    all_p = sorted(set(pa) | set(pb), key=lambda k: abs(pb.get(k, {}).get("step_ms", 0.0) - pa.get(k, {}).get("step_ms", 0.0)), reverse=True)
    for k in all_p[:18]:
        ma = pa.get(k, {}).get("step_ms", 0.0)
        mb = pb.get(k, {}).get("step_ms", 0.0)
        ga = pa.get(k, {}).get("achieved_gbps", 0.0)
        gb = pb.get(k, {}).get("achieved_gbps", 0.0)
        d = mb - ma
        if abs(d) < 0.005:
            continue
        lines.append(f"| `{k}` | {ma:.3f} | {mb:.3f} | **{d:+.3f}** | {ga:.0f} | {gb:.0f} |")
    out = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).write_text(out)
    print(out)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="VegaJet Decode HBM2 Roofline, gfx906 ISA & Recursive Bottleneck X-Ray (v2)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run live query on GPU and produce X-Ray v2 reports")
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--tp", type=int, default=3)
    p_run.add_argument("-n", type=int, default=64)
    p_run.add_argument("--prompt", default=DEFAULT_PROMPT)
    p_run.add_argument("--mtp-k", type=int, default=1)
    p_run.add_argument("--fr-spec-rows", type=int, default=32768)
    p_run.add_argument("--no-dense-w4", action="store_true")
    p_run.add_argument("--env", action="append")
    p_run.add_argument("--out-dir", required=True)
    p_run.add_argument("--bin", default=str(DEFAULT_BIN))
    p_run.add_argument("--hsaco-dir", default=str(DEFAULT_HSACO_DIR))
    p_run.add_argument("--gate-bin", default=str(DEFAULT_GATE_BIN))
    p_run.add_argument("--objdump-bin", default=str(DEFAULT_OBJDUMP))
    p_run.add_argument("--card-bw", type=float, nargs="+", default=DEFAULT_CARD_BW_GBPS)
    p_run.add_argument("--no-rig-queue", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_an = sub.add_parser("analyze", help="Analyze an existing xray_raw.jsonl")
    p_an.add_argument("raw")
    p_an.add_argument("--deep", action="store_true")
    p_an.add_argument("--out-json", default=None)
    p_an.add_argument("--out-brief", default=None)
    p_an.add_argument("--hsaco-dir", default=str(DEFAULT_HSACO_DIR))
    p_an.add_argument("--gate-bin", default=str(DEFAULT_GATE_BIN))
    p_an.add_argument("--objdump-bin", default=str(DEFAULT_OBJDUMP))
    p_an.add_argument("--card-bw", type=float, nargs="+", default=DEFAULT_CARD_BW_GBPS)
    p_an.set_defaults(func=cmd_analyze)

    p_df = sub.add_parser("diff", help="Diff two xray.json reports")
    p_df.add_argument("before")
    p_df.add_argument("after")
    p_df.add_argument("--out", default=None)
    p_df.set_defaults(func=cmd_diff)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
