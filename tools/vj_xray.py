#!/usr/bin/env python3
"""Decode trace analyzer and gfx906 ISA forensic report (v4).

run captures through gpuq; analyze and diff operate offline. Byte volumes are
estimates only when the producer supplies the dimensions and encoding.
"""

from __future__ import annotations

import argparse
import json
import math
from functools import lru_cache
import os
import re
import shutil
import statistics
import time
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BUILD = Path(os.environ.get('VJ_ISA_BUILD', REPO_ROOT / 'build'))
DEFAULT_BIN = DEFAULT_BUILD / 'vegajet'
DEFAULT_HSACO_DIR = DEFAULT_BUILD / 'hsaco'
DEFAULT_GATE_BIN = DEFAULT_BUILD / 'vj_hsaco_gate'

def find_default_objdump() -> Path:
    if os.environ.get("LLVM_OBJDUMP"):
        return Path(os.environ["LLVM_OBJDUMP"])
    cache = DEFAULT_BUILD / 'CMakeCache.txt'
    if cache.is_file():
        for line in cache.read_text(errors='ignore').splitlines():
            if line.startswith('VEGAJET_LLVM_OBJDUMP:'):
                path = Path(line.partition('=')[2])
                if path.is_file():
                    return path
    fallback = shutil.which('llvm-objdump-18') or shutil.which('llvm-objdump')
    if fallback:
        return Path(fallback)
    rocm = os.environ.get('VEGAJET_ROCM_PATH') or os.environ.get('ROCM_PATH')
    if rocm:
        path = Path(rocm) / 'llvm/bin/llvm-objdump'
        if path.is_file():
            return path
    return Path('llvm-objdump')


DEFAULT_OBJDUMP = find_default_objdump()
DEFAULT_RIG_QUEUE = REPO_ROOT / "tools" / "rig_queue.sh"
DEFAULT_PROMPT = (
    "Write a concise C++20 implementation of longest_increasing_subsequence "
    "using std::lower_bound with O(n log n) time complexity."
)
DEFAULT_CARD_BW_GBPS: list[float] = []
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
    return os.environ.get("VEGAJET_MODEL")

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
    objdump = shutil.which(str(objdump_bin))
    if not hsaco_path.is_file() or objdump is None:
        return {}
    try:
        out = subprocess.check_output(
            [objdump, "-d", "--mcpu=gfx906", str(hsaco_path)],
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


def inspect_hsaco(hsaco_path: Path, gate_bin: Path, objdump_bin: Path, disassemble: bool = True) -> dict[str, Any]:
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
    readobj_name = objdump_bin.name.replace('objdump', 'readobj')
    readobj = shutil.which(os.environ.get('LLVM_READOBJ', str(objdump_bin.with_name(readobj_name))))
    if readobj and readobj_name != objdump_bin.name:
        from hsaco_audit import metadata
        try:
            notes = subprocess.check_output([readobj, '--notes', str(hsaco_path)], text=True, stderr=subprocess.DEVNULL)
            for row in metadata(notes):
                res['kernels'].setdefault(row['name'], {}).update(vgpr_count=row['vgpr_count'])
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    if disassemble:
        res["isa"] = disassemble_isa_profile(hsaco_path, objdump_bin)
    return res


def bpw_bytes(rows: int, cols: int, w4: bool) -> int:
    # Split values/scales: 32 weights plus one FP16 scale per block.
    return rows * ((cols + 31) // 32) * (18 if w4 else 34)


def compute_phase_bytes_total(meta, rank_idx, M, U_mean):
    """Estimate streamed weight bytes per step, not total traffic or physical HBM reads."""
    rank = {r['rank']: r for r in meta.get('ranks', [])}.get(rank_idx, {})
    out = {}
    dense = meta.get('dense_w4')
    d = meta.get('d')
    n_gdn, n_gqa, n_moe = (meta.get(k) for k in ('n_gdn', 'n_gqa', 'n_moe'))
    hc, hc_rank = meta.get('hc'), meta.get('hc_rank')
    if type(dense) is bool and d:
        if hc and hc_rank:
            down = bpw_bytes(hc_rank + hc, hc * d, dense)
            up = bpw_bytes(hc * d, hc_rank, dense)
            for group, count in (('gdn', n_gdn), ('gqa', n_gqa), ('head', 1)):
                if count:
                    prefixes = ('hc_attn_', 'hc_ffn_') if group != 'head' else ('hc_',)
                    for prefix in prefixes:
                        out[f'{group}.{prefix}down'] = (count * down, True)
                        out[f'{group}.{prefix}up'] = (count * up, True)
        qh, kvh, hd = rank.get('q_heads'), rank.get('kv_heads'), meta.get('head_dim')
        if n_gqa and qh and kvh is not None and hd and meta.get('gated_q') is not None:
            q_rows = qh * hd * (2 if meta['gated_q'] else 1)
            out['gqa.qkv'] = (n_gqa * bpw_bytes(q_rows + 2 * kvh * hd, d, dense), False)
            out['gqa.o_proj'] = (n_gqa * bpw_bytes(d, qh * hd, dense), False)
        nk, nv, dk, dv = rank.get('nk'), rank.get('nv'), meta.get('dk'), meta.get('dv')
        if n_gdn and nk and nv and dk and dv:
            out['gdn.qkvz_conv_ba'] = (n_gdn * bpw_bytes(2 * (nk * dk + nv * dv + nv), d, dense), False)
            out['gdn.ssm_out'] = (n_gdn * bpw_bytes(d, nv * dv, dense), False)
        if vocab := rank.get('vocab_local'):
            out['head.lm_gemv'] = (bpw_bytes(vocab, d, dense), False)
    ff = rank.get('ff_local')
    # The current producer reports prof_moe_layer for the Q4-dot8 straight
    # descriptor. IQ/other fallback paths do not populate this profiled phase.
    layer = meta.get('prof_moe_layer')
    expert_w4 = meta.get('expert_w4', layer is not None and layer >= 0)
    if n_moe and d and ff and U_mean is not None and expert_w4 is True:
        out['moe.p23_topk_gu'] = (n_moe * U_mean * 2 * bpw_bytes(ff, d, True), False)
        if type(dense) is bool and meta.get('sh_ff') is not None:
            out['moe.p4_down'] = (n_moe * (U_mean * bpw_bytes(d, ff, True)
                                         + bpw_bytes(d, meta['sh_ff'], dense)), False)
    return out


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{name} must be a finite nonnegative number')
    return value


def validate_tokens(tokens, count=None):
    if tokens is not None and (not isinstance(tokens, list) or any(type(t) is not int or t < 0 for t in tokens)):
        raise ValueError('invalid token IDs')
    if count is not None and (type(count) is not int or count < 0 or (tokens is not None and len(tokens) != count)):
        raise ValueError('completion token count does not match the trace')


def _check_report(report):
    if (not isinstance(report, dict) or report.get('schema') != 'vegajet.xray.decode.v4'
            or not isinstance(report.get('summary'), dict) or not isinstance(report.get('phases'), list)):
        raise ValueError('invalid report: a v4 summary and phase list are required')
    summary = report['summary']
    for key in ('wall_step_ms', 'gpu_verify_ms'):
        if key not in summary:
            raise ValueError(f'missing {key}')
    if (summary['wall_step_ms'] is not None and summary['gpu_verify_ms'] is not None
            and _number(summary['gpu_verify_ms'], 'GPU verify') > _number(summary['wall_step_ms'], 'wall') + .001):
        raise ValueError('GPU verify exceeds step wall time')
    seen = set()
    for p in report['phases']:
        if (not isinstance(p, dict) or not isinstance(p.get('phase'), str) or p['phase'] in seen
                or not isinstance(p.get('per_rank'), list)):
            raise ValueError('invalid or duplicate report phase')
        seen.add(p['phase'])
        for key in ('step_ms', 'bytes_mb', 'achieved_gbps', 'roofline_ms', 'hbm_eff_pct', 'peer_wait_ms'):
            if p.get(key) is not None:
                _number(p[key], f"{p['phase']}.{key}")
        if p.get('peer_wait_ms') is not None and (p.get('step_ms') is None or _number(p['peer_wait_ms'], 'peer wait') > p['step_ms'] + .001):
            raise ValueError('peer wait exceeds enclosing phase')
        ranks = set()
        for rank in p['per_rank']:
            if (not isinstance(rank, dict) or type(rank.get('rank')) is not int or rank['rank'] < 0
                    or rank['rank'] in ranks):
                raise ValueError('invalid or duplicate per-rank phase')
            ranks.add(rank['rank'])
            for key in ('time_us', 'bar_wait_us', 'peer_wait_us', 'bytes', 'achieved_gbps', 'roofline_ms', 'hbm_eff_pct'):
                if rank.get(key) is not None:
                    _number(rank[key], key)
            for key in ('peer_wait_us', 'bar_wait_us'):
                if rank.get(key) is not None and (rank.get('time_us') is None or rank[key] > rank['time_us'] + .11):
                    raise ValueError(f'{key} exceeds enclosing phase')
            size, duration, bandwidth = (rank.get(k) for k in ('bytes', 'time_us', 'achieved_gbps'))
            if bandwidth is not None and (size is None or not duration or
                                          abs(bandwidth - size / (duration * 1000)) > .00051):
                raise ValueError('rank bandwidth is inconsistent with its own bytes and duration')
        slow = max((r for r in p['per_rank'] if r.get('time_us') is not None),
                   key=lambda r: r['time_us'], default=None)
        overview = {'step_ms': round(slow['time_us'] / 1000, 3) if slow else None,
                    'bytes_mb': round(slow['bytes'] / 1e6, 3) if slow and slow.get('bytes') is not None else None,
                    'achieved_gbps': slow.get('achieved_gbps') if slow else None}
        if any(p.get(key) != value for key, value in overview.items()):
            raise ValueError('phase overview disagrees with its slowest observed rank')
    for key, value in summary.items():
        if key == 'host_ms':
            if not isinstance(value, dict):
                raise ValueError('invalid host timing map')
            for field, ms in value.items():
                if ms is not None:
                    _number(ms, field)
        elif key.endswith('_ms') or key in ('tok_s', 'median_M'):
            if value is not None:
                _number(value, key)


def analyze_trace(raw_path, hsaco_dir, gate_bin, objdump_bin, card_bw, health_before=None, health_after=None,
                  *, shape_data=False):
    objects = [json.loads(line) for line in raw_path.read_text().splitlines() if line.strip()]
    if any(not isinstance(obj, dict) or obj.get('type') not in ('meta', 'step', 'm1', 'm1_bytes', 'm1_shape', 'summary')
           for obj in objects):
        raise ValueError('invalid trace record')
    metas = [x for x in objects if x['type'] == 'meta']
    steps = [x for x in objects if x['type'] == 'step']
    m1_records = [x for x in objects if x['type'] == 'm1']
    shape_records = [x for x in objects if x['type'] == 'm1_shape']
    m1 = raw_m1_summary(m1_records)
    byte_model = m1_byte_model([x for x in objects if x['type'] == 'm1_bytes'])
    summaries = [x for x in objects if x['type'] == 'summary']
    if len(metas) != 1 or len(summaries) > 1 or not (steps or summaries):
        raise ValueError('trace needs one meta and either a step or a completed summary')
    if objects[0]['type'] != 'meta' or (summaries and objects[-1]['type'] != 'summary'):
        raise ValueError('trace metadata or summary is out of order')
    meta = metas[0]
    tp = meta.get('tp')
    if type(tp) is not int or tp < 1:
        raise ValueError('invalid tp')
    raw_summary = summaries[0] if summaries else {}
    validate_tokens(raw_summary.get('tokens'), raw_summary.get('completion_tokens'))
    if not steps and not m1 and (raw_summary.get('tokens') is None or raw_summary.get('completion_tokens') is None):
        raise ValueError('summary-only trace requires completion tokens and exact token IDs')
    if not isinstance(meta.get('ranks', []), list):
        raise ValueError('invalid shard metadata')
    seen_meta = set()
    for r in meta.get('ranks', []):
        if not isinstance(r, dict) or type(r.get('rank')) is not int or not 0 <= r['rank'] < tp or r['rank'] in seen_meta:
            raise ValueError('invalid or duplicate shard metadata rank')
        seen_meta.add(r['rank'])
        for k in ('ff_local', 'q_heads', 'kv_heads', 'nk', 'nv', 'vocab_local'):
            if k in r and r[k] is not None and (type(r[k]) is not int or r[k] < 0):
                raise ValueError(f'invalid rank dimension {k}')
    for k in ('d', 'hc', 'hc_rank', 'n_gdn', 'n_gqa', 'n_moe', 'head_dim', 'dk', 'dv', 'sh_ff'):
        if k in meta and meta[k] is not None and (type(meta[k]) is not int or meta[k] < 0):
            raise ValueError(f'invalid dimension {k}')
    for k in ('dense_w4', 'expert_w4'):
        if k in meta and meta[k] is not None and type(meta[k]) is not bool:
            raise ValueError(f'invalid encoding flag {k}')
    if meta.get('prof_moe_layer') is not None and type(meta['prof_moe_layer']) is not int:
        raise ValueError('invalid profiled MoE layer')
    straight_obj = meta.get('m1_straight_hsaco')
    if straight_obj is not None and straight_obj not in ('vj_vm_straight.hsaco', 'vj_vm_straight_w4.hsaco',
                                                         'vj_vm_straight_prof.hsaco'):
        raise ValueError('invalid M=1 straight code object')
    if card_bw and (len(card_bw) != tp or any(_number(x, 'card bandwidth') <= 0 for x in card_bw)):
        raise ValueError('provide one positive bandwidth per rank')
    groups = {'gdn': ['hc_attn_norm','hc_attn_down','hc_attn_up','qkvz_conv_ba','delta_gnorm','ssm_out','ar_hcpost','hc_ffn_norm','hc_ffn_down','hc_ffn_up'], 'gqa': ['hc_attn_norm','hc_attn_down','hc_attn_up','qkv','qknorm_kv','flash_gnorm','o_proj','ar_hcpost','hc_ffn_norm','hc_ffn_down','hc_ffn_up'], 'moe': ['p1_rtr_sh','p23_topk_gu','p4_down','p5_ar_hcpost'], 'head': ['hc_norm','hc_down','hc_up','lm_gemv','argmax']}
    for s in steps:
        if type(s.get('M')) is not int or s['M'] < 1:
            raise ValueError('invalid step width M')
        if _number(s.get('gpu_us'), 'gpu_us') > _number(s.get('wall_us'), 'wall_us') + .11:
            raise ValueError('GPU time exceeds enclosing step wall time')
        if not isinstance(s.get('ranks', []), list):
            raise ValueError('invalid step rank array')
        seen = set()
        for r in s.get('ranks', []):
            if not isinstance(r, dict) or not isinstance(r.get('bar_phases', {}), dict):
                raise ValueError('invalid step rank or barrier map')
            idx = r.get('rank')
            if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < tp or idx in seen:
                raise ValueError('invalid or duplicate rank')
            seen.add(idx)
            for k in ('gpu_span_us','aql_gap_sum_us','bar_wait_sum_us','pcie_wait_sum_us'):
                if k in r: _number(r[k], k)
            for g, keys in groups.items():
                values = r.get(g, {})
                if not isinstance(values, dict):
                    raise ValueError(f'{g} must be a phase map')
                for k, v in values.items():
                    _number(v, f'{g}.{k}')
                waits = [values[key] for key in ('ar_wait', 'peer_wait') if key in values]
                enclosing = values.get('p5_ar_hcpost' if g == 'moe' else 'ar_hcpost')
                if any(enclosing is None or wait > enclosing + .11 for wait in waits):
                    raise ValueError(f'{g} peer wait exceeds enclosing phase')
                if 'total' in values:
                    phase_times = [values[k] for k in keys if k in values]
                    tolerance = .05 * (len(phase_times) + 1) + .001  # each printed duration rounded to 0.1 us
                    if sum(phase_times) > values['total'] + tolerance or values.get('bar_wait', 0) > values['total'] + .11:
                        raise ValueError(f'{g} phase partition or barrier exceeds enclosing group')
                for k in keys:
                    b = r.get('bar_phases', {}).get(f'{g}.{k}')
                    if b is not None and (k not in values or _number(b, 'bar wait') > values[k] + .11):
                        raise ValueError(f'{g}.{k} barrier wait exceeds enclosing phase')
            if 'gpu_span_us' in r and r['gpu_span_us'] > s['gpu_us'] + .11:
                raise ValueError('gpu span exceeds enclosing gpu time')
            totals = [r.get(g, {}).get('total') for g in groups]
            if all(x is not None for x in totals) and 'gpu_span_us' in r and 'aql_gap_sum_us' in r and sum(totals) + r['aql_gap_sum_us'] > r['gpu_span_us'] + .5:
                raise ValueError('group totals and gaps exceed gpu span')
    warm = steps[1:] if len(steps) >= 4 else steps
    med = lambda xs: statistics.median(xs) if xs else None
    def metric(key):
        vals = [s[key] for s in warm if key in s and s[key] is not None]
        for x in vals: _number(x, key)
        return statistics.median(vals) / 1000 if vals and len(vals) == len(warm) else None
    def rd(x, n=3):
        return round(x, n) if x is not None else None
    M = med([s['M'] for s in warm]); rank_records = {r: [next((x for x in s.get('ranks', []) if x.get('rank') == r), None) for s in warm] for r in range(tp)}
    u = {}
    for r, records in rank_records.items():
        vals = [x for rec in records if rec for x in rec.get('moe_u', [])]
        for x in vals: _number(x, 'moe_u')
        u[r] = statistics.mean(vals) if vals else None
    rank_bytes = {r: compute_phase_bytes_total(meta, r, M, u[r]) for r in range(tp)}
    per_rank = {}; phases = []
    for r, records in rank_records.items():
        def rmed(key):
            vals = [x[key] for x in records if x is not None and key in x]
            return med(vals) if vals and len(vals) == len(records) else None
        span = rmed('gpu_span_us'); aql = rmed('aql_gap_sum_us')
        residuals = []
        for x in records:
            if x and all('total' in x.get(g, {}) for g in groups) and 'gpu_span_us' in x and 'aql_gap_sum_us' in x:
                residuals.append(max(0, x['gpu_span_us'] - x['aql_gap_sum_us'] - sum(x[g]['total'] for g in groups)))
        def avg_field(key):
            v = rmed(key)
            return v / 1000 if v is not None else None
        per_rank[str(r)] = {
            'span_ms': rd(span / 1000 if span is not None else None),
            'aql_ms': rd(aql / 1000 if aql is not None else None),
            'aql_gap_count': rmed('aql_gap_cnt'),
            'bar_wait_ms': rd(avg_field('bar_wait_sum_us')),
            'pcie_wait_ms': rd(avg_field('pcie_wait_sum_us')),
            'inside_span_residual_ms': rd(statistics.median(residuals) / 1000
                                         if residuals and len(residuals) == len(records) else None),
        }
        for g in groups:
            vals = [x[g]['total'] for x in records if x and 'total' in x.get(g, {})]
            per_rank[str(r)][f'{g}_ms'] = rd(statistics.median(vals) / 1000) if vals and len(vals) == len(records) else None
    for g, keys in groups.items():
        for k in keys:
            pid = f'{g}.{k}'; rr = []
            for r, records in rank_records.items():
                vals = [x[g][k] for x in records if x and k in x.get(g, {})]
                t = rd(med(vals), 1) if len(vals) == len(records) else None
                size = rd(rank_bytes[r].get(pid, (None, False))[0], 1) if t else None
                bw = size / (t * 1000) if size is not None and t else None
                roof = size / (card_bw[r] * 1e6) if size is not None and card_bw else None
                bars = [x.get('bar_phases', {}).get(pid) for x in records if x]
                bars = [v for v in bars if v is not None]
                waits = [x.get(g, {}).get('peer_wait', x.get(g, {}).get('ar_wait'))
                         for x in records if x] if k in ('ar_hcpost', 'p5_ar_hcpost') else []
                waits = [v for v in waits if v is not None]
                rr.append({'rank': r, 'time_us': rd(t, 1), 'bar_wait_us': rd(med(bars), 1) if len(bars)==len(records) else None, 'peer_wait_us': rd(med(waits), 1) if len(waits)==len(records) else None, 'bytes': rd(size, 1), 'achieved_gbps': rd(bw, 3), 'roofline_ms': rd(roof), 'hbm_eff_pct': rd(bw/card_bw[r]*100, 1) if bw is not None and card_bw else None})
            valid = [x for x in rr if x['time_us'] is not None]
            slow = max(valid, key=lambda x:x['time_us']) if valid else None
            src, kernel = PHASE_SOURCES.get(pid, ('', ''))
            phases.append({'phase':pid, 'per_rank':rr, 'rank_us':[x['time_us'] for x in rr], 'step_ms': rd(slow['time_us']/1000) if slow else None, 'bytes_mb':rd(slow['bytes']/1e6, 3) if slow and slow['bytes'] is not None else None, 'achieved_gbps':slow['achieved_gbps'] if slow else None, 'roofline_ms':slow['roofline_ms'] if slow else None, 'hbm_eff_pct':slow['hbm_eff_pct'] if slow else None, 'source':src, 'kernel':kernel})
    gpu = metric('gpu_us'); wall = metric('wall_us')
    # Differences are taken per sample/rank, not from independently selected maxima.
    outside = []
    for s in warm:
        ranks = s.get('ranks', [])
        spans = [r['gpu_span_us'] for r in ranks if 'gpu_span_us' in r]
        if len(spans) == tp:
            outside.append(max(0, s['gpu_us'] - max(spans)) / 1000)
    residuals = [x['inside_span_residual_ms'] for x in per_rank.values() if x['inside_span_residual_ms'] is not None]
    if not steps and m1:  # raw M=1 decode: the step records are the m1 records
        wall, gpu, M = m1['wall_ms'], m1['gpu_ms'], 1
    summary = {
        'wall_step_ms': wall, 'gpu_verify_ms': gpu, 'median_M': M, 'steps_warm': len(warm) or (m1 or {}).get('steps_warm', 0),
        'inside_span_residual_ms': rd(max(residuals)) if len(residuals) == tp else None,
        'outside_span_unassigned_ms': rd(med(outside)) if len(outside) == len(warm) else None,
        'l0_bytecode_ms': None, 'card_bw_gbps': card_bw or None,
        'completion_tokens': raw_summary.get('completion_tokens'),
    }
    for key in ('tok_s', 'decode_ms', 'prefill_ms'):
        val = raw_summary.get(key)
        summary[key] = _number(val, key) if val is not None else None
    summary['host_ms'] = {key: rd(metric(key)) for key in
                          ('mtp_us', 'emb_us', 'upload_us', 'download_us', 'rollback_us', 'other_host_us')}
    summary['raw_m1'] = m1
    if m1 and byte_model and len(byte_model) != tp:
        raise ValueError('byte model must cover every rank')
    for key in ('tok_s',):
        if summary[key] is not None: _number(summary[key], key)
    dense = meta.get('dense_w4'); prod = hsaco_dir / ('vj_vm_verify_straight_w4.hsaco' if dense else 'vj_vm_verify_straight.hsaco')
    prof = hsaco_dir / ('vj_vm_verify_straight_w4_prof.hsaco' if dense else 'vj_vm_verify_straight_prof.hsaco')
    hi = inspect_hsaco(prod, gate_bin, objdump_bin) if dense is not None else {'kernels':{}, 'isa':{}}
    report = {
        'schema': 'vegajet.xray.decode.v4', 'meta': meta, 'summary': summary,
        'per_rank_totals_ms': per_rank, 'phases': phases,
        'hsaco': {'production': hi, 'profiling': inspect_hsaco(prof, gate_bin, objdump_bin) if dense is not None else {}},
        'gpu_health': {'before': health_before or [], 'after': health_after or []},
        'tokens': raw_summary.get('tokens'),
        'moe_unique_experts': {str(rank): rd(val, 2) for rank, val in u.items()},
    }
    _check_report(report)
    bw = rank_bandwidths(byte_model, card_bw, tp) if m1 or shape_records else []
    if m1:
        saw_straight = any(r.get('opcode') == 0 and isinstance(r.get('kernel'), str)
                           and r['kernel'].endswith('_straight') for r in shape_records)
        limits = m1_kernel_limits(hsaco_dir, objdump_bin, straight_obj if saw_straight else None)
        report['raw_m1_roofline'] = m1_roofline(m1, byte_model, bw, limits, tp)
        report['raw_m1_kernels'] = limits
        report['sanity'] = m1_sanity(m1, report['raw_m1_roofline'])
    if shape_records or shape_data:
        from vj_xray_shapes import aggregate_shapes, decorate, exact_shapes

        rows = (exact_shapes(shape_records, m1_records, tp, bw, opcode_names())
                if shape_records else aggregate_shapes(report, byte_model, bw) if m1 else [])
        report['executed_shapes'] = decorate(rows, report.get('raw_m1_kernels', {}), gate_classes(),
                                             opcode_functions(), _target)
    report['findings'] = ranked_findings(report)
    return report


@lru_cache(maxsize=128)
def _target(source):
    if not source or ':' not in source:
        return None
    path, symbol = source.split(':', 1)
    symbol = symbol.split('(')[0].split('<')[0].strip()
    fp = REPO_ROOT / path
    if not fp.is_file() or not symbol:
        return None
    # Prefer the last declaration before the function body over a forward
    # declaration or a comment containing the same substring.
    pattern = re.compile(r'\b' + re.escape(symbol) + r'\s*(?:<[^>]*>)?\(')
    lines = fp.read_text(errors='replace').splitlines()
    for i, line in enumerate(lines):
        if pattern.search(line) and not line.lstrip().startswith(('//', '/*', '*')):
            if re.search(r'\)\s*(?:const\s*)?\{', '\n'.join(lines[i:i + 8]).split(';', 1)[0]):
                return f'{path}:{i + 1}'
    for i, line in enumerate(lines, 1):
        if pattern.search(line) and not line.lstrip().startswith('//'):
            return f'{path}:{i}'
    return None


# Raw M=1 time classes. Every class names where measured GPU time goes; vj_orchestrate ranks specs whose
# stall_tags list the class (CHECKS says what to verify before claiming the mechanism).
M1_BUCKET_TAGS = {'GridBar': ('LOW_WG_STALL', 'grid barrier wait inside the VM program'),
                  'ArTile': ('ALLREDUCE', 'AllReduce tiles (reduce work + peer wait)'),
                  'Gemv': ('GEMV_STREAM', 'in-program GEMV (Q8 + Q4 + sub4/IQ)'),
                  'RouterTopK': ('ROUTER', 'router GEMV + top-k'),
                  'Norm/HC/Q': ('HC_EPILOGUE', 'norm, hyper-connection, activation quant'),
                  'ActMul': ('MOE_FFN', 'activation multiply'), 'MoeComb': ('MOE_FFN', 'MoE expert combine')}
# "Other" opcodes (ops/kernels/vj_vm_desc.hpp prof_bucket_of == 9) by family.
OPCODE_TAGS = {'QkNormRopeKv': 'ATTN_MIXER', 'FlashDecodeGqa': 'ATTN_MIXER', 'PagedKvStore': 'ATTN_MIXER',
               'LatentAttention': 'ATTN_MIXER', 'MlaAbsorb': 'ATTN_MIXER', 'IndexerScore': 'ATTN_MIXER',
               'IndexerTopK': 'ATTN_MIXER', 'KPool': 'ATTN_MIXER', 'KPoolGate': 'ATTN_MIXER',
               'GatedDelta': 'GDN_MIXER', 'GdnConv': 'GDN_MIXER', 'GdnDelta': 'GDN_MIXER', 'GatedNorm': 'GDN_MIXER',
               'MoeGateUpF32': 'MOE_FFN', 'MoeDownF32': 'MOE_FFN', 'EngramRows': 'ENGRAM', 'EngramGate': 'ENGRAM',
               'EngramDelta': 'ENGRAM', 'PleGate': 'ENGRAM', 'PleConv': 'ENGRAM', 'GemvF32': 'GEMV_STREAM',
               'ResidualAddF32': 'HC_EPILOGUE', 'ConvertF32ToF16': 'HC_EPILOGUE', 'ReduceArgmax': 'GEMV_STREAM'}
# Standalone launch kernels (vmplan::kernel_name) outside the VM program -> class.
KIND_TAGS = {'vj_vm_moe_iq': 'LAUNCH_BOUND'}


@lru_cache(maxsize=1)
def opcode_names():
    """Opcode number -> name, read from the VM descriptor ABI header."""
    text = (REPO_ROOT / 'ops/kernels/vj_vm_desc.hpp').read_text(errors='replace')
    body = text[text.index('enum Opcode'):]
    body = body[:body.index('};')]
    return {int(v): k for k, v in re.findall(r'\b([A-Za-z][A-Za-z0-9]*)=(\d+)', body)}


def _med(values):
    return statistics.median(values) if values else None


def raw_m1_summary(records):
    """Median raw M=1 step decomposition (first step dropped when >= 4): wall = pre (host before submit) + gpu
    (submit + wait on every rank) + post; gpu = in-program buckets + outside (standalone launches + queue gaps).
    Under VJ_VM_OP_PROFILE the engine cycles steps through {plain, one serialized 'sync' step, one focus opcode
    per step}: bucket totals come from plain steps, each Other opcode from its focus steps (bucket 9 holds it
    alone), per-kernel launch times from sync steps. Sync steps never enter wall or GPU medians."""
    if not records:
        return None
    for x in records:
        for k in ('wall_us', 'pre_us', 'gpu_us', 'post_us'):
            if _number(x.get(k), k) < 0:
                raise ValueError(f'negative {k}')
        if x['pre_us'] + x['gpu_us'] > x['wall_us'] + .2:
            raise ValueError('raw M=1 host + GPU time exceeds step wall time')
        if x.get('op_ms') is not None and not isinstance(x['op_ms'], dict):
            raise ValueError('invalid op_ms')
        if x.get('kinds') is not None and not isinstance(x['kinds'], dict):
            raise ValueError('invalid kinds')
        if type(x.get('focus', 0)) is not int or x.get('focus', 0) < 0:
            raise ValueError('invalid focus opcode')
        if x.get('op_ms'):
            vals = [_number(v, 'op bucket') for v in x['op_ms'].values()]
            if any(v < 0 for v in vals):
                raise ValueError('negative op bucket time')
            if sum(vals) > x['gpu_us'] / 1000 + 0.5:
                raise ValueError(f"step {x.get('step')}: in-program buckets {sum(vals):.3f} ms exceed GPU "
                                 f"{x['gpu_us'] / 1000:.3f} ms (corrupted profile)")
    warm = records[1:] if len(records) >= 4 else records
    timed = [x for x in warm if not x.get('sync')]
    if not timed:
        raise ValueError('raw M=1 trace has no unserialized steps')
    ms = lambda key: round(_med([x[key] for x in timed]) / 1000, 3)
    out = {'steps_warm': len(timed), 'wall_ms': ms('wall_us'), 'pre_ms': ms('pre_us'), 'gpu_ms': ms('gpu_us'),
           'post_ms': ms('post_us'), 'launches': timed[-1].get('launches'), 'moe_iq_launches': timed[-1].get('moe_iq_launches'),
           'op_ms': None, 'in_program_ms': None, 'outside_program_ms': None, 'other_ops_ms': None, 'kinds_ms': None}
    plain = [x for x in timed if not x.get('focus') and x.get('op_ms')]
    if plain:
        names = sorted({k for x in plain for k in x['op_ms']})
        out['op_ms'] = {k: round(_med([_number(x['op_ms'].get(k, 0), k) for x in plain]), 3) for k in names}
        inside = [sum(_number(v, 'op') for v in x['op_ms'].values()) for x in plain]
        out['in_program_ms'] = round(_med(inside), 3)
        out['outside_program_ms'] = round(_med([max(0.0, x['gpu_us'] / 1000 - i) for x, i in zip(plain, inside)]), 3)
    focused = {}
    for x in timed:
        if x.get('focus') and x.get('op_ms'):
            focused.setdefault(x['focus'], []).append(_number(x['op_ms'].get('Other', 0), 'Other'))
    if focused:
        names = opcode_names()
        out['other_ops_ms'] = {names.get(k, f'op{k}'): round(_med(v), 3) for k, v in sorted(focused.items())}
    kinds = [x['kinds'] for x in warm if x.get('kinds')]
    if kinds:
        names = sorted({k for o in kinds for k in o})
        out['kinds_ms'] = {k: [kinds[-1].get(k, [0, 0])[0], round(_med([_number(o.get(k, [0, 0])[1], k) for o in kinds]), 3)]
                           for k in names}
    return out



# ---- raw M=1 roofline: per-bucket bytes (engine m1_bytes records), calibrated HBM bandwidth per card, kernel limits,
# root-cause tags and device-source pointers. Everything is derived from trace metadata and the repository, never
# from model names.
VM_SOURCE = 'ops/kernels/vj_universal_vm.hip'
GATE_MANIFEST = 'ops/kernels/hsaco_gates.txt'
GATE_CLASS_VGPR = {'stream': 48, 'tiled': 64}
HW_PROFILE = Path(os.environ.get('VEGAJET_HW_PROFILE') or Path.home() / '.config/vegajet/hw_profile.json')
GEMV_BUCKETS = ('GemvQ8', 'GemvQ4', 'GemvSub4/IQ')


def m1_byte_model(records):
    """{rank: {'bdf': str, 'rows': [(bucket, opcode, kernel, ops, bytes)]}} from the engine's m1_bytes records."""
    model = {}
    for rec in records:
        rank, rows = rec.get('rank'), rec.get('rows')
        if type(rank) is not int or rank < 0 or rank in model or not isinstance(rows, list):
            raise ValueError('invalid or duplicate m1_bytes rank')
        clean = []
        for row in rows:
            if (not isinstance(row, list) or len(row) != 5 or not isinstance(row[0], str) or type(row[1]) is not int
                    or not isinstance(row[2], str) or type(row[3]) is not int or type(row[4]) is not int
                    or row[3] < 0 or row[4] < 0):
                raise ValueError('invalid m1_bytes row')
            clean.append(tuple(row))
        model[rank] = {'bdf': rec.get('bdf') if isinstance(rec.get('bdf'), str) else '', 'rows': clean}
    return model


def rank_bandwidths(model, card_bw, tp):
    """Per-rank calibrated HBM GB/s: --card-bw wins, else hw_profile.json matched by the rank's BDF / unique_id."""
    if card_bw:
        return [float(x) for x in card_bw]
    try:
        gpus = json.loads(HW_PROFILE.read_text()).get('gpus', [])
    except (OSError, ValueError):
        return [None] * tp
    out = []
    for rank in range(tp):
        bdf = (model.get(rank) or {}).get('bdf', '')
        uid = ''
        try:
            uid = (Path('/sys/bus/pci/devices') / bdf / 'unique_id').read_text().strip().lower() if bdf else ''
        except OSError:
            pass
        bw = None
        for g in gpus:
            if (uid and g.get('unique_id') == uid) or (bdf and g.get('bdf') == bdf):
                for key in ('bw_hbm_gbs', 'bw_gbs'):
                    v = g.get(key)
                    if isinstance(v, (int, float)) and 0 < v <= 1600:
                        bw = float(v)
                        break
                break
        out.append(bw)
    return out


@lru_cache(maxsize=1)
def opcode_functions():
    """Opcode name -> device function, parsed from the VM dispatch chains ('op.opcode==A||...)func(')."""
    text = (REPO_ROOT / VM_SOURCE).read_text(errors='replace')
    out = {}
    for m in re.finditer(r'if\s*\(((?:op\.opcode==\w+(?:\|\|)?)+)\)\s*\{?\s*(?:const\s+auto&\s*\w+=[^;]*;)?'
                         r'(?:const\s+bool\s+\w+=)?\s*([a-z_][a-z0-9_]*)\s*[<(]', text):
        for name in re.findall(r'op\.opcode==(\w+)', m.group(1)):
            out.setdefault(name, m.group(2))
    return out


def gate_classes():
    out = {}
    try:
        for line in (REPO_ROOT / GATE_MANIFEST).read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2 and not line.startswith('#'):
                out[parts[0]] = (parts[1], int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else None)
    except OSError:
        pass
    return out


def m1_kernel_limits(hsaco_dir, objdump_bin, straight_obj=None):
    """Static limits of the kernels raw M=1 decode runs: .text bytes, L1I headroom, VGPRs vs the gate class."""
    classes = gate_classes()
    out = {}
    names = ('vj_universal_vm.hsaco', 'vj_vm_moe_iq.hsaco') + ((straight_obj,) if straight_obj else ())
    for name in names:
        path = Path(hsaco_dir) / name
        if not path.is_file():
            continue
        info = inspect_hsaco(path, Path('/nonexistent'), Path(objdump_bin), disassemble=False)
        for kname, k in info.get('kernels', {}).items():
            cls, waiver = classes.get(kname, ('tiled', None))
            limit = waiver or GATE_CLASS_VGPR.get(cls, 64)
            out[kname] = {'hsaco': name, 'text_bytes': k.get('text_bytes'), 'l1i_headroom_bytes': k.get('l1i_headroom_bytes'),
                          'vgpr_count': k.get('vgpr_count'), 'vgpr_limit': limit, 'gate_class': cls}
    return out


def _kernels_for(kernel, limits):
    """Plan kernel name (vmplan::kernel_name) -> hsaco symbols (a family stem matches its instantiations)."""
    return sorted(k for k in limits if k == kernel or k.startswith(kernel + '_'))


def m1_roofline(m1, model, bw, limits, tp):
    """One entry per measured raw M=1 bucket: measured ms, bytes per rank, roofline ms, HBM efficiency, kernels,
    static limits, root-cause tags and the device-source pointer."""
    names = opcode_names()
    funcs = opcode_functions()

    def rows_for(match):
        per_rank = {r: [row for row in (model.get(r) or {}).get('rows', []) if match(row)] for r in range(tp)}
        return per_rank

    buckets = []
    op = dict(m1.get('op_ms') or {})
    gemv = sum(op.pop(k, 0) for k in GEMV_BUCKETS)
    if gemv:
        buckets.append(('Gemv', gemv, lambda row: row[0] in GEMV_BUCKETS))
    other = op.pop('Other', 0)
    for name, ms in op.items():
        buckets.append((name, ms, lambda row, n=name: row[0] == n))
    split = m1.get('other_ops_ms') or {}
    for name, ms in split.items():
        buckets.append((f'Other.{name}', ms, lambda row, n=name: row[0] == 'Other' and names.get(row[1]) == n))
    rest = round(other - sum(split.values()), 3)
    if rest > 0.05:
        buckets.append(('Other.unsplit', rest, lambda row: False))
    if m1.get('outside_program_ms') is not None:
        buckets.append(('outside', m1['outside_program_ms'], lambda row: row[0] == 'outside'))
    out = []
    for name, ms, match in buckets:
        if not ms or ms <= 0:
            continue
        per_rank = rows_for(match)
        rank_bytes = [sum(row[4] for row in per_rank[r]) for r in range(tp)]
        ops = sum(row[3] for row in per_rank.get(0, []))
        roof = [b / (bw[r] * 1e6) if bw[r] and b else 0.0 for r, b in enumerate(rank_bytes)] if model else []
        roofline_ms = round(max(roof), 4) if roof else None
        eff = round(100.0 * roofline_ms / ms, 1) if roofline_ms else None
        kernels = sorted({k for r in per_rank for row in per_rank[r] for k in _kernels_for(row[2], limits)})
        plan_kernels = sorted({row[2] for rank in per_rank.values() for row in rank})
        opcodes = sorted({names.get(row[1], f'op{row[1]}') for r in per_rank for row in per_rank[r]},
                         key=lambda n: (-sum(row[4] for row in per_rank.get(0, []) if names.get(row[1]) == n), n))
        if name.startswith('Other.') and not opcodes:
            opcodes = [name.split('.', 1)[1]]
        if name == 'GridBar':
            opcodes = ['GridBarrier']
        fn = next((funcs[o] for o in opcodes if o in funcs), None)
        if name == 'GridBar':
            fn = 'barrier_op'
        if name == 'outside':
            target = _target('ops/kernels/vj_vm_moe_iq.hip:vj_vm_moe_iq') or 'ops/kernels/vj_vm_moe_iq.hip'
        else:
            target = _target(f'{VM_SOURCE}:{fn}') if fn else None
        causes = []
        if name == 'outside':
            causes.append('LAUNCH_BOUND')
        if name == 'GridBar':
            causes.append('LOW_WG_STALL')
        if name == 'ArTile':
            causes.append('BAR0_WAIT')
        if tp > 1 and rank_bytes[0] > 0 and len(set(rank_bytes)) == 1 and name != 'outside':
            causes.append(f'REPLICATED_{tp}X')
        if eff is not None and eff >= 70:
            causes.append('HBM_BOUND')
        elif eff is not None and rank_bytes and max(rank_bytes) > 0 and eff < 25 and name not in ('GridBar', 'ArTile'):
            causes.append('LATENCY_BOUND')
        lim = [limits[k] for k in kernels if k in limits]
        if any(x['l1i_headroom_bytes'] is not None and x['l1i_headroom_bytes'] < 1024 for x in lim):
            causes.append('L1I_BOXED')
        if any(x['vgpr_count'] and x['vgpr_limit'] and x['vgpr_count'] >= x['vgpr_limit'] - 4 for x in lim):
            causes.append('VGPR_CAPPED')
        worst = min(lim, key=lambda x: x['l1i_headroom_bytes'] if x['l1i_headroom_bytes'] is not None else 1 << 30) \
            if lim else None
        out.append({'bucket': name, 'ms': round(ms, 3), 'rank_bytes': rank_bytes, 'ops_per_token': ops,
                    'roofline_ms': roofline_ms, 'hbm_eff_pct': eff, 'opcodes': opcodes, 'kernels': kernels,
                    'plan_kernels': plan_kernels,
                    'tightest_kernel': ({'name': next(k for k in kernels if limits[k] is worst), **worst}
                                        if worst else None),
                    'causes': causes, 'target': target})
    return sorted(out, key=lambda e: -e['ms'])


def m1_sanity(m1, roofline):
    """Trace sanity: impossible timings raise in raw_m1_summary; suspicious ones are reported here."""
    notes = []
    if m1.get('in_program_ms') is not None and m1['in_program_ms'] > m1['gpu_ms'] + 0.2:
        raise ValueError('in-program bucket time exceeds GPU time')
    for e in roofline:
        if e['hbm_eff_pct'] is not None and e['hbm_eff_pct'] > 110:
            notes.append(f"{e['bucket']}: {e['hbm_eff_pct']}% of calibrated HBM (faster than the roofline: timing or "
                         'byte model is wrong)')
    if m1.get('steps_warm', 0) < 8:
        notes.append(f"only {m1.get('steps_warm', 0)} warm steps (use >= 32 tokens for stable medians)")
    return notes


def raw_m1_findings(m1, add, roof=None):
    if not m1:
        return
    roof = roof or {}
    src = 'core/vm_engine.cpp:step'
    add('HOST_BOUND', 'm1.host_pre_submit', m1['pre_ms'], 'host work before submit (engram, descriptors, embedding uploads)', src)
    add('HOST_BOUND', 'm1.host_post', m1['post_ms'], 'IO readback, sampling and per-token host work', src)
    outside = m1['outside_program_ms']
    if outside is not None:
        standalone = 0.0
        for name, (count, value) in (m1['kinds_ms'] or {}).items():
            if name in KIND_TAGS:
                share = round(min(value, outside - standalone), 3)  # serialized time, capped by what is outside
                standalone += share
                add(KIND_TAGS[name], f'm1.launch.{name}', share,
                    f'{count} standalone launches/token outside the VM program (sync-step time, capped)', src)
        if m1['kinds_ms'] is not None:  # a VJ_VM_SYNC capture split the standalone kernels out
            add('AQL_GAP', 'm1.gpu_outside_rest', round(outside - standalone, 3),
                'GPU wait outside VM buckets not attributed to standalone kernels (queue gaps, launch latency)', src)
        else:  # everything the VM program does not time: standalone kernels + inter-launch gaps
            add('LAUNCH_BOUND', 'm1.gpu_outside_program', outside,
                f"{m1['moe_iq_launches']} standalone MoeIq + gaps between {m1['launches']} launches/token", src,
                extra=roof.get('outside'))
    if m1['op_ms']:
        op = dict(m1['op_ms'])
        op['Gemv'] = sum(op.pop(k, 0) for k in GEMV_BUCKETS)
        other = op.pop('Other', 0)
        for name, value in op.items():
            tag, detail = M1_BUCKET_TAGS.get(name, (None, 'in-program bucket'))
            if value > 0:
                add(tag or 'UNTAGGED', f'm1.op.{name}', round(value, 3), detail, src, extra=roof.get(name))
        split = m1.get('other_ops_ms') or {}
        for name, value in split.items():
            if value > 0:
                add(OPCODE_TAGS.get(name, 'UNTAGGED'), f'm1.op.Other.{name}', value, 'Other opcode timed alone', src,
                    extra=roof.get(f'Other.{name}'))
        rest = round(other - sum(split.values()), 3)
        if rest > 0.05:
            add('UNTAGGED', 'm1.op.Other.unsplit', rest, 'Other time not attributed to a focus opcode', src)


def ranked_findings(report):
    prod = report['hsaco']['production']
    evidence = []

    def add(tag, phase, ms, detail, source, rank=None, extra=None):
        row = dict(tag=tag, phase=phase, evidence_ms=ms, detail=detail, target=_target(source), rank=rank)
        if extra:
            row.update(causes=extra['causes'], hbm_eff_pct=extra['hbm_eff_pct'], roofline_ms=extra['roofline_ms'],
                       rank_bytes=extra['rank_bytes'], kernels=extra['kernels'])
            row['target'] = extra['target'] or row['target']
        evidence.append(row)

    roof = {e['bucket']: e for e in report.get('raw_m1_roofline') or []}
    raw_m1_findings(report['summary'].get('raw_m1'), add, roof)

    kernel_times = {}
    for p in report['phases']:
        if p['step_ms']:
            kernel_times[p['kernel']] = kernel_times.get(p['kernel'], 0) + p['step_ms']
        for r in p['per_rank']:
            phase, src, rank = p['phase'], p['source'], r['rank']
            if r['hbm_eff_pct'] is not None and 80 <= r['hbm_eff_pct'] <= 110 and r['bytes'] and r['time_us']:
                add('HBM_BOUND', phase, r['time_us'] / 1000, f"{r['hbm_eff_pct']}% calibrated BW (weight estimate)", src, rank)
            if r['time_us'] and r['bar_wait_us'] is not None and r['bar_wait_us'] >= 40 and r['bar_wait_us'] / r['time_us'] >= .35:
                add('LOW_WG_STALL', phase, r['bar_wait_us'] / 1000, 'workgroup imbalance hypothesis; barrier wait', src, rank)
            if r['peer_wait_us'] is not None and r['peer_wait_us'] >= 40:
                add('BAR0_WAIT', phase, r['peer_wait_us'] / 1000, 'measured peer wait', src, rank)
    for rank, totals in report['per_rank_totals_ms'].items():
        if totals['aql_ms'] is not None and totals['aql_ms'] >= .15:
            add('AQL_GAP', 'inter-dispatch', totals['aql_ms'], 'measured queue gaps', 'core/vm_engine.cpp:verify_batch', int(rank))
    for name, km in prod.get('kernels', {}).items():
        src = 'ops/kernels/vj_vm_verify_straight.hip:' + name
        ms = kernel_times.get(name)
        left = km.get('l1i_headroom_bytes')
        if left is not None and left < 1024:
            add('L1I_BOXED', name, ms, f'{left} B headroom to {L1I_LIMIT_BYTES} B', src)
        vgpr = km.get('vgpr_count')
        if vgpr is not None and vgpr >= 63:
            add('VGPR_CAPPED', name, ms, f'{vgpr} VGPR; verify occupancy before changing tiling', src)
    return sorted(evidence, key=lambda x: (x['evidence_ms'] is None, -(x['evidence_ms'] or 0), x['phase']))


def render_brief(report, deep=False):
    s = report['summary']
    prod = report['hsaco']['production']
    fmt = lambda x: 'N/A' if x is None else str(x)
    lines = [
        '# VegaJet X-Ray v4' + (' — forensic ledger' if deep else ''),
        f"Wall {fmt(s['wall_step_ms'])} ms; GPU {fmt(s['gpu_verify_ms'])} ms; throughput {fmt(s['tok_s'])} tok/s",
        f"Inside-span residual {fmt(s['inside_span_residual_ms'])} ms; outside-span unassigned "
        f"{fmt(s['outside_span_unassigned_ms'])} ms (not attributed to bytecode).",
    ]
    m1 = s.get('raw_m1')
    if m1:
        lines.append(f"Raw M=1: host pre {m1['pre_ms']} ms + GPU {m1['gpu_ms']} ms (in-program {fmt(m1['in_program_ms'])}, "
                     f"outside {fmt(m1['outside_program_ms'])}) + post {m1['post_ms']} ms; "
                     f"{m1['launches']} launches/token, {m1['moe_iq_launches']} MoeIq.")
    elif not s['steps_warm']:
        lines.append('No phase samples: the engine emits step/subphase records only for speculative verify.')
    ksrc = report.get('raw_m1_kernels') or prod.get('kernels', {})
    kernels = [(v['l1i_headroom_bytes'], k, v['text_bytes']) for k, v in ksrc.items()
               if v.get('l1i_headroom_bytes') is not None and v.get('text_bytes') is not None]
    if kernels:
        left, name, size = min(kernels)
        lines.append(f'.text worst: {name[:80]} {size} B; headroom {left} B to {L1I_LIMIT_BYTES} B.')
    else:
        lines.append(f'.text headroom to {L1I_LIMIT_BYTES} B: N/A.')
    lines.append('## Ranked evidence')
    findings = report['findings'] if deep else report['findings'][:6]
    if report.get('sanity'):
        lines.append('Sanity: ' + '; '.join(report['sanity'])[:300])
    if report.get('raw_m1_roofline'):
        lines.append('Format: TAG bucket ms | max-rank MB | HBM eff % (roofline ms) | tightest kernel .text/left VGPR/limit '
                     '| causes | source')
    for row in findings:
        rank = f" rank {row['rank']}" if row['rank'] is not None else ''
        if 'causes' in row:
            e = (report.get('raw_m1_roofline') and next((x for x in report['raw_m1_roofline']
                                                         if f"m1.op.{x['bucket']}" == row['phase']
                                                         or (x['bucket'] == 'outside' and row['phase'] ==
                                                             'm1.gpu_outside_program')), None)) or {}
            tk = e.get('tightest_kernel') or {}
            kern = (f"{tk['name']} {tk['text_bytes']}B/{tk['l1i_headroom_bytes']}B {tk['vgpr_count']}/{tk['vgpr_limit']}"
                    if tk else 'N/A')
            mb = max(row['rank_bytes']) / 1e6 if row.get('rank_bytes') else None
            line = (f"- {row['tag']} {row['phase'].removeprefix('m1.op.')}: {fmt(row['evidence_ms'])} ms | "
                    f"{'N/A' if mb is None else f'{mb:.2f}'} MB | {fmt(row['hbm_eff_pct'])}% ({fmt(row['roofline_ms'])}) | "
                    f"{kern} | {' '.join(row['causes']) or '-'} | {fmt(row['target'])}")
        else:
            line = f"- {row['tag']} {row['phase']}{rank}: {fmt(row['evidence_ms'])} ms; {row['detail']}; target {fmt(row['target'])}"
        if not deep and len(('\n'.join([*lines, line]) + '\n').encode()) >= 2048:
            break
        lines.append(line)
    if not findings:
        lines.append('- No supported bottleneck classification.')
    if deep:
        lines.append('## Phases and rank estimates (bytes are modeled, not hardware counters)')
        for p in report['phases']:
            lines.append(f"- {p['phase']}: {fmt(p['step_ms'])} ms; {p['per_rank']}; target {fmt(_target(p['source']))}")
        lines.append('## ISA / kernel metadata')
        lines.append('```json\n' + json.dumps(report['hsaco'], indent=2) + '\n```')
        lines.append('## Per-rank span')
        lines.append('```json\n'+json.dumps(report['per_rank_totals_ms'], indent=2)+'\n```')
    out='\n'.join(lines)+'\n'
    if not deep and len(out.encode()) >= 2048: raise ValueError('brief exceeds 2047 bytes')
    return out


def cmd_run(args):
    from vj_judge_rig import Health, bind_journal, check_journal, queue_command, supervisor_identity, worker_deadline

    model = args.model or find_default_model()
    if not model or not Path(model).is_file():
        raise ValueError('pass --model or set VEGAJET_MODEL to a readable model file')
    if not 1 <= args.n <= 48:
        raise ValueError('capture bursts require 1..48 tokens')
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    raw = out / 'xray_raw.jsonl'
    if raw.exists():
        raise ValueError('capture output already exists; choose a fresh --out-dir')
    env = os.environ.copy()
    for key, value in (('VEGAJET_MTP_K', args.mtp_k), ('VEGAJET_FR_SPEC_ROWS', args.fr_spec_rows)):
        if value is not None:
            env[key] = str(value)
    if args.no_dense_w4:
        env['VEGAJET_DENSE_W4'] = '0'
    for kv in args.env or []:
        key, sep, value = kv.partition('=')
        if not sep or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', key) or key in ('VJ_ALLOW_SPILLS', 'VJ_ALLOW_GPU', 'VJ_XRAY_JSON', 'VEGAJET_HSACO_DIR', 'VJ_TMEM_STOP_C', 'VEGAJET_QUEUE_USERPTR'):
            raise ValueError('--env expects NAME=VALUE (guard variables cannot be overridden)')
        env[key] = value
    env.pop('VJ_ALLOW_SPILLS', None)
    if args.emit_specs:
        if args.mtp_k not in (None, 0):
            raise ValueError('--emit-specs captures raw M=1; do not enable MTP')
        env.pop('VJ_VM_SYNC', None)  # its serialized steps cannot populate the warm timings
        env.update(VEGAJET_MTP_K='0', VEGAJET_SPEC_CASCADE='0', VEGAJET_TREE_SPEC='0',
                   VJ_VM_OP_PROFILE='1', VJ_XRAY_SHAPES='1')
    env.update(VJ_XRAY_JSON=str(raw), VEGAJET_HSACO_DIR=str(Path(args.hsaco_dir).resolve()), VJ_ALLOW_GPU='1')
    health = Health()
    env['RIG_N_CARDS'] = str(len(health.cards))
    env['RIG_RESULTS'] = str(out)
    capture = [str(Path(args.bin).resolve()), 'run', '--universal', *(['--raw'] if args.emit_specs else []),
               '--model', model, '--tp', str(args.tp), '--prompt', args.prompt, '-n', str(args.n)]
    # Supervise the engine inside the lease, not gpuq itself. Before/after samples alone miss short trips.
    config = out / 'capture.json'
    worker_deadline(890)
    runs = REPO_ROOT / 'runs'
    runs.mkdir(parents=True, exist_ok=True)
    since = bind_journal(health, {}, runs)
    with config.open('x') as stream:
        json.dump(dict(cmd=capture, timeout=890, xray=True, journal_since=since,
                       supervisor=supervisor_identity(), lease_deadline=time.monotonic() + 900), stream)
    cmd = queue_command(REPO_ROOT, 900, [sys.executable, str(REPO_ROOT / 'tools/vj_judge.py'),
                                         '--_op-window', str(config)])
    before = sample_gpu_health()
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
    after = sample_gpu_health()
    (out / 'run_stdout.txt').write_text(proc.stdout)
    (out / 'run_stderr.txt').write_text(proc.stderr)
    check_journal(since, out / 'final.kernel.log')
    health.check()
    if proc.returncode:
        print(proc.stderr, file=sys.stderr, end='')
        return proc.returncode
    report = analyze_trace(raw, Path(args.hsaco_dir), Path(args.gate_bin), Path(args.objdump_bin), args.card_bw,
                           before, after, shape_data=bool(args.emit_specs))
    brief = render_brief(report)
    if args.emit_specs:
        write_shape_specs(report, args.emit_specs, out)
    (out / 'xray.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    (out / 'xray_brief.md').write_text(brief)
    (out / 'xray_deep.md').write_text(render_brief(report, True))
    print(brief, end='')
    return 0


def cmd_analyze(args):
    report=analyze_trace(Path(args.raw),Path(args.hsaco_dir),Path(args.gate_bin),Path(args.objdump_bin),args.card_bw,
                         shape_data=bool(args.emit_specs))
    brief=render_brief(report,args.deep)
    if args.emit_specs:
        anchor = args.out_json or args.out_brief or args.raw
        write_shape_specs(report, args.emit_specs, Path(anchor).resolve().parent)
    if args.out_json: Path(args.out_json).write_text(json.dumps(report,indent=2,allow_nan=False))
    if args.out_brief: Path(args.out_brief).write_text(brief)
    print(brief); return 0


def write_shape_specs(report, destination, report_dir):
    from vj_xray_shapes import emit_specs

    emit_specs(report['executed_shapes'], report['meta']['tp'], Path(destination),
               report_dir / 'xray_shapes.json', REPO_ROOT)


def cmd_diff(args):
    a=json.loads(Path(args.before).read_text()); b=json.loads(Path(args.after).read_text())
    _check_report(a); _check_report(b)
    lines=['# VegaJet X-Ray v4 diff']
    for k in ('tok_s','wall_step_ms','gpu_verify_ms'):
        x=a['summary'].get(k); y=b['summary'].get(k)
        lines.append(f'- {k}: {x if x is not None else "N/A"} → {y if y is not None else "N/A"}')
    ta=a.get('tokens'); tb=b.get('tokens')
    validate_tokens(ta, a['summary'].get('completion_tokens'))
    validate_tokens(tb, b['summary'].get('completion_tokens'))
    parity = None if not ta or not tb else ta == tb
    lines.append('- Token parity: ' + ('N/A' if parity is None else ('EXACT MATCH' if parity else 'DRIFT')))
    ma, mb = a['summary'].get('raw_m1'), b['summary'].get('raw_m1')
    fmt = lambda x: 'N/A' if x is None else f'{x:.3f}'
    if ma and mb:
        lines.append('## Raw M=1 step')
        for k in ('wall_ms', 'pre_ms', 'gpu_ms', 'in_program_ms', 'outside_program_ms', 'post_ms', 'launches'):
            x, y = ma.get(k), mb.get(k)
            d = f' ({y - x:+.3f})' if isinstance(x, (int, float)) and isinstance(y, (int, float)) else ''
            lines.append(f'- {k}: {x} → {y}{d}')
        ra = {e['bucket']: e for e in a.get('raw_m1_roofline') or []}
        rb = {e['bucket']: e for e in b.get('raw_m1_roofline') or []}
        if not ra and not rb:  # older reports: buckets straight from the step medians
            for side, m, dst in ((0, ma, ra), (1, mb, rb)):
                for k, v in (m.get('op_ms') or {}).items():
                    dst[k] = {'ms': v}
                for k, v in (m.get('other_ops_ms') or {}).items():
                    dst[f'Other.{k}'] = {'ms': v}
                if m.get('outside_program_ms') is not None:
                    dst['outside'] = {'ms': m['outside_program_ms']}
        rows = []
        for name in set(ra) | set(rb):
            x, y = ra.get(name, {}).get('ms'), rb.get(name, {}).get('ms')
            d = y - x if x is not None and y is not None else None
            if (x or 0) < 0.05 and (y or 0) < 0.05:
                continue
            rows.append((name, x, y, d, ra.get(name, {}).get('hbm_eff_pct'), rb.get(name, {}).get('hbm_eff_pct')))
        lines += ['## Raw M=1 buckets (sorted by |Δ|)', '| Bucket | Before ms | After ms | Δ ms | Δ % | Eff % before | Eff % after |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for name, x, y, d, ex, ey in sorted(rows, key=lambda r: (r[3] is None, -abs(r[3] or 0))):
            pct = f'{100 * d / x:+.1f}' if d is not None and x else 'N/A'
            lines.append(f'| {name} | {fmt(x)} | {fmt(y)} | {fmt(d)} | {pct} | '
                         f"{'N/A' if ex is None else ex} | {'N/A' if ey is None else ey} |")
    pa = {x['phase']: x for x in a['phases']}
    pb = {x['phase']: x for x in b['phases']}
    rows = []
    for name in sorted(set(pa) | set(pb)):
        left, right = pa.get(name, {}), pb.get(name, {})
        x, y = left.get('step_ms'), right.get('step_ms')
        if x is None and y is None:
            continue  # no samples on either side (raw M=1 has no verify phases)
        delta = y - x if x is not None and y is not None else None
        rows.append((name, x, y, delta, left.get('achieved_gbps'), right.get('achieved_gbps')))
    if rows:
        lines += ['## Phase deltas', '| Phase | Before ms | After ms | Δ ms | Before GB/s | After GB/s |',
                  '|---|---:|---:|---:|---:|---:|']
        for name, x, y, delta, gx, gy in sorted(rows, key=lambda row: (row[3] is None, -abs(row[3] or 0))):
            lines.append(' | '.join(['| ' + name, *map(fmt, (x, y, delta, gx, gy)), '|']))
    text = '\n'.join(lines) + '\n'
    if args.out:
        Path(args.out).write_text(text)
    print(text, end='')
    return 2 if parity is False else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="VegaJet Decode X-Ray v4")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run live query on GPU and produce X-Ray v4 reports")
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--tp", type=int, default=1)
    p_run.add_argument("-n", type=int, default=48)
    p_run.add_argument("--prompt", default=DEFAULT_PROMPT)
    p_run.add_argument("--mtp-k", type=int, default=None)
    p_run.add_argument("--fr-spec-rows", type=int, default=None)
    p_run.add_argument("--no-dense-w4", action="store_true")
    p_run.add_argument("--env", action="append")
    p_run.add_argument("--out-dir", required=True)
    p_run.add_argument("--bin", default=str(DEFAULT_BIN))
    p_run.add_argument("--hsaco-dir", default=str(DEFAULT_HSACO_DIR))
    p_run.add_argument("--gate-bin", default=str(DEFAULT_GATE_BIN))
    p_run.add_argument("--objdump-bin", default=str(DEFAULT_OBJDUMP))
    p_run.add_argument("--card-bw", type=float, nargs="+", default=DEFAULT_CARD_BW_GBPS)
    p_run.add_argument("--emit-specs", type=Path, metavar="DIR", help="write ranked raw M=1 shapes and task cards")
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
    p_an.add_argument("--emit-specs", type=Path, metavar="DIR", help="write shape manifest and offline task cards")
    p_an.set_defaults(func=cmd_analyze)

    p_df = sub.add_parser("diff", help="Diff two xray.json reports")
    p_df.add_argument("before")
    p_df.add_argument("after")
    p_df.add_argument("--out", default=None)
    p_df.set_defaults(func=cmd_diff)

    args = ap.parse_args()
    from vj_judge import Reject

    try:
        return args.func(args)
    except (OSError, ValueError, Reject) as exc:
        print(f'vj_xray: {exc}', file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
