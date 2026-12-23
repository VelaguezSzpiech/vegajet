#!/usr/bin/env python3
"""Strict offline ISA & occupancy gate for gfx906 .hsaco code objects.

Hard-fails if ANY kernel in the given .hsaco violates:
  - vgpr_count > max_vgpr (default 48 for streaming; target <= 40 highlighted)
  - private_segment_fixed_size > 0 (scratch spill)
  - DS41 dense v2 per-symbol VGPR/LDS limits, no atomic ISA, kernarg <= 288 B
  - sgpr_spill_count or vgpr_spill_count > 0
  - code_bytes >= 24576
  - lds_dword > 0 (via vj_isa_scan)
  - AS0 flat_load / flat_store instructions
  - v_mul_lo_u32 inside inner dequant loops (when --check-dequant-mul is set, or default on kq/gemv/head)
  - s_bfe_i64 > 0 (64-bit pointer truncation -> MI50 GPU VM page fault, Wave 4A)
  - zero untracked inline-asm buffer_load_* / global_load_* and manual s_waitcnt vmcnt(>0)
  - non-empty kernel disassembly ending in at least one `s_endpgm` and no undecodable lines
  - ELF metadata `.wavefront_size` == 64 (Wave64 target, not miscompiled Wave32)
  - gfx906-invalid ISA in disassembly (vscnt, GFX10+ split wait counters, MFMA/WMMA,
    permlane, v_add_co_ci_b32)
  - kernarg ABI mismatch when --kernarg-map or --abi-header is supplied:
      ELF `.kernarg_segment_size` / `.args` hidden_* offsets vs host kernarg_bytes
      (implicit block starts at align_up(kernarg_bytes, 8); hidden_block_count_x must equal it
      and every hidden_* arg must sit at/after it).

`--audit` is a non-mutating diagnostic report mode (existing strict-gate CLI is unchanged):
  - terminal drain (no s_endpgm reachable with outstanding VMEM/DS/SMEM operations);
  - VMEM load-use distance and dwordx4 / vmcnt(0) ratio (flags < 2.5);
  - quarter-rate v_mul_lo_u32 counts;
  - per-queue load-use hazards with instruction index, register and queue.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

# The gate binary embeds the manifest at configure time. Never use another checkout's table.
EXP = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))


def _llvm_tool(name):
    for root in (os.getenv("VEGAJET_ROCM_PATH"), os.getenv("VJ_THEROCK"),
                 "/opt/therock-7.12", "/opt/rocm"):
        if root:
            for subdir in ("lib/llvm/bin", "llvm/bin", "bin"):
                path = shutil.which(os.path.join(root, subdir, name))
                if path:
                    return path
    return shutil.which(name) or name


LLVM_OBJDUMP = _llvm_tool("llvm-objdump")
LLVM_READELF = _llvm_tool("llvm-readelf")

# `asm(` (non-volatile), `asm volatile(`, `__asm__ volatile(`, `__asm__(` and the
# GNU `__volatile__` spelling must all be caught; line continuations are joined first by
# scan_source_for_banned_asm so a macro-spread asm statement cannot slip through.
_ASM_CALL = r'\b(?:__asm__|__asm|asm)\b\s*(?:(?:volatile|__volatile__)\s*)?\('
BANNED_ASM_PATTERNS = (
    (re.compile(_ASM_CALL + r'[^;]*buffer_load_'),
     "inline-asm buffer_load_* (use __builtin_amdgcn_raw_buffer_load_b128/b16)"),
    (re.compile(_ASM_CALL + r'[^;]*global_load_'),
     "inline-asm global_load_* (use the audited builtins / tracked shared loader)"),
    (re.compile(_ASM_CALL + r'[^;]*s_waitcnt\s+vmcnt\(\s*(?:[1-9]|%\d)'),
     "manual s_waitcnt vmcnt(>0) (gfx906 has no vscnt; causes NaNs/UTCL2 faults)"),
    (re.compile(_ASM_CALL + r'[^;]*(?:vscnt|s_wait_(?:load|store|ds|km|alu|tensor)cnt)\b'),
     "non-gfx906 wait opcode (gfx906 has s_waitcnt vmcnt/lgkmcnt/expcnt only)"),
)


def _normalize_line_continuations(text: str):
    """Delete C backslash-newline continuations, preserving match -> source line map."""
    chars = []
    lines = []
    line = 1
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "\\":
            if i + 1 < n and text[i + 1] == "\n":
                i += 2
                line += 1
                continue
            if i + 2 < n and text[i + 1] == "\r" and text[i + 2] == "\n":
                i += 3
                line += 1
                continue
        chars.append(text[i])
        lines.append(line)
        if text[i] == "\n":
            line += 1
        i += 1
    return "".join(chars), lines


def scan_source_for_banned_asm(src_paths):
    hits = []
    files = []
    for p in src_paths:
        if os.path.isdir(p):
            for root, _, fnames in os.walk(p):
                for fn in fnames:
                    if fn.endswith((".hip", ".hiph", ".hpp", ".h", ".s", ".S", ".inc")):
                        files.append(os.path.join(root, fn))
        elif os.path.isfile(p):
            files.append(p)
    for fp in sorted(set(files)):
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
                text = fh.read()
        except OSError:
            continue
        norm, line_map = _normalize_line_continuations(text)
        for rx, reason in BANNED_ASM_PATTERNS:
            for m in rx.finditer(norm):
                line_no = line_map[m.start()] if line_map and m.start() < len(line_map) else 1
                hits.append(f"{fp}:{line_no}: BANNED {reason}")
    return hits


def parse_amdhsa_metadata_text(text: str):
    """Parse LLVM's rendered AMDHSA kernel metadata (llvm-readelf --notes output).

    Returns one dict per kernel with the metadata counters plus `.kernarg_segment_size`
    and the parsed `.args` list ({offset, size, value_kind, name}).
    """
    at = text.find("amdhsa.kernels:")
    if at < 0:
        return []
    body = text[at + len("amdhsa.kernels:"):]
    # Stop at the next top-level metadata key (e.g. amdhsa.target:) if present.
    top = re.search(r'^amdhsa\.', body, re.M)
    if top:
        body = body[:top.start()]
    kernels = []
    for blk in re.split(r'^  - ', body, flags=re.M)[1:]:
        cur = {
            "vgpr": 0, "sgpr": 0, "lds": 0, "scratch": 0,
            "sgpr_spill": 0, "vgpr_spill": 0, "name": "",
            "kernarg_segment_size": None, "args": [], "has_args": False, "text": 0,
            "wavefront": None,
        }
        in_args = False
        for raw in blk.splitlines():
            s = raw.strip()
            if not s:
                continue
            indent = len(raw) - len(raw.lstrip(" "))
            is_bullet = re.match(r'^\s+-\s+', raw) is not None
            line = re.sub(r'^\s+-\s+', '', raw).strip() if is_bullet else s
            m = re.match(r'\.([A-Za-z_][A-Za-z0-9_]*):\s*(.*)$', line)
            if not m:
                continue
            key, val = m.group(1), m.group(2).strip()
            if key == "args":
                cur["has_args"] = True
                in_args = True
                continue
            if in_args and (is_bullet or indent >= 6):
                if is_bullet:
                    cur["args"].append({})
                if key in ("offset", "size", "value_kind", "name"):
                    if not cur["args"]:
                        cur["args"].append({})
                    arg = cur["args"][-1]
                    if key in ("offset", "size"):
                        try:
                            arg[key] = int(val, 0)
                        except ValueError:
                            pass
                    else:
                        arg[key] = val
                continue
            in_args = False
            num_fields = (
                ("vgpr_count", "vgpr"), ("sgpr_count", "sgpr"),
                ("group_segment_fixed_size", "lds"), ("private_segment_fixed_size", "scratch"),
                ("sgpr_spill_count", "sgpr_spill"), ("vgpr_spill_count", "vgpr_spill"),
                ("wavefront_size", "wavefront"),
            )
            matched = False
            for meta, field in num_fields:
                if key == meta:
                    try:
                        cur[field] = int(val, 0)
                    except ValueError:
                        pass
                    matched = True
                    break
            if matched:
                continue
            if key == "kernarg_segment_size":
                try:
                    cur["kernarg_segment_size"] = int(val, 0)
                except ValueError:
                    pass
            elif key == "name":
                cur["name"] = val
        if cur["name"]:
            kernels.append(cur)
    return kernels


def parse_amdhsa_notes(hsaco_path: str):
    out = subprocess.check_output([LLVM_READELF, "--notes", hsaco_path], text=True, stderr=subprocess.STDOUT)
    kernels = parse_amdhsa_metadata_text(out)
    # Symbol sizes from --symbols
    sym_out = subprocess.check_output([LLVM_READELF, "--symbols", hsaco_path], text=True, stderr=subprocess.STDOUT)
    sizes = {}
    for line in sym_out.splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[3] == "FUNC":
            try:
                sizes[parts[7]] = int(parts[2], 0)
            except ValueError:
                pass
    for k in kernels:
        k["text"] = sizes.get(k["name"], 0)
    return kernels


# Instructions/operands that do not exist (or have different encodings) on gfx906.
DISASM_DENY_PATTERNS = (
    (re.compile(r'\bvscnt\b', re.I), "vscnt"),
    (re.compile(r'\bs_wait_(?:load|store|ds|km|alu|tensor)cnt\b', re.I), "s_wait_*cnt"),
    (re.compile(r'\bv_(?:mfma|mfmac|smfma|smfmac|wmma)\w*', re.I), "mfma/wmma"),
    (re.compile(r'\bv_permlane\w*', re.I), "permlane"),
    (re.compile(r'\bv_add_co_ci_b32\b', re.I), "v_add_co_ci_b32"),
)
_BAD_DECODE_RE = re.compile(r'<unknown>|\binvalid\b|\bcode_end\b', re.I)


def parse_disasm_text(text: str):
    per_k = {}
    cur = None
    for line in text.splitlines():
        m = re.match(r'^[0-9a-f]+\s+<([^>]+)>:', line)
        if m:
            cur = m.group(1)
            per_k[cur] = {"flat": 0, "mul_u32": 0, "s_bfe_i64": 0, "barriers": 0, "atomics": 0, "global_atomics": 0,
                          "endpgm": 0, "ins": 0, "bad_decode": 0, "deny": []}
            continue
        if cur is None:
            continue
        st = per_k[cur]
        stripped = line.strip()
        if not stripped:
            continue
        if "//" in line:
            code = line.split("//", 1)[0].strip()
            if not code:
                continue
            st["ins"] += 1
        elif re.match(r'^[0-9a-fA-F]+:\s+', stripped):
            # Alternate objdump form: "1000: cd cd cd cd  s_nop 0" (no // comment).
            code = stripped
            st["ins"] += 1
        else:
            code = stripped
        if _BAD_DECODE_RE.search(code):
            st["bad_decode"] += 1
        if re.search(r'\bs_endpgm\b', code):
            st["endpgm"] += 1
        if "flat_load_" in code or "flat_store_" in code:
            st["flat"] += 1
        if "v_mul_lo_u32" in code:
            st["mul_u32"] += 1
        if re.search(r'\bs_bfe_i64\b', code):
            st["s_bfe_i64"] += 1
        if re.search(r'\bs_barrier\w*\b', code):
            st["barriers"] += 1
        if re.search(r'\b(?:(?:global|flat|buffer|s|s_buffer)_atomic_\w+|'
                     r'ds_(?:pk_)?(?:add|sub|rsub|inc|dec|min|max|and|or|xor|mskor|cmpst|wrxchg|append|consume|ordered_count)\w*)\b', code):
            st["atomics"] += 1
            if re.search(r'\bglobal_atomic_or\b', code):
                st['global_or'] = st.get('global_or', 0) + 1
        if re.search(r'\b(?:global|buffer|flat|s)_atomic_', code):
            st["global_atomics"] += 1
        for rx, label in DISASM_DENY_PATTERNS:
            if rx.search(code):
                st["deny"].append(label)
    return per_k


def scan_disasm(hsaco_path: str):
    out = subprocess.check_output([LLVM_OBJDUMP, "-d", "--mcpu=gfx906", hsaco_path], text=True, stderr=subprocess.STDOUT)
    stats = parse_disasm_text(out)
    burst_kernels = [name for name in stats if name.startswith(('vj_verify_dense_v3_', 'vj_verify_dense_v4_', 'vj_verify_down_gemv_v4_'))]
    if burst_kernels:
        for name, audit in audit_disasm_text(out, burst_kernels).items():
            stats[name]['x4_per_wait'] = audit['x4_per_wait']
    return stats


# ------------------------------------------------------------------------------------------------------------
# --audit: Plasm-style static load-use distance and terminal-drain analysis over LLVM gfx906 disassembly.
# ------------------------------------------------------------------------------------------------------------
_FUNC_HDR_RE = re.compile(r'^[0-9a-fA-F]+\s+<([^>]+)>:')
_INSN_OP_RE = re.compile(r'^([a-z][a-z0-9_]*)\b(.*)$')
_REG_RANGE_RE = re.compile(r'(?<![A-Za-z0-9_])([vs])\[(\d+):(\d+)(?::(\d+))?\]')
_REG_SINGLE_RE = re.compile(r'(?<![A-Za-z0-9_])([vs])(\d+)(?![A-Za-z0-9_])')
_WAIT_CNT_RE = {
    'vmcnt': re.compile(r'\bvmcnt\(\s*(\d+)\s*\)'),
    'lgkmcnt': re.compile(r'\blgkmcnt\(\s*(\d+)\s*\)'),
    'expcnt': re.compile(r'\bexpcnt\(\s*(\d+)\s*\)'),
}


def _split_operands(ops: str):
    out, cur, depth = [], [], 0
    for ch in ops:
        if ch in '[(':
            depth += 1
        elif ch in '])':
            depth = max(0, depth - 1)
        if ch == ',' and depth == 0:
            out.append(''.join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        out.append(''.join(cur).strip())
    return out


def _expand_regs(text: str):
    regs = []

    def repl(m):
        prefix, start, end, step = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
        st = int(step) if step else 1
        if st <= 0:
            st = 1
        for n in range(start, end + 1, st):
            regs.append(f"{prefix}{n}")
        return ' '

    tmp = _REG_RANGE_RE.sub(repl, text)
    for m in _REG_SINGLE_RE.finditer(tmp):
        regs.append(f"{m.group(1)}{int(m.group(2))}")
    return regs


def _load_width_words(op: str) -> int:
    m = re.search(r'(?:dword|b|byte|short|ushort|ubyte|sbyte)(?:x(\d+))?$', op)
    if m and m.group(1):
        try:
            return max(1, int(m.group(1)))
        except ValueError:
            pass
    if op.endswith(('_dwordx2', '_b64')):
        return 2
    if op.endswith(('_dwordx4', '_b128')):
        return 4
    return 1


def _is_no_dest_op(op: str) -> bool:
    if op in ('s_endpgm', 's_barrier', 's_nop', 's_waitcnt', 's_icache_inv', 's_sleep',
              's_wakeup', 's_trap', 's_setpc_b64', 's_swappc_b64'):
        return True
    if op.startswith(('s_branch', 's_cbranch_', 's_setpc_', 's_swappc_')):
        return True
    if op.startswith('v_cmpx'):
        return True
    if '_store' in op or op.startswith(('ds_write', 'ds_append', 'ds_consume')):
        return True
    return False


def _mem_queue(op: str):
    """Return (queue, is_load, width_words) for a memory instruction, else None."""
    if op.startswith(('buffer_load_', 'global_load_', 'flat_load_', 'scratch_load_')):
        return ('vm', True, _load_width_words(op))
    if op.startswith(('buffer_store_', 'global_store_', 'flat_store_', 'scratch_store_')):
        return ('vm', False, 1)
    if op.startswith(('buffer_atomic_', 'global_atomic_', 'flat_atomic_')):
        return ('vm', True, 1)
    if op.startswith('ds_'):
        if op in ('ds_nop',):
            return None
        is_load = op.startswith(('ds_read', 'ds_bpermute', 'ds_permute', 'ds_swizzle', 'ds_add',
                                 'ds_sub', 'ds_min', 'ds_max', 'ds_and', 'ds_or', 'ds_xor',
                                 'ds_inc', 'ds_dec', 'ds_cmpst', 'ds_mskor'))
        return ('lgkm', is_load, _load_width_words(op))
    if op.startswith(('s_load_', 's_buffer_load_', 's_load', 's_buffer_load')):
        return ('lgkm', True, _load_width_words(op))
    if op.startswith(('s_store_', 's_buffer_store_')):
        return ('lgkm', False, 1)
    if op.startswith(('s_atomic_', 's_buffer_atomic_')):
        return ('lgkm', True, 1)
    return None


def parse_disasm_instructions(text: str):
    """Parse LLVM gfx906 disassembly into per-symbol ordered instruction lists."""
    per_k = {}
    cur = None
    for raw in text.splitlines():
        m = _FUNC_HDR_RE.match(raw)
        if m:
            cur = m.group(1)
            per_k[cur] = []
            continue
        if cur is None:
            continue
        line = raw.strip()
        if not line:
            continue
        addr = None
        if "//" in raw:
            pre, comment = raw.split("//", 1)
            cm = re.match(r'\s*([0-9a-fA-F]+):', comment)
            if cm:
                addr = int(cm.group(1), 16)
            code = pre.strip()
        else:
            m2 = re.match(r'^([0-9a-fA-F]+):\s+(?:(?:[0-9a-fA-F]{2}\s+)+)?(.*)$', line)
            if m2:
                addr = int(m2.group(1), 16)
                code = m2.group(2).strip()
            else:
                code = line
        if not code or _BAD_DECODE_RE.search(code):
            continue
        mop = _INSN_OP_RE.match(code)
        if not mop:
            continue
        op = mop.group(1)
        ops = mop.group(2).strip()
        # A label or directive can look like a word; real instructions always have an operand or are known ops.
        if not ops and op not in ('s_endpgm', 's_barrier', 's_nop', 's_icache_inv', 's_wakeup'):
            continue
        per_k[cur].append({
            'idx': len(per_k[cur]),
            'addr': addr,
            'op': op,
            'ops': ops,
        })
    return per_k


def _branch_target(ins, cur_name, func_start, next_addr):
    ops = ins['ops']
    m = re.search(r'<([^>]+)>', ops)
    if m:
        inner = m.group(1)
        base = inner
        off = 0
        if '+' in inner:
            base, tail = inner.split('+', 1)
            try:
                off = int(tail, 16)
            except ValueError:
                off = 0
        elif inner.startswith('0x'):
            try:
                return int(inner, 16)
            except ValueError:
                return None
        if base == cur_name and func_start is not None:
            return func_start + off
    first = ops.split(None, 1)[0] if ops else ''
    try:
        imm = int(first, 0)
    except ValueError:
        return None
    if imm >= 32768:
        imm -= 65536
    return (next_addr if next_addr is not None else (ins.get('addr') or 0) + 4) + imm * 4


def _terminal_drain_cfg(insns, cur_name):
    """CFG dataflow of possible outstanding VMEM/lgkm ops for terminal-drain and s_barrier checks."""
    if not insns:
        return [], []
    addrs = {}
    func_start = None
    for ins in insns:
        if ins['addr'] is not None:
            addrs[ins['addr']] = ins['idx']
            if func_start is None:
                func_start = ins['addr']
    n = len(insns)
    succs = [[] for _ in range(n)]
    for i, ins in enumerate(insns):
        op = ins['op']
        nxt = ins['addr'] + 4 if ins['addr'] is not None else None
        nxt_idx = addrs.get(nxt, i + 1 if i + 1 < n else None)
        if op == 's_endpgm':
            continue
        if op.startswith('s_branch') or op.startswith('s_cbranch'):
            tgt_addr = _branch_target(ins, cur_name, func_start, nxt)
            tgt = addrs.get(tgt_addr)
            if tgt is not None:
                succs[i].append(tgt)
            if op.startswith('s_cbranch') and nxt_idx is not None:
                succs[i].append(nxt_idx)
            continue
        if op.startswith(('s_swappc', 's_setpc')):
            continue
        if nxt_idx is not None:
            succs[i].append(nxt_idx)

    from collections import deque
    in_state = {0: (False, False)}
    out_state = {}
    work = deque([0])
    queued = {0}
    while work:
        i = work.popleft()
        queued.discard(i)
        vm, lg = in_state[i]
        ins = insns[i]
        op, ops = ins['op'], ins['ops']
        nvm, nlg = vm, lg
        if op == 's_waitcnt':
            m = _WAIT_CNT_RE['vmcnt'].search(ops)
            if m and int(m.group(1)) == 0:
                nvm = False
            m = _WAIT_CNT_RE['lgkmcnt'].search(ops)
            if m and int(m.group(1)) == 0:
                nlg = False
        else:
            mem = _mem_queue(op)
            if mem:
                if mem[0] == 'vm':
                    nvm = True
                else:
                    nlg = True
        st2 = (nvm, nlg)
        if out_state.get(i) == st2:
            continue
        out_state[i] = st2
        for j in succs[i]:
            old = in_state.get(j)
            new = st2 if old is None else (old[0] or st2[0], old[1] or st2[1])
            if old != new:
                in_state[j] = new
                if j not in queued:
                    queued.add(j)
                    work.append(j)

    terminal, barriers = [], []
    for i, ins in enumerate(insns):
        op = ins['op']
        if op == 's_endpgm':
            vm, lg = in_state.get(i, (False, False))
            if vm or lg:
                terminal.append({'idx': i, 'addr': ins['addr'], 'vmcnt': int(vm), 'lgkmcnt': int(lg)})
        elif op == 's_barrier':
            vm, lg = in_state.get(i, (False, False))
            if vm or lg:
                barriers.append({'idx': i, 'addr': ins['addr'], 'vmcnt': int(vm), 'lgkmcnt': int(lg)})
    return terminal, barriers


def audit_instructions(insns, cur_name=""):
    """Static terminal-drain, VMEM load-use distance and hazard analysis for one kernel."""
    pending = {}  # reg -> load op dict
    active_ops = {'vm': [], 'lgkm': []}
    next_load_id = 0
    load_use_hazards = []
    distances = {'vm': [], 'lgkm': []}
    distance_seen = set()
    counts = {
        'insns': len(insns), 'vmem_loads': 0, 'vmem_x4': 0, 'vmcnt0_waits': 0,
        'lgkmcnt0_waits': 0, 'mul_lo_u32': 0, 'endpgm': 0,
    }

    def retire_dest(regs):
        for reg in regs:
            pending.pop(reg, None)

    def complete_oldest(queue, keep):
        ops = active_ops[queue]
        n_done = max(0, len(ops) - keep)
        if n_done <= 0:
            return
        done = ops[:n_done]
        del ops[:n_done]
        for op in done:
            if op['is_load']:
                op['status'] = 'waited'

    # Basic-block leaders: load-use tracking is reset at each block so a skipped path's
    # wait/load pair cannot manufacture a false hazard in a linearly-adjacent block.
    addrs = {ins['addr']: ins['idx'] for ins in insns if ins['addr'] is not None}
    func_start = insns[0]['addr'] if insns and insns[0]['addr'] is not None else None
    leaders = {0}
    for i, ins in enumerate(insns):
        op = ins['op']
        if op.startswith('s_branch') or op.startswith('s_cbranch'):
            nxt = ins['addr'] + 4 if ins['addr'] is not None else None
            tgt = _branch_target(ins, cur_name, func_start, nxt)
            if tgt in addrs:
                leaders.add(addrs[tgt])
            if i + 1 < len(insns):
                leaders.add(i + 1)
        elif op in ('s_endpgm', 's_swappc_b64', 's_setpc_b64'):
            if i + 1 < len(insns):
                leaders.add(i + 1)

    for ins in insns:
        op, ops, idx, addr = ins['op'], ins['ops'], ins['idx'], ins['addr']
        if idx in leaders:
            pending.clear()
            active_ops['vm'].clear()
            active_ops['lgkm'].clear()
        if op == 'v_mul_lo_u32':
            counts['mul_lo_u32'] += 1
        if op == 's_endpgm':
            counts['endpgm'] += 1
            continue
        if op == 's_barrier':
            continue
        if op == 's_waitcnt':
            vm = _WAIT_CNT_RE['vmcnt'].search(ops)
            lg = _WAIT_CNT_RE['lgkmcnt'].search(ops)
            if vm:
                n = int(vm.group(1))
                if n == 0:
                    counts['vmcnt0_waits'] += 1
                complete_oldest('vm', n)
            if lg:
                n = int(lg.group(1))
                if n == 0:
                    counts['lgkmcnt0_waits'] += 1
                complete_oldest('lgkm', n)
            continue

        mem = _mem_queue(op)
        operands = _split_operands(ops)
        no_dest = _is_no_dest_op(op)
        dest_regs = []
        source_text = ops
        if not no_dest and operands:
            dest_regs = _expand_regs(operands[0])
            # Fallback for a load whose destination is printed as a single VGPR but spans a wide tuple.
            if mem and mem[1] and mem[0] == 'vm' and len(dest_regs) == 1 and mem[2] > 1 \
                    and dest_regs[0].startswith('v') and not ('[' in operands[0]):
                base = int(dest_regs[0][1:])
                dest_regs = [f"v{base + k}" for k in range(mem[2])]
            source_text = ','.join(operands[1:])
        source_regs = _expand_regs(source_text)

        # Load-use scan: any consumer of a pending destination before a covering wait is a hazard.
        for reg in source_regs:
            lop = pending.get(reg)
            if not lop:
                continue
            lid = lop['load_id']
            if lid not in distance_seen:
                distance_seen.add(lid)
                distances[lop['queue']].append(idx - lop['idx'])
            if lop['status'] != 'waited':
                load_use_hazards.append({
                    'idx': idx, 'addr': addr, 'op': op, 'reg': reg, 'queue': lop['queue'],
                    'load_idx': lop['idx'], 'load_addr': lop['addr'], 'distance': idx - lop['idx'],
                })
            pending.pop(reg, None)

        # Destination overwrite retires any older pending value in those registers.
        if dest_regs:
            retire_dest(dest_regs)

        if mem:
            queue, is_load, _width = mem
            if queue == 'vm':
                if op.startswith(('buffer_load_dwordx4', 'global_load_dwordx4', 'flat_load_dwordx4')):
                    counts['vmem_x4'] += 1
                if is_load:
                    counts['vmem_loads'] += 1
            lop = {
                'queue': queue, 'load_id': next_load_id if is_load else -1,
                'idx': idx, 'addr': addr, 'is_load': is_load, 'status': 'outstanding',
            }
            if is_load:
                next_load_id += 1
            active_ops[queue].append(lop)
            if is_load and dest_regs:
                for reg in dest_regs:
                    pending[reg] = lop

    x4 = counts['vmem_x4']
    waits = counts['vmcnt0_waits']
    x4_per_wait = (x4 / max(waits, 1)) if x4 > 0 else 0.0
    ld_min = min(distances['vm']) if distances['vm'] else 0
    ld_avg = (sum(distances['vm']) / len(distances['vm'])) if distances['vm'] else 0.0
    terminal, barrier_hazards = _terminal_drain_cfg(insns, cur_name)
    flags = []
    if terminal:
        flags.append(f"terminal_drain={len(terminal)}")
    if x4 > 0 and x4_per_wait < 2.5:
        flags.append(f"low_x4_per_wait={x4_per_wait:.2f}")
    if load_use_hazards:
        flags.append(f"load_use_hazards={len(load_use_hazards)}")
    if barrier_hazards:
        flags.append(f"barrier_hazards={len(barrier_hazards)}")
    return {
        **counts,
        'x4_per_wait': x4_per_wait,
        'load_use_min': ld_min,
        'load_use_avg': ld_avg,
        'load_use_distances': distances['vm'],
        'load_use_distances_lgkm': distances['lgkm'],
        'terminal_hazards': terminal,
        'load_use_hazard_details': load_use_hazards,
        'barrier_hazards': barrier_hazards,
        'flags': flags,
        'status': 'PASS' if not flags else 'FLAG(' + ','.join(flags) + ')',
    }


def audit_disasm_text(text: str, kernel_names=None):
    insns = parse_disasm_instructions(text)
    names = list(kernel_names) if kernel_names is not None else list(insns.keys())
    out = {}
    for name in names:
        out[name] = audit_instructions(insns.get(name, []), name)
    return out


def audit_hsaco(hsaco_path: str):
    out = subprocess.check_output([LLVM_OBJDUMP, "-d", "--mcpu=gfx906", hsaco_path],
                                  text=True, stderr=subprocess.STDOUT)
    kernels = [k["name"] for k in parse_amdhsa_notes(hsaco_path)]
    insns = parse_disasm_instructions(out)
    names = kernels if kernels else list(insns.keys())
    return {name: audit_instructions(insns.get(name, []), name) for name in names}


def format_audit_report(hsaco_path: str, report: dict) -> str:
    lines = [f"=== ISA AUDIT: {hsaco_path} ==="]
    lines.append(
        f"{'kernel':<44} {'INS':>6} {'VLD':>5} {'X4':>4} {'VMWAIT':>6} {'x4/wait':>8} "
        f"{'LDmin':>6} {'LDavg':>6} {'MUL32':>5} {'DRAIN':>5} {'HAZ':>4} {'STATUS'}")
    for name, r in report.items():
        drain = f"FAIL({len(r['terminal_hazards'])})" if r['terminal_hazards'] else "OK"
        lines.append(
            f"{name:<44} {r['insns']:>6} {r['vmem_loads']:>5} {r['vmem_x4']:>4} {r['vmcnt0_waits']:>6} "
            f"{r['x4_per_wait']:>8.2f} {r['load_use_min']:>6} {r['load_use_avg']:>6.1f} "
            f"{r['mul_lo_u32']:>5} {drain:>5} {len(r['load_use_hazard_details']):>4} {r['status']}")
        for h in r['terminal_hazards']:
            addr = f"0x{h['addr']:x}" if h['addr'] is not None else "?"
            lines.append(f"  TERMINAL_DRAIN {name}@{addr} idx={h['idx']} vm_outstanding={h['vmcnt']} lgkm_outstanding={h['lgkmcnt']}")
        for h in r['barrier_hazards']:
            addr = f"0x{h['addr']:x}" if h['addr'] is not None else "?"
            lines.append(f"  BARRIER_DRAIN {name}@{addr} idx={h['idx']} vm_outstanding={h['vmcnt']} lgkm_outstanding={h['lgkmcnt']}")
        for h in r['load_use_hazard_details'][:24]:
            lines.append(
                f"  LOAD_USE_HAZARD {name}@{h['idx']} {h['op']} reg={h['reg']} queue={h['queue']} "
                f"load_idx={h['load_idx']} distance={h['distance']}")
        if len(r['load_use_hazard_details']) > 24:
            lines.append(f"  ... {len(r['load_use_hazard_details']) - 24} more load-use hazards")
    return "\n".join(lines)


def align_up8(n: int) -> int:
    return (n + 7) & ~7


def load_kernarg_map(path: str):
    """Load kernel -> host explicit kernarg_bytes.

    Accepts either a JSON object {"kernel": bytes, ...} (a "*" key is the default) or
    text lines `kernel=bytes` / `kernel bytes` ('#' comments allowed).
    """
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    stripped = text.strip()
    if not stripped:
        raise ValueError(f"{path}: empty kernarg map")
    out = {}
    if stripped[0] == "{":
        data = json.loads(stripped)
        if not isinstance(data, dict):
            raise ValueError(f"{path}: kernarg map JSON must be an object")
        for k, v in data.items():
            out[str(k)] = int(v)
        return out
    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.match(r'^(\S+)\s*(?:=|:|\s)\s*(\d+)\s*$', line)
        if not m:
            raise ValueError(f"{path}:{line_no}: expected 'kernel=bytes' or 'kernel bytes'")
        out[m.group(1)] = int(m.group(2))
    if not out:
        raise ValueError(f"{path}: empty kernarg map")
    return out


def parse_abi_header(path: str):
    """Extract kernel symbol -> host kernarg_bytes from a C++ ABI header.

    Pairs a string constant `k<Prefix>(Kernel|Symbol|Name) = "<symbol>"` with the
    numeric constant `k<Prefix>KernargBytes` / `k<Prefix>Kernarg` / `k<Prefix>KernargSize`.
    Also accepts a bare `kKernargBytes` paired with a `k(Kernel|Symbol|Name)` string.
    """
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    nums = {}
    for m in re.finditer(r'\b(k[A-Za-z0-9_]*Kernarg(?:Bytes|Size)?)\s*=\s*([0-9]+)\b', text):
        nums[m.group(1)] = int(m.group(2))
    strings = {}
    for m in re.finditer(r'constexpr\s+const\s+char\s*\*\s*(k[A-Za-z0-9_]+)\s*=\s*"([^"]+)"', text):
        strings[m.group(1)] = m.group(2)
    out = {}
    for sname, symbol in strings.items():
        prefix = re.sub(r'^k', '', sname)
        prefix = re.sub(r'(?:Kernel|Symbol|Name)$', '', prefix)
        if prefix:
            for cand in (f"k{prefix}KernargBytes", f"k{prefix}Kernarg", f"k{prefix}KernargSize"):
                if cand in nums:
                    out[symbol] = nums[cand]
                    break
        elif "kKernargBytes" in nums:
            out[symbol] = nums["kKernargBytes"]
    return out


def load_kernarg_maps(map_paths, header_paths):
    combined = {}
    for p in header_paths or []:
        combined.update(parse_abi_header(p))
    for p in map_paths or []:
        combined.update(load_kernarg_map(p))
    return combined


def check_kernarg_abi(kernel: dict, host_kernarg_bytes: int):
    """Validate host kernarg_bytes against ELF `.kernarg_segment_size` / `.args` offsets.

    The AQL implicit block starts at align_up(host kernarg_bytes, 8); every hidden_* arg offset
    must sit at/after that base and hidden_block_count_x must equal it exactly.
    """
    errs = []
    seg = kernel.get("kernarg_segment_size")
    args = kernel.get("args") or []
    if seg is None:
        return ["missing .kernarg_segment_size in AMDHSA metadata"]
    if host_kernarg_bytes is None or host_kernarg_bytes < 0:
        return [f"invalid host kernarg_bytes {host_kernarg_bytes}"]
    if host_kernarg_bytes > seg:
        errs.append(f"host kernarg_bytes {host_kernarg_bytes} > .kernarg_segment_size {seg}")
    expected_hidden = align_up8(host_kernarg_bytes)
    hidden = next((a for a in args if a.get("value_kind") == "hidden_block_count_x"), None)
    if hidden is not None:
        off = hidden.get("offset")
        if off is None:
            errs.append("hidden_block_count_x has no .offset metadata")
        elif off != expected_hidden:
            errs.append(f"hidden_block_count_x offset {off} != align_up(kernarg_bytes={host_kernarg_bytes},8)="
                        f"{expected_hidden}")
        if seg < expected_hidden + 4:
            errs.append(f".kernarg_segment_size {seg} < hidden_block_count_x end {expected_hidden + 4}")
    elif not args:
        # No .args metadata at all: the only checkable relation is the segment size.
        if seg != host_kernarg_bytes:
            errs.append(f".kernarg_segment_size {seg} != host kernarg_bytes {host_kernarg_bytes}")
    else:
        # Direct/standalone kernel without hidden args: host prefix must equal the ELF segment size.
        if seg != host_kernarg_bytes:
            errs.append(f".kernarg_segment_size {seg} != host kernarg_bytes {host_kernarg_bytes}")
    hidden_args = []
    for a in args:
        vk = a.get("value_kind", "")
        off = a.get("offset")
        size = a.get("size")
        if vk.startswith("hidden_"):
            if vk != "hidden_block_count_x":
                if off is None:
                    errs.append(f"{vk} has no .offset metadata")
                elif off < expected_hidden:
                    errs.append(f"{vk} offset {off} < align_up(kernarg_bytes={host_kernarg_bytes},8)="
                                f"{expected_hidden}")
                if size is None:
                    errs.append(f"{vk} has no .size metadata")
            if off is not None:
                hidden_args.append((off, size, vk))
            continue
        if off is None or size is None:
            continue
        if off + size > host_kernarg_bytes:
            errs.append(f"explicit arg {a.get('name') or vk} ends at {off + size} > host kernarg_bytes "
                        f"{host_kernarg_bytes}")
    # Hidden implicit args must be distinct/non-overlapping and stay inside the segment.
    known = sorted((off, size, vk) for off, size, vk in hidden_args if size is not None)
    for off, size, vk in known:
        if off + size > seg:
            errs.append(f"{vk} ends at {off + size} > .kernarg_segment_size {seg}")
    for (off_a, size_a, vk_a), (off_b, _size_b, vk_b) in zip(known, known[1:]):
        if off_a + size_a > off_b:
            errs.append(f"hidden args overlap: {vk_a}[{off_a},{off_a + size_a}) and {vk_b}[{off_b},...)")
    return errs


# Raw K7 v3 owns one BAR0 flag per WG but has no inter-WG atomic handoff.
_K7_V3_LDS_LIMIT = {"vj_ds41_k7_gu_v3": 12288, "vj_ds41_k7_down_v3": 8192}
_RAW_V2_LIMITS = {"vj_ds41_raw_router_top6_136": (32, 0), "vj_ds41_trunk_gemv_b_v2": (40, 4096)}


def evaluate_kernel_errors(kernel: dict, dis: dict, args, kernarg_bytes=None):
    errs = []
    vgpr_limit = args.max_vgpr
    dense = re.fullmatch(r'vj_verify_dense_v([234])_m([46])_(w4a4|q8|w4a8|dual)', kernel['name'])
    if dense:
        v3, m4 = dense[1] == '3', dense[2] == '4'
        if dense[1] in ('3', '4'):
            abi = 104 if dense[3] == 'dual' else 72
            if kernarg_bytes != abi:
                errs.append(f"{kernel['name']} requires a {abi}-byte inline kernarg ABI mapping (got {kernarg_bytes})")
            if dis.get('mul_u32', 0) > 2:
                errs.append(f"v_mul_lo_u32={dis['mul_u32']}>2")
            floor = 2.0 if v3 else 2.5
            if 'x4_per_wait' in dis and dis['x4_per_wait'] < floor:
                errs.append(f"x4/wait={dis['x4_per_wait']:.2f}<{floor}")
        vgpr_limit = min(vgpr_limit, 40 if v3 or m4 else 48)
        lds_limit = 12288 if m4 else 16099
        if kernel['lds'] > lds_limit:
            errs.append(f"lds={kernel['lds']}>{lds_limit}")
        seg = kernel.get('kernarg_segment_size')
        if dense[1] == '4':
            # Adaptive grid validation reads the code-object v5 implicit block.
            if seg != abi + 256:
                errs.append(f"kernarg={seg} (expected {abi}+256)")
            if not any(a.get('value_kind') == 'hidden_block_count_x' and a.get('offset') == abi
                       for a in kernel.get('args', [])):
                errs.append(f"missing hidden_block_count_x at {abi}")
        elif seg is None or seg > 288:
            errs.append(f"kernarg={seg} (expected <=288)")
        if dis.get('atomics', 0):
            errs.append(f"atomics={dis['atomics']}")
    if kernel['name'] == 'vj_ds41_verify_ar_post_m_v3':
        vgpr_limit = min(vgpr_limit, 32)
        if dis.get('mul_u32', 0):
            errs.append(f"v_mul_lo_u32={dis['mul_u32']}!=0")
        if kernarg_bytes != 128:
            errs.append(f"Verify AR/Post v3 requires a 128-byte inline kernarg ABI mapping (got {kernarg_bytes})")
    gu_v4 = re.fullmatch(r'vj_verify_gu_(?:prep_)?m([46])_v4', kernel['name'])
    if gu_v4:
        m4 = gu_v4[1] == '4'
        vgpr_limit = min(vgpr_limit, 40 if m4 else 48)
        lds_limit = 12288 if m4 else 16099
        if kernel['lds'] > lds_limit:
            errs.append(f"gu_v4_lds={kernel['lds']}>{lds_limit}")
        if dis.get('atomics', 0) and not getattr(args, 'no_atomics', False):
            errs.append(f"atomics={dis['atomics']}")
        # The packet has 288 B for explicit arguments; the ELF segment
        # also reserves the compiler's implicit argument block.
        if kernarg_bytes is None or kernarg_bytes > 288:
            errs.append(f"verify GU v4 requires an explicit kernarg ABI mapping <=288 (got {kernarg_bytes})")
    gu_v5 = re.fullmatch(r'vj_verify_gu_m([46])_v5', kernel['name'])
    if gu_v5:
        vgpr_limit = min(vgpr_limit, 40)
        lds_limit = 2 * int(gu_v5[1]) * 32 * 4  # only the row results
        if kernel['lds'] > lds_limit:
            errs.append(f"gu_v5_lds={kernel['lds']}>{lds_limit}")
        if dis.get('atomics'):
            errs.append(f"atomics={dis['atomics']}")
        if dis.get('barriers') != 1:
            errs.append(f"gu_v5_barriers={dis.get('barriers', 0)}!=1")
        if kernarg_bytes != 192:
            errs.append(f"verify GU v5 requires the 192-byte V3 prep ABI mapping (got {kernarg_bytes})")
    v3_lds = _K7_V3_LDS_LIMIT.get(kernel["name"])
    if v3_lds is not None:
        if kernel["lds"] > v3_lds:
            errs.append(f"k7_v3_lds={kernel['lds']}>{v3_lds}")
        if dis.get("atomics"):
            errs.append(f"k7_v3_atomics={dis['atomics']}")
        vgpr_limit = min(vgpr_limit, 40)
    verify_attn = kernel["name"] in ("vj_ds41_verify_rope_ring_m", "vj_ds41_verify_rope_ring_long_m",
                                    "vj_ds41_verify_csa_attn_m",
                                    "vj_ds41_verify_csa_splitkv_m", "vj_ds41_verify_csa_splitkv_reduce_m")
    down = re.fullmatch(r'vj_verify_down_gemv_v([34])_m([46])', kernel['name'])
    if down:
        m4 = down[2] == '4'
        vgpr_limit = min(vgpr_limit, 40 if m4 else 48)
        lds_limit = 12288 if m4 else 16099
        if kernel['lds'] > lds_limit:
            errs.append(f"lds={kernel['lds']}>{lds_limit}")
        if dis.get('atomics', 0):
            errs.append(f"atomics={dis['atomics']}")
        if down[1] == '4':
            if kernarg_bytes != 112:
                errs.append(f"verify down v4 requires the 112-byte split down ABI mapping (got {kernarg_bytes})")
            if dis.get('mul_u32', 0):
                errs.append(f"v_mul_lo_u32={dis['mul_u32']}")
            ratio = dis.get('x4_per_wait', 0.0)
            if ratio < 2.0:
                errs.append(f"x4/wait={ratio:.2f}<2.0")
    if verify_attn:
        vgpr_limit = min(vgpr_limit, 40)
        if dis.get("global_atomics", 0):
            errs.append(f"global_atomics={dis['global_atomics']}")
    gu_v6 = re.fullmatch(r'vj_verify_gu_m([46])_v6', kernel['name'])
    if gu_v6:
        vgpr_limit = min(vgpr_limit, 48)
        lds_limit = 12288 if gu_v6[1] == '4' else 16099
        if kernel['lds'] > lds_limit:
            errs.append(f"gu_v6_lds={kernel['lds']}>{lds_limit}")
        if dis.get('mul_u32', 0) > 2:
            errs.append(f"v_mul_lo_u32={dis['mul_u32']}>2")
        if kernarg_bytes != 192:
            errs.append(f"verify GU v6 requires the 192-byte V3 prep ABI mapping (got {kernarg_bytes})")
    if verify_attn or down or gu_v5 or gu_v6:
        if kernarg_bytes is None or kernarg_bytes > 288:
            errs.append(f"{kernel['name']} requires an inline kernarg ABI mapping (got {kernarg_bytes})")
        else:
            hidden = {a.get("value_kind"): a.get("offset") for a in kernel.get("args", [])}
            for i, axis in enumerate("xyz"):
                kind = f"hidden_block_count_{axis}"
                off = kernarg_bytes + 4 * i
                if hidden.get(kind) != off:
                    errs.append(f"{kind} offset {hidden.get(kind)} != {off}")
    if kernel['name'] in _RAW_V2_LIMITS:
        raw_vgpr, raw_lds = _RAW_V2_LIMITS[kernel['name']]
        vgpr_limit = min(vgpr_limit, raw_vgpr)
        if kernel['lds'] > raw_lds:
            errs.append(f"lds={kernel['lds']}>{raw_lds}")
        seg = kernel.get('kernarg_segment_size')
        if seg is None or seg > 288:
            errs.append(f"kernarg={seg} (expected <=288)")
        if dis.get('atomics'):
            errs.append(f"atomics={dis['atomics']}")
        if raw_lds == 0 and dis.get('barriers'):
            errs.append(f"barriers={dis['barriers']}")
    if re.fullmatch(r"vj_ds41_verify_router_(logits|top6)_v[23]", kernel["name"]):
        top6 = "_top6_" in kernel["name"]
        v3 = kernel["name"].endswith("_v3")
        vgpr_limit = min(vgpr_limit, 32 if top6 and not v3 else 40)
        if v3 and dis.get("mul_u32"):
            errs.append(f"verify router MUL32={dis['mul_u32']}!=0")
        lds_limit = 0 if top6 else (10240 + 96 if v3 else 256)
        if kernel["lds"] > lds_limit:
            errs.append(f"verify router LDS={kernel['lds']}>{lds_limit}")
        if dis.get("atomics") or (top6 and dis.get("barriers")):
            errs.append(f"verify router barriers={dis.get('barriers', 0)}, atomics={dis.get('atomics', 0)}")
        seg = kernel.get("kernarg_segment_size")
        if seg is None or seg > 288:
            errs.append(f"verify router ELF kernarg={seg} (expected <=288)")
        expected = 72 if top6 and v3 else 64 if top6 else 40
        if kernarg_bytes != expected:
            errs.append(f"verify router requires a {expected}-byte inline kernarg ABI mapping (got {kernarg_bytes})")
    if kernel["name"].startswith("vj_ds41_verify_wob_ar_v7_"):
        vgpr_limit = min(vgpr_limit, 40)
        if dis.get("mul_u32"):
            errs.append(f"verify wo_b AR V7 MUL32={dis['mul_u32']}!=0")
    if kernel["vgpr"] > vgpr_limit:
        errs.append(f"vgpr={kernel['vgpr']}>{vgpr_limit}")
    max_lds = getattr(args, "max_lds", None)
    if max_lds is not None and kernel["lds"] > max_lds:
        errs.append(f"lds={kernel['lds']}>{max_lds}")
    if getattr(args, "no_barriers_or_atomics", False) and (dis.get("barriers") or dis.get("atomics")):
        errs.append(f"barriers={dis.get('barriers', 0)}, atomics={dis.get('atomics', 0)}")
    if getattr(args, 'only_global_atomic_or', False):
        # Shared V5 publisher: only a sticky status OR, never an LDS/data reduction.
        collective = bool(re.fullmatch(r'vj_ds41_verify_(?:(?:ar_post|combine)_v5(?:_i8|_opt)?|'
                                       r'wob_ar_v[67](?:_i8)?_m\d+|wob_moe_m\d+)', kernel['name']) or
                          re.fullmatch(r'vj_ds41_(?:verify_ar_consume|fitq_w4_combine_ar)', kernel['name']))
        allowed = dis.get('global_or', 0) if collective else 0
        if dis.get('atomics', 0) != allowed or (collective and not allowed):
            errs.append(f"expected only sticky global_atomic_or: atomics={dis.get('atomics', 0)}, allowed={allowed}")
    if getattr(args, "no_atomics", False) and dis.get("atomics"):
        errs.append(f"atomics={dis['atomics']}")
    if kernel["scratch"] > 0:
        errs.append(f"scratch={kernel['scratch']}")
    if kernel["sgpr_spill"] > 0:
        errs.append(f"sgpr_spill={kernel['sgpr_spill']}")
    if kernel.get("vgpr_spill", 0) > 0:
        errs.append(f"vgpr_spill={kernel['vgpr_spill']}")
    if kernel["text"] >= 24576:
        errs.append(f"text={kernel['text']}>=24576")
    if not args.allow_flat and dis["flat"] > 0:
        errs.append(f"flat_ops={dis['flat']}")
    if not args.allow_mul_u32 and dis["mul_u32"] > 4 and any(t in kernel["name"] for t in ("kq_", "gemv", "head")):
        errs.append(f"v_mul_lo_u32={dis['mul_u32']}")
    if dis.get("s_bfe_i64", 0) > 0:
        errs.append(f"s_bfe_i64={dis['s_bfe_i64']}")
    if kernel.get("wavefront", 64) != 64:
        errs.append(f"wavefront_size={kernel.get('wavefront')}!=64")
    if "ins" in dis and dis.get("ins", 0) <= 0:
        errs.append("empty kernel disasm")
    if "endpgm" in dis and dis.get("endpgm", 0) <= 0:
        errs.append("missing s_endpgm")
    if dis.get("bad_decode", 0) > 0:
        errs.append(f"bad_decode={dis['bad_decode']}")
    deny = sorted(set(dis.get("deny") or []))
    if deny:
        errs.append("deny_isa=" + ",".join(deny))
    if kernarg_bytes is not None:
        errs.extend(check_kernarg_abi(kernel, kernarg_bytes))
    return errs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("hsacos", nargs="+")
    ap.add_argument("--max-vgpr", type=int, default=48, help="Hard-fail streaming VGPR ceiling (default 48)")
    ap.add_argument("--target-vgpr", type=int, default=40, help="Target 6-wave VGPR ceiling (default 40)")
    ap.add_argument("--max-lds", type=int, help="Hard-fail fixed LDS ceiling (bytes)")
    ap.add_argument("--no-barriers-or-atomics", action="store_true", help="Require a wave-local kernel without barriers or atomics")
    ap.add_argument("--no-atomics", action="store_true", help="Disallow atomics but allow workgroup barriers")
    ap.add_argument('--only-global-atomic-or', action='store_true', help='Require V5 collective status OR; forbid other atomics')
    ap.add_argument("--allow-flat", action="store_true")
    ap.add_argument("--allow-mul-u32", action="store_true")
    ap.add_argument("--skip-manifest", action="store_true", help="Skip vj_hsaco_gate manifest check (for standalone test .hsaco)")
    ap.add_argument("--gate-bin-dir", help="Directory with this checkout's built vj_isa_scan and vj_hsaco_gate")
    ap.add_argument("--src", action="append", default=[], help="Source .hip/.hiph file or dir to scan for banned inline-asm buffer_load/global_load/vmcnt(>0)")
    ap.add_argument("--kernarg-map", action="append", default=[],
                    help="File mapping kernel -> host explicit kernarg_bytes (JSON object or 'kernel=bytes' lines)")
    ap.add_argument("--abi-header", action="append", default=[],
                    help="C++ ABI header to extract kernel symbol -> host kernarg_bytes constants from")
    ap.add_argument("--require-abi-set", action="store_true",
                    help="Strict mode: require every mapped symbol exactly once across all objects and no extras")
    ap.add_argument("--audit", action="store_true",
                    help="Diagnostic audit report mode: terminal drain, VMEM load-use distance/x4-wait ratio, MUL32")
    ap.add_argument("--require-audit-pass", action="store_true",
                    help="With --audit, fail on flags or missing disassembly")
    args = ap.parse_args(argv)
    if args.require_audit_pass and not args.audit:
        ap.error("--require-audit-pass requires --audit")

    if args.require_abi_set and (args.audit or not (args.kernarg_map or args.abi_header)):
        ap.error("--require-abi-set needs strict mode with --kernarg-map or --abi-header")
    if args.audit:
        audit_fail = 0
        for path in args.hsacos:
            try:
                report = audit_hsaco(path)
            except (OSError, subprocess.CalledProcessError) as exc:
                print(f"FAIL: audit {path}: {exc}")
                audit_fail = 1
                continue
            print(format_audit_report(path, report))
            if args.require_audit_pass and (not report or any(not r['insns'] or r['flags'] for r in report.values())):
                print(f"FAIL: audit requirements not met in {path}")
                audit_fail = 1
        sys.exit(audit_fail)

    gate_bin = args.gate_bin_dir or os.path.join(EXP, "build")
    isa_scan = os.path.join(gate_bin, "vj_isa_scan")
    hsaco_gate = os.path.join(gate_bin, "vj_hsaco_gate")
    if args.gate_bin_dir:
        for program in ([isa_scan] if args.skip_manifest else [isa_scan, hsaco_gate]):
            if not os.access(program, os.X_OK):
                ap.error(f"not an executable: {program}")
    overall_fail = 0

    kernarg_map = {}
    if args.kernarg_map or args.abi_header:
        try:
            kernarg_map = load_kernarg_maps(args.kernarg_map, args.abi_header)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"FAIL: kernarg map/header: {exc}")
            sys.exit(1)
        if not kernarg_map:
            print("FAIL: --kernarg-map/--abi-header supplied but produced no kernel mappings")
            sys.exit(1)
    map_provided = bool(args.kernarg_map or args.abi_header)
    seen_symbols = set()
    if args.require_abi_set and '*' in kernarg_map:
        ap.error("--require-abi-set needs explicit symbol names")

    src_targets = list(args.src)
    if not src_targets:
        for path in args.hsacos:
            d = os.path.dirname(os.path.abspath(path))
            cand_dir = os.path.join(d, "work", "ops", "kernels")
            if os.path.isdir(cand_dir):
                for fn in sorted(os.listdir(cand_dir)):
                    if fn.startswith("vj_ling_") and fn.endswith((".hip", ".hiph")):
                        src_targets.append(os.path.join(cand_dir, fn))
    if src_targets:
        asm_hits = scan_source_for_banned_asm(src_targets)
        if asm_hits:
            print("=== FAIL: BANNED INLINE-ASM DETECTED ===")
            for h in asm_hits:
                print(f"  {h}")
            overall_fail = 1

    for path in args.hsacos:
        print(f"=== STRICT GATE: {path} ===")
        if os.path.exists(isa_scan):
            r = subprocess.run([isa_scan, path], capture_output=True, text=True)
            print(r.stdout.strip())
            if r.returncode != 0:
                print(f"  FAIL: vj_isa_scan failed (lds_dword > 0 or decode error)")
                overall_fail = 1
        if not args.skip_manifest and os.path.exists(hsaco_gate):
            r = subprocess.run([hsaco_gate, path], capture_output=True, text=True)
            if r.returncode != 0:
                print(r.stdout.strip())
                print(r.stderr.strip())
                overall_fail = 1

        kernels = parse_amdhsa_notes(path)
        matched_map = False
        if args.require_abi_set:
            for k in kernels:
                name = k['name']
                if name in seen_symbols or name not in kernarg_map:
                    print(f"FAIL: duplicate or unmapped kernel {name} in {path}")
                    overall_fail = 1
                seen_symbols.add(name)
        dis = scan_disasm(path)
        print(f"{'kernel':<44} {'VGPR':>4} {'SGPR':>4} {'LDS':>6} {'SCR':>4} {'TEXT':>6} {'FLAT':>4} {'MUL32':>5} {'BFE64':>5}  STATUS")
        for k in kernels:
            d = dis.get(k["name"], {"flat": 0, "mul_u32": 0, "s_bfe_i64": 0,
                                    "endpgm": 0, "ins": 0, "bad_decode": 0, "deny": []})
            host_kb = None
            if map_provided:
                if k["name"] in kernarg_map:
                    host_kb = kernarg_map[k["name"]]
                    matched_map = True
                elif "*" in kernarg_map:
                    host_kb = kernarg_map["*"]
                    matched_map = True
            errs = evaluate_kernel_errors(k, d, args, host_kb)
            if errs:
                status = "FAIL(" + ",".join(errs) + ")"
                overall_fail = 1
            elif k["vgpr"] <= args.target_vgpr:
                status = "PASS(<=40 6-wave)"
            else:
                status = f"PASS(5-wave >{args.target_vgpr})"
            print(f"{k['name']:<44} {k['vgpr']:>4} {k['sgpr']:>4} {k['lds']:>6} {k['scratch']:>4} {k['text']:>6} {d['flat']:>4} {d['mul_u32']:>5} {d['s_bfe_i64']:>5}  {status}")
        if map_provided and not matched_map:
            print(f"FAIL: --kernarg-map/--abi-header matched no kernel in {path}")
            overall_fail = 1
        elif map_provided:
            for k in kernels:
                if k["name"] not in kernarg_map and "*" not in kernarg_map and \
                        any(a.get("value_kind") == "hidden_block_count_x" for a in k.get("args", [])):
                    print(f"  NOTE: kernel {k['name']} has hidden_block_count_x but no host kernarg_bytes mapping (unchecked)")

    if args.require_abi_set:
        for name in sorted(kernarg_map.keys() - seen_symbols):
            print(f"FAIL: required ABI symbol missing: {name}")
            overall_fail = 1
    sys.exit(overall_fail)


if __name__ == "__main__":
    main()
