# W14 ISA Audit — DS41 top HSACOs

Offline static LLVM gfx906 disassembly audit produced by `tools/vj_strict_gate.py --audit` (Plasm-style terminal-drain + load-use distance / x4-wait MLP + quarter-rate `v_mul_lo_u32` counts). No GPU, no `gpuq`, no `/dev/kfd`.

Repro:

```bash
python3 tools/vj_strict_gate.py --audit --skip-manifest \
  /srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/hsaco/vj_ds41_k7_moe.hsaco \
  /srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/hsaco/vj_ds41_trunk_gemv_b.hsaco \
  /srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/hsaco/vj_mla_olora_w4.hsaco \
  /srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/hsaco/vj_ds41_csa_attn.hsaco \
  /srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/hsaco/vj_ds41_verify_m4.hsaco \
  /srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/hsaco/vj_ds41_verify_m6.hsaco
```

## Metric definitions

- **INS**: instructions in the kernel symbol.
- **VLD**: VMEM load instructions (`buffer_load*`, `global_load*`, `flat_load*`).
- **X4**: VMEM 16-byte `dwordx4` loads.
- **VMWAIT**: `s_waitcnt vmcnt(0)` waits.
- **x4/wait**: `X4 / max(VMWAIT, 1)`; **flagged when < 2.5** (`low_x4_per_wait`).
- **LDmin / LDavg**: basic-block VMEM load-to-first-consumer distance in instructions (min / mean).
- **MUL32**: quarter-rate `v_mul_lo_u32` count.
- **DRAIN**: CFG terminal-drain check at `s_endpgm` (any reachable VMEM/DS/SMEM op outstanding without a covering count-0 wait; `s_barrier` is checked too).
- **HAZ**: load-use hazards inside a basic block (consumer reads a pending load destination before a covering wait).
- **STATUS**: `PASS` when no diagnostics, otherwise `FLAG(...)` (diagnostic report mode never changes the strict-gate exit semantics).

## Summary table

### `vj_ds41_k7_moe.hsaco` — top DS41 k7 MoE (quant/gu/gu_fused/down)

| kernel | INS | VLD | X4 | VMWAIT | x4/wait | LDmin | LDavg | MUL32 | DRAIN | HAZ | STATUS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `vj_ds41_k7_quant` | 149 | 2 | 0 | 1 | 0.00 | 3 | 3.0 | 0 | FAIL(1) | 0 | FLAG(terminal_drain=1) |
| `vj_ds41_k7_gu` | 767 | 18 | 2 | 8 | 0.25 | 2 | 7.9 | 4 | FAIL(1) | 0 | FLAG(terminal_drain=1,low_x4_per_wait=0.25) |
| `vj_ds41_k7_gu_fused` | 750 | 13 | 2 | 7 | 0.29 | 2 | 6.8 | 4 | FAIL(1) | 0 | FLAG(terminal_drain=1,low_x4_per_wait=0.29) |
| `vj_ds41_k7_down` | 1020 | 31 | 3 | 23 | 0.13 | 2 | 5.2 | 3 | FAIL(1) | 0 | FLAG(terminal_drain=1,low_x4_per_wait=0.13) |

### `vj_ds41_trunk_gemv_b.hsaco` — trunk GEMV design B / dual / split-K

| kernel | INS | VLD | X4 | VMWAIT | x4/wait | LDmin | LDavg | MUL32 | DRAIN | HAZ | STATUS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `vj_ds41_trunk_gemv_b` | 889 | 25 | 13 | 10 | 1.30 | 2 | 20.2 | 3 | FAIL(1) | 0 | FLAG(terminal_drain=1,low_x4_per_wait=1.30) |
| `vj_ds41_trunk_gemv_dual` | 200 | 6 | 4 | 2 | 2.00 | 9 | 14.5 | 1 | FAIL(1) | 0 | FLAG(terminal_drain=1,low_x4_per_wait=2.00) |
| `vj_ds41_trunk_gemv_sk` | 509 | 17 | 9 | 10 | 0.90 | 7 | 11.0 | 1 | OK | 0 | FLAG(low_x4_per_wait=0.90) |

### `vj_mla_olora_w4.hsaco` — MLA oLoRA W4 grouped kernel

| kernel | INS | VLD | X4 | VMWAIT | x4/wait | LDmin | LDavg | MUL32 | DRAIN | HAZ | STATUS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `_ZN7vjdelta20olora_wo_a_w4_kernelEPKtPKhPvjjjjjj` | 918 | 9 | 4 | 5 | 0.80 | 2 | 3.6 | 0 | FAIL(1) | 0 | FLAG(terminal_drain=1,low_x4_per_wait=0.80) |

### `vj_ds41_csa_attn.hsaco` — DS41 CSA attention

| kernel | INS | VLD | X4 | VMWAIT | x4/wait | LDmin | LDavg | MUL32 | DRAIN | HAZ | STATUS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `vj_ds41_csa_attn` | 2005 | 15 | 0 | 14 | 0.00 | 2 | 9.8 | 0 | FAIL(1) | 0 | FLAG(terminal_drain=1,barrier_hazards=4) |

### `vj_ds41_verify_m4.hsaco` — DS41 verify M=4 (gu/down)

| kernel | INS | VLD | X4 | VMWAIT | x4/wait | LDmin | LDavg | MUL32 | DRAIN | HAZ | STATUS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `vj_verify_gu_m4` | 2576 | 16 | 1 | 17 | 0.06 | 2 | 5.9 | 2 | FAIL(1) | 0 | FLAG(terminal_drain=1,low_x4_per_wait=0.06) |
| `vj_verify_down_m4` | 2084 | 83 | 17 | 71 | 0.24 | 2 | 4.7 | 4 | FAIL(1) | 0 | FLAG(terminal_drain=1,low_x4_per_wait=0.24) |

### `vj_ds41_verify_m6.hsaco` — DS41 verify M=6 (gu/down)

| kernel | INS | VLD | X4 | VMWAIT | x4/wait | LDmin | LDavg | MUL32 | DRAIN | HAZ | STATUS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `vj_verify_gu_m6` | 3589 | 16 | 1 | 21 | 0.05 | 2 | 5.9 | 2 | FAIL(1) | 0 | FLAG(terminal_drain=1,low_x4_per_wait=0.05) |
| `vj_verify_down_m6` | 2600 | 111 | 25 | 100 | 0.25 | 2 | 3.7 | 4 | FAIL(1) | 0 | FLAG(terminal_drain=1,low_x4_per_wait=0.25) |

## Diagnostics detail

### `vj_ds41_k7_moe.hsaco` :: `vj_ds41_k7_quant`

- **TERMINAL_DRAIN** `0x1ff4` idx=146 vm_outstanding=1 lgkm_outstanding=1

### `vj_ds41_k7_moe.hsaco` :: `vj_ds41_k7_gu`

- **TERMINAL_DRAIN** `0x2e04` idx=704 vm_outstanding=1 lgkm_outstanding=1

### `vj_ds41_k7_moe.hsaco` :: `vj_ds41_k7_gu_fused`

- **TERMINAL_DRAIN** `0x3db4` idx=731 vm_outstanding=1 lgkm_outstanding=1

### `vj_ds41_k7_moe.hsaco` :: `vj_ds41_k7_down`

- **TERMINAL_DRAIN** `0x40e8` idx=166 vm_outstanding=1 lgkm_outstanding=0

### `vj_ds41_trunk_gemv_b.hsaco` :: `vj_ds41_trunk_gemv_b`

- **TERMINAL_DRAIN** `0x32cc` idx=876 vm_outstanding=1 lgkm_outstanding=1

### `vj_ds41_trunk_gemv_b.hsaco` :: `vj_ds41_trunk_gemv_dual`

- **TERMINAL_DRAIN** `0x36d4` idx=189 vm_outstanding=1 lgkm_outstanding=1

### `vj_mla_olora_w4.hsaco` :: `_ZN7vjdelta20olora_wo_a_w4_kernelEPKtPKhPvjjjjjj`

- **TERMINAL_DRAIN** `0x2d6c` idx=914 vm_outstanding=1 lgkm_outstanding=1

### `vj_ds41_csa_attn.hsaco` :: `vj_ds41_csa_attn`

- **TERMINAL_DRAIN** `0x3f8c` idx=1983 vm_outstanding=1 lgkm_outstanding=1
- **BARRIER_DRAIN** `0x31c0` idx=1360 vm_outstanding=1 lgkm_outstanding=0
- **BARRIER_DRAIN** `0x33b4` idx=1453 vm_outstanding=1 lgkm_outstanding=0
- **BARRIER_DRAIN** `0x3524` idx=1526 vm_outstanding=1 lgkm_outstanding=0
- **BARRIER_DRAIN** `0x3980` idx=1718 vm_outstanding=1 lgkm_outstanding=0

### `vj_ds41_verify_m4.hsaco` :: `vj_verify_gu_m4`

- **TERMINAL_DRAIN** `0x5028` idx=2522 vm_outstanding=1 lgkm_outstanding=1

### `vj_ds41_verify_m4.hsaco` :: `vj_verify_down_m4`

- **TERMINAL_DRAIN** `0x54b0` idx=205 vm_outstanding=1 lgkm_outstanding=1

### `vj_ds41_verify_m6.hsaco` :: `vj_verify_gu_m6`

- **TERMINAL_DRAIN** `0x6368` idx=3445 vm_outstanding=1 lgkm_outstanding=1

### `vj_ds41_verify_m6.hsaco` :: `vj_verify_down_m6`

- **TERMINAL_DRAIN** `0x69b0` idx=205 vm_outstanding=1 lgkm_outstanding=1


## Notes

- The `x4/wait < 2.5` flag fires on every audited kernel family here: these kernels mix narrow scale/ushort loads, LDS/BAR0 work, and wider dwordx4 weight streams, so the kernel-wide ratio is below the streaming-MLP target even where individual loops are well pipelined.
- Terminal-drain flags are static CFG reachability diagnostics: a path to `s_endpgm` (or `s_barrier`) with a non-count-0 wait still outstanding is reported. They do not alter the existing strict-gate pass/fail verdicts (all audited HSACOs still PASS the standard strict gate).
- Quarter-rate `v_mul_lo_u32` counts match the existing strict-gate `MUL32` column (0–4 per kernel; no new occurrences were introduced).
