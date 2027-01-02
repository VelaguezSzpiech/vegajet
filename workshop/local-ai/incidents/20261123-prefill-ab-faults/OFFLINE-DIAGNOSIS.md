# Offline diagnosis of the 2026-11-23 22:25 / 22:27 faults (no GPU used)

## Why job 2 launched after the first trip
The queue was a plain shell loop over gpurun.sh, and gpurun.sh never looked at the guard latch. The TRIPPED file was the
acknowledged stale one from 19:25 (the guard logs "latch already set, first cause preserved" and does not rewrite it), so
neither the file nor anything in the launcher changed at 22:25. Fixed launcher: .claude/tools/gpurun.sh + gpuqueue.sh in
the vegajet checkout (latch check after the GPU lock and before launch, again after the job; a trip, a kernel fault line or
a lock failure cancels the rest of the queue). Exercised with dummy jobs, no GPU opened.

## Incident 1 (--pf-fa2, GPU 1 = <pci-48>)
- Fault: "no-retry page fault ... Faulty UTCL2 client ID: SQC (inst)", page 0x0000ffffffbf0000, PERMISSION_FAULTS 0xb, RW 0.
  4 s later "Queue preemption failed", "Failed to evict process queues", GPU reset.
- 0x0000ffffffbf0000 = 2^48 - 0x410000: the reserved top of the GPU VA space, not a VegaJet allocation (arenas, mailboxes,
  code objects and the CWSR save area all come from Runtime::reserve_va and sit far below). A wave fetched instructions from
  the trap-handler region: it took an exception or a preemption trap. The kernel object address / symbol binding is therefore
  NOT the first suspect; something inside the running kernel (or a queue eviction while it ran) raised the trap.
- Host binding vs metadata (vj_prefill_fa2_quant_f32q_kernel): kernarg_segment_size 64 = host FlKA (6 pointers + 4 u32),
  no hidden args, no relocations, no s_swappc/s_setpc/s_getpc, private segment 0, LDS 19,968 B, 61 VGPR, max WG 256.
  Launch: grid (M*256, 1, 1), block 256, as documented in the kernel header (x = ceil(M*G/16) WGs, y = n_kv_local = 1).
  Nothing wrong found in the binding.
- Instructions that appear in FA2 and in NO kernel that has ever been dispatched on this rig:
  `v_pk_add_f16` (FA2 only) and `v_dot2_f32_f16` (16 uses; the only other user is vj_gemm_f16_fdot2_tiled_kernel, which
  Ornith never dispatches). Hypothesis A: one of them raises an illegal-instruction exception on Vega 20 hardware.
  Hypothesis B: a queue eviction arrived while the 19,968 B-LDS kernel ran and the context-save trap could not start.
  Not decidable offline. The log was block-buffered, so even "FA2 was running" is an inference (it is the only thing the
  run added, and hybrid/prefill prompts are the first M >= 16 batches).

## Incident 2 (--pf-gemm 64, both GPUs)
- Faults are data faults (client TCP) at 0x00007b96ac78c000 / 0x00007b8f38cf7000, then GPU 0 reset. The job started 1 minute
  after GPU 1's reset, so stale state is possible.
- But the GEMM module is also the only module that uses `buffer_load_dword/x2/x4` (raw buffer loads through
  __builtin_amdgcn_make_buffer_rsrc(p, 0, 0x7FFFFFFF, 0x00027000) + 32-bit offsets); every kernel that has run clean uses
  global_load. The tiled Gate+Up kernel in the same file has 10 of them. Addressing through a buffer resource has never been
  exercised on this rig; kernarg sizes match the host (56 = 5 pointers + 4 u32).
- vj_prefill_moe_gu_iq2s_tiled_kernel (kernarg 336) and vj_prefill_gdn_splitv_batch_kernel (kernarg 392) carry 256 B of
  hidden kernargs beyond their explicit arguments; check that the runtime fills them before either is dispatched.

## Order of work after the reboot
Known-good dispatch through the harness -> one-instruction probes (v_pk_add_f16, v_dot2_f32_f16) -> FA2 with reference output.
GEMM: either rebuild its loads on global_load or probe a single buffer_load first. GDN candidates have no new instruction
classes (no buffer loads, no fdot2) and can go first.
