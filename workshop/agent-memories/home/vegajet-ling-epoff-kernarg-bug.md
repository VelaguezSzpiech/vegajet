---
name: vegajet-ling-epoff-kernarg-bug
description: "Ling F3/W01 garbage root cause — KFD enqueued the 24 B VM slot for epoff>=0 standalone kernels (kda_post/ffn_post); fixed offline 2026-12-14, not yet GPU-verified"
metadata:
  node_type: memory
  type: project
  originSessionId: <uuid>
  modified: 2026-12-14T22:57:38.277Z
---

Root cause confirmed offline 2026-12-14 (/tmp/vj-opus-w01-kda-fix/SUMMARY.md): `KfdBackend::enqueue_launches` never reads `TokenLaunch::kernarg` (only MockBackend does); a launch without `direct_kernarg` gets `ka + i*32` (24 B VM slot). `vj_ling_kda_post_q8` / `vj_ling_ffn_post_q8` (epoch offset `epoff >= 0`) had `direct_kernarg == nullptr`, so they saw rows=k=tile_rows=n=epoch=0 and silently returned — zero KDA output, MoE `$x` never written. The w01 "85.9 tok/s" was measured with those kernels doing no work, so it is NOT a real number.

Fix = `w01_parity_fix.patch` (stacks on /tmp/w01_clean.patch): always set direct_kernarg, patch per-token epoch into the host struct too (`RankState::ar_epoch_mirror_host`). Also fixed a latent race: kda_post residual loop read reduce_tile's inline-asm stores after a barrier with no vmcnt(0) — residual now added in the reducing thread.

**Why:** any future by-value struct with per-token fields must patch the HOST bytes (direct_kernarg) — device `kva` copies are invisible on KFD.

**How to apply:** live check = `vj_vm_plan_probe --straight --launches` shows no "standalone WITHOUT direct struct"; then coherence + re-measure tok/s. Related: [[vegajet-offline-kernel-gating]].
