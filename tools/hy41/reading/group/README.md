# R02 paired prompt experts

This private candidate loads two genuine gfx906 HIP kernels through the existing C++20 KFD module registry. It leaves all original module files intact. The launch shape, expert IDs, token order, FP32 scratch layout, router, reduction order and KV storage remain unchanged. The intended gain is fewer IQ4_XS weight reads when consecutive two-row tasks use the same expert.

## Algorithm

The 128-row prompt planner preserves the nibble accumulation order of each 64-row half. On layers using IQ4_XS, a residue of one or two tokens in a half belongs to the interleaved class. Two residues of two generate adjacent T2 tasks for the same expert. The first workgroup computes both outputs from one packed weight stream and stores them at the original offsets. The neighboring workgroup skips the fused task. A singleton still computes two tokens. Residues summing to three retain one T2 and one T1. Combining them would also change the upper IQ3_S kernel on some layers and needs a separate experiment.

The kernel does not reorder expert choices. The direct T4 route is ineligible for lossless use. Its low/high nibble order changed 3,773 of 4,608 sampled FP32 values in the CPU negative control.

## Device and host status

The following files are under `$DEV_BULK/builds/hy41/cert-1229-1229/raw/boot1511`.

| Evidence | Result |
|---|---|
| `r02-emu-v7.log`, `r02-emu-v7-san.log` | CPU fast and ASan/UBSan matched all 933,888 output words in 96 cells, 8,208 independent scalar FMA checks and 8,190 ownership masks. The 82,722,816 elided bytes are a logical count on synthetic routes. |
| `r02-plan-v1.log` | 451 actual planner executions with synthetic routes, 105 registration faults rejected and the 80-byte host/device argument contract. The 128-row dispatch builder selected 12 up and 23 down launches, leaving 297 expert launches unchanged in a full 41-layer pass. |
| `r02-gate-v7.log`, `r02-gate-v7-audit.log` | TheRock gfx906 ISA passed the strict gate and required audit. Up uses 38 VGPRs and 100 SGPRs in 22,584 bytes. Down uses 40 VGPRs and 88 SGPRs in 22,620 bytes. Both have zero scratch, zero LDS, zero hazards and a checked terminal drain. |
| `r02-gate-v7-original*.log` | The ROCm 6.4.1 alternative passed the same ISA and rounding-mode checks but has a distinct binary identity. |
| `r02-full-control-*.log`, `r02-obj-v1.log` | Whole-module recompilation changed 66 of 70 unrelated function bodies under ROCm 6.4.1 with the default or fast contraction settings, and all 70 with contraction off. The object audit independently checked dynamic and static symbols, descriptors, entry offsets, AMDGPU metadata, code lengths and all 70 untouched functions under the two-symbol overlay. |
| `r02-native-a-v2/result.json` | Private host `d9a289e533d8e3facb10379d0c29176a56753bfc48e3d41073cda783a893c295`, runtime `1b78701dee3451c6c58dbc018f9c043f4d1c360186fca7296400b83d087b2a48`. Unsealed and offline only. |

The full-density stress plan had 512 pairs in 1,024 T2 tasks. Uniformly sampled routes over 512 experts produced 1,238 pairs across 10,216 T2 tasks in 32 trials. At a population of 16 there were zero T2 tasks. These synthetic distributions establish reachability. They cannot establish production hit rate or speed. The CPU oracle uses explicit source expressions with `-ffp-contract=on -mfma`. A separate unsafe CPU fast-contraction build changed the stock result against the scalar oracle. HIP objects are checked independently under the original device contraction mode.

## Reproduction and rollback

Use the campaign environment for the pinned thermal90 tree, private `DEV_BULK` and compiler paths. Run from the isolated checkout. Choose fresh output names on each run. Each heavy command must take its own project slot.

```bash
P=/srv/dev/projects/hy41-flash
Q=tools/hy41/reading/group
Z="$DEV_BULK/builds/hy41/cert-1229-1229/raw/boot1511"
export TMPDIR="$Z" HY41_HEAT_AUDIT=1
"$P/heavy.sh" bash "$Q/prove.sh" "$Z/r02-proof-repeat"
"$P/heavy.sh" python3 -B "$Q/native.py" "$Z/r02-native-repeat" "$Z/r02-proof-repeat/rock/paired.hsaco"
```

The build pins the full stock expert code object and adds only `vj_hy41_prefill_r02.hsaco` to the prompt manifest. TheRock emits digest `a73ba2e861ec9d774d1eb39d513094656f60e8ea7d78da2c091059120cbdfd69`. The loader checks both stock and paired descriptors on every rank before queue startup and refuses an unexpected shape or partial substitution. At VJ_CODE_VRAM=1 the separate executable mapping takes 61,440 bytes per rank outside the prompt scratch arena. Include it in a real capacity check. The runtime changes are limited to the host, prompt manifest and additional code object.

Rollback uses the intact baseline runtime and its original manifest. The paired runtime has not been installed, sealed for live use, timed or certified. Measured routing, target logits, rank decisions, tool output, packed-cache equality, real memory traffic, long prompts and A/B/A throughput all remain hardware gates.
