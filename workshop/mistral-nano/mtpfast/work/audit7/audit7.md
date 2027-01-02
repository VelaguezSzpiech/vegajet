# Independent audit — round 7, `fcb23d9`

**No confirmed P0.** The default fast MTP path is suitable for local use. Strict release qualification remains incomplete.

## Ranked findings

### P1-1 — Strict compiler policy still fails

**High confidence; independently reproduced.**

- `ops/kernels/m5n/vj_m5n_ar.hiph:36,105` — two prohibited inline-assembly load sites.
- `ops/kernels/m5n/vj_m5n_moe.hip:9` — `vj_m5n_moe_up` contains two flat loads, at ISA addresses `0x3c10` and `0x3c68`.
- `ops/kernels/hsaco_gates.txt:1178,1200,1219–1220` — four stream kernels require VGPR waivers.

These are qualification failures, **not demonstrated wrong output**.

### P2-1 — Checker strengthened but still falsely certifies incomplete coverage

**High confidence; reproduced.**

`tests/m5n_fast_emu/requests.py:41–46,51–54`

The three round-6 negative cases now fail correctly. However, the checker still accepts:

- Only raw and fast-gated results retained, with **zero multi-row verifications**.
- Every `fast-k3` result removed.
- Every draft-test confirmation removed.
- A verification count and its corresponding fast-forward count both decremented.
- Every `draft_screen` flag cleared.

The expected variant set is inferred from surviving records. Require an explicit expected matrix and reconcile verification counters with `k_hist`.

### P2-2 — New legacy guard rejects an existing diagnostic path

**High confidence; static control-flow finding.**

`tools/m5n/vj_m5n_engine.cpp:576,983,1246,2355,2370–2383`  
`tools/m5n/m5n_spec_engine.inc:57–68`

`--mtp-probe` with more than four probe rows enters the unmerged path for the attention-only draft block. The new guard rejects it despite that block not needing GDP kernels. This happens **after printing the result**, before saving diagnostic taps.

Additionally, a later non-speculative unmerged request can create an empty `finals` file before encountering the legacy guard (`:2297–2305`). The original speculative validation-order defect is closed, but this new rejection is late.

### P2-3 — Build switch is not strictly opt-in

**High confidence; reproduced.**

`tools/m5n/build_engine.sh:15`

`${LEGACY:+...}` also builds GDP with `LEGACY=0`. Reusing an output directory can retain an old legacy object. Neither affects default runtime dispatch.

## 1. Round-6 fixes — PARTIAL PASS

| Finding | Verdict |
|---|---|
| P1-1 mixed arithmetic | **Closed.** Both merge flags required for MTP, regardless of fast mode. |
| P2-1 checker | **Partially closed.** Remaining false positives above. |
| P2-2 parser and validation order | **Closed for the reported cases.** |

`tools/m5n/vj_m5n_engine.cpp:2291–2293` checks effective inherited settings before warm-up and output creation.

Both CPU unit tests passed. Independent parser tests rejected **192/192** raw-control cases, including controls immediately following backslashes.

## 2. Legacy dispatch and manifest — PASS

**High confidence.** No unchecked route to an unloaded legacy kernel found.

`vj_m5n_engine.cpp:358–363,1243–1265,1444–1447,1876–1881`

All four optional GDP handles are behind the same runtime guard. Wider normal prefills use separately loaded GDP-prefill kernels. Missing legacy objects fail during loading (`m5n_hsa.hpp:221–226`).

Independent gate results on `../t5/*.co`:

| Metric | Result |
|---|---:|
| Objects passing | **24/24** |
| Kernel entries | 106 |
| Distinct symbols | 103 |
| Manifest failures | **0** |
| Waiver entries | 6 |
| Distinct waived symbols | 4 |
| LDS ISA scanner passes | 24/24 |
| Private scratch / SGPR spills | 0 |

Waiver ceilings: `fmv` 62, `gemv_set` 58, `gemv_set_f32` 62, `gemv_set_m_f32` 67. One stale-waiver warning remains because `gemv_set` uses 45 VGPR in `set.co` but 58 in `set4.co`.

Both draft-head classifications are now correctly `stream`.

## 3. Inline assembly — builtin exists, but not a drop-in polling replacement

**High confidence; independently compiled offline with TheRock 7.12, Clang 22, gfx906, `-O3`.**

- `__builtin_nontemporal_load` on an address-space-1 lane-dependent 64-bit pointer emitted exactly `global_load_dwordx2 ... glc slc`.
- A naive polling loop was optimized away, **even with a volatile-qualified pointer**.
- A compiler signal fence retained the repeated 64-bit loads in my probe. A uniform 32-bit flag load could still become a scalar load.
- `__builtin_amdgcn_raw_buffer_load_b64` and `_b32` with cache-control argument `3` emitted tracked `buffer_load_dwordx2` and `buffer_load_dword` with `glc slc` in fenced polling probes.
- Atomic acquire loads emitted `glc`, not both modifiers.

The current assembly is defensible for precise polling semantics. It uses early-clobber outputs, a memory clobber and an immediate `vmcnt(0)`, confirmed in the shipped ISA. The usual untracked outstanding-load hazard is therefore substantially mitigated.

**Real residual risk — theoretical:** an eight-byte peer write exposing a fresh tag with stale payload could silently corrupt a sum (`vj_m5n_ar.hiph:25–45`). Cache modifiers and wait counters do not establish peer-write atomicity. A careless builtin substitution could additionally cause stale polling or timeouts.

## 4. Fitness and release

### (a) Local owner use — PASS

All 24 shipped code objects are byte-identical to their `t4` counterparts. I independently reconciled the existing logs:

| Evidence | Matching generated IDs | Fast multi-row verifies |
|---|---:|---:|
| `../t4.log` | 8,000/8,000 | 4,210 |
| `../t4_64.log` | 8,000/8,000 | 4,210 |
| `../long4.log` | 1,200/1,200 | 620 |

Use the specified merged, half, cells, overlap, BF16-router, screened greedy configuration with equal down tuning. Keep chunks at most 32. Near-capacity parity at 32,768 context remains untested. Peer-cell atomicity and exceptional driver recovery remain inherited assumptions.

No GPU or engine execution was performed in this audit.

### (b) Strict release — FAIL

The manifest passes with waivers. The strict source/ISA policy still rejects inline global loads and two flat operations. Unwaived stream-register limits are also exceeded. These do not invalidate the measured token parity.

LOCAL USE: PASS

RELEASE: FAIL
