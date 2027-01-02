# Qwen4-35B-A3B UD3.5 · VegaJet TP=3 MI50 · 29 Dec 2026

**Keep the installed ablit XL + Q8_0 engram. None of the six remote mains is a safe drop-in.**
XL changes no expert bandwidth and makes the output scan larger. M/S offer little traffic relief for new kernels.
IQ4_XS is the first substantial routed-weight reduction, not a demonstrated speedup. IQ4_NL engram is a host-capacity option.
Read-only source, local GGUF header and log audit; remote counts supplied by requester. No GPU measurements or model changes.

## What was measured (ms, exact mode)

`swarm/mri/trace_parts.csv`: sum of corrected critical_path_us / 1000, not three card times added together.
`export.py` chooses the critical card between exchanges and calibrates stamps to plain card time. These are historical traces,
**not** a component profile of the Dec 29 binary. Decode has zero drafts. Prefill is the only traced read, 32 tokens/chunk.

|part|118K × 1|118K × 30|2,477-token prefill / chunk|
|---|---:|---:|---:|
|linear attention|0.8920|3.9011|4.0705|
|full attention|1.3283|3.3338|3.3884|
|four-stream mixing|1.0108|1.8242|3.7662|
|router|0.3961|0.8054|1.5507|
|expert up / down incl. shared|0.8422 combined|2.7902 / 1.9852|4.2499 / 3.1031|
|exchange + wait|1.0827|2.9616|4.2515|
|output head|0.2345|0.7153|0.0092|
|rest (of which ngram)|0.0780 (0.0679)|0.5926 (0.4409)|0.6781 (0.6717)|
|**card total**|**5.8646**|**18.9094**|**25.0676**|
|plain wall (`steps.csv`)|5.940 full1|19.016 rows13|25.328 mri_short|

`trace_layers.csv`: 1-chat slots_full includes down. At 2.5K, decode card totals 5.6869 / 26.7885 (different runs).
`HANDOFF.md`: warm 118K ablit cert, no heat pauses: 1×1 **6.09**, 1×4 **9.98** (301.7 tok/s), 30×1 **19.41**,
30×1 60 s **19.99**; Dec 29 shared live test **20.61** vs 20.58. HTTP retest incl. pauses 325 / 32 tok/s/chat (1 / 30).
`mri_short.log`: 1,254 tok/s plain prefill. Live 118K cold read 160–180 s; restore 0.47 s is not prefill.
No current 118K prefill breakdown. At 19.41 ms, 70 tok/s needs −5.124 ms, more than the traced 4.7754 ms expert pair.

## Loader and live TP layout

Sources under `shared/tools/q4/` and `shared/ops/kernels/q4/`: `q4_abi.hpp:20–142,612–633`, `q4_gguf_repack.hpp`,
`q4_gguf_load.hpp:545–975`, `vj_q4_serve.cpp:33–43`, `q4_runtime.hpp:1211–1507,2146–2169,2480–2498`.
- Certified KV_SPLIT: ranks 0/1/2 get FF 160/192/160 (not default 192/160/160), linear QK 5/6/5, V 10/12/10,
  full Q 8/0/8, KV 1/0/1; middle has zero-output placeholder and split index. V heads reordered. `ssm_out` assumes Q8_0.
- Every rank owns all 256 expert IDs, top 8/token. Gate+up concatenated by local FF rows, down sliced by FF columns;
  same split for shared. F32 router/shared gate replicated, as are HC mixers, BF16 PLE projections and split-scan index matrices.
- GGUF → device bytes/256 weights: Q4_K 144→160, Q5_K 176→192, Q6_K 210→224, Q8_0 272→272, BF16 512→512.
  Per 32: 16 B nibbles + 0/4/8 B high bits + 4 B half2 (scale,−min or two Q6 scales); Q8 32 B + 2 B scale.
  BF16 direct; F32/F16 vectors → F32. ABI plain Q4 is not IQ4. General matrix loader support ≠ every kernel supports it.
- `vj_q4_moe.hip` handles routing/plain paths; `vj_q4_kquant.hip`, `vj_q4_moe_grp.hip` and stream dispatch specialize K formats.
  Loader tests only gate==Q5 else Q4 (assumes same up), down==Q6 else Q5. Unsupported IQ or Q4 down can be **misread**,
  not cleanly rejected. Shared Q8 main / Q5 draft; fast branches assume particular combinations. No native IQ expert ABI.

## Derived weight traffic, not measured HBM transactions

Counterfactual comparison: retain local block 40, embeddings, head and non-routed weights; change only blocks 0–39 routed MoE.
Subtract one draft triplet from remote counts: Q5/Q5/Q5 for XL through IQ4, Q4/Q4/Q4 for Q3/Q2 (assumption; verify by name).
Use actual K repacks above; assume **new** kernels reading compact IQ4_XS / IQ3_S / IQ3_XXS at 136 / 110 / 98 B per 256.
T = sum of bytes/256 over 120 matrices. For uniform U distinct experts/layer read once, rank bytes = T × 8 × FF × U;
VRAM uses U=256. For actual routes sum each layer’s T_l × U_l instead. U=8 exact at 1; 85→105 models handoff drift at 30.
Positive Δ = saving. Rank 1 is largest MoE shard; ranks 0,2 each read 5/6 of it. Decimal 1 TB/s → 10⁹ B/ms per rank.

|UD variant|T|VRAM Δ MiB 0/1/2|rank 1 B/step, 1|rank 1 B/step, 30 (85→105)|Δ ms 1 / 30 (85→105)|
|---|---:|---:|---:|---:|---:|
|local or new XL|22272|0/0/0|273678336|2907832320→3592028160|0 / 0|
|Q4_K_M|20864|440/528/440|256376832|2724003840→3364945920|.0173 / .1838→.2271|
|Q4_K_S|20096|680/816/680|246939648|2623733760→3241082880|.0267 / .2841→.3509|
|IQ4_XS|17280|1560/1872/1560|212336640|2256076800→2786918400|.0613 / .6518→.8051|
|Q3_K_XL|16032|1950/2340/1950|197001216|2093137920→2585640960|.0767 / .8147→1.0064|
|Q2_K_XL|12656|3005/3606/3005|155516928|1652367360→2041159680|.1182 / 1.2555→1.5509|

For prefill 32, U≤256; at U=256 rank 1 one-pass Δ ms in table order: 0, .5536, .8556, 1.9629, 2.4537, 3.7812.
Baseline cross-check: count main HC incl. output, router+gate, index, PLE key/value, linear, full projections and shared once
(exclude placeholder, norms, conv, state and KV): 1,038,281,728 / 968,910,848 / 1,038,281,728 B. Add routed and head passes:
1×1 = 1,414,695,936 / 1,390,938,112 / 1,414,638,592 B; 30×1 U=85 = 3,758,173,184 / 4,173,441,024 / 3,758,058,496 B.
These are payload models. Tiling, repeated tasks, L2, row ownership, route changes and nonweight traffic prevent exact HBM or wall Δ.

### gfx906 cost and other differences

- `dot32_kquant` / `q4_dev.hiph`: **eight v_dot4_i32_i8 per 32**, not v_dot8_i32_i4. Activations are int8 with group sums.
  IQ4_XS needs 32 nonlinear 16-entry mappings/32 plus scale unpack; IQ3_S needs eight 4-value grid decodes/32 plus signs/scales;
  XXS uses different grid/sign encoding. Packed permutes or cached tables can amortize this, not eliminate it. No measured IQ cycles.
- At U=85 extra critical time beyond .184/.284/.652/.815/1.255 ms respectively erases the table's modeled gain, before head changes.
  Expanding IQ to 272 B/256 at load instead gives rank 1 routed savings **−288 / 0 / −2208 / −2208 / −3888 MiB** (layout scenario only).
- M/S require IQ4 up. IQ4 also needs Q4 down; Q3 adds IQ3_S; Q2 needs XXS up and S/XS down. Q2 main shared Q8→Q5 alone
  saves 11.71875/14.0625/11.71875 MiB useful weights (rank 1 .01475 ms/pass); loader also allocates concatenated copies.
  IQ4's attention histogram mixes shapes; Q6 dense dispatch and hardwired Q8 paths need verification. Whole-file GB/3 is invalid.

### XL head, ablation and drafts

- Local header confirms IQ4_NL token rows (1,152 B) and Q6_K output (1,792 B device). XL Q8 rows both 2,176 B:
  +254,279,680 host bytes. `HostTables` treats non-IQ4 tokens as BF16, so Q8 needs a decoder and raw-input/draft changes.
- Vocabulary 82,784/82,784/82,752. XL full head adds 31,789,056/31,789,056/31,776,768 B, +.03179 ms/pass on rank 1.
  At 30 `mix_head15` Q6 scans twice vs generic Q8 M8 four times: 296,697,856→720,551,936 B/rank 1 (+.42385 ms peak model).
  Q8 avoids Q6 unpack. No measured net latency. Prefill head usually only at prompt end. M's Q5/Q8 roles need names; no Q5 LM dispatch.
- `q4_draft_vocab.hpp`: default Q6-only 98,304+320 compact rows. Losing that copy offsets XL head growth: net VRAM **savings**
  27,160,576/27,160,576/27,058,176 B but rank 1 draft scan 58,949,632→180,137,984 B. No drafting at 30 chats.
- Owner requires all **78 gbuzhf refusal tensors** in unsloth base (revision 3260a77d6f04), retaining Dec 7 MTP. Stock UD3.5 fails.
  Preserve by name/shape/type and hash, recount any overlapping replacements. No donor manifest verified here. Loader requires entire
  blk.40 incl. nextn and experts, not just six MTP tensors. Recheck draft acceptance, strict quality, exact vs own target and parked state.
  DFlash2 is on hold, not the live MTP path; no evidence of compatible draft taps/weights or acceptance for these targets.

## Engram is not a GPU-resident 21.76 GB tensor

Local header 160,003,584 × 128. Q8_0 / Q5_1 / IQ4_NL rows 136/96/72 B; payload 21,760,487,424 / 15,360,344,064 /
11,520,258,048 B. IQ4 saves **10,240,229,376 B** SSD and resident host payload, **0 table VRAM**. `q4_table_ram.hpp` privately
loads the file if RAM permits, otherwise mmap/page cache. At 2 GB/s ~5.12 s less cold sequential I/O; no warm SSD reads expected.
16 lookups/token: 2,176→1,152 B, saving 1,024 B single, 30,720 B at 30, 32,768 B/prefill chunk (120.832 MB/118K).
At 12 GB/s a matching packed transfer saves only .000085/.00256 ms per link at 1/30; single and prefill normally expand to
8,192 B FP32/token unchanged. `q4_xchg.hpp` raw >8 requires IQ4_NL tokens + Q8 PLE; host non-Q8 fallback assumes BF16.
Both alternatives need correct strides/decoders; preserve raw path or lose its benefit. Ngram trace includes projections, not just lookup.
No justified warm latency or quality gain from smaller rows alone. No repo edits, device access or queue operations.
