# Q8_0 -> signed W4 weight sensitivity scan (dense/Q8 projections)

Offline CPU run. No GPU, GPUQ, Pi, live service changes, model copies, or commits.
Base commit: `60b8abcc652fc5c7455b4640245aedd48ed9beef`.
Folder: `/srv/dev-bulk/builds/m5n/release/work/goal130/dense`.

## Scope

- Source: `/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf` read through a read-only `mmap`.
- Scanned every `Q8_0` tensor in the GGUF: **405 tensors**, 5,028,839,424 elements, 5,343,141,888 bytes on disk.
- Skipped all F32 tensors: router (`ffn_gate_inp.weight`), `indexer.proj.weight`, norms, biases, SSM scalars/conv1d, hyper-connection scalars, and other non-Q8 parameters.
- Skipped the 58 MXFP4 expert tensors (`blk.*.ffn_up_exps.weight`, `blk.*.ffn_down_exps.weight`); they are already 4-bit MXFP4, not Q8_0. Their `(nelems, 3)` shapes and type 39 were verified against the file bounds.
- `token_embd.weight` and `output.weight` are reported separately as global (layer `-1`) Q8 tensors; all per-layer rows carry their `blk.N` layer index and projection name.
- This is a **weight-space** cosine between the dequantized Q8_0 weights and the reconstructed signed-W4 weights. It is not an activation- or output-cosine scan.

## Methodology

GGUF `Q8_0` stores a block of 32 weights as a little-endian IEEE fp16 scale `d` followed by 32 signed int8 values `q`. The exact dequantized source weight is `w_j = d * q_j`.

For each 32-weight block (the GGUF native block, no cross-block pairing):

1. `maxabs = max_j |q_j|`. For an all-zero block, W4 is zero and contributes nothing to any sum.
2. Signed W4 code: `r_j = clamp(round_nearest_even(q_j * 7 / maxabs), -7, 7)` (symmetric signed 4-bit range `[-7, 7]`).
3. W4 scale: `d4 = fp16(d * maxabs / 7)`, stored as IEEE fp16 (round-to-nearest-even).
4. Reconstructed weight: `w4_j = d4 * r_j` (so W4 is a 32-weight group with fp16 scale and 4-bit signed codes).
5. Accumulate in C++ `double`: `dot += w_j*w4_j`, `n1 += w_j^2`, `n2 += w4_j^2`, `err2 += (w_j-w4_j)^2`.
6. `cosine = dot / sqrt(n1*n2)` (1.0 for an all-zero tensor; 0.0 if only one side is zero). `rel_l2 = sqrt(err2/n1)`.

Storage model for W4 bytes: 32 codes packed two per byte = 16 bytes, plus a 2-byte fp16 group scale = **18 bytes per 32 weights = 4.5 bits/weight**. Q8_0 is **34 bytes per 32 weights = 8.5 bits/weight** (the actual GGUF block size). `w4_bytes` in the CSV uses the 18-byte block. The raw nibble payload alone would be 16 bytes/block (4.0 bits/weight), without the scale.

Threshold decision: pass when `cosine >= 0.995`; all other tensors fail. No per-layer selection beyond that threshold is implied.

## Results at threshold 0.995

| Metric | Value |
|---|---:|
| Q8_0 tensors scanned | 405 |
| Pass (cosine >= 0.995) | **372 / 405** (91.9%) |
| Fail (cosine < 0.995) | **33 / 405** |
| Elements | 5,028,839,424 |
| Total Q8_0 bytes (all scanned) | 5,343,141,888 |
| All-W4 bytes (all scanned) | 2,828,722,176 |
| Pass-set Q8 bytes | 5,118,239,232 |
| Pass-set W4 bytes | 2,709,656,064 |
| Fail-set Q8 bytes | 224,902,656 |
| Fail-set W4 bytes (not used) | 119,066,112 |
| Hybrid bytes: W4 for pass + Q8 for fail | **2,934,558,720** |
| Savings all-W4 vs Q8 | 2,514,419,712 bytes (47.1%) |
| Savings hybrid vs Q8 | 2,408,583,168 bytes (45.1%) |
| Cosine min / p10 / median / max | 0.992969882 / 0.995026686 / 0.995237982 / 0.995540708 |

The narrow cosine spread (~0.9930 to ~0.9955) is expected for independent 32-weight block quantization: for roughly Gaussian blocks the max-to-RMS ratio is nearly constant, so the 4-bit quantization error relative to weight norm is nearly constant. The threshold split is therefore driven by small differences in block tails, not by a broad family-level gap.

### Pass/fail by projection

| Projection | Tensors | Pass | Fail | cos min | cos max | Q8 bytes | W4 bytes | Hybrid bytes (pass W4 + fail Q8) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `attn_k` | 41 | 39 | 2 | 0.993699078 | 0.995484464 | 970113024 | 513589248 | 514375680 |
| `attn_output` | 41 | 30 | 11 | 0.992969882 | 0.995447123 | 280756224 | 148635648 | 174587904 |
| `attn_v` | 41 | 39 | 2 | 0.994888347 | 0.995437820 | 488816640 | 258785280 | 266256384 |
| `ffn_down` | 4 | 1 | 3 | 0.994049319 | 0.995138373 | 160432128 | 84934656 | 141557760 |
| `ffn_down_shexp` | 29 | 27 | 2 | 0.994193784 | 0.995333229 | 387710976 | 205258752 | 217841664 |
| `ffn_latent_down` | 29 | 28 | 1 | 0.994980907 | 0.995307778 | 72695808 | 38486016 | 39665664 |
| `indexer.attn_k` | 9 | 4 | 5 | 0.994343210 | 0.995214354 | 3760128 | 1990656 | 2973696 |
| `ssm_alpha` | 32 | 25 | 7 | 0.994914615 | 0.995538112 | 2506752 | 1327104 | 1585152 |
| `attn_gate` | 32 | 32 | 0 | 0.995145097 | 0.995412262 | 160432128 | 84934656 | 84934656 |
| `attn_q` | 41 | 41 | 0 | 0.995121656 | 0.995412504 | 441188352 | 233570304 | 233570304 |
| `ffn_latent_up` | 29 | 29 | 0 | 0.995263563 | 0.995345409 | 72695808 | 38486016 | 38486016 |
| `ffn_up` | 4 | 4 | 0 | 0.995199631 | 0.995422273 | 160432128 | 84934656 | 84934656 |
| `ffn_up_shexp` | 29 | 29 | 0 | 0.995073992 | 0.995379623 | 387710976 | 205258752 | 205258752 |
| `indexer.attn_q_b` | 9 | 9 | 0 | 0.995211381 | 0.995423546 | 15040512 | 7962624 | 7962624 |
| `nextn.eh_proj` | 1 | 1 | 0 | 0.995540708 | 0.995540708 | 20054016 | 10616832 | 10616832 |
| `output` | 1 | 1 | 0 | 0.995033944 | 0.995033944 | 855638016 | 452984832 | 452984832 |
| `ssm_beta` | 32 | 32 | 0 | 0.995030328 | 0.995321410 | 7520256 | 3981312 | 3981312 |
| `token_embd` | 1 | 1 | 0 | 0.995329713 | 0.995329713 | 855638016 | 452984832 | 452984832 |

### Failing tensors (33)

| Layer | Projection | Tensor | Dims | Cosine | Q8 bytes | W4 bytes |
|---:|---|---|---|---:|---:|---:|
| 39 | `attn_output` | `blk.39.attn_output.weight` | 1536x3072 | 0.992969882 | 5013504 | 2654208 |
| 3 | `attn_k` | `blk.3.attn_k.weight` | 3072x256 | 0.993699078 | 835584 | 442368 |
| 7 | `attn_k` | `blk.7.attn_k.weight` | 3072x256 | 0.994034858 | 835584 | 442368 |
| 39 | `ffn_down` | `blk.39.ffn_down.weight` | 12288x3072 | 0.994049319 | 40108032 | 21233664 |
| 40 | `ffn_down_shexp` | `blk.40.ffn_down_shexp.weight` | 4096x3072 | 0.994193784 | 13369344 | 7077888 |
| 7 | `indexer.attn_k` | `blk.7.indexer.attn_k.weight` | 3072x128 | 0.994343210 | 417792 | 221184 |
| 22 | `indexer.attn_k` | `blk.22.indexer.attn_k.weight` | 3072x128 | 0.994539698 | 417792 | 221184 |
| 17 | `indexer.attn_k` | `blk.17.indexer.attn_k.weight` | 3072x128 | 0.994545658 | 417792 | 221184 |
| 38 | `ffn_down` | `blk.38.ffn_down.weight` | 12288x3072 | 0.994621821 | 40108032 | 21233664 |
| 12 | `indexer.attn_k` | `blk.12.indexer.attn_k.weight` | 3072x128 | 0.994708274 | 417792 | 221184 |
| 0 | `ffn_down` | `blk.0.ffn_down.weight` | 12288x3072 | 0.994714806 | 40108032 | 21233664 |
| 3 | `attn_v` | `blk.3.attn_v.weight` | 3072x256 | 0.994888347 | 835584 | 442368 |
| 37 | `attn_output` | `blk.37.attn_output.weight` | 1536x3072 | 0.994892873 | 5013504 | 2654208 |
| 38 | `attn_output` | `blk.38.attn_output.weight` | 1536x3072 | 0.994899350 | 5013504 | 2654208 |
| 18 | `ssm_alpha` | `blk.18.ssm_alpha.weight` | 3072x24 | 0.994914615 | 78336 | 41472 |
| 30 | `attn_output` | `blk.30.attn_output.weight` | 1536x3072 | 0.994939285 | 5013504 | 2654208 |
| 15 | `ssm_alpha` | `blk.15.ssm_alpha.weight` | 3072x24 | 0.994947643 | 78336 | 41472 |
| 23 | `ssm_alpha` | `blk.23.ssm_alpha.weight` | 3072x24 | 0.994948405 | 78336 | 41472 |
| 39 | `ssm_alpha` | `blk.39.ssm_alpha.weight` | 3072x24 | 0.994949172 | 78336 | 41472 |
| 35 | `attn_output` | `blk.35.attn_output.weight` | 1536x3072 | 0.994952717 | 5013504 | 2654208 |
| 16 | `ssm_alpha` | `blk.16.ssm_alpha.weight` | 3072x24 | 0.994953606 | 78336 | 41472 |
| 31 | `attn_output` | `blk.31.attn_output.weight` | 1536x3072 | 0.994957766 | 5013504 | 2654208 |
| 2 | `attn_output` | `blk.2.attn_output.weight` | 1536x3072 | 0.994960748 | 5013504 | 2654208 |
| 25 | `attn_output` | `blk.25.attn_output.weight` | 1536x3072 | 0.994965357 | 5013504 | 2654208 |
| 34 | `attn_output` | `blk.34.attn_output.weight` | 1536x3072 | 0.994966540 | 5013504 | 2654208 |
| 29 | `attn_output` | `blk.29.attn_output.weight` | 1536x3072 | 0.994977959 | 5013504 | 2654208 |
| 36 | `indexer.attn_k` | `blk.36.indexer.attn_k.weight` | 3072x128 | 0.994978496 | 417792 | 221184 |
| 37 | `ffn_down_shexp` | `blk.37.ffn_down_shexp.weight` | 4096x3072 | 0.994979709 | 13369344 | 7077888 |
| 14 | `ffn_latent_down` | `blk.14.ffn_latent_down.weight` | 3072x768 | 0.994980907 | 2506752 | 1327104 |
| 14 | `ssm_alpha` | `blk.14.ssm_alpha.weight` | 3072x24 | 0.994983622 | 78336 | 41472 |
| 20 | `ssm_alpha` | `blk.20.ssm_alpha.weight` | 3072x24 | 0.994993812 | 78336 | 41472 |
| 11 | `attn_v` | `blk.11.attn_v.weight` | 3072x4608 | 0.994994988 | 15040512 | 7962624 |
| 33 | `attn_output` | `blk.33.attn_output.weight` | 1536x3072 | 0.994997684 | 5013504 | 2654208 |

## Numerical tests

1. **C++ unit self-test** (`./scan --selftest`): PASS. Checks IEEE fp16 encode/decode (zero, signed zero, powers of two, 65504, min subnormal/tie-to-even, exact 0x3555), a hand-computed Q8_0->W4 block (d=1, q=[4,-4,2,0,1,-1,3,-3], verifying codes, reconstructed sums and cosine), all-zero block handling, and saturation at int8 +/-127/-128. Result: `selftest PASS` (see `selftest.log`).
2. **Independent Python/NumPy reference** (`python3 verify.py`): **21/21 PASS**. Parses the GGUF header independently, confirms all 1,075 tensor records, file size 55,182,847,168 bytes, exact data bounds for all 405 Q8_0 tensors, byte formulas `34`/`18` per 32-weight block, finite cosines in `[-1,1]`, and threshold flags. Recomputed W4 quantization and double-precision cosine from the mmap in NumPy for 7 real tensors (small and large: `blk.0.ssm_alpha`, `blk.0.ssm_beta`, `blk.7.indexer.attn_q_b`, `blk.7.attn_q`, `blk.7.ffn_up_shexp`, `blk.0.attn_output`, `blk.40.nextn.eh_proj`): small-tensor differences were 4.4e-16; the maximum difference over the large tensors was at the float64 accumulation-order level (about 5e-11) and passed a 1e-9 tolerance. See `verify.log`.
3. **Mmap/bounds test**: tensor offsets are relative to the aligned data start (19,248,416 bytes); every tensor's declared byte range was checked to fit inside the mapped file, and the maximum tensor end equals the file size exactly.
4. **Consistency tests**: all 405 Q8 rows are present once, pass flags match `cosine >= 0.995`, sums agree exactly with the C++ summary (Q8 5,343,141,888 B; all-W4 2,828,722,176 B; hybrid 2,934,558,720 B).

## Files and reproduction

- `scan.cpp` - C++17 mmap scanner and `--selftest`.
- `scan` - compiled scanner (`g++ -O3 -march=native -std=c++17 -Wall -Wextra -o scan scan.cpp`).
- `scan.csv` - all 405 per-layer/per-projection rows with `layer,projection,tensor,dims,nelems,q8_bytes,w4_bytes,cosine,pass_0_995,rel_l2,rmse_ratio`.
- `summary.json` - machine-readable totals, projection stats and failing-tensor list.
- `verify.py`, `verify.log` - independent NumPy verification (21/21 PASS).
- `selftest.log`, `run.log`, `run.out` - self-test and full scan logs.
- `make_report.py` - regenerates this report and `summary.json` from `scan.csv`.

Commands run in this folder:

```bash
g++ -O3 -march=native -std=c++17 -Wall -Wextra -o scan scan.cpp
./scan --selftest > selftest.log
./scan /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf scan.csv > run.out 2> run.log
python3 verify.py > verify.log 2>&1
python3 make_report.py
```

The full scan took 35.6 s wall time on CPU with one thread; peak memory is the read-only mapping plus small fixed buffers (no model bytes are copied).

## Full per-layer / per-projection table

| Layer | Projection | Tensor | Dims | Elements | Q8 B | W4 B | Cosine | >=0.995 | rel L2 |
|---:|---|---|---|---:|---:|---:|---:|:---:|---:|
| -1 | `output` | `output.weight` | 3072x262144 | 805306368 | 855638016 | 452984832 | 0.995033944 | PASS | 0.100059 |
| -1 | `token_embd` | `token_embd.weight` | 3072x262144 | 805306368 | 855638016 | 452984832 | 0.995329713 | PASS | 0.097034 |
| 0 | `attn_gate` | `blk.0.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995145097 | PASS | 0.098931 |
| 0 | `attn_k` | `blk.0.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995333729 | PASS | 0.096990 |
| 0 | `attn_output` | `blk.0.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.995078774 | PASS | 0.099602 |
| 0 | `attn_q` | `blk.0.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995327948 | PASS | 0.097056 |
| 0 | `attn_v` | `blk.0.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995338661 | PASS | 0.096945 |
| 0 | `ffn_down` | `blk.0.ffn_down.weight` | 12288x3072 | 37748736 | 40108032 | 21233664 | 0.994714806 | FAIL | 0.103585 |
| 0 | `ffn_up` | `blk.0.ffn_up.weight` | 3072x12288 | 37748736 | 40108032 | 21233664 | 0.995422152 | PASS | 0.096433 |
| 0 | `ssm_alpha` | `blk.0.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995538112 | PASS | 0.094838 |
| 0 | `ssm_beta` | `blk.0.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995321410 | PASS | 0.097126 |
| 1 | `attn_gate` | `blk.1.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995250856 | PASS | 0.097849 |
| 1 | `attn_k` | `blk.1.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995484464 | PASS | 0.095417 |
| 1 | `attn_output` | `blk.1.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.995249413 | PASS | 0.097864 |
| 1 | `attn_q` | `blk.1.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995404751 | PASS | 0.096257 |
| 1 | `attn_v` | `blk.1.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995349823 | PASS | 0.096822 |
| 1 | `ffn_down` | `blk.1.ffn_down.weight` | 12288x3072 | 37748736 | 40108032 | 21233664 | 0.995138373 | PASS | 0.099300 |
| 1 | `ffn_up` | `blk.1.ffn_up.weight` | 3072x12288 | 37748736 | 40108032 | 21233664 | 0.995422273 | PASS | 0.096393 |
| 1 | `ssm_alpha` | `blk.1.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995154921 | PASS | 0.098838 |
| 1 | `ssm_beta` | `blk.1.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995175315 | PASS | 0.098650 |
| 2 | `attn_gate` | `blk.2.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995320749 | PASS | 0.097132 |
| 2 | `attn_k` | `blk.2.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995452637 | PASS | 0.095748 |
| 2 | `attn_output` | `blk.2.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.994960748 | FAIL | 0.100792 |
| 2 | `attn_q` | `blk.2.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995304420 | PASS | 0.097298 |
| 2 | `attn_v` | `blk.2.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995325734 | PASS | 0.097075 |
| 2 | `ssm_alpha` | `blk.2.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995030662 | PASS | 0.100141 |
| 2 | `ssm_beta` | `blk.2.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995164275 | PASS | 0.098756 |
| 3 | `attn_k` | `blk.3.attn_k.weight` | 3072x256 | 786432 | 835584 | 442368 | 0.993699078 | FAIL | 0.113320 |
| 3 | `attn_output` | `blk.3.attn_output.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995433135 | PASS | 0.096215 |
| 3 | `attn_q` | `blk.3.attn_q.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995353412 | PASS | 0.097100 |
| 3 | `attn_v` | `blk.3.attn_v.weight` | 3072x256 | 786432 | 835584 | 442368 | 0.994888347 | FAIL | 0.102112 |
| 3 | `ffn_down_shexp` | `blk.3.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995299054 | PASS | 0.097582 |
| 3 | `ffn_latent_down` | `blk.3.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995156568 | PASS | 0.098814 |
| 3 | `ffn_latent_up` | `blk.3.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995345409 | PASS | 0.096867 |
| 3 | `ffn_up_shexp` | `blk.3.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995365156 | PASS | 0.096982 |
| 3 | `indexer.attn_k` | `blk.3.indexer.attn_k.weight` | 3072x128 | 393216 | 417792 | 221184 | 0.995102033 | PASS | 0.099374 |
| 3 | `indexer.attn_q_b` | `blk.3.indexer.attn_q_b.weight` | 3072x512 | 1572864 | 1671168 | 884736 | 0.995395191 | PASS | 0.096760 |
| 4 | `attn_gate` | `blk.4.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995290804 | PASS | 0.097433 |
| 4 | `attn_k` | `blk.4.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995311538 | PASS | 0.097226 |
| 4 | `attn_output` | `blk.4.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.995209379 | PASS | 0.098287 |
| 4 | `attn_q` | `blk.4.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995288055 | PASS | 0.097467 |
| 4 | `attn_v` | `blk.4.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995278670 | PASS | 0.097564 |
| 4 | `ffn_down_shexp` | `blk.4.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995223403 | PASS | 0.098394 |
| 4 | `ffn_latent_down` | `blk.4.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995163939 | PASS | 0.098747 |
| 4 | `ffn_latent_up` | `blk.4.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995339042 | PASS | 0.096946 |
| 4 | `ffn_up_shexp` | `blk.4.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995379623 | PASS | 0.096830 |
| 4 | `ssm_alpha` | `blk.4.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995259306 | PASS | 0.097747 |
| 4 | `ssm_beta` | `blk.4.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995030328 | PASS | 0.100052 |
| 5 | `attn_gate` | `blk.5.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995214973 | PASS | 0.098216 |
| 5 | `attn_k` | `blk.5.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995314074 | PASS | 0.097195 |
| 5 | `attn_output` | `blk.5.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.995156583 | PASS | 0.098817 |
| 5 | `attn_q` | `blk.5.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995251174 | PASS | 0.097847 |
| 5 | `attn_v` | `blk.5.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995253533 | PASS | 0.097822 |
| 5 | `ffn_down_shexp` | `blk.5.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995153969 | PASS | 0.099094 |
| 5 | `ffn_latent_down` | `blk.5.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995139464 | PASS | 0.098977 |
| 5 | `ffn_latent_up` | `blk.5.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995330931 | PASS | 0.097023 |
| 5 | `ffn_up_shexp` | `blk.5.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995312112 | PASS | 0.097594 |
| 5 | `ssm_alpha` | `blk.5.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995138538 | PASS | 0.098946 |
| 5 | `ssm_beta` | `blk.5.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995254333 | PASS | 0.097856 |
| 6 | `attn_gate` | `blk.6.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995302226 | PASS | 0.097319 |
| 6 | `attn_k` | `blk.6.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995279790 | PASS | 0.097553 |
| 6 | `attn_output` | `blk.6.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.995084468 | PASS | 0.099541 |
| 6 | `attn_q` | `blk.6.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995206798 | PASS | 0.098304 |
| 6 | `attn_v` | `blk.6.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995066071 | PASS | 0.099735 |
| 6 | `ssm_alpha` | `blk.6.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995097804 | PASS | 0.099401 |
| 6 | `ssm_beta` | `blk.6.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995155909 | PASS | 0.098846 |
| 7 | `attn_k` | `blk.7.attn_k.weight` | 3072x256 | 786432 | 835584 | 442368 | 0.994034858 | FAIL | 0.110297 |
| 7 | `attn_output` | `blk.7.attn_output.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995430505 | PASS | 0.096222 |
| 7 | `attn_q` | `blk.7.attn_q.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995383770 | PASS | 0.096775 |
| 7 | `attn_v` | `blk.7.attn_v.weight` | 3072x256 | 786432 | 835584 | 442368 | 0.995287084 | PASS | 0.098149 |
| 7 | `ffn_down_shexp` | `blk.7.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995333229 | PASS | 0.097247 |
| 7 | `ffn_latent_down` | `blk.7.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995131621 | PASS | 0.099070 |
| 7 | `ffn_latent_up` | `blk.7.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995335822 | PASS | 0.096967 |
| 7 | `ffn_up_shexp` | `blk.7.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995312969 | PASS | 0.097556 |
| 7 | `indexer.attn_k` | `blk.7.indexer.attn_k.weight` | 3072x128 | 393216 | 417792 | 221184 | 0.994343210 | FAIL | 0.106804 |
| 7 | `indexer.attn_q_b` | `blk.7.indexer.attn_q_b.weight` | 3072x512 | 1572864 | 1671168 | 884736 | 0.995211381 | PASS | 0.098609 |
| 8 | `attn_gate` | `blk.8.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995312798 | PASS | 0.097206 |
| 8 | `attn_k` | `blk.8.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995292224 | PASS | 0.097422 |
| 8 | `attn_output` | `blk.8.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.995223312 | PASS | 0.098136 |
| 8 | `attn_q` | `blk.8.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995253252 | PASS | 0.097828 |
| 8 | `attn_v` | `blk.8.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995273336 | PASS | 0.097620 |
| 8 | `ffn_down_shexp` | `blk.8.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995266607 | PASS | 0.097942 |
| 8 | `ffn_latent_down` | `blk.8.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995180268 | PASS | 0.098572 |
| 8 | `ffn_latent_up` | `blk.8.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995319450 | PASS | 0.097141 |
| 8 | `ffn_up_shexp` | `blk.8.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995361732 | PASS | 0.097046 |
| 8 | `ssm_alpha` | `blk.8.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995201514 | PASS | 0.098343 |
| 8 | `ssm_beta` | `blk.8.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995153341 | PASS | 0.098853 |
| 9 | `attn_gate` | `blk.9.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995270908 | PASS | 0.097645 |
| 9 | `attn_k` | `blk.9.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995253511 | PASS | 0.097824 |
| 9 | `attn_output` | `blk.9.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.995145462 | PASS | 0.098924 |
| 9 | `attn_q` | `blk.9.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995151237 | PASS | 0.098877 |
| 9 | `attn_v` | `blk.9.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995140676 | PASS | 0.098973 |
| 9 | `ffn_down_shexp` | `blk.9.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995184368 | PASS | 0.098789 |
| 9 | `ffn_latent_down` | `blk.9.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995242307 | PASS | 0.097938 |
| 9 | `ffn_latent_up` | `blk.9.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995318367 | PASS | 0.097147 |
| 9 | `ffn_up_shexp` | `blk.9.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995278105 | PASS | 0.097908 |
| 9 | `ssm_alpha` | `blk.9.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995116014 | PASS | 0.099215 |
| 9 | `ssm_beta` | `blk.9.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995108859 | PASS | 0.099285 |
| 10 | `attn_gate` | `blk.10.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995291321 | PASS | 0.097430 |
| 10 | `attn_k` | `blk.10.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995251575 | PASS | 0.097841 |
| 10 | `attn_output` | `blk.10.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.995109652 | PASS | 0.099293 |
| 10 | `attn_q` | `blk.10.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995151132 | PASS | 0.098871 |
| 10 | `attn_v` | `blk.10.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995212804 | PASS | 0.098244 |
| 10 | `ffn_down_shexp` | `blk.10.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995268033 | PASS | 0.097947 |
| 10 | `ffn_latent_down` | `blk.10.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995055091 | PASS | 0.099851 |
| 10 | `ffn_latent_up` | `blk.10.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995333932 | PASS | 0.096997 |
| 10 | `ffn_up_shexp` | `blk.10.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995313090 | PASS | 0.097558 |
| 10 | `ssm_alpha` | `blk.10.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995265462 | PASS | 0.097707 |
| 10 | `ssm_beta` | `blk.10.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995273758 | PASS | 0.097598 |
| 11 | `attn_gate` | `blk.11.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995256756 | PASS | 0.097789 |
| 11 | `attn_k` | `blk.11.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995239871 | PASS | 0.097964 |
| 11 | `attn_output` | `blk.11.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.995058785 | PASS | 0.099803 |
| 11 | `attn_q` | `blk.11.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995218791 | PASS | 0.098178 |
| 11 | `attn_v` | `blk.11.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.994994988 | FAIL | 0.100452 |
| 11 | `ssm_alpha` | `blk.11.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995057677 | PASS | 0.099759 |
| 11 | `ssm_beta` | `blk.11.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995168214 | PASS | 0.098694 |
| 12 | `attn_k` | `blk.12.attn_k.weight` | 3072x256 | 786432 | 835584 | 442368 | 0.995216575 | PASS | 0.098996 |
| 12 | `attn_output` | `blk.12.attn_output.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995438458 | PASS | 0.096335 |
| 12 | `attn_q` | `blk.12.attn_q.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995395895 | PASS | 0.096655 |
| 12 | `attn_v` | `blk.12.attn_v.weight` | 3072x256 | 786432 | 835584 | 442368 | 0.995437820 | PASS | 0.096767 |
| 12 | `ffn_down_shexp` | `blk.12.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995217241 | PASS | 0.098457 |
| 12 | `ffn_latent_down` | `blk.12.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995152816 | PASS | 0.098863 |
| 12 | `ffn_latent_up` | `blk.12.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995318121 | PASS | 0.097141 |
| 12 | `ffn_up_shexp` | `blk.12.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995321323 | PASS | 0.097466 |
| 12 | `indexer.attn_k` | `blk.12.indexer.attn_k.weight` | 3072x128 | 393216 | 417792 | 221184 | 0.994708274 | FAIL | 0.103301 |
| 12 | `indexer.attn_q_b` | `blk.12.indexer.attn_q_b.weight` | 3072x512 | 1572864 | 1671168 | 884736 | 0.995399138 | PASS | 0.096783 |
| 13 | `attn_gate` | `blk.13.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995289486 | PASS | 0.097456 |
| 13 | `attn_k` | `blk.13.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995237982 | PASS | 0.097983 |
| 13 | `attn_output` | `blk.13.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.995151436 | PASS | 0.098877 |
| 13 | `attn_q` | `blk.13.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995241229 | PASS | 0.097946 |
| 13 | `attn_v` | `blk.13.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995160275 | PASS | 0.098783 |
| 13 | `ffn_down_shexp` | `blk.13.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995232694 | PASS | 0.098346 |
| 13 | `ffn_latent_down` | `blk.13.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995026686 | PASS | 0.100143 |
| 13 | `ffn_latent_up` | `blk.13.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995309011 | PASS | 0.097241 |
| 13 | `ffn_up_shexp` | `blk.13.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995315808 | PASS | 0.097558 |
| 13 | `ssm_alpha` | `blk.13.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995021928 | PASS | 0.100078 |
| 13 | `ssm_beta` | `blk.13.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995084391 | PASS | 0.099559 |
| 14 | `attn_gate` | `blk.14.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995358353 | PASS | 0.096740 |
| 14 | `attn_k` | `blk.14.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995255052 | PASS | 0.097809 |
| 14 | `attn_output` | `blk.14.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.995186828 | PASS | 0.098509 |
| 14 | `attn_q` | `blk.14.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995172926 | PASS | 0.098648 |
| 14 | `attn_v` | `blk.14.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995176786 | PASS | 0.098611 |
| 14 | `ffn_down_shexp` | `blk.14.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995220737 | PASS | 0.098457 |
| 14 | `ffn_latent_down` | `blk.14.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.994980907 | FAIL | 0.100589 |
| 14 | `ffn_latent_up` | `blk.14.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995326225 | PASS | 0.097065 |
| 14 | `ffn_up_shexp` | `blk.14.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995294839 | PASS | 0.097801 |
| 14 | `ssm_alpha` | `blk.14.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.994983622 | FAIL | 0.100618 |
| 14 | `ssm_beta` | `blk.14.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995221381 | PASS | 0.098155 |
| 15 | `attn_gate` | `blk.15.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995308585 | PASS | 0.097252 |
| 15 | `attn_k` | `blk.15.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995178382 | PASS | 0.098593 |
| 15 | `attn_output` | `blk.15.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.995126423 | PASS | 0.099119 |
| 15 | `attn_q` | `blk.15.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995121656 | PASS | 0.099175 |
| 15 | `attn_v` | `blk.15.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995172079 | PASS | 0.098656 |
| 15 | `ffn_down_shexp` | `blk.15.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995276783 | PASS | 0.097928 |
| 15 | `ffn_latent_down` | `blk.15.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995071849 | PASS | 0.099680 |
| 15 | `ffn_latent_up` | `blk.15.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995315379 | PASS | 0.097168 |
| 15 | `ffn_up_shexp` | `blk.15.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995350388 | PASS | 0.097234 |
| 15 | `ssm_alpha` | `blk.15.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.994947643 | FAIL | 0.100956 |
| 15 | `ssm_beta` | `blk.15.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995234514 | PASS | 0.098029 |
| 16 | `attn_gate` | `blk.16.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995368603 | PASS | 0.096630 |
| 16 | `attn_k` | `blk.16.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995228270 | PASS | 0.098083 |
| 16 | `attn_output` | `blk.16.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.995086392 | PASS | 0.099521 |
| 16 | `attn_q` | `blk.16.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995208875 | PASS | 0.098277 |
| 16 | `attn_v` | `blk.16.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995162465 | PASS | 0.098757 |
| 16 | `ssm_alpha` | `blk.16.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.994953606 | FAIL | 0.100837 |
| 16 | `ssm_beta` | `blk.16.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995209937 | PASS | 0.098266 |
| 17 | `attn_k` | `blk.17.attn_k.weight` | 3072x256 | 786432 | 835584 | 442368 | 0.995368133 | PASS | 0.097269 |
| 17 | `attn_output` | `blk.17.attn_output.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995443355 | PASS | 0.096412 |
| 17 | `attn_q` | `blk.17.attn_q.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995403531 | PASS | 0.096671 |
| 17 | `attn_v` | `blk.17.attn_v.weight` | 3072x256 | 786432 | 835584 | 442368 | 0.995384369 | PASS | 0.096673 |
| 17 | `ffn_down_shexp` | `blk.17.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995232299 | PASS | 0.098316 |
| 17 | `ffn_latent_down` | `blk.17.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995096219 | PASS | 0.099428 |
| 17 | `ffn_latent_up` | `blk.17.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995300653 | PASS | 0.097321 |
| 17 | `ffn_up_shexp` | `blk.17.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995342215 | PASS | 0.097265 |
| 17 | `indexer.attn_k` | `blk.17.indexer.attn_k.weight` | 3072x128 | 393216 | 417792 | 221184 | 0.994545658 | FAIL | 0.104858 |
| 17 | `indexer.attn_q_b` | `blk.17.indexer.attn_q_b.weight` | 3072x512 | 1572864 | 1671168 | 884736 | 0.995330316 | PASS | 0.097410 |
| 18 | `attn_gate` | `blk.18.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995326956 | PASS | 0.097062 |
| 18 | `attn_k` | `blk.18.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995248851 | PASS | 0.097870 |
| 18 | `attn_output` | `blk.18.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.995134335 | PASS | 0.099040 |
| 18 | `attn_q` | `blk.18.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995250141 | PASS | 0.097854 |
| 18 | `attn_v` | `blk.18.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995245364 | PASS | 0.097907 |
| 18 | `ffn_down_shexp` | `blk.18.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995245195 | PASS | 0.098196 |
| 18 | `ffn_latent_down` | `blk.18.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995270019 | PASS | 0.097648 |
| 18 | `ffn_latent_up` | `blk.18.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995305291 | PASS | 0.097270 |
| 18 | `ffn_up_shexp` | `blk.18.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995329486 | PASS | 0.097425 |
| 18 | `ssm_alpha` | `blk.18.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.994914615 | FAIL | 0.101150 |
| 18 | `ssm_beta` | `blk.18.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995179625 | PASS | 0.098617 |
| 19 | `attn_gate` | `blk.19.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995412262 | PASS | 0.096178 |
| 19 | `attn_k` | `blk.19.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995258735 | PASS | 0.097771 |
| 19 | `attn_output` | `blk.19.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.995199067 | PASS | 0.098380 |
| 19 | `attn_q` | `blk.19.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995237043 | PASS | 0.097990 |
| 19 | `attn_v` | `blk.19.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995300566 | PASS | 0.097338 |
| 19 | `ffn_down_shexp` | `blk.19.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995300115 | PASS | 0.097614 |
| 19 | `ffn_latent_down` | `blk.19.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995046022 | PASS | 0.099938 |
| 19 | `ffn_latent_up` | `blk.19.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995309120 | PASS | 0.097250 |
| 19 | `ffn_up_shexp` | `blk.19.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995376602 | PASS | 0.096904 |
| 19 | `ssm_alpha` | `blk.19.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995035460 | PASS | 0.100159 |
| 19 | `ssm_beta` | `blk.19.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995238296 | PASS | 0.097958 |
| 20 | `attn_gate` | `blk.20.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995357615 | PASS | 0.096747 |
| 20 | `attn_k` | `blk.20.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995212908 | PASS | 0.098241 |
| 20 | `attn_output` | `blk.20.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.995133201 | PASS | 0.099049 |
| 20 | `attn_q` | `blk.20.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995167505 | PASS | 0.098712 |
| 20 | `attn_v` | `blk.20.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995267367 | PASS | 0.097681 |
| 20 | `ffn_down_shexp` | `blk.20.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995202396 | PASS | 0.098644 |
| 20 | `ffn_latent_down` | `blk.20.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995307778 | PASS | 0.097262 |
| 20 | `ffn_latent_up` | `blk.20.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995298853 | PASS | 0.097341 |
| 20 | `ffn_up_shexp` | `blk.20.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995335880 | PASS | 0.097359 |
| 20 | `ssm_alpha` | `blk.20.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.994993812 | FAIL | 0.100500 |
| 20 | `ssm_beta` | `blk.20.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995151890 | PASS | 0.098883 |
| 21 | `attn_gate` | `blk.21.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995351763 | PASS | 0.096807 |
| 21 | `attn_k` | `blk.21.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995232544 | PASS | 0.098039 |
| 21 | `attn_output` | `blk.21.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.995018113 | PASS | 0.100222 |
| 21 | `attn_q` | `blk.21.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995189640 | PASS | 0.098479 |
| 21 | `attn_v` | `blk.21.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995077372 | PASS | 0.099621 |
| 21 | `ssm_alpha` | `blk.21.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995035429 | PASS | 0.100085 |
| 21 | `ssm_beta` | `blk.21.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995198797 | PASS | 0.098385 |
| 22 | `attn_k` | `blk.22.attn_k.weight` | 3072x256 | 786432 | 835584 | 442368 | 0.995384237 | PASS | 0.097052 |
| 22 | `attn_output` | `blk.22.attn_output.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995436006 | PASS | 0.096496 |
| 22 | `attn_q` | `blk.22.attn_q.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995412504 | PASS | 0.096511 |
| 22 | `attn_v` | `blk.22.attn_v.weight` | 3072x256 | 786432 | 835584 | 442368 | 0.995329395 | PASS | 0.097293 |
| 22 | `ffn_down_shexp` | `blk.22.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995246906 | PASS | 0.098208 |
| 22 | `ffn_latent_down` | `blk.22.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995080091 | PASS | 0.099595 |
| 22 | `ffn_latent_up` | `blk.22.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995297799 | PASS | 0.097351 |
| 22 | `ffn_up_shexp` | `blk.22.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995361899 | PASS | 0.097124 |
| 22 | `indexer.attn_k` | `blk.22.indexer.attn_k.weight` | 3072x128 | 393216 | 417792 | 221184 | 0.994539698 | FAIL | 0.104891 |
| 22 | `indexer.attn_q_b` | `blk.22.indexer.attn_q_b.weight` | 3072x512 | 1572864 | 1671168 | 884736 | 0.995423546 | PASS | 0.096667 |
| 23 | `attn_gate` | `blk.23.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995367710 | PASS | 0.096634 |
| 23 | `attn_k` | `blk.23.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995264880 | PASS | 0.097705 |
| 23 | `attn_output` | `blk.23.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.995205473 | PASS | 0.098321 |
| 23 | `attn_q` | `blk.23.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995214773 | PASS | 0.098219 |
| 23 | `attn_v` | `blk.23.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995143984 | PASS | 0.098946 |
| 23 | `ffn_down_shexp` | `blk.23.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995217399 | PASS | 0.098525 |
| 23 | `ffn_latent_down` | `blk.23.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995214845 | PASS | 0.098226 |
| 23 | `ffn_latent_up` | `blk.23.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995285161 | PASS | 0.097476 |
| 23 | `ffn_up_shexp` | `blk.23.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995347528 | PASS | 0.097297 |
| 23 | `ssm_alpha` | `blk.23.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.994948405 | FAIL | 0.100947 |
| 23 | `ssm_beta` | `blk.23.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995159538 | PASS | 0.098796 |
| 24 | `attn_gate` | `blk.24.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995382586 | PASS | 0.096486 |
| 24 | `attn_k` | `blk.24.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995272086 | PASS | 0.097629 |
| 24 | `attn_output` | `blk.24.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.995164269 | PASS | 0.098731 |
| 24 | `attn_q` | `blk.24.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995239661 | PASS | 0.097964 |
| 24 | `attn_v` | `blk.24.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995287772 | PASS | 0.097464 |
| 24 | `ffn_down_shexp` | `blk.24.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995192266 | PASS | 0.098759 |
| 24 | `ffn_latent_down` | `blk.24.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995099569 | PASS | 0.099399 |
| 24 | `ffn_latent_up` | `blk.24.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995292536 | PASS | 0.097416 |
| 24 | `ffn_up_shexp` | `blk.24.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995273963 | PASS | 0.098011 |
| 24 | `ssm_alpha` | `blk.24.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995148521 | PASS | 0.098946 |
| 24 | `ssm_beta` | `blk.24.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995210604 | PASS | 0.098264 |
| 25 | `attn_gate` | `blk.25.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995352279 | PASS | 0.096802 |
| 25 | `attn_k` | `blk.25.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995249958 | PASS | 0.097859 |
| 25 | `attn_output` | `blk.25.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.994965357 | FAIL | 0.100741 |
| 25 | `attn_q` | `blk.25.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995201309 | PASS | 0.098359 |
| 25 | `attn_v` | `blk.25.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995246639 | PASS | 0.097897 |
| 25 | `ffn_down_shexp` | `blk.25.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995008613 | PASS | 0.100663 |
| 25 | `ffn_latent_down` | `blk.25.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995290280 | PASS | 0.097440 |
| 25 | `ffn_latent_up` | `blk.25.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995294424 | PASS | 0.097382 |
| 25 | `ffn_up_shexp` | `blk.25.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995073992 | PASS | 0.100130 |
| 25 | `ssm_alpha` | `blk.25.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995206840 | PASS | 0.098289 |
| 25 | `ssm_beta` | `blk.25.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995221885 | PASS | 0.098171 |
| 26 | `attn_gate` | `blk.26.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995364146 | PASS | 0.096683 |
| 26 | `attn_k` | `blk.26.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995254218 | PASS | 0.097820 |
| 26 | `attn_output` | `blk.26.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.995023101 | PASS | 0.100163 |
| 26 | `attn_q` | `blk.26.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995186838 | PASS | 0.098508 |
| 26 | `attn_v` | `blk.26.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995143553 | PASS | 0.098942 |
| 26 | `ssm_alpha` | `blk.26.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995069690 | PASS | 0.099678 |
| 26 | `ssm_beta` | `blk.26.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995209025 | PASS | 0.098259 |
| 27 | `attn_k` | `blk.27.attn_k.weight` | 3072x256 | 786432 | 835584 | 442368 | 0.995435651 | PASS | 0.096660 |
| 27 | `attn_output` | `blk.27.attn_output.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995431759 | PASS | 0.096574 |
| 27 | `attn_q` | `blk.27.attn_q.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995398502 | PASS | 0.096684 |
| 27 | `attn_v` | `blk.27.attn_v.weight` | 3072x256 | 786432 | 835584 | 442368 | 0.995113036 | PASS | 0.099564 |
| 27 | `ffn_down_shexp` | `blk.27.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995221558 | PASS | 0.098506 |
| 27 | `ffn_latent_down` | `blk.27.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995245840 | PASS | 0.097903 |
| 27 | `ffn_latent_up` | `blk.27.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995300400 | PASS | 0.097342 |
| 27 | `ffn_up_shexp` | `blk.27.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995355359 | PASS | 0.097265 |
| 27 | `indexer.attn_k` | `blk.27.indexer.attn_k.weight` | 3072x128 | 393216 | 417792 | 221184 | 0.995145456 | PASS | 0.098965 |
| 27 | `indexer.attn_q_b` | `blk.27.indexer.attn_q_b.weight` | 3072x512 | 1572864 | 1671168 | 884736 | 0.995422084 | PASS | 0.096490 |
| 28 | `attn_gate` | `blk.28.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995280822 | PASS | 0.097544 |
| 28 | `attn_k` | `blk.28.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995239731 | PASS | 0.097963 |
| 28 | `attn_output` | `blk.28.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.995003927 | PASS | 0.100354 |
| 28 | `attn_q` | `blk.28.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995163741 | PASS | 0.098749 |
| 28 | `attn_v` | `blk.28.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995098111 | PASS | 0.099411 |
| 28 | `ffn_down_shexp` | `blk.28.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995163294 | PASS | 0.099067 |
| 28 | `ffn_latent_down` | `blk.28.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995236148 | PASS | 0.098001 |
| 28 | `ffn_latent_up` | `blk.28.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995296268 | PASS | 0.097366 |
| 28 | `ffn_up_shexp` | `blk.28.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995356306 | PASS | 0.097217 |
| 28 | `ssm_alpha` | `blk.28.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995023161 | PASS | 0.100167 |
| 28 | `ssm_beta` | `blk.28.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995101487 | PASS | 0.099388 |
| 29 | `attn_gate` | `blk.29.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995317288 | PASS | 0.097165 |
| 29 | `attn_k` | `blk.29.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995276837 | PASS | 0.097584 |
| 29 | `attn_output` | `blk.29.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.994977959 | FAIL | 0.100626 |
| 29 | `attn_q` | `blk.29.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995217480 | PASS | 0.098190 |
| 29 | `attn_v` | `blk.29.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995224500 | PASS | 0.098115 |
| 29 | `ffn_down_shexp` | `blk.29.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995114689 | PASS | 0.099588 |
| 29 | `ffn_latent_down` | `blk.29.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995108678 | PASS | 0.099298 |
| 29 | `ffn_latent_up` | `blk.29.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995306258 | PASS | 0.097267 |
| 29 | `ffn_up_shexp` | `blk.29.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995310584 | PASS | 0.097648 |
| 29 | `ssm_alpha` | `blk.29.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995145854 | PASS | 0.098944 |
| 29 | `ssm_beta` | `blk.29.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995236041 | PASS | 0.097957 |
| 30 | `attn_gate` | `blk.30.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995284414 | PASS | 0.097500 |
| 30 | `attn_k` | `blk.30.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995250512 | PASS | 0.097855 |
| 30 | `attn_output` | `blk.30.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.994939285 | FAIL | 0.101010 |
| 30 | `attn_q` | `blk.30.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995221400 | PASS | 0.098148 |
| 30 | `attn_v` | `blk.30.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995179593 | PASS | 0.098578 |
| 30 | `ffn_down_shexp` | `blk.30.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995111106 | PASS | 0.099601 |
| 30 | `ffn_latent_down` | `blk.30.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995101566 | PASS | 0.099376 |
| 30 | `ffn_latent_up` | `blk.30.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995308304 | PASS | 0.097253 |
| 30 | `ffn_up_shexp` | `blk.30.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995279876 | PASS | 0.097979 |
| 30 | `ssm_alpha` | `blk.30.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995083722 | PASS | 0.099558 |
| 30 | `ssm_beta` | `blk.30.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995263084 | PASS | 0.097684 |
| 31 | `attn_gate` | `blk.31.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995298033 | PASS | 0.097358 |
| 31 | `attn_k` | `blk.31.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995263979 | PASS | 0.097713 |
| 31 | `attn_output` | `blk.31.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.994957766 | FAIL | 0.100832 |
| 31 | `attn_q` | `blk.31.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995175202 | PASS | 0.098626 |
| 31 | `attn_v` | `blk.31.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995166001 | PASS | 0.098724 |
| 31 | `ssm_alpha` | `blk.31.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995126111 | PASS | 0.099093 |
| 31 | `ssm_beta` | `blk.31.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995182948 | PASS | 0.098544 |
| 32 | `attn_k` | `blk.32.attn_k.weight` | 3072x256 | 786432 | 835584 | 442368 | 0.995379191 | PASS | 0.097211 |
| 32 | `attn_output` | `blk.32.attn_output.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995435218 | PASS | 0.096388 |
| 32 | `attn_q` | `blk.32.attn_q.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995368867 | PASS | 0.097050 |
| 32 | `attn_v` | `blk.32.attn_v.weight` | 3072x256 | 786432 | 835584 | 442368 | 0.995251866 | PASS | 0.098172 |
| 32 | `ffn_down_shexp` | `blk.32.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995140296 | PASS | 0.099299 |
| 32 | `ffn_latent_down` | `blk.32.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995088501 | PASS | 0.099514 |
| 32 | `ffn_latent_up` | `blk.32.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995293547 | PASS | 0.097390 |
| 32 | `ffn_up_shexp` | `blk.32.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995313811 | PASS | 0.097643 |
| 32 | `indexer.attn_k` | `blk.32.indexer.attn_k.weight` | 3072x128 | 393216 | 417792 | 221184 | 0.995214354 | PASS | 0.098214 |
| 32 | `indexer.attn_q_b` | `blk.32.indexer.attn_q_b.weight` | 3072x512 | 1572864 | 1671168 | 884736 | 0.995395137 | PASS | 0.096685 |
| 33 | `attn_gate` | `blk.33.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995312183 | PASS | 0.097210 |
| 33 | `attn_k` | `blk.33.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995266612 | PASS | 0.097685 |
| 33 | `attn_output` | `blk.33.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.994997684 | FAIL | 0.100424 |
| 33 | `attn_q` | `blk.33.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995214449 | PASS | 0.098222 |
| 33 | `attn_v` | `blk.33.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995163771 | PASS | 0.098742 |
| 33 | `ffn_down_shexp` | `blk.33.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995083149 | PASS | 0.099882 |
| 33 | `ffn_latent_down` | `blk.33.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995114040 | PASS | 0.099247 |
| 33 | `ffn_latent_up` | `blk.33.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995297035 | PASS | 0.097351 |
| 33 | `ffn_up_shexp` | `blk.33.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995350362 | PASS | 0.097342 |
| 33 | `ssm_alpha` | `blk.33.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995198277 | PASS | 0.098360 |
| 33 | `ssm_beta` | `blk.33.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995225538 | PASS | 0.098080 |
| 34 | `attn_gate` | `blk.34.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995311360 | PASS | 0.097229 |
| 34 | `attn_k` | `blk.34.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995276630 | PASS | 0.097584 |
| 34 | `attn_output` | `blk.34.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.994966540 | FAIL | 0.100735 |
| 34 | `attn_q` | `blk.34.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995219288 | PASS | 0.098174 |
| 34 | `attn_v` | `blk.34.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995197457 | PASS | 0.098396 |
| 34 | `ffn_down_shexp` | `blk.34.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995042104 | PASS | 0.100304 |
| 34 | `ffn_latent_down` | `blk.34.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995162797 | PASS | 0.098751 |
| 34 | `ffn_latent_up` | `blk.34.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995301971 | PASS | 0.097312 |
| 34 | `ffn_up_shexp` | `blk.34.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995364533 | PASS | 0.097238 |
| 34 | `ssm_alpha` | `blk.34.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995081471 | PASS | 0.099512 |
| 34 | `ssm_beta` | `blk.34.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995235902 | PASS | 0.097989 |
| 35 | `attn_gate` | `blk.35.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995316228 | PASS | 0.097171 |
| 35 | `attn_k` | `blk.35.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995265453 | PASS | 0.097699 |
| 35 | `attn_output` | `blk.35.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.994952717 | FAIL | 0.100881 |
| 35 | `attn_q` | `blk.35.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995201002 | PASS | 0.098364 |
| 35 | `attn_v` | `blk.35.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995182663 | PASS | 0.098548 |
| 35 | `ssm_alpha` | `blk.35.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995101596 | PASS | 0.099295 |
| 35 | `ssm_beta` | `blk.35.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995192851 | PASS | 0.098447 |
| 36 | `attn_k` | `blk.36.attn_k.weight` | 3072x256 | 786432 | 835584 | 442368 | 0.995358950 | PASS | 0.096939 |
| 36 | `attn_output` | `blk.36.attn_output.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995434078 | PASS | 0.096301 |
| 36 | `attn_q` | `blk.36.attn_q.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995319935 | PASS | 0.097557 |
| 36 | `attn_v` | `blk.36.attn_v.weight` | 3072x256 | 786432 | 835584 | 442368 | 0.995115705 | PASS | 0.099493 |
| 36 | `ffn_down_shexp` | `blk.36.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995009568 | PASS | 0.100600 |
| 36 | `ffn_latent_down` | `blk.36.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995187254 | PASS | 0.098487 |
| 36 | `ffn_latent_up` | `blk.36.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995278601 | PASS | 0.097565 |
| 36 | `ffn_up_shexp` | `blk.36.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995297158 | PASS | 0.097793 |
| 36 | `indexer.attn_k` | `blk.36.indexer.attn_k.weight` | 3072x128 | 393216 | 417792 | 221184 | 0.994978496 | FAIL | 0.100617 |
| 36 | `indexer.attn_q_b` | `blk.36.indexer.attn_q_b.weight` | 3072x512 | 1572864 | 1671168 | 884736 | 0.995341877 | PASS | 0.097355 |
| 37 | `attn_gate` | `blk.37.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995320078 | PASS | 0.097137 |
| 37 | `attn_k` | `blk.37.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995255775 | PASS | 0.097802 |
| 37 | `attn_output` | `blk.37.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.994892873 | FAIL | 0.101465 |
| 37 | `attn_q` | `blk.37.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995232932 | PASS | 0.098034 |
| 37 | `attn_v` | `blk.37.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995213170 | PASS | 0.098238 |
| 37 | `ffn_down_shexp` | `blk.37.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.994979709 | FAIL | 0.100871 |
| 37 | `ffn_latent_down` | `blk.37.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995254488 | PASS | 0.097802 |
| 37 | `ffn_latent_up` | `blk.37.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995299196 | PASS | 0.097334 |
| 37 | `ffn_up_shexp` | `blk.37.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995280751 | PASS | 0.097939 |
| 37 | `ssm_alpha` | `blk.37.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995190687 | PASS | 0.098401 |
| 37 | `ssm_beta` | `blk.37.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995201081 | PASS | 0.098355 |
| 38 | `attn_gate` | `blk.38.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995305967 | PASS | 0.097286 |
| 38 | `attn_k` | `blk.38.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995261977 | PASS | 0.097736 |
| 38 | `attn_output` | `blk.38.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.994899350 | FAIL | 0.101408 |
| 38 | `attn_q` | `blk.38.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995241226 | PASS | 0.097947 |
| 38 | `attn_v` | `blk.38.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995264685 | PASS | 0.097708 |
| 38 | `ffn_down` | `blk.38.ffn_down.weight` | 12288x3072 | 37748736 | 40108032 | 21233664 | 0.994621821 | FAIL | 0.104560 |
| 38 | `ffn_up` | `blk.38.ffn_up.weight` | 3072x12288 | 37748736 | 40108032 | 21233664 | 0.995285320 | PASS | 0.098025 |
| 38 | `ssm_alpha` | `blk.38.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.995163090 | PASS | 0.098711 |
| 38 | `ssm_beta` | `blk.38.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995187977 | PASS | 0.098497 |
| 39 | `attn_gate` | `blk.39.attn_gate.weight` | 3072x1536 | 4718592 | 5013504 | 2654208 | 0.995231050 | PASS | 0.098050 |
| 39 | `attn_k` | `blk.39.attn_k.weight` | 3072x9216 | 28311552 | 30081024 | 15925248 | 0.995243690 | PASS | 0.097925 |
| 39 | `attn_output` | `blk.39.attn_output.weight` | 1536x3072 | 4718592 | 5013504 | 2654208 | 0.992969882 | FAIL | 0.119045 |
| 39 | `attn_q` | `blk.39.attn_q.weight` | 3072x3072 | 9437184 | 10027008 | 5308416 | 0.995237085 | PASS | 0.097990 |
| 39 | `attn_v` | `blk.39.attn_v.weight` | 3072x4608 | 14155776 | 15040512 | 7962624 | 0.995176024 | PASS | 0.098619 |
| 39 | `ffn_down` | `blk.39.ffn_down.weight` | 12288x3072 | 37748736 | 40108032 | 21233664 | 0.994049319 | FAIL | 0.110182 |
| 39 | `ffn_up` | `blk.39.ffn_up.weight` | 3072x12288 | 37748736 | 40108032 | 21233664 | 0.995199631 | PASS | 0.098953 |
| 39 | `ssm_alpha` | `blk.39.ssm_alpha.weight` | 3072x24 | 73728 | 78336 | 41472 | 0.994949172 | FAIL | 0.100889 |
| 39 | `ssm_beta` | `blk.39.ssm_beta.weight` | 3072x72 | 221184 | 235008 | 124416 | 0.995193852 | PASS | 0.098455 |
| 40 | `attn_k` | `blk.40.attn_k.weight` | 3072x256 | 786432 | 835584 | 442368 | 0.995383124 | PASS | 0.097375 |
| 40 | `attn_output` | `blk.40.attn_output.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.995447123 | PASS | 0.096354 |
| 40 | `attn_q` | `blk.40.attn_q.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995397043 | PASS | 0.096901 |
| 40 | `attn_v` | `blk.40.attn_v.weight` | 3072x256 | 786432 | 835584 | 442368 | 0.995375793 | PASS | 0.097380 |
| 40 | `ffn_down_shexp` | `blk.40.ffn_down_shexp.weight` | 4096x3072 | 12582912 | 13369344 | 7077888 | 0.994193784 | FAIL | 0.108504 |
| 40 | `ffn_latent_down` | `blk.40.ffn_latent_down.weight` | 3072x768 | 2359296 | 2506752 | 1327104 | 0.995270937 | PASS | 0.097643 |
| 40 | `ffn_latent_up` | `blk.40.ffn_latent_up.weight` | 768x3072 | 2359296 | 2506752 | 1327104 | 0.995263563 | PASS | 0.097703 |
| 40 | `ffn_up_shexp` | `blk.40.ffn_up_shexp.weight` | 3072x4096 | 12582912 | 13369344 | 7077888 | 0.995375721 | PASS | 0.097011 |
| 40 | `indexer.attn_k` | `blk.40.indexer.attn_k.weight` | 3072x128 | 393216 | 417792 | 221184 | 0.995180657 | PASS | 0.098571 |
| 40 | `indexer.attn_q_b` | `blk.40.indexer.attn_q_b.weight` | 3072x512 | 1572864 | 1671168 | 884736 | 0.995415661 | PASS | 0.096844 |
| 40 | `nextn.eh_proj` | `blk.40.nextn.eh_proj.weight` | 6144x3072 | 18874368 | 20054016 | 10616832 | 0.995540708 | PASS | 0.094774 |
