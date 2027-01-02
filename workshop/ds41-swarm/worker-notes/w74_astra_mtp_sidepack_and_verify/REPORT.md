# W74 — DS4.1 Flash 1214: MTP overlay and gfx906 verify

**First trial:** retain the existing PMC dispatch, change only GU4/GU6 to `hsaco/vj_ds41_verify_pmc_gu{4,6}.hsaco` and GU12 to `rank6/vj_ds41_verify_pmc_gu12.hsaco`. Keep the incumbent DOWN12 stripe. **Do not bulk-copy the directory.** The installed M12 binaries are not builds of the repository sources. Test the overlay independently. No device runs, measured speedup, model-token parity, or improved acceptance are claimed.

All work staged in `/srv/dev-bulk/vj-ds41-swarm/w74_astra_mtp_sidepack_and_verify`. Read-only source reference `../repo` HEAD `df41fc7a4126dfd6ebb8e08fce09f70786cbd05a`. CPU and offline compilers only. No base pack changes.

## 1. Overlay

* `patches/0001-*` is the original W71 packer patch, checked against this checkout. `layer_of` can fail while leaving `layer=0`; requiring `has_layer` prevents filtering and renumbering MTP through the backbone's keep list. The filter runs after packed FP4 normalization; `--only-prefix mtp.` keeps weights and companion scales. The full prefix alone has no backbone keep list, so an MTP-only conversion alone is not a regression test of the guard. W71's full-pack logs show dropped tensors 30,516 → 29,760 and reindexed tensors 16,716 → 16,320. W71's CPU fixture tests remapping, not a complete three-stage overlay. Its single-expert pack cannot be deployed.
* `patches/0002-mtp-runtime-overlay.patch` adds `VEGAJET_MTP_OVERLAY=<dir>` to `WeightStreamer::open_pack`, **before** aliases are made. `bringup::open_and_plan` copies this index before lowering; upload reopens the same view. No new read backend, merged disk manifest, symlinks, path substitution or duplicated base payload. W71's offline symlink builder is a separate alternative; do not stack both. Empty/unset means no overlay. The patch also corrects the pack-shard origin for `locate` and ordinary reads: `pack_span` already made offsets shard-relative. A second addition of the virtual base was wrong on later shards. This correction applies to multi-shard packs even without the env var; single-shard offsets stay identical.
* The view removes **all** 396 old MTP routed entries, including slot numbers above 127. Adds 1,152 entries with virtual offsets after the entire base payload. 18,110 → 18,866 entries. Only `mtp.{0,1,2}.ffn.experts.{0..127}.w{1,2,3}.weight` changes. All 82 other MTP entries stay on base, including BF16 routers and FP32 biases. The loader checks checkpoint path, shard count, architecture, rotation, router/bias geometry, exact ID/role sets, Q3 g64 format, dimensions, guard-inclusive lengths, offsets, shard boundaries and duplicates. Side non-experts must already exist and are ignored; ten legit `.scale` entries have no drafter flag. The name lookup is rebuilt, not just the entry vector. `pack.json` and manifest-only sizing still describe the base. Source paths are an identity check, **not** payload authentication. Use a trusted, immutable side, verify hashes and keep the environment fixed through plan and upload. No hot toggle.
* `logs/side_dry`: actual source conversion without output completed, 2,401 source tensors → 1,168 converted + 66 verbatim, **6,454,399,624 B**. `logs/{rebuild-manifest,write-index,verify-index}`: offline metadata plan reconciles every range. `tmp/metadata_only/` has no payload; never deploy it. Only ~1.1 GiB was free here, so no full side shard was written. Expert bytes alone: 5,945,444,352. Additional logical Q3 image bytes over the old 44: 3,901,697,856 total, ~1.21 GiB/rank for equal TP3 before repacking, padding, transcodes or replicas. Recheck real allocation/headroom before enabling.

### Operator handoff (not run here)

Apply 0001 and 0002 in an isolated checkout and rebuild packer and engine. From this work directory, with `PACKER` pointing to the patched build and `SIDE` a **new** path on a volume with >=7 GiB free:

```bash
SRC=$MNT/e/models-test/deepseek-v4.1-flash-1214
BASE=$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d
bash make_side.sh "$PACKER" "$SRC" "$SIDE"
(cd "$SIDE" && sha256sum -c SHA256SUMS)
export VEGAJET_MTP_OVERLAY="$SIDE" VJ_DS41_DSPARK=1
# Use the original BASE as model argument. Roll back by unsetting the overlay and restarting.
```

Important W71/W72 command correction: **do not use `--write-index` on the first write**. It loads an existing pack.json, reconstructs the index and returns. `make_side.sh` writes first, then indexes, verifies index and pack, and hashes. Never combine `--dry-run` with `--out` for safety: in this source `out_dir` controls opening/truncation. Do not use `--recipe d` (no such preset), a keep list, or FWHT.

### CPU evidence

`bash cpu.sh build && bash cpu.sh` compiled the patched converter and streamer and C++17 tests, linking existing CPU archives. `tmp/test_mtp_overlay "$BASE" tmp/fresh_fixture --plan tmp/metadata_only` uses the real base read-only, two sparse test shards in reverse ID order with tagged Q3 code and metadata reads, and separately the real prefix-filtered index over a sparse placeholder for the plan. `logs/overlay_final`: 44 → 128 all three stages, nine aliases, all 1,152 locations, unchanged other offsets, **plan experts=128, missing=0, errors=0** with DSpark on. Wrong group, duplicate, foreign namespace, shifted offset and missing role all rejected. No claim that placeholder bytes constitute usable weights or that the full engine was rebuilt. A real payload test and VRAM preflight are still required.

## 2. Verify: shorten the activation fill before the WG barrier

**Highest-priority drop-in hypothesis:** parallelize the GU singleton's five Q8 stripes over five half-waves. The old loader used just 32 lanes and two serial bursts, 15 x4 source loads on that wave. Each new loader lane issues three x4 loads for one 48-byte block, across 160 lanes (three waves); same 7,680 logical bytes, one publication barrier, same LDS records, weight addresses, dot/FMA order, reductions and stores. This targets time waiting for the slowest loader, not a 5× bandwidth saving. GU4/6 also use 32 rather than 16 loaders per active owner in multi-owner fills. The projection loop still dominates bytes; no attribution of whole-step latency is possible from static ISA. Expect the largest benefit when singleton groups dominate; measure route histograms.

**Baseline trap:** `logs/identities` shows the GU4/GU6/DOWN6 builds match the existing `build-gpu/hsaco` files. GU12 instead matches W63 `rank6.hsaco` and DOWN12 W61 `stripe.hsaco`. File equality does not prove which object a running process loaded. `rank6/build.sh` reproduced the GU12 incumbent byte-for-byte before changing only its singleton loader (`rank6/singleton.patch` relative to W63, not a repo patch). Static x4 loads 27 → 19, DS b128 writes 17 → 9; dot4 272 and barrier sites 13 unchanged. No occupancy gain versus this incumbent. This is the clean M12 A/B.

`patches/0003-pmc-active-owner-staging.patch` is the separate repository-source implementation. `cmake/hsaco_manifest.cmake` builds GU4/6 from `vj_ds41_verify_gu_compact.hip`, GU12 from `vj_ds41_verify_gu_m12_compact.hip` including `vj_ds41_verify_pmc_gu12.hiph`, DOWN6/12 from `vj_ds41_verify_down_v5.hip`. The two named `pmc_*12.hip` files do not exist. `down_v3.hip` is a different split-down path (three octet K steps, interleaved activation halves), not the PMC binary. Check `core/ds41_dispatch_hot.cpp` symbol selection: `VJ_DS41_VERIFY_PMC_KILL=1` must be held constant in both arms, not used as the A/B switch; Q2 or alternate paths can bypass these objects. No change to generic verify_m4/m6, HC, host ABI or AQL grids.

* Source GU12 packs up to six active IDs in one scalar word. For 2–6 owners it cuts internal barriers from 80 to 40 per task, including noncontiguous masks. Removes LDS accumulator tails. Resource ceiling rises from four to six 256-thread groups/CU **vs repository source**, not vs rank6. For >6 owners including shared it rereads weights on the second sweep; compare that bandwidth cost against rank6's extra activation passes. This alternative is `hsaco/...gu12.hsaco`, **not** the first trial.
* Source DOWN6/12 assigns one octet per half-block across waves 1–3; 16 lanes per owner, three x4 activation loads instead of six per lane, preserving the padded scale/sum loaders. LDS addresses and consumer order unchanged. Separate trial only: weight traffic unchanged and DOWN12 uses more LDS than installed stripe (15,760 vs 11,184 B). Do not assume faster.

| candidate | VGPR (source baseline → new) | LDS B | whole .text B | hidden X offset |
|---|---:|---:|---:|---:|
| GU4 | 33 → 33 | 7424 | 13216 | 192 |
| GU6 | 37 → 35 | 9216 | 16288 | 192 |
| GU12 source | 47 → 37 | 10752 | 14764 | 192 |
| GU12 rank6 (incumbent → new) | 36 → 36 | 10752 | 20748 | 192 |
| DOWN6 (M4/6) | 36 → 36 | 9992 | 9652 | 112 |
| DOWN12 | 39 → 39 | 15760 | 5956 | 112 |

Both GU12 objects also contain prep12 (13 VGPR, 3232 B LDS, hidden X 192). `logs/stage`, `logs/rank6`: strict gate including manifest, ABI map, zero scratch, zero VGPR/SGPR spills, zero flat and s_bfe_i64, text <24,576, LDS <=16 KiB. Static instruction sites are not dynamic counts. VGPR alone does not determine occupancy. `logs/cpu_parity`: 4,173 masks, bitwise synthetic scores and argmax with forced corruption, DOWN owner maps 1..12; existing CPU PMC test also passed. These are schedule and arithmetic tests, not execution of HSACOs. Before promotion, verify loaded hashes/paths including alternate bundle and `_nolicm` precedence, use fresh module/queue metadata, check exact per-position verifier outputs, accepted lengths and greedy model tokens against the matching incumbent, and measure same-route median/p95 per kernel and end-to-end. Gate overlay vs old draft separately: proposals are expected to change.

Reproduce from here: `bash build.sh baseline gu4 gu6 gu12 down6 down12`, repeat with `candidate`, then `bash stage.sh` and `bash rank6/build.sh`. `stage.sh` applies all three patches to private copies and compares source bytes. `sha256sum -c SHA256SUMS && sha256sum -c rank6/SHA256SUMS`. Repository privacy audit passed (`logs/privacy`). `baseline/` retains ISA/ELF reports, not deployable objects.

## 3. 300 tok/s decision

Use `1000 E / (verify_ms + draft_ms + other_ms)` for serial steps. At 3.52 ms draft and **granting** a 1 ms W72 saving, W71's 29.56/35.28/52.46 ms fits require **9.62/11.34/16.49 committed tokens** at M=4/6/12. Even perfect acceptance cannot do that. For E=3.1–3.8, verify plus other overhead must fall to **6.81–9.15 ms** with this draft cost. The 9.52 ms raw step is a useful reference, not a proof of minimum verify latency. W71's repaired acceptance is a scenario, not an observation. Neither this loader nor these fills alone establish 300 tok/s.

Prefer a suffix-first policy only when the conditional committed-length estimate beats raw **and** the shorter alternative after costs. At M12 and 51.46 ms verify, skipping draft entirely still needs >5.4 committed tokens just to beat 9.52 ms raw. Avoid paying DSpark on predictable suffix hits; otherwise benchmark M4 first, widen to M6 only when the incremental acceptance pays for it, and fall back to raw on misses. For a real 300 target, even perfect suffix hits need verify <=13.33/20/40 ms respectively. Measure suffix hit rate, conditional E, expert union, verifier latency and rollback costs together; do not extrapolate a single kernel's static instruction savings to tok/s.
