# AI models and storage on workstation

Inventory from 2026-12-20, Europe/Berlin. The owner prefers the fastest suitable **non-OS** drive for DeepSeek. The INTENSO 500 GB NVMe is the dedicated AI drive. ERNIE VJPack and Ling were moved to the USB vault on December 20. Both library paths are unchanged. The Seagate Flint Q6 copy was deleted.

**USB vault** — `/srv/ai/vault` points to `LocalAI/models` on Toshiba KXG60 (UUID `<machine-id>`). Keep it connected to use these two models. All 12 archived files matched source SHA-256 hashes. ERNIE now has local copies of both tokenizer files. Its separate FP8 source and the tiny test models stayed in place. Old hot paths are compatibility symlinks. Legacy scripts in /srv/ai/work that expect Ling to resolve to INTENSO may report a stale location.

**Flint cleanup** — [Seven weight files remain](#remaining-flint-files) (164.60 GiB) on two read-only volumes. Only the Seagate Q6 copy was removed.

## Start here

- For model locations, check the [library](#model-library) and [additional files](#additional-models-and-development-files). The library is a set of symlinks. Some important files, especially VegaJet packs, have no library entry.
- For “where is DeepSeek?”, identify the loader first. **VegaJet 1214** uses an NVMe pack with external SATA SSD data. **1017 GGUF** lives on the Hitachi HDD. **1214 source weights** span the Toshiba HDD and Samsung 850 EVO.
- [Workstation storage policy](/etc/workstation/STORAGE.md) governs placement. Existing legacy locations document what was found. Stage downloads and conversions in `$AI_WORK` (/srv/ai/work), verify SHA-256, then register under `$AI_MODELS` (/srv/ai/models). Preserve symlinks and backups. No relocation or cleanup is authorized by this inventory.
- At scan time /srv/ai/work was on the OS filesystem. The planned /srv/ai/warm, /srv/ai/cold and /srv/backup paths were absent. Verify before relying on them. For GPU work see [GPUQ](/etc/workstation/GPUQ.md).

## DeepSeek V4.1 Flash

### VegaJet 1214

| Component | GiB | Where to find it |
|---|---:|---|
| Recipe D | 87.95 | `/srv/ai/hot/models/deepseek/v4.1-flash-1214-recipe-d` on INTENSO |
| Recipe E | deleted 2026-12-22 | Retired with the owner's approval; current pack is GIGA FITQ, `$MNT/ai-active/models/deepseek/v4.1-flash-1214-giga-fitq` (86.85 GiB). Q2 overlay `v4.1-flash-1214-giga-fitq-q2ovl` deleted the same day |
| MTP overlay | deleted 2026-12-24 | Deleted at the owner's request |
| GSQ-RCO IQ1_M (GGUF, added 2026-12-23, sha256 verified) | 120.7 | `/srv/ai/work/deepseek-v4.1-flash-1214-gsq-rco-iq1m` on the Samsung 970 EVO Plus system drive; includes the DSpark draft. Engine under construction: `/srv/dev/projects/ds41-iq1m` |
| Live engine | 0.05 | `/srv/dev-bulk/vj-ds41-swarm/live_ds41` (since 2026-12-22, uses the GIGA FITQ pack). Start: `vegajet-ds41`, guide: its README.md |
| External Engram | 189.13 | Samsung 850 EVO, volume-relative `models-engram/deepseek-v4.1-flash-1214`, shards 47 and 48 at 94.56 GiB each |
| Tokenizer, config, encoding | ~6 MiB | Both recipes link to the Toshiba HDD source directory |
| Engram hash tables | 508 KiB | `/srv/dev-bulk/vj-ds41-swarm/repo/tests/data/engram_hash_tables.bin` on Samsung 860 EVO |

Each pack has `pack-0000.vjdata`, `pack.idx` and `pack.json`. D and E are distinct builds. The [saved environment](/srv/dev-bulk/vj-ds41-swarm/BEST_DS41_ENV.sh) sets `VJ_DS41_PACK` to D and `VJ_DS41_ENGRAM_DIR` to the 850 EVO. The [project state](/srv/dev-bulk/vj-ds41-swarm/SESSION_STATE.md) recorded a successful Recipe E live test on December 20. Check launch overrides and the running process before identifying the active recipe. No DeepSeek process was observed during the original sweep.

**Source checkpoint** — All 48 safetensors names resolved, totalling 475.25 GiB. The Toshiba HDWD110 directory `models-test/deepseek-v4.1-flash-1214` holds shards 1–46 (286.12 GiB) plus metadata and two symlinks to the 850 EVO. Those last two shards are the external Engram above. Count them once. Moving or disconnecting either source drive could break dependencies.

### GGUF 1017 and Coder

- DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS (279.84 GiB, Hitachi) was deleted on 2026-12-24 at the owner's request.
- Both incomplete GSQ-RCO-Coder IQ2_XXS copies (Hitachi, Seagate) and the ds41-mini13 and ds41-twin2 test packs on the 850 EVO were deleted on 2026-12-24 at the owner's request. KEEP the Engram copy on the 850 EVO: the GIGA pack and the source checkpoint need that path.

## Model library

Paths below are relative to `/srv/ai/models/`. Sizes include associated files in the directory. Presence alone does not establish integrity or compatibility.

| Library path | GiB | Physical storage |
|---|---:|---|
| `deepseek/deepseek-v4.1-flash-iq2` | deleted 2026-12-24 | Deleted at the owner's request, was on Hitachi HDD |
| `baidu/ernie-5.5-flash-preview-fp8` | 281.17 | Toshiba HDD |
| `baidu/ernie-5.5-flash-preview-vjpack` | 87.01 | USB vault, includes tokenizer files |
| `inclusionai/ling-3.2-air-Q4_K_M` | 74.87 | USB vault |
| `tencent/hy4-flash-AD-IQ2` | deleted 2026-12-24 | Deleted at the owner's request, was on 850 EVO |
| `srv/ai/work/hy4.1-flash-iq3_s-xylolabs` (absolute path) | 100.5 | Hy4.1 Flash IQ3_S, downloading since 2026-12-24. Part 1 on the system NVMe, n-gram table (part 2) on the SK hynix NVMe `/srv/dev/ai-models/tencent/hy4.1-flash-iq3_s` at the owner's request. Engine under construction: `/srv/dev/projects/hy41-flash` |
| `tencent/hy4-flash-DFly2-B6` | 5.81 | INTENSO |
| `tencent/hy4-flash-q3k` | 145.67 | Hitachi HDD |
| `castagna/qwen3.8-27b` | 18.49 | Hitachi HDD, includes MTP and projector |
| `flint/Q8_0` | deleted 2026-12-24 | Deleted at the owner's request, was on 850 EVO |
| `openai/whisper-large-v3-turbo-ct2` | 1.51 | INTENSO |
| `mistral/nemochonk-nano-95b-q8-mxfp4` | 51.39 | INTENSO. Mistral 5 Nano, own conversion (Q8_0 + MXFP4, MTP head). Use `nano-fast` for 1–4 fast or very long chats and `nano-swarm` for 5–10 parallel chats. Keep Q8 as the default. Choose Turbo only on request. [Use from Antigravity, Pi and other harnesses](/srv/dev-bulk/builds/m5n/SWARM.md) · [Engine notes](/srv/dev-bulk/builds/m5n/HANDOFF.md) |
| `mistral/nemochonk-nano-95b-heretic-q8-mxfp4` | 51.39 | Separate [Heretic Q8_0 GGUF](https://huggingface.co/fzcfweasdferttgg/NemoChonk-Nano-95B-A7B-Heretic-GGUF/tree/9259a9ac304dab791aa09bf467b35ab1a8ffd574). SHA-256 `1971383a77280c16f420eda514e1a31118e99f8d5e55c1afb0784ab74cd00518` verified. Structural checks only. The live profiles still use the original Nano. |
| `qwen/qwen4-35b-a3b` | 36.47 | OS, /data/vegajet/models, UD-Q4_K_XL with MTP and projector |
| `qwen/Qwen4-35B-A3B-UD-Q4_K_XL` | 43.29 | SK hynix, `/srv/dev/ai-models/qwen/` (owner-approved exception to the storage rule, 2026-12-22). unsloth GGUF revision 3260a77d6f04 with the 7 December MTP weights, plus the Q8_0 n-gram table; SHA-256 verified. Live since 2026-12-23. Start: `vegajet-qwen4` (port 8090), guide: `/srv/dev/opt/vegajet-qwen4/current/README.md` |
| `qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit` | 46.48 | The only Qwen4 weights to use (owner, 2026-12-26), LIVE in `vegajet-qwen4`. Main file on the OS drive in `/srv/ai/models/qwen/`, word table (Q8_0) on SK hynix in `/srv/dev/ai-models/qwen/`, linked. unsloth revision 3260a77d6f04 with the 78 refusal tensors of gbuzhf/Qwen4-35B-A3B-UD-Q4_K_XL-abliterated-GGUF, 7 December MTP weights kept |

## Remaining Flint files

Verified 2026-12-20 at 02:03 CET. The Seagate Q6 deletion reclaimed 33.83 GiB. The following **176,740,289,480 bytes (164.60 GiB)** remain allocated across seven files. The Q8 library entry points to the Samsung copy and adds no extra weights.

| Drive | Path relative to the volume | GiB |
|---|---|---:|
| Hitachi | `models-test/flint-59afbb/flint-UD-Q4_K_XL.gguf` | 23.334 |
| Hitachi | `models-test/flint-59afbb/flint-UD-Q5_K_XL.gguf` | 27.865 |
| Hitachi | `models-test/flint-59afbb/flint-UD-Q6_K_XL.gguf` | 33.826 |
| Hitachi | `models-test/flint-q8/flint-Q8_0.gguf` | 39.396 |
| Samsung 850 EVO | `LocalAI/models-archive/flint-q8/flint-Q8_0.gguf` | 39.396 |
| Samsung 850 EVO | `ai-runtime-work-59afbb/flint-fixture-hf/flint-tiny-fixture.gguf` | 0.396 |
| Samsung 850 EVO | `ai-runtime-work-59afbb/flint-fixture-hf/model.safetensors` | 0.390 |

Linux reported the NTFS dirty flag on both Hitachi (`<machine-id>`) and Samsung 850 EVO (`<machine-id>`). Both were mounted read-only at the last check. No repair or remount was performed. The latest request covered documentation only. No exception to the workstation mount policy was granted.

## Additional models and development files

Paths without a leading slash are relative to the named volume. Use the volume UUID and read-only checks below to locate legacy files. Prefer library paths wherever available.

| Drive | Locations and contents, GiB |
|---|---|
| INTENSO | DeepSeek packs above, tiny ERNIE VJ packs 0.28 under `models-test` |
| 860 EVO | `/srv/dev-bulk/vj-ds41-swarm/packs/ds41-twin2` 6.63, Hy4 tiny 1.79 in vj-universal, ERNIE test fixtures under models-test and DeepSeek build fixtures |
| Hitachi | Under `models-test`, Kolibri-1.1-Q4_K_M 42.38, flint-q8 39.40, flint-59afbb 85.02 (Q6 33.83, Q5 27.86, Q4 23.33), ornith-mtp-sidecar 1.36, GLM-5.2-colibri-int4-with-int8-mtp staging 0.87 |
| Toshiba HDD | `Bonsai/Bonsai-demo/models/bonsai2-gguf/27B` 6.12, small ERNIE fixtures |
| Seagate | `models-archive/models-test` holds Kolibri 42.38, Ornith MTP 1.36. Under `moved`, E5 checkpoints 15.82 and TRELLIS 9.63. NVIDIA NGX models 8.54 under UserData |
| OS | `/data/vegajet` includes Qwen4 above, Qwen2.5 0.5B Q8 0.63, Qwen3 30B one-layer fixture 0.78, Ornith two-layer micro 2.99, VJ-201 4.10 and Ornith TP2 4.09 |
| OS speech | `/srv/ai/work/hf-cache` holds Faster Whisper Large V3 2.88 and Turbo 1.51. `~/.local/share/hex/models` holds Parakeet and Silero VAD 1.37 |
| SK hynix | No large production weights identified on the scanned volumes |

## Tried and retired

- **Muse Glimmer 1.5 INT4 + DFlash-2** (2026-12-22): not feasible for swarms. Measured 68-70 tok/s each with 4 sessions at short context, against a goal of 200 each at 250k (250k never measured). Weights deleted. Report: `docs/models/GLIMMER15_RETIRED.md` on the VegaJet branch `glimmer15/engine`, checked out in `/srv/dev-bulk/builds/glimmer15/engine/src`.

## Drive map and usage

About 5.01 TB advertised across nine disks, with capacity figures from the initial audit except for INTENSO, USB and Seagate refreshed after the move. Figures change with builds and downloads. Used and available exclude some reserved space. Speeds are planning estimates from the workstation docs. No throughput benchmark was run.

| Drive | Filesystem and location or UUID | Used GiB | Available GiB | Use | Approx MB/s |
|---|---|---:|---:|---:|---:|
| Samsung 970 EVO Plus 1 TB NVMe | ext4 / and home | 680.19 | 188.10 | 79% | 3400 |
| INTENSO 500 GB NVMe | NTFS /srv/ai/hot | 228.72 | 237.03 | 50% | 2000–3000 |
| SK hynix BC511 256 GB NVMe | ext4 /srv/dev | 78.65 | 143.08 | 36% | 2000 |
| Samsung 850 EVO 500 GB SATA SSD | NTFS `<machine-id>` | 430.23 | 35.12 | 93% | 500 |
| Samsung 860 EVO 250 GB SATA SSD | ext4 /srv/dev-bulk | 131.11 | 97.04 | 58% | 500 |
| Toshiba KXG60 256 GB USB M.2 | NTFS `<machine-id>` | 162.04 | 60.82 | 73% | 400 |
| Toshiba HDWD110 1 TB HDD | NTFS `<machine-id>` | 786.41 | 144.98 | 85% | 180 |
| Hitachi 750 GB HDD | NTFS `<machine-id>` | 687.90 | 10.74 | 99% | 100 |
| Seagate ST3500418AS 500 GB HDD | NTFS `<machine-id>` | 340.66 | 125.08 | 74% | 120 |

All three internal NVMe drives reported PCIe 3.0 ×4. The USB enclosure negotiated 5 Gbit/s. SMART overall health passed on all nine. All internal NVMe drives reported zero media errors and 0–1% endurance used. The Toshiba HDD had four reallocated sectors, unchanged since December 4, zero pending and zero offline uncorrectable. The other HDDs reported zero for all three. No self-tests were started.

### Other major storage consumers

Sizes in GiB. Parent figures include their children.

- **INTENSO** — 228.27 under models, including 220.95 DeepSeek. The new `v4.1-flash-1214-giga-fitq` directory was growing during the move. Check current size and build status. Nearly all use is AI-related.
- **SK hynix** — Toolchains 42.43 (ROCm KL-LoRA environment 22.45, TheRock 12.49, rocBLAS 3.62, Faster Whisper 2.37), projects 30.65 (Fuji 5.98, VegaJet integration 5.76, MI50 blueprint 2.37), Docker volumes 5.42.
- **850 EVO** — Engram 189.13, LocalAI 161.88, rescued files 25.97, AI runtime/ROCm 14.68, Blender files 14.29, plus miscellaneous files and filesystem overhead.
- **USB Toshiba** — ERNIE VJPack and Ling in LocalAI/models, small copy logs, recycle bin and system metadata. Additional unmounted partitions of 100 MiB, 16 MiB, 512 MiB, 14 GiB and 1 GiB were left uninspected.
- **Hitachi** — models-test 613.03, Coder 67.18, ROCm Tensile libraries 7.60.
- **Toshiba HDD** — models-test 567.46, Blender 112.98 (autosaves 74.21), video 82.08, general files 11.86, Bonsai 7.24, <redacted> Lab 1.74.
- **Seagate** — models-archive 118.51, Blender 112.55 (autosaves 74.21), moved projects 40.44, old user data 26.46, Downloads 20.39, additional Blender files 19.50, LM Studio 1.27.

### Possible repeats and placement options

Matching names and sizes suggest repeated Coder files, Kolibri, Flint Q8, Ornith MTP, Tensile, Blender autosaves, TRELLIS and E5 data. The possible repeats include backups. Their content equivalence was not verified. Treat these as leads only.

- **VegaJet** — Compare current INTENSO free space with 189.13 GiB for external Engram plus headroom. Account for the ongoing GIGA build. Engram remains on the 850 EVO.
- **GGUF** — The GGUF alone requires 279.84 GiB of available capacity. A full sequential read at 100 MB/s takes about 50 minutes versus 1 minute 40 seconds at 3 GB/s. Actual startup and token speed depend on caching, memory mapping and GPU transfers.
- **Alternatives** — One Engram shard would fit on each non-OS internal NVMe, but /srv/dev is reserved for development. The USB vault no longer has space for both. The full source including Engram, GGUF, D, E and MTP together need about 937 GiB. A dedicated 2 TB NVMe would allow headroom if connectivity permits.

## Read-only checks for future agents

Use fresh results before quoting free space, diagnosing a load, or planning changes. Avoid counting symlink targets twice. These commands inspect metadata without loading models.

```bash
lsblk -e7 -o NAME,MODEL,SIZE,ROTA,TRAN,FSTYPE,LABEL,UUID,MOUNTPOINTS
df -hT -t ext4 -t ntfs3
ls -l /srv/ai/models/*/
ls -l /srv/ai/hot/models/deepseek/*/
findmnt -rn -S UUID=<machine-id> -o TARGET
grep -E '^export VJ_DS41_(PACK|ENGRAM_DIR)=' /srv/dev-bulk/vj-ds41-swarm/BEST_DS41_ENV.sh
for entry in /srv/ai/models/*/* /srv/ai/hot/models/deepseek/*; do
    printf '%s -> ' "$entry"
    target=$(realpath -e -- "$entry") || { echo 'unresolved'; continue; }
    printf '%s\n' "$target"
    findmnt -T "$target" -o TARGET,FSTYPE,UUID
done
```

For legacy directories substitute the UUID from the table in the findmnt query. If it returns no mount, report the missing volume. The original audit covered mounted data filesystems and used allocated sizes, file names, links, configuration and SMART metadata. It did not inspect unmounted contents or validate every model.

## Local Nano workers

Use `nano-fast` for 1–4 fast or very long chats and `nano-swarm` for 5–10 parallel chats. Keep Q8 as the default. Choose Turbo only on request. Check `nano-delegate --status` first. All profiles share port 8137. Leave another user’s server alone. For Fast use `nano-delegate --profile fast`, `pi-nano --profile fast` or `pi-swarm --profile fast`. For Fast Turbo use `--profile fast-turbo`. For the ten-slot server keep the original commands, adding `--turbo` for Turbo. See the [Nano operating guide](/srv/dev-bulk/builds/m5n/SWARM.md).

<!-- nano-bug-hunt:begin -->
### Nano for code review

Use Mistral 5 Nano for substantive bug hunts. In the owner’s [Bug Hunt Bench results]($HOME/.agents/skills/nano-swarm/BUG-HUNT.md), Nano high fixed 42.0 of 105 planted bugs and 81.4 unplanted bugs. Max reached 44.3 and 81.7, close to twice the time and API cost. Favor high effort where the interface offers it. These are external results. Give local workers distinct source-backed checks and verify their findings. DeepSeek V4.1 Flash 1214 is a strong independent reviewer for difficult cases. Follow the current project’s routing and GPU rules.
<!-- nano-bug-hunt:end -->
