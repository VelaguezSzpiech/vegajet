## 1. State: what exists and what was measured

**Live servers** (all started by hand through `gpuq`, 6 h cap, no systemd unit for any of them — `/etc/systemd/system` has no `vegajet-*` unit, so nothing comes back after a reboot):

| Server | Address | Context / shape | Measured (conditions in parentheses) |
|---|---|---|---|
| `vegajet-qwen4` | 127.0.0.1:8090 | 30 chats × 122,880, park dir `/srv/ai/work/qwen4-park` (24 GiB) | 338 / 94 / 62 / 46 / 29 tok-s per chat at 1/4/8/16/30 chats, 118 k prompts, **with heat pauses**; without pauses 301.7 / 160.4 / 107.5 / 82.1 / 52.6 (cert1). Exact: 35,872 tokens, 0 chats differ |
| `vegajet-hy41` | 127.0.0.1:8100 | 1,048,576 ctx, drafts, uncensored overlay mode 26 | 27 Dec build `bab54646`: 8 K raw 114.7 / drafted 162.7; 64 K 98.4 / 142.8 / read 264.7; 980 K 111.5 drafted, 225.7 read; peak 30,852 MiB a card |
| `nano-swarm` | 127.0.0.1:8137 | ten 250,880-position slots | build `60b8abcc` (today): 80.3 median / 78.3 slowest per chat at 10×256 |
| `vegajet-ds41` | 127.0.0.1:8080 | GIGA FITQ + Engram, 1,048,576 | frozen 22 Dec: prose 111.2, SQL 139.8 |

Packed DeepSeek IQ1_S is parked (engine in `/srv/dev/projects/ds41-iq1m`). Both HTTP servers bind loopback only (`/srv/dev/opt/vegajet-hy41/bab54646-thermal90/hy41_serve.py:192`) and want no key.

**Models and where the bytes are** — `/srv/ai/models/deepseek` holds only `...-iq1_s` (physically `$MNT/ai-active/models/deepseek/v4.1-flash-1214-gsq-rco-iq1s`); `qwen` only the ablit set (24,719,106,144-byte main file on `/`, 21,760,487,616-byte word table on SK hynix); `mistral` the Nano conversion; `tencent` the two old Hy4 sets; `baidu`, `inclusionai`, `castagna`, `openai` on HDD/USB; `flint/` and `ornith/` are empty directories.

## 2. Findings

**F1. The OS disk is now the model store. MEASURED sizes, DERIVED total.** `/srv/dev/opt/vegajet-hy41/bab54646-thermal90/models.size` lists 72,238,177,280 + 8,909,697,024 + 1,704,241,544 + 919,959,816 + 3,232,751,616 bytes under `/srv/ai/work`; `serve.sh:5-7` reads exactly those paths (`X=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/...`). With Qwen4's 24.7 GB main file that is **~112 GB of live weights on a filesystem with 22 GB free**. `/etc/workstation/STORAGE.md:30` (rule 1) and the 12-04 plan put `work/` on the 850 EVO; that migration never ran. Ceiling: no speed, but it removes the outage and lets both engines start after any cleanup. Effort: 3-4 h (stop both, copy, `sha256`, regenerate `models.size`/`serve.sh` sizes, `--dry-run` both). Risk: medium — `serve.sh` refuses to start if sizes differ.

**F2. Qwen4's parked chats can fill `/` and stop the machine. DERIVED.** Launcher `/srv/dev/opt/vegajet-qwen4/…-thermal/vegajet-qwen4:9-10` defaults to `--park-dir /srv/ai/work/qwen4-park --park-gb 24`, and `/srv/ai/work/ds41-live-prefix-cache` may take 8 GiB (`live_ds41/README.md:9`). 24 + 8 = 32 GiB against 22 GB free; six `.q4park` files are already there. A 30-chat 118 k session is the designed use case. Gain: prevents a full root fs (docker, logs, sessions). Effort: minutes (`VEGAJET_QWEN4_PARK_DIR` to SK hynix, `--park-gb 8`), but it edits the live launcher, which `qwen4-race/HANDOFF.md:10` requires the owner to approve. Risk: low.

**F3. No backup, and no healthy target. MEASURED absence.** No restic/borg unit or timer among the ~100 units in `/etc/systemd/system`; `/srv/backup` absent; `STORAGE.md:45` still "pending". The planned target is the Seagate 500 GB (`<machine-id>`) — the same `$MNT/g` that reports ICRC/ABRT link errors (`models-to-keep.md:12`). A first snapshot needs an external disk. Effort: 1 day.

**F4. What one dead disk destroys.** SK hynix: every repo plus the only refs of `qwen4/live-swarm` — "not pushed or merged", `qwen4-race/HANDOFF.md:17` — and `hy41/prod`, `hy41/s1227b-spd`: "Nothing pushed", `hy41-flash/HANDOFF.md:3`; also Qwen4's word table and Hy4.1 part 2. 860 EVO (7 GB free): all of DeepSeek — `vj-ds41-swarm/repo/.git/config:6` names `origin = /srv/dev-bulk/vj-swarm/verified-src-v25-final`, i.e. no off-machine remote — the 48 shipped kernels that "do not rebuild them exactly", Nano's tree and `release/work/production` session store. `/`: Qwen4 ablit 24.7 GB, Hy4.1 part 1 72 GB, `$HOME` notes and memory, `/data/vegajet`. INTENSO: GIGA pack 86.85 GiB, IQ1_S, Nano 51.39 GiB, Engram NVMe copy. GitHub holds only the 12-23 squash `812a80b6`; everything from 12-24 to 12-28 exists once, and the release clone's `pushurl = DISABLED_until_audited`.

**F5. NTFS everywhere still. MEASURED.** `/srv/ai/hot` resolves to `$MNT/ai-active` (NTFS) despite `STORAGE.md:39` "→ ext4 AI-HOT"; `/srv/ai/warm` and `/srv/ai/cold` do not exist; Hitachi and the 850 EVO carried the NTFS dirty flag and were mounted read-only, which blocks the ~288 GiB of dead models on Hitachi. Effort: days.

**F6. Client configs no longer match. MEASURED, `~/.pi/agent/models.json`.** `vegajet-qwen4` says `contextWindow 32768` against the live 122,880 (also flagged in `qwen4-race/HANDOFF.md`). There is no provider for Hy4.1 (8100) or Nano (8137), so the two servers in daily use are unreachable from `pi`. `vegajet-local` still points `ds41` at 8080, a frozen pruned-pack server, while the DeepSeek the owner kept (IQ1_S) has no server at all. Effort: 30 min. Risk: none (only dummy keys in the file).

## 3. Contradictions and outdated claims

- `AI-MODELS.md` lists Recipe D at 87.95 GiB on INTENSO; `/srv/ai/hot/models/deepseek/` now holds only `giga-fitq` and `gsq-rco-iq1s`. `BEST_DS41_ENV.sh:2-3` says D was "deleted on 2026-12-20"; AI-MODELS puts the E deletion on 2026-12-22.
- `AI-MODELS.md` says the Engram lives on the 850 EVO and the checkpoint links to it (`models-to-keep.md:10`); `/srv/ai/packs/engram-nvme` → `$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214` and `BEST_DS41_ENV.sh:5` say it now lives on INTENSO. Two locations or links — unresolved.
- `AI-MODELS.md` still credits `qwen/qwen4-35b-a3b` with 36.47 GiB at `/data/vegajet`; that directory (`…/unsloth/UD-Q4_K_XL`) is empty, consistent with "original weights deleted on 26 December" (Qwen4 HANDOFF).
- `AI-MODELS.md` says `/srv/ai/work` was on the OS fs "at scan time"; `STORAGE-PLAN-2026-12-04.md` measured 451 GB free on `/` on 12-04, the lead measures 22 GB.
- `models-to-keep.md:12` (Seagate Coder copy stopped mid-copy) against AI-MODELS "both incomplete Coder copies … deleted 2026-12-24".
- Nano: `m5n-port.md` and AI-MODELS describe `nano serve`, 8,192 tokens per chat, four chats; `builds/m5n/HANDOFF.md` (today) describes `nano-swarm`, ten 250,880-position slots.

## 4. Deletion list for approval (sizes from `AI-MODELS.md`, MEASURED then)

1. Flint, Hitachi: 23.334 + 27.865 + 33.826 + 39.396 = 124.42 GiB
2. Flint Q8 + fixtures, 850 EVO: 39.396 + 0.786 = 40.18 GiB
3. `tencent/hy4-flash-q3k`, Hitachi: 145.67 GiB
4. `castagna/qwen3.8-27b`, Hitachi: 18.49 GiB
5. ERNIE FP8 281.17 + ERNIE VJPack 87.01 + Ling Q4 74.87 = 443.05 GiB (Toshiba HDD, USB)
6. `tencent/hy4-flash-DFly2-B6`, INTENSO: 5.81 GiB
7. Empty library dirs `flint/`, `ornith/`: 0
8. `/srv/ai/work` residue (`ds41-q2-overlay`, `ds-v4.1-flash-dfly2-b6`, `m5n-scratch`, `qwen4-bench`, `qwen4-parity`, `vegajet-dec04`, `mistral5-nano-twin`) and ~40 `builds/*` trees on the 860 EVO: **size unknown**, no `du` allowed.

Total sized: ~778 GiB — but only 5.81 GiB of it is on the disk that is actually full.

**Safe order.** (a) Stop the bleed: repoint the two caches off `/` (F2). (b) First backup, before any deletion: one restic snapshot of the small irreplaceable set — `/srv/dev/projects`, `/srv/dev-bulk/vj-ds41-swarm/{repo,math_engine*,PROVEN_MOVES_AND_DEAD_ENDS.md,BEST_DS41_ENV.sh}`, `/srv/dev/opt/vegajet-*/{source.tgz,serve.sh,live.sha256}`, `$HOME/.claude/projects`, `$HOME/local-ai/docs`, `/srv/ai/model-history-2026-12-27.md` — a few GB, to an external disk, never `$MNT/g`. (c) Move Hy4.1 part 1 (72 GB) and the Qwen4 main file off `/` after re-checking free space, updating `serve.sh`/`models.size`. (d) Make Hitachi/850 EVO writable (fsck) or convert as planned. (e) Delete list 1-8.

## 5. What I could not check

No current free space or true directory sizes (read-only, no `df`/`du`): INTENSO may already be near full — 189 GiB Engram + 86.85 GIGA + IQ1_S + 51.39 Nano on 465 GiB — and I cannot tell whether the IQ1_S shards, the Engram files and Hy4.1 part 2 are real files or links. `$MNT/g` untested by instruction. Whether the 48 shipped DeepSeek kernels still match the live binary. No restore has ever been attempted, so the backup proposal is untested. I did not traverse `$MNT/e` (Toshiba HDD) source shards 1-46. Only the `vegajet*` entries of `~/.pi/agent/models.json` are reported; the file contains no real keys.
