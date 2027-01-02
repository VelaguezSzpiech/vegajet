# Local Swarm Reference (HY4.1 · Qwen4 · Mistral 5 Nano · DeepSeek IQ1_M — All 175 W)

## 1. Tier Routing, Reload Physics & Active Decode Caps (3× MI50 `gfx906`)
| Tier | Model / Port | Measured Reload / MEWD | Active Decode Cap | Context / Cache | Best For |
|---|---|---|---|---|---|
| Heavy / Multi-Session | **HY4.1 Flash** (`:8100`, `hy4.1-flash`) | `55 s` / **8 min** | **`1–4`** (`hy41-c1/solo`, `c2`, `c3`, `c4`) | `1M` (`C=1`), `483K` (`C=2`), `298K` (`C=3`), `242K` (`C=4`), 51–78 ms live prefix cache | Hard bugs, 1–4 parallel deep coding/review/synthesis sessions, fastest cold start, final escalation |
| High-Fanout | **Qwen4-35B-A3B** (`:8090`, `qwen4-35b-a3b`) | `68 s` / **10 min** | `8–16` active (cap 20, 30 parked) | `262K` ctx, `q4_park.hpp` SSD park | Wide Best-of-N coding fanout (`>= 5` workers), bulk map/extract |
| Balanced / Review | **Mistral 5 Nano** (`:8137`, `mistral-5-nano`) | `111 s` / **17 min** | `4` (`fast`) / `6–8` (`swarm`, cap 10) | `1M`/`250K`, 176 ms restore | Heavy 45+ min multi-file/bug-hunt sprints (worth 111 s load) |
| Apex / Escalation | **DeepSeek IQ1_M** (`:8110`, `ds41-iq1m`) | `96.7–98.2 s` NVMe (`0 s` Turn 2+) / **15 min** | `1` (`C=1`, `VmSwap==0`) | `1M` ctx, resident `iq_serve` + DSpark Q3 | Hardest solo debugging (`110–155 tok/s`), top-of-ladder `swarm escalate` (never auto-pulled) |
| Unified Proxy | **Wave Router** (`:8150/v1`) | Sticky-first (`--auto-switch`) | Enforces per-model caps (`HY4.1` up to `4`) | Canonicalizes static prefixes | Single endpoint; `X-Swarm-Profile` (`hy41-solo`/`hy41-c1`/`hy41-c2`/`hy41-c3`/`hy41-c4`, `nano-fast`/`nano-swarm`, `qwen4-250k`/`qwen4-118k`), blocks thrash inside MEWD unless `X-Swarm-Force-Switch: 1` |

### HY4.1 Flash Multi-Session Spectrum (`hy41-multi-v1`, Phase 10 `afe4cbb`, 221 `.hsaco`s, 100% Bit-Exact Lossless)
Switch cleanly between **1, 2, 3, and 4 sessions** depending on concurrency and context length (all default to unrestricted **`reasoning_effort="max"`**, stock weights, `175 W`, `1,140 MHz` MCLK, Junction `88/78/95 °C`, HBM `71/64/75 °C`, Card 48 VrMem1 per current GPUQ policy (raw 133 external trip), `>= 322 MiB` Rank-0 free, `0 UE/DE/CE`):

| Sessions | Launcher / `X-Swarm-Profile` | Context / Slot | Gen 3K (`/chat` / `agg`) | Edit/Copy (`/chat` / `agg`) | 64K Certified (`/chat` / `agg`) | Peak Full-Accept | Best Use |
|---:|---|---:|---:|---:|---:|---:|---|
| **1** | `hy41-c1` / `hy41-solo` (`hy41-brakefix-v3`) | `1,048,576` Q5 | `~203.7 /chat` | `~203.7 /chat` | `~172.0 /chat` (32K) | `204+ /chat` | Single-slot 1M deep synthesis, max single-thread latency |
| **2** | `hy41-c2` (`hy41-multi --profile c2`) | `483,200` Q5 (`262K` `c2-q8`) | **`117.71` / `235.4`** | **`89.1–97.6` / `178–195`** | **`88.27` / `176.5`** (`33.45 ms`) | **`155.1 /chat`** (`310 agg`) | Default sweet spot: 2 deep coding/audit/review lanes up to 483K each |
| **3** | `hy41-c3` (`hy41-multi --profile c3`) | `298,112` Q5 | **`82.36` / `247.1`** | **`71.90` / `215.7`** | **`64.56` / `193.7`** (`45.83 ms`) | **`109.1 /chat`** (`327 agg`) | 3-way parallel `swarm fanout` / `nano-loop --backend hy41 --lanes 3` |
| **4** | `hy41-c4` (`hy41-multi --profile c4`) | `242,816` Q5 (plain `M=4`) | **`59.69` / `238.7`** | **`59.69` / `238.7`** | `16.75 ms/step` | `59.7 /chat` (`239 agg`) | 4-way parallel `swarm fanout` / batch review up to 242K/slot |

- **How to swarm most effectively on HY4.1 Flash:**
  1. Match worker count to profile (`--workers 2` on `hy41-c2`, `--workers 3` on `hy41-c3`, `--workers 4` on `hy41-c4`, `--workers 1` on `hy41-c1`/`hy41-solo`). Always keep `--effort max` unless deliberately trading depth for speed.
  2. Keep shared system/repo context byte-identical across workers so the `mlock` prefix cache hits at 41–60× faster TTFT (`3.2–4.7 s` at 64K; `51–78 ms` live).
  3. Automatic fallback: if `hy41-multi-v1` fails to start, `serve.sh` automatically falls back to untouched solo `hy41-brakefix-v3` (1×1M).
  4. Never enable `VJ_HY41_WIDE_INT8_AR=1` or `VJ_HY41_ACCEPT_MOE=1` in production (both failed the 200-token Edit/Copy coherence gate on silicon; `serve.sh` locks both `=0`).

### Examples by job duration

These are possible schedules. Choose based on observed quality, available profiles and reload cost. A single suitable model can handle the whole job.
- **< 20 min:** **1-Tier Sticky** (stay on whatever is warm in VRAM; `0 s` swap tax; HY4.1 `c2`/`c3`/`c4` handles 1–4 workers directly without switching!).
- **20–60 min wide sweep (`>= 5` workers):** **2-Tier `Qwen4 -> HY4.1`** (`55 s` switch; skips Nano's `111 s` load).
- **45+ min heavy multi-file:** **2-Tier `Nano -> HY4.1`** (or HY4.1 `c3`/`c4` sticky if `<= 4` lanes).
- **Multi-hour / overnight:** **3-Tier** (`Qwen4 -> Nano -> HY4.1`), amortizing `234–289 s` swaps below 10%.

## 2. Live Effort Translation (Default: `max`, Zero Restart)
| Unified Effort | HY4.1 (`:8100`) | Mistral 5 Nano (`:8137`) | Qwen4 (`:8090`) |
|---|---|---|---|
| `max` (default) | `high` (unrestricted `<think:opensource>`) | `max` | `xhigh` |
| `high` | `high` (unrestricted) | `high` | `high` |
| `medium` | `high` + soft `thinking_budget=6144` (graceful `</think>` close) | `medium` | `medium` |
| `low` | `high` + soft `thinking_budget=2048` (graceful `</think>` close) | `low` | `low` |
| `off` | `no_think` | `none` | `off` (`enable_thinking=false`) |

Set direct delegates via `--effort <level>`, `SWARM_EFFORT=<level>`, HTTP `X-Swarm-Effort: <level>`, OpenAI `reasoning_effort`, or Pi `/effort <level>`. Vibe Nano workers use `NANO_VIBE_THINKING=low|high|max` (default `max`); the default worker template does not offer `medium` or `off`. Explicit `thinking_budget` (or `extra_body.thinking_budget`) overrides soft caps on HY4.1.

## 3. Integrating with `nano-loop`, Vibe CLI & Pi
```bash
# Default for 1–4 interactive Nano workers (see nano-swarm/references/vibe-workers.md):
WORK=/srv/dev-bulk/nano-vibe-workers/review-42/lane-1
install -d -m 700 "$WORK"
printf '%s\n' 'Shared evidence first. Identify the exact prerequisite or say none.' > "$WORK/prompt.txt"
nano-vibe-worker "$WORK" "$WORK/prompt.txt"

# Keep direct nano-delegate JSON batches for 5–10 Nano workers:
nano-delegate --batch --context README.md < tasks.json

# Run nano-loop on HY4.1 (1..4 lanes matching hy41-c1/c2/c3/c4), Qwen4, or Router with unrestricted max thinking:
nano-loop improve RUN --backend hy41 --effort max --lanes 2 --task task.md --check 'pytest -q {}'
nano-loop map RUN --backend hy41 --effort max --lanes 4 --task task.md --items items.jsonl
nano-loop map RUN --backend qwen4 --effort max --lanes 8 --task task.md --items items.jsonl

# Pi interactive commands for HY4.1/other coordinators (not the default Nano worker path; synced across default, agui1, agui2):
#   /hy41             -> switch to running stock HY4.1 (:8100)
#   /effort low|max   -> change live reasoning effort with zero restart
#   swarm_run tool    -> invoke fanout / relay / escalate from Pi
```

For Vibe Nano workers, the template's 1,048,576-position value is a ceiling, not a four-chat guarantee. Count every active main session and subagent: Fast allows 1,048,576 positions at one or two chats, 524,288 at three and 262,144 at four. The launcher does not count other chats; budget prompt/history/reasoning/output accordingly and check for truncation.

## 4. Clean-Room Relay & Escalation Contract
- `swarm fanout`: runs N independent workers in ephemeral worktrees (`--repo`) or isolated temp dirs, runs `--verify CMD` (last stdout line `{"score": 0.9, "notes": "..."}` or exit code 0/1), and retains worker artifacts, the winning artifact when available, summary.json and failures.jsonl.
- `swarm relay`: runs leg `k`, keeps ONLY `best.artifact.txt` + gate notes, wipes the entire workspace/scratch scripts/failed transcripts, and starts leg `k+1` fresh to break local minima.
- `swarm escalate`: reads JSONL `{"id": "...", "task": "...", "reproducer": "..."}` (minimal failing reproducer only, no bloated logs) and dispatches to the selected eligible model. Choose a reviewer suited to the failure.
