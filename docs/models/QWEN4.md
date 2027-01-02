# Live Qwen4-35B-A3B on three MI50 cards

Own VegaJet engine (`tools/q4`, kernels in `ops/kernels/q4`), no llama.cpp. Updated 2026-12-29 with 30×118K swarm support and unified VrMem1 thermal protection.

## Use

    ./vegajet-run build spine        # shared C++20 spine + unit tests
    ./vegajet-run download qwen4     # 47 GB, checked
    ./vegajet-run build qwen4
    ./vegajet-run serve qwen4        # Ctrl-C stops it and frees the cards; --dry-run only checks the files

- Chat page: http://127.0.0.1:8090 in a browser. Programs: `http://127.0.0.1:8090/v1` (OpenAI style, no key, this computer only; `/v1/messages` for Anthropic style).
- It needs all three cards.
- Direct checkout defaults are four chats, 122,880 tokens and `xhigh` effort. Named server shapes: `./vegajet-run serve qwen4 --profile qwen4-250k` (16 × 262,144), or `--profile qwen4-118k` (30 × 122,880). Explicit flags override profile defaults; chat counts above 16 cannot request more than 122,880. Add `--dry-run` to validate the invocation without opening a device.
- The [swarm router](../SWARM.md) uses the same named shapes. They describe native server slots, not a promise that the workload manager admits 30 simultaneous workers or that arbitrary prompts sustain a given throughput. The profile is identified from `/v1/models`, not guessed from `/health`.
- Disk parking is **not** turned on by the direct checkout launcher: `--park-gb` sets a size ceiling, not a directory. The installed workstation wrapper can use its separately configured, unencrypted parking directory.

## Speed, measured 2026-12-29 on the real weights

- Live server sanity check (2026-12-29): **293–419 tok/s** single chat, **492 tok/s** 4-at-once, **30,920-token cache hit in 0.37 s (312 tok/s)**, Anthropic + OpenAI + tool calling all verified.
- Swarm profile: up to **30 concurrent chats × 122,880 context** with unified HBM/junction/VrMem1 thermal protection.

### Earlier 2026-12-23 breakdown

| Three cards | tokens/s |
|---|---|
| One chat, without drafts | 212 |
| One chat, ordinary short texts, with drafts (how the server runs) | 310 (266 to 338) |
| One chat, prompt of 1,127 tokens, with drafts | 368 |
| One chat, rewriting code from the prompt, with drafts | about 595 |
| 2 / 3 / 4 / 8 / 16 short texts at once, with drafts, all together | 406 / 488 / 538 / 720 / 895 |
| 24 chats without drafts, one engine over three cards / one engine per card | 1,029 / 1,271 |
| Reading a prompt of 512 / 2,048 tokens | 1,211 / 1,119 |

The code figure and those for 2 to 16 chats are from builds earlier the same day. One engine per card exists only in `vj_q4_engine`, not in the server. Goals not reached: 280 without drafts and 500 with drafts on ordinary text. Drafts would have to be right far more often for that: a round gives about 2.5 tokens and would need about 4.

Through the installed server, thinking on, one run: single chats 257 to 304 tokens/s, four at once 453 and eight at once 615 all together (prompts included), tool call and second turn right, texts at once equal to texts alone. Ready 39 to 51 s after the start, about 0.8 GB of memory at most while loading.
Long prompts are slowed by heat: 30,920 tokens took 50.6 s, 26,283 tokens 47.9 s, of which about 25 s were pauses at 82 C. The same prompt again: 0.07 s from the cache.

## Limits

- Always the most likely token (greedy): temperature, top-p and similar settings have no effect. `logprobs` is refused.
- Text only, no pictures. Thinking is set at the start for all chats, not per request.
- The selected context limit includes both prompt and generated tokens; the native server reserves additional verifier room.
- The in-memory prompt cache is empty after a restart. If an operator enables disk parking separately, resting chat state can persist on disk.
- While a long new prompt is read, running chats get their next words with pauses of up to about 0.25 s.
- The log line "MTP drafting is off for this server" comes from the shared server code and does not concern this engine: it drafts on its own.

## Heat

The engine pauses at 82 C junction or 69 C memory and goes on below 70 and 62 (`HeatGuard`). Pauses slow long prompts down and are intended. The guard services of the machine work independently of it.

## Exactness

Drafts and other chats never change an answer: every row is computed with the same bits alone and together (`-ffp-contract=off`, same order of sums). Checked: plain decoding against drafts, 1 against 24 chats, server alone against 2, 3, 4 and 8 chats. All 224 kernels pass `tools/vj_strict_gate.py` (at most 40 registers, no scratch).
Iron Rule: there is no approved baseline for three cards, so its speed verdict is NO_MEASURED_BASELINE, not PROVED.

## Files

- Source: `tools/q4`, kernels `ops/kernels/q4`. Kernels that brought nothing stay in the source, off, behind `VJ_Q4_*` switches; the launcher clears them all.
- Weights: `unsloth/Qwen4-35B-A3B-GGUF` revision 3260a77d6f04, UD-Q4_K_XL part 1 and the Q8_0 n-gram table (`engines/engines.json`).
- Test against the running server: `python3 tools/q4/live/live_test.py`, ends with PASS.
- `tools/q4/live/install.sh` is an optional installer with checksums for rigs that use the `gpuq` card queue; set `QWEN4_MODEL` to the weights folder.
