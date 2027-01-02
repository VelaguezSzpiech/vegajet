# Nano in Pi

The primary launcher is `nano-swarm` with ten private slots. See the [production profile](release/src/tools/m5n/HANDOFF.md). The coordinator below works with both profiles.

## Earlier eight-slot profile

Start the local server with `/srv/dev-bulk/builds/m5n/nano swarm 30 --metrics`. Wait for the ready line showing eight chats and 250880 positions. In a second terminal, start the coordinator with `/srv/dev-bulk/builds/m5n/pi-swarm`. The coordinator keeps its normal provider. Only its `nano_swarm` workers use the local model.

Ask the coordinator to use `nano_swarm` with a list of tasks. For example, the tool input can be

```json
{"tasks":[{"lane":1,"prompt":"Explain why ocean tides vary."},{"lane":2,"prompt":"Describe a tide pool at dusk."}]}
```

Reuse the lane number in the same parent session for follow-ups. Lanes 1 through 10 name conversations. Eight can decode at once. The next two wait for openings. Keep the parent session file when resuming. Each worker uses a separate Pi session under `~/.pi/nano-long/workers`. The extension keys them by the parent session file, with the session ID as fallback for ephemeral parents. Replacing a parent file at the same path will reuse its worker history.

For one local worker, feed a prompt through stdin to `/srv/dev-bulk/builds/m5n/pi-nano --long --session /absolute/path/to/worker.jsonl`. Use the same session path for subsequent turns. The long worker checks server capacity before submitting. Workers are text-only, use greedy decoding with low reasoning effort, and have no Pi tools. Give them the material to analyze. Pi stores the transcript locally. The endpoint returns the whole response in one stream event. Automatic compaction is disabled for this profile.

## Context and cache behavior

The 250,880 positions include system instructions, history, new input and generation. A 250,000-token input leaves 880 positions including any reasoning. For a 4,096-token output budget, stay at or below 246,784 input tokens. A length stop while thinking may leave an empty visible reply.

The long server retains the attention rows and sparse index keys in place. Each lane stores an exact checkpoint for the recurrent state, convolution and MTP hidden row at the final full 32-token boundary strictly before the prompt ends. A return reuses that prefix, then reads the remainder and the previous answer as presented by Pi. A matching prefix on another busy lane can be copied into a free lane. Only identical token histories through that checkpoint qualify. Different system messages, working directories, edited history or changes before the saved boundary can require a cold read. Keep shared reference text ahead of distinct questions.

The two most recently displaced checkpoints stay in host memory. All three ranks retain their own bytes. Two full host entries consume about 8.4 GiB, with up to another entry in transit. Copies are synchronous. A third displaced entry can evict the oldest. The long profile can also restore a shared 249,984-token checkpoint from an owner-only file in /dev/shm. Normal startup only reads this file. The approved technical archive fixture creates it with --save-prefix. Model metadata and engine and kernel hashes select the image. Every token before the checkpoint must match, and the engine checks the layout and digest before sending any bytes to a card. A different history misses. A restart loses the ordinary per-session entries. A reboot also loses the RAM file. Saved Pi transcripts survive.

When the root image is present, displaced descendants share immutable 1,024-token host pages. Their tails and recurrent state are private. The GPU still stores contiguous rows per lane. The separate common recurrent checkpoint protects the fork point after all eight active lanes advance.

The long launcher uses release/work/wave. The 65,536-row frequency map applies only to MTP screening. Pass --wide-verify to try allocating up to 16 logical rows across two 8-row launches. It may back off when a split costs more than its expected acceptance gain. The 16-position ReplaySSM experiment is a CPU reference only. The shared soft guard reads /etc/workstation/llm-thermal.conf on startup with 88/78 °C junction and 71/64 °C HBM defaults.

The four-chat service is `nano serve`. The separate eight-chat 8K profile is `nano short`. Use `pi-nano` without `--long` only with the short profile. Neither is the long swarm. GPUQ grants and duration limits apply. Ctrl-C ends the local server.

## What was checked

See [TRIALS.md](TRIALS.md) for measurements and [SWARM-RESEARCH.md](SWARM-RESEARCH.md) for implementation choices. No model weights were modified.
