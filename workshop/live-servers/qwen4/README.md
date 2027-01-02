# Live Qwen4-35B-A3B on three MI50 cards

Own VegaJet engine (`tools/q4`, kernels in `ops/kernels/q4`), no llama.cpp. This release runs the certified swarm engine of 2026-12-27.

## Use

    vegajet-qwen4                # starts the server, prints READY; Ctrl-C stops it and frees the cards
    vegajet-qwen4 --dry-run      # checks the installed files, opens no card (--check-model also reads the whole model)

- Chat page: http://127.0.0.1:8090 in a browser. Pi: `pi --offline --provider vegajet-qwen4 --model qwen4-35b-a3b`. Other programs: `http://127.0.0.1:8090/v1` (OpenAI style, no key, this computer only; `/v1/messages` for Anthropic style).
- It needs all three cards, so DeepSeek (`vegajet-ds41`), Nano and Qwen4 cannot run at the same time. If the cards are busy it stops at once; `--wait SECONDS` queues instead.

## Options

| Option (environment) | Default | Meaning |
|---|---|---|
| `--max-chats` / `--chats` (`VEGAJET_QWEN4_MAX_CHATS`) | 30 | chats answered at once, 1 to 30; more wait in line |
| `--max-ctx` / `--ctx` (`VEGAJET_QWEN4_MAX_CTX`) | 122880 | tokens per chat including the answer |
| `--park-dir` (`VEGAJET_QWEN4_PARK_DIR`) | `/srv/ai/work/qwen4-park` | resting chats on the SSD; `""` turns it off |
| `--park-gb` (`VEGAJET_QWEN4_PARK_GB`) | 8 | most room for them in GiB; the longest unused go first |
| `--park-idle-sec` (`VEGAJET_QWEN4_PARK_IDLE_SEC`) | 30 | a chat resting this long is written; 0: only when room is needed |
| `--turbo` (`VJ_Q4_TURBO=1`) | off | about 5 % faster with 9 chats or more, writes other words; see Turbo |
| `--effort high\|xhigh\|low\|off` | high | thinking, for all chats |
| `--hours`, `--port`, `--wait` | 6, 8090, 0 | |

## Drafts

By the number of chats running: up to 8, three drafts from the draft layer and up to seven copied from the text; 9 to 20, one draft and copies; 21 and more, none. Drafts never change an answer.

## Parked chats

A chat of 2,048 tokens or more that rests, or that has to make room, is written to the SSD: the prompt's state only, because the next message starts with the prompt but renders the reply anew. When it goes on, the state is read back and only the reply and the new message are computed. The files hold chat text **unencrypted** (folder 0700, files 0600). Files of another build or of the other turbo setting are never loaded. Delete the folder to forget everything.

## Turbo

`--turbo` keeps the linear-attention state in 16 bits and lets sparse attention read 512 of 2,048 tokens. It passed the strict quality check of 27 December (small samples, not a proof of equality). Not recommended for few chats: with 4 chats and three drafts it gave 148 to 153 tok/s per chat against 160 to 163 exact (bench, without heat pauses, three runs each), because about 79 % of the drafts were accepted instead of 88 %, although each step was faster. With 16 to 30 chats it was 5 to 6 % faster.

## Measured (27 December, this release, over HTTP)

Prompts of about 118,000 tokens sharing all but the last ~1,300, 608 tokens per reply, greedy; speeds are wall clock **including heat pauses** and the reading of the other chats' new tokens, per chat from its first to its last token.

| Chats at once | 1 | 4 | 8 | 16 | 30 |
|---|---|---|---|---|---|
| tok/s per chat (slowest) | 338 | 94 (67) | 62 (41) | 46 (37) | 29 (26) |
| tok/s together | 339 | 246 | 266 | 535 | 753 |

- Exact: 35,872 tokens compared with the certified bench engine, 0 chats differ. A step with 30 chats takes 20 ms on the cards.
- First read of 118,000 tokens: 160 to 180 s. Start of the server: 70 to 85 s. Host memory about 22 GB, nothing swapped.
- Parked chat of 118,000 tokens: written in 0.55 to 0.94 s, first token 0.47 s after the next message (97 s when it has to be read again). Same text as without parking.

## Limits

- Always the most likely token (greedy): temperature, top-p and similar settings have no effect. `logprobs` is refused.
- Text only, no pictures. Thinking is set at the start for all chats, not per request.
- While a long new prompt is read, running chats get their next words with pauses.
- The cache in the cards' memory does not hold many long chats: with `--park-dir ""`, a long chat that was pushed out is read again.
- The log line "MTP drafting is off for this server" comes from the shared server code and does not concern this engine: it drafts on its own.

## Heat

The host engine reads /etc/workstation/llm-thermal.conf at startup. Defaults pause at 88 C junction or 71 C HBM and resume at or below 78 and 64 respectively. The guard services of the machine work independently of it.

## Files

- Installed: `/srv/dev/opt/vegajet-qwen4/<commit>-swarm-ablit`, live version = link `current`. `serve.sh` refuses to start if a file differs from `live.sha256`. `source.tgz` is the exact source.
- Model: `/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit` (abliterated; `SHA256SUMS` inside).
- Source: `/srv/dev/projects/qwen4-race/live-swarm`, branch `qwen4/live-swarm`.

## Change, test, go back

    tools/q4/live/install.sh                                             # builds the committed source, installs beside the old versions
    ln -sfn <commit>-swarm-ablit /srv/dev/opt/vegajet-qwen4/current      # makes a version live
    ln -sfn ccb80696-ablit /srv/dev/opt/vegajet-qwen4/current            # back to the engine of 23 December
    /srv/dev/opt/vegajet-qwen4/current/live_test.py                      # against the running server, ends with PASS

This release uses the code shared by all engines (run layer, heat pause, memory check). GPU kernels are identical to `../8b0dc9d6-swarm-ablit-thermal`, words and speed were compared with it on the cards on 28 December 2026. At the start it prints how much card memory the chats need, and refuses sizes that do not fit.
