# Mistral 5 Nano (NemoChonk-Nano-95B-A7B) on three MI50 cards

Own VegaJet engine (`tools/m5n`, kernels `ops/kernels/m5n`), no llama.cpp. Updated 2026-12-29 with 10×250K long-swarm support, row-scaled INT8 BAR0 exchange (`--turbo`), gated K2 MTP, and 16K reply limit.

    ./vegajet-run build spine
    ./vegajet-run download mistral-nano             # 55 GB, checked
    ./vegajet-run build mistral-nano --long-swarm   # packed 10x250K ABI
    ./vegajet-run serve mistral-nano --chats 10 --ctx 250880
    # Optional: INT8 BAR0 is a separate compile-time variant, not a runtime toggle.
    ./vegajet-run build mistral-nano --long-swarm --turbo
    ./vegajet-run serve mistral-nano --chats 10 --ctx 250880 --turbo
    python3 tools/m5n/nano.py chat                  # in a second terminal; or: nano.py ask "question"

The source-built path and the workstation's installed `nano-fast` bank are not interchangeable. The public short build supports 1–4 chats at `32768 / chats` tokens, or eight at an explicitly requested context ≤8,192. Requests for 5–10 chats otherwise use the packed ten-lane build (max 250,880 per chat); the server admits **the requested number of requests**, even though ten physical lanes are allocated. Its `/v1/models` distinguishes those counts. The local Fast profile with longer 1–4-chat contexts remains available through the installed launcher and [swarm router](../SWARM.md), not by relabeling the public short build.

For example, `./vegajet-run serve mistral-nano --chats 8 --ctx 250880 --dry-run` selects the packed build with admission capped at eight. Missing builds and oversized contexts fail before card admission. Standalone `nano.py` defaults to the same checkout weights directory; pass `--model` and `--tokenizer` or set `VEGAJET_NANO_MODEL` and `VEGAJET_NANO_TOKENIZER` for custom locations.

Programs use `http://127.0.0.1:8137/v1` (OpenAI style, no key, this computer only, model name `mistral-5-nano`).
The weights have their own licence (Mistral 5 Ecosystem Open-Weight License); read `LICENSE.md` beside them.

## Speed, measured 2026-12-28–29 on 3× MI50 (175 W, 1140 MHz)

| Case | tokens/s | Quality / Notes |
|---|---|---|
| 10 active 250K sessions, Q8 (default) | **89.05** median / 87.61 slowest per chat | 638/640 top-1, mean KL 0.00080, 30/30 facts |
| 10 active 250K sessions, Turbo (`--turbo` INT8 BAR0) | **93.30** median / 92.25 slowest per chat | 634/640 top-1, mean KL 0.00175, 30/30 facts |
| One chat, plain / MTP drafts (earlier short-context) | 214 / **272** (1.27× plain) | Greedy, gated K2 MTP |
| Reading 249,984-token cached prefix (10 slots) | 91.55 ms median | 0 pauses, 0 UE/DE |

## Limits

- Greedy decoding only; 16,384 max output tokens per turn.
- Up to 250,880 tokens per chat across 10 private K8V4 slots (`--long-swarm`).
- Unified HBM/junction/VrMem1 thermal guard enforced by `vegajet-run` (`95/80/126 °C` hard stop). Do not raise prefill chunks past 32 rows.
