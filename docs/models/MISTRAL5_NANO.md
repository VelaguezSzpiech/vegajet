# Mistral 5 Nano (NemoChonk-Nano-95B-A7B) on three MI50 cards

Own VegaJet engine (`tools/m5n`, kernels `ops/kernels/m5n`), no llama.cpp.

    ./vegajet-run download mistral-nano   # 55 GB, checked
    ./vegajet-run build mistral-nano
    ./vegajet-run serve mistral-nano      # loading takes about 2.5 minutes
    python3 tools/m5n/nano.py chat        # in a second terminal; or: nano.py ask "question"

Programs use `http://127.0.0.1:8137/v1` (OpenAI style, no key, this computer only, model name `mistral-5-nano`).
The weights have their own licence (Mistral 5 Ecosystem Open-Weight License); read `LICENSE.md` beside them.

## Speed, measured 2026-12-22 on the real weights, greedy, answers equal plain decoding

| Case | tokens/s |
|---|---|
| One chat, plain, 14 prose prompts | 214 |
| One chat, plain, 600 / 2,581 / 8,000 tokens of context | 213 / 192 / 186 |
| One chat with MTP drafts, the same prompts | 272 (250 to 293), 1.27 times plain |
| Four chats, plain / MTP, all together | 513 / 548 |
| Eight chats, plain, all together (engine only) | 721 |
| Reading new text, 512 / 2,048 / 8,000 tokens | 1,147 / 1,133 / 1,092 |
| Reading 8,000 known tokens from the cache | 31 ms |

## Limits

- Greedy decoding only. Answers come in one piece, not word by word.
- 8,192 tokens per chat, up to four chats with MTP.
- The engine pauses at 82 C junction or 69 C memory and goes on below 70 and 62. Do not prefill in chunks of 64 or more.
- Trees of drafts and other draft shapes were tried and were slower than one chain of three.
