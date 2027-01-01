# Hy4.1 Flash on three MI50: the daily server

    vegajet-hy41                 # uncensored, 1,048,576 tokens of context, drafts on
    vegajet-hy41 --stock         # the original weights
    vegajet-hy41 --dry-run       # checks the files, opens no card

Chat page: http://127.0.0.1:8100 . Programs: http://127.0.0.1:8100/v1 (OpenAI style: chat/completions, completions, models), model `hy4.1-flash`.
Ctrl-C ends it and frees the cards. It ends by itself after `--hours` (6 at most, the limit of the GPU queue).

- One request at a time, others wait. The next word is always the most likely one: temperature and top_p have no effect.
- `reasoning_effort`: `high` or `no_think`. `drafts: false` switches the draft model off for one request (same text, slower).
- A chat goes on from what the cards hold: only the new part of the conversation is read.
- Heat sets the speed of long answers and long reading: the engine slows down from 75 C (chip) or 69 C (memory), pauses at 79 or 70, the guard ends it at 81 or 72.
- `serve.sh` is started through the GPU queue only. Memory error counters are compared before and after.

Files: `hy41_flash` engine, `mod/` and `pmod/` kernels, `hy41_serve.py` server, `guarded.py` heat guard, `cert.py` release test, `source.tgz` the source of COMMIT.
