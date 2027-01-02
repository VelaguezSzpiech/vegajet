# Live DeepSeek (since 2026-12-22)

- Start: `vegajet-ds41` (foreground, loads in about 3.5 minutes, prints READY). Stop: Ctrl-C. Check without cards: `vegajet-ds41 --dry-run`.
- Options: `--wait SECONDS` queue for the cards, `--hours` up to 6 (default 6, a gpuq limit), `--ctx` (default 1,048,576), `--port` (default 8080).
- Use: `pi --offline --provider vegajet-local --model ds41`, or `http://127.0.0.1:8080/v1`.
- `08c4a71e/`: separate copy of engine, kernels, switches and source. `serve.sh` refuses to start if a file differs from `live.sha256`.
- Switches are those of `math_engine_workers/w22_final/final_wide.sh` plus `VJ_LOOP_GUARD=1`; the context limit is 1,048,576 instead of 32,768.
- Prompt cache: `/srv/ai/work/ds41-live-prefix-cache` (mode 700, up to 8 GiB). It holds prompts and answers. To delete them, stop the server and empty the folder.
- Heat: prompt reading pauses at 76 C junction; `guarded.py` stops the server at 82 C junction or 72 C memory. After a stop let the cards cool first.
- Test: `live_test.py` against the running server; results of the first run in `logs/first_test.log`.
- Way back: `install -m 755 vegajet-ds41.before-20261222 ~/.local/bin/vegajet-ds41`. That launcher needs GUARD and asks gpuq for 8 hours without --campaign, above the present 1,800 s limit, so it needs a change before it starts.

Measured live 2026-12-22, one run: prose 111 tok/s, code 112 to 140, short chats 105 to 138. New prompt of 2,372 tokens 10.0 s (3.9 s pauses), 8,081 tokens 55.8 s (36.9 s pauses, warm cards), both again from the cache under 0.1 s. Tool call, second turn, German and Pi worked. Longest prompt tested: 8,081 tokens.
