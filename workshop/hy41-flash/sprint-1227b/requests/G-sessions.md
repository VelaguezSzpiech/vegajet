# G: coordinator only — exactness check, not a speed promotion

`hy41/s1227b-spg` c8cbdc23 on bab54646. No new kernel, module, queue or guard. Inert candidate `$DEV_BULK/builds/hy41/s1227b/spg/candidate-c8cbdc23` built by `spg/work/{build.sh,stage.py}`. SHA256 live.sha256 `8037122bbd72194257e8cba4668be28b571bc83682c38355a6ca80df58c941a9`, engine `ae5729bdefeb9be3b9b9f90f1a618d5ebdd401ef75b6d0f04d39dcf67dfd1190`. M3's two Python runtime lines (way 31/128 and four switches) retained. No device use by G. No installation or tag. CPU proof `spg/work/{check2,sim,deep,stripe}.log`; see MULTI-SESSION.md for evidence and limitations. Full release privacy audit has existing tree/history matches; do not publish.

If authorized and after all ordinary checks, use the coordinator's normal guarded, reversible staging and monitoring procedure for this **new** manifest. Do not alter an existing approved manifest or bypass any preflight, cut-off or guard. Stop if staging or admission unavailable. Once the coordinator has that exact candidate admitted at the measuring path and verified its hashes, server command (only the coordinator, not G):

```sh
cd "$DEV_PROJECTS/hy41-flash"
./card.sh live 420 0 -- "$DEV_BULK/builds/hy41/prod/live/serve.sh" 18107 4096 --stock --session-mib 768 --session-slots 8
```

Once ready, from a second shell, exact loopback client:

```sh
cd "$DEV_PROJECTS/hy41-flash/spg/src"
python3 -B tests/hy41_sprint/session_client.py 18107 ../../sprint-1227b/sessions/*-A.jsonl ../../sprint-1227b/sessions/*-B.jsonl
```

Require `PASS replay 7 fresh comparisons + 2 parallel branches`, all returned IDs identical to their corresponding cold requests, 0/1024/1280/1280/2560/1280/2560 rows reused for the seven multi requests, 1024 vs 0 for shared vs isolated branch. Keep device best-logit hashes and compare paired cases. Stop normally and verify guard logs, heat, RAS and drain. Always restore the prior measuring tree. No disk option for this first test. Then, only if approved, repeat uncensored; long/restart, byte-level and 6/6 gates remain before any release. This is a private server trial, not authorization to install. Expected gain: DERIVED 9,984 fewer reader rows of 16,414 in these seven turns, minus D2H/H2D + verification and unchanged switches. At the historical 64K and 200K misses, avoiding most of 237 and 838 seconds respectively is the opportunity, **not** a GPU measurement. No change to decode tok/s expected.
