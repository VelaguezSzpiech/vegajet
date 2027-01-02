# Local Nano profiles

The server runs on 127.0.0.1 port 8137. Check `nano-delegate --status` and `gpuq status` before launching it. Run one launcher per lease. A live profile stays fixed. Direct batches use `nano-delegate`; 1–4 interactive workers default to `nano-vibe-worker` through Vibe CLI, not `pi-nano` or `pi-swarm`.

| Vibe worker use | Launcher | Worker config `X-Nano-Profile` |
|---|---|---|
| 1–4, default Q8 | `nano-vibe-fast` | `fast` |
| 1–4, opt-in INT8 exchange; live worker unverified | `nano-vibe-fast-turbo` | `fast-turbo` |

See [the Vibe worker guide](vibe-workers.md) for the matching config and lane commands. The worker requires exactly Vibe 3.2.10 and accepts only `fast` and `fast-turbo` configs; both have real-Vibe/mock-provider wire coverage, but only Fast has earlier live verification. Fast Turbo-Max, Concise, Heretic, other adapter/weight variants, and the ten-slot/staged tiers are unsupported on this path; keep them on the direct path below. Preflight requires original weights and Concise default scale zero on the exact configured endpoint.

## Direct delegate profiles (including 5–10 batches)

| Use | Launcher | Client selection |
|---|---|---|
| 1–4, default Q8 | `nano-fast` | `--profile fast` |
| 2, opt-in INT8 exchange | `nano-fast-turbo` | `--profile fast-turbo` |
| 4, opt-in INT8 plus up to 10% expert mass removed per token | `nano-fast-turbo-max` | `--profile fast-turbo-max` |
| 5–10, golden Q8 | `nano-swarm` or `nano-swarm-golden` | no profile flag |
| 5–10, golden INT8 | `nano-swarm-turbo` | `--turbo` |
| Experimental ten-slot Q8 | `nano-swarm-stage` | `--profile swarm-stage` |
| Experimental ten-slot INT8 | `nano-swarm-stage-turbo` | `--profile swarm-stage-turbo` |
| Experimental ten-slot INT8 with pruning | `nano-swarm-turbo-max` | `--profile swarm-turbo-max` |

Choose Q8 or standard Turbo for the task. Reuse a compatible warm profile when practical. Direct Nano defaults to Q8 and nano-loop defaults to Turbo. Honor explicit settings. Turbo-Max remains opt-in. The suggested counts reflect measured English workloads. Both tiers can change answers. Staged Q8 and Turbo lost to the golden builds on overall throughput at 250K. Max missed 100 visible tokens/s per chat. Leave existing golden services in place.

## Shorter reasoning on demand

The Fast and experimental servers keep the rdsm adapter resident. Plain launches default to scale 0. Only tokens inside the thinking delimiters use the adapter. An explicit `--concise-scale` from 0 to 1 overrides the server default for one request. A client profile ending in `-concise` selects 0.85. These requests use the same running weights.

```bash
nano-delegate --profile fast-concise 'Review this loop for an off-by-one error.'
nano-delegate --profile fast --concise-scale 0 'Explain this proof.'
```

Concise and other adapter variants are unsupported on the Vibe worker path; do not improvise a custom config for them. The worker refuses a server whose advertised default scale is nonzero. For direct delegates, append `-concise` to a direct Fast or staged launcher for default 0.85, or set `NANO_CONCISE_SCALE` before launch. The short names `nano-swarm-concise`, `nano-swarm-turbo-concise` and `nano-swarm-turbo-max-concise` always start staged services. Match with `--profile swarm-concise`, `swarm-turbo-concise` or `swarm-turbo-max-concise`. Golden servers have no adapter. Shorter thinking can change an answer or still hit the cap. Always check visible text and completion status.

## Model choice

Original Q8 is the default. Heretic is a separate, checksum-verified model and is unsupported on the Vibe worker path. For direct delegates, opt in on **both** server and client, for example `nano-fast --heretic` then `nano-delegate --profile fast --heretic 'Summarize this text.'`. Model changes require a fresh lease. Fast and experimental servers keep model histories separate. Original snapshots cannot be preloaded with Heretic. Original-model performance and quality results do not establish Heretic quality.

For HTTP, pin `nano_profile` to the advertised profile, include `nano_weights` as `original` or `heretic`, and optionally pass numeric `concise_scale` on a service with the matching adapter. Inspect `GET /v1/models` before use. For more details see the [operating guide](/srv/dev-bulk/builds/m5n/SWARM.md).
