# Local Nano profiles

The server runs on 127.0.0.1 port 8137. Check `nano-delegate --status` and `gpuq status` before launching it. Run one launcher per lease. A live profile stays fixed. Use the same client options with `nano-delegate`, `pi-nano` and `pi-swarm`.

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

Q8 is the default. Choose Turbo or Turbo-Max only on request. The suggested counts reflect measured English workloads. Both tiers can change answers. Staged Q8 and Turbo lost to the golden builds on overall throughput at 250K. Max missed 100 visible tokens/s per chat. Leave existing golden services in place.

## Shorter reasoning on demand

The Fast and experimental servers keep the rdsm adapter resident. Plain launches default to scale 0. Only tokens inside the thinking delimiters use the adapter. An explicit `--concise-scale` from 0 to 1 overrides the server default for one request. A client profile ending in `-concise` selects 0.85. These requests use the same running weights.

```bash
nano-delegate --profile fast-concise 'Review this loop for an off-by-one error.'
nano-delegate --profile fast --concise-scale 0 'Explain this proof.'
pi-nano --profile fast-turbo-concise --no-session
pi-swarm --profile fast-turbo-max --concise-scale 0.85
```

Append `-concise` to a Fast or staged launcher for default 0.85, or set `NANO_CONCISE_SCALE` before launch. The short names `nano-swarm-concise`, `nano-swarm-turbo-concise` and `nano-swarm-turbo-max-concise` always start staged services. Match with `--profile swarm-concise`, `swarm-turbo-concise` or `swarm-turbo-max-concise`. Golden servers have no adapter. Shorter thinking can change an answer or still hit the cap. Always check visible text and completion status.

## Model choice

Original Q8 is the default. Heretic is a separate, checksum-verified model. Opt in on **both** server and client, for example `nano-fast --heretic` then `nano-delegate --profile fast --heretic 'Summarize this text.'`. Model changes require a fresh lease. Fast and experimental servers keep model histories separate. Original snapshots cannot be preloaded with Heretic. Original-model performance and quality results do not establish Heretic quality.

For HTTP, pin `nano_profile` to the advertised profile, include `nano_weights` as `original` or `heretic`, and optionally pass numeric `concise_scale` on a service with the matching adapter. Inspect `GET /v1/models` before use. For more details see the [operating guide](/srv/dev-bulk/builds/m5n/SWARM.md).
