# DeepSeek V4.1 Flash 1214 IQ1_M with experts in host RAM (experimental)

All 384 experts per layer of ISTA-DASLab's GSQ-RCO IQ1_M: about 11,000 of 15,360 live on the three cards, the rest in host RAM and are fetched when the router picks them. **Under development: there is no chat server yet.** For daily use take the [pruned DeepSeek](../../recipes/deepseek-v4.1-flash-1214/README.md).

    ./vegajet-run download deepseek-iq1m   # 121 GB
    ./vegajet-run build deepseek-iq1m      # programs in build/engines/deepseek-iq1m/iq1m, kernels in .../hsaco; needs no ROCm

| Program | Does |
|---|---|
| `ds41_iq1m_card_verify --verify-kernels HSACO_DIR` | Expert kernels against CPU answers, no weights needed |
| `iq_planes_probe`, `iq_index_probe` | Attention and index kernels on synthetic data, up to 1M of context |
| `ram_t1_decode --dry SHARD1 PLACEMENT HSACO_DIR INPUT NEW_DIR 1` | Memory plan of the real model, opens no card |
| `ram_t1_decode --iq1m-ram ...` | Decodes recorded token ids and compares or times them |

`PLACEMENT` is [`engines/deepseek/iq1m.place`](../../engines/deepseek/iq1m.place), which expert sits where, chosen from 4,000 tokens of use. `INPUT` files are made with `tools/ram_survey_inputs.py`; they hold token ids and the matching Engram rows, so they need shards 47 and 48 of the official checkpoint.

## Measured 2026-12-23

- 26.0 to 26.2 ms per token (38 tokens/s), one chat, no drafts, over 6,396 tokens, with the kernel set hs42, which the build installs from [`engines/deepseek/kernels/iq1m`](../../engines/deepseek/kernels/README.md). Later sets reached 21.7 ms in single short trials and are not adopted. Kernels compiled from the sources here were not timed.
- Next-token loss against the bit-exact chain: 0.0009 +- 0.0008 nats.
- Needs 64 GB of host RAM (about 30 GB of it for experts), `VJ_ALLOW_GPU=1`, and an outside temperature guard: long runs reach 82 C junction.
- Host copies must use driver-owned (GTT) memory: with ordinary pages a page migration stops all cards for up to 1.2 s.
- Known open fault: the combined prefill option `VJ_IQ_PREFILL_PAIR` gives wrong output with the newest gate/up kernels. It is off by default.
