# Iron Rule

An offline model of three MI50 cards and of each packed model. It checks an optimization idea before you build it, and a compiled kernel before you run it. CPU only; `sim` needs numpy.

```bash
tools/iron_rule/iron-rule list
tools/iron_rule/iron-rule inspect --hw 3x_mi50_gfx906 --model ds41_giga_fitq_tp3 --workload all
tools/iron_rule/iron-rule ram --model ds41_iq1m_tp3          # experts in host RAM
for t in tools/iron_rule/tests/test_*.py; do PYTHONPATH=tools/iron_rule python3 "$t"; done
```

| Model | What the rule has |
|---|---|
| `ds41_giga_fitq_tp3` | DeepSeek, pruned: full measured baseline, speed proofs |
| `ds41_iq1m_tp3` | DeepSeek IQ1_M: RAM model (`ram`, `ram-prove`, `ram-replay`), upper bounds only |
| `qwen4_35b_a3b_udq4kxl_replica`, `_tp3` | Qwen4: one-card measured baseline; none for three cards yet |
| `nemochonk_nano_tp3` | Mistral 5 Nano: sizes and plan; no measured baseline, so no speed proofs |

How to use it: [SKILL.md](SKILL.md). `PROVED` means an idea breaks no modeled limit, not that it is faster: measure it.

This copy differs from the development one in two ways. Paths of the development machine were replaced with neutral names and the spec lock and ledger hashes were made again; no number was changed. The sealed weight samples for `sim` (132 MB) are not included; `tools/sample_weights.py` and `tools/seal_samples.py` make them from the weights.
