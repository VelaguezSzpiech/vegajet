---
name: vegajet-public-release
description: Public VegaJet repo holds all model engines since 2026-12-23; where the release clone is and how to update it
metadata:
  type: project
---

On 2026-12-23 the Qwen4, Mistral 5 Nano, DeepSeek GIGA FITQ and experimental IQ1_M engines plus Iron Rule, X-Ray and MRI went to public `main` of github.com/VelaguezSzpiech/vegajet as one squashed commit (812a80b6), at the owner's request.

**Why:** the owner wants it plug and play for other people (`./vegajet-run download|build|serve NAME`).
**How to apply:** update from the clone `/srv/dev/projects/vegajet-public-release`, branch `release/engines`. Never push lane branches (private paths in their history). Run `tools/privacy_audit.sh` first; its push URL is set to a dummy on purpose. DeepSeek ships 48 tested kernels in `engines/deepseek/kernels/live` because today's sources do not rebuild them exactly. The 93 GB GIGA pack is not hosted. Related: [[qwen4-race]], [[m5n-port]], [[ds41-iq1m-engine]].
