DeepSeek 08c4a71e with host thermal changes. Prefill and single-slot decode use /etc/workstation/llm-thermal.conf. The junction pauses at 88 C. The independent shutdown thresholds are 90 C junction and 72 C HBM. Default HBM pause is 71 C. Both sensors must reach 78/64 C or below to resume. The existing prefill controller still targets 76 C junction.

This thermal release includes host changes in source.tgz. The original host and identical GPU kernels remain in ../08c4a71e. CPU tests only.
