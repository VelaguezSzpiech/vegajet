#!/bin/sh
# run.sh FILE OUT: llama.cpp (CPU) scores the engine's tokens
exec nice /srv/dev/projects/qwen4-race/fused/work/ref/ref_score /srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf /srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL/Qwen4-35B-A3B-engram-Q8_0.gguf_file $1 ${T:-12} ${UB:-256} > $2 2> $2.err
