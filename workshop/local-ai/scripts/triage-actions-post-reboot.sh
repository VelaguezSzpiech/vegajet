#!/usr/bin/env bash
# Historical 100 W-era triage recipes; current policy: ~/local-ai/RIG-POLICY.md.
# Post-reboot queue from results/opus-triage-next-actions.md (A2-A5).
# Do NOT run before the scheduled reboot; arm-matching forbids crossing the power-state boundary.
# Preconditions for every action: guard alive, power1_cap=100000000, MI50 temps <60C, port 18110 free.
set -euo pipefail
cd $HOME/local-ai

# --- Re-baseline first (post-reboot winner, 68K q8_0 + MTP n3) ---
# python3 scripts/mi50-flash-test.py --mode server --mixed --label postreboot-mtp-n3-68k \
#   --ncmoe 6 --split 42,6 --ctx 73728 --cap 100 \
#   --request results/flash-20261108-68k.request.json \
#   --extra "--moe-cache-mib 0 -ub 1024 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp \
#   -md $AI_MODELS/flash-next-drafts/mtp-Qwen3.8-Flash-Next-Q4_0.gguf -ncmoed 1 -devd ROCm0 --spec-draft-n-max 3"

# --- A2: divergent-history correctness gate ---
# Start MTP server on 18111 and no-draft server on 18112 (report §3 Action 2 command), then:
# python3 scripts/divergent_test.py mtp   --port 18111
# python3 scripts/divergent_test.py nodraft --port 18112

# --- A3: MTP n-max 3/4/5/3 interleaved at 8K (p-min held at default 0.0) ---
# for N in 3 4 5 3; do
#   python3 scripts/mi50-flash-test.py --mode server --mixed --label mtp-n${N} \
#     --ncmoe 5 --split 42,6 --ctx 10240 --cap 100 \
#     --request results/flash-20261108-8k.request.json \
#     --extra "--moe-cache-mib 0 -ub 1024 --spec-type draft-mtp \
#     -md $AI_MODELS/flash-next-drafts/mtp-Qwen3.8-Flash-Next-Q4_0.gguf -ncmoed 1 -devd ROCm0 \
#     --spec-draft-n-max ${N} --spec-draft-p-min 0"
# done

# --- A4: ngram-mod stacked on MTP, edit fixture (turn 1 only) ---
# python3 scripts/mi50-flash-test.py --mode server --mixed --label edit-mtp3 --ncmoe 5 --split 42,6 \
#   --ctx 10240 --cap 100 --request results/edit8k.request.json \
#   --extra "--moe-cache-mib 0 -ub 1024 --spec-type draft-mtp -md $AI_MODELS/flash-next-drafts/mtp-Qwen3.8-Flash-Next-Q4_0.gguf -ncmoed 1 -devd ROCm0 --spec-draft-n-max 3"
# python3 scripts/mi50-flash-test.py --mode server --mixed --label edit-mtp3-ngram --ncmoe 5 --split 42,6 \
#   --ctx 10240 --cap 100 --request results/edit8k.request.json \
#   --extra "--moe-cache-mib 0 -ub 1024 --spec-type draft-mtp,ngram-mod --spec-ngram-mod-n-max 4 -md $AI_MODELS/flash-next-drafts/mtp-Qwen3.8-Flash-Next-Q4_0.gguf -ncmoed 1 -devd ROCm0 --spec-draft-n-max 3"

# --- A5: draft-context VRAM trim then spend on expert cache ---
# Add to the 68K winner: --spec-draft-n-ubatch 128 -lv 5 ; then a third arm with --moe-cache-mib 512.
