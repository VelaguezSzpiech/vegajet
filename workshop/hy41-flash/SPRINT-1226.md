# Sprint 12-26 about 21:45 to 00:40 (owner unparked the project)

## Owner approvals (his own words in the session goal, they lift older locks in HANDOFF.md)
1. Quality-gated Turbo decode APPROVED. Bit-exact path stays selectable (`--exact`). Measure quality (KLD, multi-text greedy) before any lever is promoted; drift at most about 1 to 3 % KLD / eval impact.
   - Q8 dense/attention trunk (out, q_a+kv_a, q_b+k_b, values, ffn_out, ffn_first, engram_kv; keep head/norms Q8 if sensitive) to W4 (v_dot8_i32_i4 / XOR-8 W4).
   - Confidence-gated dynamic top-k expert routing (top-16 to about 8..10 on confident tokens).
   - NEVER double-quantize the IQ2/IQ3 GGUF experts. LUT-free experts only if clean FP8/BF16 Hy4.1 source weights are already on disk.
2. Prefill may use 8-bit (v_dot4), W4 (v_dot8) or FP16 math, quality-gated; keep an exact-sum fallback flag.
3. No hardware settings (clocks, power caps, fans, sysfs). TMem < 75 C, 0 UE, 0 DE. No Neon, no Astra. Do not repeat closed dead ends in LEARNED.tsv.
4. /srv/dev-bulk/builds/hy41/prefill/state13-hdd may be deleted after one quick check, only if disk is tight (45 GB free now: not tight).

## Goals
Raw decode 148 -> 185..225 tok/s. Drafted: 260..320+ en, 300..370+ code/tools, 400..500+ edits. Prefill 541 -> 1000..1500+ tok/s and prompts over 2048. One merged prefill + draft binary. A measured number is the only result; be honest about what is out of reach.

## Rules for agents
- Workers prepare on the CPU only. NEVER run card.sh or gpuq yourself: the coordinator starts every card run. When a run is ready, END your task with: the exact command line, what it decides, the forecast, the pass/fail rule. You will be continued with the result.
- Read HANDOFF.md, LEARNED.tsv (your topic), RAW-RACE.md (your topic), OPUS-LOOP.md. Use light.sh / sim.sh / heavy.sh; time limit on everything.
- Work only in your own git worktree/branch and /srv/dev-bulk/builds/hy41/<lane>. Commit after each step. No push.
- Stand-in card memory starts as junk, never zeros. Comparisons count clears and copies. Test verdict scripts on real card logs.
- Never go around a lane block (prefill/work/NO-CARDS, faultguard) or a permission refusal: report it.
- Card runs cost heat: at most about 100 s of calculation a load, most needed arm first.
- Deadline: card-ready work must be with the coordinator by 23:15 at the latest; small first runs much earlier. Ship a smaller working thing rather than a big unfinished one.
