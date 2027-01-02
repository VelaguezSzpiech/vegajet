cd /srv/dev/projects/qwen4-race/gate/math_engine
for x in "replica" "tp3"; do python3 -B tools/build_qwen4_spec.py --gguf ../../claude/work/meta/q4head.bin --config ../../claude/work/meta/config.json --extra-tensor per_layer_token_embd.weight:Q8_0:128x160003584:21760487424 --layout qwen4_lane --out ../work/qwen4_built --placement $x --spec-id qwen4_35b_a3b_udq4kxl_$x $([ $x = replica ] && echo --arena ../work/qwen4_arena.json) || exit 1; done
python3 - <<'P'
import json
for i in ('replica','tp3'):
    s=json.load(open(f'../work/qwen4_built/models/qwen4_35b_a3b_udq4kxl_{i}.json'))
    print(i,s['totals']['by_component'],s['external_tables'],s['quantization'],s['prune_summary']['avg_bytes_per_routed_expert_full'],s['prune_summary']['routed_bits_per_weight'],s['active_bytes_per_step']['M1'],s['prune_summary']['bytes_per_routed_expert_full_per_layer'],s['totals']['drafter_bytes'])
P
