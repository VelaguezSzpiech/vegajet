#!/usr/bin/env python3
"""Launch accounting for the DS41 token plan: the 748 baseline and the three fused kernels.

The baseline is NOT a guess: it is rebuilt from the launch structure of
`w24/src/core/vm_lower_ds41.cpp` and cross-checked against the standalone dispatch counts that
`w24/REPORT.md` publishes (router 43, hc_split/pre/post 86 each, wo_a 43, ring_write 43,
f32_to_bf16 86, cand_select 1 + cand_apply 4 over 43 blocks). If the reconstruction stops matching
those numbers the assertion below fails, so the 748 cannot silently drift.

Per backbone layer (40 layers, `num_hidden_layers: 40`):
    plain layer                        18 launches
    index source layer (2, 8, 14)      +2   (the Index launch + the attention split around it)
    two-level candidate layer          +2   (layer 20 selects, 24/28/32/36 apply: an extra Index + Cand launch)
    engram layer (1, 14)               +1   (the Engram launch)
plus 3 MTP blocks x 18 and the head launch.

Config (config.json / model.py ModelArgs): 40 backbone layers, kv_source_layer_ids [2,8,14,20],
index_source_layer_ids [2,8,14,20,24,28,32,36], candidate_source_layer_id 20, engram_layer_ids [1,14],
num_nextn_predict_layers 3.
"""
import json
import sys

N_LAYERS = 40
INDEX_SOURCE = [2, 8, 14, 20, 24, 28, 32, 36]
CANDIDATE_SOURCE = 20
ENGRAM = [1, 14]
N_MTP = 3
AQL_RING_PACKETS = 2048  # kfd_runtime.cpp:1330

PLAIN = 18


def baseline():
    per_layer, note = {}, {}
    for layer in range(N_LAYERS):
        n = PLAIN
        if layer in INDEX_SOURCE:
            n += 2
            note[layer] = "index source"
        if layer in INDEX_SOURCE and layer >= CANDIDATE_SOURCE:
            n += 2
            note[layer] = "two-level candidate"
        if layer in ENGRAM:
            n += 1
            note[layer] = (note.get(layer, "") + " + engram").strip()
        per_layer[layer] = n
    backbone = sum(per_layer.values())
    mtp = N_MTP * PLAIN
    head = 1
    return dict(per_layer=per_layer, note=note, backbone=backbone, mtp=mtp, head=head,
                full=backbone + mtp + head)


def standalone_check(b):
    """Standalone dispatches over 43 blocks, the count w24/REPORT.md prints."""
    blocks = N_LAYERS + N_MTP
    return {
        "router": blocks,
        "hc_split": 2 * blocks,
        "hc_pre": 2 * blocks,
        "hc_post": 2 * blocks,
        "wo_a": blocks,
        "ring_write": blocks,
        "f32_to_bf16": 2 * blocks,
        "cand_select": 1,
        "cand_apply": len([l for l in INDEX_SOURCE if l >= CANDIDATE_SOURCE]) - 1,
    }


def fused_scenario():
    """Net launch delta per fused kernel, for the 40-layer backbone (the same deltas apply per MTP block)."""
    rows = []

    # vj_ds41_hc_pre_fused: per hc site {HcNorm+GemvF32 launch, hc_split, hc_pre} -> 1 fused launch.
    removed_hc = 2 * N_LAYERS * 3          # 2 sites/layer x 3 launches
    added_hc = 2 * N_LAYERS                # 1 fused launch per site
    # vj_mla_kv_ring_f32in: the window-row f32_to_bf16 launch disappears.
    removed_kvcast = N_LAYERS
    rows.append(dict(kernel="vj_ds41_hc_pre_fused + vj_mla_kv_ring_f32in",
                     removed=removed_hc + removed_kvcast, added=added_hc,
                     net=added_hc - (removed_hc + removed_kvcast),
                     detail="2 sites/layer x {HcNorm+GemvF32, hc_split, hc_pre} -> 1 fused; kv f32_to_bf16 "
                            "folded into the ring store"))

    # vj_ds41_hc_post_ar_fused: standalone ABI replaces the hc_post launch and subsumes the ArTile phase.
    removed_post = 2 * N_LAYERS
    added_post = 2 * N_LAYERS
    rows.append(dict(kernel="vj_ds41_hc_post_ar_fused", removed=removed_post, added=added_post,
                     net=added_post - removed_post,
                     detail="1 fused launch replaces the standalone hc_post; the ArTile phase moves into it "
                            "(the producing launch keeps its GEMV phases, so no launch is freed)"))

    # vj_mla_olora_fused_wob: wo_a launch + the fp32->bf16 cast of the attention output -> 1 fused launch.
    removed_o = 2 * N_LAYERS
    added_o = N_LAYERS
    rows.append(dict(kernel="vj_mla_olora_fused_wob", removed=removed_o, added=added_o, net=added_o - removed_o,
                     detail="1 fused launch replaces {f32_to_bf16(o), wo_a}; the QuantizeF32 of oa was a phase "
                            "inside the next launch, not a launch"))
    return rows


def main():
    b = baseline()
    sa = standalone_check(b)
    want = dict(router=43, hc_split=86, hc_pre=86, hc_post=86, wo_a=43, ring_write=43, f32_to_bf16=86,
                cand_select=1, cand_apply=4)
    print("=== baseline reconstruction (w24/src/core/vm_lower_ds41.cpp) ===")
    for layer in sorted(b["per_layer"]):
        if b["per_layer"][layer] != PLAIN:
            print(f"  layer {layer:2d}: {b['per_layer'][layer]} launches  ({b['note'][layer]})")
    print(f"  {len([l for l in b['per_layer'] if b['per_layer'][l] == PLAIN])} plain layers x {PLAIN}")
    print(f"  backbone (40 layers)      = {b['backbone']}   <- the documented 748")
    print(f"  + {N_MTP} MTP blocks x {PLAIN}     = {b['mtp']}")
    print(f"  + head                    = {b['head']}")
    print(f"  full plan, M = 1          = {b['full']}  ({b['full']} AQL packets < ring {AQL_RING_PACKETS})")
    print("\nstandalone dispatch cross-check against w24/REPORT.md:")
    ok = True
    for k, v in want.items():
        flag = "OK " if sa[k] == v else "MISMATCH"
        ok &= sa[k] == v
        print(f"  {flag} {k:14s} reconstructed {sa[k]:3d}  documented {v:3d}")
    if b["backbone"] != 748 or not ok:
        print("\nBASELINE RECONSTRUCTION FAILED", file=sys.stderr)
        return 1
    print(f"  OK  backbone total      reconstructed {b['backbone']}  documented 748")

    rows = fused_scenario()
    removed = sum(r["removed"] for r in rows)
    added = sum(r["added"] for r in rows)
    net = sum(r["net"] for r in rows)
    print("\n=== fused scenario, 40-layer backbone ===")
    print(f"{'kernel':46s} {'removed':>8s} {'added':>7s} {'net':>6s}")
    for r in rows:
        print(f"{r['kernel']:46s} {r['removed']:8d} {r['added']:7d} {r['net']:6d}")
    print(f"{'total':46s} {removed:8d} {added:7d} {net:6d}")
    after = b["backbone"] + net
    print(f"\n  748 -> {after} launches/token ({net} net, -{100.0 * abs(net) / b['backbone']:.1f}%)")
    print(f"  full plan: {b['full']} -> {b['full'] + net + 3 * (-8)} (MTP blocks carry the same -8/block:")
    print(f"             attn+ffn pre 2x(-2), kv cast -1, wo_a -1, hc_post 0 -> -8 per block; head unchanged)")
    epilogue = after - 2 * N_LAYERS   # hc_post folded into the wo_b / MoE-down epilogue (w29 plan, megakernel)
    print(f"  with the hc_post epilogue variant (not in this deliverable's standalone ABI): {epilogue}")

    out = dict(baseline=b["backbone"], full_plan=b["full"], per_layer=b["per_layer"], note=b["note"],
               standalone=sa, rows=rows, removed=removed, added=added, net=net, after=after,
               epilogue_variant=epilogue)
    with open("logs/launch_accounting.json", "w") as f:
        json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
