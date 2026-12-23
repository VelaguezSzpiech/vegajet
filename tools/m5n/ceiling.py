#!/usr/bin/env python3
"""NemoChonk-Nano on 3x MI50 TP=3: per-token byte/latency ceiling from the real tensor index.
All outputs are a MODEL (forecast), not a measurement."""
import json, re, collections, sys, math
t = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'tensors.json'))
TP = 3
BW = 839.709e9          # min-card measured HBM2 peak, sealed hw profile
ETA = {'ideal': 0.95, 'measured_fp8_stream': 0.782}   # DS41 silicon G1: FP8 GEMV eta
COLL_US = 12.8          # DS41 silicon G3: LL-BAR0 all-gather
LAUNCH_US = 4.5         # sealed hw profile: AQL launch
B_Q8 = 1.0625                   # GGUF Q8_0 / Q8_DP4A: int8 + one FP16 scale per 32
# Critical-rank share of the sharded work: even 1/3, or 3/8 with the packer's 3:2:3 light-middle-rank layout.
B_MXFP4 = 0.53125               # native E2M1 + UE8M0 g32

def cls(k):
    if k.startswith(('vision', 'patch', 'pre_mm')): return None
    mtp = k.startswith('mtp')
    if k.endswith('weight_scale'): return None
    if '.experts.' in k: return 'mtp_expert' if mtp else 'expert'
    if k == 'tok_embeddings.weight': return 'embed'
    if k == 'output.weight': return 'head'
    if k.endswith(('qscale_weight', 'weight_scale')): return None
    if mtp: return 'mtp_dense'
    if '.attention.' in k: return 'gdp' if any(x in k for x in ('decay', 'conv1d', 'w_beta', 'wo_gate', 'o_norm')) or t_is_gdp(k) else 'sattn'
    if '.ffn.ffn.' in k: return 'ffn'
    if any(x in k for x in ('shared_experts', '.gate.', 'routed_expert', 'router_biases', 'shortcut')): return 'moe_dense'
    return 'norm_res'

gdp_layers = {k.split('.')[1] for k in t if k.startswith('layers.') and 'w_decay' in k}
def t_is_gdp(k): return k.split('.')[1] in gdp_layers

P = collections.Counter()
for k, (d, s, n) in t.items():
    c = cls(k)
    if c is None: continue
    el = math.prod(s) if s else 1
    if c in ('expert', 'mtp_expert'): el = n * 2          # packed fp4: 2 params per byte
    P[c] += el
NE, TOPK, HID, LAT = 512, 10, 4096, 768
moe_layers = P['expert'] // (NE * 2 * HID * LAT)
mixers = len(gdp_layers) + 8
per_expert = 2 * HID * LAT
act_exp = moe_layers * TOPK * per_expert
trunk = P['gdp'] + P['sattn'] + P['ffn'] + P['moe_dense']
# GDP recurrent state, FP32, one read + one write per layer per token (all heads)
gdp_state = len(gdp_layers) * 24 * 128 * 64 * 4 * 2
kv_sparse = 8 * 2048 * 2 * 256          # top-2048 K,V rows at FP8 per sparse layer

def uniq(M): return NE * (1 - (1 - TOPK / NE) ** M)

def us(bytes_total, eta): return bytes_total / TP / (BW * eta) * 1e6

def raw(trunk_b, eta):
    b = trunk * trunk_b + P['head'] * B_Q8 + act_exp * B_MXFP4 + gdp_state + kv_sparse
    return b, us(b, eta)

colls = mixers + 4 + 1      # one all-reduce per mixer (MoE partial rides it), dense FFN, head
print('params (G):', {k: round(v/1e9, 4) for k, v in P.items()})
print(f'moe_layers={moe_layers} gdp_layers={len(gdp_layers)} collectives/token={colls}')
print('Published GGUF: Q8_0 trunk + native MXFP4 experts + Q8 MTP; no re-quantization allowed.')
for sname, share in (('even 8:8:8', 1/3), ('3:2:3', 3/8)):
    for en, eta in ETA.items():
        b, _ = raw(B_Q8, eta)
        h = b * share / (BW * eta) * 1e6
        for extra, lbl in ((0.0, 'HBM only'), (colls*COLL_US, '+collectives'),
                           (colls*COLL_US + 72*4*LAUNCH_US, '+4 launches/block')):
            tot = h + extra
            print(f'RAW {sname:11s} eta={eta:.3f} {lbl:18s} critical card={b*share/1e9:.2f}GB step={tot/1000:.2f}ms {1e6/tot:6.0f} tok/s')

# MTP: draft K steps (mtp block + LM head each) then verify M=K+1 weight-once
mtp_dense = P['mtp_dense']
def mtp(K, p, eta, tb, head_frac=1.0, ovh_us=colls*COLL_US):
    M = K + 1
    draft = K * us(mtp_dense*B_Q8 + 10*per_expert*B_MXFP4 + head_frac*P['head']*B_Q8, eta) + K*2*COLL_US
    verify_b = trunk*tb + P['head']*B_Q8 + moe_layers*uniq(M)*per_expert*B_MXFP4 + M*(gdp_state+kv_sparse)
    verify = us(verify_b, eta) + ovh_us
    acc = 1.0; c = 1.0
    for i in range(K): c *= p[i]; acc += c
    return draft, verify, acc, acc / (draft + verify) * 1e6
print('\nMTP (acceptance is ASSUMED, not measured)')
for label, p in (('low  p=.55/.6/.6', (.55, .6, .6)), ('mid  p=.7/.7/.7', (.7,)*3), ('high p=.85/.85/.85', (.85,)*3)):
    for K in (1, 2, 3):
        for hf, hl in ((1.0, 'full head'), (0.125, 'shortlist head 1/8')):
            d, v, a, r = mtp(K, p, 0.782, B_Q8, hf)
            base = 1e6 / (raw(B_Q8, 0.782)[1] + colls*COLL_US)
            print(f'MTP {label:20s} K={K} {hl:19s} draft={d/1000:.2f}ms verify={v/1000:.2f}ms tok/step={a:.2f} -> {r:4.0f} tok/s ({r/base:.2f}x raw)')

print('\nPREFILL (HBM bound per chunk M, last-token head only; MACs = compute bound)')
for M in (64, 128, 256, 512):
    b = trunk*B_Q8 + moe_layers*uniq(M)*per_expert*B_MXFP4 + M*(gdp_state/2+kv_sparse/8)
    h = us(b, 0.782)
    print(f'M={M:4d} unique experts/layer={uniq(M):.0f} HBM={b/TP/1e9:.1f}GB/card {h/1000:.1f}ms -> {M/h*1e6:6.0f} tok/s')
mac = (trunk + act_exp) / TP
for eff, l in ((1.0, 'peak DP4A 26.8 TMAC/s'), (0.35, '35% of peak')):
    print(f'compute bound per card {mac/1e9:.2f} GMAC/token, {l}: {26.8e12*eff/mac:6.0f} tok/s')
print('1500 tok/s needs', round(1500*mac/26.8e12*100), '% of peak DP4A')
