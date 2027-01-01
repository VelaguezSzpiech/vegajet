#!/usr/bin/env python3
"""Extract full consecutive-position DSpark + tree + confidence + suffix traces across all 16 IQ1_S captures.
Batches all 16 prompts through each MoE layer so all 384 experts are read from disk ONLY ONCE.
"""
import gc, json, os, resource, struct, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

R = Path('/srv/dev/projects/ds41-iq1m')
O = Path('/srv/dev/projects/ornith-prefill-68222e/ornith-mi50-engine-68222e/engine/source/tools/dsv41')
sys.path[:0] = [str(R / 'iq1s/src/tools'), str(O)]
from ram_t1_weights import Weights
import dspark_ref as ref

torch.set_num_threads(6)
torch.set_grad_enabled(False)

CACHE = R / 'accept/work/cache'
CACHE.mkdir(parents=True, exist_ok=True)
CAPS = sorted((R / 'iq1s/work/caps').glob('*.cap'))


def load_cap(f: Path):
    b = f.read_bytes()
    n, np_ = struct.unpack('<2I', b[:8])
    o = 8
    d = {}
    for k, t, s in (
        ('ids', 'i4', (n,)),
        ('top', 'i4', (n,)),
        ('picks', 'i4', (n, 3, 512)),
        ('h', 'f4', (n, 5120)),
        ('win', 'f4', (n, 3, 512)),
        ('glob', 'f4', (n, 512)),
        ('taps', 'f4', (n, 3, 5120)),
    ):
        c = int(np.prod(s))
        if k in ('ids', 'taps'):
            d[k] = torch.from_numpy(np.frombuffer(b, t, c, o).reshape(s).copy())
        o += 4 * c
    return n, np_, d


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main():
    t0 = time.time()
    W = Weights('$MNT/ai-active/models/deepseek/v4.1-flash-1214-gsq-rco-iq1s', str(R / 'iq1s/work/cpu/decode.so'))
    ck = ref.Ckpt(Path('$MNT/e/models-test/deepseek-v4.1-flash-1214'))
    c = json.load(open('$MNT/e/models-test/deepseek-v4.1-flash-1214/config.json'))
    c = c.get('text_config', c)
    noise_id = int(c['dspark_noise_token_id'])

    # Load all 16 captures
    items = []
    need_emb = {noise_id}
    for f in CAPS:
        name = f.stem
        n, p, d = load_cap(f)
        a = torch.arange(p, n - 5, dtype=torch.long)
        need_emb.update(d['ids'][a].tolist())
        items.append(dict(name=name, n=n, p=p, ids=d['ids'], taps=d['taps'], a=a))
    print(f'Loaded {len(items)} caps, total anchors={sum(len(x["a"]) for x in items)}, RSS={rss_mb():.0f} MB', flush=True)

    # Check if all xraw are already cached
    if all((CACHE / f'{it["name"]}_xraw.npy').exists() for it in items):
        print('All xraw already cached, skipping body!', flush=True)
    else:
        DS = ref.Drafter(ck, dict(
            hidden_size=5120, hc_mult=4, rms_norm_eps=1e-20, hc_eps=1e-6,
            hc_sinkhorn_iters=20, num_attention_heads=64, head_dim=512,
            qk_rope_head_dim=64, o_groups=8, sliding_window=128,
            dspark_num_experts_per_tok=3, routed_scaling_factor=1.5,
            swiglu_limit=10, rope_theta=10000,
        ))
        # Seed ring tensors per prompt & per block
        rings = [[None] * len(items) for _ in range(3)]
        for idx, it in enumerate(items):
            DS.ring = [{} for _ in range(3)]
            DS.seed(0, it['taps'].flatten(1))
            for b in range(3):
                rings[b][idx] = torch.stack([DS.ring[b][i] for i in range(it['n'])])
            it['taps'] = None  # free taps immediately
        DS.ring = [{} for _ in range(3)]
        gc.collect()
        print(f'Seeded all 16 rings in {time.time()-t0:.1f}s, RSS={rss_mb():.0f} MB', flush=True)

        # Build batched input embeddings across all 16 prompts
        emb_map = {t: W.read('token_embd.weight', t, 1)[0] for t in need_emb}
        T = 5
        slices = []
        x_in_list = []
        off = 0
        for it in items:
            A = len(it['a'])
            ids_blk = torch.full((A, T), noise_id, dtype=torch.long)
            ids_blk[:, 0] = it['ids'][it['a']].long()
            x_in_list.append(torch.stack([emb_map[t] for t in ids_blk.flatten().tolist()]).view(A * T, 5120))
            slices.append((off, off + A * T, A, it['a']))
            off += A * T
        emb_all = torch.cat(x_in_list, 0)
        del x_in_list, emb_map
        gc.collect()

        # Run 3 blocks: per-prompt batched attention + single all-prompt MoE!
        N_tot = emb_all.shape[0]
        h = emb_all.unsqueeze(1).repeat(1, DS.hc, 1)
        del emb_all
        pre = torch.zeros(N_tot, DS.hc)
        pre[:, 0] = 1.0
        K = 128

        for b in range(3):
            tb = time.time()
            B = f'mtp.{b}.'
            res = h
            a_pre, a_post, a_comb = DS.hc_mixes(h, B + 'hc_attn')
            x = ref.rms((pre.unsqueeze(-1) * h).sum(1), DS.W(B + 'attn_norm.weight'), DS.eps)

            # Per-prompt attention
            w = lambda k: DS.W(f'mtp.{b}.attn.{k}')
            wq_a = w('wq_a.weight'); q_norm = w('q_norm.weight'); wq_b = w('wq_b.weight')
            wkv = w('wkv.weight'); kv_norm = w('kv_norm.weight'); sink = w('attn_sink')
            wo_a = w('wo_a.weight').view(8, -1, 4096); wo_b = w('wo_b.weight')

            y_att = torch.empty(N_tot, 5120, dtype=torch.float32)
            for idx, (s0, s1, A, a) in enumerate(slices):
                pos = a[:, None] + torch.arange(T)
                near = a[:, None] - K + torch.arange(K)
                ok = near >= 0
                fc = DS.fc[pos.flatten()]
                xp = x[s0:s1]
                q = ref.rms(xp @ wq_a.T, q_norm, DS.eps)
                q = (q @ wq_b.T).view(A * T, 64, 512)
                q = torch.cat([q[..., :-64], ref.rope(q[..., -64:], fc)], -1).view(A, T * 64, 512)
                kv = ref.rms(xp @ wkv.T, kv_norm, DS.eps)
                kv = ref.fp8_round(torch.cat([kv[:, :-64], ref.rope(kv[:, -64:], fc)], -1)).view(A, T, 512)
                ring = rings[b][idx]
                keys = torch.cat([ring[near.clamp_min(0)], kv], 1)
                sc = (q @ keys.transpose(1, 2)) * (512.0 ** -0.5)
                sc = sc.masked_fill(~torch.cat([ok, torch.ones(A, T, dtype=torch.bool)], 1)[:, None], -torch.inf).view(A, T, 64, -1)
                pr = torch.cat([sc, sink.view(1, 1, 64, 1).expand(A, T, 64, 1)], -1).softmax(-1)[..., :-1]
                o = (pr.view(A, T * 64, -1) @ keys).view(A * T, 64, 512)
                o = torch.cat([o[..., :-64], ref.rope(o[..., -64:], fc, inverse=True)], -1)
                o = ref.fp8_round(o.reshape(A * T, 8, -1))
                y_att[s0:s1] = torch.einsum('tgd,grd->tgr', o, wo_a).flatten(1) @ wo_b.T
                rings[b][idx] = None
            h = a_post.unsqueeze(-1) * y_att.unsqueeze(1) + (a_comb.unsqueeze(-1) * res.unsqueeze(2)).sum(1)
            del y_att, res, x, a_post, a_comb
            # Clear attention weights from DS.cache to save RAM
            for k in list(DS.cache.keys()):
                if k.startswith(f'mtp.{b}.attn.'):
                    del DS.cache[k]
            gc.collect()
            print(f'Block {b} attn done in {time.time()-tb:.1f}s, RSS={rss_mb():.0f} MB', flush=True)

            tm = time.time()
            res = h
            f_pre, f_post, f_comb = DS.hc_mixes(h, B + 'hc_ffn')
            x = ref.rms((a_pre.unsqueeze(-1) * h).sum(1), DS.W(B + 'ffn_norm.weight'), DS.eps)
            y_moe, _ = DS.moe(b, x)
            h = f_post.unsqueeze(-1) * y_moe.unsqueeze(1) + (f_comb.unsqueeze(-1) * res.unsqueeze(2)).sum(1)
            pre = f_pre
            del y_moe, res, x, f_post, f_comb, a_pre
            for k in list(DS.cache.keys()):
                if k.startswith(f'mtp.{b}.'):
                    del DS.cache[k]
            gc.collect()
            print(f'Block {b} MoE done in {time.time()-tm:.1f}s (total {time.time()-tb:.1f}s), RSS={rss_mb():.0f} MB', flush=True)

        x_raw_all = (pre.unsqueeze(-1) * h).sum(1)
        del h, pre, DS
        gc.collect()
        for idx, (s0, s1, A, a) in enumerate(slices):
            np.save(CACHE / f'{items[idx]["name"]}_xraw.npy', x_raw_all[s0:s1].view(A, T, 5120).numpy())
        del x_raw_all
        gc.collect()
        print(f'Saved all 16 xraw files in {time.time()-t0:.1f}s!', flush=True)

    # Phase 2: Head projection + Markov top-K + multi-candidate tree + suffix features
    nw = ck.get('mtp.2.norm.weight').float()
    me = ck.get('mtp.2.markov_head.embed.weight').float()
    mh = ck.get('mtp.2.markov_head.head.weight').float()
    cw = ck.get('mtp.2.confidence_head.proj.weight').float()

    # Process prompts in groups of 4 so output.weight is only scanned 4 times (peak RAM ~1.8 GB)
    traces = {}
    for g0 in range(0, len(items), 4):
        grp = items[g0:g0 + 4]
        tg = time.time()
        raws = [torch.from_numpy(np.load(CACHE / f'{it["name"]}_xraw.npy')) for it in grp]
        norms = [ref.rms(r.view(-1, 5120), nw, 1e-20) for r in raws]
        xn_cat = torch.cat(norms, 0)
        base_cat = torch.empty(len(xn_cat), 129280, dtype=torch.float32)
        for i in range(0, 129280, 8192):
            m = min(8192, 129280 - i)
            base_cat[:, i:i + m] = F.linear(xn_cat, W.read('output.weight', i, m))
        del norms, xn_cat

        off = 0
        for idx, it in enumerate(grp):
            name = it['name']; ids = it['ids']; p = it['p']; a = it['a']; A = len(a)
            raw = raws[idx]  # [A, 5, 5120]
            base = base_cat[off:off + A * 5].view(A, 5, 129280)
            off += A * 5

            def step_topk(j, prev_id, k=4):
                e = me[prev_id]
                conf = torch.sigmoid(torch.cat([raw[:, j], e], -1) @ cw.T).flatten()
                sc = base[:, j] + e @ mh.T
                tv, ti = sc.topk(k, dim=-1)
                lse = torch.logsumexp(sc, dim=-1)
                return ti, tv, lse, conf, sc

            anc = ids[a].long()
            # Slot 0: top-5 + full scores for suffix scoring
            r0_id, r0_val, r0_lse, r0_conf, s0_full = step_topk(0, anc, k=5)

            # Linear chain (slots 0..4, top-4 each)
            lin_id = torch.empty(A, 5, 4, dtype=torch.int32)
            lin_val = torch.empty(A, 5, 4, dtype=torch.float32)
            lin_lse = torch.empty(A, 5, dtype=torch.float32)
            lin_conf = torch.empty(A, 5, dtype=torch.float32)
            lin_id[:, 0] = r0_id[:, :4].int(); lin_val[:, 0] = r0_val[:, :4]
            lin_lse[:, 0] = r0_lse; lin_conf[:, 0] = r0_conf
            prev = r0_id[:, 0]
            for j in range(1, 5):
                ti, tv, lse, cf, _ = step_topk(j, prev, k=4)
                lin_id[:, j] = ti.int(); lin_val[:, j] = tv
                lin_lse[:, j] = lse; lin_conf[:, j] = cf
                prev = ti[:, 0]

            # Branches from root runner-ups r=1,2,3 (b1, c1, d1)
            br_d1_id = torch.empty(A, 3, 2, dtype=torch.int32)
            br_d1_val = torch.empty(A, 3, 2, dtype=torch.float32)
            br_d1_lse = torch.empty(A, 3, dtype=torch.float32)
            br_d1_conf = torch.empty(A, 3, dtype=torch.float32)
            for r in range(3):
                ti, tv, lse, cf, _ = step_topk(1, r0_id[:, r + 1], k=2)
                br_d1_id[:, r] = ti.int(); br_d1_val[:, r] = tv
                br_d1_lse[:, r] = lse; br_d1_conf[:, r] = cf

            # Depth-2 continuations for b1->b2 and c1->c2
            br_d2_id = torch.empty(A, 2, 2, dtype=torch.int32)
            br_d2_val = torch.empty(A, 2, 2, dtype=torch.float32)
            br_d2_lse = torch.empty(A, 2, dtype=torch.float32)
            br_d2_conf = torch.empty(A, 2, dtype=torch.float32)
            for r in range(2):
                ti, tv, lse, cf, _ = step_topk(2, br_d1_id[:, r, 0].long(), k=2)
                br_d2_id[:, r] = ti.int(); br_d2_val[:, r] = tv
                br_d2_lse[:, r] = lse; br_d2_conf[:, r] = cf

            # Depth-3 continuation for b1->b2->b3
            ti, tv, lse, cf, _ = step_topk(3, br_d2_id[:, 0, 0].long(), k=1)
            br_d3_id = ti[:, 0].int(); br_d3_val = tv[:, 0]; br_d3_lse = lse; br_d3_conf = cf

            # Fork at depth 1 along primary: a1 -> alt2 -> cont3 -> cont4
            f1_d2_id, f1_d2_val, f1_d2_lse, f1_d2_conf, _ = step_topk(2, lin_id[:, 1, 1].long(), k=2)
            f1_d3_id, f1_d3_val, f1_d3_lse, f1_d3_conf, _ = step_topk(3, f1_d2_id[:, 0].long(), k=1)

            # Fork at depth 2 along primary: a1 -> a2 -> alt3 -> cont4
            f2_d3_id, f2_d3_val, f2_d3_lse, f2_d3_conf, _ = step_topk(3, lin_id[:, 2, 1].long(), k=2)

            # Suffix lookup in prompt + answer so far (ids[:pos+1]) + DSpark scoring of suffix token!
            ids_list = ids.tolist()
            sfx_len = np.zeros(A, dtype=np.int32)
            sfx_tok = np.full((A, 5), -1, dtype=np.int32)
            sfx_p0 = np.zeros(A, dtype=np.float32)
            sfx_logit0 = np.full(A, -1e9, dtype=np.float32)
            for i_a in range(A):
                pos_a = int(a[i_a])
                for L in range(min(16, pos_a), 0, -1):
                    pat = ids_list[pos_a + 1 - L:pos_a + 1]
                    found = -1
                    for j_s in range(pos_a - L, -1, -1):
                        if ids_list[j_s:j_s + L] == pat:
                            found = j_s + L
                            break
                    if found != -1:
                        sfx_len[i_a] = L
                        cont = ids_list[found:min(found + 5, pos_a + 1)]
                        for k_c, tk in enumerate(cont):
                            sfx_tok[i_a, k_c] = tk
                        if cont:
                            sc0 = float(s0_full[i_a, cont[0]])
                            sfx_logit0[i_a] = sc0
                            sfx_p0[i_a] = float(np.exp(sc0 - float(r0_lse[i_a])))
                        break
            del s0_full

            # Also DSpark Markov continuation for suffix token 0 (at slot 1) when sfx_tok[0] >= 0
            sfx_valid = torch.from_numpy(sfx_tok[:, 0]).long().clamp_min(0)
            sfx_c1_id, sfx_c1_val, sfx_c1_lse, sfx_c1_conf, _ = step_topk(1, sfx_valid, k=1)

            truth = ids[a[:, None] + torch.arange(1, 6)].int()
            ok = (lin_id[:, :, 0] == truth).long().cumprod(1)
            print(f'  {name:8s}: A={A:3d} unif_lin5={1+ok.sum(1).float().mean():.3f} '
                  f'slot0_top1={ok[:,0].float().mean():.3f} top2={(r0_id[:,:2].int()==truth[:,0:1]).any(1).float().mean():.3f}', flush=True)

            traces[name] = dict(
                ids=ids.numpy(), p=int(p), a=a.numpy(),
                r0_id=r0_id.int().numpy(), r0_val=r0_val.numpy(), r0_lse=r0_lse.numpy(), r0_conf=r0_conf.numpy(),
                lin_id=lin_id.numpy(), lin_val=lin_val.numpy(), lin_lse=lin_lse.numpy(), lin_conf=lin_conf.numpy(),
                br_d1_id=br_d1_id.numpy(), br_d1_val=br_d1_val.numpy(), br_d1_lse=br_d1_lse.numpy(), br_d1_conf=br_d1_conf.numpy(),
                br_d2_id=br_d2_id.numpy(), br_d2_val=br_d2_val.numpy(), br_d2_lse=br_d2_lse.numpy(), br_d2_conf=br_d2_conf.numpy(),
                br_d3_id=br_d3_id.numpy(), br_d3_val=br_d3_val.numpy(), br_d3_lse=br_d3_lse.numpy(), br_d3_conf=br_d3_conf.numpy(),
                f1_d2_id=f1_d2_id.int().numpy(), f1_d2_val=f1_d2_val.numpy(), f1_d2_lse=f1_d2_lse.numpy(), f1_d2_conf=f1_d2_conf.numpy(),
                f1_d3_id=f1_d3_id[:, 0].int().numpy(), f1_d3_val=f1_d3_val[:, 0].numpy(), f1_d3_lse=f1_d3_lse.numpy(), f1_d3_conf=f1_d3_conf.numpy(),
                f2_d3_id=f2_d3_id.int().numpy(), f2_d3_val=f2_d3_val.numpy(), f2_d3_lse=f2_d3_lse.numpy(), f2_d3_conf=f2_d3_conf.numpy(),
                sfx_len=sfx_len, sfx_tok=sfx_tok, sfx_p0=sfx_p0, sfx_logit0=sfx_logit0,
                sfx_c1_id=sfx_c1_id[:, 0].int().numpy(), sfx_c1_val=sfx_c1_val[:, 0].numpy(), sfx_c1_lse=sfx_c1_lse.numpy(),
            )
        del base_cat, raws
        gc.collect()
        print(f'Group {g0}..{g0+len(grp)-1} head done in {time.time()-tg:.1f}s, RSS={rss_mb():.0f} MB', flush=True)

    torch.save(traces, CACHE / 'all16_traces.pt')
    print(f'ALL DONE in {time.time()-t0:.1f}s -> {CACHE / "all16_traces.pt"}', flush=True)


if __name__ == '__main__':
    main()
