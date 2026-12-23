"""Synthetic DS41 checkpoint for selftest."""
import json
from types import SimpleNamespace
import numpy as np
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models
import replay as p


def fixture(base, zero=False):
    """Full 384/6 routing with five common experts and one input-dependent specialist.

    Shared embedding features create a learnable FFN residual. Distinct random
    features choose specialists. The two W2 pins are deliberately never routed.
    """
    torch.manual_seed(1214)
    base.mkdir()
    c = SimpleNamespace(num_hidden_layers=2, vocab_size=2048, hidden_size=64, moe_intermediate_size=64,
        num_attention_heads=2, num_key_value_heads=1, head_dim=32, qk_rope_head_dim=16,
        q_lora_rank=32, o_lora_rank=32, o_groups=2, hidden_act='silu', swiglu_limit=10.,
        rms_norm_eps=1e-20, rope_theta=10000, compress_rope_theta=160000,
        rope_scaling=dict(factor=16, beta_fast=32, beta_slow=1, original_max_position_embeddings=65536),
        n_routed_experts=384, n_shared_experts=1, num_experts_per_tok=6, scoring_func='sqrtsoftplus',
        norm_topk_prob=True, routed_scaling_factor=1.5, sliding_window=8, compress_ratios=[0, 1],
        kv_source_layer_ids=[1], index_topk=512, candidate_topk_blocks=2048, candidate_block_size=8,
        hc_mult=4, hc_sinkhorn_iters=3, hc_eps=1e-6, engram_layer_ids=[0], engram_num_embeddings=[101],
        engram_n_heads=1, engram_head_dim=32, engram_max_ngram_size=2, engram_vocab_size=101,
        engram_compressed_vocab_size=2048, engram_pad_token_id=2)
    cfg = dict(model_type='deepseek_v41', text_config=vars(c), quantization_config=dict(
        quant_method='fp8', expert_dtype='fp4', scale_fmt='ue8m0', weight_block_size=[32, 32]))
    p.atomic(base/'config.json', cfg)
    tok = Tokenizer(models.WordLevel({f'w{i}': i for i in range(c.vocab_size)}, unk_token='w0'))
    tok.save(str(base/'tokenizer.json'))
    index, audit = {}, []
    def shard(name, tensors):
        save_file(tensors, base/name)
        index.update(dict.fromkeys(tensors, name))
    emb = torch.randn(c.vocab_size, 64)
    emb[:, :16] = 1.
    shard('global.safetensors', {'embed.weight': emb.bfloat16()})
    for i in range(2):
        prefix = f'layers.{i}.'
        tensors = {}
        for name, shape in p.schema(c, i).items():
            key = prefix+name
            dtype = p.storage(name)
            if dtype == 'F32':
                val = torch.zeros(shape)
                if name.endswith('_base'):
                    val[:4] = -1.
                    val[4:8] = -3.
                    val[8:] = torch.eye(4).flatten()*4
                elif name == 'ffn.gate.bias':
                    val[:5] = 3.
                    val[-2:] = -20.
                elif name.endswith('_fn'):
                    val.normal_(std=.002)
                elif name.endswith('_scale'):
                    val.fill_(.25)
                tensors[key] = val
            elif dtype == 'BF16':
                val = torch.ones(shape) if 'norm' in name else torch.randn(*shape)*.02
                if name == 'ffn.gate.weight':
                    val[:, :16] = 0
                tensors[key] = val.bfloat16()
            else:
                tensors[key] = torch.randn(*shape).to(p.FP8)
                tensors[key[:-6]+'scale'] = torch.full((shape[0]//32, shape[1]//32), 121, dtype=torch.uint8).view(p.UE)
        if i == 0:
            tensors[prefix+'engram.embed.weight'] = torch.randn(101, 32).to(p.FP8)
            tensors[prefix+'engram.embed.scale'] = torch.full((101, 1), 121, dtype=torch.uint8).view(p.UE)
        for e in range(384):
            for j in (1, 2, 3):
                key = prefix+f'ffn.experts.{e}.w{j}.'
                if j == 2:
                    code = 0 if zero else (2 if e < 5 else (6 if e < 185 else 12))
                    val = torch.full((64, 32), code*17, dtype=torch.uint8)
                    exp = 119
                else:
                    val = torch.zeros(64, 32, dtype=torch.uint8)
                    val[:, :8] = 0x44
                    # Asymmetric nibble pair verifies even/odd column order in the oracle.
                    val[:, 0] = 0x53
                    exp = 121
                tensors[key+'weight'] = val.view(torch.int8)
                tensors[key+'scale'] = torch.full((64, 2), exp, dtype=torch.uint8).view(p.UE)
        shard(f'layer{i}.safetensors', tensors)
        ranked = [dict(id=e, score=max(z, abs(bias)), z=dict(max_abs_bound=z, frobenius_bound=0.,
                  max_exponent=0., gate_bias=bias)) for e, z, bias in [(383, 10., 0.), (382, 8., 0.), (381, 7.99, -13.)]]
        audit.append(dict(layer=i, ranked=ranked))
    p.atomic(base/p.INDEX, dict(weight_map=index))
    p.atomic(base/'pins.json', dict(experts=768, layers=audit))
    np.save(base/'tokens.npy', np.arange(1600, dtype=np.int32))
    (base/'records.jsonl').write_text(''.join(json.dumps(dict(domain=str(i), token_start=i*320, n_tokens=320))+'\n'
                                                for i in range(5)))
