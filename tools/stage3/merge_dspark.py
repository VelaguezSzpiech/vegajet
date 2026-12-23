"""MTP-only selection/layout extension for the adjacent v2 shard merger."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
V2 = Path(__file__).resolve().parent
import ds41_decoder_v2 as v
from ds41_decoder_v2 import require


def selected(policy):
    require(not (policy.head_rank or policy.head_delta or policy.gate_bias), 'MTP-only policy')
    out = {'mtp.0.main_proj.weight':'AB', 'mtp.0.main_norm.weight':'D',
           'mtp.2.norm.weight':'D', 'mtp.2.confidence_head.proj.weight':'AB'}
    for i in range(3):
        for n in ('attn.wq_a','attn.wo_b','ffn.shared_experts.w1','ffn.shared_experts.w2','ffn.shared_experts.w3',
                  'attn_norm','ffn_norm','attn.q_norm','attn.kv_norm'):
            out[f'mtp.{i}.{n}.weight'] = 'D' if n.endswith('norm') else 'AB'
    return out


class Source(v.Source):
    # REAP can change backbone dimensions unrelated to the draft schema.
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.index = json.loads((self.path/v.INDEX).read_text())['weight_map']
        require(all(Path(f).name == f and f.endswith('.safetensors') for f in self.index.values()), 'unsafe shard')
        cfg = json.loads((self.path/'config.json').read_text())
        self.c = c = SimpleNamespace(**cfg['text_config'])
        q = cfg['quantization_config']
        require(q['weight_block_size']==[32,32] and q['scale_fmt']=='ue8m0' and q['quant_method']=='fp8'
                and c.dspark_target_layer_ids==[37,38,39] and c.dspark_block_size==5
                and c.dspark_num_experts_per_tok==3 and c.scoring_func=='sqrtsoftplus'
                and c.norm_topk_prob and c.routed_scaling_factor==1.5 and c.swiglu_limit==10
                and c.rms_norm_eps==1e-20 and c.rope_theta==10000, 'unsupported DSpark configuration')


def verify(src, policy):
    keys = selected(policy)
    files = {src.index[k] for k in keys}
    files.update(src.index[k[:-6]+'scale'] for k in keys if k[:-6]+'scale' in src.index)
    layout = {}
    for file in files:
        path = src.path/file
        with path.open('rb') as f:
            size = int.from_bytes(f.read(8),'little')
            require(0 < size < 100_000_000, 'header size')
            header = json.loads(f.read(size))
        header.pop('__metadata__', None)
        require(header.keys()=={k for k,s in src.index.items() if s==file}, 'index/header mismatch')
        cursor = 0
        for k,t in sorted(header.items(), key=lambda p:p[1]['data_offsets']):
            lo,hi = t['data_offsets']
            shape = tuple(t['shape'])
            require(lo==cursor and hi-lo==math.prod(shape)*engine.WIDTH[t['dtype']], k)
            layout[k] = t['dtype'],shape,8+size+lo,hi-lo
            cursor = hi
        require(path.stat().st_size==8+size+cursor, 'shard size')
    for k,kind in keys.items():
        dtype,shape = layout[k][:2]
        if kind=='D' or 'confidence_head' in k:
            require(dtype=='BF16' and len(shape)==(1 if kind=='D' else 2), k)
        else:
            require(dtype=='F8_E4M3' and len(shape)==2 and not any(n%32 for n in shape)
                    and layout[k[:-6]+'scale'][:2]==('F8_E8M0',tuple(n//32 for n in shape)),k)
    return layout


# Private module instance: keep upstream v2 and its strict backbone allowlist untouched.
spec = importlib.util.spec_from_file_location('_mtp_v2', V2/'merge_kllora_v2.py')
engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine)
engine.Source, engine.selected, engine.verify = Source, selected, verify

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('base','adapter','out'):
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    print(engine.merge(a.base,a.adapter,a.out))
