# SPDX-License-Identifier: AGPL-3.0-only
"""Local headers and native CPU reference, no full checkpoint allocation or training."""
import sys
from pathlib import Path
import numpy as np
import torch
from torchspec.vegajet.models.dfly21 import HY4DFly21Config, HY4DFly21DraftModel, _apply_hy4_rope
from export import LAYERS

assert not torch.version.cuda and not torch.version.hip
sys.path.insert(0,str(Path(sys.argv[1])/'tools'))
import hy41_dfly_ref as ref

cfg = HY4DFly21Config()
assert tuple(cfg.target_layer_ids)==ref.TARGET_LAYERS==LAYERS
assert cfg.mask_token_id==ref.MASK and cfg.hidden_size==ref.D and cfg.block_size==ref.ROWS
with torch.device('meta'):
    draft = HY4DFly21DraftModel(cfg)
keys = {}
for key,value in draft.state_dict().items():
    if key!='embed_tokens.weight':
        keys[key.removeprefix('layers.')] = tuple(value.shape)
weights = ref.Draft(sys.argv[2])
assert len(keys)==91 and keys=={k:v[0] for k,v in weights.info.items()}
target = ref.Target(sys.argv[3])
assert cfg.vocab_size==target.vocab
for token in (0,ref.MASK,target.vocab-1):
    for vector in (target.embed(token),target.output(token,token+1)[0]):
        assert vector.shape==(cfg.hidden_size,) and np.isfinite(vector).all() and np.any(vector)
print('CPU layout only: 91 BF16 draft key shapes; three Q8_0 embedding and BF16 output rows OK')
positions = np.array([0,1,3,511,2047])
x = np.random.default_rng(42).standard_normal((len(positions),64),dtype=np.float32)
expected = ref.rope(x,positions)
actual = _apply_hy4_rope(torch.from_numpy(x),torch.from_numpy(positions)).numpy()
np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-6)
print('Synthetic RoPE: native reference vs TorchSpec halves OK')
