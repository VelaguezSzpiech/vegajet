"""Tiny CPU-only 10-step simulation of nano_readout.train_readout's exact optimizer/loss/pack/serialize loop."""
import hashlib, math, os, sys
from pathlib import Path

os.environ["VJ_ALLOW_GPU"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.path.insert(0, "/srv/dev/projects/torchspec-nano-offline")

import numpy as np
import torch
torch.set_num_threads(1)

from torchspec.vegajet import nano_readout as nr
from torchspec.vegajet.qat import fake_quant_weight

D = nr.D
S_small = 256
M_small = 16
B_small = 8
N_train = 32
K = nr.K
TMP = Path("/srv/dev-bulk/builds/m5n/fast/agents/s5review/tmp")

rng = np.random.default_rng(502905)
# Realistic magnitudes from audit_data.log: w ~ 0.01, h rms ~ 2.7
w_init = rng.normal(0, 0.015, (S_small, D)).astype(np.float32)
blocks = nr.pack(w_init)
screen = torch.from_numpy(nr.unquant(blocks))
indices = np.sort(rng.choice(S_small, size=M_small, replace=False))
choice = torch.from_numpy(indices).long()
base = torch.from_numpy(nr.unquant(blocks[indices]))
group = base.view(-1, D // 32, 32).abs().amax(2, keepdim=True).div(127)
delta = torch.zeros_like(base, requires_grad=True)

h = rng.normal(0, 2.7 / math.sqrt(D) * math.sqrt(D), (N_train, D)).astype(np.float32)
h = h / np.sqrt((h * h).mean(axis=1, keepdims=True)) * 2.7
# Target top-1 always inside indices so loss should decrease sharply
ids = np.full((N_train, K), -1, dtype=np.int64)
logits = np.zeros((N_train, K), dtype=np.float32)
for i in range(N_train):
    picks = rng.choice(indices, size=8, replace=False)
    ids[i, :8] = picks
    ids[i, 8:16] = rng.choice(S_small, size=8, replace=False)
    logits[i, :16] = np.linspace(20.0, 5.0, 16, dtype=np.float32)
depth = rng.integers(0, 3, size=N_train).astype(np.float32)

def update():
    return base + (delta.view(-1, D // 32, 32) * group).reshape_as(base)

def fwd(sel, tune):
    ht = torch.from_numpy(h[sel])
    idt = torch.from_numpy(ids[sel])
    lgt = torch.from_numpy(logits[sel])
    gold = torch.softmax(lgt.masked_fill(idt < 0, -torch.inf), dim=1)
    ix = idt.clamp(min=0)
    frozen = ht @ screen.T
    if tune:
        active = fake_quant_weight(update(), "q8_0", group_size=32)
        updated = ht @ active.T
        pred = torch.index_copy(frozen, 1, choice, updated)
    else:
        pred = frozen
    lp = torch.log_softmax(pred.float(), dim=1)
    ce = -(gold * lp.gather(1, ix)).sum(1)
    hard = -lp.gather(1, ix[:, :1])[:, 0]
    if tune:
        ce = 0.6 * ce + 0.25 * hard - 0.15 * (torch.softmax(frozen.float(), dim=1) * lp).sum(1)
    wt = torch.pow(0.8, torch.from_numpy(depth[sel]))
    return (wt * ce).sum() / wt.sum()

first = torch.zeros_like(base)
second = torch.zeros_like(base)
losses = []
lr = 0.12
stop = 10
for step in range(1, stop + 1):
    sel = slice(((step - 1) * B_small) % N_train, ((step - 1) * B_small) % N_train + B_small)
    delta.grad = None
    loss = fwd(sel, True) + 0.01 * delta.square().mean()
    loss.backward()
    with torch.no_grad():
        g = delta.grad
        assert torch.isfinite(loss) and torch.isfinite(g).all()
        rate = lr * min(1.0, step / 15) * (0.1 + 0.9 * (1 - step / stop))
        first.mul_(0.9).add_(g, alpha=0.1)
        second.mul_(0.999).addcmul_(g, g, value=0.001)
        delta.addcdiv_(first / (1 - 0.9**step), (second / (1 - 0.999**step)).sqrt().add_(1e-10), value=-rate)
        delta.clamp_(-3.0, 3.0)
        losses.append(float(loss))

cand = nr.pack(update().detach().numpy())
exp = fake_quant_weight(update(), "q8_0", group_size=32).detach().numpy()
assert np.array_equal(nr.unquant(cand), exp)
changed = np.any(cand != blocks[indices], axis=(1, 2))
print(f"10-step CPU simulation: losses[0]={losses[0]:.4f} -> losses[-1]={losses[-1]:.4f} decreased={losses[-1]<losses[0]}")
print(f"delta min={float(delta.min()):.4f} max={float(delta.max()):.4f} changed_rows={int(changed.sum())}/{M_small}")
assert losses[-1] < losses[0] and changed.any()
print("ALL CHECKS PASS")
