# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic only: exercise native five-layer DFly, loss, optimizer and Q8 STE on CPU."""
import torch
from torchspec.vegajet.trainer import TrainConfig, VegaJetOfflineTrainer
from torchspec.models.ops.anchors import sample_anchor_positions
from export import TEST

assert not torch.version.cuda and not torch.version.hip
cfg = TrainConfig.from_preset('hy41_dfly21_english', device='cpu', dtype='float32',
    offline_data_path='replay', num_anchors=1, max_steps=2, grad_accum=1,
    draft_config_dict=dict(hidden_size=64, vocab_size=128, mask_token_id=127,
                           num_attention_heads=1, intermediate_size=96, q_lora_rank=32,
                           qk_nope_head_dim=32, v_head_dim=32, logit_correction_rank=32))
assert cfg.algorithm=='dfly21' and cfg.qat_scheme=='q8_0' and cfg.block_size==7
trainer = VegaJetOfflineTrainer(cfg)
info = trainer.setup()
print(TEST,info,flush=True)
assert info['device']=='cpu' and any(getattr(m,'qat_enabled',False) for m in trainer.draft_model.modules())
embedding = trainer.draft_model.embed_tokens.weight
assert not embedding.requires_grad and not trainer.lm_head_weight.requires_grad
for split in ('train','eval'):
    row, = trainer.dataset.rows(split)
    assert row['data_id'].startswith(TEST)
    sample = trainer._prepare_sample(trainer.dataset.load(row))
    planes = sample['hidden_states_list']
    assert len(planes)==5 and all(x.shape==(1,16,576) for x in planes)
    assert sample['last_hidden_states'].shape==(1,16,3072)
    # Only the test twin is narrower; the native context caches are passed intact.
    sample['last_hidden_states'] = sample['last_hidden_states'][...,:64]
    anchors, keep = sample_anchor_positions(16,sample['loss_mask'],1,7,torch.device('cpu'),deterministic=True)
    a = anchors.item()
    assert keep.item() and 5<=a<=8
    trainer.wrapper.eval()  # deterministic anchors, gradients still enabled
    seen = []
    def fusion(module,args):
        seen.append(args[1].detach().clone())
    handle = trainer.draft_model.mtp_fusion.register_forward_pre_hook(fusion)
    prev = trainer.draft_model.logit_correction.register_forward_pre_hook(fusion)
    loss,_,_,_,counts,_,_ = trainer._forward_sample(sample)
    handle.remove()
    prev.remove()
    assert torch.equal(seen[0],sample['last_hidden_states'][:,a-1])
    assert torch.equal(seen[1],embedding[sample['input_ids'][:,a:a+7]])
    assert counts.tolist()==[1]*7 and torch.isfinite(loss)
    if split=='train':
        trainer.optimizer.zero_grad()
        loss.backward()
        assert embedding.grad is None
        weight = trainer.draft_model.layers[0].self_attn.q_a_proj.weight
        assert torch.isfinite(weight.grad).all() and weight.grad.abs().max()>0
        before = weight.detach().clone()
        trainer.optimizer.step()
        assert not torch.equal(before,weight) and torch.isfinite(weight).all()
    else:
        # The anchor and future context must be invisible to this block.
        for plane in planes:
            plane[:,a:,:] = 0
        assert torch.equal(loss,trainer._forward_sample(sample)[0])
    print(TEST,split,f'DFly Q8_0, anchor={a}, h={a-1}, labels={a+1}..{a+7}, counts',counts.tolist())
