"""CPU unit tests for ROCm/SDPA attention, MoE fallback, QAT STE, optimizer Expert LR, and #214/#215 fixes."""

import pytest
import torch
import torch.nn as nn

from torchspec.models.dflash import DFlashModel, _create_dflash_mask_mod
from torchspec.models.dflash2 import DFlash2Model
from torchspec.models.draft.dflash import DFlashConfig, DFlashDraftModel
from torchspec.models.draft.dflash2 import DFlash2Config, DFlash2DraftModel
from torchspec.models.draft.dspark import DSparkConfig, DSparkDraftModel, K3DSparkConfig, K3DSparkModel
from torchspec.models.draft.moe import DraftMoE
from torchspec.models.dspark import DSparkModel
from torchspec.models.ops.flex_attention import SDPADFlashBlockMask, sdpa_dflash_attention
from torchspec.training.optimizer import BF16Optimizer
from torchspec.vegajet.qat import (
    QATConfig,
    QATLinear,
    apply_qat_hooks,
    fake_quant_weight,
    remove_qat_hooks,
)


def test_sdpa_dflash_attention_matches_naive_mask():
    torch.manual_seed(0)
    bsz, n_heads, n_kv_heads, head_dim = 2, 4, 2, 16
    ctx_len, block_size, num_anchors = 24, 4, 5
    draft_len = num_anchors * block_size

    q = torch.randn(bsz, n_heads, draft_len, head_dim, requires_grad=True)
    k = torch.randn(bsz, n_kv_heads, ctx_len + draft_len, head_dim, requires_grad=True)
    v = torch.randn(bsz, n_kv_heads, ctx_len + draft_len, head_dim, requires_grad=True)
    anchors = torch.tensor([[4, 8, 12, 16, 0], [3, 9, 15, 0, 0]], dtype=torch.long)
    keep = torch.tensor([[True, True, True, True, False], [True, True, True, False, False]])

    bm = SDPADFlashBlockMask(
        anchor_positions=anchors,
        block_keep_mask=keep,
        ctx_len=ctx_len,
        block_size=block_size,
        is_causal=True,
        sliding_window=10,
        chunk_blocks=2,
    )
    out = sdpa_dflash_attention(q, k, v, bm, enable_gqa=True)
    assert torch.isfinite(out).all()
    # Invalid blocks must be exact zeros.
    assert (out[0, :, 4 * block_size :, :] == 0).all()
    assert (out[1, :, 3 * block_size :, :] == 0).all()

    # Compare against explicit mask_mod reference on valid blocks.
    mask_mod = _create_dflash_mask_mod(
        anchors, keep, ctx_len=ctx_len, block_size=block_size, is_causal=True, sliding_window=10
    )
    full_mask = torch.zeros(bsz, 1, draft_len, ctx_len + draft_len, dtype=torch.bool)
    for b in range(bsz):
        for qi in range(draft_len):
            for kvi in range(ctx_len + draft_len):
                full_mask[b, 0, qi, kvi] = bool(mask_mod(b, 0, qi, kvi))
    # Prevent NaN on empty rows in reference
    empty = ~full_mask.any(dim=-1, keepdim=True)
    safe_mask = full_mask.clone()
    safe_mask[..., 0] = safe_mask[..., 0] | empty.squeeze(-1)
    k_rep = k.repeat_interleave(n_heads // n_kv_heads, dim=1)
    v_rep = v.repeat_interleave(n_heads // n_kv_heads, dim=1)
    ref = torch.nn.functional.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=safe_mask)
    q_keep = keep.repeat_interleave(block_size, dim=1).unsqueeze(1).unsqueeze(-1).float()
    ref = ref * q_keep
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)

    out.sum().backward()
    assert torch.isfinite(q.grad).all()
    assert torch.isfinite(k.grad).all()
    assert torch.isfinite(v.grad).all()


def test_rope_parameters_and_dflash2_gqa_rope_scaling_fixes():
    # Upstream #214 + #215: transformers 5.x rope_parameters & GQA DFlash2 yarn scaling.
    cfg = DFlash2Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=256,
        mask_token_id=1,
        target_num_hidden_layers=8,
        target_layer_ids=[1, 4, 6],
        attention_mode="gqa",
        block_size=4,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=16,
        selector_top_k=8,
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": 1000000.0,
            "factor": 4.0,
            "original_max_position_embeddings": 32768,
        },
    )
    assert cfg.rope_theta == 1000000.0
    model = DFlash2DraftModel(cfg)
    wrapper = DFlash2Model(model, block_size=4, num_anchors=4)
    ids = torch.randint(0, 256, (1, 32))
    hs = [torch.randn(1, 32, 64) for _ in range(3)]
    mask = torch.ones(1, 32)
    lm_head = torch.randn(256, 64)
    loss, acc, *_ = wrapper(ids, hs, mask, lm_head)
    assert torch.isfinite(loss)
    loss.backward()


@pytest.mark.parametrize("scheme", ["q8_0", "fp8_e4m3_e8m0", "mxfp8", "mxfp4", "w4_g32", "vj_q2_dot8"])
def test_qat_ste_schemes_and_hooks(scheme):
    torch.manual_seed(7)
    w = torch.randn(64, 64, requires_grad=True)
    wq = fake_quant_weight(w, scheme)
    assert wq.shape == w.shape
    assert torch.isfinite(wq).all()
    (wq * 2.0).sum().backward()
    # STE passes exact gradient 2.0 through fake quantization.
    torch.testing.assert_close(w.grad, torch.full_like(w, 2.0))

    block = nn.Sequential(nn.Linear(64, 64, bias=False), nn.ReLU(), nn.Linear(64, 32, bias=False))
    orig_keys = set(block.state_dict().keys())
    counts = apply_qat_hooks(block, QATConfig(scheme=scheme))
    assert counts["linear_wrapped"] == 2
    assert isinstance(block[0], QATLinear)
    # Exact state_dict keys preserved!
    assert set(block.state_dict().keys()) == orig_keys
    x = torch.randn(4, 64)
    loss = block(x).pow(2).mean()
    loss.backward()
    assert block[0].weight.grad is not None and torch.isfinite(block[0].weight.grad).all()
    remove_qat_hooks(block)
    assert isinstance(block[0], nn.Linear)


def test_dspark_moe_fallback_expert_lr_and_frozen_router():
    torch.manual_seed(11)
    cfg = DSparkConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=256,
        mask_token_id=1,
        num_target_layers=3,
        target_hidden_size=64,
        target_num_hidden_layers=8,
        target_layer_ids=[1, 4, 6],
        markov_rank=16,
        enable_confidence_head=True,
        enable_moe=True,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        n_shared_experts=1,
    )
    draft = DSparkDraftModel(cfg).to(torch.bfloat16)
    draft.freeze_embedding()
    assert isinstance(draft.layers[0].mlp, DraftMoE)
    apply_qat_hooks(draft, QATConfig(scheme="fp8_e4m3_e8m0", expert_scheme="w4_g32"))

    opt = BF16Optimizer(
        draft,
        lr=1e-3,
        total_steps=10,
        warmup_ratio=0.1,
        decay_style="linear",
        expert_lr_multiplier=10.0,
        freeze_router=True,
    )
    assert len(opt.param_groups) == 2
    assert opt.param_groups[1]["max_lr"] == pytest.approx(1e-2)
    assert not draft.layers[0].mlp.gate.weight.requires_grad

    wrapper = DSparkModel(draft, block_size=4, num_anchors=8, ce_loss_alpha=0.2, l1_loss_alpha=0.8)
    ids = torch.randint(0, 256, (1, 32))
    hs = [torch.randn(1, 32, 64, dtype=torch.bfloat16) for _ in range(3)]
    last_hs = torch.randn(1, 32, 64, dtype=torch.bfloat16)
    mask = torch.ones(1, 32)
    lm_head = torch.randn(256, 64, dtype=torch.bfloat16)

    losses = []
    for _ in range(3):
        opt.zero_grad()
        loss, *_ = wrapper(ids, hs, mask, lm_head, last_hidden_states=last_hs)
        loss.backward()
        gn = opt.step()
        assert torch.isfinite(loss) and torch.isfinite(gn)
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0]
