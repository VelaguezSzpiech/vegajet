"""CPU unit tests for VegaJet draft models: HY4DFly21, MTPDepth, and DS4.1 DSpark overlay."""
import json
import struct
from pathlib import Path

import torch

from torchspec.training.optimizer import BF16Optimizer
from torchspec.vegajet.models.dfly21 import HY4DFly21Config, HY4DFly21DraftModel, HY4DFly21Model
from torchspec.vegajet.models.ds41_dspark import (
    DS41_OVERLAY_EXPECTED_PLANES,
    verify_ds41_overlay_safetensors,
)
from torchspec.vegajet.models.mtp_draft import MTPDepthConfig, MTPDepthDraftModel, MTPDepthModel
from torchspec.vegajet.qat import QATConfig, apply_qat_hooks


def test_dfly21_exact_91_keys_against_real_hy41_header():
    # Small dimensions with num_hidden_layers=5 so key names match real 91-key safetensors 1:1.
    cfg = HY4DFly21Config(
        hidden_size=64,
        num_hidden_layers=5,
        num_attention_heads=4,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
        intermediate_size=128,
        vocab_size=256,
        block_size=7,
        mask_token_id=1,
        logit_correction_rank=16,
    )
    model = HY4DFly21DraftModel(cfg)
    exported = model.export_vegajet_state_dict()
    assert len(exported) == 91

    real_path = Path("/srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors")
    if real_path.is_file():
        with real_path.open("rb") as fh:
            hlen = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(hlen).decode("utf-8"))
        header.pop("__metadata__", None)
        assert set(exported.keys()) == set(header.keys())

    # Round-trip load_vegajet_state_dict
    missing, unexpected = model.load_vegajet_state_dict(exported)
    assert not missing and not unexpected


def test_dfly21_forward_backward_with_q8_qat_decreases_loss():
    torch.manual_seed(0)
    cfg = HY4DFly21Config(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
        intermediate_size=128,
        vocab_size=128,
        block_size=4,
        mask_token_id=1,
        logit_correction_rank=16,
        num_target_layers=2,
        target_hidden_size=64,
        target_layer_ids=(1, 2),
    )
    draft = HY4DFly21DraftModel(cfg).to(torch.bfloat16)
    draft.freeze_embedding()
    apply_qat_hooks(draft, QATConfig(scheme="q8_0"))
    wrapper = HY4DFly21Model(draft, block_size=4, num_anchors=6)
    opt = BF16Optimizer(draft, lr=5e-3, total_steps=5, warmup_ratio=0.0, decay_style="linear")

    ids = torch.randint(2, 128, (1, 24))
    hs = [torch.randn(1, 24, 64, dtype=torch.bfloat16) for _ in range(2)]
    last_hs = torch.randn(1, 24, 64, dtype=torch.bfloat16)
    mask = torch.ones(1, 24)
    lm_head = torch.randn(128, 64, dtype=torch.bfloat16)

    losses = []
    for _ in range(3):
        opt.zero_grad()
        loss, acc, loss_pp, acc_pp, cnt_pp, comps, terms = wrapper(
            ids, hs, mask, lm_head, last_hidden_states=last_hs
        )
        assert "accept_counts" in comps
        loss.backward()
        gn = opt.step()
        assert torch.isfinite(loss) and torch.isfinite(gn)
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0]


def test_mtp_depth3_forward_backward_decreases_loss():
    torch.manual_seed(3)
    cfg = MTPDepthConfig(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        depth=3,
        target_hidden_size=64,
    )
    draft = MTPDepthDraftModel(cfg).to(torch.bfloat16)
    draft.freeze_embedding()
    wrapper = MTPDepthModel(draft, depth=3)
    opt = BF16Optimizer(draft, lr=5e-3, total_steps=5, warmup_ratio=0.0, decay_style="linear")

    ids = torch.randint(2, 128, (1, 24))
    hs = [torch.randn(1, 24, 64, dtype=torch.bfloat16)]
    last_hs = torch.randn(1, 24, 64, dtype=torch.bfloat16)
    mask = torch.ones(1, 24)
    lm_head = torch.randn(128, 64, dtype=torch.bfloat16)

    losses = []
    for _ in range(3):
        opt.zero_grad()
        loss, acc, *_ = wrapper(ids, hs, mask, lm_head, last_hidden_states=last_hs)
        loss.backward()
        opt.step()
        assert torch.isfinite(loss)
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0]


def test_ds41_overlay_contract_metadata_check(tmp_path):
    assert len(DS41_OVERLAY_EXPECTED_PLANES) == 23
    # Build a synthetic valid header-only safetensors (0 payload needed? No, check header offsets!)
    header = {}
    off = 0
    for name, (dt, shape) in DS41_OVERLAY_EXPECTED_PLANES.items():
        n = 1
        for d in shape:
            n *= d
        nb = n * (2 if dt == "BF16" else 1)
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + nb]}
        off += nb
    hb = json.dumps(header).encode("utf-8")
    p = tmp_path / "valid_header.safetensors"
    p.write_bytes(struct.pack("<Q", len(hb)) + hb)
    res = verify_ds41_overlay_safetensors(p)
    assert res["ok"], res["errors"]
    assert res["plane_count"] == 23

    # Corrupt one plane dtype -> must fail
    header["mtp.0.main_norm.weight"]["dtype"] = "F32"
    hb2 = json.dumps(header).encode("utf-8")
    p2 = tmp_path / "bad_header.safetensors"
    p2.write_bytes(struct.pack("<Q", len(hb2)) + hb2)
    res2 = verify_ds41_overlay_safetensors(p2)
    assert not res2["ok"]
