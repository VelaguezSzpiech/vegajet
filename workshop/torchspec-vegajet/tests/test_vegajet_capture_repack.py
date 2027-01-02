"""CPU-only tests for VegaJet capture parsers/converters and binary repackers."""

from __future__ import annotations

import importlib.util
import json
import struct
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from torchspec.offline.dataset import OfflineDataset
from torchspec.vegajet.capture import (
    convert_dumps_to_offline_dataset,
    create_synthetic_offline_dataset,
    extract_topk_logits,
    generate_english_corpus,
    read_ds41_npz,
    read_vjhs,
    read_vjlg,
)
from torchspec.vegajet.repack import (
    export_remote_bundle,
    import_remote_checkpoint,
    pack_q8_0_matrix,
    repack_ds41_dspark_overlay,
    repack_hy41_dfly21_q8,
    unpack_q8_0_matrix,
    verify_ds41_dspark_overlay,
    verify_hy41_dfly21_q8,
)


def _ref_pack(m: np.ndarray) -> np.ndarray:
    b = m.reshape(-1, 32)
    s = (np.abs(b).max(1) / np.float32(127)).astype(np.float16)
    f = s.astype(np.float32)
    inv = np.where(f == 0, 0, 1 / np.where(f == 0, 1, f))
    q = np.clip(np.round(b * inv[:, None]), -127, 127).astype(np.int8)
    out = np.empty((len(b), 34), np.uint8)
    out[:, :2] = s.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out


def _load_external_q8_pack():
    path = Path("/srv/dev/projects/hy41-flash/prod/src/tools/hy41_dfly_q8.py")
    if not path.is_file():
        return _ref_pack
    spec = importlib.util.spec_from_file_location("_hy41_dfly_q8_ref", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.pack


def _write_vjhs(path: Path, ids: np.ndarray, hidden: np.ndarray, dtype: str = "<f4") -> None:
    hidden_out = np.asarray(hidden, dtype=dtype)
    header = struct.pack(
        "<4s4I",
        b"VJHS",
        1,
        int(ids.shape[0]),
        int(hidden_out.shape[1]),
        int(hidden_out.shape[2]),
    )
    path.write_bytes(
        header
        + np.asarray(ids, dtype="<i4").tobytes()
        + hidden_out.tobytes()
    )


def _write_vjlg(path: Path, logits: np.ndarray) -> None:
    arr = np.ascontiguousarray(logits, dtype="<f4")
    header = struct.pack("<4s3I", b"VJLG", 1, int(arr.shape[0]), int(arr.shape[1]))
    path.write_bytes(header + arr.tobytes())


def _read_st_header(path: Path):
    raw = path.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    base = 8 + header_len
    return header, base, raw


def test_capture_binary_parsers_and_offline_dataset_conversion(tmp_path: Path):
    ids = np.array([11, 12, 13, 14, 15], dtype=np.int32)
    n_tokens, n_states, dim = len(ids), 40, 4
    rng = np.random.default_rng(7)
    states = rng.standard_normal((n_tokens, n_states, dim)).astype(np.float32)

    vjhs_path = tmp_path / "sample.vjhs"
    _write_vjhs(vjhs_path, ids, states)
    vjhs = read_vjhs(vjhs_path)
    assert vjhs["n_tokens"] == n_tokens
    assert vjhs["n_states"] == n_states
    assert vjhs["hidden_size"] == dim
    np.testing.assert_array_equal(vjhs["tokens"], ids)
    np.testing.assert_array_equal(vjhs["hidden_states"], states)

    # FP16 payload inference is supported as well.
    vjhs_f16 = tmp_path / "sample16.vjhs"
    _write_vjhs(vjhs_f16, ids, states, dtype="<f2")
    rec16 = read_vjhs(vjhs_f16)
    assert rec16["hidden_states"].dtype == np.float16
    np.testing.assert_array_equal(
        rec16["hidden_states"], states.astype(np.float16)
    )

    # ds41-dump-hidden/1 npz (with the real writer's leading singleton axes and
    # an optional decode-step array).
    npz_path = tmp_path / "sample.npz"
    h37 = rng.standard_normal((n_tokens, dim)).astype(np.float32)
    h38 = rng.standard_normal((n_tokens, dim)).astype(np.float32)
    h37_decode = rng.standard_normal((1, 1, dim, n_tokens)).astype(np.float32)
    np.savez(
        npz_path,
        tokens=ids,
        h_layer_37=h37.reshape(1, n_tokens, dim),
        h_layer_38=h38.reshape(1, n_tokens, dim),
        h_layer_37_decode0=h37_decode,
    )
    npz = read_ds41_npz(npz_path)
    assert npz["n_tokens"] == n_tokens
    assert set(npz["layers"]) == {37, 38}
    np.testing.assert_array_equal(npz["layers"][37], h37)
    np.testing.assert_array_equal(npz["layers"][38], h38)
    np.testing.assert_array_equal(npz["decode_layers"][(37, 0)], h37_decode)
    assert npz["hidden_size"] == dim

    # VJLG v1 round trip.
    logits = rng.standard_normal((n_tokens, 8)).astype(np.float32)
    vjlg_path = tmp_path / "sample.vjlg"
    _write_vjlg(vjlg_path, logits)
    parsed_logits = read_vjlg(vjlg_path)
    assert parsed_logits.shape == (n_tokens, 8)
    assert parsed_logits.dtype == torch.float32
    torch.testing.assert_close(parsed_logits, torch.from_numpy(logits), atol=0.0, rtol=0.0)
    topk_i, topk_v = extract_topk_logits(parsed_logits, k=4)
    assert topk_i.shape == (n_tokens, 4)
    assert topk_v.shape == (n_tokens, 4)
    assert topk_i.dtype == torch.int32
    expected_values, expected_indices = torch.topk(parsed_logits, 4, dim=-1)
    assert torch.equal(topk_i, expected_indices.to(torch.int32))
    torch.testing.assert_close(topk_v, expected_values, atol=0.0, rtol=0.0)

    out_dir = tmp_path / "dataset"
    dataset = convert_dumps_to_offline_dataset(
        [vjhs_path, npz_path],
        out_dir,
        aux_layer_ids=[37, 38],
        target_model_path="$AI_MODELS/target",
        eval_fraction=0.5,
        vjlg_paths=[vjlg_path, None],
        topk=4,
        overwrite=True,
    )
    assert dataset.count("train") == 1
    assert dataset.count("eval") == 1
    assert dataset.metadata["capture"]["aux_hidden_states_layers"] == [37, 38]
    assert dataset.metadata["capture"]["target_model_path"] == "$AI_MODELS/target"
    assert dataset.metadata["capture"]["engine"]["type"] == "vegajet"

    reloaded = OfflineDataset(out_dir)
    assert reloaded.count("train") + reloaded.count("eval") == 2
    rows = reloaded.rows("train") + reloaded.rows("eval")
    for row in rows:
        record = reloaded.load(row)
        assert record["input_ids"].dtype == torch.int64
        assert tuple(record["input_ids"].shape) == (n_tokens,)
        assert record["hidden_states"].dtype == torch.bfloat16
        assert tuple(record["hidden_states"].shape) == (n_tokens, 2 * dim)
        assert record["last_hidden_states"].dtype == torch.bfloat16
        assert tuple(record["last_hidden_states"].shape) == (n_tokens, dim)
        if record["metadata"]["capture_format"] == "vjhs":
            # The VJHS dump selects state L+1 for layer L; layer 38 => state 39.
            expected_hidden = torch.from_numpy(
                np.concatenate([states[:, 38, :], states[:, 39, :]], axis=-1)
            ).to(torch.bfloat16)
            assert torch.equal(record["hidden_states"], expected_hidden)
            assert torch.equal(
                record["last_hidden_states"],
                torch.from_numpy(states[:, 39, :]).to(torch.bfloat16),
            )
            assert "target" in record
            assert tuple(record["target"]["topk_indices"].shape) == (n_tokens, 4)
            assert tuple(record["target"]["topk_values"].shape) == (n_tokens, 4)
        else:
            np.testing.assert_allclose(
                record["hidden_states"].float().numpy(),
                np.concatenate([h37, h38], axis=-1),
                rtol=0.01,
                atol=0.02,
            )


def test_pack_q8_0_matrix_bit_exact_with_hy41_reference():
    reference_pack = _load_external_q8_pack()
    rng = np.random.default_rng(123)
    matrices = [
        rng.standard_normal((8, 64)).astype(np.float32),
        rng.standard_normal((3, 32)).astype(np.float32),
        rng.standard_normal((16, 128)).astype(np.float32) * 0.01,
    ]
    # Include a zero row to exercise the zero-scale branch.
    matrices[1][1, :] = 0.0
    for matrix in matrices:
        packed = pack_q8_0_matrix(matrix)
        ref = reference_pack(matrix)
        assert packed.dtype == np.uint8
        assert packed.shape == ref.shape == (matrix.size // 32, 34)
        assert packed.tobytes() == ref.tobytes()
        unpacked = unpack_q8_0_matrix(packed, *matrix.shape)
        ref_unpacked = ref.reshape(matrix.shape[0], -1, 34)
        scales = ref_unpacked[:, :, :2].copy().view(np.float16).astype(np.float32)
        ints = ref_unpacked[:, :, 2:].copy().view(np.int8)
        expected = (ints * scales).astype(np.float32).reshape(matrix.shape)
        np.testing.assert_array_equal(unpacked, expected)
        assert unpacked.dtype == np.float32

    with pytest.raises(ValueError):
        pack_q8_0_matrix(np.zeros((4, 31), dtype=np.float32))


def test_repack_hy41_dfly21_q8_contract_and_metadata(tmp_path: Path):
    torch.manual_seed(17)
    src_tensors = {
        "model.dfly_layers.0.attn.q_proj.weight": torch.randn(8, 64, dtype=torch.bfloat16),
        "model.dfly_layers.0.mlp.down_proj.weight": torch.randn(4, 48, dtype=torch.bfloat16),
        "model.dfly_layers.0.input_layernorm.weight": torch.randn(64, dtype=torch.bfloat16),
        "model.dfly_layers.0.mlp.gate_proj.weight": torch.randn(16, 32, dtype=torch.bfloat16),
        "confidence_head.proj.weight": torch.randn(1, 64, dtype=torch.bfloat16),
        "logit_correction.out_proj.weight": torch.randn(16, 32, dtype=torch.bfloat16),
        "slot_scale": torch.randn(8, dtype=torch.float32),
    }
    src = tmp_path / "src.safetensors"
    dst = tmp_path / "dst-q8.safetensors"
    dst_bf16 = tmp_path / "dst-bf16.safetensors"
    save_file(src_tensors, str(src), metadata={"format": "pt", "producer": "unit-test"})

    repack_hy41_dfly21_q8(src, dst, dst_bf16_safetensors=dst_bf16)
    assert dst_bf16.read_bytes() == src.read_bytes()

    header, base, raw = _read_st_header(dst)
    assert header["__metadata__"]["format"] == "pt"
    assert header["__metadata__"]["producer"] == "unit-test"
    assert (
        header["__metadata__"]["quant"]
        == "Q8_0 (FP16 scale + 32 int8) for every U8 matrix, rest BF16"
    )
    assert verify_hy41_dfly21_q8(dst) is True

    q_keys = {
        "model.dfly_layers.0.attn.q_proj.weight",
        "model.dfly_layers.0.mlp.gate_proj.weight",
    }
    for name, value in src_tensors.items():
        spec = header[name]
        expected_size = (
            value.shape[0] * (value.shape[1] // 32) * 34
            if name in q_keys
            else value.numel() * value.element_size()
        )
        assert spec["data_offsets"][1] - spec["data_offsets"][0] == expected_size
        payload = raw[base + spec["data_offsets"][0] : base + spec["data_offsets"][1]]
        if name in q_keys:
            assert spec["dtype"] == "U8"
            assert spec["shape"] == [value.shape[0], value.shape[1] // 32 * 34]
            expected_payload = pack_q8_0_matrix(value.float().numpy()).tobytes()
        else:
            assert spec["dtype"] == ("F32" if name == "slot_scale" else "BF16")
            assert spec["shape"] == list(value.shape)
            expected_payload = value.contiguous().view(torch.uint8).numpy().tobytes()
        assert payload == expected_payload

    loaded = load_file(str(dst), device="cpu")
    assert loaded["model.dfly_layers.0.attn.q_proj.weight"].dtype == torch.uint8
    assert loaded["confidence_head.proj.weight"].dtype == torch.bfloat16


def test_repack_ds41_dspark_overlay_23_planes_and_verify(tmp_path: Path):
    torch.manual_seed(23)
    projections = {
        "mtp.0.main_proj.weight": torch.zeros((5120, 15360), dtype=torch.bfloat16),
        "mtp.0.attn.wq_a.weight": torch.randn((1280, 5120), dtype=torch.bfloat16),
        "mtp.1.attn.wq_a.weight": torch.zeros((1280, 5120), dtype=torch.bfloat16),
        "mtp.2.attn.wq_a.weight": torch.zeros((1280, 5120), dtype=torch.bfloat16),
    }
    source = dict(projections)
    source.update(
        {
            "mtp.0.main_norm.weight": torch.randn(5120, dtype=torch.bfloat16),
            "mtp.2.norm.weight": torch.randn(5120, dtype=torch.bfloat16),
            "mtp.2.confidence_head.proj.weight": torch.randn((1, 5376), dtype=torch.bfloat16),
        }
    )
    for i in range(3):
        source[f"mtp.{i}.attn_norm.weight"] = torch.randn(5120, dtype=torch.bfloat16)
        source[f"mtp.{i}.ffn_norm.weight"] = torch.randn(5120, dtype=torch.bfloat16)
        source[f"mtp.{i}.attn.q_norm.weight"] = torch.randn(1280, dtype=torch.bfloat16)
        source[f"mtp.{i}.attn.kv_norm.weight"] = torch.randn(512, dtype=torch.bfloat16)

    src = tmp_path / "ds41-src.safetensors"
    dst = tmp_path / "ds41-overlay.safetensors"
    save_file(source, str(src), metadata={"format": "pt"})
    result = repack_ds41_dspark_overlay(src, dst)
    assert result["planes"] == 23
    assert verify_ds41_dspark_overlay(dst) is True

    header, base, raw = _read_st_header(dst)
    names = {k for k in header if k != "__metadata__"}
    assert len(names) == 23
    assert "__metadata__" not in header
    assert header["mtp.0.main_proj.weight"]["dtype"] == "F8_E4M3"
    assert header["mtp.0.main_proj.weight"]["shape"] == [5120, 15360]
    assert header["mtp.0.main_proj.scale"]["dtype"] == "F8_E8M0"
    assert header["mtp.0.main_proj.scale"]["shape"] == [160, 480]
    assert header["mtp.2.confidence_head.proj.weight"]["dtype"] == "BF16"
    assert header["mtp.2.confidence_head.proj.weight"]["shape"] == [1, 5376]

    # Check exact quantization on a real (non-zero) projection.
    from torchspec.models.ops.mx import decode_mx, encode_mx

    spec_w = header["mtp.0.attn.wq_a.weight"]
    spec_s = header["mtp.0.attn.wq_a.scale"]
    codes_raw = raw[
        base + spec_w["data_offsets"][0] : base + spec_w["data_offsets"][1]
    ]
    scales_raw = raw[
        base + spec_s["data_offsets"][0] : base + spec_s["data_offsets"][1]
    ]
    weight = source["mtp.0.attn.wq_a.weight"].float()
    ref_codes, ref_scales = encode_mx(weight, "deepseek_fp8", scale_policy="ceil_pow2")
    assert codes_raw == ref_codes.numpy().tobytes()
    assert scales_raw == ref_scales.numpy().tobytes()
    out_codes = torch.from_numpy(np.frombuffer(codes_raw, np.uint8).copy()).reshape(1280, 5120)
    out_scales = torch.from_numpy(np.frombuffer(scales_raw, np.uint8).copy()).reshape(40, 160)
    assert torch.equal(
        decode_mx(out_codes, out_scales, "deepseek_fp8"),
        decode_mx(ref_codes, ref_scales, "deepseek_fp8"),
    )

    # A bad overlay must be rejected.
    bad = tmp_path / "bad.safetensors"
    save_file({"mtp.0.main_norm.weight": torch.zeros(5120, dtype=torch.bfloat16)}, str(bad))
    with pytest.raises(ValueError):
        verify_ds41_dspark_overlay(bad)


def test_generate_english_corpus_200_valid_four_domains(tmp_path: Path):
    out = tmp_path / "english.jsonl"
    written = generate_english_corpus(out, num_samples=200, seed=42)
    assert written == 200
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 200

    domains = {"coding", "tool", "reasoning", "prose"}
    counts = {name: 0 for name in domains}
    ids = set()
    for line in lines:
        row = json.loads(line)
        assert row["language"] == "en"
        assert row["domain"] in domains
        counts[row["domain"]] += 1
        assert row["split"] in ("train", "eval")
        assert row["id"] not in ids
        ids.add(row["id"])
        messages = row["messages"]
        assert [m["role"] for m in messages] == ["user", "assistant"]
        assert len(messages[0]["content"]) >= 20
        assert len(messages[1]["content"]) >= 160
        # generated English corpus is plain ASCII English text
        assert all(ord(ch) < 128 for ch in messages[0]["content"] + messages[1]["content"])
    assert counts == {name: 50 for name in domains}


def test_export_remote_bundle_contains_dataset_and_config(tmp_path: Path):
    dataset_dir = tmp_path / "dataset"
    create_synthetic_offline_dataset(
        dataset_dir,
        num_train=2,
        num_eval=1,
        seq_len=16,
        num_aux_layers=2,
        hidden_size=16,
        vocab_size=64,
        overwrite=True,
        seed=5,
    )
    config = {
        "algorithm": "dspark",
        "offline_data_path": "/remote/dataset",
        "language": "en",
        "seed": 42,
    }
    config_path = tmp_path / "train_config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    bundle = tmp_path / "remote-bundle.tar.gz"

    export_remote_bundle(dataset_dir, config_path, bundle)
    assert bundle.is_file()
    with tarfile.open(bundle, "r:gz") as archive:
        names = archive.getnames()
        assert "dataset.json" in names
        assert "manifest.jsonl" in names
        assert "train_config.json" in names
        assert any(name.startswith("samples/") and name.endswith(".pt") for name in names)
        assert all(not name.startswith("/") and ".." not in Path(name).parts for name in names)
        exported_config = json.loads(
            archive.extractfile("train_config.json").read().decode("utf-8")
        )
        assert exported_config == config

    restored = tmp_path / "restored"
    returned = import_remote_checkpoint(bundle, restored)
    assert returned == restored
    reloaded = OfflineDataset(restored)
    assert reloaded.count("train") == 2
    assert reloaded.count("eval") == 1
    assert json.loads((restored / "train_config.json").read_text()) == config
    sample = reloaded.load(reloaded.rows("train")[0])
    assert tuple(sample["input_ids"].shape) == (16,)
    assert tuple(sample["hidden_states"].shape) == (16, 2 * 16)
