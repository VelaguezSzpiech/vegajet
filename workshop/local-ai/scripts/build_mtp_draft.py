#!/usr/bin/env python3
"""Build a llama.cpp-loadable qwen4exp MTP draft from the Unsloth MTP-only head.

Why: this build's qwen4exp loader marks token_embd as always-required
(src/models/qwen4exp.cpp: `tok_embd = create_tensor(..., 0)`), while the Unsloth head is
MTP-only and carries no trunk tensors. We copy the head's metadata + 32 tensors and add the
target model's token_embd.weight (which also supplies the tied output matrix).

Usage: build_mtp_draft.py <mtp-head.gguf> <main-shard1.gguf> <out.gguf>
"""
import sys
sys.path.insert(0, "$HOME/src/llama.cpp/gguf-py")  # local checkout carries gguf-py

import numpy as np
from gguf import GGUFReader, GGUFValueType, GGUFWriter
from gguf.quants import GGML_QUANT_SIZES


def add_raw(writer, t, name=None):
    ne = tuple(int(x) for x in t.shape)  # ggml order: ne[0] is the row dimension
    block, type_size = GGML_QUANT_SIZES[t.tensor_type]
    if ne[0] % block:
        raise SystemExit(f"{t.name}: ne0 {ne[0]} not a multiple of {t.tensor_type.name} block {block}")
    row_bytes = ne[0] // block * type_size
    np_shape = ne[::-1]              # writer stores numpy row-major order
    byte_shape = (*np_shape[:-1], row_bytes)
    writer.add_tensor(
        name or t.name,
        np.frombuffer(t.data, dtype=np.uint8),
        raw_shape=byte_shape,
        raw_dtype=t.tensor_type,
    )


def main() -> int:
    head_path, main_path, out_path = sys.argv[1:4]
    head = GGUFReader(head_path)
    main_ = GGUFReader(main_path)

    arch = head.fields["general.architecture"].contents()
    writer = GGUFWriter(out_path, arch, use_temp_file=True, split_max_size=0)

    copied = 0
    for key, field in head.fields.items():
        if key == "general.architecture":
            continue
        vtype = field.types[0]
        sub = field.types[1] if vtype == GGUFValueType.ARRAY else None
        writer.add_key_value(key, field.contents(), vtype, sub)
        copied += 1
    print(f"copied {copied} metadata keys from head")

    # token_embd is provided by the trunk; Flash-Next is untied, so output.weight is needed too
    wanted = {"token_embd.weight": None, "output.weight": None}
    for t in main_.tensors:
        if t.name in wanted:
            wanted[t.name] = t
    missing = [k for k, v in wanted.items() if v is None]
    if missing:
        raise SystemExit(f"missing trunk tensors: {missing}")

    for t in head.tensors:
        add_raw(writer, t)
    print(f"added {len(head.tensors)} MTP tensors")

    for name, t in wanted.items():
        add_raw(writer, t, name=name)
        print(f"added {name} {t.tensor_type.name} {list(t.shape)}")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
