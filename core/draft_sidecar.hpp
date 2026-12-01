// SPDX-License-Identifier: AGPL-3.0-only
// SlimSpec draft-head sidecar: the file format the CPU reference path loads.
//
// The sidecar holds the three F16 operands of a low-rank draft head
//     logits = U (V*r) . ( M (r*f) . silu( W (f*d) . h ) )
// where h is one draft-position hidden state from the target (d wide), V the target
// vocabulary, r the SlimSpec bottleneck and f the small MLP width. Compressing the
// head (not the vocabulary) drops the per-row bytes from V*d*F32 to (f*d + r*f + V*r)*F16;
// for the deployed drafter (d=3072, V~128k, r=256) that is 786 MB -> 12 MB for r=256,
// f=d (see slim_head_sidecar_bytes() / slim_head_full_bytes()).
//
// Byte layout (all little-endian; the file is read whole, no streaming):
//   off 0   : 8-byte magic "VJSLIMH1"
//   off 8   : u32 header length H
//   off 12  : H bytes ASCII header, one "key=value\n" per line, keys are exactly
//             version, dtype, hidden, ffn, rank, vocab, positions, vocab_sha256, tensors
//   off 12+H: w1 f16[f*d], w2 f16[r*f], u f16[v*r], row-major, no padding
// Reader rules: unknown key, duplicate key, missing mandatory key, non-matching
// `tensors` list, wrong payload length, zero dimension or a non-finite value is an
// error (std::invalid_argument). `vocab_sha256` is a tag (64 lowercase hex chars or
// empty) that the caller compares with its tokenizer table; the reader never
// recomputes it because it does not ship the vocabulary.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::draft {

struct SlimHeadSpec {
    uint32_t hidden = 0;      // d: target hidden width
    uint32_t ffn = 0;         // f: head MLP width (d for the identity-init recipe)
    uint32_t rank = 0;        // r: SlimSpec bottleneck
    uint32_t vocab = 0;       // V: logits per draft position
    uint32_t positions = 0;   // k: rows one pass may emit
    std::string vocab_sha256; // optional tag, "" = unset

    bool valid() const;
    // True when a sidecar built for (hidden, vocab) can drive this target; an empty
    // tag in either place makes the comparison permissive.
    bool compatible_with(uint32_t target_hidden, uint32_t target_vocab, const std::string& sha) const;
};

struct Sidecar {
    SlimHeadSpec spec;
    std::vector<float> w1; // f x d
    std::vector<float> w2; // r x f
    std::vector<float> u;  // v x r

    bool valid() const;
};

// Bytes one draft row costs with this head, versus the plain F32 LM head it replaces.
uint64_t slim_head_sidecar_bytes(const SlimHeadSpec&);
uint64_t slim_head_full_bytes(const SlimHeadSpec&);

// IEEE half codec (round to nearest even; inf/NaN preserved; subnormals handled).
uint16_t f32_to_f16(float);
float f16_to_f32(uint16_t);

// Codec used by the tests and by any tool that writes a sidecar.
std::vector<uint8_t> serialize_sidecar(const Sidecar&);
Sidecar parse_sidecar(const std::vector<uint8_t>& bytes);
Sidecar read_sidecar(const std::string& path);
void write_sidecar(const std::string& path, const Sidecar&);

} // namespace vegajet::draft
