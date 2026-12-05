// SPDX-License-Identifier: AGPL-3.0-only
// flint (Flint Preview), as llama.cpp models/flint.cpp loads it and as the real file stores it: 49 blocks of
// gated GQA with per-head QK norm and attention sinks, 2 leading dense blocks and 47 routed-MoE blocks
// (256 experts, top-6, sigmoid router, 2 shared experts), a sliding window on the layers
// attention.sliding_window_pattern marks, and a per-layer RoPE gate from attention.rope_pattern.
//
// Not registered in models/model_blueprints.cpp (that file is owned by another change). Wire it in with:
//   #include "core/flint_blueprint.hpp"                                  // top of model_blueprints.cpp
//   {"flint", {"flint"}, describe_flint},                               // in blueprints()'s list
#pragma once

#include "core/gguf_reader.hpp"
#include "models/model_blueprints.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::blueprint {

// tokenizer.ggml.pre == "flint": llama.cpp's LLAMA_VOCAB_PRE_TYPE_FLINT splitter (src/llama-vocab.cpp),
// copied verbatim so the host BPE pre-tokenizer and llama.cpp split text the same way.
constexpr uint32_t kFlintPreTokenizerCount = 3;
extern const char* const kFlintPreTokenizer[kFlintPreTokenizerCount];  // in llama.cpp order

// Per-layer RoPE gate: false = the layer builds Q and K without RoPE (llama.cpp llama_hparams::has_rope).
// Derived exactly as llama.cpp derives it: every layer starts with RoPE enabled and flint.attention.rope_pattern
// (one 0/1 entry per layer) clears it; the key is optional and absent means "RoPE on every layer". Description
// has no slot for a second per-layer mask, so it is returned beside the description - the same vector
// describe_flint() validated, empty when the key is absent.
bool flint_no_rope(const GgufFile& f, std::vector<bool>& no_rope, std::string* why);

// Fills dims / mixer / ffn / sliding / tensor map from the GGUF's own keys (no number is hard-coded and a
// structural key the layout needs is an error, never a guess).
bool describe_flint(const GgufFile& f, Description& out, std::string* why);
bool describe_flint(const GgufFile& f, Description& out, std::vector<bool>& no_rope, std::string* why);

}  // namespace vegajet::blueprint
