// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "core/bpe_tokenizer.hpp"

namespace vegajet::bpe {

// Tokenizer for converted packs that keep their Hugging Face vocabulary as tokenizer.json.
bool load_pack_tokenizer(const std::string& dir, const std::string& arch, Tokenizer& tok, std::string* err);

} // namespace vegajet::bpe
