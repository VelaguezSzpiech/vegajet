// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "core/server.hpp"
#include "core/bpe_tokenizer.hpp"

namespace vegajet::ds41chat {

// Native DS4.1 text-only chat and DSML. Only template-authored markers are encoded as added tokens.
std::vector<int32_t> tokenize(const bpe::Tokenizer& tok, const serve::GenerateRequest& req, bool thinking);
// Single-worker cache bound to one immutable tokenizer. Reuse complete literal spans only,
// never a partial BPE word or a template marker. No relationship to KV cached_tokens.
class CachedTokenizer {
public:
    explicit CachedTokenizer(const bpe::Tokenizer& tok, size_t budget = 32u << 20) : tok_(tok), budget_(budget) {}
    std::vector<int32_t> tokenize(const serve::GenerateRequest& req, bool thinking);
    size_t reused_tokens() const { return reused_; }

private:
    struct Prompt;
    struct Entry { std::string text; std::vector<int32_t> ids; };
    const bpe::Tokenizer& tok_;
    size_t budget_, reused_ = 0;
    std::vector<Entry> spans_;
};

std::string generation_prefill(const toolcall::ToolRequest& tools);
bool starts_in_reasoning(const toolcall::ToolRequest& tools, bool thinking);

} // namespace vegajet::ds41chat
