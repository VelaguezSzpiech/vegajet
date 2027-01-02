// SPDX-License-Identifier: AGPL-3.0-only
// Fixed, public input only. These helpers never accept or save user prompts.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <openssl/evp.h>

namespace vegajet::q4::synthetic {
inline bool context_ok(uint32_t n) { return n == 1024 || n == 4096 || n == 32768; }

// Pinned from the catalog GGUF tokenizer + ChatPrompt(high), little-endian IDs.
inline const char* reference_digest(uint32_t n) {
    switch (n) {
    case 1024:  return "ea3b529d4702ddc78a98e582136125a8dbf7a14b33cfa5459431e15cbcf0bcf3";
    case 4096:  return "aee75594b664f871f774f09f0fa47534342278a13d1612568430d769f781469f";
    case 32768: return "319a6969442718be7cf76434f454ae219ca0a4fc59e01b966cf8ef0cc1594a44";
    default:    return "";
    }
}

inline std::string fixture(uint32_t blocks, uint32_t pads) {
    std::string s = "Review this synthetic worker log:";
    for (uint32_t i = 0; i < blocks; ++i) s += " A scheduler assigned the next job, checked its budget, and recorded the elapsed time.";
    for (uint32_t i = 0; i < pads; ++i) s += " note";
    return s + "\nExplain a fair policy for distributing work across agents. Give detailed examples.";
}

template<class Render>
std::vector<int32_t> fixed_prompt(uint32_t n, Render render) {
    if (!context_ok(n)) throw std::invalid_argument("unsupported fixed trial length");
    const auto a = render(fixture(1,1)).size(), b = render(fixture(2,1)).size(), c = render(fixture(1,2)).size();
    if (b <= a || c != a + 1 || n < a) throw std::runtime_error("incompatible reference tokenizer/template");
    auto out = render(fixture(1 + (n-a)/(b-a), 1 + (n-a)%(b-a)));
    if (out.size() != n) throw std::runtime_error("fixed fixture does not tokenize to the required length");
    return out;
}

// Portable exact-input/output parity gate; no generated text or tokens leave memory.
template<class Sequence> std::string digest(const Sequence& ids) {
    std::vector<uint8_t> bytes;
    bytes.reserve(ids.size()*4u);
    for (const auto id : ids) for (unsigned j = 0; j < 4; ++j) bytes.push_back(uint8_t(uint32_t(id) >> (j*8u)));
    std::array<unsigned char, EVP_MAX_MD_SIZE> d{}; unsigned int n = 0;
    if (EVP_Digest(bytes.data(), bytes.size(), d.data(), &n, EVP_sha256(), nullptr) != 1 || n != 32)
        throw std::runtime_error("digest unavailable");
    static constexpr char hex[] = "0123456789abcdef";
    std::string out; out.reserve(64);
    for (unsigned i = 0; i < n; ++i) { out += hex[d[i] >> 4u]; out += hex[d[i] & 15u]; }
    return out;
}

struct Result { double prefill_ms, decode_ms, wall_ms; std::string output_sha; };

template<class Prefill, class Decode, class End, class Millis>
Result sample(const std::vector<int32_t>& ids, Prefill prefill, Decode decode, End end, Millis ms) {
    if (!context_ok(ids.size())) throw std::invalid_argument("unsupported trial length");
    std::array<int32_t, 48> generated{};
    const auto start = ms();
    generated[0] = prefill(ids); // includes the first generated token
    const auto first = ms();
    for (unsigned i = 1; i < generated.size(); ++i) {
        if (end(generated[i-1])) throw std::runtime_error("fixed fixture ended before 48 tokens");
        generated[i] = decode(uint32_t(ids.size()) + i - 1u, generated[i-1]);
    }
    const auto done = ms();
    if (!(done > first && first > start)) throw std::runtime_error("nonpositive phase duration");
    return {first-start, done-first, done-start, digest(generated)};
}
} // namespace vegajet::q4::synthetic
