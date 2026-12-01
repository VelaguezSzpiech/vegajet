// SPDX-License-Identifier: AGPL-3.0-only
// VJ-303 C303-1/C303-5 CPU checks for the SlimSpec draft head:
//   * the sidecar codec round-trips F16 operands and rejects malformed files;
//   * the IR graph (Linear/SiLU/Linear/Linear/Softmax) computes exactly the C++
//     reference of the same five operators, so the CPU interpreter is a usable oracle;
//   * a hand-set copy head reproduces the fixture target's transition from the last
//     hidden state, with the k positions differing per row;
//   * the deployed geometry really is a large compression of the F32 LM head.
#include "core/draft_sidecar.hpp"
#include "core/slim_head.hpp"
#include "tests/slim_head_fixture.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace vegajet;

namespace {

uint32_t rng_state = 0x9e3779b9u;
float rnd() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return (static_cast<float>(rng_state & 0xffffu) / 65535.f) * 2.f - 1.f;
}

std::vector<uint8_t> make_bytes(const std::string& header, const std::vector<uint8_t>& payload) {
    std::vector<uint8_t> out = {'V', 'J', 'S', 'L', 'I', 'M', 'H', '1'};
    const uint32_t h = static_cast<uint32_t>(header.size());
    for (int i = 0; i < 4; ++i)
        out.push_back(static_cast<uint8_t>((h >> (8 * i)) & 0xffu));
    out.insert(out.end(), header.begin(), header.end());
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

void test_f16_codec() {
    const float exact[] = {0.f,     -0.f,      1.f, -1.f, 0.5f, -0.5f, 8.f, -8.f, 65504.f, 2e-5f, 6.103515625e-05f,
                           1234.5f, -3.140625f};
    for (float f : exact) {
        const uint16_t h = draft::f32_to_f16(f);
        const float back = draft::f16_to_f32(h);
        VJ_CHECK(draft::f32_to_f16(back) == h); // idempotent round trip
        VJ_CHECK(std::fabs(back - f) <= std::fabs(f) * 1e-3f + 1e-7f);
    }
    VJ_CHECK(draft::f32_to_f16(1e9f) == 0x7c00u);  // overflow -> +inf
    VJ_CHECK(draft::f32_to_f16(-1e9f) == 0xfc00u); // overflow -> -inf
    VJ_CHECK(draft::f16_to_f32(0x0001u) > 0.f);    // smallest subnormal
    VJ_CHECK(draft::f16_to_f32(0x3c00u) == 1.f);
    std::printf("  f16:       round trip exact on %zu values, inf/subnormal handled\n",
                sizeof(exact) / sizeof(exact[0]));
}

void test_sidecar_roundtrip() {
    const draft::Sidecar src = vj303::copy_head();
    const std::vector<uint8_t> bytes = draft::serialize_sidecar(src);
    const draft::Sidecar back = draft::parse_sidecar(bytes);
    VJ_CHECK(back.spec.hidden == src.spec.hidden && back.spec.ffn == src.spec.ffn);
    VJ_CHECK(back.spec.rank == src.spec.rank && back.spec.vocab == src.spec.vocab);
    VJ_CHECK(back.spec.positions == src.spec.positions);
    VJ_CHECK(back.w1.size() == src.w1.size() && back.u.size() == src.u.size());
    for (size_t i = 0; i < src.u.size(); ++i)
        VJ_CHECK(back.u[i] == draft::f16_to_f32(draft::f32_to_f16(src.u[i])));
    // Byte accounting: the sidecar is header + 2 bytes per operand element.
    VJ_CHECK(bytes.size() > draft::slim_head_sidecar_bytes(src.spec));
    VJ_CHECK(bytes.size() < draft::slim_head_sidecar_bytes(src.spec) + 512);
    std::printf("  sidecar:   %zu bytes for d=%u r=%u V=%u k=%u\n", bytes.size(), src.spec.hidden, src.spec.rank,
                src.spec.vocab, src.spec.positions);
}

void test_sidecar_rejects_malformed() {
    const draft::Sidecar src = vj303::copy_head();
    const std::vector<uint8_t> good = draft::serialize_sidecar(src);
    auto expect_throw = [](const std::vector<uint8_t>& b, const char* what) {
        bool threw = false;
        try {
            (void)draft::parse_sidecar(b);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        VJ_CHECK(threw);
        (void)what;
    };
    { // bad magic
        std::vector<uint8_t> b = good;
        b[0] = 'X';
        expect_throw(b, "magic");
    }
    { // truncated payload
        std::vector<uint8_t> b(good.begin(), good.end() - 1);
        expect_throw(b, "payload");
    }
    { // unknown header key
        std::string header = "version=1\ndtype=f16\nhidden=16\nffn=16\nrank=16\nvocab=16\npositions=4\n"
                             "vocab_sha256=\ntensors=w1,w2,u\nbogus=7\n";
        expect_throw(make_bytes(header, std::vector<uint8_t>(draft::slim_head_sidecar_bytes(src.spec), 0)), "key");
    }
    { // zero dimension
        std::string header = "version=1\ndtype=f16\nhidden=0\nffn=16\nrank=16\nvocab=16\npositions=4\n"
                             "vocab_sha256=\ntensors=w1,w2,u\n";
        expect_throw(make_bytes(header, {}), "zero");
    }
    { // wrong tensor list
        std::string header = "version=1\ndtype=f16\nhidden=16\nffn=16\nrank=16\nvocab=16\npositions=4\n"
                             "vocab_sha256=\ntensors=u,w1,w2\n";
        expect_throw(make_bytes(header, std::vector<uint8_t>(draft::slim_head_sidecar_bytes(src.spec), 0)), "list");
    }
    std::printf("  sidecar:   rejects magic, truncation, unknown key, zero dim, bad tensor list\n");
}

void test_sidecar_geometry() {
    draft::SlimHeadSpec deployed;
    deployed.hidden = 3072;
    deployed.ffn = 3072;
    deployed.rank = 256;
    deployed.vocab = 131072;
    deployed.positions = 8;
    VJ_CHECK(deployed.valid());
    const uint64_t slim = draft::slim_head_sidecar_bytes(deployed);
    const uint64_t full = draft::slim_head_full_bytes(deployed);
    VJ_CHECK(slim * 10 < full); // documented: 786 MB -> ~88 MB, > 10x smaller
    VJ_CHECK(!deployed.compatible_with(3072, 131072 + 1, ""));
    VJ_CHECK(deployed.compatible_with(3072, 131072, ""));
    draft::SlimHeadSpec tagged = deployed;
    tagged.vocab_sha256 = std::string(64, 'a');
    VJ_CHECK(!tagged.compatible_with(3072, 131072, std::string(64, 'b')));
    VJ_CHECK(tagged.compatible_with(3072, 131072, std::string(64, 'a')));
    std::printf("  geometry:  slim=%llu bytes full=%llu bytes (%.0fx smaller)\n", static_cast<unsigned long long>(slim),
                static_cast<unsigned long long>(full), static_cast<double>(full) / static_cast<double>(slim));
}

void test_graph_matches_reference() {
    draft::Sidecar s = vj303::copy_head();
    // Perturb the operands so the comparison is not a sparse identity.
    for (float& v : s.w1)
        v += 0.05f * rnd();
    for (float& v : s.w2)
        v += 0.05f * rnd();
    for (float& v : s.u)
        v += 0.05f * rnd();
    const draft::SlimHead head(std::move(s));
    const uint32_t rows = 3;
    std::vector<float> hidden(static_cast<size_t>(rows) * vj303::kHidden);
    for (float& v : hidden)
        v = rnd();
    std::vector<float> via_ir, probs, via_ref;
    head.run(hidden.data(), rows, via_ir, probs);
    head.ref_logits(hidden.data(), rows, via_ref);
    VJ_CHECK(via_ir.size() == via_ref.size());
    float max_diff = 0.f;
    for (size_t i = 0; i < via_ir.size(); ++i)
        max_diff = std::max(max_diff, std::fabs(via_ir[i] - via_ref[i]));
    VJ_CHECK(max_diff <= 1e-5f);
    // The graph also emits the softmax; each row sums to 1.
    for (uint32_t r = 0; r < rows; ++r) {
        float sum = 0.f;
        for (uint32_t j = 0; j < vj303::kVocab; ++j)
            sum += probs[static_cast<size_t>(r) * vj303::kVocab + j];
        VJ_CHECK(std::fabs(sum - 1.f) <= 1e-5f);
    }
    std::printf("  graph:     IR graph == reference, max |diff| = %.2e over %u rows\n", max_diff, rows);
}

void test_copy_head_predicts_cycle() {
    const draft::SlimHead head(vj303::copy_head());
    for (int32_t last : {1, 5, 8, 3}) {
        const uint32_t rows = vj303::kPositions;
        std::vector<float> hidden(static_cast<size_t>(rows) * vj303::kHidden, 0.f);
        for (uint32_t p = 0; p < rows; ++p)
            hidden[static_cast<size_t>(p) * vj303::kHidden + vj303::cycle_at(last, p)] = 1.f;
        std::vector<float> logits, probs;
        head.run(hidden.data(), rows, logits, probs);
        for (uint32_t p = 0; p < rows; ++p) {
            const float* row = logits.data() + static_cast<size_t>(p) * vj303::kVocab;
            uint32_t best = 0;
            for (uint32_t i = 1; i < vj303::kVocab; ++i)
                if (row[i] > row[best]) best = i;
            VJ_CHECK(static_cast<int32_t>(best) == vj303::cycle_next(vj303::cycle_at(last, p)));
            const float* prow = probs.data() + static_cast<size_t>(p) * vj303::kVocab;
            VJ_CHECK(prow[best] > 0.9f); // confident enough for the p_min=0.35 gate
        }
    }
    std::printf("  copy head: k=%u positions follow the target transition for 4 start tokens\n", vj303::kPositions);
}

} // namespace

int main() {
    std::printf("test_slim_head: SlimSpec sidecar + IR draft head (VJ-303 C303-1)\n");
    test_f16_codec();
    test_sidecar_roundtrip();
    test_sidecar_rejects_malformed();
    test_sidecar_geometry();
    test_graph_matches_reference();
    test_copy_head_predicts_cycle();
    std::printf("[PASS] test_slim_head\n");
    return 0;
}
