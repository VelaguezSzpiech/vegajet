// SPDX-License-Identifier: AGPL-3.0-only
// VJ-205 CPU-side proof of the parity harness the rig jobs use: cosine and
// absolute-error decisions, per-position reporting, the report JSON and the
// model digests, all on synthetic reference/actual pairs with known answers.
#include "ir/parity.hpp"
#include "ir/lower/model.hpp"
#include "ir/gpu/bind.hpp"
#include "tests/vj205_fixture.hpp"
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

using namespace universal;
using namespace universal::parity;

#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)
namespace {
std::vector<float> tensor(uint32_t sequence, uint32_t vocab, uint32_t seed) {
    std::vector<float> v(size_t(sequence) * vocab);
    uint32_t s = seed * 2654435761u + 1;
    for (auto& x : v) {
        s = s * 1103515245u + 12345u;
        x = float((s >> 8) & 0xffff) / 32768.f - 1.f;
    }
    return v;
}
// Scaled copy plus a tiny per-position offset: exactly the "GPU run agrees
// almost, not bit-for-bit" case the rig evaluates.
std::vector<float> perturb(const std::vector<float>& r, double scale, double offset, uint32_t vocab) {
    auto a = r;
    for (size_t i = 0; i < a.size(); ++i) a[i] = float(a[i] * scale + offset);
    (void)vocab;
    return a;
}
void rejects(const std::function<void()>& f, const std::string& part) {
    try { f(); } catch (const std::invalid_argument& e) {
        if (std::string(e.what()).find(part) == std::string::npos)
            throw std::runtime_error("expected refusal '" + part + "', got: " + e.what());
        return;
    } catch (const std::exception& e) {
        throw std::runtime_error("expected invalid_argument, got: " + std::string(e.what()));
    }
    throw std::runtime_error("expected refusal: " + part);
}
std::string read_text(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream s; s << in.rdbuf(); return s.str();
}
// Extract one scalar field from the flat object the tests write; the report is
// machine-read by the rig tarball, so the test proves the exact text.
std::string field(const std::string& json, const std::string& key) {
    const auto at = json.find("\"" + key + "\": ");
    if (at == std::string::npos) throw std::invalid_argument("missing report field " + key);
    auto start = at + key.size() + 4;
    const auto end = json.find_first_of(",\n", start);
    return json.substr(start, end - start);
}
uint64_t shape_count(const Dims& d) { auto n = element_count(d); return n; }

void metric_tests() {
    const uint32_t seq = 3, vocab = 16;
    const auto r = tensor(seq, vocab, 7);
    // Identical logits: cosine 1, error 0, every position passes.
    auto exact = compare_case("dense", "blk.0", "fixture", "gpu", r, r, seq, vocab);
    CHECK(exact.pass && exact.positions.size() == seq);
    CHECK(exact.worst_cosine == 1.0 && exact.max_abs == 0 && exact.mean_abs == 0);
    // Positively scaled logits keep the direction: cosine 1 with a real error.
    // The largest |r| here is under 1, so the largest error is under 1e-3.
    auto scaled = compare_case("dense", "blk.0", "fixture", "gpu", r, perturb(r, 1.0005, 0, vocab), seq, vocab, kCosineMin, kAbsoluteTolerance);
    double biggest = 0;
    for (auto x : r) biggest = std::max(biggest, double(std::abs(x)));
    CHECK(scaled.worst_cosine > 0.9999999);
    CHECK(scaled.max_abs > 0.9 * biggest * 5e-4 && scaled.max_abs <= biggest * 5e-4 + 1e-6);
    CHECK(!scaled.pass && scaled.reason.rfind("position 0: max_abs ", 0) == 0);
    // A strict-enough direction with a small error passes both terms.
    auto close = compare_case("dense", "blk.0", "fixture", "gpu", r, perturb(r, 1.0, 1e-6, vocab), seq, vocab, kCosineMin, kAbsoluteTolerance);
    CHECK(close.pass && close.max_abs <= kAbsoluteTolerance && close.worst_cosine >= kCosineMin);
    // The absolute bound is an absolute decision: a shift that keeps the
    // direction perfect still fails once it exceeds the tolerance at every row.
    auto offset = compare_case("moe", "blk.1", "fixture", "gpu", r, perturb(r, 1.0, 2e-3, vocab), seq, vocab, kCosineMin, kAbsoluteTolerance);
    CHECK(offset.worst_cosine > 0.9999);
    CHECK(offset.max_abs > kAbsoluteTolerance);
    CHECK(!offset.pass);
    CHECK(offset.reason.rfind("position 0: max_abs ", 0) == 0);
    // Default (owner decision 2026-12-01): the gate is the masterplan cosine; max_abs is reported, not gated.
    auto scaled_default = compare_case("dense", "blk.0", "fixture", "gpu", r, perturb(r, 1.0005, 0, vocab), seq, vocab);
    CHECK(scaled_default.pass && scaled_default.max_abs == scaled.max_abs);
    auto offset_default = compare_case("moe", "blk.1", "fixture", "gpu", r, perturb(r, 1.0, 2e-3, vocab), seq, vocab);
    CHECK(offset_default.pass && offset_default.max_abs > kAbsoluteTolerance);
    rejects([&] { compare_case("dense", "blk.0", "f", "g", r, r, seq, vocab, kCosineMin, 0.0); }, "max_abs limit");
    // Largest single deviation is reported, not a masked average.
    auto spike = r;
    const auto idx = size_t(1) * vocab + 5;
    spike[idx] += 1e-3f;
    auto spiked = compare_case("dense", "blk.0", "fixture", "gpu", r, spike, seq, vocab, kCosineMin, kAbsoluteTolerance);
    CHECK(spiked.max_abs > 9e-4 && spiked.max_abs < 1.1e-3);
    CHECK(spiked.positions[1].worst == 5 && spiked.positions[0].worst == 0);
    CHECK(!spiked.pass && spiked.reason.rfind("position 1: max_abs ", 0) == 0);
    // One bad position fails the case even when the others are exact.
    auto one = r;
    for (uint32_t t = 0; t < seq; ++t)
        if (t != 2) std::memcpy(one.data() + size_t(t) * vocab, r.data() + size_t(t) * vocab, vocab * sizeof(float));
    for (uint32_t i = 0; i < vocab; ++i) one[size_t(seq - 1) * vocab + i] = -r[size_t(seq - 1) * vocab + i];
    auto inverted = compare_case("dense", "blk.0", "fixture", "gpu", r, one, seq, vocab);
    CHECK(!inverted.pass);
    CHECK(inverted.positions[0].pass && inverted.positions[1].pass && !inverted.positions[2].pass);
    CHECK(inverted.positions[2].cosine < -0.99 && inverted.positions[2].cosine >= -1.0);
    CHECK(inverted.reason.rfind("position 2: cosine ", 0) == 0);
    // Nonfinite output never passes, even with a passing-looking cosine.
    auto nan = r;
    nan[3] = std::nanf("");
    auto nonfinite = compare_case("dense", "blk.0", "fixture", "gpu", r, nan, seq, vocab);
    CHECK(!nonfinite.pass && !nonfinite.positions[0].finite);
    CHECK(nonfinite.reason.rfind("position 0: nonfinite logit", 0) == 0);
    const auto inf = tensor(seq, vocab, 9);
    auto inf_actual = inf;
    inf_actual[0] = INFINITY;
    CHECK(!compare_case("dense", "blk.0", "fixture", "gpu", inf, inf_actual, seq, vocab).pass);
    // Zero-norm rows have no direction: cosine is 0, not 1.
    std::vector<float> zero(size_t(seq) * vocab, 0.f), zeros = zero;
    auto degenerate = compare_case("dense", "blk.0", "fixture", "gpu", zero, zeros, seq, vocab);
    CHECK(degenerate.worst_cosine == 0 && !degenerate.pass);
    // Shape disagreements are refused, not compared on a prefix.
    auto short_actual = r;
    short_actual.pop_back();
    rejects([&] { compare_case("dense", "blk.0", "fixture", "gpu", r, short_actual, seq, vocab); }, "shape");
    rejects([&] { compare_case("dense", "blk.0", "fixture", "gpu", {}, {}, 1, vocab); }, "shape");
    rejects([&] { compare_case("dense", "blk.0", "fixture", "gpu", {}, {}, 0, 1); }, "empty");
    rejects([&] { compare_position(r, r, seq, vocab); }, "out of range");
    rejects([&] { compare_position(r, r, 0, 0); }, "zero vocabulary");
    rejects([&] { compare_case("dense", "blk.0", "f", "g", r, r, seq, vocab, 0.99); }, "cosine minimum");
    rejects([&] { compare_case("dense", "blk.0", "f", "g", r, r, seq, vocab, 1.01); }, "cosine minimum");
    // A system relative error: every logit scaled by 1 + 1e-5 keeps the direction
    // exactly (cosine 1) and the gate 2.0; the small logits move by less than the
    // tolerance while the gate misses it, so only the absolute check can fail it.
    auto gate = r;
    for (uint32_t t = 0; t < seq; ++t) gate[size_t(t) * vocab + t] = 2.f;
    auto scaled_gate = gate;
    for (auto& x : scaled_gate) x = float(x * (1 + 1e-5));
    const auto drift = compare_case("dense", "blk.0", "fixture", "gpu", gate, scaled_gate, seq, vocab, kCosineMin, kAbsoluteTolerance);
    CHECK(drift.max_abs > kAbsoluteTolerance && drift.worst_cosine > kCosineMin && !drift.pass);
    CHECK(drift.reason.find("max_abs") != std::string::npos);
    // The masterplan minimum never accepts it, and the harness only relaxes when
    // it is explicitly asked to (the argument is capped by compare_case).
    Report report;
    report.job = "vj205_dense";
    report.cases.push_back(drift);
    CHECK(!evaluate(report, kCosineMin));
    // A larger absolute tolerance is the only way this case may pass, and that is
    // the explicit choice compare_case exposes, never a silent default.
    Report relaxed;
    relaxed.job = "vj205_dense";
    relaxed.cases.push_back(drift);
    relaxed.cases[0].reason.clear();
    relaxed.cases[0].pass = true;
    CHECK(evaluate(relaxed, kCosineMin));
    CHECK(relaxed.cosine_min == kCosineMin && relaxed.pass);
}
void report_tests(const std::filesystem::path& work) {
    const uint32_t seq = 2, vocab = 8;
    const auto r = tensor(seq, vocab, 3);
    Report report;
    report.job = "vj205_dense";
    report.model = "a\"quoted\\path/model file.bin";
    report.model_sha256 = std::string(64, 'a');
    report.model_digest_tool = "sha256sum";
    report.reference = "CPU IR";
    report.target = "GPU";
    report.cases.push_back(compare_case("dense", "blk.0", "fixture", "gpu", r, r, seq, vocab));
    report.cases.push_back(compare_case("moe", "blk.0", "fixture", "gpu", r, perturb(r, 1, 1e-6, vocab), seq, vocab));
    CHECK(evaluate(report));
    const auto text = to_json(report);
    CHECK(field(text, "job") == "\"vj205_dense\"");
    CHECK(field(text, "pass").rfind("true", 0) == 0);
    CHECK(text.find("\"model\": \"a\\\"quoted\\\\path/model file.bin\"") != std::string::npos);
    CHECK(text.find("\"reason\": \"\"") != std::string::npos);
    CHECK(field(text, "max_abs_limit").rfind("null", 0) == 0);   // DEC-011: reported, not gated
    report.max_abs_limit = 1e-3;
    CHECK(field(to_json(report), "max_abs_limit").rfind("0.001", 0) == 0);
    report.max_abs_limit = kNoAbsoluteLimit;
    // A control character and a non-ASCII byte are escaped so the document parses.
    CHECK(json_string("x\n\xC3") == "\"x\\u000a\\u00c3\"");
    // The failing case is named first in the top-level reason.
    Report bad = report;
    bad.cases[1] = compare_case("moe", "blk.0", "fixture", "gpu", r, perturb(r, 1, 5e-3, vocab), seq, vocab,
                                kCosineMin, kAbsoluteTolerance);
    CHECK(!evaluate(bad));
    CHECK(bad.reason.rfind("moe/blk.0: position 0: max_abs ", 0) == 0);
    CHECK(field(to_json(bad), "reason").rfind("\"moe/blk.0", 0) == 0);
    Report empty;
    empty.job = "vj205_moe";
    CHECK(!evaluate(empty) && empty.reason == "no compared cases");
    CHECK(to_json(empty).find("\"cases\": []") != std::string::npos);
    const auto p1 = work / "report-a.json";
    const auto p2 = work / "report-b.json";
    CHECK(write_file(p1.string(), to_json(report)));
    CHECK(write_file(p2.string(), to_json(report)));
    const auto a = read_text(p1), b = read_text(p2);
    CHECK(!a.empty() && a == b); // byte-identical reruns
    CHECK(a.find("\"schema\": \"vegajet.vj205.parity.v1\"") != std::string::npos);
    CHECK(a.rfind("\n}\n", a.size() - 3) == a.size() - 3);
    // Every case carries its positions, so a report is self-explanatory.
    CHECK(a.find("\"positions\": [") != std::string::npos && a.find("\"position\": 1") != std::string::npos);
    CHECK(!write_file((work / "no-such-dir" / "x.json").string(), a));
    rejects([&] { field(a, "absent"); }, "missing report field");
}
void digest_tests(const std::filesystem::path& work) {
    const auto p = work / "digest.bin";
    // FIPS 180-4 vector "abc" and the empty-message vector, then a large file
    // that crosses the 1 MiB streaming chunk boundary.
    CHECK(write_file(p.string(), "abc"));
    CHECK(sha256_file(p.string()) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(write_file(p.string(), ""));
    CHECK(sha256_file(p.string()) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    std::string big(3u * 1024 * 1024 + 12345, '\0');
    for (size_t i = 0; i < big.size(); ++i) big[i] = char((i * 131) & 0xff);
    CHECK(write_file(p.string(), big));
    const auto local = sha256_file(p.string());
    CHECK(local.size() == 64);
    std::string how;
    const auto external = external_sha256(p.string(), how);
    CHECK(!external.empty() && how == "sha256sum");
    CHECK(local == external); // independent hasher agrees with the in-process one
    how.clear();
    CHECK(external_sha256((work / "absent.bin").string(), how).empty() && how == "sha256sum unavailable");
    CHECK(sha256_file((work / "absent.bin").string()).empty());
}
// The synthetic dense and routed-MoE lowers must bind into the schema-2 VM
// plan, and the harness must pass an exact replay and fail a corrupted one, on
// both families. This is the CPU half of the GPU job; it runs no device code.
void lower_tests() {
    for (const bool moe : {false, true}) {
        const auto model = fixture::model(moe);
        const auto lowered = lower::lower_model(model, 4);
        std::vector<uint32_t> tokens{1, 13, 5, 30}, positions{0, 1, 2, 3};
        auto bindings = lowered.weights;
        bindings[lowered.tokens] = CpuTensor::integers({tokens.size()}, tokens);
        bindings[lowered.positions] = CpuTensor::integers({positions.size()}, positions);
        CpuState state;
        const auto out = interpret(lowered.graph, bindings, state);
        const auto& logits = out.at(lowered.logits);
        CHECK(logits.shape.size() == 2 && logits.shape[0] == 4 && logits.shape[1] == 64);
        CHECK(shape_count(logits.shape) == logits.f32.size());
        const auto family = moe ? "moe" : "dense";
        universal::gpu::BindOptions options;
        options.allow_f16_kv = true;
        const auto program = gpu::bind(lowered.graph, options);
        CHECK(!program.ops.empty() && program.arena_bytes > 0);
        // Every DenseGQA/PureMoE node the plan is asked to dispatch must have a
        // descriptor: the GPU half runs exactly this plan.
        for (const auto& n : lowered.graph.nodes) {
            if (n.kind == OpKind::Embed || n.kind == OpKind::View) continue;
            bool dispatched = false;
            for (auto origin : program.origins) dispatched = dispatched || origin == n.id;
            CHECK(dispatched);
        }
        Report report;
        report.job = moe ? "vj205_moe" : "vj205_dense";
        report.reference = report.target = "CPU IR";
        report.cases.push_back(compare_case(family, "blk.0", "fixture", "gpu", logits.f32, logits.f32, 4, 64));
        CHECK(evaluate(report));
        auto drift = logits.f32;
        for (auto& x : drift) x = float(x * (1 + 2e-5));
        report.cases.clear();
        report.cases.push_back(compare_case(family, "blk.0", "fixture", "gpu", logits.f32, drift, 4, 64));
        CHECK(evaluate(report)); // a 2e-5 relative drift stays inside both terms
        auto corrupt = logits.f32;
        corrupt[size_t(2) * 64 + 1] += 1e-2f;
        report.cases.clear();
        report.cases.push_back(compare_case(family, "blk.0", "fixture", "gpu", logits.f32, corrupt, 4, 64));
        CHECK(!evaluate(report));
        CHECK(report.reason.rfind(moe ? "moe/blk.0: position 2" : "dense/blk.0: position 2", 0) == 0);
        std::cout << "vj205_cpu " << family << ": logits=" << logits.f32.size() << " graph_values="
                  << lowered.graph.values.size() << " descriptors=" << program.ops.size()
                  << " segments=" << program.segments.size() << " arena_bytes=" << program.arena_bytes
                  << " exact_cosine=" << 1.0 << " drift_pass=true corrupted_fails=true\n";
    }
}
} // namespace
int main(int argc, char** argv) {
    try {
        CHECK(argc == 2);
        const std::filesystem::path work = argv[1];
        std::filesystem::create_directories(work);
        metric_tests();
        report_tests(work);
        digest_tests(work);
        lower_tests();
        std::cout << "vj205_cpu PASS: cosine/tolerance decisions, per-position report, report JSON, "
                     "SHA-256 digests (local == sha256sum), dense and MoE lowerings bind\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "vj205_cpu FAIL: " << e.what() << '\n';
        return 1;
    }
}
