// SPDX-License-Identifier: AGPL-3.0-only
#include "core/autopack/placement.hpp"
#include "core/autopack/sub4_verify.hpp"
#include "core/json_lite.hpp"
#include "tests/test_common.hpp"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <new>
#include <sys/wait.h>
namespace {
bool track = false;
size_t live_bytes = 0, peak_live = 0, largest_allocation = 0;
struct alignas(std::max_align_t) Allocation {
    size_t bytes;
    bool tracked;
};
} // namespace
void* operator new(size_t n) {
    if (n > SIZE_MAX - sizeof(Allocation)) throw std::bad_alloc();
    auto* p = static_cast<Allocation*>(std::malloc(sizeof(Allocation) + n));
    if (!p) throw std::bad_alloc();
    p->bytes = n;
    p->tracked = track;
    if (track) {
        live_bytes += n;
        peak_live = std::max(peak_live, live_bytes);
        largest_allocation = std::max(largest_allocation, n);
    }
    return p + 1;
}
// Every delete form calls this helper, never ::operator delete: GCC 13 -O3 otherwise pairs the
// forwarding call with the caller's allocation and fails -Werror=mismatched-new-delete.
// noinline keeps the allocator header opaque to GCC's caller object-size analysis.
__attribute__((noinline)) static void release(void* ptr) noexcept {
    if (!ptr) return;
    auto* p = static_cast<Allocation*>(ptr) - 1;
    if (p->tracked) live_bytes -= p->bytes;
    std::free(p);
}
void operator delete(void* ptr) noexcept {
    release(ptr);
}
void* operator new[](size_t n) {
    return ::operator new(n);
}
void operator delete[](void* p) noexcept {
    release(p);
}
void operator delete(void* p, size_t) noexcept {
    release(p);
}
void operator delete[](void* p, size_t) noexcept {
    release(p);
}
// libstdc++ stable_sort uses nothrow new for its temporary buffer. Route it
// through the same header/accounting as throwing new, including under ASan.
void* operator new(size_t n, const std::nothrow_t&) noexcept {
    try {
        return ::operator new(n);
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}
void* operator new[](size_t n, const std::nothrow_t&) noexcept {
    return ::operator new(n, std::nothrow);
}
void operator delete(void* p, const std::nothrow_t&) noexcept {
    release(p);
}
void operator delete[](void* p, const std::nothrow_t&) noexcept {
    release(p);
}
namespace v = vegajet;
namespace c = v::pack::cache;
namespace q = v::quant;
namespace fs = std::filesystem;
using Buffer = v::pack::HostBuffer;
std::string load(const std::string& path) {
    std::ifstream in(path);
    return {std::istreambuf_iterator<char>(in), {}};
}
void save(const std::string& path, const std::vector<uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    VJ_CHECK(out.good());
}
int run(const std::vector<std::string>& args, const std::string& log) {
    std::cout.flush();
    std::fflush(nullptr);
    const auto pid = fork();
    VJ_CHECK(pid >= 0);
    if (!pid) {
        FILE* out = std::freopen(log.c_str(), "w", stdout);
        if (!out) _exit(126);
        if (dup2(fileno(out), STDERR_FILENO) < 0) _exit(126);
        std::vector<char*> raw;
        for (const auto& a : args)
            raw.push_back(const_cast<char*>(a.c_str()));
        raw.push_back(nullptr);
        execv(raw[0], raw.data());
        _exit(127);
    }
    int status = 0;
    VJ_CHECK(waitpid(pid, &status, 0) == pid && WIFEXITED(status));
    return WEXITSTATUS(status);
}
void reseal(c::Pack& p) {
    p.identity.placement_hash = c::digest(p.placement_json);
}
void replace(std::string& s, const std::string& a, const std::string& b) {
    const auto at = s.find(a);
    VJ_CHECK(at != std::string::npos);
    s.replace(at, a.size(), b);
}
void promotion() {
    using v::pack::promote_sub4_q3;
    VJ_CHECK(!promote_sub4_q3(400, 450, 0.01, 0.01, true)); // default off
    VJ_CHECK(promote_sub4_q3(400, 450, 0.01, 0.01, true, true));
    VJ_CHECK(!promote_sub4_q3(350, 450, 0.01, 0.01, true, true)); // strict boundary
    VJ_CHECK(!promote_sub4_q3(349, 450, 0.01, 0.01, true, true));
    VJ_CHECK(!promote_sub4_q3(400, 450, 0.011, 0.01, true, true));
    VJ_CHECK(!promote_sub4_q3(400, 450, 0.01, 0.01, false, true)); // banned tensor roles
    const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
    for (double bad : {nan, inf, -1.0, 0.0}) {
        VJ_CHECK(!promote_sub4_q3(bad, 450, 0.01, 0.01, true, true));
        VJ_CHECK(!promote_sub4_q3(400, bad, 0.01, 0.01, true, true));
    }
    for (double bad : {nan, inf, -1.0}) {
        VJ_CHECK(!promote_sub4_q3(400, 450, bad, 0.01, true, true));
        VJ_CHECK(!promote_sub4_q3(400, 450, 0.01, bad, true, true));
    }
    VJ_CHECK(promote_sub4_q3(400, 450, 0, 0, true, true));
    std::cout << "sub4 promotion: default-off, strict measured ratio, KLD and role gates passed\n";
}
int main(int argc, char** argv) {
    VJ_CHECK(argc == 3);
    promotion();
    track = true;
    void* a = ::operator new(19, std::nothrow);
    void* b = ::operator new[](23, std::nothrow);
    VJ_CHECK(a && b && live_bytes == 42 && peak_live == 42);
    ::operator delete(a);
    ::operator delete[](b);
    VJ_CHECK(live_bytes == 0);
    track = false;
    const auto dir = fs::current_path() / ("vj304-pack-" + std::to_string(getpid()));
    VJ_CHECK(fs::create_directory(dir));
    const auto model = (dir / "model.GGUF").string(), path = (dir / "model.vjpack").string();
    const auto log = (dir / "cli.log").string();
    // Real declared 32 MiB expert tensor, sparse backing; no whole-tensor fixture allocation.
    vjtest::GgufWriter w;
    w.kv_str("general.architecture", "llama");
    w.kv_u32("llama.block_count", 1);
    w.kv_u32("llama.embedding_length", 64);
    w.kv_u32("llama.attention.head_count", 8);
    w.kv_u32("llama.attention.head_count_kv", 8);
    w.kv_u32("llama.expert_count", 4);
    w.kv_u32("llama.expert_used_count", 1);
    w.tensor("blk.0.ffn_down_exps.weight", {64, 32768, 4}, 0, std::vector<uint8_t>(32));
    save(model, w.build());
    fs::resize_file(model, 64ull << 20);
    v::GgufFile source;
    VJ_CHECK(source.open(model));
    const auto& tensor = source.tensors().front();
    VJ_CHECK(tensor.n_bytes() == (32ull << 20));
    { // Nonzero, asymmetric rows in every expert, including a final-chunk sample.
        std::fstream file(model, std::ios::binary | std::ios::in | std::ios::out);
        for (size_t e = 0; e < 4; ++e)
            for (size_t row : {size_t(0), size_t(16384), size_t(32767)}) {
                float values[64];
                for (size_t i = 0; i < 64; ++i)
                    values[i] = float(int((i * 13 + e * 7) % 61) - 30) / 8;
                file.seekp(source.data_offset() + tensor.offset + (e * 32768 + row) * 256);
                file.write(reinterpret_cast<const char*>(values), sizeof(values));
                VJ_CHECK(file.good());
            }
    }
    v::HwProfile hw;
    VJ_CHECK(!v::planning::inventory("mi50-16", hw));
    v::planning::Plan decision;
    decision.prediction = v::planning::Prediction{};
    v::pack::PlacementOptions options;
    options.context = 1;
    const auto base = v::pack::place(source, hw, decision, options);
    VJ_CHECK(base.fits);
    const auto& card = base.cards[0];
    // Leave half the source weight bytes: source overflows, both packed formats fit.
    options.context =
        uint32_t((card.capacity - card.reserve - card.workspace - card.activations - card.weights / 2) / 256);
    const auto tight = v::pack::place(source, hw, decision, options);
    VJ_CHECK(!tight.fits);
    const auto context = std::to_string(options.context);
    const std::vector<std::string> prefix = {argv[1], "plan",    model, "--cards",   "mi50-16", "--context",
                                             context, "--batch", "1",   "--kv-type", "f16"};
    auto cli = prefix;
    cli.insert(cli.end(), {"--write-pack", path});
    VJ_CHECK(run(cli, log) != 0 && !fs::exists(path)); // no implicit precision drop
    for (const std::string mode : {"q3", "q2-capacity"}) {
        cli = prefix;
        cli.insert(cli.end(), {"--sub4", mode, "--write-pack", path, "--json"});
        VJ_CHECK(run(cli, log) == 0);
        v::json::Value doc;
        VJ_CHECK(v::json::parse(load(log), doc));
        VJ_CHECK(!doc.get("placement")->get("fits")->b && doc.get("sub4")->get("applied")->b);
        c::Pack pack;
        std::string why;
        VJ_CHECK(c::inspect(path, pack, why) == c::Lookup::Hit);
        VJ_CHECK(v::json::parse(pack.placement_json, doc) && doc.get("fits")->b);
        VJ_CHECK(doc.get("capacity_mode")->b == (mode == "q2-capacity"));
        VJ_CHECK(doc.get("cards")->arr[0].get("weights")->num < card.weights);
        const auto pack_bytes = load(path);
        VJ_CHECK(run(cli, log) == 0 && load(path) == pack_bytes); // serialized envelope stability
        v::pack::MaterializeOptions limited;
        limited.rows_per_buffer = 257;
        limited.working_bytes = 1ull << 20;
        uint64_t hashes[2] = {}, fnvs[2] = {};
        bool corrupted_tested = false;
        for (size_t pass = 0; pass < 2; ++pass) {
            uint64_t hash = 14695981039346656037ull, rows = 0, buffers = 0;
            peak_live = live_bytes;
            largest_allocation = 0;
            track = true;
            const auto report = v::pack::materialize(
                model, pack,
                [&](const Buffer& b) {
                    VJ_CHECK(b.format == (mode == "q3" ? "VJ_Q3_DOT8" : "VJ_Q2_DOT8"));
                    VJ_CHECK(b.bits == (mode == "q3" ? 3u : 2u) && b.group == 64 && !b.tcc_xor);
                    VJ_CHECK(v::pack::verify_sub4_rows(b, source) > 0);
                    const auto n = uint32_t(b.row_end - b.row_begin);
                    const auto* src = source.tensor_data(tensor) + (b.source_offset - tensor.offset);
                    const auto p = q::pack_f32_to_vj_sub4(reinterpret_cast<const float*>(src), n, 64,
                                                          mode == "q3" ? q::NativeFormat::VJ_Q3_DOT8
                                                                       : q::NativeFormat::VJ_Q2_DOT8);
                    VJ_CHECK(p.total_bytes() == b.bytes.size());
                    VJ_CHECK(std::memcmp(b.bytes.data(), p.qs.data(), p.qs.size() * 4) == 0);
                    VJ_CHECK(std::memcmp(b.bytes.data() + b.planes[1].offset, p.dm.data(), p.dm.size() * 4) == 0);
                    source.release(src, n * 256);
                    for (auto byte : b.sha256)
                        hash = (hash ^ uint8_t(byte)) * 1099511628211ull;
                    rows += n;
                    ++buffers;
                    if (!corrupted_tested) {
                        const auto reject = [&](const Buffer& bad) {
                            bool refused = false;
                            try {
                                (void)v::pack::verify_sub4_rows(bad, source);
                            } catch (const std::runtime_error&) {
                                refused = true;
                            }
                            VJ_CHECK(refused);
                        };
                        auto bad = b;
                        bad.bytes[0] ^= 255;
                        reject(bad); // SHA failure
                        // Reseal so this probes sampled decoding, not merely SHA failure.
                        bad.sha256 = v::bundle::to_hex(v::bundle::sha256(bad.bytes.data(), bad.bytes.size()));
                        reject(bad);
                        bad = b;
                        ++bad.planes[1].row_stride;
                        reject(bad);
                        bad = b;
                        bad.bytes[bad.planes[0].bytes - 1] = 1;
                        bad.sha256 = v::bundle::to_hex(v::bundle::sha256(bad.bytes.data(), bad.bytes.size()));
                        reject(bad); // invalid guard even though checksum agrees
                        corrupted_tested = true;
                    }
                },
                [](const Buffer&) { VJ_CHECK(false); }, limited);
            track = false;
            VJ_CHECK(rows == 4 * 32768 && buffers > 4 && largest_allocation <= limited.working_bytes &&
                     peak_live < limited.working_bytes);
            VJ_CHECK(report.peak_buffer_bytes <= limited.working_bytes && report.host.bytes == 0);
            hashes[pass] = hash;
            fnvs[pass] = report.ranks[0].fnv1a64;
            // Stream has guards per chunk; residency has guards per slice, not per chunk.
            VJ_CHECK(report.ranks[0].bytes ==
                     uint64_t(doc.get("cards")->arr[0].get("weights")->num) + 16 * (buffers - 4));
            std::cout << "sub4 " << mode << " bounded 32 MiB: peak heap=" << peak_live
                      << " largest allocation=" << largest_allocation << " bytes\n";
        }
        VJ_CHECK(hashes[0] == hashes[1] && fnvs[0] == fnvs[1] && corrupted_tested);
        VJ_CHECK(run({argv[2], model, path}, log) == 0);
        const auto verified = load(log);
        VJ_CHECK(verified.find("pack-verify CPU OK") != std::string::npos &&
                 verified.find("sub4_sampled_rows=1536") != std::string::npos);
        VJ_CHECK(run({argv[2], model, path}, log) == 0 && load(log) == verified);
        std::cout << verified;
        auto refusal = [&](const std::string& from, const std::string& to) {
            auto bad = pack;
            replace(bad.placement_json, from, to);
            reseal(bad);
            size_t calls = 0;
            bool refused = false;
            try {
                v::pack::materialize(model, bad, [&](const Buffer&) { ++calls; }, [&](const Buffer&) { ++calls; });
            } catch (const std::runtime_error&) {
                refused = true;
            }
            VJ_CHECK(refused && calls == 0);
        };
        refusal("\"group\":64", "\"group\":128");
        refusal("\"xor\":false", "\"xor\":true");
        refusal("\"xor\":false,", "");
        refusal("\"role\":\"experts\"", "\"role\":\"router\"");
        refusal("\"bits\":" + (mode == "q3" ? std::string("3") : std::string("2")), "\"bits\":4");
        refusal("\"planned_bytes\":", "\"planned_bytes\":1,\"invalid\":");
        if (mode == "q2-capacity") refusal("\"capacity_mode\":true", "\"capacity_mode\":false");
    }
    // Even sub4 cannot fit once KV alone overflows: never create a pack.
    fs::remove(path);
    cli = prefix;
    cli[6] = std::to_string(options.context * 2);
    cli.insert(cli.end(), {"--sub4", "q3", "--write-pack", path});
    VJ_CHECK(run(cli, log) != 0 && !fs::exists(path));
    // An opt-in flag is not an implicit bandwidth promotion when source fits.
    cli = prefix;
    cli[6] = "1";
    cli.insert(cli.end(), {"--sub4", "q3", "--write-pack", path});
    VJ_CHECK(run(cli, log) == 0);
    c::Pack fitting;
    std::string why;
    VJ_CHECK(c::inspect(path, fitting, why) == c::Lookup::Hit);
    VJ_CHECK(fitting.placement_json.find("VJ_Q3_DOT8") == std::string::npos);
    VJ_CHECK(run({argv[2], model, path}, log) == 0);
    VJ_CHECK(load(log).find("sub4_sampled_rows=0") != std::string::npos);
    fs::remove_all(dir);
    std::cout << "sub4 pack: CLI Q3/Q2 round trips, planes, bounds, refusals and stable checksums passed\n";
}
