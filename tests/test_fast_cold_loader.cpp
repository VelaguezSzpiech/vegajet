// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU test for the opt-in parallel cold-loader (VJ_FAST_LOAD_THREADS, default 4):
//   * bit-exact parity of multi-threaded pread + parallel on-the-fly FP8->W4 repack vs the serial loader;
//   * bounded host staging (<= 2 GiB total in-flight) across the W4 loader and parallel .vjpack upload;
//   * --audit diagnostic mode of tools/vj_strict_gate.py on vj_ds41_k7_moe.hsaco.
// No device, no gpuq, no /dev/kfd.
#include "core/fast_load.hpp"
#include "core/hsaco_bundle.hpp"
#include "core/quant_repacker.hpp"
#include "core/vm_weight_upload.hpp"
#include "vegajet/vjpack_upload.hpp"
#include "tests/test_common.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

namespace ve = vegajet::vmengine;
namespace quant = vegajet::quant;
namespace vp = vegajet::pack;
namespace vb = vegajet::bundle;
namespace fs = std::filesystem;

constexpr uint32_t kF8E4M3 = 43;
constexpr uint64_t kRows = 2304;  // 2304 x 512 > 1 MiB exercises multi-threaded pread
constexpr uint64_t kCols = 512;
constexpr uint64_t kBr = 32, kBc = 32;
constexpr const char* kW = "blk.0.attn_q_a.weight";
constexpr const char* kS = "blk.0.attn_q_a.scale";

void expect_same(const ve::TensorImage& a, const ve::TensorImage& b, const char* tag) {
    VJ_CHECK(a.plane_off == b.plane_off);
    VJ_CHECK(a.bytes.size() == b.bytes.size());
    if (!a.bytes.empty()) VJ_CHECK(std::memcmp(a.bytes.data(), b.bytes.data(), a.bytes.size()) == 0);
    std::printf("ok parity %-30s bytes=%zu planes=%zu\n", tag, a.bytes.size(), a.plane_off.size());
}

std::vector<uint8_t> fp8_codes(size_t n, uint32_t seed) {
    std::vector<uint8_t> out(n);
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
    for (auto& b : out) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        uint8_t v = static_cast<uint8_t>(x >> 56);
        if ((v & 0x7fu) == 0x7fu) v &= 0x7eu;  // avoid E4M3FN NaN
        b = v;
    }
    return out;
}

std::vector<uint8_t> make_fp8_gguf() {
    const uint64_t sc_cols = (kCols + kBc - 1) / kBc;
    const uint64_t sc_rows = (kRows + kBr - 1) / kBr;
    std::vector<uint8_t> w = fp8_codes(static_cast<size_t>(kRows * kCols), 0x51A7u);
    std::vector<uint8_t> s(static_cast<size_t>(sc_rows * sc_cols));
    for (size_t i = 0; i < s.size(); ++i) s[i] = static_cast<uint8_t>(120u + (i % 8u));  // finite UE8M0
    vjtest::GgufWriter gw;
    gw.kv_str("general.architecture", "ds41");
    gw.tensor(kW, {kCols, kRows}, kF8E4M3, w);
    gw.tensor(kS, {sc_cols, sc_rows}, kF8E4M3, s);
    return gw.build();
}

void put_le(std::vector<uint8_t>& out, uint64_t v, unsigned width) {
    for (unsigned i = 0; i < width; ++i) out.push_back(static_cast<uint8_t>((v >> (8u * i)) & 0xffu));
}

std::string sha_hex(const std::vector<uint8_t>& bytes) {
    return vb::to_hex(vb::sha256(bytes.data(), bytes.size()));
}

std::vector<uint8_t> make_pack(const std::vector<std::vector<uint8_t>>& payloads) {
    constexpr uint64_t kAlign = vp::kBlobAlignmentBytes;
    constexpr size_t kHeader = 24;
    auto align_up = [&](uint64_t n) { return (n + kAlign - 1) / kAlign * kAlign; };
    uint64_t offset = align_up(kHeader + (4ull << 20));
    std::vector<uint64_t> offsets;
    std::string manifest = "{\"model_hash\":\"" + std::string(64, 'a') + "\",\"hardware_hash\":\"" +
                           std::string(64, 'b') + "\",\"plan_json\":\"{}\",\"placement_json\":\"{}\",\"ranks\":[";
    for (size_t r = 0; r < payloads.size(); ++r) {
        if (r) manifest += ',';
        offsets.push_back(offset);
        const std::string digest = std::string(64, static_cast<char>('c' + (r % 20)));
        manifest += "{\"card_digest\":\"" + digest + "\",\"isa\":\"gfx906\",\"offset\":" +
                    std::to_string(offset) + ",\"bytes\":" + std::to_string(payloads[r].size()) +
                    ",\"sha256\":\"" + sha_hex(payloads[r]) + "\"}";
        offset = align_up(offset + payloads[r].size());
    }
    manifest += "]}";
    std::vector<uint8_t> out;
    const char magic[] = "VJPACK\r\n";
    out.insert(out.end(), magic, magic + 8);
    put_le(out, 3, 4);
    put_le(out, 20001, 4);
    put_le(out, manifest.size(), 8);
    out.insert(out.end(), manifest.begin(), manifest.end());
    for (size_t r = 0; r < payloads.size(); ++r) {
        out.resize(static_cast<size_t>(offsets[r]), 0);
        out.insert(out.end(), payloads[r].begin(), payloads[r].end());
    }
    const auto sum = vb::sha256(out.data(), out.size());
    out.insert(out.end(), sum.begin(), sum.end());
    return out;
}

class ThreadSafeSink final : public vp::DeviceUploadSink {
public:
    std::mutex mu;
    std::map<uint32_t, std::vector<uint8_t>> buffers;
    std::vector<uint32_t> freed;
    std::atomic<int> active_copy{0};
    std::atomic<int> max_active_copy{0};
    std::atomic<uint64_t> max_chunk{0};

    bool alloc_rank_buffer(uint32_t rank, uint64_t bytes) override {
        const std::lock_guard<std::mutex> g(mu);
        buffers[rank].assign(static_cast<size_t>(bytes), 0);
        return true;
    }
    bool copy_chunk(uint32_t rank, uint64_t dst_offset, const void* src, uint64_t bytes) override {
        const int now = active_copy.fetch_add(1) + 1;
        int prev = max_active_copy.load();
        while (now > prev && !max_active_copy.compare_exchange_weak(prev, now)) {}
        uint64_t prev_c = max_chunk.load();
        while (bytes > prev_c && !max_chunk.compare_exchange_weak(prev_c, bytes)) {}
        // Hold the copy briefly so concurrent per-rank workers demonstrably overlap.
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        bool ok = false;
        {
            const std::lock_guard<std::mutex> g(mu);
            auto it = buffers.find(rank);
            if (it != buffers.end() && dst_offset <= it->second.size() &&
                bytes <= it->second.size() - dst_offset) {
                if (bytes) std::memcpy(it->second.data() + dst_offset, src, static_cast<size_t>(bytes));
                ok = true;
            }
        }
        active_copy.fetch_sub(1);
        return ok;
    }
    void free_rank_buffer(uint32_t rank) override {
        const std::lock_guard<std::mutex> g(mu);
        freed.push_back(rank);
        buffers.erase(rank);
    }
};

std::vector<uint8_t> read_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    VJ_CHECK(f.is_open());
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}

std::string find_audit_hsaco(const fs::path& src_dir, const fs::path& bin_dir, int argc, char** argv) {
    const char* env = std::getenv("VJ_AUDIT_HSACO");
    if (env && *env && fs::exists(env)) return env;
    if (const char* hd = std::getenv("VJ_HSACO_DIR"); hd && *hd) {
        const fs::path p = fs::path(hd) / "vj_ds41_k7_moe.hsaco";
        if (fs::exists(p)) return p.string();
    }
    if (argc > 3 && fs::exists(argv[3])) return argv[3];
    std::vector<fs::path> bases;
    bases.push_back(src_dir);
    bases.push_back(bin_dir);
    fs::path anc = src_dir;
    for (int i = 0; i < 6 && !anc.empty(); ++i) {
        bases.push_back(anc);
        bases.push_back(anc / "repo");
        bases.push_back(anc / "work");
        if (anc == anc.root_path()) break;
        anc = anc.parent_path();
    }
    for (const auto& b : bases) {
        for (const char* rel : {"build-gpu/hsaco/vj_ds41_k7_moe.hsaco",
                                "build/gpu-gfx906/hsaco/vj_ds41_k7_moe.hsaco",
                                "hsaco/vj_ds41_k7_moe.hsaco"}) {
            const fs::path p = b / rel;
            if (fs::exists(p)) return p.string();
        }
    }
    return {};
}

void test_fast_load_env_and_cap() {
    using namespace vegajet::fastload;
    VJ_CHECK(parse_threads(nullptr) == 0);
    VJ_CHECK(parse_threads("0") == 0);
    VJ_CHECK(parse_threads("off") == 0);
    VJ_CHECK(parse_threads("") == 4);
    VJ_CHECK(parse_threads("1") == 4);
    VJ_CHECK(parse_threads("true") == 4);
    VJ_CHECK(parse_threads("4") == 4);
    VJ_CHECK(parse_threads("99") == kMaxThreads);
    VJ_CHECK(bounded_staging_bytes(1ull << 30, 4) == (1ull << 29));
    VJ_CHECK(bounded_staging_bytes(8ull << 30, 4) == (512ull << 20));
    VJ_CHECK(bounded_staging_bytes(1ull << 40, 1) == kMaxStagingBytes);
    VJ_CHECK(bounded_staging_bytes(8ull << 30, 4) * 4 <= kMaxStagingBytes);
    std::printf("ok VJ_FAST_LOAD_THREADS default/parse and 2 GiB staging cap helper\n");
}

void test_weight_parallel_w4_and_pread(const fs::path& dir) {
    ::unsetenv("VJ_FAST_LOAD_THREADS");
    const std::string gguf = vjtest::write_temp(make_fp8_gguf(), "fastload_fp8");
    ve::WeightStreamer ws;
    std::string why;
    VJ_CHECK(ws.open(gguf, &why));
    ve::TensorImage serial_w4, parallel_w4;
    VJ_CHECK(ws.fp8_block_w4(kW, kS, kBr, kBc, 0, kRows, &serial_w4, &why));
    VJ_CHECK(serial_w4.plane_off.size() == 2 && serial_w4.plane_off[1] == kRows * (kCols / 2));

    std::vector<uint8_t> serial_raw, parallel_raw;
    VJ_CHECK(ws.read_range(kW, 0, kRows * kCols, &serial_raw, &why));

    ::setenv("VJ_FAST_LOAD_THREADS", "4", 1);
    vegajet::fastload::reset_peak_staging();
    VJ_CHECK(ws.fp8_block_w4(kW, kS, kBr, kBc, 0, kRows, &parallel_w4, &why));
    const uint64_t w4_peak = vegajet::fastload::peak_staging_bytes();
    VJ_CHECK(w4_peak > 0 && w4_peak <= vegajet::fastload::kMaxStagingBytes);
    expect_same(serial_w4, parallel_w4, "parallel vs serial FP8->W4");

    VJ_CHECK(ws.read_range(kW, 0, kRows * kCols, &parallel_raw, &why));
    VJ_CHECK(ws.stats().reader == "pread-parallel");
    VJ_CHECK(serial_raw.size() == parallel_raw.size() &&
             std::memcmp(serial_raw.data(), parallel_raw.data(), serial_raw.size()) == 0);
    std::printf("ok parity parallel pread vs serial range bytes=%zu peak_staging=%llu B (<= 2 GiB)\n",
                parallel_raw.size(), static_cast<unsigned long long>(w4_peak));

    // A tile large enough to matter for the cap still keeps peak staging under 2 GiB.
    ::setenv("VJ_FAST_LOAD_THREADS", "16", 1);
    vegajet::fastload::reset_peak_staging();
    ve::TensorImage wide;
    VJ_CHECK(ws.fp8_block_w4(kW, kS, kBr, kBc, 0, kRows, &wide, &why));
    expect_same(serial_w4, wide, "16-thread FP8->W4 parity");
    VJ_CHECK(vegajet::fastload::peak_staging_bytes() <= vegajet::fastload::kMaxStagingBytes);

    // Parallel .vjpack upload: same bytes per rank, concurrent per-rank workers, bounded staging.
    std::vector<std::vector<uint8_t>> payloads;
    payloads.push_back(fp8_codes(150 * 1024 + 31, 11));
    payloads.push_back(fp8_codes(190 * 1024 + 17, 22));
    const std::string pack_file = (dir / "fast_pack.vjpack").string();
    {
        const auto pack = make_pack(payloads);
        std::ofstream f(pack_file, std::ios::binary | std::ios::trunc);
        VJ_CHECK(f.is_open());
        f.write(reinterpret_cast<const char*>(pack.data()), static_cast<std::streamsize>(pack.size()));
        VJ_CHECK(f.good());
    }
    ::unsetenv("VJ_FAST_LOAD_THREADS");
    ThreadSafeSink serial_sink;
    vp::UploadConfig scfg;
    scfg.staging_chunk_bytes = 64 * 1024;
    const vp::UploadReport srep = vp::upload_vjpack(pack_file, serial_sink, scfg);
    VJ_CHECK(srep.ok() && srep.sha256_verified && srep.ranks_populated == 2);

    ::setenv("VJ_FAST_LOAD_THREADS", "4", 1);
    ThreadSafeSink par_sink;
    vp::UploadConfig pcfg;
    pcfg.staging_chunk_bytes = 4ull << 30;  // request >2 GiB; loader must cap total staging at 2 GiB
    const vp::UploadReport prep = vp::upload_vjpack(pack_file, par_sink, pcfg);
    VJ_CHECK(prep.ok() && prep.sha256_verified && prep.ranks_populated == 2);
    VJ_CHECK(prep.threads_used >= 2);
    VJ_CHECK(prep.peak_staging_bytes > 0 && prep.peak_staging_bytes <= vegajet::fastload::kMaxStagingBytes);
    VJ_CHECK(prep.bytes_uploaded == srep.bytes_uploaded && prep.tensors_uploaded == srep.tensors_uploaded);
    VJ_CHECK(par_sink.max_active_copy.load() >= 2);
    for (size_t r = 0; r < payloads.size(); ++r) {
        VJ_CHECK(serial_sink.buffers.at(static_cast<uint32_t>(r)) == payloads[r]);
        VJ_CHECK(par_sink.buffers.at(static_cast<uint32_t>(r)) == payloads[r]);
    }
    std::printf("ok parallel vjpack upload parity threads=%u peak_staging=%llu B max_concurrent_copy=%d\n",
                prep.threads_used, static_cast<unsigned long long>(prep.peak_staging_bytes),
                par_sink.max_active_copy.load());

    // Corrupt trailing checksum: parallel path must still fail closed and roll back every rank.
    {
        std::vector<uint8_t> bad = read_file(pack_file);
        bad[bad.size() - 1] ^= 0x01u;
        const std::string bad_path = (dir / "fast_pack_bad.vjpack").string();
        std::ofstream f(bad_path, std::ios::binary | std::ios::trunc);
        VJ_CHECK(f.is_open());
        f.write(reinterpret_cast<const char*>(bad.data()), static_cast<std::streamsize>(bad.size()));
        VJ_CHECK(f.good());
        ThreadSafeSink bad_sink;
        const vp::UploadReport brep = vp::upload_vjpack(bad_path, bad_sink, pcfg);
        VJ_CHECK(!brep.ok());
        VJ_CHECK(!brep.sha256_verified);
        VJ_CHECK(bad_sink.buffers.empty());
        VJ_CHECK(!bad_sink.freed.empty());
    }

    ::unsetenv("VJ_FAST_LOAD_THREADS");
    std::remove(gguf.c_str());
}

void test_q3_to_q2_parallel() {
    const uint32_t experts = 3u, erows = 128u, ecols = 512u, group = 64u;
    const uint64_t nblk = ecols / 32u;
    const uint64_t q3_cb_row = nblk * 12u;
    const uint64_t q3_mb_row = (ecols / group) * 4u;
    const uint64_t q3_slab = uint64_t(erows) * q3_cb_row + 16u;
    std::vector<uint8_t> codes(static_cast<size_t>(experts * q3_slab), 0);
    std::vector<uint8_t> meta(static_cast<size_t>(experts * erows * q3_mb_row), 0);
    uint64_t x = 0x51A7C0DEull;
    for (uint32_t e = 0; e < experts; ++e) {
        std::vector<float> ew(static_cast<size_t>(erows) * ecols);
        for (float& v : ew) {
            x = x * 6364136223846793005ull + 1442695040888963407ull;
            v = (static_cast<float>((x >> 40) & 0xFFFFu) / 32768.0f) - 1.0f;
        }
        const quant::PackedVjSub4 ep =
            quant::pack_f32_to_vj_sub4(ew.data(), erows, ecols, quant::NativeFormat::VJ_Q3_DOT8, group);
        VJ_CHECK(ep.qs.size() * 4u == q3_slab);
        VJ_CHECK(ep.dm.size() * 4u == uint64_t(erows) * q3_mb_row);
        std::memcpy(codes.data() + uint64_t(e) * q3_slab, ep.qs.data(), static_cast<size_t>(q3_slab));
        std::memcpy(meta.data() + uint64_t(e) * erows * q3_mb_row, ep.dm.data(),
                    static_cast<size_t>(erows * q3_mb_row));
    }
    std::vector<uint8_t> sc, sm, pc, pm;
    std::string why;
    ::setenv("VJ_FAST_LOAD_THREADS", "off", 1);
    VJ_CHECK(quant::transcode_planar_bank_q3_to_q2(codes.data(), codes.size(), meta.data(), meta.size(),
                                                    experts, erows, ecols, group, &sc, &sm, &why));
    ::setenv("VJ_FAST_LOAD_THREADS", "4", 1);
    vegajet::fastload::reset_peak_staging();
    VJ_CHECK(quant::transcode_planar_bank_q3_to_q2(codes.data(), codes.size(), meta.data(), meta.size(),
                                                    experts, erows, ecols, group, &pc, &pm, &why));
    VJ_CHECK(sc == pc && sm == pm);
    VJ_CHECK(vegajet::fastload::peak_staging_bytes() == 0);  // no worker staging beyond the final Q2 planes
    ::unsetenv("VJ_FAST_LOAD_THREADS");
    std::printf("ok parity parallel Q3->Q2 transcode code=%zu meta=%zu peak_staging=%llu B\n", sc.size(), sm.size(),
                static_cast<unsigned long long>(vegajet::fastload::peak_staging_bytes()));
}

void test_audit_mode(const fs::path& src_dir, const fs::path& bin_dir, int argc, char** argv) {
    const std::string hsaco = find_audit_hsaco(src_dir, bin_dir, argc, argv);
    if (hsaco.empty()) {
        std::printf("SKIP --audit on vj_ds41_k7_moe.hsaco: fixture not found\n");
        return;
    }
    const fs::path script = src_dir / "tools" / "vj_strict_gate.py";
    const std::string cmd = "python3 -B \"" + script.string() + "\" --audit --skip-manifest \"" + hsaco + "\" 2>&1";
    FILE* pipe = ::popen(cmd.c_str(), "r");
    VJ_CHECK(pipe != nullptr);
    std::string out;
    char buf[4096];
    while (size_t n = std::fread(buf, 1, sizeof(buf), pipe)) out.append(buf, n);
    const int st = ::pclose(pipe);
    VJ_CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    VJ_CHECK(out.find("=== ISA AUDIT:") != std::string::npos);
    VJ_CHECK(out.find("vj_ds41_k7_gu") != std::string::npos);
    VJ_CHECK(out.find("vj_ds41_k7_down") != std::string::npos);
    VJ_CHECK(out.find("x4/wait") != std::string::npos);
    VJ_CHECK(out.find("LDavg") != std::string::npos);
    VJ_CHECK(out.find("MUL32") != std::string::npos);
    VJ_CHECK(out.find("TERMINAL_DRAIN") != std::string::npos);
    std::printf("ok --audit diagnostic mode on %s (%zu bytes output)\n", hsaco.c_str(), out.size());
}

}  // namespace

int main(int argc, char** argv) {
    const fs::path src_dir = argc > 1 ? fs::path(argv[1]) : fs::current_path();
    const fs::path bin_dir = argc > 2 ? fs::path(argv[2]) : fs::current_path();
    const fs::path dir = fs::current_path() / ("test_fast_cold_loader_" + std::to_string(::getpid()));
    fs::remove_all(dir);
    VJ_CHECK(fs::create_directories(dir));
    test_fast_load_env_and_cap();
    test_weight_parallel_w4_and_pread(dir);
    test_q3_to_q2_parallel();
    test_audit_mode(src_dir, bin_dir, argc, argv);
    fs::remove_all(dir);
    std::puts("test_fast_cold_loader PASS");
    return 0;
}
