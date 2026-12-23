// SPDX-License-Identifier: AGPL-3.0-only
// Locks the layer below ops/universal_support: role + disk-format routing inside the repacker (with a
// refusal where a pair cannot be represented), the permanent load-time NaN-scale guard, and the
// host-side Engram/PLE streamer that shares one read-only mapping per process.
#include <filesystem>
#include "core/offload/engram_streamer.hpp"
#include "core/quant_registry.hpp"
#include "core/quant_repacker.hpp"
#include "tests/test_common.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace vegajet;
using namespace vegajet::quant;
using vegajet::offload::EngramStreamer;
using vegajet::offload::StreamerStats;

namespace {

constexpr uint64_t kCols = 512;  // block aligned for every disk type under test
constexpr uint64_t kRows = 8;

struct PairCase {
    DiskQuantType disk;
    const char* name;
};

// The 15 disk types the repo has a CPU decoder for, plus MXFP4 which has traits but no decoder.
const PairCase kRouted[] = {
    {DiskQuantType::F16, "F16"},       {DiskQuantType::BF16, "BF16"},
    {DiskQuantType::F8_E4M3, "F8_E4M3"}, {DiskQuantType::Q8_0, "Q8_0"},
    {DiskQuantType::Q6_K, "Q6_K"},     {DiskQuantType::Q5_K, "Q5_K"},
    {DiskQuantType::Q4_K, "Q4_K"},     {DiskQuantType::Q4_0, "Q4_0"},
    {DiskQuantType::Q4_1, "Q4_1"},     {DiskQuantType::IQ4_XS, "IQ4_XS"},
    {DiskQuantType::IQ4_NL, "IQ4_NL"}, {DiskQuantType::IQ3_XXS, "IQ3_XXS"},
    {DiskQuantType::IQ2_S, "IQ2_S"},   {DiskQuantType::Q3_K, "Q3_K"},
    {DiskQuantType::Q2_K, "Q2_K"},
};

void test_routing_table() {
    const TensorRole dense_roles[] = {TensorRole::DenseProj, TensorRole::SharedExpert, TensorRole::VocabHead,
                                      TensorRole::MtpDraft};
    for (const PairCase& c : kRouted) {
        for (TensorRole role : dense_roles) {
            RouteRequest req;
            req.role = role;
            req.disk = c.disk;
            req.rows = kRows;
            req.cols = kCols;
            const RouteDecision d = route_native_format(req);
            VJ_CHECK(d.ok());
            VJ_CHECK(d.format == NativeFormat::VJ_Q8_DP4A);
            VJ_CHECK(d.vram_bytes == VramBudgetPlanner::estimate_bytes(NativeFormat::VJ_Q8_DP4A, c.disk, kRows, kCols));
            VJ_CHECK(d.lossless == (c.disk == DiskQuantType::Q8_0));
            VJ_CHECK(!d.reason.empty());
            VJ_CHECK(d.reason.find(native_format_name(NativeFormat::VJ_Q8_DP4A)) != std::string::npos);
            VJ_CHECK(d.reason.find(c.name) != std::string::npos);
        }

        RouteRequest routed;
        routed.role = TensorRole::RoutedMoE;
        routed.disk = c.disk;
        routed.rows = kRows;
        routed.cols = kCols;
        const RouteDecision d = route_native_format(routed);
        VJ_CHECK(d.ok());
        VJ_CHECK(d.format == NativeFormat::VJ_Q4_DOT8);
        VJ_CHECK(d.lossless == native_represents_losslessly(NativeFormat::VJ_Q4_DOT8, c.disk));
        VJ_CHECK(d.vram_bytes == VramBudgetPlanner::estimate_bytes(NativeFormat::VJ_Q4_DOT8, c.disk, kRows, kCols));
    }

    // Lossless transcode set: the fast paths of repack_to_vj_q8 / repack_to_vj_q4_dot8 plus the byte
    // permutation into VJ_IQ_PACKED.
    VJ_CHECK(native_represents_losslessly(NativeFormat::VJ_Q8_DP4A, DiskQuantType::Q8_0));
    VJ_CHECK(native_represents_losslessly(NativeFormat::VJ_Q8_DP4A, DiskQuantType::Q2_0));
    VJ_CHECK(!native_represents_losslessly(NativeFormat::VJ_Q8_DP4A, DiskQuantType::Q6_K));
    VJ_CHECK(!native_represents_losslessly(NativeFormat::VJ_Q8_DP4A, DiskQuantType::Q4_K));
    VJ_CHECK(native_represents_losslessly(NativeFormat::VJ_Q4_DOT8, DiskQuantType::Q4_0));
    VJ_CHECK(!native_represents_losslessly(NativeFormat::VJ_Q4_DOT8, DiskQuantType::Q4_K));
    VJ_CHECK(native_represents_losslessly(NativeFormat::VJ_IQ_PACKED, DiskQuantType::IQ2_S));
    VJ_CHECK(native_represents_losslessly(NativeFormat::VJ_IQ_PACKED, DiskQuantType::IQ3_XXS));
    VJ_CHECK(native_represents_losslessly(NativeFormat::VJ_IQ_PACKED, DiskQuantType::IQ4_XS));
}

void test_refusals() {
    // MXFP4 carries traits but no CPU block decoder: refused by name, never requantised.
    RouteRequest req;
    req.role = TensorRole::RoutedMoE;
    req.disk = DiskQuantType::MXFP4;
    req.rows = 4;
    req.cols = 128;
    RouteDecision d = route_native_format(req);
    VJ_CHECK(!d.ok() && d.status == RouteStatus::Refused);
    VJ_CHECK(d.reason.find("MXFP4") != std::string::npos);
    VJ_CHECK(d.reason.find("decoder") != std::string::npos);
    VJ_CHECK(d.vram_bytes == 0);

    // Role Other has no native projection format.
    RouteRequest other;
    other.role = TensorRole::Other;
    other.disk = DiskQuantType::F16;
    other.rows = 4;
    other.cols = 128;
    d = route_native_format(other);
    VJ_CHECK(!d.ok());
    VJ_CHECK(d.reason.find("Other") != std::string::npos);

    // Row width must be a multiple of the 32-value quant block and of the disk block (256 for K-quants).
    RouteRequest narrow;
    narrow.role = TensorRole::DenseProj;
    narrow.disk = DiskQuantType::Q4_K;
    narrow.rows = 4;
    narrow.cols = 64;
    d = route_native_format(narrow);
    VJ_CHECK(!d.ok());
    VJ_CHECK(d.reason.find("256") != std::string::npos);

    RouteRequest unaligned;
    unaligned.role = TensorRole::DenseProj;
    unaligned.disk = DiskQuantType::F16;
    unaligned.rows = 4;
    unaligned.cols = 100;
    d = route_native_format(unaligned);
    VJ_CHECK(!d.ok());
    VJ_CHECK(d.reason.find("32") != std::string::npos);

    RouteRequest empty;
    empty.role = TensorRole::DenseProj;
    empty.disk = DiskQuantType::F16;
    d = route_native_format(empty);
    VJ_CHECK(!d.ok());
}

void test_lossless_policy_and_budget() {
    // Dense binds exactly one op, so a lossless requirement is unsatisfiable for a Q4_K dense tensor
    // and the refusal says which op cannot hold it.
    RouteRequest dense_q4k;
    dense_q4k.role = TensorRole::DenseProj;
    dense_q4k.disk = DiskQuantType::Q4_K;
    dense_q4k.rows = kRows;
    dense_q4k.cols = kCols;
    dense_q4k.require_lossless = true;
    RouteDecision d = route_native_format(dense_q4k);
    VJ_CHECK(!d.ok());
    VJ_CHECK(d.reason.find("VJ_Q8_DP4A") != std::string::npos);
    VJ_CHECK(d.reason.find("requantise") != std::string::npos);

    // Same pair without the requirement routes, and says it is a requantisation.
    dense_q4k.require_lossless = false;
    d = route_native_format(dense_q4k);
    VJ_CHECK(d.ok() && d.format == NativeFormat::VJ_Q8_DP4A && !d.lossless);
    VJ_CHECK(d.reason.find("requantisation") != std::string::npos);

    // Q8_0 is copied bit-exactly.
    RouteRequest dense_q8;
    dense_q8.role = TensorRole::DenseProj;
    dense_q8.disk = DiskQuantType::Q8_0;
    dense_q8.rows = kRows;
    dense_q8.cols = kCols;
    dense_q8.require_lossless = true;
    d = route_native_format(dense_q8);
    VJ_CHECK(d.ok() && d.lossless);
    VJ_CHECK(d.reason.find("lossless") != std::string::npos);

    // Routed MoE drops VJ_Q4_DOT8 for the lossless plane split when losslessness is required and the
    // disk encoding is a codebook format.
    RouteRequest routed_iq2s;
    routed_iq2s.role = TensorRole::RoutedMoE;
    routed_iq2s.disk = DiskQuantType::IQ2_S;
    routed_iq2s.rows = kRows;
    routed_iq2s.cols = kCols;
    routed_iq2s.require_lossless = true;
    d = route_native_format(routed_iq2s);
    VJ_CHECK(d.ok() && d.format == NativeFormat::VJ_IQ_PACKED && d.lossless);
    VJ_CHECK(d.vram_bytes == VramBudgetPlanner::estimate_bytes(NativeFormat::VJ_IQ_PACKED, DiskQuantType::IQ2_S,
                                                              kRows, kCols));

    // Without the requirement the routed answer mirrors the global decision (VJ_Q4_DOT8).
    routed_iq2s.require_lossless = false;
    d = route_native_format(routed_iq2s);
    VJ_CHECK(d.ok() && d.format == NativeFormat::VJ_Q4_DOT8);

    // Budget: the second candidate is only taken when the first does not fit, and the exact byte
    // figures come from estimate_bytes.
    const uint64_t q4_bytes =
        VramBudgetPlanner::estimate_bytes(NativeFormat::VJ_Q4_DOT8, DiskQuantType::IQ2_S, kRows, kCols);
    const uint64_t iq_bytes =
        VramBudgetPlanner::estimate_bytes(NativeFormat::VJ_IQ_PACKED, DiskQuantType::IQ2_S, kRows, kCols);
    VJ_CHECK(iq_bytes < q4_bytes);

    routed_iq2s.vram_budget_bytes = q4_bytes;
    d = route_native_format(routed_iq2s);
    VJ_CHECK(d.ok() && d.format == NativeFormat::VJ_Q4_DOT8 && d.fits_budget);

    routed_iq2s.vram_budget_bytes = q4_bytes - 1;
    d = route_native_format(routed_iq2s);
    VJ_CHECK(d.ok() && d.format == NativeFormat::VJ_IQ_PACKED);
    VJ_CHECK(d.reason.find("budget") != std::string::npos);

    routed_iq2s.vram_budget_bytes = iq_bytes - 1;
    d = route_native_format(routed_iq2s);
    VJ_CHECK(!d.ok());
    VJ_CHECK(d.reason.find("budget") != std::string::npos);

    // A dense tensor has no second candidate: too small a budget is a refusal, not a silent fallback.
    dense_q8.vram_budget_bytes = 1;
    d = route_native_format(dense_q8);
    VJ_CHECK(!d.ok());
    VJ_CHECK(d.reason.find("VJ_Q8_DP4A") != std::string::npos);
}

void test_nan_guard_direct() {
    // A poisoned FP16 d in a packed plane is zeroed and attributed to the exact tensor.
    const uint32_t cols = 64;
    std::vector<float> src(2 * cols);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(int(i % 13) - 6) * 0.25f;
    PackedVjQ8 q8 = pack_f32_to_vj_q8(src.data(), 2, cols);
    VJ_CHECK(q8.ds.size() == 4);
    const uint16_t keep = q8.ds[0];
    q8.ds[1] = 0x7C00u;  // +inf
    q8.ds[2] = 0x7E01u;  // NaN

    ScaleGuardReport r = guard_scales(q8, TensorRole::DenseProj, "blk.0.attn_q.weight");
    VJ_CHECK(r.poisoned_words == 2);
    VJ_CHECK(r.zeroed_words == 2);
    VJ_CHECK(r.words_scanned == 4);
    VJ_CHECK(!r.clean());
    VJ_CHECK(q8.ds[1] == 0 && q8.ds[2] == 0);
    VJ_CHECK(q8.ds[0] == keep);
    VJ_CHECK(r.tensor == "blk.0.attn_q.weight");
    VJ_CHECK(r.role == TensorRole::DenseProj);
    const std::string text = r.describe();
    VJ_CHECK(text.find("blk.0.attn_q.weight") != std::string::npos);
    VJ_CHECK(text.find("2 of 4") != std::string::npos);

    // A clean plane reports clean and changes nothing.
    ScaleGuardReport clean = guard_scales(q8, TensorRole::RoutedMoE, "blk.1.ffn_down_exps.weight");
    VJ_CHECK(clean.clean());
    VJ_CHECK(clean.describe().find("all finite") != std::string::npos);

    // Interleaved (scale | zero) words: either half non-finite zeroes the whole word, so the block
    // dequantises to zero instead of NaN.
    std::vector<uint32_t> dm = {0x3C003C00u, (0x7C00u << 16) | 0x3C00u, 0x0000FC00u, 0x38003800u};
    ScaleGuardReport pr;
    pr.tensor = "blk.2.ffn_gate_exps.weight";
    const uint64_t zeroed = guard_fp16_scale_pairs(dm.data(), dm.size(), &pr);
    VJ_CHECK(zeroed == 2);
    VJ_CHECK(dm[0] == 0x3C003C00u && dm[3] == 0x38003800u);
    VJ_CHECK(dm[1] == 0 && dm[2] == 0);
    VJ_CHECK(pr.poisoned_words == 2 && pr.words_scanned == 4);

    // Strided d words (the VJ_IQ_PACKED scale plane layout).
    std::vector<uint8_t> plane(12, 0x11);  // three blocks of four bytes, d at the front of each
    std::memcpy(plane.data() + 4, "\x00\x7C", 2);  // block 1 d = +inf
    ScaleGuardReport sr;
    sr.tensor = "blk.3.attn_k.weight";
    VJ_CHECK(guard_fp16_scales_strided(plane.data(), 3, 4, &sr) == 1);
    VJ_CHECK(plane[4] == 0 && plane[5] == 0);
    VJ_CHECK(plane[0] == 0x11 && plane[8] == 0x11);
    VJ_CHECK(sr.words_scanned == 3);
}

void put_u16(std::vector<uint8_t>& b, size_t at, uint16_t v) { std::memcpy(b.data() + at, &v, 2); }

void test_nan_guard_through_registry() {
    // Q8_0 disk block with a +inf scale: the loader path (UnpackerRegistry::convert) scrubs it and
    // reports the tensor by name, so no caller can forget the guard.
    std::vector<uint8_t> q8_disk(34, 0);
    put_u16(q8_disk, 0, 0x7C00u);
    for (int i = 0; i < 32; ++i) q8_disk[2 + i] = static_cast<uint8_t>(i - 16);

    NativeTensor out;
    std::string err;
    const std::string name = "blk.4.attn_output.weight";
    VJ_CHECK(UnpackerRegistry::instance().convert(DiskQuantType::Q8_0, q8_disk.data(), q8_disk.size(), 1, 32, out,
                                                 &err, TensorRole::DenseProj, &name));
    VJ_CHECK(err.empty());
    VJ_CHECK(out.format == NativeFormat::VJ_Q8_DP4A);
    VJ_CHECK(out.q8.ds.size() == 1 && out.q8.ds[0] == 0);
    VJ_CHECK(out.scale_guard.poisoned_words == 1);
    VJ_CHECK(out.scale_guard.tensor == name);
    VJ_CHECK(out.scale_guard.role == TensorRole::DenseProj);
    VJ_CHECK(out.scale_guard.describe().find(name) != std::string::npos);

    // Q4_0 is transcoded losslessly into VJ_Q4_DOT8, so the scrub has to reach the skewed device image
    // too: the uploaded ds plane must carry the zeroed word.
    std::vector<uint8_t> q4_disk(18, 0);
    put_u16(q4_disk, 0, 0x7E00u);  // NaN
    std::memset(q4_disk.data() + 2, 0x88, 16);
    NativeTensor q4;
    std::string q4err;
    VJ_CHECK(UnpackerRegistry::instance().convert(DiskQuantType::Q4_0, q4_disk.data(), q4_disk.size(), 1, 32, q4,
                                                 &q4err));
    VJ_CHECK(q4err.empty());
    VJ_CHECK(q4.format == NativeFormat::VJ_Q4_DOT8);
    VJ_CHECK(q4.scale_guard.poisoned_words == 1);
    VJ_CHECK(q4.q4.ds.size() == 1 && q4.q4.ds[0] == 0);
    const size_t ds_bytes = static_cast<size_t>(q4.rows) * q4.ds_layout.stride_bytes;
    VJ_CHECK(q4.device_image.size() == static_cast<size_t>(q4.rows) * q4.qs_layout.stride_bytes + ds_bytes);
    VJ_CHECK(q4.device_image[static_cast<size_t>(q4.rows) * q4.qs_layout.stride_bytes] == 0);
    VJ_CHECK(q4.device_image[static_cast<size_t>(q4.rows) * q4.qs_layout.stride_bytes + 1] == 0);

    // Codebook format: the VJ_IQ_PACKED scale plane keeps the disk d words, strided.
    std::vector<uint8_t> iq_disk(18, 0);
    put_u16(iq_disk, 0, 0x7C00u);
    std::memset(iq_disk.data() + 2, 0x11, 16);
    NativeTensor iq;
    std::string iqerr;
    VJ_CHECK(UnpackerRegistry::instance().convert(DiskQuantType::IQ4_NL, iq_disk.data(), iq_disk.size(), 1, 32, iq,
                                                 &iqerr));
    VJ_CHECK(iqerr.empty());
    VJ_CHECK(iq.format == NativeFormat::VJ_IQ_PACKED);
    VJ_CHECK(iq.scale_guard.poisoned_words == 1);
    VJ_CHECK(iq.scale_guard.words_scanned == 1);
    VJ_CHECK(iq.iq.scale_plane.size() == 2 && iq.iq.scale_plane[0] == 0 && iq.iq.scale_plane[1] == 0);

    // A clean tensor passes and reports zero poisoned words.
    std::vector<uint8_t> good(34, 0);
    put_u16(good, 0, 0x3C00u);
    NativeTensor ok_tensor;
    VJ_CHECK(UnpackerRegistry::instance().convert(DiskQuantType::Q8_0, good.data(), good.size(), 1, 32, ok_tensor));
    VJ_CHECK(ok_tensor.scale_guard.clean());
    VJ_CHECK(ok_tensor.scale_guard.tensor.empty());
}

std::string temp_table(uint64_t bytes) {
    std::string pattern = (std::filesystem::temp_directory_path() / "vj_streamer_XXXXXX").string();
    char* tmpl = pattern.data();
    const int fd = ::mkstemp(tmpl);
    VJ_CHECK(fd >= 0);
    std::vector<uint8_t> data(bytes);
    for (uint64_t i = 0; i < bytes; ++i) data[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
    VJ_CHECK(::write(fd, data.data(), bytes) == static_cast<ssize_t>(bytes));
    ::close(fd);
    return std::string(tmpl);
}

std::vector<uint8_t> plain_read(const std::string& path, uint64_t offset, uint64_t bytes) {
    FILE* f = std::fopen(path.c_str(), "rb");
    VJ_CHECK(f != nullptr);
    VJ_CHECK(std::fseek(f, static_cast<long>(offset), SEEK_SET) == 0);
    std::vector<uint8_t> out(bytes);
    VJ_CHECK(std::fread(out.data(), 1, bytes, f) == bytes);
    std::fclose(f);
    return out;
}

void test_streamer() {
    const uint64_t row_bytes = 257;  // deliberately not a page multiple
    const uint64_t rows = 64;
    const std::string path = temp_table(row_bytes * rows);

    const uint64_t live0 = EngramStreamer::mappings_live();
    const uint64_t created0 = EngramStreamer::mappings_created();

    EngramStreamer::Options opt;
    opt.chunk_bytes = 4096;
    opt.window_bytes = 8192;  // forces eviction while the whole table is prefetched

    {
        EngramStreamer a(path, row_bytes * rows, row_bytes, opt);
        VJ_CHECK(a.ok());
        VJ_CHECK(a.error().empty());
        VJ_CHECK(a.rows() == rows);
        VJ_CHECK(a.row_bytes() == row_bytes);
        VJ_CHECK(a.table_bytes() == row_bytes * rows);

        // One mapping for the table, established by the first handle.
        VJ_CHECK(EngramStreamer::mappings_live() == live0 + 1);
        VJ_CHECK(EngramStreamer::mappings_created() == created0 + 1);
        VJ_CHECK(a.mapping_refs() == 1);
        const uint8_t* base_a = a.data();
        VJ_CHECK(base_a != nullptr);

        // The second handle reuses it: no second mmap, same base, refcount 2.
        EngramStreamer b(path, row_bytes * rows, row_bytes, opt);
        VJ_CHECK(b.ok());
        VJ_CHECK(EngramStreamer::mappings_created() == created0 + 1);
        VJ_CHECK(EngramStreamer::mappings_live() == live0 + 1);
        VJ_CHECK(a.mapping_refs() == 2);
        VJ_CHECK(b.data() == base_a);

        // Bytes served through the mapping are the bytes in the file.
        for (uint64_t r : {uint64_t(0), uint64_t(1), uint64_t(17), rows - 1}) {
            const std::vector<uint8_t> expect = plain_read(path, r * row_bytes, row_bytes);
            const uint8_t* got = b.row(r);
            VJ_CHECK(got != nullptr);
            VJ_CHECK(std::memcmp(got, expect.data(), row_bytes) == 0);
        }
        VJ_CHECK(a.row(rows) == nullptr);

        // Bounded chunked prefetch: whole-table coverage, chunk-sized steps, window enforced.
        const uint64_t covered = a.prefetch_rows(0, rows);
        VJ_CHECK(covered == row_bytes * rows);
        VJ_CHECK(a.stats().bytes_prefetched == row_bytes * rows);
        VJ_CHECK(a.stats().prefetch_calls == 1);
        VJ_CHECK(a.stats().chunks_touched == (row_bytes * rows + opt.chunk_bytes - 1) / opt.chunk_bytes);
        VJ_CHECK(a.stats().chunks_evicted > 0);
        VJ_CHECK(a.stats().hint_bytes > 0);

        // A hot row stays readable after eviction (the page cache is not dropped, only the PTEs).
        const std::vector<uint8_t> expect = plain_read(path, 9 * row_bytes, row_bytes);
        VJ_CHECK(std::memcmp(a.row(9), expect.data(), row_bytes) == 0);

        // Partial requests clamp to the table.
        VJ_CHECK(a.prefetch_bytes(row_bytes * rows - 100, 4096) == 100);
        VJ_CHECK(a.prefetch_bytes(row_bytes * rows, 4096) == 0);
        VJ_CHECK(a.prefetch_rows(rows, 4) == 0);

        // Dropping one handle keeps the mapping for the other.
        {
            EngramStreamer drops(path, row_bytes * rows, row_bytes, opt);
            VJ_CHECK(drops.ok() && a.mapping_refs() == 3);
        }
        VJ_CHECK(a.mapping_refs() == 2);
        VJ_CHECK(EngramStreamer::mappings_live() == live0 + 1);
    }
    // Both handles are gone: the process mapping is gone with them.
    VJ_CHECK(EngramStreamer::mappings_live() == live0);
    VJ_CHECK(EngramStreamer::mappings_created() == created0 + 1);

    // Geometry and file errors are reported, never thrown.
    {
        EngramStreamer bad_geom(path, row_bytes * rows + 1, row_bytes, opt);
        VJ_CHECK(!bad_geom.ok());
        VJ_CHECK(!bad_geom.error().empty());
        VJ_CHECK(bad_geom.row(0) == nullptr);

        EngramStreamer too_big(path, row_bytes * rows * 4, row_bytes, opt);
        VJ_CHECK(!too_big.ok());
        VJ_CHECK(too_big.error().find("regular file") != std::string::npos);

        EngramStreamer missing((std::filesystem::temp_directory_path() / "vj_streamer_does_not_exist_4242").string(), 4096, 1024, opt);
        VJ_CHECK(!missing.ok());
        VJ_CHECK(!missing.error().empty());
    }
    std::remove(path.c_str());
}

} // namespace

int main() {
    test_routing_table();
    test_refusals();
    test_lossless_policy_and_budget();
    test_nan_guard_direct();
    test_nan_guard_through_registry();
    test_streamer();
    std::printf("test_quant_role_routing: routing table, refusals, NaN guard and streamer OK\n");
    return 0;
}
