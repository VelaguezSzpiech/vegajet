// SPDX-License-Identifier: AGPL-3.0-only
// core/host_tiering against temp files under /tmp: a real 16 MiB mapping walked with W=2 (WILLNEED /
// PAGEOUT log order with the fallback recorded), StreamReader byte-exactness for aligned, unaligned-start
// and unaligned-tail ranges on both the io_uring path and the simulated-unavailable (preadv) path, the
// x16-only bulk H2D selection, and the host / VRAM split for a 122 GiB model on 3 x 32 GiB cards.
#include <filesystem>
#include "core/host_tiering.hpp"
#include "tests/test_common.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace vegajet::tier;

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;

uint8_t pattern(uint64_t i) {
    return static_cast<uint8_t>((i * 31u + (i >> 9) * 7u + (i >> 13) * 131u + (i >> 21)) & 0xFFu);
}

struct TempFile {
    std::string path;
    uint64_t bytes = 0;
    explicit TempFile(uint64_t n) : bytes(n) {
        path = (std::filesystem::temp_directory_path() / "vj-tiering-XXXXXX").string();
        const int fd = mkstemp(path.data());
        VJ_CHECK(fd >= 0);
        std::vector<uint8_t> buf(static_cast<size_t>(std::min<uint64_t>(n, kMiB)));
        for (uint64_t base = 0; base < n; base += buf.size()) {
            const uint64_t take = std::min<uint64_t>(buf.size(), n - base);
            for (uint64_t k = 0; k < take; ++k) buf[static_cast<size_t>(k)] = pattern(base + k);
            VJ_CHECK(write(fd, buf.data(), static_cast<size_t>(take)) == static_cast<ssize_t>(take));
        }
        VJ_CHECK(::close(fd) == 0);
    }
    ~TempFile() { ::unlink(path.c_str()); }
};

std::vector<uint8_t> slurp(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    VJ_CHECK(fd >= 0);
    std::vector<uint8_t> out;
    uint8_t chunk[1 << 16];
    for (;;) {
        const ssize_t n = ::read(fd, chunk, sizeof(chunk));
        VJ_CHECK(n >= 0);
        if (n == 0) break;
        out.insert(out.end(), chunk, chunk + n);
    }
    ::close(fd);
    return out;
}

// ----------------------------------------------------------------- mapping + per-layer madvise window
void test_mapping_and_window_advice() {
    const uint64_t file_bytes = 16 * kMiB;
    TempFile f(file_bytes);
    std::string err;
    HostTable t;
    VJ_CHECK(map_host_table(f.path, &t, &err));
    VJ_CHECK(t.fd >= 0 && t.map != nullptr && t.bytes == file_bytes);
    const std::vector<uint8_t> ref = slurp(f.path);
    VJ_CHECK(ref.size() == file_bytes);
    const uint8_t* p = static_cast<const uint8_t*>(t.map);
    VJ_CHECK(std::memcmp(p, ref.data(), 4096) == 0);
    VJ_CHECK(std::memcmp(p + file_bytes - 4096, ref.data() + file_bytes - 4096, 4096) == 0);

    std::vector<LayerRange> layers;
    for (uint32_t i = 0; i < 6; ++i) layers.push_back(LayerRange{uint64_t(i) * 2 * kMiB, 2 * kMiB});

    WindowAdvisor adv(t.map, t.bytes, layers, 2);
    VJ_CHECK(adv.window() == 2);
    VJ_CHECK(adv.layer_count() == layers.size());
    for (uint32_t i = 0; i < 6; ++i) {
        adv.before_layer(i);
        adv.after_upload(i);
    }
    const size_t walked = adv.log().size();
    adv.before_layer(6);  // out of range: no advice, no log entry
    adv.after_upload(99);
    VJ_CHECK(adv.log().size() == walked);

    const std::vector<AdviceRecord>& log = adv.log();
    VJ_CHECK(log.size() == 17);  // W=2 over 6 layers: 2+2+2+2+2+1 WILLNEED, plus 6 releases
    size_t k = 0;
    Advice release = Advice::PageOut;
    for (uint32_t i = 0; i < 6; ++i) {
        for (uint32_t j = i; j < std::min<uint32_t>(6, i + 2); ++j) {
            VJ_CHECK(k < log.size());
            VJ_CHECK(log[k].layer == j);
            VJ_CHECK(log[k].advice == Advice::WillNeed);
            VJ_CHECK(log[k].err == 0);
            VJ_CHECK(log[k].bytes == 2 * kMiB);
            ++k;
        }
        VJ_CHECK(k < log.size());
        VJ_CHECK(log[k].layer == i);
        VJ_CHECK(log[k].err == 0);
        if (i == 0) {
            release = log[k].advice;
            VJ_CHECK(release == Advice::PageOut || release == Advice::Cold || release == Advice::DontNeed);
            std::printf("  after_upload advice accepted here: %s (fallbacks: %u)\n", advice_name(release),
                        adv.fallback_count());
        }
        VJ_CHECK(log[k].advice == release);
        VJ_CHECK(log[k].bytes == 2 * kMiB);
        ++k;
    }
    VJ_CHECK(k == log.size());
    VJ_CHECK(adv.willneed_bytes() == 11 * 2 * kMiB);
    VJ_CHECK(adv.released_bytes() == 6 * 2 * kMiB);

    WindowAdvisor one(t.map, t.bytes, {layers[0], layers[1]}, 0);
    VJ_CHECK(one.window() == 1);
    one.before_layer(1);
    VJ_CHECK(one.log().size() == 1 && one.log()[0].layer == 1);
    WindowAdvisor huge(t.map, t.bytes, layers, 99);
    VJ_CHECK(huge.window() == kMaxWindow);

    unmap_host_table(&t);
    VJ_CHECK(t.map == nullptr && t.fd == -1 && t.bytes == 0);
    HostTable missing;
    VJ_CHECK(!map_host_table((std::filesystem::temp_directory_path() / "vj-tiering-does-not-exist").string(), &missing, &err));
    VJ_CHECK(missing.map == nullptr && missing.fd == -1 && !err.empty());
}

// ------------------------------------------------------------------------------------ stream reader
void test_stream_reader() {
    const uint64_t file_bytes = 6 * kMiB + 1234;
    TempFile f(file_bytes);
    const std::vector<uint8_t> ref = slurp(f.path);
    VJ_CHECK(ref.size() == file_bytes);
    uint8_t* buf = static_cast<uint8_t*>(
        std::aligned_alloc(static_cast<size_t>(kStreamChunkBytes), 8 * static_cast<size_t>(kStreamChunkBytes)));
    VJ_CHECK(buf != nullptr);

    struct Range {
        uint64_t offset;
        uint64_t len;
        const char* what;
    };
    const Range ranges[] = {
        {0, 2 * kMiB, "aligned"},
        {2 * kMiB, 4 * kMiB, "aligned multi-chunk"},
        {3 * 4096 + 777, kMiB + 13, "unaligned start"},
        {5 * 4096, file_bytes - 5 * 4096 - 1234, "unaligned tail"},
        {file_bytes - 5000, 5000, "ends exactly at eof"},
        {8192 + 5, 100, "tiny inside one page"},
    };

    for (int pass = 0; pass < 2; ++pass) {
        StreamReaderOptions opt;
        opt.simulate_unavailable = pass == 1;
        StreamReader sr(f.path, opt);
        std::string why;
        VJ_CHECK(sr.ok(&why));
        const std::string backend(sr.backend_name());
        std::printf("  StreamReader [%s]: %s direct=%d note=%s\n", pass ? "simulated-unavailable" : "auto",
                    backend.c_str(), sr.direct_io() ? 1 : 0,
                    sr.direct_note().empty() ? "-" : sr.direct_note().c_str());
        VJ_CHECK(sr.file_bytes() == file_bytes);
        if (pass == 1) {
            VJ_CHECK(backend == "preadv+O_DIRECT" || backend == "preadv");
            VJ_CHECK(sr.backend_error().find("simulated") != std::string::npos);
        } else {
            VJ_CHECK(backend == "io_uring+O_DIRECT" || backend == "io_uring");
        }

        uint64_t total = 0;
        for (const Range& r : ranges) {
            std::memset(buf, 0xCD, static_cast<size_t>(r.len + 4096));
            std::string err;
            VJ_CHECK(sr.read(r.offset, r.len, buf, &err));
            if (std::memcmp(buf, ref.data() + r.offset, static_cast<size_t>(r.len)) != 0) {
                std::fprintf(stderr, "mismatch: %s range %llu+%llu\n", r.what,
                             static_cast<unsigned long long>(r.offset), static_cast<unsigned long long>(r.len));
                VJ_CHECK(false);
            }
            total += r.len;
        }
        VJ_CHECK(sr.bytes_read() == total);
        const StreamStats st = sr.stats();
        std::printf("  %s: %llu bytes, %llu chunks (%llu direct, %llu bounce), %llu uring, %llu preadv\n",
                    backend.c_str(), static_cast<unsigned long long>(st.bytes),
                    static_cast<unsigned long long>(st.chunks), static_cast<unsigned long long>(st.direct_chunks),
                    static_cast<unsigned long long>(st.bounce_chunks),
                    static_cast<unsigned long long>(st.uring_chunks),
                    static_cast<unsigned long long>(st.preadv_chunks));
        VJ_CHECK(st.direct_chunks > 0 && st.bounce_chunks > 0);
        if (pass == 0) VJ_CHECK(st.uring_chunks > 0 && st.preadv_chunks == 0);
        else VJ_CHECK(st.uring_chunks == 0 && st.preadv_chunks > 0);

        std::string err;
        VJ_CHECK(!sr.read(0, 4096, buf + 1, &err));  // destination must be 2 MiB aligned
        VJ_CHECK(err.find("2 MiB") != std::string::npos);
        VJ_CHECK(!sr.read(file_bytes - 10, 100, buf, &err));  // beyond the end
    }
    std::free(buf);
}

// -------------------------------------------------------------------------------------- bulk H2D links
void test_bulk_gpus() {
    VJ_CHECK(bulk_h2d_gpus({}).empty());
    const std::vector<GpuLink> mixed{{0, 16, "wide-a"}, {1, 8, "narrow-b"}, {2, 16, "wide-c"}};
    VJ_CHECK(bulk_h2d_gpus(mixed) == std::vector<uint32_t>({0, 2}));
    const std::vector<GpuLink> narrow{{0, 8, "narrow-a"}, {1, 8, "narrow-b"}};
    VJ_CHECK(bulk_h2d_gpus(narrow) == std::vector<uint32_t>({0, 1}));  // no x16: everything joins
    const std::vector<GpuLink> gen3{{0, 12, "x12"}, {1, 16, "x16"}};
    VJ_CHECK(bulk_h2d_gpus(gen3) == std::vector<uint32_t>({1}));
    const std::vector<GpuLink> single{{7, 16, "only"}};
    VJ_CHECK(bulk_h2d_gpus(single) == std::vector<uint32_t>({7}));
}

// ------------------------------------------------------------------------------------------ tier plan
void test_plan() {
    const TieringPlan big = plan_tiering(122 * kGiB, 3 * 32 * kGiB, 64 * kGiB, 8 * kGiB, 256 * kMiB);
    std::printf("  122 GiB on 96 GiB vram: vram %llu GiB, host %llu GiB, window %u\n",
                static_cast<unsigned long long>(big.vram_resident_bytes / kGiB),
                static_cast<unsigned long long>(big.host_resident_bytes / kGiB), big.window);
    VJ_CHECK(!big.fits_vram);
    VJ_CHECK(big.vram_resident_bytes == 96 * kGiB);
    VJ_CHECK(big.host_resident_bytes == 26 * kGiB);
    VJ_CHECK(big.fits_host_ram);
    VJ_CHECK(big.window >= 1 && big.window <= kMaxWindow);
    VJ_CHECK(big.window_bytes == big.window * (256 * kMiB));
    VJ_CHECK(big.reason.find("host tier streams") != std::string::npos);

    const TieringPlan fit = plan_tiering(40 * kGiB, 96 * kGiB, 64 * kGiB, 4 * kGiB);
    VJ_CHECK(fit.fits_vram && fit.vram_resident_bytes == 40 * kGiB);
    VJ_CHECK(fit.host_resident_bytes == 0 && fit.window == 0 && fit.window_bytes == 0);

    const TieringPlan tight = plan_tiering(122 * kGiB, 96 * kGiB, 4 * kGiB, 8 * kGiB, 256 * kMiB);
    VJ_CHECK(!tight.fits_host_ram && tight.host_resident_bytes == 26 * kGiB);
    VJ_CHECK(tight.window == (4 * kGiB / 2) / (256 * kMiB) && tight.window == 8);  // half the 4 GiB budget
    VJ_CHECK(tight.window_bytes == 2 * kGiB);
    VJ_CHECK(tight.reason.find("over the host ram budget") != std::string::npos);

    const TieringPlan hot = plan_tiering(122 * kGiB, 96 * kGiB, 64 * kGiB, 100 * kGiB, 256 * kMiB);
    VJ_CHECK(hot.vram_resident_bytes == 100 * kGiB && hot.host_resident_bytes == 22 * kGiB);

    const TieringPlan dflt = plan_tiering(122 * kGiB, 96 * kGiB, 64 * kGiB, 0, 0);
    VJ_CHECK(dflt.layer_bytes == kDefaultLayerBytes && dflt.window >= 1);
}

}  // namespace

int main() {
    std::printf("test_host_tiering: mapping, madvise window, stream reader, bulk H2D, tier plan\n");
    test_mapping_and_window_advice();
    test_stream_reader();
    test_bulk_gpus();
    test_plan();
    std::printf("test_host_tiering: 16 MiB mapping + W=2 advice log, byte-exact io_uring/O_DIRECT and preadv reads "
                "(aligned, unaligned head and tail), x16-only bulk H2D, 122 GiB tier plan OK\nPASS\n");
    return 0;
}
