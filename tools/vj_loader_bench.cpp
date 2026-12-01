// SPDX-License-Identifier: AGPL-3.0-only
#include "core/weight_loader.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <sys/stat.h>
using namespace vegajet::load;
namespace {
uint64_t number(const char* s) {
    const std::string text(s);
    size_t end = 0;
    if (text.empty() || text[0] == '-') throw std::invalid_argument("positive integer required");
    const auto value = std::stoull(text, &end);
    if (!value || end != text.size()) throw std::invalid_argument("positive integer required");
    return value;
}
}
int main(int argc, char** argv) {
    try {
        std::string path;
        uint64_t row_bytes = 1u << 20;
        SourceMode mode = SourceMode::Direct;
        LoaderOptions options; options.slots = 32; options.iodepth = 32; options.queue_capacity = 32;
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--mmap") mode = SourceMode::Mmap;
            else if (arg == "--fallback") options.io.simulate_unavailable = true;
            else if (arg == "--load-only") {} // compatible with the Phase D job vocabulary
            else if ((arg == "--model" || arg == "--row-bytes" || arg == "--slots") && i + 1 < argc) {
                const char* value = argv[++i];
                if (arg == "--model") path = value;
                else if (arg == "--row-bytes") row_bytes = number(value);
                else {
                    const auto n = number(value);
                    if (n > 128) throw std::invalid_argument("slots must be <=128");
                    options.slots = options.iodepth = options.queue_capacity = uint32_t(n);
                }
            } else throw std::invalid_argument("usage: vj_loader_bench --model FILE [--load-only] [--row-bytes N] [--slots N] [--mmap|--fallback]");
        }
        struct stat st{};
        if (path.empty() || stat(path.c_str(), &st) || !S_ISREG(st.st_mode) || st.st_size <= 0)
            throw std::invalid_argument("nonempty regular model file required");
        if (row_bytes > (1ull << 30)) throw std::invalid_argument("row bytes exceed loader bound");
        const uint64_t size = uint64_t(st.st_size);
        uint64_t bytes = 0, reads = 0, fallbacks = 0, checksum = 0, max_arena = 0;
        std::string backend;
        bool direct = true, pinned = true, registered = true;
        double seconds = 0;
        auto run = [&](uint64_t rows, uint64_t stride, uint64_t offset) {
            WeightLoader loader(std::make_unique<RowSource>(path, stride, rows, mode, offset), options);
            std::vector<uint64_t> ids(options.slots);
            const auto start = std::chrono::steady_clock::now();
            for (uint64_t begin = 0; begin < rows; begin += options.slots) {
                const size_t n = size_t(std::min<uint64_t>(options.slots, rows - begin));
                for (size_t i = 0; i < n; ++i) ids[i] = begin + i;
                loader.prefetch(ids.data(), n); loader.wait_idle();
                for (size_t i = 0; i < n; ++i) {
                    const auto view = loader.fetch(ids[i]);
                    // Touch each row outside the I/O engine; an observable value,
                    // not a checksum/validation claim for the model contents.
                    checksum += view.data[0] + view.data[view.bytes - 1];
                }
            }
            seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            bytes += loader.stats().bytes; reads += loader.stats().reads;
            fallbacks += loader.source().fallbacks();
            max_arena = std::max<uint64_t>(max_arena, loader.allocated_bytes());
            backend = loader.backend_name(); direct &= loader.source().direct();
            pinned &= loader.pinned(); registered &= loader.registered();
        };
        const uint64_t rows = size / row_bytes;
        if (rows) run(rows, row_bytes, 0);
        if (size % row_bytes) run(1, size % row_bytes, rows * row_bytes);
        if (bytes != size || seconds <= 0) throw std::runtime_error("benchmark byte accounting/time failed");
        std::cout << std::fixed << std::setprecision(3)
                  << "loader GB/s=" << double(bytes) / seconds / 1e9 << " bytes=" << bytes
                  << " seconds=" << seconds << " reads=" << reads << " backend=" << backend
                  << " direct=" << direct << " registered=" << registered << " pinned=" << pinned
                  << " source_fallbacks=" << fallbacks << " peak_arena_bytes=" << max_arena
                  << " sample_sum=" << checksum << '\n';
        std::cout << "CPU/disk only; mmap/buffered results may include page cache; no GPU/serving qualification.\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << "loader benchmark: " << e.what() << '\n'; return 1; }
}
