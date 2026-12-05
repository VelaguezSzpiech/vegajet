// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_weight_upload.hpp"

#include "core/host_tiering.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace vegajet::vmengine {

namespace {

template <class T>
void append(TensorImage& img, const std::vector<T>& plane) {
    img.plane_off.push_back(img.bytes.size());
    const auto* p = reinterpret_cast<const uint8_t*>(plane.data());
    img.bytes.insert(img.bytes.end(), p, p + plane.size() * sizeof(T));
}

std::string sibling(const std::string& path, uint32_t s) {  // "<stem>-00001-of-0000N<ext>" -> shard s (0-based)
    const size_t slash = path.find_last_of('/');
    const size_t base = slash == std::string::npos ? 0 : slash + 1;
    for (size_t i = path.size(); i-- > base;) {
        if (i + 15 > path.size()) continue;
        bool ok = path[i] == '-' && path.compare(i + 6, 4, "-of-") == 0;
        for (size_t k : {1, 2, 3, 4, 5, 10, 11, 12, 13, 14}) ok = ok && path[i + k] >= '0' && path[i + k] <= '9';
        if (!ok) continue;
        char idx[16];
        std::snprintf(idx, sizeof idx, "%05u", s + 1);
        std::string sib = path;
        sib.replace(i + 1, 5, idx);
        return sib;
    }
    return std::string();
}

}  // namespace

uint64_t disk_row_bytes(uint32_t disk_type, uint64_t cols) {
    return quant::DecoderRegistry::instance().row_bytes(static_cast<quant::DiskQuantType>(disk_type), cols);
}

bool device_image(quant::NativeFormat fmt, uint32_t disk_type, const uint8_t* src, uint64_t rows, uint64_t cols,
                  bool projection, TensorImage* out, std::string* why) {
    const auto t = static_cast<quant::DiskQuantType>(disk_type);
    *out = TensorImage{};
    try {
        if (!projection) {
            std::vector<float> f(rows * cols);
            if (t == quant::DiskQuantType::F32) {
                std::memcpy(f.data(), src, f.size() * 4);
            } else {
                const uint64_t rb = disk_row_bytes(disk_type, cols);
                if (!rb) throw std::invalid_argument("no CPU decoder for ggml type " + std::to_string(disk_type));
                for (uint64_t r = 0; r < rows; ++r)
                    if (!quant::DecoderRegistry::instance().decode_row_f32(t, src + r * rb, f.data() + r * cols, cols))
                        throw std::invalid_argument("row decode failed");
            }
            append(*out, f);
            return true;
        }
        const auto R = static_cast<uint32_t>(rows), C = static_cast<uint32_t>(cols);
        switch (fmt) {
            case quant::NativeFormat::VJ_Q8_DP4A: {
                const auto p = quant::repack_to_vj_q8(t, src, R, C);
                append(*out, p.qs);
                append(*out, p.ds);
                return true;
            }
            case quant::NativeFormat::VJ_Q4_DOT8: {
                const auto p = quant::repack_to_vj_q4_dot8(t, src, R, C);
                append(*out, p.qs);
                append(*out, p.ds);
                return true;
            }
            case quant::NativeFormat::VJ_Q4_A8: {
                const auto p = quant::repack_to_vj_q4_a8(t, src, R, C);
                append(*out, p.qs);
                append(*out, p.dm);
                return true;
            }
            case quant::NativeFormat::VJ_Q3_DOT8:
            case quant::NativeFormat::VJ_Q2_DOT8: {
                const auto p = quant::repack_to_vj_sub4(t, src, R, C, fmt, quant::sub4_group_for(rows, cols));
                append(*out, p.qs);
                append(*out, p.dm);
                return true;
            }
            case quant::NativeFormat::VJ_IQ_PACKED: {
                if (!quant::iq_block_segments(t).empty()) {
                    const auto p = quant::repack_to_vj_iq(t, src, R, C);
                    append(*out, p.scale_plane);
                    append(*out, p.sign_plane);
                    append(*out, p.index_plane);
                } else {  // streamed as stored
                    const uint64_t rb = disk_row_bytes(disk_type, cols);
                    if (!rb) throw std::invalid_argument("ggml type " + std::to_string(disk_type) + " has no row size");
                    out->plane_off.push_back(0);
                    out->bytes.assign(src, src + rb * rows);
                }
                return true;
            }
            default: break;
        }
        if (why) *why = std::string("no device image for ") + quant::native_format_name(fmt);
        return false;
    } catch (const std::exception& e) {
        if (why) *why = e.what();
        return false;
    }
}

bool WeightStreamer::open(const std::string& artifact, std::string* why) {
    if (!open_split_set(artifact, file_, why)) return false;
    const uint32_t n = std::max(1u, file_.split_count());
    shard_path_.assign(n, artifact);
    shard_data_.assign(n, file_.data_offset());
    for (uint32_t s = 1; s < n; ++s) {
        shard_path_[s] = sibling(artifact, s);
        GgufFile g;
        if (shard_path_[s].empty() || !g.open(shard_path_[s])) {
            if (why) *why = "cannot open shard " + std::to_string(s + 1) + " of " + artifact;
            return false;
        }
        shard_data_[s] = g.data_offset();
    }
    for (size_t i = 0; i < file_.tensors().size(); ++i) idx_[file_.tensors()[i].name] = i;
    return true;
}

const GgufTensorInfo* WeightStreamer::find(const std::string& name) const {
    const auto it = idx_.find(name);
    return it == idx_.end() ? nullptr : &file_.tensors()[it->second];
}

bool WeightStreamer::locate(const std::string& name, std::string* path, uint64_t* offset) const {
    const GgufTensorInfo* t = find(name);
    if (!t || t->shard >= shard_path_.size()) return false;
    *path = shard_path_[t->shard];
    *offset = shard_data_[t->shard] + t->offset;
    return true;
}

bool WeightStreamer::image(const std::string& name, quant::NativeFormat fmt, bool projection, uint64_t r0, uint64_t r1,
                           TensorImage* out, std::string* why, uint64_t c0, uint64_t c1) {
    const GgufTensorInfo* t = find(name);
    if (!t) {
        if (why) *why = name + " is not in the artifact";
        return false;
    }
    const uint64_t cols = t->ne[0];
    const uint64_t rb = disk_row_bytes(t->type, cols);
    if (!rb || r1 <= r0) {
        if (why) *why = name + ": unsupported row geometry";
        return false;
    }
    const uint64_t len = (r1 - r0) * rb;
    const uint64_t cap = (len + (2ull << 20) - 1) & ~((2ull << 20) - 1);
    void* raw = std::aligned_alloc(2ull << 20, cap);
    if (!raw) {
        if (why) *why = "out of host memory reading " + name;
        return false;
    }
    std::unique_ptr<uint8_t, void (*)(void*)> buf(static_cast<uint8_t*>(raw), std::free);
    tier::StreamReader rd(shard_path_[t->shard]);
    std::string e;
    if (!rd.ok(&e) || !rd.read(shard_data_[t->shard] + t->offset + r0 * rb, len, buf.get(), &e)) {
        if (why) *why = name + ": " + e;
        return false;
    }
    {
        const std::lock_guard<std::mutex> g(st_mu_);
        st_.reader = rd.backend_name();
        st_.disk_bytes += len;
    }
    uint64_t out_cols = cols;
    if (c1 > 0) {  // K slice: keep the block range [c0, c1) of every row, in place (the slice is never wider)
        const quant::FormatInfo* fi = quant::DecoderRegistry::instance().find(static_cast<quant::DiskQuantType>(t->type));
        const uint64_t be = fi ? fi->block_elems : 0, bb = fi ? fi->block_bytes : 0;
        // a repacked 32-block target (VJ_Q8_DP4A / VJ_Q4_DOT8 / sub-4 tiers) quantises per 32 decoded values, so a
        // slice on a 32 boundary inside a wider disk block (Q5_K / Q6_K: 256) is cut from the decoded rows instead:
        // byte-identical to the same columns of the whole-row image
        if (be && fmt != quant::NativeFormat::VJ_IQ_PACKED && c1 > c0 && c1 <= cols && (c0 % be || c1 % be) &&
            c0 % 32 == 0 && c1 % 32 == 0) {
            const auto& dec = quant::DecoderRegistry::instance();
            const uint64_t n = c1 - c0, rows = r1 - r0;
            std::vector<float> rowf(cols), sl(rows * n);
            for (uint64_t r = 0; r < rows; ++r) {
                if (!dec.decode_row_f32(static_cast<quant::DiskQuantType>(t->type), buf.get() + r * rb, rowf.data(), cols)) {
                    if (why) *why = name + ": row " + std::to_string(r0 + r) + " cannot be decoded for a 32-aligned K slice";
                    return false;
                }
                std::memcpy(sl.data() + r * n, rowf.data() + c0, n * 4);
            }
            if (!device_image(fmt, 0 /* F32 */, reinterpret_cast<const uint8_t*>(sl.data()), rows, n, projection, out, &e)) {
                if (why) *why = name + ": " + e;
                return false;
            }
            const std::lock_guard<std::mutex> g(st_mu_);
            ++st_.tensors;
            st_.image_bytes += out->bytes.size();
            return true;
        }
        if (!be || c1 <= c0 || c1 > cols || c0 % be || c1 % be) {
            if (why) *why = name + ": column slice [" + std::to_string(c0) + ", " + std::to_string(c1) +
                            ") is not aligned to the " + std::to_string(be) + "-element disk block";
            return false;
        }
        const uint64_t off = c0 / be * bb, sb = (c1 - c0) / be * bb;
        for (uint64_t r = 0; r < r1 - r0; ++r) std::memmove(buf.get() + r * sb, buf.get() + r * rb + off, sb);
        out_cols = c1 - c0;
    }
    if (!device_image(fmt, t->type, buf.get(), r1 - r0, out_cols, projection, out, &e)) {
        if (why) *why = name + ": " + e;
        return false;
    }
    {
        const std::lock_guard<std::mutex> g(st_mu_);
        ++st_.tensors;
        st_.image_bytes += out->bytes.size();
    }
    return true;
}

bool WeightStreamer::image_experts(const std::string& name, quant::NativeFormat fmt, uint64_t experts, uint64_t per,
                                   uint64_t r0, uint64_t r1, TensorImage* out, std::string* why, unsigned threads,
                                   uint64_t c0, uint64_t c1) {
    if (!out) return false;
    *out = TensorImage{};
    auto fail = [&](const std::string& m) {
        if (why) *why = m;
        *out = TensorImage{};
        return false;
    };
    if (!experts || !per || r1 <= r0 || r1 > per) return fail(name + ": unsupported expert row geometry");
    if (!find(name)) return fail(name + " is not in the artifact");
    unsigned want = threads ? threads : std::thread::hardware_concurrency();
    if (!want) want = 1;
    if (want > 16) want = 16;
    if (experts < want) want = static_cast<unsigned>(experts);
    const uint64_t batch = 2ull * want;  // bounded memory: at most ~2x `want` part images are alive at once
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint64_t> plane_bytes, cursor;
    uint64_t planes = 0;
    for (uint64_t start = 0; start < experts; start += batch) {
        const uint64_t n = std::min(batch, experts - start);
        std::vector<TensorImage> parts(n);
        std::vector<std::string> errs(n);
        std::vector<char> ok(n, 0);
        std::atomic<uint64_t> next{0};
        auto worker = [&]() {
            for (;;) {
                const uint64_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) return;
                const uint64_t e = start + i;
                ok[i] = image(name, fmt, true, e * per + r0, e * per + r1, &parts[i], &errs[i], c0, c1) ? 1 : 0;
            }
        };
        std::vector<std::thread> pool;
        for (unsigned k = 1; k < want && k < n; ++k) pool.emplace_back(worker);
        worker();  // the calling thread is one of the workers
        for (auto& th : pool) th.join();
        for (uint64_t i = 0; i < n; ++i)  // the first failing expert in order: same message as the serial loop
            if (!ok[i]) return fail(errs[i].empty() ? name + ": expert " + std::to_string(start + i) + " failed" : errs[i]);
        const TensorImage& head = parts[0];
        const uint64_t np = head.plane_off.empty() ? 1 : head.plane_off.size();
        if (plane_bytes.empty()) {  // plane geometry, taken from the first expert, is the same for every expert
            uint64_t off = 0;
            for (uint64_t pl = 0; pl < np; ++pl) {
                const uint64_t b = pl < head.plane_off.size() ? head.plane_off[pl] : 0;
                const uint64_t e = pl + 1 < np ? head.plane_off[pl + 1] : head.bytes.size();
                plane_bytes.push_back(e - b);
                out->plane_off.push_back(off);
                off += (e - b) * experts;
            }
            out->bytes.assign(off, 0);
            cursor = out->plane_off;
            planes = np;
        }
        for (uint64_t i = 0; i < n; ++i) {  // plane by plane, in expert order: the serial concatenation
            const TensorImage& p = parts[i];
            if ((p.plane_off.empty() ? 1 : p.plane_off.size()) != planes) return fail(name + ": expert images disagree on the plane count");
            for (uint64_t pl = 0; pl < planes; ++pl) {
                const uint64_t b = pl < p.plane_off.size() ? p.plane_off[pl] : 0;
                const uint64_t e = pl + 1 < planes ? p.plane_off[pl + 1] : p.bytes.size();
                if (e - b != plane_bytes[pl]) return fail(name + ": expert images disagree on a plane size");
                std::memcpy(out->bytes.data() + cursor[pl], p.bytes.data() + b, static_cast<size_t>(e - b));
                cursor[pl] += e - b;
            }
        }
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    {
        const std::lock_guard<std::mutex> g(st_mu_);
        st_.expert_seconds += secs;
    }
    return true;
}

bool WeightStreamer::stage(const TensorImage& img, const std::function<bool(uint64_t, const void*, size_t)>& put,
                           std::string* why) {
    if (!staging_) {
        void* p = std::aligned_alloc(4096, 2 * kStagingChunk);
        if (!p) {
            if (why) *why = "no staging memory";
            return false;
        }
        staging_ = std::unique_ptr<uint8_t, void (*)(void*)>(static_cast<uint8_t*>(p), std::free);
    }
    uint32_t which = 0;
    for (uint64_t off = 0; off < img.bytes.size(); off += kStagingChunk) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(kStagingChunk, img.bytes.size() - off));
        uint8_t* s = staging_.get() + which * kStagingChunk;
        std::memcpy(s, img.bytes.data() + off, n);
        if (!put(off, s, n)) {
            if (why) *why = "upload of a staging chunk failed";
            return false;
        }
        which ^= 1u;
        ++st_.staging_swaps;
        ++st_.chunks;
    }
    return true;
}

}  // namespace vegajet::vmengine
