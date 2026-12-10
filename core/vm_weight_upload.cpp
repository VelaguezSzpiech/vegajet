// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_weight_upload.hpp"

#include "core/host_tiering.hpp"
#include "core/rmsnorm_absorb.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>

#include <malloc.h>
#include <sys/mman.h>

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

bool k_slice_ok(quant::NativeFormat fmt, uint32_t disk_type, uint64_t cols, uint64_t c0, uint64_t c1, std::string* why) {
    const uint32_t unit = quant::native_k_unit(fmt, static_cast<quant::DiskQuantType>(disk_type));
    if (c1 <= c0 || c1 > cols) {
        if (why) *why = "K slice [" + std::to_string(c0) + ", " + std::to_string(c1) + ") of a " + std::to_string(cols) +
                        "-column row is empty or out of range";
        return false;
    }
    if (!unit || c0 % unit || c1 % unit) {
        if (why) *why = "K slice [" + std::to_string(c0) + ", " + std::to_string(c1) + ") is not whole " +
                        std::to_string(unit) + "-column units of its " + quant::native_format_name(fmt) + " image";
        return false;
    }
    return true;
}

bool device_image(quant::NativeFormat fmt, uint32_t disk_type, const uint8_t* src, uint64_t rows, uint64_t cols,
                  bool projection, TensorImage* out, std::string* why, const float* diag_gamma,
                  uint64_t diag_gamma_len, uint64_t diag_gamma_off) {
    const auto t = static_cast<quant::DiskQuantType>(disk_type);
    *out = TensorImage{};
    const bool fold_gamma = (diag_gamma != nullptr && diag_gamma_len > 0);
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
            if (fold_gamma)
                rmsnorm_absorb::apply_diag_gamma_rows(f.data(), rows, cols, diag_gamma, diag_gamma_len, diag_gamma_off);
            append(*out, f);
            return true;
        }
        std::vector<float> folded_f32;
        const uint8_t* rep_src = src;
        quant::DiskQuantType rep_t = t;
        if (fold_gamma) {
            if (fmt == quant::NativeFormat::VJ_IQ_PACKED)
                throw std::invalid_argument("cannot fold RMSNorm gamma into lossless VJ_IQ_PACKED");
            folded_f32.resize(rows * cols);
            if (t == quant::DiskQuantType::F32) {
                std::memcpy(folded_f32.data(), src, folded_f32.size() * 4);
            } else {
                const uint64_t rb = disk_row_bytes(disk_type, cols);
                if (!rb) throw std::invalid_argument("no CPU decoder for ggml type " + std::to_string(disk_type));
                for (uint64_t r = 0; r < rows; ++r)
                    if (!quant::DecoderRegistry::instance().decode_row_f32(t, src + r * rb, folded_f32.data() + r * cols, cols))
                        throw std::invalid_argument("row decode failed for RMSNorm diagonal absorption");
            }
            rmsnorm_absorb::apply_diag_gamma_rows(folded_f32.data(), rows, cols, diag_gamma, diag_gamma_len, diag_gamma_off);
            rep_src = reinterpret_cast<const uint8_t*>(folded_f32.data());
            rep_t = quant::DiskQuantType::F32;
        }
        const auto R = static_cast<uint32_t>(rows), C = static_cast<uint32_t>(cols);
        switch (fmt) {
            case quant::NativeFormat::VJ_Q8_DP4A: {
                const auto p = quant::repack_to_vj_q8(rep_t, rep_src, R, C);
                append(*out, p.qs);
                append(*out, p.ds);
                return true;
            }
            case quant::NativeFormat::VJ_Q4_DOT8: {
                const auto p = quant::repack_to_vj_q4_dot8(rep_t, rep_src, R, C);
                append(*out, p.qs);
                append(*out, p.ds);
                return true;
            }
            case quant::NativeFormat::VJ_Q4_A8: {
                const auto p = quant::repack_to_vj_q4_a8(rep_t, rep_src, R, C);
                append(*out, p.qs);
                append(*out, p.dm);
                return true;
            }
            case quant::NativeFormat::VJ_Q3_DOT8:
            case quant::NativeFormat::VJ_Q2_DOT8: {
                // The same unit the planner cut on: a slice image keeps the whole-row image's affine groups.
                const auto p = quant::repack_to_vj_sub4(rep_t, rep_src, R, C, fmt, quant::native_k_unit(fmt, rep_t));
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
    // The attach builds ~10^5 short-lived MiB-sized images on 16 threads; with glibc's default thresholds each one is
    // mmap()ed or trimmed back and faulted in again (hy4 rank images: 2.4 s -> 0.65 s per 2.8 GiB with these).
    static const bool tuned = [] {
        mallopt(M_MMAP_THRESHOLD, 512 << 20);
        mallopt(M_TRIM_THRESHOLD, 1 << 30);
        return true;
    }();
    (void)tuned;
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
                           TensorImage* out, std::string* why, uint64_t c0, uint64_t c1,
                           const float* diag_gamma, uint64_t diag_gamma_len) {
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
    if (!pre_name_.empty() && name == pre_name_ && r1 * rb <= pre_bytes_ && c1 == 0) {  // preloaded whole rows: no copy
        std::string e;
        if (!device_image(fmt, t->type, front_.p.get() + r0 * rb, r1 - r0, cols, projection, out, &e,
                          diag_gamma, diag_gamma_len, 0)) {
            if (why) *why = name + ": " + e;
            return false;
        }
        const std::lock_guard<std::mutex> g(st_mu_);
        ++st_.tensors;
        st_.image_bytes += out->bytes.size();
        return true;
    }
    const uint64_t cap = (len + (2ull << 20) - 1) & ~((2ull << 20) - 1);
    void* raw = std::aligned_alloc(2ull << 20, cap);
    if (!raw) {
        if (why) *why = "out of host memory reading " + name;
        return false;
    }
    std::unique_ptr<uint8_t, void (*)(void*)> buf(static_cast<uint8_t*>(raw), std::free);
    std::string e;
    if (!pre_name_.empty() && name == pre_name_ && r1 * rb <= pre_bytes_) {  // preloaded: cut the rows from the host copy
        std::memcpy(buf.get(), front_.p.get() + r0 * rb, len);
    } else {
        tier::StreamReader rd(shard_path_[t->shard]);
        if (!rd.ok(&e) || !rd.read(shard_data_[t->shard] + t->offset + r0 * rb, len, buf.get(), &e)) {
            if (why) *why = name + ": " + e;
            return false;
        }
        const std::lock_guard<std::mutex> g(st_mu_);
        st_.reader = rd.backend_name();
        st_.disk_bytes += len;
    }
    uint64_t out_cols = cols;
    const bool k_slice = c0 != 0 || c1 != 0;
    if (k_slice && !k_slice_ok(fmt, t->type, cols, c0, c1, &e)) {  // fail closed before any repack
        if (why) *why = name + ": " + e;
        return false;
    }
    if (k_slice) {  // K slice: keep the block range [c0, c1) of every row, in place (the slice is never wider)
        const quant::FormatInfo* fi = quant::DecoderRegistry::instance().find(static_cast<quant::DiskQuantType>(t->type));
        const uint64_t be = fi ? fi->block_elems : 0, bb = fi ? fi->block_bytes : 0;
        // a repacked target quantises per native K unit of decoded values (k_slice_ok checked it), so a slice
        // inside a wider disk block (Q5_K / Q6_K / IQ2: 256) is cut from the decoded rows instead: byte-identical
        // to the same columns of the whole-row image
        if (be && fmt != quant::NativeFormat::VJ_IQ_PACKED && (c0 % be || c1 % be)) {
            const auto& dec = quant::DecoderRegistry::instance();
            const uint64_t n = c1 - c0, rows = r1 - r0;
            std::vector<float> rowf(cols), sl(rows * n);
            for (uint64_t r = 0; r < rows; ++r) {
                if (!dec.decode_row_f32(static_cast<quant::DiskQuantType>(t->type), buf.get() + r * rb, rowf.data(), cols)) {
                    if (why) *why = name + ": row " + std::to_string(r0 + r) + " cannot be decoded for a K slice";
                    return false;
                }
                std::memcpy(sl.data() + r * n, rowf.data() + c0, n * 4);
            }
            if (!device_image(fmt, 0 /* F32 */, reinterpret_cast<const uint8_t*>(sl.data()), rows, n, projection, out, &e,
                              diag_gamma, diag_gamma_len, c0)) {
                if (why) *why = name + ": " + e;
                return false;
            }
            const std::lock_guard<std::mutex> g(st_mu_);
            ++st_.tensors;
            st_.image_bytes += out->bytes.size();
            return true;
        }
        if (!be || c0 % be || c1 % be) {
            if (why) *why = name + ": column slice [" + std::to_string(c0) + ", " + std::to_string(c1) +
                            ") is not aligned to the " + std::to_string(be) + "-element disk block";
            return false;
        }
        const uint64_t off = c0 / be * bb, sb = (c1 - c0) / be * bb;
        for (uint64_t r = 0; r < r1 - r0; ++r) std::memmove(buf.get() + r * sb, buf.get() + r * rb + off, sb);
        out_cols = c1 - c0;
    }
    if (!device_image(fmt, t->type, buf.get(), r1 - r0, out_cols, projection, out, &e,
                      diag_gamma, diag_gamma_len, c0)) {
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
                                   uint64_t c0, uint64_t c1, const float* diag_gamma, uint64_t diag_gamma_len) {
    if (!out) return false;
    // keep the caller's capacity: a reused image is not page-faulted in again for every tensor
    out->bytes.clear();
    out->plane_off.clear();
    auto fail = [&](const std::string& m) {
        if (why) *why = m;
        out->bytes.clear();
        out->plane_off.clear();
        return false;
    };
    if (!experts || !per || r1 <= r0 || r1 > per) return fail(name + ": unsupported expert row geometry");
    if (!find(name)) return fail(name + " is not in the artifact");
    unsigned want = threads ? threads : std::thread::hardware_concurrency();
    if (!want) want = 1;
    if (want > 16) want = 16;
    if (experts < want) want = static_cast<unsigned>(experts);
    const auto t0 = std::chrono::steady_clock::now();
    // expert 0 fixes the plane geometry (the same for every expert); every expert's planes are then written straight
    // into their place in the final image, plane by plane in expert order: byte-identical to the serial concatenation
    TensorImage head;
    std::string e0;
    if (!image(name, fmt, true, r0, r1, &head, &e0, c0, c1, diag_gamma, diag_gamma_len)) return fail(e0.empty() ? name + ": expert 0 failed" : e0);
    const uint64_t planes = head.plane_off.empty() ? 1 : head.plane_off.size();
    std::vector<uint64_t> plane_bytes(planes);
    uint64_t total = 0;
    for (uint64_t pl = 0; pl < planes; ++pl) {
        const uint64_t b0 = pl < head.plane_off.size() ? head.plane_off[pl] : 0;
        const uint64_t b1 = pl + 1 < planes ? head.plane_off[pl + 1] : head.bytes.size();
        plane_bytes[pl] = b1 - b0;
        out->plane_off.push_back(total);
        total += (b1 - b0) * experts;
    }
    out->bytes.resize(total);
    std::atomic<uint64_t> next{0};
    std::mutex err_mu;
    uint64_t err_at = experts;
    std::string err;
    const auto place = [&](uint64_t e, const TensorImage& p) -> bool {
        if ((p.plane_off.empty() ? 1 : p.plane_off.size()) != planes) return false;
        for (uint64_t pl = 0; pl < planes; ++pl) {
            const uint64_t b0 = pl < p.plane_off.size() ? p.plane_off[pl] : 0;
            const uint64_t b1 = pl + 1 < planes ? p.plane_off[pl + 1] : p.bytes.size();
            if (b1 - b0 != plane_bytes[pl]) return false;
            std::memcpy(out->bytes.data() + out->plane_off[pl] + e * plane_bytes[pl], p.bytes.data() + b0,
                        static_cast<size_t>(b1 - b0));
        }
        return true;
    };
    place(0, head);
    auto worker = [&]() {
        TensorImage part;
        std::string ew;
        for (;;) {
            const uint64_t i = next.fetch_add(1, std::memory_order_relaxed) + 1;  // expert 0 is placed above
            if (i >= experts) return;
            std::string m;
            bool ok = image(name, fmt, true, i * per + r0, i * per + r1, &part, &ew, c0, c1, diag_gamma, diag_gamma_len);
            if (!ok) m = ew.empty() ? name + ": expert " + std::to_string(i) + " failed" : ew;
            else if (!place(i, part)) m = name + ": expert images disagree on the plane geometry";
            if (!m.empty()) {  // the first failing expert in order: same message as the serial loop
                const std::lock_guard<std::mutex> g(err_mu);
                if (i < err_at) err_at = i, err = m;
            }
        }
    };
    std::vector<std::thread> pool;
    for (unsigned k = 1; k < want; ++k) pool.emplace_back(worker);
    worker();  // the calling thread is one of the workers
    for (auto& th : pool) th.join();
    if (err_at < experts) return fail(err);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    {
        const std::lock_guard<std::mutex> g(st_mu_);
        st_.expert_seconds += secs;
    }
    return true;
}

bool WeightStreamer::read_whole(const std::string& name, Buffer& into, uint64_t* bytes, std::string* why) {
    const GgufTensorInfo* t = find(name);
    if (!t) {
        if (why) *why = name + " is not in the artifact";
        return false;
    }
    uint64_t rows = 1;
    for (uint32_t d = 1; d < t->n_dims; ++d) rows *= t->ne[d];
    const uint64_t rb = disk_row_bytes(t->type, t->ne[0]), len = rows * rb;
    if (!rb || !len) {
        if (why) *why = name + ": unsupported row geometry";
        return false;
    }
    constexpr uint64_t kAlignB = 2ull << 20;
    const uint64_t cap = (len + kAlignB - 1) & ~(kAlignB - 1);
    if (cap > into.cap) {  // grow only: the buffer is reused for every tensor (no page faults after the largest)
        void* raw = std::aligned_alloc(kAlignB, cap);
        if (!raw) {
            if (why) *why = "out of host memory preloading " + name;
            return false;
        }
        ::madvise(raw, cap, MADV_HUGEPAGE);
        into.p.reset(static_cast<uint8_t*>(raw));
        into.cap = cap;
    }
    uint8_t* const buf = into.p.get();
    // parallel parts on 2 MiB boundaries, one reader each, so enough requests are in flight to keep an NVMe busy;
    // 16 parts: the measured knee on the rig's NVMe (8 -> 16 parts: 1.2 -> 1.4 GB/s; 32 adds nothing)
    const uint64_t parts = std::max<uint64_t>(1, std::min<uint64_t>(16, len / (4ull << 20)));
    const uint64_t step = ((len + parts - 1) / parts + kAlignB - 1) & ~(kAlignB - 1);
    std::vector<std::string> errs(parts);
    std::vector<std::thread> pool;
    const uint64_t base = shard_data_[t->shard] + t->offset;
    for (uint64_t p = 0; p < parts; ++p) {
        const uint64_t off = p * step;
        if (off >= len) break;
        const uint64_t n = std::min(step, len - off);
        pool.emplace_back([&, p, off, n] {
            tier::StreamReader rd(shard_path_[t->shard]);
            std::string e;
            if (!rd.ok(&e) || !rd.read(base + off, n, buf + off, &e)) errs[p] = e.empty() ? "read failed" : e;
        });
    }
    for (auto& th : pool) th.join();
    for (const auto& e : errs)
        if (!e.empty()) {
            if (why) *why = name + ": " + e;
            return false;
        }
    {
        const std::lock_guard<std::mutex> g(st_mu_);
        st_.disk_bytes += len;
    }
    *bytes = len;
    return true;
}

void WeightStreamer::prefetch(const std::string& name) {
    if (pf_thread_.joinable()) pf_thread_.join();
    pf_name_ = name;
    pf_ok_ = false;
    pf_thread_ = std::thread([this, name] { pf_ok_ = read_whole(name, back_, &pf_bytes_, &pf_err_); });
}

bool WeightStreamer::preload(const std::string& name, std::string* why) {
    pre_name_.clear();
    pre_bytes_ = 0;
    if (pf_thread_.joinable() && pf_name_ == name) {  // the background read of this tensor: wait, then swap it in
        pf_thread_.join();
        pf_name_.clear();
        if (!pf_ok_) {
            if (why) *why = pf_err_;
            return false;
        }
        std::swap(front_, back_);
        pre_bytes_ = pf_bytes_;
    } else {
        if (pf_thread_.joinable()) pf_thread_.join();  // a stale prefetch: never two reads into one buffer
        pf_name_.clear();
        if (!read_whole(name, front_, &pre_bytes_, why)) return false;
    }
    pre_name_ = name;
    return true;
}

void WeightStreamer::release_preload() {  // frees both buffers (the attach is over)
    if (pf_thread_.joinable()) pf_thread_.join();
    pf_name_.clear();
    front_ = Buffer{};
    back_ = Buffer{};
    pre_name_.clear();
    pre_bytes_ = 0;
}

WeightStreamer::~WeightStreamer() {
    if (pf_thread_.joinable()) pf_thread_.join();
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
