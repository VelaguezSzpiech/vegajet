// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_weight_upload.hpp"
#include "core/ds41_ep3_moe.hpp"

#include "core/fp8_block_bf16.hpp"
#include "core/fast_load.hpp"
#include "core/ds41_dspark_q2.hpp"
#include "core/ds41_dspark_draft_overlay.hpp"
#include "core/ds41_mtp_overlay.hpp"
#include "models/ds41_names.hpp"
#include "core/host_tiering.hpp"
#include "core/rmsnorm_absorb.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>

#include <fcntl.h>
#include <malloc.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace vegajet::vmengine {

namespace {

// VEGAJET_DENSE_W4=1 (opt-in, default OFF): Ling-3.2-Air dense Q8_0 projections are uploaded as VJ_Q4_DOT8
// (4.5 bpw XOR-8, v_dot4_i32_i8 against the staged Q8_1 activations; the straight-line kernels vj_ling_*_w4 decode
// it, the bytecode GemvQ4A8 path decodes the same layout). Routers (BF16/FP32), norms / biases / conv filters
// (FP32 vectors) and K-quant routed experts (VJ_IQ_PACKED) are NOT part of this opt-in: the format decision for those
// roles is untouched, and the hook below guards the uploader against ever treating one of them as a dense W4
// projection. The LM head output.weight follows VEGAJET_HEAD_W4 (default ON under VEGAJET_DENSE_W4=1) and, when
// selected, is uploaded as VJ_Q4_DOT8 here and decoded by vj_ling_head_straight_w4.
bool dense_w4_opt_in() {
    const char* e = std::getenv("VEGAJET_DENSE_W4");
    return e && std::strcmp(e, "1") == 0;
}

bool name_ends_with(const std::string& s, const char* suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

// Tensors the dense-W4 opt-in must never touch even if a caller hands them a VJ_Q4_DOT8 request. Routed experts are
// deliberately not matched here: a model whose expert set legitimately settled on VJ_Q4_DOT8 (e.g. a Q4_K/Q8_0
// budget pick) must keep uploading that format; Ling-3.2-Air's K-quant experts stay VJ_IQ_PACKED upstream.
bool dense_w4_forbidden(const std::string& name) {
    if (name_ends_with(name, ".ffn_gate_inp.weight") || name_ends_with(name, ".exp_probs_b.bias")) return true;
    if (name.find("norm") != std::string::npos || name.find(".bias") != std::string::npos ||
        name.find("conv1d") != std::string::npos)
        return true;
    return false;
}

std::atomic<uint64_t> g_dense_w4_tensors{0}, g_dense_w4_bytes{0}, g_dense_q8_baseline_bytes{0};
std::once_flag g_dense_w4_note;

void note_dense_w4(const std::string& name, uint64_t rows, uint64_t cols) {
    const uint64_t w4 = rows * (cols / 2u + cols / 32u * 2u);
    const uint64_t q8 = rows * (cols + cols / 32u * 2u);
    g_dense_w4_tensors.fetch_add(1, std::memory_order_relaxed);
    g_dense_w4_bytes.fetch_add(w4, std::memory_order_relaxed);
    g_dense_q8_baseline_bytes.fetch_add(q8, std::memory_order_relaxed);
    std::call_once(g_dense_w4_note, [] {
        std::fprintf(stderr,
                     "[vegajet] VEGAJET_DENSE_W4=1: dense projections -> VJ_Q4_DOT8 4.5 bpw XOR-8 "
                     "(routers/norms stay FP32 or BF16, K-quant experts keep VJ_IQ_PACKED; lossless Q8 baseline "
                     "unchanged when unset)\n");
    });
    (void)name;
}

bool folded_rows(const GgufTensorInfo& t, uint64_t& rows) {
    if (!t.n_dims || t.n_dims > 4 || !t.ne[0]) return false;
    rows = 1;
    for (uint32_t d = 1; d < t.n_dims; ++d) {
        if (!t.ne[d] || rows > UINT64_MAX / t.ne[d]) return false;
        rows *= t.ne[d];
    }
    return true;
}

template <class T>
void append(TensorImage& img, const std::vector<T>& plane) {
    img.plane_off.push_back(img.bytes.size());
    const auto* p = reinterpret_cast<const uint8_t*>(plane.data());
    img.bytes.insert(img.bytes.end(), p, p + plane.size() * sizeof(T));
}

// A gamma fold rescales W, so the folded image's scales (and values) are new numbers: refuse the image (with the marker
// the engine rolls the whole gamma back on) rather than store an FP16 Inf/NaN scale or a non-finite FP32 value.
[[noreturn]] void fold_not_representable(const char* what) {
    throw std::invalid_argument(std::string(rmsnorm_absorb::kFoldNotRepresentable) + ": " + what);
}
void require_finite_f32(bool fold, const std::vector<float>& v) {
    if (!fold) return;
    for (float x : v)
        if (!std::isfinite(x)) fold_not_representable("non-finite folded value");
}
void require_finite_f16(bool fold, const std::vector<uint16_t>& s) {
    if (!fold) return;
    for (uint16_t h : s)
        if ((h & 0x7c00u) == 0x7c00u) fold_not_representable("non-finite FP16 block scale");
}
void require_finite_f16x2(bool fold, const std::vector<uint32_t>& dm) {  // fp16(d) | fp16(m) << 16
    if (!fold) return;
    for (uint32_t w : dm)
        if ((w & 0x7c00u) == 0x7c00u || ((w >> 16) & 0x7c00u) == 0x7c00u) fold_not_representable("non-finite FP16 scale or offset");
}

std::string weight_to_scale_name(const std::string& w) {
    return w.size() > 7 && w.compare(w.size() - 7, 7, ".weight") == 0 ? w.substr(0, w.size() - 7) + ".scale" : std::string();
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

// Type id of a tensor whose payload is a settled sub-4-bit plane set: no ggml disk type describes that layout, and
// no disk row size exists for it, so it is distinct from every real id and refuses row-byte arithmetic.
constexpr uint32_t kPackSub4Type = 0xFFFFFFFFu;

uint64_t disk_row_bytes(uint32_t disk_type, uint64_t cols) {
    if (disk_type == kPackSub4Type) return 0;  // a packed sub4 plane set has no disk row size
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
                  uint64_t diag_gamma_len, uint64_t diag_gamma_off, const size_t* src_bytes) {
    const auto t = static_cast<quant::DiskQuantType>(disk_type);
    if (!out) { if (why) *why = "null output"; return false; }
    *out = TensorImage{};
    const bool fold_gamma = (diag_gamma != nullptr && diag_gamma_len > 0);
    try {
        const uint64_t limit = static_cast<uint64_t>(std::numeric_limits<std::ptrdiff_t>::max());
        if (!src || !rows || !cols || rows > UINT32_MAX || cols > UINT32_MAX ||
            rows > limit / cols || rows * cols > limit / sizeof(float))
            throw std::invalid_argument("invalid or overflowing tensor geometry");
        const auto* fi = quant::DecoderRegistry::instance().find(t);
        if (!fi || !fi->block_elems || !fi->block_bytes || cols % fi->block_elems ||
            cols / fi->block_elems > limit / fi->block_bytes)
            throw std::invalid_argument("invalid source row geometry");
        const uint64_t row_bytes = cols / fi->block_elems * fi->block_bytes;
        if (rows > limit / row_bytes) throw std::invalid_argument("source extent overflow");
        const size_t expected = static_cast<size_t>(rows * row_bytes);
        if (src_bytes && *src_bytes != expected) throw std::invalid_argument("source extent mismatch");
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
            require_finite_f32(fold_gamma, f);
            append(*out, f);
            return true;
        }
        if ((fmt == quant::NativeFormat::VJ_Q8_DP4A || fmt == quant::NativeFormat::VJ_Q4_DOT8 ||
             fmt == quant::NativeFormat::VJ_Q4_A8) && cols % 32)
            throw std::invalid_argument("projection columns must be divisible by 32");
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
            require_finite_f32(true, folded_f32);
            rep_src = reinterpret_cast<const uint8_t*>(folded_f32.data());
            rep_t = quant::DiskQuantType::F32;
        }
        const auto R = static_cast<uint32_t>(rows), C = static_cast<uint32_t>(cols);
        switch (fmt) {
            case quant::NativeFormat::VJ_Q8_DP4A: {
                const auto p = quant::repack_to_vj_q8(rep_t, rep_src, R, C);
                require_finite_f16(fold_gamma, p.ds);
                append(*out, p.qs);
                append(*out, p.ds);
                return true;
            }
            case quant::NativeFormat::VJ_Q4_DOT8: {
                const auto p = quant::repack_to_vj_q4_dot8(rep_t, rep_src, R, C);
                require_finite_f16(fold_gamma, p.ds);
                append(*out, p.qs);
                append(*out, p.ds);
                return true;
            }
            case quant::NativeFormat::VJ_Q4_A8: {
                const auto p = quant::repack_to_vj_q4_a8(rep_t, rep_src, R, C);
                require_finite_f16x2(fold_gamma, p.dm);
                append(*out, p.qs);
                append(*out, p.dm);
                return true;
            }
            case quant::NativeFormat::VJ_Q3_DOT8:
            case quant::NativeFormat::VJ_Q2_DOT8: {
                // The same unit the planner cut on: a slice image keeps the whole-row image's affine groups.
                const auto p = quant::repack_to_vj_sub4(rep_t, rep_src, R, C, fmt, quant::native_k_unit(fmt, rep_t));
                require_finite_f16x2(fold_gamma, p.dm);
                append(*out, p.qs);
                append(*out, p.dm);
                return true;
            }
            case quant::NativeFormat::VJ_IQ_PACKED: {
                if (!quant::iq_block_segments(t).empty()) {
                    quant::PackedVjIq p;
                    // Without a supplied extent the legacy caller promises a complete source buffer.
                    if (!quant::repack_to_vj_iq_checked(t, src, src_bytes ? *src_bytes : expected, rows, cols, p))
                        throw std::invalid_argument("IQ repack failed");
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
    } catch (const quant::Sub4MetadataRangeError& e) {
        // Raised only after the source decoded and every value was finite. Under a fold the values are W * gamma, so
        // the failure is the fold's: mark it for the engine's whole-gamma rollback. Unfolded it stays fatal, verbatim.
        if (why) *why = fold_gamma ? std::string(rmsnorm_absorb::kFoldNotRepresentable) + ": " + e.what() : e.what();
        return false;
    } catch (const std::exception& e) {
        if (why) *why = e.what();
        return false;
    }
}

bool WeightStreamer::open(const std::string& artifact, std::string* why) {
    {
        // A converted pack is a directory, and the engine hands the same artifact path to this seam either way, so
        // the container is recognised here rather than at every call site.
        struct stat st {};
        if (!artifact.empty() && ::stat(artifact.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
            const std::string idx = artifact + "/" + vjpack::manifest::kIndexFile;
            if (::access(idx.c_str(), R_OK) == 0) return open_pack(artifact, why);
        }
    }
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
    if (it == idx_.end()) return nullptr;
    // idx_ indexes the table this streamer was opened on: the GGUF file's tensors, or a pack's synthesized infos.
    if (pack_mode_) {
        if (override_bytes(name)) {
            const vjpack::manifest::IndexEntry* pe = resolve_entry(name);
            const std::string key = pe ? pe->name : name;
            const auto oi = override_infos_.find(key);
            if (oi != override_infos_.end()) return &oi->second;
        }
        return it->second < pack_tensors_.size() ? &pack_tensors_[it->second] : nullptr;
    }
    return &file_.tensors()[it->second];
}

bool WeightStreamer::locate(const std::string& name, std::string* path, uint64_t* offset) const {
    const GgufTensorInfo* t = find(name);
    if (!t || t->shard >= shard_path_.size()) return false;
    *path = shard_path_[t->shard];
    *offset = shard_data_[t->shard] + t->offset;
    return true;
}

uint64_t fitq_image_bytes(uint32_t format, uint64_t rows, uint64_t cols) {
    if (format == vjpack::manifest::VJ_FMT_FITQ_T3) return vjpack::manifest::fitq_t3_bytes(rows, cols);
    const uint64_t tile = vjpack::manifest::fitq_tile_bytes(format);
    // uint32 dimensions bound even the largest product (96 bytes / 256 weights).
    if (!tile || !rows || !cols || rows > UINT32_MAX || cols > UINT32_MAX ||
        rows % 16 || cols % vjpack::manifest::kFitqFwhtH128) return 0;
    return (rows / 16) * (cols / 16) * tile + 2 * rows;
}

bool WeightStreamer::fitq_bank(const std::string& name, uint64_t experts, uint64_t r0, uint64_t r1,
                                 uint64_t c0, uint64_t c1, TensorImage* out, std::string* why) {
    namespace mf = vjpack::manifest;
    const auto* bank = find_alias(name);
    const auto fail = [&] { if (why) *why = name + ": invalid signed FITQ bank"; return false; };
    if (!fitq_signed_ || !out || !bank || !experts || experts != bank->experts.size() || experts > 384) return fail();
    if (!c1) c1 = bank->cols;
    const bool down = name.find(".ffn_down_exps.") != std::string::npos;
    if (r1 <= r0 || c1 <= c0 || r0 % 128 || c0 % 128 || (r1-r0)%128 || (c1-c0)%128 ||
        r1 > bank->per || c1 > bank->cols || bank->per > 5120 || bank->cols > 5120) return fail();
    TensorImage result;
    result.plane_off = {0}; // expert-major; scales are local to each record
    result.bytes.reserve(experts * mf::fitq_t3_bytes(r1-r0,c1-c0) + 1472);
    for (auto index : bank->experts) {
        TensorImage image;
        float unit;
        const auto& e = pack_index_.entries.at(index);
        if (e.group != mf::kFitqSigned128 || e.format != mf::VJ_FMT_FITQ_T3) return fail();
        if (!fitq_image(e.name, r0,r1,c0,c1, &image, &unit, why)) return false;
        if (unit != mf::kFitqT3Unit) return fail();
        result.bytes.insert(result.bytes.end(), image.bytes.begin(), image.bytes.end());
    }
    if (down) {
        // One shared sign tail per layer: GU input, GU output, down input, down output.
        const auto signs = [&](uint32_t seed, uint64_t first, uint64_t count) {
            std::mt19937 rng(seed);
            rng.discard(first/32);
            for (uint64_t i = 0; i < count/32; ++i) {
                const uint32_t word = rng();
                for (int j = 0; j < 4; ++j) result.bytes.push_back(uint8_t(word >> (8*j)));
            }
        };
        signs(mf::kFitqSeedIn, r0, r1-r0);
        signs(mf::kFitqSeedOut, c0, c1-c0);
        signs(mf::kFitqSeedIn, c0, c1-c0);
        signs(mf::kFitqSeedOut, r0, r1-r0);
    }
    *out = std::move(result);
    return true;
}

bool WeightStreamer::fitq_bank_source(const std::string& name, uint64_t* experts, uint64_t* fingerprint,
                                     bool content, std::string* why) {
    const auto* bank = find_alias(name);
    if (!fitq_signed_ || !experts || !fingerprint || !bank || bank->experts.empty()) {
        if (why) *why = name + ": not a signed FITQ bank";
        return false;
    }
    uint64_t h = 0xcbf29ce484222325ull;
    const auto mix = [&](const void* p, size_t n) {
        for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const uint8_t*>(p)[i]) * 0x100000001b3ull;
    };
    std::vector<uint8_t> tail;
    for (auto index : bank->experts) {
        const auto& e = pack_index_.entries.at(index);
        const uint64_t meta[6] = {e.offset, e.bytes, e.rows, e.cols, e.group, e.format};
        mix(e.name.data(), e.name.size() + 1);
        mix(meta, sizeof meta);
        if (content) {
            const uint64_t n = 96 + 2 * e.rows; // last ring of the last tile + the fp16 s_row plane
            if (e.bytes < n || !read_range(e.name, e.bytes - n, n, &tail, why)) {
                if (why && why->empty()) *why = e.name + ": FITQ record too small";
                return false;
            }
            mix(tail.data(), tail.size());
        }
    }
    *experts = bank->experts.size();
    *fingerprint = h;
    return true;
}

bool WeightStreamer::fitq_bank_ep3(const std::string& name, uint64_t e0, uint64_t count, uint64_t total,
                                   TensorImage* out, std::string* why) {
    namespace mf = vjpack::manifest;
    const auto* bank = find_alias(name);
    const auto fail = [&] { if (why) *why = name + ": invalid EP3 signed FITQ bank"; return false; };
    namespace ep = vegajet::ds41::ep3;
    if (!fitq_signed_ || !out || !bank || bank->experts.size()!=total || !ep::valid_slice(e0,count,total)) return fail();
    const bool down = name.find(".ffn_down_exps.") != std::string::npos;
    const uint64_t rows = bank->per, cols = bank->cols;
    if (!ep::bank_shape(down,rows,cols)) return fail();
    const auto stride = mf::fitq_t3_bytes(rows,cols);
    const auto expected = count*stride + (down ? ep::kSignBytes : 0);
    TensorImage result;
    result.plane_off = {0};
    result.bytes.reserve(expected);
    for (uint64_t i = e0; i < e0 + count; ++i) {
        TensorImage image;
        float unit;
        const auto& e = pack_index_.entries.at(bank->experts[i]);
        if (e.group != mf::kFitqSigned128 || e.format != mf::VJ_FMT_FITQ_T3) return fail();
        if (e.rows!=rows || e.cols!=cols || e.bytes!=stride) return fail();
        if (!fitq_image(e.name, 0, rows, 0, cols, &image, &unit, why)) return false;
        if (unit != mf::kFitqT3Unit || image.bytes.size()!=stride) return fail();
        result.bytes.insert(result.bytes.end(), image.bytes.begin(), image.bytes.end());
    }
    if (down) {
        const auto signs = [&](uint32_t seed, uint64_t total) {
            std::mt19937 rng(seed);
            for (uint64_t i = 0; i < total / 32; ++i) {
                const uint32_t word = rng();
                for (int j = 0; j < 4; ++j) result.bytes.push_back(uint8_t(word >> (8 * j)));
            }
        };
        signs(mf::kFitqSeedIn, rows);
        signs(mf::kFitqSeedOut, cols);
        signs(mf::kFitqSeedIn, cols);
        signs(mf::kFitqSeedOut, rows);
    }
    if (result.bytes.size()!=expected) return fail();
    *out = std::move(result);
    return true;
}

bool WeightStreamer::fitq_image(const std::string& name, uint64_t r0, uint64_t r1, uint64_t c0, uint64_t c1,
                                TensorImage* out, float* unit, std::string* why) {
    const auto fail = [&](const char* msg) { if (why) *why = name + ": " + msg; return false; };
    const auto* e = pack_index_.find(name);
    if (!out || !unit || !pack_mode_ || !e || r0 >= r1 || r1 > e->rows || c0 >= c1 || c1 > e->cols ||
        r0 % 16 || c0 % vjpack::manifest::kFitqFwhtH128) return fail("invalid FITQ slice");
    const uint64_t bytes = fitq_image_bytes(e->format, r1-r0, c1-c0);
    if (!bytes || e->rows > 5120 || e->cols > 5120 || e->bytes != fitq_image_bytes(e->format, e->rows, e->cols))
        return fail("invalid DS41 FITQ geometry");
    // One bounded projection read, not one I/O per tile band on a down K-cut.
    std::vector<uint8_t> src;
    if (!read_range(name, 0, e->bytes, &src, why)) return false;
    const uint64_t tile = vjpack::manifest::fitq_tile_bytes(e->format);
    const uint64_t band = (c1 - c0) / 16 * tile, scales = bytes - 2 * (r1 - r0);
    const auto* s = src.data() + e->bytes - 2 * (e->rows - r0);
    for (uint64_t i = 0; i < r1 - r0; ++i) {
        const unsigned mag = s[2*i] | ((s[2*i + 1] & 127u) << 8);
        if (!mag || mag >= 0x7c00u) return fail("invalid FITQ s_row");
    }
    TensorImage img;
    img.bytes.resize(bytes);
    img.plane_off = {0, scales};
    for (uint64_t b = r0 / 16; b < r1 / 16; ++b) {
        const auto offset = (b * (e->cols / 16) + c0 / 16) * tile;
        std::memcpy(img.bytes.data() + (b - r0 / 16) * band, src.data() + offset, band);
    }
    std::memcpy(img.bytes.data() + scales, s, 2 * (r1 - r0));
    std::memcpy(unit, &e->disk_type, sizeof(float));
    *out = std::move(img);
    return true;
}

bool WeightStreamer::open_pack(const std::string& dir, std::string* why) {
    static const bool tuned = [] {
        mallopt(M_MMAP_THRESHOLD, 512 << 20);
        mallopt(M_TRIM_THRESHOLD, 1 << 30);
        return true;
    }();
    (void)tuned;
    std::string e;
    if (!pack_index_.load(dir, &e)) {
        if (why) *why = e;
        return false;
    }
    vjpack::manifest::Manifest man;
    if (!man.load(dir, &e)) {
        if (why) *why = e;
        return false;
    }
    if (man.data_shards.empty()) {
        if (why) *why = dir + "/pack.json names no payload shard";
        return false;
    }
    pack_shard_path_.clear();
    pack_shard_base_.clear();
    uint64_t base = 0;
    for (const std::string& n : man.data_shards) {
        const std::string p = dir + "/" + n;
        struct stat st {};
        if (::stat(p.c_str(), &st) != 0 || st.st_size <= 0) {
            if (why) *why = "cannot open payload shard " + p;
            return false;
        }
        pack_shard_path_.push_back(p);
        pack_shard_base_.push_back(base);
        base += static_cast<uint64_t>(st.st_size);
    }
    if (base != pack_index_.data_bytes) {
        if (why) *why = "the payload holds " + std::to_string(base) + " byte(s), the index covers " +
                        std::to_string(pack_index_.data_bytes) + "; they describe different payloads";
        return false;
    }
    // Bringup copies this index before lowering. Upload reopens the same virtual pack.
    if (const char* side = std::getenv("VEGAJET_MTP_OVERLAY"); side && *side)
        if (!overlay_mtp(side, man, pack_index_, pack_shard_path_, pack_shard_base_, why)) return false;
    if (!overlay_dspark_draft(man, pack_index_, pack_shard_path_, pack_shard_base_, why)) return false;
    // The ordinary locate()/read path keys on the shard index and a shard-relative offset, so the synthesized infos
    // carry exactly that: the rest of this class then serves a pack with no second read path.
    shard_path_ = pack_shard_path_;
    // locate() adds the physical header size, not the virtual concatenation offset.
    // Pack shards have no header; pack_span already made t.offset shard-relative.
    shard_data_.assign(pack_shard_path_.size(), 0);
    pack_tensors_.clear();
    pack_tensors_.reserve(pack_index_.entries.size());
    idx_.clear();
    for (size_t i = 0; i < pack_index_.entries.size(); ++i) {
        const vjpack::manifest::IndexEntry& pe = pack_index_.entries[i];
        std::string path;
        uint64_t at = 0;
        if (!pack_span(pe.offset, pe.bytes, &path, &at, &e)) {
            if (why) *why = pe.name + ": " + e;
            return false;
        }
        GgufTensorInfo t;
        t.name = pe.name;
        t.n_dims = 2;
        // The index counts rows outward and columns along the contiguous dimension (as the container declares them);
        // a GgufTensorInfo is the other way round, innermost first, so the two are swapped here and nowhere else.
        t.ne[0] = pe.cols;
        t.ne[1] = pe.rows;
        t.type = pe.converted ? kPackSub4Type : pe.disk_type;
        t.offset = at;
        t.shard = 0;
        for (size_t sh = 0; sh < pack_shard_path_.size(); ++sh) {
            if (pack_shard_path_[sh] == path) {
                t.shard = static_cast<uint32_t>(sh);
                break;
            }
        }
        idx_[t.name] = pack_tensors_.size();
        pack_tensors_.push_back(std::move(t));
    }
    pack_n_layer_ = man.n_layer;
    pack_block_br_ = static_cast<uint32_t>(man.block_quant.present ? man.block_quant.block[0] : 32u);
    pack_block_bc_ = static_cast<uint32_t>(man.block_quant.present ? man.block_quant.block[1] : 32u);
    if (!pack_block_br_) pack_block_br_ = 32;
    if (!pack_block_bc_) pack_block_bc_ = 32;
    pack_alias_.clear();
    override_infos_.clear();
    // Build blk.<N>.<role> -> HF aliases from the pack index through the checkpoint name map. A canonical global
    // name (token_embd.weight / output.weight / output_norm.weight) aliases the pack's own global spelling.
    std::map<std::string, std::map<int, size_t>> expert_groups;
    std::map<int, uint64_t> block_experts;  // global block id -> stored routed-expert bank count
    fitq_layers_.clear();
    fitq_signed_ = false;
    std::map<std::string, vjpack::manifest::FormatTotal> fitq_totals;
    const auto refuse = [&](const std::string& msg) { if (why) *why = "FITQ: " + msg; return false; };
    auto add_single = [&](const std::string& alias, size_t src) {
        if (alias.empty() || alias == pack_index_.entries[src].name) return;
        const GgufTensorInfo& si = pack_tensors_[src];
        GgufTensorInfo copy = si;
        copy.name = alias;
        const size_t pos = pack_tensors_.size();
        pack_tensors_.push_back(std::move(copy));
        idx_[alias] = pos;
        PackAlias pa;
        pa.kind = PackAlias::Kind::Single;
        pa.entry = src;
        pack_alias_[alias] = pa;
    };
    for (size_t i = 0; i < pack_index_.entries.size(); ++i) {
        const vjpack::manifest::IndexEntry& pe = pack_index_.entries[i];
        ds41::Name n;
        const bool known = ds41::classify(pe.name, n);
        if ((pe.format >> 16) == 0x4651u) {
            const char* fmt = vjpack::manifest::fitq_name(pe.format);
            const bool two_sided = pe.group == vjpack::manifest::kFitqSigned128;
            if ((!fitq_layers_.empty() && two_sided != fitq_signed_) ||
                (two_sided && (pe.format != vjpack::manifest::VJ_FMT_FITQ_T3 || pe.rows % 128 ||
                               std::memcmp(&pe.disk_type, &vjpack::manifest::kFitqT3Unit, 4))))
                return refuse("inconsistent signed profile " + pe.name);
            fitq_signed_ = two_sided;
            const auto shard = pack_tensors_[i].shard;
            const uint64_t end = shard + 1 < pack_shard_base_.size() ? pack_shard_base_[shard + 1] : pack_index_.data_bytes;
            if (!fmt || !known || n.layer < 0 || uint64_t(n.layer) >= man.n_layer || n.mtp >= 0 || n.expert < 0 ||
                n.scale || pe.drafter || !pe.converted || man.rotation.on() || (!two_sided && pe.group != vjpack::manifest::kFitqFwhtH128) ||
                !pe.disk_type || pe.disk_type >= 0x7f800000u || pe.bytes != fitq_image_bytes(pe.format, pe.rows, pe.cols) ||
                pe.offset > end || pe.bytes > end - pe.offset || pack_index_.index_of(pe.name) != i)
                return refuse("invalid backbone expert record " + pe.name);
            fitq_layers_[n.layer] = pe.format;
            auto& total = fitq_totals[fmt];
            ++total.tensors;
            total.bytes += pe.bytes;
        }
        if (!known || n.group == ds41::Group::Vision || n.scale) continue;
        if (n.expert >= 0) {
            const int el = (n.mtp >= 0) ? int(pack_n_layer_) + n.mtp : n.layer;
            const std::string alias = "blk." + std::to_string(el) + "." + n.role;
            if (!n.role.empty()) expert_groups[alias][n.expert] = i;
            continue;
        }
        if (n.layer >= 0 || n.mtp >= 0) {
            const int el = (n.mtp >= 0) ? int(pack_n_layer_) + n.mtp : n.layer;
            add_single("blk." + std::to_string(el) + "." + n.role, i);
        } else if (!n.role.empty() && n.role[0] == '/') {
            add_single(n.role.substr(1), i);
        }
    }
    for (const auto& f : man.formats) {
        if (f.format.rfind("VJ_FMT_FITQ_", 0) != 0) continue;
        const auto it = fitq_totals.find(f.format);
        if (it == fitq_totals.end() || f.group != (fitq_signed_ ? vjpack::manifest::kFitqSigned128 : vjpack::manifest::kFitqFwhtH128) ||
            f.tensors != it->second.tensors || f.bytes != it->second.bytes) return refuse("bad manifest total " + f.format);
        fitq_totals.erase(it);
    }
    if (!fitq_totals.empty()) return refuse("missing manifest total");
    // Never infer an entire bank's codec from expert zero. Require a single codec
    // and the same dense id range across all three matrices of each FITQ layer.
    for (const auto& [layer, format] : fitq_layers_) {
        size_t count = 0;
        for (auto role : {"gate", "up", "down"}) {
            const auto name = "blk." + std::to_string(layer) + ".ffn_" + role + "_exps.weight";
            const auto& group = expert_groups[name];
            if (group.empty() || (count && group.size() != count)) return refuse("incomplete bank " + name);
            count = group.size();
            const auto& first = pack_index_.entries[group.begin()->second];
            int id = 0;
            for (const auto& [slot, pos] : group) {
                const auto& entry = pack_index_.entries[pos];
                if (slot != id++ || entry.format != format || entry.rows != first.rows || entry.cols != first.cols)
                    return refuse("inconsistent bank " + name);
            }
        }
    }
    std::map<int, std::vector<uint64_t>> mtp_router_rows;  // MTP block (global layer id) -> sorted kept source ids
    for (const auto& kv : expert_groups) {
        const auto& em = kv.second;
        if (em.empty()) continue;
        const size_t first = em.begin()->second;
        const auto& e0 = pack_index_.entries[first];
        bool contiguous = true;
        int want = 0;
        for (const auto& ek : em) {
            if (ek.first != want++) { contiguous = false; break; }
            const auto& ee = pack_index_.entries[ek.second];
            if (ee.rows != e0.rows || ee.cols != e0.cols) contiguous = false;
        }
        int el = -1;
        if (kv.first.rfind("blk.", 0) == 0) el = std::atoi(kv.first.c_str() + 4);
        if (el >= 0 && kv.first.find("ffn_gate_exps.weight") != std::string::npos) block_experts[el] = em.size();
        const bool mtp_bank = el >= static_cast<int>(pack_n_layer_);
        if (mtp_bank && kv.first.find("ffn_gate_exps.weight") != std::string::npos) {
            std::vector<uint64_t> ids;
            for (const auto& ek : em) ids.push_back(static_cast<uint64_t>(ek.first));
            mtp_router_rows[el] = std::move(ids);
        }
        // MTP blocks may keep a pruned, non-contiguous source-id subset (Recipe D mtp.0/1/2: 44 of 128); their
        // stored bank is remapped to dense 0..kept-1 in ascending source-id order (same order as the router rows).
        if (!contiguous && !mtp_bank) continue;
        if (mtp_bank) {
            bool same = true;
            for (const auto& ek : em) {
                const auto& e1 = pack_index_.entries[ek.second];
                if (e1.rows != e0.rows || e1.cols != e0.cols) { same = false; break; }
            }
            if (!same) continue;
        }
        GgufTensorInfo t;
        t.name = kv.first;
        t.n_dims = 3;
        t.ne[0] = e0.cols;
        t.ne[1] = e0.rows;
        t.ne[2] = static_cast<uint64_t>(em.size());
        t.type = e0.converted ? kPackSub4Type : e0.disk_type;
        t.offset = pack_tensors_[first].offset;
        t.shard = pack_tensors_[first].shard;
        const size_t pos = pack_tensors_.size();
        pack_tensors_.push_back(std::move(t));
        idx_[kv.first] = pos;
        PackAlias pa;
        pa.kind = PackAlias::Kind::Experts;
        pa.per = e0.rows;
        pa.cols = e0.cols;
        for (const auto& ek : em) pa.experts.push_back(ek.second);
        pack_alias_[kv.first] = std::move(pa);
    }
    // Load-time router pruning for a pruned MTP bank whose pack router still holds the full checkpoint rows (128):
    // select the kept source rows (same dense order as the remapped expert bank) so picks in 0..kept-1 index the bank.
    // The pack's MTP expert names carry the stored slot ids (Recipe D: sparse layer-0 keep-list positions, some >= 128);
    // when a slot id is not itself a valid 128-router row, recover the true source expert id through the manifest's
    // block keep list (the packer applied block 0's list to the mtp blocks), which always lands in 0..router_rows-1.
    const auto mtp_source_rows = [&](const std::vector<uint64_t>& pack_ids, uint64_t router_rows,
                                     std::vector<uint64_t>* rows) -> bool {
        rows->clear();
        if (pack_ids.empty() || router_rows == 0) return false;
        bool direct = true;
        for (uint64_t r : pack_ids) if (r >= router_rows) { direct = false; break; }
        if (direct) { *rows = pack_ids; return true; }
        const uint64_t max_id = *std::max_element(pack_ids.begin(), pack_ids.end());
        const auto try_keep = [&](const vjpack::manifest::LayerKeep& lk) -> bool {
            if (lk.ids.size() <= max_id) return false;
            std::vector<uint64_t> cand;
            std::set<uint64_t> seen;
            for (uint64_t p : pack_ids) {
                const uint64_t s = lk.ids[static_cast<size_t>(p)];
                if (s >= router_rows || !seen.insert(s).second) return false;
                cand.push_back(s);
            }
            *rows = std::move(cand);
            return true;
        };
        for (const vjpack::manifest::LayerKeep& lk : man.prune.layers)
            if (lk.layer == 0 && try_keep(lk)) return true;
        for (const vjpack::manifest::LayerKeep& lk : man.prune.layers)
            if (try_keep(lk)) return true;
        return false;
    };
    for (auto& kv : pack_alias_) {
        PackAlias& pa = kv.second;
        if (pa.kind != PackAlias::Kind::Single || pa.entry >= pack_index_.entries.size()) continue;
        if (kv.first.rfind("blk.", 0) != 0) continue;
        const int el = std::atoi(kv.first.c_str() + 4);
        if (el < static_cast<int>(pack_n_layer_)) continue;
        const size_t dot = kv.first.find('.', 4);
        const std::string role = dot == std::string::npos ? std::string() : kv.first.substr(dot + 1);
        if (role != "ffn_gate_inp.weight" && role != "exp_probs_b.bias" && role != "exp_probs_b_vl.bias") continue;
        const auto rit = mtp_router_rows.find(el);
        if (rit == mtp_router_rows.end() || rit->second.empty()) continue;
        const vjpack::manifest::IndexEntry& pe = pack_index_.entries[pa.entry];
        if (pe.rows <= rit->second.size()) continue;  // already pruned (or no row pruning needed)
        std::vector<uint64_t> rows;
        if (!mtp_source_rows(rit->second, pe.rows, &rows) || rows.size() != rit->second.size()) continue;
        pa.kind = PackAlias::Kind::Rows;
        pa.rows = std::move(rows);
        const auto iit = idx_.find(kv.first);
        if (iit != idx_.end() && iit->second < pack_tensors_.size())
            pack_tensors_[iit->second].ne[1] = rit->second.size();
    }
    // Per-layer backbone router pruning: a ragged pack can store the full checkpoint router row block while
    // the routed bank stores a per-layer keep subset (manifest.prune.layers). Select the kept source rows in
    // the manifest's stored dense order so stored bank slot k and router row k stay aligned. A pack whose router
    // was already sliced by the packer has pe.rows == kept and is left untouched.
    std::map<uint32_t, std::vector<uint64_t>> kept_ids;
    for (const vjpack::manifest::LayerKeep& lk : man.prune.layers) {
        if (fitq_signed_ && fitq_layers_.count(lk.layer)) {
            // A failed gather must not silently leave a full router in front
            // of a dense FITQ bank (or select a different layer's width).
            if (kept_ids.count(lk.layer) || lk.ids.size() != block_experts.at(lk.layer))
                return refuse("keep list disagrees with bank at layer " + std::to_string(lk.layer));
            std::set<uint32_t> seen;
            for (auto id : lk.ids)
                if (id >= man.prune.src_experts || !seen.insert(id).second)
                    return refuse("invalid keep id at layer " + std::to_string(lk.layer));
        }
        kept_ids[lk.layer] = std::vector<uint64_t>(lk.ids.begin(), lk.ids.end());
    }
    for (auto& kv : pack_alias_) {
        PackAlias& pa = kv.second;
        if (pa.kind != PackAlias::Kind::Single || pa.entry >= pack_index_.entries.size()) continue;
        if (kv.first.rfind("blk.", 0) != 0) continue;
        const int el = std::atoi(kv.first.c_str() + 4);
        if (el < 0 || el >= static_cast<int>(pack_n_layer_)) continue;
        const size_t dot = kv.first.find('.', 4);
        const std::string role = dot == std::string::npos ? std::string() : kv.first.substr(dot + 1);
        if (role != "ffn_gate_inp.weight" && role != "exp_probs_b.bias" && role != "exp_probs_b_vl.bias") continue;
        const auto bit = block_experts.find(el);
        if (bit == block_experts.end() || !bit->second) continue;
        const uint64_t kept = bit->second;
        const vjpack::manifest::IndexEntry& pe = pack_index_.entries[pa.entry];
        if (pe.rows == kept) continue;  // already pruned (or no row pruning needed)
        const auto kit = kept_ids.find(static_cast<uint32_t>(el));
        if (pe.rows < kept || kit == kept_ids.end() || kit->second.size() != kept) {
            if (fitq_signed_ && fitq_layers_.count(el)) return refuse("router width mismatch: " + kv.first);
            continue;
        }
        std::vector<uint64_t> rows;
        std::set<uint64_t> seen;
        bool ok = true;
        for (uint64_t r : kit->second) {
            if (r >= pe.rows || !seen.insert(r).second) { ok = false; break; }
            rows.push_back(r);
        }
        if (!ok) {
            if (fitq_signed_ && fitq_layers_.count(el)) return refuse("invalid router gather: " + kv.first);
            continue;
        }
        pa.kind = PackAlias::Kind::Rows;
        pa.rows = std::move(rows);
        const auto iit = idx_.find(kv.first);
        if (iit != idx_.end() && iit->second < pack_tensors_.size())
            pack_tensors_[iit->second].ne[1] = kept;
    }
    pack_mode_ = true;
    return true;
}

const WeightStreamer::PackAlias* WeightStreamer::find_alias(const std::string& name) const {
    const auto it = pack_alias_.find(name);
    return it == pack_alias_.end() ? nullptr : &it->second;
}

const vjpack::manifest::IndexEntry* WeightStreamer::resolve_entry(const std::string& name) const {
    if (!pack_mode_) return nullptr;
    if (const vjpack::manifest::IndexEntry* pe = pack_index_.find(name)) return pe;
    const PackAlias* pa = find_alias(name);
    if (!pa || (pa->kind != PackAlias::Kind::Single && pa->kind != PackAlias::Kind::Rows) ||
        pa->entry >= pack_index_.entries.size())
        return nullptr;
    return &pack_index_.entries[pa->entry];
}

const std::vector<uint8_t>* WeightStreamer::override_bytes(const std::string& name) const {
    if (overrides_.empty()) return nullptr;
    if (const auto it = overrides_.find(name); it != overrides_.end()) return &it->second;
    if (const vjpack::manifest::IndexEntry* pe = resolve_entry(name)) {
        if (const auto it = overrides_.find(pe->name); it != overrides_.end()) return &it->second;
    }
    return nullptr;
}

void WeightStreamer::rebuild_override_info(const std::string& canonical) {
    const auto it = overrides_.find(canonical);
    if (it == overrides_.end()) { override_infos_.erase(canonical); return; }
    const vjpack::manifest::IndexEntry* pe = pack_index_.find(canonical);
    uint64_t cols = pe ? pe->cols : 1;
    uint32_t type = pe ? pe->disk_type : 0;
    const uint64_t rb = disk_row_bytes(type, cols);
    if (!rb) return;
    const uint64_t rows = static_cast<uint64_t>(it->second.size()) / rb;
    GgufTensorInfo info{};
    info.name = canonical;
    info.n_dims = 2;
    info.ne[0] = cols;
    info.ne[1] = rows;
    info.type = type;
    if (pe) {
        info.offset = pe->offset;
    }
    if (const size_t pos = pack_index_.index_of(canonical); pos != std::string::npos && pos < pack_tensors_.size()) {
        info.offset = pack_tensors_[pos].offset;
        info.shard = pack_tensors_[pos].shard;
    }
    override_infos_[canonical] = info;
}

void WeightStreamer::set_source_override(const std::string& name, std::vector<uint8_t> bytes) {
    std::string key = name;
    if (pack_mode_) {
        if (const vjpack::manifest::IndexEntry* pe = resolve_entry(name)) key = pe->name;
        else if (const vjpack::manifest::IndexEntry* pe = pack_index_.find(name)) key = pe->name;
    }
    overrides_[key] = std::move(bytes);
    rebuild_override_info(key);
    // Also alias any blk.<N>.<role> synthetic info whose underlying entry is this canonical tensor.
    for (const auto& kv : pack_alias_) {
        if (kv.second.kind == PackAlias::Kind::Single && kv.second.entry < pack_index_.entries.size() &&
            pack_index_.entries[kv.second.entry].name == key && override_infos_.count(key)) {
            GgufTensorInfo copy = override_infos_[key];
            copy.name = kv.first;
            override_infos_[kv.first] = copy;
        }
    }
}

void WeightStreamer::set_source_overrides(const std::vector<std::pair<std::string, std::vector<uint8_t>>>& all) {
    for (const auto& kv : all) set_source_override(kv.first, kv.second);
}

void WeightStreamer::clear_source_overrides() {
    overrides_.clear();
    override_infos_.clear();
}

const vjpack::manifest::IndexEntry* WeightStreamer::pack_entry(const std::string& name) const {
    return pack_mode_ ? resolve_entry(name) : nullptr;
}

bool WeightStreamer::pack_scale_name(const std::string& name, std::string* scale_name) const {
    if (!pack_mode_ || !scale_name) return false;
    const vjpack::manifest::IndexEntry* pe = resolve_entry(name);
    if (!pe) return false;
    const std::string sn = weight_to_scale_name(pe->name);
    if (sn.empty() || !pack_index_.find(sn)) return false;
    *scale_name = sn;
    return true;
}

bool WeightStreamer::pack_converted(const std::string& name) const {
    const vjpack::manifest::IndexEntry* pe = resolve_entry(name);
    if (!pe) {
        if (const PackAlias* pa = find_alias(name); pa && pa->kind == PackAlias::Kind::Experts && !pa->experts.empty())
            pe = &pack_index_.entries[pa->experts[0]];
    }
    return pe != nullptr && pe->converted;
}

bool WeightStreamer::pack_format(const std::string& name, quant::NativeFormat* fmt) const {
    if (!pack_mode_ || !fmt) return false;
    const vjpack::manifest::IndexEntry* pe = resolve_entry(name);
    if (!pe) {
        if (const PackAlias* pa = find_alias(name); pa && pa->kind == PackAlias::Kind::Experts && !pa->experts.empty())
            pe = &pack_index_.entries[pa->experts[0]];
    }
    if (!pe || !pe->converted || vjpack::manifest::fitq_tile_bytes(pe->format)) return false;
    *fmt = static_cast<quant::NativeFormat>(pe->format);
    return true;
}

bool WeightStreamer::pack_span(uint64_t off, uint64_t len, std::string* path, uint64_t* at, std::string* why) const {
    for (size_t sh = pack_shard_path_.size(); sh-- > 0;) {  // last shard whose base is <= off
        if (off >= pack_shard_base_[sh]) {
            const uint64_t rel = off - pack_shard_base_[sh];
            if (rel + len > pack_index_.data_bytes - pack_shard_base_[sh]) {
                if (why) *why = "range " + std::to_string(off) + "+" + std::to_string(len) +
                                " runs past the payload";
                return false;
            }
            *path = pack_shard_path_[sh];
            *at = rel;
            return true;
        }
    }
    if (why) *why = "range " + std::to_string(off) + "+" + std::to_string(len) + " starts before the payload";
    return false;
}

// One sub-4-bit tensor of a pack, rows [r0, r1) at their settled planes. The payload holds the codes of every row,
// then four zero guard words, then the per-group metadata; a row slice is therefore two contiguous reads that
// concatenate to exactly the image the kernels bind (plane 0 the codes, plane 1 the metadata). Nothing is decoded or
// re-quantised, so a pack read cannot change a weight. A non-projection consumer (GemvF32 / FP32 vector image)
// instead decodes the stored planes to FP32 rows: the pack may have converted a matrix -- e.g. Recipe D's
// mtp.2.markov_head.head.weight, converted because its leaf is "head" -- that the lowered plan reads through
// GemvF32, whose kernel expects a plain FP32 weight matrix.
bool WeightStreamer::pack_sub4_image(const std::string& name, const vjpack::manifest::IndexEntry& e,
                                     quant::NativeFormat fmt, bool projection, uint64_t r0, uint64_t r1,
                                     TensorImage* out, std::string* why, uint64_t c0, uint64_t c1) {
    if (!out) {
        if (why) *why = name + ": null output";
        return false;
    }
    if (!projection) {
        const quant::NativeFormat stored = static_cast<quant::NativeFormat>(e.format);
        if (r1 <= r0 || r1 > e.rows || !e.cols || !e.group || (e.cols % 32)) {
            if (why) *why = name + ": row range [" + std::to_string(r0) + ", " + std::to_string(r1) + ") is empty or "
                            "outside its " + std::to_string(e.rows) + " rows";
            return false;
        }
        if (c1 == 0 && c0 == 0) c1 = e.cols;
        if (c1 <= c0 || c1 > e.cols) {
            if (why) *why = name + ": column range [" + std::to_string(c0) + ", " + std::to_string(c1) + ") is empty or "
                            "outside its " + std::to_string(e.cols) + " columns";
            return false;
        }
        uint64_t qs_row = 0, dm_row = 0, guard = 0, bits = 0;
        if (stored == quant::NativeFormat::VJ_Q4_DOT8) {
            qs_row = e.cols / 2;
            dm_row = e.cols / 32 * 2;
            guard = 0;
        } else if (stored == quant::NativeFormat::VJ_Q2_DOT8 || stored == quant::NativeFormat::VJ_Q3_DOT8) {
            if (e.cols % e.group) {
                if (why) *why = name + ": columns " + std::to_string(e.cols) + " are not aligned to group " +
                                std::to_string(e.group);
                return false;
            }
            bits = quant::sub4_bits(stored);
            qs_row = e.cols / 32 * bits * 4;
            dm_row = e.cols / e.group * 4;
            guard = 16;  // four zero guard words between the code plane and the metadata
        } else {
            if (why) *why = name + ": format " + std::to_string(e.format) + " has no FP32 decode path";
            return false;
        }
        if (!qs_row || !dm_row || e.rows * (qs_row + dm_row) + guard != e.bytes) {
            if (why) *why = name + ": the payload size does not describe " + std::to_string(e.rows) + "x" +
                            std::to_string(e.cols) + " " + quant::native_format_name(stored) + " at group " +
                            std::to_string(e.group);
            return false;
        }
        const uint64_t rows = r1 - r0;
        const uint64_t qs_at = e.offset, dm_at = e.offset + e.rows * qs_row + guard;
        const uint64_t code_span = rows * qs_row, dm_span = rows * dm_row;
        if ((code_span & 3u) || (dm_span & 3u) || (code_span + dm_span) > (1ull << 31)) {
            if (why) *why = name + ": FP32 decode extent is not a bounded whole-word range";
            return false;
        }
        std::vector<uint32_t> code(static_cast<size_t>(code_span / 4u));
        std::vector<uint32_t> meta(static_cast<size_t>(dm_span / 4u));
        auto read_span = [&](uint64_t off, uint64_t len, uint8_t* dst, std::string* err) -> bool {
            std::string path;
            uint64_t at = 0;
            if (!pack_span(off, len, &path, &at, err)) return false;
            tier::StreamReader rd(path);
            if (!rd.ok(err) || !rd.read(at, len, dst, err)) return false;
            return true;
        };
        const uint64_t cap = ((std::max(code_span, dm_span) + (2ull << 20) - 1) & ~((2ull << 20) - 1));
        void* raw = std::aligned_alloc(2ull << 20, cap ? cap : (2ull << 20));
        if (!raw) {
            if (why) *why = name + ": out of host memory staging its FP32 decode";
            return false;
        }
        std::unique_ptr<uint8_t, void (*)(void*)> stage(static_cast<uint8_t*>(raw), std::free);
        std::string ewhy;
        if (!read_span(qs_at + r0 * qs_row, code_span, stage.get(), &ewhy)) {
            if (why) *why = name + ": " + ewhy;
            return false;
        }
        std::memcpy(code.data(), stage.get(), static_cast<size_t>(code_span));
        if (!read_span(dm_at + r0 * dm_row, dm_span, stage.get(), &ewhy)) {
            if (why) *why = name + ": " + ewhy;
            return false;
        }
        std::memcpy(meta.data(), stage.get(), static_cast<size_t>(dm_span));
        const uint64_t out_cols = c1 - c0;
        if (out_cols > UINT64_MAX / sizeof(float) / rows || rows * out_cols * sizeof(float) > (1ull << 31)) {
            if (why) *why = name + ": FP32 vector image exceeds the 2 GiB host staging bound";
            return false;
        }
        out->bytes.assign(static_cast<size_t>(rows * out_cols * sizeof(float)), 0);
        out->plane_off = {0};
        float* dst = reinterpret_cast<float*>(out->bytes.data());
        const uint64_t qw_row = qs_row / 4u, mw_row = dm_row / 4u;
        if (stored == quant::NativeFormat::VJ_Q4_DOT8) {
            for (uint64_t r = 0; r < rows; ++r) {
                const uint32_t* qrow = code.data() + r * qw_row;
                const uint16_t* srow = reinterpret_cast<const uint16_t*>(meta.data() + r * mw_row);
                float* y = dst + r * out_cols;
                for (uint64_t c = c0; c < c1; ++c) {
                    const uint32_t nib = (qrow[c >> 3] >> (4u * (c & 7u))) & 0xFu;
                    const int32_t sv = nib >= 8u ? static_cast<int32_t>(nib) - 16 : static_cast<int32_t>(nib);
                    y[c - c0] = static_cast<float>(sv) * quant::fp16_to_f32(srow[c >> 5]);
                }
            }
        } else {  // VJ_Q2_DOT8 / VJ_Q3_DOT8 (affine group metadata, zero-guarded code plane)
            for (uint64_t r = 0; r < rows; ++r) {
                const uint32_t* qrow = code.data() + r * qw_row;
                const uint32_t* mrow = meta.data() + r * mw_row;
                float* y = dst + r * out_cols;
                for (uint64_t c = c0; c < c1; ++c) {
                    const uint64_t b = c / 32u, k = c % 32u;
                    const uint32_t* qb = qrow + b * bits;
                    const uint32_t lo = (qb[k >> 4] >> (4u * ((k & 15u) >> 1) + 2u * (k & 1u))) & 3u;
                    uint32_t q = lo;
                    if (bits == 3u)
                        q |= ((qb[2] >> (4u * ((k & 15u) >> 1) + 2u * (k >> 4) + (k & 1u))) & 1u) << 2;
                    const uint32_t dm = mrow[c / e.group];
                    const float sc = quant::fp16_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
                    const float zp = quant::fp16_to_f32(static_cast<uint16_t>(dm >> 16));
                    y[c - c0] = sc * (static_cast<float>(q) - zp);
                }
            }
        }
        {
            const std::lock_guard<std::mutex> g(st_mu_);
            ++st_.tensors;
            st_.image_bytes += out->bytes.size();
            st_.disk_bytes += code_span + dm_span;
        }
        return true;
    }
    if (e.format != static_cast<uint32_t>(fmt)) {
        if (why) *why = name + ": the payload holds format " + std::to_string(e.format) + ", not the settled one " +
                        std::to_string(static_cast<uint32_t>(fmt));
        return false;
    }
    if (r1 <= r0 || r1 > e.rows || !e.cols || !e.group || (e.cols % 32)) {
        if (why) *why = name + ": row range [" + std::to_string(r0) + ", " + std::to_string(r1) + ") is empty or "
                        "outside its " + std::to_string(e.rows) + " rows";
        return false;
    }
    if (c1 == 0 && c0 == 0) c1 = e.cols;
    if (c1 <= c0 || c1 > e.cols) {
        if (why) *why = name + ": column range [" + std::to_string(c0) + ", " + std::to_string(c1) + ") is empty or "
                        "outside its " + std::to_string(e.cols) + " columns";
        return false;
    }
    uint64_t qs_row = 0, dm_row = 0, guard = 0;
    if (fmt == quant::NativeFormat::VJ_Q4_DOT8) {
        qs_row = e.cols / 2;
        dm_row = e.cols / 32 * 2;
        guard = 0;
    } else if (fmt == quant::NativeFormat::VJ_Q2_DOT8 || fmt == quant::NativeFormat::VJ_Q3_DOT8) {
        if (e.cols % e.group) {
            if (why) *why = name + ": columns " + std::to_string(e.cols) + " are not aligned to group " + std::to_string(e.group);
            return false;
        }
        const uint64_t bits = quant::sub4_bits(fmt);
        qs_row = e.cols / 32 * bits * 4;
        dm_row = e.cols / e.group * 4;
        guard = 16;  // four zero guard words between the code plane and the metadata
    } else {
        if (why) *why = name + ": format " + quant::native_format_name(fmt) + " has no packed plane layout";
        return false;
    }
    if (!qs_row || !dm_row || e.rows * (qs_row + dm_row) + guard != e.bytes) {
        if (why) *why = name + ": the payload size does not describe " + std::to_string(e.rows) + "x" +
                        std::to_string(e.cols) + " " + quant::native_format_name(fmt) + " at group " +
                        std::to_string(e.group);
        return false;
    }
    const uint64_t unit = fmt == quant::NativeFormat::VJ_Q4_DOT8 ? 32 : e.group;
    if (c0 % unit || c1 % unit) {
        if (why) *why = name + ": column slice [" + std::to_string(c0) + ", " + std::to_string(c1) +
                        ") is not aligned to " + std::to_string(unit) + "-column units";
        return false;
    }
    const uint64_t qs_at = e.offset;
    const uint64_t dm_at = e.offset + e.rows * qs_row + guard;
    const uint64_t rows = r1 - r0;
    const bool whole = r0 == 0 && rows == e.rows && c0 == 0 && c1 == e.cols;
    const uint64_t qs_slice_row = (fmt == quant::NativeFormat::VJ_Q4_DOT8) ? (c1 - c0) / 2
                               : (c1 - c0) / 32 * quant::sub4_bits(fmt) * 4;
    const uint64_t dm_slice_row = (fmt == quant::NativeFormat::VJ_Q4_DOT8) ? (c1 - c0) / 32 * 2
                               : (c1 - c0) / e.group * 4;
    const uint64_t qs_len = rows * qs_slice_row + (whole ? guard : 0);
    const uint64_t dm_len = rows * dm_slice_row;
    out->bytes.assign(static_cast<size_t>(qs_len + dm_len), 0);
    out->plane_off.assign({0, qs_len});

    auto read_span = [&](uint64_t off, uint64_t len, uint8_t* dst, std::string* err) -> bool {
        std::string path;
        uint64_t at = 0;
        if (!pack_span(off, len, &path, &at, err)) return false;
        tier::StreamReader rd(path);
        if (!rd.ok(err) || !rd.read(at, len, dst, err)) return false;
        return true;
    };
    // Read the covering row band from each plane through an aligned staging buffer, then assemble the (possibly
    // column-sliced) output rows. The guard words belong to the whole-tensor code plane and are emitted only when
    // the complete tensor is served.
    const uint64_t cap = ((std::max(rows * qs_row, rows * dm_row) + (2ull << 20) - 1) & ~((2ull << 20) - 1));
    void* raw = std::aligned_alloc(2ull << 20, cap ? cap : (2ull << 20));
    if (!raw) {
        if (why) *why = name + ": out of host memory staging its planes";
        return false;
    }
    std::unique_ptr<uint8_t, void (*)(void*)> stage(static_cast<uint8_t*>(raw), std::free);
    std::string ewhy;
    // Code plane span for rows [r0, r1): all columns of those rows.
    const uint64_t code_span = rows * qs_row;
    const uint64_t code_col_off = (fmt == quant::NativeFormat::VJ_Q4_DOT8) ? c0 / 2
                                : c0 / 32 * quant::sub4_bits(fmt) * 4;
    if (code_span > cap) {
        if (why) *why = name + ": code plane staging overflow";
        return false;
    }
    if (!read_span(qs_at + r0 * qs_row, code_span, stage.get(), &ewhy)) {
        if (why) *why = name + ": " + ewhy;
        return false;
    }
    if (c0 == 0 && c1 == e.cols) {
        std::memcpy(out->bytes.data(), stage.get(), static_cast<size_t>(rows * qs_slice_row));
    } else {
        for (uint64_t i = 0; i < rows; ++i)
            std::memcpy(out->bytes.data() + i * qs_slice_row, stage.get() + i * qs_row + code_col_off,
                        static_cast<size_t>(qs_slice_row));
    }
    // Metadata plane span for rows [r0, r1).
    const uint64_t dm_span = rows * dm_row;
    const uint64_t dm_col_off = (fmt == quant::NativeFormat::VJ_Q4_DOT8) ? c0 / 32 * 2
                                                                        : c0 / e.group * 4;
    if (dm_span > cap) {
        if (why) *why = name + ": metadata plane staging overflow";
        return false;
    }
    if (!read_span(dm_at + r0 * dm_row, dm_span, stage.get(), &ewhy)) {
        if (why) *why = name + ": " + ewhy;
        return false;
    }
    if (c0 == 0 && c1 == e.cols) {
        std::memcpy(out->bytes.data() + qs_len, stage.get(), static_cast<size_t>(rows * dm_slice_row));
    } else {
        for (uint64_t i = 0; i < rows; ++i)
            std::memcpy(out->bytes.data() + qs_len + i * dm_slice_row, stage.get() + i * dm_row + dm_col_off,
                        static_cast<size_t>(dm_slice_row));
    }
    {
        const std::lock_guard<std::mutex> g(st_mu_);
        ++st_.tensors;
        st_.image_bytes += out->bytes.size();
        st_.disk_bytes += code_span + dm_span;
    }
    return true;
}

bool WeightStreamer::image(const std::string& name, quant::NativeFormat fmt, bool projection, uint64_t r0, uint64_t r1,
                           TensorImage* out, std::string* why, uint64_t c0, uint64_t c1,
                           const float* diag_gamma, uint64_t diag_gamma_len) {
    if (pack_mode_) {
        // Whole-checkpoint override buffers (the converter's prune rule truncated some non-expert tensors): serve the
        // verified source bytes transparently, using the underlying entry's disk type / column count.
        if (const std::vector<uint8_t>* ov = override_bytes(name)) {
            const GgufTensorInfo* oi = find(name);
            const vjpack::manifest::IndexEntry* pe = resolve_entry(name);
            const uint64_t cols = oi ? oi->ne[0] : (pe ? pe->cols : 1);
            const uint32_t type = oi ? oi->type : (pe ? pe->disk_type : 0);
            const uint64_t rb = disk_row_bytes(type, cols);
            std::string e;
            if (!rb || !out) {
                if (why) *why = name + ": override row geometry unavailable";
                return false;
            }
            const uint64_t rows = static_cast<uint64_t>(ov->size()) / rb;
            if (ov->size() % rb || r1 <= r0 || r1 > rows) {
                if (why) *why = name + ": override row range [" + std::to_string(r0) + ", " + std::to_string(r1) +
                                ") outside " + std::to_string(rows) + " rows";
                return false;
            }
            if (c0 || c1) {
                if (why) *why = name + ": a column slice of an override buffer is not served";
                return false;
            }
            if (!device_image(fmt, type, ov->data() + r0 * rb, r1 - r0, cols, projection, out, &e,
                              diag_gamma, diag_gamma_len, 0, nullptr)) {
                if (why) *why = name + ": " + e;
                return false;
            }
            return true;
        }
        const PackAlias* pa = find_alias(name);
        if (pa && pa->kind == PackAlias::Kind::Rows) {
            const vjpack::manifest::IndexEntry& pe = pack_index_.entries[pa->entry];
            const uint64_t rb = disk_row_bytes(pe.disk_type, pe.cols);
            if (!rb || !pe.cols || r1 <= r0 || r1 > pa->rows.size()) {
                if (why) *why = name + ": pruned-row range [" + std::to_string(r0) + ", " + std::to_string(r1) +
                                ") is empty or outside " + std::to_string(pa->rows.size()) + " kept rows";
                return false;
            }
            if (c0 || c1) {
                if (why) *why = name + ": a column slice of a pruned-row tensor is not served";
                return false;
            }
            if (r1 - r0 > std::numeric_limits<std::ptrdiff_t>::max() / rb) {
                if (why) *why = name + ": pruned-row image size overflow";
                return false;
            }
            std::vector<uint8_t> src(static_cast<size_t>((r1 - r0) * rb));
            for (uint64_t i = r0; i < r1; ++i) {
                const uint64_t row = pa->rows[i];
                if (row >= pe.rows) {
                    if (why) *why = name + ": kept source row " + std::to_string(row) + " >= " + std::to_string(pe.rows);
                    return false;
                }
                std::vector<uint8_t> part;
                std::string re;
                if (!read_range(pe.name, row * rb, rb, &part, &re)) {
                    if (why) *why = name + ": " + re;
                    return false;
                }
                if (part.size() != rb) {
                    if (why) *why = name + ": short source row read";
                    return false;
                }
                std::memcpy(src.data() + static_cast<size_t>((i - r0) * rb), part.data(), static_cast<size_t>(rb));
            }
            std::string de;
            if (!device_image(fmt, pe.disk_type, src.data(), r1 - r0, pe.cols, projection, out, &de,
                              diag_gamma, diag_gamma_len, 0, nullptr)) {
                if (why) *why = name + ": " + de;
                return false;
            }
            return true;
        }
        if (pa && pa->kind == PackAlias::Kind::Experts) {
            const uint64_t per = pa->per;
            if (!per || r1 <= r0 || r1 > per * pa->experts.size()) {
                if (why) *why = name + ": expert row range [" + std::to_string(r0) + ", " + std::to_string(r1) + ") is invalid";
                return false;
            }
            const uint64_t e0 = r0 / per, e1 = (r1 - 1) / per;
            TensorImage acc;
            for (uint64_t e = e0; e <= e1; ++e) {
                if (e >= pa->experts.size()) {
                    if (why) *why = name + ": expert row range runs past the bank";
                    return false;
                }
                const uint64_t l0 = std::max(r0, e * per) - e * per;
                const uint64_t l1 = std::min(r1, (e + 1) * per) - e * per;
                const vjpack::manifest::IndexEntry& pe = pack_index_.entries[pa->experts[e]];
                TensorImage part;
                std::string ew;
                if (!image(pe.name, fmt, projection, l0, l1, &part, &ew, c0, c1, diag_gamma, diag_gamma_len)) {
                    if (why) *why = name + " expert " + std::to_string(e) + ": " + ew;
                    return false;
                }
                if (acc.plane_off.empty()) {
                    acc.plane_off = part.plane_off;
                    acc.bytes = std::move(part.bytes);
                    continue;
                }
                if (part.plane_off.size() != acc.plane_off.size()) {
                    if (why) *why = name + ": expert images disagree on the plane geometry";
                    return false;
                }
                const size_t np = acc.plane_off.size();
                std::vector<std::vector<uint8_t>> planes(np);
                for (size_t pl = 0; pl < np; ++pl) {
                    const uint64_t a0 = acc.plane_off[pl];
                    const uint64_t a1 = pl + 1 < np ? acc.plane_off[pl + 1] : acc.bytes.size();
                    const uint64_t b0 = part.plane_off[pl];
                    const uint64_t b1 = pl + 1 < part.plane_off.size() ? part.plane_off[pl + 1] : part.bytes.size();
                    if (b1 - b0 != a1 - a0) {
                        if (why) *why = name + ": expert images disagree on the plane size";
                        return false;
                    }
                    planes[pl].insert(planes[pl].end(), acc.bytes.begin() + static_cast<std::ptrdiff_t>(a0),
                                      acc.bytes.begin() + static_cast<std::ptrdiff_t>(a1));
                    planes[pl].insert(planes[pl].end(), part.bytes.begin() + static_cast<std::ptrdiff_t>(b0),
                                      part.bytes.begin() + static_cast<std::ptrdiff_t>(b1));
                }
                acc.plane_off.clear();
                acc.bytes.clear();
                for (size_t pl = 0; pl < np; ++pl) {
                    acc.plane_off.push_back(acc.bytes.size());
                    acc.bytes.insert(acc.bytes.end(), planes[pl].begin(), planes[pl].end());
                }
            }
            *out = std::move(acc);
            return true;
        }
        const vjpack::manifest::IndexEntry* pe = resolve_entry(name);
        if (pa && pa->kind == PackAlias::Kind::Single && pa->entry < pack_index_.entries.size())
            pe = &pack_index_.entries[pa->entry];
        if (pe && pe->converted && diag_gamma && diag_gamma_len) {
            // Settled planes are served verbatim, so a gamma cannot be folded here. Dropping it silently would lose the norm's
            // weight (its op is bound without one once absorbed): refuse with the marker that rolls the gamma back.
            if (why) *why = std::string(rmsnorm_absorb::kFoldNotRepresentable) + ": " + name + " is a converted pack tensor";
            return false;
        }
        if (pe && pe->converted) return pack_sub4_image(pe->name, *pe, fmt, projection, r0, r1, out, why, c0, c1);
        if (!pe && !pa) {
            if (why) *why = name + ": the pack index has no entry for this tensor";
            return false;
        }
        if (pe && pe->disk_type == static_cast<uint32_t>(quant::DiskQuantType::F8_E4M3)) {
            const std::string sn = weight_to_scale_name(pe->name);
            if (!sn.empty() && pack_index_.find(sn))
                return fp8_block_image(pe->name, sn, pack_block_br_, pack_block_bc_, fmt, r0, r1, c0, c1, out, why,
                                       diag_gamma, diag_gamma_len);
        }
    }
    const GgufTensorInfo* t = find(name);
    if (!t) {
        if (why) *why = name + " is not in the artifact";
        return false;
    }
    const uint64_t cols = t->ne[0];
    const uint64_t rb = disk_row_bytes(t->type, cols);
    const uint64_t limit = static_cast<uint64_t>(std::numeric_limits<std::ptrdiff_t>::max());
    uint64_t tensor_rows = 0;
    if (!folded_rows(*t, tensor_rows) || r1 > tensor_rows || !rb || r1 <= r0 || cols > UINT32_MAX || r1 - r0 > UINT32_MAX ||
        r1 > limit / rb || r1 - r0 > limit / rb ||
        (r1 - r0) > limit / cols / sizeof(float)) {
        if (why) *why = name + ": unsupported row geometry";
        return false;
    }
    std::string e;
    if (fmt == quant::NativeFormat::VJ_Q4_DOT8 && projection && dense_w4_opt_in()) {
        if (dense_w4_forbidden(name)) {
            if (why) *why = name + ": VEGAJET_DENSE_W4=1 keeps routers / norms lossless (not a dense projection)";
            return false;
        }
        note_dense_w4(name, r1 - r0, cols);
    }
    const bool k_slice = c0 != 0 || c1 != 0;
    if (k_slice && !k_slice_ok(fmt, t->type, cols, c0, c1, &e)) {
        if (why) *why = name + ": " + e;
        return false;
    }
    const size_t len = static_cast<size_t>((r1 - r0) * rb);
    if (!k_slice && !pre_name_.empty() && name == pre_name_ && r1 * rb <= pre_bytes_) {  // preloaded whole rows: no copy
        if (!device_image(fmt, t->type, front_.p.get() + r0 * rb, r1 - r0, cols, projection, out, &e,
                          diag_gamma, diag_gamma_len, 0, &len)) {
            if (why) *why = name + ": " + e;
            return false;
        }
        const std::lock_guard<std::mutex> g(st_mu_);
        ++st_.tensors;
        st_.image_bytes += out->bytes.size();
        return true;
    }
    if (len > limit - ((2ull << 20) - 1)) { if (why) *why = name + ": allocation size overflow"; return false; }
    const uint64_t cap = (len + (2ull << 20) - 1) & ~((2ull << 20) - 1);
    void* raw = std::aligned_alloc(2ull << 20, cap);
    if (!raw) {
        if (why) *why = "out of host memory reading " + name;
        return false;
    }
    std::unique_ptr<uint8_t, void (*)(void*)> buf(static_cast<uint8_t*>(raw), std::free);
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
    size_t compact_bytes = len;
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
            const size_t sl_bytes = sl.size() * sizeof(float);
            if (!device_image(fmt, 0 /* F32 */, reinterpret_cast<const uint8_t*>(sl.data()), rows, n, projection, out, &e,
                              diag_gamma, diag_gamma_len, c0, &sl_bytes)) {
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
        compact_bytes = static_cast<size_t>((r1 - r0) * sb);
    }
    if (!device_image(fmt, t->type, buf.get(), r1 - r0, out_cols, projection, out, &e,
                      diag_gamma, diag_gamma_len, c0, &compact_bytes)) {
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

bool WeightStreamer::read_range(const std::string& name, uint64_t byte_off, uint64_t len, std::vector<uint8_t>* out,
                                std::string* why) {
    if (!out) {
        if (why) *why = name + ": null output";
        return false;
    }
    if (pack_mode_) {
        if (const std::vector<uint8_t>* ov = override_bytes(name)) {
            if (byte_off > ov->size() || len > ov->size() - byte_off) {
                if (why) *why = name + ": override range " + std::to_string(byte_off) + "+" + std::to_string(len) +
                                " exceeds " + std::to_string(ov->size()) + " B";
                return false;
            }
            out->assign(ov->begin() + static_cast<std::ptrdiff_t>(byte_off),
                        ov->begin() + static_cast<std::ptrdiff_t>(byte_off + len));
            return true;
        }
    }
    std::string path;
    uint64_t base = 0;
    if (!locate(name, &path, &base)) {
        if (why) *why = name + " is not in the artifact";
        return false;
    }
    constexpr uint64_t kAlignB = 2ull << 20;  // tier::StreamReader::read: O_DIRECT destination alignment
    if (!len || len > (uint64_t(1) << 40)) {
        if (why) *why = name + ": empty or absurd read length";
        return false;
    }
    void* raw = std::aligned_alloc(kAlignB, (len + kAlignB - 1) & ~(kAlignB - 1));
    if (!raw) {
        if (why) *why = "out of host memory reading " + name;
        return false;
    }
    std::unique_ptr<uint8_t, void (*)(void*)> buf(static_cast<uint8_t*>(raw), std::free);
    const unsigned fthreads = fastload::env_threads();
    const bool fast = fthreads >= 2 && len >= (1ull << 20);
    if (fast) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            if (why) *why = name + ": cannot open artifact shard: " + std::strerror(errno);
            return false;
        }
        const bool ok = fastload::parallel_pread(fd, buf.get(), len, base + byte_off, fthreads);
        const int saved_errno = errno;
        ::close(fd);
        if (!ok) {
            if (why) *why = name + ": parallel pread failed: " + std::strerror(saved_errno);
            return false;
        }
        out->assign(buf.get(), buf.get() + len);
        const std::lock_guard<std::mutex> g(st_mu_);
        ++st_.tensors;
        st_.disk_bytes += len;
        st_.reader = "pread-parallel";
        return true;
    }
    std::string e;
    tier::StreamReader rd(path);
    if (!rd.ok(&e) || !rd.read(base + byte_off, len, buf.get(), &e)) {
        if (why) *why = name + ": " + e;
        return false;
    }
    out->assign(buf.get(), buf.get() + len);
    const std::lock_guard<std::mutex> g(st_mu_);
    ++st_.tensors;
    st_.disk_bytes += len;
    st_.reader = rd.backend_name();
    return true;
}

bool WeightStreamer::fp8_block_bf16(const std::string& name, const std::string& scale_name, uint64_t br, uint64_t bc,
                                    uint64_t r0, uint64_t r1, TensorImage* out, std::string* why) {
    const auto no = [&](const std::string& m) {
        if (why) *why = name + ": " + m;
        return false;
    };
    const GgufTensorInfo* t = find(name);
    const GgufTensorInfo* sc = find(scale_name);
    if (!t || !sc || !out) return no("weight or scale tensor is not in the artifact");
    const uint64_t cols = t->ne[0], rows = t->ne[1];
    if (!cols || !rows || !br || !bc || r1 <= r0 || r1 > rows) return no("bad geometry or row range");
    const uint64_t sc_cols = (cols + bc - 1) / bc, sc_rows = (rows + br - 1) / br;
    if (sc->ne[0] != sc_cols || sc->ne[1] != sc_rows)
        return no("scale grid " + std::to_string(sc->ne[1]) + "x" + std::to_string(sc->ne[0]) + " does not cover " +
                  std::to_string(rows) + "x" + std::to_string(cols) + " at block " + std::to_string(br) + "x" + std::to_string(bc));
    std::vector<uint8_t> wb, sb;
    std::string e;
    if (!read_range(name, r0 * cols, (r1 - r0) * cols, &wb, &e)) return no(e);
    const uint64_t g0 = r0 / br, g1 = (r1 + br - 1) / br;
    if (!read_range(scale_name, g0 * sc_cols, (g1 - g0) * sc_cols, &sb, &e)) return no(e);
    // dequant_rows indexes the grid from row 0: hand it the slice with rows shifted to the first block row it holds
    const uint64_t rb0 = g0 * br;
    std::vector<uint8_t> wfull;  // rows [rb0, r1) so the block rows line up with the sliced grid
    if (rb0 == r0) {
        wfull.swap(wb);
    } else {
        if (!read_range(name, rb0 * cols, (r1 - rb0) * cols, &wfull, &e)) return no(e);
    }
    std::vector<uint16_t> img((r1 - r0) * cols);
    if (!fp8bf16::dequant_rows(wfull.data(), sb.data(), r1 - rb0, cols, br, bc, r0 - rb0, r1 - rb0, img.data(), &e)) return no(e);
    *out = TensorImage{};
    out->plane_off.push_back(0);
    out->bytes.resize(img.size() * 2);
    std::memcpy(out->bytes.data(), img.data(), out->bytes.size());
    const std::lock_guard<std::mutex> g(st_mu_);
    st_.image_bytes += out->bytes.size();
    return true;
}

bool WeightStreamer::fp8_block_native(const std::string& name, const std::string& scale_name, uint64_t br, uint64_t bc,
                                      uint64_t r0, uint64_t r1, TensorImage* out, std::string* why) {
    const auto no = [&](const std::string& m) {
        if (why) *why = name + ": " + m;
        return false;
    };
    const GgufTensorInfo* t = find(name);
    const GgufTensorInfo* sc = find(scale_name);
    if (!t || !sc || !out) return no("weight or scale tensor is not in the artifact");
    const uint64_t cols = t->ne[0], rows = t->ne[1];
    // the whole tensor, or (VJ_DS41_WOA_TP3) a row strip that starts and ends on the scale block, so its grid rows are exact
    if (!cols || !rows || !br || !bc || r1 <= r0 || r1 > rows || (r0 % br) || (r1 != rows && (r1 % br)))
        return no("native FP8 image needs the whole tensor or whole " + std::to_string(br) + "-row scale blocks");
    const uint64_t sc_cols = (cols + bc - 1) / bc, sc_rows = (rows + br - 1) / br;
    if (sc->ne[0] != sc_cols || sc->ne[1] != sc_rows) return no("scale grid does not cover the weight at the given block");
    std::vector<uint8_t> wb, sb;
    std::string e;
    const uint64_t g0 = r0 / br, g1 = (r1 + br - 1) / br;
    if (!read_range(name, r0 * cols, (r1 - r0) * cols, &wb, &e)) return no(e);
    if (!read_range(scale_name, g0 * sc_cols, (g1 - g0) * sc_cols, &sb, &e)) return no(e);
    for (const uint8_t s : sb)
        if (s == 0xFF) return no("non-finite UE8M0 scale (0xFF)");
    *out = TensorImage{};
    out->plane_off.push_back(0);
    out->bytes.resize(wb.size() + sb.size());
    std::memcpy(out->bytes.data(), wb.data(), wb.size());
    std::memcpy(out->bytes.data() + wb.size(), sb.data(), sb.size());
    const std::lock_guard<std::mutex> g(st_mu_);
    st_.image_bytes += out->bytes.size();
    return true;
}

bool WeightStreamer::fp8_block_w4(const std::string& name, const std::string& scale_name, uint64_t br, uint64_t bc,
                                  uint64_t r0, uint64_t r1, TensorImage* out, std::string* why) {
    const auto no = [&](const std::string& m) {
        if (why) *why = name + ": " + m;
        return false;
    };
    const GgufTensorInfo* t = find(name);
    const GgufTensorInfo* sc = find(scale_name);
    if (!t || !sc || !out) return no("weight or scale tensor is not in the artifact");
    const uint64_t cols = t->ne[0], rows = t->ne[1];
    if (!cols || !rows || !br || !bc || r1 <= r0 || r1 > rows || (r0 % br) || (r1 != rows && (r1 % br)) || (cols % 32u))
        return no("W4 FP8 image needs the whole tensor or whole " + std::to_string(br) + "-row blocks and cols % 32 == 0");
    const uint64_t sc_cols = (cols + bc - 1) / bc, sc_rows = (rows + br - 1) / br;
    if (sc->ne[0] != sc_cols || sc->ne[1] != sc_rows) return no("scale grid does not cover the weight at the given block");
    const uint64_t g0 = r0 / br, g1 = (r1 + br - 1) / br;
    const uint64_t nrows = r1 - r0;
    const uint64_t qs_total = nrows * (cols / 2u);
    const uint64_t ds_total = nrows * (cols / 32u) * 2u;
    const unsigned fthreads = fastload::env_threads();
    if (fthreads >= 2 && nrows && cols && nrows * cols >= 32768ull) {
        std::string wpath, spath;
        uint64_t wbase = 0, sbase = 0;
        if (locate(name, &wpath, &wbase) && locate(scale_name, &spath, &sbase)) {
            const int wfd = ::open(wpath.c_str(), O_RDONLY | O_CLOEXEC);
            const int sfd = wfd < 0 ? -1 : ::open(spath.c_str(), O_RDONLY | O_CLOEXEC);
            if (wfd >= 0 && sfd < 0) ::close(wfd);
            if (wfd >= 0 && sfd >= 0) {
                struct FdCloser {
                    int a, b;
                    ~FdCloser() { if (a >= 0) ::close(a); if (b >= 0) ::close(b); }
                } closer{wfd, sfd};
                const uint64_t blocks = g1 - g0;
                const uint64_t bytes_per_block =
                    br * (cols + 4ull * cols + (cols / 2u + (cols / 32u) * 2u) + 64ull) + sc_cols + 64ull;
                const uint64_t per_worker_budget = fastload::kMaxStagingBytes / fthreads;
                uint64_t blocks_per_task = bytes_per_block ? per_worker_budget / bytes_per_block : 0;
                if (blocks_per_task == 0) blocks_per_task = 0;  // fall through to serial if even one block is too big
                if (blocks_per_task > 0) {
                    const uint64_t want_tasks = std::max<uint64_t>(1, fthreads);
                    blocks_per_task = std::min<uint64_t>(blocks_per_task,
                        std::max<uint64_t>(1, (blocks + want_tasks - 1) / want_tasks));
                    std::vector<std::pair<uint64_t, uint64_t>> tasks;
                    for (uint64_t b = 0; b < blocks; b += blocks_per_task)
                        tasks.emplace_back(b, std::min<uint64_t>(blocks, b + blocks_per_task));
                    TensorImage img;
                    img.bytes.assign(static_cast<size_t>(qs_total + ds_total), 0);
                    img.plane_off = {0, qs_total};
                    std::vector<std::string> task_err(tasks.size());
                    std::atomic<uint64_t> next_task{0};
                    const uint32_t C = static_cast<uint32_t>(cols);
                    const unsigned n_threads = static_cast<unsigned>(std::min<uint64_t>(fthreads, tasks.size()));
                    auto worker = [&]() {
                        for (;;) {
                            const uint64_t ti = next_task.fetch_add(1, std::memory_order_relaxed);
                            if (ti >= tasks.size()) return;
                            const uint64_t b0 = tasks[ti].first, b1 = tasks[ti].second;
                            const uint64_t row0 = b0 * br;
                            const uint64_t row1 = std::min<uint64_t>(nrows, b1 * br);
                            if (row1 <= row0) continue;
                            const uint64_t cr = row1 - row0;
                            const uint64_t nb = b1 - b0;
                            const uint64_t wb_bytes = cr * cols;
                            const uint64_t sb_bytes = nb * sc_cols;
                            const uint64_t f_bytes = cr * cols * sizeof(float);
                            const uint64_t pk_bytes = cr * (cols / 2u + (cols / 32u) * 2u) + 64ull;
                            fastload::StagingReservation res(wb_bytes + sb_bytes + f_bytes + pk_bytes);
                            if (!res.ok()) {
                                task_err[ti] = name + ": parallel W4 staging exceeds 2 GiB cap";
                                continue;
                            }
                            std::vector<uint8_t> wb(static_cast<size_t>(wb_bytes));
                            std::vector<uint8_t> sb(static_cast<size_t>(sb_bytes));
                            std::vector<float> f(static_cast<size_t>(cr * cols));
                            if (!fastload::pread_exact(wfd, wb.data(), static_cast<size_t>(wb_bytes),
                                                       wbase + (r0 + row0) * cols)) {
                                task_err[ti] = name + ": parallel W4 weight read failed";
                                continue;
                            }
                            if (!fastload::pread_exact(sfd, sb.data(), static_cast<size_t>(sb_bytes),
                                                       sbase + (g0 + b0) * sc_cols)) {
                                task_err[ti] = name + ": parallel W4 scale read failed";
                                continue;
                            }
                            std::string ew;
                            if (!fp8bf16::dequant_rows_f32(wb.data(), sb.data(), cr, cols, br, bc, 0, cr, f.data(), &ew)) {
                                task_err[ti] = name + ": " + ew;
                                continue;
                            }
                            try {
                                const quant::PackedVjQ4Dot8 p =
                                    quant::pack_f32_to_vj_q4_dot8(f.data(), static_cast<uint32_t>(cr), C, false);
                                const uint64_t qrow_bytes = cr * (cols / 2u);
                                const uint64_t drow_bytes = cr * (cols / 32u) * 2u;
                                if (static_cast<uint64_t>(p.qs.size()) * 4u != qrow_bytes ||
                                    static_cast<uint64_t>(p.ds.size()) * 2u != drow_bytes) {
                                    task_err[ti] = name + ": parallel W4 packed geometry mismatch";
                                    continue;
                                }
                                std::memcpy(img.bytes.data() + row0 * (cols / 2u), p.qs.data(),
                                            static_cast<size_t>(qrow_bytes));
                                std::memcpy(img.bytes.data() + qs_total + row0 * (cols / 32u) * 2u,
                                            p.ds.data(), static_cast<size_t>(drow_bytes));
                            } catch (const std::exception& ex) {
                                task_err[ti] = name + ": VJ_Q4_DOT8 transcode failed: " + ex.what();
                            }
                        }
                    };
                    std::vector<std::thread> pool;
                    for (unsigned t = 1; t < n_threads; ++t) pool.emplace_back(worker);
                    worker();
                    for (auto& th : pool) th.join();
                    for (const auto& te : task_err)
                        if (!te.empty()) return no(te);
                    *out = std::move(img);
                    const std::lock_guard<std::mutex> g(st_mu_);
                    ++st_.tensors;
                    ++st_.tensors;
                    st_.disk_bytes += nrows * cols + blocks * sc_cols;
                    st_.image_bytes += out->bytes.size();
                    st_.reader = "pread-parallel";
                    return true;
                }
            }
        }
    }
    std::vector<uint8_t> wb, sb;
    std::string e;
    if (!read_range(name, r0 * cols, (r1 - r0) * cols, &wb, &e)) return no(e);
    if (!read_range(scale_name, g0 * sc_cols, (g1 - g0) * sc_cols, &sb, &e)) return no(e);
    for (const uint8_t s : sb)
        if (s == 0xFF) return no("non-finite UE8M0 scale (0xFF)");
    std::vector<float> f(nrows * cols);
    if (!fp8bf16::dequant_rows_f32(wb.data(), sb.data(), nrows, cols, br, bc, 0, nrows, f.data(), &e)) return no(e);
    try {
        const uint32_t R = static_cast<uint32_t>(nrows), C = static_cast<uint32_t>(cols);
        const quant::PackedVjQ4Dot8 p = quant::pack_f32_to_vj_q4_dot8(f.data(), R, C, false);
        *out = TensorImage{};
        out->plane_off.push_back(0);
        const uint64_t qs_bytes = static_cast<uint64_t>(p.qs.size()) * 4u;
        out->bytes.resize(qs_bytes + static_cast<uint64_t>(p.ds.size()) * 2u);
        std::memcpy(out->bytes.data(), p.qs.data(), qs_bytes);
        std::memcpy(out->bytes.data() + qs_bytes, p.ds.data(), static_cast<uint64_t>(p.ds.size()) * 2u);
        out->plane_off.push_back(qs_bytes);
    } catch (const std::exception& ex) {
        return no(std::string("VJ_Q4_DOT8 transcode failed: ") + ex.what());
    }
    const std::lock_guard<std::mutex> g(st_mu_);
    st_.image_bytes += out->bytes.size();
    return true;
}

bool WeightStreamer::q2_head_image(const std::string& name, uint64_t r0, uint64_t r1, TensorImage* out,
                                   std::string* why) {
    const auto no = [&](const std::string& m) {
        if (why) *why = name + ": " + m;
        return false;
    };
    if (!out) return no("null output");
    *out = TensorImage{};
    const GgufTensorInfo* t = find(name);
    if (!t) return no("is not in the artifact");
    const uint64_t cols = t->ne[0], rows_all = t->ne[1];
    if (!cols || !rows_all || r1 <= r0 || r1 > rows_all || cols > UINT32_MAX || r1 > UINT32_MAX)
        return no("unsupported row geometry for the VJ_Q2_DOT8 head copy");
    if (cols % 64u) return no("VJ_Q2_DOT8 group 64 requires columns divisible by 64");
    const uint32_t C = static_cast<uint32_t>(cols);
    const uint64_t nrows = r1 - r0;
    const uint64_t qwords_row = cols / 32u * 2u;   // Q2: two uint32 words per 32 weights
    const uint64_t mwords_row = cols / 64u;        // one {fp16 scale, fp16 zero} word per 64 weights
    const uint64_t code_bytes = nrows * qwords_row * 4u;
    const uint64_t meta_bytes = nrows * mwords_row * 4u;
    const uint64_t guard = 16u;

    const auto finish_direct = [&](TensorImage&& src) -> bool {
        if (src.plane_off.size() < 2u) return no("source image has no metadata plane");
        const uint64_t p1 = src.plane_off[1];
        if (p1 == code_bytes) {
            src.bytes.insert(src.bytes.begin() + static_cast<std::ptrdiff_t>(p1), guard, 0u);
            src.plane_off[1] = p1 + guard;
        } else if (p1 != code_bytes + guard) {
            return no("source VJ_Q2_DOT8 image has the wrong code-plane extent");
        }
        if (src.bytes.size() - src.plane_off[1] != meta_bytes)
            return no("source VJ_Q2_DOT8 image has the wrong metadata extent");
        *out = std::move(src);
        return true;
    };

    // Converted pack tensor: Q2 is a byte passthrough; Q4/Q3/Q8 are decoded in bounded row chunks and re-packed
    // with the production pack_f32_to_vj_sub4(VJ_Q2_DOT8, group 64).
    const vjpack::manifest::IndexEntry* pe = resolve_entry(name);
    if (!pe && pack_mode_) pe = pack_index_.find(name);
    if (pe && pe->converted) {
        const quant::NativeFormat srcfmt = static_cast<quant::NativeFormat>(pe->format);
        if (srcfmt == quant::NativeFormat::VJ_Q2_DOT8 && pe->group == 64u) {
            TensorImage src;
            if (!image(name, quant::NativeFormat::VJ_Q2_DOT8, true, r0, r1, &src, why)) return false;
            return finish_direct(std::move(src));
        }
        if (srcfmt != quant::NativeFormat::VJ_Q4_DOT8 && srcfmt != quant::NativeFormat::VJ_Q3_DOT8 &&
            srcfmt != quant::NativeFormat::VJ_Q8_DP4A)
            return no("converted source format " + std::string(quant::native_format_name(srcfmt)) +
                      " cannot be transcoded to VJ_Q2_DOT8 (expected Q2/Q3/Q4/Q8)");
        TensorImage src;
        if (!image(name, srcfmt, true, r0, r1, &src, why)) return false;
        if (src.plane_off.size() < 2u) return no("converted source image has no second plane");
        std::vector<uint32_t> code, meta;
        const auto decode_chunk = [&](uint64_t rr, uint32_t cr, std::vector<float>& f32) {
            for (uint32_t r = 0; r < cr; ++r) {
                const uint64_t row = rr + r;
                float* dst = f32.data() + static_cast<size_t>(r) * cols;
                if (srcfmt == quant::NativeFormat::VJ_Q4_DOT8) {
                    const uint64_t qrow = cols / 8u, srow = cols / 32u;
                    const uint32_t* qs = reinterpret_cast<const uint32_t*>(src.bytes.data()) + row * qrow;
                    const uint16_t* ds = reinterpret_cast<const uint16_t*>(src.bytes.data() + src.plane_off[1]) +
                                         row * srow;
                    for (uint64_t c = 0; c < cols; ++c) {
                        const uint32_t nib = (qs[c >> 3] >> (4u * (c & 7u))) & 0xFu;
                        const int32_t sv = nib >= 8u ? static_cast<int32_t>(nib) - 16 : static_cast<int32_t>(nib);
                        dst[c] = static_cast<float>(sv) * quant::fp16_to_f32(ds[c >> 5]);
                    }
                } else if (srcfmt == quant::NativeFormat::VJ_Q8_DP4A) {
                    const uint64_t srow = cols / 32u;
                    const int8_t* qs = reinterpret_cast<const int8_t*>(src.bytes.data()) + row * cols;
                    const uint16_t* ds = reinterpret_cast<const uint16_t*>(src.bytes.data() + src.plane_off[1]) +
                                         row * srow;
                    for (uint64_t c = 0; c < cols; ++c)
                        dst[c] = static_cast<float>(static_cast<int8_t>(qs[c])) * quant::fp16_to_f32(ds[c >> 5]);
                } else {  // VJ_Q3_DOT8
                    const uint64_t qrow = cols / 32u * 3u, mrow = cols / 64u;
                    const uint32_t* qs = reinterpret_cast<const uint32_t*>(src.bytes.data()) + row * qrow;
                    const uint32_t* dm = reinterpret_cast<const uint32_t*>(src.bytes.data() + src.plane_off[1]) +
                                         row * mrow;
                    for (uint64_t b = 0; b < cols / 32u; ++b) {
                        const uint32_t* qb = qs + b * 3u;
                        const uint32_t w = dm[b >> 1];
                        const float sc = quant::fp16_to_f32(static_cast<uint16_t>(w & 0xFFFFu));
                        const float zp = quant::fp16_to_f32(static_cast<uint16_t>(w >> 16));
                        for (uint32_t k = 0; k < 32u; ++k) {
                            const uint32_t p = k & 15u;
                            const uint32_t lo = (qb[k >> 4] >> (4u * (p >> 1) + 2u * (p & 1u))) & 3u;
                            const uint32_t hi = (qb[2] >> (4u * (p >> 1) + 2u * (k >> 4) + (k & 1u))) & 1u;
                            const uint32_t q = lo | (hi << 1);
                            dst[b * 32u + k] = sc * (static_cast<float>(q) - zp);
                        }
                    }
                }
            }
        };
        const unsigned q2_threads = fastload::env_threads();
        const bool q2_parallel = q2_threads >= 2 && nrows >= 2 && cols <= (1ull << 24);
        if (q2_parallel) {
            const uint64_t bytes_per_row = cols * 4ull + cols / 2u + (cols / 32u) * 2u + 64ull;
            const uint64_t per_worker = fastload::kMaxStagingBytes / q2_threads;
            uint64_t chunk_rows = bytes_per_row ? per_worker / bytes_per_row : 0;
            if (chunk_rows > 512u) chunk_rows = 512u;
            if (chunk_rows >= 1u) {
                code.assign(static_cast<size_t>(nrows * qwords_row + 4u), 0u);
                meta.assign(static_cast<size_t>(nrows * mwords_row), 0u);
                std::vector<std::pair<uint64_t, uint64_t>> tasks;
                for (uint64_t rr = 0; rr < nrows; rr += chunk_rows)
                    tasks.emplace_back(rr, std::min<uint64_t>(nrows, rr + chunk_rows));
                std::vector<std::string> task_err(tasks.size());
                std::atomic<uint64_t> next_task{0};
                const unsigned n_threads = static_cast<unsigned>(std::min<uint64_t>(q2_threads, tasks.size()));
                auto worker = [&]() {
                    for (;;) {
                        const uint64_t ti = next_task.fetch_add(1, std::memory_order_relaxed);
                        if (ti >= tasks.size()) return;
                        const uint64_t rr = tasks[ti].first;
                        const uint32_t cr = static_cast<uint32_t>(tasks[ti].second - rr);
                        const uint64_t f_bytes = static_cast<uint64_t>(cr) * cols * sizeof(float);
                        const uint64_t pk_bytes = static_cast<uint64_t>(cr) * (cols / 2u + (cols / 32u) * 2u) + 64ull;
                        fastload::StagingReservation res(f_bytes + pk_bytes);
                        if (!res.ok()) {
                            task_err[ti] = name + ": parallel Q2 transcode staging exceeds 2 GiB cap";
                            continue;
                        }
                        std::vector<float> f32(static_cast<size_t>(cr) * cols);
                        decode_chunk(rr, cr, f32);
                        quant::PackedVjSub4 pk;
                        try {
                            pk = quant::pack_f32_to_vj_sub4(f32.data(), cr, C, quant::NativeFormat::VJ_Q2_DOT8,
                                                            ds41_dspark_q2::kHeadQ2Group);
                        } catch (const std::exception& e) {
                            task_err[ti] = name + ": VJ_Q2_DOT8 transcode failed: " + e.what();
                            continue;
                        }
                        const size_t cw = static_cast<size_t>(cr) * qwords_row;
                        const size_t mw = static_cast<size_t>(cr) * mwords_row;
                        if (pk.qs.size() < cw || pk.dm.size() < mw) {
                            task_err[ti] = name + ": VJ_Q2_DOT8 transcode geometry mismatch";
                            continue;
                        }
                        std::memcpy(code.data() + rr * qwords_row, pk.qs.data(), cw * sizeof(uint32_t));
                        std::memcpy(meta.data() + rr * mwords_row, pk.dm.data(), mw * sizeof(uint32_t));
                    }
                };
                std::vector<std::thread> pool;
                for (unsigned t = 1; t < n_threads; ++t) pool.emplace_back(worker);
                worker();
                for (auto& th : pool) th.join();
                for (const auto& te : task_err)
                    if (!te.empty()) return no(te);
            } else {
                code.reserve(nrows * qwords_row + 4u);
                meta.reserve(nrows * mwords_row);
            }
        }
        if (!q2_parallel || (code.size() != nrows * qwords_row + 4u)) {
            code.clear();
            meta.clear();
            code.reserve(nrows * qwords_row + 4u);
            meta.reserve(nrows * mwords_row);
            constexpr uint64_t kChunkRows = 512u;
            std::vector<float> f32(static_cast<size_t>(std::min<uint64_t>(nrows, kChunkRows)) * cols);
            for (uint64_t rr = 0; rr < nrows; rr += kChunkRows) {
                const uint32_t cr = static_cast<uint32_t>(std::min<uint64_t>(nrows - rr, kChunkRows));
                decode_chunk(rr, cr, f32);
                quant::PackedVjSub4 p;
                try {
                    p = quant::pack_f32_to_vj_sub4(f32.data(), cr, C, quant::NativeFormat::VJ_Q2_DOT8,
                                                   ds41_dspark_q2::kHeadQ2Group);
                } catch (const std::exception& e) {
                    return no(std::string("VJ_Q2_DOT8 transcode failed: ") + e.what());
                }
                const size_t cw = static_cast<size_t>(cr) * qwords_row;
                code.insert(code.end(), p.qs.begin(), p.qs.begin() + static_cast<std::ptrdiff_t>(cw));
                meta.insert(meta.end(), p.dm.begin(), p.dm.end());
            }
        }
        code.resize(static_cast<size_t>(nrows * qwords_row + 4u), 0u);  // four zero guard words after the whole code plane
        out->plane_off = {0, static_cast<uint64_t>(code.size()) * 4ull};
        out->bytes.resize(code.size() * 4ull + meta.size() * 4ull);
        std::memcpy(out->bytes.data(), code.data(), code.size() * 4ull);
        std::memcpy(out->bytes.data() + code.size() * 4ull, meta.data(), meta.size() * 4ull);
        const std::lock_guard<std::mutex> g(st_mu_);
        st_.image_bytes += out->bytes.size();
        return true;
    }

    // Verbatim disk source: the ordinary device_image path repacks to VJ_Q2_DOT8 with the same layout.
    TensorImage src;
    if (!image(name, quant::NativeFormat::VJ_Q2_DOT8, true, r0, r1, &src, why)) return false;
    return finish_direct(std::move(src));
}

bool WeightStreamer::fp8_block_image(const std::string& name, const std::string& scale_name, uint64_t br,
                                     uint64_t bc, quant::NativeFormat fmt, uint64_t r0, uint64_t r1, uint64_t c0,
                                     uint64_t c1, TensorImage* out, std::string* why, const float* diag_gamma,
                                     uint64_t diag_gamma_len) {
    const auto no = [&](const std::string& m) {
        if (why) *why = name + ": " + m;
        return false;
    };
    const GgufTensorInfo* t = find(name);
    const GgufTensorInfo* sc = find(scale_name);
    if (!t || !sc || !out) return no("weight or scale tensor is not in the artifact");
    const uint64_t cols = t->ne[0], rows = t->ne[1];
    if (!cols || !rows || !br || !bc || r1 <= r0 || r1 > rows) return no("bad geometry or row range");
    if (c1 == 0 && c0 == 0) c1 = cols;
    if (c1 <= c0 || c1 > cols) return no("bad column range");
    const uint64_t sc_cols = (cols + bc - 1) / bc, sc_rows = (rows + br - 1) / br;
    if (sc->ne[0] != sc_cols || sc->ne[1] != sc_rows)
        return no("scale grid " + std::to_string(sc->ne[1]) + "x" + std::to_string(sc->ne[0]) + " does not cover " +
                  std::to_string(rows) + "x" + std::to_string(cols) + " at block " + std::to_string(br) + "x" +
                  std::to_string(bc));
    const uint64_t g0 = r0 / br, g1 = (r1 + br - 1) / br;
    const uint64_t rb0 = g0 * br;
    std::vector<uint8_t> wb, sb;
    std::string e;
    if (!read_range(name, rb0 * cols, (r1 - rb0) * cols, &wb, &e)) return no(e);
    if (!read_range(scale_name, g0 * sc_cols, (g1 - g0) * sc_cols, &sb, &e)) return no(e);
    const uint64_t slice_rows = r1 - r0;
    const uint64_t width = c1 - c0;
    std::vector<float> f(slice_rows * width);
    if (c0 == 0 && c1 == cols) {
        if (!fp8bf16::dequant_rows_f32(wb.data(), sb.data(), r1 - rb0, cols, br, bc, r0 - rb0, r1 - rb0,
                                       f.data(), &e))
            return no(e);
    } else {
        std::vector<float> full(slice_rows * cols);
        if (!fp8bf16::dequant_rows_f32(wb.data(), sb.data(), r1 - rb0, cols, br, bc, r0 - rb0, r1 - rb0,
                                       full.data(), &e))
            return no(e);
        for (uint64_t i = 0; i < slice_rows; ++i)
            std::memcpy(f.data() + i * width, full.data() + i * cols + c0, width * sizeof(float));
    }
    *out = TensorImage{};
    const size_t fbytes = f.size() * sizeof(float);
    if (!device_image(fmt, static_cast<uint32_t>(quant::DiskQuantType::F32),
                      reinterpret_cast<const uint8_t*>(f.data()), slice_rows, width, true, out, &e, diag_gamma,
                      diag_gamma_len, 0, &fbytes))
        return no(e);
    const std::lock_guard<std::mutex> g(st_mu_);
    st_.image_bytes += out->bytes.size();
    ++st_.tensors;
    return true;
}

bool WeightStreamer::stored_rows(const std::string& name, uint64_t r0, uint64_t r1, TensorImage* out, std::string* why) {
    const GgufTensorInfo* t = find(name);
    if (!t || !out) {
        if (why) *why = name + " is not in the artifact";
        return false;
    }
    const uint64_t rb = disk_row_bytes(t->type, t->ne[0]);
    uint64_t tensor_rows = 0;
    if (!rb || !folded_rows(*t, tensor_rows) || r1 > tensor_rows || r1 <= r0 ||
        r1 > static_cast<uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()) / rb) {
        if (why) *why = name + ": unsupported row geometry";
        return false;
    }
    const size_t len = static_cast<size_t>((r1 - r0) * rb);
    constexpr uint64_t kAlignB = 2ull << 20;  // tier::StreamReader::read: O_DIRECT destination alignment
    const uint64_t limit = static_cast<uint64_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (len > limit - (kAlignB - 1)) {
        if (why) *why = name + ": allocation size overflow";
        return false;
    }
    *out = TensorImage{};
    out->plane_off.push_back(0);
    out->bytes.resize(len);
    if (!pre_name_.empty() && name == pre_name_ && r1 * rb <= pre_bytes_) {
        std::memcpy(out->bytes.data(), front_.p.get() + r0 * rb, len);
    } else {
        void* raw = std::aligned_alloc(kAlignB, (len + kAlignB - 1) & ~(kAlignB - 1));
        if (!raw) {
            if (why) *why = "out of host memory reading " + name;
            return false;
        }
        std::unique_ptr<uint8_t, void (*)(void*)> buf(static_cast<uint8_t*>(raw), std::free);
        std::string e;
        tier::StreamReader rd(shard_path_[t->shard]);
        if (!rd.ok(&e) || !rd.read(shard_data_[t->shard] + t->offset + r0 * rb, len, buf.get(), &e)) {
            if (why) *why = name + ": " + e;
            return false;
        }
        std::memcpy(out->bytes.data(), buf.get(), len);
        const std::lock_guard<std::mutex> g(st_mu_);
        st_.reader = rd.backend_name();
        st_.disk_bytes += len;
    }
    const std::lock_guard<std::mutex> g(st_mu_);
    ++st_.tensors;
    st_.image_bytes += out->bytes.size();
    return true;
}

bool WeightStreamer::image_experts(const std::string& name, quant::NativeFormat fmt, uint64_t experts, uint64_t per,
                                   uint64_t r0, uint64_t r1, TensorImage* out, std::string* why, unsigned threads,
                                   uint64_t c0, uint64_t c1, const float* diag_gamma, uint64_t diag_gamma_len,
                                   bool q3_to_q2) {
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
    const auto* tensor = find(name);
    if (!tensor) return fail(name + " is not in the artifact");
    uint64_t tensor_rows = 0;
    if (!folded_rows(*tensor, tensor_rows) || experts > UINT64_MAX / per || experts * per > tensor_rows)
        return fail(name + ": unsupported expert tensor geometry");
    const uint64_t cols = (c0 || c1) ? (c1 > c0 ? c1 - c0 : 0) : tensor->ne[0];
    if (q3_to_q2 && (fmt != quant::NativeFormat::VJ_Q3_DOT8 || !cols || cols > UINT32_MAX || r1 - r0 > UINT32_MAX))
        return fail(name + ": unsupported Q3->Q2 source format or geometry");
    unsigned want = threads;
    if (!want && q3_to_q2) want = fastload::q2_threads();
    if (!want) {
        const unsigned ft = fastload::env_threads();
        want = ft ? ft : std::thread::hardware_concurrency();
    }
    if (!want) want = 1;
    if (want > 16) want = 16;
    if (experts < want) want = static_cast<unsigned>(experts);
    const auto t0 = std::chrono::steady_clock::now();
    // expert 0 fixes the plane geometry (the same for every expert); every expert's planes are then written straight
    // into their place in the final image, plane by plane in expert order: byte-identical to the serial concatenation
    const auto read_expert = [&](uint64_t e, TensorImage& part, std::string& err) {
        if (!image(name, fmt, true, e * per + r0, e * per + r1, &part, &err, c0, c1, diag_gamma, diag_gamma_len))
            return false;
        if (!q3_to_q2) return true;
        if (part.plane_off.size() != 2 || part.plane_off[0] != 0) {
            err = name + ": Q3->Q2 source is not a two-plane sub4 image";
            return false;
        }
        if (!quant::transcode_planar_expert_q3_to_q2(part.bytes, part.plane_off[1], static_cast<uint32_t>(r1 - r0),
                                                     static_cast<uint32_t>(cols), quant::kSub4Group, &err)) {
            err = name + ": " + err;
            return false;
        }
        return true;
    };
    TensorImage head;
    std::string e0;
    if (!read_expert(0, head, e0)) return fail(e0.empty() ? name + ": expert 0 failed" : e0);
    const uint64_t planes = head.plane_off.empty() ? 1 : head.plane_off.size();
    std::vector<uint64_t> plane_bytes(planes);
    uint64_t total = 0;
    for (uint64_t pl = 0; pl < planes; ++pl) {
        const uint64_t b0 = pl < head.plane_off.size() ? head.plane_off[pl] : 0;
        const uint64_t b1 = pl + 1 < planes ? head.plane_off[pl + 1] : head.bytes.size();
        plane_bytes[pl] = b1 - b0;
        if (plane_bytes[pl] && experts > (out->bytes.max_size() - total) / plane_bytes[pl])
            return fail(name + ": expert image size overflow");
        out->plane_off.push_back(total);
        total += plane_bytes[pl] * experts;
    }
    try {
        out->bytes.resize(total);
    } catch (const std::exception& e) {
        return fail(name + ": " + e.what());
    }
    uint64_t part_budget = 0;
    for (const uint64_t b : plane_bytes) {
        if (b > fastload::kMaxStagingBytes - std::min(part_budget, fastload::kMaxStagingBytes)) {
            part_budget = fastload::kMaxStagingBytes;
            break;
        }
        part_budget += b;
    }
    if (q3_to_q2) part_budget = std::max<uint64_t>(part_budget, head.bytes.capacity());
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
            fastload::StagingReservation reservation(part_budget);
            if (!reservation.ok()) {
                m = name + ": parallel expert staging exceeds the 2 GiB cap";
                const std::lock_guard<std::mutex> g(err_mu);
                if (i < err_at) err_at = i, err = m;
                continue;
            }
            const bool ok = read_expert(i, part, ew);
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
    constexpr uint64_t kAlignB = 2ull << 20;
    constexpr uint64_t limit = std::numeric_limits<std::ptrdiff_t>::max();
    uint64_t rows = 0;
    const uint64_t rb = disk_row_bytes(t->type, t->ne[0]);
    if (!folded_rows(*t, rows) || !rb || rows > (limit - (kAlignB - 1)) / rb ||
        t->shard >= shard_data_.size() || t->shard >= shard_path_.size() ||
        t->offset > limit - rows * rb || shard_data_[t->shard] > limit - rows * rb - t->offset) {
        if (why) *why = name + ": unsupported row geometry";
        return false;
    }
    const uint64_t len = rows * rb;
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
