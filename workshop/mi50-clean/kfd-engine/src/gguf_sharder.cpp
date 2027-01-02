#include "gguf_sharder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <numeric>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mi50 {

namespace {

uint32_t round_up_u32(uint32_t v, uint32_t a) {
    return ((v + a - 1u) / a) * a;
}

uint64_t round_up_u64(uint64_t v, uint64_t a) {
    return ((v + a - 1ULL) / a) * a;
}

struct Cursor {
    const uint8_t* ptr;
    const uint8_t* end;

    template <typename T>
    bool read(T& v) {
        if (ptr + sizeof(T) > end) return false;
        std::memcpy(&v, ptr, sizeof(T));
        ptr += sizeof(T);
        return true;
    }

    bool read_str(std::string& s) {
        uint64_t len = 0;
        if (!read(len) || ptr + len > end) return false;
        s.assign(reinterpret_cast<const char*>(ptr), static_cast<size_t>(len));
        ptr += len;
        return true;
    }

    bool skip_val(uint32_t type) {
        switch (type) {
            case 0: case 1: case 7: { uint8_t v; return read(v); }
            case 2: case 3: { uint16_t v; return read(v); }
            case 4: case 5: case 6: { uint32_t v; return read(v); }
            case 10: case 11: case 12: { uint64_t v; return read(v); }
            case 8: { std::string s; return read_str(s); }
            case 9: {
                uint32_t elem_type = 0;
                uint64_t n = 0;
                if (!read(elem_type) || !read(n)) return false;
                for (uint64_t i = 0; i < n; ++i) {
                    if (!skip_val(elem_type)) return false;
                }
                return true;
            }
            default: return false;
        }
    }
};

} // namespace

bool GgufFile::open(const std::string& path) {
    close();
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 24) {
        close();
        return false;
    }
    file_size = static_cast<size_t>(st.st_size);
    // NVMe-mmap read-only (never mlock — keeps 64 GiB DDR4 safe for Engram/large GGUFs)
    mapped = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        mapped = nullptr;
        close();
        return false;
    }

    const auto* base = reinterpret_cast<const uint8_t*>(mapped);
    if (std::memcmp(base, "GGUF", 4) != 0) {
        close();
        return false;
    }

    Cursor cur{base + 4, base + file_size};
    if (!cur.read(version) || !cur.read(tensor_count) || !cur.read(kv_count)) {
        close();
        return false;
    }

    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!cur.read_str(key) || !cur.read(vtype)) {
            close();
            return false;
        }
        if (vtype == 4) {
            uint32_t v = 0;
            if (!cur.read(v)) { close(); return false; }
            kv_uint[key] = v;
        } else if (vtype == 10) {
            uint64_t v = 0;
            if (!cur.read(v)) { close(); return false; }
            kv_uint[key] = v;
        } else if (vtype == 8) {
            std::string s;
            if (!cur.read_str(s)) { close(); return false; }
            kv_str[key] = s;
        } else {
            if (!cur.skip_val(vtype)) { close(); return false; }
        }
    }

    if (kv_uint.count("general.alignment")) {
        alignment = kv_uint["general.alignment"];
    }

    tensors.reserve(static_cast<size_t>(tensor_count));
    for (uint64_t i = 0; i < tensor_count; ++i) {
        GgufTensorInfo t;
        uint32_t raw_type = 0;
        if (!cur.read_str(t.name) || !cur.read(t.n_dims) || t.n_dims > 4) {
            close();
            return false;
        }
        for (uint32_t d = 0; d < t.n_dims; ++d) {
            if (!cur.read(t.ne[d])) { close(); return false; }
        }
        if (!cur.read(raw_type) || !cur.read(t.offset)) {
            close();
            return false;
        }
        t.type = static_cast<GgmlType>(raw_type);
        tensor_index[t.name] = tensors.size();
        tensors.push_back(std::move(t));
    }

    const uint64_t hdr_bytes = static_cast<uint64_t>(cur.ptr - base);
    tensor_data_offset = round_up_u64(hdr_bytes, alignment);
    return true;
}

void GgufFile::close() {
    if (mapped) {
        munmap(mapped, file_size);
        mapped = nullptr;
    }
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
    tensors.clear();
    tensor_index.clear();
    kv_uint.clear();
    kv_str.clear();
    file_size = 0;
}

const uint8_t* GgufFile::tensor_data(const GgufTensorInfo& info) const {
    if (!mapped) return nullptr;
    const uint64_t abs_off = tensor_data_offset + info.offset;
    if (abs_off >= file_size) return nullptr;
    return reinterpret_cast<const uint8_t*>(mapped) + abs_off;
}

// ============================================================================
// Selective-Sharded Attention / GDN Plan (N in {2, 3, ...})
// ============================================================================
AttentionShardPlan plan_attention_sharding(uint32_t n_gpus, uint32_t num_q_heads,
                                           uint32_t num_kv_heads, uint32_t head_dim) {
    AttentionShardPlan p;
    p.n_gpus       = n_gpus;
    p.num_q_heads  = num_q_heads;
    p.num_kv_heads = num_kv_heads;
    p.head_dim     = head_dim;

    // Pad Q heads to next multiple of n_gpus so all ranks execute identical kernel shapes
    p.q_heads_per_gpu = (num_q_heads + n_gpus - 1u) / n_gpus;
    p.q_pad_heads     = p.q_heads_per_gpu * n_gpus - num_q_heads;

    // Selectively shard KV heads only when evenly divisible by N; otherwise replicate K/V
    // (critical for N=3 on GQA models with 4 or 8 KV heads!)
    if (num_kv_heads > 0 && (num_kv_heads % n_gpus) == 0) {
        p.shard_kv         = true;
        p.kv_heads_per_gpu = num_kv_heads / n_gpus;
    } else {
        p.shard_kv         = false;
        p.kv_heads_per_gpu = num_kv_heads;
    }
    return p;
}

// ============================================================================
// On-Load Pure TP=N Matrix Sharder with Divisibility Zero-Padding & b=32 Alignment
// ============================================================================
void shard_fp32_matrix(const float* src, uint32_t rows, uint32_t cols,
                       ShardAxis axis, uint32_t rank, uint32_t n_gpus,
                       std::vector<float>& dst,
                       uint32_t& out_rows_orig, uint32_t& out_rows_padded,
                       uint32_t& out_cols_orig, uint32_t& out_cols_padded) {
    if (axis == ShardAxis::kReplicated) {
        out_rows_orig   = rows;
        out_rows_padded = rows;
        out_cols_orig   = cols;
        out_cols_padded = round_up_u32(cols, kMicroBlockK);
        dst.assign(static_cast<size_t>(out_rows_padded) * out_cols_padded, 0.0f);
        for (uint32_t r = 0; r < rows; ++r) {
            std::memcpy(&dst[static_cast<size_t>(r) * out_cols_padded],
                        &src[static_cast<size_t>(r) * cols],
                        cols * sizeof(float));
        }
        return;
    }

    if (axis == ShardAxis::kRowSplit) {
        // Uniform padded rows per GPU (zero-padded on the last rank if rows % n_gpus != 0)
        const uint32_t chunk = (rows + n_gpus - 1u) / n_gpus;
        const uint32_t r_begin = rank * chunk;
        const uint32_t r_end   = std::min(rows, r_begin + chunk);
        out_rows_orig   = (r_end > r_begin) ? (r_end - r_begin) : 0;
        out_rows_padded = chunk;
        out_cols_orig   = cols;
        out_cols_padded = round_up_u32(cols, kMicroBlockK);

        dst.assign(static_cast<size_t>(out_rows_padded) * out_cols_padded, 0.0f);
        for (uint32_t r = 0; r < out_rows_orig; ++r) {
            std::memcpy(&dst[static_cast<size_t>(r) * out_cols_padded],
                        &src[static_cast<size_t>(r_begin + r) * cols],
                        cols * sizeof(float));
        }
        return;
    }

    // ShardAxis::kColSplit (row-parallel linear; K is split into b=32-aligned chunks per rank)
    // Round per-rank K chunk up to a multiple of kMicroBlockK (32) so every rank aligns cleanly!
    const uint32_t raw_chunk = (cols + n_gpus - 1u) / n_gpus;
    const uint32_t chunk_b32 = round_up_u32(raw_chunk, kMicroBlockK);
    const uint32_t c_begin   = rank * chunk_b32;
    const uint32_t c_end     = (c_begin < cols) ? std::min(cols, c_begin + chunk_b32) : c_begin;

    out_rows_orig   = rows;
    out_rows_padded = rows;
    out_cols_orig   = c_end - c_begin;
    out_cols_padded = chunk_b32;

    dst.assign(static_cast<size_t>(out_rows_padded) * out_cols_padded, 0.0f);
    if (out_cols_orig > 0) {
        for (uint32_t r = 0; r < rows; ++r) {
            std::memcpy(&dst[static_cast<size_t>(r) * out_cols_padded],
                        &src[static_cast<size_t>(r) * cols + c_begin],
                        out_cols_orig * sizeof(float));
        }
    }
}

// ============================================================================
// b=32 Micro-Block INT8 Packer (v_dot4_i32_i8)
// ============================================================================
PackedInt8Shard pack_int8_b32(const float* shard_fp32,
                              uint32_t rows_orig, uint32_t rows_padded,
                              uint32_t cols_orig, uint32_t cols_padded) {
    PackedInt8Shard out;
    out.rows_orig   = rows_orig;
    out.rows_padded = rows_padded;
    out.k_orig      = cols_orig;
    out.k_padded    = round_up_u32(cols_padded, kMicroBlockK);
    out.num_kblocks = out.k_padded / kMicroBlockK;

    out.q_words.assign(static_cast<size_t>(rows_padded) * out.num_kblocks * 8ULL, 0u);
    out.scales.assign(static_cast<size_t>(rows_padded) * out.num_kblocks, 0.0f);

    for (uint32_t r = 0; r < rows_padded; ++r) {
        for (uint32_t kb = 0; kb < out.num_kblocks; ++kb) {
            const float* blk = shard_fp32 + static_cast<size_t>(r) * cols_padded + kb * kMicroBlockK;
            float amax = 0.0f;
            for (uint32_t i = 0; i < kMicroBlockK; ++i) {
                float a = std::fabs(blk[i]);
                if (a > amax) amax = a;
            }
            const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            out.scales[static_cast<size_t>(r) * out.num_kblocks + kb] = scale;

            uint32_t* dst_w = &out.q_words[(static_cast<size_t>(r) * out.num_kblocks + kb) * 8ULL];
            for (uint32_t w = 0; w < 8; ++w) {
                uint32_t packed = 0;
                for (uint32_t b = 0; b < 4; ++b) {
                    int q = static_cast<int>(std::lrint(blk[w * 4 + b] * inv_s));
                    q = std::max(-127, std::min(127, q));
                    packed |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (b * 8));
                }
                dst_w[w] = packed;
            }
        }
    }
    return out;
}

// ============================================================================
// b=32 Micro-Block INT4 Packer (v_dot8_i32_i4, signed 4-bit [-7, 7])
// ============================================================================
PackedInt4Shard pack_int4_b32(const float* shard_fp32,
                              uint32_t rows_orig, uint32_t rows_padded,
                              uint32_t cols_orig, uint32_t cols_padded) {
    PackedInt4Shard out;
    out.rows_orig   = rows_orig;
    out.rows_padded = rows_padded;
    out.k_orig      = cols_orig;
    out.k_padded    = round_up_u32(cols_padded, kMicroBlockK);
    out.num_kblocks = out.k_padded / kMicroBlockK;

    out.q_words.assign(static_cast<size_t>(rows_padded) * out.num_kblocks * 4ULL, 0u);
    out.scales.assign(static_cast<size_t>(rows_padded) * out.num_kblocks, 0.0f);

    for (uint32_t r = 0; r < rows_padded; ++r) {
        for (uint32_t kb = 0; kb < out.num_kblocks; ++kb) {
            const float* blk = shard_fp32 + static_cast<size_t>(r) * cols_padded + kb * kMicroBlockK;
            float amax = 0.0f;
            for (uint32_t i = 0; i < kMicroBlockK; ++i) {
                float a = std::fabs(blk[i]);
                if (a > amax) amax = a;
            }
            const float scale = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
            const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            out.scales[static_cast<size_t>(r) * out.num_kblocks + kb] = scale;

            uint32_t* dst_w = &out.q_words[(static_cast<size_t>(r) * out.num_kblocks + kb) * 4ULL];
            for (uint32_t w = 0; w < 4; ++w) {
                uint32_t packed = 0;
                for (uint32_t n = 0; n < 8; ++n) {
                    int q = static_cast<int>(std::lrint(blk[w * 8 + n] * inv_s));
                    q = std::max(-7, std::min(7, q));
                    packed |= (static_cast<uint32_t>(q & 0xF) << (n * 4));
                }
                dst_w[w] = packed;
            }
        }
    }
    return out;
}

void cpu_gemv_int8_b32(const PackedInt8Shard& w, const float* x, float* y) {
    // Quantize activation x per b=32 block identically to GPU DP4A path
    std::vector<uint32_t> x_words(w.num_kblocks * 8ULL, 0u);
    std::vector<float>    x_scales(w.num_kblocks, 0.0f);

    for (uint32_t kb = 0; kb < w.num_kblocks; ++kb) {
        const float* xb = x + kb * kMicroBlockK;
        float amax = 0.0f;
        for (uint32_t i = 0; i < kMicroBlockK; ++i) {
            float a = std::fabs(xb[i]);
            if (a > amax) amax = a;
        }
        const float s = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
        x_scales[kb] = s;
        for (uint32_t wi = 0; wi < 8; ++wi) {
            uint32_t p = 0;
            for (uint32_t b = 0; b < 4; ++b) {
                int q = static_cast<int>(std::lrint(xb[wi * 4 + b] * inv_s));
                q = std::max(-127, std::min(127, q));
                p |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (b * 8));
            }
            x_words[kb * 8 + wi] = p;
        }
    }

    for (uint32_t r = 0; r < w.rows_padded; ++r) {
        float acc = 0.0f;
        for (uint32_t kb = 0; kb < w.num_kblocks; ++kb) {
            const uint32_t* ww = &w.q_words[(static_cast<size_t>(r) * w.num_kblocks + kb) * 8ULL];
            const uint32_t* xw = &x_words[kb * 8ULL];
            int32_t dot = 0;
            for (uint32_t wi = 0; wi < 8; ++wi) {
                for (uint32_t b = 0; b < 4; ++b) {
                    int8_t a = static_cast<int8_t>((ww[wi] >> (b * 8)) & 0xFF);
                    int8_t c = static_cast<int8_t>((xw[wi] >> (b * 8)) & 0xFF);
                    dot += static_cast<int32_t>(a) * static_cast<int32_t>(c);
                }
            }
            acc += static_cast<float>(dot) * w.scales[static_cast<size_t>(r) * w.num_kblocks + kb] * x_scales[kb];
        }
        y[r] = acc;
    }
}

void cpu_fwht64(float* x, size_t n_blocks) {
    constexpr float inv_sqrt64 = 0.125f; // 1 / sqrt(64)
    for (size_t blk = 0; blk < n_blocks; ++blk) {
        float* v = x + blk * 64;
        for (int len = 1; len < 64; len <<= 1) {
            for (int i = 0; i < 64; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    float a = v[i + j];
                    float b = v[i + j + len];
                    v[i + j]       = a + b;
                    v[i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < 64; ++i) v[i] *= inv_sqrt64;
    }
}

void GdnRingBuffer::init(uint32_t elems) {
    state_elems = elems;
    head = 0;
    count = 0;
    slots.assign(static_cast<size_t>(kSlots) * elems, 0.0f);
}

float* GdnRingBuffer::push_slot() {
    head = (head + 1u) % kSlots;
    if (count < kSlots) ++count;
    return &slots[static_cast<size_t>(head) * state_elems];
}

const float* GdnRingBuffer::current() const {
    return &slots[static_cast<size_t>(head) * state_elems];
}

void GdnRingBuffer::rollback(uint32_t k) {
    // O(1) speculative rollback: step circular head back by k slots with zero memory copy
    if (k >= count) k = (count > 0) ? (count - 1u) : 0u;
    head  = (head + kSlots - (k % kSlots)) % kSlots;
    count -= k;
}

std::vector<uint32_t> cpu_evict_router_union(
    const uint32_t* token_topk_experts,
    uint32_t num_tokens, uint32_t top_k, uint32_t num_experts,
    uint32_t budget_experts) {
    std::vector<uint32_t> freq(num_experts, 0u);
    for (uint32_t t = 0; t < num_tokens; ++t) {
        for (uint32_t k = 0; k < top_k; ++k) {
            uint32_t e = token_topk_experts[t * top_k + k];
            if (e < num_experts) freq[e]++;
        }
    }
    std::vector<uint32_t> union_experts;
    for (uint32_t e = 0; e < num_experts; ++e) {
        if (freq[e] > 0) union_experts.push_back(e);
    }
    std::sort(union_experts.begin(), union_experts.end(), [&](uint32_t a, uint32_t b) {
        if (freq[a] != freq[b]) return freq[a] > freq[b];
        return a < b;
    });
    if (union_experts.size() > budget_experts) {
        union_experts.resize(budget_experts);
    }
    return union_experts;
}

} // namespace mi50
