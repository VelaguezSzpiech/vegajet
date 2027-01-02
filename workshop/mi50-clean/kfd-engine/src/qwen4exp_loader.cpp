#include "qwen4exp_model.hpp"
#include "ggml_iq_tables.hpp"
#include "quant_repacker.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mi50 {

namespace {

inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (frac == 0) bits = sign;
        else {
            exp = 127 - 14;
            while ((frac & 0x400u) == 0) { frac <<= 1; --exp; }
            frac &= 0x3FFu;
            bits = sign | (exp << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

inline uint16_t f32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    uint32_t r = mant + 0x00001000u;
    if (r & 0x00800000u) {
        r = 0;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (r >> 13));
}

inline size_t quant_block_size(QwenQuantType t) {
    switch (t) {
        case QwenQuantType::F32:     return 1;
        case QwenQuantType::F16:     return 1;
        case QwenQuantType::BF16:    return 1;
        case QwenQuantType::Q4_0:    return 32;
        case QwenQuantType::Q8_0:    return 32;
        case QwenQuantType::IQ4_NL:  return 32;
        case QwenQuantType::Q2_0:    return 64;
        case QwenQuantType::Q6_K:    return 256;
        case QwenQuantType::IQ4_XS:  return 256;
        case QwenQuantType::IQ3_XXS: return 256;
        case QwenQuantType::IQ2_S:   return 256;
        default: return 1;
    }
}

inline size_t quant_block_bytes(QwenQuantType t) {
    switch (t) {
        case QwenQuantType::F32:     return 4;
        case QwenQuantType::F16:     return 2;
        case QwenQuantType::BF16:    return 2;
        case QwenQuantType::Q4_0:    return 18;
        case QwenQuantType::Q8_0:    return 34;
        case QwenQuantType::IQ4_NL:  return 18;
        case QwenQuantType::Q2_0:    return 18;
        case QwenQuantType::Q6_K:    return 210;
        case QwenQuantType::IQ4_XS:  return 136;
        case QwenQuantType::IQ3_XXS: return 98;
        case QwenQuantType::IQ2_S:   return 82;
        default: return 0;
    }
}

inline size_t row_bytes(QwenQuantType t, uint64_t ne0) {
    return (ne0 / quant_block_size(t)) * quant_block_bytes(t);
}

struct BinReader {
    const uint8_t* p;
    const uint8_t* end;
    template <typename T>
    T read() {
        T v{};
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string read_str() {
        uint64_t len = read<uint64_t>();
        std::string s(reinterpret_cast<const char*>(p), len);
        p += len;
        return s;
    }
    void skip_val(uint32_t vt) {
        switch (vt) {
            case 0: case 1: case 7: p += 1; break;
            case 2: case 3: p += 2; break;
            case 4: case 5: case 6: p += 4; break;
            case 10: case 11: case 12: p += 8; break;
            case 8: { uint64_t l = read<uint64_t>(); p += l; break; }
            case 9: {
                uint32_t et = read<uint32_t>();
                uint64_t cnt = read<uint64_t>();
                for (uint64_t i = 0; i < cnt; ++i) skip_val(et);
                break;
            }
            default: break;
        }
    }
};

} // namespace

Qwen4ExpModel::~Qwen4ExpModel() {
    for (auto& s : shards_) {
        if (s.base && s.base != MAP_FAILED) munmap(s.base, s.size);
        if (s.fd >= 0) close(s.fd);
    }
}

bool Qwen4ExpModel::load_shards(const std::vector<std::string>& shard_paths) {
    shards_.clear();
    tensors_.clear();
    vocab_.clear();

    // Default layer recurrence map (every 4th layer 3,7,...,47 is QSA attention)
    for (uint32_t i = 0; i < 48; ++i) {
        hp_.is_recr[i] = ((i + 1) % 4 != 0);
    }

    for (size_t si = 0; si < shard_paths.size(); ++si) {
        int fd = open(shard_paths[si].c_str(), O_RDONLY);
        if (fd < 0) {
            std::perror(("[qwen4exp] open " + shard_paths[si]).c_str());
            return false;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0) { close(fd); return false; }
        void* base = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) { std::perror("[qwen4exp] mmap"); close(fd); return false; }

        MmapShard ms{fd, base, static_cast<size_t>(st.st_size), 0};
        BinReader rd{reinterpret_cast<const uint8_t*>(base), reinterpret_cast<const uint8_t*>(base) + st.st_size};

        char magic[4];
        std::memcpy(magic, rd.p, 4); rd.p += 4;
        if (std::memcmp(magic, "GGUF", 4) != 0) {
            std::fprintf(stderr, "[qwen4exp] Not a GGUF file: %s\n", shard_paths[si].c_str());
            return false;
        }
        uint32_t ver = rd.read<uint32_t>();
        uint64_t n_tensors = rd.read<uint64_t>();
        uint64_t n_kv = rd.read<uint64_t>();
        uint64_t alignment = 32;

        for (uint64_t k = 0; k < n_kv; ++k) {
            std::string key = rd.read_str();
            uint32_t vt = rd.read<uint32_t>();
            if (key == "general.alignment" && vt == 4) {
                alignment = rd.read<uint32_t>();
            } else if (key == "qwen4exp.attention.layer_norm_rms_epsilon" && vt == 6) {
                hp_.rms_eps = rd.read<float>();
            } else if (key == "qwen4exp.rope.freq_base" && vt == 6) {
                hp_.rope_theta = rd.read<float>();
            } else if (key == "qwen4exp.ple.eos_token_id" && vt == 4) {
                hp_.ple_eos_token = rd.read<uint32_t>();
            } else if (key == "qwen4exp.ple.layer_multipliers" && vt == 9) {
                uint32_t et = rd.read<uint32_t>();
                uint64_t cnt = rd.read<uint64_t>();
                for (uint64_t i = 0; i < cnt; ++i) {
                    uint64_t v = (et == 10) ? rd.read<uint64_t>() : static_cast<uint64_t>(rd.read<uint32_t>());
                    if (i < hp_.ple_multipliers.size()) hp_.ple_multipliers[i] = v;
                }
            } else if (key == "qwen4exp.ple.head_offsets" && vt == 9) {
                uint32_t et = rd.read<uint32_t>();
                uint64_t cnt = rd.read<uint64_t>();
                for (uint64_t i = 0; i < cnt; ++i) {
                    uint64_t v = (et == 10) ? rd.read<uint64_t>() : static_cast<uint64_t>(rd.read<uint32_t>());
                    if (i < hp_.ple_head_offsets.size()) hp_.ple_head_offsets[i] = static_cast<uint32_t>(v);
                }
            } else if (key == "qwen4exp.ple.head_vocab_sizes" && vt == 9) {
                uint32_t et = rd.read<uint32_t>();
                uint64_t cnt = rd.read<uint64_t>();
                for (uint64_t i = 0; i < cnt; ++i) {
                    uint64_t v = (et == 10) ? rd.read<uint64_t>() : static_cast<uint64_t>(rd.read<uint32_t>());
                    if (i < hp_.ple_head_vocab_sizes.size()) hp_.ple_head_vocab_sizes[i] = static_cast<uint32_t>(v);
                }
            } else if (key == "tokenizer.ggml.tokens" && vt == 9) {
                uint32_t et = rd.read<uint32_t>();
                uint64_t cnt = rd.read<uint64_t>();
                if (et == 8) {
                    vocab_.reserve(cnt);
                    for (uint64_t i = 0; i < cnt; ++i) vocab_.push_back(rd.read_str());
                } else {
                    for (uint64_t i = 0; i < cnt; ++i) rd.skip_val(et);
                }
            } else {
                rd.skip_val(vt);
            }
        }

        std::vector<HostTensor> shard_ts;
        shard_ts.reserve(n_tensors);
        for (uint64_t t = 0; t < n_tensors; ++t) {
            HostTensor ht;
            ht.name = rd.read_str();
            ht.shard_idx = si;
            ht.n_dims = rd.read<uint32_t>();
            for (uint32_t d = 0; d < ht.n_dims; ++d) ht.ne[d] = rd.read<uint64_t>();
            ht.type = static_cast<QwenQuantType>(rd.read<uint32_t>());
            ht.data_off = rd.read<uint64_t>();
            shard_ts.push_back(std::move(ht));
        }

        uint64_t hdr_bytes = static_cast<uint64_t>(rd.p - reinterpret_cast<const uint8_t*>(base));
        ms.data_offset = (hdr_bytes + alignment - 1ULL) & ~(alignment - 1ULL);
        shards_.push_back(ms);
        for (auto& ht : shard_ts) tensors_[ht.name] = std::move(ht);
        std::printf("[qwen4exp] Mapped shard %zu (v%u, %llu tensors, %.2f GiB)\n",
                    si, ver, static_cast<unsigned long long>(n_tensors),
                    st.st_size / (1024.0 * 1024.0 * 1024.0));
    }

    int r_cnt = 0, a_cnt = 0;
    for (uint32_t i = 0; i < hp_.n_layer; ++i) {
        if (hp_.is_recr[i]) { rec_idx_[i] = r_cnt++; attn_idx_[i] = -1; }
        else                { rec_idx_[i] = -1;      attn_idx_[i] = a_cnt++; }
    }
    return !tensors_.empty();
}

void Qwen4ExpModel::lookup_token_embd_f32(int32_t tok_id, float* out_2560) const {
    const uint8_t* row = nullptr;
    size_t ne0 = 2560;
    if (!token_embd_ram_.empty()) {
        row = token_embd_ram_.data() + static_cast<size_t>(tok_id) * token_embd_rb_;
    } else {
        auto it = tensors_.find("token_embd.weight");
        assert(it != tensors_.end());
        const auto& t = it->second;
        assert(t.type == QwenQuantType::Q6_K);
        ne0 = t.ne[0];
        const size_t rb = row_bytes(t.type, ne0);
        row = t.ptr(shards_) + static_cast<size_t>(tok_id) * rb;
    }
    const auto* blks = reinterpret_cast<const quant::block_q6_K*>(row);
    const size_t nb = ne0 / 256;
    float* y = out_2560;
    for (size_t i = 0; i < nb; ++i) {
        const float d = fp16_to_f32(blks[i].d);
        const uint8_t* ql = blks[i].ql;
        const uint8_t* qh = blks[i].qh;
        const int8_t*  sc = blks[i].scales;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = static_cast<int8_t>((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = static_cast<int8_t>((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

void Qwen4ExpModel::lookup_ple_f32(int32_t tok_id, int32_t prev1, int32_t prev2, float* out_2560) const {
    auto it = tensors_.find("per_layer_token_embd.weight");
    assert(it != tensors_.end());
    const auto& t = it->second;
    assert(t.type == QwenQuantType::IQ4_NL);
    const uint8_t* base = t.ptr(shards_);

    // Exact qwen4exp.cpp lines 1336-1360 EOS-cut n-gram hashing
    const int64_t eos = hp_.ple_eos_token;
    int64_t ctx[3];
    ctx[0] = tok_id;
    bool cut = (prev1 < 0 || prev1 == eos);
    ctx[1] = cut ? eos : prev1;
    cut = cut || (prev2 < 0 || prev2 == eos);
    ctx[2] = cut ? eos : prev2;

    uint32_t row_ids[16];
    for (int n = 2; n <= 3; ++n) {
        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * hp_.ple_multipliers[0];
        for (int j = 1; j < n; ++j) {
            mixed ^= static_cast<uint64_t>(ctx[j]) * hp_.ple_multipliers[j];
        }
        int base_h = (n - 2) * 8;
        for (int g = 0; g < 8; ++g) {
            int h = base_h + g;
            row_ids[h] = static_cast<uint32_t>(mixed % hp_.ple_head_vocab_sizes[h] + hp_.ple_head_offsets[h]);
        }
    }

    // Gather & dequantize 16 IQ4_NL rows (each 160 elems = 5 blocks x 18 B = 90 B)
    for (int h = 0; h < 16; ++h) {
        const auto* blks = reinterpret_cast<const quant::block_iq4_nl*>(base + static_cast<uint64_t>(row_ids[h]) * 90ULL);
        float* dst = out_2560 + h * 160;
        for (int b = 0; b < 5; ++b) {
            const float d = fp16_to_f32(blks[b].d);
            const uint8_t* qs = blks[b].qs;
            for (int j = 0; j < 16; ++j) {
                dst[b * 32 + j]      = d * quant::kvalues_iq4nl[qs[j] & 0xF];
                dst[b * 32 + j + 16] = d * quant::kvalues_iq4nl[qs[j] >> 4];
            }
        }
    }
}

std::string Qwen4ExpModel::decode_token(int32_t tok_id) const {
    if (tok_id < 0 || static_cast<size_t>(tok_id) >= vocab_.size()) return "";
    return vocab_[tok_id];
}

bool Qwen4ExpModel::upload_tp2(KfdRuntime& rt, uint32_t max_ctx, bool vocab_q8) {
    assert(rt.num_gpus() == 2);
    layers_[0].assign(hp_.n_layer, Qwen4ExpLayerGpu{});
    layers_[1].assign(hp_.n_layer, Qwen4ExpLayerGpu{});

    // Phase 2: Plan canonical gfx906 native formats using vegajet::quant::VramBudgetPlanner
    {
        using namespace vegajet::quant;
        auto to_disk_q = [](QwenQuantType qt) -> DiskQuantType {
            switch (qt) {
                case QwenQuantType::F32:     return DiskQuantType::F32;
                case QwenQuantType::F16:     return DiskQuantType::F16;
                case QwenQuantType::BF16:    return DiskQuantType::BF16;
                case QwenQuantType::Q4_0:    return DiskQuantType::Q4_0;
                case QwenQuantType::Q8_0:    return DiskQuantType::Q8_0;
                case QwenQuantType::Q6_K:    return DiskQuantType::Q6_K;
                case QwenQuantType::IQ4_NL:  return DiskQuantType::IQ4_NL;
                case QwenQuantType::IQ4_XS:  return DiskQuantType::IQ4_XS;
                case QwenQuantType::IQ3_XXS: return DiskQuantType::IQ3_XXS;
                case QwenQuantType::IQ2_S:   return DiskQuantType::IQ2_S;
                default:                     return DiskQuantType::Q2_0;
            }
        };
        std::vector<TensorPlanSpec> specs;
        for (uint32_t il = 0; il < hp_.n_layer; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            if (hp_.is_recr[il]) {
                const auto& qkv = tensors_.at(p + "attn_qkv.weight");
                const auto& out = tensors_.at(p + "ssm_out.weight");
                specs.push_back({p + "attn_qkvz", to_disk_q(qkv.type), TensorRole::DenseProj, 8192, 2560, 1});
                specs.push_back({p + "ssm_out",   to_disk_q(out.type), TensorRole::DenseProj, 2560, 3072, 1});
            } else {
                const auto& q   = tensors_.at(p + "attn_q.weight");
                const auto& out = tensors_.at(p + "attn_output.weight");
                specs.push_back({p + "attn_qkv",    to_disk_q(q.type),   TensorRole::DenseProj, 6656, 2560, 1});
                specs.push_back({p + "attn_output", to_disk_q(out.type), TensorRole::DenseProj, 2560, static_cast<uint64_t>(out.ne[0] / 2), 1});
            }
            const auto& sg = tensors_.at(p + "ffn_gate_shexp.weight");
            const auto& su = tensors_.at(p + "ffn_up_shexp.weight");
            const auto& ge = tensors_.at(p + "ffn_gate_exps.weight");
            const auto& de = tensors_.at(p + "ffn_down_exps.weight");
            specs.push_back({p + "sh_gate", to_disk_q(sg.type), TensorRole::SharedExpert, sg.ne[1] / 2, sg.ne[0], 1});
            specs.push_back({p + "sh_up",   to_disk_q(su.type), TensorRole::SharedExpert, su.ne[1] / 2, su.ne[0], 1});
            specs.push_back({p + "exps_gu", to_disk_q(ge.type), TensorRole::RoutedMoE,    640, 2560, 512});
            // Q2_0 routed MoE down (3 layers = 0.33 GiB delta) upgrades losslessly to VJ_Q4_DOT8 within budget!
            TensorRole dn_role = (de.type == QwenQuantType::Q2_0) ? TensorRole::SharedExpert : TensorRole::RoutedMoE;
            specs.push_back({p + "exps_dn", to_disk_q(de.type), dn_role,                  2560, 320, 512});
        }
        const auto& ow = tensors_.at("output.weight");
        specs.push_back({"output.weight", to_disk_q(ow.type), TensorRole::VocabHead, ow.ne[1] / 2, ow.ne[0], 1});
        constexpr uint64_t kCap = static_cast<uint64_t>(30.5 * 1024.0 * 1024.0 * 1024.0);
        constexpr uint64_t kRes = static_cast<uint64_t>(2.5 * 1024.0 * 1024.0 * 1024.0);
        auto hw_prof = HardwareRooflineProfile::probe_or_load();
        auto plan = VramBudgetPlanner::plan_roofline_knapsack(specs, kCap, kRes, hw_prof, 1.0);
        uint32_t n_q8 = 0, n_q4 = 0, n_iq = 0, n_rej = 0;
        uint64_t tot_b = 0;
        double tot_ms_saved = 0.0;
        for (const auto& d : plan) {
            tot_b += d.estimated_vram_bytes;
            tot_ms_saved += d.expected_ms_saved;
            if (d.rejected_negative_roi) ++n_rej;
            if (d.target_format == NativeFormat::VJ_Q8_DP4A) ++n_q8;
            else if (d.target_format == NativeFormat::VJ_Q4_DOT8) ++n_q4;
            else ++n_iq;
        }
        std::printf("[vegajet::quant] Roofline Knapsack (I*=%.2f inst/B, 30.50 GiB/GPU cap): %u VJ_Q8_DP4A | %u VJ_Q4_DOT8 | %u VJ_IQ_PACKED | rej_neg=%u (est=%.2f GiB/GPU, saved=%.2f ms/tok)\n",
                    hw_prof.min_i_star(1.0), n_q8, n_q4, n_iq, n_rej, tot_b / (1024.0 * 1024.0 * 1024.0), tot_ms_saved);
    }

    auto upload_raw = [&](size_t gpu, const void* src, size_t bytes, QwenQuantType ty,
                          uint32_t ne0, uint32_t ne1, uint32_t ne2 = 1) -> GpuTensorRef {
        // Planar split-packing via vegajet::quant::repack_to_vj_q8 (ZERO extra VRAM, 100% coalesced dwordx4 DP4A!)
        if (ty == QwenQuantType::Q8_0) {
            const uint64_t n_blocks = (static_cast<uint64_t>(ne0) / 32ULL) * ne1 * ne2;
            assert(n_blocks * sizeof(quant::block_q8_0) == bytes);
            auto packed = vegajet::quant::repack_to_vj_q8(
                vegajet::quant::DiskQuantType::Q8_0,
                reinterpret_cast<const uint8_t*>(src), ne1 * ne2, ne0);
            uint64_t va = rt.vram_arena(gpu).alloc(packed.qs.size(), 256);
            uint64_t sva = rt.vram_arena(gpu).alloc(packed.ds.size() * sizeof(uint16_t), 256);
            assert(va != 0 && sva != 0 && "VRAM arena exhausted!");
            assert(rt.upload_to_vram(gpu, va, packed.qs.data(), packed.qs.size()));
            assert(rt.upload_to_vram(gpu, sva, packed.ds.data(), packed.ds.size() * sizeof(uint16_t)));
            return GpuTensorRef{va, 0, sva, 0, ty, ne0, ne1, ne2};
        }
        if (ty == QwenQuantType::Q2_0 && ne0 == 320 && (ne1 % 8u) == 0u) {
            // Phase 2: 100% lossless Q2_0 -> canonical VJ_Q4_DOT8 + 8-row dwordx4 swizzle!
            // Collapses 49.7 us/layer scalar FP32 Q2_0 Down -> ~14 us/layer 960-wave Split-E dwordx4 DP4A!
            auto packed = vegajet::quant::repack_to_vj_q4_dot8(
                vegajet::quant::DiskQuantType::Q2_0,
                reinterpret_cast<const uint8_t*>(src), ne1 * ne2, ne0, false);
            auto swizzled = vegajet::quant::swizzle_8row_vj_q4_320(packed, ne1, ne2);
            uint64_t va  = rt.vram_arena(gpu).alloc(swizzled.size(), 256);
            uint64_t sva = rt.vram_arena(gpu).alloc(packed.ds.size() * sizeof(uint16_t), 256);
            assert(va != 0 && sva != 0 && "VRAM arena exhausted during Q2_0->VJ_Q4_DOT8 repack!");
            assert(rt.upload_to_vram(gpu, va,  swizzled.data(), swizzled.size()));
            assert(rt.upload_to_vram(gpu, sva, packed.ds.data(), packed.ds.size() * sizeof(uint16_t)));
            return GpuTensorRef{va, 0, sva, 0, QwenQuantType::VJ_Q4_DOT8, ne0, ne1, ne2};
        }
        if (ty == QwenQuantType::IQ4_NL) {
            // Reorder nibbles into adjacent pairs (elem[2k], elem[2k+1]) + 8-row chunk-interleave (for ne0==320, ne1%8==0)
            // so all 64 lanes of a Wave64 load 256 B contiguously per chunk (ZERO cross-row gaps, ZERO extra VRAM!)
            const uint64_t n_blocks = (static_cast<uint64_t>(ne0) / 32ULL) * ne1 * ne2;
            assert(n_blocks * sizeof(quant::block_iq4_nl) == bytes);
            const auto* blks = reinterpret_cast<const quant::block_iq4_nl*>(src);
            std::vector<uint8_t> qs_row(n_blocks * 16ULL);
            std::vector<uint16_t> ds(n_blocks);
            for (uint64_t b = 0; b < n_blocks; ++b) {
                ds[b] = blks[b].d;
                uint8_t nib[32];
                for (int j = 0; j < 16; ++j) {
                    nib[j]      = blks[b].qs[j] & 0xFu;
                    nib[j + 16] = blks[b].qs[j] >> 4;
                }
                for (int k = 0; k < 16; ++k) {
                    qs_row[b * 16ULL + k] = static_cast<uint8_t>(nib[2 * k] | (nib[2 * k + 1] << 4));
                }
            }
            std::vector<uint8_t> qs_final;
            const void* qs_ptr = qs_row.data();
            if (ne0 == 320 && (ne1 % 8u) == 0u) {
                // Step 3 dwordx4 8-row group layout (ZERO extra VRAM, 1,280 B/group):
                // - Burst 0 (1,024 B): 64 lanes x 16 B (lane = r*8 + ib, ib=0..7 -> FULL 32-weight block per lane in ONE dwordx4!)
                // - Burst 1 (  256 B): 64 lanes x  4 B (lane = r*8 + s, s=0..3 -> block 8 [4x4B], s=4..7 -> block 9 [4x4B]!)
                qs_final.resize(qs_row.size());
                const uint64_t n_grps = ne1 / 8u;
                for (uint64_t e = 0; e < ne2; ++e) {
                    for (uint64_t g = 0; g < n_grps; ++g) {
                        uint64_t dst_grp = (e * n_grps + g) * (8ULL * 160ULL);
                        for (uint64_t r = 0; r < 8u; ++r) {
                            uint64_t src_row = (e * ne1 + g * 8u + r) * 160ULL;
                            // Burst 0: blocks 0..7 = first 128 B of row -> contiguous at dst_grp + r*128
                            std::memcpy(qs_final.data() + dst_grp + r * 128ULL, qs_row.data() + src_row, 128ULL);
                            // Burst 1: blocks 8..9 = last 32 B of row -> contiguous at dst_grp + 1024 + r*32
                            std::memcpy(qs_final.data() + dst_grp + 1024ULL + r * 32ULL, qs_row.data() + src_row + 128ULL, 32ULL);
                        }
                    }
                }
                qs_ptr = qs_final.data();
            }
            uint64_t va = rt.vram_arena(gpu).alloc(qs_row.size(), 256);
            uint64_t sva = rt.vram_arena(gpu).alloc(ds.size() * sizeof(uint16_t), 256);
            assert(va != 0 && sva != 0 && "VRAM arena exhausted!");
            assert(rt.upload_to_vram(gpu, va, qs_ptr, qs_row.size()));
            assert(rt.upload_to_vram(gpu, sva, ds.data(), ds.size() * sizeof(uint16_t)));
            return GpuTensorRef{va, 0, sva, 0, ty, ne0, ne1, ne2};
        }
        if (ty == QwenQuantType::Q6_K) {
            // Planar 4-array Q6_K (exact 210 B/block = 0 extra VRAM!):
            // ql_va: 32 x u32/block (8 consecutive elems/u32: lo4[0..3] in low nibbles, lo4[4..7] in high nibbles)
            // aux_va (qh): 32 x u16/block (hi2[0..3] in lo byte, hi2[4..7] in hi byte)
            // scale_va: 16 x i8/block; d_va: 1 x fp16/block
            const uint64_t n_blocks = (static_cast<uint64_t>(ne0) / 256ULL) * ne1 * ne2;
            assert(n_blocks * sizeof(quant::block_q6_K) == bytes);
            const auto* blks = reinterpret_cast<const quant::block_q6_K*>(src);
            std::vector<uint32_t> p_ql(n_blocks * 32ULL);
            std::vector<uint16_t> p_qh(n_blocks * 32ULL);
            std::vector<int8_t>   p_sc(n_blocks * 16ULL);
            std::vector<uint16_t> p_d(n_blocks);
            for (uint64_t b = 0; b < n_blocks; ++b) {
                uint8_t w[256];
                const uint8_t* ql = blks[b].ql;
                const uint8_t* qh = blks[b].qh;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        w[n + l +  0] = static_cast<uint8_t>((ql[l +  0] & 0xFu) | (((qh[l] >> 0) & 3u) << 4));
                        w[n + l + 32] = static_cast<uint8_t>((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4));
                        w[n + l + 64] = static_cast<uint8_t>((ql[l +  0] >>  4)  | (((qh[l] >> 4) & 3u) << 4));
                        w[n + l + 96] = static_cast<uint8_t>((ql[l + 32] >>  4)  | (((qh[l] >> 6) & 3u) << 4));
                    }
                    ql += 64; qh += 32;
                }
                for (int g = 0; g < 32; ++g) {
                    const uint8_t* wg = w + g * 8;
                    uint32_t ql4 = 0;
                    for (int k = 0; k < 4; ++k) {
                        uint32_t bk = static_cast<uint32_t>((wg[k] & 0xFu) | ((wg[k + 4] & 0xFu) << 4));
                        ql4 |= (bk << (8 * k));
                    }
                    uint16_t qh_lo = static_cast<uint16_t>(((wg[0] >> 4) & 3u) | (((wg[1] >> 4) & 3u) << 2) |
                                                           (((wg[2] >> 4) & 3u) << 4) | (((wg[3] >> 4) & 3u) << 6));
                    uint16_t qh_hi = static_cast<uint16_t>(((wg[4] >> 4) & 3u) | (((wg[5] >> 4) & 3u) << 2) |
                                                           (((wg[6] >> 4) & 3u) << 4) | (((wg[7] >> 4) & 3u) << 6));
                    p_ql[b * 32ULL + g] = ql4;
                    p_qh[b * 32ULL + g] = static_cast<uint16_t>(qh_lo | (qh_hi << 8));
                }
                std::memcpy(p_sc.data() + b * 16ULL, blks[b].scales, 16);
                p_d[b] = blks[b].d;
            }
            uint64_t va  = rt.vram_arena(gpu).alloc(p_ql.size() * sizeof(uint32_t), 256);
            uint64_t ava = rt.vram_arena(gpu).alloc(p_qh.size() * sizeof(uint16_t), 256);
            uint64_t sva = rt.vram_arena(gpu).alloc(p_sc.size() * sizeof(int8_t), 256);
            uint64_t dva = rt.vram_arena(gpu).alloc(p_d.size()  * sizeof(uint16_t), 256);
            assert(va != 0 && ava != 0 && sva != 0 && dva != 0 && "VRAM arena exhausted!");
            assert(rt.upload_to_vram(gpu, va,  p_ql.data(), p_ql.size() * sizeof(uint32_t)));
            assert(rt.upload_to_vram(gpu, ava, p_qh.data(), p_qh.size() * sizeof(uint16_t)));
            assert(rt.upload_to_vram(gpu, sva, p_sc.data(), p_sc.size() * sizeof(int8_t)));
            assert(rt.upload_to_vram(gpu, dva, p_d.data(),  p_d.size()  * sizeof(uint16_t)));
            return GpuTensorRef{va, ava, sva, dva, ty, ne0, ne1, ne2};
        }
        if (ty == QwenQuantType::IQ2_S) {
            // Planar 3-array IQ2_S (exact 82 B/block = 0 extra VRAM!):
            // va: 32 x u16/block (lo=qs_lo[g], hi=signs[g])
            // aux_va: 8 x u16/block (lo=qh[ib32], hi=scales[ib32])
            // scale_va: 1 x fp16 d/block
            const uint64_t n_blocks = (static_cast<uint64_t>(ne0) / 256ULL) * ne1 * ne2;
            assert(n_blocks * sizeof(quant::block_iq2_s) == bytes);
            const auto* blks = reinterpret_cast<const quant::block_iq2_s*>(src);
            std::vector<uint16_t> p_qp(n_blocks * 32ULL);
            std::vector<uint16_t> p_hs(n_blocks * 8ULL);
            std::vector<uint16_t> p_d(n_blocks);
            for (uint64_t b = 0; b < n_blocks; ++b) {
                for (int g = 0; g < 32; ++g) {
                    p_qp[b * 32ULL + g] = static_cast<uint16_t>(blks[b].qs[g] | (static_cast<uint16_t>(blks[b].qs[32 + g]) << 8));
                }
                for (int i = 0; i < 8; ++i) {
                    p_hs[b * 8ULL + i] = static_cast<uint16_t>(blks[b].qh[i] | (static_cast<uint16_t>(blks[b].scales[i]) << 8));
                }
                p_d[b] = blks[b].d;
            }
            uint64_t va  = rt.vram_arena(gpu).alloc(p_qp.size() * sizeof(uint16_t), 256);
            uint64_t ava = rt.vram_arena(gpu).alloc(p_hs.size() * sizeof(uint16_t), 256);
            uint64_t sva = rt.vram_arena(gpu).alloc(p_d.size()  * sizeof(uint16_t), 256);
            assert(va != 0 && ava != 0 && sva != 0 && "VRAM arena exhausted!");
            assert(rt.upload_to_vram(gpu, va,  p_qp.data(), p_qp.size() * sizeof(uint16_t)));
            assert(rt.upload_to_vram(gpu, ava, p_hs.data(), p_hs.size() * sizeof(uint16_t)));
            assert(rt.upload_to_vram(gpu, sva, p_d.data(),  p_d.size()  * sizeof(uint16_t)));
            return GpuTensorRef{va, ava, sva, 0, ty, ne0, ne1, ne2};
        }
        uint64_t va = rt.vram_arena(gpu).alloc(bytes, 256);
        assert(va != 0 && "VRAM arena exhausted!");
        assert(rt.upload_to_vram(gpu, va, src, bytes));
        return GpuTensorRef{va, 0, 0, 0, ty, ne0, ne1, ne2};
    };

    // Phase 2: Universal vegajet::quant repack dense Q6_K -> canonical VJ_Q8_DP4A (128-bit dwordx4 b=32 INT8)
    auto upload_q6k_as_q8 = [&](size_t gpu, const void* src, uint32_t ne0, uint32_t ne1) -> GpuTensorRef {
        assert((ne0 % 256u) == 0u);
        auto packed = vegajet::quant::repack_to_vj_q8(
            vegajet::quant::DiskQuantType::Q6_K,
            reinterpret_cast<const uint8_t*>(src), ne1, ne0);
        uint64_t va  = rt.vram_arena(gpu).alloc(packed.qs.size(), 256);
        uint64_t sva = rt.vram_arena(gpu).alloc(packed.ds.size() * sizeof(uint16_t), 256);
        assert(va != 0 && sva != 0 && "VRAM arena exhausted during Q6_K->VJ_Q8_DP4A repack!");
        assert(rt.upload_to_vram(gpu, va,  packed.qs.data(), packed.qs.size()));
        assert(rt.upload_to_vram(gpu, sva, packed.ds.data(), packed.ds.size() * sizeof(uint16_t)));
        return GpuTensorRef{va, 0, sva, 0, QwenQuantType::Q8_0, ne0, ne1, 1};
    };

    // Coalesced Wave64 uint4 hc_up [320, 10240] -> [320 blocks of 8 ch, 4 streams, 160 uint4] (ZERO strided 320B loads!)
    auto upload_hc_up_transposed = [&](size_t gpu, const std::string& name) -> GpuTensorRef {
        const auto& t = tensors_.at(name);
        assert(t.type == QwenQuantType::Q8_0 && t.ne[0] == 320 && t.ne[1] == 10240);
        const size_t rb = row_bytes(QwenQuantType::Q8_0, 320); // 10 x 34 B
        const uint8_t* src = t.ptr(shards_);
        std::vector<int8_t>   qs(320ULL * 4ULL * 160ULL * 16ULL); // 3,276,800 B (exact same size!)
        std::vector<uint16_t> ds(320ULL * 4ULL * 80ULL);          //   204,800 B (exact same size!)
        for (uint64_t blk = 0; blk < 320ULL; ++blk) {
            for (uint64_t s = 0; s < 4ULL; ++s) {
                int8_t*   dst_q = qs.data() + (blk * 4ULL + s) * 160ULL * 16ULL;
                uint16_t* dst_d = ds.data() + (blk * 4ULL + s) * 80ULL;
                for (uint64_t ch = 0; ch < 8ULL; ++ch) {
                    uint64_t c = blk * 8ULL + ch;
                    const auto* blks = reinterpret_cast<const quant::block_q8_0*>(src + (s * 2560ULL + c) * rb);
                    int8_t row_q[320];
                    for (uint64_t b = 0; b < 10ULL; ++b) {
                        dst_d[ch * 10ULL + b] = blks[b].d;
                        std::memcpy(row_q + b * 32ULL, blks[b].qs, 32);
                    }
                    // Burst 0: k=0..7 (16 B each) at lane = ch*8 + k
                    for (uint64_t k = 0; k < 8ULL; ++k) {
                        std::memcpy(dst_q + (ch * 8ULL + k) * 16ULL, row_q + k * 16ULL, 16);
                        std::memcpy(dst_q + (64ULL + ch * 8ULL + k) * 16ULL, row_q + (8ULL + k) * 16ULL, 16);
                    }
                    // Burst 2: k=16..19 at 128 + ch*4 + (k-16)
                    for (uint64_t k = 0; k < 4ULL; ++k) {
                        std::memcpy(dst_q + (128ULL + ch * 4ULL + k) * 16ULL, row_q + (16ULL + k) * 16ULL, 16);
                    }
                }
            }
        }
        uint64_t va  = rt.vram_arena(gpu).alloc(qs.size(), 256);
        uint64_t sva = rt.vram_arena(gpu).alloc(ds.size() * sizeof(uint16_t), 256);
        assert(va != 0 && sva != 0 && "VRAM arena exhausted!");
        assert(rt.upload_to_vram(gpu, va,  qs.data(), qs.size()));
        assert(rt.upload_to_vram(gpu, sva, ds.data(), ds.size() * sizeof(uint16_t)));
        return GpuTensorRef{va, 0, sva, 0, QwenQuantType::Q8_0, 320, 10240, 1};
    };

    // Merged MoE Router [512, 2560] F32 + Shared Gate [2560] F32 -> [513, 2560] F16 (2x less HBM2, native fdot2!)
    auto upload_router_f16 = [&](size_t gpu, const std::string& r_name, const std::string& sh_name) -> GpuTensorRef {
        const auto& tr = tensors_.at(r_name);
        const auto& ts = tensors_.at(sh_name);
        assert(tr.type == QwenQuantType::F32 && tr.ne[0] == 2560 && tr.ne[1] == 512);
        assert(ts.type == QwenQuantType::F32 && ts.ne[0] == 2560);
        const float* pr = reinterpret_cast<const float*>(tr.ptr(shards_));
        const float* ps = reinterpret_cast<const float*>(ts.ptr(shards_));
        std::vector<uint16_t> h16(513ULL * 2560ULL);
        for (size_t i = 0; i < 512ULL * 2560ULL; ++i) h16[i] = f32_to_fp16(pr[i]);
        for (size_t i = 0; i < 2560ULL; ++i) h16[512ULL * 2560ULL + i] = f32_to_fp16(ps[i]);
        return upload_raw(gpu, h16.data(), h16.size() * sizeof(uint16_t), QwenQuantType::F16, 2560, 513, 1);
    };

    auto upload_full = [&](size_t gpu, const std::string& name) -> GpuTensorRef {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            std::fprintf(stderr, "[qwen4exp] FATAL: missing tensor %s\n", name.c_str());
            std::abort();
        }
        const auto& t = it->second;
        size_t bytes = row_bytes(t.type, t.ne[0]) * t.ne[1] * t.ne[2];
        return upload_raw(gpu, t.ptr(shards_), bytes, t.type,
                          static_cast<uint32_t>(t.ne[0]), static_cast<uint32_t>(t.ne[1]), static_cast<uint32_t>(t.ne[2]));
    };

    // Row-split 2D tensor [ne0, ne1] -> [ne0, ne1/2] per GPU
    auto upload_row_split = [&](size_t gpu, const std::string& name) -> GpuTensorRef {
        const auto& t = tensors_.at(name);
        uint32_t half_r = static_cast<uint32_t>(t.ne[1] / 2);
        size_t rb = row_bytes(t.type, t.ne[0]);
        const uint8_t* ptr = t.ptr(shards_) + gpu * half_r * rb;
        return upload_raw(gpu, ptr, half_r * rb, t.type, static_cast<uint32_t>(t.ne[0]), half_r, 1);
    };

    // Col-split 2D tensor [ne0, ne1] -> [ne0/2, ne1] per GPU (block-aligned!)
    auto upload_col_split = [&](size_t gpu, const std::string& name) -> GpuTensorRef {
        const auto& t = tensors_.at(name);
        uint32_t half_c = static_cast<uint32_t>(t.ne[0] / 2);
        size_t full_rb = row_bytes(t.type, t.ne[0]);
        size_t half_rb = row_bytes(t.type, half_c);
        std::vector<uint8_t> buf(t.ne[1] * half_rb);
        const uint8_t* src = t.ptr(shards_);
        for (uint64_t r = 0; r < t.ne[1]; ++r) {
            std::memcpy(buf.data() + r * half_rb, src + r * full_rb + gpu * half_rb, half_rb);
        }
        return upload_raw(gpu, buf.data(), buf.size(), t.type, half_c, static_cast<uint32_t>(t.ne[1]), 1);
    };

    // GDN stride-16 octet head split: GPU 0 owns V-heads {0..7, 16..23, 32..39}, GPU 1 owns {8..15, 24..31, 40..47}
    // This keeps key_head = v_head % 16 strictly local (GPU 0 uses K-heads 0..7, GPU 1 uses K-heads 8..15)!
    auto upload_vhead_rows = [&](size_t gpu, const std::string& name, uint64_t row_offset_in_tensor, uint32_t rows_per_head) -> GpuTensorRef {
        const auto& t = tensors_.at(name);
        size_t rb = row_bytes(t.type, t.ne[0]);
        std::vector<uint8_t> buf(24ULL * rows_per_head * rb);
        const uint8_t* src = t.ptr(shards_) + row_offset_in_tensor * rb;
        size_t dst_off = 0;
        for (int grp = 0; grp < 3; ++grp) {
            uint64_t h_start = grp * 16 + gpu * 8;
            size_t chunk = 8ULL * rows_per_head * rb;
            std::memcpy(buf.data() + dst_off, src + h_start * rows_per_head * rb, chunk);
            dst_off += chunk;
        }
        return upload_raw(gpu, buf.data(), buf.size(), t.type, static_cast<uint32_t>(t.ne[0]), 24u * rows_per_head, 1);
    };

    // 1D vector [48] F32 split by GDN V-head octets -> [24] F32
    auto upload_vhead_vec48 = [&](size_t gpu, const std::string& name) -> GpuTensorRef {
        const auto& t = tensors_.at(name);
        const float* src = reinterpret_cast<const float*>(t.ptr(shards_));
        float buf[24];
        int k = 0;
        for (int grp = 0; grp < 3; ++grp) {
            for (int h = 0; h < 8; ++h) buf[k++] = src[grp * 16 + gpu * 8 + h];
        }
        return upload_raw(gpu, buf, sizeof(buf), QwenQuantType::F32, 24, 1, 1);
    };

    // ssm_out [6144, 2560] Q6_K col-split by V-head octets (each 8 V-heads = 1024 cols = 4 Q6_K blocks!)
    auto upload_ssm_out_split = [&](size_t gpu, const std::string& name) -> GpuTensorRef {
        const auto& t = tensors_.at(name);
        size_t full_rb = row_bytes(t.type, 6144);
        size_t oct_b   = row_bytes(t.type, 1024); // 4 Q6_K blocks = 840 B
        size_t half_rb = 3 * oct_b;
        std::vector<uint8_t> buf(2560ULL * half_rb);
        const uint8_t* src = t.ptr(shards_);
        for (uint64_t r = 0; r < 2560; ++r) {
            const uint8_t* srow = src + r * full_rb;
            uint8_t* drow = buf.data() + r * half_rb;
            for (int grp = 0; grp < 3; ++grp) {
                std::memcpy(drow + grp * oct_b, srow + (grp * 2 + gpu) * oct_b, oct_b);
            }
        }
        if (t.type == QwenQuantType::Q6_K) {
            return upload_q6k_as_q8(gpu, buf.data(), 3072, 2560);
        }
        return upload_raw(gpu, buf.data(), buf.size(), t.type, 3072, 2560, 1);
    };

    // MoE 3D [2560, 640, 512] -> row-split each expert to [2560, 320, 512]
    auto upload_moe_row_split = [&](size_t gpu, const std::string& name) -> GpuTensorRef {
        const auto& t = tensors_.at(name);
        size_t rb = row_bytes(t.type, t.ne[0]);
        size_t full_exp_b = t.ne[1] * rb;
        size_t half_exp_b = (t.ne[1] / 2) * rb;
        std::vector<uint8_t> buf(t.ne[2] * half_exp_b);
        const uint8_t* src = t.ptr(shards_);
        for (uint64_t e = 0; e < t.ne[2]; ++e) {
            std::memcpy(buf.data() + e * half_exp_b, src + e * full_exp_b + gpu * half_exp_b, half_exp_b);
        }
        return upload_raw(gpu, buf.data(), buf.size(), t.type,
                          static_cast<uint32_t>(t.ne[0]), static_cast<uint32_t>(t.ne[1] / 2), static_cast<uint32_t>(t.ne[2]));
    };

    // MoE 3D [640, 2560, 512] -> col-split each expert row to [320, 2560, 512]
    auto upload_moe_col_split = [&](size_t gpu, const std::string& name) -> GpuTensorRef {
        const auto& t = tensors_.at(name);
        size_t full_rb = row_bytes(t.type, t.ne[0]);
        size_t half_rb = row_bytes(t.type, t.ne[0] / 2);
        std::vector<uint8_t> buf(t.ne[2] * t.ne[1] * half_rb);
        const uint8_t* src = t.ptr(shards_);
        #pragma omp parallel for schedule(static)
        for (uint64_t e = 0; e < t.ne[2]; ++e) {
            const uint8_t* esrc = src + e * t.ne[1] * full_rb;
            uint8_t* edst = buf.data() + e * t.ne[1] * half_rb;
            for (uint64_t r = 0; r < t.ne[1]; ++r) {
                std::memcpy(edst + r * half_rb, esrc + r * full_rb + gpu * half_rb, half_rb);
            }
        }
        return upload_raw(gpu, buf.data(), buf.size(), t.type,
                          static_cast<uint32_t>(t.ne[0] / 2), static_cast<uint32_t>(t.ne[1]), static_cast<uint32_t>(t.ne[2]));
    };

    std::printf("[qwen4exp] Uploading 48-layer TP=2 sharded weights to 2x MI50...\n");
    for (uint32_t il = 0; il < hp_.n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        for (size_t g = 0; g < 2; ++g) {
            auto& L = layers_[g][il];
            L.is_recr = hp_.is_recr[il];
            L.is_ple  = (il == hp_.ple_layer);

            // Replicated Hyper-Connections
            L.hc_attn_norm   = upload_full(g, p + "hc_attn_norm.weight");
            L.hc_attn_down   = upload_full(g, p + "hc_attn_down.weight");
            L.hc_attn_up     = upload_hc_up_transposed(g, p + "hc_attn_up.weight");
            L.hc_attn_inject = upload_full(g, p + "hc_attn_inject.weight");
            L.hc_ffn_norm    = upload_full(g, p + "hc_ffn_norm.weight");
            L.hc_ffn_down    = upload_full(g, p + "hc_ffn_down.weight");
            L.hc_ffn_up      = upload_hc_up_transposed(g, p + "hc_ffn_up.weight");
            L.hc_ffn_inject  = upload_full(g, p + "hc_ffn_inject.weight");

            if (L.is_ple) {
                L.ple_key        = upload_full(g, p + "ple_key.weight");
                L.ple_value      = upload_full(g, p + "ple_value.weight");
                L.ple_norm_key   = upload_full(g, p + "ple_norm_key.weight");
                L.ple_norm_query = upload_full(g, p + "ple_norm_query.weight");
                L.ple_norm_conv  = upload_full(g, p + "ple_norm_conv.weight");
                L.ple_conv1d     = upload_full(g, p + "ple_conv1d.weight");
            }

            if (L.is_recr) {
                // Merge Q(1024) + K(1024) + V(3072) + Z(3072) = 8192 rows into ONE contiguous tensor -> 1 GEMV!
                const auto& qkv_t = tensors_.at(p + "attn_qkv.weight");
                const auto& z_t   = tensors_.at(p + "attn_gate.weight");
                assert(qkv_t.type == z_t.type);
                size_t rb = row_bytes(qkv_t.type, 2560);
                std::vector<uint8_t> qkvz_buf(8192ULL * rb);
                // Q[0..1023]
                std::memcpy(qkvz_buf.data() + 0ULL * rb, qkv_t.ptr(shards_) + (g * 1024ULL) * rb, 1024ULL * rb);
                // K[1024..2047]
                std::memcpy(qkvz_buf.data() + 1024ULL * rb, qkv_t.ptr(shards_) + (2048ULL + g * 1024ULL) * rb, 1024ULL * rb);
                // V[2048..5119] (stride-16 V-head octets)
                for (int grp = 0; grp < 3; ++grp) {
                    uint64_t h_start = grp * 16 + g * 8;
                    std::memcpy(qkvz_buf.data() + (2048ULL + grp * 1024ULL) * rb,
                                qkv_t.ptr(shards_) + (4096ULL + h_start * 128ULL) * rb, 1024ULL * rb);
                }
                // Z[5120..8191] (stride-16 V-head octets)
                for (int grp = 0; grp < 3; ++grp) {
                    uint64_t h_start = grp * 16 + g * 8;
                    std::memcpy(qkvz_buf.data() + (5120ULL + grp * 1024ULL) * rb,
                                z_t.ptr(shards_) + (h_start * 128ULL) * rb, 1024ULL * rb);
                }
                if (qkv_t.type == QwenQuantType::Q6_K) {
                    L.attn_qkvz = upload_q6k_as_q8(g, qkvz_buf.data(), 2560, 8192);
                } else {
                    L.attn_qkvz = upload_raw(g, qkvz_buf.data(), qkvz_buf.size(), qkv_t.type, 2560, 8192);
                }

                const auto& c_t = tensors_.at(p + "ssm_conv1d.weight");
                size_t c_rb = row_bytes(c_t.type, 4); // 16 B per channel
                L.ssm_conv1d_q = upload_raw(g, c_t.ptr(shards_) + (g * 1024ULL) * c_rb, 1024ULL * c_rb, c_t.type, 4, 1024);
                L.ssm_conv1d_k = upload_raw(g, c_t.ptr(shards_) + (2048ULL + g * 1024ULL) * c_rb, 1024ULL * c_rb, c_t.type, 4, 1024);
                L.ssm_conv1d_v = upload_vhead_rows(g, p + "ssm_conv1d.weight", 4096ULL, 128u);

                L.ssm_a       = upload_vhead_vec48(g, p + "ssm_a");
                L.ssm_dt_bias = upload_vhead_vec48(g, p + "ssm_dt.bias");

                // Merge ssm_alpha(24) + ssm_beta(24) = 48 rows F32 -> 1 GEMV!
                const auto& ta = tensors_.at(p + "ssm_alpha.weight");
                const auto& tb = tensors_.at(p + "ssm_beta.weight");
                size_t ab_rb = row_bytes(QwenQuantType::F32, 2560);
                std::vector<uint8_t> ab_buf(48ULL * ab_rb);
                for (int grp = 0; grp < 3; ++grp) {
                    uint64_t h_start = grp * 16 + g * 8;
                    std::memcpy(ab_buf.data() + (grp * 8ULL) * ab_rb, ta.ptr(shards_) + h_start * ab_rb, 8ULL * ab_rb);
                    std::memcpy(ab_buf.data() + (24ULL + grp * 8ULL) * ab_rb, tb.ptr(shards_) + h_start * ab_rb, 8ULL * ab_rb);
                }
                L.ssm_ab   = upload_raw(g, ab_buf.data(), ab_buf.size(), QwenQuantType::F32, 2560, 48);
                L.ssm_norm = upload_full(g, p + "ssm_norm.weight");
                L.ssm_out  = upload_ssm_out_split(g, p + "ssm_out.weight");
            } else {
                // Merge Q(6144) + K(256) + V(256) = 6656 rows Q6_K -> 1 GEMV!
                const auto& tq = tensors_.at(p + "attn_q.weight");
                const auto& tk = tensors_.at(p + "attn_k.weight");
                const auto& tv = tensors_.at(p + "attn_v.weight");
                size_t rb = row_bytes(tq.type, 2560);
                std::vector<uint8_t> qkv_buf(6656ULL * rb);
                std::memcpy(qkv_buf.data() + 0ULL * rb,    tq.ptr(shards_) + g * 6144ULL * rb, 6144ULL * rb);
                std::memcpy(qkv_buf.data() + 6144ULL * rb, tk.ptr(shards_) + g * 256ULL * rb,   256ULL * rb);
                std::memcpy(qkv_buf.data() + 6400ULL * rb, tv.ptr(shards_) + g * 256ULL * rb,   256ULL * rb);
                if (tq.type == QwenQuantType::Q6_K) {
                    L.attn_qkv = upload_q6k_as_q8(g, qkv_buf.data(), 2560, 6656);
                } else {
                    L.attn_qkv = upload_raw(g, qkv_buf.data(), qkv_buf.size(), tq.type, 2560, 6656);
                }
                L.attn_q_norm = upload_full(g, p + "attn_q_norm.weight");
                L.attn_k_norm = upload_full(g, p + "attn_k_norm.weight");
                {
                    const auto& to = tensors_.at(p + "attn_output.weight");
                    if (to.type == QwenQuantType::Q6_K) {
                        uint32_t half_c = static_cast<uint32_t>(to.ne[0] / 2);
                        size_t full_rb = row_bytes(to.type, to.ne[0]);
                        size_t half_rb = row_bytes(to.type, half_c);
                        std::vector<uint8_t> obuf(to.ne[1] * half_rb);
                        for (uint64_t r = 0; r < to.ne[1]; ++r) {
                            std::memcpy(obuf.data() + r * half_rb, to.ptr(shards_) + r * full_rb + g * half_rb, half_rb);
                        }
                        L.attn_output = upload_q6k_as_q8(g, obuf.data(), half_c, static_cast<uint32_t>(to.ne[1]));
                    } else {
                        L.attn_output = upload_col_split(g, p + "attn_output.weight");
                    }
                }
                // QSA Lightning Indexer: merge BF16 q_proj(512) + k_proj(128) -> [640, 2560] FP16 for native fdot2!
                if (tensors_.count(p + "indexer.q_proj.weight") && tensors_.count(p + "indexer.k_proj.weight")) {
                    const auto& iq = tensors_.at(p + "indexer.q_proj.weight");
                    const auto& ik = tensors_.at(p + "indexer.k_proj.weight");
                    std::vector<uint16_t> qk16(640ULL * 2560ULL);
                    auto conv_bf16 = [&](const HostTensor& ht, size_t dst_row_off, size_t nrows) {
                        const uint16_t* sp = reinterpret_cast<const uint16_t*>(ht.ptr(shards_));
                        for (size_t i = 0; i < nrows * 2560ULL; ++i) {
                            uint32_t fb = static_cast<uint32_t>(sp[i]) << 16;
                            float fv;
                            std::memcpy(&fv, &fb, 4);
                            qk16[dst_row_off * 2560ULL + i] = f32_to_fp16(fv);
                        }
                    };
                    conv_bf16(iq, 0, 512);
                    conv_bf16(ik, 512, 128);
                    L.idx_qk_proj = upload_raw(g, qk16.data(), qk16.size() * sizeof(uint16_t), QwenQuantType::F16, 2560, 640);
                    L.idx_q_norm  = upload_full(g, p + "indexer.q_norm.weight");
                    L.idx_k_norm  = upload_full(g, p + "indexer.k_norm.weight");
                }
            }

            // MoE Router (merged [513, 2560] F16 for exact Top-10 parity) + Shared (ALL repacked to 128-bit VJ_Q8_DP4A!) + Routed Experts
            L.ffn_gate_inp       = upload_router_f16(g, p + "ffn_gate_inp.weight", p + "ffn_gate_inp_shexp.weight");
            L.ffn_gate_inp_shexp = GpuTensorRef{};
            {
                auto up_sh_row = [&](const std::string& sname) -> GpuTensorRef {
                    const auto& t = tensors_.at(sname);
                    uint32_t half_r = static_cast<uint32_t>(t.ne[1] / 2);
                    size_t rb = row_bytes(t.type, t.ne[0]);
                    const uint8_t* ptr = t.ptr(shards_) + g * half_r * rb;
                    if (t.type == QwenQuantType::Q6_K) return upload_q6k_as_q8(g, ptr, static_cast<uint32_t>(t.ne[0]), half_r);
                    return upload_raw(g, ptr, half_r * rb, t.type, static_cast<uint32_t>(t.ne[0]), half_r, 1);
                };
                L.ffn_gate_shexp = up_sh_row(p + "ffn_gate_shexp.weight");
                L.ffn_up_shexp   = up_sh_row(p + "ffn_up_shexp.weight");
            }
            L.ffn_down_shexp = upload_col_split(g, p + "ffn_down_shexp.weight");
            {
                const auto& tg = tensors_.at(p + "ffn_gate_exps.weight");
                const auto& tu = tensors_.at(p + "ffn_up_exps.weight");
                const uint64_t half_r = 320ULL;
                const uint8_t* pg_base = tg.ptr(shards_);
                const uint8_t* pu_base = tu.ptr(shards_);

                if (tg.type == QwenQuantType::IQ2_S) {
                    // Subwave-16 dwordx4 merged IQ2_S: 104 uint4 (416 u32 = 1664 B) per row!
                    // [0..79] uint4 qp_gu[80] (x,y=Gate 4x u16; z,w=Up 4x u16) | [80..99] u32 hs_gu[80] | [100..103] u32 d_gu[10]+6pad
                    assert(tg.ne[0] == 2560 && tg.ne[1] == 640 && tg.ne[2] == 512 && tu.type == QwenQuantType::IQ2_S);
                    const uint64_t rb = row_bytes(QwenQuantType::IQ2_S, 2560);
                    std::vector<uint32_t> merged(512ULL * half_r * 416ULL, 0u);
                    #pragma omp parallel for schedule(static)
                    for (uint64_t e = 0; e < 512ULL; ++e) {
                        const uint8_t* eg = pg_base + (e * 640ULL + g * half_r) * rb;
                        const uint8_t* eu = pu_base + (e * 640ULL + g * half_r) * rb;
                        for (uint64_t r = 0; r < half_r; ++r) {
                            const auto* bg = reinterpret_cast<const quant::block_iq2_s*>(eg + r * rb);
                            const auto* bu = reinterpret_cast<const quant::block_iq2_s*>(eu + r * rb);
                            uint32_t* dst = merged.data() + (e * half_r + r) * 416ULL;
                            for (uint32_t b = 0; b < 10u; ++b) {
                                for (uint32_t i = 0; i < 8u; ++i) {
                                    uint32_t ib = b * 8u + i;
                                    uint32_t g0 = bg[b].qs[i*4+0] | (static_cast<uint32_t>(bg[b].qs[32+i*4+0]) << 8);
                                    uint32_t g1 = bg[b].qs[i*4+1] | (static_cast<uint32_t>(bg[b].qs[32+i*4+1]) << 8);
                                    uint32_t g2 = bg[b].qs[i*4+2] | (static_cast<uint32_t>(bg[b].qs[32+i*4+2]) << 8);
                                    uint32_t g3 = bg[b].qs[i*4+3] | (static_cast<uint32_t>(bg[b].qs[32+i*4+3]) << 8);
                                    uint32_t u0 = bu[b].qs[i*4+0] | (static_cast<uint32_t>(bu[b].qs[32+i*4+0]) << 8);
                                    uint32_t u1 = bu[b].qs[i*4+1] | (static_cast<uint32_t>(bu[b].qs[32+i*4+1]) << 8);
                                    uint32_t u2 = bu[b].qs[i*4+2] | (static_cast<uint32_t>(bu[b].qs[32+i*4+2]) << 8);
                                    uint32_t u3 = bu[b].qs[i*4+3] | (static_cast<uint32_t>(bu[b].qs[32+i*4+3]) << 8);
                                    dst[ib * 4u + 0u] = g0 | (g1 << 16);
                                    dst[ib * 4u + 1u] = g2 | (g3 << 16);
                                    dst[ib * 4u + 2u] = u0 | (u1 << 16);
                                    dst[ib * 4u + 3u] = u2 | (u3 << 16);
                                    uint32_t ghs = static_cast<uint32_t>(bg[b].qh[i]) | (static_cast<uint32_t>(bg[b].scales[i]) << 8);
                                    uint32_t uhs = static_cast<uint32_t>(bu[b].qh[i]) | (static_cast<uint32_t>(bu[b].scales[i]) << 8);
                                    dst[320u + ib] = ghs | (uhs << 16);
                                }
                                dst[400u + b] = static_cast<uint32_t>(bg[b].d) | (static_cast<uint32_t>(bu[b].d) << 16);
                            }
                        }
                    }
                    uint64_t va = rt.vram_arena(g).alloc(merged.size() * sizeof(uint32_t), 256);
                    assert(va != 0 && "VRAM arena exhausted!");
                    assert(rt.upload_to_vram(g, va, merged.data(), merged.size() * sizeof(uint32_t)));
                    L.ffn_gate_exps = GpuTensorRef{va, 0, 0, 0, QwenQuantType::IQ2_S, 2560, 320, 512};
                    L.ffn_up_exps   = GpuTensorRef{};
                } else if (tg.type == QwenQuantType::IQ3_XXS) {
                    // Subwave-16 dwordx4 merged IQ3_XXS: 124 uint4 (496 u32 = 1984 B) per row!
                    // [0..79] uint4 qp_gu[80] (x,y=Gate 8 qs; z,w=Up 8 qs) | [80..119] u2 aux_gu[80] | [120..123] u32 d_gu[10]+6pad
                    assert(tg.ne[0] == 2560 && tg.ne[1] == 640 && tg.ne[2] == 512 && tu.type == QwenQuantType::IQ3_XXS);
                    const uint64_t rb = row_bytes(QwenQuantType::IQ3_XXS, 2560);
                    std::vector<uint32_t> merged(512ULL * half_r * 496ULL, 0u);
                    #pragma omp parallel for schedule(static)
                    for (uint64_t e = 0; e < 512ULL; ++e) {
                        const uint8_t* eg = pg_base + (e * 640ULL + g * half_r) * rb;
                        const uint8_t* eu = pu_base + (e * 640ULL + g * half_r) * rb;
                        for (uint64_t r = 0; r < half_r; ++r) {
                            const auto* bg = reinterpret_cast<const quant::block_iq3_xxs*>(eg + r * rb);
                            const auto* bu = reinterpret_cast<const quant::block_iq3_xxs*>(eu + r * rb);
                            uint32_t* dst = merged.data() + (e * half_r + r) * 496ULL;
                            for (uint32_t b = 0; b < 10u; ++b) {
                                for (uint32_t i = 0; i < 8u; ++i) {
                                    uint32_t ib = b * 8u + i;
                                    uint32_t g0, g1, u0, u1, gaux, uaux;
                                    std::memcpy(&g0,   bg[b].qs + i * 8u,      4);
                                    std::memcpy(&g1,   bg[b].qs + i * 8u + 4u, 4);
                                    std::memcpy(&u0,   bu[b].qs + i * 8u,      4);
                                    std::memcpy(&u1,   bu[b].qs + i * 8u + 4u, 4);
                                    std::memcpy(&gaux, bg[b].qs + 64u + i * 4u, 4);
                                    std::memcpy(&uaux, bu[b].qs + 64u + i * 4u, 4);
                                    dst[ib * 4u + 0u] = g0;
                                    dst[ib * 4u + 1u] = g1;
                                    dst[ib * 4u + 2u] = u0;
                                    dst[ib * 4u + 3u] = u1;
                                    dst[320u + ib * 2u + 0u] = gaux;
                                    dst[320u + ib * 2u + 1u] = uaux;
                                }
                                dst[480u + b] = static_cast<uint32_t>(bg[b].d) | (static_cast<uint32_t>(bu[b].d) << 16);
                            }
                        }
                    }
                    uint64_t va = rt.vram_arena(g).alloc(merged.size() * sizeof(uint32_t), 256);
                    assert(va != 0 && "VRAM arena exhausted!");
                    assert(rt.upload_to_vram(g, va, merged.data(), merged.size() * sizeof(uint32_t)));
                    L.ffn_gate_exps = GpuTensorRef{va, 0, 0, 0, QwenQuantType::IQ3_XXS, 2560, 320, 512};
                    L.ffn_up_exps   = GpuTensorRef{};
                } else if (tg.type == QwenQuantType::IQ4_XS) {
                    // Subwave-16 dwordx4 DP4A merged IQ4_XS: 180 uint4 (720 u32 = 2880 B) per row!
                    // [0..159] 80 pairs of uint4 (gate 16B reordered-pair nibbles, up 16B) | [160..179] u32 d_gu[80] (lo16=g_dl, hi16=u_dl)
                    assert(tg.ne[0] == 2560 && tg.ne[1] == 640 && tg.ne[2] == 512 && tu.type == QwenQuantType::IQ4_XS);
                    const uint64_t rb = row_bytes(QwenQuantType::IQ4_XS, 2560);
                    std::vector<uint32_t> merged(512ULL * half_r * 720ULL, 0u);
                    #pragma omp parallel for schedule(static)
                    for (uint64_t e = 0; e < 512ULL; ++e) {
                        const uint8_t* eg = pg_base + (e * 640ULL + g * half_r) * rb;
                        const uint8_t* eu = pu_base + (e * 640ULL + g * half_r) * rb;
                        for (uint64_t r = 0; r < half_r; ++r) {
                            const auto* bg = reinterpret_cast<const quant::block_iq4_xs*>(eg + r * rb);
                            const auto* bu = reinterpret_cast<const quant::block_iq4_xs*>(eu + r * rb);
                            uint32_t* dst = merged.data() + (e * half_r + r) * 720ULL;
                            for (uint32_t b = 0; b < 10u; ++b) {
                                float gd_base = fp16_to_f32(bg[b].d);
                                float ud_base = fp16_to_f32(bu[b].d);
                                for (uint32_t i = 0; i < 8u; ++i) {
                                    uint32_t ib = b * 8u + i;
                                    auto pack_16 = [](const uint8_t* src16, uint8_t* out16) {
                                        uint8_t nib[32];
                                        for (int j = 0; j < 16; ++j) {
                                            nib[j]      = src16[j] & 0xFu;
                                            nib[j + 16] = src16[j] >> 4;
                                        }
                                        for (int k = 0; k < 16; ++k) {
                                            out16[k] = static_cast<uint8_t>(nib[2 * k] | (nib[2 * k + 1] << 4));
                                        }
                                    };
                                    uint8_t g16[16], u16[16];
                                    pack_16(bg[b].qs + i * 16u, g16);
                                    pack_16(bu[b].qs + i * 16u, u16);
                                    std::memcpy(dst + ib * 8u + 0u, g16, 16);
                                    std::memcpy(dst + ib * 8u + 4u, u16, 16);
                                    int gls = ((bg[b].scales_l[i >> 1] >> (4u * (i & 1u))) & 0xFu) | (((bg[b].scales_h >> (2u * i)) & 3u) << 4);
                                    int uls = ((bu[b].scales_l[i >> 1] >> (4u * (i & 1u))) & 0xFu) | (((bu[b].scales_h >> (2u * i)) & 3u) << 4);
                                    uint16_t gdl = f32_to_fp16(gd_base * static_cast<float>(gls - 32));
                                    uint16_t udl = f32_to_fp16(ud_base * static_cast<float>(uls - 32));
                                    dst[640u + ib] = static_cast<uint32_t>(gdl) | (static_cast<uint32_t>(udl) << 16);
                                }
                            }
                        }
                    }
                    uint64_t va = rt.vram_arena(g).alloc(merged.size() * sizeof(uint32_t), 256);
                    assert(va != 0 && "VRAM arena exhausted!");
                    assert(rt.upload_to_vram(g, va, merged.data(), merged.size() * sizeof(uint32_t)));
                    L.ffn_gate_exps = GpuTensorRef{va, 0, 0, 0, QwenQuantType::IQ4_XS, 2560, 320, 512};
                    L.ffn_up_exps   = GpuTensorRef{};
                } else {
                    L.ffn_gate_exps = upload_moe_row_split(g, p + "ffn_gate_exps.weight");
                    L.ffn_up_exps   = upload_moe_row_split(g, p + "ffn_up_exps.weight");
                }
            }
            L.ffn_down_exps      = upload_moe_col_split(g, p + "ffn_down_exps.weight");
        }
        if ((il + 1) % 12 == 0) {
            std::printf("  uploaded %u/48 layers | GPU0=%.2f GiB GPU1=%.2f GiB\n",
                        il + 1,
                        rt.vram_arena(0).used() / (1024.0 * 1024.0 * 1024.0),
                        rt.vram_arena(1).used() / (1024.0 * 1024.0 * 1024.0));
        }
    }

    // Output head (TP=2 row-split vocab: 124,160 rows/GPU!)
    for (size_t g = 0; g < 2; ++g) {
        hc_head_norm_[g]  = upload_full(g, "output_hc_norm.weight");
        hc_head_down_[g]  = upload_full(g, "output_hc_down.weight");
        hc_head_up_[g]    = upload_hc_up_transposed(g, "output_hc_up.weight");
        {
            const auto& ow = tensors_.at("output.weight");
            if (vocab_q8 && ow.type == QwenQuantType::Q6_K) {
                uint32_t half_r = static_cast<uint32_t>(ow.ne[1] / 2);
                size_t rb = row_bytes(ow.type, ow.ne[0]);
                const uint8_t* ptr = ow.ptr(shards_) + g * half_r * rb;
                output_weight_[g] = upload_q6k_as_q8(g, ptr, static_cast<uint32_t>(ow.ne[0]), half_r);
            } else {
                output_weight_[g] = upload_row_split(g, "output.weight");
            }
        }

        // Allocate runtime states & scratch
        auto& S = states_[g];
        S.max_ctx   = (max_ctx + 31u) & ~31u;
        S.max_pages = S.max_ctx / 32u;
        auto zalloc = [&](size_t bytes) -> uint64_t {
            uint64_t va = rt.vram_arena(g).alloc(bytes, 256);
            assert(va != 0);
            std::vector<uint8_t> zeros(std::min<size_t>(bytes, 4 * 1024 * 1024), 0);
            size_t done = 0;
            while (done < bytes) {
                size_t ch = std::min(bytes - done, zeros.size());
                assert(rt.upload_to_vram(g, va + done, zeros.data(), ch));
                done += ch;
            }
            return va;
        };
        // 6-slot FP32 GDN & conv rings for O(1) speculative rollback (K <= 5; slot 0 at offset 0 -> 100% M=1 compatible!)
        S.gdn_state_va   = zalloc(static_cast<size_t>(kGdnRingSlots) * 36ULL * 24ULL * 128ULL * 128ULL * sizeof(float));
        S.gdn_conv_va    = zalloc(static_cast<size_t>(kGdnRingSlots) * 36ULL * 3ULL * 5120ULL * sizeof(float));
        S.ple_conv_va    = zalloc(static_cast<size_t>(kGdnRingSlots) * 9ULL * 10240ULL * sizeof(float));
        // Paged FP16 KV cache (32 tokens/page, exact FP16 parity + native v_dot2_f32_f16 Split-K!)
        S.kv_k_va        = zalloc(12ULL * S.max_ctx * 256ULL * sizeof(uint16_t));
        S.kv_v_va        = zalloc(12ULL * S.max_ctx * 256ULL * sizeof(uint16_t));
        {
            std::vector<uint32_t> pt(S.max_pages);
            for (uint32_t p = 0; p < S.max_pages; ++p) pt[p] = p;
            S.kv_page_tbl_va = rt.vram_arena(g).alloc(pt.size() * sizeof(uint32_t), 256);
            assert(S.kv_page_tbl_va != 0);
            assert(rt.upload_to_vram(g, S.kv_page_tbl_va, pt.data(), pt.size() * sizeof(uint32_t)));
        }
        // MTP 1-layer KV cache + scratch
        S.mtp_kv_k_va     = zalloc(1ULL * S.max_ctx * 256ULL * sizeof(uint16_t));
        S.mtp_kv_v_va     = zalloc(1ULL * S.max_ctx * 256ULL * sizeof(uint16_t));
        S.mtp_h_va        = zalloc(static_cast<size_t>(kMaxBatch + 2u) * 10240ULL * sizeof(float));
        S.mtp_eh_cat_q8   = zalloc(4ULL * 5120ULL * sizeof(int8_t));
        S.mtp_eh_cat_d    = zalloc(4ULL * 320ULL  * sizeof(float));
        S.mtp_res_hc_va   = zalloc(10240ULL * sizeof(float));
        // EVICT / Batched MoE grouping scratch
        S.moe_uniq_ids_va  = zalloc(512ULL * sizeof(int32_t));
        S.moe_uniq_cnt_va  = zalloc(512ULL * sizeof(uint32_t));
        S.moe_uniq_off_va  = zalloc(512ULL * sizeof(uint32_t));
        S.moe_tok_slots_va = zalloc(static_cast<size_t>(kMaxBatch) * 10ULL * sizeof(uint32_t));
        S.moe_n_uniq_va    = zalloc(16ULL * sizeof(uint32_t));

        S.qsa_splitk_va   = zalloc(static_cast<size_t>(kMaxBatch) * 12ULL * 8ULL * 258ULL * sizeof(float));
        S.idx_k_raw_va    = zalloc(12ULL * 4ULL * 128ULL * sizeof(float));
        S.idx_k_pool_va   = zalloc(12ULL * (S.max_ctx / 4ULL) * 128ULL * sizeof(uint16_t));
        S.idx_qk_buf_va   = zalloc(640ULL * sizeof(float));
        S.idx_scores_va   = zalloc((S.max_ctx / 4ULL) * sizeof(float));
        S.idx_sel_toks_va = zalloc(2052ULL * sizeof(uint32_t));

        // Batched activation scratch sized for kMaxBatch = 32 (token 0 at offset 0 -> 100% M=1 super-kernel compatible!)
        const size_t B = kMaxBatch;
        S.res_hc_va      = zalloc(B * 10240ULL * sizeof(float));
        S.xn_va          = zalloc(B * 10240ULL * sizeof(float));
        S.xn_q8_va       = zalloc(B * 10240ULL * sizeof(int8_t));
        S.xn_d_va        = zalloc(B * 640ULL   * sizeof(float));
        S.hc_lo_va       = zalloc(8ULL * B * 320ULL * sizeof(float) + B * 512ULL); // 8-way Split-K + pre-quantized hc_lo_q8/d
        S.hc_lo_part_va  = zalloc(960ULL       * sizeof(float));
        S.hc_rms_part_va = zalloc(64ULL        * sizeof(float));
        S.hc_inject_va   = zalloc(B * 4ULL     * sizeof(float));
        S.hc_bar_va      = zalloc(128ULL       * sizeof(uint32_t));
        S.mixed_va       = zalloc(B * 2560ULL  * sizeof(float));
        S.mixed_f16_va   = zalloc(B * 2560ULL  * sizeof(uint16_t));
        S.mixed_q8_va    = zalloc(B * 2560ULL  * sizeof(int8_t));
        S.mixed_d_va     = zalloc(B * 160ULL   * sizeof(float));
        S.mixed_sum8_va  = zalloc(B * 320ULL   * sizeof(int16_t));
        S.branch_va      = zalloc(3ULL * B * 2560ULL * sizeof(float)); // 3-way Split-E for M<=64 prefill AND M=1/M=5!
        S.ple_emb_va     = zalloc(B * 2560ULL  * sizeof(float));
        S.ple_emb_q8_va  = zalloc(B * 2560ULL  * sizeof(int8_t));
        S.ple_emb_d_va   = zalloc(B * 160ULL   * sizeof(float));
        S.ple_key_va     = zalloc(B * 10240ULL * sizeof(float));
        S.ple_val_va     = zalloc(B * 2560ULL  * sizeof(float));
        S.ple_gated_va   = zalloc(B * 10240ULL * sizeof(float));
        S.qkv_local_va   = zalloc(B * 8192ULL  * sizeof(float)); // per-tok [Q(1024), K(1024), V(3072), Z(3072)]
        S.z_local_va     = S.qkv_local_va + 5120ULL * sizeof(float);
        S.alpha_va       = zalloc(B * 48ULL    * sizeof(float)); // per-tok [alpha(24), beta(24)]
        S.beta_va        = S.alpha_va + 24ULL * sizeof(float);
        S.qk_norm_va     = zalloc(B * 16ULL    * sizeof(float));
        S.gdn_out_va     = zalloc(B * 3072ULL  * sizeof(float));
        S.gdn_out_q8_va  = zalloc(B * 3072ULL  * sizeof(int8_t));
        S.gdn_out_d_va   = zalloc(B * 192ULL   * sizeof(float));
        S.gdn_out_sum8_va= zalloc(B * 384ULL   * sizeof(int16_t));
        S.q_full_va      = zalloc(B * 6656ULL  * sizeof(float)); // per-tok [Q(6144), K(256), V(256)]
        S.k_cur_va       = S.q_full_va + 6144ULL * sizeof(float);
        S.v_cur_va       = S.q_full_va + 6400ULL * sizeof(float);
        S.attn_out_va    = zalloc(B * 3072ULL  * sizeof(float));
        S.attn_out_q8_va = zalloc(B * 3072ULL  * sizeof(int8_t));
        S.attn_out_d_va  = zalloc(B * 192ULL   * sizeof(float));
        S.attn_out_sum8_va = zalloc(B * 384ULL * sizeof(int16_t));
        S.router_logits_va = zalloc(B * 516ULL * sizeof(float));
        S.expert_ids_va  = zalloc(B * 10ULL    * sizeof(int32_t));
        S.expert_wts_va  = zalloc(B * 10ULL    * sizeof(float));
        S.sh_gate_va     = zalloc(B * 4ULL     * sizeof(float));
        S.moe_inter_va   = zalloc(B * 10ULL * 320ULL * sizeof(float));
        S.moe_inter_q8_va= zalloc(B * 10ULL * 320ULL * sizeof(int8_t));
        S.moe_inter_d_va = zalloc(B * 10ULL * 20ULL  * sizeof(float));
        S.sh_inter_va    = zalloc(B * 320ULL   * sizeof(float));
        S.sh_inter_q8_va = zalloc(B * 320ULL   * sizeof(int8_t));
        S.sh_inter_d_va  = zalloc(B * 20ULL    * sizeof(float));
        S.argmax_out_va  = zalloc(B * 512ULL   * sizeof(uint32_t));
        S.super_trace_va = zalloc(128 * 16 * sizeof(uint64_t));

        // Build and upload VRAM descriptor tables for 240-WG Persistent Super-Kernels (~16 KiB total!)
        {
            SuperRuntimeDesc rt_desc{};
            rt_desc.res_hc        = S.res_hc_va;
            rt_desc.xn            = S.xn_va;
            rt_desc.xn_q8         = S.xn_q8_va;
            rt_desc.xn_d          = S.xn_d_va;
            rt_desc.hc_lo_part    = S.hc_lo_part_va;
            rt_desc.hc_rms_part   = S.hc_rms_part_va;
            rt_desc.hc_inject     = S.hc_inject_va;
            rt_desc.hc_bar        = S.hc_bar_va;
            rt_desc.mixed         = S.mixed_va;
            rt_desc.mixed_f16     = S.mixed_f16_va;
            rt_desc.mixed_q8      = S.mixed_q8_va;
            rt_desc.mixed_d       = S.mixed_d_va;
            rt_desc.mixed_sum8    = S.mixed_sum8_va;
            rt_desc.branch        = S.branch_va;
            rt_desc.qkv_local     = S.qkv_local_va;
            rt_desc.z_local       = S.z_local_va;
            rt_desc.alpha         = S.alpha_va;
            rt_desc.beta          = S.beta_va;
            rt_desc.qk_norm       = S.qk_norm_va;
            rt_desc.gdn_out       = S.gdn_out_va;
            rt_desc.gdn_out_q8    = S.gdn_out_q8_va;
            rt_desc.gdn_out_d     = S.gdn_out_d_va;
            rt_desc.q_full        = S.q_full_va;
            rt_desc.k_cur         = S.k_cur_va;
            rt_desc.v_cur         = S.v_cur_va;
            rt_desc.kv_page_tbl   = S.kv_page_tbl_va;
            rt_desc.qsa_splitk    = S.qsa_splitk_va;
            rt_desc.attn_out      = S.attn_out_va;
            rt_desc.attn_out_q8   = S.attn_out_q8_va;
            rt_desc.attn_out_d    = S.attn_out_d_va;
            rt_desc.idx_qk_buf    = S.idx_qk_buf_va;
            rt_desc.router_logits = S.router_logits_va;
            rt_desc.expert_ids    = S.expert_ids_va;
            rt_desc.expert_wts    = S.expert_wts_va;
            rt_desc.sh_gate       = S.sh_gate_va;
            rt_desc.moe_inter     = S.moe_inter_va;
            rt_desc.moe_inter_q8  = S.moe_inter_q8_va;
            rt_desc.moe_inter_d   = S.moe_inter_d_va;
            rt_desc.sh_inter      = S.sh_inter_va;
            rt_desc.sh_inter_q8   = S.sh_inter_q8_va;
            rt_desc.sh_inter_d    = S.sh_inter_d_va;
            rt_desc.ar_payload    = rt.mailbox_payload_gpu_va();
            rt_desc.ar_flags      = rt.mailbox_flags_gpu_va();
            rt_desc.trace         = S.super_trace_va;
            rt_desc.rms_eps       = hp_.rms_eps;
            rt_desc.rope_theta    = hp_.rope_theta;
            S.super_rt_desc_va = rt.vram_arena(g).alloc(sizeof(SuperRuntimeDesc), 256);
            assert(S.super_rt_desc_va != 0);
            assert(rt.upload_to_vram(g, S.super_rt_desc_va, &rt_desc, sizeof(SuperRuntimeDesc)));

            std::vector<LayerGdnDesc> gdn_descs(36);
            std::vector<LayerQsaDesc> qsa_descs(12);
            std::vector<LayerMoeDesc> moe_descs(48);
            for (uint32_t il = 0; il < hp_.n_layer; ++il) {
                const auto& L = layers_[g][il];
                if (L.is_recr) {
                    int ridx = rec_idx_[il];
                    auto& D = gdn_descs[ridx];
                    D.hc_norm    = L.hc_attn_norm.va;
                    D.hc_down_qs = L.hc_attn_down.va;
                    D.hc_down_ds = L.hc_attn_down.scale_va;
                    D.hc_up_qs   = L.hc_attn_up.va;
                    D.hc_up_ds   = L.hc_attn_up.scale_va;
                    D.hc_inject  = L.hc_attn_inject.va;
                    D.qkvz_qs    = L.attn_qkvz.va;
                    D.qkvz_ds    = L.attn_qkvz.scale_va;
                    D.ssm_ab     = L.ssm_ab.va;
                    D.cw_q       = L.ssm_conv1d_q.va;
                    D.cw_k       = L.ssm_conv1d_k.va;
                    D.cw_v       = L.ssm_conv1d_v.va;
                    D.conv_hist  = S.gdn_conv_va + static_cast<uint64_t>(ridx) * 3ULL * 5120ULL * sizeof(float);
                    D.ssm_a      = L.ssm_a.va;
                    D.dt_bias    = L.ssm_dt_bias.va;
                    D.gdn_state  = S.gdn_state_va + static_cast<uint64_t>(ridx) * 24ULL * 128ULL * 128ULL * sizeof(float);
                    D.ssm_norm   = L.ssm_norm.va;
                    D.ssm_out_qs = L.ssm_out.va;
                    D.ssm_out_ds = L.ssm_out.scale_va;
                } else {
                    int aidx = attn_idx_[il];
                    auto& D = qsa_descs[aidx];
                    const uint64_t kv_off = static_cast<uint64_t>(aidx) * S.max_ctx * 256ULL * sizeof(uint16_t);
                    D.hc_norm     = L.hc_attn_norm.va;
                    D.hc_down_qs  = L.hc_attn_down.va;
                    D.hc_down_ds  = L.hc_attn_down.scale_va;
                    D.hc_up_qs    = L.hc_attn_up.va;
                    D.hc_up_ds    = L.hc_attn_up.scale_va;
                    D.hc_inject   = L.hc_attn_inject.va;
                    D.qkv_qs      = L.attn_qkv.va;
                    D.qkv_ds      = L.attn_qkv.scale_va;
                    D.q_norm      = L.attn_q_norm.va;
                    D.k_norm      = L.attn_k_norm.va;
                    D.kv_k        = S.kv_k_va + kv_off;
                    D.kv_v        = S.kv_v_va + kv_off;
                    D.idx_qk_proj = L.idx_qk_proj.va;
                    D.idx_q_norm  = L.idx_q_norm.va;
                    D.idx_k_norm  = L.idx_k_norm.va;
                    D.idx_k_raw   = S.idx_k_raw_va  + static_cast<uint64_t>(aidx) * 4ULL * 128ULL * sizeof(float);
                    D.idx_k_pool  = S.idx_k_pool_va + static_cast<uint64_t>(aidx) * (S.max_ctx / 4ULL) * 128ULL * sizeof(uint16_t);
                    D.out_qs      = L.attn_output.va;
                    D.out_ds      = L.attn_output.scale_va;
                }
                {
                    auto& M = moe_descs[il];
                    M.hc_norm      = L.hc_ffn_norm.va;
                    M.hc_down_qs   = L.hc_ffn_down.va;
                    M.hc_down_ds   = L.hc_ffn_down.scale_va;
                    M.hc_up_qs     = L.hc_ffn_up.va;
                    M.hc_up_ds     = L.hc_ffn_up.scale_va;
                    M.hc_inject    = L.hc_ffn_inject.va;
                    M.router_f16   = L.ffn_gate_inp.va;
                    M.sh_gate_qs   = L.ffn_gate_shexp.va;
                    M.sh_gate_ds   = L.ffn_gate_shexp.scale_va;
                    M.sh_up_qs     = L.ffn_up_shexp.va;
                    M.sh_up_ds     = L.ffn_up_shexp.scale_va;
                    M.exps_gu      = L.ffn_gate_exps.va;
                    M.exps_down_qs = L.ffn_down_exps.va;
                    M.exps_down_ds = L.ffn_down_exps.scale_va;
                    M.sh_down_qs   = L.ffn_down_shexp.va;
                    M.sh_down_ds   = L.ffn_down_shexp.scale_va;
                }
            }
            S.gdn_desc_va = rt.vram_arena(g).alloc(gdn_descs.size() * sizeof(LayerGdnDesc), 256);
            S.qsa_desc_va = rt.vram_arena(g).alloc(qsa_descs.size() * sizeof(LayerQsaDesc), 256);
            S.moe_desc_va = rt.vram_arena(g).alloc(moe_descs.size() * sizeof(LayerMoeDesc), 256);
            assert(S.gdn_desc_va && S.qsa_desc_va && S.moe_desc_va);
            assert(rt.upload_to_vram(g, S.gdn_desc_va, gdn_descs.data(), gdn_descs.size() * sizeof(LayerGdnDesc)));
            assert(rt.upload_to_vram(g, S.qsa_desc_va, qsa_descs.data(), qsa_descs.size() * sizeof(LayerQsaDesc)));
            assert(rt.upload_to_vram(g, S.moe_desc_va, moe_descs.data(), moe_descs.size() * sizeof(LayerMoeDesc)));
        }
    }

    // Pin token_embd (520 MiB) in RAM and drop weight shards 0..2 from OS page cache so 26.8 GiB PLE stays resident!
    {
        const auto& te = tensors_.at("token_embd.weight");
        token_embd_rb_ = row_bytes(te.type, te.ne[0]);
        size_t te_bytes = token_embd_rb_ * te.ne[1];
        token_embd_ram_.resize(te_bytes);
        std::memcpy(token_embd_ram_.data(), te.ptr(shards_), te_bytes);
        for (size_t si = 0; si < shards_.size(); ++si) {
            if (si != tensors_.at("per_layer_token_embd.weight").shard_idx) {
                madvise(shards_[si].base, shards_[si].size, MADV_DONTNEED);
            }
        }
    }

    std::printf("[qwen4exp] Upload complete! GPU0=%.2f / %.2f GiB | GPU1=%.2f / %.2f GiB\n",
                rt.vram_arena(0).used() / (1024.0 * 1024.0 * 1024.0),
                rt.vram_arena(0).capacity() / (1024.0 * 1024.0 * 1024.0),
                rt.vram_arena(1).used() / (1024.0 * 1024.0 * 1024.0),
                rt.vram_arena(1).capacity() / (1024.0 * 1024.0 * 1024.0));
    return true;
}

bool Qwen4ExpModel::load_mtp_tp2(KfdRuntime& rt, const std::string& mtp_gguf_path) {
    assert(rt.num_gpus() == 2);
    int fd = open(mtp_gguf_path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::perror(("[mtp] open " + mtp_gguf_path).c_str());
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) { close(fd); return false; }
    void* base = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { std::perror("[mtp] mmap"); close(fd); return false; }

    BinReader rd{reinterpret_cast<const uint8_t*>(base), reinterpret_cast<const uint8_t*>(base) + st.st_size};
    char magic[4];
    std::memcpy(magic, rd.p, 4); rd.p += 4;
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        munmap(base, st.st_size); close(fd);
        return false;
    }
    uint32_t ver = rd.read<uint32_t>();
    uint64_t n_tensors = rd.read<uint64_t>();
    uint64_t n_kv = rd.read<uint64_t>();
    uint64_t alignment = 32;
    for (uint64_t k = 0; k < n_kv; ++k) {
        std::string key = rd.read_str();
        uint32_t vt = rd.read<uint32_t>();
        if (key == "general.alignment" && vt == 4) alignment = rd.read<uint32_t>();
        else rd.skip_val(vt);
    }
    struct MtpHT {
        std::string name;
        uint32_t n_dims = 0;
        uint64_t ne[4] = {1, 1, 1, 1};
        QwenQuantType type = QwenQuantType::F32;
        uint64_t data_off = 0;
    };
    std::unordered_map<std::string, MtpHT> mt;
    for (uint64_t t = 0; t < n_tensors; ++t) {
        MtpHT ht;
        ht.name = rd.read_str();
        ht.n_dims = rd.read<uint32_t>();
        for (uint32_t d = 0; d < ht.n_dims; ++d) ht.ne[d] = rd.read<uint64_t>();
        ht.type = static_cast<QwenQuantType>(rd.read<uint32_t>());
        ht.data_off = rd.read<uint64_t>();
        mt[ht.name] = std::move(ht);
    }
    uint64_t hdr_bytes = static_cast<uint64_t>(rd.p - reinterpret_cast<const uint8_t*>(base));
    uint64_t data_base_off = (hdr_bytes + alignment - 1ULL) & ~(alignment - 1ULL);
    auto tptr = [&](const MtpHT& ht) -> const uint8_t* {
        return reinterpret_cast<const uint8_t*>(base) + data_base_off + ht.data_off;
    };

    // Planar Reordered-Pair Q4_0 uploader (identical nibble-pair + 8-row interleave layout for MTP Q4_0!)
    auto upload_q4 = [&](size_t gpu, const void* src, uint32_t ne0, uint32_t ne1, uint32_t ne2 = 1, bool interleave8 = false) -> GpuTensorRef {
        const uint64_t n_blocks = (static_cast<uint64_t>(ne0) / 32ULL) * ne1 * ne2;
        const auto* blks = reinterpret_cast<const quant::block_q4_0*>(src);
        std::vector<uint8_t>  qs_row(n_blocks * 16ULL);
        std::vector<uint16_t> ds(n_blocks);
        for (uint64_t b = 0; b < n_blocks; ++b) {
            ds[b] = blks[b].d;
            uint8_t nib[32];
            for (int j = 0; j < 16; ++j) {
                nib[j]      = blks[b].qs[j] & 0xFu;
                nib[j + 16] = blks[b].qs[j] >> 4;
            }
            for (int k = 0; k < 16; ++k) {
                qs_row[b * 16ULL + k] = static_cast<uint8_t>(nib[2 * k] | (nib[2 * k + 1] << 4));
            }
        }
        std::vector<uint8_t> qs_final;
        const void* qs_ptr = qs_row.data();
        if (interleave8 && ne0 == 320 && (ne1 % 8u) == 0u) {
            qs_final.resize(qs_row.size());
            const uint64_t n_grps = ne1 / 8u;
            for (uint64_t e = 0; e < ne2; ++e) {
                for (uint64_t g = 0; g < n_grps; ++g) {
                    uint64_t dst_grp = (e * n_grps + g) * (8ULL * 160ULL);
                    for (uint64_t k = 0; k < 5u; ++k) {
                        for (uint64_t r = 0; r < 8u; ++r) {
                            uint64_t src_off = ((e * ne1 + g * 8u + r) * 160ULL) + k * 32ULL;
                            uint64_t dst_off = dst_grp + k * 256ULL + r * 32ULL;
                            std::memcpy(qs_final.data() + dst_off, qs_row.data() + src_off, 32ULL);
                        }
                    }
                }
            }
            qs_ptr = qs_final.data();
        }
        uint64_t va  = rt.vram_arena(gpu).alloc(qs_row.size(), 256);
        uint64_t sva = rt.vram_arena(gpu).alloc(ds.size() * sizeof(uint16_t), 256);
        assert(va != 0 && sva != 0 && "VRAM arena exhausted during MTP upload!");
        assert(rt.upload_to_vram(gpu, va,  qs_ptr,    qs_row.size()));
        assert(rt.upload_to_vram(gpu, sva, ds.data(), ds.size() * sizeof(uint16_t)));
        return GpuTensorRef{va, 0, sva, 0, QwenQuantType::Q4_0, ne0, ne1, ne2};
    };

    auto upload_f32 = [&](size_t gpu, const std::string& name) -> GpuTensorRef {
        const auto& ht = mt.at(name);
        size_t bytes = ht.ne[0] * ht.ne[1] * sizeof(float);
        uint64_t va = rt.vram_arena(gpu).alloc(bytes, 256);
        assert(va != 0);
        assert(rt.upload_to_vram(gpu, va, tptr(ht), bytes));
        return GpuTensorRef{va, 0, 0, 0, QwenQuantType::F32, static_cast<uint32_t>(ht.ne[0]), static_cast<uint32_t>(ht.ne[1]), 1};
    };

    auto upload_q4_full = [&](size_t gpu, const std::string& name) -> GpuTensorRef {
        const auto& ht = mt.at(name);
        assert(ht.type == QwenQuantType::Q4_0);
        return upload_q4(gpu, tptr(ht), static_cast<uint32_t>(ht.ne[0]), static_cast<uint32_t>(ht.ne[1]), static_cast<uint32_t>(ht.ne[2]), false);
    };

    auto upload_q4_hc_up_T = [&](size_t gpu, const std::string& name) -> GpuTensorRef {
        const auto& ht = mt.at(name);
        assert(ht.type == QwenQuantType::Q4_0 && ht.ne[0] == 320 && ht.ne[1] == 10240);
        size_t rb = row_bytes(QwenQuantType::Q4_0, 320);
        std::vector<uint8_t> buf(10240ULL * rb);
        const uint8_t* src = tptr(ht);
        for (uint64_t c = 0; c < 2560; ++c) {
            for (uint64_t s = 0; s < 4; ++s) {
                std::memcpy(buf.data() + (c * 4ULL + s) * rb, src + (s * 2560ULL + c) * rb, rb);
            }
        }
        return upload_q4(gpu, buf.data(), 320, 10240, 1, false);
    };

    auto upload_q4_row_split = [&](size_t gpu, const std::string& name) -> GpuTensorRef {
        const auto& ht = mt.at(name);
        size_t rb = row_bytes(QwenQuantType::Q4_0, ht.ne[0]);
        uint32_t half_r = static_cast<uint32_t>(ht.ne[1] / 2);
        return upload_q4(gpu, tptr(ht) + gpu * half_r * rb, static_cast<uint32_t>(ht.ne[0]), half_r, 1, false);
    };

    auto upload_q4_col_split = [&](size_t gpu, const std::string& name) -> GpuTensorRef {
        const auto& ht = mt.at(name);
        uint32_t half_c = static_cast<uint32_t>(ht.ne[0] / 2);
        size_t full_rb = row_bytes(QwenQuantType::Q4_0, ht.ne[0]);
        size_t half_rb = row_bytes(QwenQuantType::Q4_0, half_c);
        std::vector<uint8_t> buf(ht.ne[1] * half_rb);
        const uint8_t* src = tptr(ht);
        for (uint64_t r = 0; r < ht.ne[1]; ++r) {
            std::memcpy(buf.data() + r * half_rb, src + r * full_rb + gpu * half_rb, half_rb);
        }
        return upload_q4(gpu, buf.data(), half_c, static_cast<uint32_t>(ht.ne[1]), 1, false);
    };

    auto upload_q4_moe_row = [&](size_t gpu, const std::string& name) -> GpuTensorRef {
        const auto& ht = mt.at(name);
        size_t rb = row_bytes(QwenQuantType::Q4_0, ht.ne[0]);
        size_t full_eb = ht.ne[1] * rb;
        size_t half_eb = (ht.ne[1] / 2) * rb;
        std::vector<uint8_t> buf(ht.ne[2] * half_eb);
        const uint8_t* src = tptr(ht);
        for (uint64_t e = 0; e < ht.ne[2]; ++e) {
            std::memcpy(buf.data() + e * half_eb, src + e * full_eb + gpu * half_eb, half_eb);
        }
        return upload_q4(gpu, buf.data(), static_cast<uint32_t>(ht.ne[0]), static_cast<uint32_t>(ht.ne[1] / 2), static_cast<uint32_t>(ht.ne[2]), false);
    };

    auto upload_q4_moe_col = [&](size_t gpu, const std::string& name) -> GpuTensorRef {
        const auto& ht = mt.at(name);
        size_t full_rb = row_bytes(QwenQuantType::Q4_0, ht.ne[0]);
        size_t half_rb = row_bytes(QwenQuantType::Q4_0, ht.ne[0] / 2);
        std::vector<uint8_t> buf(ht.ne[2] * ht.ne[1] * half_rb);
        const uint8_t* src = tptr(ht);
        for (uint64_t e = 0; e < ht.ne[2]; ++e) {
            const uint8_t* esrc = src + e * ht.ne[1] * full_rb;
            uint8_t* edst = buf.data() + e * ht.ne[1] * half_rb;
            for (uint64_t r = 0; r < ht.ne[1]; ++r) {
                std::memcpy(edst + r * half_rb, esrc + r * full_rb + gpu * half_rb, half_rb);
            }
        }
        return upload_q4(gpu, buf.data(), static_cast<uint32_t>(ht.ne[0] / 2), static_cast<uint32_t>(ht.ne[1]), static_cast<uint32_t>(ht.ne[2]), true);
    };

    std::printf("[mtp] Loading Q4_0 MTP draft head (v%u, %llu tensors) sharded TP=2...\n",
                ver, static_cast<unsigned long long>(n_tensors));
    const std::string p = "blk.48.";
    for (size_t g = 0; g < 2; ++g) {
        auto& M = mtp_layers_[g];
        M.enorm            = upload_f32(g, p + "nextn.enorm.weight");
        M.hnorm            = upload_f32(g, p + "nextn.hnorm.weight");
        M.eh_proj          = upload_q4_full(g, p + "nextn.eh_proj.weight");

        M.hc_attn_norm     = upload_f32(g, p + "hc_attn_norm.weight");
        M.hc_attn_down_inj = upload_q4_full(g, p + "hc_attn_down_inject.weight");
        M.hc_attn_up       = upload_q4_hc_up_T(g, p + "hc_attn_up.weight");

        {
            const auto& tq = mt.at(p + "attn_q.weight");
            const auto& tk = mt.at(p + "attn_k.weight");
            const auto& tv = mt.at(p + "attn_v.weight");
            size_t rb = row_bytes(QwenQuantType::Q4_0, 2560);
            std::vector<uint8_t> qkv_buf(6656ULL * rb);
            std::memcpy(qkv_buf.data() + 0ULL * rb,    tptr(tq) + g * 6144ULL * rb, 6144ULL * rb);
            std::memcpy(qkv_buf.data() + 6144ULL * rb, tptr(tk) + g * 256ULL * rb,   256ULL * rb);
            std::memcpy(qkv_buf.data() + 6400ULL * rb, tptr(tv) + g * 256ULL * rb,   256ULL * rb);
            M.attn_qkv = upload_q4(g, qkv_buf.data(), 2560, 6656, 1, false);
        }
        M.attn_q_norm      = upload_f32(g, p + "attn_q_norm.weight");
        M.attn_k_norm      = upload_f32(g, p + "attn_k_norm.weight");
        M.attn_output      = upload_q4_col_split(g, p + "attn_output.weight");

        M.hc_ffn_norm      = upload_f32(g, p + "hc_ffn_norm.weight");
        M.hc_ffn_down_inj  = upload_q4_full(g, p + "hc_ffn_down_inject.weight");
        M.hc_ffn_up        = upload_q4_hc_up_T(g, p + "hc_ffn_up.weight");

        {
            const auto& tr = mt.at(p + "ffn_gate_inp.weight");
            const auto& ts = mt.at(p + "ffn_gate_inp_shexp.weight");
            const float* pr = reinterpret_cast<const float*>(tptr(tr));
            const float* ps = reinterpret_cast<const float*>(tptr(ts));
            std::vector<uint16_t> h16(513ULL * 2560ULL);
            for (size_t i = 0; i < 512ULL * 2560ULL; ++i) h16[i] = f32_to_fp16(pr[i]);
            for (size_t i = 0; i < 2560ULL; ++i) h16[512ULL * 2560ULL + i] = f32_to_fp16(ps[i]);
            uint64_t va = rt.vram_arena(g).alloc(h16.size() * sizeof(uint16_t), 256);
            assert(va != 0);
            assert(rt.upload_to_vram(g, va, h16.data(), h16.size() * sizeof(uint16_t)));
            M.ffn_gate_inp = GpuTensorRef{va, 0, 0, 0, QwenQuantType::F16, 2560, 513, 1};
        }
        M.ffn_gate_shexp   = upload_q4_row_split(g, p + "ffn_gate_shexp.weight");
        M.ffn_up_shexp     = upload_q4_row_split(g, p + "ffn_up_shexp.weight");
        M.ffn_down_shexp   = upload_q4_col_split(g, p + "ffn_down_shexp.weight");
        M.ffn_gate_exps    = upload_q4_moe_row(g, p + "ffn_gate_exps.weight");
        M.ffn_up_exps      = upload_q4_moe_row(g, p + "ffn_up_exps.weight");
        M.ffn_down_exps    = upload_q4_moe_col(g, p + "ffn_down_exps.weight");

        M.hc_head_norm     = upload_f32(g, p + "nextn.hc_head_norm.weight");
        M.hc_head_down     = upload_q4_full(g, p + "nextn.hc_head_down.weight");
        M.hc_head_up       = upload_q4_hc_up_T(g, p + "nextn.hc_head_up.weight");

        const auto& S = states_[g];
        MtpStepDesc md{};
        md.enorm = M.enorm.va; md.hnorm = M.hnorm.va;
        md.eh_proj_qs = M.eh_proj.va; md.eh_proj_ds = M.eh_proj.scale_va;
        md.hc_attn_norm = M.hc_attn_norm.va;
        md.hc_attn_di_qs = M.hc_attn_down_inj.va; md.hc_attn_di_ds = M.hc_attn_down_inj.scale_va;
        md.hc_attn_up_qs = M.hc_attn_up.va; md.hc_attn_up_ds = M.hc_attn_up.scale_va;
        md.attn_qkv_qs = M.attn_qkv.va; md.attn_qkv_ds = M.attn_qkv.scale_va;
        md.attn_q_norm = M.attn_q_norm.va; md.attn_k_norm = M.attn_k_norm.va;
        md.attn_out_qs = M.attn_output.va; md.attn_out_ds = M.attn_output.scale_va;
        md.hc_ffn_norm = M.hc_ffn_norm.va;
        md.hc_ffn_di_qs = M.hc_ffn_down_inj.va; md.hc_ffn_di_ds = M.hc_ffn_down_inj.scale_va;
        md.hc_ffn_up_qs = M.hc_ffn_up.va; md.hc_ffn_up_ds = M.hc_ffn_up.scale_va;
        md.router_f16 = M.ffn_gate_inp.va;
        md.sh_gate_qs = M.ffn_gate_shexp.va; md.sh_gate_ds = M.ffn_gate_shexp.scale_va;
        md.sh_up_qs = M.ffn_up_shexp.va; md.sh_up_ds = M.ffn_up_shexp.scale_va;
        md.sh_down_qs = M.ffn_down_shexp.va; md.sh_down_ds = M.ffn_down_shexp.scale_va;
        md.exps_gate_qs = M.ffn_gate_exps.va; md.exps_gate_ds = M.ffn_gate_exps.scale_va;
        md.exps_up_qs = M.ffn_up_exps.va; md.exps_up_ds = M.ffn_up_exps.scale_va;
        md.exps_down_qs = M.ffn_down_exps.va; md.exps_down_ds = M.ffn_down_exps.scale_va;
        md.hc_head_norm = M.hc_head_norm.va;
        md.hc_head_down_qs = M.hc_head_down.va; md.hc_head_down_ds = M.hc_head_down.scale_va;
        md.hc_head_up_qs = M.hc_head_up.va; md.hc_head_up_ds = M.hc_head_up.scale_va;
        md.eh_cat_q8 = S.mtp_eh_cat_q8; md.eh_cat_d = S.mtp_eh_cat_d;
        md.mtp_res_hc = S.mtp_res_hc_va;
        md.xn = S.xn_va; md.xn_q8 = S.xn_q8_va; md.xn_d = S.xn_d_va;
        md.hc_lo = S.hc_lo_va; md.hc_inject = S.hc_inject_va; md.hc_bar = S.hc_bar_va;
        md.mixed = S.mixed_va; md.mixed_f16 = S.mixed_f16_va;
        md.mixed_q8 = S.mixed_q8_va; md.mixed_d = S.mixed_d_va; md.mixed_sum8 = S.mixed_sum8_va;
        md.branch = S.branch_va;
        md.q_full = S.q_full_va;
        md.kv_k = S.mtp_kv_k_va; md.kv_v = S.mtp_kv_v_va;
        md.kv_page_tbl = S.kv_page_tbl_va; md.qsa_splitk = S.qsa_splitk_va;
        md.attn_out = S.attn_out_va; md.attn_out_q8 = S.attn_out_q8_va; md.attn_out_d = S.attn_out_d_va;
        md.router_logits = S.router_logits_va;
        md.expert_ids = S.expert_ids_va; md.expert_wts = S.expert_wts_va;
        md.sh_gate = S.sh_gate_va + 128ULL;
        md.moe_inter = S.moe_inter_va; md.moe_inter_q8 = S.moe_inter_q8_va; md.moe_inter_d = S.moe_inter_d_va;
        md.sh_inter = S.sh_inter_va; md.sh_inter_q8 = S.sh_inter_q8_va; md.sh_inter_d = S.sh_inter_d_va;
        md.ar_payload = rt.mailbox_payload_gpu_va();
        md.ar_flags   = rt.mailbox_flags_gpu_va();
        md.rms_eps    = hp_.rms_eps;
        md.rope_theta = hp_.rope_theta;
        M.desc_va = rt.vram_arena(g).alloc(sizeof(MtpStepDesc), 256);
        assert(M.desc_va != 0);
        assert(rt.upload_to_vram(g, M.desc_va, &md, sizeof(MtpStepDesc)));
    }

    munmap(base, st.st_size);
    close(fd);
    has_mtp_ = true;
    std::printf("[mtp] MTP TP=2 upload complete! GPU0=%.2f / %.2f GiB | GPU1=%.2f / %.2f GiB\n",
                rt.vram_arena(0).used() / (1024.0 * 1024.0 * 1024.0),
                rt.vram_arena(0).capacity() / (1024.0 * 1024.0 * 1024.0),
                rt.vram_arena(1).used() / (1024.0 * 1024.0 * 1024.0),
                rt.vram_arena(1).capacity() / (1024.0 * 1024.0 * 1024.0));
    return true;
}

} // namespace mi50
