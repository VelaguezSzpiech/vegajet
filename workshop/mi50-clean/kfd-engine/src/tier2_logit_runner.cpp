#include "gguf_sharder.hpp"
#include "kfd_runtime.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace mi50;

namespace {

float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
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
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Dequantize a contiguous 2D slice [rows x cols] from a real GGUF tensor (F32, F16, or Q8_0)
bool dequant_gguf_slice(const GgufFile& gf, const GgufTensorInfo& t,
                        uint32_t rows, uint32_t cols, std::vector<float>& out) {
    const uint8_t* raw = gf.tensor_data(t);
    if (!raw) return false;
    const uint64_t ne0 = t.ne[0]; // columns (innermost dim in GGML)
    const uint64_t ne1 = t.ne[1]; // rows
    if (cols > ne0 || rows > ne1) return false;

    out.assign(static_cast<size_t>(rows) * cols, 0.0f);
    if (t.type == GgmlType::F32) {
        const auto* f = reinterpret_cast<const float*>(raw);
        for (uint32_t r = 0; r < rows; ++r) {
            std::memcpy(&out[static_cast<size_t>(r) * cols], f + static_cast<size_t>(r) * ne0, cols * sizeof(float));
        }
        return true;
    }
    if (t.type == GgmlType::F16) {
        const auto* h = reinterpret_cast<const uint16_t*>(raw);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < cols; ++c) {
                out[static_cast<size_t>(r) * cols + c] = fp16_to_fp32(h[static_cast<size_t>(r) * ne0 + c]);
            }
        }
        return true;
    }
    if (t.type == GgmlType::Q8_0) {
        // GGML Q8_0 block: 2-byte fp16 scale d + 32 int8 qs = 34 bytes per 32 elements
        if (ne0 % 32 != 0) return false;
        const size_t blks_per_row = static_cast<size_t>(ne0 / 32);
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t* row_ptr = raw + static_cast<size_t>(r) * blks_per_row * 34ULL;
            for (uint32_t c = 0; c < cols; ++c) {
                const size_t blk = c / 32;
                const size_t off = c % 32;
                const uint8_t* bp = row_ptr + blk * 34ULL;
                uint16_t d16;
                std::memcpy(&d16, bp, 2);
                float d = fp16_to_fp32(d16);
                int8_t q = static_cast<int8_t>(bp[2 + off]);
                out[static_cast<size_t>(r) * cols + c] = d * static_cast<float>(q);
            }
        }
        return true;
    }
    return false;
}

void quantize_x_int8_b32(const std::vector<float>& x, uint32_t num_kblocks,
                         std::vector<uint32_t>& x_words, std::vector<float>& x_scales) {
    x_words.assign(static_cast<size_t>(num_kblocks) * 8ULL, 0u);
    x_scales.assign(num_kblocks, 0.0f);
    for (uint32_t kb = 0; kb < num_kblocks; ++kb) {
        const float* xb = x.data() + kb * kMicroBlockK;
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
}

void write_f32_bin(const std::string& path, const std::vector<float>& v) {
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
}

} // namespace

int main(int argc, char** argv) {
    std::string gguf_path  = "$AI_MODELS/castagna-qwen38-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf";
    std::string hsaco_path = "build/mi50_megakernel.hsaco";
    std::string ref_out    = "benchmarks/ref_logits.bin";
    std::string cand_out   = "benchmarks/tier2_logits.bin";
    std::string tensor_arg = "";
    bool dry_gguf = false;
    uint32_t max_rows = 2048;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gguf" && i + 1 < argc) gguf_path = argv[++i];
        else if (a == "--hsaco" && i + 1 < argc) hsaco_path = argv[++i];
        else if (a == "--tensor" && i + 1 < argc) tensor_arg = argv[++i];
        else if (a == "--ref-out" && i + 1 < argc) ref_out = argv[++i];
        else if (a == "--cand-out" && i + 1 < argc) cand_out = argv[++i];
        else if (a == "--max-rows" && i + 1 < argc) max_rows = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--dry-gguf") dry_gguf = true;
    }

    GgufFile gf;
    if (!gf.open(gguf_path)) {
        std::fprintf(stderr, "FATAL: Failed to mmap GGUF: %s\n", gguf_path.c_str());
        return 1;
    }

    // Pick requested tensor, or auto-select first large 2D Q8_0 / F16 / F32 projection (e.g. output.weight / blk.0.*)
    const GgufTensorInfo* chosen = nullptr;
    if (!tensor_arg.empty() && gf.tensor_index.count(tensor_arg)) {
        chosen = &gf.tensors[gf.tensor_index[tensor_arg]];
    } else {
        for (const char* pref : {"output.weight", "token_embd.weight"}) {
            if (gf.tensor_index.count(pref)) {
                const auto& cand = gf.tensors[gf.tensor_index[pref]];
                if (cand.type == GgmlType::Q8_0 || cand.type == GgmlType::F16 || cand.type == GgmlType::F32) {
                    chosen = &cand;
                    break;
                }
            }
        }
        if (!chosen) {
            for (const auto& t : gf.tensors) {
                if (t.n_dims == 2 && t.ne[0] >= 512 && t.ne[1] >= 512 &&
                    (t.type == GgmlType::Q8_0 || t.type == GgmlType::F16 || t.type == GgmlType::F32)) {
                    chosen = &t;
                    break;
                }
            }
        }
    }
    if (!chosen) {
        std::fprintf(stderr, "FATAL: No suitable 2D F32/F16/Q8_0 projection tensor found in %s\n", gguf_path.c_str());
        return 1;
    }

    const uint32_t cols = static_cast<uint32_t>(chosen->ne[0]);
    const uint32_t rows = std::min<uint32_t>(static_cast<uint32_t>(chosen->ne[1]), max_rows);
    std::printf("GGUF: %s | tensor=%s type=%u shape=[%u, %u] (slice rows=%u, cols=%u)\n",
                gguf_path.c_str(), chosen->name.c_str(), static_cast<uint32_t>(chosen->type),
                static_cast<uint32_t>(chosen->ne[1]), static_cast<uint32_t>(chosen->ne[0]), rows, cols);

    std::vector<float> W;
    if (!dequant_gguf_slice(gf, *chosen, rows, cols, W)) {
        std::fprintf(stderr, "FATAL: dequant_gguf_slice failed for %s\n", chosen->name.c_str());
        return 1;
    }

    // Deterministic normalized input hidden state vector x
    std::vector<float> X(cols);
    for (uint32_t c = 0; c < cols; ++c) {
        X[c] = std::sin(static_cast<float>(c + 1) * 0.0173f) * 0.5f;
    }

    // Exact FP32 reference logits = W * X
    std::vector<float> ref_logits(rows, 0.0f);
    for (uint32_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        const float* wr = &W[static_cast<size_t>(r) * cols];
        for (uint32_t c = 0; c < cols; ++c) acc += static_cast<double>(wr[c]) * X[c];
        ref_logits[r] = static_cast<float>(acc);
    }

    if (dry_gguf) {
        // CPU-only check of TP=2 & TP=3 shard packing of the real GGUF tensor
        for (uint32_t sim_n : {2u, 3u}) {
            std::vector<float> tp_sum(rows, 0.0f);
            for (uint32_t r = 0; r < sim_n; ++r) {
                std::vector<float> sW;
                uint32_t ro, rp, co, cp;
                shard_fp32_matrix(W.data(), rows, cols, ShardAxis::kColSplit, r, sim_n, sW, ro, rp, co, cp);
                auto packed = pack_int8_b32(sW.data(), ro, rp, co, cp);
                std::vector<float> sX(cp, 0.0f);
                for (uint32_t c = 0; c < co; ++c) sX[c] = X[r * cp + c];
                std::vector<float> part(rows, 0.0f);
                cpu_gemv_int8_b32(packed, sX.data(), part.data());
                for (uint32_t i = 0; i < rows; ++i) tp_sum[i] += part[i];
            }
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (uint32_t i = 0; i < rows; ++i) {
                dot += static_cast<double>(ref_logits[i]) * tp_sum[i];
                na  += static_cast<double>(ref_logits[i]) * ref_logits[i];
                nb  += static_cast<double>(tp_sum[i]) * tp_sum[i];
            }
            std::printf("[DRY-GGUF PASS] Real GGUF tensor %s sharded TP=%u: cos_sim=%.7f\n",
                        chosen->name.c_str(), sim_n, dot / (std::sqrt(na) * std::sqrt(nb)));
        }
        return 0;
    }

    // Live on-GPU bare-metal /dev/kfd AQL TP=N execution
    KfdRuntime rt;
    if (!rt.init(2.0, 256)) return 1;
    const size_t N = rt.num_gpus();
    for (size_t r = 0; r < N; ++r) {
        if (!rt.load_hsaco(r, hsaco_path)) return 1;
    }

    std::vector<PackedInt8Shard> shards(N);
    std::vector<uint64_t> d_ww(N), d_ws(N), d_xw(N), d_xs(N), d_y(N);
    for (size_t r = 0; r < N; ++r) {
        std::vector<float> sW;
        uint32_t ro, rp, co, cp;
        shard_fp32_matrix(W.data(), rows, cols, ShardAxis::kColSplit,
                          static_cast<uint32_t>(r), static_cast<uint32_t>(N),
                          sW, ro, rp, co, cp);
        shards[r] = pack_int8_b32(sW.data(), ro, rp, co, cp);

        std::vector<float> sX(cp, 0.0f);
        for (uint32_t c = 0; c < co; ++c) sX[c] = X[static_cast<uint32_t>(r) * cp + c];
        std::vector<uint32_t> xw;
        std::vector<float> xs;
        quantize_x_int8_b32(sX, shards[r].num_kblocks, xw, xs);

        d_ww[r] = rt.vram_arena(r).alloc(shards[r].q_words.size() * sizeof(uint32_t));
        d_ws[r] = rt.vram_arena(r).alloc(shards[r].scales.size() * sizeof(float));
        d_xw[r] = rt.vram_arena(r).alloc(xw.size() * sizeof(uint32_t));
        d_xs[r] = rt.vram_arena(r).alloc(xs.size() * sizeof(float));
        d_y[r]  = rt.vram_arena(r).alloc(rows * sizeof(float));

        assert(rt.upload_to_vram(r, d_ww[r], shards[r].q_words.data(), shards[r].q_words.size() * sizeof(uint32_t)));
        assert(rt.upload_to_vram(r, d_ws[r], shards[r].scales.data(),  shards[r].scales.size() * sizeof(float)));
        assert(rt.upload_to_vram(r, d_xw[r], xw.data(),                xw.size() * sizeof(uint32_t)));
        assert(rt.upload_to_vram(r, d_xs[r], xs.data(),                xs.size() * sizeof(float)));
    }

    std::memset(rt.mailbox_host(), 0, sizeof(AllReduceMailbox));
    const std::string kname = (N == 3) ? "decode_gemv_dp4a_persistent_tp3" : "decode_gemv_dp4a_persistent_tp2";
    struct DecodeKA {
        uint64_t ww, ws, xw, xs, y, mbox;
        uint32_t rows, nk, rank, epoch, do_ar;
    };
    for (size_t r = 0; r < N; ++r) {
        DecodeKA ka{d_ww[r], d_ws[r], d_xw[r], d_xs[r], d_y[r], rt.mailbox_gpu_va(),
                    rows, shards[r].num_kblocks, static_cast<uint32_t>(r), 1u, (N >= 2 ? 1u : 0u)};
        assert(rt.dispatch_async(r, *rt.get_kernel(r, kname), 256, 1, 1, 256, 1, 1, &ka, sizeof(ka)));
    }
    for (size_t r = 0; r < N; ++r) assert(rt.wait_idle(r));

    std::vector<float> tier2_logits(rows, 0.0f);
    assert(rt.download_from_vram(0, tier2_logits.data(), d_y[0], rows * sizeof(float)));

    write_f32_bin(ref_out, ref_logits);
    write_f32_bin(cand_out, tier2_logits);
    std::printf("Wrote %u float32 logits -> ref=%s cand=%s\n", rows, ref_out.c_str(), cand_out.c_str());
    return 0;
}
