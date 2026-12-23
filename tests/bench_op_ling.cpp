// SPDX-License-Identifier: AGPL-3.0-only
// Fast (<5s) standalone single-GPU microbenchmark for Ling-3.2-Air (bailingmoe3) kernels.
// Usage: bench_op_ling [--hsaco-dir DIR] [--case all|kq_gu|kq_gu_q8|kq_down|router|kda] [--iters 100]
#include "core/kfd_device.hpp"
#include "ops/kernels/vj_ling_abi.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {
using vegajet::kfd::Device;
using vegajet::kfd::LoadedKernel;
using Clock = std::chrono::steady_clock;

float fp16_to_f32(uint16_t h) {
    uint32_t s = (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t f = 0;
    if (e == 0) f = s;
    else if (e == 31) f = s | 0x7f800000u | (m << 13);
    else f = s | ((e + 112u) << 23) | (m << 13);
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

// Reference Q4_K dot product for 1 row (n_blocks * 256 elements) against int8 xq + fp32 xd[n_blocks*8].
float ref_dot_q4k(const uint8_t* row, uint32_t k, const int8_t* xq, const float* xd) {
    float acc = 0.0f;
    const uint32_t nb = k / 256u;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row + b * 144u;
        uint16_t d_h, dmin_h;
        std::memcpy(&d_h, blk + 0, 2);
        std::memcpy(&dmin_h, blk + 2, 2);
        const float d = fp16_to_f32(d_h);
        const float dmin = fp16_to_f32(dmin_h);
        const uint8_t* sc = blk + 4;
        const uint8_t* qs = blk + 16;
        for (uint32_t j = 0; j < 8u; ++j) {
            uint8_t s_j, m_j;
            if (j < 4u) {
                s_j = sc[j] & 63u;
                m_j = sc[j + 4u] & 63u;
            } else {
                s_j = (sc[j + 4u] & 0x0fu) | ((sc[j - 4u] >> 6) << 4);
                m_j = (sc[j + 4u] >> 4) | ((sc[j] >> 6) << 4);
            }
            int32_t sum_q = 0, sum_x = 0;
            const uint32_t pair = j >> 1;
            const uint32_t shift = (j & 1u) ? 4u : 0u;
            const uint8_t* qptr = qs + pair * 32u;
            const int8_t* xp = xq + b * 256u + j * 32u;
            for (uint32_t l = 0; l < 32u; ++l) {
                int32_t q = (qptr[l] >> shift) & 0x0fu;
                int32_t x = xp[l];
                sum_q += q * x;
                sum_x += x;
            }
            acc += xd[b * 8u + j] * (d * float(s_j) * float(sum_q) - dmin * float(m_j) * float(sum_x));
        }
    }
    return acc;
}

void fill_q4k_weights(std::vector<uint8_t>& buf, uint32_t seed) {
    const size_t nblk = buf.size() / 144u;
    uint32_t st = seed;
    auto rnd = [&]() { st = st * 1664525u + 1013904223u; return st; };
    for (size_t b = 0; b < nblk; ++b) {
        uint8_t* p = buf.data() + b * 144u;
        uint16_t d = 0x2400u;    // ~0.015625
        uint16_t dmin = 0x2000u; // ~0.0078125
        std::memcpy(p + 0, &d, 2);
        std::memcpy(p + 2, &dmin, 2);
        for (int i = 4; i < 16; ++i) p[i] = uint8_t((rnd() >> 24) & 0x1fu);
        for (int i = 16; i < 144; ++i) p[i] = uint8_t(rnd() >> 24);
    }
}

bool upload(Device& dev, uint64_t va, const void* p, size_t n) {
    return dev.upload_to_vram(0, va, p, n);
}
bool download(Device& dev, void* p, uint64_t va, size_t n) {
    return dev.download_from_vram(0, p, va, n);
}

double bench_kernel(Device& dev, const LoadedKernel& k, uint32_t gx, uint32_t gy, uint32_t wx,
                    const void* args, size_t arg_bytes, int iters) {
    for (int i = 0; i < 5; ++i) {
        if (!dev.enqueue_kernel(0, k, gx, gy, 1, wx, 1, 1, args, arg_bytes) || !dev.submit_batch(0) || !dev.wait_idle(0))
            return -1.0;
    }
    const auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i) {
        if (!dev.enqueue_kernel(0, k, gx, gy, 1, wx, 1, 1, args, arg_bytes))
            return -1.0;
    }
    if (!dev.submit_batch(0) || !dev.wait_idle(0)) return -1.0;
    const double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / double(iters);
    return us;
}

void run_kq_gu(Device& dev, const std::string& hsaco_dir, int iters, bool fused_q8) {
    std::string err;
    const std::string path = hsaco_dir + "/vj_ling_kq_moe.hsaco";
    if (!dev.load_hsaco(0, path, &err)) { std::fprintf(stderr, "load %s failed: %s\n", path.c_str(), err.c_str()); return; }
    const char* sym = fused_q8 ? "vj_ling_kq_gu_q8_1212" : "vj_ling_kq_gu_1212";
    const LoadedKernel* kp = dev.get_kernel(0, sym);
    if (!kp) { std::fprintf(stderr, "kernel %s not found\n", sym); return; }
    const LoadedKernel& k = *kp;

    constexpr uint32_t K = 2560, ROWS = 256, NSLOTS = 8, NEXPERTS = 16;
    constexpr uint32_t ROW_B = (K / 256u) * 144u; // 1440 B
    const uint64_t exp_stride = uint64_t(ROWS) * ROW_B;

    std::vector<uint8_t> wg(size_t(NEXPERTS) * exp_stride), wu(size_t(NEXPERTS) * exp_stride);
    fill_q4k_weights(wg, 101);
    fill_q4k_weights(wu, 202);
    std::vector<int32_t> ids(NSLOTS);
    for (uint32_t s = 0; s < NSLOTS; ++s) ids[s] = int32_t((s * 2 + 1) % NEXPERTS);
    std::vector<int8_t> xq(K);
    std::vector<float> xd(K / 32u);
    for (uint32_t i = 0; i < K; ++i) xq[i] = int8_t((int(i * 17) % 121) - 60);
    for (uint32_t i = 0; i < K / 32u; ++i) xd[i] = 0.01f * float((i % 7) + 1);

    auto& a = dev.vram_arena(0);
    a.reset();
    const uint64_t g_va = a.alloc(wg.size()), u_va = a.alloc(wu.size());
    const uint64_t ids_va = a.alloc(ids.size() * 4), xq_va = a.alloc(xq.size()), xd_va = a.alloc(xd.size() * 4);
    upload(dev, g_va, wg.data(), wg.size());
    upload(dev, u_va, wu.data(), wu.size());
    upload(dev, ids_va, ids.data(), ids.size() * 4);
    upload(dev, xq_va, xq.data(), xq.size());
    upload(dev, xd_va, xd.data(), xd.size() * 4);

    // CPU reference
    std::vector<float> ref(NSLOTS * ROWS);
    for (uint32_t s = 0; s < NSLOTS; ++s) {
        const uint8_t* gp = wg.data() + size_t(ids[s]) * exp_stride;
        const uint8_t* up = wu.data() + size_t(ids[s]) * exp_stride;
        for (uint32_t r = 0; r < ROWS; ++r) {
            float gv = ref_dot_q4k(gp + r * ROW_B, K, xq.data(), xd.data());
            float uv = ref_dot_q4k(up + r * ROW_B, K, xq.data(), xd.data());
            ref[s * ROWS + r] = (gv / (1.0f + std::exp(-gv))) * uv;
        }
    }

    const double bytes = double(NSLOTS) * 2.0 * double(ROWS) * double(ROW_B);
    if (!fused_q8) {
        const uint64_t mid_va = a.alloc(NSLOTS * ROWS * 4);
        vjling::VjLingKqGuArgs args{};
        args.gate = reinterpret_cast<const void*>(g_va);
        args.up = reinterpret_cast<const void*>(u_va);
        args.ids = reinterpret_cast<const int32_t*>(ids_va);
        args.xq = reinterpret_cast<const int8_t*>(xq_va);
        args.xd = reinterpret_cast<const float*>(xd_va);
        args.mid = reinterpret_cast<float*>(mid_va);
        args.k = K; args.rows = ROWS; args.gate_row_bytes = ROW_B; args.up_row_bytes = ROW_B;
        args.gate_expert_stride = exp_stride; args.up_expert_stride = exp_stride;
        args.clamp = 0.0f; args.nslots = NSLOTS; args.gate_row0 = 0; args.up_row0 = 0; args.mid_stride = ROWS;
        const uint32_t gx = (ROWS / 8u) * 64u;
        const double us = bench_kernel(dev, k, gx, NSLOTS, 64, &args, sizeof(args), iters);
        std::vector<float> got(NSLOTS * ROWS);
        download(dev, got.data(), mid_va, got.size() * 4);
        float max_err = 0.0f;
        for (size_t i = 0; i < got.size(); ++i) max_err = std::max(max_err, std::abs(got[i] - ref[i]));
        std::printf("[bench_op_ling] %-28s us=%7.2f  BW=%6.1f GB/s  max_abs_err=%.3e  (%.2f MB)\n",
                    sym, us, (bytes / (us * 1e-6)) / 1e9, max_err, bytes / 1e6);
    } else {
        const uint64_t q8_va = a.alloc(NSLOTS * ROWS), d_va = a.alloc(NSLOTS * (ROWS / 32u) * 4);
        vjling::VjLingKqGuQ8Args args{};
        args.gate = reinterpret_cast<const void*>(g_va);
        args.up = reinterpret_cast<const void*>(u_va);
        args.ids = reinterpret_cast<const int32_t*>(ids_va);
        args.xq = reinterpret_cast<const int8_t*>(xq_va);
        args.xd = reinterpret_cast<const float*>(xd_va);
        args.out_q8 = reinterpret_cast<int8_t*>(q8_va);
        args.out_d = reinterpret_cast<float*>(d_va);
        args.k = K; args.rows = ROWS; args.gate_row_bytes = ROW_B; args.up_row_bytes = ROW_B;
        args.gate_expert_stride = exp_stride; args.up_expert_stride = exp_stride;
        args.clamp = 0.0f; args.nslots = NSLOTS; args.gate_row0 = 0; args.up_row0 = 0;
        args.q8_stride = ROWS; args.d_stride = ROWS / 32u;
        const uint32_t gx = (ROWS / 32u) * 256u;
        const double us = bench_kernel(dev, k, gx, NSLOTS, 256, &args, sizeof(args), iters);
        std::vector<int8_t> got_q(NSLOTS * ROWS);
        std::vector<float> got_d(NSLOTS * (ROWS / 32u));
        download(dev, got_q.data(), q8_va, got_q.size());
        download(dev, got_d.data(), d_va, got_d.size() * 4);
        float max_err = 0.0f;
        for (uint32_t s = 0; s < NSLOTS; ++s) {
            for (uint32_t r = 0; r < ROWS; ++r) {
                float dq = float(got_q[s * ROWS + r]) * got_d[s * (ROWS / 32u) + (r / 32u)];
                max_err = std::max(max_err, std::abs(dq - ref[s * ROWS + r]));
            }
        }
        std::printf("[bench_op_ling] %-28s us=%7.2f  BW=%6.1f GB/s  deq_max_err=%.3e  (%.2f MB)\n",
                    sym, us, (bytes / (us * 1e-6)) / 1e9, max_err, bytes / 1e6);
    }
}

void run_kq_down(Device& dev, const std::string& hsaco_dir, int iters) {
    std::string err;
    const std::string path = hsaco_dir + "/vj_ling_kq_moe.hsaco";
    if (!dev.load_hsaco(0, path, &err)) { std::fprintf(stderr, "load %s failed: %s\n", path.c_str(), err.c_str()); return; }
    const char* sym = "vj_ling_kq_down_12";
    const LoadedKernel* kp = dev.get_kernel(0, sym);
    if (!kp) { std::fprintf(stderr, "kernel %s not found\n", sym); return; }
    const LoadedKernel& k = *kp;

    constexpr uint32_t D = 2560, K = 256, NSLOTS = 8, NEXPERTS = 16;
    constexpr uint32_t ROW_B = (K / 256u) * 144u; // 144 B (K=256 slice!)
    const uint64_t exp_stride = uint64_t(D) * ROW_B;

    std::vector<uint8_t> wd(size_t(NEXPERTS) * exp_stride);
    fill_q4k_weights(wd, 303);
    std::vector<int32_t> ids(NSLOTS);
    for (uint32_t s = 0; s < NSLOTS; ++s) ids[s] = int32_t((s * 2) % NEXPERTS);
    std::vector<int8_t> mq(NSLOTS * K);
    std::vector<float> md(NSLOTS * (K / 32u));
    for (size_t i = 0; i < mq.size(); ++i) mq[i] = int8_t((int(i * 13) % 121) - 60);
    for (size_t i = 0; i < md.size(); ++i) md[i] = 0.015f * float((i % 5) + 1);

    auto& a = dev.vram_arena(0);
    a.reset();
    const uint64_t w_va = a.alloc(wd.size()), ids_va = a.alloc(ids.size() * 4);
    const uint64_t mq_va = a.alloc(mq.size()), md_va = a.alloc(md.size() * 4), out_va = a.alloc(NSLOTS * D * 4);
    upload(dev, w_va, wd.data(), wd.size());
    upload(dev, ids_va, ids.data(), ids.size() * 4);
    upload(dev, mq_va, mq.data(), mq.size());
    upload(dev, md_va, md.data(), md.size() * 4);

    vjling::VjLingKqDownArgs args{};
    args.w = reinterpret_cast<const void*>(w_va);
    args.ids = reinterpret_cast<const int32_t*>(ids_va);
    args.mid_q8 = reinterpret_cast<const int8_t*>(mq_va);
    args.mid_d = reinterpret_cast<const float*>(md_va);
    args.out = reinterpret_cast<float*>(out_va);
    args.d_model = D; args.k = K; args.row_bytes_full = ROW_B; args.k_off_bytes = 0;
    args.expert_stride = exp_stride; args.nslots = NSLOTS; args.mid_stride = K; args.mid_d_stride = K / 32u;

    const uint32_t gx = (D / 32u) * 256u;
    const double us = bench_kernel(dev, k, gx, NSLOTS, 256, &args, sizeof(args), iters);
    std::vector<float> got(NSLOTS * D);
    download(dev, got.data(), out_va, got.size() * 4);
    float max_err = 0.0f;
    for (uint32_t s = 0; s < NSLOTS; ++s) {
        const uint8_t* wp = wd.data() + size_t(ids[s]) * exp_stride;
        for (uint32_t r = 0; r < D; ++r) {
            float ref = ref_dot_q4k(wp + r * ROW_B, K, mq.data() + s * K, md.data() + s * (K / 32u));
            max_err = std::max(max_err, std::abs(got[s * D + r] - ref));
        }
    }
    const double bytes = double(NSLOTS) * double(D) * double(ROW_B);
    std::printf("[bench_op_ling] %-28s us=%7.2f  BW=%6.1f GB/s  max_abs_err=%.3e  (%.2f MB)\n",
                sym, us, (bytes / (us * 1e-6)) / 1e9, max_err, bytes / 1e6);
}

void run_router(Device& dev, const std::string& hsaco_dir, int iters) {
    std::string err;
    const std::string path = hsaco_dir + "/vj_vm_group_router.hsaco";
    if (!dev.load_hsaco(0, path, &err)) { std::fprintf(stderr, "load %s failed: %s\n", path.c_str(), err.c_str()); return; }
    const char* sym = "vj_ling_group_router_top8_kernel";
    const LoadedKernel* kp = dev.get_kernel(0, sym);
    if (!kp) { std::fprintf(stderr, "kernel %s not found\n", sym); return; }
    const LoadedKernel& k = *kp;

    constexpr uint32_t E = 512;
    std::vector<float> logits(E), bias(E);
    for (uint32_t i = 0; i < E; ++i) {
        logits[i] = std::sin(float(i) * 0.37f) * 3.0f;
        bias[i] = std::cos(float(i) * 0.19f) * 0.25f;
    }
    auto& a = dev.vram_arena(0);
    a.reset();
    const uint64_t l_va = a.alloc(E * 4), b_va = a.alloc(E * 4), id_va = a.alloc(8 * 4), w_va = a.alloc(8 * 4);
    upload(dev, l_va, logits.data(), E * 4);
    upload(dev, b_va, bias.data(), E * 4);

    vjling::RouterArgs args{};
    args.logits = reinterpret_cast<const float*>(l_va);
    args.bias = reinterpret_cast<const float*>(b_va);
    args.ids = reinterpret_cast<int32_t*>(id_va);
    args.weights = reinterpret_cast<float*>(w_va);
    args.logit_stride = E; args.norm_w = 1; args.w_scale = 2.5f;

    const double us = bench_kernel(dev, k, 512, 1, 512, &args, sizeof(args), iters);
    std::vector<int32_t> ids(8);
    std::vector<float> wts(8);
    download(dev, ids.data(), id_va, 8 * 4);
    download(dev, wts.data(), w_va, 8 * 4);
    std::printf("[bench_op_ling] %-28s us=%7.2f  top0=%d(%.4f) top1=%d(%.4f)\n",
                sym, us, ids[0], wts[0], ids[1], wts[1]);
}

void run_kda(Device& dev, const std::string& hsaco_dir, int iters) {
    std::string err;
    const std::string path = hsaco_dir + "/vj_vm_kda.hsaco";
    if (!dev.load_hsaco(0, path, &err)) { std::fprintf(stderr, "load %s failed: %s\n", path.c_str(), err.c_str()); return; }
    const char* sym = "vj_kda_recur_chunk_kernel";
    const LoadedKernel* kp = dev.get_kernel(0, sym);
    if (!kp) { std::fprintf(stderr, "kernel %s not found\n", sym); return; }
    const LoadedKernel& k = *kp;

    constexpr uint32_t H = 11, D = 128, DI = H * D;
    auto& a = dev.vram_arena(0);
    a.reset();
    const uint32_t proj_stride = 5 * DI + H;
    const uint64_t proj_va = a.alloc(proj_stride * 4);
    const uint64_t cwq = a.alloc(DI * 4 * 4), cwk = a.alloc(DI * 4 * 4), cwv = a.alloc(DI * 4 * 4);
    const uint64_t cin = a.alloc(3 * DI * 3 * 4), dtb = a.alloc(DI * 4), sa = a.alloc(H * 4), nw = a.alloc(D * 4);
    const uint64_t sin = a.alloc(H * D * D * 4), out = a.alloc(DI * 4);
    std::vector<float> z(H * D * D, 0.01f);
    upload(dev, sin, z.data(), z.size() * 4);
    upload(dev, proj_va, z.data(), proj_stride * 4);
    upload(dev, nw, z.data(), D * 4);
    upload(dev, sa, z.data(), H * 4);

    vjling::KdaArgs args{};
    args.proj = reinterpret_cast<const float*>(proj_va);
    args.conv_wq = reinterpret_cast<const float*>(cwq);
    args.conv_wk = reinterpret_cast<const float*>(cwk);
    args.conv_wv = reinterpret_cast<const float*>(cwv);
    args.conv_in = reinterpret_cast<const float*>(cin);
    args.conv_out = reinterpret_cast<float*>(cin);
    args.dt_bias = reinterpret_cast<const float*>(dtb);
    args.ssm_a = reinterpret_cast<const float*>(sa);
    args.norm_w = reinterpret_cast<const float*>(nw);
    args.state_in = reinterpret_cast<const float*>(sin);
    args.state_out = reinterpret_cast<float*>(sin);
    args.out = reinterpret_cast<float*>(out);
    args.T = 1; args.proj_stride = proj_stride;
    args.off_q = 0; args.off_k = DI; args.off_v = 2 * DI; args.off_f = 3 * DI; args.off_g = 4 * DI; args.off_beta = 5 * DI;
    args.out_stride = DI; args.n_snap = 1; args.conv_slot_stride = 3 * DI * 3; args.state_slot_stride = H * D * D;
    args.gate_lower_bound = -5.0f; args.eps = 1e-6f;

    const double us = bench_kernel(dev, k, H * 1024u, 1, 1024, &args, sizeof(args), iters);
    const double bytes = double(H * D * D) * 8.0; // read + write FP32 state
    std::printf("[bench_op_ling] %-28s us=%7.2f  BW=%6.1f GB/s  (H=%u, %.2f MB R+W)\n",
                sym, us, (bytes / (us * 1e-6)) / 1e9, H, bytes / 1e6);
}
} // namespace

int main(int argc, char** argv) {
    std::string hsaco_dir = "build/gpu-gfx906/hsaco";
    std::string which = "all";
    int iters = 100;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--hsaco-dir") && i + 1 < argc) hsaco_dir = argv[++i];
        else if (!std::strcmp(argv[i], "--case") && i + 1 < argc) which = argv[++i];
        else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::atoi(argv[++i]);
    }
    Device dev;
    std::string err;
    if (!dev.init(0.5, 64, &err)) { std::fprintf(stderr, "Device::init failed: %s\n", err.c_str()); return 1; }
    if (which == "all" || which == "kq_gu") run_kq_gu(dev, hsaco_dir, iters, false);
    if (which == "all" || which == "kq_gu_q8") run_kq_gu(dev, hsaco_dir, iters, true);
    if (which == "all" || which == "kq_down") run_kq_down(dev, hsaco_dir, iters);
    if (which == "all" || which == "router") run_router(dev, hsaco_dir, iters);
    if (which == "all" || which == "kda") run_kda(dev, hsaco_dir, iters);
    return 0;
}
