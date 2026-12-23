// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU driver for ops/kernels/vj_ds41_csa.hip.
//
// Includes the kernel source under VJ_DS41_CSA_CPU_EMU, so the codec, RoPE, pool, scorer,
// selector and attention arithmetic under test are the shared primitives the gfx906 kernels
// are built from. Driven by tools/verify_ds41_csa.py.
//
// Build: g++ -std=c++20 -O2 -I . -x c++ tests/test_ds41_csa_cpu.cpp -o test_ds41_csa_cpu
// Usage: test_ds41_csa_cpu <mode> <in.bin|-> <out.bin>

#define VJ_DS41_CSA_CPU_EMU 1
#include "../ops/kernels/vj_ds41_csa.hip"
#include "core/vj_rope_complex_yarn.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

bool read_all(FILE* f, void* dst, size_t n) { return n == 0 || std::fread(dst, 1, n, f) == n; }
bool write_all(FILE* f, const void* src, size_t n) { return n == 0 || std::fwrite(src, 1, n, f) == n; }

template <typename T>
bool read_vec(FILE* f, std::vector<T>& v, size_t n) {
    v.resize(n);
    return read_all(f, v.data(), n * sizeof(T));
}

template <typename T>
bool write_vec(FILE* f, const std::vector<T>& v) { return write_all(f, v.data(), v.size() * sizeof(T)); }

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s <mode> <in.bin|-> <out.bin>\n", argv[0]);
        return 2;
    }
    const char* mode = argv[1];
    FILE* fi = nullptr;
    if (std::strcmp(argv[2], "-") != 0) {
        fi = std::fopen(argv[2], "rb");
        if (!fi) {
            std::fprintf(stderr, "cannot open %s\n", argv[2]);
            return 2;
        }
    }
    FILE* fo = std::fopen(argv[3], "wb");
    if (!fo) {
        std::fprintf(stderr, "cannot open %s\n", argv[3]);
        if (fi) std::fclose(fi);
        return 2;
    }
    bool ok = true;

    if (std::strcmp(mode, "codes") == 0) {
        std::vector<float> e4dec(256), e2dec(16);
        std::vector<uint8_t> e4enc(256), e2enc(16);
        for (uint32_t c = 0; c < 256; ++c) {
            e4dec[c] = vj_csa::e4m3_dec((uint8_t)c);
            e4enc[c] = vj_csa::e4m3_enc(e4dec[c]);
        }
        for (uint32_t c = 0; c < 16; ++c) {
            e2dec[c] = vj_csa::e2m1_dec(c);
            e2enc[c] = vj_csa::e2m1_enc(e2dec[c]);
        }
        ok = write_vec(fo, e4dec) && write_vec(fo, e4enc) && write_vec(fo, e2dec) && write_vec(fo, e2enc);
    } else if (std::strcmp(mode, "tables") == 0) {
        std::vector<float> out(64);
        const auto f0 = ds41::inv_freq(ds41::ds41_sliding_rope(64));
        const auto f1 = ds41::inv_freq(ds41::ds41_compressed_rope(64));
        for (int i = 0; i < 32; ++i) {
            out[i] = f0[i];
            out[32 + i] = f1[i];
        }
        ok = write_vec(fo, out);
    } else if (std::strcmp(mode, "window") == 0) {
        uint32_t hdr[2] = {0, 0};
        ok = read_all(fi, hdr, sizeof(hdr));
        const uint32_t rows = hdr[0], dim = hdr[1];
        std::vector<float> x;
        ok = ok && read_vec(fi, x, (size_t)rows * dim);
        const uint32_t row_bytes = dim + (dim >> 5);
        std::vector<uint8_t> packed((size_t)rows * row_bytes);
        std::vector<float> dec((size_t)rows * dim);
        for (uint32_t r = 0; r < rows; ++r) {
            vj_csa::window_encode_row(x.data() + (size_t)r * dim, packed.data() + (size_t)r * row_bytes, dim);
            for (uint32_t d = 0; d < dim; ++d)
                dec[(size_t)r * dim + d] =
                    vj_csa::decode_window_elem(packed.data() + (size_t)r * row_bytes, d, dim);
        }
        ok = ok && write_vec(fo, packed) && write_vec(fo, dec);
    } else if (std::strcmp(mode, "fp4") == 0) {
        uint32_t hdr[4] = {0, 0, 0, 0};
        ok = read_all(fi, hdr, sizeof(hdr));
        const uint32_t rows = hdr[0], dim = hdr[1], fmode = hdr[2], stride_in = hdr[3];
        std::vector<float> src;
        ok = ok && read_vec(fi, src, (size_t)rows * dim);
        if (fmode == 0) {
            std::vector<float> dst((size_t)rows * dim);
            vj_ds41_cpu_fp4_row(src.data(), dst.data(), rows, dim, 0, 0);
            ok = ok && write_vec(fo, dst);
        } else if (fmode == 1) {
            const uint32_t row_bytes = (dim >> 1) + (dim >> 4);
            const uint32_t stride = stride_in ? stride_in : row_bytes;
            std::vector<uint8_t> dst((size_t)rows * stride);
            vj_ds41_cpu_fp4_row(src.data(), dst.data(), rows, dim, 1, stride);
            std::vector<float> dec((size_t)rows * dim);
            for (uint32_t r = 0; r < rows; ++r)
                for (uint32_t d = 0; d < dim; ++d)
                    dec[(size_t)r * dim + d] = vj_csa::decode_cmp_elem(dst.data() + (size_t)r * stride, d, dim);
            ok = ok && write_vec(fo, dst) && write_vec(fo, dec);
        } else {
            ok = false;
        }
    } else if (std::strcmp(mode, "fp4_fast") == 0) {
        uint32_t hdr[4] = {0, 0, 0, 0};
        ok = read_all(fi, hdr, sizeof(hdr));
        const uint32_t rows = hdr[0], dim = hdr[1], fmode = hdr[2], stride_in = hdr[3];
        std::vector<float> src;
        ok = ok && read_vec(fi, src, (size_t)rows * dim);
        if (fmode == 0) {
            std::vector<float> dst((size_t)rows * dim);
            vj_ds41_cpu_fp4_row_fast(src.data(), dst.data(), rows, dim, 0, 0);
            ok = ok && write_vec(fo, dst);
        } else if (fmode == 1) {
            const uint32_t row_bytes = (dim >> 1) + (dim >> 4);
            const uint32_t stride = stride_in ? stride_in : row_bytes;
            std::vector<uint8_t> dst((size_t)rows * stride);
            vj_ds41_cpu_fp4_row_fast(src.data(), dst.data(), rows, dim, 1, stride);
            std::vector<float> dec((size_t)rows * dim);
            for (uint32_t r = 0; r < rows; ++r)
                for (uint32_t d = 0; d < dim; ++d)
                    dec[(size_t)r * dim + d] = vj_csa::decode_cmp_elem(dst.data() + (size_t)r * stride, d, dim);
            ok = ok && write_vec(fo, dst) && write_vec(fo, dec);
        } else {
            ok = false;
        }
    } else if (std::strcmp(mode, "rope") == 0) {
        uint32_t hdr[3] = {0, 0, 0};
        int32_t sign = 0;
        ok = read_all(fi, hdr, sizeof(hdr)) && read_all(fi, &sign, sizeof(sign));
        const uint32_t rows = hdr[0], dim = hdr[1], pos = hdr[2];
        std::vector<float> table, x;
        ok = ok && read_vec(fi, table, 32) && read_vec(fi, x, (size_t)rows * dim);
        ok = ok && vj_ds41_cpu_rope_tail(x.data(), rows, dim, pos, table.data(), sign) == 0;
        ok = ok && write_vec(fo, x);
    } else if (std::strcmp(mode, "pool") == 0) {
        uint32_t hdr[3] = {0, 0, 0};
        float eps = 0.0f;
        ok = read_all(fi, hdr, sizeof(hdr)) && read_all(fi, &eps, sizeof(eps));
        const uint32_t pos = hdr[0], ratio = hdr[1], dim = hdr[2];
        const uint32_t pn = ratio > 1u ? ratio : 1u;
        std::vector<float> value, gate, nw, pool, lat(dim, 0.0f);
        ok = ok && read_vec(fi, value, dim) && read_vec(fi, gate, dim) && read_vec(fi, nw, dim) &&
             read_vec(fi, pool, (size_t)pn * 2u * dim);
        vj_ds41_cpu_pool(value.data(), gate.data(), nw.data(), pool.data(), lat.data(), pos, ratio, dim, eps);
        ok = ok && write_vec(fo, pool) && write_vec(fo, lat);
    } else if (std::strcmp(mode, "score") == 0) {
        uint32_t hdr[3] = {0, 0, 0};
        ok = read_all(fi, hdr, sizeof(hdr));
        const uint32_t n = hdr[0], heads = hdr[1], dim = hdr[2];
        std::vector<float> iq, ikey, iw, score(n, 0.0f);
        ok = ok && read_vec(fi, iq, (size_t)heads * dim) && read_vec(fi, ikey, (size_t)n * dim) &&
             read_vec(fi, iw, heads);
        vj_ds41_cpu_idx_score(iq.data(), ikey.data(), iw.data(), score.data(), n, heads, dim);
        ok = ok && write_vec(fo, score);
    } else if (std::strcmp(mode, "select") == 0) {
        uint32_t hdr[5] = {0, 0, 0, 0, 0};
        ok = read_all(fi, hdr, sizeof(hdr));
        const uint32_t n = hdr[0], flags = hdr[1], bs = hdr[2], kblocks = hdr[3], has_mask = hdr[4];
        std::vector<float> score;
        ok = ok && read_vec(fi, score, n);
        std::vector<uint8_t> mask(n, 0);
        if (has_mask) ok = ok && read_all(fi, mask.data(), n);
        std::vector<int32_t> sel(512, -1);
        vj_ds41_cpu_idx_select(score.data(), sel.data(), mask.data(), n, flags, bs, kblocks);
        ok = ok && write_vec(fo, sel) && write_vec(fo, mask);
    } else if (std::strcmp(mode, "select_fast") == 0) {
        uint32_t hdr[5] = {0, 0, 0, 0, 0};
        ok = read_all(fi, hdr, sizeof(hdr));
        const uint32_t n = hdr[0], flags = hdr[1], bs = hdr[2], kblocks = hdr[3], has_mask = hdr[4];
        std::vector<float> score;
        ok = ok && read_vec(fi, score, n);
        std::vector<uint8_t> mask(n, 0);
        if (has_mask) ok = ok && read_all(fi, mask.data(), n);
        std::vector<int32_t> sel(512, -1);
        vj_ds41_cpu_idx_select_fast(score.data(), sel.data(), mask.data(), n, flags, bs, kblocks);
        ok = ok && write_vec(fo, sel) && write_vec(fo, mask);
    } else if (std::strcmp(mode, "attn") == 0) {
        uint32_t hdr[14] = {0};
        ok = read_all(fi, hdr, sizeof(hdr));
        const uint32_t pos = hdr[0], heads = hdr[1], lat = hdr[2], rope_dim = hdr[3];
        const uint32_t win_slots = hdr[4], n_sel = hdr[5], win_stride = hdr[6], cmp_stride = hdr[7];
        const uint32_t src_layer = hdr[8], cmp_visible = hdr[9];
        float softmax_scale = 0.0f;
        ok = ok && read_all(fi, &softmax_scale, sizeof(softmax_scale));
        const uint32_t flags = hdr[10], window = hdr[11], pad = hdr[12], cmp_rows = hdr[13];
        std::vector<float> qh, sink, rope;
        std::vector<uint8_t> win, cmp;
        std::vector<int32_t> sel(512, -1);
        ok = ok && read_vec(fi, qh, (size_t)heads * lat) &&
             read_vec(fi, win, (size_t)win_slots * win_stride) &&
             read_vec(fi, cmp, (size_t)cmp_rows * cmp_stride) && read_vec(fi, sel, 512) &&
             read_vec(fi, sink, heads) && read_vec(fi, rope, 32);
        const size_t oq_bytes = (flags & 1u) ? (size_t)heads * lat * 2u : (size_t)heads * lat;
        const size_t os_bytes = (flags & 1u) ? 0u : (size_t)heads * 16u;
        std::vector<uint8_t> oq(oq_bytes ? oq_bytes : 1u, 0), os(os_bytes ? os_bytes : 1u, 0);
        uint32_t status = 0u;
        vjds41spec::MlaLatentArgs a{};
        a.qh = (uint64_t)(uintptr_t)qh.data();
        a.win = (uint64_t)(uintptr_t)win.data();
        a.cmp = (uint64_t)(uintptr_t)cmp.data();
        a.sel = (uint64_t)(uintptr_t)sel.data();
        a.sink = (uint64_t)(uintptr_t)sink.data();
        a.rope = (uint64_t)(uintptr_t)rope.data();
        a.oq = (uint64_t)(uintptr_t)oq.data();
        a.os = (flags & 1u) ? 0ull : (uint64_t)(uintptr_t)os.data();
        a.status = (uint64_t)(uintptr_t)&status;
        a.pos = pos; a.heads = heads; a.lat = lat; a.rope_dim = rope_dim;
        a.win_slots = win_slots; a.n_sel = n_sel; a.win_stride = win_stride; a.cmp_stride = cmp_stride;
        a.src_layer = src_layer; a.cmp_visible = cmp_visible; a.softmax_scale = softmax_scale;
        a.flags = flags; a.window = window; a.pad = pad;
        const uint32_t rc = vj_ds41_cpu_csa_attn(a);
        ok = ok && write_all(fo, &status, sizeof(status)) && write_all(fo, &rc, sizeof(rc));
        ok = ok && write_all(fo, oq.data(), oq_bytes);
        if (os_bytes) ok = ok && write_all(fo, os.data(), os_bytes);
    } else if (std::strcmp(mode, "attn_split") == 0) {
        uint32_t hdr[14] = {0};
        ok = read_all(fi, hdr, sizeof(hdr));
        const uint32_t pos = hdr[0], heads = hdr[1], lat = hdr[2], rope_dim = hdr[3];
        const uint32_t win_slots = hdr[4], n_sel = hdr[5], win_stride = hdr[6], cmp_stride = hdr[7];
        const uint32_t src_layer = hdr[8], cmp_visible = hdr[9];
        float softmax_scale = 0.0f;
        ok = ok && read_all(fi, &softmax_scale, sizeof(softmax_scale));
        const uint32_t flags = hdr[10], window = hdr[11], pad = hdr[12], cmp_rows = hdr[13];
        std::vector<float> qh, sink, rope;
        std::vector<uint8_t> win, cmp;
        std::vector<int32_t> sel(512, -1);
        ok = ok && read_vec(fi, qh, (size_t)heads * lat) &&
             read_vec(fi, win, (size_t)win_slots * win_stride) &&
             read_vec(fi, cmp, (size_t)cmp_rows * cmp_stride) && read_vec(fi, sel, 512) &&
             read_vec(fi, sink, heads) && read_vec(fi, rope, 32);
        const size_t oq_bytes = (flags & 1u) ? (size_t)heads * lat * 2u : (size_t)heads * lat;
        const size_t os_bytes = (flags & 1u) ? 0u : (size_t)heads * 16u;
        std::vector<uint8_t> oq(oq_bytes ? oq_bytes : 1u, 0), os(os_bytes ? os_bytes : 1u, 0);
        std::vector<uint8_t> ref_oq(oq_bytes ? oq_bytes : 1u, 0), ref_os(os_bytes ? os_bytes : 1u, 0);
        std::vector<float> pre_split((size_t)heads * lat, 0.0f), pre_ref((size_t)heads * lat, 0.0f);
        uint32_t status = 0u, status_ref = 0u, rc = 0u, rc_ref = 0u;
        vjds41spec::MlaLatentArgs a{};
        a.qh = (uint64_t)(uintptr_t)qh.data();
        a.win = (uint64_t)(uintptr_t)win.data();
        a.cmp = (uint64_t)(uintptr_t)cmp.data();
        a.sel = (uint64_t)(uintptr_t)sel.data();
        a.sink = (uint64_t)(uintptr_t)sink.data();
        a.rope = (uint64_t)(uintptr_t)rope.data();
        a.oq = (uint64_t)(uintptr_t)oq.data();
        a.os = (flags & 1u) ? 0ull : (uint64_t)(uintptr_t)os.data();
        a.status = (uint64_t)(uintptr_t)&status;
        a.pos = pos; a.heads = heads; a.lat = lat; a.rope_dim = rope_dim;
        a.win_slots = win_slots; a.n_sel = n_sel; a.win_stride = win_stride; a.cmp_stride = cmp_stride;
        a.src_layer = src_layer; a.cmp_visible = cmp_visible; a.softmax_scale = softmax_scale;
        a.flags = flags; a.window = window; a.pad = pad;
        rc = vj_ds41_cpu_csa_attn_split(a, 4u, pre_split.data());
        vjds41spec::MlaLatentArgs r = a;
        r.oq = (uint64_t)(uintptr_t)ref_oq.data();
        r.os = (flags & 1u) ? 0ull : (uint64_t)(uintptr_t)ref_os.data();
        r.status = (uint64_t)(uintptr_t)&status_ref;
        rc_ref = vj_ds41_cpu_csa_attn_pre_f32(r, pre_ref.data());
        if (rc_ref == 0u) {
            const float* ropep = (const float*)(uintptr_t)r.rope;
            for (uint32_t h = 0u; h < heads; ++h) {
                float o[512];
                for (uint32_t d = 0u; d < 512u; ++d) o[d] = vj_csa::bf16_round(pre_ref[(size_t)h * lat + d]);
                csa_cpu_store_head(r, h, ropep, o);
            }
        }
        ok = ok && write_all(fo, &status, sizeof(status)) && write_all(fo, &rc, sizeof(rc));
        ok = ok && write_all(fo, &status_ref, sizeof(status_ref)) && write_all(fo, &rc_ref, sizeof(rc_ref));
        ok = ok && write_all(fo, oq.data(), oq_bytes);
        if (os_bytes) ok = ok && write_all(fo, os.data(), os_bytes);
        ok = ok && write_all(fo, ref_oq.data(), oq_bytes);
        if (os_bytes) ok = ok && write_all(fo, ref_os.data(), os_bytes);
        ok = ok && write_all(fo, pre_split.data(), pre_split.size() * sizeof(float));
        ok = ok && write_all(fo, pre_ref.data(), pre_ref.size() * sizeof(float));
    } else {
        std::fprintf(stderr, "unknown mode %s\n", mode);
        ok = false;
    }

    if (fi) std::fclose(fi);
    std::fclose(fo);
    return ok ? 0 : 3;
}
