// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#include "ops/kernels/vj_ds41_verify_dense_v5.hip"
#define VJ_VERIFY_M12
#include "ops/kernels/vj_ds41_verify_router_onepass.hip"
#include "ops/kernels/vj_ds41_fused_math.hpp"
#include "core/ds41_verify_macro.hpp"
#define VJ_DS41_CSA_CPU_EMU
#include "ops/kernels/vj_ds41_verify_rope_ring_m.hiph"
#include "tests/test_common.hpp"
#include <map>
#include <algorithm>
#include <array>
#include <numeric>
#include <random>
#include <vector>

namespace {
namespace d = vjdensev3;
namespace tb = vjds41trunk_b;
namespace v = vjverify;
namespace b = vjburst;
std::mt19937 rng(50);
float sample() {
    return (int(rng() % 8193) - 4096) / 3001.f;
}
template <class T> uint64_t va(std::vector<T>& x) {
    return reinterpret_cast<uintptr_t>(x.data());
}
template <class T> void compare(const std::vector<T>& ref, std::vector<T>& got) {
    const size_t n = ref.size() * sizeof(T);
    VJ_CHECK(n && got.size() == ref.size() && !std::memcmp(ref.data(), got.data(), n));
    reinterpret_cast<unsigned char*>(got.data())[n - 1] ^= 1;
    VJ_CHECK(std::memcmp(ref.data(), got.data(), n) != 0);
}

template <unsigned F> void dense(unsigned M) {
    constexpr unsigned K = 1024, N = 29, nb = K / 32, bytes = F == d::kQ8 ? 32 : 16;
    std::vector<unsigned> w(N * nb * bytes / 4);
    std::vector<uint16_t> ws(N * nb);
    std::vector<float> x(M * K), ref(M * N), got(M * N);
    for (auto& i : w)
        i = rng();
    for (auto& i : ws)
        i = 0x2100 + rng() % 2000;
    for (auto& i : x)
        i = sample();
    std::fill_n(x.begin(), 32, 0.f);
    d::Args a{va(w), va(ws), va(x), 0, va(ref), N, K, F, d::kFuseQ, M, 4 * K, 0, 4 * N};
    d::replay<12, F>(a);
    float acc[N][8][12]{};
    for (unsigned base = 0; base < nb; base += 8) {
        d::StageStorage<12, 8> tile{};
        for (unsigned m = 0; m < M; ++m)
            for (unsigned k = 0; k < 8; ++k) {
                auto in = tb::tb_make_srd(a.x + m * 4 * K + (base + k) * 128);
                float mx = 0;
                for (unsigned i = 0; i < 32; ++i)
                    mx = std::max(mx, std::abs(x[m * K + (base + k) * 32 + i]));
                unsigned q[8];
                for (unsigned l = 0; l < 8; ++l)
                    q[l] = d::pack_codes<F>(tb::tb_ld128_cached(in, l * 16), mx);
                for (unsigned l = 0; l < 8; ++l)
                    d::store_codes<12, F>(tile, m, k, l, q[l], q[l ^ 1], mx);
            }
        for (unsigned r = 0; r < N; ++r)
            for (unsigned l = 0; l < 8; ++l) {
                unsigned k = r * nb + base + l;
                auto t = tb::tb_fetch<F>(tb::tb_make_srd(a.w), tb::tb_make_srd(a.ws), k * bytes, k * 2, 0);
                d::consume<12, F>(t, tile, l, acc[r][l]);
            }
    }
    for (unsigned r = 0; r < N; ++r)
        for (unsigned m = 0; m < M; ++m) {
            for (unsigned j = 4; j; j /= 2)
                for (unsigned i = 0; i < j; ++i)
                    acc[r][i][m] += acc[r][i + j][m];
            got[m * N + r] = acc[r][0][m];
        }
    compare(ref, got);
}

void router(unsigned M) {
    // Ties, recurrent owners, and routes 64..71 crossing the ballot boundary.
    constexpr unsigned E = 136, K = 5120;
    std::vector<float> x(M * K), bias(E), logits(M * 384), wt(M * 6);
    std::vector<uint16_t> w(E * K);
    std::vector<int> ids(M * 6), ke(M);
    for (auto& i : x)
        i = sample();
    for (auto& i : w)
        i = vjf::f2bf(sample());
    std::copy_n(w.data(), K, w.data() + K);
    bias[0] = bias[1] = 100;
    uint32_t count = 0;
    vjds41verifyonepass::Args a{va(x), va(w), va(logits), va(bias), va(ids), va(wt), va(ke), uint64_t(&count),
                                M,     E,     K,          384,      6,       0,      1,      1.5f};
    VJ_CHECK(vj_ds41_verify_router_onepass_cpu_run(a));
    struct Packet {
        uint64_t kernel_object;
        unsigned grid_x{}, grid_y{}, wg_x{}, kernarg_bytes{};
        unsigned char kernarg[sizeof(vjmacro::Router)]{};
    } packet{1};
    struct Step { uint64_t kernel_object; std::vector<unsigned char> args; } prep{2, {}};
    v::v3::GuArgs g{};
    g.scratch = 0x2000;
    g.gu.M = M; g.gu.dim = K; g.gu.xq = a.x; g.gu.flags = v::kVerifyGuInputFp32;
    g.gu.idx = a.ids; g.gu.w = a.weights; g.gu.experts = E;
    prep.args.resize(sizeof g);
    std::memcpy(prep.args.data(), &g, sizeof g);
    std::memcpy(packet.kernarg, &a, sizeof a);
    packet.kernarg_bytes = sizeof a;
    std::map<std::string, uint64_t> ko{{b::router, 1}, {M > 6 ? b::prep : v::compact::prep(M), 2},
                                       {vjmacro::router, 3}};
    auto old = packet;
    VJ_CHECK(vjmacro::fold_gu(old, prep, ko) && old.kernel_object == 3 && old.wg_x == 256);
    ko[vjmacro::router_pipe] = 4;
    VJ_CHECK(vjmacro::fold_gu(packet, prep, ko) && packet.kernel_object == 4 && packet.wg_x == 512);
    VJ_CHECK(packet.grid_x == M * 17 * 512 && !std::memcmp(old.kernarg, packet.kernarg, sizeof packet.kernarg));
    // Pipe grid: one wave per (token, expert), 10 slices of 64 x 8.
    std::vector<float> dots(logits.size());
    std::vector<unsigned> packed(M * 160);
    for (unsigned block = 0; block < 17 * M; ++block) {
        unsigned m = block / 17;
        for (unsigned h = 0; h < 10 && block % 17 < 16; ++h)
            ++packed[m * 160 + block % 17 * 10 + h];
        for (unsigned wave = 0; wave < 8; ++wave) {
            unsigned e = block % 17 * 8 + wave;
            float acc[64]{};
            for (unsigned k = 0; k < K; ++k) {
                float& sum = acc[k / 8 % 64];
                sum = std::fma(vjf::bf2f(w[e * K + k]), x[m * K + k], sum);
            }
            for (unsigned step = 32; step; step /= 2)
                for (unsigned l = 0; l < step; ++l) acc[l] += acc[l + step];
            dots[m * 384 + e] = acc[0];
            VJ_CHECK(!std::memcmp(&acc[0], &logits[m * 384 + e], sizeof(float)));
        }
    }
    for (auto visits : packed) VJ_CHECK(visits == 1);
    std::vector<int> order(E), expected(M * 6);
    std::vector<float> weights(M * 6);
    for (unsigned m = 0; m < M; ++m) {
        auto raw = [&](int i) {
            float z = dots[m * 384 + i];
            return sqrtf(z > 20 ? z : log1pf(expf(z)));
        };
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return raw(i) + bias[i] > raw(j) + bias[j]; });
        using namespace vjds41verifyonepass::cpu;
        uint64_t key[32][6]{}, next[32][6];
        for (unsigned l = 0; l < 32; ++l) {
            for (unsigned g = l; g < E; g += 32) key[l][g / 32] = make_key(raw(g) + bias[g], g);
            sort6(key[l]);
        }
        for (unsigned step = 1; step < 32; step *= 2) {
            for (unsigned l = 0; l < 32; ++l) {
                for (unsigned j = 0; j < 6; ++j)
                    next[l][j] = std::max(key[l][j], key[l ^ step][5-j]);
                sort6(next[l]);
            }
            std::memcpy(key, next, sizeof key);
        }
        for (unsigned j = 0; j < 6; ++j) VJ_CHECK(int(key_index(key[j][j])) == order[j]);
        float den = 0;
        for (unsigned j = 0; j < 6; ++j)
            den += raw(order[j]);
        for (unsigned j = 0; j < 6; ++j) {
            expected[6 * m + j] = order[j];
            weights[6 * m + j] = raw(order[j]) / (den + 1e-20f) * 1.5f;
        }
    }
    std::vector<int> unique;
    for (int id : expected)
        if (std::find(unique.begin(), unique.end(), id) == unique.end()) unique.push_back(id);
    auto n = [&](int i) { return std::count(expected.begin(), expected.end(), i); };
    std::stable_sort(unique.begin(), unique.end(), [&](int i, int j) { return n(i) > n(j); });
    b::Group tmp[b::pairs + 1]{};
    const unsigned np = M * 6;
    for (unsigned i = 0; i <= np; ++i)
        b::collect(ids.data(), np, i, tmp[i]);
    VJ_CHECK(b::rank(tmp, np, np) == unique.size() + 1);
    unsigned char mask[12][136]{};
    unsigned keys[72]{};
    for (unsigned i = 0; i < np; ++i) mask[i/6][ids[i]] = 1u << (i%6);
    for (unsigned i = 0; i < np; ++i) {
        unsigned owners = 0;
        for (unsigned j = 0; j < 12; ++j) owners |= unsigned(mask[j][ids[i]] != 0) << j;
        if (owners & ((1u << (i/6)) - 1)) owners = 0;
        VJ_CHECK(owners == tmp[i].owners);
        if (owners) keys[i] = (__builtin_popcount(owners) << 7) + 127 - i;
    }
    for (unsigned i = 0; i <= np; ++i) {
        if (i < np && !keys[i]) continue;
        unsigned rank = 1;
        for (unsigned k : keys) rank += k > (i == np ? 0 : keys[i]);
        VJ_CHECK(rank == b::rank(tmp, np, i));
    }
    v::v3::Slot slots[37]{};
    if (M <= 6) VJ_CHECK(v::compact::schedule(ids.data(), M, slots) == unique.size() + 1);
    for (unsigned i = 0; i < np; ++i)
        if (tmp[i].owners) {
            unsigned dst = b::rank(tmp, np, i);
            VJ_CHECK(tmp[i].expert == unique.at(dst - 1));
            for (unsigned m = 0; m < M; ++m) {
                unsigned mask = 0;
                for (unsigned j = 0; j < 6; ++j)
                    if (expected[m * 6 + j] == tmp[i].expert) mask |= 1u << j;
                VJ_CHECK(tmp[i].masks[m] == mask);
                if (M <= 6) VJ_CHECK(slots[dst].mask(m) == mask && slots[dst].expert == tmp[i].expert);
            }
        }
    compare(expected, ids);
    compare(weights, wt);
}

// Compare the prep grid's two contiguous Q8 images to disjoint stripes
// produced by the 34 router WGs. Include unused rows in the byte comparison.
void gu_images(unsigned M) {
    constexpr unsigned blocks = v::v3::kGuBlocks;
    const unsigned stride = (M > 6 ? 12 : 6) * blocks;
    std::vector<float> x(M * blocks * 32);
    for (auto& f : x) f = sample();
    std::fill_n(x.begin(), 32, 0.f);
    std::vector<v::v3::Q8Block> ref(2 * stride), got(ref);
    for (unsigned i = 0; i < M * blocks; ++i) {
        float mx = 0;
        for (unsigned j = 0; j < 32; ++j) mx = std::max(mx, std::abs(x[32 * i + j]));
        for (unsigned layout = 0; layout < 2; ++layout) {
            auto& dst = ref[layout * stride + i];
            dst.scale = v::q8_scale(mx);
            for (unsigned j = 0; j < 32; ++j) {
                int q = v::q8_round(x[32 * i + j], v::q8_inv(mx));
                dst.q[layout ? v::perm_nibble(j) : v::perm_stripe(j)] = q;
                dst.sum += q;
            }
        }
    }
    for (unsigned wg = 0; wg < 34; ++wg)
        for (unsigned group = 0; group < 8; ++group)
            for (unsigned i = wg * 8 + group; i < M * blocks; i += 34 * 8) {
                auto& a = got[i];
                auto& b = got[i + stride];
                float mx[32];
                for (unsigned j = 0; j < 32; ++j) mx[j] = std::abs(x[32 * i + j]);
                for (unsigned s = 16; s; s >>= 1)
                    for (unsigned j = 0; j < s; ++j) mx[j] = std::max(mx[j], mx[j + s]);
                int sum = 0;
                for (unsigned j = 0; j < 32; ++j) {
                    int q = v::q8_round(x[32 * i + j], v::q8_inv(mx[0]));
                    a.q[v::perm_stripe(j)] = b.q[v::perm_nibble(j)] = q;
                    sum += q;
                }
                a.scale = b.scale = v::q8_scale(mx[0]);
                a.sum = b.sum = sum;
            }
    compare(ref, got);
}

void chain(unsigned M) {
    namespace a = vjds41verifyattn;
    struct Packet {
        uint64_t kernel_object = 0;
        unsigned kernarg_bytes = 0, grid_x = 0, grid_y = 1, grid_z = 1;
        bool system_collective = false;
        unsigned char kernarg[288]{};
    } q, ring;
    const bool ultra = vjultra::active(M);
    const auto dense = ultra ? (M == 2 ? vjsol::dense_m2[0] : vjultra::dense3[0])
                             : M > 6 ? b::dense[0] : vjsol::dense[M > 4][0];
    const std::map<std::string, uint64_t> ko{
        {dense, 1}, {a::kRopeRingLongMSymbol, 2}, {vjmacro::chain, 3}, {vjultra::chain, 4}};
    constexpr unsigned rows = 3 * 512;
    std::vector<float> ref(M * rows), got, kv(M * 512), tab(32);
    for (auto& i : ref)
        i = sample();
    for (auto& i : tab)
        i = sample();
    got = ref;
    auto d = vjsol::single({16, 32, 48, 64, va(got), rows, 1280, 0, 0, M, 640, 320, rows * 4});
    q.kernel_object = 1;
    q.kernarg_bytes = sizeof d;
    std::memcpy(q.kernarg, &d, sizeof d);
    a::RopeRingLongMArgs p{};
    auto& rr = p.rope.ring;
    rr.start_pos = 127;
    rr.ring_dst = 256;
    rr.ring_task = 0;
    p.undo = 512;
    rr.rope.n = 2;
    rr.rope.x[0] = va(kv);
    rr.rope.x[1] = va(got);
    for (unsigned i = 0; i < 2; ++i) {
        rr.rope.table[i] = va(tab);
        rr.rope.dim[i] = 512;
        rr.rope.sign[i] = 1;
        rr.rope.rows[i] = i ? 3 : 1;
        p.rope.x_stride[i] = rr.rope.rows[i] * 2048;
    }
    ring.kernel_object = 2;
    ring.kernarg_bytes = sizeof p;
    ring.grid_z = M;
    std::memcpy(ring.kernarg, &p, sizeof p);
    VJ_CHECK(vjmacro::fold_chain(q, ring, ko, M));
    VJ_CHECK(ring.kernel_object == (ultra ? 4u : 3u));
    vjmacro::Chain c;
    std::memcpy(&c, ring.kernarg, sizeof c);
    VJ_CHECK(c.kv == 1 && c.undo == 512 && c.rope.x[0] == va(got) && c.rope.x[1] == va(kv));
    rr.rope.x[1] = va(ref);
    for (unsigned m = 0; m < M; ++m) {
        auto row = verify_rope_row(p.rope, m);
        for (unsigned j = 0; j < 3 * 32; ++j)
            vj_csa::attn_chain_side_pair(row, j);
        for (unsigned wg = 0; wg < rows / 32; ++wg)
            for (unsigned l = 0; l < 16; ++l) {
                unsigned col = 32 * wg + 2 * l;
                if (col % 512 < 448) continue;
                float s, cos;
                vj_csa::sincosf_local(float(c.pos + m) * tab[(col % 512 - 448) / 2], &s, &cos);
                auto x = got.data() + m * c.stride[0] / 4 + col;
                vj_csa::rope_pair(x[0], x[1], cos, s, 1, x, x + 1);
            }
    }
    compare(ref, got);
}

void woa(unsigned M) {
    const vjmacro::WoA w{0, 16, 8, 3, 0};
    std::vector<v::v3::Q8Block> ref(M * 3 * 128), got(ref);
    for (unsigned m = 0; m < M; ++m)
        for (unsigned h = 16; h < 40; ++h)
            for (unsigned k = 0; k < 16; ++k) {
                auto& a = ref[v::v3::woa_block((h - 16) / 8, m, (h % 8) * 16 + k, M, 128)];
                auto& b = got.at(vjmacro::woa_offset(w, h, M, m, k));
                float x[32], mx = 0, p[16]{};
                for (unsigned i = 0; i < 32; ++i) {
                    unsigned bits = unsigned(vjf::f2bf(h == 16 || h >= 38 ? 0.f : sample())) << 16;
                    std::memcpy(&x[i], &bits, 4);
                    mx = std::max(mx, std::abs(x[i]));
                    p[i / 2] = std::max(p[i / 2], std::abs(x[i]));
                }
                for (unsigned s = 8; s; s /= 2)
                    for (unsigned i = 0; i < s; ++i)
                        p[i] = std::max(p[i], p[i + s]);
                a.scale = v::q8_scale(mx);
                b.scale = v::q8_scale(p[0]);
                for (unsigned i = 0; i < 32; ++i) {
                    int q = v::q8_round(x[i], v::q8_inv(mx));
                    a.sum += 8 * q;
                    a.q[v::perm_nibble(i)] = q;
                }
                for (unsigned l = 0; l < 16; ++l)
                    for (unsigned j = 0; j < 2; ++j) {
                        int q = v::q8_round(x[2 * l + j], v::q8_inv(p[0]));
                        b.sum += 8 * q;
                        b.q[(l / 4) * 8 + 4 * j + l % 4] = q;
                    }
            }
    compare(ref, got);
}
void down(unsigned M) {
    const unsigned pitch = M * v::kVerifyDim;
    std::vector<float> planes(7 * pitch), ref(pitch), got(pitch);
    std::vector<uint16_t> wire(pitch), pushed(pitch);
    for (auto& f : planes)
        f = sample();
    for (unsigned i = 0; i < pitch; ++i) {
        auto x = planes.data() + i;
        ref[i] = v::combine7(x[0], x[pitch], x[2 * pitch], x[3 * pitch], x[4 * pitch], x[5 * pitch], x[6 * pitch]);
        wire[i] = vjf::f2h(ref[i]);
    }
    for (unsigned t = 0; t < 40; ++t)
        for (unsigned p = 0; p < M * 64; ++p)
            for (unsigned j = 0; j < 2; ++j) {
                unsigned i = p / 64 * 5120 + t * 128 + 2 * (p % 64) + j;
                float sum = planes[i];
                for (unsigned s = 1; s < 7; ++s)
                    sum += planes[s * pitch + i];
                got[i] = sum;
                pushed[i] = vjf::f2h(sum);
            }
    compare(ref, got);
    compare(wire, pushed);
}
} // namespace
int main() {
    setenv("VJ_DS41_VERIFY_M2_ULTRA", "1", 1);
    for (unsigned m : {2u, 3u, 4u}) chain(m);
    unsetenv("VJ_DS41_VERIFY_M2_ULTRA");
    for (unsigned m = 2; m <= 12; ++m) {
        dense<0>(m);
        dense<1>(m);
        dense<2>(m);
        router(m);
        gu_images(m);
        chain(m);
        woa(m);
        down(m);
        std::printf("M=%u macro CPU replay exact; one-bit controls rejected\n", m);
    }
}
