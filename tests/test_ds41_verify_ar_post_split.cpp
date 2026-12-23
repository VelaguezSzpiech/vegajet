// SPDX-License-Identifier: AGPL-3.0-only
// CPU replay of the split phases and real TP=3 host scheduling. No device opens.
#include "core/dfly2_drafter.hpp"
#include "core/ds41_dump_hidden.hpp"
#include "core/ds41_verify_zero_host.hpp"
#include "core/kfd_aql.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_engine.hpp"
#include "ops/kernels/vj_ds41_verify_attn_abi.hpp"
#include "ops/kernels/vj_ds41_verify_router_v2.hpp"
#include "ops/kernels/vj_ds41_verify_router_v3.hpp"
#include "ops/kernels/vj_bar0_direct_push.hiph"
#include "ops/kernels/vj_ds41_fused_math.hpp"
#include "ops/kernels/vj_ds41_hc_math.hpp"
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"
#include "ops/kernels/vj_ds41_verify_sol_v2.hpp"
#include "ops/kernels/vj_ds41_head_batch.hpp"
#include "tests/test_common.hpp"
#include "ops/kernels/vj_ds41_verify_idx.hpp"
#include "ops/kernels/vj_ds41_verify_seed.hpp"
#include "ops/kernels/vj_vm_bar0_ar_batch.hpp"
#include "core/vm_ds41_engram_host.hpp"
#include "core/vj_engram_iouring.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>

namespace {
namespace sp = vjds41split;
namespace b = vjds41batch;
namespace mg = vjhcmega;
constexpr uint32_t D = b::kDim, H = 4*D, L = 40;
constexpr float HEps = 1e-6f, REps = 1e-20f;
using Ranks = std::array<std::vector<float>,b::kTp>;

// Mega uses two half-WGs; the split WG uses the same logical lane assignment
// in one WG. Independently assemble their partials in scalar lane order.
float dot(const float* x, const float* w, uint32_t n, bool split) {
    float p[8];
    for (uint32_t hw = 0; hw < 8; ++hw) {
        float lanes[32];
        for (uint32_t l = 0; l < 32; ++l) {
            const uint32_t tid = split ? hw*32+l : mg::logical_tid(hw/4,(hw%4)*32+l);
            float a[4]{};
            for (uint32_t c = tid*4; c < n; c += 4*b::kThreads)
                for (uint32_t j = 0; j < 4; ++j) a[j] = std::fma(x[c+j],w[c+j],a[j]);
            lanes[l] = (a[0]+a[1])+(a[2]+a[3]);
        }
        if (split) {
            for (uint32_t s = 16; s; s >>= 1)
                for (uint32_t l = 0; l < s; ++l) lanes[l] += lanes[l+s];
            p[hw] = lanes[0];
        } else p[hw] = vjf::hc_dot_tree_host(lanes);
    }
    float total = p[0]+p[1];
    for (uint32_t j = 2; j < 8; ++j) total += p[j];
    return total;
}

float post(float f, float p, const float* c, const float* h) {
    float out = 0;
    for (uint32_t j = 0; j < 4; ++j) out = std::fma(c[j*4],h[j],out);
    return std::fma(p,f,out);
}

struct Q1 { int8_t qs[32]; uint16_t d,s; };
static_assert(sizeof(Q1) == 36);
struct Image {
    std::array<float,D> y;
    std::array<float,D/32> scale;
    std::array<uint16_t,D> bf;
    std::array<int8_t,D> q;
    std::array<Q1,D/32> q1;
    std::array<float,24> mix;
};

// Write B's token-private stats and raw collapse. C uses the same token's
// stats and disjoint output blocks. Reference collapse emits in Mega's
// wave-strided order and uses its independently gathered mixture.
void stage(sp::RowScratch& row, float* raw, const float* h, const float* fn, const float* pre, bool split) {
    for (uint32_t r = 0; r < 24; ++r) row.dot[r] = dot(h,fn+r*H,H,split);
    row.x2 = dot(h,h,H,split);
    for (uint32_t c = 0; c < D; ++c) {
        raw[c] = split ? sp::collapse(pre[0],pre[1],pre[2],pre[3],h[c],h[D+c],h[2*D+c],h[3*D+c]) :
            std::fma(pre[0],h[c],pre[1]*h[D+c]) + std::fma(pre[2],h[2*D+c],pre[3]*h[3*D+c]);
    }
    row.inv_rms = 1.f/std::sqrt(dot(raw,raw,D,split)/D+REps);
}
Image finish(const sp::RowScratch& row, const float* raw, const float* base, const float* gamma, bool split) {
    Image out{};
    const float sc[] = {.4f,.6f,.8f};
    float mix[24];
    const float inv = 1.f/std::sqrt(row.x2/H+REps);
    for (uint32_t r = 0; r < 24; ++r) mix[r] = row.dot[r]*inv;
    if (split) {
        std::array<float,16> x;
        for (uint32_t j = 0; j < 4; ++j) {
            out.mix[j] = vj_ds41::sigmoidf(std::fma(mix[j],sc[0],base[j])) + HEps;
            out.mix[4+j] = 2.f * vj_ds41::sigmoidf(std::fma(mix[4+j],sc[1],base[4+j]));
        }
        for (uint32_t j = 0; j < x.size(); ++j) x[j] = std::fma(mix[8+j],sc[2],base[8+j]);
        for (uint32_t j = 0; j < x.size(); j += 4) {
            const float m = *std::max_element(x.begin()+j,x.begin()+j+4);
            for (uint32_t k = j; k < j+4; ++k) x[k] = std::exp(x[k]-m);
        }
        const auto axis = [&](uint32_t mask, uint32_t step, bool first) {
            const auto v = x; // emulate all lanes gathering before any updates
            for (uint32_t j = 0; j < x.size(); ++j) {
                const uint32_t i = j & mask;
                const float sum = ((v[i]+v[i+step])+v[i+2*step])+v[i+3*step];
                x[j] = first ? v[j]/sum + HEps : v[j]/(sum + HEps);
            }
        };
        axis(12,1,true);
        for (uint32_t i = 0; i < 20; ++i) {
            if (i) axis(12,1,false);
            axis(3,4,false);
        }
        std::copy(x.begin(),x.end(),out.mix.begin()+8);
    } else {
        vj_ds41::hc_split_sinkhorn(mix,sc,base,out.mix.data(),out.mix.data()+4,out.mix.data()+8,20,HEps);
    }
    for (uint32_t k = 0; k < D/32; ++k) {
        const uint32_t blk = split ? k : (k % 20)*8 + k/20;
        float mx = 0, q[32];
        for (uint32_t lane = 0; lane < 32; ++lane) {
            const uint32_t c = blk*32 + lane;
            const float y = raw[c]*row.inv_rms;
            out.y[c] = gamma ? y*gamma[c] : y;
            out.bf[c] = vjf::f2bf(out.y[c]);
            q[lane] = gamma ? out.y[c] : raw[c];
            mx = std::max(mx,std::fabs(q[lane]));
        }
        const float d0 = vjf::q8_scale(mx), d = gamma ? d0 : d0*row.inv_rms;
        out.scale[blk] = d;
        int sum = 0;
        for (uint32_t lane = 0; lane < 32; ++lane) sum += out.q[blk*32+lane] = out.q1[blk].qs[lane] = vjf::q8_code(q[lane],mx);
        out.q1[blk].d = vjf::f2h(d);
        out.q1[blk].s = vjf::f2h(d*sum);
    }
    return out;
}

template <class A> float max_err(const A& a, const A& ref) {
    float err = 0;
    for (size_t j = 0; j < a.size(); ++j) {
        VJ_CHECK(std::isfinite(a[j]) && std::isfinite(ref[j]));
        err = std::max(err,std::fabs(a[j]-ref[j]));
    }
    return err;
}

bool quant_equal(const Image& a, const Image& r) {
    return a.q == r.q && a.scale == r.scale && std::memcmp(a.q1.data(),r.q1.data(),sizeof a.q1) == 0;
}

void math_parity(uint32_t M, uint32_t tile_width, uint32_t threads = sp::kArThreads) {
    const uint32_t tiles = D / tile_width;
    const uint32_t groups = threads == sp::kArV3Threads ? 2 : 1;
    VJ_CHECK(D % tile_width == 0 && tiles <= vegajet::bar0::kFlagTiles);
    VJ_CHECK(vegajet::bar0::rx_fits(M, b::kTp, D, 2, b::kRxBytes));
    Ranks p, h, ref;
    std::array<std::vector<uint32_t>,b::kTp> rx;
    uint32_t flags[b::kTp][b::kTp][64]{};
    const uint32_t pitch = M * D / 2;
    uint32_t seed = 37;
    const auto fill = [&](auto& a) {
        for (float& x : a) { seed = seed*1664525u+1013904223u; x = float(seed >> 8u)*0x1p-23f-1.f; }
    };
    std::vector<float> fn(24*H), gamma(D), comb(M*16), post_w(M*4), pre(M*4), base(24);
    fill(fn); fill(gamma); fill(comb); fill(post_w); fill(pre); fill(base);
    for (uint32_t r = 0; r < b::kTp; ++r) {
        p[r].resize(M*D); h[r].resize(M*H); fill(h[r]);
        rx[r].assign(2*b::kTp*pitch,0x7e007e00u);
    }
    ref = h;
    auto tmp = std::make_unique<sp::Scratch>();
    float err = 0;
    // Odd / even / odd epochs (including reuse) with changing payloads and H.
    for (uint32_t e = 57; e < 60; ++e) {
        for (auto& f : p) fill(f);
        const auto off = [&](uint32_t src, uint32_t col) { return ((e & 1u)*b::kTp+src)*pitch+col/2; };
        for (uint32_t t = tiles; t-- > 0;) {
            for (uint32_t src = b::kTp; src-- > 0;) {
                // Replay the flattened pair work assigned to the AR push waves.
                const uint32_t pairs = tile_width / 2;
                for (uint32_t tid = 0; tid < threads; ++tid)
                    for (uint32_t pidx = tid; pidx < M * pairs; pidx += threads) {
                        const uint32_t col = (pidx / pairs) * D + t * tile_width + 2 * (pidx % pairs);
                        const uint32_t pair = vjf::f2h(p[src][col]) | uint32_t(vjf::f2h(p[src][col+1])) << 16;
                        for (auto& bank : rx) bank.at(off(src,col)) = pair;
                    }
                for (auto& peer : flags) peer[src][t] = e;
            }
        }
        const auto* g = (e & 1u) ? gamma.data() : nullptr;
        for (uint32_t r = 0; r < b::kTp; ++r) {
            for (uint32_t t = 0; t < tiles; ++t) {
                tmp->failed[t] = 0;
                for (uint32_t src = 0; src < b::kTp; ++src)
                    tmp->failed[t] |= !vegajet::bar0::epoch_reached(flags[r][src][t],e);
                VJ_CHECK(!tmp->failed[t]);
                for (uint32_t tid = 0; tid < groups * tile_width; ++tid)
                    for (uint32_t m = tid / tile_width; m < M; m += groups) {
                        const uint32_t j = tid % tile_width, c = t*tile_width+j, at = m*D+c;
                        float f = 0, scalar = 0;
                        for (uint32_t src = 0; src < b::kTp; ++src) {
                            f += vjf::h2f(static_cast<uint16_t>(rx[r].at(off(src,at)) >> (16*(j & 1u))));
                            scalar += vjf::h2f(vjf::f2h(p[src][at]));
                        }
                        float old[4], old_ref[4];
                        for (uint32_t k = 0; k < 4; ++k) {
                            old[k] = h[r][m*H+k*D+c]; old_ref[k] = ref[r][m*H+k*D+c];
                        }
                        for (uint32_t k = 0; k < 4; ++k) {
                            const auto* w = comb.data()+m*16+k;
                            const auto pk = post_w[m*4+k];
                            h[r][m*H+k*D+c] = sp::post_update(f,pk,w[0],w[4],w[8],w[12],old[0],old[1],old[2],old[3]);
                            ref[r][m*H+k*D+c] = post(scalar,pk,w,old_ref);
                        }
                    }
            }
            VJ_CHECK(std::memcmp(h[r].data(), ref[r].data(), h[r].size() * sizeof(float)) == 0);
            // Deliberately produce rows in reverse order, then consume them
            // in forward order. Stale/aliased token scratch breaks parity.
            for (uint32_t m = M; m-- > 0;)
                stage(tmp->row[m],tmp->raw[m],h[r].data()+m*H,fn.data(),pre.data()+m*4,true);
            for (uint32_t m = 0; m < M; ++m) {
                sp::RowScratch rs{};
                std::array<float,D> raw;
                stage(rs,raw.data(),ref[r].data()+m*H,fn.data(),pre.data()+m*4,false);
                const auto a = finish(tmp->row[m],tmp->raw[m],base.data(),g,true);
                const auto want = finish(rs,raw.data(),base.data(),g,false);
                err = std::max({err,max_err(a.y,want.y),max_err(a.mix,want.mix)});
                VJ_CHECK(a.bf == want.bf && quant_equal(a,want));
#ifdef VJ_TEST_HC_IDX
                // Fused WGs can arrive in any row order. The independent RMS
                // WG rereads HC in thread-strided order instead of saving raw.
                sp::RowScratch fused{};
                const auto* hp = h[r].data()+m*H;
                const auto* p = pre.data()+m*4;
                for (unsigned j = 0; j < 24; ++j) {
                    const unsigned k = (j*7+m)%24;
                    fused.dot[k] = dot(hp,fn.data()+k*H,H,true);
                    if (!k) fused.x2 = dot(hp,hp,H,true);
                }
                const auto collapse = [&](unsigned c) {
                    return sp::collapse(p[0],p[1],p[2],p[3],hp[c],hp[D+c],hp[2*D+c],hp[3*D+c]);
                };
                for (unsigned c = 0; c < D; ++c) raw[c] = collapse(c);
                fused.inv_rms = 1.f/std::sqrt(dot(raw.data(),raw.data(),D,true)/D+REps);
                for (unsigned tid = 0; tid < b::kThreads; ++tid)
                    for (unsigned c = tid; c < D; c += b::kThreads) raw[c] = collapse(c);
                const auto joined = finish(fused,raw.data(),base.data(),g,true);
                VJ_CHECK(joined.y == a.y && joined.mix == a.mix && joined.bf == a.bf && quant_equal(joined,a));
#endif
                if (!r && !m) {
                    auto broken = a;
                    broken.q1.back().qs[31] ^= 1;
                    VJ_CHECK(!quant_equal(broken,want));
                    VJ_CHECK(!quant_equal(finish(tmp->row[1],tmp->raw[1],base.data(),g,true),want));
                }
            }
        }
        VJ_CHECK(!vegajet::bar0::epoch_reached(e-1,e));
    }
    VJ_CHECK(err <= 1e-5f);
    std::printf("M=%u TP=3 CPU replay: max_abs_err=%g, byte-exact Q8/Q8_1 and BF16\n",M,double(err));
}
} // namespace

namespace vegajet::vmengine {
namespace {
constexpr uint64_t V = 0x100000, B = 0x800000, IO = 0xa000, PAIRS = 0xb000, WORK = 0x44000000;
constexpr uint64_t P = V, HC = V+0x8000, APOST = V+0x1c000, ACOMB = APOST+64, PRE = APOST+128,
                   PREO = APOST+192, POSTO = APOST+256, COMBO = APOST+320, Y = V+0x20000,
                   BF = V+0x26000, Q = V+0x29000, QS = V+0x2b000, Q1 = V+0x2c000;
namespace rv = vjds41routerv2;
namespace rv3 = vjds41routerv3;
namespace attn = vjds41verifyattn;
constexpr uint64_t LG = V+0x30000, IDS = LG+0x800, WEIGHTS = IDS+64, KEFF = WEIGHTS+64;
constexpr uint64_t QH = V+0x32000, KV = V+0x32800, AO = V+0x33000;
constexpr uint64_t kWin = 0x35000000, kUndo = kWin+0x20000, kRopeTable = kWin+0x30000;
constexpr uint64_t kAr = 31, kMix = 32, kOut = 33, kOld = 41, kCausal = 51, kOther = 52;
namespace hb = vjds41headbatch;
constexpr uint64_t kSeed = 93, kHcMixSuper = 94, kHcPreSuper = 95;
constexpr uint64_t kArV2 = 34, kArV3 = 35, kHead = 71, kHeadPrep = 72, kHeadM4 = 73, kHeadM6 = 74;
constexpr uint64_t kLogits = 61, kTop = 62, kLogitsV2 = 63, kTopV2 = 64;
constexpr uint64_t kRope = 65, kCsa = 66, kRopeM = 67, kCsaM = 68, kLogitsV3 = 69, kTopV3 = 70;
constexpr uint64_t rx(uint32_t r) { return 0x10000000ull + r*0x100000ull; }
constexpr uint64_t split_rx(uint32_t r) { return rx(r)+0x80000; }
constexpr uint64_t flag(uint32_t r) { return rx(r)+0xf0000; }
constexpr uint64_t batch_va(uint64_t scalar) { return B+(scalar-V)*b::kMaxM; }
using Schedule = std::array<std::vector<BatchDispatch>,b::kTp>;
struct ZeroHostTempFile {
    char path[48] = "zero-host-engram-XXXXXX";
    int fd = ::mkstemp(path);
    ~ZeroHostTempFile() { if (fd >= 0) { ::close(fd); ::unlink(path); } }
    bool write(const std::vector<uint8_t>& bytes) const {
        return fd >= 0 && ::write(fd, bytes.data(), bytes.size()) == static_cast<ssize_t>(bytes.size());
    }
};
template <class T> void zh_put(std::vector<uint8_t>& bytes, size_t offset, T value) {
    std::memcpy(bytes.data() + offset, &value, sizeof value);
}
uint32_t zh_crc32(const uint8_t* bytes, size_t len) {
    uint32_t crc = 0xffffffffu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= bytes[i];
        for (size_t b = 0; b < 8; ++b) crc = (crc >> 1u) ^ (crc & 1u ? 0xedb88320u : 0u);
    }
    return ~crc;
}
// Two Engram layers (1 and 14), n_cols=24 (ngram 4 x 8 heads), head_dim=256, rows=120.
bool make_zero_host_engram_fixture(ZeroHostTempFile& hash, ZeroHostTempFile& shard,
                                   std::vector<vmds41::EngramSource>* src_out) {
    constexpr uint32_t header = 2048, vocab = 32, rows = 120, cols = 24;
    constexpr size_t col_primes = 112;  // fixed header section offset (vj_engram_iouring.cpp)
    constexpr size_t offsets = col_primes + 4 * vj::kMaxLayers * vj::kMaxHashCols;
    constexpr size_t multipliers = col_primes + 8 * vj::kMaxLayers * vj::kMaxHashCols;
    std::vector<uint8_t> blob(header + vocab * 4);
    std::memcpy(blob.data(), "VJENGTB\0", 8);
    const uint32_t fields[]{1, header, vocab, vocab, 4, 2, 8, 256, cols, rows, 0, 0, 264, 256};
    std::memcpy(blob.data() + 8, fields, sizeof fields);
    std::vector<uint8_t> data(20 * 4096);
    src_out->assign(2, {});
    for (size_t l = 0; l < 2; ++l) {
        const uint32_t layer = l == 0 ? 1u : 14u;
        zh_put(blob, 80 + l * 4, layer);
        zh_put(blob, 96 + l * 4, rows);
        for (uint32_t c = 0; c < cols; ++c) {
            zh_put(blob, col_primes + 4 * l * vj::kMaxHashCols + 4 * c, 5u);
            zh_put(blob, offsets + 4 * l * vj::kMaxHashCols + 4 * c, 5u * c);
        }
        for (size_t k = 0; k < 4; ++k)
            zh_put(blob, multipliers + 8 * (l * vj::kMaxNgram + k), uint64_t(3 + 2 * k + 6 * l));
        const size_t w = (1 + l * 9) * 4096, s = w + 8 * 4096;
        (*src_out)[l] = {layer, shard.path, w, s, rows};
        for (size_t r = 0; r < rows; ++r) {
            for (size_t d = 0; d < 256; ++d)
                data[w + r * 256 + d] = uint8_t(16 + (r * 41 + d * 17 + l) % 103);
            for (size_t b = 0; b < 8; ++b)
                data[s + r * 8 + b] = uint8_t(126 + (r + b + l) % 4);
        }
    }
    for (uint32_t i = 0; i < vocab; ++i) zh_put(blob, header + i * 4u, i);
    zh_put(blob, header - 24, uint64_t(header));
    zh_put(blob, header - 16, vocab * 4u);
    zh_put(blob, header - 12, zh_crc32(blob.data() + header, vocab * 4u));
    return hash.write(blob) && shard.write(data);
}
struct Capture final : MockBackend {
    Capture() : MockBackend(3,4096,[](const auto&) { return 0; }) {}
    bool computes() const override { return true; }
    bool track_uploads = false;
    bool zero_host_mode = false;
    std::array<size_t, b::kTp> bytes{};
    std::array<std::map<uint64_t, std::vector<uint8_t>>, b::kTp> images;
    std::array<size_t, b::kTp> shared_bytes{};
    std::vector<std::vector<uint8_t>> shared_payloads;
    std::array<std::map<uint64_t, size_t>, b::kTp> chunk_sizes;
    std::array<std::map<uint64_t, size_t>, b::kTp> chunk_reuse;
    std::array<std::vector<bool>, b::kTp> chunk_reuse_events;
    std::array<std::vector<size_t>, b::kTp> chunk_order;
    bool upload(uint32_t rank, uint64_t va, const void* src, size_t n, std::string* why) override {
        if (!track_uploads) return MockBackend::upload(rank, va, src, n, why);
        VJ_CHECK(va && n && src);
        bytes[rank] += n;
        auto p = static_cast<const uint8_t*>(src);
        images[rank][va].assign(p, p + n);
        return true;
    }
    bool upload_many_same(const SharedUpload* dsts, size_t n, const void* src, size_t bytes_in,
                          std::string* why) override {
        if (!zero_host_mode) {
            for (size_t i = 0; i < n; ++i)
                if (!upload(dsts[i].rank, dsts[i].va, src, bytes_in, why)) return false;
            return true;
        }
        VJ_CHECK(dsts && n == b::kTp && src && bytes_in);
        shared_bytes[0] += bytes_in;
        const auto* p = static_cast<const uint8_t*>(src);
        shared_payloads.emplace_back(p, p + bytes_in);
        for (size_t i = 0; i < n; ++i) {
            VJ_CHECK(dsts[i].rank < b::kTp && dsts[i].va);
            bytes[dsts[i].rank] += bytes_in;
            images[dsts[i].rank][dsts[i].va].assign(p, p + bytes_in);
        }
        return true;
    }
    bool zero_host_submit(uint32_t rank, const std::vector<BatchDispatch>& ds, uint64_t key,
                          std::vector<VerifyAqlReport>* reports, double* preflight_ms, std::string*) {
        VJ_CHECK(ds.size() <= preflight_guards::kAqlVerifyChunkCapPackets);
        (void)preflight_ms;
        std::vector<kfd::AqlPrebakedDispatch> spec(ds.size());
        for (size_t i = 0; i < ds.size(); ++i) {
            spec[i].kernargs = ds[i].kernarg; spec[i].kernarg_bytes = ds[i].kernarg_bytes;
            spec[i].barrier = ds[i].barrier; spec[i].system_collective = ds[i].system_collective;
        }
        const auto heads = kfd::prebaked_dispatch_headers(spec.data(), spec.size(), true);
        for (size_t i = 0; i < heads.size(); ++i) {
            const auto scope = ds[i].bar0_collective ? kfd::kFenceScopeSystem : kfd::kFenceScopeAgent;
            VJ_CHECK(heads[i] == kfd::make_aql_header(kfd::kPacketTypeKernelDispatch, true, scope, scope));
        }
        auto& sizes = chunk_sizes[rank];
        auto it = sizes.find(key);
        const bool reused = it != sizes.end() && it->second == ds.size();
        if (!reused) sizes[key] = ds.size();
        if (reused) ++chunk_reuse[rank][key];
        chunk_reuse_events[rank].push_back(reused);
        chunk_order[rank].push_back(ds.size());
        if (reports) reports->push_back({rank, ds.size(), kfd::PrebakedStatus::Submitted, reused, true, {}});
        for (const auto& d : ds) {
            if (d.kernel_object == 0xee0f) {
                VJ_CHECK(d.kernarg_bytes == sizeof(vjds41seed::Q8Args) && d.barrier && !d.system_collective);
                vjds41seed::Q8Args a{};
                std::memcpy(&a, d.kernarg, sizeof a);
                VJ_CHECK(a.cols == 5120u && a.streams == 4u && a.q8 && a.hc && a.premix && !a.res && !a.x);
                VJ_CHECK(d.grid_y == 6u || d.grid_y == 2u || d.grid_y == 3u || d.grid_y == 4u || d.grid_y == 5u);
            } else if (d.kernel_object == 0xee1f) {
                VJ_CHECK(d.kernarg_bytes == sizeof(vjds41seed::EngramRawArgs) && d.barrier && !d.system_collective);
                vjds41seed::EngramRawArgs a{};
                std::memcpy(&a, d.kernarg, sizeof a);
                VJ_CHECK(a.src && a.dst && a.cols == 24u && a.dim == 256u && a.row_bytes == 264u);
                VJ_CHECK(d.grid_x == a.cols * 256u && d.grid_y == a.M);
            }
        }
        packets[rank].insert(packets[rank].end(), ds.begin(), ds.end());
        return true;
    }
    bool submit_batch_dispatches_verify_chunk(uint32_t rank, const std::vector<BatchDispatch>& ds,
                                              uint64_t key, std::string* why) override {
        if (!zero_host_mode) return submit_batch_dispatches_verify(rank, ds, why);
        return zero_host_submit(rank, ds, key, nullptr, nullptr, why);
    }
    bool submit_batch_dispatches_verify_chunk_profiled(uint32_t rank, const std::vector<BatchDispatch>& ds,
            uint64_t key, std::vector<VerifyAqlReport>& reports, double& preflight_ms,
            std::string* why) override {
        if (!zero_host_mode) return submit_batch_dispatches_verify(rank, ds, why);
        return zero_host_submit(rank, ds, key, &reports, &preflight_ms, why);
    }
    bool download(uint32_t, void* dst, uint64_t va, size_t n, std::string*) override {
        VJ_CHECK(va == IO || va == PAIRS);
        std::memset(dst,0,n);
        return true;
    }
    bool wait(uint32_t, std::string*) override { return true; }
    bool submit_batch_dispatches_verify(uint32_t rank,const std::vector<BatchDispatch>& ds,std::string*) override {
        VJ_CHECK(ds.size() <= preflight_guards::kAqlVerifyChunkCapPackets);
        std::vector<kfd::AqlPrebakedDispatch> spec(ds.size());
        for (size_t i = 0; i < ds.size(); ++i) {
            spec[i].kernargs = ds[i].kernarg; spec[i].kernarg_bytes = ds[i].kernarg_bytes;
            spec[i].barrier = ds[i].barrier; spec[i].system_collective = ds[i].system_collective;
        }
        const auto heads = kfd::prebaked_dispatch_headers(spec.data(),spec.size(),true);
        for (size_t i = 0; i < heads.size(); ++i) {
            const auto scope = ds[i].bar0_collective ? kfd::kFenceScopeSystem : kfd::kFenceScopeAgent;
            VJ_CHECK(heads[i] == kfd::make_aql_header(kfd::kPacketTypeKernelDispatch,true,scope,scope));
        }
        for (const auto& d : ds) {
            if (d.kernel_object != kSeed) continue;
            VJ_CHECK(track_uploads && d.kernarg_bytes == sizeof(vjds41seed::Args) && d.barrier && !d.system_collective);
            vjds41seed::Args a;
            std::memcpy(&a, d.kernarg, sizeof a);
            auto& image = images[rank];
            const size_t row = a.cols * 4;
            VJ_CHECK(image.at(a.x).size() == d.grid_y * row);
            image[a.res].assign(d.grid_y * row, 0);
            image[a.hc].resize(d.grid_y * row * a.streams);
            image[a.premix].resize(d.grid_y * 16);
            for (uint32_t m = 0; m < d.grid_y; ++m) {
                for (uint32_t h = 0; h < a.streams; ++h)
                    std::memcpy(image[a.hc].data() + (m * a.streams + h) * row, image[a.x].data() + m * row, row);
                for (uint32_t h = 0; h < 4; ++h) {
                    const uint32_t v = vjds41seed::premix_word(h);
                    std::memcpy(image[a.premix].data() + m * 16 + h * 4, &v, 4);
                }
            }
        }
        packets[rank].insert(packets[rank].end(),ds.begin(),ds.end());
        return true;
    }
    Schedule packets;
};

template <class A> A unpack(const BatchDispatch& d) {
    VJ_CHECK(d.kernarg_bytes == sizeof(A));
    A a;
    std::memcpy(&a,d.kernarg,sizeof a);
    return a;
}

void same_schedule(const Schedule& a, const Schedule& ref) {
    for (uint32_t t = 0; t < b::kTp; ++t) {
        VJ_CHECK(a[t].size() == ref[t].size());
        for (size_t i = 0; i < a[t].size(); ++i) {
            const auto& d = a[t][i]; const auto& r = ref[t][i];
            VJ_CHECK(d.kernel_object == r.kernel_object && d.grid_x == r.grid_x && d.grid_y == r.grid_y && d.wg_x == r.wg_x &&
                     d.barrier == r.barrier && d.bar0_epoch == r.bar0_epoch && d.bar0_va == r.bar0_va &&
                     d.bar0_tiles == r.bar0_tiles && d.bar0_collective == r.bar0_collective &&
                     d.system_collective == r.system_collective && d.kernarg_bytes == r.kernarg_bytes &&
                     std::memcmp(d.kernarg,r.kernarg,d.kernarg_bytes) == 0);
        }
    }
}
} // namespace

struct Ds41VerifyArPostSplitTest {
    static auto run(uint32_t M, bool host_fast, bool missing_object = false,
                    bool wave30b = false, bool missing_head = false, bool indexer = false,
                    bool super_mode = false, bool cache_case = false, bool sol_mode = false,
                    bool zero_host = false, bool bf16_zero_host = false) {
        if (indexer) ::setenv("VJ_DS41_FAST_MISC","1",1);
        // Exercise the new lever independently and with fast verify planning.
        ::setenv("VJ_DS41_FAST_VERIFY",indexer || M % 2 ? "1" : "0",1);
        ::unsetenv("VJ_DS41_VERIFY_BATCH_BOUNDARY");
        ::unsetenv("VJ_DS41_VERIFY_BATCH_ROUTER");
        ::setenv("VJ_DS41_VERIFY_HOST_FAST",host_fast ? "1" : "0",1);
        ::setenv("VJ_DS41_VERIFY_MRI",host_fast && !wave30b ? "1" : "0",1);
        if (zero_host) {
            ::setenv("VJ_DS41_VERIFY_ZERO_HOST", "1", 1);
            ::setenv("VJ_DS41_VERIFY_TEMPLATE_CACHE", "1", 1);
            ::setenv("VJ_DS41_VERIFY_ENGRAM_ASYNC", "1", 1);
        } else {
            ::unsetenv("VJ_DS41_VERIFY_ZERO_HOST");
        }
        VmEngine e;
        auto be = std::make_shared<Capture>();
        e.be_ = be;
        char file[] = "verify-split-emb-XXXXXX";
        e.emb_fd_ = ::mkstemp(file);
        VJ_CHECK(e.emb_fd_ >= 0);
        ::unlink(file);
        const float emb[] = {42.f, -0.f, -1.5f, 0x1p-120f};
        e.emb_rows_ = zero_host ? 8u : 1u;
        e.emb_cols_ = zero_host ? 5120u : cache_case ? 4 : 1;
        if (zero_host) {
            if (bf16_zero_host) {
                e.emb_type_ = static_cast<uint32_t>(quant::DiskQuantType::BF16);
                e.emb_rb_ = e.emb_cols_ * 2u;
                std::vector<uint8_t> raw(size_t(e.emb_rows_) * e.emb_rb_);
                for (size_t i = 0; i < raw.size() / 2u; ++i) {
                    const uint16_t h = uint16_t(0x3c00u + ((i * 131u + 17u) % 0x0400u));
                    raw[2u * i] = static_cast<uint8_t>(h & 0xffu);
                    raw[2u * i + 1u] = static_cast<uint8_t>(h >> 8u);
                }
                VJ_CHECK(::write(e.emb_fd_, raw.data(), raw.size()) == static_cast<ssize_t>(raw.size()));
            } else {
                e.emb_type_ = static_cast<uint32_t>(quant::DiskQuantType::Q8_0);
                e.emb_rb_ = (e.emb_cols_ / 32u) * 34u;
                std::vector<uint8_t> q8(size_t(e.emb_rows_) * e.emb_rb_);
                for (size_t i = 0; i < q8.size(); ++i) q8[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xffu);
                for (size_t b = 0; b < q8.size(); b += 34) q8[b + 1] = uint8_t(0x3c + (b / 34) % 4);
                VJ_CHECK(::write(e.emb_fd_, q8.data(), q8.size()) == static_cast<ssize_t>(q8.size()));
            }
        } else {
            e.emb_rb_ = e.emb_cols_ * 4; e.emb_type_ = 0;
            VJ_CHECK(::write(e.emb_fd_,emb,e.emb_rb_) == static_cast<ssize_t>(e.emb_rb_));
        }
        e.plan_hc_ = 4;
        be->track_uploads = cache_case;
        e.plan_.n_layers = L;
        Replica r;
        r.ranks = {0,1,2}; r.st.resize(3);
        for (uint32_t t = 0; t < b::kTp; ++t) {
            auto& s = r.st[t];
            s.ds41_verify = s.hy4_hybrid = s.hy4_verify = s.batch_eligible = true;
            s.batch_M = b::kMaxM; s.values = V; s.values_bytes = 0x44000; s.batch_values = B;
            s.ds41_verify_layout.bytes_per_token = s.values_bytes;
            s.io = IO; s.batch_toks_va = PAIRS; s.batch_k.memcpy_u32 = 91;
            s.ds41_verify_k = {{sp::kArKernel,kAr},{sp::kArV2Kernel,kArV2},{sp::kArV3Kernel,kArV3},{sp::kMixKernel,kMix},{sp::kCollapseKernel,kOut},
                               {rv::kLogitsSymbol,kLogitsV2},{rv::kTop6Symbol,kTopV2},
                               {rv3::kLogitsSymbol,kLogitsV3},{rv3::kTop6Symbol,kTopV3},
                               {attn::kRopeRingMSymbol,kRopeM},{attn::kCsaAttnMSymbol,kCsaM}};
            if (zero_host) {
                s.ds41_verify_k[bf16_zero_host ? vjds41seed::kBf16Symbol : vjds41seed::kQ8Symbol] = 0xee0f;
                s.ds41_verify_k[vjds41seed::kEngramRawSymbol] = 0xee1f;
                s.ds41_verify_k[vjds41seed::kSymbol] = 0xee2f;
                s.ds41_seed_src_va = V + 0x80000u;
                s.ds41_seed_src_bytes = uint64_t(6) * std::max<uint64_t>(e.emb_rb_, e.emb_cols_ * 4u);
                s.ds41_engram_raw_stride = uint64_t(6) * 24u * 264u;
                s.ds41_engram_raw_bytes = s.ds41_engram_raw_stride * 2u;
                s.ds41_engram_raw_va = V + 0x90000u;
            }
            s.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>();
            s.rx = rx(t); s.flag = flag(t); s.rx_bytes = split_rx(t)-rx(t);
            s.ds41_verify_boundary_rx = split_rx(t); s.ds41_verify_split_scratch = WORK;
            if (indexer) {
                s.ds41_verify_arrivals = WORK+0x200000;
                s.ds41_verify_k[sp::kCombined] = 80;
                s.ds41_verify_k[sp::kPreStream] = 85;
                s.ds41_verify_k[sp::kSuperCombined] = kHcMixSuper;
                s.ds41_verify_k[sp::kSuperPre] = kHcPreSuper;
                s.ds41_verify_k[vjsol::hc] = 96;
                s.ds41_verify_k[vjsol::pre] = 97;
                s.ds41_verify_k["vj_ds41_verify_hc_pre"] = 86;
                for (unsigned j = 0; j < 4; ++j) s.ds41_verify_k[vjidx::symbols[j]] = 81+j;
            }
        }
        if (missing_object) {
            r.st[1].ds41_verify_k.erase(sp::kCollapseKernel);
            r.st[2].ds41_verify_k.erase(rv::kTop6Symbol);
            r.st[1].ds41_verify_k.erase(rv3::kTop6Symbol);
        }
        const auto span = [](uint64_t va, uint64_t n) { return ds41rows::Span{va,n,va-V}; };
        std::string why;
        for (uint32_t l = 0; l < L; ++l) {
            // Layers with a materialized FP32 collapse output feed the router.
            std::vector<const char*> tags{"causal"};
            // One real RoPE/CSA pair shares a cached run with split AR and router V2.
            if (l == 1 && !indexer && !zero_host) tags.insert(tags.end(), {vmds41::kTagCsaRopeRingFused,vmds41::kTagCsaAttn});
            if (indexer) {
                tags.push_back(vmds41::kTagHcPreFused);
                if (l < 4) tags.push_back(vmds41::kTagCsaPool);
                if (l == 1) tags.push_back(vmds41::kTagCsaRopeRingFused);
                if (l < 16) tags.push_back(vmds41::kTagCsaFp4);
                if (l < 8) tags.insert(tags.end(), {vmds41::kTagCsaScore,vmds41::kTagCsaSelect});
                if (l == 1) tags.push_back(vmds41::kTagCsaAttn);
            }
            tags.push_back(vmds41::kTagHcBoundaryFused);
            if (l % 3) tags.insert(tags.end(), {vmds41::kTagRouterLogits,vmds41::kTagRouter});
            tags.push_back("other_ar");
            for (const char* tag : tags) {
                auto& launch = e.plan_.launches.emplace_back();
                launch.layer = l; launch.tag = tag; launch.kernel = vmplan::Kernel::Ds41Aux; launch.ops = {vm::RmsF32};
                const uint32_t li = e.plan_.launches.size()-1;
                const bool hc = launch.tag == vmds41::kTagHcBoundaryFused, ar = launch.tag == "other_ar";
                const bool logits = launch.tag == vmds41::kTagRouterLogits, router = launch.tag == vmds41::kTagRouter;
                const bool rope = launch.tag == vmds41::kTagCsaRopeRingFused, csa = launch.tag == vmds41::kTagCsaAttn;
                for (uint32_t t = 0; t < b::kTp; ++t) {
                    auto& s = r.st[t];
                    s.op_launch.push_back(li);
                    auto& op = s.prog_host.emplace_back();
                    op.opcode = vm::RmsF32; op.flags = vm::BarrierAfter;
                    auto& spans = s.ds41_verify_layout.launches.emplace_back();
                    vmling::Dispatch d;
                    uint32_t ep = UINT32_MAX;
                    if (hc) {
                        vmds41::HcBoundaryIn h{};
                        h.dim = D; h.mega = true; h.me = t; h.rx = rx(t); h.flag = flag(t);
                        for (uint32_t j = 0; j < b::kTp; ++j) { h.peer_rx[j] = rx(j); h.peer_flag[j] = flag(j); }
                        h.scratch = WORK+0x100000; h.scratch_bytes = mg::kScratchBytes; h.status = IO+offsetof(IoBlock,status);
                        h.partial = P; h.partial_bytes = 4*D; h.hc = HC; h.hc_bytes = 16*D;
                        h.ar_post = APOST; h.ar_comb = ACOMB; h.pre_in = PRE; h.pre_out = PREO; h.post_out = POSTO;
                        h.comb_out = COMBO; h.ar_post_bytes = h.pre_in_bytes = h.pre_out_bytes = h.post_out_bytes = 16;
                        h.ar_comb_bytes = h.comb_out_bytes = 64;
                        h.hc_fn = 0x21000000; h.hc_scale = 0x22000000; h.hc_base = 0x23000000;
                        if (l % 2) h.norm_w = 0x24000000;
                        spans = {span(P,4*D),span(HC,16*D),span(APOST,16),span(ACOMB,64),span(PRE,16),
                                 span(PREO,16),span(POSTO,16),span(COMBO,64)};
                        if (l % 3) {
                            h.flags = 15u;
                            h.y = Y; h.y_bytes = 4*D; h.ybf16 = BF; h.ybf16_bytes = 2*D;
                            h.yq8 = Q; h.yq8_bytes = D; h.yq8s = QS; h.yq8s_bytes = D/8;
                            h.yq1 = Q1; h.yq1_bytes = D/32*36;
                            for (auto v : {span(Y,4*D),span(BF,2*D),span(Q,D),span(QS,D/8),span(Q1,D/32*36)}) spans.push_back(v);
                        }
                        VJ_CHECK(vmds41::pack_hc_boundary_fused(h,&d,&ep,&why));
                    } else if (launch.tag == vmds41::kTagHcPreFused) {
                        vmds41::HcPreFusedIn h{};
                        h.x = HC; h.x_bytes = 16*D; h.dim = D; h.flags = vmds41::kHcPreOutF32;
                        h.hc_fn = 0x21000000; h.hc_scale = 0x22000000; h.hc_base = 0x23000000;
                        h.pre_in = PRE; h.pre = PREO; h.post = POSTO; h.comb = COMBO;
                        h.pre_in_bytes = h.pre_bytes = h.post_bytes = 16; h.comb_bytes = 64;
                        h.y = Y; h.y_bytes = 4*D; h.status = WORK+0x200000;
                        h.scratch = WORK+0x100000; h.scratch_bytes = vmds41::kHcPreFastScratchBytes;
                        spans = {span(HC,16*D),span(PRE,16),span(PREO,16),span(POSTO,16),span(COMBO,64),span(Y,4*D)};
                        VJ_CHECK(vmds41::pack_hc_pre_fused(h,&d,&why));
                    } else if (launch.tag == vmds41::kTagCsaPool) {
                        uint32_t off;
                        VJ_CHECK(vmds41::pack_pool({P,0,kRopeTable,0,Y,2048,2048,0,0,1,512},&d,&off,&why));
                        s.pos_patches.push_back({s.standalone.size(),off});
                        spans = {span(P,2048),span(Y,2048)};
                    } else if (launch.tag == vmds41::kTagCsaFp4) {
                        uint32_t off;
                        VJ_CHECK(vmds41::pack_fp4_row({Y,P,2048,2048,4,128},&d,&off,&why));
                        spans = {span(Y,2048),span(P,2048)};
                    } else if (launch.tag == vmds41::kTagCsaScore) {
                        uint32_t off;
                        VJ_CHECK(vmds41::pack_idx_score({P,kWin,LG,Y,128*512,512,128,4,128},&d,&off,&why));
                        s.pos_patches.push_back({s.standalone.size(),off,1,2});
                        spans = {span(P,2048),span(LG,16),span(Y,512)};
                    } else if (launch.tag == vmds41::kTagCsaSelect) {
                        uint32_t off;
                        VJ_CHECK(vmds41::pack_idx_select({Y,kUndo,0,512,2048},&d,&off,&why));
                        s.ds41_tok_state[kUndo] = {int(l),2048};
                        s.ds41_tok_state_va[kUndo] = kUndo+0x8000;
                        s.pos_patches.push_back({s.standalone.size(),off,1,2});
                        spans = {span(Y,512)};
                    } else if (logits) {
                        vmds41::RouterLogitsIn in{};
                        in.x = Y; in.x_bytes = 4*D; in.y = LG; in.y_bytes = rv::kLogitsStride*4;
                        in.w = 0x25000000; in.status = IO+offsetof(IoBlock,status);
                        in.w_bf16 = l % 2; in.fast = !in.w_bf16;
                        in.dim = D; in.rows = rv::kRows; in.w_bytes = (in.w_bf16 ? 2 : 4)*D*rv::kRows;
                        VJ_CHECK(vmds41::pack_router_logits(in,&d,&why));
                        spans = {span(Y,4*D),span(LG,in.y_bytes)};
                    } else if (router) {
                        vmds41::RouterIn in{};
                        in.n_experts = rv::kRows; in.top_k = 6; in.logits = LG; in.logits_bytes = rv::kLogitsStride*4;
                        in.bias = 0x26000000; in.ids = IDS; in.weights = WEIGHTS; in.ids_bytes = in.weights_bytes = 24;
                        if (l == L - 2) {
                            in.max_experts = 4; in.top_p = 0.8f; in.min_k = 2; in.renorm_after_top_p = 1;
                        }
                        in.k_eff = l % 2 ? KEFF : 0x27000000;
                        s.ds41_keff_scratch[l] = {0x27000000,256};
                        VJ_CHECK(vmds41::pack_router(in,&d,&why));
                        spans = {span(LG,in.logits_bytes),span(IDS,24),span(WEIGHTS,24),span(KEFF,4)};
                    } else if (rope) {
                        vmds41::RopeRingFusedIn in{};
                        in.rope.n = 2;
                        for (auto i : {0u,1u}) {
                            auto& x = in.rope.t[i];
                            x.x = i ? KV : QH; x.x_bytes = 2048; x.table = kRopeTable;
                            x.rows = 1; x.dim = 512; x.sign = 1;
                        }
                        in.ring_dst = kWin; in.ring_dst_bytes = attn::kSlots*attn::kWinBytes;
                        in.m = 1; in.D = 512; in.ring_slots = attn::kSlots; in.fmt = vmds41::kFmtFp8E4m3; in.ring_task = 1;
                        uint32_t offsets[vjds41spec::kRopeMultiMax]{}, start = 0;
                        VJ_CHECK(vmds41::pack_rope_ring_fused(in,&d,offsets,&start,&why));
                        for (auto off : {offsets[0],offsets[1],start}) s.pos_patches.push_back({s.standalone.size(),off});
                        spans = {span(QH,2048),span(KV,2048)};
                        s.ds41_undo.emplace(li,ds41rows::CircularWrite{kWin,kUndo,attn::kSlots,attn::kWinBytes});
                    } else if (csa) {
                        vmds41::CsaAttnIn in{};
                        in.qh = QH; in.qh_bytes = 2048; in.oq = AO; in.oq_bytes = 65536;
                        in.local_heads = 1; in.n_sel = 0;
                        in.win = kWin; in.rope = kRopeTable; in.status = IO+offsetof(IoBlock,status);
                        in.cmp = kWin+0x40000; in.sel = kWin+0x41000; in.sink = kRopeTable+256;
                        uint32_t off = 0;
                        VJ_CHECK(vmds41::pack_csa_attn(in,&d,&off,&why));
                        s.pos_patches.push_back({s.standalone.size(),off});
                        spans = {span(QH,2048),span(AO,65536)};
                    } else {
                        d.grid_x = d.wg_x = 256; d.kernarg_bytes = 8; d.args.assign(8,0);
                        if (ar) ep = 0;
                        else if (!l) s.ds41_undo.emplace(li,ds41rows::CircularWrite{0x31000000,0x32000000,8,4});
                    }
                    if (ep != UINT32_MAX) s.ar_epoch_mirror_host.push_back({s.standalone.size(),ep});
                    auto& sd = s.standalone.emplace_back();
                    sd.launch = li;
                    sd.kernel_object = hc ? kOld : logits ? kLogits : router ? kTop : rope ? kRope : csa ? kCsa : ar ? kOther : kCausal;
                    sd.symbol = d.symbol; sd.grid_x = d.grid_x; sd.grid_y = d.grid_y;
                    sd.wg_x = d.wg_x; sd.kernarg_bytes = d.kernarg_bytes;
                    sd.bar0_epoch_off = ep; sd.bar0_ar_tiles = hc ? D/mg::kTile : ar ? 1u : 0u; sd.bar0_va = hc || ar ? P : 0;
                    s.standalone_args->push_back(std::move(d.args));
                }
            }
        }
        for (auto& s : r.st) s.body_op_end = {static_cast<uint32_t>(s.prog_host.size())};

        if (wave30b) {
            const uint32_t li = e.plan_.launches.size();
            auto& launch = e.plan_.launches.emplace_back();
            launch.layer = -1;
            launch.tag = vmds41::kTagHead;
            launch.kernel = vmplan::Kernel::Ds41Head;
            launch.ops = {vm::RmsF32};
            for (uint32_t t = 0; t < b::kTp; ++t) {
                auto& s = r.st[t];
                s.head_sharded = s.has_device_tropical_argmax = true;
                s.ds41_head_batch_activation = 0x40000000;
                s.ds41_head_batch_part = 0x41000000;
                s.ds41_head_batch_bar = 0x42000000;
                s.ds41_head_batch_cus = 60;
                s.argmax_flag_va = flag(t) + kfd::kArFlagGpuBytes - 256;
                s.ds41_verify_k.emplace(hb::kPrepSymbol, kHeadPrep);
                s.ds41_verify_k.emplace(hb::kM4Symbol, kHeadM4);
                s.ds41_verify_k.emplace(hb::kM6Symbol, kHeadM6);
                if (missing_head && t == 1) s.ds41_verify_k.erase(hb::kPrepSymbol);
                s.op_launch.push_back(li);
                s.prog_host.emplace_back().opcode = vm::RmsF32;
                s.ds41_verify_layout.launches.push_back({span(Y, 4*D)});
                vmds41::HeadIn in{};
                in.x = Y; in.x_bytes = 4*D;
                in.w = 0x43000000; in.ws = 0x44000000;
                in.part = 0x45000000; in.part_bytes = 360*8;
                in.bar = 0x46000000; in.out_next = IO + offsetof(IoBlock,next);
                in.status = IO + offsetof(IoBlock,status);
                in.dim = D; in.rows = 43094; in.row0 = t*in.rows;
                in.tp_n = b::kTp; in.me = t; in.epoch = 1;
                for (uint32_t j = 0; j < b::kTp; ++j) {
                    in.peer_pair[j] = flag(j) + kfd::kArFlagGpuBytes - 512;
                    in.peer_flag[j] = flag(j) + kfd::kArFlagGpuBytes - 256;
                }
                vmling::Dispatch d;
                VJ_CHECK(vmds41::pack_head(in, &d, &why));
                s.handoff_patch.push_back({0, s.standalone.size(), offsetof(vjds41spec::HeadArgs,epoch)});
                auto& sd = s.standalone.emplace_back();
                sd.launch = li; sd.kernel_object = kHead; sd.symbol = d.symbol;
                sd.grid_x = d.grid_x; sd.grid_y = d.grid_y; sd.wg_x = d.wg_x;
                sd.kernarg_bytes = d.kernarg_bytes;
                sd.bar0_tropical = 1; sd.bar0_va = in.peer_pair[t];
                s.standalone_args->push_back(std::move(d.args));
            }
        }

        constexpr size_t windows = 10;
        if (cache_case) {
            const uint64_t inputs[] = {V+0x40000, V+0x41000, V+0x42000, V+0x43000};
            for (auto& s : r.st) {
                if (zero_host) {
                    s.x_va = 0; s.res_va = 0;
                    s.hc_va = V + 0x40000u; s.premix0_va = V + 0x54000u;
                    s.ds41_verify_layout.external = {span(s.hc_va, 4ull * e.emb_cols_ * 4u),
                                                     span(s.premix0_va, 16u)};
                } else {
                    s.x_va = inputs[0]; s.res_va = inputs[1]; s.hc_va = inputs[2]; s.premix0_va = inputs[3];
                    s.ds41_verify_layout.external = {span(inputs[0],16),span(inputs[1],16),span(inputs[2],64),span(inputs[3],16)};
                }
                s.ds41_verify_k[vjds41seed::kSymbol] = zero_host ? 0xee2f : kSeed;
                s.ar_host.resize(1); // unused template slot; all collectives are by-value
                s.ar_host[0].rows = D;
                s.ar_host[0].reserved[0] = vmar::kArFlagFp16Wire;
                s.batch_ar_va = WORK+0x300000;
            }
            e.opt_.cache_policy |= 0x40000000u; // FP16 wire metadata for the unused AR slot
            ::setenv("VJ_DS41_VERIFY_AR_POST_SPLIT","1",1);
            ::setenv("VJ_DS41_VERIFY_BATCH_ATTN","1",1);
            ::setenv("VJ_DS41_VERIFY_BATCH_ATTN_LONG","1",1);
            const auto collect = [&](uint32_t pos, uint32_t m, bool cache, bool warm) {
                ::setenv("VJ_DS41_VERIFY_TEMPLATE_CACHE", cache ? "1" : "0",1);
                ::setenv("VJ_DS41_VERIFY_MRI", warm ? "1" : "0",1);
                for (auto& s : r.st) { s.epoch = pos*1000; s.handoff_epoch = 0; }
                be->packets = {}; be->images = {}; be->bytes = {};
                if (zero_host) {
                    be->shared_bytes.fill(0);
                    be->shared_payloads.clear();
                    for (uint32_t t = 0; t < b::kTp; ++t) {
                        be->chunk_reuse_events[t].clear();
                        be->chunk_order[t].clear();
                    }
                }
                int32_t toks[b::kMaxM]{}, preds[b::kMaxM]{};
                if (zero_host)
                    for (uint32_t j = 0; j < m; ++j) toks[j] = int32_t((pos + j) % e.emb_rows_);
                const bool ok = e.prefill_chunk(r,toks,pos,m,&why,preds,true);
                if (!ok) std::fprintf(stderr, "zero-host prefill_chunk: %s\n", why.c_str());
                VJ_CHECK(ok);
                return be->packets;
            };
            if (zero_host) {
                ::unsetenv("VJ_DS41_VERIFY_EN_HIT_UNIFIED");  // default (ready batch -> single submission)
                ZeroHostTempFile hash, shard;
                std::vector<vmds41::EngramSource> esrc;
                VJ_CHECK(make_zero_host_engram_fixture(hash, shard, &esrc));
                e.opt_.ds41_engram_sources = esrc;
                e.ds41_en_ = std::make_unique<vmds41::EngramHost>();
                vmds41::EngramHostConfig ecfg;
                ecfg.max_batch = b::kMaxM;
                ecfg.lru_bytes = 0;
                std::string ewhy;
                VJ_CHECK(e.ds41_en_->open(hash.path, esrc, &ewhy, ecfg));
                const uint64_t en_va[2] = {V + 0x60000u, V + 0x68000u};
                for (auto& s : r.st) {
                    s.ds41_en_va = {{1, en_va[0]}, {14, en_va[1]}};
                    s.ds41_verify_layout.external.push_back(span(en_va[0], 24ull * 256u * 4u));
                    s.ds41_verify_layout.external.push_back(span(en_va[1], 24ull * 256u * 4u));
                }
                be->zero_host_mode = true;
                be->track_uploads = true;
                // Setup must build raw seed + Engram packets without reading a token,
                // uploading, submitting, or consuming either collective epoch stream.
                for (auto& s : r.st) { s.epoch = UINT32_MAX - 2; s.handoff_epoch = 37; }
                e.prewarm_ds41_verify(r);
                VJ_CHECK(r.ds41_verify_templates && be->shared_payloads.empty());
                for (uint32_t t = 0; t < b::kTp; ++t) {
                    VJ_CHECK(r.st[t].epoch == UINT32_MAX - 2 && r.st[t].handoff_epoch == 37);
                    VJ_CHECK(!be->bytes[t] && be->packets[t].empty() && be->chunk_order[t].empty());
                }
                // Even first use of each width must be a pure hit (template_builds=0).
                for (uint32_t m = 2u; m <= 6u; ++m) (void)collect(44u, m, true, true);
                // Ready Engram batch (every row already reaped / LRU hit): one verify submission, no staged
                // Engram split (VJ_DS41_VERIFY_EN_HIT_UNIFIED default on).
                (void)collect(44u, 6u, true, true);
                for (uint32_t t = 0; t < b::kTp; ++t) VJ_CHECK(be->chunk_order[t].size() == 1u);
                // The staged split below is the path a batch with outstanding NVMe reads takes; the fixture's
                // reads complete synchronously, so force it with the kill switch.
                ::setenv("VJ_DS41_VERIFY_EN_HIT_UNIFIED", "0", 1);
                // M=6 3-chunk async Engram: each chunk owns an independent reusable cache entry.
                for (uint32_t t = 0; t < b::kTp; ++t) {
                    be->chunk_sizes[t].clear();
                    be->chunk_reuse[t].clear();
                }
                (void)collect(44u, 6u, true, false);
                for (uint32_t t = 0; t < b::kTp; ++t) {
                    VJ_CHECK(be->chunk_order[t].size() == 3u);
                    VJ_CHECK(be->chunk_sizes[t].size() == 3u);
                    for (bool r : be->chunk_reuse_events[t]) VJ_CHECK(!r);
                    VJ_CHECK(be->chunk_order[t][0] > 0 && be->chunk_order[t][1] > 0 && be->chunk_order[t][2] > 0);
                }
                const auto replay = collect(44u, 6u, true, true);
                for (uint32_t t = 0; t < b::kTp; ++t) {
                    VJ_CHECK(be->chunk_order[t].size() == 3u && be->chunk_reuse_events[t].size() == 3u);
                    for (bool r : be->chunk_reuse_events[t]) VJ_CHECK(r);
                    VJ_CHECK(be->chunk_sizes[t].size() == 3u);
                    VJ_CHECK(be->chunk_order[t][0] == be->chunk_order[0][0]);
                    VJ_CHECK(be->chunk_order[t][1] == be->chunk_order[0][1]);
                    VJ_CHECK(be->chunk_order[t][2] == be->chunk_order[0][2]);
                    VJ_CHECK(be->chunk_order[t][0] != be->chunk_order[t][1] &&
                             be->chunk_order[t][1] != be->chunk_order[t][2]);
                }
                // Raw upload minimality: raw seed row bytes + 2 assembled Engram layers.
                VJ_CHECK(be->shared_payloads.size() == 3u);
                const size_t expected_seed_bytes = 6u * (bf16_zero_host ? e.emb_cols_ * 2u : 5440u);
                size_t seed_bytes = 0, en_bytes = 0;
                for (const auto& p : be->shared_payloads) {
                    if (p.size() == expected_seed_bytes) seed_bytes = p.size();
                    else if (p.size() == 6u * 24u * 264u) en_bytes += p.size();  // 38016 each
                }
                VJ_CHECK(seed_bytes == expected_seed_bytes);
                VJ_CHECK(en_bytes == 76032u);
                VJ_CHECK(be->shared_bytes[0] == seed_bytes + en_bytes);
                VJ_CHECK(be->shared_bytes[0] == expected_seed_bytes + 76032u);
                VJ_CHECK(seed_bytes < 100000u);
                // Exactly two raw Engram decode packets (layers 1 and 14), one per rank in replay packets.
                for (uint32_t t = 0; t < b::kTp; ++t) {
                    uint32_t raw = 0, seed = 0;
                    for (const auto& d : replay[t]) {
                        if (d.kernel_object == 0xee1f) ++raw;
                        if (d.kernel_object == 0xee0f) ++seed;
                    }
                    VJ_CHECK(raw == 2u && seed == 1u);
                }
                // Same live-style plan/width/position on both routes. Compare every
                // non-decoder packet, including position, epoch and pointer bytes.
                for (uint32_t pos : {44u, 244u}) {
                    auto stitched = collect(pos, 6u, true, false);
                    const auto inputs = be->images;
                    ::unsetenv("VJ_DS41_VERIFY_ZERO_HOST");
                    const auto legacy = collect(pos, 6u, false, false);
                    ::setenv("VJ_DS41_VERIFY_ZERO_HOST", "1", 1);
                    for (size_t t = 0; t < stitched.size(); ++t) {
                        size_t layer_slot = 0;
                        for (const auto& d : stitched[t]) {
                            if (d.kernel_object == 0xee0f) {
                                vjds41seed::Q8Args a{};
                                std::memcpy(&a, d.kernarg, sizeof a);
                                const auto& src = inputs[t].at(a.q8);
                                const auto& hc = be->images[t].at(a.hc);
                                const auto& premix = be->images[t].at(a.premix);
                                const size_t rb = bf16_zero_host ? uint64_t(a.cols) * 2u : vjds41seed::q8_row_bytes(a.cols);
                                const size_t width = a.cols * sizeof(float);
                                const uint32_t identity[]{0x3f800000u, 0, 0, 0};
                                VJ_CHECK(src.size() == d.grid_y * rb && hc.size() == d.grid_y * a.streams * width);
                                VJ_CHECK(premix.size() == d.grid_y * sizeof identity);
                                std::vector<float> decoded(a.cols);
                                for (size_t m = 0; m < d.grid_y; ++m) {
                                    if (bf16_zero_host) {
                                        for (uint32_t c = 0; c < a.cols; ++c) {
                                            uint16_t h = 0;
                                            std::memcpy(&h, src.data() + m * rb + 2u * c, 2u);
                                            const uint32_t bits = uint32_t(h) << 16;
                                            float f = 0.0f;
                                            std::memcpy(&f, &bits, 4u);
                                            decoded[c] = f;
                                        }
                                    } else {
                                        zerohost::decode_q8_row_kernel_ref(src.data() + m * rb, a.cols, decoded.data());
                                    }
                                    for (size_t h = 0; h < a.streams; ++h)
                                        VJ_CHECK(std::memcmp(decoded.data(), hc.data() + (m * a.streams + h) * width,
                                                             width) == 0);
                                    VJ_CHECK(std::memcmp(identity, premix.data() + m * sizeof identity, sizeof identity) == 0);
                                }
                            } else if (d.kernel_object == 0xee1f) {
                                vjds41seed::EngramRawArgs a{};
                                std::memcpy(&a, d.kernarg, sizeof a);
                                VJ_CHECK(layer_slot < 2 && a.dst == batch_va(en_va[layer_slot]));
                                const auto& src = inputs[t].at(a.src);
                                const auto& dst = be->images[t].at(a.dst);
                                VJ_CHECK(src.size() == a.M * a.cols * a.row_bytes);
                                VJ_CHECK(dst.size() == a.M * a.cols * a.dim * sizeof(float));
                                std::vector<float> decoded(a.dim);
                                for (size_t row = 0; row < a.M * a.cols; ++row) {
                                    zerohost::decode_engram_row_kernel_ref(src.data() + row * a.row_bytes,
                                                                           a.row_bytes, a.dim, decoded.data());
                                    VJ_CHECK(std::memcmp(decoded.data(), dst.data() + row * a.dim * sizeof(float),
                                                         a.dim * sizeof(float)) == 0);
                                }
                                ++layer_slot;
                            }
                        }
                        VJ_CHECK(layer_slot == 2 && stitched[t].size() == legacy[t].size() + 3);
                        auto& ds = stitched[t];
                        ds.erase(std::remove_if(ds.begin(), ds.end(), [](const auto& d) {
                            return d.kernel_object == 0xee0f || d.kernel_object == 0xee1f;
                        }), ds.end());
                    }
                    same_schedule(stitched, legacy);
                }
                // Borrowed T0 rows survive both deferred and staged broadcasts.
                // Compare every rank's payload and every packet to the copy path.
                ::unsetenv("VJ_DS41_ENGRAM_PIPELINE");
                const auto copied = collect(44u, 6u, true, false);
                const auto copied_images = be->images;
                ::setenv("VJ_DS41_ENGRAM_PIPELINE", "1", 1);
                for (const char* unified : {"0", "1"}) {
                    ::setenv("VJ_DS41_VERIFY_EN_HIT_UNIFIED", unified, 1);
                    same_schedule(collect(44u, 6u, true, false), copied);
                    VJ_CHECK(be->images == copied_images);
                    for (const auto& chunks : be->chunk_order)
                        VJ_CHECK(chunks.size() == (*unified == '0' ? 3u : 1u));
                }
                // The next prompt seed must adopt exactly one ticket. Exercise
                // both the forced-split and unified final-submission hooks.
                for (auto& s : r.st) s.ds41_verify_k["vj_ds41_fitq_groups"] = 0xff01;
                const int32_t prompt[] = {4, 5, 6, 7, 0, 1, 2, 3, 4};
                for (const char* unified : {"0", "1"}) {
                    ::setenv("VJ_DS41_VERIFY_EN_HIT_UNIFIED", unified, 1);
                    e.ds41_en_->reset_batch_stats();
                    VJ_CHECK(e.prefill_chunk(r, prompt, 44, 6, &why, nullptr, false, false, 0, nullptr, 40, true, 3));
                    VJ_CHECK(e.ds41_en_->batch_stats().steps == 2);
                    VJ_CHECK(e.prefill_chunk(r, prompt + 6, 50, 3, &why, nullptr, false, false, 0, nullptr, 40, true));
                    VJ_CHECK(e.ds41_en_->batch_stats().steps == 2);
                    VJ_CHECK(!e.ds41_en_->batch_ready());
                }
                ::unsetenv("VJ_DS41_ENGRAM_PIPELINE");
                ::unsetenv("VJ_DS41_VERIFY_ZERO_HOST");
                ::unsetenv("VJ_DS41_VERIFY_ENGRAM_ASYNC");
                return std::array<Schedule, windows>{};
            }
            for (uint32_t pos : {40u, 240u})
                for (uint32_t m : {6u, 4u, 5u}) (void)collect(pos,m,true,false);
            for (uint32_t pos : {44u, 244u}) {
                for (uint32_t m : {6u, 4u, 5u, 6u}) {
                    const auto baseline = collect(pos,m,false,false);
                    const auto images = be->images;
                    const auto bytes = be->bytes;
                    auto replay = collect(pos,m,true,true);
                    for (size_t t = 0; t < replay.size(); ++t) {
                        VJ_CHECK(!replay[t].empty() && replay[t].front().kernel_object == kSeed);
                        replay[t].erase(replay[t].begin());
                        VJ_CHECK(bytes[t] - be->bytes[t] == 96u*m + 2*sizeof(vmar::ArTileDesc));
                        for (const auto va : inputs) VJ_CHECK(be->images[t].at(batch_va(va)) == images[t].at(batch_va(va)));
                    }
                    same_schedule(replay,baseline);
                }
            }
            // Add a descriptor-backed packet after the by-value runs. Only slot 1
            // is live; its upload must land at the packet's VA with the final epoch.
            r.ds41_verify_templates.reset();
            const uint32_t li = e.plan_.launches.size();
            auto& vm_ar = e.plan_.launches.emplace_back();
            vm_ar.layer = L-1; vm_ar.kernel = vmplan::Kernel::Aux; vm_ar.ops.push_back(vm::ArTile);
            for (size_t t = 0; t < r.st.size(); ++t) {
                auto& s = r.st[t];
                s.ar_va = WORK+0x310000;
                s.batch_arb_va = WORK+0x320000;
                auto& ar = s.ar_host.emplace_back();
                ar.partial = ar.out = P;
                ar.rows = 32; ar.n = r.st.size(); ar.me = t;
                ar.flag = flag(t); ar.rx = rx(t);
                for (uint32_t p = 0; p < b::kTp; ++p) { ar.peer_rx[p] = rx(p); ar.peer_flag[p] = flag(p); }
                auto& op = s.prog_host.emplace_back();
                op.opcode = vm::ArTile; op.ptr0 = s.ar_va + sizeof(vmar::ArTileDesc);
                s.op_launch.push_back(li);
                s.op_spans.resize(s.prog_host.size());
                s.ds41_verify_layout.launches.push_back({span(P,128)});
                s.body_op_end[0] = s.prog_host.size();
                s.batch_k.batch_ar = 96;
                s.batch_k.bar0_ar_batch = 97;
            }
            for (bool batched : {false,true}) {
                ::setenv("VJ_BAR0_AR_BATCH",batched ? "1" : "0",1);
                const auto packets = collect(45,6,true,false);
                for (size_t t = 0; t < r.st.size(); ++t) {
                    const auto& d = packets[t].back();
                    const auto& s = r.st[t];
                    const uint64_t va = batched ? s.batch_arb_va + 256 : s.batch_ar_va + sizeof(vmar::ArTileDesc);
                    VJ_CHECK(d.kernel_object == (batched ? 97 : 96) && d.bar0_va == va && d.bar0_epoch == s.epoch);
                    uint64_t arg_va = 0;
                    std::memcpy(&arg_va,d.kernarg,sizeof arg_va);
                    VJ_CHECK(arg_va == va);
                    const auto& payload = be->images[t].at(va);
                    if (batched) {
                        vmar::ArBatchDesc a{};
                        VJ_CHECK(payload.size() == sizeof a);
                        std::memcpy(&a,payload.data(),sizeof a);
                        VJ_CHECK(a.epoch == d.bar0_epoch && a.partial == batch_va(P) && a.rows == 32 && a.M == 6);
                    } else {
                        vmar::ArTileDesc a{};
                        VJ_CHECK(payload.size() == sizeof a);
                        std::memcpy(&a,payload.data(),sizeof a);
                        VJ_CHECK(a.epoch == d.bar0_epoch && a.partial == batch_va(P) && a.rows == 32*6);
                    }
                    VJ_CHECK(be->bytes[t] == 96 + payload.size());
                }
            }
            return std::array<Schedule,windows>{};
        }
        // Flip the lever within the same replica/shape, revisiting both keys.
        const char* settings[] = {nullptr,"1","1","0","1","1","1","1","1","1"};
        static_assert(std::size(settings) == windows);
        std::array<Schedule,windows> trace;
        uint32_t prev_epoch = 0, prev_handoff = 0;
        for (size_t w = 0; w < trace.size(); ++w) {
            if (settings[w] && !wave30b) ::setenv("VJ_DS41_VERIFY_AR_POST_SPLIT",settings[w],1);
            else ::unsetenv("VJ_DS41_VERIFY_AR_POST_SPLIT");
            const bool attn_enabled = settings[w] && *settings[w] == '1';
            const bool enabled = !missing_object && attn_enabled;
            const bool combined = indexer && enabled && w >= 2;
            const bool super = combined && super_mode && M >= 5u;
            ::setenv("VJ_DS41_VERIFY_HC_FUSED",combined && !super_mode ? "1" : "0",1);
            ::setenv("VJ_DS41_VERIFY_HC_SUPER",combined && super_mode ? "1" : "0",1);
            const bool sol = combined && sol_mode;
            ::setenv("VJ_DS41_VERIFY_SOL_V2", sol ? "1" : "0", 1);
            const uint64_t mix_ko = sol ? 96 : super ? kHcMixSuper : 80;
            const uint64_t pre_ko = sol ? 97 : super ? kHcPreSuper : 85;
            const bool scalar_ring = indexer && w == 3;
            ::setenv("VJ_DS41_VERIFY_IDX_BATCH",combined || scalar_ring ? "1" : "0",1);
            const bool use_v3 = w == 5 || w == 6;
            const bool opt_v2 = wave30b && attn_enabled;
            const bool use_v2 = opt_v2 && !use_v3;
            const bool batch_head = opt_v2 && !missing_head;
            if (use_v3) ::unsetenv("VJ_DS41_VERIFY_AR_POST_SPLIT");
            ::setenv("VJ_DS41_VERIFY_AR_POST_V3", use_v3 ? "1" : "0", 1);
            ::setenv("VJ_DS41_VERIFY_AR_POST_V2", opt_v2 ? "1" : "0", 1);
            const auto objects = vmds41::verify_split_objects(attn_enabled);
            VJ_CHECK(!attn_enabled || std::strcmp(objects[0], use_v3 ? sp::kArV3Object : use_v2 ? sp::kArV2Object : sp::kObjects[0]) == 0);
            ::setenv("VJ_DS41_VERIFY_HEAD_BATCH", opt_v2 ? "1" : "0", 1);
            const bool router_v3 = w == 7 || w == 8;
            ::setenv("VJ_DS41_VERIFY_ROUTER_V2", settings[w] ? settings[w] : "0", 1);
            ::setenv("VJ_DS41_VERIFY_ROUTER_V3", router_v3 ? "1" : "0", 1);
            ::setenv("VJ_DS41_VERIFY_BATCH_ATTN", settings[w] ? settings[w] : "0", 1);
            be->packets = {};
            int32_t toks[b::kMaxM]{}, preds[b::kMaxM]{};
            if (!e.prefill_chunk(r,toks,8+w*M,M,&why,preds,true)) {
                std::fprintf(stderr,"prefill_chunk: %s\n",why.c_str()); VJ_CHECK(false);
            }
            trace[w] = std::move(be->packets);
            size_t total = 0;
            for (uint32_t t = 0; t < b::kTp; ++t) {
                const auto& packets = trace[w][t];
                uint32_t epoch = prev_epoch, handoff = prev_handoff, cuts = 0, old = 0, router_cuts = 0, attn_cuts = 0;
                uint32_t head_count = 0, prep_count = 0;
                VJ_CHECK(packets.size() == trace[w][0].size());
                unsigned batches[4]{}, pre_count = 0;
                for (size_t i = 0; i < packets.size(); ++i) {
                    const auto& d = packets[i];
                    if (d.kernel_object == 85 || d.kernel_object == 86 || d.kernel_object == kHcPreSuper || d.kernel_object == 97) {
                        ++pre_count;
                        VJ_CHECK(d.kernel_object == (combined ? pre_ko : 86u));
                        VJ_CHECK(d.grid_x == (super ? sp::kSuperBlocks : sp::kMixBlocks) * sp::kHcThreads);
                        if (combined) {
                            const auto a = unpack<sp::CombinedArgs>(d);
                            VJ_CHECK(a.hc.M == M && a.hc.flags == 1 && a.hc.scratch == WORK && a.arrivals == WORK+0x200000);
                            VJ_CHECK(a.hc.hc == batch_va(HC) && a.hc.y == batch_va(Y) && a.hc.hc_eps == 1e-6f && a.hc.norm_eps == 1e-20f);
                        }
                    }
                    if (d.kernel_object >= 81 && d.kernel_object <= 84) {
                        ++batches[d.kernel_object-81];
                        const auto a = unpack<vjidx::Args>(d);
                        VJ_CHECK((combined || scalar_ring) && d.grid_y == M && a.pos0 == 8+w*M);
                        if (d.kernel_object >= 83) VJ_CHECK(a.visible(M-1) == (8+(w+1)*M)/2);
                    }
                    const auto& r0 = trace[w][0][i];
                    VJ_CHECK(d.kernel_object == r0.kernel_object && d.bar0_epoch == r0.bar0_epoch &&
                             d.grid_x == r0.grid_x && d.grid_y == r0.grid_y);
                    if (d.bar0_collective) {
                        auto& stream = d.bar0_epoch_stream ? handoff : epoch;
                        VJ_CHECK(d.system_collective && d.barrier && d.bar0_epoch == ++stream);
                    }
                    else VJ_CHECK(!d.system_collective && !d.bar0_epoch);
                    if (d.kernel_object == kOld) { ++old; VJ_CHECK(d.bar0_collective); }
                    if (d.kernel_object == kRopeM) {
                        ++attn_cuts;
                        VJ_CHECK(unpack<attn::RopeRingMArgs>(d).ring.start_pos == 8+w*M && d.grid_z == M);
                        const auto& attention = packets.at(i+1+(indexer ? 3*(combined ? 1 : M) : 0));
                        VJ_CHECK(attention.kernel_object == kCsaM && attention.grid_z == M &&
                                 unpack<attn::CsaAttnMArgs>(attention).csa.pos == 8+w*M);
                    }
                    if (d.kernel_object == kLogitsV2 || d.kernel_object == kLogitsV3) {
                        ++router_cuts;
                        const auto a = unpack<rv::LogitsArgs>(d);
                        VJ_CHECK(d.kernel_object == (router_v3 ? kLogitsV3 : kLogitsV2));
                        VJ_CHECK(i && i + 1 < packets.size() && packets[i-1].kernel_object == (combined ? mix_ko : kOut));
                        VJ_CHECK(a.x == batch_va(Y) && a.logits == batch_va(LG) && a.M == M && a.logits_stride == rv::kLogitsStride);
                        const uint32_t wg = router_v3 ? rv3::logits_threads(M, a.w_fmt) :
                            (a.w_fmt == 1 ? rv::kWave : rv::kF32Threads);
                        VJ_CHECK(d.wg_x == wg && d.grid_x == rv::kRows*wg && d.grid_y == 1);
                        const auto& td = packets[i+1];
                        VJ_CHECK(td.barrier && d.barrier && td.grid_x == M*rv::kWave && td.wg_x == rv::kWave && td.grid_y == 1);
                        const auto check_top = [&](const auto& top) {
                            VJ_CHECK(top.logits == a.logits && top.M == M && top.ids == batch_va(IDS) &&
                                     top.weights == batch_va(WEIGHTS) && top.k_eff == (a.w_fmt == 1 ? batch_va(KEFF) : 0x27000000));
                        };
                        if (router_v3) {
                            VJ_CHECK(td.kernel_object == kTopV3);
                            const auto top = unpack<rv3::Top6Args>(td);
                            check_top(top);
                            const bool capped = cuts == L - 1;
                            VJ_CHECK(top.top_k == (capped ? 4u : 6u) && top.top_p == (capped ? 0.8f : 0.0f));
                            if (capped) VJ_CHECK(top.min_k == 2 && top.renorm_after_top_p == 1);
                        } else {
                            VJ_CHECK(td.kernel_object == kTopV2);
                            const auto top = unpack<rv::Top6Args>(td);
                            check_top(top);
                            VJ_CHECK(top.logits_stride == a.logits_stride);
                        }
                    }
                    if (d.kernel_object == kHeadPrep) {
                        ++prep_count;
                        const auto a = unpack<hb::PrepArgs>(d);
                        VJ_CHECK(!d.bar0_collective && d.grid_x == M*hb::kThreads &&
                                 a.x == batch_va(Y) && a.activation == r.st[t].ds41_head_batch_activation && a.M == M);
                    }
                    if (d.kernel_object == kHeadM4 || d.kernel_object == kHeadM6) {
                        ++head_count;
                        const auto a = unpack<hb::Args>(d);
                        VJ_CHECK(d.kernel_object == (M <= 4 ? kHeadM4 : kHeadM6) &&
                                 i && packets[i-1].kernel_object == kHeadPrep && d.bar0_tropical && d.bar0_tiles == 1 &&
                                 a.head.epoch == handoff && a.head.out_next == PAIRS && a.out_stride == ds41rows::stride(true));
                        for (uint32_t j = 0; j < b::kTp; ++j)
                            VJ_CHECK(a.head.peer_pair[j] == flag(j) + 3*kfd::kArFlagPeerBytes);
                    }
                    if (d.kernel_object == kHead) {
                        ++head_count;
                        const auto a = unpack<vjds41spec::HeadArgs>(d);
                        VJ_CHECK(d.bar0_collective && d.bar0_tropical && a.epoch == handoff);
                    }
                    if (d.kernel_object == kAr || d.kernel_object == kArV2 || d.kernel_object == kArV3) {
                        VJ_CHECK(d.kernel_object == (use_v3 ? kArV3 : use_v2 ? kArV2 : kAr));
                        const uint32_t tiles = use_v3 ? sp::kArV3Tiles : use_v2 ? sp::kArV2Tiles : b::kTiles;
                        const uint32_t threads = use_v3 ? sp::kArV3Threads : sp::kArThreads;

                        const uint32_t l = cuts++;
                        const auto a = unpack<sp::ArArgs>(d);
                        VJ_CHECK(d.bar0_collective && a.epoch == d.bar0_epoch && a.me == t && a.M == M &&
                                 a.rx == split_rx(t) && a.flag == flag(t) && a.scratch == WORK &&
                                 a.partial == batch_va(P) && a.partial == d.bar0_va && a.hc == batch_va(HC) &&
                                 a.post == batch_va(APOST) && a.comb == batch_va(ACOMB) && a.status == IO+offsetof(IoBlock,status) &&
                                 d.grid_x == tiles*threads && d.wg_x == threads && d.grid_y == 1 && d.bar0_tiles == tiles);
                        for (uint32_t j = 0; j < b::kTp; ++j) VJ_CHECK(a.peer_rx[j] == split_rx(j) && a.peer_flag[j] == flag(j));
                        if (combined) VJ_CHECK(i+1 < packets.size() && packets[i+1].kernel_object == mix_ko);
                        else VJ_CHECK(i+2 < packets.size() && packets[i+1].kernel_object == kMix && packets[i+2].kernel_object == kOut);
                        for (uint32_t pass = 1; pass <= (combined ? 1u : 2u); ++pass) {
                            const auto& agent = packets[i+pass];
                            const auto h = combined ? unpack<sp::CombinedArgs>(agent).hc : unpack<sp::HcArgs>(agent);
                            const auto blocks = pass == 1 ? (super ? sp::kSuperBlocks : sp::kMixBlocks) : l % 3 ? sp::kOutBlocks : 1u;
                            VJ_CHECK(!agent.system_collective && !agent.bar0_collective && agent.barrier &&
                                     agent.grid_x == blocks*sp::kHcThreads && agent.wg_x == sp::kHcThreads && agent.grid_y == M);
                            VJ_CHECK(h.M == M && h.flags == ((l % 3 ? 15u : 0u) | (use_v2 && pass == 1 ? sp::kMixArV2 : 0u)) && h.scratch == WORK && h.status == a.status && h.hc == a.hc &&
                                     h.pre_in == batch_va(PRE) && h.pre == batch_va(PREO) && h.post == batch_va(POSTO) && h.comb == batch_va(COMBO) &&
                                     h.norm_w == (l % 2 ? 0x24000000u : 0u));
                            VJ_CHECK(h.y == (l % 3 ? batch_va(Y) : 0) && h.ybf16 == (l % 3 ? batch_va(BF) : 0) &&
                                     h.yq8 == (l % 3 ? batch_va(Q) : 0) && h.yq8s == (l % 3 ? batch_va(QS) : 0) &&
                                     h.yq1 == (l % 3 ? batch_va(Q1) : 0));
                        }
                    }
                }
                VJ_CHECK(cuts == (enabled ? L : 0u) && old == (enabled ? 0u : L*M));
                VJ_CHECK(epoch - prev_epoch == L*(M+(enabled ? 1u : M)) && epoch == r.st[t].epoch);
                total = packets.size();
                constexpr uint32_t router_layers = L - (L+2u)/3u;
                VJ_CHECK(router_cuts == (enabled ? router_layers - !router_v3 : 0u)); // V2 declines the capped top-p layer.
                VJ_CHECK(attn_cuts == (attn_enabled ? 1u : 0u));
                const uint32_t expected_heads = wave30b ? (batch_head ? 1u : M) : 0u;
                if (head_count != expected_heads || prep_count != (batch_head ? 1u : 0u) || handoff != r.st[t].handoff_epoch)
                    std::fprintf(stderr, "M=%u window=%zu rank=%u heads=%u/%u prep=%u handoff=%u/%u\n",
                                 M, w, t, head_count, expected_heads, prep_count, handoff, r.st[t].handoff_epoch);
                VJ_CHECK(head_count == expected_heads && prep_count == (batch_head ? 1u : 0u) && handoff == r.st[t].handoff_epoch);
                if (combined) VJ_CHECK(batches[0]==16 && batches[1]==4 && batches[2]==8 && batches[3]==8);
                VJ_CHECK(pre_count == (indexer ? L : 0));
                if (scalar_ring) VJ_CHECK(batches[0]==15 && batches[1]==4 && batches[2]==7 && batches[3]==7);
                const unsigned side = indexer ? L+(scalar_ring ? 33+3*M : 36*(combined ? 1 : M)) : 0;
                VJ_CHECK(total == side + head_count + prep_count + L*(2*M + (combined ? 2u : enabled ? 3u : M)) + M + 2u*(router_cuts + M*(router_layers - router_cuts)) +
                                  2u*(attn_enabled ? 1u : M));
            }
            prev_epoch = r.st[0].epoch;
            prev_handoff = r.st[0].handoff_epoch;
            if (w == 1 && !host_fast && !missing_object)
                std::printf("M=%u boundary only: %u -> %u launches, %u -> %u SYSTEM collectives/rank (whole schedule %zu)\n",
                            M,L*M,L*3,L*M,L,total);
        }
        ::unsetenv("VJ_DS41_VERIFY_SOL_V2");
        return trace;
    }
};
} // namespace vegajet::vmengine

#ifdef VJ_TEST_HC_IDX
void verify_hc_schedule(unsigned M) {
    math_parity(M,b::kTile);
    using vegajet::vmengine::Ds41VerifyArPostSplitTest;
    const auto fresh = Ds41VerifyArPostSplitTest::run(M,false,false,false,false,true);
    const auto cached = Ds41VerifyArPostSplitTest::run(M,true,false,false,false,true);
    for (size_t w = 0; w < fresh.size(); ++w) vegajet::vmengine::same_schedule(fresh[w],cached[w]);
    VJ_CHECK(fresh[1][0].size()-fresh[2][0].size() == 40+36*(M-1));
}
#elif defined(VJ_VERIFY_ZERO_HOST_FIXTURE)
int ds41_verify_zero_host_engine_test() {
    using vegajet::vmengine::Ds41VerifyArPostSplitTest;
    char path[] = "zero-host-mri-XXXXXX";
    const int log = ::mkstemp(path), saved = ::dup(STDERR_FILENO);
    VJ_CHECK(log >= 0 && saved >= 0 && ::dup2(log, STDERR_FILENO) >= 0);
    (void)Ds41VerifyArPostSplitTest::run(6, true, false, false, false, false, false, true, false, true);
    (void)Ds41VerifyArPostSplitTest::run(6, true, false, false, false, false, false, true, false, true, true);
    std::fflush(stderr);
    VJ_CHECK(::dup2(saved, STDERR_FILENO) >= 0);
    ::close(saved);
    VJ_CHECK(::lseek(log, 0, SEEK_SET) == 0);
    std::string out;
    char buf[4096];
    for (ssize_t n; (n = ::read(log, buf, sizeof buf)) > 0;) out.append(buf, static_cast<size_t>(n));
    ::close(log);
    ::unlink(path);
    size_t zero_build = 0, nonzero_build = 0;
    for (size_t i = 0, end; (end = out.find('\n', i)) != std::string::npos; i = end + 1) {
        const auto line = out.substr(i, end - i);
        if (line.find("template_builds=0") != std::string::npos) ++zero_build;
        else if (line.find("template_builds=") != std::string::npos) ++nonzero_build;
    }
    VJ_CHECK(nonzero_build == 0);
    VJ_CHECK(zero_build >= 6u);
    return 0;
}
#else
int main(int argc, char** argv) {
    using vegajet::vmengine::Ds41VerifyArPostSplitTest;
    if (argc == 2 && !std::strcmp(argv[1],"--cache")) {
        char path[] = "verify-cache-mri-XXXXXX";
        const int log = ::mkstemp(path), saved = ::dup(STDERR_FILENO);
        VJ_CHECK(log >= 0 && saved >= 0 && ::dup2(log,STDERR_FILENO) >= 0);
        ::unlink(path);
        Ds41VerifyArPostSplitTest::run(6,false,false,false,false,false,false,true);
        std::fflush(stderr);
        VJ_CHECK(::dup2(saved,STDERR_FILENO) >= 0 && ::lseek(log,0,SEEK_SET) == 0);
        ::close(saved);
        std::string mri;
        char buf[4096];
        for (ssize_t n; (n = ::read(log,buf,sizeof buf)) > 0;) mri.append(buf,static_cast<size_t>(n));
        ::close(log);
        std::fprintf(stdout,"%s",mri.c_str());
        size_t hits = 0;
        for (size_t i = 0, end; (end = mri.find('\n',i)) != std::string::npos; i = end+1) {
            const auto line = mri.substr(i,end-i);
            hits += line.find("template_hits=120 template_builds=0") != std::string::npos &&
                    line.find("ar_upload_bytes=0") != std::string::npos;
        }
        VJ_CHECK(hits == 8);
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1],"--hc-super")) {
        std::vector<float> x(H), w(H*sp::kMixRows);
        for (uint32_t i = 0; i < x.size(); ++i) x[i] = float(int((i*37)%451)-213)/197;
        for (uint32_t i = 0; i < w.size(); ++i) w[i] = float(int((i*123)%1517)-777)/464;
        std::array<float,sp::kMixRows> expected{}, got{};
        for (uint32_t j = 0; j < expected.size(); ++j) expected[j] = dot(x.data(),w.data()+j*H,H,false);
        uint32_t arrivals = 0;
        for (uint32_t j = 0; j < sp::kSuperMixGroups; ++j) {
            const uint32_t r = 2*((j*7+3)%sp::kSuperMixGroups);
            float partial[2][8]{};
            for (uint32_t hw = 0; hw < 8; ++hw) {
                float lanes[2][32]{};
                for (uint32_t l = 0; l < 32; ++l) {
                    float a[2][4]{};
                    for (uint32_t i = 4*(hw*32+l); i < H; i += 1024)
                        for (uint32_t k = 0; k < 4; ++k) {
                            a[0][k] = std::fma(x[i+k],w[r*H+i+k],a[0][k]);
                            a[1][k] = std::fma(x[i+k],w[(r+1)*H+i+k],a[1][k]);
                        }
                    for (uint32_t p = 0; p < 2; ++p) lanes[p][l] = (a[p][0]+a[p][1])+(a[p][2]+a[p][3]);
                }
                for (uint32_t p = 0; p < 2; ++p) partial[p][hw] = vjf::hc_dot_tree_host(lanes[p]);
            }
            for (uint32_t p = 0; p < 2; ++p) {
                const auto* v = partial[p];
                got[r+p] = mg::ordered8(v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7]);
            }
            const auto prev = arrivals;
            arrivals = (arrivals+1) % sp::kSuperMixGroups;
            VJ_CHECK((arrivals == 0) == (prev == sp::kSuperMixGroups-1));
        }
        VJ_CHECK(std::memcmp(got.data(),expected.data(),sizeof got) == 0);
        std::swap(got[0],got[1]);
        VJ_CHECK(std::memcmp(got.data(),expected.data(),sizeof got) != 0);
        for (uint32_t m : {4u, 5u, 6u}) {
            math_parity(m,b::kTile);
            const auto old = Ds41VerifyArPostSplitTest::run(m,false,false,false,false,true);
            auto super = Ds41VerifyArPostSplitTest::run(m,true,false,false,false,true,true);
            auto sol = Ds41VerifyArPostSplitTest::run(m,true,false,false,false,true,false,false,true);
            for (size_t i = 0; i < old.size(); ++i) {
                for (auto& rank : sol[i]) for (auto& d : rank) {
                    if (d.kernel_object == 96) d.kernel_object = 80;
                    if (d.kernel_object == 97) d.kernel_object = 85;
                }
                vegajet::vmengine::same_schedule(sol[i],old[i]);
                for (auto& rank : super[i]) for (auto& d : rank) {
                    using namespace vegajet::vmengine;
                    if (d.kernel_object != kHcPreSuper && d.kernel_object != kHcMixSuper) continue;
                    d.kernel_object = d.kernel_object == kHcPreSuper ? 85 : 80;
                    d.grid_x = sp::kMixBlocks * sp::kHcThreads;
                }
                vegajet::vmengine::same_schedule(super[i],old[i]);
            }
        }
        return 0;
    }
    VJ_CHECK(argc == 1);
    for (uint32_t M = 2; M <= 6; ++M) {
        math_parity(M, b::kTile);
        math_parity(M, sp::kArV2Tile);
        math_parity(M, sp::kArV3Tile, sp::kArV3Threads);
    }
    char path[] = "verify-split-mri-XXXXXX";
    const int log = ::mkstemp(path), stderr_fd = ::dup(STDERR_FILENO);
    VJ_CHECK(log >= 0 && stderr_fd >= 0);
    std::printf("schedule MRI log: %s\n",path);
    std::fflush(stdout);
    VJ_CHECK(::dup2(log,STDERR_FILENO) >= 0);
    for (uint32_t M = 2; M <= 6; ++M) {
        const auto fresh = Ds41VerifyArPostSplitTest::run(M,false);
        const auto cached = Ds41VerifyArPostSplitTest::run(M,true);
        for (size_t w = 0; w < fresh.size(); ++w) vegajet::vmengine::same_schedule(fresh[w],cached[w]);
    }
    Ds41VerifyArPostSplitTest::run(4,false,true); // missing C on one rank: all ranks stay scalar
    for (uint32_t M : {2u, 6u}) {
        const auto fresh = Ds41VerifyArPostSplitTest::run(M,false,false,true);
        const auto cached = Ds41VerifyArPostSplitTest::run(M,true,false,true);
        for (size_t w = 0; w < fresh.size(); ++w) vegajet::vmengine::same_schedule(fresh[w],cached[w]);
    }
    Ds41VerifyArPostSplitTest::run(6,true,false,true,true); // missing prep on one rank: all ranks keep six heads
    std::fflush(stderr);
    VJ_CHECK(::dup2(stderr_fd,STDERR_FILENO) >= 0);
    ::close(stderr_fd);
    VJ_CHECK(::lseek(log,0,SEEK_SET) == 0);
    std::string mri;
    char buf[4096];
    for (ssize_t n; (n = ::read(log,buf,sizeof buf)) > 0;) mri.append(buf,static_cast<size_t>(n));
    ::close(log);
    // Each width builds four keys (scalar, v1, v3 AR, v1 + V3 router),
    // then replays all 40 cached runs on each rank for six windows.
    for (uint32_t M = 2; M <= 6; ++M) {
        const auto width = " M=" + std::to_string(M) + " ";
        size_t hits = 0;
        for (size_t pos = 0, end; (end = mri.find('\n',pos)) != std::string::npos; pos = end+1) {
            const auto line = mri.substr(pos,end-pos);
            hits += line.find(width) != std::string::npos &&
                    line.find("template_hits=120 template_builds=0") != std::string::npos;
        }
        VJ_CHECK(hits == 6);
    }
    ::unlink(path);
}
#endif
