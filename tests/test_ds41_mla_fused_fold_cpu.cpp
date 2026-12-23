// SPDX-License-Identifier: AGPL-3.0-only
// Host fold contract for VJ_DS41_MLA_DECODE_FUSED=1: the stock attention packet
// (short csa_attn_m) or splitkv + reduce pair is rewritten into the fused Long
// dispatch with the WoA descriptor, and malformed inputs fail closed.
#include "core/ds41_verify_macro.hpp"
#include <cstdio>
#include <string>
#include <cstdlib>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)
#include <cstring>
#include <map>
#include <vector>

namespace {
namespace a = vjds41verifyattn;
struct Packet {
    uint64_t kernel_object = 0;
    uint32_t grid_x = 0, grid_y = 1, grid_z = 1, wg_x = 256, kernarg_bytes = 0;
    bool system_collective = false;
    uint8_t kernarg[288]{};
};
struct Step {
    uint64_t kernel_object = 0;
    uint32_t grid_y = 1;
    std::vector<uint8_t> args;
};
uint64_t va_of(uint64_t x) { return x; }

a::CsaAttnMArgs base_args(uint32_t M, bool split) {
    a::CsaAttnMArgs a{};
    auto& c = a.csa;
    c.qh = 0x100000; c.win = 0x200000; c.cmp = 0x300000; c.sel = 0x400000; c.sink = 0x500000;
    c.rope = 0x600000; c.oq = 0x700000; c.status = 0x800000;
    c.os = split ? 0x900000ull : 0ull;
    c.pos = 139; c.heads = 64; c.lat = 512; c.rope_dim = 64; c.window = a::kSlots; c.win_slots = a::kSlots;
    c.n_sel = 512; c.pad = 1; c.win_stride = a::kWinBytes; c.cmp_stride = 288;
    c.softmax_scale = 0.0441941738f; c.flags = vjds41spec::kMlaFlagBf16Out |
        (22u << vjds41spec::kMlaHeadsShift) | (2u << vjds41spec::kMlaClearRightShift);
    a.undo = 0xa00000; a.q_stride = 22 * 512 * 4; a.out_stride = 64 * 512 * 2;
    a.sel_stride = 512 * 4; a.ultra_short = 0;
    (void)M;
    return a;
}
Step prep_for(uint32_t M, uint32_t lh, uint64_t oq, uint64_t scratch) {
    vjverify::v3::WoAArgs p{};
    const auto& g = p.base;
    p.scratch = scratch;
    p.base.o = oq;  // first_head = 0
    p.base.weights = 0xb00000; p.base.out = 0xc00000;
    p.base.m = M; p.base.rows = 1024; p.base.dg = 4096;
    p.base.o_stride = 64 * 512; p.base.out_stride = 4096; p.base.flags = 2;
    (void)g;
    Step s{M > 6 ? 21u : 20u, 3u, {}};
    s.args.resize(sizeof p);
    std::memcpy(s.args.data(), &p, sizeof p);
    return s;
}
} // namespace

int main() {
    CHECK(sizeof(vjmacro::Long) == 208 && offsetof(vjmacro::Long, woa) == 176);
    const uint32_t M = 12, lh = 22;
    const std::map<std::string, uint64_t> ko{
        {a::kCsaAttnMSymbol, 10}, {a::kCsaSplitKvMSymbol, 11}, {a::kCsaSplitKvReduceMSymbol, 12},
        {vjverify::v3::kWoAPrepSymbol, 20}, {vjburst::woa_prep, 21},
        {vjmacro::mla_fused_short, 30}, {vjmacro::mla_fused_long, 31}};
    const auto ca = base_args(M, false);
    // ---- short fold ----
    Packet sp{};
    sp.kernel_object = 10; sp.grid_x = lh * 256; sp.grid_y = 1; sp.grid_z = M;
    sp.kernarg_bytes = sizeof ca; std::memcpy(sp.kernarg, &ca, sizeof ca);
    auto prep = prep_for(M, lh, ca.csa.oq, 0xd00000);
    CHECK(vjmacro::fold_mla_short(sp, prep, ko));
    CHECK(sp.kernel_object == 30 && sp.kernarg_bytes == sizeof(vjmacro::Long) && sp.grid_y == 1 && sp.grid_z == M);
    vjmacro::Long L{}; std::memcpy(&L, sp.kernarg, sizeof L);
    CHECK(L.base.wph == 1 && L.base.attn.undo == ca.undo && L.base.attn.csa.oq == ca.csa.oq);
    CHECK(L.woa.scratch == 0xd00000 && L.woa.first_head == 0 && L.woa.heads_per_group == 8 && L.woa.groups == 3);
    // short negative controls
    {
        auto badp = prep; badp.kernel_object = 99;
        Packet x = sp; CHECK(!vjmacro::fold_mla_short(x, badp, ko));
        Packet y{}; y.kernel_object = 10; y.grid_x = lh * 256; y.grid_y = 2; y.grid_z = M;
        y.kernarg_bytes = sizeof ca; std::memcpy(y.kernarg, &ca, sizeof ca);
        CHECK(!vjmacro::fold_mla_short(y, prep, ko));
        Packet z{}; z.kernel_object = 10; z.grid_x = lh * 256; z.grid_y = 1; z.grid_z = M;
        z.kernarg_bytes = sizeof ca; auto bad = ca; bad.csa.heads = 32; std::memcpy(z.kernarg, &bad, sizeof bad);
        CHECK(!vjmacro::fold_mla_short(z, prep, ko));
        Packet w{}; w.kernel_object = 10; w.grid_x = (lh + 1) * 256; w.grid_y = 1; w.grid_z = M;
        w.kernarg_bytes = sizeof ca; std::memcpy(w.kernarg, &ca, sizeof ca);
        CHECK(!vjmacro::fold_mla_short(w, prep, ko));
    }
    // ---- long fold ----
    const auto cs = base_args(M, true);
    a::CsaSplitKvMArgs sa{cs, 4, {}};
    Packet split{};
    split.kernel_object = 11; split.grid_x = lh * 256; split.grid_y = 4; split.grid_z = M;
    split.kernarg_bytes = sizeof sa; std::memcpy(split.kernarg, &sa, sizeof sa);
    Packet red{};
    red.kernel_object = 12; red.grid_x = lh * 256; red.grid_y = 1; red.grid_z = M;
    red.kernarg_bytes = sizeof sa; std::memcpy(red.kernarg, &sa, sizeof sa);
    auto prep12 = prep_for(M, lh, cs.csa.oq, 0xd00000);
    prep12.kernel_object = 21;
    std::vector<Packet> ds{split, red};
    CHECK(vjmacro::fold_mla_long(ds, prep12, ko, M) && ds.size() == 1);
    CHECK(ds[0].kernel_object == 31 && ds[0].kernarg_bytes == sizeof(vjmacro::Long) &&
          ds[0].grid_x == lh * 256 && ds[0].grid_y == 4 && ds[0].grid_z == M);
    vjmacro::Long LL{}; std::memcpy(&LL, ds[0].kernarg, sizeof LL);
    CHECK(LL.base.wph == 4 && LL.base.attn.csa.os == cs.csa.os && LL.woa.scratch == 0xd00000 &&
          LL.woa.groups == 3 && LL.woa.heads_per_group == 8);
    // Width changes must use the same zeroed tail, never stale CSA partials.
    for (uint32_t m : {12u, 3u, 6u, 2u, 11u}) {
        std::vector<Packet> seq{split, red};
        seq[0].grid_z = seq[1].grid_z = m;
        auto p = prep_for(m, lh, cs.csa.oq, 0xd00000);
        CHECK(!vjmacro::fold_mla_long(seq, p, ko, m - 1));
        CHECK(vjmacro::fold_mla_long(seq, p, ko, M));
        std::memcpy(&LL, seq[0].kernarg, sizeof LL);
        CHECK(LL.base.attn.csa.os + a::partial_bytes(m) == cs.csa.os + a::partial_bytes(M));
    }
    // long negative controls: arg mismatch, wph invalid, missing reduce, mismatched grids
    {
        auto ds2 = std::vector<Packet>{split, red};
        Packet r2 = red; r2.grid_z = M + 1; ds2[1] = r2;
        CHECK(!vjmacro::fold_mla_long(ds2, prep12, ko, M));
        auto ds3 = std::vector<Packet>{split, red};
        auto s2 = sa; s2.wph = 1; std::memcpy(ds3[0].kernarg, &s2, sizeof s2);
        CHECK(!vjmacro::fold_mla_long(ds3, prep12, ko, M));
        auto ds4 = std::vector<Packet>{split, red};
        s2 = sa; s2.wph = 2; std::memcpy(ds4[1].kernarg, &s2, sizeof s2);
        CHECK(!vjmacro::fold_mla_long(ds4, prep12, ko, M));
        auto ds5 = std::vector<Packet>{split};
        CHECK(!vjmacro::fold_mla_long(ds5, prep12, ko, M));
        auto ds6 = std::vector<Packet>{split, red};
        auto s6 = sa; s6.attn.csa.os = 0; std::memcpy(ds6[0].kernarg, &s6, sizeof s6);
        std::memcpy(ds6[1].kernarg, &s6, sizeof s6);
        CHECK(!vjmacro::fold_mla_long(ds6, prep12, ko, M));
    }
    // Env gate default OFF and exact "1" only.
    unsetenv("VJ_DS41_MLA_DECODE_FUSED");
    CHECK(!vjmacro::mla_decode_fused_on());
    setenv("VJ_DS41_MLA_DECODE_FUSED", "0", 1);
    CHECK(!vjmacro::mla_decode_fused_on());
    setenv("VJ_DS41_MLA_DECODE_FUSED", "1", 1);
    CHECK(vjmacro::mla_decode_fused_on());
    unsetenv("VJ_DS41_MLA_DECODE_FUSED");
    std::printf("PASS MLA fused fold short+long bit contract + negative controls + OFF gate\n");
    return 0;
}
