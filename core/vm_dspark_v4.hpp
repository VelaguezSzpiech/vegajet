// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/vm_ling_dispatch.hpp"
#include "ops/kernels/vj_dspark_v4.hpp"
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

namespace vegajet::vmengine::dsparkbind {
// Run after the scalar packers and batch-table validation, before either
// kernarg copy is installed. Preserve the plan indices used by verify, AR
// and position patching. Only the cached proposal omits absorbed records.
class FuseV4 {
    using Dispatch = vmling::Dispatch;
    Dispatch prev;
    size_t previous = SIZE_MAX;
    int layer = -1;
    std::vector<uint8_t> rows;
    vjdsparkv3::AttentionBatchV3Args original{}, packed{};
    VjDsparkWoa prep{};
    size_t staged_woa = SIZE_MAX;
    // Bind-time diagnostic only: omit named rewrites to bisect an acceptance
    // regression without changing the underlying V3 plan or the replay loop.
    const char* skip = std::getenv("VJ_DS41_DSPARK_V4_SKIP");
    bool enabled(std::string_view stage) const {
        std::string_view list = skip ? skip : "";
        while (!list.empty()) {
            const auto comma = list.find(',');
            if (list.substr(0,comma)==stage) return false;
            if (comma==list.npos) break;
            list.remove_prefix(comma+1);
        }
        return true;
    }
    template<class T> static bool get(const std::vector<uint8_t>& data, T& out, size_t i = 0) {
        if (data.size()/sizeof(T) <= i) return false;
        std::memcpy(&out,data.data()+i*sizeof(T),sizeof(T));
        return true;
    }
public:
    template<class Allocate, class Fail>
    bool bind(size_t li, int current, bool next_prep, Dispatch& d, std::vector<uint8_t> table,
              std::vector<size_t>& absorbed, Allocate allocate, Fail fail) {
        using namespace vjdsparkv4;
        namespace ds = vjdsparkstraight;
        const auto install = [&](const char* symbol, const auto& args, unsigned groups, unsigned y) {
            static_assert(sizeof(args)%8==0);
            d.symbol = symbol; d.object = d.symbol+".hsaco";
            d.wg_x = 256; d.grid_x = groups*256; d.grid_y = y;
            d.kernarg_bytes = sizeof(args); d.args.resize(sizeof(args));
            std::memcpy(d.args.data(), &args, sizeof(args));
        };
        const auto follows = [&](const char* name) { return current==layer && prev.symbol==name; };
        if (d.symbol=="vj_dspark_attention_v3_batch" && next_prep && enabled("attention")) {
            if (!get(d.args,original) || !original.heads || !original.queries || original.queries>5)
                return fail("V4 attention geometry");
            // opack can overlap the preceding query in the unfused arena.
            // Use a private image until WO-A completes, not that aliased gap.
            packed = original;
            const uint64_t stride = uint64_t(original.heads)*16*vjdsparkv2::kBlockBytes;
            const auto va = allocate(stride*original.queries,nullptr);
            if (!va) return fail("V4 attention staging");
            for (unsigned q=0; q<packed.queries; ++q) packed.query[q].out = va+q*stride;
            install("vj_dspark_v4_attention",packed,packed.heads,packed.queries);
        } else if (follows("vj_dspark_v4_attention")) {
            if (d.symbol!="vj_dspark_woa_prep_v2" || !get(d.args,prep) || prep.queries!=packed.queries ||
                uint64_t(prep.dg)*d.grid_y!=512ull*packed.heads) return fail("V4 attention/WO-A shape");
            for (unsigned q=0; q<prep.queries; ++q)
                if (prep.x[q]!=original.query[q].out) return fail("V4 attention/WO-A input");
            absorbed.push_back(li);
        } else if (d.symbol=="vj_dspark_woa_w4_v2" && packed.queries) {
            VjDsparkWoa w{};
            if (!follows("vj_dspark_woa_prep_v2") || !get(d.args,w) || w.dg!=prep.dg || w.rows!=prep.rows ||
                w.queries!=prep.queries || d.grid_y!=prev.grid_y) return fail("V4 WO-A staging shape");
            for (unsigned q=0; q<w.queries; ++q) {
                if (w.x[q]!=prep.y[q]) return fail("V4 WO-A packed input");
                w.x[q] = packed.query[q].out;
            }
            std::memcpy(d.args.data(),&w,sizeof w);
            packed = {};
            staged_woa = li;
        } else if (d.symbol=="vj_dspark_tile_quant" && follows("vj_dspark_woa_w4_v2") &&
                   previous==staged_woa && enabled("woa")) {
            // Without private attention staging, quant outputs may alias opack.
            Woa w{};
            if (!get(prev.args,w.dense) || !get(d.args,w.quant) || w.dense.queries!=w.quant.m ||
                uint64_t(w.dense.rows)*prev.grid_y!=w.quant.cols) return fail("V4 WO-A/quant geometry");
            if (w.quant.sub4 && !(w.dense.rows%32)) {
                for (unsigned q=0; q<w.quant.m; ++q)
                    if (w.dense.y[q]!=w.quant.row[q].x) return fail("V4 WO-A/quant operand");
                install("vj_dspark_v4_woa",w,w.dense.rows/32,prev.grid_y);
                absorbed.push_back(previous);
            }
        } else if (d.symbol=="vj_dspark_qkv_norm" && follows("vj_dspark_qkv_dense") && enabled("qkv")) {
            Qkv a{}; ds::NormGrid grid{};
            if (!get(prev.args,a.q) || !get(prev.args,a.kv,1) || !get(d.args,grid) ||
                a.q.m>a.kv.m || a.kv.m>5 || d.grid_x!=(a.q.m+a.kv.m)*256) return fail("V4 QKV shape");
            bool supported = true;
            for (unsigned j=0; j<a.q.m+a.kv.m; ++j) {
                const bool q = j<a.q.m;
                const auto& src = q ? a.q : a.kv;
                const auto& n = grid.item[j];
                if (n.row.x!=src.row[q ? j : j-a.q.m].y || n.cols!=src.rows) return fail("V4 QKV norm operand");
                supported &= n.mode==(q ? 3u : 0u);
            }
            if (supported) {
                a.norms = allocate(sizeof grid,&grid); a.arrived = allocate(4,nullptr);
                if (!a.norms || !a.arrived) return fail("V4 QKV table");
                const bool tile = a.q.format==ds::Q8Halfwave && a.kv.format==ds::Q8Halfwave;
                install("vj_dspark_v4_qkv",a,prev.grid_x/256,tile ? 1u : a.kv.m);
                absorbed.push_back(previous);
            }
        } else if (d.symbol=="vj_ds41_hc_pre_fused_batch" && follows("vj_dspark_lookup_batch") && enabled("lookup")) {
            Lookup a{};
            if (!get(d.args,a.pre) || !get(prev.args,a.embed) || a.pre.n!=a.embed.n || d.grid_x!=25*256 ||
                table.size()!=144*a.pre.n) return fail("V4 lookup geometry");
            for (unsigned j=0; j<a.pre.n; ++j) {
                vm::VjVmOpDesc e{}; uint64_t x; uint32_t dim;
                std::memcpy(&x,table.data()+144*j,8); std::memcpy(&dim,table.data()+144*j+124,4);
                if (!get(rows,e,j) || x!=e.ptr2 || dim!=e.cols || e.rows!=4 || (e.ptr3 && e.ptr3!=4))
                    return fail("V4 lookup broadcast");
            }
            install("vj_dspark_v4_lookup",a,25,a.pre.n);
            absorbed.push_back(previous);
        } else if ((d.symbol=="vj_router_sqrtsf_topp_r1k3_batch" || d.symbol=="vj_router_sqrtsf_topp_r2k3_batch") &&
                   follows("vj_dspark_f32_v3_batch") && enabled("router")) {
            Router a{};
            if (!get(d.args,a.route) || !get(prev.args,a.logits) || a.route.n!=a.logits.n ||
                table.size()!=80*a.route.n) return fail("V4 router geometry");
            unsigned groups = 0;
            for (unsigned j=0; j<a.route.n; ++j) {
                ds::F32Args f{}; uint64_t x; uint32_t shape[2];
                std::memcpy(&x,table.data()+80*j,8); std::memcpy(shape,table.data()+80*j+40,8);
                if (!get(rows,f,j) || f.y!=x || shape[0]!=1 || shape[1]!=f.rows || f.rows>128)
                    return fail("V4 router operand");
                const unsigned n = f.gemv_groups + ((f.q4 || f.q8) ? (f.cols+255)/256 : 0);
                if (j && n!=groups) return fail("V4 router pitch");
                groups = n;
            }
            a.arrived = allocate(4,nullptr);
            if (!a.arrived) return fail("V4 router arrival");
            // Producer owns the launch geometry. For Workgroup the x tail
            // is n quant grids after a single batch of weight rows.
            install("vj_dspark_v4_router",a,prev.grid_x/256,prev.grid_y);
            absorbed.push_back(previous);
        } else if (d.symbol=="vj_dspark_tile_norm" && follows("vj_ds41_hc_pre_batch") && enabled("head")) {
            Head a{};
            if (!get(prev.args,a.collapse) || !get(d.args,a.norm) || a.collapse.n!=a.norm.m ||
                rows.size()!=32*a.norm.m) return fail("V4 head geometry");
            for (unsigned j=0; j<a.norm.m; ++j) {
                uint64_t y; uint32_t dim;
                std::memcpy(&y,rows.data()+32*j+16,8); std::memcpy(&dim,rows.data()+32*j+28,4);
                if (y!=a.norm.row[j].x || dim!=a.norm.cols) return fail("V4 head input");
            }
            install("vj_dspark_v4_head",a,a.norm.m,1);
            absorbed.push_back(previous);
        } else if (d.symbol=="vj_dspark_ob_hcpost_v3" && enabled("ob")) {
            vjdsparkv3::ObHcPostV3Args a{};
            if (!get(d.args,a) || a.rows%8 || uint64_t(a.rows)*a.cols>=1ull<<32) return fail("V4 OB shape");
            install("vj_dspark_v4_ob",a,a.rows/8,1);
        } else if ((d.symbol=="vj_dspark_moe_gu_v3_batch" && enabled("gu")) ||
                   (d.symbol=="vj_dspark_moe_down_v3_batch" && enabled("down"))) {
            Batch b{};
            if (!get(d.args,b)) return fail("V4 MoE table");
            if (d.symbol=="vj_dspark_moe_gu_v3_batch") {
                ds::GateUpArgs g{};
                if (!get(table,g) || g.dim>5120) return fail("V4 GU shape");
                install("vj_dspark_v4_gu",b,d.grid_x/256,1);
            } else {
                ds::DownArgs g{};
                if (!get(table,g) || g.inter>72*32) return fail("V4 down shape");
                install("vj_dspark_v4_down",b,d.grid_x/256,b.n);
            }
        }
        prev = d; rows = std::move(table); previous = li; layer = current;
        return true;
    }
};
} // namespace vegajet::vmengine::dsparkbind
