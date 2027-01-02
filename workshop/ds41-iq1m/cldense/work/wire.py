import re
def ed(p,*rs):
    s=open(p).read()
    for a,b in rs:
        assert s.count(a)==1,(p,s.count(a),a[:80]); s=s.replace(a,b)
    open(p,'w').write(s)
ed('core/ds41_iq1m_switches.hpp',
 ('    kDownRows    = 1u << 30,','    kDenseR64    = 1u << 31, // one row: q_b, output_a, output_b and head on the 64-row interleaved copy (needs VJ_IQ_DENSE_R64=1 at load)\n    kDownRows    = 1u << 30,'),
 ('{"downrows", kDownRows, nullptr},','{"downrows", kDownRows, nullptr},\n    {"r64", kDenseR64, nullptr},'))
ed('core/kernarg_pointers.inc',('{"vj_ds41_iq1m_dense_q5k_row1_f32", 56u, 0x7ull},','{"vj_ds41_iq1m_dense_q5k_row1_f32", 56u, 0x7ull},\n{"vj_ds41_iq1m_dense_q5k_r64_row1_f32", 56u, 0x1full},'))
ed('ops/kernels/hsaco_gates.txt',('vj_ds41_iq1m_dense_q5k_row1_f32 tiled\n','vj_ds41_iq1m_dense_q5k_row1_f32 tiled\nvj_ds41_iq1m_dense_q5k_r64_row1_f32 tiled\n'))
l=[x for x in open('cmake/hsaco_manifest.cmake') if 'NAME vj_ds41_iq1m_dense_row1 ' in x][0]
ed('cmake/hsaco_manifest.cmake',(l,l+'vj_hsaco_register(NAME vj_ds41_iq1m_dense_r64 SRC ops/kernels/vj_ds41_iq1m_dense_r64.hip LANE ds41_step0)\n'))
open('ops/kernels/vj_ds41_iq1m_dense_r64.kernargs','w').write('# One-row Q5_K product on the r64 layout\nvj_ds41_iq1m_dense_q5k_r64_row1_f32 56\n')
ed('core/ds41_iq1m_flow_m6.hpp',
 ('#include "core/ds41_iq1m_switches.hpp"\n','#include "core/ds41_iq1m_switches.hpp"\n#include "core/ds41_iq1m_dense_r64.hpp"\n'),
 ('    uint64_t csa_status = 0;\n    uint64_t total_bytes = 0;','    uint64_t csa_status = 0;\n    uint64_t r64_part = 0;      // block sums of the one-row r64 kernel\n    uint64_t r64_cnt = 0;       // its arrival counters: zeroed once, every launch returns them to zero\n    uint64_t total_bytes = 0;'),
 ('        l.csa_status = take(64u);\n','        l.csa_status = take(64u);\n        if (dense_r64::enabled()) { l.r64_part = take(kR64PartBytes); l.r64_cnt = take(kR64CntBytes); }\n'),
 ('    static constexpr uint32_t kMetaBytes = 256u;','    static constexpr uint32_t kR64MaxSets = 704u;                                            // output head: 674 sets of 64 rows\n    static constexpr uint32_t kR64PartBytes = kR64MaxSets * 20u * 64u * 4u;                  // 3,604,480 B, only with VJ_IQ_DENSE_R64=1\n    static constexpr uint32_t kR64CntBytes = kR64MaxSets * 64u;\n    static constexpr uint32_t kMetaBytes = 256u;'),
 ('launch_q5k_wide(launch, qb, mix6_qb ? overlap_hc_mix : nullptr);','launch_q5k_r64(launch, r, ws, qb, mix6_qb ? overlap_hc_mix : nullptr);'),
 ('if (!launch_q5k_wide(launch, oa)) return false;','if (!launch_q5k_r64(launch, r, ws, oa)) return false;'),
 ('if (!launch_q5k_wide(launch, ob)) return false;','if (!launch_q5k_r64(launch, r, ws, ob)) return false;'),
 ('    // Stationary-activation kernel for one-row Q5_K products','''    // Arguments of the r64 kernel for a matrix that has a copy; false = shape or address not usable.
    static bool r64_args(uint32_t r, const FlowM6RankWsLayout& ws, const ds41_iq1m_dense_abi::DenseF32Args& a,
                         ds41_iq1m_dense_abi::DenseR64Args& o) {
        const uint32_t ng = a.n_groups ? a.n_groups : 1u, nblk = a.cols >> 8, sets = (a.rows + 63u) >> 6;
        if (a.m_tokens != 1u || a.add_to_out || !a.rows || !nblk || (a.cols & 255u) || nblk > 20u ||
            (ng > 1u && ((a.rows & 63u) || a.x_stride < a.cols * ng)) || sets * ng > FlowM6RankWsLayout::kR64MaxSets ||
            !ws.r64_part || !ws.r64_cnt) return false;
        o = {dense_r64::images().find(r, a.w_ptr), a.x_f32, a.y_out, ws.r64_part, ws.r64_cnt, a.rows * ng, nblk, sets, a.abi};
        return o.w_ptr != 0u;
    }
    // One row on the 64-row interleaved copy (switch r64). The switch without a copy is an error, never a silent baseline.
    template <class EnqueueKernel>
    static bool launch_q5k_r64(EnqueueKernel& launch, uint32_t r, const FlowM6RankWsLayout& ws,
                               const ds41_iq1m_dense_abi::DenseF32Args& a, const vjposthcm6::Args* mix6 = nullptr) {
        if (!dense_m1(a.m_tokens) || !flowsw::on(flowsw::kDenseR64)) return launch_q5k_wide(launch, a, mix6);
        ds41_iq1m_dense_abi::DenseR64Args o{};
        if (!r64_args(r, ws, a, o)) return false;
        return launch("vj_ds41_iq1m_dense_q5k_r64_row1_f32", o.nblk * 64u, (o.rows + 63u) >> 6, o, 64u);
    }
    // Stationary-activation kernel for one-row Q5_K products'''))
ed('core/ds41_iq1m_kfd_backend.hpp',('        const kfd::LoadedKernel* q5k_row1 = nullptr;','        const kfd::LoadedKernel* q5k_row1 = nullptr;\n        const kfd::LoadedKernel* q5k_r64 = nullptr;'))
ed('core/ds41_iq1m_kfd_backend.cpp',
 ('            if (!dev_.load_hsaco(r, dir + "/vj_ds41_iq1m_dense_row1.hsaco", err)) return false;','            if (!dev_.load_hsaco(r, dir + "/vj_ds41_iq1m_dense_row1.hsaco", err)) return false;\n            if (dense_r64::enabled() && !dev_.load_hsaco(r, dir + "/vj_ds41_iq1m_dense_r64.hsaco", err)) return false;'),
 ('        kc.q5k_row1 = kernel(r, "vj_ds41_iq1m_dense_q5k_row1_f32");','        kc.q5k_row1 = kernel(r, "vj_ds41_iq1m_dense_q5k_row1_f32");\n        kc.q5k_r64 = kernel(r, "vj_ds41_iq1m_dense_q5k_r64_row1_f32");\n        if (dense_r64::enabled() && !kc.q5k_r64) return set_err(err, "enable_flow_m6: VJ_IQ_DENSE_R64 needs vj_ds41_iq1m_dense_r64.hsaco");'),
 ('    if (std::strcmp(name, "vj_ds41_iq1m_dense_q5k_row1_f32") == 0) return kc.q5k_row1;','    if (std::strcmp(name, "vj_ds41_iq1m_dense_q5k_row1_f32") == 0) return kc.q5k_row1;\n    if (std::strcmp(name, "vj_ds41_iq1m_dense_q5k_r64_row1_f32") == 0) return kc.q5k_r64;'),
 ('            !dev_.upload_to_vram(r, flow6_ws_layout_[r].csa_status, zeros, 64u)) {','            !dev_.upload_to_vram(r, flow6_ws_layout_[r].csa_status, zeros, 64u) ||\n            (flow6_ws_layout_[r].r64_cnt &&\n             !dev_.upload_to_vram(r, flow6_ws_layout_[r].r64_cnt, std::vector<uint8_t>(FlowM6RankWsLayout::kR64CntBytes).data(),\n                                  FlowM6RankWsLayout::kR64CntBytes))) {'),
 ('''            if (row1) { g.grid_x = one.groups * one.block; g.block_x = one.block; }
            if (!g.valid() ||''','''            if (row1) { g.grid_x = one.groups * one.block; g.block_x = one.block; }
            if (m_tokens == 1u && flowsw::on(flowsw::kDenseR64)) { // 64-row interleaved copy; no copy = error
                DenseF32Args plain = a;
                plain.add_to_out = 0u;
                DenseR64Args o{};
                if (!flow6_k_[r].q5k_r64 || !FlowM6Dispatch::r64_args(r, flow6_ws_layout_[r], plain, o) ||
                    !dev_.enqueue_kernel(r, *flow6_k_[r].q5k_r64, o.nblk * 64u, o.sets, 1u, 64u, 1u, 1u, &o, sizeof(o), true))
                    return drain_err();
            } else if (!g.valid() ||'''))
ed('core/offload/ram_engine.hpp',
 ('        Sizes offset{};\n        std::array<DenseSlice,3> slice{};','        Sizes offset{};\n        Sizes r64_offset{}, r64_bytes{}; // second copy, 64 rows interleaved (VJ_IQ_DENSE_R64=1)\n        std::array<DenseSlice,3> slice{};'),
 ('            for (auto& p:planes[r]) p.offset-=gap;','            for (auto& p:planes[r]) p.offset-=gap;\n            for (auto& d:dense) if (d.r64_bytes[r]) d.r64_offset[r]-=gap;'),
 ('            slab[r]=align_up(slab[r],4096);\n','''            size_t r64_total=0;
            if (dense_r64::enabled()) for (auto& a:dense) if (a.info.mode!=DenseSplitMode::CpuRam)
                if (auto nblk=dense_r64::blocks(a.info.name,a.info.type,r)) {
                    a.r64_bytes[r]=dense_r64::image_bytes(a.info.card_bytes[r],nblk);
                    if (!take(a.r64_bytes[r],a.r64_offset[r])) return false;
                    r64_total+=a.r64_bytes[r];
                }
            if (r64_total) std::fprintf(stderr,"DERIVED dense r64 copy rank=%u bytes=%zu\\n",r,r64_total);
            slab[r]=align_up(slab[r],4096);
'''),
 ('                std::lock_guard<std::mutex> hold(lane[r]);\n                if (!dev.sdma_upload(r,base[r]+d.offset[r],cut.data(),cut.size())) return false;','                std::vector<uint8_t> copy=r64_copy(d,r,cut);\n                std::lock_guard<std::mutex> hold(lane[r]);\n                if (!dev.sdma_upload(r,base[r]+d.offset[r],cut.data(),cut.size()) ||\n                    (!copy.empty() && !dev.sdma_upload(r,base[r]+d.r64_offset[r],copy.data(),copy.size()))) return false;'),
 ('                    !dev.sdma_upload(r,base[r]+d.offset[r],staging.data(),staging.size())) return false;\n                if (!r &&','                    !dev.sdma_upload(r,base[r]+d.offset[r],staging.data(),staging.size())) return false;\n                if (auto copy=r64_copy(d,r,staging); !copy.empty() && !dev.sdma_upload(r,base[r]+d.r64_offset[r],copy.data(),copy.size())) return false;\n                if (!r &&'),
 ('    bool load_dense(const GgufShardSet& g,unsigned threads,std::string& err) {','''    static std::vector<uint8_t> r64_copy(const RamImage::Dense& d,unsigned r,const std::vector<uint8_t>& packed) {
        std::vector<uint8_t> out(d.r64_bytes[r]);
        if (const size_t nblk=out.empty()?0:dense_r64::blocks(d.info.name,d.info.type,r))
            vegajet::ds41_iq1m_dense_r64::pack_r64(packed.data(),out.data(),packed.size()/(nblk*176),nblk);
        return out;
    }
    bool load_dense(const GgufShardSet& g,unsigned threads,std::string& err) {'''))
s=open('core/offload/ram_engine.hpp').read(); i=s.index('#include "'); s=s[:i]+'#include "core/ds41_iq1m_dense_r64.hpp"\n'+s[i:]; open('core/offload/ram_engine.hpp','w').write(s)
ed('core/offload/ram_target.hpp',
 ('            t.handle[r]=s.base[r]+d.offset[r];\n','''            t.handle[r]=s.base[r]+d.offset[r];
            if (d.r64_bytes[r]) { // the copy lies behind the KV planes, inside the slab
                if (d.r64_offset[r]>a.slab[r] || d.r64_bytes[r]>a.slab[r]-d.r64_offset[r]) return false;
                dense_r64::images().at[r][t.handle[r]]=s.base[r]+d.r64_offset[r];
            }
'''))
