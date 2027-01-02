import re
def ed(f,rs):
    s=open(f).read()
    for a,b in rs:
        c=s.count(a); assert c==1,(f,c,a[:90]); s=s.replace(a,b)
    open(f,'w').write(s)
s=open('core/ds41_iq1m_dense_r64.hpp').read()
i=s.index('// Second copy'); j=s.index('#pragma once')
s=s[:i]+'''// q_b, output_a and output_b (Q5_K) with 64 rows side by side: layout p8, ops/kernels/vj_ds41_iq1m_dense_p8.hpp. Off by default.
//   VJ_IQ_DENSE_R64=1  second copy beside the normal matrices, used by switch "r64" (to compare both in one load; costs card memory)
//   VJ_IQ_DENSE_R64=2  the matrices themselves are stored that way: no copy, prompt and decode always read p8, the switch is not needed
'''+s[j:]
open('core/ds41_iq1m_dense_r64.hpp','w').write(s)
ed('core/ds41_iq1m_dense_r64.hpp',[
('vj_ds41_iq1m_dense_r64.hpp"\n','vj_ds41_iq1m_dense_p8.hpp"\n'),
('''inline bool enabled() {
    static const bool v = [] { const char* e = std::getenv("VJ_IQ_DENSE_R64"); return e && *e == '1'; }();
    return v;
}
''','''inline int mode() {
    static const int v = [] { const char* e = std::getenv("VJ_IQ_DENSE_R64"); return e && (*e == '1' || *e == '2') && !e[1] ? *e - '0' : 0; }();
    return v;
}
inline bool enabled() { return mode() != 0; }
inline bool in_place() { return mode() == 2; }
'''),
('vegajet::ds41_iq1m_dense_r64::r64_bytes','vegajet::ds41_iq1m_dense_p8::p8_bytes'),
('// Address of the copy per card, looked up by the address of the normal matrix.','// Address of the p8 image per card, looked up by the address of the matrix (in place: the same address).'),
('''        return i == at[r].end() ? 0u : i->second;
    }
''','''        return i == at[r].end() ? 0u : i->second;
    }
    // The matrix itself is stored as p8: every kernel for the packed layout must refuse it.
    bool only(uint32_t r, uint64_t w) const { return w && find(r, w) == w; }
''')])
ed('core/offload/ram_engine.hpp',[
('second copy, 64 rows interleaved (VJ_IQ_DENSE_R64=1)','second copy, 64 rows side by side (VJ_IQ_DENSE_R64=1)'),
('if (dense_r64::enabled()) for (auto& a:dense)','if (dense_r64::enabled() && !dense_r64::in_place()) for (auto& a:dense)'),
('    static std::vector<uint8_t> r64_copy(','''    // In place: the slice itself becomes p8, same size. A slice whose rows do not fill whole sets is an error.
    static bool r64_in_place(const RamImage::Dense& d,unsigned r,std::vector<uint8_t>& cut) {
        const size_t nblk=dense_r64::in_place()?dense_r64::blocks(d.info.name,d.info.type,r):0;
        if (!nblk) return true;
        if (dense_r64::image_bytes(cut.size(),uint32_t(nblk))!=cut.size()) return false;
        std::vector<uint8_t> out(cut.size());
        vegajet::ds41_iq1m_dense_p8::pack(cut.data(),out.data(),cut.size()/(nblk*176),nblk);
        cut.swap(out);
        return true;
    }
    static std::vector<uint8_t> r64_copy('''),
('vegajet::ds41_iq1m_dense_r64::pack_r64(','vegajet::ds41_iq1m_dense_p8::pack('),
('cut.size()!=d.info.card_bytes[r]) return false;\n','cut.size()!=d.info.card_bytes[r] || !r64_in_place(d,r,cut)) return false;\n'),
('staging.size()!=d.info.card_bytes[r] ||\n','staging.size()!=d.info.card_bytes[r] || !r64_in_place(d,r,staging) ||\n')])
ed('core/offload/ram_target.hpp',[('            t.slice_off[r]=uint32_t(sl.offset_elems);\n','            if (dense_r64::in_place() && dense_r64::blocks(d.info.name,d.info.type,r)) dense_r64::images().at[r][t.handle[r]]=t.handle[r];\n            t.slice_off[r]=uint32_t(sl.offset_elems);\n')])
F='core/ds41_iq1m_flow_m6.hpp'
s=open(F).read()
i=s.index('    // Arguments of the r64 kernel for a matrix'); j=s.index('    // Stationary-activation kernel for one-row Q5_K products')
s=s[:i]+'''    // Arguments of the p8 kernels for a matrix that has such an image; false = shape or address not usable.
    static bool r64_args(uint32_t r, const FlowM6RankWsLayout& ws, const ds41_iq1m_dense_abi::DenseF32Args& a,
                         ds41_iq1m_dense_abi::DenseR64Args& o) {
        const uint32_t ng = a.n_groups ? a.n_groups : 1u, nblk = a.cols >> 8, sets = (a.rows + 63u) >> 6;
        if (!a.m_tokens || a.m_tokens > 6u || a.add_to_out || !a.rows || !nblk || (a.cols & 255u) || nblk > 20u ||
            (ng > 1u && ((a.rows & 63u) || a.x_stride < a.cols * ng)) || sets * ng > FlowM6RankWsLayout::kR64MaxSets ||
            sets * ng * nblk > FlowM6RankWsLayout::kR64MaxTiles || !ws.r64_part || !ws.r64_cnt) return false;
        if (a.m_tokens > 1u && ((a.x_stride & 3u) || a.x_stride < a.cols * ng || a.y_stride < a.rows * ng)) return false;
        o = {dense_r64::images().find(r, a.w_ptr), a.x_f32, a.y_out, ws.r64_part, ws.r64_cnt, a.rows * ng, nblk, sets, a.abi};
        return o.w_ptr != 0u;
    }
    static bool use_r64(uint32_t r, const ds41_iq1m_dense_abi::DenseF32Args& a) {
        return flowsw::on(flowsw::kDenseR64) || dense_r64::images().only(r, a.w_ptr);
    }
    // One to six rows on the p8 image (switch r64, or always when the matrix is stored that way). The switch without an image is an
    // error, never a silent baseline.
    template <class EnqueueKernel>
    static bool launch_q5k_r64(EnqueueKernel& launch, uint32_t r, const FlowM6RankWsLayout& ws,
                               const ds41_iq1m_dense_abi::DenseF32Args& a, const vjposthcm6::Args* mix6 = nullptr) {
        if (!use_r64(r, a)) return launch_q5k_wide(launch, a, mix6);
        ds41_iq1m_dense_abi::DenseR64Args o{};
        if (mix6 || !r64_args(r, ws, a, o)) return false;
        if (a.m_tokens > 1u) {
            static constexpr const char* const names[] = {"vj_ds41_iq1m_dense_q5k_p8_m2_f32", "vj_ds41_iq1m_dense_q5k_p8_m3_f32",
                "vj_ds41_iq1m_dense_q5k_p8_m4_f32", "vj_ds41_iq1m_dense_q5k_p8_m5_f32", "vj_ds41_iq1m_dense_q5k_p8_m6_f32"};
            const ds41_iq1m_dense_abi::DenseP8RowsArgs p{o.w_ptr, o.x_f32, o.y_out, o.part_ptr, o.cnt_ptr, o.rows, o.nblk, o.sets, a.x_stride, a.y_stride, o.abi};
            if (!launch(names[a.m_tokens - 2u], 8u * 64u, (o.rows + 63u) >> 6, p, 64u)) return false;
        } else if (!launch("vj_ds41_iq1m_dense_q5k_p8_row1_f32", o.nblk * 64u, (o.rows + 63u) >> 6, o, 64u)) return false;
        if (++dense_r64::ran() == 360u) std::fprintf(stderr, "DENSE_R64 ran launches=360 (one step, 3 cards), switch=r64\\n");
        return true;
    }
'''+s[j:]
def r(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a[:80]); s=s.replace(a,b)
r('const bool mix6_qb = (r == 0u && overlap_hc_mix && mixpair_m6_q5_eligible(m, qb));','const bool mix6_qb = (r == 0u && overlap_hc_mix && mixpair_m6_q5_eligible(m, qb) && !use_r64(r, qb)); // p8: the mix runs by itself below')
r('if (flowsw::on(flowsw::kRow1Pairs) && !flowsw::on(flowsw::kDenseR64) &&','if (flowsw::on(flowsw::kRow1Pairs) && !use_r64(r, oa) && !use_r64(r, ob) &&')
m=re.search(r'    static constexpr uint32_t kR64PartBytes = .*\n',s)
s=s.replace(m[0],'    static constexpr uint32_t kR64PartBytes = kR64MaxSets * 32768u;                          // 6,291,456 B, only with VJ_IQ_DENSE_R64; one row needs 262,144 B of it\n')
open(F,'w').write(s)
