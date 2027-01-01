def sub(f,a,b,c=1):
    s=open(f).read(); assert s.count(a)==c,(a,s.count(a)); open(f,'w').write(s.replace(a,b))
W='core/ds41_iq1m_window_trace.hpp'; T='tools/iq_spec_decode.hpp'; R='core/ds41_iq1m_runtime.cpp'; P='core/ds41_iq1m_prefill_engine.hpp'; F='core/ds41_iq1m_prefill_flow_m6.hpp'; B='core/ds41_iq1m_prefill_rollback.hpp'
sub(W,'    int until = -1;','''    // Values of the last layers (diagnostic). First key: rows of the step, 9 = the reference. Second: 0..2 mean stream entering layers 37..39,
    // 3 attention output, 4 input and 5 output of the experts of layer 39; reference only: 6 four streams entering layer 39, 7 the site factors
    // (carry, pre, post, comb of attention, then of experts), 8 streams after attention, 9 streams after the experts, 10 attention input.
    std::map<std::pair<unsigned, unsigned>, std::vector<float>> stage; bool stages = false;
    double push = 0; unsigned push_layer = 39, push_seed = 0; // relative noise the reference adds to its streams entering push_layer
    std::vector<std::pair<unsigned, unsigned>> far; // (layer, value) of codes taken over that were not near a tie
    // Second rule, fixed before survey5: the same absolute bound for every value, 5e-3 of the block scale where the block maximum is 224..448.
    static constexpr double kScaleBound = 5e-3; unsigned scale_far = 0; double scale_most = 0;
    int until = -1;''')
sub(W,'wide_flips += wide;','''wide_flips += wide;
        const double units = std::fabs(x - edge) * (std::strcmp(what, "window") ? 448.0 / 6.0 : 1.0); const bool off = std::abs(own - taken_code) != 1 || !(units <= kScaleBound);
        if (units > scale_most) scale_most = units; scale_far += off; if (off) far.push_back({layer, index});''')
sub(R,'        float apre[4] = {1.0f, 0.0f, 0.0f, 0.0f}, apost[4] = {}, acomb[16] = {};\n        if (has_mhc_ && lh.has_hc_attn) {','''        const bool stages = WindowTrace::on() && window_trace.stages && !peer && has_mhc_;
        const auto keep = [&](unsigned s, const std::vector<float>& v, size_t n) { window_trace.stage[{9u, s}].assign(v.begin(), v.begin() + long(n)); };
        if (stages && window_trace.push != 0 && L == window_trace.push_layer) {
            uint32_t s = 2463534242u + 7919u * window_trace.push_seed; // plus or minus push, a fixed pattern per seed
            for (auto& v : hc) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; v = float(double(v) * (1.0 + (s & 1u ? window_trace.push : -window_trace.push))); }
        }
        if (stages && L >= 37u && L < 40u) {
            auto& t = window_trace.stage[{9u, L - 37u}]; t.resize(m.hidden);
            for (uint32_t i = 0; i < m.hidden; ++i) t[i] = float((double(hc[i]) + hc[m.hidden + i] + hc[2u * m.hidden + i] + hc[3u * m.hidden + i]) / 4.0);
            if (L == 39u) keep(6u, hc, hc.size());
        }
        float apre[4] = {1.0f, 0.0f, 0.0f, 0.0f}, apost[4] = {}, acomb[16] = {};
        if (has_mhc_ && lh.has_hc_attn) {''')
sub(R,'            if (!run_layer_attn_tok(L,pos,normed.data(),delta,err,inputs,direct_sink())) return false;\n','''            if (stages && L == 39u) { keep(10u, normed, m.hidden); auto& f = window_trace.stage[{9u, 7u}]; f.assign(carry_pre, carry_pre + 4); f.insert(f.end(), apre, apre + 4); f.insert(f.end(), apost, apost + 4); f.insert(f.end(), acomb, acomb + 16); }
            if (!run_layer_attn_tok(L,pos,normed.data(),delta,err,inputs,direct_sink())) return false;
            if (stages && L == 39u) keep(3u, delta, m.hidden);
''')
sub(R,'        if (!run_layer_ffn_m1(L,step,normed.data(),joined?gate:nullptr,delta,err,direct_sink())) return false;\n','''        if (stages && L == 39u) { keep(4u, normed, m.hidden); keep(8u, hc, hc.size()); auto& f = window_trace.stage[{9u, 7u}]; f.insert(f.end(), fpre, fpre + 4); f.insert(f.end(), fpost, fpost + 4); f.insert(f.end(), fcomb, fcomb + 16); }
        if (!run_layer_ffn_m1(L,step,normed.data(),joined?gate:nullptr,delta,err,direct_sink())) return false;
        if (stages && L == 39u) keep(5u, delta, m.hidden);
''')
sub(R,'            std::memcpy(carry_pre, fpre, sizeof(carry_pre));\n','            std::memcpy(carry_pre, fpre, sizeof(carry_pre));\n            if (stages && L == 39u) keep(9u, hc, hc.size());\n')
sub(P,'                if (l == 0u && n == 1u) {\n                    if (const char* dp = std::getenv("VJ_IQ_DUMP_FLOW_FFN"))','                if (l == 39u && window_trace.stages && !PrefillKfd::FlowVerify::read_stages(b, window_trace.stage[{n, 3u}], window_trace.stage[{n, 4u}], window_trace.stage[{n, 5u}]))\n                    return fail("FlowVerify stage read");\n                if (l == 0u && n == 1u) {\n                    if (const char* dp = std::getenv("VJ_IQ_DUMP_FLOW_FFN"))')
sub(F,'    template <class Backend>\n    static bool dump_scratch_y_all(','''    // Diagnostic: attention output, expert input and summed expert output of row 0 after the last chained layer.
    template <class Backend>
    static bool read_stages(Backend& b, std::vector<float>& attn, std::vector<float>& in, std::vector<float>& out) {
        attn.resize(kHidden); in.resize(kHidden); out.assign(kHidden, 0.f); std::vector<float> part(kHidden);
        if (!b.dev_.download_from_vram(0u, attn.data(), b.flow6_layout_.y_out, kHidden * sizeof(float)) || !b.dev_.download_from_vram(0u, in.data(), b.scratch_[0].x_f32, kHidden * sizeof(float))) return false;
        for (uint32_t r = 0; r < 3u; ++r) { if (!b.dev_.download_from_vram(r, part.data(), b.scratch_[r].y_f32, kHidden * sizeof(float))) return false; for (uint32_t i = 0; i < kHidden; ++i) out[i] += part[i]; }
        return true;
    }

    template <class Backend>
    static bool dump_scratch_y_all(''')
sub(B,'    template <class Engine> void compressed(','    template <class Engine> static const std::vector<uint8_t>& ring(const Engine& e,unsigned l) { return e.layer_h_[l].win_kv; }\n    template <class Engine> void compressed(')
# the survey
sub(T,'flowsw::mask()=m==1u?a.opt_m1:a.opt_m6; unsigned seen=0;','flowsw::mask()=m==1u?narrow_mask:a.opt_m6; unsigned seen=0;')
sub(T,'std::vector<float> got(6*V); bool wrote=true, fresh=true;','uint32_t narrow_mask=a.opt_m1; std::vector<float> got(6*V); bool wrote=true, fresh=true, record=true;')
sub(T,'        if (ok && kind>=0) for (uint32_t l=0;l<L;l++) {','        if (ok && kind>=0 && record) for (uint32_t l=0;l<L;l++) {')
sub(T,'        if (ok && kind>=0) for (unsigned s=0;s<4;s++) tx->compressed(','        if (ok && kind>=0) if (const auto* tap=tx->captured_dspark_taps(0u)) for (unsigned s=0;s<3;s++) window_trace.stage[{m,s}].assign((*tap)[s].begin(),(*tap)[s].end());\n        if (ok && kind>=0) for (unsigned s=0;s<4;s++) tx->compressed(')
sub(T,'w.farthest=0; w.tell_flips=true; w.until=until;','w.farthest=0; w.far.clear(); w.scale_far=0; w.scale_most=0; w.tell_flips=true; w.until=until; for (unsigned s=0;s<11;s++) w.stage.erase({9u,s});')
sub(T,'(p.name=="prose2" && q==63);\n        const double most','(p.name=="prose2" && q==63);\n        const bool second=w.taken==L && !w.scale_errors && !w.cmp_scale && !w.scale_far && !w.routes_off && w.routes_seen==L;\n        const double most')
sub(T,'over+=rel>limit; tested++; }','over+=rel>limit; tested++; second_bad+=!second || most>layer_limit; }')
sub(T,'unsigned bad=0, over=0, tested=0;','unsigned bad=0, over=0, tested=0, second_bad=0;')
sub(T,'largest router difference of a layer=%.2e%s%s\\n",','largest router difference of a layer=%.2e farthest in units of the block scale=%.2e beyond 5e-3=%u%s%s\\n",')
sub(T,'w.routes_off,w.routes_seen,most,rel>limit','w.routes_off,w.routes_seen,most,w.scale_most,w.scale_far,rel>limit')
sub(T,'or a layer above 1e-5): %u\\n"','or a layer above 1e-5): %u, with the bound in units of the block scale: %u\\n"')
sub(T,'worst[0],over,tested,bad);','worst[0],over,tested,bad,second_bad);')
sub(T,'cmp|=kv[0][s]!=kv[1][s] || key[0][s]!=key[1][s];','cmp|=kv[0][s].size()>kv[1][s].size() || key[0][s].size()>key[1][s].size() || !std::equal(kv[0][s].begin(),kv[0][s].end(),kv[1][s].begin()) || !std::equal(key[0][s].begin(),key[0][s].end(),key[1][s].begin()); // the six-row step stores further rows for its filler tokens')
sub(T,'x>limit && window_trace.wide_flips==1?"noticed"','x>limit && std::find(window_trace.far.begin(),window_trace.far.end(),std::make_pair(13u,unsigned(v)))!=window_trace.far.end()?"noticed"')
s=open(T).read(); a='const bool control=ce && *ce==\'1\';'; assert s.count(a)==1
s=s.replace(a,'''const bool control=ce && (*ce=='1' || *ce=='2'), few=ce && *ce=='2'; // 2: the open places with the values of the last layers, and new places for the second rule
    const auto open_place=[&](uint32_t q) { return (p.name=="code1" && (q==20 || q==24 || q==40)) || (p.name=="prose2" && (q==7 || q==63)); };
    const auto listed=[&](uint32_t q) { return open_place(q) || (p.name=="code1full" && q>=90 && q<150); };''')
a='        if (!one(q,6u,in,0u,1)) return false; std::copy_n(got.begin(),V,wide.begin());'; assert s.count(a)==1
s=s.replace(a,'''        if (few && !listed(q)) { if (!one(q,1u,&t[q],1u,-1)) return false; continue; }
        const bool inner=few && open_place(q); window_trace.stages=inner;
'''+a)
a='            // the first layer where the stored rows of the two steps differ'; assert s.count(a)==1
s=s.replace(a,'''            if (inner) {
                static const char* const name[6]{"stream into 37","stream into 38","stream into 39","attention output 39","expert input 39","expert output 39"};
                const auto apart=[&](const std::vector<float>& x,const std::vector<float>& y) { if (x.size()!=y.size() || x.empty()) return -1.; double dd=0,xx=0; for (size_t i=0;i<x.size();i++) { const double c=double(x[i])-y[i]; dd+=c*c; xx+=double(y[i])*y[i]; } return std::sqrt(dd/xx); };
                auto& w=window_trace; std::vector<float> base; std::vector<std::vector<float>> own(6); double r=0;
                std::FILE* g=std::fopen((std::string(std::getenv("VJ_SPEC_SURVEY"))+".layer39."+p.name+"."+std::to_string(q)).c_str(),"wb"); if (!g) { err="layer file"; return false; }
                const auto save=[&](const std::string& n,const void* x,size_t z) { char h[40]{}; std::snprintf(h,40,"%s",n.c_str()); const uint64_t size=z; wrote=wrote && std::fwrite(h,40,1,g)==1 && std::fwrite(&size,8,1,g)==1 && (!z || std::fwrite(x,z,1,g)==1); };
                const auto& ring=PrefillEngine::VerifyTx::ring(e,39u); save("window ring before",ring.data(),ring.size());
                for (int kind=0;kind<2;kind++) { // the reference again, now with its inner values, against the step it follows
                    const unsigned from=kind?6u:1u; const std::string k=kind?"six ":"one ";
                    if (!follow(q,kind,kind?wide.data():narrow.data(),r,-1,kind?"six again":"one again")) return false; if (!kind) { base=ref; for (unsigned s=0;s<6;s++) own[s]=w.stage[{9u,s}]; }
                    for (unsigned s=0;s<6;s++) std::fprintf(stderr,"STAGE %s pos=%u follows=%s%s relL2=%.3e\\n",p.name.c_str(),q,k.c_str(),name[s],apart(w.stage[{9u,s}],w.stage[{from,s}]));
                    for (unsigned s=0;s<11;s++) { const auto& x=w.stage[{9u,s}]; save(k+"reference "+std::to_string(s),x.data(),x.size()*4); if (s<6) { const auto& y=w.stage[{from,s}]; save(k+"step "+std::to_string(s),y.data(),y.size()*4); } }
                    for (unsigned from2:{9u,from}) { const auto& x=w.scores.at({from2,39u,q}); save(k+(from2==9u?"reference scores":"step scores"),x.data(),384*4); const auto& i=w.experts.at({from2,39u,q}); save(k+(from2==9u?"reference experts":"step experts"),i.data(),24); }
                    save(k+"stored row",w.rows.at({from,39u,q}).data(),W); save(k+"compressed rows of 20",kv[kind][3].data(),kv[kind][3].size()); save(k+"logits",kind?wide.data():narrow.data(),V*4); save(k+"reference logits",ref.data(),V*4);
                }
                if (std::fclose(g) || !wrote) { err="layer file"; return false; }
                for (unsigned layer:{38u,39u}) for (unsigned pattern=0;pattern<2;pattern++) for (double size:{3e-7,-3e-7}) { // how strongly does the model itself answer noise?
                    w.push=size; w.push_layer=layer; w.push_seed=pattern; const bool ok=follow(q,0,narrow.data(),r,-1,"pushed"); w.push=0; if (!ok) return false;
                    std::fprintf(stderr,"PUSH %s pos=%u layer=%u noise=%+.0e pattern=%u logits against the unpushed reference relL2=%.3e",p.name.c_str(),q,layer,size,pattern,distance(ref,base.data())); for (unsigned s=2;s<6;s++) std::fprintf(stderr," | %s %.2e",name[s],apart(w.stage[{9u,s}],own[s])); std::fputc('\\n',stderr);
                }
            }
'''+a)
a='            fresh=true;\n        }\n'; assert s.count(a)==1
s=s.replace(a,'''            fresh=true;
            if (inner && p.name=="code1" && q==40u) { // the one-row step with ever fewer of its newer kernels; every set has run on the cards before as a one-row step
                record=false; std::vector<float> arm(V);
                for (uint32_t mask:{a.opt_m1,0x1f597ffeu,0x1e597ffeu,0xe497ffeu,0x6497ffeu,0x6497f7eu,0x6497f3eu,0x4494b3eu,0x449482eu,0x4484802u,0x87002u,0x84402u,0x84082u,0x84042u,0x84032u,0x84002u}) {
                    narrow_mask=mask; const bool ok=one(q,1u,&t[q],0u,0); narrow_mask=a.opt_m1; if (!ok) return false; std::copy_n(got.begin(),V,arm.begin());
                    double r=0; if (!follow(q,0,arm.data(),r,-1,"switch set")) return false;
                    std::fprintf(stderr,"SWITCHES %s pos=%u set=0x%x against the older path following it relL2=%.3e, against today's one-row step %.3e%s, layer 39 router %.3e [%s]\\n",p.name.c_str(),q,mask,r,distance(arm,narrow.data()),std::memcmp(arm.data(),narrow.data(),V*4)?"":" (bit-equal)",
                        [&]{ const auto &x=window_trace.scores.at({9u,39u,q}),&y=window_trace.scores.at({1u,39u,q}); double dd=0,xx=0; for (size_t i=0;i<384;i++) { const double c=double(x[i])-y[i]; dd+=c*c; xx+=double(y[i])*y[i]; } return std::sqrt(dd/xx); }(),flowsw::text(mask).c_str());
                }
                record=true;
            }
            window_trace.stages=false;
        }
''')
open(T,'w').write(s)
