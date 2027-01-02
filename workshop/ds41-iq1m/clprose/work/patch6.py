import re
def rd(f): return open(f).read()
def wr(f,s): open(f,'w').write(s)
def sub(f,a,b,c=1):
    s=rd(f); assert s.count(a)==c,(a[:90],s.count(a)); wr(f,s.replace(a,b))
W='core/ds41_iq1m_window_trace.hpp'; T='tools/iq_spec_decode.hpp'; R='core/ds41_iq1m_runtime.cpp'; P='core/ds41_iq1m_prefill_engine.hpp'; F='core/ds41_iq1m_prefill_flow_m6.hpp'
s=rd(W); i=s.index('    // Values of the last layers (diagnostic).'); j=s.index('    std::map<std::pair<unsigned, unsigned>, std::vector<float>> stage;')
wr(W,s[:i]+'''    // Values inside layers 37..39 (diagnostic). First key: rows of the step, 9 = the reference. Second: 10 * (layer - 37) + stage. Stages: 0 four
    // streams entering, 1 site factors (attention: pre 4, post 4, comb 16; experts: the same), 2 attention input, 3 attention output, 4 streams after
    // attention, 5 expert input, 6 expert output, 7 streams after the experts. A step gives 1 (raw coefficients), 4, 5 and 6 only.
'''+s[j:])
s=rd(R)
s=s.replace('''        if (stages && L >= 37u && L < 40u) {
            auto& t = window_trace.stage[{9u, L - 37u}]; t.resize(m.hidden);
            for (uint32_t i = 0; i < m.hidden; ++i) t[i] = float((double(hc[i]) + hc[m.hidden + i] + hc[2u * m.hidden + i] + hc[3u * m.hidden + i]) / 4.0);
            if (L == 39u) keep(6u, hc, hc.size());
        }
''','''        const bool inside = stages && L >= 37u && L < 40u; const unsigned sb = inside ? 10u * (L - 37u) : 0u;
        if (inside) keep(sb, hc, hc.size());
''')
a=s.index('            if (stages && L == 39u) { keep(10u'); b=s.index('            if (!run_layer_attn_tok(L,pos,normed'); s=s[:a]+'            if (inside) { keep(sb + 2u, normed, m.hidden); auto& f = window_trace.stage[{9u, sb + 1u}]; f.assign(apre, apre + 4); f.insert(f.end(), apost, apost + 4); f.insert(f.end(), acomb, acomb + 16); }\n'+s[b:]
s=s.replace('            if (stages && L == 39u) keep(3u, delta, m.hidden);','            if (inside) keep(sb + 3u, delta, m.hidden);')
a=s.index('        if (stages && L == 39u) { keep(4u'); b=s.index('        if (!run_layer_ffn_m1(L,step,normed'); s=s[:a]+'        if (inside) { keep(sb + 5u, normed, m.hidden); keep(sb + 4u, hc, hc.size()); auto& f = window_trace.stage[{9u, sb + 1u}]; f.insert(f.end(), fpre, fpre + 4); f.insert(f.end(), fpost, fpost + 4); f.insert(f.end(), fcomb, fcomb + 16); }\n'+s[b:]
s=s.replace('        if (stages && L == 39u) keep(5u, delta, m.hidden);','        if (inside) keep(sb + 6u, delta, m.hidden);').replace('            if (stages && L == 39u) keep(9u, hc, hc.size());','            if (inside) keep(sb + 7u, hc, hc.size());')
assert 'L == 39u' not in s; wr(R,s)
sub(P,'                if (l == 39u && window_trace.stages && !PrefillKfd::FlowVerify::read_stages(b, window_trace.stage[{n, 3u}], window_trace.stage[{n, 4u}], window_trace.stage[{n, 5u}]))','                if (l >= 37u && window_trace.stages && !PrefillKfd::FlowVerify::read_stages(b, &window_trace.stage[{n, 10u * (l - 37u)}], [&](unsigned s) -> std::vector<float>& { return window_trace.stage[{n, 10u * (l - 37u) + s}]; }))')
sub(P,'                if (!PrefillKfd::M6Verify::ffn_flow_m6(b,e.tier_,image,l,e.plan_.layers[l],shared,\n                                                       ws.routes.data(),n,traffic,nullptr,nullptr,\n                                                       /*chain_open=*/true,','                if (window_trace.stages && l>=37u) pipe_next=false; // diagnostic: the buffers of this layer are read before the next one starts\n                if (!PrefillKfd::M6Verify::ffn_flow_m6(b,e.tier_,image,l,e.plan_.layers[l],shared,\n                                                       ws.routes.data(),n,traffic,nullptr,nullptr,\n                                                       /*chain_open=*/true,')
s=rd(F); a=s.index('    // Diagnostic: attention output, expert input'); b=s.index('    template <class Backend>\n    static bool dump_scratch_y_all('); wr(F,s[:a]+'''    // Diagnostic, row 0 after a layer whose successor has not started: streams after attention, coefficients of both sites, expert input (y_out,
    // checked against the reference in survey5) and the sum of the three partial expert outputs.
    template <class Backend, class Get>
    static bool read_stages(Backend& b, std::vector<float>*, Get get) {
        const auto& l = b.flow6_layout_; auto &f = get(1u), &st = get(4u), &in = get(5u), &out = get(6u); std::vector<float> part(kHidden);
        f.resize(48); st.resize(4u * kHidden); in.resize(kHidden); out.assign(kHidden, 0.f);
        if (!b.dev_.download_from_vram(0u, f.data(), l.coeffs[0], 96) || !b.dev_.download_from_vram(0u, f.data() + 24, l.coeffs[1], 96) ||
            !b.dev_.download_from_vram(0u, st.data(), l.streams, 4u * kHidden * sizeof(float)) || !b.dev_.download_from_vram(0u, in.data(), l.y_out, kHidden * sizeof(float))) return false;
        for (uint32_t r = 0; r < 3u; ++r) { if (!b.dev_.download_from_vram(r, part.data(), b.scratch_[r].y_f32, kHidden * sizeof(float))) return false; for (uint32_t i = 0; i < kHidden; ++i) out[i] += part[i]; }
        return true;
    }

'''+s[b:])
s=rd(T)
s=s.replace('for (unsigned s=0;s<11;s++) w.stage.erase({9u,s});','for (unsigned s=0;s<30;s++) w.stage.erase({9u,s});')
a=s.index('        if (ok && kind>=0) if (const auto* tap=tx->captured_dspark_taps(0u))'); b=s.index('\n',a)+1; s=s[:a]+s[b:]
s=s.replace('(q==20 || q==24 || q==40)) || (p.name=="prose2" && (q==7 || q==63)); };','(q==13 || q==24 || q==40)); }; // 24: a calm place, to prove the buffers; 13 and 40: the places furthest from the reference')
s=s.replace('open_place(q) || (p.name=="code1full" && q>=90 && q<150)','open_place(q)')
a=s.index('            if (inner) {'); b=s.index('            // the first layer where the stored rows of the two steps differ')
s=s[:a]+'''            if (inner) {
                static const char* const name[8]{"streams in","factors","attention input","attention output","streams after attention","expert input","expert output","streams out"};
                const auto apart=[&](const std::vector<float>& x,const std::vector<float>& y) { if (x.size()!=y.size() || x.empty()) return -1.; double dd=0,xx=0; for (size_t i=0;i<x.size();i++) { const double c=double(x[i])-y[i]; dd+=c*c; xx+=double(y[i])*y[i]; } return std::sqrt(dd/xx); };
                auto& w=window_trace; std::vector<float> base; double r=0;
                std::FILE* g=std::fopen((std::string(std::getenv("VJ_SPEC_SURVEY"))+".inner."+p.name+"."+std::to_string(q)).c_str(),"wb"); if (!g) { err="layer file"; return false; }
                const auto save=[&](const std::string& n,const void* x,size_t z) { char h[40]{}; std::snprintf(h,40,"%s",n.c_str()); const uint64_t size=z; wrote=wrote && std::fwrite(h,40,1,g)==1 && std::fwrite(&size,8,1,g)==1 && (!z || std::fwrite(x,z,1,g)==1); };
                for (unsigned l:{37u,38u,39u}) { const auto& ring=PrefillEngine::VerifyTx::ring(e,l); save("ring before "+std::to_string(l),ring.data(),ring.size()); }
                record=false; std::vector<float> arm(V);
                for (int k=0;k<3;k++) { // six rows, today's one-row step, the one-row step without its newer kernels
                    static const char* const who[3]{"six ","fast ","base "}; const unsigned from=k?1u:6u; const std::string n=who[k];
                    if (k==2) { narrow_mask=0x84002u; for (auto it=w.rows.begin();it!=w.rows.end();) it=std::get<0>(it->first)==1u?w.rows.erase(it):std::next(it); for (auto it=w.experts.begin();it!=w.experts.end();) it=std::get<0>(it->first)==1u?w.experts.erase(it):std::next(it);
                        for (auto it=w.route_bits.begin();it!=w.route_bits.end();) it=std::get<0>(it->first)==1u?w.route_bits.erase(it):std::next(it); const bool ok=one(q,1u,&t[q],0u,0); narrow_mask=a.opt_m1; if (!ok) return false; std::copy_n(got.begin(),V,arm.begin()); }
                    const float* own=k==0?wide.data():k==1?narrow.data():arm.data(); if (!follow(q,k==0,own,r,-1,k==0?"six inner":k==1?"fast inner":"base inner")) return false; if (k==1) base=ref;
                    std::fprintf(stderr,"INNER %s pos=%u %sagainst the older path following it: logits %.2e",p.name.c_str(),q,n.c_str(),r);
                    for (unsigned l=37;l<40;l++) for (unsigned s=0;s<8;s++) { const auto& x=w.stage[{9u,10*(l-37)+s}]; const std::string at=std::to_string(l)+" "+std::to_string(s); save(n+"reference "+at,x.data(),x.size()*4);
                        if (s==1 || (s>=4 && s<7)) { const auto& y=w.stage[{from,10*(l-37)+s}]; save(n+"step "+at,y.data(),y.size()*4); if (s>1) std::fprintf(stderr," | %u %s %.2e",l,name[s],apart(x,y)); } }
                    std::fputc('\\n',stderr);
                    for (unsigned l=37;l<40;l++) { const std::string at=" "+std::to_string(l); for (unsigned f2:{9u,from}) { const std::string m=n+(f2==9u?"reference":"step"); save(m+" scores"+at,w.scores.at({f2,l,q}).data(),384*4); save(m+" experts"+at,w.experts.at({f2,l,q}).data(),24); } save(n+"stored row"+at,w.rows.at({from,l,q}).data(),W); }
                    save(n+"compressed rows of 20",kv[k==0][3].data(),kv[k==0][3].size()); save(n+"logits",own,V*4); save(n+"reference logits",ref.data(),V*4);
                }
                record=true; if (std::fclose(g) || !wrote) { err="layer file"; return false; }
                for (unsigned layer:{30u,34u,38u}) for (unsigned pattern=0;pattern<6;pattern++) { // how far does plain noise of 3e-7 spread, no code changed?
                    w.push=3e-7; w.push_layer=layer; w.push_seed=pattern; const bool ok=follow(q,0,arm.data(),r,-1,"pushed"); w.push=0; if (!ok) return false;
                    std::fprintf(stderr,"PUSH %s pos=%u layer=%u pattern=%u logits against the unpushed reference relL2=%.3e codes taken over=%u\\n",p.name.c_str(),q,layer,pattern,distance(ref,base.data()),w.flips+w.cmp_flips);
                }
                fresh=true; window_trace.stages=false; if (!one(q,1u,&t[q],1u,-1)) return false;
                if (std::memcmp(narrow.data(),got.data(),V*4)) { err="reading the inner values changed the one-row step"; return false; }
                std::fprintf(stderr,"INNER %s pos=%u: the step with and without reading its inner values is bit-equal\\n",p.name.c_str(),q); continue;
            }
'''+s[b:]
wr(T,s)
