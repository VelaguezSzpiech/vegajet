S='/srv/dev/projects/ds41-iq1m/clprefill/work/stg/'
def sub(f,prs):
    t=open(S+f).read()
    for a,b in prs:
        assert t.count(a)==1,(f,t.count(a),a[:90]); t=t.replace(a,b)
    open(S+f,'w').write(t)
sub('core/ds41_iq1m_tile.hpp',[
('4 the Q5_K products also in two planes\n','4 the Q5_K products also in two planes, 8 engram by owner: larger engram buffers, packed expert inputs inside the index scratch\n    static constexpr unsigned engram_part=112; static constexpr uint64_t engram_shard=25600ull/256*2048*176; // rows of a card per part (three shards fill half a stage); bytes of a column shard of engram_kv\n    unsigned engram_bank=0; // rows of ex, en, pex\n'),
('T=cap,O=own,A=attn_cap,P=ys_cap,W=wave_cap,E=engram_cap;','T=cap,O=own,A=attn_cap,P=ys_cap,W=wave_cap,E=engram_bank=pack&8?std::max(engram_cap,3*engram_part):engram_cap;'),
('if (pack&1) { px=take(packed(T,H,pl)); psea=take(packed(T,1024,pl)); } if (pack&2) pxg=take(packed(W,H)); end=std::max(end,at);',
 '''const uint64_t behind=at; if (pack&8) at=iq; /* iq to score: read only between the queries and the choice of the keys, before attention; the experts come after it */
        if (pack&1) { px=take(packed(T,H,pl)); psea=take(packed(T,1024,pl)); } if (pack&2) pxg=take(packed(W,H)); if (pack&8) { if (at>base) return false; at=behind; } end=std::max(end,at);'''),
('mpy=take(std::max<uint64_t>(2*O*20480,2*E*102400ull));','mpy=take(std::max<uint64_t>(2*O*20480,2ull*engram_cap*102400ull));'),
(',E=at.pack&1?at.engram_cap:0,W=',',E=at.pack&1?at.engram_bank:0,W='),
('    std::vector<Layer> w; Sizes base{};\n','''    std::vector<Layer> w; Sizes base{};
    // Engram by owner: every card holds all three column shards of layers 1 and 14 and multiplies its own rows only. Needs TileLayout::pack bit 8.
    bool engram_own=false,engram_check=false; uint64_t engram_owned=0; kfd::KfdBuffer shards[3]{}; uint64_t engram_w[2][3][3]{}; // layer 1/14, shard, card
    static uint64_t shard_room() { return (TileLayout::engram_shard+4095)&~4095ull; }
    // Card s sends its shard through the mailbox of the next card, then of the one after it. check: original and copy meet in host memory (not on the recording device).
    template<class Engine,class Backend> bool copy_shards(Engine& e,Backend& b,std::string& err) {
        auto& c=card; auto& at=c.at; err="engram shards"; const uint64_t size=TileLayout::engram_shard,room=shard_room(); if (!(at.pack&8) || size>at.mail_parts[0][1]) return false;
        for (unsigned l:{1u,14u}) { auto& h=e.layer_h_[l]; for (unsigned r=0;r<3;r++) if (!h.has_engram || h.engram_kv_type!=uint32_t(GgmlType::Q5_K) || h.engram_col_len[r]!=2048 || !c.in(r,h.engram_kv[r],size)) { err="engram shards: layer shape"; return false; } }
        for (unsigned r=0;r<3;r++) { if (!b.dev_.alloc_vram(r,4*room,0,shards[r],false)) { err="engram shards: no card memory"; return false; } c.known[r].push_back({shards[r].va,shards[r].va+4*room}); std::fprintf(stderr,"TILE MEMORY card %u engram    0x%012llx to 0x%012llx\\n",r,(unsigned long long)shards[r].va,(unsigned long long)(shards[r].va+4*room)); }
        for (unsigned i=0;i<2;i++) { auto& h=e.layer_h_[i?14:1]; for (unsigned r=0;r<3;r++) engram_w[i][r][r]=h.engram_kv[r];
            for (unsigned k=1;k<3;k++) {
                for (unsigned s=0;s<3;s++) if (!c.copy(b,s,c.mail[(s+k)%3].va+at.mpy,h.engram_kv[s],size) || !c.landed(b,s)) return false;
                if (!c.go(b)) return false;
                for (unsigned s=0;s<3;s++) { const unsigned r=(s+k)%3; engram_w[i][s][r]=shards[r].va+(2*i+k-1)*room; if (!c.copy(b,r,engram_w[i][s][r],c.mail[r].va+at.mpy,size)) return false; }
                if (!c.go(b)) return false;
                constexpr uint64_t half=2816u<<10; for (uint64_t o=0;engram_check && o<size;o+=half) { const uint64_t n=std::min(half,size-o);
                    for (unsigned s=0;s<3;s++) { const unsigned r=(s+k)%3; if (!c.copy(b,s,c.gtt(s),h.engram_kv[s]+o,n) || !c.copy(b,r,c.gtt(r)+(3u<<20),engram_w[i][s][r]+o,n)) return false; }
                    if (!c.go(b)) return false;
                    for (unsigned s=0;s<3;s++) if (std::memcmp(c.host(s),c.host((s+k)%3)+(3u<<20),n)) { err="engram shards: a copy differs"; return false; } }
            } }
        if (engram_check) std::fprintf(stderr,"MEASURED engram shards: 12 copies of %llu bytes equal to their originals\\n",(unsigned long long)size); return true;
    }
    template<class Backend> void close_shards(Backend& b) { for (auto& s:shards) { b.dev_.free_buffer(s); s={}; } }
'''),
('        c.rows=n; T::split(n,c.first,even && pipe); for (unsigned r=0;r<3;r++) if (c.own(r)>at.own) return fail("split");\n        const float eps',
 '''        c.rows=n; T::split(n,c.first,even && pipe); for (unsigned r=0;r<3;r++) if (c.own(r)>at.own) return fail("split");
        if (engram_own) { std::string x; if (!pipe || !(at.pack&8)) return fail("engram by owner needs its layout and the one-pass tile"); if (!shards[0].va && !copy_shards(e,b,x)) return fail(x); }
        const float eps'''),
('            if (h.has_engram && !std::getenv("VJ_IQ_SKIP_ENGRAM")) {\n','''            if (h.has_engram && engram_own && !std::getenv("VJ_IQ_SKIP_ENGRAM")) {
                // Parts of own rows: three products into the own memory, then the same sum. The host writes the next part into the other half of the stage while the cards work.
                constexpr unsigned C=T::engram_part; constexpr uint64_t X=8256,Y=102400; static_assert(3ull*C*X<=(3u<<20)-4096 && C%16==0); const unsigned i=l==14;
                const unsigned most=std::max({c.own(0),c.own(1),c.own(2)});
                const auto fill=[&](unsigned at0,uint64_t half) {
                    for (unsigned r=0;r<3;r++) for (unsigned t=at0;t<std::min(at0+C,c.own(r));t++) {
                        const unsigned row=c.first[r]+t; if (!e.engram_provider_fn_(l,tokens[row],pos+row,feat,&err)) return false;
                        for (unsigned j=0;j<3;j++) { if (h.engram_col_len[j]!=2048 || h.engram_col_off[j]+2048>feat.size()) return false; std::memcpy(c.host(r)+half+(uint64_t(j)*C+t-at0)*X,feat.data()+h.engram_col_off[j],8192); }
                    } return true; };
                if (!c.submit_only(b)) return fail("post"); const bool first_=fill(0,0); if (!c.wait_only(b)) return fail("post"); if (!first_) return fail("engram rows");
                for (unsigned k=0;k<most;k+=C) {
                    const uint64_t half=(k/C)%2?3ull<<20:0ull;
                    if (!all([&](unsigned r){
                        if (k>=c.own(r)) return true; const unsigned q=std::min(C,c.own(r)-k);
                        for (unsigned j=0;j<3;j++) if (!c.copy(b,r,c.m(r,at.ex)+uint64_t(j)*C*X,c.gtt(r)+half+uint64_t(j)*C*X,q*X,!j)) return false;
                        for (unsigned j=0;j<3;j++) if (!c.dense(b,r,"q5k_2048",engram_w[i][j][r],h.engram_kv_type,5*H,2048,c.m(r,at.ex)+uint64_t(j)*C*X,2064,c.m(r,at.en)+uint64_t(j)*C*Y,5*H,q,!j)) return false;
                        Op a{}; a.p[0]=c.m(r,at.hc)+k*81936ull; for (unsigned j=0;j<3;j++) a.p[1+j]=c.m(r,at.en)+uint64_t(j)*C*Y; a.p[4]=x.gate[r]; a.u[0]=q; a.eps=eps; return c.op(b,r,"engram",a,1,q,4); }) || !c.submit_only(b)) return fail("engram by owner");
                    const bool good=k+C>=most || fill(k+C,half?0:3ull<<20); if (!c.wait_only(b)) return fail("engram by owner"); if (!good) return fail("engram rows");
                }
                engram_owned++;
            } else if (h.has_engram && !std::getenv("VJ_IQ_SKIP_ENGRAM")) {
'''),
])
sub('tools/iq_tile_prefill.cpp',[
('set<=0x3fff && !(set&0x600)','set<=0xbfff && !(set&0x4600)'),
('step.index_ahead=set&0x2000; step.card.ahead=0; step.replay=rows;','step.index_ahead=set&0x2000; step.engram_own=set&0x8000; step.engram_owned=0; step.card.ahead=0; step.replay=rows;'),
('|| (step.card.side_launches!=0)!=((set&0x80)!=0) || (step.card.dot8_launches!=0)','|| (step.card.side_launches!=0)!=((set&0x80)!=0) || (step.engram_owned!=0)!=((set&0x8000)!=0) || (step.card.dot8_launches!=0)'),
('constexpr size_t reserve=900000000;','static size_t reserve=900000000; /* 938 MB with the engram shards of the other cards (switch 8000) */'),
('    unsigned pack8=0; Ds41Iq1mPlan plan;','''    // Engram by owner (8000): 144 MB of shards per card, off without that switch.
    const bool own_engram=std::any_of(ced.begin(),ced.end(),[](const CedArm& a){ return a.set&0x8000; }); const size_t shard_bytes=own_engram?4*PrefillEngine::TileStep::shard_room():0; if (own_engram) reserve=938000000;
    unsigned pack8=own_engram?8:0; Ds41Iq1mPlan plan;'''),
('at.bytes+at.mail+250000000>reserve','at.bytes+at.mail+shard_bytes+250000000>reserve'),
('%.0f MB private, %.0f MB mailbox\\n",at.bytes/1e6,at.mail/1e6);','%.1f MB private, %.1f MB mailbox, %.1f MB engram shards, reserve %.0f, free below the limit of the plan %.1f\\n",at.bytes/1e6,at.mail/1e6,shard_bytes/1e6,reserve/1e6,(double(card_limit)-double(arena+reserve))/1e6);'),
('step.card.at.pack=pack8;','step.card.at.pack=pack8; step.engram_check=true;'),
])
sub('tests/test_iq_tile_bounds.cpp',[
('at.pack=tight?3:7; if (!at.set(cap)) return 1;','const unsigned room=tight?3:15; at.pack=room; if (!at.set(cap)) return 1;'),
('t.card.at.pack=tight?3:7;','t.card.at.pack=room;'),
('10u,11u,12u,13u,14u}) if (tight?mode>11:','10u,11u,12u,13u,14u,15u,16u}) if (tight?mode>11 && mode<15:'),
('mode==9 || mode==10 || mode>11; const bool two=mode==10 || mode==11 || mode==13;','mode==9 || mode==10 || mode>11; const bool two=mode==10 || mode==11 || mode==13; t.engram_own=mode>14; t.engram_owned=0; /* 15: 1fe, 16: float, both with the engram by owner */'),
('mode==13 && !tight?0xfeu:mode>11?255u:0u; t.card.dot16=tight?0u:mode==14?62u:mode==13?1u:0u;','(mode==13 && !tight) || mode==15?0xfeu:mode==16?0u:mode>11?255u:0u; t.card.dot16=tight?0u:mode==14?62u:mode==13 || mode==15?1u:0u;'),
('mode==13?"-dotchains.tsv":"-dothalf.tsv")','mode==13?"-dotchains.tsv":mode==14?"-dothalf.tsv":mode==15?"-owndot.tsv":"-own.tsv")'),
('mode==8 || mode==9 || mode==12) { // the same','mode==8 || mode==9 || mode==12 || mode==15) { // the same'),
('mode==9?"-ced9.tsv":"-ceddot.tsv"','mode==9?"-ced9.tsv":mode==12?"-ceddot.tsv":"-cedown.tsv"'),
('(t.card.dot8_launches!=0)!=(mode>11)) {','(t.card.dot8_launches!=0)!=(mode>11 && mode!=16) || (t.engram_owned!=0)!=(mode>14)) {'),
('            t.pipe=false; t.early=false; t.even=','            t.engram_own=false; t.pipe=false; t.early=false; t.even='),
])
