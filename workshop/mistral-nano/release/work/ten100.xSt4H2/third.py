exec(open('second.py').read())
def sub(a,b):
 global s
 assert s.count(a)==1,(s.count(a),a)
 s=s.replace(a,b)
sub('#include <emmintrin.h>', '#include <tmmintrin.h>')
sub('static int thin_mode=0, qm=0;', 'static int thin_mode=0, qm=1, ex_mode=1;')
sub('vjhsa::Kernel pick, scatter,','vjhsa::Kernel group[2], xup[2], xdown[2], pick, scatter,')
sub('s.pick=K("quick","pick");s.scatter=K("quick","scatter");','''s.pick=K("group8","pick");
        for (int i=0;i<2;++i) {
            s.group[i]=K(i?"group8":"group4","group8");
            s.xup[i]=K(i?"up8":"up4","routed");
            s.xdown[i]=K(i?"down8":"down4","routed");
        }''')
for key,path in [('group8','p8/v001.hsaco'),('group4','p8/v000.hsaco'),('up8','lu1/v000.hsaco'),('up4','lu1/v004.hsaco'),('down8','ld1/v000.hsaco'),('down4','ld1/v004.hsaco')]+[('vj_m5n_'+a,'bank/long20_vj_m5n_'+a+'.co')for a in ('xpup','xpdn','xone')]:
 p=Path('long20_'+key+'.co')
 if not p.exists():p.symlink_to(path)
 assert p.samefile(path)
sub('const auto x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));','''const auto raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
                const auto map = _mm_setr_epi8(5,11,6,12,13,14,7,15,5,4,9,3,2,1,8,0);
                const auto mask = _mm_set1_epi8(15);
                const auto x = _mm_or_si128(_mm_shuffle_epi8(map, _mm_and_si128(raw, mask)),
                    _mm_slli_epi16(_mm_shuffle_epi8(map, _mm_and_si128(_mm_srli_epi16(raw, 4), mask)), 4));''')
sub('w[k / 8] |= nib <<','constexpr uint8_t map[]{5,11,6,12,13,14,7,15,5,4,9,3,2,1,8,0};\n                    w[k / 8] |= uint32_t(map[nib]) <<')
for a in ['up','down']:
 sub('k.'+a+' = K("vj_m5n_moe",','k.'+a+' = K("vj_m5n_xone",')
for a in ['up_p01_push','up_b2','down_p01','down_b2']:
 sub('k.moe_'+a+' = K("vj_m5n_moe_prefill",','k.moe_'+a+' = K("vj_m5n_xp'+('up' if a.startswith('up') else 'dn')+'",')
sub('bool fast_m() const { return (lane_step || (fast_opt && M <= vm::kFastMaxM))', 'bool fast_m() const { return lane_step')
sub('bool overlaps(const Block& b) const { return overlap &&', 'bool overlaps(const Block& b) const { return false && overlap &&')
sub('if (moe && attn_down && tune.down == 1 && M == 1)', 'if (false && moe && attn_down && tune.down == 1 && M == 1)')
sub('g.wgs + up_wgs, 1, 1, 256, g.lds);','''g.wgs, 1, 1, 256, g.lds);
            s.q.dispatch(s.k.up,up,false,items,(b.hs+63)/64);''')
sub('s.q.dispatch(M > 1 ? s.k.stage2_m : s.k.stage2, s2, true, s2.prep_wgs + up_wgs);','s.q.dispatch(s.k.up,up,true,items,(b.hs+63)/64);')
sub('qm?s.scatter:s.k.plan','s.group[ex_mode]')
sub('if (lane_step) s.q.dispatch(s.k.stage2_lanes[vm::kLaneMaxRows <= 8 && M > vm::kFastMaxM], vm::Stage2LanesKA{s2, lane_rows}, barrier, wgs);','''if (lane_step) {
                if (s2.prep_wgs) s.q.dispatch(s.k.stage2_lanes[0], vm::Stage2LanesKA{s2,lane_rows},barrier,s2.prep_wgs);
                if (moe) s.q.dispatch(s.xup[ex_mode],s2.up,barrier && !s2.prep_wgs,up_wgs);
            }''')
sub('s.q.dispatch(s.k.down_mix_fast, a, true, M + items * (vm::kLatentDim / 256) * down_chunks(), 1, 1, 1024, 0, ar_system);','''if(down_chunks()!=1)die("compact routes require one chunk");
            s.q.dispatch(s.k.down_mix_fast, a, true, M, 1, 1, 1024, 0, ar_system);
            s.q.dispatch(s.xdown[ex_mode],a.down,false,items*12);''')
i=s.index('                for(int n:{10,8})for(int kind=0;')
j=s.index('                std::ifstream recall',i)
s=s[:i]+Path('teach.inc').read_text()+'''                qm=1;ex_mode=1;thin_mode=0;
                teacher(1,"ex8raw");teacher(2,"ex8m20");
                thin_mode=2;
                teacher(2,"stack20");teacher(3,"stack30");
                for(int n:{10})for(int kind=0;kind<22;kind++){
                    e.flush();
                    ex_mode=(kind<10||kind>=16);qm=1;
                    thin_mode=(kind>=5&&kind<10)||(kind>=13&&kind<16)||kind==17||kind==19||kind==21?2:0;
                    force_width=kind==3||kind==4||kind==8||kind==9||kind==16||kind==17;
                    int depth=kind==0||kind==5||kind==10||kind==13?0:
                               kind==2||kind==4||kind==7||kind==9||kind==12||kind==15||kind==18||kind==19?2:1;
                    pm=kind==16||kind==17;measure_round=true;
                    for(auto& r:e.r)r.q.set_profile(pm);
                    fprintf(stderr,"CASE %d %d\\nMETA thin %d qm %d forced %d k %d\\n",n,kind,thin_mode,ex_mode,force_width,depth);
                    std::deque<Req> group(test.begin(),test.begin()+n);
                    for(auto& q:group)q.max_new=64;
                    serve_lanes(e,group,lanes,eos_list,32,depth,false,false,stderr);
                    e.flush();
                    for(auto& r:e.r)r.q.set_profile(false);
                    force_width=pm=measure_round=false;
                }
                thin_mode=2;ex_mode=1;qm=1;
''' + s[j:]
Path('facts.cpp').write_text(s)
