exec(open('eighth.py').read())
src=Path('../../src/tools/m5n')
L=Path('ship/long20_ring.co')
if not L.exists():L.symlink_to('../ring2/v000.hsaco')
sub('struct Rank {','''struct DraftRows { vm::LaneRows loc; unsigned window; unsigned *selected; };
static_assert(sizeof(DraftRows)==184 && mk::kAttnTopk==2048);
static constexpr unsigned ring=2048, pitch=2*ring, live_bytes=ring*mk::kKvRow;
struct Rank {
    vjhsa::Kernel recent;
    uint8_t* mtp_cache=nullptr;''')
sub('        s.front=K("head8","batch_front");','        s.recent=K("ring","recent_ids");\n        s.front=K("head8","batch_front");')
s=s.replace('768ull<<20','1248ull<<20')
sub("bool proj=vm::kMtpBlock!=i && vm::kMixers[i]=='G' && (vm::kFfns[i]!='E'||i<15);","bool proj=vm::kMtpBlock!=i;")
sub('(proj&&n=="ffn_latent_down.weight")','(proj&&(n=="ffn_latent_down.weight"||n=="attn_output.weight"))')
sub('            b.kvik = row_slice(b.qkvik, mq.rows, mk_.rows + mv_.rows + mik.rows);','''            b.kvik = row_slice(b.qkvik, mq.rows, mk_.rows + mv_.rows + mik.rows);
            if(proj){trans(b.q,mq);trans(b.k,mk_);trans(b.v,mv_);trans(b.idx_k,mik);}''')
sub('            bool hits=(spmode&1 && open)||(spmode&2&&down)||(spmode&4&&up&&(m>=18||g.rows==4096));','''            bool att=!open&&a.router_wgs!=0, o=down&&g.cols==1536;
            bool hits=(spmode&1 && open)||(spmode&2&&down&&!o)||(spmode&4&&up&&(m>=18||g.rows==4096))
                      ||(spmode&8&&m>=17&&(o||att));''')
sub('                    down?(large?', '                    att?(m==18?3:2):o?(m>24?18:19):down?(large?')
sub('            b.kv = static_cast<uint8_t*>(s.q.alloc(size_t(kCtxCap) * mk::kKvRow));','''            size_t rows=mtp?size_t(pitch)*lanes:kCtxCap;
            if(mtp)s.mtp_cache=static_cast<uint8_t*>(s.q.alloc(size_t(lanes+1)*live_bytes));
            b.kv = static_cast<uint8_t*>(s.q.alloc(rows * mk::kKvRow));''')
sub('s.q.alloc(size_t(kCtxCap) * mk::kIkeyRow)','s.q.alloc(rows * mk::kIkeyRow)')
for typ in ['kv','ikey']:
 sub('s.mtp.'+typ+' += d * int64_t(size_t(ctx_rows)','s.mtp.'+typ+' += d * int64_t(size_t(pitch)')
i=s.index('        uint32_t trim=0;');j=s.index('        FastSet t0(M, 2);',i)
s=s[:i]+'''        const bool draft=lane_step && &b==&s.mtp;
        const unsigned topk=draft?dwindow:this->topk;
        const bool select=!draft&&!gdp&&n>topk;
        auto physical=lane_rows;
        if(draft){
            physical.lane_rows=pitch;
            for(unsigned t=0;t<M;++t)physical.row[t]&=~(vm::kPositionMask^(ring-1));
        }
'''+s[j:]
sub('const vm::Stage1LanesKA ka{s1, lane_rows};','const vm::Stage1LanesKA ka{s1, physical};')
sub('s.k.stage2_lanes[0], vm::Stage2LanesKA{s2, lane_rows}', 's.k.stage2_lanes[0], vm::Stage2LanesKA{s2, physical}')
sub('            if(trim)for(unsigned j=0;j<M;j++)hist.row[j]-=trim;','''            if(draft){
                hist.lane_rows=pitch;
                if(n>topk)s.q.dispatch(s.recent,DraftRows{lane_rows,topk,s.sel},false,M);
            }''')
sub('b.kv+size_t(trim)*mk::kKvRow','b.kv')
# Every mutable ring has its own immutable cached version taken at the GDP checkpoint.
sub('struct Engine {','''struct Engine {
    bool full_fixture=false;
    static void draft_copy(Rank& s,void* out,const void* from,uint32_t bytes,bool barrier=true) {
        if(bytes)s.q.dispatch(s.k.state_copy,vm::StateCopyKA{(uint64_t)out,(uint64_t)from,bytes,0},barrier,(bytes+4095)/4096);
    }
    void import_plane(void* dst,void* src,size_t len) {
        for(auto& s:r){
            if(dst==s.mtp.ikey)return;
            if(dst!=s.mtp.kv)continue;
            const size_t n=len/mk::kKvRow;
            uint8_t* first=static_cast<uint8_t*>(src);
            auto* slot=s.mtp_cache+size_t(lane)*live_bytes;
            for(size_t t=n>ring?n-ring:0;t<n;){
                size_t off=t%ring, count=std::min(n-t,ring-off);
                sys.to_device(slot+off*mk::kKvRow,first+t*mk::kKvRow,count*mk::kKvRow);
                t+=count;
            }
            return;
        }
        sys.to_device(dst,src,len);
    }''')
cache=(src/'m5n_cache_engine.inc').read_text()
cache=cache.replace('            if (use_mtp) go(uint64_t(save ? s.prev : s.cache_prev), D * sizeof(float));','''            if (use_mtp) {
                go(uint64_t(save ? s.prev : s.cache_prev), D * sizeof(float));
                auto* stored=s.mtp_cache+size_t(slot)*live_bytes;
                draft_copy(s,save?stored:s.mtp.kv,save?s.mtp.kv:stored,live_bytes,false);
            }''')
cache=cache.replace('add(s.mtp.kv, size_t(n) * mk::kKvRow), add(s.mtp.ikey, size_t(n) * mk::kIkeyRow)','add(s.mtp.kv,std::min(n,ring)*mk::kKvRow)')
Path('cache9.inc').write_text(cache)
sub('#include "tools/m5n/m5n_cache_engine.inc"','#include "cache9.inc"')
ret=(src/'m5n_retained.inc').read_text()
ret=ret.replace('            if (use_mtp) block(s.mtp);','',1).replace('            if (use_mtp) block(s.mtp);','''            if(use_mtp){
                if(full_fixture)block(s.mtp);
                else copy(s.mtp_cache+lane*live_bytes,live_bytes,mk::kKvRow);
            }''')
new=[]
for line in ret.splitlines(True):
 new.append(line)
 if 'sys.copy(s.cache_slot' in line:
    new.append(line.replace('sys.copy','if(use_mtp)sys.copy').replace('s.cache_slot','s.mtp_cache').replace('stride','live_bytes'))
Path('retain9.inc').write_text(''.join(new))
sub('#include "tools/m5n/m5n_retained.inc"','#include "retain9.inc"')
for arg in ('','prefix','first'):
 s=s.replace('if(!file.image(saved,false,e.layout('+arg+')))', 'e.full_fixture=true; if(!file.image(saved,false,e.layout('+arg+')))')
s=s.replace('e.sys.to_device(dst,src,len);','e.import_plane(dst,src,len);')
for val in ('i','0'):
 s=s.replace('e.resident['+val+']=std::move(saved.prefix);','e.full_fixture=false;e.resident['+val+']=std::move(saved.prefix);')
spec=spec.replace('    void mtp_run(','''    // Make the last window contiguous only when a one-lane draft straddles the wrap.
    void run_draft(uint32_t base) {
        if(lane_step)return run_block(-1,"");
        const auto save=pos;
        const unsigned cursor=base%ring;
        const unsigned keep=std::min(base,std::min(dwindow-1,ring-M));
        const unsigned extra=cursor<keep?ring:0, shift=extra+cursor-keep;
        for(auto& s:r){
            if(extra)draft_copy(s,s.mtp.kv+live_bytes,s.mtp.kv,cursor*mk::kKvRow);
            s.mtp.kv+=shift*mk::kKvRow;
            s.mtp.ikey+=shift*mk::kIkeyRow;
        }
        pos=keep;
        run_block(-1,"");
        pos=save;
        for(auto& s:r){
            s.mtp.kv-=shift*mk::kKvRow;
            s.mtp.ikey-=shift*mk::kIkeyRow;
            if(extra)draft_copy(s,s.mtp.kv+cursor*mk::kKvRow,s.mtp.kv+live_bytes+cursor*mk::kKvRow,M*mk::kKvRow);
            else if(cursor+M>ring)draft_copy(s,s.mtp.kv,s.mtp.kv+live_bytes,(cursor+M-ring)*mk::kKvRow);
        }
    }
    void mtp_run(''')
spec=spec.replace('        run_block(-1, "");','        run_draft(pos);')
spec=spec.replace('s.mtp.ikey, base}', 's.mtp.ikey, base%ring}').replace('                         true, 5u, rows, 1u, 64u);','''                         true, 5u, rows, 1u, 64u);
            if(base%ring+rows>ring)draft_copy(s,s.mtp.kv,s.mtp.kv+live_bytes,(base%ring+rows-ring)*mk::kKvRow);''')
spec=spec.replace('pos = base;\n        for (auto& s : r) {\n            const float* h = s.hb[cur];','pos = base%ring;\n        for (auto& s : r) {\n            const float* h = s.hb[cur];')
spec=spec.replace('            emit(s, lv);','''            emit(s, lv);
            if(pos+rows>ring)draft_copy(s,s.mtp.kv,s.mtp.kv+live_bytes,(pos+rows-ring)*mk::kKvRow);''')
spec=spec.replace('w.lane * ctx_rows + w.pos','w.lane * pitch + w.pos%ring')
Path('mnine.inc').write_text(spec)
sub('#include "meight.inc"','#include "mnine.inc"')
sub('static unsigned spmode=0,dwindow=0;', 'static unsigned spmode=15,dwindow=256;')
i=s.index('                spmode=7;\n                teacher(1,"hd10")')
j=s.index('                    for(auto& r:e.r)r.q.set_profile(pm);',i)
s=s[:i]+'''                spmode=15;
                teacher(1,"rg10");teacher(2,"rg20");teacher(3,"rg30");
                for(int n:{10,8})for(int kind=0;kind<26;kind++){
                    if(n==8&&!(kind==0||kind==1||kind==3||kind==7||kind==9||kind==11||kind==13||kind==14||kind==15||kind==17))continue;
                    e.flush();
                    force_width=kind>=1&&kind<=7;
                    int depth=kind<=1?0:kind==2||kind==3||kind==4||kind==8||kind==10||kind==12?1:kind>=21&&kind<=23?3:2;
                    dwindow=kind==18?2048:kind==19?512:kind==20?1024:kind==24?64:kind%2?128:256;
                    headmode=kind==6||kind==10||kind==11||kind==25?1:3;
                    price=kind==14||kind==15||kind==16||kind==17||kind==22;
                    confidence=kind==16||kind==17||kind==21?.72:kind==23?.85:0;
                    pm=kind==1||kind==3||kind==7;measure_round=true;
'''+s[j:]
sub('                spmode=7;dwindow=256;confidence=price=0;nano_suffix=false;', '                spmode=15;dwindow=128;confidence=price=0;nano_suffix=false;')
sub('                headmode=1;\n                auto prose=test;', '                headmode=3;\n                auto prose=test;')
Path('ninth.cpp').write_text(s)
