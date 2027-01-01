exec(open('tenth.py').read())
sub('    uint8_t* mtp_cache=nullptr;', '    uint8_t *mtp_cache=nullptr, *zeros=nullptr;')
sub('            if(mtp)s.mtp_cache=static_cast<uint8_t*>(s.q.alloc(size_t(lanes+1)*live_bytes));','''            if(mtp){
                s.mtp_cache=static_cast<uint8_t*>(s.q.alloc(size_t(lanes+1)*live_bytes));
                s.zeros=static_cast<uint8_t*>(s.q.alloc(live_bytes));
                vjhsa::check(hsa_amd_memory_fill(s.zeros,0,live_bytes/4),"draft zero buffer");
            }''')
sub('            for(size_t t=n>ring?n-ring:0;t<n;){','''            if(n<ring)vjhsa::check(hsa_amd_memory_fill(slot,0,live_bytes/4),"draft import padding");
            for(size_t t=n>ring?n-ring:0;t<n;){''')
sub('    e.load(gguf, kdir, devs, profile);','''    if(e.topk<dwindow) die("draft window exceeds --dsa-topk");
    e.load(gguf, kdir, devs, profile);
    if(!e.snapshot.path.empty()){
        const auto model=vm::session_model_key(e.L.g.path());
        const auto build=vm::session_build_key(true);
        if(model.empty() || build.empty())die("snapshot identity unavailable");
        e.snapshot.binding="Nano-ring-v2/"+model+"/"+build+"/"+std::to_string(ring)+"/"+std::to_string(dwindow);
    }''')
t=Path('cache9.inc').read_text()
a='                draft_copy(s,save?stored:s.mtp.kv,save?s.mtp.kv:stored,live_bytes,false);'
assert t.count(a)==1
t=t.replace(a,'''                // Never persist stale draft rows from an unrelated shorter prompt.
                const uint32_t n=save?std::min(pos,ring)*mk::kKvRow:live_bytes;
                draft_copy(s,save?stored:s.mtp.kv,save?s.mtp.kv:stored,n,false);
                if(n<live_bytes)draft_copy(s,stored+n,s.zeros,live_bytes-n,false);''')
Path('safe_cache.inc').write_text(t)
t=Path('retain9.inc').read_text()
a='            saved.append(ptr,bytes,row,parent,'
assert t.count(a)==1
t=t.replace(a,'''            // The ring uses physical positions modulo ring. Its pages do not
            // describe a monotonically growing prefix. Copy this plane in full.
            bool draft=false;
            if(use_mtp && row && bytes==live_bytes)
                for(auto& s:r)draft|=ptr==s.mtp_cache+size_t(lane)*live_bytes;
            saved.append(ptr,bytes,row,draft?nullptr:parent,''')
t=t.replace('Nano-session-v1/','Nano-ring-session-v2/')
Path('safe_retain.inc').write_text(t)
sub('#include "cache9.inc"','#include "safe_cache.inc"')
sub('#include "retain9.inc"','#include "safe_retain.inc"')
Path('harden.cpp').write_text(s)
