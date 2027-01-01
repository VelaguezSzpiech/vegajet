S='/srv/dev/projects/ds41-iq1m/noram/src/'
def sub(f,a,b):
    t=open(S+f).read(); assert t.count(a)==1,(f,a[:60],t.count(a)); open(S+f,'w').write(t.replace(a,b))
sub('core/offload/ram_engine.hpp','''// KFD creates a queue on sdma_copy''','''// Quality test only: Q5_K weights reduced to 16 levels per group of 32 while loading (VJ_IQ_FAKE_W4=attn|all).
// Kernels and speed stay those of Q5_K. Every second level is kept, starting at 0 or 1 per group, whichever
// changes less; ties alternate up and down. Error against the original is above that of a real 4-bit conversion.
inline bool fake_w4_wanted(const std::string& name,uint32_t type) {
    const char* e=std::getenv("VJ_IQ_FAKE_W4");
    if (!e || type!=uint32_t(GgmlType::Q5_K)) return false;
    auto has=[&](const char* s){ return name.find(s)!=std::string::npos; };
    const bool attn=has(".attn_q_b.") || has(".attn_output_a.") || has(".attn_output_b.");
    return attn || (!std::strcmp(e,"all") && has("_shexp."));
}
inline void fake_w4(uint8_t* p,size_t bytes) { // blocks of 256: d, dmin (4 B), 12 B scales, 32 B high bits, 128 B low nibbles
    for (uint8_t* b=p;b<p+bytes;b+=176) for (unsigned g=0;g<8;g++) {
        uint8_t q[32]; unsigned odd=0;
        const unsigned block=g/2,shift=(g%2)*4,bit=g; // 64 values share 32 low bytes and two high bits
        uint8_t *lo=b+48+block*32,*hi=b+16;
        for (unsigned i=0;i<32;i++) { q[i]=uint8_t(((lo[i]>>shift)&15)|(((hi[i]>>bit)&1)<<4)); odd+=q[i]&1; }
        const unsigned base=odd>16; // keep odd levels when most values are odd
        for (unsigned i=0;i<32;i++) {
            int v=q[i];
            if ((unsigned(v)&1)!=base) { v+=(i&1)?1:-1; if (v<int(base)) v+=2; if (v>int(30+base)) v-=2; }
            lo[i]=uint8_t((lo[i]&~(15u<<shift))|((v&15)<<shift));
            hi[i]=uint8_t((hi[i]&~(1u<<bit))|((v>>4)<<bit));
        }
    }
}

// KFD creates a queue on sdma_copy''')
sub('core/offload/ram_engine.hpp','''staging.size()!=d.info.card_bytes[r] ||
                    !dev.sdma_upload(''','''staging.size()!=d.info.card_bytes[r]) return false;
                if (fake_w4_wanted(d.info.name,d.info.type)) {
                    if (staging.size()%176) return false;
                    fake_w4(staging.data(),staging.size()); w4_bytes+=staging.size();
                }
                if (!dev.sdma_upload(''')
sub('core/offload/ram_engine.hpp','''        std::vector<uint8_t>().swap(staging);
''','''        if (std::getenv("VJ_IQ_FAKE_W4")) { std::fprintf(stderr,"FAKE W4 bytes=%zu\\n",w4_bytes); if (!w4_bytes) return false; }
        std::vector<uint8_t>().swap(staging);
''')
sub('core/offload/ram_engine.hpp','''        std::vector<uint8_t> staging;
''','''        std::vector<uint8_t> staging; size_t w4_bytes=0;
''')
