// SPDX-License-Identifier: AGPL-3.0-only
// Only reachable CPU sections are linked. -fno-access-control exposes native
// read_rows, its completed page plan and the ring's submitted SQEs for inspection.
#include "tools/hy41_prompt.cpp"
#include "core/hy41_uring.hpp"
#include "core/hy41_table_copy.hpp"
#include "core/hy41_table_ram.hpp"
#include "core/hy41_ffn_abi.hpp"
#include <random>
#include <sys/resource.h>
using namespace vegajet;
using namespace vegajet::hy41;
using Timer = std::chrono::steady_clock;
[[noreturn]] static void die(const std::string& msg) { throw std::runtime_error(msg); }
#define REQUIRE(x) do { if (!(x)) die(std::to_string(__LINE__) + ": " #x); } while (0)
#if VJ_HY41_R01 == 1
constexpr bool grouped = true;
#else
constexpr bool grouped = false;
#endif
static double elapsed(Timer::time_point t) { return std::chrono::duration<double,std::micro>(Timer::now()-t).count(); }
static uint64_t digest = 14695981039346656037ull;
static void record(const void* p, size_t n) {
    auto b = static_cast<const uint8_t*>(p);
    while (n--) digest = (digest ^ *b++) * 1099511628211ull;
}
struct Stats {
    size_t rows=0, unique=0, sqes=0, bytes=0, prefix=0, mapped=0, crossings=0;
    double lookup=0, wait=0, decode=0;
    void print(const char* label) const {
        std::printf("%s rows=%zu unique=%zu sqes=%zu bytes=%zu prefix=%zu mapped=%zu crossing=%zu lookup_us=%.1f wait_us=%.1f decode_us=%.1f\n",
            label,rows,unique,sqes,bytes,prefix,mapped,crossings,lookup,wait,decode);
    }
};
// Deliberately put the shorter extent first; alias a different fd and a
// different fence. Check delayed publication, failure, drain and reuse.
static void edges(RowRing& ring, int fd, int other, int plain, uint64_t base) {
    const uint64_t a = (base + 4095) & ~4095ull;
    uint8_t dst[5][54]{}, ref[54];
    std::vector<RowRead> v{{fd,a,54,dst[0]}, {fd,a+4090,54,dst[1]}, {fd,a,54,dst[2]},
                           {other,a,54,dst[3]}, {fd,a,54,dst[4]}};
    REQUIRE(!ring.start(v,{1,1,1,1,8}));
    REQUIRE(ring.start(v,{1,1,1,1,2},1));
    REQUIRE(ring.left_ == (grouped ? 3u : 5u) && ring.held_==1);
    REQUIRE(!ring.start({},{}));
    REQUIRE(ring.wait(1) && !ring.ready(2));
    REQUIRE(ring.drain() && !ring.busy());
    for (auto r:v) REQUIRE(pread(plain,ref,54,r.at)==54 && !memcmp(ref,r.out,54));
    struct stat s{}; REQUIRE(!fstat(fd,&s));
    const auto eof=uint64_t(s.st_size);
    REQUIRE(ring.start({{fd,eof-54,54,dst[0]},{fd,eof-1,54,dst[1]}},{1,1}));
    REQUIRE(!ring.drain() && !ring.busy());
    REQUIRE(ring.start({}, {}) && ring.drain());
    REQUIRE(!ring.start(std::vector<RowRead>(257),std::vector<uint8_t>(257)));
    uint8_t fan[256][54]{};
    v.clear();
    for(auto& d:fan) v.push_back({fd,a,54,d});
    REQUIRE(ring.start(v,std::vector<uint8_t>(256,1)));
    REQUIRE(ring.left_==(grouped?1u:256u) && ring.drain());
    REQUIRE(pread(plain,ref,54,a)==54);
    for(auto& d:fan) REQUIRE(!memcmp(d,ref,54));
    puts("PASS edges");
}
int main(int argc, char** argv) {
    REQUIRE(argc==5);
    const unsigned seed=std::stoul(argv[4]); std::mt19937 gen(seed);
    std::ifstream input("ids.txt"); std::vector<uint32_t> corpus;
    for (uint32_t t; input>>t;) { REQUIRE(t<kVocab); corpus.push_back(t); }
    REQUIRE(corpus.size()>1024);
    const auto start=gen()%(corpus.size()-256);
    std::vector<uint32_t> tokens(corpus.begin()+start,corpus.begin()+start+173);
    Loader loader; REQUIRE(loader.open(argv[1]));
    GgufFile f; REQUIRE(f.open(argv[2])); auto t=f.tensor("per_layer_token_embd.weight");
    REQUIRE(t && t->type==20 && t->ne[0]==96);
    const uint64_t rows_at=f.data_offset()+t->offset, n_rows=t->ne[1];
    uint64_t first=0;
    for (unsigned i=0;i<16;++i) first=std::max(first,uint64_t(loader.meta.engram_offs[i]+loader.meta.engram_primes[i]));
    const int fd1=open(argv[1],O_RDONLY|O_DIRECT|O_CLOEXEC), fd2=open(argv[2],O_RDONLY|O_DIRECT|O_CLOEXEC);
    const int plain=open(argv[2],O_RDONLY|O_CLOEXEC);
    REQUIRE(fd1>=0 && fd2>=0 && plain>=0 && !posix_fadvise(plain,0,0,POSIX_FADV_RANDOM));
    TableCopy copy; REQUIRE(copy.open(argv[3],fd2,rows_at+first*54).empty());
    REQUIRE(!setenv("VJ_HY41_RAM_MAP","1",1));
    TableRam table_ram; REQUIRE(table_ram.open({fd2},rows_at,first*54).empty());
    REQUIRE(!madvise(table_ram.map_,table_ram.bytes(),MADV_RANDOM));
    REQUIRE(!table_ram.find(rows_at+first*54-53,54));
    printf("seed=%u start=%zu grouped=%d rows_at=%lu n_rows=%lu layer1=%lu prefix_bytes=%lu\n",seed,start,grouped,rows_at,n_rows,first,copy.bytes_);
    RowRing rows_ring; REQUIRE(rows_ring.open());
    edges(rows_ring,fd2,copy.fd_,plain,rows_at);
    Prompt::Impl p{}; p.fd1=fd1; p.fd2=fd2; p.rows_at=rows_at; p.n_rows=n_rows;
    p.h.loader=&loader; p.reader=std::make_unique<RowReader>();
    // Host prompt as shipped: 64 rows from zero, then 128 with history and padding.
    std::vector<uint64_t> expected(192*64);
    for (uint32_t pos : {0u,64u}) {
        p.N=pos?128:64;
        auto& r=p.rows[pos!=0];
        r.emb8.resize(p.N*(kDim/32*34)); r.emb.resize(p.N*kDim); r.en8.resize(p.N*64*54);
        r.rope_s.resize(p.N*kRot); r.rope_w.resize(p.N*kRot); r.pool.resize(p.N/kPool*kRot);
        for (auto& e:r.en) e.resize(p.N*1536);
        const auto begin=Timer::now(); p.read_rows(r,tokens,pos); const double us=elapsed(begin);
        REQUIRE(r.error.empty());
        size_t requests=0, bytes=0;
        for (auto q:p.reader->pages_) if (q.fd==fd2) { ++requests; bytes+=q.want; }
        std::set<uint64_t> pages;
        for (uint32_t m=0;m<p.N;++m) {
            const int j=int(pos+m); uint64_t ids[4][16];
            auto at=[&](int i)->int64_t { if(i<0 || size_t(i)>=tokens.size()) return -1; return tokens[i]; };
            engram_ids(loader.meta,at(j)<0?0:at(j),at(j-1),at(j-2),ids);
            memcpy(&expected[j*64],ids,sizeof ids); record(ids,sizeof ids);
            for(unsigned e=0;e<4;++e) for(unsigned h=0;h<16;++h) {
                REQUIRE(ids[e][h]<n_rows);
                const auto offset=rows_at+54*ids[e][h]; pages.insert(offset>>12);
                uint8_t src[54]; float y[96]; REQUIRE(pread(plain,src,54,offset)==54);
                REQUIRE(!memcmp(src,&r.en8[(m*64+e*16+h)*54],54));
                decode_engram(src,y); REQUIRE(!memcmp(y,&r.en[e][m*1536+h*96],sizeof y));
                record(src,54); record(y,sizeof y);
            }
        }
        REQUIRE(requests==pages.size() && requests<=p.N*64);
        printf("prompt N=%u uring=%d rows=%u pages=%zu bytes=%zu host_us=%.1f\n",p.N,p.reader->use_uring_,p.N*64,requests,bytes,us);
    }
    struct Flags { bool two,ram,ahead=true; };
    const uint8_t* emb_table=nullptr; const uint64_t emb_row=kDim/32*34; const bool no_table=false;
    std::vector<StepInputs> in(kSiteRowsMax);
    const auto schedule=gen;
    for (unsigned mode=0; mode<4; ++mode) {
        gen=schedule;
        const Flags A{mode==1,mode==2}; Stats stats;
        // Stress only: force a repeated trigram in all four draft slots.
        if(mode==3) std::fill(tokens.begin()+62,tokens.begin()+68,tokens[0]);
        for (uint32_t pass=0; pass<(mode==3?1u:20u); ++pass) {
            const uint32_t k=mode==3?4:pass%4+1;
            const uint32_t pos=mode==3?64:pass<2?pass:pass==2?63:gen()%(tokens.size()-k+1);
            const std::vector<uint32_t> toks(tokens.begin()+pos,tokens.begin()+pos+k);
            // No proposed or new token is visible via committed history.
            const auto& full=tokens;
            const std::vector<uint32_t> committed(full.begin(),full.begin()+pos);
            const auto& tokens=committed;
            std::vector<uint8_t> raw(k*64*54,0xa5),group,emb;
            std::vector<RowRead> reads;
#include "lookup.inc"
#include "single.inc"
            const auto before=*rows_ring.tail_;
            const auto begin=Timer::now();
            if(k==1) {
                prep_reads(pos,toks[0],raw,emb,reads,true);
                for(unsigned e=from_ram?1:0;e<4;++e) group.insert(group.end(),16,uint8_t(e+1));
                REQUIRE(rows_ring.start(reads,group,pass==0?RowRing::kGroups:1));
            } else look_up();
            stats.lookup+=elapsed(begin);
            for(uint32_t part=1;part<=4;++part) {
                const auto w=Timer::now();
                while(!rows_ring.ready(part)) {
                    if(part>1 || !A.two) REQUIRE(rows_ring.more(4));
                    REQUIRE(elapsed(w)<2000000);
                }
                REQUIRE(rows_ring.wait(part)); stats.wait+=elapsed(w);
                const auto d=Timer::now();
#include "decode.inc"
                stats.decode+=elapsed(d);
            }
            REQUIRE(!rows_ring.busy());
            std::set<std::tuple<int,unsigned,uint64_t>> keys;
            unsigned slot=0;
            for(size_t i=0;i<reads.size();++i) {
                const auto& q=reads[i];
                const bool fresh=keys.emplace(q.fd,group[i],q.at>>12).second;
                if(fresh || !grouped) {
                    const auto& sq=reinterpret_cast<io_uring_sqe*>(rows_ring.sqe_)[(before+slot++)&rows_ring.mask_];
                    REQUIRE(sq.fd==q.fd && sq.off==(q.at&~4095ull) && sq.user_data==i);
                }
                stats.prefix+=q.fd!=fd2; stats.crossings+=(q.at&4095)+54>4096;
            }
            const uint32_t count=*rows_ring.tail_-before;
            REQUIRE(count==(grouped?keys.size():reads.size()));
            stats.rows+=64*k; stats.unique+=keys.size(); stats.sqes+=count; stats.mapped+=from_ram?16*k:0;
            for(unsigned i=0;i<count;++i) stats.bytes+=reinterpret_cast<io_uring_sqe*>(rows_ring.sqe_)[(before+i)&rows_ring.mask_].len;
            for(unsigned m=0;m<k;++m) {
                const auto j=pos+m; uint64_t ref[4][16];
                engram_ids(loader.meta,full[j],j?int64_t(full[j-1]):-1,j>1?int64_t(full[j-2]):-1,ref);
                if(mode!=3) REQUIRE(!memcmp(ref,&expected[j*64],sizeof ref));
                if(k>1) REQUIRE(!memcmp(ref,&ids[m*64],sizeof ref));
                record(ref,sizeof ref);
                for(unsigned e=0;e<4;++e) for(unsigned h=0;h<16;++h) {
                    const unsigned idx=m*64+e*16+h;
                    const auto off=rows_at+ref[e][h]*54;
                    if(e || !from_ram) {
                        const unsigned i=(e-unsigned(from_ram))*k*16+m*16+h;
                        REQUIRE(reads.at(i).at==off && reads[i].out==raw.data()+idx*54 && group[i]==e+1);
                    }
                    uint8_t src[54]; float y[96]; REQUIRE(pread(plain,src,54,off)==54);
                    REQUIRE(!memcmp(src,raw.data()+idx*54,54)); decode_engram(src,y);
                    REQUIRE(!memcmp(y,in[m].engram[e]+h*96,sizeof y)); record(src,54); record(y,sizeof y);
                }
            }
        }
        REQUIRE(stats.prefix==(mode==1?600u:0u));
        if(mode==3) REQUIRE(stats.unique==64 && stats.sqes==(grouped?64:256));
        stats.print(mode==0?"source":mode==1?"copy":mode==2?"map":"stress");
    }
    p.reader.reset(); close(fd1); close(fd2); close(plain);
    struct rusage usage{}; REQUIRE(!getrusage(RUSAGE_SELF,&usage));
    printf("PASS digest=%016lx minflt=%ld majflt=%ld maxrss_kib=%ld\n",digest,usage.ru_minflt,usage.ru_majflt,usage.ru_maxrss);
}
