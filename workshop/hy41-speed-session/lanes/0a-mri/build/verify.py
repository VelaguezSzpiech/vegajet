"""CPU only: compile the actual tracing fragments against in-memory queues."""
from pathlib import Path
import subprocess as sp, os, csv
os.chdir(Path(__file__).resolve().parent)
os.environ['TMPDIR']=os.getcwd()
src=Path('../source/tools')
pre=(src/'hy41_prompt.cpp').read_text()
rows=(src/'hy41_engine_rows.inc').read_text()
native=(src/'hy41/slots/serve/native_serve.inc').read_text()
def piece(s,a,b):
    start=s.index(a)
    return s[start:s.index(b,start)]
code=r'''
#include "tools/hy41/slots/stream.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <chrono>
using namespace vegajet::hy41;
using Clock=std::chrono::steady_clock;
double us(auto,auto) {return 0;}
[[noreturn]] void die(const char* msg){throw std::runtime_error(msg);}
'''+piece(pre,'namespace raw_mri {','static void use_way')+r'''
struct Launch {const char* kernel; const char* what; uint32_t layer;};
struct RowLaunch {Launch x; uint8_t rows,row;};
struct Queue {
    uint32_t outstanding[kCards]{}, submitted=0, waits=0;
    bool submit_batch(uint32_t c){assert(c==submitted++ && outstanding[c]<=2048); return true;}
    bool wait_idle(uint32_t c){assert(submitted==kCards&&c==waits++); outstanding[c]=0; if(waits==kCards) submitted=waits=0; return true;}
} dev;
struct Guard {void dispatch(auto...){}} guard;
void decode(size_t n, bool broken=false) {
    const bool slot_owner=true, plain4=false, stripe_store=false;
    '''+piece(native,'const bool mri_on=', 'server.ready();')+piece(rows,'struct PhaseLaunch {','// The merged lists of a pass')+r'''
    struct Test {uint32_t count; bool rebound, want;};
    uint64_t epoch0=5000000000ULL;
    for(auto step:std::vector<Test>{{1,true,false},{1,false,true},{1,false,false},{2,false,true},{2,false,false},{2,true,false},{2,false,true},{4,true,false},{4,false,true},{4,false,false}}){
        slots::Lease action{}; action.count=step.count; action.epoch=++epoch0;
        bool rebound=step.rebound; ph={};
        '''+piece(native,'if (rebound || action.count','pass(owner.pos')+r'''
        assert(ph.sample==(!rebound&&(step.want||sample_all)));
        if(!ph.sample) continue;
        std::vector<RowLaunch> out_k[kCards];
        std::vector<uint64_t> ticks[kCards];
        uint64_t stamps[kCards]={1,2,3};
        auto launch=[&](uint32_t c,const char* name,int,int,int,void* arg,int bytes){
            assert(!strcmp(name,"vj_kfd_stamp_realtime")&&bytes==12);
            uint32_t i; memcpy(&i,(char*)arg+8,4); assert(i==ticks[c].size());
            ++dev.outstanding[c]; ticks[c].push_back(9000000000ull+c*100000+i*25);
        };
        '''+piece(rows,'const auto mark =','if (stamp) for')+r'''
        for(size_t i=0,held=0;i<n;++i){
            for(uint32_t c=0;c<kCards;++c){
                out_k[c].push_back({{c?"other":"kernel","gate,up",i==0?kLayers:uint32_t(i%kLayers)},uint8_t(step.count),0});
                ++dev.outstanding[c];
            }
            const auto& a=out_k[0][i];
            '''+piece(rows,'if (ph.sample) {\n                phase_mark_launch','if (stamp && (i + 1u == n')+r'''
            (void)held;
        }
        assert(ph.fences==(n-1)/900);
        for(uint32_t c=0;c<kCards;++c) {++dev.outstanding[c];dev.submit_batch(c);}
        for(uint32_t c=0;c<kCards;++c) dev.wait_idle(c);
        if(broken) ticks[0][1]=0;
        auto download=[&](uint32_t c,void* dst,uint64_t src,size_t size){assert(src==c+1&&ticks[c].size()==n+1&&size==8*(n+1)); memcpy(dst,ticks[c].data(),size); return true;};
        auto epoch=(unsigned long long)action.epoch;
        '''+piece(native,'if (ph.sample) {\n                    std::FILE','std::fflush(stdout);')+r'''
    }
}
namespace pre {struct Launch{ std::string kernel; const char* what; uint32_t layer,gx=1,gy=1,block=1,ka=0,bytes=0; };}
enum class Order {file};
struct OrderCheck{bool launch(auto...){return true;} bool may(auto...){return true;} std::string error;};
struct Reader {
    uint32_t N=128; uint64_t scratch_bytes=40,scratch[kCards]={10,20,30};
    struct {OrderCheck* order;} h;
    std::vector<uint64_t> ticks[kCards];
    void stamp_in(uint32_t c,uint32_t idx){assert(idx==ticks[c].size()); ticks[c].push_back(8000000000ull+c*100+25*idx);}
    void launch(auto...){}
    void down(uint32_t c,void* dst,uint64_t src,size_t size){assert(src==scratch[c]&&ticks[c].size()==c+3&&size==8*ticks[c].size()); memcpy(dst,ticks[c].data(),size);}
    [[noreturn]] void stop(const std::string& msg){throw std::runtime_error(msg);}
};
void prefill(uint32_t batches,bool small=false,bool broken=false){
    '''+piece(pre,'const char* watch = std::getenv("HY41_PRE_STAMP")','auto edge =')+r'''
    (void)intervals;
    slots::SlotOwner owner(4);
    struct {uint64_t mri_epoch; std::string mri_mode; uint32_t mri_width;} prompt;
    for(uint32_t id=0;id<2;++id){
        slots::StreamRequest req{100000000000ull+id,4096,12,std::vector<uint32_t>(4096,55),{120025,120000}};
        assert(owner.enqueue(req)); auto action=owner.next(); assert(action.task==slots::Task::prefill);
        '''+piece(native,'uint32_t width=0;','const auto best=prompt.read')+r'''
        auto [mri_epoch,mri_mode,mri_width]=prompt;
        assert(mri_width==id+1&&mri_mode==(id?"joint":"serial"));
        for(uint32_t i=0;i<batches;++i){
            Reader p; OrderCheck order; p.h.order=&order; if(small)p.scratch_bytes=39;
            struct Seg {size_t begin[kCards],end[kCards];};
            struct {std::vector<pre::Launch> of[kCards]; std::array<Seg,2> segs;} x{};
            for(uint32_t c=0;c<kCards;++c){
                x.of[c].resize(c+2,{"pre_kernel","part,x",kLayers}); x.segs[0].end[c]=x.segs[1].begin[c]=1; x.segs[1].end[c]=c+2;
            }
            const bool more=i+1<batches;
            '''+piece(pre,'const bool timed = automatic','auto start = b0;')+r'''
            for(const auto& g:x.segs){
                '''+piece(pre,'if (timed && &g == &x.segs.front())','Clock::time_point issued;')+r'''
            }
            if(!timed)for(const auto& t:p.ticks)assert(t.empty());
            if(timed&&broken)p.ticks[0][1]=0;
            '''+piece(pre,'if (timed) {\n            std::FILE*','const auto logged =')+r'''
        }
        owner.loaded(action);
        auto d=owner.next(); assert(d.task==slots::Task::decode);
        struct Row {float v[kCards]; uint32_t id[kCards],best;}; Row results[2]{};
        for(auto& q:results)for(uint32_t c=0;c<kCards;++c)q.id[c]=vocab_range(c).begin;
        owner.commit(d,std::span<const Row>(results,d.count));
    }
}
int main(int argc,char** argv){
    assert(argc==2); std::string cmd=argv[1];
    try {
        if(cmd=="limit") decode(4095);
        else if(cmd=="overflow")decode(4096);
        else if(cmd=="scratch")prefill(1,true);
        else if(cmd=="backwards")decode(2,true);
        else if(cmd=="preback")prefill(1,false,true);
        else {decode(2);prefill(cmd=="single"?1:5);}
    } catch (const std::runtime_error& e){fprintf(stderr,"%s\n",e.what());return 2;}
}
'''
Path('cpu_check.cpp').write_text(code)
sp.run(['nice','-n','15','g++','-std=c++20','-O1','-I../source','-I../source/include','cpu_check.cpp','-o','cpu_check'],check=True)
def run(cmd='default',error=None,**env):
    p=sp.run(['./cpu_check',cmd],env={**{k:v for k,v in os.environ.items() if not k.startswith('HY41_')},**env},capture_output=True,text=True)
    assert (p.returncode,p.stderr)==((2,error+'\n') if error else (0,'')),(p.returncode,p.stderr)
    return list(csv.reader(s for s in p.stdout.splitlines() if s.startswith('MRI_RAW,')))
def check(data,expected_batches,all_steps=False,n=2):
    de=[r for r in data if r[9]=='decode']; pr=[r for r in data if r[9]=='prefill']
    epochs=[2,3,4,5,7,9,10] if all_steps else [2,4,7,9]
    assert len(de)==len(epochs)*3*n and len(pr)==len(expected_batches)*18
    for pos,r in enumerate(de):
        step=epochs[pos//(3*n)]; card=pos//n%3; j=pos%n; w=1 if step<4 else 2 if step<8 else 4
        start=9000000000+card*100000+25*j
        assert r==list(map(str,['MRI_RAW',card,5000000000+step,j,j%42 if j else -1,'other' if card else 'kernel','gate;up',start,start+25,'decode','serial' if w==1 else 'joint',w,w,0])),r
    at=0
    for w in [1,2]:
        for batch in expected_batches:
            for card in range(3):
                for j in range(card+2):
                    start=8000000000+card*100+25*j
                    assert pr[at]==list(map(str,['MRI_RAW',card,2*w-1,j,-1,'pre_kernel','part;x',start,start+25,'prefill','serial' if w==1 else 'joint',w,128,batch]))
                    at+=1
check(run(),[])
check(run(HY41_PRE_STAMP='auto',HY41_MRI_ALL='1'),[0,4],True)
check(run('single',HY41_PRE_STAMP='auto'),[0])
check(run(HY41_PRE_STAMP='1,3',HY41_MRI_OUT=''),[1,3])
check(run(HY41_PRE_STAMP='last'),[3])
check(run('limit'),[],n=4095)
f=Path('output.csv'); f.write_text('prefix\n'); assert not run(HY41_MRI_OUT=str(f)); assert not run(HY41_MRI_OUT=str(f),HY41_PRE_STAMP='')
with f.open() as inp:
    assert next(inp)=='prefix\n'; rows=list(csv.reader(inp));check(rows[:60],[0,4]);check(rows[60:],[])
run('overflow','phase stamp overflow'); run('scratch','prefill stamp overflow',HY41_PRE_STAMP='auto'); run('backwards','nonmonotone phase stamp');run('preback','nonmonotone prefill stamp',HY41_PRE_STAMP='auto')
run(error='cannot open HY41_MRI_OUT',HY41_MRI_OUT='.')
print('PASS: CPU-only extracted C++ telemetry paths, 3 cards, serial/joint, steady/rebind/all, N+1 stamps, 4095/4096, segmented unequal lists, tail, selectors, CSV/append/stdout, negative cases')
