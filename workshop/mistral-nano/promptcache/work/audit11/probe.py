import subprocess,pathlib,os
s=pathlib.Path('../../src/tools/m5n/vj_m5n_engine.cpp').read_text();os.environ['TMPDIR']=os.getcwd()
def part(a,b):return s[s.index(a):s.index(b,s.index(a))]
code=r'''
#include <csignal>
#include <cstdio>
#include <deque>
#include <vector>
#include <chrono>
#include <string>
#include <filesystem>
#include <fcntl.h>
#include "tools/m5n/m5n_lane_sched.hpp"
#include "tools/m5n/m5n_serve.hpp"
namespace vegajet::m5n { constexpr uint32_t kVocab=262144, kCacheChunk=32; }
namespace vm=vegajet::m5n;
namespace mk{constexpr int kKvRow=528,kIkeyRow=132;}
[[noreturn]] void die(std::string s) {fprintf(stderr,"%s\n",s.c_str());exit(1);}
namespace vjhsa {void quit(int x){exit(x);}}
void cool_down(){}
'''+part('volatile std::sig_atomic_t stop_signal','\n}')+r'''
}
struct Block {char mixer; struct {uint64_t conv_ring,nh,s_ring;}gdp;uint8_t *kv=nullptr,*ikey=nullptr;};
struct Engine {
 struct Rank {struct {bool profile=false;void set_profile(bool){}}q;Block mtp;std::vector<Block> blocks;} r[1];
 bool cache_use=false,fast_opt=false,use_mtp=false;
 std::function<bool()> stop_prompt;
 uint32_t lane=0, lanes=2,ctx_rows=16384,cached=0,topk=100;
 uint64_t steps_ahead=0, steps_dropped=0;std::array<uint64_t,vm::kLaneMaxRows+1> lane_steps{};
 struct {double paused_ms(){return 0;} double peak_junction(){return 0;}}heat;
 void drop_recorded(){} void stay_cool(){stop_if_asked();}
 using HiddenRow=int; int lane_prev[8]{};
 int hidden(int){return 0;} int draft_hidden(int){return 0;}
 void append_lanes(auto&,auto&,auto&){set_lane(0);}
 auto draft_lanes(const std::vector<vm::LaneRow>& a,const std::vector<int>& t,const std::vector<int>& h){std::vector<vm::LaneDraft> out;for(int x:t)out.push_back({x+1,8});return out;}
 int prefill_lane(int i,const std::vector<int>& v,int){stay_cool();set_lane(i);return v.back()+1;}
 std::vector<int> step_rows(auto& rows,std::vector<int> t,auto&){set_lane(rows.size()==1?rows.front().lane:0);++lane_steps[rows.size()];for(int& x:t)++x;return t;}
'''+part('    void set_lane(','    // ---- recording ----')+'''};
void print_profile(Engine&, FILE*){}
'''+part('// A request line, see main.','// NAME=step-opts;spec')+r'''
int main(int argc,char** argv){
 struct sigaction on_stop{};
'''+part('    on_stop.sa_handler','    e.load(gguf')+r'''
 std::string mode(argv[1]);
 if(mode=="path") {
 struct Variant {std::string name;}; std::string prompts=argv[2],gguf=argv[3],variant_dir=".";std::vector<Variant> vars{{"raw"}};
'''+part('    const auto variant_log =','    if (lanes > 1)  // the lanes share')+r'''return 0;}
 if(mode=="line") {vm::LineSource input(0,std::stoi(argv[2])); std::string l;vm::ServeRequest q;while(input.next(l,true,[]{}))printf("size=%zu dropped=%d valid=%d\n",l.size(),l=="?",vm::parse_serve(l,262144,100,q).empty());return 0;}
 Engine e; std::deque<Req> qs;
 if(mode=="variant"){
 e.lanes=std::stoi(argv[2]);e.ctx_rows=32768/e.lanes;
 std::vector<uint8_t> kv(32768*528),ik(32768*132);auto& b=e.r[0].mtp;b.kv=kv.data();b.ikey=ik.data();int n;while(scanf("%d",&n)==1)qs.push_back({"1",{4},n});
 serve_lanes(e,qs,e.lanes,{},32,0,false,false);
 fprintf(stderr,"raw final lane=%u kv=%td ik=%td ",e.lane,b.kv-kv.data(),b.ikey-ik.data());e.drop_recorded();e.set_lane(0);e.use_mtp=true;e.set_lane(0);fprintf(stderr,"mtp start lane=%u kv=%td ik=%td\n",e.lane,b.kv-kv.data(),b.ikey-ik.data());return 0;}
 vm::LineSource input(0);e.use_mtp=mode=="spec";serve_lanes(e,qs,2,{2},32,e.use_mtp?3:0,false,false,stdout,&input);
 size_t cap=0;for(auto& r:qs)cap+=r.ids.capacity();fprintf(stderr,"retained reqs=%zu sizeof=%zu prompt capacity=%zu output error=%d\n",qs.size(),sizeof(Req),cap,ferror(stdout));
}
'''
subprocess.run(['g++','-x','c++','-std=c++20','-I../../src','-D_GLIBCXX_ASSERTIONS','-o','probe','-'],input=code,text=True,check=True)
