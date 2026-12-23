// SPDX-License-Identifier: AGPL-3.0-only
#include "core/autopack/materialize.hpp"
#include "core/autopack/placement.hpp"
#include "core/hsaco_bundle.hpp"
#include "core/quant_registry.hpp"
#include "core/quant_repacker.hpp"
#include "tests/test_common.hpp"
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <new>
#include <set>
#include <sys/mman.h>
#include <sys/wait.h>

namespace {
bool track=false;
size_t live_bytes=0, peak_live=0, largest_allocation=0, mappings=0;
struct alignas(std::max_align_t) Allocation { size_t bytes; bool tracked; };
}
void* operator new(size_t n) {
    if (n > SIZE_MAX-sizeof(Allocation)) throw std::bad_alloc();
    auto* p=static_cast<Allocation*>(std::malloc(sizeof(Allocation)+n));
    if (!p) throw std::bad_alloc();
    p->bytes=n; p->tracked=track;
    if (track) {
        live_bytes+=n; peak_live=std::max(peak_live,live_bytes);
        largest_allocation=std::max(largest_allocation,n);
    }
    return p+1;
}
void operator delete(void* ptr) noexcept {
    if (!ptr) return;
    auto* p=static_cast<Allocation*>(ptr)-1;
    if (p->tracked) live_bytes-=p->bytes;
    std::free(p);
}
void* operator new[](size_t n) { return ::operator new(n); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, size_t) noexcept { ::operator delete(p); }
// libstdc++ stable_sort uses nothrow new for its temporary buffer. Route it
// through the same header/accounting as throwing new, including under ASan.
void* operator new(size_t n, const std::nothrow_t&) noexcept {
    try { return ::operator new(n); } catch (const std::bad_alloc&) { return nullptr; }
}
void* operator new[](size_t n, const std::nothrow_t&) noexcept {
    return ::operator new(n, std::nothrow);
}
void operator delete(void* p, const std::nothrow_t&) noexcept { ::operator delete(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { ::operator delete(p); }
extern "C" void* __real_mmap(void*,size_t,int,int,int,off_t);
extern "C" void* __wrap_mmap(void* a,size_t b,int c,int d,int e,off_t f) {
    if (track) ++mappings;
    return __real_mmap(a,b,c,d,e,f);
}
namespace v=vegajet;
namespace c=v::pack::cache;
namespace q=v::quant;
namespace fs=std::filesystem;
using Buffer=v::pack::HostBuffer;
void save(const std::string& path, const std::vector<uint8_t>& bytes) {
    std::ofstream out(path,std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()),bytes.size()); VJ_CHECK(out.good());
}
std::string load(const std::string& path) {
    std::ifstream in(path); return {std::istreambuf_iterator<char>(in),{}};
}
void metadata(vjtest::GgufWriter& w) {
    w.kv_str("general.architecture","llama"); w.kv_u32("llama.block_count",1);
    w.kv_u32("llama.embedding_length",64); w.kv_u32("llama.attention.head_count",8);
    w.kv_u32("llama.attention.head_count_kv",4); w.kv_u32("llama.expert_count",4);
    w.kv_u32("llama.expert_used_count",1);
}
c::Pack envelope(const v::GgufFile& f, const v::HwProfile& hw, const v::pack::Placement& p) {
    VJ_CHECK(p.fits);
    c::Pack pack; pack.placement_json=p.to_json();
    pack.identity={c::model_identity(f),c::hardware_identity(hw),"{}",c::kPlannerVersion,c::digest(pack.placement_json)};
    for (size_t r=0;r<hw.gpus.size();++r) pack.ranks.push_back({c::digest("card"+std::to_string(r)),"gfx906",{}});
    return pack;
}
void replace(std::string& s,const std::string& a,const std::string& b) {
    const auto at=s.find(a); VJ_CHECK(at!=std::string::npos); s.replace(at,a.size(),b);
}
void reseal(c::Pack& p) { p.identity.placement_hash=c::digest(p.placement_json); }
int command(const std::string& bin,const std::string& model,const std::string& pack,const std::string& log) {
    std::cout.flush(); std::fflush(nullptr);
    const auto pid=fork(); VJ_CHECK(pid>=0);
    if (!pid) {
        FILE* out=std::freopen(log.c_str(),"w",stdout); if (!out) _exit(126);
        if (dup2(fileno(out),STDERR_FILENO)<0) _exit(126);
        execl(bin.c_str(),bin.c_str(),model.c_str(),pack.c_str(),nullptr); _exit(127);
    }
    int status=0; VJ_CHECK(waitpid(pid,&status,0)==pid && WIFEXITED(status)); return WEXITSTATUS(status);
}
template<class T> void append(std::vector<uint8_t>& b,const std::vector<T>& data) {
    const auto* p=reinterpret_cast<const uint8_t*>(data.data());
    if (!data.empty()) b.insert(b.end(),p,p+data.size()*sizeof(T));
}
int main(int argc,char** argv) {
    // Exercise both allocation paths explicitly; the memory-bound proof below
    // must count library nothrow scratch allocations as well as ordinary new.
    track=true;
    void* a=::operator new(19,std::nothrow);
    void* b=::operator new[](23,std::nothrow);
    VJ_CHECK(a && b && live_bytes==42 && peak_live==42 && largest_allocation==23);
    ::operator delete(a);
    ::operator delete[](b);
    VJ_CHECK(live_bytes==0);
    track=false;
    peak_live=largest_allocation=0;
    VJ_CHECK(argc==2);
    const auto dir=fs::current_path()/("vj201-materialize-"+std::to_string(getpid()));
    VJ_CHECK(fs::create_directory(dir));
    const auto model=(dir/"model.GGUF").string(), path=(dir/"model.vjpack").string();
    const auto wrong=(dir/"wrong.GGUF").string(), log=(dir/"verify.log").string();
    std::map<std::string,std::vector<uint8_t>> payloads;
    vjtest::GgufWriter w; metadata(w);
    auto tensor=[&](const std::string& name,uint32_t type,std::vector<uint64_t> dims) {
        const auto tr=v::ggml_type_traits(type);
        uint64_t count=1; for (auto d:dims) count*=d;
        auto& bytes=payloads[name]; bytes.resize(count/tr.block_elems*tr.block_bytes);
        if (type==0) {
            for (size_t i=0;i<bytes.size()/4;++i) {
                const float f=float(int(i%97)-48)/8;
                std::memcpy(bytes.data()+i*4,&f,4);
            }
        } else if (type==1) {
            for (size_t i=0;i<bytes.size()/2;++i) {
                const uint16_t h=q::f32_to_fp16(float(int(i%31)-15));
                std::memcpy(bytes.data()+i*2,&h,2);
            }
        } else {
            for (size_t i=0;i<bytes.size();++i) bytes[i]=uint8_t(i*13+17);
            for (size_t i=0;i<bytes.size();i+=tr.block_bytes) { bytes[i]=0; bytes[i+1]=0x3c; }
        }
        w.tensor(name,std::move(dims),type,bytes);
    };
    tensor("token_embd.weight",1,{64,128});
    tensor("blk.0.attn_q.weight",8,{64,128});
    tensor("blk.0.ffn_up.weight",0,{64,128});
    tensor("blk.0.ffn_gate.weight",20,{64,128}); // IQ4_NL
    tensor("blk.0.ffn_up_exps.weight",1,{64,128,4});
    tensor("blk.0.ffn_down_exps.weight",1,{64,128,4});
    tensor("blk.0.attn_norm.weight",0,{64});
    tensor("output.weight",1,{64,128});
    save(model,w.build()); w.kv_str("general.name","other identity"); save(wrong,w.build());
    v::GgufFile f; VJ_CHECK(f.open(model));
    v::HwProfile hw; VJ_CHECK(!v::planning::inventory("mi50-16,mi50-32",hw));
    hw.gpus[1].bw_gbs=3*hw.gpus[0].bw_gbs;
    v::planning::Plan decision; decision.prediction=v::planning::Prediction{};
    decision.host_experts={{0,3}}; decision.cut_experts={{0,1}};
    auto placement=v::pack::place(f,hw,decision);
    auto pack=envelope(f,hw,placement);
    c::write(path,pack); c::Pack read; std::string why;
    VJ_CHECK(c::inspect(path,read,why)==c::Lookup::Hit);
    v::pack::MaterializeOptions o; o.rows_per_buffer=13; o.working_bytes=65536;
    std::vector<Buffer> rank_buffers,host_buffers;
    const auto ranks=[&](const Buffer& b){VJ_CHECK(b.rank>=0); rank_buffers.push_back(b);};
    const auto host=[&](const Buffer& b){VJ_CHECK(b.rank==-1); host_buffers.push_back(b);};
    auto report=v::pack::materialize(model,read,ranks,host,o);
    // Independent slicing uses fixture payloads, not the production source offsets,
    // sharder or mmap reader. It checks every chunk of every expert on both ranks.
    std::map<std::pair<std::string,uint32_t>,std::vector<uint32_t>> coverage;
    std::vector<std::vector<uint8_t>> rank_bytes(2); uint64_t host_total=0;
    auto check=[&](const Buffer& b) {
        const bool expert=b.expert!=UINT32_MAX, norm=b.tensor.find("norm")!=std::string::npos;
        const uint64_t rows=norm?1:128, e=expert?b.expert:0;
        const auto rb=payloads.at(b.tensor).size()/(rows*(expert?4:1));
        const auto start=(e*rows+b.row_begin)*rb;
        const auto stop=(e*rows+b.row_end)*rb;
        std::vector<uint8_t> expected(payloads.at(b.tensor).begin()+start,payloads.at(b.tensor).begin()+stop);
        VJ_CHECK(b.bytes==expected && b.planes.size()==1 && b.planes[0].row_stride==rb);
        VJ_CHECK(b.sha256==v::bundle::to_hex(v::bundle::sha256(expected.data(),expected.size())));
        VJ_CHECK(b.source_offset==f.tensor(b.tensor)->offset+start);
        if (b.rank>=0 && !norm) {
            const uint64_t begin=b.rank?32:0,end=b.rank?128:32;
            VJ_CHECK(b.row_begin>=begin && b.row_end<=end);
        }
        auto& covered=coverage[{b.tensor,b.expert}]; if (covered.empty()) covered.resize(rows);
        for (auto r=b.row_begin;r<b.row_end;++r) ++covered[r];
        if (b.rank<0) {
            VJ_CHECK(expert && (b.expert==1 || b.expert==3) && b.cut==(b.expert==1));
            host_total+=b.bytes.size();
        } else append(rank_bytes[size_t(b.rank)],b.bytes);
    };
    for (const auto& b:rank_buffers) check(b);
    for (const auto& b:host_buffers) check(b);
    VJ_CHECK(host_total==placement.ram_bytes && report.host.bytes==host_total);
    for (const auto& group:coverage) for (auto count:group.second)
        VJ_CHECK(count==(group.first.first.find("norm")!=std::string::npos?2u:1u));
    VJ_CHECK(coverage.size()==14); // 6 ordinary tensors + 2 * 4 expert matrices
    for (size_t r=0;r<2;++r) {
        uint64_t hash=14695981039346656037ull;
        for (auto b:rank_bytes[r]) hash=(hash^b)*1099511628211ull;
        VJ_CHECK(report.ranks[r].bytes==placement.cards[r].weights && report.ranks[r].fnv1a64==hash);
    }
    std::cout<<"materialize: byte-exact independent slices, asymmetric ranks, replicas, host/cut lists and checksums passed\n";
    const auto discard=[](const Buffer&){};
    // v2 deliberately binds metadata/table, not the payload. Payload changes must
    // change emitted checksums; never present this identity as a full content hash.
    const auto modified=(dir/"modified.GGUF").string();
    auto modified_bytes=load(model); modified_bytes[size_t(f.data_offset())]^=1;
    save(modified,{modified_bytes.begin(),modified_bytes.end()});
    const auto modified_report=v::pack::materialize(modified,pack,discard,discard,o);
    VJ_CHECK(modified_report.model_identity==report.model_identity &&
             modified_report.ranks[0].fnv1a64!=report.ranks[0].fnv1a64 &&
             modified_report.ranks[1].fnv1a64==report.ranks[1].fnv1a64);
    auto refusal=[&](const std::string& source,c::Pack bad,const std::string& expected) {
        size_t calls=0; auto sink=[&](const Buffer&){++calls;};
        bool caught=false; mappings=0; track=true;
        try { v::pack::materialize(source,bad,sink,sink,o); }
        catch (const std::exception& e) { caught=std::string(e.what()).find(expected)!=std::string::npos; }
        track=false;
        VJ_CHECK(caught && calls==0 && mappings==0);
    };
    refusal(wrong,pack,"model identity mismatch");
    auto bad=pack; bad.identity.model_hash=c::digest("wrong"); refusal(model,bad,"model identity mismatch");
    bad=pack; replace(bad.placement_json,"\"source_offset\":0","\"source_offset\":1"); reseal(bad); refusal(model,bad,"extent mismatch");
    bad=pack; replace(bad.placement_json,"\"fits\":true","\"fits\":false"); reseal(bad); refusal(model,bad,"refused");
    bad=pack; replace(bad.placement_json,"\"rank\":0,\"row_begin\":0","\"rank\":99,\"row_begin\":0"); reseal(bad); refusal(model,bad,"rank out of range");
    bad=pack; replace(bad.placement_json,"\"schema\":1","\"schema\":1,\"schema\":1"); reseal(bad); refusal(model,bad,"duplicate JSON key");
    bad=pack; replace(bad.placement_json,"\"row_end\":32","\"row_end\":31"); reseal(bad); refusal(model,bad,"extent mismatch");
    const auto first=pack.placement_json.find("\"slices\":[")+10;
    const auto first_end=pack.placement_json.find('}',first)+1;
    bad=pack; bad.placement_json.insert(first,bad.placement_json.substr(first,first_end-first)+",");
    reseal(bad); refusal(model,bad,"duplicate slices");
    bad=pack; bad.placement_json.erase(first,first_end-first+1);
    reseal(bad); refusal(model,bad,"gapped");
    bad=pack; replace(bad.placement_json,"\"type\":1","\"format\":\"unknown\",\"type\":1");
    reseal(bad); refusal(model,bad,"unsupported GPU format");
    bad=pack; replace(bad.placement_json,"\"cut\":true,\"rank\":-1","\"cut\":true,\"rank\":0");
    reseal(bad); refusal(model,bad,"invalid host/cut route");
    bad=pack; bad.identity.placement_hash=c::digest("stale placement"); refusal(model,bad,"placement identity mismatch");
    auto too_small=o; too_small.working_bytes=1;
    bool refused_bound=false;
    try { v::pack::materialize(model,pack,discard,discard,too_small); }
    catch (const std::exception& e) { refused_bound=std::string(e.what()).find("one row exceeds")!=std::string::npos; }
    VJ_CHECK(refused_bound);
    std::cout<<"materialize: identity and malformed placement refusals occur before weight mmap passed\n";
    // Repack EVERY supported target through the established repacker, comparing all
    // output planes including native stride padding. No model-specific loader code.
    for (const std::string format:{"VJ_Q8_DP4A","VJ_Q4_DOT8","VJ_Q4_A8","VJ_IQ_PACKED"}) {
        for (bool fwht:{false,true}) {
            if (fwht && format!="VJ_Q4_DOT8") continue;
            auto native=pack;
            std::string changed;
            for (const auto& s:placement.slices) {
                if (s.rank<0 || s.source.n_dims==1) continue;
                const std::string needle="\"tensor\":\""+s.source.name+"\",\"type\":";
                if (changed.find(s.source.name+";")!=std::string::npos) continue;
                size_t at=0;
                while ((at=native.placement_json.find(needle,at))!=std::string::npos) {
                    const auto end=native.placement_json.find('}',at);
                    if (native.placement_json.substr(at,end-at).find("\"rank\":-1")!=std::string::npos) { at=end; continue; }
                    const std::string extra="\"format\":\""+format+"\",\"fwht64\":"+(fwht?"true,":"false,");
                    native.placement_json.insert(at,extra); at+=extra.size()+needle.size();
                }
                changed+=s.source.name+";";
            }
            reseal(native); size_t tested=0;
            peak_live=live_bytes; largest_allocation=0; mappings=0; track=true;
            v::pack::materialize(model,native,[&](const Buffer& b){
                if (b.format=="source") return;
                const auto& t=*f.tensor(b.tensor);
                const uint64_t rb=payloads.at(b.tensor).size()/(128*(b.expert==UINT32_MAX?1:4));
                const uint64_t e=b.expert==UINT32_MAX?0:b.expert;
                const auto* src=payloads.at(b.tensor).data()+(e*128+b.row_begin)*rb;
                const auto type=static_cast<q::DiskQuantType>(t.type);
                const auto rows=uint32_t(b.row_end-b.row_begin),cols=uint32_t(b.cols);
                std::vector<uint8_t> expected;
                if (format=="VJ_Q8_DP4A") {
                    const auto p=q::repack_to_vj_q8(type,src,rows,cols); append(expected,p.qs); append(expected,p.ds);
                } else if (format=="VJ_Q4_DOT8") {
                    const auto p=q::repack_to_vj_q4_dot8(type,src,rows,cols,fwht); append(expected,p.qs); append(expected,p.ds);
                } else if (format=="VJ_Q4_A8") {
                    const auto p=q::repack_to_vj_q4_a8(type,src,rows,cols); append(expected,p.qs); append(expected,p.dm);
                    VJ_CHECK(b.planes[0].row_stride==p.qs_row_stride_bytes && b.planes[1].row_stride==p.dm_row_stride_u32*4);
                } else {
                    const auto p=q::repack_to_vj_iq(type,src,rows,cols); append(expected,p.scale_plane); append(expected,p.sign_plane); append(expected,p.index_plane);
                }
                VJ_CHECK(b.bytes==expected && b.fwht64==fwht);
                VJ_CHECK(b.sha256==v::bundle::to_hex(v::bundle::sha256(expected.data(),expected.size())));
                ++tested;
            },discard,o);
            track=false;
            VJ_CHECK(tested>0 && mappings==1 && largest_allocation<=o.working_bytes && peak_live<(1ull<<20));
            if (format=="VJ_IQ_PACKED") {
                auto& registry=q::DecoderRegistry::instance();
                const auto type=q::DiskQuantType::IQ4_NL;
                const auto original=*registry.find(type);
                auto mismatch=original;
                mismatch.block_bytes=20;
                registry.register_format(type,mismatch);
                bool refused=false, delivered=false;
                try {
                    v::pack::materialize(model,native,[&](const Buffer& b){
                        if (b.source_type==uint32_t(type)) delivered=true;
                    },discard,o);
                } catch (const std::runtime_error& e) {
                    refused=std::string(e.what()).find("IQ repack")!=std::string::npos;
                }
                registry.register_format(type,original);
                VJ_CHECK(refused && !delivered);
            }
        }
    }
    std::cout<<"materialize: Q8, Q4 DOT8 (+FWHT), Q4 A8 and IQ repacker byte parity passed\n";
    // Sparse generated tensor: 32 MiB of real declared weights without allocating
    // its body in the writer. Global new + mmap wrappers observe the materializer.
    const auto large=(dir/"large.GGUF").string();
    vjtest::GgufWriter big; metadata(big);
    big.tensor("token_embd.weight",{64,262144},1,std::vector<uint8_t>(32));
    save(large,big.build()); fs::resize_file(large,64ull<<20);
    v::GgufFile bf; VJ_CHECK(bf.open(large));
    v::planning::Plan dense; dense.prediction=v::planning::Prediction{};
    auto large_pack=envelope(bf,hw,v::pack::place(bf,hw,dense));
    v::pack::MaterializeOptions limited; limited.working_bytes=65536;
    peak_live=live_bytes; largest_allocation=0; mappings=0; track=true;
    auto bounded=v::pack::materialize(large,large_pack,discard,discard,limited);
    track=false;
    VJ_CHECK(mappings==1 && largest_allocation<=limited.working_bytes && peak_live<(1ull<<20));
    VJ_CHECK(bounded.ranks[0].bytes+bounded.ranks[1].bytes==(32ull<<20));
    VJ_CHECK(bounded.peak_buffer_bytes<=65536 && bounded.ranks[0].buffers+bounded.ranks[1].buffers==1024);
    std::cout<<"materialize: bounded 32 MiB weights, peak heap="<<peak_live<<" largest allocation="<<largest_allocation<<" bytes passed\n";
    VJ_CHECK(command(argv[1],model,path,log)==0);
    auto output=load(log);
    VJ_CHECK(output.find("pack-verify CPU OK")!=std::string::npos && output.find("rank=0 bytes=")!=std::string::npos &&
             output.find("rank=1 bytes=")!=std::string::npos && output.find("host bytes=")!=std::string::npos && output.find("fnv1a64=")!=std::string::npos);
    std::cout<<output;
    VJ_CHECK(command(argv[1],wrong,path,log)==1 && load(log).find("model identity mismatch")!=std::string::npos);
    auto corrupted=load(path); corrupted[30]^=1; save(path,{corrupted.begin(),corrupted.end()});
    VJ_CHECK(command(argv[1],model,path,log)==1 && load(log).find("checksum mismatch")!=std::string::npos);
    std::cout<<"materialize: real pack-verify executable success, mismatch and corrupt-pack failures passed\n";
    fs::remove_all(dir);
}
