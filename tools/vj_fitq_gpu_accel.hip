// SPDX-License-Identifier: AGPL-3.0-only
// Offline packer, not an inference kernel. Build with -ffp-contract=off.
#include "fitq_gpu.hpp"
#include "fitq_t3.hpp"
#include <algorithm>
#include <stdexcept>
#ifdef FITQ_EMULATE
#define DEV inline
#else
#include <hip/hip_runtime.h>
#include <condition_variable>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#define DEV __device__ __forceinline__
#endif

namespace fitq_t3::gpu {
namespace {
constexpr U D=4*767*767;
DEV U multiplier(U t) {
    switch (t&3) {
        case 0: return 0x229C08B7u;
        case 1: return 0x1721C301u;
        case 2: return 0x1CBE79B1u;
        default:return 0xEF93FDEDu;
    }
}
DEV U mix(U p) { return p+(p&0x87878787u)*17u; }
using Pair=short __attribute__((vector_size(4)));
DEV Pair halves(U packed) {
    // Bitcast, not a scalar-to-vector splat: both high bytes contribute.
    Pair v;
    __builtin_memcpy(&v,&packed,sizeof(v));
    return v;
}
DEV U distance(U product,Target a) {
    U q=mix(product);
    Pair x=halves(q&0xff00ffu)-halves(a.even);
    Pair y=halves((q>>8)&0xff00ffu)-halves(a.odd);
#ifdef FITQ_EMULATE
    return x[0]*x[0]+x[1]*x[1]+y[0]*y[0]+y[1]*y[1];
#else
    return __builtin_amdgcn_sdot2(y,y,__builtin_amdgcn_sdot2(x,x,0,false),false);
#endif
}
// All K are odd. Recover digits from products to avoid a second LUT stream.
DEV U inverse(U k) {
    U z=1;
    for(int i=0;i<5;i++) z*=2-k*z;
    return z;
}
struct Node { U state,score,head,pre; };
DEV U index(U base,Target a) { return (a.cell+((base>>12)&7))*128; }
// Every bucket has a child of the cheapest parent with cost <= D. Thus
// max-min <= D. Rebase to bucket 0 minus D (unsigned modular arithmetic):
// next parent costs in [0,2D], without changing any ordering. Save ABSOLUTE
// prefix costs through t=1. The seam adds 2D before removing that prefix,
// so even its key fits: (2D + D + 2D + 2D) << 7 < 2^32.
static_assert(7*D < (1u<<25));
DEV U candidate(U prod,U parent,U ordinal,Target target) {
    return ((parent+distance(prod,target))<<7)|ordinal;
}
DEV U seam(U prod,Node a,const Target* t) {
    U s=prod*inverse(multiplier(3));
    s=(s<<12)|(a.head>>12);
    U cost=a.score+2*D-a.pre+distance(s*multiplier(0),t[0]);
    s=(s<<12)|(a.head&4095);
    return cost+distance(s*multiplier(1),t[1]);
}
DEV Node advance(Node a,U d,U key,U key0,int step) {
    U s=(a.state<<12)|d,score=key>>7;
    if(step>=1 && step!=63) score+=D-(key0>>7);
    return {s,score,step<2?s:a.head,step<2?key>>7:a.pre};
}
// Trace backwards. A cut at a multiple of four digits begins either on a
// word boundary or halfway through one. Save the top half until the wrap.
DEV void trace(const U* history,U cut,U p,U* dst,U* beam) {
    U bits=0,first=0;
    for(int t=63;t>=0;t--) {
        U link=history[t*32+p],d=link&4095;
        p=link>>12;
        U e=(((t+cut)&63)+1)*12,shift=(-e)&31;
        bits|=d<<shift;
        if(shift+12>=32) {
            U j=(e-1)>>5;
            if((cut&4) && t==62) first=bits;
            else {
                if(dst) dst[j]=bits;
                if(beam) beam[j]=bits;
            }
            bits=d>>(32-shift);
        }
    }
    if(cut&4) {
        U j=cut*12/32;
        if(dst) dst[j]=bits|first;
        if(beam) beam[j]=bits|first;
    }
}
#ifndef FITQ_EMULATE
// One Wave64 per tile. Both halves maintain identical survivors; lanes i
// and i+32 jointly minimize the four residues for bucket i over 32 parents.
extern "C" __global__ __launch_bounds__(64) void fitq_search(const Target* targets,const U* lut,U* history,U* winners) {
    U tile=blockIdx.x,lane=threadIdx.x;
    const Target* t=targets+tile*64;
    Node a{};
    for(int step=0;step<64;step++) {
        Target target=t[step];
        U k=multiplier(step),inv=inverse(k),base=(a.state<<12)*k;
        U key=~0u;
        if(step!=63) {
            // At t=0 the zero states duplicate p=0, which always wins
            // ties. A fixed trip count lets LLVM overlap dependent loads.
            #pragma unroll 4
            for(int p=0;p<32;p++) {
                U b=__builtin_amdgcn_readlane(base,p);
                U s=__builtin_amdgcn_readlane(a.score,p);
                const U* list=lut+index(b,target)+lane;
                U ord=4*p+(lane>>5);
                U lo=candidate(b+list[0],s,ord,target);
                U hi=candidate(b+list[64],s,ord+2,target);
                key=min(key,min(lo,hi));
            }
        } else {
            #pragma unroll 1
            for(int p=0;p<32;p++) {
                U b=__builtin_amdgcn_readlane(base,p);
                Node parent{0,U(__builtin_amdgcn_readlane(a.score,p)),U(__builtin_amdgcn_readlane(a.head,p)),
                            U(__builtin_amdgcn_readlane(a.pre,p))};
                const U* list=lut+index(b,target)+lane;
                for(U j=0;j<128;j+=64) {
                    U prod=b+list[j];
                    key=min(key,candidate(prod,seam(prod,parent,t),4*p+((lane+j)>>5),target));
                }
            }
        }
        key=min(key,__shfl_xor(key,32));
        U p=(key>>2)&31;
        Node parent{__shfl(a.state,p),0,__shfl(a.head,p),__shfl(a.pre,p)};
        U b=(parent.state<<12)*k;
        U d=(lut[index(b,target)+32*(key&3)+(lane&31)]*inv)&4095;
        a=advance(parent,d,key,__builtin_amdgcn_readfirstlane(key),step);
        if(lane<32) history[tile*2048+step*32+lane]=(p<<12)|d;
    }
    U winner=(a.score<<5)|(lane&31);
    for(int j=16;j;j>>=1) winner=min(winner,__shfl_xor(winner,j));
    if(!lane) winners[tile]=winner&31;
}
extern "C" __global__ __launch_bounds__(128) void fitq_trace(const Target* targets,const U* history,
                                                            const U* winners,U* words,U* beam) {
    __shared__ U links[2048];
    U tile=blockIdx.x,lane=threadIdx.x;
    for(U i=lane;i<2048;i+=128) links[i]=history[tile*2048+i];
    __syncthreads();
    if(lane<32) trace(links,targets[tile*64].cut,lane,lane==winners[tile]?words+24*tile:nullptr,
                      beam?beam+(tile*32+lane)*24:nullptr);
}
#else
// CPU-only execution of the same key, seam, link and serializer logic. No HIP
// headers, runtime, device discovery or wave intrinsics in this build.
void emulate_tile(const Target* t,const U* lut,U* words,U* beam) {
    U history[2048];
    Node a[32]{},next[32];
    for(int step=0;step<64;step++) {
        U k=multiplier(step),keys[32];
        std::fill_n(keys,32,~0u);
        for(int p=0;p<(step?32:1);p++) {
            U b=(a[p].state<<12)*k;
            for(U j=0;j<128;j++) {
                U prod=b+lut[index(b,t[step])+j];
                U s=step==63?seam(prod,a[p],t):a[p].score;
                keys[j&31]=std::min(keys[j&31],candidate(prod,s,4*p+j/32,t[step]));
            }
        }
        for(int i=0;i<32;i++) {
            U key=keys[i],p=(key>>2)&31,b=(a[p].state<<12)*k;
            U d=(lut[index(b,t[step])+32*(key&3)+i]*inverse(k))&4095;
            next[i]=advance(a[p],d,key,keys[0],step);
            history[step*32+i]=(p<<12)|d;
        }
        std::copy_n(next,32,a);
    }
    int best=0;
    for(int i=1;i<32;i++) if(a[i].score<a[best].score) best=i;
    for(int i=0;i<32;i++) trace(history,t->cut,i,i==best?words:nullptr,beam?beam+24*i:nullptr);
}
#endif

// VJH1: project 16x16 choices left to right, independently in each 128-column
// group. All reductions affecting a decision retain the scalar CPU order.
// A phase operates on shared arrays; the offline build visits its lanes serially.
#ifdef FITQ_EMULATE
#define KERNEL(name,n) void name(U block,Work a)
#define SHARED
#define SYNC()
#define LANES(i,n) for(U i=0;i<(n);++i)
#else
#define KERNEL(name,n) extern "C" __global__ __launch_bounds__(n) void name(Work a)
#define SHARED __shared__
#define SYNC() __syncthreads()
#define LANES(i,n) for(U i=threadIdx.x;i<(n);i+=blockDim.x)
#define block blockIdx.x
#endif
struct Work {
    U* words;
    const U* beam;
    const float *x,*scales;
    const double* h;
    double *v,*g,*scores;
    Stats* stats;
    U k,step;
};
static_assert(sizeof(Work)==80);
DEV U unpack(const U* w,U i) {
    U e=(i/4+1)*12,j=(e-1)/32,shift=(-e)&31;
    U s=w[j]>>shift;
    if(shift) s|=w[j?j-1:23]<<(32-shift);
    return (mix(s*multiplier(i/4))>>(8*(i&3)))&255;
}
DEV float unit(U q) { return (float(q)-32347.f/256)*0.02089974470436573f; }
DEV double residual(U q,float scale,float x) { return double(unit(q)*scale)-x; }
DEV U tile_of(Work a,U group) { return group*8+a.step; }
DEV U position(Work a,U tile,U i) {
    U row=tile/(a.k/16)*16+i/16,col=tile%(a.k/16)*16+i%16;
    return row*a.k+col;
}
// step 0: seed residual; 1: selected residual with incrementally updated g;
// 2: unscaled codes for LS; 3: residual with fitted half scales.
KERNEL(fitq_product,128) {
    SHARED double x[128];
    U base=block*128,row=base/a.k,col=base%a.k;
    LANES(i,128) {
        U tile=row/16*(a.k/16)+(col+i)/16;
        U q=unpack(a.words+24*tile,(row&15)*16+i%16);
        x[i]=a.step==2?double(unit(q)):residual(q,a.scales[row],a.x[base+i]);
        a.v[base+i]=x[i];
    }
    SYNC();
    if(a.step!=1) LANES(i,128) {
        double z=0;
        #pragma unroll 4
        for(U j=0;j<128;j++) z+=x[j]*a.h[(col+j)*128+i];
        a.g[base+i]=z;
    }
}
KERNEL(fitq_stats,64) {
    LANES(i,64) {
        U r=block*64+i;
        double sum=0,num=0;
        #pragma unroll 4
        for(U c=0;c<a.k;c++) {
            U j=r*a.k+c;
            sum+=a.v[j]*a.g[j];
            if(a.step==2) num+=a.x[j]*a.g[j];
        }
        Stats& s=a.stats[r];
        if(a.step==0) s.before=sum;
        if(a.step==1) s.prior=sum;
        if(a.step==2) { s.den=sum; s.num=num; }
        if(a.step==3) s.loss=sum;
    }
}
// One workgroup per closed path. Keep the row memcmp shortcut: even an
// unchanged q can have nonzero d after subtracting and re-adding a large x.
KERNEL(fitq_delta,256) {
    SHARED double d[256],z[256],rows[16];
    SHARED U changed[256];
    U tile=tile_of(a,block/32),path=block%32;
    LANES(i,256) {
        U j=position(a,tile,i),old=unpack(a.words+tile*24,i);
        U q=unpack(a.beam+(tile*32+path)*24,i);
        float scale=a.scales[j/a.k];
        changed[i]=q!=old;
        d[i]=double(unit(q)*scale)-(residual(old,scale,a.x[j])+a.x[j]);
    }
    SYNC();
    LANES(i,256) {
        U j=position(a,tile,i);
        const double* h=a.h+(j%a.k)*128+a.step*16;
        double dot=0;
        #pragma unroll 4
        for(U c=0;c<16;c++) dot+=h[c]*d[(i&~15u)+c];
        z[i]=d[i]!=0?d[i]*(2*a.g[j]+dot):0;
    }
    SYNC();
    LANES(r,16) {
        U any=0;
        double sum=0;
        for(U c=0;c<16;c++) { any|=changed[r*16+c]; sum+=z[r*16+c]; }
        rows[r]=any?sum:0;
    }
    SYNC();
    LANES(i,1) {
        double score=0;
        for(U r=0;r<16;r++) score+=rows[r];
        a.scores[block]=score;
    }
}
KERNEL(fitq_update,256) {
    SHARED int choice;
    SHARED double delta[256];
    U tile=tile_of(a,block);
    LANES(i,1) {
        int pick=-1;
        double best=0;
        for(int p=0;p<32;p++) {
            double score=a.scores[block*32+p];
            if(score<best) { best=score; pick=p; }
        }
        choice=pick;
    }
    SYNC();
    if(choice<0) return;
    const U* winner=a.beam+(tile*32+choice)*24;
    LANES(i,256) {
        U j=position(a,tile,i),old=unpack(a.words+tile*24,i),q=unpack(winner,i);
        float s=a.scales[j/a.k];
        delta[i]=residual(q,s,a.x[j])-residual(old,s,a.x[j]);
    }
    SYNC();
    LANES(i,24) a.words[tile*24+i]=winner[i];
    LANES(i,2048) {
        U j=position(a,tile,0)-a.step*16+i/128*a.k+i%128;
        U col=(j%a.k&~127u)+a.step*16;
        double g=a.g[j];
        #pragma unroll 4
        for(U c=0;c<16;c++) g+=delta[i/128*16+c]*a.h[(col+c)*128+i%128];
        a.g[j]=g;
    }
}
#ifndef FITQ_EMULATE
#undef block

void check(hipError_t code,const char* op) {
    if(code!=hipSuccess) throw std::runtime_error(std::string(op)+": "+hipGetErrorString(code));
}
#define HIP(call) check((call),#call)
// One exclusive, reusable workspace per visible device. Never queue work
// behind a particular busy card when another has already finished.
struct Device {
    int id;
    hipStream_t stream=nullptr;
    void* memory=nullptr;
    size_t capacity=0;
    U* lut=nullptr;
    const U* cached=nullptr;
    bool busy=false;
    explicit Device(int ordinal):id(ordinal) {
        HIP(hipSetDevice(id));
        hipDeviceProp_t prop{};
        HIP(hipGetDeviceProperties(&prop,id));
        if(prop.warpSize!=64 || std::string(prop.gcnArchName).substr(0,6)!="gfx906")
            throw std::runtime_error("expected gfx906 Wave64");
        HIP(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    }
    ~Device() {
        (void)hipSetDevice(id);
        if(stream) (void)hipStreamDestroy(stream);
        if(memory) (void)hipFree(memory);
        if(lut) (void)hipFree(lut);
    }
    void reserve(size_t bytes,const std::vector<U>& products) {
        if(bytes>capacity) {
            if(memory) HIP(hipFree(memory));
            memory=nullptr; capacity=0;
            HIP(hipMalloc(&memory,bytes)); capacity=bytes;
        }
        if(!lut) HIP(hipMalloc(&lut,4*8*20*20*128*sizeof(U)));
        if(products.data()!=cached) {
            cached=nullptr;
            HIP(hipMemcpy(lut,products.data(),products.size()*sizeof(U),hipMemcpyHostToDevice));
            cached=products.data();
        }
    }
};
std::vector<std::unique_ptr<Device>> devices;
std::mutex mutex;
std::condition_variable available;
struct Lease {
    Device* d=nullptr;
    Lease() {
        std::unique_lock<std::mutex> lock(mutex);
        if(devices.empty()) throw std::runtime_error("FITQ GPU not initialized");
        available.wait(lock,[&]{
            for(auto& device:devices) if(!device->busy) {
                d=device.get(); d->busy=true; return true;
            }
            return false;
        });
    }
    ~Lease() {
        if(d) {
            (void)hipStreamSynchronize(d->stream);
            std::lock_guard<std::mutex> lock(mutex);
            d->busy=false; available.notify_one();
        }
    }
};
#endif
} // namespace

#ifndef FITQ_EMULATE
void initialize(int limit) {
    int count=0;
    HIP(hipGetDeviceCount(&count));
    if(!count || !devices.empty() || limit<1) throw std::runtime_error("no HIP devices or invalid initialization");
    for(int i=0;i<std::min(count,limit);i++) devices.emplace_back(std::make_unique<Device>(i));
    std::fprintf(stderr,"FITQ GPU: %zu visible gfx906 worker(s)\n",devices.size());
}
#endif

void run(const Request& r) {
    const U n=r.rows,k=r.cols,size=n*k,tiles=size/256;
#ifdef FITQ_EMULATE
    std::vector<U> beam(r.h?tiles*32*24:0);
    for(U t=0;t<tiles;t++) emulate_tile(r.targets+t*64,r.products.data(),r.streams+t*24,r.h?beam.data()+t*32*24:nullptr);
    if(!r.h) return;
    r.seed();
    std::vector<double> v(size),g(size),scores(tiles*4);
    Work work{r.streams,beam.data(),r.x,r.scales,r.h,v.data(),g.data(),scores.data(),r.stats,k,0};
#define LAUNCH(name,blocks,threads) for(U b=0;b<(blocks);b++) name(b,work)
#else
    Lease lease;
    Device& device=*lease.d;
    HIP(hipSetDevice(device.id));
    hipStream_t stream=device.stream;
    // All lengths are multiples of 64 bytes for H128 inputs. Reuse targets
    // and links after traceback for the larger VJH1 scratch planes.
    size_t search=tiles*(64*sizeof(Target)+2049*sizeof(U));
    size_t weighted=size*(sizeof(float)+2*sizeof(double))+n*(sizeof(float)+sizeof(Stats))
                   +sizeof(double)*(128*k+4*tiles);
    device.reserve(tiles*24*sizeof(U)*(r.h?33:1)+std::max(search,r.h?weighted:size_t(0)),r.products);
    U* words=static_cast<U*>(device.memory);
    U* beam=r.h?words+tiles*24:nullptr;
    U* scratch=words+tiles*24*(r.h?33:1);
    Target* targets=reinterpret_cast<Target*>(scratch);
    U* history=reinterpret_cast<U*>(targets+tiles*64);
    U* winners=history+tiles*2048;
    auto upload=[&](void* dst,const void* src,size_t bytes) {
        HIP(hipMemcpyAsync(dst,src,bytes,hipMemcpyHostToDevice,stream));
    };
    auto download=[&](void* dst,const void* src,size_t bytes) {
        HIP(hipMemcpyAsync(dst,src,bytes,hipMemcpyDeviceToHost,stream));
        HIP(hipStreamSynchronize(stream));
    };
    upload(targets,r.targets,tiles*64*sizeof(Target));
    fitq_search<<<tiles,64,0,stream>>>(targets,device.lut,history,winners);
    HIP(hipGetLastError());
    fitq_trace<<<tiles,128,0,stream>>>(targets,history,winners,words,beam);
    HIP(hipGetLastError());
    download(r.streams,words,tiles*24*sizeof(U));
    if(!r.h) return;
    r.seed();
    float* x=reinterpret_cast<float*>(scratch);
    float* scales=x+size;
    double* h=reinterpret_cast<double*>(scales+n);
    double* v=h+k*128;
    double* g=v+size;
    double* scores=g+size;
    Stats* stats=reinterpret_cast<Stats*>(scores+4*tiles);
    upload(x,r.x,size*sizeof(float));
    upload(scales,r.scales,n*sizeof(float));
    upload(h,r.h,k*128*sizeof(double));
    Work work{words,beam,x,scales,h,v,g,scores,stats,k,0};
#define LAUNCH(name,blocks,threads) do { name<<<blocks,threads,0,stream>>>(work); HIP(hipGetLastError()); } while(0)
#endif
    auto product=[&](U mode){
        work.step=mode;
        LAUNCH(fitq_product,size/128,128);
        LAUNCH(fitq_stats,n/64,64);
    };
    product(0);
    for(U i=0;i<8;i++) {
        work.step=i;
        LAUNCH(fitq_delta,tiles*4,256);
        LAUNCH(fitq_update,tiles/8,256);
    }
    product(1);
    product(2);
#ifndef FITQ_EMULATE
    download(r.stats,stats,n*sizeof(Stats));
#endif
    r.refit();
#ifndef FITQ_EMULATE
    upload(scales,r.scales,n*sizeof(float));
#endif
    product(3);
#ifndef FITQ_EMULATE
    download(r.stats,stats,n*sizeof(Stats));
    download(r.streams,words,tiles*24*sizeof(U));
#endif
}
} // namespace fitq_t3::gpu

#ifndef FITQ_EMULATE
void fitq_t3::init_gpu(int max_devices) { gpu::initialize(max_devices); }
#endif
