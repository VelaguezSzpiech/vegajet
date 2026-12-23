// SPDX-License-Identifier: AGPL-3.0-only
// W9 Hessian trellis encoder; parallelism is across pack jobs.
#include "fitq_t3.hpp"
#ifdef VJ_FITQ_GPU
#include "fitq_gpu.hpp"
#endif
#include "core/vjpack_manifest.hpp"
#include <stdexcept>
#if defined(__x86_64__)
// C++17 / AVX2 / F16C / OpenMP. FITQ 1.0 §5.1 packed parts, not a model container.
// Decoder constants and arithmetic: Morrowmake FORMAT.md §§6-7 (see test/).
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "FITQ parts must be little endian"
#endif
namespace syav {
using namespace std;
using U=uint32_t;
using H=uint16_t;
using Vec=vector<float>;
constexpr U K[]={0x229C08B7u,0x1721C301u,0x1CBE79B1u,0xEF93FDEDu};
constexpr float centre=32347.f/256;
inline U mix(U p) { return p+(p&0x87878787u)*17u; }
inline float weight(int q,float unit,H scale) { return ((q-centre)*unit)*_cvtsh_ss(scale); }
inline float default_unit(int b) {
    switch(b) {
        case 8:return 0.01878814958035946f;
        case 10:return 0.020539404824376106f;
        case 12:return 0.02089974470436573f;
        default:throw invalid_argument("invalid kS");
    }
}
inline int width(const string& code) {
    if(code=="t2") return 8;
    if(code=="t2p5" || code=="t2.5") return 10;
    if(code=="t3") return 12;
    throw invalid_argument("expected t2, t2p5 or t3");
}
// Returns bytes in unsigned order, not the kernel's xor-128 signed dot convention.
inline void unpack(const U* w,int b,uint8_t* q,int n=256) {
    if(n<=0 || n>256 || n%32 || (b!=8 && b!=10 && b!=12)) throw invalid_argument("ring");
    int bits=b*n/4,words=(bits+31)/32;
    U wrap=w[words-1];
    if(bits%32) {
        if(wrap&65535u) throw invalid_argument("nonzero ring pad");
        wrap=(w[words-2]<<16)|(wrap>>16);
    }
    for(int t=0;t<n/4;t++) {
        int e=(t+1)*b,j=(e-1)/32;
        uint64_t pair=(uint64_t(j?w[j-1]:wrap)<<32)|w[j];
        U s=U(pair>>((-e)&31)),r=mix(s*K[t&3]);
        memcpy(q+4*t,&r,4);
    }
}
inline void check_shape(int n,int k) {
    if(n<=0 || k<=0 || n%128 || k%128 || int64_t(n)*k>INT32_MAX)
        throw invalid_argument("expected positive H128 multiples, <= INT32_MAX weights");
}
struct Packed {
    int n,k,b;
    float unit;
    vector<U> in,out,streams;
    vector<H> scales;
    Packed(int rows,int cols,int bits):n(rows),k(cols),b(bits),unit(default_unit(bits)) {
        check_shape(n,k);
        in.resize(k/32); out.resize(n/32); scales.resize(n); streams.resize(size_t(n)*k/256*(2*b));
    }
    void check() const {
        check_shape(n,k); default_unit(b);
        if(in.size()!=size_t(k/32) || out.size()!=size_t(n/32) || scales.size()!=size_t(n) ||
           streams.size()!=size_t(n)*k/256*(2*b) || !(unit>0 && isfinite(unit))) throw invalid_argument("parts");
        for(auto h:scales) if(!(h&32767) || (h&32767)>=31744) throw invalid_argument("bad row scale");
    }
};
inline void signs(vector<U>& s,U seed) { mt19937 gen(seed); for(U &v:s) v=gen(); }
inline float sign(const vector<U>& s,int i) { return (s[i/32]>>(i%32))&1 ? -1.f : 1.f; }
// Work on independent 128x128 blocks; both normalized H128 factors give 1/128.
// Use double butterflies for the §7.4 inverse, rounding just the output to float.
template<class T,bool inverse,class Scalar> void rotate(vector<Scalar>& x,const Packed& p) {
    if(x.size()!=size_t(p.n)*p.k) throw invalid_argument("matrix length");
    for(int i=0;i<p.n;i+=128) for(int j=0;j<p.k;j+=128) {
        alignas(64) T a[128][128];
        float ci[128];
        for(int c=0;c<128;c++) ci[c]=sign(p.in,j+c);
        for(int r=0;r<128;r++) {
            auto *row=x.data()+(i+r)*p.k+j;
            float so=sign(p.out,i+r);
            for(int c=0;c<128;c++) a[r][c]=inverse?row[c]:row[c]*so*ci[c];
            for(int h=1;h<128;h*=2) for(int l=0;l<128;l+=2*h) for(int c=l;c<l+h;c++) {
                T u=a[r][c],v=a[r][c+h]; a[r][c]=u+v; a[r][c+h]=u-v;
            }
        }
        for(int h=1;h<128;h*=2) for(int l=0;l<128;l+=2*h) for(int r=l;r<l+h;r++)
            for(int c=0;c<128;c++) {
                T u=a[r][c],v=a[r+h][c]; a[r][c]=u+v; a[r+h][c]=u-v;
            }
        for(int r=0;r<128;r++) {
            auto *row=x.data()+(i+r)*p.k+j;
            float so=sign(p.out,i+r);
            for(int c=0;c<128;c++) row[c]=a[r][c]*(1.f/128)*(inverse?so*ci[c]:1.f);
        }
    }
}
// Candidate pruning: for child state (s<<b)|d, r1 = base + d*K. q0,q1 only
// depend on base bits b..14 (bit 15 adds 128*18 to q1, zero mod 256).
// Cache nearest low pairs to bin centres. Score *all four* bytes at runtime.
template<int B> struct Lists {
    static constexpr int count=B==8?64:128, offsets=1<<(15-B);
    const int bins;
    struct alignas(64) List { U prod[count]; H digit[count]; };
    vector<List> lists;
    explicit Lists(int cells=B==8?6:B==10?10:16):bins(cells),lists(4*offsets*bins*bins) {
        for(int i=0;i<4*offsets*bins*bins;i++) {
            // Place all parent offsets for one target next to each other.
            int cell=i/offsets;
            int x=((cell%bins)*256+128)/bins, y=(((cell/bins)%bins)*256+128)/bins;
            int key=cell/(bins*bins)*offsets+i%offsets;
            U base=(key%offsets)<<B, k=K[key/offsets];
            U rank[1<<B];
            for(U d=0;d<(1u<<B);d++) {
                U q=mix(base+d*k);
                int dx=int(q&255)-x,dy=int(q>>8&255)-y;
                rank[d]=(U(dx*dx+dy*dy)<<B)|d;
            }
            nth_element(rank,rank+count,rank+(1<<B));
            // Fixed bucket assignment, independent of nth_element's partition order.
            for(int j=0;j<count;j++) rank[j]&=(1<<B)-1;
            sort(rank,rank+count);
            for(int j=0;j<count;j++) { lists[i].prod[j]=rank[j]*k; lists[i].digit[j]=rank[j]; }
        }
    }
    int bin(int x) const { return (clamp(x,0,255)*bins)>>8; }
    const List& get(U base,int cell) const {
        return lists[cell+((base>>B)&(offsets-1))];
    }
};
using V=__m256i;
inline V splat(U x) { return _mm256_set1_epi32(int(x)); }
inline V vmix(V p) {
    V a=_mm256_and_si256(p,splat(0x87878787u));
    return _mm256_add_epi32(p,_mm256_add_epi32(a,_mm256_slli_epi32(a,4)));
}
struct Target {
    U even,odd;
    int cell;
    V dist(V q) const {
        V lo=_mm256_sub_epi16(_mm256_and_si256(q,splat(0xff00ff)),splat(even));
        V hi=_mm256_sub_epi16(_mm256_srli_epi16(q,8),splat(odd));
        return _mm256_add_epi32(_mm256_madd_epi16(lo,lo),_mm256_madd_epi16(hi,hi));
    }
};
template<int B> int prepare(const float* x,int stride,const float* inv,const Lists<B>& lut,Target* targets) {
    constexpr int wrap=31/B;
    // The final digit must also repair the high bytes near the start. Close
    // the ring on a central target (few unlikely bytes), preserving phase.
    int cut=0; float best_cut=INFINITY;
    for(int r=0;r<16;r++) {
        float cost=0;
        for(int j=-4;j<4*wrap;j++) {
            if(j>=0 && j%4 < ((j/4+1)*B)/8) continue;
            int row=(r+(j<0?15:0))&15;
            float v=x[row*stride+(j<0?16+j:j)]*inv[row]; cost+=v*v;
        }
        if(cost<best_cut) { cut=4*r; best_cut=cost; }
    }
    for(int t=0;t<64;t++) {
        int v[4];
        for(int j=0;j<4;j++) {
            float q=x[(t/4)*stride+(t%4)*4+j]*inv[t/4]+centre;
            v[j]=_mm_cvtss_si32(_mm_set_ss(clamp(q,-512.f,767.f)));
        }
        targets[(t+64-cut)&63]={U(H(v[0]))|(U(v[2])<<16),U(H(v[1]))|(U(v[3])<<16),
                    (lut.bin(v[0])+lut.bins*(lut.bin(v[1])+lut.bins*(t&3)))*Lists<B>::offsets};
    }
    return cut;
}
// Bucket beam: one survivor per candidate-index residue, independently over
// all parents. Keep the first digits for exact circular rescoring at t=63.
template<int B,int Beam> void tile(const float* x,int stride,const float* inv,const Lists<B>& lut,U* dst,U* finalists) {
    constexpr int C=Lists<B>::count, wrap=(31/B), W=2*B;
    static_assert(Beam%8==0 && C%Beam==0 && Beam<=64);
    struct Node { U state,score,head,pre; } a[Beam]={},next[Beam];
    H digits[64][Beam]; uint8_t parents[64][Beam];
    Target targets[64];
    int cut=prepare<B>(x,stride,inv,lut,targets);
    U max_score=0;
    for(int t=0;t<64;t++) {
        int ph=t&3;
        alignas(32) U scores[Beam],id[Beam];
        // t3/32: each bucket sees 32 parents x 4 candidates, in that order.
        // Minimize (score, ordinal) with a single unsigned min, preserving
        // first-on-tie. Keep the four independent minima in registers.
        // Targets are clamped to [-512,767]; reserve one step of headroom
        // and use the full-width path for the circular seam or large scores.
        if(B==12 && Beam==32 && t!=63 && max_score < (UINT32_MAX>>7)-4*767*767) {
            V keys[4]={splat(~0u),splat(~0u),splat(~0u),splat(~0u)};
            for(int p=0;p<(t?Beam:1);p++) {
                U base=(a[p].state<<B)*K[ph];
                const auto& list=lut.get(base,targets[t].cell);
                for(int j=0;j<C;j+=32) {
                    V bias=splat((a[p].score<<7)+p*4+j/32);
                    for(int i=0;i<4;i++) {
                        V prod=_mm256_add_epi32(splat(base),_mm256_load_si256((const V*)(list.prod+j+i*8)));
                        V dist=targets[t].dist(vmix(prod));
                        keys[i]=_mm256_min_epu32(keys[i],_mm256_add_epi32(bias,_mm256_slli_epi32(dist,7)));
                    }
                }
            }
            for(int i=0;i<4;i++) {
                _mm256_store_si256((V*)(scores+i*8),_mm256_srli_epi32(keys[i],7));
                V index=_mm256_slli_epi32(_mm256_and_si256(keys[i],splat(127)),5);
                _mm256_store_si256((V*)(id+i*8),_mm256_add_epi32(index,splat(i*8)));
            }
        } else {
            V best[Beam/8],ids[Beam/8];
            for(int i=0;i<Beam/8;i++) { best[i]=splat(INT32_MAX); ids[i]=splat(0); }
            for(int p=0;p<(t?Beam:1);p++) {
                U base=(a[p].state<<B)*K[ph];
                const auto& list=lut.get(base,targets[t].cell);
                for(int j=0;j<C;j+=8) {
                    int bucket=(j%Beam)/8;
                    V prod=_mm256_add_epi32(splat(base),_mm256_load_si256((const V*)(list.prod+j)));
                    V score=_mm256_add_epi32(splat(a[p].score),targets[t].dist(vmix(prod)));
                    if(t==63) {
                        // Recover the low bits of the final state via the odd inverse K[3].
                        constexpr U invK=[](){U z=1;for(int u=0;u<5;u++)z*=2-K[3]*z;return z;}();
                        V s=_mm256_mullo_epi32(prod,splat(invK));
                        score=_mm256_sub_epi32(score,splat(a[p].pre));
                        for(int u=0;u<wrap;u++) {
                            U d=(a[p].head>>((wrap-u-1)*B))&((1<<B)-1);
                            s=_mm256_or_si256(_mm256_slli_epi32(s,B),splat(d));
                            score=_mm256_add_epi32(score,targets[u].dist(vmix(_mm256_mullo_epi32(s,splat(K[u])))));
                        }
                    }
                    V mask=_mm256_cmpgt_epi32(best[bucket],score);
                    ids[bucket]=_mm256_blendv_epi8(ids[bucket],splat(p*C+j),mask);
                    best[bucket]=_mm256_min_epi32(best[bucket],score);
                }
            }
            for(int i=0;i<Beam/8;i++) {
                _mm256_store_si256((V*)(scores+i*8),best[i]); _mm256_store_si256((V*)(id+i*8),ids[i]);
            }
        }
        max_score=0;
        for(int i=0;i<Beam;i++) {
            max_score=max(max_score,scores[i]);
            int p=id[i]/C,j=id[i]%C+i%8;
            U base=(a[p].state<<B)*K[ph];
            U d=lut.get(base,targets[t].cell).digit[j];
            digits[t][i]=d; parents[t][i]=p;
            U s=(a[p].state<<B)|d;
            next[i]={s,scores[i],t<wrap?s:a[p].head,t<wrap?scores[i]:a[p].pre};
        }
        memcpy(a,next,sizeof a);
    }
    int p=0; for(int i=1;i<Beam;i++) if(a[i].score<a[p].score) p=i;
    // Serialize all surviving paths for Hessian reranking, not the linear
    // (open-seam) trellis outputs. The W4 winner seeds coordinate descent.
    int winner=p;
    for(int i=0;i<(finalists?Beam:1);i++) {
        p=finalists?i:winner;
        U* w=finalists?finalists+i*W:dst;
        fill_n(w,W,0u);
        for(int t=63;t>=0;t--) {
            int e=(((t+cut)&63)+1)*B,j=(e-1)/32,shift=(-e)&31;
            U d=digits[t][p]; w[j]|=d<<shift;
            if(shift+B>32) w[j-1]|=d>>(32-shift);
            p=parents[t][p];
        }
    }
    if(finalists) copy_n(finalists+winner*W,W,dst);
}
template<int B> const Lists<B>& tables() { static const Lists<B> lut; return lut; }
template<int B,int Beam> const Lists<B>& shortlist(const Packed& p,bool weighted) {
    // DS41 routed down projection: refine the shortlist grid, not the beam
    // or the serialized codes. Never change the weighted proposal set.
    if(B==12 && Beam==32 && !weighted && p.n==5120 && p.k==2304) {
        static const Lists<B> down(20);
        return down;
    }
    return tables<B>();
}
template<int B,int Beam> void search(Packed& p,const Vec& x,const Vec& inv, U* finalists=nullptr) {
    const auto& lut=shortlist<B,Beam>(p,finalists!=nullptr);
    for(int i=0;i<p.n*p.k/256;i++) {
        int r=i/(p.k/16)*16,c=i%(p.k/16)*16;
        tile<B,Beam>(x.data()+r*p.k+c,p.k,inv.data()+r,lut,p.streams.data()+i*2*B,
                     finalists?finalists+size_t(i)*Beam*2*B:nullptr);
    }
}
#ifndef FITQ_BEAM
#define FITQ_BEAM 32
#endif
struct Proposals { Vec target; vector<U> words; };
Vec normalize(Vec& x,const Packed& p) {
    const int n=p.n,k=p.k;
    rotate<float,false>(x,p);
    Vec inv(n);
    for(int r=0;r<n;r++) {
        double ss=0;
        for(int c=0;c<k;c++) { double v=x[r*k+c]; ss+=v*v; }
        float rms=sqrt(ss/k);
        if(!isfinite(rms) || rms>65504) throw invalid_argument("row RMS not representable");
        inv[r]=1.f/(max(rms,0x1p-24f)*p.unit);
    }
    return inv;
}
void fit_seed(Packed& p,const Vec& x) {
    const int n=p.n,k=p.k,b=p.b;
    // Least squares on the actually serialized circular path, then FP16 RNE.
    for(int r=0;r<n;r+=16) {
        double dot[16]={},ss[16]={};
        for(int c=0;c<k;c+=16) {
            uint8_t q[256]; unpack(p.streams.data()+((r/16)*(k/16)+c/16)*2*b,b,q);
            for(int i=0;i<256;i++) {
                double f=(q[i]-centre)*p.unit;
                dot[i/16]+=f*x[(r+i/16)*k+c+i%16]; ss[i/16]+=f*f;
            }
        }
        for(int i=0;i<16;i++) p.scales[r+i]=_cvtss_sh(clamp(float(dot[i]/ss[i]),0x1p-24f,65504.f),0);
    }
}
Packed encode(Vec x,int n,int k,int b,U in_seed,U out_seed,Proposals* proposals=nullptr) {
    if(proposals && (b!=12 || FITQ_BEAM!=32)) throw invalid_argument("weighted search requires t3/32");
    Packed p(n,k,b); signs(p.in,in_seed); signs(p.out,out_seed);
    Vec inv=normalize(x,p);
    if(b==8) search<8,FITQ_BEAM>(p,x,inv);
    if(b==10) search<10,FITQ_BEAM>(p,x,inv);
    if(proposals) proposals->words.resize(p.streams.size()*32);
    if(b==12) search<12,FITQ_BEAM>(p,x,inv,proposals?proposals->words.data():nullptr);
    fit_seed(p,x);
    if(proposals) proposals->target=move(x);
    p.check(); return p;
}
Vec decode(const Packed& p) {
    p.check(); Vec y(p.n*p.k);
    for(int i=0;i<p.n*p.k/256;i++) {
        uint8_t q[256]; unpack(p.streams.data()+i*2*p.b,p.b,q);
        int r=i/(p.k/16)*16,c=i%(p.k/16)*16;
        for(int j=0;j<256;j++) y[(r+j/16)*p.k+c+j%16]=weight(q[j],p.unit,p.scales[r+j/16]);
    }
    rotate<double,true>(y,p); return y;
}
using Dense=vector<double>;
// H' is dense in general: a 16-col VJH1 block does NOT remain 16-col.
// Record only exact leading/trailing zeros for the banded synthetic cases.
struct Metric {
    int k;
    Dense a;
    vector<int> lo,hi;
    Metric(Dense h,const Packed& p,double sigma,double global_mean=0):k(p.k),a(move(h)),lo(k),hi(k) {
        if(a.size()!=size_t(k)*k || (sigma!=.01 && sigma!=.25)) throw invalid_argument("metric geometry or sigma");
        double tr=0;
        for(int i=0;i<k;i++) {
            double d=a[size_t(i)*k+i]; tr+=d;
            if(!isfinite(d) || d<0) throw invalid_argument("invalid H diagonal");
            for(int j=0;j<i;j++) {
                double& u=a[size_t(i)*k+j]; double& v=a[size_t(j)*k+i];
                if(!isfinite(u+v) || abs(u-v)>1e-6*max({1e-12,abs(u),abs(v)}))
                    throw invalid_argument("invalid H symmetry");
                u=v=(u+v)*.5;
            }
        }
        if(!(tr>0 && isfinite(tr))) throw invalid_argument("invalid H trace");
        Packed axes(k,k,12); axes.in=axes.out=p.in;
        rotate<double,false>(a,axes);
        for(int i=0;i<k;i++) {
            double* row=a.data()+size_t(i)*k;
            row[i]+=sigma*(global_mean ? global_mean : tr/k);  // R I R^T = I
            if(!(row[i]>0)) throw invalid_argument("nonpositive rotated diagonal");
            int l=0,r=k;
            while(row[l]==0) l++;
            while(row[r-1]==0) r--;
            lo[i]=l&~3; hi[i]=(r+3)&~3;
        }
    }
    // g += v H'[i,:]. Also used to update all cross-tile terms immediately.
    void add(double* g,int i,double v) const {
        const double* row=a.data()+size_t(i)*k;
        for(int j=lo[i];j<hi[i];j++) g[j]+=v*row[j];
    }
    void product(const Dense& x,Dense& y) const {
        fill(y.begin(),y.end(),0.);
        for(int i=0;i<k;i++) for(int r=0;r<16;r++) add(y.data()+r*k,i,x[r*k+i]);
    }
    // Exact change for a single row of a 16x16 tile: 2 d g^T + d H'bb d^T,
    // where g = current residual times the FULL rotated H'.
    double delta(const double* d,const double* g,int c) const {
        double sum=0;
        for(int i=0;i<16;i++) if(d[i]!=0) {
            const double* row=a.data()+size_t(c+i)*k+c;
            double z=0;
            for(int j=0;j<16;j++) z+=row[j]*d[j];
            sum+=d[i]*(2*g[i]+z);
        }
        return sum;
    }
};
struct Loss { double before=0,selected=0,refit=0; int changed=0; };
inline double inner(const double* x,const double* y,int n) {
    double s=0;
    for(int j=0;j<n;j++) s+=x[j]*y[j];
    return s;
}
// One left-to-right conditional sweep per 16 rows. The incoming packed state
// is the W4 seed. Each choice includes leaving that tile alone. Only full,
// closed, serialized beam paths compete; no surrogate seam or independent rows.
Loss rerank(Packed& p,const Proposals& beam,const Metric& h) {
    p.check(); int k=p.k;
    if(p.b!=12 || h.k!=k || beam.target.size()!=size_t(p.n)*k || beam.words.size()!=32*p.streams.size())
        throw invalid_argument("weighted proposal geometry");
    vector<Loss> logs(p.n/16);
    for(int base=0;base<p.n;base+=16) {
        Loss& log=logs[base/16];
        const float* x=beam.target.data()+base*k;
        Dense e(16*k),g(16*k),f(16*k);
        float scales[16];
        for(int r=0;r<16;r++) scales[r]=_cvtsh_ss(p.scales[base+r]);
        U* w=p.streams.data()+base/16*(k/16)*24;
        for(int c=0;c<k;c+=16) {
            uint8_t q[256]; unpack(w+c/16*24,12,q);
            for(int i=0;i<256;i++) {
                int r=i/16,j=r*k+c+i%16;
                f[j]=(q[i]-centre)*p.unit;
                e[j]=double(float(f[j]*scales[r]))-x[j];
            }
        }
        h.product(e,g); log.before=inner(e.data(),g.data(),16*k);
        for(int c=0;c<k;c+=16) {
            U* tile=w+c/16*24;
            const U* list=beam.words.data()+32*(tile-p.streams.data());
            uint8_t old[256],q[256],winner[256]; unpack(tile,12,old);
            double best=0; int choice=-1;
            for(int t=0;t<32;t++) {
                unpack(list+t*24,12,q);
                double score=0;
                for(int r=0;r<16;r++) {
                    if(!memcmp(old+16*r,q+16*r,16)) continue;
                    double d[16];
                    for(int i=0;i<16;i++) {
                        int j=r*k+c+i;
                        d[i]=double(weight(q[16*r+i],p.unit,p.scales[base+r]))-(e[j]+x[j]);
                    }
                    score+=h.delta(d,g.data()+r*k+c,c);
                }
                if(score<best) { best=score; choice=t; memcpy(winner,q,256); }
            }
            if(choice<0) continue;
            log.changed++;
            copy_n(list+choice*24,24,tile);
            for(int i=0;i<256;i++) if(winner[i]!=old[i]) {
                int r=i/16,j=r*k+c+i%16;
                f[j]=(winner[i]-centre)*p.unit;
                double updated=double(float(f[j]*scales[r]))-x[j];
                h.add(g.data()+r*k,c+i%16,updated-e[j]); e[j]=updated;
            }
        }
        double prior[16];
        for(int r=0;r<16;r++) {
            prior[r]=inner(e.data()+r*k,g.data()+r*k,k);
            log.selected+=prior[r];
        }
        // Weighted LS: s = <x,fH'>/<f,fH'>. Round positive s to FP16 RNE,
        // then rescore actual FP32 products; retain old scale if better.
        h.product(f,g);
        H fit[16];
        for(int r=0;r<16;r++) {
            int off=r*k; double num=0;
            for(int c=off;c<off+k;c++) num+=x[c]*g[c];
            double den=inner(f.data()+off,g.data()+off,k);
            fit[r]=_cvtss_sh(clamp(float(num/den),0x1p-24f,65504.f),0);
            if(!(den>0)) log.refit=NAN;
            for(int c=off;c<off+k;c++) e[c]=double(float(f[c]*_cvtsh_ss(fit[r])))-x[c];
        }
        h.product(e,g);
        for(int r=0;r<16;r++) {
            double loss=inner(e.data()+r*k,g.data()+r*k,k);
            if(loss<=prior[r]) p.scales[base+r]=fit[r];
            log.refit+=min(loss,prior[r]);
        }
    }
    Loss total;
    for(auto& l:logs) {
        if(!(isfinite(l.refit) && l.refit>=0 && l.refit<=l.selected*(1+1e-11) && l.selected<=l.before*(1+1e-11)))
            throw runtime_error("invalid Hessian or nonmonotone loss");
        total.before+=l.before; total.selected+=l.selected; total.refit+=l.refit; total.changed+=l.changed;
    }
    p.check(); return total;
}
// VJH1 is block diagonal in groups of 16. H128 cannot couple distinct
// 128-column groups. Accumulate the trace in ORIGINAL column order even
// when building compact blocks: damping uses the global mean, not a local one.
Dense metric_input(const Vec& factors,int k,bool compact) {
    int stride=compact?128:k;
    Dense h(size_t(k)*stride);
    size_t pos=0;
    for(int b=0;b<k;b+=16) {
        double l[16][16]{};
        for(int i=0;i<16;++i) {
            for(int j=0;j<=i;++j) l[i][j]=factors[pos++];
            if(!(l[i][i]>0)) throw invalid_argument("invalid VJH1 diagonal");
            for(int j=0;j<=i;++j)
                h[(b+i)*stride+b%stride+j]=h[(b+j)*stride+b%stride+i]=inner(l[i],l[j],j+1);
        }
    }
    return h;
}
#ifdef VJ_FITQ_GPU
Dense compact_metric(const Vec& factors,const Packed& p) {
    auto h=metric_input(factors,p.k,true);
    double tr=0;
    for(int i=0;i<p.k;i++) tr+=h[i*128+i%128];
    Packed axes(128,128,12);
    for(int b=0;b<p.k;b+=128) {
        copy_n(p.in.begin()+b/32,4,axes.in.begin());
        auto start=h.begin()+b*128;
        Metric m(Dense(start,start+128*128),axes,.01,tr/p.k);
        copy(m.a.begin(),m.a.end(),start);
    }
    return h;
}
// Keep the signed FWHT, cut, float -> int RNE, shortlist generation and both
// FP16 fits identical to the CPU. Only submit integer targets, never re-bin.
Packed accelerated(Vec x,int n,int k,const Vec* factors) {
    namespace mf=vegajet::vjpack::manifest;
    namespace gpu=fitq_t3::gpu;
    static_assert(FITQ_BEAM==32);
    Packed p(n,k,12);
    signs(p.in,mf::kFitqSeedIn); signs(p.out,mf::kFitqSeedOut);
    const auto inv=normalize(x,p);
    const auto& lut=shortlist<12,32>(p,factors!=nullptr);
    auto flatten=[](const Lists<12>& l) {
        vector<U> products;
        products.reserve(l.lists.size()*128);
        for(const auto& list:l.lists) products.insert(products.end(),list.prod,list.prod+128);
        return products;
    };
    const auto& products=[&]() -> const vector<U>& {
        if(lut.bins==20) { static const auto d=flatten(lut); return d; }
        static const auto normal=flatten(lut); return normal;
    }();
    vector<gpu::Target> targets(n*k/4);
    for(int i=0;i<n*k/256;i++) {
        int r=i/(k/16)*16,c=i%(k/16)*16;
        Target a[64];
        U cut=prepare(x.data()+r*k+c,k,inv.data()+r,lut,a);
        for(int t=0;t<64;t++) targets[64*i+t]={a[t].even,a[t].odd,U(a[t].cell),cut};
    }
    Dense h=factors?compact_metric(*factors,p):Dense{};
    Vec scales(n);
    vector<H> fit(n);
    vector<gpu::Stats> stats(n);
    gpu::run({n,k,targets.data(),products,p.streams.data(),x.data(),factors?h.data():nullptr,
              scales.data(),stats.data(),[&]{
        fit_seed(p,x); p.check();
        for(int i=0;i<n;i++) scales[i]=_cvtsh_ss(p.scales[i]);
    },[&]{
        for(int i=0;i<n;i++) {
            const auto& s=stats[i];
            if(!(s.den>0)) throw runtime_error("invalid Hessian");
            fit[i]=_cvtss_sh(clamp(float(s.num/s.den),0x1p-24f,65504.f),0);
            scales[i]=_cvtsh_ss(fit[i]);
        }
    }});
    // No rerank: release the device before doing host least squares.
    if(!factors) fit_seed(p,x);
    else for(int b=0;b<n;b+=16) {
        Loss l;
        for(int r=b;r<b+16;r++) {
            auto& s=stats[r];
            if(s.loss<=s.prior) p.scales[r]=fit[r];
            l.before+=s.before; l.selected+=s.prior; l.refit+=min(s.loss,s.prior);
        }
        if(!(isfinite(l.refit) && l.refit>=0 && l.refit<=l.selected*(1+1e-11) && l.selected<=l.before*(1+1e-11)))
            throw runtime_error("invalid Hessian or nonmonotone loss");
    }
    p.check(); return p;
}
#endif
} // namespace syav
#endif

void fitq_t3::encode(const std::vector<float>& src, int rows, int cols, const std::vector<float>* factors,
                     std::vector<uint8_t>& image, std::vector<float>* decoded, bool gpu) {
#ifndef VJ_FITQ_GPU
    if (gpu) throw std::runtime_error("build with VEGAJET_FITQ_GPU=ON");
#endif
#if defined(__x86_64__)
    namespace mf = vegajet::vjpack::manifest;
    if (rows <= 0 || cols <= 0 || rows > 5120 || cols > 5120 || rows % 128 || cols % 128 ||
        src.size() != size_t(rows)*cols || (factors && factors->size() != size_t(cols/16)*136))
        throw std::invalid_argument("invalid FITQ geometry");
    syav::Proposals beam;
    auto p =
#ifdef VJ_FITQ_GPU
        gpu ? syav::accelerated(src, rows, cols, factors) :
#endif
        syav::encode(src, rows, cols, 12, mf::kFitqSeedIn, mf::kFitqSeedOut, factors ? &beam : nullptr);
    if (factors && !gpu) {
        auto h = syav::metric_input(*factors, cols, false);
        syav::rerank(p, beam, syav::Metric(std::move(h), p, .01));
    }
    image.resize(mf::fitq_t3_bytes(rows, cols));
    const size_t codes = p.streams.size()*4;
    std::memcpy(image.data(), p.streams.data(), codes);
    std::memcpy(image.data()+codes, p.scales.data(), rows*2);
    if (decoded) *decoded = syav::decode(p);
#else
    throw std::runtime_error("FITQ encoding requires x86-64 AVX2/F16C");
#endif
}
