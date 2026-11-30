// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/ornith_capture.hpp"
#include "core/quant_unpackers.hpp"
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace fs=std::filesystem;
namespace q=vegajet::quant;
using namespace universal::ornith;
static void check(bool ok) { if(!ok) throw std::runtime_error("Ornith packed adapter assertion"); }
static void sparse(const fs::path& path,uint64_t size) {
    std::ofstream out(path,std::ios::binary); out.seekp(size-1); out.put(0); check(bool(out));
}
static void write(const fs::path& p,const std::vector<uint8_t>& b) {
    std::fstream f(p,std::ios::binary|std::ios::in|std::ios::out);
    f.write(reinterpret_cast<const char*>(b.data()),b.size()); check(bool(f));
}
static void f32(uint8_t* dst,float value) {
    uint32_t u; std::memcpy(&u,&value,4);
    for(int i=0;i<4;++i) dst[i]=u>>(8*i);
}
int main(int argc,char** argv) {
    if(argc!=2) return 2;
    fs::path root=argv[1]; fs::create_directories(root/"weights");
    try {
        Capture c; c.directory=root; c.manifest={{"D","3072"},{"local_ff","32"}};
        auto path=root/"weights/l0_gu_iq2s.bin"; sparse(path,256ULL*32*1968);
        std::vector<uint8_t> merged(32*1968);
        std::array<std::vector<float>,2> expected;
        for(unsigned up=0;up<2;++up) {
            expected[up].resize(32*3072);
            for(unsigned r=0;r<32;++r) {
                std::vector<uint8_t> disk(12*82);
                for(unsigned sb=0;sb<12;++sb) {
                    auto* b=disk.data()+sb*82;
                    auto hd=q::f32_to_fp16(float(1+r+up)/2048);
                    b[0]=hd; b[1]=hd>>8;
                    for(unsigned block=0;block<8;++block) {
                        uint8_t high=0;
                        for(unsigned j=0;j<4;++j) {
                            // Exhaust all grid indices, high selector bits and
                            // sign positions, including last row/block/plane.
                            unsigned index=(r*384+sb*32+block*4+j+up*191)%1024;
                            b[2+block*4+j]=index;
                            high|=(index>>8)<<(2*j);
                            b[34+block*4+j]=uint8_t(r*17+sb*31+block*7+j*67+up*53);
                        }
                        b[66+block]=high;
                        b[74+block]=uint8_t(r*11+block*29+sb+up*91);
                    }
                }
                check(q::unpack_quantized(q::DiskQuantType::IQ2_S,disk.data(),disk.size(),expected[up].data()+r*3072,3072,3072));
                // Independent forward writer layout, versus adapter inversion.
                auto* dst=merged.data()+r*1968;
                for(unsigned sb=0;sb<12;++sb) {
                    auto* b=disk.data()+sb*82;
                    dst[1920+sb*4+up*2]=b[0]; dst[1921+sb*4+up*2]=b[1];
                    for(unsigned block=0;block<8;++block) {
                        unsigned ib=sb*8+block;
                        for(unsigned j=0;j<4;++j) {
                            dst[ib*16+up*8+j*2]=b[2+block*4+j];
                            dst[ib*16+up*8+j*2+1]=b[34+block*4+j];
                        }
                        dst[1536+ib*4+up*2]=b[66+block];
                        dst[1537+ib*4+up*2]=b[74+block];
                    }
                }
            }
        }
        write(path,merged);
        for(unsigned up=0;up<2;++up) check(iq2_weight(c,0,up).f32==expected[up]);
        c.manifest["D"]="32";
        for(unsigned ff:{32u,512u}) {
            unsigned ws=ff==512?768:256, ss=ff==512?16:256;
            c.manifest["local_ff"]=std::to_string(ff);
            c.manifest["dn_d8_w_stride"]=std::to_string(ws);
            c.manifest["dn_d8_s_stride"]=std::to_string(ss);
            auto wp=root/"weights/l0_dn_d8_w.bin", sp=root/"weights/l0_dn_d8_s.bin";
            sparse(wp,256ULL*32*ws); sparse(sp,256ULL*32*ss);
            std::vector<uint8_t> w(32*ws), s(32*ss);
            std::vector<float> want(32*ff);
            constexpr float mag[]={4,12,20,28,36,44,52,62};
            for(unsigned row=0;row<32;++row) {
                for(unsigned b=0;b<ff/32;++b) {
                    for(unsigned j=0;j<32;++j) {
                        unsigned code=(j+row+b)%16;
                        auto off=row*ws+b*16+j%16;
                        w[off]|=uint8_t(code<<(4*(j/16)));
                        float scale;
                        if(ff==32) scale=float(row+1)/1024;
                        else scale=float(row+1)/2048*(0.5f+b%8)*0.5f;
                        want[row*ff+b*32+j]=mag[code&7]*(code&8?-1:1)*scale;
                    }
                }
                if(ff==32) f32(s.data()+row*ss,float(row+1)/1024);
                else for(unsigned sb=0;sb<2;++sb) {
                    auto* p=s.data()+row*ss+sb*8;
                    p[0]=0x10; p[1]=0x32; p[2]=0x54; p[3]=0x76;
                    f32(p+4,float(row+1)/2048);
                }
            }
            write(wp,w); write(sp,s); check(dot8_weight(c,0).f32==want);
        }
        fs::remove_all(root);
        std::cout<<"PASS Ornith planes: IQ2 all 1024 grids/two planes; DOT8 all 16 lookup codes, sub32 and superblock scales\n";
        return 0;
    } catch(const std::exception& e) { fs::remove_all(root); std::cerr<<e.what()<<'\n'; return 1; }
}
