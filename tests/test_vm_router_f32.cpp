// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_router_f32.hpp"
#include "core/vm_interp.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
using namespace vegajet;
static void require(bool b, const char* s) { if (!b) throw std::runtime_error(s); }
static void run(quant::DiskQuantType t, const std::vector<uint8_t>& bytes, const std::vector<float>& expected) {
    auto image = vmrouter::build_image(t, bytes.data(), bytes.size(), 2, 32);
    require(image == expected, "decoded weights");
    require(vmrouter::image_bytes(t, 2, 32) == 256, "image size");
    std::vector<float> x(32, 0.0f); x[0] = 1.0f; x[1] = 0.5f;
    vminterp::Memory m;
    std::memcpy(m.add_region(0x1000, 256), image.data(), 256);
    std::memcpy(m.add_region(0x2000, 128), x.data(), 128);
    m.add_region(0x3000, 8);
    vm::VjVmOpDesc op{}; op.opcode=vm::GemvF32; op.rows=2; op.cols=32; op.ptr0=0x1000; op.ptr1=0x2000; op.ptr2=0x3000;
    std::string why; require(vminterp::run_op(m,op,&why), "GemvF32");
    for (unsigned r=0;r<2;++r) { float ref=0; for(unsigned c=0;c<32;++c) ref=std::fma(expected[r*32+c],x[c],ref); require(m.ptr<float>(0x3000,2)[r]==ref,"F32 reference"); }
}
static void flip() {
    std::vector<float> w(64,0), x(32,0); w[0]=1; w[32]=1; w[33]=0.5f; x[0]=1; x[1]=0.003f;
    auto p=quant::pack_f32_to_vj_q8(w.data(),2,32);
    vminterp::Memory m;
    std::memcpy(m.add_region(0x1000,64),p.qs.data(),64);
    std::memcpy(m.add_region(0x2000,4),p.ds.data(),4);
    std::memcpy(m.add_region(0x3000,128),x.data(),128);
    m.add_region(0x4000,32); m.add_region(0x5000,4); m.add_region(0x6000,8);
    vm::VjVmOpDesc q{}; q.opcode=vm::QuantizeF32; q.rows=1; q.cols=32; q.ptr0=0x3000; q.ptr1=0x4000; q.ptr2=0x5000;
    std::string why; require(vminterp::run_op(m,q,&why),"quantize activation");
    vm::VjVmOpDesc op{}; op.opcode=vm::GemvQ8Dp4a; op.rows=2; op.cols=32; op.ptr0=0x1000; op.ptr1=0x2000; op.ptr2=0x4000; op.ptr3=0x5000; op.ptr4=0x6000;
    require(vminterp::run_op(m,op,&why),"Q8 GEMV");
    const float* y=m.ptr<float>(0x6000,2); require(y[0]>=y[1],"Q8 selects expert 0 on tie");
    m.add_region(0x7000,256); std::memcpy(m.raw(0x7000,256),w.data(),256); m.add_region(0x8000,8);
    vm::VjVmOpDesc f{}; f.opcode=vm::GemvF32; f.rows=2; f.cols=32; f.ptr0=0x7000; f.ptr1=0x3000; f.ptr2=0x8000;
    require(vminterp::run_op(m,f,&why),"F32 GEMV"); const float* fy=m.ptr<float>(0x8000,2);
    require(fy[1]>fy[0] && fy[1]==std::fma(w[33],x[1],w[32]*x[0]),"F32 selects expert 1");
    std::printf("PASS near-tie top-1: Q8 expert 0, F32 expert 1 (Q8 logits %.9g %.9g)\n",double(y[0]),double(y[1]));
}
int main() {
    try {
        std::vector<float> w(64,0); w[0]=1; w[1]=0.5f; w[32]=0.5f; w[33]=1;
        std::vector<uint8_t> f(256); std::memcpy(f.data(),w.data(),f.size()); run(GgmlType::F32,f,w);
        std::vector<uint16_t> b(64); for(size_t i=0;i<64;++i) { uint32_t bits; std::memcpy(&bits,&w[i],4); b[i]=uint16_t(bits>>16); }
        std::vector<uint8_t> bb(128); std::memcpy(bb.data(),b.data(),bb.size()); run(GgmlType::BF16,bb,w);
        bool bad=false; try { vmrouter::build_image(GgmlType::F32,f.data(),f.size()-1,2,32); } catch(const std::invalid_argument&) { bad=true; } require(bad,"short input rejected");
        std::puts("PASS F32 and BF16 decoded router GemvF32");
        flip();
    } catch (const std::exception& e) { std::printf("FAIL %s\n",e.what()); return 1; }
}
