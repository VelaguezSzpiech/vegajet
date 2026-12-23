#include "core/vm_capture_io.hpp"
#include <cassert>
#include <cstring>
#include <sys/stat.h>
#include <unistd.h>
using namespace vegajet;
int main(int argc, char** argv) {
 assert(argc == 2);
 vmcapture::Config cfg; cfg.enabled=true; cfg.n_steps=1; cfg.boundaries.push_back({0,7,3,vm::ActMulQ8});
 vminterp::Memory mem; auto p=mem.add_region(0x1000,40); mem.add_region(0x2000,8);
 for(int i=0;i<40;++i) p[i]=i;
 vm::VjVmOpDesc op{}; op.opcode=vm::ActMulQ8; op.rows=1; op.cols=40; op.ptr2=0x1000; op.ptr3=0x2000;
 vmcapture::Capture disabled({}); assert(!vmcapture::write_capture(disabled,argv[1],"off",nullptr));
 vmcapture::Capture incomplete(cfg); assert(!vmcapture::write_capture(incomplete,argv[1],"incomplete",nullptr));
 auto limited=cfg; limited.max_total_bytes=1; vmcapture::Capture failed(limited); failed.on_op(0,7,op,mem,0); assert(!vmcapture::write_capture(failed,argv[1],"failed",nullptr));
 std::string public_dir=std::string(argv[1])+"/public"; assert(!mkdir(public_dir.c_str(),0755)); assert(!chmod(public_dir.c_str(),0755)); vmcapture::Capture denied(cfg); denied.on_op(0,7,op,mem,0); assert(!vmcapture::write_capture(denied,public_dir,"denied",nullptr));
 vmcapture::Capture a(cfg); a.on_op(0,7,op,mem,0); assert(vmcapture::write_capture(a,argv[1],"ref",nullptr));
 assert(!vmcapture::write_capture(a,argv[1],"ref",nullptr)); assert(!vmcapture::write_capture(a,argv[1],"../bad",nullptr));
 p[5]^=8; vmcapture::Capture b(cfg); b.on_op(0,7,op,mem,0); assert(vmcapture::write_capture(b,argv[1],"inj",nullptr));
 struct stat st{}; assert(stat((std::string(argv[1])+"/ref").c_str(), &st)==0 && (st.st_mode&0777)==0600);
 cfg.boundaries[0].opcode=vm::QuantizeF32;
 op.opcode=vm::QuantizeF32; op.flags=vm::CanonicalQ8_1;
 op.ptr1=0x1000; op.ptr2=0x2000; op.ptr3=0x3000;
 auto* plane=mem.add_region(0x3000,160);
 std::memset(plane,0,160);
 vmcapture::Capture q(cfg); q.on_op(0,7,op,mem,0);
 assert(vmcapture::write_capture(q,argv[1],"quant"));
 plane[159]^=0x80;
 vmcapture::Capture changed(cfg); changed.on_op(0,7,op,mem,0);
 assert(vmcapture::write_capture(changed,argv[1],"quant_changed"));
}
