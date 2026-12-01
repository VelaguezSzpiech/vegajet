// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/gpu/exec.hpp"
#ifndef VEGAJET_CPU_ONLY
#include <stdexcept>

namespace universal::gpu {
namespace {
struct VmArgs { uint64_t program; uint32_t num_ops, cache_policy; uint64_t status; };
static_assert(sizeof(VmArgs)==24 && offsetof(VmArgs,status)==16,"VM kernel argument ABI");
void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error("IR GPU executor: "+message);
}
const char* symbol(DeviceKernel k) {
    switch (k) {
    case DeviceKernel::Attention: return "vj_vm_attn_block";
    case DeviceKernel::Ffn: return "vj_vm_ffn_block";
    case DeviceKernel::Aux: return "vj_vm_aux_block";
    }
    throw std::invalid_argument("unknown VM kernel owner");
}
} // namespace
Executor::Executor(vegajet::kfd::Runtime& rt, size_t gpu, Program p)
    : runtime_(rt), gpu_(gpu), program_(std::move(p)) {
    validate_plan(program_);
    check(gpu_<runtime_.devices().size(),"GPU index out of range");
    const auto& staging=runtime_.host_pinned_arena();
    check(staging.host_ptr && staging.va && staging.size>=4 && staging.size%4==0,
          "missing/alignment-invalid pinned transfer arena");
    const auto* copy=runtime_.get_kernel(gpu_,"kfd_memcpy_u32");
    check(copy && !copy->private_segment_fixed_size,"missing or spilling transfer kernel");
    for (const auto& segment:program_.segments) {
        const auto* kernel=runtime_.get_kernel(gpu_,symbol(segment.kernel));
        check(kernel && !kernel->private_segment_fixed_size,"missing or spilling VM kernel");
    }
    base_=runtime_.vram_arena(gpu_).alloc(program_.arena_bytes,256);
    check(base_!=0,"VRAM arena allocation failed");
}
CpuBindings Executor::run(const CpuBindings& bindings) {
    check(!poisoned_,"previous execution failed; drain/tear down runtime before arena reuse");
    auto image=prepare(program_,bindings,base_); // rejection before any GPU submission
    poisoned_=true;
    check(runtime_.upload_to_vram(gpu_,base_,image.data(),image.size()),"arena/weight upload failed");
    for (const auto& s:program_.segments) {
        const auto* kernel=runtime_.get_kernel(gpu_,symbol(s.kernel));
        check(kernel && !kernel->private_segment_fixed_size,"VM module changed or missing");
        const auto& d=program_.ops.at(s.begin);
        uint64_t groups=d.opcode==vegajet::vm::FlashDecodeGqa?(uint64_t(d.rows)+3)/4:1;
        check(groups<=UINT32_MAX/256,"unsupported launch grid");
        VmArgs args{base_+program_.descriptors_offset+s.begin*sizeof(d),1,vegajet::vm::CacheDefault,
                    base_+program_.status_offset};
        check(runtime_.dispatch_sync(gpu_,*kernel,static_cast<uint32_t>(groups*256),1,1,256,1,1,&args,sizeof(args)),
              "VM dispatch failed at node "+std::to_string(program_.origins.at(s.begin)));
        uint32_t status=~uint32_t(0);
        check(runtime_.download_from_vram(gpu_,&status,args.status,sizeof(status)),"VM status download failed");
        check(status==0,"VM rejected descriptor at node "+std::to_string(program_.origins.at(s.begin)));
    }
    CpuBindings result;
    for (auto id:program_.graph.outputs) {
        const auto& a=program_.values.at(id);
        check(runtime_.download_from_vram(gpu_,image.data()+a.offset,base_+a.offset,a.bytes),"output download failed");
        auto value=read_value(program_,image,id); validate_tensor(program_.graph.values[id],value);
        result.emplace(id,std::move(value));
    }
    poisoned_=false; return result;
}
} // namespace universal::gpu
#endif
