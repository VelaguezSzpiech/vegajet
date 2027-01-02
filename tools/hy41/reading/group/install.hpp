// SPDX-License-Identifier: AGPL-3.0-only
// This header is compiled only in the private paired-reader host. The manifest
// authenticates the load and the two entries replace the stock kernels before
// the queue starts. Never keep a pointer across a possible registry rehash.
#pragma once
#include <array>
#include <cstdint>
#include <string>

namespace vegajet::hy41::r02 {
struct Entry {
    const char* kernel;
    uint32_t stock_bytes, code_bytes, vgpr, sgpr;
};
inline constexpr Entry kEntries[] = {
    {"vj_hy41_pre_up_iq4xs_v7_t2",8856,22584,38,100},
    {"vj_hy41_pre_down_iq4xs_v7_t2",8720,22620,40,88},
};
inline constexpr uint32_t kImageBytes=61440;  // independent executable BO per rank

template<class K>
bool common(const K* k, const Entry& e) {
    return k && k->name==e.kernel && k->code_gpu_va && k->kd_gpu_va &&
        k->code_gpu_va!=k->kd_gpu_va && k->from_msgpack_note &&
        k->wavefront_size==64 && k->max_flat_workgroup_size==256 &&
        k->kernarg_size==80 && !k->group_segment_fixed_size &&
        !k->private_segment_fixed_size && !k->vgpr_spill_count && !k->sgpr_spill_count;
}

template<class Device>
bool install(Device& device, uint32_t rank, const std::string& directory,
             uint32_t way, uint32_t rows, std::string& error) {
    if (rank>=3 || way!=31 || rows!=128) {
        error="R02 requires the TP3 way-31 128-row prompt reader";
        return false;
    }
    std::array<uint64_t,2> old{}, descriptor{};
    for (unsigned i=0;i<2;++i) {
        const auto& e=kEntries[i];
        const auto* stock=device.get_kernel(rank,e.kernel);
        if (!common(stock,e) || stock->code_bytes!=e.stock_bytes) {
            error=std::string("R02 stock kernel missing or changed: ")+e.kernel;
            return false;
        }
        old[i]=stock->code_gpu_va;
        descriptor[i]=stock->kd_gpu_va;
    }
    if (!device.load_hsaco(rank,directory+"/vj_hy41_prefill_r02.hsaco",&error))
        return false;
    std::array<uint64_t,2> current{}, kd{};
    for (unsigned i=0;i<2;++i) {
        const auto& e=kEntries[i];
        const auto* k=device.get_kernel(rank,e.kernel);
        if (!common(k,e) || k->code_bytes!=e.code_bytes || k->vgpr_count!=e.vgpr ||
            k->sgpr_count!=e.sgpr || k->code_gpu_va==old[0] || k->code_gpu_va==old[1] ||
            k->kd_gpu_va==descriptor[0] || k->kd_gpu_va==descriptor[1]) {
            error=std::string("R02 paired kernel missing or changed: ")+e.kernel;
            return false;
        }
        current[i]=k->code_gpu_va;
        kd[i]=k->kd_gpu_va;
    }
    if (current[0]==current[1] || kd[0]==kd[1]) {
        error="R02 aliases distinct operations";
        return false;
    }
    return true;
}
}  // namespace vegajet::hy41::r02
