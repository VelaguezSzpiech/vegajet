// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "core/hsaco_bundle.hpp"

struct vj_kfd_dispatch;
namespace vegajet::kfd { struct AqlDispatchPacket; struct TokenLaunch; }

namespace vegajet::bundle {

struct DispatchCheck {
    TriState state = TriState::Unknown;
    PacketCheck abi;
    LaunchCheck launch;
};

// Offline only. Pass a dispatch emitted by aql_submit_token, the size of its
// uploaded kernarg slot, and the workgroup count from the caller's plan.
// Direct VM writes no implicit values. Supply per-kind read/unused evidence
// when metadata declares hidden fields; neither padding nor a VA proves use.
DispatchCheck verify_direct_vm_dispatch(const KernelInfo& kernel, const kfd::AqlDispatchPacket& packet,
                                       size_t kernarg_bytes, uint32_t expected_workgroups_x,
                                       const std::vector<HiddenSemantics>& hidden = {});

// Offline check of a descriptor accepted by vj_kfd_launch, using the generic
// enqueue path's explicit prefix and v5 implicit block. The explicit layout
// must come from the caller's packing, not from kernel metadata. No pointers
// to argument storage or device memory are dereferenced.
DispatchCheck verify_generic_dispatch(const KernelInfo& kernel, const vj_kfd_dispatch& dispatch,
                                      const ExplicitLayout& layout,
                                      const std::vector<HiddenSemantics>& hidden = {});

// Optional readback from an offline packet fixture or a host capture. `bytes`
// is the host copy associated with packet.kernarg_address; `source_bytes` is
// the readable extent behind dispatch.kernarg. Packet VAs are never dereferenced.
struct GenericDispatchImage {
    const kfd::AqlDispatchPacket& packet;
    const uint8_t* bytes;
    size_t size;
    size_t source_bytes;
};

DispatchCheck verify_generic_dispatch_image(const KernelInfo& kernel, const vj_kfd_dispatch& dispatch,
                                           const ExplicitLayout& layout, const GenericDispatchImage& image,
                                           const std::vector<HiddenSemantics>& hidden = {});

// KfdBackend::submit_token strides by the 32-byte VM staging record but forwards
// only its 24-byte prefix. With an image, also verify the resulting AQL and bytes.
DispatchCheck verify_vm_enqueue_dispatch(const KernelInfo& kernel, const kfd::TokenLaunch& launch,
                                         const void* host_kernarg, size_t host_kernarg_bytes,
                                         uint32_t expected_workgroups_x,
                                         const std::vector<HiddenSemantics>& hidden = {},
                                         const GenericDispatchImage* image = nullptr);

} // namespace vegajet::bundle