// SPDX-License-Identifier: AGPL-3.0-only
#include "core/hsaco_launch_verify.hpp"

#include "core/vm_aql.hpp"
#include "vegajet/kfd.h"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <utility>

namespace vegajet::bundle {
namespace {

TriState verdict(const std::vector<std::string>& failures, const std::vector<std::string>& unknowns) {
    return !failures.empty() ? TriState::Fail : !unknowns.empty() ? TriState::Unknown : TriState::Pass;
}

DispatchCheck summarize(DispatchCheck c) {
    c.abi.state = verdict(c.abi.failures, c.abi.unknowns);
    c.launch.state = verdict(c.launch.failures, c.launch.unknowns);
    c.state = c.abi.state == TriState::Fail || c.launch.state == TriState::Fail ? TriState::Fail :
              c.abi.state == TriState::Unknown || c.launch.state == TriState::Unknown ? TriState::Unknown :
              TriState::Pass;
    return c;
}

DispatchCheck finish(DispatchCheck c, const KernelInfo& kernel) {
    const Gfx906Budget budget;
    if (kernel.vgpr_count > budget.max_vgpr) c.launch.failures.emplace_back("kernel exceeds the gfx906 VGPR budget");
    if (kernel.private_segment_fixed_size > budget.max_private_bytes)
        c.launch.failures.emplace_back("kernel exceeds the gfx906 private segment budget");
    if (kernel.wavefront_size != budget.wavefront_size) c.launch.failures.emplace_back("kernel is not wave64");
    return summarize(std::move(c));
}

HiddenUse hidden_use(const std::vector<HiddenSemantics>& hidden, const KernelArg& arg) {
    for (const auto& h : hidden)
        if (h.value_kind == arg.value_kind) return h.use;
    return HiddenUse::Unknown;
}

// Bytes populated by Device::enqueue_kernel's AmdhsaImplicitKernargsV5.
// Reserved bytes and the zero-fill after the block are not implicit fields.
constexpr ArgSlot kGenericHiddenWrites[] = {
    {0, 4, "hidden_block_count_x"}, {4, 4, "hidden_block_count_y"}, {8, 4, "hidden_block_count_z"},
    {12, 2, "hidden_group_size_x"}, {14, 2, "hidden_group_size_y"}, {16, 2, "hidden_group_size_z"},
    {18, 2, "hidden_remainder_x"}, {20, 2, "hidden_remainder_y"}, {22, 2, "hidden_remainder_z"},
    {40, 8, "hidden_global_offset_x"}, {48, 8, "hidden_global_offset_y"}, {56, 8, "hidden_global_offset_z"},
    {64, 2, "hidden_grid_dims"},
};

constexpr uint64_t kGenericSlotBytes = 512;
constexpr uint64_t kImplicitReservation = 256;
constexpr uint64_t implicit_base(uint64_t prefix) { return (prefix + 7) & ~uint64_t{7}; }

uint64_t generic_extent(const KernelInfo& kernel, uint64_t prefix) {
    return std::max<uint64_t>(implicit_base(prefix) + kImplicitReservation, kernel.kernarg_segment_size);
}

void check_aql(DispatchCheck& result, const kfd::AqlDispatchPacket& packet) {
    if (!packet.kernarg_address || packet.kernarg_address % 16 != 0)
        result.abi.failures.emplace_back("missing or unaligned AQL kernarg address");
    if ((packet.header & 0xffu) != kfd::kPacketTypeKernelDispatch || !packet.kernel_object)
        result.launch.failures.emplace_back("packet is not a kernel dispatch with a descriptor address");
    if (packet.reserved0 || packet.reserved2 || packet.completion_signal)
        result.launch.failures.emplace_back("per-dispatch reserved fields or completion signal are nonzero");
}

} // namespace

DispatchCheck verify_direct_vm_dispatch(const KernelInfo& kernel, const kfd::AqlDispatchPacket& packet,
                                       size_t kernarg_bytes, uint32_t expected_workgroups_x,
                                       const std::vector<HiddenSemantics>& hidden) {
    DispatchCheck result;
    auto ka = vm_kernarg_packet();
    ka.extent_bytes = kernarg_bytes;
    // Let the simulator check ranges/overlap; below we also check provisioning
    // inside the extent, where the direct VM's zero padding is not an implicit field.
    ka.hidden_default = HiddenUse::Unused;
    result.abi = validate_kernarg_packet(kernel, vm_explicit_layout(), ka);
    if (kernarg_bytes < kVmKernargPacketBytes)
        result.abi.failures.emplace_back("direct VM kernarg is shorter than its 32-byte slot");
    if (kernel.has_args) for (const auto& a : kernel.args) {
        if (a.cls != ArgClass::Hidden) continue;
        const auto use = hidden_use(hidden, a);
        if (use == HiddenUse::Used)
            result.abi.failures.push_back(a.value_kind + " is read but direct VM does not populate it");
        else if (use == HiddenUse::Unknown)
            result.abi.unknowns.push_back(a.value_kind + " is not populated and its use is not stated");
    }

    const bool enough_lds = packet.group_segment_size >= kernel.group_segment_fixed_size;
    const PacketLaunch geometry{GridUnits::WorkItems, {packet.grid_size_x, packet.grid_size_y, packet.grid_size_z},
                                {packet.workgroup_size_x, packet.workgroup_size_y, packet.workgroup_size_z},
                                enough_lds,
                                enough_lds ? packet.group_segment_size - kernel.group_segment_fixed_size : 0u,
                                true, {expected_workgroups_x, 1, 1}};
    result.launch = check_packet_launch(kernel, geometry);
    if (!enough_lds) result.launch.failures.emplace_back("packet LDS is smaller than the fixed segment");
    if (packet.private_segment_size != kernel.private_segment_fixed_size)
        result.launch.failures.emplace_back("packet private segment disagrees with metadata");
    check_aql(result, packet);
    if (packet.setup != 1 || packet.workgroup_size_y != 1 || packet.workgroup_size_z != 1)
        result.launch.failures.emplace_back("direct VM dispatch is not one-dimensional");
    return finish(std::move(result), kernel);
}

DispatchCheck verify_generic_dispatch(const KernelInfo& kernel, const vj_kfd_dispatch& dispatch,
                                      const ExplicitLayout& layout, const std::vector<HiddenSemantics>& hidden) {
    DispatchCheck result;
    const uint64_t prefix = dispatch.kernarg_bytes;
    const uint64_t base = implicit_base(prefix);
    const uint64_t extent = generic_extent(kernel, prefix);
    result.abi = validate_kernarg_packet(kernel, layout, {true, extent, {}, HiddenUse::Unused});
    if (dispatch.struct_size < sizeof(dispatch) || dispatch.reserved)
        result.abi.failures.emplace_back("invalid generic dispatch descriptor ABI");
    if (!dispatch.kernel_name || kernel.name.empty() || kernel.name != dispatch.kernel_name)
        result.abi.failures.emplace_back("generic dispatch kernel name disagrees with metadata");
    if (prefix && !dispatch.kernarg) result.abi.failures.emplace_back("missing generic explicit kernarg storage");
    if (extent > kGenericSlotBytes) result.abi.failures.emplace_back("generic kernarg exceeds the runtime slot capacity");
    for (const auto& s : layout) {
        if (s.offset > prefix || s.size > prefix - s.offset) {
            result.abi.failures.emplace_back("explicit layout is truncated by the generic dispatch prefix");
            break;
        }
    }
    if (kernel.has_args) for (const auto& a : kernel.args) {
        if (a.cls != ArgClass::Hidden || !a.has_offset || !a.has_size) continue;
        const auto use = hidden_use(hidden, a);
        if (use == HiddenUse::Unused) continue;
        const auto* write = std::find_if(std::begin(kGenericHiddenWrites), std::end(kGenericHiddenWrites),
                                         [&](const ArgSlot& s) { return s.value_kind == a.value_kind; });
        if (write != std::end(kGenericHiddenWrites)) {
            if (a.offset != base + write->offset || a.size != write->size)
                result.abi.failures.push_back(a.value_kind + " disagrees with the generic implicit write offset/size");
        } else if (use == HiddenUse::Used) {
            result.abi.failures.push_back(a.value_kind + " is read but has no known generic implicit write");
        } else {
            result.abi.unknowns.push_back(a.value_kind + " has no known generic implicit write and its use is not stated");
        }
    }

    const PacketLaunch geometry{GridUnits::WorkItems, {dispatch.grid[0], dispatch.grid[1], dispatch.grid[2]},
                                {dispatch.block[0], dispatch.block[1], dispatch.block[2]}, true,
                                dispatch.dynamic_lds_bytes};
    result.launch = check_packet_launch(kernel, geometry);
    return finish(std::move(result), kernel);
}

DispatchCheck verify_generic_dispatch_image(const KernelInfo& kernel, const vj_kfd_dispatch& dispatch,
                                           const ExplicitLayout& layout, const GenericDispatchImage& image,
                                           const std::vector<HiddenSemantics>& hidden) {
    auto result = verify_generic_dispatch(kernel, dispatch, layout, hidden);
    const auto& p = image.packet;
    check_aql(result, p);
    if (p.setup != 3 || p.grid_size_x != dispatch.grid[0] || p.grid_size_y != dispatch.grid[1] ||
        p.grid_size_z != dispatch.grid[2] || p.workgroup_size_x != dispatch.block[0] ||
        p.workgroup_size_y != dispatch.block[1] || p.workgroup_size_z != dispatch.block[2])
        result.launch.failures.emplace_back("generic AQL setup/grid/block disagrees with the dispatch descriptor");
    if (p.private_segment_size != kernel.private_segment_fixed_size)
        result.launch.failures.emplace_back("generic AQL private segment disagrees with metadata");
    if (p.group_segment_size != uint64_t{kernel.group_segment_fixed_size} + dispatch.dynamic_lds_bytes)
        result.launch.failures.emplace_back("generic AQL LDS disagrees with fixed plus requested dynamic LDS");

    const uint64_t prefix = dispatch.kernarg_bytes;
    const uint64_t extent = generic_extent(kernel, prefix);
    if (!image.bytes || image.size < extent)
        result.abi.failures.emplace_back("generic AQL kernarg image is missing or truncated");
    if (image.source_bytes < prefix)
        result.abi.failures.emplace_back("generic explicit source is shorter than the forwarded prefix");
    if (!result.abi.failures.empty()) return summarize(std::move(result));

    if (prefix && std::memcmp(image.bytes, dispatch.kernarg, prefix) != 0)
        result.abi.failures.emplace_back("generic AQL explicit prefix differs from the caller's bytes");

    const auto count = [&](int i) { return dispatch.block[i] ? dispatch.grid[i] / dispatch.block[i] : 1u; };
    const auto remainder = [&](int i) { return dispatch.block[i] ? dispatch.grid[i] % dispatch.block[i] : 0u; };
    const uint64_t expected[] = {
        count(0), count(1), count(2), dispatch.block[0], dispatch.block[1], dispatch.block[2],
        remainder(0), remainder(1), remainder(2), 0, 0, 0, 3,
    };
    static_assert(std::size(expected) == std::size(kGenericHiddenWrites));
    const auto base = implicit_base(prefix);
    for (size_t i = 0; i < std::size(expected); ++i) {
        const auto& field = kGenericHiddenWrites[i];
        for (size_t b = 0; b < field.size; ++b) {
            if (image.bytes[base + field.offset + b] == static_cast<uint8_t>(expected[i] >> (8 * b))) continue;
            result.abi.failures.push_back(std::string(field.value_kind) + " value disagrees with generic enqueue");
            break;
        }
    }
    const auto is_zero = [&](size_t first, size_t last) {
        return std::all_of(image.bytes + first, image.bytes + last, [](uint8_t b) { return b == 0; });
    };
    // The last field ends at byte 66. Do not rely on the six bytes of C++
    // struct tail padding copied by enqueue_kernel.
    if (!is_zero(prefix, base) || !is_zero(base + 24, base + 40) || !is_zero(base + 72, extent))
        result.abi.failures.emplace_back("generic AQL reserved or zero-fill bytes are nonzero");
    return summarize(std::move(result));
}

DispatchCheck verify_vm_enqueue_dispatch(const KernelInfo& kernel, const kfd::TokenLaunch& launch,
                                         const void* host_kernarg, size_t host_kernarg_bytes,
                                         uint32_t expected_workgroups_x, const std::vector<HiddenSemantics>& hidden,
                                         const GenericDispatchImage* image) {
    // Match KfdBackend::submit_token: only the 24 explicit bytes are copied into
    // the generic kernarg slot, and that path doesn't forward dynamic LDS.
    const vj_kfd_dispatch dispatch{sizeof(vj_kfd_dispatch), 0, kernel.name.c_str(), host_kernarg, kVmExplicitArgBytes,
                                   {launch.grid_x, 1, 1}, {launch.workgroup_x, 1, 1}, 0};
    const auto layout = vm_explicit_layout();
    auto result = image ? verify_generic_dispatch_image(
                              kernel, dispatch, layout, {image->packet, image->bytes, image->size,
                                                        std::min(image->source_bytes, host_kernarg_bytes)}, hidden)
                        : verify_generic_dispatch(kernel, dispatch, layout, hidden);
    if (host_kernarg_bytes < kVmKernargPacketBytes)
        result.abi.failures.emplace_back("VM host kernarg is shorter than its 32-byte staging record");
    if (!launch.kernel_object) result.launch.failures.emplace_back("VM kernel descriptor address is missing");
    if (image && image->packet.kernel_object != launch.kernel_object)
        result.launch.failures.emplace_back("generic VM AQL kernel descriptor address differs from the launch");
    if (launch.group_segment > kernel.group_segment_fixed_size)
        result.launch.failures.emplace_back("generic VM enqueue does not forward requested dynamic LDS");
    if (result.launch.workgroups_known && result.launch.workgroups[0] != expected_workgroups_x)
        result.launch.failures.emplace_back("VM enqueue workgroup count differs from the plan");
    return summarize(std::move(result));
}

} // namespace vegajet::bundle