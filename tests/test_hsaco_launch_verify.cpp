// SPDX-License-Identifier: AGPL-3.0-only
#include "core/hsaco_launch_verify.hpp"
#include "core/vm_aql.hpp"
#include "ops/flash_decode_splitkv_launch.hpp"
#include "tests/test_common.hpp"
#include "vegajet/kfd.h"

#include <array>
#include <cstring>

using namespace vegajet;
using namespace vegajet::bundle;

namespace {
KernelArg arg(const char* kind, uint64_t offset, uint64_t size, ArgClass cls = ArgClass::Explicit) {
    return {"", kind, offset, size, false, true, true, true, cls};
}

KernelInfo direct_kernel() {
    KernelInfo k;
    k.name = "vm_fixture";
    k.has_args = true;
    k.args = {arg("global_buffer", 0, 8), arg("by_value", 8, 4),
              arg("by_value", 12, 4), arg("global_buffer", 16, 8)};
    k.kernarg_segment_size = 24;
    k.wavefront_size = 64;
    k.vgpr_count = 32;
    k.max_flat_workgroup_size = 256;
    k.has_max_flat_workgroup_size = true;
    return k;
}

void direct_dispatch() {
    // Real token submission into stack-backed queue storage; no device calls.
    kfd::AqlDispatchPacket ring[2]{};
    volatile uint64_t write = 0, read = 0, doorbell = 0;
    kfd::KfdAqlQueue q;
    q.ring_buf.host_ptr = ring;
    q.ring_packets = 2;
    q.write_ptr = &write;
    q.read_ptr = &read;
    q.doorbell = &doorbell;
    alignas(16) uint8_t bytes[32]{};
    std::memset(bytes + 24, 0x5a, 8);
    const uint32_t planned_groups = 7;
    VJ_CHECK(kfd::aql_submit_token(q, {{0x1000, reinterpret_cast<uintptr_t>(bytes),
                                       planned_groups * 256, 256, 0}}, 0, nullptr));
    VJ_CHECK(bytes[24] == 0x5a && bytes[31] == 0x5a); // direct emission doesn't write implicit args
    auto k = direct_kernel();
    const auto verify = [&](const kfd::AqlDispatchPacket& p) {
        return verify_direct_vm_dispatch(k, p, sizeof bytes, planned_groups);
    };
    const auto pass = verify(ring[0]);
    VJ_CHECK(pass.state == TriState::Pass && pass.abi.state == TriState::Pass &&
             pass.launch.workgroups_known && pass.launch.workgroups[0] == planned_groups);

    const auto short_packet = verify_direct_vm_dispatch(k, ring[0], 23, planned_groups);
    VJ_CHECK(short_packet.state == TriState::Fail && short_packet.abi.state == TriState::Fail &&
             short_packet.launch.state == TriState::Pass);
    VJ_CHECK(verify_direct_vm_dispatch(k, ring[0], 31, planned_groups).abi.state == TriState::Fail);
    auto wrong_grid = ring[0];
    wrong_grid.grid_size_x += 256;
    const auto wrong = verify(wrong_grid);
    VJ_CHECK(wrong.state == TriState::Fail && wrong.launch.state == TriState::Fail &&
             wrong.abi.state == TriState::Pass);
    VJ_CHECK(verify(ring[1]).state == TriState::Fail); // trailing barrier is not a dispatch
    auto bad_packet = ring[0];
    ++bad_packet.kernarg_address;
    VJ_CHECK(verify(bad_packet).abi.state == TriState::Fail);
    bad_packet = ring[0];
    bad_packet.reserved2 = 1;
    VJ_CHECK(verify(bad_packet).launch.state == TriState::Fail);
    k.group_segment_fixed_size = 128;
    VJ_CHECK(verify(ring[0]).launch.state == TriState::Fail);
    bad_packet = ring[0];
    bad_packet.group_segment_size = 128;
    VJ_CHECK(verify(bad_packet).state == TriState::Pass);
    bad_packet.group_segment_size = 65537;
    VJ_CHECK(verify(bad_packet).launch.state == TriState::Fail);
    k.group_segment_fixed_size = 0;

    k.kernarg_segment_size = 40;
    k.args.push_back(arg("hidden_block_count_x", 24, 4, ArgClass::Hidden)); // in padding, not populated
    k.args.push_back(arg("hidden_block_count_z", 32, 4, ArgClass::Hidden)); // outside slot
    VJ_CHECK(verify(ring[0]).state == TriState::Unknown);
    VJ_CHECK(verify_direct_vm_dispatch(k, ring[0], sizeof bytes, planned_groups,
                                     {{"hidden_block_count_x", HiddenUse::Used}}).state == TriState::Fail);
    VJ_CHECK(verify_direct_vm_dispatch(k, ring[0], sizeof bytes, planned_groups,
                                     {{"hidden_block_count_z", HiddenUse::Used}}).state == TriState::Fail);
    VJ_CHECK(verify_direct_vm_dispatch(k, ring[0], sizeof bytes, planned_groups,
                                     {{"hidden_block_count_x", HiddenUse::Unused},
                                      {"hidden_block_count_z", HiddenUse::Unused}}).state == TriState::Pass);
    k.args[2].offset = 8; // overlap and wrong offset
    VJ_CHECK(verify(ring[0]).state == TriState::Fail);
}

void generic_dispatch() {
    namespace flash = flash_decode_splitkv;
    const auto args = flash::merge_args(0x1000, 0x2000, 0x3000, 0x4000, 4);
    const auto geom = flash::merge_geometry(7);
    // The operator planner returns workgroups; the dispatch ABI takes work-items.
    const vj_kfd_dispatch dispatch{sizeof(vj_kfd_dispatch), 0, "vj_flash_decode_merge", &args, flash::kMergeKernargBytes,
                                   {geom.grid_x * geom.block_x, geom.grid_y * geom.block_y, geom.grid_z * geom.block_z},
                                   {geom.block_x, geom.block_y, geom.block_z}, 512};
    const ExplicitLayout layout{{offsetof(flash::MergeArgs, partial), 8, "global_buffer"},
                                {offsetof(flash::MergeArgs, lse), 8, "global_buffer"},
                                {offsetof(flash::MergeArgs, output), 8, "global_buffer"},
                                {offsetof(flash::MergeArgs, output_lse), 8, "global_buffer"},
                                {offsetof(flash::MergeArgs, splits), 4, "by_value"}};
    auto k = direct_kernel();
    k.name = "vj_flash_decode_merge";
    k.group_segment_fixed_size = 1024;
    k.kernarg_segment_size = 112;
    k.args = {arg("global_buffer", 0, 8), arg("global_buffer", 8, 8), arg("global_buffer", 16, 8),
              arg("global_buffer", 24, 8), arg("by_value", 32, 4),
              arg("hidden_block_count_x", 40, 4, ArgClass::Hidden),
              arg("hidden_group_size_x", 52, 2, ArgClass::Hidden),
              arg("hidden_global_offset_x", 80, 8, ArgClass::Hidden),
              arg("hidden_grid_dims", 104, 2, ArgClass::Hidden)};
    const auto verify = [&](const vj_kfd_dispatch& d) { return verify_generic_dispatch(k, d, layout); };
    const auto pass = verify(dispatch);
    VJ_CHECK(pass.state == TriState::Pass && pass.launch.workgroups[0] == flash::kHeads &&
             pass.launch.workgroups[1] == 7 && pass.launch.workgroups[2] == 1 &&
             pass.launch.total_lds_bytes == 1536);

    kfd::AqlDispatchPacket packet{};
    packet.header = kfd::kPacketTypeKernelDispatch;
    packet.setup = 3;
    packet.grid_size_x = flash::kHeads * 256; packet.grid_size_y = 7; packet.grid_size_z = 1;
    packet.workgroup_size_x = 256; packet.workgroup_size_y = packet.workgroup_size_z = 1;
    packet.group_segment_size = 1536;
    packet.kernel_object = 0x1000;
    packet.kernarg_address = 0x4000;
    std::array<uint8_t, 296> payload{}; // align8(36) + 256
    std::memcpy(payload.data(), &args, 36);
    payload[40] = flash::kHeads; payload[44] = 7; payload[48] = 1;
    payload[53] = 1; payload[54] = 1; payload[56] = 1;
    payload[104] = 3;
    const GenericDispatchImage image{packet, payload.data(), payload.size(), sizeof args};
    const auto observe = [&](const vj_kfd_dispatch& d) { return verify_generic_dispatch_image(k, d, layout, image); };
    VJ_CHECK(observe(dispatch).state == TriState::Pass);
    payload[36] = 1; // alignment gap, not an explicit or implicit field
    VJ_CHECK(observe(dispatch).abi.state == TriState::Fail);
    payload[36] = 0;
    payload[106] = 0x5a; // V5 C++ tail padding is not ABI field data
    VJ_CHECK(observe(dispatch).state == TriState::Pass);
    auto partial = dispatch;
    ++partial.grid[0];
    ++packet.grid_size_x;
    payload[58] = 1; // enqueue records the remainder, even though the planner refuses this grid
    const auto remainder = observe(partial);
    VJ_CHECK(remainder.abi.state == TriState::Pass && remainder.launch.state == TriState::Fail);
    payload[58] = 0;
    VJ_CHECK(observe(partial).abi.state == TriState::Fail);

    auto bad = dispatch;
    bad.kernarg_bytes = 35; // implicit extension cannot make a truncated explicit slot valid
    VJ_CHECK(verify(bad).abi.state == TriState::Fail);
    bad.kernarg_bytes = 257;
    VJ_CHECK(verify(bad).abi.state == TriState::Fail);
    bad = dispatch;
    bad.kernarg = nullptr;
    VJ_CHECK(verify(bad).abi.state == TriState::Fail);
    bad = dispatch;
    bad.grid[0] += 1;
    VJ_CHECK(verify(bad).launch.state == TriState::Fail);
    bad = dispatch;
    bad.dynamic_lds_bytes = 65536;
    VJ_CHECK(verify(bad).launch.state == TriState::Fail);
    k.vgpr_count = 65;
    VJ_CHECK(verify(dispatch).launch.state == TriState::Fail);
    k.vgpr_count = 32;

    k.args.back().offset = 106; // aligned but points into padding, not the written field
    VJ_CHECK(verify(dispatch).abi.state == TriState::Fail);
    k.args.back() = arg("hidden_future_field", 106, 2, ArgClass::Hidden);
    VJ_CHECK(verify(dispatch).state == TriState::Unknown);
    VJ_CHECK(verify_generic_dispatch(k, dispatch, layout, {{"hidden_future_field", HiddenUse::Used}}).state ==
             TriState::Fail);
    k.args.back().offset = 34; // Unknown cannot conceal overlap with an explicit argument.
    VJ_CHECK(verify(dispatch).abi.state == TriState::Fail);
    k.has_args = false;
    k.kernarg_segment_size = 35; // .args absent cannot hide a known explicit-range violation
    VJ_CHECK(verify(dispatch).abi.state == TriState::Fail);
}

void vm_enqueue_dispatch() {
    auto k = direct_kernel();
    k.kernarg_segment_size = 96;
    k.args.push_back(arg("hidden_block_count_x", 24, 4, ArgClass::Hidden));
    k.args.push_back(arg("hidden_grid_dims", 88, 2, ArgClass::Hidden));
    const uint8_t bytes[32]{};
    const kfd::TokenLaunch launch{0x1000, 0x2000, 3 * 256, 256, 0};
    const auto verify = [&](size_t n, uint32_t groups) {
        return verify_vm_enqueue_dispatch(k, launch, bytes, n, groups);
    };
    // Implicit fields start after the forwarded 24 bytes, not the 32-byte host slot.
    const auto pass = verify(sizeof bytes, 3);
    VJ_CHECK(pass.state == TriState::Pass && pass.launch.workgroups[0] == 3);
    VJ_CHECK(verify(23, 3).abi.state == TriState::Fail);
    VJ_CHECK(verify(31, 3).abi.state == TriState::Fail); // VM stage is a 32-byte record
    VJ_CHECK(verify(sizeof bytes, 4).launch.state == TriState::Fail);
    auto lds_launch = launch;
    lds_launch.group_segment = 512;
    VJ_CHECK(verify_vm_enqueue_dispatch(k, lds_launch, bytes, sizeof bytes, 3).launch.state == TriState::Fail);
    k.args.back().offset = 96;
    k.kernarg_segment_size = 104;
    VJ_CHECK(verify(sizeof bytes, 3).abi.state == TriState::Fail);
}

void vm_dispatch_image() {
    auto k = direct_kernel();
    k.kernarg_segment_size = 280;
    constexpr struct { const char* kind; uint8_t offset, size; } fields[] = {
        {"hidden_block_count_x", 24, 4}, {"hidden_block_count_y", 28, 4}, {"hidden_block_count_z", 32, 4},
        {"hidden_group_size_x", 36, 2}, {"hidden_group_size_y", 38, 2}, {"hidden_group_size_z", 40, 2},
        {"hidden_remainder_x", 42, 2}, {"hidden_remainder_y", 44, 2}, {"hidden_remainder_z", 46, 2},
        {"hidden_global_offset_x", 64, 8}, {"hidden_global_offset_y", 72, 8}, {"hidden_global_offset_z", 80, 8},
        {"hidden_grid_dims", 88, 2},
    };
    for (const auto& f : fields) k.args.push_back(arg(f.kind, f.offset, f.size, ArgClass::Hidden));

    std::array<uint8_t, 32> staging;
    staging.fill(0x5a); // recognizable prefix and poisoned VM staging padding
    const kfd::TokenLaunch launch{0x1000, 0x2000, 3 * 256, 256, 0};
    // Independent host fixture transcribed from Device::enqueue_kernel, not
    // emitted by the verifier. setup is 3 even for a 1D VM input.
    kfd::AqlDispatchPacket packet{};
    packet.header = kfd::make_aql_header(kfd::kPacketTypeKernelDispatch, false, kfd::kFenceScopeAgent, kfd::kFenceScopeAgent);
    packet.setup = 3;
    packet.grid_size_x = 768; packet.grid_size_y = packet.grid_size_z = 1;
    packet.workgroup_size_x = 256; packet.workgroup_size_y = packet.workgroup_size_z = 1;
    packet.kernel_object = 0x1000;
    packet.kernarg_address = 0x4000;
    std::array<uint8_t, 281> payload{};
    std::memcpy(payload.data(), staging.data(), 24);
    payload[24] = 3; payload[28] = 1; payload[32] = 1;
    payload[37] = 1; payload[38] = 1; payload[40] = 1;
    payload[88] = 3;

    const auto verify = [&](size_t n = 280, size_t source = 32) {
        const GenericDispatchImage image{packet, payload.data(), n, source};
        return verify_vm_enqueue_dispatch(k, launch, staging.data(), staging.size(), 3, {}, &image);
    };
    VJ_CHECK(verify().state == TriState::Pass);
    VJ_CHECK(verify(279).abi.state == TriState::Fail);
    VJ_CHECK(verify(staging.size()).abi.state == TriState::Fail);
    VJ_CHECK(verify(280, 23).abi.state == TriState::Fail);
    k.kernarg_segment_size = 281;
    VJ_CHECK(verify().abi.state == TriState::Fail);
    VJ_CHECK(verify(281).state == TriState::Pass);
    k.kernarg_segment_size = 280;
    for (const auto& f : fields) {
        const auto i = f.offset + f.size - 1;
        payload[i] ^= 0x80;
        VJ_CHECK(verify().abi.state == TriState::Fail);
        payload[i] ^= 0x80;
    }
    for (const auto i : {23, 48, 279}) { // prefix, reserved0 and zero-filled tail
        payload[i] ^= 0x80;
        VJ_CHECK(verify().abi.state == TriState::Fail);
        payload[i] ^= 0x80;
    }
    std::memcpy(payload.data() + 24, staging.data() + 24, 8); // wrong: forwarded all 32 bytes
    VJ_CHECK(verify().abi.state == TriState::Fail);
    std::memset(payload.data() + 24, 0, 8);
    payload[24] = 3; payload[28] = 1;
    k.args.push_back(arg("hidden_future_field", 96, 8, ArgClass::Hidden));
    VJ_CHECK(verify().state == TriState::Unknown); // zero-filled bytes are not a known field
    k.args.pop_back();
    ++packet.grid_size_x;
    VJ_CHECK(verify().launch.state == TriState::Fail);
    --packet.grid_size_x;
    packet.setup = 1;
    VJ_CHECK(verify().launch.state == TriState::Fail);
    packet.setup = 3;
    ++packet.group_segment_size;
    VJ_CHECK(verify().launch.state == TriState::Fail);
    --packet.group_segment_size;
    ++packet.private_segment_size;
    VJ_CHECK(verify().launch.state == TriState::Fail);
    --packet.private_segment_size;
    ++packet.kernel_object;
    VJ_CHECK(verify().launch.state == TriState::Fail);
}
} // namespace

int main() {
    direct_dispatch();
    generic_dispatch();
    vm_enqueue_dispatch();
    vm_dispatch_image();
}