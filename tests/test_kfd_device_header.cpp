// SPDX-License-Identifier: AGPL-3.0-only
// This TU deliberately includes no ops header and links no engine library.
#include "core/kfd_device.hpp"
#include <type_traits>
static_assert(sizeof(vegajet::kfd::AqlDispatchPacket) == 64);
static_assert(sizeof(vegajet::kfd::AmdSignal) == 64);
static_assert(std::is_default_constructible_v<vegajet::kfd::Device>);
int main() {
    return 0;
}
