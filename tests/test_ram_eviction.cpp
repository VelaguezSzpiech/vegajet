// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_eviction.hpp"
#include <cassert>
#ifdef TEST_MLOCK_FAILURE
#include "core/kfd_device.hpp"
// Link with --wrap=mlock. No open, topology scan or device access.
static int tried;
extern "C" int __wrap_mlock(const void*,size_t) { ++tried; return -1; }
#endif
int main() {
    namespace fs=std::filesystem;
    auto root=fs::path("eviction-"+std::to_string(getpid()));
    assert(fs::create_directory(root));
    for (unsigned i=0;i<3;i++) {
        auto p=root/("stats_"+std::to_string(i));
        assert(fs::create_directory(p));
        assert(!vegajet::ram::check_eviction(root));
        std::ofstream(p/"evicted_ms")<<"0\n";
    }
    assert(vegajet::ram::check_eviction(root));
    for (auto v:{"1","garbage","-1"}) {
        std::ofstream(root/"stats_1"/"evicted_ms")<<v;
        assert(!vegajet::ram::check_eviction(root));
    }
    fs::remove_all(root);
#ifdef TEST_MLOCK_FAILURE
    vegajet::kfd::Device d;
    vegajet::kfd::KfdBuffer b{};
    for (int i=0;i<20;i++) assert(!d.alloc_userptr_pinned(4096,b,true) && !b.handle);
    assert(tried==20);
#endif
}
