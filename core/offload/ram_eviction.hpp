// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <unistd.h>

namespace vegajet::ram {
// Query before Device::shutdown: the per-process KFD counters disappear at
// close. Fail closed on missing stats too. Other GPUs may have stats entries.
inline bool check_eviction(const std::filesystem::path& dir) {
    std::error_code ec;
    std::filesystem::directory_iterator it(dir,ec),end;
    size_t read=0;
    bool ok=true;
    for (;!ec && it!=end;it.increment(ec)) {
        auto name=it->path().filename().string();
        if (name.compare(0,6,"stats_")) continue;
        std::ifstream in(it->path()/"evicted_ms");
        long long value=-1;
        if (!(in>>value)) value=-1;
        std::fprintf(stderr,"MEASURED %s evicted_ms=%lld\n",name.c_str(),value);
        ++read;
        if (value!=0) ok=false;
    }
    if (ec || read<3) {
        std::fprintf(stderr,"FAIL evicted_ms unavailable: %zu KFD stats entries\n",read);
        return false;
    }
    return ok;
}
inline bool check_eviction() {
    return check_eviction("/sys/class/kfd/kfd/proc/"+std::to_string(getpid()));
}
} // namespace vegajet::ram
