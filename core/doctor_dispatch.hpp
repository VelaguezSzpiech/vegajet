#pragma once
#include <cstddef>

namespace vegajet::doctor {
// A partial batch still owns its queues. Do not short-circuit outstanding
// waits on a failed submission or a previous rank's completion error.
template<class Submit, class Wait>
bool dispatch_group(std::size_t count, Submit submit, Wait wait) {
    std::size_t submitted = 0;
    while (submitted < count && submit(submitted)) ++submitted;
    bool ok = submitted == count;
    for (std::size_t g = 0; g < submitted; ++g) {
        if (!wait(g)) ok = false;
    }
    return ok;
}
} // namespace vegajet::doctor
