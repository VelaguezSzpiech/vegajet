// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cstdint>
#include <cstdlib>
namespace vegajet::q4::lk {
constexpr uint32_t sink=1024, window=2048, ring=window*2+8, rows=sink+ring;
constexpr uint32_t donor=27, donor_ord=6;
constexpr char model_tag[]="VJ-LastKV-Preview-5df689782af137ea79f0919e1dd082a6ef149378";
inline bool enabled() {
#ifdef VJ_Q4_LONG_QSA
    return std::getenv("VJ_Q4_LASTKV_SIDECAR") != nullptr;
#else
    return false;
#endif
}
}
