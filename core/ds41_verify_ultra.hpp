// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cstdlib>
#include <cstring>

namespace vjultra {
inline bool enabled() {
    const char* v = std::getenv("VJ_DS41_VERIFY_M2_ULTRA");
    return v && !std::strcmp(v, "1");
}
inline bool m2_sol_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_M2_SOL");
    return v && !std::strcmp(v, "1");
}
inline bool short_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_SHORT");
    return v && !std::strcmp(v, "1");
}
inline bool active(unsigned m) { return (m == 2 || m == 3) && enabled(); }
inline constexpr const char* objects[] = {"vj_ds41_verify_dense_v5_m3.hsaco", "vj_ds41_verify_ultra_chain.hsaco",
                                          "vj_ds41_verify_ultra_wob_ar.hsaco"};
inline constexpr const char* dense3[] = {"vj_verify_dense_v5_m3_w4a4", "vj_verify_dense_v5_m3_q8",
                                         "vj_verify_dense_v5_m3_w4a8"};
inline constexpr const char* chain = "vj_verify_macro_chain_ultra";
inline constexpr const char* ar[] = {"vj_ds41_verify_wob_ar_v6_m2", "vj_ds41_verify_wob_ar_v6_m3"};
inline constexpr const char* gu3 = "vj_verify_pmc_gu3";
inline constexpr const char* down3 = "vj_verify_pmc_down3";
} // namespace vjultra
