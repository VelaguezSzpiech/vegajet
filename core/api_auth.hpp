// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <algorithm>
#include <string_view>
namespace vegajet::serve {
// Work depends on public lengths only, never on a matching secret prefix.
inline bool constant_time_equal(std::string_view a, std::string_view b) {
    volatile size_t difference = a.size() ^ b.size();
    for (size_t i = 0; i < std::max(a.size(), b.size()); ++i)
        difference |=
            static_cast<unsigned char>(i < a.size() ? a[i] : 0) ^ static_cast<unsigned char>(i < b.size() ? b[i] : 0);
    return difference == 0;
}
inline bool api_key_authorized(std::string_view key, std::string_view authorization) {
    if (key.empty()) return true;
    if (authorization.substr(0, 7) != "Bearer ") return false;
    return constant_time_equal(key, authorization.substr(7));
}
} // namespace vegajet::serve
