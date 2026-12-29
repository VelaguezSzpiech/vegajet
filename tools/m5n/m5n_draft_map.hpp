// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cstdint>
#include <charconv>
#include <istream>
#include <stdexcept>
#include <string>
#include <vector>

namespace vegajet::m5n {
inline std::vector<uint32_t> read_draft_map(std::istream& f, uint32_t vocab) {
    std::vector<uint32_t> ids;
    std::string word;
    while (f >> word) {
        uint32_t id = 0;
        auto end = word.data() + word.size();
        auto result = std::from_chars(word.data(), end, id);
        if (result.ec != std::errc{} || result.ptr != end || id >= vocab ||
            (!ids.empty() && id <= ids.back()) || ids.size() >= 65536)
            throw std::invalid_argument("draft map needs sorted distinct vocabulary IDs");
        ids.push_back(id);
    }
    if (!f.eof() || (ids.size() != 32768 && ids.size() != 65536))
        throw std::invalid_argument("draft map needs 32768 or 65536 rows");
    return ids;
}
}
