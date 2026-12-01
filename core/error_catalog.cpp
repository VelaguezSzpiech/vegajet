// SPDX-License-Identifier: AGPL-3.0-only
#include "core/error_catalog.hpp"

namespace vegajet::err {
namespace {
const Entry kEntries[] = {
#include "core/error_catalog_data.inc"
};
} // namespace

const Entry* lookup(const std::string& code) {
    for (const auto& e : kEntries)
        if (code == e.code) return &e;
    return nullptr;
}

std::string line(const char* code, const std::string& what) {
    const std::string c = code ? code : "VJ-UNKNOWN";
    const Entry* e = lookup(c);
    if (!e) return c + ": " + what;
    return c + " (" + e->title + "): " + what + " -- fix: " + e->fix;
}
} // namespace vegajet::err
