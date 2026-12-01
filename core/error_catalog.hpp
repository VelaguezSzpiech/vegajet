// SPDX-License-Identifier: AGPL-3.0-only
// VJ-E catalogue access for CLI messages: the code is stable, the one-line fix comes from docs/errors.json
// through the generated table in core/error_catalog_data.inc.
#pragma once

#include <string>

namespace vegajet::err {

struct Entry {
    const char* code;
    const char* title;
    const char* fix;
};

const Entry* lookup(const std::string& code);
// "VJ-E0047 (Bench report file cannot be read or written): <what> -- fix: <one line from errors.json>"
// An unknown code stays visible as "<code>: <what>" instead of inventing a fix.
std::string line(const char* code, const std::string& what);

} // namespace vegajet::err
