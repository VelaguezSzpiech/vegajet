// SPDX-License-Identifier: AGPL-3.0-only
// ops::OpKind -> kernel-symbol table. Every kind must name a kernel, no two kinds may bind the same kernel,
// and the sub-4-bit kinds must bind entry points that the offline hsaco gate actually covers.
#include "ops/op_desc.hpp"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <set>
#include <sstream>
#include <string>

#ifndef VEGAJET_SOURCE_DIR
#error "VEGAJET_SOURCE_DIR must be defined by the build"
#endif

namespace {

int failures = 0;

void check(bool ok, const char* what, const std::string& detail = std::string()) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s%s%s\n", what, detail.empty() ? "" : " -- ", detail.c_str());
    }
}

using vegajet::ops::OpKind;

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const auto count = static_cast<uint32_t>(OpKind::Count);

    // Append-only: the kinds that existed before the sub-4-bit pair keep their ordinals.
    check(static_cast<uint32_t>(OpKind::DraftVerify) == 19, "DraftVerify keeps ordinal 19");
    check(static_cast<uint32_t>(OpKind::GemvQ2Dot8) == 20, "GemvQ2Dot8 is appended at 20");
    check(static_cast<uint32_t>(OpKind::GemvQ3Dot8) == 21, "GemvQ3Dot8 is appended at 21");

    std::set<std::string> names, symbols;
    for (uint32_t i = 0; i < count; ++i) {
        const auto k = static_cast<OpKind>(i);
        const std::string n = vegajet::ops::op_name(k), s = vegajet::ops::kernel_symbol(k);
        check(!n.empty() && n != "invalid", "every kind has a name", std::to_string(i));
        check(!s.empty(), "every kind has a kernel symbol", std::to_string(i));
        check(names.insert(n).second, "op names are unique", n);
        check(symbols.insert(s).second, "no two kinds bind one kernel", s);
    }
    check(std::string(vegajet::ops::kernel_symbol(OpKind::Count)).empty(), "Count binds no kernel");
    check(std::string(vegajet::ops::kernel_symbol(static_cast<OpKind>(count + 7))).empty(),
          "an out-of-range kind binds no kernel");
    check(std::string(vegajet::ops::op_name(static_cast<OpKind>(count + 7))) == "invalid",
          "an out-of-range kind is named invalid");

    // The sub-4-bit symbols must be gated entry points, not names that merely look right.
    std::ifstream f(std::string(VEGAJET_SOURCE_DIR) + "/ops/kernels/hsaco_gates.txt");
    check(f.good(), "hsaco_gates.txt is readable");
    std::set<std::string> gated;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        std::string sym;
        ls >> sym;
        if (!sym.empty()) gated.insert(sym);
    }
    for (OpKind k : {OpKind::GemvQ2Dot8, OpKind::GemvQ3Dot8}) {
        const std::string s = vegajet::ops::kernel_symbol(k);
        check(gated.count(s) == 1, "sub-4-bit kernel is covered by the hsaco gate", s);
    }

    if (failures != 0) {
        std::printf("test_op_kernel_symbols: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_op_kernel_symbols: all checks passed (%u kinds)\n", count);
    return 0;
}
