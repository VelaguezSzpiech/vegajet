// SPDX-License-Identifier: AGPL-3.0-only
// Run the same byte preflight as load_hsaco_staged without constructing a Device.
#include "core/vj_preflight_guards.hpp"
#include <iostream>
#include <fstream>
#include <iterator>
#include <vector>

int main(int argc, char **argv) {
    using namespace vegajet::preflight_guards;
    if (argc != 2) return 2;
    const auto m=verify_hsaco_manifest(argv[1]);
    if (!m.ok) { std::cerr << m.why << '\n'; return 1; }
    std::ifstream in(argv[1], std::ios::binary);
    std::vector<uint8_t> v((std::istreambuf_iterator<char>(in)),{});
    if (v.empty() || !verify_hsaco_manifest_bytes(argv[1],v.data(),v.size()).ok) return 1;
    v.back() ^= 1;
    if (verify_hsaco_manifest_bytes(argv[1],v.data(),v.size()).ok ||
        verify_hsaco_manifest_bytes(argv[1],v.data(),v.size()-1).ok) return 1;
    std::cout << "PASS native manifest and two corruption controls " << m.pair() << '\n';
}
