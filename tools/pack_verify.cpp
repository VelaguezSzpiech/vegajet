// SPDX-License-Identifier: AGPL-3.0-only
#include "core/autopack/sub4_verify.hpp"
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: vj_pack_verify <model.GGUF> <pack.vjpack>\n";
        return 2;
    }
    try {
        vegajet::pack::cache::Pack pack;
        std::string why;
        if (vegajet::pack::cache::inspect(argv[2], pack, why) != vegajet::pack::cache::Lookup::Hit)
            throw std::runtime_error("pack-verify: " + why);
        vegajet::GgufFile source;
        if (!source.open(argv[1])) throw std::runtime_error(source.error());
        uint64_t sampled_rows = 0;
        const auto verify = [&](const vegajet::pack::HostBuffer& b) {
            sampled_rows += vegajet::pack::verify_sub4_rows(b, source);
        };
        const auto report = vegajet::pack::materialize(argv[1], pack, verify, verify);
        std::cout << "pack-verify CPU OK model_identity=" << report.model_identity << " pack_key=" << report.pack_key
                  << '\n';
        const auto print = [](const std::string& who, const vegajet::pack::MaterializedTotal& t) {
            std::cout << who << " bytes=" << t.bytes << " buffers=" << t.buffers << " fnv1a64=" << std::hex
                      << std::setw(16) << std::setfill('0') << t.fnv1a64 << std::dec << '\n';
        };
        for (size_t r = 0; r < report.ranks.size(); ++r)
            print("rank=" + std::to_string(r), report.ranks[r]);
        print("host", report.host);
        std::cout << "sub4_sampled_rows=" << sampled_rows << '\n';
        std::cout << "peak_buffer_bytes=" << report.peak_buffer_bytes
                  << " identity_scope=metadata_and_tensor_table GPU_upload=not_performed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
