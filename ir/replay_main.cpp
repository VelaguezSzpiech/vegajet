// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/replay.hpp"
#include "ir/layers.hpp"
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace universal;
static double number(const char* text) {
    size_t end = 0; double value = std::stod(text,&end);
    if (text[end] != '\0') throw std::invalid_argument("invalid tolerance");
    return value;
}
int main(int argc, char** argv) {
    try {
        if ((argc != 4 && argc != 6) || std::string(argv[1]) != "dense")
            throw std::invalid_argument("usage: vj_ir_replay dense DUMP_DIR exact | tolerance ATOL RTOL");
        CompareOptions opts;
        if (std::string(argv[3]) == "exact" && argc == 4) opts.bit_exact = true;
        else if (std::string(argv[3]) == "tolerance" && argc == 6) { opts.atol = number(argv[4]); opts.rtol = number(argv[5]); }
        else throw std::invalid_argument("expected exact or tolerance ATOL RTOL");
        std::filesystem::path dir(argv[2]); std::ifstream manifest(dir / "capture.txt");
        std::string magic, trailing; uint32_t version; uint64_t m,d,f; float eps;
        if (!(manifest >> magic >> version >> m >> d >> f >> eps) || magic != "VJIR_DENSE_FFN" || version != 2 || (manifest >> trailing))
            throw std::invalid_argument("invalid capture.txt: expected VJIR_DENSE_FFN 2 M D F EPSILON");
        auto g = dense_ffn(m,d,f,eps); CpuBindings bindings, golden;
        for (const auto& v : g.values) {
            auto t = load_tensor(v,dir/(v.debug_name+".bin"));
            (v.storage == Storage::Temporary ? golden : bindings).emplace(v.id,std::move(t));
        }
        auto r = replay(g,bindings,golden,opts);
        if (!r.equal) { std::cerr << r.first_mismatch << '\n'; return 1; }
        std::cout << "PASS replay: " << r.compared << " tensors (" << (opts.bit_exact ? "bit-exact" : "tolerance") << ")\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << "replay error: " << e.what() << '\n'; return 2; }
}
