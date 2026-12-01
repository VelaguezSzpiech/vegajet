// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/replay.hpp"
#include "ir/layers.hpp"
#include "ir/ornith_capture.hpp"
#include <cmath>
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
        if (argc > 1 && std::string(argv[1]) == "ornith") {
            if (argc != 6 && argc != 8 && argc != 9)
                throw std::invalid_argument("usage: vj_ir_replay ornith DIR attention|moe|ffn|gdn M exact | tolerance ATOL RTOL [NORM_RTOL]");
            CompareOptions opts;
            if (std::string(argv[5]) == "exact" && argc == 6) opts.bit_exact = true;
            else if (std::string(argv[5]) == "tolerance" && (argc == 8 || argc == 9)) {
                opts.atol=number(argv[6]); opts.rtol=number(argv[7]); if (argc == 9) opts.norm_rtol=number(argv[8]);
            }
            else throw std::invalid_argument("expected exact or tolerance ATOL RTOL [NORM_RTOL]");
            if (!std::isfinite(opts.atol) || !std::isfinite(opts.rtol) || !std::isfinite(opts.norm_rtol) ||
                opts.atol<0 || opts.rtol<0 || opts.norm_rtol<0)
                throw std::invalid_argument("invalid tolerance");
            std::string text=argv[4];
            if (text.empty() || text.find_first_not_of("0123456789")!=std::string::npos)
                throw std::invalid_argument("invalid M");
            auto m=std::stoull(text); if (!m || m>512) throw std::invalid_argument("invalid M");
            auto capture=ornith::open_capture(argv[2]);
            auto result=ornith::replay_capture(capture,argv[3],static_cast<uint32_t>(m),opts);
            if (!result.supported) { std::cerr<<result.diagnostic<<'\n'; return 3; }
            if (!result.replay.equal) { std::cerr<<result.replay.first_mismatch<<'\n'; return 1; }
            std::cout<<"PASS ornith captured-boundary replay: stage="<<argv[3]<<" M="<<m
                     <<" compared="<<result.replay.compared<<" ("<<(opts.bit_exact?"bit-exact":(opts.norm_rtol>0?"tolerance+row-norm "+std::to_string(opts.norm_rtol):std::string("tolerance")))
                     <<"); NOT full-layer/TP/GPU parity\n";
            if (!result.diagnostic.empty()) std::cout<<"  note: "<<result.diagnostic<<"\n";
            return 0;
        }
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
