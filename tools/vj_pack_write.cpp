// SPDX-License-Identifier: AGPL-3.0-only
// vj_pack_write: write .vjpack v2 rank payloads of the pre-packed native weight planes the Ornith runner
// repacks at load. CPU only: no device is opened.
//   --self-check  repack every group a second time and refuse to publish on any byte/stride/digest change
//   --verify      re-read an existing pack: identity, layout, every group digest
#include "core/autopack/planes.hpp"

#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>

namespace {

void usage() {
    std::fprintf(stderr,
                 "Usage: vj_pack_write <source.GGUF> <out.vjpack> --tp N [--targets trunk,head,experts]\n"
                 "                    [--bw GB/s[,GB/s...]] [--self-check]\n"
                 "       vj_pack_write --verify <pack.vjpack> <source.GGUF>\n"
                 "  Writes the per-rank native weight planes the Ornith runner would repack at load.\n"
                 "  --targets   default trunk,head; experts is refused until its expert-slice geometry is\n"
                 "              aligned with the loader tile (docs/plan/VJ201_PACK_UPLOAD.md)\n"
                 "  --self-check  repack every group again and compare every byte before publishing\n"
                 "  exit codes: 0 ok, 1 refused/failed, 2 usage\n");
}

} // namespace

int main(int argc, char** argv) {
    namespace pl = vegajet::pack::planes;
    if (argc < 3) {
        usage();
        return 2;
    }
    try {
        if (std::string(argv[1]) == "--verify") {
            if (argc != 4) {
                usage();
                return 2;
            }
            pl::Manifest m;
            const auto st = pl::read_pack(argv[2], argv[3], &m);
            std::printf("vjpack verified: tp=%u weights=%llu groups=%llu packed=%llu layout=%s\n", m.tp,
                        static_cast<unsigned long long>(st.weights), static_cast<unsigned long long>(st.groups),
                        static_cast<unsigned long long>(st.packed), pl::layout_hash(m).substr(0, 12).c_str());
            return 0;
        }
        const std::string source = argv[1], out = argv[2];
        // Every refusal below is a proposed plan, never a crash: report it as a refusal (exit 1).
        pl::PlanOptions po;
        bool tp_given = false, self_check = false;
        for (int i = 3; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
                return argv[++i];
            };
            if (a == "--tp") {
                po.tp = uint32_t(std::stoul(next()));
                tp_given = true;
            } else if (a == "--bw") {
                const std::string v = next();
                po.rank_bw.clear();
                size_t p = 0;
                for (;;) {
                    const size_t e = v.find(',', p);
                    po.rank_bw.push_back(std::stod(v.substr(p, e == std::string::npos ? std::string::npos : e - p)));
                    if (e == std::string::npos) break;
                    p = e + 1;
                }
            } else if (a == "--targets") {
                const std::string v = next();
                po.targets.clear();
                size_t p = 0;
                for (;;) {
                    const size_t e = v.find(',', p);
                    const std::string tok = v.substr(p, e == std::string::npos ? std::string::npos : e - p);
                    pl::Target t;
                    if (!pl::parse_target(tok, t)) throw std::runtime_error("unknown target " + tok);
                    po.targets.push_back(t);
                    if (e == std::string::npos) break;
                    p = e + 1;
                }
            } else if (a == "--self-check") {
                self_check = true;
            } else {
                usage();
                return 2;
            }
        }
        if (!tp_given) {
            usage();
            return 2;
        }
        vegajet::GgufFile f;
        if (!f.open(source)) throw std::runtime_error(f.error());
        auto m = pl::plan(f, po);
        pl::set_source_identity(m, f);
        if (self_check) {
            const auto st = pl::verify_against_source(source, m);
            std::printf("self-check: %llu groups, %llu packed bytes identical\n",
                        static_cast<unsigned long long>(st.groups), static_cast<unsigned long long>(st.packed));
        }
        const auto st = pl::write_pack(out, m, source);
        std::printf("wrote %s: tp=%u weights=%llu groups=%llu packed=%llu bytes=%llu layout=%s\n", out.c_str(), m.tp,
                    static_cast<unsigned long long>(st.weights), static_cast<unsigned long long>(st.groups),
                    static_cast<unsigned long long>(st.packed), static_cast<unsigned long long>(st.total),
                    pl::layout_hash(m).substr(0, 12).c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "vj_pack_write: %s\n", e.what());
        return 1;
    } catch (...) {
        std::fprintf(stderr, "vj_pack_write: refused (non-standard exception)\n");
        return 1;
    }
}
