#!/bin/bash
# head_proof.sh   shows that full64 changes nothing at the last product and the final norm: for every list of a dry run the launches from the first "site head" on are built as whole, exact64 and full64
# from the same buffers, position and tag, and compared byte by byte (kernel, grid, group size, barrier, arguments). Plus the hash of the built code of these kernels. Works on a copy of the engine source, never on the engine of a run.
set -euo pipefail
W=$(cd "$(dirname "$0")" && pwd); S=$(realpath $W/../src); R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/prefill/engine_v17; T=${1:?scratch folder}; mkdir -p $T/dump
python3 -I - $S/tools/hy41_prefill_engine.cpp $T/head_proof.cpp <<'P'
import sys
s = open(sys.argv[1]).read(); a = 'static std::vector<pf::Launch> prefill_list('; assert s.count(a) == 1
s = s.replace(a, 'static std::vector<pf::Launch> list_inner('); b = 'static uint32_t next_prefill_tag('; assert s.count(b) == 1
s = s.replace(b, '''static std::vector<pf::Launch> prefill_list(uint32_t c, uint32_t pos, uint32_t batch, uint32_t layers, float scale, uint32_t tag, bool all_logits, uint32_t rn, const CardWeights& w, const pf::ModelBuffers& b, const uint64_t peers[kCards], bool more = false) {
    const bool k[4] = {pf::relay_exchange, pf::dense_form, pf::products_form, pf::latents_form}; const auto put = [](bool r, bool d, bool p, bool l) { pf::relay_exchange = r, pf::dense_form = d, pf::products_form = p, pf::latents_form = l; };
    static const bool plant = std::getenv("HEAD_PLANT") != nullptr; static uint64_t lists = 0, all = 0, body = 0; static std::set<std::string> names;
    for (const bool logits : {false, true}) {
        std::vector<pf::Launch> x[3]; size_t at[3];
        for (int i = 0; i < 3; ++i) {
            const Form f = form_of(i == 0 ? 0u : i == 1 ? 13u : 15u); put(f.relay, f.dense, f.products, f.latents); x[i] = list_inner(c, pos, batch, layers, scale, tag, logits, rn, w, b, peers, false);
            at[i] = 0; while (at[i] < x[i].size() && std::string(x[i][at[i]].what) != "site head") ++at[i]; if (at[i] == x[i].size()) die("no head in the list");
        }
        if (plant) x[2].back().ka[8] ^= 1u;
        for (int i = 1; i < 3; ++i) {
            if (x[i].size() - at[i] != x[0].size() - at[0]) die("HEAD DIFFERS: number of launches");
            for (size_t j = 0; at[0] + j < x[0].size(); ++j) {
                const pf::Launch &p = x[0][at[0] + j], &q = x[i][at[i] + j]; if (p.kernel != q.kernel || p.gx != q.gx || p.gy != q.gy || p.block != q.block || p.barrier != q.barrier || p.bytes != q.bytes || std::memcmp(p.ka, q.ka, p.bytes) || std::string(p.what) != q.what) die("HEAD DIFFERS: " + std::string(i == 1 ? "exact64" : "full64") + " launch " + p.kernel + " " + p.what);
                names.insert(std::string(p.kernel) + " (" + p.what + ")"); ++all;
            }
        }
        ++lists; body += x[1].size() != x[2].size();
    }
    put(k[0], k[1], k[2], k[3]); std::printf("HEADPROOF card %u pos %u: %llu lists, %llu launches from the first site head on equal in whole, exact64 and full64; kernels:", c, pos, (unsigned long long)lists, (unsigned long long)all); for (const auto& n : names) std::printf(" %s", n.c_str()); std::printf("\\n");
    return list_inner(c, pos, batch, layers, scale, tag, all_logits, rn, w, b, peers, more);
}
''' + b)
open(sys.argv[2], 'w').write(s)
P
I="-I$S -I$O/cmake/generated -I$S/include -I/usr/include/libdrm"; $R/heavy.sh g++ -std=c++20 -O1 -w $I -DVJ_DECODE_CODE=\"$(python3 -B $W/decode_stamp.py $S)\" -c $T/head_proof.cpp -o $T/head_proof.o
g++ -o $T/head_proof $T/head_proof.o $O/obj/{gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl
STATE=$T/state DEC=$T/dec BUDGET=1000; . $W/engine_args17.sh; ARMTOK=1920; for a in "arms --arm-list whole,exact64,full64" "tool --full64"; do set -- $a; engine_args 64 $1 $T/dump ${@:2}; echo "== $a"; $R/light.sh timeout 300 $T/head_proof --dry "${A[@]}" > $T/hp.log 2>&1 || { tail -3 $T/hp.log; exit 1; }; grep HEADPROOF $T/hp.log | tail -1; grep -o 'DRY PASS' $T/hp.log; done
HEAD_PLANT=1 $R/light.sh timeout 300 $T/head_proof --dry "${A[@]}" > $T/hp2.log 2>&1 && { echo "planted change NOT seen"; exit 1; } || grep 'HEAD DIFFERS' $T/hp2.log | sed 's/^/planted: /'
echo "one build for all arms: engine $(cut -c1-16 <(sha256sum $O/hy41_prefill_engine)), modules:"; for k in $(grep HEADPROOF $T/hp.log | tail -1 | grep -o 'vj_hy41_pre[a-z0-9_]*' | sort -u); do grep -l "$k" $O/mod/*.hsaco | while read f; do echo "$k in $(basename $f) $(sha256sum $f | cut -c1-16)"; done; done
