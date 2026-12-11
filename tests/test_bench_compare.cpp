// SPDX-License-Identifier: AGPL-3.0-only
// `vegajet bench --compare` (VJ-219): the CPU comparison of two vegajet.bench.v1 scorecards. Synthetic records
// only: no file, no clock, no device, no sysfs.
#include "core/bench_json.hpp"
#include "tests/test_common.hpp"

#include <cstdio>
#include <string>

using namespace vegajet::benchjson;

namespace {
Record doc() {
    Record r;
    r.model = "mini.BIN";
    r.architecture = "qwen35moe";
    r.tp = 2;
    r.raw_tok_s = 100.0;
    r.prefill["pp512_w4a8"] = 1000.0;
    r.dot8_kld = 0.005;
    r.spill_bytes_max = 0;
    r.tmem_max_c = 55.0;
    r.parity_match = 32;
    r.parity_total = 32;
    r.parity_verdict = "PASS";
    Spec s;
    s.key = "mtp_k4";
    s.label = "MTP K=4";
    s.tok_s = 180.0;
    s.first_diff = -1;
    r.spec.push_back(s);
    return r;
}
bool has(const Comparison& c, const std::string& metric) {
    for (const auto& x : c.checks)
        if (x.metric == metric) return true;
    return false;
}
} // namespace

int main() {
    CompareLimits limits;
    const Comparison pass = compare(doc(), doc(), limits);
    VJ_CHECK(pass.ok);
    VJ_CHECK(has(pass, "throughput.raw_m1_tok_s"));
    VJ_CHECK(has(pass, "throughput.pp512_w4a8"));
    VJ_CHECK(has(pass, "kld.dot8_prefill_kld"));
    VJ_CHECK(pass.text().find("PASS") != std::string::npos);
    VJ_CHECK(pass.to_json().find("\"schema\":\"vegajet.bench.compare.v1\"") != std::string::npos);

    {   // a 3% throughput regression fails the 2% gate
        Record slow = doc();
        slow.raw_tok_s = 97.0;
        const Comparison c = compare(doc(), slow, limits);
        VJ_CHECK(!c.ok);
        VJ_CHECK(c.text().find("FAIL throughput.raw_m1_tok_s") != std::string::npos);
    }
    {   // a 1% regression passes
        Record near = doc();
        near.raw_tok_s = 99.0;
        VJ_CHECK(compare(doc(), near, limits).ok);
    }
    {   // a missing baseline metric in the candidate is a failure, not a skip
        Record missing = doc();
        missing.prefill.clear();
        VJ_CHECK(!compare(doc(), missing, limits).ok);
    }
    {   // quality and telemetry gates
        Record bad_kld = doc();
        bad_kld.dot8_kld = 0.05;
        VJ_CHECK(!compare(doc(), bad_kld, limits).ok);
        Record hot = doc();
        hot.tmem_max_c = 76.0;
        VJ_CHECK(!compare(doc(), hot, limits).ok);
        Record spilled = doc();
        spilled.spill_bytes_max = 4096;
        VJ_CHECK(!compare(doc(), spilled, limits).ok);
        Record diverged = doc();
        diverged.spec[0].first_diff = 17;
        VJ_CHECK(!compare(doc(), diverged, limits).ok);
    }
    {   // identity and RAS health
        Record other = doc();
        other.model = "other.BIN";
        VJ_CHECK(!compare(doc(), other, limits).ok);
        Record other_tp = doc();
        other_tp.tp = 3;
        VJ_CHECK(!compare(doc(), other_tp, limits).ok);
        Record ras = doc();
        GpuState g;
        g.id = "gpu0";
        RasBlock b;
        b.block = "umc";
        b.available = true;
        b.ue = 1;
        g.ras.push_back(b);
        ras.gpus_after.push_back(g);
        VJ_CHECK(!compare(doc(), ras, limits).ok);
    }
    // Thresholds are honoured: the same 3% drop passes when --max-drop 5 is asked for.
    {
        Record slow = doc();
        slow.raw_tok_s = 97.0;
        CompareLimits loose;
        loose.max_drop_pct = 5.0;
        VJ_CHECK(compare(doc(), slow, loose).ok);
    }
    // The same path on two synthetic JSON documents (no files, exactly what --compare reads).
    {
        const std::string base_json =
            R"({"schema":"vegajet.bench.v1","meta":{"model":"synthetic.BIN","tp":2},)"
            R"("throughput":{"raw_m1_tok_s":100.0},"spill":{"private_segment_bytes_max":0}})";
        const std::string close_json =
            R"({"schema":"vegajet.bench.v1","meta":{"model":"synthetic.BIN","tp":2},)"
            R"("throughput":{"raw_m1_tok_s":99.5},"spill":{"private_segment_bytes_max":0}})";
        const std::string slow_json =
            R"({"schema":"vegajet.bench.v1","meta":{"model":"synthetic.BIN","tp":2},)"
            R"("throughput":{"raw_m1_tok_s":90.0},"spill":{"private_segment_bytes_max":0}})";
        std::string why;
        Record base, close, slow;
        VJ_CHECK(from_json(base_json, base, &why));
        VJ_CHECK(from_json(close_json, close, &why));
        VJ_CHECK(from_json(slow_json, slow, &why));
        VJ_CHECK(compare(base, close, limits).ok);
        const Comparison bad = compare(base, slow, limits);
        VJ_CHECK(!bad.ok);
        VJ_CHECK(bad.to_json().find("\"ok\":false") != std::string::npos);
    }
    std::printf("test_bench_compare: OK\n");
    return 0;
}
