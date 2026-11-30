// SPDX-License-Identifier: AGPL-3.0-only
// Debug logprob dump of the host sampler chain (core/sampler_stack.cpp, VEGAJET_LOGITS_DUMP): the JSONL shape
// eval/kld.py reads, the env knobs, that the recorded distribution equals the one n_logprobs returns, and that the
// dump is inert when the environment does not ask for it. Host-only: no GPU, no model file.
#include "core/sampler_stack.hpp"
#include "tests/test_common.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using namespace vegajet;

namespace {

const char* kPath = "test_sampler_logits_dump.jsonl";

// 64 strong candidates, then a flat tail far below them: a known top-1 (id 0) and a known order.
std::vector<float> make_logits(size_t n_vocab) {
    std::vector<float> logits(n_vocab, -200.0f);
    for (size_t i = 0; i < 64 && i < n_vocab; ++i) logits[i] = -0.5f * static_cast<float>(i);
    return logits;
}

std::vector<std::string> read_lines() {
    std::vector<std::string> lines;
    std::ifstream in(kPath);
    std::string line;
    while (std::getline(in, line)) lines.push_back(line);
    return lines;
}

std::vector<std::string> records() {
    std::vector<std::string> out;
    for (const auto& line : read_lines())
        if (!line.empty() && line[0] == '{') out.push_back(line);
    return out;
}

size_t count_entries(const std::string& record) {
    size_t n = 0, at = 0;
    const std::string needle = "\"token\":\"tok:";
    while ((at = record.find(needle, at)) != std::string::npos) { ++n; at += needle.size(); }
    return n;
}

int32_t field_int(const std::string& record, const std::string& key) {
    const std::string needle = "\"" + key + "\":";
    const size_t at = record.find(needle);
    VJ_CHECK(at != std::string::npos);
    return std::atoi(record.c_str() + at + needle.size());
}

// {id, logprob} of the i-th top entry.
void entry_at(const std::string& record, size_t index, int32_t& id, double& logprob) {
    const std::string needle = "{\"token\":\"tok:";
    size_t at = 0;
    for (size_t i = 0; i <= index; ++i) {
        at = record.find(needle, at);
        VJ_CHECK(at != std::string::npos);
        if (i < index) at += needle.size();  // past this entry's token prefix, so the next find skips it
    }
    at += needle.size();
    id = std::atoi(record.c_str() + at);
    const size_t lp = record.find("\"logprob\":", at);
    VJ_CHECK(lp != std::string::npos);
    logprob = std::atof(record.c_str() + lp + std::string("\"logprob\":").size());
}

}  // namespace

int main() {
    const size_t n_vocab = 4096;
    const auto logits = make_logits(n_vocab);
    std::remove(kPath);

    // 1. Greedy sample with the dump on: one JSON line, 20 top entries by default, top-1 is the argmax, and the
    //    record carries the chosen token so a reader never has to infer it.
    {
        VJ_CHECK(setenv("VEGAJET_LOGITS_DUMP", kPath, 1) == 0);
        sampling::StackParams p;
        p.temperature = 0.0f;
        p.top_k = 40;
        p.top_p = 1.0f;
        p.min_p = 0.0f;
        p.typical_p = 1.0f;
        p.n_logprobs = 0;  // the dump asks for its own top-k; the caller asked for none
        sampling::SamplerStack s(p);
        const auto res = s.sample(logits.data(), n_vocab);
        VJ_CHECK(res.id == 0);
        const auto recs = records();
        VJ_CHECK(recs.size() == 1);
        VJ_CHECK(recs[0].find("\"id\":\"pos000000\"") != std::string::npos);
        VJ_CHECK(field_int(recs[0], "chosen") == res.id);
        VJ_CHECK(count_entries(recs[0]) == 20);
        int32_t id = -1;
        double lp = 0.0;
        entry_at(recs[0], 0, id, lp);
        VJ_CHECK(id == 0);
        VJ_CHECK(lp < 0.0 && lp > -3.0);  // top-1 of a 4096-token distribution over 64 real candidates
        // Descending logprob order, and the ids are the 20 best logits in order.
        for (size_t i = 0; i < 20; ++i) {
            int32_t a = 0, b = 0;
            double la = 0.0, lb = 0.0;
            entry_at(recs[0], i, a, la);
            VJ_CHECK(a == static_cast<int32_t>(i));
            if (i > 0) {
                entry_at(recs[0], i - 1, b, lb);
                VJ_CHECK(la < lb);
            }
        }
        // The recorded distribution is the one the caller gets from n_logprobs: identical ids and logprobs. The
        // reference stack runs with the dump switched off, so it also shows the dump does not change the result
        // and that no record is written without the environment variable.
        sampling::StackParams ref_params = p;
        ref_params.n_logprobs = 20;
        VJ_CHECK(unsetenv("VEGAJET_LOGITS_DUMP") == 0);
        sampling::SamplerStack ref(ref_params);
        const auto ref_res = ref.sample(logits.data(), n_vocab);
        VJ_CHECK(records().size() == 1);
        VJ_CHECK(setenv("VEGAJET_LOGITS_DUMP", kPath, 1) == 0);
        VJ_CHECK(ref_res.top.size() == 20);
        for (size_t i = 0; i < 20; ++i) {
            int32_t id2 = -1;
            double lp2 = 0.0;
            entry_at(recs[0], i, id2, lp2);
            VJ_CHECK(id2 == ref_res.top[i].id);
            VJ_CHECK(std::fabs(static_cast<float>(lp2) - ref_res.top[i].logprob) <= 1e-6f);
        }
        // 2. A second position appends, with the next id (the file is a stream, not a rewrite).
        const auto res2 = s.sample(logits.data(), n_vocab);
        VJ_CHECK(res2.id == 0);
        const auto recs2 = records();
        VJ_CHECK(recs2.size() == 2);
        VJ_CHECK(recs2[1].find("\"id\":\"pos000001\"") != std::string::npos);
        // 3. Header: '#' comments only, so eval/kld.py's JSONL reader skips them.
        const auto lines = read_lines();
        VJ_CHECK(lines.size() == 5);
        for (size_t i = 0; i < 3; ++i) VJ_CHECK(!lines[i].empty() && lines[i][0] == '#');
    }

    // 4. VEGAJET_LOGITS_DUMP_TOPK bounds the record (clamped to 1..20) and a custom id prefix is honoured.
    {
        std::remove(kPath);
        VJ_CHECK(setenv("VEGAJET_LOGITS_DUMP_TOPK", "5", 1) == 0);
        VJ_CHECK(setenv("VEGAJET_LOGITS_DUMP_ID", "tok", 1) == 0);
        sampling::StackParams p;
        p.temperature = 0.0f;
        p.top_k = 40;
        p.top_p = 1.0f;
        p.min_p = 0.0f;
        sampling::SamplerStack s(p);
        s.sample(logits.data(), n_vocab);
        const auto recs = records();
        VJ_CHECK(recs.size() == 1);
        VJ_CHECK(recs[0].find("\"id\":\"tok000000\"") != std::string::npos);
        VJ_CHECK(count_entries(recs[0]) == 5);
        VJ_CHECK(setenv("VEGAJET_LOGITS_DUMP_TOPK", "99", 1) == 0);  // over the OpenAI top_logprobs maximum
        sampling::SamplerStack s2(p);
        std::remove(kPath);
        s2.sample(logits.data(), n_vocab);
        VJ_CHECK(count_entries(records().at(0)) == 20);
    }

    // 5. No environment, no file: the dump is inert (and the sampler still returns what it returned before).
    {
        std::remove(kPath);
        VJ_CHECK(unsetenv("VEGAJET_LOGITS_DUMP") == 0);
        sampling::StackParams p;
        p.temperature = 0.0f;
        p.n_logprobs = 0;
        sampling::SamplerStack s(p);
        const auto res = s.sample(logits.data(), n_vocab);
        VJ_CHECK(res.id == 0);
        VJ_CHECK(res.top.empty());
        std::ifstream probe(kPath);
        VJ_CHECK(!probe.good());
    }

    std::remove(kPath);
    std::printf("test_sampler_logits_dump: ok\n");
    return 0;
}
