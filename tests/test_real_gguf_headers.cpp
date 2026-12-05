// SPDX-License-Identifier: AGPL-3.0-only
// Read-only validation of the universal path against real GGUF files (headers only; no tensor payload is read
// and nothing touches a GPU). Paths come from the environment so no machine path is committed:
//   VJ_REAL_GGUF_QWEN4EXP   first shard of a qwen4exp model (Qwen3.8-Flash-Next)
//   VJ_REAL_GGUF_HY4        first shard of an hy_v4_flash model (HY4-Flash)
//   VJ_REAL_GGUF_DFLASH     a dflash draft GGUF
//   VJ_REAL_GGUF_ENGRAM     an Engram / PLE table-only shard
// Each unset variable skips its case; with none set the test reports SKIP (ctest exit 77).
#include "core/gguf_reader.hpp"
#include "core/universal_executor.hpp"
#include "models/model_blueprints.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

int failures = 0, ran = 0;

void check(bool ok, const char* what, const std::string& detail = std::string()) {
    if (!ok) ++failures;
    std::printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", what, detail.empty() ? "" : " -- ", detail.c_str());
}

const char* env(const char* k) {
    const char* v = std::getenv(k);
    return v && *v ? v : nullptr;
}

constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;

void model(const char* var, const char* want_blueprint, const char* want_pretok) {
    const char* path = env(var);
    if (!path) return;
    ++ran;
    std::printf("== %s\n", var);
    vegajet::GgufFile f;
    std::string err;
    check(vegajet::open_split_set(path, f, &err), "every shard opens and joins", err);
    if (!err.empty()) return;
    std::printf("   %zu tensors across %u shard(s)\n", f.tensors().size(), f.split_count());
    vegajet::blueprint::Description d;
    check(vegajet::blueprint::describe(f, d, &err), "the blueprint describes it", err);
    if (!err.empty()) return;
    check(d.blueprint == want_blueprint, "blueprint", d.blueprint);
    const auto tc = vegajet::blueprint::check_tensors(f, d);
    check(tc.ok() && tc.unexpected == 0 && tc.present == f.tensors().size(), "the tensor map matches every real tensor",
          std::to_string(tc.present) + " present, " + std::to_string(tc.missing_required) + " missing, " +
              std::to_string(tc.bad_shape) + " misshapen, " + std::to_string(tc.unexpected) + " unexpected" +
              (tc.problems.empty() ? "" : "; first: " + tc.problems.front()));
    for (size_t i = 0; i < tc.problems.size() && i < 8; ++i) std::printf("   problem: %s\n", tc.problems[i].c_str());
    vegajet::ops::ModelDesc m;
    std::vector<std::string> notes;
    check(vegajet::blueprint::lower(d, m, notes, &err), "it lowers to ModelDesc", err);
    for (const auto& n : d.notes) std::printf("   describe note: %s\n", n.c_str());
    for (const auto& n : notes) std::printf("   lowering note: %s\n", n.c_str());
    for (const auto& t : d.tables)
        std::printf("   host table %s: %llu rows x %u (%s)\n", t.tensor.c_str(), (unsigned long long)t.rows, t.row_elems,
                    t.purpose.c_str());

    for (uint32_t tp : {1u, 3u}) {
        vegajet::universal::ExecutorOptions o;
        o.artifact = path;
        o.tp = tp;
        o.vram_budget_bytes = 30 * kGiB;
        auto ex = vegajet::universal::open_executor(o, &err);
        check(ex != nullptr, ("open_executor tp=" + std::to_string(tp)).c_str(), err);
        if (!ex) continue;
        check(ex->pretokenizer() == want_pretok, "pre-tokenizer", ex->pretokenizer());
        const auto& fd = ex->formats();
        std::printf("   tp=%u budget 30 GiB/GPU: %s; dense %.2f GiB, experts %.2f GiB (%s), total %.2f GiB\n", tp,
                    ex->ok() ? "ADMITTED" : "REFUSED", fd.dense_bytes / double(kGiB), fd.expert_bytes / double(kGiB),
                    vegajet::quant::native_format_name(fd.expert), fd.total_bytes / double(kGiB));
        if (!fd.expert_note.empty()) std::printf("   note: %s\n", fd.expert_note.c_str());
        if (!ex->ok()) std::printf("   refusal: %s\n", ex->refusal().describe().c_str());
    }
}

void draft() {
    const char* path = env("VJ_REAL_GGUF_DFLASH");
    if (!path) return;
    ++ran;
    std::printf("== VJ_REAL_GGUF_DFLASH\n");
    vegajet::GgufFile f;
    std::string err;
    check(f.open(path), "it opens", f.error());
    vegajet::blueprint::DraftDesc dd;
    check(vegajet::blueprint::describe_draft(f, dd, &err), "describe_draft", err);
    std::string targets;
    for (uint32_t t : dd.target_layers) targets += std::to_string(t) + " ";
    std::printf("   %s: %u layers, d %u, %u experts top-%u ff %u, block %u, targets [%s], confidence %d, expert type %u, "
                "experts %.2f GiB of %.2f GiB\n",
                dd.arch.c_str(), dd.n_layers, dd.d_model, dd.n_experts, dd.top_k, dd.expert_ff, dd.block_size,
                targets.c_str(), dd.confidence_head, dd.expert_type, dd.expert_bytes / double(kGiB),
                dd.total_bytes / double(kGiB));
    vegajet::universal::ExecutorOptions o;
    o.artifact = path;
    o.vram_budget_bytes = 30 * kGiB;
    auto ex = vegajet::universal::open_executor(o, &err);
    check(!ex && err.find("draft model") != std::string::npos, "a draft is refused as a standalone model", err);
}

void table_shard() {
    const char* path = env("VJ_REAL_GGUF_ENGRAM");
    if (!path) return;
    ++ran;
    std::printf("== VJ_REAL_GGUF_ENGRAM\n");
    vegajet::GgufFile f;
    std::string err;
    check(f.open(path), "it opens", f.error());
    vegajet::blueprint::HostTableShard t;
    check(vegajet::blueprint::describe_table_shard(f, t, &err), "describe_table_shard", err);
    std::printf("   %s: %llu rows x %u, type %u, %.2f GiB, shard %u of %u\n", t.tensor.c_str(),
                (unsigned long long)t.rows, t.row_elems, t.type, t.bytes / double(kGiB), t.split_no + 1, t.split_count);
    vegajet::universal::ExecutorOptions o;
    o.artifact = path;
    o.vram_budget_bytes = 30 * kGiB;
    auto ex = vegajet::universal::open_executor(o, &err);
    check(!ex, "a table shard is refused as a model", err);
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    model("VJ_REAL_GGUF_QWEN4EXP", "qwen4exp", "qwen35");
    model("VJ_REAL_GGUF_HY4", "hy4-flash", "deepseek-v3");
    draft();
    table_shard();
    if (ran == 0) {
        std::printf("test_real_gguf_headers: SKIP (no VJ_REAL_GGUF_* path set)\n");
        return 77;
    }
    std::printf("test_real_gguf_headers: %d case(s), %d failure(s)\n", ran, failures);
    return failures ? 1 : 0;
}
