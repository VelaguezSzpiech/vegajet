// SPDX-License-Identifier: AGPL-3.0-only
// VJ-304 AutoPack integration: the planner offers VJQ3_DOT8 / VJQ2_DOT8 on routed experts only when the
// source-byte placement does not fit, sizes every choice with the packed geometry, applies Q2 only in
// capacity mode, and refuses (rather than silently passing through) when a class cannot be packed.
#include "core/autopack/placement.hpp"
#include "core/json_lite.hpp"
#include "core/vj_error.hpp"
#include "cli/reference_plan.hpp"
#include "tests/test_common.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

namespace v = vegajet;

namespace {
std::string save_model(const std::filesystem::path& dir, const std::vector<uint8_t>& bytes) {
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "model.GGUF").string();
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    VJ_CHECK(out.good());
    return path;
}
// ggml block geometry check helper: bytes of a 256-wide Q4_K row.
constexpr uint64_t q4k_row = 144;

struct Rig {
    std::string model;
    v::GgufFile file;
    v::HwProfile hw;
    v::planning::Plan decision;
};
void open(Rig& r) {
    VJ_CHECK(r.file.open(r.model));
    VJ_CHECK(!v::planning::inventory("mi50-16", r.hw));
    r.decision.prediction = v::planning::Prediction{};
}
// Overflow by exactly one byte (plus `extra`) without touching the shard split: the capacity stays a
// realistic 2 GB and the reserve absorbs the difference, so only the capacity check can fail.
struct Tight {
    v::HwProfile hw;
    v::pack::PlacementOptions options;
};
Tight squeeze(const Rig& rig, const v::pack::Placement& base, const v::pack::PlacementOptions& o,
              uint64_t extra) {
    Tight t{rig.hw, o};
    t.hw.gpus[0].vram_bytes = 2000000000ull;
    const uint64_t fixed = base.cards[0].total - base.cards[0].reserve;  // weights + KV + act + workspace
    VJ_CHECK(t.hw.gpus[0].vram_bytes > fixed);
    t.options.reserve = t.hw.gpus[0].vram_bytes - fixed + 1 + extra;
    return t;
}
}  // namespace

int main() {
    const auto dir = std::filesystem::current_path() / ("vj304-" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    // hidden 256, 1 layer, 4 experts, 64 rows per expert, Q4_K expert trunk (144 B / 256 weights).
    vjtest::GgufWriter w;
    w.kv_str("general.architecture", "llama");
    w.kv_u32("llama.block_count", 1);
    w.kv_u32("llama.embedding_length", 256);
    w.kv_u32("llama.attention.head_count", 8);
    w.kv_u32("llama.attention.head_count_kv", 4);
    w.kv_u32("llama.expert_count", 4);
    w.kv_u32("llama.expert_used_count", 1);
    w.tensor("token_embd.weight", {256, 64}, 1, std::vector<uint8_t>(32768));
    w.tensor("blk.0.attn_q.weight", {256, 64}, 8, std::vector<uint8_t>(17408));
    w.tensor("blk.0.ffn_up.weight", {256, 64}, 1, std::vector<uint8_t>(32768));
    w.tensor("blk.0.ffn_down_exps.weight", {256, 64, 4}, 12, std::vector<uint8_t>(4 * 64 * q4k_row));
    w.tensor("blk.0.attn_norm.weight", {256}, 0, std::vector<uint8_t>(1024));
    w.tensor("output.weight", {256, 64}, 1, std::vector<uint8_t>(32768));
    Rig rig;
    rig.model = save_model(dir, w.build());
    open(rig);
    v::pack::PlacementOptions o;
    o.context = 257;
    o.batch = 1;
    const auto base = v::pack::place(rig.file, rig.hw, rig.decision, o);
    VJ_CHECK(base.fits && base.cards.size() == 1);
    // Source bytes: 32768 + 17408 + 32768 + 4*64*144 + 1024 + 32768.
    const uint64_t source_experts = 4 * 64 * q4k_row;
    VJ_CHECK(base.cards[0].weights == 32768 + 17408 + 32768 + source_experts + 1024 + 32768);
    VJ_CHECK(base.cards[0].weights == 153600);

    // --- 1. Nothing is repacked while the source layout fits -----------------------------------------
    {
        const auto idle = v::pack::plan_sub4(base, v::pack::Sub4Mode::Q3);
        VJ_CHECK(!idle.tight && !idle.applied && idle.choices.empty());
        VJ_CHECK(idle.fits && idle.cards.size() == base.cards.size());  // reports the source picture
        VJ_CHECK(idle.error.find("already fits") != std::string::npos);
        VJ_CHECK(idle.table().find("source bytes fit: yes") != std::string::npos);
        const auto off = v::pack::plan_sub4(base, v::pack::Sub4Mode::Off);
        VJ_CHECK(!off.applied && off.error.find("disabled") != std::string::npos);
    }

    // --- 2. Tight by one byte: Q3 on routed experts fits, other classes keep their bytes ---------------
    const auto tight = squeeze(rig, base, o, 0);
    const auto overflow = v::pack::place(rig.file, tight.hw, rig.decision, tight.options);
    VJ_CHECK(!overflow.fits && overflow.error.find("overflow 1 bytes") != std::string::npos);
    const auto q3 = v::pack::plan_sub4(overflow, v::pack::Sub4Mode::Q3);
    // Row geometry, computed here by hand: 256/32*3 words of codes + 256/64 words of metadata.
    const uint64_t q3_row = 256 / 32 * 3 * 4 + 256 / 64 * 4;   // 112 B
    const uint64_t q2_row = 256 / 32 * 2 * 4 + 256 / 64 * 4;   // 80 B
    VJ_CHECK(q3_row == 112 && q2_row == 80);
    const uint64_t q3_expert = 64 * q3_row + 16;  // guard words of one packed expert matrix
    VJ_CHECK(q3.tight && q3.fits && q3.applied && !q3.capacity_mode);
    VJ_CHECK(q3.choices.size() == 4);
    for (const auto& c : q3.choices) {
        VJ_CHECK(c.tensor == "blk.0.ffn_down_exps.weight" && c.role == "experts");
        VJ_CHECK(c.format == "VJ_Q3_DOT8" && c.bits == 3 && c.group == 64);
        VJ_CHECK(c.source_bytes == 64 * q4k_row && c.planned_bytes == q3_expert);
    }
    VJ_CHECK(q3.saved_bytes == 4 * (64 * q4k_row - q3_expert));
    VJ_CHECK(q3.cards[0].weights == 32768 + 17408 + 32768 + 4 * q3_expert + 1024 + 32768);
    VJ_CHECK(q3.cards[0].weights == 145472);
    VJ_CHECK(q3.cards[0].kv == base.cards[0].kv && q3.cards[0].total <= q3.cards[0].capacity);
    VJ_CHECK(q3.cards[0].total == q3.cards[0].weights + q3.cards[0].kv + q3.cards[0].activations +
                                       q3.cards[0].workspace + q3.cards[0].reserve);
    const auto text = q3.table();
    VJ_CHECK(text.find("VJ_Q3_DOT8") != std::string::npos);
    VJ_CHECK(text.find("capacity mode") == std::string::npos);
    VJ_CHECK(text.find("saved bytes: " + std::to_string(q3.saved_bytes)) != std::string::npos);
    const auto json = q3.to_json();
    v::json::Value doc;
    VJ_CHECK(v::json::parse(json, doc));
    VJ_CHECK(doc.get("applied")->b && !doc.get("capacity_mode")->b);
    VJ_CHECK(doc.get("choices")->arr.size() == 4);
    VJ_CHECK(json.find("\"planned_bytes\":" + std::to_string(q3_expert)) != std::string::npos);
    // Every non-expert tensor kept its source bytes: only the expert entries moved.
    VJ_CHECK(json.find("\"role\":\"attention\"") == std::string::npos);

    // --- 3. Capacity mode: Q2 when even Q3 cannot close the gap ---------------------------------------
    const auto narrower = squeeze(rig, base, o, q3.saved_bytes);  // one byte more than Q3 can save
    const auto overflow2 = v::pack::place(rig.file, narrower.hw, rig.decision, narrower.options);
    VJ_CHECK(!overflow2.fits);
    const auto still_short = v::pack::plan_sub4(overflow2, v::pack::Sub4Mode::Q3);
    VJ_CHECK(!still_short.fits && !still_short.applied && still_short.choices.empty());
    VJ_CHECK(still_short.error.find("overflow") != std::string::npos &&
             still_short.error.find("VJ_Q3_DOT8") != std::string::npos);
    const auto q2 = v::pack::plan_sub4(overflow2, v::pack::Sub4Mode::Q2Capacity);
    const uint64_t q2_expert = 64 * q2_row + 16;
    VJ_CHECK(q2.fits && q2.applied && q2.capacity_mode);
    VJ_CHECK(q2.choices.size() == 4 && q2.choices[0].format == "VJ_Q2_DOT8" && q2.choices[0].bits == 2);
    VJ_CHECK(q2.choices[0].planned_bytes == q2_expert);
    VJ_CHECK(q2.cards[0].weights == 137280);
    VJ_CHECK(q2.saved_bytes > q3.saved_bytes);
    VJ_CHECK(q2.table().find("capacity mode") != std::string::npos);
    VJ_CHECK(q2.table().find("[capacity mode: quality floor relaxed]") != std::string::npos);

    // --- 4. Refusals: unpacksable geometry, undecodable source, non-capacity error --------------------
    {
        vjtest::GgufWriter narrow;
        narrow.kv_str("general.architecture", "llama");
        narrow.kv_u32("llama.block_count", 1);
        narrow.kv_u32("llama.embedding_length", 96);
        narrow.kv_u32("llama.attention.head_count", 8);
        narrow.kv_u32("llama.attention.head_count_kv", 4);
        narrow.kv_u32("llama.expert_count", 2);
        narrow.kv_u32("llama.expert_used_count", 1);
        narrow.tensor("token_embd.weight", {96, 8}, 1, std::vector<uint8_t>(1536));
        narrow.tensor("blk.0.attn_q.weight", {96, 8}, 1, std::vector<uint8_t>(1536));
        narrow.tensor("blk.0.ffn_up.weight", {96, 8}, 1, std::vector<uint8_t>(1536));
        narrow.tensor("blk.0.ffn_down_exps.weight", {96, 8, 2}, 1, std::vector<uint8_t>(3072));
        narrow.tensor("blk.0.attn_norm.weight", {96}, 0, std::vector<uint8_t>(384));
        narrow.tensor("output.weight", {96, 8}, 1, std::vector<uint8_t>(1536));
        Rig bad;
        bad.model = save_model(dir / "narrow", narrow.build());
        open(bad);
        const auto placed = v::pack::place(bad.file, bad.hw, bad.decision, o);
        VJ_CHECK(placed.fits);
        const auto squeezed = squeeze(bad, placed, o, 0);
        const auto tight_bad = v::pack::place(bad.file, squeezed.hw, bad.decision, squeezed.options);
        VJ_CHECK(!tight_bad.fits);
        const auto refused = v::pack::plan_sub4(tight_bad, v::pack::Sub4Mode::Q3);
        VJ_CHECK(!refused.fits && !refused.applied && refused.choices.empty());
        VJ_CHECK(refused.error.find("not a multiple of 64") != std::string::npos);
    }
    {
        // Q8_K has no CPU decoder: the planner must refuse, not plan an unbuildable pack.
        vjtest::GgufWriter undecodable;
        undecodable.kv_str("general.architecture", "llama");
        undecodable.kv_u32("llama.block_count", 1);
        undecodable.kv_u32("llama.embedding_length", 256);
        undecodable.kv_u32("llama.attention.head_count", 8);
        undecodable.kv_u32("llama.attention.head_count_kv", 4);
        undecodable.kv_u32("llama.expert_count", 2);
        undecodable.kv_u32("llama.expert_used_count", 1);
        undecodable.tensor("token_embd.weight", {256, 8}, 1, std::vector<uint8_t>(4096));
        undecodable.tensor("blk.0.attn_q.weight", {256, 8}, 1, std::vector<uint8_t>(4096));
        undecodable.tensor("blk.0.ffn_up.weight", {256, 8}, 1, std::vector<uint8_t>(4096));
        undecodable.tensor("blk.0.ffn_down_exps.weight", {256, 8, 2}, 15, std::vector<uint8_t>(2 * 8 * 292));
        undecodable.tensor("blk.0.attn_norm.weight", {256}, 0, std::vector<uint8_t>(1024));
        undecodable.tensor("output.weight", {256, 8}, 1, std::vector<uint8_t>(4096));
        Rig bad;
        bad.model = save_model(dir / "q8k", undecodable.build());
        open(bad);
        const auto placed = v::pack::place(bad.file, bad.hw, bad.decision, o);
        VJ_CHECK(placed.fits);
        const auto squeezed = squeeze(bad, placed, o, 0);
        const auto tight_bad = v::pack::place(bad.file, squeezed.hw, bad.decision, squeezed.options);
        VJ_CHECK(!tight_bad.fits);
        const auto refused = v::pack::plan_sub4(tight_bad, v::pack::Sub4Mode::Q3);
        VJ_CHECK(!refused.applied && refused.error.find("no CPU decoder") != std::string::npos);
    }

    // --- 5. Host / cut experts keep the disk format ---------------------------------------------------
    {
        auto hosted = rig.decision;
        hosted.host_experts = {{0, 2}};
        const auto placed = v::pack::place(rig.file, rig.hw, hosted, o);
        VJ_CHECK(placed.fits && placed.ram_bytes == 64 * q4k_row);
        const auto squeezed = squeeze(rig, placed, o, 0);
        const auto tight_hosted = v::pack::place(rig.file, squeezed.hw, hosted, squeezed.options);
        VJ_CHECK(!tight_hosted.fits);
        size_t on_card = 0;
        for (const auto& s : tight_hosted.slices)
            if (s.role == "experts" && s.rank >= 0) ++on_card;
        const auto plan = v::pack::plan_sub4(tight_hosted, v::pack::Sub4Mode::Q3);
        VJ_CHECK(on_card == 3 && plan.applied && plan.choices.size() == on_card);
        VJ_CHECK(plan.cards[0].weights == 153600 - 64 * q4k_row - 3 * (64 * q4k_row) + 3 * q3_expert);
    }

    // --- 6. Overflowing guard arithmetic cannot wrap --------------------------------------------------
    {
        v::pack::Placement broken = overflow;
        broken.error = "invalid KV dtype";
        const auto refused = v::pack::plan_sub4(broken, v::pack::Sub4Mode::Q3);
        VJ_CHECK(!refused.applied && refused.error.find("not a capacity overflow") != std::string::npos);
    }
    // --- 7. The plan CLI exposes the fallback (fits case: reported, never applied) --------------------
    {
        std::ostringstream capture;
        auto* previous = std::cout.rdbuf(capture.rdbuf());
        const auto rc = v::cli::run_reference_plan(
            "plan", {rig.model, "--cards", "mi50-16", "--context", "257", "--batch", "1", "--sub4", "q3", "--json"});
        std::cout.rdbuf(previous);
        VJ_CHECK(rc == 0);
        v::json::Value doc;
        VJ_CHECK(v::json::parse(capture.str(), doc));
        VJ_CHECK(doc.get("sub4") != nullptr && doc.get("sub4")->get("tight") != nullptr);
        VJ_CHECK(!doc.get("sub4")->get("applied")->b);
        VJ_CHECK(capture.str().find("already fits") != std::string::npos);
        bool refused = false;
        try { v::cli::run_reference_plan("plan", {rig.model, "--cards", "mi50-16", "--sub4", "q9"}); }
        catch (const v::Error&) { refused = true; }
        VJ_CHECK(refused);
    }
    std::filesystem::remove_all(dir);
    std::puts("sub4 autopack: PASS");
    return 0;
}
