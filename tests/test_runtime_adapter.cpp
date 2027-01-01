// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/runtime_adapter.hpp"

#include "core/autopack/cache.hpp"
#include "core/autopack/placement.hpp"
#include "core/kv_ship.hpp"
#include "core/transport/roce_transport.hpp"
#include "tests/fake_verbs.hpp"
#include "tests/test_common.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

bool contains_substr(const std::vector<std::string>& items, const std::string& needle) {
    for (const auto& s : items) {
        if (s.find(needle) != std::string::npos) return true;
    }
    return false;
}

vegajet::runtime::LoadPlanRequest make_req(std::string model_path,
                                           std::string backend_name,
                                           uint32_t tp,
                                           std::vector<std::string> features,
                                           std::string vk_spec = {}) {
    vegajet::runtime::LoadPlanRequest r;
    r.model_path = std::move(model_path);
    r.backend_name = std::move(backend_name);
    r.tp = tp;
    r.requested_features = std::move(features);
    r.vulkan_device_spec = std::move(vk_spec);
    return r;
}

std::string build_sample_llama_moe_gguf(const std::filesystem::path& path) {
    vjtest::GgufWriter w;
    w.kv_str("general.architecture", "llama");
    w.kv_u32("llama.block_count", 1);
    w.kv_u32("llama.embedding_length", 256);
    w.kv_u32("llama.attention.head_count", 8);
    w.kv_u32("llama.attention.head_count_kv", 4);
    w.kv_u32("llama.expert_count", 4);
    w.kv_u32("llama.expert_used_count", 1);
    w.tensor("token_embd.weight", {256, 64}, 1, std::vector<uint8_t>(32768, 0x01));
    w.tensor("blk.0.attn_q.weight", {256, 64}, 8, std::vector<uint8_t>(17408, 0x02));
    w.tensor("blk.0.ffn_up.weight", {256, 64}, 1, std::vector<uint8_t>(32768, 0x03));
    w.tensor("blk.0.ffn_down_exps.weight", {256, 64, 4}, 12, std::vector<uint8_t>(4 * 64 * 144, 0x04));
    w.tensor("blk.0.attn_norm.weight", {256}, 0, std::vector<uint8_t>(1024, 0x05));
    w.tensor("output.weight", {256, 64}, 1, std::vector<uint8_t>(32768, 0x06));

    const auto bytes = w.build();
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    require(out.good(), "failed to write sample GGUF");
    return path.string();
}

} // namespace

int main() {
    const auto tmp_dir = std::filesystem::temp_directory_path() /
                         ("vj_runtime_adapter_test_" + std::to_string(::getpid()));
    std::filesystem::create_directories(tmp_dir);

    try {
        using namespace vegajet::features;
        using namespace vegajet::runtime;
        namespace pp = vegajet::transport::pp;

        // 1. Canonical singleton pre-registers concrete non-stub hooks for all 6 unwired features.
        const RuntimeAdapter& canonical = RuntimeAdapter::instance();
        const std::vector<std::string> required_hooks = {
            "VJ-201", "VJ-304", "VJ-306", "VJ-309", "VJ-400", "VJ-402"
        };
        for (const auto& id : required_hooks) {
            const auto hook = canonical.find_hook(id);
            require(hook.has_value(), "builtin concrete hook must be registered for all 6 features");
            require(hook->feature_id == id, "hook feature_id matches");
            require(!hook->is_stub, "builtin hook is concrete (is_stub == false)");
        }
        require(canonical.find_hook("vj-400").has_value(), "case-insensitive hook lookup");
        require(!canonical.find_hook("VJ-999").has_value(), "missing hook returns nullopt");

        // A combined probe supplies the diagnostic once, without an extra describe callback or repeated I/O.
        {
            RuntimeAdapter counter(vegajet::features::FeatureRegistry::instance(), RuntimeAdapter::InitMode::Empty);
            unsigned probes = 0;
            require(counter.register_hook({"VJ-201", HookStage::Load, false,
                [&](const LoadPlanRequest&, const vegajet::features::BackendDescriptor&) {
                    ++probes; return HookValidationResult{true, "", "one probe"};
                }, {}}), "register combined probe");
            auto checked = counter.resolve_plan(make_req("synthetic", "cpu", 1, {"VJ-201"}));
            require(checked.ok && checked.steps[0].description == "one probe" && probes == 1,
                    "combined validation and description runs once");
        }

        // 2. Stage ordering and successful resolution on CPU backend with synthetic path.
        LoadPlanRequest req;
        req.model_path = "weights/sample_shard.vjpack";
        req.backend_name = "cpu";
        req.tp = 2;
        req.requested_features = {"VJ-306", "VJ-402", "VJ-201", "VJ-304", "VJ-400"};

        const ResolvedLoadPlan plan = canonical.resolve_plan(req);
        require(plan.ok, "plan resolves cleanly for valid cpu request");
        require(plan.errors.empty(), "no errors on valid plan");
        require(plan.backend.name == "cpu", "resolved backend is cpu");
        require(plan.steps.size() == 5, "all 5 requested features present in plan");
        require(plan.warnings.empty(), "no stub warnings emitted when concrete hooks are wired");

        // Verify PreLoad -> Load -> Transport -> PostLoad ordering.
        require(plan.steps[0].feature_id == "VJ-304" && plan.steps[0].stage == HookStage::PreLoad,
                "VJ-304 scheduled in PreLoad");
        require(plan.steps[1].feature_id == "VJ-201" && plan.steps[1].stage == HookStage::Load,
                "VJ-201 scheduled in Load");
        require(plan.steps[2].feature_id == "VJ-400" && plan.steps[2].stage == HookStage::Load,
                "VJ-400 scheduled in Load");
        require(plan.steps[3].feature_id == "VJ-402" && plan.steps[3].stage == HookStage::Transport,
                "VJ-402 scheduled in Transport");
        require(plan.steps[4].feature_id == "VJ-306" && plan.steps[4].stage == HookStage::PostLoad,
                "VJ-306 scheduled in PostLoad");

        // 2b. Real on-disk GGUF validation for VJ-201, VJ-304, VJ-400, VJ-402, VJ-306.
        const std::string model_file = build_sample_llama_moe_gguf(tmp_dir / "sample_moe.GGUF");
        {
            LoadPlanRequest disk_req;
            disk_req.model_path = model_file;
            disk_req.backend_name = "cpu";
            disk_req.tp = 2;
            disk_req.requested_features = {"VJ-200", "VJ-201", "VJ-304", "VJ-306", "VJ-400", "VJ-402"};
            const ResolvedLoadPlan disk_plan = canonical.resolve_plan(disk_req);
            require(disk_plan.ok, "real GGUF plan resolves cleanly");
            require(disk_plan.steps.size() == 6, "all 6 steps resolved for real GGUF");
            bool saw_placement = false, saw_probed_row = false, saw_manifest = false;
            for (const auto& st : disk_plan.steps) {
                if (st.feature_id == "VJ-201" && st.description.find("slices=") != std::string::npos) {
                    saw_placement = true;
                }
                if (st.feature_id == "VJ-400" && st.description.find("probed_row_bytes=") != std::string::npos) {
                    saw_probed_row = true;
                }
                if (st.feature_id == "VJ-402" && st.description.find("manifest=48B") != std::string::npos) {
                    saw_manifest = true;
                }
            }
            require(saw_placement, "VJ-201 inspected real GGUF placement");
            require(saw_probed_row, "VJ-400 probed real file via WeightLoader");
            require(saw_manifest, "VJ-402 validated 48B kv_ship manifest");
        }

        // 2c. Real .vjpack write + verify (and fail-closed on corruption).
        {
            const std::string vjpack_path = (tmp_dir / "sample.vjpack").string();
            vegajet::GgufFile f;
            require(f.open(model_file), "open sample GGUF for vjpack");
            vegajet::HwProfile hw;
            require(!vegajet::planning::inventory("mi50-32:2", hw), "inventory mi50-32:2");
            vegajet::pack::cache::Pack pack;
            pack.identity.model_hash = vegajet::pack::cache::model_identity(f);
            pack.identity.hardware_hash = vegajet::pack::cache::hardware_identity(hw);
            pack.identity.plan_json = "{\"tp\":2}";
            pack.identity.planner_version = vegajet::pack::cache::kPlannerVersion;
            pack.placement_json = "{\"fits\":true}";
            pack.identity.placement_hash = vegajet::pack::cache::digest(pack.placement_json);
            pack.ranks.push_back({vegajet::pack::cache::digest("rank0"), "gfx906", {1, 2, 3, 4}});
            pack.ranks.push_back({vegajet::pack::cache::digest("rank1"), "gfx906", {5, 6, 7, 8}});
            vegajet::pack::cache::write(vjpack_path, pack);

            auto vp_req = make_req(vjpack_path, "cpu", 2, {"VJ-201"});
            const auto vp_plan = canonical.resolve_plan(vp_req);
            require(vp_plan.ok && vp_plan.steps.size() == 1, "valid .vjpack resolves cleanly");
            require(vp_plan.steps[0].description.find("vjpack verified (ranks=2") != std::string::npos,
                    "VJ-201 verified .vjpack rank count");

            vp_req.tp = 3;
            require(!canonical.resolve_plan(vp_req).ok, "v2 cache rank mismatch refused");
            vp_req.tp = 2;

            // Corrupt the .vjpack payload and verify VJ-201 fails closed.
            std::fstream corrupt(vjpack_path, std::ios::in | std::ios::out | std::ios::binary);
            corrupt.seekp(32, std::ios::beg);
            char b = 0;
            corrupt.read(&b, 1);
            b ^= 0x5A;
            corrupt.seekp(32, std::ios::beg);
            corrupt.write(&b, 1);
            corrupt.close();

            const auto bad_vp = canonical.resolve_plan(vp_req);
            require(!bad_vp.ok, "corrupt .vjpack must fail closed");
            require(contains_substr(bad_vp.errors, "vjpack inspect failed"), "corrupt .vjpack diagnostic");
        }

        // 2d. VJ-400 rejects empty 0-byte file on disk.
        {
            const std::string empty_file = (tmp_dir / "empty.bin").string();
            {
                std::ofstream out(empty_file, std::ios::binary);
            }
            auto empty_req = make_req(empty_file, "cpu", 1, {"VJ-400"});
            const auto res = canonical.validate_request(empty_req);
            require(!res.ok, "VJ-400 empty file must fail closed");
            require(contains_substr(res.errors, "empty"), "VJ-400 empty file diagnostic");
        }

        // 2e. VJ-306 fails closed on invalid VEGAJET_PROMOTER env value.
        {
            setenv("VEGAJET_PROMOTER", "bogus_mode", 1);
            auto promo_req = make_req(model_file, "cpu", 1, {"VJ-306"});
            const auto res = canonical.validate_request(promo_req);
            unsetenv("VEGAJET_PROMOTER");
            require(!res.ok, "VJ-306 invalid VEGAJET_PROMOTER must fail closed");
            require(contains_substr(res.errors, "VEGAJET_PROMOTER"), "VJ-306 env diagnostic");
        }

        // 3. Fail-closed checks: blocked_hw, blocked_os, unknown feature, tp=0, missing model_path.
        {
            auto blocked_hw_req = make_req("weights/sample.vjpack", "cpu", 1, {"VJ-301"});
            const auto res = canonical.validate_request(blocked_hw_req);
            require(!res.ok, "blocked_hw feature must fail closed");
            require(contains_substr(res.errors, "blocked_hw"), "blocked_hw diagnostic present");
        }
        {
            auto blocked_os_req = make_req("weights/sample.vjpack", "cpu", 1, {"VJ-310"});
            const auto res = canonical.validate_request(blocked_os_req);
            require(!res.ok, "blocked_os feature must fail closed");
            require(contains_substr(res.errors, "blocked_os"), "blocked_os diagnostic present");
        }
        {
            auto unknown_feat_req = make_req("weights/sample.vjpack", "cpu", 1, {"VJ-9999"});
            const auto res = canonical.resolve_plan(unknown_feat_req);
            require(!res.ok && res.steps.empty(), "unknown feature fails closed with empty steps");
            require(contains_substr(res.errors, "unknown feature"), "unknown feature diagnostic");
        }
        {
            auto bad_tp_req = make_req("weights/sample.vjpack", "cpu", 0, {"VJ-304"});
            const auto res = canonical.validate_request(bad_tp_req);
            require(!res.ok, "tp=0 fails closed");
            require(contains_substr(res.errors, "tp=0"), "tp=0 diagnostic");
        }
        {
            auto missing_path_req = make_req("", "cpu", 1, {"VJ-201"});
            const auto res = canonical.validate_request(missing_path_req);
            require(!res.ok, "VJ-201 with empty model_path fails closed");
            require(contains_substr(res.errors, "model_path"), "model_path diagnostic");
        }
        {
            auto mismatched_vk_req = make_req("weights/sample.vjpack", "cpu", 1, {"VJ-309"});
            const auto res = canonical.validate_request(mismatched_vk_req);
            require(!res.ok, "VJ-309 on cpu backend fails closed");
            require(contains_substr(res.errors, "vulkan"), "VJ-309 backend mismatch diagnostic");
        }

        // 4. Isolated FeatureRegistry + RuntimeAdapter: unavailable backend, VJ-309 device selection.
        FeatureRegistry iso_reg(FeatureRegistry::InitMode::Defaults);
        iso_reg.register_backend({"vulkan", false, "no Vulkan ICD installed"});
        RuntimeAdapter iso_adapter(iso_reg, RuntimeAdapter::InitMode::Defaults);

        {
            auto unavail_backend = make_req("weights/sample.vjpack", "vulkan", 1, {"VJ-309"});
            const auto res = iso_adapter.resolve_plan(unavail_backend);
            require(!res.ok && res.steps.empty(), "unavailable backend fails closed");
            require(contains_substr(res.errors, "unavailable"), "unavailable backend diagnostic");
        }

        // Enable vulkan in isolated registry and verify concrete VJ-309 device selection.
        iso_reg.register_backend({"vulkan", true, "lavapipe test ICD"});
        {
            auto vk_req = make_req("weights/sample.vjpack", "vulkan", 1, {"VJ-309", "VJ-200"}, "llvmpipe");
            const auto vk_plan = iso_adapter.resolve_plan(vk_req);
            require(vk_plan.ok, "concrete VJ-309 + wired VJ-200 resolves on available vulkan");
            require(vk_plan.warnings.empty(), "no stub warnings with builtin concrete VJ-309");
            require(vk_plan.steps.size() == 2, "both VJ-309 and VJ-200 steps present");
            require(!vk_plan.steps[0].is_stub, "VJ-309 step is concrete");
            require(vk_plan.steps[0].description.find("device=llvmpipe") != std::string::npos,
                    "VJ-309 selected requested Vulkan device");

            auto bad_vk_req = make_req("weights/sample.vjpack", "vulkan", 1, {"VJ-309"}, "99");
            const auto bad_vk = iso_adapter.resolve_plan(bad_vk_req);
            require(!bad_vk.ok, "out-of-range VJ_VK_DEVICE spec fails closed");
            require(contains_substr(bad_vk.errors, "device selection failed"), "VJ-309 selection diagnostic");
        }

        // 5. Empty adapter fails closed when unwired feature has no hook registered, then succeeds
        //    once register_builtin_adapters() is called.
        RuntimeAdapter empty_adapter(iso_reg, RuntimeAdapter::InitMode::Empty);
        require(!empty_adapter.register_hook({"", HookStage::Load, true, {}, {}}),
                "empty feature_id hook rejected");
        {
            auto no_hook_req = make_req("weights/sample.vjpack", "cpu", 1, {"VJ-400"});
            const auto res = empty_adapter.validate_request(no_hook_req);
            require(!res.ok, "unwired feature without hook fails closed");
            require(contains_substr(res.errors, "no runtime adapter hook"), "missing hook diagnostic");
            const auto roce_missing = empty_adapter.create_roce_transport({});
            require(!roce_missing.ok && !roce_missing.transport, "empty adapter has no RoCE factory");
        }
        empty_adapter.register_builtin_adapters();
        {
            auto wired_req = make_req("weights/sample.vjpack", "cpu", 1, {"VJ-400"});
            const auto res = empty_adapter.validate_request(wired_req);
            require(res.ok, "register_builtin_adapters wires empty adapter");
        }

        // 6. VJ-401 create_roce_transport() factory validation & end-to-end FakeVerbs frame transfer.
        {
            // Bad configs fail closed.
            RoceTransportRequest bad_mtu;
            bad_mtu.mtu = 123;
            require(!canonical.create_roce_transport(bad_mtu).ok, "invalid RoCE MTU fails closed");

            RoceTransportRequest bad_depth;
            bad_depth.ring_frames = 16;
            bad_depth.qp_depth = 8;
            require(!canonical.create_roce_transport(bad_depth).ok, "qp_depth < ring_frames fails closed");

            RoceTransportRequest bad_host;
            bad_host.host.clear();
            require(!canonical.create_roce_transport(bad_host).ok, "empty host fails closed");

            // End-to-end FakeVerbs pair via RuntimeAdapter::create_roce_transport().
            vjfake::FakeVerbs::Options opts;
            opts.active_mtu = 1024;
            auto verbs = std::make_shared<vjfake::FakeVerbs>(opts);

            RoceTransportRequest listen_req;
            listen_req.role = RoceEndpointRole::Listen;
            listen_req.mtu = 1024;
            listen_req.qp_depth = 8;
            listen_req.ring_frames = 4;
            listen_req.max_frame_bytes = 64 * 1024;
            listen_req.device = "fake_roce0";
            listen_req.stage = 0;
            listen_req.peer_stage = 1;
            listen_req.verbs = verbs;

            auto res_a = canonical.create_roce_transport(listen_req);
            require(res_a.ok && res_a.transport != nullptr, "RoCE listener created via factory");
            require(res_a.transport->kind() == vegajet::transport::Kind::Roce, "transport kind is Roce");
            require(res_a.transport->rank_count() == 2, "RoCE rank_count is 2");

            auto* roce_a = dynamic_cast<pp::RoceTransport*>(res_a.transport.get());
            require(roce_a != nullptr, "factory returns pp::RoceTransport");

            vegajet::status::Error err_a, err_b;
            std::thread ta([&] { err_a = roce_a->start(); });
            const auto bind_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
            while (roce_a->local_port() == 0 && !err_a && std::chrono::steady_clock::now() < bind_deadline) {
                std::this_thread::sleep_for(std::chrono::microseconds(500));
            }
            require(!err_a && roce_a->local_port() != 0, "RoCE listener bound ephemeral port");

            RoceTransportRequest conn_req = listen_req;
            conn_req.role = RoceEndpointRole::Connect;
            conn_req.port = roce_a->local_port();
            conn_req.stage = 1;
            conn_req.peer_stage = 0;

            auto res_b = canonical.create_roce_transport(conn_req);
            require(res_b.ok && res_b.transport != nullptr, "RoCE connector created via factory");
            auto* roce_b = dynamic_cast<pp::RoceTransport*>(res_b.transport.get());
            require(roce_b != nullptr, "connector is pp::RoceTransport");

            std::thread tb([&] { err_b = roce_b->start(); });
            ta.join();
            tb.join();
            require(!err_a && !err_b, "RoCE FakeVerbs handshake succeeded");

            pp::Frame tx;
            tx.kind = pp::FrameKind::Control;
            tx.payload = {'V', 'J', '4', '0', '1'};
            const auto sub = roce_a->send(tx);
            require(!sub.error, "RoCE send accepted");
            const auto wst = roce_a->wait(sub.ticket, std::chrono::seconds(2));
            require(wst.completion == vegajet::transport::Completion::Complete, "RoCE send completed");

            pp::Frame rx;
            const auto pst = roce_b->poll(rx, std::chrono::seconds(2));
            require(pst.completion == vegajet::transport::Completion::Complete && rx.payload == tx.payload,
                    "RoCE peer received exact frame payload");

            roce_a->stop();
            roce_b->stop();
        }

        // 7. End-to-end VJ-402 kv_ship roundtrip over loopback link.
        {
            pp::LoopbackConfig ca;
            ca.stage = 0;
            ca.peer_stage = 1;
            ca.ring_frames = 4;
            pp::LoopbackConfig cb = ca;
            cb.stage = 1;
            cb.peer_stage = 0;
            auto pair = pp::make_loopback_pair(ca, cb);

            vegajet::kvship::Geometry geo;
            geo.block_tokens = 4;
            geo.n_kv_heads = 2;
            geo.head_dim_k = 4;
            geo.head_dim_v = 4;
            const uint64_t pb = geo.page_bytes(0, 0, vegajet::kv::KvTier::F16);

            vegajet::kvship::PageStore src(2, pb);
            std::memset(src.page(0), 0xAB, pb);
            std::memset(src.page(1), 0xCD, pb);

            vegajet::kvship::Header hdr;
            hdr.request_id = 77;
            hdr.layer_first = 0;
            hdr.layer_last = 0;
            hdr.token_first = 0;
            hdr.token_count = 8;
            hdr.dtype = static_cast<uint32_t>(vegajet::kv::KvTier::F16);
            hdr.page_size = static_cast<uint32_t>(pb);
            hdr.n_pages = 2;

            vegajet::kvship::ShipStats ship_stats;
            std::string ship_err;
            require(vegajet::kvship::ship(*pair.first, src, {0, 1}, hdr, 2000, &ship_stats, &ship_err),
                    "VJ-402 kv_ship send succeeded");

            vegajet::prefix::BlockPool pool(4);
            vegajet::prefix::RadixCache cache(pool, 4, 0, false);
            vegajet::kvship::PageStore dst(4, pb);
            const std::vector<int32_t> tokens = {10, 11, 12, 13, 14, 15, 16, 17};
            vegajet::kvship::Header rx_hdr;
            std::vector<vegajet::prefix::BlockId> resident;
            require(vegajet::kvship::receive(*pair.second, geo, vegajet::kv::KvTier::F16, pool, cache, dst,
                                             tokens.data(), static_cast<uint32_t>(tokens.size()), 2000, &rx_hdr,
                                             &resident, &ship_err),
                    "VJ-402 kv_ship receive succeeded");
            require(resident.size() == 2, "VJ-402 imported 2 KV pages");
            require(std::memcmp(src.page(0), dst.page(static_cast<uint32_t>(resident[0])), pb) == 0 &&
                    std::memcmp(src.page(1), dst.page(static_cast<uint32_t>(resident[1])), pb) == 0,
                    "VJ-402 shipped KV pages match byte-for-byte");
        }

        // 8. JSON serialization checks.
        const std::string adapter_json = canonical.to_json();
        require(adapter_json.find("\"schema\":\"vegajet.runtime_adapter.v1\"") != std::string::npos,
                "adapter json schema");
        for (const auto& id : required_hooks) {
            require(adapter_json.find("\"" + id + "\"") != std::string::npos,
                    "adapter json lists all builtin hooks");
        }
        const std::string plan_json = RuntimeAdapter::plan_to_json(plan);
        require(plan_json.find("\"schema\":\"vegajet.load_plan.v1\"") != std::string::npos,
                "plan json schema");
        require(plan_json.find("\"ok\":true") != std::string::npos, "plan json ok=true");
        require(plan_json.find("\"stage\":\"transport\"") != std::string::npos, "plan json stage");

        std::filesystem::remove_all(tmp_dir);
        std::cout << "PASS: concrete runtime adapter hooks (VJ-201/304/306/309/400/402), VJ-401 RoCE factory, "
                     "fail-closed validation, stage ordering, and JSON\n";
        return 0;
    } catch (const std::exception& e) {
        std::filesystem::remove_all(tmp_dir);
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
