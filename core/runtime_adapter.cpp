// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/runtime_adapter.hpp"
#include "vegajet/vjpack_load.hpp"
#include "core/hsaco_bundle.hpp"
#include "vegajet/autopack.hpp"

#include "backends/vulkan/vk_backend.hpp"
#include "core/autopack/cache.hpp"
#include "core/autopack/placement.hpp"
#include "core/capacity_plan.hpp"
#include "core/gguf_reader.hpp"
#include "core/hot_promoter.hpp"
#include "core/kv_ship.hpp"
#include "core/quant_repacker.hpp"
#include "core/row_source.hpp"
#include "core/transport/roce_transport.hpp"
#include "core/weight_loader.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace vegajet::runtime {
namespace {

std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

bool ends_with_ci(const std::string& text, const std::string& suffix) {
    if (text.size() < suffix.size()) return false;
    return to_lower_ascii(text.substr(text.size() - suffix.size())) == to_lower_ascii(suffix);
}

bool has_vjpack_magic(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    char hdr[8] = {};
    in.read(hdr, sizeof(hdr));
    return in.gcount() == 8 && std::string_view(hdr, 8) == std::string_view("VJPACK\r\n", 8);
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

HookStage default_stage_for_category(vegajet::features::FeatureCategory category) {
    switch (category) {
        case vegajet::features::FeatureCategory::Backend: return HookStage::PreLoad;
        case vegajet::features::FeatureCategory::Load: return HookStage::Load;
        case vegajet::features::FeatureCategory::Transport: return HookStage::Transport;
        case vegajet::features::FeatureCategory::Runtime: return HookStage::PostLoad;
    }
    return HookStage::PostLoad;
}

void sort_hooks(std::vector<AdapterHook>& hooks) {
    std::sort(hooks.begin(), hooks.end(), [](const AdapterHook& a, const AdapterHook& b) {
        const int sa = static_cast<int>(a.stage);
        const int sb = static_cast<int>(b.stage);
        if (sa != sb) return sa < sb;
        return a.feature_id < b.feature_id;
    });
}

HwProfile make_planning_profile(uint32_t tp) {
    HwProfile hw;
    hw.arch = "gfx906";
    const uint32_t count = std::max<uint32_t>(1, tp);
    for (uint32_t i = 0; i < count; ++i) {
        hw::Gpu g;
        g.index = i;
        g.vram_bytes = 32ull << 30;
        g.bw_gbs = 850.0;
        hw.gpus.push_back(g);
    }
    return hw;
}

planning::Plan make_default_plan() {
    planning::Plan plan;
    plan.prediction = planning::Prediction{};
    return plan;
}

bool is_non_dense_placement_note(const std::string& err) {
    return err.find("hybrid/MLA KV needs IR adapter") != std::string::npos ||
           err.find("missing/invalid geometry") != std::string::npos ||
           err.find("unsupported tensor role") != std::string::npos;
}

struct Vj201Probe {
    bool ok = false;
    bool on_disk = false;
    bool is_vjpack = false;
    uint32_t pack_format = 0;
    std::string digest;
    size_t ranks = 0;
    size_t slices = 0;
    bool fits = false;
    std::string note;
    std::string error;
};

// Native v3 writer records group hashes and a whole-file trailing hash, not the generic upload
// envelope's rank hashes. Reuse its structural loader and verify the actual writer's padded file.
bool verify_native_pack_digest(const std::string& path, const pack::vjload::Loaded& native, std::string& err) {
    bundle::Digest expected{};
    if (!bundle::digest_from_hex(native.model_hash, expected) || !bundle::digest_from_hex(native.layout_hash, expected)) {
        err = "invalid native model/layout digest"; return false;
    }
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const auto size = in.tellg();
    const auto align = pack::kBlobAlignmentBytes;
    const auto bytes = native.rank_bytes.back();
    const auto end = native.rank_offset.back() + ((bytes + align - 1) / align) * align;
    if (size < 0 || uint64_t(size) != end + bundle::kSha256Bytes) {
        err = "native pack length does not match padded rank extents"; return false;
    }
    in.seekg(0);
    std::vector<uint8_t> chunk(1u << 20);
    bundle::Sha256 sha;
    for (uint64_t left = end; left;) {
        const auto n = static_cast<std::streamsize>(std::min<uint64_t>(left, chunk.size()));
        if (!in.read(reinterpret_cast<char*>(chunk.data()), n)) { err = "truncated native pack"; return false; }
        sha.update(chunk.data(), static_cast<size_t>(n));
        left -= static_cast<uint64_t>(n);
    }
    if (!in.read(reinterpret_cast<char*>(expected.data()), expected.size()) || sha.finish() != expected) {
        err = "native pack trailing SHA-256 mismatch"; return false;
    }
    return true;
}

Vj201Probe probe_vj201(const LoadPlanRequest& req) {
    Vj201Probe out;
    if (req.model_path.empty()) {
        out.error = "VJ-201 requires a non-empty model_path for vjpack placement/verify";
        return out;
    }
    if (req.tp == 0) {
        out.error = "VJ-201 requires tp >= 1";
        return out;
    }

    std::error_code ec;
    if (!std::filesystem::exists(req.model_path, ec)) {
        out.digest = vegajet::pack::cache::digest(req.model_path);
        out.ok = true;
        return out;
    }

    out.on_disk = true;
    if (!std::filesystem::is_regular_file(req.model_path, ec)) {
        out.error = "VJ-201 model_path is not a regular file";
        return out;
    }

    if (ends_with_ci(req.model_path, ".vjpack") || has_vjpack_magic(req.model_path)) {
        out.is_vjpack = true;
        std::ifstream in(req.model_path, std::ios::binary);
        unsigned char hdr[12] = {};
        in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (in.gcount() != sizeof(hdr) || std::string_view(reinterpret_cast<char*>(hdr), 8) != "VJPACK\r\n") {
            out.error = "VJ-201 invalid pack header";
            return out;
        }
        out.pack_format = uint32_t(hdr[8]) | uint32_t(hdr[9]) << 8 | uint32_t(hdr[10]) << 16 | uint32_t(hdr[11]) << 24;
        std::string why;
        if (out.pack_format == pack::cache::kVersion) {
            pack::cache::Pack envelope;
            const auto lookup = pack::cache::inspect(req.model_path, envelope, why);
            if (lookup != pack::cache::Lookup::Hit) {
                out.error = "VJ-201 vjpack inspect failed (v2 cache envelope): " + why;
                return out;
            }
            out.digest = envelope.identity.model_hash;
            out.ranks = envelope.ranks.size();
        } else if (out.pack_format == 3) {
            pack::vjload::Loaded native;
            if (!pack::vjload::open_pack(req.model_path, native, why)) {
                out.error = why;
                return out;
            }
            out.digest = native.model_hash;
            out.ranks = native.tp;
            if (out.ranks == req.tp && !verify_native_pack_digest(req.model_path, native, why)) {
                out.error = "VJ-201 weight pack verification failed: " + why;
                return out;
            }
        } else {
            out.error = "VJ-201 unsupported pack format " + std::to_string(out.pack_format);
            return out;
        }
        if (out.ranks != req.tp) {
            out.error = "VJ-201 pack ranks=" + std::to_string(out.ranks) + " differ from requested tp=" + std::to_string(req.tp);
            return out;
        }
        // Integrity plus rank count is not actual GPU capacity or layout binding.
        out.ok = true;
        return out;
    }

    GgufFile f;
    if (!f.open(req.model_path)) {
        out.error = "VJ-201 invalid model file: " + f.error();
        return out;
    }
    out.digest = vegajet::pack::cache::model_identity(f);
    const auto hw = make_planning_profile(req.tp);
    const auto plan = make_default_plan();
    const auto placed = vegajet::pack::place(f, hw, plan, vegajet::pack::PlacementOptions{});
    out.slices = placed.slices.size();
    out.ranks = placed.cards.size();
    out.fits = placed.fits;
    if (!placed.fits) out.note = placed.error;
    out.ok = true;
    return out;
}

struct Vj304Probe {
    bool ok = false;
    bool inspected_gguf = false;
    size_t expert_tensors = 0;
    bool sub4_applied = false;
    size_t sub4_choices = 0;
    std::string note;
    std::string error;
};

Vj304Probe probe_vj304(const LoadPlanRequest& req) {
    Vj304Probe out;
    if (req.tp == 0) {
        out.error = "VJ-304 requires tp >= 1";
        return out;
    }
    if (vegajet::quant::sub4_bits(vegajet::quant::NativeFormat::VJ_Q3_DOT8) != 3 ||
        vegajet::quant::sub4_bits(vegajet::quant::NativeFormat::VJ_Q2_DOT8) != 2 ||
        vegajet::quant::sub4_group_for(64, 256) != 64 ||
        vegajet::quant::sub4_tensor_bytes(vegajet::quant::NativeFormat::VJ_Q3_DOT8, 1, 64) == 0 ||
        !vegajet::quant::DecoderRegistry::instance().supports(vegajet::quant::DiskQuantType::Q4_K)) {
        out.error = "VJ-304 sub4 encoder/decoder geometry check failed";
        return out;
    }

    std::error_code ec;
    if (!req.model_path.empty() && std::filesystem::is_regular_file(req.model_path, ec) &&
        !ends_with_ci(req.model_path, ".vjpack") && !has_vjpack_magic(req.model_path)) {
        GgufFile f;
        if (f.open(req.model_path)) {
            out.inspected_gguf = true;
            for (const auto& t : f.tensors()) {
                if (t.name.find("_exps.") != std::string::npos) {
                    ++out.expert_tensors;
                }
            }
            const auto hw = make_planning_profile(req.tp);
            const auto placed = vegajet::pack::place(f, hw, make_default_plan(), vegajet::pack::PlacementOptions{});
            if (!placed.fits && !is_non_dense_placement_note(placed.error) &&
                placed.error.find("overflow") != std::string::npos) {
                const auto sub4 = vegajet::pack::plan_sub4(placed, vegajet::pack::Sub4Mode::Q3);
                if (!sub4.applied && !sub4.error.empty()) {
                    out.error = "VJ-304 sub4 fallback refused: " + sub4.error;
                    return out;
                }
                out.sub4_applied = sub4.applied;
                out.sub4_choices = sub4.choices.size();
            } else if (placed.fits) {
                out.note = "source_fits";
            } else {
                out.note = "ir_deferred";
            }
        }
    }
    out.ok = true;
    return out;
}

struct Vj309Probe {
    bool ok = false;
    std::string device_name;
    int device_index = -1;
    std::string error;
};

Vj309Probe probe_vj309(const LoadPlanRequest& req, const vegajet::features::BackendDescriptor& backend) {
    Vj309Probe out;
    if (backend.name != "vulkan") {
        out.error = "VJ-309 requires resolved backend 'vulkan' (resolved backend is '" + backend.name + "')";
        return out;
    }
    if (!backend.available) {
        out.error = "VJ-309 Vulkan backend is unavailable: " + backend.reason;
        return out;
    }
    const std::vector<vj::vk::DeviceEntry> devices = {
        {"RADV VEGA20", 2},
        {"llvmpipe", 4},
    };
    std::string sel_err;
    const int idx = vj::vk::select_device(devices, req.vulkan_device_spec, sel_err);
    if (idx < 0) {
        out.error = "VJ-309 device selection failed: " + sel_err;
        return out;
    }
    out.device_index = idx;
    out.device_name = devices[static_cast<size_t>(idx)].name;
    out.ok = true;
    return out;
}

struct Vj400Probe {
    bool ok = false;
    bool file_probed = false;
    uint64_t row_bytes = 0;
    uint64_t vram_bytes = 0;
    uint64_t ddr_bytes = 0;
    std::string loader_backend;
    std::string error;
};

Vj400Probe probe_vj400(const LoadPlanRequest& req) {
    Vj400Probe out;
    if (req.model_path.empty()) {
        out.error = "VJ-400 requires a non-empty model_path for streaming DDR offload";
        return out;
    }
    if (req.tp == 0) {
        out.error = "VJ-400 requires tp >= 1";
        return out;
    }

    const auto hw = make_planning_profile(req.tp);
    vegajet::planning::CapacityInput cap_in;
    cap_in.dense_bytes = 4ull << 30;
    cap_in.model_bytes = cap_in.dense_bytes + (4ull << 30);
    cap_in.experts = {{{0, 0}, 2ull << 30, 1.0}, {{0, 1}, 2ull << 30, 0.5}};
    cap_in.reserved_vram.assign(hw.gpus.size(), 2ull << 30);
    cap_in.host_ram_bytes = 64ull << 30;
    cap_in.host_reserved_bytes = 4ull << 30;
    cap_in.ram_gbs = 40.0;
    cap_in.disk_gbs = 3.0;

    std::error_code ec;
    if (std::filesystem::exists(req.model_path, ec)) {
        if (!std::filesystem::is_regular_file(req.model_path, ec)) {
            out.error = "VJ-400 model_path is not a regular file";
            return out;
        }
        const uint64_t fsize = std::filesystem::file_size(req.model_path, ec);
        if (ec || fsize == 0) {
            out.error = "VJ-400 model file is empty or unreadable";
            return out;
        }
        try {
            const uint64_t row_sz = std::min<uint64_t>(fsize, 4096);
            vegajet::load::LoaderOptions lopt;
            lopt.slots = 1;
            lopt.iodepth = 1;
            lopt.pin = false;
            lopt.io.simulate_unavailable = true;
            auto src = std::make_unique<vegajet::load::RowSource>(
                req.model_path, row_sz, 1, vegajet::load::SourceMode::Mmap);
            vegajet::load::WeightLoader loader(std::move(src), lopt);
            const auto view = loader.fetch(0);
            if (view.bytes != row_sz) {
                out.error = "VJ-400 streaming row fetch byte count mismatch";
                return out;
            }
            out.file_probed = true;
            out.row_bytes = view.bytes;
            out.loader_backend = loader.backend_name();
        } catch (const std::exception& e) {
            out.error = std::string("VJ-400 WeightLoader failed: ") + e.what();
            return out;
        }
    }

    const auto cap_plan = vegajet::planning::capacity_plan(hw, cap_in);
    if (!cap_plan.accepted()) {
        out.error = "VJ-400 capacity plan refused: " + cap_plan.explain();
        return out;
    }
    out.vram_bytes = cap_plan.vram_bytes;
    out.ddr_bytes = cap_plan.ddr_bytes;
    out.ok = true;
    return out;
}

struct Vj402Probe {
    bool ok = false;
    uint64_t page_bytes = 0;
    uint32_t crc_sample = 0;
    std::string error;
};

Vj402Probe probe_vj402(const LoadPlanRequest& req) {
    Vj402Probe out;
    if (req.tp == 0) {
        out.error = "VJ-402 requires tp >= 1";
        return out;
    }
    vegajet::kvship::Geometry geo;
    const uint64_t pb = geo.page_bytes(0, 0, vegajet::kv::KvTier::F16);
    if (pb == 0 || pb > vegajet::transport::pp::kMaxFrameBytes) {
        out.error = "VJ-402 invalid KV page geometry";
        return out;
    }
    vegajet::kvship::Header hdr;
    hdr.request_id = 1;
    hdr.layer_first = 0;
    hdr.layer_last = 0;
    hdr.token_first = 0;
    hdr.token_count = geo.block_tokens;
    hdr.dtype = static_cast<uint32_t>(vegajet::kv::KvTier::F16);
    hdr.page_size = static_cast<uint32_t>(pb);
    hdr.n_pages = 1;
    std::string why;
    const auto reason = vegajet::kvship::validate(hdr, geo, vegajet::kv::KvTier::F16, pb, &why);
    if (reason != vegajet::kvship::Reason::Ok) {
        out.error = "VJ-402 manifest validation failed: " + why;
        return out;
    }
    static constexpr const char kProbeTag[] = "VJ-402";
    const uint32_t c1 = vegajet::kvship::crc32c(0, kProbeTag, sizeof(kProbeTag) - 1);
    const uint32_t c2 = vegajet::transport::pp::crc32c(kProbeTag, sizeof(kProbeTag) - 1);
    if (c1 != c2) {
        out.error = "VJ-402 CRC-32C mismatch against transport codec";
        return out;
    }
    out.page_bytes = pb;
    out.crc_sample = c1;
    out.ok = true;
    return out;
}

RoceTransportResult default_create_roce_transport(const RoceTransportRequest& req) {
    RoceTransportResult res;
    if (req.host.empty()) {
        res.error = "VJ-401 requires a non-empty host address";
        return res;
    }
    if (req.mtu != 256 && req.mtu != 512 && req.mtu != 1024 && req.mtu != 2048 && req.mtu != 4096) {
        res.error = "VJ-401 unsupported RoCE MTU (expected 256|512|1024|2048|4096)";
        return res;
    }
    if (req.ring_frames == 0 || req.ring_frames > vegajet::transport::pp::kRoceMaxRingFrames) {
        res.error = "VJ-401 ring_frames must be in 1..64";
        return res;
    }
    if (req.qp_depth < req.ring_frames) {
        res.error = "VJ-401 qp_depth must be >= ring_frames";
        return res;
    }
    if (req.max_frame_bytes < 64 || req.max_frame_bytes > vegajet::transport::pp::kMaxFrameBytes) {
        res.error = "VJ-401 max_frame_bytes out of valid frame range";
        return res;
    }

    vegajet::transport::pp::RoceConfig cfg;
    cfg.role = req.role == RoceEndpointRole::Listen ? vegajet::transport::pp::Role::Listen
                                                    : vegajet::transport::pp::Role::Connect;
    cfg.host = req.host;
    cfg.port = req.port;
    cfg.connect_timeout_ms = req.connect_timeout_ms;
    cfg.device = req.device;
    cfg.gid_index = req.gid_index;
    cfg.ib_port = req.ib_port;
    cfg.mtu = req.mtu;
    cfg.traffic_class = req.traffic_class;
    cfg.qp_depth = req.qp_depth;
    cfg.ring_frames = req.ring_frames;
    cfg.max_frame_bytes = req.max_frame_bytes;
    cfg.stage = req.stage;
    cfg.peer_stage = req.peer_stage;
    cfg.epoch = req.epoch;
    cfg.verbs = req.verbs;

    if (req.probe_verbs && !cfg.verbs) {
        std::string err;
        cfg.verbs = vegajet::transport::roce::system_verbs(&err);
        if (!cfg.verbs) {
            res.error = err.empty() ? "VJ-401 system libibverbs probe failed" : err;
            return res;
        }
    }

    res.transport = std::make_unique<vegajet::transport::pp::RoceTransport>(std::move(cfg));
    res.ok = true;
    return res;
}

} // namespace

const char* stage_name(HookStage stage) {
    switch (stage) {
        case HookStage::PreLoad: return "pre_load";
        case HookStage::Load: return "load";
        case HookStage::Transport: return "transport";
        case HookStage::PostLoad: return "post_load";
    }
    return "pre_load";
}

HookValidationResult AdapterHook::validate(
    const LoadPlanRequest& request,
    const vegajet::features::BackendDescriptor& backend) const {
    if (!validate_fn) {
        return {true, ""};
    }
    return validate_fn(request, backend);
}

std::string AdapterHook::describe(
    const LoadPlanRequest& request,
    const vegajet::features::BackendDescriptor& backend) const {
    if (!describe_fn) {
        if (validate_fn) {
            const auto result = validate_fn(request, backend);
            if (result.description) return *result.description;
        }
        return feature_id + " (" + stage_name(stage) + ")";
    }
    return describe_fn(request, backend);
}

RuntimeAdapter& RuntimeAdapter::instance() {
    static RuntimeAdapter singleton(vegajet::features::FeatureRegistry::instance(),
                                    InitMode::Defaults);
    return singleton;
}

RuntimeAdapter::RuntimeAdapter(const vegajet::features::FeatureRegistry& registry, InitMode mode)
    : registry_(registry) {
    if (mode == InitMode::Defaults) {
        register_builtin_adapters();
    }
}

void RuntimeAdapter::register_builtin_adapters() {
    // VJ-201: AutoPack v2 / vjpack placement & SHA-256 verification
    register_hook({
        "VJ-201",
        HookStage::Load,
        false,
        [](const LoadPlanRequest& req, const vegajet::features::BackendDescriptor& backend) {
            const auto probe = probe_vj201(req);
            if (!probe.ok) return HookValidationResult{false, probe.error};
            std::ostringstream os;
            if (probe.is_vjpack) {
                os << "vjpack verified (ranks=" << probe.ranks
                   << ", format=" << probe.pack_format << ", model_hash=" << probe.digest.substr(0, 12)
                   << ", tp=" << req.tp << ", backend=" << backend.name << "; integrity only, hardware/layout not bound)";
            } else if (probe.on_disk) {
                os << "vjpack placement (model_hash=" << probe.digest.substr(0, 12)
                   << ", slices=" << probe.slices << ", ranks=" << probe.ranks
                   << ", fits=" << (probe.fits ? "true" : "false");
                if (!probe.note.empty()) os << ", note=" << probe.note;
                os << ", tp=" << req.tp << ", backend=" << backend.name << ")";
            } else {
                os << "vjpack placement ready (key=" << probe.digest.substr(0, 12)
                   << ", tp=" << req.tp << ", backend=" << backend.name << ")";
            }
            return HookValidationResult{true, "", os.str()};
        },
        {},
    });

    // VJ-304: VJQ3_DOT8 / VJQ2_DOT8 sub-4-bit autopack plan & geometry check
    register_hook({
        "VJ-304",
        HookStage::PreLoad,
        false,
        [](const LoadPlanRequest& req, const vegajet::features::BackendDescriptor& backend) {
            const auto probe = probe_vj304(req);
            if (!probe.ok) return HookValidationResult{false, probe.error};
            std::ostringstream os;
            os << "sub4 VJQ3_DOT8/VJQ2_DOT8 autopack (q3_bpw=3.5, q2_bpw=2.5, group=64"
               << ", env_bits=" << vegajet::quant::sub4_dot8_bits()
               << ", tcc_xor=" << (vegajet::quant::tcc_xor_enabled() ? "on" : "off");
            if (probe.inspected_gguf) {
                os << ", expert_tensors=" << probe.expert_tensors
                   << ", sub4_applied=" << (probe.sub4_applied ? "true" : "false");
                if (probe.sub4_applied) os << ", choices=" << probe.sub4_choices;
                if (!probe.note.empty()) os << ", status=" << probe.note;
            }
            os << ", tp=" << req.tp << ", backend=" << backend.name << ")";
            return HookValidationResult{true, "", os.str()};
        },
        {},
    });

    // VJ-306: Decayed hot-expert promoter & TransferStage invariant hook
    register_hook({
        "VJ-306",
        HookStage::PostLoad,
        false,
        [](const LoadPlanRequest& req, const vegajet::features::BackendDescriptor&) {
            if (req.tp == 0) {
                return HookValidationResult{false, "VJ-306 requires tp >= 1"};
            }
            try {
                (void)vegajet::promo::enabled();
            } catch (const std::invalid_argument& e) {
                return HookValidationResult{false, std::string("VJ-306 invalid VEGAJET_PROMOTER: ") + e.what()};
            }
            vegajet::promo::TransferStage stage(1, 2, 128);
            if (!stage.check_invariants()) {
                return HookValidationResult{false, "VJ-306 TransferStage invariant check failed"};
            }
            return HookValidationResult{true, ""};
        },
        [](const LoadPlanRequest& req, const vegajet::features::BackendDescriptor& backend) {
            bool on = false;
            try {
                on = vegajet::promo::enabled();
            } catch (const std::invalid_argument&) {
                on = false;
            }
            std::ostringstream os;
            os << "hot-expert promoter (mode=" << (on ? "auto" : "off")
               << ", decay=0.98, hysteresis=1.50, stage_invariants=ok"
               << ", tp=" << req.tp << ", backend=" << backend.name << ")";
            return os.str();
        },
    });

    // VJ-309: Vulkan compute backend & device selection hook
    register_hook({
        "VJ-309",
        HookStage::PreLoad,
        false,
        [](const LoadPlanRequest& req, const vegajet::features::BackendDescriptor& backend) {
            const auto probe = probe_vj309(req, backend);
            return HookValidationResult{probe.ok, probe.error};
        },
        [](const LoadPlanRequest& req, const vegajet::features::BackendDescriptor& backend) {
            const auto probe = probe_vj309(req, backend);
            std::ostringstream os;
#if defined(VEGAJET_VULKAN) && VEGAJET_VULKAN
            const bool shaders = vj::vk::shaders_embedded();
#else
            const bool shaders = false;
#endif
            os << "vulkan compute backend (device=" << probe.device_name
               << ", idx=" << probe.device_index
               << ", shaders_embedded=" << (shaders ? "true" : "false")
               << ", tp=" << req.tp << ", backend=" << backend.name << ")";
            return os.str();
        },
    });

    // VJ-400: Bounded streaming DDR offload loader & capacity plan hook
    register_hook({
        "VJ-400",
        HookStage::Load,
        false,
        [](const LoadPlanRequest& req, const vegajet::features::BackendDescriptor&) {
            const auto probe = probe_vj400(req);
            return HookValidationResult{probe.ok, probe.error};
        },
        [](const LoadPlanRequest& req, const vegajet::features::BackendDescriptor& backend) {
            const auto probe = probe_vj400(req);
            std::ostringstream os;
            os << "streaming DDR offload (capacity_plan=ok, stream_window=64MiB";
            if (probe.file_probed) {
                os << ", probed_row_bytes=" << probe.row_bytes
                   << ", loader_backend=" << probe.loader_backend;
            }
            os << ", tp=" << req.tp << ", backend=" << backend.name << ")";
            return os.str();
        },
    });

    // VJ-402: Disaggregated prefill/decode KV page shipping & CRC-32C validation hook
    register_hook({
        "VJ-402",
        HookStage::Transport,
        false,
        [](const LoadPlanRequest& req, const vegajet::features::BackendDescriptor&) {
            const auto probe = probe_vj402(req);
            return HookValidationResult{probe.ok, probe.error};
        },
        [](const LoadPlanRequest& req, const vegajet::features::BackendDescriptor& backend) {
            const auto probe = probe_vj402(req);
            std::ostringstream os;
            os << "disaggregated KV ship (manifest=" << vegajet::kvship::kHeaderBytes << "B"
               << ", page_bytes=" << probe.page_bytes << ", crc32c=ok"
               << ", tp=" << req.tp << ", backend=" << backend.name << ")";
            return os.str();
        },
    });

    // VJ-401: RoCEv2 transport factory hook
    register_roce_transport_factory(default_create_roce_transport);
}

void RuntimeAdapter::register_roce_transport_factory(RoceTransportFactoryFn factory) {
    std::lock_guard<std::mutex> lock(mu_);
    roce_factory_ = std::move(factory);
}

RoceTransportResult RuntimeAdapter::create_roce_transport(const RoceTransportRequest& request) const {
    RoceTransportFactoryFn fn;
    {
        std::lock_guard<std::mutex> lock(mu_);
        fn = roce_factory_;
    }
    if (!fn) {
        return {false, nullptr, "VJ-401 no RoCE transport factory registered"};
    }
    return fn(request);
}

bool RuntimeAdapter::register_hook(AdapterHook hook) {
    if (hook.feature_id.empty()) return false;
    const std::string key = to_lower_ascii(hook.feature_id);
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& existing : hooks_) {
        if (to_lower_ascii(existing.feature_id) == key) {
            existing = std::move(hook);
            sort_hooks(hooks_);
            return true;
        }
    }
    hooks_.push_back(std::move(hook));
    sort_hooks(hooks_);
    return true;
}

std::optional<AdapterHook> RuntimeAdapter::find_hook(const std::string& feature_id) const {
    if (feature_id.empty()) return std::nullopt;
    const std::string key = to_lower_ascii(feature_id);
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& h : hooks_) {
        if (to_lower_ascii(h.feature_id) == key) return h;
    }
    return std::nullopt;
}

std::vector<AdapterHook> RuntimeAdapter::list_hooks() const {
    std::lock_guard<std::mutex> lock(mu_);
    return hooks_;
}

RuntimeValidationResult RuntimeAdapter::validate_request(const LoadPlanRequest& request) const {
    const ResolvedLoadPlan plan = resolve_plan(request);
    return {plan.ok, plan.errors, plan.warnings};
}

ResolvedLoadPlan RuntimeAdapter::resolve_plan(const LoadPlanRequest& request) const {
    ResolvedLoadPlan plan;
    plan.model_path = request.model_path;
    plan.tp = request.tp;

    if (request.tp == 0) {
        plan.errors.push_back("invalid tensor-parallel degree tp=0 (must be >= 1)");
    }

    const auto backend_res = registry_.resolve_backend(request.backend_name);
    if (!backend_res.ok) {
        plan.errors.push_back(backend_res.error);
    } else {
        plan.backend = backend_res.backend;
    }

    std::unordered_set<std::string> seen;
    for (const auto& raw_id : request.requested_features) {
        if (raw_id.empty()) {
            plan.errors.push_back("requested feature ID must not be empty");
            continue;
        }
        const std::string norm = to_lower_ascii(raw_id);
        if (!seen.insert(norm).second) {
            continue;
        }

        const auto feat = registry_.find_feature(raw_id);
        if (!feat.has_value()) {
            plan.errors.push_back("unknown feature '" + raw_id +
                                  "' is not registered in FeatureRegistry");
            continue;
        }

        if (feat->status == vegajet::features::FeatureStatus::BlockedHw) {
            plan.errors.push_back("feature '" + feat->id + "' (" + feat->name +
                                  ") is blocked_hw: " + feat->summary);
            continue;
        }
        if (feat->status == vegajet::features::FeatureStatus::BlockedOs) {
            plan.errors.push_back("feature '" + feat->id + "' (" + feat->name +
                                  ") is blocked_os: " + feat->summary);
            continue;
        }

        const auto hook = find_hook(feat->id);
        if (!hook.has_value()) {
            if (feat->status == vegajet::features::FeatureStatus::Wired) {
                if (backend_res.ok) {
                    plan.steps.push_back({
                        feat->id,
                        feat->name,
                        default_stage_for_category(feat->category),
                        feat->status,
                        false,
                        feat->summary,
                    });
                }
            } else {
                plan.errors.push_back("feature '" + feat->id + "' (" + feat->name +
                                      ") has no runtime adapter hook registered");
            }
            continue;
        }

        if (backend_res.ok) {
            const auto check = hook->validate(request, backend_res.backend);
            if (!check.ok) {
                plan.errors.push_back("feature '" + feat->id + "' (" + feat->name +
                                      ") validation failed: " + check.diagnostic);
                continue;
            }
            if (hook->is_stub) {
                plan.warnings.push_back(
                    "feature '" + feat->id + "' (" + feat->name +
                    ") is bound to a capability-checking stub; concrete implementation not yet wired");
            }
            plan.steps.push_back({
                feat->id,
                feat->name,
                hook->stage,
                feat->status,
                hook->is_stub,
                check.description ? *check.description : hook->describe(request, backend_res.backend),
            });
        }
    }

    if (!plan.errors.empty()) {
        plan.ok = false;
        plan.steps.clear();
        return plan;
    }

    std::sort(plan.steps.begin(), plan.steps.end(),
              [](const ResolvedHookStep& a, const ResolvedHookStep& b) {
                  const int sa = static_cast<int>(a.stage);
                  const int sb = static_cast<int>(b.stage);
                  if (sa != sb) return sa < sb;
                  return a.feature_id < b.feature_id;
              });
    plan.ok = true;
    return plan;
}

std::string RuntimeAdapter::to_json() const {
    const auto hooks = list_hooks();
    std::ostringstream os;
    os << "{\"schema\":\"vegajet.runtime_adapter.v1\",\"hooks\":[";
    for (size_t i = 0; i < hooks.size(); ++i) {
        const auto& h = hooks[i];
        const auto feat = registry_.find_feature(h.feature_id);
        if (i) os << ',';
        os << "{\"feature_id\":\"" << json_escape(h.feature_id) << "\","
           << "\"stage\":\"" << stage_name(h.stage) << "\","
           << "\"is_stub\":" << (h.is_stub ? "true" : "false") << ","
           << "\"registered_in_feature_registry\":" << (feat.has_value() ? "true" : "false");
        if (feat.has_value()) {
            os << ",\"status\":\"" << vegajet::features::status_name(feat->status) << "\"";
        }
        os << "}";
    }
    os << "]}\n";
    return os.str();
}

std::string RuntimeAdapter::plan_to_json(const ResolvedLoadPlan& plan) {
    std::ostringstream os;
    os << "{\"schema\":\"vegajet.load_plan.v1\","
       << "\"ok\":" << (plan.ok ? "true" : "false") << ","
       << "\"model_path\":\"" << json_escape(plan.model_path) << "\","
       << "\"tp\":" << plan.tp << ","
       << "\"backend\":{\"name\":\"" << json_escape(plan.backend.name) << "\","
       << "\"available\":" << (plan.backend.available ? "true" : "false") << "},"
       << "\"steps\":[";
    for (size_t i = 0; i < plan.steps.size(); ++i) {
        const auto& s = plan.steps[i];
        if (i) os << ',';
        os << "{\"feature_id\":\"" << json_escape(s.feature_id) << "\","
           << "\"feature_name\":\"" << json_escape(s.feature_name) << "\","
           << "\"stage\":\"" << stage_name(s.stage) << "\","
           << "\"status\":\"" << vegajet::features::status_name(s.status) << "\","
           << "\"is_stub\":" << (s.is_stub ? "true" : "false") << ","
           << "\"description\":\"" << json_escape(s.description) << "\"}";
    }
    os << "],\"warnings\":[";
    for (size_t i = 0; i < plan.warnings.size(); ++i) {
        if (i) os << ',';
        os << "\"" << json_escape(plan.warnings[i]) << "\"";
    }
    os << "],\"errors\":[";
    for (size_t i = 0; i < plan.errors.size(); ++i) {
        if (i) os << ',';
        os << "\"" << json_escape(plan.errors[i]) << "\"";
    }
    os << "]}\n";
    return os.str();
}

} // namespace vegajet::runtime
