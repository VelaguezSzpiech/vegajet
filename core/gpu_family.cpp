// SPDX-License-Identifier: AGPL-3.0-only
#include "core/gpu_family.hpp"
#include <algorithm>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>

namespace vegajet::gpu_family {
namespace {
namespace fs = std::filesystem;
using Properties = std::map<std::string, uint64_t>;
bool number(const std::string& text, uint64_t& value, int base = 10) {
    const char* begin = text.data();
    const char* end = begin + text.size();
    if (text.size() > 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) {
        begin += 2;
        base = 16;
    }
    auto result = std::from_chars(begin, end, value, base);
    return begin != end && result.ec == std::errc{} && result.ptr == end;
}
Properties properties(const fs::path& path) {
    std::ifstream input(path);
    Properties result;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream row(line);
        std::string key, text, extra;
        uint64_t value = 0;
        if (!(row >> key >> text) || (row >> extra) || !number(text, value) || result.count(key)) {
            // Fail closed rather than retain a partially parsed identity.
            return {};
        }
        result[key] = value;
    }
    return result;
}
bool scalar(const fs::path& path, uint64_t& value) {
    std::ifstream input(path);
    std::string text, extra;
    return (input >> text) && !(input >> extra) && number(text, value, 16);
}
std::vector<fs::path> entries(const fs::path& path) {
    std::vector<fs::path> out;
    std::error_code ec;
    fs::directory_iterator it(path, ec), end;
    for (; !ec && it != end; it.increment(ec)) out.push_back(it->path());
    return out;
}
std::string isa(uint64_t version) {
    return version == 90006 ? "gfx906" : version == 90008 ? "gfx908" : "unknown";
}
} // namespace

const std::vector<Family>& families() {
    // PCI ID provenance: pciutils pci.ids (Vega 20 and Arcturus GL-XL).
    // Defaults: AMD MI50/MI60/MI100 and Radeon VII/Pro VII product briefs.
    // Revisions are not documented SKU selectors; do not invent a revision map.
    static const std::vector<Family> table = {
        {0x66a1, -1, "MI50-16", "gfx906", 16, 1024, 60, 4, true, true, 300},
        {0x66a1, -1, "MI50-32", "gfx906", 32, 1024, 60, 4, true, true, 300},
        {0x66a0, -1, "MI60", "gfx906", 32, 1024, 64, 4, true, true, 300},
        {0x66af, -1, "Radeon VII", "gfx906", 16, 1024, 60, 3, false, false, 300},
        {0x66a1, -1, "Radeon Pro VII", "gfx906", 16, 1024, 64, 4, true, false, 250},
        {0x738c, -1, "MI100", "gfx908", 32, 1229, 120, 4, true, true, 300},
    };
    return table;
}

Detection detect(const std::string& root) {
    Detection out;
    const fs::path base(root);
    std::vector<std::pair<uint64_t, fs::path>> nodes;
    for (const auto& path : entries(base / "sys/class/kfd/kfd/topology/nodes")) {
        uint64_t index = 0;
        if (number(path.filename().string(), index)) nodes.emplace_back(index, path);
    }
    std::sort(nodes.begin(), nodes.end());
    const auto drm = entries(base / "sys/class/drm");
    for (const auto& node : nodes) {
        const auto p = properties(node.second / "properties");
        auto get = [&](const char* key) { auto i = p.find(key); return i == p.end() ? uint64_t{0} : i->second; };
        // CPU nodes have zero SIMD and no GPU ISA. A missing/malformed file is not a CPU node.
        if (p.empty()) { out.warnings.push_back("Unreadable or malformed KFD node properties"); continue; }
        if (get("simd_count") == 0 && get("gfx_target_version") == 0 && get("device_id") == 0) continue;
        Card card;
        card.actual.mem = hw::MemKind::Unknown;
        card.actual.bus_bits = 0;
        card.actual.index = static_cast<uint32_t>(out.cards.size());
        if (auto unique = p.find("unique_id"); unique != p.end()) {
            card.has_unique_id = true;
            card.unique_id = unique->second;
        }
        const auto simds = get("simd_count");
        if (simds % 4 == 0 && simds / 4 <= std::numeric_limits<uint32_t>::max())
            card.actual.cu = static_cast<uint32_t>(simds / 4);
        card.capabilities.isa = isa(get("gfx_target_version"));
        bool memory_ok = true, found_bank = false;
        for (const auto& bank : entries(node.second / "mem_banks")) {
            const auto bp = properties(bank / "properties");
            auto size = bp.find("size_in_bytes");
            // KFD heap types 1/2 are public/private framebuffer; 0 is system memory.
            auto heap = bp.find("heap_type");
            if (heap != bp.end() && heap->second != 1 && heap->second != 2) continue;
            if (size == bp.end() || size->second == 0 ||
                size->second > std::numeric_limits<uint64_t>::max() - card.actual.vram_bytes) {
                memory_ok = false;
                continue;
            }
            found_bank = true;
            card.actual.vram_bytes += size->second;
        }
        if (!found_bank || !memory_ok) card.actual.vram_bytes = 0;
        bool identity_ok = get("vendor_id") == 0x1002 && get("device_id") <= 0xffff;
        uint64_t revision = 0, subvendor = 0, subdevice = 0;
        bool has_revision = false;
        if (p.count("revision_id")) { revision = get("revision_id"); has_revision = true; }
        else if (p.count("rev_id")) { revision = get("rev_id"); has_revision = true; }
        size_t matches = 0;
        for (const auto& render : drm) {
            const auto name = render.filename().string();
            uint64_t minor = 0;
            if (name.rfind("renderD", 0) != 0 || !number(name.substr(7), minor) ||
                !p.count("drm_render_minor") || minor != get("drm_render_minor")) continue;
            ++matches;
            const auto dev = render / "device";
            uint64_t vendor = 0, device = 0, rev = 0;
            if (!scalar(dev / "vendor", vendor) || !scalar(dev / "device", device) ||
                vendor != get("vendor_id") || device != get("device_id")) identity_ok = false;
            if (scalar(dev / "revision", rev)) {
                if (has_revision && revision != rev) identity_ok = false;
                revision = rev;
                has_revision = true;
            } else {
                std::error_code ec;
                if (fs::exists(dev / "revision", ec) || ec) identity_ok = false;
            }
            scalar(dev / "subsystem_vendor", subvendor);
            scalar(dev / "subsystem_device", subdevice);
        }
        if (matches > 1 || (has_revision && revision > 255)) identity_ok = false;
        if (matches == 1 && p.count("drm_render_minor")) {
            card.has_render_node = true;
            card.drm_render_minor = static_cast<uint32_t>(get("drm_render_minor"));
        }
        if (identity_ok && card.actual.cu && card.actual.vram_bytes) {
            for (const auto& family : families()) {
                if (family.device_id != get("device_id") || family.gfx_target != card.capabilities.isa ||
                    family.cu != card.actual.cu || (card.actual.vram_bytes > (uint64_t{family.vram_gib} << 30) ||
                     card.actual.vram_bytes < (uint64_t{family.vram_gib} << 30) - (uint64_t{1} << 28)) ||
                    (family.revision >= 0 && (!has_revision || revision != static_cast<uint64_t>(family.revision)))) continue;
                // Shared device: Pro VII needs its subsystem discriminator in addition to 64 CUs.
                if (std::string(family.name) == "Radeon Pro VII" && (subvendor != 0x1002 || subdevice != 0x081e)) continue;
                card.actual.mem = hw::MemKind::HBM2;
                card.actual.bus_bits = hw::kHbm2BusBits;
                card.family = &family;
                card.capabilities.sku = family.name;
            }
        }
        if (!card.family) {
            card.capabilities.sku = "unknown";
            card.message = "unknown GPU family: missing, conflicting, ambiguous or unrecognized device/ISA/CU/memory identity";
            out.warnings.push_back(card.message);
        }
        out.cards.push_back(std::move(card));
    }
    if (out.cards.empty()) out.warnings.push_back("No GPU cards detected; KFD topology unavailable or empty");
    bool gfx906 = false, gfx908 = false;
    for (const auto& card : out.cards) {
        gfx906 |= card.capabilities.isa == "gfx906";
        gfx908 |= card.capabilities.isa == "gfx908";
    }
    if (gfx906 && gfx908) out.warnings.push_back("Mixed ISA inventory cannot form one tensor-parallel profile");
    return out;
}
} // namespace vegajet::gpu_family
