// SPDX-License-Identifier: AGPL-3.0-only
#include "core/gpu_family.hpp"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

namespace fs = std::filesystem;
using vegajet::gpu_family::detect;
void check(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
void put(const fs::path& path, const std::string& value) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path);
    out << value;
    check(bool(out), "fixture write failed");
}
struct Scratch {
    fs::path root;
    explicit Scratch(const fs::path& source) {
        std::string pattern = (fs::temp_directory_path() / "vj-family-XXXXXX").string();
        char* path = mkdtemp(pattern.data());
        check(path != nullptr, "mkdtemp failed");
        root = path;
        fs::copy(source, root, fs::copy_options::recursive | fs::copy_options::overwrite_existing);
    }
    ~Scratch() { std::error_code ec; fs::remove_all(root, ec); }
};
int main(int argc, char** argv) {
    try {
        check(argc == 2, "fixture directory required");
        const fs::path fixtures(argv[1]);
        struct Case { const char* name; std::vector<std::string> families; };
        const Case cases[] = {
            {"mi50_32_x1", {"MI50-32"}},
            {"mi50_mixed_16_32_x3", {"MI50-16", "MI50-32", "MI50-16"}},
            {"mi60_x1", {"MI60"}}, {"radeon_vii_x1", {"Radeon VII"}},
            {"radeon_pro_vii_x1", {"Radeon Pro VII"}}, {"mi100_x1", {"MI100"}},
            {"unknown_x1", {"unknown"}},
        };
        for (const auto& c : cases) {
            const auto result = detect((fixtures / c.name).string());
            check(result.cards.size() == c.families.size(), "fixture card count");
            for (size_t i = 0; i < c.families.size(); ++i) {
                const auto& card = result.cards[i];
                check(card.capabilities.sku == c.families[i], "fixture family");
                check(card.actual.id.empty() && card.actual.bdf.empty() && card.actual.unique_id.empty(), "identifier leaked");
                check(card.actual.bw_gbs == 0 && card.actual.power_cap_w == 0, "estimated default presented as measurement");
                if (card.family) {
                    check(card.actual.cu == card.family->cu, "SIMD to CU");
                    check(card.actual.vram_bytes == (uint64_t{card.family->vram_gib} << 30), "memory in bytes");
                    check(card.capabilities.isa == card.family->gfx_target, "ISA");
                    check(card.capabilities.pcie_gen == 0 && card.capabilities.bar0_bytes == 0, "unprobed capabilities");
                } else check(!card.message.empty() && !result.warnings.empty(), "unknown lacks explanation");
            }
        }
        const auto& table = vegajet::gpu_family::families();
        check(table.size() == 6, "six profile variants");
        check(table[0].hbm_gbs == 1024 && table[0].pcie_gen == 4 && table[0].default_power_cap_w == 300, "MI50 defaults");
        check(table[3].pcie_gen == 3 && !table[3].xgmi_capable && !table[3].large_bar_expected, "Radeon VII defaults");
        check(table[4].cu == 64 && table[4].default_power_cap_w == 250, "Pro VII defaults");
        check(table[5].hbm_gbs == 1229 && table[5].cu == 120, "MI100 defaults");
        const auto seed = fixtures / "mi50_32_x1";
        const fs::path node = "sys/class/kfd/kfd/topology/nodes/1";
        const fs::path drm = "sys/class/drm/renderD128/device";
        auto unknown = [](const fs::path& root) {
            const auto d = detect(root.string());
            check(d.cards.size() == 1 && !d.cards[0].family && !d.cards[0].message.empty(), "bad identity accepted");
        };
        {
            Scratch s(seed);
            put(s.root / drm / "device", "0xffff\n"); unknown(s.root);
        }
        {
            Scratch s(seed);
            put(s.root / drm / "vendor", "0x1234\n"); unknown(s.root);
        }
        {
            Scratch s(seed);
            put(s.root / drm / "revision", "garbage\n"); unknown(s.root);
            put(s.root / drm / "revision", "0x0100\n"); unknown(s.root);
            put(s.root / drm / "revision", "0x0002\n");
            const auto file = s.root / node / "properties";
            std::ofstream out(file, std::ios::app);
            out << "revision_id 3\n";
            out.close();
            unknown(s.root);
        }
        {
            Scratch s(seed);
            fs::remove_all(s.root / "sys/class/drm");
            check(detect(s.root.string()).cards[0].family != nullptr, "KFD-only detection failed");
        }
        {
            Scratch s(seed);
            put(s.root / node / "properties", "gfx_target_version 90008\nsimd_count 240\nvendor_id 4098\ndevice_id 26273\n"); unknown(s.root);
        }
        {
            Scratch s(seed);
            fs::remove_all(s.root / node / "mem_banks"); unknown(s.root);
        }
        {
            Scratch s(seed);
            fs::copy(s.root / "sys/class/drm/renderD128", s.root / "sys/class/drm/renderD0128", fs::copy_options::recursive);
            unknown(s.root);
        }
        {
            Scratch s(fixtures / "radeon_pro_vii_x1");
            fs::remove(s.root / drm / "subsystem_device"); unknown(s.root);
        }
        {
            Scratch s(seed);
            put(s.root / node / "mem_banks/0/properties", "heap_type 1\nsize_in_bytes 34342961152\n");
            const auto d = detect(s.root.string());
            check(d.cards.size() == 1 && d.cards[0].family && d.cards[0].actual.vram_bytes == 34342961152ULL, "reserved VRAM tolerance");
            put(s.root / node / "mem_banks/1/properties", "heap_type 0\nsize_in_bytes 17179869184\n");
            check(detect(s.root.string()).cards[0].actual.vram_bytes == 34342961152ULL, "system memory counted");
            put(s.root / node / "mem_banks/0/properties", "heap_type 1\nsize_in_bytes 17179869184\n");
            put(s.root / node / "mem_banks/1/properties", "heap_type 2\nsize_in_bytes 17179869184\n");
            check(detect(s.root.string()).cards[0].family != nullptr, "local bank sum failed");
            put(s.root / node / "mem_banks/0/properties", "size_in_bytes 18446744073709551615\n");
            put(s.root / node / "mem_banks/1/properties", "size_in_bytes 1\n"); unknown(s.root);
        }
        {
            Scratch s(seed);
            fs::remove(s.root / node / "properties");
            const auto d = detect(s.root.string());
            check(d.cards.empty() && !d.warnings.empty(), "missing properties silent");
            put(s.root / node / "properties", "gfx_target_version 90006junk\nsimd_count 240\n");
            check(detect(s.root.string()).cards.empty(), "partial number accepted");
        }
        {
            Scratch s(seed);
            fs::copy(fixtures / "mi100_x1" / node, s.root / "sys/class/kfd/kfd/topology/nodes/2", fs::copy_options::recursive);
            fs::remove_all(s.root / "sys/class/drm");
            const auto d = detect(s.root.string());
            check(d.cards.size() == 2 && d.cards[0].family && d.cards[1].family, "mixed ISA lost inventory");
            bool warned = false;
            for (const auto& w : d.warnings) warned |= w.find("Mixed ISA") != std::string::npos;
            check(warned, "mixed ISA not warned");
        }
        std::cout << "GPU family fixtures and negative boundaries passed\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
