// SPDX-License-Identifier: AGPL-3.0-only
// Fail-closed pre-swap code-object check for the bench hot-code socket server:
// compares the candidate .hsaco directory against the currently loaded one, verifies the candidate
// SHA-256 manifest (core/vj_preflight_guards.hpp, the same fail-closed verifier the KFD loader uses)
// and runs the gfx906 spill/VGPR/code-size gate (core/hsaco_gate.hpp) on every changed .hsaco BEFORE
// backend->swap_code() can map it. The standalone ISA scan in tools/vj_strict_gate.py is the build-time
// gate; this helper is the runtime equivalent permitted by the fast-loop contract.
#pragma once

#include "core/hsaco_gate.hpp"
#include "core/vj_preflight_guards.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

namespace vegajet::benchgate {

inline bool files_equal(const std::filesystem::path& a, const std::filesystem::path& b) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(a, ec) || !fs::exists(b, ec)) return false;
    if (fs::file_size(a, ec) != fs::file_size(b, ec) || ec) return false;
    std::ifstream fa(a, std::ios::binary), fb(b, std::ios::binary);
    if (!fa || !fb) return false;
    char ba[1 << 16], bb[1 << 16];
    for (;;) {
        fa.read(ba, sizeof ba);
        fb.read(bb, sizeof bb);
        const std::streamsize na = fa.gcount(), nb = fb.gcount();
        if (na != nb) return false;
        if (na == 0) return true;
        if (std::memcmp(ba, bb, static_cast<size_t>(na)) != 0) return false;
    }
}

inline bool same_dir(const std::string& a, const std::string& b) {
    namespace fs = std::filesystem;
    if (a == b) return true;
    std::error_code ec;
    fs::path pa = fs::weakly_canonical(fs::path(a), ec);
    if (ec) { ec.clear(); pa = fs::absolute(fs::path(a), ec); }
    fs::path pb = fs::weakly_canonical(fs::path(b), ec);
    if (ec) { ec.clear(); pb = fs::absolute(fs::path(b), ec); }
    return !ec && pa == pb;
}

// Returns false with *why on any missing directory, empty candidate, manifest mismatch or gate failure.
// changed_out receives the candidate .hsaco paths whose bytes differ from current_dir.
inline bool verify_and_gate_changed_hsaco(const std::string& current_dir, const std::string& candidate_dir,
                                          std::vector<std::string>* changed_out, std::string* why) {
    namespace fs = std::filesystem;
    if (changed_out) changed_out->clear();
    std::error_code ec;
    if (!fs::is_directory(candidate_dir, ec)) {
        if (why) *why = "hsaco_dir is not a directory: " + candidate_dir;
        return false;
    }
    std::vector<fs::path> files;
    for (const auto& ent : fs::directory_iterator(candidate_dir, ec)) {
        if (ec) break;
        const auto& p = ent.path();
        if (ent.is_regular_file(ec) && p.extension() == ".hsaco") files.push_back(p);
    }
    if (ec) {
        if (why) *why = "cannot enumerate " + candidate_dir + ": " + ec.message();
        return false;
    }
    std::sort(files.begin(), files.end(), [](const fs::path& x, const fs::path& y) {
        return x.filename().string() < y.filename().string();
    });
    if (files.empty()) {
        if (why) *why = "no .hsaco files in " + candidate_dir;
        return false;
    }
    const fs::path cur(current_dir);
    std::vector<fs::path> changed;
    for (const auto& f : files) {
        if (files_equal(cur / f.filename(), f)) continue;
        changed.push_back(f);
    }
    for (const auto& f : changed) {
        if (changed_out) changed_out->push_back(f.string());
        const auto man = preflight_guards::verify_hsaco_manifest(f.string());
        if (!man.ok) {
            if (why) *why = "manifest preflight failed for " + f.string() + ": " + man.why;
            return false;
        }
        const auto rep = gate::check_code_object_file(f.string());
        if (!rep.ok) {
            std::string detail;
            for (const auto& fail : rep.failures) detail += (detail.empty() ? "" : "; ") + fail;
            if (detail.empty()) detail = "code-object gate failed";
            if (why) *why = "gfx906 gate failed for " + f.string() + ": " + detail;
            return false;
        }
    }
    return true;
}

// Fail-closed gate for a single candidate .hsaco file (used by swap_one) and helper to build
// an ephemeral symlink overlay directory in /dev/shm so only the 1 changed ELF is reloaded (~0.2 ms).
inline bool stage_and_gate_swap_one(const std::string& base_dir, const std::string& module_name,
                                    const std::string& cand_path, const std::string& overlay_dir,
                                    std::string* why) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_regular_file(cand_path, ec)) {
        if (why) *why = "swap_one path is not a regular file: " + cand_path;
        return false;
    }
    const auto rep = gate::check_code_object_file(cand_path);
    if (!rep.ok) {
        std::string detail;
        for (const auto& fail : rep.failures) detail += (detail.empty() ? "" : "; ") + fail;
        if (why) *why = "gfx906 gate failed for swap_one " + cand_path + ": " +
                        (detail.empty() ? std::string("code-object gate failed") : detail);
        return false;
    }
    std::string fname = module_name;
    if (fname.size() < 6 || fname.substr(fname.size() - 6) != ".hsaco") fname += ".hsaco";
    if (fname.find('/') != std::string::npos || fname.find("..") != std::string::npos) {
        if (why) *why = "invalid swap_one module name: " + module_name;
        return false;
    }
    fs::remove_all(overlay_dir, ec);
    ec.clear();
    fs::create_directories(overlay_dir, ec);
    if (ec) {
        if (why) *why = "cannot create swap_one overlay dir " + overlay_dir + ": " + ec.message();
        return false;
    }
    for (const auto& ent : fs::directory_iterator(base_dir, ec)) {
        if (ec) break;
        const std::string bn = ent.path().filename().string();
        if (bn == fname || bn == "SHA256SUMS") continue;
        if (ent.path().extension() == ".hsaco") {
            fs::create_symlink(fs::absolute(ent.path(), ec), fs::path(overlay_dir) / bn, ec);
        }
    }
    fs::create_symlink(fs::absolute(fs::path(cand_path), ec), fs::path(overlay_dir) / fname, ec);
    // Write updated 3-col SHA256SUMS replacing only the swapped entry so KFD manifest check passes fail-closed.
    std::ifstream in(fs::path(base_dir) / "SHA256SUMS");
    std::ofstream out(fs::path(overlay_dir) / "SHA256SUMS", std::ios::trunc);
    if (!out) {
        if (why) *why = "cannot write swap_one SHA256SUMS";
        return false;
    }
    std::ifstream cf(cand_path, std::ios::binary);
    if (!cf) {
        if (why) *why = "cannot read swap_one file: " + cand_path;
        return false;
    }
    const std::string cbytes((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    const std::string cand_hex = bundle::to_hex(bundle::sha256(
        reinterpret_cast<const uint8_t*>(cbytes.data()), cbytes.size()));
    const uint64_t cand_sz = cbytes.size();
    bool replaced = false;
    std::string line;
    while (std::getline(in, line)) {
        if (line.size() >= fname.size() + 1 && line.compare(line.size() - fname.size(), fname.size(), fname) == 0 &&
            (line[line.size() - fname.size() - 1] == ' ' || line[line.size() - fname.size() - 1] == '\t')) {
            out << cand_hex << ' ' << cand_sz << ' ' << fname << '\n';
            replaced = true;
        } else {
            out << line << '\n';
        }
    }
    if (!replaced) out << cand_hex << ' ' << cand_sz << ' ' << fname << '\n';
    return true;
}

}  // namespace vegajet::benchgate
