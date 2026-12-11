// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "core/json_lite.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <utility>

namespace vegajet::universal { class Executor; }

namespace vegajet::vmaudit {

inline const char* output_path() {
    const char* path = std::getenv("VJ_PLAN_AUDIT_JSON");
    return path && *path ? path : nullptr;
}


// Findings group identical predicate values at the same site. Repeated ranks, replicas and tokens do not
// increase the number of affected model layers or logical sites (tensor, launch, or op ID within a layer).
class Report {
public:
    Report(std::string path, bool live, uint32_t tp, uint32_t layers)
        : path_(std::move(path)), mode_(live ? "live" : "static"), tp_(tp), layers_(layers) {}

    void record(const char* category, const char* file, int line, const char* predicate, std::string actual,
                std::string expected, int layer, std::string subject = {}) {
        std::string source(file);
        // Strip build/worktree prefixes regardless of how __FILE__ was generated.
        const auto root = source.rfind("/core/");
        if (root != std::string::npos) source.erase(0, root + 1);
        std::lock_guard<std::mutex> lock(mu_);
        auto& finding = findings_[{category, std::move(source), line, predicate, std::move(actual), std::move(expected)}];
        if (finding.emplace(layer, std::move(subject)).second) dirty_ = true;
    }

    bool write(std::string* why) {
        using json::quote;
        std::lock_guard<std::mutex> lock(mu_);
        if (!dirty_) return true;
        std::ofstream out(path_);
        out << "{\"schema_version\":1,\"mode\":" << quote(mode_) << ",\"tp\":" << tp_
            << ",\"model_layer_count\":" << layers_ << ",\"findings\":[";
        bool first = true;
        for (const auto& [key, affected] : findings_) {
            const auto& [category, file, line, predicate, actual, expected] = key;
            if (!first) out << ',';
            first = false;
            std::set<int> layers;
            for (const auto& item : affected)
                if (item.first >= 0) layers.insert(item.first);
            out << "\n  {\"category\":" << quote(category) << ",\"file\":" << quote(file)
                << ",\"line\":" << line << ",\"site\":" << quote(file + ':' + std::to_string(line))
                << ",\"predicate\":" << quote(predicate) << ",\"actual\":" << quote(actual)
                << ",\"expected\":" << quote(expected) << ",\"affected_layer_count\":" << layers.size()
                << ",\"affected_site_count\":" << affected.size() << ",\"layers\":[";
            bool first_layer = true;
            for (int layer : layers) {
                if (!first_layer) out << ',';
                first_layer = false;
                out << layer;
            }
            out << "]}";
        }
        out << "\n]}\n";
        out.close();
        if (!out) {
            if (why) *why = "cannot write plan audit JSON: " + path_;
            return false;
        }
        dirty_ = false;
        return true;
    }

    void write_live() {
        std::string why;
        if (!write(&why)) std::fprintf(stderr, "[vegajet] %s\n", why.c_str());
    }

private:
    using Key = std::tuple<std::string, std::string, int, std::string, std::string, std::string>;
    std::string path_, mode_;
    uint32_t tp_, layers_;
    std::mutex mu_;
    bool dirty_ = true;
    std::map<Key, std::set<std::pair<int, std::string>>> findings_;
};

// Only setup uses this scope (the split policy is also called by unrelated code). Runtime sites take the
// engine's report explicitly since batched requests may execute on a different worker thread.
inline thread_local Report* active = nullptr;
class Scope {
public:
    explicit Scope(Report* current) : previous_(std::exchange(active, current)) {}
    ~Scope() { active = previous_; }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
private:
    Report* previous_;
};

struct Flush {
    Report* report;
    ~Flush() { if (report) report->write_live(); }
};

bool write_static(const universal::Executor& ex, uint32_t tp, const std::string& path, std::string* why);

} // namespace vegajet::vmaudit

#define VJ_AUDIT_AT(report, category, predicate, actual, expected, layer, subject) \
    do { if (auto* vj_audit_sink = (report)) \
        vj_audit_sink->record(category, __FILE__, __LINE__, predicate, actual, expected, layer, subject); } while (false)
