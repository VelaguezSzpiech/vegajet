// SPDX-License-Identifier: AGPL-3.0-only
// CPU trace replay frontend. No model or GPU access; payload bytes are synthetic
// and exist only to exercise the real policy and sealed transfer-stage owner.
#include "core/hot_promoter.hpp"
#include <charconv>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace {
uint64_t number(const std::string& value) {
    uint64_t n = 0;
    auto r = std::from_chars(value.data(), value.data() + value.size(), n);
    if (r.ec != std::errc{} || r.ptr != value.data() + value.size())
        throw std::invalid_argument("invalid unsigned integer");
    return n;
}
std::string mode_file(const std::string& path) {
    std::ifstream in(path);
    std::string key, value, extra;
    if (!(in >> key >> value) || key != "promoter" || (value != "auto" && value != "off") || (in >> extra))
        throw std::invalid_argument("config must contain exactly: promoter auto|off");
    return value;
}
} // namespace
int main(int argc, char** argv) {
    using namespace vegajet::promo;
    try {
        std::map<std::string, std::string> args;
        for (int i = 1; i < argc; ++i) {
            const std::string key = argv[i];
            if (key == "--help") {
                std::cout << "vj_promoter_trace --trace trace.txt [--promoter auto|off] [--config modes.conf]\n"
                             "  [--experts 256] [--slots 16] [--expert-bytes 64] [--budget-bytes 1024]\n"
                             "Trace: monotonically increasing unsigned step + semantic expert ID per line.\n"
                             "One CPU layer; initial placement is experts [0,slots). Flag > env > file > off.\n";
                return 0;
            }
            if (key != "--trace" && key != "--promoter" && key != "--config" && key != "--experts" &&
                key != "--slots" && key != "--expert-bytes" && key != "--budget-bytes")
                throw std::invalid_argument("unknown option: " + key);
            if (++i == argc || !args.emplace(key, argv[i]).second)
                throw std::invalid_argument("missing/duplicate option: " + key);
        }
        std::optional<std::string> flag, file;
        if (args.count("--promoter")) flag = args.at("--promoter");
        if (args.count("--config")) file = mode_file(args.at("--config"));
        bool active = enabled(flag, file);
        auto get = [&](const std::string& key, uint64_t fallback) {
            return args.count(key) ? number(args.at(key)) : fallback;
        };
        const auto experts = get("--experts", 256), slots = get("--slots", 16), bytes = get("--expert-bytes", 64);
        if (!experts || experts > INT32_MAX || !slots || slots > experts || !bytes || bytes > UINT64_MAX / slots)
            throw std::invalid_argument("invalid dimensions");
        Options o;
        o.active = true;
        o.slots_per_layer = uint32_t(slots);
        o.budget_bytes = get("--budget-bytes", slots * bytes);
        o.bytes_per_step = o.budget_bytes;
        std::vector<Expert> inventory;
        for (uint32_t e = 0; e < experts; ++e)
            inventory.push_back({0, e, bytes, 0, e < slots, false});
        HotPromoter p(o, std::move(inventory));
        const auto fill = [](const PromotionBatch& b) { return std::vector<uint8_t>(b.bytes, 0); };
        p.seed(fill);
        std::ifstream in(args.at("--trace"));
        if (!in) throw std::invalid_argument("cannot open trace");
        std::string line;
        uint64_t last = 0, routes = 0, hits = 0, static_hits = 0;
        while (std::getline(in, line)) {
            std::istringstream row(line);
            std::string step_text, expert_text, extra;
            if (!(row >> step_text >> expert_text) || (row >> extra))
                throw std::invalid_argument("trace row must be: step expert");
            auto step = number(step_text), expert = number(expert_text);
            if (step <= last || expert >= experts) throw std::invalid_argument("nonincreasing step or invalid expert");
            last = step;
            ++routes;
            static_hits += expert < slots;
            {
                auto b = p.stage().acquire(0, {uint32_t(expert)});
                hits += b.slots()[0] >= 0;
            }
            if (active) {
                p.observe(0, {uint32_t(expert)}, step);
                p.rebalance(step, fill);
            }
            if (!p.stage().check_invariants()) throw std::logic_error("stage budget/ledger invariant");
        }
        if (!in.eof() || !routes) throw std::invalid_argument("empty/unreadable trace");
        std::cout << "mode=" << (active ? "auto" : "off") << " routes=" << routes << " hits=" << hits
                  << " static_hits=" << static_hits << " promotions=" << p.stats().promotions
                  << " resident_bytes=" << p.stage().bytes() << " budget=" << o.budget_bytes << " invariants=pass\n";
    } catch (const std::exception& e) {
        std::cerr << "vj_promoter_trace: " << e.what() << '\n';
        return 1;
    }
}
