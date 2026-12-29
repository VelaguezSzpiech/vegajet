// SPDX-License-Identifier: AGPL-3.0-only
// Which order the weights of every layer and card are in: the order of the file (prefill) or the order of the decode engine. The switch rearranges them in place, so a launch that reads the wrong order would compute nonsense without any error.
//   - Every rearranged matrix is known by its place. A launch is held against the places by the addresses in its arguments, not by its name: a kernel that nobody thought of is caught too.
//   - A layer is BETWEEN from before its first repacking launch until ALL cards have finished the switch without an error. Only repacking launches may touch it then.
//   - A switch that fails leaves BROKEN behind: no launch of either engine is allowed any more, no second switch, and loaded() refuses. Nothing in the program leads out of it: it has to end and load all weights again.
//   - epoch() changes with every change of the state. A list that has been checked stays good as long as the epoch is the same.
#pragma once
#include "core/hy41_layout.hpp"
#include <array>
#include <cstring>
#include <map>
#include <stdint.h>
#include <string>
namespace vegajet::hy41 {
enum class Order : uint8_t { none, file, decode, between, broken };
inline const char* order_name(Order o) { const char* n[] = {"not loaded", "file", "decode", "in between", "broken"}; return n[uint8_t(o)]; }
class WeightOrder {
public:
    std::string error;
    WeightOrder() { for (auto& c : at_) c.fill(Order::none); }
    // A matrix (or the experts) that the switch rearranges. Places must not overlap.
    bool add(uint32_t card, uint32_t layer, uint64_t va, uint64_t bytes, const std::string& name) {
        if (card >= kCards || layer >= kLayers || !va || !bytes || va + bytes < va) return no("place of " + name);
        auto& m = place_[card]; auto n = m.lower_bound(va); if (n != m.end() && n->first < va + bytes) return no(name + " overlaps " + n->second.name); if (n != m.begin() && (--n, n->first + n->second.bytes > va)) return no(name + " overlaps " + n->second.name);
        m[va] = {bytes, layer, name}; return true;
    }
    // After the loader has written every weight.
    // Refused while a switch runs and after one that failed: then a part of the weights may be in either order. Such a program ends and loads again.
    bool loaded(Order o) { if (whole_ == Order::between || whole_ == Order::broken) return no(std::string("the weights are ") + order_name(whole_) + ", they cannot be declared " + order_name(o)); if (o != Order::file && o != Order::decode) return no("loaded in no order"); set(o); target_ = Order::none; return true; }
    Order of(uint32_t card, uint32_t layer) const { return at_[card][layer]; }
    // Everything in one order? none: no
    bool all(Order o) const { for (const auto& c : at_) for (Order x : c) if (x != o) return false; return true; }
    uint64_t epoch() const { return epoch_; }
    // For every single launch, without looking at its addresses: the weights as a whole. One comparison.
    bool may(Order want) const { return whole_ == want; }
    Order whole() const { return whole_; }
    // The switch, in this order: begin, repacking launches (each held against repack()), then done once every card has finished, or failed.
    bool begin(Order to) {
        if (to != Order::file && to != Order::decode) return no("a switch goes to file or decode"); const Order from = to == Order::file ? Order::decode : Order::file;
        if (!all(from)) return no(std::string("a switch to ") + order_name(to) + " needs every layer in the order " + order_name(from) + ", " + first_other(from));
        set(Order::between); target_ = to; return true;
    }
    bool done() { if (target_ == Order::none || !all(Order::between)) return no("no switch is running"); set(target_); target_ = Order::none; return true; }
    void failed() { set(Order::broken); target_ = Order::none; }
    // A launch of an engine that wants the order `want`: every 64-bit value in its arguments, at every multiple of 4 bytes, that lies in a rearranged matrix.
    bool launch(uint32_t card, const char* kernel, const void* ka, uint32_t bytes, Order want) {
        if (card >= kCards || (want != Order::file && want != Order::decode)) return no("launch"); if (all(Order::broken) || all(Order::between)) return no(std::string(kernel) + ": the weights are " + order_name(at_[card][0]));
        return touched(card, ka, bytes, [&](const Place& p) { return at_[card][p.layer] == want || no(std::string(kernel) + " reads " + p.name + " of layer " + std::to_string(p.layer) + " in the order " + order_name(want) + ", it is " + order_name(at_[card][p.layer])); });
    }
    // A repacking launch: only while a switch runs, and it must touch at least one of the places or the scratch it copies from (counted by the caller).
    bool repack(uint32_t card, const char* kernel, const void* ka, uint32_t bytes) { if (card >= kCards || target_ == Order::none) return no(std::string(kernel) + ": no switch is running"); return touched(card, ka, bytes, [&](const Place& p) { return at_[card][p.layer] == Order::between || no(std::string(kernel) + ": layer " + std::to_string(p.layer) + " is not in between"); }); }
    size_t places(uint32_t card) const { return place_[card].size(); }
private:
    void set(Order o) { for (auto& c : at_) c.fill(o); whole_ = o; ++epoch_; }
    struct Place { uint64_t bytes; uint32_t layer; std::string name; };
    bool no(const std::string& e) { error = "order of the weights: " + e; return false; }
    std::string first_other(Order o) const { for (uint32_t c = 0; c < kCards; ++c) for (uint32_t l = 0; l < kLayers; ++l) if (at_[c][l] != o) return "card " + std::to_string(c) + " layer " + std::to_string(l) + " is " + order_name(at_[c][l]); return ""; }
    template <class F> bool touched(uint32_t card, const void* ka, uint32_t bytes, F f) {
        const auto& m = place_[card];
        for (uint32_t i = 0; i + 8u <= bytes; i += 4u) { uint64_t v; std::memcpy(&v, static_cast<const uint8_t*>(ka) + i, 8); auto n = m.upper_bound(v); if (n == m.begin()) continue; --n; if (v - n->first < n->second.bytes && !f(n->second)) return false; }
        return true;
    }
    std::array<std::array<Order, kLayers>, kCards> at_; std::array<std::map<uint64_t, Place>, kCards> place_; Order target_ = Order::none, whole_ = Order::none; uint64_t epoch_ = 1;
};
}  // namespace vegajet::hy41
