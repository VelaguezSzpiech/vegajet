// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/graph.hpp"
#include "include/vegajet/ir.hpp"
static_assert(static_cast<int>(universal::OpKind::Linear) == 0);
static_assert(static_cast<int>(universal::OpKind::GridBarrier) == 14);
#include <functional>
#include <iostream>
#include <stdexcept>

using namespace universal;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)
static void reject(const Graph& g, const std::string& part) {
    try { validate_graph(g); } catch (const std::invalid_argument& e) {
        CHECK(std::string(e.what()).find(part) != std::string::npos); return;
    }
    throw std::runtime_error("invalid graph accepted: " + part);
}
int main() {
    try {
        GraphBuilder b;
        auto x = b.value("x", DType::F32, {2,3}, Storage::Input);
        auto w = b.weight("w", {4,3}); auto y = b.value("y", DType::F32, {2,4});
        b.node(OpKind::Linear, {x,w}, {y}, NoAttrs{}, "projection");
        Graph good = b.finish({y}); validate_graph(good);
        auto bad = good; bad.values[y].shape = {2,3}; reject(bad, "linear axes");
        bad = good; bad.values[x].dtype = DType::U32; reject(bad, "dtype/rank");
        bad = good; bad.values[x].shape = {0,3}; reject(bad, "zero/overflow");
        bad = good; bad.values[x].shape = {UINT64_MAX,2}; reject(bad, "zero/overflow");
        bad = good; bad.values[x].shape = {UINT64_MAX/2}; reject(bad, "byte count");
        bad = good; bad.nodes[0].inputs[0] = y; reject(bad, "use before definition");
        bad = good; bad.nodes[0].inputs[0] = 100; reject(bad, "use before definition");
        bad = good; bad.nodes[0].outputs[0] = x; reject(bad, "duplicate producer");
        bad = good; bad.nodes[0].outputs.push_back(y); reject(bad, "duplicate producer");
        bad = good; bad.inputs.clear(); reject(bad, "missing producer");
        bad = good; bad.inputs.push_back(x); reject(bad, "duplicate graph input");
        bad = good; bad.outputs = {100}; reject(bad, "graph output");
        bad = good; bad.weights[0].source_offset = UINT64_MAX; reject(bad, "payload extent");
        bad = good; bad.weights[0].source_bytes -= 4; reject(bad, "payload extent");
        bad = good; bad.weights.clear(); reject(bad, "missing producer");
        bad = good; bad.nodes[0].attrs = NormAttrs{}; reject(bad, "attribute type");
        bad = good; bad.nodes[0].kind = static_cast<OpKind>(999); reject(bad, "unsupported");
        bad = good; bad.schema_version = 3; reject(bad, "schema");
        bad = good; bad.values[1].debug_name = "x"; reject(bad, "duplicate/empty");
        bad = good; bad.values[0].id = 5; reject(bad, "ID/table");
        GraphBuilder r;
        auto scores = r.value("scores", DType::F32, {2,4}, Storage::Input);
        auto ids = r.value("ids", DType::U32, {2,2}); auto probs = r.value("probs", DType::F32, {2,2});
        r.node(OpKind::MoERouter, {scores}, {ids,probs}, RouterAttrs{2});
        auto route = r.finish({ids,probs});
        bad = route; bad.nodes[0].attrs = RouterAttrs{0}; reject(bad, "top-k");
        bad = route; bad.nodes[0].attrs = RouterAttrs{5}; reject(bad, "top-k");
        bad = route; bad.values[ids].dtype = DType::F32; reject(bad, "dtype/rank");
        bad = route; bad.values[probs].shape = {2,1}; reject(bad, "tuple shape");
        GraphBuilder s;
        auto state = s.state("cache", {2,3}); auto initial = s.graph.states[state].initial_effect;
        auto data = s.value("data", DType::F32, {2,3}, Storage::Input);
        auto effect = s.value("written", DType::Effect, {1}); auto read = s.value("read", DType::F32, {2,3});
        s.node(OpKind::StateWrite, {data,initial}, {effect}, StateAttrs{state});
        s.node(OpKind::StateRead, {effect}, {read}, StateAttrs{state});
        auto states = s.finish({read});
        bad = states; bad.nodes[1].inputs = {initial}; reject(bad, "stale");
        bad = states; bad.nodes[0].attrs = StateAttrs{3}; reject(bad, "state ID");
        bad = states; bad.nodes[1].inputs = {data}; reject(bad, "dtype/rank");
        bad = states; bad.values[effect].shape = {2}; reject(bad, "effect shape");
        bad = states; bad.states[0].shape = {2,4}; reject(bad, "state data");
        std::cout << "PASS graph schema, shape/dtype, SSA, routing and state hazard checks\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
