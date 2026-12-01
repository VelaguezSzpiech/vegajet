// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ir/lower/model.hpp"
#include "ir/tests/ref_fixture.hpp"
#include "ir/replay.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <functional>
using namespace universal;
using namespace universal::lower;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)
static void rejects(const std::function<void()>& f, const std::string& part) {
    try { f(); } catch (const std::invalid_argument& e) {
        CHECK(std::string(e.what()).find(part) != std::string::npos); return;
    }
    throw std::runtime_error("expected rejection: " + part);
}
static CpuTensor run(const Lowered& l, const CpuTensor& tokens, const CpuTensor& positions, const Graph* graph = nullptr) {
    auto bindings = l.weights; bindings.emplace(l.tokens,tokens); bindings.emplace(l.positions,positions);
    CpuState state; return interpret(graph ? *graph : l.graph,bindings,state).at(l.logits);
}
static double max_error(const CpuTensor& a, const CpuTensor& b) {
    CHECK(a.shape == b.shape); double maximum = 0;
    for (size_t i = 0; i < a.f32.size(); ++i) {
        CHECK(std::isfinite(a.f32[i]) && std::isfinite(b.f32[i]));
        maximum = std::max(maximum,std::abs(double(a.f32[i])-b.f32[i]));
    } return maximum;
}
