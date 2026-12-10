// SPDX-License-Identifier: AGPL-3.0-only
#include "tests/bench_op_common.hpp"
#include <cassert>
#include <cmath>
#include <limits>
#include <sstream>
#include <vector>

int main() {
    enum Fault { None, SkipWrite, Nondeterministic, Stale };
    for (auto fault : {None, SkipWrite, Nondeterministic, Stale}) {
        std::vector<float> output(2);
        int input = 1, calls = 0;
        auto poison = [&] { std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN()); };
        auto run = [&] {
            output[0] = float(fault == Stale ? 1 : input);
            if (fault != SkipWrite) output[1] = float(input + 1);
            if (fault == Nondeterministic && ++calls == 2) output[0] = std::nextafter(output[0], 2.0f);
        };
        auto oracle = [&] { return std::vector<float>{float(input), float(input + 1)}; };
        auto flags = vjbench::verify(poison, run, [&] { return output; }, [&] { ++input; }, oracle,
                                     [](float a, float b) { return std::fabs(a - b) < 0.0001f; });
        assert(flags.oracle_ok == (fault == None || fault == Nondeterministic));
        assert(flags.determinism_ok == (fault != Nondeterministic));
        assert(flags.staleness_ok == (fault == None || fault == Nondeterministic));
    }
    vjbench::Flags failed;
    failed.oracle_ok = false;
    int observed_dispatches = 0;
    const double us = vjbench::measure([] {}, [&] { ++observed_dispatches; }, [] {}, [] { return true; }, failed);
    assert(us == 0 && observed_dispatches == 0);

    vjbench::Summary summary;
    summary.sample("{\"n\":1}", 10, 1000000, 1000);
    summary.sample("{\"n\":2}", 20, 200000, 1000);
    summary.sample("{\"n\":3}", 30, 1800000, 1000);
    std::ostringstream json;
    auto* previous = std::cout.rdbuf(json.rdbuf());
    const int rc = summary.print("fixture");
    std::cout.rdbuf(previous);
    vegajet::json::Value data;
    assert(rc == 0 && vegajet::json::parse(json.str(), data));
    assert(data.get("median_us")->num == 20 && data.get("hbm_gbps")->num == 10);
    const auto* shapes = data.get("shapes");
    assert(shapes && shapes->arr.size() == 3 && shapes->arr[2].get("median_us"));
    assert(shapes->arr[2].get("hbm_gbps")->num == 60);
}
