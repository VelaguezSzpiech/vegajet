// SPDX-License-Identifier: AGPL-3.0-only
#include "core/tool_call_parser.hpp"
#include <cstdio>
#include <string>
#include <vector>
using namespace vegajet::toolcall;

int main() {
    const std::string input = "<think>reason</think>"
        "< ｜ DSML ｜ calls >\n< ｜ DSML ｜ invoke name=\"search\" >"
        "<｜DSML｜ parameter name=\"s\" string=\"true\">x\"y</｜DSML｜ parameter>"
        "<｜DSML｜parameter name=\"n\" string=\"false\">42</｜DSML｜parameter>"
        "<｜DSML｜parameter name=\"b\" string=\"false\">true</｜DSML｜parameter>"
        "<｜DSML｜parameter name=\"o\" string=\"false\">{\"x\":1}</｜DSML｜parameter>"
        "<｜DSML｜parameter name=\"a\" string=\"false\">[1,2]</｜DSML｜parameter>"
        "</ ｜ DSML ｜ invoke ><｜DSML｜ invoke name=\"other\"></｜DSML｜ invoke>"
        "</ ｜ DSML ｜ calls >";
    for (unsigned mode = 0; mode < 4; ++mode) {
        ParserOptions opt; opt.parse_tool_calls = true; opt.known_tools = {"search", "other"};
        StreamParser p(opt); std::vector<Event> ev;
        unsigned rng = 43;
        for (size_t i = 0; i < input.size();) {
            rng = rng * 1664525u + 1013904223u;
            size_t n = mode == 0 ? 1 : mode == 1 ? 3 : mode == 2 ? input.size() : 1 + rng % 17;
            n = std::min(n, input.size() - i); p.push(std::string_view(input).substr(i, n), ev); i += n;
        }
        p.finish(ev); Message msg; accumulate(ev, msg);
        if (msg.reasoning != "reason" || !msg.content.empty() || msg.tool_calls.size() != 2 ||
            msg.tool_calls[0].name != "search" || msg.tool_calls[1].name != "other" ||
            msg.tool_calls[0].arguments != "{\"s\":\"x\\\"y\",\"n\":42,\"b\":true,\"o\":{\"x\":1},\"a\":[1,2]}" ||
            msg.tool_calls[1].arguments != "{}") { std::printf("FAIL split %u content=%s calls=%zu\n", mode, msg.content.c_str(), msg.tool_calls.size()); return 1; }
    }
    for (const char* outer : {"calls", "function_calls"}) {
        ParserOptions opt; opt.parse_tool_calls = true; StreamParser p(opt); std::vector<Event> ev;
        std::string s = std::string("<｜DSML｜") + outer + "><｜DSML｜invoke name=\"f\"></｜DSML｜invoke></｜DSML｜" + outer + ">";
        for (char c : s) p.push(std::string_view(&c, 1), ev);
        p.finish(ev); Message m; accumulate(ev, m);
        if (!m.content.empty() || m.tool_calls.size() != 1 || m.tool_calls[0].name != "f") return 1;
    }
    std::puts("test_ds41_dsml_stream_parser: PASS"); return 0;
}
