#include "tools/m5n/m5n_request.hpp"
#include <cstdio>
using namespace vegajet::m5n;
static int bad = 0;
static void ok(bool c, const char* w) { if (!c) std::printf("FAIL %s\n", w), ++bad; }
int main() {
    Fields f;
    ok(parse_request(R"({"id":"finals","spec":"off","ids":[1],"max_new":1,"finals":"wanted.f32"})", f) && text(f, "finals") == "wanted.f32", "name as value");
    f.clear(); ok(parse_request(R"({"id":"finals","source":"notes.txt","ids":[1],"max_new":1})", f) && text(f, "finals").empty(), "absent field");
    f.clear(); ok(parse_request(R"( {"id" : "a\"finals\":\"x" , "ids": [1, 2 ,3], "max_new": 12 } )", f) && text(f, "max_new") == "12" && f["ids"] == "[1, 2 ,3]" && !f.count("finals"), "escapes and spaces");
    f.clear(); ok(parse_request(R"({"id":7,"meta":{"finals":"x"},"ids":[],"max_new":1})", f) && !f.count("finals") && f["id"] == "7", "nested");
    for (const char* s : {"", "{", R"({"a":1)", R"({"a":})", R"({"a" 1})", R"({"a":1,})", R"({"a":1}x)", R"({"a":"b)", R"({"a":1,"a":2})"}) { f.clear(); ok(!parse_request(s, f), s); }
    std::string out;
    for (const char* s : {R"({"finals":"caf\u00e9.f32"})", R"({"finals":"a\"b"})", R"({"finals":null})", R"({"finals":false})", R"({"finals":["x"]})", R"({"finals":7})"}) { f.clear(); ok(parse_request(s, f) && !path(f, "finals", out) && out.empty(), s); }
    f.clear(); ok(parse_request(R"({"finals":"/a/café b.f32"})", f) && path(f, "finals", out) && out == "/a/café b.f32", "plain path");
    for (const std::string& s : {std::string("{\"dump\":\"out\0abc\"}", 18), std::string("{\"dump\":\"a\nb\"}"), std::string("{\"dump\":\"a\\\nb\"}"), std::string("{\"du\\u006dp\":\"x\"}")}) { f.clear(); ok(!parse_request(s, f), "control character or escaped name"); }
    f.clear(); ok(parse_request(R"({"id":"finals"})", f) && path(f, "finals", out) && out.empty(), "no path");
    std::puts(bad ? "m5n request: FAIL" : "m5n request: PASS");
    return bad != 0;
}
