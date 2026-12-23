// Request lines of --serve: good ones, bad ones, lines in pieces, the end of the input.
#include <cstdio>
#include <cstdlib>

#include "tools/m5n/m5n_serve.hpp"
using namespace vegajet::m5n;
static void need(bool ok, const char* what) { if (!ok) std::fprintf(stderr, "FAIL: %s\n", what), std::exit(1); }
int main() {
    ServeRequest q;
    need(parse_serve(R"({"id":"a","ids":[1, 2,3],"max_new":5})", 100, 8, q).empty() && q.id == "\"a\"" && q.ids == std::vector<int>{1, 2, 3} && q.max_new == 5 && q.cache, "good line");
    need(parse_serve(R"({"id":7,"ids":[99],"max_new":1,"cache":0})", 100, 8, q).empty() && !q.cache && q.id == "7", "number id, no cache");
    for (const char* bad : {"", "x", "{}", R"({"id":"a"})", R"({"id":"a","ids":[],"max_new":1})", R"({"id":"a","ids":[1,],"max_new":1})", R"({"id":"a","ids":[100],"max_new":1})",
                            R"({"id":"a","ids":[-1],"max_new":1})", R"({"id":"a","ids":[1],"max_new":0})", R"({"id":"a","ids":[1],"max_new":9})", R"({"id":"a","ids":[1],"max_new":1,"dump":"/x"})",
                            R"({"id":"a","ids":[1],"max_new":99999999999999})", R"({"id":[1],"ids":[1],"max_new":1})", R"({"id":"a","ids":[1 2],"max_new":1})", R"({"id":"a","ids":[1],"max_new":1,"cache":2})",
                            R"({"id":"a","ids":["1"],"max_new":1})", R"({"id":"a","ids":[1.5],"max_new":1})", R"({"id":"a","ids":7,"max_new":1})", R"({"id":"a","id":"b","ids":[1],"max_new":1})"})
        need(!parse_serve(bad, 100, 8, q).empty() && !q.id.empty(), bad);
    int p[2];
    need(!pipe(p), "pipe");
    LineSource in(p[0]);
    std::string l;
    int idle = 0;
    need(!in.pending() && !in.next(l, false, [] {}), "nothing yet");
    need(write(p[1], "one\ntw", 6) == 6 && in.pending() && in.next(l, false, [] {}) && l == "one", "first line");
    need(!in.pending() && !in.next(l, false, [] {}), "half a line");
    need(write(p[1], "o\n\nend", 6) == 6 && in.next(l, true, [] {}) && l == "two" && in.next(l, true, [] {}) && l.empty(), "rest and an empty line");
    need(!in.next(l, false, [] {}), "no line end yet");
    std::function<void()> shut = [&] { if (!idle++) close(p[1]); };
    need(in.next(l, true, shut) && l == "end" && idle == 1, "last line without a newline");
    need(in.pending() && in.ended() && !in.next(l, true, [] {}), "the end");
    for (const char* bad : {R"({"id":01,"ids":[1],"max_new":1})", R"({"id":"\q","ids":[1],"max_new":1})"}) need(!parse_serve(bad, 100, 8, q).empty() && q.id == "null", bad);
    int p2[2];
    need(!pipe(p2), "pipe");
    LineSource small(p2[0], 10);
    need(write(p2[1], "123456789012345", 15) == 15 && !small.pending(), "a line above the limit is not done yet");
    need(write(p2[1], "678\nok\n", 7) == 7 && small.next(l, false, [] {}) && l == "?" && small.next(l, false, [] {}) && l == "ok" && !small.ended(), "it is dropped, the next one counts");
    std::puts("serve: PASS");
}
