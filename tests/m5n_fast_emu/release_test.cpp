// SPDX-License-Identifier: AGPL-3.0-only
// The order in which the engine gives the cards back (System::release of m5n_hsa.hpp), with stand-ins for the HSA calls:
// queues run empty, are destroyed, then memory, then the runtime; nothing is freed while a queue still has work; once only.
//   clang++ -std=c++20 -I. -I$ROCM/include tests/m5n_fast_emu/release_test.cpp -o t && ./t
#include <sys/wait.h>
#include <unistd.h>

#include "tools/m5n/m5n_hsa.hpp"

static std::string calls;
static int left = 0;  // polls until the queues are empty; < 0: never
extern "C" {
hsa_signal_value_t hsa_signal_load_scacquire(hsa_signal_t) { calls += left ? 'w' : 'd'; return left ? (left -= left > 0, 1) : 0; }
hsa_status_t hsa_queue_destroy(hsa_queue_t*) { calls += 'Q'; return HSA_STATUS_SUCCESS; }
hsa_status_t hsa_amd_memory_pool_free(void*) { calls += 'M'; return HSA_STATUS_SUCCESS; }
hsa_status_t hsa_shut_down() { calls += 'S'; return HSA_STATUS_SUCCESS; }
hsa_status_t hsa_status_string(hsa_status_t, const char**) { return HSA_STATUS_SUCCESS; }
}
static vjhsa::System sys;
static int bad = 0;
static void is(const char* what, const std::string& got, const std::string& want) {
    if (got != want) ++bad;
    std::printf("%s %s: %s\n", got == want ? "ok  " : "FAIL", what, got.c_str());
}
static vjhsa::Queue q[3];
static void fresh(int polls, uint64_t published) {
    sys = {}, sys.live = true, calls.clear(), left = polls;
    for (auto& x : q) x.published = published, sys.queues.push_back(&x);
    sys.blocks = {&q[0], &q[1]};
}
template <class F> static int child(F f) {  // exit code, or 1000 + signal
    std::fflush(stdout);
    const pid_t p = fork();
    if (!p) f(), _exit(77);
    int st = 0;
    waitpid(p, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 1000 + WTERMSIG(st);
}
int main() {
    fresh(0, 1), sys.release(), sys.release();
    is("idle queues, second call does nothing", calls, "dddQQQMMS");
    fresh(2, 1), sys.release();
    is("waits for a running step", calls, "wwdddQQQMMS");
    fresh(-1, 0), sys.release();
    is("queues that never had work", calls, "QQQMMS");
    fresh(-1, 1);
    const bool done = sys.release(0.02);
    is("stuck queue: nothing freed", std::string(done ? "released " : "") + (calls.find_first_not_of('w') == std::string::npos ? "waits only" : calls), "waits only");
    // die() and quit() release once and keep their exit codes; another thread leaves the cards alone.
    vjhsa::cards_owner = std::this_thread::get_id();
    static int pipe_fd[2];
    const auto run = [&](auto f) {
        if (pipe(pipe_fd)) return std::string("pipe");
        fresh(0, 1);
        const int code = child([&] {
            vjhsa::release_cards = [] { sys.release(); if (write(pipe_fd[1], calls.data(), calls.size()) < 0) _exit(78); };
            f();
        });
        close(pipe_fd[1]);
        char b[64];
        const ssize_t n = read(pipe_fd[0], b, sizeof b);
        close(pipe_fd[0]);
        return std::to_string(code) + " " + std::string(b, n > 0 ? size_t(n) : 0);
    };
    is("die", run([] { vjhsa::die("test"); }), "1 dddQQQMMS");
    is("quit(143)", run([] { vjhsa::quit(143); }), "143 dddQQQMMS");
    is("die on another thread", run([] { std::thread([] { vjhsa::die("test"); }).join(); }), "1 ");
    return bad != 0;
}
