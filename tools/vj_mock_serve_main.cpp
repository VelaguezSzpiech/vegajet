// SPDX-License-Identifier: AGPL-3.0-only
// HEAD's OpenAiServer bound to HEAD's CPU MockEngine (no model file, no GPU, no /dev/kfd). Test fixture for
// tools/api_stress_test.py and tools/swarm_router.py; same HTTP surface as `vegajet serve`.
//   vj_mock_serve [--host 127.0.0.1] [--port 0] [--max-queue 16] [--burst-gate] [--model-id vegajet-mock]
// --burst-gate holds every generation inside its queue slot until the test releases the gate (SIGUSR1) after it has
// seen a 503 + Retry-After, or for 5 s. The test arms it with SIGUSR2 right before its concurrent burst; the mock
// generation itself takes microseconds, so without the gate a fast runner drains the queue between two arrivals and
// the burst never overflows it. With the gate the overflow (and the 503) no longer depends on runner speed.
// Prints "listening on <host>:<port>" once bound (port 0 = ephemeral) and serves until SIGINT / SIGTERM.
#include "core/engine_interface.hpp"
#include "core/server.hpp"
#include "core/server_engine_adapter.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

namespace {
vegajet::serve::OpenAiServer* g_server = nullptr;
std::atomic<bool> g_gate_armed{false};
std::atomic<bool> g_gate_released{false};
constexpr int kGateTimeoutMs = 5000;

void on_signal(int sig) {
    if (sig == SIGUSR2) {
        g_gate_armed.store(true, std::memory_order_release);
        return;
    }
    if (sig == SIGUSR1) {
        g_gate_released.store(true, std::memory_order_release);
        return;
    }
    if (g_server) g_server->request_stop();
}

// Holds the generation (and with it the queue slot) while the test's burst gate is armed, so requests that arrive
// after the queue is full are refused with 503 + Retry-After instead of being drained one by one.
vegajet::serve::GenerateFn gated(vegajet::serve::GenerateFn base) {
    return [base = std::move(base)](const vegajet::serve::GenerateRequest& r, const vegajet::serve::TokenSink& sink) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kGateTimeoutMs);
        while (g_gate_armed.load(std::memory_order_acquire) && !g_gate_released.load(std::memory_order_acquire) &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        return base(r, sink);
    };
}
} // namespace

int main(int argc, char** argv) {
    vegajet::serve::ServerOptions opt;
    opt.port = 0;
    opt.model_id = "vegajet-mock";
    bool burst_gate = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const char* v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (a == "--host" && v) {
            opt.host = v;
            ++i;
        } else if (a == "--port" && v) {
            opt.port = static_cast<uint16_t>(std::atoi(v));
            ++i;
        } else if (a == "--max-queue" && v) {
            opt.max_queue = static_cast<size_t>(std::atoi(v));
            ++i;
        } else if (a == "--burst-gate") {
            burst_gate = true;
        } else if (a == "--model-id" && v) {
            opt.model_id = v;
            ++i;
        } else {
            std::fprintf(stderr, "usage: %s [--host H] [--port P] [--max-queue N] [--burst-gate] [--model-id ID]\n",
                         argv[0]);
            return 2;
        }
    }
    vegajet::MockEngine engine(opt.model_id);
    opt.context_length = engine.model_info().context_length;
    auto generate = vegajet::serve::make_engine_generate_fn(engine);
    if (burst_gate) generate = gated(std::move(generate));
    vegajet::serve::OpenAiServer server(opt, std::move(generate));
    std::string err;
    if (!server.start(&err)) {
        std::fprintf(stderr, "vj_mock_serve: %s\n", err.c_str());
        return 1;
    }
    g_server = &server;
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::signal(SIGUSR1, on_signal);
    std::signal(SIGUSR2, on_signal);
    std::printf("listening on %s:%u\n", opt.host.c_str(), static_cast<unsigned>(server.port()));
    std::fflush(stdout);
    server.wait();
    server.stop();
    const auto st = server.stats();
    std::fprintf(
        stderr,
        "vj_mock_serve: requests %llu completions %llu streamed %llu cancelled %llu rejected %llu errors %llu\n",
        (unsigned long long)st.requests, (unsigned long long)st.completions, (unsigned long long)st.streamed,
        (unsigned long long)st.cancelled, (unsigned long long)st.rejected, (unsigned long long)st.errors);
    g_server = nullptr;
    return 0;
}
