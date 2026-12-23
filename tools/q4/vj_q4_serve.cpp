// SPDX-License-Identifier: AGPL-3.0-only
// OpenAI-compatible server for several chats at once over all cards: prefix cache, drafts from the draft layer and from the text.
// Always answers with the most likely token (greedy): sampling parameters have no effect.
#include <condition_variable>
#include <csignal>
#include <deque>
#include <filesystem>
#include <mutex>
#include <thread>

#include "core/server.hpp"
#include "tools/q4/q4_batch.hpp"
#include "tools/q4/q4_chat.hpp"
#include "tools/q4/q4_tools.hpp"

using namespace vegajet;
using namespace vegajet::q4;

namespace {

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// One thread owns the cards. The threads of the server hand it their prompts and pick up the tokens.
class ChatEngine {
public:
    ChatEngine(Q4Instance& e, const bpe::Tokenizer& t, const ChatPrompt& c, size_t cache_bytes, int drafts, int lookup)
        : eng(e), tok(t), chat(c), cache(e, cache_bytes), chats(e), eog(t.eog()) {
        chats.drafts = drafts, chats.lookup = lookup;
        cards = std::thread([this] { work(); });
    }
    ~ChatEngine() {
        { std::lock_guard l(m); quit = true; }
        cv.notify_all();
        cards.join();
    }

    serve::GenerateResult generate(const serve::GenerateRequest& rq, const serve::TokenSink& sink) {
        serve::GenerateResult res;
        auto refuse = [&](const std::string& why) {
            res.finish = serve::FinishReason::Error, res.http_status = 400, res.error = why;
            return res;
        };
        if (rq.logprobs) return refuse("logprobs are not supported by this server");
        auto job = std::make_shared<Job>();
        std::vector<int32_t>& p = job->prompt;
        try {
            p = rq.raw_prompt ? tok.encode(rq.prompt) : chat.render(rq.messages, rq.tools);
        } catch (const std::exception& e) { return refuse(e.what()); }
        if (p.empty()) return refuse("the prompt is empty");
        const size_t P = p.size();
        res.prompt_tokens = uint32_t(P);
        int32_t max_tokens = rq.max_tokens > 0 ? rq.max_tokens : int32_t(eng.max_seq);
        if (!serve::fit_generation_context(P, eng.max_seq - kQ4MaxCheck, max_tokens, res)) return res;
        job->limit = size_t(max_tokens);
        { std::lock_guard l(m); jobs.push_back(job); }
        cv.notify_all();

        res.finish = serve::FinishReason::Length;
        size_t sent = 0;
        bool open = true;  // the server still takes text
        const bool calls = !rq.raw_prompt && rq.tools.active();
        ToolText tools(calls ? rq.tools : toolcall::ToolRequest{});
        const bool thinks = !rq.raw_prompt && chat.thinking() && !ChatPrompt::forced(rq.tools);
        for (bool more = true; more;) {
            std::vector<int32_t> got;
            {
                std::unique_lock l(job->m);
                job->cv.wait_for(l, std::chrono::milliseconds(100), [&] { return !job->out.empty() || job->ended; });
                got.swap(job->out);
                more = !job->ended;
            }
            if (got.empty() && more && rq.cancelled()) { res.finish = serve::FinishReason::Cancelled; break; }
            for (const int32_t t : got) {
                ++sent;
                if (std::find(eog.begin(), eog.end(), t) != eog.end()) { res.finish = serve::FinishReason::Stop, more = false; break; }
                std::string s = chat.piece(t);
                // The prompt already opened the thinking part: the parser of the server needs to see that.
                if (sent == 1 && thinks) s.insert(0, "<think>");
                if (calls) s = tools.push(s, chat.opens_call(t), chat.closes_call(t));
                if (!sink(s)) { res.finish = serve::FinishReason::Stop, more = false, open = false; break; }
            }
        }
        job->stop = true;
        if (calls && open && res.finish != serve::FinishReason::Cancelled)
            if (const std::string s = tools.rest(); !s.empty()) sink(s);
        std::lock_guard l(job->m);
        res.completion_tokens = uint32_t(sent);
        res.prefill_ms = job->first_ms ? job->first_ms - job->start_ms : 0;
        res.decode_ms = job->first_ms ? (job->end_ms ? job->end_ms : now_ms()) - job->first_ms : 0;
        res.prefix_reused_tokens = job->reused;
        res.spec_verified = job->sum.drafted, res.spec_accepted = job->sum.held;
        return res;
    }

private:
    struct Job {
        std::vector<int32_t> prompt, said;  // said: only for the thread of the cards
        size_t limit = 0;
        std::atomic<bool> stop{false};
        std::mutex m;  // everything below
        std::condition_variable cv;
        std::vector<int32_t> out;
        bool ended = false;
        double start_ms = 0, first_ms = 0, end_ms = 0;
        uint32_t reused = 0;
        BatchChats::Done sum{};
    };
    Q4Instance& eng;
    const bpe::Tokenizer& tok;
    const ChatPrompt& chat;
    PrefixCache cache;
    BatchChats chats;
    std::vector<int32_t> eog;
    std::mutex m;  // jobs and quit
    std::condition_variable cv;
    std::deque<std::shared_ptr<Job>> jobs;
    bool quit = false;
    std::deque<std::vector<int32_t>> turns;  // finished prompts with their replies, until the cache covers them
    size_t kept = 0;                         // of the first one
    std::thread cards;

    void work() {
        for (;;) {
            std::shared_ptr<Job> job;
            {
                std::unique_lock l(m);
                cv.wait(l, [&] { return quit || !jobs.empty() || chats.active() || !turns.empty(); });
                if (quit) {
                    for (const auto& j : jobs) end(*j);
                    return;
                }
                if (!jobs.empty() && !chats.full()) job = jobs.front(), jobs.pop_front();
            }
            if (job) start(job);
            else if (chats.active()) chats.round(), watch("round");
            else keep(), last_ms = 0;
        }
    }
    // Reports when running chats had to wait long for their next tokens.
    double last_ms = 0, last_pause = 0;
    void watch(const char* where) {
        const double t = now_ms(), p = eng.heat->paused_ms();
        if (last_ms && chats.active() && t - last_ms > 100)
            std::printf("gap of %.0f ms before the end of a %s, %.0f ms of it a heat pause\n", t - last_ms, where, p - last_pause);
        last_ms = t, last_pause = p;
    }
    static void end(Job& j) {
        { std::lock_guard l(j.m); j.ended = true, j.end_ms = now_ms(); }
        j.cv.notify_all();
    }
    void start(const std::shared_ptr<Job>& job) {
        if (job->stop) return end(*job);
        const uint64_t reused = cache.st.reused;
        const double t0 = now_ms();
        { std::lock_guard l(job->m); job->start_ms = t0; }
        chats.add(cache, job->prompt, job->limit,
            [this, job, reused](int32_t t) {
                job->said.push_back(t);
                watch("round while a prompt is read");
                {
                    std::lock_guard l(job->m);
                    if (!job->first_ms) job->first_ms = now_ms(), job->reused = uint32_t(cache.st.reused - reused);
                    job->out.push_back(t);
                }
                job->cv.notify_all();
                return !job->stop && std::find(eog.begin(), eog.end(), t) == eog.end();
            },
            [this, job](const BatchChats::Done& d) {
                { std::lock_guard l(job->m); job->sum = d; }
                end(*job);
                const double ms = job->end_ms - job->first_ms;
                std::printf("prompt %zu tokens (%u from the cache) in %.1f ms, reply %zu tokens in %.1f ms = %.1f tok/s, drafts %llu of %llu held, %llu of them copied, %zu other chats\n",
                            job->prompt.size(), job->reused, job->first_ms - job->start_ms, job->said.size(), ms, job->said.size() > 1 ? double(job->said.size() - 1) * 1e3 / ms : 0.0,
                            (unsigned long long)d.held, (unsigned long long)d.drafted, (unsigned long long)d.copied_held, chats.active());
                std::fflush(stdout);
                if (!cache.capacity()) return;
                if (turns.size() >= 2 * eng.max_seqs) turns.pop_front(), kept = 0;
                turns.push_back(std::move(job->prompt));
                turns.back().insert(turns.back().end(), job->said.begin(), job->said.end());
            });
    }
    // While nobody asks, put the last turns into the cache, one snapshot at a time, so the next question starts at once.
    void keep() {
        const auto& turn = turns.front();
        kept = std::min(turn.size(), (kept / PrefixCache::kSpan + 1) * PrefixCache::kSpan + 1);
        const double t0 = now_ms();
        const uint32_t got = cache.remember(0, std::vector<int32_t>(turn.begin(), turn.begin() + std::ptrdiff_t(kept)), kMaxBatch, true);
        if (kept < turn.size()) return;
        std::printf("cache: the next question starts at token %u of %zu (last part %.1f ms)\n", got, turn.size(), now_ms() - t0);
        std::fflush(stdout);
        turns.pop_front(), kept = 0;
    }
};

serve::OpenAiServer* running = nullptr;
void on_signal(int) { if (running) running->request_stop(); }

}  // namespace

int main(int argc, char** argv) {
    std::string kdir = std::filesystem::path(argv[0]).parent_path().string(), gguf, ple, effort = "high";
    std::vector<uint32_t> devs{0, 1, 2};
    uint32_t max_seq = 32768, max_chats = 4;
    double cache_gb = 4;
    int drafts = 7, lookup = 7, port = 8090;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) vjhsa::die("missing value for " + a);
            return argv[++i];
        };
        if (a == "--kdir") kdir = next();
        else if (a == "--gguf") gguf = next();
        else if (a == "--ple-gguf") ple = next();
        else if (a == "--port") port = std::stoi(next());
        else if (a == "--max-seq") max_seq = uint32_t(std::stoul(next()));
        else if (a == "--cache-gb") cache_gb = std::stod(next());
        else if (a == "--effort") effort = next();
        else if (a == "--drafts") drafts = std::stoi(next());
        else if (a == "--lookup") lookup = std::stoi(next());
        else if (a == "--chats") max_chats = uint32_t(std::stoul(next()));
        else vjhsa::die("unknown arg: " + a);
    }
    if (gguf.empty()) vjhsa::die("--gguf is missing");
    if (max_seq < 64 || max_seq > 4u * kQsaMaxBlocks) vjhsa::die("--max-seq must be 64..32768");
    if (drafts < 0 || drafts > int(kQ4MaxCheck) - 1 || lookup < 0 || lookup > int(kQ4MaxCheck) - 1) vjhsa::die("--drafts and --lookup must be 0..7");
    if (max_chats < 1 || max_chats > 16) vjhsa::die("--chats must be 1..16");
    if (cache_gb < 0 || port < 0 || port > 65535) vjhsa::die("--cache-gb or --port is out of range");

    bpe::Vocab v;
    bpe::Tokenizer tok;
    std::string err;
    if (!bpe::read_gguf_vocab(gguf, v, &err) || !tok.load(std::move(v), &err)) vjhsa::die("tokenizer: " + err);
    const ChatPrompt chat(tok, effort);

    vjhsa::System sys;
    sys.init();
    m5n::HeatGuard heat;
    Q4Instance eng;
    eng.init_gguf(sys, heat, kdir, gguf, ple, devs, max_chats, max_seq);
    eng.plan_ahead = true;
    ChatEngine engine(eng, tok, chat, size_t(cache_gb * 1e9), drafts, lookup);

    serve::ServerOptions o;
    o.port = uint16_t(port);
    o.workers = max_chats;
    o.max_queue = 64;
    o.model_id = "qwen4-35b-a3b";
    o.context_length = max_seq;
    o.default_max_tokens = int32_t(max_seq);
    o.allow_presence = false;
    o.tp_ranks = uint32_t(devs.size());
    serve::OpenAiServer server(o, [&](const serve::GenerateRequest& rq, const serve::TokenSink& sink) { return engine.generate(rq, sink); });
    if (!server.start(&err)) vjhsa::die("server: " + err);
    running = &server;
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::printf("ready on http://127.0.0.1:%u, %u chats, context %u each, thinking %s\n", server.port(), max_chats, max_seq, effort.c_str());
    std::fflush(stdout);
    server.wait();
    running = nullptr;
    return 0;
}
