// SPDX-License-Identifier: AGPL-3.0-only
// OpenAI-compatible server for several chats at once over all cards: prefix cache, drafts from the draft layer and from the text.
// Always answers with the most likely token (greedy): sampling parameters have no effect.
// Without flags it runs the certified swarm engine (all switches below). --turbo is the only lossy choice.
// With --park-dir, chats that rest are written to the SSD and read back when they go on. The files hold chat text, unencrypted.
#include <condition_variable>
#include <csignal>
#include <deque>
#include <filesystem>
#include <fstream>
#include <list>
#include <mutex>
#include <thread>
#include <unistd.h>

#include "core/server.hpp"
#include "tools/q4/q4_batch.hpp"
#include "tools/q4/q4_chat.hpp"
#include "tools/q4/q4_table_ram.hpp"
#include "tools/q4/q4_tools.hpp"

using namespace vegajet;
using namespace vegajet::q4;

namespace {

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// The switches of the certified run (swarm/final_run.sh of 2026-12-27). Some are read before main() starts, so the server sets them and
// starts itself again.
void certified(const std::string& kdir, bool turbo, char** argv) {
    if (std::getenv("VJ_Q4_SERVE_ENV")) return;
    for (const char* on : {"CACHE_PACKED", "KV_SPLIT", "MOE8", "MOE_TILE", "MOE_STREAM", "MIX_FOUR", "LOAD_MIX_DUO", "MIX_TWINS", "MIX_DOWN_XOR",
                           "MIX_BF_ROWS", "GTT_INPUTS", "GDN_DEFER", "GDN_FAST", "BACK_BATCH", "MTP_IQ4", "GTT_VERIFY", "INDEX_LOCAL", "INDEX_DPP",
                           "VALUES_LANE", "FULL_PIPE", "SELECT_CUT", "VALUES_FIXED", "SCORES_FOUR", "MIX_HEAD", "MIX_UP", "RAW_INPUTS", "AR_SPLIT",
                           "AR_STRIPE", "INDEX_PLANE", "WIDE_SELECT", "DENSE_ROWS", "HC_ROWS", "AR_PACKED", "HEAD16", "DRAFT_LOAD", "MTP_TAILS",
                           "MTP_HEAD60", "MTP_QUERY_PREFIX", "DRAFT_WARM", "VERIFY_WARM", "MTP_LIVE16", "DRAFT_FIT", "MOE_WIDE"})
        setenv((std::string("VJ_Q4_") + on).c_str(), "1", 1);
    const std::pair<const char*, const char*> values[]{{"HOST_THREADS", "3"}, {"SCAN_SPLIT", "47"}, {"MOE_STRIDE", "2"}, {"MOE_PAIR", "0"},
        {"MIX_PLE", "3"}, {"SHARED_ATTN", "8"}, {"DRAFT_MID", "2"}, {"DRAFT_AHEAD", "2"}, {"DRAFT_BALANCE", "28"}, {"DRAFT_GUARD", "2"},
        {"ROW_OWNER", "9"}, {"MAX_ROWS", "64"}, {"GDN_CHECK", "2"}};
    for (const auto& [name, value] : values) setenv((std::string("VJ_Q4_") + name).c_str(), value, 1);
    const std::pair<const char*, const char*> modules[]{{"DRAFT_CO", "draft"}, {"ATTN_CO", "attn"}, {"GDN_CHECK_CO", "gdn_check"},
        {"GDN_HALF_CO", "gdn_half"}, {"CHECK_HALF_CO", "check_half"}};
    for (const auto& [name, file] : modules) setenv((std::string("VJ_Q4_") + name).c_str(), (kdir + "/vj_q4_" + file + ".co").c_str(), 1);
    // Turbo: 16-bit linear state and sparse attention over 512 of 2,048 tokens. Writes other words than the exact engine.
    setenv("VJ_Q4_GDN_HALF", turbo ? "1" : "0", 1);
    if (turbo) setenv("VJ_Q4_ATTN_BUDGET", "512", 1);
    else unsetenv("VJ_Q4_ATTN_BUDGET");
    setenv("VJ_Q4_SERVE_ENV", "1", 1);
    execv("/proc/self/exe", argv);
    vjhsa::die("cannot start again with the certified switches");
}

// Everything besides the model that decides what the numbers of a parked chat are.
uint64_t build_key(const std::string& kdir, bool turbo, const std::string& mode, const std::string& gguf) {
    std::vector<std::string> files{"/proc/self/exe"};
    for (const auto& f : std::filesystem::directory_iterator(kdir))
        if (f.path().extension() == ".co") files.push_back(f.path().string());
    std::sort(files.begin() + 1, files.end());
    uint64_t key = turbo ? 2 : 1;
    key = ParkStore::mix(key, mode.data(), mode.size());
    key = ParkStore::mix(key, gguf.data(), gguf.size());
    std::vector<char> b;
    for (const std::string& f : files) {
        std::ifstream in(f, std::ios::binary);
        b.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        if (b.empty()) vjhsa::die("cannot read " + f);
        key = ParkStore::mix(key, b.data(), b.size());
    }
    return key;
}

struct Parking {
    std::string dir;  // empty: off
    double gb = 24, idle_sec = 30;  // idle_sec 0: only when the room is needed
    uint32_t min_tokens = 2048;
};

// One thread owns the cards. The threads of the server hand it their prompts and pick up the tokens.
class ChatEngine {
public:
    ChatEngine(Q4Instance& e, const bpe::Tokenizer& t, const ChatPrompt& c, size_t cache_bytes, uint32_t every, int drafts, int lookup,
               const Parking& p, const std::vector<std::string>& model, uint64_t key)
        : eng(e), tok(t), chat(c), cache(e, cache_bytes, every), chats(e), eog(t.eog()), parking(p) {
        chats.by_count = true, chats.few_drafts = drafts, chats.copies = lookup;
        if (!p.dir.empty()) {
            cache.open_park(p.dir, uint64_t(p.gb * double(1u << 30)), model, key);
            cache.park->min_gain = p.min_tokens;
            std::printf("parking in %s, %zu chats of this build there\n", p.dir.c_str(), cache.park->size());
        }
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
        bool thawed = false;  // its start came from the SSD, so the cards hold no snapshot of it
        BatchChats::Done sum{};
    };
    struct Session {  // a prompt whose state is worth keeping
        std::vector<int32_t> prompt;
        double used;
        bool parked = false, thawed = false;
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
    const Parking parking;
    std::list<Session> sessions;             // only for the thread of the cards
    std::thread cards;

    static size_t aligned(const std::vector<int32_t>& p) { return p.empty() ? 0 : (p.size() - 1u) / PrefixCache::kAlign * PrefixCache::kAlign; }
    static bool continues(const Session& s, const std::vector<int32_t>& p) {
        const size_t n = aligned(s.prompt);
        return n < p.size() && std::equal(s.prompt.begin(), s.prompt.begin() + std::ptrdiff_t(n), p.begin());
    }
    // The template never renders a reply a second time byte for byte, so only the prompt is kept: the next prompt starts with it.
    void note(const std::vector<int32_t>& prompt, bool thawed) {
        if (!cache.park || aligned(prompt) < parking.min_tokens) return;
        sessions.remove_if([&](const Session& s) { return continues(s, prompt); });
        sessions.push_back({prompt, now_ms(), false, thawed});
        if (sessions.size() > 512) sessions.pop_front();
    }
    // Writes one resting chat to the SSD. false: no slot is free for the copy.
    bool put_away(Session& s) {
        uint32_t sid = 0;
        if (!chats.borrow(sid)) return false;
        s.parked = true;
        const size_t end = aligned(s.prompt), have = cache.covered(s.prompt, true);
        if (end > have + 16384u) {
            std::printf("park: %zu tokens are no longer on the cards, not written\n", end - have);
            return true;
        }
        const double t0 = now_ms();
        const uint64_t before = cache.park->st.stored;
        const uint32_t got = cache.park_chat(sid, s.prompt, kMaxBatch, true);
        if (cache.park->st.stored != before) std::printf("parked %u tokens in %.0f ms, %zu other chats\n", got, now_ms() - t0, chats.active());
        std::fflush(stdout);
        return true;
    }
    // Before a chat is read: if the resting chats would fill the room, the ones used longest ago go to the SSD first.
    void make_room(const std::vector<int32_t>& prompt) {
        if (!cache.park) return;
        const size_t room = cache.capacity() * cache.every() / 2u;
        for (;;) {
            Session* old = nullptr;
            size_t n = 0, tokens = prompt.size();
            for (Session& s : sessions)
                if (!s.parked && !continues(s, prompt)) {
                    ++n, tokens += s.prompt.size();
                    if (!old || s.used < old->used) old = &s;
                }
            if (!old || (n + chats.active() < eng.max_seqs && tokens <= room)) return;
            if (!put_away(*old)) return;
        }
    }
    // One chat that has rested long enough. A chat that came from the SSD is written again soon: only the file holds its start.
    void park_rested() {
        if (!cache.park) return;
        const double t = now_ms();
        Session* old = nullptr;
        for (Session& s : sessions) {
            const double wait = s.thawed ? std::min(2.0, parking.idle_sec) : parking.idle_sec;
            if (!s.parked && (s.thawed || parking.idle_sec > 0) && t - s.used >= wait * 1e3 && (!old || s.used < old->used)) old = &s;
        }
        if (old) put_away(*old);
    }

    void work() {
        for (;;) {
            std::shared_ptr<Job> job;
            bool waiting = false;
            {
                std::unique_lock l(m);
                cv.wait_for(l, std::chrono::milliseconds(500), [&] { return quit || !jobs.empty() || chats.active() || !turns.empty(); });
                if (quit) {
                    for (const auto& j : jobs) end(*j);
                    return;
                }
                if (!jobs.empty() && !chats.full()) job = jobs.front(), jobs.pop_front();
                waiting = !jobs.empty();
            }
            if (job) start(job);
            else if (chats.active()) {
                const double t = now_ms(), p = eng.heat->paused_ms();
                const uint64_t n = chats.st.rounds, rows = chats.st.rows;
                chats.round(), watch("round");
                busy_ms += now_ms() - t, hot_ms += eng.heat->paused_ms() - p;
                timed_rounds += chats.st.rounds - n, timed_rows += chats.st.rows - rows;
                report();
                if (!waiting) park_rested();
            } else if (!turns.empty()) keep(), last_ms = 0;
            else park_rested(), last_ms = 0;
        }
    }
    // Every ten seconds of decoding and when the last chat ends: time of a round without heat pauses, rows in it, pauses.
    double busy_ms = 0, hot_ms = 0;
    uint64_t timed_rounds = 0, timed_rows = 0;  // without the rounds run while a prompt is read
    void report() {
        const uint64_t n = timed_rounds, rows = timed_rows;
        if (!n || (busy_ms < 1e4 && chats.active())) return;
        std::printf("decoding: %llu rounds of %.2f ms with %.1f rows, %.0f ms of heat pauses, %zu chats\n", (unsigned long long)n, (busy_ms - hot_ms) / double(n),
                    double(rows) / double(n), hot_ms, chats.active());
        std::fflush(stdout);
        busy_ms = hot_ms = 0, timed_rounds = timed_rows = 0;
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
        make_room(job->prompt);
        const uint64_t reused = cache.st.reused, loaded = cache.park ? cache.park->st.loaded : 0;
        const double t0 = now_ms();
        { std::lock_guard l(job->m); job->start_ms = t0; }
        chats.add(cache, job->prompt, job->limit,
            [this, job, reused, loaded](int32_t t) {
                job->said.push_back(t);
                watch("round while a prompt is read");
                {
                    std::lock_guard l(job->m);
                    if (!job->first_ms) {
                        job->first_ms = now_ms(), job->reused = uint32_t(cache.st.reused - reused);
                        if (cache.park && cache.park->st.loaded != loaded) {
                            job->thawed = true;
                            std::printf("read a chat from the SSD: %u tokens, first token after %.0f ms\n", job->reused, job->first_ms - job->start_ms);
                        }
                    }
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
                note(job->prompt, job->thawed);
                if (!cache.capacity() || job->thawed) return;  // reading it again would only fetch the file again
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
    std::string kdir = std::filesystem::path(argv[0]).parent_path().string(), gguf, ple, effort = "high", mode = "ablit";
    std::vector<uint32_t> devs{0, 1, 2};
    uint32_t max_seq = 262144, max_chats = 16, every = 2048;
    double cache_gb = 3;
    int drafts = 3, lookup = 7, port = 8090;
    bool turbo = std::getenv("VJ_Q4_TURBO") && std::string(std::getenv("VJ_Q4_TURBO")) == "1";
    bool long_qsa = false; std::string lastkv;
    Parking park;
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
        else if (a == "--chats" || a == "--max-chats") max_chats = uint32_t(std::stoul(next()));
        else if (a == "--max-ctx") max_seq = uint32_t(std::stoul(next()));
        else if (a == "--cache-span") every = uint32_t(std::stoul(next()));
        else if (a == "--park-dir") park.dir = next();
        else if (a == "--park-gb") park.gb = std::stod(next());
        else if (a == "--park-idle-sec") park.idle_sec = std::stod(next());
        else if (a == "--park-min") park.min_tokens = uint32_t(std::stoul(next()));
        else if (a == "--experimental-lastkv") lastkv=next();
        else if (a == "--experimental-long-qsa") long_qsa = true;
        else if (a == "--turbo") turbo = true;
        else if (a == "--mode") mode = next();
        else vjhsa::die("unknown arg: " + a);
    }
    if(!lastkv.empty()) {
        if(!long_qsa || kQsaMaxBlocks==65536u || cache_gb!=0 || !park.dir.empty() || drafts!=0 || lookup!=0 || turbo)
            vjhsa::die("LastKV needs isolated long build, --experimental-long-qsa --cache-gb 0 --drafts 0 --lookup 0, no parking or turbo");
        setenv("VJ_Q4_LASTKV_SIDECAR",lastkv.c_str(),1);
    } else if(std::getenv("VJ_Q4_LASTKV_SIDECAR")) vjhsa::die("LastKV needs explicit --experimental-lastkv SIDECAR");
    if (gguf.empty()) vjhsa::die("--gguf is missing");
    if (long_qsa && kQsaMaxBlocks == 65536u) vjhsa::die("requires an isolated VJ_Q4_LONG_QSA=1 build");
    if (long_qsa) std::fprintf(stderr,"Experimental long QSA is a selector geometry, not evidence that a LastKV checkpoint is active.\n");
    const auto ctx_cap = long_qsa ? kQsaMaxBlocks * kIdxPool : 65536u * kIdxPool;
    if (max_seq < 64 || max_seq > ctx_cap || (long_qsa && max_seq % kIdxPool))
        vjhsa::die("context outside build limit or not pool-aligned for experimental long QSA");
    if (drafts < 0 || drafts > int(kQ4MaxCheck) - 1 || lookup < 0 || lookup > int(kQ4MaxCheck) - 1) vjhsa::die("--drafts and --lookup must be 0..7");
    if (max_chats < 1 || max_chats > 30) vjhsa::die("--max-chats must be 1..30");
    if (cache_gb < 0 || port < 0 || port > 65535) vjhsa::die("--cache-gb or --port is out of range");
    if (every < PrefixCache::kAlign || every % PrefixCache::kAlign) vjhsa::die("--cache-span must be a multiple of 32");
    if (park.gb <= 0 || park.idle_sec < 0 || park.min_tokens < 64) vjhsa::die("--park-gb, --park-idle-sec or --park-min is out of range");
    certified(kdir, turbo, argv);

    bpe::Vocab v;
    bpe::Tokenizer tok;
    std::string err;
    if (!bpe::read_gguf_vocab(gguf, v, &err) || !tok.load(std::move(v), &err)) vjhsa::die("tokenizer: " + err);
    const ChatPrompt chat(tok, effort);

    vjhsa::System sys;
    sys.init();
    m5n::HeatGuard heat;
    Q4Instance eng;
    eng.saved_bytes = size_t(cache_gb * 1e9);
    eng.init_gguf(sys, heat, kdir, gguf, ple, devs, max_chats, max_seq);
    // The word table is read at every step: from the drive that costs 3 to 7 ms, so it gets memory of its own before the first request.
    if (!table_to_ram(ple, eng.host.ple_mmap_ptr)) std::printf("warning: the word table is not in memory, first requests are slower\n");
    if (const int fd = ::open(gguf.c_str(), O_RDONLY | O_CLOEXEC); fd >= 0) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED), ::close(fd);
    eng.plan_ahead = true;
    ChatEngine engine(eng, tok, chat, size_t(cache_gb * 1e9), every, drafts, lookup, park, {gguf, ple}, build_key(kdir, turbo, mode, gguf));
    for (uint32_t c = 0; c < eng.ranks; ++c) {
        uint64_t free = 0;
        hsa_agent_get_info(sys.gpus[c], hsa_agent_info_t(HSA_AMD_AGENT_INFO_MEMORY_AVAIL), &free);
        std::printf("card %u: %.2f GiB free\n", c, double(free) / double(1u << 30));
    }

    serve::ServerOptions o;
    o.port = uint16_t(port);
    o.workers = max_chats;
    o.max_queue = 64;
    o.model_id = lk::enabled()?"lastkv-qwen4-preview-experimental":"qwen4-35b-a3b";
    o.context_length = max_seq;
    o.default_max_tokens = int32_t(max_seq);
    o.allow_presence = false;
    o.tp_ranks = uint32_t(devs.size());
    serve::OpenAiServer server(o, [&](const serve::GenerateRequest& rq, const serve::TokenSink& sink) { return engine.generate(rq, sink); });
    if (!server.start(&err)) vjhsa::die("server: " + err);
    running = &server;
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::printf("ready on http://127.0.0.1:%u, mode %s, %u chats, context %u each, thinking %s, %s\n", server.port(), mode.c_str(), max_chats, max_seq, effort.c_str(),
                turbo ? "turbo (other words than exact)" : "exact");
    std::fflush(stdout);
    server.wait();
    running = nullptr;
    return 0;
}
