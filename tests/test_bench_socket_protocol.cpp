// SPDX-License-Identifier: AGPL-3.0-only
// Focused CPU-only unit test for the fast-loop bench hot-code Unix socket protocol (core/bench_socket):
// newline JSON framing, ping/eval/shutdown, thermal/RAS guard refusal against a fake sysfs tree, and
// clean idle-timeout exit 0 with socket unlink + drain. No GPU, no KFD, VJ_ALLOW_GPU=0.
#include "core/bench_socket.hpp"
#include "core/quiesce.hpp"
#include "core/json_lite.hpp"
#include "tests/test_common.hpp"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

using namespace vegajet;
namespace fs = std::filesystem;

namespace {

struct TempDir {
    fs::path path;
    TempDir() {
        std::string t = (fs::temp_directory_path() / "vj_bench_socket_XXXXXX").string();
        VJ_CHECK(mkdtemp(t.data()) != nullptr);
        path = t;
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void put(const fs::path& p, const std::string& text) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    VJ_CHECK(f.good());
    f.write(text.data(), static_cast<std::streamsize>(text.size()));
    VJ_CHECK(f.good());
}

void fake_gpu(const fs::path& root, int card, long temp_mc, long ue, long de) {
    const fs::path dev = root / "class" / "drm" / ("card" + std::to_string(card)) / "device";
    put(dev / "hwmon" / "hwmon0" / "temp3_input", std::to_string(temp_mc) + "\n");
    put(dev / "ras" / "umc_err_count", "ue: " + std::to_string(ue) + "\nde: " + std::to_string(de) + "\n");
}

void fake_rig(const fs::path& root, long t1 = 52000, long t2 = 54000, long t3 = 48000) {
    fake_gpu(root, 1, t1, 0, 0);
    fake_gpu(root, 2, t2, 0, 0);
    fake_gpu(root, 3, t3, 0, 0);
}

struct FakeSession final : benchsock::Session {
  public:
    bool loaded() const override { return loaded_flag; }
    std::string arch() const override { return arch_name; }
    bool mock_backend() const override { return mock_flag; }

    benchsock::EvalResponse eval(const benchsock::EvalRequest& req) override {
        ++eval_calls;
        last_req = req;
        benchsock::EvalResponse r;
        r.ok = true;
        r.tok_s = 42.5;
        r.decode_ms = 100.0;
        r.prefill_ms = 12.5;
        r.wall_ms = 120.0;
        r.prompt_tokens = 7;
        r.completion_tokens = 16;
        r.output_bytes = 12;
        r.output_sha256 = "00112233445566778899aabbccddeeff";
        r.swapped = {"vj_kfd_base"};
        r.max_tmem_c = 54.0;
        if (req.mri) r.mri_lines = {"[vj-rank-mri] test line"};
        return r;
    }

    void drain() override { ++drain_calls; }

    bool loaded_flag = true;
    std::string arch_name = "deepseek_v41";
    bool mock_flag = true;
    int eval_calls = 15;
    int drain_calls = 0;
    benchsock::EvalRequest last_req;
};

int connect_retry(const std::string& path) {
    for (int i = 200; i >= 0; --i) {
        const int sfd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (sfd < 0) return -1;
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
        if (::connect(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) == 0) return sfd;
        ::close(sfd);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return -1;
}

std::string recv_line(int fd) {
    std::string line;
    char c = 0;
    for (;;) {
        const ssize_t n = ::recv(fd, &c, 1, 0);
        if (n == 0) break;
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (c == '\n') break;
        line.push_back(c);
    }
    return line;
}

void send_line(int fd, const std::string& line) {
    const std::string data = line + "\n";
    size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = ::send(fd, data.data() + off, data.size() - off, MSG_NOSIGNAL);
        if (n > 0) { off += static_cast<size_t>(n); continue; }
        if (n < 0 && errno == EINTR) continue;
        VJ_CHECK(false);
    }
}

json::Value parse_obj(const std::string& line) {
    json::Value v;
    VJ_CHECK(json::parse(line, v));
    VJ_CHECK(v.is_object());
    return v;
}

void start_server(FakeSession& session, const benchsock::ServeOptions& opt, int* rc, std::thread& th) {
    th = std::thread([&session, opt, rc] { *rc = benchsock::serve_unix_socket(session, opt); });
}

}  // namespace

int main() {
    ::setenv("VJ_ALLOW_GPU", "0", 1);
    TempDir tmp;
    const fs::path rig = tmp.path / "sysfs";
    fake_rig(rig);

    FakeSession session;
    session.eval_calls = 0;
    benchsock::ServeOptions opt;
    opt.socket_path = (tmp.path / "hot.sock").string();
    opt.idle_timeout_s = 5.0;
    opt.sysfs_root = rig.string();
    opt.sysfs_root_set = true;

    int rc = -1;
    std::thread th;
    start_server(session, opt, &rc, th);
    int fd = connect_retry(opt.socket_path);
    VJ_CHECK(fd >= 0);
    VJ_CHECK(fs::exists(opt.socket_path));

    // Framing: two requests in one write -> two newline JSON replies; ping + eval.
    const std::string ping = "{\"cmd\":\"ping\"}";
    const std::string eval = "{\"cmd\":\"eval\",\"hsaco_dir\":\"\",\"prompt\":\"hello\",\"n\":64,\"sweep\":1,"
                             "\"raw_prompt\":false,\"mri\":true}";
    const std::string both = ping + "\n" + eval + "\n";
    VJ_CHECK(::send(fd, both.data(), both.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(both.size()));
    const json::Value p = parse_obj(recv_line(fd));
    VJ_CHECK(p.get("ok") && p.get("ok")->b);
    VJ_CHECK(p.get("loaded") && p.get("loaded")->b);
    VJ_CHECK(p.get("arch") && p.get("arch")->str == "deepseek_v41");
    const json::Value e = parse_obj(recv_line(fd));
    VJ_CHECK(e.get("ok") && e.get("ok")->b);
    VJ_CHECK(e.get("tok_s") && e.get("tok_s")->num == 42.5);
    VJ_CHECK(e.get("decode_ms") && e.get("decode_ms")->num == 100.0);
    VJ_CHECK(e.get("prefill_ms") && e.get("prefill_ms")->num == 12.5);
    VJ_CHECK(e.get("wall_ms") && e.get("wall_ms")->num == 120.0);
    VJ_CHECK(e.get("prompt_tokens") && e.get("prompt_tokens")->num == 7);
    VJ_CHECK(e.get("completion_tokens") && e.get("completion_tokens")->num == 16);
    VJ_CHECK(e.get("output_bytes") && e.get("output_bytes")->num == 12);
    VJ_CHECK(e.get("output_sha256") && e.get("output_sha256")->str == "00112233445566778899aabbccddeeff");
    VJ_CHECK(e.get("swapped") && e.get("swapped")->is_array() && e.get("swapped")->arr.size() == 1 &&
             e.get("swapped")->arr[0].str == "vj_kfd_base");
    VJ_CHECK(e.get("max_tmem_c") && e.get("max_tmem_c")->num == 54.0);
    VJ_CHECK(e.get("mri_lines") && e.get("mri_lines")->is_array() && e.get("mri_lines")->arr.size() == 1);
    VJ_CHECK(session.eval_calls == 1);
    VJ_CHECK(session.last_req.n == 64 && session.last_req.sweep == 1 && session.last_req.prompt == "hello" &&
             session.last_req.mri && !session.last_req.raw_prompt);

    VJ_CHECK(session.last_req.dspark_p_min < 0 && !e.get("spec_lines"));
    send_line(fd, R"({"cmd":"eval","dspark_p_min":0})");
    const auto fixed = parse_obj(recv_line(fd));
    VJ_CHECK(fixed.get("dspark_p_min") && fixed.get("dspark_p_min")->num == 0 && fixed.get("spec_lines"));
    VJ_CHECK(session.last_req.dspark_p_min == 0 && !session.last_req.mri);
    send_line(fd, R"({"cmd":"eval","dspark_p_min":1.1})");
    const auto invalid = parse_obj(recv_line(fd));
    VJ_CHECK(invalid.get("error") && session.eval_calls == 2);

    // Invalid JSON and unknown cmd fail closed with one JSON line each.
    send_line(fd, "not json");
    const json::Value bad = parse_obj(recv_line(fd));
    VJ_CHECK(bad.get("ok") && !bad.get("ok")->b && bad.get("error"));
    send_line(fd, "{\"cmd\":\"bogus\"}");
    const json::Value unknown = parse_obj(recv_line(fd));
    VJ_CHECK(unknown.get("ok") && !unknown.get("ok")->b && unknown.get("error"));

    // shutdown replies then exits cleanly; socket unlinked and drain called.
    send_line(fd, "{\"cmd\":\"shutdown\"}");
    const json::Value sd = parse_obj(recv_line(fd));
    VJ_CHECK(sd.get("ok") && sd.get("ok")->b);
    VJ_CHECK(sd.get("shutdown") && sd.get("shutdown")->b);
    ::close(fd);
    th.join();
    VJ_CHECK(rc == 0);
    VJ_CHECK(session.drain_calls == 1);
    VJ_CHECK(!fs::exists(opt.socket_path));

    // Thermal trip refusal: TMem >= 70 C refuses before Session::eval() is called.
    {
        FakeSession trip;
        trip.eval_calls = 0;
        benchsock::ServeOptions topt = opt;
        topt.socket_path = (tmp.path / "hot2.sock").string();
        topt.sysfs_root = (tmp.path / "sysfs_hot").string();
        fake_rig(topt.sysfs_root);
        const fs::path dev2 = fs::path(topt.sysfs_root) / "class" / "drm" / "card2" / "device";
        put(dev2 / "hwmon" / "hwmon0" / "temp3_input", "75000\n");
        int trc = -1;
        std::thread tth;
        start_server(trip, topt, &trc, tth);
        int tfd = connect_retry(topt.socket_path);
        VJ_CHECK(tfd >= 0);
        send_line(tfd, eval);
        const json::Value refused = parse_obj(recv_line(tfd));
        VJ_CHECK(refused.get("ok") && !refused.get("ok")->b);
        VJ_CHECK(refused.get("error") && (refused.get("error")->str.find("thermal") != std::string::npos ||
                                          refused.get("error")->str.find("TMem") != std::string::npos));
        VJ_CHECK(trip.eval_calls == 0);
        // RAS UE trip as well.
        put(dev2 / "hwmon" / "hwmon0" / "temp3_input", "50000\n");
        put(dev2 / "ras" / "umc_err_count", "ue: 1\nde: 0\n");
        send_line(tfd, eval);
        const json::Value ras = parse_obj(recv_line(tfd));
        VJ_CHECK(ras.get("ok") && !ras.get("ok")->b);
        VJ_CHECK(ras.get("error") && (ras.get("error")->str.find("RAS") != std::string::npos ||
                                      ras.get("error")->str.find("ue=1") != std::string::npos));
        VJ_CHECK(trip.eval_calls == 0);
        send_line(tfd, "{\"cmd\":\"shutdown\"}");
        (void)recv_line(tfd);
        ::close(tfd);
        tth.join();
        VJ_CHECK(trc == 0);
    }

    // Idle timeout: silent client -> poll timeout -> exit 0, socket unlinked, drain called.
    {
        FakeSession idle;
        benchsock::ServeOptions iopt = opt;
        iopt.socket_path = (tmp.path / "hot3.sock").string();
        iopt.idle_timeout_s = 0.2;
        int irc = -1;
        std::thread ith;
        start_server(idle, iopt, &irc, ith);
        int ifd = connect_retry(iopt.socket_path);
        VJ_CHECK(ifd >= 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(700));
        ith.join();
        ::close(ifd);
        VJ_CHECK(irc == 0);
        VJ_CHECK(idle.drain_calls == 1);
        VJ_CHECK(!fs::exists(iopt.socket_path));
    }

    // Deliver on a thread other than the one blocked in poll.
    FakeSession interrupted;
    int code = -1;
    std::thread worker;
    start_server(interrupted, opt, &code, worker);
    const int peer = connect_retry(opt.socket_path);
    VJ_CHECK(peer >= 0);
    send_line(peer, "{\"cmd\":\"ping\"}");
    (void)recv_line(peer);
    std::raise(SIGINT);
    worker.join();
    ::close(peer);
    VJ_CHECK(vj_quiesce_requested() && code == 0 && interrupted.drain_calls == 1);
    VJ_CHECK(!fs::exists(opt.socket_path));
    std::printf("test_bench_socket_protocol: PASS\n");
    return 0;
}
