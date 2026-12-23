// SPDX-License-Identifier: AGPL-3.0-only
#include "core/bench_socket.hpp"
#include "core/quiesce.hpp"

#include "core/json_lite.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace vegajet::benchsock {
namespace {

namespace fs = std::filesystem;

bool read_long_long(const fs::path& p, long long* out) {
    std::ifstream f(p);
    if (!f) return false;
    long long v = 0;
    if (!(f >> v)) return false;
    *out = v;
    return true;
}

bool read_ue_de(const fs::path& p, long long* ue, long long* de) {
    std::ifstream f(p);
    if (!f) return false;
    bool have_ue = false, have_de = false;
    std::string tok;
    while (f >> tok) {
        std::string key = tok;
        if (!key.empty() && key.back() == ':') key.pop_back();
        for (char& c : key) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (key != "ue" && key != "de") continue;
        long long v = 0;
        if (!(f >> v)) return false;
        if (key == "ue") { *ue = v; have_ue = true; }
        else { *de = v; have_de = true; }
    }
    return have_ue && have_de;
}

bool read_card_temp_mc(const fs::path& dev, long long* temp_mc) {
    std::error_code ec;
    const fs::path hw = dev / "hwmon";
    if (!fs::is_directory(hw, ec)) return false;
    std::vector<fs::path> dirs;
    for (const auto& e : fs::directory_iterator(hw, ec)) {
        const std::string name = e.path().filename().string();
        if (name.rfind("hwmon", 0) == 0) dirs.push_back(e.path());
    }
    std::sort(dirs.begin(), dirs.end());
    for (const auto& d : dirs) {
        if (read_long_long(d / "temp3_input", temp_mc)) return true;
    }
    return false;
}

std::string resolve_root(const ServeOptions& opt) {
    if (opt.sysfs_root_set) return opt.sysfs_root;
    if (const char* env = std::getenv("VJ_THERMAL_SYSFS_ROOT"); env && *env) return env;
    return "/sys";
}

std::string num_json(double v) {
    if (!std::isfinite(v)) return "null";
    char b[64];
    std::snprintf(b, sizeof b, "%.10g", v);
    return b;
}

std::string array_json(const std::vector<std::string>& items) {
    std::string out = "[";
    for (size_t i = 0; i < items.size(); ++i) {
        if (i) out += ",";
        out += json::quote(items[i]);
    }
    out += "]";
    return out;
}

std::string error_json(const std::string& msg) {
    return "{\"ok\":false,\"error\":" + json::quote(msg) + "}";
}

std::string ping_json(const Session& s) {
    return std::string("{\"ok\":true,\"loaded\":") + (s.loaded() ? "true" : "false") +
           ",\"s3_ikey_mx4\":" + std::to_string(s.s3_ikey_mx4()) +
           ",\"dspark_p_min_eval\":true,\"arch\":" + json::quote(s.arch()) + "}";
}

bool parse_json_line(const std::string& line, json::Value* out, std::string* why) {
    if (line.empty()) { *why = "empty request"; return false; }
    if (!json::parse(line, *out) || !out->is_object()) { *why = "invalid JSON object"; return false; }
    return true;
}

std::string eval_json(const Session& s, const EvalRequest& req, const EvalResponse& res, const ThermalReading& guard) {
    if (!res.ok) return error_json(res.error.empty() ? "eval failed" : res.error);
    double max_t = res.max_tmem_c;
    if (std::isfinite(guard.max_tmem_c) && (!guard.skipped || max_t <= 0.0)) max_t = std::max(max_t, guard.max_tmem_c);
    std::string out = "{";
    out += "\"ok\":true";
    out += ",\"tok_s\":" + num_json(res.tok_s);
    out += ",\"decode_ms\":" + num_json(res.decode_ms);
    out += ",\"prefill_ms\":" + num_json(res.prefill_ms);
    out += ",\"wall_ms\":" + num_json(res.wall_ms);
    out += ",\"prompt_tokens\":" + std::to_string(res.prompt_tokens);
    out += ",\"completion_tokens\":" + std::to_string(res.completion_tokens);
    out += ",\"output_bytes\":" + std::to_string(res.output_bytes);
    out += ",\"output_sha256\":" + json::quote(res.output_sha256);
    out += ",\"swapped\":" + array_json(res.swapped);
    out += ",\"max_tmem_c\":" + num_json(max_t);
    if (!req.s3.empty()) {
        out += ",\"s3\":" + json::quote(req.s3);
        out += ",\"spec_verified\":" + std::to_string(res.spec_verified);
        out += ",\"spec_accepted\":" + std::to_string(res.spec_accepted);
        if (req.s3 == "text" || req.s3 == "m1") out += ",\"output_hex\":" + json::quote(res.output_hex);
    }
    if (req.mri) out += ",\"mri_lines\":" + array_json(res.mri_lines);
    if (req.dspark_p_min >= 0) {
        out += ",\"dspark_p_min\":" + num_json(req.dspark_p_min);
        out += ",\"spec_lines\":" + array_json(res.spec_lines);
    }
    (void)s;
    out += "}";
    return out;
}

bool send_all(int fd, const std::string& data) {
    size_t sent = 0;
    while (sent < data.size()) {
        if (vj_quiesce_requested()) return false;
        const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            pollfd out{fd, POLLOUT, 0};
            if (::poll(&out, 1, 200) >= 0 || errno == EINTR) continue;
            return false;
        }
        if (n > 0) { sent += static_cast<size_t>(n); continue; }
        if (n < 0 && errno == EINTR) continue;
        return false;
    }
    return true;
}

struct SavedSignal {
    int sig = 0;
    struct sigaction old {};
};

}  // namespace

ThermalReading check_thermal_guard_from_env(bool mock_backend) {
    const char* root = std::getenv("VJ_THERMAL_SYSFS_ROOT");
    return check_thermal_guard(root && *root ? root : "/sys", mock_backend);
}

ThermalReading check_thermal_guard(const std::string& sysfs_root, bool mock_backend) {
    ThermalReading r;
    if (mock_backend) {
        const char* skip = std::getenv("VJ_SOCKET_SKIP_THERMAL_TEST");
        if (skip && std::strcmp(skip, "1") == 0) {
            r.ok = true;
            r.skipped = true;
            r.max_tmem_c = 0.0;
            return r;
        }
    }
    double max_c = 0.0;
    const fs::path root(sysfs_root);
    for (int card = 1; card <= 3; ++card) {
        const fs::path dev = root / "class" / "drm" / ("card" + std::to_string(card)) / "device";
        long long temp_mc = 0;
        if (!read_card_temp_mc(dev, &temp_mc)) {
            r.ok = false;
            r.error = "thermal guard refused: card" + std::to_string(card) +
                      " TMem telemetry missing (temp3_input under " + (dev / "hwmon").string() + ")";
            return r;
        }
        const double t = static_cast<double>(temp_mc) / 1000.0;
        if (t > max_c) max_c = t;
        if (temp_mc >= 75000) {
            r.ok = false;
            r.max_tmem_c = max_c;
            char b[160];
            std::snprintf(b, sizeof b, "thermal guard refused: card%d TMem=%.1f C >= 75.0 C", card, t);
            r.error = b;
            return r;
        }
        long long ue = 0, de = 0;
        if (!read_ue_de(dev / "ras" / "umc_err_count", &ue, &de)) {
            r.ok = false;
            r.error = "RAS guard refused: card" + std::to_string(card) +
                      " umc_err_count missing or incomplete (need ue and de)";
            return r;
        }
        if (ue != 0 || de != 0) {
            r.ok = false;
            r.max_tmem_c = max_c;
            r.error = "RAS guard refused: card" + std::to_string(card) + " umc_err_count ue=" +
                      std::to_string(ue) + " de=" + std::to_string(de);
            return r;
        }
    }
    r.ok = true;
    r.max_tmem_c = max_c;
    return r;
}

double sample_max_tmem_c(const std::string& sysfs_root) {
    double max_c = -1.0;
    const fs::path root(sysfs_root);
    for (int card = 1; card <= 3; ++card) {
        const fs::path dev = root / "class" / "drm" / ("card" + std::to_string(card)) / "device";
        long long temp_mc = 0;
        if (read_card_temp_mc(dev, &temp_mc)) {
            const double t = static_cast<double>(temp_mc) / 1000.0;
            if (t > max_c) max_c = t;
        }
    }
    return max_c;
}

std::string handle_request_line(Session& session, const std::string& line, const ServeOptions& opt,
                                bool* shutdown, bool* stop) {
    if (shutdown) *shutdown = false;
    if (stop) *stop = false;
    json::Value root;
    std::string why;
    if (!parse_json_line(line, &root, &why)) return error_json(why);
    const json::Value* cmdv = root.get("cmd");
    if (!cmdv || !cmdv->is_string() || cmdv->str.empty()) return error_json("missing cmd");
    const std::string& cmd = cmdv->str;
    if (cmd == "ping") {
        if (!session.loaded()) return error_json("engine not loaded");
        return ping_json(session);
    }
    if (cmd == "shutdown") {
        if (shutdown) *shutdown = true;
        if (stop) *stop = true;
        return "{\"ok\":true,\"shutdown\":true}";
    }
    if (cmd != "eval") return error_json("unknown cmd: " + cmd);

    EvalRequest req;
    auto read_str = [&](const char* key, std::string* dst, std::string* err) -> bool {
        const json::Value* v = root.get(key);
        if (!v) return true;
        if (!v->is_string()) { *err = std::string(key) + " must be a string"; return false; }
        *dst = v->str;
        return true;
    };
    if (!read_str("hsaco_dir", &req.hsaco_dir, &why)) return error_json(why);
    if (const json::Value* so = root.get("swap_one")) {
        if (!so->is_object()) return error_json("swap_one must be an object {module, path}");
        const json::Value* m = so->get("module");
        const json::Value* p = so->get("path");
        if (!m || !m->is_string() || m->str.empty() || !p || !p->is_string() || p->str.empty())
            return error_json("swap_one requires non-empty string fields module and path");
        req.swap_one_module = m->str;
        req.swap_one_path = p->str;
    }
    if (!read_str("prompt", &req.prompt, &why)) return error_json(why);
    if (const json::Value* v = root.get("n")) {
        if (!v->is_number() || !std::isfinite(v->num) || v->num < 1 || v->num > 1000000 ||
            std::floor(v->num) != v->num)
            return error_json("n must be a positive integer");
        req.n = static_cast<int32_t>(v->num);
    }
    if (const json::Value* v = root.get("sweep")) {
        if (!v->is_number() || !std::isfinite(v->num) || v->num < 1 || v->num > 1000000 ||
            std::floor(v->num) != v->num)
            return error_json("sweep must be a positive integer");
        req.sweep = static_cast<uint32_t>(v->num);
    }
    if (const json::Value* v = root.get("raw_prompt")) {
        if (!v->is_bool()) return error_json("raw_prompt must be a boolean");
        req.raw_prompt = v->b;
    }
    if (const json::Value* v = root.get("dspark_p_min")) {
        if (!v->is_number() || !std::isfinite(v->num) || v->num < 0 || v->num > 1 || req.sweep != 1)
            return error_json("dspark_p_min requires a number in [0,1] and sweep=1");
        req.dspark_p_min = v->num;
    }
    if (const json::Value* v = root.get("mri")) {
        if (!v->is_bool()) return error_json("mri must be a boolean");
        req.mri = v->b;
    }

    if (!read_str("s3", &req.s3, &why)) return error_json(why);
    if (!req.s3.empty() && (session.s3_ikey_mx4() < 0 || req.sweep != 1 || req.n > 4096 ||
        !req.hsaco_dir.empty() || !req.swap_one_module.empty() ||
        (req.s3 != "count" && req.s3 != "text" && req.s3 != "m1" && req.s3 != "mtp")))
        return error_json("invalid or unavailable s3 eval");
    const std::string root_dir = resolve_root(opt);
    const ThermalReading guard = check_thermal_guard(root_dir, session.mock_backend());
    if (!guard.ok) return error_json(guard.error);

    EvalResponse res;
    try {
        res = session.eval(req);
    } catch (const std::exception& e) {
        return error_json(std::string("eval exception: ") + e.what());
    } catch (...) {
        return error_json("eval exception");
    }
    if (res.ok && !guard.skipped) {
        const double post = sample_max_tmem_c(root_dir);
        if (post >= 0.0) res.max_tmem_c = std::max(res.max_tmem_c, post);
    }
    if (res.ok) res.max_tmem_c = std::max(res.max_tmem_c, guard.max_tmem_c);
    return eval_json(session, req, res, guard);
}

int serve_unix_socket(Session& session, const ServeOptions& opt) {
    const std::string& path = opt.socket_path;
    if (path.empty()) {
        std::fprintf(stderr, "[bench-socket] empty --serve-socket path\n");
        return 1;
    }
    sockaddr_un addr{};
    if (path.size() >= sizeof(addr.sun_path)) {
        std::fprintf(stderr, "[bench-socket] socket path too long (max %zu): %s\n", sizeof(addr.sun_path) - 1, path.c_str());
        return 1;
    }
    if (::unlink(path.c_str()) != 0 && errno != ENOENT) {
        std::fprintf(stderr, "[bench-socket] cannot unlink stale socket %s: %s\n", path.c_str(), std::strerror(errno));
        return 1;
    }
    const int srv = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (srv < 0) {
        std::fprintf(stderr, "[bench-socket] socket(AF_UNIX): %s\n", std::strerror(errno));
        return 1;
    }
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, path.c_str(), path.size());
    bool bound = false;
    auto fail_setup = [&](const char* what) {
        std::fprintf(stderr, "[bench-socket] %s: %s\n", what, std::strerror(errno));
        ::close(srv);
        if (bound) ::unlink(path.c_str());
        return 1;
    };
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0) return fail_setup("bind");
    bound = true;
    if (::chmod(path.c_str(), 0600) != 0) return fail_setup("chmod 0600");
    if (::listen(srv, 4) != 0) return fail_setup("listen");

    SavedSignal saved_int, saved_term;
    saved_int.sig = SIGINT;
    saved_term.sig = SIGTERM;
    struct sigaction sa {};
    sa.sa_handler = vj_request_quiesce;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;  // interrupt poll promptly
    const bool had_int = ::sigaction(SIGINT, &sa, &saved_int.old) == 0;
    const bool had_term = ::sigaction(SIGTERM, &sa, &saved_term.old) == 0;

    const double secs = std::isfinite(opt.idle_timeout_s) && opt.idle_timeout_s > 0.0 ? opt.idle_timeout_s : 300.0;
    const int idle_ms = std::max(1, static_cast<int>(std::min(secs * 1000.0, 1.0e9)));
    int client = -1;
    std::string buf;
    bool shutdown = false;
    bool listen_err = false;
    int remaining_ms = idle_ms;
    for (;;) {
        if (vj_quiesce_requested()) break;
        struct pollfd pfd {};
        pfd.fd = client >= 0 ? client : srv;
        pfd.events = POLLIN;
        // A process signal can land on a worker rather than interrupt this poll.
        const int slice = std::min(remaining_ms, 200);
        const int pr = ::poll(&pfd, 1, slice);
        if (pr < 0) {
            if (errno == EINTR) continue;
            std::fprintf(stderr, "[bench-socket] poll: %s\n", std::strerror(errno));
            break;
        }
        if (pr == 0) {
            remaining_ms -= slice;
            if (!remaining_ms) break;
            continue;
        }
        remaining_ms = idle_ms;
        if (pfd.revents & POLLNVAL) {
            if (client >= 0) { ::close(client); client = -1; buf.clear(); continue; }
            listen_err = true;
            break;
        }
        if (pfd.revents & (POLLERR | POLLHUP)) {
            if (client >= 0) { ::close(client); client = -1; buf.clear(); continue; }
            if (pfd.revents & POLLERR) { listen_err = true; break; }
            continue;
        }
        if (!(pfd.revents & POLLIN)) continue;
        if (client < 0) {
            const int c = ::accept(srv, nullptr, nullptr);
            if (c < 0) {
                if (errno == EINTR) continue;
                if (errno == EMFILE || errno == ENFILE) continue;
                continue;
            }
            client = c;
            buf.clear();
            continue;
        }
        char chunk[4096];
        const ssize_t n = ::recv(client, chunk, sizeof chunk, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(client);
            client = -1;
            buf.clear();
            continue;
        }
        if (n == 0) {
            ::close(client);
            client = -1;
            buf.clear();
            continue;
        }
        buf.append(chunk, static_cast<size_t>(n));
        if (buf.size() > (1u << 20) && buf.find('\n') == std::string::npos) {
            const std::string resp = error_json("request line too large") + "\n";
            (void)send_all(client, resp);
            ::close(client);
            client = -1;
            buf.clear();
            continue;
        }
        bool client_gone = false;
        while (!vj_quiesce_requested()) {
            const size_t nl = buf.find('\n');
            if (nl == std::string::npos) break;
            std::string line = buf.substr(0, nl);
            buf.erase(0, nl + 1);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            bool cmd_shutdown = false, cmd_stop = false;
            std::string resp = handle_request_line(session, line, opt, &cmd_shutdown, &cmd_stop);
            resp.push_back('\n');
            if (!send_all(client, resp)) client_gone = true;
            if (cmd_shutdown || cmd_stop) { shutdown = true; break; }
            if (client_gone) break;
        }
        if (client_gone) {
            ::close(client);
            client = -1;
            buf.clear();
        }
        if (shutdown) break;
    }

    if (client >= 0) {
        ::shutdown(client, SHUT_RDWR);
        ::close(client);
    }
    ::close(srv);
    session.drain();
    ::unlink(path.c_str());
    if (had_int) ::sigaction(SIGINT, &saved_int.old, nullptr);
    if (had_term) ::sigaction(SIGTERM, &saved_term.old, nullptr);
    (void)listen_err;
    return 0;
}

}  // namespace vegajet::benchsock
