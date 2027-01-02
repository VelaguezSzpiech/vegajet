// SPDX-License-Identifier: AGPL-3.0-only
// Heat guard of the Mistral 5 Nano engine: a thread reads junction and HBM of every amdgpu card 10 times a second; the
// engine calls wait() between steps, when no launch is running, and stands still there while a card is hot. The site
// hard stops are independent of this soft pause.
#pragma once
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace vegajet::m5n {

class HeatGuard {
public:
    struct Limits { double junction = 88, junction_ok = 78, hbm = 71, hbm_ok = 64; };
    static Limits policy(const std::string& path="/etc/workstation/llm-thermal.conf") {
        Limits l;
        if (!std::filesystem::exists(path)) return l;
        std::ifstream input(path);
        std::string line;
        unsigned seen=0;
        while (std::getline(input,line)) {
            if (line.empty() || line[0]=='#') continue;
            const auto eq=line.find('=');
            auto key=line.substr(0,eq), v=line.substr(eq+1);
            if (eq==std::string::npos || v.size()!=2 || v.find_first_not_of("0123456789")!=std::string::npos)
                throw std::runtime_error("invalid thermal policy");
            auto set=[&](unsigned bit,double& value){
                if (seen & bit) throw std::runtime_error("duplicate thermal setting");
                seen |= bit;
                value=std::stoi(v);
            };
            if (key=="JUNCTION_PAUSE") set(1,l.junction);
            else if (key=="JUNCTION_RESUME") set(2,l.junction_ok);
            else if (key=="HBM_PAUSE") set(4,l.hbm);
            else if (key=="HBM_RESUME") set(8,l.hbm_ok);
            else throw std::runtime_error("unknown thermal setting");
        }
        if (!input.eof() || seen!=15 || l.junction>88 || l.hbm>71 ||
             l.junction_ok>=l.junction || l.hbm_ok>=l.hbm)
            throw std::runtime_error("unsafe or incomplete thermal policy");
        return l;
    }
    explicit HeatGuard(std::string root = "/sys/bus/pci/drivers/amdgpu") : HeatGuard(std::move(root), policy()) {}
    HeatGuard(std::string root, Limits l) : lim_(l) {
        // Every card the driver holds; one without readable sensors keeps its place and counts as hot.
        std::error_code e;
        for (const auto& card : std::filesystem::directory_iterator(root, e)) {
            if (card.path().filename().string().rfind("0000:", 0) != 0) continue;
            std::string dir = card.path().string() + "/hwmon/none/";
            std::error_code e2;
            for (const auto& h : std::filesystem::directory_iterator(card.path() / "hwmon", e2)) dir = h.path().string() + "/";
            dirs_.push_back(dir);
        }
        sample();
        thread_ = std::thread([this] {
            while (!stop_) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                sample();
            }
        });
    }
    ~HeatGuard() { stop_ = true; thread_.join(); }
    HeatGuard(const HeatGuard&) = delete;
    size_t cards() const { return dirs_.size(); }
    bool hot() const { return hot_; }
    double peak_junction() const { return peak_; }
    void new_peak() { peak_ = 0; }  // for the next measurement in the same process
    double paused_ms() const { return paused_; }
    // False if the cards do not cool down in time, or their sensors cannot be read.
    bool wait(std::chrono::milliseconds limit = std::chrono::seconds(120)) {
        if (!hot_) return true;
        const auto t0 = std::chrono::steady_clock::now();
        while (hot_ && std::chrono::steady_clock::now() - t0 < limit) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        paused_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return !hot_;
    }

private:
    void sample() {
        double j = 0, m = 0;
        bool ok = !dirs_.empty();
        for (const auto& d : dirs_) {
            double a = 0, b = 0;
            ok &= bool(std::ifstream(d + "temp2_input") >> a) && bool(std::ifstream(d + "temp3_input") >> b) &&
                  std::isfinite(a) && std::isfinite(b) && a > 0 && b > 0;
            j = std::max(j, a / 1000), m = std::max(m, b / 1000);
        }
        if (j > peak_) peak_ = j;
        if (!ok || j >= lim_.junction || m >= lim_.hbm) hot_ = true;  // unreadable counts as hot
        else if (j <= lim_.junction_ok && m <= lim_.hbm_ok) hot_ = false;
    }
    Limits lim_;
    std::vector<std::string> dirs_;
    std::atomic<bool> hot_{false}, stop_{false};
    std::atomic<double> peak_{0};
    double paused_ = 0;
    std::thread thread_;
};

}  // namespace vegajet::m5n
