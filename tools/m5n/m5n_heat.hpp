// SPDX-License-Identifier: AGPL-3.0-only
// Heat guard of the Mistral 5 Nano engine: a thread reads junction and HBM of every amdgpu card 10 times a second; the
// engine calls wait() between steps, when no launch is running, and stands still there while a card is hot. The site
// monitor stops all GPU work at 90 C junction / 75 C HBM, so the guard acts well below that.
#pragma once
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace vegajet::m5n {

class HeatGuard {
public:
    struct Limits { double junction = 82, junction_ok = 70, hbm = 69, hbm_ok = 62; };
    explicit HeatGuard(std::string root = "/sys/bus/pci/drivers/amdgpu") : HeatGuard(std::move(root), Limits{}) {}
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
            ok &= bool(std::ifstream(d + "temp2_input") >> a) && bool(std::ifstream(d + "temp3_input") >> b);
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
