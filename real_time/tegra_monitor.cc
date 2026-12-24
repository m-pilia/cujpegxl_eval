// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "real_time/tegra_monitor.h"

#include <pthread.h>

#include <cassert>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace cujpegxl_eval {
namespace {

constexpr std::chrono::seconds LONGEST_PAUSE{1};

std::string find_gpu_counters() {
    for (const std::filesystem::directory_entry& device :
         std::filesystem::directory_iterator{"/sys/class/devfreq"}) {
        if (device.path().extension() == ".gpu") {
            return device.path() / "device" / "counters";
        }
    }
    throw std::runtime_error("the GPU of a Jetson was not found");
}

GpuCycles read_gpu_cycles(const std::string& path) {
    std::ifstream file{path};
    GpuCycles cycles{};
    if (!(file >> cycles.busy >> cycles.total)) {
        throw std::runtime_error("cannot read " + path);
    }
    return cycles;
}

std::uint32_t cycles_between(std::uint32_t before, std::uint32_t after) {
    constexpr std::uint32_t COUNTER_MASK{0x7fffffff};
    return (after - before) & COUNTER_MASK;
}

double power_mw(std::string_view line, std::string_view rail) {
    // "<rail> <current>mW/<average since the start of tegrastats>mW"
    const std::string key{" " + std::string{rail} + " "};
    const std::size_t position{line.find(key)};
    if (position != std::string_view::npos) {
        const std::string value{line.substr(position + key.size(), 16)};
        char* end{nullptr};
        const double power{std::strtod(value.c_str(), &end)};
        if (end != value.c_str() && std::string_view{end}.substr(0, 3) == "mW/") {
            return power;
        }
    }
    throw std::runtime_error("tegrastats gives no power of " + std::string{rail} + ": " +
                             std::string{line});
}

}  // namespace

TegraMonitor::TegraMonitor(std::int64_t interval_ms)
    : gpu_counters_path_{find_gpu_counters()},
      pipe_{popen(("exec tegrastats --interval " + std::to_string(interval_ms)).c_str(), "r")} {
    if (!pipe_) {
        throw std::runtime_error("cannot start tegrastats");
    }
    reader_ = std::thread{[this] {
        pthread_setname_np(pthread_self(), "tegra_monitor");
        try {
            read();
        } catch (...) {
            error_ = std::current_exception();
        }
    }};
}

TegraMonitor::~TegraMonitor() {
    join();
}

// tegrastats ends when it writes its next line to the closed pipe.
void TegraMonitor::join() {
    stopped_ = true;
    if (reader_.joinable()) {
        reader_.join();
    }
}

void TegraMonitor::read() {
    char* line{nullptr};
    std::size_t capacity{0};
    const auto free_line{[](char** buffer) { std::free(*buffer); }};
    const std::unique_ptr<char*, decltype(free_line)> line_owner{&line, free_line};
    while (!stopped_) {
        const ssize_t length{getline(&line, &capacity, pipe_.get())};
        if (length <= 0) {
            throw std::runtime_error("tegrastats ended early");
        }
        const Clock::time_point now{Clock::now()};
        samples_.push_back({now, std::string{line, static_cast<std::size_t>(length) - 1},
                            read_gpu_cycles(gpu_counters_path_)});
    }
}

std::vector<TegraSample> TegraMonitor::stop(Clock::time_point begin, Clock::time_point end) {
    join();
    if (error_) {
        std::rethrow_exception(error_);
    }
    return samples_between(samples_, begin, end);
}

std::vector<TegraSample> samples_between(const std::vector<TegraSample>& samples,
                                         Clock::time_point begin, Clock::time_point end) {
    std::vector<TegraSample> selected;
    Clock::time_point previous{begin};
    const auto check_pause{[&previous](Clock::time_point time) {
        if (time - previous > LONGEST_PAUSE) {
            throw std::runtime_error("tegrastats paused for more than a second");
        }
        previous = time;
    }};
    for (const TegraSample& sample : samples) {
        if (sample.time >= begin && sample.time < end) {
            check_pause(sample.time);
            selected.push_back(sample);
        }
    }
    check_pause(end);
    return selected;
}

double gpu_busy_share(const std::vector<TegraSample>& samples) {
    assert(samples.size() >= 2);
    std::uint64_t busy{0};
    std::uint64_t total{0};
    for (std::size_t i{1}; i < samples.size(); ++i) {
        const GpuCycles& before{samples[i - 1].gpu_cycles};
        const GpuCycles& after{samples[i].gpu_cycles};
        busy += cycles_between(before.busy, after.busy);
        total += cycles_between(before.total, after.total);
    }
    return static_cast<double>(busy) / static_cast<double>(total);
}

double mean_power_mw(const std::vector<TegraSample>& samples, std::string_view rail) {
    assert(!samples.empty());
    double sum{0.0};
    for (const TegraSample& sample : samples) {
        sum += power_mw(sample.tegrastats, rail);
    }
    return sum / static_cast<double>(samples.size());
}

}  // namespace cujpegxl_eval
