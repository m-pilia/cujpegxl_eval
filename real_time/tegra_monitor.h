// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

// Power and GPU use of a Jetson.

#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "real_time/release_schedule.h"

namespace cujpegxl_eval {

// Cycles of the GPU's power management unit, which counts them at a constant rate,
// also while the GPU is idle. Both counters start again at 0 after 2^31 cycles, about
// 10 s.
struct GpuCycles {
    std::uint32_t busy;
    std::uint32_t total;
};

struct TegraSample {
    // When the line of tegrastats arrived and the counters were read.
    Clock::time_point time;
    std::string tegrastats;
    GpuCycles gpu_cycles;
};

// Runs tegrastats, and samples the counters of the GPU with each of its lines.
class TegraMonitor {
public:
    explicit TegraMonitor(std::int64_t interval_ms);
    TegraMonitor(const TegraMonitor&) = delete;
    TegraMonitor& operator=(const TegraMonitor&) = delete;
    ~TegraMonitor();

    // Returns the samples from `begin` until just before `end`. Throws
    // std::runtime_error if they do not cover that time without a longer pause.
    std::vector<TegraSample> stop(Clock::time_point begin, Clock::time_point end);

private:
    struct ClosePipe {
        void operator()(std::FILE* pipe) const { pclose(pipe); }
    };

    void read();
    void join();

    const std::string gpu_counters_path_;
    std::unique_ptr<std::FILE, ClosePipe> pipe_;
    std::vector<TegraSample> samples_;
    std::exception_ptr error_;
    std::atomic<bool> stopped_{false};
    std::thread reader_;
};

// The samples from `begin` until just before `end`; throws std::runtime_error if there
// is a pause of more than a second between them, or between them and `begin` or `end`.
std::vector<TegraSample> samples_between(const std::vector<TegraSample>& samples,
                                         Clock::time_point begin, Clock::time_point end);

// The share of the time between the first and the last sample, at least two and less than
// 10 s apart from each other, during which the GPU was busy.
double gpu_busy_share(const std::vector<TegraSample>& samples);

// The mean of the current power of a rail, such as VDD_IN, over the samples; throws
// std::runtime_error if one does not have it.
double mean_power_mw(const std::vector<TegraSample>& samples, std::string_view rail);

}  // namespace cujpegxl_eval
