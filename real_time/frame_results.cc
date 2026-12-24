// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "real_time/frame_results.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <optional>
#include <stdexcept>

#include "tools/benchmark/benchmark_stats.h"

namespace cujpegxl_eval {
namespace {

double microseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::micro>(duration).count();
}

}  // namespace

nlohmann::json frame_results(const std::vector<FrameRecord>& records, std::size_t first_measured,
                             const ReleaseSchedule& schedule, std::size_t inputs) {
    assert(first_measured < records.size());
    const Clock::duration period{schedule.release(1) - schedule.release(0)};
    std::vector<double> lags_us;
    std::vector<double> latencies_us;
    std::vector<double> completion_intervals_us;
    std::size_t late{0};
    std::optional<Clock::time_point> previous_completion;
    nlohmann::json frames(nlohmann::json::value_t::array);
    for (std::size_t i{first_measured}; i < records.size(); ++i) {
        const FrameRecord& record{records[i]};
        lags_us.push_back(microseconds(record.release_lag));
        nlohmann::json frame{{"frame", i - first_measured},
                             {"input", i % inputs},
                             {"release_lag_us", lags_us.back()},
                             {"latency_us", nullptr},
                             {"bytes", nullptr}};
        if (record.completion) {
            latencies_us.push_back(microseconds(record.completion->latency));
            late += record.completion->latency > period ? 1 : 0;
            frame["latency_us"] = latencies_us.back();
            frame["bytes"] = record.completion->bytes;
            const Clock::time_point completed{schedule.release(i) + record.completion->latency};
            if (previous_completion) {
                completion_intervals_us.push_back(microseconds(completed - *previous_completion));
            }
            previous_completion = completed;
        }
        frames.push_back(frame);
    }
    if (latencies_us.empty()) {
        throw std::runtime_error("every measured frame was dropped");
    }

    using benchmark_stats::percentile_of;
    return {
        {"released_frames", lags_us.size()},
        {"encoded_frames", latencies_us.size()},
        {"dropped_frames", lags_us.size() - latencies_us.size()},
        {"late_frames", late},
        {"latency_p50_us", percentile_of(latencies_us, 0.50)},
        {"latency_p99_us", percentile_of(latencies_us, 0.99)},
        {"latency_p99_9_us", percentile_of(latencies_us, 0.999)},
        {"latency_max_us", *std::max_element(latencies_us.begin(), latencies_us.end())},
        {"completion_interval_stddev_us",
         completion_intervals_us.empty()
             ? nlohmann::json(nullptr)
             : nlohmann::json(benchmark_stats::compute_stats(completion_intervals_us).stddev_us)},
        {"release_lag_p50_us", percentile_of(lags_us, 0.50)},
        {"release_lag_p99_us", percentile_of(lags_us, 0.99)},
        {"release_lag_max_us", *std::max_element(lags_us.begin(), lags_us.end())},
        {"frames", frames}};
}

}  // namespace cujpegxl_eval
