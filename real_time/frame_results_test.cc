// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "real_time/frame_results.h"

#include <chrono>
#include <cmath>
#include <optional>
#include <stdexcept>

#include <gtest/gtest.h>

namespace cujpegxl_eval {
namespace {

using namespace std::chrono_literals;

const ReleaseSchedule SCHEDULE{Clock::time_point{}, 100};

FrameRecord encoded(Clock::duration latency, std::size_t bytes) {
    return {.release_lag = 1us, .completion = Completion{latency, bytes}};
}

FrameRecord dropped(Clock::duration release_lag) {
    return {.release_lag = release_lag, .completion = std::nullopt};
}

TEST(FrameResults, CountsAndTimesOnlyTheMeasuredFrames) {
    // Completed at 1010 ms (warm-up), then at 28, 41 and 60 ms.
    const std::vector<FrameRecord> records{encoded(1s, 1),    encoded(1s, 1), encoded(8ms, 20),
                                           encoded(11ms, 30), dropped(3us),   encoded(10ms, 50)};
    const nlohmann::json results = frame_results(records, 2, SCHEDULE, 4);
    EXPECT_EQ(results.at("released_frames"), 4);
    EXPECT_EQ(results.at("encoded_frames"), 3);
    EXPECT_EQ(results.at("dropped_frames"), 1);
    // A latency of exactly one period is not late.
    EXPECT_EQ(results.at("late_frames"), 1);
    EXPECT_EQ(results.at("latency_p50_us"), 10'000.0);
    EXPECT_EQ(results.at("latency_p99_us"), 11'000.0);
    EXPECT_EQ(results.at("latency_p99_9_us"), 11'000.0);
    EXPECT_EQ(results.at("latency_max_us"), 11'000.0);
    // Of the intervals 13 and 19 ms.
    EXPECT_NEAR(results.at("completion_interval_stddev_us"), 3000.0 * std::sqrt(2.0), 1e-6);
    EXPECT_EQ(results.at("release_lag_p50_us"), 1.0);
    EXPECT_EQ(results.at("release_lag_max_us"), 3.0);
}

TEST(FrameResults, HasTheRawValuesOfEveryMeasuredFrame) {
    const std::vector<FrameRecord> records{encoded(1s, 1), encoded(8ms, 20), dropped(3us),
                                           encoded(10ms, 50)};
    EXPECT_EQ(frame_results(records, 1, SCHEDULE, 3).at("frames"), nlohmann::json::parse(R"([
        {"frame": 0, "input": 1, "release_lag_us": 1.0, "latency_us": 8000.0, "bytes": 20},
        {"frame": 1, "input": 2, "release_lag_us": 3.0, "latency_us": null, "bytes": null},
        {"frame": 2, "input": 0, "release_lag_us": 1.0, "latency_us": 10000.0, "bytes": 50}
    ])"));
}

TEST(FrameResults, RefusesARunWithoutEncodedFrames) {
    EXPECT_THROW(frame_results({encoded(1ms, 1), dropped(0us)}, 1, SCHEDULE, 1),
                 std::runtime_error);
}

}  // namespace
}  // namespace cujpegxl_eval
