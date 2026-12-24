// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "real_time/tegra_monitor.h"

#include <chrono>
#include <stdexcept>

#include <gtest/gtest.h>

namespace cujpegxl_eval {
namespace {

using namespace std::chrono_literals;

constexpr const char* LINE =
    "12-24-2026 08:54:23 RAM 3255/7619MB (lfb 95x4MB) SWAP 2/3809MB (cached 0MB) "
    "CPU [1%@1510,0%@1510,0%@1510,1%@1510,0%@1510,0%@1510] GR3D_FREQ 0% cpu@51C soc2@49.125C "
    "soc0@48.375C gpu@50.593C tj@51.125C soc1@50.093C VDD_IN 5360mW/5300mW "
    "VDD_CPU_GPU_CV 998mW/990mW VDD_SOC 1477mW/1470mW";

TegraSample sample(Clock::duration time, const std::string& line = LINE, GpuCycles cycles = {}) {
    return {Clock::time_point{time}, line, cycles};
}

TEST(MeanPower, AveragesTheCurrentPowerOfTheRail) {
    const std::vector<TegraSample> samples{
        sample(0s), sample(1s, "GR3D_FREQ 0% VDD_IN 5460mW/5310mW VDD_CPU_GPU_CV 1002mW/994mW")};
    EXPECT_EQ(mean_power_mw(samples, "VDD_IN"), 5410.0);
    EXPECT_EQ(mean_power_mw(samples, "VDD_CPU_GPU_CV"), 1000.0);
}

TEST(MeanPower, RefusesALineWithoutTheRail) {
    EXPECT_THROW(mean_power_mw({sample(0s)}, "VDD_GPU"), std::runtime_error);
    EXPECT_THROW(mean_power_mw({sample(0s, "RAM 1/2MB VDD_IN 53")}, "VDD_IN"), std::runtime_error);
}

TEST(GpuBusyShare, IsRightWhenTheCountersStartAgain) {
    constexpr std::uint32_t LIMIT{std::uint32_t{1} << 31};
    const std::vector<TegraSample> samples{sample(0s, LINE, {LIMIT - 10, 1000}),
                                           sample(1s, LINE, {20, LIMIT - 100}),
                                           sample(2s, LINE, {50, 0})};
    const double total{static_cast<double>(LIMIT) - 1000};
    EXPECT_DOUBLE_EQ(gpu_busy_share(samples), 60.0 / total);
}

TEST(SamplesBetween, SelectsTheSamplesOfTheInterval) {
    const std::vector<TegraSample> samples{sample(9s), sample(10s), sample(10500ms), sample(11s),
                                           sample(11100ms)};
    const std::vector<TegraSample> selected{
        samples_between(samples, Clock::time_point{10s}, Clock::time_point{11s})};
    ASSERT_EQ(selected.size(), 2U);
    EXPECT_EQ(selected[0].time, Clock::time_point{10s});
    EXPECT_EQ(selected[1].time, Clock::time_point{10500ms});
}

TEST(SamplesBetween, RefusesALongPauseAnywhereInTheInterval) {
    for (const auto& [name, times] :
         std::vector<std::pair<const char*, std::vector<std::chrono::milliseconds>>>{
             {"at the start", {11100ms, 12000ms, 12900ms}},
             {"in the middle", {10100ms, 11000ms, 12100ms, 12900ms}},
             {"at the end", {10100ms, 11000ms, 11900ms}},
             {"everywhere", {}}}) {
        std::vector<TegraSample> samples;
        for (const std::chrono::milliseconds time : times) {
            samples.push_back(sample(time));
        }
        EXPECT_THROW(samples_between(samples, Clock::time_point{10s}, Clock::time_point{13s}),
                     std::runtime_error)
            << name;
    }
}

}  // namespace
}  // namespace cujpegxl_eval
