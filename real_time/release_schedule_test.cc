// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "real_time/release_schedule.h"

#include <chrono>

#include <gtest/gtest.h>

namespace cujpegxl_eval {
namespace {

using namespace std::chrono_literals;

TEST(ReleaseSchedule, RoundingDoesNotAccumulate) {
    const Clock::time_point start{123456789ns};
    const ReleaseSchedule schedule{start, 30};
    EXPECT_EQ(schedule.release(0), start);
    EXPECT_EQ(schedule.release(1), start + 33333333ns);
    EXPECT_EQ(schedule.release(3), start + 100ms);
    EXPECT_EQ(schedule.release(18300), start + 610s);
}

}  // namespace
}  // namespace cujpegxl_eval
