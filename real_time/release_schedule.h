// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <chrono>
#include <cstdint>

namespace cujpegxl_eval {

using Clock = std::chrono::steady_clock;

inline double microseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::micro>(duration).count();
}

// Release times on a fixed grid: each is computed from the start, so that neither
// rounding nor a frame that is released late moves the ones after it.
class ReleaseSchedule {
public:
    ReleaseSchedule(Clock::time_point start, std::uint32_t frames_per_second)
        : start_{start}, frames_per_second_{frames_per_second} {}

    Clock::time_point release(std::uint64_t frame) const {
        constexpr std::uint64_t NANOSECONDS_PER_SECOND{1'000'000'000};
        return start_ +
               std::chrono::nanoseconds{frame * NANOSECONDS_PER_SECOND / frames_per_second_};
    }

private:
    Clock::time_point start_;
    std::uint32_t frames_per_second_;
};

}  // namespace cujpegxl_eval
