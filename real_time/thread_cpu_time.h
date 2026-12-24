// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cujpegxl_eval {

struct ThreadCpuTime {
    std::int32_t id;
    std::string name;
    double user_us;
    double system_us;
};

// Parses the content of /proc/<pid>/task/<tid>/stat; throws std::runtime_error if it is
// malformed.
ThreadCpuTime parse_thread_stat(std::string_view stat, std::int64_t clock_ticks_per_second);

// Of all threads of this process, since they started. The kernel counts in clock ticks,
// normally of 10 ms.
std::vector<ThreadCpuTime> thread_cpu_times();

// The threads of `after` with their CPU time since `before`.
std::vector<ThreadCpuTime> cpu_time_since(const std::vector<ThreadCpuTime>& before,
                                          std::vector<ThreadCpuTime> after);

}  // namespace cujpegxl_eval
