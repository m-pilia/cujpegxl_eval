// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "real_time/thread_cpu_time.h"

#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace cujpegxl_eval {

ThreadCpuTime parse_thread_stat(std::string_view stat, std::int64_t clock_ticks_per_second) {
    // The name is in parentheses, and may itself contain spaces and parentheses.
    const std::size_t name_begin{stat.find('(')};
    const std::size_t name_end{stat.rfind(')')};
    if (name_begin == std::string_view::npos || name_end == std::string_view::npos) {
        throw std::runtime_error("malformed stat of a thread");
    }
    ThreadCpuTime time{};
    std::istringstream{std::string{stat.substr(0, name_begin)}} >> time.id;
    time.name = stat.substr(name_begin + 1, name_end - name_begin - 1);

    // The fields after the name start with the third one, the state.
    constexpr std::size_t FIRST_FIELD{3};
    constexpr std::size_t USER_TIME_FIELD{14};
    std::istringstream fields{std::string{stat.substr(name_end + 1)}};
    std::string skipped;
    for (std::size_t field{FIRST_FIELD}; field < USER_TIME_FIELD; ++field) {
        fields >> skipped;
    }
    std::int64_t user_ticks{0};
    std::int64_t system_ticks{0};
    fields >> user_ticks >> system_ticks;
    if (!fields) {
        throw std::runtime_error("malformed stat of a thread");
    }
    const double microseconds_per_tick{1e6 / static_cast<double>(clock_ticks_per_second)};
    time.user_us = static_cast<double>(user_ticks) * microseconds_per_tick;
    time.system_us = static_cast<double>(system_ticks) * microseconds_per_tick;
    return time;
}

std::vector<ThreadCpuTime> thread_cpu_times() {
    const std::int64_t clock_ticks_per_second{sysconf(_SC_CLK_TCK)};
    std::vector<ThreadCpuTime> times;
    for (const std::filesystem::directory_entry& task :
         std::filesystem::directory_iterator{"/proc/self/task"}) {
        std::ifstream file{task.path() / "stat"};
        std::string stat;
        // A thread that has just ended has no stat.
        if (std::getline(file, stat)) {
            times.push_back(parse_thread_stat(stat, clock_ticks_per_second));
        }
    }
    return times;
}

std::vector<ThreadCpuTime> cpu_time_since(const std::vector<ThreadCpuTime>& before,
                                          std::vector<ThreadCpuTime> after) {
    for (ThreadCpuTime& time : after) {
        const auto earlier{
            std::find_if(before.begin(), before.end(),
                         [&time](const ThreadCpuTime& other) { return other.id == time.id; })};
        if (earlier != before.end()) {
            time.user_us -= earlier->user_us;
            time.system_us -= earlier->system_us;
        }
    }
    return after;
}

}  // namespace cujpegxl_eval
