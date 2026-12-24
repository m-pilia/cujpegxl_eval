// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "real_time/thread_cpu_time.h"

#include <pthread.h>
#include <unistd.h>

#include <algorithm>
#include <ctime>
#include <future>
#include <stdexcept>
#include <thread>

#include <gtest/gtest.h>

namespace cujpegxl_eval {
namespace {

const ThreadCpuTime* find(const std::vector<ThreadCpuTime>& times, const std::string& name) {
    const auto time{std::find_if(times.begin(), times.end(),
                                 [&name](const ThreadCpuTime& t) { return t.name == name; })};
    return time == times.end() ? nullptr : &*time;
}

TEST(ParseThreadStat, TakesTheTimesAfterANameWithSpacesAndParentheses) {
    const ThreadCpuTime time{parse_thread_stat(
        "223378 (a) 1 (b c) S 1 2 3 4 5 6 7 8 9 10 250 75 98 99 20 0 13 0 85", 100)};
    EXPECT_EQ(time.id, 223378);
    EXPECT_EQ(time.name, "a) 1 (b c");
    EXPECT_EQ(time.user_us, 2.5e6);
    EXPECT_EQ(time.system_us, 0.75e6);
}

TEST(ParseThreadStat, RefusesMalformedText) {
    for (const char* stat : {"", "12 name S 1 2", "12 (name) S 1 2 3"}) {
        EXPECT_THROW(parse_thread_stat(stat, 100), std::runtime_error) << stat;
    }
}

TEST(CpuTimeSince, SubtractsTheTimeOfTheSameThread) {
    const std::vector<ThreadCpuTime> before{{1, "main", 10.0, 1.0}, {2, "worker", 50.0, 5.0}};
    const std::vector<ThreadCpuTime> after{{2, "worker", 80.0, 6.0}, {3, "new", 7.0, 0.0}};
    const std::vector<ThreadCpuTime> times{cpu_time_since(before, after)};
    ASSERT_EQ(times.size(), 2U);
    EXPECT_EQ(times[0].user_us, 30.0);
    EXPECT_EQ(times[0].system_us, 1.0);
    EXPECT_EQ(times[1].user_us, 7.0);
}

TEST(ThreadCpuTimes, TellsApartABusyAndASleepingThread) {
    std::promise<void> measured;
    const std::shared_future<void> threads_may_end{measured.get_future()};
    std::promise<void> sleeping_named;
    std::promise<void> cpu_used;
    std::thread sleeping{[&] {
        pthread_setname_np(pthread_self(), "sleeping");
        sleeping_named.set_value();
        threads_may_end.wait();
    }};
    std::thread busy{[&] {
        pthread_setname_np(pthread_self(), "busy");
        // 0.2 s by the thread's own clock.
        timespec time{};
        while (time.tv_sec == 0 && time.tv_nsec < 200'000'000) {
            clock_gettime(CLOCK_THREAD_CPUTIME_ID, &time);
        }
        cpu_used.set_value();
        threads_may_end.wait();
    }};
    sleeping_named.get_future().wait();
    cpu_used.get_future().wait();
    const std::vector<ThreadCpuTime> times{thread_cpu_times()};
    measured.set_value();
    sleeping.join();
    busy.join();

    const ThreadCpuTime* const busy_time{find(times, "busy")};
    const ThreadCpuTime* const sleeping_time{find(times, "sleeping")};
    ASSERT_NE(busy_time, nullptr);
    ASSERT_NE(sleeping_time, nullptr);
    const double tick_us{1e6 / static_cast<double>(sysconf(_SC_CLK_TCK))};
    EXPECT_NEAR(busy_time->user_us + busy_time->system_us, 200e3, 3 * tick_us);
    EXPECT_LE(sleeping_time->user_us + sleeping_time->system_us, tick_us);
}

}  // namespace
}  // namespace cujpegxl_eval
