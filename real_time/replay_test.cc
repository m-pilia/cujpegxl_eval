// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "real_time/replay.h"

#include <chrono>
#include <condition_variable>
#include <ctime>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

namespace cujpegxl_eval {
namespace {

using namespace std::chrono_literals;

constexpr std::uint32_t FPS{100};
constexpr Clock::duration PERIOD{10ms};
constexpr std::size_t INPUTS{3};
constexpr std::size_t FIRST_INPUT_BYTES{1000};

// Completes every frame at once, except while it is held. It fails if a frame is
// overwritten before it is consumed, if more than `pipeline_depth` frames are in flight,
// or if they are received in another order.
class FakeEncoder : public FrameSink {
public:
    explicit FakeEncoder(std::size_t pipeline_depth)
        : pipeline_depth_{pipeline_depth}, buffers_(pipeline_depth + 1) {}

    bool is_consumed(std::size_t buffer) override {
        on_is_consumed(buffer);
        const std::lock_guard<std::mutex> lock{mutex_};
        // Like a CUDA event, it knows nothing of a frame that is loaded but not submitted.
        return buffers_.at(buffer).state != State::SUBMITTED || !held_;
    }

    void load(std::size_t input, std::size_t buffer) override {
        on_load();
        const std::lock_guard<std::mutex> lock{mutex_};
        require(is_free(buffers_.at(buffer)), "a frame was overwritten");
        buffers_[buffer] = {State::LOADED, input};
        ++loads_;
        changed_.notify_all();
    }

    void submit(std::size_t buffer) override {
        on_submit();
        const std::lock_guard<std::mutex> lock{mutex_};
        require(buffers_.at(buffer).state == State::LOADED, "a frame was submitted twice");
        require(in_flight_.size() < pipeline_depth_, "too many frames are in flight");
        buffers_[buffer].state = State::SUBMITTED;
        in_flight_.push_back({buffer, buffers_[buffer].input});
    }

    std::size_t receive(std::size_t buffer) override {
        on_receive();
        std::unique_lock<std::mutex> lock{mutex_};
        changed_.wait(lock, [this] { return !held_; });
        const FrameInFlight frame{in_flight_.front()};
        in_flight_.pop_front();
        require(frame.buffer == buffer, "the frames were received in another order");
        return FIRST_INPUT_BYTES + frame.input;
    }

    // While it is held, no frame is consumed or completed.
    void hold(bool held) {
        const std::lock_guard<std::mutex> lock{mutex_};
        held_ = held;
        changed_.notify_all();
    }

    void wait_for_loads(std::size_t count) {
        std::unique_lock<std::mutex> lock{mutex_};
        changed_.wait(lock, [this, count] { return loads_ >= count; });
    }

    std::size_t loads() {
        const std::lock_guard<std::mutex> lock{mutex_};
        return loads_;
    }

    std::function<void(std::size_t)> on_is_consumed{[](std::size_t) {}};
    std::function<void()> on_load{[] {}};
    std::function<void()> on_submit{[] {}};
    std::function<void()> on_receive{[] {}};

private:
    enum class State { EMPTY, LOADED, SUBMITTED };

    struct Buffer {
        State state{State::EMPTY};
        std::size_t input{0};
    };

    struct FrameInFlight {
        std::size_t buffer;
        std::size_t input;
    };

    bool is_free(const Buffer& buffer) const {
        return buffer.state == State::EMPTY || (buffer.state == State::SUBMITTED && !held_);
    }

    static void require(bool condition, const char* error) {
        if (!condition) {
            throw std::logic_error(error);
        }
    }

    const std::size_t pipeline_depth_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::vector<Buffer> buffers_;
    std::deque<FrameInFlight> in_flight_;
    std::size_t loads_{0};
    bool held_{false};
};

ReleaseSchedule schedule_from_now() {
    return {Clock::now() + PERIOD, FPS};
}

std::chrono::nanoseconds process_cpu_time() {
    timespec time{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &time);
    return std::chrono::seconds{time.tv_sec} + std::chrono::nanoseconds{time.tv_nsec};
}

TEST(Replay, RepeatsTheInputsAndRecordsEveryFrame) {
    constexpr std::size_t DEPTH{8};
    FakeEncoder encoder{DEPTH};
    Replay replay{encoder, schedule_from_now(), {INPUTS, DEPTH, 10}};
    const std::vector<FrameRecord> records{replay.finish()};
    ASSERT_EQ(records.size(), 10U);
    for (std::size_t frame{0}; frame < records.size(); ++frame) {
        ASSERT_TRUE(records[frame].completion) << frame;
        EXPECT_EQ(records[frame].completion->bytes, FIRST_INPUT_BYTES + frame % INPUTS);
        EXPECT_GE(records[frame].release_lag, 0ns);
        EXPECT_GE(records[frame].completion->latency, records[frame].release_lag);
    }
}

// At depth 2, frames 0 and 1 are in flight and frame 2 waits in the last input buffer.
TEST(Replay, DropsTheFramesThatAreReleasedWhileNoInputBufferIsFree) {
    constexpr std::size_t DEPTH{2};
    constexpr std::size_t DROPPED{5};
    FakeEncoder encoder{DEPTH};
    encoder.hold(true);
    std::size_t releases_without_buffer{0};
    encoder.on_is_consumed = [&](std::size_t buffer) {
        if (encoder.loads() == DEPTH + 1 && buffer == DEPTH - 1) {
            ++releases_without_buffer;
            encoder.hold(releases_without_buffer <= DROPPED);
        }
    };
    Replay replay{encoder, schedule_from_now(), {INPUTS, DEPTH, 9}};
    const std::vector<FrameRecord> records{replay.finish()};
    for (const std::size_t frame : {0, 1, 2, 8}) {
        EXPECT_TRUE(records[frame].completion) << frame;
    }
    for (std::size_t frame{DEPTH + 1}; frame <= DEPTH + DROPPED; ++frame) {
        EXPECT_FALSE(records[frame].completion) << frame;
        EXPECT_GT(records[frame].release_lag, 0ns) << frame;
    }
    EXPECT_GE(records[0].completion->latency, 8 * PERIOD);
    EXPECT_GE(records[2].completion->latency, 6 * PERIOD);
}

TEST(Replay, ALateReleaseDoesNotMoveTheScheduleOfTheFollowingFrames) {
    constexpr std::size_t DEPTH{8};
    FakeEncoder encoder{DEPTH};
    encoder.on_load = [&encoder] {
        if (encoder.loads() == 2) {
            std::this_thread::sleep_for(4 * PERIOD);
        }
    };
    const ReleaseSchedule schedule{schedule_from_now()};
    Replay replay{encoder, schedule, {INPUTS, DEPTH, 8}};
    const std::vector<FrameRecord> records{replay.finish()};
    for (std::size_t frame{3}; frame < 6; ++frame) {
        EXPECT_GE(records[frame].release_lag, (6 - frame) * PERIOD) << frame;
        ASSERT_TRUE(records[frame].completion) << frame;
        EXPECT_GE(records[frame].completion->latency, records[frame].release_lag) << frame;
    }
    // The last frame is released on the grid or later, never earlier.
    EXPECT_GE(Clock::now(), schedule.release(7));
}

TEST(Replay, ReleasesFramesUntilTheLastRecordedOneIsComplete) {
    constexpr std::size_t DEPTH{4};
    constexpr std::size_t RECORDED{3};
    FakeEncoder encoder{DEPTH};
    encoder.on_receive = [&encoder] { encoder.wait_for_loads(RECORDED + 1); };
    Replay replay{encoder, schedule_from_now(), {INPUTS, DEPTH, RECORDED}};
    const std::vector<FrameRecord> records{replay.finish()};
    ASSERT_EQ(records.size(), RECORDED);
    for (const FrameRecord& record : records) {
        EXPECT_TRUE(record.completion);
    }
}

TEST(Replay, ReleasesFramesUntilItIsFinished) {
    constexpr std::size_t DEPTH{4};
    FakeEncoder encoder{DEPTH};
    Replay replay{encoder, schedule_from_now(), {INPUTS, DEPTH, 1}};
    encoder.wait_for_loads(5);
    EXPECT_EQ(replay.finish().size(), 1U);
}

TEST(Replay, WaitsWithoutUsingTheCpu) {
    constexpr std::size_t DEPTH{1};
    FakeEncoder encoder{DEPTH};
    encoder.on_receive = [] { std::this_thread::sleep_for(PERIOD / 2); };
    const std::chrono::nanoseconds cpu_before{process_cpu_time()};
    Replay replay{encoder, schedule_from_now(), {INPUTS, DEPTH, 50}};
    replay.finish();
    EXPECT_LT(process_cpu_time() - cpu_before, 50 * PERIOD / 4);
}

class ReplayErrorTest : public testing::TestWithParam<std::function<void()> FakeEncoder::*> {};

TEST_P(ReplayErrorTest, EndsTheReplayAndReachesTheCaller) {
    FakeEncoder encoder{2};
    encoder.*GetParam() = [] { throw std::runtime_error("lost the GPU"); };
    constexpr std::uint64_t ONE_HOUR{3600 * FPS};
    const ReleaseSchedule schedule{schedule_from_now()};
    Replay replay{encoder, schedule, {INPUTS, 2, ONE_HOUR}};
    EXPECT_THROW(replay.sleep_until(schedule.release(ONE_HOUR)), std::runtime_error);
    EXPECT_THROW(replay.finish(), std::runtime_error);
}

INSTANTIATE_TEST_SUITE_P(EveryThread, ReplayErrorTest,
                         testing::Values(&FakeEncoder::on_load, &FakeEncoder::on_submit,
                                         &FakeEncoder::on_receive));

TEST(Replay, EndsWhenItIsDestroyed) {
    FakeEncoder encoder{2};
    const Clock::time_point start{Clock::now()};
    {
        const Replay replay{encoder, schedule_from_now(), {INPUTS, 2, 3600 * FPS}};
    }
    EXPECT_LT(Clock::now() - start, 60s);
}

}  // namespace
}  // namespace cujpegxl_eval
