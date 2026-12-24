// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "real_time/replay.h"

#include <pthread.h>

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <ctime>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace cujpegxl_eval {
namespace {

// The standard library can sleep for the remaining time instead, which would add the
// time for which the thread is preempted between reading the clock and sleeping.
void sleep_until_absolute(Clock::time_point time) {
    const auto since_epoch{
        std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch())};
    const auto seconds{std::chrono::duration_cast<std::chrono::seconds>(since_epoch)};
    const timespec wake_up{.tv_sec = seconds.count(), .tv_nsec = (since_epoch - seconds).count()};
    int status{EINTR};
    while (status == EINTR) {
        status = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &wake_up, nullptr);
    }
    if (status != 0) {
        throw std::system_error(status, std::generic_category(), "clock_nanosleep");
    }
}

}  // namespace

Replay::Replay(FrameSink& sink, const ReleaseSchedule& schedule, const ReplayOptions& options)
    : sink_{sink}, schedule_{schedule}, options_{options}, records_(options.recorded_frames) {
    assert(options.inputs > 0 && options.pipeline_depth > 0 && options.recorded_frames > 0);
    waiting_.reserve(options.pipeline_depth + 1);
    in_flight_.reserve(options.pipeline_depth);
    receiver_ = std::thread{[this] { run("receiver", &Replay::receive); }};
    submitter_ = std::thread{[this] { run("submitter", &Replay::submit); }};
    pacer_ = std::thread{[this] { run("pacer", &Replay::pace); }};
}

Replay::~Replay() {
    {
        const std::lock_guard<std::mutex> lock{mutex_};
        if (!error_) {
            error_ = std::make_exception_ptr(std::runtime_error("the replay was cancelled"));
        }
    }
    submittable_.notify_all();
    receivable_.notify_all();
    join();
}

void Replay::join() {
    for (std::thread* thread : {&pacer_, &submitter_, &receiver_}) {
        if (thread->joinable()) {
            thread->join();
        }
    }
}

void Replay::throw_error() const {
    if (error_) {
        std::rethrow_exception(error_);
    }
}

void Replay::sleep_until(Clock::time_point time) {
    std::unique_lock<std::mutex> lock{mutex_};
    ended_.wait_until(lock, time, [this] { return error_ != nullptr; });
    throw_error();
}

std::vector<FrameRecord> Replay::finish() {
    {
        const std::lock_guard<std::mutex> lock{mutex_};
        finishing_ = true;
    }
    join();
    throw_error();
    return std::move(records_);
}

void Replay::run(const char* thread_name, void (Replay::*loop)()) {
    pthread_setname_np(pthread_self(), thread_name);
    try {
        (this->*loop)();
    } catch (...) {
        {
            const std::lock_guard<std::mutex> lock{mutex_};
            if (!error_) {
                error_ = std::current_exception();
            }
        }
        submittable_.notify_all();
        receivable_.notify_all();
        ended_.notify_all();
    }
}

std::optional<std::size_t> Replay::find_free_buffer() {
    for (std::size_t buffer{0}; buffer <= options_.pipeline_depth; ++buffer) {
        {
            const std::lock_guard<std::mutex> lock{mutex_};
            if (std::any_of(waiting_.begin(), waiting_.end(),
                            [buffer](const AcceptedFrame& f) { return f.buffer == buffer; })) {
                continue;
            }
        }
        if (sink_.is_consumed(buffer)) {
            return buffer;
        }
    }
    return std::nullopt;
}

void Replay::pace() {
    for (std::uint64_t frame{0};; ++frame) {
        const Clock::time_point scheduled{schedule_.release(frame)};
        sleep_until_absolute(scheduled);
        const Clock::duration lag{Clock::now() - scheduled};
        {
            const std::lock_guard<std::mutex> lock{mutex_};
            if (error_) {
                return;
            }
            if (finishing_ && !is_recorded(frame) && incomplete_recorded_ == 0) {
                all_released_ = true;
                break;
            }
        }
        const std::optional<std::size_t> buffer{find_free_buffer()};
        if (is_recorded(frame)) {
            records_[frame].release_lag = lag;
        }
        if (!buffer) {
            continue;
        }
        sink_.load(frame % options_.inputs, *buffer);
        {
            const std::lock_guard<std::mutex> lock{mutex_};
            waiting_.push_back({frame, *buffer});
            incomplete_recorded_ += is_recorded(frame) ? 1 : 0;
        }
        submittable_.notify_one();
    }
    submittable_.notify_one();
}

void Replay::submit() {
    std::unique_lock<std::mutex> lock{mutex_};
    for (;;) {
        submittable_.wait(lock, [this] {
            return error_ ||
                   (waiting_.empty() ? all_released_ : in_flight_.size() < options_.pipeline_depth);
        });
        if (error_ || waiting_.empty()) {
            break;
        }
        const AcceptedFrame next{waiting_.front()};
        lock.unlock();
        sink_.submit(next.buffer);
        lock.lock();
        waiting_.erase(waiting_.begin());
        in_flight_.push_back(next);
        receivable_.notify_one();
    }
    all_submitted_ = true;
    receivable_.notify_one();
}

void Replay::receive() {
    std::unique_lock<std::mutex> lock{mutex_};
    for (;;) {
        receivable_.wait(lock, [this] { return error_ || !in_flight_.empty() || all_submitted_; });
        if (error_ || in_flight_.empty()) {
            return;
        }
        const auto [frame, buffer]{in_flight_.front()};
        lock.unlock();
        const std::size_t bytes{sink_.receive(buffer)};
        const Clock::duration latency{Clock::now() - schedule_.release(frame)};
        lock.lock();
        in_flight_.erase(in_flight_.begin());
        if (is_recorded(frame)) {
            records_[frame].completion = Completion{latency, bytes};
            --incomplete_recorded_;
        }
        submittable_.notify_one();
    }
}

}  // namespace cujpegxl_eval
