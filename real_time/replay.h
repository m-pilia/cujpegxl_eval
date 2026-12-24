// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

// Replays frames in real time: every frame is released at its scheduled time,
// whatever happened to the frames before it, and goes to an encoder through a
// fixed number of input buffers.

#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include "real_time/release_schedule.h"

namespace cujpegxl_eval {

// Takes the released frames. Frames are received in the order in which they are
// submitted. One thread calls is_consumed() and load(), a second one submit() and a
// third one receive(). Errors are thrown.
class FrameSink {
public:
    virtual ~FrameSink() = default;

    // Whether the frame last submitted from `buffer`, if any, needs it no longer.
    virtual bool is_consumed(std::size_t buffer) = 0;
    // Starts to copy an input frame into `buffer`.
    virtual void load(std::size_t input, std::size_t buffer) = 0;
    // Starts to encode the frame in `buffer`, once it is copied.
    virtual void submit(std::size_t buffer) = 0;
    // Waits for the oldest frame that was submitted and not received, which was in
    // `buffer`; returns the size of its bitstream.
    virtual std::size_t receive(std::size_t buffer) = 0;
};

struct ReplayOptions {
    // Repeated in a loop.
    std::size_t inputs;
    // Frames submitted and not received. There is one input buffer more.
    std::size_t pipeline_depth;
    std::uint64_t recorded_frames;
};

struct Completion {
    // Since the scheduled release.
    Clock::duration latency;
    std::size_t bytes;
};

struct FrameRecord {
    // From the scheduled release to the moment when the free input buffers were
    // looked up.
    Clock::duration release_lag{};
    // None if the frame was dropped, because no input buffer was free.
    std::optional<Completion> completion;
};

// Runs from its construction on. After the recorded frames, it goes on releasing
// frames until finish() is called and all recorded ones are complete, so that the last
// of them are encoded under the same load as the others.
class Replay {
public:
    Replay(FrameSink& sink, const ReleaseSchedule& schedule, const ReplayOptions& options);
    Replay(const Replay&) = delete;
    Replay& operator=(const Replay&) = delete;
    // Ends a replay that is not finished.
    ~Replay();

    // Sleeps until `time`; throws the error that ended the replay if there is one.
    void sleep_until(Clock::time_point time);

    // Ends the replay after the recorded frames; returns the records of the frames in the order of
    // their release, or throws the error that ended the replay.
    std::vector<FrameRecord> finish();

private:
    struct AcceptedFrame {
        std::uint64_t frame;
        std::size_t buffer;
    };

    void pace();
    void submit();
    void receive();
    // Runs one of the above and keeps its error.
    void run(const char* thread_name, void (Replay::*loop)());

    bool is_recorded(std::uint64_t frame) const { return frame < records_.size(); }
    std::optional<std::size_t> find_free_buffer();
    void join();
    void throw_error() const;

    FrameSink& sink_;
    const ReleaseSchedule schedule_;
    const ReplayOptions options_;
    std::vector<FrameRecord> records_;

    std::mutex mutex_;
    std::condition_variable submittable_;
    std::condition_variable receivable_;
    std::condition_variable ended_;
    // Oldest first. Neither grows beyond the number of input buffers.
    std::vector<AcceptedFrame> waiting_;
    std::vector<AcceptedFrame> in_flight_;
    std::uint64_t incomplete_recorded_{0};
    bool finishing_{false};
    bool all_released_{false};
    bool all_submitted_{false};
    std::exception_ptr error_;

    std::thread pacer_;
    std::thread submitter_;
    std::thread receiver_;
};

}  // namespace cujpegxl_eval
