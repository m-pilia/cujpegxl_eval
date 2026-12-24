// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

// The frames of the replay in pinned host memory, their input buffers on the GPU, and what
// happens to the frames there.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "cujpegxl/cujpegxl.h"
#include "real_time/replay.h"

namespace cujpegxl_eval {

struct FrameFormat {
    std::uint32_t width;
    std::uint32_t height;
    cujpegxl_ycbcr_matrix matrix;
    cujpegxl_ycbcr_range range;
    cujpegxl_chroma_siting siting;

    std::size_t chroma_pitch() const { return (std::size_t{width} + 1) / 2 * 2; }
    std::size_t luma_bytes() const { return std::size_t{width} * height; }
    std::size_t bytes() const {
        return luma_bytes() + chroma_pitch() * ((std::size_t{height} + 1) / 2);
    }
};

// 4:2:0 frames, luma and then interleaved chroma without padding. The files are dropped from
// the page cache: a Jetson fails to allocate device memory when most of the host's memory
// holds cached files.
class PinnedFrames {
public:
    PinnedFrames(const std::vector<std::string>& files, const FrameFormat& format);

    std::size_t count() const { return frames_.size(); }
    std::size_t frame_bytes() const { return frame_bytes_; }
    const std::uint8_t* frame(std::size_t index) const { return frames_[index].get(); }

private:
    struct Free {
        void operator()(std::uint8_t* memory) const { cudaFreeHost(memory); }
    };

    std::size_t frame_bytes_;
    std::vector<std::unique_ptr<std::uint8_t, Free>> frames_;
};

// The driver of a Jetson keeps memory that was freed in a pool, and counts it as used.
// Allocations from the pool do not show in the free memory, so this holds enough device memory,
// together with `held_bytes` allocated through CUDA before, that nothing is left in the pool.
// Empty on other machines.
class DrainedMemoryPool {
public:
    explicit DrainedMemoryPool(std::size_t held_bytes);

private:
    struct Free {
        void operator()(std::uint8_t* memory) const { cudaFree(memory); }
    };

    std::unique_ptr<std::uint8_t, Free> memory_;
};

// A device buffer for one frame, with the stream that copies frames into it.
class InputBuffer {
public:
    explicit InputBuffer(std::size_t bytes);

    void load(const PinnedFrames& frames, std::size_t index);
    // Whether the work before `consumed_event()` is complete, or the event was never recorded.
    bool is_consumed() const;

    const std::uint8_t* data() const { return memory_.get(); }
    cudaStream_t stream() const { return stream_.get(); }
    // The host can wait for it without spinning.
    cudaEvent_t consumed_event() const { return consumed_event_.get(); }

private:
    struct Destroy {
        void operator()(std::uint8_t* memory) const { cudaFree(memory); }
        void operator()(cudaStream_t stream) const { cudaStreamDestroy(stream); }
        void operator()(cudaEvent_t event) const { cudaEventDestroy(event); }
    };

    std::unique_ptr<std::uint8_t, Destroy> memory_;
    std::unique_ptr<CUstream_st, Destroy> stream_;
    std::unique_ptr<CUevent_st, Destroy> consumed_event_;
};

std::vector<InputBuffer> make_input_buffers(std::size_t count, std::size_t bytes);

// Encodes with cujpegxl. An input buffer is consumed when the encoder signals it.
class EncoderSink : public FrameSink {
public:
    EncoderSink(const PinnedFrames& frames, std::vector<InputBuffer>& buffers,
                const FrameFormat& format, float distance, std::uint32_t pipeline_depth);

    bool is_consumed(std::size_t buffer) override;
    void load(std::size_t input, std::size_t buffer) override;
    void submit(std::size_t buffer) override;
    std::size_t receive(std::size_t buffer) override;

    // The free device memory lost since just before the encoder was created. On a Jetson the
    // device shares its memory with the host, so this includes the encoder's host memory, and is
    // too low without a DrainedMemoryPool.
    std::int64_t encoder_memory_bytes() const;

private:
    struct Destroy {
        void operator()(cujpegxl_encoder* encoder) const { cujpegxl_encoder_destroy(encoder); }
    };

    const PinnedFrames& frames_;
    std::vector<InputBuffer>& buffers_;
    const FrameFormat format_;
    // In use until the frame is received, so one per frame in flight.
    std::vector<std::unique_ptr<std::uint8_t[]>> bitstreams_;
    std::vector<cujpegxl_output> outputs_;
    std::size_t next_output_{0};
    std::size_t free_memory_before_;
    std::unique_ptr<cujpegxl_encoder, Destroy> encoder_;
};

// Does nothing with a frame after the copy, on whose completion the frame is received and its
// input buffer is consumed.
class CopySink : public FrameSink {
public:
    CopySink(const PinnedFrames& frames, std::vector<InputBuffer>& buffers);

    bool is_consumed(std::size_t buffer) override;
    void load(std::size_t input, std::size_t buffer) override;
    void submit(std::size_t buffer) override;
    // Returns 0.
    std::size_t receive(std::size_t buffer) override;

private:
    const PinnedFrames& frames_;
    std::vector<InputBuffer>& buffers_;
};

}  // namespace cujpegxl_eval
