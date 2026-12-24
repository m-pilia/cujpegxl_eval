// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "real_time/gpu_sinks.h"

#include <chrono>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace cujpegxl_eval {
namespace {

// Odd, so that the chroma planes are wider than the luma plane.
constexpr FrameFormat FORMAT{.width = 517,
                             .height = 301,
                             .matrix = CUJPEGXL_YCBCR_MATRIX_BT709,
                             .range = CUJPEGXL_YCBCR_RANGE_LIMITED,
                             .siting = CUJPEGXL_CHROMA_SITING_LEFT};
constexpr float DISTANCE{1.0F};
constexpr std::size_t INPUTS{3};
constexpr std::size_t DEPTH{2};

// Every plane has a pattern whose period grows with the index of the frame, so that the size of
// a bitstream tells which frame it is and whether both planes were read where they are.
std::vector<std::uint8_t> make_frame(std::size_t index) {
    std::vector<std::uint8_t> frame;
    const auto append_plane{[&](std::size_t width, std::size_t height, std::size_t scale) {
        for (std::size_t y{0}; y < height; ++y) {
            for (std::size_t x{0}; x < width; ++x) {
                frame.push_back(
                    static_cast<std::uint8_t>(64 + (x * y / (scale * (index + 1))) % 128));
            }
        }
    }};
    append_plane(FORMAT.width, FORMAT.height, 3);
    append_plane(FORMAT.chroma_pitch(), (FORMAT.height + 1) / 2, 7);
    return frame;
}

std::vector<std::string> write_frames() {
    std::vector<std::string> files;
    for (std::size_t i{0}; i < INPUTS; ++i) {
        const std::vector<std::uint8_t> frame{make_frame(i)};
        files.push_back(testing::TempDir() + "frame_" + std::to_string(i) + ".nv12");
        std::ofstream{files.back(), std::ios::binary}.write(
            reinterpret_cast<const char*>(frame.data()),
            static_cast<std::streamsize>(frame.size()));
    }
    return files;
}

// Through the public interface alone, with the planes in allocations of their own.
std::size_t encoded_bytes(const std::vector<std::uint8_t>& frame) {
    const cujpegxl_config config{
        .width = FORMAT.width, .height = FORMAT.height, .distance = DISTANCE};
    std::size_t capacity{0};
    EXPECT_EQ(cujpegxl_max_output_size(&config, &capacity), CUJPEGXL_OK);
    std::vector<std::uint8_t> bitstream(capacity);
    cujpegxl_output output{.data = bitstream.data(), .size = 0, .capacity = capacity};
    const std::size_t luma_bytes{std::size_t{FORMAT.width} * FORMAT.height};
    void* luma{nullptr};
    void* chroma{nullptr};
    EXPECT_EQ(cudaMalloc(&luma, luma_bytes), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&chroma, frame.size() - luma_bytes), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(luma, frame.data(), luma_bytes, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(chroma, frame.data() + luma_bytes, frame.size() - luma_bytes,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    const cujpegxl_input input{.format = CUJPEGXL_FORMAT_NV12,
                               .planes = {luma, chroma, nullptr},
                               .pitches = {FORMAT.width, FORMAT.width + 1, 0},
                               .matrix = FORMAT.matrix,
                               .range = FORMAT.range,
                               .siting = FORMAT.siting,
                               .stream = nullptr,
                               .consumed_event = nullptr};
    cujpegxl_encoder* encoder{nullptr};
    cujpegxl_output* received{nullptr};
    EXPECT_EQ(cujpegxl_encoder_create(&config, 0, 1, &encoder), CUJPEGXL_OK);
    EXPECT_EQ(cujpegxl_encoder_submit(encoder, &input, &output), CUJPEGXL_OK);
    EXPECT_EQ(cujpegxl_encoder_receive(encoder, &received), CUJPEGXL_OK);
    cujpegxl_encoder_destroy(encoder);
    cudaFree(luma);
    cudaFree(chroma);
    return output.size;
}

std::vector<FrameRecord> replay_frames(FrameSink& sink) {
    using namespace std::chrono_literals;
    constexpr std::uint32_t FPS{50};
    constexpr std::uint64_t FRAMES{30};
    Replay replay{sink, {Clock::now() + 10ms, FPS}, {INPUTS, DEPTH, FRAMES}};
    return replay.finish();
}

TEST(EncoderSink, EncodesEveryFrameThatItCopies) {
    const PinnedFrames frames{write_frames(), FORMAT};
    std::vector<InputBuffer> buffers{make_input_buffers(DEPTH + 1, frames.frame_bytes())};
    EncoderSink sink{frames, buffers, FORMAT, DISTANCE, DEPTH};
    std::vector<std::size_t> expected;
    for (std::size_t i{0}; i < INPUTS; ++i) {
        expected.push_back(encoded_bytes(make_frame(i)));
    }
    ASSERT_NE(expected[0], expected[1]);
    ASSERT_NE(expected[1], expected[2]);

    const std::vector<FrameRecord> records{replay_frames(sink)};
    std::size_t encoded{0};
    for (std::size_t i{0}; i < records.size(); ++i) {
        if (records[i].completion) {
            ++encoded;
            EXPECT_EQ(records[i].completion->bytes, expected[i % INPUTS]) << i;
        }
    }
    // The first frames can be dropped, while the encoder allocates its memory.
    EXPECT_GE(encoded, records.size() / 2);
}

TEST(CopySink, CompletesEveryFrameWithoutABitstream) {
    const PinnedFrames frames{write_frames(), FORMAT};
    std::vector<InputBuffer> buffers{make_input_buffers(DEPTH + 1, frames.frame_bytes())};
    CopySink sink{frames, buffers};
    for (const FrameRecord& record : replay_frames(sink)) {
        ASSERT_TRUE(record.completion);
        EXPECT_EQ(record.completion->bytes, 0U);
    }
}

}  // namespace
}  // namespace cujpegxl_eval
