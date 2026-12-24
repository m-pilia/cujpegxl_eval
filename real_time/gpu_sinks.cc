// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "real_time/gpu_sinks.h"

#include <fcntl.h>
#include <pthread.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <fstream>
#include <stdexcept>
#include <system_error>

#include "tools/benchmark/bench_run.h"
#include "tools/benchmark/check_cuda.h"

namespace cujpegxl_eval {
namespace {

using cujpegxl::tools::check_cuda;

void check_encoder(cujpegxl_status status, const std::string& what) {
    if (status != CUJPEGXL_OK) {
        throw std::runtime_error("cujpegxl " + what + " failed: " + cujpegxl_status_string(status));
    }
}

std::size_t free_device_memory() {
    std::size_t free{0};
    std::size_t total{0};
    check_cuda(cudaMemGetInfo(&free, &total), "cudaMemGetInfo");
    return free;
}

void drop_from_page_cache(const std::string& path) {
    const int file{open(path.c_str(), O_RDONLY | O_CLOEXEC)};
    if (file < 0) {
        throw std::system_error(errno, std::generic_category(), path);
    }
    // Only advice: if it fails, the pages stay.
    posix_fadvise(file, 0, 0, POSIX_FADV_DONTNEED);
    close(file);
}

}  // namespace

PinnedFrames::PinnedFrames(const std::vector<std::string>& files, const FrameFormat& format)
    : frame_bytes_{format.bytes()} {
    for (const std::string& file : files) {
        const std::vector<std::uint8_t> bytes{cujpegxl::tools::read_input(file, frame_bytes_)};
        drop_from_page_cache(file);
        void* memory{nullptr};
        check_cuda(cudaHostAlloc(&memory, frame_bytes_, cudaHostAllocDefault), "cudaHostAlloc");
        frames_.emplace_back(static_cast<std::uint8_t*>(memory));
        std::copy(bytes.begin(), bytes.end(), frames_.back().get());
    }
}

DrainedMemoryPool::DrainedMemoryPool(std::size_t held_bytes) {
    std::ifstream file{"/sys/module/nvmap/parameters/pool_size"};
    std::size_t capacity_pages{0};
    if (!(file >> capacity_pages)) {
        return;
    }
    const std::size_t capacity_bytes{capacity_pages * static_cast<std::size_t>(getpagesize())};
    if (capacity_bytes > held_bytes) {
        void* memory{nullptr};
        check_cuda(cudaMalloc(&memory, capacity_bytes - held_bytes), "cudaMalloc");
        memory_.reset(static_cast<std::uint8_t*>(memory));
    }
}

InputBuffer::InputBuffer(std::size_t bytes) {
    void* memory{nullptr};
    check_cuda(cudaMalloc(&memory, bytes), "cudaMalloc");
    memory_.reset(static_cast<std::uint8_t*>(memory));
    cudaStream_t stream{nullptr};
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    stream_.reset(stream);
    cudaEvent_t event{nullptr};
    check_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming | cudaEventBlockingSync),
               "cudaEventCreate");
    consumed_event_.reset(event);
}

void InputBuffer::load(const PinnedFrames& frames, std::size_t index) {
    check_cuda(cudaMemcpyAsync(memory_.get(), frames.frame(index), frames.frame_bytes(),
                               cudaMemcpyHostToDevice, stream()),
               "cudaMemcpyAsync");
}

bool InputBuffer::is_consumed() const {
    const cudaError_t status{cudaEventQuery(consumed_event())};
    if (status == cudaErrorNotReady) {
        return false;
    }
    check_cuda(status, "cudaEventQuery");
    return true;
}

std::vector<InputBuffer> make_input_buffers(std::size_t count, std::size_t bytes) {
    std::vector<InputBuffer> buffers;
    for (std::size_t i{0}; i < count; ++i) {
        buffers.emplace_back(bytes);
    }
    return buffers;
}

EncoderSink::EncoderSink(const PinnedFrames& frames, std::vector<InputBuffer>& buffers,
                         const FrameFormat& format, float distance, std::uint32_t pipeline_depth)
    : frames_{frames}, buffers_{buffers}, format_{format} {
    const cujpegxl_config config{
        .width = format.width, .height = format.height, .distance = distance};
    std::size_t capacity{0};
    check_encoder(cujpegxl_max_output_size(&config, &capacity), "max_output_size");
    // The capacity is that of the worst case, many times the size of real bitstreams. Only the
    // pages that these can need are touched, so that the encoder causes no page faults there.
    const std::size_t touched_bytes{std::min(capacity, frames.frame_bytes())};
    for (std::uint32_t i{0}; i < pipeline_depth; ++i) {
        bitstreams_.emplace_back(new std::uint8_t[capacity]);
        std::fill_n(bitstreams_.back().get(), touched_bytes, std::uint8_t{0});
        outputs_.push_back({.data = bitstreams_.back().get(), .size = 0, .capacity = capacity});
    }

    free_memory_before_ = free_device_memory();
    std::array<char, 16> thread_name{};
    pthread_getname_np(pthread_self(), thread_name.data(), thread_name.size());
    // The encoder's threads take the name of the thread that creates them.
    pthread_setname_np(pthread_self(), "encoder");
    cujpegxl_encoder* encoder{nullptr};
    const cujpegxl_status status{cujpegxl_encoder_create(&config, 0, pipeline_depth, &encoder)};
    pthread_setname_np(pthread_self(), thread_name.data());
    check_encoder(status, "encoder_create");
    encoder_.reset(encoder);
}

bool EncoderSink::is_consumed(std::size_t buffer) {
    return buffers_[buffer].is_consumed();
}

void EncoderSink::load(std::size_t input, std::size_t buffer) {
    buffers_[buffer].load(frames_, input);
}

void EncoderSink::submit(std::size_t buffer) {
    const InputBuffer& input_buffer{buffers_[buffer]};
    const cujpegxl_input input{
        .format = CUJPEGXL_FORMAT_NV12,
        .planes = {input_buffer.data(), input_buffer.data() + format_.luma_bytes(), nullptr},
        .pitches = {format_.width, format_.chroma_pitch(), 0},
        .matrix = format_.matrix,
        .range = format_.range,
        .siting = format_.siting,
        .stream = input_buffer.stream(),
        .consumed_event = input_buffer.consumed_event()};
    check_encoder(cujpegxl_encoder_submit(encoder_.get(), &input, &outputs_[next_output_]),
                  "encoder_submit");
    next_output_ = (next_output_ + 1) % outputs_.size();
}

std::size_t EncoderSink::receive(std::size_t /*buffer*/) {
    cujpegxl_output* output{nullptr};
    check_encoder(cujpegxl_encoder_receive(encoder_.get(), &output), "encoder_receive");
    return output->size;
}

std::int64_t EncoderSink::encoder_memory_bytes() const {
    return static_cast<std::int64_t>(free_memory_before_) -
           static_cast<std::int64_t>(free_device_memory());
}

CopySink::CopySink(const PinnedFrames& frames, std::vector<InputBuffer>& buffers)
    : frames_{frames}, buffers_{buffers} {}

bool CopySink::is_consumed(std::size_t buffer) {
    return buffers_[buffer].is_consumed();
}

void CopySink::load(std::size_t input, std::size_t buffer) {
    buffers_[buffer].load(frames_, input);
}

void CopySink::submit(std::size_t buffer) {
    const InputBuffer& input_buffer{buffers_[buffer]};
    check_cuda(cudaEventRecord(input_buffer.consumed_event(), input_buffer.stream()),
               "cudaEventRecord");
}

std::size_t CopySink::receive(std::size_t buffer) {
    check_cuda(cudaEventSynchronize(buffers_[buffer].consumed_event()), "cudaEventSynchronize");
    return 0;
}

}  // namespace cujpegxl_eval
