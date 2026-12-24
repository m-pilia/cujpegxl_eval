// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

// Replays raw 4:2:0 frames in real time into cujpegxl, and measures the latency of every
// frame, the dropped frames, and the CPU time, GPU use, power and memory.
//
// The frames are held in pinned host memory. Every frame period one of them is released: if
// an input buffer on the GPU is free, the frame is copied there and encoded, otherwise it is
// dropped. The latency of a frame counts from its scheduled release to its complete bitstream
// in host memory. A frame can wait in its buffer until the encoder accepts it.
//
// The run document has one row. All its values are of the frames released in the measured time,
// which follows the warm-up, and of that time; frames in flight at its start and at its end are
// not separated. Its power, GPU use and the lines of tegrastats exist only with
// --tegrastats-interval-ms.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include "cujpegxl/cujpegxl.h"
#include "real_time/frame_results.h"
#include "real_time/gpu_sinks.h"
#include "real_time/release_schedule.h"
#include "real_time/replay.h"
#include "real_time/tegra_monitor.h"
#include "real_time/thread_cpu_time.h"
#include "src/worker_pool.h"
#include "tools/benchmark/bench_options.h"
#include "tools/benchmark/bench_run.h"
#include "tools/benchmark/check_cuda.h"
#include "tools/metadata/run_metadata.h"

namespace {

using cujpegxl_eval::Clock;

constexpr const char* USAGE =
    "real_time_bench: replay raw frames in real time into cujpegxl.\n"
    "\n"
    "Usage:\n"
    "  real_time_bench [options] <frame1.nv12> [...]\n"
    "\n"
    "The frames are replayed in a loop. Options (* required):\n"
    "  --dims=WxH                  * Frame dimensions in pixels.\n"
    "  --fps=N                     * Frames released per second.\n"
    "  --warmup-seconds=N          * Time before the measured time, at the same pace.\n"
    "  --seconds=N                 * Measured time.\n"
    "  --distance=F                * Butteraugli distance.\n"
    "  --pipeline-depth=N          * Frames in flight in the encoder. There is one input\n"
    "                              buffer more.\n"
    "  --matrix=<bt709|bt601>      Y'CbCr matrix (default bt709).\n"
    "  --range=<full|limited>      Sample range (default full).\n"
    "  --siting=<center|left>      Horizontal chroma siting (default center).\n"
    "  --copies-only               Copy the frames to the GPU, but leave the encoder idle.\n"
    "  --tegrastats-interval-ms=N  Sample the power and the GPU use of a Jetson.\n"
    "  --dataset=NAME              Dataset name recorded in the run document.\n"
    "  --output=PATH               Run document path (default:\n"
    "                              real_time_bench-<UTC time>.json).\n"
    "  -h, --help                  Show this help.\n";

struct Options {
    cujpegxl_eval::FrameFormat format{};
    std::optional<std::int64_t> frames_per_second;
    std::optional<std::int64_t> warmup_seconds;
    std::optional<std::int64_t> seconds;
    std::optional<double> distance;
    std::optional<std::int64_t> pipeline_depth;
    bool copies_only{false};
    std::optional<std::int64_t> tegrastats_interval_ms;
    std::optional<std::string> dataset;
    std::optional<std::string> output;
    bool help{false};
    std::vector<std::string> files;
};

template <typename Enum>
void add_choice(cujpegxl::tools::OptionParser& parser, const std::string& name, Enum& value,
                std::initializer_list<std::pair<const char*, Enum>> choices) {
    parser.add(name, [name, &value,
                      choices = std::vector<std::pair<std::string, Enum>>(
                          choices.begin(), choices.end())](const std::string& text) {
        for (const auto& [choice_name, choice] : choices) {
            if (text == choice_name) {
                value = choice;
                return;
            }
        }
        throw std::invalid_argument("invalid value for " + name + ": " + text);
    });
}

Options parse_options(const std::vector<std::string>& args) {
    Options options{};
    cujpegxl::tools::OptionParser parser{};
    parser.add("--dims", [&options](const std::string& text) {
        std::uint32_t width{0};
        std::uint32_t height{0};
        char rest{'\0'};
        if (std::sscanf(text.c_str(), "%ux%u%c", &width, &height, &rest) != 2) {
            throw std::invalid_argument("expected --dims=WxH, got: " + text);
        }
        options.format.width = width;
        options.format.height = height;
    });
    parser.add_integer("--fps", options.frames_per_second, 1);
    parser.add_integer("--warmup-seconds", options.warmup_seconds, 1);
    parser.add_integer("--seconds", options.seconds, 1);
    parser.add_positive_number("--distance", options.distance);
    parser.add_integer("--pipeline-depth", options.pipeline_depth, 1);
    add_choice(parser, "--matrix", options.format.matrix,
               {{"bt709", CUJPEGXL_YCBCR_MATRIX_BT709}, {"bt601", CUJPEGXL_YCBCR_MATRIX_BT601}});
    add_choice(parser, "--range", options.format.range,
               {{"full", CUJPEGXL_YCBCR_RANGE_FULL}, {"limited", CUJPEGXL_YCBCR_RANGE_LIMITED}});
    add_choice(parser, "--siting", options.format.siting,
               {{"center", CUJPEGXL_CHROMA_SITING_CENTER}, {"left", CUJPEGXL_CHROMA_SITING_LEFT}});
    parser.add_flag("--copies-only", options.copies_only);
    parser.add_integer("--tegrastats-interval-ms", options.tegrastats_interval_ms, 1);
    parser.add_string("--dataset", options.dataset);
    parser.add_string("--output", options.output);
    parser.add_flag("--help", options.help);
    parser.add_flag("-h", options.help);
    options.files = parser.parse(args);
    if (!options.help &&
        (options.format.width == 0 || !options.frames_per_second || !options.warmup_seconds ||
         !options.seconds || !options.distance || !options.pipeline_depth)) {
        throw std::invalid_argument("a required option is missing, see --help");
    }
    if (!options.help && options.files.empty()) {
        throw std::invalid_argument("at least one input file is required");
    }
    return options;
}

double microseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::micro>(duration).count();
}

struct CpuTime {
    double process_us;
    std::vector<cujpegxl_eval::ThreadCpuTime> threads;
};

CpuTime cpu_time() {
    return {cujpegxl::tools::process_cpu_us(), cujpegxl_eval::thread_cpu_times()};
}

nlohmann::json cpu_results(const CpuTime& before, const CpuTime& after, double encoded_frames) {
    nlohmann::json threads(nlohmann::json::value_t::array);
    for (const cujpegxl_eval::ThreadCpuTime& thread :
         cujpegxl_eval::cpu_time_since(before.threads, after.threads)) {
        threads.push_back({{"id", thread.id},
                           {"name", thread.name},
                           {"user_us", thread.user_us},
                           {"system_us", thread.system_us}});
    }
    return {{"cpu_us_per_frame", (after.process_us - before.process_us) / encoded_frames},
            {"cpu_threads", threads}};
}

nlohmann::json tegra_results(const std::vector<cujpegxl_eval::TegraSample>& samples,
                             Clock::time_point begin, Clock::time_point end,
                             double encoded_frames) {
    nlohmann::json mean_power;
    nlohmann::json energy;
    for (const char* rail : {"VDD_IN", "VDD_CPU_GPU_CV"}) {
        const double power_mw{cujpegxl_eval::mean_power_mw(samples, rail)};
        mean_power[rail] = power_mw;
        energy[rail] =
            power_mw * std::chrono::duration<double>(end - begin).count() / encoded_frames;
    }
    nlohmann::json lines(nlohmann::json::value_t::array);
    for (const cujpegxl_eval::TegraSample& sample : samples) {
        lines.push_back({{"time_us", microseconds(sample.time - begin)},
                         {"line", sample.tegrastats},
                         {"gpu_busy_cycles", sample.gpu_cycles.busy},
                         {"gpu_total_cycles", sample.gpu_cycles.total}});
    }
    return {{"gpu_busy_share", cujpegxl_eval::gpu_busy_share(samples)},
            {"mean_power_mw", mean_power},
            {"energy_mj_per_frame", energy},
            {"tegrastats", lines}};
}

nlohmann::json run_replay(const Options& options) {
    const std::size_t depth{static_cast<std::size_t>(options.pipeline_depth.value())};
    const cujpegxl_eval::PinnedFrames frames{options.files, options.format};
    const cujpegxl_eval::DrainedMemoryPool drained_pool{frames.count() * frames.frame_bytes()};
    std::vector<cujpegxl_eval::InputBuffer> buffers{
        cujpegxl_eval::make_input_buffers(depth + 1, frames.frame_bytes())};
    cujpegxl_eval::EncoderSink encoder{frames, buffers, options.format,
                                       static_cast<float>(options.distance.value()),
                                       static_cast<std::uint32_t>(depth)};
    cujpegxl_eval::CopySink copies{frames, buffers};
    cujpegxl_eval::FrameSink& sink{
        options.copies_only ? static_cast<cujpegxl_eval::FrameSink&>(copies) : encoder};

    const std::uint32_t frames_per_second{
        static_cast<std::uint32_t>(options.frames_per_second.value())};
    const std::uint64_t warmup_frames{static_cast<std::uint64_t>(options.warmup_seconds.value()) *
                                      frames_per_second};
    const std::uint64_t measured_frames{static_cast<std::uint64_t>(options.seconds.value()) *
                                        frames_per_second};
    std::unique_ptr<cujpegxl_eval::TegraMonitor> monitor;
    if (options.tegrastats_interval_ms) {
        monitor = std::make_unique<cujpegxl_eval::TegraMonitor>(*options.tegrastats_interval_ms);
    }

    constexpr std::chrono::milliseconds START_OF_THREADS{100};
    const cujpegxl_eval::ReleaseSchedule schedule{Clock::now() + START_OF_THREADS,
                                                  frames_per_second};
    const Clock::time_point begin{schedule.release(warmup_frames)};
    const Clock::time_point end{schedule.release(warmup_frames + measured_frames)};
    cujpegxl_eval::Replay replay{sink,
                                 schedule,
                                 {.inputs = frames.count(),
                                  .pipeline_depth = depth,
                                  .recorded_frames = warmup_frames + measured_frames}};
    replay.sleep_until(begin);
    const CpuTime cpu_before{cpu_time()};
    replay.sleep_until(end);
    const CpuTime cpu_after{cpu_time()};
    const std::vector<cujpegxl_eval::FrameRecord> records{replay.finish()};

    nlohmann::json row{
        {"codec", "cujpegxl"},
        {"width", options.format.width},
        {"height", options.format.height},
        {"distance", options.distance.value()},
        {"pipeline_depth", depth},
        {"input_buffers", buffers.size()},
        {"copies_only", options.copies_only},
        {"images", frames.count()},
        {"release_fps", frames_per_second},
        {"warmup", warmup_frames},
        {"encoder_memory_bytes", encoder.encoder_memory_bytes()},
    };
    row.update(cujpegxl_eval::frame_results(records, warmup_frames, schedule, frames.count()));
    const double encoded_frames{row.at("encoded_frames").get<double>()};
    row.update(cpu_results(cpu_before, cpu_after, encoded_frames));
    if (monitor) {
        row.update(tegra_results(monitor->stop(begin, end), begin, end, encoded_frames));
    }
    return row;
}

void print_summary(const nlohmann::json& row) {
    for (const auto& [name, value] : row.items()) {
        if (!value.is_array()) {
            std::printf("  %s: %s\n", name.c_str(), value.dump().c_str());
        }
    }
}

int run(const std::vector<std::string>& command) {
    const Options options{parse_options({command.begin() + 1, command.end()})};
    if (options.help) {
        std::printf("%s", USAGE);
        return 0;
    }
    cujpegxl::tools::check_cuda(cudaSetDevice(0), "cudaSetDevice");
    nlohmann::json metadata = cujpegxl::tools::run_metadata("real_time_bench", command);
    metadata["gpu"] = cujpegxl::tools::gpu_metadata(0);
    metadata["dataset"] = cujpegxl::tools::dataset_metadata(options.dataset, options.files);
    metadata["threads"] = cujpegxl::default_worker_threads();

    const nlohmann::json row = run_replay(options);
    print_summary(row);
    cujpegxl::tools::write_run_document(
        {{"metadata", metadata}, {"rows", nlohmann::json::array({row})}}, options.output);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run({argv, argv + argc});
    } catch (const std::exception& error) {
        std::fprintf(stderr, "real_time_bench: %s\n", error.what());
        return 1;
    }
}
