// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <vector>

#include <nlohmann/json.hpp>

#include "real_time/release_schedule.h"
#include "real_time/replay.h"

namespace cujpegxl_eval {

// The fields of a run document row for the frames that were released from the frame
// `first_measured` on, the last ones of `records`. A frame is late if its latency
// exceeds the frame period. "frames" has the raw values of every frame, numbered from
// the first measured one, whose latency and size are null if it was dropped. Throws
// std::runtime_error if no frame was encoded.
nlohmann::json frame_results(const std::vector<FrameRecord>& records, std::size_t first_measured,
                             const ReleaseSchedule& schedule, std::size_t inputs);

}  // namespace cujpegxl_eval
