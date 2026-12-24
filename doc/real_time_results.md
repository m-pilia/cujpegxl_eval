# Real-time results

The stages `real_time_*` release one frame per frame period, for 10 minutes after a warm-up. A frame is dropped if no input buffer is free at its release. `run.json` has one row, without the warm-up:

| Field | Meaning |
|---|---|
| `pipeline_depth` | The depth used, also for runs named `pipeline-depth=chosen` |
| `latency_*` | From the scheduled release of a frame to its complete bitstream in host memory. Dropped frames do not count |
| `late_frames` | Frames with a latency above one frame period |
| `completion_interval_stddev_us` | Standard deviation of the time between completed frames; dropped frames increase it |
| `release_lag_*` | Delay of the release by the timer. It is part of the latency |
| `cpu_us_per_frame` | CPU time of the whole process per encoded frame |
| `cpu_threads` | CPU time per thread. `encoder` is cujpegxl; `pacer`, `submitter`, `receiver` and `tegra_monitor` are the replay |
| `gpu_busy_share` | Share of the time in which the GPU was busy |
| `mean_power_mw`, `energy_mj_per_frame` | Of the whole module (`VDD_IN`), and of its CPU and GPU (`VDD_CPU_GPU_CV`) |
| `encoder_memory_bytes` | Memory of the encoder on CPU and GPU, plus a few MB of `tegrastats` |

Power and energy include the idle machine and the replay itself. The run `copies-only`, which copies the frames to the GPU without encoding them, measures that part. Subtract its mean power, not its energy per frame: the number of frames can differ between the runs.
