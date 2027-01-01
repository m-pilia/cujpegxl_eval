# Tables and figures

`//analysis:analyze_results` (command in the [README](../README.md#6-write-the-tables-and-figures)) reads the results and scores of all machines. All paths must be absolute. Missing runs, and runs of several commits of cujpegxl or several computers per machine, are errors. `--experiments` limits it to some of `still_images`, `videos`, `speed`, `real_time` and `ablation`; the results of the others may be missing.

It writes to `$OUTPUT`:

| Path | Content |
|---|---|
| `results.json` | Every number of the tables and figures, and the values of the single images and sequences |
| `tables/bd_rate_*.tex` | BD-rates against cujpegxl in percent, by input, positive if a codec needs more bits; `spread` has the distribution over the images or sequences |
| `tables/ablation.tex` | BD-rates of the [variants](ablation.md) |
| `tables/speed_*.tex`, `timed_settings_*.tex` | Single-frame speed by machine; time, file size and quality at each setting. A speedup above 1 means that cujpegxl is faster |
| `tables/gpu_codecs.tex` | Speed of the GPU codecs on the RTX 5060 next to their BD-rates on video |
| `tables/pipelining.tex` | Period, latency and CPU time of cujpegxl by pipeline depth |
| `tables/cpu_clusters_*.tex` | Times by CPU cluster, only if a setting did not use the same one in all rounds |
| `tables/file_differences.tex` | Differences between the files of the machines |
| `tables/real_time_*.tex` | Replays by target; `real_time_targets.tex` has the range of the repeated runs |
| `tables/condensed_*.tex` | Selected rows and columns of the tables above: `still_images`, `videos`, `speed` (all machines, 2160p), `real_time` (all targets) and `ablation` |
| `tables/conditions.tex` | Clocks and temperatures while the GPU was in use, and the numbers of runs with reduced clocks and of rejected, repeated runs. Values that nvidia-smi could not read are left out |
| `figures/*.eps` | Rate-distortion curves, time against distance, speed against BD-rate by machine, real-time latency |

- A machine without its own files of an encoder has the BD-rates of the RTX 5060's files; `file_differences` in `results.json` names those that were encoded again on the machine (`stages`).
- An effort without a BD-rate is missing in the figure of speed against BD-rate; its table has `--`.
- Codecs without a distance are timed, and shown in the figures, at the setting whose quality is similar to that of cujpegxl at the distance. For NVENC in inter mode it is only roughly similar, as the settings were chosen in intra mode.
- In `timed_settings_*.tex`, the quality of nvJPEG, nvJPEG2000 and NVENC is that of the video sequences on the RTX 5060; the file sizes are those of the timed encodes.
- In `condensed_speed.tex`, the BD-rates of libjxl and gjxl are those on the timed frames for the Orin; an asterisk marks those on the video sequences. nvJPEG is the one with optimized Huffman tables. A speedup is a geometric mean over frames and settings, and thus not the ratio of the mean times.
- `condensed_real_time.tex` has the runs with the chosen pipeline depth and with smaller ones, and ranges for repeated runs. Its CPU use (`cpu_share` in `results.json`) is the CPU time of the process, divided by the duration of the run and the number of CPU cores: 100% means that all six cores are fully used. Its GPU use is the share of the time in which the GPU was busy. Its memory is that of the encoder on CPU and GPU at the end of the run, plus a few MB of `tegrastats`, without the input and output buffers of the replay.
- `condensed_speed.tex` is only written if the experiments include both `videos` and `speed`.
- Latencies in real time are those of the encoded frames, without the dropped ones.
- The confidence intervals of the BD-rates are t intervals over the images or sequences. They are computed on the logarithms of the rate ratios and then converted to percent.
- In `bd_rate_*.tex`, except `spread`, `†` after a codec means that one encoder compresses better, without naming a metric: the BD-rates of SSIMULACRA2, MS-SSIM, PSNR and PSNR-Y over the whole range have the same sign, and none of their confidence intervals contains zero. The sign tells which one: cujpegxl if it is positive. `better_encoder` in `results.json` names it for every codec, or is `null` if no such claim is possible.
- The p-values are of the Wilcoxon signed-rank test, with Holm's correction over all tests of an experiment.
- In `results.json`, an interval is a list of the value, the lower and the upper bound.

The tables need the LaTeX packages `booktabs` and `textcomp`. Brackets have 95% confidence intervals; a number in parentheses is the count of images or sequences with a BD-rate, where some have none.

`settings_with_different_file_sizes` in `results.json` lists the settings whose files differ between rounds, heaps or pipeline depths. It should be empty.
