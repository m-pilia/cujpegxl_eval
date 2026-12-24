# Evaluation of cujpegxl

Tooling to evaluate [cujpegxl](https://github.com/m-pilia/cujpegxl), a GPU-accelerated JPEG XL encoder, against libjxl, gjxl, nvJPEG, nvJPEG2000 and NVENC.

The encoders, the benchmark programs and the quality metrics are those of cujpegxl's repository, built from the commit pinned in `MODULE.bazel`. This repository adds what is specific to the evaluation.

| Path | Content |
|---|---|
| `evaluation/run_configuration.py` | The settings of the experiments: data selections, codecs, rate ladders and timing |
| `evaluation/fetch_datasets.py` | Downloads the datasets and checks them against `evaluation/datasets.json` |
| `evaluation/prepare_inputs.py` | Writes the frames that the encoders read |
| `evaluation/run_stages.py` | Executes the runs on the GTX 1080 Ti and the RTX 5060 |
| `evaluation/write_orin_manifest.py`, `evaluation/run_orin_stages.sh` | List the runs on the Jetson, and execute them there |
| `evaluation/score_stages.py` | Scores the files that any of the machines saved |
| `evaluation/compare_machines.py` | Compares the files that the same encoders write on two machines |
| `real_time/` | The program that replays frames in real time on the Jetson |
| `patches/cujpegxl_module.patch` | Makes cujpegxl's tools usable from another Bazel module; it changes no source file |
| `patches/ablation` | The modifications of cujpegxl for the ablation |
| `tools/build_for_orin.sh` | Builds the benchmark programs for the Jetson, with cujpegxl and its ablation variants |
| `tools/workspace_status.sh` | The build stamp |

## Machines

Builds need Linux x86_64 with the development files of glibc and libstdc++, and [Bazelisk](https://github.com/bazelbuild/bazelisk); Bazel downloads the compilers and the CUDA toolkits. Each machine of the evaluation has its own configuration:

| Configuration | GPU | CUDA toolkit |
|---|---|---|
| `gtx1080ti` | GeForce GTX 1080 Ti | 12.9.2 |
| `rtx5060` | GeForce RTX 5060 Laptop | 13.2.1 |
| `jetson_jp62` | Jetson Orin Nano, JetPack 6.2 (cross-built) | 12.6.3 |

## Build and run

```sh
bazelisk build --config=gtx1080ti --config=stamp -c opt \
    @cujpegxl//tools/golden:encode_to_file \
    @cujpegxl//tools/benchmark:encode_bench \
    @cujpegxl//tools/benchmark:rgb_bench \
    @cujpegxl//tools/quality_benchmark:quality_benchmark
```

The binaries are in `bazel-bin/external/cujpegxl+/tools`. Builds for the Jetson and for x86_64 overwrite each other's binaries there, so copy them out before building for the other. On x86_64, copy a program with its `.runfiles` directory next to it: the copy could otherwise load the nvJPEG library of a CUDA toolkit installed on the system.

cujpegxl's tools find neither their data nor each other's binaries when they are built from here, so both are passed explicitly. With a checkout of cujpegxl at the pinned commit in `$CUJPEGXL`, made with Git LFS, which holds its images:

```sh
# Check that the encoder writes the same files as when $MANIFEST was captured, with
# the same command and "capture", on the same GPU.
bazelisk run --config=gtx1080ti --config=stamp -c opt @cujpegxl//tools/golden:golden_hash -- \
    verify --manifest $MANIFEST --data-dir $CUJPEGXL/data \
    --encoder $PWD/bazel-bin/external/cujpegxl+/tools/golden/encode_to_file

# Compare the quality and the size of cujpegxl, libjxl and nvJPEG.
bazelisk run --config=gtx1080ti --config=stamp -c opt \
    @cujpegxl//tools/quality_benchmark:quality_benchmark -- \
    --distances 1.0 --qualities 80 --data-dir $CUJPEGXL/data --output $PWD/quality.json
```

`encode_bench`, `rgb_bench`, `golden_hash` and `quality_benchmark` document their options with `--help`.

## Datasets

The datasets belong to third parties and are not part of this repository, which only holds the address, size and sha256 sum of every file. Check that their terms allow your use before you download them.

| Dataset | Used | Terms | Reference |
|---|---|---|---|
| [CLIC 2025](https://archive.compression.cc/2025/tasks/) image test set | all 30 images | [Unsplash license](https://unsplash.com/license), according to the organizers | The Challenge on Learned Image Compression, 2025; the organizers ask for no particular citation |
| [JPEG AI](https://gitlab.com/wg1/jpeg-ai/jpeg-ai-reference-software) test set, from `data/test` of the reference software at commit `4ca364871e34` | 47 of 50 images, without 00032, 00038 and 00040, which are too large for one of the encoders | None stated for the images, so do not redistribute them | JPEG AI reference software, Rec. ITU-T T.840.1 \| ISO/IEC 6048-1; no particular citation is asked for |
| [UVG](https://ultravideo.fi/dataset.html), 3840x2160, 8-bit 4:2:0 | the first 120 frames of all 16 sequences | [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/): attribution, no commercial use. The sequences are the property of Digiturk | Requested by the authors: A. Mercat, M. Viitanen, and J. Vanne, "UVG dataset: 50/120fps 4K sequences for video codec analysis and development", in Proc. ACM Multimedia Syst. Conf., Istanbul, Turkey, June 2020 |

```sh
python3 evaluation/fetch_datasets.py --root $DATASETS
```

This needs Python 3.11 or later with its `bz2` and `lzma` modules, but neither Bazel nor any other package. It downloads 54 GB, of which the UVG archives are nearly all, and keeps 24 GB. The archives are downloaded one at a time and deleted once their frames are taken out, so 30 GB of free space are enough.

Every file is checked, also when it is already there. If the program is interrupted, or a server refuses further requests for a while, run it again: it continues where it stopped. A second run downloads nothing if everything is correct. `--datasets` selects some of the datasets. `--source DIR` takes the files from a directory that already holds them as distributed, archives not unpacked, and checks them in the same way.

The checksums of JPEG AI are those that its repository publishes. The sources of CLIC and UVG publish none, so theirs are those of the files as downloaded in December 2026.

The UVG files do not state whether their samples have the limited or the full range. The program measures the share of luma samples outside the limited range and records it, with the range that follows from it, in `uvg/range.json`. It allows one code more on each side, because some sequences have their white clipped at 236, one above the limit.

## Inputs of the experiments

```sh
bazelisk run --config=gtx1080ti --config=stamp -c opt //evaluation:prepare_inputs -- \
    --datasets-root $DATASETS --out-dir $INPUTS
```

This converts the datasets with cujpegxl's `corpus_prep` to the raw frames that the benchmark programs read, one directory per input, 34 GB in total. `--inputs` selects some of them; `--help` lists them all. The `manifest.json` of an input lists its files in the order in which they are used, with their sizes, colour description and sha256 sums. The conversion rounds floating-point results, so use the Python packages that Bazel provides: with other versions of NumPy a few samples can differ.

## Runs on the Jetson

The Jetson needs neither Bazel nor Python, only what JetPack installs. On another machine, build the benchmark programs, with cujpegxl and with its [ablation variants](#ablation-variants), and list the runs:

```sh
tools/build_for_orin.sh $BUILDS production A2 A3 A4 A5 A6 A6b A7 A9 A14a A14b
python3 evaluation/write_orin_manifest.py --inputs $INPUTS --out-dir $MANIFEST
```

This groups the runs into stages, which `--help` lists, and gives each run its command line. The timed runs of `round_1` to `round_5` are in a shuffled order that is always the same. Of the inputs, only the `manifest.json` files are needed here.

Copy to the Jetson: the manifest; the inputs `clic` and `jpeg_ai`, and `uvg_f`, `uvg_r` and `noise` in both resolutions; `evaluation/run_orin_stages.sh` and `evaluation/orin_conditions.sh`, into one directory; and `$BUILDS`. Then run the stages there, detached from the terminal:

```sh
setsid ./run_orin_stages.sh $MANIFEST $BUILDS $INPUTS $RESULTS round_1 < /dev/null >> round_1.log 2>&1 &
```

Every complete run has a directory `$RESULTS/<stage>/<run>` with its run document, the output of the program and, depending on the stage, its bitstreams, or the measurement conditions and the log of `tegrastats`. After an interruption, start the same command again: it continues with the first run that is not complete. The log then shows which run was cut. The results of one directory all come from the same manifest and the same programs, and every program must have the stamp of the build that its directory names; otherwise the program stops with an error. When the disk is nearly full, it stops with status 3; copy the bitstreams elsewhere, delete them but not their directories, and start it again.

Timed runs need the 15 W power mode, locked clocks (`jetson_clocks`), and a machine that does nothing else. Before and after every timed run, the program checks the power mode, the CPU and GPU clocks, the counters of clock changes and of over-current events, and that the CPU and the GPU are idle. It stops with an error if they are not as `evaluation/run_configuration.py` says, and keeps the run in question in `$RESULTS/rejected`. It never changes a setting. It does not notice another program that starts and ends during a run; the logs of `tegrastats` show the load of every core and of the GPU.

Copying files or logging in during a timed run disturbs it. To copy the results of each round as soon as it ends, start the rounds one by one. `flock $RESULTS/.lock true` waits for the end without using the CPU.

### Replay in real time

Three stages replay frames for 10 minutes per run, after a warm-up of 10 s at the same pace:

| Stage | Frames | Frames per second |
|---|---|---|
| `real_time_2160p_30fps` | 3840x2160 | 30 |
| `real_time_1080p_60fps` | 1920x1080 | 60 |
| `real_time_1080p_120fps` | 1920x1080 | 120 |

`real_time_bench` holds the frames in pinned host memory and releases one per frame period, on a schedule that never moves. If one of its input buffers on the GPU is free at that moment, it copies the frame there and encodes it; otherwise the frame is dropped. There is one input buffer more than the pipeline depth, and a buffer is free again when the encoder signals that it has read it.

The runs of a stage come in this order:

1. The video at distance 1.0 with the pipeline depths 1, 2 and 3. The smallest depth that drops no frame here, or 3 if all of them do, is used in step 2. The driver chooses it for each stage and writes it to the log.
2. The video at distances 0.5 and 3.0, and uniform noise at distance 0.5. At 120 frames per second, the video at distance 1.0 comes before them, two more times: a frame takes nearly as long as the frame period there, so the number of late frames differs between equal runs.
3. The video, only copied to the GPU while the encoder is idle: the power, CPU time and GPU use of the replay itself.

They obey the same rules as the timed runs. The run document has one row, which leaves out the warm-up:

| Values | Meaning |
|---|---|
| `released_frames`, `encoded_frames`, `dropped_frames` | Every released frame is either encoded or dropped |
| `latency_*` | From the scheduled release of a frame to its complete bitstream in host memory, with the copy to the GPU and any wait; of the encoded frames |
| `late_frames` | Encoded frames with a latency of more than one frame period |
| `completion_interval_stddev_us` | Standard deviation of the time between two completed frames in a row; a dropped frame between them makes it longer |
| `release_lag_*` | From the scheduled release to the moment when the program looked for a free buffer: the error of the timer. It is part of the latency |
| `cpu_us_per_frame`, `cpu_threads` | CPU time of the process per encoded frame, and of each thread in user and system mode. `encoder` are the encoder's threads, `pacer`, `submitter`, `receiver` and `tegra_monitor` those of the replay |
| `gpu_busy_share` | Share of the time in which the GPU was busy, from the cycle counters of its power management unit |
| `mean_power_mw`, `energy_mj_per_frame` | Mean of the samples of `tegrastats`, which takes one about every 105 ms at its setting of 100 ms, and the energy per encoded frame that follows from it, for the whole module (`VDD_IN`) and for its CPU and GPU (`VDD_CPU_GPU_CV`). Both include the replay itself and the idle machine. To leave these out, subtract the mean power of the run that only copies, not its energy per frame: the two runs may differ in the number of encoded frames |
| `encoder_memory_bytes` | Memory that the encoder uses at the end of the run, on the CPU and on the GPU, which share it, with a few MB of `tegrastats` |
| `frames` | Latency, size and release lag of every frame |
| `tegrastats` | Every line of `tegrastats` in the measured time, with the GPU's counters |

## Ablation variants

cujpegxl simplifies several computations of libjxl to run fast on a GPU. To measure what each simplification costs in compression, every patch in `patches/ablation` replaces one of them in the pinned commit by its exact counterpart, and changes nothing else. Later stages see the changed values, but none is tuned to them. The replacements are not optimized, so the speed of a variant says nothing about the speed that such an encoder could have.

| Variant | Simplification in cujpegxl | Replacement |
|---|---|---|
| `A2` | The transform size is chosen by a simplified cost of the luma channel | libjxl's cost of all three channels, for the same candidates: DCT8, DCT16 and DCT32 at multiples of their size |
| `A3` | The erosion of the masking field stops at the borders of 32x32 tiles | Erosion over the whole plane |
| `A4` | Adaptive quantization in half precision, with approximate divisions and roots | Single precision, with exact divisions and roots |
| `A5` | Conversion to XYB with the GPU's approximate logarithm and exponential | The `powf` and `cbrtf` of the CUDA math library |
| `A6` | DCTs on the tensor cores, and coefficients in half precision | DCTs and coefficients in single precision |
| `A6b` | The X and B planes and their sharpening filter in half precision | Single precision |
| `A7` | The median of the quantization field and its median absolute deviation come from a histogram | Exact values, from sorting |
| `A9` | The chroma-from-luma factors are a least-squares fit | libjxl's iterative fit to a cost that accounts for the quantization |
| `A14a` | The entropy-coding contexts are clustered by a k-means iteration into at most 32 clusters | libjxl's clustering at its default effort, into at most 128 clusters |
| `A14b` | That iteration stops after 4 steps | It stops when no context changes its cluster, after at most 256 steps. An encode that gets there prints a message, which `run_orin_stages.sh` keeps in the run's `program.log` |

The variants replace what runs on the Jetson. On a GTX 1080 Ti, cujpegxl already uses single precision, so `A4` and `A6b` change nothing there, and `A6` needs more shared memory than the GPU has.

`tools/build_for_orin.sh BUILDS BUILD...` builds the given variants, or the unmodified encoder as `production`. Each build starts from a new clone of the pinned commit in `~/.cache/cujpegxl_eval`, which is deleted afterwards, and applies the module patch and the patch of the variant. The programs reach `BUILDS/BUILD` only if Bazel built them from that clone and if their [stamp](#build-stamp) names the commit and the variant. The patches change only the encoder: cujpegxl's own tests and its other tools do not build with all of them.

## Runs on the GTX 1080 Ti and the RTX 5060

`run_stages.py` runs the experiments of the machine that it is started on. It needs Python 3.12 or later without any package, `ldd`, `setpriv`, `nvidia-smi`, and the programs built as above, in `$TOOLS`: `bazel-bin/external/cujpegxl+/tools`, or a copy with the `.runfiles` directories. The stages depend on the machine; `evaluation/experiment_stages.py` explains them:

| Machine | Stages |
|---|---|
| GTX 1080 Ti | `uvg_f`, `round_1` to `round_5`, and `libjxl_e1` to `libjxl_e7` if the comparison below asks for them |
| RTX 5060 | `clic`, `jpeg_ai`, `clic_rgb`, `uvg_f`, `uvg_v`, `round_1` to `round_5` |

```sh
setsid python3 evaluation/run_stages.py --inputs $INPUTS --datasets-root $DATASETS \
    --tools $TOOLS --results $RESULTS round_1 round_2 < /dev/null >> run.log 2>&1 &
```

As on the Jetson, a complete result is a directory in `$RESULTS/<stage>`, and after an interruption the same command continues with the first one that is missing. Failed runs are kept in `$RESULTS/rejected` with the reason. The results of one directory all come from the same programs, inputs and settings, and from one machine in the same state; the program compares them with what is already there, and refuses to start if they differ. It also refuses programs without the build stamp of this repository, and programs that would load another nvJPEG than their own. If the disk is nearly full, it stops with status 3.

To stop it, end its process group, whose number is in the first line of the log: `kill -- -NUMBER`. A benchmark program that is still running after its driver was killed keeps `$RESULTS` locked until it ends, because it would disturb the next run.

`uvg_v` handles one encoder and sequence at a time: it encodes the sequence at all rate settings, scores the files, and deletes them. The other stages keep their files.

### Heap of libjxl and gjxl

libjxl and gjxl allocate working memory anew for every image. By default, glibc returns most of it to the system in between, and the page faults of getting it back make up as much as half of the encode time at low efforts. All machines therefore time both encoders twice:

| In the name of the run | Heap | Distances |
|---|---|---|
| `heap=kept` | glibc keeps all memory, through the environment variable `GLIBC_TUNABLES` | those of the other encoders |
| `heap=default` | glibc's default | 1.0 |

Both kinds are in the same shuffled rounds. `metadata.environment` of every run document has the variables that the drivers set for the program; it is empty for all other runs. The drivers remove such settings from their own environment first. The setting does not change the files.

### Repeated runs of NVENC

The clocks of the RTX 5060 are not locked and keep changing while NVENC runs, so its times differ more between runs than those of the other encoders. Each NVENC configuration is therefore run `NVENC_ROUNDS` times (`evaluation/run_configuration.py`) instead of `ROUNDS` times, equally often in every round and in the same shuffled order as all other runs. The names of its second and further runs in a round end in `_run=2`, `_run=3` and so on. The number is the same for all codecs, presets, modes, rate settings and resolutions of NVENC, and does not depend on the results.

### Timed runs

Use the machine for nothing else during the rounds; `run_stages.py` and `score_stages.py` start no other stages there until a round ends. The clocks are not locked. Next to every timed run, `nvidia-smi` logs once per second the clocks (also that of the video encoder), the temperature, the power and the reasons for reduced clocks. Next to libjxl on the RTX 5060, it logs only the temperature and the reasons: reading the clocks and the power of this laptop's GPU slows libjxl down. A run with reduced clocks is valid; its log shows them. A run is rejected, and repeated up to two times, if

- another program uses the CPU or the GPU after it;
- the log of `nvidia-smi` has a gap of more than 3 s, ends early or does not have the columns of such a run;
- `nvidia-smi` fails, or the kernel, the driver, the power limit or the CPU frequency settings change;
- the clock that measures the encodes ran more than 0.1% faster or slower than the hardware clock. The kernel adjusts its rate to follow a time server. Two services that set the time against each other, which can happen under WSL2, distort it by several percent.

Before the first run, the program waits up to 15 minutes until the machine is idle. The kernel, the driver, the power limit and the CPU frequency settings must be the same in all timed runs.

The program does not notice everything. It does not notice another program that starts and ends during a run, and while an encoder uses the GPU, `nvidia-smi` cannot tell its load from that of another program, such as the desktop on the same GPU. WSL2 shows neither the programs of Windows nor the clock of the CPU. `nvidia-smi` leaves out some values there, which are then marked in the log, and it reports impossible clocks and power, and a power cap, while the GPU is idle: use only the samples in which the GPU is used.

## Scores and comparison between the machines

`score_stages.py` scores the files of a complete stage with cujpegxl's `quality_benchmark`, which must be built from the same commit of cujpegxl as the encoders. The files can come from another machine: copy the stage with its bitstreams, and name the machine.

```sh
python3 evaluation/score_stages.py --machine jetson_jp62 --results $JETSON_RESULTS --scores $JETSON_SCORES \
    --inputs $INPUTS --datasets-root $DATASETS --tools $TOOLS clic jpeg_ai uvg_f comparison
```

The compression of libjxl on the GTX 1080 Ti, and of libjxl and gjxl on the Jetson, is taken from the files of the RTX 5060. `compare_machines.py` checks that these encoders write practically the same files on both machines. It lists the stages in which a machine must encode the files itself because they differ too much:

```sh
python3 evaluation/compare_machines.py --machine jetson_jp62 --inputs $INPUTS \
    --results $JETSON_RESULTS --scores $JETSON_SCORES \
    --rtx5060-results $RTX5060_RESULTS --rtx5060-scores $RTX5060_SCORES --output jetson.json
```

It needs all rounds of the machine, `uvg_f` of the RTX 5060 and, for the Jetson, the scored stages `comparison`, `clic` and `jpeg_ai` of the Jetson and `uvg_f`, `clic` and `jpeg_ai` of the RTX 5060.

## Build stamp

With `--config=stamp`, which also implies `-c opt`, every run document records in `metadata.build.stamp`:

| Key | Value |
|---|---|
| `STABLE_CUJPEGXL_COMMIT` | The pinned commit of cujpegxl |
| `STABLE_CUJPEGXL_VARIANT` | The environment variable `CUJPEGXL_VARIANT` of the build, if set: the name of a modification of that commit |
| `STABLE_CUJPEGXL_EVAL_COMMIT` | The commit of this repository, ending in `-dirty` if the files differ from it, or `none` before the first commit |
| `STABLE_CUJPEGXL_EVAL_TREE` | The git tree of this repository's files as they were built |

The stamp names the pinned commit even if `--override_module` replaces it, so an override must be a checkout of that commit, with `CUJPEGXL_VARIANT` set if it is modified. `tools/build_for_orin.sh` takes care of both.

## Changing the pinned commit

Set `CUJPEGXL_COMMIT` in `MODULE.bazel`. Bazel ignores the toolchain setup of a dependency, so `MODULE.bazel` and `.bazelrc` repeat cujpegxl's: carry over any change to it between the two commits, and to the dependencies in `patches/cujpegxl_module.patch`. The patches in `patches/ablation` must still apply to the new commit and replace all of what they are meant to.

## Tests

```sh
bazelisk test --config=gtx1080ti //...
```

The tests need no network connection. Those tagged `gpu` need the GPU of the configuration; `--test_tag_filters=-gpu` leaves them out.

## License

BSD-3-Clause, see [LICENSE](LICENSE). The licenses of the evaluated codecs and of the datasets are their own.
