# Evaluation of cujpegxl

Tooling to evaluate [cujpegxl](https://github.com/m-pilia/cujpegxl), a GPU-accelerated JPEG XL encoder, against libjxl, gjxl, nvJPEG, nvJPEG2000 and NVENC.

The encoders, the benchmark programs and the quality metrics are those of cujpegxl's repository, built from the commit pinned in `MODULE.bazel`. This repository adds what is specific to the evaluation.

| Path | Content |
|---|---|
| `evaluation/run_configuration.py` | The settings of the experiments: data selections, codecs, rate ladders and timing |
| `evaluation/fetch_datasets.py` | Downloads the datasets and checks them against `evaluation/datasets.json` |
| `evaluation/prepare_inputs.py` | Writes the frames that the encoders read |
| `evaluation/write_orin_manifest.py`, `evaluation/run_orin_stages.sh` | List the runs on the Jetson, and execute them there |
| `patches/cujpegxl_module.patch` | Makes cujpegxl's tools usable from another Bazel module; it changes no source file |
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

The UVG files do not state whether their samples have the limited or the full range. The program measures the share of luma samples outside the limited range and records it, with the range that follows from it, in `uvg/range.json`.

## Inputs of the experiments

```sh
bazelisk run --config=gtx1080ti --config=stamp -c opt //evaluation:prepare_inputs -- \
    --datasets-root $DATASETS --out-dir $INPUTS
```

This converts the datasets with cujpegxl's `corpus_prep` to the raw frames that the benchmark programs read, one directory per input, 34 GB in total. `--inputs` selects some of them; `--help` lists them all. The `manifest.json` of an input lists its files in the order in which they are used, with their sizes, colour description and sha256 sums. The conversion rounds floating-point results, so use the Python packages that Bazel provides: with other versions of NumPy a few samples can differ.

## Runs on the Jetson

The Jetson needs neither Bazel nor Python, only what JetPack installs. On another machine, build the two benchmark programs and list the runs:

```sh
bazelisk build --config=jetson_jp62 --config=stamp -c opt \
    @cujpegxl//tools/benchmark:encode_bench @cujpegxl//tools/benchmark:rgb_bench
python3 evaluation/write_orin_manifest.py --inputs $INPUTS --out-dir $MANIFEST
```

This groups the runs into stages, which `--help` lists, and gives each run its command line. The timed runs of `round_1` to `round_5` are in a shuffled order that is always the same. Of the inputs, only the `manifest.json` files are needed here.

Copy to the Jetson: the manifest; the inputs `clic`, `jpeg_ai`, `uvg_f_2160p` and `uvg_f_1080p`; `evaluation/run_orin_stages.sh` and `evaluation/orin_conditions.sh`, into one directory; and the two programs, into `$BUILDS/production`. An ablation variant has its own build of the programs in `$BUILDS/<variant>`, made with `CUJPEGXL_VARIANT=<variant>` in the environment (see [Build stamp](#build-stamp)). Then run the stages there, detached from the terminal:

```sh
setsid ./run_orin_stages.sh $MANIFEST $BUILDS $INPUTS $RESULTS round_1 < /dev/null >> round_1.log 2>&1 &
```

Every complete run has a directory `$RESULTS/<stage>/<run>` with its run document and, depending on the stage, its bitstreams, or the measurement conditions and the log of `tegrastats`. After an interruption, start the same command again: it continues with the first run that is not complete. The log then shows which run was cut. The results of one directory all come from the same manifest and the same programs, and every program must have the stamp of the build that its directory names; otherwise the program stops with an error. When the disk is nearly full, it stops with status 3; copy the bitstreams elsewhere, delete them but not their directories, and start it again.

Timed runs need the 15 W power mode, locked clocks (`jetson_clocks`), and a machine that does nothing else. Before and after every timed run, the program checks the power mode, the CPU and GPU clocks, the counters of clock changes and of over-current events, and that the CPU and the GPU are idle. It stops with an error if they are not as `evaluation/run_configuration.py` says, and keeps the run in question in `$RESULTS/rejected`. It never changes a setting. It does not notice another program that starts and ends during a run; the logs of `tegrastats` show the load of every core and of the GPU.

Copying files or logging in during a timed run disturbs it. To copy the results of each round as soon as it ends, start the rounds one by one. `flock $RESULTS/.lock true` waits for the end without using the CPU.

## Build stamp

With `--config=stamp`, every run document records in `metadata.build.stamp`:

| Key | Value |
|---|---|
| `STABLE_CUJPEGXL_COMMIT` | The pinned commit of cujpegxl |
| `STABLE_CUJPEGXL_VARIANT` | The environment variable `CUJPEGXL_VARIANT` of the build, if set: the name of a modification of that commit |
| `STABLE_CUJPEGXL_EVAL_COMMIT` | The commit of this repository, ending in `-dirty` if the files differ from it, or `none` before the first commit |
| `STABLE_CUJPEGXL_EVAL_TREE` | The git tree of this repository's files as they were built |

The stamp names the pinned commit even if `--override_module` replaces it, so an override must be a checkout of that commit, with `CUJPEGXL_VARIANT` set if it is modified.

## Changing the pinned commit

Set `CUJPEGXL_COMMIT` in `MODULE.bazel`. Bazel ignores the toolchain setup of a dependency, so `MODULE.bazel` and `.bazelrc` repeat cujpegxl's: carry over any change to it between the two commits, and to the dependencies in `patches/cujpegxl_module.patch`.

## Tests

```sh
bazelisk test --config=gtx1080ti //...
```

The tests need neither a GPU nor a network connection.

## License

BSD-3-Clause, see [LICENSE](LICENSE). The licenses of the evaluated codecs and of the datasets are their own.
