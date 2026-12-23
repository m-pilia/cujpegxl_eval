# Evaluation of cujpegxl

Tooling to evaluate [cujpegxl](https://github.com/m-pilia/cujpegxl), a GPU-accelerated JPEG XL encoder, against libjxl, gjxl, nvJPEG, nvJPEG2000 and NVENC.

The encoders, the benchmark programs and the quality metrics are those of cujpegxl's repository, built from the commit pinned in `MODULE.bazel`. This repository adds what is specific to the evaluation.

| Path | Content |
|---|---|
| `evaluation/run_configuration.py` | The settings of the experiments: data selections, codecs, rate ladders and timing |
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
bazelisk test //...
```

## License

BSD-3-Clause, see [LICENSE](LICENSE). The licenses of the evaluated codecs and of the datasets are their own.
