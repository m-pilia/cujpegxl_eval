# Evaluation of cujpegxl

Tooling for the evaluation of [cujpegxl](https://github.com/m-pilia/cujpegxl), a GPU-accelerated JPEG XL encoder, against libjxl, gjxl, nvJPEG, nvJPEG2000 and NVENC. It measures compression, speed and real-time operation.

| Path | Content |
|---|---|
| `evaluation/` | Datasets, inputs, runs, scores and comparison; the settings are in `run_configuration.py` |
| `analysis/` | Tables and figures from the results of all machines |
| `real_time/` | Real-time replay for the Jetson |
| `patches/` | Changes to cujpegxl for the build and the [ablation](doc/ablation.md) |
| `tools/` | Jetson build and build stamp |

## Machines

| Configuration | Machine | CUDA |
|---|---|---|
| `gtx1080ti` | GeForce GTX 1080 Ti | 12.9.2 |
| `rtx5060` | GeForce RTX 5060 Laptop, WSL2 | 13.2.1 |
| `jetson_jp62` | Jetson Orin Nano, JetPack 6.2 | 12.6.3 |

Builds need Linux x86_64, [Bazelisk](https://github.com/bazelbuild/bazelisk) and the development files of glibc and libstdc++. The scripts need Python 3.12 or later, without packages.

## Workflow

`$DATASETS`, `$INPUTS`, `$RESULTS` and `$SCORES` are directories of your choice. Use separate results and scores for each machine. All programs except the shell scripts have `--help`.

### 1. Build

cujpegxl is built from the commit and the `remote` in `MODULE.bazel`; the remote must have that commit.

```sh
bazelisk build --config=gtx1080ti --config=stamp \
    @cujpegxl//tools/benchmark:encode_bench \
    @cujpegxl//tools/benchmark:rgb_bench \
    @cujpegxl//tools/quality_benchmark:quality_benchmark
TOOLS=$(realpath bazel-bin)/external/cujpegxl+/tools
```

Use `--config=rtx5060` on the RTX 5060. A build for the Jetson replaces these programs: build them again after it.

### 2. Prepare the inputs

Check the [terms of the datasets](doc/datasets.md) first. The download is 54 GB; the datasets take 24 GB and the inputs 34 GB.

```sh
python3 evaluation/fetch_datasets.py --root $DATASETS
bazelisk run --config=gtx1080ti --config=stamp //evaluation:prepare_inputs -- \
    --datasets-root $DATASETS --out-dir $INPUTS
```

### 3. Run

- [GTX 1080 Ti and RTX 5060](doc/gtx1080ti_rtx5060.md)
- [Jetson](doc/jetson.md)

Speed measurements need a machine that does nothing else. The RTX 5060 and the Jetson also need clocks that you lock by hand.

### 4. Score

Copy the results of all machines to one x86_64 machine, and score the saved files:

```sh
score() { python3 evaluation/score_stages.py --inputs $INPUTS --datasets-root $DATASETS --tools $TOOLS "$@"; }
score --machine rtx5060 --results $RTX5060_RESULTS --scores $RTX5060_SCORES clic jpeg_ai clic_rgb uvg_f
score --machine gtx1080ti --results $GTX1080TI_RESULTS --scores $GTX1080TI_SCORES uvg_f
score --machine jetson_jp62 --results $JETSON_RESULTS --scores $JETSON_SCORES \
    clic jpeg_ai uvg_f comparison ablation_{A2,A3,A4,A5,A6,A6b,A7,A9,A14a,A14b}
```

### 5. Compare the machines

The compression of libjxl, and on the Jetson also of gjxl, is taken from the files of the RTX 5060. Check that the other machines write practically the same files:

```sh
python3 evaluation/compare_machines.py --machine gtx1080ti --inputs $INPUTS \
    --results $GTX1080TI_RESULTS --rtx5060-results $RTX5060_RESULTS --output gtx1080ti.json
python3 evaluation/compare_machines.py --machine jetson_jp62 --inputs $INPUTS \
    --results $JETSON_RESULTS --scores $JETSON_SCORES \
    --rtx5060-results $RTX5060_RESULTS --rtx5060-scores $RTX5060_SCORES --output jetson.json
```

If this lists stages, run and score them on that machine.

### 6. Write the tables and figures

```sh
bazelisk run --config=gtx1080ti //analysis:analyze_results -- \
    --inputs $INPUTS --datasets-root $DATASETS --gtx1080ti $GTX1080TI_RESULTS $GTX1080TI_SCORES \
    --rtx5060 $RTX5060_RESULTS $RTX5060_SCORES --jetson-jp62 $JETSON_RESULTS $JETSON_SCORES \
    --output $OUTPUT
```

See [what is written](doc/analysis.md).

## Tests

```sh
bazelisk test --config=gtx1080ti //...

# Without a GPU
bazelisk test --config=gtx1080ti //... --test_tag_filters=-gpu
```

## License

BSD-3-Clause, see [LICENSE](LICENSE). The evaluated codecs and the datasets have their own licenses.
