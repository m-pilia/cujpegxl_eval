# Runs on the Jetson

On an x86_64 machine, build the programs and list the runs:

```sh
tools/build_for_orin.sh $BUILDS production A2 A3 A4 A5 A6 A6b A7 A9 A14a A14b
python3 evaluation/write_orin_manifest.py --inputs $INPUTS --out-dir $MANIFEST
```

Copy to the Jetson:

- `$BUILDS` and `$MANIFEST`;
- `clic`, `jpeg_ai`, `uvg_f_*`, `uvg_r_*` and `noise_*` from `$INPUTS`;
- `run_orin_stages.sh` and `orin_conditions.sh` from `evaluation/`, into one directory.

The Jetson needs only JetPack. Select the 15 W power mode with `nvpmodel`, lock the clocks with `sudo jetson_clocks`, and close all other programs. Then start the stages:

```sh
setsid ./run_orin_stages.sh $MANIFEST $BUILDS $INPUTS $RESULTS \
    clic jpeg_ai uvg_f comparison round_{1..5} \
    real_time_{2160p_30fps,2160p_60fps,1080p_60fps,1080p_120fps} \
    ablation_{A2,A3,A4,A5,A6,A6b,A7,A9,A14a,A14b} \
    < /dev/null >> run.log 2>&1 &
```

After an interruption, the same command continues.

Do not log in or copy files during the stages `round_*` and `real_time_*`: it disturbs the measurement. The script detects other programs only before and after a run; `tegrastats.log` shows the load during it.

See also the [format of the real-time results](real_time_results.md).
