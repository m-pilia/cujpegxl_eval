#!/usr/bin/env bash
# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

# Runs stages of the manifest of write_orin_manifest.py on the Orin, one run after the other.
#
# Usage: run_orin_stages.sh MANIFEST BUILDS INPUTS RESULTS STAGE...
#
#   MANIFEST  directory written by write_orin_manifest.py
#   BUILDS    directory with one directory per build, "production" or the name of an ablation
#             variant, that holds the programs encode_bench, rgb_bench and real_time_bench
#   INPUTS    directory written by prepare_inputs.py
#   RESULTS   directory of the results, created if missing
#
# A complete run is a directory RESULTS/STAGE/RUN with
#   run.json               the run document, with the environment variable of the program added
#   program.log            the output of the program
#   *.jxl                  the bitstreams of a saving run
#   conditions.txt         the output of orin_conditions.sh before and after a timed or a
#                          real-time run
#   tegrastats.log         the log of tegrastats next to a timed run; that of a real-time run
#                          is part of its run document
# It appears there only when it is complete, and is then never repeated: to continue after an
# interruption, start the same stages again. Its bitstreams can be deleted once they are
# copied elsewhere, as long as the directory stays.
#
# A run that failed, or whose measurement conditions were violated, ends the program and is
# kept in RESULTS/rejected with the reason. If the disk is too full for the next bitstreams,
# the program ends with status 3.
#
# RESULTS also keeps the manifest and the checksums of the programs that its runs come from; it
# takes no runs of others. The run documents must have the stamp of the build that BUILDS names.
#
# The program changes no setting of the machine. RESULTS/.lock is locked while it runs.

set -euo pipefail
shopt -s inherit_errexit

readonly STATUS_DISK_FULL=3
readonly RESERVED_BYTES=$((5 * 1024 ** 3))
readonly IDLE_SAMPLE_INTERVAL_MS=100
readonly IDLE_SAMPLES=3
readonly IDLE_ATTEMPTS=20

# The programs get the settings of the C library's heap from the manifest only.
unset GLIBC_TUNABLES "${!MALLOC_@}"

log() { echo "$(date -u +%FT%TZ) $*"; }

die() {
    log "error: $*" >&2
    exit 1
}

# A Jetson can fail to allocate device memory while most of its memory holds cached files, even
# though the kernel could free it.
drop_from_page_cache() {
    local file
    for file in "$@"; do
        dd if="$file" iflag=nocache count=0 status=none
    done
}

# Uses the variables of the run in progress.
reject() {
    local kept
    kept=$results/rejected/$stage/$name.$(date -u +%Y%m%dT%H%M%SZ)
    echo "$1" > "$work/reason.txt"
    mkdir -p "$(dirname "$kept")"
    mv -T "$work" "$kept"
    die "$stage, $name: $1; kept in $kept"
}

# Whether every CPU core has a load below 10% and the GPU none.
machine_is_idle() {
    local idle_samples
    # tegrastats ends when head has closed the pipe.
    idle_samples=$( (tegrastats --interval "$IDLE_SAMPLE_INTERVAL_MS" || true) |
        head -n "$IDLE_SAMPLES" |
        grep -cE 'CPU \[[0-9]%@[0-9]+(,[0-9]%@[0-9]+)*\] .*GR3D_FREQ 0%' || true)
    ((idle_samples == IDLE_SAMPLES))
}

# The load that tegrastats reports outlasts the program that caused it.
wait_until_machine_is_idle() {
    local attempt
    for ((attempt = 0; attempt < IDLE_ATTEMPTS; ++attempt)); do
        if machine_is_idle; then
            return
        fi
    done
    return 1
}

# Adds the environment variable that the program got to its run document, whose metadata does not
# show it.
record_environment() {
    local variables="{}"
    [[ $variable == - ]] || variables="{\"${variable%%=*}\": \"${variable#*=}\"}"
    sed -i "0,/^  \"metadata\": {\$/s//&\n    \"environment\": $variables,/" "$work/run.json"
    grep -qxF "    \"environment\": $variables," "$work/run.json" ||
        reject "the run document has no metadata"
}

run_program() {
    local status=0 stamped_build environment=()
    [[ $variable == - ]] || environment=("$variable")
    env "${environment[@]}" "$program" "$@" --output="$work/run.json" \
        < /dev/null > "$work/program.log" 2>&1 || status=$?
    ((status == 0)) || reject "the program ended with status $status, see program.log"
    record_environment
    grep -q '"STABLE_CUJPEGXL_EVAL_COMMIT": ' "$work/run.json" ||
        reject "the program has no build stamp of cujpegxl_eval"
    stamped_build=$(sed -n 's/.*"STABLE_CUJPEGXL_VARIANT": "\(.*\)".*/\1/p' "$work/run.json")
    [[ ${stamped_build:-production} == "$build" ]] ||
        reject "the program is a build of ${stamped_build:-production}, not of $build"
}

# Calls "$@", which runs the program, and checks the conditions before and after it.
run_undisturbed() {
    local before after violated
    before=$("$scripts/orin_conditions.sh")
    violated=$(grep -vxFf <(echo "$before") "$manifest/conditions.txt" || true)
    [[ -z $violated ]] ||
        die "the measurement conditions are violated, required:"$'\n'"$violated"$'\n'"found:" \
            $'\n'"$before"
    # Files copied to the machine must not reach the disk only during the run.
    sync
    wait_until_machine_is_idle || die "another program uses the CPU or the GPU"

    "$@"

    after=$("$scripts/orin_conditions.sh")
    printf 'before\n%s\n\nafter\n%s\n' "$before" "$after" > "$work/conditions.txt"
    [[ $before == "$after" ]] || reject "the conditions changed during the run, see conditions.txt"
    wait_until_machine_is_idle ||
        reject "another program used the CPU or the GPU at the end of the run"
}

time_encodes() {
    local tegrastats_pid
    # Ends with this program, however that ends.
    setpriv --pdeathsig TERM tegrastats \
        --interval "$(<"$manifest/tegrastats_interval_ms.txt")" \
        > "$work/tegrastats.log" {lock}>&- &
    tegrastats_pid=$!
    run_program "$@"
    kill "$tegrastats_pid" 2> /dev/null || reject "tegrastats ended before the program"
    wait "$tegrastats_pid" 2> /dev/null || true
    [[ -s $work/tegrastats.log ]] || reject "tegrastats logged nothing"
}

# Prints the first pipeline depth that dropped no frame, or the last one.
chosen_pipeline_depth() {
    local depths depth run dropped
    mapfile -t depths < "$manifest/$stage.pipeline_depths"
    for depth in "${depths[@]}"; do
        run=${depth#*$'\t'} depth=${depth%%$'\t'*}
        dropped=$(sed -n 's/^ *"dropped_frames": \([0-9]*\),\?$/\1/p' \
            "$results/$stage/$run/run.json")
        [[ -n $dropped ]] || die "the run document of $run has no number of dropped frames"
        ((dropped > 0)) || break
    done
    echo "$depth"
}

replay_in_real_time() {
    local arguments=("$@") depth
    if [[ " $* " == *" --pipeline-depth=chosen "* ]]; then
        depth=$(chosen_pipeline_depth)
        log "the pipeline depth is $depth"
        arguments=("${arguments[@]/#--pipeline-depth=chosen/--pipeline-depth=$depth}")
    fi
    run_program "${arguments[@]}"
}

save_encodes() {
    local argument needed=$RESERVED_BYTES available
    # A bitstream is smaller than its uncompressed frame.
    for argument in "$@"; do
        [[ $argument == --* ]] || needed=$((needed + $(stat -Lc %s "$argument")))
    done
    available=$(df --output=avail -B1 "$results" | tail -n 1)
    if ((available < needed)); then
        log "the disk is too full for $stage, $name: $available bytes free, $needed needed." \
            "Copy the bitstreams in $results elsewhere, delete them, and start again." >&2
        exit "$STATUS_DISK_FULL"
    fi
    run_program "$@" --save-dir="$work"
}

# Whether the runs in $results come from the program $1 as it is now; there may be none yet.
is_program_of_results() {
    local sum recorded=$results/programs/$1.sha256
    sum=$(sha256sum < "$builds/$1")
    if [[ ! -e $recorded ]]; then
        mkdir -p "$(dirname "$recorded")"
        echo "$sum" > "$recorded.part"
        mv "$recorded.part" "$recorded"
    fi
    [[ $(<"$recorded") == "$sum" ]]
}

if (($# < 5)); then
    echo "usage: $(basename "$0") MANIFEST BUILDS INPUTS RESULTS STAGE..." >&2
    exit 2
fi
scripts=$(realpath -e "$(dirname "$0")")
manifest=$(realpath -e "$1")
builds=$(realpath -e "$2")
inputs=$(realpath -e "$3")
mkdir -p "$4"
results=$(realpath -e "$4")
shift 4
work=$results/running

exec {lock}> "$results/.lock"
flock --nonblock "$lock" || die "another instance is writing to $results"

if [[ ! -e $results/manifest ]]; then
    rm -rf "$results/manifest.part"
    cp -r "$manifest" "$results/manifest.part"
    mv -T "$results/manifest.part" "$results/manifest"
fi
diff -rq "$manifest" "$results/manifest" || die "$results belongs to another manifest"

# The manifest names the frames relative to this directory.
cd "$inputs"
for stage in "$@"; do
    [[ -f $manifest/$stage.tsv ]] || die "the manifest has no stage $stage"
    log "checking the frames of $stage"
    sha256sum --check --quiet "$manifest/$stage.sha256" ||
        die "the frames of $stage are not those of the manifest"
    mapfile -t frames < <(cut -d ' ' -f 3- "$manifest/$stage.sha256")
    drop_from_page_cache "${frames[@]}"
    mapfile -t programs < <(cut -f 3,5 --output-delimiter=/ "$manifest/$stage.tsv" | sort -u)
    for program in "${programs[@]}"; do
        [[ -x $builds/$program ]] || die "there is no program $builds/$program"
        is_program_of_results "$program" || die "$results has runs of another $program"
    done
done
for stage in "$@"; do
    mapfile -t runs < "$manifest/$stage.tsv"
    for index in "${!runs[@]}"; do
        IFS=$'\t' read -r -a fields <<< "${runs[index]}"
        kind=${fields[0]} name=${fields[1]} build=${fields[2]}
        variable=${fields[3]}
        program=$builds/$build/${fields[4]}
        [[ ! -d $results/$stage/$name ]] || continue
        log "$stage $((index + 1))/${#runs[@]} $name"
        rm -rf "$work"
        mkdir "$work"
        case $kind in
            timed) run_undisturbed time_encodes "${fields[@]:5}" ;;
            real_time) run_undisturbed replay_in_real_time "${fields[@]:5}" ;;
            saving) save_encodes "${fields[@]:5}" ;;
            *) die "unknown kind of run: $kind" ;;
        esac
        mkdir -p "$results/$stage"
        # After a power failure, no complete run may have empty files.
        sync
        mv -T "$work" "$results/$stage/$name"
        drop_from_page_cache "$results/$stage/$name"/*
    done
    log "$stage is complete"
done
