#!/usr/bin/env bash
# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

# Cross-builds the benchmark programs with cujpegxl and with its ablation variants for the
# Jetson: encode_bench, rgb_bench and real_time_bench.
#
# Usage: build_for_orin.sh BUILDS BUILD...
#
#   BUILDS  directory for the programs, which run_orin_stages.sh takes
#   BUILD   "production", for the commit of cujpegxl pinned in MODULE.bazel, or the name of a
#           patch in patches/ablation, for that commit with the patch
#
# The programs are put in BUILDS/BUILD, which must not exist, once their build stamp is checked.

set -euo pipefail
shopt -s inherit_errexit

readonly TARGETS=(@cujpegxl//tools/benchmark:encode_bench @cujpegxl//tools/benchmark:rgb_bench
    //real_time:real_time_bench)
readonly PROGRAMS=(external/cujpegxl+/tools/benchmark/encode_bench
    external/cujpegxl+/tools/benchmark/rgb_bench real_time/real_time_bench)

die() {
    echo "build_for_orin.sh: $*" >&2
    exit 1
}

variant_patch() { echo "$PWD/patches/ablation/$1.patch"; }

# The lines of the build stamp in a program, or in the output of workspace_status.sh.
stamp_lines() { tr '\0' '\n' < "$1" | grep -a '^STABLE_' | sort -u; }

build() {
    local build=$1 checkout=$scratch/$1/cujpegxl programs=$scratch/$1/programs patch program
    local patches=("$PWD/patches/cujpegxl_module.patch")
    unset CUJPEGXL_VARIANT
    if [[ $build != production ]]; then
        export CUJPEGXL_VARIANT=$build
        patches+=("$(variant_patch "$build")")
    fi

    tools/workspace_status.sh > "$scratch/stamp"
    GIT_LFS_SKIP_SMUDGE=1 git clone --quiet --no-checkout "$remote" "$checkout"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$checkout" checkout --quiet --detach \
        "$(sed -n 's/^STABLE_CUJPEGXL_COMMIT //p' "$scratch/stamp")"
    for patch in "${patches[@]}"; do
        git -C "$checkout" apply "$patch"
    done

    bazelisk build --config=jetson_jp62 --config=stamp --lockfile_mode=error \
        --override_module=cujpegxl="$checkout" "${TARGETS[@]}"
    # The stamp has the pinned commit and the variant even if Bazel built other sources.
    [[ bazel-out/../external/cujpegxl+ -ef $checkout ]] || die "Bazel did not build $checkout"
    mkdir "$programs"
    for program in "${PROGRAMS[@]}"; do
        cp -L "bazel-bin/$program" "$programs"
        diff <(stamp_lines "$scratch/stamp") <(stamp_lines "$programs/${program##*/}") >&2 ||
            die "${program##*/} does not have the stamp of $build"
    done
    mv -T "$programs" "$builds/$build"
}

(($# >= 2)) || die "usage: build_for_orin.sh BUILDS BUILD..."
mkdir -p "$1"
builds=$(realpath "$1")
shift
cd "$(dirname "${BASH_SOURCE[0]}")/.."
for name in "$@"; do
    [[ $name == production || -f $(variant_patch "$name") ]] || die "unknown build $name"
    [[ ! -e $builds/$name ]] || die "$builds/$name already exists"
done
remote=$(sed -n '/module_name = "cujpegxl"/,/^)/s/^ *remote = "\(.*\)",$/\1/p' MODULE.bazel)
[[ -n $remote ]] || die "MODULE.bazel has no remote of cujpegxl"

# Bazel's sandbox hides the files of the host's /tmp.
cache=${XDG_CACHE_HOME:-$HOME/.cache}/cujpegxl_eval
mkdir -p "$cache"
scratch=$(mktemp -d -p "$cache")
trap 'rm -rf "$scratch"' EXIT
for name in "$@"; do
    build "$name"
done
