#!/usr/bin/env bash
# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

# Bazel workspace status for --config=stamp, run in the workspace root:
#   STABLE_CUJPEGXL_COMMIT       the commit of cujpegxl pinned in MODULE.bazel
#   STABLE_CUJPEGXL_VARIANT      $CUJPEGXL_VARIANT, only if set: the name of the
#                                modification applied to that commit
#   STABLE_CUJPEGXL_EVAL_COMMIT  the commit of this repository, with "-dirty" if
#                                the files differ from it; "none" before the first
#   STABLE_CUJPEGXL_EVAL_TREE    the git tree of this repository's files as built
# Source trees without git provide the STABLE_CUJPEGXL_EVAL_* lines in a
# SOURCE_VERSION file.

set -euo pipefail

pinned_commit=$(sed -n 's/^CUJPEGXL_COMMIT = "\([0-9a-f]\{40\}\)"$/\1/p' MODULE.bazel)
if [[ -z $pinned_commit ]]; then
    echo "workspace_status.sh: MODULE.bazel has no CUJPEGXL_COMMIT line with a full commit hash" >&2
    exit 1
fi
echo "STABLE_CUJPEGXL_COMMIT $pinned_commit"
if [[ -n ${CUJPEGXL_VARIANT:-} ]]; then
    echo "STABLE_CUJPEGXL_VARIANT $CUJPEGXL_VARIANT"
fi

if [[ -e .git ]]; then
    scratch=$(mktemp -d)
    trap 'rm -rf "$scratch"' EXIT
    export GIT_INDEX_FILE=$scratch/index
    git add -A
    tree=$(git write-tree)
    if ! commit=$(git rev-parse --quiet --verify HEAD); then
        commit=none
    elif [[ $(git rev-parse 'HEAD^{tree}') != "$tree" ]]; then
        commit+=-dirty
    fi
    echo "STABLE_CUJPEGXL_EVAL_COMMIT $commit"
    echo "STABLE_CUJPEGXL_EVAL_TREE $tree"
elif [[ -f SOURCE_VERSION ]]; then
    grep '^STABLE_CUJPEGXL_EVAL_' SOURCE_VERSION
else
    echo "workspace_status.sh: neither a git work tree nor a SOURCE_VERSION file" >&2
    exit 1
fi
