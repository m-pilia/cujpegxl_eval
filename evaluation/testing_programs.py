# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""Stand-ins for cujpegxl's programs and nvidia-smi, which need no GPU."""

from __future__ import annotations

import json
import pathlib

import run_configuration as rc

COMMIT = "ab"

# Writes its files and its document like the benchmark programs. The hook runs before that,
# and can change `stamp`, `gpu` and `encodes`.
_BENCHMARK = """#!/usr/bin/env python3
import hashlib, json, pathlib, sys
program = pathlib.Path(__file__)
options = dict(argument[2:].partition("=")[::2] for argument in sys.argv[1:]
               if argument.startswith("--"))
inputs = [argument for argument in sys.argv[1:] if not argument.startswith("--")]
settings = json.loads(pathlib.Path(f"{program}.runfiles", "settings.json").read_text())
stamp, gpu = settings["stamp"], settings["gpu"]
encodes = [{"input": index, "bytes": 1000 + index} for index in range(len(inputs))] * 2
hook = program.parents[1] / "hook.py"
if hook.exists():
    exec(hook.read_text())
if "save-dir" in options:
    per_file = len(inputs) if options.get("mode") == "inter" else 1
    rows = []
    for index in range(0, len(inputs), per_file):
        name = f"{index}.bitstream"
        content = " ".join(["80", gpu, *(argument for argument in sys.argv[1:] if not
                                   argument.startswith(("--save-dir", "--output"))),
                            str(index)]).encode()
        pathlib.Path(options["save-dir"], name).write_bytes(content)
        rows.append({"input": index, "file": name, "bytes": 1000 + index,
                     "sha256": hashlib.sha256(content).hexdigest(),
                     **({"frames": per_file} if per_file > 1 else {})})
else:
    rows = [{"encodes": encodes}]
metadata = {"build": {"stamp": stamp}, "command": sys.argv, "host": "here",
            "dataset": {"files": [
                {"sha256": hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()}
                for path in inputs]}}
if options["codec"] != "libjxl":
    metadata["gpu"] = {"name": gpu}
pathlib.Path(options["output"]).write_text(json.dumps({"metadata": metadata, "rows": rows}))
"""

# The first word of a file is its score. The hook can change `rows`.
_QUALITY_BENCHMARK = """#!/usr/bin/env python3
import argparse, json, pathlib
program = pathlib.Path(__file__)
parser = argparse.ArgumentParser()
parser.add_argument("--encoded", nargs="+", type=pathlib.Path)
parser.add_argument("--output", type=pathlib.Path)
parser.add_argument("--yuv", nargs="+")
parser.add_argument("--frames", nargs=2)
for name in ("--data-dir", "--resolution", "--dims", "--matrix", "--range", "--siting", "--jobs"):
    parser.add_argument(name)
args = parser.parse_args()
settings = json.loads(pathlib.Path(f"{program}.runfiles", "settings.json").read_text())
rows = []
for path in args.encoded:
    for row in json.loads(path.read_text())["rows"]:
        score = float((path.parent / row["file"]).read_text().split()[0])
        rows += [{"sha256": row["sha256"], "ssimulacra2": score}] * row.get("frames", 1)
hook = program.parents[1] / "scoring_hook.py"
if hook.exists():
    exec(hook.read_text())
args.output.write_text(json.dumps({
    "metadata": {"build": {"stamp": settings["stamp"]},
                 "dataset": {"sequence": {"matrix": args.matrix, "range": args.range,
                                          "siting": args.siting}}},
    "rows": rows}))
"""

_NVIDIA_SMI = """#!/usr/bin/env python3
import json, pathlib, sys, time
state = json.loads(pathlib.Path(__file__).with_name("gpu.json").read_text())
options = dict(argument[2:].partition("=")[::2] for argument in sys.argv[1:])
print_line = lambda values: print(", ".join(values), flush=True)
fields = options["query-gpu"].split(",")
if "loop" not in options:
    print_line([state["values"].get(field, "0") for field in fields])
    sys.exit()
fields = [field for field in fields if field != state["not_logged"]]
print_line(fields)
line = ", ".join(state["values"].get(field, "0") for field in fields)
# At once, so that also the log of a run without duration has them.
at_once = min(state["log_samples"], 10)
print("\\n".join([line] * at_once), end="\\n" * bool(at_once), flush=True)
for _ in range(state["log_samples"] - at_once):
    time.sleep(0.05)
    print(line, flush=True)
if state["log_ends"]:
    sys.exit()
time.sleep(60)
"""


def _write_program(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


def write_tools(tools: pathlib.Path, machine: str) -> None:
    """Write the programs as built for `machine`.

    They execute the Python code in hook.py or, quality_benchmark, in scoring_hook.py, if the
    test writes these files to `tools`.
    """
    for name, text in (("benchmark/encode_bench", _BENCHMARK),
                       ("benchmark/rgb_bench", _BENCHMARK),
                       ("quality_benchmark/quality_benchmark", _QUALITY_BENCHMARK)):
        _write_program(tools / name, text)
        runfiles = tools / f"{name}.runfiles"
        runfiles.mkdir(exist_ok=True)
        (runfiles / "settings.json").write_text(json.dumps(
            {"stamp": {"STABLE_CUJPEGXL_COMMIT": COMMIT, "STABLE_CUJPEGXL_EVAL_COMMIT": "cd"},
             "gpu": rc.GPU_NAMES[machine]}))


def write_nvidia_smi(directory: pathlib.Path, machine: str, utilization: str = "0",
                     log_samples: int = 1000, log_ends: bool = False,
                     not_logged: str = "", sm_clock: str = "2692 MHz") -> None:
    """When it logs, it is silent after `log_samples`, or ends if `log_ends`.

    The column `not_logged` is missing in its log. The other clocks are those of an RTX 5060
    that runs NVENC with a locked clock.
    """
    _write_program(directory / "nvidia-smi", _NVIDIA_SMI)
    (directory / "gpu.json").write_text(json.dumps({
        "values": {"name": rc.GPU_NAMES[machine], "utilization.gpu": utilization,
                   "clocks.current.sm": sm_clock, "clocks.current.video": "2332 MHz",
                   "utilization.encoder": "66 %"},
        "log_samples": log_samples, "log_ends": log_ends, "not_logged": not_logged}))
