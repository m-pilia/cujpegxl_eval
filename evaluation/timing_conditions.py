# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""The conditions of timed runs on the GTX 1080 Ti and the RTX 5060."""

from __future__ import annotations

import contextlib
import csv
import dataclasses
import errno
import itertools
import os
import pathlib
import platform
import resource
import shutil
import socket
import subprocess
import threading
import time
from typing import Callable, Iterator, Mapping, Sequence

import run_configuration as rc
from run_results import ResultsError, RunDisturbed, RunRejected

GPU_LOG = "nvidia_smi.csv"

_LOG_START_TIMEOUT_SECONDS = 20
_IDLE_SAMPLES = 3


@dataclasses.dataclass(frozen=True)
class Settings:
    """How the machine is watched."""

    proc_stat: pathlib.Path = pathlib.Path("/proc/stat")
    # Only one program at a time does timed runs under this name.
    lock_name: str = "cujpegxl_eval_timed_runs"
    idle_sample_interval_seconds: float = 0.25
    # Before a run, whoever uses the machine may finish.
    idle_timeout_seconds: float = 15 * 60
    # The load that a run caused itself can still be reported for a moment after it.
    idle_after_run_seconds: float = 10
    largest_log_gap_seconds: float = 3 * rc.NVIDIA_SMI_INTERVAL_SECONDS


class ClockNotLocked(RunRejected):
    """NVENC ran at other clocks than with the lock of the GPU clock."""


def _nvidia_smi() -> str:
    # WSL2 has it in a directory that is not in the PATH of every shell.
    program = shutil.which("nvidia-smi", path=f"{os.environ['PATH']}:/usr/lib/wsl/lib")
    if program is None:
        raise FileNotFoundError("nvidia-smi is not installed")
    return program


def _query_gpu(*fields: str) -> list[str]:
    query = subprocess.run(
        [_nvidia_smi(), f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
        stdout=subprocess.PIPE, text=True, check=False)
    if query.returncode != 0:
        raise RunDisturbed(f"nvidia-smi ended with status {query.returncode}: "
                           f"{query.stdout.strip()}")
    return [value.strip() for value in query.stdout.strip().split(",")]


def machine() -> str:
    """The machine of the evaluation that this one is; ValueError if it is none of them."""
    [name] = _query_gpu("name")
    for known, gpu in rc.GPU_NAMES.items():
        if name == gpu:
            return known
    raise ValueError(f"the evaluation has no machine with the GPU {name}")


@contextlib.contextmanager
def only_timed_runs(lock_name: str) -> Iterator[None]:
    """ResultsError if another program on this machine is within this context."""
    with socket.socket(socket.AF_UNIX) as lock:
        try:
            # An abstract address, which is no file and is free again when the program ends.
            lock.bind(f"\0{lock_name}")
        except OSError as error:
            if error.errno != errno.EADDRINUSE:
                raise
            raise ResultsError("another program does timed runs on this machine") from None
        yield


def require_no_timed_runs(lock_name: str) -> None:
    """ResultsError if a program on this machine is within only_timed_runs."""
    with only_timed_runs(lock_name):
        pass


def _cpu_frequency_settings() -> dict[str, list[str]]:
    """The distinct settings of all cores; empty where the system has no access, as in WSL2."""
    directory = pathlib.Path("/sys/devices/system/cpu/cpufreq")
    return {name: sorted({path.read_text().strip() for path in directory.glob(pattern)})
            for name, pattern in (("governor", "policy*/scaling_governor"),
                                  ("largest_khz", "policy*/scaling_max_freq"),
                                  ("boost", "boost"))}


def machine_state() -> dict:
    """What must stay the same in all timed runs, also after a restart of the machine."""
    fields = ("name", "driver_version", "power.limit", "clocks.max.sm", "clocks.max.mem")
    return {"host": platform.node(), "kernel": platform.release(),
            "hardware_threads": os.cpu_count(), "cpu_frequency": _cpu_frequency_settings(),
            "gpu": dict(zip(fields, _query_gpu(*fields), strict=True))}


class OtherPrograms:
    """The CPU time that other programs than this one and its children use from now on."""

    def __init__(self, proc_stat: pathlib.Path) -> None:
        self._proc_stat = proc_stat
        self._start = self._sample()

    def _sample(self) -> tuple[float, float]:
        with self._proc_stat.open() as file:
            user, nice, system, idle, waiting, *interrupts = map(int, file.readline().split()[1:9])
        busy = user + nice + system + sum(interrupts)
        own = sum(usage.ru_utime + usage.ru_stime for usage in
                  map(resource.getrusage, (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)))
        ticks_per_second = os.sysconf("SC_CLK_TCK")
        return busy / ticks_per_second - own, (busy + idle + waiting) / ticks_per_second

    def cpu_share(self) -> float:
        """Their share of the time of all cores. Children count once they have ended."""
        (busy_before, all_before), (busy, everything) = self._start, self._sample()
        return (busy - busy_before) / max(everything - all_before, 1e-9)


def _is_idle(settings: Settings) -> bool:
    others = OtherPrograms(settings.proc_stat)
    utilizations = []
    for _ in range(_IDLE_SAMPLES):
        [utilization] = _query_gpu("utilization.gpu")
        # nvidia-smi sometimes has no value under WSL2.
        if utilization.isdigit():
            utilizations.append(int(utilization))
        time.sleep(settings.idle_sample_interval_seconds)
    return (bool(utilizations) and max(utilizations) <= rc.MAX_IDLE_GPU_UTILIZATION
            and others.cpu_share() <= rc.MAX_OTHER_PROGRAMS_CPU_SHARE)


def wait_until_idle(timeout_seconds: float, settings: Settings) -> bool:
    """Whether no other program uses the machine, at the latest after the timeout."""
    deadline = time.monotonic() + timeout_seconds
    while not _is_idle(settings):
        if time.monotonic() > deadline:
            return False
    return True


def _adjusted_and_raw_clock() -> tuple[float, float]:
    return time.monotonic(), time.clock_gettime(time.CLOCK_MONOTONIC_RAW)


class ClockRate:
    """The rate of the clock that the benchmark programs use, from now on.

    The kernel speeds this clock up or slows it down to follow another one. The raw clock is
    never adjusted.
    """

    def __init__(self, sample: Callable[[], tuple[float, float]] = _adjusted_and_raw_clock
                 ) -> None:
        self._sample = sample
        self._start = sample()

    def error(self) -> float:
        """The relative error; positive if measured times are too long."""
        (clock_before, raw_before), (clock, raw) = self._start, self._sample()
        return (clock - clock_before) / (raw - raw_before) - 1


def describe_clock_rate_error(error: float) -> str | None:
    """None if the error is acceptable."""
    if abs(error) <= rc.MAX_CLOCK_RATE_ERROR:
        return None
    return (f"the kernel changes the rate of the clock by {error:+.2%}, so all measured times "
            "are wrong by that much")


def read_gpu_log(path: pathlib.Path, columns: Sequence[str]) -> list[dict[str, str]]:
    """The samples of a GpuLog; RunDisturbed unless each has exactly `columns`."""
    with path.open(newline="") as file:
        header, *lines = csv.reader(file, skipinitialspace=True)
    # A column with a unit is called "power.draw [W]".
    if [name.partition(" ")[0] for name in header] != list(columns):
        raise RunDisturbed(f"nvidia-smi logged {', '.join(header)}, not {', '.join(columns)}")
    if any(len(line) != len(columns) for line in lines):
        raise RunDisturbed("the log of nvidia-smi has incomplete lines")
    return [dict(zip(columns, line)) for line in lines]


def logged_number(value: str) -> float | None:
    """The number in "2692 MHz"; None for "[N/A]", which nvidia-smi sometimes has under WSL2."""
    number = value.partition(" ")[0]
    return float(number) if number.replace(".", "", 1).isdigit() else None


def locked_clocks(samples: Sequence[Mapping[str, str]], lock: rc.ClockLock
                  ) -> dict[str, tuple[float, float]]:
    """The lowest and the highest value of each clock while NVENC ran.

    ClockNotLocked if one is not as with the lock, RunDisturbed if the samples do not show it.
    """
    in_use = [sample for sample in samples if logged_number(sample[rc.NVENC_UTILIZATION])]
    ranges = {}
    for column, expected in lock.logged_mhz.items():
        clocks = [clock for sample in in_use[lock.ignored_samples:]
                  if (clock := logged_number(sample[column])) is not None]
        if len(clocks) < lock.min_samples:
            raise RunDisturbed(f"nvidia-smi logged {column} only {len(clocks)} times while NVENC "
                               f"ran, not {lock.min_samples} times")
        ranges[column] = (min(clocks), max(clocks))
        if any(abs(clock / expected - 1) > lock.max_deviation for clock in clocks):
            raise ClockNotLocked(
                f"the GPU clock is not locked at {lock.set_mhz} MHz: {column} was "
                f"{min(clocks):.0f} to {max(clocks):.0f} MHz while NVENC ran, not {expected}")
    return ranges


class GpuLog:
    """Logs the given columns of nvidia-smi to a file while its context is open."""

    def __init__(self, path: pathlib.Path, columns: Sequence[str],
                 largest_gap_seconds: float) -> None:
        self._path = path
        self._columns = columns
        self._largest_gap_seconds = largest_gap_seconds
        self._first_sample_or_end = threading.Event()
        # Not the times that nvidia-smi logs: they follow the wall clock, which can be set.
        self._times: list[float] = []

    def __enter__(self) -> None:
        # Ends with this program, however that ends.
        self._logger = subprocess.Popen(
            ["setpriv", "--pdeathsig", "TERM", _nvidia_smi(),
             f"--query-gpu={','.join(self._columns)}", "--format=csv",
             f"--loop={rc.NVIDIA_SMI_INTERVAL_SECONDS}"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True)
        self._reader = threading.Thread(target=self._copy)
        self._reader.start()
        self._first_sample_or_end.wait(_LOG_START_TIMEOUT_SECONDS)
        if not self._times:
            self._stop()
            raise RunDisturbed("nvidia-smi logs nothing")

    def _copy(self) -> None:
        with self._path.open("w") as log:
            log.write(self._logger.stdout.readline())
            for line in self._logger.stdout:
                log.write(line)
                # Unlike other clocks, this one goes on while the machine is suspended.
                self._times.append(time.clock_gettime(time.CLOCK_BOOTTIME))
                self._first_sample_or_end.set()
        self._first_sample_or_end.set()

    def _stop(self) -> None:
        self._logger.terminate()
        self._logger.wait()
        self._reader.join()
        self._logger.stdout.close()

    def __exit__(self, error_type: object, *_: object) -> None:
        end = time.clock_gettime(time.CLOCK_BOOTTIME)
        ended_early = self._logger.poll() is not None
        self._stop()
        if error_type is not None:
            return
        if ended_early:
            raise RunDisturbed("nvidia-smi ended before the program")
        times = [*(sample for sample in self._times if sample < end), end]
        gap = max(later - earlier for earlier, later in itertools.pairwise(times))
        if gap > self._largest_gap_seconds:
            raise RunDisturbed(f"nvidia-smi logged nothing for {gap:.1f} s")
