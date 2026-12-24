#!/usr/bin/env bash
# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

# Prints the conditions of a speed measurement on a Jetson Orin, one key=value per line:
#   power_mode              the active power mode
#   cpu_clocks_khz          least, largest and current clock of all CPU clusters, without
#   gpu_clocks_hz           repetitions, and of the GPU: a single value if they are locked
#   throttling              the active cooling devices except the fan, or "none"
#   cpu_clock_changes       counters since boot: if one differs between two calls, the
#   gpu_clock_changes       clocks were not constant between them
#   over_current_events

set -euo pipefail

on_one_line() { paste -sd' '; }
distinct_values() { cat "$@" | sort -nu | on_one_line; }

cpus=/sys/devices/system/cpu/cpufreq
gpu=$(echo /sys/class/devfreq/*.gpu)

throttling=()
for device in /sys/class/thermal/cooling_device*; do
    type=$(<"$device/type")
    [[ $type == pwm-fan || $(<"$device/cur_state") == 0 ]] || throttling+=("$type")
done

power_mode=$(nvpmodel -q 2> /dev/null | sed -n 's/^NV Power Mode: //p')
cpu_clocks=$(distinct_values "$cpus"/policy*/scaling_{min,max,cur}_freq)
gpu_clocks=$(distinct_values "$gpu"/{min,max,cur}_freq)
cpu_clock_changes=$(cat "$cpus"/policy*/stats/total_trans | on_one_line)
gpu_clock_changes=$(sed -n 's/^Total transition : //p' "$gpu/trans_stat")
over_current_events=$(cat /sys/class/hwmon/hwmon*/oc*_event_cnt | on_one_line)

cat << END
power_mode=$power_mode
cpu_clocks_khz=$cpu_clocks
gpu_clocks_hz=$gpu_clocks
throttling=${throttling[*]:-none}
cpu_clock_changes=$cpu_clock_changes
gpu_clock_changes=$gpu_clock_changes
over_current_events=$over_current_events
END
