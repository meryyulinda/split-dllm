#!/usr/bin/env bash
# Samples the GPU every 5 s (power, clocks, temperature, use, memory, throttle reasons) into a CSV,
# to explain timing or energy anomalies afterwards. Started and stopped by the run scripts:
#   bash experiments/gpu_monitor.sh outputs/gpu_monitor_<who>.csv &
out="${1:?output csv}"; gpu="${2:-${CUDA_VISIBLE_DEVICES:-0}}"
exec nvidia-smi -i "${gpu%%,*}" --query-gpu=timestamp,index,power.draw,power.limit,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,utilization.memory,memory.used,clocks_throttle_reasons.active \
  --format=csv,nounits -l 5 >> "$out" 2>&1
