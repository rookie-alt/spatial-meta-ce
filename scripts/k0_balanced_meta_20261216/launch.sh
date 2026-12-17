#!/usr/bin/env bash
set -euo pipefail
cd /home/liushuaixi/weilin/k0-balanced-meta-20261216
py=/home/liushuaixi/weilin/module26-runtime/venv/bin/python
export CUDA_VISIBLE_DEVICES=
export PYTHONDONTWRITEBYTECODE=1
if [[ -e launch.started || -e launch.exit ]]; then
  echo "launch receipt exists, refusing duplicate launch" >&2
  exit 2
fi
printf '%s\n' "$(date -Is)" > launch.started
run_one() {
  local seed="$1" initialization="$2" weight="$3" mode="$4"
  local name
  if [[ "$mode" == "ERM" ]]; then
    name="${seed}ERM-control"
    "$py" -B train.py "$seed" ERM 0 --erm-control > "${name}.log" 2>&1
  else
    name="${seed}${initialization}-lambda${weight}"
    "$py" -B train.py "$seed" "$initialization" "$weight" > "${name}.log" 2>&1
  fi
  printf '%s\n' 0 > "${name}.launcher.exit"
  sha256sum "${name}.log" "${name}.launcher.exit" >> launcher-evidence.sha256
}
for seed in 42 43 44; do
  run_one "$seed" SO 0 META
  run_one "$seed" SO 1 META
  run_one "$seed" ERM 0 META
  run_one "$seed" ERM 1 META
  run_one "$seed" ERM 0 ERM
done
printf '%s\n' "$(date -Is)" > launch.exit
