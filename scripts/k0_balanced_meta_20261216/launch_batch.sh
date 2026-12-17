#!/usr/bin/env bash
set -u
cd /home/liushuaixi/weilin/k0-balanced-meta-20261216 || exit 90
py=/home/liushuaixi/weilin/module26-runtime/venv/bin/python
export CUDA_VISIBLE_DEVICES=
export PYTHONDONTWRITEBYTECODE=1
batch=batch-20261217-a
if [[ -e "$batch.started" || -e "$batch.exit" ]]; then
  echo "batch receipt exists, refusing duplicate start" >&2
  exit 91
fi
printf '%s\n' "$(date -Is)" > "$batch.started"
run_meta() {
  local seed="$1" initialization="$2" weight="$3"
  local arm="${seed}${initialization}-lambda${weight}"
  if [[ -e "${arm}.launcher.exit" || -e "${arm}.exit" ]]; then
    echo "run already has an exit receipt: ${arm}" >&2
    return 92
  fi
  if "$py" -B train.py "$seed" "$initialization" "$weight" > "${arm}.log" 2>&1; then
    rc=0
  else
    rc=$?
  fi
  printf '%s\n' "$rc" > "${arm}.launcher.exit"
  sha256sum "${arm}.log" "${arm}.launcher.exit" > "${batch}.${arm}.sha256"
  return "$rc"
}
run_erm() {
  local seed="$1"
  local arm="${seed}ERM-control"
  if [[ -e "${arm}.launcher.exit" || -e "${arm}.exit" ]]; then
    echo "run already has an exit receipt: ${arm}" >&2
    return 92
  fi
  if "$py" -B train.py "$seed" ERM 0 --erm-control > "${arm}.log" 2>&1; then
    rc=0
  else
    rc=$?
  fi
  printf '%s\n' "$rc" > "${arm}.launcher.exit"
  sha256sum "${arm}.log" "${arm}.launcher.exit" > "${batch}.${arm}.sha256"
  return "$rc"
}
run_meta 42 ERM 0 & p1=$!
run_meta 42 ERM 1 & p2=$!
run_erm 42 & p3=$!
status=0
wait "$p1" || status=$?
wait "$p2" || status=$?
wait "$p3" || status=$?
printf '%s\n' "$status" > "$batch.exit"
printf '%s\n' "$(date -Is)" > "$batch.finished"
exit "$status"
