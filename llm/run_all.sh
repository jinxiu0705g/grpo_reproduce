#!/usr/bin/env bash
# Usage: bash llm/run_all.sh DEVICE_INDEX [0,1,2] [output_dir]
# No concurrent training. A failed child immediately stops the queue.
set -euo pipefail
if (( $# < 1 || $# > 3 )) || [[ ! $1 =~ ^[0-9]+$ || ! ${2:-0,1,2} =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  echo 'usage: bash llm/run_all.sh DEVICE_INDEX [0,1,2] [output_dir]' >&2
  exit 2
fi
cd "$(dirname "$0")/.."
device=$1
seeds=${2:-0,1,2}
root=${3:-runs}
IFS=, read -ra seed_list <<< "$seeds"
mkdir -p "$root/logs"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
uuid=$(nvidia-smi -i "$device" --query-gpu=uuid --format=csv,noheader)
[[ $uuid == GPU-* && $uuid != *','* && $uuid != *$'\n'* ]] || exit 3
export CUDA_VISIBLE_DEVICES="$device"
export VLLM_USE_V1=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
exec 9>"$root/queue.lock"
flock -n 9 || { echo 'queue already running'; exit 3; }
exec 8>"${TMPDIR:-/tmp}/grpo-$UID-$uuid.lock"
flock -n 8 || { echo 'GPU locked by another queue'; exit 3; }
idle() {
  local pids
  for attempt in {1..6}; do
    pids=$(nvidia-smi -i "$device" --query-compute-apps=pid --format=csv,noheader)
    if [[ -z $pids ]]; then return 0; fi
    sleep 5
  done
  echo 'GPU in use. Stopping without switching devices.' >&2
  exit 4
}
trap 'echo "FAILED line $LINENO, exit $?"' ERR
echo "Single GPU $device; seeds $seeds"
for s in "${seed_list[@]}"; do
  for name in base high token high_token; do
    run="${name}_s$s"
    folder="$root/$run"
    if [[ -f "$folder/complete.json" ]]; then
      python -c 'from llm.records import verify_completed; import sys,pathlib; verify_completed(pathlib.Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))' "$folder" "$name" "$s"
      echo "Verified $run, skipping"
      continue
    fi
    set --
    if [[ -d "$folder" ]]; then
      [[ -f "$folder/latest.pt" ]] || { echo "$run interrupted before checkpoint. Inspect before moving it."; exit 5; }
      set -- --resume
    fi
    high=0.20; red=sequence
    if [[ $name == high* ]]; then high=0.28; fi
    if [[ $name == *token ]]; then red=token; fi
    idle
    echo "$(date -Is) launching $run"
    log=$(mktemp "$root/logs/$run.XXXXXX")
    python -u -m llm.train --out "$root" --run "$run" --seed "$s" --high "$high" \
      --reduction "$red" --steps 150 --eval-every 25 --checkpoint-every 25 \
      "$@" >"$log" 2>&1 || { rc=$?; tail -30 "$log"; exit "$rc"; }
    echo "$(date -Is) completed $run"
    tail -4 "$log"
  done
  python -m llm.plot --runs "$root" --seeds "$s" --out "$root/summary_s$s"
done
python -m llm.plot --runs "$root" --seeds "$seeds" --out "$root/summary"
echo "Finished all paired runs"
