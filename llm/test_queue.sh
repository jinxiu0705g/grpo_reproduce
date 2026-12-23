#!/usr/bin/env bash
# Isolated dry run. No GPU, Python process or training data required.
set -euo pipefail
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch"
mkdir -p "$scratch/bin"
cat > "$scratch/bin/nvidia-smi" <<'MOCK'
#!/usr/bin/env bash
if [[ "$*" == *--query-gpu=uuid* ]]; then echo GPU-test; fi
MOCK
cat > "$scratch/bin/python" <<'MOCK'
#!/usr/bin/env bash
[[ "$CUDA_VISIBLE_DEVICES" == 6 ]] || exit 19
echo "$*" >> "$TMPDIR/args"
if [[ "$*" == *"high_s0 "* && -n "$STOP_EARLY" ]]; then exit 27; fi
MOCK
chmod +x "$scratch"/bin/*
export PATH="$scratch/bin:$PATH"
bash llm/run_all.sh 6 0,1 "$scratch/data" > "$scratch/test.log"
[[ $(grep -c 'llm.train' "$scratch/args") == 8 ]]
grep -q 'high_token_s1 --seed 1 --high 0.28 --reduction token' "$scratch/args"
: > "$scratch/args"
rc=0
STOP_EARLY=yes bash llm/run_all.sh 6 0 "$scratch/second" > "$scratch/test.log" || rc=$?
[[ $rc == 27 && $(wc -l < "$scratch/args") == 2 ]]
if bash llm/run_all.sh 6 7 0 bad >/dev/null 2>&1; then exit 1; fi
echo 'Single-device queue checks passed'
