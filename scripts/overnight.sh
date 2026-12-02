#!/usr/bin/env bash
# One command for a fresh Linux machine / GitHub Codespace:
#   bash scripts/overnight.sh [full|quick] [parallel_jobs]
# Builds (Release), runs the tests + sanitizer suite, prepares data, runs the
# experiment grid (resumable: just run again after an interruption), runs the
# serial interference check, and regenerates results/RESULTS.md + figures.
set -euo pipefail
cd "$(dirname "$0")/.."
PLAN="${1:-full}"
JOBS="${2:-$(( $(nproc) * 3 / 4 ))}"
mkdir -p results/logs
LOG="results/logs/overnight_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

echo "== build ($(date))"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
echo "== tests"
(cd build && ctest --output-on-failure)
echo "== sanitizers"
bash scripts/sanitize.sh /tmp/bpe_sanitize | tail -3
echo "== data"
python3 scripts/prepare_data.py
echo "== experiments: $PLAN with $JOBS parallel runs ($(date))"
python3 scripts/run_experiments.py --plan "$PLAN" --jobs "$JOBS"
python3 scripts/run_experiments.py --plan serial
echo "== analysis"
python3 scripts/plot_results.py
echo "== done ($(date)). See results/RESULTS.md"
