#!/usr/bin/env bash
# Reproducible export benchmark driver.
#
#   bash scripts/run-benchmark.sh
#
# Runs:
#   1) One Node process doing 8 consecutive optimized GLB export rounds on a
#      single long-lived exporter (per-round bytes / reuse / time / memory,
#      stability + no-growth observation).
#   2) Five separate Node processes, each exporting the same deterministic scene
#      once (cross-process byte stability and per-process memory).
#
# All raw output is tee'd under benchmarks/logs/; structured reports land in
# benchmarks/export-benchmark-report*.json and .md.
set -euo pipefail

cd "$(dirname "$0")/.."

# Ensure Node is discoverable when this script is launched from a minimal PATH.
if ! command -v node >/dev/null 2>&1; then
    for candidate in "/c/Program Files/nodejs" "/c/Program Files (x86)/nodejs" "$LOCALAPPDATA/Programs/nodejs" "/usr/local/bin" "/usr/bin"; do
        if [ -x "$candidate/node.exe" ] || [ -x "$candidate/node" ]; then
            export PATH="$candidate:$PATH"
            break
        fi
    done
fi

mkdir -p benchmarks/logs benchmarks/out

RUNNER="node_modules/vite-node/vite-node.mjs"
if [ ! -f "$RUNNER" ]; then
    echo "vite-node not found — run 'npm install' first." >&2
    exit 1
fi

echo "=============================================================="
echo " Stage 1: 8 consecutive in-process export rounds"
echo " Node: $(node --version)"
echo "=============================================================="
NODE_OPTIONS="--expose-gc" node "$RUNNER" scripts/benchmark-export.ts \
    --rounds=8 --tag=multiround 2>&1 | tee benchmarks/logs/run-multiround.log

echo ""
echo "=============================================================="
echo " Stage 2: 5 separate process runs (1 round each)"
echo "=============================================================="
: > benchmarks/logs/run-processes.log
for i in 1 2 3 4 5; do
    echo "--- separate process run $i/5 ---" | tee -a benchmarks/logs/run-processes.log
    NODE_OPTIONS="--expose-gc" node "$RUNNER" scripts/benchmark-export.ts \
        --rounds=1 --tag="process-$i" 2>&1 | tee -a benchmarks/logs/run-processes.log
done

echo ""
echo "Done. Reports:"
echo "  benchmarks/export-benchmark-report.json (8-round aggregate)"
echo "  benchmarks/export-benchmark-report-process-1..5.json"
echo "  benchmarks/export-benchmark-report.md"
echo "  benchmarks/logs/run-multiround.log"
echo "  benchmarks/logs/run-processes.log"
