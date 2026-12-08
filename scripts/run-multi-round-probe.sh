#!/usr/bin/env bash
# Reproducible multi-round verification for the Paint Studio canvas fix.
#
# Runs, REPEATED as separate processes (the workflow requested in the task):
#   1. node --test tests/composite-parity.test.mjs   (A1/A2/A3 pixel lifecycle)
#   2. node --test tests/stress-repeat.test.mjs       (A4/A5/A6 in-process gates)
#   3. node --expose-gc scripts/stress-repeat.mjs     (rich metrics + JSON report)
# Then aggregates reports/multi-round/stress-cli-*.json into summary.md/json.
#
# Usage: bash scripts/run-multi-round-probe.sh [repetitions]
#   REPETITIONS defaults to 3.
set -u

# On this Windows host Node is installed outside the default Git Bash PATH.
if [ -d "/c/Program Files/nodejs" ]; then
  export PATH="/c/Program Files/nodejs:$PATH"
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT" || exit 2

ROUNDS="${1:-3}"
OUT_DIR="reports/multi-round"
mkdir -p "$OUT_DIR"

FAIL=0

for i in $(seq 1 "$ROUNDS"); do
  echo "=================================================================="
  echo " repetition $i/$ROUNDS  ($(date -u +%Y-%m-%dT%H:%M:%SZ))"
  echo "=================================================================="

  echo "[1/3] node --test tests/composite-parity.test.mjs"
  node --test tests/composite-parity.test.mjs > "$OUT_DIR/parity-$i.log" 2>&1
  PARITY_EXIT=$?
  grep -E "^# (tests|pass|fail)|ℹ (tests|pass|fail)" "$OUT_DIR/parity-$i.log" | tail -4 | sed 's/^/    /'
  echo "    parity exit=$PARITY_EXIT"
  [ "$PARITY_EXIT" -ne 0 ] && FAIL=1

  echo "[2/3] node --test tests/stress-repeat.test.mjs"
  node --test tests/stress-repeat.test.mjs > "$OUT_DIR/stress-test-$i.log" 2>&1
  STRESS_EXIT=$?
  grep -E "timeRatio last/first|budget\] history slope|marathon timeRatio|ℹ (tests|pass|fail)" "$OUT_DIR/stress-test-$i.log" | sed 's/^/    /'
  echo "    stress-test exit=$STRESS_EXIT"
  [ "$STRESS_EXIT" -ne 0 ] && FAIL=1

  echo "[3/3] node --expose-gc scripts/stress-repeat.mjs (8 rounds x 240 moves @128px + 300-cycle marathon)"
  node --expose-gc scripts/stress-repeat.mjs \
    --rounds=8 --move-steps=240 --marathon-cycles=300 --size=128 --timing-repeats=31 \
    --out="$OUT_DIR/stress-cli-$i.json" > "$OUT_DIR/stress-cli-$i.log" 2>&1
  CLI_EXIT=$?
  grep -E "timeRatio\(round|marathon timeRatio|round hashes|ALL BUDGET|FAILED" "$OUT_DIR/stress-cli-$i.log" | sed 's/^/    /'
  echo "    stress-cli exit=$CLI_EXIT"
  [ "$CLI_EXIT" -ne 0 ] && FAIL=1
done

echo "=================================================================="
echo " aggregating $OUT_DIR/stress-cli-*.json"
echo "=================================================================="
node scripts/aggregate-probe.mjs "$OUT_DIR" "$OUT_DIR/summary.md" "$OUT_DIR/summary.json"
AGG_EXIT=$?
[ "$AGG_EXIT" -ne 0 ] && FAIL=1

echo
if [ "$FAIL" -eq 0 ]; then
  echo "MULTI-ROUND PROBE: ALL REPETITIONS PASSED -> $OUT_DIR/summary.md"
else
  echo "MULTI-ROUND PROBE: ONE OR MORE CHECKS FAILED (see $OUT_DIR logs)"
fi
exit "$FAIL"
