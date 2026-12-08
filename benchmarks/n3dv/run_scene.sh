#!/usr/bin/env bash
# Reproduce one scene of the N3DV benchmark with a named paper recipe (tools/recipes/n3dv_paper_<version>.json):
# sparse depth -> frame-0 init -> section training -> standard encode -> decode + evaluation on the held-out cam00
# (near plane 0.9 x min camera near, as in training) -> comparison with the published numbers of that version.
#
#   benchmarks/n3dv/run_scene.sh <version> <scene> [work dir]
#     version  v0.3 | v0.4 | v0.5 | v0.5_fast1          (docs/benchmarks/n3dv.md)
#     scene    coffee_martini | cook_spinach | cut_roasted_beef | flame_salmon | flame_steak | sear_steak
#     work     default: work   (GT in <work>/data/gt/n3dv_<scene>_1352 from benchmarks/n3dv/prepare.sh,
#                               run in <work>/runs/n3dv_<version>/<scene>/)
#   env: PY      python of the training environment (torch, gsplat, lpips), default python3
#        FRAMES  frames to train and evaluate, default 300 (the protocol); fewer only for a quick smoke test
#        GT      override the GT dir
# Idempotent: finished stages are skipped when the command is repeated (delete the run dir to start over).
set -uo pipefail
V=${1:?version (v0.3 | v0.4 | v0.5 | v0.5_fast1)}; S=${2:?scene}; WORK=${3:-work}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PY:-python3}; FRAMES=${FRAMES:-300}
CFG=$REPO/tools/recipes/n3dv_paper_$V.json
[ -f "$CFG" ] || { echo "unknown version $V (no $CFG)"; exit 2; }
case $S in coffee_martini|cook_spinach|cut_roasted_beef|flame_salmon|flame_steak|sear_steak) ;;
  *) echo "unknown scene $S"; exit 2;; esac
mkdir -p "$WORK"; WORK=$(cd "$WORK" && pwd)
GT=${GT:-$WORK/data/gt/n3dv_${S}_1352}
for f in cameras.json init_points.npz f000/c00.png; do
  [ -e "$GT/$f" ] || { echo "missing $GT/$f - run: bash benchmarks/n3dv/prepare.sh $S $WORK"; exit 1; }
done
NF=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['frames'])" "$GT/cameras.json")
[ "$NF" -ge "$FRAMES" ] || { echo "$GT has $NF frames, need $FRAMES (prepare.sh $S $WORK $FRAMES)"; exit 1; }
RUN=$WORK/runs/n3dv_$V/$S
[ "$FRAMES" = 300 ] || RUN=$WORK/runs/n3dv_$V/${S}_f$FRAMES
mkdir -p "$RUN"
printf '{"name": "n3dv_%s", "gt": "%s", "frames": %s, "kind": "llff"}\n' "$S" "$GT" "$FRAMES" > "$RUN/scene.json"
cd "$REPO" || exit 1
"$PY" tools/faltwerk_recipe.py --source images --scene "$RUN/scene.json" --out "$RUN" --cfg "$CFG" --py "$PY" > /dev/null || exit 1
nvidia-smi --query-gpu=name --format=csv,noheader > "$RUN/gpu.txt" 2>/dev/null
git -C "$REPO" rev-parse HEAD > "$RUN/code_rev.txt" 2>/dev/null
echo "$(date -Is) run $V $S ($FRAMES frames) -> $RUN"
bash "$RUN/recipe.sh"; rc=$?
echo "$(date -Is) recipe rc=$rc (log: $RUN/status)"
[ $rc = 0 ] || exit $rc
"$PY" benchmarks/n3dv/compare.py "$RUN/enc/eval.json" "$V" "$S" | tee "$RUN/compare.txt"
