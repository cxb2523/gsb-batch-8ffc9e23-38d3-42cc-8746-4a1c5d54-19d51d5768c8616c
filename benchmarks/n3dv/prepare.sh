#!/usr/bin/env bash
# Prepare one Neural 3D Video scene for the benchmark (CPU + Docker, no GPU needed).
#
#   benchmarks/n3dv/prepare.sh <scene> [work dir] [frames]
#
# Input (download it yourself, CC BY-NC 4.0, research use, do not redistribute derived frames):
#   https://github.com/facebookresearch/Neural_3D_Video  -> release assets <scene>.zip
#   (benchmarks/n3dv/fetch.sh <work> <scene> downloads and unpacks them from that release)
#   unpack so that <work>/data/n3dv/<scene>/cam00.mp4 ... and <work>/data/n3dv/<scene>/poses_bounds.npy exist.
# Output: <work>/data/gt/n3dv_<scene>_1352/ (1352x1014 PNG frames f<t>/c<i>.png, cameras.json with cam00 = test,
#         colmap/ + init_points.npz from COLMAP on frame 0 of the train cameras). The recipe adds sparse_depth.npz.
set -euo pipefail
S=${1:?scene}; WORK=${2:-work}; FRAMES=${3:-300}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PY:-python3}
mkdir -p "$WORK"; WORK=$(cd "$WORK" && pwd)
[ -f "$WORK/data/n3dv/$S/poses_bounds.npy" ] || { echo "missing $WORK/data/n3dv/$S/poses_bounds.npy (download, see above)"; exit 1; }
cd "$REPO"
ROOT=$WORK "$PY" -u train/llff/prep_frames.py --scene "$S" --frames "$FRAMES" --jobs "${JOBS:-8}"
G=$WORK/data/gt/n3dv_${S}_1352
[ -f "$G/init_points.npz" ] || PY=$PY bash train/llff/colmap_init.sh "$G"
echo "ready: $G"
