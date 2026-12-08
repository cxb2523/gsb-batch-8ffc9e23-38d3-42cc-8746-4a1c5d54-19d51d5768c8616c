#!/usr/bin/env bash
# Download Neural 3D Video scenes (Li et al., CVPR 2022) from the authors' official GitHub release
# https://github.com/facebookresearch/Neural_3D_Video  into <work>/data/n3dv/<scene>/.
# Dataset licence CC BY-NC 4.0: research / non-commercial use; do not redistribute the data or anything derived from it
# (frames, renders, trained models). Nothing of the dataset is part of this repository.
#
#   benchmarks/n3dv/fetch.sh <work dir> <scene> [<scene> ...]
#   e.g. benchmarks/n3dv/fetch.sh work flame_steak sear_steak
# Needs curl, unzip and (flame_salmon only) zip. flame_salmon is released as a split zip (flame_salmon_1_split.z01..z03 +
# .zip = the first 300-frame segment) and is stored here as flame_salmon.
set -uo pipefail
WORK=${1:?work dir}; shift
B=https://github.com/facebookresearch/Neural_3D_Video/releases/download/v1.0
mkdir -p "$WORK/data/n3dv"; cd "$WORK/data/n3dv" || exit 1
rc=0
for s in "$@"; do
  if [ -f "$s/poses_bounds.npy" ]; then echo "$s present"; continue; fi
  if [ "$s" = flame_salmon ]; then
    mkdir -p _fs && (cd _fs && for p in z01 z02 z03 zip; do curl -fsSL --retry 3 -O "$B/flame_salmon_1_split.$p" || exit 1; done \
      && zip -s 0 flame_salmon_1_split.zip --out all.zip > /dev/null && mkdir -p ../flame_salmon && cd ../flame_salmon \
      && unzip -q -o ../_fs/all.zip && if [ -d flame_salmon_1 ]; then mv flame_salmon_1/* . && rmdir flame_salmon_1; fi) \
      && rm -rf _fs && echo "$s ok" || { echo "$s FAILED"; rc=1; }
    continue
  fi
  if curl -fsSL --retry 3 -o "$s.zip" "$B/$s.zip" && mkdir -p "$s" \
     && (cd "$s" && unzip -q -o "../$s.zip" && if [ -d "$s" ]; then mv "$s"/* . && rmdir "$s"; fi) && rm -f "$s.zip"; then
    echo "$s ok"
  else
    echo "$s FAILED"; rc=1
  fi
done
exit $rc
