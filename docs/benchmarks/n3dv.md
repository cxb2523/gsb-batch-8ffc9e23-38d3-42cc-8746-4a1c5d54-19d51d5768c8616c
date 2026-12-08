# Neural 3D Video benchmark: recipes and expected numbers

This page lists the exact recipes behind the N3DV numbers of every Faltwerk paper version, one recipe file per version,
and how to reproduce them scene by scene. All numbers are measured on the **decoded** stream.

The repository contains no N3DV data. The dataset (Li et al., *Neural 3D Video Synthesis from Multi-view Video*, CVPR
2022) is licensed CC BY-NC 4.0: download it yourself from the authors' release
(<https://github.com/facebookresearch/Neural_3D_Video>), use it for research only and do not redistribute frames,
renders or models derived from it. The tables below are our own aggregate measurements.

## Protocol

Neural 3D Video, 6 scenes x 300 frames, 1352x1014; cam00 held out as the test camera, every other camera trained; metrics on the DECODED stream (Python reference decoder), mean over the 300 test frames of cam00, near plane 0.9 x min camera near as in training; PSNR on the full frame, SSIM, LPIPS (lpips package v0.1, VGG and AlexNet); Mbit/s = ALL bytes of the stream (headers, key and start sections) at 30 fps; 1 MB = 10^6 bytes.

Same split as 3DGStream, HiCoM and 4DGC. Every scene is trained with seed 0 from scratch (frame-0 init with
sparse COLMAP depth, then 10 warm-started sections of 32 frames / the last one shorter), encoded with the standard
encoder and decoded with the Python reference decoder (`codec/falt.py`, bit-exact with the WebGPU player).

## Versions

| Version | Recipe file | What it adds | Trainer | PSNR dB | SSIM | LPIPS (VGG) | Mbit/s |
|---|---|---|---|---|---|---|---|
| paper v0.3 | `tools/recipes/n3dv_paper_v0.3.json` | standard recipe: curves with 5 knots per 32-frame section, error-driven densification, frame-0 init with sparse depth and per-camera exposure, near-prune 1.0, clean standard encode | reference | 31.03 | 0.9381 | 0.1999 | 44.35 |
| paper v0.4 | `tools/recipes/n3dv_paper_v0.4.json` | rate-bound 3DGS-MCMC per section + motion switch | reference | 31.07 | 0.9389 | 0.1995 | 37.84 |
| v0.5 (as measured) | `tools/recipes/n3dv_paper_v0.5_fast1.json` | near-prune 0.8, shape penalty in the MCMC branch, finer encoder attribute grid (attr_levels 1020) | fast1 | 32.33 | 0.9468 | 0.1873 | 41.93 |
| v0.5 (standard) | `tools/recipes/n3dv_paper_v0.5.json` = `tools/recipe_standard.json` | same constants as above | fused1 | see note | | | |

v0.5 against v0.4: +1.26 dB PSNR, -0.0122 LPIPS (VGG),
+10.8 % rate. v0.4 against v0.3: +0.04 dB,
-14.7 % rate.

**Which trainer produced the v0.5 numbers.** The six v0.5 runs were trained with the **fast1** trainer
(`E7_FAST_SSIM=1 E7_PREFETCH=1 E7_PRE_CUT=1`: the reference loss with a cached separable SSIM window, GT prefetch and a
cut pre-pass). The standard trainer since then is **fused1** (fast1 + `E7_FUSED_SSIM=1 E7_FUSED_STEP=1`: fused Triton
L1+SSIM kernel and fused curve/MCMC step, value and gradient checked against the reference). To recompute the published
v0.5 table exactly, use `v0.5_fast1`; `v0.5` is the recipe for new work. No own 6-scene x 300-frame run with fused1: the published v0.5 numbers were trained with fast1 (n3dv_paper_v0.5_fast1.json). Paired check fused1 vs the reference trainer (same seed, same GPU, validation camera cam06 held out of training, decoded): sear_steak +0.11 dB (RTX 3090, 2 seeds) / +0.07 dB (RTX 3500 Ada Laptop GPU), flame_steak -0.01 dB (RTX 3090, 2 seeds) / -0.12 dB (RTX 3500 Ada, 1 seed), flame_steak cam00 -0.11 dB (RTX 3090, 2 seeds; seed spread there 0.22 dB), rate +0.7 % / -1.4 %. Expect the fast1 table within about +-0.1-0.2 dB per scene; training is 1.86-2.10x faster than the reference trainer on an RTX 3090.

The recipe constants of each version (training environment, init flags, encoder constants) are the ones recorded by its
six benchmark runs; they are identical for all six scenes of a version (no per-scene values). The trainer switches that
later versions added default to off, so the current trainer runs the older recipes unchanged; we have not re-run v0.3 /
v0.4 with the current code, expect run-to-run differences of about 0.1-0.2 dB per scene (seed, GPU model, driver).

## Reproduce

Requirements: Linux, a CUDA GPU (the tables were produced on an RTX 3090 24 GB and an RTX 3500 Ada Generation Laptop GPU
12 GB; 12 GB is enough), about 15 GB RAM, Python >= 3.10 with `pip install -r requirements-train.txt` (torch 2.4,
gsplat 1.5.3, lpips; the fused1 kernel needs the Triton that ships with torch on Linux and falls back to the reference
loss without it), Docker for COLMAP, and about 15 GB of disk per scene (videos 1-2 GB, extracted frames about 7 GB, the run a few GB).

```bash
# 1. data (once per scene): download from the official release, extract 1352x1014 frames, COLMAP frame-0 points
bash benchmarks/n3dv/fetch.sh work flame_steak
bash benchmarks/n3dv/prepare.sh flame_steak work

# 2. one command per scene and version: train -> encode -> decode -> evaluate cam00 -> compare with the table
PY=python3 bash benchmarks/n3dv/run_scene.sh v0.5_fast1 flame_steak work
```

Scenes: `coffee_martini`, `cook_spinach`, `cut_roasted_beef`, `flame_salmon` (the first 300-frame segment,
`flame_salmon_1` in the release), `flame_steak`, `sear_steak`. Versions: `v0.3`, `v0.4`, `v0.5_fast1`, `v0.5`.

`run_scene.sh` writes the scene file, calls `tools/faltwerk_recipe.py --source images --cfg
tools/recipes/n3dv_paper_<version>.json`, runs the generated `recipe.sh` (every command spelled out: sparse depth,
`train/llff/p15_init.py`, `train/llff/n3dv_train.py`, `train/recipe/encode.py`, `train/llff/n3dv_eval.py`,
`train/llff/n3dv_lpips.py`, `train/llff/n3dv_rw.py`) and prints measured against expected values
(`benchmarks/n3dv/compare.py`). Results: `work/runs/n3dv_<version>/<scene>/enc/eval.json` (metrics),
`enc/falt/` (the stream, playable in the viewer), `recipe.json` (every constant). Repeating the command skips finished
stages.

Quick check without the full run (one 32-frame section; numbers not comparable with the tables, the rate of a 32-frame
stream is dominated by its key section): `FRAMES=32 bash benchmarks/n3dv/run_scene.sh v0.5 flame_steak work`. Measured
on an RTX 3090 with fused1: 22 min (sparse depth and init 3.5 min, the section with its MCMC pre-pass 16 min, encode,
decode and evaluation 2 min), decoded cam00 34.98 dB, LPIPS (VGG) 0.177.

Time: training dominates. One scene with the reference trainer took 3.8-5.5 h on an RTX 3090 (v0.3); fast1 took
2.6-3.1 h on an RTX 3090 and 4.6-4.7 h on the RTX 3500 Ada laptop GPU; fused1 trains 1.86-2.10x faster than the
reference trainer. Encoding takes 5-11 min, the Python decode + evaluation of 300 frames about 10-20 min.

## Per-scene results

### paper v0.3 (`tools/recipes/n3dv_paper_v0.3.json`, reference trainer)

| Scene | PSNR dB | SSIM | LPIPS (VGG) | LPIPS (Alex) | Mbit/s | MB/frame | GPU | train h |
|---|---|---|---|---|---|---|---|---|
| coffee_martini | 27.35 | 0.9048 | 0.2169 | 0.1174 | 62.84 | 0.2618 | RTX 3090 (24 GB) | 4.5 |
| cook_spinach | 32.50 | 0.9491 | 0.2010 | 0.0844 | 39.27 | 0.1636 | RTX 3090 (24 GB) | 5.5 |
| cut_roasted_beef | 32.30 | 0.9499 | 0.2019 | 0.0863 | 37.95 | 0.1581 | RTX 3090 (24 GB) | 5.4 |
| flame_salmon | 28.06 | 0.9104 | 0.2056 | 0.1073 | 58.46 | 0.2436 | RTX 3090 (24 GB) | 4.4 |
| flame_steak | 33.00 | 0.9558 | 0.1870 | 0.0738 | 35.41 | 0.1476 | RTX 3090 (24 GB) | 3.8 |
| sear_steak | 32.98 | 0.9585 | 0.1874 | 0.0713 | 32.16 | 0.1340 | RTX 3090 (24 GB) | 5.2 |
| **mean** | **31.03** | 0.9381 | 0.1999 | 0.0901 | **44.35** | 0.1848 | | |

### paper v0.4 (`tools/recipes/n3dv_paper_v0.4.json`, reference trainer)

| Scene | PSNR dB | SSIM | LPIPS (VGG) | LPIPS (Alex) | Mbit/s | MB/frame | GPU | train h |
|---|---|---|---|---|---|---|---|---|
| coffee_martini | 27.52 | 0.9049 | 0.2122 | 0.1142 | 52.75 | 0.2198 | RTX 3090 (24 GB), shared with 1 other training | 11.3 |
| cook_spinach | 32.37 | 0.9490 | 0.2032 | 0.0905 | 33.86 | 0.1411 | RTX 3090 (24 GB), shared with 1 other training | 10.0 |
| cut_roasted_beef | 32.35 | 0.9508 | 0.2000 | 0.0870 | 32.99 | 0.1375 | RTX 3500 Ada Generation Laptop GPU (12 GB) | 8.3 |
| flame_salmon | 28.09 | 0.9131 | 0.1992 | 0.1033 | 48.40 | 0.2017 | RTX 3090 (24 GB), shared with 1 other training | 10.8 |
| flame_steak | 32.87 | 0.9559 | 0.1910 | 0.0787 | 29.75 | 0.1240 | RTX 3500 Ada Generation Laptop GPU (12 GB) | 8.1 |
| sear_steak | 33.23 | 0.9595 | 0.1915 | 0.0756 | 29.27 | 0.1220 | RTX 3090 (24 GB), shared with 1 other training | 9.6 |
| **mean** | **31.07** | 0.9389 | 0.1995 | 0.0916 | **37.84** | 0.1577 | | |

Four of these runs shared their GPU with a second training, which roughly doubles the wall time but does not change the
result.

### v0.5 (`tools/recipes/n3dv_paper_v0.5_fast1.json`, fast1 trainer)

| Scene | PSNR dB | SSIM | LPIPS (VGG) | LPIPS (Alex) | Mbit/s | MB/frame | GPU | train h |
|---|---|---|---|---|---|---|---|---|
| coffee_martini | 28.09 | 0.9132 | 0.2007 | 0.1090 | 56.59 | 0.2358 | RTX 3090 (24 GB) | 3.1 |
| cook_spinach | 33.68 | 0.9574 | 0.1914 | 0.0814 | 37.17 | 0.1549 | RTX 3090 (24 GB) | 2.6 |
| cut_roasted_beef | 34.63 | 0.9605 | 0.1858 | 0.0777 | 36.71 | 0.1530 | RTX 3500 Ada Generation Laptop GPU (12 GB) | 4.7 |
| flame_salmon | 28.55 | 0.9205 | 0.1892 | 0.1015 | 53.00 | 0.2208 | RTX 3090 (24 GB) | 3.0 |
| flame_steak | 34.47 | 0.9640 | 0.1775 | 0.0678 | 34.27 | 0.1428 | RTX 3500 Ada Generation Laptop GPU (12 GB) | 4.7 |
| sear_steak | 34.56 | 0.9652 | 0.1794 | 0.0682 | 33.83 | 0.1410 | RTX 3500 Ada Generation Laptop GPU (12 GB) | 4.6 |
| **mean** | **32.33** | 0.9468 | 0.1873 | 0.0843 | **41.93** | 0.1747 | | |

## Notes

- **Rate** counts every byte of the stream, including the start section with the key frame (frames 0-31); MB/frame =
  all bytes / 300. Methods that store the first frame separately report lower per-frame rates.
- **PSNR** is the mean over the 300 per-frame PSNR values of cam00 on the full 1352x1014 frame (no masking, no colour
  correction). LPIPS uses the `lpips` package (v0.1 weights) with VGG and AlexNet backbones.
- **Near plane.** Training and evaluation cull splats closer than 0.9 x the smallest camera near bound of the LLFF
  poses; evaluating without it loses several dB (splats in front of the test camera).
- **Seeds and devices.** All tables use seed 0. Seed-to-seed spread on these scenes is about 0.1-0.2 dB on the held-out
  camera; RTX 3090 against RTX 3500 Ada about 0.05-0.1 dB.
- Comparisons with other methods are not part of this page; quote their published numbers with citation and match
  rates before comparing.
