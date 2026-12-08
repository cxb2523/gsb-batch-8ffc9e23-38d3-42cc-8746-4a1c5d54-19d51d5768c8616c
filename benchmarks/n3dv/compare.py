#!/usr/bin/env python3
"""Compare a finished N3DV benchmark run with the published numbers of its paper version.

  python benchmarks/n3dv/compare.py <run>/enc/eval.json <version> <scene> [--json out.json]

Prints measured vs expected PSNR / SSIM / LPIPS (VGG, AlexNet) / Mbit/s of the decoded stream on cam00. Expected values
come from tools/recipes/n3dv_paper_<version>.json (_paper.expected; v0.5 has none of its own: the fast1 numbers are
shown as the reference). Run-to-run spread of the trainer (seed, GPU model, driver) is about +-0.1-0.2 dB PSNR and a few
percent of rate per scene; a short smoke run (FRAMES < 300) is not comparable and only checked for finite values.
"""
import argparse, json, math, os, sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('eval_json'); ap.add_argument('version'); ap.add_argument('scene')
    ap.add_argument('--json', default=None)
    a = ap.parse_args()
    ev = json.load(open(a.eval_json))
    meas = {'psnr': ev.get('mean_psnr'), 'ssim': ev.get('mean_ssim'), 'lpips_vgg': ev.get('mean_lpips_vgg'),
            'lpips_alex': ev.get('mean_lpips_alex', ev.get('mean_lpips')), 'mbit_s': ev.get('mbit_s'),
            'frames': ev.get('frames')}
    ref_v = a.version
    rec = json.load(open(os.path.join(REPO, 'tools', 'recipes', f'n3dv_paper_{ref_v}.json')))['_paper']
    if rec.get('expected') is None:                    # v0.5 (fused1): reference = the fast1 table
        ref_v = a.version + '_fast1'
        rec = json.load(open(os.path.join(REPO, 'tools', 'recipes', f'n3dv_paper_{ref_v}.json')))['_paper']
    exp = rec['expected'][a.scene]
    finite = all(isinstance(v, (int, float)) and math.isfinite(v) for k, v in meas.items() if k != 'frames' and v is not None)
    print(f'{a.scene} {a.version}: decoded cam00, {meas["frames"]} frames (reference: {ref_v}, {exp["gpu"]})')
    print(f'{"metric":12s} {"measured":>10s} {"expected":>10s} {"delta":>9s}')
    for k in ('psnr', 'ssim', 'lpips_vgg', 'lpips_alex', 'mbit_s'):
        m, e = meas[k], exp.get(k)
        d = f'{m - e:+.4f}' if isinstance(m, (int, float)) and isinstance(e, (int, float)) else '-'
        print(f'{k:12s} {m if m is not None else "-":>10} {e if e is not None else "-":>10} {d:>9s}')
    if meas['frames'] != 300:
        print('NOTE: not a 300-frame protocol run - the expected values do not apply (smoke test)')
    print('finite metrics:', finite)
    if a.json:
        json.dump({'measured': meas, 'expected': exp, 'reference': ref_v, 'finite': finite}, open(a.json, 'w'), indent=1)
    sys.exit(0 if finite and meas['psnr'] is not None else 1)


if __name__ == '__main__':
    main()
