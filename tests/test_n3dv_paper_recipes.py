"""N3DV paper-benchmark recipes (tools/recipes/n3dv_paper_*.json): constants, expected numbers, recipe generation.

The recipe files are complete recipe configs for tools/faltwerk_recipe.py --cfg; their constants are the ones recorded
by the six 300-frame benchmark runs of each paper version. These tests pin them, check that the expected means match
the per-scene numbers, and that a recipe generated with --cfg hands the SAME file to the encoder.
"""
import glob
import importlib.util
import json
import os
import statistics
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
REC = os.path.join(ROOT, 'tools', 'recipes')
SCENES = ['coffee_martini', 'cook_spinach', 'cut_roasted_beef', 'flame_salmon', 'flame_steak', 'sear_steak']
V03 = ('P15_EXPO_LEARN=1e-3 P15_NEARPRUNE=1.0 E7_K=5 E7_SOFT_KNOT0=1 E7_CURV=3e-5 E7_CURV_ATTRS=means,quats,scales,sh0 '
       'E7_GROW=0.0004 E7_L=32 E7_REFRESH=8 E7_ITS=15000 E7_SEED=0 E7_STATIC_LR=0.3')
MCMC = 'E7_MCMC=1 E7_MCMC_CAP_S0=0.85 E7_MCMC_NOISE_CLAMP=0.1 E7_MCMC_NOISE_RIGID=1 E7_BOUND=1e-3 E7_MCMC_AUTO_STD=0.25'
FAST1 = {'E7_FAST_SSIM=1', 'E7_PREFETCH=1', 'E7_PRE_CUT=1'}
SHAPE = {'E7_P61_ANISO=10', 'E7_P61_SMIN=0.2', 'E7_P61_ERANK=0.01', 'E7_P61_SHAPE_MCMC_ONLY=1'}
INIT10 = '--depth sparse --depth-w 0.05 --expo --near-prune 1.0 --scale-reg 0.01 --opa-reg 0.01'


def _r(v):
    return json.load(open(os.path.join(REC, f'n3dv_paper_{v}.json')))


def _env(c):
    return set(c['images']['train_env'].split())


def _std():
    return json.load(open(os.path.join(ROOT, 'tools', 'recipe_standard.json')))


def test_all_versions_present():
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(REC, 'n3dv_paper_*.json')))
    assert names == ['n3dv_paper_v0.3.json', 'n3dv_paper_v0.4.json', 'n3dv_paper_v0.5.json', 'n3dv_paper_v0.5_fast1.json']


def test_v03_constants():
    c = _r('v0.3')
    assert c['images']['train_env'] == V03 and c['images']['init'] == INIT10
    assert c['encode']['images'] == {}                          # 8-bit attribute grid (attr_levels default 255)


def test_v04_is_v03_plus_mcmc_rule():
    c = _r('v0.4')
    assert c['images']['train_env'] == V03 + ' ' + MCMC and c['images']['init'] == INIT10
    assert c['encode']['images'] == {} and c['encode']['common'] == _r('v0.3')['encode']['common']


def test_v05_fast1_is_v04_plus_p61_plus_fast1():
    c = _r('v0.5_fast1')
    want = (set((V03 + ' ' + MCMC).split()) - {'P15_NEARPRUNE=1.0'}) | {'P15_NEARPRUNE=0.8'} | FAST1 | SHAPE
    assert _env(c) == want
    assert c['images']['init'] == INIT10.replace('--near-prune 1.0', '--near-prune 0.8')
    assert c['encode']['images'] == {'attr_levels': 1020}


def test_v05_is_the_standard_recipe_with_the_fused_trainer():
    c, s = _r('v0.5'), _std()
    assert c['images']['train_env'] == s['images']['train_env'] and c['images']['init'] == s['images']['init']
    assert c['encode'] == {k: ({kk: vv for kk, vv in v.items() if not kk.startswith('_')} if isinstance(v, dict) else v)
                           for k, v in s['encode'].items() if not k.startswith('_')}
    assert _env(c) - _env(_r('v0.5_fast1')) == {'E7_FUSED_SSIM=1', 'E7_FUSED_STEP=1'}
    assert not _env(_r('v0.5_fast1')) - _env(c)
    assert c['_paper']['expected'] is None and 'fast1' in c['_paper']['expected_note']


def test_expected_numbers_and_means():
    for v, (psnr, mbit) in {'v0.3': (31.03, 44.35), 'v0.4': (31.07, 37.84), 'v0.5_fast1': (32.33, 41.93)}.items():
        p = _r(v)['_paper']
        assert sorted(p['expected']) == SCENES
        assert abs(p['mean']['psnr'] - psnr) < 0.006 and abs(p['mean']['mbit_s'] - mbit) < 0.006
        for k in ('psnr', 'mbit_s', 'lpips_vgg'):
            m = statistics.mean(p['expected'][s][k] for s in SCENES)
            assert abs(m - p['mean'][k]) < 0.01, (v, k, m, p['mean'][k])
        assert all(p['expected'][s]['gpu'] for s in SCENES)
    d = _r('v0.5_fast1')['_paper']['mean']['psnr'] - _r('v0.4')['_paper']['mean']['psnr']
    assert abs(d - 1.26) < 0.01                                  # the published v0.5 gain over v0.4


def _gen(tmp_path, cfg=None, name='x'):
    sc = {'name': name, 'gt': '/nonexistent/gt', 'frames': 300, 'kind': 'llff'}
    (tmp_path / f'{name}.json').write_text(json.dumps(sc))
    cmd = [sys.executable, os.path.join(ROOT, 'tools', 'faltwerk_recipe.py'), '--source', 'images', '--scene',
           str(tmp_path / f'{name}.json'), '--out', str(tmp_path / name)]
    if cfg:
        cmd += ['--cfg', cfg]
    subprocess.run(cmd, check=True, capture_output=True)
    return (tmp_path / name / 'recipe.sh').read_text()


def test_recipe_hands_the_cfg_to_the_encoder(tmp_path):
    for v in ('v0.3', 'v0.4', 'v0.5', 'v0.5_fast1'):
        sh = _gen(tmp_path, os.path.join(REC, f'n3dv_paper_{v}.json'), name=v.replace('.', ''))
        enc = [ln for ln in sh.split('\n') if 'encode.py' in ln]
        assert len(enc) == 1 and f'--cfg tools/recipes/n3dv_paper_{v}.json' in enc[0], enc
        assert _r(v)['images']['train_env'] in sh and _r(v)['images']['init'] in sh and 'E7_FRAMES=300' in sh
    std = _gen(tmp_path, name='std')
    assert '--cfg' not in std                                    # standard recipe: recipe.sh unchanged


def test_encoder_merges_the_recipe_constants():
    enc = next(p for p in (os.path.join(ROOT, 'train', 'recipe', 'encode.py'), os.path.join(ROOT, 'experiments', 'p44', 'encode.py'))
               if os.path.exists(p))
    spec = importlib.util.spec_from_file_location('_enc_for_test', enc)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.load_cfg(os.path.join(REC, 'n3dv_paper_v0.5.json'), 'images', [])['attr_levels'] == 1020
    assert 'attr_levels' not in m.load_cfg(os.path.join(REC, 'n3dv_paper_v0.4.json'), 'images', [])
