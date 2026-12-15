# VEYA 08h: build the new LIVE bundle for the platform (Render, ~512 MB RAM) from the December models.
# Same design as the live v3 bundle, only the three full-image networks are replaced:
#   effv2s  <- EfficientNetV2-S trained on v5 WITH the smartphone-adapter simulation (08f, effv2s_ad)
#   convnext <- ConvNeXt-Small trained on v4 (08b)      vit <- ViT-B/14 DINOv2 trained on v4 (08b)
# DR and cataract = mean of the 3; glaucoma = equal mean of 4 votes (3 + optic-disc close-up model, unchanged).
# The choice of networks is fixed before looking at any test number (light enough for the server, adapter-robust).
# Thresholds and doubt zones: validation only (brain.best_threshold / brain.doubt_zone, as in 06e).
# Then: ONNX export (convnext int8, vit fp32, as before), a check that the ONNX server pipeline gives the same
# answers as PyTorch, and test / external / simulated-adapter numbers for the report.
# Kaggle, CPU. Attach outputs of 08a, 08a5 (images), 08b (convnext, vit), 08e (merged predictions), 08f (effv2s_ad).
import os, sys, glob, json, time, shutil, tarfile, subprocess
os.environ.setdefault('ORT_THREADS', str(os.cpu_count() or 4))  # all cores for the disc model and the parity check
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'onnx', 'onnxruntime==1.20.1', 'fastapi', 'timm'], check=False)
for repo, branch, d in [('veya-ai-model', 'master', '/tmp/vm'), ('veya-ai-model', 'data-v4-08.12', '/tmp/vr')]:
    if not os.path.exists(d):
        subprocess.run(['git', 'clone', '--depth', '1', '-b', branch, f'https://github.com/ulacoder/{repo}.git', d], check=True)
# the master clone gets the training code of the branch (same network classes, new model keys)
shutil.copy('/tmp/vr/training/veya_v2/train.py', '/tmp/vm/training/veya_v2/train.py')
shutil.copy('/tmp/vr/training/veya_v2/brain.py', '/tmp/vm/training/veya_v2/brain.py')
sys.path[:0] = ['/tmp/vm', '/tmp/vm/training/veya_v2']
os.chdir('/tmp/vm')
import numpy as np, pandas as pd, torch
from PIL import Image
from sklearn.metrics import roc_auc_score
import brain as B

T0 = time.time()
OUT, DATA, PD = '/kaggle/working/r08h', '/tmp/veya_data', '/tmp/preds_all'
for d in (OUT, DATA, PD):
    os.makedirs(d, exist_ok=True)
log = lambda *a: print(f'[{(time.time()-T0)/60:4.0f} min]', *a, flush=True)
for pat in ['/kaggle/input/**/veya_out/preds/*.npz', '/kaggle/input/**/r08e/preds/*.npz']:
    for f in glob.glob(pat, recursive=True):
        if not os.path.basename(f).startswith('ensemble_'):
            shutil.copy(f, PD)
L = pd.read_csv(glob.glob('/kaggle/input/**/labels_v5.csv', recursive=True)[0], low_memory=False).set_index('image_id')
LIVE = {'effv2s': 'effv2s_ad', 'convnext': 'convnext', 'vit': 'vit'}   # key in the bundle -> trained model


def load(name):
    f = f'{PD}/{name}.npz'
    if not os.path.exists(f):
        return None
    P = dict(np.load(f, allow_pickle=True))
    P['image_id'] = np.array([str(i) for i in P['image_id']])
    return P


def mean_probs(split, members):
    Ps = [load(f'{m}_{split}') for m in members]
    if any(P is None for P in Ps):
        return None, None
    ids = sorted(set.intersection(*[set(P['image_id']) for P in Ps]))
    out = {}
    for k in ['dr', 'glaucoma', 'cataract']:
        out[k] = np.mean([1 / (1 + np.exp(-P[k][pd.Index(P['image_id']).get_indexer(ids)])) for P in Ps], 0)
    return np.array(ids), out


def labels(ids, k):
    return L.loc[ids, k].values.astype(int)


SETS = {'live_v3_design_new_models': list(LIVE.values()),
        'same_without_adapter_sim': ['effv2s_v5', 'convnext', 'vit'],
        'old_effv2s_v4': ['effv2s', 'convnext', 'vit']}
R = {'live': LIVE, 'sets': {}}
for name, members in SETS.items():
    R['sets'][name] = {}
    for sp in ['val', 'test', 'test_ext', 'test_ad', 'test_ext_ad']:
        ids, P = mean_probs(sp, members)
        if ids is None:
            continue
        R['sets'][name][sp] = {}
        for k in ['dr', 'glaucoma', 'cataract']:
            y = labels(ids, k); m = y >= 0
            if m.sum() >= 20 and 0 < y[m].sum() < m.sum():
                R['sets'][name][sp][k] = round(float(roc_auc_score(y[m], P[k][m])), 4)
    log(name, json.dumps(R['sets'][name]))

# ---------------------------------------------------------------- images (for the disc model and the parity check)
for t in sorted(glob.glob('/kaggle/input/**/img_*.tar', recursive=True)):
    with tarfile.open(t) as tar:
        tar.extractall(DATA)
log('images extracted')
import disc as disc_mod
DM = disc_mod.DiscModel(__import__('pathlib').Path('/tmp/vm/model_bundle/ensemble'))


def disc_votes(ids):
    v = []
    for n, i in enumerate(ids):
        if n % 500 == 0:
            log(f'disc model {n}/{len(ids)}')
        try:
            v.append(float(DM.predict(Image.open(os.path.join(DATA, L.loc[i, 'path'])).convert('RGB'))['glaucoma']))
        except Exception:
            v.append(np.nan)
    return np.array(v)


# thresholds on validation: DR, cataract = mean of 3; glaucoma = mean of 4 on a random val sample (disc model is slow on CPU)
ids_v, Pv = mean_probs('val', list(LIVE.values()))
TH, ZN = {}, {}
for k in ['dr', 'cataract']:
    y = labels(ids_v, k); m = y >= 0
    TH[k] = B.best_threshold(y[m], Pv[k][m]); ZN[k] = list(B.doubt_zone(y[m], Pv[k][m], TH[k]))
yg = labels(ids_v, 'glaucoma'); mg = np.where(yg >= 0)[0]
rng = np.random.default_rng(0)
samp = rng.choice(mg, min(3000, len(mg)), replace=False)
dv = disc_votes(ids_v[samp]); ok = ~np.isnan(dv)
p4 = (3 * Pv['glaucoma'][samp][ok] + dv[ok]) / 4; y4 = yg[samp][ok]
TH['glaucoma'] = B.best_threshold(y4, p4); ZN['glaucoma'] = list(B.doubt_zone(y4, p4, TH['glaucoma']))
p3 = Pv['glaucoma'][mg]; y3 = yg[mg]
TH3 = B.best_threshold(y3, p3); ZN3 = list(B.doubt_zone(y3, p3, TH3))
log('thresholds', TH, ZN, 'mean3 glaucoma', TH3, ZN3, f'disc votes on {ok.sum()} val images')
R['thresholds'], R['doubt_zones'] = TH, ZN


def report(split, with_disc=True):
    ids, P = mean_probs(split, list(LIVE.values()))
    if ids is None:
        return None
    res = {}
    for k in ['dr', 'glaucoma', 'cataract']:
        y = labels(ids, k); m = np.where(y >= 0)[0]
        if len(m) < 20 or y[m].min() == y[m].max():
            continue
        p = P[k][m]
        if k == 'glaucoma' and with_disc:
            d = disc_votes(ids[m]); ok = ~np.isnan(d)
            p, m = (3 * p[ok] + d[ok]) / 4, m[ok]
        th, zn = (TH3, ZN3) if (k == 'glaucoma' and not with_disc) else (TH[k], ZN[k])
        res[k] = B.disease_report(y[m], p, th, zn)
    return res


for sp in ['test_ext', 'test_ext_ad']:
    R[f'live_{sp}'] = report(sp, with_disc=(sp == 'test_ext'))   # simulated-adapter images exist only as predictions
    log(sp, json.dumps(R[f'live_{sp}']))
R['live_test'] = report('test', with_disc=False)  # internal test is large: glaucoma here = mean of 3 with its own threshold
log('test', json.dumps(R['live_test']))

# ---------------------------------------------------------------- ONNX export (same code as tools/export_ensemble.py)
sys.path.insert(0, '/tmp/vm/tools')
import export_ensemble as X
ckpt = {k: glob.glob(f'/kaggle/input/**/models/{m}/best.pt', recursive=True)[0] for k, m in LIVE.items()}
models = []
for k in ['effv2s', 'convnext', 'vit']:
    ck = torch.load(ckpt[k], map_location='cpu', weights_only=False)
    models.append(X.export_model(k, ck, quantize=k in X.QUANTIZE))
    log('exported', k, ckpt[k])
E = '/tmp/vm/model_bundle/ensemble'
cfg = json.load(open(f'{E}/ensemble.json'))
cfg.update(model_name='veya-v4-mean-ensemble-disc', models=models, thresholds=TH, doubt_zones=ZN,
           mean3_glaucoma_threshold=TH3, mean3_glaucoma_doubt_zone=ZN3)
cfg['metrics'] = {'source': 'Kaggle notebook VEYA 08h (December 2026)',
                  'external_test_idrid_papila': R['live_test_ext'], 'internal_test': R['live_test'],
                  'external_simulated_adapter': R['live_test_ext_ad'], 'auc_by_set': R['sets']}
cfg['decision_note'] = ('DR and cataract = mean of 3 full-image models: EfficientNetV2-S trained on 236k images with a '
                        'smartphone-adapter simulation (08f), ConvNeXt-Small and ViT-B/14 DINOv2 trained on 222k images (08b). '
                        'Glaucoma = equal mean of 4 votes (the 3 models + the optic-disc close-up model, unchanged from v3). '
                        'Thresholds and doubt zones chosen on validation only (glaucoma: random 3000 validation images, '
                        'because the disc model is slow on CPU). Notebook 08h.')
json.dump(cfg, open(f'{E}/ensemble.json', 'w'), ensure_ascii=False, indent=1)

# ---------------------------------------------------------------- parity: the server pipeline vs PyTorch predictions
import ensemble as ens, main as M
EN = ens.Ensemble(__import__('pathlib').Path(E), M.crop_fundus)
ids_e, Pe = mean_probs('test_ext', list(LIVE.values()))
pick = rng.choice(len(ids_e), min(150, len(ids_e)), replace=False)
diff = {k: [] for k in ['dr', 'cataract']}
try:
    for j in pick:
        # Ensemble.predict -> (outputs, cam image, members); outputs['dr'] / ['cataract'] = mean of the 3 networks
        out, _, members = EN.predict(Image.open(os.path.join(DATA, L.loc[ids_e[j], 'path'])).convert('RGB'))
        for k in diff:
            diff[k].append(abs(float(out[k][0]) - Pe[k][j]))
    R['parity_server_vs_pytorch'] = {k: {'mean_abs': round(float(np.mean(v)), 4), 'p95_abs': round(float(np.percentile(v, 95)), 4)}
                                     for k, v in diff.items()}
except Exception as e:  # the bundle is still written below
    R['parity_server_vs_pytorch'] = f'failed: {type(e).__name__}: {e}'
log('parity', R['parity_server_vs_pytorch'])

# ---------------------------------------------------------------- bundle for GitHub (files < 95 MB)
B_OUT = f'{OUT}/ensemble'
os.makedirs(B_OUT, exist_ok=True)
for f in glob.glob(f'{E}/*'):
    name = os.path.basename(f)
    if name.endswith('.weights') and os.path.getsize(f) > 95 * 2**20:
        with open(f, 'rb') as src:
            i = 0
            while True:
                chunk = src.read(90 * 2**20)
                if not chunk:
                    break
                open(f'{B_OUT}/{name}.part-{i}', 'wb').write(chunk); i += 1
    elif not name.startswith('vit.weights.part-'):
        shutil.copy(f, B_OUT)
json.dump(R, open(f'{OUT}/results_08h.json', 'w'), indent=1, default=float)
for f in sorted(os.listdir(B_OUT)):
    print(f'{f:32s} {os.path.getsize(f"{B_OUT}/{f}")/2**20:7.1f} MB')
log('DONE 08h')
