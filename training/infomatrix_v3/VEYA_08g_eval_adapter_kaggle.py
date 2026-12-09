# VEYA 08g: final evaluation after the 08f adapter ablation.
# 1) 08d evaluation (validation-chosen ensemble, thresholds, CIs, ROC, UMAP) over ALL models:
#    effv2s / convnext / vit (08b, v4), rfdino224 / rfdino448 (08c, v5), effv2s_v5 / effv2s_ad (08f, v5).
# 2) Smartphone-adapter robustness: every model on the same test images clean vs through a fixed adapter
#    simulation (test_ad, test_ext_ad). Threshold of each model is chosen on CLEAN validation (sensitivity >= 0.87),
#    so the table shows how much a phone-like photo shifts the answer.
# 3) Grad-CAM slide (DR 0-4, glaucoma, cataract) from the consensus of three models.
# Kaggle, CPU is enough. Attach outputs of "VEYA 08e v5 preds eval", "VEYA 08f adapter ablation",
# "VEYA 08b train v4" (weights for Grad-CAM), "VEYA 08a data v4" and "VEYA 08a5 data v5" (images for Grad-CAM).
import os, sys, glob, json, time, shutil, tarfile, subprocess
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'umap-learn'], check=False)
if not os.path.exists('/tmp/vr'):
    subprocess.run(['git', 'clone', '--depth', '1', '-b', 'data-v4-08.12',
                    'https://github.com/ulacoder/veya-ai-model.git', '/tmp/vr'], check=True)
sys.path.insert(0, '/tmp/vr/training/veya_v2')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

T0 = time.time()
PD, OUT, DATA = '/tmp/preds_all', '/kaggle/working/r08g', '/tmp/veya_data'
for d in (PD, OUT, DATA):
    os.makedirs(d, exist_ok=True)
for pat in ['/kaggle/input/**/veya_out/preds/*.npz', '/kaggle/input/**/r08e/preds/*.npz']:
    for f in glob.glob(pat, recursive=True):
        name = os.path.basename(f)
        if name.startswith('ensemble_'):
            continue
        # 08e preds (merged with the v5 rows) win over the raw 08b preds of the same name
        shutil.copy(f, f'{PD}/{name}')
print('predictions:', sorted(os.listdir(PD)), flush=True)
lab_path = glob.glob('/kaggle/input/**/labels_v5.csv', recursive=True)[0]
env = dict(os.environ, VEYA_PREDS_DIR=PD, VEYA_EVAL_OUT=OUT, VEYA_LABELS=lab_path, MPLBACKEND='Agg')


def run(cmd, limit):
    try:
        subprocess.run(cmd, env=env, timeout=limit, check=False)
    except subprocess.TimeoutExpired:
        print(f'TIMEOUT after {limit}s:', cmd[-1][:80], flush=True)


run([sys.executable, '-u', '/tmp/vr/training/infomatrix_v3/VEYA_08d_eval_kaggle.py'], 1800)
print(f'08d part finished, {(time.time()-T0)/60:.0f} min', flush=True)

# ---------------------------------------------------------------- adapter robustness table
L = pd.read_csv(lab_path, low_memory=False).set_index('image_id')


def probs(P, k):
    if k == 'rdr':
        g = np.asarray(P['dr_grade'], np.float64)
        e = np.exp(g - g.max(1, keepdims=True)); e /= e.sum(1, keepdims=True)
        return e[:, 2:].sum(1)
    return 1 / (1 + np.exp(-np.asarray(P[k], np.float64)))


def labels_for(ids, k):
    if k == 'rdr':
        g = L.loc[ids, 'dr_grade'].values
        return np.where(g >= 0, (g >= 2).astype(int), -1)
    return L.loc[ids, k].values


def load(name):
    f = f'{PD}/{name}.npz'
    if not os.path.exists(f):
        return None
    P = dict(np.load(f, allow_pickle=True))
    P['image_id'] = np.array([str(i) for i in P['image_id']])
    return P


TASKS = ['dr', 'rdr', 'glaucoma', 'cataract']
NM = {'dr': 'DR (any)', 'rdr': 'Referable DR (>= 2)', 'glaucoma': 'Glaucoma', 'cataract': 'Cataract'}
models = sorted({os.path.basename(f)[:-len('_test_ext_ad.npz')] for f in glob.glob(f'{PD}/*_test_ext_ad.npz')})
A = {}
md = ['# 08g: smartphone-adapter robustness\n',
      'Same images, clean vs through a fixed simulation of the Veya adapter (smaller field of view, vignetting, '
      'LED glare, white balance, blur, noise, JPEG). Threshold per model chosen on CLEAN validation '
      '(sensitivity >= 0.87). AUC / sensitivity / specificity.\n']
for mm in models:
    V = load(f'{mm}_val')
    if V is None:
        continue
    A[mm] = {}
    for k in TASKS:
        yv = labels_for(V['image_id'], k); m = yv >= 0
        if m.sum() < 20 or yv[m].min() == yv[m].max():
            continue
        pv, yv = probs(V, k)[m], yv[m]
        ths = np.unique(pv)[::-1]
        thr = next((t for t in ths if (pv[yv == 1] >= t).mean() >= 0.87), float(ths[-1]))
        A[mm][k] = {'threshold': float(thr)}
        for s in ['test', 'test_ad', 'test_ext', 'test_ext_ad']:
            P = load(f'{mm}_{s}')
            if P is None:
                continue
            y = labels_for(P['image_id'], k); mt = y >= 0
            if mt.sum() < 20 or y[mt].min() == y[mt].max():
                continue
            p, y = probs(P, k)[mt], y[mt]
            A[mm][k][s] = {'n': int(len(y)), 'pos': int(y.sum()), 'auc': round(float(roc_auc_score(y, p)), 4),
                           'sens': round(float((p[y == 1] >= thr).mean()), 3),
                           'spec': round(float((p[y == 0] < thr).mean()), 3)}
json.dump(A, open(f'{OUT}/adapter_robustness_08g.json', 'w'), indent=1)
for s0, s1, title in [('test', 'test_ad', 'Internal test'), ('test_ext', 'test_ext_ad', 'External test (IDRiD DR, PAPILA glaucoma)')]:
    md.append(f'## {title}\n\n| Task | Model | clean AUC | adapter AUC | clean sens / spec | adapter sens / spec |\n|---|---|---|---|---|---|')
    for k in TASKS:
        for mm in models:
            r = A.get(mm, {}).get(k, {})
            if s0 in r and s1 in r:
                a, b = r[s0], r[s1]
                md.append(f"| {NM[k]} | {mm} | {a['auc']:.3f} | {b['auc']:.3f} | {a['sens']:.3f} / {a['spec']:.3f} | "
                          f"{b['sens']:.3f} / {b['spec']:.3f} |")
    md.append('')
open(f'{OUT}/ADAPTER_08g.md', 'w').write('\n'.join(md))
print('\n'.join(md), flush=True)

# ---------------------------------------------------------------- Grad-CAM slide
for t in sorted(glob.glob('/kaggle/input/**/img_*.tar', recursive=True)):
    with tarfile.open(t) as tar:
        tar.extractall(DATA)
print(f'images extracted, {(time.time()-T0)/60:.0f} min', flush=True)
GC = r"""
import os, sys, glob, numpy as np, pandas as pd, torch
sys.path.insert(0, '/tmp/vr/training/veya_v2')
import train as T, viz as V, brain as B
PD, OUT, DATA = os.environ['VEYA_PREDS_DIR'], os.environ['VEYA_EVAL_OUT'], '/tmp/veya_data'
L = pd.read_csv(os.environ['VEYA_LABELS'], low_memory=False)
models = {}
for key in ['effv2s_ad', 'convnext', 'vit']:
    f = glob.glob(f'/kaggle/input/**/models/{key}/best.pt', recursive=True)
    if not f and key == 'effv2s_ad':
        key, f = 'effv2s', glob.glob('/kaggle/input/**/models/effv2s/best.pt', recursive=True)
    if not f: continue
    ck = torch.load(f[0], map_location='cpu', weights_only=False)
    m = T.build_model(key, pretrained=False); m.load_state_dict(ck['model']); m.eval()
    models[key] = (m, ck['cfg']['size'])
print('Grad-CAM models:', list(models), flush=True)
P = {s: B.load_preds(PD, ['effv2s'], s)['effv2s'] for s in ['test', 'test_ext']}
ex = V.pick_examples(L, P, DATA)
V.gradcam_slide(models, ex, DATA, f'{OUT}/gradcam_slide.png', device='cpu')
print('Grad-CAM done', flush=True)
"""
open('/tmp/gc.py', 'w').write(GC)
run([sys.executable, '-u', '/tmp/gc.py'], 2400)
print(f'DONE 08g in {(time.time()-T0)/60:.0f} min')
