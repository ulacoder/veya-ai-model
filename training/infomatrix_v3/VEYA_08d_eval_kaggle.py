# VEYA 08d: honest evaluation of every model from 08b (v4) and 08c (v5) + the ensemble, and figures for the jury.
# Kaggle, CPU is enough (only stored predictions are used). Attach the outputs of
# "VEYA 08b train v4", "VEYA 08c retfound dino" and "VEYA 08a5 data v5" (labels_v5.csv).
# Rules fixed before looking at test / external numbers:
#   * models join a disease's ensemble by forward selection on internal VALIDATION only;
#   * thresholds are chosen on VALIDATION (sensitivity >= 0.87, the IDx-DR pivotal-trial level for referable DR);
#   * test and external (IDRiD for DR, PAPILA for glaucoma) are only reported, never used to decide.
# Output (/kaggle/working/r08d): results_08d.json, RESULTS_08d.md, roc_test.png, roc_test_ext.png, umap_test.png.
import os, sys, glob, json, shutil, subprocess
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'umap-learn'], check=False)
if not os.path.exists('/tmp/vr'):
    subprocess.run(['git', 'clone', '--depth', '1', '-b', 'data-v4-08.12',
                    'https://github.com/ulacoder/veya-ai-model.git', '/tmp/vr'], check=True)
sys.path.insert(0, '/tmp/vr/training/veya_v2')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import brain as B, viz as V

OUT = os.environ.get('VEYA_EVAL_OUT', '/kaggle/working/r08d')
PD = '/tmp/preds'
os.makedirs(OUT, exist_ok=True); os.makedirs(PD, exist_ok=True)
if os.environ.get('VEYA_PREDS_DIR'):
    PD = os.environ['VEYA_PREDS_DIR']  # predictions already merged by 08e
else:
    for f in glob.glob('/kaggle/input/**/preds/*.npz', recursive=True):
        shutil.copy(f, PD)
models = sorted({os.path.basename(f).rsplit('_', 1)[0].replace('_test', '') for f in glob.glob(f'{PD}/*_val.npz')})
print('models with predictions:', models, flush=True)
lab = pd.read_csv(os.environ.get('VEYA_LABELS') or glob.glob('/kaggle/input/**/labels_v5.csv', recursive=True)[0], low_memory=False)
L = lab.set_index('image_id')
rng = np.random.default_rng(0)
SENS_TARGET = 0.87


def probs(P, k):
    if k == 'rdr':
        g = np.asarray(P['dr_grade'], np.float64)
        e = np.exp(g - g.max(1, keepdims=True)); e /= e.sum(1, keepdims=True)
        return e[:, 2:].sum(1)
    return B.sigmoid(np.asarray(P[k], np.float64))


def labels_for(ids, k):
    if k == 'rdr':
        g = L.loc[ids, 'dr_grade'].values
        return np.where(g >= 0, (g >= 2).astype(int), -1)
    return L.loc[ids, k].values


def auc_ci(y, p, n=1000):
    a = roc_auc_score(y, p)
    idx = np.arange(len(y)); bs = []
    for _ in range(n):
        i = rng.choice(idx, len(idx))
        if 0 < y[i].sum() < len(i):
            bs.append(roc_auc_score(y[i], p[i]))
    return round(float(a), 4), [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def wilson(k, n):
    if n == 0:
        return [None, None]
    z = 1.96; p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(c - h), 3), round(float(c + h), 3)]


SPLITS = ['val', 'test', 'test_ext']
P = {s: B.load_preds(PD, models, s) for s in SPLITS}
R = {'models': models, 'per_model': {}, 'ensemble': {}}
for s in SPLITS:
    ids = [str(i) for i in P[s][models[0]]['image_id']]
    R['per_model'][s] = {'n_common': len(ids)}
    for k in ['dr', 'rdr', 'glaucoma', 'cataract']:
        y = labels_for(ids, k); m = y >= 0
        if m.sum() < 20 or y[m].min() == y[m].max():
            continue
        R['per_model'][s][k] = {'n': int(m.sum()), 'pos': int(y[m].sum())}
        for mm in models:
            R['per_model'][s][k][mm] = auc_ci(y[m], probs(P[s][mm], k)[m])

# forward selection on validation
ids_v = [str(i) for i in P['val'][models[0]]['image_id']]
for k in ['dr', 'rdr', 'glaucoma', 'cataract']:
    y = labels_for(ids_v, k); m = y >= 0
    pv = {mm: probs(P['val'][mm], k)[m] for mm in models}
    sel = [max(models, key=lambda mm: roc_auc_score(y[m], pv[mm]))]
    best = roc_auc_score(y[m], pv[sel[0]])
    improved = True
    while improved:
        improved = False
        for mm in models:
            if mm in sel:
                continue
            a = roc_auc_score(y[m], np.mean([pv[x] for x in sel + [mm]], 0))
            if a >= best + 0.001:
                best, cand, improved = a, mm, True
        if improved:
            sel.append(cand)
    # threshold on validation: highest threshold with sensitivity >= target
    pe = np.mean([pv[x] for x in sel], 0)
    yy = y[m]
    ths = np.unique(pe)[::-1]
    thr = next((t for t in ths if (pe[yy == 1] >= t).mean() >= SENS_TARGET), float(ths[-1]))
    E = {'members': sel, 'val_auc': round(float(best), 4), 'threshold': float(thr)}
    for s in ['test', 'test_ext']:
        ids = [str(i) for i in P[s][models[0]]['image_id']]
        yt = labels_for(ids, k); mt = yt >= 0
        if mt.sum() < 20 or yt[mt].min() == yt[mt].max():
            continue
        p = np.mean([probs(P[s][x], k) for x in sel], 0)[mt]; yt = yt[mt]
        tp = int(((p >= thr) & (yt == 1)).sum()); fn = int(((p < thr) & (yt == 1)).sum())
        tn = int(((p < thr) & (yt == 0)).sum()); fp = int(((p >= thr) & (yt == 0)).sum())
        auc, ci = auc_ci(yt, p)
        E[s] = {'n': int(len(yt)), 'pos': int(yt.sum()), 'auc': auc, 'auc_ci95': ci,
                'sensitivity': round(tp / max(tp + fn, 1), 3), 'sens_ci95': wilson(tp, tp + fn),
                'specificity': round(tn / max(tn + fp, 1), 3), 'spec_ci95': wilson(tn, tn + fp)}
        np.savez_compressed(f'{PD}/ensemble_{k}_{s}.npz', image_id=np.array(ids)[mt], p=p)
    R['ensemble'][k] = E
    print(k, json.dumps(E), flush=True)

json.dump(R, open(f'{OUT}/results_08d.json', 'w'), indent=1)

# markdown report
NM = {'dr': 'DR (any)', 'rdr': 'Referable DR (grade >= 2)', 'glaucoma': 'Glaucoma', 'cataract': 'Cataract'}
md = ['# 08d: evaluation of 08b + 08c models\n', f'Models: {", ".join(models)}\n',
      '## Single models, AUC [95% CI]\n']
for s in SPLITS:
    md.append(f'### {s}\n\n| Task | n (pos) | ' + ' | '.join(models) + ' |\n|---|---|' + '---|' * len(models))
    for k in ['dr', 'rdr', 'glaucoma', 'cataract']:
        r = R['per_model'][s].get(k)
        if r:
            md.append(f"| {NM[k]} | {r['n']} ({r['pos']}) | " +
                      ' | '.join(f"{r[mm][0]:.3f} [{r[mm][1][0]:.3f}; {r[mm][1][1]:.3f}]" for mm in models) + ' |')
    md.append('')
md.append('## Ensemble (members chosen on validation, threshold on validation at sensitivity >= 0.87)\n')
md.append('| Task | Members | Split | AUC [95% CI] | Sensitivity [CI] | Specificity [CI] |\n|---|---|---|---|---|---|')
for k, E in R['ensemble'].items():
    for s in ['test', 'test_ext']:
        if s in E:
            e = E[s]
            md.append(f"| {NM[k]} | {'+'.join(E['members'])} | {s} (n={e['n']}, pos={e['pos']}) | "
                      f"{e['auc']:.3f} [{e['auc_ci95'][0]:.3f}; {e['auc_ci95'][1]:.3f}] | "
                      f"{e['sensitivity']:.3f} [{e['sens_ci95'][0]}; {e['sens_ci95'][1]}] | "
                      f"{e['specificity']:.3f} [{e['spec_ci95'][0]}; {e['spec_ci95'][1]}] |")
open(f'{OUT}/RESULTS_08d.md', 'w').write('\n'.join(md))
print('\n'.join(md), flush=True)

# figures
for s, title in [('test', 'Internal test: new patients the models never saw'),
                 ('test_ext', 'External test: other clinics and countries (IDRiD, PAPILA)')]:
    files = {mm: f'{PD}/{mm}_{s}.npz' for mm in models}
    V.roc_figure(files, lab, f'{OUT}/roc_{s}.png', title)
best_emb = max(models, key=lambda mm: R['per_model']['test'].get('dr', {}).get(mm, [0])[0])
V.embedding_map(f'{PD}/{best_emb}_test.npz', lab, f'{OUT}/umap_test.png')
print('DONE 08d')
