# VEYA 08j: score every ensemble on dataset v6, with the new EXTERNAL smartphone tests broken out by source:
#   Chákṣu test part by camera (Remidio = Fundus on Phone, smartphone-based; Bosch; Forus), Brazil Glaucoma
#   (smartphone + PanOptic), and the old external sets (IDRiD for DR, PAPILA / RIM-ONE for glaucoma).
# Two ways to pick the decision threshold, both on VALIDATION only (no test number is used to choose anything):
#   pooled      - brain.best_threshold on all val images (as in 08g/08h; val is mostly EyePACS-like images)
#   per-source  - the threshold that maximises the MEAN balanced accuracy over val sources (each dataset/camera
#                 with >= 15 positives and 15 negatives counts once), so one big source cannot set it alone.
# Kaggle, CPU. Attach outputs of 08a6 (labels_v6), 08e (preds of v4/v5 models on v5 rows), 08f, 08i.
# Output (/kaggle/working/r08j): RESULTS_08j.md, results_08j.json, preds/ (merged per model and split).
import os, sys, glob, json, time, shutil, subprocess
if not os.path.exists('/tmp/vr'):
    subprocess.run(['git', 'clone', '--depth', '1', '-b', 'data-v4-08.12',
                    'https://github.com/ulacoder/veya-ai-model.git', '/tmp/vr'], check=True)
sys.path.insert(0, '/tmp/vr/training/veya_v2')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import brain as B

T0 = time.time()
OUT = '/kaggle/working/r08j'
os.makedirs(f'{OUT}/preds', exist_ok=True)
log = lambda *a: print(f'[{(time.time()-T0)/60:4.0f} min]', *a, flush=True)
NB = [d for d in glob.glob('/kaggle/input/notebooks/*/*') + glob.glob('/kaggle/input/veya-*') if os.path.isdir(d)
      and any(k in os.path.basename(d) for k in ('08e', '08f', '08i'))]
log('notebook inputs:', [os.path.basename(d) for d in NB])
# shallow patterns only: some notebook outputs hold huge image folders, a recursive walk never finishes
rglob = lambda pat: [f for d in NB for depth in ('', '*/', '*/preds/', 'preds/', '*/*/preds/', '*/*/')
                     for f in glob.glob(f'{d}/{depth}{pat}')]
L = pd.read_csv(rglob('labels_v6.csv')[0], low_memory=False)
L['src'] = np.where(L.dataset.isin(['smdg', 'chaksu']), L.subset.astype(str), L.dataset.astype(str))
L['image_id'] = L['image_id'].astype(str)
L = L.set_index('image_id')
IDSET = set(L.index)
SPLITS = ['val', 'test', 'test_ext', 'test_ad', 'test_ext_ad']
MODELS = ['effv2s', 'convnext', 'vit', 'effv2s_v5', 'effv2s_ad', 'convnext_ad', 'vit_ad']
TASKS = ['dr', 'glaucoma', 'cataract']

# ---------------------------------------------------------------- merge predictions (old rows + new v6 rows)
files = {}
log('npz files:', len(rglob('*.npz')))
for f in rglob('*.npz'):
    b = os.path.basename(f)[:-4]
    if b.startswith('ensemble_'):
        continue
    files.setdefault(b, []).append(f)


def load_one(f):
    t = time.time()
    z = np.load(f, allow_pickle=True)
    P = {k: z[k] for k in ['image_id'] + TASKS}
    P['image_id'] = P['image_id'].astype(str)
    print(f'    loaded {f.split("/input/")[-1]} ({os.path.getsize(f) / 1e6:.0f} MB, {time.time() - t:.1f} s)', flush=True)
    return P


P = {}
for m in MODELS:
    for sp in SPLITS:
        parts = [load_one(f) for f in files.get(f'{m}_{sp}', []) + files.get(f'{m}_{sp}_v6new', [])]
        if not parts:
            continue
        ids = np.concatenate([q['image_id'] for q in parts])
        _, first = np.unique(ids, return_index=True)
        first = np.sort(first)
        d = {'image_id': ids[first]}
        for k in TASKS:
            d[k] = np.concatenate([q[k] for q in parts])[first]
        keep = np.array([i in IDSET for i in d['image_id']], dtype=bool)  # np.isin(str vs object) is O(n*m)
        d = {k: v[keep] for k, v in d.items()}
        P[(m, sp)] = d
        np.savez_compressed(f'{OUT}/preds/{m}_{sp}.npz', **d)
log('predictions:', {f'{m}/{sp}': len(v['image_id']) for (m, sp), v in P.items()})


def ens(members, sp):
    Ps = [P.get((m, sp)) for m in members]
    if any(q is None for q in Ps):
        return None, None
    ids = sorted(set.intersection(*[set(q['image_id']) for q in Ps]))
    out = {}
    for k in TASKS:
        out[k] = np.mean([1 / (1 + np.exp(-q[k][pd.Index(q['image_id']).get_indexer(ids)])) for q in Ps], 0)
    return np.array(ids), out


def per_source_threshold(y, p, src, min_n=15):
    groups = [g for g in np.unique(src) if (y[src == g] == 1).sum() >= min_n and (y[src == g] == 0).sum() >= min_n]
    if len(groups) < 2:
        return B.best_threshold(y, p), groups
    ts = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 197)))
    best, bt = -1, 0.5
    for t in ts:
        ba = np.mean([0.5 * ((p[(src == g) & (y == 1)] >= t).mean() + (p[(src == g) & (y == 0)] < t).mean())
                      for g in groups])
        if ba > best:
            best, bt = ba, t
    return float(bt), groups


def score(y, p, t):
    m = y >= 0
    y, p = y[m].astype(int), p[m]
    r = {'n': int(len(y)), 'pos': int(y.sum())}
    if len(y) >= 20 and 0 < y.sum() < len(y):
        r['auc'] = round(float(roc_auc_score(y, p)), 4)
    if y.sum():
        r['sens'] = round(float((p[y == 1] >= t).mean()), 4)
    if (y == 0).sum():
        r['spec'] = round(float((p[y == 0] < t).mean()), 4)
    return r


SETS = {
    'old_3 (effv2s, convnext, vit; v4)': ['effv2s', 'convnext', 'vit'],
    'live_08h (effv2s_ad, convnext, vit)': ['effv2s_ad', 'convnext', 'vit'],
    'adapter_3 (effv2s_ad, convnext_ad, vit_ad)': ['effv2s_ad', 'convnext_ad', 'vit_ad'],
    'adapter_4 (+effv2s_v5)': ['effv2s_ad', 'convnext_ad', 'vit_ad', 'effv2s_v5'],
    'convnext_ad': ['convnext_ad'], 'vit_ad': ['vit_ad'], 'effv2s_ad': ['effv2s_ad'],
}
R = {}
lines = ['# VEYA 08j: dataset v6, external smartphone tests (17.12.2026)', '',
         'Thresholds are chosen on validation only. "pooled" = one threshold on all val images; '
         '"per-source" = best mean balanced accuracy over val sources (each dataset/camera counts once).', '']
for name, members in SETS.items():
    ids, Pv = ens(members, 'val')
    if ids is None:
        log('skip', name, '(missing predictions)')
        continue
    R[name] = {}
    lines += [f'## {name}', '']
    src_v = L.loc[ids, 'src'].values
    for k in TASKS:
        y = L.loc[ids, k].values.astype(int); m = y >= 0
        if m.sum() < 50:
            continue
        tp = B.best_threshold(y[m], Pv[k][m])
        ts, groups = per_source_threshold(y[m], Pv[k][m], src_v[m])
        R[name][k] = {'thr_pooled': round(tp, 4), 'thr_per_source': round(ts, 4), 'val_sources': list(map(str, groups)),
                      'sets': {}}
        rows = [f'**{k}** thresholds: pooled {tp:.3f}, per-source {ts:.3f} (val sources: {", ".join(map(str, groups))})', '',
                '| split | source | n (pos) | AUC | sens / spec pooled | sens / spec per-source |', '|---|---|---|---|---|---|']
        for sp in ['test', 'test_ext', 'test_ad', 'test_ext_ad']:
            ids2, P2 = ens(members, sp)
            if ids2 is None:
                continue
            y2 = L.loc[ids2, k].values.astype(int)
            src2 = L.loc[ids2, 'src'].values
            groups2 = ['ALL'] + sorted(set(src2[y2 >= 0]))
            for g in groups2:
                sel = (y2 >= 0) if g == 'ALL' else (src2 == g) & (y2 >= 0)
                if sel.sum() < 20 or len(set(y2[sel])) < 2:
                    continue
                a = score(y2[sel], P2[k][sel], tp); b = score(y2[sel], P2[k][sel], ts)
                R[name][k]['sets'][f'{sp}|{g}'] = {'pooled': a, 'per_source': b}
                rows.append(f"| {sp} | {g} | {a['n']} ({a['pos']}) | {a.get('auc', '-')} | "
                            f"{a.get('sens', 0):.3f} / {a.get('spec', 0):.3f} | {b.get('sens', 0):.3f} / {b.get('spec', 0):.3f} |")
        lines += rows + ['']
    log(name, 'done')
json.dump(R, open(f'{OUT}/results_08j.json', 'w'), indent=1)
open(f'{OUT}/RESULTS_08j.md', 'w').write('\n'.join(lines))
print('\n'.join(lines))
log('DONE 08j')
