# VEYA 08k: how many labelled images from a NEW camera are needed to fix the decision threshold?
# 08j: the adapter ensemble ranks well on unseen smartphone cameras (glaucoma AUC 0.95 Chákṣu Remidio, 0.86 Brazil
# Glaucoma), but a threshold picked on validation (other cameras) misfires there (specificity 0.04-0.41).
# Here we simulate the pilot protocol: a clinic takes N photos with the new camera, a doctor labels them, and only
# the threshold is re-chosen on those N photos. The model is not retrained. We measure the result on all the
# OTHER photos of that camera, over many random draws of the N photos.
#   N = 0 (val threshold, as now), 20, 50, 100.
# Also a label-free baseline: shift the threshold so that the camera's own score distribution is matched to val
# (quantile matching), which needs no doctor at all.
# Ensemble: adapter_3 (effv2s_ad + convnext_ad + vit_ad), as in 08j. Sources: Chákṣu test Remidio, Brazil Glaucoma,
# PAPILA (glaucoma), IDRiD (DR); both as taken and through the fixed adapter simulation (_ad).
# Kaggle, CPU. Attach outputs of 08i (labels_v6) and 08j (r08j/preds). Output: /kaggle/working/r08k.
import os, glob, json, time
import numpy as np, pandas as pd

T0 = time.time()
OUT = '/kaggle/working/r08k'
os.makedirs(OUT, exist_ok=True)
log = lambda *a: print(f'[{(time.time()-T0)/60:4.1f} min]', *a, flush=True)
NB = [d for d in glob.glob('/kaggle/input/notebooks/*/*') + glob.glob('/kaggle/input/veya-*') if os.path.isdir(d)
      and any(k in os.path.basename(d) for k in ('08i', '08j'))]
shallow = lambda pat: [f for d in NB for depth in ('', '*/', '*/preds/', '*/*/') for f in glob.glob(f'{d}/{depth}{pat}')]
L = pd.read_csv(shallow('labels_v6.csv')[0], low_memory=False)
L['image_id'] = L['image_id'].astype(str)
L['src'] = np.where(L.dataset.isin(['smdg', 'chaksu']), L.subset.astype(str), L.dataset.astype(str))
L = L.set_index('image_id')
MEMBERS = ['effv2s_ad', 'convnext_ad', 'vit_ad']
SOURCES = {'glaucoma': ['chaksu_test:Remidio', 'brg', 'smdg:PAPILA'], 'dr': ['idrid']}
NS, REPS = [0, 20, 50, 100], 500


def load(m, sp):
    f = sorted(shallow(f'{m}_{sp}.npz'), key=lambda x: '/r08j/' not in x)   # 08j merged predictions first
    z = np.load(f[0], allow_pickle=True)
    return pd.DataFrame({k: z[k] for k in ['dr', 'glaucoma', 'cataract']}, index=z['image_id'].astype(str))


def ens(sp):
    ds = [load(m, sp) for m in MEMBERS]
    ids = ds[0].index
    for d in ds[1:]:
        ids = ids.intersection(d.index)
    return sum(1 / (1 + np.exp(-d.loc[ids])) for d in ds) / len(ds)


def best_ba(y, p):
    ts = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 99))) if len(p) > 30 else np.unique(p)
    best, bt = -1, 0.5
    for t in ts:
        ba = 0.5 * ((p[y == 1] >= t).mean() + (p[y == 0] < t).mean())
        if ba > best:
            best, bt = ba, t
    return float(bt)


def ss(y, p, t):
    return float((p[y == 1] >= t).mean()), float((p[y == 0] < t).mean())


R, lines = {}, ['# VEYA 08k: threshold calibration on a new camera with N doctor-labelled photos', '',
                'Ensemble adapter_3 (effv2s_ad + convnext_ad + vit_ad). Model unchanged; only the threshold is chosen '
                f'on N random photos of that camera, scored on the rest; mean over {REPS} draws (5th-95th percentile).', '']
pv = ens('val')
for split in ['test_ext', 'test_ext_ad']:
    pt = ens(split)
    for task, srcs in SOURCES.items():
        yv = L.loc[pv.index, task].values.astype(int); mv = yv >= 0
        t_val = best_ba(yv[mv], pv[task].values[mv])
        q_val = (pv[task].values[mv] < t_val).mean()     # share of val photos called negative
        for s in srcs:
            ids = pt.index[(L.loc[pt.index, 'src'].values == s) & (L.loc[pt.index, task].values >= 0)]
            if len(ids) < 60:
                continue
            y = L.loc[ids, task].values.astype(int); p = pt.loc[ids, task].values
            key = f'{split}|{task}|{s}'
            R[key] = {'n': int(len(y)), 'pos': int(y.sum())}
            lines += [f'## {task}: {s} ({"through adapter simulation" if split.endswith("_ad") else "as taken"}), '
                      f'{len(y)} photos, {y.sum()} sick', '', '| method | sensitivity | specificity |', '|---|---|---|']
            se, sp_ = ss(y, p, t_val)
            R[key]['val_threshold'] = [se, sp_]
            lines.append(f'| threshold from validation (no calibration) | {se:.2f} | {sp_:.2f} |')
            tq = float(np.quantile(p, q_val))            # label-free: same share of negatives as in val
            se, sp_ = ss(y, p, tq)
            R[key]['quantile_match'] = [se, sp_]
            lines.append(f'| label-free quantile match (no doctor) | {se:.2f} | {sp_:.2f} |')
            rng = np.random.default_rng(20261218)
            for n in NS[1:]:
                if n >= len(y) - 30:
                    continue
                res = []
                for _ in range(REPS):
                    idx = rng.permutation(len(y)); c, r = idx[:n], idx[n:]
                    if y[c].sum() == 0 or y[c].sum() == n:
                        continue                          # a draw with only healthy (or only sick) cannot calibrate
                    res.append(ss(y[r], p[r], best_ba(y[c], p[c])))
                a = np.array(res)
                R[key][f'n{n}'] = {'sens': a[:, 0].mean(), 'spec': a[:, 1].mean(), 'draws': len(a),
                                   'sens_p5_p95': np.percentile(a[:, 0], [5, 95]).tolist(),
                                   'spec_p5_p95': np.percentile(a[:, 1], [5, 95]).tolist()}
                lines.append(f'| calibrated on {n} labelled photos | {a[:, 0].mean():.2f} '
                             f'({np.percentile(a[:, 0], 5):.2f}-{np.percentile(a[:, 0], 95):.2f}) | '
                             f'{a[:, 1].mean():.2f} ({np.percentile(a[:, 1], 5):.2f}-{np.percentile(a[:, 1], 95):.2f}) |')
            lines.append('')
            log(key, 'done')
json.dump(R, open(f'{OUT}/results_08k.json', 'w'), indent=1, default=float)
open(f'{OUT}/RESULTS_08k.md', 'w').write('\n'.join(lines))
print('\n'.join(lines))
log('DONE 08k')
