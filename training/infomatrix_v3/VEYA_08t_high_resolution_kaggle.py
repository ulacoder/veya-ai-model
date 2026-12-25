# VEYA 08t: the same networks see a larger picture (Infomatrix Asia 2027).
# 08r: training on the real reflections helps every disease, retinopathy keeps the biggest loss (0.934 -> 0.846), its first
# signs are only a few pixels wide. Here ConvNeXt goes from 384 to 512 px and ViT from 224 to 392 px, both from their _rf
# weights, again with reflections "A" on half of the photos. Reflections are almost never subtracted any more (08r: the
# networks trained on them do not need it, and it took most of the processor time).
#   GPU0: convnext_hr     GPU1: vit_hr
# Fixed in advance: the new trio is convnext_hr + vit_hr + effv2s_rf, compared with the _rf trio on the same photos.
# Test reflections "B" and the clinics Bangladesh / Morocco / Paraguay are never used in training or for a choice.
# Kaggle, GPU T4 x2, Internet ON. Inputs: 08a, 08a5, 08a6, 08b, 08f, 08i, 08j, 08q (veya-08m), 08r (veya-08l).
import os, sys, glob, time, tarfile, subprocess, json
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'timm'], check=True)
if not os.path.exists('/tmp/vr'):
    subprocess.run(['git', 'clone', '--depth', '1', '-b', 'data-v4-08.12', 'https://github.com/ulacoder/veya-ai-model.git', '/tmp/vr'], check=True)
sys.path.insert(0, '/tmp/vr/training/veya_v2')
import numpy as np, pandas as pd
DATA, OUT, R8 = '/tmp/veya_data', '/kaggle/working/veya_out', '/kaggle/working/r08t'
for d in (DATA, f'{OUT}/preds', R8):
    os.makedirs(d, exist_ok=True)
T0 = time.time(); log = lambda *a: print(f'[{(time.time()-T0)/3600:.2f} h]', *a, flush=True)
NB = [d for d in glob.glob('/kaggle/input/notebooks/*/*') + glob.glob('/kaggle/input/veya-*') if os.path.isdir(d)]
shallow = lambda pat: [f for d in NB for dep in ('', '*/', '*/preds/', '*/*/', '*/*/*/') for f in glob.glob(f'{d}/{dep}{pat}')]
for p in sorted(set(shallow('img_*.tar'))):
    with tarfile.open(p) as tar:
        tar.extractall(DATA)
    log('extracted', os.path.basename(p))
L = pd.read_csv(shallow('labels_v6.csv')[0], low_memory=False)
miss = [p for p in L.path if not os.path.exists(os.path.join(DATA, p))]; log('labels_v6:', len(L), '| missing images:', len(miss)); assert len(miss) < 50, miss[:10]
L = L[~L.path.isin(miss)].reset_index(drop=True); L.to_csv(f'{DATA}/labels.csv', index=False)
ck = lambda key: shallow(f'models/{key}/best.pt')[0]
open('/tmp/run_one.py', 'w').write("""
import sys; sys.path.insert(0, "/tmp/vr/training/veya_v2")
import train as T
key, hours = sys.argv[1], float(sys.argv[2])
T.train_model(key, data_dir="/tmp/veya_data", drive_dir="/kaggle/working/veya_out", workers=2, ckpt_minutes=999, max_hours=hours)
T.export_predictions(key, data_dir="/tmp/veya_data", drive_dir="/kaggle/working/veya_out", workers=2, splits=("val", "test", "test_ext"))
""")
open('/tmp/ev.py', 'w').write("""
import sys, numpy as np, pandas as pd, torch
sys.path.insert(0, "/tmp/vr/training/veya_v2")
import train as T
C = {"clean": {}, "refl1": dict(sim_seed=5, refl=("b", (0.8, 1.2), False)), "refl2": dict(sim_seed=6, refl=("b", (1.6, 2.4), False))}
for a in sys.argv[1:]:
    key, f = a.split("=")
    c = torch.load(f, map_location="cpu", weights_only=False); m = T.build_model(key, pretrained=False); m.load_state_dict(c["model"]); m.cuda()
    for s in ("subset", "clinics"):
        d = pd.read_csv(f"/tmp/veya_data/{s}.csv", low_memory=False)
        for n, kw in C.items():
            r = T.predict(m, d, "/tmp/veya_data", c["cfg"]["size"], bs=16, tta=False, workers=2, **kw)
            np.savez_compressed(f"/kaggle/working/r08t/{s}__{key}__{n}.npz", **{k: r[k] for k in T.BINARY}); print("eval", s, key, n, flush=True)
""")
env = lambda g, init='': dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), VEYA_ADAPTER_AUG='0.35', VEYA_REFLECT_AUG='0.5', VEYA_REFLECT_SUB='0.04', VEYA_INIT_FROM=init, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
P = [subprocess.Popen(['python', '/tmp/run_one.py', k, os.environ.get('VEYA_HOURS', '5.5')], env=env(g, ck(s)), stdout=open(f'{OUT}/log_gpu{g}.txt', 'w'), stderr=subprocess.STDOUT) for g, (k, s) in enumerate([('convnext_hr', 'convnext_rf'), ('vit_hr', 'vit_rf')])]
while any(p.poll() is None for p in P):
    time.sleep(300)
    for g in (0, 1):
        t = open(f'{OUT}/log_gpu{g}.txt', errors='ignore').read().replace('\r', '\n').splitlines(); log(f'gpu{g}:', ' | '.join([x for x in t if 'epoch' in x or 'rror' in x or 'init' in x][-2:])[-400:])
for g in (0, 1):
    print(f'--- gpu{g} tail ---'); print('\n'.join(open(f'{OUT}/log_gpu{g}.txt', errors='ignore').read().replace('\r', '\n').splitlines()[-20:]), flush=True)
for f in glob.glob(f'{OUT}/models/*/last.pt'):
    os.remove(f)

TASKS = ['dr', 'glaucoma', 'cataract']
S = pd.read_csv(shallow('subset.csv')[0], low_memory=False); S['src'] = np.where(S.dataset.isin(['smdg', 'chaksu']), S.subset.astype(str), S.dataset.astype(str)); S.to_csv(f'{DATA}/subset.csv', index=False)
N = pd.read_csv(shallow('labels_v7new.csv')[0], low_memory=False)
for h in ['dr_grade'] + TASKS:
    N[h] = N[h].fillna(-1).astype(int) if h in N else -1
f, c, g = N.dataset == 'fd3611', N.cls, N.dr_grade                                       # one question per clinic
N['q'] = np.select([f & (c == 'dr'), f & (c == 'normal'), ~f & (g >= 2), ~f & (g >= 0)], [1, 0, 1, 0], -1)
N['pat'] = np.where(f, N.image_id.astype(str).str.extract(r'(\d+)_(?:le?f?t|right)')[0].fillna(N.image_id.astype(str)), N.image_id.astype(str)); N.to_csv(f'{DATA}/clinics.csv', index=False); N.to_csv(f'{R8}/clinics.csv', index=False)
hr = [k for k in ('convnext_hr', 'vit_hr') if os.path.exists(f'{OUT}/models/{k}/best.pt')]; RF = ['convnext_rf', 'vit_rf', 'effv2s_rf']
J = [f'{k}={OUT}/models/{k}/best.pt' for k in hr] + [f'{k}={ck(k)}' for k in RF]
for p in [subprocess.Popen(['python', '/tmp/ev.py'] + J[g::2], env=env(g)) for g in (0, 1)]:
    p.wait()
from sklearn.metrics import roc_auc_score
cond = {'clean': 'clean', 'refl1': 'reflections B', 'refl2': 'twice as bright'}; sig = lambda x: 1 / (1 + np.exp(-x)); Z = {}
for f in glob.glob(f'{R8}/*__*__*.npz'):
    s, k, n = os.path.basename(f)[:-4].split('__'); z = np.load(f); Z[(s, k, n)] = {t: sig(z[t].astype(np.float64)) for t in TASKS}
new = [{'convnext_rf': 'convnext_hr', 'vit_rf': 'vit_hr'}.get(k, k) for k in RF]; new = [k if k in hr + RF else k.replace('_hr', '_rf') for k in new]
G = {'before: trio _rf': RF, 'after: trio with high resolution': new, 'all five': RF + hr, 'ConvNeXt 384': ['convnext_rf'], 'ConvNeXt 512': ['convnext_hr'], 'ViT 224': ['vit_rf'], 'ViT 392': ['vit_hr']}
MD = ['# VEYA 08t: a larger picture for the same networks', '', f'Trained: {hr}. AUC. Gain = trio with high resolution minus the _rf trio, paired bootstrap 95% (by patient in the new clinics).', '', '| set | task | n (sick) | model | ' + ' | '.join(cond.values()) + ' |', '|' + '---|' * 7]; R = {}
Q = [('subset', nm, t, m & (S[t].values >= 0), S[t].values, np.arange(len(S))) for nm, m in [('internal test', S.split.values == 'test'), ('IDRiD', S.src.values == 'idrid'), ('Remidio', S.src.values == 'chaksu_test:Remidio'), ('Brazil Glaucoma', S.src.values == 'brg'), ('PAPILA', S.src.values == 'smdg:PAPILA')] for t in TASKS]
Q += [('clinics', nm, 'dr', (N.dataset.values == d) & (N.q.values >= 0), N.q.values, N.pat.values.astype(str)) for d, nm in [('fd3611', 'Bangladesh: DR vs normal'), ('fdr26', 'Morocco: DR stage 2+'), ('pydr', 'Paraguay: DR stage 2+')]]
for s, nm, t, m, y, pat in Q:
    yy = y[m].astype(int)
    if m.sum() < 40 or len(set(yy)) < 2:
        continue
    E = {}
    for g, mem in G.items():
        if any((s, k, 'clean') not in Z for k in mem):
            continue
        E[g] = {n: sum(Z[(s, k, n)][t] for k in mem)[m] / len(mem) for n in cond}; a = {n: float(roc_auc_score(yy, E[g][n])) for n in cond}; R[f'{nm}|{t}|{g}'] = a
        MD.append(f'| {nm} | {t} | {m.sum()} ({yy.sum()}) | {g} | ' + ' | '.join(f'{a[n]:.3f}' for n in cond) + ' |')
    a, b = [E[g] for g in list(G)[:2]]; rng = np.random.default_rng(0); u, inv = np.unique(pat[m], return_inverse=True); o = np.argsort(inv, kind='stable'); st = np.searchsorted(inv[o], np.arange(len(u) + 1)); D = []
    for _ in range(500):
        i = np.concatenate([o[st[j]:st[j + 1]] for j in rng.integers(len(u), size=len(u))])
        if 0 < yy[i].sum() < len(i): D.append([roc_auc_score(yy[i], b[n][i]) - roc_auc_score(yy[i], a[n][i]) for n in cond])
    q = [[float(v.mean()), *map(float, np.percentile(v, [2.5, 97.5]))] for v in np.array(D).T]; R[f'{nm}|{t}|gain'] = q; MD.append(f'| {nm} | {t} | | **gain** | ' + ' | '.join('{:+.3f} [{:+.3f}, {:+.3f}]'.format(*v) for v in q) + ' |')
for k in hr:
    h = json.load(open(f'{OUT}/models/{k}/history.json')); MD += ['', f'{k}: ' + '; '.join(f"epoch {e['epoch']} score {e['score']:.4f}" for e in h)]
open(f'{R8}/CHECKS_08t.md', 'w').write('\n'.join(MD)); json.dump(R, open(f'{R8}/checks_08t.json', 'w'), indent=1); print('\n'.join(MD)); log('DONE 08t')
