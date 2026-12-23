# VEYA 08r: the three networks are fine-tuned on the REAL lens reflections of the Veya adapter (Infomatrix Asia 2027).
# 08o showed that the reflections alone cost 0.02-0.14 AUC and that subtracting them gives back only a part. Here half of the
# training photos get the reflections recorded in video A (random brightness, shift, turn, noise, JPEG), half of those are
# then "cleaned" as in the product. The older adapter simulation stays on. Epochs are chosen on a validation set in which
# every second photo has reflections A. Test: reflections of video B, same prototype, never used in training.
#   GPU0: convnext_rf (from convnext_ad)     GPU1: vit_rf (from vit_ad), then effv2s_rf (from effv2s_ad)
# The clinics of 08q (FD3611, FDR26, Paraguay) are NOT used here: they stay an external exam.
# Kaggle, GPU T4 x2, Internet ON. Inputs: 08a, 08a5, 08a6, 08f, 08i, 08j. Output /kaggle/working/veya_out + r08r.
import os, sys, glob, time, tarfile, subprocess, shutil, json
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'timm'], check=True)
if not os.path.exists('/tmp/vr'):
    subprocess.run(['git', 'clone', '--depth', '1', '-b', 'data-v4-08.12', 'https://github.com/ulacoder/veya-ai-model.git', '/tmp/vr'], check=True)
sys.path.insert(0, '/tmp/vr/training/veya_v2')
import numpy as np, pandas as pd
DATA, OUT, R8 = '/tmp/veya_data', '/kaggle/working/veya_out', '/kaggle/working/r08r'
for d in (DATA, f'{OUT}/preds', R8):
    os.makedirs(d, exist_ok=True)
T0 = time.time()
log = lambda *a: print(f'[{(time.time()-T0)/3600:.2f} h]', *a, flush=True)
NB = [d for d in glob.glob('/kaggle/input/notebooks/*/*') + glob.glob('/kaggle/input/veya-*') if os.path.isdir(d)]
shallow = lambda pat: [f for d in NB for dep in ('', '*/', '*/preds/', '*/*/', '*/*/*/') for f in glob.glob(f'{d}/{dep}{pat}')]
for p in sorted(set(shallow('img_*.tar'))):
    with tarfile.open(p) as tar:
        tar.extractall(DATA)
    log('extracted', os.path.basename(p))
L = pd.read_csv(shallow('labels_v6.csv')[0], low_memory=False)
miss = [p for p in L.path if not os.path.exists(os.path.join(DATA, p))]
log('labels_v6:', len(L), '| missing images:', len(miss)); assert len(miss) < 50, miss[:10]
L = L[~L.path.isin(miss)].reset_index(drop=True); L.to_csv(f'{DATA}/labels.csv', index=False)
ck = lambda key: shallow(f'models/{key}/best.pt')[0]

RUN = """
import sys, json; sys.path.insert(0, "/tmp/vr/training/veya_v2")
import train as T
key, hours = sys.argv[1], float(sys.argv[2])
T.train_model(key, data_dir="/tmp/veya_data", drive_dir="/kaggle/working/veya_out", workers=2, ckpt_minutes=60, max_hours=hours)
T.export_predictions(key, data_dir="/tmp/veya_data", drive_dir="/kaggle/working/veya_out", workers=2, splits=("val", "test", "test_ext"))
"""
open('/tmp/run_one.py', 'w').write(RUN)
EV = """
import sys, numpy as np, pandas as pd, torch
sys.path.insert(0, "/tmp/vr/training/veya_v2")
import train as T
d = pd.read_csv("/tmp/veya_data/subset.csv", low_memory=False)
C = {"clean": {}, "refl1": dict(sim_seed=5, refl=("b", (0.8, 1.2), False)), "sub1": dict(sim_seed=5, refl=("b", (0.8, 1.2), True)),
     "refl2": dict(sim_seed=6, refl=("b", (1.6, 2.4), False)), "sub2": dict(sim_seed=6, refl=("b", (1.6, 2.4), True))}
for a in sys.argv[1:]:
    key, f = a.split("=")
    c = torch.load(f, map_location="cpu", weights_only=False); m = T.build_model(key, pretrained=False); m.load_state_dict(c["model"]); m.cuda()
    for n, kw in C.items():
        r = T.predict(m, d, "/tmp/veya_data", c["cfg"]["size"], bs=48, tta=False, workers=2, **kw)
        np.savez_compressed(f"/kaggle/working/r08r/{key}__{n}.npz", **{k: r[k] for k in T.BINARY}); print("eval", key, n, flush=True)
"""
open('/tmp/ev.py', 'w').write(EV)
env = lambda g, init='': dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), VEYA_ADAPTER_AUG='0.35', VEYA_REFLECT_AUG='0.5', VEYA_INIT_FROM=init)
sh = lambda key, h: f'python /tmp/run_one.py {key} {h}'
LIM = float(os.environ.get('VEYA_HOURS', '8.5'))


def chain(g, jobs, path):
    cmd = ' ; '.join(f'VEYA_INIT_FROM={ck(src)} {sh(key, h)}' for key, src, h in jobs)
    return subprocess.Popen(cmd, shell=True, env=env(g), stdout=open(path, 'w'), stderr=subprocess.STDOUT)


P = [chain(0, [('convnext_rf', 'convnext_ad', LIM - 1)], f'{OUT}/log_gpu0.txt'),
     chain(1, [('vit_rf', 'vit_ad', 3.0), ('effv2s_rf', 'effv2s_ad', LIM - 4)], f'{OUT}/log_gpu1.txt')]
while any(p.poll() is None for p in P):
    time.sleep(300)
    for g in (0, 1):
        t = open(f'{OUT}/log_gpu{g}.txt', errors='ignore').read().replace('\r', '\n').splitlines()
        log(f'gpu{g}:', ' | '.join([x for x in t if 'epoch' in x or 'rror' in x or 'init' in x][-2:])[-400:])
for g in (0, 1):
    print(f'--- gpu{g} tail ---'); print('\n'.join(open(f'{OUT}/log_gpu{g}.txt', errors='ignore').read().replace('\r', '\n').splitlines()[-20:]), flush=True)
for f in glob.glob(f'{OUT}/models/*/last.pt'):
    os.remove(f)                                       # only best.pt is needed later

# ---------------------------------------------------------------- the 08o exam, old (_ad) against new (_rf)
TASKS = ['dr', 'glaucoma', 'cataract']
L['src'] = np.where(L.dataset.isin(['smdg', 'chaksu']), L.subset.astype(str), L.dataset.astype(str))
parts = []
for t in TASKS:
    for v in (0, 1):
        g = L[(L.split == 'test') & (L[t] == v)]; parts.append(g.sample(min(len(g), 600), random_state=1))
S = pd.concat(parts + [L[(L.split == 'test_ext') & L.src.isin(['idrid', 'chaksu_test:Remidio', 'brg', 'smdg:PAPILA'])]]).drop_duplicates('image_id').reset_index(drop=True)
S.to_csv(f'{DATA}/subset.csv', index=False); S.to_csv(f'{R8}/subset.csv', index=False)
have = [k for k in ('convnext_rf', 'vit_rf', 'effv2s_rf') if os.path.exists(f'{OUT}/models/{k}/best.pt')]
J = [f'{k}={OUT}/models/{k}/best.pt' for k in have] + [f'{k}={ck(k)}' for k in ('convnext_ad', 'vit_ad', 'effv2s_ad')]
for p in [subprocess.Popen(['python', '/tmp/ev.py'] + J[g::2], env=env(g)) for g in (0, 1)]:
    p.wait(timeout=9000)
from sklearn.metrics import roc_auc_score
cond = ['clean', 'refl1', 'sub1', 'refl2', 'sub2']; name = dict(zip(cond, ['clean', 'reflections B', 'subtracted', 'twice as bright', 'twice as bright, subtracted']))
sig = lambda x: 1 / (1 + np.exp(-x)); Z = {}
for f in glob.glob(f'{R8}/*__*.npz'):
    k, c = os.path.basename(f)[:-4].split('__'); z = np.load(f); Z[(k, c)] = {t: sig(z[t].astype(np.float64)) for t in TASKS}
G = {'before: 3 networks (_ad)': ['convnext_ad', 'vit_ad', 'effv2s_ad'], 'after: 3 networks (_rf)': have, 'before: ConvNeXt': ['convnext_ad'], 'after: ConvNeXt': ['convnext_rf'],
     'before: ViT': ['vit_ad'], 'after: ViT': ['vit_rf'], 'before: EfficientNetV2-S': ['effv2s_ad'], 'after: EfficientNetV2-S': ['effv2s_rf']}
MD = ['# VEYA 08r: training on the real reflections of the adapter', '', f'Trained: {have}. AUC; for the ensembles also the gain with a paired 95% bootstrap interval.', '',
      '| set | task | n (sick) | model | ' + ' | '.join(name.values()) + ' |', '|' + '---|' * 9]; R = {}
for sn, m0 in [('internal test', S.split.values == 'test'), ('IDRiD', S.src.values == 'idrid'), ('Remidio', S.src.values == 'chaksu_test:Remidio'), ('Brazil Glaucoma', S.src.values == 'brg'), ('PAPILA', S.src.values == 'smdg:PAPILA')]:
    for t in TASKS:
        y = S[t].values.astype(int); m = m0 & (y >= 0); yy = y[m]
        if m.sum() < 40 or len(set(yy)) < 2:
            continue
        E = {}
        for g, mem in G.items():
            if not mem or any((k, 'clean') not in Z for k in mem):
                continue
            E[g] = {c: sum(Z[(k, c)][t] for k in mem)[m] / len(mem) for c in cond}; a = {c: float(roc_auc_score(yy, E[g][c])) for c in cond}; R[f'{sn}|{t}|{g}'] = a
            MD.append(f'| {sn} | {t} | {m.sum()} ({yy.sum()}) | {g} | ' + ' | '.join(f'{a[c]:.3f}' for c in cond) + ' |')
        b, a = 'before: 3 networks (_ad)', 'after: 3 networks (_rf)'
        if a in E and b in E:
            rng = np.random.default_rng(0); pos, neg = np.where(yy == 1)[0], np.where(yy == 0)[0]; cells = []
            for c in cond:
                d = []
                for _ in range(500):
                    i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]; d.append(roc_auc_score(yy[i], E[a][c][i]) - roc_auc_score(yy[i], E[b][c][i]))
                q = [float(np.mean(d)), *map(float, np.percentile(d, [2.5, 97.5]))]; R[f'{sn}|{t}|gain|{c}'] = q; cells.append('{:+.3f} [{:+.3f}, {:+.3f}]'.format(*q))
            MD.append(f'| {sn} | {t} | | **gain of 3 networks** | ' + ' | '.join(cells) + ' |')
open(f'{R8}/CHECKS_08r.md', 'w').write('\n'.join(MD)); json.dump(R, open(f'{R8}/checks_08r.json', 'w'), indent=1); print('\n'.join(MD)); log('DONE 08r')
