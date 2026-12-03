# VEYA 07b: evaluate RETFound best.pt (epoch 5) WITHOUT a GPU (Colab GPU quota exhausted).
# Only glaucoma- and cataract-labelled images (val / test / test_ext=PAPILA); DR is skipped:
# RETFound's own val DR AUC (0.789) is far below the 3-model mean (0.932), so it cannot help DR.
# Rule fixed before running: RETFound joins a disease vote only if the mean WITH it has a higher
# internal-VAL AUC than without it. Test / PAPILA are reported afterwards, never used to decide.
# No TTA here (CPU time); the other models' stored preds use flip TTA.
import os, sys, json, tarfile, time, subprocess
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score

D = '/content/drive/MyDrive/veya_v2'
OUT = '/content/r7'
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'timm>=1.0'], check=True)
if not os.path.exists('/content/vr'):
    subprocess.run(['git', 'clone', '--depth', '1', '-b', 'new-better-model-01.12',
                    'https://github.com/ulacoder/veya-ai-model.git', '/content/vr'], check=True)
sys.path.insert(0, '/content/vr/training/veya_v2')
import train as T, brain as B
torch.set_num_threads(os.cpu_count())

labels = pd.read_csv(f'{D}/data/labels.csv').set_index('image_id')
M = ['effv2s', 'convnext', 'vit']
P = {s: B.load_preds(f'{D}/preds', M, s) for s in ['val', 'test', 'test_ext']}
rows = []
for s, p in P.items():
    ids = np.array([str(i) for i in p[M[0]]['image_id']])
    L = labels.loc[ids]
    keep = (L.glaucoma.values >= 0) | (L.cataract.values >= 0)
    m3 = {k: np.mean([B.sigmoid(np.asarray(p[mm][k], float)) for mm in M], 0) for k in ['glaucoma', 'cataract']}
    rows.append(pd.DataFrame({'image_id': ids[keep], 'split': s, 'dataset': L.dataset.values[keep],
                              'path': L.path.values[keep], 'y_glaucoma': L.glaucoma.values[keep],
                              'y_cataract': L.cataract.values[keep],
                              'mean3_glaucoma': m3['glaucoma'][keep], 'mean3_cataract': m3['cataract'][keep]}))
G = pd.concat(rows, ignore_index=True)
G = G.join(labels[T.HEADS], on='image_id')  # FundusDS needs the label columns
print('images to score:', len(G), G.groupby('split').size().to_dict(), flush=True)

# extract only the needed images
os.makedirs(OUT, exist_ok=True)
need = set(G.path)
part_of = {'airogs': 'airogs', 'ddr': 'ddr', 'eyepacs': 'eyepacs_aptos', 'aptos': 'eyepacs_aptos',
           'odir': 'odir', 'smdg': 'smdg', 'idrid': 'idrid'}
for key in sorted(set(part_of.get(d, d) for d in G.dataset)):
    t0 = time.time(); n = 0
    with tarfile.open(f'{D}/data/parts/{key}.tar') as tar:
        for mem in tar:
            if mem.name in need:
                tar.extract(mem, OUT, filter='data'); n += 1
    print(key, 'extracted', n, f'{time.time()-t0:.0f}s', flush=True)

ck = torch.load(f'{D}/models/retfound/best.pt', map_location='cpu', weights_only=False)
print('best.pt epoch', ck['metrics'].get('epoch'), '| val score', round(ck['metrics'].get('score', 0), 4), flush=True)
model = T.build_model('retfound', pretrained=False)
model.load_state_dict(ck['model']); model.eval()
t0 = time.time()
res = T.predict(model, G.reset_index(drop=True), OUT, ck['cfg']['size'], bs=16, tta=False, device='cpu',
                workers=min(4, os.cpu_count()))
print('scored', len(G), f'{time.time()-t0:.0f}s', flush=True)
for k in ['glaucoma', 'cataract']:
    G[f'ret_{k}'] = B.sigmoid(np.asarray(res[k], float).reshape(-1))
G.to_csv(f'{D}/preds/retfound_glau_cat_07b.csv', index=False)


def auc(x, y, c):
    x = x[x[y] >= 0]
    return round(float(roc_auc_score(x[y], x[c])), 4) if x[y].nunique() == 2 else None


R = {'note': 'RETFound epoch-5 best.pt, no TTA, CPU. Decision on VAL only.'}
for k in ['glaucoma', 'cataract']:
    y = f'y_{k}'
    G[f'mean4_{k}'] = (3 * G[f'mean3_{k}'] + G[f'ret_{k}']) / 4
    R[k] = {}
    for s in ['val', 'test', 'test_ext']:
        x = G[G.split == s]
        R[k][s] = {'n': int((x[y] >= 0).sum()), 'pos': int((x[y] == 1).sum()),
                   'retfound_alone': auc(x, y, f'ret_{k}'), 'mean3': auc(x, y, f'mean3_{k}'),
                   'mean3_plus_retfound': auc(x, y, f'mean4_{k}')}
    v = R[k]['val']
    R[k]['include_by_val_rule'] = bool(v['mean3_plus_retfound'] is not None and v['mean3'] is not None
                                       and v['mean3_plus_retfound'] > v['mean3'])
print('RESULTS_07b'); print(json.dumps(R, indent=1))
json.dump(R, open(f'{D}/preds/retfound_07b.json', 'w'), indent=1)
print('DONE 07b')
