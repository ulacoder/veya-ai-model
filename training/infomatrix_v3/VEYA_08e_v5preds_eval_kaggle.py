# VEYA 08e: the 08b models (effv2s, convnext, vit; trained on v4) predict the NEW v5 images of val and test
# (Messidor-2, DRTiD, LAG, ACRIMA, Bangladesh). They never saw these images, so this is clean.
# Then every model has predictions on the same, more diverse validation, and 08d re-runs the evaluation:
# the glaucoma ensemble is chosen on a validation with several cameras, not only EyePACS.
# Also: Grad-CAM consensus slide of the new models.
# Kaggle, GPU T4 (x1 is enough), Internet ON. Attach the outputs of "VEYA 08a data v4", "VEYA 08a5 data v5",
# "VEYA 08b train v4", "VEYA 08c retfound dino".
import os, sys, glob, json, time, shutil, tarfile, subprocess
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'umap-learn'], check=False)
if not os.path.exists('/tmp/vr'):
    subprocess.run(['git', 'clone', '--depth', '1', '-b', 'data-v4-08.12',
                    'https://github.com/ulacoder/veya-ai-model.git', '/tmp/vr'], check=True)
sys.path.insert(0, '/tmp/vr/training/veya_v2')
import numpy as np, pandas as pd, torch
import train as T

T0 = time.time()
DATA, PD, OUT = '/tmp/veya_data', '/tmp/preds_v5', '/kaggle/working/r08e'
for d in (DATA, PD, OUT):
    os.makedirs(d, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
lab_path = glob.glob('/kaggle/input/**/labels_v5.csv', recursive=True)[0]
L = pd.read_csv(lab_path, low_memory=False)
for t in sorted(glob.glob('/kaggle/input/**/img_*.tar', recursive=True)):
    with tarfile.open(t) as tar:
        tar.extractall(DATA)
    print('extracted', os.path.basename(t), f'{(time.time()-T0)/60:.0f} min', flush=True)

# existing predictions
src = {}
for f in glob.glob('/kaggle/input/**/preds/*.npz', recursive=True):
    src[os.path.basename(f)] = f
for name, f in src.items():
    shutil.copy(f, f'{PD}/{name}')
print('copied preds:', sorted(src), flush=True)

# 08b models: add predictions on the v5-only rows of val and test
new = L[(L.version == 'v5') & L.split.isin(['val', 'test'])]
print('v5-only rows:', new.groupby('split').size().to_dict(), flush=True)
miss = (~new['path'].map(lambda p: os.path.exists(os.path.join(DATA, p)))).mean()
print(f'v5 images missing: {miss:.1%}', flush=True)
assert miss < 0.02, 'img_v5.tar not attached: add the output of VEYA 08a5 data v5 as input'
loaded = {}
for key in ['effv2s', 'convnext', 'vit']:
    ck_path = next(iter(glob.glob(f'/kaggle/input/**/models/{key}/best.pt', recursive=True)), None)
    if ck_path is None:
        print(key, 'no weights, skip'); continue
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
    model = T.build_model(key, pretrained=False)
    model.load_state_dict(ck['model'])
    model.to(dev)
    loaded[key] = (model, ck['cfg']['size'])
    for sp in ['val', 'test']:
        d = new[new.split == sp].reset_index(drop=True)
        r = T.predict(model, d, DATA, ck['cfg']['size'], bs=32, tta=True, device=dev, return_emb=True, workers=2)
        old = dict(np.load(f'{PD}/{key}_{sp}.npz', allow_pickle=True))
        merged = {k: np.concatenate([old[k], r[k] if k != 'image_id' else d['image_id'].values])
                  for k in old if k in r or k == 'image_id'}
        np.savez_compressed(f'{PD}/{key}_{sp}.npz', **merged)
        met = T.compute_metrics(r, d[T.HEADS].values)
        print(f'[{key}] v5-only {sp} (n={len(d)}): ' + ', '.join(f'{k}={v:.4f}' for k, v in met.items()), flush=True)
    print(f'{key} done, {(time.time()-T0)/60:.0f} min', flush=True)

# evaluation on the merged predictions (same code as 08d)
os.environ['VEYA_PREDS_DIR'] = PD
os.environ['VEYA_EVAL_OUT'] = OUT
os.environ['VEYA_LABELS'] = lab_path
code = open('/tmp/vr/training/infomatrix_v3/VEYA_08d_eval_kaggle.py').read()
code = code[code.index('import numpy as np, pandas as pd'):]
exec(compile(code, '08d', 'exec'))

# Grad-CAM consensus slide (CNNs + ViT of 08b), examples from the internal test and IDRiD
try:
    import viz as V
    import brain as B
    P = {s: B.load_preds(PD, ['effv2s'], s)['effv2s'] for s in ['test', 'test_ext']}
    ex = V.pick_examples(L, P, DATA)
    V.gradcam_slide(loaded, ex, DATA, f'{OUT}/gradcam_slide.png', device=dev)
    V.gradcam_figure(loaded, ex[:8], DATA, f'{OUT}/gradcam_per_model.png', device=dev)
    print('Grad-CAM done', flush=True)
except Exception as e:
    print('Grad-CAM failed:', type(e).__name__, e, flush=True)
print(f'DONE 08e in {(time.time()-T0)/60:.0f} min')
