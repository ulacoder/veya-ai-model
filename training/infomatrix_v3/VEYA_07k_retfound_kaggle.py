# VEYA 07k: RETFound (ViT-L, 304M) fine-tuning on Kaggle (Colab GPU quota ran out).
# Same data pipeline as the Kaggle run that trained convnext/vit (veya-k1-convnext-vit):
# data_prep rebuilds the dataset from the same public Kaggle sources with the deterministic patient split,
# and prints whether the split fingerprint matches the Colab one.
# Needs: Internet ON, GPU (T4), Kaggle secret HF_TOKEN (RETFound weights are gated on Hugging Face).
# Run with Save Version -> Save & Run All (background, up to 12 h). Output: veya_out/models/retfound/best.pt,
# veya_out/preds/retfound_{val,test,test_ext}.npz, history.json.
import os, sys, glob, shutil, hashlib, time, subprocess, json

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'timm', 'kagglehub'], check=True)
if not os.path.exists('/tmp/vr'):
    subprocess.run(['git', 'clone', '--depth', '1', '-b', 'new-better-model-01.12',
                    'https://github.com/ulacoder/veya-ai-model.git', '/tmp/vr'], check=True)
sys.path.insert(0, '/tmp/vr/training/veya_v2')

try:
    from kaggle_secrets import UserSecretsClient
    os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
    print('HF_TOKEN from Kaggle secrets: ok')
except Exception as e:
    print('HF_TOKEN missing in Kaggle secrets:', type(e).__name__)

DATA, PARTS, OUT = '/tmp/veya_data', '/tmp/veya_parts', '/kaggle/working/veya_out'
os.makedirs(OUT, exist_ok=True)
import data_prep as D
COLAB_FP = 'cbbf7042b4391e204c38e14f2629368c'
t0 = time.time()
L = D.run_all(work_dir=DATA, drive_dir=PARTS, delete_raw=True)
for t in glob.glob(f'{PARTS}/parts/*.tar'):
    os.remove(t)
shutil.copy(f'{PARTS}/labels.csv', f'{DATA}/labels.csv')
S = L.sort_values('image_id')
fp = hashlib.md5('\n'.join(S.image_id.astype(str) + ',' + S.split.astype(str)).encode()).hexdigest()
print(f'data prep {(time.time()-t0)/60:.0f} min;', len(L), L.split.value_counts().to_dict(), flush=True)
print('split fingerprint:', fp, 'MATCHES Colab' if fp == COLAB_FP else 'DIFFERS from Colab (align_preds handles ids)', flush=True)
shutil.copy(f'{DATA}/labels.csv', f'{OUT}/labels_kaggle.csv')

import torch, train as T
print('GPU:', torch.cuda.get_device_name(0), '| count', torch.cuda.device_count(), flush=True)
T.train_model('retfound', data_dir=DATA, drive_dir=OUT, workers=4, ckpt_minutes=60, max_hours=9.0)
T.export_predictions('retfound', data_dir=DATA, drive_dir=OUT, workers=4)
hist = json.load(open(f'{OUT}/models/retfound/history.json'))
best = max(hist, key=lambda m: m['score'])
print('BEST epoch', best['epoch'], {k: round(v, 4) for k, v in best.items() if isinstance(v, float)})
lp = f'{OUT}/models/retfound/last.pt'
if os.path.exists(lp):
    os.remove(lp)   # 4.9 GB optimizer state, not needed for the ensemble
print('DONE 07k')
