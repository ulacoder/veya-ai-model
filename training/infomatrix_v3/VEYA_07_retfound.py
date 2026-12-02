# VEYA 07: 4th full-image model = RETFound (ViT-Large, 303M params, pretrained on 1.6M retinal images, Nature 2023),
# fine-tuned on the Veya dataset (same labels, same splits, same training code as effv2s/convnext/vit).
# Colab with GPU, Drive mounted at /content/drive. Safe to re-run: training resumes from veya_v2/models/retfound/last.pt.
# Checkpoint is chosen on internal VAL only (train.py). External sets are only evaluated afterwards.
import os, sys, glob, json, tarfile, time, shutil, subprocess
import numpy as np, pandas as pd

D = '/content/drive/MyDrive/veya_v2'
DATA = '/content/veya_data'
BRANCH = 'new-better-model-01.12'

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'timm>=1.0', 'huggingface_hub'], check=True)
if not os.path.exists('/content/vr'):
    subprocess.run(['git', 'clone', '--depth', '1', '-b', BRANCH, 'https://github.com/ulacoder/veya-ai-model.git', '/content/vr'], check=True)
sys.path.insert(0, '/content/vr/training/veya_v2')

# 1) data: unpack the Drive parts once per runtime
os.makedirs(DATA, exist_ok=True)
shutil.copy(f'{D}/data/labels.csv', f'{DATA}/labels.csv')
if not os.path.exists(f'{DATA}/.unpacked'):
    for t in sorted(glob.glob(f'{D}/data/parts/*.tar')):
        t0 = time.time()
        with tarfile.open(t) as tar:
            tar.extractall(DATA, filter='data')
        print('unpacked', os.path.basename(t), f'{time.time()-t0:.0f}s', flush=True)
    open(f'{DATA}/.unpacked', 'w').write('ok')
lab = pd.read_csv(f'{DATA}/labels.csv')
miss = (~lab.path.map(lambda p: os.path.exists(f'{DATA}/{p}'))).sum()
print('images', len(lab), 'missing files', int(miss))

# RETFound weights are gated on Hugging Face: the token comes from Colab Secrets (key icon, name HF_TOKEN)
try:
    from google.colab import userdata
    os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
    print('HF_TOKEN from Colab Secrets: ok')
except Exception as e:
    print('HF_TOKEN not set in Colab Secrets:', type(e).__name__)
import torch, train as T
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')
m = T.build_model('retfound', pretrained=False)
print('RETFound params (M):', round(sum(p.numel() for p in m.parameters()) / 1e6, 1)); del m

# 2) fine-tune (resumes automatically); 11 h cap per session
T.train_model('retfound', data_dir=DATA, drive_dir=D, max_hours=11, workers=os.cpu_count(), ckpt_minutes=30)
hist = json.load(open(f'{D}/models/retfound/history.json')) if os.path.exists(f'{D}/models/retfound/history.json') else []
print('epochs done:', len(hist), '/', T.MODELS['retfound']['epochs'])
if len(hist) < T.MODELS['retfound']['epochs']:
    print('NOT FINISHED: re-run this cell in a new session to continue'); raise SystemExit

# 3) predictions with TTA for val / test / test_ext (same format as the other 3 models)
if not os.path.exists(f'{D}/preds/retfound_val.npz'):
    T.export_predictions('retfound', data_dir=DATA, drive_dir=D, workers=os.cpu_count())
print('DONE 07')
