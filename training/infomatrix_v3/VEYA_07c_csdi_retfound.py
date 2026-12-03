# VEYA 07c: external cataract check of RETFound on CSDI (same 187 photos as 06f; not used for any decision).
# Inputs attached to the Kaggle notebook: output of "VEYA 07k2 RETFound ViT-L" (best.pt) and of
# "VEYA 06f cataract CSDI external" (csdi_preds_06f.csv = live-server 3-model mean per photo). GPU on.
# Mean-4 cataract threshold 0.8140 was chosen on internal VAL (brain.best_threshold) before this run.
import os, sys, glob, json, subprocess
import numpy as np, pandas as pd, cv2, torch
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'timm', 'huggingface_hub'], check=True)
if not os.path.exists('/tmp/vr'):
    subprocess.run(['git', 'clone', '--depth', '1', '-b', 'new-better-model-01.12',
                    'https://github.com/ulacoder/veya-ai-model.git', '/tmp/vr'], check=True)
sys.path.insert(0, '/tmp/vr/training/veya_v2')
import train as T, data_prep as D
from huggingface_hub import snapshot_download
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

THR4 = 0.8139698900155043
ck_path = glob.glob('/kaggle/input/**/models/retfound/best.pt', recursive=True)[0]
p06f = glob.glob('/kaggle/input/**/csdi_preds_06f.csv', recursive=True)[0]
print('best.pt:', ck_path, '| 06f:', p06f)

root = snapshot_download('RainyNight/CSDI', repo_type='dataset', local_dir='/tmp/csdi')
F = pd.read_csv(p06f)                       # id, score, cataract (= mean3 prob from the live server), ...
imgs = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(f'{root}/**/*', recursive=True)
        if p.lower().endswith(('.png', '.jpg', '.jpeg'))}
os.makedirs('/tmp/csdi_proc', exist_ok=True)
paths = []
for i in F['id'].astype(str):
    stem = os.path.splitext(i)[0]
    im = D.crop_fundus(cv2.imread(imgs[stem]), 512)   # same preprocessing as the training data
    cv2.imwrite(f'/tmp/csdi_proc/{stem}.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    paths.append(f'{stem}.jpg')
df = pd.DataFrame({'path': paths})
for h in T.HEADS:
    df[h] = -1

ck = torch.load(ck_path, map_location='cpu', weights_only=False)
model = T.build_model('retfound', pretrained=False)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(max(1, os.cpu_count() or 1))
print('device', DEV, flush=True)
model.load_state_dict(ck['model']); model.to(DEV).eval()
res = T.predict(model, df, '/tmp/csdi_proc', ck['cfg']['size'], bs=32, tta=True, device=DEV, workers=2)
F['retfound'] = 1 / (1 + np.exp(-np.asarray(res['cataract'], float).reshape(-1)))
F['mean4'] = (3 * F['cataract'] + F['retfound']) / 4

def auc(pos, col):
    m = (F.score < 1) | pos
    return round(float(roc_auc_score(pos[m].astype(int), F[col][m])), 4)

R = {'n': int(len(F)), 'threshold_mean4_from_val': THR4}
for col in ['cataract', 'retfound', 'mean4']:
    name = {'cataract': 'mean3_live', 'retfound': 'retfound_alone', 'mean4': 'mean3_plus_retfound'}[col]
    R[name] = {'spearman_vs_severity': round(float(spearmanr(F[col], F.score)[0]), 4),
               'auc_normal_vs_mild_plus': auc(F.score >= 3, col),
               'auc_normal_vs_moderate_plus': auc(F.score >= 5, col)}
grades = pd.cut(F.score, [-0.01, 1, 3, 5, 7, 10.01], right=False,
                labels=['normal 0-1', 'acceptable 1-3', 'mild 3-5', 'moderate 5-7', 'severe 7-10'])
R['flagged_pct_by_grade'] = {str(g): {'mean3_at_0.8096': round(float((x.cataract >= 0.8095514228940124).mean() * 100), 1),
                                      'mean4_at_0.8140': round(float((x.mean4 >= THR4).mean() * 100), 1),
                                      'n': int(len(x))} for g, x in F.groupby(grades, observed=True)}
print('RESULTS_07c'); print(json.dumps(R, indent=1))
F.to_csv('/kaggle/working/csdi_preds_07c.csv', index=False)
json.dump(R, open('/kaggle/working/results_07c.json', 'w'), indent=1)
print('DONE 07c')
