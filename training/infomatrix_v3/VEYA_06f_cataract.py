# VEYA 06f: external check of CATARACT on CSDI (Peking University Third Hospital; not from ODIR / any Veya training source).
# 187 fundus photos graded 0-10 for cataract severity: Normal 0-1 (9), Acceptable 1-3, Mild 3-5, Moderate 5-7, Severe 7-10.
# Runs the exact production server code (github.com/ulacoder/veya-ai-model, master) on every photo.
# Only 9 healthy eyes, so AUC is very uncertain; the main numbers are detection by grade and correlation with severity.
import os, sys, glob, json, subprocess, time, ast, numpy as np, pandas as pd
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub', 'onnxruntime==1.20.1', 'fastapi', 'python-multipart'], check=True)
from huggingface_hub import snapshot_download
from PIL import Image, ImageOps
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

root = snapshot_download('RainyNight/CSDI', repo_type='dataset', local_dir='/tmp/csdi')
csv = glob.glob(f'{root}/**/CSDI_annotations.csv', recursive=True)[0]
ann = pd.read_csv(csv); print(ann.shape, ann.columns.tolist()); print(ann.head(3).to_string())
imgs = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(f'{root}/**/*', recursive=True) if p.lower().endswith(('.png', '.jpg', '.jpeg'))}
ann['img'] = ann['id'].astype(str).map(lambda i: imgs.get(os.path.splitext(i)[0]))
ann = ann[ann.img.notna()].reset_index(drop=True); print('images found', len(ann))

if not os.path.exists('/tmp/vam'):
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/ulacoder/veya-ai-model.git', '/tmp/vam'], check=True)
ED = '/tmp/vam/model_bundle/ensemble'
if not os.path.exists(f'{ED}/vit.weights'):
    with open(f'{ED}/vit.weights', 'wb') as out:
        for p in sorted(glob.glob(f'{ED}/vit.weights.part-*')): out.write(open(p, 'rb').read())
sys.path.insert(0, '/tmp/vam'); os.environ['ORT_THREADS'] = '4'
import main  # the server module: same Ensemble, crop, thresholds, quality hint as the live site
runtime, cfg = main.get_runtime()
thr = cfg['thresholds']['cataract']; print('model', cfg.get('model_name'), '| cataract threshold', thr)

rows, t0 = [], time.time()
for i, r in ann.iterrows():
    im = ImageOps.exif_transpose(Image.open(r.img))
    out, rgb, members = runtime.predict(im)
    resp = main.v2_response(out, cfg)
    q = main.quality_hint(runtime.quality, im, rgb, resp, 'ru') if getattr(runtime, 'quality', None) else {}
    rows.append({'cataract': float(np.asarray(out['cataract']).reshape(-1)[0]), 'status': resp['screening']['cataract']['status'],
                 'retake': bool(q.get('retake_suggested', False)), 'q_checks': ','.join(q.get('checks', []))})
    if i % 25 == 0: print(i, f'{time.time()-t0:.0f}s', flush=True)
R = pd.concat([ann, pd.DataFrame(rows)], axis=1)
R.drop(columns=['img']).to_csv('/kaggle/working/csdi_preds_06f.csv', index=False)
R['grade'] = pd.cut(R.score, [-0.01, 1, 3, 5, 7, 10.01], labels=['normal 0-1', 'acceptable 1-3', 'mild 3-5', 'moderate 5-7', 'severe 7-10'], right=False)

res = {'n': int(len(R)), 'threshold': thr,
       'spearman_prob_vs_severity': [round(float(x), 4) for x in spearmanr(R.cataract, R.score)],
       'by_grade': {}}
for g, x in R.groupby('grade', observed=True):
    res['by_grade'][str(g)] = {'n': int(len(x)), 'flagged_positive_pct': round(float((x.status == 'positive').mean() * 100), 1),
                               'positive_or_doctor_pct': round(float((x.status != 'negative').mean() * 100), 1),
                               'median_prob': round(float(x.cataract.median()), 3), 'retake_hint_pct': round(float(x.retake.mean() * 100), 1)}
def auc_ci(y, p, n=2000):
    r = np.random.RandomState(0); a = []
    for _ in range(n):
        i = r.randint(0, len(y), len(y))
        if len(np.unique(y[i])) == 2: a.append(roc_auc_score(y[i], p[i]))
    return [round(float(roc_auc_score(y, p)), 4), [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]]
for name, pos in [('auc_normal_vs_mild_plus', R.score >= 3), ('auc_normal_vs_moderate_plus', R.score >= 5)]:
    m = (R.score < 1) | pos; y = pos[m].astype(int).values; p = R.cataract[m].values
    res[name] = auc_ci(y, p) + [int(y.sum()), int((y == 0).sum())]
res['note'] = 'Only 9 healthy eyes: AUC confidence intervals are very wide. Source not used in any Veya training.'
print('RESULTS_06f'); print(json.dumps(res, indent=1, ensure_ascii=False))
json.dump(res, open('/kaggle/working/results_06f.json', 'w'), indent=1, ensure_ascii=False)
R.drop(columns=['img']).to_csv('/kaggle/working/csdi_preds_06f.csv', index=False)
print('DONE')
