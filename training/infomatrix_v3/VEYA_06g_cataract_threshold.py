# VEYA 06g: new cataract operating point, chosen on the INTERNAL VALIDATION split only (Colab, Drive mounted).
# Why: 06f (CSDI, external) showed the live threshold 0.81 misses most moderate cataract on a new camera,
# and the cataract "see a doctor" zone has zero width.
# Rule fixed BEFORE looking at validation numbers:
#   p = plain mean of the 3 models' cataract probabilities (exactly what the server does).
#   low  = highest threshold with validation sensitivity >= 0.90 ; below it -> "no cataract"
#   high = lowest  threshold with validation specificity >= 0.99 ; at/above it -> "cataract"
#   between low and high -> "uncertain, see a doctor".  If high <= low, high = low (no zone).
#   Server mapping: thresholds.cataract = high ; doubt_zones.cataract = [low, high].
# CSDI is no longer a clean test for this rule (it motivated the change); numbers on it are post-hoc.
import glob, json, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = '/content/drive/MyDrive/veya_v2'
PRED = f'{ROOT}/preds'
OLD_THR = 0.8095514228940124
MODELS = ('effv2s', 'convnext', 'vit')


def sig(x):
    return 1 / (1 + np.exp(-np.asarray(x, np.float64)))


def load(split):
    out = {}
    for m in MODELS:
        d = np.load(f'{PRED}/{m}_{split}.npz', allow_pickle=True)
        out[m] = pd.Series(sig(d['cataract']), index=[str(i) for i in d['image_id']])
    ids = sorted(set.intersection(*[set(s.index) for s in out.values()]))
    return ids, np.mean([out[m].loc[ids].values for m in MODELS], 0)


cands = [p for p in glob.glob(f'{ROOT}/**/labels.csv', recursive=True)] + glob.glob('/content/veya_data/labels.csv')
print('labels files:', cands)
labels = pd.read_csv(cands[0]).set_index('image_id')
print('label columns:', labels.columns.tolist()[:20])


def lab(ids):
    y = labels.loc[ids, 'cataract'].values
    return y


def op(y, p, lo, hi):
    pos, neg = p[y == 1], p[y == 0]
    return {'n': int(len(y)), 'pos': int((y == 1).sum()),
            'auc': round(float(roc_auc_score(y, p)), 4),
            'sens_positive_only': round(float((pos >= hi).mean()), 4),
            'sens_positive_or_doctor': round(float((pos >= lo).mean()), 4),
            'spec_negative': round(float((neg < lo).mean()), 4),
            'healthy_sent_to_doctor_or_positive': round(float((neg >= lo).mean()), 4),
            'spec_at_high': round(float((neg < hi).mean()), 4)}


res = {}
for split in ('val', 'test'):
    ids, p = load(split)
    y = lab(ids)
    m = y >= 0
    res[split] = (np.array(ids)[m], y[m].astype(int), p[m])
    print(split, 'n', m.sum(), 'cataract positives', int(y[m].sum()))

_, yv, pv = res['val']
ts = np.unique(pv)
sens = np.array([(pv[yv == 1] >= t).mean() for t in ts])
spec = np.array([(pv[yv == 0] < t).mean() for t in ts])
low = float(ts[sens >= 0.90].max())
high = float(ts[spec >= 0.99].min())
high = max(high, low)
out = {'rule': 'low: val sens>=0.90; high: val spec>=0.99; mean of 3 models', 'low': low, 'high': high, 'old_threshold': OLD_THR}
for split, (ids, y, p) in res.items():
    out[f'{split}_new'] = op(y, p, low, high)
    out[f'{split}_old'] = op(y, p, OLD_THR, OLD_THR)
print('RESULTS_06g'); print(json.dumps(out, indent=1))
json.dump(out, open(f'{ROOT}/cataract_threshold_06g.json', 'w'), indent=1)
print('saved', f'{ROOT}/cataract_threshold_06g.json')
