# VEYA 06d: fusion of the NEW decision rule (mean of 3 models) with the optic-disc model.
# Inputs: notebook output of 06b (external_preds_06b.csv, per-image predictions on PAPILA, HYGD, RFMiD).
# Two variants were fixed BEFORE looking at these numbers:
#   A) 0.5 * mean_of_3_models + 0.5 * disc_model   (same rule as 06b)
#   B) equal mean of 4 models (effv2s, convnext, vit, disc)
# No weights are tuned on these test sets.
import glob, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

f = glob.glob('/kaggle/input/**/external_preds_06b.csv', recursive=True)[0]
d = pd.read_csv(f); print(f, d.shape); print(d.groupby('set').size())

def auc_ci(y, p, n=2000, seed=0):
    y, p = np.asarray(y, float), np.asarray(p, float); m = np.isin(y, [0, 1]) & ~np.isnan(p); y, p = y[m], p[m]
    r = np.random.RandomState(seed); a = []
    for _ in range(n):
        i = r.randint(0, len(y), len(y))
        if len(np.unique(y[i])) == 2: a.append(roc_auc_score(y[i], p[i]))
    fpr, tpr, _ = roc_curve(y, p); s90 = float(tpr[fpr <= 0.1].max()) if (fpr <= 0.1).any() else 0.0
    return {'n': int(len(y)), 'auc': round(float(roc_auc_score(y, p)), 4),
            'ci95': [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)], 'sens_at_spec90': round(s90, 3)}

def paired_delta(y, p1, p2, n=2000, seed=0):
    y, p1, p2 = map(lambda v: np.asarray(v, float), (y, p1, p2)); m = np.isin(y, [0, 1]); y, p1, p2 = y[m], p1[m], p2[m]
    r = np.random.RandomState(seed); dd = []
    for _ in range(n):
        i = r.randint(0, len(y), len(y))
        if len(np.unique(y[i])) == 2: dd.append(roc_auc_score(y[i], p2[i]) - roc_auc_score(y[i], p1[i]))
    dd = np.array(dd)
    return {'delta_auc': round(float(roc_auc_score(y, p2) - roc_auc_score(y, p1)), 4),
            'ci95': [round(float(np.percentile(dd, 2.5)), 4), round(float(np.percentile(dd, 97.5)), 4)],
            'p_one_sided_not_better': round(float((dd <= 0).mean()), 4)}

d['fuseA'] = 0.5 * d.vote_glaucoma + 0.5 * d.disc_prob
d['fuseB'] = (d.effv2s_glaucoma + d.convnext_glaucoma + d.vit_glaucoma + d.disc_prob) / 4
R = {}
for s, lab in (('PAPILA', 'label'), ('HYGD', 'label'), ('RFMiD', 'odc')):
    x = d[d.set == s]
    if s == 'PAPILA': x = x[x.label.isin([0, 1])]
    R[s] = {k: auc_ci(x[lab], x[c]) for k, c in [('mean_3_models', 'vote_glaucoma'), ('disc_model', 'disc_prob'),
                                                 ('A_mean3_plus_disc', 'fuseA'), ('B_mean_4_models', 'fuseB')]}
    R[s]['A_vs_mean3'] = paired_delta(x[lab], x.vote_glaucoma, x.fuseA)
    R[s]['B_vs_mean3'] = paired_delta(x[lab], x.vote_glaucoma, x.fuseB)
    if s == 'PAPILA':
        y = d[d.set == s].label.replace(-1, 1); xx = d[d.set == s]
        R[s]['suspects_as_glaucoma'] = {k: auc_ci(y, xx[c]) for k, c in [('mean_3_models', 'vote_glaucoma'), ('A_mean3_plus_disc', 'fuseA'), ('B_mean_4_models', 'fuseB')]}
R['note'] = 'RFMiD target = optic-disc cupping (ODC). Variants A and B fixed before evaluation; no tuning on test sets.'
print('RESULTS_06d'); print(json.dumps(R, indent=1))
json.dump(R, open('/kaggle/working/results_06d.json', 'w'), indent=1)
print('DONE')
