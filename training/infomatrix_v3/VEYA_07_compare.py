import numpy as np, pandas as pd, json, sys
sys.path.insert(0,'.')
import brain as B
from sklearn.metrics import roc_auc_score
lab = pd.read_csv('labels_kaggle_07k.csv').set_index('image_id')
M3 = ['effv2s','convnext','vit']; ALL = M3+['retfound']
rng = np.random.RandomState(0)
def boot(y,a,b,n=2000):
    d=[]; idx=np.arange(len(y))
    for _ in range(n):
        i=rng.choice(idx,len(idx))
        if len(np.unique(y[i]))<2: continue
        d.append(roc_auc_score(y[i],b[i])-roc_auc_score(y[i],a[i]))
    return [round(float(np.percentile(d,2.5)),4), round(float(np.percentile(d,97.5)),4)]
R={}
for s in ['val','test','test_ext']:
    P = B.load_preds('.', ALL, s)
    ids = [str(i) for i in P['effv2s']['image_id']]
    L = lab.loc[ids]
    R[s]={'n_common':len(ids)}
    for k in ['dr','glaucoma','cataract']:
        y = L[k].values; m = y>=0
        if m.sum()==0 or len(np.unique(y[m]))<2: continue
        pr = {mm: B.sigmoid(np.asarray(P[mm][k],float)) for mm in ALL}
        m3 = np.mean([pr[mm] for mm in M3],0); m4 = np.mean([pr[mm] for mm in ALL],0)
        yy=y[m]
        R[s][k] = {'n':int(m.sum()),'pos':int(yy.sum()),
                   **{f'{mm}':round(float(roc_auc_score(yy,pr[mm][m])),4) for mm in ALL},
                   'mean3':round(float(roc_auc_score(yy,m3[m])),4),'mean3+retfound':round(float(roc_auc_score(yy,m4[m])),4),
                   'delta_CI95':boot(yy,m3[m],m4[m])}
print(json.dumps(R,indent=1))
json.dump(R,open('results_07.json','w'),indent=1)
