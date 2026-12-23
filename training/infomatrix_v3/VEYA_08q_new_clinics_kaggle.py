# VEYA 08q: three new clinics the AI has never seen (Infomatrix Asia 2027).
#  FD3611  (Bangladesh, NIOH Dhaka, figshare 32086296, CC BY 4.0): 3,611 photos taken with a SMARTPHONE of the fundus viewing
#          system, labels by ophthalmologists, patient ids. DR, glaucoma, cataract, normal and five other classes.
#  FDR26   (Morocco, CHU Oujda, zenodo 23101200, CC BY 4.0): 3,000 photos, DR stage 0-4.
#  PYDR    (Paraguay, zenodo 4647952, CC BY 4.0): 757 photos, Zeiss Visucam 500, DR stages.
# Steps: download, crop as in data_prep, drop photos that are near copies of anything in dataset v6, then ONE evaluation of
# the finished models with thresholds fixed on val. Nothing is trained or tuned here. Labels and crops are saved for later.
# Kaggle, GPU T4, Internet ON, inputs: 08a, 08a5, 08a6, 08b, 08f, 08i, 08j. Output /kaggle/working/r08q.
import os, sys, glob, json, time, tarfile, subprocess, traceback, signal
from concurrent.futures import ThreadPoolExecutor
SMOKE = os.environ.get('VEYA_SMOKE') == '1'
if not SMOKE:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'timm', 'onnx', 'onnxruntime', 'onnxscript'], check=False, timeout=600)
    if not os.path.exists('/tmp/vr'):
        subprocess.run(['git', 'clone', '--depth', '1', '-b', 'data-v4-08.12',
                        'https://github.com/ulacoder/veya-ai-model.git', '/tmp/vr'], check=True)
REPO = os.environ.get('VEYA_REPO', '/tmp/vr')
sys.path.insert(0, f'{REPO}/training/veya_v2')
import numpy as np, pandas as pd, cv2, torch, timm
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
import train as T
import brain as B

cv2.setNumThreads(1)
T0 = time.time()
INPUT = os.environ.get('VEYA_INPUT', '/kaggle/input')
DATA, OUT = os.environ.get('VEYA_DATA', '/tmp/veya_data'), os.environ.get('VEYA_OUT', '/kaggle/working/r08q')
os.makedirs(DATA, exist_ok=True); os.makedirs(OUT, exist_ok=True)
log = lambda *a: print(f'[{(time.time()-T0)/60:5.1f} min]', *a, flush=True)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0)
BG, FG = '#0E1116', '#E8EAED'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.facecolor': BG, 'figure.facecolor': BG, 'text.color': FG,
                     'axes.labelcolor': FG, 'xtick.color': FG, 'ytick.color': FG, 'axes.edgecolor': '#5F5E5A',
                     'figure.constrained_layout.use': True})
R, MD = {}, ['# VEYA 08q: three new clinics the AI has never seen', '']
TASKS = ['dr', 'glaucoma', 'cataract']
RU = {'dr': 'Диабетическая ретинопатия', 'glaucoma': 'Глаукома', 'cataract': 'Катаракта'}
NEW, OLD = ['effv2s_ad', 'convnext_ad', 'vit_ad'], ['effv2s', 'convnext', 'vit']
EXT = ['idrid', 'chaksu_test:Remidio', 'brg', 'smdg:PAPILA']
QS, EPOCHS, BS = (64, 1, 8) if SMOKE else (384, 6, 48)
POOL = ThreadPoolExecutor(4)


class Timeout(Exception):
    pass


def _alarm(*_):
    raise Timeout()


signal.signal(signal.SIGALRM, _alarm)


def run(fn, limit=1800):
    signal.alarm(limit)
    try:
        fn(); log('done', fn.__name__)
    except Exception:
        log('FAILED', fn.__name__); traceback.print_exc(); MD.append(f'**{fn.__name__} failed: {traceback.format_exc()[-400:]}**')
    finally:
        signal.alarm(0)
    json.dump(R, open(f'{OUT}/checks_08q.json', 'w'), indent=1, default=float)
    open(f'{OUT}/CHECKS_08q.md', 'w').write('\n'.join(MD))


NB = [d for d in glob.glob(f'{INPUT}/notebooks/*/*') + glob.glob(f'{INPUT}/veya-*') if os.path.isdir(d)]
shallow = lambda pat: [f for d in NB for dep in ('', '*/', '*/preds/', '*/*/', '*/*/*/') for f in glob.glob(f'{d}/{dep}{pat}')]
L = pd.read_csv(shallow('labels_v6.csv')[0], low_memory=False)
L['image_id'] = L['image_id'].astype(str)
L['src'] = np.where(L.dataset.isin(['smdg', 'chaksu']), L.subset.astype(str), L.dataset.astype(str))
LI = L.set_index('image_id')

PRED = {}


def load_pred(m, sp):
    if (m, sp) not in PRED:
        f = sorted(shallow(f'{m}_{sp}.npz'), key=lambda x: '/r08j/' not in x)
        z = np.load(f[0], allow_pickle=True) if f else None
        PRED[(m, sp)] = None if z is None else pd.DataFrame({k: z[k] for k in TASKS}, index=z['image_id'].astype(str))
    return PRED[(m, sp)]


def ens(members, sp):
    ds = [load_pred(m, sp) for m in members]
    if any(d is None for d in ds):
        return None
    ids = ds[0].index
    for d in ds[1:]:
        ids = ids.intersection(d.index)
    return sum(1 / (1 + np.exp(-d.loc[ids])) for d in ds) / len(ds)


def yp(P, task, src=None):
    y = LI.loc[P.index, task].values.astype(int); m = y >= 0
    if src is not None:
        m &= LI.loc[P.index, 'src'].values == src
    return y[m], P[task].values[m]


def boot_auc(y, p, n=500, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    a = [roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], p[np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]])
         for _ in range(n)]
    return float(roc_auc_score(y, p)), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


fmt = lambda t: f'{t[0]:.3f} [{t[1]:.3f}-{t[2]:.3f}]'



import re, zipfile, shutil, requests
import data_prep as D
def read(rows, size=QS):
    return list(POOL.map(lambda p: T.load_image(os.path.join(DATA, p), size), rows.path.tolist()))



MEAN, STD = (torch.tensor(v, device=DEV).view(1, 3, 1, 1) for v in (T.MEAN, T.STD))


def to_x(ims):
    return (torch.from_numpy(np.stack(ims)).to(DEV).permute(0, 3, 1, 2).float() - MEAN) / STD


MODELS = {}


def load_models():
    for key in NEW + OLD:
        ck = torch.load(shallow(f'models/{key}/best.pt')[0], map_location='cpu', weights_only=False)
        m = T.build_model(key, pretrained=False); m.load_state_dict(ck['model']); MODELS[key] = (m.to(DEV).eval(), ck['cfg']['size'])


@torch.no_grad()
def infer(imgs, members, bs=32):
    out = {t: np.zeros(len(imgs)) for t in TASKS}
    for m, size in [MODELS[k] for k in members]:
        for i in range(0, len(imgs), bs):
            x = to_x([cv2.resize(np.ascontiguousarray(a), (size, size), interpolation=cv2.INTER_AREA) for a in imgs[i:i + bs]])
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'):
                o = m(x)
            for t in TASKS:
                out[t][i:i + bs] += torch.sigmoid(o[t].float()).cpu().numpy().reshape(-1) / len(members)
    return out



DL = os.environ.get('VEYA_DL', '/tmp/dl'); os.makedirs(DL, exist_ok=True)
URLS = {'fd3611': [('FD3611.zip', 'https://ndownloader.figshare.com/files/64010341')],
        'fdr26': [('Fundus_FDR26.zip', 'https://zenodo.org/records/23101200/files/Fundus_FDR26.zip?download=1'),
                  ('metadata_classification_DR.xlsx', 'https://zenodo.org/records/23101200/files/metadata_classification_DR.xlsx?download=1')],
        'pydr': [('pydr.zip', 'https://zenodo.org/records/4647952/files/Dataset_from_fundus_images_for_the_study_of_diabetic_retinopathy_V02.zip?download=1')]}
NOTE = []


def fetch(key):
    root = f'{DL}/{key}'
    if not SMOKE:
        os.makedirs(root, exist_ok=True)
        for name, url in URLS[key]:
            f = f'{root}/{name}'
            for attempt in range(4):
                try:
                    with requests.get(url, stream=True, timeout=60) as r:
                        r.raise_for_status()
                        with open(f, 'wb') as o:
                            shutil.copyfileobj(r.raw, o, 1 << 22)
                    if name.endswith('.zip'):
                        with zipfile.ZipFile(f) as z:
                            z.extractall(root)
                        os.remove(f)
                    break
                except Exception as e:
                    log(key, name, 'attempt', attempt, repr(e)[:300]); time.sleep(20)
            else:
                NOTE.append(f'{key}: {name} could not be downloaded')
        log('downloaded', key)
    tree = [os.path.relpath(os.path.join(a, x), root) for a, _, fs in os.walk(root) for x in fs]
    dirs = pd.Series([os.path.dirname(t) for t in tree]).value_counts()
    print(key, len(tree), 'files\n', dirs.head(40).to_string(), '\n', tree[:15], flush=True)
    open(f'{OUT}/tree_{key}.txt', 'w').write(dirs.to_string() + '\n' + '\n'.join(tree[:60]))
    return root


def tables(root):
    out = []
    for f in D.find_files(root, r'\.(csv|xlsx|xls)$'):
        try:
            t = pd.read_csv(f) if str(f).lower().endswith('csv') else pd.read_excel(f)
        except Exception as e:
            print('cannot read', f, e); continue
        t.columns = [str(c).strip() for c in t.columns]; print(f, t.shape, '\n', t.head(4).to_string(), flush=True); out.append((f, t))
    return out


def stem(x):
    return re.sub(r'\.(png|jpe?g|tiff?|bmp)$', '', os.path.basename(str(x).strip().replace('\\', '/')), flags=re.I).lower()


def match_column(t, stems):
    """The column that names the image files."""
    s = {c: t[c].map(stem).isin(stems).mean() for c in t.columns}
    c = max(s, key=s.get)
    return (c, s[c]) if s[c] > .5 else (None, s[c])


FD = [(r'diabetic', 'dr'), (r'glaucoma', 'glaucoma'), (r'cataract', 'cataract'), (r'normal|healthy', 'normal'), (r'hazy|media', 'media hazy'),
      (r'myop', 'myopic'), (r'disc|disk', 'optic disc disorder'), (r'vein|rvo', 'vein occlusion'), (r'hypertens', 'hypertensive')]


def fd_class(text):
    return next((v for p, v in FD if re.search(p, str(text), re.I)), None)


def load_fd3611(root):
    imgs = D.list_images(root); stems = {p.stem.lower() for p in imgs}; meta = {}
    for f, t in tables(root):
        c, share = match_column(t, stems)
        cl = next((k for k in t.columns if t[k].map(fd_class).notna().mean() > .9), None)
        pt = next((k for k in t.columns if 'patient' in k.lower()), None)
        NOTE.append(f'fd3611 table {os.path.basename(str(f))}: image column {c} ({share:.2f}), class column {cl}, patient column {pt}')
        if c is not None:
            for _, r in t.iterrows():
                meta[stem(r[c])] = (fd_class(r[cl]) if cl else None, str(r[pt]) if pt else None)
    recs, no = [], 0
    for p in imgs:
        folder = fd_class(' '.join(p.parts[len(os.fspath(root).split('/')) - 1:-1])) or fd_class(p.stem); m = meta.get(p.stem.lower(), (None, None)); c = m[0] or folder
        if c is None:
            no += 1; continue
        lab = {'normal': dict(dr=0, glaucoma=0, cataract=0)}.get(c, {c: 1} if c in TASKS else {})
        r = D._rec(p, 'fd3611', f'{c}_{p.stem}'.replace(' ', '_'), m[1] or p.stem, subset='fd3611:smartphone', **lab); r['cls'] = c; recs.append(r)
    NOTE.append(f'fd3611: {len(recs)} photos with a class, {no} without')
    return recs


def load_fdr26(root):
    imgs = D.list_images(root); by = {p.stem.lower(): p for p in imgs if 'vessel' not in str(p).lower() and 'mask' not in str(p).lower()}; recs = []
    for f, t in tables(root):
        c, share = match_column(t, set(by))
        g = [k for k in t.columns if k != c and pd.to_numeric(t[k], errors='coerce').dropna().isin(range(5)).all() and pd.to_numeric(t[k], errors='coerce').nunique() >= 4]
        g.sort(key=lambda k: not re.search(r'class|grade|dr|stage|label|diag|level', k, re.I)); pt = next((k for k in t.columns if 'patient' in k.lower()), None)
        NOTE.append(f'fdr26 table {os.path.basename(str(f))}: image column {c} ({share:.2f}), grade columns {g}, patient column {pt}')
        if c is None or not g or recs:
            continue
        for _, r in t.iterrows():
            p, v = by.get(stem(r[c])), pd.to_numeric(r[g[0]], errors='coerce')
            if p is not None and v == v:
                x = D._rec(p, 'fdr26', p.stem, str(r[pt]) if pt else p.stem, dr_grade=int(v)); x['cls'] = f'DR {int(v)}'; recs.append(x)
    if not recs:
        for p in imgs:
            m = re.search(r'(?:^|[^0-9])([0-4])(?:[^0-9]|$)', p.parent.name)
            if m:
                x = D._rec(p, 'fdr26', f'{p.parent.name}_{p.stem}', p.stem, dr_grade=int(m[1])); x['cls'] = f'DR {m[1]}'; recs.append(x)
        NOTE.append(f'fdr26: grades taken from folder names, {len(recs)} photos')
    return recs


def load_pydr(root):
    recs = []
    for p in D.list_images(root):
        d = ' '.join(p.parts[len(os.fspath(root).split('/')):-1]).lower(); n = p.parent.name.lower() or d
        g = 0 if re.search(r'no.?dr|no.?signs|normal|sin', n) else 4 if re.search(r'pdr', n) and not re.search(r'npdr', n) else 3 if 'severe' in n else 2 if 'moderate' in n else 1 if re.search(r'mild|early', n) else None
        if g is not None:
            x = D._rec(p, 'pydr', f'{p.parent.name}_{p.stem}'.replace(' ', '_'), f'{p.parent.name}_{p.stem}', dr_grade=g); x['cls'] = f'DR {g}'; recs.append(x)
    NOTE.append(f'pydr: {len(recs)} photos')
    return recs


NEWD = {}


def build():
    parts = []
    for key, f in [('fd3611', load_fd3611), ('fdr26', load_fdr26), ('pydr', load_pydr)]:
        try:
            recs = f(fetch(key))
            if not recs:
                NOTE.append(f'{key}: no labelled photos found'); continue
            df, th = D.process_images(recs, DATA); parts.append((df, th)); log(key, len(df), df.cls.value_counts().to_dict())
            if not SMOKE:
                shutil.rmtree(f'{DL}/{key}', ignore_errors=True)
        except Exception as e:
            NOTE.append(f'{key} failed: {e!r}'); traceback.print_exc()
    N, th = pd.concat([a for a, _ in parts], ignore_index=True), np.concatenate([b for _, b in parts])
    tv = shallow('thumbs_v6.npy'); drop = np.zeros(len(N), bool)
    if tv and 'phash' in L.columns:
        t6 = np.load(tv[0]); ok = len(t6) == len(L)
        if ok:
            ph = np.concatenate([L.phash.values, N.phash.values]).astype(np.int64).view(np.uint64)
            for a, b in D.find_duplicates(ph, np.concatenate([t6, th]).astype(np.float16)):
                a, b = min(a, b), max(a, b)
                if b >= len(L):
                    drop[b - len(L)] = True
        NOTE.append(f'near copies of v6 or of each other dropped: {pd.Series(N.dataset[drop]).value_counts().to_dict()}' if ok else 'thumbs do not match the labels, no copy check')
    N = N[~drop].reset_index(drop=True); N['split'] = 'test_ext'; N.to_csv(f'{OUT}/labels_v7new.csv', index=False); np.save(f'{OUT}/thumbs_v7new.npy', th[~drop])
    with tarfile.open(f'{OUT}/img_v7new.tar', 'w') as tar:
        for p in N.path:
            tar.add(os.path.join(DATA, p), arcname=p)
    NEWD['N'] = N; R['counts'] = {f'{a}|{b}': int(v) for (a, b), v in N.groupby(['dataset', 'cls']).size().items()}
    MD.extend(['## Data', '', '| set | class | photos | patients |', '|---|---|---|---|'] + [f'| {a} | {b} | {len(g)} | {g.patient.nunique()} |' for (a, b), g in N.groupby(['dataset', 'cls'])] + [''] + [f'- {n}' for n in NOTE] + [''])
    cl = list(N.groupby(['dataset', 'cls']).groups); rows = []
    for a, b in cl:
        g = N[(N.dataset == a) & (N.cls == b)]; im = read(g.sample(min(7, len(g)), random_state=0), 200); im += [np.zeros((200, 200, 3), np.uint8)] * (7 - len(im))
        s = np.hstack(im).copy(); cv2.putText(s, f'{a}: {b}', (6, 22), 0, .7, (255, 255, 255), 2); rows.append(s)
    cv2.imwrite(f'{OUT}/samples_v7new.jpg', cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])


def cluster_auc(y, p, pat, n=1000, seed=0):
    """AUC with a patient-level bootstrap: both eyes of one person are drawn together."""
    rng = np.random.default_rng(seed); u, inv = np.unique(pat, return_inverse=True); idx = [np.where(inv == i)[0] for i in range(len(u))]; a = []
    for _ in range(n):
        s = np.concatenate([idx[i] for i in rng.integers(len(u), size=len(u))])
        if 0 < y[s].sum() < len(s):
            a.append(roc_auc_score(y[s], p[s]))
    return float(roc_auc_score(y, p)), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def few_shot(y, p, k, reps=300):
    """Threshold from k labelled photos of the new camera, tested on the rest."""
    rng = np.random.default_rng(1); r = []
    for _ in range(reps):
        s = rng.permutation(len(y)); a, b = s[:k], s[k:]
        if 2 < y[a].sum() < k - 2:
            f = p[b] >= B.best_threshold(y[a], p[a]); r.append((f[y[b] == 1].mean(), (~f[y[b] == 0]).mean()))
    return np.mean(r, 0).tolist() if r else [np.nan] * 2


def evaluate():
    import onnxruntime as ort
    N = NEWD['N']; ims = read(N, 512); g = f'{REPO}/model_bundle/research/quality_gate_v3'; thg = json.load(open(g + '.json'))['reject_threshold']
    s = ort.InferenceSession(g + '.onnx', providers=['CPUExecutionProvider']); mu, sd = np.array(T.MEAN).reshape(1, 1, 3), np.array(T.STD).reshape(1, 1, 3); Q = []
    for i in range(0, len(ims), 32):
        z = s.run(None, {'image': np.stack([((cv2.resize(x, (384, 384), interpolation=cv2.INTER_AREA) - mu) / sd).transpose(2, 0, 1) for x in ims[i:i + 32]]).astype(np.float32)})[0]
        e = np.exp(z - z.max(1, keepdims=True)); Q.append(e / e.sum(1, keepdims=True))
    Q = np.concatenate(Q); keep = Q[:, 2] + Q[:, 3] <= thg; log('gate done')
    P = {'old v4 (no adapter training)': infer(ims, OLD), 'new v6 ensemble': infer(ims, NEW), **{k: infer(ims, [k]) for k in NEW}}
    out = N.copy(); out['gate_bad'] = Q[:, 2] + Q[:, 3]; out['gate_not_retina'] = Q[:, 3]
    for n in ('old v4 (no adapter training)', 'new v6 ensemble'):
        for t in TASKS:
            out[f'{n[:3]}_{t}'] = P[n][t]
    out.to_csv(f'{OUT}/predictions_v7new.csv', index=False)
    thr = {m: {t: B.best_threshold(*yp(ens(mem, 'val'), t)) for t in TASKS} for m, mem in [('old v4 (no adapter training)', OLD), ('new v6 ensemble', NEW)] + [(k, [k]) for k in NEW]}
    MD.extend(['## Results on clinics never seen in training', '', 'Thresholds come from our own validation set, not from these clinics. "50 photos" = the threshold is set on 50 labelled photos of that clinic, the rest is the test.', '',
               '| set and question | n (sick) | model | AUC [95% CI, by patient] | sensitivity / specificity, val threshold | with 50 photos |', '|---|---|---|---|---|---|'])
    d, c = N.dataset.values, N.cls.values; grade = N.dr_grade.values; R['auc'] = {}; R['gate'] = {}; tests = []
    fd = d == 'fd3611'
    for t in TASKS:
        tests.append((f'FD3611 (smartphone): {t} vs normal', t, fd & np.isin(c, [t, 'normal']), c == t))
        tests.append((f'FD3611 (smartphone): {t} vs all eight other classes', t, fd, c == t))
    tests.append(('FD3611 (smartphone): cataract vs media hazy (hard)', 'cataract', fd & np.isin(c, ['cataract', 'media hazy']), c == 'cataract'))
    for k, nm in [('fdr26', 'FDR26 (Morocco)'), ('pydr', 'PYDR (Paraguay)')]:
        tests.append((f'{nm}: any DR vs none', 'dr', d == k, grade >= 1)); tests.append((f'{nm}: referable DR (stage 2+) vs 0-1', 'dr', d == k, grade >= 2))
    for name, t, m, pos in tests:
        y = pos[m].astype(int)
        if y.sum() < 5 or (1 - y).sum() < 5:
            continue
        for n in P:
            p = P[n][t][m]; r = cluster_auc(y, p, N.patient.values[m]); f = p >= thr[n][t]; q = [float(f[y == 1].mean()), float((~f[y == 0]).mean())]; fs = few_shot(y, p, 50)
            R['auc'][f'{name}|{n}'] = [*r, *q, *fs, int(m.sum()), int(y.sum())]
            MD.append(f'| {name} | {m.sum()} ({y.sum()}) | {n} | {fmt(r)} | {q[0]:.2f} / {q[1]:.2f} | {fs[0]:.2f} / {fs[1]:.2f} |')
        mk = m & keep; yk = pos[mk].astype(int)
        if yk.sum() > 5 and (1 - yk).sum() > 5:
            r = cluster_auc(yk, P['new v6 ensemble'][t][mk], N.patient.values[mk]); R['auc'][f'{name}|new, gate accepted'] = [*r, int(mk.sum()), int(yk.sum())]
            MD.append(f'| {name} | {mk.sum()} ({yk.sum()}) | new v6 ensemble, only photos the filter accepts | {fmt(r)} | | |')
    MD.extend(['', '## Photo filter v3 on these clinics', '', '| set | class | refused | named "not a retina" |', '|---|---|---|---|'])
    for (a, b), g in out.groupby(['dataset', 'cls']):
        r = [float((g.gate_bad > thg).mean()), float((Q[g.index].argmax(1) == 3).mean())]; R['gate'][f'{a}|{b}'] = r; MD.append(f'| {a} | {b} | {r[0]:.1%} | {r[1]:.1%} |')
    MD.append('')
    from sklearn.metrics import roc_curve
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
    for ax, t in zip(axes, TASKS):
        for name, tt, m, pos in tests:
            if tt == t and ('vs normal' in name or 'any DR' in name) and 5 < pos[m].sum() < m.sum() - 5:
                y, p = pos[m].astype(int), P['new v6 ensemble'][t][m]; x, z, _ = roc_curve(y, p); ax.plot(x, z, lw=2.4, label=f'{name.split(":")[0]}: AUC {roc_auc_score(y, p):.2f}')
        ax.plot([0, 1], [0, 1], '--', c='#5F5E5A'); ax.set_title(RU[t], fontsize=13); ax.set_xlabel('ложные тревоги среди здоровых'); ax.set_ylabel('найдено больных'); ax.legend(frameon=False, labelcolor=FG, loc='lower right', fontsize=9)
    fig.suptitle('Клиники, которых ИИ никогда не видел', fontsize=15); fig.savefig(f'{OUT}/Q_new_clinics_roc.png', dpi=150); plt.close(fig)


run(load_models, 1200)
run(build, 10800)
run(evaluate, 7200)
log('ALL DONE'); print('\n'.join(MD))
