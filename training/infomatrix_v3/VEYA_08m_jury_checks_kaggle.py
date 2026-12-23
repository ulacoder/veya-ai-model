# VEYA 08m: the checks an AI jury will ask for (Infomatrix Asia 2027).
#  A. Ensemble ablation with 95% bootstrap CIs: each model alone, pairs, the 3-model ensemble (+effv2s_v5),
#     on the internal test, the test through the adapter simulation and every external source.
#  B. Calibration: reliability diagram and ECE of the ensemble before / after temperature scaling (T fitted on val).
#  C. Cataract is not a blur detector: healthy and cataract test photos blurred with growing sigma; how often each
#     head fires. A blur detector would flag blurred healthy eyes as cataract.
#  D. Breaking the circular test: a SECOND adapter simulator written independently of the training one
#     (barrel distortion, double central lens reflection like the real adapter, ring reflections, chromatic
#     aberration, coloured edge flare, motion blur, different noise/JPEG ranges). The models never saw it.
#  E. Speed: CPU and GPU latency per photo for each model and the ensemble.
# Kaggle, GPU T4, Internet ON. Attach outputs of 08a, 08a5, 08a6 (images), 08b (effv2s, convnext, vit), 08f
# (effv2s_ad, effv2s_v5), 08i (convnext_ad, vit_ad, labels_v6), 08j (merged predictions).
# Output /kaggle/working/r08m: CHECKS_08m.md, checks_08m.json, PNG figures.
import os, sys, glob, json, time, tarfile, subprocess, traceback, signal
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'timm'], check=False, timeout=600)
if not os.path.exists('/tmp/vr'):
    subprocess.run(['git', 'clone', '--depth', '1', '-b', 'data-v4-08.12',
                    'https://github.com/ulacoder/veya-ai-model.git', '/tmp/vr'], check=True)
sys.path.insert(0, '/tmp/vr/training/veya_v2')
import numpy as np, pandas as pd, cv2, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import train as T
import brain as B

T0 = time.time()
DATA, OUT = '/tmp/veya_data', '/kaggle/working/r08m'
os.makedirs(DATA, exist_ok=True); os.makedirs(OUT, exist_ok=True)
log = lambda *a: print(f'[{(time.time()-T0)/60:5.1f} min]', *a, flush=True)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
BG, FG = '#0E1116', '#E8EAED'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.facecolor': BG, 'figure.facecolor': BG, 'text.color': FG,
                     'axes.labelcolor': FG, 'xtick.color': FG, 'ytick.color': FG, 'axes.edgecolor': '#5F5E5A'})
R, MD = {}, ['# VEYA 08m: checks for the jury', '']


class Timeout(Exception):
    pass


def _alarm(*_):
    raise Timeout()


signal.signal(signal.SIGALRM, _alarm)


def run(fn, limit=1800):
    signal.alarm(limit)
    try:
        fn()
    except Exception:
        log('FAILED', fn.__name__); traceback.print_exc()
    finally:
        signal.alarm(0)
    json.dump(R, open(f'{OUT}/checks_08m.json', 'w'), indent=1, default=float)
    open(f'{OUT}/CHECKS_08m.md', 'w').write('\n'.join(MD))


NB = [d for d in glob.glob('/kaggle/input/notebooks/*/*') + glob.glob('/kaggle/input/veya-*') if os.path.isdir(d)]
shallow = lambda pat: [f for d in NB for dep in ('', '*/', '*/preds/', '*/*/', '*/*/*/') for f in glob.glob(f'{d}/{dep}{pat}')]
L = pd.read_csv(shallow('labels_v6.csv')[0], low_memory=False)
L['image_id'] = L['image_id'].astype(str)
L['src'] = np.where(L.dataset.isin(['smdg', 'chaksu']), L.subset.astype(str), L.dataset.astype(str))
LI = L.set_index('image_id')
TASKS = ['dr', 'glaucoma', 'cataract']
EXT = {'dr': ['idrid'], 'glaucoma': ['chaksu_test:Remidio', 'brg', 'smdg:PAPILA'], 'cataract': []}


def load_pred(m, sp):
    f = sorted(shallow(f'{m}_{sp}.npz'), key=lambda x: '/r08j/' not in x)
    if not f:
        return None
    z = np.load(f[0], allow_pickle=True)
    return pd.DataFrame({k: z[k] for k in TASKS}, index=z['image_id'].astype(str))


PRED = {}


def ens(members, sp):
    ds = []
    for m in members:
        if (m, sp) not in PRED:
            PRED[(m, sp)] = load_pred(m, sp)
        ds.append(PRED[(m, sp)])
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


def boot_auc(y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    a = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        a.append(roc_auc_score(y[idx], p[idx]))
    return float(roc_auc_score(y, p)), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


# ------------------------------------------------------------------ A. ablation with CIs
def check_ablation():
    combos = {'effv2s_ad': ['effv2s_ad'], 'convnext_ad': ['convnext_ad'], 'vit_ad': ['vit_ad'],
              'effv2s_ad+convnext_ad': ['effv2s_ad', 'convnext_ad'], 'effv2s_ad+vit_ad': ['effv2s_ad', 'vit_ad'],
              'convnext_ad+vit_ad': ['convnext_ad', 'vit_ad'],
              'ENSEMBLE 3 (adapter)': ['effv2s_ad', 'convnext_ad', 'vit_ad'],
              'ENSEMBLE 4 (+effv2s_v5)': ['effv2s_ad', 'convnext_ad', 'vit_ad', 'effv2s_v5'],
              'old ensemble v4 (no adapter sim)': ['effv2s', 'convnext', 'vit']}
    cols = [(t, 'test', None) for t in TASKS] + [(t, 'test_ad', None) for t in TASKS] + \
           [(t, 'test_ext', s) for t in TASKS for s in EXT[t]]
    R['ablation'] = {}
    head = '| model | ' + ' | '.join(f'{t} {sp}{"/" + s if s else ""}' for t, sp, s in cols) + ' |'
    MD.extend(['## A. Ensemble ablation, AUC [95% bootstrap CI]', '', head, '|' + '---|' * (len(cols) + 1)])
    for name, mem in combos.items():
        row = []
        for t, sp, s in cols:
            P = ens(mem, sp)
            if P is None:
                row.append('-'); continue
            y, p = yp(P, t, s)
            a, lo, hi = boot_auc(y, p)
            R['ablation'][f'{name}|{t}|{sp}|{s}'] = [a, lo, hi, int(len(y)), int(y.sum())]
            row.append(f'{a:.3f} [{lo:.3f}-{hi:.3f}]')
        MD.append(f'| {name} | ' + ' | '.join(row) + ' |')
        log('ablation', name)
    MD.append('')


# ------------------------------------------------------------------ B. calibration
def check_calibration():
    mem = ['effv2s_ad', 'convnext_ad', 'vit_ad']
    Pv, Pt = ens(mem, 'val'), ens(mem, 'test')
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    MD.extend(['## B. Calibration (expected calibration error, 15 bins)', '', '| task | ECE before | T | ECE after |', '|---|---|---|---|'])
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    R['calibration'] = {}
    for ax, t in zip(axes, TASKS):
        yv, pv = yp(Pv, t); y, p = yp(Pt, t)
        zv, z = logit(pv), logit(p)
        Ts = np.linspace(0.3, 3, 271)
        nll = [np.mean(np.logaddexp(0, zv / s) - yv * zv / s) for s in Ts]
        Tb = float(Ts[int(np.argmin(nll))])
        pc = 1 / (1 + np.exp(-z / Tb))

        def ece(y, p, nb=15):
            b = np.minimum((p * nb).astype(int), nb - 1)
            return float(sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean() for i in range(nb) if (b == i).any()))

        e0, e1 = ece(y, p), ece(y, pc)
        R['calibration'][t] = {'ece_before': e0, 'T': Tb, 'ece_after': e1}
        MD.append(f'| {t} | {e0:.3f} | {Tb:.2f} | {e1:.3f} |')
        for pp, lab, c in [(p, f'до (ECE {e0:.3f})', '#8A8F98'), (pc, f'после T={Tb:.2f} (ECE {e1:.3f})', '#5DCAA5')]:
            bins = np.linspace(0, 1, 11); mid = (bins[1:] + bins[:-1]) / 2
            fr = [y[(pp >= bins[i]) & (pp < bins[i + 1])].mean() if ((pp >= bins[i]) & (pp < bins[i + 1])).sum() > 20 else np.nan for i in range(10)]
            ax.plot(mid, fr, 'o-', c=c, lw=2, label=lab)
        ax.plot([0, 1], [0, 1], '--', c='#5F5E5A'); ax.set_title(t, fontsize=13)
        ax.set_xlabel('вероятность от ИИ'); ax.set_ylabel('доля реально больных'); ax.legend(frameon=False, labelcolor=FG)
    fig.suptitle('Калибровка: совпадает ли «вероятность 70%» с реальной долей больных (внутренний тест)', fontsize=14)
    fig.savefig(f'{OUT}/B_calibration.png', dpi=150, bbox_inches='tight'); plt.close(fig)
    MD.append('')
    log('calibration done')


# ------------------------------------------------------------------ models for C, D, E
MODELS = {}


def load_models():
    for t in shallow('img_*.tar'):
        with tarfile.open(t) as tar:
            tar.extractall(DATA)
        log('extracted', os.path.basename(t))
    for key in ['effv2s_ad', 'convnext_ad', 'vit_ad', 'effv2s', 'convnext', 'vit']:
        f = shallow(f'models/{key}/best.pt')
        if not f:
            log('no checkpoint', key); continue
        ck = torch.load(f[0], map_location='cpu', weights_only=False)
        m = T.build_model(key, pretrained=False); m.load_state_dict(ck['model']); m.to(DEV).eval()
        MODELS[key] = (m, ck['cfg']['size'])
        log('model', key)


@torch.no_grad()
def infer(keys, paths, fn=None, base=512, bs=32):
    """Mean sigmoid over models; fn transforms the 512px RGB uint8 image before each model's resize."""
    imgs = []
    for p in paths:
        im = T.load_image(os.path.join(DATA, p), base)
        imgs.append(fn(im) if fn is not None else im)
    out = {t: np.zeros(len(paths)) for t in TASKS}
    for k in keys:
        m, size = MODELS[k]
        for i in range(0, len(imgs), bs):
            x = np.stack([cv2.resize(np.ascontiguousarray(a), (size, size), interpolation=cv2.INTER_AREA) for a in imgs[i:i + bs]]).astype(np.float32)
            x = torch.from_numpy(((x - T.MEAN) / T.STD).transpose(0, 3, 1, 2)).to(DEV)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=DEV == 'cuda'):
                o = m(x)
            for t in TASKS:
                out[t][i:i + bs] += torch.sigmoid(o[t].float()).cpu().numpy() / len(keys)
    return out


NEW, OLD = ['effv2s_ad', 'convnext_ad', 'vit_ad'], ['effv2s', 'convnext', 'vit']


# ------------------------------------------------------------------ C. cataract vs blur
def check_blur():
    Pv = ens(NEW, 'val'); thr = {t: B.best_threshold(*yp(Pv, t)) for t in TASKS}
    d = L[L.split == 'test']
    healthy = d[(d.cataract == 0) & (d.dr != 1) & (d.glaucoma != 1)].sample(400, random_state=0)
    cat = d[d.cataract == 1].sample(min(400, (d.cataract == 1).sum()), random_state=0)
    sig = [0, 2, 4, 8, 12]
    R['blur'] = {'thresholds': thr}
    MD.extend(['## C. Is cataract a blur detector?', '',
               'Share of photos the ensemble flags (val thresholds). A blur detector would flag blurred healthy eyes.', '',
               '| photos | blur sigma (px at 512) | cataract flagged | DR flagged | glaucoma flagged |', '|---|---|---|---|---|'])
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, g in [('healthy', healthy), ('cataract', cat)]:
        rates = []
        for s in sig:
            fn = (lambda im, s=s: cv2.GaussianBlur(im, (0, 0), s)) if s else None
            o = infer(NEW, g.path.tolist(), fn)
            r = {t: float((o[t] >= thr[t]).mean()) for t in TASKS}
            R['blur'][f'{name}|{s}'] = r
            rates.append(r['cataract'])
            MD.append(f'| {name} (n={len(g)}) | {s} | {r["cataract"]:.2f} | {r["dr"]:.2f} | {r["glaucoma"]:.2f} |')
        ax.plot(sig, rates, 'o-', lw=2.5, c='#D4537E' if name == 'cataract' else '#5DCAA5',
                label='снимки с катарактой' if name == 'cataract' else 'здоровые снимки')
        log('blur', name)
    ax.set_xlabel('сила размытия (σ, пикселей)'); ax.set_ylabel('доля снимков с флагом «катаракта»'); ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, labelcolor=FG)
    ax.set_title('Проверка: катаракта ≠ просто размытый снимок', fontsize=13)
    fig.savefig(f'{OUT}/C_cataract_vs_blur.png', dpi=150, bbox_inches='tight'); plt.close(fig)
    MD.append('')


# ------------------------------------------------------------------ D. independent adapter simulator
def adapter_sim_v2(im, rng):
    """Written separately from train.adapter_sim, modelled on real Veya adapter frames: barrel distortion, a pair of
    bright central dots + bluish haze (lens back-reflections), faint concentric rings, chromatic aberration, an orange
    flare on one edge, a circular aperture with a soft rim, motion blur, shot noise, JPEG."""
    s = im.shape[0]
    x = im.astype(np.float32)
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    c = s / 2
    r = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / c
    k = rng.uniform(0.05, 0.18)                                   # barrel distortion
    f = 1 + k * r ** 2
    mapx, mapy = (c + (xx - c) / f).astype(np.float32), (c + (yy - c) / f).astype(np.float32)
    x = cv2.remap(x, mapx, mapy, cv2.INTER_LINEAR, borderValue=0)
    sh = rng.uniform(0.5, 2.0)                                     # chromatic aberration: R and B scaled apart
    for ch, sc in ((0, 1 + sh / s * 2), (2, 1 - sh / s * 2)):
        M = cv2.getRotationMatrix2D((c, c), 0, sc)
        x[..., ch] = cv2.warpAffine(x[..., ch], M, (s, s), borderValue=0)
    ap = rng.uniform(0.70, 0.95)                                   # aperture
    x *= np.clip((ap - r) / 0.06, 0, 1)[..., None] * (1 - 0.35 * np.clip(r / ap, 0, 1) ** 2)[..., None]
    haze = np.exp(-(r / rng.uniform(0.12, 0.3)) ** 2)              # bluish central haze
    x += haze[..., None] * np.array([40, 55, 80]) * rng.uniform(0.4, 1.0)
    for dx in (-1, 1):                                             # two central reflection dots
        gx, gy = c + dx * rng.uniform(0.02, 0.05) * s, c + rng.uniform(-0.03, 0.03) * s
        x += 230 * np.exp(-(((xx - gx) ** 2 + (yy - gy) ** 2) / (rng.uniform(0.006, 0.015) * s) ** 2))[..., None]
    for rr in rng.uniform(0.2, 0.8, 3):                            # faint concentric rings
        x += 14 * np.exp(-((r - rr) / 0.01) ** 2)[..., None]
    a = rng.uniform(0, 2 * np.pi)                                  # orange flare at an edge
    fx, fy = c + 0.8 * ap * c * np.cos(a), c + 0.8 * ap * c * np.sin(a)
    x += np.exp(-(((xx - fx) ** 2 + (yy - fy) ** 2) / (0.12 * s) ** 2))[..., None] * np.array([150, 70, 20]) * rng.uniform(0.3, 1)
    L_ = int(rng.integers(3, 9)); kern = np.zeros((L_, L_), np.float32); kern[L_ // 2] = 1 / L_   # motion blur
    kern = cv2.warpAffine(kern, cv2.getRotationMatrix2D((L_ / 2, L_ / 2), rng.uniform(0, 180), 1), (L_, L_))
    x = cv2.filter2D(x, -1, kern / max(kern.sum(), 1e-6))
    x = rng.poisson(np.clip(x, 0, 255) * 0.5) / 0.5 + rng.normal(0, 3, x.shape)   # shot + read noise
    x = np.clip(x, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode('.jpg', x, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(25, 70))])
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)


def check_sim_v2():
    d = L[L.split == 'test']
    parts = []
    for t in TASKS:
        g = d[d[t] >= 0]
        parts.append(g[g[t] == 1].sample(min(700, (g[t] == 1).sum()), random_state=1))
        parts.append(g[g[t] == 0].sample(700, random_state=1))
    e = L[(L.split == 'test_ext') & L.src.isin(['idrid', 'chaksu_test:Remidio', 'brg'])]
    s = pd.concat(parts + [e]).drop_duplicates('image_id').reset_index(drop=True)
    R['sim_v2'] = {}
    MD.extend(['## D. Independent adapter simulator (never used in training), AUC [95% CI]', '',
               '| set | task | old v4 ensemble: clean | old: sim v2 | new adapter ensemble: clean | new: sim v2 |', '|---|---|---|---|---|---|'])
    outs = {}
    for name, keys in (('old', OLD), ('new', NEW)):
        if not all(k in MODELS for k in keys):
            continue
        outs[(name, 'clean')] = infer(keys, s.path.tolist())
        outs[(name, 'v2')] = infer(keys, s.path.tolist(), lambda im, _c=[0]: adapter_sim_v2(im, np.random.default_rng(777 + (_c.__setitem__(0, _c[0] + 1) or _c[0]))))
        log('sim v2', name)
    for setname, mask in [('internal test', s.split.values == 'test'), ('IDRiD', s.src.values == 'idrid'),
                          ('Chákṣu Remidio', s.src.values == 'chaksu_test:Remidio'), ('Brazil Glaucoma', s.src.values == 'brg')]:
        for t in TASKS:
            y = s[t].values.astype(int); m = mask & (y >= 0)
            if m.sum() < 40 or len(set(y[m])) < 2:
                continue
            cells = []
            for name in ('old', 'new'):
                for v in ('clean', 'v2'):
                    if (name, v) not in outs:
                        cells.append('-'); continue
                    a, lo, hi = boot_auc(y[m], outs[(name, v)][t][m], n=500)
                    R['sim_v2'][f'{setname}|{t}|{name}|{v}'] = [a, lo, hi]
                    cells.append(f'{a:.3f} [{lo:.3f}-{hi:.3f}]')
            MD.append(f'| {setname} | {t} | ' + ' | '.join(cells) + ' |')
    rng = np.random.default_rng(5)
    ex = [T.load_image(os.path.join(DATA, p), 512) for p in s.path.sample(4, random_state=3)]
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for j, im in enumerate(ex):
        axes[0, j].imshow(im); axes[1, j].imshow(adapter_sim_v2(im, rng))
        axes[0, j].axis('off'); axes[1, j].axis('off')
    axes[0, 0].set_title('исходные', loc='left'); axes[1, 0].set_title('независимый симулятор v2 (не использовался в обучении)', loc='left')
    fig.savefig(f'{OUT}/D_sim_v2_examples.png', dpi=130, bbox_inches='tight'); plt.close(fig)
    MD.append('')


# ------------------------------------------------------------------ E. speed
def check_speed():
    MD.extend(['## E. Speed per photo', '', '| model | GPU T4 ms | CPU ms (4 threads) |', '|---|---|---|'])
    R['speed'] = {}
    torch.set_num_threads(4)
    for k in NEW:
        m, size = MODELS[k]
        x = torch.randn(1, 3, size, size)
        res = []
        for dev in ('cuda', 'cpu'):
            if dev == 'cuda' and DEV != 'cuda':
                res.append(float('nan')); continue
            mm = m.to(dev); xx = x.to(dev)
            with torch.no_grad():
                for _ in range(3):
                    mm(xx)
                if dev == 'cuda':
                    torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(10):
                    mm(xx)
                if dev == 'cuda':
                    torch.cuda.synchronize()
            res.append((time.time() - t0) / 10 * 1000)
        m.to(DEV)
        R['speed'][k] = res
        MD.append(f'| {k} | {res[0]:.0f} | {res[1]:.0f} |')
    tot = [sum(R['speed'][k][i] for k in NEW) for i in range(2)]
    MD.append(f'| ensemble of 3 | {tot[0]:.0f} | {tot[1]:.0f} |'); MD.append('')


# ------------------------------------------------------------------ F. leakage audit + per-source AUC
EMB = r"""
import sys, numpy as np, pandas as pd, torch, glob
sys.path.insert(0, "/tmp/vr/training/veya_v2")
import train as T
df = pd.read_csv("/tmp/m_emb_rows.csv")
f = sys.argv[1]
ck = torch.load(f, map_location="cpu", weights_only=False)
m = T.build_model("effv2s_ad", pretrained=False); m.load_state_dict(ck["model"]); m.cuda().eval()
r = T.predict(m, df, "/tmp/veya_data", 384, bs=128, tta=False, device="cuda", return_emb=True, workers=4)
np.save("/tmp/m_emb.npy", r["emb"])
print("emb done", r["emb"].shape, flush=True)
"""


def check_leakage():
    rows = L[L.split.isin(['train', 'val']) | ((L.split == 'test_ext') & L.src.isin(['idrid', 'chaksu_test:Remidio', 'brg', 'smdg:PAPILA']))]
    rows[['image_id', 'path'] + list(T.HEADS)].to_csv('/tmp/m_emb_rows.csv', index=False)
    open('/tmp/m_emb.py', 'w').write(EMB)
    ck = shallow('models/effv2s_ad/best.pt')[0]
    p = subprocess.run([sys.executable, '-u', '/tmp/m_emb.py', ck], timeout=3300, capture_output=True, text=True)
    print(p.stdout[-2000:], p.stderr[-2000:])
    E = torch.from_numpy(np.load('/tmp/m_emb.npy').astype(np.float32)).cuda()
    E = torch.nn.functional.normalize(E, dim=1)
    is_tr = torch.from_numpy((rows.split.isin(['train', 'val'])).values).cuda()
    Etr = E[is_tr]
    ext = rows[~rows.split.isin(['train', 'val'])].reset_index(drop=True)
    Eex = E[~is_tr]
    best = []
    for i in range(0, len(Eex), 512):
        best.append((Eex[i:i + 512] @ Etr.T).max(1).values.cpu().numpy())
    best = np.concatenate(best)
    ext['nn_cos'] = best
    ext.to_csv(f'{OUT}/leakage_nearest_train.csv', index=False)
    R['leakage'] = {}
    MD.extend(['## F. Leakage audit: nearest training photo for every external photo (EfficientNet embeddings, cosine)', '',
               '| external set | n | cos>0.98 | cos>0.95 | median cos | AUC all | AUC without cos>0.95 |', '|---|---|---|---|---|---|---|'])
    P = ens(NEW, 'test_ext')
    for s in ['idrid', 'chaksu_test:Remidio', 'brg', 'smdg:PAPILA']:
        g = ext[ext.src == s]
        t = 'dr' if s == 'idrid' else 'glaucoma'
        y, pp = yp(P, t, s)
        ids = P.index[(LI.loc[P.index, 'src'].values == s) & (LI.loc[P.index, t].values >= 0)]
        keep = ~ids.isin(g.image_id[g.nn_cos > 0.95])
        a_all = roc_auc_score(y, pp)
        a_keep = roc_auc_score(y[keep], pp[keep]) if keep.sum() > 30 and len(set(y[keep])) == 2 else float('nan')
        R['leakage'][s] = {'n': len(g), 'gt098': int((g.nn_cos > 0.98).sum()), 'gt095': int((g.nn_cos > 0.95).sum()),
                           'median': float(g.nn_cos.median()), 'auc_all': a_all, 'auc_clean': a_keep}
        MD.append(f'| {s} | {len(g)} | {(g.nn_cos > 0.98).sum()} | {(g.nn_cos > 0.95).sum()} | {g.nn_cos.median():.3f} | {a_all:.3f} | {a_keep:.3f} |')
    MD.append('')
    # per-source AUC on the internal test (a pooled AUC can be inflated if the model recognises the source)
    MD.extend(['## G. Internal test AUC by source (adapter ensemble) and the mean over sources', '', '| task | source | n (pos) | AUC |', '|---|---|---|---|'])
    Pt = ens(NEW, 'test')
    R['per_source'] = {}
    for t in TASKS:
        aucs = []
        for s in sorted(set(LI.loc[Pt.index, 'src'])):
            y, pp = yp(Pt, t, s)
            if len(y) >= 30 and 5 <= y.sum() <= len(y) - 5:
                a = roc_auc_score(y, pp); aucs.append(a)
                R['per_source'][f'{t}|{s}'] = [a, int(len(y)), int(y.sum())]
                MD.append(f'| {t} | {s} | {len(y)} ({y.sum()}) | {a:.3f} |')
        if aucs:
            R['per_source'][f'{t}|MEAN'] = float(np.mean(aucs))
            MD.append(f'| **{t}** | **mean over {len(aucs)} sources** | | **{np.mean(aucs):.3f}** |')
    MD.append('')


run(check_ablation)
run(check_calibration)
run(load_models)
run(check_speed, 600)
run(check_blur, 1800)
run(check_sim_v2, 2400)
run(check_leakage, 3500)
log('DONE 08m')
print('\n'.join(MD))
