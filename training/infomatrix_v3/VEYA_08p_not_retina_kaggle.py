# VEYA 08p: the photo gate learns a fourth answer, "this is not a retina" (Infomatrix Asia 2027).
# Why: on a real adapter video the 08p gate gave its best scores to frames of skin and eyelid: it had only ever seen retinas,
# so a smooth orange picture looked like a clean photo. Classes now: good / usable / reject / not retina.
# Negatives: everyday photos (Oxford-IIIT Pet, trainval), half of the texture classes of DTD, made skin-like gradients and
# empty adapter frames, also tinted orange, cut to a circle and put behind real adapter reflections (empty frame A).
# Unseen in training and used as tests: Pet test images, the other DTD classes, photos of flowers (Flowers102), reflections B.
# Everything else (EyeQ grades, patient split, fixed threshold rule, tests) is as in 08p v2.1.
# Kaggle, GPU T4, Internet ON, inputs as in 08p. Output /kaggle/working/r08p.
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
DATA, OUT = os.environ.get('VEYA_DATA', '/tmp/veya_data'), os.environ.get('VEYA_OUT', '/kaggle/working/r08p')
os.makedirs(DATA, exist_ok=True); os.makedirs(OUT, exist_ok=True)
log = lambda *a: print(f'[{(time.time()-T0)/60:5.1f} min]', *a, flush=True)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0)
BG, FG = '#0E1116', '#E8EAED'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.facecolor': BG, 'figure.facecolor': BG, 'text.color': FG,
                     'axes.labelcolor': FG, 'xtick.color': FG, 'ytick.color': FG, 'axes.edgecolor': '#5F5E5A',
                     'figure.constrained_layout.use': True})
R, MD = {}, ['# VEYA 08p: photo gate v3 with a "not a retina" answer', '']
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
    json.dump(R, open(f'{OUT}/checks_08p.json', 'w'), indent=1, default=float)
    open(f'{OUT}/CHECKS_08p.md', 'w').write('\n'.join(MD))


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


# ------------------------------------------------------------------ C. probabilities
def ece(y, p, nb=15):
    b = np.minimum((p * nb).astype(int), nb - 1)
    return float(sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean() for i in range(nb) if (b == i).any()))


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def platt(y, p):
    m = LogisticRegression(C=1e4, max_iter=2000).fit(logit(p)[:, None], y)
    a, b = float(m.coef_[0, 0]), float(m.intercept_[0])
    return a, b


def check_probabilities():
    Pv, Pt, Pe = ens(NEW, 'val'), ens(NEW, 'test'), ens(NEW, 'test_ext')
    R['platt'] = {}
    MD.extend(['## C. Probabilities: Platt scaling fitted on val (p = sigmoid(a*logit + b))', '',
               '| task | set | n (sick) | ECE before | ECE after | Brier before | Brier after |', '|---|---|---|---|---|---|---|'])
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
    for ax, t in zip(axes, TASKS):
        a, b = platt(*yp(Pv, t))
        f = lambda p: 1 / (1 + np.exp(-(a * logit(p) + b)))
        R['platt'][t] = {'a': a, 'b': b}
        sets = [('internal test', yp(Pt, t))] + [(s + ' (external)', yp(Pe, t, s)) for s in EXT]
        for name, (y, p) in sets:
            if len(y) < 40 or len(set(y)) < 2:
                continue
            q = f(p); r = [ece(y, p), ece(y, q), float(((p - y) ** 2).mean()), float(((q - y) ** 2).mean())]
            R['platt'][t][name] = r
            MD.append(f'| {t} | {name} | {len(y)} ({y.sum()}) | ' + ' | '.join(f'{v:.3f}' for v in r) + ' |')
            if name == 'internal test':
                for pp, lab, c in [(p, f'до (ошибка {r[0]:.3f})', '#8A8F98'), (q, f'после (ошибка {r[1]:.3f})', '#5DCAA5')]:
                    e = np.linspace(0, 1, 11); k = [(pp >= e[i]) & (pp < e[i + 1] + (i == 9)) for i in range(10)]
                    ok = [i for i in range(10) if k[i].sum() >= 20]
                    ax.plot([pp[k[i]].mean() for i in ok], [y[k[i]].mean() for i in ok], 'o-', c=c, lw=2, label=lab)
        ax.plot([0, 1], [0, 1], '--', c='#5F5E5A'); ax.set_title(RU[t], fontsize=13)
        ax.set_xlabel('вероятность от ИИ'); ax.set_ylabel('доля реально больных'); ax.legend(frameon=False, labelcolor=FG)
    fig.suptitle('Совпадает ли процент ИИ с реальной долей больных (внутренний тест, поправка подобрана на val)', fontsize=14)
    fig.savefig(f'{OUT}/C_probabilities.png', dpi=150); plt.close(fig)
    MD.append('')


# ------------------------------------------------------------------ D. G1020
def check_g1020():
    MD.extend(['## D. G1020 (glaucoma)', '', '| split | n (sick) | old v4 ensemble | new ensemble | effv2s_ad | convnext_ad | vit_ad |', '|---|---|---|---|---|---|---|'])
    R['g1020'] = {'counts': {str(k): int(v) for k, v in L[L.src == 'smdg:G1020'].groupby(['split', 'glaucoma']).size().items()}}
    both = {}
    for sp in ('val', 'test'):
        cells = []
        for name, mem in [('old', OLD), ('new', NEW)] + [(k, [k]) for k in NEW]:
            P = ens(mem, sp)
            if P is None:
                cells.append('-'); continue
            y, p = yp(P, 'glaucoma', 'smdg:G1020')
            both.setdefault(name, []).append((y, p))
            r = boot_auc(y, p) if 2 < y.sum() < len(y) - 2 else (np.nan,) * 3
            R['g1020'][f'{sp}|{name}'] = [*r, len(y), int(y.sum())]
            cells.append(fmt(r))
        MD.append(f'| {sp} | {len(y)} ({y.sum()}) | ' + ' | '.join(cells) + ' |')
    cells = []
    for name in ['old', 'new'] + NEW:
        if name not in both:
            cells.append('-'); continue
        y = np.concatenate([a for a, _ in both[name]]); p = np.concatenate([b for _, b in both[name]])
        cells.append(fmt(boot_auc(y, p)))
    MD.extend([f'| val+test | {len(y)} ({y.sum()}) | ' + ' | '.join(cells) + ' |', ''])
    P = pd.concat([ens(NEW, 'val'), ens(NEW, 'test')]); g = P[(LI.loc[P.index, 'src'] == 'smdg:G1020').values]
    y = LI.loc[g.index, 'glaucoma'].values
    fig, axes = plt.subplots(4, 7, figsize=(17.5, 11))
    rows = [('разметка: глаукома, ИИ уверен больше всего', g[y == 1].sort_values('glaucoma', ascending=False)),
            ('разметка: глаукома, ИИ уверен меньше всего', g[y == 1].sort_values('glaucoma')),
            ('разметка: здоров, ИИ видит глаукому', g[y == 0].sort_values('glaucoma', ascending=False)),
            ('разметка: здоров, ИИ согласен', g[y == 0].sort_values('glaucoma'))]
    for r, (lab, d) in enumerate(rows):
        for c in range(7):
            axes[r, c].axis('off')
            if c < len(d):
                axes[r, c].imshow(T.load_image(os.path.join(DATA, LI.loc[d.index[c], 'path']), 512))
                axes[r, c].set_title((lab + '\n' if c == 0 else '\n') + f'{100 * d.glaucoma.iloc[c]:.0f}%', fontsize=9, loc='left')
    fig.savefig(f'{OUT}/D_g1020.png', dpi=90); plt.close(fig)


# ------------------------------------------------------------------ made defects (relative to a 512 px photo)
def blur(im, s):
    return cv2.GaussianBlur(im, (0, 0), s * im.shape[0] / 512)


def glare(im, rng, big=True):
    s = im.shape[0]; yy, xx = np.mgrid[0:s, 0:s].astype(np.float32); x = im.astype(np.float32)
    for _ in range(int(rng.integers(2, 5)) if big else 1):
        gx, gy = (0.5 + rng.uniform(-0.25, 0.25, 2)) * s; sx, sy = rng.uniform(*((0.12, 0.25) if big else (0.02, 0.05)), 2) * s
        x += 235 * np.exp(-(((xx - gx) / sx) ** 2 + ((yy - gy) / sy) ** 2))[..., None]
    return np.clip(x, 0, 255).astype(np.uint8)


def dark(im, rng):
    x = im.astype(np.float32) * rng.uniform(0.06, 0.18) + rng.normal(0, 4, im.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def motion(im, rng):
    n = max(3, int(rng.integers(35, 60) * im.shape[0] / 512)); k = np.zeros((n, n), np.float32); k[n // 2] = 1
    k = cv2.warpAffine(k, cv2.getRotationMatrix2D((n / 2 - .5, n / 2 - .5), rng.uniform(0, 180), 1), (n, n))
    return cv2.filter2D(im, -1, k / k.sum())


def over(im, rng):
    return np.clip(im.astype(np.float32) * rng.uniform(2.6, 3.8) + 50 * (im.max(2, keepdims=True) > 12), 0, 255).astype(np.uint8)


def out_of_frame(im, rng):
    s = im.shape[0]; a = rng.uniform(0, 2 * np.pi); d = rng.uniform(0.6, 0.72) * s
    return cv2.warpAffine(im, np.float32([[1, 0, d * np.cos(a)], [0, 1, d * np.sin(a)]]), (s, s))


TRAIN_DEFECTS = {'defocus': lambda im, rng: blur(im, rng.uniform(7, 16)), 'dark': dark, 'big glare': glare}
UNSEEN_DEFECTS = {'motion blur': motion, 'overexposed': over, 'out of frame': out_of_frame}
ALL_DEFECTS = {**TRAIN_DEFECTS, **UNSEEN_DEFECTS}


def adapter_ok(im, rng):
    return np.clip(T.adapter_sim(im.astype(np.float32), rng), 0, 255).astype(np.uint8)


def read(rows, size=QS):
    return list(POOL.map(lambda p: T.load_image(os.path.join(DATA, p), size), rows.path.tolist()))


# ------------------------------------------------------------------ not a retina
sys.path.insert(0, REPO)
import adapter_frame as AF
EMPTY = {k: cv2.resize(cv2.cvtColor(cv2.imread(f'{REPO}/training/assets/adapter_empty_{k}.png'), cv2.COLOR_BGR2RGB), (QS, QS), interpolation=cv2.INTER_AREA) for k in 'ab'}
CIRCLE = (np.hypot(*(np.mgrid[0:QS, 0:QS] - QS / 2 + .5)) < 0.49 * QS)[..., None]


def lens_look(im, rng, which):
    """Any picture as it would look behind the adapter lens, with the real reflections of the prototype."""
    lin = lambda a: (a.astype(np.float32) / 255) ** AF.GAMMA
    M = np.float32([[1, 0, rng.uniform(-8, 8)], [0, 1, rng.uniform(-8, 8)]])
    e = cv2.warpAffine(EMPTY[which], M, (QS, QS), borderMode=cv2.BORDER_REPLICATE)
    x = np.clip(lin(im) * rng.uniform(.4, .9) + lin(e) * rng.uniform(.7, 1.3), 0, 1) ** (1 / AF.GAMMA) * 255 * CIRCLE
    if rng.random() < .5:
        x = AF.deglare(x.astype(np.uint8), EMPTY['a'])[0]
    return np.clip(x, 0, 255).astype(np.uint8)


def skin(rng):
    """Smooth skin / eyelid / finger like picture: warm colour, soft gradients, a fold or a shadow."""
    c = np.array([rng.uniform(150, 250), rng.uniform(85, 190), rng.uniform(60, 160)], np.float32)
    g = cv2.resize(rng.normal(0, 1, (int(rng.integers(2, 6)),) * 2).astype(np.float32), (QS, QS), interpolation=cv2.INTER_CUBIC)
    x = c * (1 + rng.uniform(.08, .35) * g[..., None]) + rng.normal(0, rng.uniform(0, 4), (QS, QS, 1))
    for _ in range(int(rng.integers(0, 3))):
        m = np.zeros((QS, QS), np.float32); p = rng.uniform(-.2, 1.2, (2, 2)) * QS
        cv2.line(m, tuple(int(v) for v in p[0]), tuple(int(v) for v in p[1]), 1.0, int(rng.integers(8, QS // 3)))
        m = cv2.GaussianBlur(m, (0, 0), rng.uniform(4, 30))[..., None]; x = x * (1 - m * .8) + m * .8 * c * rng.uniform(.2, 1.1, 3)
    return np.clip(x, 0, 255).astype(np.uint8)


def negatives():
    if 'neg' in GATE:
        return GATE['neg']
    if SMOKE:
        rng = np.random.default_rng(0); f = lambda n: [rng.integers(0, 255, (QS, QS, 3), dtype=np.uint8) for _ in range(n)]
        GATE['neg'] = {'train': f(12), 'pet photos': f(8), 'unseen textures': f(8), 'flowers': f(8)}; return GATE['neg']
    from torchvision import datasets as D
    from torchvision.transforms import functional as TF
    root = '/tmp/neg'; sq = lambda im: np.asarray(TF.resize(TF.center_crop(im.convert('RGB'), min(im.size)), [QS, QS], antialias=True))
    take = lambda ds, idx: [sq(ds[int(i)][0]) for i in idx]; rng = np.random.default_rng(3); out = {}
    pt = D.OxfordIIITPet(root, split='trainval', download=True); pe = D.OxfordIIITPet(root, split='test', download=True)
    out['train'] = take(pt, rng.permutation(len(pt))[:2500]); out['pet photos'] = take(pe, rng.permutation(len(pe))[:300])
    for name, make in [('dtd', lambda: D.DTD(root, split='train', download=True)), ('flowers', lambda: D.Flowers102(root, split='test', download=True))]:
        try:
            ds = make()
        except Exception as e:
            log('no', name, repr(e)[:200]); MD.append(f'({name} could not be downloaded, skipped)'); continue
        if name == 'dtd':
            y = np.array(ds._labels); a, b = np.where(y % 2 == 0)[0], np.where(y % 2 == 1)[0]
            out['train'] += take(ds, a); out['unseen textures'] = take(ds, rng.permutation(b)[:300])
        else:
            out['flowers'] = take(ds, rng.permutation(len(ds))[:300])
    GATE['neg'] = out; log('negatives', {k: len(v) for k, v in out.items()}); return out


def tint(im, rng):
    g = im.mean(2, keepdims=True).astype(np.float32) / 255
    return np.clip(g ** rng.uniform(.6, 1.4) * np.array([rng.uniform(180, 255), rng.uniform(80, 170), rng.uniform(40, 120)]), 0, 255).astype(np.uint8)


def not_retina(rng, pool, which='a'):
    u = rng.random()
    im = skin(rng) if u < .35 else (np.zeros((QS, QS, 3), np.uint8) + np.uint8(rng.integers(0, 40))) if u < .42 else pool[int(rng.integers(len(pool)))]
    if u >= .42 and rng.random() < .5:
        im = tint(im, rng)
    if u >= .42 and rng.random() < .3:
        im = blur(im, rng.uniform(3, 14))
    v = rng.random()
    return lens_look(im, rng, which) if v < .45 or .35 <= u < .42 else (im * CIRCLE).astype(np.uint8) if v < .8 else im


# ------------------------------------------------------------------ A. gate
GATE = {}
MEAN, STD = (torch.tensor(v, device=DEV).view(1, 3, 1, 1) for v in (T.MEAN, T.STD))


def to_x(ims):
    return (torch.from_numpy(np.stack(ims)).to(DEV).permute(0, 3, 1, 2).float() - MEAN) / STD


@torch.no_grad()
def p_reject(ims, bs=96, full=False):
    m = GATE['model'].eval(); r = []
    for i in range(0, len(ims), bs):
        b = [x if x.shape[0] == QS else cv2.resize(x, (QS, QS), interpolation=cv2.INTER_AREA) for x in ims[i:i + bs]]
        r.append(torch.softmax(m(to_x(b)).float(), 1).cpu().numpy())
    r = np.concatenate(r)
    return r if full else r[:, 2] + r[:, 3]


def eyeq():
    if 'eyeq' not in GATE:
        base = os.environ.get('VEYA_EYEQ', 'https://raw.githubusercontent.com/HzFu/EyeQ/master/data')
        q = pd.concat([pd.read_csv(f'{base}/Label_EyeQ_{s}.csv') for s in ('train', 'test')])
        q['image_id'] = 'eyepacs/' + q.image.str.replace(r'\.\w+$', '', regex=True)
        q = q.drop_duplicates('image_id').set_index('image_id').quality.astype(int)
        d = L[L.image_id.isin(q.index)].copy(); d['q'] = q.loc[d.image_id].values
        GATE['eyeq'] = d
        R['eyeq'] = {f'{s}|{k}': int(v) for (s, k), v in d.groupby(['split', 'q']).size().items()}
        log('EyeQ matched', len(d), 'of', len(q), R['eyeq'])
    return GATE['eyeq']


def shortcut_test():
    te = eyeq(); te = te[te.split == 'test']; out = {}
    for name, k in [('experts: reject', 2), ('experts: usable', 1), ('experts: good', 0)]:
        g = te[te.q == k]; b = read(g.sample(min(len(g), 400), random_state=1))
        for ch, f in [('none', lambda im, rng: im), ('blur sigma 1', lambda im, rng: blur(im, 1)), ('blur sigma 2', lambda im, rng: blur(im, 2)),
                      ('blur sigma 3', lambda im, rng: blur(im, 3)), ('small reflection', lambda im, rng: glare(im, rng, False)), ('adapter simulation', adapter_ok)]:
            rng = np.random.default_rng(4); out[f'{name}|{ch}'] = float((p_reject([f(im, rng) for im in b]) > GATE['thr']).mean())
    return out


def train_first_recipe():
    train_gate(False)


def train_gate(benign_on_reject=True):
    d = eyeq(); tr = d[d.split == 'train']
    cap = lambda g, n: g.sample(min(n, len(g)), random_state=0)
    parts = [cap(tr[tr.q == 0], 8000), cap(tr[tr.q == 1], 5000), cap(tr[tr.q == 2], 5000)]
    # other cameras: no human grades, they come from curated collections, so the only claim taught is "do not reject"
    # (DeepDRiD and HYGD stay out: they are external tests of the gate)
    o = L[(L.split == 'train') & ~L.src.isin(['eyepacs', 'deepdrid', 'hygd'])]
    oth = pd.concat([cap(g, 250) for _, g in o.groupby('src')] + [cap(L[(L.split == 'train') & (L.cataract == 1)], 800)]).drop_duplicates('image_id').copy()
    oth['q'] = 3
    s = pd.concat(parts + [oth]).reset_index(drop=True); neg = negatives()['train']; NN = 8 if SMOKE else 5000
    q = np.r_[s.q.values, np.full(NN, 4)]
    R['gate_train'] = {str(k): int(v) for k, v in s.q.value_counts().items()}
    if 'ims' not in GATE:
        GATE['ims'] = read(s)
    ims = GATE['ims']; log('gate images in memory', len(ims), R['gate_train'], 'benign_on_reject', benign_on_reject)
    va = d[d.split == 'val']; va = cap(va, 200 if SMOKE else 4000); vim = read(va); vy = (va.q.values == 2).astype(int)
    m = timm.create_model('efficientnet_b0', pretrained=not SMOKE, num_classes=4, drop_rate=0.2).to(DEV); GATE['model'] = m
    opt = torch.optim.AdamW(m.parameters(), lr=4e-4, weight_decay=0.02)
    N = len(q); steps = EPOCHS * (N // BS); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-4, total_steps=max(steps, 2), pct_start=0.15)
    sc = torch.amp.GradScaler(DEV, enabled=DEV == 'cuda')
    soft = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [.5, .5, 0, 0], [0, 0, 0, 1]], np.float32)

    def item(i, seed):
        rng = np.random.default_rng(seed); y = soft[q[i]]; im = not_retina(rng, neg) if q[i] == 4 else ims[i]
        if q[i] == 4:
            pass
        elif q[i] == 2:
            u = rng.random()
            if benign_on_reject and u < 0.20:
                im = adapter_ok(im, rng)
            elif benign_on_reject and u < 0.28:
                im = lens_look(im, rng, 'a')
            elif benign_on_reject and u < 0.40:
                im = glare(im, rng, False) if rng.random() < .5 else blur(im, rng.uniform(1.5, 3.5))
        else:
            u = rng.random()
            if u < 0.22:                                        # gross defect: retake
                im = list(TRAIN_DEFECTS.values())[int(rng.integers(3))](im, rng); y = soft[2]
            elif u < 0.47:                                      # an ordinary adapter-like photo must pass
                im = adapter_ok(im, rng); y = soft[1]
            elif u < 0.55:                                      # real reflections of the prototype: still usable
                im = lens_look(im, rng, 'a'); y = soft[1]
            elif u < 0.62:                                      # small reflection or slight blur: still usable
                im = glare(im, rng, False) if rng.random() < .5 else blur(im, rng.uniform(1.5, 3.5)); y = soft[1]
        a = im.shape[0]; M = cv2.getRotationMatrix2D((a / 2, a / 2), rng.uniform(-180, 180), rng.uniform(.9, 1.1))
        im = cv2.warpAffine(im, M, (a, a)); im = im[:, ::-1] if rng.random() < .5 else im
        im = np.clip(im.astype(np.float32) * (rng.uniform(.8, 1.2) * rng.uniform(.92, 1.08, 3)), 0, 255).astype(np.uint8)
        return im, y

    best, state, it = -1, None, 0
    for ep in range(EPOCHS):
        m.train(); perm = np.random.default_rng(ep).permutation(N); jobs = []; tot = 0
        nb = N // BS; mk = lambda b: [POOL.submit(item, int(i), int(ep * 10 ** 6 + i)) for i in perm[b * BS:(b + 1) * BS]]
        jobs = [mk(b) for b in range(min(6, nb))]
        for b in range(nb):
            r = [f.result() for f in jobs.pop(0)]
            if b + 6 < nb:
                jobs.append(mk(b + 6))
            x, y = to_x([a for a, _ in r]), torch.from_numpy(np.stack([c for _, c in r])).to(DEV)
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'):
                loss = F.cross_entropy(m(x).float(), y, label_smoothing=0.03)
            opt.zero_grad(); sc.scale(loss).backward(); sc.step(opt); sc.update(); sch.step(); tot += float(loss.detach())
        a = roc_auc_score(vy, p_reject(vim)); log(f'gate epoch {ep + 1}: loss {tot / max(nb, 1):.3f}, val AUC reject {a:.4f}')
        if a > best:
            best, state = a, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(state); m.eval()
    GATE['thr'] = float(np.quantile(p_reject(vim)[vy == 0], 0.95))
    R.setdefault('gate', {}).setdefault('shortcut', {})['fixed' if benign_on_reject else 'first recipe'] = shortcut_test()
    if not benign_on_reject:
        return
    GATE.pop('ims'); R['gate'].update(val_auc=best, thr=GATE['thr'])
    S = R['gate']['shortcut']
    MD.extend(['## A0. Shortcut test: share of photos rejected (internal test, EyeQ human grades)', '',
               'A bad photo must stay bad after a slight blur or through the adapter; a good one must stay good.', '',
               '| photos | change | first recipe | fixed recipe |', '|---|---|---|---|'])
    for k in S['fixed']:
        MD.append(f'| {k.replace("|", " | ")} | {S["first recipe"][k]:.1%} | {S["fixed"][k]:.1%} |' if 'first recipe' in S else f'| {k} | - | {S["fixed"][k]:.1%} |')
    MD.append('')
    cfg = {'arch': 'efficientnet_b0', 'size': QS, 'classes': ['good', 'usable', 'reject', 'not_retina'], 'reject_threshold': GATE['thr'], 'bad_score': 'P(reject) + P(not_retina)',
           'preprocess': 'square fundus crop as in data_prep, INTER_AREA resize, ImageNet mean/std'}
    torch.save({'model': state, 'cfg': cfg}, f'{OUT}/quality_gate_v3.pt'); json.dump(cfg, open(f'{OUT}/quality_gate_v3.json', 'w'), indent=1)


def export_gate():
    f = f'{OUT}/quality_gate_v3.onnx'; m = GATE['model'].cpu().eval(); x = torch.randn(1, 3, QS, QS)
    try:
        torch.onnx.export(m, x, f, input_names=['image'], output_names=['logits'], dynamic_axes={'image': {0: 'n'}}, opset_version=17, dynamo=False)
        import onnxruntime as ort
        o = ort.InferenceSession(f, providers=['CPUExecutionProvider']).run(None, {'image': x.numpy()})[0]
        with torch.no_grad():
            R['gate']['onnx_max_diff'] = float(np.abs(o - m(x).numpy()).max())
    finally:
        m.to(DEV)


def old_gate():
    """The gate that is on the server now (06c), for a side by side comparison."""
    if 'old' not in GATE:
        sys.path.insert(0, REPO)
        import quality as Q
        from pathlib import Path
        GATE['old'] = Q.QualityGate(Path(REPO) / 'model_bundle' / 'ensemble')
        os.environ.setdefault('ORT_THREADS', '1')
    return GATE['old']


def old_reject(ims):
    from PIL import Image
    g = old_gate()
    return np.array(list(POOL.map(lambda a: 1 - g.score(Image.fromarray(np.ascontiguousarray(a))), ims))), 1 - g.thr


def test_gate():
    thr = GATE['thr']; d = eyeq(); te = d[d.split == 'test']; te = te.sample(min(len(te), 60 if SMOKE else 3000), random_state=0)
    ims = read(te); p = p_reject(ims); y = te.q.values; po, to = old_reject(ims)
    R['gate']['eyeq_test'] = {}
    MD.extend(['## A. Photo gate v3 against the gate now on the server (06c)', '', '| check | old gate 06c | new gate 08p |', '|---|---|---|'])
    for name, s, t in [('old', po, to), ('new', p, thr)]:
        R['gate']['eyeq_test'][name] = {'auc': boot_auc((y == 2).astype(int), s), 'caught_reject': float((s[y == 2] > t).mean()),
                                        'lost_good': float((s[y == 0] > t).mean()), 'lost_usable': float((s[y == 1] > t).mean())}
    o, n = (R['gate']['eyeq_test'][k] for k in ('old', 'new'))
    MD.extend([f'| EyeQ test, experts "reject" vs rest, AUC (n={len(y)}) | {fmt(o["auc"])} | {fmt(n["auc"])} |',
               f'| caught of photos experts reject | {o["caught_reject"]:.1%} | {n["caught_reject"]:.1%} |',
               f'| wrongly rejected: good | {o["lost_good"]:.1%} | {n["lost_good"]:.1%} |', f'| wrongly rejected: usable | {o["lost_usable"]:.1%} | {n["lost_usable"]:.1%} |'])
    good = [im for im, k in zip(ims, y) if k == 0][:400]
    R['gate']['defects'] = {}
    for name, f in ALL_DEFECTS.items():
        rng = np.random.default_rng(9); z = [f(im, rng) for im in good]
        a, b = float((old_reject(z)[0] > to).mean()), float((p_reject(z) > thr).mean())
        R['gate']['defects'][name] = [a, b]
        MD.append(f'| made defect caught: {name}{" (never shown in training of the new gate)" if name in UNSEEN_DEFECTS else ""} | {a:.1%} | {b:.1%} |')
    rng = np.random.default_rng(9); z = [adapter_ok(im, rng) for im in good]
    R['gate']['adapter_rejected'] = [float((old_reject(z)[0] > to).mean()), float((p_reject(z) > thr).mean())]
    MD.append('| good photos through the adapter simulation, wrongly rejected | {:.1%} | {:.1%} |'.format(*R['gate']['adapter_rejected']))
    R['gate']['sources'] = {}
    test = L[L.split.isin(['test', 'test_ext'])]
    groups = [('cataract patients, internal test', test[(test.split == 'test') & (test.cataract == 1)])] + \
             [(s + ' (external)', test[(test.split == 'test_ext') & (test.src == s)]) for s in EXT] + [('hygd, internal test', test[test.src == 'hygd'])]
    for name, g in groups:
        if len(g) < 5:
            continue
        g = g.sample(min(len(g), 500), random_state=0); z = read(g)
        a, b = float((old_reject(z)[0] > to).mean()), float((p_reject(z) > thr).mean()); R['gate']['sources'][name] = [a, b, len(g)]
        MD.append(f'| rejected: {name} (n={len(g)}) | {a:.1%} | {b:.1%} |')
    MD.append('')


def test_not_retina():
    n = negatives(); thr = GATE['thr']; te = eyeq(); te = te[(te.split == 'test') & (te.q < 2)]; ret = read(te.sample(min(len(te), 400), random_state=5)); R['not_retina'] = {}
    MD.extend(['## Not a retina: share of pictures stopped (rejected for any reason / named "not a retina")', '',
               '| pictures (none were in training) | as is | cut to a circle | tinted orange, circle | behind the adapter lens, reflections B |', '|---|---|---|---|---|'])
    sets = {k: v for k, v in n.items() if k != 'train'}; rs = np.random.default_rng(77); sets['made skin (new random)'] = [skin(rs) for _ in range(8 if SMOKE else 300)]
    sets['REAL RETINAS, good or usable (must pass)'] = ret
    for name, ims in sets.items():
        cells = []
        for f in (lambda im, g: im, lambda im, g: (im * CIRCLE).astype(np.uint8), lambda im, g: (tint(im, g) * CIRCLE).astype(np.uint8), lambda im, g: lens_look(im, g, 'b')):
            g = np.random.default_rng(6); p = p_reject([f(im, g) for im in ims], full=True)
            cells.append([float((p[:, 2] + p[:, 3] > thr).mean()), float((p.argmax(1) == 3).mean())])
        R['not_retina'][name] = cells; MD.append(f'| {name} (n={len(ims)}) | ' + ' | '.join(f'{a:.1%} / {b:.1%}' for a, b in cells) + ' |')
    MD.append('')


def test_deepdrid():
    """External human grades (China). The new gate never saw DeepDRiD; the old one was trained on its training part."""
    base = os.environ.get('VEYA_DEEPDRID', 'https://raw.githubusercontent.com/deepdrdoc/DeepDRiD/master/regular_fundus_images')
    rows = []
    for part in ('training', 'validation'):
        c = pd.read_csv(f'{base}/regular-fundus-{part}/regular-fundus-{part}.csv')
        rows += [('deepdrid/dd_' + str(i), f'official {part}', float(v)) for i, v in zip(c['image_id'], c['Overall quality'])]
    q = pd.DataFrame(rows, columns=['image_id', 'part', 'good']).drop_duplicates('image_id')
    q = q[q.image_id.isin(LI.index)]; q['path'] = LI.loc[q.image_id, 'path'].values
    MD.extend(['### DeepDRiD, external human quality grades', '', '| part | n (bad) | gate | AUC | caught bad | wrongly rejected good |', '|---|---|---|---|---|---|'])
    R['gate']['deepdrid'] = {}
    for part, g in q.groupby('part'):
        ims = read(g); y = (g.good.values == 0).astype(int)
        for name, (s, t) in [('old 06c', old_reject(ims)), ('new 08p', (p_reject(ims), GATE['thr']))]:
            r = boot_auc(y, s); c, w = float((s[y == 1] > t).mean()), float((s[y == 0] > t).mean())
            R['gate']['deepdrid'][f'{part}|{name}'] = [*r, c, w]
            MD.append(f'| {part} | {len(y)} ({y.sum()}) | {name} | {fmt(r)} | {c:.1%} | {w:.1%} |')
    MD.append('')


# ------------------------------------------------------------------ B. does the gate help the disease answers?
MODELS = {}


def load_images_and_models():
    for t in shallow('img_*.tar'):
        with tarfile.open(t) as tar:
            tar.extractall(DATA)
        log('extracted', os.path.basename(t))
    for key in NEW:
        ck = torch.load(shallow(f'models/{key}/best.pt')[0], map_location='cpu', weights_only=False)
        m = T.build_model(key, pretrained=False); m.load_state_dict(ck['model']); MODELS[key] = (m.to(DEV).eval(), ck['cfg']['size'])


@torch.no_grad()
def infer(imgs, bs=32):
    out = {t: np.zeros(len(imgs)) for t in TASKS}
    for m, size in MODELS.values():
        for i in range(0, len(imgs), bs):
            x = to_x([cv2.resize(np.ascontiguousarray(a), (size, size), interpolation=cv2.INTER_AREA) for a in imgs[i:i + bs]])
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'):
                o = m(x)
            for t in TASKS:
                out[t][i:i + bs] += torch.sigmoid(o[t].float()).cpu().numpy().reshape(-1) / len(MODELS)
    return out


def check_blur_gate():
    Pv = ens(NEW, 'val'); thr = {t: B.best_threshold(*yp(Pv, t)) for t in TASKS}; GATE['dthr'] = thr
    d = L[L.split == 'test']
    h = d[(d.cataract == 0) & (d.dr != 1) & (d.glaucoma != 1)]; h = h.sample(min(400, len(h)), random_state=0); base = read(h, 512)
    cat = d[d.cataract == 1]; cbase = read(cat, 512)
    MD.extend(['## B. Blurred healthy eyes: false alarms without and with the gate', '',
               'With the gate, a rejected photo gets "retake" instead of an answer. Shares are of ALL photos in the row.', '',
               '| photos | blur | retake | cataract: no gate -> gate | DR: no gate -> gate | glaucoma: no gate -> gate |', '|---|---|---|---|---|---|'])
    R['blur_gate'] = {}; curves = {}
    for name, b in [('healthy', base), ('cataract', cbase)]:
        for s in [0, 2, 4, 6, 8, 12]:
            z = [blur(i, s) for i in b] if s else b
            o = infer(z); keep = p_reject(z) <= GATE['thr']; cells = []
            for t in ['cataract', 'dr', 'glaucoma']:
                f = o[t] >= thr[t]; r = [float(f.mean()), float((f & keep).mean())]; curves.setdefault((name, t), []).append(r)
                cells.append(f'{r[0]:.2f} -> {r[1]:.2f}')
            R['blur_gate'][f'{name}|{s}'] = [float(1 - keep.mean()), cells]
            MD.append(f'| {name} (n={len(b)}) | {s} | {1 - keep.mean():.1%} | ' + ' | '.join(cells) + ' |')
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, t in zip(axes, ['cataract', 'dr', 'glaucoma']):
        c = np.array(curves[('healthy', t)])
        ax.plot([0, 2, 4, 6, 8, 12], c[:, 0], 'o-', lw=2.5, c='#8A8F98', label='без фильтра')
        ax.plot([0, 2, 4, 6, 8, 12], c[:, 1], 'o-', lw=2.5, c='#5DCAA5', label='с фильтром «переснимите»')
        ax.set_title(RU[t], fontsize=13); ax.set_ylim(-.02, 1); ax.set_xlabel('сила размытия (σ, пикселей при 512)')
        ax.set_ylabel('ложные тревоги среди всех здоровых'); ax.legend(frameon=False, labelcolor=FG)
    fig.suptitle('Размытые снимки здоровых глаз: сколько ложных тревог', fontsize=14)
    fig.savefig(f'{OUT}/B_blur_with_gate.png', dpi=150); plt.close(fig)
    MD.append('')


def check_stream():
    """30% of internal-test photos spoiled by a random defect: what the user would see without and with the gate."""
    rng = np.random.default_rng(17); thr = GATE['dthr']; d = L[L.split == 'test']; parts = []
    for t in TASKS:
        for v in (0, 1):
            g = d[d[t] == v]; parts.append(g.sample(min(len(g), 500), random_state=2))
    s = pd.concat(parts).drop_duplicates('image_id').reset_index(drop=True)
    names = list(ALL_DEFECTS); spoiled = rng.random(len(s)) < 0.3; kind = rng.integers(len(names), size=len(s))
    z = [ALL_DEFECTS[names[k]](im, rng) if sp else im for im, sp, k in zip(read(s, 512), spoiled, kind)]
    o = infer(z); pr = p_reject(z); keep = pr <= GATE['thr']
    R['stream'] = {'n': len(s), 'spoiled': int(spoiled.sum()), 'spoiled_retake': float((~keep[spoiled]).mean()), 'clean_retake': float((~keep[~spoiled]).mean())}
    MD.extend([f'### A stream of {len(s)} test photos, {spoiled.mean():.0%} spoiled at random', '',
               f'Retake asked: {R["stream"]["spoiled_retake"]:.1%} of spoiled photos, {R["stream"]["clean_retake"]:.1%} of untouched ones.', '',
               '| task | answers | n | sensitivity | specificity | AUC [95% CI] |', '|---|---|---|---|---|---|'])
    for t in TASKS:
        y = s[t].values.astype(int)
        for name, m in [('all photos, no gate', y >= 0), ('only photos the gate accepts', (y >= 0) & keep), ('untouched photos only', (y >= 0) & ~spoiled)]:
            f = o[t][m] >= thr[t]; yy = y[m]; r = [float(f[yy == 1].mean()), float((~f[yy == 0]).mean()), *boot_auc(yy, o[t][m])]
            R['stream'][f'{t}|{name}'] = r
            MD.append(f'| {t} | {name} | {m.sum()} | {r[0]:.3f} | {r[1]:.3f} | {fmt(r[2:])} |')
    MD.append('')
    order = np.argsort(pr); fig, axes = plt.subplots(3, 7, figsize=(17.5, 8.5))
    rows = [('фильтр уверенно принял', order[:7]), ('на границе', order[np.argsort(np.abs(pr[order] - GATE['thr']))[:7]]), ('фильтр просит переснять', order[::-1][:200][::29][:7])]
    for r, (lab, idx) in enumerate(rows):
        for c in range(7):
            axes[r, c].axis('off')
            if c < len(idx):
                axes[r, c].imshow(z[idx[c]]); axes[r, c].set_title((lab + '\n' if c == 0 else '\n') + f'плохой снимок: {100 * pr[idx[c]]:.0f}%', fontsize=9, loc='left')
    fig.savefig(f'{OUT}/A_gate_examples.png', dpi=90); plt.close(fig)


run(load_images_and_models, 2400)
run(train_gate, 5400)
run(export_gate, 600)
run(test_gate, 2400)
run(test_deepdrid, 1800)
run(test_not_retina, 1200)
run(check_blur_gate, 2400)
run(check_stream, 1800)
log('ALL DONE'); print('\n'.join(MD))
