# VEYA 08o: what do the REAL reflections of the Veya adapter cost, and how much does subtracting them give back?
# The LED reflections in the lens (two dots, bluish haze, scratches) are the same in every video (pattern match 0.97), so an
# "empty" frame can be subtracted in linear light (adapter_frame.deglare). Test: reflections cut from video B are added to
# test photos with a diagnosis (random gain, shift, noise, JPEG, 8 bit), then removed with the empty frame of video A.
# The models never saw these reflections. This is still not a photo through the adapter: the optics of the eye, focus and
# field of view are not reproduced; it isolates the effect of the reflections alone.
# Also reported: a plain baseline that needs no empty frame (inpainting of clipped pixels only).
# Inputs as in 08n. Output /kaggle/working/r08o: CHECKS_08o.md, checks_08o.json, O_reflections.png, O_auc.png.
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
DATA, OUT = os.environ.get('VEYA_DATA', '/tmp/veya_data'), os.environ.get('VEYA_OUT', '/kaggle/working/r08o')
os.makedirs(DATA, exist_ok=True); os.makedirs(OUT, exist_ok=True)
log = lambda *a: print(f'[{(time.time()-T0)/60:5.1f} min]', *a, flush=True)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0)
BG, FG = '#0E1116', '#E8EAED'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.facecolor': BG, 'figure.facecolor': BG, 'text.color': FG,
                     'axes.labelcolor': FG, 'xtick.color': FG, 'ytick.color': FG, 'axes.edgecolor': '#5F5E5A',
                     'figure.constrained_layout.use': True})
R, MD = {}, ['# VEYA 08o: real adapter reflections, before and after subtraction', '']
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
    json.dump(R, open(f'{OUT}/checks_08o.json', 'w'), indent=1, default=float)
    open(f'{OUT}/CHECKS_08o.md', 'w').write('\n'.join(MD))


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



sys.path.insert(0, REPO)
import adapter_frame as AF
def read(rows, size=QS):
    return list(POOL.map(lambda p: T.load_image(os.path.join(DATA, p), size), rows.path.tolist()))



MEAN, STD = (torch.tensor(v, device=DEV).view(1, 3, 1, 1) for v in (T.MEAN, T.STD))


def to_x(ims):
    return (torch.from_numpy(np.stack(ims)).to(DEV).permute(0, 3, 1, 2).float() - MEAN) / STD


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



EMPTY = {k: cv2.cvtColor(cv2.imread(f'{REPO}/training/assets/adapter_empty_{k}.png'), cv2.COLOR_BGR2RGB) for k in 'ab'}
LENS = AF.crop_lens(np.full((512, 512, 3), 255, np.uint8), (256, 256, 256))[..., :1] / 255.0
GAINS = {'as measured': 1.0, 'twice as bright': 2.0}


def compose(im, rng, gain):
    lin = lambda a: (a.astype(np.float32) / 255) ** AF.GAMMA
    M = np.float32([[1, 0, rng.uniform(-8, 8)], [0, 1, rng.uniform(-8, 8)]])
    e = cv2.warpAffine(EMPTY['b'], M, (512, 512), borderMode=cv2.BORDER_REPLICATE)
    x = lin(im) * rng.uniform(0.45, 0.75) + lin(e) * gain * rng.uniform(0.8, 1.2)
    x = np.clip(x, 0, 1) ** (1 / AF.GAMMA) * 255 * LENS + rng.normal(0, 2.5, im.shape)
    ok, b = cv2.imencode('.jpg', np.clip(x, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 95))])
    return cv2.imdecode(b, cv2.IMREAD_UNCHANGED)


def only_inpaint(x):
    m = cv2.dilate((x.max(2) >= 248).astype(np.uint8), np.ones((7, 7), np.uint8))
    return cv2.inpaint(x, m, 7, cv2.INPAINT_TELEA)


def check_reflections():
    d = L[L.split == 'test']; parts = []
    for t in TASKS:
        for v in (0, 1):
            g = d[d[t] == v]; parts.append(g.sample(min(len(g), 600), random_state=1))
    e = L[(L.split == 'test_ext') & L.src.isin(['idrid', 'chaksu_test:Remidio', 'brg'])]
    s = pd.concat(parts + [e]).drop_duplicates('image_id').reset_index(drop=True)
    idx = [int(np.where((s.src == 'idrid') & (s.dr == 1))[0][3]), int(np.where((s.src == 'chaksu_test:Remidio') & (s.glaucoma == 1))[0][1]), int(np.where((s.split == 'test') & (s.cataract == 1))[0][2])]
    base = [(im * LENS).astype(np.uint8) for im in read(s, 512)]; log('photos', len(s))
    Pv = ens(NEW, 'val'); thr = {t: B.best_threshold(*yp(Pv, t)) for t in TASKS}
    res = {'clean': infer(base)}; rng = np.random.default_rng(23); ex = {}
    for g, k in GAINS.items():
        seeds = rng.integers(1 << 31, size=len(s))
        z = list(POOL.map(lambda a: compose(a[0], np.random.default_rng(a[1]), k), zip(base, seeds)))
        c = list(POOL.map(lambda a: AF.deglare(a, EMPTY['a']), z)); clean = [a for a, _, _ in c]
        R.setdefault('deglare', {})[g] = {'filled_share': float(np.mean([a for _, a, _ in c])), 'pattern_match': float(np.mean([a for _, _, a in c])),
                                          'mae_before': float(np.mean([np.abs(gain_free(a) - gain_free(b)).mean() for a, b in zip(z[:400], base[:400])])),
                                          'mae_after': float(np.mean([np.abs(gain_free(a) - gain_free(b)).mean() for a, b in zip(clean[:400], base[:400])]))}
        res[f'{g}: with reflections'] = infer(z); res[f'{g}: inpaint only'] = infer([only_inpaint(a) for a in z]); res[f'{g}: subtracted'] = infer(clean)
        ex[g] = ({i: z[i] for i in idx}, {i: clean[i] for i in idx}); log(g, R['deglare'][g])
    names = list(res)
    MD.extend(['AUC [95% CI]; below it sensitivity / specificity at the fixed val threshold.', '', '| set | task | n (sick) | ' + ' | '.join(names) + ' |', '|' + '---|' * (len(names) + 3)])
    R['auc'] = {}
    for sn, m0 in [('internal test', s.split.values == 'test'), ('IDRiD', s.src.values == 'idrid'), ('Chákṣu Remidio', s.src.values == 'chaksu_test:Remidio'), ('Brazil Glaucoma', s.src.values == 'brg')]:
        for t in TASKS:
            y = s[t].values.astype(int); m = m0 & (y >= 0)
            if m.sum() < 40 or len(set(y[m])) < 2:
                continue
            row = []
            for n in names:
                p = res[n][t][m]; r = boot_auc(y[m], p); f = p >= thr[t]
                q = [float(f[y[m] == 1].mean()), float((~f[y[m] == 0]).mean())]
                R['auc'][f'{sn}|{t}|{n}'] = [*r, *q]; row.append(f'{fmt(r)}<br>{q[0]:.2f} / {q[1]:.2f}')
            # paired bootstrap: does subtraction really help?
            for g in GAINS:
                a, b = res[f'{g}: with reflections'][t][m], res[f'{g}: subtracted'][t][m]; yy = y[m]; r2 = np.random.default_rng(0)
                pos, neg = np.where(yy == 1)[0], np.where(yy == 0)[0]; dd = []
                for _ in range(500):
                    i = np.r_[r2.choice(pos, len(pos)), r2.choice(neg, len(neg))]; dd.append(roc_auc_score(yy[i], b[i]) - roc_auc_score(yy[i], a[i]))
                R['auc'][f'{sn}|{t}|{g}|gain'] = [float(np.mean(dd)), *map(float, np.percentile(dd, [2.5, 97.5]))]
            MD.append(f'| {sn} | {t} | {m.sum()} ({y[m].sum()}) | ' + ' | '.join(row) + ' |')
    MD.extend(['', '## Gain from subtraction, AUC difference (paired bootstrap, 95% CI)', '', '| set | task | ' + ' | '.join(GAINS) + ' |', '|---|---|' + '---|' * len(GAINS)])
    for k in [k[:-len('|clean')] for k in R['auc'] if k.endswith('|clean')]:
        MD.append(f'| {k.replace("|", " | ")} | ' + ' | '.join('{:+.3f} [{:+.3f}, {:+.3f}]'.format(*R['auc'][f'{k}|{g}|gain']) for g in GAINS) + ' |')
    MD.extend(['', '## Reflection removal', '', '| brightness | pattern match | pixels with no data (filled) | mean error before | after |', '|---|---|---|---|---|'])
    for g, v in R['deglare'].items():
        MD.append(f'| {g} | {v["pattern_match"]:.3f} | {v["filled_share"]:.1%} | {v["mae_before"]:.1f} | {v["mae_after"]:.1f} |')
    g = 'as measured'; fig, axes = plt.subplots(3, 3, figsize=(12, 12.6))
    for r, i in enumerate(idx):
        for c, (im, n, lab) in enumerate([(base[i], 'clean', 'исходный снимок'), (ex[g][0][i], f'{g}: with reflections', 'с настоящими бликами насадки'), (ex[g][1][i], f'{g}: subtracted', 'блики вычтены')]):
            t = TASKS[r]; axes[r, c].imshow(im); axes[r, c].axis('off'); axes[r, c].set_title(f'{lab}\n{RU[t]}: оценка ИИ {100 * res[n][t][i]:.0f}%', fontsize=11)
    fig.savefig(f'{OUT}/O_reflections.png', dpi=130); plt.close(fig)
    keys = [('internal test', t) for t in TASKS] + [('IDRiD', 'dr'), ('Chákṣu Remidio', 'glaucoma'), ('Brazil Glaucoma', 'glaucoma')]
    keys = [k for k in keys if f'{k[0]}|{k[1]}|clean' in R['auc']]
    fig, ax = plt.subplots(figsize=(15, 5.6)); x = np.arange(len(keys))
    for i, (n, lab, c) in enumerate([('clean', 'чистый снимок', '#7F77DD'), (f'{g}: with reflections', 'с бликами насадки', '#8A8F98'), (f'{g}: subtracted', 'блики вычтены', '#5DCAA5')]):
        v = np.array([R['auc'][f'{a}|{b}|{n}'][:3] for a, b in keys]); xx = x + (i - 1) * 0.27
        ax.bar(xx, v[:, 0], 0.25, color=c, label=lab); ax.errorbar(xx, v[:, 0], [v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt='none', ecolor=FG, lw=1, capsize=3)
        for a, b in zip(xx, v):
            ax.text(a, b[2] + .008, f'{b[0]:.2f}', ha='center', fontsize=10)
    ax.set_xticks(x, [f'{RU[b]}\n{a}' for a, b in keys], fontsize=9); ax.set_ylim(.5, 1.05); ax.set_ylabel('AUC (ось начинается с 0.5)')
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, labelcolor=FG, loc='outside lower center', ncols=3)
    ax.set_title('Настоящие блики насадки Veya: сколько точности они отнимают и сколько возвращает вычитание', fontsize=14)
    fig.savefig(f'{OUT}/O_auc.png', dpi=150); plt.close(fig)


def gain_free(a):
    a = a.astype(np.float32); return a * (110 / max(a.mean(), 1))


run(load_images_and_models, 2400)
run(check_reflections, 7200)
log('ALL DONE'); print('\n'.join(MD))
