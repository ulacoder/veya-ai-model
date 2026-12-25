# VEYA 08s: glaucoma from a close-up of the optic disc, and the full exam of the 08r networks (Infomatrix Asia 2027).
#  A  FD3611: the published table gives a diagnosis for every eye (glaucoma, cataract, ...), 08q only used the five folders.
#  B  The 08r networks (_rf, trained on the real reflections) on the three outside clinics of 08q, paired with v4 and v6.
#  C  Two small networks look ONLY at the optic disc (cut out by our own segmentation net). Training rules against shortcuts:
#     only sources that contain BOTH healthy and glaucoma eyes, half and half inside each source; G1020 is left out of
#     training (all our models are at chance on it, 08n). Reflections "A" are added to half of the photos BEFORE the disc is cut.
#     Best epoch = mean over sources of the validation AUC, clean and with reflections. Fusion weights come from val only.
#  D  Platt correction of the percentages for the _rf networks; ConvNeXt_rf exported to ONNX (fp32 and int8) for the offline demo.
# Outside sets (PAPILA, Brazil, Remidio, FD3611, FDR26, Paraguay) are scored once and never used for a choice.
# Kaggle, GPU T4 x2, Internet ON. Inputs: 08a, 08a5, 08a6, 08b, 08f, 08i, 08j, 08q (output of veya-08m), 08r (output of veya-08l).
import os, sys, glob, json, time, tarfile, subprocess, traceback, re, zipfile, shutil, math
SMOKE = os.environ.get('VEYA_SMOKE') == '1'
ROLE = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ('disc',) else 'main'
if not SMOKE and ROLE == 'main':
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'timm', 'onnx', 'onnxruntime', 'onnxscript'], check=False, timeout=900)
    if not os.path.exists('/tmp/vr'):
        subprocess.run(['git', 'clone', '--depth', '1', '-b', 'data-v4-08.12', 'https://github.com/ulacoder/veya-ai-model.git', '/tmp/vr'], check=True)
REPO = os.environ.get('VEYA_REPO', '/tmp/vr'); sys.path[:0] = [f'{REPO}/training/veya_v2']
import numpy as np, pandas as pd, cv2, torch, timm
import torch.nn as nn, torch.nn.functional as F
from concurrent.futures import ProcessPoolExecutor
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
import train as T
import brain as B
cv2.setNumThreads(1)
T0 = time.time(); INPUT = os.environ.get('VEYA_INPUT', '/kaggle/input')
DATA, OUT = os.environ.get('VEYA_DATA', '/tmp/veya_data'), os.environ.get('VEYA_OUT', '/kaggle/working/r08s')
os.makedirs(DATA, exist_ok=True); os.makedirs(OUT, exist_ok=True)
log = lambda *a: print(f'[{(time.time()-T0)/60:5.1f} min]', *a, flush=True)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'; TASKS = ['dr', 'glaucoma', 'cataract']
CS = 96 if SMOKE else 320                                     # close-up size in pixels
NETS = {'disc_cnx': 'convnext_tiny.fb_in22k_ft_in1k_384', 'disc_dino': 'vit_small_patch14_dinov2.lvd142m'}
KW = {'disc_dino': dict(img_size=CS // 14 * 14)}
size_of = lambda k: CS // 14 * 14 if k == 'disc_dino' else CS
sig = lambda x: 1 / (1 + np.exp(-np.clip(np.asarray(x, np.float64), -40, 40))); lgt = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


# ------------------------------------------------------------------------------------------------ the disc close-up
def closeup(img, box, size, rng=None):
    """Square around the disc, side 2.2 disc diameters (disc.py); in training with rotation, zoom, shift and flips."""
    cx, cy, side = box; k = img.shape[0] / 512; z = size / (side * k); a = 0.; dx = dy = 0.; fx = 1
    if rng is not None:
        z *= rng.uniform(.75, 1.2); a = rng.uniform(-30, 30); dx, dy = rng.uniform(-.1, .1, 2) * side * k; fx = -1 if rng.random() < .5 else 1
    c, s = math.cos(math.radians(a)) * z, math.sin(math.radians(a)) * z; x0, y0 = cx * k + dx, cy * k + dy
    M = np.array([[c * fx, -s * fx, 0], [s, c, 0]], np.float64); M[:, 2] = size / 2 - M[:, :2] @ [x0, y0]
    return cv2.warpAffine(np.ascontiguousarray(img), M, (size, size), flags=cv2.INTER_LINEAR if z > 1 else cv2.INTER_AREA)


def colour(x, rng):
    x = x.astype(np.float32) * rng.uniform(.7, 1.3) + rng.uniform(-20, 20); m = x.mean(); x = (x - m) * rng.uniform(.75, 1.3) + m
    x = np.clip(x * rng.uniform(.88, 1.12, 3), 0, 255)
    if rng.random() < .3: x = 255 * (x / 255) ** rng.uniform(.75, 1.3)
    if rng.random() < .3: x = cv2.GaussianBlur(x, (0, 0), rng.uniform(.6, 2.2))
    if rng.random() < .1: x = np.repeat(x.mean(2, keepdims=True), 3, 2)
    return np.clip(x + (rng.normal(0, rng.uniform(1, 7), x.shape) if rng.random() < .25 else 0), 0, 255)


class DiscDS(torch.utils.data.Dataset):
    def __init__(s, df, size, train=False, cond=None):
        s.p, s.b, s.y, s.size, s.train, s.cond = df.path.tolist(), df[['bx', 'by', 'bs']].values, df.glaucoma.values.astype(np.float32), size, train, cond

    def __len__(s): return len(s.p)

    def __getitem__(s, i):
        im = T.load_image(os.path.join(DATA, s.p[i]), 512); rng = None
        if s.train:
            rng = np.random.default_rng((os.getpid() * 1_000_003 + i * 7919 + int(time.time() * 1e6)) % 2 ** 32); u = rng.random()
            im = T.reflect_sim(im.astype(np.float32), rng) if u < .4 else T.adapter_sim(im, rng) if u < .6 else im
        elif s.cond:
            seed, pat, gain, sub = s.cond; im = T.reflect_sim(im.astype(np.float32), np.random.default_rng(seed * 1_000_003 + i), pat, gain, sub)
        x = closeup(im, s.b[i], s.size, rng).astype(np.float32); x = colour(x, rng) if s.train else x
        return torch.from_numpy((((x - T.MEAN) / T.STD).astype(np.float32)).transpose(2, 0, 1).copy()), s.y[i]


def disc_net(key, pretrained=True):
    n = 'resnet10t' if SMOKE else NETS[key]
    return timm.create_model(n, pretrained=pretrained and not SMOKE, num_classes=1, drop_rate=.3, **({} if SMOKE else {**KW.get(key, {}), 'drop_path_rate': .15}))


@torch.no_grad()
def disc_predict(m, df, size, cond=None):
    dl = torch.utils.data.DataLoader(DiscDS(df, size, cond=cond), 64, num_workers=0 if SMOKE else 2); o = []; m.eval()
    for x, _ in dl:
        x = x.to(DEV)
        with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'):
            o.append(((m(x) + m(x.flip(3))) / 2).float().cpu().numpy().reshape(-1))
    return np.concatenate(o)


def macro(df, z):
    a = [roc_auc_score(g.glaucoma, z[g.index]) for _, g in df.reset_index(drop=True).groupby('src') if g.glaucoma.nunique() == 2 and g.glaucoma.value_counts().min() >= 8]
    return float(np.mean(a)) if a else float(roc_auc_score(df.glaucoma, z))


def train_disc(key):
    D = pd.read_csv(f'{DATA}/disc_train.csv'); V = pd.read_csv(f'{DATA}/disc_val.csv'); size = size_of(key); torch.manual_seed(0)
    n = D.groupby(['src', 'glaucoma']).image_id.transform('size'); w = (D.groupby('src').image_id.transform('size') ** .5) / n
    w = (w / w.max()).values; m = disc_net(key).to(DEV); ema = T.EMA(m, .999) if hasattr(T, 'EMA') and not SMOKE else None
    per, ep, bs = (64, 1, 8) if SMOKE else (24000, 7, 48); lr = 4e-5 if key == 'disc_dino' else 1e-4
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=.05); steps = ep * (per // bs)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / (.08 * steps + 1)) * (.02 + .98 * .5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    sc = torch.amp.GradScaler(enabled=DEV == 'cuda'); best = -1; hist = []; t0 = time.time()
    for e in range(ep):
        m.train(); smp = torch.utils.data.WeightedRandomSampler(torch.from_numpy(w), per, True, generator=torch.Generator().manual_seed(e)); L_ = []
        for x, y in torch.utils.data.DataLoader(DiscDS(D, size, True), bs, sampler=smp, num_workers=0 if SMOKE else 2, drop_last=True):
            x, y = x.to(DEV), y.to(DEV) * .92 + .04
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'):
                loss = F.binary_cross_entropy_with_logits(m(x).float().squeeze(1), y)
            opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(m.parameters(), 1.); sc.step(opt); sc.update(); sch.step(); L_.append(loss.item())
            if ema: ema.update(m)
        ev = m
        if ema:
            ev = disc_net(key, False).to(DEV); ev.load_state_dict(m.state_dict()); ema.copy_to(ev)
        a, r = macro(V, disc_predict(ev, V, size)), macro(V, disc_predict(ev, V, size, (3, 'a', (.6, 1.6), None))); s = (a + r) / 2
        hist.append(dict(epoch=e, loss=float(np.mean(L_)), val_clean=a, val_reflections=r, min=(time.time() - t0) / 60)); print('epoch', key, hist[-1], flush=True)
        if s > best:
            best = s; torch.save({'model': {k: v.half() if v.is_floating_point() else v for k, v in ev.state_dict().items()}, 'size': size, 'timm': NETS[key], 'val': s}, f'{OUT}/{key}.pt')
        json.dump(hist, open(f'{OUT}/{key}_history.json', 'w'), indent=1)
        if (time.time() - t0) > 3.2 * 3600: break


if ROLE == 'disc':
    train_disc(sys.argv[2]); sys.exit(0)

# ------------------------------------------------------------------------------------------------ inputs
R, MD, NOTE = {}, ['# VEYA 08s: glaucoma from the optic disc, and the full exam of the 08r networks', ''], []


def run(fn):
    try:
        fn(); log('done', fn.__name__)
    except Exception:
        log('FAILED', fn.__name__); traceback.print_exc(); MD.append(f'**{fn.__name__} failed: {traceback.format_exc()[-500:]}**')
    json.dump(R, open(f'{OUT}/checks_08s.json', 'w'), indent=1, default=float); open(f'{OUT}/CHECKS_08s.md', 'w').write('\n'.join(MD))


NB = [d for d in glob.glob(f'{INPUT}/notebooks/*/*') + glob.glob(f'{INPUT}/veya-*') if os.path.isdir(d)]
shallow = lambda pat: [f for d in NB for dep in ('', '*/', '*/preds/', '*/*/', '*/*/*/') for f in glob.glob(f'{d}/{dep}{pat}')]
for p in sorted(set(shallow('img_*.tar'))):
    with tarfile.open(p) as tar:
        tar.extractall(DATA)
    log('extracted', os.path.basename(p))
L = pd.read_csv(shallow('labels_v6.csv')[0], low_memory=False); L['image_id'] = L.image_id.astype(str)
L['src'] = np.where(L.dataset.isin(['smdg', 'chaksu']), L.subset.astype(str), L.dataset.astype(str)); LI = L.set_index('image_id')
N = pd.read_csv(shallow('labels_v7new.csv')[0], low_memory=False); N['image_id'] = N.image_id.astype(str); N['src'] = N.dataset
RF, AD, OLD = ['convnext_rf', 'vit_rf', 'effv2s_rf'], ['convnext_ad', 'vit_ad', 'effv2s_ad'], ['convnext', 'vit', 'effv2s']
missing = [k for k in RF + AD + OLD if not shallow(f'models/{k}/best.pt')]; log('labels', len(L), 'new', len(N), 'missing models', missing); assert not missing


def preds(m, sp):
    z = np.load(sorted(shallow(f'{m}_{sp}.npz'), key=lambda x: '/r08j/' not in x)[0], allow_pickle=True)
    return pd.DataFrame({k: sig(z[k]) for k in TASKS}, index=z['image_id'].astype(str))


def ens(mem, sp):
    d = [preds(m, sp) for m in mem]; ids = d[0].index
    for x in d[1:]: ids = ids.intersection(x.index)
    return sum(x.loc[ids] for x in d) / len(d)


def boot(y, ps, pat=None, n=600):
    """AUC of every column and the gain of the last over the first, one common bootstrap (by patient)."""
    y = np.asarray(y).astype(int); u, inv = np.unique(np.arange(len(y)) if pat is None else np.asarray(pat).astype(str), return_inverse=True)
    o = np.argsort(inv, kind='stable'); st = np.searchsorted(inv[o], np.arange(len(u) + 1)); ix = [o[st[i]:st[i + 1]] for i in range(len(u))]; rng = np.random.default_rng(0); a = []
    for _ in range(n):
        s = np.concatenate([ix[i] for i in rng.integers(len(u), size=len(u))])
        if 0 < y[s].sum() < len(s): a.append([roc_auc_score(y[s], p[s]) for p in ps])
    a = np.array(a); q = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    return [[float(roc_auc_score(y, p)), *q(a[:, i])] for i, p in enumerate(ps)], [float(np.mean(a[:, -1] - a[:, 0])), *q(a[:, -1] - a[:, 0])]


f3 = lambda t: f'{t[0]:.3f} [{t[1]:.3f}-{t[2]:.3f}]'; g3 = lambda t: '{:+.3f} [{:+.3f}, {:+.3f}]'.format(*t)
FDC = [('dr', r'diabet|\bn?pdr\b'), ('glaucoma', r'glauc|cupping'), ('cataract', r'cataract|\bpco\b|\bnuclear|cortical'), ('normal', r'^\s*(normal|healthy|within normal|wnl)')]


# ------------------------------------------------------------------------------------------------ A. the FD3611 table
def fd_table():
    import requests
    if not SMOKE:
        f = '/tmp/fd.zip'
        for k in range(4):
            try:
                with requests.get('https://ndownloader.figshare.com/files/64010341', stream=True, timeout=60) as r:
                    r.raise_for_status()
                    with open(f, 'wb') as o: shutil.copyfileobj(r.raw, o, 1 << 22)
                break
            except Exception as e:
                log('retry', repr(e)[:200]); time.sleep(20)
        with zipfile.ZipFile(f) as z:
            for n in z.namelist():
                if not n.lower().endswith(('.png', '.jpg', '.jpeg', '/')):
                    open(f'{OUT}/fd3611_' + os.path.basename(n), 'wb').write(z.read(n))
        os.remove(f)
    t = pd.read_csv(glob.glob(f'{OUT}/fd3611_*metadata*.csv')[0]); t.columns = [str(c).strip() for c in t.columns]
    print(t.shape, '\n', t.head(6).to_string()); [print('\n', c, t[c].nunique(), '\n', t[c].astype(str).value_counts().head(25).to_string()) for c in t.columns]
    pid = next(c for c in t.columns if 'patient' in c.lower()); eye = {e: next((c for c in t.columns if re.fullmatch(rf'.*\b{e}\b.*', c.replace('_', ' '), re.I)), None) for e in ('left', 'right')}
    MD.extend(['## A. FD3611, the published table', '', f'- {len(t)} rows, columns: {list(t.columns)}', f'- diagnosis per eye taken from {eye}, patient id from {pid}'])
    if not all(eye.values()):
        MD.append('- no per-eye diagnosis columns, folders are kept'); return
    ix = t.drop_duplicates(pid).assign(k=lambda d: d[pid].astype(str).str.replace(r'\.0$', '', regex=True)).set_index('k'); m = N.dataset.values == 'fd3611'
    e = N.image_id.str.extract(r'(\d+)_(le?f?t|right)', flags=re.I); N['pat'] = np.where(m & e[0].notna(), e[0], N.patient.astype(str)); N['dx'] = ''
    for i in np.where(m & e[0].notna())[0]:
        if e[0][i] in ix.index: N.loc[N.index[i], 'dx'] = str(ix.at[e[0][i], eye['right' if e[1][i].lower() == 'right' else 'left']])
    for k, p in FDC: N[f'dx_{k}'] = np.where(m & (N.dx != '') & (N.dx != 'nan'), N.dx.str.contains(p, case=False, regex=True).astype(int), -1)
    c = N[m]; R['fd_dx'] = c.dx.value_counts().head(60).to_dict()
    MD.extend([f'- photos with a diagnosis found: {(c.dx_dr >= 0).mean():.1%}', '', '| folder | ' + ' | '.join(k for k, _ in FDC) + ' |', '|---|---|---|---|---|'] + [f'| {a} ({len(g)}) | ' + ' | '.join(str(int((g[f"dx_{k}"] == 1).sum())) for k, _ in FDC) + ' |' for a, g in c.groupby('cls')] + [''])
    N.to_csv(f'{OUT}/labels_v7new_dx.csv', index=False)


# ------------------------------------------------------------------------------------------------ B. the _rf networks outside
FULL = {}


def outside():
    N['pat'] = N.get('pat', N.patient.astype(str)); d = N.copy()
    for h in T.HEADS:
        if h not in d: d[h] = -1
    d[T.HEADS] = d[T.HEADS].fillna(-1).astype(int)
    for k in RF + AD + OLD:
        c = torch.load(shallow(f'models/{k}/best.pt')[0], map_location='cpu', weights_only=False); m = T.build_model(k, pretrained=False); m.load_state_dict(c['model']); m.to(DEV)
        r = T.predict(m, d, DATA, c['cfg']['size'], bs=32, tta=True, device=DEV, workers=0 if SMOKE else 4); FULL[k] = {t: sig(r[t]) for t in TASKS}; del m; log('outside', k)
    out = N.copy(); G = {'v4': OLD, 'v6': AD, 'rf': RF, 'all nine': OLD + AD + RF}; P = {g: {t: sum(FULL[k][t] for k in mem) / len(mem) for t in TASKS} for g, mem in G.items()}
    for g in G:
        for t in TASKS: out[f'{g}_{t}'] = P[g][t]
    out.to_csv(f'{OUT}/predictions_new_clinics.csv', index=False); FULL['P'] = P
    thr = {g: {t: B.best_threshold(*vy(ens(mem, 'val'), t)) for t in TASKS} for g, mem in G.items()}; R['thr_val'] = thr
    MD.extend(['## B. Clinics never seen in training', '', 'Threshold from our own validation set. Gain = _rf minus v4, paired, by patient.', '', '| question | n (sick) | v4 | v6 | rf (08r) | all nine | gain rf - v4 | rf: finds / clears |', '|---|---|---|---|---|---|---|---|'])
    fd, cl, gr = N.dataset.values == 'fd3611', N.cls.values, N.dr_grade.values; Q = [('FD3611, folder: DR vs normal', 'dr', fd & np.isin(cl, ['dr', 'normal']), cl == 'dr'), ('FD3611, folder: hazy media vs normal, by the cataract output', 'cataract', fd & np.isin(cl, ['media hazy', 'normal']), cl == 'media hazy'), ('FD3611, folder: disc disorder vs normal, by the glaucoma output', 'glaucoma', fd & np.isin(cl, ['optic disc disorder', 'normal']), cl == 'optic disc disorder')]
    if 'dx_dr' in N:
        ok = fd & (N.dx_dr.values >= 0)
        for t in TASKS:
            s = N[f'dx_{t}'].values == 1; Q += [(f'FD3611, doctor\'s diagnosis: {t} vs normal', t, ok & (s | (N.dx_normal.values == 1)), s), (f'FD3611, doctor\'s diagnosis: {t} vs everyone else', t, ok, s)]
    for k, nm in (('fdr26', 'Morocco'), ('pydr', 'Paraguay')): Q.append((f'{nm}: DR stage 2+ vs 0-1', 'dr', N.dataset.values == k, gr >= 2))
    for nm, t, m, pos in Q:
        y = pos[m].astype(int)
        if min(y.sum(), len(y) - y.sum()) < 8: continue
        a, _ = boot(y, [P[g][t][m] for g in G], N.pat.values[m]); _, gain = boot(y, [P['v4'][t][m], P['rf'][t][m]], N.pat.values[m]); f = P['rf'][t][m] >= thr['rf'][t]
        R[f'out|{nm}'] = dict(auc=dict(zip(G, a)), gain=gain, sens=float(f[y == 1].mean()), spec=float((~f[y == 0]).mean()), n=len(y), sick=int(y.sum()))
        MD.append(f'| {nm} | {len(y)} ({y.sum()}) | ' + ' | '.join(map(f3, a)) + f' | {g3(gain)} | {f[y == 1].mean():.2f} / {(~f[y == 0]).mean():.2f} |')
    MD.append('')


def vy(P, t):
    y = LI.loc[P.index, t].values.astype(int); return y[y >= 0], P[t].values[y >= 0]


# ------------------------------------------------------------------------------------------------ C. the disc
def _boxes(paths):
    import onnxruntime as ort
    sys.path.insert(0, REPO); import disc as DM
    o = ort.SessionOptions(); o.intra_op_num_threads = 1; s = ort.InferenceSession(f'{REPO}/model_bundle/ensemble/disc_seg.onnx', o, providers=['CPUExecutionProvider']); n = s.get_inputs()[0].name; r = []
    for p in paths:
        x = cv2.resize(T.load_image(os.path.join(DATA, p), 512), (384, 384), interpolation=cv2.INTER_AREA).astype(np.float32); x = ((x - T.MEAN) / T.STD).transpose(2, 0, 1)[None].astype(np.float32)
        r.append(DM.disc_box(sig(s.run(None, {n: x})[0])[0, 0], 512))
    return r


def boxes(df):
    p = df.path.tolist(); ch = [p[i:i + 200] for i in range(0, len(p), 200)]; r = []; t = time.time()
    if SMOKE: r = _boxes(p)
    else:
        with ProcessPoolExecutor(os.cpu_count() or 4) as ex:
            for i, x in enumerate(ex.map(_boxes, ch)):
                r += x
                if i % 20 == 0: log('discs', len(r), 'of', len(p), f'{len(r)/(time.time()-t):.0f}/s')
    b = np.array(r, float); return df.assign(bx=b[:, 0], by=b[:, 1], bs=b[:, 2], disc_ok=b[:, 3]).reset_index(drop=True)


def disc_data():
    g = L[L.glaucoma.isin([0, 1])].copy(); tr = g[(g.split == 'train') & (g.src != 'smdg:G1020')]; k = tr.groupby(['src', 'glaucoma']).size().unstack(fill_value=0).reindex(columns=[0, 1], fill_value=0); good = k[(k.min(1) >= (5 if SMOKE else 25))].index; cap = 20 if SMOKE else 9000
    parts = [h.sample(min(len(h), cap), random_state=0) for (s, _), h in tr[tr.src.isin(good)].groupby(['src', 'glaucoma'])]
    if not parts and SMOKE: parts = [tr]
    tr = pd.concat(parts); va = g[g.split == 'val']; va = pd.concat([h.sample(min(len(h), 400), random_state=0) for _, h in va[va.src != 'smdg:G1020'].groupby(['src', 'glaucoma'])])
    R['disc_sources'] = {s: [int(v) for v in k.loc[s]] for s in k.index}
    MD.extend(['## C. The optic disc close-up', '', f'- train {len(tr)} photos from {tr.src.nunique()} sources that hold both classes: ' + ', '.join(f'{s} {k.loc[s, 0]}/{k.loc[s, 1]}' for s in good), '- left out of training (one class only, too few, or G1020): ' + ', '.join(f'{s} {k.loc[s, 0]}/{k.loc[s, 1]}' for s in k.index if s not in good), f'- validation {len(va)} photos'])
    boxes(tr).to_csv(f'{DATA}/disc_train.csv', index=False); boxes(va).to_csv(f'{DATA}/disc_val.csv', index=False)
    S = pd.read_csv(shallow('subset.csv')[0], low_memory=False) if shallow('subset.csv') else L[L.split.str.startswith('test')].copy(); S['image_id'] = S.image_id.astype(str); S['row'] = np.arange(len(S))
    boxes(S).to_csv(f'{DATA}/disc_subset.csv', index=False); boxes(N).to_csv(f'{DATA}/disc_new.csv', index=False)
    a = [pd.read_csv(f'{DATA}/disc_{n}.csv', low_memory=False) for n in ('train', 'subset', 'new')]; MD.append('- disc found on ' + ', '.join(f'{x.disc_ok.mean():.1%} ({n})' for n, x in zip(('train', 'tests', 'new clinics'), a)) + '')
    q = a[1][a[1].glaucoma.isin([0, 1])].groupby('glaucoma').sample(8, random_state=1, replace=True)
    cv2.imwrite(f'{OUT}/disc_closeups.jpg', cv2.cvtColor(np.vstack([np.hstack([closeup(T.load_image(os.path.join(DATA, r.path), 512), (r.bx, r.by, r.bs), 200) for r in h.itertuples()]) for _, h in q.groupby('glaucoma')]), cv2.COLOR_RGB2BGR))


def disc_train():
    src = os.environ.get('VEYA_SELF') or '/tmp/s08.py'
    if not os.path.exists(src): shutil.copy(f'{REPO}/training/infomatrix_v3/VEYA_08s_disc_closeup_kaggle.py', src)
    if SMOKE:
        [train_disc(k) for k in NETS]; return
    P = [subprocess.Popen([sys.executable, src, 'disc', k], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g % max(1, torch.cuda.device_count()))), stdout=open(f'{OUT}/log_{k}.txt', 'w'), stderr=subprocess.STDOUT) for g, k in enumerate(NETS)]
    while any(p.poll() is None for p in P):
        time.sleep(120)
        for k in NETS: log(k, open(f'{OUT}/log_{k}.txt', errors='ignore').read()[-260:].replace('\n', ' '))


COND = {'clean': None, 'refl1': (5, 'b', (.8, 1.2), False), 'sub1': (5, 'b', (.8, 1.2), True), 'refl2': (6, 'b', (1.6, 2.4), False)}


def disc_exam():
    S, W, V = (pd.read_csv(f'{DATA}/disc_{n}.csv', low_memory=False) for n in ('subset', 'new', 'val')); S['src'] = np.where(S.dataset.isin(['smdg', 'chaksu']), S.subset.astype(str), S.dataset.astype(str)); Z = {}
    for k in NETS:
        if not os.path.exists(f'{OUT}/{k}.pt'): NOTE.append(f'{k} missing'); continue
        c = torch.load(f'{OUT}/{k}.pt', map_location='cpu', weights_only=False); m = disc_net(k, False); m.load_state_dict({a: b.float() if b.is_floating_point() else b for a, b in c['model'].items()}); m.to(DEV); Z[k] = {'val': disc_predict(m, V, c['size']), 'new': disc_predict(m, W, c['size']), **{n: disc_predict(m, S, c['size'], q) for n, q in COND.items()}}; log('disc exam', k)
    ks = list(Z); d = {n: sum(Z[k][n] for k in ks) / len(ks) for n in Z[ks[0]]}
    ev = ens(RF, 'val').reindex(V.image_id.astype(str)); ok = ev.glaucoma.notna().values; X = np.c_[lgt(ev.glaucoma.values[ok]), d['val'][ok]]; yv = V.glaucoma.values[ok].astype(int); nn_ = V[ok].groupby(['src', 'glaucoma']).image_id.transform('size').values
    lr = LogisticRegression(C=1e3).fit(X, yv, sample_weight=1 / nn_ ** .5); b = lr.coef_[0]; b = np.clip(b, 0, None); fuse = lambda full, disc: lgt(full) * b[0] + disc * b[1] + lr.intercept_[0]
    R['fusion'] = dict(full=float(b[0]), disc=float(b[1]), intercept=float(lr.intercept_[0])); MD.extend([f'- fusion weights from val: whole photo {b[0]:.2f}, disc {b[1]:.2f}', '', '| set | n (sick) | photo condition | whole photo (08r) | ' + ' | '.join(ks) + ' | both discs | fusion | gain of fusion |', '|' + '---|' * (7 + len(ks))])
    E = {}
    for n in COND:
        z = [np.load(f, allow_pickle=True)['glaucoma'] for k in RF for f in shallow(f'{k}__{n}.npz')[:1]]
        if len(z) == 3 and len(z[0]) == len(S): E[n] = sum(sig(v) for v in z) / 3
        else:
            q = pd.concat([ens(RF, 'test'), ens(RF, 'test_ext')]); q = q[~q.index.duplicated()].reindex(S.image_id.astype(str)).glaucoma.values
            if n == 'clean': E[n] = np.nan_to_num(q, nan=.5)
    tests = [('internal test', (S.split == 'test').values), ('Remidio', (S.src == 'chaksu_test:Remidio').values), ('Brazil', (S.src == 'brg').values), ('PAPILA', (S.src == 'smdg:PAPILA').values)]
    for nm, m0 in tests:
        m = m0 & S.glaucoma.isin([0, 1]).values; y = S.glaucoma.values[m].astype(int)
        if len(y) < 20 or len(set(y)) < 2: continue
        for n in E:
            a, g = boot(y, [E[n][m], *[Z[k][n][m] for k in ks], d[n][m], fuse(E[n], d[n])[m]]); R[f'disc|{nm}|{n}'] = dict(auc=a, gain=g); MD.append(f'| {nm} | {len(y)} ({y.sum()}) | {n} | ' + ' | '.join(map(f3, a)) + f' | {g3(g)} |')
    P = FULL['P']['rf']['glaucoma']; fd = N.dataset.values == 'fd3611'; q = [('FD3611 folder: disc disorder vs normal', fd & N.cls.isin(['optic disc disorder', 'normal']).values, (N.cls == 'optic disc disorder').values)]
    if 'dx_glaucoma' in N: q.append(("FD3611 doctor's diagnosis: glaucoma vs normal", fd & ((N.dx_glaucoma == 1) | (N.dx_normal == 1)).values, (N.dx_glaucoma == 1).values))
    for nm, m, pos in q:
        y = pos[m].astype(int)
        if min(y.sum(), len(y) - y.sum()) < 8: continue
        a, g = boot(y, [P[m], *[Z[k]['new'][m] for k in ks], d['new'][m], fuse(P, d['new'])[m]], N.pat.values[m]); R[f'disc|{nm}'] = dict(auc=a, gain=g); MD.append(f'| {nm} | {len(y)} ({y.sum()}) | clean | ' + ' | '.join(map(f3, a)) + f' | {g3(g)} |')
    MD.append(''); np.savez_compressed(f'{OUT}/disc_logits.npz', **{f'{k}__{n}': v for k in ks for n, v in Z[k].items()}); S.to_csv(f'{OUT}/disc_subset.csv', index=False); W.to_csv(f'{OUT}/disc_new.csv', index=False)


# ------------------------------------------------------------------------------------------------ D. percentages and export
def ece(y, p, n=10):
    b = np.minimum((p * n).astype(int), n - 1); return float(sum((b == i).mean() * abs(y[b == i].mean() - p[b == i].mean()) for i in range(n) if (b == i).any()))


def percent():
    MD.extend(['## D. Percentages of the 08r networks', '', 'ECE = by how much the shown percentage is off on average. The correction uses val only.', '', '| disease | a, b | internal test before -> after | outside before -> after |', '|---|---|---|---|']); V, Te, Ex = (ens(RF, s) for s in ('val', 'test', 'test_ext')); R['platt'] = {}
    for t in TASKS:
        y, p = vy(V, t); lr = LogisticRegression(C=1e6).fit(lgt(p)[:, None], y); a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0]); c = lambda q: sig(a * lgt(q) + b); y1, p1 = vy(Te, t); o = []
        for s, g in LI.loc[Ex.index].groupby('src'):
            yy, pp = g[t].values.astype(int), Ex.loc[g.index, t].values; k = yy >= 0
            if k.sum() >= 40 and len(set(yy[k])) == 2: o.append((s, ece(yy[k], pp[k]), ece(yy[k], c(pp[k]))))
        R['platt'][t] = dict(a=a, b=b, threshold=float(c(np.array([B.best_threshold(y, p)]))[0]), test=[ece(y1, p1), ece(y1, c(p1))], ext=o); MD.append(f'| {t} | {a:.3f}, {b:.3f} | {ece(y1, p1):.3f} -> {ece(y1, c(p1)):.3f} | ' + '; '.join(f'{s} {u:.3f} -> {v:.3f}' for s, u, v in o) + ' |')
    MD.append('')


class Wrap(nn.Module):
    def __init__(s, m): super().__init__(); s.m = m; s.register_buffer('mu', torch.tensor(T.MEAN).view(1, 3, 1, 1)); s.register_buffer('sd', torch.tensor(T.STD).view(1, 3, 1, 1))
    def forward(s, image):
        o = s.m((image - s.mu) / s.sd); return torch.cat([torch.sigmoid(o[t]).reshape(-1, 1) for t in TASKS], 1)


def export():
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic, QuantType
    c = torch.load(shallow('models/convnext_rf/best.pt')[0], map_location='cpu', weights_only=False); m = T.build_model('convnext_rf', pretrained=False); m.load_state_dict(c['model']); w = Wrap(m).eval(); sz = c['cfg']['size']; f = f'{OUT}/veya_offline_fp32.onnx'
    torch.onnx.export(w, torch.zeros(1, 3, sz, sz), f, input_names=['image'], output_names=['dr_glaucoma_cataract'], dynamic_axes={'image': {0: 'n'}, 'dr_glaucoma_cataract': {0: 'n'}}, opset_version=17, dynamo=False)
    quantize_dynamic(f, f'{OUT}/veya_offline_int8.onnx', weight_type=QuantType.QInt8, op_types_to_quantize=['MatMul', 'Gemm'])
    te = L[L.split == 'test']; S = pd.concat([te[te[t] == v].sample(min(20 if SMOKE else 250, int((te[t] == v).sum())), random_state=0) for t in TASKS for v in (0, 1)]).drop_duplicates('image_id'); X = [T.load_image(os.path.join(DATA, p), sz).astype(np.float32).transpose(2, 0, 1)[None] for p in S.path]; O = {}
    MD.extend(['## E. One network without internet (ConvNeXt 08r)', '', f'{len(S)} test photos, processor with {os.cpu_count()} cores, no graphics card.', '', '| file | size | seconds per photo | DR | glaucoma | cataract | biggest change of a probability |', '|---|---|---|---|---|---|---|'])
    for n in ('fp32', 'int8'):
        g = f'{OUT}/veya_offline_{n}.onnx'; s = ort.InferenceSession(g, providers=['CPUExecutionProvider']); t0 = time.time(); O[n] = np.concatenate([s.run(None, {'image': x})[0] for x in X]); dt = (time.time() - t0) / len(X); a = [float(roc_auc_score(S[t][S[t] >= 0], O[n][(S[t] >= 0).values, i])) for i, t in enumerate(TASKS)]
        R[f'offline_{n}'] = dict(mb=os.path.getsize(g) / 1e6, sec=dt, auc=a); MD.append(f'| {n} | {os.path.getsize(g)/1e6:.0f} MB | {dt:.2f} | ' + ' | '.join(f'{v:.3f}' for v in a) + f' | {np.abs(O[n]-O["fp32"]).max():.3f} |')
    x = torch.from_numpy(np.concatenate(X[:16]))
    with torch.no_grad(): MD.append(f'\nLargest difference between PyTorch and the exported file: {np.abs(w(x).numpy() - O["fp32"][:16]).max():.2e}')


for fn in (fd_table, outside, percent, export, disc_data, disc_train, disc_exam): run(fn)
MD += [f'- {n}' for n in NOTE]; open(f'{OUT}/CHECKS_08s.md', 'w').write('\n'.join(MD)); log('ALL DONE'); print('\n'.join(MD))
