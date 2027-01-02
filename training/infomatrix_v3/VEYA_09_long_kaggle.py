# VEYA 09: the long training for Infomatrix Asia 2027. Stage 1 of 2.
#
#  Two large networks (ConvNeXt-Base and ViT-Base DINOv2, about 88 million weights each; our best ones so far have 50 and 86)
#  learn from two kinds of photos at once:
#    - one million synthetic photos of SynFundus-1M with eleven diagnoses. They have heads of their own, so a mistake of the
#      generator never becomes a label of our three diseases. Synthetic photos are never used in a test or counted as patients.
#    - all real training photos, for retinopathy, its grade, glaucoma, cataract and the ten signs of glaucoma that the graders
#      of JustRAIGS marked (thin rim, nerve fibre defects, haemorrhage and so on).
#  In the beginning 3 of 10 photos are real, in the end 7 of 10.
#  Stage 2 (08u, plan l) takes these weights, real photos only, a higher resolution, the soft answers of the best networks.
#
#  A session lives 12 hours. Everything that is needed to go on is saved every 40 minutes: attach the output of the last
#  session and start the same file again, it continues at the same place. VEYA_HOURS: of this session, VEYA_TOTAL: of the whole stage.
#
# Kaggle, GPU T4 x2, Internet ON. Inputs: 08a6 (data v6) and the older img tars, 08m (labels_v7new), 08z synthetic 1 and 2,
# 08z real photos, and for a continuation the last output of this notebook.
import os, sys, glob, json, time, math, re, shutil, subprocess, tarfile, traceback, hashlib
SMOKE = os.environ.get('VEYA_SMOKE') == '1'; ROLE = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] == 'train' else 'main'
if not SMOKE and ROLE == 'main':
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'timm', 'huggingface_hub'], check=False, timeout=900)
    if not os.path.exists('/tmp/vr'): subprocess.run(['git', 'clone', '--depth', '1', '-b', 'data-v4-08.12', 'https://github.com/ulacoder/veya-ai-model.git', '/tmp/vr'], check=True)
REPO = os.environ.get('VEYA_REPO', '/tmp/vr'); sys.path[:0] = [f'{REPO}/training/veya_v2', f'{REPO}/training/infomatrix_v3', REPO]
import numpy as np, pandas as pd, cv2, torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
import train as T
import real_v7 as RV
cv2.setNumThreads(1)
INPUT, DATA, WORK = os.environ.get('VEYA_INPUT', '/kaggle/input'), os.environ.get('VEYA_DATA', '/tmp/veya_data'), os.environ.get('VEYA_WORK', '/kaggle/working')
OUT = f'{WORK}/veya_out'; SELF = os.environ.get('VEYA_SELF') or os.path.abspath(__file__); [os.makedirs(d, exist_ok=True) for d in (DATA, f'{OUT}/models')]
T0 = float(os.environ.get('VEYA_T0', time.time())); hours = lambda: (time.time() - T0) / 3600; log = lambda *a: print(f'[{hours():.2f} h]', *a, flush=True)
SESSION, TOTAL = float(os.environ.get('VEYA_HOURS', 11.2)), float(os.environ.get('VEYA_TOTAL', 10.3))      # from the start of the session with all preparations; of pure training
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'; NW = 0 if SMOKE else 2
SYN = ['dr', 'glaucoma', 'amd', 'dme', 'rvo', 'pm', 'dm', 'crp', 'erm', 'htr', 'ode']; SIGNS = RV.SIGNS
NETS = {'convnext_b': dict(timm='convnext_base.fb_in22k_ft_in1k', size=320, bs=32, accum=2, lr=1.2e-4, drop_path=.2),
        'vit_b': dict(timm='vit_base_patch14_dinov2.lvd142m', size=308, bs=32, accum=2, lr=6e-5, drop_path=.1, layer_decay=.8, kwargs=dict(img_size=308))}
if SMOKE: NETS = {'convnext_b': dict(timm='resnet10t', size=96, bs=8, accum=1, lr=1e-4), 'vit_b': dict(timm='vit_tiny_patch16_224', size=96, bs=8, accum=1, lr=1e-4, layer_decay=.8, kwargs=dict(img_size=96))}
T.MODELS.update(NETS); BLOCK = 24 if SMOKE else 64000           # photos between two looks at the validation photos


# ------------------------------------------------------------------------------------------------ data
NB = [d for d in glob.glob(f'{INPUT}/notebooks/*/*') + glob.glob(f'{INPUT}/veya-*') if os.path.isdir(d)]
shallow = lambda pat: [f for d in NB for dep in ('', '*/', '*/*/', '*/*/*/') for f in sorted(glob.glob(f'{d}/{dep}{pat}'))]


def tar_index(tars):
    """Where every photo lies inside the tar files: nothing has to be unpacked."""
    r = []
    for k, p in enumerate(tars):
        with tarfile.open(p) as t: r += [(m.name, k, m.offset_data, m.size) for m in t if m.isfile()]
    return pd.DataFrame(r, columns=['name', 'tar', 'at', 'size'])


def prepare():
    for p in sorted(set(shallow('img_*.tar'))):
        with tarfile.open(p) as t: t.extractall(DATA)
        log('extracted', os.path.basename(p))
    L = pd.read_csv(shallow('labels_v6.csv')[0], low_memory=False); N = pd.read_csv(shallow('labels_v7new.csv')[0], low_memory=False); V7 = shallow('labels_v7.csv'); S7 = shallow('justraigs_signs.csv')
    X, note = RV.training_table(L, N, pd.read_csv(V7[0], low_memory=False) if V7 else None, pd.read_csv(S7[0], low_memory=False) if S7 else None)
    ok = np.array([os.path.exists(os.path.join(DATA, p)) for p in X.path]); log('real photos', len(X), 'missing files', int((~ok).sum())); assert (~ok).mean() < .002; X = X[ok].reset_index(drop=True)
    tr, v = X[X.split == 'train'].reset_index(drop=True), X[X.split == 'val'].copy(); keep = set()
    for t in T.BINARY:
        for _, g in v[v[t] >= 0].groupby(['src', t]): keep |= set(g.sample(min(len(g), 4 if SMOKE else 200), random_state=0).index)
    tr.to_csv(f'{DATA}/real.csv', index=False); v.loc[sorted(keep)].to_csv(f'{DATA}/val.csv', index=False); note += [f'real training photos {len(tr)}, validation {len(keep)}', str(tr.groupby("dataset").size().sort_values(ascending=False).to_dict())]
    tars = sorted(shallow('syn/*.tar')); need = sum(map(os.path.getsize, tars)); free = shutil.disk_usage('/tmp').free; log('synthetic tars', len(tars), f'{need / 1e9:.1f} GB, free {free / 1e9:.1f} GB')
    if not SMOKE and free > need + 6e9:                       # the input folder is a network disk, slow for single photos
        os.makedirs(f'{DATA}/syn', exist_ok=True); new = []
        for p in tars: q = f'{DATA}/syn/{os.path.basename(p)}'; shutil.copyfile(p, q); new.append(q)
        tars = new; log('copied')
    I = tar_index(tars); Y = pd.concat([pd.read_csv(f) for f in shallow('syn_syn*.csv')], ignore_index=True).drop_duplicates('name'); I = I.merge(Y.drop(columns='text'), on='name', how='inner'); u = I.name.map(lambda s: int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF); I['val'] = (u < (.2 if SMOKE else .004)).astype(int)
    I.to_parquet(f'{DATA}/syn.parquet') if not SMOKE else I.to_pickle(f'{DATA}/syn.parquet'); json.dump(tars, open(f'{DATA}/tars.json', 'w')); note += [f'synthetic photos {len(I)}', str({k: int(I[k].sum()) for k in SYN})]
    json.dump(note, open(f'{OUT}/data.json', 'w'), indent=1); print('\n'.join(note), flush=True)


class Mixed(torch.utils.data.Dataset):
    """Rows below n are real photos, the others synthetic."""
    def __init__(s, size, train=True, syn_val=False):
        s.train, s.size = train, size; d = pd.read_csv(f'{DATA}/{"real" if train else "val"}.csv', low_memory=False); s.d = d; s.p = d.path.tolist(); s.y = d[T.HEADS].values.astype(np.int64); s.g = d[SIGNS].values.astype(np.float32); s.n = len(d)
        I = (pd.read_pickle if SMOKE else pd.read_parquet)(f'{DATA}/syn.parquet'); I = I[I.val == int(not train)]; s.a = I[['tar', 'at', 'size']].values.astype(np.int64); s.z = I[SYN].values.astype(np.float32); s.zg = I.dr_grade.values.astype(np.int64); s.tars = json.load(open(f'{DATA}/tars.json')); s.f = {}
        ill = s.z.sum(1) > 0; w = np.where(ill, (s.z / np.sqrt(s.z.sum(0).clip(1))).max(1), 1 / math.sqrt(max(1, (~ill).sum()))); s.w_syn = w / w.sum()      # rare diagnoses come more often than in the set
        w = T.sample_weights(d) * np.where((d.glaucoma.values == 1) & (s.g[:, 0] >= 0), 1.3, 1.) if train else np.ones(s.n); s.w_real = w / w.sum()

    def __len__(s): return s.n + len(s.a)

    def photo(s, i):
        if i < s.n: return T.load_image(os.path.join(DATA, s.p[i]), s.size)
        t, at, size = s.a[i - s.n]
        if t not in s.f: s.f[t] = os.open(s.tars[t], os.O_RDONLY)
        x = cv2.imdecode(np.frombuffer(os.pread(s.f[t], int(size), int(at)), np.uint8), cv2.IMREAD_COLOR); x = np.zeros((s.size, s.size, 3), np.uint8) if x is None else x
        return cv2.cvtColor(cv2.resize(x, (s.size, s.size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

    def __getitem__(s, i):
        x = s.photo(i); real = i < s.n
        if s.train:
            rng = np.random.default_rng((os.getpid() * 1_000_003 + i * 7919 + int(time.time() * 1e6)) % 2 ** 32); x = T.augment(x, rng); u = rng.random()
            if u < .2: x = T.adapter_sim(x, rng)
            elif u < .4 and real: x = T.reflect_sim(x, rng, 'a', (.4, 2.4), False)
        x = torch.from_numpy(np.ascontiguousarray(((x - T.MEAN) / T.STD).astype(np.float32).transpose(2, 0, 1)))
        if real: return x, torch.from_numpy(s.y[i].copy()), torch.from_numpy(s.g[i].copy()), torch.full((len(SYN),), -1.), -1
        return x, torch.full((4,), -1), torch.full((len(SIGNS),), -1.), torch.from_numpy(s.z[i - s.n].copy()), int(s.zg[i - s.n])


class Net(torch.nn.Module):
    """Our usual network with two more heads, which are left behind after stage 1."""
    def __init__(s, key, pretrained):
        super().__init__(); s.net = T.build_model(key, pretrained=pretrained); s.syn = torch.nn.Linear(384, len(SYN)); s.syn_grade = torch.nn.Linear(384, 5); s.signs = torch.nn.Linear(384, len(SIGNS)); s.backbone, s.neck, s.heads = None, None, None

    def forward(s, x):
        h = s.net.neck(s.net.backbone(x)); o = {k: (v(h) if k == 'dr_grade' else v(h).squeeze(1)) for k, v in s.net.heads.items()}; return dict(o, syn=s.syn(h), syn_grade=s.syn_grade(h), signs=s.signs(h))


def masked(z, y, smooth=.04, weight=None):
    m = (y >= 0).float(); l = F.binary_cross_entropy_with_logits(z.float(), y.clamp(min=0) * (1 - smooth) + smooth / 2, reduction='none', pos_weight=weight) * m
    return l.sum() / m.sum().clamp(min=1) if m.any() else z.sum() * 0


def train(key):
    cfg = T.MODELS[key]; f = f'{OUT}/models/{key}/last.pt'; os.makedirs(os.path.dirname(f), exist_ok=True); old = [p for p in [f] + shallow(f'models/{key}/last.pt') if os.path.exists(p)]; c = torch.load(old[0], map_location='cpu', weights_only=False) if old else None
    torch.manual_seed(2027); m = Net(key, pretrained=c is None and not SMOKE).to(DEV); G = T.param_groups(m.net, cfg['lr'], layer_decay=cfg.get('layer_decay')); extra = [p for h in (m.syn, m.syn_grade, m.signs) for p in h.parameters()]; G.append(dict(params=extra, lr=cfg['lr'] * 10, base_lr=cfg['lr'] * 10, weight_decay=.05))
    opt = torch.optim.AdamW(G, betas=(.9, .999)); sc = torch.amp.GradScaler('cuda', enabled=DEV == 'cuda'); ema = T.EMA(m, .5 if SMOKE else .9998); p0 = 0.; hist = []; seen = 0
    if c:
        m.load_state_dict(c['model']); opt.load_state_dict(c['opt']); sc.load_state_dict(c['scaler']); ema.shadow = {k: v.to(DEV) for k, v in c['ema'].items()}; p0, hist, seen = c['progress'], c['hist'], c['seen']; print(f'{key} goes on from {p0:.1%}, {seen} photos', flush=True); del c
    if p0 >= 1: return
    D_, V = Mixed(cfg['size']), Mixed(cfg['size'], False); t0 = time.time(); end = T0 + SESSION * 3600 - (0 if SMOKE else 900); now = lambda: min(1., p0 + (time.time() - t0) / 3600 / TOTAL); over = lambda: now() >= 1 or time.time() > end; saved = time.time(); bs, acc = cfg['bs'], cfg['accum']
    print(f'{key}: real {D_.n}, synthetic {len(D_.a)}, validation {V.n} + {len(V.a)} synthetic', flush=True)

    def keep():
        torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), scaler=sc.state_dict(), ema={k: v.cpu() for k, v in ema.shadow.items()}, progress=now(), hist=hist, seen=seen, cfg=cfg), f + '.part'); os.replace(f + '.part', f)
        sd = {k[4:]: v.half() if v.is_floating_point() else v for k, v in ema.shadow.items() if k.startswith('net.')}; torch.save({'model': {k: v.cpu() for k, v in sd.items()}, 'cfg': cfg, 'key': key, 'metrics': hist[-1] if hist else {}}, f'{OUT}/models/{key}/best.pt'); json.dump(hist, open(f'{OUT}/models/{key}/history.json', 'w'), indent=1)

    def look():
        live = {k: v.detach().clone() for k, v in m.state_dict().items()}; ema.copy_to(m); m.eval(); o = {k: [] for k in ('our', 'signs', 'syn')}
        with torch.no_grad():
            for x, *_ in torch.utils.data.DataLoader(V, 64, num_workers=NW):
                with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'): z = m(x.to(DEV))
                o['our'].append(torch.stack([z[t].float() for t in T.BINARY], 1).cpu()); o['signs'].append(z['signs'].float().cpu()); o['syn'].append(z['syn'].float().cpu())
        o = {k: torch.cat(v).numpy() for k, v in o.items()}; r = {}
        for j, t in enumerate(T.BINARY):
            a = [roc_auc_score(g[t], o['our'][g.index, j]) for _, g in V.d[V.d[t] >= 0].groupby('src') if g[t].nunique() == 2 and g[t].value_counts().min() >= (1 if SMOKE else 8)]; r[t] = float(np.mean(a)) if a else .5
        au = lambda y, z: float(np.mean([roc_auc_score(y[q, j], z[q, j]) for j in range(y.shape[1]) for q in [y[:, j] >= 0] if len(set(y[q, j])) == 2] or [.5]))
        r['signs'] = au(np.where(V.g >= 0, (V.g > .5).astype(float), -1), o['signs'][:V.n]); r['syn'] = au(V.z, o['syn'][V.n:]); m.load_state_dict(live); m.train(); return r

    pw = torch.tensor(((1 - D_.z.mean(0)) / D_.z.mean(0).clip(.01)) ** .5, dtype=torch.float32, device=DEV).clamp(1, 6); m.train(); block = len(hist); it = step = 0; run = None
    while not over():
        share = .3 + .4 * now(); rng = np.random.default_rng(9000 + block); k = int(BLOCK * share); ix = np.r_[rng.choice(D_.n, k, p=D_.w_real), D_.n + rng.choice(len(D_.a), BLOCK - k, p=D_.w_syn)]; rng.shuffle(ix)
        for x, y, g, z, zg in torch.utils.data.DataLoader(D_, bs, sampler=ix.tolist(), num_workers=NW, drop_last=True, pin_memory=DEV == 'cuda', persistent_workers=False):
            x, y, g, z, zg = (v.to(DEV, non_blocking=True) for v in (x, y, g, z, zg))
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'): o = m(x)
            a = T.multitask_loss(o, y, {'dr': 1., 'glaucoma': 1., 'cataract': 1.})[0]; b = masked(o['syn'], z, weight=pw); q = zg >= 0; b2 = F.cross_entropy(o['syn_grade'][q].float(), zg[q], label_smoothing=.05) if q.any() else o['syn_grade'].sum() * 0; s = masked(o['signs'], g, 0.)
            loss = a + 2 * b + .5 * b2 + s; sc.scale(loss / acc).backward(); v = np.array([float(q.detach()) for q in (a, b, b2, s)]); run = v if run is None else .99 * run + .01 * v; it += 1; seen += len(x)
            if it % acc == 0:
                t = now(); lr = min(1, (seen + 1) / (200 if SMOKE else 60000)) * (.02 + .98 * .5 * (1 + math.cos(math.pi * t)))
                for h in opt.param_groups: h['lr'] = h['base_lr'] * lr
                sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); sc.step(opt); sc.update(); opt.zero_grad(set_to_none=True); ema.update(m); step += 1
                if over(): break
            if it % 400 == 1: print(f'{key} {now():.1%} photos {seen} loss ours {run[0]:.3f} synthetic {run[1]:.3f}/{run[2]:.3f} signs {run[3]:.3f}, {(time.time() - t0) / it / bs * 1000:.1f} ms a photo', flush=True)
        block += 1; r = look(); hist.append(dict(block=block, progress=now(), photos=seen, hours=(time.time() - t0) / 3600, **r)); print('epoch', key, json.dumps({k: round(v, 4) for k, v in hist[-1].items()}), flush=True)
        if time.time() - saved > (0 if SMOKE else 2400) or over(): keep(); saved = time.time()
    keep(); print(f'{key} finished this session at {now():.1%}', flush=True)


if ROLE == 'train': train(sys.argv[2]); sys.exit(0)

prepare(); P, names = [], []
for g, k in enumerate(NETS):
    names.append(f'{OUT}/log_{k}.txt'); P.append(subprocess.Popen([sys.executable, SELF, 'train', k], env=dict(os.environ, VEYA_T0=str(T0), CUDA_VISIBLE_DEVICES=str(g), PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'), stdout=open(names[-1], 'w'), stderr=subprocess.STDOUT))
while any(p.poll() is None for p in P):
    time.sleep(3 if SMOKE else 300)
    for n in names: x = [y for y in open(n, errors='ignore').read()[-5000:].splitlines() if re.search(r'epoch|rror|photos|goes on', y)]; log(os.path.basename(n), x[-1][:230] if x else '')
for n in names: print('---', os.path.basename(n)); print('\n'.join(y[:300] for y in open(n, errors='ignore').read().splitlines()[-25:]), flush=True)
log('FINISHED 09', [p.returncode for p in P])
