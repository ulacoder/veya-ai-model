# VEYA 08u / 08v / 08x: the last training programme before Infomatrix Asia 2027. One file, the plan is chosen by VEYA_PLAN.
#
#  u  FINISH. convnext_u, vit_u: from the 08t high-resolution weights, low learning rate, the cosine runs to its end (08t was
#     stopped by the clock in epoch 7 of 8). effv2s_u: from effv2s_rf. rfdino_u: RETFound-DINOv2 224 (08c), which had never
#     seen the adapter simulation or the lens reflections.
#  v  NOISY STUDENTS. The four best networks look at the CLEAN photo and give soft answers for all three diseases, also where a
#     source has no label (most cameras have no glaucoma label). Two students learn these answers from the SAME photo with
#     strong lens reflections, blur and another camera's colours. So glare and camera change, the answer must not.
#  x  THE CHOICE. No training: puts the predictions of all runs together and chooses the final ensemble on validation.
#
#  New in training: part of the PATIENTS of Bangladesh (FD3611, smartphone) and Morocco (FDR26), retinopathy labels only
#  (their other labels hold one class, that would teach the camera, not the disease). 60% train, 10% val, 30% held out.
#  Never trained on: Paraguay, IDRiD, PAPILA, Brazil Glaucoma, Remidio, CSDI (cataract), and two new sets, BMRD and Rajbari
#  (Mendeley Data, CC BY 4.0). Near copies of our photos are dropped from the new sets.
#  Candidates are listed in advance. Ensemble, fusion weights and thresholds are chosen on our own validation photos (clean and
#  with reflections "A"). Outside sets are only reported. Reflections "B" are for the tests.
# Every step is protected, weights and predictions are written before anything is evaluated.
# Kaggle, GPU T4 x2, Internet ON, about 9 h. Inputs: 08a, 08a5, 08a6, 08b, 08c, 08f, 08i, 08j, veya-08l (08r), veya-08m (08q), 08s, 08t.
import os, sys, glob, json, time, math, re, shutil, subprocess, tarfile, traceback, zipfile, hashlib
SMOKE = os.environ.get('VEYA_SMOKE') == '1'; PLAN = os.environ.get('VEYA_PLAN', 'u')
ROLE = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ('train', 'eval', 'teach', 'student') else 'main'
if not SMOKE and ROLE == 'main':
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'timm', 'huggingface_hub'], check=False, timeout=900)
    if not os.path.exists('/tmp/vr'):
        subprocess.run(['git', 'clone', '--depth', '1', '-b', 'data-v4-08.12', 'https://github.com/ulacoder/veya-ai-model.git', '/tmp/vr'], check=True)
REPO = os.environ.get('VEYA_REPO', '/tmp/vr'); sys.path[:0] = [f'{REPO}/training/veya_v2', REPO]
import numpy as np, pandas as pd, cv2, torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
import train as T
cv2.setNumThreads(1)
INPUT, DATA = os.environ.get('VEYA_INPUT', '/kaggle/input'), os.environ.get('VEYA_DATA', '/tmp/veya_data')
WORK = os.environ.get('VEYA_WORK', '/kaggle/working'); OUT, R8 = f'{WORK}/veya_out', f'{WORK}/r08{PLAN}'
for d in (DATA, OUT, R8, f'{R8}/raw'):
    os.makedirs(d, exist_ok=True)
SELF = os.environ.get('VEYA_SELF') or os.path.abspath(__file__)
T0 = float(os.environ.get('VEYA_T0', time.time())); hours = lambda: (time.time() - T0) / 3600
log = lambda *a: print(f'[{hours():.2f} h]', *a, flush=True)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'; TASKS = T.BINARY; NW = 0 if SMOKE else 2
LAST_EVAL = 10.4                                              # hours: no new evaluation job starts after this
T.MODELS['convnext_u'] = dict(T.MODELS['convnext_hr'], epochs=4, lr=2e-5)
T.MODELS['vit_u'] = dict(T.MODELS['vit_hr'], epochs=4, lr=1e-5)
T.MODELS['effv2s_u'] = dict(T.MODELS['effv2s_rf'], epochs=3, lr=4e-5)
T.MODELS['rfdino_u'] = dict(T.MODELS['rfdino224'], epochs=4, lr=1e-5)
T.MODELS['convnext_v'] = dict(T.MODELS['convnext_hr'], epochs=9, lr=5e-5, drop_path=.3)
T.MODELS['vit_v'] = dict(T.MODELS['vit_hr'], size=448, epochs=9, lr=2e-5, drop_path=.2, kwargs=dict(img_size=448))
for k in ('convnext_w', 'convnext_z'): T.MODELS[k] = T.MODELS['convnext_u']
T.MODELS['vit_w'] = T.MODELS['vit_u']
if SMOKE:                                                     # tiny networks, a few steps: only checks that the code runs
    for k in list(T.MODELS):
        v = 'vit' in k or 'rfdino' in k; s = 112 if v else 128
        T.MODELS[k] = dict(timm='vit_tiny_patch16_224' if v else 'resnet10t', size=s, bs=8, accum=1, lr=1e-4, epochs=1, samples_per_epoch=16, **({'kwargs': dict(img_size=s)} if v else {}))
        if 'rfdino' in k: T.MODELS[k]['hf'] = ('x', 'y')
        if k in ('convnext_v', 'vit_v'): T.MODELS[k]['epochs'] = 2
sig = lambda x: 1 / (1 + np.exp(-np.clip(np.asarray(x, np.float64), -40, 40)))
lgt = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


def fit_backbone(m, sd):
    """RETFound may use another patch size than the timm default: rebuild the backbone the way load_retfound does."""
    pw = sd.get('backbone.patch_embed.proj.weight'); bb = m.backbone
    if pw is None or not hasattr(bb, 'patch_embed') or pw.shape == bb.patch_embed.proj.weight.shape:
        return m
    from timm.models.vision_transformer import VisionTransformer
    m.backbone = VisionTransformer(img_size=bb.patch_embed.img_size, patch_size=pw.shape[-1], embed_dim=bb.embed_dim, depth=len(bb.blocks), num_heads=bb.blocks[0].attn.num_heads, mlp_ratio=4.0, num_classes=0,
                                   init_values=1e-5 if any(k.endswith('ls1.gamma') for k in sd) else None, global_pool=bb.global_pool, drop_path_rate=getattr(m, '_drop_path', 0.0))
    return m


def load_net(key, f):
    c = torch.load(f, map_location='cpu', weights_only=False); sd = {k: v.float() if v.is_floating_point() else v for k, v in c['model'].items()}
    m = fit_backbone(T.build_model(key, pretrained=False), sd); m.load_state_dict(sd); return m.to(DEV).eval(), c['cfg']['size']


def macro(d, p, t):
    """Mean AUC over the sources: a network that only recognises the camera gains nothing here."""
    a = [roc_auc_score(g[t], p[g.index]) for _, g in d.groupby('src') if g[t].nunique() == 2 and g[t].value_counts().min() >= (2 if SMOKE else 8)]
    return float(np.mean(a)) if a else float(roc_auc_score(d[t], p[d.index])) if d[t].nunique() == 2 else .5


# ------------------------------------------------------------------------------------------------ worker: plain fine-tuning (plan u)
if ROLE == 'train':
    key, lim, init = sys.argv[2], float(sys.argv[3]), sys.argv[4]; os.environ['VEYA_INIT_FROM'] = init
    sd0 = torch.load(init, map_location='cpu', weights_only=False)['model']; build0 = T.build_model
    T.build_model = lambda k, pretrained=True: fit_backbone(build0(k, pretrained=False), sd0)      # weights come from init
    a = T.build_model(key).state_dict(); bad = [k for k in a if k not in sd0 or (a[k].shape != sd0[k].shape and 'pos_embed' not in k)]
    print('init check', key, 'keys that do not fit:', len(bad), bad[:5], flush=True); assert not bad; del a
    T.train_model(key, data_dir=DATA, drive_dir=OUT, workers=NW, ckpt_minutes=9999, max_hours=lim)
    sys.exit(0)


# ------------------------------------------------------------------------------------------------ looking at photos
def closeup(img, box, size):
    cx, cy, side = box; k = img.shape[0] / 512; z = size / (side * k)
    M = np.array([[z, 0, size / 2 - z * cx * k], [0, z, size / 2 - z * cy * k]], np.float64)
    return cv2.warpAffine(np.ascontiguousarray(img), M, (size, size), flags=cv2.INTER_LINEAR if z > 1 else cv2.INTER_AREA)


COND = {'clean': None, 'refl': {'V': (7, 'a', (.4, 2.2)), 'other': (5, 'b', (.8, 1.2))}}


class EvalDS(torch.utils.data.Dataset):
    """Whole photo, or the disc if boxes are used. Reflections: pattern A for the validation rows, B for every test row."""
    def __init__(s, d, size, cond, disc=False):
        s.p, s.part, s.size, s.c, s.b = d.path.tolist(), d.part.tolist(), size, COND[cond], d[['bx', 'by', 'bs']].values if disc else None

    def __len__(s): return len(s.p)

    def __getitem__(s, i):
        im = T.load_image(os.path.join(DATA, s.p[i]), s.size if s.b is None else 512).astype(np.float32)
        if s.c:
            seed, pat, gain = s.c['V' if s.part[i] == 'V' else 'other']; im = T.reflect_sim(im, np.random.default_rng(seed * 1_000_003 + i), pat, gain, False)
        if s.b is not None: im = closeup(im, s.b[i], s.size).astype(np.float32)
        return torch.from_numpy(((im - T.MEAN) / T.STD).astype(np.float32).transpose(2, 0, 1).copy())


def loop(m, d, size, cond, disc=False, bs=32, flip=True):
    """Logits: disease x 3, then the five retinopathy grades (or one column for a disc network)."""
    o = []; m.eval()
    with torch.no_grad():
        for x in torch.utils.data.DataLoader(EvalDS(d, size, cond, disc), bs, num_workers=NW, pin_memory=DEV == 'cuda'):
            x = x.to(DEV); r = 0; V = (x, x.flip(3)) if flip else (x,)
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'):
                for v in V:
                    y = m(v); r = r + (y.float().reshape(-1, 1) if disc else torch.cat([torch.stack([y[t].float().reshape(-1) for t in TASKS], 1), y['dr_grade'].float()], 1)) / len(V)
            o.append(r.cpu().numpy())
    return np.concatenate(o)


if ROLE in ('eval', 'teach'):
    d = pd.read_csv(f'{DATA}/{"evalset" if ROLE == "eval" else "teach"}.csv', low_memory=False)
    for a in sys.argv[2:]:
        key, f = a.split('=', 1)
        if hours() > LAST_EVAL: print('no time left for', key, flush=True); continue
        try:
            if key.startswith('disc_'):
                import timm
                c = torch.load(f, map_location='cpu', weights_only=False); size = c['size']; m = timm.create_model(c['timm'], pretrained=False, num_classes=1, drop_rate=.3, **(dict(img_size=size) if 'vit' in c['timm'] else {}))
                m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in c['model'].items()}); m = m.to(DEV).eval(); q = d[d.disc_rows == 1]
            else:
                m, size = load_net(key, f); q = d
            for cond in (COND if ROLE == 'eval' else ['clean']):
                t = time.time(); z = loop(m, q.reset_index(drop=True), size, cond, key.startswith('disc_'), flip=ROLE == 'eval', bs=32 if ROLE == 'eval' else 48)
                np.savez_compressed(f'{R8}/raw/{key}__{cond}.npz' if ROLE == 'eval' else f'{DATA}/teach_{key}.npz', row=q.index.values, z=z.astype(np.float32)); print(ROLE, key, cond, len(q), f'{time.time()-t:.0f} s', flush=True)
            del m; torch.cuda.empty_cache() if DEV == 'cuda' else None
        except Exception:
            print('EVAL FAILED error', key); traceback.print_exc()
    sys.exit(0)

# ------------------------------------------------------------------------------------------------ worker: noisy student (plan v)
if ROLE == 'student':
    key, lim, init = sys.argv[2], float(sys.argv[3]), sys.argv[4]; cfg = T.MODELS[key]; refl0 = T.reflect_sim; torch.manual_seed(2026)
    T.reflect_sim = lambda im, rng, which='a', gain=(.4, 3.2), deglare=None: refl0(im, rng, which, gain, deglare)      # brighter glare than before
    D_ = pd.read_csv(f'{DATA}/targets.csv', low_memory=False); E = pd.read_csv(f'{DATA}/evalset.csv', low_memory=False); V = E[E.part == 'V'].reset_index(drop=True)
    soft = D_[[f's_{t}' for t in TASKS] + [f's_g{i}' for i in range(5)]].values.astype(np.float32); hard = D_[T.HEADS].values.astype(np.int64)
    w = T.sample_weights(D_) * np.where((D_.glaucoma.values < 0) & (soft[:, 1] > .5), 2., 1.) * np.where((D_.cataract.values < 0) & (soft[:, 2] > .5), 1.5, 1.)

    class DS(T.FundusDS):
        def __getitem__(s, i): return super().__getitem__(i)[0], torch.from_numpy(soft[i].copy()), torch.from_numpy(hard[i].copy())

    m = T.build_model(key, pretrained=False); sd = {k: v.float() if v.is_floating_point() else v for k, v in torch.load(init, map_location='cpu', weights_only=False)['model'].items()}; pe = 'backbone.pos_embed'
    if pe in sd and sd[pe].shape != m.state_dict()[pe].shape:
        from timm.layers import resample_abs_pos_embed
        b = m.backbone; sd[pe] = resample_abs_pos_embed(sd[pe], new_size=list(b.patch_embed.grid_size), num_prefix_tokens=0 if getattr(b, 'no_embed_class', False) else b.num_prefix_tokens)
    m.load_state_dict(sd); m.to(DEV); opt = torch.optim.AdamW(T.param_groups(m, cfg['lr'], layer_decay=cfg.get('layer_decay')), betas=(.9, .999)); sc = torch.amp.GradScaler('cuda', enabled=DEV == 'cuda'); ema = T.EMA(m, .9995 if not SMOKE else .5)
    per, bs, acc = cfg['samples_per_epoch'], cfg['bs'], cfg['accum']; total = cfg['epochs'] * (per // (bs * acc)); step = 0; t0 = time.time(); best = -1.; hist = []; ds = DS(D_, DATA, cfg['size'], train=True); os.makedirs(f'{OUT}/models/{key}', exist_ok=True)
    print(f'student {key}: {len(D_)} photos, {total} steps, init {init}', flush=True); done = lambda: max(step / total, (time.time() - t0) / 3600 / lim)      # the cosine follows the clock too

    def camera_mix(x, s):
        """Swap colour and contrast statistics with another photo of the batch, never where a cataract is suspected (haze is the sign)."""
        j = torch.randperm(len(x), device=x.device); use = (torch.rand(len(x), device=x.device) < .5) & (s[:, 2] < .2) & (s[j, 2] < .2); l = torch.rand(len(x), 1, 1, 1, device=x.device) * .8
        mu, sd_ = x.mean((2, 3), keepdim=True), x.std((2, 3), keepdim=True) + 1e-3; y = (x - mu) / sd_ * (sd_ * (1 - l) + sd_[j] * l) + mu * (1 - l) + mu[j] * l
        return torch.where(use.view(-1, 1, 1, 1), y, x)

    def loss_fn(o, s, h):
        L = 0
        for i, t in enumerate(TASKS):
            y = h[:, i + 1]; k = (y >= 0).float(); q = torch.where(y >= 0, .5 * (y.clamp(min=0).float() * .95 + .025) + .5 * s[:, i], s[:, i]); L = L + (F.binary_cross_entropy_with_logits(o[t].float().reshape(-1), q, reduction='none') * (k + (1 - k) * .5)).mean()
        y = h[:, 0]; k = (y >= 0).float(); q = s[:, 3:8]; q = torch.where(y[:, None] >= 0, .5 * (F.one_hot(y.clamp(min=0), 5).float() * .95 + .01) + .5 * q, q)
        return L + (-(q * F.log_softmax(o['dr_grade'].float(), 1)).sum(1) * (k + (1 - k) * .3)).mean()

    ep = 0
    while done() < 1:
        dl = torch.utils.data.DataLoader(ds, bs, sampler=T.EpochSampler(w, per, ep, seed=77), num_workers=NW, pin_memory=DEV == 'cuda', drop_last=True); m.train(); r = 0.
        for it, (x, s, h) in enumerate(dl):
            x, s, h = x.to(DEV, non_blocking=True), s.to(DEV), h.to(DEV); x = camera_mix(x, s)
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'): o = m(x)
            l = loss_fn(o, s, h); sc.scale(l / acc).backward(); r = .99 * r + .01 * float(l)
            if (it + 1) % acc == 0:
                t = done(); f = min(1, (step + 1) / (.03 * total + 1)) * (.02 + .98 * .5 * (1 + math.cos(math.pi * min(1, t))))
                for g in opt.param_groups: g['lr'] = g['base_lr'] * f
                sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); sc.step(opt); sc.update(); opt.zero_grad(set_to_none=True); ema.update(m); step += 1
                if t >= 1: break
            if it % 400 == 0: print(f'{key} epoch {ep+1} {it}/{len(dl)} loss {r:.3f} done {done():.2f}', flush=True)
        live = {k: v.detach().clone() for k, v in m.state_dict().items()}; ema.copy_to(m); a = {}
        for c in COND:
            z = loop(m, V, cfg['size'], c, flip=False)
            for i, t in enumerate(TASKS): a[f'{t}_{c}'] = macro(V[(V[t] >= 0)], z[:, i], t)
        sco = float(np.mean(list(a.values()))); hist.append(dict(epoch=ep + 1, score=sco, loss=r, hours=(time.time() - t0) / 3600, **a)); print('epoch', key, json.dumps({k: round(v, 4) for k, v in hist[-1].items()}), flush=True); json.dump(hist, open(f'{OUT}/models/{key}/history.json', 'w'), indent=1)
        if sco > best: best = sco; torch.save({'model': m.state_dict(), 'cfg': cfg, 'key': key, 'metrics': hist[-1]}, f'{OUT}/models/{key}/best.pt')
        m.load_state_dict(live); ep += 1
    sys.exit(0)

# ------------------------------------------------------------------------------------------------ main
import data_prep as D
from sklearn.linear_model import LogisticRegression
R, MD, NOTE = {}, [f'# VEYA 08{PLAN}', ''], []; st = {}


def save():
    json.dump(R, open(f'{R8}/checks_08{PLAN}.json', 'w'), indent=1, default=float); open(f'{R8}/CHECKS_08{PLAN}.md', 'w').write('\n'.join(MD + [''] + [f'- {n}' for n in NOTE]))


def run(fn):
    try:
        fn(); log('done', fn.__name__); return True
    except Exception:
        log('FAILED', fn.__name__); traceback.print_exc(); NOTE.append(f'{fn.__name__} failed: {traceback.format_exc()[-600:]}'); return False
    finally:
        save()


NB = [d for d in glob.glob(f'{INPUT}/notebooks/*/*') + glob.glob(f'{INPUT}/veya-*') if os.path.isdir(d)]
shallow = lambda pat: [f for d in NB for dep in ('', '*/', '*/preds/', '*/*/', '*/*/*/') for f in glob.glob(f'{d}/{dep}{pat}')]
def ck(k):
    f = shallow(f'models/{k}/best.pt'); return f[0] if f else ''


bucket = lambda s: int(hashlib.md5(f'08u-{s}'.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def inputs():
    log('inputs', [os.path.basename(d) for d in NB]); need = ['convnext_hr', 'vit_hr', 'effv2s_rf', 'rfdino224']; miss = [k for k in need if not ck(k)]; log('missing weights:', miss)
    assert not [k for k in need[:3] if k in miss], miss
    for p in sorted(set(shallow('img_*.tar'))):
        with tarfile.open(p) as tar: tar.extractall(DATA)
        log('extracted', os.path.basename(p))
    L = pd.read_csv(shallow('labels_v6.csv')[0], low_memory=False); L['image_id'] = L.image_id.astype(str)
    ok = np.array([os.path.exists(os.path.join(DATA, p)) for p in L.path]); log('labels_v6', len(L), 'missing images', int((~ok).sum())); assert (~ok).sum() < 50
    N = pd.read_csv(shallow('labels_v7new.csv')[0], low_memory=False); N['image_id'] = N.image_id.astype(str)
    for h in T.HEADS: N[h] = N[h].fillna(-1).astype(int) if h in N else -1
    f = N.dataset == 'fd3611'; g = N.dr_grade; N['pat'] = np.where(f, N.image_id.str.extract(r'(\d+)_(?:le?f?t|right)')[0].fillna(N.image_id), N.patient.astype(str))
    u = np.array([bucket(f'{a}|{b}') for a, b in zip(N.dataset, N.pat)]); N['use'] = np.where(N.dataset == 'pydr', 'held', np.where(u < .6, 'train', np.where(u < .7, 'val', 'held')))
    N['q'] = np.select([f & (N.cls == 'dr'), f & (N.cls == 'normal'), ~f & (g >= 2), ~f & (g >= 0)], [1, 0, 1, 0], -1)
    A = N[(N.use != 'held') & (~f | N.cls.isin(['dr', 'normal']))].copy(); fa = A.dataset == 'fd3611'
    A['dr'] = np.where(fa, (A.cls == 'dr').astype(int), (A.dr_grade >= 1).astype(int)); A.loc[fa, 'dr_grade'] = -1; A['glaucoma'] = A['cataract'] = -1; A['split'] = A.use; A['version'] = 'u'; A['subset'] = A.dataset
    miss = [p for p in N.path if not os.path.exists(os.path.join(DATA, p))]; assert len(miss) < 50, miss[:5]
    X = pd.concat([L[ok], A.reindex(columns=L.columns)], ignore_index=True); X.to_csv(f'{DATA}/labels.csv', index=False); N.to_csv(f'{R8}/clinics.csv', index=False)
    st.update(L=L, N=N, X=X); t = A.groupby(['dataset', 'split', 'dr']).size().to_dict(); log('new in training', t)
    MD.extend([f'Training photos: {int((X.split == "train").sum())}, new: ' + ', '.join(f'{a} {b} DR={c}: {n}' for (a, b, c), n in t.items()), 'Held out from the same clinics (other patients): ' + ', '.join(f'{a} {n}' for a, n in N[N.use == 'held'].groupby('dataset').size().items()), ''])


MEND = {'bmrd': 'https://data.mendeley.com/public-files/datasets/959whsbc6v/files/98b1b1bd-ccb2-4be5-98f1-5429280381fa/file_downloaded',
        'rajbari': 'https://data.mendeley.com/public-files/datasets/z227d626vm/files/9c96f4d4-6041-47e5-9d13-a230dbe9847f/file_downloaded'}


def cls_of(parts):
    """Disease from the folder names, the deepest folder first."""
    for p in reversed(parts):
        s = re.sub(r'[_\-.]+', ' ', p.lower()); no = bool(re.search(r'\b(no|non|normal|healthy|without)\b', re.sub(r'non prolif', 'nonprolif', s)))
        for rx, c in ((r'glauc', 'glaucoma'), (r'\bamd\b|armd|macular', 'amd'), (r'diabet|retinopath|\bn?pdr\b|\bdr\b|prolif', 'dr')):
            if re.search(rx, s): return f'no {c}' if no else c
        if no: return 'normal'
    return None


def new_external():
    import requests
    parts = []
    for key, url in MEND.items():
        try:
            root = f'/tmp/dl/{key}' if not SMOKE else f'{INPUT}/{key}'
            if not SMOKE:
                os.makedirs(root, exist_ok=True); f = f'{root}/a.zip'
                for k in range(4):
                    try:
                        with requests.get(url, stream=True, timeout=90, headers={'User-Agent': 'Mozilla/5.0'}) as r:
                            r.raise_for_status()
                            with open(f, 'wb') as o:
                                for b in r.iter_content(1 << 22): o.write(b)
                        with zipfile.ZipFile(f) as z: z.extractall(root)
                        os.remove(f); break
                    except Exception as e: log(key, 'attempt', k, repr(e)[:300]); time.sleep(20)
            for z in glob.glob(f'{root}/**/*.zip', recursive=True):
                with zipfile.ZipFile(z) as q: q.extractall(z[:-4])
                os.remove(z)
            im = sorted(D.list_images(root)); rel = [os.path.relpath(p, root) for p in im]; tree = pd.Series([os.path.dirname(x) for x in rel]).value_counts(); print(key, len(im), 'photos\n', tree.to_string()[:4000], flush=True); open(f'{R8}/tree_{key}.txt', 'w').write(tree.to_string())
            rec = []
            for p, x in zip(im, rel):
                c = cls_of(x.split('/')[:-1])
                if c is None or re.search(r'augment|\baug\b|\baug_', x, re.I): continue
                r = D._rec(p, key, x.replace(' ', '_').replace('/', '__').rsplit('.', 1)[0], x, dr=int(c == 'dr'), glaucoma=int(c == 'glaucoma')); r['cls'] = c; r['folder'] = os.path.dirname(x); rec.append(r)
            assert rec, f'{key}: no class found in the folder names'
            d, th = D.process_images(rec, DATA); parts.append((d, th)); log(key, d.cls.value_counts().to_dict())
        except Exception as e:
            NOTE.append(f'{key} left out: {e!r}'[:400]); traceback.print_exc()
    if not parts: st['M'] = pd.DataFrame(); return
    M, th = pd.concat([a for a, _ in parts], ignore_index=True), np.concatenate([b for _, b in parts]); drop = np.zeros(len(M), bool)
    try:
        L, N = st['L'], st['N']; t6, t7 = np.load(shallow('thumbs_v6.npy')[0]), np.load(shallow('thumbs_v7new.npy')[0]); assert len(t6) == len(L) and len(t7) == len(N), (len(t6), len(L), len(t7), len(N)); n = len(L) + len(N)
        ph = np.concatenate([L.phash.values, N.phash.values, M.phash.values]).astype(np.int64).view(np.uint64)
        for a, b in D.find_duplicates(ph, np.concatenate([t6, t7, th]).astype(np.float16)):
            if max(a, b) >= n: drop[max(a, b) - n] = True
        NOTE.append(f'new outside sets, near copies dropped: {M[drop].groupby("dataset").size().to_dict()}')
    except Exception as e:
        NOTE.append(f'copy check of the new sets failed: {e!r}'[:300]); traceback.print_exc()
    st['M'] = M[~drop].reset_index(drop=True); st['M'].to_csv(f'{R8}/new_external.csv', index=False); MD.append('New outside sets: ' + '; '.join(f'{k}: {g.cls.value_counts().to_dict()}' for k, g in st['M'].groupby('dataset')) + '\n')


def csdi():
    if SMOKE: root = f'{INPUT}/csdi'
    else:
        from huggingface_hub import snapshot_download
        root = snapshot_download('RainyNight/CSDI', repo_type='dataset', local_dir='/tmp/csdi')
    a = pd.read_csv(glob.glob(f'{root}/**/CSDI_annotations.csv', recursive=True)[0]); im = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(f'{root}/**/*', recursive=True) if p.lower().endswith(('.png', '.jpg', '.jpeg'))}; r = []
    for i, s in zip(a['id'].astype(str), a['score']):
        p = im.get(os.path.splitext(i)[0]); x = D.crop_fundus(cv2.imread(p), 512) if p else None
        if x is None: continue
        q = f'img/csdi/{os.path.splitext(i)[0]}.jpg'; os.makedirs(f'{DATA}/img/csdi', exist_ok=True); cv2.imwrite(f'{DATA}/{q}', x, [cv2.IMWRITE_JPEG_QUALITY, 95]); r.append(dict(image_id=f'csdi/{i}', path=q, dataset='csdi', severity=float(s)))
    st['C'] = pd.DataFrame(r); log('CSDI', len(r))


def _boxes(paths):
    import onnxruntime as ort, disc as DM
    o = ort.SessionOptions(); o.intra_op_num_threads = 1; s = ort.InferenceSession(f'{REPO}/model_bundle/ensemble/disc_seg.onnx', o, providers=['CPUExecutionProvider']); n = s.get_inputs()[0].name; r = []
    for p in paths:
        x = cv2.resize(T.load_image(os.path.join(DATA, p), 512), (384, 384), interpolation=cv2.INTER_AREA).astype(np.float32); x = ((x - T.MEAN) / T.STD).transpose(2, 0, 1)[None].astype(np.float32); r.append(DM.disc_box(sig(s.run(None, {n: x})[0])[0, 0], 512))
    return r


def boxes(paths):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    if not SMOKE: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'onnxruntime'], check=False)
    ch = [paths[k:k + 200] for k in range(0, len(paths), 200)]
    with ProcessPoolExecutor(os.cpu_count() or 4, mp_context=mp.get_context('fork')) as ex: return np.array([x for y in ex.map(_boxes, ch) for x in y], float)


def evalset():
    X, N = st['X'], st['N']; src = lambda d: np.where(d.dataset.isin(['smdg', 'chaksu']), d.subset.astype(str), d.dataset.astype(str)); v = X[X.split == 'val'].copy(); v['src'] = src(v); keep = set()
    for t in TASKS:
        for _, g in v[(v[t] >= 0) & (v.src != 'smdg:G1020')].groupby(['src', t]): keep |= set(g.sample(min(len(g), 6 if SMOKE else 250), random_state=0).index)
    V = v.loc[sorted(keep)].assign(part='V'); S = pd.read_csv(shallow('subset.csv')[0], low_memory=False).assign(part='S'); S['src'] = src(S); H = N[(N.use == 'held') & (N.q >= 0)].assign(part='N'); H['src'] = H.dataset
    P = [V, S, H] + [d.assign(part=k, src=d.dataset) for k, d in (('M', st.get('M')), ('C', st.get('C'))) if d is not None and len(d)]
    E = pd.concat(P, ignore_index=True)
    for h in T.HEADS: E[h] = E[h].fillna(-1).astype(int)
    if 'pat' not in E: E['pat'] = np.nan
    E['pat'] = E.pat.astype(object).where(E.pat.notna(), E.patient if 'patient' in E else E.image_id); E['pat'] = E.pat.where(E.pat.notna(), E.image_id).astype(str); E['disc_rows'] = ((E.glaucoma >= 0) & (E.part != 'C')).astype(int); E[['bx', 'by', 'bs']] = 256.
    log('evaluation photos', E.groupby('part').size().to_dict(), 'disc', int(E.disc_rows.sum()))
    if PLAN == 'u':
        try:
            i = np.where(E.disc_rows == 1)[0]; b = boxes(E.path.values[i].tolist()); E.loc[i, ['bx', 'by', 'bs']] = b[:, :3]; NOTE.append(f'optic disc found on {b[:, 3].mean():.1%} of the photos')
        except Exception as e:
            NOTE.append(f'disc boxes failed: {e!r}'[:300]); E['disc_rows'] = 0; traceback.print_exc()
    E.to_csv(f'{DATA}/evalset.csv', index=False); E.to_csv(f'{R8}/evalset.csv', index=False); st['E'] = E


def watch(P, names):
    while any(p.poll() is None for p in P):
        time.sleep(3 if SMOKE else 300)
        for n in names:
            x = open(n, errors='ignore').read()[-6000:].replace('\r', '\n').splitlines(); log(os.path.basename(n), ' | '.join([y for y in x if re.search(r'epoch|rror|eval|teach|init', y)][-1:])[-260:])
    for n in names: print(f'--- {os.path.basename(n)} ---'); print('\n'.join([y[:400] for y in open(n, errors='ignore').read().replace('\r', '\n').splitlines() if not re.search(r'\d+%\|', y)][-40:]), flush=True)


def env(g): return dict(os.environ, VEYA_T0=str(T0), CUDA_VISIBLE_DEVICES=str(g), VEYA_ADAPTER_AUG='0.35', VEYA_REFLECT_AUG='0.5' if PLAN == 'u' else '0.6', VEYA_REFLECT_SUB='0.04', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')


def average(new, old, out):
    if os.path.exists(f'{OUT}/models/{new}/best.pt') and ck(old):
        a, b = torch.load(f'{OUT}/models/{new}/best.pt', map_location='cpu', weights_only=False), torch.load(ck(old), map_location='cpu', weights_only=False)
        if any(a['model'][n].shape != b['model'][n].shape for n in a['model']): return
        a['model'] = {n: ((v.float() + b['model'][n].float()) / 2 if v.is_floating_point() else v) for n, v in a['model'].items()}; os.makedirs(f'{OUT}/models/{out}', exist_ok=True); torch.save(a, f'{OUT}/models/{out}/best.pt')


def history(keys):
    for f in glob.glob(f'{OUT}/models/*/last.pt'): os.remove(f)
    for k in keys:
        f = f'{OUT}/models/{k}/history.json'; NOTE.append(f'{k}: ' + ('; '.join(f"epoch {e['epoch']} score {e['score']:.4f}" for e in json.load(open(f))) if os.path.exists(f) else 'not trained'))


def start(role, J, tag):
    P, names = [], []
    for g, jobs in enumerate(J):
        cmd = ' ; '.join(f'{sys.executable} {SELF} {role} {k} {h} "{ck(i)}"' for k, i, h in jobs if ck(i)); names.append(f'{R8}/log_{tag}{g}.txt'); P.append(subprocess.Popen(['bash', '-c', cmd], env=env(g), stdout=open(names[-1], 'w'), stderr=subprocess.STDOUT))
    watch(P, names)


def training_u():
    start('train', [[('convnext_u', 'convnext_hr', 4.0), ('effv2s_u', 'effv2s_rf', 2.6)], [('vit_u', 'vit_hr', 3.8), ('rfdino_u', 'rfdino224', 2.8)]], 'train')
    average('convnext_u', 'convnext_hr', 'convnext_w'); average('vit_u', 'vit_hr', 'vit_w'); history(('convnext_u', 'vit_u', 'effv2s_u', 'rfdino_u'))


def teacher():
    X, N = st['X'], st['N']; tr = X[X.split == 'train'].copy(); B = N[(N.use == 'train') & (N.dataset == 'fd3611') & ~N.cls.isin(['dr', 'normal'])].copy()      # other diseases of Bangladesh: no label at all, soft answers only
    for h in T.HEADS: B[h] = -1
    B['split'] = 'train'; tr = pd.concat([tr, B.reindex(columns=X.columns)], ignore_index=True); cap = 12 if SMOKE else 16000; keep = []
    for _, g in tr.groupby('dataset'):                        # every sick eye, and at most `cap` others of one source
        sick = (g.glaucoma == 1) | (g.cataract == 1) | (g.dr == 1); keep += g[sick].sample(min(int(sick.sum()), cap), random_state=0).index.tolist() + g[~sick].sample(min(int((~sick).sum()), cap), random_state=0).index.tolist()
    Q = tr.loc[sorted(keep)].assign(part='T').reset_index(drop=True); Q.to_csv(f'{DATA}/teach.csv', index=False); log('photos for the students', len(Q), Q.groupby('dataset').size().to_dict()); K = [k for k in ('convnext_hr', 'vit_hr', 'effv2s_rf', 'rfdino224') if ck(k)]
    names = [f'{R8}/log_teach{g}.txt' for g in (0, 1)]; watch([subprocess.Popen([sys.executable, SELF, 'teach'] + [f'{k}={ck(k)}' for k in K[g::2]], env=env(g), stdout=open(names[g], 'w'), stderr=subprocess.STDOUT) for g in (0, 1)], names)
    Z = {k: np.load(f'{DATA}/teach_{k}.npz')['z'] for k in K if os.path.exists(f'{DATA}/teach_{k}.npz')}; trio = [k for k in K[:3] if k in Z]; assert len(trio) >= 2, list(Z)
    for j, t in enumerate(TASKS): Q[f's_{t}'] = np.mean([sig(Z[k][:, j]) for k in (list(Z) if t == 'glaucoma' else trio)], 0)      # RETFound is the best single network for glaucoma abroad, not for retinopathy
    G = np.mean([np.exp(Z[k][:, 3:8] - Z[k][:, 3:8].max(1, keepdims=True)) / np.exp(Z[k][:, 3:8] - Z[k][:, 3:8].max(1, keepdims=True)).sum(1, keepdims=True) for k in trio], 0)
    for i in range(5): Q[f's_g{i}'] = G[:, i]
    Q.to_csv(f'{DATA}/targets.csv', index=False); n = {t: [int((Q[t] < 0).sum()), int(((Q[t] < 0) & (Q[f's_{t}'] > .5)).sum())] for t in TASKS}; R['soft'] = n; MD.extend([f'Students learn from {len(Q)} photos. Answers filled in where a source had no label (all / of them sick by the teachers): ' + ', '.join(f'{t} {a} / {b}' for t, (a, b) in n.items()), ''])
    agree = {t: float(roc_auc_score(Q[t][Q[t] >= 0], Q[f's_{t}'][Q[t] >= 0])) for t in TASKS if Q[t][Q[t] >= 0].nunique() == 2}; log('teachers against known labels (training photos)', agree)


def training_v():
    teacher(); left = max(.03 if SMOKE else 1., min(7.0, 9.1 - hours())); start('student', [[('convnext_v', 'convnext_hr', left)], [('vit_v', 'vit_hr', left)]], 'student'); average('convnext_v', 'convnext_hr', 'convnext_z'); history(('convnext_v', 'vit_v'))


def predictions():
    new = ('convnext_u', 'vit_u', 'effv2s_u', 'rfdino_u', 'convnext_w', 'vit_w') if PLAN == 'u' else ('convnext_v', 'vit_v', 'convnext_z')
    J = [f'{k}={OUT}/models/{k}/best.pt' for k in new if os.path.exists(f'{OUT}/models/{k}/best.pt')] + [f'{k}={ck(k)}' for k in ('convnext_hr', 'vit_hr', 'effv2s_rf')]
    if PLAN == 'u': J += [f'{k}={f[0]}' for k in ('disc_cnx', 'disc_dino') for f in [shallow(f'{k}.pt')] if f] + ([f'rfdino224={ck("rfdino224")}'] if ck('rfdino224') else [])
    names = [f'{R8}/log_eval{g}.txt' for g in (0, 1)]; watch([subprocess.Popen([sys.executable, SELF, 'eval'] + J[g::2], env=env(g), stdout=open(names[g], 'w'), stderr=subprocess.STDOUT) for g in (0, 1)], names)


BASE = 'trio 08t (before)'; T8, U3, W3, V3 = ['convnext_hr', 'vit_hr', 'effv2s_rf'], ['convnext_u', 'vit_u', 'effv2s_u'], ['convnext_w', 'vit_w', 'effv2s_u'], ['convnext_v', 'vit_v', 'effv2s_rf']
CAND = {BASE: T8, 'trio 08u': U3, 'trio 08u + RETFound': U3 + ['rfdino_u'], 'averaged weights': W3, 'averaged weights + RETFound': W3 + ['rfdino_u'], 'all seven': T8 + U3 + ['rfdino_u'],
        'students': V3, 'students, ConvNeXt averaged': ['convnext_z', 'vit_v', 'effv2s_rf'], 'students + trio 08t': V3 + T8[:2], 'students + 08u + RETFound': ['convnext_v', 'vit_v'] + U3 + ['rfdino_u']}
RU = {'dr': 'ретинопатия', 'glaucoma': 'глаукома', 'cataract': 'катаракта'}


def choose_threshold(d, p, t, sens=None):
    """One threshold for every source, each source counts the same. sens: the highest threshold that still finds this share."""
    G = [(p[g.index][g[t].values == 1], p[g.index][g[t].values == 0]) for _, g in d.groupby('src') if g[t].nunique() == 2] or [(p[d.index][d[t].values == 1], p[d.index][d[t].values == 0])]
    ts = np.unique(np.quantile(p[d.index], np.linspace(.002, .998, 499))); se = np.array([[(a >= x).mean() for a, _ in G] for x in ts]).mean(1); sp = np.array([[(b < x).mean() for _, b in G] for x in ts]).mean(1)
    if sens is None: return float(ts[np.argmax(se + sp)])
    ok = np.where(se >= sens)[0]; return float(ts[ok[-1]] if len(ok) else ts[0])


def boot(y, p0, p1, pat, n=100 if SMOKE else 800):
    u, inv = np.unique(np.asarray(pat).astype(str), return_inverse=True); o = np.argsort(inv, kind='stable'); s = np.searchsorted(inv[o], np.arange(len(u) + 1)); rng = np.random.default_rng(0); A = []
    for _ in range(n):
        i = np.concatenate([o[s[j]:s[j + 1]] for j in rng.integers(len(u), size=len(u))])
        if 0 < y[i].sum() < len(i): A.append((roc_auc_score(y[i], p0[i]), roc_auc_score(y[i], p1[i])))
    A = np.array(A); q = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    return [float(roc_auc_score(y, p0)), *q(A[:, 0])], [float(roc_auc_score(y, p1)), *q(A[:, 1])], [float(roc_auc_score(y, p1) - roc_auc_score(y, p0)), *q(A[:, 1] - A[:, 0])]


def few(y, p, k=50, reps=200):
    rng = np.random.default_rng(1); r = []; import brain as B
    for _ in range(reps):
        s = rng.permutation(len(y)); a, b = s[:k], s[k:]
        if 4 < y[a].sum() < k - 4 and 0 < y[b].sum() < len(b): f = p[b] >= B.best_threshold(y[a], p[a]); r.append((f[y[b] == 1].mean(), (~f[y[b] == 0]).mean()))
    return [float(x) for x in np.mean(r, 0)] if r else None


def gather():
    """Plan x: the evaluation photos of 08u, the predictions of every run placed on them by part and path."""
    fs = shallow('evalset.csv'); f = next((x for x in fs if '/r08u/' in x), fs[0]); E = pd.read_csv(f, low_memory=False); E['pat'] = E.pat.astype(str); k0 = (E.part + '|' + E.path); pos = pd.Series(np.arange(len(E)), index=k0); pos = pos[~pos.index.duplicated()]; Z = {}
    for g in fs:
        q = pd.read_csv(g, low_memory=False); i = pos.reindex(q.part + '|' + q.path).values
        for r in glob.glob(os.path.dirname(g) + '/raw/*.npz'):
            k, c = os.path.basename(r)[:-4].split('__')
            if (k, c) in Z: continue
            z = np.load(r); j = i[z['row']]; ok = ~np.isnan(j); a = np.full((len(E), z['z'].shape[1]), np.nan); a[j[ok].astype(int)] = z['z'][ok]; Z[k, c] = a
    st['E'], st['Z'] = E, Z; log('predictions', sorted({k for k, _ in Z}))


def results():
    E = st['E']; Z = st.get('Z') or {}
    for f in glob.glob(f'{R8}/raw/*.npz'):
        k, c = os.path.basename(f)[:-4].split('__'); q = np.load(f); a = np.full((len(E), q['z'].shape[1]), np.nan); a[q['row']] = q['z']; Z[k, c] = a
    have = {k for k, _ in Z if all((k, c) in Z for c in COND)}; bad = {k for k in have if not k.startswith('disc_') and np.isnan(Z[k, 'clean'][:, 0]).any()}; NOTE.extend([f'incomplete predictions, not used: {sorted(bad)}'] if bad else []); have -= bad
    C = {n: m for n, m in CAND.items() if set(m) <= have}; assert BASE in C, have
    disc = [k for k in sorted(have) if k.startswith('disc_')]; V = E.part == 'V'; P = {}; R['chosen'] = {}
    for n, m in C.items():
        for c in COND:
            for j, t in enumerate(TASKS): P[n, t, c] = sum(sig(Z[k, c][:, j]) for k in m) / len(m)
    if disc:                                                  # glaucoma: whole photo + optic disc, weights from validation
        d = E[V & (E.glaucoma >= 0) & (E.disc_rows == 1)]; w = 1 / d.groupby(['src', 'glaucoma']).path.transform('size').values ** .5; DZ = {c: sum(Z[k, c][:, 0] for k in disc) / len(disc) for c in COND}; fold = np.array([int(bucket(x) * 5) for x in d.pat])
        for n in list(C):
            f = lambda c: np.c_[lgt(P[n, 'glaucoma', c][d.index]), DZ[c][d.index]]; X = np.r_[f('clean'), f('refl')]; y = np.r_[d.glaucoma, d.glaucoma].astype(int); W = np.r_[w, w]; Fo = np.r_[fold, fold]; fit = lambda m: LogisticRegression(C=100).fit(X[m], y[m], sample_weight=W[m])
            l = fit(np.ones(len(y), bool)); a, b, i0 = max(l.coef_[0, 0], 0), max(l.coef_[0, 1], 0), l.intercept_[0]; R[f'fusion|{n}'] = [float(a), float(b), float(i0)]
            for c in COND: q = sig(lgt(P[n, 'glaucoma', c]) * a + np.nan_to_num(DZ[c]) * b + i0); P[n + ' + disc', 'glaucoma', c] = np.where(np.isnan(DZ[c]), P[n, 'glaucoma', c], q)
            oof = np.zeros(len(y))                            # honest score for the choice: every photo judged by weights fitted without it
            for k in range(5):
                m = Fo == k
                if m.any() and len(set(y[~m])) == 2: oof[m] = fit(~m).decision_function(X[m])
            for j, c in enumerate(COND): q = P[n + ' + disc', 'glaucoma', c].copy(); q[d.index] = sig(oof[j * len(d):(j + 1) * len(d)]); P[n + ' + disc', 'glaucoma', c + '_oof'] = q
    MD.extend(['## 1. The choice, on validation photos only', '', 'Mean AUC over the sources. Clean / with reflections A.', '', '| candidate | ' + ' | '.join(TASKS) + ' |', '|---|---|---|---|']); names = list(C) + [n + ' + disc' for n in C if disc]; sc = {}
    for n in names:
        cell = []
        for t in TASKS:
            if (n, t, 'clean') not in P: cell.append('-'); continue
            d = E[V & (E[t] >= 0) & (E.src != 'smdg:G1020')]; a = [macro(d, P.get((n, t, c + '_oof'), P[n, t, c]), t) for c in COND]; sc[n, t] = float(np.mean(a)); cell.append(f'{a[0]:.4f} / {a[1]:.4f}')
        MD.append(f'| {n} | ' + ' | '.join(cell) + ' |')
    best = {t: max((n for n in names if (n, t) in sc), key=lambda n: sc[n, t]) for t in TASKS}; thr = {}; thb = {}
    for t in TASKS:
        d = E[V & (E[t] >= 0) & (E.src != 'smdg:G1020')]; both = pd.concat([d, d.set_index(d.index + len(E))]); q = lambda n: np.r_[P[n, t, 'clean'], P[n, t, 'refl']]
        thr[t] = {'balanced': choose_threshold(both, q(best[t]), t), 'find95': choose_threshold(both, q(best[t]), t, .95)}; thb[t] = choose_threshold(both, q(BASE), t); lr = LogisticRegression(C=1e6).fit(lgt(q(best[t])[both.index])[:, None], both[t].values.astype(int)); wd = best[t].endswith('+ disc')
        R['chosen'][t] = dict(name=best[t], members=C[best[t].replace(' + disc', '')], disc=disc if wd else [], fusion=R.get('fusion|' + best[t].replace(' + disc', '')) if wd else None, thresholds=thr[t], platt=[float(lr.coef_[0, 0]), float(lr.intercept_[0])], val=sc[best[t], t], val_before=sc[BASE, t])
    json.dump(R['chosen'], open(f'{R8}/final_08{PLAN}.json', 'w'), indent=1); MD.extend(['', '**Chosen:** ' + '; '.join(f'{t}: {n}' for t, n in best.items()), ''])
    part, src, dsn = E.part.values, E.src.values, E.dataset.values; cl = E.cls.values if 'cls' in E else np.full(len(E), None); QN = E.q.values if 'q' in E else np.full(len(E), -1); Q = []
    for nm, m in [('Внутренний тест', (part == 'S') & (E.split.values == 'test')), ('Индия, IDRiD', (part == 'S') & (src == 'idrid')), ('Индия, Remidio (смартфон)', src == 'chaksu_test:Remidio'), ('Бразилия (смартфон)', (part == 'S') & (src == 'brg')), ('Испания, PAPILA', (part == 'S') & (src == 'smdg:PAPILA'))]:
        for t in TASKS: Q.append((nm, t, m & (E[t].values >= 0), E[t].values == 1))
    for k, nm in (('fd3611', 'Бангладеш FD3611, другие пациенты той же клиники'), ('fdr26', 'Марокко, другие пациенты той же клиники, ДР 2+'), ('pydr', 'Парагвай, ДР 2+ (клиника не в обучении)')): Q.append((nm, 'dr', (part == 'N') & (dsn == k) & (QN >= 0), QN == 1))
    for k, nm in (('bmrd', 'Бангладеш BMRD, 3 больницы'), ('rajbari', 'Бангладеш Rajbari')):
        m = (part == 'M') & (dsn == k); Q += [(f'{nm}: глаукома против других болезней', 'glaucoma', m, cl == 'glaucoma'), (f'{nm}: ДР против других болезней', 'dr', m, cl == 'dr')]
    MD.extend(['## 2. Tests', '', 'before = trio 08t. after = the chosen ensemble. Порог с нашей валидации. «Находит» = сколько из 100 больных, «отпускает» = сколько из 100 здоровых верно названы здоровыми.', '', '| тест | болезнь | снимков (больных) | условие | AUC до | AUC после | разница [95%] | до: находит / отпускает | после: находит / отпускает | порог «найти 95» | порог по 50 своим снимкам |', '|' + '---|' * 11])
    for nm, t, m, pos in Q:
        y = pos[m].astype(int)
        if min(y.sum(), len(y) - y.sum()) < (2 if SMOKE else 8): continue
        for c in COND:
            p0, p1 = P[BASE, t, c][m], P[best[t], t, c][m]; a, b, g = boot(y, p0, p1, E.pat.values[m]); f = lambda p, x: [float((p[y == 1] >= x).mean()), float((p[y == 0] < x).mean())]; s0, s1, s2, s3 = f(p0, thb[t]), f(p1, thr[t]['balanced']), f(p1, thr[t]['find95']), few(y, p1)
            h = lambda s: f'{100*s[0]:.0f} / {100*s[1]:.0f}' if s else '-'; R[f'test|{nm}|{t}|{c}'] = dict(n=len(y), sick=int(y.sum()), before=a, after=b, gain=g, at_before=s0, at_after=s1, at_find95=s2, at_50=s3, all={n: float(roc_auc_score(y, P[n, t, c][m])) for n in names if (n, t, c) in P})
            MD.append(f'| {nm} | {RU[t]} | {len(y)} ({y.sum()}) | {"чистые" if c == "clean" else "с бликами"} | {a[0]:.3f} | {b[0]:.3f} [{b[1]:.3f}-{b[2]:.3f}] | {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}] | {h(s0)} | {h(s1)} | {h(s2)} | {h(s3)} |')
    if (part == 'C').any():
        from scipy.stats import spearmanr
        i = np.where(part == 'C')[0]; s = E.severity.values[i].astype(float); MD.extend(['', '### CSDI (Китай), катаракта: тяжесть 0-10 оценил врач', '', '| ансамбль | условие | корреляция с тяжестью | AUC: тяжесть 5+ против ниже 3 | помечено при 5+ | помечено ниже 3 |', '|---|---|---|---|---|---|'])
        for n, x in ((BASE, thb['cataract']), (best['cataract'], thr['cataract']['balanced'])):
            for c in COND:
                p = P[n, 'cataract', c][i]; k = (s >= 5) | (s < 3); u = [float(spearmanr(p, s)[0]), float(roc_auc_score(s[k] >= 5, p[k])), float((p[s >= 5] >= x).mean()), float((p[s < 3] >= x).mean())]; R[f'csdi|{n}|{c}'] = u; MD.append(f'| {n} | {c} | {u[0]:.3f} | {u[1]:.3f} | {u[2]:.0%} | {u[3]:.0%} |')
    out = E[['part', 'src', 'image_id', 'path', 'pat'] + T.HEADS].copy()
    for t in TASKS:
        for c in COND: out[f'{t}_{c}_before'], out[f'{t}_{c}_final'] = P[BASE, t, c], P[best[t], t, c]
    out.to_csv(f'{R8}/predictions_08{PLAN}.csv', index=False)


if PLAN == 'x':
    if run(gather): run(results)
elif run(inputs):
    run(new_external); run(csdi); run(evalset)
    if 'E' in st: run(training_u if PLAN == 'u' else training_v); run(predictions); run(results)
MD += [''] + [f'- {n}' for n in NOTE]; NOTE = []; save(); print('\n'.join(MD), flush=True); log(f'ALL DONE 08{PLAN}')
