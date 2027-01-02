# VEYA 08u / 08v / 08w / 08x: the last training programme before Infomatrix Asia 2027. One file, the plan is chosen by VEYA_PLAN.
#
#  u  FINISH. convnext_u, vit_u: from the 08t high-resolution weights, low learning rate, the cosine runs to its end (08t was
#     stopped by the clock in epoch 7 of 8). effv2s_u: from effv2s_rf. rfdino_u: RETFound-DINOv2 224 (08c), which had never
#     seen the adapter simulation or the lens reflections.
#  v  NOISY STUDENTS. The four best networks look at the CLEAN photo and give soft answers for all three diseases, also where a
#     source has no label (most cameras have no glaucoma label). Two students learn these answers from the SAME photo with
#     strong lens reflections, blur and another camera's colours. So glare and camera change, the answer must not.
#  w  THE OPTIC DISC. A network draws the disc and the cup and measures the cup-to-disc ratio (a number a doctor can check).
#     Two larger networks look at the disc: one wide (with the nerve fibre layer around it), one tight. They learn from
#     doctors' labels and, on cameras without glaucoma labels, from the soft answers of the whole-photo networks.
#     Extra input: deathtrooper/multichannel-glaucoma-benchmark-dataset (SMDG, disc and cup masks; PAPILA masks only for the test).
#  y  LIGHT AND SWELLING. Two small networks learn the answers of the four best ones on 98 thousand photos, with glare and
#     camera change: `mini` for a cheap server, `phone` small enough to work offline. And one new sign: a swollen optic disc
#     (raised pressure in the skull). It is tested on clinics it never saw: train on all sources but one, test on that one.
#     Extra inputs: 08u, 08v; shashwatwork/identification-of-pseudopapilledema (Kim's Eye Hospital, OSF 2W5CE),
#     andrewmvd/retinal-disease-classification (RFMiD labels), abhinav099802/eye-disease-image-dataset, linchundan/fundusimage1000.
#  g  GLAUCOMA, REPAIRED. The disc networks of plan w once more, on the repaired table of real_v7.py: the sick EyePACS eyes are now
#     the original files, prepared like the healthy ones. And they also learn the ten signs that the graders of JustRAIGS marked
#     (thin rim, nerve fibre defect, haemorrhage ...), so the AI can say what it saw. Extra input: veya-08z-real-photos.
#  l  THE LONG TRAINING, stage 2. The two large networks of VEYA_09 (pre-trained on a million synthetic and all real photos) go on
#     with real photos only, at a higher resolution, with glare, and with the soft answers of the four best networks.
#     Extra inputs: veya-08z-real-photos, veya-09.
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
ROLE = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ('train', 'eval', 'teach', 'student', 'disc2', 'seg', 'swell') else 'main'
if not SMOKE and ROLE == 'main':
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'timm', 'huggingface_hub'], check=False, timeout=900)
    if not os.path.exists('/tmp/vr'):
        subprocess.run(['git', 'clone', '--depth', '1', '-b', 'data-v4-08.12', 'https://github.com/ulacoder/veya-ai-model.git', '/tmp/vr'], check=True)
REPO = os.environ.get('VEYA_REPO', '/tmp/vr'); sys.path[:0] = [f'{REPO}/training/veya_v2', REPO]
import numpy as np, pandas as pd, cv2, torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
import train as T
sys.path.insert(0, f'{REPO}/training/infomatrix_v3')
import real_v7 as RV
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
T.MODELS['convnext_b'] = dict(timm='convnext_base.fb_in22k_ft_in1k', size=320); T.MODELS['vit_b'] = dict(timm='vit_base_patch14_dinov2.lvd142m', size=308, kwargs=dict(img_size=308))      # stage 1, VEYA_09
T.MODELS['convnext_l'] = dict(timm='convnext_base.fb_in22k_ft_in1k', size=512, bs=6, accum=5, lr=5e-5, epochs=14, samples_per_epoch=36000, drop_path=.3)
T.MODELS['vit_l'] = dict(timm='vit_base_patch14_dinov2.lvd142m', size=448, bs=10, accum=3, lr=3e-5, epochs=14, samples_per_epoch=36000, drop_path=.2, layer_decay=.8, kwargs=dict(img_size=448))
T.MODELS['mini'] = dict(timm='convnextv2_nano.fcmae_ft_in22k_in1k_384', size=448, bs=16, accum=2, lr=1e-4, epochs=24, samples_per_epoch=48000, drop_path=.1)
T.MODELS['phone'] = dict(timm='convnextv2_pico.fcmae_ft_in1k', size=352, bs=32, accum=1, lr=1.5e-4, epochs=36, samples_per_epoch=48000, drop_path=.05)
if SMOKE:                                                     # tiny networks, a few steps: only checks that the code runs
    for k in list(T.MODELS):
        v = 'vit' in k or 'rfdino' in k; s = 112 if v else 128
        T.MODELS[k] = dict(timm='vit_tiny_patch16_224' if v else 'resnet10t', size=s, bs=8, accum=1, lr=1e-4, epochs=1, samples_per_epoch=16, **({'kwargs': dict(img_size=s)} if v else {}))
        if 'rfdino' in k: T.MODELS[k]['hf'] = ('x', 'y')
        if k in ('convnext_v', 'vit_v', 'convnext_l', 'vit_l', 'mini', 'phone'): T.MODELS[k]['epochs'] = 2
        if k in ('convnext_b', 'vit_b'): T.MODELS[k]['size'] = 96; T.MODELS[k].update({'kwargs': dict(img_size=96)} if v else {})
DISC2 = {'disc_wide': ('convnext_small.fb_in22k_ft_in1k_384', 384, 2.0, 8, 6e-5), 'disc_tight': ('vit_base_patch14_dinov2.lvd142m', 336, 1.1, 12, 2.5e-5)}      # timm name, pixels, side of the cut-out / 2.2 disc diameters, batch, learning rate
if SMOKE: DISC2 = {'disc_wide': ('resnet10t', 96, 2.0, 8, 1e-4), 'disc_tight': ('vit_tiny_patch16_224', 96, 1.1, 8, 1e-4)}
DISC2.update({'disc_wide_g': DISC2['disc_wide'], 'disc_tight_g': DISC2['disc_tight']})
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
def closeup(img, box, size, rng=None, mask=False):
    """Square cut-out around the disc; in training with rotation, zoom, shift and flips."""
    cx, cy, side = box; k = img.shape[0] / 512; z = size / (side * k); a = dx = dy = 0.; fx = 1
    if rng is not None: z *= rng.uniform(.78, 1.2); a = rng.uniform(-25, 25); dx, dy = rng.uniform(-.08, .08, 2) * side * k; fx = -1 if rng.random() < .5 else 1
    c, n = math.cos(math.radians(a)) * z, math.sin(math.radians(a)) * z; M = np.array([[c * fx, -n * fx, 0], [n, c, 0]], np.float64); M[:, 2] = size / 2 - M[:, :2] @ [cx * k + dx, cy * k + dy]
    return cv2.warpAffine(np.ascontiguousarray(img), M, (size, size), flags=cv2.INTER_NEAREST if mask else cv2.INTER_LINEAR if z > 1 else cv2.INTER_AREA)


def colour(x, rng):
    x = x.astype(np.float32) * rng.uniform(.7, 1.3) + rng.uniform(-20, 20); m = x.mean(); x = np.clip(((x - m) * rng.uniform(.75, 1.3) + m) * rng.uniform(.88, 1.12, 3), 0, 255)
    if rng.random() < .3: x = 255 * (x / 255) ** rng.uniform(.75, 1.3)
    if rng.random() < .3: x = cv2.GaussianBlur(x, (0, 0), rng.uniform(.6, 2.2))
    return np.clip(x + (rng.normal(0, rng.uniform(1, 7), x.shape) if rng.random() < .25 else 0), 0, 255)


def noisy(im, rng):
    u = rng.random(); return T.reflect_sim(im.astype(np.float32), rng, 'a', (.4, 2.8)) if u < .4 else T.adapter_sim(im, rng) if u < .6 else im


def norm(x): return torch.from_numpy(((x - T.MEAN) / T.STD).astype(np.float32).transpose(2, 0, 1).copy())


COND = {'clean': None, 'refl': {'V': (7, 'a', (.4, 2.2)), 'other': (5, 'b', (.8, 1.2))}}


class EvalDS(torch.utils.data.Dataset):
    """Whole photo, or the disc if boxes are used. Reflections: pattern A for the validation rows, B for every test row."""
    def __init__(s, d, size, cond, disc=False):                # disc = side of the cut-out relative to the stored box
        s.p, s.part, s.size, s.c, s.b = d.path.tolist(), d.part.tolist(), size, COND[cond], d[['bx', 'by', 'bs']].values * [1, 1, float(disc)] if disc else None

    def __len__(s): return len(s.p)

    def __getitem__(s, i):
        im = T.load_image(os.path.join(DATA, s.p[i]), s.size if s.b is None else 512).astype(np.float32)
        if s.c:
            seed, pat, gain = s.c['V' if s.part[i] == 'V' else 'other']; im = T.reflect_sim(im, np.random.default_rng(seed * 1_000_003 + i), pat, gain, False)
        if s.b is not None: im = closeup(im, s.b[i], s.size).astype(np.float32)
        return norm(im)


def loop(m, d, size, cond, disc=False, bs=32, flip=True):       # disc: False or the side of the cut-out
    """Logits: disease x 3, then the five retinopathy grades (or one column for a disc network)."""
    o = []; m.eval()
    with torch.no_grad():
        for x in torch.utils.data.DataLoader(EvalDS(d, size, cond, disc), bs, num_workers=NW, pin_memory=DEV == 'cuda'):
            x = x.to(DEV); r = 0; V = (x, x.flip(3)) if flip else (x,)
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'):
                for v in V:
                    y = m(v); r = r + (y.float().reshape(len(v), -1) if disc else torch.cat([torch.stack([y[t].float().reshape(-1) for t in TASKS], 1), y['dr_grade'].float()], 1)) / len(V)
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
                c = torch.load(f, map_location='cpu', weights_only=False); size = c['size']; disc = float(c.get('scale', 1)); m = timm.create_model(c['timm'], pretrained=False, num_classes=c.get('classes', 1), drop_rate=.3, **(dict(img_size=size) if 'vit' in c['timm'] else {}))
                m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in c['model'].items()}); m = m.to(DEV).eval(); q = d[d.disc_rows == 1]
            else:
                disc = False; m, size = load_net(key, f); q = d
            for cond in (COND if ROLE == 'eval' else ['clean']):
                t = time.time(); z = loop(m, q.reset_index(drop=True), size, cond, disc, flip=ROLE == 'eval', bs=32 if ROLE == 'eval' else 48)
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

    fresh = init == 'imagenet'; m = T.build_model(key, pretrained=fresh and not SMOKE); pe = 'backbone.pos_embed'
    sd = {k: v.float() if v.is_floating_point() else v for k, v in (m.state_dict() if fresh else torch.load(init, map_location='cpu', weights_only=False)['model']).items()}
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

# ------------------------------------------------------------------------------------------------ worker: the disc networks (plan w)
if ROLE == 'disc2':
    import timm
    key, lim = sys.argv[2], float(sys.argv[3]); name, size, scale, bs, lr = DISC2[key]; torch.manual_seed(2026); d = pd.read_csv(f'{DATA}/targets.csv', low_memory=False); E = pd.read_csv(f'{DATA}/evalset.csv', low_memory=False); V = E[(E.part == 'V') & (E.glaucoma >= 0) & (E.disc_rows == 1) & (E.src != 'smdg:G1020')].reset_index(drop=True)
    y, q, B_ = d.glaucoma.values, d.s_glaucoma.values.astype(np.float32), d[['bx', 'by', 'bs']].values * [1, 1, scale]; tgt = np.where(y >= 0, .7 * (y * .92 + .04) + .3 * q, q).astype(np.float32); P_ = d.path.tolist()
    SG = [f'g_{s}' for s in RV.SIGNS] if PLAN == 'g' else []; sg = d[SG].values.astype(np.float32); NC = 1 + len(SG)
    grp = np.where(y >= 0, d.src + '|' + y.astype(str), '?|' + (q > .5).astype(str)); g = pd.Series(grp); n = g.map(g.value_counts()).values; big = pd.Series(np.where(y >= 0, d.src, '?')); w = big.map(big.value_counts()).values ** .5 / n; w = np.where(y >= 0, w, w * 0); w = w / w.sum() * .75      # healthy and sick half and half inside every source
    u = y < 0; w = np.where(u, .25 * (1 / n) / max(1e-9, (1 / n)[u].sum() if u.any() else 1), w)                 # a quarter of the photos: cameras without glaucoma labels

    class DD(torch.utils.data.Dataset):
        def __len__(s): return len(P_)

        def __getitem__(s, i):
            rng = np.random.default_rng((os.getpid() * 1_000_003 + i * 7919 + int(time.time() * 1e6)) % 2 ** 32); im = noisy(T.load_image(os.path.join(DATA, P_[i]), 512), rng)
            return norm(colour(closeup(im, B_[i], size, rng), rng)), tgt[i], torch.from_numpy(sg[i].copy())

    kw = dict(img_size=size) if 'vit' in name else {}; m = timm.create_model(name, pretrained=not SMOKE, num_classes=NC, drop_rate=.3, drop_path_rate=.2, **kw).to(DEV); ema = T.EMA(m, .9995 if not SMOKE else .5); head = [p for k, p in m.named_parameters() if 'head' in k]; body = [p for k, p in m.named_parameters() if 'head' not in k]
    opt = torch.optim.AdamW([dict(params=body, lr=lr, base=lr), dict(params=head, lr=lr * 10, base=lr * 10)], weight_decay=.05); sc = torch.amp.GradScaler('cuda', enabled=DEV == 'cuda'); acc = 1 if SMOKE else 32 // bs or 1; per = 32 if SMOKE else 30000; total = (2 if SMOKE else 9) * per // (bs * acc); step = ep = 0; t0 = time.time(); best = -1; hist = []; done = lambda: max(step / total, (time.time() - t0) / 3600 / lim)
    print(f'disc network {key}: {len(d)} photos, labelled {int((y >= 0).sum())}, sources {int(d[y >= 0].src.nunique())}', flush=True)
    while done() < 1:
        smp = torch.utils.data.WeightedRandomSampler(torch.from_numpy(w), per, True, generator=torch.Generator().manual_seed(ep)); m.train(); r = 0.
        for it, (x, t, sg_) in enumerate(torch.utils.data.DataLoader(DD(), bs, sampler=smp, num_workers=NW, drop_last=True, pin_memory=DEV == 'cuda')):
            x, t, sg_ = x.to(DEV), t.to(DEV), sg_.to(DEV); j = torch.randperm(len(x), device=DEV); l = torch.rand(len(x), 1, 1, 1, device=DEV) * .8 * (torch.rand(len(x), 1, 1, 1, device=DEV) < .5); mu, sd = x.mean((2, 3), keepdim=True), x.std((2, 3), keepdim=True) + 1e-3; x = (x - mu) / sd * (sd * (1 - l) + sd[j] * l) + mu * (1 - l) + mu[j] * l
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'): o = m(x)
            o = o.float(); loss = F.binary_cross_entropy_with_logits(o[:, 0], t.float())
            if SG and (sg_ >= 0).any(): q_ = (sg_ >= 0).float(); loss = loss + .5 * (F.binary_cross_entropy_with_logits(o[:, 1:], sg_.clamp(min=0), reduction='none') * q_).sum() / q_.sum()
            sc.scale(loss / acc).backward(); r = .99 * r + .01 * float(loss)
            if (it + 1) % acc == 0:
                f = min(1, (step + 1) / (.04 * total + 1)) * (.02 + .98 * .5 * (1 + math.cos(math.pi * min(1, done()))))
                for gr in opt.param_groups: gr['lr'] = gr['base'] * f
                sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); sc.step(opt); sc.update(); opt.zero_grad(set_to_none=True); ema.update(m); step += 1
                if done() >= 1: break
        live = {k: v.detach().clone() for k, v in m.state_dict().items()}; ema.copy_to(m); a = {c: macro(V, loop(m, V, size, c, scale, flip=False)[:, 0], 'glaucoma') for c in COND}; sco = float(np.mean(list(a.values()))); hist.append(dict(epoch=ep + 1, score=sco, loss=r, hours=(time.time() - t0) / 3600, **a)); print('epoch', key, json.dumps({k: round(v, 4) for k, v in hist[-1].items()}), flush=True)
        os.makedirs(f'{OUT}/models/{key}', exist_ok=True); json.dump(hist, open(f'{OUT}/models/{key}/history.json', 'w'), indent=1)
        if sco > best: best = sco; torch.save({'model': m.state_dict(), 'size': size, 'timm': name, 'scale': scale, 'classes': NC, 'signs': RV.SIGNS if SG else [], 'val': sco}, f'{OUT}/models/{key}/best.pt')
        m.load_state_dict(live); ep += 1
    sys.exit(0)

# ------------------------------------------------------------------------------------------------ worker: swollen optic disc (plan y)
if ROLE == 'swell':
    import timm
    SIZE = 96 if SMOKE else 320; A = pd.read_csv(f'{DATA}/swell.csv'); E = pd.read_csv(f'{DATA}/evalset.csv', low_memory=False); ev = E[E.disc_rows == 1]

    class SD(torch.utils.data.Dataset):
        def __init__(s, d, train): s.d, s.t, s.b, s.p = d, train, d[['bx', 'by', 'bs']].values.astype(float), d.path.tolist()

        def __len__(s): return len(s.p)

        def __getitem__(s, i):
            rng = np.random.default_rng((os.getpid() * 1_000_003 + i * 7919 + int(time.time() * 1e6)) % 2 ** 32) if s.t else None; im = T.load_image(os.path.join(DATA, s.p[i]), 512)
            if not s.t: return norm(closeup(im, s.b[i], SIZE).astype(np.float32)), 0
            b = s.b[i].copy(); b[2] *= rng.uniform(.75, 1.35); x = closeup(noisy(im, rng), b, SIZE, rng)
            if rng.random() < .5: k = int(rng.uniform(96, SIZE)) if SIZE > 100 else 64; x = cv2.resize(cv2.resize(np.clip(x, 0, 255).astype(np.uint8), (k, k), interpolation=cv2.INTER_AREA), (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)      # one of the sources is small jpegs
            return norm(colour(x, rng)), int(s.d.y.values[i])

    def scores(m, d):
        o = []; m.eval()
        with torch.no_grad():
            for x, _ in torch.utils.data.DataLoader(SD(d, False), 32, num_workers=NW):
                x = x.to(DEV)
                with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'): o.append(((m(x).float().softmax(1) + m(x.flip(3)).float().softmax(1)) / 2).cpu().numpy())
        return np.concatenate(o)

    for fold in sys.argv[2:]:
        try:
            tr = A[(A.group != fold) & ((fold != 'all') | (A.val == 0))].reset_index(drop=True); te = A[(A.group == fold) | ((fold == 'all') & (A.val == 1))].reset_index(drop=True); torch.manual_seed(2026); t0 = time.time()
            m = timm.create_model('resnet10t' if SMOKE else 'convnext_tiny.fb_in22k_ft_in1k_384', pretrained=not SMOKE, num_classes=3, drop_rate=.3, drop_path_rate=.0 if SMOKE else .2).to(DEV); ema = T.EMA(m, .5 if SMOKE else .999); lr = 6e-5
            head = [p for k, p in m.named_parameters() if 'head' in k or 'fc' in k.split('.')[0]]; ids = {id(p) for p in head}; opt = torch.optim.AdamW([dict(params=[p for p in m.parameters() if id(p) not in ids], lr=lr, base=lr), dict(params=head, lr=lr * 10, base=lr * 10)], weight_decay=.05); sc = torch.amp.GradScaler('cuda', enabled=DEV == 'cuda')
            sick = tr.y.values > 0; g = tr.src + '|' + pd.Series(sick).astype(str); w = 1 / g.map(g.value_counts()).values ** .7; w = np.where(sick, w / w[sick].sum(), w / w[~sick].sum()); bs = 8 if SMOKE else 24; per = 32 if SMOKE else 7200; ep = 1 if SMOKE else 6; total = ep * (per // bs); step = 0
            for e in range(ep):
                smp = torch.utils.data.WeightedRandomSampler(torch.from_numpy(w), per, True, generator=torch.Generator().manual_seed(e)); m.train(); r = 0.
                for x, y in torch.utils.data.DataLoader(SD(tr, True), bs, sampler=smp, num_workers=NW, drop_last=True):
                    x, y = x.to(DEV), y.to(DEV)
                    with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'): z = m(x)
                    p = z.float().log_softmax(1); any_ = torch.logsumexp(p[:, 1:], 1); l = -torch.where(y == 3, any_, p.gather(1, y.clamp(max=2)[:, None])[:, 0]).mean() * .95 - .05 * p.mean()      # y 3: swollen, the cause is not given
                    f = min(1, (step + 1) / (.05 * total + 1)) * (.02 + .98 * .5 * (1 + math.cos(math.pi * step / total)))
                    for q in opt.param_groups: q['lr'] = q['base'] * f
                    sc.scale(l).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); sc.step(opt); sc.update(); opt.zero_grad(set_to_none=True); ema.update(m); step += 1; r = .98 * r + .02 * float(l)
                print('swell', fold, 'epoch', e + 1, f'loss {r:.3f}', f'{(time.time() - t0) / 60:.1f} min', flush=True)
            ema.copy_to(m); q = scores(m, te); te.assign(p_papilledema=q[:, 1], p_pseudo=q[:, 2], p_any=1 - q[:, 0]).to_csv(f'{R8}/swell_{fold}.csv', index=False)
            if fold == 'all':
                os.makedirs(f'{OUT}/models/swell', exist_ok=True); torch.save({'model': m.state_dict(), 'size': SIZE, 'timm': 'convnext_tiny.fb_in22k_ft_in1k_384'}, f'{OUT}/models/swell/best.pt')
                q = scores(m, ev.reset_index(drop=True)); ev[['image_id', 'src', 'part', 'glaucoma', 'path']].assign(p_any=1 - q[:, 0]).to_csv(f'{R8}/swell_evalset.csv', index=False)
            print('swell done', fold, len(tr), 'train', len(te), 'test', flush=True); del m; torch.cuda.empty_cache() if DEV == 'cuda' else None
        except Exception:
            print('SWELL FAILED error', fold); traceback.print_exc()
    sys.exit(0)

if ROLE == 'seg':
    import timm
    SZ, SC = (64, 1.4) if SMOKE else (320, 1.4); d = pd.read_csv(f'{DATA}/seg.csv'); tr, va, pa = (d[d.split == x].reset_index(drop=True) for x in ('train', 'val', 'papila')); torch.manual_seed(2026)

    class Seg(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.enc = timm.create_model('resnet10t' if SMOKE else 'efficientnet_b3', pretrained=not SMOKE and len(sys.argv) < 4, features_only=True, out_indices=(1, 2, 3, 4)); s.lat = torch.nn.ModuleList([torch.nn.Conv2d(c, 96, 1) for c in s.enc.feature_info.channels()]); s.head = torch.nn.Sequential(torch.nn.Conv2d(96, 96, 3, padding=1), torch.nn.BatchNorm2d(96), torch.nn.ReLU(True), torch.nn.Conv2d(96, 2, 1))

        def forward(s, x):
            f = s.enc(x); y = s.lat[3](f[3])
            for i in (2, 1, 0): y = F.interpolate(y, size=f[i].shape[-2:], mode='bilinear', align_corners=False) + s.lat[i](f[i])
            return F.interpolate(s.head(y), size=x.shape[-2:], mode='bilinear', align_corners=False)

    class SD(torch.utils.data.Dataset):
        def __init__(s, d, train): s.d, s.train = d, train
        def __len__(s): return len(s.d)

        def __getitem__(s, i):
            r = s.d.iloc[i]; im = T.load_image(os.path.join(DATA, r.path), 512); mk = cv2.imread(os.path.join(DATA, r['mask']), 0); b = (r.bx, r.by, r.bs * SC); rng = np.random.default_rng((os.getpid() * 1_000_003 + i * 7919 + int(time.time() * 1e6)) % 2 ** 32) if s.train else None
            if s.train: im = noisy(im, rng); st_ = rng.bit_generator.state; x = closeup(im, b, SZ, rng); rng.bit_generator.state = st_; k = closeup(mk, b, SZ, rng, True); x = colour(x, rng)
            else: x, k = closeup(im, b, SZ).astype(np.float32), closeup(mk, b, SZ, None, True)
            return norm(x), torch.from_numpy(np.stack([k >= 1, k >= 2]).astype(np.float32))

    def measure(p):
        """p: disc and cup probability -> vertical cup-to-disc ratio, area ratio, thinnest vertical rim / disc height (or nan)."""
        D_ = p[0] > .5; C = (p[1] > .5) & D_; ys = np.where(D_.any(1))[0]
        if len(ys) < 8: return [np.nan] * 3
        h = ys[-1] - ys[0] + 1; c = np.where(C.any(1))[0]; v = (c[-1] - c[0] + 1) / h if len(c) else 0.; return [v, C.sum() / D_.sum(), min(c[0] - ys[0], ys[-1] - c[-1]) / h if len(c) else .5]

    m = Seg().to(DEV); ep = 1 if SMOKE else 24; bs = 4 if SMOKE else 16; opt = torch.optim.AdamW(m.parameters(), 5e-4, weight_decay=1e-3); dl = torch.utils.data.DataLoader(SD(tr, True), bs, shuffle=True, num_workers=NW, drop_last=True); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-4, total_steps=ep * len(dl) + 1); sc = torch.amp.GradScaler('cuda', enabled=DEV == 'cuda'); best = 9

    def judge(d):
        m.eval(); A, B__ = [], []
        with torch.no_grad():
            for x, k in torch.utils.data.DataLoader(SD(d, False), bs, num_workers=NW): p = torch.sigmoid(m(x.to(DEV)).float()).cpu().numpy(); A += [measure(q) for q in p]; B__ += [measure(q) for q in k.numpy()]
        A, B__ = np.array(A, float), np.array(B__, float); ok = ~np.isnan(A[:, 0]) & ~np.isnan(B__[:, 0]); return dict(n=len(A), measured=float(ok.mean()), vcdr_error=float(np.abs(A[ok, 0] - B__[ok, 0]).mean()) if ok.any() else 9., corr=float(np.corrcoef(A[ok, 0], B__[ok, 0])[0, 1]) if ok.sum() > 3 else 0.)

    for e in range(ep):
        m.train()
        for x, k in dl:
            x, k = x.to(DEV), k.to(DEV)
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'): o = m(x)
            o = o.float(); p = torch.sigmoid(o); i = (p * k).sum((2, 3)); l = F.binary_cross_entropy_with_logits(o, k) + (1 - (2 * i + 1) / (p.sum((2, 3)) + k.sum((2, 3)) + 1)).mean(); opt.zero_grad(); sc.scale(l).backward(); sc.step(opt); sc.update(); sch.step()
        j = judge(va); print('epoch seg', e + 1, json.dumps(j), flush=True)
        if j['vcdr_error'] < best or e == 0: best = j['vcdr_error']; torch.save({'model': m.state_dict(), 'size': SZ, 'scale': SC}, f'{OUT}/disc_cup.pt'); jb = j
    m.load_state_dict(torch.load(f'{OUT}/disc_cup.pt', map_location=DEV)['model']); json.dump(dict(val=jb, papila=judge(pa) if len(pa) else None), open(f'{R8}/seg_quality.json', 'w'), indent=1)
    E = pd.read_csv(f'{DATA}/evalset.csv', low_memory=False); q = E[E.disc_rows == 1]
    for c in COND:
        A = []
        with torch.no_grad():
            for x in torch.utils.data.DataLoader(EvalDS(q.reset_index(drop=True), SZ, c, SC), 32, num_workers=NW): A += [measure(p) for p in torch.sigmoid(m(x.to(DEV)).float()).cpu().numpy()]
        A = np.array(A, float); np.savez_compressed(f'{R8}/raw/cdr__{c}.npz', row=q.index.values, z=np.c_[np.nan_to_num((A[:, 0] - .6) * 8, nan=0.), A].astype(np.float32)); print('eval cdr', c, flush=True)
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
    log('inputs', [os.path.basename(d) for d in NB]); need = ['convnext_v', 'vit_v', 'vit_u', 'rfdino_u'] + (['convnext_b', 'vit_b'] if PLAN == 'l' else []) if PLAN in 'ygl' else ['convnext_hr', 'vit_hr', 'effv2s_rf', 'rfdino224']; miss = [k for k in need if not ck(k)]; log('missing weights:', miss)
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
    if PLAN in 'gl':                                          # the evaluation photos stay those of 08u, only the training changes
        st['XE'] = X; X, note = RV.training_table(L[ok], N, pd.read_csv(shallow('labels_v7.csv')[0], low_memory=False), pd.read_csv(shallow('justraigs_signs.csv')[0], low_memory=False)); NOTE.extend(note); print('\n'.join(note), flush=True)
        here = np.array([os.path.exists(os.path.join(DATA, p)) for p in X.path]); assert (~here).mean() < .002, (~here).sum(); X = X[here].reset_index(drop=True)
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
    X, N = st.get('XE', st['X']), st['N']; src = lambda d: np.where(d.dataset.isin(['smdg', 'chaksu']), d.subset.astype(str), d.dataset.astype(str)); v = X[X.split == 'val'].copy(); v['src'] = src(v); keep = set()
    for t in TASKS:
        for _, g in v[(v[t] >= 0) & (v.src != 'smdg:G1020')].groupby(['src', t]): keep |= set(g.sample(min(len(g), 6 if SMOKE else 250), random_state=0).index)
    V = v.loc[sorted(keep)].assign(part='V'); S = pd.read_csv(shallow('subset.csv')[0], low_memory=False).assign(part='S'); S['src'] = src(S); H = N[(N.use == 'held') & (N.q >= 0)].assign(part='N'); H['src'] = H.dataset
    P = [V, S, H] + [d.assign(part=k, src=d.dataset) for k, d in (('M', st.get('M')), ('C', st.get('C'))) if d is not None and len(d)]
    if PLAN == 'g':                                           # JustRAIGS eyes that no network has seen, for the signs
        j = st['X']; j = j[(j.dataset == 'justraigs') & (j.split != 'train')]; a = j[(j.glaucoma == 1) & (j.ANRS >= 0)]; P.append(pd.concat([a, j[j.glaucoma == 0].sample(min(int((j.glaucoma == 0).sum()), max(20, 2 * len(a))), random_state=0)]).assign(part='J', src='justraigs'))
    E = pd.concat(P, ignore_index=True)
    for h in T.HEADS: E[h] = E[h].fillna(-1).astype(int)
    if 'pat' not in E: E['pat'] = np.nan
    E['pat'] = E.pat.astype(object).where(E.pat.notna(), E.patient if 'patient' in E else E.image_id); E['pat'] = E.pat.where(E.pat.notna(), E.image_id).astype(str); E['disc_rows'] = ((E.glaucoma >= 0) & (E.part != 'C')).astype(int); E[['bx', 'by', 'bs']] = 256.
    log('evaluation photos', E.groupby('part').size().to_dict(), 'disc', int(E.disc_rows.sum()))
    if PLAN in 'uwygl':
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


def teacher(K=('convnext_hr', 'vit_hr', 'effv2s_rf', 'rfdino224')):
    X, N = st['X'], st['N']; tr = X[X.split == 'train'].copy(); B = N[(N.use == 'train') & (N.dataset == 'fd3611') & ~N.cls.isin(['dr', 'normal'])].copy()      # other diseases of Bangladesh: no label at all, soft answers only
    for h in T.HEADS: B[h] = -1
    B['split'] = 'train'; tr = pd.concat([tr, B.reindex(columns=X.columns)], ignore_index=True); cap = 12 if SMOKE else 16000; keep = []
    for _, g in tr.groupby('dataset'):                        # every sick eye, and at most `cap` others of one source
        sick = (g.glaucoma == 1) | (g.cataract == 1) | (g.dr == 1); keep += g[sick].sample(min(int(sick.sum()), cap), random_state=0).index.tolist() + g[~sick].sample(min(int((~sick).sum()), cap), random_state=0).index.tolist()
    Q = tr.loc[sorted(keep)].assign(part='T').reset_index(drop=True); Q.to_csv(f'{DATA}/teach.csv', index=False); log('photos for the students', len(Q), Q.groupby('dataset').size().to_dict()); K = [k for k in K if ck(k)]
    names = [f'{R8}/log_teach{g}.txt' for g in (0, 1)]; watch([subprocess.Popen([sys.executable, SELF, 'teach'] + [f'{k}={ck(k)}' for k in K[g::2]], env=env(g), stdout=open(names[g], 'w'), stderr=subprocess.STDOUT) for g in (0, 1)], names)
    Z = {k: np.load(f'{DATA}/teach_{k}.npz')['z'] for k in K if os.path.exists(f'{DATA}/teach_{k}.npz')}; trio = [k for k in K[:3] if k in Z]; assert len(trio) >= 2, list(Z)
    for j, t in enumerate(TASKS): Q[f's_{t}'] = np.mean([sig(Z[k][:, j]) for k in (list(Z) if t == 'glaucoma' else trio)], 0)      # RETFound is the best single network for glaucoma abroad, not for retinopathy
    G = np.mean([np.exp(Z[k][:, 3:8] - Z[k][:, 3:8].max(1, keepdims=True)) / np.exp(Z[k][:, 3:8] - Z[k][:, 3:8].max(1, keepdims=True)).sum(1, keepdims=True) for k in trio], 0)
    for i in range(5): Q[f's_g{i}'] = G[:, i]
    Q.to_csv(f'{DATA}/targets.csv', index=False); n = {t: [int((Q[t] < 0).sum()), int(((Q[t] < 0) & (Q[f's_{t}'] > .5)).sum())] for t in TASKS}; R['soft'] = n; MD.extend([f'Students learn from {len(Q)} photos. Answers filled in where a source had no label (all / of them sick by the teachers): ' + ', '.join(f'{t} {a} / {b}' for t, (a, b) in n.items()), ''])
    agree = {t: float(roc_auc_score(Q[t][Q[t] >= 0], Q[f's_{t}'][Q[t] >= 0])) for t in TASKS if Q[t][Q[t] >= 0].nunique() == 2}; log('teachers against known labels (training photos)', agree)


def training_v():
    teacher(); left = max(.03 if SMOKE else 1., min(7.0, 9.1 - hours())); start('student', [[('convnext_v', 'convnext_hr', left)], [('vit_v', 'vit_hr', left)]], 'student'); average('convnext_v', 'convnext_hr', 'convnext_z'); history(('convnext_v', 'vit_v'))


def training_l():
    teacher(('convnext_v', 'vit_v', 'vit_u', 'rfdino_u')); Q = pd.read_csv(f'{DATA}/targets.csv', low_memory=False); k = (Q.dataset == 'justraigs') & (Q.glaucoma >= 0); Q.loc[k, 's_glaucoma'] = Q.glaucoma[k] * .95 + .025; Q.to_csv(f'{DATA}/targets.csv', index=False)      # the teachers learned the old EyePACS photos: about these eyes only the graders count
    left = max(.03 if SMOKE else 1., min(8.6, 9.8 - hours())); start('student', [[('convnext_l', 'convnext_b', left)], [('vit_l', 'vit_b', left)]], 'student'); history(('convnext_l', 'vit_l'))


def training_g():
    X = st['X']; tr = X[(X.split == 'train') & X.dataset.ne('fdr26')].copy(); g = tr[(tr.glaucoma >= 0) & (tr.src != 'smdg:G1020')]; k = g.groupby(['src', 'glaucoma']).size().unstack(fill_value=0).reindex(columns=[0, 1], fill_value=0); good = k[k.min(1) >= (2 if SMOKE else 25)].index; cap = 20 if SMOKE else 8000
    P = [h.sample(min(len(h), cap), random_state=0) for _, h in g[g.src.isin(good)].groupby(['src', 'glaucoma'])] + [h.sample(min(len(h), 10 if SMOKE else 2500), random_state=0) for _, h in tr[tr.glaucoma < 0].groupby('dataset')]; Q = pd.concat(P).assign(part='T').reset_index(drop=True); b = boxes(Q.path.tolist()); Q[['bx', 'by', 'bs']] = b[:, :3]; Q = Q[(Q.glaucoma >= 0) | (b[:, 3] == 1)].reset_index(drop=True); Q.to_csv(f'{DATA}/teach.csv', index=False)
    log('disc photos', len(Q), Q[Q.glaucoma >= 0].groupby(['src', 'glaucoma']).size().to_dict(), 'with signs', int((Q.ANRS > 0).sum())); K = [q for q in ('convnext_v', 'rfdino_u', 'vit_v') if ck(q)]; names = [f'{R8}/log_teach{i}.txt' for i in (0, 1)]; watch([subprocess.Popen([sys.executable, SELF, 'teach'] + [f'{q}={ck(q)}' for q in K[i::2]], env=env(i), stdout=open(names[i], 'w'), stderr=subprocess.STDOUT) for i in (0, 1)], names)
    Q['s_glaucoma'] = np.mean([sig(np.load(f'{DATA}/teach_{q}.npz')['z'][:, 1]) for q in K if os.path.exists(f'{DATA}/teach_{q}.npz')], 0); j = (Q.dataset == 'justraigs') & (Q.glaucoma >= 0); Q.loc[j, 's_glaucoma'] = Q.glaucoma[j].astype(float)
    for s_ in RV.SIGNS: Q[f'g_{s_}'] = Q[s_]
    Q.to_csv(f'{DATA}/targets.csv', index=False); left = max(.03 if SMOKE else 1., min(4.3, 7.0 - hours())); names = [f'{R8}/log_disc{i}.txt' for i in (0, 1)]
    watch([subprocess.Popen([sys.executable, SELF, 'disc2', q, str(left)], env=env(i), stdout=open(names[i], 'w'), stderr=subprocess.STDOUT) for i, q in enumerate(('disc_wide_g', 'disc_tight_g'))], names); history(('disc_wide_g', 'disc_tight_g'))


def signs_results():
    E = st['E']; J = E.part == 'J'; Z = [np.load(f) for f in glob.glob(f'{R8}/raw/disc_*_g__clean.npz')]; assert Z and J.any()
    p = np.full((len(E), 1 + len(RV.SIGNS)), np.nan); p[Z[0]['row']] = np.mean([sig(z['z']) for z in Z], 0); d, q = E[J], p[J.values]; R['signs'] = {}
    MD.extend(['## The ten signs of glaucoma, on JustRAIGS eyes that were not in training', '', f'{len(d)} eyes, {int((d.glaucoma == 1).sum())} with glaucoma. AUC of glaucoma itself: {roc_auc_score(d.glaucoma, q[:, 0]):.3f}', '', '| sign | eyes where most graders saw it | AUC among all | AUC among the sick |', '|---|---|---|---|'])
    for i, s_ in enumerate(RV.SIGNS):
        y = d[s_].values; k = y >= 0; t = (y > .5).astype(int); sick = k & (d.glaucoma.values == 1); a = [float(roc_auc_score(t[m], q[m, i + 1])) if len(set(t[m])) == 2 else float('nan') for m in (k, sick)]; R['signs'][s_] = [int(t[k].sum()), *a]; MD.append(f'| {s_} | {int(t[k].sum())} | {a[0]:.3f} | {a[1]:.3f} |')
    MD.append('')


def find(pat):
    f = sorted(glob.glob(f'{INPUT}/**/{pat}', recursive=True), key=len); return f[0] if f else ''


def swell_data():
    """Swollen discs: 0 no, 1 papilledema, 2 pseudopapilledema, 3 swollen without a cause given. Every source brings its own healthy eyes."""
    r = []; os.makedirs(f'{DATA}/swell', exist_ok=True); cap = 20 if SMOKE else 450

    def add(src, files, y, whole):
        for p in files:
            im = cv2.imread(p); im = None if im is None else D.crop_fundus(im, 512) if whole else cv2.resize(im, (512, 512), interpolation=cv2.INTER_CUBIC)
            if im is None: continue
            n = f'swell/{src}_{len(r)}.jpg'; cv2.imwrite(f'{DATA}/{n}', im, [cv2.IMWRITE_JPEG_QUALITY, 95]); r.append(dict(path=n, src=src, y=y, whole=int(whole), orig=os.path.basename(os.path.dirname(p)) + '/' + os.path.basename(p)))

    def pick(files, n): return [files[i] for i in np.random.default_rng(0).permutation(len(files))[:n]]
    dirs = [d for d in glob.glob(f'{INPUT}/**/', recursive=True)]; im = lambda d: sorted(f for f in glob.glob(f'{d}/*') if f.lower().endswith(('.png', '.jpg', '.jpeg')))
    for d in dirs:
        b, full = os.path.basename(d.rstrip('/')).lower(), d.lower()
        if 'papilledema' in full and im(d): add('kim', im(d), 2 if 'pseudo' in b else 1 if 'papil' in b else 0, False)
        elif 'eye-disease-image' in full and 'original' in full and im(d): add('edid', im(d) if 'edema' in b else pick(im(d), cap if 'healthy' in b else cap // 4), 3 if 'edema' in b else 0, True) if 'pterygium' not in b else None
        elif 'fundusimage1000' in full and im(d): add('jsiec', im(d) if 'swelling' in b else pick(im(d), 40 if '.normal' in b else 8), 3 if 'swelling' in b else 0, True)
    for part, n in (('train', 'RFMiD_Training_Labels.csv'), ('val', 'RFMiD_Validation_Labels.csv'), ('test', 'RFMiD_Testing_Labels.csv')):
        f = find(n)
        if not f: continue
        a = pd.read_csv(f); a = pd.concat([a[a.ODE == 1], a[(a.ODE == 0) & (a.Disease_Risk == 0)].sample(frac=1, random_state=0).head(cap // 2), a[(a.ODE == 0) & (a.Disease_Risk == 1)].sample(frac=1, random_state=0).head(cap // 2)])
        r += [dict(path=f'img/rfmid/{part}/{i}.jpg', src='rfmid', y=3 if o == 1 else 0, whole=1, orig=f'{part}/{i}') for i, o in zip(a.ID, a.ODE) if os.path.exists(f'{DATA}/img/rfmid/{part}/{i}.jpg')]
    d = pd.DataFrame(r); d[['bx', 'by', 'bs']] = [256., 256., 512.]; d['disc_found'] = 1; i = np.where(d.whole == 1)[0]
    if len(i): b = boxes(d.path.values[i].tolist()); d.loc[i, ['bx', 'by']] = b[:, :2]; d.loc[i, 'bs'] = b[:, 2] * 1.7; d.loc[i, 'disc_found'] = b[:, 3]
    d['group'] = d.src.replace({'jsiec': 'edid'}); d['val'] = [int(bucket(f'swell-{o}') < .15) for o in d.orig]; d.to_csv(f'{DATA}/swell.csv', index=False); d.to_csv(f'{R8}/swell_photos.csv', index=False)
    t = d.groupby(['src', 'y']).size().to_dict(); log('swollen discs', t, 'disc found', d[d.whole == 1].groupby(['src', 'y']).disc_found.mean().round(2).to_dict()); MD.append('Optic disc photos (source, 0 not swollen / 1 papilledema / 2 pseudo / 3 swollen): ' + str(t) + '\n')


def swell_results():
    from sklearn.metrics import roc_curve
    MD.extend(['## Swollen optic disc, tested on a source that was not in training', '', '| source left out | swollen | other | AUC | 95% | found at 95% specificity |', '|---|---|---|---|---|---|']); R['swell'] = {}; oof = []
    for f in ('kim', 'rfmid', 'edid', 'all'):
        p = f'{R8}/swell_{f}.csv'
        if not os.path.exists(p): NOTE.append(f'swell {f}: no result'); continue
        d = pd.read_csv(p); oof.append(d.assign(fold=f)) if f != 'all' else None
        for nm, g in ([(f, d)] if f != 'edid' else [('edid', d[d.src == 'edid']), ('jsiec', d[d.src == 'jsiec'])]):
            y = (g.y > 0).values.astype(int)
            if len(set(y)) < 2: continue
            a = roc_auc_score(y, g.p_any); fp, tp, _ = roc_curve(y, g.p_any); se = float(tp[fp <= .05].max()); rng = np.random.default_rng(0); B = [roc_auc_score(y[j], g.p_any.values[j]) for j in (rng.integers(0, len(y), len(y)) for _ in range(300)) if len(set(y[j])) == 2]
            R['swell'][nm] = dict(n1=int(y.sum()), n0=int((1 - y).sum()), auc=a, lo=float(np.percentile(B, 2.5)), hi=float(np.percentile(B, 97.5)), sens95=se); MD.append(f'| {nm if f != "all" else "15% of every source (not an outside test)"} | {y.sum()} | {(1 - y).sum()} | {a:.3f} | {np.percentile(B, 2.5):.3f}-{np.percentile(B, 97.5):.3f} | {se:.0%} |')
            if f == 'kim': k = g[g.y > 0]
    if oof and os.path.exists(f'{R8}/swell_evalset.csv'):
        o = pd.concat(oof); thr = float(np.quantile(o.p_any[o.y == 0], .95)); v = pd.read_csv(f'{R8}/swell_evalset.csv'); v = v[v.glaucoma == 0]; fa = (v.p_any > thr).groupby(v.src).agg(['mean', 'size']); fa = fa[fa['size'] >= 30]; R['swell_threshold'] = thr; R['swell_false_alarms'] = {k: [float(a), int(n)] for k, (a, n) in fa.iterrows()}
        MD.extend(['', f'Threshold {thr:.3f} (5% false alarms on left-out sources). False alarms on eyes without glaucoma elsewhere: ' + ', '.join(f'{k} {a:.1%} of {int(n)}' for k, (a, n) in fa.iterrows()), ''])


def training_y():
    if run(swell_data):
        names = [f'{R8}/log_swell{g}.txt' for g in (0, 1)]; watch([subprocess.Popen([sys.executable, SELF, 'swell'] + J, env=env(g), stdout=open(names[g], 'w'), stderr=subprocess.STDOUT) for g, J in enumerate((['all', 'kim'], ['rfmid', 'edid']))], names); run(swell_results)
    teacher(('convnext_v', 'vit_v', 'vit_u', 'rfdino_u')); left = max(.03 if SMOKE else 1., min(6.0, 9.3 - hours())); names = [f'{R8}/log_student{g}.txt' for g in (0, 1)]
    watch([subprocess.Popen([sys.executable, SELF, 'student', k, str(left), 'imagenet'], env=env(g), stdout=open(names[g], 'w'), stderr=subprocess.STDOUT) for g, k in enumerate(('mini', 'phone'))], names); history(('mini', 'phone'))


def light_results():
    E = st['E']; S = [('IDRiD', 'dr', (E.part == 'S') & (E.src == 'idrid') & (E.dr >= 0), E.dr == 1), ('Paraguay', 'dr', (E.part == 'N') & (E.dataset == 'pydr') & (E.q >= 0), E.q == 1), ('Bangladesh', 'dr', (E.part == 'N') & (E.dataset == 'fd3611') & (E.q >= 0), E.q == 1),
         ('Remidio', 'glaucoma', (E.src == 'chaksu_test:Remidio') & (E.glaucoma >= 0), E.glaucoma == 1), ('Brazil', 'glaucoma', (E.part == 'S') & (E.src == 'brg') & (E.glaucoma >= 0), E.glaucoma == 1), ('PAPILA', 'glaucoma', (E.part == 'S') & (E.src == 'smdg:PAPILA') & (E.glaucoma >= 0), E.glaucoma == 1), ('own test', 'cataract', (E.part == 'S') & (E.split == 'test') & (E.cataract >= 0), E.cataract == 1)]
    MD.extend(['## Small networks on outside clinics, AUC clean (with reflections)', '', '| network | ' + ' | '.join(f'{n}, {t}' for n, t, *_ in S) + ' |', '|---' * (len(S) + 1) + '|']); R['light'] = {}
    for k in ('mini', 'phone'):
        Z = {c: f'{R8}/raw/{k}__{c}.npz' for c in COND}
        if not all(os.path.exists(f) for f in Z.values()): continue
        Z = {c: np.load(f) for c, f in Z.items()}; P = {c: np.full((len(E), 3), np.nan) for c in Z}
        for c in Z: P[c][Z[c]['row']] = Z[c]['z'][:, :3]
        a = {n: [float(roc_auc_score(y.values[m.values], P[c][m.values, TASKS.index(t)])) if y[m].nunique() == 2 else float('nan') for c in COND] for n, t, m, y in S}; R['light'][k] = a; MD.append(f'| {k} | ' + ' | '.join(f'{100 * u:.1f} ({100 * v:.1f})' for u, v in a.values()) + ' |')
    MD.append('')


def light_export():
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'onnx', 'onnxruntime', 'onnxscript'], check=False, timeout=900) if not SMOKE else None
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic, QuantType

    class Wrap(torch.nn.Module):
        def __init__(s, m): super().__init__(); s.m = m

        def forward(s, x): o = s.m(x); return torch.cat([torch.stack([torch.sigmoid(o[t].reshape(-1)) for t in TASKS], 1), torch.softmax(o['dr_grade'], 1)], 1)

    E = st['E']; q = E[E.part == 'S'].sample(min(len(E), 6 if SMOKE else 300), random_state=0, replace=SMOKE).reset_index(drop=True); R['export'] = {}
    for k in ('mini', 'phone'):
        f = f'{OUT}/models/{k}/best.pt'
        if not os.path.exists(f): continue
        m, size = load_net(k, f); w = Wrap(m.cpu().float()).eval(); g = f'{OUT}/veya_{k}_fp32.onnx'; torch.onnx.export(w, torch.zeros(1, 3, size, size), g, input_names=['image'], output_names=['dr_glaucoma_cataract_grades'], dynamic_axes={'image': {0: 'n'}, 'dr_glaucoma_cataract_grades': {0: 'n'}}, opset_version=17, dynamo=False)
        h = g.replace('fp32', 'int8'); quantize_dynamic(g, h, weight_type=QuantType.QInt8, op_types_to_quantize=['MatMul', 'Gemm']); ds = EvalDS(q, size, 'clean'); X = [ds[i].numpy()[None] for i in range(len(q))]; o = {}
        for n, p in (('fp32', g), ('int8', h)):
            so = ort.SessionOptions(); so.intra_op_num_threads = 1; s = ort.InferenceSession(p, so, providers=['CPUExecutionProvider']); t = time.time(); o[n] = np.concatenate([s.run(None, {'image': x})[0] for x in X]); R['export'][f'{k}_{n}'] = dict(mb=os.path.getsize(p) / 1e6, seconds_one_core=(time.time() - t) / len(X))
        d = float(np.abs(o['fp32'][:, :3] - o['int8'][:, :3]).max()); R['export'][f'{k}_largest_difference'] = d; MD.append(f'{k}: {size} px, ' + ', '.join(f'{n} {R["export"][f"{k}_{n}"]["mb"]:.0f} MB, {R["export"][f"{k}_{n}"]["seconds_one_core"]:.2f} s a photo on one core' for n in ('fp32', 'int8')) + f', largest difference in probability {d:.3f}\n')


def crop_pair(img, disc, cup):
    """The photo and its masks through exactly the same crop as the training photos (data_prep.crop_fundus)."""
    h, w = img.shape[:2]
    if max(h, w) > 1024: f = 1024 / max(h, w); h, w = int(h * f), int(w * f); img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    mk = np.zeros((h, w), np.uint8)
    for v, x in ((1, disc), (2, cup)): x = cv2.resize(x, (w, h), interpolation=cv2.INTER_NEAREST); mk[x > (x.max() / 2 if x.max() else 1)] = v
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); t = g > max(10, float(np.percentile(g, 5)) + 8); r, c = np.where(t.mean(1) > .02)[0], np.where(t.mean(0) > .02)[0]; y0, y1, x0, x1 = (0, h, 0, w) if len(r) < h * .2 or len(c) < w * .2 else (r[0], r[-1] + 1, c[0], c[-1] + 1)
    o = [];
    for x, fl in ((img, cv2.INTER_AREA), (mk, cv2.INTER_NEAREST)):
        x = x[y0:y1, x0:x1]; a, b = x.shape[:2]; n = max(a, b); q = np.zeros((n, n) + x.shape[2:], x.dtype); q[(n - a) // 2:(n - a) // 2 + a, (n - b) // 2:(n - b) // 2 + b] = x; o.append(cv2.resize(q, (512, 512), interpolation=fl))
    return o


def seg_data():
    f = [x for x in glob.glob(f'{INPUT}/**/metadata*.csv', recursive=True)]; f = ([x for x in f if 'standard' in os.path.basename(x).lower()] or f)[0]; root = os.path.dirname(f); M = pd.read_csv(f); log('SMDG', f, M.columns.tolist()[:12]); os.makedirs(f'{DATA}/seg', exist_ok=True); r = []
    ix = {k: {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(f'{root}/{k}/**/*.*', recursive=True)} for k in ('full-fundus', 'optic-disc', 'optic-cup')}; st_ = lambda v: os.path.splitext(os.path.basename(str(v)))[0]; log({k: len(v) for k, v in ix.items()})
    for i, a in M.iterrows():
        p = [ix[k].get(st_(a.get(c))) for k, c in (('full-fundus', 'fundus'), ('optic-disc', 'fundus_od_seg'), ('optic-cup', 'fundus_oc_seg'))]
        if None in p: continue
        im, dk, ck_ = cv2.imread(p[0]), cv2.imread(p[1], 0), cv2.imread(p[2], 0)
        if im is None or dk is None or ck_ is None or ck_.max() == 0: continue
        im, mk = crop_pair(im, dk, ck_); ys, xs = np.where(mk > 0)
        if len(ys) < 60: continue
        s_ = re.split(r'-\d|_\d', st_(p[0]))[0]; n = f'seg/{i}'; cv2.imwrite(f'{DATA}/{n}.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 95]); cv2.imwrite(f'{DATA}/{n}.png', mk); r.append(dict(path=n + '.jpg', mask=n + '.png', src=s_, bx=(xs.min() + xs.max()) / 2, by=(ys.min() + ys.max()) / 2, bs=2.2 * max(np.ptp(xs), np.ptp(ys)), split='papila' if 'PAPILA' in s_.upper() else 'out' if 'RIM' in s_.upper() else 'val' if bucket(st_(p[0])) < .12 else 'train'))
    d = pd.DataFrame(r); d.to_csv(f'{DATA}/seg.csv', index=False); log('disc and cup masks', d.groupby(['split', 'src']).size().to_dict()); MD.append('Disc and cup masks: ' + str(d.groupby('split').size().to_dict()) + '\n')


def training_w():
    has_seg = run(seg_data); X = st['X']; tr = X[(X.split == 'train') & X.dataset.ne('fdr26')].copy(); tr['src'] = np.where(tr.dataset.isin(['smdg', 'chaksu']), tr.subset.astype(str), tr.dataset.astype(str)); g = tr[(tr.glaucoma >= 0) & (tr.src != 'smdg:G1020')]; k = g.groupby(['src', 'glaucoma']).size().unstack(fill_value=0).reindex(columns=[0, 1], fill_value=0); good = k[k.min(1) >= (5 if SMOKE else 25)].index; cap = 20 if SMOKE else 8000
    P = [h.sample(min(len(h), cap), random_state=0) for _, h in g[g.src.isin(good)].groupby(['src', 'glaucoma'])] + [h.sample(min(len(h), 10 if SMOKE else 2500), random_state=0) for _, h in tr[tr.glaucoma < 0].groupby('dataset')]; Q = pd.concat(P).assign(part='T').reset_index(drop=True); b = boxes(Q.path.tolist()); Q[['bx', 'by', 'bs']] = b[:, :3]; Q = Q[(Q.glaucoma >= 0) | (b[:, 3] == 1)].reset_index(drop=True); Q.to_csv(f'{DATA}/teach.csv', index=False); log('disc photos', len(Q), 'without a label', int((Q.glaucoma < 0).sum()))
    K = [q for q in ('convnext_hr', 'rfdino224', 'vit_hr') if ck(q)]; names = [f'{R8}/log_teach{i}.txt' for i in (0, 1)]; watch([subprocess.Popen([sys.executable, SELF, 'teach'] + [f'{q}={ck(q)}' for q in K[i::2]], env=env(i), stdout=open(names[i], 'w'), stderr=subprocess.STDOUT) for i in (0, 1)], names)
    Q['s_glaucoma'] = np.mean([sig(np.load(f'{DATA}/teach_{q}.npz')['z'][:, 1]) for q in K if os.path.exists(f'{DATA}/teach_{q}.npz')], 0); Q.to_csv(f'{DATA}/targets.csv', index=False)
    left = max(.03 if SMOKE else 1., min(5.2, 8.0 - hours())); names = [f'{R8}/log_disc{i}.txt' for i in (0, 1)]; pre = f'{sys.executable} {SELF} seg ; ' if has_seg else ''
    watch([subprocess.Popen(['bash', '-c', (pre if i else '') + f'{sys.executable} {SELF} disc2 {q} {left - (.4 if i and not SMOKE else 0)}'], env=env(i), stdout=open(names[i], 'w'), stderr=subprocess.STDOUT) for i, q in enumerate(('disc_wide', 'disc_tight'))], names); history(('disc_wide', 'disc_tight'))
    if os.path.exists(f'{R8}/seg_quality.json'): R['seg'] = json.load(open(f'{R8}/seg_quality.json')); MD.append('Cup-to-disc ratio, measured against the masks drawn by doctors: ' + json.dumps(R['seg']) + '\n')


def predictions():
    new = ('convnext_u', 'vit_u', 'effv2s_u', 'rfdino_u', 'convnext_w', 'vit_w') if PLAN == 'u' else ('convnext_v', 'vit_v', 'convnext_z') if PLAN == 'v' else ('mini', 'phone') if PLAN == 'y' else ('convnext_l', 'vit_l') if PLAN == 'l' else ('disc_wide_g', 'disc_tight_g') if PLAN == 'g' else ('disc_wide', 'disc_tight')
    J = [f'{k}={OUT}/models/{k}/best.pt' for k in new if os.path.exists(f'{OUT}/models/{k}/best.pt')] + [f'{k}={ck(k)}' for k in ('convnext_hr', 'vit_hr', 'effv2s_rf') if PLAN != 'y']
    if PLAN in 'gl': J += [f'{k}={ck(k)}' for k in ('disc_wide', 'disc_tight') + (('convnext_v', 'vit_v', 'convnext_u', 'vit_u') if PLAN == 'l' else ()) if ck(k)]
    if PLAN in 'uw': J += [f'{k}={f[0]}' for k in ('disc_cnx', 'disc_dino') for f in [shallow(f'{k}.pt')] if f] + ([f'rfdino224={ck("rfdino224")}'] if ck('rfdino224') and PLAN == 'u' else [])
    names = [f'{R8}/log_eval{g}.txt' for g in (0, 1)]; watch([subprocess.Popen([sys.executable, SELF, 'eval'] + J[g::2], env=env(g), stdout=open(names[g], 'w'), stderr=subprocess.STDOUT) for g in (0, 1)], names)


BASE = 'trio 08t (before)'; T8, U3, W3, V3 = ['convnext_hr', 'vit_hr', 'effv2s_rf'], ['convnext_u', 'vit_u', 'effv2s_u'], ['convnext_w', 'vit_w', 'effv2s_u'], ['convnext_v', 'vit_v', 'effv2s_rf']
CAND = {BASE: T8, 'trio 08u': U3, 'trio 08u + RETFound': U3 + ['rfdino_u'], 'averaged weights': W3, 'averaged weights + RETFound': W3 + ['rfdino_u'], 'all seven': T8 + U3 + ['rfdino_u'],
        'long': ['convnext_l', 'vit_l'], 'long + EfficientNet': ['convnext_l', 'vit_l', 'effv2s_rf'], 'long + students': ['convnext_l', 'vit_l', 'convnext_v', 'vit_v'], 'long + students + 08u': ['convnext_l', 'vit_l', 'convnext_v', 'vit_v', 'convnext_u', 'vit_u'], 'long + everything': ['convnext_l', 'vit_l', 'convnext_v', 'vit_v'] + U3 + ['rfdino_u'],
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
    have = {k for k, _ in Z if all((k, c) in Z for c in COND)}; bad = {k for k in have if not k.startswith(('disc_', 'cdr')) and np.isnan(Z[k, 'clean'][:, 0]).any()}; NOTE.extend([f'incomplete predictions, not used: {sorted(bad)}'] if bad else []); have -= bad
    C = {n: m for n, m in CAND.items() if set(m) <= have}; assert BASE in C, have
    V = E.part == 'V'; P = {}; R['chosen'] = {}; old, new, rep = ['disc_cnx', 'disc_dino'], ['disc_wide', 'disc_tight'], ['disc_wide_g', 'disc_tight_g']; SETS = {k: v for k, v in ((' + disc', old), (' + new disc', new), (' + all disc', old + new), (' + repaired disc', rep), (' + new and repaired disc', new + rep)) if set(v) <= have}; cdr = 'cdr' in have; C.pop('cdr', None); FUSE = {}
    for n, m in C.items():
        for c in COND:
            for j, t in enumerate(TASKS): P[n, t, c] = sum(sig(Z[k, c][:, j]) for k in m) / len(m)
    for tag, disc in SETS.items():                            # glaucoma: whole photo + optic disc (+ measured cup-to-disc ratio), weights from validation
        d = E[V & (E.glaucoma >= 0) & (E.disc_rows == 1)]; w = 1 / d.groupby(['src', 'glaucoma']).path.transform('size').values ** .5; DZ = {c: np.c_[sum(Z[k, c][:, 0] for k in disc) / len(disc), Z['cdr', c][:, 0] if cdr else np.zeros(len(E))] for c in COND}; fold = np.array([int(bucket(x) * 5) for x in d.pat])
        for n in list(C):
            f = lambda c: np.c_[lgt(P[n, 'glaucoma', c][d.index]), DZ[c][d.index]]; X = np.r_[f('clean'), f('refl')]; y = np.r_[d.glaucoma, d.glaucoma].astype(int); W = np.r_[w, w]; Fo = np.r_[fold, fold]; fit = lambda m: LogisticRegression(C=100).fit(X[m], y[m], sample_weight=W[m])
            l = fit(np.ones(len(y), bool)); q = np.clip(l.coef_[0], 0, None); FUSE[n + tag] = dict(members=C[n], disc=disc, whole=float(q[0]), disc_weight=float(q[1]), cdr_weight=float(q[2]), intercept=float(l.intercept_[0]))
            for c in COND: r = sig(lgt(P[n, 'glaucoma', c]) * q[0] + np.nan_to_num(DZ[c]) @ q[1:] + l.intercept_[0]); P[n + tag, 'glaucoma', c] = np.where(np.isnan(DZ[c][:, 0]), P[n, 'glaucoma', c], r)
            oof = np.zeros(len(y))                            # honest score for the choice: every photo judged by weights fitted without it
            for k in range(5):
                m = Fo == k
                if m.any() and len(set(y[~m])) == 2: oof[m] = fit(~m).decision_function(X[m])
            for j, c in enumerate(COND): r = P[n + tag, 'glaucoma', c].copy(); r[d.index] = sig(oof[j * len(d):(j + 1) * len(d)]); P[n + tag, 'glaucoma', c + '_oof'] = r
    MD.extend(['## 1. The choice, on validation photos only', '', 'Mean AUC over the sources. Clean / with reflections A.', '', '| candidate | ' + ' | '.join(TASKS) + ' |', '|---|---|---|---|']); names = list(C) + list(FUSE); sc = {}
    for n in names:
        cell = []
        for t in TASKS:
            if (n, t, 'clean') not in P: cell.append('-'); continue
            d = E[V & (E[t] >= 0) & (E.src != 'smdg:G1020')]; a = [macro(d, P.get((n, t, c + '_oof'), P[n, t, c]), t) for c in COND]; sc[n, t] = float(np.mean(a)); cell.append(f'{a[0]:.4f} / {a[1]:.4f}')
        MD.append(f'| {n} | ' + ' | '.join(cell) + ' |')
    best = {t: max((n for n in names if (n, t) in sc), key=lambda n: sc[n, t]) for t in TASKS}; thr = {}; thb = {}
    for t in TASKS:
        d = E[V & (E[t] >= 0) & (E.src != 'smdg:G1020')]; both = pd.concat([d, d.set_index(d.index + len(E))]); q = lambda n: np.r_[P[n, t, 'clean'], P[n, t, 'refl']]
        thr[t] = {'balanced': choose_threshold(both, q(best[t]), t), 'find95': choose_threshold(both, q(best[t]), t, .95)}; thb[t] = choose_threshold(both, q(BASE), t); lr = LogisticRegression(C=1e6).fit(lgt(q(best[t])[both.index])[:, None], both[t].values.astype(int))
        R['chosen'][t] = dict(name=best[t], members=C.get(best[t]) or FUSE[best[t]]['members'], fusion=FUSE.get(best[t]), thresholds=thr[t], platt=[float(lr.coef_[0, 0]), float(lr.intercept_[0])], val=sc[best[t], t], val_before=sc[BASE, t])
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
    if cdr:                                                   # the measured cup-to-disc ratio alone, a number a doctor can check
        MD.extend(['', '### Отношение экскавации к диску (vCDR), измеренное сетью, как единственный признак глаукомы', '', '| тест | снимков (больных) | AUC чистые | AUC с бликами | медиана vCDR: здоровые / больные |', '|---|---|---|---|---|'])
        for nm, t, m, pos in Q:
            m = m & (E.disc_rows.values == 1); y = pos[m].astype(int)
            if t != 'glaucoma' or min(y.sum(), len(y) - y.sum()) < (2 if SMOKE else 8): continue
            v = [Z['cdr', c][m] for c in COND]; u = [float(roc_auc_score(y, x[:, 0])) for x in v]; h = [float(np.nanmedian(v[0][y == k, 1])) for k in (0, 1)]; R[f'cdr|{nm}'] = u + h; MD.append(f'| {nm} | {len(y)} ({y.sum()}) | {u[0]:.3f} | {u[1]:.3f} | {h[0]:.2f} / {h[1]:.2f} |')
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
    if PLAN not in 'ygl': run(new_external)
    run(csdi); run(evalset)
    if 'E' in st: run(dict(u=training_u, v=training_v, w=training_w, y=training_y, g=training_g, l=training_l)[PLAN]); run(predictions)
    if 'E' in st and PLAN == 'y': run(light_results); run(light_export)
    elif 'E' in st: run(results); run(signs_results) if PLAN == 'g' else None
MD += [''] + [f'- {n}' for n in NOTE]; NOTE = []; save(); print('\n'.join(MD), flush=True); log(f'ALL DONE 08{PLAN}')
