# VEYA 08l: every figure the Infomatrix AI jury should see, from the v6 models (08i) and their evaluation (08j, 08k).
# Kaggle, GPU (one T4 is enough), Internet ON. Attach outputs of 08a, 08a5, 08a6 (images), 08f (effv2s_ad),
# 08i (convnext_ad, vit_ad, labels_v6, training history), 08j (merged predictions), 08k (calibration results).
# Output /kaggle/working/figures: PNGs (dark style for slides) + FIGURES.md (what each figure shows) + model_card.json.
import os, sys, glob, json, time, tarfile, subprocess, traceback
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'timm', 'umap-learn'], check=False, timeout=600)
if not os.path.exists('/tmp/vr'):
    subprocess.run(['git', 'clone', '--depth', '1', '-b', 'data-v4-08.12',
                    'https://github.com/ulacoder/veya-ai-model.git', '/tmp/vr'], check=True)
sys.path.insert(0, '/tmp/vr/training/veya_v2')
import numpy as np, pandas as pd, cv2, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix
import train as T
import viz as V

T0 = time.time()
DATA, OUT = '/tmp/veya_data', '/kaggle/working/figures'
os.makedirs(DATA, exist_ok=True); os.makedirs(OUT, exist_ok=True)
log = lambda *a: print(f'[{(time.time()-T0)/60:5.1f} min]', *a, flush=True)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
BG, FG, GRID = V.BG, V.FG, '#5F5E5A'
C_OLD, C_NEW = '#8A8F98', '#5DCAA5'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.facecolor': BG, 'figure.facecolor': BG,
                     'text.color': FG, 'axes.labelcolor': FG, 'xtick.color': FG, 'ytick.color': FG,
                     'axes.edgecolor': GRID, 'figure.constrained_layout.use': True})
NOTES = []


def note(fname, text):
    NOTES.append(f'## {fname}\n{text}\n')


def save(fig, name):
    fig.savefig(f'{OUT}/{name}', dpi=150, facecolor=BG, bbox_inches='tight')
    plt.close(fig)
    log('saved', name)


NB = [d for d in glob.glob('/kaggle/input/notebooks/*/*') + glob.glob('/kaggle/input/veya-*') if os.path.isdir(d)]
shallow = lambda pat: [f for d in NB for dep in ('', '*/', '*/preds/', '*/*/', '*/*/*/') for f in glob.glob(f'{d}/{dep}{pat}')]
L = pd.read_csv(shallow('labels_v6.csv')[0], low_memory=False)
L['image_id'] = L['image_id'].astype(str)
L['src'] = np.where(L.dataset.isin(['smdg', 'chaksu']), L.subset.astype(str), L.dataset.astype(str))
LI = L.set_index('image_id')
for p in sorted(shallow('img_*.tar')):
    with tarfile.open(p) as tar:
        tar.extractall(DATA)
    log('extracted', os.path.basename(p))

SETS = {'old': ['effv2s', 'convnext', 'vit'], 'new': ['effv2s_ad', 'convnext_ad', 'vit_ad']}
NAME = {'old': 'до (v4, без имитации адаптера)', 'new': 'после (v6, обучены под адаптер)'}
TASK_RU = {'dr': 'Диабетическая ретинопатия', 'glaucoma': 'Глаукома', 'cataract': 'Катаракта'}
SRC_RU = {'idrid': 'IDRiD, Индия (внешний)', 'chaksu_test:Remidio': 'Chákṣu Remidio, камера-смартфон (внешний)',
          'brg': 'Brazil Glaucoma, смартфон (внешний)', 'smdg:PAPILA': 'PAPILA, Испания (внешний)'}


def load_pred(m, sp):
    f = sorted(shallow(f'{m}_{sp}.npz'), key=lambda x: '/r08j/' not in x)
    if not f:
        return None
    z = np.load(f[0], allow_pickle=True)
    return pd.DataFrame({k: z[k] for k in ['dr', 'glaucoma', 'cataract']}, index=z['image_id'].astype(str))


def ens(members, sp):
    ds = [load_pred(m, sp) for m in members]
    if any(d is None for d in ds):
        return None
    ids = ds[0].index
    for d in ds[1:]:
        ids = ids.intersection(d.index)
    return sum(1 / (1 + np.exp(-d.loc[ids])) for d in ds) / len(ds)


def yp(P, task, src=None):
    y = LI.loc[P.index, task].values.astype(int)
    m = y >= 0
    if src is not None:
        m &= LI.loc[P.index, 'src'].values == src
    return y[m], P[task].values[m]


import signal


class Timeout(Exception):
    pass


def _alarm(*_):
    raise Timeout()


signal.signal(signal.SIGALRM, _alarm)


def run(fn, limit=900):
    # every figure gets a time limit: one stuck step must not cost the whole output (08l v1 hung 9 h on UMAP)
    signal.alarm(limit)
    try:
        fn()
    except Exception:
        log('FAILED', fn.__name__); traceback.print_exc()
    finally:
        signal.alarm(0)


# ------------------------------------------------------------------ 1. ROC on external (unseen) sets
def fig_roc_external():
    cases = [('dr', 'test_ext', 'idrid'), ('glaucoma', 'test_ext', 'chaksu_test:Remidio'),
             ('glaucoma', 'test_ext', 'brg'), ('glaucoma', 'test_ext', 'smdg:PAPILA')]
    fig, axes = plt.subplots(1, 4, figsize=(22, 5.8))
    for ax, (task, sp, src) in zip(axes, cases):
        for key, col in (('old', C_OLD), ('new', C_NEW)):
            P = ens(SETS[key], sp)
            if P is None:
                continue
            y, p = yp(P, task, src)
            fpr, tpr, _ = roc_curve(y, p)
            ax.plot(fpr, tpr, lw=2.5, c=col, label=f'{NAME[key]}: AUC {roc_auc_score(y, p):.3f}')
        ax.plot([0, 1], [0, 1], ls='--', c=GRID, lw=1)
        ax.set_title(f'{TASK_RU[task]}\n{SRC_RU[src]}\n{len(y)} снимков, {y.sum()} больных', fontsize=11)
        ax.set_xlabel('Ложные тревоги (1 − специфичность)'); ax.set_ylabel('Найдено больных (чувствительность)')
        ax.legend(frameon=False, labelcolor=FG, loc='lower right', fontsize=9)
    fig.suptitle('ROC-кривые на внешних базах, которых ИИ не видел при обучении', fontsize=16)
    save(fig, '01_roc_external.png')
    note('01_roc_external.png', 'ROC-кривые ансамбля до и после обучения под адаптер на 4 внешних базах (ИИ их не видел). '
         'Чем ближе кривая к левому верхнему углу, тем лучше; AUC 1.0 — идеально, 0.5 — угадывание. '
         'На Remidio стало лучше, на IDRiD и BrG почти без изменений, на PAPILA чуть хуже.')


# ------------------------------------------------------------------ 2. adapter robustness bars
def fig_adapter_bars():
    rows = []
    for task in ['dr', 'glaucoma', 'cataract']:
        for key in ('old', 'new'):
            for sp in ('test', 'test_ad'):
                P = ens(SETS[key], sp)
                y, p = yp(P, task)
                rows.append((task, key, sp, roc_auc_score(y, p)))
    d = pd.DataFrame(rows, columns=['task', 'key', 'sp', 'auc'])
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    for ax, task in zip(axes, ['dr', 'glaucoma', 'cataract']):
        x = np.arange(2)
        for i, key in enumerate(('old', 'new')):
            v = [d[(d.task == task) & (d.key == key) & (d.sp == sp)].auc.iloc[0] for sp in ('test', 'test_ad')]
            b = ax.bar(x + (i - 0.5) * 0.38, v, 0.36, color=C_OLD if key == 'old' else C_NEW, label=NAME[key])
            for r, val in zip(b, v):
                ax.text(r.get_x() + r.get_width() / 2, val + 0.004, f'{val:.3f}', ha='center', fontsize=11, color=FG)
        ax.set_xticks(x, ['обычные снимки', 'снимки «как с адаптера»'])
        ax.set_ylim(0.6, 1.02); ax.set_ylabel('AUC (ось начинается с 0.6)'); ax.set_title(TASK_RU[task], fontsize=13)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, labelcolor=FG, fontsize=11, loc='outside lower center', ncols=2)
    fig.suptitle('Устойчивость к смартфонному адаптеру: внутренний тест, те же снимки через имитацию адаптера',
                 fontsize=15)
    save(fig, '02_adapter_robustness.png')
    note('02_adapter_robustness.png', 'AUC на одних и тех же снимках: как есть и после имитации адаптера '
         '(меньше поле зрения, виньетка, блик фонарика, баланс белого, размытие, шум, JPEG). '
         'Обучение с имитацией уменьшает провал: у глаукомы и катаракты почти полностью, у ДР частично. '
         'Это имитация, а не снимки с настоящей насадки; ось начинается с 0.6.')


# ------------------------------------------------------------------ 3. calibration with N labelled photos (08k)
def fig_calibration():
    f = shallow('results_08k.json')
    R = json.load(open(f[0]))
    keys = [k for k in R if k.startswith('test_ext|')]
    fig, axes = plt.subplots(1, len(keys), figsize=(5.2 * len(keys), 5))
    for ax, k in zip(np.atleast_1d(axes), keys):
        _, task, src = k.split('|')
        ns = [0] + [int(x[1:]) for x in R[k] if x.startswith('n') and x[1:].isdigit()]
        se = [R[k]['val_threshold'][0]] + [R[k][f'n{n}']['sens'] for n in ns[1:]]
        sp = [R[k]['val_threshold'][1]] + [R[k][f'n{n}']['spec'] for n in ns[1:]]
        ax.plot(ns, se, 'o-', c='#EF9F27', lw=2.5, label='найдено больных')
        ax.plot(ns, sp, 'o-', c='#5DCAA5', lw=2.5, label='верно названы здоровыми')
        for n, a, b in zip(ns, se, sp):
            up = a >= b  # the higher curve is labelled above, the lower one below
            ax.text(n, a + (0.03 if up else -0.07), f'{a:.2f}', ha='center', color='#EF9F27', fontsize=10)
            ax.text(n, b + (-0.07 if up else 0.03), f'{b:.2f}', ha='center', color='#5DCAA5', fontsize=10)
        ax.set_ylim(-0.05, 1.1); ax.set_xticks(ns)
        ax.set_xlabel('снимков с диагнозом врача\n(0 = без настройки)')
        ax.set_title(f'{TASK_RU[task]}\n{SRC_RU.get(src, src)}', fontsize=11)
        ax.legend(frameon=False, labelcolor=FG, fontsize=9, loc='lower right')
    fig.suptitle('Настройка порога под новую камеру: модель не переобучается, меняется только граница', fontsize=15)
    save(fig, '03_device_calibration.png')
    note('03_device_calibration.png', 'Симуляция пилота (08k): по N снимкам новой камеры с диагнозом врача '
         'подбирается только порог; результат на остальных снимках этой камеры, среднее по 500 случайным выборкам. '
         'Около 50 снимков достаточно.')


# ------------------------------------------------------------------ 4. confusion matrices, internal test
def fig_confusion():
    P = ens(SETS['new'], 'test'); Pv = ens(SETS['new'], 'val')
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, task in zip(axes, ['dr', 'glaucoma', 'cataract']):
        yv, pv = yp(Pv, task)
        t = T.__dict__.get('best_threshold', None)
        import brain as B
        thr = B.best_threshold(yv, pv)
        y, p = yp(P, task)
        cm = confusion_matrix(y, p >= thr)
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap='viridis', vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{cm[i, j]:,}\n{100 * cm[i, j] / cm[i].sum():.1f}%', ha='center', va='center',
                        color='white' if cm[i, j] / cm[i].sum() < 0.6 else 'black', fontsize=13)
        ax.set_xticks([0, 1], ['ИИ: здоров', 'ИИ: болен']); ax.set_yticks([0, 1], ['врач: здоров', 'врач: болен'])
        ax.set_title(f'{TASK_RU[task]} (порог {thr:.2f} выбран на val)', fontsize=12)
    fig.suptitle('Матрицы ошибок на внутреннем тесте (ансамбль v6, снимки, которых ИИ не видел)', fontsize=15)
    save(fig, '04_confusion_matrices.png')
    note('04_confusion_matrices.png', 'Сколько снимков ИИ назвал верно и неверно по каждой болезни; '
         'строки — диагноз врача, столбцы — ответ ИИ.')


# ------------------------------------------------------------------ models
MODELS = {}


def load_models():
    for key in SETS['new']:
        f = [x for x in shallow(f'models/{key}/best.pt')] + glob.glob(f'/kaggle/input/**/models/{key}/best.pt', recursive=True)
        ck = torch.load(f[0], map_location='cpu', weights_only=False)
        m = T.build_model(key, pretrained=False); m.load_state_dict(ck['model']); m.to(DEV).eval()
        MODELS[key] = (m, ck['cfg']['size'])
        log('model', key, ck['cfg']['size'], f'{sum(p.numel() for p in m.parameters()) / 1e6:.1f}M params')


def img_of(iid):
    return cv2.cvtColor(cv2.imread(os.path.join(DATA, LI.loc[iid, 'path'])), cv2.COLOR_BGR2RGB)


def pick(src, task, val, n, seed=0, split=None):
    d = L[(L.src == src) & (L[task] == val)]
    if split:
        d = d[d.split == split]
    return d.sample(min(n, len(d)), random_state=seed).image_id.tolist()


# ------------------------------------------------------------------ 5. Grad-CAM on smartphone / external photos
def fig_gradcam_external():
    rows = [('chaksu_test:Remidio', 'glaucoma', 1, 'Глаукома, камера-смартфон Remidio'),
            ('chaksu_test:Remidio', 'glaucoma', 0, 'Здоров, камера-смартфон Remidio'),
            ('brg', 'glaucoma', 1, 'Глаукома, смартфон + PanOptic'),
            ('idrid', 'dr', 1, 'Диабетическая ретинопатия, IDRiD')]
    k = 4
    fig, axes = plt.subplots(len(rows) * 2, k, figsize=(3.1 * k, 3.2 * 2 * len(rows)))
    for r, (src, task, val, title) in enumerate(rows):
        ids = pick(src, task, val, k, seed=r)
        for j, iid in enumerate(ids):
            img = img_of(iid)
            cam, p = V._consensus_cam(MODELS, img, task, DEV)
            a, b = axes[2 * r, j], axes[2 * r + 1, j]
            a.imshow(cv2.resize(img, (448, 448))); b.imshow(V.glow_overlay(img, cam))
            a.set_title(title if j == 0 else '', fontsize=10, loc='left')
            b.set_title(f'ИИ: {TASK_RU[task].lower()} {100 * p:.0f}%', fontsize=10,
                        color='#EF9F27' if p >= 0.5 else '#5DCAA5')
            a.axis('off'); b.axis('off')
    fig.suptitle('Куда смотрит ИИ на внешних снимках (Grad-CAM, консилиум 3 нейросетей v6)', fontsize=15)
    save(fig, '05_gradcam_external.png')
    note('05_gradcam_external.png', 'Тепловые карты Grad-CAM: светлые участки — то, на чём нейросети основывают ответ. '
         'При глаукоме внимание на диске зрительного нерва, при ДР — на кровоизлияниях и экссудатах. '
         'Снимки внешних баз выбраны случайно, без отбора удачных, поэтому есть и ошибки ИИ.')


# ------------------------------------------------------------------ 6. same photo: original vs adapter simulation
def fig_gradcam_adapter():
    ex = pick('idrid', 'dr', 1, 2, seed=3) + pick('chaksu_test:Remidio', 'glaucoma', 1, 1, seed=4) + \
         L[(L.split == 'test') & (L.cataract == 1)].sample(1, random_state=5).image_id.tolist()
    heads = ['dr', 'dr', 'glaucoma', 'cataract']
    fig, axes = plt.subplots(len(ex), 4, figsize=(13, 3.3 * len(ex)))
    for i, (iid, h) in enumerate(zip(ex, heads)):
        img = img_of(iid)
        sim = T.adapter_sim(cv2.resize(img, (512, 512)).astype(np.float32), np.random.default_rng(100 + i)).astype(np.uint8)
        for j, (im, lab) in enumerate([(img, 'обычный снимок'), (sim, 'тот же снимок «через адаптер»')]):
            cam, p = V._consensus_cam(MODELS, im, h, DEV)
            axes[i, 2 * j].imshow(cv2.resize(im, (448, 448))); axes[i, 2 * j].set_title(lab, fontsize=10)
            axes[i, 2 * j + 1].imshow(V.glow_overlay(im, cam))
            axes[i, 2 * j + 1].set_title(f'{TASK_RU[h]}: {100 * p:.0f}%', fontsize=10, color='#EF9F27')
        for a in axes[i]:
            a.axis('off')
    fig.suptitle('Один и тот же снимок: обычный и через имитацию адаптера', fontsize=15)
    save(fig, '06_gradcam_adapter_vs_original.png')
    note('06_gradcam_adapter_vs_original.png', 'Один и тот же снимок как есть и после имитации адаптера: '
         'область внимания остаётся похожей. Вероятность может просесть, поэтому порог настраивают под насадку.')


# ------------------------------------------------------------------ 7. adapter simulation examples
def fig_adapter_sim():
    iid = pick('idrid', 'dr', 1, 1, seed=11)[0]
    img = cv2.resize(img_of(iid), (512, 512))
    fig, axes = plt.subplots(1, 6, figsize=(21, 4))
    axes[0].imshow(img); axes[0].set_title('исходный снимок', fontsize=11)
    for j in range(1, 6):
        axes[j].imshow(T.adapter_sim(img.astype(np.float32), np.random.default_rng(j)).astype(np.uint8))
        axes[j].set_title(f'имитация адаптера #{j}', fontsize=11)
    for a in axes:
        a.axis('off')
    fig.suptitle('Аугментация «смартфонный адаптер»: поле зрения, виньетка, блик фонарика, баланс белого, размытие, шум, JPEG',
                 fontsize=13)
    save(fig, '07_adapter_simulation.png')
    note('07_adapter_simulation.png', 'Как обучающие снимки настольных фундус-камер превращаются в «снимки с адаптера» '
         'во время обучения (VEYA_ADAPTER_AUG=0.5: половина обучающих снимков).')


# ------------------------------------------------------------------ 8. "neurons": what layers of the network react to
def fig_feature_maps():
    m, size = MODELS['effv2s_ad']
    iid = pick('idrid', 'dr', 1, 1, seed=21)[0]
    img = cv2.resize(img_of(iid), (size, size))
    x = torch.from_numpy(((img.astype(np.float32) - V.MEAN) / V.STD).transpose(2, 0, 1)).unsqueeze(0).to(DEV)
    bb = m.backbone
    acts = []
    hooks = [blk.register_forward_hook(lambda _m, _i, o: acts.append(o.detach().float().cpu()))
             for blk in list(bb.blocks)]
    with torch.no_grad():
        m(x)
    for h in hooks:
        h.remove()
    pick_stages = [0, 1, 2, 3, 4, 5][:len(acts)]
    fig, axes = plt.subplots(len(pick_stages), 7, figsize=(17, 2.6 * len(pick_stages)))
    for r, s in enumerate(pick_stages):
        a = acts[s][0]
        energy = a.flatten(1).std(1)
        top = energy.argsort(descending=True)[:6]
        axes[r, 0].imshow(img); axes[r, 0].set_title(f'слой {s + 1}: {a.shape[0]} нейронов, {a.shape[1]}×{a.shape[2]}', fontsize=9)
        for j, c in enumerate(top):
            fm = a[c].numpy(); fm = (fm - fm.min()) / (fm.max() - fm.min() + 1e-8)
            axes[r, j + 1].imshow(fm, cmap='magma'); axes[r, j + 1].set_title(f'канал {int(c)}', fontsize=8)
        for ax in axes[r]:
            ax.axis('off')
    fig.suptitle('«Нейроны» EfficientNetV2-S: на что реагируют каналы на разной глубине сети '
                 '(вверху — края и сосуды, ниже — крупные структуры)', fontsize=13)
    save(fig, '08_feature_maps_neurons.png')
    w = bb.conv_stem.weight.detach().float().cpu()
    n = w.shape[0]; cols = 12; rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.2, rows * 1.3))
    for i, ax in enumerate(axes.ravel()):
        ax.axis('off')
        if i < n:
            k = w[i].permute(1, 2, 0).numpy(); k = (k - k.min()) / (k.max() - k.min() + 1e-8)
            ax.imshow(cv2.resize(k, (24, 24), interpolation=cv2.INTER_NEAREST))
    fig.suptitle(f'Первый слой EfficientNetV2-S: {n} обученных фильтров 3×3 (детекторы цвета и краёв)', fontsize=12)
    save(fig, '09_first_layer_filters.png')
    note('08_feature_maps_neurons.png', 'Карты активации: по 6 самых активных каналов на каждой стадии EfficientNetV2-S '
         'для одного снимка с ДР. Ранние слои реагируют на края и сосуды, глубокие дают грубые карты крупных областей; '
         'отдельный канал не обязан совпадать с понятным врачу признаком.')
    note('09_first_layer_filters.png', 'Веса первого свёрточного слоя после обучения: маленькие фильтры цвета и краёв.')


# ------------------------------------------------------------------ 10. embedding map (UMAP)
def fig_embedding():
    m, size = MODELS['effv2s_ad']
    parts = [L[L.split == 'test'].groupby('src', group_keys=False).apply(lambda g: g.sample(min(len(g), 400), random_state=0)),
             L[(L.split == 'test_ext') & L.src.isin(['chaksu_test:Remidio', 'brg', 'idrid'])].sample(900, random_state=0)]
    d = pd.concat(parts).drop_duplicates('image_id').reset_index(drop=True)
    r = T.predict(m, d, DATA, size, bs=32, tta=False, device=DEV, return_emb=True, workers=0)  # workers>0 hung in-notebook
    np.savez_compressed(f'{OUT}/emb_effv2s_ad.npz', image_id=d.image_id.values, emb=r['emb'])
    from sklearn.decomposition import PCA
    import umap
    z = PCA(50, random_state=0).fit_transform(r['emb'].astype(np.float32))
    xy = umap.UMAP(n_neighbors=30, min_dist=0.15, random_state=0).fit_transform(z)
    cat = np.full(len(d), 'other', dtype=object)
    cat[(d.dr == 0).values & (d.glaucoma != 1).values & (d.cataract != 1).values] = 'healthy'
    cat[(d.dr == 1).values] = 'dr'; cat[(d.glaucoma == 1).values] = 'glaucoma'; cat[(d.cataract == 1).values] = 'cataract'
    lab = {'healthy': 'Здоровые', 'dr': 'Диабетическая ретинопатия', 'glaucoma': 'Глаукома', 'cataract': 'Катаракта'}
    fig, axes = plt.subplots(1, 2, figsize=(22, 9.5))
    axes[0].scatter(xy[cat == 'other', 0], xy[cat == 'other', 1], s=3, c='#444441', alpha=0.4)
    for k in ['healthy', 'dr', 'glaucoma', 'cataract']:
        mk = cat == k
        axes[0].scatter(xy[mk, 0], xy[mk, 1], s=7, c=V.ACCENT[k], alpha=0.75, label=f'{lab[k]} ({mk.sum()})')
    axes[0].legend(frameon=False, labelcolor=FG, markerscale=3, fontsize=11, loc='lower left')
    axes[0].set_title('цвет = диагноз врача', fontsize=13)
    cams = d.src.values
    top = pd.Series(cams).value_counts().index[:10]
    cmap = plt.get_cmap('tab10')
    for i, s in enumerate(top):
        mk = cams == s
        axes[1].scatter(xy[mk, 0], xy[mk, 1], s=7, color=cmap(i), alpha=0.75, label=f'{s} ({mk.sum()})')
    axes[1].legend(frameon=False, labelcolor=FG, markerscale=3, fontsize=9, loc='lower left')
    axes[1].set_title('цвет = база / камера', fontsize=13)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f'Как ИИ «видит» {len(d):,} снимков: внутреннее представление EfficientNetV2-S, сжатое UMAP '
                 '(похожие для нейросети снимки рядом)', fontsize=14)
    save(fig, '10_embedding_umap.png')
    note('10_embedding_umap.png', 'Каждая точка — снимок, положение — 1280-мерный вектор признаков сети, сжатый до 2D. '
         'Слева видно, что болезни образуют свои области; справа — базы и камеры. '
         'Некоторые камеры (например, BrG) лежат отдельным островом: сеть замечает и камеру, поэтому нужна внешняя проверка.')


# ------------------------------------------------------------------ 11. dataset composition
def fig_dataset():
    c = L.groupby('dataset').size().sort_values()
    fig, axes = plt.subplots(1, 2, figsize=(20, 8.5))
    axes[0].barh(c.index, c.values, color='#7F77DD')
    for i, v in enumerate(c.values):
        axes[0].text(v, i, f' {v:,}', va='center', fontsize=9, color=FG)
    axes[0].set_xscale('log'); axes[0].set_title(f'{len(L):,} снимков из {len(c)} источников (лог. шкала)', fontsize=13)
    lab = []
    for k in ['dr', 'glaucoma', 'cataract']:
        lab.append(((L[k] == 1).sum(), (L[k] == 0).sum()))
    x = np.arange(3)
    axes[1].bar(x - 0.2, [a for a, _ in lab], 0.4, color='#EF9F27', label='болен')
    axes[1].bar(x + 0.2, [b for _, b in lab], 0.4, color='#5DCAA5', label='здоров')
    for i, (a, b) in enumerate(lab):
        axes[1].text(i - 0.2, a, f'{a:,}', ha='center', va='bottom', fontsize=10, color=FG)
        axes[1].text(i + 0.2, b, f'{b:,}', ha='center', va='bottom', fontsize=10, color=FG)
    axes[1].set_xticks(x, [TASK_RU[k] for k in ['dr', 'glaucoma', 'cataract']]); axes[1].set_yscale('log')
    axes[1].legend(frameon=False, labelcolor=FG); axes[1].set_title('размеченные снимки по болезням', fontsize=13)
    sp = L.groupby('split').size()
    fig.suptitle('Датасет Veya v6: ' + ', '.join(f'{k} {v:,}' for k, v in sp.items()), fontsize=14)
    save(fig, '11_dataset_v6.png')
    note('11_dataset_v6.png', 'Состав датасета v6 по источникам и болезням; разбиение по пациентам, внешние базы отдельно.')


# ------------------------------------------------------------------ 12. training curves
def fig_training():
    fig, axes = plt.subplots(1, 3, figsize=(19, 5))
    for ax, key in zip(axes, SETS['new']):
        f = shallow(f'models/{key}/history.json') + glob.glob(f'/kaggle/input/**/models/{key}/history.json', recursive=True)
        if not f:
            continue
        h = json.load(open(f[0]))
        ep = [r['epoch'] for r in h]
        for k, c in [('rdr_auc', '#EF9F27'), ('glaucoma_auc', '#7F77DD'), ('cataract_auc', '#D4537E'), ('score', FG)]:
            if k in h[0]:
                ax.plot(ep, [r[k] for r in h], 'o-', c=c, lw=2, label=k)
        ax.set_title(key, fontsize=13); ax.set_xlabel('эпоха'); ax.set_ylabel('val')
        ax.legend(frameon=False, labelcolor=FG, fontsize=9)
    fig.suptitle('Кривые обучения моделей v6 (качество на валидации после каждой эпохи)', fontsize=14)
    save(fig, '12_training_curves.png')
    note('12_training_curves.png', 'Метрики на валидации по эпохам для трёх моделей v6.')


def model_card():
    card = {}
    for key, (m, size) in MODELS.items():
        card[key] = {'timm': T.MODELS[key]['timm'], 'input_px': size,
                     'params_M': round(sum(p.numel() for p in m.parameters()) / 1e6, 1),
                     'heads': list(m.heads.keys())}
    json.dump(card, open(f'{OUT}/model_card.json', 'w'), indent=1)


for fn in [fig_roc_external, fig_adapter_bars, fig_calibration, fig_confusion, fig_dataset, fig_training]:
    run(fn)
run(load_models)
for fn in [model_card, fig_gradcam_external, fig_gradcam_adapter, fig_adapter_sim, fig_feature_maps]:
    run(fn)
open(f'{OUT}/FIGURES.md', 'w').write('# Veya AI v6: рисунки для жюри (08l)\n\n' + '\n'.join(NOTES))
run(fig_embedding, 1500)
log('DONE 08l', sorted(os.listdir(OUT)))
