# VEYA 08z DATA. Two jobs, chosen by VEYA_PLAN. CPU only, Internet on: it does not spend the GPU quota.
#   syn1 / syn2   SynFundus-1M (Baidu, CC BY-NC-SA 4.0, mirror ai4ophth on Hugging Face): one million synthetic fundus photos with
#                 eleven diagnoses. Parts 1-5 / 6-10. Cropped like our photos, 448 px, written as tar shards for fast reading.
#                 They are only for pre-training. They are never used in a test and never counted as patients.
#   real          New open photos of real eyes from Zenodo and Figshare, and the glaucoma eyes of JustRAIGS cut again from the
#                 original files together with the ten signs the graders marked. Before, those eyes came from another set (SMDG)
#                 that had prepared them differently from the healthy ones, so a network could learn the preparation.
#                 Every photo gets a fingerprint and is compared with everything we already have.
# The Kaggle inputs (JustRAIGS, JSIEC, our data v6 and 08q) are attached by kagglehub, nothing has to be added by hand.
import os, sys, glob, io, json, re, shutil, subprocess, tarfile, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
SMOKE = os.environ.get('VEYA_SMOKE') == '1'; PLAN = os.environ.get('VEYA_PLAN', 'real')
if not SMOKE:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'huggingface_hub', 'pyarrow', 'kagglehub'], check=False, timeout=900)
    subprocess.run('apt-get install -y -qq unrar p7zip-full > /dev/null 2>&1', shell=True, check=False, timeout=900)
    if not os.path.exists('/tmp/vr'): subprocess.run(['git', 'clone', '--depth', '1', '-b', 'data-v4-08.12', 'https://github.com/ulacoder/veya-ai-model.git', '/tmp/vr'], check=True)
REPO = os.environ.get('VEYA_REPO', '/tmp/vr'); sys.path[:0] = [f'{REPO}/training/veya_v2', REPO]
import numpy as np, pandas as pd, cv2
import data_prep as D
cv2.setNumThreads(1)
INPUT, OUT, TMP = os.environ.get('VEYA_INPUT', '/kaggle/input'), os.environ.get('VEYA_WORK', '/kaggle/working') + '/v7', os.environ.get('VEYA_DATA', '/tmp/z'); os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)
T0 = time.time(); hours = lambda: (time.time() - T0) / 3600; log = lambda *a: print(f'[{hours():.2f} h]', *a, flush=True); NOTE = []
ROOTS = [INPUT]
def attach():
    if SMOKE: return
    import kagglehub
    for fn, x in ((kagglehub.dataset_download, 'manit2022/jraigs-dataset'), (kagglehub.dataset_download, 'mahajantm/justraigs-with-paths'), (kagglehub.dataset_download, 'linchundan/fundusimage1000'), (kagglehub.notebook_output_download, 'ulagat/veya-08a6-data-v6'), (kagglehub.notebook_output_download, 'ulagat/veya-08m-jury-checks')):
        try: p = fn(x); ROOTS.append(p); log('attached', x, p)
        except Exception as e: NOTE.append(f'{x}: {e!r}'[:300]); log('NOT attached', x, repr(e)[:300])
def seek(rx): return sorted({os.path.join(a, x) for r in ROOTS for a, _, fs in os.walk(r) for x in fs if re.search(rx, x)}, key=len)
def save(): json.dump(NOTE, open(f'{OUT}/notes_{PLAN}.json', 'w'), indent=1, default=str)


# ------------------------------------------------------------------------------------------------ one million synthetic photos
SYN = {'dr': r'diabetic retinopathy', 'glaucoma': r'glaucoma', 'amd': r'age-related macular', 'dme': r'diabetic macular', 'rvo': r'vein occlusion', 'pm': r'pathological myopia', 'dm': r'degenerative myopia', 'crp': r'choroidal retinal', 'erm': r'epimacular|epiretinal', 'htr': r'hypertensive', 'ode': r'optic nerve|disc'}
def syn_labels(t):
    t = str(t).lower(); o = {k: int(bool(re.search(p, t))) for k, p in SYN.items()}; g = re.search(r'(mild|moderate|severe|proliferative)[a-z\- ]*diabetic retinopathy', t)
    o['dr_grade'] = 0 if not o['dr'] else {'mild': 1, 'moderate': 2, 'severe': 3, 'proliferative': 4}[g[1]] if g else -1
    if 'non-proliferative' in t and g and g[1] == 'proliferative': o['dr_grade'] = -1
    return o


def syn_shard(a):
    repo, name, part, k = a; import pyarrow.parquet as pq
    try:
        if SMOKE: f = name
        else:
            from huggingface_hub import hf_hub_download
            for t in range(5):
                try: f = hf_hub_download(repo, name, repo_type='dataset', local_dir=f'{TMP}/{part}'); break
                except Exception as e: time.sleep(15 * (t + 1)); err = e
            else: raise err
        r, q = [], f'{OUT}/syn/{part}_{k:03d}.tar'; pf = pq.ParquetFile(f)
        with tarfile.open(q + '.part', 'w') as tar:
            n = 0
            for b in pf.iter_batches(200, columns=['Fundus images', 'sparse text']):
                for im, tx in zip(b.column(0).to_pylist(), b.column(1).to_pylist()):
                    x = cv2.imdecode(np.frombuffer(im['bytes'], np.uint8), cv2.IMREAD_COLOR); x = None if x is None else D.crop_fundus(x, 448)
                    if x is None: continue
                    buf = cv2.imencode('.jpg', x, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes(); i = tarfile.TarInfo(f'{part}_{k:03d}_{n:05d}.jpg'); i.size = len(buf); tar.addfile(i, io.BytesIO(buf)); r.append(dict(name=i.name, text=tx, **syn_labels(tx))); n += 1
        os.replace(q + '.part', q); os.remove(f) if not SMOKE else None
        return pd.DataFrame(r), os.path.getsize(q)
    except Exception:
        traceback.print_exc(); return None, 0


def synthetic():
    os.makedirs(f'{OUT}/syn', exist_ok=True); J = []
    if SMOKE: J = [('', f, 'p1', i) for i, f in enumerate(sorted(glob.glob(f'{INPUT}/syn/*.parquet')))]
    else:
        from huggingface_hub import HfApi
        for p in (range(1, 6) if PLAN == 'syn1' else range(6, 11)):
            repo = f'ai4ophth/synfundus_part_{p}'; J += [(repo, f, f'p{p}', i) for i, f in enumerate(sorted(x for x in HfApi().list_repo_files(repo, repo_type='dataset') if x.endswith('.parquet')))]
    log('shards', len(J)); L, size = [], 0
    with ProcessPoolExecutor(4) as ex:
        F = []; it = iter(J); stop = False
        for j in it:
            F.append(ex.submit(syn_shard, j))
        for i, f in enumerate(as_completed(F)):
            d, s = f.result(); size += s
            if d is None: NOTE.append('one shard failed'); continue
            L.append(d)
            if i % 20 == 0: log(f'{i + 1}/{len(J)} shards, {sum(map(len, L))} photos, {size / 1e9:.1f} GB')
            if size > 18.3e9 and not stop: stop = True; [g.cancel() for g in F]; NOTE.append('stopped at the size limit')
            if stop and all(g.done() for g in F): break
    d = pd.concat([x for x in L if x is not None], ignore_index=True); d.to_csv(f'{OUT}/syn_{PLAN}.csv', index=False); log('photos', len(d), 'size', round(size / 1e9, 2), 'GB'); NOTE.append({'photos': len(d), 'sick': d[list(SYN)].sum().to_dict(), 'dr_grade': d.dr_grade.value_counts().to_dict(), 'healthy': int((d[list(SYN)].sum(1) == 0).sum())}); print(d.text.value_counts().head(60).to_string()); save()


# ------------------------------------------------------------------------------------------------ real photos
Z = lambda r, *n: [(x, f'https://zenodo.org/records/{r}/files/{x}?download=1') for x in n]; G = lambda *n: [(x, f'https://ndownloader.figshare.com/files/{i}') for i, x in n]
MULTI = 'ARMD BRVO C CNV CRVO DME DN DR Glaucoma HTR LOD LS MNF MYA ODE ODP PRH RAO RD RP RS VT'.split()
SRC = {'multi12': None,                                                     # figshare 32646378, 5772 photos from 11 public sets and a clinic in Zhejiang, CC BY 4.0
       'binocular': G((63619452, 'a.zip')),                               # figshare 31981557, 2885 people, both eyes
       'msila': Z(19169587, *[f'dataset_part{i}.rar' for i in range(1, 10)]),        # Algeria, 1335, CC BY 4.0
       'sustech': G((25320596, 'a.zip')),                                 # China, 1219, retinopathy
       'grape': G((41358156, 'CFPs.rar'), (41670009, 'info.xlsx')),       # China, glaucoma followed for years
       'rddnet': None,                                                      # Zenodo 12562673: Kim's Eye Hospital (Korea) and others, glaucoma, CC BY 4.0
       'palm': G((37786152, 'PALM.zip')),                                 # China, 1200, CC0
       'riga': Z(6325549, 'RIGAPlus.zip'),                                # Saudi Arabia, France: no diagnosis, the disc
       'fiqs': None,                                                        # figshare 28129847, quality scores
       'rvd': Z(8287928, *[f'videos_part{i}.zip' for i in range(1, 10)])}            # 635 smartphone videos of the retina, CC BY-NC-ND: no diagnosis


def listing(key):
    import requests
    if key == 'rddnet': h = requests.get('https://zenodo.org/api/records/12562673', timeout=60).json(); return Z(12562673, *[f['key'] for f in h['files']])
    h = requests.get(f"https://api.figshare.com/v2/articles/{dict(multi12=32646378, fiqs=28129847)[key]}", timeout=60).json(); return [(f['name'], f"https://ndownloader.figshare.com/files/{f['id']}") for f in h['files'] if f['size'] < 9e9]


def download(key, name, url):
    import requests
    root = f'{TMP}/raw/{key}'; os.makedirs(root, exist_ok=True); f = f'{root}/{name}'
    for t in range(4):
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(f, 'wb') as o:
                    for b in r.iter_content(1 << 22): o.write(b)
            break
        except Exception as e:
            log(key, name, 'attempt', t, repr(e)[:200])
            if t and '403' in repr(e): NOTE.append(f'{key}/{name}: the site refused (403)'); return
            time.sleep(20)
    else: NOTE.append(f'{key}/{name}: not downloaded'); return
    unpack(f)


def unpack(f):
    if not re.search(r'\.(zip|rar|7z|tar|tgz|xz|gz)$', f, re.I): return
    d = re.sub(r'\.\w+$', '', f) + '_x'; os.makedirs(d, exist_ok=True); c = ['unrar', 'x', '-y', '-idq', f, d + '/'] if f.lower().endswith('.rar') else ['7z', 'x', '-y', '-bso0', '-bsp0', f'-o{d}', f]; r = subprocess.run(c, capture_output=True, text=True); os.remove(f)
    if r.returncode: NOTE.append(f'{os.path.basename(f)}: {r.stderr[-200:]}')
    for a, _, fs in os.walk(d):
        for x in fs:
            if re.search(r'\.(zip|rar|7z|tar)$', x, re.I): unpack(os.path.join(a, x))


def frames(f, out, n=10):
    """The sharpest frames of a smartphone video, spread over its length."""
    v = cv2.VideoCapture(f); N = int(v.get(cv2.CAP_PROP_FRAME_COUNT)) or 1; k = 0
    for s in range(n):
        best = None
        for j in range(4):
            v.set(cv2.CAP_PROP_POS_FRAMES, int(N * (s + j / 4) / n)); ok, x = v.read()
            if ok: q = cv2.Laplacian(cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (480, 480)), cv2.CV_32F).var(); best = (q, x) if best is None or q > best[0] else best
        if best is not None: cv2.imwrite(f'{out}/{os.path.basename(f)[:-4]}_{s}.jpg', best[1], [cv2.IMWRITE_JPEG_QUALITY, 95]); k += 1
    return k


SKIP = re.compile(r'mask|annotat|vessel|segment|_seg|label|groundtruth|ground_truth|artery|vein|/av|cup|contour|__macosx|augment', re.I)
def real():
    PARTS, TH, TREE = [], [], {}; attach()
    def keep(key, rec):
        if not rec: NOTE.append(f'{key}: no photos'); return
        d, th = D.process_images(rec, TMP); PARTS.append(d); TH.append(th); log(key, len(d)); NOTE.append({key: len(d)}); save()

    def photos(key, root):
        im = [p for p in sorted(map(str, D.list_images(root)))]; rel = [os.path.relpath(p, root) for p in im]; TREE[key] = pd.Series([os.path.dirname(x) for x in rel]).value_counts().to_dict(); json.dump(TREE, open(f'{OUT}/tree.json', 'w'), indent=1)
        good = [(p, x) for p, x in zip(im, rel) if not SKIP.search('/' + x)]; return [dict(D._rec(p, key, re.sub(r'[^\w\-]+', '_', x.rsplit('.', 1)[0])[-110:] + f'_{i}', x), orig=x) for i, (p, x) in enumerate(good)]
    for key, files in SRC.items():
        try:
            root = f'{TMP}/raw/{key}' if not SMOKE else f'{INPUT}/raw/{key}'
            for name, url in ([] if SMOKE else files or listing(key)):
                download(key, name, url)
                if key == 'rvd':                                            # 26 GB of video: one archive at a time
                    os.makedirs(f'{root}/fr', exist_ok=True); V = [os.path.join(a, x) for a, _, fs in os.walk(root) for x in fs if re.search(r'\.(mp4|avi|mov|mkv)$', x, re.I)]
                    with ProcessPoolExecutor(4) as ex: log('rvd', name, len(V), 'videos', sum(ex.map(frames, V, [f'{root}/fr'] * len(V))), 'frames')
                    [os.remove(x) for x in V]
            for f in D.find_files(root, r'\.(csv|xlsx|xls|txt|json)$') if os.path.isdir(root) else []:
                if os.path.getsize(f) < 3e7: os.makedirs(f'{OUT}/tables/{key}', exist_ok=True); shutil.copy(f, f'{OUT}/tables/{key}/')
            keep(key, photos(key, root)); shutil.rmtree(root, ignore_errors=True) if not SMOKE else None
        except Exception: traceback.print_exc(); NOTE.append(f'{key} failed: {traceback.format_exc()[-300:]}'); save()
    try:
        j = [a for r in ROOTS for a, ds, _ in os.walk(r) if os.path.basename(a) == '1000images']; keep('jsiec', photos('jsiec', j[0])) if j else NOTE.append('jsiec not attached')
    except Exception: traceback.print_exc()
    try:                                                                    # the glaucoma eyes of JustRAIGS, from the original files, and the ten signs
        c = seek(r'^JustRAIGS_Train_labels.*csv$')[0]; t = pd.read_csv(c, low_memory=False); print(t.columns.tolist()); t['Eye ID'] = t['Eye ID'].astype(str); g = t[t['Final Label'] == 'RG']; want = set(g['Eye ID'].str.upper()); by = {}
        for p in seek(r'(?i)^TRAIN\d+\.(jpe?g|png)$'):
            s = os.path.basename(p).rsplit('.', 1)[0].upper()
            if s in want: by[s] = p
        keep('jr_rg', [dict(D._rec(by[e.upper()], 'jr_rg', f'jr_{e}', f'jr_{min(e, str(w)) if str(w).startswith("TRAIN") else e}', '', glaucoma=1), orig=e) for e, w in zip(g['Eye ID'], g['Fellow Eye ID']) if e.upper() in by]); g.to_csv(f'{OUT}/justraigs_signs.csv', index=False)
    except Exception: traceback.print_exc(); NOTE.append('justraigs failed ' + traceback.format_exc()[-300:])
    M, th = pd.concat(PARTS, ignore_index=True), np.concatenate(TH); M['dup'] = M['dup_split'] = ''
    try:
        find = lambda n: seek('^' + re.escape(n) + '$')[0]; L, N = pd.read_csv(find('labels_v6.csv'), low_memory=False), pd.read_csv(find('labels_v7new.csv'), low_memory=False); o = pd.concat([L, N], ignore_index=True); n = len(o); t0 = np.concatenate([np.load(find('thumbs_v6.npy')), np.load(find('thumbs_v7new.npy'))]); assert len(t0) == n
        ph = np.concatenate([o.phash.values, M.phash.values]).astype(np.int64).view(np.uint64); d, ds = M.dup.values.copy(), M.dup_split.values.copy()
        for a, b in D.find_duplicates(ph, np.concatenate([t0, th]).astype(np.float16)):
            a, b = min(a, b), max(a, b)
            if b < n: continue
            i = b - n
            if a < n: d[i], ds[i] = str(o.image_id.iloc[a]), str(o.split.iloc[a])
            elif not d[i]: d[i], ds[i] = str(M.image_id.iloc[a - n]), 'new'
        M['dup'], M['dup_split'] = d, ds
    except Exception: traceback.print_exc(); NOTE.append('copy check failed ' + traceback.format_exc()[-300:])
    M['size_ok'] = [os.path.exists(f'{TMP}/{p}') for p in M.path]; M.to_csv(f'{OUT}/labels_v7.csv', index=False); np.save(f'{OUT}/thumbs_v7.npy', th); s = M.assign(new=M.dup == '', test=M.dup_split.astype(str).str.startswith('test')).groupby('dataset').agg(photos=('path', 'size'), new=('new', 'sum'), copies_of_our_tests=('test', 'sum')); print(s.to_string()); NOTE.append(s.reset_index().to_dict('records')); save()
    with tarfile.open(f'{OUT}/img_v7.tar', 'w') as tar:
        for p in M.path: tar.add(f'{TMP}/{p}', arcname=p)
    log('ALL DONE real', len(M), round(os.path.getsize(f'{OUT}/img_v7.tar') / 1e9, 2), 'GB')


try: (real if PLAN == 'real' else synthetic)()
finally: save(); print(json.dumps(NOTE, indent=0, default=str)[:6000], flush=True); log('FINISHED', PLAN)
