# VEYA 08i: ConvNeXt and ViT for the smartphone adapter, on dataset v6 (v5 + Chákṣu, HYGD, RFMiD).
# 08f showed the adapter simulation saves EfficientNetV2-S on adapter-like images (DR AUC 0.81 -> 0.91, glaucoma
# 0.75 -> 0.97), while ConvNeXt and ViT trained without it fall to 0.69 / 0.81. Here both are fine-tuned from their
# 08b weights with the simulation on (VEYA_ADAPTER_AUG=0.5):
#   GPU0: convnext_ad      GPU1: vit_ad
# After training: predictions of the new models on val / test / test_ext (+ the same images through a fixed
# adapter simulation), and predictions of ALL older models (effv2s, convnext, vit from 08b; effv2s_ad, effv2s_v5 from
# 08f) on the rows that are new in v6, so every ensemble can be scored on the new external smartphone tests
# (Chákṣu test part by camera, Brazil Glaucoma).
# Kaggle, GPU T4 x2, Internet ON. Attach outputs of 08a, 08a5, 08a6, 08b, 08f. Time cap ~7 h (weekly GPU quota).
import os, sys, glob, time, tarfile, subprocess, shutil, json
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'timm', 'kagglehub'], check=True)
if not os.path.exists('/tmp/vr'):
    subprocess.run(['git', 'clone', '--depth', '1', '-b', 'data-v4-08.12',
                    'https://github.com/ulacoder/veya-ai-model.git', '/tmp/vr'], check=True)
sys.path.insert(0, '/tmp/vr/training/veya_v2')
import pandas as pd
DATA, OUT = '/tmp/veya_data', '/kaggle/working/veya_out'
os.makedirs(DATA, exist_ok=True); os.makedirs(f'{OUT}/preds', exist_ok=True)
T0 = time.time()
log = lambda *a: print(f'[{(time.time()-T0)/3600:.2f} h]', *a, flush=True)
lab = glob.glob('/kaggle/input/**/labels_v6.csv', recursive=True)[0]
for p in sorted(glob.glob('/kaggle/input/**/img_*.tar', recursive=True)):
    with tarfile.open(p) as tar:
        tar.extractall(DATA)
    log('extracted', os.path.basename(p))
L = pd.read_csv(lab, low_memory=False)
miss = [p for p in L.path if not os.path.exists(os.path.join(DATA, p))]
log('labels_v6:', len(L), L.groupby(['version', 'split']).size().to_dict(), '| missing images:', len(miss))
assert len(miss) < 50, miss[:10]
L = L[~L.path.isin(miss)]
L.to_csv(f'{DATA}/labels.csv', index=False)
shutil.copy(lab, f'{OUT}/labels_v6.csv')


def ckpt(key):
    f = [x for x in glob.glob(f'/kaggle/input/**/models/{key}/best.pt', recursive=True)]
    return f[0] if f else ''


RUN = r'''
import sys, json; sys.path.insert(0, "/tmp/vr/training/veya_v2")
import train as T
key, hours = sys.argv[1], float(sys.argv[2])
T.train_model(key, data_dir="/tmp/veya_data", drive_dir="/kaggle/working/veya_out", workers=2,
              ckpt_minutes=45, max_hours=hours)
T.export_predictions(key, data_dir="/tmp/veya_data", drive_dir="/kaggle/working/veya_out", workers=2,
                     splits=("val", "test", "test_ext", "test_ad", "test_ext_ad"))
h = json.load(open(f"/kaggle/working/veya_out/models/{key}/history.json"))
b = max(h, key=lambda m: m["score"])
print("BEST", key, b["epoch"], {k: round(v, 4) for k, v in b.items() if isinstance(v, float)}, flush=True)
'''
open('/tmp/run_one.py', 'w').write(RUN)
left = min(6.0, 11.3 - (time.time() - T0) / 3600)


def chain(gpu, key, init, hours, log_path):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), VEYA_ADAPTER_AUG='0.5', VEYA_INIT_FROM=init)
    return subprocess.Popen(['python', '/tmp/run_one.py', key, f'{hours:.2f}'], env=env,
                            stdout=open(log_path, 'w'), stderr=subprocess.STDOUT)


log('init convnext_ad from', ckpt('convnext'), '| vit_ad from', ckpt('vit'))
p0 = chain(0, 'convnext_ad', ckpt('convnext'), left - 0.75, f'{OUT}/log_gpu0.txt')
p1 = chain(1, 'vit_ad', ckpt('vit'), left - 0.75, f'{OUT}/log_gpu1.txt')
while p0.poll() is None or p1.poll() is None:
    time.sleep(600)
    for g in (0, 1):
        tail = open(f'{OUT}/log_gpu{g}.txt', errors='ignore').read().replace('\r', '\n').splitlines()
        ep = [x for x in tail if 'epoch' in x or 'score' in x or 'init' in x][-2:]
        log(f'gpu{g}:', ' | '.join(ep)[-400:])
for g in (0, 1):
    print(f'--- gpu{g} tail ---')
    print('\n'.join(open(f'{OUT}/log_gpu{g}.txt', errors='ignore').read().replace('\r', '\n').splitlines()[-25:]))

# older models on the rows that are new in v6 (their v5-row predictions already exist in 08e / 08f outputs)
OLD = r"""
import sys, glob, numpy as np, pandas as pd, torch
sys.path.insert(0, "/tmp/vr/training/veya_v2")
import train as T
df = pd.read_csv("/tmp/veya_data/labels.csv", low_memory=False)
gpu = int(sys.argv[1]); keys = sys.argv[2].split(",")
for key in keys:
    f = glob.glob(f"/kaggle/input/**/models/{key}/best.pt", recursive=True)
    if not f:
        print("no checkpoint", key, flush=True); continue
    ck = torch.load(f[0], map_location="cpu", weights_only=False)
    m = T.build_model(key, pretrained=False); m.load_state_dict(ck["model"]); m.cuda()
    for sp in ["val", "test", "test_ext", "test_ad", "test_ext_ad"]:
        base = sp[:-3] if sp.endswith("_ad") else sp
        d = df[(df.split == base) & (df.version == "v6")].reset_index(drop=True)
        if not len(d): continue
        r = T.predict(m, d, "/tmp/veya_data", ck["cfg"]["size"], bs=32, tta=True, device="cuda", return_emb=False,
                      sim_seed=20261209 if sp.endswith("_ad") else None)
        np.savez_compressed(f"/kaggle/working/veya_out/preds/{key}_{sp}_v6new.npz", image_id=d["image_id"].values, **r)
        met = T.compute_metrics(r, d[T.HEADS].values)
        print(f"[{key}] {sp} new v6 rows ({len(d)}): " + ", ".join(f"{k}={v:.4f}" for k, v in met.items()), flush=True)
"""
open('/tmp/old_v6.py', 'w').write(OLD)
procs = [subprocess.Popen([sys.executable, '-u', '/tmp/old_v6.py', '0', 'effv2s_ad,effv2s,convnext'],
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES='0')),
         subprocess.Popen([sys.executable, '-u', '/tmp/old_v6.py', '0', 'effv2s_v5,vit'],
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES='1'))]
for p in procs:
    try:
        p.wait(timeout=3000)
    except subprocess.TimeoutExpired:
        p.kill(); print('TIMEOUT old models on v6 rows', flush=True)
log('DONE 08i')
