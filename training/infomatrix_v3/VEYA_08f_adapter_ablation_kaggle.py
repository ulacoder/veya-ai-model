# VEYA 08f: does training with a smartphone-adapter simulation help? Ablation on dataset v5 (236k images).
# GPU0: EfficientNetV2-S with the adapter simulation (VEYA_ADAPTER_AUG=0.5)  -> effv2s_ad
# GPU1: the same EfficientNetV2-S without it                                  -> effv2s_v5
# Both are evaluated on val/test/test_ext and on the same images passed through a FIXED adapter simulation
# (test_ad, test_ext_ad). The 08b models (v4) also get test_ad / test_ext_ad predictions for comparison.
# Kaggle, GPU T4 x2, Internet ON. Attach outputs of "VEYA 08a data v4", "VEYA 08a5 data v5", "VEYA 08b train v4".
# Time cap ~7.5 h so the weekly GPU quota is not used up.
import os, sys, glob, time, tarfile, subprocess, shutil, json
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'timm', 'kagglehub'], check=True)
if not os.path.exists('/tmp/vr'):
    subprocess.run(['git', 'clone', '--depth', '1', '-b', 'data-v4-08.12',
                    'https://github.com/ulacoder/veya-ai-model.git', '/tmp/vr'], check=True)
sys.path.insert(0, '/tmp/vr/training/veya_v2')
import pandas as pd
DATA, PARTS, OUT = '/tmp/veya_data', '/tmp/veya_parts', '/kaggle/working/veya_out'
os.makedirs(DATA, exist_ok=True); os.makedirs(OUT, exist_ok=True)
T0 = time.time()
labs = glob.glob('/kaggle/input/**/labels_v5.csv', recursive=True) or glob.glob('/kaggle/input/**/labels_v4.csv', recursive=True)
lab = labs[0]
print('labels:', lab, flush=True)
tars = sorted(glob.glob('/kaggle/input/**/img_*.tar', recursive=True))
for p in tars:
    with tarfile.open(p) as tar:
        tar.extractall(DATA)
    print('extracted', os.path.basename(p), f'{(time.time()-T0)/60:.0f} min', flush=True)
if not any(p.endswith('img_v2.tar') for p in tars):
    import data_prep as D
    D.run_all(work_dir=DATA, drive_dir=PARTS, delete_raw=False)
L = pd.read_csv(lab, low_memory=False)
miss = [p for p in L.path if not os.path.exists(os.path.join(DATA, p))]
print('labels:', len(L), L.groupby(['version', 'split']).size().to_dict(), '| missing images:', len(miss), flush=True)
assert len(miss) < 50, miss[:10]
L = L[~L.path.isin(miss)]
L.to_csv(f'{DATA}/labels.csv', index=False)
shutil.copy(lab, f'{OUT}/' + os.path.basename(lab))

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
left = min(6.4, 11.3 - (time.time() - T0) / 3600)  # cap: keep weekly GPU quota

def chain(gpu, jobs, log, aug):
    cmd = ' && '.join(f'python /tmp/run_one.py {k} {h:.2f}' for k, h in jobs)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), VEYA_ADAPTER_AUG=str(aug))
    return subprocess.Popen(['bash', '-c', cmd], env=env, stdout=open(log, 'w'), stderr=subprocess.STDOUT)

p0 = chain(0, [('effv2s_ad', left - 0.6)], f'{OUT}/log_gpu0.txt', 0.5)
p1 = chain(1, [('effv2s_v5', left - 0.6)], f'{OUT}/log_gpu1.txt', 0)
while p0.poll() is None or p1.poll() is None:
    time.sleep(600)
    for g in (0, 1):
        tail = open(f'{OUT}/log_gpu{g}.txt', errors='ignore').read().replace('\r', '\n').splitlines()
        ep = [x for x in tail if 'epoch' in x or 'score' in x][-2:]
        print(f'[{(time.time()-T0)/3600:.1f} h] gpu{g}:', ' | '.join(ep)[-400:], flush=True)
for g in (0, 1):
    print(f'--- gpu{g} tail ---')
    print('\n'.join(open(f'{OUT}/log_gpu{g}.txt', errors='ignore').read().replace('\r', '\n').splitlines()[-25:]))

# 08b models (trained on v4, no adapter simulation) on the same simulated-adapter images
OLD = r"""
import sys, glob, numpy as np, pandas as pd, torch
sys.path.insert(0, "/tmp/vr/training/veya_v2")
import train as T
df = pd.read_csv("/tmp/veya_data/labels.csv")
for key in ["effv2s", "convnext", "vit"]:
    f = glob.glob(f"/kaggle/input/**/models/{key}/best.pt", recursive=True)
    if not f: continue
    ck = torch.load(f[0], map_location="cpu", weights_only=False)
    m = T.build_model(key, pretrained=False); m.load_state_dict(ck["model"]); m.cuda()
    for sp in ["test_ad", "test_ext_ad"]:
        d = df[df.split == sp[:-3]].reset_index(drop=True)
        r = T.predict(m, d, "/tmp/veya_data", ck["cfg"]["size"], bs=32, tta=True, device="cuda", return_emb=False, sim_seed=20261209)
        np.savez_compressed(f"/kaggle/working/veya_out/preds/{key}_{sp}.npz", image_id=d["image_id"].values, **r)
        met = T.compute_metrics(r, d[T.HEADS].values)
        print(f"[{key} v4] {sp}: " + ", ".join(f"{k}={v:.4f}" for k, v in met.items()), flush=True)
"""
open('/tmp/old_ad.py', 'w').write(OLD)
try:
    subprocess.run([sys.executable, '-u', '/tmp/old_ad.py'], timeout=2400, check=False)
except subprocess.TimeoutExpired:
    print('TIMEOUT old models on adapter simulation', flush=True)
print(f'DONE 08f in {(time.time()-T0)/3600:.1f} h')
