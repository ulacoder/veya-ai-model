# VEYA 08c: RETFound-DINOv2 (YukunZhou/RETFound_dinov2_meh, advice of Yukun Zhou, 08.12.2026) on dataset v4.
# Same data as 08b. GPU0: 448 px, GPU1: 224 px -> answers "does a larger input help small DR lesions?".
# Kaggle, GPU T4 x2, Internet ON, secret HF_TOKEN (access to RETFound_dinov2_meh must be granted on Hugging Face).
# Attach: output of "VEYA 08a data v4". Save Version -> Save & Run All (background, 12 h).
import os, sys, glob, time, tarfile, subprocess, shutil, json
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'timm', 'kagglehub'], check=True)
if not os.path.exists('/tmp/vr'):
    subprocess.run(['git', 'clone', '--depth', '1', '-b', 'data-v4-08.12',
                    'https://github.com/ulacoder/veya-ai-model.git', '/tmp/vr'], check=True)
sys.path.insert(0, '/tmp/vr/training/veya_v2')
import pandas as pd
try:
    from kaggle_secrets import UserSecretsClient
    os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
    print('HF_TOKEN: ok', flush=True)
except Exception as e:
    print('HF_TOKEN missing:', type(e).__name__, flush=True)

DATA, PARTS, OUT = '/tmp/veya_data', '/tmp/veya_parts', '/kaggle/working/veya_out'
os.makedirs(DATA, exist_ok=True); os.makedirs(OUT, exist_ok=True)
T0 = time.time()
lab = glob.glob('/kaggle/input/**/labels_v4.csv', recursive=True)[0]
src = os.path.dirname(lab)
for t in ('img_new.tar', 'img_v2.tar'):
    p = os.path.join(src, t)
    if os.path.exists(p):
        with tarfile.open(p) as tar:
            tar.extractall(DATA)
        print('extracted', t, f'{(time.time()-T0)/60:.0f} min', flush=True)
if not os.path.exists(os.path.join(src, 'img_v2.tar')):
    import data_prep as D
    D.run_all(work_dir=DATA, drive_dir=PARTS, delete_raw=False)
L = pd.read_csv(lab)
miss = [p for p in L.path if not os.path.exists(os.path.join(DATA, p))]
print('labels_v4:', len(L), L.groupby(['version', 'split']).size().to_dict(), '| missing images:', len(miss), flush=True)
assert len(miss) < 50, miss[:10]
L = L[~L.path.isin(miss)]
L.to_csv(f'{DATA}/labels.csv', index=False)
shutil.copy(lab, f'{OUT}/labels_v4.csv')

RUN = r'''
import sys, json; sys.path.insert(0, "/tmp/vr/training/veya_v2")
import train as T
key, hours = sys.argv[1], float(sys.argv[2])
T.train_model(key, data_dir="/tmp/veya_data", drive_dir="/kaggle/working/veya_out", workers=2,
              ckpt_minutes=45, max_hours=hours)
T.export_predictions(key, data_dir="/tmp/veya_data", drive_dir="/kaggle/working/veya_out", workers=2)
h = json.load(open(f"/kaggle/working/veya_out/models/{key}/history.json"))
b = max(h, key=lambda m: m["score"])
print("BEST", key, b["epoch"], {k: round(v, 4) for k, v in b.items() if isinstance(v, float)}, flush=True)
'''
open('/tmp/run_one.py', 'w').write(RUN)
left = 11.3 - (time.time() - T0) / 3600          # Kaggle session = 12 h

def chain(gpu, jobs, log):
    cmd = ' && '.join(f'python /tmp/run_one.py {k} {h:.2f}' for k, h in jobs)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    return subprocess.Popen(['bash', '-c', cmd], env=env, stdout=open(log, 'w'), stderr=subprocess.STDOUT)

p0 = chain(0, [('rfdino448', left - 0.6)], f'{OUT}/log_gpu0.txt')
p1 = chain(1, [('rfdino224', left - 0.6)], f'{OUT}/log_gpu1.txt')
while p0.poll() is None or p1.poll() is None:
    time.sleep(600)
    for g in (0, 1):
        tail = open(f'{OUT}/log_gpu{g}.txt', errors='ignore').read().replace('\r', '\n').splitlines()
        ep = [x for x in tail if 'epoch' in x and '=' in x and 'it/s' not in x][-2:]
        print(f'[{(time.time()-T0)/3600:.1f} h] gpu{g}:', ' | '.join(ep)[-400:], flush=True)
for g in (0, 1):
    print(f'--- gpu{g} tail ---')
    print('\n'.join(open(f'{OUT}/log_gpu{g}.txt', errors='ignore').read().replace('\r', '\n').splitlines()[-25:]))
print(f'DONE 08c in {(time.time()-T0)/3600:.1f} h')
