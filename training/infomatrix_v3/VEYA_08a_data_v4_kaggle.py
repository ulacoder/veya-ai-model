# VEYA 08a: dataset v4 = dataset v2 (125 760 images, split unchanged) + new public sources.
# New: JustRAIGS (EyePACS glaucoma, 101k, labels by 2-3 graders), DeepDRiD (DR, CC BY-SA),
#      eye-diseases-classification + cataractdataset (extra cataract / glaucoma photos).
# Run on Kaggle, CPU is enough (no GPU quota). Attach as inputs: the 6 v2 datasets (data_prep.SOURCES),
# the 4 new ones (data_prep.SOURCES_V4) and mahajantm/justraigs-with-paths (JustRAIGS labels csv).
# Save Version -> Save & Run All. Output (/kaggle/working/v4): labels_v4.csv, img_new.tar (+ img_v2.tar if it fits).
import os, sys, glob, time, tarfile, subprocess, shutil
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'kagglehub'], check=True)
if not os.path.exists('/tmp/vr'):
    subprocess.run(['git', 'clone', '--depth', '1', '-b', 'data-v4-08.12',
                    'https://github.com/ulacoder/veya-ai-model.git', '/tmp/vr'], check=True)
sys.path.insert(0, '/tmp/vr/training/veya_v2')
import data_prep as D
import pandas as pd

DATA, PARTS, OUT = '/tmp/veya_data', '/tmp/veya_parts', '/kaggle/working/v4'
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
print('inputs:', sorted(os.listdir('/kaggle/input')), flush=True)

# 1) v2 exactly as before (same sources, same deterministic patient split)
L2 = D.run_all(work_dir=DATA, drive_dir=PARTS, delete_raw=False)
for t in glob.glob(f'{PARTS}/parts/*.tar'):
    os.remove(t)
print(f'v2 rebuilt: {len(L2)} images, {(time.time()-t0)/60:.0f} min', flush=True)

# 2) new sources -> same 512 px crop + fingerprints
D.process_v4_sources(DATA, PARTS)
print(f'v4 sources processed, {(time.time()-t0)/60:.0f} min', flush=True)

# 3) merge, keep the v2 split, split new rows by patient
L4 = D.build_labels_v4(PARTS)
L4.to_csv(f'{OUT}/labels_v4.csv', index=False)
for k in list(D.SOURCES) + list(D.SOURCES_V4):
    c = f'{PARTS}/parts/{k}.csv'
    if os.path.exists(c):
        shutil.copy(c, f'{OUT}/parts_{k}.csv')

# 4) images: new rows always; v2 rows only if the output stays under Kaggle's 20 GB limit
def size_of(paths):
    return sum(os.path.getsize(os.path.join(DATA, p)) for p in paths)
new_paths = L4.loc[L4.version == 'v4', 'path'].tolist()
old_paths = L4.loc[L4.version == 'v2', 'path'].tolist()
sn, so = size_of(new_paths), size_of(old_paths)
print(f'images: new {len(new_paths)} = {sn/1e9:.1f} GB, v2 {len(old_paths)} = {so/1e9:.1f} GB', flush=True)
def write_tar(name, paths):
    with tarfile.open(f'{OUT}/{name}', 'w') as tar:
        for p in paths:
            tar.add(os.path.join(DATA, p), arcname=p)
write_tar('img_new.tar', new_paths)
if sn + so < 19.0e9:
    write_tar('img_v2.tar', old_paths)
    print('img_v2.tar written: training can skip the v2 rebuild')
else:
    print('v2 images NOT written (size limit): training rebuilds v2 with data_prep.run_all')
print(f'DONE 08a in {(time.time()-t0)/60:.0f} min')
