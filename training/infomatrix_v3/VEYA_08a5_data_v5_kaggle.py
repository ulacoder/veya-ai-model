# VEYA 08a5: dataset v5 = dataset v4 (222 416 images, split unchanged) + 5 more public sources.
# New: Messidor-2 (France, DR grades adjudicated by 3 retina specialists), DRTiD (China, DR, two fields per eye),
#      LAG (China, Beijing Tongren, glaucoma), ACRIMA (Spain, glaucoma),
#      Eye Disease Image Dataset (Bangladesh, Original_Dataset: DR / glaucoma / healthy).
# Kaggle, CPU (no GPU quota). Attach: output of "VEYA 08a data v4" + the datasets in data_prep.SOURCES_V5
# + google-brain/messidor2-dr-grades. Save Version -> Save & Run All.
# Output (/kaggle/working/v5): labels_v5.csv, img_v5.tar (only the new images; v4 images stay in the 08a output).
import os, sys, glob, time, tarfile, subprocess, shutil
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'kagglehub'], check=True)
if not os.path.exists('/tmp/vr'):
    subprocess.run(['git', 'clone', '--depth', '1', '-b', 'data-v4-08.12',
                    'https://github.com/ulacoder/veya-ai-model.git', '/tmp/vr'], check=True)
sys.path.insert(0, '/tmp/vr/training/veya_v2')
import data_prep as D
import numpy as np
import pandas as pd

DATA, PARTS, OUT = '/tmp/veya_data', '/tmp/veya_parts', '/kaggle/working/v5'
os.makedirs(DATA, exist_ok=True); os.makedirs(OUT, exist_ok=True)
t0 = time.time()
lab = glob.glob('/kaggle/input/**/labels_v4.csv', recursive=True)[0]
src = os.path.dirname(lab)
for t in ('img_new.tar', 'img_v2.tar'):
    with tarfile.open(os.path.join(src, t)) as tar:
        tar.extractall(DATA)
    print('extracted', t, f'{(time.time()-t0)/60:.0f} min', flush=True)
L4 = pd.read_csv(lab, low_memory=False)
print('labels_v4:', len(L4), flush=True)

D.process_sources(D.SOURCES_V5, DATA, PARTS)
print(f'v5 sources processed, {(time.time()-t0)/60:.0f} min', flush=True)

th = D.thumbs_from_images(L4['path'].tolist(), DATA)
print(f'v4 thumbnails recomputed, {(time.time()-t0)/60:.0f} min', flush=True)
L5 = D.merge_new_sources(L4, th, PARTS, list(D.SOURCES_V5), 'v5')
L5.to_csv(f'{OUT}/labels_v5.csv', index=False)
for k in D.SOURCES_V5:
    c = f'{PARTS}/parts/{k}.csv'
    if os.path.exists(c):
        shutil.copy(c, f'{OUT}/parts_{k}.csv')
new_paths = L5.loc[L5.version == 'v5', 'path'].tolist()
with tarfile.open(f'{OUT}/img_v5.tar', 'w') as tar:
    for p in new_paths:
        tar.add(os.path.join(DATA, p), arcname=p)
print(f'img_v5.tar: {len(new_paths)} images')
print(f'DONE 08a5 in {(time.time()-t0)/60:.0f} min')
