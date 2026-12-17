# VEYA 08a6: dataset v6 = dataset v5 (236k images, split unchanged) + 5 public sources (17.12.2026).
# New for training: Chákṣu train part (India, 3 cameras incl. Remidio Fundus-on-Phone, 5-expert glaucoma decision),
#                   HYGD (Israel, gold-standard glaucoma), RFMiD (India, 3 cameras, DR).
# New EXTERNAL tests (never trained on): Chákṣu test part (by camera, Remidio = smartphone-based) and
#                   BrG Brazil Glaucoma (smartphone + PanOptic, CC BY-NC, used for evaluation only).
# Kaggle, CPU. Attach: outputs of "VEYA 08a data v4" and "VEYA 08a5 data v5" + the datasets in data_prep.SOURCES_V6.
# Output (/kaggle/working/v6): labels_v6.csv, img_v6.tar (only the new images), thumbs_v6.npy, samples_v6.jpg.
import os, sys, glob, time, tarfile, subprocess, shutil
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'kagglehub'], check=True)
if not os.path.exists('/tmp/vr'):
    subprocess.run(['git', 'clone', '--depth', '1', '-b', 'data-v4-08.12',
                    'https://github.com/ulacoder/veya-ai-model.git', '/tmp/vr'], check=True)
sys.path.insert(0, '/tmp/vr/training/veya_v2')
import data_prep as D
import numpy as np
import pandas as pd
import cv2

DATA, PARTS, OUT = '/tmp/veya_data', '/tmp/veya_parts', '/kaggle/working/v6'
os.makedirs(DATA, exist_ok=True); os.makedirs(OUT, exist_ok=True)
t0 = time.time()
log = lambda *a: print(f'[{(time.time()-t0)/60:4.0f} min]', *a, flush=True)
lab = glob.glob('/kaggle/input/**/labels_v5.csv', recursive=True)[0]
for p in sorted(glob.glob('/kaggle/input/**/img_*.tar', recursive=True)):
    with tarfile.open(p) as tar:
        tar.extractall(DATA)
    log('extracted', os.path.basename(p))
L5 = pd.read_csv(lab, low_memory=False)
miss = [p for p in L5.path if not os.path.exists(os.path.join(DATA, p))]
log('labels_v5:', len(L5), '| missing images:', len(miss))
assert len(miss) < 50, miss[:10]

D.process_sources(D.SOURCES_V6, DATA, PARTS)
log('v6 sources processed')
for k in D.SOURCES_V6:
    c = f'{PARTS}/parts/{k}.csv'
    if os.path.exists(c):
        d = pd.read_csv(c)
        print(k, len(d), d.groupby('subset')[['dr', 'glaucoma', 'cataract']].agg(lambda s: f'{(s == 1).sum()}/{(s >= 0).sum()}').to_dict(), flush=True)
        shutil.copy(c, f'{OUT}/parts_{k}.csv')

th = D.thumbs_from_images(L5['path'].tolist(), DATA)
log('v5 thumbnails recomputed')
L6 = D.merge_new_sources(L5, th, PARTS, list(D.SOURCES_V6), 'v6',
                         external_prefixes=D.V6_EXTERNAL_SUBSET_PREFIXES)
L6.to_csv(f'{OUT}/labels_v6.csv', index=False)
new = L6[L6.version == 'v6']
print('\nNEW ROWS by split x subset:\n', new.groupby(['subset', 'split']).size().unstack(1).fillna(0).astype(int), flush=True)
print('\nexternal glaucoma (positives/labelled):',
      new[new.split == 'test_ext'].groupby('subset').glaucoma.agg(lambda s: f'{(s == 1).sum()}/{(s >= 0).sum()}').to_dict())

# all thumbnails (old + new rows kept) so the next merge does not need to recompute them
th_new = D.thumbs_from_images(new['path'].tolist(), DATA)
np.save(f'{OUT}/thumbs_v6.npy', np.concatenate([th, th_new]).astype(np.float16))

with tarfile.open(f'{OUT}/img_v6.tar', 'w') as tar:
    for p in new['path']:
        tar.add(os.path.join(DATA, p), arcname=p)
log(f'img_v6.tar: {len(new)} images')

# a look at what each new source looks like after cropping (6 per subset)
tiles = []
for sub, g in new.groupby('subset'):
    row = [cv2.resize(cv2.imread(os.path.join(DATA, p)), (192, 192)) for p in g.sample(min(6, len(g)), random_state=0).path]
    row += [np.zeros((192, 192, 3), np.uint8)] * (6 - len(row))
    strip = np.concatenate(row, 1)
    cv2.putText(strip, sub, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    tiles.append(strip)
cv2.imwrite(f'{OUT}/samples_v6.jpg', np.concatenate(tiles, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])
log('DONE 08a6')
