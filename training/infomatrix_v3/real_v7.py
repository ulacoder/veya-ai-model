"""One table of all real training photos for 09 and 08u plan l: data v6, the clinics of 08q, and the new open photos of 08z.

What is repaired here. In v6 every sick EyePACS eye came from SMDG, which had cut and resized its photos in its own way, and
every healthy one from JustRAIGS. A network could tell them apart without looking at the optic disc. Now the sick eyes are the
original JustRAIGS files, prepared like the healthy ones, and the SMDG copies leave the training.
"""
import hashlib
import re

import numpy as np
import pandas as pd

HEADS = ['dr_grade', 'dr', 'glaucoma', 'cataract']
SIGNS = ['ANRS', 'ANRI', 'RNFLDS', 'RNFLDI', 'BCLVS', 'BCLVI', 'NVT', 'DH', 'LD', 'LC']      # the ten signs of JustRAIGS, in its own short names
bucket = lambda s, salt='08u': int(hashlib.md5(f'{salt}-{s}'.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def clinics(N):
    """Bangladesh and Morocco from 08q: 60% of the patients train, 10% validate, 30% stay a test. Exactly as in 08u."""
    N = N.copy(); f = N.dataset == 'fd3611'; N['pat'] = np.where(f, N.image_id.astype(str).str.extract(r'(\d+)_(?:le?f?t|right)')[0].fillna(N.image_id), N.patient.astype(str))
    u = np.array([bucket(f'{a}|{b}') for a, b in zip(N.dataset, N.pat)]); N['use'] = np.where(N.dataset == 'pydr', 'held', np.where(u < .6, 'train', np.where(u < .7, 'val', 'held')))
    A = N[(N.use != 'held') & (~f | N.cls.isin(['dr', 'normal']))].copy(); fa = A.dataset == 'fd3611'
    A['dr'] = np.where(fa, (A.cls == 'dr').astype(int), (A.dr_grade >= 1).astype(int)); A.loc[fa, 'dr_grade'] = -1; A['glaucoma'] = A['cataract'] = -1; A['split'] = A.use; A['version'] = 'u'; A['subset'] = A.dataset
    return A


def justraigs(M, S, L):
    """The sick eyes of JustRAIGS from the original files, with the mean opinion of the graders about each sign."""
    J = M[M.dataset == 'jr_rg'].copy()
    if not len(J): return J
    J['patient'] = J.patient.astype(str).str.replace('jr_rg/', 'justraigs/', regex=False); J['glaucoma'] = 1; J['dataset'] = J['subset'] = 'justraigs'
    old = dict(zip(L.image_id.astype(str), L.split)); pat = L[L.dataset == 'justraigs'].groupby(L.patient.astype(str)).split.first().to_dict()

    def split(copy, patient):
        s = {x for x in (old.get(str(copy)), pat.get(patient)) if isinstance(x, str)}; rest = s - {'train'}      # what was held out stays held out
        return sorted(rest)[-1] if rest else 'train' if s else 'train' if (u := bucket(patient, '09')) < .8 else 'val' if u < .9 else 'test'
    J['split'] = [split(a, b) for a, b in zip(J.dup, J.patient)]
    if S is not None and len(S):
        S = S.copy(); S['key'] = 'jr_rg/jr_' + S['Eye ID'].astype(str); S = S.drop_duplicates('key').set_index('key')
        for s in SIGNS:
            c = [x for x in S.columns if re.fullmatch(rf'G\d\s*{s}', str(x).strip())]
            J[s] = J.image_id.map(S[c].apply(pd.to_numeric, errors='coerce').mean(axis=1)).fillna(-1).values if c else -1.
    return J


def folder_class(x):
    """Diagnosis from the folder a photo lay in. None: not one of ours, or not certain."""
    for p in reversed(str(x).split('/')[:-1]):
        s = re.sub(r'[_\-.]+', ' ', p.lower()).strip()
        if re.search(r'\b(non|no|without)\b.*(glauc)', s): return 'no glaucoma'
        if re.search(r'glauc|\bgon\b|\bpoag\b', s): return 'glaucoma'
        if re.search(r'\bdr\b|diabetic retinopathy|\bn?pdr\b|moderate|proliferative|severe|\bmild\b', s): return 'dr'
        if re.search(r'cataract', s): return 'cataract'
        if re.search(r'\b(normal|healthy|non disease)\b', s): return 'normal'
    return None


RULES = {}                                                    # data set -> function(rows, tables) -> rows with labels; filled in below


def new_photos(M, L):
    """Photos that we did not have. Copies of our own photos are dropped, and a set is used only if there is a rule for it."""
    M = M[(M.dataset != 'jr_rg') & (M.dup.fillna('') == '') & M.size_ok.astype(bool)]; out = []
    for k, d in M.groupby('dataset'):
        if k not in RULES: continue
        d = RULES[k](d.copy()); d = d[(d[HEADS] >= 0).any(axis=1)]; u = np.array([bucket(p, '09') for p in d.patient.astype(str)]); d['split'] = np.where(u < .85, 'train', 'val'); d['subset'] = d.dataset; out.append(d)
    return pd.concat(out) if out else M.iloc[:0]


def training_table(L, N, M=None, S=None):
    L = L.copy(); L['image_id'] = L.image_id.astype(str); note = [f'v6: {len(L)}']; P = [L, clinics(N)]; note.append(f'clinics of 08q: {len(P[1])}')
    if M is not None:
        M = M.copy(); M['dup'] = M.dup.fillna('').astype(str); J = justraigs(M, S, L)
        if len(J):
            gone = (L.subset.astype(str) == 'smdg:EyePACS-Glaucoma') & L.split.isin(['train', 'val']); P[0] = L[~gone]; P.append(J); note.append(f'EyePACS eyes with glaucoma: {len(J)} original files ({J.split.value_counts().to_dict()}) instead of {int(gone.sum())} of SMDG')
        P.append(new_photos(M, L)); note.append(f'new photos: {P[-1].groupby("dataset").size().to_dict()}')
    X = pd.concat([p for p in P if len(p)], ignore_index=True)
    for h in HEADS: X[h] = X[h].fillna(-1).astype(int)
    X['src'] = np.where(X.dataset.isin(['smdg', 'chaksu']), X.subset.astype(str), X.dataset.astype(str))
    for s in SIGNS:
        X[s] = X[s] if s in X else np.nan; X[s] = X[s].where(X[s].notna(), np.where((X.dataset == 'justraigs') & (X.glaucoma == 0), 0., -1.)).astype(float)
    same = X[X.split == 'train'].patient.isin(X[X.split != 'train'].patient.dropna()); note.append(f'patients on both sides: {int(same.sum())} photos'); drop = same[same].index
    return X.drop(index=drop).reset_index(drop=True), note
