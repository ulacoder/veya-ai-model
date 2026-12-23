"""Adapter video -> the best retina frames, cleaned from the lens reflections.

python tools/adapter_video.py eye.mp4 --empty dark.mp4 --gate quality_gate_v2.onnx --out out_dir
  --empty  3-5 s of the same adapter over dark cloth, no eye, same camera settings (a video, or a png made earlier).
           Default: training/assets/adapter_empty_a.png (the prototype of December 2026).
Writes the best frames (before | after), empty.png and report.json. The quality score only says whether a frame is fit to be
shown to the AI; it is not a diagnosis.
"""
import argparse, json, os, sys
import cv2
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import adapter_frame as A

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
MEAN, STD = np.array([.485, .456, .406]) * 255, np.array([.229, .224, .225]) * 255


def frames(path, limit=900):
    c, out = cv2.VideoCapture(path), []
    step = max(1, int(np.ceil(c.get(cv2.CAP_PROP_FRAME_COUNT) / limit)))
    k = 0
    while True:
        ok, f = c.read()
        if not ok:
            return out
        if k % step == 0:
            out.append((k, cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
        k += 1


def crops(path):
    F = frames(path)
    C = A.steady_circles([A.lens_circle(f) for _, f in F]) if F else []
    return [(k, A.crop_lens(f, c)) for (k, f), c in zip(F, C) if c is not None], len(F)


def empty_frame(path):
    if path.lower().endswith('.png'):
        return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    K, _ = crops(path)
    if not K:
        sys.exit('no lens found in the empty video')
    return np.median(np.stack([A.align(K[len(K) // 2][1], im)[0] for _, im in K[::max(1, len(K) // 25)]]), 0).astype(np.uint8)


def main():
    p = argparse.ArgumentParser(); p.add_argument('video'); p.add_argument('--empty', default=f'{ROOT}/training/assets/adapter_empty_a.png')
    p.add_argument('--gate', required=True); p.add_argument('--out', default='adapter_out'); p.add_argument('--top', type=int, default=5)
    a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    import onnxruntime as ort
    s = ort.InferenceSession(a.gate, providers=['CPUExecutionProvider']); thr = json.load(open(a.gate[:-5] + '.json'))['reject_threshold']

    def reject(im):
        x = ((cv2.resize(im, (384, 384), interpolation=cv2.INTER_AREA) - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
        z = s.run(None, {'image': x})[0][0]; e = np.exp(z - z.max()); return float(e[2] / e.sum())

    E = empty_frame(a.empty); K, n = crops(a.video); rows = []
    for k, im in K:
        d, lost, q = A.deglare(im, E); rows.append((reject(d), reject(im), k, lost, q, im, d))
    ok = [r for r in rows if r[0] <= thr]; best = []
    for r in sorted(rows, key=lambda r: r[0]):                        # not five copies of one moment
        if all(abs(r[2] - b[2]) >= 5 for b in best):
            best.append(r)
        if len(best) == a.top:
            break
    for i, r in enumerate(best, 1):
        cv2.imwrite(f'{a.out}/best_{i}_frame{r[2]}.png', cv2.cvtColor(np.hstack([r[5], r[6]]), cv2.COLOR_RGB2BGR))
    cv2.imwrite(f'{a.out}/empty.png', cv2.cvtColor(E, cv2.COLOR_RGB2BGR))
    rep = {'frames': n, 'lens_found': len(rows), 'fit_before': sum(r[1] <= thr for r in rows), 'fit_after': len(ok), 'threshold': thr,
           'pattern_match': float(np.median([r[4] for r in rows])) if rows else None,
           'best': [{'frame': r[2], 'bad_after': r[0], 'bad_before': r[1], 'filled': r[3], 'fit': r[0] <= thr} for r in best]}
    json.dump(rep, open(f'{a.out}/report.json', 'w'), indent=1); print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
