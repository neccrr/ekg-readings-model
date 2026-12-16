"""Uji detektor run VT (src/measure.py: _ventricular_runs) pada anotasi denyut INCART.

Rujukan: run ≥ 3 denyut 'V' berturut-turut dengan frekuensi > 100/menit dari anotasi .atr INCART.
Run terdeteksi dihitung benar bila tumpang tindih dengan run VT beranotasi (toleransi 0,3 s), dan dihitung
positif palsu bila tidak menyentuh run ≥ 3 denyut 'V' mana pun. Rekaman diuji utuh (30 menit) pada 257 Hz dan
setelah diturunkan ke 100 Hz. Opsional: hitung EKG PTB-XL (tidak ada VT) yang ditandai, sebagai positif palsu.

Data: INCART https://physionet.org/content/incartdb/1.0.0/ (I01..I75 .hea/.dat/.atr)

Contoh:
  python tools/eval_vt_incart.py --incart data/incartdb
  python tools/eval_vt_incart.py --incart data/incartdb --ptbxl data/ptb-xl --fold 10
"""
import argparse, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd, wfdb
from scipy.signal import resample_poly

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import measure as M  # noqa: E402

FS_INCART = 257
CFG = {}


def annotated_runs(sym, samp, min_beats=3):
    runs, k = [], 0
    while k < len(sym):
        if sym[k] != 'V':
            k += 1; continue
        j = k
        while j < len(sym) and sym[j] == 'V':
            j += 1
        if j - k >= min_beats:
            rate = 60 / ((samp[j - 1] - samp[k]) / (j - k - 1) / FS_INCART)
            runs.append((samp[k] / FS_INCART, samp[j - 1] / FS_INCART, rate))
        k = j
    return runs


def detect(sig, fs):
    x = M._bp(sig, fs, 0.5, 40)
    r, _ = M._detect_qrs(x, fs)
    return [(v['mulai_s'], v['mulai_s'] + (v['denyut'] - 1) * 60 / v['frekuensi']) for v in M._ventricular_runs(x, r, fs)['runs']]


def one_incart(args):
    name, fs = args
    path = os.path.join(CFG['incart'], name)
    rec, ann = wfdb.rdrecord(path), wfdb.rdann(path, 'atr')
    sym, samp = np.array(ann.symbol), ann.sample
    any_v = annotated_runs(sym, samp)
    vt = [g for g in any_v if g[2] > 100]
    sig = rec.p_signal if fs == FS_INCART else resample_poly(rec.p_signal, fs, FS_INCART, axis=0)
    det = detect(sig, fs)
    hit = lambda d, g: d[0] <= g[1] + 0.3 and d[1] >= g[0] - 0.3
    return {'rec': name, 'vt': len(vt), 'any_v': len(any_v), 'found': sum(any(hit(d, g) for d in det) for g in vt),
            'det': len(det), 'fp': sum(not any(hit(d, g) for g in any_v) for d in det)}


def one_ptb(f):
    sig = np.nan_to_num(wfdb.rdrecord(os.path.join(CFG['ptbxl'], f)).p_signal)
    return bool(detect(sig, CFG['ptb_fs']))


def init(cfg):
    CFG.update(cfg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--incart', required=True, help='folder INCART (I01.hea, I01.dat, I01.atr, ...)')
    ap.add_argument('--ptbxl', help='folder PTB-XL untuk menghitung positif palsu (opsional)')
    ap.add_argument('--fold', type=int, default=10)
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    a = ap.parse_args()
    names = sorted(f[:-4] for f in os.listdir(a.incart) if f.endswith('.atr'))
    for fs in (FS_INCART, 100):
        with Pool(a.jobs, initializer=init, initargs=({'incart': a.incart},)) as p:
            R = p.map(one_incart, [(n, fs) for n in names])
        G, F = sum(o['vt'] for o in R), sum(o['found'] for o in R)
        vt_recs = {o['rec'] for o in R if o['vt']}; flagged = {o['rec'] for o in R if o['det']}
        print(f"INCART {fs} Hz ({len(R)} rekaman × 30 menit): run VT beranotasi terdeteksi {F}/{G} ({F / max(G, 1):.0%}); "
              f"run terdeteksi {sum(o['det'] for o in R)}, di luar run 'V' mana pun {sum(o['fp'] for o in R)}; "
              f"rekaman dengan VT ditandai {len(flagged & vt_recs)}/{len(vt_recs)}; "
              f"rekaman tanpa run 'V' ≥ 3 yang ditandai {sum(1 for o in R if o['det'] and not o['any_v'])}/{sum(1 for o in R if not o['any_v'])}")
        for o in R:
            if o['rec'] == 'I30':
                print(f"  I30: {o['found']}/{o['vt']} run VT terdeteksi, {o['fp']} positif palsu")
    if a.ptbxl:
        db = pd.read_csv(os.path.join(a.ptbxl, 'ptbxl_database.csv'), index_col='ecg_id')
        db = db[db.strat_fold == a.fold]
        for fs, col in ((100, 'filename_lr'), (500, 'filename_hr')):
            with Pool(a.jobs, initializer=init, initargs=({'ptbxl': a.ptbxl, 'ptb_fs': fs},)) as p:
                flags = p.map(one_ptb, list(db[col]), chunksize=16)
            print(f'PTB-XL fold {a.fold} {fs} Hz: {sum(flags)}/{len(flags)} EKG ditandai run VT (semua dianggap positif palsu)')


if __name__ == '__main__':
    main()
