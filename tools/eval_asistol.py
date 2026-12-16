"""Validasi deteksi asistol (src/measure.py) pada data nyata.

  python tools/eval_asistol.py --vfdb data/vfdb --ptbxl data/raw/ptb-xl-1.0.3

- VFDB (MIT-BIH Malignant Ventricular Arrhythmia DB, 2 sadapan, 250 Hz): rekaman dipotong menjadi jendela
  10 detik tanpa tumpang tindih di dalam tiap episode irama beranotasi, diubah ke 100 Hz, dan 2 sadapan
  diulang menjadi 12 kolom. Dihitung berapa jendela tiap irama yang dibaca asistol.
- PTB-XL (opsional): positif palsu asistol pada fold 9–10 (100 Hz).

Unduh dari cermin S3 PhysioNet: https://physionet-open.s3.amazonaws.com/vfdb/1.0.0/ (RECORDS, *.hea, *.dat, *.atr).
"""
import argparse, collections, os, sys

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import measure as MS  # noqa: E402


def asistol(sig12):
    return any(t['kode'] == 'ASYST' for t in MS.measure(sig12, 100)['temuan'])


def eval_vfdb(d):
    import wfdb
    hit, tot, per_rec = collections.Counter(), collections.Counter(), collections.defaultdict(lambda: [0, 0])
    for r in open(os.path.join(d, 'RECORDS')).read().split():
        rec, ann = wfdb.rdrecord(os.path.join(d, r)), wfdb.rdann(os.path.join(d, r), 'atr')
        x = resample_poly(np.nan_to_num(rec.p_signal), 2, 5, axis=0)   # 250 -> 100 Hz
        ch = [(s, n.strip('\x00 ')) for s, n in zip(ann.sample, ann.aux_note) if n.strip('\x00 ').startswith('(')]
        for k, (s, n) in enumerate(ch):
            e = ch[k + 1][0] if k + 1 < len(ch) else len(rec.p_signal)
            for st in range(int(s * 0.4), int(e * 0.4) - 1000 + 1, 1000):
                a = asistol(np.repeat(x[st:st + 1000], 6, axis=1))
                hit[n] += a; tot[n] += 1
                if n == '(ASYS':
                    per_rec[r][0] += a; per_rec[r][1] += 1
    print('VFDB: jendela 10 s yang dibaca asistol, per irama beranotasi')
    for n in sorted(tot, key=lambda k: -tot[k]):
        print(f'  {n:8s} {hit[n]:4d} / {tot[n]}')
    print('  episode ASYS per rekaman: ' + ', '.join(f'{r} {a}/{b}' for r, (a, b) in sorted(per_rec.items())))


def eval_ptbxl(d):
    import pandas as pd, wfdb
    db = pd.read_csv(os.path.join(d, 'ptbxl_database.csv'))
    db = db[db.strat_fold >= 9]
    fp = []
    for _, row in db.iterrows():
        try:
            s = wfdb.rdrecord(os.path.join(d, row.filename_lr)).p_signal
        except (FileNotFoundError, ValueError):
            continue
        if asistol(s):
            fp.append(int(row.ecg_id))
    print(f'PTB-XL fold 9–10: {len(fp)} positif palsu asistol dari {len(db)} EKG' + (f': {fp[:20]}' if fp else ''))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--vfdb', required=True, help='folder VFDB (RECORDS, *.hea, *.dat, *.atr)')
    ap.add_argument('--ptbxl', help='folder PTB-XL (ptbxl_database.csv, records100/)')
    a = ap.parse_args()
    eval_vfdb(a.vfdb)
    if a.ptbxl:
        eval_ptbxl(a.ptbxl)
