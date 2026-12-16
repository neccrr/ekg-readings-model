"""Bandingkan interval PR/QRS/QT/QTc dari src/measure.py dengan pengukuran GE 12SL (PTB-XL+).

Pengukuran dijalankan dua kali per EKG: pada records100 (100 Hz, seperti sebelumnya) dan records500 (500 Hz,
dipakai sekarang bila input > 100 Hz). Rujukan: kolom *_Global dari features/12sl_features.csv di PTB-XL+.

Data (PhysioNet, CC BY 4.0):
  PTB-XL   https://physionet.org/content/ptb-xl/1.0.3/        (ptbxl_database.csv, records100/, records500/)
  PTB-XL+  https://physionet.org/content/ptb-xl-plus/1.0.1/   (features/12sl_features.csv)

Contoh:
  python tools/eval_intervals.py --ptbxl data/ptb-xl --ptbxl-plus data/ptb-xl-plus --fold 10
Konstanta pengukuran 500 Hz disetel pada fold 9; laporkan hasil pada fold 10.
"""
import argparse, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd, wfdb

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from measure import measure  # noqa: E402

REF = {'PR': 'PR_Int_Global', 'QRS': 'QRS_Dur_Global', 'QT': 'QT_Int_Global', 'QTc_Bazett': 'QT_IntBazett_Global'}
ROOT = None


def one(row):
    eid, lr, hr = row
    out = {'ecg_id': eid}
    for tag, f, fs in (('100', lr, 100), ('500', hr, 500)):
        sig = np.nan_to_num(wfdb.rdrecord(os.path.join(ROOT, f)).p_signal)
        try:
            iv = measure(sig, fs).get('interval_ms') or {}
        except Exception:  # noqa: BLE001 - satu rekaman rusak tidak menghentikan evaluasi
            iv = {}
        for k in REF:
            out[f'{k}_{tag}'] = iv.get(k)
    return out


def init(root):
    global ROOT
    ROOT = root


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ptbxl', required=True, help='folder PTB-XL (berisi ptbxl_database.csv)')
    ap.add_argument('--ptbxl-plus', required=True, help='folder PTB-XL+ (berisi features/12sl_features.csv)')
    ap.add_argument('--fold', type=int, default=10)
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    ap.add_argument('--csv', help='simpan hasil per rekaman ke file ini')
    a = ap.parse_args()
    db = pd.read_csv(os.path.join(a.ptbxl, 'ptbxl_database.csv'), index_col='ecg_id')
    db = db[db.strat_fold == a.fold]
    ref = pd.read_csv(os.path.join(a.ptbxl_plus, 'features', '12sl_features.csv'),
                      usecols=['ecg_id', *REF.values()], index_col='ecg_id')
    with Pool(a.jobs, initializer=init, initargs=(a.ptbxl,)) as p:
        rows = p.map(one, list(zip(db.index, db.filename_lr, db.filename_hr)), chunksize=16)
    df = pd.DataFrame(rows).set_index('ecg_id').join(ref)
    if a.csv:
        df.to_csv(a.csv)
    print(f'PTB-XL fold {a.fold}, n = {len(df)} EKG, rujukan GE 12SL (PTB-XL+)\n')
    print(f"{'Interval':<11}{'input':>7}{'n':>6}{'bias':>8}{'MAE':>7}{'SD':>7}{'r':>7}{'≤10 ms':>8}{'≤20 ms':>8}")
    for k, rc in REF.items():
        for tag in ('100', '500'):
            d = df[[f'{k}_{tag}', rc]].dropna().astype(float); e = d.iloc[:, 0] - d.iloc[:, 1]
            print(f'{k:<11}{tag + " Hz":>7}{len(d):>6}{e.mean():>+8.1f}{e.abs().mean():>7.1f}{e.std():>7.1f}'
                  f'{d.iloc[:, 0].corr(d.iloc[:, 1]):>7.2f}{np.mean(e.abs() <= 10):>8.0%}{np.mean(e.abs() <= 20):>8.0%}')


if __name__ == '__main__':
    main()
