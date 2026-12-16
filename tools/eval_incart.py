"""Uji eksternal positif palsu hipertrofi pada data Holter INCART (Mason–Likar, 257 Hz).

Unduh INCART (https://physionet.org/content/incartdb/1.0.0/) ke satu folder, lalu:
    python tools/eval_incart.py data/incart                 # mode EKG istirahat (bawaan)
    python tools/eval_incart.py data/incart --holter        # mode Holter / Mason–Likar
    python tools/eval_incart.py data/incart --json hasil/incart.json

Bawaan: rekaman pertama tiap pasien (32 pasien), 5 menit pertama. Pasien dihitung "LVH" bila
diagnosis di header rekaman memuat "left ventricular hypertrophy" (4 pasien); sisanya (28) non-LVH.
"""
import argparse, glob, json, os, re, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import predict as P  # noqa: E402

HIP = 'Hipertrofi ventrikel'
KODE = ['HYP', 'LVH', 'VCLVH', 'HVOLT', 'RVH']


def first_per_patient(folder):
    seen = {}
    for h in sorted(glob.glob(os.path.join(folder, 'I*.hea'))):
        t = open(h).read(); p = re.search(r'# patient (\d+)', t)
        if not os.path.exists(h[:-4] + '.dat'):
            continue
        pid = int(p.group(1)) if p else h
        seen.setdefault(pid, h[:-4])
    return list(seen.values())


def run(folder, records=None, minutes=5.0, holter=False, M=None):
    import wfdb
    M = M or P.load_model()
    rows = []
    for rec in records or first_per_patient(folder):
        r = wfdb.rdrecord(rec, sampto=int(minutes * 60 * 257))
        hdr = ' '.join(r.comments)
        names = [n.upper() for n in r.sig_name]
        sig = r.p_signal[:, [names.index(l) for l in P.LEADS]].astype(np.float32)
        out = P.predict_signal(sig, r.fs, M, holter=holter)
        items = {b['nama']: b for k in out['laporan'] for b in k['butir']}
        p = {c['kode']: c['probabilitas'] for c in out['hasil'] + out['kode']}
        rows.append({'rekaman': os.path.basename(rec), 'lvh_sumber': 'left ventricular hypertrophy' in hdr.lower(),
                     'diagnosis_sumber': (re.search(r'<diagnoses>(.*)', hdr) or [None, ''])[1].strip(),
                     'hipertrofi_dilaporkan': items[HIP]['positif'], 'dasar': items[HIP]['dasar'],
                     'p': {k: p[k] for k in KODE if k in p}})
    return rows


def summary(rows):
    lvh = [r for r in rows if r['lvh_sumber']]; non = [r for r in rows if not r['lvh_sumber']]
    return {'lvh_terdeteksi': sum(r['hipertrofi_dilaporkan'] for r in lvh), 'n_lvh': len(lvh),
            'positif_palsu_non_lvh': sum(r['hipertrofi_dilaporkan'] for r in non), 'n_non_lvh': len(non),
            'rekaman_positif_palsu': [r['rekaman'] for r in non if r['hipertrofi_dilaporkan']]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folder')
    ap.add_argument('--records', nargs='*', help='nama rekaman (mis. I20 I44); bawaan rekaman pertama tiap pasien')
    ap.add_argument('--minutes', type=float, default=5)
    ap.add_argument('--holter', action='store_true', help='pakai ambang voltase mode Holter / Mason–Likar')
    ap.add_argument('--json')
    a = ap.parse_args()
    recs = [os.path.join(a.folder, r) for r in a.records] if a.records else None
    rows = run(a.folder, recs, a.minutes, a.holter)
    for r in rows:
        print(f"{r['rekaman']:<4} {'LVH' if r['lvh_sumber'] else '   '} {'HIPERTROFI' if r['hipertrofi_dilaporkan'] else '-':<10} "
              + ' '.join(f'{k} {v:.2f}' for k, v in r['p'].items()))
    s = summary(rows)
    print(f"\nLVH terdeteksi {s['lvh_terdeteksi']}/{s['n_lvh']} · positif palsu non-LVH {s['positif_palsu_non_lvh']}/{s['n_non_lvh']} "
          f"{s['rekaman_positif_palsu']}")
    if a.json:
        json.dump({'mode': 'holter' if a.holter else 'istirahat', 'ringkasan': s, 'rekaman': rows}, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
