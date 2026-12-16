"""Langkah terakhir model 58 label: kalibrasi suhu, pemilihan ambang, metrik uji, lalu tulis
model/resnet1d_full.pt (bobot terkalibrasi) dan model/labels.json (dipakai predict.py, main.py, dan web).

Jalankan dari folder utama repo setelah src/train_full.py:
    python src/finalize_full.py
    python tools/export_web.py      # salin bobot & ambang baru ke web/index.html

1. Kalibrasi suhu (fold 9). Logit tiap label dibagi suhu T yang meminimalkan BCE di fold 9.
   Label dengan >= 30 positif di fold 9 mendapat T sendiri; label lebih jarang memakai satu T bersama
   (dipasang pada gabungan label jarang) agar tidak overfit pada segelintir contoh. T "dilebur" ke
   baris kepala Linear (w/T, b/T), jadi PyTorch, server, dan versi browser otomatis terkalibrasi.
2. Ambang (fold 9, pada probabilitas terkalibrasi):
   - superclass: indeks Youden (seperti sebelumnya);
   - kode jarang berisiko tinggi (KODE_F2): F2 maksimum (recall diberi bobot 2x presisi), dengan syarat
     spesifisitas fold 9 >= SPES_MIN_F2 agar tidak membanjiri positif palsu;
   - kode lain: F1 maksimum, minimal FLOOR.
3. Ambang mode Holter / Mason–Likar untuk kode yang bergantung voltase (KODE_VOLTASE): titik kerja
   spesifisitas fold 9 >= SPES_HOLTER, tidak pernah lebih rendah dari ambang biasa.
"""
import ast, glob, json, sys
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve
sys.path.insert(0, 'src')
from predict import ResNet1D

RAW, OUT = 'model/resnet1d_full_raw.pt', 'model/resnet1d_full.pt'
FLOOR = 0.10            # ambang minimum kode biasa (pada probabilitas terkalibrasi)
MIN_POS_T = 30          # positif fold 9 minimum untuk suhu per label
KODE_F2 = ['LNGQT', 'EL', 'DIG', 'INJAS', 'INJAL', 'WPW', 'ANEUR', 'IPLMI']  # jarang, berisiko tinggi bila terlewat
SPES_MIN_F2 = 0.985
KODE_VOLTASE = ['HYP', 'LVH', 'VCLVH', 'HVOLT', 'RVH']
SPES_HOLTER = 0.99

R = json.load(open('hasil/full_res.json')); labels = R['labels']
d = np.load('data/ptbxl100.npz'); X, fold = d['X'], d['fold']
root = glob.glob('data/raw/*')[0] + '/'
db = pd.read_csv(root + 'ptbxl_database.csv', index_col='ecg_id'); db.scp_codes = db.scp_codes.apply(ast.literal_eval)
scp = pd.read_csv(root + 'scp_statements.csv', index_col=0)
cs = [db.loc[i].scp_codes for i in d['ecg_id']]
Y = np.concatenate([d['Y'], np.array([[c in s for c in labels[5:]] for s in cs], dtype=np.float32)], 1)
tr, va, te = fold <= 8, fold == 9, fold == 10

n = np.load('model/norm.npz')
sd = torch.load(RAW, map_location='cpu')
m = ResNet1D(n_out=len(labels)); m.load_state_dict(sd); m.eval()


def logits(idx):
    x = X[idx] - np.median(X[idx], 1, keepdims=True)
    x = ((x - n['mu']) / n['sd']).transpose(0, 2, 1).astype(np.float32)
    with torch.no_grad():
        return np.concatenate([m(torch.from_numpy(x[i:i + 512])).numpy() for i in range(0, len(x), 512)]).astype(np.float64)


zv, zt = logits(va), logits(te)
yv, yt = Y[va], Y[te]
sig = lambda z: 1 / (1 + np.exp(-z))


def bce(z, y):
    return float(np.mean(np.logaddexp(0, z) - y * z))


def fit_T(z, y):
    grid = np.exp(np.linspace(np.log(0.25), np.log(4), 400))
    return float(grid[np.argmin([bce(z / t, y) for t in grid])])


def ece(p, y, bins=10):
    e, b = 0.0, np.minimum((p * bins).astype(int), bins - 1)
    for k in range(bins):
        s = b == k
        if s.any():
            e += s.mean() * abs(p[s].mean() - y[s].mean())
    return float(e)


# ---- 1. kalibrasi suhu ----
npos = yv.sum(0)
rare = npos < MIN_POS_T
T_rare = fit_T(zv[:, rare].ravel(), yv[:, rare].ravel()) if rare.any() else 1.0
T = np.array([fit_T(zv[:, k], yv[:, k]) if not rare[k] else T_rare for k in range(len(labels))])
pv, pt = sig(zv / T), sig(zt / T)
pt_raw = sig(zt)

with torch.no_grad():
    w = m.head[1].weight; b = m.head[1].bias
    w.div_(torch.tensor(T, dtype=w.dtype)[:, None]); b.div_(torch.tensor(T, dtype=b.dtype))
torch.save(m.state_dict(), OUT)


# ---- 2. ambang ----
def spec_at(p, y, t):
    neg = y == 0
    return float((p[neg] < t).mean())


def thr_f2(p, y):
    pr, rc, th = precision_recall_curve(y, p)
    pr, rc = pr[:-1], rc[:-1]
    f2 = 5 * pr * rc / (4 * pr + rc + 1e-9)
    ok = np.array([spec_at(p, y, t) >= SPES_MIN_F2 for t in th])
    f2 = np.where(ok, f2, -1)
    return float(th[np.argmax(f2)])


def thr_spec(p, y, target):
    neg = np.sort(p[y == 0])
    return float(neg[min(len(neg) - 1, int(np.ceil(target * len(neg))))])


thr, aturan = {}, {}
for k, lab in enumerate(labels):
    if k < 5:
        f, t, th = roc_curve(yv[:, k], pv[:, k]); thr[lab] = float(th[np.argmax(t - f)]); aturan[lab] = 'Youden'
    elif lab in KODE_F2:
        thr[lab] = thr_f2(pv[:, k], yv[:, k]); aturan[lab] = f'F2 (spes. fold 9 >= {SPES_MIN_F2})'
    else:
        pr, rc, th = precision_recall_curve(yv[:, k], pv[:, k]); f1 = 2 * pr * rc / (pr + rc + 1e-9)
        thr[lab] = max(float(th[np.argmax(f1[:-1])]), FLOOR); aturan[lab] = f'F1, min {FLOOR}'
thr_holter = {lab: max(thr[lab], thr_spec(pv[:, labels.index(lab)], yv[:, labels.index(lab)], SPES_HOLTER))
              for lab in KODE_VOLTASE if lab in labels}

# ---- 3. metrik uji ----
def metr(p, y, t):
    yp, y = p >= t, y == 1
    return {'sens': float((yp & y).sum() / max(1, y.sum())), 'spes': float((~yp & ~y).sum() / max(1, (~y).sum())),
            'ppv': float((yp & y).sum() / max(1, yp.sum())), 'positif_uji': int(yp.sum())}

rows = []
for k, lab in enumerate(labels):
    y = yt[:, k]
    r = {'label': lab, 'deskripsi': 'superclass' if k < 5 else scp.loc[lab, 'description'],
         'n_latih': int(Y[tr][:, k].sum()), 'n_val': int(npos[k]), 'n_uji': int(y.sum()),
         'auc': float(roc_auc_score(y, pt[:, k])) if 0 < y.sum() < len(y) else None,
         **metr(pt[:, k], y, thr[lab]), 'ambang': thr[lab], 'aturan_ambang': aturan[lab], 'suhu': round(float(T[k]), 3),
         'ece_sebelum': ece(pt_raw[:, k], y), 'ece_sesudah': ece(pt[:, k], y)}
    if lab in thr_holter:
        r['holter'] = {'ambang': thr_holter[lab], **metr(pt[:, k], y, thr_holter[lab])}
    rows.append(r)

auc_s = roc_auc_score(yt[:, :5], pt[:, :5], average='macro')
ok = (yt[:, 5:].sum(0) > 0)
auc_c = roc_auc_score(yt[:, 5:][:, ok], pt[:, 5:][:, ok], average='macro')
kal = {'suhu_label_jarang': T_rare, 'min_positif_suhu_sendiri': MIN_POS_T,
       'ece_rerata_sebelum': float(np.mean([r['ece_sebelum'] for r in rows])),
       'ece_rerata_sesudah': float(np.mean([r['ece_sesudah'] for r in rows])),
       'bce_uji_sebelum': bce(zt.ravel(), yt.ravel()), 'bce_uji_sesudah': bce((zt / T).ravel(), yt.ravel())}
R.update(thr=thr, metrics=rows, ambang_minimum_kode=FLOOR, kalibrasi=kal, auc_super_test=auc_s, auc_codes_test=auc_c)
json.dump(R, open('hasil/full_res.json', 'w'), indent=1)
json.dump({'labels': labels, 'thr': thr, 'ambang_minimum_kode': FLOOR, 'kode_f2': KODE_F2, 'spes_min_f2': SPES_MIN_F2,
           'kalibrasi': kal, 'suhu': dict(zip(labels, [round(float(t), 4) for t in T])),
           'holter': {'kode': list(thr_holter), 'spes_val_target': SPES_HOLTER, 'thr': thr_holter},
           'auc_super_test': auc_s, 'auc_codes_test': auc_c, 'metrics': rows},
          open('model/labels.json', 'w'), indent=1, ensure_ascii=False)
print(f"label {len(labels)} · macro AUC uji superclass {auc_s:.3f} · kode {auc_c:.3f} · "
      f"ECE rerata {kal['ece_rerata_sebelum']:.4f} -> {kal['ece_rerata_sesudah']:.4f} · ditulis {OUT}, model/labels.json")
for r in rows:
    if r['label'] in KODE_F2 + KODE_VOLTASE:
        print(f"{r['label']:<6} T={r['suhu']:.2f} ambang {r['ambang']:.3f} sens {r['sens']:.2f} spes {r['spes']:.3f} ppv {r['ppv']:.2f}"
              + (f" | holter {r['holter']['ambang']:.3f} sens {r['holter']['sens']:.2f} spes {r['holter']['spes']:.3f}" if 'holter' in r else ''))
