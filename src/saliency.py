"""Peta saliency untuk satu jendela 10 detik: bagian sinyal & sadapan mana yang mendorong satu prediksi.

Dua sinyal digabung:
  * Grad-CAM pada keluaran blok residual terakhir (resolusi ±160 ms): KAPAN model "melihat".
  * SmoothGrad gradien × input per sadapan (resolusi 10 ms): DI SADAPAN MANA.
Peta per sadapan = Grad-CAM × |gradien × input| yang dihaluskan, dinormalisasi ke 0..1.

Dipakai oleh main.py (POST /api/saliency). Untuk pembelajaran: saliency menunjukkan apa yang dipakai
model, bukan bukti bahwa model benar.
"""
import numpy as np
import torch
import torch.nn.functional as F

from predict import FS_MODEL, N_SAMPLES

NAMA_SADAPAN = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']


def _window(sig100, start):
    """Ambil jendela 10 s dari sinyal 100 Hz [N, 12]; isi nol bila kurang."""
    sig100 = np.nan_to_num(np.asarray(sig100, dtype=np.float32))
    start = int(max(0, min(start, max(0, len(sig100) - N_SAMPLES))))
    w = sig100[start:start + N_SAMPLES]
    if len(w) < N_SAMPLES:
        if len(w) < 5 * FS_MODEL:
            raise ValueError(f'Rekaman terlalu pendek ({len(w) / FS_MODEL:.1f} s); minimal 5 detik.')
        w = np.pad(w, ((0, N_SAMPLES - len(w)), (0, 0)))
    return w, start


def _smooth(a, k):
    """Rata-rata bergerak sepanjang sumbu terakhir (k sampel, 'same')."""
    ker = torch.ones(a.shape[0], 1, k, dtype=a.dtype) / k
    return F.conv1d(a[None], ker, padding=k // 2, groups=a.shape[0])[0, :, :a.shape[-1]]


def default_target(p, labels, thr):
    """Indeks label untuk 'prediksi teratas' (urutan prioritas sama dengan kesimpulan di web)."""
    pos = [k for k, c in enumerate(labels) if p[k] >= thr[c]]
    for group in (lambda k: 0 < k < 5, lambda k: k >= 5 and labels[k] not in ('SR', 'NORM'), lambda k: labels[k] == 'NORM'):
        cand = [k for k in pos if group(k)]
        if cand:
            return max(cand, key=lambda i: p[i])
    return int(np.argmax(p))


def saliency(sig100, M, target=None, start=0, n_noise=8, noise=0.1, seed=0):
    """sig100: [N, 12] mV pada 100 Hz. target: kode label (mis. 'MI', 'IMI'); None = prediksi teratas.
    Kembalikan dict siap-JSON."""
    model, labels, thr = M['model'], M['labels'], M['thr']
    w, start = _window(sig100, start)
    w = w - np.median(w, axis=0, keepdims=True)                   # sama dengan predict_signal
    x = ((w - M['norm']['mu']) / M['norm']['sd']).T.astype(np.float32)   # [12, 1000]
    x = torch.from_numpy(np.ascontiguousarray(x))[None]

    with torch.no_grad():
        p = torch.sigmoid(model(x))[0].numpy()
    if target is None:
        # prediksi teratas: superclass abnormal positif (MI/STTC/CD/HYP) dengan probabilitas tertinggi,
        # lalu kode rinci positif selain irama sinus, lalu NORM bila positif, terakhir probabilitas tertinggi.
        k = default_target(p, labels, thr)
    elif target in labels:
        k = labels.index(target)
    else:
        raise ValueError(f'Label tidak dikenal: {target}')

    # Grad-CAM pada keluaran blok terakhir; logit (sebelum sigmoid) agar gradien tidak jenuh
    xg = x.clone().requires_grad_(True)
    h = model.layers(model.stem(xg))
    h.retain_grad()
    z = model.head(torch.cat([h.mean(-1), h.amax(-1)], 1))
    z[0, k].backward()
    wts = h.grad[0].mean(-1)                                       # [C]
    cam = F.relu((wts[:, None] * h[0]).sum(0)).detach()            # [T']
    cam = F.interpolate(cam[None, None], size=N_SAMPLES, mode='linear', align_corners=False)[0, 0]
    cam = cam / cam.max() if cam.max() > 0 else torch.ones(N_SAMPLES)

    # SmoothGrad gradien × input, per sadapan
    g = torch.Generator().manual_seed(seed)
    xs = x.repeat(n_noise, 1, 1)
    xs = (xs + noise * torch.randn(xs.shape, generator=g)).requires_grad_(True)
    model(xs)[:, k].sum().backward()
    gxi = (xs.grad * xs).abs().mean(0).detach()                    # [12, 1000]
    gxi = _smooth(gxi, 9)                                          # ±40 ms
    gxi = gxi / gxi.max() if gxi.max() > 0 else gxi

    lead_map = cam[None] * gxi                                     # [12, 1000]
    lead_map = lead_map / lead_map.max() if lead_map.max() > 0 else lead_map
    score = lead_map.sum(1)
    share = (score / score.sum()).numpy() if score.sum() > 0 else np.full(12, 1 / 12)
    order = np.argsort(-share)

    # Rentang waktu paling berpengaruh (Grad-CAM ≥ 0,6), untuk teks penjelasan
    on = (cam >= 0.6).numpy()
    seg, t = [], 0
    while t < N_SAMPLES:
        if on[t]:
            u = t
            while u < N_SAMPLES and on[u]:
                u += 1
            seg.append([round(t / FS_MODEL, 2), round(u / FS_MODEL, 2)])
            t = u
        else:
            t += 1

    q = lambda a: [round(float(v), 3) for v in a]                  # noqa: E731
    return {
        'target': labels[k], 'probabilitas': round(float(p[k]), 4), 'ambang': round(float(thr[labels[k]]), 4),
        'positif': bool(p[k] >= thr[labels[k]]), 'mulai_detik': start / FS_MODEL, 'fs': FS_MODEL,
        'metode': 'Grad-CAM (blok residual terakhir) × SmoothGrad gradien×input per sadapan',
        'cam': q(cam.numpy()),
        'sadapan': [q(r) for r in lead_map.numpy()],
        'kontribusi': [{'sadapan': NAMA_SADAPAN[i],
                        'persen': round(float(share[i]) * 100, 1)} for i in order],
        'rentang_detik': seg,
    }
