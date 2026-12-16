"""Pengukuran EKG berbasis aturan (tanpa pembelajaran mesin).

Melengkapi model: model hanya tahu label yang ada di PTB-XL, sedangkan modul ini mengukur
frekuensi jantung, irama, interval (PR, QRS, QT/QTc), aksis, voltase, deviasi ST, denyut prematur,
dan mengenali pola yang tidak ada di PTB-XL (asistol, VF, takikardia kompleks lebar, blok AV derajat 2/3,
flutter, irama junctional/idioventrikular).

Semua angka adalah perkiraan otomatis dari median beat; akurasinya di bawah pembacaan manual.
Input: sig [N, 12] dalam mV, urutan I, II, III, aVR, aVL, aVF, V1..V6; fs dalam Hz.
"""
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, welch

LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
GROUPS = {'inferior': ['II', 'III', 'aVF'], 'lateral': ['I', 'aVL', 'V5', 'V6'],
          'septal': ['V1', 'V2'], 'anterior': ['V3', 'V4']}
LI = {l: i for i, l in enumerate(LEADS)}
_r = lambda v: int(np.floor(v + 0.5))  # pembulatan sama dengan Math.round di versi JS


def _bp(x, fs, lo, hi, order=2):
    hi = min(hi, 0.45 * fs)
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], 'band')
    return filtfilt(b, a, x, axis=0)


def _quality(sig, fs):
    sd = sig.std(0)
    flat = [LEADS[i] for i in range(12) if sd[i] < 0.01]
    hf = _bp(sig, fs, 35, 0.45 * fs) if fs > 80 else np.zeros_like(sig)
    noise = hf.std(0) / (sd + 1e-6)
    noisy = [LEADS[i] for i in range(12) if noise[i] > 0.5 and LEADS[i] not in flat]
    return flat, noisy


def _detect_qrs(x, fs):
    """Deteksi QRS gabungan 12 sadapan (energi turunan, mirip Pan-Tompkins)."""
    f = _bp(x, fs, 5, 20)
    e = np.abs(np.diff(f, axis=0, prepend=f[:1])).sum(1)
    w = max(1, int(0.08 * fs)); e = np.convolve(e, np.ones(w) / w, 'same')
    if e.max() <= 0:
        return np.array([], int), e
    thr = 0.3 * np.percentile(e, 99)
    pk, _ = find_peaks(e, height=thr, distance=int(0.25 * fs))
    # buang puncak yang jauh lebih kecil dari median (gelombang T besar)
    if len(pk) > 2:
        pk = pk[e[pk] > 0.35 * np.median(e[pk])]
    # perhalus posisi R: puncak |sinyal| di sadapan dengan amplitudo terbesar ±60 ms
    lead = np.argmax(np.ptp(f, 0)); r = []
    h = int(0.06 * fs)
    for p in pk:
        a, b = max(0, p - h), min(len(x), p + h)
        r.append(a + np.argmax(np.abs(f[a:b, lead])))
    return np.unique(np.array(r, int)), e


def _template(x, r, fs, pre=0.35, post=0.65):
    a, b = int(pre * fs), int(post * fs)
    beats = [x[i - a:i + b] for i in r if i - a >= 0 and i + b <= len(x)]
    if not beats:
        return None, a
    return np.median(np.stack(beats), 0), a


HIRES_FS = 250   # mulai frekuensi ini dipakai delineasi resolusi tinggi (disetel pada PTB-XL 500 Hz, fold 9)


def _box(y, n):
    """Rerata bergerak panjang n sampel (tepi diperpanjang), per kolom."""
    n = max(1, int(n))
    if n == 1:
        return y
    yp = np.pad(y, [(n // 2, n - 1 - n // 2)] + [(0, 0)] * (y.ndim - 1), mode='edge')
    c = np.cumsum(np.concatenate([np.zeros((1,) + yp.shape[1:]), yp]), 0)
    return (c[n:] - c[:-n]) / n


def _onset_offset(tpl, a, fs, frac=0.07):
    """Awal & akhir QRS dari kecepatan spasial median beat."""
    v = np.abs(np.diff(tpl, axis=0)).sum(1)
    v = np.convolve(v, np.ones(max(1, int(0.012 * fs))) / max(1, int(0.012 * fs)), 'same')
    base = np.percentile(v, 10); pk = v[a - int(0.06 * fs):a + int(0.06 * fs)].max()
    thr = base + frac * (pk - base)
    on = a
    while on > a - int(0.12 * fs) and v[on] > thr:
        on -= 1
    off = a
    while off < a + int(0.16 * fs) and off < len(v) - 1 and v[off] > thr:
        off += 1
    return on, off


def _t_end_hires(T, t_lo, t_hi, fs):
    """Akhir T global untuk sinyal ≥ 250 Hz: metode tangen per sadapan pada median beat yang diperhalus 60 ms
    (jendela turunan 120 ms setelah puncak T), lalu persentil ke-75 dari sadapan dengan T ≥ 0,15 mV
    (≥ 0,1 mV bila tidak ada). Persentil ke-75 mendekati QT global (awal QRS paling awal - akhir T paling akhir)."""
    Y = _box(T, 0.06 * fs)
    for minamp in (0.15, 0.1):
        tes = []
        for l in range(T.shape[1]):
            y = Y[:, l]; tp = t_lo + int(np.argmax(np.abs(y[t_lo:t_hi])))
            if abs(y[tp]) < minamp:
                continue
            z = y * np.sign(y[tp]); d = np.gradient(z)
            after = d[tp:min(len(d), tp + int(0.12 * fs))]
            if len(after) < 3:
                continue
            j = tp + int(np.argmin(after))
            if d[j] < 0:
                tes.append(j + z[j] / (-d[j]))
        if tes:
            return float(np.percentile(tes, 75))
    return None


def _beat_matrix(x, r, fs, pre=0.08, post=0.12, pad=0.0):
    """Segmen QRS tiap denyut (12 sadapan digabung), dikurangi rerata per sadapan. Denyut di tepi diabaikan."""
    a, b, p = int(pre * fs), int(post * fs), int(pad * fs)
    ok = np.array([i - a - p >= 0 and i + b + p <= len(x) for i in r], bool)
    M = np.stack([x[i - a - p:i + b + p] for i in r[ok]]) if ok.any() else np.zeros((0, a + b + 2 * p, x.shape[1]))
    return M, ok


def _unit(M):
    M = M - M.mean(1, keepdims=True)
    V = M.reshape(len(M), -1)
    return V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)


def _qrs_width(tpl):
    """Lebar QRS relatif (sampel) dari kecepatan spasial median beat: jumlah sampel di atas 30% puncak."""
    v = np.abs(np.diff(tpl, axis=0)).sum(1)
    return int((v > 0.3 * v.max()).sum()) if v.max() > 0 else 0


def _clusters(U, thr=0.9, min_frac=0.1, max_n=6):
    """Pengelompokan rakus berdasarkan korelasi morfologi (U: vektor satuan per denyut)."""
    C = U @ U.T
    free = np.ones(len(U), bool); out = []
    while len(out) < max_n and free.sum() >= 3:
        nb = (C >= thr) & free[None, :] & free[:, None]
        k = int(np.argmax(nb.sum(1))); mem = np.where(nb[k])[0]
        if len(mem) < max(3, min_frac * len(U)):
            break
        out.append(mem); free[mem] = False
    return out


def _ventricular_runs(x, r, fs, thr=0.75, min_beats=3, max_rr=0.6, min_width_ratio=1.1, min_inter=0.3, chunk_s=60):
    """Deteksi run takikardia kompleks lebar / VT berbasis morfologi, tidak bergantung pada lebar QRS absolut
    (yang pada 100 Hz terukur terlalu sempit sehingga VT INCART I30 terlewat).

    1. Denyut dikelompokkan berdasarkan korelasi morfologi QRS 12 sadapan (−80..+120 ms dari R).
       Lebar QRS sinus pasien = kelompok besar dengan QRS tersempit (bukan median semua denyut: pada Holter
       dengan run VT panjang, median semua denyut bisa jadi morfologi VT itu sendiri).
    2. Template sinus dibuat per potongan 60 detik karena morfologi sinus bergeser selama Holter
       (posisi tubuh, elektroda). Kelompok "normal" = kelompok yang tidak lebih lebar dari QRS sinus.
       Potongan tanpa kelompok normal (mis. seluruhnya VT) memakai template potongan terdekat.
    3. Tiap denyut dikorelasikan dengan template normal (nilai maksimum, geser ±40 ms untuk koreksi posisi R).
    4. Run = ≥ 3 denyut berturut-turut dengan korelasi < thr dan RR < 0,6 s (> 100/menit), yang secara
       keseluruhan lebih lebar dari QRS sinus (≥ 1,1×) dan monomorfik (korelasi antar-denyut ≥ 0,3)
       untuk menyingkirkan artefak/bising.
    """
    res = {'runs': [], 'ditolak': [], 'corr': np.full(len(r), np.nan), 'template_ok': False}
    if len(r) < 4:
        return res
    sh = int(0.04 * fs)
    M, ok = _beat_matrix(x, r, fs, pad=0.04)
    if len(M) < 4:
        return res
    rk = r[ok]
    core = M[:, sh:M.shape[1] - sh]                       # segmen tanpa padding (posisi R terdeteksi)
    U = _unit(core)
    # ---- lebar QRS sinus global (maks 800 denyut agar cepat pada Holter panjang) ----
    sel = np.arange(len(U)) if len(U) <= 800 else np.linspace(0, len(U) - 1, 800).astype(int)
    cl = _clusters(U[sel], min_frac=0.03)
    if cl:
        w = [_qrs_width(np.median(core[sel[c]], 0)) for c in cl]
        big = [k for k in range(len(cl)) if len(cl[k]) >= 0.4 * len(cl[0])]
        w_sin = min(w[k] for k in big); res['template_ok'] = True
    else:
        w_sin = _qrs_width(np.median(core, 0))
    w_max = w_sin * min_width_ratio + 1
    res['lebar_sinus_ms'] = _r(w_sin / fs * 1000)
    # ---- template normal per potongan ----
    edges = np.arange(0, rk[-1] + 1, int(chunk_s * fs))[1:-1] if rk[-1] > 1.5 * chunk_s * fs else []
    parts = np.split(np.arange(len(rk)), np.searchsorted(rk, edges))
    T = []
    for idx in parts:
        tp = []
        for c in _clusters(U[idx], min_frac=0.1) if len(idx) >= 3 else []:
            t = np.median(core[idx[c]], 0)
            if _qrs_width(t) <= w_max:
                tp.append(_unit(t[None])[0])
        T.append(tp)
    for i in range(len(T)):                                # potongan tanpa template normal -> potongan terdekat
        if not T[i]:
            near = sorted((abs(j - i), j) for j in range(len(T)) if T[j])
            T[i] = T[near[0][1]] if near else [_unit(np.median(core, 0)[None])[0]]
    # ---- korelasi tiap denyut dengan template normal, geser ±40 ms ----
    L = core.shape[1]; best_c = np.full(len(M), -1.0)
    step = max(1, int(round(fs / 250)))                   # resolusi geser ±4 ms cukup
    shifts = [_unit(M[:, d:d + L]) for d in range(0, 2 * sh + 1, step)]
    for idx, tp in zip(parts, T):
        for t in tp:
            for S in shifts:
                best_c[idx] = np.maximum(best_c[idx], S[idx] @ t)
    corr = np.full(len(r), np.nan); corr[ok] = best_c
    res['corr'] = corr
    # ---- run cepat dengan morfologi berbeda ----
    rr = np.diff(r) / fs
    low = np.nan_to_num(corr, nan=1.0) < thr
    pos = np.cumsum(ok) - 1
    k = 0
    while k < len(r):
        if not low[k]:
            k += 1; continue
        j = k
        # denyut berikutnya ikut run bila morfologi berbeda dan RR ke denyut sebelumnya < max_rr
        while j + 1 < len(r) and low[j + 1] and rr[j] < max_rr:
            j += 1
        n = j - k + 1
        if n >= min_beats:
            rate = 60 / float(np.mean(rr[k:j]))
            rb = [pos[q] for q in range(k, j + 1) if ok[q]]
            Ur = U[rb]
            inter = float(np.median([max(S[rb[q + 1]] @ Ur[q] for S in shifts) for q in range(len(Ur) - 1)])) if len(Ur) > 1 else 0.0
            wr = _qrs_width(np.median(core[rb], 0)) / max(1, w_sin) if rb else 0.0
            run = {'mulai_s': round(float(r[k] / fs), 2), 'denyut': int(n), 'frekuensi': _r(rate),
                   'korelasi_median': round(float(np.nanmedian(corr[k:j + 1])), 2),
                   'korelasi_antar_denyut': round(inter, 2), 'rasio_lebar': round(float(wr), 2)}
            (res['runs'] if wr >= min_width_ratio and inter >= min_inter else res['ditolak']).append(run)
        k = j + 1
    return res


def measure(sig, fs):
    sig = np.asarray(sig, dtype=float)
    out = {'temuan': [], 'peringatan': []}
    dur = len(sig) / fs
    flat, noisy = _quality(sig, fs)
    out['kualitas'] = {'sadapan_datar': flat, 'sadapan_bising': noisy}
    x = _bp(sig, fs, 0.5, 40)
    amp = np.ptp(x, 0)
    r, energy = _detect_qrs(x, fs)
    fr, p = welch(x[:, [1, 6, 7, 8]].mean(1), fs, nperseg=min(len(x), int(4 * fs)))
    band = p[(fr >= 3) & (fr <= 8)].sum() / (p[(fr >= 0.5) & (fr <= 40)].sum() + 1e-12)

    # ---- Asistol: tidak ada kompleks QRS dan amplitudo sangat rendah di semua sadapan ----
    # (a) garis datar: rentang puncak-ke-puncak median < 0,1 mV;
    # (b) garis datar berderau: amplitudo persentil-95 median < 0,1 mV (tahan terhadap satu-dua artefak),
    #     paling banyak 1 lonjakan energi QRS (> 3x median energi), dan bukan pola 3–8 Hz (VF halus).
    #     Divalidasi pada MIT-BIH Malignant Ventricular Arrhythmia DB (episode ASYS) dan PTB-XL fold 9–10.
    dev = np.abs(x - np.median(x, 0))
    amp95 = float(np.median(np.percentile(dev, 95, axis=0)))
    kompleks, _ = find_peaks(energy, height=3 * (np.median(energy) + 1e-12), distance=int(0.25 * fs))
    out['amplitudo_p95_mV'] = round(amp95, 3)
    if np.median(amp) < 0.1 or (amp95 < 0.1 and len(kompleks) <= 1 and band < 0.7):
        out['irama'] = 'Asistol / garis datar'
        dasar = (f'amplitudo median {np.median(amp):.2f} mV' if np.median(amp) < 0.1 else
                 f'amplitudo p95 {amp95:.2f} mV, {len(kompleks)} kompleks QRS dalam {dur:.0f} s')
        out['temuan'].append({'kode': 'ASYST', 'nama': 'Asistol (garis datar)', 'dasar': dasar})
        out['peringatan'].append('Konfirmasi asistol: pastikan semua sadapan terpasang, naikkan gain, dan periksa '
                                 'di lebih dari satu sadapan (bedakan dengan sadapan lepas atau VF halus)')
        out['dapat_dibaca'] = True   # asistol adalah temuan, bukan rekaman yang tidak terbaca
        out['daya_3_8Hz'] = round(float(band), 2)
        return out
    if len(flat) >= 4 or len(noisy) >= 6:
        out['dapat_dibaca'] = False
        out['peringatan'].append(f'Kualitas sinyal buruk: {len(flat)} sadapan datar, {len(noisy)} sadapan bising — hasil tidak dapat diandalkan')
    else:
        out['dapat_dibaca'] = True
        if flat: out['peringatan'].append('Sadapan datar/terlepas: ' + ', '.join(flat))
        if noisy: out['peringatan'].append('Sadapan bising: ' + ', '.join(noisy))

    # ---- VF: tidak ada QRS teratur, aktivitas kacau 3-8 Hz ----
    rr = np.diff(r) / fs
    out['daya_3_8Hz'] = round(float(band), 2)
    # EKG normal PTB-XL: daya 3-8 Hz maksimal ±0,6; VF (CUDB) 0,8-0,9
    if band > 0.7:
        cvv = np.std(rr) / np.mean(rr) if len(rr) > 1 else 1
        if cvv > 0.12 or len(r) < 3:
            out['irama'] = 'Fibrilasi ventrikel (pola kacau tanpa QRS jelas)'
            out['temuan'].append({'kode': 'VF', 'nama': 'Kemungkinan fibrilasi ventrikel', 'dasar': f'{band*100:.0f}% daya pada 3–8 Hz, interval tidak teratur (CV {cvv:.2f})'})
            return out
        out['temuan'].append({'kode': 'WCT', 'nama': 'Gelombang sinusoidal cepat — curigai VT / flutter ventrikel', 'dasar': f'{band*100:.0f}% daya pada 3–8 Hz, teratur'})
    if len(r) < 3:
        out['irama'] = 'Tidak dapat ditentukan (QRS tidak terdeteksi)'
        out['dapat_dibaca'] = False
        return out

    hr = 60 / np.median(rr); cv = np.std(rr) / np.mean(rr)
    succ = np.abs(np.diff(rr)) / np.mean(rr) if len(rr) > 2 else np.array([0])
    out.update({'frekuensi_jantung': _r(float(hr)), 'jumlah_qrs': int(len(r)), 'durasi_detik': round(dur, 1),
                'rr_cv': round(float(cv), 3)})

    tpl, a = _template(x, r, fs)
    rr_s = float(np.median(rr))
    hires = fs >= HIRES_FS
    on, off = _onset_offset(tpl, a, fs, 0.05 if hires else 0.07)
    qrs_ms = (off - on) / fs * 1000
    base = np.median(tpl[max(0, on - int(0.04 * fs)):on + 1], 0)        # garis dasar = segmen PR
    T = tpl - base

    # ---- Morfologi per denyut: QRS lebar / prematur ----
    seg = [(i, x[i - int(0.08 * fs):i + int(0.12 * fs)]) for i in r if i - int(0.08 * fs) >= 0 and i + int(0.12 * fs) <= len(x)]
    ref = tpl[a - int(0.08 * fs):a + int(0.12 * fs)].ravel()
    corr, idx = [], []
    for i, s in seg:
        c = np.corrcoef(ref, s.ravel())[0, 1]; corr.append(c); idx.append(i)
    corr = np.array(corr); idx = np.array(idx)
    prem = np.zeros(len(r), bool)
    sudden = np.zeros(len(r), bool)
    if len(r) > 3:
        med = np.median(rr)
        for k in range(1, len(r)):
            prem[k] = rr[k - 1] < 0.85 * med
            # mendadak: interval sebelumnya normal (bukan perubahan bertahap sinus aritmia)
            sudden[k] = prem[k] and (k < 2 or rr[k - 2] > 0.92 * med) and rr[k - 1] < 0.8 * med
    pvc = pac = 0; kinds = []
    rpos = {v: k for k, v in enumerate(r)}
    for i, c in zip(idx, corr):
        k = rpos[i]
        if prem[k] and c < 0.7: pvc += 1; kinds.append('V')
        elif c < 0.4 and len(r) > 3: pvc += 1; kinds.append('V')
        elif sudden[k] and c >= 0.9: pac += 1; kinds.append('S')
        else: kinds.append('N')
    out['denyut_prematur'] = {'pvc': pvc, 'pac': pac}
    # run denyut berbeda-morfologi yang cepat (>= 3 berturut-turut, > 100/menit) dibanding template sinus -> curigai VT
    vr = _ventricular_runs(x, r, fs)
    runs = vr['runs']
    best_run = max([v['denyut'] for v in runs], default=0)
    out['run_ventrikel'] = runs[:20]
    out['run_ventrikel_terpanjang'] = int(best_run)

    # ---- Interval ----
    lead_t = max([LI['II'], LI['V5'], LI['V2']], key=lambda l: np.abs(T[off + int(0.08 * fs):, l]).max())
    t_lo, t_hi = off + int(0.06 * fs), min(len(T) - 1, a + int(min(0.6 * rr_s, 0.6) * fs))
    qt_ms = qtc_b = qtc_f = None
    if hires and t_hi > t_lo + 5:
        tend = _t_end_hires(T, t_lo, t_hi, fs)
        if tend is not None:
            qt_ms = (tend - on) / fs * 1000
    elif t_hi > t_lo + 5:
        tl = T[t_lo:t_hi, lead_t]; tp = t_lo + int(np.argmax(np.abs(tl)))
        sgn = np.sign(T[tp, lead_t]); d = np.gradient(T[:, lead_t] * sgn)
        after = d[tp:t_hi + int(0.15 * fs)]
        if len(after) > 2 and T[tp, lead_t] * sgn > 0.05:
            j = tp + int(np.argmin(after)); slope = d[j]
            if slope < 0:
                tend = j + (T[j, lead_t] * sgn) / (-slope)  # metode tangen
                qt_ms = (tend - on) / fs * 1000
    if qt_ms is not None:
        if 240 < qt_ms < 700:
            qtc_b = qt_ms / np.sqrt(rr_s); qtc_f = qt_ms / np.cbrt(rr_s)
        else:
            qt_ms = None
    # gelombang P di sadapan II
    pr_ms = None; p_amp = 0.0; p_present = False
    # jendela P: 250 ms sebelum QRS, tidak boleh melewati akhir T denyut sebelumnya (~60% RR setelah R)
    p_lo = max(0, on - int(0.25 * fs), a - int(0.4 * rr_s * fs))
    pw = T[p_lo:on - int(0.03 * fs), LI['II']]
    if len(pw) > 3:
        k = int(np.argmax(np.abs(pw))); p_amp = float(pw[k])
        alt = max(np.abs(T[p_lo:on - int(0.03 * fs), LI[l]]).max() for l in ('V1', 'aVF', 'I'))
        p_present = bool((abs(p_amp) >= 0.05 or alt >= 0.07) and corr.size and np.median(corr) > 0.8)
        if p_present:
            ppos = p_lo + k; po = ppos
            # awal P: titik saat |P| turun di bawah 15% puncak (35% pada resolusi tinggi, sesuai 12SL)
            p_frac = 0.35 if hires else 0.15
            while po > max(p_lo, ppos - int(0.08 * fs)) and abs(T[po, LI['II']]) > p_frac * abs(p_amp):
                po -= 1
            pr_ms = (on - po) / fs * 1000
            if not 60 < pr_ms < 400: pr_ms = None
    out['interval_ms'] = {'PR': None if pr_ms is None else _r(pr_ms), 'QRS': _r(qrs_ms),
                          'QT': None if qt_ms is None else _r(qt_ms),
                          'QTc_Bazett': None if qtc_b is None else _r(qtc_b), 'QTc_Fridericia': None if qtc_f is None else _r(qtc_f)}
    out['gelombang_P'] = {'ada': bool(p_present), 'amplitudo_II_mV': round(p_amp, 2)}

    # ---- Aksis & voltase ----
    area = T[on:off + 1].sum(0) / fs
    ax = float(np.degrees(np.arctan2(area[LI['aVF']], area[LI['I']])))
    out['aksis_derajat'] = _r(ax)
    qamp = np.ptp(T[on:off + 1], 0)
    sok = abs(min(0, T[on:off + 1, LI['V1']].min())) + max(T[on:off + 1, LI['V5']].max(), T[on:off + 1, LI['V6']].max())
    out['voltase'] = {'sokolow_lyon_mV': round(float(sok), 2), 'qrs_ekstremitas_maks_mV': round(float(qamp[:6].max()), 2),
                      'qrs_prekordial_maks_mV': round(float(qamp[6:].max()), 2)}
    # ---- ST & T ----
    jp = min(len(T) - 1, off + int(0.04 * fs))
    st = T[jp]; out['ST_J40_mV'] = {LEADS[i]: round(float(st[i]), 2) for i in range(12)}
    tpeak = {}
    if t_hi > t_lo:
        for l in range(12):
            w = T[t_lo:t_hi, l]; tpeak[LEADS[l]] = float(w[np.argmax(np.abs(w))])

    F = out['temuan']
    def add(kode, nama, dasar): F.append({'kode': kode, 'nama': nama, 'dasar': dasar})
    regular = cv < 0.08 and (succ.max() if len(succ) else 0) < 0.25
    wide = qrs_ms >= 120
    # ---- Irama ----
    if not p_present and not regular and cv > 0.12 and not wide:
        irama = 'Irama tidak teratur tanpa gelombang P (curiga fibrilasi atrium)'
        add('AF?', 'Kemungkinan fibrilasi atrium', f'RR tidak teratur (CV {cv:.2f}), gelombang P tidak jelas')
    elif wide and hr > 100 and regular and not p_present:
        irama = 'Takikardia kompleks lebar'
        add('WCT', 'Takikardia kompleks lebar — curigai takikardia ventrikel', f'QRS {qrs_ms:.0f} ms, {hr:.0f}/menit, teratur, P tidak jelas')
    elif not p_present and regular and not wide and hr > 100:
        irama = 'Takikardia QRS sempit teratur tanpa P (SVT/AVNRT/flutter?)'
        add('SVT?', 'Takikardia supraventrikular (kemungkinan AVNRT atau flutter)', f'{hr:.0f}/menit, teratur, QRS {qrs_ms:.0f} ms, P tidak jelas')
    elif not p_present and regular and not wide and 40 <= hr <= 60:
        irama = 'Kemungkinan irama junctional'
        add('JR?', 'Kemungkinan irama junctional (escape)', f'{hr:.0f}/menit, teratur, QRS sempit, P tidak jelas')
    elif not p_present and wide and 50 <= hr <= 110 and regular:
        irama = 'Kemungkinan irama idioventrikular dipercepat (AIVR)'
        add('AIVR?', 'Kemungkinan irama idioventrikular dipercepat', f'{hr:.0f}/menit, QRS lebar {qrs_ms:.0f} ms, P tidak jelas')
    elif not p_present and wide and hr < 50:
        irama = 'Kemungkinan irama escape ventrikel'
        add('VESC?', 'Kemungkinan irama escape ventrikel', f'{hr:.0f}/menit, QRS lebar')
    elif p_present:
        irama = 'Irama sinus' if p_amp > 0 else 'Irama dengan gelombang P terbalik di II (ektopik atrium/junctional?)'
        if p_amp > 0:
            if hr < 60: add('SB', 'Sinus bradikardia', f'{hr:.0f}/menit')
            elif hr > 100: add('ST', 'Sinus takikardia', f'{hr:.0f}/menit')
            if not regular and cv > 0.08 and pvc + pac <= 1: add('SA', 'Sinus aritmia', f'variasi RR {cv:.2f}')
    else:
        irama = 'Irama tidak dapat dipastikan (gelombang P tidak jelas)'
    out['irama'] = irama

    # ---- Aktivitas atrium terpisah: blok AV derajat 2/3, flutter ----
    xa = x[:, LI['II']].copy(); blank = np.ones(len(xa), bool)
    for i in r:
        blank[max(0, i - int(0.1 * fs)):min(len(xa), i + int(0.45 * fs))] = False
    if blank.sum() > 2 * fs:
        fa, pa = welch(np.where(blank, xa, 0), fs, nperseg=min(len(xa), int(4 * fs)))
        m = (fa >= 3.8) & (fa <= 6.7)
        if pa[m].sum() / (pa[(fa > 0.5) & (fa < 20)].sum() + 1e-12) > 0.6 and not p_present:
            add('AFL?', 'Kemungkinan flutter atrium', f'aktivitas atrium {fa[m][np.argmax(pa[m])]*60:.0f}/menit')
    if True:  # hitung gelombang P di luar kompleks QRS-T
        pk, _ = find_peaks(np.where(blank, _bp(xa[:, None], fs, 1, 15)[:, 0], 0), height=0.05, distance=int(0.2 * fs))
        ppi = np.diff(pk) / fs
        p_reg = len(ppi) > 2 and np.std(ppi) / np.mean(ppi) < 0.2
        p_rate = 60 / np.median(ppi) if len(ppi) > 1 else 0
        if hr < 60 and p_reg and len(pk) >= 1.4 * len(r) and p_rate > 1.4 * hr:
            # P lebih banyak dari QRS
            if regular and cv < 0.05:
                add('3AVB?', 'Kemungkinan blok AV derajat 3 (total)', f'P ±{p_rate:.0f}/menit vs QRS {hr:.0f}/menit, QRS teratur')
            else:
                add('2AVB?', 'Kemungkinan blok AV derajat 2', f'P ±{p_rate:.0f}/menit vs QRS {hr:.0f}/menit')

    # ---- Konduksi, aksis, interval ----
    if pr_ms and pr_ms > 220: add('1AVB', 'Blok AV derajat 1', f'PR {pr_ms:.0f} ms (> 200; ambang otomatis 220)')
    if pr_ms and pr_ms < 120 and wide: add('WPW?', 'PR pendek + QRS lebar (curigai preeksitasi/WPW)', f'PR {pr_ms:.0f} ms, QRS {qrs_ms:.0f} ms')
    if wide:
        v1 = T[on:off + 1, LI['V1']]; v6 = T[on:off + 1, LI['V6']]
        if v1.max() > abs(v1.min()) * 0.8 and v6.min() < -0.1:
            add('RBBB?', 'Pola blok cabang berkas kanan', f'QRS {qrs_ms:.0f} ms, V1 dominan positif (rSR\')')
        elif v1.min() < -abs(v1.max()) and v6.max() > abs(v6.min()):
            add('LBBB?', 'Pola blok cabang berkas kiri', f'QRS {qrs_ms:.0f} ms, V1 dominan negatif, V6 lebar positif')
        else:
            add('IVCD', 'QRS lebar (gangguan konduksi intraventrikular)', f'QRS {qrs_ms:.0f} ms')
    if -90 <= ax < -30: add('LAD', 'Deviasi aksis kiri', f'aksis {ax:.0f}°')
    elif 90 < ax <= 180: add('RAD', 'Deviasi aksis kanan', f'aksis {ax:.0f}°')
    elif ax < -90: add('EAD', 'Aksis ekstrem (northwest)', f'aksis {ax:.0f}°')
    if qtc_b:
        if qtc_b > 490 and qtc_f > 470: add('LQT', 'QT memanjang', f'QTc {qtc_b:.0f} ms (Bazett), {qtc_f:.0f} ms (Fridericia)')
        elif qtc_b < 340: add('SQT', 'QT memendek', f'QTc {qtc_b:.0f} ms (Bazett)')
    if out['voltase']['qrs_ekstremitas_maks_mV'] < 0.5:
        add('LVOLT', 'Voltase QRS rendah', 'QRS < 0,5 mV di semua sadapan ekstremitas')
    cornell = max(0, T[on:off + 1, LI['aVL']].max()) + abs(min(0, T[on:off + 1, LI['V3']].min()))
    out['voltase']['cornell_mV'] = round(float(cornell), 2)
    if sok >= 3.5 or cornell > 2.8:
        add('LVH-V', 'Kriteria voltase LVH', f'Sokolow-Lyon {sok:.1f} mV (≥ 3,5) / Cornell {cornell:.1f} mV (> 2,8)')
    # ---- Denyut prematur ----
    if pvc:
        pat = ''.join(kinds)
        big = 'NV' * 3 in pat or 'VN' * 3 in pat
        add('PVC', f'Kontraksi ventrikel prematur ({pvc}× dalam {dur:.0f} s)' + (' — pola bigemini' if big else ''), 'denyut prematur dengan morfologi berbeda')

    if best_run >= 3:
        lr = max(runs, key=lambda v: v['denyut'])
        jenis = 'sustained' if (lr['denyut'] - 1) * 60 / lr['frekuensi'] >= 30 else 'non-sustained'
        add('NSVT?', f'{best_run} denyut berbeda-morfologi berturut-turut > 100/menit (curigai VT {jenis})',
            f"{len(runs)} run; QRS lebih lebar dan berbeda dari template sinus pasien (korelasi < 0,75); "
            f"terpanjang mulai detik {_r(lr['mulai_s'])}, {lr['frekuensi']}/menit")
    if pac: add('PAC', f'Kontraksi atrium prematur ({pac}× dalam {dur:.0f} s)', 'denyut prematur dengan morfologi QRS sama')
    # ---- ST/T ----
    if not wide:
        for g, ls in GROUPS.items():
            lim = 0.25 if g in ('septal', 'anterior') else 0.1
            el = [l for l in ls if st[LI[l]] >= lim]
            if len(el) >= 2:
                add('STE', f'Elevasi ST di sadapan {g} ({", ".join(el)})', 'ST J+40 ms ≥ ' + ('0,25' if lim == 0.25 else '0,1') + ' mV di ≥ 2 sadapan bersebelahan')
            dep = [l for l in ls if st[LI[l]] <= -0.1]
            if len(dep) >= 2:
                add('STD', f'Depresi ST di sadapan {g} ({", ".join(dep)})', 'ST J+40 ms ≤ −0,1 mV di ≥ 2 sadapan bersebelahan')
        inv = [l for g, ls in GROUPS.items() for l in ls if tpeak.get(l, 0) < -0.15 and l not in ('aVR', 'V1', 'III', 'aVL')]
        if len(inv) >= 2: add('TINV', 'Inversi gelombang T (' + ', '.join(inv) + ')', 'puncak T < −0,15 mV')
    return out


if __name__ == '__main__':
    import sys, json, os
    sys.path.insert(0, os.path.dirname(__file__))
    from predict import load_signal
    s, fs = load_signal(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else None)
    print(json.dumps(measure(s, fs), indent=1, ensure_ascii=False))
