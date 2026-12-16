"""Digitalisasi gambar EKG 12 sadapan format 3x4 + strip ritme (contoh: ecglibrary.com/lvhlah.gif).

Pemakaian:
  python tools/digitize.py gambar.png rows.npy [--overlay cek.png] [--speed 25] [--gain 10]

Tata letak dan skala dideteksi otomatis dari gambar:
  1. Grid kertas: piksel berwarna (merah/merah muda/hijau, saturasi tinggi) dipisahkan dari jejak hitam,
     lalu FFT 1D dari proyeksi grid memberi jarak kotak (px/mm). px/detik = px/mm x kecepatan (25 mm/s).
  2. Pulsa kalibrasi (persegi 1 mV x 0,2 s) di tiap baris: tingginya = px/mV, kaki pulsa = garis dasar
     baris itu, sisi kanannya = awal jejak (t = 0).
  3. Kolom: 4 kolom x 2,5 s dari awal jejak. Bila gambar tanpa grid (mis. lvhlah.gif), px/detik
     diambil dari garis pemisah antar-kolom, lalu panjang strip ritme (10 s), lalu lebar pulsa (0,2 s).
Semua nilai bisa ditimpa manual (--px-mv, --px-s, --x0, --base). Parameter terdeteksi dicetak sebagai JSON;
pakai --overlay untuk menyimpan gambar cek (jejak hasil + garis dasar + batas kolom di atas gambar asli).
"""
import argparse, json, sys
import numpy as np
from PIL import Image, ImageDraw

LEAD_S, N_COLS, STRIP_S = 2.5, 4, 10.0
REF_PX_MV = 31.0   # resolusi gambar contoh; jendela penelusuran diskalakan relatif terhadap ini


# ---------------------------------------------------------------- pemisahan jejak vs grid
def split_masks(rgb, thr=128, sat_max=60):
    """Jejak = gelap dan tidak berwarna; grid = berwarna (merah muda/merah/hijau/biru) dan bukan putih."""
    rgb = rgb.astype(np.int16)
    lum = rgb.mean(-1)
    sat = rgb.max(-1) - rgb.min(-1)
    trace = (lum < thr) & (sat < sat_max)
    grid = (sat >= 25) & (lum < 250) & ~trace
    return trace, grid


# ---------------------------------------------------------------- grid: FFT 1D
def _spectrum(profile, pad=8):
    p = profile.astype(float) - profile.mean()
    n = len(p)
    p = p * np.hanning(n)
    F = np.abs(np.fft.rfft(p, n * pad))
    f = np.fft.rfftfreq(n * pad)   # siklus per piksel
    return f, F


def _peak_near(f, F, f0, tol=0.04):
    m = (f > f0 * (1 - tol)) & (f < f0 * (1 + tol))
    return F[m].max() if m.any() else 0.0


def grid_period(mask, axis, min_px=2.5, max_px=120.0):
    """Periode grid (px) sepanjang satu sumbu dari proyeksi mask grid.
    Mengembalikan (periode_dasar, f, F) dengan periode_dasar = puncak terendah-frekuensi yang kuat."""
    prof = mask.sum(axis=axis)
    if prof.sum() < 0.002 * mask.size:   # hampir tidak ada piksel grid
        return None, None, None
    f, F = _spectrum(prof)
    band = (f >= 1 / max_px) & (f <= 1 / min_px)
    if not band.any():
        return None, None, None
    Fb = np.where(band, F, 0)
    peak = Fb.max()
    noise = np.median(F[band]) + 1e-9
    if peak < 6 * noise:   # tidak ada periodisitas yang jelas
        return None, None, None
    # puncak lokal yang kuat (>= 25% puncak tertinggi); ambil frekuensi terendah = periode dasar grid
    loc = np.where((Fb[1:-1] > Fb[:-2]) & (Fb[1:-1] >= Fb[2:]) & (Fb[1:-1] >= 0.25 * peak))[0] + 1
    i = loc[0]
    # interpolasi parabola untuk presisi sub-bin
    a, b, c = F[i - 1], F[i], F[i + 1]
    d = 0.5 * (a - c) / (a - 2 * b + c + 1e-12)
    fi = f[i] + d * (f[1] - f[0])
    return 1.0 / fi, f, F


def detect_grid(grid_mask, pulse_h=None, gain=10.0):
    """px/mm horizontal & vertikal. Periode dasar bisa kotak kecil (1 mm) atau kotak besar (5 mm):
    dibedakan lewat tinggi pulsa kalibrasi (gain x mm) bila ada, atau lewat harmonik ke-5 yang menonjol."""
    out = {}
    for name, axis in (('x', 0), ('y', 1)):
        P, f, F = grid_period(grid_mask, axis)
        if P is None:
            return None
        cands = [P, P / 5]
        if pulse_h:   # pilih kandidat yang membuat pulsa paling dekat ke `gain` mm
            mm = min(cands, key=lambda c: abs(np.log(pulse_h / c / gain)) if c >= 1.5 else 9)
        else:
            f0 = 1 / P
            h4, h5, h6 = (_peak_near(f, F, k * f0) for k in (4, 5, 6))
            # garis 1 mm di atas garis 5 mm -> harmonik ke-5 jauh lebih kuat dari tetangganya
            mm = P / 5 if (P / 5 >= 1.5 and h5 > 1.5 * max(h4, h6)) else P
        out[name] = float(mm)
    return out


# ---------------------------------------------------------------- utilitas run vertikal
def runs(col, lo=0, hi=None):
    hi = len(col) if hi is None else hi
    ys = np.where(col[lo:hi])[0] + lo
    if len(ys) == 0:
        return []
    out, s = [], ys[0]
    for a, b in zip(ys[:-1], ys[1:]):
        if b != a + 1:
            out.append((s, a)); s = b
    out.append((s, ys[-1]))
    return out


def line_thickness(trace):
    """Tebal garis jejak (px): median panjang run vertikal pendek (bagian datar jejak)."""
    lens = []
    for x in range(0, trace.shape[1], max(1, trace.shape[1] // 200)):
        lens += [b - a + 1 for a, b in runs(trace[:, x])]
    lens = [l for l in lens if l <= 8]
    return int(np.median(lens)) if lens else 1


# ---------------------------------------------------------------- pulsa kalibrasi
def find_pulses(trace, thick):
    """Cari pulsa persegi: dua sisi vertikal sepanjang h dengan atap horizontal penuh dan dalam kosong."""
    H, W = trace.shape
    min_h, max_h = max(8, H // 50), H // 3
    # lebarkan horizontal setebal garis agar sisi vertikal yang bergeser 1 px tetap satu run
    wide = trace.copy()
    for k in range(1, thick + 1):
        wide[:, :-k] |= trace[:, k:]
    verts = {}   # x -> daftar run vertikal panjang
    for x in range(W):
        rs = [r for r in runs(wide[:, x]) if min_h <= r[1] - r[0] + 1 <= max_h]
        if rs:
            verts[x] = rs
    pulses = []
    xs = sorted(verts)
    for x1 in xs:
        for (t1, b1) in verts[x1]:
            h = b1 - t1
            for x2 in range(x1 + 2 * thick + 3, min(W, x1 + int(1.2 * h) + 1)):
                for (t2, b2) in verts.get(x2, []):
                    if abs(t1 - t2) > thick + 2 or abs(b1 - b2) > thick + 3:
                        continue
                    if not 0.2 <= (x2 - x1) / h <= 1.2:   # 0,2 s : 1 mV -> 5 mm : 10 mm pada 25 mm/s
                        continue
                    top = min(t1, t2)
                    roof = trace[top:top + thick + 1, x1:x2 + 1].any(0).mean()
                    inner = trace[top + thick + 2:min(b1, b2) - thick - 1, x1 + thick + 1:x2 - thick]
                    if roof < 0.85 or (inner.size and inner.mean() > 0.15):
                        continue
                    pulses.append(dict(x1=x1 + thick, x2=x2, top=int(top), bot=int(max(b1, b2))))
    # gabungkan duplikat (sisi tebal beberapa piksel -> banyak pasangan untuk satu pulsa)
    pulses.sort(key=lambda p: (p['top'], p['x1']))
    merged = []
    for p in pulses:
        q = next((q for q in merged if abs(q['top'] - p['top']) <= 4 and abs(q['x1'] - p['x1']) <= 6), None)
        if q is None:
            merged.append(dict(p))
        else:
            q['x1'] = min(q['x1'], p['x1']); q['x2'] = max(q['x2'], p['x2']); q['bot'] = max(q['bot'], p['bot'])
    for p in merged:
        p['h'] = p['bot'] - p['top'] + 1 - (thick - 1)   # jarak antar garis tengah
        p['w'] = p['x2'] - p['x1'] + 1 - (thick - 1)
        p['base'] = p['bot'] - (thick - 1) / 2
    return merged


def profile_rows(trace, n_rows):
    """Cadangan bila pulsa tidak ditemukan: garis dasar = puncak proyeksi horizontal jejak."""
    H = trace.shape[0]
    p = trace.sum(1).astype(float)
    k = max(3, H // 100)
    p = np.convolve(p, np.ones(k) / k, 'same')
    sep = H // (n_rows + 2)
    peaks = []
    for i in np.argsort(-p):
        if all(abs(i - j) > sep for j in peaks):
            peaks.append(int(i))
        if len(peaks) == n_rows:
            break
    return sorted(peaks)


# ---------------------------------------------------------------- deteksi tata letak
def separator_score(trace, base, px_mv, x0, px_s, rows=3):
    """Pemisah antar-kolom = garis vertikal pendek di x yang sama di semua baris 3x4.
    Mengembalikan px/s yang paling cocok di sekitar tebakan awal px_s (atau None)."""
    H, W = trace.shape
    def vlen(r, x):
        b = int(round(base[r])); lo, hi = max(0, b - int(px_mv)), min(H, b + int(px_mv))
        return max([e - s + 1 for s, e in runs(trace[:, x], lo, hi) if s - 3 <= b <= e + 3] or [0])
    s = np.array([min(vlen(r, x) for r in range(rows)) for x in range(W)], float)
    best = None
    for ps in np.arange(px_s * 0.85, px_s * 1.15, 0.05):
        xs = [x0 + k * LEAD_S * ps for k in (1, 2, 3)]
        if xs[-1] + 2 >= W:
            continue
        sc = sum(s[int(round(x)) - 1:int(round(x)) + 2].max() for x in xs)
        if best is None or sc > best[0] + 1e-9:
            best = (sc, ps)
    if best and best[0] >= 3 * max(4, 0.15 * px_mv):
        # pertajam: rata-rata posisi pemisah yang terdeteksi
        ps = best[1]; pos = []
        for k in (1, 2, 3):
            c = int(round(x0 + k * LEAD_S * ps)); w = s[c - 2:c + 3]
            pos.append((c - 2 + np.argmax(w) - x0) / (k * LEAD_S))
        return float(np.mean(pos))
    return None


def detect_layout(rgb, n_rows=4, speed=25.0, gain=10.0, thr=128):
    trace, grid_mask = split_masks(rgb, thr)
    H, W = trace.shape
    thick = line_thickness(trace)
    info = {'size': [W, H], 'line_px': thick}

    pulses = find_pulses(trace, thick)
    # satu pulsa per baris: pilih yang tingginya konsisten (median) dan paling kiri di tiap pita y
    if pulses:
        hmed = np.median([p['h'] for p in pulses])
        pulses = [p for p in pulses if abs(p['h'] - hmed) <= 0.15 * hmed]
    info['pulses'] = len(pulses)
    pulse_h = float(np.median([p['h'] for p in pulses])) if pulses else None
    pulse_w = float(np.median([p['w'] for p in pulses])) if pulses else None

    mm = detect_grid(grid_mask, pulse_h, gain)
    info['px_mm'] = None if mm is None else {k: round(v, 3) for k, v in mm.items()}

    # px/mV: grid lebih presisi (FFT) bila pulsa mengonfirmasi gain standar; gain lain -> ikuti pulsa
    if pulse_h and mm and abs(pulse_h / (mm['y'] * gain) - 1) <= 0.08:
        px_mv, src_mv = mm['y'] * gain, 'grid (dikonfirmasi pulsa)'
    elif pulse_h:
        px_mv, src_mv = pulse_h, 'pulsa kalibrasi'
    elif mm:
        px_mv, src_mv = mm['y'] * gain, 'grid'
    else:
        raise SystemExit('Tidak menemukan pulsa kalibrasi maupun grid; beri --px-mv secara manual.')

    # garis dasar per baris + awal jejak
    bases = profile_rows(trace, n_rows)
    x0s = []
    for p in pulses:
        r = int(np.argmin([abs(p['base'] - b) for b in bases]))
        if abs(p['base'] - bases[r]) < 0.6 * px_mv:
            bases[r] = p['base']
            if p['x1'] < W / 3:   # t = 0 di garis tengah sisi kanan pulsa (garis 1 px: kolom sesudahnya)
                x0s.append(int(np.floor(p['x2'] - (thick - 1) / 2 + 1)))
    bases = sorted(bases)
    x0 = int(np.median(x0s)) if x0s else None

    # titik akhir strip ritme (baris terbawah): kolom terakhir yang memuat jejak di sekitar garis dasar
    def last_col(b):
        lo, hi = max(0, int(b - 2 * px_mv)), min(H, int(b + 2 * px_mv))
        cols = np.where(trace[lo:hi].any(0))[0]
        return int(cols.max()) if len(cols) else W - 1
    if x0 is None:   # tanpa pulsa: jejak mulai di kolom pertama yang memuat jejak di baris pertama
        lo, hi = max(0, int(bases[0] - px_mv)), min(H, int(bases[0] + px_mv))
        x0 = int(np.where(trace[lo:hi].any(0))[0].min())

    # px/s: grid > pemisah kolom > panjang strip ritme > lebar pulsa
    est = []
    if pulse_w:
        est.append(('lebar pulsa 0,2 s', pulse_w / 0.2))
    if n_rows == 4:
        est.append(('panjang strip ritme', (last_col(bases[3]) + 1 - x0) / STRIP_S))
    if mm:
        px_s, src_s = mm['x'] * speed, 'grid'
    else:
        guess = est[-1][1] if est else W / STRIP_S
        sep = separator_score(trace, bases, px_mv, x0, guess, rows=min(3, n_rows))
        if sep:
            px_s, src_s = sep, 'pemisah kolom'
        elif est:
            src_s, px_s = est[-1]
        else:
            raise SystemExit('Tidak bisa menentukan px/detik; beri --px-s secara manual.')
    info.update(px_mv=round(px_mv, 2), px_mv_from=src_mv, px_s=round(px_s, 2), px_s_from=src_s,
                x0=x0, base=[round(float(b), 1) for b in bases])
    for name, v in est:
        if abs(v / px_s - 1) > 0.1:
            info.setdefault('peringatan', []).append(f'{name} memberi {v:.1f} px/s (beda >10%); cek kecepatan kertas')
    return info, trace


# ---------------------------------------------------------------- penelusuran jejak
def trace_seg(im, b, px_mv, xa, xb):
    """Telusuri jejak satu segmen [xa, xb) mulai dari garis dasar b; pulih otomatis bila hilang."""
    H = im.shape[0]
    k = px_mv / REF_PX_MV
    win, j1, j2, rec = int(round(170 * k)), 45 * k, 25 * k, 12 * k
    lo, hi = max(0, int(round(b)) - win), min(H, int(round(b)) + win)
    y, lost = float(b), 0
    xs, vs = [], []
    for x in range(xa, xb):
        rs = runs(im[:, x], lo, hi)
        touch = [r for r in rs if r[0] - 2 <= y <= r[1] + 2]
        if not touch:   # celah antar-kolom pada lonjakan curam: cari run terdekat
            lim = j1 if lost < 3 else j2
            cand = [r for r in rs if min(abs(r[0] - y), abs(r[1] - y)) <= lim]
            if lost >= 3:  # pulihkan dekat garis dasar
                cand = [r for r in rs if r[0] - rec <= b <= r[1] + rec] or cand
            touch = sorted(cand, key=lambda r: min(abs(r[0] - y), abs(r[1] - y)))[:1]
        if touch:
            r = touch[0]; lost = 0
            if r[1] - r[0] <= 2:
                y = (r[0] + r[1]) / 2
            else:
                y = float(r[0] if abs(r[0] - y) > abs(r[1] - y) else r[1])
            xs.append(x); vs.append((b - y) / px_mv)
        else:
            lost += 1
    return np.array(xs), np.array(vs)


def digitize(im, P, fs=100):
    """im: mask jejak (bool). P: dict px_mv, px_s, x0, base. Mengembalikan array (baris, 10 s x fs)."""
    H, W = im.shape
    px_mv, px_s, x0, base = P['px_mv'], P['px_s'], P['x0'], P['base']
    T = np.arange(0, STRIP_S, 1 / fs)
    edge, start = int(round(0.08 * px_s)), int(round(0.04 * px_s))
    bounds = [x0 + start] + [int(round(x0 + k * LEAD_S * px_s)) for k in (1, 2, 3)] + [min(W, int(round(x0 + STRIP_S * px_s)))]
    rows = []
    for row, b in enumerate(base):
        rhythm = row >= 3
        segs = [(bounds[0], bounds[-1])] if rhythm else \
            [(bounds[k] + (edge if k else 0), bounds[k + 1] - edge) for k in range(N_COLS)]
        xs_all, vs_all = [], []
        for xa, xb in segs:
            xs, vs = trace_seg(im, b, px_mv, xa, min(xb, W))
            xs_all += list(xs); vs_all += list(vs)
        xs_all, vs_all = np.array(xs_all), np.array(vs_all)
        t = (xs_all - x0) / px_s
        y = np.interp(T, t, vs_all)
        # tandai celah > 30 ms tanpa data
        idx = np.clip(np.searchsorted(t, T), 1, len(t) - 1)
        dist = np.minimum(np.abs(t[idx] - T), np.abs(t[idx - 1] - T))
        y[dist > 0.03] = np.nan
        if not rhythm:  # zona garis pemisah antar-kolom dikosongkan
            for k in (1, 2, 3):
                y[(T > LEAD_S * k - 0.08) & (T < LEAD_S * k + 0.08)] = np.nan
        rows.append(y)
    return np.stack(rows)


def save_overlay(rgb, P, rows, path, fs=100):
    img = Image.fromarray(rgb).convert('RGB')
    d = ImageDraw.Draw(img)
    W, H = img.size
    for b in P['base']:
        d.line([(0, b), (W, b)], fill=(0, 160, 255), width=1)
    for k in range(N_COLS + 1):
        x = P['x0'] + k * LEAD_S * P['px_s']
        d.line([(x, 0), (x, H)], fill=(0, 200, 0), width=1)
    for b, y in zip(P['base'], rows):
        pts = [(P['x0'] + i / fs * P['px_s'], b - v * P['px_mv']) for i, v in enumerate(y) if np.isfinite(v)]
        for p, q in zip(pts[:-1], pts[1:]):
            if q[0] - p[0] < 2 * P['px_s'] / fs:
                d.line([p, q], fill=(230, 0, 0), width=1)
    img.save(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('image'); ap.add_argument('out_npy')
    ap.add_argument('--speed', type=float, default=25.0, help='kecepatan kertas mm/s (default 25)')
    ap.add_argument('--gain', type=float, default=10.0, help='gain mm/mV (default 10)')
    ap.add_argument('--rows', type=int, default=4, help='jumlah baris jejak (3x4 + strip ritme = 4)')
    ap.add_argument('--thr', type=int, default=128, help='ambang luminans jejak (0-255)')
    ap.add_argument('--px-mv', type=float); ap.add_argument('--px-s', type=float)
    ap.add_argument('--x0', type=int); ap.add_argument('--base', type=float, nargs='+')
    ap.add_argument('--overlay', help='simpan gambar cek hasil digitalisasi')
    a = ap.parse_args(argv)

    rgb = np.array(Image.open(a.image).convert('RGB'))
    P, trace = detect_layout(rgb, a.rows, a.speed, a.gain, a.thr)
    for k in ('px_mv', 'px_s', 'x0', 'base'):
        v = getattr(a, k)
        if v is not None:
            P[k] = v
            if k in ('px_mv', 'px_s'):
                P[k + '_from'] = 'manual'
    print(json.dumps(P, ensure_ascii=False))
    for w in P.get('peringatan', []):
        print('PERINGATAN:', w, file=sys.stderr)
    rows = digitize(trace, P)
    np.save(a.out_npy, rows)
    print('cakupan per baris (s):', [round(float(np.isfinite(r).sum()) / 100, 2) for r in rows])
    if a.overlay:
        save_overlay(rgb, P, rows, a.overlay)
    return P, rows


if __name__ == '__main__':
    main()
