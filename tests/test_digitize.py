"""Uji tools/digitize.py pada EKG kertas sintetis (grid merah muda, pulsa kalibrasi, 3x4 + strip ritme).

Sinyal contoh/ dirender ke gambar dengan resolusi berbeda, lalu didigitalisasi ulang tanpa konstanta
manual: skala harus terdeteksi dan sinyal hasil harus berkorelasi tinggi dengan sinyal asli.
Jalankan: python -m pytest tests/test_digitize.py -q
"""
import os, sys
import numpy as np
import pytest
from PIL import Image, ImageDraw

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import digitize as D  # noqa: E402

LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
LAYOUT = [['I', 'aVR', 'V1', 'V4'], ['II', 'aVL', 'V2', 'V5'], ['III', 'aVF', 'V3', 'V6']]


def load(name):
    X = np.loadtxt(os.path.join(ROOT, 'contoh', name), delimiter=',', skiprows=1)
    return {l: X[:, i] for i, l in enumerate(LEADS)}


def render(sig, px_mm, fs=100, ss=3, margin_mm=6, row_mm=45, grid=True):
    """Gambar EKG 25 mm/s, 10 mm/mV. Dirender `ss` kali lebih besar lalu diperkecil (antialias)."""
    s = px_mm * ss
    W = int((margin_mm * 2 + 5 + 250 + 4) * s)
    H = int((row_mm * 4 + 12) * s)
    img = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(img)
    if grid:
        for k in range(int(W / s) + 1):
            d.line([(k * s, 0), (k * s, H)], fill=(240, 120, 140) if k % 5 == 0 else (250, 200, 210),
                   width=max(1, int(s / 4)) if k % 5 == 0 else 1)
        for k in range(int(H / s) + 1):
            d.line([(0, k * s), (W, k * s)], fill=(240, 120, 140) if k % 5 == 0 else (250, 200, 210),
                   width=max(1, int(s / 4)) if k % 5 == 0 else 1)
    lw = max(2, int(round(0.35 * s)))
    x_pulse = margin_mm * s
    x0 = x_pulse + 5 * s            # jejak mulai tepat setelah pulsa (0,2 s = 5 mm)
    bases, truth = [], []
    for r in range(4):
        b = (10 + r * row_mm + 18) * s
        bases.append(b)
        # pulsa kalibrasi 1 mV x 0,2 s
        d.line([(x_pulse - 2 * s, b), (x_pulse, b), (x_pulse, b - 10 * s), (x0, b - 10 * s), (x0, b)],
               fill='black', width=lw, joint='curve')
        y = np.full(len(sig['I']), np.nan)
        if r < 3:
            for c, l in enumerate(LAYOUT[r]):
                m = slice(int(2.5 * c * fs), int(2.5 * (c + 1) * fs))
                y[m] = sig[l][m]
                if c:   # garis pemisah kolom
                    xs = x0 + 2.5 * c * 25 * s
                    d.line([(xs, b - 3 * s), (xs, b + 3 * s)], fill='black', width=lw)
        else:
            y = sig['II'].copy()
        truth.append(y)
        t = np.arange(len(y)) / fs
        pts = [(x0 + ti * 25 * s, b - v * 10 * s) for ti, v in zip(t, y)]
        for k in range(len(pts) - 1):
            if np.isfinite(y[k]) and np.isfinite(y[k + 1]) and (r == 3 or int(k / 250) == int((k + 1) / 250)):
                d.line([pts[k], pts[k + 1]], fill='black', width=lw)
    img = img.resize((W // ss, H // ss), Image.LANCZOS)
    return np.array(img), np.stack(truth), dict(x0=x0 / ss, base=[b / ss for b in bases])


def score(rows, truth):
    """Korelasi per segmen 2,5 s dibanding sinyal asli (median, terburuk). Pergeseran +-1 sampel (10 ms,
    kira-kira 1 px pada resolusi rendah) ditoleransi: kompleks QRS yang runcing membuat korelasi
    sangat peka terhadap pergeseran satu piksel."""
    cs = []
    for r in range(4):
        for c in range(4):
            m = slice(250 * c + 10, 250 * (c + 1) - 10)
            a, b = rows[r][m], truth[r][m]
            best = -1
            for lag in (-1, 0, 1):
                aa = np.roll(a, lag)
                ok = np.isfinite(aa) & np.isfinite(b)
                if ok.sum() > 100 and np.std(b[ok]) > 0.02:
                    best = max(best, np.corrcoef(aa[ok], b[ok])[0, 1])
            if best > -1:
                cs.append(best)
    return float(np.median(cs)), float(np.min(cs))


@pytest.mark.parametrize('name,px_mm', [('ekg_hyp.csv', 4.0), ('ekg_normal.csv', 6.3), ('ekg_mi.csv', 8.0)])
def test_grid_image_autodetect(name, px_mm):
    rgb, truth, geo = render(load(name), px_mm)
    P, trace = D.detect_layout(rgb)
    assert P['px_s_from'] == 'grid'
    assert P['px_mm']['x'] == pytest.approx(px_mm, rel=0.01)
    assert P['px_mv'] == pytest.approx(10 * px_mm, rel=0.01)
    assert P['px_s'] == pytest.approx(25 * px_mm, rel=0.01)
    assert abs(P['x0'] - geo['x0']) <= 2
    assert np.allclose(P['base'], geo['base'], atol=2)
    rows = D.digitize(trace, P)
    med, worst = score(rows, truth)
    assert med > 0.9 and worst > 0.75, (med, worst)


def test_gridless_image_uses_separators():
    rgb, truth, geo = render(load('ekg_sttc.csv'), 3.0, grid=False)
    P, trace = D.detect_layout(rgb)
    assert P['px_mm'] is None
    assert P['px_s_from'] == 'pemisah kolom'
    assert P['px_s'] == pytest.approx(75, rel=0.02)
    rows = D.digitize(trace, P)
    med, _ = score(rows, truth)
    assert med > 0.9, med


def test_manual_override_matches_constants(tmp_path):
    """Nilai manual (--px-mv dst.) menimpa deteksi, seperti konstanta lama di gambar lvhlah."""
    rgb, _, _ = render(load('ekg_cd.csv'), 3.0, grid=False)
    f = tmp_path / 'x.png'; Image.fromarray(rgb).save(f)
    P, rows = D.main([str(f), str(tmp_path / 'r.npy'), '--px-mv', '31', '--px-s', '74.4', '--x0', '26',
                      '--base', '123', '241', '359', '475'])
    assert (P['px_mv'], P['px_s'], P['x0'], P['base']) == (31.0, 74.4, 26, [123.0, 241.0, 359.0, 475.0])
    assert rows.shape == (4, 1000)
