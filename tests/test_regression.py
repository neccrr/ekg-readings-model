"""Kasus regresi: 5 contoh PTB-XL di contoh/, EKG hasil digitalisasi, fibrilasi ventrikel, dan asistol."""
import os

import numpy as np
import pytest

from conftest import CONTOH, CONTOH_FILES, P, contoh, flat_signal, vf_signal

# Probabilitas superclass model 58 label saat suite ini dibuat. Toleransi 0,02 menangkap perubahan
# bobot/pra-proses yang diam-diam, tanpa gagal karena perbedaan kecil antar versi PyTorch/BLAS.
EXPECTED = {
    'ekg_normal.csv': ({'NORM': 0.966, 'MI': 0.005, 'STTC': 0.003, 'CD': 0.008, 'HYP': 0.001}, ['SR'], 'Kemungkinan EKG normal'),
    'ekg_mi.csv': ({'NORM': 0.751, 'MI': 0.604, 'STTC': 0.001, 'CD': 0.003, 'HYP': 0.001}, ['IMI', 'QWAVE'], 'Abnormal: '),
    'ekg_sttc.csv': ({'NORM': 0.160, 'MI': 0.014, 'STTC': 0.912, 'CD': 0.013, 'HYP': 0.016}, ['NDT', 'NST_'], 'Abnormal: '),
    'ekg_cd.csv': ({'NORM': 0.253, 'MI': 0.009, 'STTC': 0.072, 'CD': 0.810, 'HYP': 0.013}, ['LAFB'], 'Abnormal: '),
    'ekg_hyp.csv': ({'NORM': 0.076, 'MI': 0.488, 'STTC': 0.067, 'CD': 0.022, 'HYP': 0.867}, ['LVH', 'VCLVH'], 'Abnormal: '),
}
REPORT_ITEM = {'ekg_mi.csv': 'Infark miokard (lokasi)', 'ekg_cd.csv': 'Hemiblok anterior kiri (LAFB)',
               'ekg_hyp.csv': 'Hipertrofi ventrikel', 'ekg_sttc.csv': 'Depresi ST / iskemia'}


def positives(out):
    return {b['nama'] for k in out['laporan'] for b in k['butir'] if b['positif']}


def test_all_contoh_covered():
    assert set(CONTOH_FILES) == set(EXPECTED)


@pytest.mark.parametrize('name', sorted(EXPECTED))
def test_contoh(name, model):
    sup, codes, prefix = EXPECTED[name]
    out = P.predict_signal(*contoh(name), model)
    got = {h['kode']: h['probabilitas'] for h in out['hasil']}
    for k, v in sup.items():
        assert got[k] == pytest.approx(v, abs=0.02), k
    pos_codes = {k['kode'] for k in out['kode'] if k['positif']}
    assert set(codes) <= pos_codes
    assert out['kesimpulan'].startswith(prefix)
    if name in REPORT_ITEM:
        assert REPORT_ITEM[name] in positives(out)
    assert out['pengukuran']['dapat_dibaca'] is True
    temuan = {t['kode'] for t in out['pengukuran']['temuan']}
    assert not temuan & {'VF', 'ASYST'}, 'positif palsu VF/asistol pada EKG PTB-XL'


def test_contoh_superclass_ranking(model):
    """Superclass yang menjadi nama file harus positif."""
    for name, cls in [('ekg_mi.csv', 'MI'), ('ekg_sttc.csv', 'STTC'), ('ekg_cd.csv', 'CD'), ('ekg_hyp.csv', 'HYP'), ('ekg_normal.csv', 'NORM')]:
        out = P.predict_signal(*contoh(name), model)
        assert next(h for h in out['hasil'] if h['kode'] == cls)['positif'], name


def test_digitized_lvh(model):
    sig, fs = P.load_signal(os.path.join(CONTOH, 'digitasi', 'lvhlah_12sadapan_10s_100Hz.csv'), 100)
    out = P.predict_signal(sig, fs, model)
    lvh = next(k for k in out['kode'] if k['kode'] == 'LVH')
    assert lvh['positif'] and lvh['probabilitas'] == pytest.approx(0.61, abs=0.03)
    assert 'Hipertrofi ventrikel' in positives(out)


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_ventricular_fibrillation(model, seed):
    out = P.predict_signal(vf_signal(seed=seed), 100, model)
    m = out['pengukuran']
    assert m['irama'].startswith('Fibrilasi ventrikel')
    assert 'VF' in {t['kode'] for t in m['temuan']}
    assert m['daya_3_8Hz'] > 0.7
    assert 'Fibrilasi ventrikel' in positives(out)
    assert 'Fibrilasi ventrikel' in out['kesimpulan']


@pytest.mark.parametrize('sd', [0.0, 0.005])
def test_asystole(model, sd):
    out = P.predict_signal(flat_signal(sd=sd), 100, model)
    m = out['pengukuran']
    assert m['irama'] == 'Asistol / garis datar'
    assert 'ASYST' in {t['kode'] for t in m['temuan']}
    assert 'Asistol' in positives(out)


def test_long_recording_windows(model):
    """Rekaman 70 s (> 60 s) memakai jendela tanpa tumpang tindih."""
    sig = np.tile(contoh('ekg_normal.csv')[0], (7, 1))
    out = P.predict_signal(sig, 100, model)
    assert out['jumlah_jendela'] == 7 and out['durasi_detik'] == 70


def test_too_short_rejected(model):
    with pytest.raises(ValueError, match='terlalu pendek'):
        P.predict_signal(np.zeros((300, 12), np.float32), 100, model)
