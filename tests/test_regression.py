"""Kasus regresi: 5 contoh PTB-XL di contoh/, EKG hasil digitalisasi, fibrilasi ventrikel, dan asistol."""
import os

import numpy as np
import pytest

from conftest import CONTOH, CONTOH_FILES, P, contoh, flat_signal, vf_signal

# Probabilitas superclass model 58 label (setelah kalibrasi suhu, PR #5). Toleransi 0,02 menangkap perubahan
# bobot/pra-proses yang diam-diam, tanpa gagal karena perbedaan kecil antar versi PyTorch/BLAS.
EXPECTED = {
    'ekg_normal.csv': ({'NORM': 0.930, 'MI': 0.033, 'STTC': 0.011, 'CD': 0.018, 'HYP': 0.004}, ['SR'], 'Kemungkinan EKG normal'),
    'ekg_mi.csv': ({'NORM': 0.811, 'MI': 0.333, 'STTC': 0.002, 'CD': 0.009, 'HYP': 0.004}, ['SR'], 'Abnormal: '),
    'ekg_sttc.csv': ({'NORM': 0.225, 'MI': 0.082, 'STTC': 0.819, 'CD': 0.020, 'HYP': 0.033}, ['NDT', 'NST_'], 'Abnormal: '),
    'ekg_cd.csv': ({'NORM': 0.321, 'MI': 0.040, 'STTC': 0.164, 'CD': 0.704, 'HYP': 0.024}, ['LAFB'], 'Abnormal: '),
    'ekg_hyp.csv': ({'NORM': 0.190, 'MI': 0.488, 'STTC': 0.116, 'CD': 0.034, 'HYP': 0.784}, ['LVH', 'VCLVH'], 'Abnormal: '),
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


@pytest.mark.parametrize('sd', [0.0, 0.005, 0.02, 0.04])
def test_asystole(model, sd):
    """Garis datar, juga dengan derau dasar hingga 0,04 mV, terbaca asistol dengan kesimpulan yang jelas."""
    out = P.predict_signal(flat_signal(sd=sd), 100, model)
    m = out['pengukuran']
    assert m['irama'] == 'Asistol / garis datar'
    assert 'ASYST' in {t['kode'] for t in m['temuan']}
    assert m['dapat_dibaca'] is True
    assert any('Konfirmasi asistol' in w for w in m['peringatan'])
    assert out['kesimpulan'].startswith('Asistol')
    pos = positives(out)
    assert 'Asistol' in pos and 'Tidak dapat dibaca (artefak/sadapan hilang)' not in pos
    # keluaran model untuk garis datar tidak dipakai di laporan
    assert not [b for k in out['laporan'] for b in k['butir'] if b['positif'] and any(d.startswith('model:') for d in b['dasar'])]


def test_asystole_with_artifact_spike(model):
    """Satu artefak tajam (mis. sentuhan elektroda) tidak menggagalkan deteksi asistol."""
    sig = flat_signal(sd=0.02)
    sig[400:404] += np.array([0.3, 0.8, 0.5, 0.1], np.float32)[:, None]
    out = P.predict_signal(sig, 100, model)
    assert out['pengukuran']['irama'] == 'Asistol / garis datar'


def test_low_voltage_ecg_is_not_asystole(model):
    """EKG voltase rendah (QRS ±0,2 mV) tetap punya kompleks QRS, jadi bukan asistol."""
    sig = contoh('ekg_normal.csv')[0] * 0.2
    m = P.predict_signal(sig, 100, model)['pengukuran']
    assert 'ASYST' not in {t['kode'] for t in m['temuan']}
    assert m['frekuensi_jantung'] > 0


def test_fine_vf_is_not_asystole(model):
    """VF halus (0,15 mV) tetap VF, tidak tertukar dengan asistol."""
    m = P.predict_signal(vf_signal() * 0.15, 100, model)['pengukuran']
    assert 'ASYST' not in {t['kode'] for t in m['temuan']}


def test_long_recording_windows(model):
    """Rekaman 70 s (> 60 s) memakai jendela tanpa tumpang tindih."""
    sig = np.tile(contoh('ekg_normal.csv')[0], (7, 1))
    out = P.predict_signal(sig, 100, model)
    assert out['jumlah_jendela'] == 7 and out['durasi_detik'] == 70


def test_too_short_rejected(model):
    with pytest.raises(ValueError, match='terlalu pendek'):
        P.predict_signal(np.zeros((300, 12), np.float32), 100, model)
