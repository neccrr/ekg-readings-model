"""Endpoint HTTP di main.py: /api/health, /api/predict (JSON dan CSV mentah), /api/stats."""
import json, os, tempfile, urllib.error, urllib.request

import numpy as np
import pytest

from conftest import CONTOH, P, contoh


def call(url, data=None, headers=None):
    req = urllib.request.Request(url, data=data, headers=headers or {}, method='POST' if data is not None else 'GET')
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def post_json(server, sig, fs=100):
    body = json.dumps({'fs': fs, 'sig': np.asarray(sig).T.round(4).tolist()}).encode()
    return call(server + '/api/predict', body, {'Content-Type': 'application/json', 'X-File-Name': 'uji.csv'})


def post_csv(server, text, fs=100):
    return call(f'{server}/api/predict?fs={fs}', text.encode(), {'Content-Type': 'text/csv'})


def probs(out):
    return {h['kode']: h['probabilitas'] for h in out['hasil'] + out['kode']}


def test_health(server):
    code, j = call(server + '/api/health')
    assert code == 200 and j['ok'] is True
    assert j['kelas'] == ['NORM', 'MI', 'STTC', 'CD', 'HYP']


def test_predict_json_shape(server, model):
    sig, _ = contoh('ekg_normal.csv')
    code, out = post_json(server, sig)
    assert code == 200, out
    for k in ('kesimpulan', 'hasil', 'kode', 'pengukuran', 'laporan', 'timing', 'durasi_detik', 'jumlah_jendela', 'engine'):
        assert k in out
    assert not any(k.startswith('_') for k in out)
    assert len(out['hasil']) == 5 and len(out['hasil']) + len(out['kode']) == len(model['labels']) == 58
    assert len(out['laporan']) == 8
    assert out['durasi_detik'] == 10 and out['jumlah_jendela'] == 1
    for k in ('read_ms', 'parse_ms', 'preprocess_ms', 'inference_ms', 'measure_ms', 'total_ms'):
        assert out['timing'][k] >= 0
    assert out['kesimpulan'].startswith('Kemungkinan EKG normal')


def test_predict_csv_matches_json_and_direct(server, model):
    """CSV mentah (dengan header) dan JSON memberi probabilitas yang sama dengan predict_signal langsung."""
    path = os.path.join(CONTOH, 'ekg_mi.csv')
    code_c, out_c = post_csv(server, open(path).read())
    code_j, out_j = post_json(server, contoh('ekg_mi.csv')[0])
    assert code_c == code_j == 200
    direct = P.predict_signal(*contoh('ekg_mi.csv'), model)
    ref = probs(direct)
    for out in (out_c, out_j):
        assert out['kesimpulan'] == direct['kesimpulan']
        got = probs(out)
        assert max(abs(got[k] - ref[k]) for k in ref) <= 1e-3


def test_predict_csv_is_parsed_in_memory(server, monkeypatch):
    """Unggahan CSV tidak lagi ditulis ke file sementara."""
    def boom(*a, **k):
        raise AssertionError('file sementara tidak boleh dibuat')
    monkeypatch.setattr(tempfile, 'NamedTemporaryFile', boom)
    monkeypatch.setattr(tempfile, 'mkstemp', boom)
    code, out = post_csv(server, open(os.path.join(CONTOH, 'ekg_cd.csv')).read())
    assert code == 200, out


def test_predict_csv_500hz_resampled(server):
    """Rekaman 500 Hz (dibuat dari contoh 100 Hz) diubah ke 100 Hz di server dan tetap terbaca normal."""
    from scipy.signal import resample_poly
    sig, _ = contoh('ekg_normal.csv')
    s500 = resample_poly(sig, 5, 1, axis=0)
    text = 'I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6\n' + '\n'.join(','.join(f'{v:.4f}' for v in row) for row in s500)
    code, out = post_csv(server, text, fs=500)
    assert code == 200, out
    assert out['durasi_detik'] == pytest.approx(10, abs=0.05)
    assert out['kesimpulan'].startswith('Kemungkinan EKG normal')


@pytest.mark.parametrize('body, fs, msg', [
    ('1,2,3\n4,5,6\n', 100, '12 sadapan'),
    ('\n'.join(','.join(['0.1'] * 12) for _ in range(300)), 100, 'terlalu pendek'),
    ('\n'.join(','.join(['0.1'] * 12) for _ in range(1000)), 50000, 'Frekuensi sampling'),
    ('\xff\xfe bukan csv', 100, ''),
], ids=['3-kolom', 'terlalu-pendek', 'fs-tidak-wajar', 'bukan-csv'])
def test_predict_rejects_bad_csv(server, body, fs, msg):
    code, out = post_csv(server, body, fs)
    assert code == 400 and msg in out['error']


def test_predict_rejects_bad_json(server):
    code, out = call(server + '/api/predict', b'{"fs": 100}', {'Content-Type': 'application/json'})
    assert code == 400
    code, out = call(server + '/api/predict', b'{rusak', {'Content-Type': 'application/json'})
    assert code == 400
    code, out = post_json(server, np.zeros((1000, 3)))
    assert code == 400 and '12 sadapan' in out['error']


def test_unknown_post_route(server):
    code, out = call(server + '/api/lain', b'x')
    assert code == 404


def test_stats_reports_full_model(server, model):
    call(server + '/api/predict?fs=100', open(os.path.join(CONTOH, 'ekg_hyp.csv')).read().encode())
    code, s = call(server + '/api/stats')
    assert code == 200
    info = s['info']
    assert info['model_file'] == 'resnet1d_full.pt' and info['n_labels'] == 58
    full = os.path.join(os.path.dirname(CONTOH), 'model', 'resnet1d_full.pt')
    assert info['model_mb'] == round(os.path.getsize(full) / 1e6, 2)
    assert s['requests'] >= 1 and s['latency_ms']['p50'] is not None
    assert s['recent'][0]['file']
