"""Mesin JavaScript di web/ (bobot float16, BatchNorm dilebur) harus sama dengan PyTorch: selisih <= 0,001."""
import json, os, shutil, subprocess

import numpy as np
import pytest

from conftest import CONTOH_FILES, P, ROOT, contoh, vf_signal

NODE = shutil.which('node')
pytestmark = pytest.mark.skipif(NODE is None, reason='Node.js tidak terpasang')
TOL = 1e-3


def run_js(records):
    body = json.dumps({'records': [np.asarray(r, dtype=np.float32).T.tolist() for r in records]})
    res = subprocess.run([NODE, os.path.join(ROOT, 'tests', 'js', 'engine_harness.js')], input=body,
                         capture_output=True, text=True, timeout=600, check=True)
    return json.loads(res.stdout)


def torch_probs(sig, model):
    """Probabilitas mentah (tanpa pembulatan) lewat jalur pra-proses yang sama dengan predict_signal."""
    _, W = P.windows(np.asarray(sig, dtype=np.float32), 100)
    W = W - np.median(W, axis=1, keepdims=True)
    x = ((W - model['norm']['mu']) / model['norm']['sd']).transpose(0, 2, 1).astype(np.float32)
    with P.torch.no_grad():
        return P.torch.sigmoid(model['model'](P.torch.from_numpy(x))).numpy().mean(0)


def test_inline_engine_matches_engine_js():
    """index.html memuat salinan engine.js; keduanya harus identik agar uji ini mewakili halaman web."""
    eng = open(os.path.join(ROOT, 'web', 'engine.js')).read()
    html = open(os.path.join(ROOT, 'web', 'index.html')).read()
    assert eng in html


@pytest.fixture(scope='module')
def cases():
    recs = {f: contoh(f)[0] for f in CONTOH_FILES}
    recs['vf_sintetis'] = vf_signal()
    recs['20_detik'] = np.concatenate([contoh('ekg_normal.csv')[0], contoh('ekg_mi.csv')[0]])  # 3 jendela bertumpang tindih
    return recs


def test_js_matches_pytorch(cases, model):
    js = run_js(list(cases.values()))
    assert js['labels'] == model['labels']
    worst = []
    for (name, sig), p_js, nwin in zip(cases.items(), js['probs'], js['windows']):
        p_pt = torch_probs(sig, model)
        assert nwin == len(P.windows(sig, 100)[1])
        d = np.abs(np.asarray(p_js) - p_pt)
        worst.append((float(d.max()), name, model['labels'][int(d.argmax())]))
        assert d.max() <= TOL, f'{name}: selisih {d.max():.5f} pada {model["labels"][int(d.argmax())]}'
    print('selisih terbesar JS vs PyTorch:', max(worst))
