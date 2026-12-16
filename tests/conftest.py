"""Fixture bersama: model dimuat sekali, server API lokal di port acak."""
import os, sys, threading
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONTOH = os.path.join(ROOT, 'contoh')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'src'))

import predict as P  # noqa: E402

CONTOH_FILES = sorted(f for f in os.listdir(CONTOH) if f.endswith('.csv'))


@pytest.fixture(scope='session')
def model():
    return P.load_model()


@pytest.fixture(scope='session')
def server(model):
    import main
    stats = main.Stats(model, 0.0)
    srv = ThreadingHTTPServer(('127.0.0.1', 0), main.make_handler(model, stats))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f'http://127.0.0.1:{srv.server_address[1]}'
    srv.shutdown(); srv.server_close()


def contoh(name):
    sig, fs = P.load_signal(os.path.join(CONTOH, name), 100)
    return sig, fs


def flat_signal(n=1000, sd=0.005, seed=0):
    """Garis datar dengan sedikit derau: asistol."""
    return np.random.default_rng(seed).normal(0, sd, (n, 12)).astype(np.float32)


def vf_signal(n=1000, fs=100, seed=0):
    """Gelombang kacau 3,5–7 Hz tanpa QRS dengan modulasi amplitudo: pola fibrilasi ventrikel sintetis."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    sig = np.zeros((n, 12))
    for l in range(12):
        for f in rng.uniform(3.5, 7, 6):
            env = 1 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.2, 0.6) * t)
            sig[:, l] += rng.uniform(0.1, 0.4) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) * env
    return sig.astype(np.float32)
