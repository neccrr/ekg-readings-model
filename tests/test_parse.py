"""Pembacaan CSV di memori (predict.parse_csv) yang dipakai /api/predict."""
import os

import numpy as np
import pytest

from conftest import CONTOH, P

LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']


def make(rows=600, header=True, order=LEADS, sep=','):
    data = np.arange(rows * 12, dtype=float).reshape(rows, 12) / 1000
    lines = [sep.join(order)] if header else []
    lines += [sep.join(f'{v:.3f}' for v in r) for r in data]
    return '\n'.join(lines) + '\n', data


def test_matches_load_signal():
    path = os.path.join(CONTOH, 'ekg_sttc.csv')
    a, fa = P.load_signal(path, 100)
    b, fb = P.parse_csv(open(path).read(), 100)
    assert fa == fb == 100 and np.array_equal(a, b)


def test_header_reorders_leads():
    rev = LEADS[::-1]
    text, data = make(order=rev)
    sig, fs = P.parse_csv(text)
    assert fs == 100 and sig.dtype == np.float32
    np.testing.assert_allclose(sig, data[:, ::-1], atol=1e-6)


def test_no_header_whitespace_and_bom():
    text, data = make(header=False, sep=' ')
    sig, _ = P.parse_csv('﻿' + text, 257)
    np.testing.assert_allclose(sig, data, atol=1e-6)


def test_transposed_input():
    _, data = make(header=False)
    text = '\n'.join(','.join(f'{v:.3f}' for v in r) for r in data.T)
    sig, _ = P.parse_csv(text)
    assert sig.shape == (600, 12)


def test_wrong_lead_count():
    with pytest.raises(ValueError, match='12 sadapan'):
        P.parse_csv('1,2,3\n4,5,6\n')
