"""Tulis ulang bobot, ambang, dan normalisasi model 58 label yang tertanam di web/index.html
(konstanta META dan W_B64), agar versi browser selalu sama dengan model/resnet1d_full.pt.

BatchNorm dilebur ke konvolusi, bobot disimpan float16 (base64). Jalankan dari folder utama repo
setelah src/finalize_full.py:
    python tools/export_web.py           # tulis web/index.html
    python tools/export_web.py --check   # hanya bandingkan, tanpa menulis
"""
import argparse, base64, json, os, re, sys
import numpy as np, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from predict import ResNet1D  # noqa: E402


def fuse(conv, bn):
    w = conv.weight.detach().double().numpy()
    s = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach().double().numpy()
    b = bn.bias.detach().double().numpy() - bn.running_mean.detach().double().numpy() * s
    return w * s[:, None, None], b


def flatten(m):
    parts, meta, off = [], {}, 0

    def add(w, b, conv):
        nonlocal off
        co, ci, k = w.shape
        p = {'co': co, 'ci': ci, 'k': k, 's': conv.stride[0], 'p': conv.padding[0], 'w': off, 'b': off + w.size}
        parts.extend([w.ravel(), b]); off += w.size + b.size
        return p

    meta['stem'] = add(*fuse(m.stem[0], m.stem[1]), m.stem[0])
    meta['blocks'] = []
    for B in m.layers:
        d = {'c1': add(*fuse(B.c1, B.b1), B.c1), 'c2': add(*fuse(B.c2, B.b2), B.c2)}
        if len(B.sk):
            d['sk'] = add(*fuse(B.sk[0], B.sk[1]), B.sk[0])
        meta['blocks'].append(d)
    lin = m.head[1]
    w, b = lin.weight.detach().double().numpy(), lin.bias.detach().double().numpy()
    meta['head'] = {'o': w.shape[0], 'i': w.shape[1], 'w': off, 'b': off + w.size}
    parts.extend([w.ravel(), b])
    return meta, np.concatenate(parts).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    labels = json.load(open(os.path.join(ROOT, 'model', 'labels.json')))
    m = ResNet1D(n_out=len(labels['labels']))
    m.load_state_dict(torch.load(os.path.join(ROOT, 'model', 'resnet1d_full.pt'), map_location='cpu')); m.eval()
    meta, W = flatten(m)
    n = np.load(os.path.join(ROOT, 'model', 'norm.npz'))
    meta.update(mu=n['mu'].ravel().tolist(), sd=n['sd'].ravel().tolist(), thr=labels['thr'], labels=labels['labels'],
                auc={r['label']: round(r['auc'], 3) for r in labels['metrics'] if r.get('auc')})
    if 'holter' in labels:
        meta['holter'] = labels['holter']
    b64 = base64.b64encode(W.tobytes()).decode()

    path = os.path.join(ROOT, 'web', 'index.html'); html = open(path, encoding='utf-8').read()
    old = np.frombuffer(base64.b64decode(re.search(r'const W_B64 = "(.*?)";', html).group(1)), dtype=np.float16)
    diff = float(np.abs(old.astype(np.float32) - W.astype(np.float32)).max()) if old.shape == W.shape else float('inf')
    print(f'{W.size} bobot · selisih maks dengan web/index.html sekarang: {diff:.3g}')
    if a.check:
        return
    html = re.sub(r'const META = \{.*?\};\n', lambda _: 'const META = ' + json.dumps(meta) + ';\n', html, count=1)
    html = re.sub(r'const W_B64 = ".*?";', lambda _: f'const W_B64 = "{b64}";', html, count=1)
    open(path, 'w', encoding='utf-8').write(html)
    print('ditulis', path)


if __name__ == '__main__':
    main()
