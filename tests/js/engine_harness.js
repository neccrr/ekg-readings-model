// Jalankan mesin inferensi JavaScript (web/engine.js) dengan bobot float16 yang tertanam di web/index.html.
// Masukan (stdin, JSON): {"records": [[12 x N], ...]} sinyal 100 Hz dalam mV, urutan I..V6.
// Keluaran (stdout, JSON): {"labels": [...], "probs": [[...], ...], "windows": [...]}
const fs = require('fs'), path = require('path');
const web = path.join(__dirname, '..', '..', 'web');
const { f16ToF32, b64ToBytes, predictSignal } = require(path.join(web, 'engine.js'));
global.atob = global.atob || (s => Buffer.from(s, 'base64').toString('binary'));

const html = fs.readFileSync(path.join(web, 'index.html'), 'utf8');
const meta = html.match(/^const META = (\{.*\});$/m), w = html.match(/^const W_B64 = ("[^"]*");$/m);
if (!meta || !w) throw new Error('META / W_B64 tidak ditemukan di web/index.html');
const M = JSON.parse(meta[1]);
const W = f16ToF32(new Uint16Array(b64ToBytes(JSON.parse(w[1])).buffer));

const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = { labels: M.labels, probs: [], windows: [] };
for (const rec of req.records) {
  const r = predictSignal(M, W, rec.map(ch => Float32Array.from(ch)));
  out.probs.push(r.probs); out.windows.push(r.windows);
}
process.stdout.write(JSON.stringify(out));
