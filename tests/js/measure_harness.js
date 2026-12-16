// Jalankan pengukuran + laporan versi JavaScript (web/measure.js, web/report.js) dengan FILTERS dan KATALOG
// dari web/index.html. Masukan (stdin, JSON): {"records": [[12 x N], ...]} 100 Hz, mV.
// Keluaran: {"results": [{"irama", "temuan": [kode], "dapat_dibaca", "positif": [nama butir laporan]}]}
const fs = require('fs'), path = require('path');
const web = path.join(__dirname, '..', '..', 'web');
const html = fs.readFileSync(path.join(web, 'index.html'), 'utf8');
const grab = name => { const m = html.match(new RegExp(`^const ${name} = (\\{.*\\});$`, 'm')); if (!m) throw new Error(name); return JSON.parse(m[1]); };
const { ecgMeasure, setFilters } = require(path.join(web, 'measure.js'));
setFilters(grab('FILTERS'));
globalThis.KATALOG = grab('KATALOG');
const { buildReport } = require(path.join(web, 'report.js'));
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = req.records.map((rec, i) => {
  const m = ecgMeasure(rec.map(ch => Float64Array.from(ch)));
  const rep = buildReport(req.model ? req.model[i] : {}, m, {});
  return { irama: m.irama, temuan: m.temuan.map(t => t.kode), dapat_dibaca: m.dapat_dibaca,
           positif: rep.flatMap(k => k.butir.filter(b => b.positif).map(b => b.nama)) };
});
process.stdout.write(JSON.stringify({ results }));
