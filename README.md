# Pembaca EKG 12 Sadapan: Machine Learning, Deep Learning & Pengukuran Otomatis

Sistem interpretasi EKG 12 sadapan berbasis dataset **PTB-XL**: perbandingan *machine learning* klasik vs *deep learning* (1D ResNet), model multi-tugas 58 label (5 superclass + 53 kode SCP-ECG), pengukuran berbasis aturan, laporan 8 kategori, aplikasi web, uji eksternal, dan digitalisasi EKG dari gambar.

Proyek pendamping makalah *"Pemanfaatan Machine Learning, Deep Learning, dan Large Language Model dalam Interpretasi Elektrokardiogram (EKG)"* — Muhammad Affan Hassya Purnomo, FK UNS. Makalah lengkap (BAB IV–V membahas metode dan hasil implementasi ini): [`docs/makalah_ai_ekg.pdf`](docs/makalah_ai_ekg.pdf). Dokumentasi pelatihan langkah demi langkah (dataset, pra-pemrosesan, arsitektur, hiperparameter, kurva pelatihan, reproduksi): [`docs/TRAINING.md`](docs/TRAINING.md).

> Model ini untuk pembelajaran, **bukan** alat diagnosis klinis.

## Alur sistem

```mermaid
flowchart TD
    subgraph IN["Masukan"]
        CSV["CSV 12 sadapan (mV)<br/>header opsional, fs bebas"]
        WFDB["Rekaman WFDB<br/>(.hea + .dat)"]
        IMG["Gambar EKG kertas<br/>tools/digitize.py + build_csv.py"]
    end
    IMG --> CSV
    CSV --> PARSE["Baca sinyal<br/>predict.parse_csv / load_signal"]
    WFDB --> PARSE
    PARSE --> RS["Resampling ke 100 Hz"]
    RS --> WIN["Jendela 10 s (geser 5 s)<br/>buang offset DC, normalisasi per sadapan"]
    RS --> MEAS["Pengukuran berbasis aturan<br/>src/measure.py: FJ, irama, PR, QRS, QT/QTc,<br/>aksis, ST, VF, asistol, blok AV"]
    WIN --> NET["1D ResNet multi-tugas<br/>model/resnet1d_full.pt<br/>5 superclass + 53 kode SCP"]
    NET --> AVG["Rata-rata probabilitas antar jendela<br/>+ ambang per label (model/labels.json)"]
    AVG --> REP["Laporan 8 kategori<br/>src/report.py"]
    MEAS --> REP
    REP --> OUT["Kesimpulan + laporan"]
    OUT --> TERM["Terminal<br/>python3 main.py file.csv"]
    OUT --> API["API lokal<br/>POST /api/predict"]
    API --> WEB["Web (web/index.html)"]
    WEB -. "tanpa server: mesin JS<br/>bobot float16 tertanam" .-> NET
```

Saat dibuka lewat `python3 main.py`, halaman web mengirim sinyal ke `/api/predict` (PyTorch). Saat `web/index.html` dibuka langsung tanpa server, model yang sama dijalankan di browser dengan JavaScript (`web/engine.js`); `tests/test_parity.py` memastikan keduanya berselisih ≤ 0,001.

## Cara cepat: satu perintah

```bash
python3 main.py
```

Saat pertama dijalankan, `main.py` otomatis membuat virtualenv `.venv` dan memasang dependensi (±1–3 menit, sekali saja). Setelah itu:

1. model dimuat dan diuji cepat pada 5 file di `contoh/`,
2. web aktif di **http://localhost:8000** dan browser terbuka otomatis,
3. prediksi di web dijalankan oleh **PyTorch di server lokal** (±0,2 detik untuk rekaman 5 menit). Baris info hasil menulis `mesin: PyTorch · server lokal`.

Opsi lain:

```bash
python3 main.py file.csv --fs 257          # prediksi satu file langsung di terminal
python3 main.py --port 9000 --no-browser   # port lain, tanpa membuka browser
python3 main.py -v --log-file logs/server.log   # log rinci + simpan ke file
curl --data-binary @file.csv "http://localhost:8000/api/predict?fs=257"   # API JSON
```

CSV yang dikirim ke `/api/predict` diurai langsung di memori (tidak ditulis ke disk). `GET /api/stats` melaporkan file bobot yang benar-benar dimuat (`model_file`, `n_labels`).

Tekan `Ctrl+C` untuk menghentikan server; ringkasan sesi (jumlah permintaan, median latensi, memori puncak) tercetak saat berhenti.

**Log terminal.** Setiap prediksi tercatat satu baris: nama file, frekuensi, durasi, jumlah jendela, ukuran data, rincian waktu (baca · parse · pra-proses · inferensi · total) dan kesimpulan. `-v` menambahkan probabilitas tiap kelas dan permintaan file statis.

```
13:23:15 INFO  PREDIKSI I03_MI-akut_ST-elevasi-PVCs_257Hz.csv | 257→100 Hz (diubah di browser), 300.0 s, 30 jendela, 2542 KB | baca 1 · parse 52 · pra-proses 6 · inferensi 65 · total 123 ms (2438× realtime) | Abnormal: Infark miokard (92%), …
```

**Saliency & kaliper (alat belajar).** Di atas kertas EKG ada dua tombol:

- **Saliency** (butuh server lokal, `POST /api/saliency`): menyorot sadapan dan bagian sinyal yang paling mendorong satu label, default prediksi teratas; label lain bisa dipilih dari daftar. Metode: Grad-CAM pada blok residual terakhir × SmoothGrad gradien×input per sadapan, untuk jendela 10 detik yang ditampilkan. Persentase di samping nama sadapan = bagian kontribusi sadapan itu.
- **Kaliper**: seret di kertas EKG untuk mengukur interval (ms, dan frekuensi bila setara RR) serta amplitudo (mV). Tiap pengukuran dibandingkan dengan PR/QRS/QT/RR otomatis yang paling dekat. Esc menghapus kaliper terakhir.

![Saliency dan kaliper](docs/web/saliency_kaliper.png)

**Statistik performa di web.** Panel *Performa* menampilkan total waktu, waktu inferensi, waktu per jendela 10 detik, kecepatan (× realtime), pembagian waktu per tahap (baca CSV, resampling, kirim data, pra-proses, inferensi, gambar EKG), riwayat sesi, median/p95, dan info sistem server (`GET /api/stats`).

## Cakupan diagnosis (8 kategori)

Setiap EKG menghasilkan **laporan 8 kategori** (di web, terminal, dan API) yang menggabungkan dua sumber:

- **Model** (`model/resnet1d_full.pt`): 1D ResNet multi-tugas yang mengeluarkan 5 superclass + **53 kode SCP-ECG** PTB-XL (semua kode dengan ≥ 50 contoh). Macro AUC uji: superclass 0,928, kode rinci 0,921. Probabilitas dikalibrasi dengan *temperature scaling* di set validasi (fold 9). Ambang per kode = F1 maksimum di set validasi, minimal 0,10; kode jarang berisiko tinggi (QT panjang, efek elektrolit/digitalis, cedera subendokardial, aneurisma, WPW, MI inferoposterolateral) memakai F2 maksimum (recall diberi bobot lebih) dengan syarat spesifisitas validasi ≥ 98,5%.
- **Pengukuran berbasis aturan** (`src/measure.py`, versi JS di `web/`): frekuensi jantung, irama, PR, QRS, QT/QTc, aksis, voltase, deviasi ST, PVC/PAC, kualitas sinyal, plus heuristik untuk pola yang **tidak ada di PTB-XL** (VF, asistol, takikardia kompleks lebar, run VT, blok AV derajat 2/3, flutter, irama junctional/idioventrikular). Model tetap memakai sinyal 100 Hz, tetapi pengukuran memakai **sinyal asli hingga 500 Hz** (input > 500 Hz diturunkan ke 500 Hz) sebelum diturunkan, sehingga interval jauh lebih dekat ke pengukuran mesin EKG klinis (lihat tabel di bawah).

| Kategori | Dari model (AUC uji) | Dari pengukuran / heuristik | Belum didukung |
|---|---|---|---|
| 1. Interpretasi umum | EKG normal (0.95) | tidak dapat dibaca (sadapan datar/bising) | — |
| 2. Irama sinus | irama sinus (0.88), bradikardia (0.96), takikardia (0.99), sinus aritmia (0.83) | frekuensi < 60 / > 100 | — |
| 3. Atrium | PAC (0.93), fibrilasi atrium (0.98), aritmia supraventrikular (0.92) | AF (RR tidak teratur tanpa P), flutter (aktivitas atrium 250–400/menit) | MAT spesifik |
| 4. Junctional | — | irama junctional/escape, SVT/AVNRT | PJC |
| 5. Blok AV | blok AV 1 (0.97) | PR > 220 ms; P lebih banyak dari QRS (derajat 2/3) | pembedaan Mobitz I vs II |
| 6. Ventrikel | PVC (0.99), bigemini (0.95) | VF, asistol, takikardia kompleks lebar, run VT ≥ 3 denyut > 100/menit yang berbeda dari template sinus pasien, AIVR | Torsades de Pointes |
| 7. Konduksi & aksis | RBBB (1.00), LBBB (1.00), LAFB (0.98), LPFB (0.91), WPW (0.81) | aksis < −30° / > +90° | — |
| 8. Iskemia/infark/hipertrofi/QT | MI inferior (0.92), anteroseptal (0.97), iskemia (0.96), LVH (0.94), pembesaran atrium, QT panjang (0.85) | elevasi ST ≥ 2 sadapan bersebelahan, QTc > 490 / < 340 ms | — |

**Validasi pengukuran** (2.158 EKG uji PTB-XL, dibandingkan label kardiolog): sinus takikardia sensitivitas 0,94/PPV 0,75; fibrilasi atrium 0,58/0,92; aksis kiri vs LAFB 0,80/0,58. Median EKG normal: PR 180, QRS 90, QTc 397 ms. VF terdeteksi 3/3 segmen CU Ventricular Tachyarrhythmia DB tanpa positif palsu di PTB-XL; Asistol dideteksi bila amplitudo sangat rendah (p95 < 0,1 mV) dan paling banyak satu kompleks QRS dalam rekaman, sehingga garis datar dengan derau dasar tetap terbaca: pada MIT-BIH Malignant Ventricular Arrhythmia DB terdeteksi 20 dari 73 jendela 10 detik berlabel asistol (3 dari 6 rekaman; aturan lama 0/73), dengan 2 positif palsu dari 652 jendela VF/VT beramplitudo kecil, dan 0 positif palsu pada 4.378 EKG PTB-XL fold 9–10 (`tools/eval_asistol.py`). Laporan asistol selalu disertai pengingat untuk memastikan sadapan terpasang dan gain benar, dan keluaran model untuk garis datar tidak dipakai.

**Akurasi interval** (fold 10 PTB-XL, 2.198 EKG; rujukan: pengukuran global GE 12SL di [PTB-XL+](https://physionet.org/content/ptb-xl-plus/1.0.1/), algoritme EKG klinis yang dijalankan pada 500 Hz; konstanta 500 Hz disetel pada fold 9). Selisih = otomatis − 12SL, dalam ms:

| Interval | Input | Bias | MAE | ≤ 10 ms | ≤ 20 ms | r |
|---|---|---|---|---|---|---|
| PR | 100 Hz (sebelumnya) | +16 | 21 | 27% | 55% | 0,75 |
| PR | **500 Hz** | −2 | **13** | **57%** | **82%** | 0,82 |
| QRS | 100 Hz (sebelumnya) | +2 | 8 | 77% | 96% | 0,85 |
| QRS | **500 Hz** | +1 | **5** | **92%** | **98%** | 0,92 |
| QT | 100 Hz (sebelumnya) | −16 | 27 | 14% | 43% | 0,66 |
| QT | **500 Hz** | −2 | **13** | **59%** | **85%** | 0,86 |
| QTc (Bazett) | 100 Hz (sebelumnya) | −15 | 30 | 15% | 40% | 0,60 |
| QTc (Bazett) | **500 Hz** | −1 | **15** | **56%** | **81%** | 0,79 |

Pada 250 Hz (mis. Holter) hasilnya setara: MAE PR 14, QRS 6, QT 12, QTc 14 ms. Delineasi resolusi tinggi (≥ 250 Hz): ambang awal/akhir QRS 5% kecepatan spasial, awal P pada 35% puncak P di II, akhir T = persentil ke-75 akhir T metode tangen per sadapan (median beat diperhalus 60 ms). Input 100 Hz tetap memakai aturan lama (sama dengan versi JS di browser). Reproduksi: `python tools/eval_intervals.py --ptbxl <folder PTB-XL> --ptbxl-plus <folder PTB-XL+> --fold 10`.

**Deteksi run VT** (`_ventricular_runs` di `src/measure.py`): denyut dikelompokkan menurut korelasi morfologi QRS 12 sadapan; template sinus = kelompok besar dengan QRS tersempit, dibuat ulang per 60 detik karena morfologi sinus bergeser selama Holter. Run = ≥ 3 denyut berturut-turut dengan korelasi < 0,75 terhadap template sinus dan RR < 0,6 s (> 100/menit), yang secara keseluruhan ≥ 1,1× lebih lebar dari QRS sinus pasien dan mirip satu sama lain (monomorfik). Tidak bergantung pada lebar QRS absolut. Diuji pada 75 rekaman INCART utuh (30 menit, anotasi denyut):

| | 257 Hz (asli) | 100 Hz |
|---|---|---|
| Run VT beranotasi (≥ 3 V, > 100/menit) terdeteksi | 109/118 (92%) | 107/118 (91%) |
| I30: run VT terdeteksi / positif palsu | 17/17 / 0 | 17/17 / 0 |
| Rekaman dengan VT yang ditandai | 13/14 | 12/14 |
| Rekaman tanpa run V ≥ 3 yang ditandai (aturan lama → baru) | 18/57 → 7/57 | 19/57 → 10/57 |
| EKG PTB-XL fold 10 yang ditandai (tanpa VT; lama → baru) | 5 → 1 dari 2.198 (500 Hz) | 2 → 0 dari 2.198 |

Ambang dipilih pada INCART yang sama (belum ada set uji VT terpisah). Reproduksi: `python tools/eval_vt_incart.py --incart <folder INCART> --ptbxl <folder PTB-XL>`.

**Keterbatasan yang diketahui:**
- Asistol pada data resusitasi (artefak RJP, ekor kejutan defibrilasi, VF halus) sering tidak terdeteksi: 53 dari 73 jendela asistol VFDB lolos. Henti ventrikel dengan gelombang P yang masih ada tidak dibedakan secara khusus.
- Deteksi run VT butuh denyut sinus di rekaman yang sama sebagai pembanding. Potongan pendek yang seluruhnya VT (tanpa denyut sinus) hanya tertangkap aturan takikardia kompleks lebar (QRS ≥ 120 ms), yang pada VT I30 tetap gagal karena QRS-nya terukur ±110 ms. Run VT polimorfik dapat terlewat karena syarat monomorfik.
- Kode jarang tetap lemah meski ambangnya F2: di set uji, QT panjang dari model hanya 2/11 (PPV 0,06) dan efek elektrolit 0/9. QT panjang tetap terutama terdeteksi dari pengukuran QTc.
- Interval diukur dari median beat. Pada input 100 Hz (resolusi 10 ms) selisihnya besar (lihat tabel); unggah sinyal asli (250–500 Hz) agar diukur pada resolusi tinggi. Rujukan validasi adalah algoritme 12SL, bukan pembacaan manual kardiolog. Mode JavaScript di browser (tanpa server lokal) selalu mengukur pada 100 Hz.
- PPV pengukuran ST/T, PVC, dan voltase LVH rendah dibanding label kardiolog. Karena itu temuan tersebut di laporan diambil dari model, bukan dari aturan.

## Uji eksternal

**INCART (Holter 12 sadapan, 18 pasien, 5 menit pertama, 257 Hz)**. Data tidak disertakan di repo; unduh dari [PhysioNet](https://physionet.org/content/incartdb/1.0.0/).

| Kondisi menurut sumber | Rekaman | Terdeteksi oleh laporan |
|---|---|---|
| Infark miokard akut | I03, I62, I64 | 3/3 sebagai infark; elevasi ST 2/2 (I03, I62) |
| Hipertrofi ventrikel kiri | I20, I44, I72 | 3/3 |
| RBBB | I16 | 1/1 |
| Fibrilasi atrium | I50 | 1/1 |
| WPW | I68, I71 | 1/2 |
| Blok AV derajat 2 Mobitz I | I09 | 0/1 (dibaca fibrilasi atrium) |

"Hipertrofi ventrikel" juga muncul pada 7 dari 15 rekaman tanpa LVH. Penyebab yang mungkin adalah *domain shift* dari elektroda Holter (Mason–Likar) dibanding EKG istirahat PTB-XL.

**Mode Holter / Mason–Likar.** Centang *Rekaman Holter / elektroda Mason–Likar* di web, tambahkan `--holter` di terminal, atau `?holter=1` di API. Ambang kode yang bergantung voltase (HYP, LVH, VCLVH, HVOLT, RVH) dinaikkan ke titik spesifisitas 99% di set validasi PTB-XL. Uji ulang dengan `tools/eval_incart.py` (rekaman pertama tiap pasien INCART: 32 pasien, 4 dengan LVH menurut sumber, 5 menit pertama; rincian di `hasil/incart_lvh.json`):

| | LVH terdeteksi | Hipertrofi pada pasien non-LVH |
|---|---|---|
| Model sebelumnya, mode biasa | 4/4 | 16/28 |
| Model sekarang, mode biasa | 4/4 | 3/28 |
| Model sekarang, **mode Holter** | 3/4 | **0/28** |

Sebagian besar positif palsu lama datang dari superclass HYP, yang dulu dipakai sebagai cadangan butir "Hipertrofi ventrikel" dengan ambang Youden rendah (spesifisitas 0,79 di PTB-XL). Butir itu sekarang hanya memakai kode LVH, RVH, VCLVH, dan HVOLT. Di set uji PTB-XL (251 EKG dengan kode hipertrofi ventrikel), sensitivitas butir ini turun 0,88 → 0,68, sedangkan spesifisitas naik 0,79 → 0,94 dan PPV 0,36 → 0,60. Model sekarang juga dilatih dengan jitter gain sadapan (terutama sadapan ekstremitas), yang sedikit memperlebar jarak probabilitas LVH antara pasien LVH dan non-LVH di INCART.

**VF (CU Ventricular Tachyarrhythmia DB):** 3/3 segmen VF terdeteksi, dan tidak ada positif palsu pada 2.158 EKG uji PTB-XL. Daya 3–8 Hz pada VF 0,79–0,91, sedangkan pada PTB-XL maksimal 0,62.

## Digitalisasi EKG dari gambar

`tools/digitize.py` mengubah gambar EKG cetak (format 3×4 + strip ritme) menjadi sinyal, dan `tools/build_csv.py` menyusunnya menjadi CSV. Contoh: EKG *"Left ventricular and left atrial hypertrophy"* dari [ECG Library](http://www.ecglibrary.com/lvhlah.html) (pria 83 tahun, stenosis aorta).

1. Tata letak dideteksi otomatis (tanpa mengubah konstanta):
   - **Grid**: piksel berwarna (merah/merah muda) dipisahkan dari jejak hitam, lalu FFT 1D dari proyeksi grid memberi jarak kotak (px/mm) → px/detik = px/mm × 25 mm/s.
   - **Pulsa kalibrasi** (persegi 1 mV × 0,2 s) di tiap baris: tinggi = px/mV, kaki pulsa = garis dasar baris, sisi kanan = t = 0.
   - **Kolom**: 4 × 2,5 s dari awal jejak. Gambar tanpa grid (seperti contoh ini) memakai garis pemisah antar-kolom, lalu panjang strip ritme 10 s, lalu lebar pulsa.
   - Pada contoh: 1 mV = 31 px, 74,4 px/s (25 mm/s), sama dengan konstanta yang dulu disetel manual (selisih ≤ 1 px).
2. Jejak tiap baris ditelusuri per kolom piksel dari garis dasarnya; garis pemisah antar-kolom dibuang.
3. Karena tiap sadapan hanya tercetak 2,5 s, sisa 10 s diisi median beat sadapan itu pada waktu detak dari strip ritme V1.

![Overlay digitalisasi](hasil/lvhlah_overlay_digitasi.png)

Hasil (`contoh/digitasi/lvhlah_12sadapan_10s_100Hz.csv`): irama sinus 63/menit, **LVH p = 0,61** (sesuai sumber), plus perubahan ST non-spesifik. Pembesaran atrium kiri dari sumber **tidak** terdeteksi; kemungkinan karena resolusi gambar rendah (±3 px/mm).

```bash
python tools/digitize.py gambar.png rows.npy --overlay cek.png
python tools/build_csv.py rows.npy mentah.csv siap_model.csv
python3 main.py siap_model.csv
```

`digitize.py` mencetak parameter yang terdeteksi (px/mm, px/mV, px/s, awal jejak, garis dasar) dan sumbernya; selalu periksa `cek.png` (jejak merah, garis dasar biru, batas kolom hijau). Bila kertas bukan 25 mm/s atau 10 mm/mV, pakai `--speed` / `--gain`; tiap nilai juga bisa ditimpa manual (`--px-mv`, `--px-s`, `--x0`, `--base`). Batasan: gambar harus lurus (tidak miring/terlipat) dan jejak lebih gelap dari grid; grid hitam/abu-abu tidak dipisahkan dari jejak. Uji: `python -m pytest tests/test_digitize.py` (EKG sintetis 3–8 px/mm, dengan dan tanpa grid).

## Hasil model 5 kelas (data uji, fold 10, n = 2.158 EKG)

| Kelas | Arti | AUC ML klasik | AUC CNN | Sensitivitas CNN | Spesifisitas CNN | PPV CNN |
|---|---|---|---|---|---|---|
| NORM | EKG normal | 0,913 | **0,948** | 92% | 83% | 81% |
| MI | Infark miokard | 0,859 | **0,929** | 87% | 83% | 64% |
| STTC | Perubahan ST/T | 0,906 | **0,939** | 88% | 84% | 64% |
| CD | Gangguan konduksi | 0,872 | **0,921** | 83% | 87% | 65% |
| HYP | Hipertrofi | 0,887 | **0,900** | 81% | 82% | 39% |
| **Macro** | | **0,887** | **0,927** | | | |

Sensitivitas/spesifisitas CNN dihitung pada ambang Youden yang dipilih dari set validasi (fold 9).

![Kurva ROC](hasil/roc_curves.png)

**Saliency** — bagian sinyal yang paling memengaruhi prediksi MI (probabilitas 0,95):

![Saliency MI](hasil/contoh_mi_saliency.png)

### Temuan utama
- CNN unggul di semua kelas; selisih terbesar pada **MI** (0,86 → 0,93), sesuai dengan kemampuan *deep learning* menangkap pola morfologi yang sulit dirumuskan sebagai fitur manual.
- **HYP** punya PPV hanya 39% meski AUC 0,90 karena prevalensinya rendah (12%) — AUC tinggi tidak otomatis berarti nilai prediksi positif tinggi.
- Catatan: model ML klasik dilatih pada fold 1–9, sedangkan CNN pada fold 1–8 (fold 9 untuk validasi), sehingga keunggulan CNN sedikit diremehkan.

## Dataset

[PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) (PhysioNet, lisensi CC BY 4.0): 21.799 EKG 12 sadapan, 10 detik, dari 18.869 pasien. Dipakai versi 100 Hz; 21.388 rekaman yang memiliki label diagnostik. Pembagian data mengikuti fold standar (1–8 latih, 9 validasi, 10 uji).

Dataset **tidak** disertakan di repo ini; unduh dengan perintah di bawah.

## Model

| | ML klasik | Deep learning |
|---|---|---|
| Input | 174 fitur: statistik amplitudo, daya spektral 4 pita, laju jantung & variabilitas RR, usia, jenis kelamin | Sinyal mentah 12 × 1000 sampel |
| Model | `HistGradientBoostingClassifier`, satu per kelas | 1D ResNet, 6 blok residual, ±1 juta parameter |
| Pelatihan | — | AdamW + one-cycle LR, 20 epoch, augmentasi (skala, noise, geser waktu) |

## Cara menjalankan

**Cara termudah:** buka [`notebook/klasifikasi_ekg_ptbxl.ipynb`](notebook/klasifikasi_ekg_ptbxl.ipynb) di Google Colab, pilih runtime GPU, lalu *Run all*.

**Lokal:**

```bash
pip install -r requirements.txt
mkdir -p data && cd data
wget -O ptbxl.zip https://physionet-open.s3.amazonaws.com/ptb-xl/ptb-xl-1.0.3.zip
unzip -q ptbxl.zip '*/records100/*' '*/ptbxl_database.csv' '*/scp_statements.csv' -d raw && rm ptbxl.zip
cd ..
python src/prep.py       # -> data/ptbxl100.npz
python src/train_ml.py   # baseline ML klasik
python src/train_dl.py   # CNN (±30 menit di CPU 2 core, beberapa menit di GPU)
python src/evaluate.py   # grafik & metrik -> hasil/
python src/train_full.py      # model 58 label (±25 menit di CPU)
python src/finalize_full.py   # kalibrasi suhu + ambang (F1/F2/Holter) + metrik -> model/labels.json
python tools/export_web.py     # salin bobot & ambang ke web/index.html
```

Bobot terlatih: `model/resnet1d_full.pt` (model 58 label yang dipakai `main.py`, `predict.py`, dan web; ambang & metrik di `model/labels.json`) dan `model/resnet1d_best.pt` (model 5 superclass untuk perbandingan ML vs CNN di atas; ambang Youden di `model/thresholds.json`). Normalisasi per sadapan di `model/norm.npz`. `predict.py` otomatis memakai model 58 label bila `resnet1d_full.pt` dan `labels.json` ada.

## Versi web (tanpa Python)

`web/index.html` menjalankan model yang sama langsung di browser (JavaScript murni, bobot float16 tertanam, tanpa server). Buka file itu, atau aktifkan GitHub Pages dari folder `web/`. Unggah CSV EKG, pilih frekuensi sampling, dan hasil keluar dalam ±0,3 detik per 10 detik rekaman. Data tidak dikirim ke mana pun. Hasilnya sama dengan `predict.py`: selisih probabilitas ≤ 0,001 untuk ke-58 label, diuji otomatis oleh `tests/test_parity.py` (selisih terbesar saat ini ±0,0004).

## Prediksi dari EKG sendiri

```bash
pip install -r requirements.txt
python src/predict.py contoh/ekg_mi.csv
```

```
Kode  Diagnosis                              Prob  Ambang  Hasil
NORM  EKG normal                             0.75    0.44  POSITIF ###############
MI    Infark miokard                         0.60    0.12  POSITIF ############
STTC  Perubahan segmen ST / gelombang T      0.00    0.28  -
CD    Gangguan konduksi                      0.00    0.16  -
HYP   Hipertrofi                             0.00    0.07  -

Kesimpulan: Abnormal: Sinus bradikardia, Infark miokard
```

Di bawah tabel superclass, terminal juga mencetak pengukuran (frekuensi, PR, QRS, QT/QTc, aksis) dan temuan positif per kategori dari laporan 8 kategori.

**Format input yang diterima:**
- **CSV** — 12 kolom (satu per sadapan), satuan **mV**, satu baris per sampel. Header nama sadapan (`I,II,III,aVR,aVL,aVF,V1,...,V6`) opsional; tanpa header, urutan kolom harus standar. Tentukan frekuensi sampling dengan `--fs` (default 100 Hz), misalnya `--fs 500`.
- **WFDB** (`.hea` + `.dat`, format PhysioNet) — tulis nama rekaman tanpa ekstensi; frekuensi sampling dibaca otomatis.
- Minimal 5 detik. Rekaman lebih dari 10 detik dipotong per jendela 10 detik (geser 5 detik) lalu probabilitas dirata-rata.

**Opsi:** `--plot hasil.png` menyimpan gambar 12 sadapan beserta hasilnya; `--json` untuk keluaran JSON.

**Ambang** tiap label (`model/labels.json`) = F1 maksimum di set validasi (fold 9), minimal 0,10. Satu EKG bisa positif untuk lebih dari satu label.

Contoh input siap pakai ada di `contoh/` (EKG dari set uji PTB-XL: normal, MI, STTC, CD, HYP).

> Gambar/foto EKG kertas tidak bisa langsung dipakai karena model butuh sinyal digital. Ubah dulu dengan `tools/digitize.py` (lihat [Digitalisasi EKG dari gambar](#digitalisasi-ekg-dari-gambar)).

## Pengujian

```bash
pip install -r requirements-dev.txt
python3 -m pytest -q tests
```

Suite `pytest` (±3 detik di CPU, tanpa dataset) memeriksa:

- **API** (`tests/test_api.py`): `/api/health`, `/api/predict` lewat JSON dan CSV mentah (termasuk 500 Hz), CSV diurai di memori tanpa file sementara, penolakan input rusak (400), dan `/api/stats` melaporkan `resnet1d_full.pt`.
- **Paritas JS vs PyTorch** (`tests/test_parity.py`, perlu Node.js): mesin `web/engine.js` dengan bobot float16 dari `web/index.html` harus berselisih ≤ 0,001 dari PyTorch untuk ke-58 label; salinan mesin di `index.html` harus identik dengan `engine.js`.
- **Regresi** (`tests/test_regression.py`): 5 file `contoh/` (probabilitas superclass ±0,02, kode positif, kesimpulan), EKG hasil digitalisasi (LVH), fibrilasi ventrikel dan asistol sintetis, rekaman panjang, dan tidak ada VF/asistol palsu pada EKG PTB-XL.
- **Pembacaan CSV** (`tests/test_parse.py`): urutan sadapan dari header, tanpa header, pemisah spasi, BOM, input transpos.

## Struktur

```
src/        preprocessing, pelatihan, evaluasi, prediksi (predict.py), pengukuran (measure.py), laporan 8 kategori (report.py)
contoh/     contoh input CSV (PTB-XL) + digitasi/ (EKG hasil digitalisasi gambar)
tools/      digitalisasi EKG dari gambar (digitize.py, build_csv.py); validasi interval (eval_intervals.py) dan run VT (eval_vt_incart.py)
tests/      uji otomatis (test_digitize.py: digitalisasi EKG sintetis)
docs/       makalah lengkap (PDF) + dokumentasi pelatihan (TRAINING.md)
web/        versi browser (index.html, mandiri) + sumber JS: engine.js (model), measure.js (pengukuran), report.js (laporan)
notebook/   notebook lengkap siap-Colab (penjelasan Bahasa Indonesia)
model/      model lengkap 58 label (resnet1d_full.pt, labels.json berisi ambang & metrik uji) + bobot CNN 5 kelas (resnet1d_best.pt)
tests/      suite pytest: API, paritas JS vs PyTorch, regresi (contoh/, VF, asistol), pembacaan CSV
hasil/      kurva ROC, saliency, kurva pelatihan, metrik JSON, log
```

## Referensi

- Strodthoff N, Wagner P, Schaeffter T, Samek W. Deep learning for ECG analysis: benchmarks and insights from PTB-XL. *IEEE J Biomed Health Inform*. 2021;25(5):1519–1528. [doi:10.1109/JBHI.2020.3022989](https://doi.org/10.1109/JBHI.2020.3022989)
- St Petersburg INCART 12-lead Arrhythmia Database; CU Ventricular Tachyarrhythmia Database. PhysioNet.
- Strodthoff N, Mehari T, Nagel C, dkk. PTB-XL+, a comprehensive electrocardiographic feature dataset. *Sci Data*. 2023;10:279. [doi:10.1038/s41597-023-02153-8](https://doi.org/10.1038/s41597-023-02153-8)
- Wagner P, Strodthoff N, Bousseljot RD, dkk. PTB-XL, a large publicly available electrocardiography dataset. *Sci Data*. 2020;7:154. [doi:10.1038/s41597-020-0495-6](https://doi.org/10.1038/s41597-020-0495-6)
- Goldberger AL, dkk. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*. 2000;101(23):e215–e220.
- Hannun AY, dkk. Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network. *Nat Med*. 2019;25:65–69. [doi:10.1038/s41591-018-0268-3](https://doi.org/10.1038/s41591-018-0268-3)
- Ribeiro AH, dkk. Automatic diagnosis of the 12-lead ECG using a deep neural network. *Nat Commun*. 2020;11:1760. [doi:10.1038/s41467-020-15432-4](https://doi.org/10.1038/s41467-020-15432-4)
