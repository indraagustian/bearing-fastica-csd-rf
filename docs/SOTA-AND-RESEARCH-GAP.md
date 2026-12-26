# Tinjauan SOTA Terverifikasi & Perumusan *Research Gap* (`SOTA-AND-RESEARCH-GAP.md`)

Dokumen ini menyusun perbandingan *State-of-the-Art* (SOTA) dan *Research Gap* berbasis **referensi terverifikasi DOI** (dari daftar pustaka [`paper-bearing-en-ieee-final.pdf`](file:///H:/My%20Drive/PC/_riset/2022/didanai/04%20bearing%20ok/paper/latex/paper-bearing-en-ieee-final.pdf) serta verifikasi literatur `2020–2026`), ditambah bukti empiris internal dari [`TECHNICAL-REPORT.md`](file:///G:/My%20Drive/newbearing/TECHNICAL-REPORT.md).

> **Catatan Audit Epistemik:** Klaim pada setiap studi di bawah ini dibatasi pada ruang lingkup yang terverifikasi pada metadata/abstrak publikasi dan tabel pembanding naskah. Untuk bagian penulisan *Related Work* final, disarankan mengunduh & memverifikasi *full-text* PDF dari referensi eksternal utama (`[Yan 2025]`, `[Mika 2025]`, `[Wheat 2024]`, `[Vieira 2026]`, `[Jaber 2024]`, `[Chennana 2025]`).

---

## 1. Matriks Referensi SOTA Terverifikasi

### Klaster A — BSS / ICA & Pemisahan Sumber pada Mesin Berputar
| Referensi | Jurnal / Prosiding | DOI Terverifikasi | Sinyal / Sensor | Metode Separasi & Penyejajaran | Ruang Lingkup / Catatan Kesenjangan |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Atmaja & Arifianto (2009) | *ICICI-BME* | `10.1109/icici-bme.2009.5417257` | Akustik / Mikrofon | Time-domain ICA (alignment tidak dispesifikasi) | Analisis *Instantaneous Frequency* (bukan 5-kelas getaran MEMS) |
| Yao et al. (2017) | *Applied Acoustics* 116 | `10.1016/j.apacoust.2016.09.026` | Akustik mesin diesel | VMD/EEMD-RobustICA + CWT manual | Identifikasi sumber bising diesel, bukan klasifikasi ML keparahan bearing |
| Ding et al. (2019) | *Applied Sciences* 9(9):1852 | `10.3390/app9091852` | Getaran mesin tambang | Wavelet + Nonlinear ICA + RBF network | Alignment permutasi tidak dispesifikasi; mesin tambang |
| Chen et al. (2021) | *Shock and Vibration* | `10.1155/2021/8832932` | Akustik mesin diesel | VMD-FastICA-HT | Analisis spektral sumber suara diesel |
| Liu et al. (2020) | *IEEE Trans. Ind. Informatics* | `10.1109/TII.2020.2966223` | Sinyal gangguan daya | FastICA + Random Forest | Domain sistem tenaga listrik, bukan getaran mekanis bearing |
| Yan et al. (2025) | *Mathematics* 13(5):884 | `10.3390/math13050884` | Akustik rolling bearing | AFSA-FastICA-CEEMD | Sinyal akustik & ekstraksi frekuensi cacat; bukan 4-kanal MEMS + CSD + 10 classifier |
| Mika et al. (2025) | *Sensors* 25(23):7371 | `10.3390/s25237371` | Getaran rolling bearing | Linear ICA | Menunjukkan perbaikan distribusi indikator diagnostik lewat ICA, tanpa CSD alignment formal maupun studi lintas-keluarga classifier |

### Klaster B — Klasifikasi Kerusakan Bearing Berbasis Fitur & Fusi
| Referensi | Jurnal / Prosiding | DOI Terverifikasi | Data / Sensor | Metode & Fitur | Catatan Kesenjangan |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Li et al. (2016) | *Mech. Syst. Signal Process.* 76–77 | `10.1016/j.ymssp.2016.02.007` | Akustik + Getaran gearbox | Deep Random Forest Fusion | Tanpa pemisahan BSS multi-kanal / CSD alignment |
| Alghassi et al. (2020) | *PHM-Besançon* | `10.1109/PHM-Besancon49106.2020.00009` | Getaran mesin | Fitur frekuensi + RF, KNN, SVM | Tanpa pemisahan sumber FastICA-CSD |
| Jaber (2024) | *J. Failure Analysis & Prevention* | `10.1007/s11668-024-01883-0` | Sinyal getaran domain waktu | Komparasi ML + seleksi fitur | Fokus seleksi fitur temporal standar tanpa separasi multi-kanal FastICA |
| Raj et al. (2024) | *Information* 15(5):259 | `10.3390/info15050259` | Akselerometer CWRU | ML & DL langsung dari data mentah | Menggunakan dataset laboratorium industri CWRU, bukan rig MEMS berderau motor/gear |
| Chennana et al. (2025) | *Scientific Reports* | `10.1038/s41598-025-93133-y` | Getaran rolling bearing | Fusi fitur dalam & tekstur (*log Mel-spectrogram + MBH-LPQ*) | Berbasis representasi spektrogram/tekstur tanpa pemisahan multi-sensor MPU6050 |

### Klaster C — Sensor MEMS `MPU6050` & Metodologi Evaluasi Deret Waktu
| Referensi | Jurnal / Prosiding | DOI / Sumber Terverifikasi | Fokus | Keterkaitan dengan Studi Ini |
| :--- | :--- | :--- | :--- | :--- |
| Aziz et al. (2020) | *ICECCE* | `10.1109/ICECCE49384.2020.9179326` | Akuisisi akselerometer triaksial & magnitudo resultan | Dasar komputasi magnitudo percepatan $a = \sqrt{a_x^2 + a_y^2 + a_z^2}$ |
| Triyunita et al. (2023) | *IJSRST* | `10.32628/IJSRST52310620` | Prototipe deteksi getaran `MPU-6050` untuk durabilitas bangunan | Aplikasi SHM statis/bangunan, bukan klasifikasi keparahan bearing |
| Sáez et al. (2025) | *LACCEI* | `10.18687/LACCEI2025.1.1.848` | Analisis presisi & kalibrasi `MPU-6050` untuk tremor | Menyoroti kebutuhan kalibrasi/batasan metrologi `MPU-6050` |
| Hendriks et al. (2022) | *Mech. Syst. Signal Process.* 169 | `10.1016/j.ymssp.2021.108732` | Kritik protokol benchmark CWRU (*bearing/run-level separation*) | Landasan perlunya pemisahan evaluasi bebas kebocoran |
| Wheat et al. (2024) | *IEEE Access* 12 | `10.1109/ACCESS.2024.3497716` | Dampak *data leakage* pemisahan acak sinyal getaran (penurunan >40% saat leak dihapus) | Menguatkan urgensi validasi blok waktu (*chronological / group split*) |
| Vieira et al. (2026) | *Mech. Syst. Signal Process.* 258 / *arXiv* | `10.48550/arXiv.2509.22267` | Protokol evaluasi realistis diagnosis bearing & metrik *Macro AUROC* | Landasan pelaporan metrik *Macro ROC-AUC / PR-AUC* selain akurasi |
| **Paper 1 (Studi Awal Tim)** | Draft [`paper-bearing-en-ieee-final.pdf`](file:///H:/My%20Drive/PC/_riset/2022/didanai/04%20bearing%20ok/paper/latex/paper-bearing-en-ieee-final.pdf) | Arsip internal | `4× MPU6050 + TCA9548A`, `FastICA-CSD`, `12` fitur dasar + `RF` | Memakai arsip fitur `3result25` (tanpa berkas mentah asli), Welch `nperseg` tak seragam, dan fitur `Baseline-12` |

---

## 2. Rumusan *Research Gap* yang Terverifikasi

1. **Gap 1 — Kesenjangan Aplikasi `FastICA-CSD` pada Rig *Drivetrain* Multi-Sensor MEMS Berbiaya Rendah:**  
   Pada studi diagnosis bearing berbasis ML terbaru yang ditinjau (`Raj et al., 2024`; `Chennana et al., 2025`; `Jaber, 2024`), pengujian berfokus pada dataset berakselerometer industri tunggal atau sinyal temporal tanpa interferensi terpisah dari komponen penggerak sekitar. Sementara itu, studi BSS/ICA yang ditinjau (`Atmaja & Arifianto, 2009`; `Yao et al., 2017`; `Ding et al., 2019`; `Chen et al., 2021`; `Yan et al., 2025`; `Mika et al., 2025`) sebagian besar menargetkan sinyal akustik atau isolasi frekuensi tanpa menguji penyejajaran permutasi otomatis berbasis `CSD` pada rig **4× MPU6050** berbiaya rendah di mana getaran motor DC dan *differential gear* mendominasi energi sinyal bearing.

2. **Gap 2 — Keterbatasan `12` Fitur Dasar Pasca-Normalisasi Skala di Bawah Evaluasi Blok Waktu (*Split-First*):**  
   Sebagaimana ditekankan oleh `Hendriks et al. (2022)`, `Wheat et al. (2024)`, dan `Vieira et al. (2026)`, evaluasi deret waktu getaran memerlukan pemisahan berbasis blok/sesi agar generalisasi tidak terdistorsi. Ketika prinsip ini diterapkan secara ketat (*Split-First* + Welch PSD seragam `nperseg=100`) pada studi awal `12` fitur dasar (**Paper 1**), penghapusan skala energi absolut oleh `FastICA + StandardScaler` (untuk mencegah bias kecepatan `242–662 rpm`) menurunkan akurasi 5-kelas ke `61.53%–68.36%`. Hingga studi ini dilakukan, belum dikaji secara empiris apakah **perluasan deskriptor waktu-impuls dan struktur spektral murni dari 1 IC ternormalisasi (`Rich-IC-33`)** mampu memulihkan daya pisah 5-kelas lintas kecepatan dan lintas 10 keluarga *classifier* tanpa mengorbankan invariansi skala maupun *confounding* antar-sensor.

3. **Gap 3 — Kurangnya Evaluasi *Hold-Out* Kronologis & Uji Pergeseran Pelumasan (`Tanpa_Pelumas`):**  
   Pada rangkaian studi pembanding yang ditinjau maupun Paper 1, evaluasi belum menguji model terlatih secara simultan pada *chronological hold-out* blok waktu akhir serta rekaman uji di luar distribusi latih berupa kondisi kering pelumas (*dry-lubrication* / `Tanpa_Pelumas`) di berbagai kecepatan putar (`242–662 rpm`).

---

## 3. Kontribusi Terbukti & Judul Ideal yang Mengalir dari Gap

1. **Solusi Gap 1 & 2 (`Rich-IC-33` + `FastICA-CSD`):** Mengangkat akurasi 5-kelas `Split-First` di `W=500` sebesar `+10.98` s.d. `+18.40 pp` lintas seluruh 10 *classifier* (`SVM-RBF = 80.36%`), mencapai **`82.66%`** (`SVM-RBF`, `Macro ROC-AUC = 0.9656`) dan **`92.24%`** biner (*Normal vs Fault*) pada `W=700`, sekaligus membuktikan `FastICA-CSD` menekan SD antar-blok hampir separuhnya (`6.02% -> 2.86%`).
2. **Solusi Gap 3 (*Hold-Out Blok 5* & `Tanpa_Pelumas`):** Membuktikan generalisasi kronologis **`80.46%`** 5-kelas dan **`92.88%`** biner (`SVM-RBF`), serta mendokumentasikan respons kerusakan `100%` di `242 rpm` dan `49.1%–58.7%` di `662 rpm` pada kondisi kering pelumas.

**Judul Ideal yang Direkomendasikan:**  
> **FastICA-CSD Signal Separation and Enriched Time-Spectral Features for Multi-Channel Bearing Fault Diagnosis: An Empirical Study**
