# Spesifikasi Teknis & Desain Eksperimen (`EXPERIMENTAL-SETUP.md`)

Dokumen ini merinci spesifikasi perangkat keras, skenario pengambilan data mentah, pipeline pemrosesan sinyal (**FastICA + CSD + StandardScaler + Welch PSD**), definisi fitur **`Baseline-12`** dan **`Rich-IC-33`**, protokol validasi bebas kebocoran (*0% overlap & preprocessing leakage*), konfigurasi model, serta peta artefak eksperimen pada workspace **`G:\My Drive\newbearing`**.

---

## 1. Perangkat Keras & *Testbed* Mekanis

| Komponen | Spesifikasi Terverifikasi | Keterangan / Peran |
| :--- | :--- | :--- |
| **Objek Uji (*Bearing*)** | Ball bearing **7 bola** (*rolling elements*) | Variasi kerusakan: `0, 1, 2, 3, 4` bola dilepas (`0%, 14.3%, 28.6%, 42.9%, 57.1%` kehilangan bola) |
| **Rangkaian Mekanis** | Motor DC $\rightarrow$ *Differential Gear* $\rightarrow$ Poros Ganda (*Bearing 1* & *Bearing 2*) | Bearing 1 dibiarkan normal sebagai referensi; Bearing 2 diberi variasi pelepasan bola |
| **Sensor Getaran** | **4× Akselerometer MPU6050** (pustaka `MPU6050_tockn`, rentang default `±2g`) | Menghitung komponen triaksial ($a_x, a_y, a_z$) dan magnitudo resultan $a = \sqrt{a_x^2 + a_y^2 + a_z^2}$ |
| **Multiplexer I2C** | **TCA9548A** pada alamat I2C **`0x70`** | Kanal aktif: **0, 2, 4, 7** untuk keempat sensor |
| **Mikrokontroler & Komunikasi** | **Arduino Mega 2560**, polling sekuensial (`> 1 ms` *timer gate*) | Streaming data via **USB Type-B** pada kecepatan **`115,200 bps`** ke Python |

### Pemetaan Posisi 4 Sensor
- **`Sensor 1`**: Terpasang pada **Bearing 1** (kondisi normal / referensi)
- **`Sensor 2`**: Terpasang pada **Motor DC** (sumber penggerak / bising)
- **`Sensor 3`**: Terpasang pada **Bearing 2** (target bearing uji variasi kerusakan `1–4` bola lepas & `Tanpa_Pelumas`)
- **`Sensor 4`**: Terpasang pada **Differential Gear** (sumber bising transmisi)

---

## 2. Dataset Mentah (`data/raw/`) & Pemetaan Kelas

Seluruh eksperimen pelatihan ulang menggunakan **15 file CSV** rekaman kontinyu berdurasi **`18,000` baris × `16` kolom** per file (4 resultan `Sensor 1..4` + 12 kanal triaksial `Ax1..Az4`). Hanya 4 kolom resultan (`Sensor 1..4`) yang dibaca (`usecols=["Sensor 1", "Sensor 2", "Sensor 3", "Sensor 4"]`), dengan total **`0` nilai `NaN`** di seluruh berkas.

### 2.1 Kondisi Kecepatan Putar Motor
- **`posisi_1`**: **`242 rpm`**
- **`posisi_2`**: **`490 rpm`**
- **`posisi_3`**: **`662 rpm`**

### 2.2 Tabel Pemetaan 5 Kelas & File Sumber
| Label (`class`) | Deskripsi Kondisi | Kehilangan Bola | Prefix File Sumber di `data/raw/` (`*_posisi_{1,2,3}.csv`) | Kanal Target Fisik | Total Sampel Mentah (`3` RPM) |
| :---: | :--- | :---: | :--- | :---: | :---: |
| **`0`** | Normal (Sehat) | 0 / 7 (`0.0%`) | `Bearing_1_Bola_Lepas` | `Sensor 1` (indeks `0`) | `54,000` |
| **`1`** | Kerusakan Level 1 | 1 / 7 (`14.3%`) | `Bearing_1_Bola_Lepas` | `Sensor 3` (indeks `2`) | `54,000` |
| **`2`** | Kerusakan Level 2 | 2 / 7 (`28.6%`) | `Bearing_2_Bola_Lepas` | `Sensor 3` (indeks `2`) | `54,000` |
| **`3`** | Kerusakan Level 3 | 3 / 7 (`42.9%`) | `Bearing_3_Bola_Lepas` | `Sensor 3` (indeks `2`) | `54,000` |
| **`4`** | Kerusakan Level 4 | 4 / 7 (`57.1%`) | `Bearing_4_Bola_Lepas` | `Sensor 3` (indeks `2`) | `54,000` |
| *Diagnostik* | Tanpa Pelumas (*Dry-Lube*) | Uji khusus (`-1`) | `Tanpa_Pelumas` (`3` file @ `18,000`) | `Sensor 3` (indeks `2`) | `54,000` |

*Catatan Referensi:* File [`data/reference/3result25-500-5_nfica_stat.csv`](file:///G:/My%20Drive/newbearing/data/reference/3result25-500-5_nfica_stat.csv) (`3,300 × 13`) disimpan terpisah sebagai referensi historis saja dan **tidak** dipakai melatih model di `newbearing`. Berkas dari `H:\My Drive\PC\mypaper\risnandi\` juga **tidak** digabungkan (duplikat SHA-256, ketidakseimbangan kelas/skala, dan perbedaan sensor MPU9250).

---

## 3. Pipeline Pemrosesan Sinyal & Ekstraksi Fitur (`src/bearing_pipeline.py`)

### Tahap 1 — Blind Source Separation (*FastICA*)
- Algoritma: `sklearn.decomposition.FastICA(n_components=4, random_state=123, max_iter=2000)`
- Masukan: matriks sinyal campuran 4 kanal $\mathbf{X} \in \mathbb{R}^{N \times 4}$ (`Sensor 1..4`).
- Keluaran: 4 komponen independen $\mathbf{S} = \mathbf{X}\mathbf{W}^{\top} \in \mathbb{R}^{N \times 4}$.

### Tahap 2 — Penyelarasan Kanal via *Cross Spectral Density* (CSD)
- Karena `FastICA` menghasilkan urutan komponen acak (*permutation ambiguity*), komponen target dipilih melalui *magnitude-squared coherence*:
  $$C_{x_i y_j}(f) = \frac{\left|P_{x_i y_j}(f)\right|^2}{P_{x_i x_i}(f)\,P_{y_j y_j}(f)}, \qquad \mathrm{coh}_{\mathrm{mean}}(i, j) = \frac{1}{K}\sum_{k=1}^{K} C_{x_i y_j}(f_k)$$
- Implementasi: `scipy.signal.coherence(x, s_ic, fs=100.0, nperseg=50)`.
- Komponen terpilih untuk target kanal fisik $i$: $\hat{j}(i) = \arg\max_j \mathrm{coh}_{\mathrm{mean}}(i, j)$.

### Tahap 3 — Standardisasi Sinyal
- `sklearn.preprocessing.StandardScaler()` ($z$-score: rata-rata `0`, standar deviasi `1`) diterapkan pada sinyal target terpilih sebelum masuk pemotongan jendela (*windowing*).

### Tahap 4 — Segmentasi *Sliding Window* & Ekstraksi Fitur (`Baseline-12` vs `Rich-IC-33`)
- Parameter geser (*stride*): **`step = 25` sampel**.
- Ukuran jendela (*window*): **`W = 300`**, **`W = 500`**, dan **`W = 700`** (`W = 700` dipilih sebagai konfigurasi final utama).
- Estimator spektral Welch PSD **diseragamkan untuk semua kelas `0..4`**: `scipy.signal.welch(seg, nperseg=min(100, W), average="median")`.

#### A. Fitur `Baseline-12` (`FEAT_COLS_12`)
1–6 (Domain Waktu): `mean`, `std`, `max` (`|max(seg)|`), `min` (`|min(seg)|`), `kurtosis` (`fisher=True, bias=False`), `skew` (`bias=False`).  
7–12 (Welch PSD): `psd_mean`, `psd_std`, `psd_kurtosis`, `psd_skew`, `psd_max` ($\sqrt{\max(\text{psd})}$), `psd_min` ($\sqrt{\min(\text{psd})}$).

#### B. Fitur Tambahan `Rich-IC-33` (`FEAT_COLS_33`, total 33 fitur murni dari 1 IC bersih)
- **11 Fitur Waktu, Impuls, & Turunan Lokal (13–23):**
  - `rms`: $\sqrt{\text{mean}(\text{seg}^2)}$
  - `ptp`: $\max(\text{seg}) - \min(\text{seg})$
  - `iqr`: $Q_{75} - Q_{25}$
  - `abs_mean`: $\text{mean}(|\text{seg}|)$
  - `crest_factor`: $\max(|\text{seg}|) / (\text{rms} + \epsilon)$
  - `impulse_factor`: $\max(|\text{seg}|) / (\text{abs\_mean} + \epsilon)$
  - `shape_factor`: $\text{rms} / (\text{abs\_mean} + \epsilon)$
  - `zcr`: laju perpotongan nol sinyal terpusat (*zero-crossing rate*)
  - `diff1_rms`: RMS turunan pertama (`np.diff(seg)`)
  - `diff1_kurtosis`: kurtosis turunan pertama (`np.diff(seg)`)
  - `diff2_rms`: RMS turunan kedua (`np.diff(seg, n=2)`)
- **10 Fitur Struktur Spektral Welch PSD (24–33):**
  - `psd_bp_0` .. `psd_bp_3`: fraksi energi relatif pada 4 pita frekuensi yang membagi seluruh bin PSD secara merata ($\sum p_{\text{band}} / \sum \text{psd}$)
  - `spectral_centroid`: pusat massa frekuensi ternormalisasi (`[0, 1]`)
  - `spectral_spread`: lebar sebaran spektral di sekitar *centroid*
  - `spectral_entropy`: entropi Shannon spektrum ternormalisasi ($\in [0, 1]$)
  - `spectral_flatness`: rasio rata-rata geometrik terhadap aritmetik PSD
  - `psd_peak_ratio`: $\max(\text{psd}) / (\text{mean}(\text{psd}) + \epsilon)$
  - `psd_peak_loc`: lokasi indeks frekuensi puncak ternormalisasi (`[0, 1]`)

---

## 4. Desain Validasi Bebas Kebocoran (*Zero-Leakage Protocol*)

### A. Protokol Utama: *Split-First* 5-Fold Blocked Time-Series CV (`build_split_first_fold`)
1. Setiap rekaman `18,000` sampel dipotong lebih dulu menjadi **5 blok waktu berurutan** @ `3,600` sampel (`Blok 0..4`).
2. Pada fold uji $f$:
   - **`FastICA`**, **`CSD Coherence Alignment`**, dan **`StandardScaler`** di-`fit()` **hanya pada 4 blok latih (`14,400` sampel)**, lalu di-`.transform()` ke blok uji $f$ (`3,600` sampel).
   - *Windowing* dilakukan terpisah di dalam masing-masing blok (`inclusive_end=True`):
     - `W = 300`: `133` jendela/blok $\rightarrow$ `7,980` latih, `1,995` uji/fold (`9,975` OOF).
     - `W = 500`: `125` jendela/blok $\rightarrow$ `7,500` latih, `1,875` uji/fold (`9,375` OOF).
     - `W = 700`: `117` jendela/blok $\rightarrow$ `7,020` latih, `1,755` uji/fold (`8,775` OOF).
3. Menjamin **`0%` kebocoran *overlap*** dan **`0%` kebocoran prapemrosesan**.

### B. Protokol Pembanding: *Unified Feature* 5-Fold Block CV dengan Jeda `GAP` (`build_unified_fold_masks`)
- Mengekstrak fitur lebih dulu dari seluruh `18,000` baris (`data/processed/mentah_w{300,500,700}_step25_fica_rich33.csv`: `10,620`, `10,500`, dan `10,380` jendela), membagi tiap stream menjadi 5 blok kontigu, lalu membuang **`GAP = ceil(W / step)` jendela** (`12`, `20`, `28`) di perbatasan latih–uji.

---

## 5. Konfigurasi 10 *Classifier* & Uji Final (`Notebook 02 & 03`)

### 5.1 Sepuluh Konfigurasi Classifier Benchmark (`get_comparator_models` + `tune_rf_nested`)
1. **`Random Forest (Regularized)`**: `n_estimators=100`, `max_depth=5`, `min_samples_split=100`, `min_samples_leaf=5`, `random_state=123`.
2. **`Random Forest (Nested-CV)`**: Inner 4-fold `GroupKFold` (`groups` = `(kelas, kecepatan, blok)`), `GridSearchCV` atas `n_estimators=[200]`, `max_depth=[5, 8, 12]`, `min_samples_split=[10, 30]`, `min_samples_leaf=[2, 5]`.
3. **`Extra Trees (200)`**: `ExtraTreesClassifier(n_estimators=200, max_depth=16, min_samples_leaf=2, random_state=123)`.
4. **`HistGradientBoosting`**: `HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.08, random_state=123)`.
5. **`SVM (RBF)`**: `make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, probability=True, random_state=123))`.
6. **`MLP (ANN)`**: `make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=1000, early_stopping=True, random_state=123))`.
7. **`Gradient Boosting`**: `GradientBoostingClassifier(random_state=123)`.
8. **`KNN (k=5)`**: `make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))`.
9. **`Decision Tree`**: `DecisionTreeClassifier(random_state=123)`.
10. **`Logistic Regression`**: `make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=123))`.

### 5.2 Pelatihan Final & Uji Diagnostik (`Notebook 03`)
- **Chronological Hold-Out:** Latih pada `Blok 0..3` (`14,400` sampel/stream, `7,020` jendela pada `W=700`), uji pada `Blok 4` (`3,600` sampel terakhir/stream, `1,755` jendela = `351`/kelas).
- **Diagnostik Kering Pelumas (`Tanpa_Pelumas`):** Inferensi dengan `SVM (RBF)` dan `Random Forest (Nested-CV)` pada `3` rekaman `Tanpa_Pelumas` (`242, 490, 662 rpm`, `692` jendela/RPM pada `W=700, step=25, inclusive_end=False`).

---

## 6. Peta Artefak Output Lengkap

| Sumber / Tahap | Output CSV & Data (`data/processed/`, `outputs/metrics/`) | Output Grafik 300 DPI (`outputs/figures/`) | Output Model / Arsip (`outputs/models/`, `outputs/baseline_12feat/`, `experiments/`) |
| :--- | :--- | :--- | :--- |
| **`Notebook 01`** | `raw_signal_audit.csv`, `extraction_csd_meta_w{300,500,700}{,_rich33}.csv`, `mentah_w{300,500,700}_step25_fica{,_rich33}.csv` | `fig01_raw_4sensors.png`, `fig02_fastica_separated.png`, `fig03_csd_coherence_matrix.png`, `fig04_normalized_signal.png` | — |
| **`Notebook 02`** | `split_first_baseline12_vs_rich33.csv`, `split_first_fastica_ablation_and_10models.csv`, `split_first_10models_benchmark_w{500,700}.csv`, `split_first_per_class_metrics.csv`, `split_first_binary_normal_vs_fault.csv`, `window_ablation_300_500_700.csv`, `unified_leakfree_10models_benchmark.csv`, `rich33_feature_importance_gini.csv` | `fig05_leakfree_10models_comparison.png`, `fig06_cm_split_first_fastica_comparison.png`, `fig07_roc_pr_curves_oof.png`, `fig08_window_ablation_300_500_700.png`, `fig09_feature_importance_gini.png` | Arsip baseline lama di `outputs/baseline_12feat/` |
| **`Notebook 03`** | `holdout_block5_summary.csv`, `holdout_block5_per_class_metrics.csv`, `tanpa_pelumas_predictions.csv` | `fig10_holdout_confusion_matrix.png`, `fig11_tanpa_pelumas_distribution.png` | `rf_bearing_model_final.joblib`, `svm_bearing_model_final.joblib`, `model_metadata.json` |
| **Eksperimen Eksplorasi & Laporan** | Log hasil ablasi di `experiments/` | — | `experiments/01_explore_rich33_vs_ratio36.py`, `experiments/02_check_rich33_fastica_ablation.py`, `experiments/run_all_notebooks_local.py`, `TECHNICAL-REPORT.md` |

---

## 7. Batasan Teknis yang Diketahui (*Known Limitations*)
1. **Kopling Mekanis Rekaman Berpasangan:** Pada `Bearing_1_Bola_Lepas_posisi_{1..3}.csv`, sinyal Normal (`Sensor 1`) direkam bersamaan dengan kerusakan 1 bola (`Sensor 3`) pada poros yang sama (koherensi silang CSD `0.28–0.37`).
2. **Penghilangan Skala Amplitudo oleh `FastICA` + `StandardScaler`:** Penstandaran per stream menghilangkan selisih energi RMS absolut (`S3_std` vs `S1_std`), memaksa model mengandalkan ciri intrinsik bentuk gelombang, turunan impak, dan struktur spektral (`Rich-IC-33`).
3. **Polling I2C Sekuensial:** Multiplexer `TCA9548A` membaca 4 kanal bergilir dengan *timer gate* `> 1 ms`, membatasi frekuensi Nyquist efektif dibanding akselerometer piezoelektrik berkecepatan tinggi.
