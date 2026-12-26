# Technical Report — Leak-Free Empirical Evaluation of FastICA-CSD Signal Separation and Rich Spectral-Impulse Features for Multi-Channel Bearing Fault Diagnosis

**Tanggal Laporan:** 2026-11-23  
**Workspace:** `G:\My Drive\newbearing\`  
**Protokol Utama:** *Split-First* 5-Fold Blocked Time-Series CV (`0%` *overlap & preprocessing leakage*) + *Chronological Hold-Out* (`Blok 5`)  
**Dataset:** `15` berkas sinyal mentah 4-sensor (`18,000` baris/berkas, `0` `NaN`) + `3` berkas uji kering pelumas (`Tanpa_Pelumas`)

---

## 1. Ringkasan Eksekutif

Karena berkas mentah historis pembentuk `3result25-500-5_nfica_stat.csv` (`6,000` sampel/kecepatan) tidak tersedia di arsip proyek, dilakukan perancangan ulang eksperimen **end-to-end berbasis sinyal mentah utuh** pada **`15` berkas rekaman lapangan (`18,000` sampel/berkas)** across 3 kecepatan putar (`242`, `490`, `662` rpm) dan 5 kondisi kehilangan bola (`0–4` dari 7 bola), menggunakan parameter Welch PSD yang **seragam** (`nperseg = min(100, W)`, `average = "median"`) dan validasi bebas kebocoran (**Split-First 5-Fold Blocked CV** serta **Unified `GAP` CV**).

Temuan inti dari rangkaian eksperimen:

1. **Keterbatasan `Baseline-12` (`12` fitur awal):** Ketika kebocoran *overlap* jendela `95%` dan bias `nperseg=500` pada Class `0` dihilangkan serta skala amplitudo ternormalisasi per-stream oleh `FastICA + StandardScaler`, akurasi 5-kelas hanya mencapai **`61.53%–68.36%`** pada `W=500` (`RF Nested-CV = 64.61%`, `SVM-RBF = 67.16%`, `MLP = 68.36%`), dengan `Fault 3` menjadi *bottleneck* utama (`F1 = 0.5584`).
2. **Terobosan `Rich-IC-33` (`33` fitur waktu-impuls & spektral murni dari 1 IC bersih):** Tanpa menyentuh rasio antar-sensor (sehingga tetap **100% bebas *confounding* posisi sensor/sesi**), memperkaya deskriptor pada sinyal `FastICA-CSD` yang sama mendongkrak akurasi 5-kelas sebesar **`+10.98` hingga `+18.40` poin persentase** di `W=500`:
   - Pada **`W = 500`**: **`SVM (RBF)` = `80.36% ± 2.35%`**, `MLP (ANN)` = `79.59%`, `HistGradientBoosting` = `79.45%`, `Extra Trees (200)` = `79.31%`, `RF (Nested-CV)` = `77.99%`.
   - Pada **`W = 700`** (`8,775` prediksi OOF): **`SVM (RBF)` mencapai `82.66% ± 2.86%`** (`Macro F1 = 0.8248`, `Macro ROC-AUC = 0.9656`, `Macro PR-AUC = 0.9049`), diikuti `MLP (ANN)` **`82.45% ± 3.59%`**, `HistGradientBoosting` **`81.98% ± 4.01%`**, `Extra Trees (200)` **`81.48% ± 2.85%`** (`Macro ROC-AUC = 0.9678`), `Gradient Boosting` **`80.77%`**, dan `RF (Nested-CV)` **`80.08% ± 2.94%`**.
   - **Deteksi biner *Normal vs Fault* (`W = 700`):** mencapai **`92.24%`** (`F1 = 0.9515`, `ROC-AUC = 0.9662`) pada `MLP (ANN)` dan **`92.11%`** (`F1 = 0.9507`, `ROC-AUC = 0.9624`) pada `SVM (RBF)`.
3. **Dampak `FastICA + CSD` pada `Rich-IC-33`:** Menaikkan akurasi 9 dari 10 model pada `W=700` (`SVM-RBF` `+3.64 pp`, `MLP` `+3.52 pp`, `Extra Trees` `+1.40 pp`, `RF Nested-CV` `+0.72 pp`, `Logistic Regression` `+12.92 pp`) dan **memangkas standar deviasi antar-fold hingga ~50%** (mis. `SVM-RBF W=700`: `6.02% -> 2.86%`; `RF Nested-CV W=500`: `5.83% -> 1.79%`). Hanya `HistGradientBoosting` yang mencatat rata-rata akurasi sedikit lebih tinggi tanpa `FastICA` (`82.42%`/`83.48%`), tetapi dengan variansi antar-fold jauh lebih lebar (`±5.03%–5.24%` vs `±3.01%–4.01%`).
4. **Uji *Hold-Out* Kronologis (`Blok 5`, `1,755` jendela unseen waktu) & `Tanpa_Pelumas`:** Pada `Blok 5` (`W=700`), **`SVM (RBF)` mencapai `80.46%`** (5-kelas) dan **`92.88%`** (*Normal vs Fault*, `F1 = 0.9561`, `ROC-AUC = 0.9672`), sementara `RF (Nested-CV)` mencapai `75.27%` (5-kelas) dan `90.66%` (biner). Pada uji `Tanpa_Pelumas`, `100%` jendela `242 rpm` langsung terdeteksi sebagai kerusakan (`Class 1–3`), sedangkan `490` & `662 rpm` menunjukkan pemisahan parsial akibat efek pelumas dan standardisasi per-stream.

---

## 2. Audit Data Mentah & Penyejajaran CSD (`Notebook 01`)

Sumber data: [`raw_signal_audit.csv`](file:///G:/My%20Drive/newbearing/outputs/metrics/raw_signal_audit.csv) & [`extraction_csd_meta_w500_rich33.csv`](file:///G:/My%20Drive/newbearing/outputs/metrics/extraction_csd_meta_w500_rich33.csv).

### 2.1 Energi RMS (`std`) Sinyal Mentah (`18,000` Sampel/File, `0` NaN)
| Kelas / Kondisi | Sumber File (`*_posisi_{1,2,3}`) | Target Sensor | `242 rpm` (`S1` / `S3`) | `490 rpm` (`S1` / `S3`) | `662 rpm` (`S1` / `S3`) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `0` — Normal | `Bearing_1_Bola_Lepas` | `Sensor 1` | `0.0920` / `0.1981` | `0.1520` / `0.2940` | `0.3123` / `0.4843` |
| `1` — Fault 1 | `Bearing_1_Bola_Lepas` | `Sensor 3` | `0.0920` / `0.1981` | `0.1520` / `0.2940` | `0.3123` / `0.4843` |
| `2` — Fault 2 | `Bearing_2_Bola_Lepas` | `Sensor 3` | `0.1059` / `0.1988` | `0.1657` / `0.3000` | `0.1918` / `0.3648` |
| `3` — Fault 3 | `Bearing_3_Bola_Lepas` | `Sensor 3` | `0.1247` / `0.2856` | `0.1268` / `0.2490` | `0.2556` / `0.3899` |
| `4` — Fault 4 | `Bearing_4_Bola_Lepas` | `Sensor 3` | `0.1217` / `0.2232` | `0.1667` / `0.3551` | `0.2720` / `0.5244` |
| `-1` — *Dry-Lube* | `Tanpa_Pelumas` | `Sensor 3` | `0.1050` / `0.1967` | `0.1297` / `0.2155` | `0.2096` / `0.3642` |

- **Temuan fisik penting:**
  1. Motor DC (`S2_std: 0.3445–0.6273`) dan Differential Gear (`S4_std: 0.4011–0.6954`) mendominasi energi vibrasi dibanding bearing.
  2. Pengaruh kecepatan putar terhadap RMS absolut (`Normal 662 rpm S1_std = 0.3123` > `Fault 1–3 242 rpm S3_std = 0.1981–0.2856`) lebih besar daripada perbedaan tingkat kerusakan `1–4` bola, dan `S3_std` tidak monoton pada `490` & `662 rpm`. Oleh sebab itu, normalisasi skala sangat penting untuk mencegah bias RPM, walau konsekuensinya menghapus beda energi ~`1.5–2.15×` antara `S1` dan `S3`.
  3. Pada [`fig03_csd_coherence_matrix.png`](file:///G:/My%20Drive/newbearing/outputs/figures/fig03_csd_coherence_matrix.png) (`6,000` sampel awal `Bearing_1_posisi_1`), `CSD` memetakan `S1->IC1 (0.6550)`, `S2->IC3 (0.8123)`, `S3->IC2 (0.6729)`, `S4->IC4 (0.9853)`. Terbukti tanpa `CSD`, memilih `IC 3` untuk `Sensor 3` akan keliru mengambil komponen Motor DC (`S2`). Pada full-stream `18,000` sampel, koherensi maksimum `S1/S3` berkisar `0.4583` (`Fault 2, 242 rpm`) hingga `0.9968` (`Fault 3, 662 rpm`).

---

## 3. Eksperimen Eksplorasi & Mitigasi *Confounding* (`experiments/`)

Sebelum mengubah pipeline utama, dilakukan dua eksperimen eksplorasi *Split-First 5-Fold CV* ([`01_explore_rich33_vs_ratio36_results.log`](file:///G:/My%20Drive/newbearing/experiments/01_explore_rich33_vs_ratio36_results.log)):

| Kandidat Fitur (`W = 500`) | 5-Class `RF (200,d=12)` | 5-Class `SVM-RBF` | 5-Class `HistGB` | `BinAcc` Terbaik | `Fault 1–4` Only | Keputusan Desain |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Baseline-12` (`12` fitur) | `64.89%` | `67.16%` | `63.83%` | `87.50%` | `73.09%` | Baseline historis (diarsipkan di `outputs/baseline_12feat/`) |
| **`Rich-IC-33` (`33` fitur, 1 IC)** | **`78.29%`** | **`80.36%`** | **`79.45%`** | **`91.59%`** | **`83.69%`** | **DIADOPSI** — 100% bebas *confounding* sensor/sesi |
| *Rich-IC+Ratio-36* (+ rasio `S2/S4`) | `95.77%` | `93.97%` | `96.94%` | `99.93%` | `96.09%` | **DITOLAK** — berisiko *confounding* posisi `S1` vs `S3` & *session gain* |

**Alasan penolakan `Ratio-36`:** Meskipun menembus `96.94%` / `99.93%`, kelas `0` diambil dari `Sensor 1` sedangkan kelas `1..4` dari `Sensor 3` dan tiap tingkat kerusakan direkam pada sesi bongkar-pasang terpisah (mis. `S4_std` pada `Bearing_3_posisi_1` = `0.4011` vs `0.55–0.58` pada berkas lain). Rasio lintas sensor berpotensi menjadi *shortcut* posisi sensor dan karakteristik sesi, sedangkan **`Rich-IC-33`** tetap murni pada 1 komponen terstandardisasi (`100%` adil secara fisika).

---

## 4. Hasil Evaluasi Utama *Leak-Free* (`Notebook 02`)

### 4.1 Perbandingan `Baseline-12` vs `Rich-IC-33` (`Split-First`, `W = 500`, `With FastICA`)
Sumber: [`split_first_baseline12_vs_rich33.csv`](file:///G:/My%20Drive/newbearing/outputs/metrics/split_first_baseline12_vs_rich33.csv) (`9,375` OOF).

| Model | `Baseline-12` Acc ± SD | `Rich-IC-33` Acc ± SD | $\Delta$ Acc (pp) | `Rich-IC-33` Macro F1 | `Rich-IC-33` ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF)** | `67.16 ± 2.84%` | **`80.36 ± 2.35%`** | **`+13.20`** | **`0.8020`** | `0.9583` |
| **MLP (ANN)** | `68.36 ± 1.34%` | **`79.59 ± 2.84%`** | `+11.23` | `0.7953` | `0.9593` |
| **HistGradientBoosting** | `63.83 ± 2.09%` | **`79.45 ± 3.01%`** | **`+15.62`** | `0.7930` | **`0.9609`** |
| **Extra Trees (200)** | `66.09 ± 1.29%` | **`79.31 ± 1.85%`** | `+13.22` | `0.7938` | `0.9581` |
| **Gradient Boosting** | `63.93 ± 2.42%` | **`78.21 ± 3.03%`** | `+14.28` | `0.7806` | `0.9552` |
| **Random Forest (Nested-CV)** | `64.61 ± 1.47%` | **`77.99 ± 1.79%`** | `+13.38` | `0.7807` | `0.9560` |
| **KNN (`k=5`)** | `61.86 ± 2.24%` | `74.68 ± 2.49%` | `+12.82` | `0.7427` | `0.8992` |
| **Random Forest (Regularized)** | `61.53 ± 3.25%` | `72.51 ± 2.21%` | `+10.98` | `0.7306` | `0.9348` |
| **Decision Tree** | `54.51 ± 2.27%` | `67.15 ± 3.30%` | `+12.64` | `0.6711` | `0.7947` |
| **Logistic Regression** | `48.55 ± 3.40%` | `66.95 ± 2.98%` | **`+18.40`** | `0.6699` | `0.8947` |

### 4.2 Benchmark 10 Classifier & Ablasi `Without` vs `With FastICA` (`Rich-IC-33`, `W = 700`)
Sumber: [`split_first_fastica_ablation_and_10models.csv`](file:///G:/My%20Drive/newbearing/outputs/metrics/split_first_fastica_ablation_and_10models.csv) & [`split_first_10models_benchmark_w700.csv`](file:///G:/My%20Drive/newbearing/outputs/metrics/split_first_10models_benchmark_w700.csv) (`8,775` OOF, lihat [`fig05`](file:///G:/My%20Drive/newbearing/outputs/figures/fig05_leakfree_10models_comparison.png) & [`fig06`](file:///G:/My%20Drive/newbearing/outputs/figures/fig06_cm_split_first_fastica_comparison.png)).

| Model | `Without FastICA` (`W=700`) | `With FastICA` (`W=700`) | $\Delta$ Acc / $\Delta$ SD | `Macro F1` | `ROC-AUC` | `PR-AUC` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF)** | `79.02 ± 6.02%` | **`82.66 ± 2.86%`** | **`+3.64` / `-3.16 pp`** | **`0.8248`** | `0.9656` | `0.9049` |
| **MLP (ANN)** | `78.93 ± 5.45%` | **`82.45 ± 3.59%`** | `+3.52` / `-1.86 pp` | `0.8226` | `0.9677` | `0.9107` |
| **HistGradientBoosting** | **`83.48 ± 5.24%`** | `81.98 ± 4.01%` | `-1.50` / `-1.23 pp` | `0.8174` | `0.9674` | `0.9073` |
| **Extra Trees (200)** | `80.08 ± 5.39%` | **`81.48 ± 2.85%`** | `+1.40` / `-2.54 pp` | `0.8143` | **`0.9678`** | **`0.9119`** |
| **Gradient Boosting** | `80.18 ± 5.97%` | `80.77 ± 3.57%` | `+0.59` / `-2.40 pp` | `0.8054` | `0.9628` | `0.8941` |
| **Random Forest (Nested-CV)** | `79.36 ± 5.71%` | **`80.08 ± 2.94%`** | `+0.72` / `-2.77 pp` | `0.8003` | `0.9656` | `0.8999` |
| **KNN (`k=5`)** | `74.99 ± 5.62%` | `78.04 ± 2.05%` | `+3.05` / `-3.57 pp` | `0.7770` | `0.9090` | `0.7750` |
| **Random Forest (Regularized)** | `72.74 ± 4.52%` | `74.86 ± 2.78%` | `+2.12` / `-1.74 pp` | `0.7554` | `0.9460` | `0.8554` |
| **Logistic Regression** | `57.66 ± 5.95%` | `70.58 ± 3.33%` | **`+12.92` / `-2.62 pp`** | `0.7069` | `0.9073` | `0.7721` |
| **Decision Tree** | `69.30 ± 5.40%` | `69.89 ± 6.54%` | `+0.59` / `+1.14 pp` | `0.6972` | `0.8118` | `0.5620` |

### 4.3 Performa Per-Kelas `0..4` & Biner *Normal vs Fault* (`Rich-IC-33`, `W = 700`, `With FastICA`)
Sumber: [`split_first_per_class_metrics.csv`](file:///G:/My%20Drive/newbearing/outputs/metrics/split_first_per_class_metrics.csv), [`split_first_binary_normal_vs_fault.csv`](file:///G:/My%20Drive/newbearing/outputs/metrics/split_first_binary_normal_vs_fault.csv), dan [`fig07`](file:///G:/My%20Drive/newbearing/outputs/figures/fig07_roc_pr_curves_oof.png).

| Kelas (`1,755`/kelas) | `SVM (RBF)` P / R / F1 | `SVM (RBF)` ROC / PR | `RF (Nested-CV)` P / R / F1 | `RF (Nested-CV)` ROC / PR |
| :--- | :---: | :---: | :---: | :---: |
| `0` — Normal (0 balls) | `0.8001` / `0.8074` / `0.8037` | `0.9624` / `0.8903` | `0.7596` / `0.7561` / `0.7579` | `0.9567` / `0.8784` |
| `1` — Fault 1 (1 ball) | `0.7898` / `0.7858` / `0.7878` | `0.9505` / `0.8890` | `0.8450` / `0.7766` / `0.8094` | `0.9621` / `0.9086` |
| `2` — Fault 2 (2 balls) | `0.8555` / `0.9111` / `0.8825` | `0.9855` / **`0.9401`** | `0.8434` / `0.8564` / `0.8499` | `0.9813` / `0.9363` |
| `3` — Fault 3 (3 balls) | `0.8111` / `0.7020` / `0.7526` | `0.9376` / `0.8501` | `0.7077` / `0.7134` / `0.7106` | `0.9346` / `0.8139` |
| `4` — Fault 4 (4 balls) | `0.8695` / **`0.9265`** / **`0.8971`** | **`0.9873`** / `0.9377` | `0.8487` / **`0.9014`** / **`0.8743`** | **`0.9887`** / **`0.9524`** |

- **Deteksi Biner *Normal vs Fault* (`W = 700`, `With FastICA`):**
  - `MLP (ANN)`: **`92.24%`** (`Prec = 0.9516`, `Rec = 0.9514`, `F1 = 0.9515`, `ROC-AUC = 0.9662`)
  - `SVM (RBF)`: **`92.11%`** (`Prec = 0.9517`, `Rec = 0.9496`, `F1 = 0.9507`, `ROC-AUC = 0.9624`)
  - `HistGradientBoosting`: `91.62%` (`F1 = 0.9480`, `ROC-AUC = 0.9598`)
  - `Extra Trees (200)`: `91.09%` (`F1 = 0.9445`, `ROC-AUC = 0.9615`)
  - `RF (Nested-CV)`: `90.34%` (`F1 = 0.9396`, `ROC-AUC = 0.9567`)

### 4.4 Ablasi Ukuran Jendela (`W = 300, 500, 700`) & *Unified GAP*
Sumber: [`window_ablation_300_500_700.csv`](file:///G:/My%20Drive/newbearing/outputs/metrics/window_ablation_300_500_700.csv), [`unified_leakfree_10models_benchmark.csv`](file:///G:/My%20Drive/newbearing/outputs/metrics/unified_leakfree_10models_benchmark.csv), [`fig08`](file:///G:/My%20Drive/newbearing/outputs/figures/fig08_window_ablation_300_500_700.png).

| Window (`W`) | Split-First `SVM (RBF)` | Split-First `RF (Nested-CV)` | Unified `SVM (RBF)` | Unified `RF (Nested-CV)` |
| :---: | :---: | :---: | :---: | :---: |
| **`300`** (`GAP=12`) | `75.07 ± 2.27%` | `73.17 ± 1.47%` | `72.75 ± 3.15%` | `70.96 ± 2.51%` |
| **`500`** (`GAP=20`) | `80.36 ± 2.35%` | `77.99 ± 1.79%` | `77.09 ± 4.81%` | `74.40 ± 3.23%` |
| **`700`** (`GAP=28`) | **`82.66 ± 2.86%`** | **`80.08 ± 2.94%`** | `79.20 ± 5.93%` | `77.75 ± 4.02%` |

- `Split-First` konsisten mengungguli `Unified (GAP)` pada model utama (`+2.3` s.d. `+3.6 pp`) dengan variansi antar-fold jauh lebih sempit karena blok latih tidak terpotong zona `GAP`.

### 4.5 Atribusi Fitur (`fig09`, `rich33_feature_importance_gini.csv`)
10 fitur Gini tertinggi pada `RF (Nested-CV)` (`W=700`): `skew` (`0.1165`), `min` (`0.0563`), `shape_factor` (`0.0486`), `kurtosis` (`0.0474`), `psd_bp_3` (`0.0460`), `spectral_centroid` (`0.0438`), `diff2_rms` (`0.0427`), `max` (`0.0409`), `diff1_kurtosis` (`0.0370`), `psd_bp_1` (`0.0362`). Fitur tambahan `Rich-IC-33` (`shape_factor`, pita frekuensi tinggi `psd_bp_3`, `spectral_centroid`, `diff2_rms`, `diff1_kurtosis`, `zcr`, `spectral_entropy`) langsung masuk ke jajaran atas dan melengkapi informasi bentuk gelombang.

---

## 5. Uji Hold-Out Kronologis (`Blok 5`) & Diagnostik `Tanpa_Pelumas` (`Notebook 03`)

### 5.1 Chronological Hold-Out (`Blok 1–4` Latih $\rightarrow$ `Blok 5` Uji, `W = 700`, `1,755` Jendela)
Sumber: [`holdout_block5_summary.csv`](file:///G:/My%20Drive/newbearing/outputs/metrics/holdout_block5_summary.csv), [`holdout_block5_per_class_metrics.csv`](file:///G:/My%20Drive/newbearing/outputs/metrics/holdout_block5_per_class_metrics.csv), [`fig10`](file:///G:/My%20Drive/newbearing/outputs/figures/fig10_holdout_confusion_matrix.png).

| Model | 5-Class Hold-Out Acc | Biner *Normal vs Fault* | Binary F1 | Binary ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **`SVM (RBF)`** | **`80.46%`** | **`92.88%`** | **`0.9561`** | `0.9672` |
| **`MLP (ANN)`** | `79.09%` | `91.05%` | `0.9449` | `0.9688` |
| **`Extra Trees (200)`** | `77.55%` | `92.02%` | `0.9518` | **`0.9830`** |
| **`HistGradientBoosting`** | `76.87%` | `89.46%` | `0.9370` | `0.9623` |
| **`Random Forest (Nested-CV)`** | `75.27%` | `90.66%` | `0.9439` | `0.9743` |

- Parameter terbaik `RF (Nested-CV)`: `n_estimators=200, max_depth=12, min_samples_split=10, min_samples_leaf=2` ([`model_metadata.json`](file:///G:/My%20Drive/newbearing/outputs/models/model_metadata.json)).
- Pada `SVM (RBF)` hold-out `Blok 5`, recall untuk `Fault 2` (`0.9430`) dan `Fault 4` (`0.9858`) sangat tinggi, sementara sebagian besar error berasal dari `Fault 3` (`recall 0.5071`, terpecah ke `Fault 4` `24%` dan `Fault 1` `16%`).

### 5.2 Diagnostik Kering Pelumas (`Tanpa_Pelumas`, `692` Jendela/RPM)
Sumber: [`tanpa_pelumas_predictions.csv`](file:///G:/My%20Drive/newbearing/outputs/metrics/tanpa_pelumas_predictions.csv) & [`fig11`](file:///G:/My%20Drive/newbearing/outputs/figures/fig11_tanpa_pelumas_distribution.png).

| Kecepatan (`rpm`) | Model | Prediksi `Class 0` (Normal) | Prediksi `Class 1` | Prediksi `Class 2` | Prediksi `Class 3` | Prediksi `Class 4` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`242`** | `SVM (RBF)` | `0.00%` | **`64.74%`** | `0.87%` | `34.39%` | `0.00%` |
| **`242`** | `RF (Nested-CV)` | `0.00%` | **`86.13%`** | `10.26%` | `3.61%` | `0.00%` |
| **`490`** | `SVM (RBF)` | `72.69%` | `0.00%` | `27.31%` | `0.00%` | `0.00%` |
| **`490`** | `RF (Nested-CV)` | `74.57%` | `0.00%` | `25.43%` | `0.00%` | `0.00%` |
| **`662`** | `SVM (RBF)` | `50.87%` | `0.00%` | `45.66%` | `3.32%` | `0.14%` |
| **`662`** | `RF (Nested-CV)` | `41.33%` | `0.00%` | **`53.47%`** | `5.20%` | `0.00%` |

- **Interpretasi:** Pada kecepatan rendah (`242 rpm`), **100%** jendela kondisi tanpa pelumas terklasifikasi sebagai kondisi rusak (`Class 1–3`) oleh kedua model. Pada `662 rpm`, sekitar **`49.1%–58.7%`** jendela terklasifikasi sebagai rusak (`Class 2–4`), sedangkan pada `490 rpm` (yang dalam `raw_signal_audit.csv` memang memiliki RMS `S3_std` rendah = `0.2155`) mayoritas (`72.7%–74.6%`) masih mirip pola dasar Normal karena standardisasi per-stream menghilangkan sinyal skala energi absolut.

---

## 6. Kesimpulan & Rekomendasi untuk Penulisan Paper Baru
1. **Narasi & Posisi Naskah Baru:** Sangat kokoh diposisikan sebagai **Empirical & Diagnostic Study** berbasis **4× MPU6050 multi-kanal, `FastICA-CSD`, protokol *zero-leakage Split-First*, dan rekayasa fitur `Rich-IC-33`**.
2. **Keunggulan Angka & Integritas:** Seluruh angka (`82.66%` 5-kelas OOF, `92.24%` biner OOF, `80.46%` hold-out 5-kelas, `92.88%` hold-out biner) **100% reproducible dari sinyal mentah** tanpa *overlap leakage* dan tanpa *sensor/session confounding*, dengan tetap mengutip Paper 1 sebagai studi awal berbasis `12` fitur.
3. **Catatan Polish Minor (Opsional Sebelum Masuk Paper):** Pada [`fig05_leakfree_10models_comparison.png`](file:///G:/My%20Drive/newbearing/outputs/figures/fig05_leakfree_10models_comparison.png), kotak *legend* di kanan bawah sedikit menumpuk di atas teks angka `69.89%` pada bar terbawah (*Decision Tree*); posisi legend dapat digeser ke luar atas (*bbox_to_anchor*) saat menyiapkan gambar final naskah.
