# FastICA-CSD Signal Separation and Enriched Time-Spectral Features for Multi-Channel Bearing Fault Diagnosis (`v2.0.0`)

End-to-end reproducible code, raw four-channel MPU6050 vibration datasets, extracted feature tables, benchmark metrics, and trained hold-out models supporting the manuscript:

> **FastICA-CSD Signal Separation and Enriched Time-Spectral Features for Multi-Channel Bearing Fault Diagnosis: An Empirical Study**  
> Indra Agustian, Ahmad Riznandi Suhari, Dedi Suryadi, Ruvita Faurina, and Novalio Daratha  
> *(Submitted to Journal of Automation and Intelligence, KeAi / Elsevier)*

> **Version Note:** Release **`v2.0.0`** supersedes `v1.0` with a fully reproducible raw-to-classification pipeline (**Split-First 5-fold blocked CV**, uniform Welch PSD `nperseg = min(100, W)`, single-component **Rich-IC-33** features, 10-classifier benchmark, chronological hold-out Block 5, and dry-lubrication diagnostics). The historical `v1.0` archive remains preserved under Git tag `v1.0`.

---

## 1. Repository Structure

```text
bearing-fastica-csd-rf/
├── README.md                          # Reproducibility guide and result mapping
├── CITATION.cff                       # Citation metadata (5 authors + ORCIDs)
├── .zenodo.json                       # Zenodo archival metadata
├── LICENSE                            # MIT (code) + CC BY 4.0 (data & docs)
├── requirements.txt                   # Python dependencies
├── src/
│   ├── __init__.py
│   └── bearing_pipeline.py            # Shared FastICA-CSD, Welch PSD, Rich-IC-33 & CV module
├── notebooks/
│   ├── 01_Raw_Inspection_FastICA_FeatureExtraction.ipynb
│   ├── 02_LeakFree_5Fold_Benchmark_And_Ablation.ipynb
│   └── 03_Train_Final_Model_And_Unseen_Diagnostics.ipynb
├── experiments/
│   ├── 01_explore_rich33_vs_ratio36.py            # Confounding check (Ratio-36 rejected)
│   ├── 01_explore_rich33_vs_ratio36_results.log
│   ├── 02_check_rich33_fastica_ablation.py
│   ├── 02_check_rich33_fastica_ablation_results.log
│   └── run_all_notebooks_local.py
├── data/
│   ├── raw/                           # 15 raw 4-channel MPU6050 CSVs (18,000 rows each, 0 NaN)
│   └── processed/                     # Extracted Baseline-12 & Rich-IC-33 CSVs (W=300, 500, 700)
├── outputs/
│   ├── metrics/                       # Verified CSV outputs for all manuscript tables
│   ├── figures/                       # 300 DPI notebook output figures
│   └── models/                        # Saved Block-5 hold-out .joblib binaries + metadata JSON
└── docs/                              # Detailed technical notes (bilingual ID/EN)
    ├── EXPERIMENTAL-SETUP.md
    ├── TECHNICAL-REPORT.md
    └── SOTA-AND-RESEARCH-GAP.md
```

---

## 2. Dataset Summary (`data/raw/`)

- **Hardware:** 4× MPU6050 triaxial MEMS accelerometers (±2g default range), TCA9548A I2C multiplexer (`0x70`, channels `0, 2, 4, 7`), Arduino Mega 2560 sequential polling (`>1 ms` gate), USB Type-B streaming at `115,200 bps`.
- **Speeds:** `posisi_1` = `242 rpm`, `posisi_2` = `490 rpm`, `posisi_3` = `662 rpm`.
- **Recordings:** 15 CSV files × `18,000` rows (`0` missing values):
  - `Bearing_1_Bola_Lepas_posisi_{1,2,3}.csv`: Sensor 1 = Class `0` (Normal, 0/7 balls removed), Sensor 3 = Class `1` (1/7 = 14.3% ball loss)
  - `Bearing_2_Bola_Lepas_posisi_{1,2,3}.csv`: Sensor 3 = Class `2` (2/7 = 28.6%)
  - `Bearing_3_Bola_Lepas_posisi_{1,2,3}.csv`: Sensor 3 = Class `3` (3/7 = 42.9%)
  - `Bearing_4_Bola_Lepas_posisi_{1,2,3}.csv`: Sensor 3 = Class `4` (4/7 = 57.1%)
  - `Tanpa_Pelumas_posisi_{1,2,3}.csv`: Sensor 3 = Out-of-distribution dry-lubrication test (not used in training/CV)

---

## 3. Quickstart & Reproduction

```bash
pip install -r requirements.txt
```

Execute the three notebooks sequentially (locally via Jupyter or in Google Colab), or run them end-to-end via:

```bash
python experiments/run_all_notebooks_local.py
```

Key verified outputs (`Rich-IC-33`, Split-First 5-fold blocked CV, uniform `nperseg = min(100, W)`):
- **`W = 500` (`Baseline-12` → `Rich-IC-33`, With FastICA-CSD):** `+10.98` to `+18.40 pp` across all 10 classifiers (`outputs/metrics/split_first_baseline12_vs_rich33.csv`).
- **`W = 700` (8,775 OOF windows, With FastICA-CSD):**
  - `SVM (RBF)`: **`82.66% ± 2.86%`** (`Macro F1 = 0.8248`, `ROC-AUC = 0.9656`, `PR-AUC = 0.9049`)
  - `MLP (ANN)`: **`82.45% ± 3.59%`** (binary Normal vs Fault **`92.24%`**)
  - `HistGradientBoosting`: **`81.98% ± 4.01%`**
  - `Extra Trees (200)`: **`81.48% ± 2.85%`** (`ROC-AUC = 0.9678`, `PR-AUC = 0.9119`)
  - `Random Forest (Nested-CV)`: **`80.08% ± 2.94%`**
- **Chronological Hold-Out Block 5 (`W = 700`, 1,755 unseen windows):** `SVM (RBF)` **`80.46%`** 5-class / **`92.88%`** binary (`outputs/metrics/holdout_block5_summary.csv`).
- **Confounding Control (`Ratio-36`):** Cross-sensor RMS ratio features reaching `96.94%` (`HistGB`) are documented in `experiments/01_explore_rich33_vs_ratio36_results.log` and intentionally excluded from all main models to prevent sensor-position and session confounding.

---

## 4. Key Result Mapping

| Output File | Manuscript Table / Figure |
| :--- | :--- |
| `outputs/metrics/raw_signal_audit.csv` | Table 5 (raw RMS audit) |
| `outputs/metrics/split_first_baseline12_vs_rich33.csv` | Table 6 (`Baseline-12` vs `Rich-IC-33`) |
| `experiments/01_explore_rich33_vs_ratio36_results.log` | Table 7 (`Ratio-36` rejection) |
| `outputs/metrics/split_first_fastica_ablation_and_10models.csv` | Table 8 & Fig. 8–9 |
| `outputs/metrics/split_first_per_class_metrics.csv` | Table 9 & Fig. 10 |
| `outputs/metrics/split_first_binary_normal_vs_fault.csv` | Table 10 |
| `outputs/metrics/window_ablation_300_500_700.csv` | Table 11 & Fig. 11 |
| `outputs/metrics/unified_leakfree_10models_benchmark.csv` | Section 3.5 Unified GAP results |
| `outputs/metrics/rich33_feature_importance_gini.csv` | Fig. 12 |
| `outputs/metrics/holdout_block5_summary.csv` & `holdout_block5_per_class_metrics.csv` | Table 12 & Fig. 13 |
| `outputs/metrics/tanpa_pelumas_predictions.csv` | Table 13 & Fig. 14 |

---

## 5. License & Funding

- **Code & Scripts:** MIT License
- **Datasets & Documentation:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Funding:** Supported by Universitas Bengkulu and LPPM Universitas Bengkulu under the Fundamental Research Scheme (Penelitian Fundamental Universitas Bengkulu) 2022.
- **Archival DOI:** Concept DOI `https://doi.org/10.5281/zenodo.25650457` (always resolves to the latest release).
