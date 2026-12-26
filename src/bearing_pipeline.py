"""Shared utilities for raw bearing signal processing, FastICA-CSD alignment,
Rich-IC-33 time-impact/spectral feature extraction, leak-free cross-validation,
and multi-classifier benchmark evaluation.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import kurtosis, skew
from sklearn.decomposition import FastICA
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

COLS: List[str] = ["Sensor 1", "Sensor 2", "Sensor 3", "Sensor 4"]

FEAT_COLS_12: List[str] = [
    "mean",
    "std",
    "max",
    "min",
    "kurtosis",
    "skew",
    "psd_mean",
    "psd_std",
    "psd_kurtosis",
    "psd_skew",
    "psd_max",
    "psd_min",
]

FEAT_COLS_33: List[str] = FEAT_COLS_12 + [
    "rms",
    "ptp",
    "iqr",
    "abs_mean",
    "crest_factor",
    "impulse_factor",
    "shape_factor",
    "zcr",
    "diff1_rms",
    "diff1_kurtosis",
    "diff2_rms",
    "psd_bp_0",
    "psd_bp_1",
    "psd_bp_2",
    "psd_bp_3",
    "spectral_centroid",
    "spectral_spread",
    "spectral_entropy",
    "spectral_flatness",
    "psd_peak_ratio",
    "psd_peak_loc",
]

FEAT_COLS: List[str] = FEAT_COLS_33

CLASS_SPECS: Dict[int, Tuple[str, int]] = {
    0: ("Bearing_1_Bola_Lepas", 0),  # Sensor 1 = Normal bearing (0 balls removed)
    1: ("Bearing_1_Bola_Lepas", 2),  # Sensor 3 = 1 ball removed (14.3%)
    2: ("Bearing_2_Bola_Lepas", 2),  # Sensor 3 = 2 balls removed (28.6%)
    3: ("Bearing_3_Bola_Lepas", 2),  # Sensor 3 = 3 balls removed (42.9%)
    4: ("Bearing_4_Bola_Lepas", 2),  # Sensor 3 = 4 balls removed (57.1%)
}

CLASS_NAMES: Dict[int, str] = {
    0: "Normal (0 balls)",
    1: "Fault 1 (1 ball)",
    2: "Fault 2 (2 balls)",
    3: "Fault 3 (3 balls)",
    4: "Fault 4 (4 balls)",
}

SPEED_RPM: Dict[int, int] = {1: 242, 2: 490, 3: 662}


def get_feature_cols(feature_set: str = "rich33") -> List[str]:
    """Return ordered feature column names for 'baseline12' or 'rich33'."""
    if feature_set == "baseline12":
        return list(FEAT_COLS_12)
    if feature_set == "rich33":
        return list(FEAT_COLS_33)
    raise ValueError(f"Unsupported feature_set={feature_set!r}; expected 'baseline12' or 'rich33'.")


def resolve_base_dir(
    candidates: Optional[List[str]] = None,
) -> str:
    """Resolve the project root across Google Colab and local Windows/Linux."""
    default_candidates = [
        "/content/drive/MyDrive/newbearing",
        "/content/drive/My Drive/newbearing",
        r"G:\My Drive\newbearing",
        os.getcwd(),
        os.path.dirname(os.getcwd()),
    ]
    for path in (candidates or []) + default_candidates:
        if path and os.path.isdir(os.path.join(path, "data", "raw")):
            return os.path.abspath(path)
    raise FileNotFoundError(
        "Could not locate folder containing 'data/raw'. "
        "Please mount Google Drive or verify BASE_DIR."
    )


def ensure_output_dirs(base_dir: str) -> Dict[str, str]:
    """Create standard processed/outputs directories if missing."""
    paths = {
        "raw": os.path.join(base_dir, "data", "raw"),
        "processed": os.path.join(base_dir, "data", "processed"),
        "reference": os.path.join(base_dir, "data", "reference"),
        "figures": os.path.join(base_dir, "outputs", "figures"),
        "metrics": os.path.join(base_dir, "outputs", "metrics"),
        "models": os.path.join(base_dir, "outputs", "models"),
        "experiments": os.path.join(base_dir, "experiments"),
        "docs": os.path.join(base_dir, "docs"),
    }
    for p in paths.values():
        os.makedirs(p, exist_ok=True)
    return paths


def load_raw_streams(
    raw_dir: str, max_rows: int = 18000
) -> Tuple[Dict[Tuple[int, int], np.ndarray], Dict[int, np.ndarray]]:
    """Load the 12 labeled class-speed CSVs and 3 Tanpa_Pelumas diagnostic CSVs."""
    labeled: Dict[Tuple[int, int], np.ndarray] = {}
    for cls, (prefix, _) in CLASS_SPECS.items():
        for pos in (1, 2, 3):
            fpath = os.path.join(raw_dir, f"{prefix}_posisi_{pos}.csv")
            df = pd.read_csv(fpath, usecols=COLS)
            labeled[(cls, pos)] = df.values[:max_rows].astype(np.float64)

    dry_lube: Dict[int, np.ndarray] = {}
    for pos in (1, 2, 3):
        fpath = os.path.join(raw_dir, f"Tanpa_Pelumas_posisi_{pos}.csv")
        if os.path.exists(fpath):
            df = pd.read_csv(fpath, usecols=COLS)
            dry_lube[pos] = df.values[:max_rows].astype(np.float64)
    return labeled, dry_lube


def compute_csd_coherence_matrix(
    X: np.ndarray, S: np.ndarray, fs: float = 100.0, nperseg: int = 50
) -> np.ndarray:
    """Compute mean magnitude-squared coherence matrix (sensor x component)."""
    n_sensors = X.shape[1]
    n_comp = S.shape[1]
    coh_mat = np.zeros((n_sensors, n_comp), dtype=np.float64)
    for r in range(n_sensors):
        for c in range(n_comp):
            _, coh = signal.coherence(X[:, r], S[:, c], fs=fs, nperseg=nperseg)
            coh_mat[r, c] = float(np.mean(coh))
    return coh_mat


def align_ica_via_csd(
    X: np.ndarray, S: np.ndarray, target_col_idx: int, fs: float = 100.0, nperseg: int = 50
) -> Tuple[int, np.ndarray]:
    """Select the independent component with highest mean coherence to target_col_idx."""
    coh_mat = compute_csd_coherence_matrix(X, S, fs=fs, nperseg=nperseg)
    best_ic = int(np.argmax(coh_mat[target_col_idx]))
    return best_ic, coh_mat


def extract_features_1d(
    sig_1d: np.ndarray,
    window: int = 500,
    step: int = 25,
    nperseg: int = 100,
    inclusive_end: bool = False,
    feature_set: str = "rich33",
) -> np.ndarray:
    """Extract 12 baseline or 33 Rich-IC time-impact and Welch-PSD features uniformly."""
    if feature_set not in ("baseline12", "rich33"):
        raise ValueError(f"Unsupported feature_set={feature_set!r}")

    n = len(sig_1d)
    limit = (n - window + 1) if inclusive_end else (n - window)
    nperseg_eff = min(nperseg, window)
    eps = 1e-12
    feats: List[List[float]] = []

    for i in range(0, limit, step):
        seg = sig_1d[i : i + window]
        _, psd = signal.welch(seg, nperseg=nperseg_eff, average="median")

        mean_v = float(np.mean(seg))
        std_v = float(np.std(seg, ddof=1))
        max_abs = float(np.abs(np.max(seg)))
        min_abs = float(np.abs(np.min(seg)))
        kurt_v = float(kurtosis(seg, fisher=True, bias=False))
        skew_v = float(skew(seg, bias=False))

        psd_mean_v = float(np.mean(psd))
        psd_std_v = float(np.std(psd))
        psd_kurt_v = float(kurtosis(psd))
        psd_skew_v = float(skew(psd))
        psd_max_v = float(np.sqrt(np.max(psd)))
        psd_min_v = float(np.sqrt(np.min(psd)))

        row = [
            mean_v,
            std_v,
            max_abs,
            min_abs,
            kurt_v,
            skew_v,
            psd_mean_v,
            psd_std_v,
            psd_kurt_v,
            psd_skew_v,
            psd_max_v,
            psd_min_v,
        ]

        if feature_set == "rich33":
            rms = float(np.sqrt(np.mean(seg ** 2)))
            ptp = float(np.max(seg) - np.min(seg))
            q75, q25 = np.percentile(seg, [75, 25])
            iqr = float(q75 - q25)
            abs_seg = np.abs(seg)
            abs_mean = float(np.mean(abs_seg))
            peak_abs = float(np.max(abs_seg))
            crest = peak_abs / (rms + eps)
            impulse = peak_abs / (abs_mean + eps)
            shape = rms / (abs_mean + eps)
            seg_c = seg - mean_v
            zcr = float(np.mean(seg_c[:-1] * seg_c[1:] < 0))
            d1 = np.diff(seg)
            d1_rms = float(np.sqrt(np.mean(d1 ** 2)))
            d1_kurt = float(kurtosis(d1, fisher=True, bias=False))
            d2 = np.diff(seg, n=2)
            d2_rms = float(np.sqrt(np.mean(d2 ** 2)))

            psd_sum = float(np.sum(psd)) + eps
            p_norm = np.maximum(psd, eps) / psd_sum
            n_bins = len(psd)
            b_edges = np.linspace(0, n_bins, 5, dtype=int)
            bp = [float(np.sum(p_norm[b_edges[k] : b_edges[k + 1]])) for k in range(4)]

            freqs_idx = np.linspace(0.0, 1.0, n_bins)
            centroid = float(np.sum(freqs_idx * p_norm))
            spread = float(np.sqrt(np.sum(((freqs_idx - centroid) ** 2) * p_norm)))
            spec_entropy = float(-np.sum(p_norm * np.log2(p_norm + eps)) / np.log2(n_bins))
            geom_mean = float(np.exp(np.mean(np.log(np.maximum(psd, eps)))))
            spec_flatness = geom_mean / (psd_mean_v + eps)
            psd_peak_ratio = float(np.max(psd)) / (psd_mean_v + eps)
            psd_peak_loc = float(np.argmax(psd) / max(1, n_bins - 1))

            row.extend([
                rms,
                ptp,
                iqr,
                abs_mean,
                crest,
                impulse,
                shape,
                zcr,
                d1_rms,
                d1_kurt,
                d2_rms,
                bp[0],
                bp[1],
                bp[2],
                bp[3],
                centroid,
                spread,
                spec_entropy,
                spec_flatness,
                psd_peak_ratio,
                psd_peak_loc,
            ])

        feats.append(row)
    return np.asarray(feats, dtype=np.float64)


def process_unified_dataset(
    raw_data: Dict[Tuple[int, int], np.ndarray],
    window: int = 500,
    step: int = 25,
    nperseg: int = 100,
    random_state: int = 123,
    feature_set: str = "rich33",
    ica_max_iter: int = 2000,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run FastICA -> CSD -> StandardScaler -> uniform Welch feature extraction per stream."""
    feat_cols = get_feature_cols(feature_set)
    rows: List[List[float]] = []
    meta_rows: List[dict] = []

    for cls, (prefix, target_idx) in CLASS_SPECS.items():
        for pos in (1, 2, 3):
            X = raw_data[(cls, pos)]
            ica = FastICA(n_components=4, random_state=random_state, max_iter=ica_max_iter)
            S = ica.fit_transform(X)
            best_ic, coh_mat = align_ica_via_csd(X, S, target_idx)
            sig_norm = StandardScaler().fit_transform(S[:, best_ic : best_ic + 1]).ravel()
            feats = extract_features_1d(
                sig_norm,
                window=window,
                step=step,
                nperseg=nperseg,
                inclusive_end=False,
                feature_set=feature_set,
            )
            for row in feats:
                rows.append(list(row) + [cls, pos])
            meta_rows.append({
                "class": cls,
                "class_name": CLASS_NAMES[cls],
                "pos": pos,
                "rpm": SPEED_RPM[pos],
                "source_file": f"{prefix}_posisi_{pos}.csv",
                "target_sensor": COLS[target_idx],
                "selected_ic": best_ic,
                "max_coherence": round(float(coh_mat[target_idx, best_ic]), 4),
                "n_windows": len(feats),
            })

    df_feat = pd.DataFrame(rows, columns=feat_cols + ["label", "pos"])
    df_feat["label"] = df_feat["label"].astype(int)
    df_feat["pos"] = df_feat["pos"].astype(int)
    return df_feat, pd.DataFrame(meta_rows)


def build_unified_fold_masks(
    n_rows: int, n_per_pos: int, window: int, step: int, test_fold: int, n_folds: int = 5
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (train_idx, test_idx, group_ids) with GAP = ceil(window / step) exclusion."""
    gap = int(np.ceil(window / step))
    block_len = n_per_pos // n_folds
    fold_ids = np.zeros(n_rows, dtype=int)
    group_ids = np.zeros(n_rows, dtype=int)

    cursor = 0
    for cls in range(5):
        for pos in (1, 2, 3):
            for j in range(n_per_pos):
                b = min(j // block_len, n_folds - 1)
                fold_ids[cursor + j] = b
                group_ids[cursor + j] = cls * 15 + (pos - 1) * 5 + b
            cursor += n_per_pos

    test_mask = fold_ids == test_fold
    train_mask = np.zeros(n_rows, dtype=bool)
    cursor = 0
    t_start = test_fold * block_len
    t_end = (test_fold + 1) * block_len - 1
    for _cls in range(5):
        for _pos in (1, 2, 3):
            for j in range(n_per_pos):
                r_idx = cursor + j
                if fold_ids[r_idx] != test_fold:
                    if j < t_start - gap or j > t_end + gap:
                        train_mask[r_idx] = True
            cursor += n_per_pos

    return np.where(train_mask)[0], np.where(test_mask)[0], group_ids


def build_split_first_signals(
    raw_data: Dict[Tuple[int, int], np.ndarray],
    test_fold: int,
    use_fastica: bool = True,
    n_folds: int = 5,
    random_state: int = 123,
    ica_max_iter: int = 2000,
) -> List[Tuple[int, int, List[Tuple[int, np.ndarray]], np.ndarray]]:
    """Split each 18,000-row stream into 5 blocks FIRST, then fit FastICA/CSD/Scaler ONLY on train."""
    stream_blocks: List[Tuple[int, int, List[Tuple[int, np.ndarray]], np.ndarray]] = []
    block_size = 18000 // n_folds

    for cls, (_, target_idx) in CLASS_SPECS.items():
        for pos in (1, 2, 3):
            arr = raw_data[(cls, pos)]
            blocks = [arr[b * block_size : (b + 1) * block_size] for b in range(n_folds)]
            train_blocks = [blocks[b] for b in range(n_folds) if b != test_fold]
            test_block = blocks[test_fold]

            x_tr_raw = np.vstack(train_blocks)
            if use_fastica:
                ica = FastICA(n_components=4, random_state=random_state, max_iter=ica_max_iter)
                s_tr = ica.fit_transform(x_tr_raw)
                best_ic, _ = align_ica_via_csd(x_tr_raw, s_tr, target_idx)
                tr_sig_all = s_tr[:, best_ic : best_ic + 1]
                te_sig_all = ica.transform(test_block)[:, best_ic : best_ic + 1]
            else:
                tr_sig_all = x_tr_raw[:, target_idx : target_idx + 1]
                te_sig_all = test_block[:, target_idx : target_idx + 1]

            scaler = StandardScaler()
            tr_sig_norm = scaler.fit_transform(tr_sig_all).ravel()
            te_sig_norm = scaler.transform(te_sig_all).ravel()

            tr_segs: List[Tuple[int, np.ndarray]] = []
            tr_b_idx = 0
            for b in range(n_folds):
                if b == test_fold:
                    continue
                seg_b = tr_sig_norm[tr_b_idx * block_size : (tr_b_idx + 1) * block_size]
                tr_segs.append((b, seg_b))
                tr_b_idx += 1

            stream_blocks.append((cls, pos, tr_segs, te_sig_norm))

    return stream_blocks


def extract_split_first_fold_from_signals(
    stream_blocks: List[Tuple[int, int, List[Tuple[int, np.ndarray]], np.ndarray]],
    window: int = 500,
    step: int = 25,
    nperseg: int = 100,
    feature_set: str = "rich33",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Window and extract features from pre-fitted Split-First normalized block signals."""
    x_tr_list, y_tr_list, g_tr_list = [], [], []
    x_te_list, y_te_list = [], []

    for cls, pos, tr_segs, te_sig_norm in stream_blocks:
        for b, seg_b in tr_segs:
            fb = extract_features_1d(
                seg_b,
                window=window,
                step=step,
                nperseg=nperseg,
                inclusive_end=True,
                feature_set=feature_set,
            )
            x_tr_list.append(fb)
            y_tr_list.append(np.full(len(fb), cls, dtype=int))
            g_tr_list.append(np.full(len(fb), cls * 15 + (pos - 1) * 5 + b, dtype=int))

        fte = extract_features_1d(
            te_sig_norm,
            window=window,
            step=step,
            nperseg=nperseg,
            inclusive_end=True,
            feature_set=feature_set,
        )
        x_te_list.append(fte)
        y_te_list.append(np.full(len(fte), cls, dtype=int))

    return (
        np.vstack(x_tr_list),
        np.concatenate(y_tr_list),
        np.concatenate(g_tr_list),
        np.vstack(x_te_list),
        np.concatenate(y_te_list),
    )


def build_split_first_fold(
    raw_data: Dict[Tuple[int, int], np.ndarray],
    test_fold: int,
    use_fastica: bool = True,
    window: int = 500,
    step: int = 25,
    nperseg: int = 100,
    n_folds: int = 5,
    random_state: int = 123,
    feature_set: str = "rich33",
    ica_max_iter: int = 2000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split each 18,000-row stream into 5 blocks FIRST, then fit FastICA/CSD/Scaler ONLY on train."""
    stream_blocks = build_split_first_signals(
        raw_data=raw_data,
        test_fold=test_fold,
        use_fastica=use_fastica,
        n_folds=n_folds,
        random_state=random_state,
        ica_max_iter=ica_max_iter,
    )
    return extract_split_first_fold_from_signals(
        stream_blocks=stream_blocks,
        window=window,
        step=step,
        nperseg=nperseg,
        feature_set=feature_set,
    )


def tune_rf_nested(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    random_state: int = 123,
    n_jobs: int = -1,
) -> GridSearchCV:
    """Hyperparameter search strictly inside training blocks via 4-fold GroupKFold."""
    # Use n_jobs=1 inside RandomForestClassifier to avoid thread oversubscription inside GridSearchCV.
    grid = GridSearchCV(
        RandomForestClassifier(n_jobs=1, random_state=random_state),
        param_grid={
            "n_estimators": [200],
            "max_depth": [5, 8, 12],
            "min_samples_split": [10, 30],
            "min_samples_leaf": [2, 5],
        },
        cv=GroupKFold(n_splits=4),
        scoring="accuracy",
        n_jobs=n_jobs,
    )
    grid.fit(X_tr, y_tr, groups=g_tr)
    return grid


def get_comparator_models(random_state: int = 123) -> Dict[str, object]:
    """Return regularized RF and 8 comparator pipelines (9 models + Nested-CV RF = 10 total)."""
    return {
        "Random Forest (Regularized)": RandomForestClassifier(
            n_jobs=-1,
            random_state=random_state,
            max_depth=5,
            min_samples_leaf=5,
            min_samples_split=100,
            n_estimators=100,
        ),
        "Extra Trees (200)": ExtraTreesClassifier(
            n_jobs=-1,
            random_state=random_state,
            n_estimators=200,
            max_depth=16,
            min_samples_leaf=2,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=6,
            learning_rate=0.08,
            random_state=random_state,
        ),
        "SVM (RBF)": make_pipeline(
            StandardScaler(), SVC(kernel="rbf", C=1.0, probability=True, random_state=random_state)
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=random_state)
        ),
        "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "MLP (ANN)": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(128, 64),
                max_iter=1000,
                early_stopping=True,
                random_state=random_state,
            ),
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=random_state),
    }


def compute_per_class_table(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    classes: Tuple[int, ...] = (0, 1, 2, 3, 4),
) -> pd.DataFrame:
    """Compute Table II/III-style per-class Precision, Recall, F1, ROC Area, and PR Area."""
    y_bin = label_binarize(y_true, classes=list(classes))
    rep = classification_report(y_true, y_pred, labels=list(classes), output_dict=True, zero_division=0)
    rows = []
    for idx, cls in enumerate(classes):
        cls_key = str(cls)
        roc_c = roc_auc_score(y_bin[:, idx], y_prob[:, idx])
        pr_c = average_precision_score(y_bin[:, idx], y_prob[:, idx])
        rows.append({
            "class": cls,
            "class_name": CLASS_NAMES[cls],
            "support": int(rep[cls_key]["support"]),
            "precision": round(float(rep[cls_key]["precision"]), 4),
            "recall": round(float(rep[cls_key]["recall"]), 4),
            "f1_score": round(float(rep[cls_key]["f1-score"]), 4),
            "roc_area": round(float(roc_c), 4),
            "pr_area": round(float(pr_c), 4),
        })
    df_out = pd.DataFrame(rows)
    acc = accuracy_score(y_true, y_pred)
    macro_row = {
        "class": "macro_avg",
        "class_name": f"Accuracy={acc*100:.2f}%",
        "support": int(len(y_true)),
        "precision": round(float(df_out["precision"].mean()), 4),
        "recall": round(float(df_out["recall"].mean()), 4),
        "f1_score": round(float(df_out["f1_score"].mean()), 4),
        "roc_area": round(float(df_out["roc_area"].mean()), 4),
        "pr_area": round(float(df_out["pr_area"].mean()), 4),
    }
    return pd.concat([df_out, pd.DataFrame([macro_row])], ignore_index=True)


def compute_binary_normal_vs_fault(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> dict:
    """Evaluate collapsed binary separation: Class 0 (Normal) vs Classes 1..4 (Fault)."""
    yt_bin = (y_true > 0).astype(int)
    yp_bin = (y_pred > 0).astype(int)
    prob_fault = y_prob[:, 1:].sum(axis=1)
    return {
        "binary_acc_pct": round(float(accuracy_score(yt_bin, yp_bin) * 100.0), 2),
        "binary_precision": round(float(precision_score(yt_bin, yp_bin, zero_division=0)), 4),
        "binary_recall": round(float(recall_score(yt_bin, yp_bin, zero_division=0)), 4),
        "binary_f1": round(float(f1_score(yt_bin, yp_bin, zero_division=0)), 4),
        "binary_roc_auc": round(float(roc_auc_score(yt_bin, prob_fault)), 4),
    }
