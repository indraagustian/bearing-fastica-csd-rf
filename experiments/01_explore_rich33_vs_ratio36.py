import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import kurtosis, skew
from sklearn.decomposition import FastICA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore")

NEWBEARING_DIR = r"G:\My Drive\newbearing"
sys.path.insert(0, NEWBEARING_DIR)
from src.bearing_pipeline import (
    CLASS_SPECS,
    load_raw_streams,
    align_ica_via_csd,
    extract_features_1d,
    compute_binary_normal_vs_fault,
)


def extract_rich_ic_features_1d(
    sig_1d: np.ndarray,
    raw_block_4ch: np.ndarray | None = None,
    target_idx: int | None = None,
    window: int = 500,
    step: int = 25,
    nperseg: int = 100,
    inclusive_end: bool = True,
    include_energy_ratio: bool = False,
) -> np.ndarray:
    """Extract baseline 12 features + rich time-impact & spectral-shape features."""
    n = len(sig_1d)
    limit = (n - window + 1) if inclusive_end else (n - window)
    nperseg_eff = min(nperseg, window)
    eps = 1e-12
    feats = []

    for i in range(0, limit, step):
        seg = sig_1d[i : i + window]
        _, psd = signal.welch(seg, nperseg=nperseg_eff, average="median")

        # --- Original 12 features ---
        m = float(np.mean(seg))
        s = float(np.std(seg, ddof=1))
        mx_abs = float(np.abs(np.max(seg)))
        mn_abs = float(np.abs(np.min(seg)))
        ku = float(kurtosis(seg, fisher=True, bias=False))
        sk = float(skew(seg, bias=False))
        pm = float(np.mean(psd))
        ps = float(np.std(psd))
        pk = float(kurtosis(psd))
        psk = float(skew(psd))
        pmx = float(np.sqrt(np.max(psd)))
        pmn = float(np.sqrt(np.min(psd)))

        # --- Additional time-domain & impact features (IC-only, scale-invariant) ---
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
        seg_c = seg - m
        zcr = float(np.mean(seg_c[:-1] * seg_c[1:] < 0))
        d1 = np.diff(seg)
        d1_rms = float(np.sqrt(np.mean(d1 ** 2)))
        d1_kurt = float(kurtosis(d1, fisher=True, bias=False))
        d2 = np.diff(seg, n=2)
        d2_rms = float(np.sqrt(np.mean(d2 ** 2)))

        # --- Additional Welch PSD spectral features ---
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
        spec_flatness = geom_mean / (pm + eps)
        psd_peak_ratio = float(np.max(psd)) / (pm + eps)
        psd_peak_loc = float(np.argmax(psd) / max(1, n_bins - 1))

        row = [
            m, s, mx_abs, mn_abs, ku, sk,
            pm, ps, pk, psk, pmx, pmn,
            rms, ptp, iqr, abs_mean, crest, impulse, shape, zcr,
            d1_rms, d1_kurt, d2_rms,
            bp[0], bp[1], bp[2], bp[3],
            centroid, spread, spec_entropy, spec_flatness, psd_peak_ratio, psd_peak_loc,
        ]

        if include_energy_ratio and raw_block_4ch is not None and target_idx is not None:
            w_raw = raw_block_4ch[i : i + window]
            stds = np.std(w_raw, axis=0) + eps
            ratio_to_s2 = float(stds[target_idx] / stds[1])
            ratio_to_s4 = float(stds[target_idx] / stds[3])
            ratio_to_total = float(stds[target_idx] / np.sqrt(np.sum(stds ** 2)))
            row.extend([ratio_to_s2, ratio_to_s4, ratio_to_total])

        feats.append(row)

    return np.asarray(feats, dtype=np.float64)


def build_fold_features(
    raw_data,
    test_fold: int,
    window: int = 500,
    step: int = 25,
    mode: str = "baseline",
    ica_max_iter: int = 1000,
):
    n_folds = 5
    block_size = 18000 // n_folds
    x_tr_list, y_tr_list, x_te_list, y_te_list = [], [], [], []

    for cls, (_, target_idx) in CLASS_SPECS.items():
        for pos in (1, 2, 3):
            arr = raw_data[(cls, pos)]
            blocks = [arr[b * block_size : (b + 1) * block_size] for b in range(n_folds)]
            train_blocks = [blocks[b] for b in range(n_folds) if b != test_fold]
            test_block = blocks[test_fold]

            x_tr_raw = np.vstack(train_blocks)
            ica = FastICA(n_components=4, random_state=123, max_iter=ica_max_iter)
            s_tr = ica.fit_transform(x_tr_raw)
            best_ic, _ = align_ica_via_csd(x_tr_raw, s_tr, target_idx)

            tr_sig_all = s_tr[:, best_ic : best_ic + 1]
            te_sig_all = ica.transform(test_block)[:, best_ic : best_ic + 1]
            scaler = StandardScaler()
            tr_sig_norm = scaler.fit_transform(tr_sig_all).ravel()
            te_sig_norm = scaler.transform(te_sig_all).ravel()

            tr_b_idx = 0
            for b in range(n_folds):
                if b == test_fold:
                    continue
                seg_b = tr_sig_norm[tr_b_idx * block_size : (tr_b_idx + 1) * block_size]
                raw_b = blocks[b]
                if mode == "baseline":
                    fb = extract_features_1d(seg_b, window=window, step=step, nperseg=100, inclusive_end=True)
                elif mode == "rich_ic":
                    fb = extract_rich_ic_features_1d(seg_b, window=window, step=step, nperseg=100, inclusive_end=True, include_energy_ratio=False)
                elif mode == "rich_ic_ratio":
                    fb = extract_rich_ic_features_1d(seg_b, raw_b, target_idx, window=window, step=step, nperseg=100, inclusive_end=True, include_energy_ratio=True)
                x_tr_list.append(fb)
                y_tr_list.append(np.full(len(fb), cls, dtype=int))
                tr_b_idx += 1

            if mode == "baseline":
                fte = extract_features_1d(te_sig_norm, window=window, step=step, nperseg=100, inclusive_end=True)
            elif mode == "rich_ic":
                fte = extract_rich_ic_features_1d(te_sig_norm, window=window, step=step, nperseg=100, inclusive_end=True, include_energy_ratio=False)
            elif mode == "rich_ic_ratio":
                fte = extract_rich_ic_features_1d(te_sig_norm, test_block, target_idx, window=window, step=step, nperseg=100, inclusive_end=True, include_energy_ratio=True)
            x_te_list.append(fte)
            y_te_list.append(np.full(len(fte), cls, dtype=int))

    return np.vstack(x_tr_list), np.concatenate(y_tr_list), np.vstack(x_te_list), np.concatenate(y_te_list)


def get_models():
    return {
        "RF (Reg)": RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_split=100, min_samples_leaf=5, random_state=123, n_jobs=-1),
        "RF (200,d=12)": RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_split=10, min_samples_leaf=2, random_state=123, n_jobs=-1),
        "ExtraTrees (200)": ExtraTreesClassifier(n_estimators=200, max_depth=16, min_samples_leaf=2, random_state=123, n_jobs=-1),
        "HistGB": HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.08, random_state=123),
        "SVM-RBF (C=1)": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, probability=True, random_state=123)),
        "SVM-RBF (C=10)": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10.0, probability=True, random_state=123)),
        "MLP (128,64)": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=1000, early_stopping=True, random_state=123)),
    }


def main():
    t0 = time.time()
    labeled_raw, _ = load_raw_streams(os.path.join(NEWBEARING_DIR, "data", "raw"), max_rows=18000)

    configs = [
        ("Baseline-12 (W=500)", 500, "baseline"),
        ("Rich-IC-33 (W=500)", 500, "rich_ic"),
        ("Rich-IC-33 (W=700)", 700, "rich_ic"),
        ("Rich-IC+Ratio-36 (W=500)", 500, "rich_ic_ratio"),
    ]

    for cname, win, mode in configs:
        t_cfg = time.time()
        models = get_models()
        res = {m: {"acc": [], "f1": [], "bin_acc": [], "fault4_acc": []} for m in models}

        for f in range(5):
            X_tr, y_tr, X_te, y_te = build_fold_features(labeled_raw, f, window=win, step=25, mode=mode, ica_max_iter=2000)
            fault_mask_tr = y_tr > 0
            fault_mask_te = y_te > 0
            for m, clf in models.items():
                from sklearn.base import clone
                c = clone(clf).fit(X_tr, y_tr)
                pred = c.predict(X_te)
                prob = c.predict_proba(X_te)
                res[m]["acc"].append(accuracy_score(y_te, pred) * 100.0)
                res[m]["f1"].append(f1_score(y_te, pred, average="macro"))
                bm = compute_binary_normal_vs_fault(y_te, pred, prob)
                res[m]["bin_acc"].append(bm["binary_acc_pct"])

                # Also check 4-class Fault severity only (classes 1..4, all Sensor 3!)
                c4 = clone(clf).fit(X_tr[fault_mask_tr], y_tr[fault_mask_tr])
                p4 = c4.predict(X_te[fault_mask_te])
                res[m]["fault4_acc"].append(accuracy_score(y_te[fault_mask_te], p4) * 100.0)

        print(f"\n=== {cname} (n_feats={X_tr.shape[1]}, time={time.time()-t_cfg:.1f}s) ===")
        for m in models:
            r = res[m]
            print(
                f"  {m:18s} | 5-Class: {np.mean(r['acc']):5.2f} +/- {np.std(r['acc']):4.2f}% "
                f"| MacroF1: {np.mean(r['f1']):.4f} "
                f"| BinAcc: {np.mean(r['bin_acc']):5.2f}% "
                f"| Fault1-4 Only: {np.mean(r['fault4_acc']):5.2f}%"
            )

    print(f"\nTotal elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
