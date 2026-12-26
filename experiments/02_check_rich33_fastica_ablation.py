import os
import sys
import time
import warnings
import numpy as np
from sklearn.base import clone
from sklearn.decomposition import FastICA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore")

NEWBEARING_DIR = r"G:\My Drive\newbearing"
SCRATCH_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, NEWBEARING_DIR)
sys.path.insert(0, SCRATCH_DIR)

import importlib.util
from src.bearing_pipeline import CLASS_SPECS, load_raw_streams, align_ica_via_csd, compute_binary_normal_vs_fault

_spec = importlib.util.spec_from_file_location("exp01", os.path.join(SCRATCH_DIR, "01_explore_rich33_vs_ratio36.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
extract_rich_ic_features_1d = _mod.extract_rich_ic_features_1d


def build_split_first_signals(raw_data, test_fold: int, use_fastica: bool, ica_max_iter: int = 2000):
    """Fit FastICA/CSD/StandardScaler ONLY on 4 train blocks and return block-wise normalized signals."""
    n_folds = 5
    block_size = 18000 // n_folds
    stream_blocks = []

    for cls, (_, target_idx) in CLASS_SPECS.items():
        for pos in (1, 2, 3):
            arr = raw_data[(cls, pos)]
            blocks = [arr[b * block_size : (b + 1) * block_size] for b in range(n_folds)]
            train_blocks = [blocks[b] for b in range(n_folds) if b != test_fold]
            test_block = blocks[test_fold]

            x_tr_raw = np.vstack(train_blocks)
            if use_fastica:
                ica = FastICA(n_components=4, random_state=123, max_iter=ica_max_iter)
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

            tr_segs = [tr_sig_norm[k * block_size : (k + 1) * block_size] for k in range(n_folds - 1)]
            stream_blocks.append((cls, tr_segs, te_sig_norm))

    return stream_blocks


def extract_for_window(stream_blocks, window: int, step: int = 25):
    x_tr_list, y_tr_list, x_te_list, y_te_list = [], [], [], []
    for cls, tr_segs, te_sig in stream_blocks:
        for seg_b in tr_segs:
            fb = extract_rich_ic_features_1d(seg_b, window=window, step=step, nperseg=100, inclusive_end=True)
            x_tr_list.append(fb)
            y_tr_list.append(np.full(len(fb), cls, dtype=int))
        fte = extract_rich_ic_features_1d(te_sig, window=window, step=step, nperseg=100, inclusive_end=True)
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
        "MLP (128,64)": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=1000, early_stopping=True, random_state=123)),
    }


def main():
    t0 = time.time()
    labeled_raw, _ = load_raw_streams(os.path.join(NEWBEARING_DIR, "data", "raw"), max_rows=18000)

    for use_fica in (False, True):
        t_sc = time.time()
        scen = "With FastICA" if use_fica else "Without FastICA"
        fold_signals = [build_split_first_signals(labeled_raw, f, use_fastica=use_fica) for f in range(5)]

        for w in (500, 700):
            models = get_models()
            res = {m: {"acc": [], "f1": [], "auc": [], "bin_acc": [], "bin_auc": []} for m in models}

            for f in range(5):
                X_tr, y_tr, X_te, y_te = extract_for_window(fold_signals[f], window=w, step=25)
                for m, clf in models.items():
                    c = clone(clf).fit(X_tr, y_tr)
                    pred = c.predict(X_te)
                    prob = c.predict_proba(X_te)
                    res[m]["acc"].append(accuracy_score(y_te, pred) * 100.0)
                    res[m]["f1"].append(f1_score(y_te, pred, average="macro"))
                    res[m]["auc"].append(roc_auc_score(y_te, prob, multi_class="ovr", average="macro"))
                    bm = compute_binary_normal_vs_fault(y_te, pred, prob)
                    res[m]["bin_acc"].append(bm["binary_acc_pct"])
                    res[m]["bin_auc"].append(bm["binary_roc_auc"])

            print(f"\n=== Rich-IC-33 | {scen} | W={w} (elapsed={time.time()-t_sc:.1f}s) ===")
            for m in models:
                r = res[m]
                print(
                    f"  {m:18s} | Acc: {np.mean(r['acc']):5.2f} +/- {np.std(r['acc']):4.2f}% "
                    f"| MacroF1: {np.mean(r['f1']):.4f} "
                    f"| ROC-AUC: {np.mean(r['auc']):.4f} "
                    f"| BinAcc: {np.mean(r['bin_acc']):5.2f}% (AUC {np.mean(r['bin_auc']):.4f})"
                )

    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
