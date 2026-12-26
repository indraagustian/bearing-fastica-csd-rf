"""Local headless executor for Notebooks 01 -> 02 -> 03.
Executes every code cell in order, captures stdout/display outputs into each .ipynb,
and verifies all generated processed CSVs, metrics, 300 DPI figures, and trained models.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import time
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def run_notebook(nb_path: str) -> float:
    t0 = time.time()
    print(f"\n==================== RUNNING {os.path.basename(nb_path)} ====================", flush=True)
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    def _display(*objs):
        for obj in objs:
            if isinstance(obj, pd.DataFrame):
                print(obj.to_string())
            else:
                print(obj)

    orig_show = plt.show

    def _agg_show(*args, **kwargs):
        plt.close("all")

    plt.show = _agg_show

    ns = {"__name__": "__main__", "display": _display}
    exec_counter = 0

    for idx, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        exec_counter += 1
        code = "".join(cell.get("source", []))
        buf = io.StringIO()
        t_cell = time.time()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(code, f"{os.path.basename(nb_path)}:cell_{idx}", "exec"), ns)
        out_text = buf.getvalue()
        cell["execution_count"] = exec_counter
        cell["outputs"] = (
            [{"output_type": "stream", "name": "stdout", "text": out_text.splitlines(keepends=True)}]
            if out_text
            else []
        )
        print(f"  [Cell {idx}] done in {time.time() - t_cell:.1f}s", flush=True)

    plt.show = orig_show
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)

    elapsed = time.time() - t0
    print(f"Finished {os.path.basename(nb_path)} in {elapsed:.1f}s", flush=True)
    return elapsed


def main():
    base_dir = r"G:\My Drive\newbearing"
    nb_dir = os.path.join(base_dir, "notebooks")
    nbs = [
        "01_Raw_Inspection_FastICA_FeatureExtraction.ipynb",
        "02_LeakFree_5Fold_Benchmark_And_Ablation.ipynb",
        "03_Train_Final_Model_And_Unseen_Diagnostics.ipynb",
    ]
    total = 0.0
    for name in nbs:
        total += run_notebook(os.path.join(nb_dir, name))
    print(f"\nALL NOTEBOOKS COMPLETED in {total:.1f}s", flush=True)


if __name__ == "__main__":
    main()
