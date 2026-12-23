"""ReLiB-100k 上的双通道 vs 四通道（按电芯划分、确定性、多种子）。

数据由 build_relib.py 生成：X(n,2,835), y(Ah), ids(电芯名)。

用法：python 07_other/train_relib.py --seeds 0 1 2 3 4 --max-train 30000
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "05", "src"))
import protocol as P                    # noqa: E402
import paper_protocol as PP             # noqa: E402


def split_cells(ids, seed, frac=(0.8, 0.1, 0.1)):
    cells = np.unique(ids)
    perm = np.random.default_rng(seed).permutation(len(cells))
    n1 = int(round(frac[0] * len(cells))); n2 = int(round(frac[1] * len(cells)))
    S = [set(cells[perm[:n1]]), set(cells[perm[n1:n1 + n2]]), set(cells[perm[n1 + n2:]])]
    return [np.array([c in s for c in ids]) for s in S]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="retired_raw/relib_full.npz")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--max-train", type=int, default=30000)
    ap.add_argument("--max-test", type=int, default=20000)
    ap.add_argument("--out", default="05/results/final/relib_inputs.csv")
    a = ap.parse_args()
    d = np.load(os.path.join(ROOT, a.npz), allow_pickle=True)
    X, y, ids = d["X"], d["y"], d["ids"]
    print(f"ReLiB: {X.shape}，{len(np.unique(ids))} 芯，容量 {y.min():.1f}–{y.max():.1f} Ah", flush=True)

    variants = [("raw (V, Q)", lambda Z: Z),
                ("+IC&DV", lambda Z: P.gauss_ic(Z, sigma=10.0, with_dv=True))]
    rows = []
    for seed in a.seeds:
        m_tr, m_va, m_te = split_cells(ids, seed)
        rng = np.random.default_rng(seed)
        idx_tr = np.where(m_tr)[0]
        if len(idx_tr) > a.max_train:
            idx_tr = rng.choice(idx_tr, a.max_train, replace=False)
        idx_va = np.where(m_va)[0]
        if len(idx_va) > 5000:
            idx_va = rng.choice(idx_va, 5000, replace=False)
        idx_te = np.where(m_te)[0]
        if len(idx_te) > a.max_test:
            idx_te = rng.choice(idx_te, a.max_test, replace=False)
        for name, fn in variants:
            r, mae, mape, _ = PP.run(fn(X[idx_tr]), y[idx_tr], fn(X[idx_va]), y[idx_va],
                                     fn(X[idx_te]), y[idx_te], epochs=a.epochs, seed=seed,
                                     ctr=ids[idx_tr], cva=ids[idx_va], cte=ids[idx_te],
                                     xnorm="percurve", model="2dcnn")
            rows.append(dict(seed=seed, input=name, rmse=r, mae=mae, mape=mape,
                             n_train=len(idx_tr), n_test=len(idx_te)))
            print(f"  seed{seed} {name:10s} RMSE={r:.4f} MAE={mae:.4f} MAPE={mape:.2f}%", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(ROOT, a.out), index=False)

    df = pd.DataFrame(rows)
    print("\n=== 汇总 ===")
    print(df.groupby("input")[["rmse", "mae", "mape"]].agg(["mean", "std"]).round(3).to_string())
    df.to_csv(os.path.join(ROOT, a.out), index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
