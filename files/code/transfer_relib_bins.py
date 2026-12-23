"""按 ReLiB 容量档做迁移目标域（升级版）。

设计要点（针对上一轮"欠功效"的问题）：
  * 每档固定 500 块训练电芯
  * **测试集固定**：每档先按 seed=42 抽出 20% 电芯做测试，所有种子共用
  * 10 个种子，只变"从剩余电芯里抽哪 500 块"和初始化
  * 源域固定 AOC23（8 000 窗），每个种子预训练一次
  * 只比较 从零训练 vs 预训练+全网络微调

用法：python 07_other/transfer_relib_bins.py --seeds 0 1 2 3 4 5 6 7 8 9
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT + "/05/src")
sys.path.insert(0, HERE)
import transfer_pretrain as T          # noqa: E402

BINS = ["15.5", "20", "23", "30", "52", "63", "67", "105"]
DEV = T.DEV


def load_bin(b):
    d = np.load(os.path.join(ROOT, f"retired_raw/relib_clean_bin_{b}.npz"), allow_pickle=True)
    return d["X"], d["y"], d["ids"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--train-cells", type=int, default=500)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--pretrain-samples", type=int, default=8000)
    ap.add_argument("--pretrain-epochs", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bins", nargs="+", default=BINS)
    ap.add_argument("--out", default="05/results/final/relib_bins_10seed.csv")
    a = ap.parse_args()

    print("加载源域 AOC23 …", flush=True)
    Xs, ys, ids_s = T.load_source("aoc23ids")
    n = min(len(ys), a.pretrain_samples)
    Xs, ys, ids_s = Xs[:n], ys[:n], ids_s[:n]
    S4 = T.prep(Xs, ids_s)
    ylo_s, yhi_s = float(ys.min()), float(ys.max())
    y_rel = ((ys - ylo_s) / (yhi_s - ylo_s)).astype(np.float32)

    # 每个种子预训练一次
    ckpts = {}
    for seed in a.seeds:
        net = T.Paper2DCNN(seq_len=T.L, n_ch=4, dropout=0.1).to(DEV)
        T.fit(net, S4, y_rel, S4[:2000], y_rel[:2000], epochs=a.pretrain_epochs, seed=seed)
        ckpts[seed] = {k: v.detach().clone() for k, v in net.state_dict().items()}
        print(f"  预训练完成 seed {seed}", flush=True)
    del S4

    rows = []
    for b in a.bins:
        X, y, ids = load_bin(b)
        X4 = T.prep(X, ids)
        cells = np.unique(ids)
        rng = np.random.default_rng(42)
        test_cells = set(rng.choice(cells, max(1, int(a.test_frac * len(cells))), replace=False))
        train_pool = np.array([c for c in cells if c not in test_cells])
        m_te = np.array([c in test_cells for c in ids])
        m_pool = np.array([c in set(train_pool) for c in ids])
        for seed in a.seeds:
            rr = np.random.default_rng(seed)
            take = rr.choice(train_pool, min(a.train_cells, len(train_pool)), replace=False)
            m_tr = np.isin(ids, take)
            idx_tr = np.where(m_tr)[0]
            idx_te = np.where(m_te)[0]
            rng2 = np.random.default_rng(seed + 7)
            idx_va = rng2.choice(idx_tr, max(20, int(0.1 * len(idx_tr))), replace=False)
            idx_tr2 = np.setdiff1d(idx_tr, idx_va)
            ylo, yhi = float(y[idx_tr2].min()), float(y[idx_tr2].max())
            f = lambda z: ((z - ylo) / (yhi - ylo)).astype(np.float32)
            for mode in ("scratch", "finetune"):
                net = T.Paper2DCNN(seq_len=T.L, n_ch=4, dropout=0.1).to(DEV)
                if mode == "finetune":
                    net.load_state_dict(ckpts[seed])
                T.fit(net, X4[idx_tr2], f(y[idx_tr2]), X4[idx_va], f(y[idx_va]),
                      epochs=a.epochs, seed=seed)
                p = T.predict(net, X4[idx_te]) * (yhi - ylo) + ylo
                mape = float(np.mean(np.abs(p - y[idx_te]) / y[idx_te]) * 100)
                rmse = float(np.sqrt(np.mean((p - y[idx_te]) ** 2)))
                rows.append(dict(bin=b, seed=seed, mode=mode, rmse=rmse, mape=mape,
                                 n_train=len(idx_tr2), n_test=len(idx_te)))
                print(f"  bin {b:>5} seed{seed} {mode:9s} RMSE={rmse:.3f} MAPE={mape:.2f}%", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(ROOT, a.out), index=False)

    d = pd.DataFrame(rows)
    print("\n=== 汇总 ===")
    print(d.groupby(["bin", "mode"]).mape.agg(["mean", "std"]).round(2).to_string())
    d.to_csv(os.path.join(ROOT, a.out), index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
