"""CALCE 上的域适应对比：从零 / 微调 / 只调头部 / AdaBN 各变体。

设计：
  * 源域 AOC23（8 000 窗预训练），目标域 CALCE（2 芯，留一电芯）
  * 2 折 × 10 个种子，测试电芯固定
  * 六种模式：
      scratch          随机初始化训练
      finetune         预训练权重 + 全网络训练
      headonly         预训练权重 + 冻结主干只训 head
      zeroshot_adabn   预训练权重，不用标签，只重算 BN 统计量
      headonly_adabn   先 AdaBN（用目标域无标签数据），再冻结主干训 head（BN 冻结）
      finetune_adabn   微调后再 AdaBN

用法：python 07_other/adabn_calce.py --seeds 0 1 2 3 4 5 6 7 8 9
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "05", "src"))
sys.path.insert(0, HERE)
import transfer_pretrain as T          # noqa: E402

DEV = T.DEV


def set_bn_eval(model):
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.eval()


def adabn(model, X, rounds=5, bs=256):
    """用目标域无标签数据重算 BN 统计量。

    只让 BN 处于 train 模式（其余层 eval，避免 dropout 干扰），
    momentum=None 表示对所有 batch 做累计平均。
    """
    bns = [m for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    if not bns:
        return 0
    model.eval()                       # 先全部 eval（关掉 dropout）
    for m in bns:
        m.train()                      # 只开 BN
        m.reset_running_stats()
        m.momentum = None
    with torch.no_grad():
        for _ in range(rounds):
            for i in range(0, len(X), bs):
                model(torch.tensor(X[i:i + bs], device=DEV))
    model.eval()
    return len(bns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--pretrain-samples", type=int, default=8000)
    ap.add_argument("--pretrain-epochs", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--out", default="05/results/final/adabn_calce.csv")
    a = ap.parse_args()

    print("加载源域 AOC23 …", flush=True)
    Xs, ys, ids_s = T.load_source("aoc23ids")
    n = min(len(ys), a.pretrain_samples)
    Xs, ys, ids_s = Xs[:n], ys[:n], ids_s[:n]
    S4 = T.prep(Xs, ids_s)
    ylo_s, yhi_s = float(ys.min()), float(ys.max())
    y_rel = ((ys - ylo_s) / (yhi_s - ylo_s)).astype(np.float32)

    from train_two import load
    X, y, ids = load(os.path.join(ROOT, "06_calce/data_cs2_2cells"), 1000)
    keep = y > 0.05
    X, y, ids = X[keep], y[keep], ids[keep]
    X4 = T.prep(X, ids)
    print(f"CALCE: {len(y)} 窗，{len(np.unique(ids))} 芯", flush=True)

    rows = []
    for seed in a.seeds:
        net = T.Paper2DCNN(seq_len=T.L, n_ch=4, dropout=0.1).to(DEV)
        T.fit(net, S4, y_rel, S4[:2000], y_rel[:2000], epochs=a.pretrain_epochs, seed=seed)
        ckpt = {k: v.detach().clone() for k, v in net.state_dict().items()}

        for test_c in np.unique(ids):
            m_te = ids == test_c
            m_tr = ~m_te
            idx_tr, idx_te = np.where(m_tr)[0], np.where(m_te)[0]
            rng = np.random.default_rng(seed + 7)
            idx_va = rng.choice(idx_tr, max(20, int(0.15 * len(idx_tr))), replace=False)
            idx_tr2 = np.setdiff1d(idx_tr, idx_va)
            ylo, yhi = float(y[idx_tr2].min()), float(y[idx_tr2].max())
            f = lambda z: ((z - ylo) / (yhi - ylo)).astype(np.float32)

            def run(mode):
                m = T.Paper2DCNN(seq_len=T.L, n_ch=4, dropout=0.1).to(DEV)
                if mode != "scratch":
                    m.load_state_dict(ckpt)
                if mode == "zeroshot":
                    return m                      # 直接用预训练权重，不训练
                if mode == "zeroshot_adabn":
                    adabn(m, X4[idx_tr2])
                elif mode == "headonly_adabn":
                    adabn(m, X4[idx_tr2])
                    for pname, prm in m.named_parameters():
                        prm.requires_grad = "fc" in pname
                    T.fit(m, X4[idx_tr2], f(y[idx_tr2]), X4[idx_va], f(y[idx_va]),
                          epochs=a.epochs, seed=seed)
                    return m
                elif mode == "headonly":
                    for pname, prm in m.named_parameters():
                        prm.requires_grad = "fc" in pname
                    set_bn_eval(m)                # 冻结 BN 统计，保证与 adabn 版可比
                if mode in ("scratch", "finetune", "headonly"):
                    T.fit(m, X4[idx_tr2], f(y[idx_tr2]), X4[idx_va], f(y[idx_va]),
                          epochs=a.epochs, seed=seed)
                elif mode == "finetune_adabn":
                    T.fit(m, X4[idx_tr2], f(y[idx_tr2]), X4[idx_va], f(y[idx_va]),
                          epochs=a.epochs, seed=seed)
                    adabn(m, X4[idx_tr2])
                return m

            for mode in ("scratch", "finetune", "headonly", "zeroshot",
                         "zeroshot_adabn", "headonly_adabn", "finetune_adabn"):
                m = run(mode)
                p = T.predict(m, X4[idx_te]) * (yhi - ylo) + ylo
                mape = float(np.mean(np.abs(p - y[idx_te]) / y[idx_te]) * 100)
                rows.append(dict(seed=seed, fold=f"test@{test_c}", mode=mode, mape=mape,
                                 rmse=float(np.sqrt(np.mean((p - y[idx_te]) ** 2)))))
                print(f"  seed{seed} {test_c} {mode:16s} MAPE={mape:5.2f}%", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(ROOT, a.out), index=False)

    d = pd.DataFrame(rows)
    print("\n=== 汇总 ===")
    print(d.groupby("mode").mape.agg(["mean", "std", "count"]).round(2).to_string())
    d.to_csv(os.path.join(ROOT, a.out), index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
