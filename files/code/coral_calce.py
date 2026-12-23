"""CALCE 上的 CORAL 域适应：微调 + 特征协方差对齐。

设置：AOC23 预训练 → CALCE 留一电芯（2 折 × 10 种子）。
  * 每个 batch 同时取目标域（有标签）和源域数据
  * loss = MSE(head(ft), y_t) + λ · CORAL(feat_s, feat_t)
  * λ ∈ {0, 0.1, 1, 10}（λ=0 即普通微调）

用法：python 07_other/coral_calce.py --seeds 0 1 ... 9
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
LAMS = [0.0, 0.0001, 0.001, 0.003]


def trunk_feat(net, x):
    """Paper2DCNN 的特征（fc 之前，128 维）。"""
    x = net.pool(x.float())
    x = x.reshape(-1, net.n_ch, net.hw // net.width, net.width)
    r = net.resnet
    x = r.conv1(x); x = r.bn1(x); x = r.relu(x); x = r.maxpool(x)
    x = r.layer1(x); x = r.layer2(x)
    x = r.avgpool(x)
    return torch.flatten(x, 1)


def coral(fs, ft):
    d = fs.size(1)
    fs = fs - fs.mean(0, keepdim=True)
    ft = ft - ft.mean(0, keepdim=True)
    cs = fs.t() @ fs / max(len(fs) - 1, 1)
    ct = ft.t() @ ft / max(len(ft) - 1, 1)
    return ((cs - ct) ** 2).sum() / (4 * d * d)


def train_coral(net, Xt, yt, Xs, ys, lam, epochs=25, bs=64, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    mse = nn.MSELoss()
    Xt_t = torch.tensor(Xt, device=DEV); yt_t = torch.tensor(yt, device=DEV).view(-1, 1)
    Xs_t = torch.tensor(Xs, device=DEV); ys_t = torch.tensor(ys, device=DEV).view(-1, 1)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt_t), device=DEV)
        for i in range(0, len(perm) - 3, bs):
            idx = perm[i:i + bs]
            xs_idx = torch.randint(0, len(Xs_t), (len(idx),), device=DEV)
            ft = trunk_feat(net, Xt_t[idx])
            loss = mse(torch.sigmoid(net.resnet.fc(ft)), yt_t[idx])
            if lam > 0:
                # 源域特征用 eval 模式 + no_grad 取，避免污染 BN 统计量；
                # 只让梯度流向目标域特征（把目标特征拉向源域统计）
                net.eval()
                with torch.no_grad():
                    fs = trunk_feat(net, Xs_t[xs_idx])
                net.train()
                loss = loss + lam * coral(fs, ft)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        sch.step()
    net.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--pretrain-samples", type=int, default=8000)
    ap.add_argument("--pretrain-epochs", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--out", default="05/results/final/coral_calce.csv")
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
            idx_tr, idx_te = np.where(~m_te)[0], np.where(m_te)[0]
            rng = np.random.default_rng(seed + 7)
            idx_va = rng.choice(idx_tr, max(20, int(0.15 * len(idx_tr))), replace=False)
            idx_tr2 = np.setdiff1d(idx_tr, idx_va)
            ylo, yhi = float(y[idx_tr2].min()), float(y[idx_tr2].max())
            f = lambda z: ((z - ylo) / (yhi - ylo)).astype(np.float32)
            for lam in LAMS:
                m = T.Paper2DCNN(seq_len=T.L, n_ch=4, dropout=0.1).to(DEV)
                m.load_state_dict(ckpt)
                train_coral(m, X4[idx_tr2], f(y[idx_tr2]), S4, y_rel, lam,
                            epochs=a.epochs, seed=seed)
                p = T.predict(m, X4[idx_te]) * (yhi - ylo) + ylo
                mape = float(np.mean(np.abs(p - y[idx_te]) / y[idx_te]) * 100)
                rows.append(dict(seed=seed, fold=f"test@{test_c}", lam=lam, mape=mape))
                print(f"  seed{seed} {test_c} λ={lam:<4} MAPE={mape:5.2f}%", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(ROOT, a.out), index=False)

    d = pd.DataFrame(rows)
    print("\n=== 汇总 ===")
    print(d.groupby("lam").mape.agg(["mean", "std", "count"]).round(2).to_string())
    d.to_csv(os.path.join(ROOT, a.out), index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
