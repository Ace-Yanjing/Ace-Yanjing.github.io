"""完全按论文协议跑，只变"输入差分"。

论文（Zhou et al., `04/1.pdf`）的流程：
1. 原始完整曲线先按 **8:1:1 按曲线** 分成 train/valid/test；
2. 每个子集内按容量分成 k 组，每组每条曲线采 si = n/(k·|Gi|) 段；
   把曲线等分成 si 个区间，每区间取一个起点，截 r·L=0.835·1392≈835 点；
3. 窗口不足则尾部常数填充（我们同时给"不填充"对照，因为实测填充有害）；
4. 评测：**测试集上逐片段 RMSE**。

本脚本只改第 5 件事：**输入的差分/变换方式**（V、Q 怎么组合与求导）。

用法
----
    python 05/src/paper_protocol.py --seeds 0 1 2 --m 8
"""

import argparse
import importlib.util
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from ts_models import Paper2DCNN, build_ts_model

RAW = os.path.join(ROOT, "AOC15", "data", "raw_data")
GRID = 1392
R = 0.6
WIN = int(round(R * GRID))          # 835
CACHE = "/tmp/aoc15_curves.npz"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
# 固定 cuDNN：同一 seed 同一配置必须可复现，否则"基准 vs 改进"的配对比较里
# 混入的是非确定性噪声（早期同一配方重跑能差 0.01 以上）。
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# ------------------------------------------------------------------ 曲线
def load_curves():
    if os.path.exists(CACHE):
        d = np.load(CACHE, allow_pickle=True)
        return list(d["V"]), list(d["Q"]), d["Y"], list(d["ID"])
    spec = importlib.util.spec_from_file_location(
        "g", os.path.join(ROOT, "00", "10_generate_fullwindow_dataset.py"))
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    files = sorted(f for f in os.listdir(RAW) if f.endswith(".csv"))
    V, Q, Y, ID = [], [], [], []
    for f in files:
        got = g.cell_curves(f, GRID)
        if got is None:
            continue
        q, v, label = got
        v = np.asarray(v, float)
        q = np.asarray(q, float)
        q = q - q[0]
        if len(v) < WIN:
            continue
        V.append(v); Q.append(q); Y.append(float(label)); ID.append(f[:-4])
    V = np.array(V, dtype=object); Q = np.array(Q, dtype=object)
    np.savez(CACHE, V=V, Q=Q, Y=np.asarray(Y), ID=np.asarray(ID))
    return list(V), list(Q), np.asarray(Y), list(ID)


# ------------------------------------------------------------------ 采样
def sample_split(idx, Y, V, Q, m=8, k=10, pad=False, seed=0):
    """论文式采样：容量分组 + 等分区间取段。m = 每条曲线平均段数。"""
    rng = np.random.default_rng(seed)
    y = Y[idx]
    # 容量分位分组
    order = np.argsort(y)
    groups = np.array_split(order, k)
    Xs, ys, cs = [], [], []
    for grp in groups:
        if len(grp) == 0:
            continue
        si = max(1, int(round(m * len(idx) / (k * len(grp)))))
        for gi in grp:
            i = idx[gi]
            v, q = V[i], Q[i]
            L = len(v)
            edges = np.linspace(0, L, si + 1).astype(int)
            for j in range(si):
                lo, hi = edges[j], max(edges[j] + 1, edges[j + 1])
                if pad:
                    s = int(rng.integers(lo, hi))
                else:
                    hi_ok = min(hi, L - WIN + 1)
                    s = int(rng.integers(lo, hi_ok)) if hi_ok > lo else (L - WIN)
                sv, sq = v[s:s + WIN], q[s:s + WIN]
                if len(sv) < WIN:
                    if not pad:
                        sv = v[L - WIN:]; sq = q[L - WIN:]
                    else:
                        sv = np.pad(sv, (0, WIN - len(sv)), mode="edge")
                        sq = np.pad(sq, (0, WIN - len(sq)), mode="edge")
                sq = sq - sq[0]
                Xs.append(np.stack([sv, sq]))
                ys.append(Y[i]); cs.append(i)
    return np.array(Xs, np.float32), np.array(ys, np.float64), np.array(cs)


# ------------------------------------------------------------------ 输入变换
def _sg(a, win=21, poly=3):
    from scipy.signal import savgol_filter
    if a.shape[1] < win:
        win = a.shape[1] // 2 * 2 + 1
    return savgol_filter(a, win, poly, axis=1)


def transform(X, kind):
    if kind == "raw":
        return X
    V, Q = X[:, 0, :], X[:, 1, :]
    Vs, Qs = _sg(V), _sg(Q)
    dQ = np.gradient(Qs, axis=1)
    dV = np.gradient(Vs, axis=1)
    ic = np.log1p(np.abs(dQ) / (np.abs(dV) + 1e-4))          # dQ/dV
    dva = np.log1p(np.abs(dV) / (np.abs(dQ) + 1e-3) * 20.0)   # dV/dQ
    span = np.maximum(Q.max(1) - Q.min(1), 1e-3)
    if kind == "ic":
        return np.concatenate([X, ic[:, None, :]], axis=1)
    if kind == "dva":
        return np.concatenate([X, dva[:, None, :]], axis=1)
    if kind == "ic_dva":
        return np.concatenate([X, ic[:, None, :], dva[:, None, :]], axis=1)
    if kind == "ratio":
        # ΔQ/ΔV 的"平均比值"通道：整段累计量 / 整段电压跨度（常数通道）
        r = np.clip(np.abs(Q.max(1) - Q.min(1)) / (np.abs(V.max(1) - V.min(1)) + 1e-3), 0, 200)
        ch = np.repeat((r[:, None, None] / 50.0), X.shape[2], axis=2)
        return np.concatenate([X, ch.astype(np.float32)], axis=1)
    if kind == "gA_ic":
        import protocol as P
        return P.gauss_ic(X, sigma=10.0)
    if kind == "gA_icdv":
        import protocol as P
        return P.gauss_ic(X, sigma=10.0, with_dv=True)
    if kind == "gB_q":
        import protocol as P
        return P.charge_domain(X, n=256, sigma=10.0)
    if kind == "gA_icdv_mask":
        # 只对"覆盖 IC 主峰 3.40–3.45 V"的窗口加高斯 IC/DV，并给一个 mask 通道
        import protocol as P
        V = X[:, 0, :]
        cov = ((V.min(1) <= 3.40) & (V.max(1) >= 3.45)).astype(np.float32)
        Z = P.gauss_ic(X, sigma=10.0, with_dv=True)      # (n,4,L)
        ic, dv = Z[:, 2, :], Z[:, 3, :]
        m = cov[:, None]
        ic = ic * m; dv = dv * m
        mask = np.repeat(m[:, :, None], X.shape[2], axis=2)
        return np.concatenate([X, ic[:, None, :], dv[:, None, :], mask], axis=1).astype(np.float32)
    if kind == "gC_peak":
        import protocol as P
        F, _ = P.ic_peaks(X, sigma=10.0)
        F = np.nan_to_num(F, nan=0.0)
        # 常数通道（沿时间广播），5 个 IC 峰特征
        ch = np.repeat(F[:, :, None], X.shape[2], axis=2).astype(np.float32)
        # 归一化到 O(1)，避免尺度过大
        ch[:, 0] /= 4.0; ch[:, 1] /= 100.0; ch[:, 2] /= 4.0
        ch[:, 3] /= 100.0; ch[:, 4] /= 10.0
        return np.concatenate([X, ch], axis=1)
    if kind == "qnorm":
        # 电量按本段跨度归一（无量纲充电进度）+ 原始电压
        qn = (Q - Q[:, :1]) / span[:, None]
        return np.stack([V, qn], axis=1).astype(np.float32)
    raise SystemExit(f"unknown transform {kind}")


# ------------------------------------------------------------------ 训练
def _norm_percurve(A, cid):
    out = np.empty_like(A, dtype=np.float32)
    for c in np.unique(cid):
        m = cid == c
        b = A[m]
        mu, sd = float(b.mean()), float(b.std()) + 1e-8
        out[m] = (b - mu) / sd
    return out


def run(Xtr, ytr, Xva, yva, Xte, yte, epochs=30, bs=64, lr=1.2e-3, seed=0,
        ctr=None, cva=None, cte=None, xnorm="global", phys_lam=0.0,
        model="2dcnn"):
    torch.manual_seed(seed); np.random.seed(seed)
    # 物理约束用的"窗口内已充电量"必须在归一化**之前**算
    span_tr = (Xtr[:, 1].max(1) - Xtr[:, 1].min(1)).astype(np.float32)
    if xnorm == "percurve":
        # 逐曲线归一化（两通道共用一个标量），对应 §4.17 在 5 折里的做法
        Xtr = _norm_percurve(Xtr, ctr)
        Xva = _norm_percurve(Xva, cva)
        Xte = _norm_percurve(Xte, cte)
    else:
        mu = Xtr.mean(axis=(0, 2), keepdims=True)
        sd = Xtr.std(axis=(0, 2), keepdims=True) + 1e-8
        Xtr = (Xtr - mu) / sd; Xva = (Xva - mu) / sd; Xte = (Xte - mu) / sd
    ylo, yhi = float(ytr.min()), float(ytr.max()); ys = yhi - ylo
    Xtr_t = torch.tensor(Xtr, device=DEV)
    ytr_t = torch.tensor((ytr - ylo) / ys, dtype=torch.float32, device=DEV).view(-1, 1)
    Xva_t = torch.tensor(Xva, device=DEV)
    yva_t = torch.tensor((yva - ylo) / ys, dtype=torch.float32, device=DEV).view(-1, 1)
    Xte_t = torch.tensor(Xte, device=DEV)

    # 噪声增强（官方做法：干净+加噪各一份）
    g = torch.Generator(device=DEV).manual_seed(0)
    Xtr_a = torch.cat([Xtr_t, Xtr_t + torch.randn(Xtr_t.shape, generator=g, device=DEV) * 1e-3], 0)
    ytr_a = torch.cat([ytr_t, ytr_t + torch.randn(ytr_t.shape, generator=g, device=DEV) * 1e-3], 0)
    # 跨度换算到**标签所在的归一化空间**：label_norm = (y − ylo)/ys，所以
    # span_norm = (span − ylo)/ys。⚠️ 早先写成 span/ys，值会 >1（因为 span≈8 Ah、
    # ys≈4.2），hinge 永远为负、把预测推向 1，等价于全部预测最大容量。
    span_t = torch.tensor((span_tr - ylo) / ys, dtype=torch.float32, device=DEV).view(-1, 1)
    span_a = torch.cat([span_t, span_t], 0) if phys_lam > 0 else None

    if model == "2dcnn":
        net = Paper2DCNN(seq_len=Xtr.shape[2], n_ch=Xtr.shape[1], dropout=0.1).to(DEV)
    else:
        net = build_ts_model(model, seq_len=Xtr.shape[2], n_ch=Xtr.shape[1],
                             dropout=0.1).to(DEV)
        if model == "lstm":
            # cuDNN 的 RNN workspace 在 835 步上要 7.9 GiB；关掉 cuDNN 走原生实现，
            # 显存降到几十 MB（慢一些，但 15k 样本可接受）。
            torch.backends.cudnn.enabled = False
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    mse = nn.MSELoss(); n = len(Xtr_a)
    best = dict(v=float("inf"), st=None)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            out = torch.sigmoid(net(Xtr_a[idx]))
            loss = mse(out, ytr_a[idx])
            if phys_lam > 0:
                # 物理约束：电芯容量不可能小于窗口内已经充进去的电量
                loss = loss + phys_lam * torch.relu(span_a[idx] - out).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            pv = torch.sigmoid(net(Xva_t))
            vl = float(mse(pv, yva_t))
        if vl < best["v"]:
            best = dict(v=vl, st={k: v.detach().clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best["st"]); net.eval()
    with torch.no_grad():
        p = torch.sigmoid(net(Xte_t)).cpu().numpy().ravel()
    p = p * ys + ylo
    rmse = float(np.sqrt(np.mean((p - yte) ** 2)))
    mae = float(np.mean(np.abs(p - yte)))
    mape = float(np.mean(np.abs(p - yte) / np.maximum(np.abs(yte), 1e-6)) * 100.0)
    return rmse, mae, mape, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--m", type=int, default=8, help="每条曲线平均段数")
    ap.add_argument("--k", type=int, default=10, help="容量分组数")
    ap.add_argument("--pad", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--kinds", nargs="+",
                    default=["raw", "ic", "dva", "ic_dva", "ratio", "qnorm"])
    ap.add_argument("--xnorm", default="global", choices=["global", "percurve"])
    ap.add_argument("--save-pred", action="store_true")
    ap.add_argument("--subset", default="all", choices=["all", "peak", "nonpeak"],
                    help="只保留覆盖/不覆盖 IC 主峰(3.40–3.45 V)的窗口")
    ap.add_argument("--model", default="2dcnn",
                    help="2dcnn | cnn | mlp | lstm | tcn | ...（见 ts_models 注册表）")
    ap.add_argument("--out", default=os.path.join(ROOT, "05/results/final/paper_protocol.csv"))
    a = ap.parse_args()

    V, Q, Y, ID = load_curves()
    print(f"曲线 {len(Y)} 条", flush=True)
    rows = []
    for seed in a.seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(Y))
        n = len(Y)
        itr, iva, ite = perm[:int(.8 * n)], perm[int(.8 * n):int(.9 * n)], perm[int(.9 * n):]
        Xtr, ytr, ctr = sample_split(itr, Y, V, Q, a.m, a.k, a.pad, seed)
        Xva, yva, cva = sample_split(iva, Y, V, Q, a.m, a.k, a.pad, seed + 100)
        Xte, yte, cte = sample_split(ite, Y, V, Q, a.m, a.k, a.pad, seed + 200)
        if a.subset != "all":
            def _pm(Z):
                V = Z[:, 0, :]
                m = (V.min(1) <= 3.40) & (V.max(1) >= 3.45)
                return m if a.subset == "peak" else ~m
            for name in ("tr", "va", "te"):
                pass
            m1 = _pm(Xtr); Xtr, ytr, ctr = Xtr[m1], ytr[m1], ctr[m1]
            m2 = _pm(Xva); Xva, yva, cva = Xva[m2], yva[m2], cva[m2]
            m3 = _pm(Xte); Xte, yte, cte = Xte[m3], yte[m3], cte[m3]
        print(f"seed {seed}: train {len(ytr)} / val {len(yva)} / test {len(yte)} 段 "
              f"(subset={a.subset})", flush=True)
        for kind in a.kinds:
            A, B, C = transform(Xtr, kind), transform(Xva, kind), transform(Xte, kind)
            r, mae, pred = run(A, ytr, B, yva, C, yte, epochs=a.epochs, seed=seed,
                               ctr=ctr, cva=cva, cte=cte, xnorm=a.xnorm, model=a.model)
            if a.save_pred:
                Vt = Xte[:, 0, :]
                cov = (Vt.min(1) <= 3.40) & (Vt.max(1) >= 3.45)
                np.savez(os.path.join(os.path.dirname(a.out),
                                      f"pred_{a.model}_{kind}_s{seed}.npz"),
                         pred=pred, true=yte, cov=cov)
            rows.append(dict(split_seed=seed, model=a.model, input=kind, xnorm=a.xnorm,
                             rmse=r, mae=mae,
                             n_train=len(ytr), n_test=len(yte), pad=a.pad, m=a.m))
            print(f"  {kind:8s} RMSE={r:.4f} Ah  MAE={mae:.4f}", flush=True)
            pd.DataFrame(rows).to_csv(a.out, index=False)
    d = pd.DataFrame(rows)
    print("\n=== 按输入汇总（3 个划分种子）===")
    print(d.groupby("input").rmse.agg(["mean", "std"]).round(4).sort_values("mean").to_string())
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    d.to_csv(a.out, index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
