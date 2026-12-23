"""E1：预训练 + 微调（AOC → 小数据集），对比从零训练。

标签统一换成"相对容量"：y_rel = (y − ymin) / (ymax − ymin)（每个数据集各自归一）。
  预训练：AOC15 + AOC23（4 630 芯），4 通道（V, Q, IC, DV）
  目标域：CALCE（2 芯，LOSO）或 XJTU / LSD
  三种训练方式：
    scratch  从零训练
    finetune 加载预训练权重后整体微调
    headonly 冻结特征提取器，只训练最后全连接

用法：python 07_other/transfer_pretrain.py --target calce --seeds 0 1 2
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
from scipy.ndimage import gaussian_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "05", "src"))
sys.path.insert(0, os.path.join(ROOT, "06_nasa"))
import protocol as P                       # noqa: E402
from paper_protocol import Paper2DCNN      # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
L = 835


def resample(X, L=L):
    if X.shape[2] == L:
        return X
    idx = np.linspace(0, X.shape[2] - 1, L).astype(int)
    return X[:, :, idx]


def percell_norm(X, ids):
    out = np.empty_like(X, dtype=np.float32)
    for c in np.unique(ids):
        m = ids == c
        out[m] = (X[m] - X[m].mean()) / (X[m].std() + 1e-5)
    return out


def prep(X4, ids):
    """4 通道 + 逐电芯归一化（在 IC/DV 之后做，与主流程一致）。"""
    X4 = P.gauss_ic(X4[:, :2, :], sigma=10.0, with_dv=True)
    return percell_norm(resample(X4), ids)


def fit(net, Xtr, ytr, Xva, yva, epochs, lr=1.2e-3, freeze_backbone=False, seed=0):
    torch.manual_seed(seed)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(epochs, 1))
    mse = nn.MSELoss()
    Xtr_t = torch.tensor(Xtr, device=DEV); ytr_t = torch.tensor(ytr, device=DEV).view(-1, 1)
    Xva_t = torch.tensor(Xva, device=DEV); yva_t = torch.tensor(yva, device=DEV).view(-1, 1)
    g = torch.Generator(device=DEV).manual_seed(0)
    Xa = torch.cat([Xtr_t, Xtr_t + torch.randn(Xtr_t.shape, generator=g, device=DEV) * 1e-2], 0)
    ya = torch.cat([ytr_t, ytr_t], 0)
    best = dict(v=float("inf"), st=None)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Xa), device=DEV)
        for i in range(0, len(Xa), 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            loss = mse(torch.sigmoid(net(Xa[idx])), ya[idx])
            loss.backward(); torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step()
        sch.step()
        net.eval()
        with torch.no_grad():
            v = float(mse(torch.sigmoid(net(Xva_t)), yva_t))
        if v < best["v"]:
            best = dict(v=v, st={k: t.detach().clone() for k, t in net.state_dict().items()})
    if best["st"] is not None:
        net.load_state_dict(best["st"])
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(torch.tensor(Xva_t, device=DEV))).cpu().numpy().ravel()


def predict(net, X):
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(torch.tensor(X, device=DEV))).cpu().numpy().ravel()


def load_source(name):
    """返回 (X2, y, ids)：两通道原始曲线 + 容量标签。"""
    if name == "aoc23":
        X, y, i = P.load_dataset("AOC23", T=1537, verbose=False); return X, y, i
    if name == "aoc15":
        X, y, i = P.load_dataset("AOC15rel", T=835, verbose=False); return X, y, i
    if name == "aoc23ids":
        # 用 AOC23/data 里带 cell id 的版本（与 *_data_id 行对齐），保证逐电芯归一化
        parts = []
        for sp in ("train", "valid", "test"):
            d = os.path.join(ROOT, "AOC23/data", f"{sp}_data")
            idf = os.path.join(ROOT, "AOC23/data", f"{sp}_data_id")
            df = pd.read_csv(d, header=None)
            ids_ = pd.read_csv(idf, header=None).iloc[:, 0].astype(str).to_numpy()
            L = (df.shape[1] - 1) // 2
            X = df.iloc[:, :2 * L].to_numpy(np.float32).reshape(-1, 2, L)
            y = df.iloc[:, 2 * L].to_numpy(np.float32)
            n = min(len(X), len(ids_))
            parts.append((X[-n:], y[-n:], ids_[-n:]))
        X = np.concatenate([p[0] for p in parts], 0)
        y = np.concatenate([p[1] for p in parts], 0)
        i = np.concatenate([p[2] for p in parts], 0)
        return X, y, i
    if name == "relib":
        d = np.load(os.path.join(ROOT, "retired_raw/relib_clean_full.npz"), allow_pickle=True)
        return d["X"], d["y"], d["ids"]
    if name == "aoc23clean":
        # 同学清洗后的 AOC23（c2_cv50，1553 芯）
        kept = set(open(os.path.join(ROOT,
            "数据集调整/extracted/frozen_manifests_aoc23_c2_cv50_v1/manifests/kept_cells_c2_cv50.txt"),
            encoding="utf-8").read().split())
        X, y, i = load_source("aoc23ids")
        m = np.isin(i, list(kept))
        return X[m], y[m], i[m]
    if name == "lsd":
        X, y, i = P.load_dataset("RETIRED", T=835, verbose=False); return X[:, :2, :], y, i
    if name == "xjtu":
        import importlib.util
        spec = importlib.util.spec_from_file_location("tx", os.path.join(HERE, "train_xjtu.py"))
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        return m.load_xjtu()
    if name == "calce":
        from train_two import load
        return load(os.path.join(ROOT, "06_calce/data_cs2_2cells"), 1000)
    raise SystemExit("unknown source " + name)


def pretrain(epochs=12, source="aoc23", max_n=0):
    """source 可以是 aoc23 / aoc15 / lsd / xjtu / calce / both。"""
    parts = []
    if source in ("lsd", "xjtu", "calce", "aoc23ids", "aoc23clean", "relib"):
        Xs, ys, isx = load_source(source)
        n = min(len(ys), 12000)
        Xs, ys, isx = Xs[:n], ys[:n], isx[:n]
        S = prep(Xs, isx)
        parts.append((S, (ys - ys.min()) / (ys.max() - ys.min())))
    if source == "multi":
        for nm in ("aoc23", "lsd", "xjtu", "calce"):
            Xs, ys, isx = load_source(nm)
            n = min(len(ys), 8000)
            Xs, ys, isx = Xs[:n], ys[:n], isx[:n]
            S = prep(Xs, isx)
            parts.append((S, (ys - ys.min()) / (ys.max() - ys.min())))
            print(f"  并入 {nm}: {n} 窗", flush=True)
    if source == "both":
        for nm in ("aoc23", "aoc15"):
            Xs, ys, isx = load_source(nm)
            n = min(len(ys), max_n or 8000)
            Xs, ys, isx = Xs[:n], ys[:n], isx[:n]
            S = prep(Xs, isx)
            parts.append((S, (ys - ys.min()) / (ys.max() - ys.min())))
    if source == "aoc23":
        Xb, yb, ib = P.load_dataset("AOC23", T=1537, verbose=False)
        n = max_n or 12000
        Xb, yb, ib = Xb[:n], yb[:n], ib[:n]
        B = prep(Xb, ib)
        parts.append((B, (yb - yb.min()) / (yb.max() - yb.min())))
    if source == "aoc15":
        Xa, ya, ia = P.load_dataset("AOC15rel", T=835, verbose=False)
        Xa, ya, ia = Xa[:12000], ya[:12000], ia[:12000]
        A = prep(Xa, ia)
        parts.append((A, (ya - ya.min()) / (ya.max() - ya.min())))
    X = np.concatenate([p[0] for p in parts], 0)
    y = np.concatenate([p[1] for p in parts], 0).astype(np.float32)
    net = Paper2DCNN(seq_len=L, n_ch=4, dropout=0.1).to(DEV)
    fit(net, X, y, X[:2000], y[:2000], epochs=epochs, seed=0)
    st = {k: v.detach().clone() for k, v in net.state_dict().items()}
    torch.save(st, os.path.join(ROOT, "05/results/final/pretrain_{}{}_4ch.pt".format(
        source, "" if not max_n else f"_n{max_n}")))
    print(f"预训练完成（source={source}），权重已保存", flush=True)
    return st


def load_target(name):
    if name == "calce":
        from train_two import load
        X, y, ids = load(os.path.join(ROOT, "06_calce/data_cs2_2cells"), 1000)
    elif name == "aoc15":
        X, y, ids = P.load_dataset("AOC15rel", T=835, verbose=False)
    elif name == "lsd":
        X, y, ids = P.load_dataset("RETIRED", T=835, verbose=False)
        X = X[:, :2, :]
    elif name.startswith("relibbin:"):
        b = name.split(":", 1)[1]
        d = np.load(os.path.join(ROOT, f"retired_raw/relib_clean_bin_{b}.npz"), allow_pickle=True)
        return d["X"], d["y"], d["ids"]
    elif name == "relib":
        d = np.load(os.path.join(ROOT, "retired_raw/relib_full.npz"), allow_pickle=True)
        return d["X"], d["y"], d["ids"]
    elif name == "uconn":
        d = np.load(os.path.join(ROOT, "retired_raw/uconn_all.npz"), allow_pickle=True)
        return d["X"], d["y"], d["ids"]
    elif name == "xjtu":
        import importlib.util
        spec = importlib.util.spec_from_file_location("tx", os.path.join(HERE, "train_xjtu.py"))
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        X, y, ids = m.load_xjtu()
    else:
        raise SystemExit("unknown target")
    keep = y > 0.05
    return X[keep], y[keep], ids[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="calce")
    ap.add_argument("--pretrain-samples", type=int, default=0, help="源域只用 N 个窗口预训练（0=默认 12000）")
    ap.add_argument("--pretrain-source", default="aoc23", choices=["aoc23", "aoc23ids", "aoc23clean", "aoc15", "both", "lsd", "xjtu", "calce", "multi", "relib"])
    ap.add_argument("--train-samples", type=int, default=0, help="只用 N 个训练样本（CALCE 少样本：N 个循环）")
    ap.add_argument("--train-cells", type=int, default=0, help="只用 N 块电芯训练（few-shot）")
    ap.add_argument("--flip", action="store_true", help="把放电曲线反转成与充电同向")
    ap.add_argument("--split-mode", default="loso", choices=["loso","cycle"], help="cycle：两芯混合、按循环 80/10/10 切")
    ap.add_argument("--max-folds", type=int, default=0, help="只取 N 块电芯做测试折（0 = 全部）")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--pretrain-epochs", type=int, default=12)
    ap.add_argument("--finetune-epochs", type=int, default=8)
    ap.add_argument("--scratch-epochs", type=int, default=25)
    ap.add_argument("--out", default=os.path.join(ROOT, "05/results/final/transfer_e1.csv"))
    a = ap.parse_args()

    ckpt = os.path.join(ROOT, "05/results/final/pretrain_{}{}_4ch.pt".format(
        a.pretrain_source, "" if not a.pretrain_samples else f"_n{a.pretrain_samples}"))
    if os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=DEV)
        print("复用已保存的预训练权重", flush=True)
    else:
        st = pretrain(a.pretrain_epochs, a.pretrain_source, a.pretrain_samples)

    X, y, ids = load_target(a.target)
    if a.flip:
        X = X[:, :, ::-1].copy()
        print("已把曲线方向反转（放电 → 充电）", flush=True)
    X4 = prep(X, ids)
    print(f"{a.target}: {len(y)} 样本，{len(np.unique(ids))} 芯，"
          f"容量 {y.min():.2f}–{y.max():.2f} Ah", flush=True)

    rows = []
    if a.split_mode == "cycle":
        for seed in a.seeds:
            rr = np.random.default_rng(seed)
            idx = rr.permutation(len(y))
            n_tr = int(0.8 * len(y)); n_va = int(0.1 * len(y))
            m_tr = np.zeros(len(y), bool); m_tr[idx[:n_tr]] = True
            m_va = np.zeros(len(y), bool); m_va[idx[n_tr:n_tr + n_va]] = True
            m_te = np.zeros(len(y), bool); m_te[idx[n_tr + n_va:]] = True
            if a.train_samples and m_tr.sum() > a.train_samples:
                keep = rr.choice(np.where(m_tr)[0], a.train_samples, replace=False)
                m_tr = np.zeros(len(y), bool); m_tr[keep] = True
            ylo, yhi = float(y[m_tr].min()), float(y[m_tr].max())
            ytr = ((y[m_tr] - ylo) / (yhi - ylo)).astype(np.float32)
            yva = ((y[m_va] - ylo) / (yhi - ylo)).astype(np.float32)
            for mode in ("scratch", "finetune", "headonly"):
                net = Paper2DCNN(seq_len=L, n_ch=4, dropout=0.1).to(DEV)
                if mode != "scratch":
                    net.load_state_dict(st)
                if mode == "headonly":
                    for pname, prm in net.named_parameters():
                        prm.requires_grad = "fc" in pname
                ep = a.scratch_epochs if mode == "scratch" else a.finetune_epochs
                fit(net, X4[m_tr], ytr, X4[m_va], yva, epochs=ep, seed=seed)
                p = predict(net, X4[m_te]) * (yhi - ylo) + ylo
                rmse = float(np.sqrt(np.mean((p - y[m_te]) ** 2)))
                mae = float(np.mean(np.abs(p - y[m_te])))
                mape = float(np.mean(np.abs(p - y[m_te]) / np.maximum(y[m_te], 1e-6)) * 100)
                rows.append(dict(seed=seed, fold="cycle80", mode=mode, rmse=rmse, mae=mae, mape=mape))
                print(f"  seed {seed} cycle80 {mode:9s} n_train={int(m_tr.sum())} MAPE={mape:.2f}%", flush=True)
        import pandas as pd
        d = pd.DataFrame(rows)
        print(d.groupby("mode")[["rmse", "mae", "mape"]].mean().round(3).to_string())
        d.to_csv(a.out, index=False)
        return

    for seed in a.seeds:
        cells = np.unique(ids)
        if a.max_folds:
            cnt = {c: int((ids == c).sum()) for c in cells}
            pool = np.array([c for c in cells if cnt[c] >= 10])
            rr = np.random.default_rng(1000 + seed)
            cells = np.sort(rr.choice(pool, min(a.max_folds, len(pool)), replace=False))
        perm = np.random.default_rng(seed).permutation(len(cells))
        n_val = max(1, int(0.15 * len(cells)))
        # 目标域很小：留一芯做测试，其余按 85/15 划分
        for test_c in cells:
            m_te = ids == test_c
            rest = np.unique(ids[~m_te])
            v = set(rest[perm[:n_val]]) if len(rest) > 1 else set()
            m_va = np.array([c in v for c in ids])
            m_tr = (~m_te) & (~m_va)
            if a.train_cells:
                tr_cells = np.unique(ids[m_tr])
                rr = np.random.default_rng(seed)
                keep = set(rr.choice(tr_cells, min(a.train_cells, len(tr_cells)), replace=False))
                m_tr = m_tr & np.array([c in keep for c in ids])
            if a.train_samples and m_tr.sum() > a.train_samples:
                idx_tr = np.where(m_tr)[0]
                rr2 = np.random.default_rng(seed)
                keep_s = rr2.choice(idx_tr, a.train_samples, replace=False)
                m_tr = np.zeros_like(m_tr); m_tr[keep_s] = True
            if m_tr.sum() < 10 or m_te.sum() < 10:
                continue
            # 验证集：若按电芯切不出来（目标域只有 1 个其他电芯），从训练样本里随机留 15%
            if m_va.sum() == 0:
                idx_tr = np.where(m_tr)[0]
                rr3 = np.random.default_rng(seed + 7)
                nv = max(5, int(0.15 * len(idx_tr)))
                va_idx = rr3.choice(idx_tr, nv, replace=False)
                m_va = np.zeros_like(m_tr); m_va[va_idx] = True
                m_tr = m_tr & (~m_va)
            ylo, yhi = float(y[m_tr].min()), float(y[m_tr].max())
            ytr = ((y[m_tr] - ylo) / (yhi - ylo)).astype(np.float32)
            yva = ((y[m_va] - ylo) / (yhi - ylo)).astype(np.float32) if m_va.sum() else ytr[:5]
            Xva = X4[m_va] if m_va.sum() else X4[m_tr][:5]
            for mode in ("scratch", "finetune", "headonly"):
                net = Paper2DCNN(seq_len=L, n_ch=4, dropout=0.1).to(DEV)
                if mode != "scratch":
                    net.load_state_dict(st)
                if mode == "headonly":
                    for pname, prm in net.named_parameters():
                        prm.requires_grad = "fc" in pname
                ep = a.scratch_epochs if mode == "scratch" else a.finetune_epochs
                fit(net, X4[m_tr], ytr, Xva, yva, epochs=ep, seed=seed,
                    freeze_backbone=(mode == "headonly"))
                p = predict(net, X4[m_te]) * (yhi - ylo) + ylo
                rmse = float(np.sqrt(np.mean((p - y[m_te]) ** 2)))
                mae = float(np.mean(np.abs(p - y[m_te])))
                mape = float(np.mean(np.abs(p - y[m_te]) / np.maximum(y[m_te], 1e-6)) * 100)
                rows.append(dict(seed=seed, fold=f"test@{test_c}", mode=mode,
                                 rmse=rmse, mae=mae, mape=mape))
                print(f"  seed {seed} {test_c} {mode:9s} RMSE={rmse:.4f} MAPE={mape:.2f}%", flush=True)
    import pandas as pd
    d = pd.DataFrame(rows)
    print("\n=== 汇总 ===")
    print(d.groupby("mode")[["rmse", "mae", "mape"]].agg(["mean", "count"]).round(4).to_string())
    d.to_csv(a.out, index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
