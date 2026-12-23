"""Paper B - shared data protocol for the ReLiB-100k-style benchmark.

Reference: Liu et al., "ReLiB-100k: a real-world 100k-scale dataset and
comprehensive benchmark for capacity estimation of retired lithium-ion
batteries", Data Mining and Knowledge Discovery 40:40 (2026).

Their protocol (Sect. 3.2, 4.1):
  * input  X in R^{2 x T}:  channel 0 = voltage, channel 1 = current/charge
  * target y: full-charge capacity (FCC) measured on the following CC discharge
  * charging curves downsampled to a uniform T = 512 points
  * 8 : 1 : 1 train / valid / test split, three random seeds (42, 418, 621),
    results averaged over the three runs
  * metrics: MSE (loss), RMSE, MAE, MAPE

Adaptation to the datasets available here
----------------------------------------
1.  **Cell-level grouping.**  In AOC15 the public split puts ~15 recording
    segments of the *same* cell into different splits (this project's 00/ round
    documented the resulting leakage).  ReLiB-100k has one cycle per cell, so
    their random split is a cell-level split by construction.  To reproduce that
    property we split **by cell**, which is stricter than the published AOC15
    split and is the honest analogue.
2.  **T = 512.**  Every source is resampled to exactly 512 points per channel,
    as in the paper.  Downsampling is linear interpolation on a uniform grid,
    identical for every model.
3.  **One sample per cell.**  ReLiB-100k uses a single charge-discharge cycle
    per cell.  AOC15 segments can be subsampled to one segment per cell, which
    makes the two datasets directly comparable; both variants are supported
    (`--per-cell 1` or `--per-cell all`).
4.  **Units.**  Labels are kept in physical Ah, and the paper-unit conversion is
    reported alongside, using this project's per-dataset factor (never the
    hard-coded 11.4666 -- see HANDOFF.md Sec. 1.2).
"""

import os
import sys
import json
import hashlib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "00"))

T_UNIFORM = 512
SEEDS = (42, 418, 621)          # the paper's three split seeds

DATASETS = {
    # name -> (directory, window length L, cell id source, unit factor)
    "AOC15rel": ("00/data/AOC15_full_rel", 835, "id_file"),
    "AOC15official": ("00/data/AOC15", 835, "id_file"),
    "AOC23": ("00/data/AOC23", 1537, "id_file"),  # 3075 cols = 2*1537 + label
    "RETIRED": ("external/data", 835, "samples.csv"),  # 3 channels: V, Q, temp
    # 论文式窗口（05/src/build_paper_windows.py 生成）：
    # 每条曲线等分成 si 个区间、每个区间取一个随机起点再取 r·L=835 点
    "paper_si1": ("00/data/paper_si1", 835, "id_file"),
    "paper_si3": ("00/data/paper_si3", 835, "id_file"),
    "paper_si5": ("00/data/paper_si5", 835, "id_file"),
    "paper_si3_nopad": ("00/data/paper_si3_nopad", 835, "id_file"),
    # 固定电压区间切窗（05/src/build_vfix_windows.py）：每芯 1 段，覆盖同一段电压
    "vfix_time": ("00/data/vfix_time", 835, "id_file"),
    "vfix_ica": ("00/data/vfix_ica", 256, "id_file"),
    # 多区间（05/src/build_vfix_windows.py --v-lo/--v-hi）
    "vfix_a": ("00/data/vfix_a", 256, "id_file"),   # [3.30, 3.55]
    "vfix_b": ("00/data/vfix_b", 256, "id_file"),   # [3.35, 3.60]
    "vfix_c": ("00/data/vfix_c", 256, "id_file"),   # [3.40, 3.62]
    "paper_si5_nopad": ("00/data/paper_si5_nopad", 835, "id_file"),
    "paper_si10_nopad": ("00/data/paper_si10_nopad", 835, "id_file"),
}

UNIT_FACTOR = {           # paper_units = physical_Ah * factor
    "AOC15rel": 2.7465,   # 11.4666 / 4.1750   (AOC15 label span)
    "AOC15official": 2.7465,
    "AOC23": 11.4666,     # AOC23 label span is 11.4666 (the official code hard-codes this for ALL datasets -- wrong for AOC15 and RETIRED)
    "RETIRED": 10.0621,   # 11.4666 / 1.1396   (this dataset's span)
    "paper_si1": 2.7465, "paper_si3": 2.7465,
    "paper_si5": 2.7465, "paper_si3_nopad": 2.7465,
    "paper_si5_nopad": 2.7465, "paper_si10_nopad": 2.7465,
    "vfix_time": 2.7465, "vfix_ica": 2.7465,
    "vfix_a": 2.7465, "vfix_b": 2.7465, "vfix_c": 2.7465,
}


def ds_dir(name):
    return os.path.join(ROOT, DATASETS[name][0])


# ----------------------------------------------------------------------
def read_split(path, L, n_ch=2):
    """read one of the `*_data` files -> (X (n,n_ch,L), y (n,))

    Layout is `[ch0 x L, ch1 x L, ..., chK x L, label]`, so the column count is
    `n_ch*L + 1`.  (Do NOT infer L from the column count: many column counts
    satisfy that equation for more than one (n_ch, L) pair, e.g. 2505 columns is
    both 2*1252+1 and 3*835-1.  L is a property of the dataset, so it is
    declared in DATASETS and only the channel count is inferred here.)
    """
    df = pd.read_csv(path, header=None, encoding="utf-8")
    ncol = df.shape[1]
    wave = ncol - 1
    if wave % L != 0:
        raise ValueError(f"{path}: {wave} waveform columns is not a multiple of "
                         f"L={L} (from DATASETS)")
    n_ch = wave // L
    if n_ch not in (2, 3, 4):
        raise ValueError(f"{path}: inferred n_ch={n_ch}, expected 2-4")
    X = df.iloc[:, :-1].to_numpy(dtype=np.float32).reshape(-1, n_ch, L)
    y = df.iloc[:, -1].to_numpy(dtype=np.float32)
    return X, y


def _has_id_layout(path, L):
    """does this `*_data_id` file really end with a cell-id column?"""
    try:
        n = pd.read_csv(path, header=None, nrows=1, encoding="utf-8").shape[1]
    except Exception:
        return False
    return n == 2 * L + 2


def read_split_with_ids(path, L):
    """read a `*_data_id` file -> (X, y, cell_ids).

    This project's 00/ round wrote the cell id as an EXTRA trailing column, so a
    `*_data_id` file has 2L + 2 columns: 2L waveform values, the label, then the
    cell id.  We use that instead of re-deriving the id from the file name, and
    it is what makes a leakage-free *cell-level* split possible at all.
    """
    df = pd.read_csv(path, header=None, encoding="utf-8")
    if df.shape[1] != 2 * L + 2:
        raise ValueError(f"{path}: expected {2*L+2} columns, got {df.shape[1]}")
    X = df.iloc[:, :2 * L].to_numpy(dtype=np.float32).reshape(-1, 2, L)
    y = df.iloc[:, 2 * L].to_numpy(dtype=np.float32)
    ids = df.iloc[:, 2 * L + 1].to_numpy()
    ids = np.array([f"c{int(v)}" if float(v).is_integer() else f"c{v}" for v in ids])
    return X, y, ids


def resample(X, T=T_UNIFORM):
    """linear-interpolation resample of the time axis to T points per channel"""
    n, c, L = X.shape
    if L == T:
        return X
    src = np.linspace(0.0, 1.0, L)
    dst = np.linspace(0.0, 1.0, T)
    out = np.empty((n, c, T), dtype=np.float32)
    for i in range(c):
        # vectorised per channel
        idx = np.clip(np.searchsorted(src, dst), 1, L - 1)
        w = ((dst - src[idx - 1]) / (src[idx] - src[idx - 1])).astype(np.float32)
        out[:, i] = X[:, i, idx - 1] * (1 - w) + X[:, i, idx] * w
    return out


def segment_cell_id(name):
    """AOC segment files are named <cell>_<segment>.csv; the cell part is the id."""
    base = os.path.basename(name)
    stem = base.split(".")[0]
    return stem.split("_")[0]


def read_cellid_sidecar(path):
    """read a `*_cellid.txt` sidecar (one cell id per data row)"""
    with open(path) as f:
        return np.array([ln.strip() for ln in f if ln.strip()])


def load_dataset(name, T=T_UNIFORM, per_cell=None, verbose=True):
    """Load a dataset as (X, y, cell_ids) with the benchmark's uniform length.

    The three source splits (train/valid/test of the published split) are POOLED
    first; the caller then re-splits by cell.  This is deliberate: the published
    AOC15/AOC23 splits place different recording segments of the same physical
    cell in different splits, so they cannot be used as published for a
    cell-level benchmark (see HANDOFF.md Sec. 1.4).

    per_cell: None -> keep every segment; 1 -> keep one segment per cell.
    """
    d, L, idmode = DATASETS[name]
    d = os.path.join(ROOT, d)
    parts, ys, ids = [], [], []

    if idmode == "samples.csv":
        # external/RETIRED: make_splits.py wrote each split by iterating
        # samples.csv filtered to the battery ids of that split (split.json),
        # so the row order of {split}_data mirrors that filtered order exactly.
        sm = pd.read_csv(os.path.join(d, "samples.csv"))
        with open(os.path.join(d, "split.json")) as f:
            sp = json.load(f)
        for split in ("train", "valid", "test"):
            p = os.path.join(d, f"{split}_data")
            if not os.path.exists(p) or split not in sp:
                continue
            # 2505 columns = 3 channels x 835 + label (voltage, charge, temperature)
            X, y = read_split(p, L)
            sub = sm[sm["battery_id"].isin(sp[split])]
            if len(sub) != len(y):
                raise SystemExit(f"{name}: row-count mismatch for {split}: "
                                 f"{len(sub)} metadata rows vs {len(y)} data rows")
            if len(y) and not np.allclose(sub["label"].to_numpy(dtype=float), y,
                                          atol=1e-3):
                raise SystemExit(f"{name}: label mismatch for {split}; refusing to "
                                 f"guess the row alignment")
            parts.append(X); ys.append(y)
            ids.extend([f"b{int(b)}" for b in sub["battery_id"].to_numpy()])
        if not parts:
            raise SystemExit(f"{name}: no splits found in {d}")
    else:
        for split in ("train", "valid", "test"):
            pid = os.path.join(d, f"{split}_data_id")
            pcid = os.path.join(d, f"{split}_cellid.txt")
            p = os.path.join(d, f"{split}_data")
            if os.path.exists(pid) and _has_id_layout(pid, L):
                X, y, cid = read_split_with_ids(pid, L)
            elif os.path.exists(p):
                X, y = read_split(p, L)
                if os.path.exists(pcid):
                    cid = read_cellid_sidecar(pcid)
                    if len(cid) != len(y):
                        raise SystemExit(f"{pcid}: {len(cid)} ids vs {len(y)} rows")
                else:
                    cid = np.array([f"{split}_{i}" for i in range(len(y))])
                    if verbose:
                        print(f"  ! {name}/{split}: no cell ids available, "
                              f"falling back to per-segment ids (splits will then "
                              f"NOT be leakage-free at cell level)")
            else:
                continue
            parts.append(X); ys.append(y); ids.extend(cid.tolist())

    X = np.concatenate(parts, 0)
    y = np.concatenate(ys, 0)
    ids = np.array(ids)

    if verbose:
        print(f"{name}: {X.shape} labels {y.min():.4f}..{y.max():.4f} "
              f"segments {len(y)} cells {len(set(ids.tolist()))}")

    if per_cell == 1:
        rng = np.random.default_rng(0)
        keep = []
        for cid in pd.unique(ids):
            w = np.where(ids == cid)[0]
            keep.append(int(rng.choice(w)))
        keep = np.sort(np.array(keep))
        X, y, ids = X[keep], y[keep], ids[keep]
        if verbose:
            print(f"  -> one segment per cell: {X.shape}")

    X = resample(X, T)
    return X, y, ids


def cell_level_split(ids, y, seed, ratio=(0.8, 0.1, 0.1)):
    """8:1:1 split by CELL, matching ReLiB-100k's one-cycle-per-cell property"""
    uniq = np.array(sorted(set(ids.tolist())))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    n = len(uniq)
    n_tr = int(round(ratio[0] * n))
    n_va = int(round(ratio[1] * n))
    tr = set(uniq[perm[:n_tr]].tolist())
    va = set(uniq[perm[n_tr:n_tr + n_va]].tolist())
    te = set(uniq[perm[n_tr + n_va:]].tolist())
    itr = np.array([i for i, c in enumerate(ids) if c in tr])
    iva = np.array([i for i, c in enumerate(ids) if c in va])
    ite = np.array([i for i, c in enumerate(ids) if c in te])
    return itr, iva, ite


def standardise_X(Xtr, Xva, Xte, per_channel=True):
    """per-channel min-max scaling fitted on the TRAIN split only.

    Same convention as 01/src/train.py and 03/src/common.py, so the numbers stay
    comparable with the rest of the project.
    """
    if per_channel:
        lo = Xtr.min(axis=(0, 2), keepdims=True)
        hi = Xtr.max(axis=(0, 2), keepdims=True)
    else:
        lo = Xtr.min()
        hi = Xtr.max()
    rng = np.where(hi - lo < 1e-12, 1.0, hi - lo)
    return (Xtr - lo) / rng, (Xva - lo) / rng, (Xte - lo) / rng


def norm_labels(ytr, yva, yte):
    ylo, yhi = float(ytr.min()), float(ytr.max())
    ys = yhi - ylo if yhi - ylo > 1e-12 else 1.0
    return (ytr - ylo) / ys, (yva - ylo) / ys, (yte - ylo) / ys, ylo, ys


def metrics(y, yhat, y_scale_factor=1.0):
    """RMSE / MAE / MAPE, plus the same errors in paper units."""
    e = np.asarray(yhat) - np.asarray(y)
    rmse = float(np.sqrt(np.mean(e ** 2)))
    mae = float(np.mean(np.abs(e)))
    mape = float(np.mean(np.abs(e) / np.abs(y))) * 100.0
    return dict(rmse=rmse, mae=mae, mape=mape, mse=float(np.mean(e ** 2)),
                rmse_paperU=rmse * y_scale_factor,
                mae_paperU=mae * y_scale_factor, n=len(y))

# ----------------------------------------------------------------------
# 额外输入通道（批次 2 用）：IC(dQ/dV) 与 GAF
# ----------------------------------------------------------------------
def ic_channel(X, smooth=9, eps=1e-4):
    """把 (n,2,L) 的 [电压, 电量] 扩成 (n,3,L)，第 3 通道是 dQ/dV。

    IC（incremental capacity）曲线是电池老化最常用的物理特征：平台区电压几乎不变，
    所以 dQ/dV 在那里会出现尖峰，尖峰位置/高度随老化移动。这里用
    `log1p(|dQ/dV|)` 压掉尖峰的长尾，再做滑动平均去噪。
    """
    V, Q = X[:, 0, :], X[:, 1, :]
    dV = np.diff(V, axis=1)
    dQ = np.diff(Q, axis=1)
    ic = np.log1p(np.abs(dQ) / (np.abs(dV) + eps))
    ic = np.concatenate([ic, ic[:, -1:]], axis=1)          # 补到 L
    if smooth > 1:
        k = np.ones(smooth) / smooth
        ic = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 1, ic)
    return np.concatenate([X, ic[:, None, :]], axis=1)


def gaf_channels(X, lags=(1, 10, 40), ch=1):
    """GAF（Gramian angular field）沿固定滞后的切片，作为额外通道。

    真正的 GAF 是 L×L 的图像；这里取 `cos(phi_t + phi_{t+k})`（GASF 的第 k 条对角线）
    作为长度 L 的通道，既保留了"自相似"的物理含义，又不用改 2D-CNN 的输入管线。
    电量通道先按窗口归一化到 [-1, 1] 再取 arccos。
    """
    s = X[:, ch, :]
    lo = s.min(axis=1, keepdims=True)
    hi = s.max(axis=1, keepdims=True)
    s = 2 * (s - lo) / (hi - lo + 1e-9) - 1
    phi = np.arccos(np.clip(s, -1, 1))
    outs = []
    for k in lags:
        k = max(1, min(int(k), phi.shape[1] - 1))
        g = np.cos(phi[:, :-k] + phi[:, k:])
        g = np.concatenate([g, np.repeat(g[:, -1:], k, axis=1)], axis=1)
        outs.append(g[:, None, :])
    return np.concatenate([X] + outs, axis=1)


def shuffle_extra(X, n_extra):
    """匹配对照：把新增的 n_extra 个通道**跨样本**打乱。

    分布完全一样（同样的通道、同样的边缘分布），但与标签的对应关系被破坏。
    如果加真通道的收益 ≈ 加打乱通道的收益，那收益就来自"多了参数/多了通道"，
    而不是来自信息——这是 `03/` 轮学到的教训。
    """
    X = X.copy()
    n = X.shape[0]
    perm = np.random.default_rng(0).permutation(n)
    for c in range(X.shape[1] - n_extra, X.shape[1]):
        X[:, c, :] = X[perm, c, :]
    return X

# ----------------------------------------------------------------------
# 物理化输入变换（导师建议的方向）：让 V 和 Q 的关系更接近电化学机理
# ----------------------------------------------------------------------
def _savgol(a, win=21, poly=3):
    from scipy.signal import savgol_filter
    if a.shape[1] < win:
        win = a.shape[1] // 2 * 2 + 1
    return savgol_filter(a, win, poly, axis=1)


def ic_sg(X, win=21, poly=3):
    """ICA（dQ/dV），用 Savitzky–Golay 平滑后再求导。

    比起"逐点差分再滑动平均"，先对 Q 和 V 各自做多项式平滑再求比值，
    对传感器噪声稳得多——这是电化学里提取 IC 曲线的标准做法。
    """
    V, Q = X[:, 0, :], X[:, 1, :]
    Vs, Qs = _savgol(V, win, poly), _savgol(Q, win, poly)
    dQ = np.gradient(Qs, axis=1)
    dV = np.gradient(Vs, axis=1)
    ic = np.log1p(np.abs(dQ) / (np.abs(dV) + 1e-4))
    return np.concatenate([X, ic[:, None, :]], axis=1)


def dva(X, win=21, poly=3):
    """DVA（dV/dQ）：峰值位置反映正负极化学计量比的偏移（LLI/LAM 诊断）。

    与 ICA 是倒数关系，但对"平台区"更稳：LFP 的平台里 dV 很小、dQ 很大，
    dV/dQ 不会像 dQ/dV 那样爆掉。
    """
    V, Q = X[:, 0, :], X[:, 1, :]
    Vs, Qs = _savgol(V, win, poly), _savgol(Q, win, poly)
    dQ = np.gradient(Qs, axis=1)
    dV = np.gradient(Vs, axis=1)
    dv = np.log1p(np.abs(dV) / (np.abs(dQ) + 1e-3) * 20.0)
    return np.concatenate([X, dv[:, None, :]], axis=1)


def vgrid(X, n=256, v_lo=3.00, v_hi=3.66, win=21, poly=3):
    """把每个窗口**重采样到固定的电压坐标**，得到 ICA 图。

    返回 3 个通道（长度 n）：
      ch0 = Q(V) / span   该电压点上的累计电量（按窗口跨度归一）
      ch1 = dQ/dV         在该电压点上的 IC 值
      ch2 = mask          这个电压点是否落在窗口覆盖范围内（1/0）

    ⚠️ 关键区别：原来的输入是"按采样点排序"，不同窗口的第 k 个点对应不同电压；
    这里第 k 个点**永远对应同一个电压**，所以不同窗口可以直接比较，而"覆盖了
    哪段电压"由 mask 通道显式给出。
    """
    V, Q = X[:, 0, :], X[:, 1, :]
    Vs, Qs = _savgol(V, win, poly), _savgol(Q, win, poly)
    span = np.maximum(Q.max(1) - Q.min(1), 1e-3)
    grid = np.linspace(v_lo, v_hi, n)
    out = np.zeros((len(X), 3, n), dtype=np.float32)
    for i in range(len(X)):
        v, q = Vs[i], Qs[i]
        lo, hi = float(v.min()), float(v.max())
        inside = (grid >= lo) & (grid <= hi)
        if inside.sum() >= 2:
            qi = np.interp(grid[inside], v, q)
            # 归一化到窗口起点，再除以跨度
            out[i, 0, inside] = (qi - q[0]) / span[i]
            out[i, 2, inside] = 1.0
            # dQ/dV：在电压网格上做中心差分（网格均匀，尺度一致）
            icv = np.gradient(qi, grid[inside])
            out[i, 1, inside] = np.log1p(np.abs(icv))
        out[i, 0] = np.clip(out[i, 0], -2, 2)
    return out

def add_scalars(X, which="cov"):
    """把"窗口覆盖了曲线哪一段"等标量做成**常数通道**（沿时间广播）。

    动机：特征重要性里 span_Ah / V_at_10pct 排前两名，说明"覆盖区间"是最强的信号；
    但 CNN 需要自己从 V、Q 里算 max−min、起点电压，未必学得准。
    这里把这些标量显式地喂进去（每通道一条水平线），让第一层直接可用。
    """
    V, Q = X[:, 0, :], X[:, 1, :]
    span = Q.max(1) - Q.min(1)
    v0, v1 = V[:, 0], V[:, -1]
    dv = V.max(1) - V.min(1)
    feats = {
        "cov": [span / 12.0, v0 / 3.6, v1 / 3.6, dv / 0.7],
        "shape": [V.std(1) / 0.15, np.abs(np.gradient(Q, axis=1)).std(1) / 0.02],
    }
    use = []
    for k in (("cov", "shape") if which == "all" else (which,)):
        use += feats[k]
    chans = [x[:, None, None].repeat(X.shape[2], axis=2) for x in use]
    return np.concatenate([X] + chans, axis=1).astype(np.float32)

# ----------------------------------------------------------------------
# 三篇文献的物理差分（2026-11-11）
# ----------------------------------------------------------------------
def _gauss(a, sigma=10.0):
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(a, sigma=sigma, axis=1, mode="nearest")


def gauss_ic(X, sigma=10.0, with_dv=False):
    """Energies 2025, 18, 5450（Wang et al.）的做法：
    对 V、Q 先做**高斯平滑（σ=10）**，再求 IC = dQ/dV；可选再加 DV = dV/dQ。
    """
    V, Q = X[:, 0, :], X[:, 1, :]
    Vs, Qs = _gauss(V, sigma), _gauss(Q, sigma)
    dQ = np.gradient(Qs, axis=1)
    dV = np.gradient(Vs, axis=1)
    ic = np.log1p(np.abs(dQ) / (np.abs(dV) + 1e-4))
    if not with_dv:
        return np.concatenate([X, ic[:, None, :]], axis=1)
    dv = np.log1p(np.abs(dV) / (np.abs(dQ) + 1e-3) * 20.0)
    return np.concatenate([X, ic[:, None, :], dv[:, None, :]], axis=1)


def charge_domain(X, n=256, sigma=10.0):
    """arXiv 2502.19586（Zhou et al.）的核心：**以电荷为自变量**。

    把每个窗口重采样到 u = (Q − Q0)/span ∈ [0,1] 的均匀网格，
    通道 = [V(u), dV/du]。这样不同窗口的横轴都是"充了多少比例的电"，
    与充电电流/时长无关——正是原文 VIC/VDV 的出发点。
    """
    V, Q = X[:, 0, :], X[:, 1, :]
    Vs, Qs = _gauss(V, sigma), _gauss(Q, sigma)
    span = np.maximum(Qs.max(1) - Qs.min(1), 1e-6)
    u = (Qs - Qs[:, :1]) / span[:, None]           # (n, L) 单调 0..1
    grid = np.linspace(0, 1, n)
    out = np.zeros((len(X), 2, n), dtype=np.float32)
    for i in range(n and len(X)):
        ui = u[i]
        # 去掉重复的 u（平台段 u 可能不变）
        keep = np.concatenate([[True], np.diff(ui) > 1e-9])
        out[i, 0] = np.interp(grid, ui[keep], Vs[i][keep])
        out[i, 1] = np.gradient(out[i, 0], grid)    # dV/du  ~ dV/dQ
    return out


def ic_peaks(X, sigma=10.0, min_prom=0.05):
    """Cell Rep. Phys. Sci. 2026（Su, Tao et al.）的 5 个 IC 特征：
    P1_x, P1_y, P2_x, P2_y, P12_Ar（两峰之间的面积）。
    峰用局部极大 + 最小突出度检测；不足两个峰时用 NaN（GBDT 可处理）。
    """
    from scipy.signal import find_peaks
    V, Q = X[:, 0, :], X[:, 1, :]
    Vs, Qs = _gauss(V, sigma), _gauss(Q, sigma)
    dQ = np.gradient(Qs, axis=1)
    dV = np.gradient(Vs, axis=1)
    ic = np.abs(dQ) / (np.abs(dV) + 1e-4)
    n, L = ic.shape
    F = np.full((n, 5), np.nan)
    for i in range(n):
        y = ic[i]
        rng = y.max() - y.min()
        if rng <= 0:
            continue
        pk, _ = find_peaks(y, prominence=min_prom * rng)
        if len(pk) == 0:
            continue
        p1 = pk[0]
        F[i, 0] = Vs[i][p1]; F[i, 1] = y[p1]
        if len(pk) >= 2:
            p2 = pk[1]
            F[i, 2] = Vs[i][p2]; F[i, 3] = y[p2]
            F[i, 4] = float(np.sum(np.diff(Vs[i][p1:p2 + 1]) *
                                  (y[p1:p2] + y[p1 + 1:p2 + 1]) / 2.0))
    return F, ["P1_x", "P1_y", "P2_x", "P2_y", "P12_Ar"]
