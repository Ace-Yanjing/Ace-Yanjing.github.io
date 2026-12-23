"""把 ReLiB-100k 的原始 CSV 整理成本项目的窗口格式。

原始 CSV 列：电压(mV), 电流(mA), 容量(mAh), 工步号, 工步名称
  * 充电段：工步号 == 1（恒流恒压充电），容量列在该段内累加
  * 标签：工步号 == 3（恒流放电）最后一行容量 / 1000（Ah）

每条充电曲线随机切 N 个 60% 长的窗口，重采样到 835 点，输出
X(n, 2, 835) / y / ids 的 npz。

用法：
    python 07_other/build_relib.py --src /path/to/raw_data --out retired_raw/relib_demo.npz --per-cell 1
"""

import argparse
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
L = 835
FRAC = 0.6
CHG_STEP = 1
DIS_STEP = 3


def one_file(args):
    path, n_win, seed = args
    try:
        d = pd.read_csv(path)
    except Exception:
        return []
    if not {"电压 (mV)", "工步号", "容量 (mAh)"}.issubset(d.columns):
        return []
    chg = d[d["工步号"] == CHG_STEP]
    dis = d[d["工步号"] == DIS_STEP]
    if len(chg) < 100 or len(dis) < 10:
        return []
    cap = float(dis["容量 (mAh)"].iloc[-1]) / 1000.0
    if cap <= 0.05:
        return []
    v = chg["电压 (mV)"].to_numpy(float) / 1000.0
    q = chg["容量 (mAh)"].to_numpy(float) / 1000.0
    # 容量列在段内累加，做个单调化保护
    q = np.maximum.accumulate(q)
    cell = os.path.basename(path).rsplit("-", 1)[0]      # 去掉时间戳
    n = len(v); w = int(FRAC * n)
    if w < 50:
        return []
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_win):
        s = rng.integers(0, n - w + 1)
        idx = np.linspace(s, s + w - 1, L)
        out.append((np.stack([np.interp(idx, np.arange(n), v),
                              np.interp(idx, np.arange(n), q)]).astype(np.float32), cap, cell))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="raw_data 目录（可以是子目录，递归找 csv）")
    ap.add_argument("--out", default="retired_raw/relib.npz")
    ap.add_argument("--per-cell", type=int, default=3, help="每个电芯切几个窗口")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个文件（调试）")
    a = ap.parse_args()
    fs = sorted(glob.glob(os.path.join(a.src, "**", "*.csv"), recursive=True))
    if a.limit:
        fs = fs[:a.limit]
    print(f"找到 {len(fs)} 个 CSV", flush=True)
    tasks = [(f, a.per_cell, i) for i, f in enumerate(fs)]
    rows = []
    with Pool(a.workers) as p:
        for k, res in enumerate(p.imap_unordered(one_file, tasks, chunksize=16)):
            rows += res
            if (k + 1) % 2000 == 0:
                print(f"  {k+1}/{len(fs)} 文件，样本 {len(rows)}", flush=True)
    if not rows:
        raise SystemExit("没有解析出样本")
    X = np.stack([r[0] for r in rows]); y = np.array([r[1] for r in rows], np.float32)
    ids = np.array([r[2] for r in rows])
    print(f"完成：{X.shape}，{len(np.unique(ids))} 芯，容量 {y.min():.2f}–{y.max():.2f} Ah", flush=True)
    out = os.path.join(ROOT, a.out)
    np.savez_compressed(out, X=X, y=y, ids=ids)
    print("wrote", out)


if __name__ == "__main__":
    main()
