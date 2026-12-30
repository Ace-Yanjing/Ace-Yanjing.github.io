# 读懂一条充电曲线 · 人工智能课程大作业

**作者**：严靖　**学号**：2512411011　**日期**：2026 年 12 月

用 2D-CNN 估计退役锂电池容量：从输入通道、跨数据集到有标签迁移学习的四轮改进。

> **在线地址**：https://ace-yanjing.github.io/

## 网站结构

主页面 `index.html` 是一篇完整的长文，从复现 2D-CNN 基线讲起：
9 个数据集 → 模型选型 → 输入通道 → 换数据集 → 有标签迁移学习 → 域适应 → 踩过的坑 → 结论。

**所有附属材料都可以在浏览器里直接阅读**（不需要下载、不需要装 PowerPoint）：

| 页面 | 内容 |
|---|---|
| `index.html` | 主页：完整正文 + 21 张图 |
| `slides-transfer.html` | 汇报 PPT（15 页）的**网页版** |
| `report.html` | 迁移学习详细报告（本科生版，约 450 行） |
| `report-main.html` / `report-final.html` | 其他两份报告 |
| `code.html` | 关键代码（语法高亮，9 个脚本） |
| `results.html` | 实验结果表（由 CSV 直接生成，可下载 CSV） |
| `deck-*.html` | 其他 7 份汇报的网页版（每周进度、输入通道、优化过程、物理差分、三条结论、最终汇报、本周汇报） |

## 目录

```
website/
├── index.html                  # 主页
├── slides-transfer.html        # 汇报 PPT 网页版（15 页）
├── deck-weekly.html            # 数据集与迁移学习（21 页）
├── deck-channels.html          # 输入通道的调试（15 页）
├── deck-opt.html               # 2D-CNN 优化过程（16 页）
├── deck-diff.html              # 物理差分（8 页）
├── deck-three.html             # 三条结论（10 页）
├── deck-final.html             # 最终汇报（7 页）
├── deck-week.html              # 本周汇报：ReLiB 内部迁移（14 页）
├── report.html                 # 迁移学习汇报（本科生版）
├── report-main.html            # 主线报告（精简版）
├── report-final.html           # 最终报告
├── code.html                   # 关键代码
├── results.html                # 实验数据
├── assets/
│   ├── img/                    # 主页用的 13 张结果图
│   └── slides/                 # 各份 PPT 里抽出来的图片
└── files/                      # 可下载的原始文件
    ├── transfer-deck.pptx      # 汇报 PPT 原件
    ├── weekly-deck.pptx …      # 其他 PPT 原件
    ├── transfer-report.md      # 报告原文
    ├── REPORT.md …             # 完整实验记录
    ├── code/                   # 关键脚本 .py
    └── results/                # 结果 CSV
```

## 本地预览

```bash
cd website
python3 -m http.server 8000
# 打开 http://localhost:8000
```

也可以直接双击 `index.html` 打开。

## 发布到 GitHub Pages（已配置）

站点已发布在 <https://ace-yanjing.github.io/>，仓库是
`Ace-Yanjing/Ace-Yanjing.github.io`（GitHub 用户主页仓库，推到 `main` 后自动生效，
不需要在 Settings 里开 Pages）。

### 更新内容

```bash
cd 05/website
git add -A
git commit -m "更新说明"
git push
```

远程是 SSH 形式 `git@github.com:Ace-Yanjing/Ace-Yanjing.github.io.git`。
本机 `~/.ssh/config` 已配置走 443 端口（这台机器上 22 端口被拒）：

```
Host github.com
  HostName ssh.github.com
  Port 443
  User git
  IdentityFile ~/.ssh/id_ed25519
```

（换成 HTTPS 的话需要 GitHub 的 token，当前机器上没有存。）

> 注意：**不要**往仓库里放 `CNAME` 或 `.surge/`。之前用 Surge 部署时留下的
> `CNAME`（指向 `ace-yanjing.surge.sh`）会让 GitHub Pages 把域名带偏，已经删掉了。

## 重新生成网站

网页里的 PPT 页面和代码/数据页都是由脚本生成的，改完内容后重跑即可：

```bash
cd /home/yanjing/projects/proj1
# PPT → HTML
python 05/src/pptx_to_html.py 05/迁移学习汇报.pptx 05/website/slides-transfer.html \
    --title "迁移学习汇报（15 页）" --imgdir assets/slides/transfer
# Markdown → HTML
python 05/src/md_to_html.py 05/迁移学习汇报.md 05/website/report.html --toc
# 代码页 / 数据页
python 05/src/make_code_page.py
python 05/src/make_results_page.py
```

（需要 `python-pptx`、`markdown`、`pygments`、`pandas`。）

## 说明

- 所有数字都来自 `proj1/05/results/final/` 下的 CSV，每张图下方标注了口径与种子数。
- 网页在桌面与手机上都能正常阅读，也支持打印成 PDF。
