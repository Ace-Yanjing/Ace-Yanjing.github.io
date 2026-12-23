# 读懂一条充电曲线 · 人工智能课程大作业

**作者**：严靖　**学号**：2512411011　**日期**：2026 年 12 月

用 2D-CNN 估计退役锂电池容量：从输入通道、跨数据集到有标签迁移学习的四轮改进。

## 这是什么

一个单页静态网站（纯 HTML + CSS + 少量 JS，无第三方依赖、无构建步骤），
记录了我从复现 2D-CNN 基线开始，到有标签迁移学习为止的完整工作：

1. 任务与数据（9 个数据集）
2. 模型选型（10 个模型横向对比）
3. 第一轮：给模型加物理通道（IC = dQ/dV、DV = dV/dQ）
4. 第二轮：换数据集，找方法边界
5. 第三轮：有标签的迁移学习（源域、目标域、少样本、源域选择）
6. 第四轮：无标签的域适应（AdaBN / CORAL，负结果）
7. 踩过的坑（数据泄漏、GPU 非确定性、测试集不固定等）
8. 结论与下一步

## 本地预览

```bash
cd website
python3 -m http.server 8000
# 打开 http://localhost:8000
```

也可以直接双击 `index.html`。

## 发布到 GitHub Pages

**方式一：新建一个仓库，用仓库根目录发布**

```bash
cd website
git init
git add .
git commit -m "AI course project: capacity estimation with 2D-CNN"
git branch -M main
git remote add origin https://github.com/<你的用户名>/<仓库名>.git
git push -u origin main
```

然后在 GitHub 仓库页面：
`Settings → Pages → Build and deployment → Source: Deploy from a branch → main / (root) → Save`。

**方式二：发布为个人主页**

把仓库命名为 `<你的用户名>.github.io`，推上去后直接访问
`https://<你的用户名>.github.io/`。

## 目录

```
website/
├── index.html          # 整个网站（单文件）
├── README.md
└── assets/
    └── img/            # 13 张结果图
```

## 说明

- 所有数字都来自 `proj1/05/results/final/` 下的 CSV，每张图下方标注了口径与种子数。
- 网页里的图为 PNG，适合 GitHub Pages；页面宽屏 / 手机都能看，也支持打印为 PDF。
