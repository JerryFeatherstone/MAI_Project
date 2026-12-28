# 脑出血影像二分类 · CVST 与 PICH

**打开 [Hemorrhage.ipynb](Hemorrhage.ipynb) 阅读完整作业。** 文件已保存全部运行结果，包含中文方法说明、五种模型、交叉验证、测试图表和局限分析。使用人工 ROI 的课程实验，仅比较给定样本上的方法表现。

## 运行

本机在项目根目录运行下方命令即可打开 notebook。选择 **Restart Kernel and Run All Cells**，或在 VS Code 中选择本项目的 `.venv` 内核后点击 **Run All**。

```powershell
.\.venv\Scripts\python.exe -m jupyterlab Hemorrhage.ipynb
```

在新机器上，建议使用 64 位 Python 3.13 和独立虚拟环境。先将下述原始数据置于项目根目录，保留 `src/` 与 notebook 的相对位置。以下是 Windows PowerShell 方式。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name python3 --display-name "MAI Project"
.\.venv\Scripts\python.exe -m jupyterlab Hemorrhage.ipynb
```

也可直接执行全部单元并保存结果。运行会刷新 notebook 输出及 `results/` 中同名文件。

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 Hemorrhage.ipynb
```

## 目录与输入

```text
MAI_Project/
├── Hemorrhage.ipynb           课程作业入口、模型实现、实验及讨论
├── src/
│   ├── imaging.py             配对检查、特征工程、2.5D 图像构造及缓存
│   └── evaluation.py          阈值选择、簇映射、分类指标和置信区间
├── tests/                     合成影像及指标单元测试
├── results/                   汇总 CSV 与 PNG
├── data/                      本地原始数据，按下列目录放置
│   ├── Train/
│   │   ├── CVST/              50 对
│   │   └── PICH/              150 对
│   └── Test/
│       ├── CVST/              52 对
│       └── PICH/              150 对
├── cache/                     自动生成的本地中间数据
├── requirements.txt
├── AGENTS.md
└── AI_USAGE.md
```

每个类别目录内使用 `<编号>_ncct.nii.gz` 和 `<编号>_ncct-roi.nii.gz` 配对。读取时要求三维 LPS 轴向排列，空间单位为毫米，ROI 正值表示病灶。代码不修改源文件。缓存根据源文件路径、大小、修改时间及预处理源码识别是否可复用，仅缓存独立样本的数值特征和图像块。重新执行会重新拟合全部模型。数据及缓存均不纳入 Git。

## 结果速览

按训练集五折平均 AUC 预选 **SVM**（0.950）。Test 共 202 例，CVST 为阳性。下表为本机固定随机种子 2026 的结果。随机森林和 SVM 的测试 AUC 相差约 0.003，不能据此认定两者有显著差异。

| 模型 | ROC-AUC | 平衡准确率 | 准确率 | CVST 召回率 | PICH 特异度 | F1 |
|:--|--:|--:|--:|--:|--:|--:|
| K-means | 0.836 | 68.0% | 76.7% | 50.0% | 86.0% | 0.525 |
| SVM | 0.892 | 78.1% | 85.1% | 63.5% | 92.7% | 0.688 |
| Random forest | 0.895 | 82.8% | 86.6% | 75.0% | 90.7% | 0.743 |
| CNN | 0.719 | 67.1% | 62.4% | 76.9% | 57.3% | 0.513 |
| Fusion CNN | 0.868 | 76.5% | 85.6% | 57.7% | 95.3% | 0.674 |

![测试集 ROC 和精确率–召回率曲线](results/03_curves.png)

[交叉验证与阈值](results/validation.csv) · [测试指标与 AUC 区间](results/test_metrics.csv) · [混淆计数](results/confusion_counts.csv) · [AI 使用记录](AI_USAGE.md)

## 验证

在项目环境中运行 `python -m unittest discover -s tests -v`。查看版本记录可用 `git log --oneline --reverse`。复现环境为 Windows、Python 3.13.5 与 PyTorch 2.8.0 CPU。不同平台和数学库可能带来小幅数值差异。
