# 脑出血影像二分类 · CVST 与 PICH

**打开 [Hemorrhage.ipynb](Hemorrhage.ipynb) 阅读完整作业。** 文件已保存全部运行结果，包含三种传统模型、五种神经网络、轮次对照、测试图表和局限分析。使用人工 ROI 的课程实验，仅比较给定样本上的方法表现。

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

也可直接执行全部单元并保存结果。运行会刷新 notebook 输出及 `results/` 中同名文件。首次运行需要生成约 2.11 GB 高分辨率缓存，之后仍会重新训练所有模型。训练时按折打印进度。

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 Hemorrhage.ipynb
```

## 目录与输入

```text
MAI_Project/
├── Hemorrhage.ipynb           课程作业入口、模型实现、实验及讨论
├── src/
│   ├── imaging.py             配对检查、特征工程、局部与全体积输入及缓存
│   ├── highres.py             256 × 256 全局与局部视野构造、缓存
│   ├── dual.py                双分支三维卷积、残差门控与特征融合
│   ├── training.py            早停、学习率调度与指定轮次重训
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

每个类别目录内使用 `<编号>_ncct.nii.gz` 和 `<编号>_ncct-roi.nii.gz` 配对。读取时要求三维 LPS 轴向排列，空间单位为毫米，ROI 正值表示病灶。代码不修改源文件。缓存根据源文件路径、大小、修改时间及预处理源码识别是否可复用，保存独立样本的数值特征、图像块与缩放后的全体积。重新执行会重新拟合全部模型。数据及缓存均不纳入 Git。

## 高分辨率实验

**Dual 256** 同时读取完整头部扫描和三维病灶。两个分支直接从原片生成，均包含 CT 和 ROI。下表使用 200 例训练数据统计。最大层 ROI 像素数按每个输入体积中掩膜面积最大的层计算，再取样本中位数。

| 视野 | 层数 × 平面尺寸 | 平面间距中位数 | 最大层 ROI 像素数中位数 |
|:--|--:|--:|--:|
| 原 3D 全局对照 | 24 × 48 × 48 | 5.21 mm | 48 |
| Dual 256 全局 | 24 × 256 × 256 | 0.98 mm | 977.5 |
| Dual 256 局部 | 16 × 256 × 256 | 0.50 mm | 3,510 |

局部视野围绕全部病灶的三维包围盒，默认覆盖 128 × 128 × 80 mm。训练集中有 3 例需要扩大平面视野，9 例需要扩大深度范围，避免病灶截断。像素数反映输入的采样密度，受到插值与掩膜池化方法影响，不能直接等同于独立信息量。

每个分支的第一个可学习层处理所有 CT 和掩膜像素，按 8 × 8 像素块投影成 8 个通道。两层三维卷积提取层间结构，结合残差、通道门控与病灶覆盖率加权池化。两个图像分支再和 22 项数值特征嵌入通过注意力加权融合。平面输入已提高至 256 × 256，网络内部仍会逐级降低空间分辨率。

## 训练与对照

**轮次选择。** 每个外层训练折分为 128 例拟合与 32 例监测。最多训练 80 轮，验证损失连续 14 轮没有超过 0.001 的改善时停止。前 14 轮学习率维持 0.002，之后余弦衰减。按内层最低损失所在轮次重训外折，在最终训练中取五折最佳轮次中位数。所有模型共享外层五折。第 14 轮保留为固定对照。

| 网络 | 最终重训轮次 | 五折平均 AUC（第 14 轮 → 选轮次） | 测试 AUC（第 14 轮 → 选轮次） |
|:--|--:|--:|--:|
| 2D CNN | 29 | 0.773 → 0.789 | 0.719 → 0.742 |
| 2.5D Fusion | 27 | 0.899 → 0.927 | 0.868 → 0.869 |
| 3D CNN | 12 | 0.816 → 0.833 | 0.755 → 0.754 |
| 3D Fusion | 15 | 0.876 → 0.905 | 0.802 → 0.783 |
| Dual 256 | 15 | 0.919 → 0.930 | 0.820 → 0.828 |

![训练和验证损失，虚线为第 14 轮](results/02_validation.png)

**低分辨率对照。** 原 3D CNN 和 3D Fusion 仍使用 2 × 24 × 48 × 48 的全体积输入，保留相同训练方案。训练集中 1 例只有单层，居中放置后用背景填充，未生成新的层间信息。

[各折训练及验证损失](results/learning_curves.csv) · [轮次比较](results/epoch_comparison.csv)

## 结果速览

按训练集五折平均 AUC 预选 **SVM**（0.950）。Test 共 202 例，CVST 为阳性。下表为本机固定随机种子 2026 的结果。随机森林和 SVM 的测试 AUC 相差约 0.003，不能据此认定两者有显著差异。

| 模型 | ROC-AUC | 平衡准确率 | 准确率 | CVST 召回率 | PICH 特异度 | F1 |
|:--|--:|--:|--:|--:|--:|--:|
| K-means | 0.836 | 68.0% | 76.7% | 50.0% | 86.0% | 0.525 |
| SVM | 0.892 | 78.1% | 85.1% | 63.5% | 92.7% | 0.688 |
| Random forest | 0.895 | 82.8% | 86.6% | 75.0% | 90.7% | 0.743 |
| 2D CNN | 0.742 | 64.8% | 75.7% | 42.3% | 87.3% | 0.473 |
| 2.5D Fusion | 0.869 | 74.8% | 82.2% | 59.6% | 90.0% | 0.633 |
| 3D CNN | 0.754 | 65.7% | 73.3% | 50.0% | 81.3% | 0.491 |
| 3D Fusion | 0.783 | 70.3% | 62.4% | 86.5% | 54.0% | 0.542 |
| Dual 256 | 0.828 | 77.7% | 84.7% | 63.5% | 92.0% | 0.680 |

Dual 256 相比 48 × 48 的 3D Fusion，测试 AUC 提高 0.045。按各自在训练集确定的阈值，误报从 69 例减少至 12 例，漏判从 7 例增至 19 例。与 2.5D Fusion 相比，Dual 256 少漏判 2 例、少误报 3 例，但跨阈值的测试 AUC 仍低 0.041。

测试集与首版相同，改进结果属于探索性比较。输入分辨率、裁剪视野、模型结构与池化方式同时发生变化，无法将差异单独归因于分辨率。

![测试集 ROC 和精确率–召回率曲线](results/03_curves.png)

[交叉验证与阈值](results/validation.csv) · [测试指标与 AUC 区间](results/test_metrics.csv) · [混淆计数](results/confusion_counts.csv) · [AI 使用记录](AI_USAGE.md)

## 验证

在项目环境中运行 `python -m unittest discover -s tests -v`。查看版本记录可用 `git log --oneline --reverse`。复现环境为 Windows、Python 3.13.5 与 PyTorch 2.8.0 CPU。不同平台和数学库可能带来小幅数值差异。
