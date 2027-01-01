# 手工特征引导的双视野三维分类网络

**[打开已运行的实验报告 Final_Project.ipynb](Final_Project.ipynb)**

本项目使用脑部非增强 CT 和已有出血区域标注（ROI），按一次完整检查区分脑静脉窦血栓形成（CVST）与原发性脑出血（PICH）。网络分别观察全局和病灶局部影像。22 项手工特征既调节全局卷积通道，也与两路影像特征一起参与最终分类。

- **只看报告**　直接打开 notebook 即可查看正文、模型架构图、消融实验和已保存的结果，无需下载数据或重新训练。
- **重新运行**　准备课程原始数据，按下文安装依赖并执行所有单元。最终报告不依赖仓库中的其他 notebook、`src/`、缓存、权重或历史 CSV。

## 1　数据与目录

原始影像由课程提供，未随仓库和提交包分发。请将 `data/` 放在 `Final_Project.ipynb` 同一目录下，保留原始 Train / Test 划分。

```text
MAI_Project/
├── Final_Project.ipynb
├── README.md
├── AI_USAGE.md
├── AGENTS.md
└── data/
    ├── Train/
    │   ├── PICH/    150 对
    │   └── CVST/     50 对
    └── Test/
        ├── PICH/    150 对
        └── CVST/     52 对
```

每个类别目录内，`<编号>_ncct.nii.gz` 与 `<编号>_ncct-roi.nii.gz` 配对。CT 和 ROI 的三维形状与仿射矩阵应匹配。实验使用 LPS 轴向排列、毫米单位和非空 ROI。程序以只读方式检查数据，缺失配对、空 ROI 或完全重复的 CT 会触发报错。

## 2　复现环境与依赖

实测环境为 Windows 64 位、Python 3.13.5、PyTorch 2.8.0 CPU 版，使用 8 个 CPU 线程。无需 GPU。建议至少 16 GB 内存。本机从原始数据完整运行约 **114 分钟**，实际时间取决于处理器、可用内存和磁盘速度。

| 用途 | 实测版本 |
|:--|:--|
| 数值计算和表格 | NumPy 2.1.3、SciPy 1.15.3、pandas 2.2.3 |
| NIfTI 文件读取 | nibabel 5.3.3 |
| 传统模型、交叉验证与评价 | scikit-learn 1.6.1、threadpoolctl 3.5.0 |
| 神经网络 | torch 2.8.0（CPU） |
| 图形和结果表 | matplotlib 3.10.0、Jinja2 3.1.6 |
| Notebook 环境 | JupyterLab 4.3.4、ipykernel 6.29.5、nbformat 5.10.4、nbconvert 7.16.6 |

### Windows PowerShell 安装

在项目根目录打开 PowerShell。以下命令使用独立虚拟环境，不需要修改系统 Python 或激活环境。若未安装 `py` 启动器，可用指向 Python 3.13 的 `python` 替代第一行的 `py -3.13`。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install numpy==2.1.3 scipy==1.15.3 pandas==2.2.3 nibabel==5.3.3 scikit-learn==1.6.1 threadpoolctl==3.5.0
.\.venv\Scripts\python.exe -m pip install matplotlib==3.10.0 Jinja2==3.1.6 jupyterlab==4.3.4 ipykernel==6.29.5 nbformat==5.10.4 nbconvert==7.16.6
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name python3 --display-name "MAI Project"
```

## 3　运行与核对

从项目根目录启动 JupyterLab。

```powershell
.\.venv\Scripts\python.exe -m jupyterlab Final_Project.ipynb
```

选择 **MAI Project** 内核，点击 **Restart Kernel and Run All Cells**。也可以在 VS Code 中选择项目的 `.venv` 内核并运行全部单元。若希望保留原报告输出，可用下面的命令另存复现结果。

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=10800 --output Final_Project_reproduced.ipynb Final_Project.ipynb
```

- **实际重算**　核对 402 次检查、提取特征、训练三种传统模型和五个神经网络配置。末尾应报告 165 次折内拟合、24 次全量重训、2,000 次配对重采样。
- **历史探索**　第 02、03 节保留前期结构、训练策略及消融的汇总结果和 Git 版本号。运行全部单元时不重复执行这些历史搜索。
- **固定设置**　PICH = 0，CVST = 1。外层使用种子 2026 的分层五折，训练种子为 2026、3407、7919。标准化、选轮次、簇映射和阈值选择均限于训练集。

### 参考结果

以下为三种子均值，验证 AUC 先取各自五折均值。更换平台、线程数或数学库可能影响早停轮次及结果。

| 方法 | 验证 AUC | 测试 AUC | 测试 AP | CVST 召回率 |
|:--|--:|--:|--:|--:|
| SVM | 0.9500 | 0.8917 | 0.7496 | 63.46% |
| 随机森林 | 0.9253 | 0.8988 | 0.7910 | 74.36% |
| 手工特征引导的双视野网络 | 0.9256 | 0.8980 | 0.8056 | 76.28% |

测试集在探索阶段已多次使用。所有结论仅用于本课程数据上的方法比较。

## 4　查看 Git 记录

请完整解压提交包并保留隐藏的 `.git/` 目录。它包含项目 `main` 分支的提交历史，可在项目根目录离线查看。`.gitignore` 指定应忽略的本地文件，例如原始数据、缓存和虚拟环境。

```powershell
git log --oneline --reverse
git show --stat HEAD
```

提交包通过 Git 稀疏检出只展示最终报告和说明文件。需要查看完整开发文件时，可以在解压目录的副本中执行 `git sparse-checkout disable`。也可在线查看 [GitHub 提交历史](https://github.com/JerryFeatherstone/MAI_Project/commits/main/) 和 [前期实验记录](https://github.com/JerryFeatherstone/MAI_Project/blob/main/EXPERIMENTS.md)。

[AI 使用记录](AI_USAGE.md) · [项目协作约定](AGENTS.md)
