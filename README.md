# 基于轻量级 CNN 的垃圾图片分类系统（TrashNet 三分类）

> 南京理工大学紫金学院《人工智能基础》期末实验二 · 第 16 组代码结构展示仓库  
> **小组成员**：毛宇航、万学鸣、丁锦春、王雨轩 ｜ **任务类型**：TrashNet 三分类（`metal` / `paper` / `plastic`）

本项目采用**数据工程 → 网络与训练 → 指标评估与可视化 → 本地桌面端推理**四层解耦架构，实现了一个仅 **159,523 参数**的轻量级卷积神经网络 `TrashCNN`，并在测试集上取得 **86.61% Accuracy / 85.94% Macro-F1**，配套 Tkinter 桌面识别客户端与自动化自检脚本。

> 📘 想查看精确的模块依赖关系、接口签名、张量维度流转与异常边界设计，请阅读 **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)**。

---

## 1. 项目目录结构

```text
trash-cnn-classifier/
├── src/                               # 核心源码包（按职责四层解耦）
│   ├── __init__.py                    # 包初始化标记
│   ├── dataset.py                     # [数据层] 分层划分(70/15/15)、预处理、增强与 RAM 缓存 Dataset
│   ├── model.py                       # [模型层] 轻量 3 卷积块 TrashCNN 定义与逐层规格导出
│   ├── train.py                       # [训练层] 参数组 A/B 对照训练、验证早停选优与权重落盘
│   ├── evaluate.py                    # [评估层] Macro-P/R/F1、混淆矩阵、Top-K 高置信错例提取
│   ├── visualize.py                   # [可视层] 读取实验 JSON 自动绘制 4 组论文级分析图
│   └── app.py                         # [应用层] Tkinter 桌面端单图识别、权重切换与异常拦截
├── scripts/                           # 工程辅助与自动化校验脚本
│   ├── prepare_data.py                # 从原始 TrashNet 解压目录筛选 1,486 张三分类图片
│   └── verify_system.py               # 数据划分 / 前向维度 / 零除安全 / GUI 异常自动化自检
├── docs/
│   └── ARCHITECTURE.md                # 深度代码架构文档（模块依赖、接口契约、张量流转）
├── checkpoints/                       # 训练完成的轻量化模型权重（每个 633 KB）
│   ├── best_group_a.pth               # 参数组 A（基线）验证集最优权重
│   ├── best_group_b.pth               # 参数组 B（正则优化）验证集最优权重
│   └── best_trash_cnn.pth             # 桌面端默认部署权重（同 Group B 最优）
├── outputs/                           # 实验指标 JSON、分析图表与窗口验收截图
│   ├── experiment_results.json        # 双组全过程训练日志与测试集指标唯一数据源
│   ├── cnn_architecture.png           # TrashCNN 结构示意图
│   ├── curves_group_a.png             # 参数组 A Loss / Acc / Macro-F1 曲线
│   ├── curves_group_b.png             # 参数组 B Loss / Acc / Macro-F1 曲线
│   ├── curves_comparison.png          # A/B 双组验证集泛化对比曲线
│   ├── error_analysis.png             # 混淆矩阵 + Top-5 错例分析图
│   └── win_gui_*.png                  # 桌面端正常识别与异常拦截实测截图
├── samples/                           # 每类 3 张示例测试图（Clone 后可直接打开 GUI 演示）
│   ├── metal/                         # metal1.jpg, metal10.jpg, metal25.jpg
│   ├── paper/                         # paper1.jpg, paper10.jpg, paper25.jpg
│   └── plastic/                       # plastic1.jpg, plastic10.jpg, plastic25.jpg
├── requirements.txt                   # Python 依赖声明
├── 启动垃圾分类系统.bat               # Windows 一键启动桌面端脚本
└── .gitignore                         # 忽略 1,486 张全量数据集 data/ 与缓存文件
```

---

## 2. 系统模块架构与数据流

```mermaid
flowchart LR
    subgraph Data["1. 数据准备与加载层"]
        RAW["原始 TrashNet"] -->|scripts/prepare_data.py| DSET["data/trashnet_3class<br/>1,486 张 3 类图片"]
        DSET --> DS["src/dataset.py<br/>分层划分 70/15/15<br/>Resize 96x96 + 增强"]
    end

    subgraph Core["2. 模型与训练层"]
        MODEL["src/model.py<br/>TrashCNN (159,523 参数)"]
        DS -->|DataLoader| TRAIN["src/train.py<br/>Group A vs Group B<br/>双组对照训练"]
        MODEL --> TRAIN
        TRAIN -->|保存最优权重| CKPT["checkpoints/*.pth"]
    end

    subgraph Eval["3. 评估与可视化层"]
        TRAIN -->|调用| EVAL["src/evaluate.py<br/>Acc / Macro-F1 / 混淆矩阵"]
        EVAL -->|写出 JSON| JSON["outputs/experiment_results.json"]
        JSON --> VIS["src/visualize.py<br/>4 张分析图表"]
    end

    subgraph App["4. 应用部署与自检层"]
        CKPT --> GUI["src/app.py<br/>Tkinter 桌面客户端<br/>单图预测 + 异常拦截"]
        MODEL --> GUI
        DS -.->|校验| VERIFY["scripts/verify_system.py<br/>4 项断言自检"]
        MODEL -.->|校验| VERIFY
        EVAL -.->|校验| VERIFY
        GUI -.->|无头校验| VERIFY
    end
```

---

## 3. 核心模块与团队分工

| 层次 | 模块文件 | 负责人 | 核心类 / 入口函数 | 输入 → 输出契约 |
| :--- | :--- | :---: | :--- | :--- |
| **数据层** | [`src/dataset.py`](src/dataset.py) | 万学鸣 | `TrashDataset`、`stratified_split`、`create_dataloaders` | 图片目录 → `train/val/test` 三个 `DataLoader`（张量 `(B, 3, 96, 96)`，归一化到 `[-1, 1]`） |
| **模型层** | [`src/model.py`](src/model.py) | 毛宇航 | `TrashCNN`、`count_params`、`get_layer_spec_rows` | `(B, 3, 96, 96)` → `(B, 3)` 未归一化 Logits |
| **训练层** | [`src/train.py`](src/train.py) | 毛宇航 | `TrainConfig`、`train_one_epoch`、`run_experiment` | `TrainConfig` + `DataLoader` → `checkpoints/*.pth` + `outputs/experiment_results.json` |
| **评估层** | [`src/evaluate.py`](src/evaluate.py) | 丁锦春 | `compute_metrics`、`evaluate_model` | 模型 + `DataLoader` → `accuracy` / `macro_f1` / `confusion_matrix` / `misclassified` |
| **可视层** | [`src/visualize.py`](src/visualize.py) | 丁锦春 | `draw_architecture_diagram`、`plot_comparison_curves`、`plot_error_analysis` | `experiment_results.json` → 4 张高分辨率 PNG 分析图 |
| **应用层** | [`src/app.py`](src/app.py) | 王雨轩 | `TrashClassifierApp`、`load_model`、`predict_file` | 本地 JPG/PNG + `.pth` → 预测类别、Softmax 三类概率条与异常日志 |
| **质检层** | [`scripts/verify_system.py`](scripts/verify_system.py) | 联合 | `main()` | 一键验证数据划分、前向张量维度、零除安全与 GUI 异常拦截 |

---

## 4. 核心实验结果速览

| 对比维度 | 参数组 A（基线对照） | 参数组 B（正则优化 · 已部署） | 变化 |
| :--- | :---: | :---: | :---: |
| 优化器 / 学习率策略 | Adam (`lr=1e-3`, 固定) | AdamW (`lr=1.5e-3` + `CosineAnnealingLR`) | 引入余弦退火 |
| 训练轮数 / 正则策略 | 20 Epoch / 无增强 / `Dropout=0.20` | 30 Epoch / 训练期增强 / `WD=1e-4` / `Dropout=0.25` | 抑制过拟合 |
| **Test Accuracy** | `81.70%` | **`86.61%`** | **`+4.91%`** |
| **Test Macro-F1** | `80.95%` | **`85.94%`** | **`+4.99%`** |
| 测试集错分样本数 | 41 / 224 | **30 / 224** | **-11 例** |

<details>
<summary>点击展开关键结构图与实测预览（网络结构 / 双组曲线 / 桌面端）</summary>

| TrashCNN 网络结构 | 双组验证集泛化对比 |
| :---: | :---: |
| ![TrashCNN Architecture](outputs/cnn_architecture.png) | ![Curves Comparison](outputs/curves_comparison.png) |

| 混淆矩阵与 Top-5 错例分析 | Tkinter 桌面识别客户端 |
| :---: | :---: |
| ![Error Analysis](outputs/error_analysis.png) | ![GUI Preview](outputs/win_gui_jpg_ok.png) |

</details>

---

## 5. 快速运行指南

> **环境要求**：Python 3.10+（推荐 3.12），CPU 或 NVIDIA CUDA GPU 均可运行。

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行轻量化全流程自检（无需下载完整数据集即可校验模型、指标与 GUI 异常拦截）
python -B -m scripts.verify_system

# 3. 启动本地桌面识别客户端（默认加载 checkpoints/best_trash_cnn.pth，可用 samples/ 下示例图测试）
python -B -m src.app
```

Windows 用户也可直接双击根目录的 [`启动垃圾分类系统.bat`](启动垃圾分类系统.bat)。

### 可选：复现完整训练与绘图

为保持 Git 仓库轻量化（仅 ~4 MB），1,486 张全量数据集未纳入版本库。如需从头重训：

1. 将 TrashNet 原始解压目录（包含 `paper/`、`plastic/`、`metal/`）放入 `data/raw/extracted/`；
2. 执行数据筛选、双组训练与图表生成：

```bash
python -m scripts.prepare_data   # 生成 data/trashnet_3class/ (1,486 张)
python -m src.train              # 复现 Group A / B 训练并更新 checkpoints/ 与 experiment_results.json
python -m src.visualize          # 基于最新 JSON 重新绘制 4 组分析图
```
