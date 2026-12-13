# 系统代码架构与模块设计文档（Architecture Guide）

本文档面向代码审阅与课程答辩，详细说明本仓库的**模块依赖拓扑、公开接口契约、CNN 张量维度流转、持久化产物协议与桌面端异常边界**。

---

## 1. 模块依赖关系图

本系统严格遵守**单向依赖（DAG）**原则：底层数据与模型定义不反向依赖训练、可视化或 GUI，任何模块均可被独立导入与单元测试。

```mermaid
graph TD
    DS["src/dataset.py<br/>数据定义与加载"]
    MD["src/model.py<br/>TrashCNN 定义"]
    EV["src/evaluate.py<br/>指标与混淆矩阵"]
    TR["src/train.py<br/>双组训练编排"]
    VS["src/visualize.py<br/>结果图表绘制"]
    AP["src/app.py<br/>Tkinter 推理客户端"]
    VF["scripts/verify_system.py<br/>自动化自检"]

    TR --> DS
    TR --> MD
    TR --> EV

    EV --> DS
    AP --> DS
    AP --> MD

    VF --> DS
    VF --> MD
    VF --> EV
    VF --> AP

    TR -.写出 JSON.-> VS
    TR -.写出 .pth.-> AP
```

**解耦亮点**：
- **训练与可视化完全解耦**：`src/visualize.py` 不依赖 PyTorch 模型或训练状态，仅消费 `outputs/experiment_results.json`，便于随时重绘论文图表。
- **训练与推理共享预处理常量**：`src/app.py` 直接复用 `src/dataset.py` 中的 `CLASS_NAMES`、`IMAGE_SIZE`、`NORM_MEAN`、`NORM_STD`，彻底杜绝训练/推理预处理不一致（Train-Serve Skew）。

---

## 2. 逐模块接口契约

### 2.1 数据层：`src/dataset.py`（万学鸣）

| 符号 | 类型 | 职责说明 |
| :--- | :--- | :--- |
| `CLASS_NAMES` | 常量 | `["metal", "paper", "plastic"]`（按字母序固定映射为标签 `0, 1, 2`） |
| `IMAGE_SIZE` / `NORM_MEAN` / `NORM_STD` | 常量 | `96` / `(0.5, 0.5, 0.5)` / `(0.5, 0.5, 0.5)`，将像素线性映射至 `[-1, 1]` |
| `set_seed(seed=42)` | 函数 | 同步固定 Python / NumPy / PyTorch CPU & CUDA 随机种子 |
| `get_transforms(image_size, augment)` | 函数 | `augment=True` 仅用于训练集（水平翻转 `p=0.5` + 旋转 `±15°` + 轻量 `ColorJitter(0.15)`）；验证/测试/推理仅做确定性 Resize + Normalize |
| `TrashDataset(samples, transform)` | 类 | 初始化阶段一次性解码 RGB 图像并驻留内存，消除多 Epoch 反复磁盘 I/O 瓶颈 |
| `stratified_split(data_dir, seed=42)` | 函数 | 按类别分层切分 **70% / 15% / 15%**（`1040 / 222 / 224`），保证各子集三类比例一致 |
| `create_dataloaders(...)` | 函数 | 返回 `(train_loader, val_loader, test_loader, split_stats)` |

---

### 2.2 模型层：`src/model.py`（毛宇航）

- **`TrashCNN(num_classes=3, dropout=0.35)`**：三阶段 `Conv2d(3×3, p=1, bias=False) → BatchNorm2d → ReLU → MaxPool2d(2×2)` 主干 + `AdaptiveAvgPool2d((2, 2))` + 双层全连接分类头。
- **`count_params(module) -> int`**：统计可训练参数量（精确等于 `159,523`）。
- **`get_layer_spec_rows(model) -> List[Dict[str, str]]`**：以结构化表格导出每一层的算子配置、特征图尺寸和参数量，直接写入 `experiment_results.json` 并供 `visualize.py` 渲染结构图。

#### 逐层张量维度与参数流转

| 阶段 | 核心算子 | 输入张量 `(C, H, W)` | 输出张量 `(C, H, W)` | 参数量 | 设计意图 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Input | RGB 标准化图像 | `3 × 96 × 96` | `3 × 96 × 96` | `0` | 兼顾边缘纹理与推理速度 |
| Block 1 | `Conv(3→32, 3×3, bias=False) + BN + ReLU + MaxPool(2)` | `3 × 96 × 96` | `32 × 48 × 48` | `928` | 提取边缘、高光、折痕等低级视觉特征 |
| Block 2 | `Conv(32→64, 3×3, bias=False) + BN + ReLU + MaxPool(2)` | `32 × 48 × 48` | `64 × 24 × 24` | `18,560` | 组合局部纹理与材质反光模式 |
| Block 3 | `Conv(64→128, 3×3, bias=False) + BN + ReLU + MaxPool(2)` | `64 × 24 × 24` | `128 × 12 × 12` | `73,984` | 提取高层语义与轮廓结构 |
| Pool & Flatten | `AdaptiveAvgPool2d((2, 2)) + Flatten(1)` | `128 × 12 × 12` | `512` | `0` | 将全连接入口从 `18,432` 压缩至 `512`，避免参数爆炸 |
| Classifier | `Dropout(p) → Linear(512→128) → ReLU → Dropout(0.7p) → Linear(128→3)` | `512` | `3` | `66,051` | 紧凑双层分类头，抑制小样本过拟合 |
| **合计** | — | — | — | **`159,523`** | 权重文件仅 **633 KB**，CPU/GPU 毫秒级推理 |

> 注：卷积层均设 `bias=False`，因为紧随其后的 `BatchNorm2d` 已自带可学习偏移参数 `β`，避免冗余偏置。

---

### 2.3 训练层：`src/train.py`（毛宇航）

- **`TrainConfig`（dataclass）**：用显式配置对象声明两组实验的全部超参（优化器、学习率、Epoch、Weight Decay、增强开关、余弦调度器、Dropout、随机种子），确保对照实验可复现、无隐式全局状态。
- **`train_one_epoch(...)`**：单轮标准前向-反向传播（`CrossEntropyLoss`），返回训练集平均 Loss 与 Accuracy。
- **`run_experiment(cfg, device)`**：
  1. 固定随机种子并构建 `DataLoader` 与 `TrashCNN`；
  2. 每轮结束后调用 `evaluate_model` 在验证集计算 `val_loss`、`val_acc`、`val_macro_f1`；
  3. 以**验证集 Macro-F1 最高**为标准保存最优 checkpoint（避免仅看 Accuracy 偏向大类 `paper`）；
  4. 训练完成后回载该组最优权重，在独立 `test_loader` 上做最终单次评估。

---

### 2.4 评估与可视化层：`src/evaluate.py` & `src/visualize.py`（丁锦春）

- **`compute_metrics(y_true, y_pred)`**：调用 `sklearn.metrics`，显式设置 `zero_division=0`，防止极端情况下某类别预测数为 0 导致异常或 `NaN`。
- **`evaluate_model(model, loader, device, criterion)`**：在 `@torch.no_grad()` 与 `model.eval()` 上下文中运行，返回：
  - 整体指标：`loss`、`accuracy`、`macro_precision`、`macro_recall`、`macro_f1`
  - 细粒度分析：`per_class`（每类 P/R/F1/Support）、`confusion_matrix`（3×3）、`misclassified`（按置信度降序排列的错例列表，含文件路径、真值、预测值与置信度）。
- **`src/visualize.py`**：纯离线绘图脚本，从 `outputs/experiment_results.json` 读取数据，统一配置中文字体（SimHei / Microsoft YaHei），输出 `cnn_architecture.png`、`curves_group_a.png`、`curves_group_b.png`、`curves_comparison.png`、`error_analysis.png`。

---

### 2.5 桌面应用层：`src/app.py`（王雨轩）

`TrashClassifierApp` 采用“左侧图像预览 + 按钮控制区，右侧预测结果 + 三类 Softmax 概率进度条 + 运行日志区”的双栏结构，内置四重异常保护边界：

| 边界场景 | 触发条件 | 代码防御逻辑 | 用户可见行为 |
| :--- | :--- | :--- | :--- |
| **未加载模型拦截** | `self.model is None`（启动无权重或点击“卸载模型”） | `predict_file()` 首行短路返回 `None`，不触发前向推理 | 弹出警告框 + 日志写入 `[WARN]` |
| **非法文件扩展名拦截** | 文件后缀不在 `{.jpg, .jpeg, .png}` | 扩展名白名单前置校验，直接拦截 `.txt` 等非图像文件 | 弹出错误框 + 日志写入 `[ERROR]` |
| **损坏图片解码拦截** | 伪装后缀或字节损坏导致 `PIL.Image.open()` 抛 `UnidentifiedImageError` / `OSError` | `try ... except Exception` 捕获并安全返回 `None` | 弹出错误框，主循环不崩溃 |
| **损坏权重拦截** | `torch.load` 或 `load_state_dict` 失败 | `load_model()` 捕获异常并保持 `self.model = None` | 顶部状态栏保持“未加载” + 写入错误日志 |

---

## 3. 持久化产物契约

### 3.1 Checkpoint 权重文件（`checkpoints/*.pth`）

每个 `.pth` 文件是一个自描述字典（而非裸 `state_dict`），确保推理端能动态恢复正确的网络配置：

```python
{
    "model_state_dict": OrderedDict(...),   # TrashCNN 参数张量
    "class_names": ["metal", "paper", "plastic"],
    "image_size": 96,
    "norm_mean": (0.5, 0.5, 0.5),
    "norm_std": (0.5, 0.5, 0.5),
    "dropout": 0.25,                        # Group A 为 0.20，Group B 为 0.25
    "config": { ... },                      # TrainConfig 完整快照
    "best_epoch": 27,
    "best_val_metrics": { "accuracy": ..., "macro_f1": ..., ... }
}
```

### 3.2 实验结果汇总（`outputs/experiment_results.json`）

作为训练层与可视化层之间的唯一接口，顶层包含：
- `environment`：操作系统、CPU/GPU 设备、Python / PyTorch / CUDA 版本信息；
- `model_summary`：模型名称、`total_params` 与 `layers` 逐层规格表；
- `best_group` / `deployed_checkpoint`：自动选优结果与默认部署权重路径；
- `split_stats`：三类在 `train / val / test` 上的精确样本数；
- `group_a` / `group_b`：各自的 `config`、`elapsed_sec`、`best_epoch`、`history`（逐 Epoch 曲线数组）、`val_final` 与 `test_final`（含混淆矩阵与错例列表）。

---

## 4. 自动化校验矩阵（`scripts/verify_system.py`）

执行 `python -B -m scripts.verify_system` 会顺序执行 4 项断言检查：

1. **数据分层契约**（完整数据集存在时执行）：验证 3 类总数 `594 + 482 + 410 = 1,486` 且 `train + val + test == 1,486`；轻量化仓库克隆时自动切换为 `samples/` 模式。
2. **前向维度与参数量**：构造 `(4, 3, 96, 96)` 随机张量，断言输出形状 `(4, 3)` 且 `count_params(model) == 159523`。
3. **指标零除安全性**：构造第 2 类零预测的极端数组，断言 `macro_precision`、`macro_f1` 落在 `[0.0, 1.0]` 无异常。
4. **GUI 无头异常闭环**：隐藏 Tk 窗口后依次验证：① 未加载模型拦截返回 `None`；② 加载 `best_trash_cnn.pth` 成功；③ 临时 `.txt` 文件被拦截返回 `None`；④ 示例图片正常返回有效类别与 `[0, 1]` 置信度。
