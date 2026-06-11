# Emotion Recognition in Conversation (ERC) with Dialog-Aware GNN

基于 RoBERTa 的对话情感识别系统，在原版 EmoBERTa 基础上增加了 Dialog-Aware GNN 改进模型与 Web 可视化界面。

---

##  项目结构

```
.
├── train_erc_text_full.py         # 原版完整训练脚本
├── train_erc_text_hp.py           # 原版超参搜索脚本
├── train_erc_dialog_gnn.py        # 改进版完整训练脚本（Dialog-Aware GNN）
├── train_erc_dialog_hp_gnn.py     # 改进版超参搜索脚本（Dialog-Aware GNN）
├── gnn_web_visualizer.py          # Web 可视化界面（Gradio）
├── train-erc-text.yaml            # 训练配置文件
└── README.md                      # 本文件
```

---

##  环境配置

推荐使用 Python 3.8+ 和 CUDA 11.7 或更高版本。创建并激活虚拟环境后安装依赖：

```bash
pip install -r requirements.txt
```

---

##  1. 原版基线模型

### 说明
使用 RoBERTa 进行纯文本情感分类，通过拼接上下文对话（`speaker_mode` + `num_past_utterances` / `num_future_utterances`）作为输入。

### 运行完整训练

```bash
python train_erc_text_full.py --OUTPUT-DIR ./results/meld_baseline_seed42 --SEED 42
```

### 运行超参搜索

```bash
python train_erc_text_hp.py --OUTPUT-DIR ./results/meld_baseline_hp --SEED 42
```

### 关键参数

| 参数 | 说明 |
|------|------|
| `OUTPUT-DIR` | 输出目录（需包含 `hp.json` 最优超参） |
| `SEED` | 随机种子 |
| `DATASET` | 数据集名称（配置文件中指定） |
| `BATCH_SIZE` | 训练批次大小 |
| `NUM_TRAIN_EPOCHS` | 训练轮数 |
| `WEIGHT_DECAY` | 权重衰减 |
| `WARMUP_RATIO` | 学习率预热比例 |

---

##  2. Dialog-Aware GNN 改进模型

### 改进点

| 特性 | 原版 | 改进版 |
|------|------|--------|
| 上下文建模 | 文本拼接 | **Dialog-Aware GAT 图注意力网络** |
| 说话人信息 | 文本标记 | **Speaker Embedding** |
| 对话结构 | 隐式 | **显式对话图（Dialog ID + Position）** |
| 边类型 | 无 | **自环 / 同说话人 / 跨说话人** |

### 核心组件

#### DialogAwareGATLayer
- **多头图注意力**：`num_heads` 个注意力头并行计算
- **对话掩码**：仅同一段对话内的 utterance 互相连接
- **说话人感知边偏置**：
  - `0` = 自环边（self-loop）
  - `1` = 同说话人边（same speaker）
  - `2` = 跨说话人边（different speaker）
- **双向传播**：匹配原版文本拼接的上下文建模方式

#### DialogAwareEmoBERTa
- RoBERTa 编码器提取 utterance 表示
- Speaker Embedding 注入说话人信息
- 多层 GAT 进行对话内信息传播
- 分类器输出情感标签

### 运行完整训练

```bash
python train_erc_dialog_gnn.py --OUTPUT-DIR ./results/meld_gnn_seed42 --SEED 42
```

### 运行超参搜索

```bash
python train_erc_dialog_hp_gnn.py --OUTPUT-DIR ./results/meld_gnn_hp --SEED 42
```

### 额外配置（YAML 中可添加）

```yaml
gnn_heads: 4        # GAT 注意力头数
gnn_layers: 2       # GAT 层数（默认 2 层）
```

### 数据集适配

`DialogErcTextDataset` 自动探测并构建：
- `dialog_ids`：对话 ID（同一段对话共享）
- `speaker_ids`：说话人 ID（频率 < 3 的说话人映射为 UNK）
- `utterance_positions`：话语在对话中的位置

支持从内存、DataFrame、磁盘 JSON 多种方式加载原始数据。

---

##  3. Web 可视化界面

### 说明
基于 Gradio 的交互式 Web 界面，无需 Qt 依赖，支持：
- 📝 输入多轮对话文本
- 🎭 实时情感预测与置信度展示
- 📊 情感分布统计图表
- 🃏 卡片视图 / 📋 表格视图 双模式切换

### 运行

```bash
# 启动本地服务
python gnn_web_visualizer.py --model_path ./results/meld_gnn_seed42/best_model.pt

# 启动并生成公网链接
python gnn_web_visualizer.py --model_path ./results/meld_gnn_seed42/best_model.pt --share

# 指定端口
python gnn_web_visualizer.py --model_path ./best_model.pt --port 7861
```

### 输入格式

```
Speaker1: 对话内容1
Speaker2: 对话内容2
Speaker1: 对话内容3
```

### 界面预览

| 功能 | 描述 |
|------|------|
| **Card View** | 双列卡片布局，含表情图标、说话人、情感标签、置信度及情感分布条形图 |
| **Table View** | 简洁表格，适合长对话快速浏览 |
| **Example Button** | 一键加载示例对话，快速体验 |

---

##  评估指标

所有模型均输出以下指标（以 `eval_f1_weighted` 为最优模型选择标准）：

- `eval_accuracy`
- `eval_f1_weighted`
- `eval_f1_macro`
- `eval_precision`
- `eval_recall`

结果保存至：
- `val-results.json`：验证集结果
- `test-results.json`：测试集结果
- `best_model.pt`：最优模型权重

---

##  注意事项

1. **Speaker 过滤**：GNN 模型中频率 < 3 的说话人会被映射为 UNK（索引 0），以减少稀疏性
2. **GNN 层数**：默认 2 层，可在 YAML 中通过 `gnn_layers` 调整
3. **显存**：GNN 模型在批次内构建全连接图，建议适当控制 `BATCH_SIZE`
4. **模型兼容性**：`gnn_web_visualizer.py` 自动从 `state_dict` 推断 `num_speakers`、`gnn_heads`、`gnn_layers`

---

##  引用

本项目基于以下技术构建：
- [RoBERTa] —— 预训练语言模型
- [Hugging Face Transformers] —— 模型训练框架
- [Gradio] —— Web 可视化

---

##  原项目

本项目基于 [tae898/erc](https://github.com/tae898/erc/) 进行改进与扩展。
