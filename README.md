## EduTopicPredictor - 教育考点预测系统

### 项目简介

**EduTopicPredictor** 是一个基于深度学习的教育考试考点预测系统。该系统利用历年考试数据，通过图神经网络（GAT）对知识点体系进行建模，结合时序模型（GRU）学习考点分布的变化规律，从而预测下一年考试中各个知识点的出现概率。

**核心特性：**
- 🧠 **图谱编码**：使用 GAT（图注意力网络）建模知识点之间的层次关系
- ⏱️ **时序预测**：通过 GRU 学习历史考点分布的时序模式
- 📊 **多维评估**：提供交叉熵、RMSE、Top-K 命中率等多种评估指标
- 📈 **概率输出**：输出每个知识点在下一年的考试概率分布

**技术栈：** PyTorch、torch-geometric、NumPy、Pandas

---

---

## 📁 项目结构

```
.
├── train_edu_predictor.py    # 主训练脚本
├── eval_prediction.py        # 预测结果评估脚本
├── requirements.txt          # Python依赖包列表
├── setup_env.sh             # 环境配置脚本（可选）
├── README.md                # 项目说明文档
├── PROJECT_ROLE.md          # 项目职责说明
├── PROJECT_ACHIEVEMENTS.md  # 项目业绩说明
├── code_list.json           # 知识点编号列表
├── *训练数据.csv            # 各年度训练数据（2018-2024）
└── *.npy                    # 训练数据和预测结果（由脚本生成）
```

## 🚀 快速开始

### 1. 克隆仓库

```bash
git clone <your-repo-url>
cd EduTopicPredictor
```

### 2. 创建虚拟环境（推荐）

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

> **注意**：如果安装 `torch` 或 `torch-geometric` 时遇到问题（特别是在 macOS/Apple 芯片上），请参考 [PyTorch 官方安装指南](https://pytorch.org/get-started/locally/)。

### 4. 准备数据

确保以下文件位于项目根目录：

- `code_list.json` - 知识点编号列表（必须）
- `*训练数据.csv` - 各年度训练数据文件（例如：2018训练数据.csv、2019训练数据.csv 等）

### 5. 训练模型

```bash
python train_edu_predictor.py
```

训练完成后，会生成 `pred_next_probs.npy` 文件，包含对下一年的预测结果。

### 6. 评估预测结果

```bash
python eval_prediction.py <年份>训练数据.csv
# 例如：python eval_prediction.py 2021训练数据.csv
```

## 📊 使用示例

训练模型并查看预测结果：

```bash
# 1. 训练模型
python train_edu_predictor.py

# 2. 评估预测结果（使用2021年真实数据）
python eval_prediction.py 2021训练数据.csv
```

## 🔧 配置说明

在 `train_edu_predictor.py` 中可以调整以下配置：

- `HISTORY_TRAIN_YEARS`: 训练时使用的历史年份数（默认：4）
- `hidden_dim`: 模型隐藏层维度（默认：64）
- `heads`: GAT 注意力头数（默认：2）
- `num_epochs`: 训练轮数（默认：200）

## 📝 相关文档

- [项目职责说明](PROJECT_ROLE.md) - 详细的项目开发职责
- [项目业绩说明](PROJECT_ACHIEVEMENTS.md) - 项目成果和技术亮点

## 📄 许可证

[根据你的需要添加许可证信息]

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！


