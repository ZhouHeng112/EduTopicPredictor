import os
import re
import glob
import json
import numpy as np
import pandas as pd

from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


# ==============================
# 一些配置（你可以按需要改）
# ==============================

# 训练时“最多”看多少年历史来预测下一年（如果年份不够会自动缩短）
HISTORY_TRAIN_YEARS = 4   # 比如最多用 4 年历史

# 训练数据 CSV 的文件名模式（当前目录下）
CSV_PATTERN = "*训练数据.csv"

# CSV 里代表大纲编号的列名
CODE_COL_NAME = "对应大纲考点"


# ==============================
# 1. 模型定义（基本不动）
# ==============================


class TaxonomyEncoder(nn.Module):
    """
    用 GAT 对固定的知识点图谱做编码：
    输入: 可学习初始向量 -> 输出: 每个节点的嵌入 e_k
    """

    def __init__(self, num_nodes, hidden_dim, heads=4):
        super().__init__()
        self.node_feat = nn.Embedding(num_nodes, 1)  # 也可以换成更复杂的初始特征
        self.gat = GATConv(
            in_channels=1, out_channels=hidden_dim, heads=heads, concat=True
        )  # 输出维度 = hidden_dim * heads

        self.out_dim = hidden_dim * heads

    def forward(self, edge_index):
        # x: [N, 1]
        x = self.node_feat.weight  # (N, 1)
        # GATConv 期望: x: [N, Fin], edge_index: [2, E]
        node_emb = self.gat(x, edge_index)  # (N, hidden_dim * heads)
        return node_emb


class EduPredictor(nn.Module):
    def __init__(self, num_nodes, hidden_dim, heads=4):
        super().__init__()
        # 1. 图编码器: 得到每个知识点的 embedding
        self.tax_encoder = TaxonomyEncoder(num_nodes, hidden_dim, heads=heads)

        # GAT 输出维度
        self.node_emb_dim = hidden_dim * heads

        # 2. 时序编码器: 输入每年的"考试向量" h_t
        self.gru = nn.GRU(
            input_size=self.node_emb_dim, hidden_size=hidden_dim, batch_first=True
        )

        # 3. 把 GRU 的 hidden 投射回 node_emb_dim，方便和节点做点积
        self.to_node_space = nn.Linear(hidden_dim, self.node_emb_dim)

        # 可选 bias
        self.node_bias = nn.Parameter(torch.zeros(num_nodes))

        self.num_nodes = num_nodes

    def forward(self, x_sequence, edge_index):
        """
        x_sequence: [B, T, N] 或 [B, T, N, 1]
        edge_index: [2, E]
        返回:
            pred_dist: [B, N]  下一年的知识点分布
        """
        if x_sequence.dim() == 4:
            # [B, T, N, 1] -> [B, T, N]
            x_sequence = x_sequence.squeeze(-1)

        B, T, N = x_sequence.shape
        assert N == self.num_nodes, "节点数不一致"

        # 1. 图谱编码: 得到所有节点 embedding e_k
        node_emb = self.tax_encoder(edge_index)  # [N, D]

        # 2. 计算每一年考试的向量表示 h_t
        # 先把每年的频数转成概率（按年归一化）
        x_sum = x_sequence.sum(dim=-1, keepdim=True) + 1e-8  # [B, T, 1]
        y_seq = x_sequence / x_sum  # [B, T, N]

        # exam_emb_t = sum_k y_t(k) * e_k
        exam_emb = torch.matmul(y_seq, node_emb)  # [B, T, D]

        # 3. GRU 做时序建模
        gru_out, h_last = self.gru(exam_emb)  # h_last: [1, B, hidden_dim]
        h_last = h_last.squeeze(0)  # [B, hidden_dim]

        # 4. 解码为对所有节点的 logits
        z = self.to_node_space(h_last)  # [B, D]
        logits = torch.matmul(z, node_emb.t()) + self.node_bias  # [B, N]

        # 5. softmax 得到完整概率分布
        prob = F.softmax(logits, dim=-1)  # [B, N]
        return prob


# ==============================
# 2. 根据 code_list 构建 edge_index（原样）
# ==============================


def build_edge_index_from_codes(codes, use_level=(1, 2, 3)):
    """
    根据大纲编号的前缀构造图的边:
    - 同一个 "篇" (1.*.*.*) 内的叶子互连
    - 同一个 "章" (1.1.*.*) 内的叶子互连
    - 同一个 "节" (1.1.2.*) 内的叶子互连
    """
    n = len(codes)
    edges = set()

    for L in use_level:
        groups = defaultdict(list)
        for idx, code in enumerate(codes):
            parts = code.split(".")
            if len(parts) < L:
                key = tuple(parts)
            else:
                key = tuple(parts[:L])
            groups[key].append(idx)

        for _, idx_list in groups.items():
            if len(idx_list) <= 1:
                continue
            # 全连接（无向）
            for i in idx_list:
                for j in idx_list:
                    if i != j:
                        edges.add((i, j))

    if not edges:
        raise ValueError("构造出来的 edge 为空，检查 codes 是否正常")

    src, dst = zip(*edges)
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    return edge_index


# ==============================
# 3. 新增：从每年 CSV 自动构建训练数据
# ==============================

def find_year_files(pattern=CSV_PATTERN):
    """
    在当前目录下按模式匹配所有 *训练数据.csv 文件，
    从文件名里用正则抽出年份（4 位数字），返回排序后的列表 [(year, path), ...]
    """
    files = glob.glob(pattern)
    result = []
    for path in files:
        fname = os.path.basename(path)
        m = re.search(r"(\d{4})", fname)
        if not m:
            continue
        year = int(m.group(1))
        result.append((year, path))

    result.sort(key=lambda x: x[0])
    if not result:
        raise RuntimeError(f"当前目录下没有匹配 {pattern} 的文件，例如 2018训练数据.csv")
    return result


def build_year_vector_from_csv(csv_path, codes, code_col=CODE_COL_NAME):
    """
    从某一年训练数据 CSV 里，统计每个大纲考点的题目数量，返回 [N] 向量。
    """
    df = pd.read_csv(csv_path, encoding="utf-8")
    if code_col not in df.columns:
        raise ValueError(f"{csv_path} 中找不到列 '{code_col}'，实际列为: {list(df.columns)}")

    code2idx = {c: i for i, c in enumerate(codes)}
    counts = np.zeros(len(codes), dtype=np.float32)
    unknown = {}

    for cell in df[code_col].astype(str):
        cell = cell.strip()
        if not cell or cell.lower() == "nan":
            continue
        # 支持一个题多个考点，逗号/顿号/空格分隔
        parts = re.split(r"[，,;、\s]+", cell)
        for code in parts:
            code = code.strip()
            if not code:
                continue
            idx = code2idx.get(code)
            if idx is not None:
                counts[idx] += 1
            else:
                unknown[code] = unknown.get(code, 0) + 1

    if unknown:
        print(f"[警告] {os.path.basename(csv_path)} 中有 {len(unknown)} 个在 code_list 里找不到的考点（只显示前 5 个）：")
        for i, (k, v) in enumerate(unknown.items()):
            if i >= 5:
                print("    ... 其余省略")
                break
            print(f"    {k} : {v} 道题")

    total = counts.sum()
    if total <= 0:
        raise ValueError(f"{csv_path} 统计出来总题数为 0，请检查 '{code_col}' 列内容。")

    return counts  # 不归一化也没关系，模型里会按年归一化


def build_train_tensors_from_years(
    year_files,
    codes,
    history_train_years=HISTORY_TRAIN_YEARS,
):
    """
    根据若干年 (year, csv) 构造：
      - x_train: [B, T_in, N]
      - y_train: [B, N]
      - x_all:   [1, T_pred, N]  用于预测“下一张卷子”

    自适应逻辑：
    - 训练：history_train_years 是“最多看多少年”，年份不够会自动缩短；
      只要 >= 2 年数据就可以训练。
    - 预测：永远使用“全部年份”来预测下一张卷子，不再受任何上限限制。
    """
    # 1. 先把每一年的向量算出来
    year2vec = {}
    for year, path in year_files:
        vec = build_year_vector_from_csv(path, codes)
        year2vec[year] = vec
        print(f"year {year} from {os.path.basename(path)}  -> 总题数={int(vec.sum())}")

    years = sorted(year2vec.keys())
    print(f"\n参与训练的年份：{years}")

    N = len(codes)
    total_years = len(years)

    # ---- 动态确定训练窗口长度 T_in ----
    if total_years < 2:
        raise RuntimeError(
            f"年份数量={total_years} 太少，至少需要 2 年数据（一个做输入，一个做目标）。"
        )

    # 实际使用的历史长度 = min(配置上限, 能支持的最大长度)
    # 能支持的最大长度 = total_years - 1  （最后一年要留作目标）
    T_in = min(history_train_years, total_years - 1)
    print(f"训练时实际使用的历史长度 T_in = {T_in} 年（配置上限={history_train_years}）")

    # 2. 构造滑动窗口训练样本
    xs = []
    ys = []
    for i in range(total_years - T_in):
        input_years = years[i: i + T_in]
        target_year = years[i + T_in]

        x = np.stack([year2vec[y] for y in input_years], axis=0)  # [T_in, N]
        y = year2vec[target_year]  # [N]

        xs.append(x)
        ys.append(y)
        print(f"训练样本: 用 {input_years} -> 预测 {target_year}")

    x_train = np.stack(xs, axis=0)  # [B, T_in, N]
    y_train = np.stack(ys, axis=0)  # [B, N]
    print(f"\nx_train shape = {x_train.shape}  (B={x_train.shape[0]}, T={x_train.shape[1]}, N={N})")
    print(f"y_train shape = {y_train.shape}")

    # 3. 构造 x_all：用于预测“下一张卷子”，使用全部年份（完全自适应）
    used_years_for_pred = years[:]  # 所有年份
    x_all = np.stack([year2vec[y] for y in used_years_for_pred], axis=0)  # [T_pred, N]
    x_all = x_all[None, :, :]  # [1, T_pred, N]
    print(f"\nx_all shape = {x_all.shape} (用于预测，使用全部年份：{used_years_for_pred})")

    # 方便你调试/复用，也可以顺便存一份 .npy
    np.save("x_train.npy", x_train)
    np.save("y_train.npy", y_train)
    np.save("x_all.npy", x_all)
    print("已把构造好的 x_train/y_train/x_all 保存为 .npy（可选）。")

    return x_train, y_train, x_all, years, used_years_for_pred


# ==============================
# 4. 训练 & 预测脚本（主体不变，只是数据改成自动生成）
# ==============================

def main():
    # ---- 4.1 设备选择（M3 Pro 建议用 mps）----
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("Using device:", device)

    # ---- 4.2 加载大纲编号（code_list）----
    with open("code_list.json", "r", encoding="utf-8") as f:
        codes = json.load(f)  # list[str], len = N
    num_nodes = len(codes)
    print("num_nodes =", num_nodes)

    # 构建图的 edge_index
    edge_index = build_edge_index_from_codes(codes, use_level=(1, 2, 3))
    edge_index = edge_index.to(device)
    print("edge_index shape:", edge_index.shape)

    # ---- 4.3 自动从每年 CSV 构建训练数据 ----
    year_files = find_year_files(CSV_PATTERN)
    x_train, y_train, x_all, years, pred_hist_years = build_train_tensors_from_years(
        year_files,
        codes,
        history_train_years=HISTORY_TRAIN_YEARS,
    )

    x_train_t = torch.from_numpy(x_train).float().to(device)  # [B, T_in, N]
    y_train_t = torch.from_numpy(y_train).float().to(device)  # [B, N]
    x_all_t = torch.from_numpy(x_all).float().to(device)      # [1, T_pred, N]

    # ---- 4.4 初始化模型 ----
    hidden_dim = 64
    heads = 2
    model = EduPredictor(num_nodes=num_nodes, hidden_dim=hidden_dim, heads=heads).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    # ---- 4.5 训练循环（这次 B 可以 >1 了）----
    model.train()
    num_epochs = 200

    for epoch in range(1, num_epochs + 1):
        optimizer.zero_grad()

        pred = model(x_train_t, edge_index)  # [B, N]

        # 损失：目标是 y_train_t（下一年的真实分布）
        eps = 1e-8
        loss = -((y_train_t * (pred + eps).log()).sum(dim=-1).mean())

        loss.backward()
        optimizer.step()

        if epoch % 20 == 0 or epoch == 1:
            with torch.no_grad():
                pred_np = pred[0].detach().cpu().numpy()
            top_idx = pred_np.argsort()[::-1][:3]
            top_items = [(codes[i], float(pred_np[i])) for i in top_idx]
            print(f"Epoch {epoch:3d}, loss={loss.item():.6f}, top3={top_items}")

    # ---- 4.6 用全部历史年份预测“下一张卷子” ----
    model.eval()
    with torch.no_grad():
        next_prob = model(x_all_t, edge_index)[0].cpu().numpy()  # [N]

    next_prob = next_prob / (next_prob.sum() + 1e-8)

    K = 50
    idx_sorted = next_prob.argsort()[::-1][:K]
    print("\n===== 预测：下一张卷子最可能考的 Top-{} 细目 =====".format(K))
    print(f"(使用的历史年份: {pred_hist_years})")
    for rank, idx in enumerate(idx_sorted, start=1):
        code = codes[idx]
        p = next_prob[idx]
        print(f"Top{rank:2d}: {code:8s}  概率≈ {p:.4f}")

    np.save("pred_next_probs.npy", next_prob)
    print("\n预测分布已保存到 pred_next_probs.npy")


if __name__ == "__main__":
    main()