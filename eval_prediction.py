# eval_prediction.py
# 只做两件事：
# 1. 读 pred_next_probs.npy + code_list.json
# 2. 问你要真实来年 CSV（支持 Finder 拖进终端），然后做评估

import os
import sys
import json
import re
import numpy as np
import pandas as pd

PRED_FILE = "pred_next_probs.npy"
CODES_FILE = "code_list.json"
TOPK_LIST = [5, 10, 20, 50]


def load_codes(path):
    with open(path, "r", encoding="utf-8") as f:
        codes = json.load(f)
    return codes


def load_pred_probs(path, num_nodes):
    arr = np.load(path)
    if arr.ndim == 2:
        arr = arr[0]
    if arr.shape[0] != num_nodes:
        raise ValueError(f"预测维度 {arr.shape[0]} 和 N={num_nodes} 不一致")
    arr = arr.astype(np.float64)
    s = arr.sum()
    if s <= 0:
        raise ValueError("预测和为 0，有问题")
    return arr / s


def build_real_from_csv(csv_path, codes):
    df = pd.read_csv(csv_path, encoding="utf-8")
    if "对应大纲考点" not in df.columns:
        raise ValueError(f"{csv_path} 中找不到列 '对应大纲考点'")
    code2idx = {c: i for i, c in enumerate(codes)}
    counts = np.zeros(len(codes), dtype=np.int64)
    unknown = {}

    for cell in df["对应大纲考点"].astype(str):
        cell = cell.strip()
        if not cell or cell == "nan":
            continue
        parts = re.split(r"[，,;、\s]+", cell)
        for code in parts:
            code = code.strip()
            if not code:
                continue
            if code in code2idx:
                counts[code2idx[code]] += 1
            else:
                unknown[code] = unknown.get(code, 0) + 1

    total = counts.sum()
    if total == 0:
        raise ValueError(f"{csv_path} 统计总题数为 0")
    probs = counts / total
    return counts, probs, unknown, int(total)


def cross_entropy(p_real, p_pred, eps=1e-12):
    p_pred_safe = np.clip(p_pred, eps, 1.0)
    return float(-np.sum(p_real * np.log(p_pred_safe)))


def topk_metrics(real_counts, pred_probs, ks):
    pos_idx = np.where(real_counts > 0)[0]
    num_pos = len(pos_idx)
    results = {}
    for k in ks:
        topk_idx = np.argsort(-pred_probs)[:k]
        hit = np.intersect1d(pos_idx, topk_idx)
        num_hit = len(hit)
        precision = num_hit / k if k > 0 else 0.0
        recall = num_hit / num_pos if num_pos > 0 else 0.0
        results[k] = {"num_hit": num_hit, "precision": precision, "recall": recall}
    return num_pos, results


def print_topk_detail(k, codes, pred_probs, real_counts, year_str=""):
    idx_sorted = np.argsort(-pred_probs)[:k]
    print(f"\n=== Top-{k} 预测明细（{year_str} 年真实题目情况） ===")
    for rank, idx in enumerate(idx_sorted, start=1):
        code = codes[idx]
        p = pred_probs[idx]
        c = real_counts[idx]
        flag = "✓" if c > 0 else " "
        print(f"Top{rank:2d}: {code:10s}  p_pred={p:.4f}  real_cnt={int(c):3d}  {flag}")


def main():
    # 1. 加载 code_list
    print(f"加载知识点编号：{CODES_FILE}")
    codes = load_codes(CODES_FILE)
    N = len(codes)
    print(f"知识点总数 N = {N}")

    # 2. 获取真实 CSV 路径（支持命令行参数或交互式输入）
    if len(sys.argv) > 1:
        csv_path = sys.argv[1].strip().strip('"').strip("'")
    else:
        print("\n请把【真实来年试卷的逐题 CSV】从 Finder 拖进终端，然后回车。")
        print("例如：2022训练数据.csv 或 /Users/heng/model/2022训练数据.csv")
        print("（提示：你也可以直接运行: python eval_prediction.py 2021训练数据.csv）\n")
        while True:
            path = input("> ").strip()
            path = path.strip('"').strip("'")
            if os.path.exists(path) and path.lower().endswith(".csv"):
                csv_path = path
                break
            print(f"路径无效或不是 CSV 文件：{path}")
            print("请重新从 Finder 拖进来，然后按回车。")
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"文件不存在：{csv_path}")
    if not csv_path.lower().endswith(".csv"):
        raise ValueError(f"文件必须是 CSV 格式：{csv_path}")

    basename = os.path.basename(csv_path)
    m = re.search(r"(\d{4})", basename)
    year_str = m.group(1) if m else basename

    # 3. 构造真实分布
    print(f"\n从 {csv_path} 中统计 {year_str} 年真实考点分布...")
    real_counts, real_probs, unknown_codes, total_q = build_real_from_csv(csv_path, codes)
    print(f"{year_str} 年总题数: {total_q}")
    print(f"真实有考到的知识点个数: {(real_counts > 0).sum()}")

    if unknown_codes:
        print("\n注意：发现一些在 code_list 中未找到的考点（只列前 10 个）：")
        for i, (code, cnt) in enumerate(unknown_codes.items()):
            if i >= 10:
                print("  ... 其余省略")
                break
            print(f"  {code} : {cnt} 道题")

    # 4. 加载预测分布
    print(f"\n加载预测结果：{PRED_FILE}")
    p_pred = load_pred_probs(PRED_FILE, N)

    # 5. 全局指标
    ce = cross_entropy(real_probs, p_pred)
    rmse = float(np.sqrt(np.mean((real_probs - p_pred) ** 2)))
    std_real = np.std(real_probs)
    std_pred = np.std(p_pred)
    corr = float("nan") if std_real < 1e-12 or std_pred < 1e-12 else float(
        np.corrcoef(real_probs, p_pred)[0, 1]
    )

    print("\n===== 全局指标（对真实分布的拟合情况） =====")
    print(f"交叉熵  H(real, pred) : {ce:.6f}")
    print(f"均方根误差 RMSE      : {rmse:.6f}")
    print(f"相关系数 corr        : {corr:.4f}")

    # 6. Top-K 命中
    num_pos, metrics = topk_metrics(real_counts, p_pred, TOPK_LIST)
    print("\n===== Top-K 命中情况（按是否真实考到） =====")
    print(f"真实有考到的知识点数量: {num_pos}")
    for k in TOPK_LIST:
        m = metrics[k]
        print(
            f"K={k:2d}: 命中数={m['num_hit']:2d}, "
            f"precision@{k}={m['precision']:.3f}, recall@{k}={m['recall']:.3f}"
        )

    # 7. Top-50 明细
    print_topk_detail(50, codes, p_pred, real_counts, year_str)


if __name__ == "__main__":
    main()