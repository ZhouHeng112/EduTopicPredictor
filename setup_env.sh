#!/usr/bin/env bash

set -e

# 获取脚本所在目录
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo ">>> 创建并激活虚拟环境 .venv"
python3 -m venv .venv
source .venv/bin/activate

echo ">>> 升级 pip"
python -m pip install --upgrade pip

echo ">>> 安装依赖包（从 requirements.txt）"
pip install -r requirements.txt

echo ">>> 环境配置完成！"
echo ""
echo "使用以下命令激活环境并运行："
echo "  source .venv/bin/activate  # Windows: .venv\\Scripts\\activate"
echo "  python train_edu_predictor.py"


