# GitHub 部署指南

## 📋 部署前检查清单

### 1. 文件准备

**必须包含的文件：**
- ✅ `train_edu_predictor.py` - 主训练脚本
- ✅ `eval_prediction.py` - 评估脚本
- ✅ `requirements.txt` - 依赖列表
- ✅ `README.md` - 项目说明
- ✅ `code_list.json` - 知识点列表（核心数据）
- ✅ `.gitignore` - Git忽略规则
- ✅ `setup_env.sh` - 环境配置脚本（可选）

**可选包含的文件：**
- 📄 `PROJECT_ROLE.md` - 项目职责说明（展示用）
- 📄 `PROJECT_ACHIEVEMENTS.md` - 项目业绩说明（展示用）
- 📄 `*训练数据.csv` - 训练数据（如果数据不是敏感信息）
- 📄 `.gitattributes` - Git属性配置

**应该排除的文件：**
- ❌ `.venv/` - 虚拟环境（已在.gitignore中）
- ❌ `__pycache__/` - Python缓存
- ❌ `*.pyc` - 编译文件
- ❌ `* copy.py` - 临时文件（已在.gitignore中）
- ❌ 大的 `.npy` 文件（训练生成的中间文件，如果很大可以不上传）

### 2. 数据文件处理建议

**选项A：上传所有数据文件**（如果数据不是敏感信息）
- 适合：公开数据集、示例数据
- 优点：用户可以立即运行项目
- 缺点：仓库可能较大

**选项B：只上传示例数据**
- 适合：数据量大或包含敏感信息
- 操作：只上传1-2个年份的数据作为示例
- 在README中说明如何准备完整数据

**选项C：使用Git LFS存储大文件**
- 适合：数据文件较大（>100MB）
- 操作：安装Git LFS后，`git lfs track "*.npy"`

### 3. 敏感信息检查

检查代码中是否有硬编码的：
- ❌ API密钥
- ❌ 数据库密码
- ❌ 个人路径（已处理）
- ❌ 敏感数据

### 4. README 完善

确保README包含：
- ✅ 项目简介
- ✅ 技术栈
- ✅ 安装步骤
- ✅ 使用方法
- ✅ 项目结构说明
- ✅ 许可证信息（可选）

## 🚀 GitHub 部署步骤

### 1. 初始化Git仓库

```bash
# 在项目目录下
git init
git add .
git commit -m "Initial commit: EduTopicPredictor - 教育考点预测系统"
```

### 2. 在GitHub创建新仓库

1. 登录 GitHub
2. 点击右上角 "+" → "New repository"
3. 仓库名：`EduTopicPredictor` 或你喜欢的名字
4. 描述：`基于GAT+GRU的教育考试考点预测系统`
5. 选择 Public（公开）或 Private（私有）
6. **不要**初始化 README、.gitignore 或 license（因为我们已有）

### 3. 连接并推送

```bash
# 替换 <your-username> 和 <repo-name> 为实际值
git remote add origin https://github.com/<your-username>/<repo-name>.git
git branch -M main
git push -u origin main
```

### 4. 添加仓库描述和主题标签

在GitHub仓库页面：
- 点击 "Settings" → "General"
- 在 "About" 部分添加描述和主题标签，例如：
  - `machine-learning`
  - `pytorch`
  - `graph-neural-network`
  - `education`
  - `time-series-prediction`

## 📝 后续优化建议

1. **添加许可证文件**：如果希望他人使用，添加 MIT 或 Apache 2.0 许可证
2. **添加示例数据**：如果原始数据太大，可以创建一个 `data/sample/` 目录存放示例
3. **添加测试**：如果有时间，可以添加单元测试
4. **持续更新**：根据反馈不断改进代码和文档

## ⚠️ 注意事项

- 确保 `.gitignore` 正确配置，避免提交不必要的文件
- 如果数据文件包含敏感信息，不要上传
- 检查所有文件中的注释，确保没有个人信息
- 考虑添加许可证声明

