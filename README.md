# 🦥 NSFW Chat Model Fine-tuning Project

基于 **Unsloth** 的 NSFW 角色聊天模型微调项目，针对 **RTX 5070 Ti (16GB)** 优化。

## 📁 项目结构

```
model_fine_tune/
├── README.md                 # 本文件
├── requirements.txt          # Python 依赖
├── train.py                  # 主训练脚本
├── inference.py              # 推理测试脚本
├── config.py                 # 配置文件
├── data/
│   ├── dataset_example.json  # 数据集示例
│   └── README.md             # 数据集格式说明
├── outputs/                  # 训练输出目录
└── models/                   # 保存的模型目录
```

## 🚀 快速开始

### 1. 安装环境

```bash
# 创建虚拟环境（推荐）
python -m venv venv
venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 准备数据集

编辑 `data/dataset_example.json`，添加你的训练数据。格式参考 `data/README.md`。

### 3. 配置训练参数

编辑 `config.py` 修改模型、训练参数等。

### 4. 开始训练

```bash
python train.py
```

### 5. 测试模型

```bash
python inference.py
```

## 💡 针对 RTX 5070 Ti 的优化

- 使用 **QLoRA 4-bit** 量化，显存占用 ~10-12GB
- 启用 **gradient checkpointing** 进一步节省显存
- 使用 **Unsloth 动态4bit** 量化模型，精度更高

## 📚 参考资料

- [Unsloth 官方文档](https://docs.unsloth.ai/)
- [Blackwell GPU 指南](https://docs.unsloth.ai/basics/training-llms-with-blackwell-rtx-50-series-and-unsloth)
- [微调指南](https://docs.unsloth.ai/get-started/fine-tuning-guide)
