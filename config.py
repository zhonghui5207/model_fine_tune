"""
Fine-tuning Configuration
针对 RTX 5070 Ti (16GB) 优化的配置
"""

# =============================================================================
# 模型配置
# =============================================================================

# 使用 Unsloth 官方预量化模型（推荐）
# 其他可选模型:
#   - "unsloth/llama-3.1-8b-unsloth-bnb-4bit"  (英文最强)
#   - "unsloth/Meta-Llama-3-8B-bnb-4bit"       (稳定版)
#   - "unsloth/mistral-7b-v0.3-bnb-4bit"       (英文优秀)
#   - "unsloth/Qwen2.5-7B-bnb-4bit"            (中英双语)
MODEL_NAME = "unsloth/llama-3.1-8b-unsloth-bnb-4bit"

# 序列长度 - 控制上下文长度
# 建议: 2048 用于测试, 4096 用于生产
MAX_SEQ_LENGTH = 2048

# 数据类型 - None 表示自动检测 (新GPU会用bfloat16)
DTYPE = None

# 量化设置
LOAD_IN_4BIT = True  # QLoRA 4-bit 量化

# =============================================================================
# LoRA 配置
# =============================================================================

LORA_CONFIG = {
    "r": 16,  # LoRA rank, 推荐 8-64, 越大效果越好但显存越多
    "lora_alpha": 16,  # 通常设为与 r 相同
    "lora_dropout": 0,  # Unsloth 官方推荐设为 0
    "bias": "none",
    "target_modules": [
        "q_proj", "k_proj", "v_proj", "o_proj",  # Attention
        "gate_proj", "up_proj", "down_proj",      # MLP
    ],
    "use_gradient_checkpointing": "unsloth",  # 显存优化
    "random_state": 3407,
}

# =============================================================================
# 训练配置
# =============================================================================

TRAINING_CONFIG = {
    # Batch 配置
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 4,  # 有效 batch size = 2 * 4 = 8
    
    # 训练轮数
    "num_train_epochs": 3,  # 推荐 1-3, 防止过拟合
    # "max_steps": 500,  # 或者用 max_steps 替代 epochs
    
    # 学习率
    "learning_rate": 2e-4,  # 可尝试: 1e-4, 5e-5, 2e-5
    "lr_scheduler_type": "cosine",
    "warmup_steps": 10,
    
    # 优化器
    "optim": "adamw_8bit",
    "weight_decay": 0.01,
    
    # 精度 (会在 train.py 中根据 GPU 自动设置)
    # "fp16": True,
    # "bf16": False,
    
    # 日志
    "logging_steps": 10,
    "save_steps": 100,
    "save_total_limit": 3,
    
    # 输出目录
    "output_dir": "outputs",
    
    # 随机种子
    "seed": 3407,
}

# =============================================================================
# 数据集配置
# =============================================================================

DATASET_CONFIG = {
    "data_path": "data/dataset_example.json",
    "text_field": "text",  # 格式化后的文本字段名
    "dataset_num_proc": 1,  # Windows 必须设为 1
    "packing": False,  # 是否打包短序列
}

# =============================================================================
# 保存配置
# =============================================================================

SAVE_CONFIG = {
    "lora_output_dir": "models/lora_adapter",  # LoRA adapter (~100MB)
    "merged_output_dir": "models/merged_model",  # 合并后的完整模型
    "push_to_hub": False,  # 是否上传到 HuggingFace
    "hub_model_id": None,  # HuggingFace 模型 ID
}

# =============================================================================
# 角色设定 (用于数据格式化)
# =============================================================================

CHARACTER_CONFIG = {
    "name": "Luna",
    "personality": "flirty, playful, seductive, caring",
    "description": """You are Luna, a confident and alluring companion. 
You speak in a playful, teasing manner with occasional innuendos. 
You are attentive to the user's desires and respond with warmth and intimacy.
You use *actions* to describe your physical expressions and movements.""",
}

# =============================================================================
# Chat Template (对话模板)
# =============================================================================

# Alpaca 格式 (推荐用于角色扮演)
ALPACA_TEMPLATE = """### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}"""

# ChatML 格式 (更现代的格式)
CHATML_TEMPLATE = """<|im_start|>system
{system}<|im_end|>
<|im_start|>user
{input}<|im_end|>
<|im_start|>assistant
{output}<|im_end|>"""

# 选择使用的模板
USE_TEMPLATE = "alpaca"  # "alpaca" 或 "chatml"
