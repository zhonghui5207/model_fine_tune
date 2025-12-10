"""
Unsloth Fine-tuning Training Script
针对 RTX 5070 Ti (Blackwell) 优化

Usage:
    python train.py
"""

import torch
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments

from config import (
    MODEL_NAME, MAX_SEQ_LENGTH, DTYPE, LOAD_IN_4BIT,
    LORA_CONFIG, TRAINING_CONFIG, DATASET_CONFIG, SAVE_CONFIG,
    CHARACTER_CONFIG, ALPACA_TEMPLATE, CHATML_TEMPLATE, USE_TEMPLATE
)


def load_model():
    """加载模型和分词器"""
    print(f"🚀 Loading model: {MODEL_NAME}")
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=DTYPE,
        load_in_4bit=LOAD_IN_4BIT,
    )
    
    print("✅ Model loaded successfully!")
    print(f"   - Max sequence length: {MAX_SEQ_LENGTH}")
    print(f"   - 4-bit quantization: {LOAD_IN_4BIT}")
    
    return model, tokenizer


def add_lora_adapter(model):
    """添加 LoRA 适配器"""
    print("\n🔧 Adding LoRA adapter...")
    
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_CONFIG["r"],
        target_modules=LORA_CONFIG["target_modules"],
        lora_alpha=LORA_CONFIG["lora_alpha"],
        lora_dropout=LORA_CONFIG["lora_dropout"],
        bias=LORA_CONFIG["bias"],
        use_gradient_checkpointing=LORA_CONFIG["use_gradient_checkpointing"],
        random_state=LORA_CONFIG["random_state"],
    )
    
    # 打印可训练参数数量
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✅ LoRA adapter added!")
    print(f"   - Trainable parameters: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")
    print(f"   - LoRA rank: {LORA_CONFIG['r']}")
    
    return model


def load_and_format_dataset(tokenizer):
    """加载并格式化数据集"""
    print(f"\n📊 Loading dataset from: {DATASET_CONFIG['data_path']}")
    
    dataset = load_dataset(
        "json", 
        data_files=DATASET_CONFIG["data_path"], 
        split="train"
    )
    
    print(f"   - Total samples: {len(dataset)}")
    
    # 根据配置选择模板
    if USE_TEMPLATE == "chatml":
        def formatting_func(examples):
            texts = []
            for i in range(len(examples["input"])):
                system = examples.get("instruction", [CHARACTER_CONFIG["description"]] * len(examples["input"]))[i]
                if not system:
                    system = CHARACTER_CONFIG["description"]
                    
                text = CHATML_TEMPLATE.format(
                    system=system,
                    input=examples["input"][i],
                    output=examples["output"][i]
                )
                texts.append(text)
            return {"text": texts}
    else:  # alpaca
        def formatting_func(examples):
            texts = []
            for i in range(len(examples["input"])):
                instruction = examples.get("instruction", [CHARACTER_CONFIG["description"]] * len(examples["input"]))[i]
                if not instruction:
                    instruction = CHARACTER_CONFIG["description"]
                    
                text = ALPACA_TEMPLATE.format(
                    instruction=instruction,
                    input=examples["input"][i],
                    output=examples["output"][i]
                )
                texts.append(text)
            return {"text": texts}
    
    # 应用格式化
    dataset = dataset.map(
        formatting_func, 
        batched=True,
        num_proc=DATASET_CONFIG["dataset_num_proc"]
    )
    
    print("✅ Dataset formatted!")
    print(f"   - Template: {USE_TEMPLATE}")
    
    # 打印一个样本
    print("\n📝 Sample data:")
    print("-" * 50)
    print(dataset[0]["text"][:500] + "..." if len(dataset[0]["text"]) > 500 else dataset[0]["text"])
    print("-" * 50)
    
    return dataset


def create_trainer(model, tokenizer, dataset):
    """创建训练器"""
    print("\n⚙️ Creating trainer...")
    
    # 检测 GPU 支持的精度
    use_bf16 = torch.cuda.is_bf16_supported()
    print(f"   - Using {'bf16' if use_bf16 else 'fp16'} precision")
    
    training_args = TrainingArguments(
        per_device_train_batch_size=TRAINING_CONFIG["per_device_train_batch_size"],
        gradient_accumulation_steps=TRAINING_CONFIG["gradient_accumulation_steps"],
        num_train_epochs=TRAINING_CONFIG.get("num_train_epochs", 3),
        max_steps=TRAINING_CONFIG.get("max_steps", -1),
        learning_rate=TRAINING_CONFIG["learning_rate"],
        lr_scheduler_type=TRAINING_CONFIG["lr_scheduler_type"],
        warmup_steps=TRAINING_CONFIG["warmup_steps"],
        optim=TRAINING_CONFIG["optim"],
        weight_decay=TRAINING_CONFIG["weight_decay"],
        fp16=not use_bf16,
        bf16=use_bf16,
        logging_steps=TRAINING_CONFIG["logging_steps"],
        save_steps=TRAINING_CONFIG["save_steps"],
        save_total_limit=TRAINING_CONFIG["save_total_limit"],
        output_dir=TRAINING_CONFIG["output_dir"],
        seed=TRAINING_CONFIG["seed"],
    )
    
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field=DATASET_CONFIG["text_field"],
        max_seq_length=MAX_SEQ_LENGTH,
        dataset_num_proc=DATASET_CONFIG["dataset_num_proc"],
        packing=DATASET_CONFIG["packing"],
        args=training_args,
    )
    
    print("✅ Trainer created!")
    effective_batch = TRAINING_CONFIG["per_device_train_batch_size"] * TRAINING_CONFIG["gradient_accumulation_steps"]
    print(f"   - Effective batch size: {effective_batch}")
    print(f"   - Learning rate: {TRAINING_CONFIG['learning_rate']}")
    
    return trainer


def save_model(model, tokenizer):
    """保存模型"""
    print("\n💾 Saving model...")
    
    # 保存 LoRA adapter
    lora_path = SAVE_CONFIG["lora_output_dir"]
    model.save_pretrained(lora_path)
    tokenizer.save_pretrained(lora_path)
    print(f"✅ LoRA adapter saved to: {lora_path}")
    
    # 可选: 保存合并后的完整模型
    if SAVE_CONFIG.get("merged_output_dir"):
        merged_path = SAVE_CONFIG["merged_output_dir"]
        print(f"   Merging and saving full model to: {merged_path}")
        model.save_pretrained_merged(
            merged_path, 
            tokenizer, 
            save_method="merged_16bit"
        )
        print(f"✅ Merged model saved to: {merged_path}")
    
    # 可选: 上传到 HuggingFace
    if SAVE_CONFIG.get("push_to_hub") and SAVE_CONFIG.get("hub_model_id"):
        print(f"   Pushing to HuggingFace Hub: {SAVE_CONFIG['hub_model_id']}")
        model.push_to_hub(SAVE_CONFIG["hub_model_id"])
        tokenizer.push_to_hub(SAVE_CONFIG["hub_model_id"])
        print("✅ Pushed to HuggingFace Hub!")


def main():
    """主训练流程"""
    print("=" * 60)
    print("🦥 Unsloth Fine-tuning for NSFW Chat Model")
    print("=" * 60)
    
    # 1. 加载模型
    model, tokenizer = load_model()
    
    # 2. 添加 LoRA
    model = add_lora_adapter(model)
    
    # 3. 加载数据集
    dataset = load_and_format_dataset(tokenizer)
    
    # 4. 创建训练器
    trainer = create_trainer(model, tokenizer, dataset)
    
    # 5. 显示 GPU 显存使用
    print(f"\n📊 GPU Memory Usage:")
    print(f"   - Allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    print(f"   - Reserved: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
    
    # 6. 开始训练
    print("\n" + "=" * 60)
    print("🏃 Starting training...")
    print("=" * 60 + "\n")
    
    trainer_stats = trainer.train()
    
    # 7. 打印训练统计
    print("\n" + "=" * 60)
    print("📈 Training completed!")
    print("=" * 60)
    print(f"   - Total steps: {trainer_stats.global_step}")
    print(f"   - Final loss: {trainer_stats.training_loss:.4f}")
    print(f"   - Training time: {trainer_stats.metrics['train_runtime']:.2f}s")
    
    # 8. 保存模型
    save_model(model, tokenizer)
    
    print("\n" + "=" * 60)
    print("🎉 All done! Your model is ready.")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Run 'python inference.py' to test your model")
    print("  2. Export to GGUF for Ollama/llama.cpp")
    print("  3. Deploy with vLLM or text-generation-inference")


if __name__ == "__main__":
    main()
