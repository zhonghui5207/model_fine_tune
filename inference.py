"""
Inference Script - 测试微调后的模型

Usage:
    python inference.py
"""

import torch
from unsloth import FastLanguageModel

from config import (
    MODEL_NAME, MAX_SEQ_LENGTH, DTYPE, LOAD_IN_4BIT,
    SAVE_CONFIG, CHARACTER_CONFIG
)


def load_finetuned_model():
    """加载微调后的模型"""
    lora_path = SAVE_CONFIG["lora_output_dir"]
    
    print(f"🚀 Loading fine-tuned model from: {lora_path}")
    
    # 加载基础模型
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=lora_path,  # 直接加载 LoRA adapter
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=DTYPE,
        load_in_4bit=LOAD_IN_4BIT,
    )
    
    # 切换到推理模式 (重要!)
    FastLanguageModel.for_inference(model)
    
    print("✅ Model loaded and ready for inference!")
    
    return model, tokenizer


def generate_response(model, tokenizer, user_input, max_new_tokens=256):
    """生成回复"""
    
    # 构建 prompt
    prompt = f"""### Instruction:
{CHARACTER_CONFIG['description']}

### Input:
{user_input}

### Response:
"""
    
    # Tokenize
    inputs = tokenizer(
        [prompt],
        return_tensors="pt",
        truncation=True,
        max_length=MAX_SEQ_LENGTH
    ).to("cuda")
    
    # 生成
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.8,
            top_p=0.9,
            top_k=50,
            repetition_penalty=1.1,
            do_sample=True,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    # 解码
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # 提取 Response 部分
    if "### Response:" in response:
        response = response.split("### Response:")[-1].strip()
    
    return response


def interactive_chat(model, tokenizer):
    """交互式聊天"""
    print("\n" + "=" * 60)
    print(f"💬 Chat with {CHARACTER_CONFIG['name']}")
    print("=" * 60)
    print(f"Character: {CHARACTER_CONFIG['personality']}")
    print("\nType 'quit' to exit, 'clear' to reset conversation")
    print("-" * 60)
    
    while True:
        try:
            user_input = input("\n👤 You: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() == 'quit':
                print("\n👋 Goodbye!")
                break
            
            if user_input.lower() == 'clear':
                print("\n🔄 Conversation cleared!")
                continue
            
            # 生成回复
            print(f"\n🤖 {CHARACTER_CONFIG['name']}: ", end="", flush=True)
            response = generate_response(model, tokenizer, user_input)
            print(response)
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break


def run_test_prompts(model, tokenizer):
    """运行测试 prompts"""
    test_prompts = [
        "Hey there, what's on your mind tonight?",
        "Tell me about yourself.",
        "I'm feeling a bit lonely today...",
        "What would you like to do together?",
    ]
    
    print("\n" + "=" * 60)
    print("🧪 Running test prompts...")
    print("=" * 60)
    
    for i, prompt in enumerate(test_prompts, 1):
        print(f"\n--- Test {i} ---")
        print(f"👤 User: {prompt}")
        response = generate_response(model, tokenizer, prompt, max_new_tokens=150)
        print(f"🤖 {CHARACTER_CONFIG['name']}: {response}")
        print()


def main():
    print("=" * 60)
    print("🦥 Unsloth Inference - NSFW Chat Model")
    print("=" * 60)
    
    # 加载模型
    model, tokenizer = load_finetuned_model()
    
    # 显示显存使用
    print(f"\n📊 GPU Memory Usage:")
    print(f"   - Allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    
    # 选择模式
    print("\n选择模式:")
    print("  1. 交互式聊天")
    print("  2. 运行测试 prompts")
    
    choice = input("\n请选择 (1/2): ").strip()
    
    if choice == "2":
        run_test_prompts(model, tokenizer)
    else:
        interactive_chat(model, tokenizer)


if __name__ == "__main__":
    main()
