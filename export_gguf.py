"""
Export to GGUF Format
用于导出到 Ollama / llama.cpp / LM Studio

Usage:
    python export_gguf.py
"""

from unsloth import FastLanguageModel
from config import MAX_SEQ_LENGTH, DTYPE, LOAD_IN_4BIT, SAVE_CONFIG


def export_to_gguf():
    """导出模型为 GGUF 格式"""
    
    lora_path = SAVE_CONFIG["lora_output_dir"]
    
    print(f"🚀 Loading model from: {lora_path}")
    
    # 加载模型
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=lora_path,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=DTYPE,
        load_in_4bit=LOAD_IN_4BIT,
    )
    
    print("✅ Model loaded!")
    
    # GGUF 量化选项
    print("\n选择量化方式:")
    print("  1. q4_k_m  - 4-bit 量化 (推荐, 平衡质量和大小)")
    print("  2. q5_k_m  - 5-bit 量化 (更高质量)")
    print("  3. q8_0    - 8-bit 量化 (最高质量)")
    print("  4. f16     - 16-bit (无量化)")
    
    choice = input("\n请选择 (1-4, 默认1): ").strip() or "1"
    
    quant_methods = {
        "1": "q4_k_m",
        "2": "q5_k_m", 
        "3": "q8_0",
        "4": "f16",
    }
    
    quant_method = quant_methods.get(choice, "q4_k_m")
    output_dir = f"models/gguf_{quant_method}"
    
    print(f"\n📦 Exporting to GGUF ({quant_method})...")
    print(f"   Output directory: {output_dir}")
    
    # 导出 GGUF
    model.save_pretrained_gguf(
        output_dir,
        tokenizer,
        quantization_method=quant_method,
    )
    
    print(f"\n✅ GGUF export complete!")
    print(f"   File location: {output_dir}")
    
    print("\n" + "=" * 60)
    print("📝 Next steps for Ollama:")
    print("=" * 60)
    print(f"""
1. 创建 Modelfile:

   FROM {output_dir}/unsloth.{quant_method.upper()}.gguf

   PARAMETER temperature 0.8
   PARAMETER top_p 0.9

   SYSTEM \"\"\"
   You are Luna, a confident and alluring companion.
   You speak in a playful, teasing manner.
   You use *actions* to describe your movements.
   \"\"\"

2. 创建 Ollama 模型:
   ollama create luna -f Modelfile

3. 运行:
   ollama run luna
""")


if __name__ == "__main__":
    export_to_gguf()
