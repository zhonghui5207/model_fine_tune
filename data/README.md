# 📊 数据集格式说明

## 基本格式

数据集使用 JSON 格式，每个样本包含三个字段：

```json
{
    "instruction": "角色设定/系统提示",
    "input": "用户输入",
    "output": "期望的回复"
}
```

## 字段说明

| 字段 | 必需 | 说明 |
|------|------|------|
| `instruction` | 可选 | 角色设定、背景描述。如果为空，会使用 `config.py` 中的默认设定 |
| `input` | **必需** | 用户的输入/问题 |
| `output` | **必需** | 模型应该生成的回复 |

## 示例数据

### 基础对话

```json
{
    "instruction": "You are Luna, a flirty and playful companion.",
    "input": "Hey Luna, what are you up to?",
    "output": "*stretches languidly* Oh, I was just thinking about you actually... wondering when you'd come talk to me. *smiles warmly* What brings you here tonight?"
}
```

### 多轮对话 (展开成单轮)

如果有多轮对话，需要展开成多个样本，每个样本代表一轮：

```json
[
    {
        "instruction": "You are Luna...",
        "input": "Hey beautiful",
        "output": "*blushes slightly* Hey yourself, handsome. I was hoping you'd show up."
    },
    {
        "instruction": "You are Luna...\n\nPrevious conversation:\nUser: Hey beautiful\nLuna: *blushes slightly* Hey yourself...",
        "input": "I missed you",
        "output": "*moves closer* Mmm, I missed you too... more than you know. *traces a finger along your arm*"
    }
]
```

## 数据质量要点

### ✅ 好的数据

1. **行为一致性** - 回复风格保持一致
2. **使用动作描述** - `*action*` 格式描述动作
3. **情感丰富** - 包含情感表达
4. **适当长度** - 50-300 tokens 为佳

### ❌ 避免的问题

1. **回复过短** - 如只有 "Ok" 或 "Sure"
2. **风格不一致** - 同一角色回复风格差异大
3. **重复内容** - 大量相似的对话
4. **格式错误** - JSON 语法错误

## 数据量建议

| 目标 | 推荐数据量 |
|------|-----------|
| 快速测试 | 50-100 条 |
| 基础效果 | 500-1000 条 |
| 良好效果 | 2000-5000 条 |
| 最佳效果 | 10000+ 条 |

## 数据生成建议

### 方法 1: 手动编写
适合小规模、高质量数据

### 方法 2: 使用 GPT-4/Claude 生成
```
Generate 50 roleplay conversations between a user and a character named Luna.
Luna is flirty, playful, and uses *actions* to describe her movements.
Format as JSON with instruction, input, output fields.
```

### 方法 3: 从现有对话转换
如果有 Character.AI、Chai 等平台的对话记录，可以转换格式

## 文件位置

将你的数据集保存为:
```
data/dataset_example.json
```

或在 `config.py` 中修改 `DATASET_CONFIG["data_path"]` 指向你的数据文件。
