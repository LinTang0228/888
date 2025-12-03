# GPT-4o-mini Fine-Tuning Guide

Complete guide for fine-tuning GPT-4o-mini models for entity and relation extraction.

## Table of Contents
1. [Setup](#setup)
2. [Data Preparation](#data-preparation)
3. [Basic Usage](#basic-usage)
4. [Advanced Usage](#advanced-usage)
5. [Monitoring & Management](#monitoring--management)
6. [Using Your Fine-Tuned Model](#using-your-fine-tuned-model)
7. [Troubleshooting](#troubleshooting)

---

## Setup

### 1. Install Dependencies

```bash
pip install openai python-dotenv
```

### 2. Set Up API Key

**Option A: Environment Variable**
```bash
export OPENAI_API_KEY='sk-your-api-key-here'
```

**Option B: .env File** (recommended)
```bash
echo "OPENAI_API_KEY=sk-your-api-key-here" > .env
```

### 3. Make Script Executable

```bash
chmod +x finetune_gpt.py
```

---

## Data Preparation

### Required Format: JSONL

Each line must be a valid JSON object with a `messages` array:

```jsonl
{"messages": [{"role": "system", "content": "You are an expert at extracting entities and relations from medical text."}, {"role": "user", "content": "Extract entities from: The patient was diagnosed with diabetes."}, {"role": "assistant", "content": "{\"entities\": [{\"text\": \"patient\", \"type\": \"PERSON\"}, {\"text\": \"diabetes\", \"type\": \"DISEASE\"}]}"}]}
{"messages": [{"role": "system", "content": "You are an expert at extracting entities and relations from medical text."}, {"role": "user", "content": "Extract entities from: Dr. Smith prescribed metformin."}, {"role": "assistant", "content": "{\"entities\": [{\"text\": \"Dr. Smith\", \"type\": \"PERSON\"}, {\"text\": \"metformin\", \"type\": \"DRUG\"}]}"}]}
```

### Recommended Dataset Sizes

- **Minimum**: 10 examples
- **Recommended**: 50-100 examples for simple tasks
- **Optimal**: 500+ examples for complex tasks
- **Maximum**: No hard limit, but costs scale with size

### Example: Create Training Data

```python
# create_training_data.py
import json

examples = [
    {
        "messages": [
            {"role": "system", "content": "Extract medical entities and relations."},
            {"role": "user", "content": "Text: Patient John Doe was prescribed Aspirin for headache."},
            {"role": "assistant", "content": json.dumps({
                "entities": [
                    {"text": "John Doe", "type": "PERSON", "start": 8, "end": 16},
                    {"text": "Aspirin", "type": "DRUG", "start": 31, "end": 38},
                    {"text": "headache", "type": "SYMPTOM", "start": 43, "end": 51}
                ],
                "relations": [
                    {"type": "TREATS", "head": "Aspirin", "tail": "headache"}
                ]
            })}
        ]
    },
    # Add more examples...
]

# Save to JSONL
with open('data/train.jsonl', 'w') as f:
    for example in examples:
        f.write(json.dumps(example) + '\n')
```

---

## Basic Usage

### 1. Start Fine-Tuning (Simplest)

```bash
python finetune_gpt.py --train data/train.jsonl
```

This will:
- Upload training data
- Create fine-tuning job with default settings (3 epochs, auto batch size)
- Monitor progress automatically
- Save model info to `finetuned_model_info.json`

### 2. With Custom Model Name

```bash
python finetune_gpt.py \
    --train data/train.jsonl \
    --suffix "mdiec-ner-v1"
```

Result: Model named like `gpt-4o-mini-2024-07-18:mdiec-ner-v1`

### 3. With Validation Data

```bash
python finetune_gpt.py \
    --train data/train.jsonl \
    --validation data/val.jsonl \
    --suffix "medical-ner-v1"
```

---

## Advanced Usage

### Custom Hyperparameters

```bash
python finetune_gpt.py \
    --train data/train.jsonl \
    --epochs 5 \
    --batch-size 4 \
    --lr-multiplier 1.5 \
    --suffix "custom-v1"
```

**Hyperparameter Guidelines:**

| Parameter | Default | When to Adjust |
|-----------|---------|----------------|
| `--epochs` | 3 | Increase (5-10) for complex tasks, decrease (1-2) for large datasets |
| `--batch-size` | auto | Use 1-4 for small datasets (<100 examples), auto for larger |
| `--lr-multiplier` | 1.0 | Increase (1.5-2.0) if training loss plateaus, decrease (0.5) if unstable |

### Specify Base Model

```bash
python finetune_gpt.py \
    --train data/train.jsonl \
    --model gpt-4o-mini-2024-07-18
```

### Custom Output File

```bash
python finetune_gpt.py \
    --train data/train.jsonl \
    --output models/my_model_info.json
```

---

## Monitoring & Management

### List Recent Jobs

```bash
python finetune_gpt.py --list
```

Output:
```
Recent fine-tuning jobs (limit: 10)
============================================================

1. Job ID: ftjob-abc123
   Status: succeeded
   Model: gpt-4o-mini-2024-07-18
   Fine-tuned: ft:gpt-4o-mini-2024-07-18:org:suffix:abc123

2. Job ID: ftjob-xyz789
   Status: running
   Model: gpt-4o-mini-2024-07-18
```

### Check Job Status

```bash
python finetune_gpt.py --status ftjob-abc123
```

### Monitor Existing Job

If you stopped monitoring or started job elsewhere:

```bash
python finetune_gpt.py --monitor ftjob-abc123
```

### Stop Monitoring (Keep Job Running)

Press `Ctrl+C` during monitoring. The job continues in OpenAI's cloud.

---

## Using Your Fine-Tuned Model

### Load Model Info

```python
import json

# Load saved model info
with open('finetuned_model_info.json', 'r') as f:
    model_info = json.load(f)

model_id = model_info['model_id']
print(f"Model: {model_id}")
```

### Make Predictions

```python
from openai import OpenAI
import json

client = OpenAI()

# Your fine-tuned model ID
model_id = "ft:gpt-4o-mini-2024-07-18:org:mdiec-ner:abc123"

# Make prediction
response = client.chat.completions.create(
    model=model_id,
    messages=[
        {
            "role": "system",
            "content": "Extract medical entities and relations."
        },
        {
            "role": "user",
            "content": "Text: The patient was treated with Ibuprofen for severe pain."
        }
    ],
    temperature=0.0  # Use 0 for consistent extraction
)

result = json.loads(response.choices[0].message.content)
print(json.dumps(result, indent=2))
```

### Batch Processing

```python
def extract_entities_batch(texts, model_id):
    """Process multiple texts efficiently."""
    from openai import OpenAI
    client = OpenAI()

    results = []
    for text in texts:
        response = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": "Extract medical entities."},
                {"role": "user", "content": f"Text: {text}"}
            ],
            temperature=0.0
        )
        results.append(json.loads(response.choices[0].message.content))

    return results

# Usage
texts = [
    "Patient has diabetes and hypertension.",
    "Prescribed metformin 500mg twice daily."
]
results = extract_entities_batch(texts, model_id)
```

---

## Troubleshooting

### Common Issues

#### 1. "OPENAI_API_KEY not set"

```bash
# Check if set
echo $OPENAI_API_KEY

# Set temporarily
export OPENAI_API_KEY='sk-...'

# Set permanently (add to ~/.bashrc or ~/.zshrc)
echo 'export OPENAI_API_KEY="sk-..."' >> ~/.bashrc
source ~/.bashrc
```

#### 2. "Validation failed: Missing 'messages' field"

Your JSONL format is incorrect. Each line must be valid JSON:

```python
# Correct
{"messages": [...]}

# Wrong - missing messages key
{"data": [...]}

# Wrong - not valid JSON
{messages: [...]}
```

#### 3. "Not enough training examples"

OpenAI requires at least 10 examples. Add more data:

```bash
# Check line count
wc -l data/train.jsonl
```

#### 4. Job Failed

Check error details:

```bash
python finetune_gpt.py --status ftjob-abc123
```

Common causes:
- Invalid data format
- Insufficient credits
- Rate limits hit

#### 5. High Training Loss / Poor Performance

Try:
- Add more training examples (aim for 100+)
- Increase epochs: `--epochs 5`
- Ensure data quality (consistent format, accurate labels)
- Add validation data to detect overfitting

---

## Cost Estimation

Fine-tuning costs depend on:
- Number of tokens in training data
- Number of epochs

**Example Calculation:**
- 100 examples × 200 tokens/example = 20,000 tokens
- 3 epochs = 60,000 training tokens
- Cost: ~$0.30 (as of Dec 2024, check OpenAI pricing)

**Check token count before training:**

```python
import tiktoken

encoding = tiktoken.encoding_for_model("gpt-4o-mini")

total_tokens = 0
with open('data/train.jsonl', 'r') as f:
    for line in f:
        data = json.loads(line)
        for msg in data['messages']:
            total_tokens += len(encoding.encode(msg['content']))

epochs = 3
print(f"Total training tokens: {total_tokens * epochs:,}")
```

---

## Complete Workflow Example

```bash
# 1. Prepare data
python create_training_data.py

# 2. Validate data format
head -1 data/train.jsonl | python -m json.tool

# 3. Start fine-tuning
python finetune_gpt.py \
    --train data/train.jsonl \
    --validation data/val.jsonl \
    --epochs 3 \
    --suffix "medical-ner-v1" \
    --output models/medical_ner_v1.json

# 4. If monitoring disconnects, resume
python finetune_gpt.py --monitor ftjob-abc123

# 5. Use the model
python inference.py --model-info models/medical_ner_v1.json
```

---

## Best Practices

1. **Start Small**: Begin with 50-100 examples to validate your approach
2. **Use Validation Set**: Always split data 80/20 train/val to detect overfitting
3. **Consistent Format**: Ensure all examples follow the exact same structure
4. **System Prompts**: Use the same system prompt in training and inference
5. **Version Control**: Use meaningful suffixes to track model versions
6. **Save Everything**: Keep model info files and track job IDs
7. **Test Immediately**: Validate the model works before scaling up
8. **Monitor Costs**: Check token counts before training large datasets

---

## Next Steps

- Create evaluation script to test model performance
- Set up automated retraining pipeline
- Implement error analysis on predictions
- A/B test against base model

For issues or questions, check OpenAI's fine-tuning documentation:
https://platform.openai.com/docs/guides/fine-tuning
