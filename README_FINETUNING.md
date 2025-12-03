# GPT-4o-mini Fine-Tuning Script

Complete toolkit for fine-tuning GPT-4o-mini models for entity and relation extraction tasks.

## 📁 Files Overview

```
.
├── finetune_gpt.py              # Main fine-tuning script
├── FINETUNING_GUIDE.md          # Complete guide and documentation
├── README_FINETUNING.md         # This file (quick start)
├── examples/
│   ├── create_training_data.py  # Generate sample training data
│   └── inference.py             # Use fine-tuned model for predictions
└── data/
    ├── train.jsonl              # Training data (created by example script)
    └── val.jsonl                # Validation data (created by example script)
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install openai python-dotenv
```

### 2. Set API Key

```bash
export OPENAI_API_KEY='sk-your-api-key-here'
```

Or create `.env` file:
```bash
echo "OPENAI_API_KEY=sk-your-api-key-here" > .env
```

### 3. Create Sample Data

```bash
python examples/create_training_data.py
```

This creates:
- `data/train.jsonl` (10 training examples)
- `data/val.jsonl` (2 validation examples)

### 4. Start Fine-Tuning

```bash
python finetune_gpt.py \
    --train data/train.jsonl \
    --validation data/val.jsonl \
    --suffix "my-first-model"
```

The script will:
1. Upload your data to OpenAI
2. Create a fine-tuning job
3. Monitor progress (takes 10-30 minutes)
4. Save model info to `finetuned_model_info.json`

### 5. Use Your Model

```bash
# Interactive mode
python examples/inference.py \
    --model-info finetuned_model_info.json \
    --interactive

# Single prediction
python examples/inference.py \
    --model-info finetuned_model_info.json \
    --text "Patient was treated with antibiotics for pneumonia."
```

## 📊 Script Features

### Main Script (`finetune_gpt.py`)

**Key Improvements Over Original:**
- ✅ **Input Validation**: Validates JSONL format before uploading
- ✅ **Better Error Handling**: Try-catch blocks for all API calls
- ✅ **Improved CLI**: Help text with examples
- ✅ **Explicit Model Version**: Uses `gpt-4o-mini-2024-07-18` (recommended)
- ✅ **Return Codes**: Proper exit codes for scripting

**Actions:**
```bash
# Start new fine-tuning
--train <file.jsonl>              # Training data (required)
--validation <file.jsonl>         # Validation data (optional)
--suffix "model-name"             # Model name suffix

# Monitor & manage
--monitor <job-id>                # Monitor existing job
--status <job-id>                 # Check job status
--list                            # List recent jobs

# Hyperparameters
--epochs <int>                    # Number of epochs (default: 3)
--batch-size <int|auto>           # Batch size (default: auto)
--lr-multiplier <float>           # Learning rate multiplier (default: 1.0)
--model <model-id>                # Base model (default: gpt-4o-mini-2024-07-18)
```

## 💡 Common Use Cases

### Use Case 1: Quick Test with Small Dataset

```bash
# Create minimal data
python examples/create_training_data.py

# Fast training (fewer epochs)
python finetune_gpt.py \
    --train data/train.jsonl \
    --epochs 2 \
    --suffix "test-v1"
```

### Use Case 2: Production Model with Custom Data

```bash
# 1. Prepare your data (JSONL format)
# See FINETUNING_GUIDE.md for format details

# 2. Train with optimal settings
python finetune_gpt.py \
    --train data/my_train.jsonl \
    --validation data/my_val.jsonl \
    --epochs 3 \
    --batch-size auto \
    --suffix "production-v1" \
    --output models/prod_v1_info.json
```

### Use Case 3: Resume Monitoring

```bash
# If monitoring disconnects, resume with job ID
python finetune_gpt.py --monitor ftjob-abc123xyz
```

### Use Case 4: Batch Inference

```bash
# Create input file (one text per line)
cat > texts.txt << EOF
Patient has diabetes and hypertension.
Dr. Smith prescribed metformin.
The infection caused severe fatigue.
EOF

# Process batch
python examples/inference.py \
    --model-info finetuned_model_info.json \
    --input texts.txt \
    --output results.json
```

## 📝 Data Format

### Required JSONL Structure

Each line is a JSON object with `messages` array:

```json
{
  "messages": [
    {
      "role": "system",
      "content": "You are an expert at extracting entities..."
    },
    {
      "role": "user",
      "content": "Extract entities from: Patient has diabetes."
    },
    {
      "role": "assistant",
      "content": "{\"entities\": [{\"text\": \"diabetes\", \"type\": \"DISEASE\"}]}"
    }
  ]
}
```

**Important:**
- One JSON object per line
- `messages` must be an array
- Minimum 2 messages (user + assistant)
- System message is recommended
- At least 10 examples required

### Validate Your Data

```bash
# Check format
head -1 data/train.jsonl | python -m json.tool

# Count examples
wc -l data/train.jsonl
```

## 🔍 Monitoring & Debugging

### Check Training Status

```bash
# List all jobs
python finetune_gpt.py --list

# Check specific job
python finetune_gpt.py --status ftjob-abc123
```

### Common Issues

**"Not enough training examples"**
```bash
# Need at least 10 examples
wc -l data/train.jsonl
```

**"Validation failed: Missing 'messages' field"**
```bash
# Check JSON format
python -m json.tool data/train.jsonl
```

**"API key not set"**
```bash
# Verify key is set
echo $OPENAI_API_KEY
```

## 💰 Cost Estimation

Fine-tuning costs depend on tokens × epochs:

```python
# Quick calculation
import tiktoken

encoding = tiktoken.encoding_for_model("gpt-4o-mini")

# Count tokens
total_tokens = 0
with open('data/train.jsonl', 'r') as f:
    for line in f:
        for msg in json.loads(line)['messages']:
            total_tokens += len(encoding.encode(msg['content']))

epochs = 3
training_tokens = total_tokens * epochs
print(f"Training tokens: {training_tokens:,}")
print(f"Estimated cost: ${training_tokens * 0.000003:.2f}")  # ~$0.003 per 1K tokens
```

**Example:**
- 100 examples × 200 tokens = 20K tokens
- 3 epochs = 60K training tokens
- Cost: ~$0.18

## 📖 Full Documentation

For complete details, see [FINETUNING_GUIDE.md](FINETUNING_GUIDE.md):
- Advanced hyperparameter tuning
- Best practices
- Troubleshooting guide
- Performance optimization
- Evaluation strategies

## 🎯 Next Steps

1. **Test with sample data**: Run the quick start above
2. **Prepare your data**: Follow format in FINETUNING_GUIDE.md
3. **Start small**: Train on 50-100 examples first
4. **Validate**: Use validation set to prevent overfitting
5. **Iterate**: Adjust hyperparameters based on results
6. **Scale**: Once validated, train on full dataset

## 📚 Resources

- [OpenAI Fine-tuning Guide](https://platform.openai.com/docs/guides/fine-tuning)
- [OpenAI API Reference](https://platform.openai.com/docs/api-reference/fine-tuning)
- [Pricing](https://openai.com/pricing)

## 🐛 Issues?

Common solutions:
1. Check API key is set: `echo $OPENAI_API_KEY`
2. Validate data format: `python -m json.tool data/train.jsonl`
3. Verify sufficient examples: `wc -l data/train.jsonl`
4. Check job status: `python finetune_gpt.py --status <job-id>`

For OpenAI API issues, check: https://status.openai.com/
