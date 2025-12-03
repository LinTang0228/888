#!/usr/bin/env python3
"""
Fine-tune GPT-4o-mini for Entity and Relation Extraction
Author: Claude Code
Date: December 2025

This script handles the complete fine-tuning workflow:
1. Upload training data to OpenAI
2. Create and start fine-tuning job
3. Monitor training progress
4. Save fine-tuned model ID
"""

import os
import json
import time
import argparse
from pathlib import Path
from openai import OpenAI

# Try to load environment variables from .env file if python-dotenv is installed
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed, use environment variables directly

# Initialize OpenAI client
# Make sure to set your API key: export OPENAI_API_KEY='your-api-key'
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))


def validate_jsonl_file(file_path):
    """
    Validate JSONL file format for fine-tuning.

    Args:
        file_path: Path to JSONL file

    Returns:
        True if valid, raises ValueError otherwise
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        if not lines:
            raise ValueError(f"File {file_path} is empty")

        for i, line in enumerate(lines, 1):
            try:
                data = json.loads(line)
                # Check for required fields
                if 'messages' not in data:
                    raise ValueError(f"Line {i}: Missing 'messages' field")
                if not isinstance(data['messages'], list):
                    raise ValueError(f"Line {i}: 'messages' must be a list")
                if len(data['messages']) < 2:
                    raise ValueError(f"Line {i}: Need at least 2 messages (user + assistant)")
            except json.JSONDecodeError as e:
                raise ValueError(f"Line {i}: Invalid JSON - {e}")

        print(f"✓ Validation passed: {len(lines)} examples found")
        return True

    except FileNotFoundError:
        raise ValueError(f"File not found: {file_path}")


def upload_file(file_path, purpose="fine-tune"):
    """
    Upload file to OpenAI.

    Args:
        file_path: Path to JSONL file
        purpose: Purpose of upload (default: 'fine-tune')

    Returns:
        File ID from OpenAI
    """
    print(f"\n{'='*60}")
    print(f"Uploading {Path(file_path).name} ...")
    print(f"{'='*60}")

    # Validate file before uploading
    try:
        validate_jsonl_file(file_path)
    except ValueError as e:
        print(f"✗ Validation failed: {e}")
        raise

    try:
        with open(file_path, 'rb') as f:
            response = client.files.create(file=f, purpose=purpose)

        print(f"✓ Uploaded successfully!")
        print(f"  File ID: {response.id}")
        print(f"  Filename: {response.filename}")
        print(f"  Size: {response.bytes:,} bytes")

        return response.id

    except Exception as e:
        print(f"✗ Upload failed: {e}")
        raise


def create_finetuning_job(training_file_id, validation_file_id=None,
                          model="gpt-4o-mini-2024-07-18",
                          n_epochs=3, batch_size="auto", learning_rate_multiplier=1.0,
                          suffix=None):
    """
    Create a fine-tuning job using the latest OpenAI API format.

    Args:
        training_file_id: OpenAI file ID for training data
        validation_file_id: Optional OpenAI file ID for validation data
        model: Base model to fine-tune (default: "gpt-4o-mini-2024-07-18")
        n_epochs: Number of training epochs (int or "auto")
        batch_size: Batch size ("auto" or int, e.g., 1, 2, 4)
        learning_rate_multiplier: Learning rate multiplier (float or "auto")
        suffix: Optional suffix for model name

    Returns:
        Fine-tuning job ID
    """
    print(f"\n{'='*60}")
    print(f"Creating fine-tuning job")
    print(f"{'='*60}")
    print(f"  Base model: {model}")
    print(f"  Training file: {training_file_id}")
    if validation_file_id:
        print(f"  Validation file: {validation_file_id}")
    print(f"  Epochs: {n_epochs}")
    if batch_size != "auto":
        print(f"  Batch size: {batch_size}")
    if learning_rate_multiplier != 1.0:
        print(f"  LR multiplier: {learning_rate_multiplier}")

    # Build hyperparameters with non-default values
    hyperparams = {
        "n_epochs": n_epochs,        # int or "auto"
        "batch_size": batch_size,    # "auto" or int
    }

    # Only include learning rate if explicitly set
    if learning_rate_multiplier != 1.0:
        hyperparams["learning_rate_multiplier"] = learning_rate_multiplier

    # Use new method.supervised structure (future-proof API format)
    job_params = {
        "training_file": training_file_id,
        "model": model,
        "method": {
            "type": "supervised",
            "supervised": {
                "hyperparameters": hyperparams
            }
        },
    }

    # Add validation file if provided
    if validation_file_id:
        job_params["validation_file"] = validation_file_id

    # Add suffix if provided
    if suffix:
        job_params["suffix"] = suffix

    try:
        response = client.fine_tuning.jobs.create(**job_params)

        job_id = response.id
        print(f"\n✓ Fine-tuning job created successfully!")
        print(f"  Job ID: {job_id}")
        print(f"  Status: {response.status}")

        return job_id

    except Exception as e:
        print(f"\n✗ Failed to create fine-tuning job: {e}")
        raise


def monitor_finetuning_job(job_id, check_interval=60):
    """
    Monitor fine-tuning job progress.

    Args:
        job_id: Fine-tuning job ID
        check_interval: Seconds between status checks
    """
    print(f"\n{'='*60}")
    print(f"Monitoring fine-tuning job: {job_id}")
    print(f"{'='*60}")
    print(f"Checking status every {check_interval} seconds...")
    print(f"(Press Ctrl+C to stop monitoring - job will continue)\n")

    try:
        while True:
            response = client.fine_tuning.jobs.retrieve(job_id)
            status = response.status

            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Status: {status}")

            # Print training metrics if available
            if hasattr(response, 'trained_tokens') and response.trained_tokens:
                print(f"  Trained tokens: {response.trained_tokens:,}")

            # Check if job is complete
            if status == "succeeded":
                print(f"\n{'='*60}")
                print(f"✓ Fine-tuning completed successfully!")
                print(f"{'='*60}")
                print(f"  Fine-tuned model: {response.fine_tuned_model}")
                print(f"  Training file: {response.training_file}")

                # Save model info
                return {
                    'job_id': job_id,
                    'model_id': response.fine_tuned_model,
                    'status': status,
                    'trained_tokens': getattr(response, 'trained_tokens', None)
                }

            elif status == "failed":
                print(f"\n✗ Fine-tuning failed!")
                if hasattr(response, 'error'):
                    print(f"  Error: {response.error}")
                return None

            elif status == "cancelled":
                print(f"\n✗ Fine-tuning was cancelled!")
                return None

            # Wait before next check
            time.sleep(check_interval)

    except KeyboardInterrupt:
        print(f"\n\nMonitoring stopped. Job {job_id} is still running.")
        print(f"Check status with: python {__file__} --status {job_id}")
        return None
    except Exception as e:
        print(f"\n✗ Error monitoring job: {e}")
        return None


def get_job_status(job_id):
    """
    Get current status of a fine-tuning job.

    Args:
        job_id: Fine-tuning job ID
    """
    print(f"\n{'='*60}")
    print(f"Retrieving job status: {job_id}")
    print(f"{'='*60}")

    try:
        response = client.fine_tuning.jobs.retrieve(job_id)

        print(f"  Status: {response.status}")
        print(f"  Model: {response.model}")
        print(f"  Created at: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(response.created_at))}")

        if response.fine_tuned_model:
            print(f"  Fine-tuned model: {response.fine_tuned_model}")

        if hasattr(response, 'trained_tokens') and response.trained_tokens:
            print(f"  Trained tokens: {response.trained_tokens:,}")

        if response.status == "failed" and hasattr(response, 'error'):
            print(f"  Error: {response.error}")

        return response

    except Exception as e:
        print(f"✗ Failed to retrieve job status: {e}")
        raise


def list_finetuning_jobs(limit=10):
    """
    List recent fine-tuning jobs.

    Args:
        limit: Maximum number of jobs to list
    """
    print(f"\n{'='*60}")
    print(f"Recent fine-tuning jobs (limit: {limit})")
    print(f"{'='*60}\n")

    try:
        response = client.fine_tuning.jobs.list(limit=limit)

        for idx, job in enumerate(response.data, 1):
            print(f"{idx}. Job ID: {job.id}")
            print(f"   Status: {job.status}")
            print(f"   Model: {job.model}")
            if job.fine_tuned_model:
                print(f"   Fine-tuned: {job.fine_tuned_model}")
            print()

    except Exception as e:
        print(f"✗ Failed to list jobs: {e}")
        raise


def save_model_info(model_info, output_file):
    """
    Save fine-tuned model information to file.

    Args:
        model_info: Dict with model information
        output_file: Path to output file
    """
    with open(output_file, 'w') as f:
        json.dump(model_info, f, indent=2)

    print(f"\n✓ Model information saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune GPT-4o-mini for entity and relation extraction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Start new fine-tuning job
  python finetune_gpt.py --train data/train.jsonl --suffix "my-model-v1"

  # With validation data
  python finetune_gpt.py --train data/train.jsonl --validation data/val.jsonl

  # Custom hyperparameters
  python finetune_gpt.py --train data/train.jsonl --epochs 5 --batch-size 4

  # Monitor existing job
  python finetune_gpt.py --monitor ftjob-abc123

  # Check job status
  python finetune_gpt.py --status ftjob-abc123

  # List recent jobs
  python finetune_gpt.py --list
        """
    )

    # Main actions
    parser.add_argument(
        '--train',
        type=str,
        help='Path to training JSONL file'
    )
    parser.add_argument(
        '--validation',
        type=str,
        help='Path to validation/test JSONL file (optional)'
    )
    parser.add_argument(
        '--monitor',
        type=str,
        help='Monitor existing job by ID'
    )
    parser.add_argument(
        '--status',
        type=str,
        help='Check status of job by ID'
    )
    parser.add_argument(
        '--list',
        action='store_true',
        help='List recent fine-tuning jobs'
    )

    # Training parameters
    parser.add_argument(
        '--model',
        type=str,
        default='gpt-4o-mini-2024-07-18',
        help='Base model to fine-tune (default: gpt-4o-mini-2024-07-18)'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=3,
        help='Number of training epochs (default: 3)'
    )
    parser.add_argument(
        '--batch-size',
        type=str,
        default='auto',
        help='Batch size: "auto" or integer (e.g., 1, 2, 4). Use small number for small datasets (default: auto)'
    )
    parser.add_argument(
        '--lr-multiplier',
        type=float,
        default=1.0,
        help='Learning rate multiplier (default: 1.0, equivalent to "auto")'
    )
    parser.add_argument(
        '--suffix',
        type=str,
        help='Suffix for model name (e.g., "mdiec-ner-re")'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='finetuned_model_info.json',
        help='Output file for model info (default: finetuned_model_info.json)'
    )

    args = parser.parse_args()

    # Check for API key
    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY environment variable not set!")
        print("Set it with: export OPENAI_API_KEY='your-api-key'")
        return 1

    try:
        # List jobs
        if args.list:
            list_finetuning_jobs()
            return 0

        # Check job status
        if args.status:
            get_job_status(args.status)
            return 0

        # Monitor existing job
        if args.monitor:
            model_info = monitor_finetuning_job(args.monitor)
            if model_info:
                save_model_info(model_info, args.output)
            return 0

        # Start new fine-tuning job
        if args.train:
            # Upload training file
            training_file_id = upload_file(args.train)

            # Upload validation file if provided
            validation_file_id = upload_file(args.validation) if args.validation else None

            # Convert batch_size to int if it's not "auto"
            batch_size = args.batch_size
            if batch_size != "auto":
                try:
                    batch_size = int(batch_size)
                except ValueError:
                    print(f"Warning: Invalid batch_size '{batch_size}', using 'auto'")
                    batch_size = "auto"

            # Create fine-tuning job
            job_id = create_finetuning_job(
                training_file_id=training_file_id,
                validation_file_id=validation_file_id,
                model=args.model,
                n_epochs=args.epochs,
                batch_size=batch_size,
                learning_rate_multiplier=args.lr_multiplier,
                suffix=args.suffix
            )

            # Monitor job
            print(f"\nStarting monitoring (this may take 10-30 minutes)...")
            model_info = monitor_finetuning_job(job_id)

            if model_info:
                save_model_info(model_info, args.output)

                print(f"\n{'='*60}")
                print(f"✓ Fine-tuning complete!")
                print(f"{'='*60}")
                print(f"\nTo use your fine-tuned model:")
                print(f"```python")
                print(f"from openai import OpenAI")
                print(f"client = OpenAI()")
                print(f"")
                print(f"response = client.chat.completions.create(")
                print(f"    model='{model_info['model_id']}',")
                print(f"    messages=[...]")
                print(f")")
                print(f"```")

            return 0

        # No action specified
        parser.print_help()
        return 0

    except Exception as e:
        print(f"\n✗ Fatal error: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
