#!/usr/bin/env python3
"""
Example inference script using a fine-tuned GPT model.

Shows how to use the fine-tuned model for entity and relation extraction.
"""

import os
import json
import argparse
from openai import OpenAI

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def load_model_info(model_info_path):
    """Load fine-tuned model information from JSON file."""
    with open(model_info_path, 'r') as f:
        return json.load(f)


def extract_entities(text, model_id, client, temperature=0.0):
    """
    Extract entities and relations from text using fine-tuned model.

    Args:
        text: Input text to analyze
        model_id: Fine-tuned model ID
        client: OpenAI client instance
        temperature: Sampling temperature (0.0 for deterministic)

    Returns:
        Dictionary with entities and relations
    """
    response = client.chat.completions.create(
        model=model_id,
        messages=[
            {
                "role": "system",
                "content": "You are an expert at extracting medical entities and relations from clinical text. Extract entities (PERSON, DRUG, DISEASE, SYMPTOM) and relations (TREATS, CAUSES, HAS_SYMPTOM)."
            },
            {
                "role": "user",
                "content": f"Extract entities and relations from: {text}"
            }
        ],
        temperature=temperature
    )

    # Parse JSON response
    result = json.loads(response.choices[0].message.content)
    return result


def extract_batch(texts, model_id, client, temperature=0.0):
    """Extract entities from multiple texts."""
    results = []
    for i, text in enumerate(texts, 1):
        print(f"Processing {i}/{len(texts)}...", end='\r')
        result = extract_entities(text, model_id, client, temperature)
        results.append({
            'text': text,
            'extraction': result
        })
    print()  # New line after progress
    return results


def print_result(text, result):
    """Pretty print extraction results."""
    print(f"\n{'='*60}")
    print(f"Text: {text}")
    print(f"{'='*60}")

    print("\nEntities:")
    for entity in result.get('entities', []):
        print(f"  - {entity['text']:<20} [{entity['type']}]")

    print("\nRelations:")
    for relation in result.get('relations', []):
        print(f"  - {relation['head']} --[{relation['type']}]--> {relation['tail']}")


def main():
    parser = argparse.ArgumentParser(
        description="Run inference with fine-tuned GPT model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single text
  python inference.py --model-info finetuned_model_info.json --text "Patient has diabetes."

  # Interactive mode
  python inference.py --model-info finetuned_model_info.json --interactive

  # Batch processing
  python inference.py --model-info finetuned_model_info.json --input texts.txt --output results.json
        """
    )

    parser.add_argument(
        '--model-info',
        type=str,
        required=True,
        help='Path to model info JSON file from training'
    )
    parser.add_argument(
        '--text',
        type=str,
        help='Single text to process'
    )
    parser.add_argument(
        '--input',
        type=str,
        help='Input file with texts (one per line)'
    )
    parser.add_argument(
        '--output',
        type=str,
        help='Output JSON file for batch results'
    )
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Run in interactive mode'
    )
    parser.add_argument(
        '--temperature',
        type=float,
        default=0.0,
        help='Sampling temperature (default: 0.0 for deterministic)'
    )

    args = parser.parse_args()

    # Check API key
    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY environment variable not set!")
        return 1

    # Load model info
    print(f"Loading model info from {args.model_info}...")
    model_info = load_model_info(args.model_info)
    model_id = model_info['model_id']
    print(f"✓ Model: {model_id}\n")

    # Initialize client
    client = OpenAI()

    # Single text mode
    if args.text:
        result = extract_entities(args.text, model_id, client, args.temperature)
        print_result(args.text, result)
        return 0

    # Batch mode
    if args.input:
        print(f"Reading texts from {args.input}...")
        with open(args.input, 'r') as f:
            texts = [line.strip() for line in f if line.strip()]

        print(f"Processing {len(texts)} texts...")
        results = extract_batch(texts, model_id, client, args.temperature)

        if args.output:
            with open(args.output, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"✓ Results saved to {args.output}")
        else:
            for item in results:
                print_result(item['text'], item['extraction'])

        return 0

    # Interactive mode
    if args.interactive:
        print("Interactive mode (type 'quit' to exit)\n")
        while True:
            try:
                text = input("Enter text: ").strip()
                if text.lower() in ['quit', 'exit', 'q']:
                    break
                if not text:
                    continue

                result = extract_entities(text, model_id, client, args.temperature)
                print_result(text, result)

            except KeyboardInterrupt:
                print("\nExiting...")
                break
            except Exception as e:
                print(f"Error: {e}")

        return 0

    # No mode specified
    parser.print_help()
    return 0


if __name__ == "__main__":
    exit(main())
