#!/usr/bin/env python3
"""
Example script to create training data for GPT fine-tuning.

This demonstrates the correct JSONL format for entity and relation extraction.
"""

import json
from pathlib import Path


def create_sample_data():
    """Create sample training and validation data for medical NER."""

    # Training examples (medical entity and relation extraction)
    train_examples = [
        {
            "messages": [
                {
                    "role": "system",
                    "content": "You are an expert at extracting medical entities and relations from clinical text. Extract entities (PERSON, DRUG, DISEASE, SYMPTOM) and relations (TREATS, CAUSES, HAS_SYMPTOM)."
                },
                {
                    "role": "user",
                    "content": "Extract entities and relations from: Patient John Doe was prescribed Aspirin for headache."
                },
                {
                    "role": "assistant",
                    "content": json.dumps({
                        "entities": [
                            {"text": "John Doe", "type": "PERSON", "start": 8, "end": 16},
                            {"text": "Aspirin", "type": "DRUG", "start": 31, "end": 38},
                            {"text": "headache", "type": "SYMPTOM", "start": 43, "end": 51}
                        ],
                        "relations": [
                            {"type": "TREATS", "head": "Aspirin", "tail": "headache"}
                        ]
                    })
                }
            ]
        },
        {
            "messages": [
                {
                    "role": "system",
                    "content": "You are an expert at extracting medical entities and relations from clinical text. Extract entities (PERSON, DRUG, DISEASE, SYMPTOM) and relations (TREATS, CAUSES, HAS_SYMPTOM)."
                },
                {
                    "role": "user",
                    "content": "Extract entities and relations from: Dr. Smith diagnosed Sarah with diabetes and prescribed metformin."
                },
                {
                    "role": "assistant",
                    "content": json.dumps({
                        "entities": [
                            {"text": "Dr. Smith", "type": "PERSON", "start": 0, "end": 9},
                            {"text": "Sarah", "type": "PERSON", "start": 20, "end": 25},
                            {"text": "diabetes", "type": "DISEASE", "start": 31, "end": 39},
                            {"text": "metformin", "type": "DRUG", "start": 54, "end": 63}
                        ],
                        "relations": [
                            {"type": "HAS_DISEASE", "head": "Sarah", "tail": "diabetes"},
                            {"type": "TREATS", "head": "metformin", "tail": "diabetes"}
                        ]
                    })
                }
            ]
        },
        {
            "messages": [
                {
                    "role": "system",
                    "content": "You are an expert at extracting medical entities and relations from clinical text. Extract entities (PERSON, DRUG, DISEASE, SYMPTOM) and relations (TREATS, CAUSES, HAS_SYMPTOM)."
                },
                {
                    "role": "user",
                    "content": "Extract entities and relations from: The patient has hypertension causing dizziness."
                },
                {
                    "role": "assistant",
                    "content": json.dumps({
                        "entities": [
                            {"text": "patient", "type": "PERSON", "start": 4, "end": 11},
                            {"text": "hypertension", "type": "DISEASE", "start": 16, "end": 28},
                            {"text": "dizziness", "type": "SYMPTOM", "start": 37, "end": 46}
                        ],
                        "relations": [
                            {"type": "HAS_DISEASE", "head": "patient", "tail": "hypertension"},
                            {"type": "CAUSES", "head": "hypertension", "tail": "dizziness"}
                        ]
                    })
                }
            ]
        },
        {
            "messages": [
                {
                    "role": "system",
                    "content": "You are an expert at extracting medical entities and relations from clinical text. Extract entities (PERSON, DRUG, DISEASE, SYMPTOM) and relations (TREATS, CAUSES, HAS_SYMPTOM)."
                },
                {
                    "role": "user",
                    "content": "Extract entities and relations from: Mary presented with fever and cough."
                },
                {
                    "role": "assistant",
                    "content": json.dumps({
                        "entities": [
                            {"text": "Mary", "type": "PERSON", "start": 0, "end": 4},
                            {"text": "fever", "type": "SYMPTOM", "start": 20, "end": 25},
                            {"text": "cough", "type": "SYMPTOM", "start": 30, "end": 35}
                        ],
                        "relations": [
                            {"type": "HAS_SYMPTOM", "head": "Mary", "tail": "fever"},
                            {"type": "HAS_SYMPTOM", "head": "Mary", "tail": "cough"}
                        ]
                    })
                }
            ]
        },
        {
            "messages": [
                {
                    "role": "system",
                    "content": "You are an expert at extracting medical entities and relations from clinical text. Extract entities (PERSON, DRUG, DISEASE, SYMPTOM) and relations (TREATS, CAUSES, HAS_SYMPTOM)."
                },
                {
                    "role": "user",
                    "content": "Extract entities and relations from: Ibuprofen relieves pain and inflammation."
                },
                {
                    "role": "assistant",
                    "content": json.dumps({
                        "entities": [
                            {"text": "Ibuprofen", "type": "DRUG", "start": 0, "end": 9},
                            {"text": "pain", "type": "SYMPTOM", "start": 19, "end": 23},
                            {"text": "inflammation", "type": "SYMPTOM", "start": 28, "end": 40}
                        ],
                        "relations": [
                            {"type": "TREATS", "head": "Ibuprofen", "tail": "pain"},
                            {"type": "TREATS", "head": "Ibuprofen", "tail": "inflammation"}
                        ]
                    })
                }
            ]
        },
        {
            "messages": [
                {
                    "role": "system",
                    "content": "You are an expert at extracting medical entities and relations from clinical text. Extract entities (PERSON, DRUG, DISEASE, SYMPTOM) and relations (TREATS, CAUSES, HAS_SYMPTOM)."
                },
                {
                    "role": "user",
                    "content": "Extract entities and relations from: Tom was treated with antibiotics for pneumonia."
                },
                {
                    "role": "assistant",
                    "content": json.dumps({
                        "entities": [
                            {"text": "Tom", "type": "PERSON", "start": 0, "end": 3},
                            {"text": "antibiotics", "type": "DRUG", "start": 21, "end": 32},
                            {"text": "pneumonia", "type": "DISEASE", "start": 37, "end": 46}
                        ],
                        "relations": [
                            {"type": "HAS_DISEASE", "head": "Tom", "tail": "pneumonia"},
                            {"type": "TREATS", "head": "antibiotics", "tail": "pneumonia"}
                        ]
                    })
                }
            ]
        },
        {
            "messages": [
                {
                    "role": "system",
                    "content": "You are an expert at extracting medical entities and relations from clinical text. Extract entities (PERSON, DRUG, DISEASE, SYMPTOM) and relations (TREATS, CAUSES, HAS_SYMPTOM)."
                },
                {
                    "role": "user",
                    "content": "Extract entities and relations from: The infection caused severe fatigue in the patient."
                },
                {
                    "role": "assistant",
                    "content": json.dumps({
                        "entities": [
                            {"text": "infection", "type": "DISEASE", "start": 4, "end": 13},
                            {"text": "fatigue", "type": "SYMPTOM", "start": 28, "end": 35},
                            {"text": "patient", "type": "PERSON", "start": 43, "end": 50}
                        ],
                        "relations": [
                            {"type": "CAUSES", "head": "infection", "tail": "fatigue"},
                            {"type": "HAS_DISEASE", "head": "patient", "tail": "infection"}
                        ]
                    })
                }
            ]
        },
        {
            "messages": [
                {
                    "role": "system",
                    "content": "You are an expert at extracting medical entities and relations from clinical text. Extract entities (PERSON, DRUG, DISEASE, SYMPTOM) and relations (TREATS, CAUSES, HAS_SYMPTOM)."
                },
                {
                    "role": "user",
                    "content": "Extract entities and relations from: Dr. Johnson prescribed insulin for type 2 diabetes."
                },
                {
                    "role": "assistant",
                    "content": json.dumps({
                        "entities": [
                            {"text": "Dr. Johnson", "type": "PERSON", "start": 0, "end": 11},
                            {"text": "insulin", "type": "DRUG", "start": 23, "end": 30},
                            {"text": "type 2 diabetes", "type": "DISEASE", "start": 35, "end": 50}
                        ],
                        "relations": [
                            {"type": "TREATS", "head": "insulin", "tail": "type 2 diabetes"}
                        ]
                    })
                }
            ]
        },
        {
            "messages": [
                {
                    "role": "system",
                    "content": "You are an expert at extracting medical entities and relations from clinical text. Extract entities (PERSON, DRUG, DISEASE, SYMPTOM) and relations (TREATS, CAUSES, HAS_SYMPTOM)."
                },
                {
                    "role": "user",
                    "content": "Extract entities and relations from: Lisa complained of nausea and vomiting."
                },
                {
                    "role": "assistant",
                    "content": json.dumps({
                        "entities": [
                            {"text": "Lisa", "type": "PERSON", "start": 0, "end": 4},
                            {"text": "nausea", "type": "SYMPTOM", "start": 19, "end": 25},
                            {"text": "vomiting", "type": "SYMPTOM", "start": 30, "end": 38}
                        ],
                        "relations": [
                            {"type": "HAS_SYMPTOM", "head": "Lisa", "tail": "nausea"},
                            {"type": "HAS_SYMPTOM", "head": "Lisa", "tail": "vomiting"}
                        ]
                    })
                }
            ]
        },
        {
            "messages": [
                {
                    "role": "system",
                    "content": "You are an expert at extracting medical entities and relations from clinical text. Extract entities (PERSON, DRUG, DISEASE, SYMPTOM) and relations (TREATS, CAUSES, HAS_SYMPTOM)."
                },
                {
                    "role": "user",
                    "content": "Extract entities and relations from: Chemotherapy was administered to treat cancer."
                },
                {
                    "role": "assistant",
                    "content": json.dumps({
                        "entities": [
                            {"text": "Chemotherapy", "type": "DRUG", "start": 0, "end": 12},
                            {"text": "cancer", "type": "DISEASE", "start": 40, "end": 46}
                        ],
                        "relations": [
                            {"type": "TREATS", "head": "Chemotherapy", "tail": "cancer"}
                        ]
                    })
                }
            ]
        }
    ]

    # Validation examples (different from training)
    val_examples = [
        {
            "messages": [
                {
                    "role": "system",
                    "content": "You are an expert at extracting medical entities and relations from clinical text. Extract entities (PERSON, DRUG, DISEASE, SYMPTOM) and relations (TREATS, CAUSES, HAS_SYMPTOM)."
                },
                {
                    "role": "user",
                    "content": "Extract entities and relations from: Anna was given morphine for severe pain."
                },
                {
                    "role": "assistant",
                    "content": json.dumps({
                        "entities": [
                            {"text": "Anna", "type": "PERSON", "start": 0, "end": 4},
                            {"text": "morphine", "type": "DRUG", "start": 16, "end": 24},
                            {"text": "pain", "type": "SYMPTOM", "start": 36, "end": 40}
                        ],
                        "relations": [
                            {"type": "TREATS", "head": "morphine", "tail": "pain"}
                        ]
                    })
                }
            ]
        },
        {
            "messages": [
                {
                    "role": "system",
                    "content": "You are an expert at extracting medical entities and relations from clinical text. Extract entities (PERSON, DRUG, DISEASE, SYMPTOM) and relations (TREATS, CAUSES, HAS_SYMPTOM)."
                },
                {
                    "role": "user",
                    "content": "Extract entities and relations from: The asthma caused shortness of breath."
                },
                {
                    "role": "assistant",
                    "content": json.dumps({
                        "entities": [
                            {"text": "asthma", "type": "DISEASE", "start": 4, "end": 10},
                            {"text": "shortness of breath", "type": "SYMPTOM", "start": 18, "end": 37}
                        ],
                        "relations": [
                            {"type": "CAUSES", "head": "asthma", "tail": "shortness of breath"}
                        ]
                    })
                }
            ]
        }
    ]

    return train_examples, val_examples


def save_jsonl(examples, filepath):
    """Save examples to JSONL format."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, 'w', encoding='utf-8') as f:
        for example in examples:
            f.write(json.dumps(example) + '\n')

    print(f"✓ Saved {len(examples)} examples to {filepath}")


def main():
    print("Creating sample training data for GPT fine-tuning...")
    print("=" * 60)

    train_examples, val_examples = create_sample_data()

    # Save files
    save_jsonl(train_examples, 'data/train.jsonl')
    save_jsonl(val_examples, 'data/val.jsonl')

    print("\n" + "=" * 60)
    print("✓ Sample data created successfully!")
    print("\nNext steps:")
    print("1. Review the data: cat data/train.jsonl | head -1 | python -m json.tool")
    print("2. Start fine-tuning: python finetune_gpt.py --train data/train.jsonl --validation data/val.jsonl")


if __name__ == "__main__":
    main()
