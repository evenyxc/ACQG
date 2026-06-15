import json
import os
import numpy as np
from typing import List, Dict, Any
import logging
from datetime import datetime


def setup_logging(log_dir: str = "logs"):
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"acqg_plus_{timestamp}.log")

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def save_results(results: List[Dict], output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"结果已保存到: {output_path}")


def load_results(file_path: str) -> List[Dict]:
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def calculate_metrics(predictions: List[str], references: List[str]) -> Dict[str, float]:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from rouge_score import rouge_scorer
    rouge_calculator = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    smoothie = SmoothingFunction().method4
    bleu_scores = []
    rouge_scores = []
    for pred, ref in zip(predictions, references):
        bleu = sentence_bleu([ref.split()], pred.split(), smoothing_function=smoothie)
        bleu_scores.append(bleu)

        rouge = rouge_calculator.score(ref, pred)
        rouge_scores.append(rouge['rougeL'].fmeasure)

    metrics = {
        'bleu_avg': np.mean(bleu_scores) if bleu_scores else 0.0,
        'bleu_std': np.std(bleu_scores) if bleu_scores else 0.0,
        'rouge_avg': np.mean(rouge_scores) if rouge_scores else 0.0,
        'rouge_std': np.std(rouge_scores) if rouge_scores else 0.0
    }

    return metrics

def print_example(example: Dict, show_prompt: bool = False):
    print("\n" + "=" * 80)
    print("上下文:")
    print("-" * 40)
    print(example['context'][:500] + "..." if len(example['context']) > 500 else example['context'])
    print("\n答案:", example['answer'])

    if 'rationale' in example:
        print("\n思维链:")
        print("-" * 40)
        print(example['rationale'])

    if 'question' in example:
        print("\n生成的问题:")
        print("-" * 40)
        print(example['question'])

    if 'reference_question' in example and example['reference_question']:
        print("\n参考问题:")
        print("-" * 40)
        print(example['reference_question'])

    if show_prompt and 'prompt' in example:
        print("\n提示:")
        print("-" * 40)
        print(example['prompt'][-1000:]) 

    print("=" * 80 + "\n")